"""PKIR -> NKI lowering for the v0.2 RMSNorm region.

    y[i, k] = x[i, k] * rsqrt(mean_k(x[i, k]^2) + eps)

written with the contract §9 constructs: a `reduce` of the squared tile along the free axis, an
`elementwise rsqrt` of the row statistic, a `broadcast` of that statistic back over the tile, and an
`elementwise mul`. It is the proposal's named fallback region, and it is the *same* statistic
prologue `examples/norm_qkv.pkir.yaml` fuses into the CUDA GEMM -- steps 0-4 of this body are that
document's steps 0-4, which is the portability claim at the construct level rather than only at the
document level.

The canonical body this matcher accepts is exactly:

```
0  fill         the row accumulator
1  for ks       stage x, square it, reduce each row, carry the row sum across free-axis tiles
2  elementwise  div by the length of the normalized axis -> the mean
3  elementwise  add eps, inside the rsqrt
4  elementwise  rsqrt                          -> the per-row scale
5  for kt       stage x again, broadcast the scale over the tile, multiply, store
```

Anything else is `L-TEMPLATE` with the offending field's JSON Pointer; the realizations and their
caveats live in `nomad.lowering.nki.vector_region`. Three region-level facts are worth naming:

* **the mean divisor.** PKIR v0.2 cannot name a parameter as an `elementwise` operand, so the
  divisor is a literal (`norm_qkv` has the same wart). A literal is only sound while `assume` pins
  the normalized axis, so this matcher *requires* `assume: ["K == <divisor>"]` and reports
  `L-RESOURCE` at `/assume` otherwise -- without it the region silently computes a different mean.
* **no divide instruction.** `op: div` has no Trainium realization at all; the lowering multiplies
  by the divisor's trace-time reciprocal and records that in `meta["div_realization"]`.
* **two passes, not online.** The statistic is complete before the second pass starts; nothing is
  carried in registers and rescaled. Running state is contract §9.6's deferred work.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

from nomad.devicespec.spec import DeviceSpec
from nomad.lowering.common import LoweringError
from nomad.lowering.nki.kernel import LoweredNkiKernel, NkiTarget, expect
from nomad.lowering.nki.vector_region import (
    VectorReader,
    VectorRegion,
    emit,
    region_meta,
)

#: The region's name in `TEMPLATES` and in `meta["template"]`.
TEMPLATE = "rmsnorm"


def match(doc: Mapping, device: DeviceSpec, target: NkiTarget | None = None) -> VectorRegion:
    """Read an RMSNorm region from a PKIR document, or raise `LoweringError` where it differs."""
    target = target or NkiTarget.from_device(device, require_matmul=False)
    reader = VectorReader(doc, device, target, template=TEMPLATE, rows_axis="m", free_axis="k")
    body = doc["body"]
    expect(
        len(body) == 6, "/body", "expected fill, for, elementwise, elementwise, elementwise, for"
    )

    # Pass 1: the row statistic. Its first copy fixes the staged tile, and so every shape here.
    stat = reader.loop(body, 1, "/body", axis="k")
    expect(len(stat.steps) == 4, stat.base, "expected copy, elementwise, reduce, elementwise")
    load_1 = reader.load(stat.steps, 0, stat.base)
    square = reader.elementwise(stat.steps, 1, stat.base, op="mul")
    expect(
        square.src == load_1.dst and square.operand in (load_1.dst, f"{load_1.dst}[{stat.var}]"),
        f"{stat.base}/1/elementwise/operand",
        f"expected {load_1.dst} squared against itself",
    )
    trip = reader.reduce(stat.steps, 2, stat.base, op="add", axis="row")
    expect(
        trip.src == square.dst,
        f"{stat.base}/2/reduce/src",
        f"expected the squared tile {square.dst!r}",
    )
    expect(
        trip.init in (None, 0.0),
        f"{stat.base}/2/reduce/init",
        "a row sum of squares starts at add's identity; a non-zero init would be added once per "
        "free-axis trip",
        "L-RESOURCE",
    )
    carry = reader.elementwise(stat.steps, 3, stat.base, op="add")
    accumulator = carry.dst
    expect(
        carry.src == trip.dst and carry.operand == accumulator,
        f"{stat.base}/3/elementwise/operand",
        f"expected the per-trip statistic {trip.dst!r} added onto the carried {accumulator!r}",
    )

    # The scalar epilogue of pass 1: mean, + eps, rsqrt.
    mean = reader.elementwise(body, 2, "/body", op="div")
    eps = reader.elementwise(body, 3, "/body", op="add")
    scale = reader.elementwise(body, 4, "/body", op="rsqrt")
    for step, pointer in ((mean, "/body/2"), (eps, "/body/3"), (scale, "/body/4")):
        expect(
            step.src == accumulator,
            f"{pointer}/elementwise/src",
            f"expected the carried row statistic {accumulator!r}",
        )
    for step, pointer in ((mean, "/body/2"), (eps, "/body/3")):
        expect(
            step.dst == accumulator,
            f"{pointer}/elementwise/dst",
            f"expected the statistic to stay in {accumulator!r}",
        )
    divisor = mean.operand
    expect(
        isinstance(divisor, float),
        "/body/2/elementwise/operand",
        "the mean divides by the length of the normalized axis, which PKIR v0.2 can only spell as "
        "a literal",
    )
    assert isinstance(divisor, float)
    param, _ = reader.axis_cover["k"]
    pinned = reader.pinned(param)
    expect(
        pinned is not None and float(pinned) == divisor,
        "/assume",
        f"the mean divides by {divisor!r}, so the region is only correct while {param} is exactly "
        f'that; declare `assume: ["{param} == {divisor:g}"]`'
        + ("" if pinned is None else f" (the document pins {param} <= {pinned})"),
        "L-RESOURCE",
    )
    expect(
        isinstance(eps.operand, float) and eps.operand >= 0.0,
        "/body/3/elementwise/operand",
        "eps is a non-negative literal added inside the rsqrt",
    )

    # Pass 2: normalize. It re-reads x rather than holding the whole row on chip, which is what
    # lets the region run for a normalized axis wider than one tile.
    norm = reader.loop(body, 5, "/body", axis="k")
    expect(len(norm.steps) == 4, norm.base, "expected copy, broadcast, elementwise, copy")
    load_2 = reader.load(norm.steps, 0, norm.base)
    expect(
        load_2.dst == load_1.dst and load_2.tensor == load_1.tensor,
        f"{norm.base}/0/copy",
        f"expected the second pass to re-stage {load_1.tensor} into {load_1.dst}",
    )
    spread = reader.broadcast(norm.steps, 1, norm.base, axis="row")
    expect(
        spread.src == scale.dst,
        f"{norm.base}/1/broadcast/src",
        f"expected the per-row scale {scale.dst!r}",
    )
    apply = reader.elementwise(norm.steps, 2, norm.base, op="mul")
    expect(
        apply.src == load_1.dst and apply.operand == spread.dst,
        f"{norm.base}/2/elementwise",
        f"expected {load_1.dst} scaled by the broadcast {spread.dst!r}",
    )
    store = reader.store(norm.steps, 3, norm.base)
    expect(
        store.src == apply.dst,
        f"{norm.base}/3/copy/src",
        f"expected the normalized tile {apply.dst!r}",
    )

    fill = reader.fill(body, 0, "/body")
    expect(
        fill.dst == accumulator, "/body/0/fill/dst", f"expected the row accumulator {accumulator!r}"
    )
    expect(
        fill.value == 0.0,
        "/body/0/fill/value",
        "the row accumulator starts at add's identity",
        "L-RESOURCE",
    )

    return reader.finish(
        (
            fill,
            stat.loop(load_1, square, trip, carry),
            mean,
            eps,
            scale,
            norm.loop(load_2, spread, apply, store),
        ),
        inputs=(load_1.tensor,),
        output=store.tensor,
        notes={
            "passes": 2,
            "online_state": False,
            "mean_divisor": divisor,
            "eps": eps.operand,
            "pad_zero": [load_1.pad, load_2.pad],
            "pad_zero_realized_by": "slice clipping: an out-of-extent element is never read, so it "
            "contributes nothing to the sum of squares -- exactly what a zero fill contributes",
            "mask": store.mask,
            "mask_realized_by": "the same clipping, on the store's destination slice"
            if store.mask
            else "NOT bounds-checked: the document declares no `mask: true`",
        },
    )


def lower(doc: Mapping, device: DeviceSpec) -> LoweredNkiKernel:
    """Lower one RMSNorm PKIR region to NKI for `device` (contract §6)."""
    target = NkiTarget.from_device(device, require_matmul=False)
    try:
        region = match(doc, device, target)
    except LoweringError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise LoweringError(
            "L-TEMPLATE", "", f"not an RMSNorm region ({type(exc).__name__}: {exc})"
        ) from exc
    source = emit(region, target)
    digest = hashlib.sha256(source.encode()).hexdigest()[:12]
    return LoweredNkiKernel(
        name=f"nomad_{region.kernel}_{digest}",
        function=region.kernel,
        source=source,
        region=region,
        meta=region_meta(region, device, target),
    )
