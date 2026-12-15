"""PKIR -> NKI lowering for the v0.2 softmax region.

    p[i, j] = exp(s[i, j] - max_j s[i, j]) / sum_j exp(s[i, j] - max_j s[i, j])

written with the contract §9 constructs: `reduce max`, `broadcast`, `elementwise sub`,
`elementwise exp`, `reduce add`, `broadcast`, `elementwise div`. The canonical body is:

```
0  copy         stage the logit tile
1  reduce max   the row (or column) maximum
2  broadcast    it back over the tile
3  elementwise  sub   -> the shifted logits
4  elementwise  exp   -> capabilities.transcendental
5  reduce add   the normalizer
6  broadcast    it back over the tile
7  elementwise  div   -> the probabilities
8  copy         the masked, rounded f16 store
```

A region may wrap steps 1-7 in a pair of `layout: {kind: transpose, perm: [1, 0]}` steps, making an
11-step body; that is the *explicit* spelling of a softmax along the partition axis, and it is
checked here to produce the same numbers as the `axis: col` spelling (`tests/nki/test_nki_norm.py`).

Three things this matcher insists on, because each is a soundness obligation rather than a style
preference:

* **the whole reduced axis must fit one tile.** A softmax normalizes over a complete axis; with the
  axis split across tiles the region would need running max/sum state with a rescale, which is
  contract §9.6's explicitly deferred work. `VectorReader.require_whole_axes` therefore demands an
  `assume` predicate pinning that axis to the tile extent, and reports `L-RESOURCE` at `/assume`
  otherwise. The generated kernel asserts the predicate while tracing.
* **no `pad: zero` on the staging copy.** Padding the tile with zeros would corrupt `reduce max`
  for an all-negative row. The lowering clips every slice instead, so an out-of-extent element is
  never read -- strictly stronger than a zero fill, and the only sound realization for a `max`.
* **`op: div` has no Trainium realization.** It becomes `nl.reciprocal` plus a multiply; see
  `nomad.lowering.nki.vector_region` for the accuracy caveat that buys.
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
TEMPLATE = "softmax"


def match(doc: Mapping, device: DeviceSpec, target: NkiTarget | None = None) -> VectorRegion:
    """Read a softmax region from a PKIR document, or raise `LoweringError` where it differs."""
    target = target or NkiTarget.from_device(device, require_matmul=False)
    reader = VectorReader(doc, device, target, template=TEMPLATE, rows_axis="m", free_axis="n")
    body = doc["body"]
    expect(
        len(body) in (9, 11),
        "/body",
        "expected copy, reduce, broadcast, elementwise x2, reduce, broadcast, elementwise, copy -- "
        "optionally wrapped in a pair of `layout: transpose` steps",
    )
    transposed = len(body) == 11
    core = 2 if transposed else 1  # index of the `reduce max` step

    stage = reader.load(body, 0, "/body")
    expect(
        not stage.pad,
        "/body/0/copy/pad",
        "`pad: zero` would feed zeros into `reduce max`, which changes the maximum of an "
        "all-negative row; this lowering clips the slice instead, which never reads one",
    )
    tile = stage.dst
    if transposed:
        into = reader.layout(body, 1, "/body", kind="transpose")
        expect(
            into.src == tile,
            "/body/1/layout/src",
            f"expected the staged tile {tile!r}",
        )
        tile = into.dst

    peak = reader.reduce(body, core, "/body", op="max")
    axis = peak.axis
    expect(
        peak.src == tile,
        f"/body/{core}/reduce/src",
        f"expected the tile {tile!r}",
    )
    spread_peak = reader.broadcast(body, core + 1, "/body", axis=axis)
    expect(
        spread_peak.src == peak.dst,
        f"/body/{core + 1}/broadcast/src",
        f"expected the {axis} maximum {peak.dst!r}",
    )
    shift = reader.elementwise(body, core + 2, "/body", op="sub")
    expect(
        shift.src == tile and shift.operand == spread_peak.dst,
        f"/body/{core + 2}/elementwise",
        f"expected {tile} minus the broadcast maximum {spread_peak.dst!r}; the subtraction is what "
        "makes the exponential safe",
    )
    weights = reader.elementwise(body, core + 3, "/body", op="exp")
    expect(
        weights.src == shift.dst,
        f"/body/{core + 3}/elementwise/src",
        f"expected the shifted logits {shift.dst!r}",
    )
    total = reader.reduce(body, core + 4, "/body", op="add", axis=axis)
    expect(
        total.src == weights.dst,
        f"/body/{core + 4}/reduce/src",
        f"expected the exponentials {weights.dst!r}",
    )
    expect(
        total.init in (None, 0.0),
        f"/body/{core + 4}/reduce/init",
        "the normalizer is a plain sum; a non-zero init would bias every probability",
        "L-RESOURCE",
    )
    spread_total = reader.broadcast(body, core + 5, "/body", axis=axis)
    expect(
        spread_total.src == total.dst,
        f"/body/{core + 5}/broadcast/src",
        f"expected the normalizer {total.dst!r}",
    )
    probability = reader.elementwise(body, core + 6, "/body", op="div")
    expect(
        probability.src == weights.dst and probability.operand == spread_total.dst,
        f"/body/{core + 6}/elementwise",
        f"expected {weights.dst} divided by the broadcast normalizer {spread_total.dst!r}",
    )
    result = probability.dst
    steps = [
        stage,
        peak,
        spread_peak,
        shift,
        weights,
        total,
        spread_total,
        probability,
    ]
    if transposed:
        steps.insert(1, into)
        back = reader.layout(body, core + 7, "/body", kind="transpose")
        expect(
            back.src == result,
            f"/body/{core + 7}/layout/src",
            f"expected the probabilities {result!r}",
        )
        expect(
            axis == "row",
            f"/body/{core}/reduce/axis",
            "a region that transposes the tile itself reduces along the transposed tile's free "
            "axis; `axis: col` would transpose twice",
        )
        result = back.dst
        steps.append(back)
    store = reader.store(body, len(body) - 1, "/body")
    expect(
        store.src == result,
        f"/body/{len(body) - 1}/copy/src",
        f"expected the probabilities {result!r}",
    )
    steps.append(store)

    reduced = _reduced_axis(reader, axis, transposed)
    return reader.finish(
        tuple(steps),
        inputs=(stage.tensor,),
        output=store.tensor,
        notes={
            "softmax_axis": axis,
            "explicit_transpose": transposed,
            "reduced_axis": reduced,
            "online_state": False,
            "numerics": "max-shifted: every exponent is <= 0, so `exp` cannot overflow",
            "pad_zero": [stage.pad],
            "pad_zero_realized_by": "not declared, and not needed: the lowering clips every slice, "
            "so an out-of-extent element is never read by the maximum",
            "mask": store.mask,
            "mask_realized_by": "clipping the store's destination slice"
            if store.mask
            else "NOT bounds-checked: the document declares no `mask: true`",
        },
    )


def _reduced_axis(reader: VectorReader, axis: str, transposed: bool) -> str:
    """The *tensor* axis the softmax normalizes over, which is what a reader actually wants.

    `axis: row` on a tile reduces its free dimension, and a region that transposed the tile first
    has swapped which tensor axis that is. Stating it in `meta` keeps a `col` softmax and a
    transposed `row` softmax from looking like different mathematics.
    """
    along_free = axis == "row"
    if transposed:
        along_free = not along_free
    axis_name = reader.free_axis if along_free else reader.rows_axis
    param, _ = reader.axis_cover.get(axis_name, ("?", ""))
    return param


def lower(doc: Mapping, device: DeviceSpec) -> LoweredNkiKernel:
    """Lower one softmax PKIR region to NKI for `device` (contract §6)."""
    target = NkiTarget.from_device(device, require_matmul=False)
    try:
        region = match(doc, device, target)
    except LoweringError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise LoweringError(
            "L-TEMPLATE", "", f"not a softmax region ({type(exc).__name__}: {exc})"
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
