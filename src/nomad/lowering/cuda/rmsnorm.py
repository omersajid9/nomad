"""PKIR -> CUDA template lowering for the standalone v0.2 RMSNorm region (`single` over `rmsnorm`).

`lower(doc)` matches a PKIR v0.2 document against `examples/rmsnorm.pkir.yaml`'s two-pass body and
emits the CUDA C++ of a torch extension computing

    h[i, k] = x[i, k] * g[k] * rsqrt(mean_k(x[i, k]^2) + eps)

which is `reference.block.rmsnorm`, in fp32, rounded to f16 exactly once at the store. It is the
*same* statistic prologue `examples/norm_qkv.pkir.yaml` fuses into the CUDA GEMM -- steps 0-4 of
this body are that document's steps 0-4 -- so this file is the sm86 realization of the region
`nomad.lowering.nki.rmsnorm` already realizes for Trainium, and the two share a body shape rather
than only a name. The canonical body is:

```
0  fill         the row accumulator
1  for ks       stage x, square it, reduce each row, carry the row sum across free-axis tiles
2  elementwise  div (or scale) by the length of the normalized axis -> the mean
3  elementwise  add eps, inside the rsqrt
4  elementwise  rsqrt                                               -> the per-row scale
5  for kt       stage x and the gain again, broadcast both over the tile, multiply, store
```

Two spellings of pass two are covered, because the IR has two: the **gain** form that
`harness/templates.py` scaffolds for a graph `rmsnorm` op (`copy x, copy g, broadcast, broadcast,
elementwise, elementwise, copy`, seven steps, host entry `f(x, g)`), and the **gain-free** form of
`examples/rmsnorm.pkir.yaml`, the proposal's named fallback region (`copy, broadcast, elementwise,
copy`, four steps, host entry `f(x)`). They are the same region with and without `g`, so they share
a template rather than a diagnostic.

Numerics (pkir-spec §5's equivalence obligation), and the tolerance they imply:

* the row sum of squares accumulates in **fp32** (`float`), never in f16;
* `eps` is added **inside** the `rsqrt`, exactly as the reference `rsqrt(mean + eps)` does;
* the gain and the row scale are combined in fp32 and applied to the fp32 activation, and the
  product is rounded to f16 **exactly once**, by the store's declared `cast: f16`.

Applying `docs/tolerances.md` §7 to that realization: the error terms are the declared `rsqrt`
accuracy (`capabilities.transcendental.max_rel_error` = 1e-3, one coherent factor per row), the two
f16 output roundings -- the candidate's and the oracle's -- at `2 * u16` = 9.8e-4, and the fp32
association of `x * (g * inv)` against the oracle's `x * inv * g` at a couple of `u32`. **Every one
of them is proportional to the result**, so the whole budget is ~2.0e-3 and `rtol = 2e-2` covers it
ten times over. Unlike the fused `norm_gemm` region this one needs **no derived absolute floor**:
there is no dot product here, so no intermediate is rounded into an MMA operand, and `x` and `g`
arrive from global memory already in f16. That is the same reason the plain `single` linear pattern
takes no `GROUP_ATOL` entry, and it is why this template deliberately adds none -- not because 2e-2
happened to pass.

**Known v0.2 expressiveness gap, inherited from the fused template.** The mean divides the row sum
of squares by the length of the normalized axis, which is a runtime parameter. PKIR v0.2 cannot name
a parameter as an `elementwise` operand (`operand: "K"` is `S-SLICE`), so the divisor is a literal,
and a literal is only sound while the document also *pins* that axis. This template therefore
requires an `assume` of the form `<axis> == <int>` agreeing with the declared divisor, exactly as
`lowering/cuda/fused_norm_gemm.py` and `lowering/nki/rmsnorm.py` do, and emits it as a host check. A
region normalized over a symbolic extent is reported as a located `L-TEMPLATE` at the operand rather
than lowered to a kernel whose constant silently disagrees with the axis. `harness/templates.py`
scaffolds exactly that case for a graph whose model dimension is symbolic, and says so.

**Tiers.** `Xs`, `Gs` and the two row vectors `sq`/`inv` must be `scratch`: the row statistic is
read in pass two by workers that did not produce it, so it is genuinely cross-worker. The
per-element temporaries of the elementwise chain (`Xsq`, `sqt`, and the broadcast/scale/normalized
tiles) are produced and consumed by the same worker within one step sequence, so this template
accepts either `scratch` (as `examples/rmsnorm.pkir.yaml` declares them, which is what the Trainium
realization needs) or `register` (as `examples/norm_qkv.pkir.yaml` declares them) and realizes both
as registers. Which ones were lifted is recorded in `meta["registers_realized_from_scratch"]` and in
the emitted source, so the realized footprint is never quietly smaller than the declared one. Their
**dtypes** are not negotiable: an f16 row statistic or square tile is rejected here, which is what
`docs/tolerances.md` §5 relies on to keep precision defects out of G4's blind spot.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from string import Template
from typing import Any

from nomad.lowering.common import LoweringError, const_int, to_cpp
from nomad.lowering.cuda.fused_norm_gemm import _float, _pinned_extent, _staged
from nomad.lowering.cuda.tiled_gemm import (
    SM86,
    Copy,
    CudaTarget,
    LoweredKernel,
    SmemDecl,
    UnguardedRead,
    _expect,
    _flat,
    _load,
    _placement,
    _slots,
    _step,
    overhang_banner,
    overhang_notes,
    smem_block,
    smem_setup,
    unguarded_meta,
    unguarded_reads,
)

#: The region's name in `TEMPLATES` and in `meta["template"]`.
TEMPLATE = "rmsnorm"

#: JSON Pointer prefixes of the two loop bodies, for located diagnostics.
_STAT = "/body/1/for/body"
_NORM = "/body/5/for/body"

#: Buffers whose tier is fixed: the staged tiles and the two cross-worker row vectors.
_SHARED = "shared"
#: Buffers this template may realize in registers whatever portable tier they declare; see the
#: module docstring. The value is the tier set accepted, the realization is always a register.
_LIFTABLE = (_SHARED, "register")


@dataclass(frozen=True)
class RmsNormRegion:
    """What the standalone RMSNorm template needs from a matched document."""

    kernel: str
    tile: tuple[int, int, int]  # (tile.m, tile.n, tile.k)
    stages: int
    ldx: int
    workers: int  # `placement.*.workers`, counted in warps as everywhere else
    gained: bool  # pass two applies a declared gain (the seven-step spelling)
    fill_stat: float  # `fill` of the row-statistic accumulator
    reduce_init: float  # `reduce.init`, or the identity of `add`
    mean_op: str  # "div" | "scale"
    mean_operand: float  # the declared divisor / multiplier
    pinned_k: int  # the `assume`-pinned length of the normalized axis
    eps: float  # the `elementwise add` operand inside the rsqrt
    async_copy: bool  # the activation copy declares `async: true`
    pad: tuple[bool, bool]  # per copy (X, G)
    mask: bool  # the store declares `mask: true`
    stat_full_edge: bool  # the row reduction waits on the activation stage's `full` slot
    stat_free_edge: bool  # the statistics copy waits on its `free` slot
    scale_edge: bool  # pass two waits on the row scale / on the stage it reuses
    norm_full_edge: bool  # the normalization waits on the staged activation (or the gain)
    free_edge: bool  # a second-pass producer waits on its `free` slot
    assume: tuple[tuple[str, str], ...]  # (C++ predicate, PKIR text)
    unchecked_assume: tuple[str, ...]  # predicates over symbols this host entry cannot bind
    lifted: tuple[str, ...] = ()  # buffers declared `scratch` and realized in registers
    #: Reads this template must emit unguarded even though they provably leave the tensor
    #: (`tiled_gemm.UnguardedRead`). Empty is an answer, not an absence.
    unguarded: tuple[UnguardedRead, ...] = ()

    @property
    def threads(self) -> int:
        return self.workers * SM86.threads_per_warp

    @property
    def smem_parts(self) -> tuple[int, ...]:
        """Shared bytes per buffer, in declaration order (docs/pkir-spec.md §6's footprint)."""
        bm, _, bk = self.tile
        return (
            2 * self.stages * bm * self.ldx,  # Xs: the staged activation tile
            *((2 * bk,) if self.gained else ()),  # Gs: the gain slice, when one is declared
            4 * bm,  # sq: the row sum of squares
            4 * bm,  # inv: the row scale
        )

    @property
    def shared_bytes(self) -> int:
        return sum(self.smem_parts)

    @property
    def shared_bytes_aligned(self) -> int:
        """`shared_bytes` with each buffer rounded up to 16 B, which is what a launch asks."""
        return sum(-(-part // 16) * 16 for part in self.smem_parts)

    @property
    def mean_cpp(self) -> str:
        """C++ for `mean(x^2)` from the declared row sum of squares, in fp32."""
        operator = "/" if self.mean_op == "div" else "*"
        return f"sq[r] {operator} {float(self.mean_operand)!r}f"


def match(doc: Mapping, target: CudaTarget = SM86) -> RmsNormRegion:
    """Read a standalone RMSNorm region from a PKIR document, or raise where it differs."""
    _expect(doc.get("pkir") == 0, "/pkir", "the template reads PKIR revision 0")
    kernel = str(doc.get("kernel", ""))
    _expect(re.fullmatch(r"[A-Za-z_]\w*", kernel), "/kernel", "must be a C identifier")
    tile = {k: const_int(v, {}, f"/tile/{k}") for k, v in doc["tile"].items()}
    _expect(set(tile) == {"m", "n", "k"}, "/tile", "expected tile.m, tile.n, tile.k")
    bm, bk = tile["m"], tile["k"]

    body = doc["body"]
    _expect(
        len(body) == 6,
        "/body",
        "expected fill, for, elementwise, elementwise, elementwise, for "
        f"(examples/rmsnorm.pkir.yaml); this body has {len(body)} top-level steps",
    )
    fill_stat = _step(body, 0, "fill", "/body")
    stat_loop = _step(body, 1, "for", "/body")
    mean = _step(body, 2, "elementwise", "/body")
    eps_step = _step(body, 3, "elementwise", "/body")
    rsqrt = _step(body, 4, "elementwise", "/body")
    norm_loop = _step(body, 5, "for", "/body")

    stat = stat_loop["body"]
    _expect(len(stat) == 4, _STAT, "expected copy, elementwise, reduce, elementwise")
    stat_copy = _step(stat, 0, "copy", _STAT)
    square = _step(stat, 1, "elementwise", _STAT)
    rows = _step(stat, 2, "reduce", _STAT)
    accumulate = _step(stat, 3, "elementwise", _STAT)
    ks = stat_loop["var"]

    norm = norm_loop["body"]
    _expect(
        len(norm) in (4, 7),
        _NORM,
        "expected `copy, copy, broadcast, broadcast, elementwise, elementwise, copy` (pass two "
        "with the gain the graph's rmsnorm op applies) or `copy, broadcast, elementwise, copy` "
        f"(the gain-free examples/rmsnorm.pkir.yaml); this loop has {len(norm)} steps",
    )
    gained = len(norm) == 7
    load_x = _step(norm, 0, "copy", _NORM)
    load_g = _step(norm, 1, "copy", _NORM) if gained else None
    row_scale = _step(norm, 2 if gained else 1, "broadcast", _NORM)
    gain = _step(norm, 3, "broadcast", _NORM) if gained else None
    combine = _step(norm, 4, "elementwise", _NORM) if gained else None
    normalize = _step(norm, 5 if gained else 2, "elementwise", _NORM)
    store = _step(norm, 6 if gained else 3, "copy", _NORM)
    store_at = f"{_NORM}/{6 if gained else 3}/copy"
    kt = norm_loop["var"]

    # Buffers are identified from the steps that name them, so the document chooses the names.
    xs_buf = _staged(load_x["dst"], kt, f"{_NORM}/0/copy/dst")
    _expect(
        _flat(stat_copy["dst"]) == f"{xs_buf}[{ks}]",
        f"{_STAT}/0/copy/dst",
        f"both passes must stage the activation through {xs_buf}",
    )
    gs_buf = _flat(load_g["dst"]) if load_g else ""
    xsq_buf = _flat(square["dst"])
    sqt_buf = _flat(rows["dst"])
    sq_buf = _flat(fill_stat["dst"])
    inv_buf = _flat(rsqrt["dst"])
    rs_buf = _flat(row_scale["dst"])
    gt_buf = _flat(gain["dst"]) if gain else ""
    st_buf = _flat(combine["dst"]) if combine else ""
    h_buf = _flat(normalize["dst"])

    # The RMSNorm chain: square -> row sum -> accumulate -> mean -> + eps -> rsqrt -> broadcast ->
    # gain -> combine -> normalize. Identical to the fused template's, with the GEMM replaced by a
    # store, which is the portability claim at the construct level.
    stat_stage, norm_stage = f"{xs_buf}[{ks}]", f"{xs_buf}[{kt}]"
    chain: tuple[tuple[Mapping, str, dict[str, Any]], ...] = (
        (square, f"{_STAT}/1/elementwise", {"src": stat_stage, "op": "mul", "operand": stat_stage}),
        (rows, f"{_STAT}/2/reduce", {"src": xsq_buf, "op": "add", "axis": "row"}),
        (
            accumulate,
            f"{_STAT}/3/elementwise",
            {"src": sqt_buf, "dst": sq_buf, "op": "add", "operand": sq_buf},
        ),
        (mean, "/body/2/elementwise", {"src": sq_buf, "dst": sq_buf}),
        (eps_step, "/body/3/elementwise", {"src": sq_buf, "dst": sq_buf, "op": "add"}),
        (rsqrt, "/body/4/elementwise", {"src": sq_buf, "op": "rsqrt"}),
        (
            row_scale,
            f"{_NORM}/{2 if gained else 1}/broadcast",
            {"src": inv_buf, "axis": "row"},
        ),
        *(
            (
                (gain, f"{_NORM}/3/broadcast", {"src": gs_buf, "axis": "col"}),
                (
                    combine,
                    f"{_NORM}/4/elementwise",
                    {"src": gt_buf, "op": "mul", "operand": rs_buf},
                ),
                (
                    normalize,
                    f"{_NORM}/5/elementwise",
                    {"src": norm_stage, "op": "mul", "operand": st_buf},
                ),
            )
            if gained
            else (
                (
                    normalize,
                    f"{_NORM}/2/elementwise",
                    {"src": norm_stage, "op": "mul", "operand": rs_buf},
                ),
            )
        ),
    )
    for step, pointer, wanted in chain:
        for key, value in wanted.items():
            got = step.get(key)
            _expect(
                _flat(got) == _flat(value) if isinstance(value, str) else got == value,
                f"{pointer}/{key}",
                f"expected {value!r}",
            )
    _expect(mean.get("op") in ("div", "scale"), "/body/2/elementwise/op", "expected div or scale")
    _expect(
        rows.get("init") in (None, 0.0),
        f"{_STAT}/2/reduce/init",
        "a row sum of squares starts at add's identity; a non-zero init would be added once per "
        "free-axis trip",
        "L-RESOURCE",
    )
    _expect(
        float(fill_stat.get("value", 0.0)) == 0.0,
        "/body/0/fill/value",
        "the row accumulator starts at add's identity",
        "L-RESOURCE",
    )
    _expect(_flat(store["src"]) == h_buf, f"{store_at}/src", f"expected {h_buf}")
    _expect(store.get("cast") == "f16", f"{store_at}/cast", "expected f16")

    # Tensors: X[M, K] and, when declared, the rank-1 gain G[K] in; H[M, K] out, all f16.
    x_name = _flat(stat_copy["src"]).split("[")[0]
    g_name = _flat(load_g["src"]).split("[")[0] if load_g else ""
    h_name = _flat(store["dst"]).split("[")[0]
    tensors = doc["tensors"]
    for name in (x_name, h_name, *((g_name,) if gained else ())):
        _expect(tensors.get(name, {}).get("dtype") == "f16", f"/tensors/{name}", "expected f16")
    _expect(tensors[h_name].get("out") is True, f"/tensors/{h_name}/out", "the store target")
    m, k = (str(d) for d in tensors[x_name]["shape"])
    if gained:
        _expect(
            [str(d) for d in tensors[g_name]["shape"]] == [k],
            f"/tensors/{g_name}/shape",
            f"the RMSNorm gain must be the rank-1 tensor [{k}]",
        )
    _expect(
        [str(d) for d in tensors[h_name]["shape"]] == [m, k],
        f"/tensors/{h_name}/shape",
        f"expected [{m}, {k}]",
    )
    _expect(
        _flat(load_x["src"]) == _flat(stat_copy["src"]).replace(f"{ks}*", f"{kt}*"),
        f"{_NORM}/0/copy/src",
        f"expected the second pass to re-stage {x_name} over {kt}",
    )

    # Slices: the template realizes the canonical block-tile slices only.
    def rows_of(name: str, var: str) -> str:
        return f"{name}[bm*tile.m:bm*tile.m+tile.m,{var}*tile.k:{var}*tile.k+tile.k]"

    canon = {
        f"{_STAT}/0/copy/src": (stat_copy["src"], rows_of(x_name, ks)),
        f"{_NORM}/0/copy/src": (load_x["src"], rows_of(x_name, kt)),
        f"{store_at}/dst": (store["dst"], rows_of(h_name, kt)),
    }
    if load_g:
        slice_g = f"{g_name}[{kt}*tile.k:{kt}*tile.k+tile.k]"
        canon[f"{_NORM}/1/copy/src"] = (load_g["src"], slice_g)
    for pointer, (written, want) in canon.items():
        _expect(_flat(written) == want, pointer, f"expected {want}")

    # Buffers. The staged tiles and the two row vectors are genuinely shared; the per-element
    # temporaries of the elementwise chain may declare either tier (see the module docstring).
    buffers = doc["buffers"]
    lifted: list[str] = []

    def buffer(name: str, tiers: tuple[str, ...], dtype: str, shape: tuple[int, ...]) -> dict:
        buf, where = buffers[name], f"/buffers/{name}"
        resolved = target.resolve_tier(str(buf.get("tier")))
        _expect(
            resolved in tiers,
            f"{where}/tier",
            f"expected {' or '.join(tiers)}, got {buf.get('tier')!r}",
        )
        _expect(buf.get("dtype") == dtype, f"{where}/dtype", f"expected {dtype}")
        got = tuple(const_int(d, tile, f"{where}/shape") for d in buf["shape"])
        _expect(got == shape, f"{where}/shape", f"expected {list(shape)}")
        if resolved == _SHARED and tiers is _LIFTABLE:
            lifted.append(name)
        return buf

    xs = buffer(xs_buf, (_SHARED,), "f16", (bm, bk))
    if gained:
        buffer(gs_buf, (_SHARED,), "f16", (bk,))
    buffer(sq_buf, (_SHARED,), "f32", (bm,))
    buffer(inv_buf, (_SHARED,), "f32", (bm,))
    buffer(sqt_buf, _LIFTABLE, "f32", (bm,))
    for name in (xsq_buf, rs_buf, h_buf, *((gt_buf, st_buf) if gained else ())):
        buffer(name, _LIFTABLE, "f32", (bm, bk))
    stages = const_int(xs.get("stages", 1), tile, f"/buffers/{xs_buf}/stages")
    _expect(stages >= 1, f"/buffers/{xs_buf}/stages", "at least one stage")
    stride = xs.get("stride") or [bk, 1]
    ldx = const_int(stride[0], tile, f"/buffers/{xs_buf}/stride/0")
    _expect(stride[1] == 1, f"/buffers/{xs_buf}/stride/1", "rows must be contiguous")
    chunk = target.chunk_bytes // 2
    _expect(
        ldx >= bk and ldx % chunk == 0,
        f"/buffers/{xs_buf}/stride/0",
        f"row stride must be >= {bk} and a multiple of {chunk}",
    )
    _expect(
        bk % chunk == 0,
        "/tile/k",
        f"the activation is staged in {target.chunk_bytes}-byte chunks, so tile.k must be a "
        f"multiple of {chunk}",
    )

    # Grid and trips: one block per tile of rows, one pass each over the normalized axis.
    grid = doc["grid"]
    _expect(set(grid) == {"bm", "bn"}, "/grid", "expected bm and bn")
    _expect(
        _flat(grid["bm"]) == _flat(f"ceil_div({m}, tile.m)"),
        "/grid/bm",
        f"expected ceil_div({m}, tile.m)",
    )
    _expect(
        _flat(grid["bn"]) == "1",
        "/grid/bn",
        "the normalized axis is swept by the two loops, so the region has one block per row tile",
    )
    for pointer, loop in (("/body/1/for/trips", stat_loop), ("/body/5/for/trips", norm_loop)):
        _expect(
            _flat(loop["trips"]) == _flat(f"ceil_div({k}, tile.k)"),
            pointer,
            f"expected ceil_div({k}, tile.k)",
        )

    # Placement: an elementwise chain has no matmul, so no worker tile -- only a worker count.
    place, where = _placement(doc, target)
    _expect(place, where, "required until DeviceSpec defaults land")
    _expect(not place.get("specialize"), f"{where}/specialize", "role specialization unsupported")
    workers_key = "warps" if "warps" in place else "workers"
    workers = place.get(workers_key)
    _expect(
        isinstance(workers, int) and not isinstance(workers, bool) and workers >= 1,
        f"{where}/{workers_key}",
        "expected a positive worker count; a vector region has no matmul, so no worker tile",
    )

    # The mean: a literal divisor is only sound while an `assume` pins the normalized extent.
    divisor = _float(mean.get("operand"), "/body/2/elementwise/operand", "the mean divisor")
    _expect(divisor > 0, "/body/2/elementwise/operand", "the mean divisor must be positive")
    pinned = _pinned_extent(doc.get("assume"), k)
    scale = divisor if mean["op"] == "scale" else 1.0 / divisor
    found = f"`{k} == {pinned}`" if pinned is not None else f"no `{k} == <int>` predicate"
    _expect(
        pinned is not None and abs(scale * pinned - 1.0) <= 1e-9,
        "/body/2/elementwise/operand",
        f"the mean over {k} is declared as a literal {mean['op']} by {divisor!r}; PKIR v0.2 cannot "
        f"name {k} as an operand, so that literal is only sound while `assume` pins {k}. Declare "
        f'`assume: ["{k} == <length>"]` for the same length this operand divides by '
        f"(`assume` carries {found})",
    )
    eps = _float(eps_step.get("operand"), "/body/3/elementwise/operand", "the rsqrt eps")
    _expect(eps >= 0, "/body/3/elementwise/operand", "eps must be non-negative")

    # `assume` -> host checks. A predicate over symbols this region's host entry cannot bind (it
    # sees only the activation's two extents) is *named*, in the source and in `meta`, never
    # silently dropped: the pin above is always over `k`, so the one the kernel depends on is
    # always checked.
    names = {m: "M", k: "K", "tile.m": "BM", "tile.n": "BN", "tile.k": "BK"}
    checked: list[tuple[str, str]] = []
    unchecked: list[str] = []
    for i, predicate in enumerate(doc.get("assume", []) or []):
        try:
            checked.append((to_cpp(predicate, names, f"/assume/{i}"), str(predicate)))
        except LoweringError:
            unchecked.append(str(predicate))

    # Provable out-of-extent reads (tiled_gemm.UnguardedRead). Both loops are pinned to
    # `ceil_div(K, tile.k)` and the grid to `ceil_div(M, tile.m)` by the checks above, so the spans
    # are the template's own and not the document's choice. A *declared* `assume` counts here even
    # when this host entry cannot bind its symbols, so `unchecked` is offered alongside `checked`:
    # the question is what the document promised, not what the generated host can re-check.
    promised = [*checked, *((" ", text) for text in unchecked)]
    # The template stages the activation with ONE emitted copy that both passes call, so it guards
    # that read only when both declare `pad: zero` -- and when either omits it, the emitted read is
    # unguarded for both passes. The conjunction is therefore what decides, and both pointers are
    # named, because both of those reads are the ones the kernel actually performs unguarded.
    pad_x = load_x.get("pad") == "zero" and stat_copy.get("pad") == "zero"
    pad_g = load_g is not None and load_g.get("pad") == "zero"
    x_axes = ((m, f"ceil_div({m}, tile.m)", tile["m"]), (k, f"ceil_div({k}, tile.k)", tile["k"]))
    copies: list[Copy] = [
        ("the activation", f"{_NORM}/0/copy", pad_x, x_axes),
        ("the activation", f"{_STAT}/0/copy", pad_x, x_axes),
    ]
    if load_g is not None:
        # The gain is the rank-1 `[K]` tensor, so the normalized axis is the only one it reads.
        copies.append(
            ("the gain", f"{_NORM}/1/copy", pad_g, ((k, f"ceil_div({k}, tile.k)", tile["k"]),))
        )
    unguarded = unguarded_reads(copies, promised)

    region = RmsNormRegion(
        kernel=kernel,
        tile=(tile["m"], tile["n"], tile["k"]),
        stages=stages,
        ldx=ldx,
        workers=int(workers),
        gained=gained,
        fill_stat=float(fill_stat.get("value", 0.0)),
        reduce_init=float(rows.get("init") or 0.0),
        mean_op=str(mean["op"]),
        mean_operand=divisor,
        pinned_k=int(pinned),
        eps=eps,
        async_copy=load_x.get("async") is True and stat_copy.get("async") is True,
        pad=(pad_x, pad_g),
        mask=store.get("mask") is True,
        stat_full_edge=f"{xs_buf}.full" in _slots(square, "wait") | _slots(rows, "wait"),
        stat_free_edge=f"{xs_buf}.free" in _slots(stat_copy, "wait"),
        scale_edge=f"{inv_buf}.full" in _slots(row_scale, "wait")
        or f"{xs_buf}.free" in _slots(load_x, "wait"),
        norm_full_edge=f"{xs_buf}.full" in _slots(normalize, "wait")
        or (gain is not None and f"{gs_buf}.full" in _slots(gain, "wait")),
        free_edge=bool(
            _slots(load_x, "wait") & {f"{xs_buf}.free"}
            or (load_g is not None and _slots(load_g, "wait") & {f"{gs_buf}.free"})
            or _slots(store, "signal") & {f"{xs_buf}.free"}
        ),
        assume=tuple(checked),
        unchecked_assume=tuple(unchecked),
        lifted=tuple(lifted),
        unguarded=unguarded,
    )
    _expect(
        region.threads <= target.max_threads_per_block,
        f"{where}/{workers_key}",
        "too many threads",
        "L-RESOURCE",
    )
    _expect(
        region.shared_bytes_aligned <= target.max_shared_bytes,
        "/buffers",
        f"{region.shared_bytes} B of shared memory exceeds the {target.max_shared_bytes} B "
        "per-block ceiling (memory_tiers.shared.max_per_block_bytes)",
        "L-RESOURCE",
    )
    return region


@dataclass(frozen=True)
class LoweredRmsNormKernel(LoweredKernel):
    """A `LoweredKernel` whose host entry takes the activation and, if declared, the gain."""

    #: Region facts worth recording in `lowered/GROUP.json` (contract §6-§7: never defaulted).
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def inputs(self) -> tuple[str, ...]:  # type: ignore[override]
        """The host entry's positional arguments (`difftest.groups.INPUTS_ATTR`)."""
        region = self.region
        assert isinstance(region, RmsNormRegion)
        return ("x", "g") if region.gained else ("x",)

    @property
    def prototype(self) -> str:
        """The host entry's C++ declaration, which `build()` hands to `load_inline`."""
        args = ", ".join(f"torch::Tensor {name}" for name in self.inputs)
        return f"torch::Tensor {self.function}({args});"

    def build(self):
        """Compile with nvcc and import; needs a CUDA toolchain, so tests call it on the GPU box."""
        from torch.utils.cpp_extension import load_inline

        return load_inline(
            name=self.name,
            cpp_sources=[self.prototype],
            cuda_sources=[self.source],
            functions=[self.function],
            extra_cuda_cflags=list(self.cuda_cflags),
            verbose=False,
        )


def region_meta(r: RmsNormRegion) -> dict[str, Any]:
    """What the artifact records about this region beyond the harness-owned keys."""
    return {
        "template": TEMPLATE,
        "passes": 2,
        "online_state": False,
        "gain": r.gained,
        "mean_divisor": r.mean_operand,
        "mean_op": r.mean_op,
        "pinned_axis": r.pinned_k,
        "eps": r.eps,
        "h_roundings_to_f16": 1,
        "registers_realized_from_scratch": list(r.lifted),
        "assume_not_checked_on_the_host": list(r.unchecked_assume),
        **unguarded_meta(r.unguarded),
    }


def lower(doc: Mapping, target: CudaTarget = SM86) -> LoweredRmsNormKernel:
    """Lower one standalone RMSNorm PKIR region to CUDA for `target` (contract §6)."""
    try:
        region = match(doc, target)
    except LoweringError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise LoweringError(
            "L-TEMPLATE", "", f"not a standalone RMSNorm region ({type(exc).__name__}: {exc})"
        ) from exc
    source = emit(region, target)
    digest = hashlib.sha256(source.encode()).hexdigest()[:12]
    flags = ("-O3", f"-gencode=arch=compute_{target.arch},code=sm_{target.arch}")
    return LoweredRmsNormKernel(
        f"nomad_{region.kernel}_{digest}", region.kernel, source, region, flags, region_meta(region)
    )


#: Host checks the gain adds: it is the rank-1 `[K]` tensor the document declares.
_GAIN_CHECKS = """  TORCH_CHECK(g.is_cuda() && g.scalar_type() == torch::kHalf,
              "g must be a float16 CUDA tensor");
  TORCH_CHECK(g.dim() == 1 && g.size(0) == x.size(1), "expected the RMSNorm gain g[K]");
  g = g.contiguous();
"""


def _gain(pad: bool, note: str = "") -> str:
    """One element of the per-K-tile gain copy, zero-filled past the tensor extent under `pad`."""
    if pad:
        return (
            "const bool ok = k0 + c < K;  // pad: zero\n      "
            "Gs[c] = ok ? G[k0 + c] : __float2half(0.0f);"
        )
    return f"Gs[c] = G[k0 + c];  // no pad declared: unguarded{note}"


def emit(r: RmsNormRegion, target: CudaTarget = SM86) -> str:
    """The CUDA C++ of one standalone RMSNorm region: two passes over the normalized axis."""
    full = "__syncthreads();  // stage s is visible to every worker"
    landed = "cp_async_wait<STAGES - 1>();  // this thread's stage-s copies landed\n    "
    store = "y[static_cast<size_t>(m0 + r) * K + k0 + c] = __float2half(h);"
    checks = "".join(
        f'  TORCH_CHECK({cpp}, "assume violated: {text}");\n' for cpp, text in r.assume
    )
    checks += "".join(
        f"  // assume `{text}`: not checkable from this entry, whose only extents are M and K\n"
        for text in r.unchecked_assume
    )
    dynamic = r.shared_bytes_aligned > target.static_shared_bytes
    parts = iter(r.smem_parts)
    decls: list[SmemDecl] = [("half", "Xs", "[STAGES][BM][LDX]", next(parts), 128)]
    if r.gained:
        decls.append(("half", "Gs", "[BK]", next(parts), 16))
    decls += [
        ("float", "sq", "[BM]", next(parts), 16),
        ("float", "inv", "[BM]", next(parts), 16),
    ]
    setup, smem_arg = smem_setup("rmsnorm_kernel", r.shared_bytes_aligned, dynamic)
    lifted = (
        "// Declared `scratch` and realized in registers (same worker produces and consumes them, "
        f"so\n// they are never read across workers): {', '.join(r.lifted)}."
        if r.lifted
        else "// Every per-element temporary of the chain is declared `register`."
    )
    notes = overhang_notes(r.unguarded, "the activation", "the gain")
    source = _CU.substitute(
        smem=smem_block(decls, dynamic),
        smem_setup=setup,
        smem_arg=smem_arg,
        kernel=r.kernel,
        target=target.name,
        lifted=lifted,
        bm=r.tile[0],
        bk=r.tile[2],
        threads=r.threads,
        stages=r.stages,
        ldx=r.ldx,
        chunk=target.chunk_bytes // 2,
        eps=f"{r.eps!r}f",
        load_x=_load(
            "Xs_st", "LDX", "X", "M", "m0", r.async_copy, r.pad[0], notes["the activation"]
        ),
        gain_param=", const half* __restrict__ G" if r.gained else "",
        gain_arg="\n      reinterpret_cast<const half*>(g.data_ptr<at::Half>()),"
        if r.gained
        else "",
        gain_entry=", torch::Tensor g" if r.gained else "",
        gain_checks=_GAIN_CHECKS if r.gained else "",
        load_g=f"""    for (int c = tid; c < BK; c += THREADS) {{
      {_gain(r.pad[1], notes["the gain"])}
    }}
"""
        if r.gained
        else "    // no gain is declared: pass two applies the row scale alone\n",
        scale="__half2float(Gs[c]) * inv[r];  // broadcast col x broadcast row"
        if r.gained
        else "inv[r];  // the broadcast row scale; this region declares no gain",
        fill_stat=f"{r.fill_stat!r}f",
        reduce_init=f"{r.reduce_init!r}f",
        mean=r.mean_cpp,
        commit="cp_async_commit();" if r.async_copy else "// no async copies: nothing to commit",
        drain="cp_async_wait<0>();  // drain pass 1 before pass 2 reuses a stage"
        if r.async_copy
        else "// no async copies: nothing to drain",
        stat_full_wait=(landed if r.async_copy else "") + full
        if r.stat_full_edge
        else "// the row reduction declares no `full` wait: none emitted",
        stat_free_wait="__syncthreads();  // activation `free`: the next prefetch may overwrite s"
        if r.stat_free_edge
        else "// the statistics copy declares no `free` wait: none emitted",
        scale_wait="__syncthreads();  // row scale `full`, and the stage pass two reuses"
        if r.scale_edge
        else "// neither the row scale nor the reused stage is waited on: none emitted",
        norm_full_wait=(landed if r.async_copy else "") + full
        if r.norm_full_edge
        else "// the normalization declares no `full` wait: none emitted",
        free_wait="__syncthreads();  // activation `free`: the next trip may overwrite the stage"
        if r.free_edge
        else "// the second-pass producers declare no `free` wait: none emitted",
        store=f"if (m0 + r < M && k0 + c < K) {store}" if r.mask else store,
        assume_checks=checks,
    )
    # Inserted rather than templated, so a region with nothing to warn about lowers to exactly the
    # bytes it did before (`tiled_gemm.overhang_banner`).
    banner = overhang_banner(r.unguarded)
    return source.replace("namespace {\n", f"namespace {{\n\n{banner}", 1) if banner else source


_CU = Template(r"""// PKIR kernel `$kernel` lowered for $target by nomad.lowering.cuda.
// Standalone RMSNorm, two passes over the normalized axis. The row statistic is fp32, `eps` is
// inside the rsqrt, and the normalized activation is rounded to f16 exactly once, at the store.
// Do not edit: change the PKIR document and lower again.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

#include <climits>
#include <cstdint>

namespace {

constexpr int BM = $bm, BK = $bk;  // tile
constexpr int THREADS = $threads;  // placement.workers warps
constexpr int STAGES = $stages;
constexpr int LDX = $ldx;          // row stride of the staged tile, padding kept (spec §8)
constexpr int CHUNK = $chunk;      // halves per 16-byte copy chunk
constexpr int CHUNKS_PER_ROW = BK / CHUNK;
constexpr float RMS_EPS = $eps;    // the `elementwise add` operand, inside the rsqrt

$lifted

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool pred) {
  const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int src_bytes = pred ? 16 : 0;  // 0 bytes read => the 16-byte destination is zero-filled
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(dst), "l"(gmem), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// The activation tile of one K-tile into one stage. Both passes stage through this buffer.
__device__ __forceinline__ void load_x(half* Xs_st, const half* __restrict__ X, int M, int K,
                                       int m0, int k0, int tid) {
#pragma unroll
  for (int i = 0; i < (BM * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BM * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    $load_x
  }
}

__global__ void __launch_bounds__(THREADS)
rmsnorm_kernel(const half* __restrict__ X$gain_param, half* __restrict__ y,
               int M, int K) {
$smem

  const int tid = threadIdx.x;
  const int m0 = blockIdx.y * BM;  // grid.bm on y; grid.bn is 1, so blockIdx.x is always 0
  const int k_tiles = (K + BK - 1) / BK;

  // ---- Pass 1: the row statistic over this block's whole K extent, accumulated in fp32.
  for (int r = tid; r < BM; r += THREADS) sq[r] = $fill_stat;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_x(&Xs[s][0][0], X, M, K, m0, s * BK, tid);
    $commit
  }
  for (int ks = 0; ks < k_tiles; ++ks) {
    const int s = ks % STAGES;
    const int kn = ks + STAGES - 1;
    if (kn < k_tiles) load_x(&Xs[kn % STAGES][0][0], X, M, K, m0, kn * BK, tid);
    $commit
    $stat_full_wait
    for (int r = tid; r < BM; r += THREADS) {
      float rowsum = $reduce_init;  // `reduce.init`, carried in the declared row tile
#pragma unroll
      for (int c = 0; c < BK; ++c) {
        const float v = __half2float(Xs[s][r][c]);  // the squares and their sum are fp32
        rowsum += v * v;
      }
      sq[r] = rowsum + sq[r];  // elementwise `add`: carry the row statistic across K-tiles
    }
    $stat_free_wait
  }
  $drain

  // ---- The row scale: rsqrt(mean(x^2) + eps), fp32, eps inside the rsqrt.
  for (int r = tid; r < BM; r += THREADS) {
    float ms = $mean;
    ms = ms + RMS_EPS;
    inv[r] = rsqrtf(ms);
  }
  $scale_wait

  // ---- Pass 2: re-stage the activation and the gain, broadcast both, normalize and store.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_x(&Xs[s][0][0], X, M, K, m0, s * BK, tid);
    $commit
  }
  for (int kt = 0; kt < k_tiles; ++kt) {
    const int s = kt % STAGES;
    const int k0 = kt * BK;
    const int kn = kt + STAGES - 1;
    if (kn < k_tiles) load_x(&Xs[kn % STAGES][0][0], X, M, K, m0, kn * BK, tid);
    $commit
$load_g    $norm_full_wait

    for (int i = tid; i < BM * BK; i += THREADS) {
      const int r = i / BK, c = i % BK;
      // The broadcast scale applied to the staged activation: one fp32 product, rounded to f16
      // exactly once by the store's `cast: f16`.
      const float scale = $scale
      const float h = __half2float(Xs[s][r][c]) * scale;
      $store
    }
    $free_wait
  }
}

}  // namespace

torch::Tensor $kernel(torch::Tensor x$gain_entry) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf, "x must be a float16 CUDA tensor");
  TORCH_CHECK(x.dim() == 2, "expected x[M, K]");
  x = x.contiguous();
$gain_checks  const int64_t M = x.size(0), K = x.size(1);
$assume_checks  TORCH_CHECK(M <= INT_MAX && K <= INT_MAX, "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned");
  auto y = torch::empty({M, K}, x.options());
  if (M == 0 || K == 0) return y;
$smem_setup  const dim3 grid(1u, static_cast<unsigned>((M + BM - 1) / BM));
  rmsnorm_kernel<<<grid, THREADS, $smem_arg, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),$gain_arg
      reinterpret_cast<half*>(y.data_ptr<at::Half>()), static_cast<int>(M), static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
""")
