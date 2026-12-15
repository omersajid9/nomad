"""PKIR -> CUDA template lowering for the fused RMSNorm -> GEMM region (`norm_gemm`).

`lower(doc)` matches a PKIR v0.2 document against the fused template and emits the CUDA C++ of a
torch extension computing

    h[i, k]   = x[i, k] * g[k] * rsqrt(mean_k(x[i, k]^2) + eps)      (RMSNorm)
    y[i, j]   = sum_k h[i, k] * w[j, k]                              (QKV / out projection)

as **one kernel**: the row statistic is reduced in a first pass over the block's K extent, turned
into a row scale by `elementwise rsqrt`, broadcast back over the tile, and applied while the second
pass stages the activation tile for the tensor cores. The normalized activation is therefore never
written to or read back from global memory, which is the whole point of the fusion; a standalone
GEMM cannot beat cuBLAS, a fused one removes a pass over the activations.

Numerics (pkir-spec §5's equivalence obligation):

* the row sum of squares accumulates in **fp32** (`float`), never in f16;
* `eps` is added **inside** the `rsqrt`, exactly as the reference `rsqrt(mean + eps)` does;
* `h` is computed in fp32 and rounded to f16 **exactly once** on its way into the mma operand tile
  (the two declared `elementwise mul` steps are realized as one fp32 product, which is at least as
  accurate as realizing each separately);
* the accumulator is fp32 and the store rounds to f16 once, as in the unfused template.

Rounding `h` once is the floor, not a choice: `capabilities.tensor_core_mma` takes f16 operands, so
a region declaring an f32 operand tile is a G1 `S-CAPABILITY` rejection. The oracle
(`reference.block.group_norm_gemm`) keeps `h` in fp32 because a fused region never materializes it,
so the two differ by exactly that one quantization -- an absolute error proportional to the
*operands*, which survives undiminished when the dot product cancels. That is what
`difftest.groups.GROUP_ATOL` bounds and `docs/tolerances.md` derives; it is also why this region's
G4 needs an operand-derived absolute floor and the unfused GEMM's does not. **Do not add a second
rounding on this path** (`__float2half(__float2half(x * g) * inv)` costs a factor of sqrt(2) that no
tolerance admitting the single rounding can see): the obligation lives here, in the emitted source,
not in the difftest.

Slot discipline of the gain copy: `Gs` is unstaged, so its `free` slot carries one credit, and the
per-K-tile copy into it acquires that credit on every trip of `kt`. The consumer -- the `broadcast`
that reads `Gs` into the gain tile -- must therefore `signal: [Gs.free]`, or the region as declared
has one credit against `ceil_div(K, tile.k)` acquisitions. G2 reports that as `V-DEADLOCK` at every
shape the region admits, including its own `assume: ["K == 1024"]` pin -- `verifier/shapes.py`
derives witnesses that *satisfy* an equality rather than probing a fixed two-tile ladder, so a pin
no longer leaves the credit checks un-instantiated. (It did until that fix, which is why an earlier
revision of this note claimed the pin *hid* the defect; it does not.) The
template matches on the broadcast's `src`/`axis` and not on its `signal`, so adding the release edge
leaves the emitted source byte-identical.

Like `tiled_gemm`, the template realizes what the document declares and nothing more
(docs/pkir-spec.md §8): a slot edge becomes a barrier only where a step waits on it, `pad: zero`
becomes the zero-filling copy predicate, `mask: true` the bounds-checked store, and `assume`
predicates become host-side `TORCH_CHECK`s.

**Known v0.2 expressiveness gap.** The mean divides the row sum of squares by the length of the
normalized axis, which is the runtime parameter `K`. PKIR v0.2 has no way to name a parameter as an
`elementwise` operand (`operand: "K"` is `S-SLICE`, since a string operand must be a declared tensor
or buffer), so the divisor has to be written as a literal. A literal divisor is only sound when the
document also *pins* that axis, so this template requires an `assume` of the form `K == <int>`
agreeing with the declared divisor and emits it as a host-side check. Lifting this needs a schema
change (a parameter-valued operand, or a `mean` reduce op); until then a region normalized over a
symbolic extent is reported as `L-TEMPLATE` at the operand rather than lowered to a kernel whose
constant silently disagrees with `K`.
"""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from string import Template
from typing import Any, ClassVar

from nomad.lowering.common import LoweringError, const_int, to_cpp
from nomad.lowering.cuda.tiled_gemm import (
    SM86,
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
    _worker_unit,
    overhang_banner,
    overhang_notes,
    smem_block,
    smem_setup,
    unguarded_meta,
    unguarded_reads,
)

#: JSON Pointer prefixes of the two loop bodies, for located diagnostics.
_STAT = "/body/1/for/body"
_GEMM = "/body/6/for/body"


@dataclass(frozen=True)
class FusedNormGemmRegion:
    """What the fused template needs from a matched document."""

    kernel: str
    tile: tuple[int, int, int]  # (tile.m, tile.n, tile.k)
    stages: int
    ldx: int
    lda: int
    ldb: int
    ldc: int
    warps: tuple[int, int]  # worker grid (along M, along N)
    fill_stat: float  # `fill` of the row-statistic accumulator
    fill_acc: float  # `fill` of the matmul accumulator
    reduce_init: float  # `reduce.init`, or the identity of `add`
    mean_op: str  # "div" | "scale"
    mean_operand: float  # the declared divisor / multiplier
    pinned_k: int  # the `assume`-pinned length of the normalized axis
    eps: float  # the `elementwise add` operand inside the rsqrt
    async_copy: tuple[bool, bool]  # per operand copy (X, W)
    pad: tuple[bool, bool, bool]  # per copy (X, W, G)
    mask: bool
    stat_full_edge: bool  # the row reduction waits on the activation stage's `full` slot
    stat_free_edge: bool  # the statistics copy waits on its `free` slot
    scale_edge: bool  # the second pass waits on the row scale / on the stage it reuses
    norm_full_edge: bool  # the normalization waits on the staged activation (or the gain)
    operand_full_edge: bool  # the matmul waits on the normalized operand tile's `full` slot
    free_edge: bool  # a second-pass producer waits on its `free` slot
    out_edge: bool  # the output store waits on the epilogue buffer's `full` slot
    trips: tuple[str, str]  # C++ trip counts (statistics pass, GEMM pass)
    grid: tuple[str, str]  # C++ (along M, along N)
    assume: tuple[tuple[str, str], ...]  # (C++ predicate, PKIR text)
    #: Reads this template must emit unguarded even though they provably leave the tensor
    #: (`tiled_gemm.UnguardedRead`). Empty is an answer, not an absence.
    unguarded: tuple[UnguardedRead, ...] = ()

    @property
    def threads(self) -> int:
        return self.warps[0] * self.warps[1] * SM86.threads_per_warp

    @property
    def smem_parts(self) -> tuple[int, ...]:
        """Shared bytes per buffer, in declaration order (docs/pkir-spec.md §6's footprint)."""
        bm, bn, bk = self.tile
        return (
            2 * self.stages * bm * self.ldx,  # Xs: the staged activation tile
            2 * bm * self.lda,  # As: the normalized operand tile
            2 * self.stages * bn * self.ldb,  # Bs: the staged weight tile
            2 * bk,  # Gs: the gain slice
            4 * bm,  # sq: the row sum of squares
            4 * bm,  # inv: the row scale
            4 * bm * self.ldc,  # Cs: the epilogue tile
        )

    @property
    def shared_bytes(self) -> int:
        """Shared memory: both staged tiles, the operand tile, the gain and the row vectors."""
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


def _float(value: Any, pointer: str, what: str) -> float:
    """A numeric (non-boolean) literal operand, or a located `L-TEMPLATE`."""
    _expect(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        pointer,
        f"{what} must be a numeric literal; PKIR v0.2 cannot name a parameter here",
    )
    return float(value)


def _pinned_extent(assume: Any, param: str) -> int | None:
    """The integer `n` of an `assume` predicate `param == n` (or `n == param`), else `None`."""
    for text in assume or []:
        try:
            node = ast.parse(str(text), mode="eval").body
        except SyntaxError:
            continue
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            continue
        if not isinstance(node.ops[0], ast.Eq):
            continue
        sides = (node.left, node.comparators[0])
        names = [s.id for s in sides if isinstance(s, ast.Name)]
        values = [
            s.value
            for s in sides
            if isinstance(s, ast.Constant)
            and isinstance(s.value, int)
            and not isinstance(s.value, bool)
        ]
        if names == [param] and len(values) == 1:
            return int(values[0])
    return None


def _staged(ref: str, var: str, pointer: str) -> str:
    """The buffer name of a staged reference `name[var]`, or a located `L-TEMPLATE`."""
    match = re.fullmatch(rf"(\w+)\[{re.escape(var)}\]", _flat(ref))
    _expect(match, pointer, f"expected a staged buffer indexed by {var}")
    return match.group(1)


def match(doc: Mapping, target: CudaTarget = SM86) -> FusedNormGemmRegion:
    """Read a fused RMSNorm -> GEMM region from a PKIR document, or raise where it differs."""
    _expect(doc.get("pkir") == 0, "/pkir", "the template reads PKIR revision 0")
    kernel = str(doc.get("kernel", ""))
    _expect(re.fullmatch(r"[A-Za-z_]\w*", kernel), "/kernel", "must be a C identifier")
    tile = {k: const_int(v, {}, f"/tile/{k}") for k, v in doc["tile"].items()}
    _expect(set(tile) == {"m", "n", "k"}, "/tile", "expected tile.m, tile.n, tile.k")
    bm, bn, bk = tile["m"], tile["n"], tile["k"]

    body = doc["body"]
    _expect(
        len(body) == 9,
        "/body",
        "expected fill, for, elementwise, elementwise, elementwise, fill, for, copy, copy",
    )
    fill_stat = _step(body, 0, "fill", "/body")
    stat_loop = _step(body, 1, "for", "/body")
    mean = _step(body, 2, "elementwise", "/body")
    eps_step = _step(body, 3, "elementwise", "/body")
    rsqrt = _step(body, 4, "elementwise", "/body")
    fill_acc = _step(body, 5, "fill", "/body")
    gemm_loop = _step(body, 6, "for", "/body")
    to_shared = _step(body, 7, "copy", "/body")
    store = _step(body, 8, "copy", "/body")

    stat = stat_loop["body"]
    _expect(len(stat) == 4, _STAT, "expected copy, elementwise, reduce, elementwise")
    stat_copy = _step(stat, 0, "copy", _STAT)
    square = _step(stat, 1, "elementwise", _STAT)
    rows = _step(stat, 2, "reduce", _STAT)
    accumulate = _step(stat, 3, "elementwise", _STAT)
    ks = stat_loop["var"]

    gemm = gemm_loop["body"]
    _expect(
        len(gemm) == 8,
        _GEMM,
        "expected copy, copy, copy, broadcast, broadcast, elementwise, elementwise, matmul",
    )
    load_x = _step(gemm, 0, "copy", _GEMM)
    load_w = _step(gemm, 1, "copy", _GEMM)
    load_g = _step(gemm, 2, "copy", _GEMM)
    row_scale = _step(gemm, 3, "broadcast", _GEMM)
    gain = _step(gemm, 4, "broadcast", _GEMM)
    combine = _step(gemm, 5, "elementwise", _GEMM)
    normalize = _step(gemm, 6, "elementwise", _GEMM)
    mm = _step(gemm, 7, "matmul", _GEMM)
    kt = gemm_loop["var"]

    # Buffers are identified from the steps that name them, so the document chooses the names.
    xs_buf = _staged(load_x["dst"], kt, f"{_GEMM}/0/copy/dst")
    _expect(
        _flat(stat_copy["dst"]) == f"{xs_buf}[{ks}]",
        f"{_STAT}/0/copy/dst",
        f"both passes must stage the activation through {xs_buf}",
    )
    b_buf = _staged(mm["b"], kt, f"{_GEMM}/7/matmul/b")
    _expect(
        _flat(load_w["dst"]) == f"{b_buf}[{kt}]",
        f"{_GEMM}/1/copy/dst",
        f"expected {b_buf}[{kt}]",
    )
    _expect(mm.get("transpose_b") is True, f"{_GEMM}/7/matmul/transpose_b", "only W[N, K] operands")

    a_buf = _flat(normalize["dst"])
    _expect(_flat(mm["a"]) == a_buf, f"{_GEMM}/7/matmul/a", f"expected the normalized tile {a_buf}")
    gs_buf = _flat(load_g["dst"])
    xsq_buf = _flat(square["dst"])
    sqt_buf = _flat(rows["dst"])
    sq_buf = _flat(fill_stat["dst"])
    inv_buf = _flat(rsqrt["dst"])
    rs_buf = _flat(row_scale["dst"])
    gt_buf = _flat(gain["dst"])
    st_buf = _flat(combine["dst"])
    acc = _flat(mm["acc"])
    c_buf = _flat(to_shared["dst"])

    # The RMSNorm chain: square -> row sum -> accumulate -> mean -> + eps -> rsqrt -> broadcast.
    stat_stage, gemm_stage = f"{xs_buf}[{ks}]", f"{xs_buf}[{kt}]"
    chain: tuple[tuple[Mapping, str, dict[str, Any]], ...] = (
        (
            square,
            f"{_STAT}/1/elementwise",
            {"src": stat_stage, "op": "mul", "operand": stat_stage},
        ),
        (rows, f"{_STAT}/2/reduce", {"src": xsq_buf, "op": "add", "axis": "row"}),
        (
            accumulate,
            f"{_STAT}/3/elementwise",
            {"src": sqt_buf, "dst": sq_buf, "op": "add", "operand": sq_buf},
        ),
        (mean, "/body/2/elementwise", {"src": sq_buf, "dst": sq_buf}),
        (eps_step, "/body/3/elementwise", {"src": sq_buf, "dst": sq_buf, "op": "add"}),
        (rsqrt, "/body/4/elementwise", {"src": sq_buf, "op": "rsqrt"}),
        (row_scale, f"{_GEMM}/3/broadcast", {"src": inv_buf, "axis": "row"}),
        (gain, f"{_GEMM}/4/broadcast", {"src": gs_buf, "axis": "col"}),
        (combine, f"{_GEMM}/5/elementwise", {"src": gt_buf, "op": "mul", "operand": rs_buf}),
        (
            normalize,
            f"{_GEMM}/6/elementwise",
            {"src": gemm_stage, "op": "mul", "operand": st_buf},
        ),
    )
    for step, pointer, wanted in chain:
        for field, value in wanted.items():
            got = step.get(field)
            _expect(
                _flat(got) == _flat(value) if isinstance(value, str) else got == value,
                f"{pointer}/{field}",
                f"expected {value!r}",
            )
    _expect(mean.get("op") in ("div", "scale"), "/body/2/elementwise/op", "expected div or scale")
    _expect(_flat(fill_acc["dst"]) == acc, "/body/5/fill/dst", f"expected {acc}")
    _expect(_flat(to_shared["src"]) == acc, "/body/7/copy/src", f"expected {acc}")
    _expect(_flat(store["src"]) == c_buf, "/body/8/copy/src", f"expected {c_buf}")
    _expect(store.get("cast") == "f16", "/body/8/copy/cast", "expected f16")

    # Tensors: X[M, K], the rank-1 gain G[K] and W[N, K] in, Y[M, N] out, all f16.
    x_name = _flat(load_x["src"]).split("[")[0]
    g_name = _flat(load_g["src"]).split("[")[0]
    w_name = _flat(load_w["src"]).split("[")[0]
    y_name = _flat(store["dst"]).split("[")[0]
    tensors = doc["tensors"]
    for name in (x_name, g_name, w_name, y_name):
        _expect(tensors.get(name, {}).get("dtype") == "f16", f"/tensors/{name}", "expected f16")
    _expect(tensors[y_name].get("out") is True, f"/tensors/{y_name}/out", "the store target")
    m, k = (str(d) for d in tensors[x_name]["shape"])
    n, k_w = (str(d) for d in tensors[w_name]["shape"])
    _expect(k_w == k, f"/tensors/{w_name}/shape", f"expected [N, {k}]")
    _expect(
        [str(d) for d in tensors[g_name]["shape"]] == [k],
        f"/tensors/{g_name}/shape",
        f"the RMSNorm gain must be the rank-1 tensor [{k}]",
    )
    _expect([str(d) for d in tensors[y_name]["shape"]] == [m, n], f"/tensors/{y_name}/shape", "")
    _expect(set(doc["params"]) == {m, n, k}, "/params", f"expected exactly {m}, {n}, {k}")

    # Slices: the template realizes the canonical block-tile slices only.
    def rows_of(name: str, axis: str, var: str) -> str:
        block = f"b{axis}*tile.{axis}"
        return f"{name}[{block}:{block}+tile.{axis},{var}*tile.k:{var}*tile.k+tile.k]"

    canon = {
        f"{_STAT}/0/copy/src": rows_of(x_name, "m", ks),
        f"{_GEMM}/0/copy/src": rows_of(x_name, "m", kt),
        f"{_GEMM}/1/copy/src": rows_of(w_name, "n", kt),
        f"{_GEMM}/2/copy/src": f"{g_name}[{kt}*tile.k:{kt}*tile.k+tile.k]",
        "/body/8/copy/dst": f"{y_name}[bm*tile.m:bm*tile.m+tile.m,bn*tile.n:bn*tile.n+tile.n]",
    }
    written = {
        f"{_STAT}/0/copy/src": stat_copy["src"],
        f"{_GEMM}/0/copy/src": load_x["src"],
        f"{_GEMM}/1/copy/src": load_w["src"],
        f"{_GEMM}/2/copy/src": load_g["src"],
        "/body/8/copy/dst": store["dst"],
    }
    for pointer, want in canon.items():
        _expect(_flat(written[pointer]) == want, pointer, f"expected {want}")

    buffers = doc["buffers"]

    def buffer(name: str, tier: str, dtype: str, shape: tuple[int, ...]) -> dict:
        buf, where = buffers[name], f"/buffers/{name}"
        resolved = target.resolve_tier(str(buf.get("tier")))
        _expect(resolved == tier and buf.get("dtype") == dtype, where, f"{tier} {dtype}")
        got = tuple(const_int(d, tile, f"{where}/shape") for d in buf["shape"])
        _expect(got == shape, f"{where}/shape", f"expected {list(shape)}")
        return buf

    def row_stride(name: str, buf: dict, row: int, multiple: int) -> int:
        stride = buf.get("stride") or [row, 1]
        ld = const_int(stride[0], tile, f"/buffers/{name}/stride/0")
        _expect(stride[1] == 1, f"/buffers/{name}/stride/1", "rows must be contiguous")
        _expect(
            ld >= row and ld % multiple == 0,
            f"/buffers/{name}/stride/0",
            f"row stride must be >= {row} and a multiple of {multiple}",
        )
        return ld

    xs = buffer(xs_buf, "shared", "f16", (bm, bk))
    a = buffer(a_buf, "shared", "f16", (bm, bk))
    b = buffer(b_buf, "shared", "f16", (bn, bk))
    buffer(gs_buf, "shared", "f16", (bk,))
    buffer(sq_buf, "shared", "f32", (bm,))
    buffer(inv_buf, "shared", "f32", (bm,))
    buffer(sqt_buf, "register", "f32", (bm,))
    for name in (xsq_buf, rs_buf, gt_buf, st_buf):
        buffer(name, "register", "f32", (bm, bk))
    buffer(acc, "register", "f32", (bm, bn))
    c = buffer(c_buf, "shared", "f32", (bm, bn))
    stages = const_int(xs.get("stages", 1), tile, f"/buffers/{xs_buf}/stages")
    b_stages = const_int(b.get("stages", 1), tile, f"/buffers/{b_buf}/stages")
    _expect(b_stages == stages >= 1, f"/buffers/{b_buf}/stages", f"must equal {xs_buf}.stages")
    _expect(
        a.get("stages") is None,
        f"/buffers/{a_buf}/stages",
        "the normalized operand tile is produced and consumed in the same trip, so it is unstaged",
    )

    # Placement: worker grid from warp_tile.mma; MMA shape, chunk width and ldm rules from target.
    place, where = _placement(doc, target)
    _expect(place, where, "required until DeviceSpec defaults land")
    _expect(not place.get("specialize"), f"{where}/specialize", "role specialization unsupported")
    unit, unit_where = _worker_unit(place, where)
    wm, wn = (const_int(e, tile, unit_where) for e in unit[:2])
    mma_m, mma_n, mma_k = target.mma
    chunk = target.chunk_bytes // 2
    _expect(bm % wm == 0 and bn % wn == 0, unit_where, "must divide the tile")
    _expect(
        wm % mma_m == 0 and wn % mma_n == 0,
        unit_where,
        f"must be a multiple of the {mma_m}x{mma_n} MMA shape",
    )
    _expect(bk % mma_k == 0 and bk % chunk == 0, "/tile/k", f"must be a multiple of {mma_k}")
    warps = (bm // wm, bn // wn)
    workers = place.get("warps", place.get("workers"))
    workers_key = "warps" if "warps" in place else "workers"
    _expect(warps[0] * warps[1] == workers, f"{where}/{workers_key}", f"expected {warps}")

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

    names = {m: "M", n: "N", k: "K", "tile.m": "BM", "tile.n": "BN", "tile.k": "BK"}
    pad = (
        # One emitted activation copy serves both passes, so it is guarded only when both declare
        # the key -- and when either omits it, both of those reads are unguarded. See
        # `tiled_gemm.UnguardedRead` for why a compound extent such as `B * S` is not reported.
        load_x.get("pad") == "zero" and stat_copy.get("pad") == "zero",
        load_w.get("pad") == "zero",
        load_g.get("pad") == "zero",
    )
    assume = tuple(
        (to_cpp(p, names, f"/assume/{i}"), str(p)) for i, p in enumerate(doc.get("assume", []))
    )
    stat_span, gemm_span = str(stat_loop["trips"]), str(gemm_loop["trips"])
    row = (m, str(doc["grid"]["bm"]), bm)
    unguarded = unguarded_reads(
        (
            ("the activation", f"{_GEMM}/0/copy", pad[0], (row, (k, gemm_span, bk))),
            ("the activation", f"{_STAT}/0/copy", pad[0], (row, (k, stat_span, bk))),
            (
                "the weight",
                f"{_GEMM}/1/copy",
                pad[1],
                ((n, str(doc["grid"]["bn"]), bn), (k, gemm_span, bk)),
            ),
            # The gain is the rank-1 `[K]` tensor: the normalized axis is all it reads.
            ("the gain", f"{_GEMM}/2/copy", pad[2], ((k, gemm_span, bk),)),
        ),
        assume,
    )
    region = FusedNormGemmRegion(
        kernel=kernel,
        tile=(bm, bn, bk),
        stages=stages,
        ldx=row_stride(xs_buf, xs, bk, max(target.ldm_multiple_f16, chunk)),
        lda=row_stride(a_buf, a, bk, max(target.ldm_multiple_f16, chunk)),
        ldb=row_stride(b_buf, b, bk, max(target.ldm_multiple_f16, chunk)),
        ldc=row_stride(c_buf, c, bn, target.ldm_multiple_f32),
        warps=warps,
        fill_stat=float(fill_stat.get("value", 0.0)),
        fill_acc=float(fill_acc.get("value", 0.0)),
        reduce_init=float(rows.get("init") or 0.0),
        mean_op=str(mean["op"]),
        mean_operand=divisor,
        pinned_k=int(pinned),
        eps=eps,
        async_copy=(load_x.get("async") is True, load_w.get("async") is True),
        pad=pad,
        mask=store.get("mask") is True,
        stat_full_edge=f"{xs_buf}.full" in _slots(square, "wait") | _slots(rows, "wait"),
        stat_free_edge=f"{xs_buf}.free" in _slots(stat_copy, "wait"),
        scale_edge=f"{inv_buf}.full" in _slots(row_scale, "wait")
        or f"{xs_buf}.free" in _slots(load_x, "wait"),
        norm_full_edge=f"{xs_buf}.full" in _slots(normalize, "wait")
        or f"{gs_buf}.full" in _slots(gain, "wait"),
        operand_full_edge=f"{a_buf}.full" in _slots(mm, "wait"),
        free_edge=bool(
            _slots(normalize, "wait") & {f"{a_buf}.free"}
            or _slots(load_w, "wait") & {f"{b_buf}.free"}
            or _slots(load_g, "wait") & {f"{gs_buf}.free"}
        ),
        out_edge=f"{c_buf}.full" in _slots(store, "wait"),
        trips=(
            to_cpp(stat_loop["trips"], names, "/body/1/for/trips"),
            to_cpp(gemm_loop["trips"], names, "/body/6/for/trips"),
        ),
        grid=tuple(to_cpp(doc["grid"][g], names, f"/grid/{g}") for g in ("bm", "bn")),
        assume=assume,
        unguarded=unguarded,
    )
    _expect(set(doc["grid"]) == {"bm", "bn"}, "/grid", "expected bm and bn")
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


class LoweredFusedKernel(LoweredKernel):
    """A `LoweredKernel` whose host entry takes the gain tensor as well."""

    inputs: ClassVar[tuple[str, ...]] = ("x", "g", "w")

    def build(self):
        """Compile with nvcc and import; needs a CUDA toolchain, so tests call it on the GPU box."""
        from torch.utils.cpp_extension import load_inline

        return load_inline(
            name=self.name,
            cpp_sources=[
                f"torch::Tensor {self.function}(torch::Tensor x, torch::Tensor g, torch::Tensor w);"
            ],
            cuda_sources=[self.source],
            functions=[self.function],
            extra_cuda_cflags=list(self.cuda_cflags),
            verbose=False,
        )


def lower(doc: Mapping, target: CudaTarget = SM86) -> LoweredFusedKernel:
    try:
        region = match(doc, target)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise LoweringError(
            "L-TEMPLATE", "", f"not a fused RMSNorm -> GEMM region ({type(exc).__name__}: {exc})"
        ) from exc
    source = emit(region, target)
    digest = hashlib.sha256(source.encode()).hexdigest()[:12]
    flags = ("-O3", f"-gencode=arch=compute_{target.arch},code=sm_{target.arch}")
    return LoweredFusedKernel(
        f"nomad_{region.kernel}_{digest}",
        region.kernel,
        source,
        region,
        flags,
        unguarded_meta(region.unguarded),
    )


def _gain(pad: bool, note: str = "") -> str:
    """One element of the per-K-tile gain copy, zero-filled past the tensor extent under `pad`."""
    if pad:
        return (
            "const bool ok = k0 + c < K;  // pad: zero\n"
            "      Gs[c] = ok ? G[k0 + c] : __float2half(0.0f);"
        )
    return f"Gs[c] = G[k0 + c];  // no pad declared: unguarded{note}"


def emit(r: FusedNormGemmRegion, target: CudaTarget = SM86) -> str:
    any_async = any(r.async_copy)
    full = "__syncthreads();  // stage s is visible to every warp"
    landed = "cp_async_wait<STAGES - 1>();  // this thread's stage-s copies landed\n    "
    store = "y[static_cast<size_t>(m0 + r) * N + n0 + c] = __float2half(Cs[r][c]);"
    checks = "".join(
        f'  TORCH_CHECK({cpp}, "assume violated: {text}");\n' for cpp, text in r.assume
    )
    dynamic = r.shared_bytes_aligned > target.static_shared_bytes
    decls: list[SmemDecl] = [
        ("half", "Xs", "[STAGES][BM][LDX]", r.smem_parts[0], 128),
        ("half", "As", "[BM][LDA]", r.smem_parts[1], 128),
        ("half", "Bs", "[STAGES][BN][LDB]", r.smem_parts[2], 128),
        ("half", "Gs", "[BK]", r.smem_parts[3], 16),
        ("float", "sq", "[BM]", r.smem_parts[4], 16),
        ("float", "inv", "[BM]", r.smem_parts[5], 16),
        ("float", "Cs", "[BM][LDC]", r.smem_parts[6], 128),
    ]
    setup, smem_arg = smem_setup("norm_gemm_kernel", r.shared_bytes_aligned, dynamic)
    notes = overhang_notes(r.unguarded, "the activation", "the weight", "the gain")
    source = _CU.substitute(
        smem=smem_block(decls, dynamic),
        smem_setup=setup,
        smem_arg=smem_arg,
        kernel=r.kernel,
        target=target.name,
        bm=r.tile[0],
        bn=r.tile[1],
        bk=r.tile[2],
        mma_m=target.mma[0],
        mma_n=target.mma[1],
        mma_k=target.mma[2],
        warps_m=r.warps[0],
        warps_n=r.warps[1],
        warp_size=target.threads_per_warp,
        stages=r.stages,
        ldx=r.ldx,
        lda=r.lda,
        ldb=r.ldb,
        ldc=r.ldc,
        chunk=target.chunk_bytes // 2,
        eps=f"{r.eps!r}f",
        load_x=_load(
            "Xs_st", "LDX", "X", "M", "m0", r.async_copy[0], r.pad[0], notes["the activation"]
        ),
        load_w=_load(
            "Bs_st", "LDB", "W", "N", "n0", r.async_copy[1], r.pad[1], notes["the weight"]
        ),
        load_g=_gain(r.pad[2], notes["the gain"]),
        fill_stat=f"{r.fill_stat!r}f",
        fill_acc=f"{r.fill_acc!r}f",
        reduce_init=f"{r.reduce_init!r}f",
        mean=r.mean_cpp,
        stat_trips=r.trips[0],
        trips=r.trips[1],
        commit="cp_async_commit();" if any_async else "// no async copies: nothing to commit",
        drain="cp_async_wait<0>();  // drain pass 1 before pass 2 reuses a stage"
        if any_async
        else "// no async copies: nothing to drain",
        stat_full_wait=(landed if any_async else "") + full
        if r.stat_full_edge
        else "// the row reduction declares no `full` wait: none emitted",
        stat_free_wait="__syncthreads();  // activation `free`: the next prefetch may overwrite s"
        if r.stat_free_edge
        else "// the statistics copy declares no `free` wait: none emitted",
        scale_wait="__syncthreads();  // row scale `full`, and the stage the GEMM pass reuses"
        if r.scale_edge
        else "// neither the row scale nor the reused stage is waited on: none emitted",
        norm_full_wait=(landed if any_async else "") + full
        if r.norm_full_edge
        else "// the normalization declares no `full` wait: none emitted",
        operand_full_wait="__syncthreads();  // operand `full`: the normalized tile is published"
        if r.operand_full_edge
        else "// the matmul declares no `full` wait on the normalized tile: none emitted",
        free_wait="__syncthreads();  // operand `free`: the next trip may overwrite the tiles"
        if r.free_edge
        else "// the second-pass producers declare no `free` wait: none emitted",
        out_wait="__syncthreads();  // epilogue `full`: every warp's fragments are in Cs"
        if r.out_edge
        else "// the store declares no `full` wait: none emitted",
        store=f"if (m0 + r < M && n0 + c < N) {store}" if r.mask else store,
        assume_checks=checks,
        grid_m=r.grid[0],
        grid_n=r.grid[1],
    )
    # Inserted rather than templated, so a region with nothing to warn about lowers to exactly the
    # bytes it did before (`tiled_gemm.overhang_banner`).
    banner = overhang_banner(r.unguarded)
    return source.replace("namespace {\n", f"namespace {{\n\n{banner}", 1) if banner else source


_CU = Template(r"""// PKIR kernel `$kernel` lowered for $target by nomad.lowering.cuda.
// Fused RMSNorm -> GEMM. Do not edit: change the PKIR document and lower again.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <climits>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int BM = $bm, BN = $bn, BK = $bk;                  // tile
constexpr int MMA_M = $mma_m, MMA_N = $mma_n, MMA_K = $mma_k;  // capabilities.tensor_core_mma
constexpr int WARPS_M = $warps_m, WARPS_N = $warps_n;          // placement.$target.warp_tile
constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
constexpr int FM = WM / MMA_M, FN = WN / MMA_N;
constexpr int THREADS = WARPS_M * WARPS_N * $warp_size;
constexpr int STAGES = $stages;
constexpr int LDX = $ldx, LDA = $lda, LDB = $ldb, LDC = $ldc;  // row strides, padding kept (§8)
constexpr int CHUNK = $chunk;                      // halves per 16-byte copy chunk
constexpr int CHUNKS_PER_ROW = BK / CHUNK;
constexpr float RMS_EPS = $eps;  // the `elementwise add` operand, inside the rsqrt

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

// The weight tile of one K-tile into one stage.
__device__ __forceinline__ void load_w(half* Bs_st, const half* __restrict__ W, int N, int K,
                                       int n0, int k0, int tid) {
#pragma unroll
  for (int i = 0; i < (BN * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BN * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    $load_w
  }
}

__global__ void __launch_bounds__(THREADS)
norm_gemm_kernel(const half* __restrict__ X, const half* __restrict__ G,
                 const half* __restrict__ W, half* __restrict__ y, int M, int N, int K) {
$smem

  const int tid = threadIdx.x;
  const int warp = tid / $warp_size;
  const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;  // grid.bm on y, grid.bn on x
  const int stat_tiles = $stat_trips;
  const int k_tiles = $trips;

  // ---- Pass 1: the RMSNorm row statistic over this block's whole K extent, accumulated in fp32.
  for (int r = tid; r < BM; r += THREADS) sq[r] = $fill_stat;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < stat_tiles) load_x(&Xs[s][0][0], X, M, K, m0, s * BK, tid);
    $commit
  }
  for (int ks = 0; ks < stat_tiles; ++ks) {
    const int s = ks % STAGES;
    const int kn = ks + STAGES - 1;
    if (kn < stat_tiles) load_x(&Xs[kn % STAGES][0][0], X, M, K, m0, kn * BK, tid);
    $commit
    $stat_full_wait
    for (int r = tid; r < BM; r += THREADS) {
      float rowsum = $reduce_init;  // reduce.init
#pragma unroll
      for (int c = 0; c < BK; ++c) {
        const float v = __half2float(Xs[s][r][c]);  // squares and the sum are fp32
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

  // ---- Pass 2: the tiled GEMM over the normalized activation tile.
  wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], $fill_acc);

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) {
      load_x(&Xs[s][0][0], X, M, K, m0, s * BK, tid);
      load_w(&Bs[s][0][0], W, N, K, n0, s * BK, tid);
    }
    $commit
  }

  for (int kt = 0; kt < k_tiles; ++kt) {
    const int s = kt % STAGES;
    const int k0 = kt * BK;
    const int kn = kt + STAGES - 1;
    if (kn < k_tiles) {
      load_x(&Xs[kn % STAGES][0][0], X, M, K, m0, kn * BK, tid);
      load_w(&Bs[kn % STAGES][0][0], W, N, K, n0, kn * BK, tid);
    }
    $commit
    for (int c = tid; c < BK; c += THREADS) {
      $load_g
    }
    $norm_full_wait

    // The broadcast row scale and gain applied to the staged activation: the product is formed in
    // fp32 and rounded to f16 exactly once, on its way into the mma operand tile.
    for (int i = tid; i < BM * BK; i += THREADS) {
      const int r = i / BK, c = i % BK;
      const float scale = __half2float(Gs[c]) * inv[r];  // broadcast col x broadcast row
      As[r][c] = __float2half(__half2float(Xs[s][r][c]) * scale);
    }
    $operand_full_wait

#pragma unroll
    for (int kk = 0; kk < BK; kk += MMA_K) {
      wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, half, wmma::row_major> a[FM];
      wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, half, wmma::col_major> b[FN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(a[i], &As[warp_m * WM + i * MMA_M][kk], LDA);
#pragma unroll
      for (int j = 0; j < FN; ++j)
        wmma::load_matrix_sync(b[j], &Bs[s][warp_n * WN + j * MMA_N][kk], LDB);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    $free_wait
  }

#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j)
      wmma::store_matrix_sync(&Cs[warp_m * WM + i * MMA_M][warp_n * WN + j * MMA_N], acc[i][j],
                              LDC, wmma::mem_row_major);
  $out_wait
  for (int idx = tid; idx < BM * BN; idx += THREADS) {
    const int r = idx / BN, c = idx % BN;
    $store
  }
}

}  // namespace

torch::Tensor $kernel(torch::Tensor x, torch::Tensor g, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && g.is_cuda() && w.is_cuda(), "x, g and w must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && g.scalar_type() == torch::kHalf &&
                  w.scalar_type() == torch::kHalf,
              "x, g and w must be float16");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "expected x[M,K], w[N,K]");
  TORCH_CHECK(g.dim() == 1 && g.size(0) == x.size(1), "expected the RMSNorm gain g[K]");
  x = x.contiguous();
  g = g.contiguous();
  w = w.contiguous();
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
$assume_checks  TORCH_CHECK(M <= INT_MAX && N <= INT_MAX && K <= INT_MAX, "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "x and w must be 16-byte aligned");
  auto y = torch::empty({M, N}, x.options());
  if (M == 0 || N == 0) return y;
$smem_setup  const dim3 grid(static_cast<unsigned>($grid_n), static_cast<unsigned>($grid_m));
  norm_gemm_kernel<<<grid, THREADS, $smem_arg, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(g.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(w.data_ptr<at::Half>()),
      reinterpret_cast<half*>(y.data_ptr<at::Half>()), static_cast<int>(M), static_cast<int>(N),
      static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
""")
