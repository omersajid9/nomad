"""PKIR -> CUDA template lowering for the fused SDPA region with an online softmax (`sdpa`).

`lower(doc)` matches a PKIR v0.3 document against the online-softmax template of
`examples/sdpa.pkir.yaml` / `examples/sdpa_causal.pkir.yaml` and emits the CUDA C++ of a torch
extension computing

    o[i, :] = sum_j softmax_j(scale * q[i, :] . k[j, :]) * v[j, :]

in **one pass over the keys**: the running row max `m`, running row sum `l` and running output
`acc` are the document's `carry: true` buffers, and every K-trip `rescale`s them by
`alpha = exp(m_prev - m_new)` before folding in the new key tile (contract §10.1/§10.2). That is
flash-attention's schedule, and it is driven entirely by what the document declares -- the tiers,
the stages, the trip count, the slot edges and the optional `mask` all come from the PKIR.

**What the three §10 constructs become on sm86.**

* `carry: true` -- the tier is *read from the document*, not assumed (contract §10.1 is explicit
  that "register-resident" is the CUDA realization, not the contract). The reference region puts
  `m` and `l` in `scratch` and `acc` in `accumulator`, so here they become two shared f32 row
  vectors declared outside the K-loop and a per-worker array of `wmma` accumulator fragments. A
  document that declared `m`/`l` in the `register` role would be a different realization and is
  reported, not silently re-tiered.
* `rescale` -- realized directly as a read-modify-write by a per-row factor, never as
  `broadcast` + `elementwise mul`: the row vector `alpha` is read at the point of use and no
  tile-shaped copy of it is ever materialized. For the carried *accumulator* the factor has to
  reach fragment elements whose row index the WMMA API does not expose, so the rescale is realized
  by `store_matrix_sync` -> scale the rows this worker owns -> `load_matrix_sync` through the
  declared epilogue tile, inside one warp. That round trip is this template's main cost and the
  first thing a hand-written kernel would remove (by using the `mma.sync` fragment layout, which
  is not part of the public API).
* `mask` -- the predicate is printed to C++ over *global* coordinates with the `index` names bound
  to the tile-local row and column, exactly as §10.3 specifies, and applied where the predicate is
  **false**. Dropping the `mask` step removes the guard from the emitted source; the causal
  document's truncated trip count (`(bm*tile.m + tile.m) / tile.n`) is read from the document's
  `for`, so the schedule obligation §10.3 states travels with the document too.

**Numerics (pkir-spec §5), and where each rounding happens.**

* The scores, the row statistics (`m`, `l`, `alpha`, the two row reductions) and the output
  accumulator are all **fp32**: both `matmul`s use an `f32` WMMA accumulator and every vector step
  is `float` arithmetic.
* The score path rounds to f16 **once**, at `copy {src: Pf, dst: Ph, cast: f16}` -- the
  `__float2half` in the operand-tile write, which is the only conversion on `P`'s way into the
  second `matmul`.
* `Q`, `K` and `V` are f16 in memory and are never converted at all: they are copied to shared
  memory as halves and consumed directly as WMMA operands, so those paths carry **zero** roundings
  of this kernel's making.
* The store rounds to f16 **once**, in the `__float2half` of the epilogue copy.
* `exp` is realized with `__expf`, whose relative error is far inside the
  `capabilities.transcendental.max_rel_error` bound (1e-3) the document's `elementwise exp` is
  gated on and G4's tolerance is justified against.
* The final `rescale ... op: div` is emitted as an fp32 **division** by the carried row sum, not a
  multiplication by a reciprocal.

**The attention scale is a document fact, not a template default.** `GROUP_REFERENCES[("sdpa",)]`
scales the scores by `1/sqrt(head_dim)` *before* the softmax; the normative examples score
`Q.K^T` unscaled (see `harness/templates.py`'s docstring: with a symbolic head dimension the
scaffold cannot write the constant and declines to invent one). This template therefore accepts an
**optional** `elementwise {src: Sc, dst: Sc, op: scale|mul, operand: <float>}` immediately after the
score matmul and realizes it on the score tile, in fp32, before the row max and before the
exponential -- which is where a *row scale* has to be applied, since softmax is invariant under a
shared row offset but not under a row scale. When the document declares no such step the emitted
kernel scores unscaled, which is what the document says and is **not** what the reference computes.

Like `tiled_gemm` and `fused_norm_gemm`, the template realizes what the document declares and
nothing more (docs/pkir-spec.md §8): a slot edge becomes a barrier only where a step waits on it,
`pad: zero` becomes the zero-filling copy predicate, `mask: true` the bounds-checked store, `async`
the `cp.async` pipeline, and `assume` host-side `TORCH_CHECK`s. In the other direction, exactly one
declared slot in the reference region has **no** realization and it is named here rather than
quietly dropped: `wait: [Qs.free]` on the query copy, which is the first and only write to a
loop-invariant buffer, so there is no prior consumer to drain and no barrier the edge could become.
Every other declared `wait` in the region becomes a barrier, and removing it removes that barrier.

**A contract finding, not a workaround: §10's vector steps carry no slots, and four barriers per
trip have no document edge to come from.** `copy`, `matmul` and the staged loads all take `wait` and
`signal`, and every one of those edges is realized here. The v0.3 vector steps -- `reduce`,
`broadcast`, `elementwise`, `rescale`, `mask` -- do not, and `examples/sdpa*.pkir.yaml` accordingly
declare none on any of them. A single-worker realization would not care, but this region's
`placement` declares four, and then two handoffs in the K-loop genuinely need a block barrier:

1. **register tier -> scratch tier.** sm86 has no row-addressable accumulator tier (a WMMA
   fragment's element-to-row mapping is not public API), so a `reduce ... axis: row` over a
   register-tier score tile has to pass through shared memory first, and the worker that *wrote*
   a score is not the worker that *reduces* its row.
2. **row vectors read across workers.** `mnew`, `alpha` and the carried `l` are `[tile.m]` vectors
   produced by one worker's rows and read by all four on the next step.

So the emitted loop carries four `__syncthreads()` that no `wait` in the document accounts for.
They are commented `realization fence` in the source and are never attributed to a document edge,
and the consequence is stated plainly: **the mutation study has no slot-mutation sensitivity on the
vector steps of this region** -- deleting a slot from a `reduce` cannot change the emitted source,
because there is no slot there to delete. Only the matmul/copy edges are mutable, and those are the
ones `tests/unit/test_lowering_sdpa.py` exercises. Whether v0.4 should give the vector steps slots
is a contract question (the cost is that a single-worker backend would then declare edges it does
not need); either way, nothing here silently invents a document edge to cover the gap.

**Two covered index-map forms.** The same region serves two groups, and the template matches the
canonical slices of each exactly:

* `head` -- four 4-D `[batch, heads, seq, head_dim]` tensors, which is what
  `examples/sdpa*.pkir.yaml` and the `single` `sdpa` group declare. Host entry `f(q, k, v)`.
* `flat` -- one 2-D `qkv[(batch seq), (part head dim)]` plus a 2-D output, which is what the
  `attention` group declares with the head split and merge folded into its index maps. Host entry
  `f(qkv)`.

The `flat` form has one honest limitation. Its host entry takes the group's single input tensor, so
`B`, `S` and `H` have to be recovered from that tensor's two extents: `H` follows from
`cols / 3 / tile.k`, but the `(B, S)` factorization of the row count does not follow from anything,
and the host needs both to size the launch grid `grid.bm = ceil_div(S, tile.m)`. The template
therefore requires an `assume` pinning *one* of them (`S == <int>` or `B == <int>`) and emits it as
a host check -- the same rule, and the same reason, as the fused template's pinned `K`. Without one
it reports a located `L-TEMPLATE` naming the repair rather than lowering a kernel whose geometry is
a guess.
"""

from __future__ import annotations

import ast
import hashlib
import math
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
from nomad.pkir.expr import ExprError, parse_expr

#: JSON Pointer prefix of the K-loop body, for located diagnostics.
_LOOP = "/body/4/for/body"

#: The fixed tail of the K-loop: the step kinds of the fifteen steps that follow the score matmul
#: and its two optional modifiers, in document order.
_TAIL: tuple[str, ...] = (
    "reduce",  # rowmax(S)
    "elementwise",  # m_new = max(rowmax, m)
    "elementwise",  # dmax  = m - m_new
    "elementwise",  # alpha = exp(dmax)
    "broadcast",  # m_new over the score tile
    "elementwise",  # P = S - m_new
    "elementwise",  # P = exp(P)
    "reduce",  # rowsum(P)
    "rescale",  # l *= alpha
    "elementwise",  # l = rowsum(P) + l
    "rescale",  # acc *= alpha
    "copy",  # P -> the f16 mma operand tile
    "layout",  # V^T
    "matmul",  # acc += P . V
    "copy",  # m = m_new
)

_PRED_ARITH = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%"}
_PRED_CMP = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


@dataclass(frozen=True)
class SdpaRegion:
    """What the online-softmax template needs from a matched document."""

    kernel: str
    tile: tuple[int, int, int]  # (tile.m = query rows, tile.n = keys per trip, tile.k = head dim)
    stages: int
    warps: tuple[int, int]  # worker grid, from worker_tile.unit over the carried accumulator
    #: Row strides, in elements, of (Qs, Ks, Vs, Vt, Pf, Ph, C) -- the declared padding, kept (§8).
    strides: tuple[int, int, int, int, int, int, int]
    form: str  # "head" (four 4-D tensors) | "flat" (one 2-D qkv tensor)
    tensors: tuple[str, ...]  # the host entry's tensor arguments, in order
    out_tensor: str
    params: tuple[str, str, str, str]  # the document's (batch, seq, model, heads) param names
    pinned: tuple[str, int] | None  # the `flat` form's assume-pinned extent, (param, value)
    #: `fill` values of (m, l, acc, Sc), in document order.
    fill: tuple[float, float, float, float]
    scale: float | None  # the optional `elementwise scale` on the score tile
    mask: tuple[str, str] | None  # (C++ predicate, C++ value written where it is false)
    async_copy: tuple[bool, bool, bool]  # per operand copy (Q, K, V)
    pad: tuple[bool, bool, bool]
    store_mask: bool
    score_full_edge: bool  # the score matmul waits on an operand `full` slot
    vs_full_edge: bool  # the transpose waits on the staged value tile's `full` slot
    vt_free_edge: bool  # the transpose waits on its destination's `free` slot
    ph_free_edge: bool  # the operand-tile copy waits on its `free` slot
    operand_full_edge: bool  # the output matmul waits on an operand `full` slot
    stage_free_edge: bool  # a staged operand copy waits on its `free` slot
    out_edge: bool  # the store waits on the epilogue buffer's `full` slot
    trips: str  # C++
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
        """Shared bytes per emitted buffer, in declaration order (pkir-spec §6's footprint).

        `mt`, the declared broadcast of the running row max over the score tile, is **not** in this
        list: the broadcast is realized at the point of use, so the factor never becomes a
        tile-shaped buffer. That is the same fusion `fused_norm_gemm` performs on its three
        broadcast tiles, and it is why the emitted footprint is smaller than the document's.
        """
        bm, bn, bk = self.tile
        ldq, ldk, ldv, ldvt, ldpf, ldph, ldc = self.strides
        return (
            2 * bm * ldq,  # Qs: the loop-invariant query tile
            2 * self.stages * bn * ldk,  # Ks
            2 * self.stages * bn * ldv,  # Vs
            2 * bk * ldvt,  # Vt: the transposed value tile
            4 * bm * ldpf,  # Pf: the f32 score / probability tile
            2 * bm * ldph,  # Ph: the f16 mma operand tile
            *(4 * bm for _ in range(7)),  # rmax, mnew, dmax, alpha, rsum, m, l
            4 * bm * ldc,  # C: the epilogue tile, also the accumulator rescale's staging
        )

    @property
    def shared_bytes(self) -> int:
        return sum(self.smem_parts)

    @property
    def shared_bytes_aligned(self) -> int:
        """`shared_bytes` with each buffer rounded up to 16 B, which is what a launch asks."""
        return sum(-(-part // 16) * 16 for part in self.smem_parts)


def _cfloat(value: Any, pointer: str, what: str) -> str:
    """A C++ float literal for a PKIR numeric value, including `-.inf`."""
    _expect(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        pointer,
        f"{what} must be a numeric literal",
    )
    number = float(value)
    _expect(not math.isnan(number), pointer, f"{what} must not be NaN")
    if math.isinf(number):
        return "-INFINITY" if number < 0 else "INFINITY"
    return f"{number!r}f"


def _pinned(assume: Any, param: str) -> int | None:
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


def _affine_cpp(node: ast.expr, names: Mapping[str, str], pointer: str, text: str) -> str:
    """Print one affine sub-expression of a `where` predicate as C++ over `names`."""
    match node:
        case ast.Constant(value=int() as value) if not isinstance(value, bool):
            return str(value)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _PRED_ARITH:
            a, b = (_affine_cpp(side, names, pointer, text) for side in (left, right))
            return f"({a} {_PRED_ARITH[type(op)]} {b})"
        case ast.UnaryOp(op=ast.UAdd(), operand=operand):
            return _affine_cpp(operand, names, pointer, text)
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return f"(-{_affine_cpp(operand, names, pointer, text)})"
        case ast.Call(func=ast.Name(id="ceil_div"), args=[left, right]):
            a, b = (_affine_cpp(side, names, pointer, text) for side in (left, right))
            return f"(({a} + {b} - 1) / {b})"
        case ast.Call(func=ast.Name(id=("min" | "max") as call), args=[left, right]):
            a, b = (_affine_cpp(side, names, pointer, text) for side in (left, right))
            return f"{call}({a}, {b})"
        case ast.Name(id=name) if name in names:
            return names[name]
        case ast.Attribute(value=ast.Name(id="tile"), attr=attr) if f"tile.{attr}" in names:
            return names[f"tile.{attr}"]
    available = ", ".join(sorted(names))
    raise LoweringError(
        "L-TEMPLATE",
        pointer,
        f"{text!r} uses a name or operation this template cannot print; the names in scope are "
        f"{available} (contract §10.3 allows the `index` names, `params`, `tile.*`, `bm`/`bn` and "
        "enclosing loop variables)",
    )


def _predicate_cpp(text: Any, names: Mapping[str, str], pointer: str) -> str:
    """Print a PKIR `where` predicate as a C++ boolean expression (contract §10.3)."""
    try:
        tree = parse_expr(str(text), where=pointer)
    except ExprError as exc:
        raise LoweringError("L-TEMPLATE", pointer, str(exc)) from exc

    def predicate(node: ast.expr) -> str:
        match node:
            case ast.BoolOp(op=ast.And(), values=values):
                return "(" + " && ".join(predicate(value) for value in values) + ")"
            case ast.BoolOp(op=ast.Or(), values=values):
                return "(" + " || ".join(predicate(value) for value in values) + ")"
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                return f"(!{predicate(operand)})"
            case ast.Compare(left=left, ops=[op], comparators=[right]) if type(op) in _PRED_CMP:
                a, b = (_affine_cpp(side, names, pointer, str(text)) for side in (left, right))
                return f"({a} {_PRED_CMP[type(op)]} {b})"
        raise LoweringError(
            "L-TEMPLATE",
            pointer,
            f"`where` must be a predicate -- a comparison, or `&&`/`||`/`!` over comparisons -- "
            f"but {str(text)!r} is an arithmetic expression",
        )

    return predicate(tree.body)


def _staged(ref: Any, var: str, pointer: str) -> str:
    """The buffer name of a staged reference `name[var]`, or a located `L-TEMPLATE`."""
    found = re.fullmatch(rf"(\w+)\[{re.escape(var)}\]", _flat(ref))
    _expect(found, pointer, f"expected a staged buffer indexed by {var}")
    assert found is not None  # _expect raises
    return found.group(1)


def _grid_names(doc: Mapping) -> tuple[str, str, str]:
    """`(batch, seq, heads)`, read from the grid (`ceil_div(S, tile.m)` by `B * H`).

    The grid is where the geometry of an attention region is stated, so the template reads the
    parameter names from there instead of assuming the spelling `S`/`H`.
    """
    rows = re.fullmatch(r"ceil_div\((\w+),tile\.m\)", _flat(doc["grid"]["bm"]))
    _expect(rows, "/grid/bm", "expected ceil_div(<sequence length>, tile.m)")
    planes = re.fullmatch(r"(\w+)\*(\w+)", _flat(doc["grid"]["bn"]))
    _expect(planes, "/grid/bn", "expected <batch> * <heads>: one block per (batch, head) plane")
    assert rows is not None and planes is not None  # _expect raises
    return planes.group(1), rows.group(1), planes.group(2)


def _head_slice(tensor: str, heads: str, rows: str, count: str) -> str:
    """One (batch, head) plane's tile of a `b h s d` tensor (`harness/templates._head_slice`)."""
    return _flat(
        f"{tensor}[bn / {heads} : bn / {heads} + 1, bn % {heads} : bn % {heads} + 1, "
        f"{rows} : {rows} + {count}, 0 : tile.k]"
    )


def _flat_slice(tensor: str, heads: str, seq: str, rows: str, count: str, part: int) -> str:
    """The same tile of a flattened `(b s) (t h d)` tensor (`harness/templates._flat_slice`)."""
    row = f"(bn / {heads}) * {seq} + {rows}"
    head = f"bn % {heads}" if part == 0 else f"bn % {heads} + {part} * {heads}"
    col = f"({head}) * tile.k"
    return _flat(f"{tensor}[{row} : {row} + {count}, {col} : {col} + tile.k]")


def match(doc: Mapping, target: CudaTarget = SM86) -> SdpaRegion:
    """Read an online-softmax SDPA region from a PKIR document, or raise where it differs."""
    _expect(doc.get("pkir") == 0, "/pkir", "the template reads PKIR revision 0")
    kernel = str(doc.get("kernel", ""))
    _expect(re.fullmatch(r"[A-Za-z_]\w*", kernel), "/kernel", "must be a C identifier")
    tile = {k: const_int(v, {}, f"/tile/{k}") for k, v in doc["tile"].items()}
    _expect(set(tile) == {"m", "n", "k"}, "/tile", "expected tile.m, tile.n, tile.k")
    bm, bn, bk = tile["m"], tile["n"], tile["k"]

    # ---- the step sequence ------------------------------------------------------------------
    body = doc["body"]
    _expect(
        len(body) == 8,
        "/body",
        "expected `copy, fill, fill, fill, for, rescale, copy, copy`: the loop-invariant query "
        "tile, the three carried initializations, the K-loop, the normalizing rescale and the two "
        f"epilogue copies; this body has {len(body)} top-level steps",
    )
    load_q = _step(body, 0, "copy", "/body")
    fill_m = _step(body, 1, "fill", "/body")
    fill_l = _step(body, 2, "fill", "/body")
    fill_acc = _step(body, 3, "fill", "/body")
    loop = _step(body, 4, "for", "/body")
    normalize = _step(body, 5, "rescale", "/body")
    to_shared = _step(body, 6, "copy", "/body")
    store = _step(body, 7, "copy", "/body")

    inner = loop["body"]
    kt = loop["var"]
    _expect(
        len(inner) in (19, 20, 21),
        _LOOP,
        "expected `copy, copy, fill, matmul` then the fifteen online-softmax steps, with an "
        "optional `elementwise` score scale and an optional `mask` between them; this loop body "
        f"has {len(inner)} steps",
    )
    load_k = _step(inner, 0, "copy", _LOOP)
    load_v = _step(inner, 1, "copy", _LOOP)
    fill_sc = _step(inner, 2, "fill", _LOOP)
    score = _step(inner, 3, "matmul", _LOOP)
    sc_buf = _flat(fill_sc["dst"])

    # The two optional modifiers of the score tile, in the only order they can be applied in: a
    # row *scale* has to reach the exponential's argument, and a `-inf` mask survives either way.
    cursor, scale_step, mask_step = 4, None, None
    step = inner[cursor] if cursor < len(inner) else {}
    if list(step) == ["elementwise"] and _flat(step["elementwise"].get("dst")) == sc_buf:
        scale_step = step["elementwise"]
        cursor += 1
    step = inner[cursor] if cursor < len(inner) else {}
    if list(step) == ["mask"]:
        mask_step = step["mask"]
        cursor += 1
    tail = inner[cursor:]
    _expect(
        len(tail) == len(_TAIL),
        f"{_LOOP}/{cursor}",
        f"expected the {len(_TAIL)} online-softmax steps `{', '.join(_TAIL)}` from here on",
    )
    steps = [_step(tail, i, kind, f"{_LOOP}/{cursor}") for i, kind in enumerate(_TAIL)]
    (
        rowmax,
        running_max,
        delta,
        alpha_step,
        broadcast,
        subtract,
        exponential,
        rowsum,
        rescale_l,
        accumulate_l,
        rescale_acc,
        to_operand,
        transpose,
        output,
        carry_max,
    ) = steps
    base = f"{_LOOP}/{cursor}"

    # ---- buffer names, taken from the steps that name them ------------------------------------
    qs_buf = _flat(load_q["dst"])
    ks_buf = _staged(load_k["dst"], kt, f"{_LOOP}/0/copy/dst")
    vs_buf = _staged(load_v["dst"], kt, f"{_LOOP}/1/copy/dst")
    m_buf, l_buf, acc_buf = (_flat(fill["dst"]) for fill in (fill_m, fill_l, fill_acc))
    rmax_buf = _flat(rowmax["dst"])
    mnew_buf = _flat(running_max["dst"])
    dmax_buf = _flat(delta["dst"])
    alpha_buf = _flat(alpha_step["dst"])
    mt_buf = _flat(broadcast["dst"])
    pf_buf = _flat(subtract["dst"])
    rsum_buf = _flat(rowsum["dst"])
    ph_buf = _flat(to_operand["dst"])
    vt_buf = _flat(transpose["dst"])
    c_buf = _flat(to_shared["dst"])

    # ---- the online-softmax chain, field by field ---------------------------------------------
    chain: tuple[tuple[Mapping, str, dict[str, Any]], ...] = (
        (score, f"{_LOOP}/3/matmul", {"acc": sc_buf, "a": qs_buf, "b": f"{ks_buf}[{kt}]"}),
        (rowmax, f"{base}/0/reduce", {"src": sc_buf, "dst": rmax_buf, "op": "max", "axis": "row"}),
        (
            running_max,
            f"{base}/1/elementwise",
            {"src": rmax_buf, "op": "max", "operand": m_buf},
        ),
        (delta, f"{base}/2/elementwise", {"src": m_buf, "op": "sub", "operand": mnew_buf}),
        (alpha_step, f"{base}/3/elementwise", {"src": dmax_buf, "op": "exp"}),
        (broadcast, f"{base}/4/broadcast", {"src": mnew_buf, "axis": "row"}),
        (subtract, f"{base}/5/elementwise", {"src": sc_buf, "op": "sub", "operand": mt_buf}),
        (exponential, f"{base}/6/elementwise", {"src": pf_buf, "dst": pf_buf, "op": "exp"}),
        (rowsum, f"{base}/7/reduce", {"src": pf_buf, "dst": rsum_buf, "op": "add", "axis": "row"}),
        (rescale_l, f"{base}/8/rescale", {"dst": l_buf, "factor": alpha_buf, "axis": "row"}),
        (
            accumulate_l,
            f"{base}/9/elementwise",
            {"src": rsum_buf, "dst": l_buf, "op": "add", "operand": l_buf},
        ),
        (rescale_acc, f"{base}/10/rescale", {"dst": acc_buf, "factor": alpha_buf, "axis": "row"}),
        (to_operand, f"{base}/11/copy", {"src": pf_buf, "dst": ph_buf, "cast": "f16"}),
        (
            transpose,
            f"{base}/12/layout",
            {"src": f"{vs_buf}[{kt}]", "kind": "transpose", "perm": [1, 0]},
        ),
        (output, f"{base}/13/matmul", {"acc": acc_buf, "a": ph_buf, "b": vt_buf}),
        (carry_max, f"{base}/14/copy", {"src": mnew_buf, "dst": m_buf}),
        (
            normalize,
            "/body/5/rescale",
            {"dst": acc_buf, "factor": l_buf, "axis": "row", "op": "div"},
        ),
        (to_shared, "/body/6/copy", {"src": acc_buf, "dst": c_buf}),
        (store, "/body/7/copy", {"src": c_buf, "cast": "f16"}),
    )
    for declared, pointer, wanted in chain:
        for field, value in wanted.items():
            got = declared.get(field)
            ok = _flat(got) == _flat(value) if isinstance(value, str) else got == value
            _expect(ok, f"{pointer}/{field}", f"expected {value!r}")
    for matmul, pointer in ((score, f"{_LOOP}/3/matmul"), (output, f"{base}/13/matmul")):
        _expect(
            matmul.get("transpose_b") is True, f"{pointer}/transpose_b", "only K[N, D] operands"
        )
    for step_, pointer in ((rescale_l, f"{base}/8"), (rescale_acc, f"{base}/10")):
        _expect(
            step_.get("op", "mul") == "mul",
            f"{pointer}/rescale/op",
            "the per-trip rescale of the carried state is a multiply by exp(m_prev - m_new)",
        )

    # ---- the carry declarations: the whole point of the region (contract §10.1) ----------------
    buffers = doc["buffers"]
    for name in (m_buf, l_buf, acc_buf):
        _expect(
            buffers.get(name, {}).get("carry") is True,
            f"/buffers/{name}/carry",
            f"{name} holds running state that survives every K-trip, so it must declare "
            "`carry: true`; without it the document says the value is re-initialized per trip, "
            "which is a different program (contract §10.1)",
        )
        _expect(
            buffers[name].get("stages") is None,
            f"/buffers/{name}/stages",
            "a carried buffer cannot also be staged (contract §10.1)",
        )

    # ---- tensors and index maps ---------------------------------------------------------------
    tensors = doc["tensors"]
    grid_batch, seq, heads = _grid_names(doc)
    q_name = _flat(load_q["src"]).split("[")[0]
    k_name = _flat(load_k["src"]).split("[")[0]
    v_name = _flat(load_v["src"]).split("[")[0]
    o_name = _flat(store["dst"]).split("[")[0]
    for name in (q_name, k_name, v_name, o_name):
        _expect(name in tensors, f"/tensors/{name}", "the slice names an undeclared tensor")
        _expect(tensors[name].get("dtype") == "f16", f"/tensors/{name}/dtype", "expected f16")
    _expect(tensors[o_name].get("out") is True, f"/tensors/{o_name}/out", "the store target")
    rank = len(tensors[q_name]["shape"])
    _expect(
        rank in (2, 4),
        f"/tensors/{q_name}/shape",
        "expected either a 4-D [batch, heads, seq, head_dim] tensor or the flattened 2-D "
        "[(batch seq), (part head dim)] layout",
    )
    form = "head" if rank == 4 else "flat"

    if form == "head":
        _expect(
            len({q_name, k_name, v_name, o_name}) == 4,
            "/tensors",
            "the 4-D form reads three distinct tensors and writes a fourth",
        )
        shape = [_flat(part) for part in tensors[q_name]["shape"]]
        batch, head_dim = shape[0], shape[3]
        _expect(
            shape[1] == heads and shape[2] == seq,
            f"/tensors/{q_name}/shape",
            f"expected [<batch>, {heads}, {seq}, <head dim>] to agree with the grid",
        )
        model = re.fullmatch(rf"(\w+)/{re.escape(heads)}", head_dim)
        _expect(
            model,
            f"/tensors/{q_name}/shape/3",
            f"expected the head dimension as <model dim>/{heads}",
        )
        assert model is not None  # _expect raises
        dim = model.group(1)
        for name in (k_name, v_name, o_name):
            _expect(
                [_flat(part) for part in tensors[name]["shape"]] == shape,
                f"/tensors/{name}/shape",
                f"expected {tensors[q_name]['shape']}",
            )
        canon = {
            f"{_LOOP}/0/copy/src": _head_slice(k_name, heads, f"{kt}*tile.n", "tile.n"),
            f"{_LOOP}/1/copy/src": _head_slice(v_name, heads, f"{kt}*tile.n", "tile.n"),
            "/body/0/copy/src": _head_slice(q_name, heads, "bm*tile.m", "tile.m"),
            "/body/7/copy/dst": _head_slice(o_name, heads, "bm*tile.m", "tile.m"),
        }
        pinned: tuple[str, int] | None = None
    else:
        _expect(
            q_name == k_name == v_name and o_name != q_name,
            "/tensors",
            "the flattened form reads q, k and v as three parts of one tensor and writes another",
        )
        shape = [_flat(part) for part in tensors[q_name]["shape"]]
        rows_expr = re.fullmatch(r"(\w+)\*(\w+)", shape[0])
        cols_expr = re.fullmatch(r"3\*(\w+)", shape[1])
        _expect(rows_expr, f"/tensors/{q_name}/shape/0", "expected <batch> * <sequence length>")
        _expect(cols_expr, f"/tensors/{q_name}/shape/1", "expected 3 * <model dim>: q | k | v")
        assert rows_expr is not None and cols_expr is not None  # _expect raises
        batch, dim = rows_expr.group(1), cols_expr.group(1)
        _expect(
            rows_expr.group(2) == seq,
            f"/tensors/{q_name}/shape/0",
            f"expected <batch> * {seq} to agree with the grid",
        )
        _expect(
            [_flat(part) for part in tensors[o_name]["shape"]] == [f"{batch}*{seq}", dim],
            f"/tensors/{o_name}/shape",
            f"expected [{batch} * {seq}, {dim}]",
        )
        keys = f"{kt}*tile.n"
        canon = {
            f"{_LOOP}/0/copy/src": _flat_slice(q_name, heads, seq, keys, "tile.n", 1),
            f"{_LOOP}/1/copy/src": _flat_slice(q_name, heads, seq, keys, "tile.n", 2),
            "/body/0/copy/src": _flat_slice(q_name, heads, seq, "bm*tile.m", "tile.m", 0),
            "/body/7/copy/dst": _flat_slice(o_name, heads, seq, "bm*tile.m", "tile.m", 0),
        }
        extent = _pinned(doc.get("assume"), seq)
        extent_param = seq
        if extent is None:
            extent, extent_param = _pinned(doc.get("assume"), batch), batch
        _expect(
            extent is not None and extent > 0,
            "/assume",
            f"the flattened form's host entry takes one tensor, so the launch grid "
            f"`ceil_div({seq}, tile.m)` x `{batch} * {heads}` has to be recovered from "
            f"`{q_name}`'s two extents alone: {heads} follows from its column count and tile.k, "
            f"but the ({batch}, {seq}) split of its row count does not follow from anything. "
            f'Declare `assume: ["{seq} == <length>"]` (or `"{batch} == <count>"`) for the shape '
            "this kernel is lowered for; the template emits it as a host-side check",
        )
        assert extent is not None  # _expect raises
        pinned = (extent_param, extent)

    written = {
        f"{_LOOP}/0/copy/src": load_k["src"],
        f"{_LOOP}/1/copy/src": load_v["src"],
        "/body/0/copy/src": load_q["src"],
        "/body/7/copy/dst": store["dst"],
    }
    for pointer, want in canon.items():
        _expect(_flat(written[pointer]) == want, pointer, f"expected {want}")
    _expect(
        batch == grid_batch,
        "/grid/bn",
        f"expected {batch} * {heads}, to agree with the tensors' own batch extent",
    )
    _expect(
        set(doc["params"]) == {batch, seq, dim, heads},
        "/params",
        f"expected exactly {batch}, {seq}, {dim}, {heads}",
    )

    # ---- buffers ------------------------------------------------------------------------------
    def buffer(name: str, tier: str, dtype: str, shape_: tuple[int, ...]) -> dict:
        buf, where_ = buffers[name], f"/buffers/{name}"
        resolved = target.resolve_tier(str(buf.get("tier")))
        _expect(resolved == tier and buf.get("dtype") == dtype, where_, f"{tier} {dtype}")
        got = tuple(const_int(d, tile, f"{where_}/shape") for d in buf["shape"])
        _expect(got == shape_, f"{where_}/shape", f"expected {list(shape_)}")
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

    chunk = target.chunk_bytes // 2
    wide = max(target.ldm_multiple_f16, chunk)
    qs = buffer(qs_buf, "shared", "f16", (bm, bk))
    ks = buffer(ks_buf, "shared", "f16", (bn, bk))
    vs = buffer(vs_buf, "shared", "f16", (bn, bk))
    vt = buffer(vt_buf, "shared", "f16", (bk, bn))
    pf = buffer(pf_buf, "shared", "f32", (bm, bn))
    ph = buffer(ph_buf, "shared", "f16", (bm, bn))
    buffer(mt_buf, "shared", "f32", (bm, bn))
    for name in (rmax_buf, mnew_buf, dmax_buf, alpha_buf, rsum_buf, m_buf, l_buf):
        buffer(name, "shared", "f32", (bm,))
    buffer(sc_buf, "register", "f32", (bm, bn))
    buffer(acc_buf, "register", "f32", (bm, bk))
    c = buffer(c_buf, "shared", "f32", (bm, bk))
    stages = const_int(ks.get("stages", 1), tile, f"/buffers/{ks_buf}/stages")
    v_stages = const_int(vs.get("stages", 1), tile, f"/buffers/{vs_buf}/stages")
    _expect(v_stages == stages >= 1, f"/buffers/{vs_buf}/stages", f"must equal {ks_buf}.stages")
    for name in (qs_buf, vt_buf, pf_buf, ph_buf, c_buf):
        _expect(
            buffers[name].get("stages") is None,
            f"/buffers/{name}/stages",
            "produced and consumed in the same trip, so it is unstaged",
        )

    # ---- placement: the worker grid tiles the CARRIED accumulator ------------------------------
    # `worker_tile.unit` is one unit, and the region has two matmuls of different shapes. The only
    # reading consistent with `workers` is the carried output accumulator's: the score tile is then
    # decomposed over the same worker grid, which is why its N extent has to divide by it too.
    place, where = _placement(doc, target)
    _expect(place, where, "required until DeviceSpec defaults land")
    _expect(not place.get("specialize"), f"{where}/specialize", "role specialization unsupported")
    unit, unit_where = _worker_unit(place, where)
    wm, wk = (const_int(e, tile, unit_where) for e in unit[:2])
    mma_m, mma_n, mma_k = target.mma
    _expect(
        bm % wm == 0 and bk % wk == 0,
        unit_where,
        f"must divide the carried accumulator's [{bm}, {bk}] tile",
    )
    _expect(
        wm % mma_m == 0 and wk % mma_n == 0,
        unit_where,
        f"must be a multiple of the {mma_m}x{mma_n} MMA shape",
    )
    warps = (bm // wm, bk // wk)
    workers = place.get("warps", place.get("workers"))
    workers_key = "warps" if "warps" in place else "workers"
    _expect(
        warps[0] * warps[1] == workers,
        f"{where}/{workers_key}",
        f"expected {warps[0] * warps[1]}: worker_tile.unit tiles the carried accumulator "
        f"[{bm}, {bk}] as a {warps[0]}x{warps[1]} worker grid",
    )
    _expect(
        bn % (warps[1] * mma_n) == 0,
        "/tile/n",
        f"the score tile is decomposed over the same {warps[0]}x{warps[1]} worker grid, so tile.n "
        f"must be a multiple of {warps[1] * mma_n}",
    )
    _expect(bk % mma_k == 0 and bk % chunk == 0, "/tile/k", f"must be a multiple of {mma_k}")
    _expect(bn % mma_k == 0, "/tile/n", f"the second matmul contracts over it: multiple of {mma_k}")

    # ---- the optional score scale and the optional mask ----------------------------------------
    scale: float | None = None
    if scale_step is not None:
        pointer = f"{_LOOP}/4/elementwise"
        _expect(
            _flat(scale_step.get("src")) == sc_buf,
            f"{pointer}/src",
            f"the score scale reads and writes {sc_buf} in place",
        )
        _expect(
            scale_step.get("op") in ("scale", "mul"),
            f"{pointer}/op",
            "expected `scale` or `mul`: the attention scale applied to the scores",
        )
        operand = scale_step.get("operand")
        _expect(
            isinstance(operand, (int, float)) and not isinstance(operand, bool),
            f"{pointer}/operand",
            "the attention scale must be a numeric literal; PKIR cannot name 1/sqrt(head dim) here",
        )
        scale = float(operand)

    mask: tuple[str, str] | None = None
    if mask_step is not None:
        pointer = f"{_LOOP}/{4 if scale_step is None else 5}/mask"
        _expect(
            _flat(mask_step.get("dst")) == sc_buf
            and _flat(mask_step.get("src") or sc_buf) == sc_buf,
            f"{pointer}/dst",
            f"this template masks the score tile {sc_buf} in place",
        )
        index = list(mask_step.get("index") or [])
        _expect(
            len(index) == 2 and len(set(index)) == 2,
            f"{pointer}/index",
            "expected one distinct name per axis of the score tile, in axis order",
        )
        names = {
            batch: "B",
            seq: "S",
            dim: "D",
            heads: "H",
            "tile.m": "BM",
            "tile.n": "BN",
            "tile.k": "BK",
            "bm": "bm",
            "bn": "bn",
            kt: "kt",
            index[0]: "r",
            index[1]: "c",
        }
        mask = (
            _predicate_cpp(mask_step.get("where"), names, f"{pointer}/where"),
            _cfloat(mask_step.get("value"), f"{pointer}/value", "the masked value"),
        )

    # ---- the realization --------------------------------------------------------------------
    host = {batch: "B", seq: "S", dim: "D", heads: "H", "tile.m": "BM", "tile.n": "BN"}
    device = {**host, "tile.k": "BK", "bm": "bm", "bn": "bn", kt: "kt"}
    pad = (
        load_q.get("pad") == "zero",
        load_k.get("pad") == "zero",
        load_v.get("pad") == "zero",
    )
    assume = tuple(
        (to_cpp(p, host, f"/assume/{i}"), str(p)) for i, p in enumerate(doc.get("assume", []))
    )
    # Every operand tile's COLUMN axis is the head dimension, which the host pins to `tile.k`, so a
    # chunk is never partly past the tensor (see `_load_row`) -- the sequence axis is the only one
    # that can overhang. The queries are tiled by the grid, the keys and values by the K-loop.
    queries, keys = (str(doc["grid"]["bm"]), bm), (str(loop["trips"]), bn)
    unguarded = unguarded_reads(
        (
            ("the queries", "/body/0/copy", pad[0], ((seq, *queries),)),
            ("the keys", f"{_LOOP}/0/copy", pad[1], ((seq, *keys),)),
            ("the values", f"{_LOOP}/1/copy", pad[2], ((seq, *keys),)),
        ),
        assume,
    )
    region = SdpaRegion(
        kernel=kernel,
        tile=(bm, bn, bk),
        stages=stages,
        warps=warps,
        strides=(
            row_stride(qs_buf, qs, bk, wide),
            row_stride(ks_buf, ks, bk, wide),
            row_stride(vs_buf, vs, bk, chunk),
            row_stride(vt_buf, vt, bn, target.ldm_multiple_f16),
            row_stride(pf_buf, pf, bn, target.ldm_multiple_f32),
            row_stride(ph_buf, ph, bn, target.ldm_multiple_f16),
            row_stride(c_buf, c, bk, target.ldm_multiple_f32),
        ),
        form=form,
        tensors=(q_name,) if form == "flat" else (q_name, k_name, v_name),
        out_tensor=o_name,
        params=(batch, seq, dim, heads),
        pinned=pinned,
        fill=(
            float(fill_m.get("value", 0.0)),
            float(fill_l.get("value", 0.0)),
            float(fill_acc.get("value", 0.0)),
            float(fill_sc.get("value", 0.0)),
        ),
        scale=scale,
        mask=mask,
        async_copy=(
            load_q.get("async") is True,
            load_k.get("async") is True,
            load_v.get("async") is True,
        ),
        pad=pad,
        store_mask=store.get("mask") is True,
        score_full_edge=bool(_slots(score, "wait") & {f"{qs_buf}.full", f"{ks_buf}.full"}),
        vs_full_edge=f"{vs_buf}.full" in _slots(transpose, "wait"),
        vt_free_edge=f"{vt_buf}.free" in _slots(transpose, "wait"),
        ph_free_edge=f"{ph_buf}.free" in _slots(to_operand, "wait"),
        operand_full_edge=bool(_slots(output, "wait") & {f"{ph_buf}.full", f"{vt_buf}.full"}),
        stage_free_edge=f"{ks_buf}.free" in _slots(load_k, "wait")
        or f"{vs_buf}.free" in _slots(load_v, "wait"),
        out_edge=f"{c_buf}.full" in _slots(store, "wait"),
        trips=to_cpp(loop["trips"], device, "/body/4/for/trips"),
        grid=tuple(to_cpp(doc["grid"][g], host, f"/grid/{g}") for g in ("bm", "bn")),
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


class LoweredSdpaKernel(LoweredKernel):
    """A `LoweredKernel` whose host entry takes the three head-split attention operands."""

    inputs: ClassVar[tuple[str, ...]] = ("q", "k", "v")

    def build(self):
        """Compile with nvcc and import; needs a CUDA toolchain, so tests call it on the GPU box."""
        from torch.utils.cpp_extension import load_inline

        signature = ", ".join(f"torch::Tensor {name}" for name in self.inputs)
        return load_inline(
            name=self.name,
            cpp_sources=[f"torch::Tensor {self.function}({signature});"],
            cuda_sources=[self.source],
            functions=[self.function],
            extra_cuda_cflags=list(self.cuda_cflags),
            verbose=False,
        )


class LoweredAttentionKernel(LoweredSdpaKernel):
    """A `LoweredKernel` whose host entry takes one flattened `qkv` tensor (the split folded in)."""

    inputs: ClassVar[tuple[str, ...]] = ("qkv",)


def lower(doc: Mapping, target: CudaTarget = SM86) -> LoweredSdpaKernel:
    try:
        region = match(doc, target)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise LoweringError(
            "L-TEMPLATE", "", f"not an online-softmax SDPA region ({type(exc).__name__}: {exc})"
        ) from exc
    source = emit(region, target)
    digest = hashlib.sha256(source.encode()).hexdigest()[:12]
    flags = ("-O3", f"-gencode=arch=compute_{target.arch},code=sm_{target.arch}")
    kind = LoweredSdpaKernel if region.form == "head" else LoweredAttentionKernel
    return kind(
        f"nomad_{region.kernel}_{digest}",
        region.kernel,
        source,
        region,
        flags,
        unguarded_meta(region.unguarded),
    )


def _load_row(buf: str, ld: str, rows: str, async_copy: bool, pad: bool, note: str = "") -> str:
    """One 16-byte chunk of an operand copy: tile row `r` of global row `row0 + r`.

    `pad: zero` guards the *row* axis only: the column axis of every operand tile is the head
    dimension, which the host pins to `tile.k`, so a chunk is never partly past the tensor.
    """
    gmem = f"src + static_cast<long long>({rows} + r) * pitch + col"
    smem = f"{buf} + r * {ld} + col"
    guard = f"const bool ok = {rows} + r < S;  // pad: zero\n    "
    if async_copy and pad:
        return f"{guard}cp_async_16({smem}, ok ? {gmem} : src, ok);"
    if async_copy:
        return f"cp_async_16({smem}, {gmem}, true);  // no pad declared: unguarded{note}"
    load = f"*reinterpret_cast<const uint4*>({gmem})"
    if pad:
        return f"{guard}*reinterpret_cast<uint4*>({smem}) = ok ? {load} : make_uint4(0, 0, 0, 0);"
    return f"*reinterpret_cast<uint4*>({smem}) = {load};  // no pad declared: unguarded{note}"


def _loader(
    name: str, ld: str, tile_rows: str, async_copy: bool, pad: bool, note: str = ""
) -> str:
    """A `__device__` function staging one operand tile into shared memory."""
    body = _load_row("dst", ld, "row0", async_copy, pad, note)
    return f"""__device__ __forceinline__ void {name}(half* dst, const half* __restrict__ src,
                                           int pitch, int row0, int S, int tid) {{
#pragma unroll
  for (int i = 0; i < ({tile_rows} * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {{
    const int c = tid + i * THREADS;
    if (c >= {tile_rows} * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    {body}
  }}
}}"""


def _wait(declared: bool, comment: str, absent: str, landed: str = "") -> str:
    """A `__syncthreads()` for a declared slot edge, or the comment saying none was declared."""
    if not declared:
        return f"// {absent}"
    return f"{landed}__syncthreads();  // {comment}"


def emit(r: SdpaRegion, target: CudaTarget = SM86) -> str:
    notes = overhang_notes(r.unguarded, "the queries", "the keys", "the values")
    bm, bn, bk = r.tile
    any_async = any(r.async_copy)
    landed = "cp_async_wait<STAGES - 1>();  // this trip's staged copies landed\n    "
    dynamic = r.shared_bytes_aligned > target.static_shared_bytes
    parts = r.smem_parts
    decls: list[SmemDecl] = [
        ("half", "Qs", "[BM][LDQ]", parts[0], 128),
        ("half", "Ks", "[STAGES][BN][LDK]", parts[1], 128),
        ("half", "Vs", "[STAGES][BN][LDV]", parts[2], 128),
        ("half", "Vt", "[BK][LDVT]", parts[3], 128),
        ("float", "Pf", "[BM][LDPF]", parts[4], 128),
        ("half", "Ph", "[BM][LDPH]", parts[5], 128),
        ("float", "rmax", "[BM]", parts[6], 16),
        ("float", "mnew", "[BM]", parts[7], 16),
        ("float", "dmax", "[BM]", parts[8], 16),
        ("float", "alpha", "[BM]", parts[9], 16),
        ("float", "rsum", "[BM]", parts[10], 16),
        ("float", "mrun", "[BM]", parts[11], 16),
        ("float", "lrun", "[BM]", parts[12], 16),
        ("float", "Cs", "[BM][LDC]", parts[13], 128),
    ]
    setup, smem_arg = smem_setup("sdpa_kernel", r.shared_bytes_aligned, dynamic)
    scale = "        s_ = s_ * SCORE_SCALE;  // elementwise: the attention scale, in fp32\n"
    mask = ""
    if r.mask is not None:
        predicate, value = r.mask
        mask = f"        if (!{predicate}) s_ = {value};  // mask: `value` where FALSE\n"
    store = "Og[static_cast<long long>(m0 + r) * opitch + c] = __float2half(Cs[r][c]);"
    checks = "".join(
        f'  TORCH_CHECK({cpp}, "assume violated: {text}");\n' for cpp, text in r.assume
    )
    source = _CU.substitute(
        kernel=r.kernel,
        target=target.name,
        bm=bm,
        bn=bn,
        bk=bk,
        mma_m=target.mma[0],
        mma_n=target.mma[1],
        mma_k=target.mma[2],
        warps_m=r.warps[0],
        warps_n=r.warps[1],
        warp_size=target.threads_per_warp,
        stages=r.stages,
        ldq=r.strides[0],
        ldk=r.strides[1],
        ldv=r.strides[2],
        ldvt=r.strides[3],
        ldpf=r.strides[4],
        ldph=r.strides[5],
        ldc=r.strides[6],
        chunk=target.chunk_bytes // 2,
        score_scale_const=(
            f"constexpr float SCORE_SCALE = {r.scale!r}f;  // the declared `elementwise` score "
            "scale\n"
            if r.scale is not None
            else "// the document declares no score scale: Q.K^T is scored as written\n"
        ),
        loaders="\n\n".join(
            (
                _loader("load_q", "LDQ", "BM", r.async_copy[0], r.pad[0], notes["the queries"]),
                _loader("load_k", "LDK", "BN", r.async_copy[1], r.pad[1], notes["the keys"]),
                _loader("load_v", "LDV", "BN", r.async_copy[2], r.pad[2], notes["the values"]),
            )
        ),
        fill_m=_cfloat(r.fill[0], "/body/1/fill/value", "the running row max"),
        fill_l=_cfloat(r.fill[1], "/body/2/fill/value", "the running row sum"),
        fill_acc=_cfloat(r.fill[2], "/body/3/fill/value", "the running output"),
        fill_sc=_cfloat(r.fill[3], f"{_LOOP}/2/fill/value", "the score accumulator"),
        trips=r.trips,
        commit="cp_async_commit();" if any_async else "// no async copies: nothing to commit",
        score_full_wait=_wait(
            r.score_full_edge,
            "operand `full`: the query and key tiles are visible to every worker",
            "the score matmul declares no `full` wait: none emitted",
            landed if any_async else "",
        ),
        score_scale=scale if r.scale is not None else "",
        score_mask=mask,
        score_write=(
            "        Pf[r][c] = s_;\n" if (r.scale is not None or r.mask is not None) else ""
        ),
        ph_free_wait=_wait(
            r.ph_free_edge,
            "operand `free`: the previous trip's matmul is done reading Ph",
            "the operand-tile copy declares no `free` wait: none emitted",
        ),
        vt_wait=_wait(
            r.vs_full_edge or r.vt_free_edge,
            "the staged value tile is visible, and Vt is free to overwrite",
            "the transpose declares no `full`/`free` wait: none emitted",
            landed if any_async and r.vs_full_edge else "",
        ),
        operand_full_wait=_wait(
            r.operand_full_edge,
            "operand `full`: Ph and Vt are published to every worker",
            "the output matmul declares no `full` wait: none emitted",
        ),
        stage_free_wait=_wait(
            r.stage_free_edge,
            "operand `free`: the next prefetch may overwrite stage s",
            "the staged operand copies declare no `free` wait: none emitted",
        ),
        out_wait=_wait(
            r.out_edge,
            "epilogue `full`: every worker's fragments are in Cs",
            "the store declares no `full` wait: none emitted",
        ),
        store=f"if (m0 + r < S) {store}" if r.store_mask else store,
        host=_host(r, checks, setup, smem_arg),
        smem=smem_block(decls, dynamic),
    )
    # Inserted rather than templated, so a region with nothing to warn about lowers to exactly the
    # bytes it did before (`tiled_gemm.overhang_banner`).
    banner = overhang_banner(r.unguarded)
    return source.replace("namespace {\n", f"namespace {{\n\n{banner}", 1) if banner else source


_HEAD_HOST = Template(r"""torch::Tensor $kernel(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q, k and v must be CUDA tensors");
  TORCH_CHECK(q.scalar_type() == torch::kHalf && k.scalar_type() == torch::kHalf &&
                  v.scalar_type() == torch::kHalf,
              "q, k and v must be float16");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
              "expected q, k, v as [batch, heads, seq, head_dim]");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "q, k and v must agree in shape");
  q = q.contiguous();
  k = k.contiguous();
  v = v.contiguous();
  const int64_t B = q.size(0), H = q.size(1), S = q.size(2), HD = q.size(3);
  // The region's tiles are tile.k wide along the head dimension and its slices read `0 : tile.k`,
  // so a head dimension that is not exactly BK would be silently truncated. Fail instead.
  TORCH_CHECK(HD == BK, "this kernel was lowered for head_dim == ", BK, ", got ", HD);
  const int64_t D = H * HD;
$assume_checks  TORCH_CHECK(B <= INT_MAX && S <= INT_MAX && H <= INT_MAX, "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(k.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0,
              "q, k and v must be 16-byte aligned");
  auto o = torch::empty_like(q);
  if (B == 0 || S == 0 || H == 0) return o;
  // addr(b, h, row, col) = b * (H * S * HD) + h * (S * HD) + row * HD + col
  const int64_t plane = S * HD;
  const int64_t batch_stride = H * plane;
  const int pitch = static_cast<int>(HD);
$smem_setup  const dim3 grid(static_cast<unsigned>($grid_n), static_cast<unsigned>($grid_m));
  sdpa_kernel<<<grid, THREADS, $smem_arg, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(k.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(v.data_ptr<at::Half>()),
      reinterpret_cast<half*>(o.data_ptr<at::Half>()), static_cast<int>(S),
      static_cast<int>(H), static_cast<int>(B), batch_stride, plane, pitch, batch_stride, plane,
      pitch, batch_stride, plane, pitch, batch_stride, plane, pitch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return o;
}
""")


_FLAT_HOST = Template(r"""torch::Tensor $kernel(torch::Tensor qkv) {
  TORCH_CHECK(qkv.is_cuda(), "qkv must be a CUDA tensor");
  TORCH_CHECK(qkv.scalar_type() == torch::kHalf, "qkv must be float16");
  TORCH_CHECK(qkv.dim() == 2, "expected the flattened qkv[(batch seq), 3 * model]");
  qkv = qkv.contiguous();
  const int64_t rows = qkv.size(0), cols = qkv.size(1);
  TORCH_CHECK(cols % 3 == 0, "expected qkv[(batch seq), 3 * model]; got ", cols, " columns");
  const int64_t D = cols / 3;
  // The head dimension is the region's tile.k, so the head count follows from the model dimension.
  TORCH_CHECK(D % BK == 0, "this kernel was lowered for head_dim == ", BK, ", which must divide ",
              D);
  const int64_t H = D / BK;
  // The (batch, sequence) split of the row count is not a fact of this tensor; it is the extent
  // the document pins with `assume` and the template emits here (see the module docstring).
  const int64_t $pinned_name = $pinned_value;
  TORCH_CHECK($pinned_name > 0 && rows % $pinned_name == 0,
              "lowered for $pinned_name == ", $pinned_value, ", which must divide the ", rows,
              " rows of qkv");
  const int64_t $derived_name = rows / $pinned_name;
$assume_checks  TORCH_CHECK(B <= INT_MAX && S <= INT_MAX && H <= INT_MAX, "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0,
              "qkv must be 16-byte aligned");
  auto o = torch::empty({rows, D}, qkv.options());
  if (B == 0 || S == 0 || H == 0) return o;
  // addr(b, h, row, col) = b * (S * cols) + h * BK + row * cols + col, with the q | k | v part
  // folded into the base pointer: part t starts at column t * D.
  const int64_t in_batch = S * cols;
  const int64_t out_batch = S * D;
  const half* base = reinterpret_cast<const half*>(qkv.data_ptr<at::Half>());
$smem_setup  const dim3 grid(static_cast<unsigned>($grid_n), static_cast<unsigned>($grid_m));
  sdpa_kernel<<<grid, THREADS, $smem_arg, at::cuda::getCurrentCUDAStream()>>>(
      base, base + D, base + 2 * D, reinterpret_cast<half*>(o.data_ptr<at::Half>()),
      static_cast<int>(S), static_cast<int>(H), static_cast<int>(B), in_batch,
      static_cast<int64_t>(BK), static_cast<int>(cols), in_batch, static_cast<int64_t>(BK),
      static_cast<int>(cols), in_batch, static_cast<int64_t>(BK), static_cast<int>(cols),
      out_batch, static_cast<int64_t>(BK), static_cast<int>(D));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return o;
}
""")


def _host(r: SdpaRegion, checks: str, setup: str, smem_arg: str) -> str:
    """The host entry: the group's own input tensors, and the geometry derived from them."""
    common = {
        "kernel": r.kernel,
        "assume_checks": checks,
        "smem_setup": setup,
        "smem_arg": smem_arg,
        "grid_m": r.grid[0],
        "grid_n": r.grid[1],
    }
    if r.form == "head":
        return _HEAD_HOST.substitute(common)
    assert r.pinned is not None  # the flat form does not match without a pinned extent
    param, value = r.pinned
    _batch, seq, _dim, _heads = r.params
    return _FLAT_HOST.substitute(
        common,
        pinned_name="S" if param == seq else "B",
        pinned_value=value,
        derived_name="B" if param == seq else "S",
    )


_CU = Template(r"""// PKIR kernel `$kernel` lowered for $target by nomad.lowering.cuda.
// Fused scaled-dot-product attention, online (streaming) softmax: the running row max, row sum and
// output are carried across the key loop and rescaled per trip.
// Do not edit: change the PKIR document and lower again.
//
// Two facts about this region that are the DOCUMENT's and that this kernel realizes faithfully:
//
//  1. `pad: zero` on the KEY axis. A staged key tile past the sequence length reads as zero, so a
//     padded key scores 0 and contributes exp(0 - m) to the softmax denominator of EVERY query
//     row. The store's `mask: true` only drops padded query ROWS, so it does not undo that. A
//     non-causal region whose tile.n does not divide the sequence length therefore needs one more
//     predicate on the score tile -- `mask: {where: "kt*tile.n + k_idx < S", value: -.inf}` -- and
//     a causal region does not, because `q_idx >= k_idx` already excludes every such key.
//  2. The attention scale. The region scores Q.K^T with whatever scale the document declares as an
//     `elementwise` step on the score tile, and with none when it declares none. The reference
//     scales by 1/sqrt(head_dim) BEFORE the softmax; the other sound spelling is the catalog's
//     `fold_attn_scale` rewrite, which scales the q rows of w_qkv upstream instead. Folding it
//     into the exponent would not be sound: softmax is invariant under a row offset, not a scale.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <climits>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int BM = $bm, BN = $bn, BK = $bk;                    // tile: queries, keys, head dim
constexpr int MMA_M = $mma_m, MMA_N = $mma_n, MMA_K = $mma_k;  // capabilities.tensor_core_mma
constexpr int WARPS_M = $warps_m, WARPS_N = $warps_n;          // placement.$target.worker_tile
constexpr int WM = BM / WARPS_M;   // worker_tile.unit[0]: query rows per worker
constexpr int WK = BK / WARPS_N;   // worker_tile.unit[1]: output columns per worker
constexpr int WN = BN / WARPS_N;   // the score tile's N extent per worker, derived from the same
                                   // worker grid (PKIR declares one unit; the region has two
                                   // matmuls, and the unit tiles the carried accumulator)
constexpr int FM = WM / MMA_M, FSN = WN / MMA_N, FON = WK / MMA_N;
constexpr int THREADS = WARPS_M * WARPS_N * $warp_size;
constexpr int STAGES = $stages;
constexpr int LDQ = $ldq, LDK = $ldk, LDV = $ldv, LDVT = $ldvt;  // row strides, padding kept (§8)
constexpr int LDPF = $ldpf, LDPH = $ldph, LDC = $ldc;
constexpr int CHUNK = $chunk;                      // halves per 16-byte copy chunk
constexpr int CHUNKS_PER_ROW = BK / CHUNK;
$score_scale_const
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

$loaders

__global__ void __launch_bounds__(THREADS)
sdpa_kernel(const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
            half* __restrict__ O, int S, int H, int B, long long qbatch, long long qplane,
            int qpitch, long long kbatch, long long kplane, int kpitch, long long vbatch,
            long long vplane, int vpitch, long long obatch, long long oplane, int opitch) {
$smem

  const int tid = threadIdx.x;
  const int warp = tid / $warp_size, lane = tid % $warp_size;
  const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
  const int bm = static_cast<int>(blockIdx.y), bn = static_cast<int>(blockIdx.x);
  const int b = bn / H, h = bn % H;          // grid.bn indexes (batch, head) jointly
  const int m0 = bm * BM;                    // this block's first query row
  const int D = H * BK;                      // the model dimension, for `assume`/`where` names
  (void)B; (void)D;                          // referenced only by a predicate the document may omit
  const half* Qg = Q + b * qbatch + h * qplane;
  const half* Kg = K + b * kbatch + h * kplane;
  const half* Vg = V + b * vbatch + h * vplane;
  half* Og = O + b * obatch + h * oplane;
  const int k_tiles = $trips;

  // ---- body/0: the query tile, copied once -- it is loop-invariant.
  load_q(&Qs[0][0], Qg, qpitch, m0, S, tid);
  $commit

  // ---- body/1-2: the carried row statistics (contract §10.1: the tier is the document's).
  for (int r = tid; r < BM; r += THREADS) {
    mrun[r] = $fill_m;
    lrun[r] = $fill_l;
  }

  // ---- body/3: the carried output accumulator, fp32, one fragment array per worker.
  wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> acc[FM][FON];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FON; ++j) wmma::fill_fragment(acc[i][j], $fill_acc);

  __syncthreads();  // realization fence: the carried statistics are read across worker rows

  // Software pipeline (spec §8): trips 0 .. STAGES-2 are staged before the loop, and trip kt
  // stages trip kt + STAGES - 1 into the slot that trip kt - 1 freed.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) {
      load_k(&Ks[s][0][0], Kg, kpitch, s * BN, S, tid);
      load_v(&Vs[s][0][0], Vg, vpitch, s * BN, S, tid);
    }
    $commit
  }

  for (int kt = 0; kt < k_tiles; ++kt) {
    const int s = kt % STAGES;
    const int kn = kt + STAGES - 1;
    if (kn < k_tiles) {
      load_k(&Ks[kn % STAGES][0][0], Kg, kpitch, kn * BN, S, tid);
      load_v(&Vs[kn % STAGES][0][0], Vg, vpitch, kn * BN, S, tid);
    }
    $commit
    $score_full_wait

    // ---- loop/2-3: S = Q . K^T, accumulated in fp32. Q and K are consumed as f16 straight from
    // shared memory, so neither operand is converted by this kernel at all.
    wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> sc[FM][FSN];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FSN; ++j) wmma::fill_fragment(sc[i][j], $fill_sc);

#pragma unroll
    for (int kk = 0; kk < BK; kk += MMA_K) {
      wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, half, wmma::row_major> qa[FM];
      wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, half, wmma::col_major> kb[FSN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(qa[i], &Qs[warp_m * WM + i * MMA_M][kk], LDQ);
#pragma unroll
      for (int j = 0; j < FSN; ++j)
        wmma::load_matrix_sync(kb[j], &Ks[s][warp_n * WN + j * MMA_N][kk], LDK);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FSN; ++j) wmma::mma_sync(sc[i][j], qa[i], kb[j], sc[i][j]);
    }

    // The row reduction below needs the score tile row-addressable, and a WMMA accumulator
    // fragment has no public element -> (row, column) mapping, so each worker stages its own
    // fragments into the declared f32 score tile -- which the softmax steps overwrite in place.
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FSN; ++j)
        wmma::store_matrix_sync(&Pf[warp_m * WM + i * MMA_M][warp_n * WN + j * MMA_N], sc[i][j],
                                LDPF, wmma::mem_row_major);
    __syncthreads();  // realization fence: register-tier scores -> the scratch-tier score tile

    // ---- the score modifiers and loop/4-7, in one row-private pass: the thread that owns row r
    // in each of these steps is the same, so none of them needs a barrier.
    for (int r = tid; r < BM; r += THREADS) {
      float mx = -INFINITY;
      for (int c = 0; c < BN; ++c) {
        float s_ = Pf[r][c];
$score_scale$score_mask$score_write        mx = fmaxf(mx, s_);
      }
      rmax[r] = mx;                              // reduce: rowmax(S), fp32
      mnew[r] = fmaxf(rmax[r], mrun[r]);         // elementwise max against the carried row max
      dmax[r] = mrun[r] - mnew[r];               // elementwise sub
      alpha[r] = __expf(dmax[r]);                // elementwise exp (transcendental.max_rel_error)
    }
    __syncthreads();  // realization fence: m_new and alpha are read by every worker

    // ---- loop/8-10: P = exp(S - m_new), fp32 throughout. The declared broadcast of m_new over
    // the tile is applied at the point of use, so no tile-shaped copy of the row vector is made.
    for (int i = tid; i < BM * BN; i += THREADS) {
      const int r = i / BN, c = i % BN;
      Pf[r][c] = __expf(Pf[r][c] - mnew[r]);
    }
    __syncthreads();  // realization fence: the row sum below reads a whole row

    // ---- loop/11-13: l = l * alpha + rowsum(P). The rescale of the carried row sum is a direct
    // read-modify-write by the per-row factor, never a broadcast into a tile.
    for (int r = tid; r < BM; r += THREADS) {
      float sum = 0.0f;
      for (int c = 0; c < BN; ++c) sum += Pf[r][c];
      rsum[r] = sum;                             // reduce: rowsum(P), fp32
      lrun[r] = lrun[r] * alpha[r];              // rescale: the carried row sum
      lrun[r] = rsum[r] + lrun[r];               // elementwise add
    }

    // ---- loop/14: rescale the carried OUTPUT by the same per-row factor. Its tier is the
    // accumulator role, i.e. WMMA fragments, whose element -> row mapping is not public API, so
    // each worker stages the rows it owns through the declared epilogue tile and scales them
    // there. No tile-shaped factor is materialized, and the regions are per-worker disjoint, so
    // this needs a warp fence rather than a block barrier.
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FON; ++j)
        wmma::store_matrix_sync(&Cs[warp_m * WM + i * MMA_M][warp_n * WK + j * MMA_N], acc[i][j],
                                LDC, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < WM * WK; idx += $warp_size) {
      const int r = warp_m * WM + idx / WK, c = warp_n * WK + idx % WK;
      Cs[r][c] = Cs[r][c] * alpha[r];
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FON; ++j)
        wmma::load_matrix_sync(acc[i][j], &Cs[warp_m * WM + i * MMA_M][warp_n * WK + j * MMA_N],
                               LDC, wmma::mem_row_major);
    __syncwarp();  // the staging rows are free again

    // ---- loop/15: P rounded to f16 EXACTLY ONCE, on its way into the mma operand tile.
    $ph_free_wait
    for (int i = tid; i < BM * BN; i += THREADS) {
      const int r = i / BN, c = i % BN;
      Ph[r][c] = __float2half(Pf[r][c]);
    }

    // ---- loop/16: the declared `layout transpose` of the staged value tile: Vt[d][j] = V[j][d],
    // which is what makes `acc += P . V` a `transpose_b` matmul over the key axis.
    $vt_wait
    for (int i = tid; i < BN * BK; i += THREADS) {
      const int j = i / BK, d = i % BK;
      Vt[d][j] = Vs[s][j][d];
    }
    $operand_full_wait

    // ---- loop/17: acc += P . V, accumulated in fp32 into the carried accumulator.
#pragma unroll
    for (int kk = 0; kk < BN; kk += MMA_K) {
      wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, half, wmma::row_major> pa[FM];
      wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, half, wmma::col_major> vb[FON];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(pa[i], &Ph[warp_m * WM + i * MMA_M][kk], LDPH);
#pragma unroll
      for (int j = 0; j < FON; ++j)
        wmma::load_matrix_sync(vb[j], &Vt[warp_n * WK + j * MMA_N][kk], LDVT);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FON; ++j) wmma::mma_sync(acc[i][j], pa[i], vb[j], acc[i][j]);
    }
    $stage_free_wait

    // ---- loop/18: the carry of the running max.
    for (int r = tid; r < BM; r += THREADS) mrun[r] = mnew[r];
  }
  __syncthreads();  // realization fence: the carried row sum is read across worker rows

  // ---- body/5-6: normalize by the carried row sum, then move the accumulator to the epilogue
  // tile. The `copy acc -> C` is the identity on values, so the division is applied to the staged
  // tile; it is an fp32 divide by the carried denominator, not a reciprocal multiply.
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FON; ++j)
      wmma::store_matrix_sync(&Cs[warp_m * WM + i * MMA_M][warp_n * WK + j * MMA_N], acc[i][j],
                              LDC, wmma::mem_row_major);
  __syncwarp();
  for (int idx = lane; idx < WM * WK; idx += $warp_size) {
    const int r = warp_m * WM + idx / WK, c = warp_n * WK + idx % WK;
    Cs[r][c] = Cs[r][c] / lrun[r];
  }
  $out_wait

  // ---- body/7: the store, rounded to f16 exactly once.
  for (int idx = tid; idx < BM * BK; idx += THREADS) {
    const int r = idx / BK, c = idx % BK;
    $store
  }
}

}  // namespace

$host""")
