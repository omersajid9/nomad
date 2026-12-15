"""PKIR -> CUDA template lowering for boundary `layout` regions: the attention head split/merge.

`lower(doc)` matches a PKIR v0.2 document against the staged-move template and emits the CUDA C++ of
a torch extension that re-indexes between the flattened `(b s) (t h d)` activation and the per-head
`b h s d` one:

    split   q/k/v[b, h, s, d] = qkv[b * S + s, (t * H + h) * Dh + d]     t = 0, 1, 2
    merge   o2[b * S + s, h * Dh + d] = o[b, h, s, d]

Both directions are the same region: one staged move per head tensor, each a pair of `copy` steps
through one scratch tile, with the whole re-indexing living in the two slices. That is what
agent-contract §4 means by a boundary layout becoming an index map -- a PKIR `layout` step re-ranks
a buffer's own axes and cannot express a split whose parts are a whole `D` apart in the source
tensor, so the split is written as copies whose slices do the arithmetic.

**Numerics.** There are none. Every element is moved unchanged in its declared dtype: no dtype
conversion, no arithmetic, no accumulation, so the region's G4 tolerance is exactly **0** and any
difference from the reference is a bug rather than rounding (`docs/tolerances.md` §7 step 1: the
realization has no error terms at all, so neither `rtol` nor `atol` has anything to bound). A
`cast:` on either copy is therefore rejected: it would make the move lossy, and this template has no
error budget in which to hide that.

**What the realization is.** Each pair stages through the declared scratch tile with 16-byte
chunked copies, which is why `tile.k` must be a multiple of `copy_engines.chunk_bytes / 2` and the
tile's row stride a multiple of the same. The declared slot edges become barriers exactly where a
step waits on them (`pkir-spec` §8), `pad: zero` becomes the zero-filling read predicate and
`mask: true` the bounds-checked write -- which is the whole handling of a sequence length that is
not a multiple of `tile.m`.

**Known v0.2 expressiveness gap: the head dimension is `tile.k`.** The body declares *no* loop over
the head axis -- the `b h s d` slice is `0 : tile.k` and the flat slice steps whole heads by
`tile.k` -- so the document states that one tile of width `tile.k` covers the head dimension *and*
that `tile.k` is the stride between heads in the flat tensor. That is a claim about the shape, not a
value the template may choose: at `D / H != tile.k` the flat column offset `(h + t * H) * tile.k`
addresses the wrong head. PKIR v0.2 cannot name `D / H` as a slice bound, so the obligation is
realized the way this codebase realizes every other shape obligation read off a declared tensor
(the fused template's `g[K]` check): as a host-side `TORCH_CHECK(Dh == BK)`. Lowering therefore
succeeds and a binding whose head dimension is not `tile.k` is refused loudly at the host entry,
rather than silently copying from the wrong columns. A document that *also* pins the extent in
`assume` gets that as a second, document-level check for free.

**Host entry arity.** The merge direction needs no extra argument: `[B, H, S, Dh]` carries the whole
geometry. The split direction does -- `[B*S, t*D]` determines neither `B` nor `H` -- so its entry is
`NAME(flat, batch, heads)` and returns one tensor per head part. `LoweredLayoutKernel.inputs` states
that, rather than leaving the difftest harness to infer an arity from the group's id, and it names
the two extras with the *document's own* param names so G4 can resolve them against a shape binding
by exact name. The same under-determination is why `reference.block.group_layout` takes `batch` and
`heads` as keyword arguments and refuses rather than factorizing `[B*S, parts*D]` on its own.
"""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from string import Template
from typing import Any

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
    overhang_banner,
    overhang_notes,
    smem_block,
    smem_setup,
    unguarded_meta,
    unguarded_reads,
)

#: The region's name in `TEMPLATES` and in `meta["template"]`.
TEMPLATE = "layout"


@dataclass(frozen=True)
class LayoutRegion:
    """What the staged-move template needs from a matched document."""

    kernel: str
    tile: tuple[int, int, int]  # (tile.m, tile.n, tile.k)
    ldt: int  # the scratch tile's row stride, padding kept (§8)
    workers: int  # `placement.*.workers`, counted in warps as everywhere else
    to_heads: bool  # True for a split (flat -> b h s d), False for a merge
    flat: str  # the flattened `(b s) (t h d)` tensor's name
    heads: tuple[str, ...]  # one `b h s d` tensor per part, in body order
    #: The head geometry as the document spells it, for located diagnostics and the host checks.
    space: tuple[str, str, str, str]  # (batch, heads, seq, head_dim) expressions
    pad: tuple[bool, ...]  # per pair: the read declares `pad: zero`
    mask: tuple[bool, ...]  # per pair: the write declares `mask: true`
    free_edge: tuple[bool, ...]  # per pair: the read waits on the scratch tile's `free` slot
    full_edge: tuple[bool, ...]  # per pair: the write waits on the scratch tile's `full` slot
    assume: tuple[tuple[str, str], ...]  # (C++ predicate, PKIR text)
    #: Reads this template must emit unguarded even though they provably leave the tensor
    #: (`tiled_gemm.UnguardedRead`). Empty is an answer, not an absence.
    unguarded: tuple[UnguardedRead, ...] = ()

    @property
    def parts(self) -> int:
        return len(self.heads)

    @property
    def threads(self) -> int:
        return self.workers * SM86.threads_per_warp

    @property
    def smem_parts(self) -> tuple[int, ...]:
        """Shared bytes per buffer (docs/pkir-spec.md §6's footprint): one staged tile."""
        return (2 * self.tile[0] * self.ldt,)

    @property
    def shared_bytes(self) -> int:
        return sum(self.smem_parts)

    @property
    def shared_bytes_aligned(self) -> int:
        """`shared_bytes` with each buffer rounded up to 16 B, which is what a launch asks."""
        return sum(-(-part // 16) * 16 for part in self.smem_parts)


def _tensor_of(ref: Any, pointer: str) -> str:
    """The tensor a slice names, or a located `L-TEMPLATE`."""
    name = _flat(ref).split("[")[0]
    _expect(re.fullmatch(r"\w+", name), pointer, "expected a slice of a declared tensor")
    return name


def _model_dim(head_dim: str, heads: str) -> str | None:
    """The `D` of a head dimension written `D / H`, so an `assume` over `D` can be checked.

    `D` is not an extent of any tensor this region's host entry receives, but the flattened
    tensor's column count is `parts * D`, so the host binds it from there and a predicate like
    `D % H == 0` becomes a real check on the input rather than a tautology. Returns `None` when the
    head dimension is not that shape (a literal, say), in which case no name is bound and an
    `assume` naming it is reported rather than dropped.
    """
    try:
        node = ast.parse(head_dim, mode="eval").body
    except SyntaxError:
        return None
    match node:
        case ast.BinOp(left=ast.Name(id=dim), op=ast.Div(), right=ast.Name(id=denominator)) if (
            denominator == heads
        ):
            return dim
    return None


def _declared_parts(cols: str, model_dim: str | None) -> int | None:
    """The `parts` of a flattened column count written `D` or `parts * D`, else `None`.

    Cross-checks the declared shape against the body: a `qkv[B*S, 3*D]` whose body carries two
    `copy` pairs covers only two thirds of its own tensor, and that is a region defect rather than
    something to discover at runtime.
    """
    if model_dim is None:
        return None
    try:
        node = ast.parse(cols, mode="eval").body
    except SyntaxError:
        return None
    match node:
        case ast.Name(id=name) if name == model_dim:
            return 1
        case ast.BinOp(
            left=ast.Constant(value=int() as parts), op=ast.Mult(), right=ast.Name(id=name)
        ) if name == model_dim and not isinstance(parts, bool):
            return parts
    return None


def match(doc: Mapping, target: CudaTarget = SM86) -> LayoutRegion:
    """Read a head split/merge region from a PKIR document, or raise where it differs."""
    _expect(doc.get("pkir") == 0, "/pkir", "the template reads PKIR revision 0")
    kernel = str(doc.get("kernel", ""))
    _expect(re.fullmatch(r"[A-Za-z_]\w*", kernel), "/kernel", "must be a C identifier")
    tile = {k: const_int(v, {}, f"/tile/{k}") for k, v in doc["tile"].items()}
    _expect(set(tile) == {"m", "n", "k"}, "/tile", "expected tile.m, tile.n, tile.k")
    bm, _, bk = tile["m"], tile["n"], tile["k"]

    body = doc["body"]
    _expect(
        len(body) >= 2 and len(body) % 2 == 0,
        "/body",
        "expected one `copy` pair per head part -- a read into the scratch tile then a write out "
        f"of it -- so an even number of at least two top-level steps; this body has {len(body)}",
    )
    pairs = [
        (_step(body, 2 * p, "copy", "/body"), _step(body, 2 * p + 1, "copy", "/body"))
        for p in range(len(body) // 2)
    ]

    # The scratch tile is whichever buffer the first read writes into; every pair must stage
    # through it, which is what makes the pairs one region rather than several.
    staged = _flat(pairs[0][0]["dst"])
    for p, (read, write) in enumerate(pairs):
        _expect(
            _flat(read["dst"]) == staged,
            f"/body/{2 * p}/copy/dst",
            f"every pair stages through {staged}",
        )
        _expect(
            _flat(write["src"]) == staged,
            f"/body/{2 * p + 1}/copy/src",
            f"every pair stages through {staged}",
        )
        for step, pointer in ((read, f"/body/{2 * p}/copy"), (write, f"/body/{2 * p + 1}/copy")):
            _expect(
                step.get("cast") is None,
                f"{pointer}/cast",
                "a layout region moves elements unchanged; a cast would make the move lossy and "
                "this template has no error budget for it",
            )

    # Direction: a split reads the rank-2 flattened tensor, a merge writes it.
    tensors = doc["tensors"]
    first_src = _tensor_of(pairs[0][0]["src"], "/body/0/copy/src")
    first_dst = _tensor_of(pairs[0][1]["dst"], "/body/1/copy/dst")
    rank = {name: len(tensors.get(name, {}).get("shape", ())) for name in (first_src, first_dst)}
    _expect(
        sorted(rank.values()) == [2, 4],
        "/body",
        f"expected one rank-2 flattened tensor and one rank-4 `b h s d` tensor, got {rank}",
    )
    to_heads = rank[first_src] == 2
    flat = first_src if to_heads else first_dst
    heads = tuple(
        _tensor_of(
            (write["dst"] if to_heads else read["src"]),
            f"/body/{2 * p + (1 if to_heads else 0)}/copy/{'dst' if to_heads else 'src'}",
        )
        for p, (read, write) in enumerate(pairs)
    )
    for p, (read, write) in enumerate(pairs):
        other = _tensor_of(
            (read["src"] if to_heads else write["dst"]),
            f"/body/{2 * p + (0 if to_heads else 1)}/copy/{'src' if to_heads else 'dst'}",
        )
        _expect(
            other == flat,
            f"/body/{2 * p + (0 if to_heads else 1)}/copy",
            f"every pair moves part {p} of the flattened {flat!r}",
        )

    # Tensors: the flattened one is [B*S, parts*D], each head tensor [B, H, S, D/H], all one dtype.
    dtype = tensors[flat].get("dtype")
    _expect(dtype == "f16", f"/tensors/{flat}/dtype", "expected f16")
    shape = [str(d) for d in tensors[heads[0]]["shape"]]
    batch, n_heads, seq, head_dim = shape
    for name in heads:
        _expect(
            [str(d) for d in tensors[name]["shape"]] == shape,
            f"/tensors/{name}/shape",
            f"every head tensor shares one geometry; expected {shape}",
        )
        _expect(tensors[name].get("dtype") == dtype, f"/tensors/{name}/dtype", f"expected {dtype}")
    produced = heads if to_heads else (flat,)
    for name in produced:
        _expect(tensors[name].get("out") is True, f"/tensors/{name}/out", "a written tensor")
    flat_shape = [str(d) for d in tensors[flat]["shape"]]
    _expect(
        len(flat_shape) == 2 and _flat(flat_shape[0]) == _flat(f"{batch} * {seq}"),
        f"/tensors/{flat}/shape",
        f"the flattened tensor is [{batch} * {seq}, parts * D]",
    )
    model_dim = _model_dim(head_dim, n_heads)
    declared_parts = _declared_parts(flat_shape[1], model_dim)
    _expect(
        declared_parts in (None, len(heads)),
        f"/tensors/{flat}/shape/1",
        f"the body carries {len(heads)} `copy` pair(s) but {flat} declares "
        f"{declared_parts} part(s) of {model_dim}; the region would cover only part of its tensor",
    )

    # Slices: the template realizes the canonical index maps only, built from the document's own
    # names so nothing here depends on a naming convention (contract §3).
    rows, count = "bm*tile.m", "tile.m"

    def head_slice(name: str) -> str:
        b, h = f"bn / {n_heads}", f"bn % {n_heads}"
        return _flat(f"{name}[{b} : {b} + 1, {h} : {h} + 1, {rows} : {rows} + {count}, 0 : tile.k]")

    def flat_slice(part: int) -> str:
        row = f"(bn / {n_heads}) * {seq} + {rows}"
        head = f"bn % {n_heads}" if part == 0 else f"bn % {n_heads} + {part} * {n_heads}"
        return _flat(
            f"{flat}[{row} : {row} + {count}, ({head}) * tile.k : ({head}) * tile.k + tile.k]"
        )

    for p, (read, write) in enumerate(pairs):
        wanted = (flat_slice(p), head_slice(heads[p]))
        if not to_heads:
            wanted = (wanted[1], wanted[0])
        for step, key, want, index in (
            (read, "src", wanted[0], 2 * p),
            (write, "dst", wanted[1], 2 * p + 1),
        ):
            _expect(_flat(step[key]) == want, f"/body/{index}/copy/{key}", f"expected {want}")

    # The scratch tile: one staged tile of the move, in the moved dtype.
    buffers = doc["buffers"]
    buf, where = buffers[staged], f"/buffers/{staged}"
    _expect(
        target.resolve_tier(str(buf.get("tier"))) == "shared" and buf.get("dtype") == dtype,
        where,
        f"shared {dtype}",
    )
    _expect(
        tuple(const_int(d, tile, f"{where}/shape") for d in buf["shape"]) == (bm, bk),
        f"{where}/shape",
        f"expected [{bm}, {bk}]",
    )
    _expect(
        buf.get("stages") is None,
        f"{where}/stages",
        "the staged tile is produced and consumed in the same pair, so it is unstaged",
    )
    stride = buf.get("stride") or [bk, 1]
    ldt = const_int(stride[0], tile, f"{where}/stride/0")
    _expect(stride[1] == 1, f"{where}/stride/1", "rows must be contiguous")
    chunk = target.chunk_bytes // 2
    _expect(
        ldt >= bk and ldt % chunk == 0,
        f"{where}/stride/0",
        f"row stride must be >= {bk} and a multiple of {chunk}",
    )
    _expect(
        bk % chunk == 0,
        "/tile/k",
        f"the move is realized in {target.chunk_bytes}-byte chunks, so tile.k must be a multiple "
        f"of {chunk}",
    )

    # Grid: one block per (batch, head) plane and per tile of the sequence, as the slices decode it.
    grid = doc["grid"]
    _expect(set(grid) == {"bm", "bn"}, "/grid", "expected bm and bn")
    _expect(
        _flat(grid["bm"]) == _flat(f"ceil_div({seq}, tile.m)"),
        "/grid/bm",
        f"expected ceil_div({seq}, tile.m)",
    )
    _expect(
        _flat(grid["bn"]) == _flat(f"{batch} * {n_heads}"),
        "/grid/bn",
        f"expected {batch} * {n_heads}, the (batch, head) plane `bn / {n_heads}` and "
        f"`bn % {n_heads}` decode",
    )

    # Placement: a pure data movement declares no worker tile, only how many workers move it.
    place, place_where = _placement(doc, target)
    _expect(place, place_where, "required until DeviceSpec defaults land")
    _expect(
        not place.get("specialize"), f"{place_where}/specialize", "role specialization unsupported"
    )
    workers_key = "warps" if "warps" in place else "workers"
    workers = place.get(workers_key)
    _expect(
        isinstance(workers, int) and not isinstance(workers, bool) and workers >= 1,
        f"{place_where}/{workers_key}",
        "expected a positive worker count; a layout region has no matmul, so no worker tile",
    )

    names = {
        batch: "B",
        n_heads: "H",
        seq: "S",
        "tile.m": "BM",
        "tile.n": "BN",
        "tile.k": "BK",
    }
    if model_dim is not None:
        names[model_dim] = "DMODEL"
    pad = tuple(read.get("pad") == "zero" for read, _ in pairs)
    assume = tuple(
        (to_cpp(p, names, f"/assume/{i}"), str(p)) for i, p in enumerate(doc.get("assume", []))
    )
    # The sequence axis is the only one a pair's read can overrun: the head-dimension slice is
    # `(bn % H) * tile.k` wide and the host pins `tile.k` to `D / H`, while `grid.bm` is checked
    # above to be exactly `ceil_div(<seq>, tile.m)`. The write is guarded by `mask: true` instead,
    # and an out-of-extent *store* is `m13`'s defect, not this one.
    rows = ((seq, f"ceil_div({seq}, tile.m)", tile["m"]),)
    unguarded = unguarded_reads(
        ((f"part {p}", f"/body/{2 * p}/copy", padded, rows) for p, padded in enumerate(pad)),
        assume,
    )
    region = LayoutRegion(
        kernel=kernel,
        tile=(tile["m"], tile["n"], tile["k"]),
        ldt=ldt,
        workers=int(workers),
        to_heads=to_heads,
        flat=flat,
        heads=heads,
        space=(batch, n_heads, seq, head_dim),
        pad=pad,
        mask=tuple(write.get("mask") is True for _, write in pairs),
        free_edge=tuple(f"{staged}.free" in _slots(read, "wait") for read, _ in pairs),
        full_edge=tuple(f"{staged}.full" in _slots(write, "wait") for _, write in pairs),
        assume=assume,
        unguarded=unguarded,
    )
    _expect(
        region.threads <= target.max_threads_per_block,
        f"{place_where}/{workers_key}",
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
class LoweredLayoutKernel(LoweredKernel):
    """A `LoweredKernel` whose host entry's arity is the region's, not a fixed `(x, w)`."""

    @property
    def inputs(self) -> tuple[str, ...]:  # type: ignore[override]
        """The host entry's positional arguments, in order (`difftest.groups.INPUTS_ATTR`).

        The split direction's two trailing arguments are **shape params, not tensors**, and they
        are declared by the *document's own* names for them -- `region.space[:2]`, read off the
        declared shape of the head tensor, which is `B` and `H` for the attention block. That is
        what lets `difftest.groups` resolve them against a shape binding **by exact param name**
        rather than by a convention about argument order: an extra the binding does not name is
        refused, naming it, instead of being filled positionally with something plausible.

        A document whose head tensor declares a computed extent (`[B * 2, H, ...]`) therefore
        yields an extra that no binding names, and G4 refuses it by name. That is the intended
        degradation: this entry cannot be called correctly from a shape binding in that case, and
        saying so beats guessing a factorization.

        The C++ parameters keep their descriptive spelling (`int64_t batch, int64_t heads`) because
        a document's param name need not be a C++ identifier. Nothing reads them back: the split's
        entry returns `std::vector<torch::Tensor>`, which `difftest.groups.entry_inputs` does not
        match, so this property is the single declaration of the arity.
        """
        region = self.region
        assert isinstance(region, LayoutRegion)
        if region.to_heads:
            # `[B*S, parts*D]` determines neither B nor H, so the entry is told them, by name.
            return (region.flat, *region.space[:2])
        return region.heads

    @property
    def prototype(self) -> str:
        """The host entry's C++ declaration, which `build()` hands to `load_inline`."""
        region = self.region
        assert isinstance(region, LayoutRegion)
        if region.to_heads:
            return (
                f"std::vector<torch::Tensor> {self.function}(torch::Tensor {region.flat}, "
                "int64_t batch, int64_t heads);"
            )
        args = ", ".join(f"torch::Tensor {name}" for name in region.heads)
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


def lower(doc: Mapping, target: CudaTarget = SM86) -> LoweredLayoutKernel:
    """Lower one head split/merge PKIR region to CUDA for `target` (contract §6)."""
    try:
        region = match(doc, target)
    except LoweringError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise LoweringError(
            "L-TEMPLATE", "", f"not a head split/merge region ({type(exc).__name__}: {exc})"
        ) from exc
    source = emit(region, target)
    digest = hashlib.sha256(source.encode()).hexdigest()[:12]
    flags = ("-O3", f"-gencode=arch=compute_{target.arch},code=sm_{target.arch}")
    return LoweredLayoutKernel(
        f"nomad_{region.kernel}_{digest}",
        region.kernel,
        source,
        region,
        flags,
        unguarded_meta(region.unguarded),
    )


def _flat_at(part: int) -> str:
    """The flattened tensor's element address for row `row`, column `col` of part `part`.

    Row `(b, s)` is `b * S + s`; column `(t, h, d)` is `(t * H + h) * tile.k + d`, with `tile.k` the
    head dimension the document declares (the host entry checks that it is).
    """
    head = "h" if part == 0 else f"h + {part} * H"
    return (
        "flat + (static_cast<size_t>(b) * S + s0 + row) * FCOLS\n"
        f"                   + static_cast<size_t>({head}) * BK + col"
    )


def _head_at(part: int) -> str:
    """Part `part`'s `b h s d` element address for row `row`, column `col` of this block's plane."""
    return f"t{part} + ((static_cast<size_t>(b) * H + h) * S + s0 + row) * BK + col"


def _chunked(declare: str, body: str) -> str:
    """One pass over the staged tile, 16 bytes per thread per step."""
    return f"""for (int i = tid; i < BM * CHUNKS_PER_ROW; i += THREADS) {{
    const int row = i / CHUNKS_PER_ROW, col = (i % CHUNKS_PER_ROW) * CHUNK;
    {declare}
    {body}
  }}"""


def _move(r: LayoutRegion, part: int) -> str:
    """The two copies of one head part: the staged read, then the staged write."""
    flat_at, head_at = _flat_at(part), _head_at(part)
    src_at, dst_at = (flat_at, head_at) if r.to_heads else (head_at, flat_at)
    staged = "*reinterpret_cast<uint4*>(&Ts[row][col])"
    if r.pad[part]:
        read = (
            "const bool ok = s0 + row < S;  // pad: zero\n    "
            f"{staged} =\n        ok ? *reinterpret_cast<const uint4*>(gsrc) "
            ": make_uint4(0, 0, 0, 0);"
        )
    else:
        note = overhang_notes(r.unguarded, f"part {part}")[f"part {part}"]
        read = (
            f"{staged} = *reinterpret_cast<const uint4*>(gsrc);"
            f"  // no pad declared: unguarded{note}"
        )
    store = "*reinterpret_cast<uint4*>(gdst) = *reinterpret_cast<const uint4*>(&Ts[row][col]);"
    write = f"if (s0 + row < S)  // mask: true\n      {store}" if r.mask[part] else store
    free_wait = (
        "__syncthreads();  // the staged tile is `free`: the previous pair has drained it"
        if r.free_edge[part]
        else "// the read declares no `free` wait on the staged tile: none emitted"
    )
    full_wait = (
        "__syncthreads();  // the staged tile is `full`: every worker's chunks have landed"
        if r.full_edge[part]
        else "// the write declares no `full` wait on the staged tile: none emitted"
    )
    label = (
        f"{r.flat} part {part} -> {r.heads[part]}"
        if r.to_heads
        else f"{r.heads[part]} -> {r.flat} part {part}"
    )
    return f"""  // ---- {label}: `copy` /body/{2 * part} then /body/{2 * part + 1}.
  {free_wait}
  {_chunked(f"const half* gsrc = {src_at};", read)}
  {full_wait}
  {_chunked(f"half* gdst = {dst_at};", write)}"""


#: The head-dimension obligation of §"Known v0.2 expressiveness gap", as a host check.
_HEAD_DIM_CHECK = """  TORCH_CHECK(DH == BK,
              "this region declares the head dimension as one unlooped tile of tile.k and steps "
              "whole heads by tile.k, so it is only correct at Dh == tile.k; see "
              "nomad.lowering.cuda.split_merge");
"""


def _host(r: LayoutRegion, checks: str, setup: str, smem_arg: str) -> str:
    """The host entry: geometry from the tensors it receives, then the launch."""
    launch_grid = (
        "  const dim3 grid(static_cast<unsigned>(B * H), static_cast<unsigned>((S + BM - 1) / BM));"
    )
    if r.to_heads:
        outs = ",\n      ".join(
            f"reinterpret_cast<half*>(out[{p}].data_ptr<at::Half>())" for p in range(r.parts)
        )
        return f"""std::vector<torch::Tensor> {r.kernel}(torch::Tensor {r.flat}, int64_t batch,
                                     int64_t heads) {{
  TORCH_CHECK({r.flat}.is_cuda(), "{r.flat} must be a CUDA tensor");
  TORCH_CHECK({r.flat}.scalar_type() == torch::kHalf, "{r.flat} must be float16");
  TORCH_CHECK({r.flat}.dim() == 2, "expected the flattened {r.flat}[B*S, {r.parts}*D]");
  TORCH_CHECK(batch > 0 && heads > 0, "batch and heads must be positive");
  {r.flat} = {r.flat}.contiguous();
  const int64_t B = batch, H = heads;
  TORCH_CHECK({r.flat}.size(0) % B == 0, "{r.flat}.size(0) must be B * S");
  TORCH_CHECK({r.flat}.size(1) % (PARTS * H) == 0, "{r.flat}.size(1) must be {r.parts} * H * Dh");
  const int64_t S = {r.flat}.size(0) / B, DH = {r.flat}.size(1) / (PARTS * H);
  const int64_t DMODEL = {r.flat}.size(1) / PARTS;  // the graph's D, for the assume checks
{checks}{_HEAD_DIM_CHECK}  TORCH_CHECK(
      B <= INT_MAX && H <= INT_MAX && S <= INT_MAX && {r.flat}.size(1) <= INT_MAX,
      "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>({r.flat}.data_ptr()) % 16 == 0,
              "{r.flat} must be 16-byte aligned");
  std::vector<torch::Tensor> out;
  out.reserve(PARTS);
  for (int p = 0; p < PARTS; ++p) out.push_back(torch::empty({{B, H, S, DH}}, {r.flat}.options()));
  if (B == 0 || S == 0 || H == 0) return out;
{setup}{launch_grid}
  layout_kernel<<<grid, THREADS, {smem_arg}, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>({r.flat}.data_ptr<at::Half>()),
      {outs},
      static_cast<int>(B), static_cast<int>(H), static_cast<int>(S),
      static_cast<int>({r.flat}.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}}"""
    first = r.heads[0]
    args = ", ".join(f"torch::Tensor {name}" for name in r.heads)
    heads = ",\n      ".join(
        f"reinterpret_cast<const half*>({name}.data_ptr<at::Half>())" for name in r.heads
    )
    per_input = "".join(
        f"""  TORCH_CHECK({name}.is_cuda() && {name}.scalar_type() == torch::kHalf,
              "{name} must be a float16 CUDA tensor");
  TORCH_CHECK({name}.dim() == 4{"" if name == first else f" && {name}.sizes() == {first}.sizes()"},
              "every head tensor shares one [B, H, S, Dh] geometry");
  {name} = {name}.contiguous();
  TORCH_CHECK(reinterpret_cast<uintptr_t>({name}.data_ptr()) % 16 == 0,
              "{name} must be 16-byte aligned");
"""
        for name in r.heads
    )
    return f"""torch::Tensor {r.kernel}({args}) {{
{per_input}  const int64_t B = {first}.size(0), H = {first}.size(1), S = {first}.size(2),
                DH = {first}.size(3);
  const int64_t DMODEL = H * DH;  // the graph's D, for the assume checks
{checks}{_HEAD_DIM_CHECK}  TORCH_CHECK(
      B <= INT_MAX && H <= INT_MAX && S <= INT_MAX && PARTS * H * DH <= INT_MAX,
      "sizes exceed int32");
  auto out = torch::empty({{B * S, PARTS * H * DH}}, {first}.options());
  if (B == 0 || S == 0 || H == 0) return out;
{setup}{launch_grid}
  layout_kernel<<<grid, THREADS, {smem_arg}, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      {heads},
      static_cast<int>(B), static_cast<int>(H), static_cast<int>(S),
      static_cast<int>(PARTS * H * DH));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}}"""


def emit(r: LayoutRegion, target: CudaTarget = SM86) -> str:
    """The CUDA C++ of one head split/merge region: one staged move per head part."""
    dynamic = r.shared_bytes_aligned > target.static_shared_bytes
    decls: list[SmemDecl] = [("half", "Ts", "[BM][LDT]", r.smem_parts[0], 128)]
    setup, smem_arg = smem_setup("layout_kernel", r.shared_bytes_aligned, dynamic)
    checks = "".join(
        f'  TORCH_CHECK({cpp}, "assume violated: {text}");\n' for cpp, text in r.assume
    )
    head_params = ",\n              ".join(
        f"{'' if r.to_heads else 'const '}half* __restrict__ t{p}" for p in range(r.parts)
    )
    flat_param = f"{'const ' if r.to_heads else ''}half* __restrict__ flat"
    source = _CU.substitute(
        kernel=r.kernel,
        target=target.name,
        direction="split (flattened -> b h s d)" if r.to_heads else "merge (b h s d -> flattened)",
        bm=r.tile[0],
        bk=r.tile[2],
        ldt=r.ldt,
        threads=r.threads,
        parts=r.parts,
        chunk=target.chunk_bytes // 2,
        smem=smem_block(decls, dynamic),
        params=f"{flat_param}, {head_params}",
        moves="\n".join(_move(r, p) for p in range(r.parts)),
        host=_host(r, checks, setup, smem_arg),
    )
    # Inserted rather than templated, so a region with nothing to warn about lowers to exactly the
    # bytes it did before (`tiled_gemm.overhang_banner`).
    banner = overhang_banner(r.unguarded)
    return source.replace("namespace {\n", f"namespace {{\n\n{banner}", 1) if banner else source


_CU = Template(r"""// PKIR kernel `$kernel` lowered for $target by nomad.lowering.cuda.
// Boundary layout region, $direction.
// The re-indexing is entirely in the two slices of each `copy` pair; no element is converted or
// combined, so this region's differential tolerance is exactly zero.
// Do not edit: change the PKIR document and lower again.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

#include <climits>
#include <cstdint>
#include <vector>

namespace {

constexpr int BM = $bm, BK = $bk;  // tile.m rows of the sequence, tile.k = the head dimension
constexpr int THREADS = $threads;  // placement.workers warps
constexpr int PARTS = $parts;      // head tensors this region moves
constexpr int LDT = $ldt;          // the staged tile's row stride, padding kept (spec §8)
constexpr int CHUNK = $chunk;      // halves per 16-byte copy chunk (copy_engines.chunk_bytes)
constexpr int CHUNKS_PER_ROW = BK / CHUNK;

__global__ void __launch_bounds__(THREADS)
layout_kernel($params,
              int B, int H, int S, int FCOLS) {
$smem

  const int tid = threadIdx.x;
  const int bn = blockIdx.x, bm = blockIdx.y;  // grid.bn on x, grid.bm on y
  const int b = bn / H, h = bn % H;            // the (batch, head) plane the slices decode
  const int s0 = bm * BM;

$moves
}

}  // namespace

$host
""")
