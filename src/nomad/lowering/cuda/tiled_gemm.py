"""PKIR -> CUDA template lowering for tiled-GEMM regions (the QKV and out-proj projections).

`lower(doc)` matches a PKIR v0.1 document against the tiled-GEMM template and emits the CUDA C++ of
a torch extension. The template realizes what the document declares and nothing more
(docs/pkir-spec.md §8): a slot edge becomes a barrier only where a step waits on it, `pad: zero`
becomes the zero-filling copy predicate, `mask: true` the bounds-checked store, and `assume` host
checks. Mutating the document therefore mutates the kernel, which the gate study relies on.

For examples/qkv_proj.pkir.yaml the output is tests/gpu/qkv_tile_kernel.cu with its constants read
from the document, so the two kernels must agree bit for bit.

Realizing exactly what is declared has one consequence this template refuses to realize *quietly*:
an operand copy with no `pad: zero` over an axis the grid or trip count covers with `ceil_div`
becomes an unguarded out-of-bounds global read, where the Trainium lowering of the same document
clips the slice instead. `UnguardedRead` locates each such read, `overhang_banner` puts it in the
emitted source with a `#warning`, and `LoweredKernel.meta` carries it into `lowered/<group>.json`.
It is a warning and not an `L-*` refusal on purpose; see `UnguardedRead` and
tests/unit/test_portability_overhang.py for why refusing would be the wrong answer.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import re
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from string import Template
from typing import Any, ClassVar

from nomad.devicespec.spec import DeviceSpec
from nomad.lowering.common import LoweringError, const_int, to_cpp

#: sm86's physical tiers and the portable roles each serves (portability contract §2). This is the
#: fallback for a `CudaTarget` built without a DeviceSpec; `from_device` reads the real thing.
SM86_TIERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("global", ("global",)),
    ("shared", ("scratch",)),
    ("register", ("register", "accumulator")),
)


@dataclass(frozen=True)
class CudaTarget:
    """The DeviceSpec keys this template reads (pkir-spec §10)."""

    name: str = "sm86"
    arch: str = "86"
    threads_per_warp: int = 32
    max_threads_per_block: int = 1024
    #: Shared memory a `__shared__` declaration gets without opting in. A fixed architectural
    #: limit on every sm_* part, not a DeviceSpec number: past it the kernel must take its shared
    #: memory *dynamically* and the host must raise `cudaFuncAttributeMaxDynamicSharedMemorySize`.
    static_shared_bytes: int = 48 * 1024
    #: `memory_tiers.shared.max_per_block_bytes`: the ceiling G1's `S-CAPACITY` checks, and so the
    #: ceiling this template must also admit, which is why it emits dynamic shared memory above
    #: `static_shared_bytes` instead of rejecting a footprint G1 already passed.
    max_shared_bytes: int = 48 * 1024
    chunk_bytes: int = 16  # copy_engines.chunk_bytes; cp.async.cg moves exactly 16 bytes
    mma: tuple[int, int, int] = (16, 16, 16)  # capabilities.tensor_core_mma
    ldm_multiple_f16: int = 8
    ldm_multiple_f32: int = 4
    #: `memory_tiers`, as (physical name, portable roles) pairs, in declaration order.
    tiers: tuple[tuple[str, tuple[str, ...]], ...] = SM86_TIERS

    @classmethod
    def from_device(cls, device: DeviceSpec) -> CudaTarget:
        """Read the sm86 lowering target from a DeviceSpec, or reject a non-CUDA device."""
        if not device.arch.startswith("sm"):
            raise LoweringError(
                "L-TARGET", "", f"{device.name!r} is not an sm86-family CUDA device"
            )
        try:
            arch = device.arch.removeprefix("sm")
            mma = tuple(device.capabilities.tensor_core_mma.shapes[0])
            shared = device.memory_tiers["shared"].max_per_block_bytes
            chunk = device.copy_engines.chunk_bytes
            ldm = device.capabilities.tensor_core_mma.ldm_multiple
            tiers = tuple((name, tuple(tier.roles)) for name, tier in device.memory_tiers.items())
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise LoweringError("L-TARGET", "", f"incomplete DeviceSpec: {exc}") from exc
        if len(mma) != 3:
            raise LoweringError("L-TARGET", "", "tensor_core_mma.shapes[0] must have three extents")
        return cls(
            name=device.name,
            arch=arch,
            threads_per_warp=device.runtime.threads_per_warp,
            max_threads_per_block=device.runtime.threads_per_block_max,
            static_shared_bytes=min(48 * 1024, shared or 48 * 1024),
            max_shared_bytes=shared or 48 * 1024,
            chunk_bytes=chunk,
            mma=(int(mma[0]), int(mma[1]), int(mma[2])),
            ldm_multiple_f16=ldm,
            ldm_multiple_f32=4,
            tiers=tiers or SM86_TIERS,
        )

    def resolve_tier(self, ref: str) -> str | None:
        """A `buffers.*.tier` reference -> physical tier name, by name or portable role (§2).

        Mirrors `DeviceSpec.tier_name_for`: an exact tier name first, then a tier carrying `ref`
        as a role, so a *portable* document (`tier: scratch`, `tier: accumulator`) lowers here
        unchanged even when this template is called without going through `lowering_view`.
        Returns `None` when the device has no such tier, which the caller reports as `L-TEMPLATE`.
        """
        for name, _roles in self.tiers:
            if ref == name:
                return name
        for name, roles in self.tiers:
            if ref in roles:
                return name
        return None


SM86 = CudaTarget()

_LOOP = "/body/1/for/body"


@dataclass(frozen=True)
class UnguardedRead:
    """An operand copy left unpadded whose last tile *provably* reads past its tensor's extent.

    This is the sm86 half of a backend divergence the IR cannot currently express. `pad: zero` and
    an unpadded copy are the only two spellings a v0.3 document has for a tile that overhangs, and
    neither says "clip": `lowering/nki/vector_region.py` realizes the overhang by shortening the
    slice (`<axis>_n = min(<TILE>, <param> - <axis>0)`) and never materializes the absent lanes,
    while this template has no clipped-read spelling and emits the load unguarded -- a real
    out-of-bounds global read. Same document, an intersection on trn2 and a fault on sm86, which
    docs/portability-contract.md §3 says must not happen. See that file's B13 for the v0.4 key.

    Reported only where the overhang is *provable*, never where it is merely unproven: the covering
    span must be exactly `ceil_div(<axis>, tile.<t>)` and the document must not `assume` the axis
    is a tile multiple. A shortened trip count such as m11's `ceil_div(K, tile.k) - 1` reads fewer
    tiles, so it is not reported here -- a wrong kernel, but not this wrong.

    Two consequences of that rule, both of which decline rather than guess:

    * an axis whose extent is a *compound expression* is never reported here, and is reported one
      layer up instead. The block's `norm` region strides `ceil_div(B * S, tile.m)`, and proving
      whether `B * S` can be a non-multiple of 64 needs the shape bindings, which a template does
      not hold; G2's witness search does, and reports `V-OOB` on that same region at
      `B = 136, S = 129`. So this is the division of labour rather than a hole -- the check that can
      answer soundly is the one that answers. What the G3 warning adds is the `tests-only` arm,
      where G2 does not run at all and `m12-missing-pad` is admitted at G5 with exit 0;
    * conversely, a pin settles it outright: that same region's `assume: ["D == 1024"]` with
      `tile.k = 32` *proves* the normalized axis never overhangs, so there is nothing to report on
      the axis that would otherwise be the dangerous one.
    """

    operand: str  # "A" or "B"
    pointer: str  # JSON Pointer to the copy step that reads out of extent
    axis: str  # the declared extent the read runs past, e.g. "M" or "K"
    tile: int  # the tile extent along that axis
    span: str  # the PKIR text of the grid or trip expression that covers the axis

    @property
    def summary(self) -> str:
        """One line naming the read, the axis it overruns and the `assume` that would excuse it."""
        return (
            f"operand {self.operand} at {self.pointer} declares no `pad: zero`, and "
            f"`{self.span}` covers {self.axis} in tiles of {self.tile}, so its last tile reads up "
            f"to {self.tile - 1} elements past the end of {self.axis}; declare `pad: zero`, or "
            f'`assume: ["{self.axis} % {self.tile} == 0"]`'
        )


def _proves_multiple(assume: Sequence[tuple[str, str]], axis: str, tile: int) -> str | None:
    """The `assume` clause proving `axis % tile == 0`, or None when the document proves nothing.

    Exactly two forms prove it and both are checked literally: `AXIS % n == 0` where `tile` divides
    `n`, and `AXIS == n` where `tile` divides `n`. Everything else proves nothing, which is the
    conservative direction here -- `K % 8 == 0` does not make `K % 32 == 0`, and reading a
    weaker divisibility as a stronger one is how an out-of-bounds read would stay quiet.
    """
    for _cpp, text in assume:
        try:
            node = ast.parse(text, mode="eval").body
        except SyntaxError:  # pragma: no cover - `match` has already rejected unparsable text
            continue
        match node:
            case ast.Compare(
                left=ast.BinOp(
                    left=ast.Name(id=str(name)),
                    op=ast.Mod(),
                    right=ast.Constant(value=int() as modulus),
                ),
                ops=[ast.Eq()],
                comparators=[ast.Constant(value=int() as zero)],
            ) if (
                name == axis
                and not isinstance(modulus, bool)
                and not isinstance(zero, bool)
                and zero == 0
                and modulus % tile == 0
            ):
                return text
            case ast.Compare(
                left=ast.Name(id=str(name)),
                ops=[ast.Eq()],
                comparators=[ast.Constant(value=int() as pinned)],
            ) if name == axis and not isinstance(pinned, bool) and pinned % tile == 0:
                return text
    return None


def _covers(span: str, axis: str) -> bool:
    """True when `span` is exactly `ceil_div(<axis>, tile.*)`: the form that provably covers `axis`.

    Any other expression may stop short of the extent, and an overhang that cannot be proved is
    not reported, so an unrecognized span answers False.
    """
    try:
        node = ast.parse(span, mode="eval").body
    except SyntaxError:  # pragma: no cover - `to_cpp` has already rejected unparsable text
        return False
    match node:
        case ast.Call(
            func=ast.Name(id="ceil_div"),
            args=[ast.Name(id=str(name)), ast.Attribute(value=ast.Name(id="tile"))],
            keywords=[],
        ):
            return name == axis
    return False


#: One tensor-reading `copy` to judge: (label, JSON Pointer, declares `pad: zero`, axes), where
#: each axis is (declared extent name, the PKIR text covering it, the tile extent along it).
Copy = tuple[str, str, bool, tuple[tuple[str, str, int], ...]]


def unguarded_reads(
    copies: Iterable[Copy], assume: Sequence[tuple[str, str]]
) -> tuple[UnguardedRead, ...]:
    """Every provable out-of-extent read among `copies`, in the order given.

    Shared by all five CUDA templates. Each supplies its own `copies` because only its `match` knows
    which axes a copy reads and which loop or grid index covers each one -- but the *decision* is
    one rule in one place, so the five cannot drift apart on what counts as an overhang.
    """
    out: list[UnguardedRead] = []
    for label, pointer, padded, axes in copies:
        if padded:  # the copy declares the zero-fill predicate; the template emits it
            continue
        for axis, span, tile in axes:
            if _covers(span, axis) and not _proves_multiple(assume, axis, tile):
                out.append(UnguardedRead(label, pointer, axis, tile, span))
    return tuple(out)


@dataclass(frozen=True)
class GemmRegion:
    """What the template needs from a matched document."""

    kernel: str
    tile: tuple[int, int, int]  # (tile.m, tile.n, tile.k)
    stages: int
    lda: int
    ldb: int
    ldc: int
    warps: tuple[int, int]  # warp grid (along M, along N)
    fill: float
    async_copy: tuple[bool, bool]  # per operand copy (A, B)
    pad: tuple[bool, bool]
    mask: bool
    full_edge: bool  # the matmul waits on an operand `full` slot
    free_edge: bool  # an operand copy waits on its `free` slot
    out_edge: bool  # the output store waits on the epilogue buffer's `full` slot
    trips: str  # C++
    grid: tuple[str, str]  # C++ (along M, along N)
    assume: tuple[tuple[str, str], ...]  # (C++ predicate, PKIR text)
    #: `True` when the document merges the epilogue into one `acc` -> tensor copy, so the
    #: realization stages one MMA fragment per warp instead of a declared tile-sized buffer.
    merged_epilogue: bool = False
    #: Operand reads this template must emit unguarded even though they provably leave the
    #: tensor. Empty is an answer: the copies are padded, or the extents are tile multiples.
    unguarded: tuple[UnguardedRead, ...] = ()

    @property
    def threads(self) -> int:
        return self.warps[0] * self.warps[1] * SM86.threads_per_warp

    @property
    def smem_parts(self) -> tuple[int, ...]:
        """Shared bytes per buffer, in declaration order (docs/pkir-spec.md §6's footprint)."""
        bm, bn, _ = self.tile
        return (
            2 * self.stages * bm * self.lda,
            2 * self.stages * bn * self.ldb,
            self.epilogue_bytes,
        )

    @property
    def shared_bytes(self) -> int:
        return sum(self.smem_parts)

    @property
    def shared_bytes_aligned(self) -> int:
        """`shared_bytes` with each buffer rounded up to 16 B, which is what a launch asks."""
        return sum(-(-part // 16) * 16 for part in self.smem_parts)

    @property
    def epilogue_bytes(self) -> int:
        """Shared bytes the epilogue needs: the declared tile, or the per-warp fragment staging."""
        bm, _, _ = self.tile
        if self.merged_epilogue:
            return 4 * self.warps[0] * self.warps[1] * SM86.mma[0] * self.ldc
        return 4 * bm * self.ldc


def _expect(ok: Any, pointer: str, message: str, code: str = "L-TEMPLATE") -> None:
    if not ok:
        raise LoweringError(code, pointer, message)


def _step(steps: list, i: int, kind: str, base: str) -> dict:
    step = steps[i]
    _expect(isinstance(step, Mapping) and list(step) == [kind], f"{base}/{i}", f"expected `{kind}`")
    return step[kind]


def _flat(text: str) -> str:
    return re.sub(r"\s+", "", str(text))


def _slots(step: Mapping, key: str) -> set[str]:
    return set(step.get(key) or [])


def _placement(doc: Mapping, target: CudaTarget) -> tuple[Any, str]:
    """`placement[device]`, falling back to the reserved `default` key (contract §3).

    `lowering_view` normally resolves `default` onto the device before a lowering sees the
    document; doing it here too means a *portable* document also lowers when this template is
    called directly. The pointer names whichever key the document actually writes.
    """
    places = doc.get("placement") or {}
    key = target.name
    if key not in places and "default" in places:
        key = "default"
    return places.get(key), f"/placement/{key}"


def _worker_unit(place: Mapping, where: str) -> tuple[list, str]:
    """The per-worker tile extents under whichever spelling the document writes (contract §3)."""
    for tile_key, unit_key in (("warp_tile", "mma"), ("worker_tile", "unit")):
        tile = place.get(tile_key)
        if isinstance(tile, Mapping) and unit_key in tile:
            return list(tile[unit_key]), f"{where}/{tile_key}/{unit_key}"
    _expect(False, where, "expected warp_tile.mma (or its portable spelling worker_tile.unit)")
    raise AssertionError  # pragma: no cover - _expect always raises


def match(doc: Mapping, target: CudaTarget = SM86) -> GemmRegion:
    """Read a tiled-GEMM region from a PKIR document, or raise LoweringError where it differs."""
    _expect(doc.get("pkir") == 0, "/pkir", "the template reads PKIR revision 0")
    kernel = str(doc.get("kernel", ""))
    _expect(re.fullmatch(r"[A-Za-z_]\w*", kernel), "/kernel", "must be a C identifier")
    tile = {k: const_int(v, {}, f"/tile/{k}") for k, v in doc["tile"].items()}
    _expect(set(tile) == {"m", "n", "k"}, "/tile", "expected tile.m, tile.n, tile.k")
    bm, bn, bk = tile["m"], tile["n"], tile["k"]

    body = doc["body"]
    # Two epilogue shapes are covered: the staged one of pkir-spec §7 (`acc` -> a scratch tile ->
    # the masked f16 store) and the *merged* one (`acc` -> the tensor in a single copy), which is
    # the same region with the epilogue written as one step. The merged form needs no scratch tile
    # in the document: the template realizes it per warp, one MMA fragment at a time.
    _expect(
        len(body) in (3, 4),
        "/body",
        "expected `fill, for, copy, copy` (acc -> a scratch tile -> the masked store) or "
        "`fill, for, copy` (the epilogue merged into one acc -> tensor copy); "
        f"this body has {len(body)} top-level steps",
    )
    merged = len(body) == 3
    fill = _step(body, 0, "fill", "/body")
    loop = _step(body, 1, "for", "/body")
    to_shared = None if merged else _step(body, 2, "copy", "/body")
    store = _step(body, len(body) - 1, "copy", "/body")
    sp = f"/body/{len(body) - 1}/copy"
    inner = loop["body"]
    _expect(len(inner) == 3, _LOOP, "expected copy, copy, matmul")
    loads = [_step(inner, i, "copy", _LOOP) for i in (0, 1)]
    mm = _step(inner, 2, "matmul", _LOOP)
    kt, mmp = loop["var"], f"{_LOOP}/2/matmul"

    # Operands: the matmul names the staged buffers; each copy into one of them is its loader.
    operands = []
    for key in ("a", "b"):
        ref = re.fullmatch(rf"(\w+)\[{re.escape(kt)}\]", _flat(mm[key]))
        _expect(ref, f"{mmp}/{key}", f"expected a staged buffer indexed by {kt}")
        operands.append(ref.group(1))
    a_buf, b_buf = operands
    by_dst = {_flat(c["dst"]): (i, c) for i, c in enumerate(loads)}
    _expect(set(by_dst) == {f"{a_buf}[{kt}]", f"{b_buf}[{kt}]"}, _LOOP, "one copy per operand")
    (ia, load_a), (ib, load_b) = by_dst[f"{a_buf}[{kt}]"], by_dst[f"{b_buf}[{kt}]"]
    _expect(mm.get("transpose_b") is True, f"{mmp}/transpose_b", "only W[N, K] operands")
    acc = mm["acc"]

    # Tensors: X[M, K] and W[N, K] in, Y[M, N] out, all f16, shapes over bare params.
    x_name = _flat(load_a["src"]).split("[")[0]
    w_name = _flat(load_b["src"]).split("[")[0]
    y_name = _flat(store["dst"]).split("[")[0]
    tensors = doc["tensors"]
    for name in (x_name, w_name, y_name):
        _expect(tensors.get(name, {}).get("dtype") == "f16", f"/tensors/{name}", "expected f16")
    _expect(tensors[y_name].get("out") is True, f"/tensors/{y_name}/out", "the store target")
    m, k = (str(d) for d in tensors[x_name]["shape"])
    n, k_w = (str(d) for d in tensors[w_name]["shape"])
    _expect(k_w == k, f"/tensors/{w_name}/shape", f"expected [N, {k}]")
    _expect([str(d) for d in tensors[y_name]["shape"]] == [m, n], f"/tensors/{y_name}/shape", "")
    _expect(set(doc["params"]) == {m, n, k}, "/params", f"expected exactly {m}, {n}, {k}")

    # Slices: the template realizes the canonical block-tile slices only.
    canon = {
        (ia, "src"): f"{x_name}[bm*tile.m:bm*tile.m+tile.m,{kt}*tile.k:{kt}*tile.k+tile.k]",
        (ib, "src"): f"{w_name}[bn*tile.n:bn*tile.n+tile.n,{kt}*tile.k:{kt}*tile.k+tile.k]",
    }
    for (i, key), want in canon.items():
        _expect(_flat(loads[i][key]) == want, f"{_LOOP}/{i}/copy/{key}", f"expected {want}")
    want = f"{y_name}[bm*tile.m:bm*tile.m+tile.m,bn*tile.n:bn*tile.n+tile.n]"
    _expect(_flat(store["dst"]) == want, f"{sp}/dst", f"expected {want}")

    # Buffers.
    buffers = doc["buffers"]

    def buffer(name: str, tier: str, dtype: str, shape: tuple[int, int]) -> dict:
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

    a = buffer(a_buf, "shared", "f16", (bm, bk))
    b = buffer(b_buf, "shared", "f16", (bn, bk))
    stages = const_int(a.get("stages", 1), tile, f"/buffers/{a_buf}/stages")
    b_stages = const_int(b.get("stages", 1), tile, f"/buffers/{b_buf}/stages")
    _expect(b_stages == stages >= 1, f"/buffers/{b_buf}/stages", f"must equal {a_buf}.stages")
    buffer(acc, "register", "f32", (bm, bn))
    if merged:
        # The one epilogue copy moves the accumulator straight to the tensor.
        c_buf = acc
        ldc = target.mma[1]  # the per-warp fragment staging the realization uses instead
        _expect(_flat(store["src"]) == acc, f"{sp}/src", f"expected {acc}")
    else:
        c_buf = str(to_shared["dst"])
        c = buffer(c_buf, "shared", "f32", (bm, bn))
        _expect(to_shared.get("src") == acc, "/body/2/copy/src", f"expected {acc}")
        _expect(_flat(store["src"]) == c_buf, f"{sp}/src", f"expected {c_buf}")
    _expect(store.get("cast") == "f16", f"{sp}/cast", "expected f16")
    _expect(fill.get("dst") == acc, "/body/0/fill/dst", f"expected {acc}")

    # Placement: warp grid from warp_tile.mma; MMA shape, chunk width and ldm rules from target.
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

    names = {m: "M", n: "N", k: "K", "tile.m": "BM", "tile.n": "BN", "tile.k": "BK"}
    pad = (load_a.get("pad") == "zero", load_b.get("pad") == "zero")
    assume = tuple(
        (to_cpp(p, names, f"/assume/{i}"), str(p)) for i, p in enumerate(doc.get("assume", []))
    )
    # Decided here, where the PKIR spelling of the grid and the trip count is still in hand: the
    # C++ the region carries has already lost `ceil_div` to its expansion. Each operand copy reads
    # its own row axis and the contracted axis the two share.
    trips = str(loop["trips"])
    unguarded = unguarded_reads(
        (
            ("A", f"{_LOOP}/0/copy", pad[0], ((m, str(doc["grid"]["bm"]), bm), (k, trips, bk))),
            ("B", f"{_LOOP}/1/copy", pad[1], ((n, str(doc["grid"]["bn"]), bn), (k, trips, bk))),
        ),
        assume,
    )
    region = GemmRegion(
        kernel=kernel,
        tile=(bm, bn, bk),
        stages=stages,
        lda=row_stride(a_buf, a, bk, max(target.ldm_multiple_f16, chunk)),
        ldb=row_stride(b_buf, b, bk, max(target.ldm_multiple_f16, chunk)),
        ldc=ldc if merged else row_stride(c_buf, c, bn, target.ldm_multiple_f32),
        warps=warps,
        fill=float(fill.get("value", 0.0)),
        async_copy=(load_a.get("async") is True, load_b.get("async") is True),
        pad=pad,
        mask=store.get("mask") is True,
        full_edge=bool(_slots(mm, "wait") & {f"{a_buf}.full", f"{b_buf}.full"}),
        free_edge=f"{a_buf}.free" in _slots(load_a, "wait")
        or f"{b_buf}.free" in _slots(load_b, "wait"),
        out_edge=f"{c_buf}.full" in _slots(store, "wait"),
        trips=to_cpp(loop["trips"], names, "/body/1/for/trips"),
        grid=tuple(to_cpp(doc["grid"][g], names, f"/grid/{g}") for g in ("bm", "bn")),
        assume=assume,
        merged_epilogue=merged,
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


@dataclass(frozen=True)
class LoweredKernel:
    name: str  # extension module name, unique per generated source
    function: str  # host entry point: the PKIR `kernel`
    source: str  # CUDA C++
    region: GemmRegion
    cuda_cflags: tuple[str, ...]
    #: Realization facts the harness copies verbatim into `lowered/<group>.json`
    #: (`harness/lower.py` reads `kernel.meta`). A *field* and not a property: three subclasses
    #: inherit this class and `LoweredRmsNormKernel` declares `meta` as a field of its own, which a
    #: read-only property here would shadow -- its `__init__` could then no longer set it.
    meta: dict[str, Any] = field(default_factory=dict)
    # Declared arity of the generated host entry. The difftest harness asks the artifact rather
    # than regex-ing the emitted C++; this is a class attribute, so the emitted source is unchanged.
    inputs: ClassVar[tuple[str, ...]] = ("x", "w")

    def build(self):
        """Compile with nvcc and import; needs a CUDA toolchain, so tests call it on the GPU box."""
        from torch.utils.cpp_extension import load_inline

        return load_inline(
            name=self.name,
            cpp_sources=[f"torch::Tensor {self.function}(torch::Tensor x, torch::Tensor w);"],
            cuda_sources=[self.source],
            functions=[self.function],
            extra_cuda_cflags=list(self.cuda_cflags),
            verbose=False,
        )

    @property
    def device_source(self) -> str:
        """The anonymous-namespace device code only, suitable for `nvcc -ptx`.

        The extension source includes torch's host wrapper; that translation unit cannot be
        compiled to PTX on a machine without libtorch. The kernel and its helpers are device-only,
        so strip the host half and supply the two CUDA headers the template uses.
        """
        start = self.source.index("namespace {")
        end = self.source.index("}  // namespace") + len("}  // namespace")
        return (
            "#include <cuda_runtime.h>\n"
            "#include <cuda_fp16.h>\n"
            "#include <mma.h>\n"
            "using namespace nvcuda;\n\n" + self.source[start:end] + "\n"
        )


def lower(doc: Mapping, target: CudaTarget = SM86) -> LoweredKernel:
    try:
        region = match(doc, target)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise LoweringError(
            "L-TEMPLATE", "", f"not a tiled-GEMM region ({type(exc).__name__}: {exc})"
        ) from exc
    source = emit(region, target)
    digest = hashlib.sha256(source.encode()).hexdigest()[:12]
    flags = ("-O3", f"-gencode=arch=compute_{target.arch},code=sm_{target.arch}")
    return LoweredKernel(
        f"nomad_{region.kernel}_{digest}",
        region.kernel,
        source,
        region,
        flags,
        meta=unguarded_meta(region.unguarded),
    )


def unguarded_meta(reads: tuple[UnguardedRead, ...]) -> dict[str, Any]:
    """`unguarded_reads` for `lowered/<group>.json`, written even when there are none.

    The empty list is the informative case: an artifact reader can tell "this backend checked and
    found none" from "this backend never looked", which is the same distinction contract §7 draws
    for an absent capability. Every committed document lands here empty.
    """
    return {
        "unguarded_reads": [
            {
                "pointer": read.pointer,
                "operand": read.operand,
                "axis": read.axis,
                "tile": read.tile,
                "span": read.span,
                "detail": read.summary,
            }
            for read in reads
        ]
    }


def _load(
    buf: str,
    ld: str,
    src: str,
    rows: str,
    row0: str,
    async_copy: bool,
    pad: bool,
    note: str = "",
) -> str:
    """One 16-byte chunk of an operand copy: global row `row0 + r`, columns `k0 + col` onward.

    `note` is appended to the unguarded comment when the read provably leaves the tensor, so the
    hazard is named at the instruction and not only in the banner above (see `UnguardedRead`).
    """
    gmem = f"{src} + static_cast<size_t>({row0} + r) * K + k0 + col"
    smem = f"{buf} + r * {ld} + col"
    guard = f"const bool ok = {row0} + r < {rows} && k0 + col < K;  // pad: zero\n    "
    if async_copy and pad:
        return f"{guard}cp_async_16({smem}, ok ? {gmem} : {src}, ok);"
    if async_copy:
        return f"cp_async_16({smem}, {gmem}, true);  // no pad declared: unguarded{note}"
    load = f"*reinterpret_cast<const uint4*>({gmem})"
    if pad:
        return f"{guard}*reinterpret_cast<uint4*>({smem}) = ok ? {load} : make_uint4(0, 0, 0, 0);"
    return f"*reinterpret_cast<uint4*>({smem}) = {load};  // no pad declared: unguarded{note}"


#: One shared buffer to declare: (C type, name, C++ dimensions, bytes, static alignment).
SmemDecl = tuple[str, str, str, int, int]


def smem_block(decls: list[SmemDecl], dynamic: bool) -> str:
    """The kernel's shared-memory declarations, static or sliced out of one dynamic block.

    Over 48 KiB a `__shared__` array does not compile, so a region whose footprint G1 admitted
    against `memory_tiers.shared.max_per_block_bytes` (101,376 B on sm86) has to take its shared
    memory dynamically and have the host raise `cudaFuncAttributeMaxDynamicSharedMemorySize`.
    Emitting that above the static limit is what makes G1's ceiling and G3's agree.
    """
    if not dynamic:
        return "\n".join(
            f"  __shared__ __align__({align}) {ctype} {name}{dims};"
            for ctype, name, dims, _size, align in decls
        )
    lines = [
        "  // The declared footprint is over the 48 KiB static limit, so shared memory is taken",
        "  // dynamically; the host raises cudaFuncAttributeMaxDynamicSharedMemorySize to match.",
        "  extern __shared__ __align__(16) char nomad_smem[];",
    ]
    offset = 0
    for ctype, name, dims, size, _align in decls:
        rest = dims[dims.index("]") + 1 :] if dims else ""
        base = "nomad_smem" if offset == 0 else f"nomad_smem + {offset}"
        if rest:
            lines.append(
                f"  {ctype} (*{name}){rest} = reinterpret_cast<{ctype} (*){rest}>({base});"
            )
        else:
            lines.append(f"  {ctype}* {name} = reinterpret_cast<{ctype}*>({base});")
        offset += -(-size // 16) * 16
    return "\n".join(lines)


def smem_setup(kernel: str, bytes_: int, dynamic: bool) -> tuple[str, str]:
    """`(host prologue, launch argument)` for the kernel's shared memory."""
    if not dynamic:
        return "", "0"
    return (
        f"  C10_CUDA_CHECK(cudaFuncSetAttribute({kernel},\n"
        f"      cudaFuncAttributeMaxDynamicSharedMemorySize, {bytes_}));\n",
        str(bytes_),
    )


def _epilogue(r: GemmRegion, target: CudaTarget, store: str) -> str:
    """The epilogue block: the declared scratch tile, or a per-warp fragment staging when merged."""
    if not r.merged_epilogue:
        out_wait = (
            "__syncthreads();  // epilogue `full`: every warp's fragments are in Cs"
            if r.out_edge
            else "// the store declares no `full` wait: none emitted"
        )
        return f"""#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j)
      wmma::store_matrix_sync(&Cs[warp_m * WM + i * MMA_M][warp_n * WN + j * MMA_N], acc[i][j],
                              LDC, wmma::mem_row_major);
  {out_wait}
  for (int idx = tid; idx < BM * BN; idx += THREADS) {{
    const int r = idx / BN, c = idx % BN;
    {store}
  }}"""
    return f"""  // Merged epilogue (`copy {{src: acc, dst: <tensor>}}`): no scratch tile is
  // declared, so each warp stages one MMA fragment at a time -- the sm86 realization of a
  // register -> memory accumulator move (pkir-spec §4) -- and writes it out converted and masked.
  const int lane = tid % {target.threads_per_warp};
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) {{
      wmma::store_matrix_sync(&Fs[warp][0][0], acc[i][j], LDC, wmma::mem_row_major);
      __syncwarp();  // the fragment is in this warp's staging tile
      for (int idx = lane; idx < MMA_M * MMA_N; idx += {target.threads_per_warp}) {{
        const int r = warp_m * WM + i * MMA_M + idx / MMA_N;
        const int c = warp_n * WN + j * MMA_N + idx % MMA_N;
        {store}
      }}
      __syncwarp();  // the staging tile is free for the next fragment
    }}"""


#: Why an unguarded overhanging read is a portability defect and not merely a fast path. Emitted
#: into the kernel so the hazard travels with the artifact, and ended by `#warning` so the
#: *toolchain* says it too -- a backend that cannot realize what a document requires should not be
#: the only party that knows. Inside `namespace {` so `device_source` keeps it for `nvcc -ptx`.
_OVERHANG_BANNER = """// ===========================================================================
// PORTABILITY WARNING -- UNGUARDED OUT-OF-EXTENT GLOBAL READ (contract B13)
// ---------------------------------------------------------------------------
// This document leaves an operand copy unpadded over an axis its own grid or trip count covers
// with `ceil_div`, so the last tile reads past the end of the tensor. The Trainium lowering
// realizes that overhang by CLIPPING the slice and never touches the absent lanes; this template
// has no spelling for a clipped read, so it emits the load unguarded and the device performs a
// genuine out-of-bounds global load. One document, an intersection on trn2 and a fault on sm86.
//
// Repair, in order of preference: declare `pad: zero` on the copy (correct for a contracted
// operand, whose padded lanes contribute 0 to the dot product), or `assume` the axis is a tile
// multiple (correct when the caller can promise it). Neither is right for a reduction whose trip
// count must shorten -- that is what contract B13's `clip` key is for.
//
$reads// ===========================================================================
#warning "nomad: unguarded out-of-extent global read -- see the PORTABILITY WARNING above"
"""


def overhang_banner(reads: tuple[UnguardedRead, ...]) -> str:
    """The in-source warning for `reads`, or `""` when there is nothing to warn about.

    Empty must render as the empty string rather than a blank line: a document whose copies are
    padded lowers byte for byte as it did before this check existed, which is what lets
    `tests/unit/test_lowering_sdpa.py`'s frozen sha256 of `examples/qkv_proj.pkir.yaml` stand.
    """
    if not reads:
        return ""
    wrap = functools.partial(textwrap.wrap, width=94, initial_indent="//   ")
    listed = "".join("\n".join(wrap(r.summary, subsequent_indent="//     ")) + "\n" for r in reads)
    return Template(_OVERHANG_BANNER).substitute(reads=listed)


def overhang_notes(reads: tuple[UnguardedRead, ...], *labels: str) -> dict[str, str]:
    """Per-copy comment suffixes naming the axes each `label`'s read overruns.

    A label with nothing to report maps to `""`, so a template can interpolate the note
    unconditionally and still emit exactly the bytes it emitted before.
    """
    axes: dict[str, list[str]] = {label: [] for label in labels}
    for read in reads:
        if read.operand in axes:
            axes[read.operand].append(read.axis)
    return {
        label: f" -- READS PAST {', '.join(found)} (see the PORTABILITY WARNING above)"
        if found
        else ""
        for label, found in axes.items()
    }


def emit(r: GemmRegion, target: CudaTarget = SM86) -> str:
    any_async = any(r.async_copy)
    full = "__syncthreads();  // operand `full`: stage s is visible to every warp"
    if any_async:
        full = (
            f"cp_async_wait<STAGES - 1>();  // this thread's K-tile kt copies landed...\n    {full}"
        )
    value = "Fs[warp][idx / MMA_N][idx % MMA_N]" if r.merged_epilogue else "Cs[r][c]"
    store = f"y[static_cast<size_t>(m0 + r) * N + n0 + c] = __float2half({value});"
    if r.mask:
        store = f"if (m0 + r < M && n0 + c < N) {store}"
    checks = "".join(
        f'  TORCH_CHECK({cpp}, "assume violated: {text}");\n' for cpp, text in r.assume
    )
    # Which axes each unpadded copy provably overruns, named at the load itself.
    notes = overhang_notes(r.unguarded, "A", "B")
    epilogue: SmemDecl = (
        ("float", "Fs", "[WARPS_M * WARPS_N][MMA_M][LDC]", r.epilogue_bytes, 16)
        if r.merged_epilogue
        else ("float", "Cs", "[BM][LDC]", r.epilogue_bytes, 128)
    )
    dynamic = r.shared_bytes_aligned > target.static_shared_bytes
    decls: list[SmemDecl] = [
        ("half", "As", "[STAGES][BM][LDA]", r.smem_parts[0], 128),
        ("half", "Bs", "[STAGES][BN][LDB]", r.smem_parts[1], 128),
        epilogue,
    ]
    setup, smem_arg = smem_setup("gemm_kernel", r.shared_bytes_aligned, dynamic)
    source = _CU.substitute(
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
        lda=r.lda,
        ldb=r.ldb,
        ldc=r.ldc,
        chunk=target.chunk_bytes // 2,
        load_a=_load("As_st", "LDA", "X", "M", "m0", r.async_copy[0], r.pad[0], notes["A"]),
        load_b=_load("Bs_st", "LDB", "W", "N", "n0", r.async_copy[1], r.pad[1], notes["B"]),
        fill=f"{r.fill!r}f",
        trips=r.trips,
        commit="cp_async_commit();" if any_async else "// no async copies: nothing to commit",
        full_wait=full if r.full_edge else "// the matmul declares no `full` wait: none emitted",
        free_wait="__syncthreads();  // operand `free`: the next prefetch may overwrite stage s"
        if r.free_edge
        else "// the operand copies declare no `free` wait: none emitted",
        smem=smem_block(decls, dynamic),
        epilogue=_epilogue(r, target, store),
        smem_setup=setup,
        smem_arg=smem_arg,
        assume_checks=checks,
        grid_m=r.grid[0],
        grid_n=r.grid[1],
    )
    # Inserted rather than templated: a region with nothing to warn about must lower to exactly
    # the bytes it lowered to before, or the frozen qkv_proj sha256 moves for no reason.
    banner = overhang_banner(r.unguarded)
    return source.replace("namespace {\n", f"namespace {{\n\n{banner}", 1) if banner else source


_CU = Template(r"""// PKIR kernel `$kernel` lowered for $target by nomad.lowering.cuda.
// Do not edit: change the PKIR document and lower again.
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
constexpr int LDA = $lda, LDB = $ldb, LDC = $ldc;  // buffer row strides, padding kept (spec §8)
constexpr int CHUNK = $chunk;                      // halves per 16-byte copy chunk
constexpr int CHUNKS_PER_ROW = BK / CHUNK;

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

// The two operand copies of one K-tile into one stage.
__device__ __forceinline__ void load_stage(half* As_st, half* Bs_st, const half* __restrict__ X,
                                           const half* __restrict__ W, int M, int N, int K,
                                           int m0, int n0, int k0, int tid) {
#pragma unroll
  for (int i = 0; i < (BM * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BM * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    $load_a
  }
#pragma unroll
  for (int i = 0; i < (BN * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BN * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    $load_b
  }
}

__global__ void __launch_bounds__(THREADS)
gemm_kernel(const half* __restrict__ X, const half* __restrict__ W, half* __restrict__ y,
            int M, int N, int K) {
$smem

  const int tid = threadIdx.x;
  const int warp = tid / $warp_size;
  const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;  // grid.bm on y, grid.bn on x
  const int k_tiles = $trips;

  wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], $fill);

  // Software pipeline (spec §8): K-tiles 0 .. STAGES-2 are issued before the loop, and iteration
  // kt issues K-tile kt + STAGES - 1 into the stage that iteration kt - 1 freed.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_stage(&As[s][0][0], &Bs[s][0][0], X, W, M, N, K, m0, n0, s * BK, tid);
    $commit
  }

  for (int kt = 0; kt < k_tiles; ++kt) {
    const int s = kt % STAGES;
    const int kn = kt + STAGES - 1;
    if (kn < k_tiles) {
      load_stage(&As[kn % STAGES][0][0], &Bs[kn % STAGES][0][0], X, W, M, N, K, m0, n0, kn * BK,
                 tid);
    }
    $commit
    $full_wait

#pragma unroll
    for (int kk = 0; kk < BK; kk += MMA_K) {
      wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, half, wmma::row_major> a[FM];
      wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, half, wmma::col_major> b[FN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(a[i], &As[s][warp_m * WM + i * MMA_M][kk], LDA);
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

$epilogue
}

}  // namespace

torch::Tensor $kernel(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "x and w must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && w.scalar_type() == torch::kHalf,
              "x and w must be float16");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "expected x[M,K], w[N,K]");
  x = x.contiguous();
  w = w.contiguous();
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
$assume_checks  TORCH_CHECK(M <= INT_MAX && N <= INT_MAX && K <= INT_MAX, "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "x and w must be 16-byte aligned");
  auto y = torch::empty({M, N}, x.options());
  if (M == 0 || N == 0) return y;
$smem_setup  const dim3 grid(static_cast<unsigned>($grid_n), static_cast<unsigned>($grid_m));
  gemm_kernel<<<grid, THREADS, $smem_arg, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(w.data_ptr<at::Half>()),
      reinterpret_cast<half*>(y.data_ptr<at::Half>()), static_cast<int>(M), static_cast<int>(N),
      static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
""")
