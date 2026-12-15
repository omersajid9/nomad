"""PKIR -> NKI lowering for the v0.1 tiled-GEMM region (`Y[M,N] = X[M,K] * W[N,K]^T`).

This is the Trainium half of the portability result: the **same** PKIR document that
`nomad.lowering.cuda.tiled_gemm` turns into a CUDA/WMMA kernel is turned here into NKI Python for a
NeuronCore-v3 Tensor Engine. Nothing device-specific is read from the document; every trn2 fact
comes from the `DeviceSpec` (`src/nomad/devices/trn2.yaml`) or from `NkiTarget`, whose defaults are
the installed `nki.language.tile_size` constants and are re-checked against them by
`tests/nki/test_nki_lowering.py::test_target_constants_match_installed_nki`.

How the region's constructs are realized (pkir-spec §4/§8, contract §6):

| PKIR | trn2 realization |
|---|---|
| `buffers.*.tier: scratch` | SBUF tile (`nl.ndarray(..., buffer=nl.sbuf)`) |
| `buffers.*.tier: accumulator` | PSUM tile; `nc_matmul` writes PSUM and nothing else can |
| `fill: {dst: acc, value: 0.0}` | the K-trip-0 `nc_matmul(accumulate=False)` overwrite |
| `copy` global -> scratch | `nisa.dma_transpose`, which lands the contraction axis on partitions |
| `matmul` (`acc += a . b^T`) | `nisa.nc_matmul(dst=acc, stationary=A[s], moving=B[s])` |
| `copy` accumulator -> scratch | `nisa.tensor_copy(dst=C, src=acc)` |
| `copy` scratch -> global, `cast` | `nl.store`, whose DMA converts f32 -> f16 in flight |
| `pad: zero` | slice clipping: an out-of-extent element is never read, so it contributes |
|  | nothing to the contraction -- exactly what a zero fill contributes |
| `mask: true` | the same clipping on the store's destination slice |
| `stages: N` | N SBUF slot tiles indexed `kt % N`; the NKI compiler overlaps the DMA for |
|  | slot `kt+1` with the matmul on slot `kt` |
| `wait`/`signal` slots | the generated dataflow: a `full` edge is the read-after-write on the |
|  | slot tile, a `free` edge the write-after-read N trips later. Neuron orders |
|  | these with semaphores inserted by the compiler (`sync.primitives: [semaphore]`) |

Three honest caveats, recorded in `meta` rather than hidden:

* `buffers.*.stride` padding is **not** reproduced. On sm86 the `+8`/`+4` pads exist to dodge shared
  memory bank conflicts; SBUF is partition-addressed and has no such rule, so reproducing the pad
  would only waste SBUF. The declared strides are recorded in `meta["declared_stride"]` and
  `meta["stride_reproduced"]` is `false`.
* Because the slot discipline is realized by the dataflow, dropping a `wait` from the document does
  not weaken the generated NKI (contract §8 asks for edges "at least as strong as declared", and
  dataflow order is always at least that strong). The declared edges are recorded in
  `meta["slot_edges"]` so the harness can still see them.
* The legacy tier spellings `shared` and `register` are accepted as aliases of the roles `scratch`
  and -- because `register` is `capabilities.matmul.accumulate_in`'s documented default -- of
  whichever role this device accumulates in. See `_resolve_tier`.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import re
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any

from nomad.devicespec.spec import DeviceSpec
from nomad.lowering.common import LoweringError, const_int

#: PKIR dtype -> `nki.language` dtype attribute.
_NL_DTYPE = {"f16": "float16", "bf16": "bfloat16", "f32": "float32"}
#: PKIR dtype -> bytes per element, for the `meta` footprints.
_DTYPE_BYTES = {"f16": 2, "bf16": 2, "f32": 4}
#: Portable tier role -> the `nki.language` buffer it is realized in (contract §2).
_NL_BUFFER = {"global": "shared_hbm", "scratch": "sbuf", "accumulator": "psum"}
#: Legacy PKIR tier spellings and the portable role each one meant (contract §2).
_LEGACY_TIER_ROLE = {"global": "global", "shared": "scratch", "register": "register"}
#: PKIR dtype -> the numpy dtype `compile_neff` traces with.
_NP_DTYPE = {"f16": "float16", "f32": "float32"}

_LOOP = "/body/1/for/body"


def _expect(ok: Any, pointer: str, message: str, code: str = "L-TEMPLATE") -> None:
    if not ok:
        raise LoweringError(code, pointer, message)


def _tier(device: DeviceSpec, ref: str, pointer: str = ""):
    """`device.resolve_tier(ref)`, turning the absent name/role into `L-TARGET`."""
    try:
        return device.resolve_tier(ref)
    except KeyError as exc:
        raise LoweringError("L-TARGET", pointer, f"memory_tiers: {exc}") from exc


def _resolve_tier(device: DeviceSpec, ref: str, want: str, pointer: str) -> str:
    """The physical tier on `device` that a PKIR `buffers.*.tier` ref plays role `want` in.

    `ref` may be a physical tier name (`sbuf`), a portable role (`scratch`), or a legacy PKIR
    spelling (`shared`, `register`). The legacy spellings are aliases, exactly as contract §3/§4
    keeps `warps`/`warp_tile` readable: `shared` means the `scratch` role, and `register` means the
    matmul accumulator because `register` is `capabilities.matmul.accumulate_in`'s default. That
    alias is what lets the pre-contract `examples/qkv_proj.pkir.yaml` lower here unchanged.
    """
    try:
        name = device.tier_name_for(ref)
    except KeyError:
        name = None
    if name is not None and want in device.memory_tiers[name].roles:
        return name
    legacy = _LEGACY_TIER_ROLE.get(ref)
    if legacy is not None and (legacy == want or (legacy == "register" and want == "accumulator")):
        try:
            return device.tier_name_for(want)
        except KeyError as exc:
            raise LoweringError("L-TARGET", pointer, f"memory_tiers: {exc}") from exc
    offered = ", ".join(
        f"{tier_name} (roles: {'/'.join(tier.roles) or 'none'})"
        for tier_name, tier in device.memory_tiers.items()
    )
    raise LoweringError(
        "L-TEMPLATE",
        pointer,
        f"tier {ref!r} does not carry the {want!r} role on device {device.name!r}; "
        f"memory_tiers offers {offered}",
    )


@dataclass(frozen=True)
class NkiTarget:
    """The device facts this template reads (pkir-spec §10), with their provenance.

    The defaults are the NeuronCore-v3 constants the installed `nki` package publishes. They are
    *maxima*, which is why they live here rather than in `capabilities.matmul.shapes`, whose
    contract is divisibility -- see the comment in `devices/trn2.yaml`.
    """

    name: str = "trn2"
    #: Canonical `nki.compiler.target` platform name, used for the NEFF target.
    nki_target: str = "trn2"
    #: SBUF/PSUM partition count: `nl.tile_size.pmax`, i.e. `runtime.worker_lanes`.
    partitions: int = 128
    #: `nl.tile_size.gemm_stationary_fmax`: stationary free dim -> the matmul output's partitions.
    stationary_fmax: int = 128
    #: `nl.tile_size.gemm_moving_fmax`: moving free dim -> the matmul output's free dim.
    moving_fmax: int = 512
    #: `nl.tile_size.psum_bank_fmax`: fp32 elements per PSUM bank per partition.
    psum_bank_fmax: int = 512
    #: Scratch-tier ceiling, from `memory_tiers[scratch].limit_bytes`.
    scratch_bytes: int = 27_261_952
    #: Accumulator-tier ceiling, from `memory_tiers[accumulator].limit_bytes`.
    accumulator_bytes: int = 2_097_152
    #: `capabilities.matmul.accumulate_in`: the role a matmul accumulator must live in.
    accumulate_in: str = "accumulator"
    #: `capabilities.matmul.acc`: the accumulator dtype the Tensor Engine writes.
    acc_dtype: str = "f32"
    #: `capabilities.matmul.shapes`: the conservative PE tiling granularity, as (m, n, k) extents.
    shapes: tuple[tuple[int, ...], ...] = ((32, 1, 32),)

    @classmethod
    def from_device(cls, device: DeviceSpec) -> NkiTarget:
        """Read the NKI lowering target from a DeviceSpec, or reject a non-Trainium device."""
        arch = str(getattr(device, "arch", "") or "")
        if getattr(device, "backend", None) != "nki" and not arch.startswith(("trn", "inf")):
            raise LoweringError(
                "L-TARGET", "", f"{device.name!r} is not a Trainium/NKI device (arch {arch!r})"
            )
        matmul = getattr(device.capabilities, "matmul", None)
        if matmul is None:
            raise LoweringError(
                "L-TARGET",
                "",
                f"device {device.name!r} declares no `capabilities.matmul`; a tiled-GEMM region "
                "cannot be lowered for it",
            )
        accumulate_in = str(matmul.accumulate_in or "register")
        if accumulate_in not in _NL_BUFFER:
            # `register` is the contract's default `accumulate_in`, i.e. a CUDA-shaped device. NKI
            # has no tile-capable register file, so there is no buffer to emit for it: reject the
            # device rather than silently accumulating somewhere else.
            raise LoweringError(
                "L-TARGET",
                "",
                f"device {device.name!r} accumulates matmuls in the {accumulate_in!r} tier role; "
                f"the NKI backend can only accumulate in a role it has a buffer for "
                f"({', '.join(sorted(_NL_BUFFER))})",
            )
        return cls(
            name=device.name,
            nki_target="trn1" if arch.startswith("inf") else arch,
            partitions=device.runtime.worker_lanes or cls.partitions,
            scratch_bytes=_tier(device, "scratch").limit_bytes,
            accumulator_bytes=_tier(device, accumulate_in).limit_bytes,
            accumulate_in=accumulate_in,
            acc_dtype=str(matmul.acc),
            shapes=tuple(tuple(int(e) for e in shape) for shape in matmul.shapes),
        )


TRN2 = NkiTarget()


def _step(steps: list, i: int, kind: str, base: str) -> dict:
    step = steps[i]
    _expect(isinstance(step, Mapping) and list(step) == [kind], f"{base}/{i}", f"expected `{kind}`")
    return step[kind]


def _flat(text: str) -> str:
    return re.sub(r"\s+", "", str(text))


def _slots(step: Mapping, key: str) -> set[str]:
    return set(step.get(key) or [])


@dataclass(frozen=True)
class NkiGemmRegion:
    """What the NKI template needs from a matched document. Engine-agnostic by construction."""

    kernel: str
    tile: tuple[int, int, int]  # (tile.m, tile.n, tile.k)
    stages: int
    dtypes: tuple[str, str, str]  # (operand, accumulator, output) as PKIR dtype names
    buffers: tuple[str, str, str, str]  # (A, B, acc, C) buffer names
    tiers: dict[str, str]  # buffer name -> physical DeviceSpec tier name
    roles: dict[str, str]  # buffer name -> the portable role it was resolved for
    tensors: tuple[str, str, str]  # (X, W, Y) tensor names
    params: tuple[str, str, str]  # (M, N, K) parameter names
    fill: float
    pad: tuple[bool, bool]
    mask: bool
    cast: str
    slot_edges: dict[str, list[str]]
    declared_stride: dict[str, list[str]]
    assume: tuple[str, ...]
    footprint: dict[str, int] = field(default_factory=dict)  # role -> bytes held on chip
    workers: int | None = None  # placement.workers, when the document gives one for this device

    @property
    def scratch_bytes(self) -> int:
        """On-chip scratch one region instance holds: `stages` slots of A and B, plus C."""
        return self.footprint["scratch"]

    @property
    def accumulator_bytes(self) -> int:
        """On-chip accumulator one region instance holds: the `acc` tile."""
        return self.footprint["accumulator"]


def match(doc: Mapping, device: DeviceSpec, target: NkiTarget | None = None) -> NkiGemmRegion:
    """Read a tiled-GEMM region from a PKIR document, or raise `LoweringError` where it differs.

    The structural checks mirror `nomad.lowering.cuda.tiled_gemm.match` -- the point of this track
    is that both backends accept the *same* region -- but every limit comes from `device`/`target`.
    """
    target = target or NkiTarget.from_device(device)
    _expect(doc.get("pkir") == 0, "/pkir", "the template reads PKIR revision 0")
    kernel = str(doc.get("kernel", ""))
    _expect(re.fullmatch(r"[A-Za-z_]\w*", kernel), "/kernel", "must be a Python identifier")
    tile = {k: const_int(v, {}, f"/tile/{k}") for k, v in doc["tile"].items()}
    _expect(set(tile) == {"m", "n", "k"}, "/tile", "expected tile.m, tile.n, tile.k")
    bm, bn, bk = tile["m"], tile["n"], tile["k"]

    body = doc["body"]
    _expect(len(body) == 4, "/body", "expected fill, for, copy, copy")
    fill = _step(body, 0, "fill", "/body")
    loop = _step(body, 1, "for", "/body")
    to_scratch = _step(body, 2, "copy", "/body")
    store = _step(body, 3, "copy", "/body")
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

    # Tensors: X[M, K] and W[N, K] in, Y[M, N] out, one operand dtype, shapes over bare params.
    x_name = _flat(load_a["src"]).split("[")[0]
    w_name = _flat(load_b["src"]).split("[")[0]
    y_name = _flat(store["dst"]).split("[")[0]
    tensors = doc["tensors"]
    operand_dtype = str(tensors.get(x_name, {}).get("dtype", ""))
    _expect(
        operand_dtype in _NL_DTYPE,
        f"/tensors/{x_name}/dtype",
        f"expected one of {', '.join(sorted(_NL_DTYPE))}",
    )
    for name in (w_name, y_name):
        _expect(
            tensors.get(name, {}).get("dtype") == operand_dtype,
            f"/tensors/{name}/dtype",
            f"expected {operand_dtype}, to match {x_name}",
        )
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
    _expect(_flat(store["dst"]) == want, "/body/3/copy/dst", f"expected {want}")
    _expect(set(doc["grid"]) == {"bm", "bn"}, "/grid", "expected bm and bn")
    _expect(
        _flat(loop["trips"]) == f"ceil_div({k},tile.k)",
        "/body/1/for/trips",
        f"expected ceil_div({k}, tile.k)",
    )

    # Buffers. `tier` may name a physical tier, a portable role, or a legacy spelling.
    buffers = doc["buffers"]
    tiers: dict[str, str] = {}
    roles: dict[str, str] = {}

    def buffer(name: str, role: str, dtype: str, shape: tuple[int, int]) -> dict:
        buf, where = buffers[name], f"/buffers/{name}"
        tiers[name] = _resolve_tier(device, str(buf.get("tier", "")), role, f"{where}/tier")
        roles[name] = role
        _expect(buf.get("dtype") == dtype, f"{where}/dtype", f"expected {dtype}")
        got = tuple(const_int(d, tile, f"{where}/shape") for d in buf["shape"])
        _expect(got == shape, f"{where}/shape", f"expected {list(shape)}")
        return buf

    acc_dtype = target.acc_dtype
    a = buffer(a_buf, "scratch", operand_dtype, (bm, bk))
    b = buffer(b_buf, "scratch", operand_dtype, (bn, bk))
    stages = const_int(a.get("stages", 1), tile, f"/buffers/{a_buf}/stages")
    b_stages = const_int(b.get("stages", 1), tile, f"/buffers/{b_buf}/stages")
    _expect(b_stages == stages >= 1, f"/buffers/{b_buf}/stages", f"must equal {a_buf}.stages")
    buffer(acc, target.accumulate_in, acc_dtype, (bm, bn))
    c_buf = str(to_scratch["dst"])
    c = buffer(c_buf, "scratch", acc_dtype, (bm, bn))
    _expect(to_scratch.get("src") == acc, "/body/2/copy/src", f"expected {acc}")
    _expect(_flat(store["src"]) == c_buf, "/body/3/copy/src", f"expected {c_buf}")
    _expect(
        store.get("cast") == operand_dtype,
        "/body/3/copy/cast",
        f"expected {operand_dtype}, the dtype of {y_name}",
    )
    _expect(fill.get("dst") == acc, "/body/0/fill/dst", f"expected {acc}")
    # The fill is realized by the first matmul's PSUM overwrite, which can only produce zero: a
    # non-zero fill needs a memset, and on NeuronCore-v3 a matmul must not accumulate onto a PSUM
    # location a non-matmul instruction initialized (nki/isa/_matmul.py, "Accumulation mode").
    fill_value = float(fill.get("value", 0.0))
    _expect(
        fill_value == 0.0,
        "/body/0/fill/value",
        f"the accumulator fill is realized as the first matmul's accumulator overwrite, which only "
        f"produces 0.0; this region fills with {fill_value!r}",
        "L-RESOURCE",
    )

    # Device limits: the Tensor Engine maxima and the two on-chip tier ceilings.
    element_bytes = _DTYPE_BYTES[operand_dtype]
    acc_bytes = _DTYPE_BYTES[acc_dtype]
    footprint = {
        "scratch": stages * (bm * bk + bn * bk) * element_bytes + bm * bn * acc_bytes,
        target.accumulate_in: bm * bn * acc_bytes,
    }
    _expect(
        bk <= target.partitions,
        "/tile/k",
        f"tile.k is the matmul contraction extent and must fit the {target.partitions} partitions "
        f"one operand can occupy",
        "L-RESOURCE",
    )
    _expect(
        bm <= target.stationary_fmax,
        "/tile/m",
        f"tile.m becomes the stationary operand's free extent, capped at {target.stationary_fmax}",
        "L-RESOURCE",
    )
    moving_cap = min(target.moving_fmax, target.psum_bank_fmax)
    _expect(
        bn <= moving_cap,
        "/tile/n",
        f"tile.n becomes the moving operand's free extent and one accumulator bank row, capped at "
        f"{moving_cap}",
        "L-RESOURCE",
    )
    for role, used in footprint.items():
        limit = _tier(device, role, "/buffers").limit_bytes
        _expect(
            used <= limit,
            "/buffers",
            f"{used} B in the {role} tier exceeds its {limit} B limit on device {device.name!r}",
            "L-RESOURCE",
        )
    for extent, axis_name, axis in ((bm, "m", 0), (bn, "n", 1), (bk, "k", 2)):
        granules = [shape[axis] for shape in target.shapes if len(shape) > axis]
        _expect(
            any(g and extent % g == 0 for g in granules),
            f"/tile/{axis_name}",
            f"tile.{axis_name} must be a multiple of one of capabilities.matmul.shapes axis "
            f"{axis} ({granules})",
            "L-RESOURCE",
        )

    placement = doc.get("placement") or {}
    place = placement.get(device.name) or placement.get("default")
    workers = place.get("workers", place.get("warps")) if isinstance(place, Mapping) else None
    limit = device.runtime.workers_per_block_max
    if workers is not None and limit is not None:
        _expect(
            int(workers) <= int(limit),
            f"/placement/{device.name if device.name in placement else 'default'}/workers",
            f"{workers} workers exceeds runtime.workers_per_block_max ({limit}) on device "
            f"{device.name!r}",
            "L-RESOURCE",
        )

    return NkiGemmRegion(
        kernel=kernel,
        tile=(bm, bn, bk),
        stages=stages,
        dtypes=(operand_dtype, acc_dtype, operand_dtype),
        buffers=(a_buf, b_buf, acc, c_buf),
        tiers=tiers,
        roles=roles,
        tensors=(x_name, w_name, y_name),
        params=(m, n, k),
        fill=fill_value,
        pad=(load_a.get("pad") == "zero", load_b.get("pad") == "zero"),
        mask=store.get("mask") is True,
        cast=str(store.get("cast")),
        slot_edges={
            f"{_LOOP}/{ia}/copy": sorted(_slots(load_a, "wait") | _slots(load_a, "signal")),
            f"{_LOOP}/{ib}/copy": sorted(_slots(load_b, "wait") | _slots(load_b, "signal")),
            f"{_LOOP}/2/matmul": sorted(_slots(mm, "wait") | _slots(mm, "signal")),
            "/body/2/copy": sorted(_slots(to_scratch, "wait") | _slots(to_scratch, "signal")),
            "/body/3/copy": sorted(_slots(store, "wait") | _slots(store, "signal")),
        },
        declared_stride={
            name: [str(e) for e in (buf.get("stride") or [])]
            for name, buf in ((a_buf, a), (b_buf, b), (c_buf, c))
            if buf.get("stride")
        },
        assume=tuple(str(p) for p in doc.get("assume", [])),
        footprint=footprint,
        workers=int(workers) if workers is not None else None,
    )


@dataclass(frozen=True)
class LoweredNkiKernel:
    """A lowered NKI region (portability contract §6). Mirrors `cuda.tiled_gemm.LoweredKernel`."""

    name: str  # generated module name, unique per source
    function: str  # entry point == PKIR `kernel`
    source: str  # generated NKI Python source
    region: Any  # matched-region metadata (engine-agnostic)
    meta: dict[str, Any]  # tiles, tiers, byte footprints -> lowered/GROUP.json
    suffix: str = ".py"  # artifact extension

    def build(self):
        """Exec the generated source and return the `@nki.jit` callable. Needs the `nki` package."""
        try:
            importlib.import_module("nki")
        except ImportError as exc:
            raise LoweringError(
                "L-TOOLCHAIN", "", f"building an NKI kernel needs the `nki` package ({exc})"
            ) from exc
        namespace: dict[str, Any] = {"__name__": self.name, "__file__": f"<{self.name}>"}
        exec(compile(self.source, f"<{self.name}>", "exec"), namespace)
        try:
            return namespace[self.function]
        except KeyError as exc:  # pragma: no cover - emit() always defines it
            raise LoweringError(
                "L-TEMPLATE", "", f"generated source defines no {self.function!r}"
            ) from exc

    def simulate(self, *args):
        """Run the kernel through `nki.simulate` (CPU, no device): the G4 oracle path."""
        nki = importlib.import_module("nki")
        try:
            return nki.simulate(self.build())(*args)
        except AssertionError as exc:  # an `assume` predicate the caller violated
            raise LoweringError("L-RESOURCE", "/assume", str(exc) or "assume violated") from exc

    def compile_neff(self, out: Path | str, *, shape: tuple[int, int, int] | None = None) -> Path:
        """Compile to a NEFF with `neuronx-cc` (G3 on trn2), returning the written path.

        A NEFF is shape-specialized, so the kernel is traced at `shape` -- by default one block,
        `(tile.m, tile.n, tile.k)`, recorded in `meta["neff_shape"]`. Every failure becomes
        `LoweringError('L-COMPILE', ...)`, as contract §6 requires.
        """
        out = Path(out)
        compiler = find_neuronx_cc()
        if compiler is None:
            raise LoweringError(
                "L-COMPILE",
                "",
                "neuronx-cc was not found on PATH, beside this interpreter, or under NEURON_HOME; "
                "cannot emit a NEFF on this machine",
            )
        try:
            import numpy as np
            from nki.compiler._baremetal_driver import compile_kernel_to_neff_baremetal
            from nki.compiler.ncc_driver import CompileOptions
        except ImportError as exc:
            raise LoweringError(
                "L-COMPILE", "", f"the NKI compiler driver is not importable ({exc})"
            ) from exc

        operand = self.region.dtypes[0]
        if operand not in _NP_DTYPE:
            raise LoweringError(
                "L-COMPILE", "", f"no numpy tracing dtype for PKIR dtype {operand!r}"
            )
        m, n, k = tuple(shape or self.meta["neff_shape"])
        x_name, w_name, _ = self.region.tensors
        dtype = getattr(np, _NP_DTYPE[operand])
        inputs = {x_name: np.zeros((m, k), dtype=dtype), w_name: np.zeros((n, k), dtype=dtype)}
        out.parent.mkdir(parents=True, exist_ok=True)
        options = CompileOptions(
            target=self.meta["nki_target"],
            lnc=1,
            output_path=str(out.resolve()),
            neuronx_cc_path=compiler,
            verbose=False,
        )
        try:
            compiled = compile_kernel_to_neff_baremetal(self.build(), inputs, options)
        except LoweringError:
            raise
        except Exception as exc:  # the driver raises NCCError and friends
            detail = " ".join(str(exc).split())[:300]
            raise LoweringError("L-COMPILE", "", f"neuronx-cc failed: {detail}") from exc
        produced = Path(compiled.neff_path)
        if produced.resolve() != out.resolve():
            shutil.copyfile(produced, out)
        if not out.is_file():  # pragma: no cover - the driver raises before this
            raise LoweringError("L-COMPILE", "", f"neuronx-cc produced no NEFF at {out}")
        return out


def find_neuronx_cc() -> str | None:
    """`neuronx-cc` on PATH, beside the running interpreter, or under `NEURON_HOME`.

    A conda env's `bin` is not on PATH in a non-interactive shell and `nki` then invokes the
    compiler as whatever string it was handed, so resolving it explicitly is what makes
    `compile_neff` work without an ambient `PATH` export.
    """
    found = shutil.which("neuronx-cc")
    if found:
        return found
    candidates = [Path(sys.executable).resolve().parent / "neuronx-cc"]
    root = os.environ.get("NEURON_HOME")
    if root:
        candidates.append(Path(root) / "bin" / "neuronx-cc")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _assume_asserts(region: NkiGemmRegion) -> str:
    """`assume` predicates as trace-time asserts (pkir-spec §8's host-side checks).

    `M`, `N` and `K` are Python ints while the kernel traces, so each predicate is evaluated before
    a single instruction is emitted -- the NKI analogue of the CUDA template's `TORCH_CHECK`. The
    NKI parser rejects `raise` in traced code, so this is spelled as `assert` with a literal
    message.
    """
    if not region.assume:
        return "    # the region declares no `assume` predicates"
    return "\n".join(
        f'    assert {predicate}, "assume violated: {predicate.replace(chr(34), chr(39))}"'
        for predicate in region.assume
    )


def emit(region: NkiGemmRegion, target: NkiTarget) -> str:
    """Render the NKI source for a matched region."""
    bm, bn, bk = region.tile
    a_buf, b_buf, acc_buf, c_buf = region.buffers
    x_name, w_name, y_name = region.tensors
    m, n, k = region.params
    operand_dtype, acc_dtype, out_dtype = region.dtypes
    return _PY.substitute(
        kernel=region.kernel,
        target=target.name,
        bm=bm,
        bn=bn,
        bk=bk,
        stages=region.stages,
        a=a_buf,
        b=b_buf,
        acc=acc_buf,
        c=c_buf,
        x=x_name,
        w=w_name,
        y=y_name,
        m=m,
        n=n,
        k=k,
        operand_dtype=_NL_DTYPE[operand_dtype],
        acc_dtype=_NL_DTYPE[acc_dtype],
        out_dtype=_NL_DTYPE[out_dtype],
        a_tier=_NL_BUFFER[region.roles[a_buf]],
        b_tier=_NL_BUFFER[region.roles[b_buf]],
        acc_tier=_NL_BUFFER[region.roles[acc_buf]],
        c_tier=_NL_BUFFER[region.roles[c_buf]],
        a_phys=region.tiers[a_buf],
        acc_phys=region.tiers[acc_buf],
        assume_checks=_assume_asserts(region),
        pad_note="clipped to the tensor extent, so an out-of-extent element is never read and "
        "contributes nothing to the contraction (`pad: zero`)"
        if all(region.pad)
        else "NOT clipped on both operands: the document declares no `pad: zero` on one of them",
        mask_note="bounds-checked by the same clipping (`mask: true`)"
        if region.mask
        else "NOT bounds-checked: the document declares no `mask: true`",
        cast_note=f"converted {_NL_DTYPE[acc_dtype]} -> {_NL_DTYPE[out_dtype]} by the store's DMA, "
        f"rounding once (`cast: {region.cast}`)",
        scratch_bytes=region.scratch_bytes,
        accumulator_bytes=region.accumulator_bytes,
        stationary_fmax=target.stationary_fmax,
        moving_fmax=target.moving_fmax,
        partitions=target.partitions,
    )


def lower(doc: Mapping, device: DeviceSpec) -> LoweredNkiKernel:
    """Lower one tiled-GEMM PKIR region to NKI for `device` (contract §6)."""
    target = NkiTarget.from_device(device)
    try:
        region = match(doc, device, target)
    except LoweringError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise LoweringError(
            "L-TEMPLATE", "", f"not a tiled-GEMM region ({type(exc).__name__}: {exc})"
        ) from exc
    source = emit(region, target)
    digest = hashlib.sha256(source.encode()).hexdigest()[:12]
    a_buf, _, acc_buf, _ = region.buffers
    meta: dict[str, Any] = {
        "backend": "nki",
        "device": device.name,
        "nki_target": target.nki_target,
        "kernel": region.kernel,
        "tile": list(region.tile),
        "stages": region.stages,
        "tiers": dict(region.tiers),
        "roles": dict(region.roles),
        "bytes": {
            region.tiers[a_buf]: region.scratch_bytes,
            region.tiers[acc_buf]: region.accumulator_bytes,
        },
        "dtypes": {"operand": region.dtypes[0], "acc": region.dtypes[1], "out": region.dtypes[2]},
        # pkir-spec §6 cost hooks, for one block of this tile only.
        "flops_per_trip": 2 * region.tile[0] * region.tile[1] * region.tile[2],
        "bytes_per_trip": (region.tile[0] + region.tile[1])
        * region.tile[2]
        * _DTYPE_BYTES[region.dtypes[0]],
        "slot_edges": region.slot_edges,
        # Realization notes the harness records verbatim; see this module's docstring.
        "slot_edges_realized_by": "dataflow+compiler-semaphores",
        "declared_stride": region.declared_stride,
        "stride_reproduced": False,
        "pad_zero": list(region.pad),
        "mask": region.mask,
        "assume": list(region.assume),
        "neff_shape": list(region.tile),
        "execution": "cpu-simulator",
    }
    if region.workers is not None:
        meta["workers"] = region.workers
    return LoweredNkiKernel(
        name=f"nomad_{region.kernel}_{digest}",
        function=region.kernel,
        source=source,
        region=region,
        meta=meta,
    )


_PY = Template('''"""PKIR kernel `$kernel` lowered for $target by nomad.lowering.nki.

Do not edit: change the PKIR document and lower again.

Region: $y[$m, $n] = $x[$m, $k] @ $w[$n, $k].T, $operand_dtype in, $acc_dtype accumulate,
$out_dtype out. Tile ($bm, $bn, $bk), $stages pipeline stage(s).

Realization of the declared semantics (pkir-spec §8):
  * the operand copies are $pad_note;
  * the store is $mask_note;
  * the output is $cast_note;
  * the `$acc` fill is the K-trip-0 `nc_matmul` accumulator overwrite: NeuronCore-v3 forbids
    accumulating onto a PSUM location a memset initialized, so overwrite-on-first is the
    sanctioned spelling of "start at zero";
  * `$a`/`$b` hold the contraction axis on the $partitions SBUF partitions, which is what
    `nc_matmul` requires of both operands, so the global->scratch copy is a transposing DMA;
  * slot edges are the generated dataflow -- read-after-write on a slot tile for `full`,
    write-after-read $stages trip(s) later for `free` -- which the Neuron compiler realizes with
    semaphores.

Footprint per region instance: $scratch_bytes B of $a_phys, $accumulator_bytes B of $acc_phys.
Tensor Engine limits honoured: contraction <= $partitions, stationary free <= $stationary_fmax,
moving free <= $moving_fmax.
"""

import nki
import nki.isa as nisa
import nki.language as nl

BM, BN, BK = $bm, $bn, $bk  # tile.m, tile.n, tile.k
STAGES = $stages  # buffers.$a.stages / buffers.$b.stages


@nki.jit
def $kernel($x, $w):
    $m, $k = $x.shape
    $n = $w.shape[0]
$assume_checks
    $y = nl.ndarray(($m, $n), dtype=nl.$out_dtype, buffer=nl.shared_hbm)

    # buffers.$a / buffers.$b: one $a_phys tile per pipeline stage, addressed `kt % STAGES`.
    $a = [nl.ndarray((BK, BM), dtype=nl.$operand_dtype, buffer=nl.$a_tier) for _ in range(STAGES)]
    $b = [nl.ndarray((BK, BN), dtype=nl.$operand_dtype, buffer=nl.$b_tier) for _ in range(STAGES)]
    # buffers.$acc: the matmul accumulator, in the $acc_phys tier the device accumulates in.
    $acc = nl.ndarray((BM, BN), dtype=nl.$acc_dtype, buffer=nl.$acc_tier)
    # buffers.$c: the epilogue staging tile the accumulator is copied into.
    $c = nl.ndarray((BM, BN), dtype=nl.$acc_dtype, buffer=nl.$c_tier)

    for bm in range(($m + BM - 1) // BM):          # grid.bm
        for bn in range(($n + BN - 1) // BN):      # grid.bn
            m0, n0 = bm * BM, bn * BN
            mh, nh = min(BM, $m - m0), min(BN, $n - n0)
            for kt in range(($k + BK - 1) // BK):  # body/1/for, trips = ceil_div($k, tile.k)
                k0 = kt * BK
                kh = min(BK, $k - k0)
                s = kt % STAGES
                # copy $x[...] -> $a[kt]: a transposing DMA puts the contraction axis on partitions
                nisa.dma_transpose(dst=$a[s][0:kh, 0:mh], src=$x[m0 : m0 + mh, k0 : k0 + kh])
                # copy $w[...] -> $b[kt]
                nisa.dma_transpose(dst=$b[s][0:kh, 0:nh], src=$w[n0 : n0 + nh, k0 : k0 + kh])
                # matmul: $acc += $a[kt] . $b[kt]^T, accumulated in $acc_dtype on the Tensor Engine
                nisa.nc_matmul(
                    $acc[0:mh, 0:nh],
                    $a[s][0:kh, 0:mh],
                    $b[s][0:kh, 0:nh],
                    accumulate=(kt > 0),
                )
            # copy $acc -> $c: accumulator tier to scratch tier
            nisa.tensor_copy(dst=$c[0:mh, 0:nh], src=$acc[0:mh, 0:nh])
            # copy $c -> $y[...]: the store's DMA converts to the output dtype in flight
            nl.store($y[m0 : m0 + mh, n0 : n0 + nh], value=$c[0:mh, 0:nh])
    return $y
''')
