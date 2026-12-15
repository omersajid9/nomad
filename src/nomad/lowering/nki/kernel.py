"""What every NKI template shares: dtype tables, tier resolution, the target, the lowered kernel.

These objects were written for the v0.1 tiled-GEMM lowering and are **unchanged** here; they moved
out of `nomad.lowering.nki.tiled_gemm` only so the v0.2 region templates (`rmsnorm`, `softmax`) can
reuse them instead of re-deriving the same DeviceSpec reads. `tiled_gemm` re-imports every name it
used to define, so `nomad.lowering.nki.tiled_gemm.LoweredNkiKernel` and friends still resolve.

One thing genuinely changed: `LoweredNkiKernel.compile_neff` no longer knows the GEMM's operand
shapes. It asks the matched region for the tensors to trace at (`region.trace_inputs`), so a region
with one input (RMSNorm) and a region with two (GEMM) both reach `neuronx-cc` without this file
guessing a shape.
"""

from __future__ import annotations

import importlib
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nomad.devicespec.spec import DeviceSpec
from nomad.lowering.common import LoweringError

#: PKIR dtype -> `nki.language` dtype attribute.
NL_DTYPE = {"f16": "float16", "bf16": "bfloat16", "f32": "float32"}
#: PKIR dtype -> bytes per element, for the `meta` footprints.
DTYPE_BYTES = {"f16": 2, "bf16": 2, "f32": 4}
#: Portable tier role -> the `nki.language` buffer it is realized in (contract §2).
NL_BUFFER = {"global": "shared_hbm", "scratch": "sbuf", "accumulator": "psum"}
#: Legacy PKIR tier spellings and the portable role each one meant (contract §2).
LEGACY_TIER_ROLE = {"global": "global", "shared": "scratch", "register": "register"}
#: PKIR dtype -> the numpy dtype `compile_neff` traces with.
NP_DTYPE = {"f16": "float16", "f32": "float32"}


def expect(ok: Any, pointer: str, message: str, code: str = "L-TEMPLATE") -> None:
    if not ok:
        raise LoweringError(code, pointer, message)


def tier(device: DeviceSpec, ref: str, pointer: str = ""):
    """`device.resolve_tier(ref)`, turning the absent name/role into `L-TARGET`."""
    try:
        return device.resolve_tier(ref)
    except KeyError as exc:
        raise LoweringError("L-TARGET", pointer, f"memory_tiers: {exc}") from exc


def resolve_tier(device: DeviceSpec, ref: str, want: str, pointer: str) -> str:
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
    legacy = LEGACY_TIER_ROLE.get(ref)
    if legacy is not None and (legacy == want or (legacy == "register" and want == "accumulator")):
        try:
            return device.tier_name_for(want)
        except KeyError as exc:
            raise LoweringError("L-TARGET", pointer, f"memory_tiers: {exc}") from exc
    offered = ", ".join(
        f"{tier_name} (roles: {'/'.join(tier_spec.roles) or 'none'})"
        for tier_name, tier_spec in device.memory_tiers.items()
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
    #: Largest `nisa.nc_transpose` either axis may have on the Tensor Engine, which is the only
    #: engine that transposes a tile wider than 32: `nki/isa/_validation.py:validate_transpose_
    #: shapes` asserts `<= [128, 128]`. Used by the v0.2 `layout`/`tile_col` realizations.
    transpose_fmax: int = 128
    #: True when `capabilities.matmul` was declared, i.e. the Tensor Engine may be used at all. A
    #: `layout: transpose` larger than 32x32 is an identity `nc_matmul`, so it needs this.
    has_matmul: bool = True

    @classmethod
    def from_device(cls, device: DeviceSpec, *, require_matmul: bool = True) -> NkiTarget:
        """Read the NKI lowering target from a DeviceSpec, or reject a non-Trainium device.

        `require_matmul=False` is what the v0.2 vector regions pass: an RMSNorm region contains no
        matmul, so a device that declares no `capabilities.matmul` can still host it. The flag is
        recorded in `has_matmul` rather than defaulted away -- a region that *does* need the Tensor
        Engine (a `layout: transpose`, or a `tile_col` reduction) checks it and reports `L-TARGET`.
        """
        arch = str(getattr(device, "arch", "") or "")
        if getattr(device, "backend", None) != "nki" and not arch.startswith(("trn", "inf")):
            raise LoweringError(
                "L-TARGET", "", f"{device.name!r} is not a Trainium/NKI device (arch {arch!r})"
            )
        matmul = getattr(device.capabilities, "matmul", None)
        if matmul is None and require_matmul:
            raise LoweringError(
                "L-TARGET",
                "",
                f"device {device.name!r} declares no `capabilities.matmul`; a tiled-GEMM region "
                "cannot be lowered for it",
            )
        if matmul is None:
            # No Tensor Engine declared: accumulate nowhere, claim no PE shapes. Every realization
            # that needs either checks `has_matmul` and reports `L-TARGET` naming the missing key.
            accumulate_in = "accumulator" if _has_role(device, "accumulator") else "register"
            acc_dtype, shapes = "f32", ()
        else:
            accumulate_in = str(matmul.accumulate_in or "register")
            acc_dtype = str(matmul.acc)
            shapes = tuple(tuple(int(e) for e in shape) for shape in matmul.shapes)
        if accumulate_in not in NL_BUFFER:
            # `register` is the contract's default `accumulate_in`, i.e. a CUDA-shaped device. NKI
            # has no tile-capable register file, so there is no buffer to emit for it: reject the
            # device rather than silently accumulating somewhere else.
            raise LoweringError(
                "L-TARGET",
                "",
                f"device {device.name!r} accumulates matmuls in the {accumulate_in!r} tier role; "
                f"the NKI backend can only accumulate in a role it has a buffer for "
                f"({', '.join(sorted(NL_BUFFER))})",
            )
        return cls(
            name=device.name,
            nki_target="trn1" if arch.startswith("inf") else arch,
            partitions=device.runtime.worker_lanes or cls.partitions,
            scratch_bytes=tier(device, "scratch").limit_bytes,
            accumulator_bytes=tier(device, accumulate_in).limit_bytes,
            accumulate_in=accumulate_in,
            acc_dtype=acc_dtype,
            shapes=shapes,
            has_matmul=matmul is not None,
        )


def _has_role(device: DeviceSpec, role: str) -> bool:
    try:
        device.tier_name_for(role)
    except KeyError:
        return False
    return True


TRN2 = NkiTarget()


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

    def compile_neff(self, out: Path | str, *, shape: tuple[int, ...] | None = None) -> Path:
        """Compile to a NEFF with `neuronx-cc` (G3 on trn2), returning the written path.

        A NEFF is shape-specialized, so the kernel is traced at `shape` -- by default one block of
        the region's own tile, which `meta["neff_shape"]` records. Which *tensors* that implies is
        the region's business (`region.trace_inputs`), because it differs per region shape. Every
        failure becomes `LoweringError('L-COMPILE', ...)`, as contract §6 requires.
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

        describe = getattr(self.region, "trace_inputs", None)
        if describe is None:  # pragma: no cover - every region in this package defines it
            raise LoweringError(
                "L-COMPILE", "", "the matched region exposes no `trace_inputs`; cannot trace a NEFF"
            )
        inputs = {}
        for name, dims, dtype in describe(shape):
            if dtype not in NP_DTYPE:
                raise LoweringError(
                    "L-COMPILE", "", f"no numpy tracing dtype for PKIR dtype {dtype!r}"
                )
            inputs[name] = np.zeros(tuple(dims), dtype=getattr(np, NP_DTYPE[dtype]))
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
