"""PKIR template lowerings; device-specific code lives only under this package.

`lower(doc, device)` is the single entry point every gate uses, and the only place that knows a
backend exists (portability contract §6). The NKI backend is imported **lazily inside its branch**
so a CPU or CUDA checkout never imports `nki`.

Which *template* inside a backend covers a region is the backend's own business:
`nomad.lowering.cuda.lower` routes between the tiled-GEMM and the fused RMSNorm -> GEMM templates
on the constructs the body declares, so adding a region shape never edits this file.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from nomad.devicespec.spec import DeviceSpec
from nomad.lowering.common import LoweringError
from nomad.lowering.cuda import (
    TEMPLATES,
    CudaTarget,
    LoweredKernel,
)
from nomad.lowering.cuda import (
    lower as lower_cuda,
)
from nomad.pkir.models import PkirDoc, lowering_view

if TYPE_CHECKING:  # the frozen NKI interface; importing it for real would import `nki`
    from nomad.lowering.nki import LoweredNkiKernel

__all__ = [
    "BACKENDS",
    "TEMPLATES",
    "CudaTarget",
    "LoweredKernel",
    "LoweringError",
    "backend_for",
    "lower",
    "lower_cuda",
    "target_for",
]

BACKENDS = ("cuda", "nki")

# Default backend per architecture family (portability contract §4). A DeviceSpec that declares
# `backend:` overrides this; it is only a fallback for a spec that predates the field.
_ARCH_BACKENDS: tuple[tuple[str, str], ...] = (("sm", "cuda"), ("trn", "nki"), ("inf", "nki"))


def backend_for(device: DeviceSpec) -> str:
    """Return the lowering backend `device` dispatches to, or raise `L-TARGET`.

    `DeviceSpec.backend` is authoritative when present; otherwise the backend is derived from
    `arch` exactly as contract §4 specifies the default (`sm*` -> cuda, `trn*`/`inf*` -> nki). An
    architecture no backend claims is `L-TARGET`, never a silent CUDA default.
    """
    declared = getattr(device, "backend", None)
    if declared:
        backend = str(declared)
        if backend not in BACKENDS:
            raise LoweringError(
                "L-TARGET",
                "",
                f"unknown backend {backend!r}; `backend` must be one of {', '.join(BACKENDS)}",
            )
        return backend
    arch = str(getattr(device, "arch", "") or "")
    for prefix, backend in _ARCH_BACKENDS:
        if arch.startswith(prefix):
            return backend
    raise LoweringError("L-TARGET", "", f"no backend for arch {arch!r}")


def target_for(device: DeviceSpec) -> CudaTarget:
    """Return the CUDA target a DeviceSpec addresses, or raise `L-TARGET`."""
    return CudaTarget.from_device(device)


def _lower_nki(data: Mapping[str, Any], device: DeviceSpec) -> LoweredNkiKernel:
    """Lazy edge to the NKI backend: import failures become `L-TOOLCHAIN`, never `ImportError`."""
    try:
        from nomad.lowering.nki import lower as lower_nki
    except ImportError as exc:  # the backend, or the `nki` package it needs, is absent
        raise LoweringError(
            "L-TOOLCHAIN",
            "",
            f"the nki backend is not available in this environment ({exc})",
        ) from exc
    return lower_nki(data, device)


def lower(doc: PkirDoc | Mapping[str, Any], device: DeviceSpec) -> LoweredKernel | LoweredNkiKernel:
    """Lower one PKIR region for `device`, dispatching on its backend (contract §6).

    `cuda` goes to the sm86 tiled-GEMM template, `nki` to the Trainium lowering. Regions a template
    does not cover raise `L-TEMPLATE` or `L-RESOURCE`; a device no backend claims, `L-TARGET`.
    """
    # The view resolves the reserved `default` placement key onto this device and each buffer's
    # tier role onto a physical tier name, keeping the legacy spelling the frozen templates read.
    # That is what makes a device-independent document lower with zero PKIR edits (contract §3).
    tier_name_for = getattr(device, "tier_name_for", None)
    data = lowering_view(doc, device.name, tier_name_for) if isinstance(doc, PkirDoc) else doc
    backend = backend_for(device)
    try:
        if backend == "cuda":
            return lower_cuda(data, target_for(device))
        if backend == "nki":
            return _lower_nki(data, device)
    except LoweringError:
        raise
    except Exception as exc:
        # A backend that raises anything else is a lowering bug (pkir-spec §8). G3 must still get a
        # located `L-*` diagnostic, never an exception escaping into the harness.
        raise LoweringError(
            "L-TEMPLATE",
            "",
            f"the {backend} lowering raised {type(exc).__name__}: {exc}",
        ) from exc
    raise LoweringError("L-TARGET", "", f"no backend for arch {device.arch!r}")
