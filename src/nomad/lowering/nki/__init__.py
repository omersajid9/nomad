"""PKIR -> NKI lowering; the Trainium backend of `nomad.lowering.lower` (contract §6).

`lower(doc, device)` returns a `LoweredNkiKernel`: generated NKI Python in `.source`, plus
`build()` / `simulate()` / `compile_neff()`. Which *template* inside the backend covers a region is
this package's own business, exactly as it is on the CUDA side:

| template | region | selected when |
|---|---|---|
| `tiled_gemm` | `Y = X * W^T`, staged tile GEMM (v0.1) | the body declares a `matmul`, or nothing |
| `rmsnorm` | `y = x * rsqrt(mean(x^2) + eps)` (v0.2) | a `reduce` plus an `elementwise rsqrt` |
| `softmax` | row/column softmax (v0.2) | a `reduce max`, or a `layout` step |

Routing on the constructs the body declares, rather than trying each template in turn, keeps the
diagnostic truthful: a document that *almost* matches one template reports that template's located
`L-*` field instead of the last template's complaint about a step it was never meant to cover.

Importing this package does **not** import `nki`: source generation and `lower()` work on a plain
CPU checkout, and only `build()`, `simulate()` and `compile_neff()` need the Neuron toolchain.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nomad.devicespec.spec import DeviceSpec
from nomad.lowering.common import LoweringError
from nomad.lowering.nki.kernel import (
    TRN2,
    LoweredNkiKernel,
    NkiTarget,
    find_neuronx_cc,
)
from nomad.lowering.nki.rmsnorm import lower as lower_rmsnorm
from nomad.lowering.nki.softmax import lower as lower_softmax
from nomad.lowering.nki.tiled_gemm import NkiGemmRegion, emit, match
from nomad.lowering.nki.tiled_gemm import lower as lower_tiled_gemm
from nomad.lowering.nki.vector_region import TileBuffer, VectorReader, VectorRegion

__all__ = [
    "TEMPLATES",
    "TRN2",
    "LoweredNkiKernel",
    "NkiGemmRegion",
    "NkiTarget",
    "TileBuffer",
    "VectorReader",
    "VectorRegion",
    "emit",
    "find_neuronx_cc",
    "lower",
    "lower_rmsnorm",
    "lower_softmax",
    "lower_tiled_gemm",
    "match",
    "template_for",
]

#: Template name -> entry point. The agent-facing name of each covered region shape.
TEMPLATES = {
    "tiled_gemm": lower_tiled_gemm,
    "rmsnorm": lower_rmsnorm,
    "softmax": lower_softmax,
}


def _declares(body: Any, kind: str, **fields: Any) -> bool:
    """True when `body` contains a step of `kind` (optionally with `fields`), at any loop depth."""
    if not isinstance(body, list):
        return False
    for step in body:
        if not isinstance(step, Mapping):
            continue
        found = step.get(kind)
        if isinstance(found, Mapping) and all(found.get(k) == v for k, v in fields.items()):
            return True
        loop = step.get("for")
        if isinstance(loop, Mapping) and _declares(loop.get("body"), kind, **fields):
            return True
    return False


def template_for(doc: Mapping) -> str:
    """The NKI template covering `doc`'s region shape, by the constructs its body declares."""
    body = doc.get("body")
    matmul = _declares(body, "matmul")
    reduce_ = _declares(body, "reduce")
    if matmul and reduce_:
        # A fused norm+GEMM (`cuda.fused_norm_gemm`) or an SDPA region with an online softmax. The
        # NKI backend covers neither, and saying so is the honest answer -- routing such a document
        # to `tiled_gemm` would report a confusing complaint about its step order instead.
        raise LoweringError(
            "L-TEMPLATE",
            "/body",
            "this region fuses a reduction into a matmul; the NKI backend covers the two only "
            "separately (`tiled_gemm` for the matmul, `rmsnorm`/`softmax` for the reduction). "
            "Neither the CUDA backend's `fused_norm_gemm` shape nor an SDPA region carrying online "
            "softmax state has a Trainium template yet",
        )
    if matmul:
        return "tiled_gemm"
    if _declares(body, "reduce", op="max") or _declares(body, "layout"):
        return "softmax"
    if reduce_ and _declares(body, "elementwise", op="rsqrt"):
        return "rmsnorm"
    return "tiled_gemm"


def lower(doc: Mapping, device: DeviceSpec) -> LoweredNkiKernel:
    """Lower one PKIR region to NKI for `device` with whichever template covers its shape."""
    return TEMPLATES[template_for(doc)](doc, device)
