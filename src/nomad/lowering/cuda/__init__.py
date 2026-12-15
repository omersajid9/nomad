"""PKIR -> CUDA lowering: tiles, copies, mma, reductions, exp.

Two templates live here, and `lower(doc, target)` picks between them by the constructs the region's
body declares, so `nomad.lowering.lower` has one CUDA entry point:

| template | region | selected when |
|---|---|---|
| `tiled_gemm` | `Y = X * W^T`, staged tile GEMM | the body declares no `reduce` |
| `fused_norm_gemm` | RMSNorm fused into the GEMM prologue | the body declares a `reduce` |

Routing on `reduce` rather than trying each template in turn keeps the diagnostic truthful: a
document that *almost* matches one template reports that template's located `L-*` field, instead of
the last template's complaint about a step shape it was never meant to cover.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nomad.lowering.cuda.fused_norm_gemm import FusedNormGemmRegion, LoweredFusedKernel
from nomad.lowering.cuda.fused_norm_gemm import lower as lower_fused_norm_gemm
from nomad.lowering.cuda.tiled_gemm import SM86, CudaTarget, GemmRegion, LoweredKernel
from nomad.lowering.cuda.tiled_gemm import lower as lower_tiled_gemm

__all__ = [
    "SM86",
    "TEMPLATES",
    "CudaTarget",
    "FusedNormGemmRegion",
    "GemmRegion",
    "LoweredFusedKernel",
    "LoweredKernel",
    "lower",
    "lower_fused_norm_gemm",
    "lower_tiled_gemm",
    "template_for",
]

#: Template name -> entry point. The agent-facing name of each covered region shape.
TEMPLATES = {
    "tiled_gemm": lower_tiled_gemm,
    "fused_norm_gemm": lower_fused_norm_gemm,
}


def _declares(body: Any, kind: str) -> bool:
    """True when `body` contains a step of `kind`, at any loop depth."""
    if not isinstance(body, list):
        return False
    for step in body:
        if not isinstance(step, Mapping):
            continue
        if kind in step:
            return True
        loop = step.get("for")
        if isinstance(loop, Mapping) and _declares(loop.get("body"), kind):
            return True
    return False


def template_for(doc: Mapping) -> str:
    """The CUDA template covering `doc`'s region shape, by the constructs its body declares."""
    return "fused_norm_gemm" if _declares(doc.get("body"), "reduce") else "tiled_gemm"


def lower(doc: Mapping, target: CudaTarget = SM86) -> LoweredKernel:
    """Lower one PKIR region to CUDA with whichever template covers its shape."""
    return TEMPLATES[template_for(doc)](doc, target)
