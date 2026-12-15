"""PKIR -> CUDA lowering: tiles, copies, mma, reductions, exp, carried state.

Three templates live here, and `lower(doc, target)` picks between them by the constructs the
region's body declares, so `nomad.lowering.lower` has one CUDA entry point:

| template | region | selected when |
|---|---|---|
| `tiled_gemm` | `Y = X * W^T`, staged tile GEMM | no `rescale`, no `reduce` |
| `fused_norm_gemm` | RMSNorm fused into the GEMM prologue | a `reduce`, no `rescale` |
| `sdpa` | fused attention, online (streaming) softmax | a `rescale` |

Routing on the declared construct rather than trying each template in turn keeps the diagnostic
truthful: a document that *almost* matches one template reports that template's located `L-*`
field, instead of the last template's complaint about a step shape it was never meant to cover.
`rescale` is the discriminator for the attention region because it is the one step kind only
loop-carried state needs (contract §10.2); an online-softmax region declares `reduce` as well,
which is why `rescale` is tested first.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nomad.lowering.cuda.fused_norm_gemm import FusedNormGemmRegion, LoweredFusedKernel
from nomad.lowering.cuda.fused_norm_gemm import lower as lower_fused_norm_gemm
from nomad.lowering.cuda.sdpa import LoweredAttentionKernel, LoweredSdpaKernel, SdpaRegion
from nomad.lowering.cuda.sdpa import lower as lower_sdpa
from nomad.lowering.cuda.tiled_gemm import SM86, CudaTarget, GemmRegion, LoweredKernel
from nomad.lowering.cuda.tiled_gemm import lower as lower_tiled_gemm

__all__ = [
    "SM86",
    "TEMPLATES",
    "CudaTarget",
    "FusedNormGemmRegion",
    "GemmRegion",
    "LoweredAttentionKernel",
    "LoweredFusedKernel",
    "LoweredKernel",
    "LoweredSdpaKernel",
    "SdpaRegion",
    "lower",
    "lower_fused_norm_gemm",
    "lower_sdpa",
    "lower_tiled_gemm",
    "template_for",
]

#: Template name -> entry point. The agent-facing name of each covered region shape.
TEMPLATES = {
    "tiled_gemm": lower_tiled_gemm,
    "fused_norm_gemm": lower_fused_norm_gemm,
    "sdpa": lower_sdpa,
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
    body = doc.get("body")
    if _declares(body, "rescale"):
        return "sdpa"
    return "fused_norm_gemm" if _declares(body, "reduce") else "tiled_gemm"


def lower(doc: Mapping, target: CudaTarget = SM86) -> LoweredKernel:
    """Lower one PKIR region to CUDA with whichever template covers its shape."""
    return TEMPLATES[template_for(doc)](doc, target)
