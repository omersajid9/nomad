"""PKIR -> CUDA lowering: tiles, copies, mma, reductions, exp, carried state, index maps.

Five templates live here, and `lower(doc, target)` picks between them by the constructs the
region's body declares, so `nomad.lowering.lower` has one CUDA entry point:

| template | region | selected when |
|---|---|---|
| `sdpa` | fused attention, online (streaming) softmax | a `rescale` |
| `fused_norm_gemm` | RMSNorm fused into the GEMM prologue | a `matmul` and a `reduce` |
| `tiled_gemm` | `Y = X * W^T`, staged tile GEMM | a `matmul`, no `reduce` |
| `layout` | boundary head split / merge, staged index maps | a body of `copy` steps only |
| `rmsnorm` | standalone two-pass RMSNorm | a `reduce` and an `rsqrt`, no `matmul` |

Routing on the declared construct rather than trying each template in turn keeps the diagnostic
truthful: a document that *almost* matches one template reports that template's located `L-*`
field, instead of the last template's complaint about a step shape it was never meant to cover.
`rescale` is the discriminator for the attention region because it is the one step kind only
loop-carried state needs (contract §10.2); an online-softmax region declares `reduce` as well,
which is why `rescale` is tested first. **That ordering is load-bearing; do not reorder it.**

Each arm discriminates *positively*, on a construct the covered region must declare, and a region
matching none of them gets the last arm: `template_for` returns `None` and `lower` raises a located
**`L-UNSUPPORTED`** naming the step kinds the body does declare. Before that arm existed, `norm`,
`split` and `merge` fell through to `fused_norm_gemm` and `tiled_gemm` respectively and each
reported that *its own* body pattern was not matched -- four diagnostics about regions those
templates were never meant to cover (`gpu/REQUESTS.md`). `L-UNSUPPORTED` is **not** in
`harness/check.py`'s `_AGENT_FIXABLE_LOWERING`, so a post-G2 lowering refusal still exits **2** as
agent-contract §6 requires; only the code and the message change. Granting the exit 1 the GPU box
asked for would silently un-fix the `m09` mutation-study result, which rests on exit 2 being right.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nomad.lowering.common import LoweringError
from nomad.lowering.cuda.fused_norm_gemm import FusedNormGemmRegion, LoweredFusedKernel
from nomad.lowering.cuda.fused_norm_gemm import lower as lower_fused_norm_gemm
from nomad.lowering.cuda.rmsnorm import LoweredRmsNormKernel, RmsNormRegion
from nomad.lowering.cuda.rmsnorm import lower as lower_rmsnorm
from nomad.lowering.cuda.sdpa import LoweredAttentionKernel, LoweredSdpaKernel, SdpaRegion
from nomad.lowering.cuda.sdpa import lower as lower_sdpa
from nomad.lowering.cuda.split_merge import LayoutRegion, LoweredLayoutKernel
from nomad.lowering.cuda.split_merge import lower as lower_layout
from nomad.lowering.cuda.tiled_gemm import SM86, CudaTarget, GemmRegion, LoweredKernel
from nomad.lowering.cuda.tiled_gemm import lower as lower_tiled_gemm

__all__ = [
    "SM86",
    "TEMPLATES",
    "CudaTarget",
    "FusedNormGemmRegion",
    "GemmRegion",
    "LayoutRegion",
    "LoweredAttentionKernel",
    "LoweredFusedKernel",
    "LoweredKernel",
    "LoweredLayoutKernel",
    "LoweredRmsNormKernel",
    "LoweredSdpaKernel",
    "RmsNormRegion",
    "SdpaRegion",
    "lower",
    "lower_fused_norm_gemm",
    "lower_layout",
    "lower_rmsnorm",
    "lower_sdpa",
    "lower_tiled_gemm",
    "template_for",
]

#: Template name -> entry point. The agent-facing name of each covered region shape.
TEMPLATES = {
    "tiled_gemm": lower_tiled_gemm,
    "fused_norm_gemm": lower_fused_norm_gemm,
    "sdpa": lower_sdpa,
    "layout": lower_layout,
    "rmsnorm": lower_rmsnorm,
}


def _declares(body: Any, kind: str, op: str | None = None) -> bool:
    """True when `body` contains a step of `kind` (with `op`, if given), at any loop depth."""
    if not isinstance(body, list):
        return False
    for step in body:
        if not isinstance(step, Mapping):
            continue
        if kind in step:
            found = step[kind]
            if op is None or (isinstance(found, Mapping) and found.get("op") == op):
                return True
        loop = step.get("for")
        if isinstance(loop, Mapping) and _declares(loop.get("body"), kind, op):
            return True
    return False


def _step_kinds(body: Any, into: set[str] | None = None) -> set[str]:
    """Every step kind `body` declares, at any loop depth, for an honest `L-UNSUPPORTED`."""
    found = set() if into is None else into
    if not isinstance(body, list):
        return found
    for step in body:
        if not isinstance(step, Mapping):
            continue
        for kind, value in step.items():
            if kind == "for" and isinstance(value, Mapping):
                found.add("for")
                _step_kinds(value.get("body"), found)
            else:
                found.add(str(kind))
    return found


def _only_copies(body: Any) -> bool:
    """True when the body is a non-empty sequence of top-level `copy` steps and nothing else.

    That is the shape of a boundary layout: `split`/`merge` are index maps staged through one
    scratch tile (agent-contract §4), so every step is a `copy` and there is no loop to carry. The
    `layout` template reports the pair count and the slices; this only has to route to it.
    """
    return (
        isinstance(body, list)
        and len(body) > 0
        and all(isinstance(step, Mapping) and list(step) == ["copy"] for step in body)
    )


def template_for(doc: Mapping) -> str | None:
    """The CUDA template covering `doc`'s region shape, or `None` when no template covers it.

    Each arm names a construct the covered region *must* declare, so the fall-through is "no
    template", never "the last template in the list". See the module docstring for the ordering.
    """
    body = doc.get("body")
    if _declares(body, "rescale"):
        return "sdpa"
    if _declares(body, "matmul"):
        return "fused_norm_gemm" if _declares(body, "reduce") else "tiled_gemm"
    if _only_copies(body):
        return "layout"
    if _declares(body, "reduce") and _declares(body, "elementwise", "rsqrt"):
        # `rsqrt` of the row statistic is what makes a reducing vector region an RMSNorm rather
        # than, say, a softmax (which reduces too, and whose transcendental is `exp`). Without it
        # the region falls through to `L-UNSUPPORTED`, which is the truth: this backend has no
        # softmax template, and routing one at the RMSNorm matcher would report a body-pattern
        # mismatch from a template that was never meant to cover it.
        return "rmsnorm"
    return None


def lower(doc: Mapping, target: CudaTarget = SM86) -> LoweredKernel:
    """Lower one PKIR region to CUDA with whichever template covers its shape.

    A region no template covers is a located `L-UNSUPPORTED` at `/body`, naming the step kinds the
    body declares and the shapes this backend covers -- not a body-pattern complaint from a
    template that was never meant to cover it.
    """
    template = template_for(doc)
    if template is None:
        declared = ", ".join(sorted(_step_kinds(doc.get("body")))) or "no steps"
        raise LoweringError(
            "L-UNSUPPORTED",
            "/body",
            f"no CUDA template covers a region whose body declares {declared}; {target.name} "
            "covers `rescale` (attention), `matmul` with a `reduce` (fused RMSNorm -> GEMM), "
            "`matmul` alone (tiled GEMM), a `reduce` with an `rsqrt` (RMSNorm), and a body of "
            "`copy` steps alone (a boundary head split/merge)",
        )
    return TEMPLATES[template](doc, target)
