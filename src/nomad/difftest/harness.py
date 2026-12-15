"""Differential tests: a candidate realization against the fp32 oracle over the block's shape table.

A candidate is any callable with the reference signature (x, params, shape) -> y. Each shape is
compared with torch.testing's closeness rule at atol = rtol = 2e-2 (fixed by docs/pkir-spec.md §8)
and yields one ShapeResult. A failure names the worst element; a crash is a result, not a harness
exception.

**The worst element locates the TENSOR, not the DOCUMENT, and the agent edits the document.** This
sentence used to end "so the agent gets a located diagnostic instead of a bare 'mismatch'", which
is true of the tensor and false of the thing being repaired, and it is probably why nobody checked:
we had already told ourselves the diagnostic was located. The `D-MISMATCH` built from these results
carries `pointer: "/body"` -- the whole kernel body -- and cannot do better, because a GEMM output
element accumulates over every trip of the reduction loop, so the set of steps contributing to
`y[i, j]` genuinely is the entire body. Any narrower pointer would be a guess about where the bug
probably is dressed as a fact about where the element came from.

**Every result carries the tolerance it was judged at.** `2e-2` is no longer the whole story: the
fused `norm_gemm` pattern's absolute tolerance is *derived per shape binding* from the case's own
operands (`nomad.difftest.groups.GROUP_ATOL` / `norm_gemm_atol`, derived in `docs/tolerances.md`),
because its realization must round an intermediate the oracle keeps in fp32 and that error is
proportional to the operands rather than to the result. A recorded "G4: match" that does not say
what it matched *to* is therefore not a checkable claim, so `compare` records the `atol` and `rtol`
it actually used and `harness/check.py` copies them into `metrics.difftest` with the rest of the
result. They are `None` exactly when no element was compared -- a crash, or a shape/dtype
mismatch -- so an absent threshold always means "no comparison happened", never "the default".
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

from nomad.reference.block import SHAPES, BlockParams, BlockShape, make_inputs, reference_fp32

ATOL = RTOL = 2e-2

Candidate = Callable[[torch.Tensor, BlockParams, BlockShape], torch.Tensor]


@dataclass(frozen=True)
class ShapeResult:
    shape: str
    ok: bool
    error: str | None = None  # crash, or wrong shape/dtype: no numeric comparison was made
    max_abs_err: float = 0.0
    mismatched: int = 0  # elements with |y - ref| > atol + rtol * |ref|, NaN included
    numel: int = 0
    worst_index: tuple[int, ...] | None = None  # argmax |y - ref|
    #: The thresholds `ok` / `mismatched` were decided at. `None` when nothing was compared, so a
    #: missing threshold can never be read as the `ATOL`/`RTOL` default (see the module docstring).
    atol: float | None = None
    rtol: float | None = None


def compare(
    y: torch.Tensor, ref: torch.Tensor, shape_id: str, *, atol: float = ATOL, rtol: float = RTOL
) -> ShapeResult:
    if y.shape != ref.shape or y.dtype != ref.dtype:
        got, want = f"{tuple(y.shape)} {y.dtype}", f"{tuple(ref.shape)} {ref.dtype}"
        return ShapeResult(shape_id, ok=False, error=f"got {got}, expected {want}")
    if ref.numel() == 0:
        return ShapeResult(shape_id, ok=True, atol=atol, rtol=rtol)
    y32, r32 = y.float(), ref.float()
    bad = ~torch.isclose(y32, r32, atol=atol, rtol=rtol)
    err = torch.nan_to_num((y32 - r32).abs(), nan=float("inf"))
    worst = torch.unravel_index(err.argmax(), err.shape)
    return ShapeResult(
        shape_id,
        ok=not bool(bad.any()),
        max_abs_err=float(err.max()),
        mismatched=int(bad.sum()),
        numel=err.numel(),
        worst_index=tuple(int(i) for i in worst),
        atol=atol,
        rtol=rtol,
    )


def run(
    candidate: Candidate,
    shapes: Iterable[BlockShape] = SHAPES,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    seed: int = 0,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> list[ShapeResult]:
    """Run a candidate over the shape table. A CUDA fault poisons the context for later shapes,
    so the mutant study should call this once per candidate in a fresh subprocess."""
    results = []
    for shape in shapes:
        x, params = make_inputs(shape, dtype=dtype, device=device, seed=seed)
        ref = reference_fp32(x, params, shape)
        try:
            y = candidate(x, params, shape)
            if y.is_cuda:
                torch.cuda.synchronize()  # surface asynchronous kernel faults here
        except Exception as exc:
            results.append(ShapeResult(shape.id, ok=False, error=f"{type(exc).__name__}: {exc}"))
            continue
        results.append(compare(y, ref, shape.id, atol=atol, rtol=rtol))
    return results


def time_ms(fn: Callable[[], object], *, iters: int = 100, warmup: int = 10) -> float:
    """Mean milliseconds per call on the current CUDA stream, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters
