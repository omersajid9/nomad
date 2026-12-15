"""Experiment 1: fused-attention-block latency, NOMAD vs eager / SDPA / `torch.compile`.

One row per (shape, implementation) over the shape table in `src/nomad/reference/block.py`, plus a
`best-baseline` row per shape and a final `GEOMEAN` row carrying the geometric-mean speedup of the
NOMAD candidate over the fastest baseline.

Timing follows agent-contract §6 G5 literally: **median** of `--iters` timed calls after
`--warmup` warmups, each call timed with its own CUDA event pair. `nomad.difftest.harness.time_ms`
instead reports the mean of one event pair wrapped around the whole loop; both numbers are emitted
(`ms_median`, `ms_loop_mean`) so the difference is visible rather than argued about.

Weight transforms implied by plan rewrites run once at load and are NOT timed, which is the same
treatment `torch.compile` gets for constant folding (agent-contract §4). Nothing in this table
amortizes a per-call cost into a setup cost beyond that.

What this host can do: nothing. There is no NVIDIA driver here, so every CUDA row is emitted with
`status=unavailable` and the reason, never a fabricated or interpolated number. `--device cpu`
exists only to prove the script runs end to end before the one-shot GPU session; CPU rows are
labelled `device=cpu` and are not comparable to the GPU table.

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    # here (no GPU): writes explicit unavailable rows
    uv run python experiments/latency/block_latency.py --out results/latency/block.csv
    # plumbing smoke test, CPU, tiny shapes, fp32
    uv run python experiments/latency/block_latency.py --device cpu --smoke
    # on the GPU box, with an admitted block workspace for the NOMAD column
    uv run python experiments/latency/block_latency.py --run-dir results/runs/block --out block.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import platform
import statistics
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch

from nomad.difftest.harness import compare
from nomad.reference.block import BASELINES, SHAPES, BlockShape, make_inputs, reference_fp32

REPO_ROOT = Path(__file__).resolve().parents[2]

FIELDS = [
    "shape",
    "batch",
    "seq",
    "d_model",
    "n_heads",
    "causal",
    "impl",
    "device",
    "dtype",
    "timer",
    "ms_median",
    "ms_loop_mean",
    "ms_p10",
    "ms_p90",
    "speedup_vs_best_baseline",
    "max_abs_err",
    "correct",
    "status",
    "reason",
]

NO_CUDA_REASON = (
    "no CUDA runtime on this host (torch.cuda.is_available() is False; this box is a "
    "trn2.48xlarge with no NVIDIA driver). G4/G5 and Compute Sanitizer cannot run here."
)


def _smoke_shapes() -> tuple[BlockShape, ...]:
    """Tiny shapes for the CPU plumbing check; deliberately not the measurement table."""
    return (
        BlockShape(batch=1, seq=8, d_model=64, n_heads=4),
        BlockShape(batch=2, seq=5, d_model=32, n_heads=2, causal=True),
    )


def time_cuda(fn: Callable[[], object], iters: int, warmup: int) -> dict[str, float]:
    """Per-call CUDA-event timing: median (the contract's number) plus loop mean and p10/p90."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    loop_start = torch.cuda.Event(enable_timing=True)
    loop_end = torch.cuda.Event(enable_timing=True)
    loop_start.record()
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    loop_end.record()
    torch.cuda.synchronize()
    per_call = sorted(starts[i].elapsed_time(ends[i]) for i in range(iters))
    return {
        "median": statistics.median(per_call),
        "loop_mean": loop_start.elapsed_time(loop_end) / iters,
        "p10": per_call[max(0, int(0.10 * (iters - 1)))],
        "p90": per_call[min(iters - 1, int(0.90 * (iters - 1)))],
    }


def time_cpu(fn: Callable[[], object], iters: int, warmup: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    per_call: list[float] = []
    loop_start = time.perf_counter()
    for _ in range(iters):
        call_start = time.perf_counter()
        fn()
        per_call.append((time.perf_counter() - call_start) * 1e3)
    loop_ms = (time.perf_counter() - loop_start) * 1e3
    per_call.sort()
    return {
        "median": statistics.median(per_call),
        "loop_mean": loop_ms / iters,
        "p10": per_call[max(0, int(0.10 * (iters - 1)))],
        "p90": per_call[min(iters - 1, int(0.90 * (iters - 1)))],
    }


def nomad_candidate(run_dir: str | Path | None) -> tuple[Callable | None, str]:
    """Load the NOMAD block implementation from an admitted workspace.

    No admitted `attention_block` workspace exists yet, so there is nothing to time. Returns
    `(None, reason)` in that case; the reason goes straight into the CSV.

    This text has now been corrected **twice**, and both corrections were in the same direction --
    the stated blocker was always worse than the real one, so it is worth saying what it is now and
    how it moved.

    1. It used to say the block's `norm` / `split` / `attn` / `merge` groups are rejected at G1 with
       `S-UNSUPPORTED`, which stopped being true when PKIR v0.2 constructs landed. `S-UNSUPPORTED`
       says the IR cannot express the region; `L-TEMPLATE` says it can and no backend template
       covers it. The block has **passed G0-G2** since then, measured on `sm86`
       (`gpu/out/20261215-031003-*/gates.csv`: `attention_block SUMMARY admitted G2`).
    3. The gate then moved *again*, and earlier: a G2 symbolic-equivalence check (`V-EQUIV`) now
       rejects the unpinned divisor before G3 ever runs, so the scaffolded block's deepest admitted
       gate is **G1**. Measured here: `--upto G2` rejects with `V-EQUIV` on
       `kernels/norm.pkir.yaml`, reporting that the region's `rsqrt` argument "is 64x the
       reference's: divide the reduced sum by D, declaring `assume: ["D == <length>"]`". That is
       strictly better than the `L-TEMPLATE` it replaces -- the same defect, caught a gate earlier,
       named exactly. The pinned document is unaffected and still reaches G3 admitted with all six
       regions emitting, so the recipe below is unchanged.

    Three corrections to one sentence is worth a standing caution: **the gate that reports this
    defect keeps moving as the stack tightens, and the defect itself has never moved.** Cite the
    divisor, not the gate, unless the gate has just been measured.

    2. It then said four, later three, regions are rejected at G3 because no template covers them.
       With `sdpa`, `layout` and `rmsnorm` wired and the `L-UNSUPPORTED` fall-through in place
       (`9c939c0`, `8e9d683`), **five of the six regions lower** and exactly one `L-TEMPLATE`
       remains, on `norm`. It is not a missing template: the scaffold leaves the RMSNorm mean
       divisor a placeholder and `D` unpinned deliberately, because `block_v0` binds `D` to both
       1024 and 256 so no literal is correct for the task. Declaring the pin and dividing by it is
       one edit to one document and it is **the agent's edit**, not a gap in this backend.

    Measured here after making exactly that edit (`assume: ["D == 1024", "D % H == 0"]` and the
    divisor `1.0` -> `1024.0`): `--upto G3` is **admitted**, `lowered/` carries all six regions
    (`attn.cu merge.cu norm.cu out.cu qkv.cu split.cu`), and `--upto G5` stops only at
    `D-UNAVAILABLE` for want of a CUDA runtime.

    4. **That last sentence used to end "so this column is fillable on a GPU host today." It has now
       been tried on a GPU host and it was wrong.** Run `20261215-050410` on `sm_86` at head
       `1fa3a29` made exactly this edit, for both bindings, against a real device oracle
       (`{"execution": "device", "simulated": false}` -- not the simulator). The pinned block is
       admitted at G3 as promised and then **rejected at G4**, so there is still no admitted
       workspace and still no NOMAD row. What the divisor was hiding:

       - D=1024: **5 of 6 regions pass** (`norm`, `split`, `merge`, `qkv`, `out`, all 0 mismatched).
         `attn` fails -- 153,435 of 157,696 elements differ, worst |err| 4.048 at `(0, 15, 46, 15)`,
         judged at `atol = rtol = 2e-2`. That is a numerical defect, not a tolerance argument.
       - D=256: `norm`, `out`, `qkv` pass; `attn`, `split` and `merge` all crash on `head_dim == 32`
         (each region fixes the head dimension to one unlooped `tile.k`). These three crash
         identically in *both* workspaces, so they are a real parameterisation gap and not an
         artifact of which `D` was pinned.

       So the blocker has genuinely moved for the first time: it is no longer one unmade edit, it is
       `attn`'s numerics plus `head_dim == 32` support. Pinning the divisor was necessary and is
       done; it was not sufficient, and this file claimed otherwise for three revisions.

    5. **Both defects in correction 4 are fixed, every region now passes on silicon, and the column
       is still empty.** Run `20261215-062004` on `sm_86`, through the runner's `blk` stage rather
       than by hand, at both bindings, real device oracle in both
       (`{"execution": "device", "simulated": false}`). Verified from each run's
       `diagnostics/latest.json`:

       - D=1024: **6 of 6 regions pass, 0 mismatched.** `attn` is `0 / 157,696` differ, max abs err
         **0.00048828125** -- the 153,435-element mismatch is gone, closed by the score-scale fix.
       - D=256: **6 of 6 regions pass, 0 mismatched.** `attn` is `0 / 2,048` differ, max abs err
         0.0009765625 -- the `head_dim == 32` crashes are gone, closed by per-binding documents
         (`kernel_doc_for_binding`).
       - **12 of 12 own-binding verdicts pass and there is not one mismatch in either run**, all at
         `atol = rtol = 2e-2` unchanged. No guard was weakened and no tolerance was moved.

       And both runs are still `verdict: rejected, gate: difftest`, with `metrics.timing == null`.
       G4 evaluates **every** binding the task declares, and one workspace carries one document per
       region, so each run also contains the other binding's shapes, which refuse against the
       document's own `assume` (`assume violated: D == 1024`) or its head-dim guard. Those refusals
       are correct behaviour -- they are a document declining a shape it does not claim -- and they
       are also what rejects the workspace.

       So the blocker has moved a fourth time, and it is now the narrowest it has ever been and
       entirely ours: **not** a missing template, **not** an unpinned divisor, **not** `attn`
       numerics, **not** `head_dim == 32`, but that admission is quantified over bindings while a
       per-binding document answers for one. The mechanism to fix it already exists and is used by
       `nomad init` (`graph/plan.py` normalizes a list-valued `pkir:` into `pkir` + `variants`;
       `harness/check.py::group_selection` picks the covering document per binding), and
       `experiments/latency/block_g4.py` does not use it yet. That is this file's own dependency,
       not a gap in the compiler.

    6. **Correction 6, and this one resolves the series: the block is admitted and timed.** Session
       `20261215-072005` ran `block_g4.py --all-bindings` into a `blkall` workspace, giving each
       region a document *per binding*, so selection resolves every binding to a covering document
       and there is no uncovered shape left to refuse. That workspace is **`verdict: admitted`,
       `gate: timing`, 0 diagnostics**, with a real device oracle and
       `timing_source: {"estimated": false, "measured": true, "source": "cuda-events"}`.
       Correction 5's blocker -- "admission is quantified over bindings while a per-binding
       document answers for one" -- was the right diagnosis, and supplying a document per binding
       was the fix.

       **The admission reproduces in every sweep since; the timing does not.** Over the four
       sessions in `experiments/latency/on-gpu/block_g5.csv`, all four admitted at `timing` with 0
       diagnostics and all four report a different speedup. Per-binding geomeans below are taken
       over the **four regions timed in every session** (`qkv`, `attn`, `merge`, `out`), because the
       reported `geomean_speedup` changed denominator mid-series:

       | | `072005` | `073006` | `074007` | `075008` |
       |---|---|---|---|---|
       | reported `geomean_speedup` | 1.2746 | 1.1742 | 1.2943 | 1.7427 |
       | rows counted / total | 8/12 | 8/12 | 8/12 | 10/12 |
       | D=1024, common four | 1.0057 | 0.8682 | 0.9751 | 1.0319 |
       | D=256, common four | 1.6155 | 1.5880 | 1.7181 | 1.8087 |

       **Never quote the geomean without its denominator**, and never compare two of them across a
       change of denominator. `norm` had no torch baseline (fixed at `786f8e3`) and `split` raised
       `TypeError` in the timing path (fixed at `b720aeb`); `075008` is the first sweep carrying the
       `split` half, which is why its reported figure is over 10 rows and is **not** comparable to
       the three before it.

       **A prediction this file got wrong, in the direction that flatters us.** I wrote that timing
       `split` would push the geomean *down*, because `split` is one of the two regions doing a full
       round trip through global memory. It came back at **4.7668 and 4.4667, the two fastest rows
       in the table.** The reasoning confused an absolute cost with a ratio: `split`'s baseline,
       `eager_layout`, is a reshape/permute/contiguous and pays the same round trip, so the number
       compares our copy kernel against torch's copy kernel. That is precisely what the
       `speedup_is_vs` column of the curated table exists to warn about, and the warning was already
       written when the prediction was made.

       **What survives every session is per region, and it is the SIGN, not the magnitude.** At
       D=1024 `qkv` is below 1.0 in all seven sessions but spans 0.8132-0.8542, and `out` is above
       1.0 in all seven at 1.0484-1.0652. An earlier version of this note quoted `qkv` as
       "0.8432-0.8465 -- agreeing to 0.4% across four independent sessions, the tightest figure in
       the table". Sessions 144009 and 145006 broke that band in opposite directions within a day
       (0.8542, then 0.8132). The quote was wrong when it was written, not merely overtaken:
       `kernel_ms` spans 6.7% and `torch_ms` 6.6% over these sessions, correlated at r=0.86, and a
       ratio of two quantities that each wander 6.6% is not a 0.4% quantity. `attn` at D=1024 is
       below 1.0 in every session but spans 0.5574-0.8012, a 1.44x spread: its *sign* is quotable,
       its magnitude is not -- and that is now true of every region here. At D=256 every
       timed region is faster in every session. So at the binding this block's shape table is
       written over, two of four common regions are reproducibly slower than eager, one is just
       above parity, and the aggregate straddles 1.0. Every speedup is also a region against its own
       torch equivalent -- there is **no whole-block aggregate in the report at all**, so none of it
       is comparable to the ~0.24 ms fused `sdpa` / `compile` rows in this very file.

       **This still does not fill the `nomad` column of `block_latency.csv`, and the reason is now a
       different one.** The numbers exist, they are measured, and they are per region; this table's
       `nomad` column is a whole-block latency. Filling it from a sum over regions would be
       assembling an end-to-end figure out of parts that were never timed end to end, with `split`
       missing from the sum. The honest position is that the block's timing lives in
       `on-gpu/block_g5.csv`, keyed by region, and this column stays `unavailable` until a
       whole-block callable can actually be timed -- which is the limitation recorded at the bottom
       of this function, not a missing gate.

    Three corrections to one sentence became six, and they did not converge on a smaller claim --
    each one replaced a blocker with a different, truer blocker. The gate kept moving while the
    defect stood still, until the gate was finally *run*; then a second, larger defect appeared
    behind the first; then both were fixed and a third appeared behind *them*, in the harness rather
    than the kernels; and when that one was fixed the workspace admitted, whereupon the obstacle
    stopped being a gate at all and became the difference between a per-region table and an
    end-to-end measurement. **A blocker you have only ever reasoned about is a hypothesis.** Note
    what correction 5 cost the project nothing to admit and would have cost it a lot to fudge: every
    number needed for a latency row existed and was correct, and the row was still not claimable,
    because "every region is right at its own binding" is not the same proposition as "the workspace
    is admitted". Correction 6 is the other half of the same lesson -- the workspace is now
    admitted, and the row is *still* not claimable, because "admitted and timed per region" is
    not the same proposition as "this is how fast the block runs" either. Each correction has been
    a claim narrowing to the thing actually measured.

    Curated GPU tables from before each correction keep whatever their session wrote
    (`experiments/README.md` §5.1, rule 3), so the copies of this string may differ by wording
    without differing by host.
    """
    if run_dir is None:
        return None, (
            "no --run-dir given: there is no admitted attention_block workspace to time. "
            "As scaffolded the block is rejected over its RMSNorm mean divisor, a placeholder "
            "`div 1.0` that no `assume` pins -- deliberately, because block_v0 binds D to both "
            "1024 and 256, so no literal is right for the task and declaring the pin is the "
            'agent\'s edit. That edit has now been made and run on a GPU (`assume: ["D == 1024"]` '
            "and a matching 1024.0 divisor, sm_86, run 20261215-050410, real device oracle): the "
            "block is admitted at G3 with all six regions emitting CUDA, and is then REJECTED AT "
            "G4, so there is still no admitted workspace and this column is still empty. Earlier "
            "copies of this string said the column was fillable on a GPU host; G4 has now been "
            "measured and that was wrong. UPDATED after run 20261215-062004 (both bindings, via "
            "the blk stage, real device oracle): the two defects that rejection exposed are both "
            "FIXED and every region now passes on silicon -- 12 of 12 own-binding verdicts, 0 "
            "mismatched, attn 0/157,696 at D=1024 and 0/2,048 at D=256, atol=rtol=2e-2 unchanged. "
            "The workspace is STILL rejected at G4 and metrics.timing is still null, because G4 "
            "evaluates every binding the task declares while a workspace carries one document per "
            "region, so the other binding's shapes refuse against the document's own assume. The "
            "blocker is no longer the divisor, nor attn's numerics, nor head_dim == 32: it is that "
            "admission is quantified over bindings and a per-binding document answers for one. "
            "RESOLVED in run 20261215-072005 (--all-bindings, a document per region per binding): "
            "that workspace IS admitted at G5 with measured cuda-event timing. THE ADMISSION "
            "REPRODUCES IN EVERY SWEEP SINCE AND THE SPEEDUP DOES NOT -- every blkall session is "
            "admitted at gate timing with 0 diagnostics, and every one reports a different geomean "
            "(over 8 of its 12 rows before b720aeb and 10 of 12 after, so two reported geomeans "
            "are comparable only at equal coverage: norm had no torch baseline, split raised "
            "TypeError in "
            "the timing path, fixed at b720aeb). Per-session geomeans and the per-region spread "
            "are in experiments/latency/on-gpu/block_g5.csv; do not quote one session's figure "
            "as a property of the block. What holds in every session is per region, at the large "
            "binding: qkv at D=1024 and attn at D=1024 are both reproducibly SLOWER than eager. "
            "This column is STILL unavailable, for a "
            "new reason: those are per-region speedups against each region's own torch "
            "equivalent, the report carries no whole-block aggregate, and summing regions "
            "that were never timed "
            "end to end -- with split missing from the sum -- would manufacture the number rather "
            "than measure it. The block's timing is in experiments/latency/on-gpu/block_g5.csv, "
            "keyed by region. See nomad_candidate's docstring, corrections 4 through 6."
        )
    root = Path(run_dir)
    result = root / "result.json"
    if not result.is_file():
        return None, f"{result} not found: run `nomad submit` on an admitted workspace first"
    data = json.loads(result.read_text(encoding="utf-8"))
    if data.get("status") != "admitted":
        return None, f"{result}: status is {data.get('status')!r}, not 'admitted'"
    return None, (
        f"{result} is admitted but this runner cannot yet assemble a whole-block callable from "
        "per-group lowered regions; time it through `nomad check --upto G5` instead and read "
        "metrics.timing / metrics.geomean_speedup"
    )


def baseline_rows(
    shape: BlockShape,
    *,
    device: str,
    dtype: torch.dtype,
    iters: int,
    warmup: int,
    timer: Callable[[Callable[[], object], int, int], dict[str, float]],
    timer_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    x, params = make_inputs(shape, dtype=dtype, device=device)
    ref = reference_fp32(x, params, shape)
    for name, fn in BASELINES.items():
        call = partial(fn, x, params, shape)
        try:
            # The first call also triggers torch.compile's build, which must not be timed.
            result = compare(call(), ref, shape.id)
            times = timer(call, iters, warmup)
        except Exception as exc:  # a baseline that cannot run is a row, not a crash
            rows.append(
                {
                    "impl": name,
                    "status": "error",
                    "reason": f"{type(exc).__name__}: {exc}"[:300],
                }
            )
            continue
        rows.append(
            {
                "impl": name,
                "timer": timer_name,
                "ms_median": round(times["median"], 5),
                "ms_loop_mean": round(times["loop_mean"], 5),
                "ms_p10": round(times["p10"], 5),
                "ms_p90": round(times["p90"], 5),
                "max_abs_err": f"{result.max_abs_err:.3e}",
                "correct": result.ok,
                "status": "ok",
                "reason": "",
            }
        )
    return rows


def run(
    shapes: tuple[BlockShape, ...],
    *,
    device: str,
    dtype: torch.dtype,
    iters: int,
    warmup: int,
    run_dir: str | Path | None,
) -> list[dict[str, Any]]:
    cuda_ok = torch.cuda.is_available()
    timer, timer_name = (
        (time_cuda, "cuda_event") if device == "cuda" else (time_cpu, "perf_counter")
    )
    candidate, candidate_reason = nomad_candidate(run_dir)
    dtype_name = str(dtype).removeprefix("torch.")

    rows: list[dict[str, Any]] = []
    speedups: list[float] = []
    for shape in shapes:
        base = {
            "shape": shape.id,
            "batch": shape.batch,
            "seq": shape.seq,
            "d_model": shape.d_model,
            "n_heads": shape.n_heads,
            "causal": shape.causal,
            "device": device,
            "dtype": dtype_name,
            "timer": timer_name,
        }
        if device == "cuda" and not cuda_ok:
            for name in (*BASELINES, "best-baseline", "nomad"):
                rows.append(
                    {**base, "impl": name, "status": "unavailable", "reason": NO_CUDA_REASON}
                )
            continue

        measured = baseline_rows(
            shape,
            device=device,
            dtype=dtype,
            iters=iters,
            warmup=warmup,
            timer=timer,
            timer_name=timer_name,
        )
        rows.extend({**base, **row} for row in measured)
        ok = [row for row in measured if row["status"] == "ok"]
        if ok:
            best = min(ok, key=lambda row: row["ms_median"])
            rows.append(
                {
                    **base,
                    **best,
                    "impl": "best-baseline",
                    "reason": f"fastest of {', '.join(r['impl'] for r in ok)}: {best['impl']}",
                }
            )
        if candidate is None:
            rows.append(
                {**base, "impl": "nomad", "status": "unavailable", "reason": candidate_reason}
            )
            continue
        call = partial(candidate, *make_inputs(shape, dtype=dtype, device=device), shape)
        times = timer(call, iters, warmup)
        speedup = best["ms_median"] / times["median"] if ok else None
        if speedup:
            speedups.append(speedup)
        rows.append(
            {
                **base,
                "impl": "nomad",
                "ms_median": round(times["median"], 5),
                "ms_loop_mean": round(times["loop_mean"], 5),
                "ms_p10": round(times["p10"], 5),
                "ms_p90": round(times["p90"], 5),
                "speedup_vs_best_baseline": round(speedup, 4) if speedup else "",
                "status": "ok",
                "reason": "",
            }
        )

    geomean = (
        math.exp(sum(math.log(value) for value in speedups) / len(speedups)) if speedups else None
    )
    rows.append(
        {
            "shape": "GEOMEAN",
            "impl": "nomad",
            "device": device,
            "dtype": dtype_name,
            "timer": timer_name,
            "speedup_vs_best_baseline": round(geomean, 4) if geomean else "",
            "status": "ok" if geomean else "unavailable",
            "reason": ""
            if geomean
            else f"no NOMAD measurement on any shape: {candidate_reason or NO_CUDA_REASON}",
        }
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["f16", "f32"],
        help="default: f16 on "
        "cuda, f32 on cpu (fp16 eager on CPU is not representative of anything)",
    )
    parser.add_argument("--iters", type=int, default=100, help="timed calls per shape (§6 G5)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--smoke", action="store_true", help="tiny shapes, for a plumbing check")
    parser.add_argument("--shape", action="append", default=None, help="restrict to shape id(s)")
    parser.add_argument("--run-dir", default=None, help="admitted workspace for the NOMAD column")
    parser.add_argument("--out", default=None, help="CSV path (default: stdout)")
    args = parser.parse_args(argv)

    dtype = {"f16": torch.float16, "f32": torch.float32}[
        args.dtype or ("f16" if args.device == "cuda" else "f32")
    ]
    shapes = _smoke_shapes() if args.smoke else SHAPES
    if args.shape:
        wanted = set(args.shape)
        shapes = tuple(shape for shape in shapes if shape.id in wanted)
        if not shapes:
            parser.error(f"no shape in the table matches {sorted(wanted)}")
    iters, warmup = (10, 2) if args.smoke else (args.iters, args.warmup)

    print(
        json.dumps(
            {
                "host": platform.node(),
                "torch": torch.__version__,
                "cuda_build": torch.version.cuda,
                "cuda_runtime_available": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                "device": args.device,
                "dtype": str(dtype),
                "iters": iters,
                "warmup": warmup,
                "shapes": [shape.id for shape in shapes],
            },
            indent=2,
        ),
        file=sys.stderr,
    )

    rows = run(
        shapes,
        device=args.device,
        dtype=dtype,
        iters=iters,
        warmup=warmup,
        run_dir=args.run_dir,
    )
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buffer.getvalue()
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"# wrote {path}", file=sys.stderr)
    print(text, end="")
    return 0 if any(row["status"] == "ok" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
