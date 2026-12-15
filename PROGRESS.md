# NOMAD — Progress

**Updated:** 2026-12-15 10:05 · **Deadline:** 3 days
**Tests:** 407 passed, 4 failed, 92 deselected (started at 73 — the original 73 still pass unmodified). The 4 failures are tests asserting a region is *not yet* lowerable, which landing templates made false; their owner is updating them.

Progress % is my estimate from real diff size + files landed. It is **not verified** until the
track reports and `pytest` passes. Treat anything below 100% as "in flight, unproven".

The block below is refreshed automatically by the watchdog on every poll.

<!-- AUTO:BEGIN -->
**Last watchdog poll:** 2026-12-15 10:31:00

| Track | Files touched | Lines changed |
|---|---:|---:|
| CUDA-FUSED | 10 | 6267 |
| NKI-NORM | 8 | 3934 |
| SDPA | 3 | 2012 |
| REPORT | 5 | 4150 |
| AGENT-EVAL | 7 | 1779 |
| FUSED-G4 | 5 | 1540 |
| GRAPH-OPEN | 3 | 1339 |
| TRN-DEVICE | 12 | 2375 |
| FUSED-ACC | 4 | 1583 |
| GPU-LIAISON | 31 | 3588 |
| CUDA-SDPA | 2 | 2040 |

**CPU suite:** `2 failed, 438 passed, 92 deselected in 87.53s (0:01:27)`
<!-- AUTO:END -->

---

## Running now (5 parallel tracks)

| # | Item | Track | Progress | ETA | One-liner |
|---|---|---|---|---|---|
| 16 | `V-EQUIV` symbolic equivalence at G2 | V-EQUIV | 70% | ~30 min | The proposal's largest unimplemented promise. Already closed a **false-clean** in the witness generator on the way in. |
| 17 | `norm`/`split`/`merge` CUDA templates + dispatcher arm | CUDA-BLOCK | 90% | ~15 min | **All six block regions now lower**; finishing the `COVERED` test split and the `norm` divisor placeholder. |
| 18 | ASPLOS report §5.5 + Table 6 rewrite | REPORT | 50% | ~40 min | Around the 96-run agent matrix. Must reach **zero** `check_numbers.py` drifts without loosening a check. |
| 19 | GPU channel (standing) | GPU-LIAISON | — | continuous | Answers `gpu/REQUESTS.md`, dispatches `gpu/TASKS.md`. **T8 in flight on the box.** |
| 20 | SDPA test reconciliation | CUDA-SDPA | 60% | ~20 min | 4 tests whose step indices shifted when the key-edge `mask` landed. |

**Blocked behind CUDA-BLOCK:** re-running the agent ablation on `attention_block`. Experiment 4 is
currently a **null result for a structural reason** — `qkv_proj` has one op, so graph mode's extra
action space is empty and **0 of 96 runs ever wrote `plan.yaml`**. E4 cannot be answered without a
genuinely multi-op task.

**Not started, deliberately:** Volta third device (proposal *stretch*), and the artifact /
reproducibility README (writing it before the numbers settle guarantees it is stale).

## Done

| Item | One-liner |
|---|---|
| **Device-neutral schema (NEUTRAL)** | **The 73 original tests pass UNMODIFIED.** `trn2.yaml` is now writable at all — the portability claim is no longer false at the type level. |
| → sm86 cost numbers unchanged | `shared_bytes 37888`, `register_bytes 16384`, `occupancy_hint 2`. Guessed `or 48` occupancy default removed; absent inputs now yield `null`. |
| **`V-OOB` + `V-DEADLOCK` (VERIFIER)** | 19/19 new tests pass, verifier 209→634 lines. Closes 2 of the 3 promised verifier properties. |
| → honest limits recorded | `V-OOB` is "sound reporting, bounded completeness": exact for buffer indexing, a 27-shape-witness bug finder for tensor indexing. Not "sound for all static shapes". |
| **`trn2.yaml` + NKI GEMM lowering (TRN2)** | Same PKIR region lowers to CUDA on sm86 and NKI on trn2. 3 constants explicitly labelled `UNVERIFIED`; `cost.peak_flops` left **empty** because no clock could be sourced. |
| **Backend dispatch + NKI G3/G4/G5 (DISPATCH)** | `check --upto G5` admits on trn2: NKI source + real NEFF at G3, `nki.simulate` verdict at G4, estimated timing at G5. |
| → G4 pass independently re-verified | Claimed `max_abs_err 0.0625` at `atol=rtol=2e-2`: reproduced the magnitude regime, 94.7% of elements tolerate ≥ that. Legitimate. |
| **13 mutants + 4 experiment runners (MUTANTS)** | Manifest-driven, predictions written **ahead** of the run, with an `agreement` column recording the 4 disagreements rather than hiding them. |
| **Fused RMSNorm→QKV CUDA template (CUDA-FUSED)** | 9-step fused region, fp32 row statistic, `eps` inside the `rsqrt`, exactly one rounding to f16, fp32 wmma accumulate. All 6 emission modes compile: `nvcc -arch=sm_86 -ptx` exit 0. |
| → emitted CUDA proven unchanged | **I diffed it myself**: the legacy document's source hashes `7e58cd27f888da60` both before and after the refactor. The CUDA path demonstrably survived. |
| → template rigidity fixed | The matcher now accepts a **merged epilogue** (3 top-level steps as well as 4). The merged form is *cheaper*: 4,096 B of shared instead of 17,408 B, and one fewer block-wide barrier. |
| → G1/G3 shared-memory limits reconciled | Dynamic shared memory above 48 KiB, so `L-RESOURCE` now fires at G1's own ceiling (101,376 B). **No DeviceSpec change needed.** |
| → **never executed** | No GPU on this node. Both kernels' numerical correctness is **unproven on hardware**; no performance claim is attached. |
| G3 exit code now matches contract §6 | A post-G2 lowering failure returns **exit 2** (except `L-RESOURCE`). Verified on a real run: `L-TEMPLATE` → exit 2. |
| Agent loop works from an empty skeleton | **G0, G1, G2 admitted with 0 diagnostics each**, portable role-named tiers, `stages: 2`. Its G3 blocker is now fixed, so that schedule should reach G4. |
| Agent prompt + token budget fixed | Prompt never included `devicespec.yaml`; now 691→1,690 tokens (~$0.00003/call). `max_tokens` 4096→32768 — at 4096 this model returns reasoning with no content. |
| `AGENT_RULES.md` | No-SLURM rule + root confinement + ownership + no-faking. Fed to all 10 tracks. |
| `docs/portability-contract.md` | Frozen interface all tracks code against. Additive/aliased so the CUDA path survives. |
| Watchdog | Polls 3 min; alerts on ownership violations, frozen-file edits, test breakage; auto-pushes `PROGRESS.md`. |

## Experiment 2 — gate study (measured, `experiments/bug_injection/`)

13 mutants, run for real on this host. Predictions were written before the run.

| gates | mutants | caught | undecided | **admitted** |
|---|---:|---:|---:|---:|
| **full** | 13 | **12** | 1 | **0** |
| tests-only | 13 | 7 | 6 | 0 |

**5 of 13 are caught only with gates** (plan pattern, dropped barrier, missing store wait, missing
pad, missing mask); 3 more are caught *earlier*. The strongest row: **m04's lowered CUDA is
byte-identical to the control's**, so no execution-based gate can distinguish it *on any host* —
that upgrades "we couldn't test it here" to "a tests-only loop would admit it even with a GPU".

Four predictions disagreed with reality and are reported as findings: m12/m13 are caught *earlier*
than the midterm brief predicted (G2 `V-OOB`, not G4), m07/m08 *later* (G3, not G1 — two missing
static checks, routed to SDPA).

## Experiment 3 — portability (measured, achieved)

`experiments/portability/retarget_summary.csv`, sm86 → trn2, qkv_proj. Earlier I reported this as
achieved before it was; it now is, and the counting is done by hashing files, not asserted.

| arm | retarget cost | deepest admitted gate |
|---|---|---|
| `as-scaffolded` (device-keyed placement, physical tier names) | 2 files, 1 PKIR edit | G3 |
| `default-placement` | 2 files, 1 PKIR edit | G3 |
| **`portable`** (`placement: default` + role-named tiers) | **1 file (`devicespec.yaml`), 0 PKIR edits** | **G3** |

Two findings worth reporting rather than hiding:
1. **The sm86 scaffold is not portable** because it puts the accumulator in `tier: register`.
   trn2's register file is 256 B; the accumulator must live in PSUM (`accumulator` role).
2. `pad: zero` was wrongly gated at G1 (asked whether the copy engine zero-fills natively, should
   ask whether the backend can realize it). Fixed.

The one-PKIR-edit "authoring cost" rows are reported separately from retarget cost, not folded in.

## GPU box handoff (`gpu/`)

Everything the agent on the RTX 3070 needs. It **runs**; it does not edit code.

| File | What it is |
|---|---|
| `gpu/README.md` | Its brief: current stage, the rules, which paths it may push, what each stage does. Status block refreshed on every poll. |
| `gpu/run_gpu.sh` | The runner. 8 stages, `--only` to select. Never stops on the first failure; a stage that cannot run is `skipped` **with the reason**. |
| `gpu/_gates.py` | G0→G5 per task, read from `diagnostics/latest.json` — the first real G4 difftest and G5 timing. |
| `gpu/out/<run>/` | Results: `summary.csv`, `REPORT.md`, `env.json`, one log per stage. Scratch workspaces under `work/` are gitignored. |
| `gpu/REQUESTS.md` | Where it files code-change requests instead of editing. I read it on every poll. |

It may push **`gpu/` and nothing else** — disjoint from every track, so no collisions.
Verified on this box: the runner degrades honestly with no GPU (`cuda_available=no`, GPU stages
`skipped` with reasons) and `_gates.py` reports `deepest_admitted=G3`, G4/G5 `D-UNAVAILABLE`.

## Next up

| Item | Est | One-liner |
|---|---|---|
| Layout regions (QKV split / merge) | 4 h | Clears 2 of the 4 `S-UNSUPPORTED` regions in the attention block. |
| `Diagnostic.hint` on `L-*` codes | 30 min | `LoweringError` has no `hint` field, so lowering repair guidance has to hide in `message`. |
| Portable *fused* region | 3 h | The fused document passes G1 on sm86 only (register-tier intermediates vs trn2's 256 B). |
| Artifact README | 1 h | Reproduction steps for every table. |

## Deferred (proposal permits; cut line)

| Item | One-liner |
|---|---|
| Symbolic equivalence (`V-EQUIV`) | Falls back to static + differential checks, as the proposal allows. |
| Parameter-valued `elementwise` operand | `mean(x²)` divides by `K`; v0.2 cannot name `K`, so the fused region is shape-pinned by an `assume` emitted as a `TORCH_CHECK`. |
| On-device Trainium execution | `nki.runtime` won't bind system `libnrt`. User handling separately. |

## Blocked / risks

| Item | One-liner |
|---|---|
| No NVIDIA GPU on this node | CUDA path is source+PTX only here; all 31 latency rows are `unavailable` **with a reason**, zero interpolated numbers. G4/G5 wait for the sm86 box. |
| GPU and Trainium are exclusive nodes | Cannot measure both in one session; every runner is non-interactive. |
| **Auto-push rebase stranded work once — fixed** | At 08:08 `pull --rebase --autostash` on a dirty tree failed to re-apply its autostash, so one track's edits sat in `stash@{0}` looking lost. **Nothing was actually lost** — restored and verified, 257 tests green. The push now **commits before pulling**, and shouts if a stash is left behind. |
| Duplicate gate study in `experiments/bug_injection/` | Hemank's `mutants.py` (16 mutants, compute-sanitizer, `--repeats`) and our `run_study.py` (manifest, written-ahead predictions, control row) answer the same question. **Complementary, not redundant** — clean merge is to drive his sanitizer/repeat logic from `mutants/manifest.yaml`. Needs a human call. |
| Tree-wide lint drifts while tracks are mid-edit | Transient `E501`s appear in files being actively written. Each track must leave `ruff check src tests` clean before handing back. |
