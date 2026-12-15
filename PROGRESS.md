# NOMAD — Progress

**Updated:** 2026-12-15 07:30 · **Deadline:** 3 days
**Tests:** 146 passed, 2 skipped (started at 73 passed — tracks have added ~73 tests, nothing broken)

Progress % is my estimate from real diff size + files landed. It is **not verified** until the
track reports and `pytest` passes. Treat anything below 100% as "in flight, unproven".

The block below is refreshed automatically by the watchdog on every poll.

<!-- AUTO:BEGIN -->
**Last watchdog poll:** 2026-12-15 07:44:05

| Track | Files touched | Lines changed |
|---|---:|---:|
| NEUTRAL | 6 | 1949 |
| TRN2 | 5 | 1391 |
| DISPATCH | 6 | 946 |
| VERIFIER | 2 | 856 |
| MUTANTS | 8 | 2792 |
| CUDA-FUSED | 0 | 0 |

**CPU suite:** `174 passed, 37 deselected in 19.76s`
<!-- AUTO:END -->

---

## Running now (Wave 1 — 5 parallel tracks)

| # | Item | Track | Progress | ETA | One-liner |
|---|---|---|---|---|---|
| 3 | Backend dispatch + NKI G3/G4/G5 wiring | DISPATCH | 85% | ~15 min | Plus the one-line `lowering_view` fix that unlocks "PKIR edits = 0". |
| 5 | `trn2.yaml` DeviceSpec | TRN2 | 70% | ~20 min | Loads and resolves; every constant must be sourced, not guessed. |
| 6 | NKI GEMM lowering | TRN2 | 60% | ~25 min | `lower()` has landed; same PKIR region on both backends. |
| 7 | 10–12 mutants + manifest | MUTANTS | 60% | ~25 min | Study already re-run 3× against live gates. |
| 8 | 4 experiment runners (bug-injection, latency, portability, ablation) | MUTANTS | 40% | ~40 min | bug-injection runs; 3 runners to go. |
| 9 | Copy `src`/`dst` extent conformance as `S-SLICE` | NEUTRAL | 0% | ~20 min | Routed mid-flight; NEUTRAL resumed with it. Moves `m10` from G3 string-match to G1. |
| 10 | Fused RMSNorm→QKV CUDA template | CUDA-FUSED | 5% | ~60 min | Wave 2, just launched. Where the graph-level win comes from. |

## Done

| Item | One-liner |
|---|---|
| **Device-neutral schema (NEUTRAL)** | **Verified: 166 passed, 0 failed. The 73 original tests pass UNMODIFIED; +39 new.** `trn2.yaml` is now writable at all — the portability claim is no longer false at the type level. |
| → portable doc passes G1 on both devices | Role-named tiers + `default` placement: 0 diagnostics on sm86; on trn2 only a genuine `pad: zero` capability gap. That is the capability gate working, not a leak. |
| → 3 frozen back-compat files byte-identical | `tiled_gemm.py`, `templates.py`, `qkv_proj.pkir.yaml` untouched — proof the CUDA path survived the refactor. |
| → sm86 cost numbers unchanged | `shared_bytes 37888`, `register_bytes 16384`, `occupancy_hint 2`. Guessed `or 48` occupancy default removed; absent inputs now yield `null`. |
| **`V-OOB` + `V-DEADLOCK` (VERIFIER)** | **Verified by me: 19/19 new tests pass, verifier 209→634 lines.** Closes 2 of the 3 promised verifier properties. |
| → gate recall improved, measured | `m12-missing-pad` and `m13-missing-mask` moved from G4 `D-MISMATCH` to G2 `V-OOB`. On this GPU-less host they were previously indistinguishable from a clean kernel. |
| → honest limits recorded | `V-OOB` is "sound reporting, bounded completeness": exact for buffer indexing, a 27-shape-witness bug finder for tensor indexing. Not "sound for all static shapes". |
| Conda envs (`nomad`, `nomad-nki`) | Both inside repo. CPU: 73 tests pass. NKI: `nki.simulate` max err 0.0. |
| `AGENT_RULES.md` | No-SLURM rule + root confinement + ownership + no-faking. Fed to all 5 tracks. |
| `docs/portability-contract.md` | Frozen interface all tracks code against. Additive/aliased so CUDA path survives. |
| `docs/final-push-plan.md` | What is parallel vs sequential, and why. |
| `docs/neuron-runbook.md` | trn2 counterpart to the GPU runbook. |
| Contract drift fix | `init --start` was `scratch`, contract says `unfused`. Fixed; 73 tests green. |
| Watchdog | Polls 3 min; alerts on ownership violations, frozen-file edits, test breakage. |
| NEFF-compile gotcha found | `neuronx-cc` must be on PATH or NKI invokes it as literal `None`. Relayed to 2 tracks. |

## Not started (Wave 2 — needs NEUTRAL's schema first)

| Item | Est | One-liner |
|---|---|---|
| NKI RMSNorm + softmax lowering | 6 h | Proposal's own named fallback if full NKI slips. |
| Fused RMSNorm→QKV CUDA template | 6 h | First genuinely fused region; where the graph-level win comes from. |
| Layout regions (QKV split / merge) | 4 h | Clears 2 of the 4 `S-UNSUPPORTED` regions. |

## Not started (Wave 3 — integration + measurement)

| Item | Est | One-liner |
|---|---|---|
| Trainium measurement session | 2 h | Simulator + NEFF on this node. Must be fully scripted. |
| GPU measurement session (sm86) | 3 h | Separate node — G4 difftest + G5 timing + baselines. One shot. |
| Portability experiment E3 | 2 h | Target number: files changed = 1, PKIR edits = 0. |
| Agent pilot runs | 3 h | Needs a real OpenRouter inference key; current one 401s. |
| ASPLOS 5-page report | 8 h | The deliverable. |

## Deferred (proposal permits; cut line)

| Item | One-liner |
|---|---|
| Symbolic equivalence (`V-EQUIV`) | Falls back to static + differential checks, as proposal allows. |
| Online softmax running state / full SDPA | Hardest region; needs register-resident carry + rescale. |
| Causal masks, multi-region buffer sharing | Deliberately out of v0.2. |
| On-device Trainium execution | `nki.runtime` won't bind system `libnrt`. User handling separately. |

## Blocked / risks

| Item | One-liner |
|---|---|
| No NVIDIA GPU on this node | CUDA path is source+PTX only here; G4/G5 wait for the sm86 box. |
| GPU and Trainium are exclusive nodes | Cannot measure both in one session; every runner must be non-interactive. |
| **No OpenRouter key at all — ACTION NEEDED FROM USER** | No `.env` and no `OPENROUTER_API_KEY` in the environment. Experiments E4 (ablation) and E5 (agent pilot) **cannot run** until a working inference key is dropped in `.env`. Only you can unblock this. |
