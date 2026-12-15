# `report/` — the ASPLOS-style final report

| File | What it is |
|---|---|
| `main.tex` | the paper: acmart `sigconf`, `[nonacm]`, targeting 5 pages (**not yet compiled** — see Build, and see Length: it is currently far over) |
| `refs.bib` | bibliography, every entry copied from `docs/refs/index.md` (fetched metadata, not recalled) |
| `check_numbers.py` | re-derives every artifact-backed number in `main.tex` from the CSVs; exits non-zero on drift |
| `../docs/results-tables.md` | **the ledger**: every number in the paper beside the artifact or command that produced it, plus the list of numbers that do not exist yet |

## Build

```sh
cd report
latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

**`acmart.cls` is not installed on this node, and there is no LaTeX toolchain here at all**
(`pdflatex`, `xelatex`, `latexmk`, `tectonic` and `pandoc` are all absent). `main.tex` has
therefore been written but **never compiled**. Do not claim a page count anywhere until it has
actually been built (`docs/blockers.md` B10). Before submission, on a box with TeX Live:

```sh
tlmgr install acmart   # or drop acmart.cls + ACM-Reference-Format.bst next to main.tex
latexmk -pdf main.tex
```

Two bits of markup worth a compile check, since neither has ever been typeset: Table 2 and Table 3
use `\cmidrule(lr)` for a spanning header (needs `booktabs`, which is loaded), and Table 6 is a
single `table` float containing **two** `tabular`s with a `\medskip` and a bold caption line
between them. If the float misbehaves, split it into `tab:agent` and `tab:agentarms` and fix the
two `Table~\ref{tab:agent}a` references in §5.5.

## Length — the cut was made, it did not work, and the remaining lever is structural

Measured per commit with one script, so the series is comparable (`\begin{document}` onward, floats
and the bibliography excluded, macros stripped). Earlier rows of this table were counted by hand and
ran a few hundred words low; the figures below supersede them.

| commit | words | what landed |
|---|---:|---|
| — | 8,925 | start of this draft |
| `a686db4` | 12,800 | the day's new results, then the authorised cut |
| `eebd4d4` | 12,980 | in-loop tally |
| `568c714` | 13,305 | m09/m11 migration, B13 |
| `6fe7142` | 13,597 | block G2 rejection |
| `f622b90` | 13,859 | block G4, `fold_attn_scale`, E4-on-the-block |
| `e24a7e4` | 14,325 | Host B re-stamp, confound's second population, s6, retry result |
| `644e52e` | 15,658 | block G4 passing at both bindings (compressed 806→573w), UB-count classifier, 17-session containment |
| `83ed6b8` | 15,782 | sweep-reproducibility paragraph (+124) |
| — | 15,783 | one clause reworded so no sentence pins a count that grows |
| — | 15,652 | `m11` migration dated to `043008` (+), three §5 paragraphs compressed (−) |
| — | 15,668 | three stale tallies converted to quantifiers |
| — | 15,552 | E4 narration cut (3,492 → 3,336); compile floor re-stamped at 21 sessions |
| — | body 12,594 | **E4 moved to the appendix in full**; body/appendix now counted separately |
| — | body 13,138 | the block's first G5 (admitted, timed on device) written into §5.4 and §6 |
| — | body 13,160 | G5 figures converted to cross-session ranges; Tab.5 caption re-quoted |
| — | body 11,789 | **§6 Limitations moved to the appendix**, every caveat still named in the body |
| working tree | **body 11,904** | G5 aggregate re-derived over a *fixed* region set after `split` landed |

### Limitations moved, not cut — and the distinction is the point

§6's 1,921 words of discussion are now `\subsection{Limitations in full}` (`\label{sec:limitsfull}`).
The body keeps a ~430-word §6 that **names every single limitation** with its key figure: the
`occupancy_hint: 774` bug we shipped against our own rule, the block's scope (two regions slower than
eager at `D=1024`, coverage that never reaches 12 and changes between sessions, no whole-block time),
`V-EQUIV`'s three incompletenesses and `V-OOB`'s 32-witness bound, the `sdpa.pkir.yaml`
counterexample (202 of 616), the arithmetic defect hardware found and no gate did (153,543 vs
153,435), the unrun Compute Sanitizer, and the agent matrix's four separate weaknesses.

**A body that carried the claims while the caveats sat in an appendix would be the inversion this
whole paper argues against.** Moving the *discussion* is fine; moving the *statement* is not. Anyone
compressing further should preserve that split: `sec:limits` stays in the body and keeps every
caveat in one clause each.

### The count that matters is now the *body* count

E4's 237 lines of prose moved to `\appendix` as `\subsection{E4 in full}` (`\label{sec:e4detail}`),
leaving a ~400-word summary in §5.5 that keeps every headline result and its *n*: the structural
null (18/24 vs 23/32, p = 1.000, `plan.yaml` in 0 of 96, 12 of 12 `agent-error` on the block), the
device contrast (24/27 vs 17/29, p = 0.015), both halves of the prompt fix (6/22 → 0/26 at p = 0.006
*and* admission flat at p = 0.557), the cross-check (15 of 33 at G1), and the in-loop result
(5/6 vs 0/6, p = 0.015, repaired 0 of 7). `Table~\ref{tab:agent}` stays in the body.

E1's derivation, the Limitations detail and E2's per-mutant account followed it, as
`\subsection{E1 in full}` (`\label{sec:e1detail}`), `\subsection{Limitations in full}`
(`\label{sec:limitsfull}`) and `\subsection{E2 in full}` (`\label{sec:e2detail}`). E2's move was the
largest single one: 145 lines, **1,904 body words**, leaving the header, `\label{sec:gatestudy}`,
both floats and a ~100-word summary that names what the table cannot — `m12` admitted at G5 with
`exit 0`, `m06` as a race no difftest can catch at any tolerance, `m04` invisible to execution on
any host, `m13`'s dependence on which shapes the task binds, the four unpredicted migrations, and
the two manifest predictions left unedited.

The gate stack, Methodology and E3 followed, as `\subsection{The gate stack in full}`
(`\label{sec:gatesfull}`), `\subsection{Methodology in full}` (`\label{sec:methodfull}`) and
`\subsection{E3 in full}` (`\label{sec:e3detail}`).

| | excl. floats | incl. floats (PDF-comparable) |
|---|---:|---:|
| **body** (counts against the limit) | **6,361** | **7,413** |
| appendix (does not) | 12,864 | 13,296 |

The appendix now carries **twice the body**, which is the intended end state: nothing measured was
deleted to get here.

### The 3,750 target is not reachable, and here is the arithmetic

Against the ~3,750-word calibration the body is **~2.0× over**. Six structural moves have taken it
from 12,946 to 7,413 and the cheap ones are now spent. What is left:

| | words | reducible to | why not lower |
|---|---:|---:|---|
| body floats (5 tables) | **1,052** | 1,052 | `tab:e1` alone is 425 and is a proposal "never cut" item |
| abstract + Introduction | 1,167 | ~650 | — |
| five experiment summaries | 2,176 | ~1,400 | each must state its result, *n* and sharpest number |
| Limitations | 551 | ~350 | a limitation is never cut |
| Related work + Conclusion | 821 | ~500 | — |
| exposition (separation, gate stack, Implementation, Methodology) | 1,646 | ~600 | already summaries pointing at the appendix |
| **floor** | | **~4,550** | |

So **~4,550 is the floor** under the four standing rules, and 3,750 is below it by ~800. Something
has to give, and the honest candidates are: move a float (`tab:e1`, 425 words, but it is a "never
cut" item), or re-examine the budget itself. **The 3,750 is an assumption, not a measurement** — it
comes from one six-page acmart sample with a different float density, and **no page count in this
project has ever been measured**, because there is no LaTeX on this host and `acmart.cls` is not in
the repo. Before cutting 800 more words out of a paper that currently states every result with its
*n*, the budget is the cheaper thing to check. **No page count in this project is measured** — there is no LaTeX on
this host and `acmart.cls` is not in the repo — so ~3,650 is a calibration from one six-page acmart
sample with a different float density, and should be quoted as an estimate wherever it appears.
Next candidates by evidence-to-words: the E2 prose the tables already state.

Checker stayed at exit 0 across the move, which was the risk worth naming: the checks compare
artifact values against expectations held in `CHECKS`, not against text scraped from `main.tex`, so
relocating prose cannot drift them — only the `N figures` self-check reads the file.

The last three rows were measured with a **reimplementation** of the counting rule, not the original
script, so the series is comparable only to within about a hundred words: the reimplementation reads
`e24a7e4` at 14,227 against the 14,325 recorded above. Deltas *within* the last three rows are exact,
since all three came from the same script.

The cut removed ~690 words; the results that landed in the same window added ~5,500. **Every
authorised cut so far has been swamped within a day**, which is the number that matters for planning:
compression is running at roughly an eighth of the rate of accrual.

**A reported count of ~11,800 reconciles exactly and is not a disagreement**: 14,430 by section,
minus the abstract (571), §6 Limitations (1,644) and §8 Conclusion (453), is **11,762**. Those three
all ship, so the planning figure is the larger one.

By section, which is where the structural decision actually lives:

| section | words | share |
|---|---:|---:|
| abstract + preamble | 571 | 4% |
| §1 Introduction | 587 | 4% |
| §2 The separation | 637 | 4% |
| §3 The ordered gate stack | 883 | 6% |
| §4 Implementation | 343 | 2% |
| **§5 Evaluation** | **8,955** | **62%** |
| §6 Limitations | 1,644 | 11% |
| §7 Related work | 357 | 2% |
| §8 Conclusion | 453 | 3% |

**§5 is 62% of the paper and §§1–4 together are 17%.** No amount of tightening in the framing
sections moves the total. (Re-measured after the compression pass below: §5 is 9,889 of 15,652
words, **63%** — the share has not moved, because the compression came out of §5 itself.)

### Option (2) is done; narration compression is the remaining work

Per the scope call — **do not cut an experiment** — Table 3 (the per-mutant `table*`) and Table 6a
(the contrasts) now live in `\appendix` as `tab:e2delta` and `tab:agentcontrasts`. Table 6 was a
single float holding two panels; it was split, panel (b) stays in §5.5 as `tab:agent`, and the three
`Table~\ref{tab:agent}a/b` call sites were repointed. **Body floats: 7 → 5**, including the only
double-column float, which is worth roughly a page of main-body space.

That does *not* move the word count (floats were never in it) — it buys pages, not words. The
remaining lever is compressing how each §5 result is narrated.

**Narration compression is now started and measured, and the rate is the point.** Three of §5's
fattest paragraphs were compressed with every pinned figure, located diagnostic and reason string
preserved (checker stayed at exit 0 throughout):

| paragraph | before | after | cut |
|---|---:|---:|---:|
| "The loop received the feedback and did not act on it" | 451 | ~330 | 27% |
| "We deliberately do not report a geomean over the three" | 349 | ~255 | 27% |
| "Experiment 4 is a null result" | 339 | ~270 | 20% |

A second pass then targeted **E4 specifically**, on the coordinator's measurement that it holds 22.8%
of the paper for the weakest-supported experiment: the retry paragraph (222 → ~145, and it describes
something that *has not run*), the confound's tail, the provenance-gaps paragraph (183 → ~140) and
the cross-check paragraph. **E4: 3,492 → 3,336 words.**

**~25% off the fattest narration, which is the best case, not the average** — these three were
chosen because they carried the most restatement and meta-commentary. §5 went 10,053 → 9,889 words.
Extrapolating honestly: the top 15 paragraphs hold 4,171 words, so a full aggressive pass over them
returns roughly **1,000 words**, taking the paper to about **14,600**. Against a 5-page (~5,250-word)
target that is still **2.8× over**. Narration compression cannot close a 3× overage; at ~25% of the
compressible subset it is a 6–7% lever on the whole paper.

So the measured remainder is: **10,402 words over target, with ~1,000 of it reachable by editing.**
The rest is a scope decision. Note also that every one of the 152 checks mirrors a specific sentence,
so each compression pass is a desynchronisation risk against the checker — the three above were each
verified by re-running `check_numbers.py` immediately after.

The cut was made as authorised: §5.5's device contrast and prompt-arm analysis were merged into one
paragraph, the agent-portability paragraph was halved, **Table 6's prompt-arm panel was dropped**,
and §3's `V-EQUIV`, §5.4's block G4 and §6's ragged-key counterexample were each compressed. What
arrived in the same window: `V-EQUIV` landing (and falsifying three "unimplemented" claims), the
block's G2 rejection and its first G4, the 12-run agent session, three provenance gaps, `m11`
migrating G4 → G2, the retry projection, and the Host B re-stamp.

**At ~1,050 words/page that is ~13.7 pages of text plus ~1.2 of tables and ~0.55 of bibliography:
roughly 15 pages against a 5-page target.** The conclusion to draw is not "cut harder". Prose
compression at this density starts costing located diagnostics and reason strings, which are the
evidence. **The remaining lever is structural, and it is a scope decision rather than an editing
one.** Three options, in increasing order of what they cost the argument:

1. **Change the format.** At 10 pages plus excluded references the paper needs only option (2)
   below. Confirm first whether the course's "ASPLOS acmart, 5 pp." counts the bibliography —
   ASPLOS itself excludes it, which is a free 0.55 page.
2. **Move Table 3 (the per-mutant `table*`) and Table 6a to an appendix**, keeping the named-mutant
   paragraphs and Table 6b. ~0.7 page, low loss, because the paragraphs already name the gate and
   code per mutant.
3. **Drop a whole experiment.** The only candidate is **E4's 96-run matrix**, keeping the 12-run
   G4-in-the-loop session, the 64/96 sentence and the cross-check. ~1.3 pages. It costs the device
   contrast (the matrix's one significant effect), the prompt-fix result and the
   agent-portability result — three real findings, which is why it is last.

**What must not be cut, at any length:** every "what this paper does not claim" line; the three
self-corrections (12-vs-7 → 13-vs-10, the `0.966×` parity, the null E4); the block's G4 rejection;
the ragged-key counterexample; the 0-of-7 repair result; and every artifact reason string quoted
verbatim. If a cut would remove a limitation, move it.

## What changed in this draft, and what it replaced

Everything below is a number the repo previously stated and that the artifacts no longer support.
They are listed because a reader of an earlier draft (or of `docs/`) will find the old values.

| was | is | why |
|---|---|---|
| E2 `full` 12/13 vs `tests-only` 7/13, 5 mutants separating them | **13/13 vs 10/13 with 3 admitted**, 3 mutants separating them | 12-vs-7 was measured on a host that cannot run G4. With G4 live, `m05`, `m11` and `m13` are caught by difftest alone. Both pairs are now in Table 2, labelled by host, and the disagreement is reported as the result. |
| E1 `0.966×` at `128x1024x3072` | **parity**, no ratio quoted | One draw of a two-valued distribution. Now demonstrated at 32 draws over 28 sessions: the 6 draws above 1.0 are *exactly* the 6 in `torch_ms`'s slow cluster, and session `031522` split 3 high / 2 low across five repeats of one commit, which localises it to per-run dispatch. 26 of 32 draws are below 1.0, so the gap is small but the sign is not balanced. |
| no measured speedup anywhere | **median 1.109 at `1000x1000x3000`** over 32 draws from 28 sessions, range 1.096–1.127 | Published at three digits with its *n*, not as `1.10×` or `1.11×`: the median crossed the two-decimal boundary when the sweep grew 11 → 32 draws (1.1035 → 1.1090) and will cross back. The claim we lead with is the quantifier — every draw from every session above 1.09 — because an invariant surviving 28 states of the tree is evidence about the quantity, while a tight band inside one cluster of commits is partly evidence about the cluster. |
| Trainium correctness simulated, timing a cost-model estimate | both **measured on an attached NeuronCore** | `docs/blockers.md` B1. `speedup` stays `null`: no device-side baseline. |
| 24-run agent matrix, 8 runs lost, 2 empty cells | **96 runs, nothing dropped** | — |
| E4 open | E4 **null on both tasks, for two different reasons** | On `qkv_proj` (96 runs) graph mode's action space is empty — one op, 0 wrote `plan.yaml`. On `attention_block` (12 runs, `ablation_block.csv`) all 12 end `agent-error` with **nothing written at all**, so there is no variance to compare. Neither is evidence about fusion granularity. |
| one `deepest_gate_admitted: none` row contradicting its own `admitted` flag | **0 inconsistencies in 96 rows** | `ladder_status`/`ladder_error` make "the ladder could not run" statable. |
| `attention_block`: 4 regions `S-UNSUPPORTED` at G1 | **as scaffolded, G2 `V-EQUIV`, exit 1, zero regions lowered**; with the two-line pin, G3 admitted and **six** region artifacts (twelve `*.cu` matches — half are the `.ptx.cu` half `nvcc -ptx` is handed), and **G4 then rejects the block** | G1 was answering G3's question; then `sdpa.py`, split/merge and `rmsnorm` landed. The count went 4 → 3 → 1 → **0** *during* this draft. The committed GPU reason string still says the oldest version and the paper quotes it verbatim, flagged. |
| "no block kernel has executed" | **the block's G4 executed; five of six regions report 0 mismatched at D=1024** and `attn` fails on a missing score scale (repair verified through G3, *not yet executed*) | `gpu/out/20261215-050410-DESKTOP-B4P9GC3/blk1024/`. The two layout regions are **bit-exact** (`max_abs_err` 0.0). Every second-binding failure is a **named host refusal**, not a wrong answer — all four trace to B13. |
| the agent loop had never seen a hardware mismatch (0 in 536 in-loop checks) | **7 agent-visible `D-MISMATCH`, and it repaired 0 of them**; 8 of 10 real-binding trajectories ended worse | `gpu/out/20261215-041620-.../agentws/*/log.jsonl`. 12 mismatch checks, 5 are the post-run probe. Read the logs, not the summary CSV: a per-code reading of the CSV suggests a repair that per-binding never happened. |
| (new) gates vs tests-only with a real G4 in the loop | **5/6 vs 0/6, Fisher p = 0.015 at n = 12** (5/5 vs 0/5, p = 0.008 excluding the one no-document run per arm) | Session `041620` supersedes and *contains* `034029`. Clears 0.05; the **mechanism** stays confounded with reasoning-token spend (15,499 vs 7,729 per call) at any affordable n. |
| "0 `D-MISMATCH` in 536 in-loop checks" readable only from gitignored logs | **pinned by committed columns**: `in_loop_checks`, `in_loop_codes`, `log_checks_total` sum to 152 / 536 and reproduce the earlier grep exactly | Retired from `UNCHECKABLE`; it was the highest-value artifact ask and it is done. The number came out identical and was not restated. |
| (new) the cleanest result in the paper, and it needs no statistics | **a numeric mismatch corrects the agent loop 17 times where G4 can run in the loop and 0 times where it cannot** | In-loop code tallies on both hosts. Independent of every contested number — not an n=6 claim, not a cost bracket. The GPU-less 0 is because `--target-gate G3` never reaches G4, not because the agent ignored anything; the paper says so. |
| (new) a defect no static gate can see | `examples/sdpa.pkir.yaml`'s `pad: zero` on the **key** axis: 202 of 616 valid-row elements wrong at `S=77`, denominator inflated 1.23× | In extent, correctly synchronized, legal footprint — so `V-OOB`, `V-RACE` and G1 are all satisfied. Only a G4 at a ragged shape catches it. §6's counterexample to static admission. |
| cost quoted at list rate | list **$0.086272**, provider **$0.126954**, **account delta $0.137735 (1.60×)** for the 12-run session | The list column is a floor. §5.5 says so and the checker pins all three. |
| G4 `atol = 2e-2` everywhere | **derived per shape binding** for the fused pattern | `docs/tolerances.md`; floor 0.34662 measured against ≈0.344 predicted. |
| 25 diagnostic codes | **27** | `L-*` is 7 and `V-EQUIV` is now implemented, not reserved. |
| `V-EQUIV` is unimplemented; G2 checks slot discipline only | **implemented**: 1,648 lines in `src/nomad/verifier/equiv.py`, wired into G2 in `check.py`, 42 passing tests | Falsified that claim in the abstract, §3 and §6. Sound reports, complete for nothing: one shape, no dtype/rounding, skips terms with two opaque factors. |
| `m11` caught at G4, `m09` at G3 | **both caught at G2 by `V-EQUIV`**; delta tally now **9 earlier / 3 only-with-gates / 1 same** | Four rows have migrated earlier (`m07`/`m08` G3 → G1, `m09` G3 → G2, `m11` G4 → G2) plus the scaffolded block G3 → G2. **13-vs-10 is unchanged** — both arms still catch `m11`; what changed is *why* they agree. Any framing that cited `m11` as proof difftest catches what the static stack misses is now wrong about `m11`; three mutants still make that case. `m11` went from needing three executed GPU bindings to 0.03 s on a GPU-less host. |
| `torch.compile` a flat 0.44× of eager | per shape **0.448 / 1.000 / 0.453**, geomean **0.54–0.64×** across the 24 sessions that ran the stage | Ours and wrong: 0.44× is the figure at one shape, and at `M1000-K1000-N3000` compile and eager are *the same call*, so averaging it in overstated our own favourable comparison. **And the first repair repeated the error it repaired**: it offered a single `0.59×` geomean, which is one session's value out of a 0.54–0.64 spread (1.19×, same host, same three shapes). `main.tex` was already right — it states `0.54--0.64x`, inverted to **1.6–1.9× slower**, because "a 0.59× speedup reads as a win". |
| `admitted ≠ good` was prose only | committed: `experiments/latency/on-gpu/agent_g5.csv`, 15 rows, all `g4_ok`/`mismatched=0`/`oracle_execution=device`, G5 spanning 0.591–1.088 | Now machine-checked, with an explicit `author` column. |
| "the retry policy is a **projection that has not run**" (a stated *limitation*) | **it ran: 22 retries over 6 runs, every one `empty-content`** — still only on `attention_block` | The worst defect found this round, because a false limitation reads as candour. It also contradicted the probe paragraph eighty lines earlier, whose results only exist *because* retries ran. Pinned by `_gen2b`. |
| E4's `attention_block` null quoted as **0 of 12** only | **0 of 12 *and* 0 of 6** | Generation 1 (`ablation_block.csv`) is 12 runs that mostly crashed on their first call; quoting only it overstates the failure **in our own favour**. `ablation_gen2b.csv` is the clean population — one pinned start state, retry policy on, three runs through all 8 steps with 8 real submissions, the `full`-gate ones reaching G2 — and it *still* wrote `plan.yaml` zero times. A weaker-looking 0 the agent had a real chance to avoid is worth more. |
| the `attention_block` null had **no reachability precondition** (0 matches for `reachab`) | the fusion is reachable **by execution**: `norm_gemm` lowers, compiles for `sm_86`, passes a device difftest, and the only gap is **two one-line PKIR edits inside the agent's own action space** | Without this the null is a claim about the action space or our harness, not about the agent. Sourced from §E1-in-full, *not* from the "harness pin defect" framing it was routed with — the artifact says the edits are scaffold placeholders the agent is permitted to make, which is a stronger precondition. |
| tolerance floor quoted as "**0.3466 at K = 1024**" | **≈0.35 for these bindings**, with 0.34662 attributed to its run | Self-contradicting: the same paragraph argues the error scales with `sum_k |h||w|`, *a property of the operands*. Verified here — at fixed `K`, scaling `w` or `g` by `s` scales the floor by exactly `s`, while scaling the activation leaves it **exactly** unmoved. The `x`-invariance is the falsifiable arm; the five-draw spread alone reads as noise and is not quoted. |
| "two of our own **three** pre-registrations were wrong" vs "**three** refuted pre-registrations are in the appendix" | **10 of 13 matched; `m12`/`m13` caught *earlier* than registered; `m11` undecidable; one (`m12`) simply wrong** | Neither sentence was a slice of anything: there are **thirteen** registered predictions, and the appendix contained no such list (an unkept forward promise, now removed). "Caught earlier" and "wrong" are *opposite* outcomes — the first is the gate stack beating its own registration — so collapsing them hid that most misses went the honest way. Pinned by `_mutant_prediction_agreement`. |
| appendix quoted `attn` as "**0.5574 and 0.6316**" | **0.5574–0.8012**, sign quotable, magnitude not | Those were the two *lowest* of four observations, understating the best by 27% **in our favour**. The appendix paragraph had drifted one generation behind the body, which stated it correctly. The new check pins **min and max**, so quoting any proper subset of the sessions as the range now drifts. |
| "a CPU model predicted ≈0.344; the GPU measured **0.34662**" offered as corroboration | **dropped**; `0.125 is 0.36 of the bound` carries the argument alone | The agreement is noise. Verified here: 12 draws at `128x1024x3072` span 0.3328–0.3640, stdev **2.40%**; the two figures are **0.76%** apart — a third of one stdev — and both sit inside the range. The runs used *different operands*, so it cannot distinguish "the CPU model is right" from "both drew from the same distribution". It also contradicted the sentence added in the same round telling readers they *should* get a different number. The three surviving arms are all draw-independent. Recorded in `UNCHECKABLE` with "do not restore it as corroboration". |

### Is any of the appendix load-bearing for a body-only reader?

Audited by probing the body for the support of each claim the body makes. **Answer: no, now — but
one cluster was, and it is closed.**

| appendix subsection | narration | load-bearing? |
|---|---:|---|
| `sec:e3detail` | 637 | no — body carries 0 mismatched at all three bindings and the three G5 times |
| `sec:methodfull` | 634 | **was** — see below |
| `sec:gatesfull` | 827 | no — body carries the three bounds that bear on reading results |
| `sec:e2detail` | 2,078 | no — body carries 13-vs-10, advantage 3, and one line per mechanism |
| `sec:e4detail` | 3,334 | no — body carries every headline with its *n* |
| `sec:limitsfull` | 1,958 | no — all six paragraph headers have body counterparts, verified |
| `sec:e1detail` | 3,248 | no — body carries parity, the 1.109 median, the reproducing band, and "no whole-block time" |

**The one gap, and why it mattered most.** The body *made* the claim that G4's `atol` is "derived per
shape binding from the case's own operands" and carried **none** of the evidence that it was derived
rather than fitted: the formula, the 0.34662 measurement, the `0.36 of the bound` ratio, the
inputs-only signature and the scaling arms were **all** appendix-only. So the body raised, and could
not answer, the single most reviewer-salient integrity question in the paper — *did these people move
their own tolerance to make a failing kernel pass?* Closed with 35 words in §4 carrying the cheapest
decisive arm: the kernel that failed the old constant sits at **0.36 of the new bound**, where a
tolerance chosen to go green would sit just above 1.0. Draw-independent, needs no formula.

The lesson generalises past this instance: **moving a derivation to the appendix is safe; moving the
answer to a question the body raises is not.** When a body summary keeps a claim and sheds its
support, check whether the claim is one a sceptical reader will stop on.

### Three defects in one round that no artifact check can see

The checker guards **artifact ↔ prose**. Nothing guards **prose ↔ prose**, and all three of this
round's subtlest defects lived there:

1. a **stale duplicate** — the appendix `attn` paragraph one generation behind the body's;
2. an **unkept promise** — "three refuted pre-registrations are in Appendix E4-in-full", where the
   appendix had no such list, plus a second promising the appendix carried the four superseded
   reason-string generations that sit in the body's own Table 5 caption;
3. a **noise-limited corroboration** that read as precision and contradicted a correct sentence
   eighty lines away.

A number cannot drift without a check firing; a *promise* can. Both unkept promises were found by
grepping every `\ref` that introduces content with a phrase like "are in" and then opening the
target. That audit is cheap and worth repeating before submission — it is not automated.

### A fourth, worse one: green and wrong

`check_numbers.py` compares the artifact against a **transcription** of the paper — the `expected`
column — and deliberately does not parse `main.tex` (`:41`: "a regex over LaTeX would be a second
thing to trust"). That is the right design and it is not changing. The consequence is a procedure
the person holding the file has to carry:

> **Edit the prose first and the pin last.**

Update the pin first and the window between the two edits is **green and wrong** — the guard
compares the artifact to a claim about a paper that does not yet say it, agrees with itself, and
exits 0. Every downstream reader takes that 0 as "the paper agrees with the artifact"; on
2026-12-15 the coordinator was one step from committing on exactly that basis, with six superseded
figures still in `main.tex`. Update the prose first and the window is **red and wrong**, which is
the safe failure: someone looks.

One check now covers the gap that order leaves open — `_RETIRED_LITERALS`, the only check that
reads the prose. It is a substring **count**, never an extraction, so it is not a second thing to
trust. A count rather than an absence test because this paper deliberately carries its own retired
figures (Table 5's caption keeps four superseded reason strings; §5.4 names the 11-draw band it
replaced), and an absence test would forbid exactly that honesty — the same trap as a rule banning
any point quote of `attn`, which would have banned the honest full range. A count fires both ways:
upward when a retired figure is quoted as current again, downward when the sentence recording the
supersession is deleted. Whitespace is normalised first, because a grep for a body sentence has
already produced one false negative on this file by splitting across a line break.

## Known re-stamps pending
1. **Two tables diverge between `experiments/` and `results/`.**
   `portability/retarget_summary.csv` — curated copy has 13 rows, raw has 10 (the runner gained
   `source-recheck-*` phases), so here the *curated* copy is the newer one; every E3 figure the
   paper quotes agrees in both. `latency/block_latency.csv` — newly divergent as of this draft.
   Re-copy or re-run; the checker prints the warning either way. Neither is ours to fix.
   **`latency/block_latency.csv` was re-copied THREE times during one editing session**, each time
   with a materially different reason string and twice with a different `ok`/`unavailable` split
   (31/0, then 24/7 with CPU baselines, then 31/0 again). `_latency_reasons()` fired on every one,
   which is the check working. **Re-stamp Table 5's caption and §5.4 LAST**, and read the current
   state with
   `python -c "import csv,collections;r=list(csv.DictReader(open('experiments/latency/block_latency.csv')));print(collections.Counter(x['status'] for x in r))"`
   before trusting either.
2. **The test counts and the line count in §4 are a moving target.** Four tracks are landing code;
   `src/nomad` grew 739 lines during one editing session, which is why §4 states a bound rather
   than a digit. Re-run both suites before submission.
3. **`attention_block`'s lowering status was the fastest-moving number in the paper and has now
   bottomed out at zero.** 4 → 3 → 1 → 0 uncovered regions during this draft. §5.4 states "all six
   regions lower" and §6 states that G4 then rejects the block. `check_numbers.py` pins the Host A
   reason strings so a re-copy of `block_latency.csv` fires a drift instead of going unnoticed.
   **The next thing to move is the block's G4**: when `GROUP_REFERENCES` gains `rmsnorm`/`layout`
   entries and the `sdpa` template stops hardcoding `head_dim == 64`, §5.4, §6, the abstract and
   §5.5's E4 paragraph all change together -- a *passing* block G4 is what unblocks E4.
4. **The `trn2` `occupancy_hint: 774` bug is still open** and §6 still reports it against us
   (`docs/blockers.md` B5). It no longer taints §5.3's G5 numbers, which are measured.
5. **The agent's buffer-tier tally is not machine-checked**, because it is derived from the run
   trees under `results/`, which `.gitignore` excludes. If it needs pinning, the ablation runner
   should emit the tally as a column. The command is in `check_numbers.py`'s `UNCHECKABLE` list.


6. **The 6-run G4-in-the-loop session is n = 6 at p = 0.100 and an expansion (T9) is in flight.**
   If it lands: Table 6c, §5.5's "not significant at 0.05" sentence, §8 and the abstract all change
   together. **Do not pool new seeds with these six if `max_tokens` was raised** -- that is a
   changed knob, and the confound §5.5 reports is exactly about that budget. Fisher at 5 seeds per
   arm is 0.0079, at 8 it is 0.000155; both are in `UNCHECKABLE` with the command.
7. **Two GPU sessions the paper cites are not curated into `experiments/`** (the 6-run agent
   session and the whole-block G4). `check_numbers.py` reads them from `gpu/out/<session-id>/`,
   pinned by id, including the raw `log.jsonl`. Curating them is strictly an improvement: move the
   accessors to `_on_gpu` and no expectation changes.

## Check the numbers before you submit

```sh
cd /fsx/mosajid/projects/nomad
.conda/nomad/bin/python report/check_numbers.py --show
```

This reads the experiment CSVs, the curated GPU tables, the on-silicon Trainium run and
`src/nomad/devices/trn2.yaml`, recomputes **152** figures, and compares them to what the paper
says. It also warns when the curated `experiments/*.csv` disagrees with the raw `results/*.csv`.
`--source results` checks the raw copy instead, for the tables that have two copies; the `on-gpu/`
and `trn2_device/` tables have only one and are read from `experiments/` regardless.

**One class of drift the checker could not see, and now can.** A sentence that counts a *running*
series goes stale while every check keeps passing, because the checks assert floors and the prose
asserts a tally. Three such sentences were found and converted to quantifiers: the `torch.compile`
session count (said "seventeen", artifact had 19), the block-G4 reproduction ("two independent
sessions", artifact had four), and the sweep count. The rule is now: **a claim about the present
carries a quantifier, not a count** — a frozen population may be counted, and a historical series
keeps its counts because the movement is the point. The paper's own "N figures, all matching"
sentence was the same bug one level up; it drifted 140 → 141 → 142 unnoticed, so `main()` now
re-derives it from `len(CHECKS)` and fails on mismatch.

**The block's first G5 is in, and the admission reproduces while the speedup does not.** Both
committed sessions come back `admitted` at `timing` with a real device oracle and cuda-event timing,
so E1's NOMAD column is no longer blocked on "no admitted workspace". It is still `unavailable`, for
a *fourth* reason the artifact states itself: these are per-region speedups against each region's own
`torch` equivalent, there is no whole-block aggregate anywhere in the report, and summing regions
never timed end to end — with `split` missing from the sum — would manufacture the number.

What the paper quotes is the figure that reproduced, and what reproduced is a *sign*: **`qkv` at
`D=1024` stays below 1.0 in all seven committed sessions while ranging over 0.8132–0.8542, and
`attn` stays below 1.0 in all of them while ranging over 0.5574–0.8012. For both, the sign
reproduces and the magnitude does not. Two of the timed regions are reproducibly slower than eager at
the production binding.** The paper previously quoted `qkv` as "0.8432–0.8465, a 0.4% spread, the
tightest figure in the paper"; sessions 144009 and 145006 broke that band in opposite directions
within a day and it is withdrawn — see §A.1, which explains why the quote was unsound when written
rather than merely overtaken. No aggregate is quoted as a single figure: coverage **changes between
sessions** (8, 8, 8, 10, 12, 12, 12, with `norm` carrying no baseline in the first four), so two
reported geomeans are comparable only at equal coverage, and the bias in the exclusion set is named. Held to the regions
timed in *every* session the `D=1024` geomean spans **0.87–1.03**, straddling parity, and is not
quoted as a property of the block.

This paragraph was itself **five figures stale** until GPU-LIAISON caught it — an un-updated mirror
of the appendix paragraph fixed earlier in the same round. Its `attn` range quoted *three of four*
observations and understated the best by 24% **in our favour**: the identical error, in the identical
direction, that `_block_g5`'s min/max guard exists to prevent. The guard pins the CSV against
`main.tex` and **cannot see this file**. That is the cost of a third copy, and the reason this
paragraph should state conclusions and point at the paper rather than restate its numbers.

Three generations of this material needed re-stamping in one afternoon because both the paper and
the artifact enumerated sessions. Both now quantify. Two constructions came out of it worth reusing:
`_block_g5` asserts the **non-reproduction as the expectation** (`D=1024 over the FIXED set spans
0.87--1.03, straddling 1.0`), so a future session that made those agree *fails* the check rather than
quietly becoming the headline; and `tmp/report/restamp_reason.py` re-stamps the Host A reason string
from the artifact with an `ast.literal_eval` round-trip proving the rebuilt literal equals the field
exactly — needed because the string contains both quote characters, so naive quoting corrupts the
file (it did once).

**The containment check has now fired three times, and the third is the instructive one.** Sessions
13 and 17 each landed outside the GEMM range published before them (6% → 11% → 22%). Session **21**
(`072005`) then landed outside the *small shape's* floor at **0.3469** against a published 0.3547,
taking the geomean to 0.5354 against 0.543 — **after the previous four sessions had all landed
inside** (0.5145, 0.4119, 0.3830, 0.4368). Both were re-derived, never loosened: the paper now reads
0.347–0.514 and **48%**. The lesson for anyone tempted to call these converged is that four
consecutive in-range sweeps preceded the break, so "it has held for the last N" is not evidence about
N+1 — which is why the paper says *lower bounds*, and why the sentence now names the near-miss
explicitly rather than just the bound.

Seven checks are worth knowing about, because each is the form a *claim* takes rather than a
restatement of a cell:

- `_schedule_rejections()` asserts that **zero** agent failures are attributable to the proposed
  schedule rather than to serialization. A future run that *is* rejected for its schedule fails the
  checker loudly instead of silently invalidating a sentence.
- `_agent_plan_writes()` asserts that **no** run wrote `plan.yaml`. That is the entire reason E4 is
  reported as a structural null; if it ever stops holding, the explanation in §5.5 is wrong.
- `_gpu_parity_is_bimodal()` asserts that the `128x1024x3072` speedup straddles 1.0 *and* that
  every `torch_ms` draw falls outside a gap in the middle. If the baseline stops being bimodal,
  the reason §5.4 reports parity instead of a ratio has evaporated and the check fires.
- `_g4loop_visible_mismatches()` splits the session's 12 `D-MISMATCH` checks into **5 post-run ladder
  probes and 7 the agent actually saw**. Reading the summary CSV's code counts instead inflates
  this and suggests a repair that per-binding did not happen; the check exists to keep that reading
  out of the paper. It reads each run's raw `log.jsonl`, not the summary.
- `_g4loop_repairs()` asserts that **8 of 10 real-binding trajectories ended worse than they began** and
  that the only binding ever brought to `ok` is the 64-element toy. If an expansion shows a genuine
  repair, this fires, and §5.5's strongest sentence has to be rewritten — which is the point.
- `_in_loop_tally()` and `_g4loop_in_loop_mismatch_codes()` are the 17-versus-0 result. They
  count **codes**, not records, because that is the unit the matrix's `in_loop_codes` column uses
  and the contrast has to compare like with like; `_g4loop_visible_mismatches()` is the record count
  (7 — the number of times the loop was *told* something) and the paper names which is which.
- `_g4loop_arms_comparable()` asserts the two arms differ in `gates` and in **nothing else** that could
  explain the split (model, prompt arm, `max_steps`, `max_tokens`, `target_gate`, `driver_sha256`,
  `start_sha256`). Pool a run that differs in any of those and the check fails before the claim
  does.

The Fisher exact *p*-values in Table 6 are **recomputed** by the checker (`_fisher`, exact
enumeration, stdlib `math.comb`) rather than restated, so they cannot drift from the counts beside
them.

**Twenty** further numbers come from running a tool, or from raw runner output that
`.gitignore` excludes; `check_numbers.py` prints each with the command that reproduces it. Re-run
them and re-stamp if the tree has moved.

## The one rule

Every number in `main.tex` traces to an artifact under `experiments/`, `results/`,
`mutants/manifest.yaml`, `src/nomad/devices/`, `gpu/out/`, or to a command recorded in
`check_numbers.py`'s `UNCHECKABLE` list. A cell that could not be measured says `unavailable` and
carries the artifact's own reason string.

**Do not replace an `unavailable` with an interpolation, an estimate, or a plausible-looking
placeholder, and do not quote a figure measured on one host as if it came from the other.** A
fabricated number in a paper whose contribution is *sound admission of kernels* would refute the
paper. If a number is missing, it belongs in §10 of `docs/results-tables.md` ("Numbers the paper
needs that do not exist yet"), not in a table.
