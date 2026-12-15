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

## Length — the paper is now ~2.5x over, and this is THE open decision

Measured source words, `\maketitle` onward, tables and captions excluded (re-measure after
editing; `check_numbers.py` does **not** check these). Re-measured 2026-12-15 after the
G4-in-the-loop session, the whole-block G4 and the ragged-key counterexample landed:

| section | words | prev. draft | tables |
|---|---:|---:|---:|
| §1 Introduction | 578 | 511 | — |
| §2 The separation (2.1/2.2/2.3) | 202 / 248 / 174 | 180 / 223 / 166 | — |
| §3 The ordered gate stack | 724 | 644 | 1 |
| §4 Implementation | 343 | 326 | — |
| §5.1 Methodology, the two hosts, the derived tolerance | 884 | 751 | — |
| §5.2 E2 gate study | 1,108 | 1,056 | 2 (one `table*`) |
| §5.3 E3 portability | 936 | 764 | 1 |
| §5.4 E1 latency + cost model + the block's first G4 | 1,548 | 853 | 1 |
| §5.5 E4 ablation + agent + the G4-in-the-loop session | **3,156** | 1,844 | 1 (**three** panels) |
| §6 Limitations | 1,179 | 674 | — |
| §7 Related work | 357 | 344 | — |
| §8 Conclusion | 373 | 244 | — |
| **total** | **11,811** | 8,925 | **6** |

Reproduce with the word count in `tmp/report/` or re-derive: strip `table`/`table*` floats and
macros from the body between `\maketitle` and `\begin{acks}`.

At sigconf density (~1,050 words/page) that is ~11.2 pages of text plus ~1.3 pages of tables and
~0.55 page of bibliography: **roughly 13 pages against a 5-page target.** It was ~6,040 when every
GPU row read `unavailable`. It is longer because the measurements arrived, and because this project
keeps finding that its own previously-quoted numbers need correcting *in print* (12-vs-7 →
13-vs-10, the `0.966×` parity, the null E4, "no block kernel has executed" → the block's G4
executed and rejected). **Prose trimming cannot close a 5-page gap. A structural decision is now
unavoidable and it is the authors', not ours.**

**§5.5 is 3,156 words — 27% of the paper — and §5.4 and §6 both nearly doubled.** Routes, costed:

- **(A) Split the agent work in two and cut the 96-run matrix hard.** The 96-run matrix answers
  *"can a small model author PKIR at all"* (yes, 64/96) and *"do the static gates catch things on
  its own output"* (yes, 45% re-gated). The 6-run session answers *"does the gate set change what
  a loop produces on real hardware"* (3/3 vs 0/3, p=0.100). Keeping Table 6a+c, the 64/96 sentence,
  the cross-check paragraph and the whole 6-run block, and cutting the device contrast, the prompt-
  arm analysis and the agent-portability paragraph, saves **~1.5 pages**. This is now the
  recommended route: it is the only one that makes the section proportionate to what it proves.
- **(B) Move E2's per-mutant table (`table*`, Table 3) to an appendix** and keep the four
  named-mutant paragraphs. Saves ~0.5 page. Low loss *if* the paragraphs keep naming the gate and
  code per mutant, which they do.
- **(C) Promote to a 10-page format.** Even this no longer fits without (B); at 13 pages, (C)+(A)
  or (C)+(B) is the minimum.
- **(D) NEW — move §5.4's block-G4 paragraph and §6's ragged-key counterexample into a short
  "What static admission does not cover" subsection.** They make the same argument from two
  directions (a defect G1/G2 cannot see; an admission at G3 that G4 refutes) and currently sit 500
  lines apart, each re-explaining the setup. Saves ~0.3 page and reads better. **Do not cut either
  one** — together they are the paper's most honest page.

Smaller cuts, each costed:

| # | Cut | Saves | What the paper loses |
|---|---|---:|---|
| 1 | §7 Related work: 4 paragraphs → 2 | ~0.16 pg | The per-system contrast with MultiKernelBench / KernelEvolve / Contour — *"they parameterize the agent over targets; we parameterize the IR and the checks."* That sentence **is** the novelty delta. |
| 2 | §3: halve the G1 paragraph | ~0.22 pg | Little. **Do not touch "What G2 is not"** — it is the soundness anchor a reviewer will check. |
| 3 | §5.1: fold the two host paragraphs into Table 1's caption | ~0.25 pg | Moderate. The `nki.runtime` misdiagnosis story is the best worked example in the paper of "a probe that passes every static check and fails at load" — which is *why* G4 gates on a `selfcheck()`. Keep that sentence if nothing else. |
| 4 | Abstract 344 → 220 | ~0.12 pg | Low. Compress the corrections to one clause; §5 carries them. |
| 5 | §5.4: drop the three-bullet speedup breakdown for one sentence | ~0.20 pg | **High, and we advise against it.** The bullets are the whole reason the paper says "parity" instead of quoting a ratio. Collapsing them is how `0.966×` got into the repo in the first place. |
| 6 | Bibliography 22 → 14 refs | ~0.20 pg | Only coherent **together with cut 1**. |
| 7 | §5.2: drop the `m10` `S-SLICE` quote | ~0.08 pg | The `m10` quote is the only concrete *located* diagnostic in the evaluation. If cut here, **move it into §3**. |
| 8 | §5.5: cut the cost-three-ways paragraph to one sentence | ~0.12 pg | Low. The 1.82× figure is the point; the three columns can be a footnote. |
| 9 | §6: fold the occupancy-bug paragraph into one sentence | ~0.15 pg | Moderate. It is the paper's "we broke our own rule" admission and reviewers tend to reward it. |

**One free 0.55 page:** confirm whether the course's "ASPLOS acmart, 5 pp." counts the
bibliography. ASPLOS itself excludes references from the page limit.

## What changed in this draft, and what it replaced

Everything below is a number the repo previously stated and that the artifacts no longer support.
They are listed because a reader of an earlier draft (or of `docs/`) will find the old values.

| was | is | why |
|---|---|---|
| E2 `full` 12/13 vs `tests-only` 7/13, 5 mutants separating them | **13/13 vs 10/13 with 3 admitted**, 3 mutants separating them | 12-vs-7 was measured on a host that cannot run G4. With G4 live, `m05`, `m11` and `m13` are caught by difftest alone. Both pairs are now in Table 2, labelled by host, and the disagreement is reported as the result. |
| E1 `0.966×` at `128x1024x3072` | **parity**, no ratio quoted | One draw of a two-valued distribution: `torch_ms` is bimodal, `kernel_ms` is not. 11 draws over 7 sessions. |
| no measured speedup anywhere | **1.10× at `1000x1000x3000`**, median of 11 draws | — |
| Trainium correctness simulated, timing a cost-model estimate | both **measured on an attached NeuronCore** | `docs/blockers.md` B1. `speedup` stays `null`: no device-side baseline. |
| 24-run agent matrix, 8 runs lost, 2 empty cells | **96 runs, nothing dropped** | — |
| E4 open | E4 **null, for a structural reason** | 0 of 96 runs wrote `plan.yaml`; `qkv_proj` has one op, so graph mode's extra action space is empty on this task. |
| one `deepest_gate_admitted: none` row contradicting its own `admitted` flag | **0 inconsistencies in 96 rows** | `ladder_status`/`ladder_error` make "the ladder could not run" statable. |
| `attention_block`: 4 regions `S-UNSUPPORTED` at G1 | **all 6 regions lower** (`admitted at lower`), and **G4 then rejects the block** | G1 was answering G3's question; then `sdpa.py`, split/merge and `rmsnorm` landed. The count went 4 → 3 → 1 → **0** *during* this draft. The committed GPU reason string still says the oldest version and the paper quotes it verbatim, flagged. |
| "no block kernel has executed" | **the block's G4 executed and rejected**: `qkv` and `out` pass, `attn` is wrong in 153,435 of 157,696 elements, 3 regions have no reference | `gpu/out/20261215-041509-DESKTOP-B4P9GC3/blk/`. The limit is a measured failure, not an unrun gate. §6 said the wrong thing and now says this. |
| the agent loop had never seen a hardware mismatch (0 in 536 in-loop checks) | **5 agent-visible `D-MISMATCH`, and it repaired 0 of them** | `gpu/out/20261215-034029-.../agentws/*/log.jsonl`. 8 mismatch checks, 3 are the post-run probe. 5 of 6 real-binding trajectories ended *worse*. |
| (new) gates vs tests-only with a real G4 in the loop | **3/3 vs 0/3, Fisher p = 0.100 at n = 6** | Directionally as predicted, **not significant**. Stated with its `n` in every sentence; confounded with reasoning-token spend (15,457 vs 6,264 per call). Not the headline. |
| (new) a defect no static gate can see | `examples/sdpa.pkir.yaml`'s `pad: zero` on the **key** axis: 202 of 616 valid-row elements wrong at `S=77`, denominator inflated 1.23× | In extent, correctly synchronized, legal footprint — so `V-OOB`, `V-RACE` and G1 are all satisfied. Only a G4 at a ragged shape catches it. §6's counterexample to static admission. |
| cost quoted at list rate | list **$0.051558**, provider **$0.078337**, **account delta $0.094070 (1.82×)** for the 6-run session | The list column is a floor. §5.5 says so and the checker pins all three. |
| G4 `atol = 2e-2` everywhere | **derived per shape binding** for the fused pattern | `docs/tolerances.md`; floor 0.34662 measured against ≈0.344 predicted. |
| 25 diagnostic codes | **26** | `L-*` is 6, not 5. |

## Known re-stamps pending
1. **Two tables diverge between `experiments/` and `results/`.**
   `portability/retarget_summary.csv` — curated copy has 13 rows, raw has 10 (the runner gained
   `source-recheck-*` phases), so here the *curated* copy is the newer one; every E3 figure the
   paper quotes agrees in both. `latency/block_latency.csv` — newly divergent as of this draft.
   Re-copy or re-run; the checker prints the warning either way. Neither is ours to fix.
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
   accessors to `_on_gpu` and no expectation changes.## Check the numbers before you submit

```sh
cd /fsx/mosajid/projects/nomad
.conda/nomad/bin/python report/check_numbers.py --show
```

This reads the experiment CSVs, the curated GPU tables, the on-silicon Trainium run and
`src/nomad/devices/trn2.yaml`, recomputes **119** figures, and compares them to what the paper
says. It also warns when the curated `experiments/*.csv` disagrees with the raw `results/*.csv`.
`--source results` checks the raw copy instead, for the tables that have two copies; the `on-gpu/`
and `trn2_device/` tables have only one and are read from `experiments/` regardless.

Six checks are worth knowing about, because each is the form a *claim* takes rather than a
restatement of a cell:

- `_schedule_rejections()` asserts that **zero** agent failures are attributable to the proposed
  schedule rather than to serialization. A future run that *is* rejected for its schedule fails the
  checker loudly instead of silently invalidating a sentence.
- `_agent_plan_writes()` asserts that **no** run wrote `plan.yaml`. That is the entire reason E4 is
  reported as a structural null; if it ever stops holding, the explanation in §5.5 is wrong.
- `_gpu_parity_is_bimodal()` asserts that the `128x1024x3072` speedup straddles 1.0 *and* that
  every `torch_ms` draw falls outside a gap in the middle. If the baseline stops being bimodal,
  the reason §5.4 reports parity instead of a ratio has evaporated and the check fires.
- `_t8_visible_mismatches()` splits the session's 8 `D-MISMATCH` checks into **3 post-run ladder
  probes and 5 the agent actually saw**. Reading the summary CSV's code counts instead inflates
  this and suggests a repair that per-binding did not happen; the check exists to keep that reading
  out of the paper. It reads each run's raw `log.jsonl`, not the summary.
- `_t8_repairs()` asserts that **5 of 6 real-binding trajectories ended worse than they began** and
  that the only binding ever brought to `ok` is the 64-element toy. If an expansion shows a genuine
  repair, this fires, and §5.5's strongest sentence has to be rewritten — which is the point.
- `_t8_arms_comparable()` asserts the two arms differ in `gates` and in **nothing else** that could
  explain the split (model, prompt arm, `max_steps`, `max_tokens`, `target_gate`, `driver_sha256`,
  `start_sha256`). Pool a run that differs in any of those and the check fails before the claim
  does.

The Fisher exact *p*-values in Table 6 are **recomputed** by the checker (`_fisher`, exact
enumeration, stdlib `math.comb`) rather than restated, so they cannot drift from the counts beside
them.

**Twenty-two** further numbers come from running a tool, or from raw runner output that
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
