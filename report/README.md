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

## Length — the paper is roughly 70% over, and this is the open decision

Measured source words, `\maketitle` onward, tables and captions excluded (re-measure after
editing; `check_numbers.py` does **not** check these):

| section | words | tables |
|---|---:|---:|
| abstract | 344 | — |
| §1 Introduction | 511 | — |
| §2 The separation (2.1/2.2/2.3) | 180 / 223 / 166 | — |
| §3 The ordered gate stack | 644 | 1 |
| §4 Implementation | 326 | — |
| §5.1 Methodology, the two hosts, the derived tolerance | 751 | — |
| §5.2 E2 gate study | 1,056 | 2 (one `table*`) |
| §5.3 E3 portability | 764 | 1 |
| §5.4 E1 latency + cost model | 853 | 1 |
| §5.5 E4 ablation + agent | **1,844** | 1 (two panels) |
| §6 Limitations | 674 | — |
| §7 Related work | 344 | — |
| §8 Conclusion | 244 | — |
| **total** | **8,925** | **6** |

At sigconf density (~1,050 words/page) that is ~8.5 pages of text plus ~1.2 pages of tables and
~0.55 page of bibliography: **roughly 10 pages against a 5-page target.** The paper grew from
~6,040 words when every GPU row read `unavailable`; it is longer now because the measurements
arrived and because three previously-quoted numbers turned out to need correcting *in print*
(12-vs-7 → 13-vs-10, the `0.966×` parity, the null E4). Prose trimming will not close a 5-page gap.

**The structural choice, which the authors must make and we have not made for them.** §5.5 is now
the longest section in the paper at 1,844 words, and §5.2 is the second longest. Three routes:

- **(A) Cut E4's agent matrix to Table 6 plus one paragraph.** Saves ~1.2 pages. Loses: the
  cross-check (experiment 2 with an agent in the loop — 45% of tests-only-admitted documents
  rejected at G1), the portability-of-agent-output result, the device contrast, and the
  "bottleneck is getting any well-formed output at all" analysis. Keeps the headline (64/96
  admitted) and the null. **This is the biggest single saving and the costliest.**
- **(B) Move E2's per-mutant table (`table*`, Table 3) to an appendix and keep only the four
  named-mutant paragraphs.** Saves ~0.5 page. Low loss *if* the paragraphs keep naming the gate
  and code per mutant, which they do.
- **(C) Promote to a 10-page format.** If the venue allows it, nothing has to be cut, and the
  negatives (which are the paper's distinguishing feature) survive intact.

Smaller cuts, each costed:

| # | Cut | Saves | What the paper loses |
|---|---|---:|---|
| 1 | §7 Related work: 4 paragraphs → 2 | ~0.16 pg | The per-system contrast with MultiKernelBench / KernelEvolve / Contour — *"they parameterize the agent over targets; we parameterize the IR and the checks."* That sentence **is** the novelty delta. |
| 2 | §3: halve the G1 paragraph | ~0.22 pg | Little. **Do not touch "What G2 is not"** — it is the soundness anchor a reviewer will check. |
| 3 | §5.1: fold the two host paragraphs into Table 1's caption | ~0.25 pg | Moderate. The `nki.runtime` misdiagnosis story is the best worked example in the paper of "a probe that passes every static check and fails at load" — which is *why* G4 gates on a `selfcheck()`. Keep that sentence if nothing else. |
| 4 | Abstract 344 → 220 | ~0.12 pg | Low. Compress the three corrections to one clause; §5 carries them. |
| 5 | §5.4: drop the three-bullet speedup breakdown for one sentence | ~0.20 pg | **High, and we advise against it.** The bullets are the whole reason the paper says "parity" instead of quoting a ratio. Collapsing them is how `0.966×` got into the repo in the first place. |
| 6 | Bibliography 22 → 14 refs | ~0.20 pg | Only coherent **together with cut 1**. |
| 7 | §5.2: drop the `m10` `S-SLICE` quote | ~0.08 pg | The `m10` quote is the only concrete *located* diagnostic in the evaluation. If cut here, **move it into §3**. |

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
| `attention_block`: 4 regions `S-UNSUPPORTED` at G1 | admitted through G2, **5 of 6 regions lower**, `norm` rejected at G3 for a missing `assume` predicate | G1 was answering G3's question, and then `sdpa.py` and the split/merge templates landed. The count went 4 → 3 → 1 *during* this draft. The committed GPU reason string still says the oldest version and the paper quotes it verbatim, flagged. |
| G4 `atol = 2e-2` everywhere | **derived per shape binding** for the fused pattern | `docs/tolerances.md`; floor 0.34662 measured against ≈0.344 predicted. |
| 25 diagnostic codes | **26** | `L-*` is 6, not 5. |

## Known re-stamps pending

1. **`experiments/portability/retarget_summary.csv` diverges from `results/`** — the curated copy
   has 13 rows and the raw one 10 (the runner gained `source-recheck-*` phases), so here the
   *curated* copy is the newer one. Every E3 figure the paper quotes agrees in both. Re-copy or
   re-run; the checker prints the warning either way. Not ours to fix.
2. **The test counts and the line count in §4 are a moving target.** Four tracks are landing code;
   `src/nomad` grew 739 lines during one editing session, which is why §4 states a bound rather
   than a digit. Re-run both suites before submission.
3. **`attention_block`'s G3 rejection count is the fastest-moving number in the paper.** It went
   4 → 3 → 1 during this draft as `lowering/cuda/sdpa.py` and then the split/merge templates
   landed. §5.4 now states "five of six lower, `norm` needs one `assume` predicate" and quotes
   the diagnostic verbatim; `check_numbers.py` pins the Host A reason strings so a re-copy of
   `block_latency.csv` fires a drift instead of going unnoticed. **Re-check this one last, and
   if `norm` has started lowering, §5.4, §5.5's E4 paragraph, §6 and the abstract all change
   together** -- the block becoming admissible is what unblocks E4.
4. **The `trn2` `occupancy_hint: 774` bug is still open** and §6 still reports it against us
   (`docs/blockers.md` B5). It no longer taints §5.3's G5 numbers, which are measured.
5. **The agent's buffer-tier tally is not machine-checked**, because it is derived from the run
   trees under `results/`, which `.gitignore` excludes. If it needs pinning, the ablation runner
   should emit the tally as a column. The command is in `check_numbers.py`'s `UNCHECKABLE` list.

## Check the numbers before you submit

```sh
cd /fsx/mosajid/projects/nomad
.conda/nomad/bin/python report/check_numbers.py --show
```

This reads the experiment CSVs, the curated GPU tables, the on-silicon Trainium run and
`src/nomad/devices/trn2.yaml`, recomputes **102** figures, and compares them to what the paper
says. It also warns when the curated `experiments/*.csv` disagrees with the raw `results/*.csv`.
`--source results` checks the raw copy instead, for the tables that have two copies; the `on-gpu/`
and `trn2_device/` tables have only one and are read from `experiments/` regardless.

Three checks are worth knowing about, because each is the form a *claim* takes rather than a
restatement of a cell:

- `_schedule_rejections()` asserts that **zero** agent failures are attributable to the proposed
  schedule rather than to serialization. A future run that *is* rejected for its schedule fails the
  checker loudly instead of silently invalidating a sentence.
- `_agent_plan_writes()` asserts that **no** run wrote `plan.yaml`. That is the entire reason E4 is
  reported as a structural null; if it ever stops holding, the explanation in §5.5 is wrong.
- `_gpu_parity_is_bimodal()` asserts that the `128x1024x3072` speedup straddles 1.0 *and* that
  every `torch_ms` draw falls outside a gap in the middle. If the baseline stops being bimodal,
  the reason §5.4 reports parity instead of a ratio has evaporated and the check fires.

The Fisher exact *p*-values in Table 6 are **recomputed** by the checker (`_fisher`, exact
enumeration, stdlib `math.comb`) rather than restated, so they cannot drift from the counts beside
them.

**Nineteen** further numbers come from running a tool, or from raw runner output that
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
