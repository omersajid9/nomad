# `report/` — the ASPLOS-style final report

| File | What it is |
|---|---|
| `main.tex` | the paper: acmart `sigconf`, `[nonacm]`, targeting 5 pages (**not yet compiled** — see Build) |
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
therefore been written but **never compiled**. Its length is 6,087 words of source including
markup, 6 tables (one `table*`) and 22 references — **probably ~7 typeset pages**, so it needs
real cutting (see below). That is an estimate from content volume, **not a measured page count**:
do not claim "5 pages" anywhere until it has actually been built. Before submission, on a box with
TeX Live:

```sh
tlmgr install acmart   # or drop acmart.cls + ACM-Reference-Format.bst next to main.tex
latexmk -pdf main.tex
```

## Length, and what each cut costs

Measured source words, `\maketitle` onward (`check_numbers.py` does not check these; re-measure
after editing):

| section | words | tables |
|---|---:|---:|
| abstract | 297 | — |
| §1 Introduction | 453 | — |
| §2 The separation (2.1/2.2/2.3) | 182 / 214 / 167 | — |
| §3 The ordered gate stack | 700 | 1 |
| §4 Implementation | 163 | — |
| §5.1 Methodology + host | 244 | — |
| §5.2 E2 gate study | 861 | 2 (one `table*`) |
| §5.3 E3 portability | 607 | 1 |
| §5.4 E1 latency + cost model | 459 | 1 |
| §5.5 E4 ablation + agent | 826 | 1 |
| §6 Limitations | 392 | — |
| §7 Related work | 328 | — |
| §8 Conclusion | 143 | — |
| **total** | **6,040** | **6** |

At sigconf density (~1,050 words/page) that is ~5.7 pages of text, plus ~1.0 page of tables and
~0.55 page of bibliography: **roughly 7 pages.** Trimming prose alone will not reach 5. The
authors have to choose, so here is what each cut buys and what it loses.

| # | Cut | Saves | What the paper loses |
|---|---|---:|---|
| 1 | §7 Related work: 4 paragraphs → 2 | ~0.16 pg | The per-system contrast with MultiKernelBench / KernelEvolve / Contour — *"they parameterize the agent over targets; we parameterize the IR and the checks."* That sentence **is** the novelty delta. Without it a reader cannot distinguish NOMAD from a multi-backend agent benchmark. |
| 2 | §3: halve the G1 paragraph | ~0.23 pg | Little. G1's content is restated by the Table 3 rows. **Do not touch the "What G2 is not" paragraph** — it is the paper's soundness anchor and the thing a reviewer will check. |
| 3 | §2.1–2.2: drop the "three things are deliberately absent" list and the alias prose | ~0.13 pg | Moderate. The role-tagged tier set and the reserved `default` key **must survive verbatim** — Table 4 is unreadable without them. |
| 4 | Abstract 297 → 200 | ~0.09 pg | Low. Compress the negatives to one clause; §6 carries them in full. |
| 5 | Table 5 (E1) → 3 rows, reasons to a footnote | ~0.15 pg | Low–moderate. Its content is "31/31 unavailable" plus two reason strings. But the table is what makes the absence *visible* rather than buried in prose — shrink it, don't delete it. |
| 6 | Bibliography 22 → 14 refs | ~0.20 pg | Only coherent **together with cut 1**; the dropped refs are exactly the ones cut 1 stops citing. |
| 7 | §5.2: drop the `m10` `S-SLICE` quote and the m07/m08 to-do | ~0.20 pg | The `m10` quote is the only concrete *located* diagnostic in the whole evaluation. If you cut it here, **move it into §3** or "localized diagnostics" becomes an unsupported assertion. |

Cuts 1–7 total ~1.16 pages, leaving ~0.85 over. That last page has to come from a **substantive**
choice between two things, and the authors should make it, not us:

- **(a)** Reduce §5.5 to Table 6 plus two sentences. Loses the three-claims analysis — including
  the categorical *"none of 16 runs was rejected for its schedule"*, which is the paper's only
  evidence that the IR is authorable rather than merely checkable.
- **(b)** Reduce §5.4's fused-template paragraph to one sentence. Loses the paper's only evidence
  for graph-level fusion — i.e. the answer to gap #2 of the three the introduction promises.

(a) weakens a result; (b) leaves one of the three motivating gaps unanswered. Our reading is that
(a) is the lesser loss, because Table 6 survives the cut and carries the headline; but it is a
judgement call about which gap the report is *for*.

**One free 0.55 page:** confirm whether the course's "ASPLOS acmart, 5 pp." counts the
bibliography. ASPLOS itself excludes references from the page limit. If this report does too, cuts
1 and 6 become unnecessary and only ~0.3 page of prose trimming is needed.

## Known re-stamps pending

1. **Table 6 and §5.5 (the agent matrix) are incomplete.** Eight of 24 runs are `runner-error` from
   a transient `ImportError: cannot import name 'GROUP_BASELINES' from 'nomad.reference.block'`
   that landed while the matrix was running. Two of the eight cells have no data. Re-run
   `experiments/ablation/run_ablation.py --agent` once the tree is green and re-stamp.
2. **The test counts in §4** were taken at `3b6dc54`; the same ImportError broke `pytest` collection
   minutes later. Re-run both suites.
3. ~~`experiments/*.csv` is a stale copy of `results/*.csv`.~~ **Fixed 08:32Z** — the trees agree
   and the checker exits clean against either.
4. ~~`nomad explain V-OOB`/`V-DEADLOCK` return pre-implementation text.~~ **Fixed 08:33Z** — §6's
   drift claim has been **deleted** (it was no longer true) and §3 now quotes the corrected
   strings, which state the soundness posture better than our prose did.
5. **The `trn2` `occupancy_hint: 774` bug is still open** and §6 still reports it against us.
   Delete that paragraph only when the cost-model owner confirms the fix — and then check whether
   §5.3's trn2 G5 estimate needs re-stamping too.

## Check the numbers before you submit

```sh
cd /fsx/mosajid/projects/nomad
.conda/nomad/bin/python report/check_numbers.py --source results --show
```

This reads the experiment CSVs and `src/nomad/devices/trn2.yaml`, recomputes **64** figures, and
compares them to what the paper says. It also warns when the curated `experiments/*.csv` disagrees
with the raw `results/*.csv`. As of 08:32Z the two agree and both exit clean; the `--source` flag
exists because they did not, earlier — see the banner at the top of `docs/results-tables.md`.

One check is worth knowing about: `_schedule_rejections()` asserts that **zero** agent failures are
attributable to the proposed schedule rather than to serialization. That is the form §5.5's
strongest claim takes, so a future agent run that *is* rejected for its schedule will fail the
checker loudly instead of silently invalidating a sentence.

**Sixteen** further numbers come from running a tool, or are derivations rather than artifacts (the
Fisher exact *p*, the `nomad explain` strings); `check_numbers.py` prints each with the command
that reproduces it. Re-run them and re-stamp if the tree has moved. The test counts in particular
are a moving target while the other tracks land code.

## The one rule

Every number in `main.tex` traces to an artifact under `experiments/`, `results/`,
`mutants/manifest.yaml`, `src/nomad/devices/`, or to a command recorded in
`docs/results-tables.md`. A cell that could not be measured says `unavailable` and carries the
artifact's own reason string.

**Do not replace an `unavailable` with an interpolation, an estimate, or a plausible-looking
placeholder.** A fabricated number in a paper whose contribution is *sound admission of kernels*
would refute the paper. If a number is missing, it belongs in §10 of `docs/results-tables.md`
("Numbers the paper needs that do not exist yet"), not in a table.
