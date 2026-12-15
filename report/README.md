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
therefore been written but **never compiled**. Its length is 5,834 words of source including
markup, 6 tables (one `table*`) and 22 references — probably 6–7 typeset pages, so **expect to
trim**. This is an estimate from content volume, not a measured page count; do not claim
"5 pages" until it has been built. Before submission, on a box with TeX Live:

```sh
tlmgr install acmart   # or drop acmart.cls + ACM-Reference-Format.bst next to main.tex
latexmk -pdf main.tex
```

What was written to be cut first, in order: `\section{Related work}` (four paragraphs, compress to
two), then §2.1--2.2 (the PKIR/DeviceSpec description can lose a third), then the `verbatim` block
in §5.3. Everything in §5.2, §5.5 and all of §6 is load-bearing — §6 in particular, because it is
where the paper reports its own violated invariant.

## Known re-stamps pending

1. **Table 6 and §5.5 (the agent matrix) are incomplete.** Eight of 24 runs are `runner-error` from
   a transient `ImportError: cannot import name 'GROUP_BASELINES' from 'nomad.reference.block'`
   that landed while the matrix was running. Two of the eight cells have no data. Re-run
   `experiments/ablation/run_ablation.py --agent` once the tree is green and re-stamp.
2. **The test counts in §4** were taken at `3b6dc54`; the same ImportError broke `pytest` collection
   minutes later. Re-run both suites.
3. **`experiments/*.csv` is a stale copy of `results/*.csv`.** The paper cites `results/`; the
   checker warns about the divergence. See the banner in `../docs/results-tables.md`.

## Check the numbers before you submit

```sh
cd /fsx/mosajid/projects/nomad
.conda/nomad/bin/python report/check_numbers.py --source results --show
```

This reads the experiment CSVs and `src/nomad/devices/trn2.yaml`, recomputes 60 figures, and
compares them to what the paper says. It also warns when the curated `experiments/*.csv` disagrees
with the raw `results/*.csv`, which is the state the tree was in when the paper was written — see
the banner at the top of `docs/results-tables.md`.

Fourteen further numbers come from running a tool rather than from a committed file;
`check_numbers.py` prints each one with the command that reproduces it. Re-run them and re-stamp
the paper if the tree has moved. The CPU test count in particular is a moving target while the
other tracks are landing code.

## The one rule

Every number in `main.tex` traces to an artifact under `experiments/`, `results/`,
`mutants/manifest.yaml`, `src/nomad/devices/`, or to a command recorded in
`docs/results-tables.md`. A cell that could not be measured says `unavailable` and carries the
artifact's own reason string.

**Do not replace an `unavailable` with an interpolation, an estimate, or a plausible-looking
placeholder.** A fabricated number in a paper whose contribution is *sound admission of kernels*
would refute the paper. If a number is missing, it belongs in §10 of `docs/results-tables.md`
("Numbers the paper needs that do not exist yet"), not in a table.
