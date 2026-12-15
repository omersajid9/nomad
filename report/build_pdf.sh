#!/usr/bin/env bash
# Render report/main.tex and measure what the page limit actually cares about.
#
# WHY THIS EXISTS: for most of this project no page count had ever been
# measured. The body's length budget was inferred from acmart's own
# samples/sigconf.pdf -- a six-page paper with nothing like our float load --
# and that inference was the only thing standing behind every "cut N words"
# decision. Blocker B10 recorded the cause: no LaTeX toolchain on this host and
# no acmart.cls in the repo. Tectonic answers both halves at once, because it
# fetches its own package bundle, so acmart arrives with the engine.
#
# Read the page count, not a word count. A word budget is a model of the
# renderer; this is the renderer. Floats occupy fixed area no matter how much
# prose you cut around them, so prose words and pages are not proportional and
# no words-per-page figure stays true across a structural edit.
#
# NO SLURM. Runs locally. Stays inside the project tree: the toolchain lives in
# tmp/tectonic, its download cache in tmp/tectonic-cache, the build in
# tmp/texbuild. Nothing here writes to report/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TECTONIC="$ROOT/tmp/tectonic/bin/tectonic"
BUILD="$ROOT/tmp/texbuild"
export TECTONIC_CACHE_DIR="$ROOT/tmp/tectonic-cache"

if [ ! -x "$TECTONIC" ]; then
  echo "ABORT: no tectonic at $TECTONIC" >&2
  echo "  install: conda create -y -p $ROOT/tmp/tectonic -c conda-forge tectonic" >&2
  exit 2
fi

mkdir -p "$BUILD"
cp "$ROOT/report/main.tex" "$ROOT/report/refs.bib" "$BUILD/"

# -k keeps .aux/.bbl so citations resolve on a single pass after the first.
# First run on a cold cache downloads acmart and its fonts; later runs are offline.
( cd "$BUILD" && "$TECTONIC" -k main.tex ) >"$BUILD/build.log" 2>&1 || {
  echo "ABORT: tectonic failed; last 30 lines of $BUILD/build.log" >&2
  tail -30 "$BUILD/build.log" >&2
  exit 1
}

# fonttools is not optional here: without it pypdf emits a screenful of CFF
# Type1 encoding warnings per font and buries the measurement.
uv run --with pypdf --with fonttools python - "$BUILD/main.pdf" <<'PY'
import re
import sys

from pypdf import PdfReader

reader = PdfReader(sys.argv[1])
pages = [(page.extract_text() or "") for page in reader.pages]
text = "\n".join(pages)

# The appendix boundary is what splits "counts against the limit" from
# "supplementary". Find where A.1 is *typeset*, not where main.tex says
# \appendix -- a float can push the first appendix heading onto a later page.
appendix = next(
    (i for i, t in enumerate(pages, 1) if re.search(r"\bA\.1\s+[A-Z]", t)), None
)
refs = next((i for i, t in enumerate(pages, 1) if "REFERENCES" in t.upper()), None)

print(f"pages_total      {len(pages)}")
print(f"appendix_starts  {appendix}")
print(f"references_start {refs}")
if appendix:
    print(f"BODY_PAGES       {appendix}  <-- the number the 5pp limit judges")

# Undefined refs and citations render as literal ?? / [?]. Zero is the only
# acceptable value: a stale \ref silently points a reader at the wrong table.
n_undef = len(re.findall(r"\?\?", text))
n_cites = len(re.findall(r"\[\?\]", text))
print(f"undefined_refs   {n_undef}")
print(f"unresolved_cites {n_cites}")

# Per-page word counts are UNDERESTIMATES and must not be used as a budget.
# pypdf loses inter-word spaces in justified acmart text, collapsing runs of
# words into single tokens ("coulddecidethequestionare..."), so every figure
# below undercounts. Useful as a ratio between pages of one render; useless as
# an absolute, and never a substitute for the page count above.
glued = sum(1 for w in text.split() if len(w) > 28)
print(f"glued_tokens     {glued}  (extraction space-loss; word counts undercount)")
for i, t in enumerate(pages, 1):
    print(f"  p{i:<3} ~{len(t.split()):<5} words")
PY
