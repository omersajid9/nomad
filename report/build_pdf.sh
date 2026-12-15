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
# Per-PID build dir, the same discipline tmp/ci_gate.sh already uses. A fixed
# shared path is a real defect with more than one agent on the paper: two
# concurrent renders overwrite each other's build.log and main.pdf, so you
# measure your own page count and then grep somebody else's log. That happened
# -- one render reported 256 overfull boxes and a grep of "the same" log moments
# later reported 4, because the second render had landed in between. Neither
# number was wrong; the pairing was. The input stamp below is what caught it:
# the digest printed did not belong to the log being read.
BUILD="$ROOT/tmp/texbuild-$$"
# The download cache stays shared on purpose: it is read-mostly, 34MB, and
# tectonic locks it. Only the build directory needs to be private.
export TECTONIC_CACHE_DIR="$ROOT/tmp/tectonic-cache"

if [ ! -x "$TECTONIC" ]; then
  echo "ABORT: no tectonic at $TECTONIC" >&2
  echo "  install: conda create -y -p $ROOT/tmp/tectonic -c conda-forge tectonic" >&2
  exit 2
fi

mkdir -p "$BUILD"
cp "$ROOT/report/main.tex" "$ROOT/report/refs.bib" "$BUILD/"

# Stamp the input. The paper is edited continuously while it is being measured,
# so a page count with no provenance is a number about an unknown document --
# two of these were taken ten minutes apart and read 9 and 8 body pages because
# the file changed in between, not because anything was wrong with either. Quote
# the digest with the count or quote neither.
SHA="$(sha256sum "$ROOT/report/main.tex" | cut -c1-16)"
echo "=== input ==="
echo "  main.tex sha256  $SHA"
echo "  main.tex words   $(wc -w <"$ROOT/report/main.tex")  (source, incl. markup)"
echo "  git HEAD         $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo '?')$(git -C "$ROOT" diff --quiet -- report/main.tex 2>/dev/null || echo ' +uncommitted')"
echo

# -k keeps .aux/.bbl so citations resolve on a single pass after the first.
# First run on a cold cache downloads acmart and its fonts; later runs are offline.
( cd "$BUILD" && "$TECTONIC" -k main.tex ) >"$BUILD/build.log" 2>&1 || {
  echo "ABORT: tectonic failed; last 30 lines of $BUILD/build.log" >&2
  tail -30 "$BUILD/build.log" >&2
  exit 1
}

# Bad boxes are a submission defect the page count cannot see: 176pt too wide
# is two inches of text sitting outside the column. Count them here so every
# render reports them.
#
# DO NOT anchor this grep with ^Overfull. Tectonic prefixes its log lines
# ("warning: main.tex:96: Overfull \hbox ..."), so an anchored pattern returns
# 0 and reads as a clean bill of health. That is how this went unnoticed on the
# first render: the check was wrong in the direction that looks like success.
# Name the PDF after its input, so a page count and the file it came from
# cannot be separated later. Both live past the run; the per-PID build dir does
# too, deliberately -- its build.log is the evidence for the box counts below.
cp "$BUILD/main.pdf" "$ROOT/tmp/main-$SHA.pdf"
echo "  pdf              tmp/main-$SHA.pdf"
echo "  build dir        tmp/texbuild-$$ (build.log is the box evidence)"
echo

# DEDUPE. Tectonic runs two passes and logs every bad box on each, so a naive
# count is exactly double. Keying on file:line:size collapses the pair without
# merging two genuinely distinct boxes, since two boxes on one line differ in
# size. Report distinct boxes -- a doubled count is the kind of number that gets
# quoted and then has to be retracted.
echo "=== bad boxes, DISTINCT (severity matters, not the count) ==="
# Both report forms: overfull/underfull hboxes say "(Npt too wide|too short)",
# underfull vboxes say "(badness N)". Matching only the first printed nothing
# at all for vboxes -- an empty line that reads as "none" rather than "the
# pattern missed them", which is the same good-news failure as the ^Overfull
# anchor. Hence the alternation.
grep -oE '(Overfull|Underfull) \\(hbox|vbox) \((badness [0-9]+|[0-9.]+pt [a-z ]+)\) (in|has occurred|detected)[^\n]*' \
  "$BUILD/build.log" | sort -u | sed -E 's/ \(.*//' | sort | uniq -c || true
# The `|| true` on both greps below is load-bearing under `set -euo pipefail`, and it took a
# CLEAN render to expose why: grep exits 1 when it matches nothing, so once the paper had zero
# overfull hboxes this pipeline failed and aborted the script immediately after printing
# "<5pt (cosmetic): 0" -- the build reported RC=1, with no error on stderr, for a document with
# nothing wrong with it. A reporting path that only works while defects exist is worse than no
# reporting path: it turns "the paper is clean" into "the build is broken".
{ grep -oE 'Overfull \\hbox \([0-9.]+pt too wide\) in [a-z]+ at lines [0-9]+--[0-9]+' \
  "$BUILD/build.log" || true; } | sort -u | { grep -oE '\([0-9.]+pt' || true; } |
  tr -d '(pt' | sort -gr |
  awk '{if($1>=10)a++; else if($1>=5)b++; else c++}
       END{printf "  overfull hbox >=10pt (visible): %d\n  5-10pt: %d\n  <5pt (cosmetic): %d\n", a+0, b+0, c+0}'
# The overfull-hbox figures above are cross-checked against an independent
# parser and agree exactly. The underfull counts do NOT agree between parsers
# (the "has occurred while \output is active" form is counted differently) and
# are indicative only -- they report loose inter-word spacing, which is
# cosmetic. Do not quote an underfull number as a measurement.
echo "  worst offenders (source line, pt too wide):"
{ grep -oE 'main\.tex:[0-9]+: Overfull \\hbox \([0-9.]+pt' "$BUILD/build.log" || true; } |
  sed -E 's/: Overfull.*\(/ /; s/pt$//' | sort -u | sort -k2 -gr | head -5 | sed 's/^/    /'
echo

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

# BODY_PAGES used to be `appendix`, and that OVER-COUNTS BY ONE whenever the
# appendix begins at the top of a page: if A.1 is typeset on page 7 and no body
# text is on page 7, the body occupies six pages, not seven. The limit counts
# pages the body puts ink on, so the number wanted is the last page carrying
# body text. The body's final typeset element is the acknowledgments block, so
# that is what is located here. When the appendix shares a page with the body
# tail the two agree, which is correct -- a shared page does count.
# Found on 2026-12-15 by reading page 7 of the PDF directly and finding nothing
# but appendix on it while this script still printed 7. If the two lines below
# disagree by more than 1, or acks goes missing, distrust both and read the page.
body_last = next(
    (i for i, t in enumerate(pages, 1) if "ACKNOWLEDGMENT" in t.upper()), None
)

print(f"pages_total      {len(pages)}")
print(f"appendix_starts  {appendix}")
print(f"body_ends_on     {body_last}  (page of the acks block, the body's last element)")
print(f"references_start {refs}")
if body_last:
    print(f"BODY_PAGES       {body_last}  <-- the number the 5pp limit judges")
    if appendix and appendix - body_last not in (0, 1):
        print(f"  WARNING: appendix_starts {appendix} is not adjacent to the body tail")
elif appendix:
    print(f"BODY_PAGES       {appendix}  <-- NO acks block found; this is the OLD over-count")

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
