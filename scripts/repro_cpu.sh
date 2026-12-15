#!/usr/bin/env bash
# NOMAD artifact -- reproduce every claim that needs NO accelerator.
#
#     bash scripts/repro_cpu.sh                  # all claims
#     bash scripts/repro_cpu.sh --only lint,e3    # a subset
#     bash scripts/repro_cpu.sh --list
#
# Each claim prints PASS / FAIL / SKIP with the value actually observed, and its full output is kept
# under tmp/artifact-repro/<stamp>/<claim>.log. A claim this box cannot decide is SKIP **with the
# reason** -- never a pass. Exit 0 only if nothing FAILed.
#
# Deliberately NOT `set -e`: one failing claim must not hide the other nine.
#
# This script spends no money and makes no network call. The agent path is scripts/agent_dryrun.sh.
# No SLURM, and nothing is written outside the repo (AGENT_RULES.md rules 1 and 2).

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export TMPDIR="$ROOT/tmp"

ALL_CLAIMS="lint tests numbers e2 e3 cost block qkv"
ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --only) ONLY="${2//,/ }"; shift 2 ;;
    --only=*) ONLY="${1#*=}"; ONLY="${ONLY//,/ }"; shift ;;
    --list) echo "$ALL_CLAIMS" | tr ' ' '\n'; exit 0 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (try --help)"; exit 2 ;;
  esac
done
CLAIMS="${ONLY:-$ALL_CLAIMS}"
wants() { case " $CLAIMS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/tmp/artifact-repro/$STAMP"
mkdir -p "$OUT"
WS="$OUT/ws"

# ----------------------------------------------------------------- interpreter
PY="${NOMAD_PY:-}"
if [ -z "$PY" ] && [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; fi
if [ -z "$PY" ] && [ -x "$ROOT/.conda/nomad/bin/python" ]; then PY="$ROOT/.conda/nomad/bin/python"; fi
if [ -z "$PY" ] && command -v uv >/dev/null 2>&1; then
  echo "no interpreter yet -- running 'uv sync --locked' (pulls torch, a few GB)"
  uv sync --locked >"$OUT/uv-sync.log" 2>&1
  [ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python"
fi
if [ -z "$PY" ]; then
  echo "FATAL: no usable Python. Install uv and run 'uv sync --locked', or set NOMAD_PY=/path/to/python."
  exit 2
fi
RUFF="$(dirname "$PY")/ruff"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# `nomad` is a console script beside the interpreter; with NOMAD_PY pointed at a bare interpreter
# it may not exist, so fall back to the module, which is the same entry point.
if [ -x "$(dirname "$PY")/nomad" ]; then
  nomad() { "$(dirname "$PY")/nomad" "$@"; }
else
  nomad() { "$PY" -m nomad.harness.cli "$@"; }
fi
NOMAD=nomad

PASSED=0; FAILED=0; SKIPPED=0
verdict() { # claim verdict detail
  case "$2" in
    PASS) PASSED=$((PASSED + 1)) ;;
    FAIL) FAILED=$((FAILED + 1)) ;;
    *)    SKIPPED=$((SKIPPED + 1)) ;;
  esac
  printf '%-8s %-5s %s\n' "$1" "$2" "$3"
}

echo "== NOMAD CPU reproduction -- $STAMP =="
echo "   interpreter: $PY"
echo "   logs:        tmp/artifact-repro/$STAMP/"
echo "   claims:      $CLAIMS"
echo

# ------------------------------------------------------------------ lint
# CI runs ruff over the WHOLE repo, markdown included, which is why this is a claim and not a note.
if wants lint; then
  if [ ! -x "$RUFF" ]; then
    verdict lint SKIP "no ruff beside $PY (it is in the 'dev' dependency group: uv sync --locked)"
  else
    "$RUFF" check . >"$OUT/lint.log" 2>&1; rc1=$?
    "$RUFF" format --check . >>"$OUT/lint.log" 2>&1; rc2=$?
    if [ $rc1 -eq 0 ] && [ $rc2 -eq 0 ]; then
      verdict lint PASS "ruff check . and ruff format --check . are both clean"
    else
      verdict lint FAIL "ruff check exit $rc1, ruff format --check exit $rc2 -- see lint.log"
    fi
  fi
fi

# ------------------------------------------------------------------ tests
if wants tests; then
  "$PY" -m pytest -m "not gpu and not nki" -q >"$OUT/tests.log" 2>&1; rc=$?
  line=$(grep -aE '(passed|failed|error)' "$OUT/tests.log" | tail -1 | tr -s ' ')
  if [ $rc -eq 0 ]; then
    verdict tests PASS "$line"
  else
    verdict tests FAIL "$line"
  fi
  # The gpu/nki suites are counted, never run here: a deselected test is not a passing test.
  "$PY" -m pytest -m gpu --collect-only -q >"$OUT/tests-gpu-collect.log" 2>&1
  echo "         (gpu-marked, NOT run here: $(grep -aE 'tests collected' "$OUT/tests-gpu-collect.log" | tail -1 | tr -s ' '))"
fi

# ------------------------------------------------------------------ numbers
if wants numbers; then
  "$PY" report/check_numbers.py >"$OUT/numbers.log" 2>&1; rc=$?
  hits=$(grep -c '^all .* match' "$OUT/numbers.log")
  if [ $rc -eq 0 ] && [ "$hits" -ge 1 ]; then
    verdict numbers PASS "$(grep -m1 '^all .* match' "$OUT/numbers.log")"
  else
    verdict numbers FAIL "check_numbers.py exit $rc -- see numbers.log"
  fi
  if grep -q '^WARNING: curated' "$OUT/numbers.log"; then
    # Only the banner's own list: the UNCHECKABLE block further down uses the same bullet.
    diverged=$(awk '/^WARNING: curated/ {on=1; next} on && /^  - / {printf "%s ", $2} on && !/^  - / {exit}' \
      "$OUT/numbers.log")
    echo "         (expected: experiments/ and results/ disagree for: ${diverged:-none})"
  fi
fi

# ------------------------------------------------------------------ E2
# Proposal eval (2): the gate study. The `full` arm is fully decidable with no accelerator; the
# `tests-only` arm is NOT -- its G4 rows come back undecided here, and that is the point.
if wants e2; then
  "$PY" experiments/bug_injection/run_study.py \
    --out "$OUT/e2" --workdir "$OUT/e2ws" >"$OUT/e2.log" 2>&1
  if [ -f "$OUT/e2/summary.csv" ]; then
    full=$(awk -F, '$1=="full" && $2=="all" {print $4"/"$3" caught, "$5" undecided, "$6" admitted"}' "$OUT/e2/summary.csv")
    tonly=$(awk -F, '$1=="tests-only" && $2=="all" {print $4"/"$3" caught, "$5" undecided, "$6" admitted"}' "$OUT/e2/summary.csv")
    adm=$(awk -F, '$2=="all" {s+=$6} END {print s+0}' "$OUT/e2/summary.csv")
    if [ "$adm" = "0" ]; then
      verdict e2 PASS "full: $full | tests-only: $tonly"
    else
      verdict e2 FAIL "a known-broken mutant was ADMITTED: full: $full | tests-only: $tonly"
    fi
    echo "         (the tests-only undecided rows need a GPU: see ARTIFACT.md claim E2-b)"
  else
    verdict e2 FAIL "no summary.csv -- see e2.log"
  fi
fi

# ------------------------------------------------------------------ E3
# Proposal eval (3): retarget cost. Needs no device at all -- it is a gate-and-hash measurement.
if wants e3; then
  "$PY" experiments/portability/retarget.py --to trn2 \
    --out "$OUT/e3" --workdir "$OUT/e3ws" >"$OUT/e3.log" 2>&1
  if [ -f "$OUT/e3/retarget_summary.csv" ]; then
    headline=$(awk -F, '$1=="portable" && $4=="retarget-devicespec-only" {print "files="$5" pkir_edits="$7" deepest="$8}' \
      "$OUT/e3/retarget_summary.csv")
    if [ "$headline" = "files=1 pkir_edits=0 deepest=G3" ]; then
      if diff -q "$ROOT/experiments/portability/retarget_summary.csv" \
                 "$OUT/e3/retarget_summary.csv" >/dev/null 2>&1; then
        verdict e3 PASS "$headline; byte-identical to the committed experiments/ copy"
      else
        verdict e3 PASS "$headline (headline holds; other rows differ from the committed copy)"
      fi
    else
      verdict e3 FAIL "portable retarget-devicespec-only reads: ${headline:-absent}"
    fi
  else
    verdict e3 FAIL "no retarget_summary.csv -- see e3.log"
  fi
fi

# ------------------------------------------------------------------ cost model
if wants cost; then
  "$PY" experiments/latency/cost_model.py --out "$OUT/cost_model.csv" >"$OUT/cost.log" 2>&1
  if [ -f "$OUT/cost_model.csv" ]; then
    ok=$(awk -F, 'NR>1 && $6=="ok" {n++} END {print n+0}' "$OUT/cost_model.csv")
    rows=$(($(wc -l <"$OUT/cost_model.csv") - 1))
    verdict cost PASS "$rows rows, $ok with an estimate, every row estimated=True (a formula, not a measurement)"
    if ! diff -q "$ROOT/experiments/latency/cost_model.csv" "$OUT/cost_model.csv" >/dev/null 2>&1; then
      echo "         (differs from the committed copy -- diff tmp/artifact-repro/$STAMP/cost_model.csv"
      echo "          experiments/latency/cost_model.csv; see ARTIFACT.md 'Known drift')"
    fi
  else
    verdict cost FAIL "no cost_model.csv -- see cost.log"
  fi
fi

# ------------------------------------------------------------------ the block
# Proposal eval (1)'s prerequisite: does the fused attention block lower at all?
if wants block; then
  mkdir -p "$WS"
  rm -rf "$WS/blk"
  "$NOMAD" init attention_block "$WS/blk" --device sm86 >"$OUT/block.log" 2>&1
  "$NOMAD" check "$WS/blk" --upto G3 >>"$OUT/block.log" 2>&1; rc=$?
  scaffolded=$(grep -aoE 'V-EQUIV|L-TEMPLATE|S-UNSUPPORTED' "$OUT/block.log" | sort -u | tr '\n' ' ')
  cu_before=$(ls "$WS/blk"/lowered/*.cu 2>/dev/null | grep -vc '\.ptx\.cu$')
  # The two pinning edits of docs/blockers.md B13: pin D and make the RMSNorm divisor match it.
  "$PY" - "$WS/blk/kernels/norm.pkir.yaml" <<'PYEOF' >>"$OUT/block.log" 2>&1
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
if "- D == 1024" not in text:
    text = text.replace("- D % H == 0\n", "- D % H == 0\n- D == 1024\n", 1)
text = text.replace("    operand: 1.0\n", "    operand: 1024.0\n", 1)
path.write_text(text, encoding="utf-8")
print("pinned D == 1024 and the matching 1024.0 divisor")
PYEOF
  "$NOMAD" check "$WS/blk" --upto G3 >>"$OUT/block.log" 2>&1; rc2=$?
  cu_after=$(ls "$WS/blk"/lowered/*.cu 2>/dev/null | grep -vc '\.ptx\.cu$')
  if [ $rc -eq 1 ] && [ "$cu_before" = "0" ] && [ $rc2 -eq 0 ] && [ "$cu_after" = "6" ]; then
    verdict block PASS "as scaffolded: rejected (${scaffolded% }), 0 regions lowered; after the two pinning edits: admitted at lower, 6/6 regions emit .cu"
  else
    verdict block FAIL "as scaffolded exit $rc with $cu_before .cu; pinned exit $rc2 with $cu_after .cu (expected 1/0 then 0/6)"
  fi
  echo "         (lowering is not correctness: this block's one real G4 REJECTED -- ARTIFACT.md claim E1-d)"
fi

# ------------------------------------------------------------------ qkv + G4 unavailability
if wants qkv; then
  mkdir -p "$WS"
  rm -rf "$WS/qkv"
  "$NOMAD" init qkv_proj "$WS/qkv" --start unfused --device sm86 >"$OUT/qkv.log" 2>&1
  "$NOMAD" check "$WS/qkv" --upto G3 >>"$OUT/qkv.log" 2>&1; rc3=$?
  cu=$(wc -c <"$WS/qkv/lowered/qkv_proj.cu" 2>/dev/null || echo 0)
  ptx=$(wc -c <"$WS/qkv/lowered/qkv_proj.ptx" 2>/dev/null || echo 0)
  "$NOMAD" check "$WS/qkv" --upto G4 >"$OUT/qkv-g4.log" 2>&1; rc4=$?
  g4=$(grep -aoE 'D-(UNAVAILABLE|MISMATCH|CRASH|NONFINITE)' "$OUT/qkv-g4.log" | head -1)
  if [ $rc3 -eq 0 ] && [ "$cu" -gt 0 ]; then
    verdict qkv PASS "G3 admitted: qkv_proj.cu ${cu} B, qkv_proj.ptx ${ptx} B; G4 exit $rc4 ${g4:-(no D- code)}"
  else
    verdict qkv FAIL "G3 exit $rc3, .cu ${cu} B -- see qkv.log"
  fi
  if [ "${g4:-}" = "D-UNAVAILABLE" ]; then
    echo "         (G4 did not run on this box. 'unavailable' is not 'correct': ARTIFACT.md 'Three hardware situations')"
  fi
fi

echo
echo "== $PASSED passed, $FAILED failed, $SKIPPED skipped =="
echo "Logs and artifacts: tmp/artifact-repro/$STAMP/"
[ $FAILED -eq 0 ] || exit 1
