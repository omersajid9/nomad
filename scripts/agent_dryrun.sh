#!/usr/bin/env bash
# NOMAD artifact -- exercise the agent path WITHOUT spending money.
#
#     bash scripts/agent_dryrun.sh
#
# WHY THIS SCRIPT EXISTS. `src/nomad/agent/driver.py` calls `_load_local_env()`, which reads a
# `.env` from the CURRENT DIRECTORY (and from the repo root) and exports whatever it finds. So
# `nomad agent`, `experiments/ablation/agent_ablation.py` and `run_ablation.py --agent`, run
# anywhere inside a checkout that has a `.env`, will find a key and BILL A REAL ACCOUNT -- without
# asking, and without a --dry-run flag to stop them. `NOMAD_NO_DOTENV=1` is the documented
# off switch and it is checked before the file is opened.
#
# This script:
#   1. asserts no key is reachable,
#   2. renders the exact prompt the model would receive, and counts it, without sending it,
#   3. drives the whole agent loop against a STUB completer (the unit tests), and
#   4. shows that `nomad agent` refuses, with exit 2, when no key is set.
#
# It never reads, prints, echoes or templates `.env`, a key, or any token. Supply your own key only
# when you actually intend to spend: `export OPENROUTER_API_KEY=...` in the shell, never in a file
# in the tree. No SLURM; nothing written outside the repo (AGENT_RULES.md rules 1 and 2).

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export TMPDIR="$ROOT/tmp"
export NOMAD_NO_DOTENV=1          # the whole point; exported before anything imports the driver

PY="${NOMAD_PY:-}"
if [ -z "$PY" ] && [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; fi
if [ -z "$PY" ] && [ -x "$ROOT/.conda/nomad/bin/python" ]; then PY="$ROOT/.conda/nomad/bin/python"; fi
if [ -z "$PY" ]; then
  echo "FATAL: no interpreter. Run 'uv sync --locked', or set NOMAD_PY=/path/to/python."
  exit 2
fi
NOMAD="$(dirname "$PY")/nomad"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

OUT="$ROOT/tmp/artifact-dryrun"
mkdir -p "$OUT"
rm -rf "$OUT/ws"

fail=0
step() { printf '\n== %s ==\n' "$1"; }

step "1. is a key reachable from this shell?"
if [ -n "${OPENROUTER_API_KEY:-}" ]; then
  echo "   OPENROUTER_API_KEY: SET in the environment -- a real run from here WOULD SPEND."
  echo "   This script will not call the provider, but unset it before running anything else."
  fail=1
else
  echo "   OPENROUTER_API_KEY: not set in this shell."
fi
if [ -f "$ROOT/.env" ]; then
  echo "   $ROOT/.env EXISTS (gitignored). Its contents are never read or printed by this script."
  echo "   Without NOMAD_NO_DOTENV=1, the driver WOULD load it and spend. It is set here."
else
  echo "   No .env in the repo root."
fi
echo "   NOMAD_NO_DOTENV=$NOMAD_NO_DOTENV"

step "2. the prompt the model would receive, rendered and counted but NOT sent"
"$NOMAD" init qkv_proj "$OUT/ws" --device sm86 >"$OUT/init.log" 2>&1 || {
  echo "   FAILED to init a workspace -- see tmp/artifact-dryrun/init.log"; exit 2; }
"$PY" - "$OUT/ws" <<'PYEOF'
import sys

from nomad.agent.driver import render_prompt

prompt = render_prompt(sys.argv[1], gate="G1", steps_left=8)
words = len(prompt.split())
print(f"   {len(prompt)} characters, {words} whitespace words, {len(prompt.splitlines())} lines")
print("   (a provider's tokenizer is not ours; this is a size, not a token count)")
print(f"   first line: {prompt.splitlines()[0][:88]}")
PYEOF

step "3. the whole loop, against a stub completer (no network)"
"$PY" -m pytest tests/unit/test_agent_loop.py -q >"$OUT/loop-tests.log" 2>&1
rc=$?
tail -1 "$OUT/loop-tests.log" | sed 's/^/   /'
[ $rc -eq 0 ] || fail=1

step "4. nomad agent with no key: it must refuse, not guess"
"$NOMAD" agent "$OUT/ws" --upto G1 --max-steps 1 >"$OUT/agent.log" 2>&1
rc=$?
sed 's/^/   /' "$OUT/agent.log"
echo "   exit $rc"
if [ $rc -ne 2 ]; then
  echo "   UNEXPECTED: expected exit 2 (AgentError, no key). Do NOT run the matrix from this shell."
  fail=1
fi

step "what a real run would cost"
cat <<'EOF'
   Model: deepseek/deepseek-v4.1-flash-1214 (src/nomad/agent/driver.py OPENROUTER_MODEL).
   Rates carried in every row: $0.018 / Mtok in, $0.20 / Mtok out.
   `cost_usd` is computed from those list rates and is a FLOOR, not the bill:
     - the provider's own per-call charge ran 1.27x (96-run) and 1.47x (12-run) the list figure;
     - the account-wide delta ran 1.60x and 1.82x the list figure;
     - two calls with an IDENTICAL 9,445 + 32,768 token split were charged $0.010000 and
       $0.003445 -- 2.9x, for the same work, because OpenRouter routes one model id to several
       upstream providers.
   The 96-run qkv_proj matrix cost $0.5126 at list and $0.6511 at the provider's own numbers.
   Budget from the provider's figure, not ours. See ARTIFACT.md "Cost, and how to not spend it".
EOF

echo
if [ $fail -eq 0 ]; then
  echo "== dry run clean: the agent path is reachable and nothing was spent =="
else
  echo "== dry run FLAGGED something above -- read it before running anything with a key =="
fi
exit $fail
