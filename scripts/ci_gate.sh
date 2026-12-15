#!/bin/bash
# Run exactly what GitHub CI runs, so a push never goes out red -- and so a reviewer can confirm
# that claim without reading the workflow file.
#
# `.github/workflows/ci.yml` runs these three over the WHOLE repo (`.`, not just src/ and tests/):
#
#     uv run ruff check .
#     uv run ruff format --check .
#     uv run pytest -m "not gpu and not nki"
#
# Note the scope. Ruff also formats Python code blocks inside MARKDOWN, so a docs file with
# hand-aligned example code fails CI while every .py file is clean. That is what was breaking
# every push for most of a day, and it is why this script passes `.` rather than a source list.
#
# PORTABLE ON PURPOSE. It resolves the repo from its own location and drives everything through
# `uv run`, so it needs no conda env, no absolute path and no knowledge of this project's node.
# The development copy at `tmp/ci_gate.sh` does the same three checks through a pinned conda
# interpreter for speed; that one is scratch and is not part of the artifact. If the two ever
# disagree, THIS one is the authority, because this one is what CI's own commands are.
#
# Prints one line per failing check and nothing when clean. Exit 0 means safe to push.

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

rc=0
# `tmp/` is gitignored, so a FRESH CLONE does not have it and `mktemp` into it fails. Create it
# first. This is not hypothetical: the identical assumption in a test made CI red on every commit
# in this repo's history until 2026-12-15, because the directory exists on every developer machine
# and on no clean checkout. Project rule: all scratch stays under the repo root.
mkdir -p "$ROOT/tmp" || exit 1
log="$(mktemp -d "$ROOT/tmp/.cigate-XXXXXX")" || exit 1
trap 'rm -rf "$log"' EXIT

# Each check captures its OWN exit status. A pipeline would report the status of the last command
# in it -- `cmd | tail` is `tail`'s verdict, not `cmd`'s -- which is the single most common way a
# gate like this reports green over a red run.
if ! uv run ruff check . > "$log/check" 2>&1; then
  echo "!! CI-RUFF-CHECK:"
  sed -nE 's/^ *--> (.+)$/   \1/p' "$log/check" | head -5
  rc=1
fi

if ! uv run ruff format --check . > "$log/format" 2>&1; then
  echo "!! CI-RUFF-FORMAT:"
  sed -nE 's/^Would reformat: (.+)$/   \1/p' "$log/format" | head -5
  rc=1
fi

uv run pytest -m "not gpu and not nki" -q -p no:cacheprovider > "$log/pytest" 2>&1
prc=$?
if [ $prc -ne 0 ]; then
  echo "!! CI-PYTEST: $(grep -aE '[0-9]+ (passed|failed)' "$log/pytest" | tail -1)"
  grep -a '^FAILED' "$log/pytest" | head -5 | sed 's/^/   /'
  rc=1
fi

if [ $rc -eq 0 ]; then
  echo "ci gate clean: $(grep -aE '[0-9]+ passed' "$log/pytest" | tail -1)"
fi
exit $rc
