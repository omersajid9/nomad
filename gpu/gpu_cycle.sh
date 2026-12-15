#!/usr/bin/env bash
# One GPU cycle: follow origin/main, run the full GPU session, publish ONLY gpu/.
#
# The Trainium agent owns main and rewrites it every 3 minutes, so this does not try to keep a
# local history: it archives `gpu/out`, hard-follows origin/main, restores the archive (so no
# result ever disappears when upstream force-pushes), runs the session, then commits `gpu/` on
# top of the current head and pushes. Push conflicts are resolved by repeating that sequence,
# never by merging — the remote head always wins.
#
# Install (10-minute cadence, staggered after the Trainium push):
#   */10 * * * * cd /home/hk/nomad && /bin/bash gpu/gpu_cycle.sh >> tmp/gpu-cycle.log 2>&1
#
# Run once by hand:
#   /bin/bash gpu/gpu_cycle.sh
#
# NOTE: call it with /bin/bash, not the harness `bash` builtin (which zeroes BASH_SOURCE).

set -uo pipefail
umask 022

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
cd "$ROOT" || exit 1

export PATH="/usr/local/cuda-13.2/bin:/home/hk/.local/bin:$PATH"
export TMPDIR="$ROOT/tmp"
export NOMAD_PY="${NOMAD_PY:-$ROOT/.venv/bin/python}"
mkdir -p "$TMPDIR"

exec 9>"$TMPDIR/gpu-cycle.lock"
if ! flock -n 9; then
  echo "[cycle] previous cycle still running; skip"
  exit 0
fi

log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

# --- never touch anyone else's work -------------------------------------------------------------
dirty="$(git status --porcelain | awk '{p=$2; if (p !~ /^gpu\// && p !~ /^tmp\//) print}')"
if [ -n "$dirty" ]; then
  log "worktree has changes outside gpu/ -- not running (owner: another agent/user)"
  printf '%s\n' "$dirty"
  exit 0
fi

# --- follow the head ----------------------------------------------------------------------------
if ! git fetch --prune origin main; then
  log "git fetch failed; skipping this cycle"
  exit 0
fi

mkdir -p "$TMPDIR/gpu-out-archive"
if ! cp -a gpu/out/. "$TMPDIR/gpu-out-archive/" 2>/dev/null; then
  log "warning: could not archive gpu/out"
fi

log "following origin/main $(git rev-parse --short origin/main)"
if ! git reset --hard origin/main; then
  log "reset failed; skipping this cycle"
  exit 1
fi
cp -a "$TMPDIR/gpu-out-archive/." gpu/out/ 2>/dev/null || true

# --- run everything the GPU box exists for ------------------------------------------------------
log "running gpu/run_gpu.sh (all stages)"
timeout 3300 /bin/bash "$ROOT/gpu/run_gpu.sh"
rc=$?
log "session exit=$rc"

RUNID="$(ls -d "$ROOT"/gpu/out/2*/ 2>/dev/null | sort | tail -1 | xargs -r basename)"
log "latest session: ${RUNID:-none}"

if [ -z "$RUNID" ]; then
  log "no session directory produced; nothing to publish"
  exit 1
fi

# --- publish gpu/ only, retrying against the moving head ----------------------------------------
pushed=0
for attempt in 1 2 3; do
  cp -a gpu/out/. "$TMPDIR/gpu-out-archive/" 2>/dev/null || true
  git fetch origin main || true
  git reset --hard origin/main || exit 1
  cp -a "$TMPDIR/gpu-out-archive/." gpu/out/ 2>/dev/null || true

  git add gpu/
  if git diff --cached --quiet; then
    log "no gpu/ changes to commit"
  else
    git commit -s -m "gpu: session $RUNID results" || {
      log "commit failed"
      exit 1
    }
  fi

  if git push origin main; then
    log "pushed $(git rev-parse --short HEAD) (attempt $attempt)"
    pushed=1
    break
  fi
  log "push rejected (attempt $attempt); head moved, retrying"
  sleep 20
done

[ "$pushed" = 1 ] || { log "push failed after 3 attempts"; exit 1; }

# --- prune archived run dirs that the remote already has -----------------------------------------
rm -rf "$TMPDIR/gpu-out-archive"
log "cycle done"
