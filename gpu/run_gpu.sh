#!/usr/bin/env bash
# NOMAD — one-shot GPU session runner (RTX 3070 / sm86).
#
# Everything this project cannot measure on the Trainium box: G4 difftest, G5 timing, the PyTorch
# baselines, and the mutants whose verdict needs a kernel to actually execute.
#
# Run it, then push `gpu/` and nothing else. See gpu/README.md.
#
#   bash gpu/run_gpu.sh                 # every stage
#   bash gpu/run_gpu.sh --only env,tests
#   bash gpu/run_gpu.sh --list
#
# Deliberately NOT `set -e`: one failing stage must not abandon the rest of the session. Each stage
# records its own exit code and the session continues. A stage that cannot run is recorded as
# `skipped` with a reason — never as a pass, and never with an invented number.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Resolve before the cd: BASH_SOURCE is relative to the invocation directory.
NOMAD_RUNNER_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
export NOMAD_RUNNER_PATH
cd "$ROOT" || exit 1
export TMPDIR="$ROOT/tmp"
mkdir -p "$TMPDIR"

# ---------------------------------------------------------------- stages
# `blk` runs early on purpose, but NOT for the reason an earlier version of this comment gave (it
# claimed `latency --run-dir` needed it; that was wrong -- see the `latency` stage). The real reason
# is cheaper and still good: `blk` carries the headline G4 result and costs ~35 s warm, while
# `latency` and `mutants` are the long stages. Running it early means the result that matters most
# is already on disk if a later stage dies -- which has happened, see 20261215-061005.
ALL_STAGES="env tests gates qkvcompile blk blkall latency mutants portability cost sanitizer"
ONLY=""
ITERS=100
WARMUP=20

while [ $# -gt 0 ]; do
  case "$1" in
    --only) ONLY="${2//,/ }"; shift 2 ;;
    --only=*) ONLY="${1#*=}"; ONLY="${ONLY//,/ }"; shift ;;
    --iters) ITERS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --list) echo "$ALL_STAGES" | tr ' ' '\n'; exit 0 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (try --help)"; exit 2 ;;
  esac
done
STAGES="${ONLY:-$ALL_STAGES}"

RUNID="$(date +%Y%m%d-%H%M%S)-$(hostname -s 2>/dev/null || echo host)"
OUT="$ROOT/gpu/out/$RUNID"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.csv"
echo "stage,status,exit,seconds,artifact,note" > "$SUMMARY"

say() { printf '\n==> %s\n' "$*"; }

csv_escape() { printf '%s' "${1//\"/\"\"}"; }

record() { # stage status exit seconds artifact note
  printf '%s,%s,%s,%s,%s,"%s"\n' "$1" "$2" "$3" "$4" "$5" "$(csv_escape "${6:-}")" >> "$SUMMARY"
  printf '    [%s] %s (exit %s, %ss) %s\n' "$1" "$2" "$3" "$4" "${6:-}"
}

# Run a stage: name, artifact-or-dash, then the command.
stage() {
  local name="$1" artifact="$2"; shift 2
  local log="$OUT/$name.log" start end rc
  say "stage: $name"
  start=$(date +%s)
  # The command runs in a SUBSHELL. A brace group runs in the current shell, so a stage body that
  # trips `set -u` or `set -e` kills the whole script before `rc=$?` is read -- the stage vanishes
  # instead of failing, and every later stage is skipped silently. That is exactly what this file's
  # header promises will never happen ("one failing stage must not abandon the rest of the
  # session"), and it broke that promise for real in 20261215-061005: four stages lost, including
  # `mutants`, which is experiment 2's only GPU evidence. The subshell confines the abort.
  { echo "# $(date -Is)"; echo "# cmd: $*"; echo; ( "$@" ); } >"$log" 2>&1
  rc=$?
  end=$(date +%s)
  if [ $rc -eq 0 ]; then
    record "$name" ok "$rc" "$((end - start))" "$artifact" "$(tail -1 "$log" | cut -c1-140)"
  else
    record "$name" FAILED "$rc" "$((end - start))" "$artifact" "$(tail -1 "$log" | cut -c1-140)"
  fi
  return 0
}

skip() { record "$1" skipped - 0 - "$2"; }

wants() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

# ---------------------------------------------------------------- interpreter
# Order: an explicit override, then uv's venv, then uv itself, then whatever python is on PATH.
PY=""
RUNNER=""
if [ -n "${NOMAD_PY:-}" ] && [ -x "${NOMAD_PY}" ]; then
  PY="$NOMAD_PY"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
  say "no .venv — running 'uv sync' to build one (this pulls a CUDA build of torch)"
  uv sync 2>&1 | tail -5
  if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else RUNNER="uv run"; fi
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
fi

if [ -z "$PY" ] && [ -z "$RUNNER" ]; then
  echo "FATAL: no usable Python. Install uv, or set NOMAD_PY=/path/to/python." | tee "$OUT/FATAL.txt"
  record bootstrap FAILED 1 0 - "no usable Python interpreter"
  exit 1
fi
run_py() { if [ -n "$PY" ]; then "$PY" "$@"; else $RUNNER python "$@"; fi; }
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# ---------------------------------------------------------------- env
# Always captured, even when not in --only: every other number is uninterpretable without it.
say "capturing environment -> $OUT/env.json"
{
  echo "# nvidia-smi"; nvidia-smi 2>&1 | head -15
  echo; echo "# nvcc"; (nvcc --version 2>&1 || echo "nvcc: not found") | tail -4
  echo; echo "# git"; git rev-parse HEAD 2>/dev/null; git status --porcelain | head -10
} > "$OUT/env.log" 2>&1

run_py - > "$OUT/env.json" 2>"$OUT/env.err" <<'PYEOF'
import hashlib, json, os, platform, shutil, subprocess, sys

info = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "nvcc": shutil.which("nvcc"),
    "compute_sanitizer": shutil.which("compute-sanitizer"),
}
try:
    info["git_head"] = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
except Exception as exc:  # noqa: BLE001
    info["git_head"] = f"unavailable: {exc}"

# The runner's OWN digest, not just the commit. `git_head` names a tree; it does
# not tell you which stages this script ran, and `ALL_STAGES` has changed size
# more than once. Reconciling a session's stage list against its commit was
# three-commit archaeology by hand -- this makes it a comparison. Same rule as
# stamping main.tex's sha256 on a page count: a stage list without the digest of
# the script that produced it is a list about an unknown runner.
#
# SCOPE, because this field is easy to over-trust: it digests ONE FILE. A
# modified `run_gpu.sh` changes it; a modified `src/`, `tests/` or
# `experiments/` does not, and `git_head` will still name a commit the tree does
# not match. **It detects a dirty RUNNER, not a dirty TREE.** An earlier version
# of this comment claimed the latter -- the stronger reading, and the one a
# tired reader takes. The one actionable test it supports: if `runner_sha256`
# ever differs from the digest of `run_gpu.sh` at the commit `git_head` names,
# say so.
try:
    with open(os.environ["NOMAD_RUNNER_PATH"], "rb") as fh:
        info["runner_sha256"] = hashlib.sha256(fh.read()).hexdigest()[:16]
except Exception as exc:  # noqa: BLE001
    info["runner_sha256"] = f"unavailable: {exc}"

try:
    import torch

    info["torch"] = torch.__version__
    info["torch_cuda_build"] = torch.version.cuda
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"]:
        cap = torch.cuda.get_device_capability(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["compute_capability"] = f"{cap[0]}.{cap[1]}"
        info["sm"] = f"sm_{cap[0]}{cap[1]}"
        info["matches_sm86_devicespec"] = info["sm"] == "sm_86"
        props = torch.cuda.get_device_properties(0)
        info["total_memory_bytes"] = props.total_memory
        info["multi_processor_count"] = props.multi_processor_count
    else:
        # Say why, so a table built from this run cannot look complete when it is not.
        info["cuda_unavailable_reason"] = (
            "torch.cuda.is_available() is False — no driver, a CPU-only torch build, or no "
            "visible device. Check `nvidia-smi` and `python -c \"import torch; "
            "print(torch.version.cuda)\"`."
        )
except Exception as exc:  # noqa: BLE001
    info["torch"] = f"import failed: {type(exc).__name__}: {exc}"
    info["cuda_available"] = False

print(json.dumps(info, indent=2))
PYEOF

HAS_CUDA=$(run_py -c "
import json,sys
try: print('yes' if json.load(open('$OUT/env.json')).get('cuda_available') else 'no')
except Exception: print('no')
" 2>/dev/null || echo no)
SM=$(run_py -c "
import json
try: print(json.load(open('$OUT/env.json')).get('sm','unknown'))
except Exception: print('unknown')
" 2>/dev/null || echo unknown)
record env ok 0 0 env.json "cuda_available=$HAS_CUDA sm=$SM"

if [ "$HAS_CUDA" != "yes" ]; then
  say "NO USABLE GPU — see $OUT/env.json for the reason."
  echo "Running only the host-independent stages. Nothing below will be a GPU measurement."
fi

# ---------------------------------------------------------------- stages
if wants tests; then
  if [ "$HAS_CUDA" = "yes" ]; then
    # The `gpu` marker is the whole point of this session: these tests are deselected on the
    # Trainium box and have therefore never run anywhere.
    stage tests - run_py -m pytest tests -m "not nki" -q
  else
    stage tests - run_py -m pytest tests -m "not gpu and not nki" -q
    record tests-gpu-marked skipped - 0 - "no GPU: the gpu-marked tests still have not run"
  fi
fi

if wants gates; then
  if [ "$HAS_CUDA" = "yes" ]; then
    stage gates "$RUNID/gates" run_py gpu/_gates.py --out "$OUT/gates.csv" --device sm86
  else
    skip gates "needs a GPU: G4 difftest and G5 timing are the point"
  fi
fi

if wants qkvcompile; then
  if [ "$HAS_CUDA" = "yes" ]; then
    # Reference only: eager F.linear vs torch.compile on the same qkv_v0 shapes as G5.
    stage qkvcompile qkv_baselines.csv run_py gpu/_qkv_compile.py \
      --iters "$ITERS" --warmup "$WARMUP" --out "$OUT/qkv_baselines.csv"
  else
    skip qkvcompile "needs a GPU: torch.compile CUDA timing"
  fi
fi

if wants latency; then
  if [ "$HAS_CUDA" = "yes" ]; then
    # Deliberately NO `--run-dir`. Passing one looks like it would fill experiment 1's NOMAD column
    # and does not: `blk1024` is `rejected at difftest` (G4 is quantified over *all* bindings and
    # each workspace holds one document per region, so twelve own-binding passes is not admission),
    # nothing here runs `nomad submit` to write `result.json`, and even with one this runner says
    # "cannot yet assemble a whole-block callable from per-group lowered regions" (line 267). The
    # flag would only replace a reason that explains the whole blocker chain with one that says a
    # file is missing. The whole-block time comes from a G5 check on an admitted block -- see the
    # `blkall` stage -- not from here.
    stage latency block_latency.csv run_py experiments/latency/block_latency.py \
      --device cuda --iters "$ITERS" --warmup "$WARMUP" --out "$OUT/block_latency.csv"
    stage baselines baselines.csv run_py experiments/latency/baselines.py \
      --device cuda --iters "$ITERS" --warmup "$WARMUP" --out "$OUT/baselines.csv"
    if [ -f "$OUT/baselines.csv" ]; then
      run_py gpu/_baselines_md.py "$OUT/baselines.csv" > "$OUT/baselines.md" \
        2>"$OUT/baselines_md.err" || true
    fi
  else
    skip latency "needs a GPU"
    skip baselines "needs a GPU"
  fi
fi

# The whole-block G4 row: the last thing experiment 1 needs, and the reason it kept not arriving.
# Six consecutive sessions ran the nine defaults and produced no `blk*` directory, because until now
# there was no stage to ask for. The one session that did produce a block result (20261215-050410)
# bypassed this runner entirely and was hand-assembled -- which is also why it has no `env.json`.
# A task reachable only by hand gets run by hand occasionally and skipped the rest of the time.
#
# One workspace per binding, because `block_v0` binds `D` to two different values (1024 with H=16,
# 256 with H=8) and no single document is right for both. `block_g4.py` regenerates every region's
# document for the requested binding via `kernel_doc_for_binding`, so there is no YAML to hand-edit
# -- the hand edit is what broke a previous attempt at this.
block_binding() { # D
  # Two `local` statements, not one. Bash expands ALL of `local`'s arguments before performing ANY
  # of its assignments, so `local d="$1" ws="$OUT/blk$d"` expands `$d` while `d` is still unset --
  # fatal under `set -u`, and it cost session 20261215-061005 four stages. `bash -n` does not catch
  # it because it is a runtime error, not a syntax one.
  local d="$1"
  local ws="$OUT/blk$d"
  run_py -m nomad.harness.cli init attention_block "$ws" --device sm86 --start unfused || return 1
  run_py experiments/latency/block_g4.py --run-dir "$ws" --d "$d" --out "$OUT/block_g4_d$d.json"
}

if wants blk; then
  if [ "$HAS_CUDA" = "yes" ]; then
    # Per binding, so one binding's refusal cannot hide the other's numbers. Both are wanted: the
    # D=1024 row is the headline, and D=256 is the one that exercises the 32-wide head templates.
    stage blk1024 "$RUNID/blk1024" block_binding 1024
    stage blk256 "$RUNID/blk256" block_binding 256
  else
    skip blk1024 "needs a GPU: the whole point is G4 against a real device oracle"
    skip blk256 "needs a GPU: the whole point is G4 against a real device oracle"
  fi
fi

# The whole-block *timed* row, which is the one thing experiment 1's NOMAD column actually needs.
# `blk1024`/`blk256` cannot supply it: each holds one document per region, so G4 -- which is
# quantified over ALL bindings -- rejects at difftest and no `result.json` is ever written.
# `--all-bindings` gives every region a document per declared binding and lists them in the plan, so
# selection resolves D=1024 -> index 0 and D=256 -> index 1 with nothing ambiguous and nothing
# unused; `qkv` and `out` dedup to one document each because they are byte-identical at both
# bindings. That workspace can be admitted, and `--upto G5` is what produces `metrics.timing`.
#
# `init` first, exactly like `block_binding`. The first version of this stage called `block_g4.py`
# straight from `stage`, with nothing creating `$OUT/blkall` -- so it died on "<ws> has no
# graph.yaml/plan.yaml: is this a workspace?". It passed review twice because the flag was checked
# at HEAD (correct) and the wrapper was exercised with a stubbed `run_py` (also correct), and a stub
# emits the right command and records `ok` without ever running the real script, which is the only
# thing a missing workspace is visible to.
block_all() {
  local ws="$OUT/blkall"
  run_py -m nomad.harness.cli init attention_block "$ws" --device sm86 --start unfused || return 1
  run_py experiments/latency/block_g4.py --run-dir "$ws" --all-bindings --upto G5 \
    --out "$OUT/block_g5_all.json"
}

if wants blkall; then
  if [ "$HAS_CUDA" = "yes" ]; then
    stage blkall "$RUNID/blkall" block_all
  else
    skip blkall "needs a GPU: G4 over every binding plus G5 timing is the point"
  fi
fi

if wants mutants; then
  # --out is a DIRECTORY here: the runner emits mutants.csv, summary.csv and gate_delta.csv.
  # Exit 1 is the study's *result* signal (a mutant was admitted or needs a harness fix), not a
  # crash: the stage is ok once the CSVs exist, and the note carries the headline counts.
  say "stage: mutants"
  start=$(date +%s)
  log="$OUT/mutants.log"
  {
    echo "# $(date -Is)"
    echo "# cmd: run_study.py --out $OUT/mutants --workdir $OUT/work/mutants"
    run_py experiments/bug_injection/run_study.py \
      --out "$OUT/mutants" --workdir "$OUT/work/mutants"
  } >"$log" 2>&1
  rc=$?
  end=$(date +%s)
  if [ -f "$OUT/mutants/mutants.csv" ] && [ -f "$OUT/mutants/summary.csv" ]; then
    # Report BOTH arms. Summarising only `full` buried this study's most important rows: the
    # mutants a tests-only loop ADMITS are the whole point of the comparison, and a note that
    # prints only the arm that did well is not a summary, it is advocacy.
    note=$(awk -F, '
      $1=="full"       && $2=="all" {f=sprintf("full %s/%s caught, %s error", $4, $3, $7)}
      $1=="tests-only" && $2=="all" {t=sprintf("tests-only %s/%s caught, %s ADMITTED, %s undecided", $4, $3, $6, $5)}
      END {print (t == "" ? f : f "; " t)}' "$OUT/mutants/summary.csv")
    record mutants ok "$rc" "$((end - start))" mutants/ "$note (study exit $rc)"
  else
    record mutants FAILED "$rc" "$((end - start))" mutants/ "study produced no mutants.csv/summary.csv"
  fi
fi

if wants portability; then
  # --out is a DIRECTORY here too: retarget.csv + retarget_summary.csv.
  stage portability portability/ run_py experiments/portability/retarget.py \
    --arm portable --out "$OUT/portability" --workdir "$OUT/work/retarget"
fi

if wants cost; then
  stage cost cost_model.csv run_py experiments/latency/cost_model.py --out "$OUT/cost_model.csv"
fi

if wants sanitizer; then
  if [ "$HAS_CUDA" != "yes" ]; then
    skip sanitizer "needs a GPU"
  elif ! command -v compute-sanitizer >/dev/null 2>&1; then
    skip sanitizer "compute-sanitizer not on PATH (ships with the CUDA toolkit)"
  else
    # Probe first: on WSL2 the sanitizer cannot attach to the device at all ("Failed to
    # initialize WDDM debugger interface" / "Device not supported"). That is a host limit, not a
    # kernel finding, so record it as skipped with the real output instead of FAILED.
    SAN_PY="${PY:-python}"
    probe_out=$(compute-sanitizer --tool memcheck "$SAN_PY" \
      -c "import torch; torch.zeros(1, device='cuda')" 2>&1)
    printf '%s\n' "$probe_out" > "$OUT/sanitizer-probe.log"
    if printf '%s' "$probe_out" | grep -qE 'Device not supported|Failed to initialize WDDM'; then
      reason=$(printf '%s' "$probe_out" | grep -m1 'Error:' | sed 's/========= //g')
      skip sanitizer "compute-sanitizer cannot attach on this host: ${reason:-probe failed}"
    else
      stage sanitizer - bash -c "
        compute-sanitizer --tool memcheck --error-exitcode 1 \
          '$SAN_PY' -m pytest tests -m gpu -q -x"
    fi
  fi
fi

# ---------------------------------------------------------------- summary
{
  echo "# GPU session $RUNID"
  echo
  echo "- host: \`$(hostname 2>/dev/null)\`  ·  sm: \`$SM\`  ·  cuda_available: \`$HAS_CUDA\`"
  echo "- commit: \`$(git rev-parse --short HEAD 2>/dev/null)\`"
  echo "- stages requested: \`$STAGES\`"
  echo
  echo '| stage | status | exit | seconds | artifact |'
  echo '|---|---|---:|---:|---|'
  tail -n +2 "$SUMMARY" | while IFS=, read -r st stt ex sec art _rest; do
    echo "| $st | $stt | $ex | $sec | $art |"
  done
  echo
  echo "Full logs: \`gpu/out/$RUNID/<stage>.log\`. Environment: \`gpu/out/$RUNID/env.json\`."
  if [ "$HAS_CUDA" != "yes" ]; then
    echo
    echo "**No GPU was visible in this run**, so nothing here is a GPU measurement."
  fi
} > "$OUT/REPORT.md"

cp "$OUT/REPORT.md" "$ROOT/gpu/out/LATEST.md" 2>/dev/null || true

say "done — $OUT"
cat "$SUMMARY"
echo
echo "Next: commit and push ONLY the gpu/ directory."
echo "  git pull --rebase --autostash origin main"
echo "  git add gpu/ && git commit -s -m 'gpu: session $RUNID results' && git push origin main"
