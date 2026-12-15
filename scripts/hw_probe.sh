#!/usr/bin/env bash
# NOMAD artifact -- which of the three hardware situations are you in, and what can you reproduce?
#
#     bash scripts/hw_probe.sh
#
# Read-only. It runs no gate, spends no tokens, writes nothing outside tmp/, and never prints the
# contents of .env. It answers one question: of the claims in the paper, which ones can THIS box
# decide, and which ones will come back `unavailable` with a reason.
#
# Three situations, because this project really has three (ARTIFACT.md "Three hardware situations"):
#   cpu-only   -- no NVIDIA driver, no Neuron device. G0-G3 run; G4/G5 report D-UNAVAILABLE.
#   nvidia     -- an sm86-class GPU. Adds CUDA G4/G5 and the `tests-only` arm of the gate study.
#   trainium   -- an attached NeuronDevice. Adds NKI G4/G5.
# A box can be two of these at once; this script reports each independently rather than picking one.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export TMPDIR="$ROOT/tmp"
mkdir -p "$TMPDIR"

# ----------------------------------------------------------------- interpreter
# Never installs anything: a probe that mutates the environment it is probing is not a probe.
PY="${NOMAD_PY:-}"
if [ -z "$PY" ]; then
  for candidate in "$ROOT/.venv/bin/python" "$ROOT/.conda/nomad/bin/python"; do
    if [ -x "$candidate" ]; then PY="$candidate"; break; fi
  done
fi
if [ -z "$PY" ] && command -v python3 >/dev/null 2>&1; then PY="$(command -v python3)"; fi

row() { printf '  %-26s %s\n' "$1" "$2"; }

echo "== host =="
row "uname" "$(uname -srm)"
row "repo root" "$ROOT"
row "git HEAD" "$(git rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout')"
row "interpreter" "${PY:-NONE FOUND -- run: uv sync --locked}"
if [ -n "$PY" ]; then row "python" "$("$PY" --version 2>&1)"; fi

echo
echo "== NVIDIA =="
NVIDIA=no
if ls /dev/nvidia* >/dev/null 2>&1; then
  row "/dev/nvidia*" "present"
else
  row "/dev/nvidia*" "ABSENT"
fi
row "nvidia-smi" "$(command -v nvidia-smi || echo 'not on PATH')"
row "nvcc" "$(nvcc --version 2>/dev/null | sed -n 's/^.*release \(.*\)$/release \1/p' | head -1 || true)"
row "compute-sanitizer" "$(command -v compute-sanitizer || echo 'not on PATH')"
if [ -n "$PY" ]; then
  TORCH=$("$PY" - <<'PYEOF' 2>/dev/null
try:
    import torch

    print(f"{torch.__version__} cuda_build={torch.version.cuda} available={torch.cuda.is_available()}")
except Exception as exc:  # noqa: BLE001
    print(f"import failed: {type(exc).__name__}: {exc}")
PYEOF
)
  row "torch" "${TORCH:-probe failed}"
  case "$TORCH" in *"available=True"*) NVIDIA=yes ;; esac
fi

echo
echo "== Trainium / Neuron =="
TRN=no
NEURON_DEVS=$(ls -d /dev/neuron* 2>/dev/null | wc -l)
row "/dev/neuron*" "$NEURON_DEVS device node(s)"
if [ -x /opt/aws/neuron/bin/neuron-ls ]; then
  row "neuron-ls" "$(/opt/aws/neuron/bin/neuron-ls 2>/dev/null | sed -n 's/.*instance-type: *\([^ ]*\).*/instance-type \1/p' | head -1)"
else
  row "neuron-ls" "not installed (/opt/aws/neuron/bin/neuron-ls)"
fi
# `nki` is only in the Neuron env, so probe the env the trn2 route actually documents.
TRN_PY="${NOMAD_TRN_PY:-$ROOT/.conda/nomad-trn-dev/bin/python}"
if [ -x "$TRN_PY" ]; then
  NKI=$("$TRN_PY" -c "import nki; print('nki', nki.__version__)" 2>&1 | tail -1)
else
  NKI="no Neuron env at $TRN_PY (see docs/neuron-runbook.md)"
fi
row "nki" "$NKI"
if [ "$NEURON_DEVS" -gt 0 ] && [ -x "$TRN_PY" ]; then
  # probe_device() loads no kernel; selfcheck() is the one that compiles and runs one, and this
  # script deliberately does not call it -- see scripts/repro_cpu.sh for that.
  #
  # It is probed TWICE on purpose. The device is unreachable until `experiments/trn2_device/env.sh`
  # puts the repo-local libnrt 2.36.8 first on LD_LIBRARY_PATH: the system runtime at
  # /opt/aws/neuron/lib is 2.34.10.0 and rejects the installed compiler's NEFF
  # (docs/blockers.md B1, gap 3). A reader who probes once, without the env, concludes "no device"
  # on a box that has sixteen of them.
  probe() {
    (
      cd "$ROOT" || exit 1
      [ "${1:-}" = "with-env" ] && . "$ROOT/experiments/trn2_device/env.sh"
      PYTHONPATH="$ROOT/src" "$TRN_PY" -c "
from nomad.lowering.nki.runtime import probe_device

status = probe_device()
print('available' if status.available else 'unavailable: ' + str(status.reason))
" 2>&1 | tail -1
    )
  }
  row "probe_device(), bare env" "$(probe | cut -c1-110)"
  if [ -f "$ROOT/experiments/trn2_device/env.sh" ]; then
    PROBE=$(probe with-env)
    row "probe_device(), + env.sh" "$(printf '%s' "$PROBE" | cut -c1-110)"
    case "$PROBE" in available*) TRN=yes ;; esac
  fi
fi

echo
echo "== what this box can decide =="
row "CPU-only claims" "YES (always) -- G0-G3, V-EQUIV/V-OOB/V-RACE, E2 'full' arm, E3, cost model"
if [ "$NVIDIA" = yes ]; then
  row "CUDA G4/G5 (E1, E2 tests-only)" "YES"
else
  row "CUDA G4/G5 (E1, E2 tests-only)" "NO -- every such row will read D-UNAVAILABLE with a reason"
fi
if [ "$TRN" = yes ]; then
  row "NKI G4/G5 on silicon" "YES"
else
  row "NKI G4/G5 on silicon" "NO -- G4 falls back to nki.simulate, or is unavailable entirely"
fi
if command -v compute-sanitizer >/dev/null 2>&1 && [ "$NVIDIA" = yes ]; then
  row "Compute Sanitizer arm" "MAYBE -- binary and device present; see ARTIFACT.md claim E2-c"
else
  row "Compute Sanitizer arm" "NO -- needs both the binary and a supported (non-WSL2) device"
fi

echo
echo "Nothing above is a measurement. Run scripts/repro_cpu.sh for the claims this box can decide."
