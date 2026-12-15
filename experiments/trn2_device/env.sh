# Environment for on-device Trainium execution (blockers §B1). Source, do not run.
#
#     cd /fsx/mosajid/projects/nomad && source experiments/trn2_device/env.sh
#
# NO SLURM: the 16 NeuronDevices are already attached to this node (AGENT_RULES.md rule 1).
#
# Everything the `nki` simulator env needs, plus the two things that make the *device* reachable:
#   * `nrtpy` in the interpreter's site-packages (it is not a declared dependency of `nki`), and
#   * a `libnrt.so.1` on LD_LIBRARY_PATH that is new enough to load the NEFF `neuronx-cc` emits.
# The system runtime at /opt/aws/neuron/lib is 2.34.10.0 and rejects the installed compiler's NEFF
# with NRT_UNSUPPORTED_NEFF_VERSION (it needs feature bit 31, supported from 2.35 on), so this env
# puts the repo-local 2.36.8.0 runtime first. See docs/neuron-runbook.md §7.

ROOT=/fsx/mosajid/projects/nomad
ENVDIR=$ROOT/.conda/nomad-trn-dev

export TMPDIR=$ROOT/tmp
export CONDA_PKGS_DIRS=$ROOT/.conda/pkgs
export PIP_CACHE_DIR=$ROOT/.conda/pipcache

# `neuronx-cc` must be resolvable; `nki` otherwise invokes the compiler as the literal string None.
export PATH=$ENVDIR/bin:$PATH
# The repo-local Neuron Runtime first, the system one as a fallback for anything not shipped here.
export LD_LIBRARY_PATH=$ENVDIR/neuron-runtime/opt/aws/neuron/lib:/opt/aws/neuron/lib
# Pin LNC=1: the compiler targets 1, and a runtime defaulting to 2 cannot load that NEFF.
export NEURON_LOGICAL_NC_CONFIG=1
# One NeuronCore is all a single-core NKI kernel needs; leaving the other 63 free is deliberate.
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0}

PY=$ENVDIR/bin/python
export PY
