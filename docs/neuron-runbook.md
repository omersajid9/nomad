# Running NOMAD on the Trainium box

Counterpart to `docs/gpu-runbook.md`. This is the `trn2` path: PKIR → NKI → simulator oracle →
NEFF compile. It assumes the node this was written on.

**No SLURM.** The Trainium resource is already attached to this node. Never run `sbatch`, `srun`,
`squeue`, `scancel`, `scontrol` or anything that reserves, cancels or requeues a job — see
`AGENT_RULES.md` rule 1.

## 0. Verified node facts

```text
instance-type           trn2.48xlarge
neuron devices          16  (/dev/neuron0 .. /dev/neuron15)
cores                   4 per device = 64 total, 96 GB per device
logical-neuroncore-cfg  2
system toolchain        /opt/aws/neuron/bin  (neuron-ls, neuron-profile, neuron-monitor, ...)
system runtime          /opt/aws/neuron/lib/libnrt.so.2.34.10.0
NVIDIA GPU              none on this node (nvcc 13.2 exists, no driver)
```

`neuron-ls` is the quickest confirmation the devices are visible.

> GPU and Trainium live on **mutually exclusive nodes**. You cannot measure both in one session.
> Script every measurement to be non-interactive and assume exactly one shot per device.

## 1. Environments

Built with the conda at `/fsx/mosajid/miniconda3`, but the environments live **inside the repo** so
everything stays under one root:

```sh
ROOT=/fsx/mosajid/projects/nomad
export TMPDIR=$ROOT/tmp
export CONDA_PKGS_DIRS=$ROOT/tmp/condapkgs      # keep the package cache in-root
export PIP_CACHE_DIR=$ROOT/tmp/pipcache

/fsx/mosajid/miniconda3/bin/conda create -p $ROOT/.conda/nomad-nki python=3.11 -y
$ROOT/.conda/nomad-nki/bin/pip install "numpy>=2.0" "pydantic>=2.7" "pyyaml>=6.0" "pytest>=8.0" "ruff>=0.6"
$ROOT/.conda/nomad-nki/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
$ROOT/.conda/nomad-nki/bin/pip install neuronx-cc nki --extra-index-url https://pip.repos.neuron.amazonaws.com
cd $ROOT && $ROOT/.conda/nomad-nki/bin/pip install -e . --no-deps
```

Resulting versions, as verified:

| package | version |
|---|---|
| `nki` | 0.8.0+44686950052.g5b291982 |
| `neuronx-cc` | 2.29.16866.0+afdc7c06 |
| `torch` | 2.15.0+cpu |
| python | 3.11 |

The CPU/CUDA-codegen env is the sibling `$ROOT/.conda/nomad` (torch 2.15.0+cpu), which runs the
73-test CPU subset and ruff.

**Do not create the two environments concurrently.** Both conda and pip will race on a shared
package cache and silently produce a half-installed torch (symptom: `OSError: libtorch_global_deps.so:
cannot open shared object file`). Build them sequentially, or give each its own cache dir.

## 2. Required environment variables

```sh
export TMPDIR=$ROOT/tmp
export PATH=$ROOT/.conda/nomad-nki/bin:$PATH        # REQUIRED - see below
export NEURON_LOGICAL_NC_CONFIG=1
export NEURON_CC_FLAGS="--cache_dir=$ROOT/tmp/neuron_cache"
```

`PATH` is not optional. If `neuronx-cc` is not on it, NKI invokes the compiler as the literal
string `None` and fails with:

```text
can't open file '<tmpdir>/None': [Errno 2] No such file or directory
nki.compiler._errors.NCCError: neuronx-cc compilation failed with exit code 2
```

`NEURON_LOGICAL_NC_CONFIG=1` pins LNC=1; without it NKI warns that the default becomes LNC=2 on
trn2+ in a future release, which would silently change the execution configuration.

## 3. What works here, and what does not

| capability | state | evidence |
|---|---|---|
| `nki.simulate` (CPU simulator) | **works** | `nl.exp` over `[128,512]` fp32, max abs err `0.0` vs numpy |
| `neuronx-cc` CLI | **works** | `neuronx-cc --version` → `HWM version 2.29.16866.0+afdc7c06` |
| NEFF compile (G3 on `trn2`) | expected to work with `PATH` set | `nki.compiler.ncc_driver` / `driver` / `CompileConfig` |
| **on-device execution** | **unavailable** | `ImportError: nki.runtime is not available on this platform` |

The on-device block is *not* an architecture problem — this node is `x86_64` and
`/opt/aws/neuron/lib/libnrt.so` is present. The `nki` wheel simply does not bind the system Neuron
runtime. Note the call-order consequence: the `nki.runtime` check fires **before** compilation in
the `nki.jit` path, so you cannot exercise NEFF compile by just calling the kernel — drive the
compiler entry point directly.

Per the proposal, on-device Trainium was always a **bonus**; the required evaluation is the NKI
simulator plus NEFF compile. Report simulated results as simulated.

## 4. Smoke test

```sh
cd $ROOT
cat > tmp/nki_env_check.py <<'EOF'
import numpy as np, nki, nki.language as nl
@nki.jit
def k(a):
    o = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    nl.store(o, nl.exp(nl.load(a)))
    return o
a = np.random.rand(128, 512).astype(np.float32)
print("max err:", float(np.abs(nki.simulate(k)(a) - np.exp(a)).max()))
EOF
.conda/nomad-nki/bin/python -I tmp/nki_env_check.py     # expect: max err: 0.0
```

Run scratch scripts with `-I`: `tmp/` holds untrusted-ish scratch and `-I` stops a stray module
there from shadowing an import.

## 5. Gates on `trn2`

```sh
cd $ROOT
.conda/nomad/bin/python -m nomad.harness.cli init qkv_proj results/runs/trn2-qkv --start unfused
# swap only the device spec - this is the portability experiment
cp src/nomad/devices/trn2.yaml results/runs/trn2-qkv/devicespec.yaml
.conda/nomad-nki/bin/python -m nomad.harness.cli check results/runs/trn2-qkv --upto G3
```

The claim being tested: **only `devicespec.yaml` changes**, zero PKIR edits. That is the number
experiment E3 reports.

## 6. Useful system tools (read-only)

```sh
/opt/aws/neuron/bin/neuron-ls          # devices, cores, memory, NUMA affinity
/opt/aws/neuron/bin/neuron-top         # live utilization
/opt/aws/neuron/bin/neuron-monitor     # JSON metrics stream
/opt/aws/neuron/bin/neuron-profile     # profiles a NEFF
```
