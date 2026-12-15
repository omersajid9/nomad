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
/opt/aws/neuron/bin/neuron-ls -a       # + the PID and RUNTIME VERSION holding each device
/opt/aws/neuron/bin/neuron-top         # live utilization
/opt/aws/neuron/bin/neuron-monitor     # JSON metrics stream
/opt/aws/neuron/bin/neuron-profile     # profiles a NEFF
```

## 7. On-device execution (`.conda/nomad-trn-dev`) — resolved

> §3 above says on-device execution is **unavailable** on this node. **That is no longer true.**
> A NKI kernel has executed on NeuronDevice 0 of this host. §3 is left as written because it
> records what was true of `.conda/nomad-nki`, which is still a simulator-only environment; this
> section is the environment that reaches the silicon.

### 7.1 What was actually missing

Not `libneuronxla`, and not `torch-neuronx`. Three separate things, in the order they bite:

1. **`nrtpy`.** `nki.runtime` is a thin re-export of the `nrtpy` wheel, and `nrtpy` is *not* a
   declared dependency of `nki`, so a `pip install nki` leaves it out. The misleading
   "only shipped for amd64 Linux" `ImportError` is `nki/runtime/__init__.py` collapsing any
   `ImportError` from `from nrtpy import ...` into one platform message.
2. **`libnrt.so.1` on the loader path.** With `nrtpy` installed the import still fails with
   `ImportError: libnrt.so.1: cannot open shared object file`. The library is present as
   `/opt/aws/neuron/lib/libnrt.so.1`, which is simply not on `LD_LIBRARY_PATH`. Neither `nrtpy` nor
   `libneuronxla` bundles a `libnrt` — checked by listing both wheels.
3. **A `libnrt` new enough for the compiler's NEFF.** With the *system* runtime
   (`libnrt.so.2.34.10.0`) the kernel compiles and then fails at load:

   ```text
   ERROR NEFF:neff_parse  This NEFF (version: 2.0, features: 0x80000000) has been compiled by a
   newer version of Neuron compiler. Features supported by this Neuron Runtime: 0x3fffffff.
   nrtpy._nrtpy.NrtError: NRT Error NRT_UNSUPPORTED_NEFF_VERSION(10): Failed to load model
   ```

   `neuronx-cc` 2.29.16866.0 sets NEFF feature bit 31; `libnrt` 2.34.10.0 implements bits 0–29
   (`strings libnrt.so.2.34.10.0 | grep NEFF_FEATURE` stops at `TRANSPOSE_2D_TILING (1ULL << 29)`).
   Fixed by unpacking the newer `aws-neuronx-runtime-lib` **into the repo** and putting it first on
   `LD_LIBRARY_PATH` — no root, no change to `/opt/aws/neuron`, nothing installed system-wide.

`libneuronxla` and `torch-neuronx` are deliberately **not** installed: `libneuronxla` is the PJRT
plugin for the torch/JAX-XLA path and ships no runtime, and `torch-neuronx` pins `torch==2.9.*`,
which would downgrade the `torch 2.15.0+cpu` the reference implementations run on. The NKI device
path needs neither.

### 7.2 Building the environment

Sequentially, and with both caches in-root — two concurrent builds have corrupted a torch install
on this box before (§1).

```sh
ROOT=/fsx/mosajid/projects/nomad
export TMPDIR=$ROOT/tmp CONDA_PKGS_DIRS=$ROOT/.conda/pkgs PIP_CACHE_DIR=$ROOT/.conda/pipcache
NEURON_PIP=https://pip.repos.neuron.amazonaws.com
PY=$ROOT/.conda/nomad-trn-dev/bin/python

/fsx/mosajid/miniconda3/bin/conda create -p $ROOT/.conda/nomad-trn-dev python=3.11 -y
$PY -m pip install "numpy>=2.0" "pydantic>=2.7" "pyyaml>=6.0" "pytest>=8.0" "ruff>=0.6"
$PY -m pip install "nki==0.8.0+44686950052.g5b291982" \
                   "neuronx-cc==2.29.16866.0+afdc7c06" \
                   "nrtpy==2.36.8+bc66b3e0" --extra-index-url=$NEURON_PIP
$PY -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
cd $ROOT && $PY -m pip install -e . --no-deps

# The runtime library, unpacked in-root (6.4 MB deb; sha256 verified against the apt index).
mkdir -p tmp/trn_dev/deb && cd tmp/trn_dev/deb
APT=https://apt.repos.neuron.amazonaws.com/pool/main/a
curl -sO $APT/aws-neuronx-runtime-lib/aws-neuronx-runtime-lib_2.36.8.0-bc66b3e06_amd64.deb
curl -sO $APT/aws-neuronx-collectives/aws-neuronx-collectives_2.36.0.0-b015ace79_amd64.deb
sha256sum *.deb   # 125df528...e328c7 and ec64b6d3...c899c9, per dists/noble/main/binary-amd64/Packages
cd $ROOT && for d in tmp/trn_dev/deb/*.deb; do
  dpkg-deb -x "$d" .conda/nomad-trn-dev/neuron-runtime
done
```

`neuronx-cc` and `nki` are pinned to the **same versions `.conda/nomad-nki` has**, so a device
result and a simulator result differ only in where they ran. The collectives library is only there
to silence a teardown-time `Incompatible version of aws-neuronx-collectives. Compatibility id: 92,
expected: 94` from the newer runtime; it does not affect results.

Versions, as verified:

| package | version | note |
|---|---|---|
| `nki` | 0.8.0+44686950052.g5b291982 | same as `nomad-nki` |
| `neuronx-cc` | 2.29.16866.0+afdc7c06 | same as `nomad-nki` |
| `nrtpy` | 2.36.8+bc66b3e0 | **new** — the missing glue |
| `aws-neuronx-runtime-lib` | 2.36.8.0-bc66b3e06 | unpacked in-repo, not installed |
| `aws-neuronx-collectives` | 2.36.0.0-b015ace79 | unpacked in-repo, not installed |
| `torch` | 2.15.0+cpu | same as `nomad-nki` |
| `numpy` | 1.26.4 | pinned down by `neuronx-cc`, same as `nomad-nki` |
| python | 3.11.14 | |
| neuron driver | 2.32.6.0 | `/sys/module/neuron/version`; loads the 2.36.8 runtime fine |

### 7.3 Required environment

`experiments/trn2_device/env.sh` exports exactly this; source it rather than retyping it.

```sh
export PATH=$ROOT/.conda/nomad-trn-dev/bin:$PATH          # else neuronx-cc is invoked as `None`
export LD_LIBRARY_PATH=$ROOT/.conda/nomad-trn-dev/neuron-runtime/opt/aws/neuron/lib:/opt/aws/neuron/lib
export NEURON_LOGICAL_NC_CONFIG=1                         # must match the compiler's --lnc 1
export NEURON_RT_VISIBLE_CORES=0                          # claim one core, leave 63 free
```

Two traps worth knowing:

* `NEURON_CC_FLAGS="--cache_dir=..."` (§2) **breaks** the NKI driver path: it forwards the string to
  `neuronx-cc compile`, which rejects it with `[NCC_EARG002] the following argument(s) are
  unrecognized: --cache_dir=...` and exit 70. Leave it unset for device runs.
* An initialized Neuron Runtime holds its core for the life of the process. A parent that has run
  the device selfcheck makes every `nomad check` child fail with
  `NRT Error NRT_FAILURE(1): Failed to initialize NRT runtime`, which the child then honestly, and
  uselessly, reports as "device unavailable". Probe in a short-lived child process — that is what
  `experiments/trn2_device/run_device_gates.py::probe_device_out_of_process` is for.

### 7.4 Smoke test

```sh
cd $ROOT && source experiments/trn2_device/env.sh
$PY -c "from nomad.lowering.nki.runtime import selfcheck; s = selfcheck(); print(s.available, s.reason)"
# -> True None
$PY -m pytest -m nki tests/nki/test_nki_device.py -q      # 9 passed
```

`selfcheck()` compiles and runs a 2x1 `nl.exp` on the device and reports max |err| ~2.0e-6 against
numpy. The same kernel under `nki.simulate` returns **0.0** — the simulator is bit-exact where the
device's transcendental unit is an approximation, which is a cheap independent check that the
result came off silicon and not out of the CPU model.

Third-party confirmation, from the driver rather than from our own code:

```text
$ /opt/aws/neuron/bin/neuron-ls -a        # while a NEFF is loaded
| 0 | 8 | 0-7 | 96 GB | ... | 3255492 | ... | /fsx/mosajid/projects/nomad/.conda/no... | 2.36.8 |
```

### 7.5 Which oracle a gate run used

`nomad check` on an `nki` device now prefers the NeuronCore and falls back to `nki.simulate`, and
the two are never interchangeable in the output:

| | device reachable | device unreachable |
|---|---|---|
| `lowered/GROUP.json` `provenance.execution` | `device` | `cpu-simulator` |
| report `metrics.oracle.runner` | `nrtpy on an attached NeuronCore` | `nki.simulate` |
| report `metrics.oracle.simulated` | `false` | `true` |
| G5 `metrics.timing_source` | `{measured: true, source: nrtpy-device-benchmark}` | `{measured: false, source: cost-model}` |

`metrics.oracle.device` carries the probe's own reason in both cases, so an unreachable device
always says *why* in the report. G3 still writes `cpu-simulator`, because at G3 nothing has run
yet; `device` is written only after G4 has executed on silicon.

```sh
cd $ROOT && source experiments/trn2_device/env.sh
$PY experiments/trn2_device/run_device_gates.py --upto G5
```

writes `environment.json`, `gates.json`, `g4_difftest.csv` and `g5_timing.csv` under
`experiments/trn2_device/`. `experiments/trn2_device/fallback/` holds the same sweep with
`LD_LIBRARY_PATH` unset — i.e. this host in its pre-fix state — as the paired negative control.
