# Blockers — what is stopping a real measurement, and who is fixing it

Policy: **we run on real devices.** We are sitting on a trn2.48xlarge and have a GPU box; anything
reported as "cannot run here" must first be proven to be a hardware limit rather than a missing
package or an unwired code path. Most of what was filed as a blocker turned out to be the latter.

Status values: `fixing` (a track owns it now) · `routed` (owner notified) · `open` (nobody yet) ·
`external` (needs hardware or a human decision we do not control).

| # | Blocker | Status | Owner | Real fix |
|---|---|---|---|---|
| B1 | **On-device Trainium execution** | **resolved** | TRN-DEVICE | NKI kernels now execute on this node's silicon; G4 **and** G5 measured on NeuronDevice 0. Root cause was *not* the hypothesis below. |
| B1b | trn2 G5 is an estimate, not a measurement | fixing | TRN-DEVICE | Falls out of B1: with the runtime bound, `measured: false` becomes a real timing. |
| B2 | No NVIDIA GPU on this node | external | GPU box | `gpu/run_gpu.sh` is shipped; the GPU agent runs it. Not fixable here. |
| B3 | Compute Sanitizer arm of E2 unrun | **external** | GPU box | Unavailable on WSL2 (WDDM): "Device not supported", measured 2026-12-15, `gpu/out/20261215-031003-*/sanitizer-t1.log`. Report the arm as unavailable **with the reason**. |
| B4 | `V-EQUIV` symbolic equivalence unimplemented | open | — | Largest gap vs the proposal. Fallback (static + differential) is what exists. |
| B5 | trn2 `occupancy_hint: 774` is fabricated | routed | FUSED-G4 | Must emit `null` when the DeviceSpec omits `workers_per_unit_max`. |
| B6 | 8 of 24 agent-ablation runs are `runner-error` | routed | AGENT-EVAL | Caused by a transient `GROUP_BASELINES` import break; re-run those cells. |
| B12 | **Agent submissions thrown out as invalid YAML** | **fixed** | ORCH | The prompt showed slices unquoted; a slice contains `: `, so YAML read it as a mapping. 4 of 6 agent failures. Prompt now requires quoted slices; re-run queued. |
| B7 | 4 of 6 attention-block regions `S-UNSUPPORTED` | fixing | GRAPH-OPEN | G1 wrongly answers "is there a template"; that is a G3 question. |
| B8 | The **fused** region is not portable | fixing | PORTABLE-FUSED | `examples/norm_qkv.pkir.yaml` still keys `placement` by `sm86`; small fix, materially strengthens E3. |
| B9 | trn2 peak FLOPs / HBM bandwidth unsourced | **vendor figure found** | — | `nki/compiler/ncc_driver.py:701-714` ships `_PEAK_OPS_PER_SEC['trn2'] = 128*128*2*2.4e9` (78.64 TFLOP/s/NeuronCore) and `_PEAK_HBM_BW = 716e9`. Vendor-shipped, not published docs — see below before quoting. |
| B10 | The paper has never been typeset | external | — | No LaTeX toolchain on this node. Do not claim "5 pages" until it builds. |
| B11 | Duplicate gate study in `experiments/bug_injection/` | external | human | Ours and Hemank's are complementary; merging is a conversation, not a patch. |

---

## B1 — on-device Trainium: what the error actually means

`import nki.runtime` fails with:

```
ImportError: nki.runtime is not available on this platform. The Neuron Runtime (libnrt) is only
shipped for amd64 Linux. Compile NKI kernels on any platform, but execute them on an amd64 Linux
host with a Neuron accelerator attached.
```

**That message is misleading here, and I previously took it at face value. The host already meets
every condition it names.** Measured on this node:

```
$ uname -m                        → x86_64            (amd64 Linux)
$ ls /dev/neuron*                 → /dev/neuron0 .. /dev/neuron15   (driver present)
$ /opt/aws/neuron/bin/neuron-ls   → instance-type: trn2.48xlarge
                                    16 NeuronDevices x 4 cores, 96 GB each  (devices visible)
$ ls /opt/aws/neuron/lib/libnrt.so.2.34.10.0  → present, 136 MB
```

So the accelerator, the driver and a system `libnrt` are all there. It is a packaging gap, not a
hardware limit.

### RESOLVED 2026-12-15 — and my hypothesis above was wrong

I guessed the missing pieces were `libneuronxla` and `torch-neuronx`. **They are not**, and neither
was installed in the fix. Listing both wheels shows neither bundles a `libnrt` at all —
`libneuronxla` ships `libneuronpjrt.so` plus a locator, and it serves the torch/JAX-XLA path, which
the NKI device route does not use. Recording the wrong guess here rather than quietly replacing it,
because the misdiagnosis is itself the useful part: that `ImportError` collapses *any* failure from
`from nrtpy import ...` into one "only shipped for amd64 Linux" message, which is what sent me down
the wrong path.

Three real gaps, in the order they bite:

1. **`nrtpy` was not installed.** `nki/runtime/__init__.py` is a thin re-export of the standalone
   `nrtpy` wheel, which is **not a declared dependency of `nki`**.
2. **`libnrt.so.1` was not on the loader path.** `/opt/aws/neuron/lib/libnrt.so.1` existed; it was
   simply not on `LD_LIBRARY_PATH`.
3. **The system `libnrt` was too old for the installed compiler.** `neuronx-cc 2.29.16866.0` emits
   NEFF feature bit 31; `libnrt 2.34.10.0` supports up to bit 29, so the kernel compiled and then
   failed at load with `NRT_UNSUPPORTED_NEFF_VERSION(10)`. Fixed by unpacking
   `aws-neuronx-runtime-lib 2.36.8` **into the repo** and putting it first on `LD_LIBRARY_PATH` — no
   root, nothing written to `/opt/aws/neuron`, nothing installed system-wide.

Note that gap 3 passes every *static* availability check and only fails at `nrt_load`. That is why
`src/nomad/lowering/nki/runtime.py` gates on a `selfcheck()` that actually compiles and runs a tiny
kernel, not on a probe: a probe alone would have reported a confident, wrong "device available".

**What is now measured on silicon** (`experiments/trn2_device/`): G4 correctness at all three shape
bindings (0 mismatched of 393,216 / 3,000,000 / 64) and G5 latency with
`{estimated: false, measured: true, source: nrtpy-device-benchmark}`. Independently confirmed by me:
`probe_device()` and `selfcheck()` both return available with `selfcheck_max_abs_err = 2.03e-06`,
and the *same* kernel under `nki.simulate` returns exactly `0.0` — the simulator is bit-exact where
the device's transcendental unit approximates, so the two oracles are distinguishable.

**`speedup` on trn2 stays `null`.** There is no device-side baseline to divide by: `torch-neuronx`
is not installed, and a host-side eager number is not a Trainium number. We do not report a trn2
speedup.

### Why it mattered
G4 on trn2 was `nki.simulate`, a CPU oracle, so every trn2 correctness number was *simulated* and G5
was a cost-model *estimate* with `measured: false`. The Trainium half of the evaluation is now
measured rather than argued.

### Guardrails
- `nki.simulate` must keep working. It is the only oracle on a machine without devices, and the
  mutation study depends on it.
- A lowered artifact's `provenance.execution` must distinguish `cpu-simulator` from `device`. A run
  that executed on silicon and a run that did not must never be indistinguishable in the artifact.
- **No SLURM.** The devices are already attached to this node.

## B9 — the trn2 peak figures: a source exists, and what we will and won't do with it

The installed compiler ships its own trn2 constants, at
`.conda/nomad-trn-dev/lib/python3.11/site-packages/nki/compiler/ncc_driver.py:701-714`:

```text
_PEAK_OPS_PER_SEC = {"trn2": 128 * 128 * 2 * 2.4e9}   # 78.64 TFLOP/s per NeuronCore
_PEAK_HBM_BW      = {"trn2": 716e9}                   # 716 GB/s per NeuronCore
```

This is a **vendor-shipped figure from a version-pinned artifact**, which is a better source than
nothing and a worse source than published documentation. It is reasonable to cite as
"`neuronx-cc 2.29.16866.0`, `ncc_driver.py`" — the exact string is reproducible from the pinned
environment, which is more than a datasheet URL gives us.

**What we do with it:** record it, with that provenance, as the origin of the constant.

**What we do not do with it: quote a utilization or roofline percentage as a result.** Our measured
88.56 GFLOP/s is ~0.11% of that peak. That number is *true* and it is in `experiments/trn2_device/`,
but publishing it as a headline would misrepresent what this project measures. NOMAD's claim is
about **admission** — that a portable region is lowered, verified and shown correct on two unlike
accelerators — not about peak throughput. The lowered trn2 kernel is a staged 64×64×32 tiled GEMM
written to be *checkable*, not tuned for the PE array, and a reader who sees "0.11% of peak" without
that context learns the wrong thing in both directions: it undersells the portability result and
oversells the kernel as an attempt at performance.

So: state the measured GFLOP/s, state the vendor peak and where it came from, and let a reader do
the division if they want it. Do not do the division for them in a headline, and do not omit the
peak to avoid the comparison.
