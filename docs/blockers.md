# Blockers — what is stopping a real measurement, and who is fixing it

Policy: **we run on real devices.** We are sitting on a trn2.48xlarge and have a GPU box; anything
reported as "cannot run here" must first be proven to be a hardware limit rather than a missing
package or an unwired code path. Most of what was filed as a blocker turned out to be the latter.

Status values: `fixing` (a track owns it now) · `routed` (owner notified) · `open` (nobody yet) ·
`external` (needs hardware or a human decision we do not control).

| # | Blocker | Status | Owner | Real fix |
|---|---|---|---|---|
| B1 | **On-device Trainium execution** | fixing | TRN-DEVICE | Not a platform limit — see below. Missing `libneuronxla` / `torch-neuronx`. |
| B1b | trn2 G5 is an estimate, not a measurement | fixing | TRN-DEVICE | Falls out of B1: with the runtime bound, `measured: false` becomes a real timing. |
| B2 | No NVIDIA GPU on this node | external | GPU box | `gpu/run_gpu.sh` is shipped; the GPU agent runs it. Not fixable here. |
| B3 | Compute Sanitizer arm of E2 unrun | routed | GPU box | `sanitizer` stage exists in the GPU runner; needs one GPU session. |
| B4 | `V-EQUIV` symbolic equivalence unimplemented | open | — | Largest gap vs the proposal. Fallback (static + differential) is what exists. |
| B5 | trn2 `occupancy_hint: 774` is fabricated | routed | FUSED-G4 | Must emit `null` when the DeviceSpec omits `workers_per_unit_max`. |
| B6 | 8 of 24 agent-ablation runs are `runner-error` | routed | AGENT-EVAL | Caused by a transient `GROUP_BASELINES` import break; re-run those cells. |
| B12 | **Agent submissions thrown out as invalid YAML** | **fixed** | ORCH | The prompt showed slices unquoted; a slice contains `: `, so YAML read it as a mapping. 4 of 6 agent failures. Prompt now requires quoted slices; re-run queued. |
| B7 | 4 of 6 attention-block regions `S-UNSUPPORTED` | fixing | GRAPH-OPEN | G1 wrongly answers "is there a template"; that is a G3 question. |
| B8 | The **fused** region is not portable | open | — | `examples/norm_qkv.pkir.yaml` still keys `placement` by `sm86`; small fix, materially strengthens E3. |
| B9 | trn2 peak FLOPs / HBM bandwidth unsourced | external | — | No published figure found; `cost.peak_flops` deliberately **empty**, so any roofline is `null`. |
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

So the accelerator, the driver and a system `libnrt` are all there. What is missing is the Python
glue: the `nki` wheel does not bind the *system* `libnrt`, and the environment has **no
`libneuronxla` and no `torch-neuronx`**:

```
$ .conda/nomad-nki/bin/pip list | grep -iE "neuron|nki|torch|xla"
neuronx-cc  2.29.16866.0+afdc7c06
nki         0.8.0+44686950052.g5b291982
torch       2.15.0+cpu
```

**This is a packaging gap, not a hardware limit.** The fix is to install the Neuron runtime stack
from AWS's pip repository (`https://pip.repos.neuron.amazonaws.com`) into a **separate** environment,
because `torch-neuronx` pins its own torch build and `nomad-nki` currently produces working
simulator results that must not be disturbed.

### Why it matters
Today G4 on trn2 is `nki.simulate`, a CPU oracle. Every trn2 correctness number is therefore
*simulated*, and G5 is a cost-model *estimate* with `measured: false`. With the runtime bound we get
real execution and real timing on the device we actually have — which converts the Trainium half of
the evaluation from "argued" to "measured".

### Guardrails
- `nki.simulate` must keep working. It is the only oracle on a machine without devices, and the
  mutation study depends on it.
- A lowered artifact's `provenance.execution` must distinguish `cpu-simulator` from `device`. A run
  that executed on silicon and a run that did not must never be indistinguishable in the artifact.
- **No SLURM.** The devices are already attached to this node.
