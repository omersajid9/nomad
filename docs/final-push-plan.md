# Final Push — Parallelization Plan

**Goal:** land the proposal's remaining implementation — device-neutral portability, a Trainium
(NKI) backend, PKIR v0.2 constructs, a real verifier, and the full evaluation harness — in one day,
by running independent tracks concurrently in a single working tree.

**Hard rules for every track:** `AGENT_RULES.md` (no SLURM; stay inside
`/fsx/mosajid/projects/nomad`; own only your files; never fake a number).
**Interface everyone codes against:** `docs/portability-contract.md`.

---

## The dependency spine

Exactly one item is a true blocker for others:

```
                      ┌─ TRN2 ....... trn2.yaml + NKI GEMM lowering
                      ├─ DISPATCH ... backend dispatch, G3/G4 for NKI artifacts
  NEUTRAL (keystone) ─┼─ VERIFIER ... V-OOB memory safety, V-DEADLOCK
   schema + checks    ├─ MUTANTS .... 10-12 mutants + all 4 experiment runners
                      │
                      └─(wave 2, needs NEUTRAL's v0.2 schema)
                         ├─ NKI-NORM ... RMSNorm + softmax NKI lowerings
                         └─ CUDA-FUSED . fused RMSNorm->QKV CUDA template
```

**Why NEUTRAL is the keystone:** `trn2.yaml` cannot even be *written* against today's schema
(`RuntimeSpec` requires `threads_per_warp`; `Buffer.tier` is `Literal["shared","register"]`). Every
portability claim routes through it.

**Why the others don't block on it anyway:** the contract mandates *additive, aliased* changes, so
the existing CUDA path keeps working unmodified. TRN2 writes new files; DISPATCH wires new
branches; VERIFIER and MUTANTS touch disjoint code. They integrate with NEUTRAL rather than waiting
for it.

---

## Wave 1 — five concurrent tracks, zero file overlap

| Track | Exclusive file ownership | Deliverable |
|---|---|---|
| **NEUTRAL** | `devicespec/spec.py`, `pkir/models.py`, `pkir/static.py`, `cost/model.py`, `devices/sm86.yaml`, `tests/unit/test_pkir_and_diagnostics.py`, new `tests/unit/test_portability.py` | Contract §2–§5, §7 (role-tagged tiers, worker-generic placement, optional CUDA fields, `default` placement, honest-skip) **and** §9 v0.2 construct schema + static checks |
| **TRN2** | new `devices/trn2.yaml`, all of `lowering/nki/**`, new `tests/nki/**`, new `tests/unit/test_trn2_spec.py`, new `examples/*trn2*.yaml` | Trainium DeviceSpec + NKI **GEMM** lowering (v0.1 constructs only) verified through `nki.simulate` |
| **DISPATCH** | `lowering/__init__.py`, `harness/lower.py`, `harness/check.py`, `difftest/groups.py`, `harness/explain.py` | Backend dispatch on `device.backend`; G3 emits `.py`/`.neff` for NKI; G4 uses the simulator oracle |
| **VERIFIER** | `verifier/__init__.py`, new `tests/unit/test_verifier_safety.py` | `V-OOB` memory safety + `V-DEADLOCK` from the slot graph (two of the three promised verifier properties) |
| **MUTANTS** | `mutants/**`, `experiments/bug_injection/**`, `experiments/portability/**`, `experiments/ablation/**`, `experiments/latency/**`, new `experiments/README.md` | 10–12 injected bugs + manifest; runners for all four proposal experiments, emitting CSV |

Unowned in Wave 1 and therefore frozen: `harness/templates.py`, `lowering/cuda/tiled_gemm.py`,
`examples/qkv_proj.pkir.yaml`, `graph/**`, `agent/**`, `reference/block.py`.

## Wave 2 — after NEUTRAL lands

| Track | Exclusive ownership | Deliverable |
|---|---|---|
| **NKI-NORM** | `lowering/nki/**` (handed over from TRN2) | RMSNorm + softmax regions on Trainium using `reduce` / `elementwise` / `broadcast` |
| **CUDA-FUSED** | `lowering/cuda/**`, `harness/templates.py` | Fused RMSNorm→QKV CUDA template; scaffolds for the new constructs |

## Wave 3 — integration (orchestrator)

Reconcile, run the full suite, fix cross-track breakage, then the two device sessions
(Trainium here; GPU later on the sm86 box) and the report tables.

---

## Watchdog protocol

Every track is polled by the orchestrator. A track is **stuck** if any of:

- it reports needing a file it does not own (→ orchestrator sequences the edit);
- it proposes weakening/skipping a test or faking a value (→ hard stop, per Rule 5);
- it tries to redesign the contract instead of implementing it (→ orchestrator rules on it);
- it blocks on a missing environment/toolchain (→ orchestrator fixes the env);
- it goes quiet without a verified `pytest` run.

Escalation is: orchestrator answers inline → re-brief the same agent (context preserved) → reassign
the file. Agents never resolve cross-track conflicts between themselves.

---

## Environment

Built with the conda at `/fsx/mosajid/miniconda3`, living **inside the repo** (Rule 2):

| Env | Prefix | Purpose |
|---|---|---|
| `nomad` | `.conda/nomad` | CPU: gates G0–G3, unit tests, ruff, CUDA source generation |
| `nomad-nki` | `.conda/nomad-nki` | `neuronx-cc` + `nki`: NKI lowering, simulator, NEFF compile |

`uv run` / `.venv` remains a working fallback for CPU-only work.

Verified on this node: `trn2.48xlarge`, 16 Neuron devices / 64 cores, `/opt/aws/neuron` toolchain
present, `nki.simulate` numerically correct. **No NVIDIA GPU on this node** — the CUDA path is
source + PTX only here; G4/G5 for sm86 run later on the GPU box.
