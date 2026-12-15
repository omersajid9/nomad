# NOMAD results tables — the numbers, and where each one comes from

**Owner:** REPORT track. This is the staging area for `report/main.tex`: every number the paper
quotes appears below next to the artifact or command that produced it. If a number is not in this
file, it must not be in the paper.

**Snapshot:** E1/E2/E3 figures are pinned to the runner invocation of
**2026-12-15T07:50–07:55Z** (`results/{bug_injection,portability}`); the **E4 agent matrix** is
from **2026-12-15T08:16–08:25Z** (`results/ablation/`) and is **incomplete** — see §8b. All 60
CSV-derived figures are re-derived by `report/check_numbers.py` (**64/64 match against both the
`experiments/` and the `results/` copy**, which agree again as of 08:32Z).
Tool-derived figures were produced on `compute1-st-queue2-4` at git `fca7536`/`3b6dc54` on
2026-12-15T08:00–08:25Z.

> **RESOLVED (08:32Z) — the curated tables were stale and have been refreshed.** Between 08:08Z and
> 08:32Z, `experiments/**.csv` held an **earlier 07:29Z run** predating two landed fixes: it
> reported `m10-oob-tile` at G3 `L-TEMPLATE` instead of G1 `S-SLICE`, and the `portable` retarget
> arm rejecting at G1 with *"zero fill on an out-of-extent copy is not supported"* instead of
> admitted. The orchestrator re-ran the `cp` step from `experiments/README.md` §5; I re-read the
> files and confirm `host.json` is now stamped `07:50:44Z`, `m10` reads `G1 / S-SLICE / match`, and
> the `portable` arm reads 1 file / 0 PKIR edits / G3. **`check_numbers.py` now exits clean against
> either copy with no divergence warning (64/64).** Both corrected behaviours had independently
> been re-verified by hand against the live code (§5a, §6a) before the refresh.

---

## 0. The three rules every table obeys

1. A gate that cannot run here is a **row**, not a gap: `status=unavailable` / `undecided`, with
   the harness's own reason string, verbatim.
2. Predictions and observations are **different columns**. `mutants/manifest.yaml` fixes
   `expected_first_gate` before the study runs and is never edited to match the outcome.
3. An absent device constant produces `null`, never a default
   (`docs/portability-contract.md` §7). One place where the implementation still breaks this is
   recorded in §9.

---

## 1. Host capability (what can and cannot be measured here)

Source: `results/bug_injection/host.json`, `nvcc --version`, `ls /dev/nvidia*`, `ls /dev/neuron*`.

| Fact | Value |
|---|---|
| host | `compute1-st-queue2-4`, `Linux-6.17.0-1019-aws-x86_64`, Python 3.11.17 |
| instance | `trn2.48xlarge` — `/dev/neuron0` … `/dev/neuron15` (16 devices) |
| NVIDIA driver | **absent** — `/dev/nvidia*` does not exist; `torch.cuda.is_available()` is `False` (torch 2.15.0+cu132) |
| `nvcc` | present, `/usr/local/cuda/bin/nvcc`, release **13.2, V13.2.86** |
| gates executable here | `G0`, `G1`, `G2`, `G3` |
| gates unavailable here | `G4`, `G5` (sm86) |
| reason (verbatim) | "no CUDA runtime on this host (no NVIDIA driver); G4 difftest and G5 timing cannot execute a lowered sm86 kernel, and Compute Sanitizer cannot run either" |

---

## 2. Test suites

| Number | Command | Output |
|---|---|---|
| **257 passed, 37 deselected** | `.conda/nomad/bin/python -m pytest -m "not gpu and not nki" -q` | `257 passed, 37 deselected in 23.84s` (2026-12-15T08:24:24Z, `3b6dc54`) |
| **17 passed, 198 deselected** | `PATH=/opt/aws/neuron/bin:$PATH .conda/nomad-nki/bin/python -m pytest -m nki -q` | `17 passed, 198 deselected, 9 warnings in 4.26s` (2026-12-15T08:10Z) |
| 20 GPU tests collected, **0 run** | `pytest -m gpu --collect-only` | `20/246 tests collected (226 deselected)` (08:08Z) |
| lint clean | `.conda/nomad/bin/python -m ruff check src tests experiments` | `All checks passed!` (08:05Z) |

> **These are moving numbers, and the tree was mid-landing while they were taken.** The CPU count
> read 208 at 08:04Z, 209 at 08:09Z and 257 at 08:24Z. By 08:25Z `ruff check src tests experiments`
> reported **4 `E501` errors** in the newly landed
> `src/nomad/lowering/nki/vector_region.py` (lines 29, 878, 1373, 1430) and **pytest could not
> collect at all**: `ImportError: cannot import name 'GROUP_BASELINES' from
> 'nomad.reference.block'`, failing 9 test modules. That is a transient mid-edit state in another
> track, not a regression in anything the REPORT track owns — **but every figure in this section
> must be re-run and re-stamped once the tree is green again.**

**"The original 73 pass unmodified"** — the precise version. `git diff --name-status e8d9b5c HEAD
-- tests/` shows **seven added** test files (`tests/nki/test_nki_lowering.py`,
`tests/unit/{test_backend_dispatch,test_lowering_fused,test_pkir_sdpa,test_portability,test_trn2_spec,test_verifier_safety}.py`;
2,923 insertions) and **exactly one modified**: `tests/unit/test_agent_loop.py`, three lines,
updating the asserted default agent-model string and adding `NOMAD_NO_DOTENV=1` so the
key-required test is not satisfied by a `.env`. No test was weakened, skipped, or `xfail`ed.
The 73 figure itself comes from `docs/midterm-brief.md` Appendix B and was **not** re-run here
(`git checkout` is forbidden to agents by `AGENT_RULES.md` §4).

---

## 3. Code size (paper §4)

`wc -l`, 2026-12-15:

| Module | Lines |
|---|---:|
| `devicespec/` (`spec.py` 307 + `__init__.py` 9) | 316 |
| `pkir/` (`models` 482 + `expr` 235 + `static` 808 + `__init__` 1) | 1,526 |
| `verifier/__init__.py` | 634 |
| `lowering/cuda/` (`tiled_gemm` 596 + `fused_norm_gemm` 789 + `__init__` 69) | 1,454 |
| `lowering/nki/` (`tiled_gemm` 764 + `__init__` 34) | 798 |
| `harness/` (2,241) + `cost/` (171) | 2,412 |
| **total** | **7,140** |

25 diagnostic codes: `grep -rhoE '"[PSVLD]-[A-Z-]+"' src/nomad --include=*.py | sort -u` →
`D-CRASH D-MISMATCH D-NONFINITE D-UNAVAILABLE L-COMPILE L-RESOURCE L-TARGET L-TEMPLATE L-TOOLCHAIN
P-SCHEMA P-UNKNOWN-KEY S-CAPABILITY S-CAPACITY S-LAYOUT S-ORDER S-PARTITION S-PATTERN S-PLACEMENT
S-REWRITE S-SLICE S-UNSUPPORTED V-DEADLOCK V-EQUIV V-OOB V-RACE` — 2 `P-`, 10 `S-`, 4 `V-`,
5 `L-`, 4 `D-`. `V-EQUIV` is declared but never emitted.

---

## 4. E2 — gate study, summary (paper Table 2)

Source: `results/bug_injection/summary.csv`.

| gates | class | n | caught | undecided | admitted | caught_pct |
|---|---|---:|---:|---:|---:|---:|
| `full` | structural | 6 | 6 | 0 | 0 | 100.0 |
| `full` | semantic | 7 | 6 | 1 | 0 | 85.7 |
| `full` | **all** | **13** | **12** | 1 | **0** | **92.3** |
| `tests-only` | structural | 6 | 5 | 1 | 0 | 83.3 |
| `tests-only` | semantic | 7 | 2 | 5 | 0 | 28.6 |
| `tests-only` | **all** | **13** | **7** | 6 | **0** | **53.8** |

Notes that matter:

- `undecided` is **never** folded into `caught_pct`. The single `full` undecided is
  `m11-skipped-k-tile`, which needs G4.
- **`admitted` is 0 in both configurations.** The orchestrator brief's phrasing "12 caught,
  1 admitted" does **not** match the artifact: the artifact says `admitted=0, undecided=1`.
  Use the artifact.
- The 13 excludes `m00-control-no-mutation`, which runs through the same pipeline unmutated. The
  control also ends at G4 `D-UNAVAILABLE`; without it, a `D-UNAVAILABLE` row would be unreadable.

---

## 5. E2 — per-mutant gate delta (paper Table 3)

Source: `results/bug_injection/gate_delta.csv` + `mutants.csv`.

| mutant | class | `full` | `tests-only` | delta | visible to execution? |
|---|---|---|---|---|---|
| `m01-unknown-key` | structural | G0 `P-UNKNOWN-KEY` | G0 `P-UNKNOWN-KEY` | same | unknown (rejected before G3) |
| `m02-acc-dtype-f16` | structural | G1 `S-CAPABILITY`×2 | G3 `L-TEMPLATE` | earlier | unknown |
| `m03-capacity-overflow` | structural | G1 `S-CAPACITY` | G3 `L-RESOURCE` | earlier | unknown |
| `m04-plan-pattern` | structural | G1 `S-PATTERN` | G4 `D-UNAVAILABLE` | **only with gates** | **no — artifact identical to control** |
| `m05-dropped-barrier` | semantic | G2 `V-RACE`×2 | G4 `D-UNAVAILABLE` | **only with gates** | yes |
| `m06-missing-store-wait` | semantic | G2 `V-RACE` | G4 `D-UNAVAILABLE` | **only with gates** | yes |
| `m07-stages-mismatch` | structural | G3 `L-TEMPLATE` | G3 `L-TEMPLATE` | same | unknown |
| `m08-bad-stride` | structural | G3 `L-TEMPLATE` | G3 `L-TEMPLATE` | same | unknown |
| `m09-no-transpose` | semantic | G3 `L-TEMPLATE` | G3 `L-TEMPLATE` | same | unknown |
| `m10-oob-tile` | semantic | G1 `S-SLICE` | G3 `L-TEMPLATE` | earlier | unknown |
| `m11-skipped-k-tile` | semantic | G4 `D-UNAVAILABLE` | G4 `D-UNAVAILABLE` | same (**undecided**) | yes |
| `m12-missing-pad` | semantic | G2 `V-OOB` | G4 `D-UNAVAILABLE` | **only with gates** | yes |
| `m13-missing-mask` | semantic | G2 `V-OOB` | G4 `D-UNAVAILABLE` | **only with gates** | yes |

Derived counts (checked by `check_numbers.py`): 5 `caught only with gates`, 3
`gates catch it earlier`, **0** `caught only without gates`.

Key artifact facts:

- `m04` and the control share `lowered_sha256 = e45f3f1dceddc91a`: the generated CUDA is
  byte-identical, so **no** execution-based gate can distinguish `m04` on any host.
- `m12` and `m13` were **predicted** at G4 `D-MISMATCH` (`mutants/manifest.yaml`, unedited) and
  **observed** at G2 `V-OOB`. The `agreement` column reads
  `caught EARLIER than predicted (G2 < G4)`.
- `m12`'s G2 message, verbatim: *"copy src slice `x[bm*tile.m : bm*tile.m + tile.m, kt*tile.k :
  kt*tile.k + tile.k]` leaves the tensor extent of `x`: axis 0 upper bound `bm*tile.m + tile.m`
  reaches 192 against extent 136 at bm = 2, M = 136"*.
- `m07`/`m08` are caught **later** than predicted (G3, predicted G1). The prediction stands in the
  manifest unedited; the paper reports it as a to-do.

### 5a. Independent re-verification of `m10`

Because the curated copy disagrees, this was re-run on its own:

```
$ python experiments/bug_injection/run_study.py --out tmp/report_m10 \
      --workdir tmp/report_m10/ws --only m10-oob-tile --gates full --no-control
[full] m10-oob-tile    G1 S-SLICE    caught    lowered=absent    match
```

Reason recorded: *"copy moves a [64, 64] rectangle from `x[bm*tile.m : bm*tile.m + tile.m,
kt*tile.k : kt*tile.k + 2*tile.k]` into `A[kt]`, whose extents are [64, 32]; they disagree on
axis 1"*. **G1 `S-SLICE` is the live behaviour.**

---

## 6. E3 — portability retarget ladder (paper Table 4)

Source: `results/portability/retarget_summary.csv`. `files_changed` / `pkir_edits` are **counted**
by hashing `plan.yaml`, `kernels/*.pkir.yaml`, `devicespec.yaml` before and after — never asserted.

| arm | phase | files | PKIR | deepest admitted | first rejection |
|---|---|---:|---:|---|---|
| `as-scaffolded` | baseline-sm86 | 0 | 0 | G3 | — |
| `as-scaffolded` | retarget-devicespec-only | 1 | 0 | G0 | G1 `S-CAPACITY`, `S-CAPABILITY`×3, `S-PLACEMENT` |
| `as-scaffolded` | + placement rekey | 2 | 1 | G0 | G1 `S-CAPACITY`, `S-CAPABILITY`×4 |
| `as-scaffolded` | + tier roles | 2 | 1 | **G3** | — |
| `default-placement` | baseline (authoring edit) | 1 | 1 | G3 | — |
| `default-placement` | retarget-devicespec-only | 1 | 0 | G0 | G1 `S-CAPACITY` + 4 |
| `default-placement` | + tier roles | 2 | 1 | **G3** | — |
| `portable` | baseline (authoring edits) | 1 | 1 | G3 | — |
| **`portable`** | **retarget-devicespec-only** | **1** | **0** | **G3** | — |

`as-scaffolded` rejection reason, verbatim: *"register footprint 16384 B exceeds
`memory_tiers.register.capacity_bytes` 256 B"*.

Baseline rows are marked *"authoring edits, applied and re-admitted on the source device before the
swap; they are not retarget cost"*.

### 6a. Independent re-verification

One PKIR document, md5 `654d986cfb6ce19a9ed14e71013174d3`
(`results/portability/evidence/portable_sm86_to_trn2/kernels/qkv_proj.pkir.yaml`: `placement:
default`, `tier: scratch` / `tier: accumulator`), copied byte-identically into two fresh
workspaces:

```
$ nomad init qkv_proj tmp/.../portable_sm86 --device sm86 ; cp <doc> ; nomad check --upto G3
admitted at lower
$ nomad init qkv_proj tmp/.../portable_trn2 --device trn2 ; cp <doc> ; nomad check --upto G1
admitted at static
```

Full stack on `trn2`, in the `nomad-nki` env with `neuronx-cc` on `PATH`:

```
$ nomad check tmp/.../trn2b --upto G5
admitted at timing
```

Artifacts and verdicts from that run (`diagnostics/latest.json`, `lowered/qkv_proj.json`):

| Item | Value |
|---|---|
| G3 NKI source | `lowered/qkv_proj.py`, 3,616 B |
| G3 NEFF | `lowered/qkv_proj.neff`, 6,994 B, toolchain `neuronx-cc 2.29.16866.0` |
| G4 oracle | `{runner: nki.simulate, execution: cpu-simulator, simulated: true}` |
| G4 `128×1024×3072` | `max_abs_err 0.0625`, 0 / 393,216 mismatched, `ok: true` |
| G4 `1000×1000×3000` (ragged) | `max_abs_err 0.0625`, 0 / 3,000,000 mismatched, `ok: true` |
| G4 `1×64×64` | `max_abs_err 0.000244140625`, 0 / 64 mismatched, `ok: true` |
| G5 | `timing_source: {estimated: true, measured: false, source: cost-model, reason: "no timed execution path for backend 'nki' on this host"}`; `geomean_speedup: null` |
| lowered provenance | `{backend: nki, toolchain: neuronx-cc, execution: cpu-simulator}` |

**No Trainium number in the paper is from silicon.** `nki.runtime` does not bind the system
`libnrt` on this box (`PROGRESS.md`, "Deferred").

sm86 side of the same document:

| Item | Value |
|---|---|
| `lowered/qkv_proj.cu` | 6,893 B |
| `lowered/qkv_proj.ptx` | 23,074 B, `.version 9.2`, `.target sm_86` |
| `cuda_cflags` | `-O3 -gencode=arch=compute_86,code=sm_86` |
| provenance | `{backend: cuda, toolchain: nvcc, execution: device}` |
| `shared_bytes` / `threads` | 37,888 / 128 |

> Caveat on the CUDA `provenance.execution: device` label: it records the backend's *intended*
> oracle, not that anything ran. On this host G4 returns `D-UNAVAILABLE` and nothing executes.

### 6b. The legacy document correctly refuses to retarget

```
$ nomad init qkv_proj tmp/.../legacy2 --device trn2
$ cp <sm86 scaffold pkir> tmp/.../legacy2/kernels/
$ nomad check tmp/.../legacy2 --upto G1
rejected at static
5 diagnostic(s)
  S-CAPACITY    /buffers         register footprint 16384 B exceeds
                                 memory_tiers.register.capacity_bytes 256 B
  S-CAPABILITY  /buffers/A/tier  'shared' is not a memory_tiers name or role on device
                                 'trn2'; memory_tiers offers hbm (roles: global), sbuf
                                 (roles: scratch), psum (roles: accumulator), register
                                 (roles: register)
  S-CAPABILITY  /buffers/B/tier  (same)
  S-CAPABILITY  /buffers/C/tier  (same)
  S-PLACEMENT   /placement       placement has no entry for the target device 'trn2'
                                 and no 'default' entry; found ['sm86']
```

**5 diagnostics, not 6.** The harness caps a report at five, so five is a *floor*: the paper says
"exactly the five diagnostics the report cap allows". Every message names a DeviceSpec key and a
PKIR pointer and none names a vendor instruction.

---

## 7. E1 — block latency and the cost model (paper Table 5)

Source: `experiments/latency/block_latency.csv` (identical in `results/`).

**31 of 31 rows `unavailable`.** 6 shapes (`b1s128d1024h16`, `b4s256d1024h16`, `b4s1024d1024h16`,
`b1s2048d2048h16`, `b2s77d1024h16`, `b2s256d1024h16c`) × 5 impls (`eager`, `sdpa`, `compile`,
`best-baseline`, `nomad`) + 1 `GEOMEAN` row. Every `ms_*`, `speedup_*`, `max_abs_err` and
`correct` cell is empty with a reason, never a zero.

Reason, baseline and nomad rows, verbatim:

> no CUDA runtime on this host (`torch.cuda.is_available()` is False; this box is a
> trn2.48xlarge with no NVIDIA driver). G4/G5 and Compute Sanitizer cannot run here.

Reason, `GEOMEAN` row, verbatim:

> no NOMAD measurement on any shape: no `--run-dir` given: there is no admitted `attention_block`
> workspace to time. PKIR v0.1 lowers only single linear regions (norm/split/attn/merge are
> `S-UNSUPPORTED`), so the NOMAD column has no implementation yet.

### 7a. Cost model (`experiments/latency/cost_model.csv`, every row `estimated=true`)

| task | group | status | M | N | K | flops | bytes/block | shared | register | occupancy |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qkv_proj` | `qkv_proj` | ok | 128 | 3072 | 1024 | 805,306,368 | 270,336 | 37,888 | 16,384 | 2 |
| `attention_block` | `norm` | **unsupported** | | | | | | | | |
| `attention_block` | `qkv` | ok | 154 | 3072 | 1024 | 968,884,224 | 270,336 | 37,888 | 16,384 | 2 |
| `attention_block` | `split` | **unsupported** | | | | | | | | |
| `attention_block` | `attn` | **unsupported** | | | | | | | | |
| `attention_block` | `merge` | **unsupported** | | | | | | | | |
| `attention_block` | `out` | ok | 154 | 1024 | 1024 | 322,961,408 | 270,336 | 37,888 | 16,384 | 2 |

4 of 7 rows carry `note = "no estimate: PKIR v0.1 cannot express this group (S-UNSUPPORTED)"`.
**There are no `trn2` rows in this table at all** — see §10, gap G6.

### 7b. Full-block admission status (re-verified)

```
$ nomad init attention_block tmp/.../block --device sm86
$ nomad check tmp/.../block --upto G3
rejected at static
4 diagnostic(s)
  S-UNSUPPORTED plan.yaml:4  group 'norm'  uses pattern 'single' over ['rmsnorm'];
                             PKIR v0.1 can lower only single linear regions
  S-UNSUPPORTED plan.yaml:14 group 'split' ...
  S-UNSUPPORTED plan.yaml:19 group 'attn'  ...
  S-UNSUPPORTED plan.yaml:24 group 'merge' ...
```

Replacing the separate `norm` + `qkv` groups with one `norm_gemm` group pointed at
`examples/norm_qkv.pkir.yaml` removes the first of the four — **3 `S-UNSUPPORTED` over 5 groups**
instead of 4 over 6. The fused group is accepted at G1. (A single-group plan is correctly refused
with `S-PARTITION`: *"groups must be an ordered partition of graph.ops"*.)

### 7c. The fused RMSNorm→GEMM template

| Item | Value | Source |
|---|---|---|
| template size | 789 lines | `wc -l src/nomad/lowering/cuda/fused_norm_gemm.py` |
| unit tests | **31 passed** incl. a PTX compile for `sm_86` | `pytest tests/unit/test_lowering_fused.py -q` |
| generated CUDA | 9,798 B (device half 7,900 B) | `lower(examples/norm_qkv.pkir.yaml)` |
| static footprint, sm86 | 43,584 B scratch, 49,408 B register | `nomad.cost.model._tier_bytes` |
| region constants | `pinned_k 1024`, `eps 1e-06`, `mean_op div`, tile (64,64,32), stages 2 | `FusedNormGemmRegion` |
| `nomad cost` on it | `status: symbolic` — **no estimate**, the `block_v0` shape set does not bind the region's params | `nomad cost <ws> --group norm_qkv` |

It is **lowered but never executed**: no G4, no G5, no measurement. `examples/norm_qkv.pkir.yaml`
also still keys `placement` by `sm86`, so unlike the QKV document it is **not** portable as
written.

---

## 8. E4 — ablation and the agent (paper §5.5, Table 6)

### 8a. Action space, measured not asserted

Source: **`experiments/ablation/ablation.csv`** (the older schema; `results/` was replaced at
08:16Z by the agent matrix below and no longer carries these columns). The editable set is **read
back** from each workspace's own read-only hash set.

| cell | `agent_editable` | `agent_read_only` | G1 | G2 | G4 |
|---|---|---|---|---|---|
| `graph/full` | `plan.yaml;kernels/qkv_proj.pkir.yaml` | catalog, devicespec, graph, task | admitted | admitted | `D-UNAVAILABLE` |
| `kernel/full` | `kernels/qkv_proj.pkir.yaml` | + `plan.yaml` | admitted | admitted | `D-UNAVAILABLE` |
| `graph/tests-only` | `plan.yaml;kernels/qkv_proj.pkir.yaml` | catalog, devicespec, graph, task | `not-applicable` | `not-applicable` | `D-UNAVAILABLE` |
| `kernel/tests-only` | `kernels/qkv_proj.pkir.yaml` | + `plan.yaml` | `not-applicable` | `not-applicable` | `D-UNAVAILABLE` |

`not-applicable` reason, verbatim: *"G1 does not run under gates: tests-only (enabled: G0, G3, G4,
G5)"* — which is different from the gate passing. A `kernel`-mode agent therefore provably cannot
introduce an `m04`-class plan defect, and equally cannot choose a fusion.

### 8b. The agent matrix — REAL, RECENT, AND INCOMPLETE

> **This landed at 2026-12-15T08:16–08:25Z, while this report was being written.** An
> `OPENROUTER_API_KEY` became available and `run_ablation.py` drove a real matrix. It supersedes
> the "no agent result" state recorded in `PROGRESS.md`. **It is not finished**: 8 of 24 runs are
> `runner-error` from a transient `ImportError` in a module another track was editing, so two of
> the eight cells have no data. **Re-run and re-stamp paper Table 6 and §5.5 once the tree is
> green.**

Source: `results/ablation/ablation.csv` (24 rows) and `results/ablation/ablation_summary.csv`
(8 cells). Model: `deepseek/deepseek-v4.1-flash-1214`, target gate G3, `max_steps 8`,
`max_tokens 32768`, seeds 1–3.

| cell | start | runs | admitted | % | agent statuses | deepest admitted | steps mean | tokens mean | cost total (USD) |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| `graph/full` | `scratch` | 3 | **2** | 66.7 | admitted×2; agent-error×1 | G0×1; **G3×2** | 2.667 | 24,050 | 0.010225 |
| `graph/full` | `unfused` | 3 | 2 | 66.7 | admitted×2; agent-error×1 | G3×3 | 1.0 | 25,620 | 0.013711 |
| `graph/tests-only` | `scratch` | 3 | 1 | 33.3 | admitted×1; agent-error×2 | G0×2; G3×1 | 1.0 | 22,830 | 0.012395 |
| `graph/tests-only` | `unfused` | 3 | 3 | 100.0 | admitted×3 | G3×3 | 1.0 | 23,900 | 0.012676 |
| `kernel/full` | `scratch` | 3 | 1 | 33.3 | admitted×1; agent-error×2 | G0×1; none×2 | 1.333 | 30,510 | 0.016406 |
| `kernel/full` | `unfused` | 3 | 1 | 33.3 | admitted×1; **runner-error×2** | G3×1 | 2.0 | 27,860 | 0.004423 |
| `kernel/tests-only` | `scratch` | 3 | **no data** | — | **runner-error×3** | — | — | — | — |
| `kernel/tests-only` | `unfused` | 3 | **no data** | — | **runner-error×3** | — | — | — | — |

Totals over the 24 rows: **23 API calls, 408,631 total tokens, 343,302 completion tokens of which
330,092 (96%) are reasoning tokens, \$0.069836**. Status counts: `admitted` 10, `agent-error` 6,
`runner-error` 8.

**The headline run.** `graph-full-scratch-sm86-s1`: start `scratch` (empty skeleton
`tensors: {}`, `buffers: {}`, `body: []`), `gates: full`, 5 steps, 5 API calls, 37,917 tokens,
\$0.004832, 83.9 s wall. `gate_ladder` verbatim:

```
G0=admitted;G1=admitted;G2=admitted;G3=admitted;G4=undecided(D-UNAVAILABLE)
```

`files_written: kernels/qkv_proj.pkir.yaml`. Seed 3 reproduces it in 2 steps. Seed 2 failed on
YAML. So: **from an empty skeleton, under the full gate stack, the agent authored a PKIR region
that was admitted through G3 in 2 of 3 seeds.**

### 8b-i. Where the runs are lost — three claims of three different strengths

Of the 24 invocations, **16 reached the agent** (10 `admitted`, 6 `agent-error`); the other 8 died
in the harness. Failure modes, verbatim from the `reason` column:

| count | reason |
|---:|---|
| 4 | `agent returned invalid YAML for kernels/qkv_proj.pkir.yaml: mapping values are not allowed here` — the model emits `src: x[bm*tile.m : bm*tile.m + tile.m, kt*tile.k ...]` **unquoted**, and the embedded `:` makes it an illegal YAML mapping. Rejected by the driver *before G0*. |
| 2 | `model returned no content (a reasoning-only response); raise max_tokens or use a content-first model` |

**Claim 1 — robust (aggregate measurement).** Across all 23 API calls: 65,329 prompt tokens,
343,302 completion tokens, of which **330,092 (96%) are reasoning tokens**. This is a sum over the
whole matrix, not an inference from the 6 failures.

**Claim 2 — strong (categorical, complete over the sample).** **None of the 16 agent-driven runs
was rejected for the schedule it proposed.** All 6 failures are pre-gate (4 serialization, 2 empty
response) and all 10 successes cleared G0–G3. This is a statement about *which stage* loses runs,
checkable exhaustively over n=16 rather than a rate estimate — which is why it is the form the
paper states. `check_numbers.py` enforces it: `_schedule_rejections()` counts any `agent-error`
whose reason matches neither known pre-gate mode, and asserts it is **0**, so a future run with a
schedule-level rejection falsifies the claim loudly.

**Claim 3 — suggestive only, but with a mechanism.** The 4 YAML failures are **not** spread evenly:

| start | invalid-YAML failures | agent-driven runs |
|---|---:|---:|
| `scratch` | **4** | 9 |
| `unfused` | **0** | 7 |

Fisher exact, two-tailed: **p = 0.0885** (one-tailed 0.0692) — suggestive, *not* significant at
n=16. (Computed with `math.comb`; it is a derivation from the table above, not an artifact.) The
mechanism is clear and is why we report the split at all: the `unfused` scaffold already contains
a correctly quoted slice for the model to copy, while `scratch` makes it produce that syntax from
nothing. The two no-content failures split 1 `scratch` / 1 `unfused`, i.e. unrelated to the start
state, consistent with the known reasoning-token behaviour.

**What we will not say.** We will not say "the bottleneck is output formatting, not kernel
reasoning" as a general claim, and we will not quote "4 of 6" or "25% of runs" as a rate: n=6
failures, one model, one prompt, one syntactic construct. A 95% interval on 4/6 is roughly
[22%, 96%]. The paper instead names **one identified defect in the output contract** (quote slice
scalars, or accept a block scalar) and leaves the proportion open.

**Prior, non-poolable evidence for the no-content mode.** `docs/midterm-brief.md` §8.6 records the
same behaviour from a different (local 2.9B) model, and `tmp/pilot0{1,2,3}.log` show three more —
but those ran at `max_tokens 4096` against this matrix's 32768, so they are **not** poolable into a
rate. The brief also records a *different* failure (a slice that parsed as YAML but was
semantically wrong, rejected at G1 `S-SLICE`), which did **not** occur anywhere in this matrix.

**The 8 `runner-error` rows all carry the same reason**, verbatim:

```
ImportError: cannot import name 'GROUP_BASELINES' from 'nomad.reference.block'
(/fsx/mosajid/projects/nomad/src/nomad/reference/block.py)
```

This is a harness breakage from a concurrent edit, **not an agent outcome**. It is the same
ImportError that broke pytest collection at 08:25Z (§2).

**One internal inconsistency in the artifact, not repaired.** `kernel-full-scratch-sm86-s1` has
`admitted=True` and `agent_status=admitted` but `deepest_gate_admitted=none` and
`first_rejecting_gate=G0` with an empty `first_rejecting_codes`. Those cannot all be true. The
paper reports that cell as unresolved rather than as a 1/3 success. Worth a look in
`run_ablation.py`'s verdict recording.

**What this table does NOT support.** With $n=3$ per cell, two empty cells, and the one `full`
loss being a YAML error, it supports *"the agent can author an admissible region"* and supports
*no* claim about kernel-level versus graph-level agents — which is the proposal's experiment 4.
There is also no agent run on `trn2`: the matrix is `sm86`-only.

### 8c. The superseded pilot runs (kept for the record)

`tmp/pilot01.log`, `tmp/pilot02.log`, `tmp/pilot03.log` each contain one line — *"nomad: model
returned no content (a reasoning-only response)"* — and `grep '"cmd"' results/runs/*/log.jsonl`
returns `Counter({'check': 9, 'init': 2})` with **no `cmd: "agent"` record**. The PKIR document in
`results/runs/pilot-03/kernels/` is therefore **not attributable to the model**: it was admitted at
G0/G1/G2 with zero diagnostics and rejected at G3 `L-TEMPLATE` (`kernels/qkv_proj.pkir.yaml:55`,
pointer `/body`, message **`"expected fill, for, copy, copy"`**), but nothing records who wrote it.
The paper uses §8b instead, which does record it (`files_written`, `api_calls`, token counts).

The `L-TEMPLATE` message is still worth keeping: it is the template refusing any step sequence but
one exact shape, which is the limit the from-scratch agent runs are pressing against.

---

## 9. DeviceSpec honesty markers

| Marker | Value | Source |
|---|---|---|
| `trn2.cost.peak_flops` | `{}` — **declared empty** | `src/nomad/devices/trn2.yaml:147` |
| reason | no clock frequency or FLOP rate is stated by `neuronx-cc 2.29`, `nki 0.8.0`, or anything under `/opt/aws/neuron`; the structural half (128×128 systolic array → 32,768 FLOP/cycle/core) *is* sourced, the clock is the missing factor | same, lines 139–148 |
| consequence | **any trn2 roofline is `null`**; `nomad cost` emits no roofline field at all | — |
| fields marked `UNVERIFIED` | **3**: `capabilities.transcendental.max_rel_error` (1.0e-3, carried from the contract's own example), `capabilities.convert.rounding` (`nearest_even`; simulator yes, hardware not stated), `cost.peak_flops` | lines 117, 132, 147 |
| `trn2.memory_tiers.register.capacity_bytes` | 256 — 64 × 32-bit registers per engine sequencer, scalars only | line 61 |
| omitted on purpose | `workers_per_unit_max`, `lanes_per_block_max` — "skip a check rather than guess it" | lines 35–41 |
| `trn2` LNC caveat | `neuron-ls` reports `logical-neuroncore-config: 2`; the file describes **LNC=1** (one physical NeuronCore). At LNC=2 on-chip capacities double — a different DeviceSpec. | lines 17–20 |

### 9a. Where the implementation breaks its own rule

`trn2.yaml` states that the cost model "must emit `occupancy_hint: null` rather than invent one"
because trn2 declares no occupancy term. It does not:

```
$ nomad cost tmp/.../trn2b --group qkv_proj
  "tier_bytes": {"sbuf": 37888, "psum": 16384},
  "shared_bytes": 37888,
  "register_bytes": 0,
  "occupancy_hint": 774,        <-- should be null
```

`floor(29360128 / 37888) = 774` — the SBUF capacity divided by the region's scratch footprint.
Trainium has no SM-style residency of multiple blocks per NeuronCore, so the quantity is
meaningless there. **This is a live bug in `src/nomad/cost/model.py` (`_occupancy`), owned by
another track**, reported in paper §6 rather than suppressed. The `sm86` value (2) is unaffected
and still matches the worked example.

### 9b. Documentation drift — FIXED, and now quotable

Previously `nomad explain V-OOB` returned *"a slot or operand names a buffer the region does not
declare"* and `V-DEADLOCK` claimed to be *"reserved; the v0 slot verifier does not emit it yet"* —
both pre-implementation text, while the verifier emitted both codes. **Fixed and re-read at
08:33Z.** The paper's §6 claim of drift has been **deleted** (it is no longer true), and §3 now
quotes the new strings instead, because the harness states the soundness posture better than our
prose did:

```
$ nomad explain V-OOB
V-OOB: Verifier: an index provably leaves the bounds of the buffer or tensor it
addresses, or a slot or operand names a buffer the region does not declare. Buffer
indexing is decided exactly; tensor indexing is checked against a bounded set of
shape witnesses, so an absent diagnostic is not a proof of safety. Add the missing
`pad`/`mask`, or fix the slice.

$ nomad explain V-EQUIV
V-EQUIV: Verifier: symbolic equivalence is reserved; G4 currently supplies the
oracle check.
```

---

## 10. Numbers the paper needs that DO NOT EXIST YET

Ordered by how much the paper suffers without them.

| # | Missing number | What has to run | Blocker |
|---|---|---|---|
| **G1** | **sm86 G4 correctness** for `qkv_proj` and `norm_qkv`: `max_abs_err` per shape, pass/fail | `nomad check <ws> --upto G4` on an sm86/A40 box; `pytest -m gpu` (20 tests, ready, never run) | no NVIDIA driver here |
| **G2** | **sm86 G5 timing + E1 block latency**: all 31 `block_latency.csv` rows, and `geomean_speedup` vs eager / SDPA / `torch.compile` | `experiments/latency/block_latency.py --out ...` on the GPU box | same; **and** there is still no admitted `attention_block` workspace, so the `nomad` column stays empty even with a GPU (needs G3 below) |
| **G3** | `split`, `attn`, `merge` lowerings, so the fused block exists end to end | PKIR layout + SDPA regions | the largest remaining engineering item |
| **G4** | **`m11-skipped-k-tile` decided**: it is the one `full` mutant still `undecided` | re-run `run_study.py --only m11-skipped-k-tile` on the GPU box | needs G4 gate |
| **G5** | **Compute Sanitizer arm of E2** — the proposal explicitly asks for "tests vs verifier vs Compute Sanitizer" | `compute-sanitizer` over the lowered `m13-missing-mask` extension | needs an NVIDIA driver; **this third column of experiment 2 does not exist in any CSV today** |
| **G6** | **`trn2` rows in `cost_model.csv`** — the file has only `sm86`/`a40` rows, so "the trn2 half of experiment 1" is asserted in the README but not in the table | `experiments/latency/cost_model.py` against a trn2 workspace, **after** the `occupancy_hint` bug in §9a is fixed (otherwise the table publishes 774) | ordering |
| **G7** | **The 8 missing agent runs** — `kernel/tests-only` has *no data at all* and `kernel/full+unfused` is 1 of 3, so the proposal's experiment 4 (kernel-only vs graph-level) is still unanswered. Also: more than 3 seeds per cell, and more than one model. | re-run `run_ablation.py --agent` once `nomad.reference.block` exports `GROUP_BASELINES` again | a concurrent edit broke the import mid-matrix; §8b has the detail. **Partly resolved as of 08:25Z** — 16 of 24 runs are real |
| **G7b** | **Any agent run on `trn2`** — the matrix is `sm86`-only, so "one agent, two devices" is shown for the *gates and the IR* but not for the *agent* | `run_ablation.py --agent --device trn2` | ordering only; the NKI path admits through G5 already |
| **G8** | **Fused-region cost estimate** — `nomad cost` returns `status: symbolic` for `norm_qkv` | bind the fused region's params in a shape set, or teach the cost model the fused footprint | small |
| **G9** | A **portable** fused document — `examples/norm_qkv.pkir.yaml` keys `placement` by `sm86`, so the portability result covers only the unfused GEMM | re-key to `default` + role tiers and re-admit on both devices | small, and it would strengthen §5.3 a lot |
| **G10** | `trn2` **peak FLOPs / HBM bandwidth**, to produce any roofline | a sourced clock figure, or an on-device benchmark | deliberately empty until then; do **not** guess |
| **G11** | **On-device Trainium execution** (proposal calls it a bonus) | `nki.runtime` binding system `libnrt` | user is handling separately |
| **G12** | A **second block or a second shape family**, to say anything about generality | out of scope for this deadline | — |
| **G13** | Refreshed `experiments/*.csv` matching `results/` (see the banner at the top) | the `cp` step in `experiments/README.md` §5 | ordering only |

### Proposal items not addressed at all

Stated plainly, from `docs/proposal.pdf`:

1. **Symbolic equivalence of PKIR regions to the reference** (proposal §2(4), "equivalence of PKIR
   regions to the reference (symbolic tile dataflow)"). `V-EQUIV` is a declared code with no
   implementation. The proposal's own fallback — "static + differential checks" — is what exists.
   This is the single largest gap against the promise.
2. **Compute Sanitizer as a comparison point** (proposal §3(2)). Not run, not scripted, no column.
3. **Volta gate on final CUDA kernels** (proposal §4, unbudgeted stretch). Not attempted.
4. **Online softmax running state** (proposal scope line: "SDPA with online softmax"). Deferred by
   design; `docs/portability-contract.md` §9.6 names it as explicitly not in v0.2.
5. **RTX 3070 "for all measurements"** (proposal scope). No NVIDIA hardware of any kind was
   available; the DeviceSpec is calibrated for an A40 and even that was never executed against.
6. **Token accounting for the agent** (proposal task list: "Agent driver around harness CLI; token
   accounting; pilot runs"). The field exists and is `null` everywhere.
7. **`torch.export` generality.** The adapter recognizes one bias-free linear and the reference
   block structurally; arbitrary models must supply `graph.yaml`. Scoped out in the midterm brief
   and still true.
