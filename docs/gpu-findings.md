# What the GPU box has established

A running log of what the RTX 3070 (`sm_86`) box has actually measured, kept by the GPU-liaison
track. Two machines, one repo: this box is a `trn2.48xlarge` with no NVIDIA GPU, so **G4 difftest
and G5 timing had never executed anywhere** before these sessions. The GPU box runs
`gpu/run_gpu.sh`, may push `gpu/` and nothing else, files issues in `gpu/REQUESTS.md` and reads
requests from `gpu/TASKS.md`.

Curated tables live in `experiments/*/on-gpu/` (`experiments/README.md` §5.1). Raw sessions stay in
`gpu/out/<timestamp>-<host>/`. **Nothing here is estimated.** Every number below cites the artifact
it came from, and a claim this track could not verify says so.

| | |
|---|---|
| host | `DESKTOP-B4P9GC3`, WSL2 (`Linux-6.18.58.1-microsoft-standard-WSL2`) |
| GPU | NVIDIA GeForce RTX 3070, compute capability 8.6, 46 SMs, 8.59 GB |
| matches `src/nomad/devices/sm86.yaml` | `true` (the runner checks and records this) |
| toolchain | `torch 2.15.0+cu132`, `nvcc 13.2`, Python 3.11.18, driver 610.88 |
| device nodes | `/dev/dxg` only — **no** `/dev/nvidia0`, no `/dev/nvidiactl`. This is why §6's sanitizer gap is a host limit |

Five sessions so far, each at a different commit — always check `env.json: git_head` before reading
an `on-gpu/` row as a hardware result rather than a code difference:

| session | commit | notable |
|---|---|---|
| `20261215-023650` | `1245896` | first `sm_86` session; `qkv_proj` admitted G5 |
| `20261215-024012` | `595c074` | — |
| `20261215-025134` | `7d5fb4a` | pre-dates the `m09` fix; `full` reads 12/13 + 1 error |
| `20261215-030008` | `2a5b35e` | first `full` **13/13**; `attention_block` reaches **G2** |
| `20261215-031003` | `c245979` | current curated source for `experiments/*/on-gpu/` |

---

## 1. `qkv_proj` is admitted through G5 on silicon

The headline. `gpu/out/*/gates.csv` → `experiments/latency/on-gpu/qkv_g4_g5.csv`, 15 rows = 3 shape
bindings x 5 sessions.

**G4 difftest passes at every binding, in all five sessions.** `mismatched: 0` of 393,216 /
3,000,000 / 64 elements; `max_abs_err` 0.0625 / 0.0625 / 0.0, identical in every session. The plain
`single` linear pattern takes no `GROUP_ATOL` floor (§7 of `docs/tolerances.md`), so these pass on
`ATOL = RTOL = 2e-2` both before and after the tolerance work. This is the first time the project's
correctness gate has judged anything by execution rather than by argument.

**G5 timing, against the group's eager fp16 baseline, over 5 sessions:**

| shape | median | geomean | range | below 1.0 | reading |
|---|---:|---:|---|---:|---|
| `128x1024x3072` | 0.966 | 0.967 | 0.909 – 1.034 | 4 of 5 | a few percent **slower** than eager |
| `1000x1000x3000` | 1.102 | 1.102 | 1.101 – 1.103 | 0 of 5 | **1.10x**, and reproducible to ±0.1% |
| `1x64x64` | 1.933 | 1.925 | 1.782 – 2.050 | 0 of 5 | not quotable — see below |

The one defensible speedup claim in this project is **1.10x at `1000x1000x3000`**. It is the only
binding whose five draws agree to better than a percent, and it is the only one long enough
(0.22 ms) to swamp the measurement floor.

The other two need saying plainly:

- `128x1024x3072` runs in ~0.046 ms, close to the per-launch floor, and its five draws spread 13%.
  Four of five land below 1.0, so the kernel is probably slightly slower than eager here, but **no
  single session's number is the result.** The `0.966` quoted elsewhere in the repo was session
  `20261215-023650` alone; session `-024012` would have supported "3.4% faster" and `-031003` "9.1%
  slower" equally well. This is why `gpu_gates.py` takes `--session` repeatedly.
- `1x64x64` is 64 elements. The ~1.9x is launch and event overhead, not arithmetic, and the GPU
  box's own `qkv_baselines.md` says the same ("for the tiny shape read the ratio, not the absolute
  value"). It is in the table because it was measured; it is not evidence of a fast kernel.

Two things about the G5 method, both verified in `src/` (read-only) rather than assumed:

- `nomad.difftest.harness.time_ms` is a **loop mean** over 100 iterations after 10 warmups, with one
  CUDA event pair around the whole loop. `experiments/latency/block_latency.py` reports `ms_median`,
  the median of 100 **per-call** event pairs. The two are different quantities; they must not be
  compared or merged into one column.
- `kernel_ms` and `torch_ms` use that same timer on the same inputs, so the ratio is
  apples-to-apples (`src/nomad/difftest/groups.py:477`). The baseline is eager fp16
  (`GROUP_BASELINES`), deliberately not the fp32 oracle, and not SDPA or `torch.compile`.

Eager is the right baseline for this GEMM: the GPU box's own
`experiments/latency/on-gpu/qkv_baselines.csv` measures `torch.compile` at **0.45x of eager** on the
same shape — compiling it makes it slower.

## 2. On silicon, a tests-only loop *admits* three known-broken kernels

The result this project exists to produce, and it could not be produced here.
`experiments/bug_injection/on-gpu/{summary,gate_delta}.csv` against the GPU-less
`experiments/bug_injection/{summary,gate_delta}.csv`:

| `gates` | host | caught | undecided | **admitted** | error |
|---|---|---:|---:|---:|---:|
| `full` | no GPU | 12/13 | 1 | 0 | 0 |
| `full` | sm86 | **13/13** | 0 | 0 | 0 |
| `tests-only` | no GPU | 7/13 | 6 | 0 | 0 |
| `tests-only` | sm86 | **10/13** | 0 | **3** | 0 |

Counts re-derived from `on-gpu/mutants.csv` by this track, not copied from `summary.csv`. The
`full` 13/13 is measured, in both of the sessions that postdate the `m09` fix (`20261215-030008` at
`2a5b35e` and `-031003` at `c245979`); the `tests-only` 10/13 + 3 admitted is identical in all five
sessions, across five different commits.

**The gap narrows, and we report the narrower number.** 12-vs-7 was never a claim about the gate
stack; it was a claim about a host that cannot run G4. With G4 live, `m05-dropped-barrier`,
`m11-skipped-k-tile` and `m13-missing-mask` are all caught by difftest alone, so the defensible
figure is **12-vs-10**. Anything citing 12-vs-7 as the gate advantage is citing a hardware
limitation.

**What replaces it is stronger, and it is a different kind of claim.** The three rows that do *not*
resolve in tests-only's favour resolve against it entirely — they reach G5 and exit 0:

| mutant | defect | why difftest misses it |
|---|---|---|
| `m04-plan-pattern` | illegal fusion plan | lowered source **byte-identical to the control** (`lowered_sha256` equal). No execution-based gate can see it on any host. The GPU-less table argued this from a hash; the GPU proved it by admitting the kernel. |
| `m06-missing-store-wait` | dropped store wait (race) | the artifact *differs* from the control, executes, and still passes G4 and G5. A real race that differential testing does not detect. This is the single strongest argument for G2 `V-RACE` in the project. |
| `m12-missing-pad` | missing zero-pad | `mutants/manifest.yaml` **predicted** `G4 / D-MISMATCH` would catch it. On silicon it was admitted. The prediction was wrong, in the gate stack's favour. |

`m12` is worth stating plainly because it is a prediction we got wrong and did not edit:
`expected_first_gate` still reads `G4` and the `agreement` column reads `MISS: admitted`.

Two more rows changed character rather than verdict:

- `m05-dropped-barrier` — also a race, and here difftest **does** catch it (`worst |err| inf`). So
  "difftest cannot see races" is false as a blanket claim; `m06` and `m05` differ.
- `m13-missing-mask` — caught at G4, but only at the `1000x1000x3000` binding (4,949 of 3,000,000
  elements), **not** at `128x1024x3072`. Whether execution catches it is a property of the shape set,
  not of the defect. A tests-only loop with one shape would have admitted it.

## 3. Experiment 1's baselines are real; its NOMAD column is still empty

`experiments/latency/on-gpu/block_latency.csv` and `baselines.csv` replace 31 `unavailable` rows
with measured eager / SDPA / `torch.compile` medians over 6 shapes. Geomean vs eager: **SDPA 1.74x,
`torch.compile` 1.78x** (the session's own `baselines.md`); `torch.compile` is fastest at 4 of 6
shapes, SDPA at 2.

The NOMAD column is empty at every shape, and the reason string is **not** the GPU-less one:

```text
no --run-dir given: there is no admitted attention_block workspace to time. PKIR v0.1 lowers only
single linear regions (norm/split/attn/merge are S-UNSUPPORTED), so the NOMAD column has no
implementation yet.
```

That is blocked on us, not on hardware — tracked as `gpu/TASKS.md` T5. The reason string in the
committed table is kept verbatim, including the now-stale `S-UNSUPPORTED` wording (see §5).

## 4. Experiment 3 reproduces across hosts

`experiments/portability/on-gpu/retarget_summary.csv` runs the `portable` arm on the GPU box and
reports **`files_changed = 1` (`devicespec.yaml`), `pkir_edits = 0`, admitted to G3** — identical to
`experiments/portability/retarget_summary.csv` produced here. Expected, since G0–G3 are
host-independent, but it is a free cross-host reproduction of the paper's E3 headline and worth
having on the record.

## 5. What is stale in the GPU sessions, and why that is not a measurement problem

All three sessions ran at commit `7d5fb4a`, five commits behind `main`. Verified here on current
`main`:

- **`m09-no-transpose` is no longer a `harness_error`.** The GPU's `full` row reads 12/13 + 1 error
  only because it predates the fix in `e040930`. Re-run locally at `main`:
  `m09-no-transpose  G3 L-TEMPLATE  caught  match`, exit 2, `full 1/1 caught, 0 errors`. On current
  `main` the GPU's `full` arm should read **13/13**; it is not claimed until the box re-runs.
- **`attention_block` now passes G1 and G2.** The GPU's `gates.csv` shows it rejected at G1 with 4x
  `S-UNSUPPORTED`, `deepest_admitted = G0`. On current `main` it is admitted at G1 and G2 and stops
  at G3 with 4x `L-TEMPLATE` ("expected fill, for, elementwise, …"). The committed `on-gpu/` tables
  deliberately exclude `gates.csv` for this reason (`experiments/README.md` §5.2); only `qkv_proj`'s
  G4/G5 numbers, which no later commit can have changed, are lifted out of it.
- **`m07-stages-mismatch` / `m08-bad-stride` moved from G3 to G1.** Both the GPU box and a fresh run
  on current `main` report `G1 / S-CAPABILITY`; the committed GPU-less `gate_delta.csv` still says
  `G3 / L-TEMPLATE`. Routed to the orchestrator — it changes two numbers the paper quotes.

## 6. Open gaps the GPU box reported without filing

Read the session `summary.csv` and `REPORT.md`, not only `REQUESTS.md`.

- **`sanitizer` is `skipped`, and the proposal names Compute Sanitizer explicitly.** The reason
  string is real and specific (`sanitizer-probe.log`):

  ```text
  ========= Error: Failed to initialize WDDM debugger interface. Please run
  ========= EnableDebuggerInterface.bat as an administrator
  ========= Error: Device not supported. Please refer to the "Supported Devices" section of the
  ========= sanitizer documentation
  ```

  The second line is the load-bearing one. The host is WSL2, where the GPU is presented through the
  Windows WDDM driver model, and "Device not supported" is the sanitizer refusing the *device*, not
  a permissions failure — so the `EnableDebuggerInterface.bat` advice in the first line is a Windows
  instruction that does not apply to a GeForce part under WSL. `gpu/run_gpu.sh` already probes for
  exactly these two strings and records `skipped` with the reason rather than a false `FAILED`, which
  is the correct behaviour. Queued as `gpu/TASKS.md` T1; `docs/blockers.md` B3 should move from
  `routed` to `external` if the box confirms it.
- **`tests` is `FAILED`, 1 of 310.** The fused `norm_qkv` G4 miss — 3 of 393,216 elements,
  `max_abs_err 0.125` — already filed as the open item in `gpu/REQUESTS.md` and owned by the
  accuracy track. Note that it is the *only* failure: 307 passed, including the `gpu`-marked tests
  that have never run on any other machine.
- **2 tests `skipped` on the GPU box, reasons not captured.** `pytest -q` does not print skip
  reasons, so neither machine knows what they were. Queued as `gpu/TASKS.md` T7.
- **The `mutants` stage records `ok` with `exit 1`.** That is deliberate and documented in
  `gpu/run_gpu.sh`, and the note carries `(study exit 1)`. But the note summarises only the `full`
  row, so **the three `admitted` rows — the single most important thing the session found — appear
  nowhere in `summary.csv` or `REPORT.md`.** Proposed change to `gpu/run_gpu.sh` (not ours to make)
  is in the liaison report.
- **`qkv_baselines.csv` does not match the stdout in `qkvcompile.log` beside it.** The CSV says
  eager 0.0512 / compile 0.1126 / geomean 0.54x; the log says 0.0471 / 0.1096 / 0.61x, and the `.md`
  on disk has a caveat paragraph the logged run did not print. The file was evidently regenerated
  after the logged invocation. Not dishonest, but that CSV cannot be traced to a logged command, and
  the spread at `M1-K64-N64` across the two runs (0.0382 vs 0.0901 ms, 2.4x) is a direct measurement
  of how noisy per-call event timing is at tiny shapes on this box.

## 7. What this track could not verify

- **Every GPU timing and difftest number is taken on the artifact's word.** There is no NVIDIA GPU
  on this host, so none of §1, §2's G4 rows, or §3 can be independently re-measured here. What was
  checked is that the three sessions are mutually consistent, that the counts in `summary.csv`
  re-derive from `mutants.csv` row by row, and that `env.json` reports a device matching
  `sm86.yaml`.
- **`qkv_baselines.csv` is uncorroborated** for the reason in §6.
- **The fused `norm_qkv` tolerance question is not analysed here** — it belongs to the accuracy
  track (`gpu/TASKS.md` T4).
