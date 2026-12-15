# NOMAD — artifact and reproduction guide

This file tells a reader who has never seen the repository how to reproduce every claim the paper
makes — **or exactly why they cannot**. NOMAD's whole contribution is refusing to admit kernels that
merely look correct, so an artifact that overstated its own reproducibility would refute the paper.
Where a number cannot be reproduced on your hardware, the reason is named here and the harness
itself returns an explicit `unavailable` / `undecided` verdict rather than a plausible-looking
value.

**Scope of this file.** It covers *how to run things and what you will get*. It is not the paper's
number ledger: that is [`report/README.md`](report/README.md) (re-measured table, `UNCHECKABLE`
list, route notes) and [`docs/results-tables.md`](docs/results-tables.md) (every paper number beside
its artifact). The per-experiment column semantics are in
[`experiments/README.md`](experiments/README.md). Blockers B1–B13 are in
[`docs/blockers.md`](docs/blockers.md). None of that is restated here.

**Which ledger to trust when two disagree.** `report/README.md` is the current one.
`docs/results-tables.md` is pinned to an 08:00Z snapshot and is **stale in one load-bearing way**:
it lists symbolic equivalence (proposal §2(4)) as "the single largest gap" with `V-EQUIV` "declared
but never emitted". That is no longer true — `src/nomad/verifier/equiv.py` is 2,088 lines,
`harness/check.py` calls `equivalence_report()` inside G2, the code count is **27** not 25, and the
gate fires in every run in §4.2 below. `PROGRESS.md` is the freshest statement of project state.

**Every command in this file was executed before it was written down**, on the host described as
Host A below, on 2026-12-15. Commands that could not be executed here are marked
**`NOT RUN HERE`** with the reason, and the output they would produce is *not* invented.

---

## 1. Three hardware situations, not one

This project's measurements come from three different kinds of box, and a claim is reproducible on
one of them and not on the others. Decide which you have before reading the claim tables.

| | **CPU-only** | **NVIDIA (sm86)** | **Trainium (trn2)** |
|---|---|---|---|
| example | CI runner, laptop, this node ignoring its devices | RTX 3070, WSL2 — "Host B" | `trn2.48xlarge` — "Host A", this node |
| G0 parse, G1 static, G2 verify | yes | yes | yes |
| G3 lower → CUDA `.cu` | yes (`nvcc` optional, adds `.ptx`) | yes | yes |
| G3 lower → NKI `.py` + `.neff` | no (`nki` not installed) | no | yes |
| **G4 difftest, CUDA** | **no — `D-UNAVAILABLE`** | **yes** | **no — `D-UNAVAILABLE`** |
| **G5 timing, CUDA** | **no** | **yes** | **no** |
| **G4/G5, NKI** | no | no | **yes, on silicon** |
| Compute Sanitizer | no (no device) | **no — see §4.2, B3** | no (no device) |

**Host A — this node, where everything except the CUDA numbers was measured.** A
`trn2.48xlarge` with 16 real Trainium devices (`/dev/neuron0` … `/dev/neuron15`) and **no NVIDIA
GPU at all**. `nvcc` 13.2.86 *is* installed, so G3 emits PTX; `nvidia-smi` and `compute-sanitizer`
are also on `PATH`, which is misleading — there is no driver behind them:

```console
$ ls /dev/nvidia*
ls: cannot access '/dev/nvidia*': No such file or directory
$ .venv/bin/python -c "import torch; print(torch.cuda.is_available())"
False
$ compute-sanitizer --tool memcheck .venv/bin/python -c "import torch; torch.zeros(1, device='cuda')"
========= COMPUTE-SANITIZER
Traceback (most recent call last):          # elided
RuntimeError: No CUDA GPUs are available
========= Error: Target application terminated before first instrumented API call
```

**Host B — the CUDA numbers, and they are not from this node.** Every G4/G5 CUDA figure, every
eager / SDPA / `torch.compile` baseline, and every block G4 were produced on a separate
**RTX 3070 under WSL2**. That box runs [`gpu/run_gpu.sh`](gpu/run_gpu.sh) and pushes raw output to
`gpu/out/<session-id>/`; sessions are curated into `experiments/*/on-gpu/` by the copy recipe in
`experiments/README.md` §5.1. Each `on-gpu/` directory carries that session's own `env.json`
(`gpu_name: NVIDIA GeForce RTX 3070`, `compute_capability: 8.6`,
`matches_sm86_devicespec: true`, `git_head`). **You cannot re-run any of it here**, and this file
never presents those rows as something Host A produced.

**`results/` is gitignored; `experiments/` is what you get.** Raw runner output lands in
`results/` and is *not* in the repository. A reader only ever sees the curated copies under
`experiments/` plus the committed GPU sessions under `gpu/out/`. §8 lists every number whose only
provenance is an uncommitted `results/` path.

---

## 2. Quick start

Python is pinned to 3.11 and `uv.lock` is committed. CI runs three commands over the **whole**
repository; run them in this order.

```console
$ uv sync --locked
Resolved 45 packages in 2ms
Checked 42 packages in 49ms          # 0.16 s on an already-synced tree; a cold run pulls torch

$ uv run ruff check . && uv run ruff format --check .
All checks passed!
265 files already formatted            # .py AND .md: ruff formats python blocks inside markdown
                                       # Verified in a clean clone at ba77b36, not just this tree.
                                       # It rises by exactly 3 per GPU session landed (each adds
                                       # REPORT.md, baselines.md, qkv_baselines.md) -- 241 at
                                       # 7b32b46, 265 at ba77b36. The count is not a result;
                                       # `All checks passed!` is. Never treat it as a constant.

$ uv run pytest -m "not gpu and not nki" -q
562 passed, 92 deselected in 211.54s   # BOTH counts rise as tracks land -- see the caution below

$ bash scripts/ci_gate.sh              # all three of the above, exactly as CI runs them
                                      # exit 0, no output: that is what clean looks like
```

All observed on Host A on 2026-12-15. Two caveats about that test line, because it took several
attempts to get a clean one.

**The count moves hour to hour.** Several tracks were landing tests while this artifact was
written: the collected total went 556 → 580 → 581 within half an hour, and the selected count went
464 → 486 → 499. Treat it as "the suite is green", never as a constant. The authoritative check is
`bash scripts/ci_gate.sh` (ruff check + ruff format + pytest, exactly what
`.github/workflows/ci.yml` runs) exiting 0. It drives everything through `uv run`, so it needs
neither conda nor this node. The development copy at `tmp/ci_gate.sh` is scratch, is **not** in the
repository, and writes shared records at fixed paths that two concurrent copies overwrite — if you
have one, trust the exit code of *your* invocation and not those files.

**It was not green in every run we took, and that is worth being specific about.** Over the
half-hour this file was written, the same command returned `32 failed`
(`tests/unit/test_verifier_equiv.py`), then `2 failed` (`test_graph_open`), then `10 failed` and
`3 failed` (`test_lowering_sdpa`, e.g. `assert 0.125 is None` on `SdpaRegion.scale`), then
`3 failed` (`test_cli`, `test_rewrites`), then `2 failed` (`test_backend_dispatch`) — a different
set each time, each from a different track's in-flight edit to a file under `src/nomad/`. For about
thirty seconds `nomad check` did not run at all
(`AttributeError: 'list' object has no attribute 'params'` from `src/nomad/pkir/static.py`). **If
you clone a commit taken mid-landing you may see any of these.** Check `git log --oneline -5`,
re-run, and treat a failure in a file you did not touch as a tree problem, not a result.

Of the ~580 tests collected, **22 are `gpu`-marked and have never run on this node** (they need
Host B), and the `nki`-marked tests need the Neuron environment:

```console
$ uv run pytest -m gpu --collect-only -q
22/580 tests collected (558 deselected) in 4.17s

$ PATH=/opt/aws/neuron/bin:$PATH .conda/nomad-nki/bin/python -m pytest -m nki -q -rs
66 passed, 4 skipped, 506 deselected, 47 warnings in 25.03s
```

The 4 skips are the on-device tests; they skip in `.conda/nomad-nki` because `nrtpy` lives in
`.conda/nomad-trn-dev`, and the skip message says exactly that. A deselected test is **not** a
passing test and this artifact never counts one as such.

**On this node specifically** (not for an outside reader): `AGENT_RULES.md` fixes the environments
at `.conda/nomad` (CPU) and `.conda/nomad-nki` / `.conda/nomad-trn-dev` (Neuron), scratch at
`./tmp`, and forbids SLURM entirely. `bash tmp/ci_gate.sh` runs exactly what CI runs using
`.conda/nomad` and exits 0 when the tree is green — the faster local path. It is gitignored, which
is why the artifact instructions above send an outside reader to `scripts/ci_gate.sh` instead.

---

## 3. The scripts

Four, all under [`scripts/`](scripts/). They write only under `tmp/` (creating it if a clean
checkout lacks it, since it is gitignored) and make no network call.

| script | what it answers | spends? |
|---|---|---|
| `bash scripts/hw_probe.sh` | which of the three situations am I in, and what will come back `unavailable` | no |
| `bash scripts/repro_cpu.sh` | run every claim that needs no accelerator; PASS / FAIL / **SKIP-with-reason** per claim | no |
| `bash scripts/agent_dryrun.sh` | exercise the agent path with **zero** provider calls | **no — that is its purpose** |
| `bash scripts/ci_gate.sh` | is the tree green by CI's own three commands, run through `uv` | no |

`repro_cpu.sh` takes `--only lint,tests,numbers,e2,e3,cost,block,qkv` and `--list`, keeps per-claim
logs under `tmp/artifact-repro/<stamp>/`, and exits non-zero only if something **failed** — a claim
this box cannot decide is `SKIP` with the reason, never a pass. Observed on Host A:

```console
$ bash scripts/hw_probe.sh
== NVIDIA ==
  /dev/nvidia*               ABSENT
  nvcc                       release 13.2, V13.2.86
  compute-sanitizer          /usr/local/cuda/bin/compute-sanitizer
  torch                      2.15.0+cu132 cuda_build=13.2 available=False
== Trainium / Neuron ==
  /dev/neuron*               16 device node(s)
  neuron-ls                  instance-type trn2.48xlarge
  probe_device(), bare env   unavailable: nki.runtime (the Neuron Runtime binding) is not importab…
  probe_device(), + env.sh   available
== what this box can decide ==
  CUDA G4/G5 (E1, E2 tests-only) NO -- every such row will read D-UNAVAILABLE with a reason
  NKI G4/G5 on silicon       YES
  Compute Sanitizer arm      NO -- needs both the binary and a supported (non-WSL2) device
```

Note the double Neuron probe. The device is unreachable until
`experiments/trn2_device/env.sh` puts the repo-local `libnrt` 2.36.8 ahead of the system 2.34.10
(`docs/blockers.md` B1, gap 3). **Probe once, without that env, and you will conclude there is no
device on a box that has sixteen.**

### 3.1 What to run, by situation

```text
CPU-only   uv sync --locked
           bash scripts/repro_cpu.sh          # E2 'full', E3, cost model, block lowering, G0-G3
           bash scripts/agent_dryrun.sh       # the agent path, no spend
           uv run python report/check_numbers.py              # every paper number, re-derived
           OMITS: every CUDA G4/G5 row (D-UNAVAILABLE), the E2 tests-only verdicts,
                  all of E1's baselines, and the sanitizer arm.

NVIDIA     everything above, plus:
           bash gpu/run_gpu.sh --only env,gates,latency      # E1 + the CUDA G4/G5 headline
           bash gpu/run_gpu.sh --only mutants                # the E2 tests-only arm, decided
           bash gpu/run_gpu.sh --only tests                  # the 22 gpu-marked tests
           bash gpu/run_gpu.sh --only sanitizer              # the proposal's missing third arm
           then curate: experiments/README.md 5.1
           OMITS: everything NKI.

Trainium   everything in the CPU-only block, plus:
           source experiments/trn2_device/env.sh
           $PY experiments/trn2_device/run_device_gates.py --run-dir <ws> --out <dir>
           PATH=/opt/aws/neuron/bin:$PATH .conda/nomad-nki/bin/python -m pytest -m nki -q -rs
           OMITS: everything CUDA, for the same reason the GPU box omits everything NKI.
```

The only commands in that block **not executed while writing this file** are the four
`gpu/run_gpu.sh --only …` lines, for the obvious reason — only `bash gpu/run_gpu.sh --list` was
run, which prints its nine stage names (`env tests gates qkvcompile latency mutants portability
cost sanitizer`) and exits before creating anything. The runner's
GPU-less behaviour is legible in the script itself (every GPU stage takes a
`skip <stage> "<reason>"` branch when `HAS_CUDA != yes`, and `env.json` records
`cuda_unavailable_reason`), and `PROGRESS.md` records the GPU-LIAISON track verifying it on this
box. **This artifact deliberately did not re-run it here**, because doing so would write a session
directory into `gpu/out/` that looks like a GPU session and is not one.

---

## 4. Claim → command → expected output

Columns mean: **HW** = the minimum hardware; **exists?** = whether the result is in the repository
*today*. Nothing below is aspirational — a "no" is a no.

### 4.1 Proposal evaluation (1) — block latency vs eager / `torch.compile` / SDPA

| id | claim | command | expected | HW | exists? |
|---|---|---|---|---|---|
| E1-a | the three PyTorch baselines, 6 shapes, fp16, CUDA-event median of 100 iters | `uv run python experiments/latency/block_latency.py --device cuda --iters 100 --warmup 20 --out <csv>` | 31 rows: **24 `ok`** (4 impls × 6 shapes) and 7 `unavailable` (the NOMAD column + `GEOMEAN`). `b1s128d1024h16`: eager 0.4113 / sdpa 0.23962 / compile 0.2268 ms | **NVIDIA** | **yes** — `experiments/latency/on-gpu/block_latency.csv` |
| E1-b | on a box with no CUDA runtime the same table is 31/31 `unavailable`, never zeros | `uv run python experiments/latency/block_latency.py --out <csv>` | 31 rows, 31 `unavailable`, every `ms_*`/`speedup`/`correct` cell empty, each row carrying *"no CUDA runtime on this host (`torch.cuda.is_available()` is False; this box is a trn2.48xlarge with no NVIDIA driver)"*. **Exit 1 by design** — the runner refuses to call a table with no usable row a success | any | **yes**, and it re-ran **byte-identical** to `experiments/latency/block_latency.csv` here |
| E1-c | **the NOMAD column is empty on both hosts, for two different reasons** | — | GPU-less: no CUDA runtime. On the GPU: *"no `--run-dir` given: there is no admitted `attention_block` workspace to time"* | — | **yes**, and both strings are carried verbatim |
| E1-d | the block's G4 **ran on real hardware and rejected** | read `gpu/out/20261215-041509-DESKTOP-B4P9GC3/blk/diagnostics/latest.json`, and `gpu/out/20261215-050410-DESKTOP-B4P9GC3/blk{1024,256}/` | `rejected` at `difftest`: `D-MISMATCH` *"2x16x77x64x2x2: 153435 of 157696 elements differ; worst \|err\| 4.048 at (0, 15, 46, 15)"*, plus `D-CRASH` *"this kernel was lowered for head_dim == 64, got 32"*. The `050410` pair repeats it with the §4.1 pinning edits applied at **both** `block_v0` bindings: identical mismatch, and `D-CRASH assume violated: D == 1024` / `D == 256` — one document cannot serve both | **NVIDIA** | **yes** |
| E1-e | the block does lower end to end — which is **not** the same as being correct | `scripts/repro_cpu.sh --only block` | as scaffolded: rejected at G2, one `V-EQUIV` on `kernels/norm.pkir.yaml`, **0** regions lowered. After two pinning edits (`assume: D == 1024` + divisor `1024.0`): `admitted at lower`, **6/6** regions emit `.cu`/`.ptx` | any | **yes** |
| E1-f | the trn2 half is an analytic cost model, not a measurement | `uv run python experiments/latency/cost_model.py --out <csv>` | 7 rows, 3 with an estimate, every row `estimated=True`; the four block regions carry *"no estimate: PKIR v0.1 cannot express this group"* | any | yes, **but see §9** |
| E1-g | `qkv_proj` (not the block) does have real G4+G5 on sm86 | read `experiments/latency/on-gpu/qkv_g4_g5.csv` | 33 rows = 11 sessions × 3 shapes, all `g4_ok=True`, `mismatched=0`; speedup 0.909–1.034 at `128x1024x3072` (straddles 1.0) and 1.101–1.109 at `1000x1000x3000` | **NVIDIA** | **yes** |
| E1-h | `qkv_proj` G4+G5 **on Trainium silicon** | `source experiments/trn2_device/env.sh && $PY experiments/trn2_device/run_device_gates.py --run-dir <ws> --out <dir>` | G0–G5 all `admitted`, `execution=device`; G4 0 mismatched of 393,216 / 3,000,000 / 64; G5 9.09 / 73.26 / 0.024 ms, `source: nrtpy-device-benchmark`, `speedup: null` | **Trainium** | **yes** — `experiments/trn2_device/` |

Observed for E1-e and E1-h on Host A (E1-h re-run into `tmp/`, never over the committed copy):

```console
$ bash scripts/repro_cpu.sh --only block
block    PASS  as scaffolded: rejected (V-EQUIV), 0 regions lowered; after the two pinning
               edits: admitted at lower, 6/6 regions emit .cu

$ $PY experiments/trn2_device/run_device_gates.py --run-dir tmp/.../trn2ws --out tmp/.../trn2
device available: True
G4: exit=0 verdict=admitted stopped_at=difftest execution=device codes=-
G5: exit=0 verdict=admitted stopped_at=timing   execution=device codes=-
# g4_difftest.csv is BYTE-IDENTICAL to the committed experiments/trn2_device/g4_difftest.csv
```

**What evaluation (1) does not have.** There is no NOMAD latency number for the fused attention
block on any host, and the reason is a *measured failure*, not an unrun gate: the block lowers, its
first G4 ran on real hardware, and it **rejected** — `attn` is wrong in 153,435 of 157,696 elements
(97.3%) at `B=2,H=16,S=77,head_dim=64`. G0–G3 all admitted that kernel. Three of the six regions
additionally have no reference in `nomad.reference.block`, so they are `D-CRASH`, not a pass.
A reader should expect the NOMAD column of Table 5 to be empty and should **not** read the empty
cells as zeros or as a regression.

### 4.2 Proposal evaluation (2) — the gate study / bug-injection suite

13 mutants + an unmutated control, manifest-driven, with `expected_first_gate` written **before**
the run and never edited to match the outcome (`mutants/manifest.yaml`).

| id | claim | command | expected | HW | exists? |
|---|---|---|---|---|---|
| E2-a | the **`full` arm catches every mutant, and needs no accelerator at all** | `uv run python experiments/bug_injection/run_study.py --out <dir> --workdir <ws>` | `full` **13/13 caught, 0 undecided, 0 admitted** | any | **yes** (re-measured here; **differs from the committed GPU-less CSV — §9**) |
| E2-b | the `tests-only` arm is **undecidable without a GPU**, and decides *against* itself with one | same command | here: `tests-only` 7/13 caught, **6 undecided**, 0 admitted. On Host B: 10/13 caught, 0 undecided, **3 admitted** (`m04`, `m06`, `m12` — known-broken kernels through G5, exit 0) | any / **NVIDIA** | **yes** — `experiments/bug_injection/{,on-gpu/}summary.csv` |
| E2-c | **the proposal's third arm — Compute Sanitizer — does not exist, and cannot** | `bash gpu/run_gpu.sh --only sanitizer` on Host B | `skipped` with the reason. Measured output: *"Failed to initialize WDDM debugger interface"* then *"Device not supported"*, **exit 0** | NVIDIA, **non-WSL2** | **NO — see below** |
| E2-d | one mutant is invisible to *any* execution-based gate on *any* host | read `lowered_vs_control` / `lowered_sha256` for `m04-plan-pattern` and `m00-control-no-mutation` in `<dir>/mutants.csv` (command below) | in the **`tests-only`** arm both read `identical` / `e45f3f1dceddc91a` — the generated CUDA is byte-identical to the control's, so no difftest can distinguish `m04` on any hardware. In the `full` arm it reads `absent`, because G1 rejects it before anything is emitted | any | **yes** |
| E2-e | the gate stack disagrees with our own written-ahead predictions, and the disagreement is a column, not an edit | `cut -d, -f1,4,15 <dir>/mutants.csv` | in the fresh run: `full` arm 9 `match` + **4 `caught EARLIER than predicted`** (`m09` G3→G2, `m11`/`m12`/`m13` G4→G2); `tests-only` arm **5 `caught LATER than predicted (G3 > G1)`**. `mutants/manifest.yaml` is never edited to match | any | **yes** |
| E2-f | gates vs tests-only **with a real G4 in the loop** | read `gpu/out/20261215-041620-DESKTOP-B4P9GC3/agent/ablation.csv` | `full` **5/6** admitted vs `tests-only` **0/6** (Fisher p = 0.015; 5/5 vs 0/5, p = 0.0079, dropping the one no-document run per arm) | **NVIDIA** | **yes**, uncurated — §8 |

Observed on Host A:

```console
$ bash scripts/repro_cpu.sh --only e2
e2       PASS  full: 13/13 caught, 0 undecided, 0 admitted | tests-only: 7/13 caught, 6 undecided, 0 admitted
         (the tests-only undecided rows need a GPU: see ARTIFACT.md claim E2-b)

$ uv run python -c "
import csv
for r in csv.DictReader(open('tmp/artifact-repro/<stamp>/e2/mutants.csv')):
    if r['mutant_id'] in ('m00-control-no-mutation', 'm04-plan-pattern'):
        print(r['mutant_id'], r['gates'], r['lowered_vs_control'], r['lowered_sha256'])
"
m00-control-no-mutation full identical e45f3f1dceddc91a
m04-plan-pattern full absent
m00-control-no-mutation tests-only identical e45f3f1dceddc91a
m04-plan-pattern tests-only identical e45f3f1dceddc91a
```

**E2-c, stated plainly, because the proposal asked for it.** Proposal §3(2) promises bugs "caught
by tests vs. verifier vs. **Compute Sanitizer**". **That third arm is externally impossible for
this project and no number for it exists in any CSV.** The only NVIDIA hardware available is a
3070 under WSL2, where the sanitizer cannot attach to the device at all — it is a WDDM/driver-model
limitation, not a missing package and not something a flag fixes. The measured log is
`gpu/out/20261215-031003-DESKTOP-B4P9GC3/sanitizer-t1.log`:

```text
$ compute-sanitizer --tool memcheck .venv/bin/python -c "import torch; torch.zeros(8, device='cuda')"
========= COMPUTE-SANITIZER
========= Error: Failed to initialize WDDM debugger interface. Please run EnableDebuggerInterface.bat as an administrator
========= Error: Device not supported. Please refer to the "Supported Devices" section of the sanitizer documentation
========= ERROR SUMMARY: 2 errors
exit=0
```

Two details worth carrying: the sanitizer **exits 0** when it fails to attach, so a CI job that
only checks exit codes would record this as a pass — `gpu/run_gpu.sh` probes for the two error
strings before trusting the stage. And the same binary exists on Host A (`/usr/local/cuda/bin/`)
with no device behind it. **If you have a native-Linux NVIDIA box, this is the single most valuable
thing you can add to the artifact**: `bash gpu/run_gpu.sh --only env,gates,sanitizer`. Tracked as
B3 in `docs/blockers.md` and as gap G5 in `docs/results-tables.md` §10.

### 4.3 Proposal evaluation (3) — portability / retarget cost

| id | claim | command | expected | HW | exists? |
|---|---|---|---|---|---|
| E3-a | **the portable region retargets sm86 → trn2 for 1 file changed and 0 PKIR edits**, and is admitted to G3 on both | `uv run python experiments/portability/retarget.py --to trn2 --out <dir> --workdir <ws>` | the `portable` / `retarget-devicespec-only` row reads `files_changed=1` (`devicespec.yaml`), `pkir_edits=0`, `deepest_admitted_gate=G3` | any | **yes** |
| E3-b | the as-scaffolded spelling is **not** portable, and the diagnostic says why in DeviceSpec terms | same | `as-scaffolded` / `retarget-devicespec-only`: G1 rejects with `S-CAPACITY`, `S-CAPABILITY`×3, `S-PLACEMENT`; reason *"register footprint 16384 B exceeds `memory_tiers.register.capacity_bytes` 256 B"* | any | **yes** |
| E3-c | a repair that buys the target by breaking the source is reported as a **fork**, not a retarget | same | the two `as-scaffolded` `source-recheck-after-placement-rekey*` rows reject on sm86 with `S-PLACEMENT`; the `default-placement` `source-recheck-after-tier-roles` row does not, and says *"the repaired region is still admitted on sm86: one workspace serves both devices"* | any | **yes** |
| E3-d | file and PKIR-edit counts are **measured by hashing**, not asserted | `experiments/portability/retarget.py`, `files_changed_list` column | names the files, not just a count | any | **yes** |
| E3-e | the **fused** region retargets mechanically and is then rejected for a real capacity reason — a mixed result, not a win | `uv run python experiments/portability/retarget.py --to trn2 --task norm_qkv --out <dir> --workdir <ws>` | `portable` / `retarget-devicespec-only`: 1 file, 0 PKIR edits, `S-PLACEMENT` gone, and G1 rejects with bare `S-CAPACITY` — *"register footprint 33024 B exceeds `memory_tiers.register.capacity_bytes` 256 B"*. The `tier-roles` repair declines to invent an edit: *"no PKIR field matched … this rejection is not a re-keying problem"*. The `register`→`scratch` repair reaches G2 on trn2 and then **breaks sm86** (`L-TEMPLATE`, `register f32`) — a fork, not a retarget | any | **yes**, and it re-ran **byte-identical** to `experiments/portability/retarget_norm_qkv_summary.csv` |

Observed on Host A. **E3 is the most reproducible experiment in the project**: both the GEMM task
and the fused task re-ran byte-for-byte against their committed curated tables, because the whole
measurement is gates plus file hashes and touches no device.

```console
$ bash scripts/repro_cpu.sh --only e3
e3       PASS  files=1 pkir_edits=0 deepest=G3; byte-identical to the committed experiments/ copy

$ uv run python experiments/portability/retarget.py --to trn2 --task norm_qkv --out <dir> --workdir <ws>
# exit 0; retarget_norm_qkv_summary.csv diffs clean against experiments/portability/
```

### 4.4 Proposal evaluation (4) — kernel-only vs graph-level agent

**This experiment is UNDECIDED, not null, and not a tie.** The distinguishing action of the
`graph` arm — writing `plan.yaml` to fuse `norm`+`qkv` — was taken in **0 of 12** runs on the
six-region block, so **no treatment was ever applied**. All 12 runs died the same way: a
reasoning-only abort (`model returned no content`) that spent the entire 32,768-token completion
budget in the reasoning channel, 10 of them having written nothing at all on step 1. That matrix
measures the model's token budget against a 9,445-token prompt; it does not measure the gates and
it does not answer the proposal's question.

| id | claim | command | expected | HW | exists? |
|---|---|---|---|---|---|
| E4-a | the **action space** differs between the two modes — measured, not asserted | `uv run python experiments/ablation/run_ablation.py --out <dir>` (no `--agent`, no spend) | `agent_editable` read back from each workspace's own read-only hash set: `graph` may write `plan.yaml`, `kernel` may not; `tests-only` cells report `not-applicable` with *"G1 does not run under gates: tests-only"* | any | **yes** — `experiments/ablation/ablation_config.csv`. **`NOT RUN HERE`**: the sandbox blocked this invocation (`--help` runs); the committed CSV is the evidence |
| E4-b | on `qkv_proj`, 96 runs, **no measurable kernel-vs-graph difference, for a structural reason** | read `experiments/ablation/ablation.csv` | `plan.yaml` appears in `files_written` in **0 of 96** rows (verified here by reading the CSV), because `qkv_proj`'s graph has exactly one op and `graph` mode's extra action space is therefore empty. Within the single-prompt-version subset (v2, 56 runs) `mode: graph` is 18/24 against `kernel` 23/32 admitted at G3, Fisher p = 1.000 | any (the runs themselves need a key) | **yes** |
| E4-c | on `attention_block`, where the fusion move **does** exist, the agent never took it | read `experiments/ablation/ablation_block.csv` | 12 runs, `start_sha256 = 4f98df5574e30c2a` on all 12 (both arms started from byte-identical documents), `files_written` empty in every row, **0 of 12 admitted**, **12 of 12 `agent-error`** | any | **yes** |
| E4-d | the move was **reachable** — checked by hand before any tokens were spent | fuse the two ops, scaffold the region, pin the divisor, `nomad check --upto G3` | `admitted at lower`; writing only `plan.yaml` without the region file gives a clean `P-SCHEMA` *"group 'norm_qkv' names missing PKIR file"*, not a trap | any | **yes** (recorded in `experiments/README.md` §6) |
| E4-e | the diagnostic that would have unblocked it *narrows* on a second attempt, and no run ever got there | — | all 12 final documents still carry `assume: ['D % H == 0']`; no run ever added the pin | any | **yes** |

What would decide E4: a content-first model, or a shorter block prompt. **Not more seeds** — more
seeds of a reasoning-only abort measure the same abort again. We did not do either before the
deadline, and the paper says so rather than reporting a null.

---

## 5. Cost, and how to not spend it

The agent experiments bill a real account through **OpenRouter**. Model:
`deepseek/deepseek-v4.1-flash-1214` (`src/nomad/agent/driver.py`, `OPENROUTER_MODEL`), at list
rates of **$0.018 / Mtok input** and **$0.20 / Mtok output**, both carried in every CSV row.

### 5.1 The one thing to know before running anything

`src/nomad/agent/driver.py` calls `_load_local_env()`, which reads a `.env` **from the current
working directory** (and from the repo root) and exports what it finds. There is no `--dry-run`
flag. **So any in-repo invocation of `nomad agent`, `experiments/ablation/agent_ablation.py`, or
`run_ablation.py --agent` will silently find a key and spend real money.** The documented off
switch is `NOMAD_NO_DOTENV=1`, checked before the file is opened:

```console
$ NOMAD_NO_DOTENV=1 uv run nomad agent <ws> --upto G1 --max-steps 1
nomad: OPENROUTER_API_KEY is not set; export the OpenRouter key before running `nomad agent`
# exit 2, no HTTP request made
```

`bash scripts/agent_dryrun.sh` wraps that: it exports `NOMAD_NO_DOTENV=1` before anything imports
the driver, reports whether a key is reachable, renders the exact prompt the model *would* receive
and sizes it without sending it, drives the whole loop against a stub completer
(`tests/unit/test_agent_loop.py`, 18 passed), and checks that `nomad agent` exits 2. Observed on
Host A: `dry run clean: the agent path is reachable and nothing was spent`.

### 5.2 `cost_usd` is a floor, not the bill

Three different numbers describe the same work, and the artifact keeps all three rather than
picking the flattering one:

| | 96-run `qkv_proj` matrix | 12-run block matrix | 12-run G4-in-the-loop session |
|---|---:|---:|---:|
| `cost_usd`, computed from the two list rates | $0.512554 | $0.102948 | $0.086272 |
| `provider_cost_usd`, OpenRouter's own per-call charge | $0.651149 (1.27×) | $0.119291 (1.16×) | $0.126954 (1.47×) |
| account `total_usage` delta (`--credits`) | — | — | **$0.137735 (1.60×)** |

The companion 6-run session `20261215-034029` spent $0.051558 at list against an account delta of
$0.094070 — **1.82×**. So: **budget at ~1.8× the list figure — the largest delta in a committed
bracket — and never at the list figure itself. The multiplier is not a constant** (two further
brackets, visible only under the gitignored `results/`, come out at 1.12× and 1.53×; see §8).
Both committed brackets recompute from the repository:

```console
$ cat gpu/out/20261215-041620-DESKTOP-B4P9GC3/agentws/credits.json     # excerpt
  "credits_before": {"status": "ok", "total_credits": 240, "total_usage": 203.979028508},
  "credits_after":  {"status": "ok", "total_credits": 240, "total_usage": 204.116763393},
  "cost_usd_total": 0.086272
# 204.116763393 - 203.979028508 = 0.137735 = 1.60 x the list figure
```

**The account delta is an upper bound only, never an attribution.** The key is shared across
tracks, so another track's spend lands inside the bracket: `experiments/README.md` §6 records
**$0.022913 of somebody else's usage** falling between one block batch's `credits_after` and the
next batch's `credits_before` — inside the bracket, attributable to nothing in the table. Use the
per-call `provider_cost_usd` sum to attribute, and the account delta only to bound.

---

## 6. SECURITY — non-negotiable

- `.env` at the repo root holds an **OpenRouter API key** and a **GitHub token**. It is gitignored
  and it must stay that way.
- **No key material appears in this file, in any script under `scripts/`, in any log, or in any
  example.** Nothing here prints, echoes, templates, or copies `.env`; `scripts/agent_dryrun.sh`
  reports only *whether* the file exists and whether a key is reachable, never a value.
- **Do not add a command that cats, greps, echoes or diffs `.env`.** `_load_local_env()` is the
  only thing that should ever open it.
- **Supply your own key.** `export OPENROUTER_API_KEY=...` in your shell, for the one command you
  intend to spend on. Do not write it into a file in the tree, a CI variable that logs, or a
  notebook. Revoke it afterwards if it was created for this artifact.
- A workspace never records the key: `OpenRouterCompleter` keeps it in memory and the run tree
  (`log.jsonl`, `record.json`, `env.json`) carries the model id and the rates, not the credential.

---

## 7. Determinism: what reproduces, and what does not

**Reproduces exactly.** Everything decided by G0–G3 is a pure function of the committed documents:
the gate study's `full` arm, the whole portability ladder (byte-identical to the committed CSV
here), all lowered `.cu`/`.ptx` bytes, and every diagnostic string. The sm86 `.cu` is
byte-reproducible (6,893 B, sha256 `7e58cd27…`; `.ptx` 23,074 B). **The trn2 `.neff` is not**, and
we re-measured that here: the same document, re-lowered on the same box two hours apart, gave an
identical 3,616 B `qkv_proj.py` and a `qkv_proj.neff` of **6,991 B then 6,996 B** — which is why
the paper quotes a magnitude there and not a digit.

**Reproduces numerically, not bit-wise.** Device timing. The two large Trainium shapes re-ran to
within 0.01% of the committed figures; the 64-element toy shape moved **9.9%** (launch overhead,
not compute):

```text
128x1024x3072    committed 9.093592 ms   re-run 9.093546 ms   -0.00%
1000x1000x3000   committed 73.260611 ms  re-run 73.262176 ms  +0.00%
1x64x64          committed  0.024314 ms  re-run  0.021907 ms  -9.90%
```

G4 correctness on silicon re-ran **byte-identical** (0 mismatched of 393,216 / 3,000,000 / 64).

**Does not reproduce, and is not supposed to.**

- **Seeds are repeats, not seeded sampling.** The driver calls the model at `temperature: 0.0` and
  `init_run` writes `seed: 0` unconditionally, so the spread across "seeds" is provider
  nondeterminism at fixed inputs. Do not read a seed index as a random draw.
- **Provider routing varies cost up to 2.9× for identical token counts.** Two block runs with an
  identical 9,445-prompt + 32,768-completion split were charged **$0.010000** and **$0.003445**.
  OpenRouter maps one model id onto several upstream providers at different unit prices, so no
  per-row list-rate figure is "the" cost of anything.
- **`cached_prompt_tokens` behaviour changed once the prompt grew.** `render_prompt` has always put
  the static context first so a provider *can* prefix-cache it; on the ~9.4k-token six-region block
  prompt one finally did, nonzero on 7 of 12 runs, up to 9,472 tokens in one run. A row showing 0
  is a measurement, not a constant. (See §9: the `qkv_proj` matrix's own cache column no longer
  matches the prose beside it.)
- **`torch_ms` is bimodal at `128x1024x3072`**, which is why the paper reports parity there instead
  of a ratio: the speedup straddles 1.0 across 11 draws (0.909–1.034) while `kernel_ms` does not
  move. `check_numbers.py::_gpu_parity_is_bimodal()` fires if that stops being true.
- **Wall clock includes provider queueing** and was measured with up to 8 runs in flight; the `jobs`
  column records how many.

---

## 8. Numbers whose only provenance is an uncommitted `results/` path

`results/` is gitignored, so these are **not** reproducible from a clone — they are stated here
rather than implied to reproduce. `report/check_numbers.py` lists each with its command in the
`UNCHECKABLE` block (21 entries when this was written, and it grows); run
`.conda/nomad/bin/python report/check_numbers.py` to print the current list in full.

| number | lives only in | what you can see instead |
|---|---|---|
| the agent's buffer-tier tally across 29 scratch-admitted documents (`scratch` ×67, `accumulator` ×29, `global` ×3) | `results/ablation/*/kernels/*.pkir.yaml` | nothing committed; the runner would have to emit it as a CSV column |
| the 536 in-loop `nomad check` records behind "the loop never saw a `D-MISMATCH`" | `results/ablation/*/log.jsonl` | `ablation.csv`'s `in_loop_codes` column pins the per-run tally (45 of 96 rows non-empty) |
| the trn2 lowered artifacts (`qkv_proj.py` 3,616 B, `qkv_proj.neff` 6,991 B) | `results/runs/trn2-device-qkv/lowered/` | re-derivable with `run_device_gates.py --run-dir <your ws>`; the `.py` reproduces byte-for-byte, the `.neff` does not (§7) |
| the three pilot runs' logs | `results/runs/pilot-0{1,2,3}` | superseded; they ran at `max_tokens: 4096` and are not poolable |
| two more account-spend brackets: a 48-run arm ($0.263518 list vs $0.402595 delta, **1.53×**) and a 6-run block batch ($0.052372 vs $0.058668, **1.12×**) | `results/ablation/credits.json`, `results/ablation/block/credits.json` | the two committed brackets in §5.2 (1.60× and 1.82×); together they are why the multiplier is a range, not a constant |
| the $0.022913 of **another track's** spend that landed inside one block batch's bracket | the same uncommitted `credits.json` pair | stated in `experiments/README.md` §6; this artifact repeats it on that authority rather than as its own measurement |

Two GPU sessions the paper cites are committed but **not curated** into `experiments/*/on-gpu/`:
the 12-run G4-in-the-loop session (`gpu/out/20261215-041620-…`) and the whole-block G4
(`gpu/out/20261215-041509-…`). `check_numbers.py` reads them by pinned session id, including the
raw `log.jsonl`. They are reproducible only on Host B.

---

## 9. Known drift — what a re-run changes *today*

Found by re-running the runners on Host A while writing this file. None of it is hidden, and none
of it is this artifact's to fix.

1. **The committed GPU-less gate-study CSVs predate `V-EQUIV`.** A fresh
   `run_study.py` on this CPU-only host now reports `full` **13/13 caught, 0 undecided**;
   `experiments/bug_injection/summary.csv` says **12/13, 1 undecided**. The difference is `m11`,
   which the symbolic-equivalence gate now catches at **G2** in seconds with no hardware, where the
   committed table has it `undecided` at G4. `m09` likewise moved G3 → G2. The *fresh* `full`
   column is identical to `experiments/bug_injection/on-gpu/gate_delta.csv`'s `full` column, i.e.
   **the whole `full` arm is now reproducible without a GPU**. `report/check_numbers.py` pins the
   old values (12 and 1), so re-running **and re-copying** would turn several checks into drifts;
   re-stamping the paper and the CSV together is a REPORT-track decision, not a silent `cp`.
2. **`cost_model.py` now writes `symbolic` where the committed CSV says `unsupported`** for the
   four block regions (same `note` text). `check_numbers.py` expects exactly 4 `unsupported` rows,
   so the same caution applies.
3. **`experiments/` and `results/` disagree** for `latency/block_latency.csv` and
   `portability/retarget_summary.csv`; `check_numbers.py` prints the warning and still exits 0.
   **In both cases the curated `experiments/` copy is the newer one**: each re-ran
   byte-identically here, while `results/portability/retarget_summary.csv` has 9 rows to the
   curated 12. Since `results/` is gitignored you will not see the stale copy at all — but do not
   "fix" the warning by re-copying in the other direction.
4. **`experiments/README.md` §6 states that `cached_prompt_tokens` "was 0 on every call across all
   96 `qkv_proj` runs"; the committed `ablation.csv` beside it has 80 of 96 rows non-zero**
   (166,272 cached prompt tokens in total), while matching that prose's own token totals
   (577,665 prompt / 2,510,780 completion). Trust the CSV.
5. **`check_numbers.py`'s region-counting command over-counts.** Its `UNCHECKABLE` entry suggests
   `find <ws> -name '*.cu' ! -name '*.ptx.cu' | wc -l`; after a check that has written a snapshot
   this returns **12** for 6 regions, because `snapshots/001/lowered/` is also matched. Count with
   `ls <ws>/lowered/*.cu | grep -v '\.ptx\.cu$' | wc -l` instead — that is what
   `scripts/repro_cpu.sh` does, and it returns 6.

---

## 10. What this artifact cannot reproduce at all

Stated against the proposal, so a reader does not go looking.

| promised | status | why |
|---|---|---|
| "tests vs. verifier vs. **Compute Sanitizer**" (§3(2)) | **the third arm does not exist** | the only NVIDIA box is WSL2/WDDM, where the sanitizer cannot attach: `gpu/out/20261215-031003-…/sanitizer-t1.log`, B3 |
| "RTX 3070 **for all measurements**" (§2, Scope) | **not met** | no NVIDIA hardware on the development node; the CUDA numbers come from a *separate* 3070 box in batched sessions, and the `sm86` DeviceSpec is calibrated against an A40 |
| end-to-end **block** latency win | **no number, measured failure** | every block G4 so far rejected (97.3% of `attn` wrong); three regions have no reference in `nomad.reference.block` |
| ablation: kernel-only vs graph-level (§3(4)) | **undecided** | 0 of 12 runs took the distinguishing action; 12 of 12 were reasoning-only aborts |
| Volta gate on final CUDA kernels (§4, unbudgeted stretch) | **not attempted** | — |
| SDPA with **online softmax** running state (§2, Scope) | **deferred by design** | `docs/portability-contract.md` §9.6 |
| token accounting (§4 task list) | partially | real per-call `usage` is recorded; `nomad agent`'s own `tokens` field is `null` in some paths |
| a second block or shape family | **out of scope** | nothing in the repo generalizes past one block and one shape set |
| a typeset 5-page PDF | **never compiled** | no LaTeX toolchain on this node (B10); do not quote a page count until it builds |

---

## 11. Map of the evidence

| path | what is in it |
|---|---|
| `experiments/<exp>/*.csv` | curated tables from **this** (CPU/Trainium) host |
| `experiments/<exp>/on-gpu/*.csv` + `env.json` | curated tables from the RTX 3070 box, with that session's provenance |
| `experiments/trn2_device/` | the on-silicon Trainium G4/G5 run |
| `gpu/out/<session-id>/` | raw GPU sessions, including two the paper cites directly |
| `mutants/manifest.yaml` | the 13 injected bugs and the predictions written before the run |
| `results/` | **gitignored** — raw run trees; see §8 |
| `report/check_numbers.py` | re-derives every artifact-backed number in `main.tex` and exits non-zero on drift. **Do not quote the count**: it read 128, then 129, 130 and 137 within the hour this file was written, as the REPORT track landed. Run it and read the line it prints |
| `docs/blockers.md` | B1–B13, every external blocker with its measured evidence |

**The one rule, inherited from `report/README.md`:** a cell that could not be measured says
`unavailable` and carries the harness's own reason string. Do not replace one with an
interpolation, an estimate, or a plausible-looking placeholder, and do not quote a figure measured
on one host as if it came from the other.
