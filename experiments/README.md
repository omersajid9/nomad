# NOMAD experiments — how to run them, and what every CSV column means

Four runners, one per proposal experiment (`docs/agent-contract.md` §9), plus the mutant manifest
in `mutants/`. Every runner is **fully scripted and non-interactive**: GPU and Trainium are on
mutually exclusive nodes, so each gets one batched session with no chance to debug, and nothing here
prompts, waits, or needs a human.

| proposal experiment | runner | committed table |
|---|---|---|
| (1) block latency vs eager / SDPA / `torch.compile` | `latency/block_latency.py`, `latency/baselines.py` | `latency/block_latency.csv` |
| (1, trn2 half) analytic cost model | `latency/cost_model.py` | `latency/cost_model.csv` |
| (2) gates vs tests, mutant half | `bug_injection/run_study.py` + `mutants/manifest.yaml` | `bug_injection/{mutants,summary,gate_delta}.csv` |
| (3) portability: `sm86` → `trn2` retarget cost | `portability/retarget.py` | `portability/retarget{,_summary}.csv` |
| (2, 4) `mode` × `gates` ablation | `ablation/run_ablation.py` | `ablation/ablation.csv` |

The same runners, run on the GPU box, fill the three `on-gpu/` tables: `bug_injection/on-gpu/`,
`latency/on-gpu/` and `portability/on-gpu/`. `latency/on-gpu/qkv_g4_g5.csv` has no runner of its own
— it is flattened out of the GPU session's `gates.csv` by `latency/gpu_gates.py` (§5.1).

```sh
export TMPDIR=/fsx/mosajid/projects/nomad/tmp     # stay inside the repo (AGENT_RULES §2)
cd /fsx/mosajid/projects/nomad
```

Raw output goes under `results/` (git-ignored, one timestamped workspace tree per run). The CSVs
committed next to each runner are curated copies of a real run; `bug_injection/host.json` records
which gates the host that produced them could actually execute.

**`bug_injection/`, `latency/` and `portability/` each hold tables from two different hosts, and the
two are never merged.** The CSVs directly under those directories were produced on *this* box, a
`trn2.48xlarge` with no NVIDIA GPU. The CSVs in each one's `on-gpu/` subdirectory were produced on
the RTX 3070 (`sm_86`) box by `gpu/run_gpu.sh`. §5.1 states the rule; the short version is that a
measured number and an `unavailable` reason string never share a column, and every `on-gpu/`
directory carries the GPU session's own `env.json` so a row's provenance travels with it.

---

## 0. The four honesty rules every table obeys

1. **A gate that cannot run here is a row, not a gap.** `status=unavailable` or `status=undecided`
   with the harness's own reason (`D-UNAVAILABLE`, `L-TOOLCHAIN`, a missing `trn2.yaml`). No runner
   interpolates, extrapolates, or silently skips, so a table can never look complete when it is not.
2. **Predictions and observations are different columns.** `expected_first_gate` / `expected_code`
   are written in `mutants/manifest.yaml` *before* the study runs and are never edited to match the
   outcome. `observed_gate` / `observed_codes` are what happened; `agreement` flags every
   disagreement in words.
3. **Nothing about the gate stack is hardcoded.** Gate order comes from `nomad.harness.check.GATES`,
   the observed gate from the report, and unknown codes fall back to the §7 prefix rule
   (`P-`→G0, `S-`→G1, `V-`→G2, `L-`→G3, `D-`→G4). A new code such as `V-DEADLOCK` needs no edit here.
4. **Quantify over a running series; never tally it.** The GPU box sweeps on a timer, so any
   sentence of the form "across 17 sessions" is wrong within the hour and keeps being wrong in a way
   no check will catch — a floor check still passes while the prose reads stale. Write "**every**
   committed sweep since `<session>`", or "all of them", and give a count only with an explicit
   *"at the time of writing"* when the reader genuinely needs the magnitude. This rule was added
   after three separate claims in this file went stale the same way inside one afternoon: the
   compile ranges (14 → 17 → 19 → 24 sessions), the mutation sweep count (4 → 17 → 18), and the
   block-G4 repeat count (2 → 3 → 4). **The quantifier is also the stronger claim**, since "every
   one we have run" asserts more than any particular number of them.

   Two corollaries, both learned the same afternoon. A frozen population is fine to count — "all 12
   T8/T9 runs" cannot grow, so it is a fact, not a tally. And a *historical* series should keep its
   counts ("after 12 sessions the spread was 6.3%"), because the point of that table is precisely
   that the figure moved; what must not carry a count is the claim about the present.

### What this host cannot do

This box is a `trn2.48xlarge`: 16 Neuron devices, **no NVIDIA GPU**. `nvcc` exists (so G3 emits CUDA
*and* PTX) but there is no driver, so `torch.cuda.is_available()` is false. Therefore:

- **G4 difftest and G5 timing cannot run.** Every mutant that survives G3 ends at
  `G4 / D-UNAVAILABLE`, which means *undecided*, never *caught*.
- **Compute Sanitizer cannot run**, so an out-of-bounds store cannot be localized here.
- **Block latency cannot be measured.** `latency/block_latency.csv` is all `unavailable` rows.

### What the GPU box can do, and what changes when it does

The RTX 3070 box runs the same runners with G4 and G5 live. Its tables are in `on-gpu/`, and three
of our claims read differently there. They are kept side by side, not replaced:

- **The gate-vs-tests-only gap narrows.** `bug_injection/summary.csv` (no GPU) reads `full` 12/13
  caught against `tests-only` 7/13, with 6 `undecided`. `bug_injection/on-gpu/summary.csv` reads
  `full` **13/13** against `tests-only` **10/13**, with 0 undecided on either side. Execution decides
  all six rows the GPU-less host could not, and it decides three of them (`m05`, `m11`, `m13`) *in
  favour of tests-only*. So the honest pair is 13-vs-10, an advantage of **3** mutants — not the 5
  that 12-vs-7 implies. Report the narrower figure.
- **…but the undecided rows resolve to `admitted`, not to `caught`.** On silicon `tests-only`
  **admits** `m04`, `m06` and `m12` — three known-broken kernels through G5, exit 0. The GPU-less
  table cannot say that: `undecided` is not evidence of a miss. This is the stronger half of the
  same result and it only exists because G4 ran.
- **A whole gate becomes decidable.** `m11-skipped-k-tile` is the one mutant the GPU-less host
  cannot judge even under `full` (`G4 / D-UNAVAILABLE`). On the GPU it is a clean catch:
  `G4 / D-MISMATCH`, 363,626 of 393,216 elements differing.

`latency/on-gpu/block_latency.csv` is the same table as `latency/block_latency.csv` with real eager
/ SDPA / `torch.compile` medians instead of 31 `unavailable` rows — **and the same empty NOMAD
column**, for a different reason: not "no CUDA runtime" but "no admitted whole-block workspace to
time". Both reasons are carried in the row. Do not read the GPU table's empty NOMAD cells as a
measurement of zero or as a regression.

---

## 1. `bug_injection/` — experiment 2, the mutant half

```sh
uv run python experiments/bug_injection/mutate.py --list            # the manifest
uv run python experiments/bug_injection/run_study.py --out results/bug_injection
uv run python experiments/bug_injection/run_study.py --only m05-dropped-barrier --gates full
```

Per mutant and per `gates` setting the runner: creates a fresh workspace with `nomad init`, checks
the **unmutated** workspace is admitted (§9: "each mutant is an admitted workspace with one injected
bug"), applies exactly one edit from `mutants/manifest.yaml`, deletes `lowered/` so the next
artifact is the mutant's own, and runs `nomad check` **in a fresh process**.

A row with `mutant_id = m00-control-no-mutation` is the unmutated control through the same pipeline.
Without it a `D-UNAVAILABLE` row is unreadable: the control proves the same row appears with no bug
injected.

### `mutants.csv`

| column | meaning |
|---|---|
| `mutant_id` | manifest id |
| `class` | `structural` or `semantic`, defined at the top of `mutants/manifest.yaml` |
| `named_class` | the defect class as the proposal / `docs/midterm-brief.md` names it |
| `gates` | `full` (G0–G5) or `tests-only` (G0, G3, G4, G5 — what a KernelBench-style loop sees) |
| `upto` | deepest gate requested from `nomad check` |
| `device` | `name` from the workspace's `devicespec.yaml` |
| `target_field` | file + JSON Pointer + field that was mutated |
| `expected_first_gate`, `expected_code` | the **prediction** from the manifest |
| `observed_gate` | G0–G5, from the report's gate name, else the code-prefix rule |
| `observed_gate_name` | the harness's own gate word (`parse`, `static`, `verify`, `lower`, …) |
| `observed_codes` | every diagnostic code at that gate, `\|`-separated (the report is capped at 5) |
| `exit_code` | `nomad check` exit: 0 admitted, 1 rejected, 2 harness error, 3 budget |
| `status` | `caught` / `undecided` / `admitted` / `harness_error` / `baseline_not_admitted` / `mutant_not_applied` |
| `agreement` | prediction vs observation, in words; `MISS:` prefixes a mutant that got through |
| `reason` | the harness's own first diagnostic message, truncated to 300 chars |
| `baseline_gate`, `baseline_status` | the unmutated workspace's verdict before the edit |
| `lowered_vs_control` | `identical` / `differs` / `absent`: did the mutant change the generated backend source relative to the control? |
| `lowered_sha256` | 16-hex digest over `lowered/*.cu` and `lowered/*.py` |
| `workspace` | where the mutated workspace and its `mutant.diff` live |

`lowered_vs_control` is what makes a GPU-less table conclusive rather than merely incomplete: if a
mutant's generated source is **byte-identical to the control's**, then G4, G5, and any
`np.allclose` loop over the same artifact provably cannot distinguish it **on any host**.

`status` semantics:

- `caught` — rejected with a real diagnostic.
- `undecided` — rejected only by an `*-UNAVAILABLE` / `L-TOOLCHAIN` code: the gate could not run
  here. Not a catch. Not a pass.
- `admitted` — the gate stack accepted a known-broken submission. This is the failure the whole
  project exists to prevent; the runner exits non-zero if any row says this.

### `m12-missing-pad`: the row to read first

Of the 26 rows in `on-gpu/mutants.csv`, this one is the clearest statement of what the whole project
is arguing, and it is easy to miss because it looks like any other `admitted` row. Read the two arms
together:

| arm | deepest gate | codes | exit | status |
|---|---|---|---|---|
| `full` | **verify (G2)** | **`V-OOB`** | 1 | caught |
| `tests-only` | **timing (G5)** | **none** | **0** | **admitted** |
| `m00-control-no-mutation`, `tests-only` | timing (G5) | none | 0 | — |

The mutation deletes `pad: zero`. On `sm86` that produces a **literal out-of-bounds global load**:
the kernel reads past the end of a tensor. In the `tests-only` arm that kernel **ran on real
hardware, was timed, and was admitted with exit 0** — and its diagnostic record is **identical to the
unmutated control's**. Not similar: the same deepest gate, the same empty code list, the same exit
code. Nothing anywhere in the stack reported it, and no amount of staring at the output would
distinguish the broken kernel from the correct one.

Three things make it the sharpest case rather than merely a bad one:

- **The defect is not subtle and not numerical.** It is an illegal memory access, the category a
  reader most expects a toolchain to catch. Differential testing did not catch it because the read
  happened to land on mapped memory and the output stayed inside tolerance.
- **The `full` arm catches the identical document at G2 by name.** `V-OOB` is a static,
  shape-reasoned refusal, so the contrast isolates exactly one variable: the same mutation is named
  precisely when verification is on and invisible when it is off. This is the pair, not two
  anecdotes.
- **It is one document, not two analogues.** `examples/qkv_proj.pkir.yaml` lowers on both backends,
  and with verification off the same deletion changes **no executable instruction** on `trn2` while
  producing a genuine unguarded out-of-bounds global load on `sm86`. The same source defect is a
  silent out-of-bounds read on one target and an unchanged kernel on the other, which is the
  portability argument and the verification argument in a single row. **Measured, per
  `m12_cross_device.csv` — the two corrections below matter.**

#### Correction 2026-12-15: the `trn2` half of that bullet was asserted before it was run

The bullet above used to read *"on `trn2` the same deletion changes no instruction at all — the
clipping bindings are emitted unconditionally, so **the mutant is a no-op there**."* I wrote that
from reading the emitter, never from a run. It has now been run, on this `trn2` host, and it was
wrong twice — once in a way that weakens the row and once in a way that strengthens it. Both are in
`m12_cross_device.csv`.

**Wrong, and it weakens nothing but the wording: the mutant is not a no-op on `trn2`. It is
caught.** With the full gate set, `trn2` rejects the mutated document at **G2 with `V-OOB`, exit 1**
— at `kernels/qkv_proj.pkir.yaml:93`, with a witness string **byte-identical** to `sm86`'s, down to
`reaches 192 against extent 136 at bm = 2, M = 136`. G2 reasons over the document and the declared
extents, so it does not care which device it is pointed at. "A no-op" described the *codegen*, and I
let it stand as a description of the *outcome*.

**Right, and sharper than the original wording: with G2 off, the emitted `trn2` kernel is
executably identical.** Both arms emit a 72-line `lowered/qkv_proj.py`; exactly **one** line differs,
and it is inside the module docstring (`clipped to the tensor extent` becomes `NOT clipped on both
operands`). With the module docstring node removed, the unparsed AST is identical at 1,347
characters. `qkv_proj.json` flips `pad_zero` from `true` to `false` and the derived module name
changes, because the name is a digest of the source. So the artifact `differs` — **not**
`identical` — but every difference is prose or metadata, and NKI realizes `pad: zero` through slice
clipping the language performs whether or not the document asked for it.

The contrast is what the row is for. On `sm86`, the same arm goes from 156 to 178 lines: the guarded
read `const bool ok = m0 + r < M && k0 + col < K;  // pad: zero` becomes an unguarded
`cp_async_16(..., X + ..., true)`, plus a 22-line `PORTABILITY WARNING` block and an `#warning`
directive. The CUDA emitter states the `trn2` behaviour itself, in generated text — *"the Trainium
lowering realizes that overhang by CLIPPING the slice and never touches the absent lanes… One
document, an intersection on trn2 and a fault on sm86."* **That generated comment is almost certainly
where I first read the claim, and a comment the compiler writes about another backend is not a
measurement of that backend.**

**Provenance caveat that must travel with these rows.** A plain `nomad init qkv_proj --device trn2`
does **not** reach G3 at all — it is rejected at **G1** with `S-CAPACITY` (register footprint
16,384 B against `memory_tiers.register.capacity_bytes` 256 B) and four `S-CAPABILITY` findings.
*Both* arms are rejected there, so that row carries no information about `m12`; it is the
as-scaffolded baseline experiment 3 exists to repair. The `trn2` rows above come from experiment 3's
**`portable` arm** (`retarget.py --arm portable --to trn2 --keep`), which is admitted at G3 after
devicespec-only swap. Cite them as "the portable-authored `trn2` workspace", never as "`qkv_proj` on
`trn2`".

### `m12_cross_device.csv` — the same mutant on both backends, measured

Five rows, `device` × `gates`, all measured **on this `trn2.48xlarge` (no NVIDIA GPU)** at `HEAD`
`6842899` — so `upto_requested` is `G3` everywhere and **no row here reaches G4 or G5**. The
GPU box's `G5 / exit 0 / admitted` result for `sm86 tests-only` lives in `on-gpu/mutants.csv` and is
a different and stronger claim; the two tables are deliberately separate and must not be merged.
`measured_on` and `provenance` are columns precisely so a reader cannot lose that.

Reproduce:

```sh
python experiments/portability/retarget.py --arm portable --to trn2 \
  --workdir tmp/trn2-m12/ws --out tmp/trn2-m12/out --keep
cp -r tmp/trn2-m12/ws/portable_sm86_to_trn2 tmp/trn2-m12/m12
rm -rf tmp/trn2-m12/m12/lowered tmp/trn2-m12/m12/diagnostics tmp/trn2-m12/m12/log.jsonl
python experiments/bug_injection/mutate.py --id m12-missing-pad --run-dir tmp/trn2-m12/m12
python -m nomad.harness.cli check tmp/trn2-m12/m12 --upto G3        # -> G2 V-OOB, exit 1
```

For the `tests-only` arms, call `run_study.set_gates(run_dir, "tests-only")` **before** mutating —
it is a harness operation and it refreshes the workspace's read-only hashes, which a hand-edit of
`task.yaml` would not.

**`lowered_sha256` in this file is not comparable to `on-gpu/mutants.csv`'s.** The on-GPU digest
`8082a176fea51372` was produced at `df30b75` (04:44), and the `PORTABILITY WARNING` block landed at
`80f60d9` (11:57): `git show df30b75:src/nomad/lowering/cuda/tiled_gemm.py` contains that string
**zero** times against **three** at `HEAD`. Every `lowered_sha256` in the pushed on-GPU table
therefore predates a change to what this mutant emits. No verdict, gate or classification moves with
it.

**Pinning note.** `m12`'s `lowered_sha256` is currently `8082a176fea51372` and **will change on the
next study re-run**, because an advisory banner now goes into the emitted `.cu`. No verdict, gate or
classification changes with it. If anything pins that digest it needs a deliberate re-stamp rather
than being allowed to surface as drift. `m04`'s separate "byte-identical to the control" result is
unaffected.

### Which mismatch counts are reproducible, and why that is a result rather than a nuisance

**Do not pin `m05`'s or `m13`'s element counts. They have never repeated once.** Measured across
every `mutants.csv` the GPU box has pushed:

| mutant | distinct counts | range | worst \|err\| |
|---|---|---|---|
| `m05-dropped-barrier` | **18** | 377,353 – 385,767 of 393,216 | `inf` or 143.5 |
| `m13-missing-mask` | **18** | 4,925 – 7,037 of 3,000,000 | 118.6 / 123.5 / 135.2 |
| `m11-skipped-k-tile` | **1** | 363,626 of 393,216, every time | 30.25, every time |

The *distinct-count* column is the claim; a raw row count is not quoted here because it depends on
which copies you sweep (the per-session pushes, the two curated copies, and the two gate arms give
different totals for the same underlying fact, which is how an earlier draft of this table got
`385,738` and `4,949` slightly wrong).

The worst index moves with them too.

**The split is exact and it tracks the kind of defect, which makes it worth stating.** `m11` omits a
k-tile: a deterministic miscomputation, and it reproduces to the element across 26 sessions on two
hosts. `m05` drops a barrier (a real race) and `m13` drops a mask (an unmasked read of memory the
program never defines). Both are undefined behaviour, and their counts vary **because the defect's
observable extent is not a function of the program.** So the reproducibility of a difftest count
classifies the defect: a count that repeats indicates a wrong answer, a count that does not
indicates UB.

It is also evidence for this experiment's own argument. The static gates name `m05` and `m13`
identically in every session — same code, same gate, same witness — while the execution-based
evidence for those same two defects is a different number every time it is asked. Where a count must
be quoted, quote `m11`'s, and give the other two as a relation (`D-MISMATCH`, `0 < mismatched <
numel`) with the variability stated. **If `m11`'s count ever varies, the classifier claim above is
dead and must be withdrawn, not adjusted** — it is the control the whole split rests on.

### `summary.csv`

`gates`, `class`, `mutants`, `caught`, `undecided`, `admitted`, `error`, `caught_pct` — counts per
configuration and class, with `class = all` as the total row. `caught_pct` counts only `caught`;
`undecided` is never folded into it.

### `gate_delta.csv`

One row per mutant, `gates: full` beside `gates: tests-only`. This is the single most defensible
correctness claim in the project, so it has its own table.

| column | meaning |
|---|---|
| `full_gate`, `full_codes`, `full_status` | outcome with the whole gate stack |
| `tests_only_gate`, `tests_only_codes`, `tests_only_status` | outcome with G1 and G2 disabled |
| `delta` | `same` / `caught only with gates` / `caught only without gates` / `gates catch it earlier` / `gates catch it later` |
| `visible_to_execution` | from `lowered_vs_control` in the tests-only arm: could *any* execution-based gate see this defect at all? |

---

## 2. `latency/` — experiment 1

```sh
# on the GPU box
uv run python experiments/latency/block_latency.py --out results/latency/block.csv
uv run python experiments/latency/baselines.py     --out results/latency/baselines.csv
# anywhere: plumbing check before the one-shot session (CPU, tiny shapes, fp32)
uv run python experiments/latency/block_latency.py --device cpu --smoke
# anywhere: the analytic estimate
uv run python experiments/latency/cost_model.py --out results/latency/cost_model.csv
```

`block_latency.py` is the full table (baselines + best-of + NOMAD + geomean); `baselines.py` is the
baseline-only view for a session with no admitted workspace yet. Both read `SHAPES`, `BASELINES`,
`make_inputs` and `reference_fp32` from `src/nomad/reference/block.py` (read-only) and share the same
timers, so their numbers are comparable by construction.

**Timing method.** `ms_median` is the contract's number: the **median** of `--iters` (default 100)
timed calls after `--warmup` (default 10) warmups, each call wrapped in its own CUDA event pair
(`docs/agent-contract.md` §6, G5). `ms_loop_mean` is the mean of one event pair around the whole
loop — the quantity `nomad.difftest.harness.time_ms` returns. Both are emitted because they are not
the same number and the difference should be visible, not argued about.

**What is not timed.** Weight transforms implied by plan rewrites run once at load, the same
treatment `torch.compile` gets for constant folding (§4). `torch.compile`'s first build happens
inside the correctness check, before the timed region.

### `block_latency.csv`

| column | meaning |
|---|---|
| `shape` | `BlockShape.id`, e.g. `b2s77d1024h16`; the row `GEOMEAN` is the summary row |
| `batch`, `seq`, `d_model`, `n_heads`, `causal` | the shape, expanded |
| `impl` | `eager`, `sdpa`, `compile`, `best-baseline` (the fastest of the three, by `ms_median`), `nomad` |
| `device`, `dtype` | `cuda`/`cpu` and `float16`/`float32`. **CPU rows are a plumbing check, not a result** |
| `timer` | `cuda_event` or `perf_counter` |
| `ms_median`, `ms_loop_mean`, `ms_p10`, `ms_p90` | milliseconds per call |
| `speedup_vs_best_baseline` | `best-baseline.ms_median / nomad.ms_median`; the `GEOMEAN` row carries the geometric mean across shapes |
| `max_abs_err`, `correct` | against `reference_fp32` at atol = rtol = 2e-2 |
| `status` | `ok` / `unavailable` / `error` |
| `reason` | why a row is unavailable, or which baseline won `best-baseline` |

`baselines.csv` is the same minus `impl`/speedup/geomean, with a `baseline` column instead.

### `block_g4.py` — the whole-block G4 run, per region

The `nomad` rows above are `unavailable` because the scaffolded block has no admitted workspace to
time. Getting one takes a document edit the scaffold deliberately does not make: `block_v0` binds `D`
to **both** 1024 and 256, so the RMSNorm mean divisor is left a placeholder `div 1.0` with `D`
unpinned, because no literal is right at both bindings. Declaring the pin is the caller's edit, and
the G2 `V-EQUIV` diagnostic asks for it by name.

This script makes that edit mechanically and runs the block, so nobody hand-edits YAML:

```sh
python experiments/latency/block_g4.py --run-dir <ws> --d 1024 --upto G4 --out <ws>.json
```

`--d` takes `1024` (the `B=2, S=77, H=16` binding, head_dim 64) or `256` (`B=1, S=8, H=8`, head_dim
32). **One binding per workspace**, so a full two-shape row needs two runs — a property of the task,
not of the script. It is idempotent: an existing `D == <n>` is stripped before the new one is
written, so re-running with a different `--d` is not a contradiction.

It exists because the manual version was tried by hand at least twice on this project and broke the
YAML parse both times, which is a bad way to lose a GPU session. It refuses loudly if
`body[2].elementwise` is not where it expects rather than guessing at a changed scaffold.

Output is **per region**, which is the entire point — a bare block-level pass/fail discards the one
thing per-group difftest is for. Each region's diagnostics, its difftest rows with the `atol`/`rtol`
that judged them, the count of emitted `.cu` files (excluding the `*.ptx.cu` halves, or an unfiltered
glob reports 12 files for 6 regions), and the `oracle` field. `--out` writes the report JSON tagged
with its binding, because a D=1024 report and a D=256 report are otherwise indistinguishable once
they are off the host that produced them.

**Reading the exit code and the oracle honestly.** A non-zero exit here is usually information, not
breakage: on a host without CUDA the run stops at `D-UNAVAILABLE` with its reason intact, and at
D=256 several regions refuse by name at the host entry (`TORCH_CHECK(HD == BK)`) rather than compute
a wrong answer. A refusal and a wrong answer are different kinds of claim and the per-region table
keeps them apart. The `oracle` field is absent whenever G4 never reached an oracle — on a GPU-less
host that absence is the correct answer rather than a reporting gap, because `check.py` returns at
the `D-UNAVAILABLE` branch before any oracle metadata is constructed.

### `on-gpu/compile_sessions.csv` — the `torch.compile` baseline across every session

A single session's three ratios are a brittle thing to quote, so this collects all of them. Built by
`compile_sessions.py`, which **adds** rather than replaces: `on-gpu/qkv_baselines.csv` keeps whatever
its curated session wrote (rule 3) and nothing pinned to it moves.

```sh
python experiments/latency/compile_sessions.py --out experiments/latency/on-gpu/compile_sessions.csv
```

Across **every committed session** on the same host (28 at the time of writing, and the sweep runs on a timer, so read the quantifier rather than the count):

| shape | n | `eager_over_compile` | reading |
|---|---:|---|---|
| `M128-K1024-N3072` | all | 0.411 – **0.501** | compile is ~2.0–2.4x **slower**; spread **22%** |
| `M1000-K1000-N3000` | all | 1.000 – 1.000 | **identical in every one of them** — see below |
| `M1-K64-N64` | all | 0.347 – **0.514** | compile is ~1.9–2.9x slower; spread **48%**, the widest |

**The spreads doubled at session 17, and an earlier reading of this table is now falsified.** This
section previously said 11% and 32% across 14 sessions. Session `20261215-064005` measured 0.5013
and 0.5145 — above both published maxima — taking the GEMM from 11% to **22%** and the small shape
from 32% to **45%**. One session, not a trend, and `062004` immediately before it was inside the old
range; but it is a real measurement on the same host and the range has to hold it.

**Refreshed 2026-12-15 at 24 sessions, and the small shape widened again — this is the third reading
of this row to be falsified by a later sweep.** The table was five sessions stale (19 of 24;
`071008`–`075008` were missing). Re-running the additive generator took it to 72 rows, and
`M1-K64-N64`'s floor moved `0.355` → **`0.347`**, so its spread goes **45% → 48%**. The GEMM row did
not move at all, and `M1000-K1000-N3000` is now identical in **24 of 24**.

**Refreshed again 2026-12-15 at 25 sessions (75 rows), and the small shape widened a fourth time —
but read the cause before reading the number.** Session `20261215-133005` added `0.4473 / 1.0000 /
0.5495`, taking `M1-K64-N64`'s ceiling `0.514` → **`0.549`** and its spread **48% → 58%**. That
session's small-shape timings are a **loaded-host excursion, not a new property of the binding**: its
`eager_ms` is `0.081056` against a `0.041008` median (1.98x) and its `compile_ms` `0.147520` against
`0.105088` (1.40x), so the *ratio* rose because eager degraded further than compile did. Both GEMM
shapes in the same session are entirely normal (`0.047104 / 0.105312`, and `M1000-K1000-N3000` still
byte-identical), which is the tell: only the launch-dominated binding moved. Read charitably this
*supports* the launch-overhead thesis rather than undermining it, but a ceiling set by one loaded
session is not a measurement of the spread, and this row should not be cited as a fourth independent
widening. `M1000-K1000-N3000` is identical in **25 of 25**.

**And the next three sessions confirmed that reading rather than extending it — 28 sessions, 84
rows, 2026-12-15 at 21:40.** `144009` came back at `0.4557 / 1.0000 / 0.3616`, `145006` at
`0.4348 / 1.0000 / 0.4405` and `150004` at `0.4519 / 1.0000 / 0.4334` — all comfortably inside
every published range, with `144009`'s
`eager_ms` at `M1-K64-N64` back to `0.038944` against `133005`'s `0.081056`. **The excursion did not
repeat on the very next sweep, which is the evidence the loaded-host attribution needed and did not
have when it was written.** No range moved: `M1-K64-N64` is still `0.347–0.549`,
`M128-K1024-N3072` still `0.411–0.501`, and `M1000-K1000-N3000` identical in **28 of 28**. So the
58% figure is now explicitly a **bound set by one session's host load**, not a trend with three
points behind it — quote it as the widest excursion observed, never as the spread.

**The row that keeps moving and the row that never does are the finding, not the numbers.** Three
successive refreshes have widened `M1-K64-N64` (32% → 45% → 48%) and left `M128-K1024-N3072`
untouched since session 17, while the large shape has returned a bit-identical `1.000` in every
session that has ever run. A spread that grows every time you look is not converging, and quoting
its current value as "the" spread will be wrong at the next sweep too — **state it as a floor**. The
quantifier in the header is doing real work here: it is the only part of this table that has
survived every refresh.

**A first draft of this paragraph recommended quoting "the ratio of volatilities (~2x)" instead,
on the grounds that the comparison survives even when the magnitudes move. REPORT tested that against
the same history and it does not survive:**

| | GEMM spread | small spread | ratio |
|---|---:|---:|---:|
| after 12 sessions | 6.3% | 31.8% | **5.05x** |
| after 13 sessions | 11.3% | 31.8% | **2.81x** |
| after 17 sessions | 22.1% | 45.1% | **2.04x** |

The ratio has fallen monotonically and by more than half — it is a *less* stable quantity than the
small shape's spread on its own. **So the replacement was the same error as the thing it replaced,
one level up: a falsified claim swapped for an unexamined one that merely looked steadier.** The
check that should have been run before proposing it is the one that had just falsified the original,
against the same seventeen sessions. Nothing about "the comparison is more robust than the
magnitudes" was ever measured; it was a plausible shape.

What is actually defensible is narrower. **Every ratio is below 1.0 in every session we have measured, on every shape** — so
"`torch.compile` is slower at every binding we measured" holds, and that is the claim the
launch-overhead reading needs. The spreads should be quoted as measured and called **lower bounds on
the true spread**, because they have widened at every re-derivation (6%, 11%, 22%) and nothing
suggests they have stopped. `M1000-K1000-N3000` at exactly 1.000, byte-identical in every session, is the
only figure here that has never moved and the only one worth pinning.

**Re-run this whenever a session lands.** At twelve sessions the GEMM read 0.430–0.457, a 6% spread,
which supported a clean contrast against the small shape's 32%. The thirteenth came in at **0.4107**
and widened it to 11%, so the contrast is a factor of three rather than five — the launch-overhead
argument survives but the specific multiple did not, and it was corrected downward rather than kept.
The fourteenth landed inside the existing ranges and moved nothing except the identity count, which
looked like the first evidence that these ranges were converging rather than simply growing with n.

**That convergence reading was wrong, and session 17 is what disproved it.** `064005` came in at
0.5013 and 0.5145, above both maxima, doubling both spreads at once. So after three sessions inside
the range I had started treating the range as settled — on three data points, against a quantity
whose whole history in this file is of being revised. **"It has not moved for three sessions" is not
evidence that it has stopped moving**. The multiple relating the two shapes' spreads has now been
revised three times and in one direction every time — 5.05x, 2.81x, 2.04x — so it is not a safer
quantity to quote than the spreads themselves, which is the whole reason the table above states them
as lower bounds and claims nothing about their ratio. What has never changed is the *direction*:
every ratio is below 1.0, on every shape, in every session. Quote that.

Three things this settles that one session could not:

- **Every ratio is a slowdown.** The column is deliberately not called `speedup`, because "0.45x
  speedup" reads as a win and is not one. `slower_by` states it the other way up.
- **`M1000-K1000-N3000` is an identity, not a tie.** Both implementations return byte-identical
  millisecond strings in **every** session. That many independent runs agreeing to the last digit
  is not a close contest — it is the same cuBLAS kernel on both paths with the event timer quantizing
  both to one value. It contributes an exact `1.000` and pulls any geomean toward 1 for a reason that
  has nothing to do with `torch.compile`. The `identical` column compares the raw strings rather than
  parsed floats, because "equal to the last digit" is the actual claim. **This is the only figure in
  the table that has survived every revision**, and the count is given as "all of them" rather than
  pinned, because the number grows every fifteen minutes.
- **The small shape is the volatile one, and a single session can flatter it.** The curated
  `0.453` sits inside a 0.347–0.514 spread — at its 63rd percentile, which is upper-middle and not
  the top — so quoting it alone still makes `torch.compile` look better on that shape than the full
  series supports, but less dramatically than this bullet said when the spread was narrower. The large-shape `1.000` is exact; the medium `0.448` now sits
  mid-range in 0.411–0.501 rather than near the top of a narrow band.

### `on-gpu/block_g4.csv` — the whole block at G4, on silicon, per region

The project's first whole-block G4 result and the strongest block evidence we have. Produced by
`block_g4_rows.py`, which flattens a session's `blk*/diagnostics/latest.json` into one row per
(binding, region, shape). It performs **no arithmetic** — curation must never re-run anything, so
the committed table is the numbers the GPU host actually wrote.

```sh
python experiments/latency/block_g4_rows.py gpu/out/<session> [gpu/out/<session> ...] \
  --out experiments/latency/on-gpu/block_g4.csv
```

**Read `own_binding` before reading anything else.** Each workspace pins one `D`, but G4 evaluates
*every* shape the task binds, so each report also contains the other binding's rows — which are
`assume violated` by construction and are not findings. Only `own_binding = yes` rows are verdicts
about the kernel. Counting the rest as failures roughly doubles the apparent failure count.

**`outcome` has three values, not two**, because a refusal and a wrong answer are different claims:
`pass`, `mismatch` (ran, elements outside tolerance), and `refused` (`numel == 0` with an `error` —
the host entry declined a shape it was not lowered for, which is correct behaviour). Recording a
refusal as a mismatch would manufacture a defect that does not exist.

#### The result: 12 of 12 per session, zero mismatched elements

| binding | own-binding regions | verdicts |
|---|---|---|
| D=1024 | `norm` `qkv` `split` `attn` `merge` `out` | **6/6 pass, 0 mismatched** |
| D=256 | the same six | **6/6 pass, 0 mismatched** |

The committed file carries **nine sessions, 312 rows**: `062004` (the first, two `per-binding`
workspaces, 24 rows) and then every sweep that also produced an `all-bindings` workspace (36 rows
each). Across all nine: **204 `own_binding = yes`, all `pass`; 72 `refused`; 36 off-binding passes.**
Not one `mismatch` anywhere, in any session, at either binding.

**If you tally this file a different way you get a different number, and the paper says 12 of 12.
Both are right; here is the bridge, stated so nobody has to reconstruct it.** Per `per-binding`
session:

```text
raw difftest cases         24 = 12 regions x 2 declared bindings, across the two workspaces
  ok                       16 = 12 own-binding passes + 4 off-binding passes
  refused                   8 = the other binding's shapes, declined by name
own-binding slice          12 = the verdicts that are about a document built for the shape it got
```

`072005` and `073006` each add a third workspace to the same arithmetic. Their `blkall`
contributes **12 rows, all own-binding, all `pass`, 0 refused** — the per-binding pair reaches 12
own-binding verdicts by pinning twice and declining 8 shapes, and `blkall` reaches the same 12 in one
run by resolving every binding to a covering document. **Same verdicts, no refusals needed**, which
is the `--all-bindings` design claim and is now measured rather than argued, in every sweep that has
run it. Whole file: 132 = 84 own-pass + 16 off-pass + 32 refused.

**The flattener now refuses to write a table whose numbers moved between sessions.** Given more than
one session it groups every row by `(workspace, region, shape)` and requires `max_abs_err` to be
**identical**, exiting 1 and naming the disagreeing keys if not. That is the right direction for
*this* table and the wrong one for the G5 table below, which is the point: G4 compares a
deterministic computation against a deterministic oracle, so a repeat that **differed** is a finding
about the kernel; G5 measures wall-clock, so a repeat that **matched** to four digits would be the
suspicious result. The two tables get opposite checks rather than one check applied to both. Across
the committed sessions the check passes on all 36 repeated keys. It was also verified to
*fail*: perturbing one `attn` `max_abs_err` in a synthetic copy under `tmp/` made it exit 1 and name
`blk1024/attn/2x16x77x64x2x2: [0.00048828125, 0.0009765625]`. **An assertion that has never fired is
not known to work**, and this one has now fired on demand. (The synthetic tree goes in `tmp/`, never
in `gpu/out/`, which is evidence.)

The 4 off-binding passes are `qkv` and `out` in each workspace: they bake in nothing, so their one
document covers both bindings and there is no "other" binding for them to refuse. **A raw-case tally
is therefore not a weaker or stronger version of 12 of 12 — it is a count of a different
population**, and mixing them is the easier mistake because they are reconcilable. REPORT nearly
published the 16/8 slice beside the paper's 12 and deleted it instead; two reconcilable-but-
unreconciled counts of one quantity is a trap for a reviewer, who will assume a disagreement where
there is a difference of slicing. Quote `own_binding = yes` rows, or say explicitly which population
you mean. `atol = rtol = 2e-2` on every passing row — no guard was weakened and no
tolerance was moved to get here. `oracle_execution = device`, `oracle_simulated = False` in both
workspaces.

The two headline rows, which were a mismatch and a crash in the previous session:

```text
attn  2x16x77x64x2x2   pass   0/157696 differ, max_abs_err 0.00048828125
attn  1x8x8x32x1x1     pass   0/2048   differ, max_abs_err 0.0009765625
```

**It has reproduced exactly in every session since** — every sweep carrying `blk*` workspaces gives
the same 12/12 own-binding verdicts and the same `attn` figures to the last bit, `0.00048828125` and
`0.0009765625`. Worth stating because the mutation study's own counts do *not* reproduce (see "Which
mismatch counts are reproducible" above): these regions are deterministic computations, so a
bit-identical repeat is the expected result and its absence would have been a finding. **Several of
those sessions are committed here and the flattener now enforces the bit-identity rather than
asserting it** (above), so this sentence is checked by the tool that writes the table.

An earlier version of this paragraph named three sessions individually. That is the enumeration
rule 4 exists to remove: the list was correct when written and stale two sweeps later, while the
claim it was making — *every* such session — needed no revision at all.

#### Reproducibility across independent sessions, stated as its own claim

Both of this project's headline measurements have now been produced **more than once, by
independent sweeps of the same runner on the same host, with no curation step in between**:

| measurement | sessions | result |
|---|---|---|
| whole-block G4, per region per binding | **every** session carrying `blk*` workspaces since `062004` | **12/12 pass, 0 mismatched, every figure bit-identical** |
| mutation study, full gate set | **every** committed `full`-arm sweep since `030008` | **13/13 caught, 0 undecided** |

**Two corrections to an earlier version of this table, both of which change what it is evidence
for.** It first said "four consecutive sweeps", because I counted only the sessions I had curated
rather than the series; REPORT counted the series. And the three sweeps before `030008` report 12,
**not because a gate missed a mutant** but because `m09` came back `harness_error` with an empty gate
and empty codes — the harness itself failed. Reading those three as a weaker detection result, and
the later ones as an improvement, describes a change that did not happen.

**The count reproduces. The attribution underneath it does not, and that is the more interesting
fact.** Within those sweeps:

| sweeps | `m09` | `m11` |
|---|---|---|
| `030008` – `041005` (first five) | G3 `L-TEMPLATE` | **G4 `D-MISMATCH`**, three shapes |
| `043008` onward | **G2 `V-EQUIV`** | **G2 `V-EQUIV`** |

Same 13, different gates. So **"13/13 held across every sweep since `030008`" is evidence about the count only**
— it is not evidence that any per-gate claim held, and ours did not. Any reproducibility sentence
has to say which quantity reproduced.

The migration is worth reading as a result rather than noise: `m11` moved from **requiring a device
difftest** to being refused symbolically at G2 when `V-EQUIV` landed. A defect that needed a GPU to
catch is now caught by reasoning over the document, which is the direction this whole project
argues for — and it is visible only because the sweep ran enough times to show the gate changing
underneath a constant total.

This is a weaker-sounding claim than it is. A result quoted from one run cannot distinguish a
property of the system from a property of that afternoon, and most of what gets published in this
area is quoted from one run — so "it reproduced" is a claim worth making explicitly rather than
leaving as an assumption a reader has to grant.

**It also cost us something to be able to say, and the price is the honest part.** The reason these
reproduced at all is that the `blk` and `mutants` stages run on *every* default sweep rather than
when somebody remembers, and getting the block into that position took eight attempts and a day (see
`docs/gpu-findings.md` §7b). The measurement itself is ~35 s warm. **Reproducibility is a property of
the harness, not of the result** — the same numbers were available on the first day and we could not
have claimed they repeated, because nothing was running them twice.

The contrast with `m05`/`m13` is what keeps this honest rather than self-congratulatory: in the same
artifact set, on the same host, two measurements reproduce to the last bit across four sweeps and two
others have never produced the same number twice. Both facts come from the same runner. Reporting
only the first pair would be a selection, and the second pair is what tells a reader which kind of
claim each number is.

**The D=1024 figure beat a pre-registered criterion.** The derived per-pattern floor for `sdpa` is
`atol_floor = 8.99e-4` and the CPU model predicted ~1e-3; silicon measured **4.88e-4**, inside the
criterion and better than predicted. So there is no second defect underneath the first — which is
what the previous session could not rule out.

**Why the 8 refusals are carried and must not be dropped.** They are the other binding's shapes
being declined *by name* — `assume violated: D == 1024`, or
`this kernel was lowered for head_dim == 64, got 32`. A table showing only the passes loses the
argument: refusing a shape the document does not claim is the per-binding design working, and it is
the same mechanism that makes the passes meaningful.

**`workspace_kind` distinguishes the two kinds of block workspace, and it exists because the next
sweep would have broken the own-binding tally without it.** `blk1024`/`blk256` are `per-binding`:
one document per region, so each reports its own binding's verdicts plus the other binding's
refusals. **`blkall` is `all-bindings`**: a document per region *per binding*, so selection resolves
every binding to a covering document, there is no "other" binding to refuse, and **every row is at
its own binding by construction.** The flattener's `blk*` glob matches both names, and the old
`blk<digits>` rule gave `blkall` an empty `d_pinned`, which compares unequal to every declared `D`
and would have silently marked all twelve of its rows off-binding — zeroing the one tally this file
exists to protect. Caught before it fired: `071008` failed `blkall` for want of an `init` — at
that commit the stage called `block_g4.py` straight from `stage` and nothing created the workspace at
all, so the failure was *no* `init` rather than a failing one, and no directory existed — and **`072005` is the next successful sweep and did produce one** — the column was in place
first, and the twelve rows it would have mislabelled are in this file labelled correctly. An
unrecognised `blk*` name now writes a loud stderr line and leaves `own_binding` blank rather than
inventing a verdict.

**There is a third name, and it is historical rather than current.** Session `041509` carries a
workspace called plain **`blk`**, from before per-binding pinning: one document per region with no
`_d<n>` suffix, and a `difftest` with three rows against six regions. So the corpus-wide pattern is
`blk\d*`, not `blk\d+`, and the flattener classifies it `single-document` with `own_binding` blank —
not `unknown`. The distinction earns its place: a reader who sees `unknown` should suspect a bug in
the flattener, and a reader who sees `single-document` should not. Found by REPORT while hardening
their own `blk*` glob and verified here against `gpu/out/`; their check now also returns the list of
*unrecognised* `blk*` names and requires it to be empty, so a future `blkfoo` fails the check
instead of being quietly mis-sliced into a per-binding tally.

**`document` and `document_sha256` are what make the two `attn` rows legible as two documents.**
Both workspaces call the file `kernels/attn.pkir.yaml`, so the path alone makes `blk1024`'s `attn`
and `blk256`'s `attn` look like two attempts at one thing. The digests say otherwise —
`1ba3da6ec83dbc69` against `2a04073df0190b98` — and they also confirm the scaffolder's
deduplication rule from the other direction: `out` (`2f5026fdb7bb2926`) and `qkv`
(`a52731d62d37e72d`) are **byte-identical at both bindings**, because plain GEMMs bake in nothing.
That is exactly why those two regions pass at both bindings and never refuse: there is only one
document, so there is nothing to decline. `attn`, `merge`, `norm` and `split` all differ.

**Provenance, and it is the point of the exercise.** This is the first block result produced
**through `gpu/run_gpu.sh`**, as the `blk1024` / `blk256` stages. The previous one (`050410`) was
hand-assembled, which is why it has no `summary.csv` and no `env.json`; this session has both, and a
`FAILED` row would now be recorded rather than vanishing. The stage existed to move this result from
"happens when somebody remembers" to "happens every sweep" — six consecutive sessions requested the
default stage list and no block ran, because there was no block stage to request. **Together the two
stages cost 173 s and 149 s.** The result that blocked the project for a day is five minutes of GPU
time once it is reachable at all; every other hour went on the mechanism, not the measurement.

~~What the committed copy says, at each region's own binding — **8 pass, 1 mismatch, 3 refused**:~~

**What the committed copy said when this paragraph was written, from session `050410`. It does not
say this any more — the current tally is below the table.** The run is kept because the paragraphs
after it are about a bug in how this very table was built, and that story needs its data.

| binding | pass | not pass |
|---|---|---|
| D=1024 (`B2 S77 H16`) | `norm`, `split`, `merge`, `qkv`, `out` | **`attn` mismatch**, 153,435/157,696, max err 4.048 |
| D=256 (`B1 S8 H8`) | `norm`, `out`, `qkv` | `attn`, `split`, `merge` **refused** on `head_dim == 32` |

**Current, read from `on-gpu/block_g4.csv` on 2026-12-15 at 21:40: 312 rows over nine sessions,
`pass` 240 / `refused` 72 / `mismatch` **0**, and of the 204 own-binding verdicts, 204 pass.** Not one
mismatch survives anywhere in the table. Per session the own-binding count is 12 for a `per-binding`
workspace (`blk1024` + `blk256`) and 24 where an `all-bindings` workspace (`blkall`) is also present:

| session | workspace kinds | own-binding verdicts | outcome |
|---|---|---|---|
| `062004` | `per-binding` | 12 | 12 pass |
| `072005` | `per-binding`, `all-bindings` | 24 | 24 pass |
| `073006` | `per-binding`, `all-bindings` | 24 | 24 pass |
| `074007` | `per-binding`, `all-bindings` | 24 | 24 pass |
| `075008` | `per-binding`, `all-bindings` | 24 | 24 pass |
| `133005` | `per-binding`, `all-bindings` | 24 | 24 pass |
| `144009` | `per-binding`, `all-bindings` | 24 | 24 pass |
| `145006` | `per-binding`, `all-bindings` | 24 | 24 pass |
| `150004` | `per-binding`, `all-bindings` | 24 | 24 pass |

The `attn` mismatch went because the emitted document now declares its score scale
(`op: scale, operand: 0.125` at `head_dim == 64`, `0.1767766952966369` at 32 — both exactly
`1/sqrt(head_dim)`); `lowering/cuda/sdpa.py:55` is explicit that this scale is a **document** fact and
not a template default, and a missing `1/sqrt(head_dim)` on every score is what 97.3% wrong at worst
`|err|` 4.048 looks like. The `head_dim == 32` refusals went because `--all-bindings` gives each
binding its own document and its own lowered artifact — which is also the only way one workspace can
carry both scale operands. The 72 `refused` rows that remain are the *other* binding's shapes being
correctly declined by a document that does not claim them, which is the gate working.

**The reason this correction exists is worth more than the correction.** The stale sentence was
present tense — "what the committed copy *says*" — attached to a number from one dated run, in a file
whose own curation rules say generated tables get refreshed and archived records do not. It read as
true for as long as the two happened to agree, and nothing in the repo would have flagged the day
they stopped. A dated clause ("as of session X") would have aged visibly instead of silently.

`oracle_execution = device` and `oracle_simulated = False` on every row, so these are real device
measurements rather than simulator output, and `start = unfused` confirms the plan is the unfused one
rather than the fused three-region arm. Those three columns are carried per row precisely so that a
later reader does not have to take any of it on trust.

**The bug this table had for about ten minutes, recorded because the next person will reach for the
same thing.** The first version decided `own_binding` by testing whether the pinned `D` appeared in
the shape string. It printed **"6 pass, 0 mismatch, 0 refused"** — a clean sweep. It was wrong:
`qkv`'s D=1024 shape is `154x1024x3072` and contains the literal, but `attn`'s is `2x16x77x64x2x2`
and `merge`'s is `2x16x77x64`, which express the *head* dimension and not `D`. So the test classified
the one real failure as off-binding and **deleted the project's only block-level defect from the
block's own summary table.**

Nothing would have caught it. There was no exception, no empty file, no count mismatch — just a
plausible table that happened to be a lie. It was caught only because the raw reports had been read
by hand an hour earlier, which is not a method. **The tell is the one worth remembering: a
convenient number that agrees with no measurement you took yourself.** A clean sweep on a run already
known to contain a 97.3% mismatch should have been unbelievable on its face.

The fix is to read the binding order out of `task.yaml` (`block_v0` declares D=1024 then D=256) and
map by row position, since G4 evaluates bindings in declared order. If the row count ever stops
matching the binding count the script writes a loud warning to stderr and leaves `own_binding`
**blank** rather than guessing — a blank column is a question, a wrong column is an answer.

**Provenance, stated rather than filled in.** This is the one `on-gpu/` artifact that does **not**
carry its session's `env.json`, because the session does not have one: `gpu/out/20261215-050410-*`
contains only the two workspaces, having been assembled by hand rather than by `gpu/run_gpu.sh`
(which writes `env.json` and `summary.csv`, but has no block stage to invoke). What *is* recoverable
from the artifacts is in the table: `start`, `created`, and the oracle fields. The commit is **not**
recoverable from the session — it is attested by the GPU box in `gpu/TASKS.md` and commit `313b5e8`
as `1fa3a29`, which is a weaker kind of evidence than a self-recorded `env.json` and is labelled
that way here rather than promoted to one. Rule 3 below: do not invent provenance.

### `on-gpu/block_g5.csv` — the whole block **admitted**, timed on silicon

Session `20261215-072005` produced the project's **first admitted whole-block workspace**, and
**every sweep since that has run `blkall` has reproduced the admission**: each is `verdict:
admitted`, `gate: timing`, **0 diagnostics**, oracle `{"backend": "cuda", "runner": "lowered CUDA
extension", "execution": "device", "simulated": false}`, and `timing_source: {"estimated": false,
"measured": true, "source": "cuda-events"}`.
Flattened by `block_g5_rows.py`, which performs no arithmetic beyond copying fields:

```sh
python experiments/latency/block_g5_rows.py gpu/out/<session> [gpu/out/<session> ...] \
  --out experiments/latency/on-gpu/block_g5.csv
```

**Pass every session you have.** The admission reproduces; **the timing does not**, and one session
of it cannot be told apart from a property of that session.

**`workspace_kind` is `all-bindings` in every row, and that is a gate outcome rather than a curation
choice.** A sweep that runs the `blk` stages produces three workspaces — `blk1024`, `blk256`,
`blkall` — and only the last can appear here. The two `per-binding` workspaces carry one document per
region, G4 evaluates *every* binding the task declares, so each is `verdict: rejected` at
`gate: difftest` with **`metrics.timing: null`**; checked on `145006` and again on `150004`, in both
sessions `blk1024` and `blk256` are `rejected`/`difftest`/4 diagnostics/`timing: null` while `blkall`
is `admitted`/`timing`/0 diagnostics with 6 timed regions. `block_g5_rows.py` returns `[]` for a
workspace with no `metrics.timing` and writes a line to stderr saying so. **A per-binding workspace
is not excluded from this table; it never reached the gate the table reports.** Those workspaces are
where `block_g4.csv`'s per-binding rows come from, which is why the sibling table carries nine
sessions where this one carries eight.

**Both `on-gpu/` block tables regenerate byte-identically from the committed tools and the archived
sessions** — checked 2026-12-15 by writing each to a scratch path and `cmp`-ing against the committed
copy: `block_g4.csv` from the nine `blk*` sessions and `block_g5.csv` from the eight `blkall`
sessions both came back `IDENTICAL` (re-checked 2026-12-15 at 21:40, through `150004`).
So a reader with this repo can rebuild them without the GPU box and
without trusting the curation step. Worth stating explicitly because §5.1's other rules are all about
what must **not** be regenerated (a session's reason string, a `gpu/out/` artifact); these two files
are the opposite case, and the distinction is that they are *derived from* the archive rather than
*part of* it.

#### What reproduced: admission. What did not: the speedup.

Reported `geomean_speedup`, with its coverage, and the per-binding geomeans **over the four regions
timed in every session** (`qkv`, `attn`, `merge`, `out`) so the columns are comparable:

All eight are `admitted` · `timing` · **0 diagnostics**.

```text
                    072005 073006 074007 075008 133005 144009 145006 150004
geomean as reported 1.2746 1.1742 1.2943 1.7427 1.6099 1.4384 1.6497 1.5894
rows counted / 12        8      8      8     10     12     12     12     12
D=1024, common 4    1.0057 0.8682 0.9751 1.0319 1.0105 0.9944 1.0094 0.9965
D=256,  common 4    1.6155 1.5880 1.7181 1.8087 1.7615 1.4146 1.7662 1.7998
```

**The reported geomean is not comparable across the three coverage regimes** — its denominator went
8 rows to 10 when `split` began timing, and 10 to **12** when `norm` got a baseline. The two
"common four" rows are the comparable ones, and over them the last four sessions are unremarkable:
`1.0105`, `0.9944`, `1.0094` and `0.9965` all sit inside the `0.8682–1.0319` the first four already
spanned. **Four sessions at 12 of 12 have not widened the comparable column at all** — which is the
strongest thing this table can say and is a statement about the *four common regions*, not about the
reported geomean, whose 1.1742–1.7427 span is mostly its denominator changing.

**`133005` is the session that closes the coverage gap, and it is a genuine advance rather than
another draw.** Commit `786f8e3` ("G5: the norm region gets a latency baseline, in the activation
dtype") is an ancestor of that session's head `d90e380` and **not** of `075008`'s `3a11883c`
(`git merge-base --is-ancestor`), so this is the first and only committed session in which `norm` has
a `torch` reference at all. It reports `norm` at **0.5395** (D=1024) and **2.4572** (D=256) — and the
D=1024 figure was then the **lowest** per-region speedup anywhere in this table, below `attn`'s 0.5574
floor; `150004` has since taken that floor lower still, to **0.5029**. Two consequences this file has to state rather than leave to be inferred: **no session reports
8 or 10 of 12 any more as an invariant** — the honest statement is that coverage went 8 → 10 → 12 as
two harness gaps closed — and at D=1024 the count of timed regions slower than eager is now **three**
(`qkv` 0.8437, `attn` 0.7243, `norm` 0.5395), not two. "Two regions are *reproducibly* slower"
remains true and is the stronger claim: `qkv` and `attn` reproduce across all eight sessions, while
`norm` has now been compared four times and reproduces its *sign* in all four (0.5029, 0.5395, 0.5496,
0.6276) but nothing about its magnitude.

The harness figure was recomputed here from the per-region rows in every session and matched to the
last digit, so the differences are measurement, not arithmetic. **An earlier version of this section
quoted `072005` alone and called D=1024 "parity, not a win". Over the common four regions that
geomean is below 1.0 in two of the four sessions and within 3% of 1.0 in the other two** — so the
claim had to be withdrawn one session after it was written. It is
left here rather than deleted because it is the same mistake this file has now made three times: a
timing number quoted from one run is a property of that run (see the compile-ratio excursion above,
where a published floor broke on the twenty-first session).

**The G4 numbers in the sibling table are bit-identical across sessions and these are not, and that
is expected rather than contradictory.** G4 compares a deterministic computation against a
deterministic oracle, so a repeat that *differed* would be the finding. G5 measures wall-clock on a
shared desktop GPU, so a repeat that matched to four digits would be the suspicious result. The two
tables are different kinds of claim and must not be cited as if they had the same strength.

#### What survives every session, per region

```text
region binding   min     max    max/min   n
attn   D=1024  0.5574  0.8012   1.44x     8   <-- below 1.0 in every session
attn   D=256   1.2755  1.8838   1.48x     8
merge  D=1024  1.1347  1.7981   1.58x     8
merge  D=256   1.0151  1.8152   1.79x     8
norm   D=1024  0.5029  0.6276   1.25x     4   <-- baseline added at 786f8e3; 4 sessions have one
norm   D=256   2.3145  2.4572   1.06x     4   <-- baseline added at 786f8e3; 4 sessions have one
out    D=1024  1.0484  1.0652   1.02x     8   <-- the tightest row in the table
out    D=256   1.4387  1.9652   1.37x     8
qkv    D=1024  0.8132  0.8542   1.05x     8   <-- below 1.0 in every session
qkv    D=256   1.5134  2.0401   1.35x     8
split  D=1024  3.4201  4.8145   1.41x     5   <-- timed only since b720aeb
split  D=256   4.4667  5.7941   1.30x     5   <-- timed only since b720aeb
```

These are **lower bounds on the spread, not converged ranges** — eight sessions, stated as eight,
with an explicit `n` per row because two of the six regions have fewer. Refreshed 2026-12-15 at
21:40 with `150004`, which is the curation cutoff (see §5.2). **Over the previous refresh six of the
twelve rows widened and the two the paper leans on split**: `attn` at D=1024 is still exactly
`0.5574–0.8012` after three more sessions, while `qkv` at D=1024 went `0.8432–0.8465` (1.00x) →
**`0.8132–0.8542` (1.05x)** — see the correction below, which is the most important paragraph in this
section. `150004` then widened four more rows (`norm` D=1024 to 1.25x, `out` D=256 to 1.37x, `qkv`
D=256 to 1.35x, `split` to n=5) and widened **none** of the three the paper actually quotes.

**Correction 2026-12-15: `qkv` at D=1024 was quoted here at a 0.4% spread, and that band was five
sessions clustering rather than a property of the measurement.** `144009` broke it high (0.8542) and
`145006` broke it low (0.8132). Decompose the ratio over all eight and the reason is visible:

```text
             min       max      spread
ours      0.05406   0.05767     6.67%
torch     0.04566   0.04867     6.60%
RATIO     0.8132    0.8542      5.04%        corr(ours, torch) = 0.861, n = 8
```

**An eighth session (`150004`, 0.8480) landed inside this band and moved none of its four numbers**,
which is what a band looks like once it is wide enough to be honest rather than lucky.

**Both components vary by about 6.6% session to session and they are strongly correlated, because
host load moves both.** That correlation is *why* the ratio is tighter than either part — and it is
nowhere near 0.4%. The 0.4% figure survived five sessions because those five happened to be drawn
from one load regime; the two that broke it moved in *opposite* directions, which is also why
neither magnitude alone identifies the mover. **At `144009` it is not that `torch` rose** — `074007`
has a higher `torch_ms` (0.04867) and sits *in* band because ours rose with it. What moved the ratio
was the pair decoupling: ours to its minimum while `torch` went up 1.1%. **A ratio band of this kind
should never have been quoted at two significant figures off five sessions**, and the lesson
generalises past this row: when a published figure is a ratio, the spread to interrogate is the
spread of the *components* and their correlation, not the spread of the quotient.

`qkv below 1.0 in EVERY session` survives at **8/8** and is what should be quoted.
What they support:

* **At D=1024 the two compute-heavy regions are below 1.0 in every one of the eight sessions**, and
  **neither is now tight enough to quote as a point.** `qkv` is 0.8132–0.8542 (5.04%) and `attn` is
  0.5574–0.8012 (1.44×). Both belong in a claim about *direction*; neither belongs in one about how
  much slower. This is a change from what this section said at five sessions, when `qkv` was quoted
  as a point.
* **`out` at D=1024 is now the tightest row in the table**: 1.0484–1.0652, a **1.02× spread over all
  eight sessions**, and it has held through the `split` timing fix, the `norm` baseline landing and
  the two load excursions (`133005`, `145006`) that moved other rows.
  It is the only per-region figure here with any claim to being quotable as a number — **and the
  thing that makes it worth more than `qkv`'s old 0.4% is not that it is tighter but that it has
  been perturbed and held.** It is also the least interesting result in the table, being parity.
* **Everything else is a direction or a range.** After the `qkv` correction, no row at D=1024 except
  `out` is stable enough for two significant figures.
* **`merge` is the volatile region among the four**, 1.58–1.79× spread at both bindings in the same
  direction, always above 1.0.
* **At D=256 every timed region is faster in every session** — 1.02 at worst, 5.79 at best. Nothing
  there is close, and `norm`'s three comparisons (2.3145–2.4572) land inside that pattern rather
  than against it.
* **`norm` at D=1024 is slower in all four sessions that can compare it**: 0.5029, 0.5395, 0.5496,
  0.6276. Four observations spanning 1.25× — a reproducing *sign*, not yet a magnitude, and the
  spread is **not ours**: our kernel sits at 0.139837–0.142920 ms (2.2%) across all four while
  torch's reference moves 0.070472–0.089692 ms (27%). The region's speedup range is its *baseline*
  moving. Read the same way, `norm` at D=256 is a 1.06× speedup band sitting on a `kernel_ms` that
  itself spans 0.030618–0.033625 (9.8%) — the band is tighter than its own numerator.
* **`split` is the fastest region in the table, on five observations, and it is not tight.**
  3.4201–4.8145 at D=1024 and 4.4667–5.7941 at D=256, a 1.41× and 1.30× spread. At two sessions this
  row read "agreeing to 1%"; three more sessions took it to 41%. It is a copy against a copy either
  way (see below), so the magnitude was never the point — but the 1% was another five-session
  clustering, caught here at n=2 rather than n=5.
* **`norm` at D=1024 is the slowest row in the table.** 0.5029 at its worst — our kernel 0.1401 ms
  against torch's 0.0705 ms, i.e. **1.99× slower** — and 0.6276 at its best. No baseline existed
  before `786f8e3`, so four of the eight sessions can compare it.

**The strongest honest summary is therefore not the geomean at all**: at the binding the block's
shape table is written over, **two of the six timed regions are reproducibly slower than eager**
(`qkv`, `attn`) and a third (`norm`) is slower in all four sessions that can compare it, `out` is
just above parity, `merge` is faster but volatile, `split` is much faster on five measurements that
span 41%, and the aggregate over the regions common to every session straddles 1.0. The
gain is real at D=256, where the tensors are small
enough that torch's own launch overhead dominates — the same launch-overhead effect the fused
baselines use against us, pointed the other way.

#### The two remaining caveats

**The geomean covers 8 of 12 rows in the first three sessions, 10 of 12 in `075008`, and 12 of 12 in
`133005`, `144009`, `145006` and `150004`** (`contributes_to_geomean`) — it is **not** "8 of 12 in every session so far", which is what
this paragraph said until the fourth session landed, and **not** "never all 12", which is what it said
until the fifth. Both `norm` rows carry `torch_ms: null` in the first four and a real baseline from
`133005` on (`786f8e3`); the two `split` rows carried a `TypeError` until `b720aeb` and time from
`075008` on. **So the coverage gap is now closed, and the honest statement is a trajectory rather than
an invariant: 8 → 10 → 12 as two independent harness gaps closed, five hours apart.** Note what that
costs the caveat below — it is now a statement about the first four sessions, not about the table,
and `144009`/`145006`/`150004` have since joined `133005` at 12 of 12.
**In those four the exclusions were not a random sample and were biased toward us**: `split` and `merge` are the two
layout regions that do a full round trip through global memory, so they are among the rows most
likely to be slow — and in the first three sessions `split` was excluded while `merge`, the volatile
region that carries the headline, was counted. A geomean that drops one of the two expensive regions
and keeps the other is not a whole-block number.

**The bias ran the opposite way to the one we argued, and the correction is worth more than the
caveat.** We reasoned that excluding `split` biased the geomean *upward* because a global round trip
must be slow. When `split` finally timed it was **4.7668 and 4.4667, the two fastest rows in the
table** — because its `eager_layout` baseline is a reshape/permute/contiguous that pays the same
round trip, so the ratio is a copy against a copy. The exclusion was biasing the figure *downward*.
The reasoning error is the one `speedup_is_vs` exists to prevent: **an absolute cost and a ratio
against a baseline paying the same cost are different quantities.** The conclusion survives anyway —
a geomean over "the rows that happened to work" is not a whole-block number regardless of which way
the omission leans — but it survives for a reason we had not established when we first wrote it.

**These are per-region speedups and are not comparable to the whole-block baselines**
(`speedup_is_vs`). Every `speedup` is a region against **its own** torch equivalent. The report
contains **no whole-block aggregate at all** — `metrics.timing` is keyed by region only — so there
is nothing here to put beside the ~0.24 ms `sdpa` / `compile` figures in `block_latency.csv`. A
fused flash-attention kernel beats `split` + `attn` + `merge` *as a sequence*; beating each of them
separately is a different and much weaker claim. Summing the D=1024 regions that timed gives
0.2668 ms in `072005`, and that figure is **not published as an end-to-end number** here: it is
missing `split` entirely and models no launch gaps and no fusion.

**What this does to a pre-committed expectation.** The standing prediction on this track was that a
six-region block — six launches plus two global round trips — would come out *substantially slower*
than the fused ~0.24 ms baselines. On one session that looked wrong; on two it looks **partly borne
out at the binding that matters**, because `qkv` and `attn` at D=1024 are reproducibly below 1.0.
It still cannot be scored as stated, because it was a prediction about an **end-to-end** quantity and
there is no end-to-end timing in the report. The first version of this paragraph said the prediction
was "wrong, in the unusual direction" on the strength of a single session; that was premature in
exactly the way the prediction itself was, and is corrected here rather than quietly dropped.

**Two harness gaps this table exposes**, both routed and neither patched here (`src/` is not ours):

* **`split` is not timed at either binding.** `difftest/groups.py::time_group` calls
  `_arity_error(case, declared, group)`, which is `_call_args(...)[1]` — it keeps the *error* and
  discards the *arguments* — then invokes the kernel with `partial(fn, *case.inputs)`. `split`
  declares `("qkv", "B", "H")` against a group arity of 1, so the built arguments are needed and
  thrown away, and the extension gets one tensor where it wants `(tensor, int, int)`. Hence
  `TypeError: split(): incompatible function arguments`. **G4 passes `split` 12/12 because the two
  difftest call sites use `_call_args` correctly**; only the timing path does not. The `torch_ms`
  baseline must keep `case.inputs` — it takes the group's tensors, not the lowered entry's shape
  params — so the fix is to the kernel call only.
* **`norm` has no eager baseline.** `GROUP_BASELINES` keys on op-kind tuples and holds
  `("rmsnorm", "linear")` but not `("rmsnorm",)`, and the block's `norm` region is a standalone
  `("rmsnorm",)`. So `torch_ms: null` was **structural and honest, not a measurement failure**.
  **Fixed at `786f8e3`**, which added `("rmsnorm",): eager_rmsnorm` — deliberately *not*
  `group_rmsnorm`, the fp32 correctness oracle, because timing against the oracle would hand the
  baseline twice the arithmetic and flatter the kernel by exactly that much. (This track had
  suggested `group_rmsnorm` on the grounds that the sibling entries are all `group_*`/`eager_*`
  forms; that was the wrong reason to pick it, and the fix is better than the suggestion.)

**Both are now fixed** (`b720aeb`, `786f8e3`) and `20261215-075008` is the first session to carry
the `split` fix: it reports `geomean_coverage: {"rows_counted": 10, "rows_total": 12, "excluded":
{"no-baseline": ["norm/154x1024x1024", "norm/8x256x256"]}}` — 10 and not 12 because that sweep
predates the `norm` half.

#### I predicted this would push the geomean down. It went up, and the reason is a caveat I wrote myself.

I said the geomean would move "probably downward, since `split` is one of the two round-trip
regions". **`split` came back at 4.7668 and 4.4667 — the two fastest rows in the entire table** —
and the reported geomean rose from 1.17–1.29 to **1.7427**.

The error is precise and worth naming: I reasoned that a region doing a full round trip through
global memory would be *slow*, which is true in absolute terms and irrelevant here, **because its
baseline does the same round trip.** `eager_layout` is a reshape/permute/contiguous in torch — also
a full copy — so `split`'s speedup measures our copy kernel against torch's copy kernel, not a fused
kernel against an unfused one. That is exactly what the `speedup_is_vs` column in this file exists to
say, and I violated it in my own prediction two sections after writing it. **An absolute cost and a
ratio against a baseline that pays the same cost are different quantities.**

**The headline geomean jump is mostly an artifact of the denominator changing**, which is why this
table reports per-binding geomeans over a *fixed* region set. Over the same four regions as every
earlier session, D=1024 reads 1.0057 · 0.8682 · 0.9751 · **1.0319** — `075008` is unremarkable. The
1.7427 and the 1.4014/2.1672 per-binding figures are over five regions and **are not comparable to
the four-region numbers above them**. Any comparison across the fix must fix the region set first.

**What did not change is the part that matters, and it is a stronger kind of evidence than the
repeats.** `qkv` at D=1024 came back **0.8436** and `out` came back **1.0631**, inside 1.0484–1.0652
— **through a harness change that moved everything else in the table.** (The `qkv` band this
sentence originally cited, 0.8432–0.8465, has since been withdrawn: two later sessions took it to
0.8132–0.8542. `0.8436` was inside the old band and is inside the new one, so the perturbation
argument here is unaffected — but it is now an argument about `out`, which is still tight, rather
than about both.) The distinction is worth stating in full, because it governs how much any "it reproduced"
sentence in this file is worth: *an invariant that survives a perturbation is evidence about the
quantity; one that survives repetition is mostly evidence about the pipeline.* Four identical runs
of an unchanged pipeline mainly establish that the pipeline is deterministic. One run in which the
measurement apparatus changed underneath, and two numbers held anyway, says something about the
numbers. `attn` at D=1024 widened to 0.5574–0.8012, a **1.44× spread**, which strengthens rather
than weakens the ruling that its sign is quotable and its magnitude is not.

**Every geomean in this table remains an upper bound on what a complete one would say**, now for the
`norm` rows only.

### `cost_model.csv`

`nomad cost` output as a table — a **formula**, not a measurement. Every row carries
`estimated=true`. On `trn2` this is also what G5 itself reports (§6: "`trn2`: cost-model estimate,
marked `estimated`"), so it is the trn2 half of experiment 1 until NEFF timing lands.

| column | meaning |
|---|---|
| `task`, `device`, `model`, `shapes` | workspace provenance and the bound shape set |
| `group`, `status` | plan group and whether the cost model could estimate it (`ok` / `unsupported` / `symbolic`) |
| `M`, `N`, `K`, `tile_m/n/k` | the GEMM and its tile |
| `flops`, `bytes_per_block` | `2·M·N·K`, and bytes moved per block |
| `shared_bytes`, `register_bytes` | static footprint per block |
| `occupancy_hint` | blocks per parallel unit; **empty when the DeviceSpec omits the terms it needs** (`docs/portability-contract.md` §7 — null, never a guess) |
| `note` | why a group has no estimate |

---

## 3. `portability/` — experiment 3

```sh
uv run python experiments/portability/retarget.py --to trn2 --out results/portability
uv run python experiments/portability/retarget.py --to sm86     # no-op retarget: self-test
uv run python experiments/portability/retarget.py --to trn2 --device-spec path/to/spec.yaml

# the fused region, as its own task: writes retarget_norm_qkv*.csv instead of retarget*.csv
uv run python experiments/portability/retarget.py --to trn2 --task norm_qkv
```

`--task` selects the region under test. The default is the tiled GEMM and lands in
`retarget.csv` / `retarget_summary.csv`; `--task norm_qkv` is the RMSNorm-fused-into-GEMM region and
lands in `retarget_norm_qkv.csv` / `retarget_norm_qkv_summary.csv`. The two tasks share every column
and every arm, so the files are directly comparable — which is the point, because the fused region is
where the portable spelling stops being sufficient (below).

Builds an admitted `sm86` workspace, writes the target `DeviceSpec` over `devicespec.yaml` **and
nothing else**, re-pins the harness hash set, then runs every gate in its own fresh process. Files
changed and PKIR edits are **counted** by hashing `plan.yaml`, `kernels/*.pkir.yaml` and
`devicespec.yaml` before and after — never asserted. Harness bookkeeping (`run.json`, `log.jsonl`,
`diagnostics/`, `snapshots/`, `lowered/`) is excluded because it changes on every check.

Three arms, because the answer depends on how the admitted region spelled itself:

| arm | preparation (applied on `sm86` and re-admitted there first) |
|---|---|
| `as-scaffolded` | none — `placement:` keyed by `sm86`, buffers using physical tier names, which is what `nomad scaffold` emits today |
| `default-placement` | `placement:` re-keyed to the reserved `default` (`portability-contract` §3) |
| `portable` | `default` placement **and** buffer tiers renamed to portable roles (`shared`→`scratch`, matmul accumulator→`accumulator`, `portability-contract` §2) |

Preparation edits are authoring cost, not retarget cost, and are reported on their own row.
After the swap, if a gate rejects, the runner applies the minimal repair the diagnostic calls for
(`placement-rekey` for `S-PLACEMENT`, `tier-roles` for `S-CAPACITY`/`S-CAPABILITY`) and re-measures,
so the table reads as a cost ladder rather than a pass/fail.

**`source-recheck` rows: how a retarget is told apart from a fork.** A repair that gets the region
admitted on the target is only a *retarget* if the repaired document is still admitted on the device
it came from. Otherwise it is a **fork** — two documents that have to be maintained separately — and
reporting it as a one-file retarget would be false. So after each repair the runner swaps the
*source* DeviceSpec back and re-runs that arm's baseline gate on the repaired document. The row
records what the source device now says:

- **No rejection** (`first_rejecting_gate` empty, reason `the repaired region is still admitted on
  sm86: one workspace`) — a genuine retarget. One document covers both devices.
- **A rejection** — a fork. The repair bought the target at the cost of the source, and the row names
  the code that broke: `S-PLACEMENT` when re-keying `placement` to the target left no entry for the
  source, `L-TEMPLATE` when a buffer the source's template needed in registers was moved to scratch.

The GEMM task gained three such rows (`retarget_summary.csv`): two `as-scaffolded` placement-rekey
rows that break the source with `S-PLACEMENT`, and one `default-placement` `tier-roles` row that does
**not** — the contrast case, and the only phase in either task that is a retarget by this test.

### `retarget.csv` / `retarget_summary.csv`

| column | meaning |
|---|---|
| `arm`, `from_device`, `to_device` | which spelling, and the retarget direction |
| `phase` | `baseline-<device>`, `retarget-devicespec-only`, `retarget-after-<repair>[+<repair>]`, `source-recheck-after-<repair>[+<repair>]` |
| `gate`, `verdict`, `codes`, `exit`, `status` | per-gate outcome, each from its own process |
| `files_changed`, `files_changed_list` | **measured** count and names, relative to the admitted baseline |
| `pkir_edits` | of those, how many are `kernels/*.pkir.yaml` — the number the proposal wants at 0 |
| `plan_edits` | of those, how many are `plan.yaml` |
| `reason` | the harness's first diagnostic, or why a phase was skipped |
| `workspace` | the run tree |

`retarget_summary.csv` collapses each (arm, phase) to one line and adds `deepest_admitted_gate`,
`first_rejecting_gate`, `first_rejecting_codes` and `undecided_gates`.

The headline — **files changed = 1, PKIR edits = 0** — is the `portable` arm's
`retarget-devicespec-only` row. Read it next to `first_rejecting_gate`: the *mechanics* of the swap
cost one file, which is a separate question from whether the retargeted region is admitted.

### What the fused arm measured, stated as the mixed result it is

`retarget_norm_qkv_summary.csv` must not be read as a clean win. The portable spelling does what it
claims on the mechanics and then the region is rejected anyway, for a reason that is not a
portability defect. Both halves are in the table:

- **The portable arm retargets for 1 file changed, 0 PKIR edits, 0 plan edits**, and `S-PLACEMENT`
  drops out of the rejection set entirely — compare `as-scaffolded`'s `S-CAPACITY|S-PLACEMENT` with
  `portable`'s bare `S-CAPACITY` on the same `retarget-devicespec-only` phase. That is the
  `portability-contract` doing exactly what it is for.
- **It is admitted only to `G0` on trn2, and rejected at G1 with `S-CAPACITY`.** The fused region
  declares five `register`-role buffers totalling **33,024 B** (`examples/norm_qkv.pkir.yaml`), and
  trn2's `register` role is **256 B** of engine-sequencer scalars.

**That rejection is not a portability leak and must not be filed as one.** The two devices do not
disagree about how to *spell* the region; they disagree about whether 33 KB of per-tile register
state exists at all, and on trn2 it does not. No re-keying fixes that, which is why the `tier-roles`
repair reports `no PKIR field matched, so no minimal edit exists; this rejection is not a re-keying
problem` rather than silently counting an edit.

The `register`→`scratch` repair then reaches **G2 on trn2** and **breaks sm86's G3** (`L-TEMPLATE`,
reason `register f32`) — so by the `source-recheck` test above it is a **fork, not a retarget**, and
is reported as one. The full reasoning is `docs/blockers.md` §B8; it is not restated here.

---

## 4. `ablation/` — experiments 2 and 4

```sh
uv run python experiments/ablation/run_ablation.py --out results/ablation
uv run python experiments/ablation/run_ablation.py --out results/ablation --agent   # spends tokens
```

Four cells: `mode ∈ {graph, kernel}` × `gates ∈ {full, tests-only}`. `mode: kernel` requires a
concrete start plan (§8), so each kernel cell starts from the graph cell of the same `gates`
setting, admitted first.

Two halves, kept apart because only one needs a model:

- **configuration** (default): what each cell permits and rejects with no agent at all — which gates
  run, which files the agent may edit, where the start state lands. Runs anywhere.
- **agent** (`--agent`): drives `nomad agent` and records status, steps and tokens. Needs an
  OpenRouter key and spends tokens. Without a key the agent columns are `unavailable` with the
  reason, never a guessed step count. `--agent-max-tokens` defaults to 16000, not the CLI's 4096:
  4096 is empirically too small for the default reasoning model, which spends it all on reasoning
  and returns no content.

### `ablation.csv`

| column | meaning |
|---|---|
| `cell` | `<mode>/<gates>` |
| `mode`, `gates`, `start` | the `task.yaml` knobs under test |
| `agent_editable` | files the agent may edit in this cell — **read back** from the workspace's own read-only hash set, not assumed. This is the action-space difference experiment 4 is about |
| `agent_read_only` | the hash-pinned files; `nomad check` exits 2 if one of them changes |
| `gate`, `gate_enabled` | the gate probed, and whether this `gates` setting runs it at all |
| `verdict`, `codes`, `exit`, `status` | per-gate outcome; `not-applicable` means the cell disables that gate by configuration, which is different from the gate passing |
| `agent_status`, `agent_steps`, `agent_tokens` | `nomad agent` result, or `unavailable` |
| `reason` | the harness's first diagnostic, or why a cell/gate is not applicable |
| `workspace` | the run tree |

---

## 5. Reproducing the committed tables

```sh
export TMPDIR=/fsx/mosajid/projects/nomad/tmp
uv run ruff check experiments
uv run python experiments/bug_injection/run_study.py  --out results/bug_injection
uv run python experiments/portability/retarget.py --to trn2 --out results/portability
uv run python experiments/latency/cost_model.py   --out results/latency/cost_model.csv
uv run python experiments/latency/block_latency.py --out results/latency/block_latency.csv
uv run python experiments/ablation/run_ablation.py --out results/ablation
cp results/bug_injection/{mutants,summary,gate_delta}.csv results/bug_injection/host.json \
   experiments/bug_injection/
cp results/portability/retarget{,_summary}.csv experiments/portability/
cp results/latency/{cost_model,block_latency}.csv experiments/latency/
cp results/ablation/ablation.csv experiments/ablation/
```

`bug_injection/run_study.py` and `latency/block_latency.py` exit non-zero when a table contains no
usable result (a mutant was admitted, or no latency row could be measured), so they are safe to run
in CI as a smoke test.

**`portability/retarget.csv` cannot be byte-compared across runs, so a divergence report naming it
is not evidence of staleness.** It carries a `workspace` column recording the directory each phase
ran in, and that path is different every time. Checked 2026-12-15 by re-running the runner: the raw
and curated copies differ in `workspace` **and in no other column** — 30 rows, every gate, verdict,
diagnostic and file-count field identical. Diff it by column, not by `cmp`, before concluding
anything about it.

**And the column is provenance you cannot follow from a clone, in either copy.** The committed table
names `tmp/portable-fused/e3-gemm/...`; a re-run names `results/portability/ws-<UTC-timestamp>/...`.
Both roots are gitignored (`.gitignore:22` and `:15`), and the committed one **no longer exists on
this host** — so the `cp` above swaps one unresolvable path for another rather than degrading a good
one, which is the weaker and more accurate claim. `--keep` preserves a run's workspaces, but only
under those same ignored roots. Treat the column as a within-session breadcrumb and nothing more.

*(An earlier version of this note asserted that the committed paths "point at a kept workspace" and
that copying would therefore degrade them. That was written without checking either root's ignore
status or whether the directory still existed; both checks take one command and both came back
against it. Corrected rather than deleted, because the wrong version is the more intuitive one and
the next reader is likely to arrive at it too.)*

`retarget_summary.csv` has **no** `workspace` column and therefore *can* be compared — and it was
genuinely stale, carrying 9 phase rows against the curated 12, missing all three `source-recheck-*`
rows. A re-run of the documented command above fixed it; the two are now byte-identical. **For a
real divergence the repair is a re-run, never a copy in the other direction.**

The tables listed above were produced on a host with **no CUDA runtime** — see
`bug_injection/host.json`. Nothing in any runner needs to change to run them on a GPU; §5.1 is where
the output of that run goes.

### 5.1 Curating a GPU session

The GPU box runs the same runners through `gpu/run_gpu.sh` and pushes raw output to
`gpu/out/<timestamp>-<host>/` (it may push `gpu/` and nothing else — `gpu/README.md`). Curating a
session is a copy into an `on-gpu/` subdirectory, never over the GPU-less table:

```sh
RUN=gpu/out/20261215-025134-DESKTOP-B4P9GC3          # or: tail -3 gpu/out/LATEST.md
mkdir -p experiments/{bug_injection,latency,portability}/on-gpu
cp $RUN/mutants/{mutants,summary,gate_delta}.csv $RUN/mutants/host.json \
   experiments/bug_injection/on-gpu/
cp $RUN/{block_latency,baselines,qkv_baselines}.csv experiments/latency/on-gpu/
cp $RUN/portability/retarget{,_summary}.csv          experiments/portability/on-gpu/
for d in bug_injection latency portability; do cp $RUN/env.json experiments/$d/on-gpu/; done
uv run python experiments/latency/gpu_gates.py --session $RUN \
   --out experiments/latency/on-gpu/qkv_g4_g5.csv
```

`gpu_gates.py` accepts `--session` more than once, which is how `qkv_g4_g5.csv` carries repeats of
the same three shapes rather than one session's triple: the G5 speedup at `128x1024x3072` moved
0.963 / 1.034 / 0.963 across the first three, so one session alone would have made parity look like a
3.4% win or a 3.7% loss depending on which one you quoted.

~~**This table is itself behind, and by more than any other on-gpu table has been.** It carries
**33 rows over 7 sessions** (`023650`–`033005`). **28 sessions have produced a `qkv_proj` G5 timing
row**, and passing all of them to the same generator yields **96 rows / 32 draws per shape**.~~ The
sentence above said "currently carries three repeats", which was true two refresh generations ago —
the count has been wrong in this file through two of them, because nothing recomputes it. See the
routing note in `docs/gpu-findings.md` §1 before regenerating: the refresh moves figures the paper
pins, so it is not a safe unilateral `cp` the way `compile_sessions.csv` was.

**Caught up 2026-12-15 at 21:40: the table now carries 108 rows / 36 draws per shape over 32
sessions**, `023650`–`150004`. The struck text above is the third generation of this same count
being wrong in this file; it is struck rather than deleted because the pattern is the point. The
refresh is still **not** a safe unilateral regeneration — it moved four registered expectations in
`report/check_numbers.py` and the per-shape draw counts the paper quotes — so it was staged,
measured against the checker, and handed to the report track to decide the prose before landing.
Note what moved and what did not: at `1000x1000x3000` only `n` changed across the first refresh
(32 → 33; range `1.096–1.127` untouched and every draw still above 1.09 — the median has since
settled from `1.109` to **`1.1084`** at 36 draws, a move in the fourth decimal), while at `1x64x64` the
**maximum went `2.077` → `4.324`** — and that is the same loaded host as the `compile_sessions.csv`
excursion above, not a faster kernel: `kernel_ms` is `0.01046` against a `0.01046` median while
`torch_ms` is `0.04524` against `0.02073`, so the baseline slowed by 2.2x and the kernel did not move
at all. A ceiling set that way belongs in the table with its cause attached, which is why this file
records it rather than only the number.

**And the mirror image arrived three sessions later, from the other side of the ratio.** `145006`
holds the **maximum `kernel_ms`** for two of the three shapes — `1x64x64` at `0.02223` against a
`0.01095` median (**2.03x**) and `128x1024x3072` at `0.05223` against `0.04758` (**1.10x**) — while
the compute-bound `1000x1000x3000` is untouched at `0.22307` against `0.22169` (**1.01x**, and its
maximum belongs to `052008` anyway). Two facts follow, and both are about how to quote this table:

* **The excursion is per *session*, not per row.** One session moved two of three shapes in the same
  direction at once, which is what host load looks like and is not what measurement noise looks like.
  So the unit of correlated error here is the session, and a range computed over sessions is not a
  range over independent draws.
* **It spares the compute-bound shape.** `133005` (torch 2.16x high at `1x64x64`) and `145006` (ours
  2.03x high at `1x64x64`) are opposite outliers — one on each side of the quotient — and *both*
  land on the shape whose absolute times are 10–20 µs, where a scheduling hiccup is the whole
  measurement. `1000x1000x3000` moved by 1% through both. That is independent support, arrived at
  from the excursions rather than from the medians, for **quoting `1000x1000x3000` and nothing
  else**: it is the only shape here where the kernel runs long enough that the host cannot be the
  result.

### `on-gpu/agent_g5.csv` — the same gates, on kernels the *agent* wrote

```sh
uv run python experiments/latency/agent_g5.py --session $RUN \
   --out experiments/latency/on-gpu/agent_g5.csv
```

Written by `latency/agent_g5.py` from an **agent** session's `agentws/*/log.jsonl`, one row per
(run, shape) for every run that reached G5. It is deliberately a **separate file from
`qkv_g4_g5.csv`** and carries an explicit `author` column, because who wrote the kernel is exactly
the kind of distinction that must not be inferable only from a filename — rule 1 below, applied to
authors rather than to hosts. Same `timer` and same `baseline` as `qkv_g4_g5.csv`, so the
`speedup` columns are directly comparable; only the author differs.

What it pins, which until now lived only in prose: **G4 admits kernels G5 shows are slow.** All 15
rows are `g4_ok=True` with `mismatched=0` and `oracle_execution=device`, i.e. every one passed
difftest on real hardware. Their G5 speedups, across the 5 runs that reached it:

| shape | min | median | max |
|---|---:|---:|---:|
| `128x1024x3072` | **0.612** | 0.980 | 1.057 |
| `1000x1000x3000` | **0.591** | 1.009 | 1.088 |
| `1x64x64` | 1.760 | 1.835 | 1.893 |

Read the `1000x1000x3000` row against `qkv_g4_g5.csv`'s median **1.108** for our hand-written kernel
over **36 draws** (observed range 1.096–1.127, all 36 above 1.09): the agent clears correctness and then lands anywhere from 1.7x slower to roughly our
own figure. That spread is the argument for G5 being a gate rather than a formality, and it is
measured rather than asserted.

Two honesty notes the file carries rather than hides:

- **`atol`/`rtol` are blank on some rows and `0.02` on others.** That is not a bug and must not be
  filled in. The blank rows are runs whose records predate the `ShapeResult.atol/rtol` fields; the
  harness recorded no tolerance, so the table records none. Writing `0.02` into them would be
  inventing provenance — see rule 3 below.
- **Seven runs are skipped, not blanked**, each with its reason on stderr (`never reached G5
  (agent_status=agent-error, deepest=G3)`). A run that never reached a gate has no number, and the
  script exits 1 rather than write an empty-but-plausible table.

**Four rules, and they are the point of the subdirectory.**

1. **Never overwrite a GPU-less table with a GPU one, or the reverse.** They answer the same
   question on different hardware and the disagreement is a result. `report/check_numbers.py` pins
   the GPU-less copies against the paper, so overwriting one silently rewrites the paper's evidence.
2. **Every `on-gpu/` directory carries that session's own `env.json`** — driver, `torch` build,
   `gpu_name`, `compute_capability`, `matches_sm86_devicespec`, `git_head`. A reader holding one CSV
   can always answer "what ran this, and at which commit". `bug_injection/on-gpu/host.json` adds
   `gates_executable_here: [G0..G5]` with `gates_unavailable_here: []`, against the GPU-less
   `bug_injection/host.json`, which lists `G4`, `G5` as unavailable **with the reason**.
   The copy is per directory, not per tree, precisely because the three directories can come from
   *different* sessions: a session run with `--only gates,mutants` refreshes `bug_injection/on-gpu/`
   and leaves the other two on their last session. Each `env.json` names the session that produced
   the CSVs beside it, so never promote one to the whole tree.

   **Exception, stated because it is currently live in `latency/on-gpu/`.** The single-session,
   copy-curated files in that directory come from **two different sessions**, so its single
   `env.json` does not describe all of them:

   | file | session | why |
   |---|---|---|
   | `block_latency.csv`, `baselines.csv`, `env.json` | `20261215-062004` (`6842899`) | refreshed so the reason string carries correction 4; the previous copy quoted a reason two generations stale, which the report track caught being quoted as current |
   | `qkv_baselines.csv` | `20261215-044007` (`6f3ad4e`) | **deliberately held.** Refreshing it moves this file's per-shape ratios `0.448 / 1.000 / 0.453`, and it is quoted in prose as the curated triple — so it is not refreshed as a side effect of curating a different file |

   **Corrected 2026-12-15 (GPU-liaison), and the error is the one this table exists to catch.** The
   first row said `20261215-053008` (`65ea721`). All three files in it are byte-identical to
   `20261215-062004`'s, and `env.json`'s own `git_head` is `6842899db06c...`, so the table named a
   session one refresh generation behind the files it was describing — *a directory whose `env.json`
   silently misdescribes its own CSVs* is exactly the failure the paragraph below warns about, and it
   was this table that was wrong rather than the directory. Verified by `cmp` against every session
   in `gpu/out/`, which is how the attribution should have been established in the first place: the
   artifact can be asked which session it came from, so do not transcribe the answer from memory.
   The second row's reason was also stale — it said `report/check_numbers.py` *pins* those three
   ratios. It no longer does: `_qkv_baselines_across_sessions` globs `gpu/out/*/qkv_baselines.csv`
   directly and asserts containment, so **no check reads the curated copy at all** (it is declared in
   `_ON_GPU_FILES` and otherwise unread). The file is still held, but the reason is now prose, not a
   guard.

   The other `latency/on-gpu/` tables are not single-session copies at all and are not covered by
   this exception: `compile_sessions.csv`, `qkv_g4_g5.csv`, `block_g4.csv`, `block_g5.csv` and
   `agent_g5.csv` each carry a `session` column and span many sessions by construction, which is why
   they are generated rather than copied. For those, provenance is per row and the directory's
   `env.json` is not even the right place to look.

   The cross-session spread that refresh would have revealed is in `on-gpu/compile_sessions.csv`
   instead, which is **additive** and therefore cannot disturb a pin. That is the general shape of the
   fix: when new data would move a pinned number, add a table rather than overwrite one, and say here
   which file came from where. A directory whose `env.json` silently misdescribes one of its own CSVs
   is exactly the provenance failure rule 2 exists to prevent — so when the exception is unavoidable,
   it gets written down rather than left to be discovered.
3. **Preserve `unavailable` / `skipped` reason strings verbatim.** A stage the GPU session could not
   run keeps the sentence the session wrote. It is never blanked, zeroed, or interpolated, and it is
   never replaced by this host's reason for the same gap: `block_latency.csv`'s NOMAD column is empty
   on both hosts for two *different* reasons, and both strings are carried.
   **Sessions deliberately not curated, named so the gap is explicit rather than silent.**
   `20261215-041509` and `20261215-041620` were both skipped. `041509` is the first whole-block G4
   run, superseded in substance by `050410`: it predates the `("layout",)` and `("rmsnorm",)` group
   references, so three of its six regions report `D-CRASH: no group reference` where `050410`
   reports real verdicts — curating it would commit a table whose failures were a reference gap we
   have since closed, and which could be cited by accident as evidence about the kernels. `041620` is
   a 12-run agent session whose summary CSV and `log.jsonl` disagree, and whose §5.5 question is
   answered from the log directly in `docs/gpu-findings.md` §10 rather than from a curated summary.
   Neither omission changes any committed number; both are recorded here because an unexplained
   absence looks the same as an oversight.

   **Correction 2026-12-15: this paragraph said `041620` was answered "rather than from a curated
   CSV", and sixty lines below it this same file documents `on-gpu/agent_g5.csv` — 15 rows, every one
   of them from `20261215-041620`.** Both statements are in this README. The sentence was true when
   written, before `agent_g5.py` existed, and the later addition did not come back to narrow it. The
   accurate statement is: **`041620` has no `gates.csv`, so it is not curated as a gates-derived
   table; its agent runs *are* curated, into `agent_g5.csv`, from `log.jsonl`.** The two are
   different derivations of the same session and only one of them was ever skipped. This is the fifth
   prose-versus-prose contradiction found in this repository today and the first in this file; the
   mechanism is identical every time — **a later addition that answers an earlier caveat without
   editing it**, leaving a reader who works down the page to hit the stale half first.

   **And `agent_g5.csv` is complete, which was worth checking rather than assuming.** `034029` also
   has three runs that reached G5, and they are deliberately *not* pooled in: its `ablation.csv`
   shows the same cells, the same model and the same `driver_sha256` (`a913070cbb60e2fa`) as
   `041620`, with **seeds 1–3 against `041620`'s 1–6**. `041620` is a strict superset, so adding
   `034029` would re-count seeds 1–3 rather than add evidence. **The identical `driver_sha256` is
   precisely what makes that supersession legitimate**: with a different digest the two would be
   different apparatus, pooling would be wrong *and* superseding would need stating. That is the
   argument for recording a digest per run, arrived at from the other direction. (`041620` reaches G5
   in 5 of its 6 `full` runs — `s4` does not — which is why the table is 15 rows and the paper says
   *five* agent-authored kernels.)

4. **Copy; do not recompute.** Only `gpu_gates.py` derives anything, and it derives nothing: it
   flattens two JSON cells out of `gates.csv` and copies the provenance columns from `env.json`
   beside it. Any aggregate (a geomean, a range) goes in prose in `docs/gpu-findings.md`, where it
   can name the sessions it came from.

5. **Match the pin shape to whether the data is still arriving. Quantifier pins make a table safe to
   *refresh*; extremal pins make it safe to *quote*.** Three tables in this directory now sit at
   three points on that axis, and knowing which applied has three times decided whether a refresh
   could be done alone or had to be coordinated:

   | table | data | pin shape | why |
   |---|---|---|---|
   | `on-gpu/compile_sessions.csv` | still arriving, grows per session | **quantifier** (`identical in every session`, `all below 1.0`) | a refresh cannot break it, so it can be regenerated unilaterally — which is exactly what happened when it was found five sessions stale |
   | `on-gpu/qkv_g4_g5.csv` | still arriving | **was extremal, now quantifier** (`every draw above 1.09`, `median 1.109 at n=32`, `one distinct max_abs_err per shape`) | a min–max pin on a growing table is a scheduled stale-figure event; its interval had already come to exclude 18 of 32 draws |
   | `on-gpu/block_g5.csv`, `attn` at D=1024 | ~~**settled at four observations**~~ **still arriving** — a fifth landed | **extremal**, min *and* max by equality | the error being prevented is quoting a proper subset: the paper once gave `0.5574–0.6316`, the two lowest of four, understating the best by 27% in our favour |

   The two shapes are not substitutes and normalising one into the other breaks something either
   way. An extremal pin on arriving data cries wolf and then gets ignored; a quantifier pin on
   settled data permits exactly the subset-quoting it was meant to stop. **Ask whether another
   session can still land in the set, and pin accordingly.**

   **Corrected 2026-12-15 (GPU-liaison): row three called this data "settled at four observations",
   and session `20261215-133005` falsified that classification on its own terms.** It is the fifth
   `blkall` session and `block_g5.csv` now carries five. The extremal pin on `attn` at D=1024
   survived the arrival by luck — 133005 reads `0.7243`, inside `0.5574–0.8012` — but the *reason*
   given for choosing an extremal pin was that no further session could land in the set, and that
   reason was false when it was written: nothing had stopped `blkall` from running, and it ran again
   five hours later. **"It has not moved for four sessions" is not evidence that the set is closed**,
   which is the identical error this same file documents three times for the compile-ratio spreads
   twenty rows above — recorded there as "it has not moved for three sessions is not evidence that it
   has stopped moving", and then made again here about a different table within the day. The test is
   mechanical and was available: a stage that the runner still schedules is still arriving. Ask
   whether the *stage* can run again, not whether the *numbers* have recently changed.

   The same session also broke the thing this table could not express, because the pin shape was
   never the exposure. `block_g5.csv`'s coverage pins — `every session is 12 rows, never all
   counted` and `counted rows per session, sorted: [8, 8, 8, 10]` — are **quantifier** pins, which
   this table says are safe to refresh, and 133005 falsified both: commit `786f8e3` gives `norm` a
   `torch` baseline, so all 12 of its rows count and the distribution becomes `[8, 8, 8, 10, 12]`.
   **A quantifier pin is only refresh-safe while the quantity it quantifies over is the one still
   growing.** These quantified over *coverage*, and what arrived was a change in what the harness can
   measure, not another draw of the same measurement. Add a third question to the two above: does a
   new session add rows, or can it also change which rows are *eligible*?

   **And the second extremal pin on this table did not survive — two sessions later, 2026-12-15 at
   21:15.** `144009` and `145006` took `block_g5.csv`'s `qkv` at D=1024 from `0.8432–0.8465` to
   **`0.8132–0.8542`**, breaking it high and then low. The note above said the `attn` pin "survived
   the arrival by luck"; its sibling has now shown what the unlucky case looks like, and the two
   together make the point better than either alone — **the same pin shape, on the same table, at the
   same binding, with opposite outcomes from the same arrival process.** Luck is not a pin shape.

   The deeper lesson is about *ratios* specifically and is written up in full beside the table (see
   the `qkv` correction in §`on-gpu/block_g5.csv`): a speedup is a quotient of two quantities that
   each vary ~6.6% session-to-session and are correlated at 0.861, and the quotient's apparent
   tightness is an artifact of that correlation rather than a property of either part. **Before
   pinning a ratio extremally, decompose it and pin against the spread of the components.** None of
   the three questions above would have caught this one: the stage was still arriving *and* the rows
   stayed eligible *and* the pin was correctly shaped for arriving data — it was simply quoted at
   more precision than five draws of a noisy quotient can carry.

`docs/gpu-findings.md` is the running log of what the GPU box has established, which of our claims
it strengthened and which it weakened, and what is queued for it in `gpu/TASKS.md`.

### 5.2 What a GPU session does *not* refresh

A GPU session is pinned to whatever commit the box had pulled, which is recorded in
`env.json: git_head` and in the session's `REPORT.md`. Two kinds of row therefore go stale, and
neither is a measurement problem:

- **Gate attribution.** G0–G3 are host-independent, so a disagreement between an `on-gpu/` table and
  the GPU-less one at those gates is a *code* difference, not a hardware one. Check `git_head` before
  reading it as anything else.
- **Rows for regions that were still unsupported.** `gpu/out/<run>/gates.csv` is not curated into
  `experiments/` at all for this reason — its `attention_block` rows describe the gate stack as it
  was at that commit. Only `qkv_proj`'s G4/G5 numbers, which no later commit can have changed, are
  lifted out of it.

**A worked instance of the second bullet, because it looks like a retraction and is not.** In
`20261215-150004` the `gates.csv` `attention_block` rows read `verdict: rejected`,
`stopped_at: verify`, `codes: V-EQUIV`, `note: scaffolded=6 deepest_admitted=G1` — every `--upto`
from G2 to G5 exits 1 on a single diagnostic, so the deepest *admitted* gate is G1. The same session's
`blkall` workspace was admitted at G5 with 12 of 12 difftest rows. **These are two different
workspaces, not a contradiction**: the `gates.csv` row is the *default* `attention_block` scaffold at
`D = 64`, while `blkall` regenerates every region's document per binding. The uncurated row is the
stale one, which is this bullet's whole point. Two labelling notes so the row is not miscited later:
`deepest_admitted=G1` is correct as written (G1 passed), but **`V-EQUIV` is a G2 code, not a G1 one**
— `src/nomad/verifier/equiv.py:1` is titled "G2 symbolic equivalence (`V-EQUIV`)" and G1 carries the
`S-*` codes — so "G1 `V-EQUIV`" is a phrase to avoid; and a G2 rejection of a stale scaffold is not a
withdrawal of a G5 result on a regenerated one.

**Curation cutoff.** The `on-gpu/` tables in this file are current as of session
**`20261215-150004-DESKTOP-B4P9GC3`** at commit **`84fc530`**, and that is a stated boundary rather
than a live view. The box emits roughly a session an hour; every arrival moves mechanical counts
(rows, sessions, draws per shape) and nothing else, and the project is long past the `n` at which
another draw changes a conclusion. Later sessions are therefore **archived in `gpu/out/` and
deliberately not curated** — they are not lost, they are outside the boundary. Any row count,
session count or per-shape `n` in this file should be read as "as of `150004`". The ranges and
quantifiers are the parts intended to survive the next arrival; the counts are not.

---

## 6. `ablation/agent_ablation.py` — experiment 4 with the agent actually in the loop

`run_ablation.py` (§4) measures what each cell *permits*, with no model. This runner measures what
`src/nomad/agent/driver.py` *does* in each cell against the pinned model, and `crosscheck.py` asks
what the other `gates` setting would have said about the document each run ended on.

```sh
export TMPDIR=/fsx/mosajid/projects/nomad/tmp
# one cell, one seed: the cost probe to run before any matrix (spends tokens)
uv run python experiments/ablation/agent_ablation.py --cells graph/full --seeds 1 --out results/ablation
# the matrix: 4 cells x {scratch, unfused} x {sm86, trn2} x 3 seeds
uv run python experiments/ablation/agent_ablation.py --seeds 3 --starts scratch,unfused \
    --devices sm86,trn2 --jobs 8 --credits --out results/ablation
# free, no model: re-gate every finished run's final document under `gates: full`
uv run python experiments/ablation/crosscheck.py --runs results/ablation --out results/ablation
```

A finished run's workspace is never re-measured: `agent_ablation.py` reuses the `record.json` the
run wrote, so the matrix is resumable and a crash costs only the run it happened in. `--force`
re-measures.

Every invocation writes **`env.json`** beside the CSVs — `git_head`, the porcelain `git_dirty`
list, `driver_sha256`, `prompt_arm`, model, rates, `torch`, `cuda_available`, `nki_importable`
and `gates_executable_here` / `gates_unavailable_here` with the reason. It is written *before* the
matrix runs, so the code state survives a crash. This exists because an agent session used to
carry no code state at all: a pushed session held only `agent/` and `agentws/`, so the commit its
artifacts were *pushed* under was being read as the commit that *ran* them, and those differ
whenever the tree moves mid-matrix. `git_dirty` is a list rather than a boolean for the same
reason §5.2 gives: G0–G3 are host-independent, so a gate disagreement between two tables is a code
difference, and an uncommitted edit under `src/nomad/verifier` moves a verdict without moving
`git_head`. `--assemble`'s copy carries an extra `note` saying it describes the tree that
*assembled* the rows, not the tree each run was measured on.

### The retry policy, and why it stops new runs pooling with T8/T9

`src/nomad/agent/driver.py` now re-calls the model when a reply cannot be turned into an update at
all. **This changes `driver_sha256`, and that is a reported consequence, not a detail.**

```text
driver_sha256  a913070cbb60e2fa   every T8/T9 agent run, and every row in the CSVs in this
                                  directory: the loop with NO retry
driver_sha256  (anything else)    the loop WITH the retry policy
```

Those two cannot be pooled. A retried run makes more model calls for the same number of repair
steps, which moves `api_calls`, every token column and both cost columns, and it removes the
failure mode that ended 38 of the 44 `agent-error` runs in `ablation.csv` + `ablation_block.csv`.
Any experiment run with a different digest is a **new** experiment and is reported separately; no
committed CSV in this directory is re-stamped, re-interpreted or re-run under the new digest.
`driver_sha256` is in every row and in `env.json` precisely so this check is mechanical.

What the policy does, so a reader need not read the driver:

- A reply with **no usable update** - empty content (the reasoning-only abort), a non-JSON HTTP
  body, YAML that will not parse, or no `### FILE:` block - costs a **retry**. The *same* prompt is
  re-sent; no nudge is appended, so the only variable that moved is the retry itself.
- Retries are capped **per step** at `max_retries`, default **2**, so a step costs at most 3 calls
  and a run at most `max_steps * (1 + max_retries)`. Retries are counted separately from
  `max_steps`: a retry never consumes a repair step, and `steps_used` keeps its old meaning for any
  run that returns (see the gaps below for the one row where it does not). The
  cap is a knob a result can turn on - at the measured per-call abort rates (26 of 184 `qkv_proj`
  calls, 12 of 22 `attention_block` calls) two retries take the chance of losing a step from 14.1%
  to 0.28% on `qkv_proj` but only from 54.5% to 16.2% on `attention_block` - so **report the value
  used**, and say so if it decided an outcome.
- **A request failure is not retried**: HTTP 401/402/429, a dead socket, a timeout. Nor is a path
  outside the workspace, which stays a loud refusal. Nor is a document that parsed, was applied and
  was then *rejected by a gate* - including a well-formed region with an empty `body`, which G3
  refuses as `L-UNSUPPORTED`. Re-rolling a reply a gate has judged would be the driver overruling a
  gate; the loop already answers that correctly by handing the diagnostic back on the next step.

Every model call appends one `agent-attempt` record to the run's `log.jsonl`, kept or discarded:

| field | meaning |
|---|---|
| `step` | which repair step the call belongs to, so retries group by step |
| `attempt` | 1 for the first call of that step, 2 and 3 for its retries |
| `ok` | whether this call produced a usable update |
| `kind` | `""` when `ok`; otherwise `empty-content`, `malformed-body`, `malformed-choices`, `invalid-yaml`, `no-updates`, or `not-retryable` for a failure the policy will not re-call |
| `reason` | the driver's own message, truncated to 300 chars |
| `retrying` | whether another attempt followed; `false` on the last attempt of a step |
| `tokens` | this one call's `total_tokens`, discarded attempts included, so cost per *successful* step is computable from the log alone. `null` when no token counter was supplied, and `0` for `malformed-body`, where the provider returned no parseable `usage` - that zero is a missing number, not a free call |
| `tokens_total` | the completer's running total after the call |

Cost is **not** in the record: the driver does not know the rates, and the two cost columns above
disagree by design. Multiply `tokens` by the runner's own rates. Existing readers are unaffected -
`loop_admissions`, `in_loop_summary` and `log_checks_total` all select `cmd == "check"`, and this
is a new `cmd`.

Three things a run with retries will do to the columns in this table that nothing has yet been
changed to accommodate. All three are in `agent_ablation.py` and `nomad agent`, not in the driver,
and are listed here as known gaps rather than silently absorbed:

1. `api_calls` will exceed `steps_used` by the number of retries. For a run that returns, the
   identity is `api_calls == steps_used + retries`.
2. `steps_used` is `result.steps` for a run that returns, but **`len(usages)` for a run that ends
   by exception** (`one_run` has no `result` to read). With retries in play that fallback counts
   *calls*, not steps, so on an `agent-error` row `steps_used` is an upper bound on the steps and
   the step count must be read off `log.jsonl`'s distinct `step` values instead.
3. There is no `retries` column yet, and `--max-retries` is not a CLI flag on `nomad agent`. Until
   both exist, the retry count for a run is `log.jsonl`'s `agent-attempt` records, and the value of
   `max_retries` is the driver default pinned by `driver_sha256`.

### Which file carries which arm

| file | arm | one row is |
|---|---|---|
| `ablation.csv` | **agent**, `agent_ablation.py` | one agent run (cell x start x device x seed) |
| `ablation_summary.csv` | agent, aggregated | one cell x start x device |
| `ablation_block.csv` | **agent**, same runner, `--task attention_block` | one agent run on the six-region block. Same header as `ablation.csv`, so the two pool |
| `ablation_block_summary.csv` | agent, aggregated | one cell x start x device |
| `ablation_config.csv` | **configuration**, `run_ablation.py` (§4 documents its columns) | one gate probe in one cell |
| `ablation_crosscheck.csv` | **re-gating**, `crosscheck.py` | one finished run, re-judged under `gates: full` |

### What the numbers are, and are not

- **Tokens are the provider's, not an estimate.** Each row sums the `usage` object of every
  `/chat/completions` response. `OpenAICompleter` keeps only `total_tokens`, and input is ~11x
  cheaper than output here, so `agent_ablation._record_usage` tees the driver's own HTTP response
  to recover the split. It changes neither the request nor the response. A field the provider
  omits is empty, never filled in.
- **A tee that captures a sub-object silently discards everything beside it, and afterwards you
  cannot tell what you did not keep.** `_record_usage` appended `payload["usage"]` and nothing
  else. That looked like the complete record of a call; it is a slice of one. OpenRouter returns
  the serving `provider` and a response `id` at the **top level** of the body, beside `usage`, so
  those were in bytes this runner had already read and dropped on the floor. The cost of the gap
  only appeared much later, when the question "were these three failures served by the same
  upstream?" had to be answered by **inferring** identity from price instead of reading it. A
  missing column announces itself; a missing *field beside the one you kept* does not. Capture the
  envelope, not just the object you currently have a use for.
- **Two cost columns, because they disagree.** `cost_usd` is computed from `rate_in_usd_per_mtok`
  and `rate_out_usd_per_mtok`, both carried in every row. `provider_cost_usd` is what OpenRouter
  says it charged (`usage.cost`). OpenRouter routes one model id to several upstream providers at
  different unit prices, so the implied rate in `usage.cost_details` is not constant across calls
  and the two columns differ. Neither is dropped in favour of the other. The spread is not small:
  in the `attention_block` matrix two runs with an **identical** 9,445 prompt + 32,768 completion
  split were charged **$0.010000 and $0.003445** — a factor of 2.9 for the same work, which is why
  no per-row list-rate figure should be quoted as "the" cost. **The two columns differ in both
  directions**, so never phrase the gap as "the provider charges more than list": across the six
  `ablation_gen2b.csv` runs `provider_cost_usd / cost_usd` spans **0.74x to 1.82x**.
- **A later validation does not retroactively convert an old inference into an observation.** The
  `provider` field was added to the response tee after generation 2b was measured, and on its first
  run the providers mapped **one-to-one** onto the price tiers inferred above: `Relace` $0.1000,
  `Inferact vLLM` $0.3800, `Morph` $0.4000, `Wafer` $0.5000 per Mtok of completion. That is strong
  evidence the tier inference was sound — and the generation-2b rows still carry no `provider`
  field, so they still say **billing tiers**, not providers. A claim is bounded by what its own row
  records, not by what was learned afterwards. The same rule applies to any row re-probed under a
  newer gate stack (§5.2) and to any denominator that grew after the fact.
- **Do not compute an implied rate as `cost / (prompt + completion)`.** That blends two prices
  which differ ~11x, so the result tracks the prompt/completion *ratio* rather than the price, and
  two calls to the same upstream at different completion lengths get different "rates". A figure of
  7.6x computed that way was retracted. Use `cost_details.upstream_inference_prompt_cost` and
  `upstream_inference_completions_cost`, which give the two unit prices separately. Done that way
  the 26 calls of generation 2b resolve into **seven exact, repeated completion prices** —
  `0.1000` x11, `0.4800` x4, `0.3800` x3, `0.4000` x3, `0.5000` x3, `0.3000` x1, `0.8760` x1 —
  discrete to four decimals. Repeated exact values are a published **tier**; pricing noise, a
  mid-window repricing and attribution error all predict a continuum instead. Call these
  **billing tiers, not providers**: a price pair is a proxy, two upstreams could share one and one
  could reprice, and the serving provider is not captured (see the tee bullet above).
- **The account delta is an upper bound, never a per-run attribution.** `--credits` brackets the
  matrix with OpenRouter's account-wide `total_usage`, and the key is shared across tracks. In the
  `attention_block` matrix, **$0.022913 of another track's spend landed between one batch's
  `credits_after` and the next batch's `credits_before`** — inside the bracket, attributable to
  nothing in the table. Use the per-call `provider_cost_usd` sum to attribute, and the account
  delta only to bound.
- **`cached_prompt_tokens` is not always 0 — including on `qkv_proj`, which this file got wrong.**
  Re-measured against the committed artifact: of the 96 `qkv_proj` rows in
  `experiments/ablation/ablation.csv`, **80 are non-zero, totalling 166,272 cached prompt tokens,
  max 7,552 in one run.** This bullet previously said it was "0 on every call across all 96
  `qkv_proj` runs" and built an explanation on top of that: that `attention_block`'s ~9.4k prompt
  crossed a cache threshold which `qkv_proj`'s ~2k did not. **Both halves were wrong.** `qkv_proj`
  caches on 5 of every 6 runs, and at up to 7,552 tokens it is within range of the 9,472 the block
  reached — so there is no evidence here for a prompt-size threshold, and the contrast the bullet
  was drawn to illustrate does not exist.

  What survives is the narrow, checkable part: `render_prompt` puts the static context first, so a
  provider *can* prefix-cache it, and these artifacts show one doing so. It lowers input cost only,
  and input is ~11x cheaper than output here, so it barely moves the bill.

  The bullet's own closing line was *"a row showing 0 is now a measurement, not a constant"* — and
  it then froze the `qkv_proj` side into exactly the constant it was warning about, from a reading
  taken before the artifact moved. **Caching behaviour is provider-side and changes without notice,
  so any claim about it has to name the artifact and the date, or be re-measured rather than
  quoted.** Found by the report track checking this file against the CSV; the error was this
  track's.
- **G4 and G5 cannot run here** (no NVIDIA driver for `cuda`, no `nki` package in `.conda/nomad`
  for the Neuron simulator). An `sm86` run admitted at G3 is therefore *rejected* at G4 with
  `D-UNAVAILABLE` — undecided, not failed — and `g4_reason` carries the harness's own sentence.
  On `trn2`, G3 writes NKI source but `compiled: false`: `neuronx-cc` is not on `PATH` in this
  environment, so the NEFF compile did not run and is not claimed.
- **Seeds are repeats, not seeded sampling.** The driver calls the model at `temperature: 0.0` and
  `init_run` writes `seed: 0` unconditionally, so the spread across seeds is provider
  nondeterminism at fixed inputs.
- **`wall_clock_s` includes provider queueing** and was measured with `jobs` runs in flight; the
  `jobs` column records how many.

### `ablation.csv`

| column | meaning |
|---|---|
| `run_id` | `<mode>-<gates>-<start>-<device>-s<seed>`, and the directory name under `results/ablation/` |
| `cell` | `<mode>/<gates>` |
| `mode`, `gates`, `task`, `start`, `device`, `seed` | the knobs under test; `seed` is the repeat index |
| `model`, `target_gate`, `max_steps`, `max_tokens` | what the loop was run with. `target_gate` is G3: the deepest gate this host can admit. `max_tokens` is 32768 — at 4096 this model returns reasoning and no content |
| `start_sha256` | digest of `plan.yaml` + every `kernels/*.pkir.yaml` **before** the agent ran. Equal digests across two cells is the *measurement* that both arms started from the same document |
| `start_first_rejecting_gate`, `start_codes` | where the start state itself lands, from a throwaway workspace of the same (task, start, device, gates) — the baseline the agent is improving on |
| `admitted`, `agent_status` | `admitted` / `max-steps` / `no-updates` / `agent-error` (the driver raised: bad YAML, unsafe path, no content) / `harness-error` / `budget-exhausted` / `error` / `runner-error` (the child process itself died) / `unavailable` (no API key) |
| `steps_used`, `submissions_used` | model calls, and `nomad check` submissions the loop spent (`run.json: checks_used`, excluding the probes below) |
| `files_written` | which editable files the agent actually rewrote, in order, deduplicated. Empty when the run ended in `agent-error`: the driver's file list is lost with the exception, so compare `submission_sha256_after` against `start_sha256` in `record.json` to tell "wrote nothing" from "wrote something then died" |
| `in_loop_checks` | how many `nomad check` submissions the **agent loop itself** made — the agent-visible view |
| `in_loop_codes` | tally of the diagnostic codes those submissions returned, `CODExN;…`. This is the column that makes "the loop never saw a `D-MISMATCH`" checkable from a committed table instead of from `results/`, which is gitignored. Across the 96-run matrix it is `S-CAPABILITY x74; L-TEMPLATE x65; V-RACE x28; P-UNKNOWN-KEY x2` — **no `D-MISMATCH`, and no `D-UNAVAILABLE` either**, because at `--target-gate G3` the loop never reaches G4 |
| `log_checks_total` | every `check` record in the workspace's `log.jsonl`, loop **and** post-run probes. The split matters and is easy to get wrong: the 96-run matrix is 536 records, of which only **152** are the loop's and **384** are the probes'. The probes admit at every gate below the first rejecting one, so a naive scan of the log credits the agent with verdicts it never saw |
| `ladder_status` | `ok`, or `incomplete` when a probe could not be started at all. **A probe that could not run did not reject anything**, so an `incomplete` ladder leaves the next three columns `unknown`/empty instead of asserting a verdict |
| `deepest_gate_admitted` | deepest gate that *admitted* the final document, from the probes; `none`, or `unknown` when `ladder_status=incomplete` |
| `first_rejecting_gate`, `first_rejecting_gate_name`, `first_rejecting_codes` | the first probe that judged and rejected, the harness's own gate word, and its codes |
| `gate_ladder` | the whole probe sweep in one cell, e.g. `G0=admitted;G1=admitted;G2=admitted;G3=admitted;G4=undecided(D-UNAVAILABLE);G5=…`; `disabled` marks a gate this `gates` setting never runs |
| `ladder_error` | why a probe could not run, when `ladder_status=incomplete` |
| `g4_status`, `g4_codes`, `g4_reason` | the G4 probe on its own, because "stopped at G3 because this host has no GPU" is the single most misreadable row in the table |
| `api_calls`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `cached_prompt_tokens`, `total_tokens` | summed from the provider's `usage`. `reasoning_tokens` is part of `completion_tokens`, and is where nearly all of it goes. `cached_prompt_tokens` is 0 on every call in the 96-run `qkv_proj` matrix but **nonzero on 7 of the 12 `attention_block` runs** (up to 9,472): `render_prompt` puts the static context first so a provider *can* prefix-cache it, and with a ~9.4k-token six-region prompt this one started to |
| `rate_in_usd_per_mtok`, `rate_out_usd_per_mtok`, `cost_usd`, `provider_cost_usd` | the two rates, the cost computed from them, and the provider's own charge |
| `wall_clock_s`, `jobs` | seconds for the agent loop (not the probes), and how many runs were in flight |
| `final_verdict`, `final_gate` | the verdict and gate of the last report the loop itself saw |
| `reason` | the driver's or harness's own message for a non-admitted status |
| `workspace` | the run tree: `log.jsonl`, `snapshots/<n>/`, `diagnostics/latest.json`, `lowered/`, and `record.json` (this row plus the per-call usage it was computed from) |

### `ablation_summary.csv`

One row per (cell, start, device): `runs`, `admitted`, `admitted_pct`, then `agent_statuses`,
`deepest_gate_admitted` and `first_rejecting_gates` as `value xN` tallies — a tally, not a mode, so
a 2-1 split cannot be read as unanimity. Then mean/min/max of `steps_used`, `wall_clock_s` and
`cost_usd`, the token means, `cost_usd_total` and `provider_cost_usd_total`. `credits.json` next to
the CSVs records the run's totals and, with `--credits`, OpenRouter's account usage before and
after — account-wide, so it bounds this matrix's spend rather than attributing it.

### `ablation_crosscheck.csv`

Every `gates: tests-only` run's **final document**, copied, flipped to `gates: full` with the hash
set re-pinned through the harness's own library call, and probed G0-G2. This is what makes the
gates claim decidable on a GPU-less host: it needs no G4.

| column | meaning |
|---|---|
| `run_id` … `agent_status` | identify the run, from its `record.json` |
| `document_changed` | `yes` / `no`: did the agent produce a document at all, or is this re-gating the start state? |
| `as_run_deepest_gate_admitted`, `as_run_first_rejecting_codes` | what the run's own `gates` setting concluded |
| `crosscheck_gates` | `full`, or `not-applicable` for a run that already used the full stack |
| `crosscheck_deepest_gate_admitted`, `crosscheck_first_rejecting_gate`, `crosscheck_first_rejecting_codes`, `crosscheck_ladder` | what the full stack concludes about that same document |
| `delta` | the disagreement in words, e.g. `admitted at G3 by tests-only, rejected at G1 by the full stack` |
| `reason` | the full stack's first diagnostic message |
| `workspace` | the re-gated copy, under `results/ablation/_crosscheck/<run_id>/` |

### What the committed agent tables say

Snapshot of the three CSVs in this directory, measured 2026-12-15 on `compute1-st-queue2-4`
(`trn2.48xlarge`, no NVIDIA GPU) against `deepseek/deepseek-v4.1-flash-1214`. **96 runs**,
577,665 prompt + 2,510,780 completion tokens, `max_steps: 8`, `max_tokens: 32768`, target gate G3.
The CSVs are the source of truth; this is a reading aid and goes stale.

**Cost, three ways, for the same work.** $0.5126 computed from the two list rates; $0.6511 summed
from the provider's own per-call `usage.cost` (1.28x the list-rate figure, because OpenRouter
routes one model id to several upstream providers at different unit prices); and, for the 48-run
arm that bracketed itself with `--credits`, an account `total_usage` delta of $0.4026 against
$0.3374 of per-call charges for those runs. The account delta is account-wide and is therefore an
upper bound on this matrix, not an attribution. **96% of completion tokens are reasoning tokens**,
and output is ~11x input here, so reasoning is essentially the entire bill.

**Two prompt arms.** The driver's PKIR cheat-sheet showed affine slices unquoted until
2026-12-15T08:42:24Z. A slice contains `: `, which YAML reads as a mapping key, so an unquoted
slice is a parse error in `parse_updates` before any gate runs — and `run_agent` has no recovery
path, so one malformed block ends the run. `prompt_versions.json` records both file digests and
the edit's mtime; rows are labelled `v1-inferred` / `v2-inferred` (run created before/after that
mtime) or `v1-measured` / `v2-measured` (observed in-process).

| prompt arm | start | runs | admitted at G3 | invalid-YAML aborts | reasoning-only aborts |
|---|---|---:|---:|---:|---:|
| v1 (unquoted slices) | `scratch` | 22 | 12 (55%) | **6** | 4 |
| v1 | `unfused` | 18 | 11 (61%) | **0** | 7 |
| v2 (quoting rule stated) | `scratch` | 26 | 17 (65%) | **0** | 9 |
| v2 | `unfused` | 30 | 24 (80%) | **0** | 6 |

The failure class is start-state-specific and the fix removes it: `scratch` 6/22 vs `unfused` 0/18
under v1 (Fisher two-tailed p = 0.024), and `scratch` 6/22 under v1 vs 0/26 under v2 (p = 0.006).
It does **not** follow that the loop got better: admission on `scratch` went 12/22 to 17/26
(p = 0.557), because the remaining failure mode absorbed the difference — a reasoning-only
response that spends all 32,768 completion tokens and returns no content, which raising
`max_tokens` does not fix (it is already at the cap when it happens).

**Experiment 4, kernel-only vs graph-level (v2 arm, 56 runs, one prompt version).**

| contrast | admitted at G3 | Fisher two-tailed p |
|---|---|---|
| `mode: graph` vs `mode: kernel` | 18/24 (75%) vs 23/32 (72%) | 1.000 |
| `gates: full` vs `gates: tests-only` | 19/24 (79%) vs 22/32 (69%) | 0.544 |
| `device: sm86` vs `trn2` | 24/27 (89%) vs 17/29 (59%) | **0.015** |
| `start: scratch` vs `unfused` | 17/26 (65%) vs 24/30 (80%) | 0.243 |

**There is no measurable kernel-vs-graph difference on this task, and the reason is structural
rather than statistical.** `qkv_proj`'s graph has exactly one op, so the only legal plan is one
`single` group: graph mode's extra action space contains no alternative partition, and no rewrite
in catalog v0 applies to it. The tables show the agent never used the extra action at all: of the
64 runs that wrote anything, `files_written` is `kernels/qkv_proj.pkir.yaml` in **all 64, and
`plan.yaml` in 0** — in either mode (the other 32 runs aborted before applying an edit). No
`kernel`-mode run ever tripped the `plan.yaml` hash pin, because none ever tried to write it.
The `start_sha256` column confirms both arms began from byte-identical documents
in all four (start, device) combinations, so the comparison is clean; it is the knob that is
inert. Steps to admission are 2.39 (graph) vs 1.70 (kernel), a 0.69-step gap at permutation
p = 0.088 over 200k shuffles, and the kernel arm is weighted slightly toward the easier `unfused`
start — within each (start, device, gates) stratum the two modes differ by under one step, in both
directions. **Deciding experiment 4 needs `attention_block`, where a plan has six ops and real
fusion choices; on this host that task cannot be admitted at all** (G1 rejects every `single`
group over `rmsnorm`/`sdpa`/`layout` with `S-UNSUPPORTED`, per PKIR v0.1's scope).

**Experiment 2, the agent half (`ablation_crosscheck.csv`).** Admission *rate* barely moves
between `gates: full` and `gates: tests-only` (above), which on its own would read as "the gates
cost nothing and buy nothing". Re-gating each tests-only run's final document says otherwise: of
the **33** documents a tests-only loop admitted at G3 — i.e. lowered to CUDA or NKI source and
ready to hand to a difftest loop — **15 (45%) are rejected by the full stack at G1**, under both
prompt arms (7/16 v1, 8/17 v2) and both devices (9/21 `sm86`, 6/12 `trn2`). The codes are
`S-CAPABILITY` x12 (malformed slot names such as `wait: [free]` or `[A_free]` instead of
`<buffer>.<full|free>`), `S-CAPACITY` x2 (a 16 KB register footprint against `trn2`'s 256 B
register tier) and `S-PLACEMENT` x1. The other 18 are admitted through G0-G2 as well.

**Portability, as agent cost.** The `unfused` scaffold is *not* admitted on `trn2`: G1 rejects it
with `S-CAPACITY` + 4x `S-CAPABILITY` (`shared` is not a `trn2` tier; a matmul accumulator in
`register` violates `capabilities.matmul.accumulate_in`). In `graph/full` the agent repaired all
five and was admitted through G3 in **1 step** in 2 of 3 v1 runs (at $0.0029 and $0.0022) and in
2 of 3 v2 runs, the third taking 3 steps — a measured retarget cost in agent steps and dollars to
put beside `portability/retarget.csv`'s file counts.
Authoring for `trn2` from `scratch` is the harder arm and is where the only significant contrast
in the matrix sits (89% vs 59%).

**What the agent writes.** Across the **29** documents admitted from the empty `scratch` skeleton,
every buffer tier is one of the **portable roles the cheat-sheet recommends** (`scratch` x67,
`accumulator` x29, `global` x3 — *no* use of the device-specific `shared` or `register`), and all
29 use `placement.worker_tile.unit` rather than `warp_tile.mma`. `nomad scaffold` still emits the
device-specific spelling, so the agent's documents are, by the `portability-contract` definition,
more portable than the harness's own template. 20 of the 29 use the merged 3-step epilogue and 9
the staged 4-step one. They also omit the scaffold's `stride: [tile.k + 8, 1]` bank-conflict
padding, which no gate below G5 can object to and G5 cannot measure here.

**G4 and G5 did not run, and nothing pretends otherwise.** 44 rows carry `D-UNAVAILABLE` /
"G4 needs a CUDA runtime" and 27 carry "G4 needs the nki package for the CPU simulator", each the
harness's own sentence from the run's own report. On `trn2`, G3 emits NKI source with
`compiled: false`: `neuronx-cc` is not on `PATH` in `.conda/nomad`. No row interpolates what G4
would have said, and `loop_admissions` shows **0 runs** where the loop admitted a snapshot and then
regressed, so no row depends on agent-contract §8's "best admitted snapshot, not the last state".

**Caveats.** 3 seeds per (cell, start, device) is enough to see a 6-vs-0 failure class and not
enough to resolve a 0.69-step difference; several cells pool 3 v1 and 3 v2 runs and say so in
`prompt_arm`. Twelve `kernel`-mode `sm86` runs were measured twice: the first attempt's gate
probes hit an unrelated `ImportError` from a concurrent edit elsewhere in the tree, so they were
re-measured once the import was restored, and the first attempt's workspaces are kept under
`results/ablation/_broken-ladder/` rather than deleted. `results/runs/pilot-0{1,2,3}` are **not**
pooled with anything here: they ran at `max_tokens: 4096`, where this model returns reasoning and
no content.

### Precondition: is `mode: graph`'s action space non-empty?

Experiment 4 compares a graph-level agent against a kernel-only one. **The comparison is only
decidable if the moves `graph` mode exclusively owns are reachable at all** — and the 96-run
`qkv_proj` matrix is the cautionary case: its graph has one op, so regroup/fuse/re-plan had nothing
to act on, `plan.yaml` was written in 0 of 96 runs, and the null measured nothing about agents.
"The agent never fused" is a finding only against "fusing was possible". So this is checked by
execution before tokens are spent, and it belongs with the result rather than under it.

`attention_block`'s catalog advertises two fusions over its six regions, both `supported: true`.
Both were built through `harness/templates.py::kernel_doc_for_binding` — the function that file's
own docstring calls "the single function the binding-selection wiring should call", so a pass here
is a pass on the harness's own path — and then run through the real gate ladder
(`tmp/e4-block/fusion_reachable.py`, free, no model):

| fusion | pattern | ops | deepest admitted | first rejecting |
|---|---|---|---|---|
| `split`+`attn`+`merge` | `attention` | `layout, sdpa, layout` | **G1** | G2 `V-EQUIV` |
| `norm`+`qkv` | `norm_gemm` | `rmsnorm, linear` | **G2** | G3 `L-TEMPLATE` |

Both are reachable, and the two rejections are benign for different reasons:

* The `attention` row's `V-EQUIV` **is not against the fused region**. It names `h[0, 0]` and the
  `rmsnorm` reference, i.e. the *untouched* `norm.pkir.yaml` that the pristine tree also carries —
  the same `V-EQUIV` the unfused start state rejects on. The three-region fused document itself
  clears G1 and is not the blocker.
* The `norm_gemm` row reaches G3 only after one line is removed, and the line is a **harness
  defect, not an agent-facing one**. `kernel_doc_for_binding` injects a pin on the *graph* axis
  name while that group's document declares the GEMM's namespace, so G1 correctly rejects an
  `assume` naming something undeclared:

  ```text
  params : ['M', 'N', 'K']
  assume : ['D == 1024', 'K == 1024', 'K % 8 == 0']
           ^^^^^^^^^^^ undeclared in this document, and redundant with `K == 1024`
  G1 -> S-CAPABILITY "expression 'D == 1024' uses undeclared name(s) ['D']"
  ```

  Deleting that one line moves the workspace from G1 `S-CAPABILITY` to **G2 admitted, G3
  `L-TEMPLATE`**, so the single pin is the whole defect.

**Two limits on that defect, which are why no measured row is affected.** The shipped scaffold is
clean: all ten documents of the `per_binding=True` tree declare every name they pin, and the
shape-general GEMMs (`qkv`, `out`) correctly carry no pin at all. And **the agent in the loop never
calls that function** — it writes documents itself, which is why a hand-written `norm_gemm` with
`assume: ["K == 1024"]` and a matching `1024.0` divisor reaches `admitted at lower`. The defect
would bite binding-selection the moment it scaffolds a fused group; it does not reach any row here.

The remaining `L-TEMPLATE` in both cases is the ordinary scaffold marker the agent is expected to
repair, not a wall: the same two-line repair clears it on the unfused start state.

### What `ablation_block.csv` says

**12 runs**, `attention_block` / `sm86` / `unfused`, `mode x gates x 3 seeds`, measured 2026-12-15
against the same pinned model at `--target-gate G3`, `--max-steps 8`, `--max-tokens 32768`. The
CSV is the source of truth; this is a reading aid and goes stale.

This matrix exists because the 96-run `qkv_proj` matrix could not decide experiment 4 for a
*structural* reason: `qkv_proj`'s graph has one op, so `mode: graph`'s extra action space — regroup,
fuse, re-plan — is empty, and `plan.yaml` was written in 0 of 96 runs. `attention_block` has six
regions and a catalog entry that fuses `norm`+`qkv` into `norm_gemm`, so the move exists here. That
the move is also *reachable* was checked by hand before any tokens were spent: fusing the two ops,
scaffolding the region and pinning its divisor (`assume: ["K == 1024"]` plus a matching `1024.0`)
gives `admitted at lower`, and writing only `plan.yaml` without the region file gives a clean
`P-SCHEMA plan.yaml:4 group 'norm_qkv' names missing PKIR file`, not a trap.

**`plan.yaml` was written in 0 of 12 runs, and 0 fused anything.** `files_written` names it in no
row, and every run's `plan.yaml` is byte-identical to the pristine start. `start_sha256` is
`4f98df5574e30c2a` on all 12 rows, so both modes began from the same document and the contrast is
clean — the knob is simply never touched. **0 of 12 runs were admitted at G3.**

The reason is an **output-budget ceiling**, not a gate and not a vague "capability limit", and the
table says so exactly: in **10 of the 12 rows
`completion_tokens == reasoning_tokens == 32768 == max_tokens`, with `api_calls: 1` and precisely
zero content tokens**. The model spent its entire output budget in the reasoning channel and never
began an answer; the driver's own `reason` has been saying this all along (`model returned no
content (a reasoning-only response); raise max_tokens or use a content-first model`). The other 2
rows are the counter-example that rules out "the model cannot answer this task": they ran 7 and 5
calls for 78,648 and 89,368 completion tokens, averaging ~11-16k per call, i.e. **well under the
cap** - so content does start, when reasoning happens to finish first.

The failure is **stochastic, not deterministic**, and the per-seed breakdown is what shows it:
`kernel/full` capped at seeds 1 and 3 but cleared at seed 2; `kernel/tests-only` cleared at seed 1
and capped at 2 and 3. Same cell is the same prompt, so capping-versus-clearing is **provider
sampling variation at a fixed prompt** - roughly 1 attempt in 3 gets under the cap. Reading "10 of
12 at the cap" as a ceiling was an over-read of a high failure rate that has a reachable tail, and
the ~11-16k-per-call figure above is what makes the variance reading the coherent one: a model that
usually needs 11-16k tokens but sometimes spends 32k+ reasoning is a variance story.

That is why a retry works at all. `run_agent` re-sends the *identical* prompt by design (a "you
returned nothing, try again" nudge would be a second prompt variant confounded with the retry) at
`temperature: 0.0`, so provider nondeterminism is its only mechanism - and that mechanism is not
negligible. **Measured, not predicted:** the first generation-2 run of `graph/full` took 2
`empty-content` retries (85,122 tokens) and went the full 8 steps, where all 3 generation-1 runs of
that cell died on step 1. `temperature: 0.0` is not bit-deterministic here.

**The mode asymmetry is an open question, not a finding.** Generation 1 cleared step 1 in 0 of 6
`graph` runs against 2 of 6 `kernel` runs, which invites the reading that the arm carrying the
extra fusion action space is the arm whose prompt exhausts the budget. Two measurements argue
against it. First, **Fisher two-tailed p = 0.455** - resolving a true 0-vs-33% split needs about 15
runs per arm. Second, the two arms' prompts are **almost the same document**: rendered from matched
workspaces they differ by **53 characters over 8 lines** - `mode: graph` versus `mode: kernel`, a
`start:` path string, and probe-state counters - out of ~32,300 characters, and the `graph` prompt
is the *shorter* of the two. A 0.16% difference consisting of one word and a path leaves very
little room for a mechanism. Report the clear rate split by mode rather than pooled, because
pooling would hide the question; but do not report the asymmetry as established.

The identified-but-**untested** fix is raising `max_tokens`. It is deliberately not pulled in this
matrix: doing so creates a population that cannot be pooled with these 12 rows or with any T8/T9
row. Recorded as a known lever, not as a result.

The comparison with `qkv_proj` is a comparison of two populations, not three: 9 of 96 there against
12 of 12 here, with the block prompt at ~9.4k tokens against ~2k. There were **0 invalid-YAML
(`parse_updates`) aborts**, so the v2 prompt fix holds. Only 2 runs made any submission, and
`in_loop_codes` records what they saw.

**The diagnostic was not usable by this model on this repair.** A fresh workspace stops with one
`L-TEMPLATE` on `kernels/norm.pkir.yaml` whose own text names the two-line fix, and the message
*narrows* on a second attempt: with the pin added but the divisor still `1.0` the parenthetical
goes from ``(`assume` carries no `D == <int>` predicate)`` to ``(`assume` carries `D == 1024`)``.
No run ever triggered that narrowing, because **no run ever added the pin** — all 12 final
documents still carry `assume: ['D % H == 0']`. One run sat on `L-TEMPLATE` for four consecutive
submissions while cosmetically re-quoting scalars and churning buffer tiers into fresh
`S-PLACEMENT` and `V-EQUIV` rejections; another set `operand: D`, which is precisely the encoding
the diagnostic's own first clause says PKIR v0.2 cannot express, and earned `L-UNSUPPORTED` for it.

Cost: **$0.102948** at the two list rates, **$0.119291** summed from the provider's own per-call
`usage.cost`, against a $0.60 ceiling. 22 API calls, 211,406 prompt + 495,696 completion tokens,
**96.0% of completion is reasoning tokens** — the same share as the 96-run matrix.

**Caveat on the gate columns.** `src/nomad/verifier/equiv.py` gained a G2 symbolic-equivalence gate
*during* this matrix, so the ladder columns span two code states and one row
(`kernel-full-unfused-sm86-s3`) carries `ladder_status: incomplete` with a `NameError` in
`ladder_error`, from probes that ran against a mid-edit tree. Its `deepest_gate_admitted` is `G1` —
the gates it genuinely earned — and its first-rejecting columns are left empty rather than
asserting a verdict it never got. A uniform re-probe of all 12 final documents at a later commit is
preserved per run in `record.json` under `gate_ladder_reprobe`, not merged into the CSV; under that
newer gate stack the pristine block document is rejected at **G2 with `V-EQUIV`** instead of G3 with
`L-TEMPLATE`, which per §5.2 is a *code* difference and not a hardware one.

### What `ablation_gen2b.csv` says — experiment 4, stage 1, on one start state

**6 runs**, `attention_block` / `sm86` / `unfused`, measured 2026-12-15 at `--target-gate G3`,
`--max-steps 8`, `--max-tokens 32768`. Four cells at `--max-retries 2` (`tag: retry`) and two
controls at `--max-retries 0` (`tag: ctrl0`). The CSV is the source of truth; this is a reading aid.

**This table does not pool with `ablation_block.csv`, for two independent reasons, both good.**
`driver_sha256` is `c9e85fe119f17ca7` here against `a913070cbb60e2fa` there — the bounded retry
policy landed between them. And `start_sha256` is `e7539fcaab90b7b5` against `4f98df5574e30c2a`:
the start state itself changed, because `harness/templates.py` landed a repair to the SDPA score
scale that rewrites `kernels/attn.pkir.yaml`. That is wanted work on a real numerical defect, so
the two generations are separated by a **deliberate fix to the start document**, not by an accident.
Note the start state moved in **verdict** as well as in bytes: `full` cells now begin at G2
`V-EQUIV` where they used to begin at G3 `L-TEMPLATE`. A reader comparing `start_first_rejecting_gate`
across the two tables is seeing that repair, not a change in the gates.

**An earlier attempt at this stage was discarded rather than reported.** Its six rows spanned two
start states, because the scaffold moved mid-stage and the two arms pick changes up differently:
`graph` cells call `init_run` and see the current scaffold, `kernel` cells read a cached pristine
tree and do not. Six rows spanning two start documents are worth less than four on one, so all six
were thrown away and the stage re-run on a frozen scaffold with the digest pinned per row. The
caches are now keyed on the scaffold digest, and `--pin-start` refuses to start a matrix whose
scaffold does not match, refuses a plan spanning two start states, and aborts a run **before its
first token** if its own start state disagrees.

#### The result

**`plan.yaml` was written in 0 of 6 runs.** Every run's `plan.yaml` is byte-identical to the
pristine start and still carries the six single-op groups `norm, qkv, split, attn, merge, out`.
**0 of 6 were admitted at G3.** Per mode, on the four comparable `retry` runs:

| mode | gates | steps | deepest admitted | final | `plan.yaml` |
|---|---|---:|---|---|---|
| graph | full | 8 | G2 | G3 `L-TEMPLATE` | not written |
| graph | tests-only | 8 | G0 | G3 `L-TEMPLATE` | not written |
| kernel | full | 8 | G2 | G3 `L-TEMPLATE` | not written |
| kernel | tests-only | 7 | G0 | G3 `L-TEMPLATE` | not written |

The two modes are **indistinguishable on every measure here**: same step count, same deepest gate,
same final diagnostic, and `plan.yaml` untouched in both. Fisher two-tailed **p = 1.000** for both
`plan.yaml` written and admitted-at-G3 (0/3 against 0/3) — a value that is arithmetically forced at
this n and cannot tell "no effect" apart from "no data", so it should never be quoted without its
denominator. By the rule of three the 95% upper bound on a zero rate is about `3/n`: **roughly 1 in
2 across all six runs, and 1 in 1 — no bound at all — at the 3 runs per arm the mode comparison
actually has.** An earlier version of this paragraph attached the 1-in-2 figure to the per-arm n,
which overstated the very hedge it was making. **It is a null, not a negative.**
What makes it worth stating is the precondition above: both advertised fusions were verified
reachable on *this* scaffold before any tokens were spent, so "the agent never fused" is a claim
about the agent and not about the action space. Pooled with the 12 `attention_block` runs of
generation 1 and the 96 `qkv_proj` runs, **`plan.yaml` has now never been written in 114 agent
runs** — those three populations are not poolable for statistics, but the count is a count.

**Experiment 4 remains undecided on the mode question**, and the reason is no longer structural:
the fusion moves exist and are reachable, the agent simply never reaches for them, and every run
ends at the same `L-TEMPLATE` wall that kernel-only editing also hits.

#### What the retry policy bought, and the reconciliation that proves it

| | retry (4 runs) | ctrl0 (2 runs) |
|---|---|---|
| steps reached | 8, 8, 8, 7 | 3, 6 |
| ended `max-steps` | 3 of 4 | 0 of 2 |

All four retry runs reached the step budget or near it; both controls died early. **Every row
reconciles under `api_calls == steps_ledger + retries`, 6 of 6.**

The identity was **restated mid-stage**, and the reason matters more than the fix: it was first
written as `api_calls == steps_used + retries`, but `steps_used` is `result.steps if result else
len(usages)`, so on an error row it *becomes* `api_calls` and counts calls rather than steps. On
`kernel/tests-only--retry` that form reads `13 != 13 + 6` and alleges a violation where none
exists; `steps_ledger`, which counts distinct `step` values in the `agent-attempt` ledger, gives
`13 == 7 + 6`. **A reconciliation identity has to be built from columns that fail independently —
a column derived from the one you are checking it against cannot disagree with it.**

#### Why runs fail, measured per call rather than per run

Failure is **content starvation, not a capability wall**. Across all 57 attempts in the stage:

* **Every empty completion has `completion == reasoning == 32768` and exactly 0 content tokens.**
* **Every success emits a small, stable answer**: 2011, 1428, 1132, 1189, 1168, 1189 content tokens
  in one run, and the same ~1.1k–2.0k band throughout. The task needs about 1.2k–2k tokens of
  answer; reasoning is what consumes the 32,768 budget.
* **One call succeeded while also spending the full 32,768** (reasoning 30,757 + content 2,011), so
  *reaching* the cap is not the failure. Reasoning consuming **all** of it before any content is.

Two fixes follow directly from that mechanism and **neither has been tested**: raising `max_tokens`
to 65536, and — better matched to the mechanism, since the problem is too much reasoning rather
than too little budget — a reasoning-effort control if the provider exposes one. Both are separate
populations and are recorded here as identified, not measured.

#### A pre-registered prediction, refuted

On the first run to abort, no step ever failed exactly once and recovered: the `X.` bucket was
empty where independence predicted about 1.7 of 7 steps, suggesting failures cluster within a step.
The prediction was registered as "if the shape is real the `X.` bucket stays near-empty across all
six rows". **It did not.** Over 40 steps at a pooled per-call empty rate of 20/57 = 0.351:

| bucket | observed | expected if independent |
|---|---:|---:|
| clean on first call | 26 | 25.96 |
| one failure then ok `X.` | **7** | 9.11 |
| two failures then ok `XX.` | 4 | 3.20 |
| never recovered | 3 | 1.73 |

chi-square 1.63 on 2 df, **p = 0.44 — independence is not rejected**, and `X.` is the *largest*
recovery bucket rather than an empty one. The clustering was small-sample noise in a single
7-step run, and the per-cell rates (0.167 to 0.538) show how wide that noise is. The hypothesis is
withdrawn.

#### Caveats

One seed per cell, so nothing here resolves a per-seed effect; the generation-1 table is the one
with 3 seeds. Three cells of the first attempt at this stage came back `runner-error` from a race
in this runner's own scaffold-probe cache — they spent no tokens and were re-run after the fix,
which now publishes shared trees atomically and is tested at 6 concurrent processes. The serving
`provider` is **not captured on any row here**: the response tee kept only `payload["usage"]`, and
OpenRouter returns `provider` beside it. Claims about which upstream served a call are therefore
made as **billing tiers** inferred from `cost_details`, never as provider identity.

### What `ablation_mt65536.csv` says — the output-budget probe

**2 runs**, `graph/full` / `attention_block` / `sm86` / `unfused`, seeds 1 and 2, measured
2026-12-15. Identical to the generation-2b `retry` configuration in every respect
(`--target-gate G3`, `--max-steps 8`, `--max-retries 2`, `start_sha256 e7539fcaab90b7b5`,
`driver_sha256 c9e85fe119f17ca7`) **except `--max-tokens 65536`**. A separate population from
`ablation_gen2b.csv` and never pooled with it: one knob differs by design, which is the whole point.

**This probe exists to test the main confound in E4's own null.** "The agent never fuses" and "the
agent never gets to answer" are both consistent with 0-of-6, because every failure in generation 2b
was `completion == reasoning == 32768` with zero content. Until the cap moves, a finding about the
agent cannot be told apart from a finding about our budget. `graph/full` is the cell chosen because
it is the arm that *can* write `plan.yaml`; a `kernel` run could not answer the fusion half at all.

#### The answer: the cap was not the constraint

| | 32,768 (gen 2b) | 65,536 seed 1 | 65,536 seed 2 |
|---|---|---|---|
| status | max-steps | max-steps | max-steps |
| steps (ledger) | 8 | 8 | 8 |
| api_calls / retries | 10 / 2 | 11 / 3 | 10 / 2 |
| deepest admitted | G2 | G2 | G0 |
| final | G3 `L-TEMPLATE` | G3 `L-TEMPLATE` x3 | G1 `S-SLICE`+`S-CAPABILITY` x4 |
| **`plan.yaml`** | **not written** | **not written** | **not written** |
| completion tokens | 152,939 | 339,554 | 231,721 |
| cost list / provider | $0.032475 / $0.059105 | $0.069900 / $0.073510 | $0.049347 / $0.077586 |

**`plan.yaml` is byte-identical to the pristine start in both runs. Neither fused anything.** Seed 1
reproduced generation 2b's outcome exactly — same status, same step count, same deepest gate, same
terminal `L-TEMPLATE` — for 2.2x the completion tokens and 2.2x the list cost. Seed 2 ended *worse*
than its own start state, which admits G0–G1 and rejects at G2.

**The failures did not go away; they moved up to the new ceiling.** Seed 1 produced three calls and
seed 2 two calls at `completion == reasoning == 65536` with exactly zero content — the identical
signature at twice the budget. So the durable statement is not "the budget is slightly too small"
but: **whatever the ceiling is, a reasoning-only response consumes all of it.** That generalises
past the two settings measured here, and it makes "raise `max_tokens`" a **measured non-fix** rather
than an untried lever. The remaining identified-but-untested fix is a reasoning-effort control, if
the provider exposes one — matched to the mechanism, because the problem is too much reasoning
rather than too little budget.

**Consequence for E4's null: the 0-of-6 stands on its own.** The most obvious objection to it is now
answered by measurement rather than by assurance, and that objection should be answered where the
null is stated, not in a footnote — it is a reader's first question.

#### `provider` is captured from here on, and it settles one earlier claim

These are the first runs whose rows carry the serving provider, because the response tee previously
kept only `payload["usage"]` and OpenRouter returns `provider` beside it. Six distinct providers
served 21 calls: `Inferact vLLM`, `InferenceNet`, `Morph`, `Particle AI`, `Relace`, `Wafer`.

The claim that had to be downgraded to "billing tiers" is now observable, and both halves hold:

* **Deterministic repeat, by name.** Seed 1 calls 3 and 4 are both `Relace`, both zero content,
  consecutive at one step on an identical prompt.
* **Provider identity is not destiny, by name.** Seed 1 call 5 is *also* `Relace`, same step, same
  prompt — and it succeeded with 1,185 content tokens. `Inferact vLLM` likewise appears on both
  sides: seed 2 call 2 succeeded with 2,724 content tokens and call 8 returned zero content at the
  cap. Two providers are now observed failing *and* succeeding on identical prompts.

Per §"What the numbers are, and are not", this does **not** retroactively upgrade the generation-2b
rows: they carry no `provider` field and still say billing tiers.

#### A correction to an earlier finding of this file

Generation 2b reported a "stable ~1.1k–2.0k content-token band" on successful calls. The probe
**exceeds it**: 6,075, 3,507, 2,724, 2,763, 2,722 and 2,665 content tokens appear across the two
runs. So a larger budget does sometimes buy a longer answer — it did not buy a better one here, and
the deepest gate was unchanged or worse. The band is a property of the setting, not of the task, and
should not be quoted as though it were the latter.

#### Caveats

Two runs, one cell, one mode, one seed each. The mechanism claim — reasoning-only responses consume
whatever ceiling they are given — rests on five saturating calls at 65,536 and does not depend on the
seed. The outcome claim — doubling the cap changes nothing — is n=2 and is stated as such. Neither
run is evidence about `kernel` mode at 65,536, which was not measured.

### What `ablation_t10.csv` says — the retry policy as a controlled experiment

**12 runs, curated 2026-12-15** from `gpu/out/20261215-133708-DESKTOP-B4P9GC3/{retries0,retries2}/agent/ablation.csv`
by concatenation, control arm first. No arithmetic and no derived column: the schema is **the same 59
columns as `ablation_gen2b.csv`**, byte-for-byte in the same order, so the two files are directly
comparable where their knobs agree.

```sh
# curation is a concatenation of the two arms, in control-first order
#   gpu/out/20261215-133708-DESKTOP-B4P9GC3/retries0/agent/ablation.csv   (max_retries 0)
#   gpu/out/20261215-133708-DESKTOP-B4P9GC3/retries2/agent/ablation.csv   (max_retries 2)
# -> experiments/ablation/ablation_t10.csv
```

**This is the cleanest controlled comparison the agent track has.** Every variable is held except
one, and the held values are in the file rather than in this prose: `task qkv_proj`, `cell
graph/tests-only`, `start scratch`, `device sm86`, `model deepseek/deepseek-v4.1-flash-1214`,
`prompt_arm v2-measured`, `start_sha256 2eed05060129f35e`, `max_steps 6`, `max_tokens 32768`,
`driver_sha256 c9e85fe119f17ca7` — **all 12 rows, both arms**. The only column that differs is
**`max_retries`: 6 rows at 0, 6 rows at 2**, seeds 1–6 in each.

**Why a separate file rather than a `max_retries` column on `ablation.csv`.** Same reason as
`ablation_gen2b.csv` and `ablation_mt65536.csv`: `ablation.csv`'s 96 rows carry
`a913070cbb60e2fa`, and §"The retry policy, and why it stops new runs pooling with T8/T9" above
forbids pooling across the digest. Adding a column to the old file would put rows from two drivers
in one table and make the pooling rule a thing a reader has to remember rather than a thing the
directory layout enforces. **`max_retries=0` is a control for the retry policy, not a re-run of
T8/T9** — it is the new driver with the policy disabled, which reproduces the old loop call-for-call
but is not the old loop.

**What it shows, and the two halves point opposite ways.**

```text
arm        runs  admitted  max-steps  agent-error  api_calls  retries  retry kinds
max_retries=0     6     0         1           5          22        0   (5 terminal empty-content)
max_retries=2     6     0         4           2          40        8   empty-content x8
total            12     0         5           7          62        8
```

* **Survival improves: 1/6 → 4/6 reaching `max-steps` instead of dying on an unusable reply.** Fisher
  two-tailed **p = 0.242** (one-tailed 0.121). **That is unpowered, not corrected away** — it is not
  significant before any multiplicity correction, so correction does not arise. Worth knowing that
  the design *can* reach significance at this n: 5/6 vs 0/6 would give p = 0.015 and 6/6 vs 0/6
  p = 0.002. The sample is the limit, not the instrument. **Do not quote the survival effect as a
  result.**
* **Repairs do not improve: 0 of 12.** `admitted` is `False` in all 12 and `loop_admissions` is 0 in
  all 12. This needs no p-value. An exact one-sided 95% upper bound on the repair rate is **22.1%**.
* **The agent was genuinely shown mismatches.** Read from the `log.jsonl` ledgers rather than from
  these rows: **54 in-loop checks carrying 59 `D-MISMATCH` codes across the 12 runs**, with live
  `metrics.difftest` numbers (e.g. 305,082 of 393,216 elements differing, `max_abs_err: Infinity`).
  The handful of in-loop checks that exit 0 are all `gate: parse` — `--upto G0` — and are not
  repairs.

**So this is the session that separates two explanations the project could not previously tell
apart.** Every earlier 0-of-N could be attributed to the loop dying before the model got a second
turn. Here the policy was live, fired 8 times, and the loop survived in 4 of 6 — the feedback
arrived repeatedly and the repair count is still zero. **For those four runs the driver is no longer
the explanation.**

**A qualitative finding that is cheap to state and is in the ledgers rather than in these columns:
the trajectories oscillate rather than converge.** Seed 3 of the retry arm runs `L-TEMPLATE,
L-TEMPLATE, L-TEMPLATE, D-MISMATCH, L-TEMPLATE, D-MISMATCH`; seed 4 runs `D-MISMATCH, L-TEMPLATE,
D-MISMATCH, D-MISMATCH, L-TEMPLATE, D-MISMATCH`. **Seed 6 ends on `L-TEMPLATE` having twice reached
`D-MISMATCH`** — it regressed from "lowers but computes wrong numbers" to "does not lower at all",
which is why its `deepest_gate_admitted` is `G0` while the other five are `G3`. The agent trades one
rejection class for another instead of refining a near-miss, which is consistent with
`max_abs_err` being `inf` or `FLT_MAX` throughout. **Why it oscillates is not answered here** and is
filed as open in `gpu/REQUESTS.md`.

#### One artifact defect, because a reader could use it to discard the whole result

Both arms' `agent/env.json` carry `"gates_unavailable_here": ["G4","G5"]` with an
`unavailable_reason` that refutes itself — it states `torch.cuda.is_available()=True` for the `cuda`
backend and then lists the gates as unavailable. **G4 demonstrably ran**: `g4_status: rejected` with
real `D-MISMATCH` codes in 11 of the 12 rows, and live mismatch counts in the in-loop ledger. That
field is a stale template string, not a description of this run. **Cite the per-run columns and the
`log.jsonl`, never that `env.json` field.**

#### Caveats

One cell, one task, one start state, 6 seeds per arm. The survival contrast is n=12 and underpowered;
the 0-of-12 repair count is the quotable half. Nothing here is evidence about `kernel` mode, about
`attention_block`, or about `full` gates — and the per-call abort rate measured here, **15 of 62
(24.2%)**, is a *subgroup* of `ablation.csv`'s `26 of 184` (14.1%) rather than a correction to it:
`graph/tests-only` burns about 2.5x the reasoning tokens per call of `full`, so a higher rate in this
cell is the crowding-out mechanism confirming itself. Do not quote 24.2% as the task-wide rate.
