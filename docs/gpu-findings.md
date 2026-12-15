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

Every session is at a different commit — **always check `env.json: git_head` before reading an
`on-gpu/` row as a hardware result rather than a code difference.** That caution is not theoretical:
§9 below turns on a field that was absent in one session and present in a later one for no reason but
the commit.

| session | commit | notable |
|---|---|---|
| `20261215-023650` | `1245896` | first `sm_86` session; `qkv_proj` admitted G5 |
| `20261215-024012` | `595c074` | — |
| `20261215-025134` | `7d5fb4a` | pre-dates the `m09` fix; `full` reads 12/13 + 1 error |
| `20261215-030008` | `2a5b35e` | first `full` **13/13**; `attention_block` reaches **G2** |
| `20261215-031003` | `c245979` | — |
| `20261215-031522` | `82ff10c` | T6: `gates` repeated **5x**, `mutants` 13/13; fused `norm_qkv` green (341 passed) |
| `20261215-033005` | `7ec784b` | **first fully green sweep** — every stage `ok`, `tests` included |
| `20261215-034029` | *(unrecorded)* | **T8**: first `D-MISMATCH` ever shown to an agent loop. No `env.json` — the agent runner writes none, which is §10's provenance finding |
| `20261215-040353` | `e636438` | **four stages only** (`env gates latency baselines`) — a `--only` run, not a sweep; do not read a missing stage here as a failure |
| `20261215-041005` | `fd97407` | ten stages, `tests` **FAILED** — one of the eight `tests` failures in §7 |
| `20261215-041509` | *(unrecorded — see below)* | **first whole-block G4**: all six regions lower, G4 rejects with 2 real failures + 3 reference gaps (§9b) |
| `20261215-041620` | *(unrecorded)* | **T9**: 6 seeds/arm, 5/6 vs 0/6 → **p = 0.0152** two-tailed (~~`p = 0.0079`~~ — that is the 5/5-vs-0/5 figure *after excluding the two runs that produced no document*, stated correctly further down this file and wrongly compressed into this cell). Source for `latency/on-gpu/agent_g5.csv`, and **the one curated session with no `env.json`** |
| `20261215-043008` | `22b226d` ~~`6fc8f0f`~~ | filed the G2 `V-EQUIV` test regressions; scaffolded block drops to **G1**. **The one row in this table whose commit was wrong** — `6fc8f0f` is the box's *push*, `22b226d` is the tree that ran, and `6fc8f0f`'s parent is `22b226d`. See the note below the table |
| `20261215-044007` | `6f3ad4e` | `V-EQUIV` moves `m09` and `m11` to G2 (§2) |
| `20261215-045008` – `-060006` | `1691124` … `80f60d9` | ~~six~~ **seven** routine ten-stage sweeps — `045008` `050004` `051005` `052008` `053008` `055008` `060006`; `mutants` and `gates` identical throughout. `053008` has `tests` **FAILED**. **This range also spans two sessions that are not sweeps and are listed separately below, which is why the count and the span disagree** |
| `20261215-050410` | *(unrecorded)* | **§9c's session**, and the range above would have hidden it: `blk1024` + `blk256` only, **no `summary.csv` and no `env.json`**. Head `1fa3a29` is the box's own report, not a recorded field |
| `20261215-053444` | `3d5a1d1` | `agent` + `agentws` only — an agent run, no sweep. ~~*(unrecorded)*~~ **Its commit IS recorded, in `agent/env.json` rather than at the session root** — found 2026-12-15 16:10, see the correction below the table |
| `20261215-061005` | `4058b58` | **lost four stages to a `set -u` abort and reports six-for-six `ok`** (§12) |
| `20261215-062004` | `6842899` | **the `env.json` in all three `on-gpu/` directories is this one.** First `blk1024`+`blk256`: 12 of 12 own-binding G4 verdicts on silicon |
| `20261215-064005` – `-070009` | `8d14a12` … `644e52e` | `064005` widens the compile spreads (§ `compile_sessions.csv`); block G4 repeats |
| `20261215-071008` | `b9cdeeb` | `blkall`'s first appearance: **`FAILED`, no workspace** — one session, fixed by the next commit |
| `20261215-072005` | `172f26a` | **first whole-block G5**: admitted at `timing`, cuda-events, 8 of 12 rows |
| `20261215-073006` | `2bf9349` | admission reproduces, timing does not (§11) |
| `20261215-074007` | `248251e` | last session without `b720aeb`; `split` still errors |
| `20261215-075008` | `3a11883` | first session **with** `b720aeb`: `split` times, coverage 10 of 12 |

**One row's commit was wrong, and the mechanism will catch others: the box cites its push, `env.json`
records the tree.** I checked all 23 rows of this table that name a commit against the session's own
`env.json: git_head`. Twenty-two match. `043008` did not: the table said `6fc8f0f`, the session ran
`22b226d`, and **`6fc8f0f`'s parent is `22b226d`** — it is the commit in which the box *pushed the
results of* that session. The box's own filings use the same convention (`gpu/REQUESTS.md:709`, "at
`6fc8f0f`, pytest = 3 failed, 457 passed"), and they are not wrong to: from their side the push is how
they name the work. But a column in a table whose stated purpose is "check `git_head` before reading
an `on-gpu/` row as a hardware result" has to carry the tree, not the announcement.

**Nothing measured is affected, and saying so is part of the correction.** `git diff 22b226d 6fc8f0f`
touches `gpu/REQUESTS.md` and `gpu/TASKS.md` and nothing else — no `src/`, no `experiments/`, no
`tests/`. The tree under test is identical, so every number from `043008` stands exactly as reported.
This is a provenance-label error, not a measurement error, and the distinction is worth keeping clean:
**the reason to fix it is that the next person to run `git show <commit>` to reconstruct what ran would
get a file list with no code in it and no way to tell that was wrong.** The same off-by-one push/tree
confusion is also in `gpu/TASKS.md:962`, which calls `6fc8f0f` the session's "head"; corrected there.

**`041509`'s commit column said `dc333fa` and that figure is recorded nowhere in the session.** The
directory contains one subdirectory, `blk/`, whose `run.json` has no commit, sha or digest field, and
there is no `env.json`. So the attribution was **inferred from timing and sat in the same column as
values that were actually recorded** — the table's own convention marks `034029` and `041620` as
*(unrecorded)* for exactly this situation, so one table was treating the same case two ways. Now
marked. **A recorded commit and a reconstructed one must not share a column unmarked**, which is the
same rule as a GPU-measured and a GPU-less number never sharing one.

~~**Six session directories have no `env.json` at all** — `034029`, `041509`, `041620`, `050410`,
`053444` and `preflight-t8`~~ — **corrected 2026-12-15 16:10: it is FIVE.** `034029`, `041509`,
`041620`, `050410` and `preflight-t8` have no `env.json` anywhere under them. **`053444` does — at
`agent/env.json`, not at the session root** — and it records `git_head 3d5a1d1b36139b12…`, which is a
real commit and an ancestor of `HEAD`, so that session's tree is fully recoverable. I had looked for
`<session>/env.json` and reported the absence of a path as the absence of a fact; the file was one
directory down the whole time. **This is the third time today that a search for a filename answered a
question about a fact** — the `plan.yaml` glob in §14 and the `own_binding` presence test are the
others — and it is the only one of the three where the mistake made our evidence look *worse* than it
is. The remaining five bypassed `run_gpu.sh` and were invoked by hand. That set still includes
**two of the three agent sessions the paper's §5.5 rests on** and the first whole-block G4 that §9b
rests on.

**And it dates an improvement nobody had noticed.** The agent runner *gained* the `env.json` write
between `041620` and `053444` — **1 h 18 min apart** — so "the agent runner writes no `env.json`" is
true of `041620` and false of the runner. `053444`'s copy also records `git_dirty`, `driver_sha256`,
`prompt_arm`, `model`, the token rates and the executable-gate set, which is more provenance than a
sweep session's root `env.json` carries. The honest statement about `041620` is that its *run
predates* the field, not that the runner never writes one. **So the new `runner_sha256` field cannot describe any of the sessions whose provenance
is weakest, because its value comes from running the script they did not run.** That is not an
argument against the field — it closes a real gap for the twenty-eight sessions that *do* go through
the runner — but it is worth stating, because a provenance field is most tempting to trust precisely
where it is absent. `run_gpu.sh`'s own comment already names the mechanism: *"a task reachable only
by hand gets run by hand occasionally and skipped the rest of the time."* The corollary is that it
also gets *recorded* by hand, which is to say inconsistently.

**That table is a list, not a count, deliberately.** It was nine rows ending at `044007` and claiming
`044007` was "the current curated source for all three `on-gpu/` directories" — stale on both halves.
The `env.json` in each of those directories carries `git_head 6842899`, i.e. `062004`; and the
latency directory no longer *has* a single source, since `block_g4.csv` spans five sessions and
`block_g5.csv` four. **A "current source" field is the wrong shape for a table that became additive**,
which is the same lesson as `compile_sessions.csv`: when new data would disturb a pin, add rows and
name their sessions rather than re-point a provenance field.

---

## 1. `qkv_proj` is admitted through G5 on silicon

The headline. `gpu/out/*/gates.csv` → `experiments/latency/on-gpu/qkv_g4_g5.csv`, **96 rows = 3 shape
bindings x 32 draws, over 28 sessions at 28 different commits** (refreshed 2026-12-15 from 33 rows /
11 draws / 7 sessions — see the subsection below for what that changed).

**G4 difftest passes at every binding, in all 96 measured rows.** `mismatched: 0` of 393,216 /
3,000,000 / 64 elements; `max_abs_err` 0.0625 / 0.0625 / 0.0 — **exactly one distinct value per shape
across all 28 sessions**. The plain
`single` linear pattern takes no `GROUP_ATOL` floor (§7 of `docs/tolerances.md`), so these pass on
`ATOL = RTOL = 2e-2` both before and after the tolerance work. This is the first time the project's
correctness gate has judged anything by execution rather than by argument.

**G5 timing, against the group's eager fp16 baseline. 32 draws per shape** — 28 sessions, one of
which (`20261215-031522`, T6) repeated the stage 5x on purpose:

| shape | speedup median | geomean | observed range (n=32) | `kernel_ms` spread | `torch_ms` spread | reading |
|---|---:|---:|---|---:|---:|---|
| `128x1024x3072` | 0.968 | 0.975 | 0.903 – 1.037 | 7.7% | 7.5% | **parity** |
| `1000x1000x3000` | **1.109** | 1.109 | 1.096 – 1.127 | 2.9% | 1.7% | **every draw above 1.00** |
| `1x64x64` | 1.847 | 1.818 | 1.356 – 2.077 | 64.0% | 30.4% | not quotable — see below |

The one defensible speedup claim in this project is **median 1.109x at `1000x1000x3000` over 32
draws**, because at 0.22 ms the shape is long enough to swamp the measurement floor. **Quote three
significant figures with the draw count, not two decimals**: the median is 1.1090, which rounds to
**1.11** and not to the 1.10 this file carried, and a two-decimal headline sitting exactly on a
rounding boundary will be wrong again at the next sweep. `1.109 (n=32)` cannot be.

### This table covers 7 of 28 sessions, and refreshing it strengthens the headline while breaking two of its supporting claims

**The committed table is the most out-of-date artifact on this track, on the project's single most
load-bearing number.** It carries 33 rows over seven sessions (`023650`–`033005`). **Every session
since has also produced a `qkv_proj` G5 timing row** — 28 in total — and passing all of them to the
same `gpu_gates.py` yields **96 rows, 32 draws per shape**:

| shape | published (11 draws, 7 sessions) | all 28 sessions (32 draws) |
|---|---|---|
| `128x1024x3072` | 0.909 – 1.035 | **0.9026 – 1.0368**, spread 14.9% |
| `1000x1000x3000` | **1.101 – 1.109**, median 1.104 | **1.0956 – 1.1268**, median **1.1090**, geomean 1.1089, spread **2.85%** |
| `1x64x64` | 1.646 – 2.050 | **1.3557 – 2.0771**, spread 53.2% |

**Of the 32 draws at the headline shape, 18 fall outside the published `1.101–1.109`** — two below
(1.0956, 1.0990) and sixteen above. So the published interval is not the range; it is the range of
the first seven sessions, and the majority of the evidence sits outside it. *"Both timers are stable
to under 2%"* also fails: over 32 draws `kernel_ms` spans **2.86%** and `torch_ms` **1.73%**, so the
kernel timer is the one that breaks it.

**Say the weakening plainly, and then say what got stronger, because the second is larger.** What the
refresh costs is a precision claim. What it buys is coverage: **every one of the 32 draws is above
1.09, and every one is above 1.00**, across 28 sessions at 28 different commits spanning the whole
day. A median of 1.1090 over 32 draws from 28 independent sessions is a *better* result than 1.104
over 11 draws from 7, even though the band around it is 2.85% rather than 0.7% — and it is better
for the reason this file keeps returning to: **an invariant that survives many different states of
the tree is evidence about the quantity, whereas a tight band inside one week-old cluster of commits
is partly evidence about the cluster.** The honest interval is **1.096–1.127**, stated as the
*observed range with its n* and never as "the" interval; the honest draw count is 32.

**One more correction, and it goes against us: I wrote "the honest headline is unchanged at 1.10x"
and that is wrong.** The median moved **1.1035 → 1.1090**, which at two decimals is **1.11**. The old
figure rounded to 1.10 honestly; the new one does not, so quoting 1.10x now *understates our own
result at the precision we state it to*. The fix is **not** to quote 1.11x — 1.1090 sits almost
exactly on the rounding boundary and a two-decimal headline will be wrong again at the next sweep.
**Quote `1.109` with `n = 32`.** Three significant figures with its draw count attached cannot be
falsified by one more session the way a rounded two-decimal figure can. (Caught by the coordinator;
I had assumed the headline was the stable part and checked everything around it.)

**G4 gains outright, with nothing to withdraw.** All 96 rows are `g4_ok` with `mismatched: 0`, and
`max_abs_err` takes **exactly one distinct value per shape across all 28 sessions** — 0.0625 / 0.0625
/ 0.0. That is the G4-determinism claim going from seven sessions to 28 with no change in the number.

**Refreshed 2026-12-15 as a coordinated change, because this one was not a safe unilateral `cp`.**
`report/main.tex` stated `1.101–1.109`, `11 draws`, `33 measured rows` and `seven sessions` in at
least three places (`:1389`, `:1792`, `:1798`), and `report/check_numbers.py` pinned against the
committed CSV. Unlike `compile_sessions.csv` — whose pins are quantifier-based, which is why
refreshing *that* one was safe to do alone — this table's pins were **extremal**, so the regeneration
had to land with the paper's edits in one commit. The arithmetic was reported first and the decision
taken by the coordinator; the CSV was then regenerated and **read back from disk** rather than
trusted from the generator's own stdout.

**And the pins are being converted from extremal to quantifier form, which is the part that stops
this recurring.** A min–max pin on a table that keeps accumulating sessions is a scheduled
stale-figure event — this table's spread has widened on every refresh, exactly like
`M1-K64-N64`. What gets pinned instead are the claims that survive accumulation: **every draw above
1.09**, **every draw above 1.00**, **median 1.109 at n=32**, **one distinct `max_abs_err` per
shape**. The observed range lives in prose with its *n* and is not pinned. `attn`'s min/max pin stays
extremal, because that set is settled at four observations and quoting a proper subset was the error
being prevented. **Three tables, three pin shapes, each matched to whether its data is still
arriving.**

The other two need saying plainly:

- **`128x1024x3072` is at parity, and the spread is in the baseline, not the kernel.** The GPU box
  worked this out before we did, and it got cleaner with every draw — **at 32 draws it is the most
  clearly bimodal distribution in the project.** `torch_ms` splits into **26 draws in
  0.04590 – 0.04630** (a 0.9% band) and **6 draws in 0.04895 – 0.04935**, separated by a **2.645 µs
  gap with nothing whatsoever in it** — twenty times the next largest gap in the sorted series
  (0.158 µs). Which cluster a session reports is a property of eager's dispatch that run, not of the
  kernel. Quoting any single session here is quoting a coin flip: the repo previously carried `0.966`
  from session `20261215-023650`, and `-024012` would have supported "3.4% faster" just as well. This
  is why `gpu_gates.py` reads every repeat.

  **One thing the refresh makes less flattering, stated rather than smoothed.** At 11 draws this read
  as a symmetric straddle of 1.0 — "two clusters, ~0.965 and ~1.031". At 32 draws it is **26 below 1.0
  and 6 above**, spanning 0.9026 – 1.0368. So the kernel is behind eager at this shape in **81% of
  draws**, and "parity" is the right word only because the gap is small, not because the sign is
  balanced.

  **The sign is decided by the baseline's cluster and by nothing else — at 32 draws that is a
  demonstrated fact rather than an interpretation.** All **6** draws above 1.0 are exactly the **6**
  in `torch_ms`'s high cluster. No low-cluster draw is above 1.0 and no high-cluster draw is below
  it: perfect separation, zero exceptions. **And the split happens inside one session**: `031522`,
  which repeated the stage 5x on purpose, returned 1.0352 / 1.0307 / 1.0290 / 0.9647 / 0.9644 — three
  high and two low from a single pull of a single commit. That rules out every between-session
  explanation (tree state, driver, build) and localises it to per-run dispatch, which no amount of
  cross-session data could have shown.

  **A correction to the paragraph above, which overshot in our own disfavour.** An earlier version
  said `kernel_ms` "spans 0.04734 – 0.05098, so the old claim that *all* the variance is in the
  baseline is too strong — the kernel contributes some". That reads as a distributed widening and is
  not what the data shows: **30 of 32 draws sit in 0.04734 – 0.04796, a 1.32% band, plus exactly two
  outliers** (0.05062 at `031003`, 0.05098 at `065008`). The original claim is substantially right
  and wanted qualifying, not softening — **and the qualification is the specific, checkable part**:
  those two outliers carry the two lowest speedups in the whole table (0.9092, 0.9026), so the
  published range's *minimum* is a kernel excursion rather than baseline behaviour.

  **The generalisation, which cost the coordinator a near-miss and me a wrong sentence: a gap is
  evidence of separation, not of clustering.** `kernel_ms`'s largest gap is 2.661 µs and `torch_ms`'s
  is 2.645 µs — near-identical, and a first read of that said "the kernel is bimodal too", which
  would have contradicted the dispatch explanation the paper gives. It is not. Torch's gap separates
  **26 from 6**; the kernel's separates **30 from 2**. Same gap size, opposite structure. **The
  cardinality on each side is the claim and it is not in the gap statistic** — printing the draws by
  session settled in one query what the summary number could not distinguish.
- **`1x64x64` is 64 elements.** The ~1.85x is launch and event overhead, not arithmetic — at 32 draws
  `kernel_ms` swings **64.0%** and `torch_ms` **30.4%** run to run (it was 35%/28% at 11 draws, so
  the kernel side roughly doubled). The GPU box's own `qkv_baselines.md` says the same ("for the tiny
  shape read the ratio, not the absolute value"). It is in the table because it was measured; it is
  not evidence of a fast kernel.

  **This row is the one the refresh changed most, and it changed in the direction that matters least**
  — the median barely moved (1.8795 → 1.8473) while the range went 1.646–2.050 → **1.356–2.077**, a
  53% spread. A figure already marked "not quotable" getting less quotable costs nothing; the same
  widening on the headline row would have been a problem. **Which is the argument for marking a row
  unquotable at the time you measure it rather than when someone tries to quote it.**

Two things about the G5 method, both verified in `src/` (read-only) rather than assumed:

- `nomad.difftest.harness.time_ms` is a **loop mean** over 100 iterations after 10 warmups, with one
  CUDA event pair around the whole loop. `experiments/latency/block_latency.py` reports `ms_median`,
  the median of 100 **per-call** event pairs. The two are different quantities; they must not be
  compared or merged into one column.
- `kernel_ms` and `torch_ms` use that same timer on the same inputs, so the ratio is
  apples-to-apples (`src/nomad/difftest/groups.py:477`). The baseline is eager fp16
  (`GROUP_BASELINES`), deliberately not the fp32 oracle, and not SDPA or `torch.compile`.

Eager is the right baseline for this GEMM: the GPU box's own
`experiments/latency/on-gpu/qkv_baselines.csv` measures `torch.compile` at **0.44x of eager** on the
same shape (`0.4381` in the curated session, `0.4476` in `20261215-044007`) — compiling it makes it
slower, so eager is the harder baseline rather than the flattering one.

**Do not promote that to a claim about `torch.compile` in general, and do not quote it as a geomean.**
Per shape it is `0.438`/`0.448` at `M128-K1024-N3072`, `0.401`/`0.453` at `M1-K64-N64`, and
**exactly `1.0` at `M1000-K1000-N3000` in both sessions** — at the large shape compile and eager are
the same call, so there is nothing to win or lose. The geomean over the three is therefore `0.56x`
(curated) / `0.59x` (`044007`), and a session summary line reporting "geomean 0.59x" is that figure,
not the per-shape one. A flat "`torch.compile` is 0.45x" overstates it by averaging in a shape where
the two are identical.

**Two further cautions, from three more sessions (`045008`, `050004`, `051005`).** The figure is
stable in character and unstable in its last digit, and the word "speedup" is doing damage:

- **A "speedup" below 1.0 is a slowdown, and every one of these is below 1.0.** At
  `M128-K1024-N3072` the raw numbers are eager `0.0490 ms` against compile `0.1085 ms` — compile is
  **2.2x slower**. Reporting that as "0.58x" is arithmetically fine and rhetorically backwards; in
  prose it should read *`torch.compile` was 1.7x slower than eager on these shapes*, which is the
  same fact and cannot be misread as a win.
- **The geomean drifts across sessions: `0.56x`, `0.55x`, `0.58x`.** Same host, same shapes, same
  commit family. Almost all of it is the smallest shape, whose `compile_ms` moved `0.1065 / 0.1091 /
  0.0949` — so quote it to two significant figures at most, and prefer a range to a point.

  **Updated 2026-12-15 with the full sweep, which is the figure to use: `0.54x` to `0.64x` over the
  24 sessions that ran `qkvcompile`.** Min `0.54` (`061005`, `072005`), max `0.64` (`064005`), a
  1.19x spread. The three values above are a window onto that, not the extent — enumerating three
  sessions when 24 exist is the same understatement as quoting `attn` at `0.5574--0.6454` when a
  fourth session put it at `0.8012`, and it is in the same direction, making our own number look
  tighter than it is. **`report/main.tex:1839` already states the range as `0.54--0.64x`, inverted
  to `1.6--1.9x slower`** — so this sweep is an independent confirmation of the paper rather than a
  correction to it, which is the rarer outcome and worth labelling as such. The two files that still
  quote a point are `report/README.md:259` (geomean **`0.59x`**, offered as the *correction* to the
  flat `0.44x` error — so the fix for an over-precision error is itself one session's value) and
  this track's own note in `gpu/TASKS.md`. Routed and corrected respectively.
- **`M1000-K1000-N3000` returns `0.243712 ms` for *both* implementations in all three sessions,
  bit-identical.** Identical rather than merely close, reproduced six times, is not a coincidence and
  is not evidence that compile "ties" there — it is the signature of both paths dispatching the same
  cuBLAS kernel with the timer quantizing to the same value. That shape contributes an exact `1.000`
  to the geomean and therefore pulls it toward 1 for a reason that has nothing to do with
  `torch.compile`'s quality. Worth excluding, or at least naming, whenever the geomean is quoted.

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

Counts re-derived from `on-gpu/mutants.csv` by this track, not copied from `summary.csv`.

**Updated 2026-12-15 with every session, counted by command rather than tallied by eye.** Of the
**26** sessions that ran the `mutants` stage: **23** report `full 13/13 caught, 0 error`, **3**
report `full 12/13 caught, 1 error` (`023650`, `024012`, `025134` — all before the `m09` fix), and
**19** report `tests-only 10/13 caught, 3 ADMITTED, 0 undecided`, which is every session since the
`tests-only` arm existed at `041005`. The `12/13 → 13/13` step lands exactly at `030008`, which dates
the `m09` exit-2 repair from the artifact rather than from the commit that claims it — the same
construction as the `split`/`git_head` table in the attribution section below.

*(This paragraph previously read "in **both** of the sessions that postdate the `m09` fix" and then
listed **three**, and "identical in all **six** sessions" where there are 19. The count-versus-list
contradiction is the one this track has been routing to other tracks all day, sitting in its own
file, two sections above where the rule is stated.)*

**The repetition is the weaker half and the perturbation is the stronger one.** Nineteen identical
runs of an unchanged pipeline mostly establish that the pipeline is deterministic. What is worth
something is that the totals held **across** the `V-EQUIV` gate change at `043008`, which moved
`m09` from `G3 L-TEMPLATE` to `G2 V-EQUIV` and `m11` from `G4 D-MISMATCH` to `G2 V-EQUIV`: *where*
two mutants are caught changed, and *how many* are caught did not. **An invariant that survives a
perturbation is evidence about the quantity; one that survives repetition is evidence about the
apparatus.** `m11` is the case that matters — a skipped K-tile used to require the GPU to detect and
is now caught statically, before G3, which weakens one of our own arguments for difftest and is
reported in §9 rather than buried.

**The gap narrows, and we report the narrower number.** 12-vs-7 was never a claim about the gate
stack; it was a claim about a host that cannot run G4. With G4 live, `m05-dropped-barrier`,
`m11-skipped-k-tile` and `m13-missing-mask` are all caught by difftest alone. On silicon the honest
pair is **13-vs-10**, and the advantage it describes is 3 mutants, not 5. Anything citing 12-vs-7 as
the gate advantage is citing a hardware limitation.

Two of those three have since moved, and the next subsection is the correction, not a footnote to
it: `m11` is now caught at **G2 `V-EQUIV`** in 0.05 s with no GPU, so it is no longer an example of
difftest reaching something the static stack could not. **The 13-vs-10 pair above is unchanged** —
both arms still catch `m11`, so nothing in this table moves — but the *reason* the arms agree on it
has changed, and the sentence above should be read with that subsection, not without it.

### `V-EQUIV` moved two mutants earlier, and one of them off hardware entirely

Session `20261215-044007` at the G2 symbolic-equivalence gate, curated into
`on-gpu/gate_delta.csv`. The `delta` column shifts: **"gates catch it earlier" 7 → 9, "same" 3 → 1.**

| mutant | `full` gate before | now | what changed |
|---|---|---|---|
| `m09-no-transpose` | `G3` `L-TEMPLATE` | **`G2` `V-EQUIV`** | a lowering *refusal* (exit 2, charged to us) became a clean verification rejection |
| `m11-skipped-k-tile` | `G4` `D-MISMATCH`x3 | **`G2` `V-EQUIV`** | **needed execution before; now caught statically** |

**`m11` is the one that matters.** A skipped K-tile previously required a GPU to detect — it was one
of the three mutants cited just above as proof that difftest alone catches things the static stack
missed. It no longer is. That is the project's own claim moving in the project's favour, so it is
worth being precise about what it costs: **the 13-vs-10 pair is unchanged** (both arms still catch
`m11`), but the *reason* the arms agree on it has changed from "both catch it, one by running it" to
"the static stack catches it first".

Reproduced on this GPU-less host rather than taken from the session, which is the point — G2 is
host-independent, so this holds everywhere, not just on `sm86`. `run_study.py` labels both itself:

```text
m09  observed G2 verify V-EQUIV   status=caught  agreement="caught EARLIER than predicted (G2 < G3)"
m11  observed G2 verify V-EQUIV   status=caught  agreement="caught EARLIER than predicted (G2 < G4)"
```

And the diagnostics name the repair rather than just the disagreement, which is the difference
between a gate and a test:

- `m09`: *"matmul reads `B[kt]` as [k, n] because transpose_b is false, but its extents [64, 32] are
  [n, k] ... declare `transpose_b: true` here, or stage `B[kt]` in [n, k] order"*
- `m11`: *"the region accumulates 32 of the reference's 64 products and omits 32: a trip or a tile of
  the contracted axis is never accumulated"*

**What replaces it is stronger, and it is a different kind of claim.** The three rows that do *not*
resolve in tests-only's favour resolve against it entirely — they reach G5 and exit 0:

| mutant | defect | why difftest misses it |
|---|---|---|
| `m04-plan-pattern` | illegal fusion plan | lowered source **byte-identical to the control** (`lowered_sha256` equal). No execution-based gate can see it on any host. The GPU-less table argued this from a hash; the GPU proved it by admitting the kernel. |
| `m06-missing-store-wait` | dropped store wait (race) | the artifact *differs* from the control, executes, and still passes G4 **and** G5. **Lead with this one.** |
| `m12-missing-pad` | missing zero-pad | `mutants/manifest.yaml` **predicted** `G4 / D-MISMATCH` would catch it. On silicon it was admitted. The prediction was wrong, in the gate stack's favour. |

### `m06` — a race that differential testing cannot see at any tolerance

This is the single best argument for G2 `V-RACE` in the project, and it needs stating precisely,
because the obvious weaker version of the claim is false.

The mutation drops the store's `wait` on `C.full` (`{group}.pkir.yaml/body/3/copy/wait`). G2 rejects
it with `V-RACE` — "store from 'C' must wait for 'C.full'". Under `tests-only`, G2 is disabled, the
mutant lowers to source that **differs** from the control (`lowered_vs_control: differs`, so it is
not the `m04` situation), the kernel compiles, runs, and is **admitted at G5 with exit 0**.

The reason this is not a tolerance problem is that **a race is not an error term.** Loosening or
tightening `ATOL`/`RTOL` cannot help: on this hardware, on these inputs, in these runs, the racing
store happened to land in an order that produced numerically correct output. A differential test
samples one interleaving per execution and reports what that interleaving computed. There is no
threshold at which "the answer was right this time" becomes "the synchronisation is wrong", so no
amount of difftest tuning converts this into a catch — which is exactly why it takes a *static*
concurrency argument, i.e. a gate, rather than a bigger test suite.

And the companion observation keeps the claim honest: **`m05-dropped-barrier` is also a race, and
difftest does catch it** — `worst |err| inf`, and **384,362 of 393,216** elements in the currently
curated session (`044007`). The count moves every time it is run, as a racing kernel's output should:
378,838, 384,143 and 384,362 across three different sessions. That instability is itself the point —
it is what a race looks like through a differential test, and it is why the *number* is never quoted
without the session. So "difftest cannot see races" is false as a blanket statement. The defensible claim is narrower and stronger: *some* races
are execution-visible and some are not, difftest cannot tell you which kind you have, and the only
thing that decides `m06` is G2. One of two races slipping through is a 50% miss rate on the defect
class the proposal cares most about.

### The witness-generator fix is the same shape of claim, on the static side

Worth recording next to `m06` because it is the same argument pointed at our own verifier rather than
at difftest. The `Gs.free` deadlock was being used by another track as a test fixture and changed
underneath them mid-run: **clean** at `assume: K == 1024` before the witness-generator fix, and
afterwards reported at every pin — *"the 1 initial credit of `Gs` covers only 1 of 32
acquisitions"*.

That is a **soundness** improvement, not a coverage one. The gate was not missing a case it had never
been pointed at; it was looking straight at a real deadlock and returning clean, because with `K`
pinned it could not construct a witness and `src/nomad/verifier/__init__.py:461` takes the silent
branch — the comment there says it outright: *"we cannot show the loops outrun the credits, so we say
nothing"*. An `assume` that narrows the state space was therefore converting "unprovable" into
"fine".

The connection to `m06` is the thing to keep: **a check that reports clean because it could not run
is worse than one that admits it covers nothing**, because the first is indistinguishable from a pass
and the second is not. `m06` is that failure on the dynamic side — G4 returns "admitted" for a kernel
whose synchronisation is wrong, because one interleaving happened to be correct. This was the same
failure on the static side. The difference is that this one was fixable, and was fixed.

Verified here only to the extent that it can be: the diagnostic string and the silent branch are in
the committed source at the lines above, and the arithmetic is consistent (`K == 1024` over
`tile.k == 32` is 32 trips against a single un-staged credit). The mid-run observation itself is the
other track's, not re-measured here.

### `m13` — an argument about shape witnesses, not about tolerances

`m13-missing-mask` drops the output mask and *is* caught at G4 under `tests-only` — but only at the
`1000x1000x3000` binding — **6,437 of 3,000,000** elements differ, worst `|err|` **123.5** in the
currently curated session (`044007`); 5,117 / 135.2 and 4,949 / 123.5 in earlier ones, so the count
tracks the random input draw here too. At `128x1024x3072` it passes. One `D-MISMATCH` code against
three bound shapes, and it names the `1000x1000x3000` case, in every session.

So whether execution catches this defect is a property of **which shapes the task happened to bind**,
not of the defect and not of the tolerance. The mask only matters where the tile does not divide the
extent, so a shape set that happens to tile evenly is blind to it. **A tests-only loop with a single
shape witness admits `m13`** — and a single shape is what a KernelBench-style loop typically carries.
That is a claim about the adequacy of the witness set, and it is one the gate stack sidesteps
entirely: G2 rejects `m13` with `V-OOB` by reasoning about the extents symbolically, at every shape,
without needing a witness that exposes it.

`m12` is worth stating plainly for the same reason it is uncomfortable: it is a prediction we got
wrong and did not edit. `expected_first_gate` still reads `G4` and `agreement` reads
`MISS: admitted`.

## 3. Experiment 1's baselines are real; its NOMAD column is still empty

`experiments/latency/on-gpu/block_latency.csv` and `baselines.csv` replace 31 `unavailable` rows
with measured eager / SDPA / `torch.compile` medians over 6 shapes. Geomean vs eager in the curated
session: **SDPA 1.73x, `torch.compile` 1.74x** (the session's own `baselines.md`); `torch.compile`
is fastest at 4 of 6 shapes, SDPA at 2. These are *baselines*, not NOMAD results.

The NOMAD column is empty at every shape, and the reason is **not** the GPU-less one — this is the
case `experiments/README.md` §5.1 rule 3 exists for. The GPU session's own string reads:

```text
no --run-dir given: there is no admitted attention_block workspace to time. PKIR v0.1 lowers only
single linear regions (norm/split/attn/merge are S-UNSUPPORTED), so the NOMAD column has no
implementation yet.
```

**The second sentence of that string was wrong, and we wrote it, not the GPU box.** It is emitted by
`experiments/latency/block_latency.py:nomad_candidate`, and it stopped being true when the PKIR v0.2
constructs landed: the block is not rejected at G1 with `S-UNSUPPORTED`, it is **admitted through
G2** and rejected at G3 with four `L-TEMPLATE`. The GPU box measured exactly that
(`attention_block SUMMARY admitted G2` in the last two sessions) and filed it. Corrected in the
source and in `experiments/latency/block_latency.csv`; the `on-gpu/` copy keeps the old wording until
the box next runs the stage, because a curated table carries what its session wrote. So the two
copies of this string currently differ **by date, not by host**.

Either way the empty column is blocked on us, not on hardware — `gpu/TASKS.md` T5.

### How far the block gets, measured after each template lands

The GPU box's `gates.csv` is the artifact of record for this, but its sessions lag `main`, so this
track re-measures on a clean `attention_block` workspace here whenever a template commits. G0–G3 are
host-independent, so these numbers transfer; they are *this* host's, and the box confirms them.

| state | `--upto G2` | `--upto G3` | uncovered groups |
|---|---|---|---|
| before PKIR v0.2 | rejected at G1, 4x `S-UNSUPPORTED` | — | all 4, and the IR could not express them |
| v0.2 constructs | **admitted** | exit 2, 4x `L-TEMPLATE` | `attn`, `merge`, `norm`, `split` |
| `b537da9` (`sdpa.py`) | admitted | exit 2, **3x** `L-TEMPLATE` | `merge`, `norm`, `split` |
| `9c939c0` (`layout` + `L-UNSUPPORTED` arm), `8e9d683` (`rmsnorm`) | admitted | exit 2, **1x** `L-TEMPLATE` | `norm` only — and not for want of a template |
| `V-EQUIV` (G2 symbolic equivalence) | **rejected at G2** | — | scaffold's deepest admitted gate is now **G1** |
| the above **plus the agent's one-document pin** | admitted | **admitted, exit 0** | none — all six regions emit `.cu` |

`b537da9` was the first CUDA template for a non-linear region in this project; `9c939c0` and
`8e9d683` finished the set at five, with a real `L-UNSUPPORTED` fall-through so the dispatcher stops
answering for regions it does not cover.

**The last two rows are the interesting ones, and they say opposite-looking things.** The scaffolded
block went *backwards* (G2 → G1) while the pinned block went *forwards* (G3 admitted, all six
regions). Both are the same fact: the unpinned RMSNorm divisor is now caught at G2 by symbolic
equivalence instead of at G3 by a template's body check. Same defect, one gate earlier, with the
repair named in the message (*"its argument is 64x the reference's: divide the reduced sum by D,
declaring `assume: ["D == <length>"]`"*). A gate row moving backwards is not always a regression —
here it is the stack getting stricter, and the pinned document proves the lowering never broke.

**Standing caution, earned three times over.** The gate that reports this one divisor has moved
`G1 S-UNSUPPORTED` → `G3 L-TEMPLATE` → `G2 V-EQUIV`, and the defect has never moved. This track has
now had to correct the same sentence in `experiments/latency/block_latency.py` three times. **Cite
the divisor, not the gate, unless the gate has just been measured.**

**A trap worth recording, because this track fell into it once.** `src/nomad/lowering/cuda/split_merge.py`
is **committed and exports the same `match` / `lower` pair as the other templates — and changes
nothing yet**, because `template_for` has no arm that reaches it and `TEMPLATES` does not list it.
`split` and `merge` still fall through to `tiled_gemm` and still reject. Measured, not assumed: the
`L-TEMPLATE` count is still 3 at HEAD.

So **"the module is committed" is not the flip condition; "the dispatcher routes to it" is.** For
`sdpa.py` the two coincided and this track briefly treated file presence as the signal. It does not
generalise, and the honest check is the one above: build a workspace and count the groups.

*(Since resolved: `split_merge.py` **is** wired now — `TEMPLATES` lists it as `layout` and
`template_for` has a positive arm that reaches it, landed at `9c939c0`. The trap above is kept
because the lesson outlived the instance, and because the same mistake recurred twice more in
different costumes: see §9b, where a verified G3 admission was treated as a prediction that G4 would
run, and the gate-vs-divisor caution above. The pattern is always the same — a fact measured at one
layer, reported as a fact about the next.)*

### The as-scaffolded block's deepest admitted gate went G0 -> G2 -> G1, and the drop is a gate getting stronger

From the `gates` stage of all 28 sessions carrying one, `attention_block` as scaffolded:

```text
023650 - 025134   deepest_admitted = G0    3 sessions
030008 - 041005   deepest_admitted = G2    6 sessions
043008 - 075008   deepest_admitted = G1   19 sessions, every one since
```

**The G2 -> G1 step reads as a capability loss and is the opposite.** It lands at `043008`, which is
exactly where the mutation study's `m09` and `m11` both moved from `G3 L-TEMPLATE` / `G4 D-MISMATCH`
to **`G2 V-EQUIV`** (see §3's gate-attribution table). Same session boundary, same cause: `V-EQUIV`
landed and now **rejects the as-scaffolded block at G2**, so the deepest *admitted* gate necessarily
drops to G1. A stronger G2 lowers this number by construction.

**Two reasons to keep this.** First, it is an independent corroboration: the `gates` stage and the
`mutants` stage are different code paths over different workspaces, and they date the same gate
change to the same session. Nothing was arranged for that to happen. Second, it is a metric whose
*direction is inverted* relative to the obvious reading — `deepest_admitted` falling is good here —
and a reader scanning the summary lines for progress would score it backwards. The project's own
status line in `gpu/TASKS.md` carried the stale G2 for nineteen sessions without anyone noticing,
precisely because a number going *down* is not what a stale-figure check looks for.

This is also why "rejected at G2 by `V-EQUIV`" and "`deepest_admitted = G1`" are the same statement
rather than a contradiction, which is worth saying because they appear in different artifacts and
look like a disagreement.

## 4. Experiment 3 reproduces across hosts

`experiments/portability/on-gpu/retarget_summary.csv` runs the `portable` arm on the GPU box and
reports **`files_changed = 1` (`devicespec.yaml`), `pkir_edits = 0`, admitted to G3** — identical to
`experiments/portability/retarget_summary.csv` produced here. Expected, since G0–G3 are
host-independent, but it is a free cross-host reproduction of the paper's E3 headline and worth
having on the record.

## 5. Predictions this track made from stale sessions, and how they came out

The first three sessions pre-dated several fixes. Two claims were predicted here from a local re-run
and then **confirmed on silicon** by sessions `20261215-030008` / `-031003`. Recording both halves,
because a prediction that turned out right is still not the same kind of claim as a measurement.

| | predicted here, from a local re-run at `main` | measured on `sm_86` |
|---|---|---|
| `m09-no-transpose` under `full` | `caught` at `G3 / L-TEMPLATE`, so `full` should read 13/13 — fix in `e040930`, not claimed until the box printed it | `full 13/13 caught, 0 error, 100.0%`, both sessions |
| `attention_block` deepest admitted gate | G2, not G0 — G1 and G2 now admit it and G3 rejects with 4x `L-TEMPLATE` | `attention_block SUMMARY admitted G2`, exit 2, 4x `L-TEMPLATE`, both sessions |

This is why `experiments/*/on-gpu/` deliberately excludes `gates.csv` (`experiments/README.md` §5.2):
its `attention_block` rows describe the gate stack as of that session's commit, and the three early
sessions would have put `deepest_admitted = G0` into a committed table. Only `qkv_proj`'s G4/G5
numbers are lifted out of it, because no later commit can have changed them.

One stale row was ours, not theirs — **now fixed**:

- **`m07-stages-mismatch` / `m08-bad-stride` moved from G3 to G1.** Every GPU session,
  `results/bug_injection/gate_delta.csv`, and a fresh run on `main` agreed on `G1 / S-CAPABILITY`
  while the committed GPU-less `gate_delta.csv` still said `G3 / L-TEMPLATE` and
  `report/check_numbers.py` pinned the paper to the stale value. Routed rather than half-fixed here:
  refreshing the table alone would have left the paper contradicting its own artifact, which is the
  one thing `check_numbers.py` exists to prevent. **Both halves landed together in `4af1896`**;
  verified afterwards — the committed table now reads `G1 / S-CAPABILITY / caught / gates catch it
  earlier` for both, and `check_numbers.py` reports no E1/E2/E3 drift.

## 6. Open gaps the GPU box reported without filing

Read the session `summary.csv` and `REPORT.md`, not only `REQUESTS.md`.

### The gap that is ours, not theirs: `run_gpu.sh` has no block stage, and T5 cannot be picked up

**This is the reason the whole-block G4 run keeps not happening, and it is not a dispatch problem.**
`ALL_STAGES` is `env tests gates qkvcompile latency mutants portability cost sanitizer` — nine
stages, none of which runs the block to G4. The only `block` reference in the script is
`block_latency.py` inside `latency`, which is the GPU-less *reason* harness and emits no verdict.

The evidence is now six consecutive sessions. Every one requested exactly the nine default stages
(`bash gpu/run_gpu.sh` with no `--only`), and every one produced no `blk*` directory:

| session | stages requested | `blk*` |
|---|---|---|
| `050004`, `051005`, `052008`, `053008`, `055008` | the nine defaults | none |
| `050410` | *not via the runner* — hand-assembled | `blk1024`, `blk256` |

The one session that produced a block result is the one that bypassed the runner, and it has no
`summary.csv` or `env.json` *because* it bypassed it. So the box can do the run and has done it
once; what it cannot do is reach it through the workflow it actually uses.

**No amount of rewriting T5 fixes this.** The task text has been clarified four times — the commit
named, the discriminator stated numerically, the expected refusals pre-framed, the whole thing
reduced to two copy-paste commands. None of that matters if the runner cannot be asked for it. A
task that is only reachable by hand will be run by hand occasionally and skipped the rest of the
time, which is exactly the observed pattern.

The fix is about fifteen lines in a file this track does not own, in the house pattern, after the
`latency` block:

```sh
if wants blk; then
  if [ "$HAS_CUDA" = "yes" ]; then
    for D in 1024 256; do
      run_py -m nomad.harness.cli init attention_block "$OUT/blk$D" --device sm86
      stage "blk$D" "blk$D.json" run_py experiments/latency/block_g4.py \
        --run-dir "$OUT/blk$D" --d "$D" --upto G4 --out "$OUT/blk$D.json"
    done
  else
    skip blk "needs a GPU: the whole-block G4 verdict is the point"
  fi
fi
```

plus `blk` in `ALL_STAGES`. `block_g4.py` already does the per-binding document regeneration, so the
stage body is one command per binding and no YAML is hand-edited. **Recorded here rather than only in
a message because it was routed once verbally and did not stick, and a blocker that lives only in a
conversation is a blocker nobody owns.**

**RESOLVED, same day, at `18e6bd7`.** `ALL_STAGES` is now
`env tests gates qkvcompile latency blk mutants portability cost sanitizer`, with a `blk` stage that
records `blk1024` and `blk256` separately so one binding's refusal cannot hide the other's numbers.
`T5` is now `bash gpu/run_gpu.sh --only blk`, or nothing at all, since the next default sweep picks
it up. Verified at HEAD at both bindings: `init` then `block_g4.py` exits 0, six regions reach G3 and
emit `.cu`.

Worth keeping the sequence, because the lesson is about where the fault was looked for. T5 was
rewritten **four times** — naming the commit, stating the discriminator numerically, pre-framing the
expected refusals, reducing it to two copy-paste commands — on the implicit theory that it was not
being run because it was not clear enough. It was perfectly clear and strictly unrunnable. Nobody
checked the runner's stage list until six sessions of the same null result made the pattern
impossible to read any other way. **When a well-specified task is not getting done, check whether the
executor can reach it before improving the instructions** — and note that the one session that *did*
produce the result was the one that bypassed the intended mechanism entirely, which was the clue
sitting in plain sight the whole time.

Also recorded: ownership was the reason it sat. The box is instructed not to edit project code, this
track owns the task files but not the runner, and so a fifteen-line patch had no owner. A gap between
two clearly-drawn ownership boundaries is still a gap.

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
  exactly these two strings and records `skipped` with the reason rather than a false `FAILED`.

  **Settled by the GPU box, 2026-12-15 (T1), and the answer is: genuinely unavailable.** The binary
  is present and working (NVIDIA Compute Sanitizer 2026.1.1.0, build 38000597, `--version` exits 0),
  but it cannot attach. Corroborating facts they measured, which rule out the alternatives: only
  `/dev/dxg` exists — there is no `/dev/nvidia0` or `/dev/nvidiactl`; driver 610.88; and the Windows
  side has no CUDA toolkit, no `compute-sanitizer.exe` and only a Store-alias `python.exe`, so there
  is no native-Windows fallback without standing up a second toolchain. **This is a host limit, not a
  missing package and not a permission.** Full transcript: `gpu/out/20261215-031003-*/sanitizer-t1.log`.

  **One thing they found that we did not ask for, and it is the most useful part of the answer: the
  attach failure returns exit 0.** A runner that trusted the exit code would have recorded a clean
  memcheck pass over a run that never attached to the device. Their runner skips on the
  `Device not supported` *text* instead, which is why this is a `skipped` with a reason and not a
  fabricated green row. Worth copying wherever else we shell out to a sanitizer-like tool.

  Consequence for us: **`docs/blockers.md` B3 should move from `routed` to `external`** and the
  paper should report the Compute Sanitizer arm as unavailable with this measured reason. Routed; not
  edited here (`docs/blockers.md` is not this track's file).
- **`tests` is now green on hardware, and the whole sweep is.** Session `20261215-033005` is the
  **first fully green session**: every stage `ok`, `tests` included (`341 passed, 2 skipped, 70
  deselected`), with only `sanitizer` skipped for the host reason below and `mutants` carrying its
  deliberate exit 1. Before that, `tests` was `FAILED` on every session since the fused region
  first executed — closed by measurement: The fused `norm_qkv` G4 miss
  (3 of 393,216, `max_abs_err 0.125`) was the box's own finding; the accuracy track answered it with
  a derived `GROUP_ATOL` floor rather than a bigger constant, and the box confirmed it on silicon
  (`gpu/TASKS.md` T4, `gpu/out/20261215-031522-*/fused-difftest-evidence.log`):
  **`341 passed, 2 skipped, 61 deselected`, zero failures.**

  The evidence dict is worth keeping because it shows the bound was not fitted to the failure. The
  kernel's actual error is **0.125 — about 0.36 of its own bound**, i.e. nowhere near the threshold
  that resolves it.

  **An earlier version of this paragraph also offered "0.34662 measured against ≈0.344 predicted
  from a CPU model" as corroboration. Withdrawn: that agreement is inside the sampling noise and is
  not evidence of anything.** The floor is a function of the operand draw (see §11), and twelve
  independent draws at `128x1024x3072` span **0.332743–0.364049**, a 9.4% range with stdev 0.0083.
  The CPU figure and the GPU figure differ by **0.76%** — an eighth of that spread, and better than
  the typical separation between two draws. **Two numbers agreeing to 0.76% when any two draws agree
  to ~9% is luck, not validation**, and it would read to a careful reviewer as a precise
  corroboration that is not one. The CPU model may well be correct; this comparison cannot show it,
  because the two runs did not use the same operands.

  What *does* carry the anti-fitting argument, all of it draw-independent: the measured error is
  **0.36 of the bound** where a tolerance chosen to go green would sit just above 1.0 of it; the
  function's signature is `norm_gemm_atol(x, g, w, *, eps)`, **inputs only**, so it cannot see what
  the kernel produced; and the bound scales *exactly* with `w` and `g` while being *exactly*
  invariant under `x`, which is the behaviour the derivation predicts and almost no wrong formula
  reproduces. Three independent arguments were available and the weakest, noise-limited one was the
  one I reached for first. The 3 elements that missed the old `2e-2` sit at `max |ref|` 0.282
  (tenths) against `rms |ref|` 31.3 and `max |ref|` 154.9: cancelled dot products, where
  `atol + rtol*|ref|` collapses but the operand-proportional term does not. A tolerance chosen to go
  green would have landed just above 0.125; a derived one landed at 2.8x that for a stated reason.

  Also worth noting for the honesty of §1: this changed nothing about `qkv_proj`. The plain `single`
  linear pattern takes no floor, so its G4 rows are byte-identical before and after — `max_abs_err`
  0.0625 / 0.0625 / 0.0, 0 mismatched, in all **96** measured rows (33 when this was written; the
  table was refreshed to 28 sessions and the three values did not move, which is the point).
- **2 tests `skipped` on the GPU box — identified, and benign.** `pytest -q` prints no skip reasons,
  so neither machine knew what they were (T7). With `-rs`:
  `test_fused_difftest.py:429: CUDA is available here, so G4 runs for real` and
  `test_pipeline.py:53: CUDA host runs the real G4`. Both exist to exercise the *degraded* path a
  CPU-only box takes when G4 cannot run, and they skip themselves precisely because CUDA **is**
  present. No capability gap, nothing silently unmeasured.
- **The `mutants` stage records `ok` with `exit 1`.** That is deliberate and documented in
  `gpu/run_gpu.sh`, and the note carries `(study exit 1)`. But the note summarises only the `full`
  row, so **the three `admitted` rows — the single most important thing the session found — appear
  nowhere in `summary.csv` or `REPORT.md`.** Proposed change to `gpu/run_gpu.sh` (not ours to make)
  is in the liaison report.
- **`qkv_baselines.csv` once did not match the `qkvcompile.log` beside it — no longer reproducing.**
  In session `025134` the CSV said eager 0.0512 / compile 0.1126 / geomean 0.54x while the log said
  0.0471 / 0.1096 / 0.61x, so that CSV could not be traced to a logged command. **Checked again in
  `033005`: CSV 0.047104 / 0.10752 / 0.4381 against log 0.0471 / 0.1075 / 0.44x and `summary.csv`
  0.56x — consistent.** So it was a one-off regeneration after the logged invocation, not a
  systematic provenance problem, and the earlier criticism should not be carried forward as an open
  issue. What does survive from it is a free measurement: `M1-K64-N64` eager came out 0.0382 vs
  0.0901 ms across two runs of the same command (2.4x), which is direct evidence of how noisy
  per-call event timing is at tiny shapes on this box — and part of why §1 refuses to quote the
  `1x64x64` speedup.

## 7. Open requests from the GPU box, triaged

`gpu/REQUESTS.md` is their issue queue; this is what triage concluded. Verified independently before
acting on either — a claim this track has not checked is not a fact.

**`attention_block` clears G0–G2 but G3 rejects all four non-linear groups** (filed `1698369`).
*Claim reproduced here exactly*: on `main`, `nomad check <ws> --upto G2` is admitted and `--upto G3`
exits 2 with four `L-TEMPLATE` diagnostics for `attn`, `merge`, `norm`, `split`.

Their diagnosis — that `norm`/`attn` are being matched by the fused template and `split`/`merge` by
the GEMM template — is right, and the mechanism is a three-line dispatcher
(`src/nomad/lowering/cuda/__init__.py:62`):

```text
template_for(doc) = "fused_norm_gemm" if the body declares a `reduce` step else "tiled_gemm"
```

There is no "no template covers this region" arm. `norm` and `attn` reduce, so they land in
`fused_norm_gemm`, which then reports that its own 9-step body pattern was not matched; `split` and
`merge` do not reduce, so they fall through to `tiled_gemm`, which reports a top-level step count.
Both messages come from a template that was never meant to cover the region. Routed to the
orchestrator with the exact change; **not** this track's file.

One caution carried with that routing: the GPU box asked for "a plain rejection (exit 1)". Exit 2 is
correct for a post-G2 lowering refusal and is the precedent the `m09` resolution rests on
(agent-contract §6 — a lowering failure is charged to the compiler, not to the agent). The fix is to
the diagnostic code and message, not to the exit code; changing the exit code would reopen `m09`.

## 7b. One error in many costumes: facts about the wrong layer or the wrong moment

> Retitled 2026-12-15. This was "One error, five costumes" and the table had five rows; it now has
> nine and the count was going stale every couple of hours, which is the same failure the heading is
> about. The number of rows is not the finding.

Every wrong claim this track has made or caught today has the same shape — **a verified fact about
one layer, one moment or one method, restated as a fact about a neighbouring one.** Collecting them
because the individual corrections are scattered across the sections above and the pattern is more
useful than any of them, and because it is the paper's own thesis turned on its authors: a
declaration nobody re-checked at the level it was being used.

| the claim | what was actually true | what it was read as | cost |
|---|---|---|---|
| `split_merge.py` is committed | the module exists | the template is wired | a session |
| "only a CUDA runtime stands between this and G4/G5" | G3 admits | G4 can run | a session |
| `kernel_doc_for_binding` is at HEAD | the function exists | something calls it | caught pre-dispatch |
| `init` emitted ten per-binding kernel files | a mid-landing worktree did, once | the scaffold had changed | caught by re-reading |
| "Measured: 153,543 elements at max\|err\| 3.45" | a CPU model predicted it | silicon measured it | routed, not shipped |
| `cached_prompt_tokens` is 0 on all 96 runs | it was, when first read | it is a constant | a false explanation built on top |
| the rewrite list is `single norm_gemm attention attn_out …` | those are `patterns:` ids | they are `rewrites:` ids | a wrong list in a dispatched file |
| the `blk` stage body works at both bindings | `block_g4.py` does | the stage that calls it does | a seventh failed T5 attempt, plus four lost stages |
| "on trn2 the same deletion changes no instruction at all" | a comment the **sm86** backend generates says so | trn2 had been run | a false claim in a dispatched paragraph; refused by REPORT, then measured |
| "the *ratio* of volatilities is the stable claim" | the absolute spreads had just been falsified | the ratio had been checked | committed to `experiments/README.md`; REPORT tested it and found 5.05x → 2.81x → 2.04x |
| "the checker will fire on three rounded bounds" | **my** strict-bounds script flagged them | their checker had flagged them | nothing — their epsilon absorbed it, and the output disproving me was already on my screen |

The last row is the same error in its most literal form. The stage body was verified by invoking
`block_g4.py` directly at both bindings — correctly, and deliberately not by running the runner, to
avoid leaving a `gpu/out/` directory on this box that looks like a GPU session and is not one. But
that path never executes the `block_binding()` wrapper, and the wrapper held the one defect:
`local d="$1" ws="$OUT/blk$d"`, which fails under `set -u` because bash expands all of `local`'s
arguments before performing any of its assignments. `bash -n` passes, since it is a runtime error.
**Testing the component is not testing the wiring.**

Its second consequence was worse than its first and is worth recording separately: `stage()` runs
bodies as `{ ...; "$@"; }` in the **current shell**, so the `set -u` abort terminated the entire
script. `blk256`, `mutants`, `portability`, `cost` and `sanitizer` never ran, and `blk1024` recorded
no `FAILED` row either — it vanished rather than failing. That contradicts the runner's own stated
guarantee that "one failing stage must not abandon the rest of the session", and it is latent for
**every** stage, not just this one. `( "$@" )` restores the guarantee.

Seven attempts at this single task now, and the mechanism has failed in a different place each time:
a hand-edit that broke the parse, a reference gap, an uncommitted fix, a missing stage, an unwired
function, and now an unbound variable in the stage wrapper. None of them was the same mistake twice,
which is why no single fix ever finished it.

**The general statement, which is worth more than any row above.** Every one of these is evidence
that a *part* works, read as evidence that the *path* works. A module exists / it is wired. A
function is at HEAD / it is called. A stage body runs / its wrapper runs. G3 admits / G4 executes. A
comment describes a backend / that backend was run. The parts were genuinely verified every time —
the error is never sloppiness about the part, it is the unexamined step from the part to the path,
and that step is invisible precisely because the part-level check *passed*. The next instance will
be in a tenth place, so the rule has to be about the step and not the places: **name the path, then
ask what the check you just ran would still have said if the path were broken.** Where that answer is
"the same thing", the check did not test what you think it tested.

**The volatility-ratio row is the one worth singling out, because it is the general error applied to
the act of correcting the general error.** The sequence: a published range was falsified by a new
session; I said so directly, which was right; and then I reached for a quantity that *sounded* more
robust — "the magnitudes move but the comparison holds" — and committed it without running against
the seventeen sessions the check that had just falsified the original. REPORT ran it: **5.05x →
2.81x → 2.04x**, monotonically falling, less stable than the spreads it was meant to replace.

The instinct after a claim dies is to find a more durable-sounding statistic rather than to ask
whether the replacement is also an artifact, and the replacement gets *less* scrutiny than the
original did precisely because it arrives wearing the humility of a correction. **A correction is a
claim. It needs the same evidence the thing it replaces failed to have** — and in this case the
evidence was one script away, since the apparatus that falsified the original was already written
and pointed at the same data.

The rounding-false-positive row is the cheap counterpart: I ran my own strict-bounds script, saw
three boundary values, and reported them as a prediction about REPORT's checker without reading it.
Their checker's output was in front of me and named only the two genuine excursions — the
disconfirming evidence was already on screen and I did not look at the thing I was making a claim
about. That one cost nothing only because it never reached a file.

The last row has a second lesson specific to this track's position. The claim that trn2 emits
clipping unconditionally came from a `PORTABILITY WARNING` block that `lowering/cuda/tiled_gemm.py`
writes into the generated `.cu` — *"the Trainium lowering realizes that overhang by CLIPPING the
slice and never touches the absent lanes"*. That text is in an artifact, in the repo, produced by
the build. It is still not a measurement: it is the sm86 backend's assertion about the trn2 backend,
and nothing re-derives it when either changes. **A generated artifact is evidence about the
generator, not about whatever the generator talks about.** When measured here, the sentence turned
out to be true of trn2's instruction stream and false of its gate outcome — trn2 rejects the mutant
at G2 with a witness byte-identical to sm86's — so quoting it would have shipped one right half and
one wrong half with no way for a reader to tell which was which. See `experiments/README.md`
("Correction 2026-12-15") and `experiments/bug_injection/m12_cross_device.csv`.

### The resolution, recorded because a table of costumes with no ending reads as a list of excuses

**Attempt 8 worked.** Session `20261215-062004` ran `blk1024` and `blk256` through the runner, both
`ok`, in 173 s and 149 s, and produced **12 of 12 own-binding region verdicts passing with zero
mismatched elements** at an unchanged `atol = rtol = 2e-2`, against a real device oracle. `attn` at
D=1024 is `0 / 157,696` with max abs err 4.88e-4 — inside the pre-registered `sdpa` floor of 8.99e-4
and better than the CPU model's ~1e-3 prediction, so the mismatch the previous attempt found was the
only defect and not the first of several. `attn` at D=256 is `0 / 2,048`. Both of the failures that
attempt 7 exposed were closed by real fixes, not by moving a threshold.

**What distinguishes attempt 8 from the seven before it is not that the fix was better.** Each
earlier fix was also correct — the module was committed, the function was at HEAD, the stage was
added, the scale was pinned. The difference is that this time the *mechanism* was checked rather
than the instructions: the task entry had been rewritten four times on the theory that it was
unclear, when the evidence (six sessions requesting the default stage list, and one working session
that had bypassed the runner entirely) showed it was perfectly clear and simply unrunnable. Reading
the instructions again could not have found that; taking an inventory of what the runner could be
asked for did.

**And the cost ratio is the thing to carry forward.** The measurement took five minutes of GPU time.
Everything else — a day — went on the path to it. When a cheap task has been failing repeatedly, the
expected value of auditing the mechanism exceeds the expected value of attempting it again, and that
crossover arrives much earlier than it feels like it does.

The checks that actually caught these were all of one kind too: **ask the neighbouring layer
directly.** Not "is the symbol present" but "who calls it"; not "does G3 admit" but "run G4"; not
"grep the file" but "read the `rewrites:` block"; not "what did the tree say" but "what does it say
now that nothing is writing to it".

Two rules worth keeping past this session:

- **A single filesystem read of a tree several tracks are writing to is not a fact about the tree.**
  This produced one false alarm (the ten-file scaffold) and one true-but-transient one (a `NameError`
  in a file mid-edit) within an hour, and both cost a round trip. Where a reading drives a dispatch,
  take it twice, or take it from `git show HEAD:<path>` — the box pulls commits, not worktrees, so
  HEAD is the tree that matters anyway.
- **Verify from the pushed tree before dispatching anything.** Adopted after the score-scale fix was
  found uncommitted an instant before a "pull to current HEAD" instruction went out, which would have
  spent a third session reproducing a known defect. It has since caught the `kernel_doc_for_binding`
  wiring gap too.

## 8. What this track could not verify

- **Every GPU timing and difftest number is taken on the artifact's word.** There is no NVIDIA GPU
  on this host, so none of §1, §2's G4 rows, or §3 can be independently re-measured here. What *was*
  checked: the six sessions are mutually consistent; every count in each `summary.csv` re-derives
  from its own `mutants.csv` row by row; `env.json` reports a device matching `sm86.yaml`
  (`matches_sm86_devicespec: true`); and the two claims in §5 were predicted from a local re-run
  before the hardware confirmed them, which is weak corroboration that the box is running our code.
- **`qkv_baselines.csv` is uncorroborated** for the reason in §6.
- **The fused `norm_qkv` tolerance derivation is not reviewed here** — it belongs to the accuracy
  track. This track verified only that the code and `docs/tolerances.md` are committed at `6fcffc3`,
  that the comparison is `max(atol, case.atol_floor)` so a floor can only raise a tolerance, and that
  the `gpu`-marked test prints the `evidence` dict the box is being asked to paste back
  (`gpu/TASKS.md` T4). Whether the bound is *correct* is not a judgement made here.
- **No independent check of the Compute Sanitizer conclusion.** §6 rests entirely on the GPU box's
  transcript. It is internally consistent and the `/dev/dxg`-only observation is hard to fake by
  accident, but nothing here can confirm it.

## 9. The baseline T8 is measured against: the agent loop has never seen a mismatch

Before T8 lands there is a number worth pinning down, because T8 is only interesting relative to it.
`report/main.tex:875` states that "G4 and G5 did not execute for any of the 96 runs: 71 reach G4 and
stop at `D-UNAVAILABLE`". That claim is read off `ablation.csv`'s `g4_*` columns, which describe the
*final* probe ladder — the state after the loop finished. It says nothing about what the loop saw
while it was running, and the loop is what the experiment is about.

Checked directly, against every `nomad check` record in all 96 workspaces' `log.jsonl` rather than
against the summary:

| Quantity | Value |
|---|---|
| agent runs | 96 |
| `nomad check` calls across all runs | **536** |
| in-loop checks returning `D-MISMATCH` | **0** |
| in-loop checks returning `D-UNAVAILABLE` | 71 |
| final `g4_codes` = `D-UNAVAILABLE` | 71 |
| final `g4_codes` = `L-TEMPLATE` | 20 |
| final `g4_codes` = `S-CAPABILITY`/`S-CAPACITY` variants | 5 |

The paper's claim **verifies**, and the log-level number is the stronger statement: it is not merely
that the closing G4 probe was skipped, it is that across 536 opportunities **the agent was never once
told that its kernel computed the wrong numbers.** Every rejection it ever learned from was static —
a parse, a contract, a capability or a missing template. The 25 runs that never reached G4 at all
(20 `L-TEMPLATE`, 5 static) could not have received such feedback even in principle.

This is not a defect in the experiment and it is not hidden — §875 says G4 did not run. It does bound
what the agent-loop results can be read to mean. "A tests-only loop admits documents the static gates
reject" (§5.3) is unaffected, because that claim is about static re-gating and needs no GPU. But any
reading along the lines of *the agent could not repair the defect* is unsupported in either
direction: the loop was never given the signal. T8 exists to produce exactly one instance of that
signal and see what the next submission does with it.

Two consequences for reading T8 when it arrives:

- **A single `D-MISMATCH`-then-repair event is a qualitative first, not a statistic.** Against a
  baseline of 0 in 536, one event changes the kind of claim available, and six runs cannot support a
  rate. If T8 yields zero events that is still a result and gets reported as one.
- **The cost ceiling needs the provider column, not the list column.** Across the 96 runs the
  provider/list ratio has median 0.997 but aggregate **1.270**, and one run billed **4.49×** list.
  So list-rate spend can understate the bill materially. Extrapolating from the 24 committed `sm86`
  `kernel` runs ($0.004946/run provider cost), T8's six runs should land near **$0.03**, worst case
  **$0.06** — both far under the $0.25 ceiling. A T8 total near the ceiling would be a 4–8× anomaly
  and should be questioned rather than accepted for being technically under budget.

Verified with `tmp/gpu-liaison/verify_t8.py` (scratch, not committed), which reads `log.jsonl` per
run, keys the event on a `cmd: check` record whose `codes` contain `D-MISMATCH` and reports the next
check for the same run, checks spend against both the ceiling and the expected range, and scans every
artifact for an API-key-shaped string. The key scan over all 96 existing runs is clean.

## 9b. The first whole-block G4, and a claim of mine it demolished

Session `20261215-041509-DESKTOP-B4P9GC3` at `dc333fa`. This entry exists because **this track made a
claim that cost the GPU box a session**, and the correction belongs next to the claim.

I verified that `attention_block` lowers all six regions at G3 after the two edits its own diagnostic
asks for, and then wrote — in `gpu/TASKS.md` and `gpu/REQUESTS.md` — that *"the only thing between
this and the project's first whole-block G4/G5 numbers is a CUDA runtime."* The first half was
measured. **The second half was an inference I never checked**, and it is false. G3 admitting says
nothing about whether G4 has a reference to compare against.

Run on hardware, G4 rejects the block with five diagnostics:

| code | region | detail |
|---|---|---|
| `D-CRASH` | `attn` | `1x8x8x32x1x1`: lowered for `head_dim == 64`, got 32 |
| `D-MISMATCH` | `attn` | `2x16x77x64x2x2`: 153,435 of 157,696 differ, worst `\|err\|` 4.048 |
| `D-CRASH` | `merge` | `layout`: no group reference |
| `D-CRASH` | `norm` | `rmsnorm`: no group reference |
| `D-CRASH` | `split` | `layout`: no group reference |

Three are reference gaps — `GROUP_REFERENCES` has no `rmsnorm` or `layout` entry — which the
CUDA-BLOCK track filed against its own deliverable, independently and at the same time. Two are real:

- **The `attn` kernel is numerically wrong at the `D = 1024` binding.** The obvious explanation is
  ruled out: `8e9d683`, the key-edge `mask` fix, **is an ancestor of `dc333fa`**, so this is not the
  padded-key defect. 153,435 of 157,696 elements at worst `|err|` 4.048 is not a tolerance question
  either. It is unexplained, and it is the first whole-block G4 result the project has ever had.
- **`head_dim == 64` is hardcoded in the sdpa template** — the *same two-binding assumption* that the
  `norm` divisor had, one level deeper. `block_v0` gives `D/H` = 1024/16 = 64 and 256/8 = 32, so
  pinning `D` fixes the divisor and leaves the template specialised to one binding.

**One hypothesis about the `attn` mismatch, raised by CUDA-SDPA and ruled out here — do not re-chase
it.** The idea was reasonable: that run predates the `("layout",)` reference landing, so `split` and
`merge` had no G4 oracle; if `split` fed the comparison, `attn` may have been judged on inputs the
oracle did not assume, which would explain 97.3% wrong alongside a correct mask better than bad
arithmetic would.

It cannot happen, because **G4 cases are built per group and are fully independent — nothing is
chained.** `difftest/groups.py::_inputs` draws every group's inputs from `torch.randn` with a
`torch.Generator` seeded by `seed`, on shapes resolved from `graph.tensors[name].shape` at the
binding. Confirmed against this exact workspace: `attn`'s declared G4 inputs are `('q', 'k', 'v')`,
generated tensors rather than `split`'s output — and `split`'s own inputs are `('qkv',)`, equally
synthetic. That independence is the documented point of per-group references: it is what lets a G4
failure name one group instead of the whole block.

The call path reinforces it. `_run_case` calls `call(*(case.inputs if args is None else args))`, and
the only producer of `args` is `_call_args`, which returns `(*case.inputs, *shape_params)` — the
leading arguments are **`case.inputs` itself**, and anything past the group's arity is an **integer**
shape param resolved from the binding by exact name (the head `split` declares `(qkv, B, H)` because
`[B*S, parts*D]` determines neither). So the extras are never tensors, and `_call_args` refuses
rather than guessing when it cannot build them — *"there is deliberately no fallback to positional
order and no near-matching"*. **The kernel therefore receives the identical tensors the oracle
received, on both paths.**

So an upstream group's missing reference cannot contaminate a downstream group's verdict, and the
97.3% disagreement is inside the attention comparison itself. Still unexplained.

The lesson is the one already recorded in §3 and at `gpu/TASKS.md` T5 about `split_merge.py`, and I
repeated it in a new costume. There it was *a committed module is not a wired one*; here it is **a
gate admitting is not the next gate being runnable**. Both times I treated a verified fact about one
layer as a prediction about the next, and both times the prediction was wrong in the optimistic
direction. What a run shows is bounded by what it ran.

## 9c. The block G4 run, repeated with the references in place: 5 of 6 at D=1024

> **Superseded as a current result, kept as a record — read this first if you arrived at the
> heading.** The block now passes **12 of 12** at `atol = rtol = 2e-2` unchanged, in four consecutive
> sessions (`072005`, `073006`, `074007`, `075008`), each `verdict: admitted`, `gate: timing`, 0
> mismatched anywhere, with an identical `max_abs_err` per shape in all four. Both failures below are
> fixed and both by one change: the emitted `attn` document now declares its score scale
> (`op: scale, operand: 0.125` at `head_dim == 64`, `0.1767766952966369` at 32 — exactly
> `1/sqrt(head_dim)`), which `lowering/cuda/sdpa.py:55` states is a *document* fact rather than a
> template default, and `--all-bindings` is what lets one workspace carry both values. A missing
> `1/sqrt(head_dim)` on every score is what 97.3% of elements wrong at worst `|err|` 4.048 looks
> like; the mask was never the problem, which this section was already right to suspect. The
> `head_dim == 32` crash is gone for the same structural reason — per-binding documents, per-binding
> artifacts. **Everything below is accurate about the run it names and is not accurate about the
> block today.**

Session `20261215-050410-DESKTOP-B4P9GC3` at head `1fa3a29`, two workspaces (`blk1024`, `blk256`),
reported by the box in commit `313b5e8`. I re-read both `diagnostics/latest.json` rather than trust
the commit message; **their summary is exactly right.** The oracle records
`{"backend": "cuda", "runner": "lowered CUDA extension", "execution": "device", "simulated": false}`,
so these are device measurements, not simulator output.

Each workspace pins one `D`, so each region's verdict is only meaningful at its own binding; the
off-binding `norm` row is `assume violated` **by construction**, not a defect.

| region | D=1024 (B2 S77 H16) | D=256 (B1 S8 H8) |
|---|---|---|
| `norm` | ok, 0/157,696, max `\|err\|` 0.0039 | ok, 0/2,048, max `\|err\|` 0.0 |
| `split` | ok, 0/473,088, max `\|err\|` 0.0 | **crash**, `head_dim == 32` |
| `merge` | ok, 0/157,696, max `\|err\|` 0.0 | **crash**, `head_dim == 32` |
| `qkv` | ok, 0/473,088, max `\|err\|` 0.0625 | ok, 0/6,144, max `\|err\|` 0.0078 |
| `out` | ok, 0/157,696, max `\|err\|` 0.0625 | ok, 0/2,048, max `\|err\|` 0.00024 |
| `attn` | **FAIL**, 153,435/157,696, max `\|err\|` 4.048 | **crash**, `head_dim == 32` |

**5 of 6 regions pass at D=1024; 3 of 6 at D=256.** All at `atol = rtol = 2e-2`.

Three things this settles, and one it does not:

- **The three reference gaps are closed.** `merge`, `norm` and `split` went from `D-CRASH: no group
  reference` to clean passes once `GROUP_REFERENCES` gained `("layout",)` and `("rmsnorm",)`. The
  §9b diagnosis was right and the fix worked.
- **The `attn` mismatch is reproducible and unchanged.** 153,435/157,696 at worst `|err|` 4.048 at
  `(0, 15, 46, 15)` — **byte-identical** to the `041509` run at `dc333fa`. Two sessions, two commits,
  the same numbers. It is a stable defect, not flake, and it is still unexplained.
- **The `head_dim == 32` gap is wider than one kernel.** `attn`, `split` *and* `merge` all crash on
  it, with `split`/`merge` reporting that the region "declares the head dimension as one unlooped tile
  of `tile.k` and steps whole heads by `tile.k`". Those three crash **identically in both
  workspaces**, which is the useful control: the failure does not depend on which `D` was pinned, so
  it is a genuine parameterisation gap rather than an artifact of pinning.
- **It does not fill experiment 1's NOMAD column.** `metrics.timing` is `None` and the gate stops at
  `difftest` in both runs. No admitted workspace, no G5, no latency row.

### The claim this cost me, stated plainly

`experiments/latency/block_latency.py` had been carrying, for three revisions, the sentence *"so this
column is fillable on a GPU host today"*, together with a standing caution to **"cite the divisor, not
the gate"** because the gate kept moving while the defect stood still. The divisor was real and
pinning it was necessary. But the caution quietly encoded an assumption — that the divisor was the
*only* thing — and that assumption was never measured, because measuring it required a GPU running G4.
It has now been measured and it was wrong: behind the divisor sat a numerically broken `attn` and a
three-region `head_dim` gap, either of which alone keeps the column empty.

Corrected as correction 4 in that docstring and in the reason string every curated CSV carries. The
pattern is the same one §9b names, one layer further out: **a blocker you have only ever reasoned
about is a hypothesis.** I had demoted the gate to "not the real issue" and promoted the divisor to
"the real issue", when the honest position was that only G4 could rank them.

### Why the re-run was not dispatched the moment the fix was diagnosed

The `attn` defect turned out to be a missing score scale: the region scored `Q·Kᵀ` raw where the
`sdpa` reference applies `1/sqrt(Dh)`. The diagnosis is convincing on its own terms — modelling the
document as written predicts **153,543** mismatches against the measured **153,435**, 0.07% apart,
which no addressing bug reproduces to four significant figures.

I was asked to dispatch the re-run with "pull to current HEAD first". I checked the tree before
writing that instruction, and **HEAD contains zero occurrences of the scale step while our working
tree contains one.** Had the dispatch gone out as written, the box would have pulled a tree without
the fix and reproduced the identical mismatch for a third time — the third session spent on this one
region. Verified in the working tree instead, where the fix is real and complete for the block path:

| layer | check |
|---|---|
| document | `op: scale, operand: 0.125` on `Sc` (= `64 ** -0.5`), before the mask and the row max |
| emitted CUDA | `constexpr float SCORE_SCALE = 0.125f`, applied `s_ = s_ * SCORE_SCALE` in fp32 |
| G3 | block still **admitted**, all six regions emit |

Two tests fail at the same time, and both are the fix being half-landed rather than wrong:
`test_the_sdpa_scaffold_is_the_normative_region` compares the scaffold to
`examples/sdpa.pkir.yaml`, which has not gained the step; and
`test_the_attention_region_compiles_for_sm86` fails `L-TEMPLATE` because the CUDA matcher allows
"an optional `elementwise` score scale" up to 21 steps and that fixture's loop body now has **22**.
So CI is red, which means the fix cannot be pushed as-is, which means the box cannot pull it. That
is the actual blocker to the re-run, and it is ours.

**This is the same error as §9b and correction 4, caught one step earlier for once.** "The fix has
landed" is a claim about a tree, and which tree matters: our working tree and the box's `git pull`
are different trees, and only one of them is what the box runs.

## 10. T8: the loop finally saw a mismatch. It did not repair one.

Session `20261215-034029-DESKTOP-B4P9GC3` at `e636438`, 6 runs, `qkv_proj` on `sm86`,
`graph/full` and `graph/tests-only` × 3 seeds. **The baseline in §9 is broken: 5 real `D-MISMATCH`
rejections reached the agent, against 0 in the previous 536 checks.** For the first time the loop was
told that its kernel compiled, ran, and computed the wrong numbers.

Count carefully, because it is easy to inflate: there are **8** `D-MISMATCH` checks in the logs, but
**3 of them are the harness's own post-run ladder probe**, fired after the loop had already ended, and
the agent never saw those. Per run, keyed on `submissions_used`: s1 1 visible + 1 probe, s2 3 + 1,
s3 1 + 1. **Agent-visible: 5.** The GPU box's own write-up in `gpu/TASKS.md` made this distinction
before this track did, and was right to.

The headline split is real and is the result the project wanted:

| arm | admitted | deepest | G4 |
|---|---|---|---|
| `graph/full` | **3 of 3** | G4, then `final_gate=timing` | passed, `mismatched: 0` at all three bindings |
| `graph/tests-only` | **0 of 3** | G3 | rejected, `D-MISMATCH` in all three runs |

Arm comparability checked and **clean**: all six runs carry `target_gate=G5`,
`driver_sha256=a913070cbb60e2fa` (the same value this track recorded in the pre-flight),
`model=deepseek/deepseek-v4.1-flash-1214`, `prompt_arm=v2-measured`, `max_steps=6`,
`max_tokens=32768`. The arms differ only in the gate set. Spend `cost_usd` 0.051558 /
`provider_cost_usd` 0.078337 against a $0.25 ceiling, and no API-key-shaped string in any artifact.

### Three corrections to how this result was first read

**1. The agent never repaired a mismatch. Not once.** This is the one that matters, and the summary
columns cannot show it. Reading `D-MISMATCH` code *counts* across submissions suggests `tests-only`
s1 went "three failing bindings to two" and therefore fixed one. Per-binding, from `log.jsonl`:

| run | sub | `128x1024x3072` | `1000x1000x3000` | `1x64x64` |
|---|---|---|---|---|
| s1 | 2 | 326,104 / 393,216 | 2,467,931 / 3,000,000 | 28 / 64 |
| s1 | 5 | 302,506 | **2,514,776 (worse)** | **OK** |
| s2 | 2 | 305,838 | 2,830,852 | OK |
| s2 | 4 | 391,625 | 2,935,916 | 4 / 64 |
| s2 | 5 | **393,017 (worst)** | **2,941,103 (worst)** | **64 / 64 (all wrong)** |
| s2 | 8 | 311,791 | 2,847,277 | OK |
| s3 | 1 | 300,514 | 2,838,371 | OK |
| s3 | 4 | **300,936 (worse)** | **2,839,660 (worse)** | OK |

The only binding ever repaired is **`1x64x64`** — the 64-element toy this very document already says
is "recorded, never quoted".

**Corrected 2026-12-15, by the REPORT track, against this section's own table.** I first wrote that
both real bindings "ended worse than they started in all three runs". That is not what the table
above shows and it would not have survived a reviewer reading the two together. Of the **6**
real-binding trajectories with at least two difftest observations, **5 end worse and 1 improves** —
s1 at `128x1024x3072` goes 326,104 → 302,506. Re-derived from the logs to be sure:

| run | binding | first → last | |
|---|---|---|---|
| s1 | `128x1024x3072` | 326,104 → 302,506 | **better** |
| s1 | `1000x1000x3000` | 2,467,931 → 2,514,776 | worse |
| s2 | `128x1024x3072` | 305,838 → 311,791 | worse |
| s2 | `1000x1000x3000` | 2,830,852 → 2,847,277 | worse |
| s3 | `128x1024x3072` | 300,514 → 300,936 | worse |
| s3 | `1000x1000x3000` | 2,838,371 → 2,839,660 | worse |

The conclusion is untouched: **302,506 of 393,216 is not a repair**, so 0 of 5 still holds. But
"5 of 6, and the one that improved is still 77% of elements wrong" is the claim the artifact
supports, and overstating it was exactly the kind of error this track exists to catch in others.

s2 remains the clearest trajectory: it degraded for three consecutive submissions, reaching 393,017
of 393,216 elements wrong, then returned to roughly its opening state. `max_abs_err` is `inf` or
`3.4028234663852886e+38` (exactly `FLT_MAX`) throughout — these kernels emit overflow garbage, not
a near-miss being refined. So "the agent iterated on real numeric feedback and corrected it" is not
supported. What is supported: **the agent received the feedback and failed to act on it usefully.**

A note on method, because this track got it wrong first: my own verifier initially scored 4 of 8
events as "repaired" because it compared each mismatch to the *next check*, and the next check is
usually at an earlier gate (`parse`, `lower`) after a resubmission. A clean `parse` says nothing
about the numbers. Scoring a repair requires following to the next check that actually **reached
difftest**. Corrected, the count is **0 of 5**.

**2. The `agent-error` is the reasoning-only abort, and it fired in 3 of 3 `tests-only` runs.** Not
a loop ending on a mismatch it could not repair — all three ended on
`model returned no content (a reasoning-only response); raise max_tokens or use a content-first
model`. These are very different claims and the distinction is the difference between "the agent
tried and failed" and "the loop died".

**3. The G4 pass in the `full` arm is real, but the tolerance is not in the artifact.** The three
`full` runs genuinely reached and passed difftest with non-null counts — `mismatched: 0` at
393,216 / 3,000,000 / 64 elements, `max_abs_err` 0.0625 / 0.0625 / 0.0, matching every other session's
`qkv_proj` G4 numbers exactly. But in this session the difftest rows carry **no `atol`/`rtol` keys at
all**. The pass is corroborated by the error magnitudes being the familiar fp16 ulp, not by the
artifact stating what it compared at.

**Chased down, and the tolerance recording is NOT broken.** `ShapeResult` is a plain
`@dataclass(frozen=True)` with `atol`/`rtol` fields, `compare()` populates them, and
`harness/check.py:600` serialises with `result.__dict__`, which includes every field — so there is no
drop in the code path. The later block session at `dc333fa` proves it end to end:

```text
attn  2x16x77x64x2x2   atol=0.02  rtol=0.02
attn  1x8x8x32x1x1     atol=None  rtol=None     <- the run that crashed: nothing was compared
qkv   154x1024x3072    atol=0.02  rtol=0.02
```

That is exactly the designed behaviour, including the `None` on the crashed shape, per the field's own
docstring: *"`None` when nothing was compared, so a missing threshold can never be read as the
`ATOL`/`RTOL` default."* It also independently confirms the `attn` mismatch above was judged at the
global `ATOL` 2e-2 rather than at its derived floor.

### A G4 *rejection* records no oracle at all — found by REPORT, mechanism traced here

REPORT noticed that the whole-block G4 record carries `oracle: null` while the T8 agent records carry
the full `{runner, execution: device, simulated: false}` dict, and asked whether it shared a path with
the tolerance question. It does not — that one was a non-bug; **this one is real**, and it is worse
than it looks.

`src/nomad/harness/check.py` builds G4's metrics twice. The admit path (line ~660) assembles
`g4_metrics = {**lower_metrics, "difftest": …, "oracle": oracle_meta}`. The reject path (line ~636)
assembles `metrics={**lower_metrics, "difftest": difftest_metrics}` — **no `oracle` key.**

Tested against every G4 record in the T8 session, and the correlation is exact at **14 of 14**:

| record | oracle |
|---|---|
| all 6 `exit=0` (admitted, `difftest` and `timing`) | **present** |
| all 8 `exit=1` (rejected, `D-MISMATCH`) | **absent** |

**So a G4 rejection cannot be attributed to a device from its own artifact**, which is exactly
backwards: a rejection is when you most need to know whether the verdict came from a real GPU, the
NKI CPU simulator, or a stand-in. This bears directly on this track's standing rule that a GPU row and
a GPU-less row must never be indistinguishable — and **every `D-MISMATCH` in the project, including
all 7 agent-visible ones behind the T8/T9 headline, is such a row.** The hardware claim currently
rests on the *admitted* records' oracle dict and the session's `env.json`, not on the rejecting
records themselves. Nothing here is wrong, but it is corroborated one step further away than it should
be. Routed: `src/nomad/harness/check.py` is not this track's file; the fix is to pass `oracle_meta`
in the reject path too.

### The tolerance gap is provenance, not tolerance

The field landed in `0799d64`, which *is* an ancestor
of `e636438`, the commit the T8 artifacts were pushed under — so reading the commit suggests the
field should have been recorded, and it was not. The resolution is that `e636438` is the commit that
*contains* the artifacts, created after the run; the code that actually executed predates the pull.
**Nothing in the session records which commit ran**: unlike the `gates`/`latency` stages, the agent
runner writes **no `env.json`** (the T8 session directory holds only `agent/` and `agentws/`). So an
agent session's code state is unrecoverable from its own artifacts, and a missing field cannot be told
apart from a broken one without going to git. That is worth fixing, and it is the only actual defect
this chase found.

### The confound, stated plainly because it weakens the causal claim

The abort is **not independent of the arm**. Reasoning tokens per API call: `full` **6,264**,
`tests-only` **15,457** — 2.5×, against a 32,768 cap. The plausible mechanism is that the difftest
rejection payload (300k+ mismatch counts across three bindings, `inf` errors) induces far more
reasoning than a static diagnostic does, and the model then spends its whole budget reasoning and
returns no content.

If that is right, the `tests-only` 0 of 3 is **jointly** caused by the absent static gates *and* by
the loop dying on a budget limit that the difftest feedback itself provokes. At n=3 these cannot be
separated, and the obvious fix — raising `max_tokens` — changes a knob and so stops the new seeds
pooling with these. That tension is real and is not resolved here.

### What can honestly be claimed

Defensible: *with the full gate stack the agent produced numerically correct kernels on real
hardware in 3 of 3 runs; under a tests-only loop, 0 of 3 — all three reached execution and were
numerically wrong.* Fisher exact two-tailed **p = 0.10 at n = 6**: directionally exactly as the
thesis predicts, **not significant at 0.05**.

**Updated by T9 (session `20261215-041620-DESKTOP-B4P9GC3`): it is now significant.** The box
extended to 6 seeds per arm at byte-identical knobs — `target_gate=G5`,
`driver_sha256=a913070cbb60e2fa`, `max_steps=6`, `max_tokens=32768` across all 12 runs — reusing
seeds 1–3 rather than re-spending them.

| arm | admitted | produced no document |
|---|---|---|
| `graph/full` | 5 of 6 | s4 (`submissions_used=0`) |
| `graph/tests-only` | 0 of 6 | s6 (`submissions_used=0`) |

Two runs never produced a document at all, so what was rejected in those is the scaffold rather than
agent output — the same separation `main.tex` already makes for E3's two `unfused` runs. Both figures:
**excluding them, 5/5 vs 0/5, p = 0.00794; including everything, 5/6 vs 0/6, p = 0.01515.** Both clear
0.05, so the significance caveat is retired. `tests-only` s6 is specifically a model-response parse
failure, not a difftest result: `L-UNSUPPORTED` with reason *"no CUDA template covers a region whose
body declares no steps"* — an empty body. The GPU box caught and flagged that itself (`6fc8f0f`)
rather than letting it count as a tests-only failure, which would have inflated our own case.

**Every part of the negative held at the new seeds.** Agent-visible `D-MISMATCH` rose 5 → **7**, post-
run probes 3 → 5, and **repaired stayed at 0**. All five `tests-only` runs that produced a document
died on the reasoning-only abort — 5 of 5, matching the earlier 3 of 3, so the confound reproduces at
every seed rather than looking like noise.

Cumulative spend across T8 + T9 is **$0.231805 of the $0.25 ceiling (93%)** on account-delta figures,
which is why the sample stops here rather than at n = 8.

Not defensible without the caveats above: that the agent *corrected* anything on difftest feedback,
or that the gate set alone explains the split.

The genuinely new fact, and it needs no statistics: **a difftest rejection from real hardware reached
an agent loop for the first time in this project, and the loop's response to it was to get worse.**
That is an argument for gates that catch defects *before* execution, which is the proposal's claim —
but it is an argument about what execution feedback fails to do, not about what it provides.

### The best result in the session is one nobody asked for: G4 admits a kernel G5 shows is slow

The `full` arm reached G5 and was *timed on hardware*, and the three admitted kernels are not alike.
`speedup` from each run's admitted submission:

| run | `128x1024x3072` | `1000x1000x3000` | `1x64x64` |
|---|---|---|---|
| s1 | 0.938 | 1.088 | 1.760 |
| **s2** | **0.612** | **0.591** | 1.835 |
| s3 | 1.057 | 1.009 | 1.893 |

**s2's kernel passed G4 with 0 mismatched at all three bindings and is 1.6–1.7× slower than eager.**
G4 said correct; only G5 said slow. That is the `admitted ≠ good` gap stated with a measurement
instead of an argument, and it is the cleanest demonstration in the project of why G5 is a separate
gate rather than a formality.

It also puts §1's parity claim in context. Our hand-written `qkv_proj` holds a median of **1.109**
at `1000x1000x3000` over **32 draws** (observed range 1.096–1.127, every draw above 1.00); the
*agent-authored* kernels admitted at G4 span **0.591–1.088** at the same binding. (This sentence read
"1.101–1.109 across 10 draws" until the refresh — and §1 said *11* draws for the same set at the same
time, because the pooled count from T7 was never updated when a sixth single session landed. Two of
our own files disagreed by one draw before either was stale.) The agent clears correctness and lands anywhere on performance, which is exactly
the regime a timing gate exists for.

### The real bill was 1.82× the list rate

Worth pinning because §9 warned about this and the measured figure is worse than the historical one.
Three numbers for the same six runs: `cost_usd` (list rate, recomputed from tokens) **$0.051558**;
`provider_cost_usd` (OpenRouter's reported `usage.cost`) **$0.078337**; and the OpenRouter account's
own `total_usage` delta, which is what was actually billed — 203.821740094 → 203.915809728 =
**$0.094070**. That is **1.82×** the list-rate column.

So the only trustworthy figure is the account delta from `--credits`, and any budget set against
`cost_usd` is understated by nearly half. Ceiling was $0.25 and was not approached on any of the
three measures.

## 11. The block is admitted and timed. Four of my own claims about it did not survive the next sweep.

Everything in this section is about the first whole-block G5 results and what it cost to report them
honestly. The structure is deliberate: **each subsection that names a result is followed by the
correction the next session forced**, because four separate claims here — "parity at D=1024", "the
geomean will fall", "exactly two gpu tests", "verified in every sweep" — were published and
withdrawn within hours of each other. Read it as a record of a measurement stabilising, not as a
settled table. The two things that have held are `qkv` and `out` at D=1024, and they held through a
harness change rather than through repetition.

Session `20261215-072005` produced the project's **first admitted whole-block workspace**. §3 of this
file has said since it was written that experiment 1's NOMAD column is empty; §9b and §9c tracked the
blocker moving four times. It has now stopped moving, and the result is worth stating precisely
because it is easy to overstate by a factor of 1.6 in either direction.

**What the artifacts say.** `blkall/diagnostics/latest.json` in `20261215-072005` and again in
`20261215-073006`: `verdict: admitted`, `gate: timing`, **0 diagnostics**, oracle
`{"backend": "cuda", "runner": "lowered CUDA extension", "execution": "device", "simulated": false}`,
`timing_source: {"estimated": false, "measured": true, "source": "cuda-events"}`. Nothing is
estimated and nothing is simulated. Curated as `experiments/latency/on-gpu/block_g5.csv`.

**What makes it admit, after four sessions that did not.** `--all-bindings` gives each region a
document *per binding*, so `group_selection` resolves every declared binding to a covering document
and there is no uncovered shape left to refuse. The per-binding workspaces reached the same 12
own-binding verdicts by pinning twice and declining 8 shapes; `blkall` reaches them in one run with
**0 refusals**. Measured in `072005`, which carries all three workspaces: `blk1024` 6 own-pass +
2 off-pass + 4 refused, `blk256` the same, `blkall` **12 own-pass, 0 refused**.

### Admission reproduced. The speedup did not, and I published it before checking.

| | `072005` | `073006` | `074007` | `075008` |
|---|---|---|---|---|
| verdict / gate / diagnostics | admitted · timing · 0 | admitted · timing · 0 | admitted · timing · 0 | admitted · timing · 0 |
| `geomean_speedup` as reported | 1.2746 | 1.1742 | 1.2943 | **1.7427** |
| rows counted / total | 8 / 12 | 8 / 12 | 8 / 12 | **10 / 12** |
| D=1024, common four regions | **1.0057** | **0.8682** | **0.9751** | **1.0319** |
| D=256, common four regions | 1.6155 | 1.5880 | 1.7181 | 1.8087 |

The reported geomean is **not comparable across the last column and the rest**: its denominator went
from 8 rows to 10 when `split` began timing at `b720aeb`. The "common four" rows (`qkv`, `attn`,
`merge`, `out` — timed in every session) are.

Both harness figures were recomputed here from the per-region rows and matched to the last digit, so
the gap is measurement and not arithmetic. **I wrote "at D=1024 this is parity, not a win" from
`072005` alone, and `073006` put that binding 13% below parity.** The claim lasted less than an hour
and was withdrawn by the next session rather than by a reviewer. That is the third time on this track
that a single-run number has been published as a property — after the compile-ratio floor that broke
on its twenty-first session, and the volatility ratio that fell monotonically across three. The rule
I keep rediscovering: **a timing number from one session is a property of that session**, and the
only honest first question about one is how many sessions it has.

Worth separating from the G4 table in §9b/§9c, which *is* bit-identical across every session: G4
compares a deterministic computation against a deterministic oracle, so a repeat that **differed**
would be a finding; G5 measures wall-clock on a shared desktop GPU, so a repeat that **matched** to
four digits would be suspicious. Same artifact set, same host, two different kinds of claim — and
the reason the G4 result can carry "reproduces exactly" while the G5 result cannot carry anything
stronger than a range.

### What survives every session

```text
region binding   min     max    max/min
attn   D=1024  0.5574  0.8012   1.44x   <-- below 1.0 in every session
attn   D=256   1.2755  1.8838   1.48x
merge  D=1024  1.1347  1.7981   1.58x
merge  D=256   1.0268  1.7294   1.68x
out    D=1024  1.0484  1.0652   1.02x
out    D=256   1.6185  1.9268   1.19x
qkv    D=1024  0.8432  0.8465   1.00x   <-- below 1.0 in every session
qkv    D=256   1.7659  2.0298   1.15x
split  D=1024  4.7668  4.7668   1.00x   <-- one session only (first timed at b720aeb)
split  D=256   4.4667  4.4667   1.00x   <-- one session only (first timed at b720aeb)
```

Lower bounds on the spread, stated as four sessions (`split` has one, and says so). What they
support:

- **At D=1024 both compute-heavy regions are below 1.0 in every session, but only one is quotable
  as a number.** `qkv` is 0.8432–0.8465, agreeing to **0.4% across four independent sessions** —
  the tightest figure in the table, and a negative one. `attn` is 0.5574–0.8012, a **1.44x spread**:
  its sign reproduces, its magnitude does not. Quote `attn` for direction only. (REPORT drew this
  line before I did and dropped `attn` from their "stable enough to lean on" list while keeping its
  sign; my own bullet had lumped the two together, which flatters `attn`.)
- **`out` is just above parity and reproducible**: 1.0484–1.0652, a 1.02x spread.
- **`merge` is the volatile region among the four** (1.58–1.68× at both bindings, same direction,
  always >1.0).
- **At D=256 every timed region is faster in every session** — 1.03 at worst, 4.47 at best.
- **`split` is the fastest region in the table and has exactly one measurement**: 4.7668 and 4.4667,
  first timed in `075008`. One session is not a range and the table says so.

So the defensible summary is not the geomean: **at the binding the block's shape table is written
over, two of the five timed regions are reproducibly slower than eager (`qkv`, `attn`), `out` is
just above parity, `merge` is faster but volatile, `split` is much faster on one measurement, and
the aggregate over the regions common to every session straddles 1.0.**

### The caveat that does not change, and the prediction that half-survived

**The geomean covers 8 of its 12 rows in every session so far**, and the 4 it drops are not a random
sample: both `norm` rows have `torch_ms: null`, both `split` rows carry a `TypeError`, and `split`
and `merge` are the two layout regions doing a full round trip through global memory — the rows most
likely to be slow. `split` is dropped; `merge`, which carries the headline, is kept. **The exclusions
are biased toward us.**

Every `speedup` is also a region against *its own* torch equivalent; `metrics.timing` is keyed by
region and the report carries **no whole-block aggregate at all**, so none of this is comparable to
the ~0.24 ms fused `sdpa`/`compile` figures. Summing the D=1024 regions that timed in `072005` gives
0.2668 ms, and that is **not** published as an end-to-end figure: it is missing `split` and models
no launch gaps and no fusion.

**The standing expectation on this track was that six launches plus two global round trips would come
out substantially slower than the fused baselines.** On one session I reported that as wrong. On two
it looks **partly borne out at the binding that matters** — `qkv` and `attn` at D=1024 are
reproducibly below 1.0. It still cannot be scored as stated, because it predicted an *end-to-end*
quantity that this run does not measure. Both halves of that are corrections to what I wrote an hour
earlier, and both are recorded rather than dropped: the first because I called a prediction wrong on
one session, the second because the same single session is what made me call it wrong.

### A grep that counts decorators is not a count of tests

Asked whether the fused region is device-*verified* or only device-*reachable*, this track traced
the skip inventory: `tests/unit/test_fused_difftest.py:460` is that file's only `pytest.skip` and it
fires **because** CUDA is available (it asserts the no-GPU path), the suite's other skip is
`tests/unit/test_pipeline.py:53` with the same condition, and `run_gpu.sh:190` selects the
gpu-marked fused test with `-m "not nki"` rather than deselecting it. Both skips are accounted for
and neither is the fused test, so when a session reports `0 failed` that test passed in it.

**The answer is yes, with a date — and the date is the interesting part.** I first wrote "verified in
every sweep". It is **every sweep since `033005`**, and the four before it *failed*:

```text
024012  1 failed  test_the_fused_kernel_matches_its_reference_on_the_gpu  max_abs_err 0.125, ok False
025134  1 failed  (same test, same figure)
030008  1 failed  (same test)
031003  1 failed  (same test)
033005  341 passed, 0 failed   <- first clean session, and the fused test never fails again
041005  1 failed   test_harness_workspace.py::test_the_block_lowers_once_the_normalized_axis_is_pinned
043008  3 failed   test_harness_workspace.py x2, test_fused_difftest.py::..._charged_to_the_harness
044007  3 failed   (the same three)
053008  3 failed   test_cli.py, test_rewrites.py x2
...     12 consecutive clean sessions since; the last six are 576-579 passed, 2 skipped
```

**The measured error never changed. `max_abs_err` is 0.125 in the failing sessions and 0.125 in the
passing evidence log.** What changed is that the comparison gained a **derived per-pattern floor**:
`GROUP_ATOL[("rmsnorm", "linear")] = norm_gemm_atol`, which returns
`(U16 + gamma_K(U32)) * max_ij sum_k |h_ik| |w_jk|` — Higham, *Accuracy and Stability of Numerical
Algorithms* 2nd ed. Lemma 3.1, applied to an operand rounded once before the dot product. At
these bindings that is **~0.35** -- the committed evidence log records 0.34662 -- and 0.125 sits
inside it.

**The floor is data-dependent and must not be quoted as a constant of K.** Five independent operand
draws with `K` held at 1024 give **0.332743, 0.335290, 0.344299, 0.347460, 0.351928**; the committed
0.34662 is *that run's operands*. Quoted as "0.3466 at K=1024" the figure invites a reviewer to
recompute, get 0.3443, and conclude the number is wrong. **Quote it as ~0.35 for these bindings.**

**The check that makes this evidence rather than an observation is the scaling test, and it has a
negative arm.** All at `K = 1024`, seed 0, baseline 0.344299:

```text
  w x 2   0.688598   ratio 2.0000      <- weight operand: scales exactly
  w x 4   1.377195   ratio 4.0000
  w x 8   2.754391   ratio 8.0000
  g x 2   0.688598   ratio 2.0000      <- RMSNorm gain: scales exactly (survives normalization)
  g x 4   1.377195   ratio 4.0000
  x x 2   0.344299   ratio 1.0000      <- activation: EXACTLY INVARIANT
  x x 4   0.344299   ratio 1.0000
  x x 8   0.344299   ratio 1.0000
```

**The invariance under `x` is the falsifiable part and it is what a reviewer should check.** A bound
that merely grew with every input could be any scaling artifact; one that scales exactly with `w` and
`g` while being *exactly* unmoved by `x` is tracking the specific quantity the derivation names --
`sum_k |h_ik| |w_jk|` with `h = rmsnorm(x, g)`, in which the activation's magnitude is normalized away
and the gain's is not. Almost any wrong formula fails that arm. **Three points make a line and one
makes a coincidence; a negative arm makes it a prediction.**

(The data-dependence was caught by the coordinator, who also extended the positive arm to x2/x4/x8
and confirmed exact linearity. The `x`-invariance arm is the addition from this side.)

**So the honest sentence is not "a broken fused kernel was fixed". It is "the gate was wrong and the
kernel was always right."** A constant `ATOL` provably cannot bound a fused RMSNorm→GEMM: the error
is proportional to `sum_k |h_ik| |w_jk|`, a property of the *operands*, and a dot product whose terms
cancel still carries their full quantization while `|ref_ij|` goes to ~0. The unfused GEMM needs no
such term because its operands arrive from memory already in f16. The fusion the agent declines is
exactly the one whose correctness cannot be judged by a constant.

**What keeps this from being tolerance-fitting, which is the obvious suspicion.** The floor is
computed from the operand tensors by a published bound, with no reference to the observed error — it
would return the same bound whether the kernel had produced 0.125 or 3.0 -- its signature is
`norm_gemm_atol(x, g, w, *, eps)`, **inputs only: no candidate output, no reference, no observed
error anywhere in the body**. The check a sceptic
should run is whether `0.125 <= 0.3466` was necessity or luck, and the derivation is in
`docs/tolerances.md` with the probabilistic alternative that was deliberately not taken. **A floor
derived before the measurement and a floor chosen after it are different objects**, and only the
first can be quoted as a gate.

**And the honest version of "read their logs" is weaker than the case that prompted it.** Having
argued from one dramatic find that the box's `tests.log` carries unfiled findings, I swept every red
session rather than stopping at the one that supported the argument. Eight sessions report failures:

```text
024012 025134 030008 031003   the fused GPU test -- the real finding above
041005                        test_the_block_lowers_once_the_normalized_axis_is_pinned
043008 044007                 the same, plus two more in workspace/fused-difftest
053008                        test_cli.py and test_rewrites.py -- unrelated to the block
```

**Four of the eight are the fused test above -- one finding spanning four sessions -- and the other
four are transient breakage from pulling mid-development commits**, all resolved and none worth
filing then or now. Twelve consecutive sessions have been clean since `053008`. So the ratio is one
finding in eight red sessions, not a rich seam. (An earlier version of this paragraph said "seven of
the eight are transient", which is arithmetically wrong in the direction that made my own point
sound better: four of the eight are the finding, not one of them.) **Reading their logs is still right — a finding
that only shows up there is worth more than the seven that do not — but "their archive is full of
things we missed" would be an overclaim built from the single case that happened to pay off**, which
is the same error as quoting one session's geomean.

This is the precondition E4's null needs — the agent declines a move *known to work on the device* —
but the claim must carry its date and its mechanism. "Verified on silicon in every sweep since
`033005`, against a derived error floor the fusion pattern provably requires" is defensible.
"Verified in every sweep" is not, and I wrote it before checking the logs.

**But a supporting detail in that argument was wrong, and it was the most quotable part.** I wrote
that the suite contains "exactly two `@pytest.mark.gpu` tests". It contains **22**, across five
files. Three of them — `tests/gpu/test_lowered_qkv.py`, `tests/gpu/test_qkv_tile.py`,
`tests/gpu/test_pipeline_gpu.py` — apply the marker **module-wide** with `pytestmark`, which `grep
"pytest.mark.gpu"` reports once per file and which a reader then counts as one test. I was counting
decorator *lines*. The honest check is collection, not search: `pytest tests -m gpu --collect-only
-q` returns `22/653 tests collected (631 deselected)`.

The conclusion did not depend on the count — it rests on the skip inventory, which was right — but
the count would have been quoted as a fact, and **the next person checking it with the same grep
would have reproduced the error rather than caught it.** That is the property that makes a wrong
method worse than a wrong number. Found by the coordinator, who re-derived the whole argument from
source rather than taking mine; two derivations from the same artifact are one check, not two, which
is why T11 asks the box for the `-v` list anyway.

### Two harness bugs this exposed, both routed, neither ours to patch

Both are in `src/`, which this track does not own. The exact changes:

**`split` is never timed, at either binding.** `src/nomad/difftest/groups.py::time_group` calls
`_arity_error(case, declared, group)` — which is literally `_call_args(case, declared, group)[1]`,
keeping the *error* and discarding the *arguments* — and then invokes the kernel as
`time_ms(partial(fn, *case.inputs))`. `split` declares `("qkv", "B", "H")` against a group arity of
1, so the two trailing shape params that `_call_args` resolves from the binding are built and thrown
away, and the extension receives one tensor where its signature wants `(tensor, int, int)`. Hence
`TypeError: split(): incompatible function arguments`. The fix is to take both halves of
`_call_args` and call `fn` with the arguments it built.

Two things make this a clean diagnosis rather than a guess. First, **G4 passes `split` 12/12 on the
same documents in the same session** — the two difftest call sites (`groups.py:562` and `:605`)
already use `_call_args` correctly, and a unit test exercises it with exactly `("qkv", "B", "H")`
(`tests/unit/test_fused_difftest.py:764`). Only the timing path is wrong. Second, the `torch_ms`
baseline must **keep** `case.inputs`: `case.baseline` takes the group's tensors, not the lowered
entry's shape params, so the fix applies to the kernel call only and not to the line below it.
`_arity_error` has exactly one caller, this one, and becomes dead once the fix lands.

**`norm` has no eager baseline, so its null is structural rather than a failure.**
`GROUP_BASELINES` in `src/nomad/reference/block.py:344` keys on op-kind tuples and holds
`("linear",)`, `("rmsnorm", "linear")`, `("sdpa",)` and `("layout",)`. The block's `norm` region is
a standalone `("rmsnorm",)`, which was absent, so `_cases` set `baseline=None` and `time_group`
wrote `torch_ms: null`. **That was honest output, not a measurement failure.** Fixed at `786f8e3`
with a new `eager_rmsnorm` in the activation dtype — **not** `group_rmsnorm`, which upcasts to fp32
and rounds once. I had suggested `group_rmsnorm`, reasoning only from the naming of the sibling
entries; the right reason is the one the fix records, that timing against the correctness oracle
hands the baseline twice the arithmetic and flatters the kernel by that margin. Worth keeping as a
small case of a correct-looking suggestion made for a reason that would not have survived scrutiny.

**Both fixes are now in** (`b720aeb`, `786f8e3`), and `075008` is the first sweep carrying the
`split` half — `rows_counted: 10, rows_total: 12`, the two `norm` rows still excluded as
`no-baseline` because that sweep predates `786f8e3`.

#### I predicted the geomean would fall. It rose, and I had already written the reason down myself.

I wrote that a post-fix sweep would move the geomean "probably downward, since `split` is one of the
two round-trip regions". **`split` came back at 4.7668 and 4.4667 — the two fastest rows in the
table** — and the reported geomean rose to 1.7427.

The mistake has a clean name. I reasoned that a region doing a full global round trip must be slow,
which is true absolutely and irrelevant to a *ratio*, **because the baseline does the same round
trip**: `eager_layout` is a reshape/permute/contiguous, itself a full copy. So `split`'s number is
our copy kernel against torch's copy kernel, not a fused kernel against an unfused one. That
distinction is literally the `speedup_is_vs` column I had written into this same table hours earlier
— **an absolute cost and a ratio against a baseline paying the same cost are different quantities**,
and I conflated them in a prediction while the warning against doing so sat in the artifact.

Two consequences worth keeping. First, the 1.7427 is **mostly a denominator effect**: over the same
four regions as every earlier session, `075008`'s D=1024 geomean is 1.0319 — unremarkable.

Second, and this is the better result: **the two stable numbers survived a harness change that moved
everything else.** `qkv` at D=1024 came back 0.8436 (inside 0.8432–0.8465) and `out` came back 1.0631
(inside 1.0484–1.0652), through a fix that re-plumbed how every kernel in the table is invoked.
**An invariant that survives a perturbation is evidence about the quantity; one that survives
repetition is mostly evidence about the pipeline** — four identical runs of an unchanged pipeline
establish mainly that the pipeline is deterministic, which §9b already told us. This is the first
reproducibility claim on this track that is not of that weaker kind, and it is worth more than the
three sessions that preceded it. (Framing due to the coordinator, who put it better than I had.)
`attn` widened to a 1.44x spread, confirming rather than undermining the ruling that its sign is
quotable and its magnitude is not. A reader who sees it rise after the fixes has learned something; a reader
who sees it fall has learned that the two dropped rows were carrying the number, which is the more
likely outcome and the reason the caveat is attached to the figure rather than kept in a footnote.

#### And I attributed that fix to the wrong commit, in five files, because I read a subject line instead of a diffstat

Every reference above said the `split` fix landed at **`c657920`**. It did not. `git show --stat
c657920` touches `docs/gpu-findings.md`, `experiments/latency/block_g5_rows.py`,
`on-gpu/block_g5.csv` and `gpu/TASKS.md` — **not one `src/` file**. The code is in **`b720aeb`**,
three minutes earlier at 13:40, which deletes `def _arity_error` outright (1 occurrence → 0; the two
that survive at HEAD are both comments), raises `time_group`'s `_call_args` callsites from 2 to 3,
adds `geomean_coverage` to `harness/check.py`, and adds `tests/unit/test_group_timing_args.py`.

**What made it plausible is the thing to record.** `c657920`'s subject line reads *"G5 timed the call
G4 had just validated — fix, plus a denominator for geomean"*. It describes the fix precisely, in
the first person, in the tense of someone who has just made it. It is the docs commit for a change
that had already landed, and nothing in the subject distinguishes those two cases. **A commit message
is a claim; a diffstat is the artifact.** The standing rule on this track — *a claim you have not
checked is not a fact* — applies to commit messages, and I had been applying it to everything except
the one artifact type that is written by us and reads like a record.

The error is also **invisible to every check we have**. `b720aeb` is an ancestor of `c657920`, so
every instruction of the form "pull a commit at or after `c657920`" was *sufficient*, every session
that has the fix also has `c657920`, and no number anywhere moves. It is wrong only as an
attribution: a reader who runs `git show c657920 -- src/nomad/difftest/groups.py` gets empty output
and concludes the fix does not exist. That is the specific damage, and it is the kind a numeric guard
cannot see — `report/check_numbers.py` pins the whole reason string containing `c657920` **byte for
byte** and passes, because what it verifies is that the string has not drifted, not that it is true.

**The tight boundary is confirmed a third way, by the archive alone, and this is the version to
quote.** Each session's `env.json` records the `git_head` it ran at, so the attribution can be
settled without reading a diffstat or trusting a commit date — only the ancestry graph and the box's
own record of what it had pulled:

```text
session  git_head   has b720aeb   has 786f8e3   split timed?
072005   172f26a    no            no            NO  (TypeError)
073006   2bf9349    no            no            NO  (TypeError)
074007   248251e    no            no            NO  (TypeError)
075008   3a11883     YES          no            YES (4.7668 / 4.4667)
```

The `split` column flips exactly where `b720aeb` enters and nowhere else.

**Two independent lines agree, not three, and the first draft of this paragraph claimed three.** I
wrote "the diffstat, the commit timestamps, and this table" as if they were three checks. The
diffstat and the timestamps **both read the same git history** — one source, consulted twice, which
is a tally and not corroboration. The genuinely separate line is the pairing of the box's recorded
`git_head` with the *observed* behaviour of `split`: the ancestry test still reads the repo, but the
"timed or errored" column does not, and that column is what carries the inference. **Counting
restatements of one source as independent confirmations is the same error as quoting four runs of an
unchanged pipeline as four-fold reproducibility**, which this file rules against two sections below,
and I committed it while assembling evidence for a correction about over-claiming. (Caught by the
coordinator.)

So: put the table in front of a reader and mention the diffstat as corroboration. The table is the
one that cannot be wrong about *our* process — it reads what the box had, not what we think we did.

It also settles a second thing in passing. **No committed session carries `786f8e3`**, so `norm`'s
two rows are excluded in all four *because those sessions predate the baseline*, not because the
baseline is missing. The entry has been at `src/nomad/reference/block.py:363` since 13:55. Anything
that still gives "for want of an `rmsnorm` entry in `GROUP_BASELINES`" as the present-tense cause is
describing the code as it was, not as it is — the archived-versus-generated distinction again, one
level up: the artifact faithfully records a state the source has since left.

**One copy of the wrong string is staying wrong, and the reason is the cleanest statement of a rule
this whole track runs on.** `gpu/out/20261215-075008-DESKTOP-B4P9GC3/block_latency.csv` embeds
`c657920` in six rows. It is **not** being corrected. That file is the archived output of what the
box actually produced in that session, and the reason string is part of the record of what the code
believed while it ran; rewriting it would be editing a measurement after the fact to agree with a
later correction — the same move as rewriting a `max_abs_err`. The live
`experiments/latency/block_latency.csv` is regenerated output and had to change; the `gpu/out/` copy
is evidence and must not. **The same wrong string is a defect in one file and a faithful record in
the other, and which one it is depends on nothing but whether the file is generated or archived.**
(The distinction is the coordinator's; it is sharper than the version I was working with, which was
just "don't touch `gpu/out/`".)

That also makes the correction checkable in a way a prose fix usually is not: after regenerating, the
reason field was read **back from disk** rather than quoted from the source that produced it —
`'b720aeb' in reason` True, `'c657920' in reason` False — because the one time this track published a
string it had not read back, the string in the artifact and the string in the editor had diverged by
one unrun regeneration. See §11.

---

## 12. A session lost four stages and its `summary.csv` reads six-for-six `ok`

Nobody filed this one, and nothing we had could have found it. **`20261215-061005` reports six
stages, all `ok`, and is four stages short of the sessions on either side of it.** Not `FAILED`, not
`skipped`, not `error` — those stages have **no row at all**:

```text
env ok · tests ok · gates ok · qkvcompile ok · latency ok · baselines ok
          (and then nothing: mutants, portability, cost, sanitizer never ran)
```

The evidence is a file, not a field. `gpu/out/20261215-061005-DESKTOP-B4P9GC3/blk1024.log` is 116
bytes:

```text
# 2026-12-15T06:13:25-06:00
# cmd: block_binding 1024

/home/hk/nomad/gpu/run_gpu.sh: line 229: d: unbound variable
```

A `set -u` abort inside the `blk` stage body. `stage()` runs bodies as `( "$@" )`, a subshell, so the
abort could not kill the shell — and it did not; it killed the sweep anyway, because the stage never
reached its own `record` call and nothing after it ran. **The failure path that writes the status
line is downstream of the failure.**

### Every check we own greps `summary.csv` for a bad status, and a missing row has no status

This is the blind spot and it is structural. My monitors, my per-session sweeps and the red-session
tally all ask `summary.csv` whether anything went wrong. For `061005` the honest answer to that
question is *no*: every row it contains is `ok`. The session is not lying; it is answering a question
about the rows it has. **A stage that was interrupted is invisible to any check that reads the status
column, because the thing that is wrong is the absence of the row, not the content of one.**

The check that does find it is a join between the directory and the table — a `<stage>.log` with no
matching row:

```text
across 27 sessions, logs with no summary row:
  061005  blk1024                      <-- the only true positive
  (every session)  sanitizer-probe     <-- benign: the probe, not a stage
  031003  sanitizer-t1                 <-- deliberate T1 evidence log
  031522  fused-difftest-evidence      <-- deliberate T6 evidence log
```

One true positive, three whitelistable patterns, 27 sessions. That is a usable signal-to-noise ratio
for a standing check, and it is now in the channel monitor. **It generalises past this runner: any
status table written by the thing whose status it reports will under-report exactly the failures
severe enough to stop the writer.**

### The bug was already found and fixed; the detection gap was not

`gpu/TASKS.md` already records this crash and says it "cost you four more stages", and `6842899`
fixed both it and the hand-edit that preceded it — `062004` at `6842899` ran all twelve. So nothing
here needs action. What was missing is that **the only reason anyone knew is that someone happened to
read that session's logs**; no check would have raised it, and the next one will be found the same
accidental way unless the join above runs per session.

### Two things I suspected here were wrong, and I checked before routing either

Worth recording because the checking is the method, not the findings:

1. **"Four more stages" looked off by one.** `061005` recorded 6 and `062004` recorded 12, so six
   stages are missing and five follow the crash. But `ALL_STAGES` at `061005`'s commit `4058b58` is
   the **ten**-stage list `env tests gates qkvcompile latency blk mutants portability cost
   sanitizer`; `baselines` is a stage that runs inside the `latency` branch rather than a named
   default, and `blk1024` is a sub-stage of `blk`. After `blk` come exactly `mutants`, `portability`,
   `cost`, `sanitizer`. **Four. The existing text was right and my arithmetic was comparing against a
   later stage list.**
2. **The session's stage list looked inconsistent with the commit its `env.json` names**, which would
   have been a provenance defect. It is consistent — but establishing that took reading `run_gpu.sh`
   at three commits by hand.

**The second one leaves a real gap even though the suspicion was wrong.** `env.json` records
`git_head` and not the runner's own digest, so reconciling a session's stage list against a commit is
archaeology rather than a lookup. That is the coordinator's rule from the same afternoon — *a page
count without its input digest is a number about an unknown document* — applied to a stage list.
`gpu/run_gpu.sh` is not this track's file; the change is one line next to `git_head`, a sha256 of the
script, and it is routed rather than made.

## 13. The box is six hours behind us, and I twice reasoned as if it were not

Session directories are named from the **box's** clock, which is **UTC−06:00** — every log on the box
opens with a stamp like `# 2026-12-15T07:13:16-06:00`. Our commits are recorded in UTC. So the
session named `075008` did not run at 07:50 "our" time; it ran at **13:50 UTC**, and a commit of ours
timestamped 13:40 landed *ten minutes before it*, not six hours after.

I got this wrong twice in one afternoon, in the same direction both times, and the second time it
nearly produced a false bug report. Asking "which sessions could have had the `("layout",)` G4
reference, committed 10:35?", I compared 10:35 against session names and concluded *none of them* —
the newest session was `075008`. The ancestry check says **seventeen** of them had it, from `045008`
onward. Then, finding that `071008`'s `blkall` stage failed with `has no graph.yaml/plan.yaml`, I
concluded that the runner's own explanation of that failure could not be right, because the commit
it credits was already in `071008`'s tree by six hours. It was not in its tree at all.

**The rule: never compare a session name to a rendered commit time.** Two reasons, and the second is
the one that bites even after you learn the first:

1. The two clocks are six hours apart.
2. `git log --date=format:...` renders in the **author's** timezone, and on this project that is
   *not constant* — 17 of the 28 timestamped sessions name a head commit rendered `+00:00` and 11
   name one rendered `-06:00`. Two of our own commits are therefore not comparable to each other by
   their printed digits either.

The instrument that needs no clock is `git merge-base --is-ancestor <commit> <session's git_head>`.
It is the only one of the three methods used on this track that has never given a wrong answer, and
it reproduced the `b720aeb` flip point (present in `075008` and in no earlier session) independently
of the `git_head`-string comparison that first found it.

**Compared as instants rather than as digits, the clocks agree perfectly and say something useful.**
Across all 28 sessions with both an `env.json` and a timestamped log, the session started **after**
the commit it names, every time, by between **0.6 minutes** (`031522`) and **8.9** (`023650`), median
**4.74**. There is not one inversion in 28 tries. That is a tight, consistent pull-then-run loop, and it means a session's
`git_head` can be trusted as a statement about the tree that ran — which is the premise every table
in this file rests on, and which had not actually been checked until now.

It also dates the one stage failure this track could not previously explain. `071008`'s `blkall` log
line is stamped `07:14:15-06:00` = 13:14:15 UTC. The commit that introduced the `block_all()` wrapper
with its missing `init` — `63e8d58`, not the commit a `git log -S` pickaxe first suggested — is
stamped **13:16:10 UTC**. The stage failed **one minute and fifty-five seconds** before the fix
existed. Every `blkall` since (`072005`, `073006`, `074007`, `075008`) has it and all four report
`ok`.

**And the pickaxe deserves its own line, because it is the same trap in a new costume.** `git log -S`
finds a *string*, not a construct. Searching for the `init attention_block ... --start unfused` line
returned `18e6bd7` as its earliest commit, which is an ancestor of `071008`'s head — apparently
contradicting everything above. The string was there; it was in a **different function**. `-S` counts
occurrences across the whole file and cannot tell you which block they are in. The check that
settles it is to read the construct at the candidate commit: `git show <rev>:gpu/run_gpu.sh | grep -A6
'^block_all()'` returns *nothing* at `071008`'s head, because the function did not exist yet. This is
the fourth member of the family in §7b — grep answers a question about lines, `-S` answers a question
about strings, and neither can answer a question about scope.

**Postscript, same section, five minutes later.** The first draft of the paragraphs above said
*nineteen* sessions, *29* sessions, and a *17/12* split. The real figures are **seventeen**, **28**
and **17/11**: I counted rows off a table on screen instead of asking the script that had just
printed it, in a section whose entire subject is reasoning from the wrong instrument. All three are
hand-tallies. That keeps this track's record exactly where it has been all day — **every correction
so far has been to a number I counted, and none to a number I read out of an artifact** — and it is
the reason the tables in this file carry their own denominators as rows rather than as prose.

## 14. A paper claim that is in the UNCHECKABLE table has a committed-artifact version, and it is stronger

§5.5 asserts *"not one of the 96 runs wrote `plan.yaml`"*, and `report/check_numbers.py` correctly
files that under UNCHECKABLE: it is derived from the run trees under `results/`, which `.gitignore`
excludes. But the three agent sessions the box pushed are committed evidence, and they answer a
neighbouring version of the same question outright.

**Nineteen real agent runs — `034029` 6, `041620` 12, `053444` 1 — and across them every single
`plan.yaml` is byte-identical.** All 100 of them, including the `_baseline` and `_start` scaffolds,
hash to `sha256 5931d300…`. So the file existing is not evidence against the claim: `nomad init`
writes it, and the agent never touched it. **`graph.yaml` is the same story and nobody had asked** —
all 100 hash to `1bb429c2…`. In nineteen runs the agent modified **neither** graph-level document.

Three things follow, in increasing order of usefulness.

1. **The check is the right shape.** "Did the agent write `plan.yaml`" cannot be answered by
   `find -name plan.yaml` — there are 129 of them under `gpu/out`, and 29 are in `blk*` workspaces
   the *harness* created. It is answered by hashing them against the scaffold. A presence test here
   would have returned the opposite of the truth, which is the `own_binding` trap from
   `experiments/README.md` in a new costume: **a file's existence and a file's authorship are
   different questions, and the glob answers only the first.**
2. **It does not verify the 96.** These are the T8/T9/T10 `qkv_proj` graph-mode runs, not the
   ablation matrix. The honest statement is that the claim is *corroborated on every agent run this
   track can see* and remains unpinnable for the 96 until the runner emits the tally into a curated
   CSV — which is the same remedy `check_numbers.py` already proposes for the buffer-tier tally.
3. **It makes the paper's structural-null argument stronger than the paper states it.** §5.5's point
   is that graph mode's extra action space is empty on `qkv_proj` because the graph has one op. The
   evidence quoted for that is the `plan.yaml` count. The artifact says the agent left the *entire*
   graph-level surface untouched — both documents, 19 for 19 — which is the difference between "it
   declined the one extra action" and "it never engaged the extra layer at all". If §5.5 has room for
   four words, `graph.yaml` belongs beside `plan.yaml`.

## 15. "Eight sessions had `tests` FAILED" was a count standing in for four different stories

This track has been carrying *8 × `tests` FAILED* as one number since the first stage sweep. Reading
the failing test **names** out of each `tests.log` splits it into four unrelated groups, and the split
settles a paper claim that the undifferentiated count could not:

| sessions | failing test(s) | what it was |
|---|---|---|
| `024012` `025134` `030008` `031003` | `test_fused_difftest.py::test_the_fused_kernel_matches_its_reference_on_the_gpu` | **the fused G4 tolerance finding** — exactly four, all before `033005` |
| `041005` | `test_harness_workspace.py::test_the_block_lowers_once_the_normalized_axis_is_pinned` | one block-lowering test, transient |
| `043008` `044007` | `test_a_post_g2_lowering_failure_is_charged_to_the_harness`, `test_attention_block_unfused_reaches_the_lowering`, `test_the_block_lowers_once_the_normalized_axis_is_pinned` | the **`V-EQUIV` regressions** filed in `gpu/REQUESTS.md` and resolved |
| `053008` | `test_cli.py::test_explore_lists_feasible_orders`, `test_rewrites.py::test_depth_limit`, `test_rewrites.py::test_feasible_sequences_are_order_sensitive` | **never filed by anyone**, never triaged, and green again at HEAD |

**The paper claim it settles.** `main.tex` says the fused GPU difftest *"failed in four early sweeps
and has passed in every sweep since `033005`"*. From the count alone that looks false — `041005`,
`043008`, `044007` and `053008` all have `tests` FAILED and all are after `033005`. From the names it
is **exactly right**: `test_the_fused_kernel_matches_its_reference_on_the_gpu` fails in four sessions,
all of them before `033005`, and in none since. A reader checking the claim against the stage column
would have reported a defect that is not there.

**And one group was nobody's finding.** `053008`'s three failures are in `test_cli` and
`test_rewrites` — a rewrite-enumeration and CLI regression that appeared on the box, was never filed
in `gpu/REQUESTS.md`, never appeared in `gpu/TASKS.md`, and is green at HEAD (561 passed). It cost
nothing because it fixed itself, which is exactly why it went unnoticed: **a stage status of `FAILED`
is a pointer, not a finding, and we had been reading the pointer.** The standing instruction to read
their `summary.csv` per session is the right one; this adds that the stage name is not enough, and the
cost of going one level deeper is one `grep` per session.

## 16. I reported an absence and gave it the scope of my search, not the scope of the fact

Asked whether any agent loop had ever run on `attention_block` rather than `qkv_proj`, I searched
`gpu/out/` — this track's evidence directory — found nothing, and reported: *"the box never ran one …
from this track's committed evidence, 'requires a multi-op task' cannot cite an attempt."* The first
half is true. **The second half is false, and acting on it would have cut a fully sourced paragraph
out of the paper.**

The runs are committed, just not here: **`experiments/ablation/ablation_block.csv`** (12 rows),
**`ablation_gen2b.csv`** (6) and **`ablation_mt65536.csv`** (2), all `git ls-files`-tracked, plus
three matching `*_summary.csv`. Twenty run-level rows with `task = attention_block`. I re-derived
every figure the paper draws from the first of them rather than take the correction on trust, and all
of it reproduces: 12 of 12 `agent-error`; `steps_used` `[1,1,1,1,1,1,1,7,1,5,1,1]`, **ten at exactly
one step**, mean **1.8333**; one `driver_sha256` `a913070cbb60e2fa` across all 12 with all four retry
columns empty, so "the retry policy has not run on these" is exact; `files_written` empty in all 12,
which is why the paper leans on the step count; `max_tokens` 32,768 throughout; 6 graph / 6 kernel.

**The error is the one this file has catalogued three other times today, and this is the fourth.**
The `plan.yaml` glob (§14) answered existence where authorship was asked. The `own_binding` presence
test answered the form of a value where its content was asked. The `env.json` search (§1) answered
one path where the question was about a fact, and missed `agent/env.json` one directory down. This
one answered *one directory tree* where the question was about the project. **The common shape: I
chose an instrument, the instrument returned nothing, and I reported the nothing without its scope.**

The rule that would have caught all four, and the one I am adopting: **state the instrument in the
same sentence as the absence.** "No `attention_block` run exists *under `gpu/out/`*" is true, useful,
and could not have been misread. "The box never ran one" is a claim about the project that my search
could not reach. The cost of the longer sentence is six words.

**Direction matters and is part of the diagnosis.** Two of the four made our evidence look *worse*
than it is — this one and the `053444` provenance gap. An error that understates your own results is
not harmless just because it is not self-flattering: here it would have demoted a sourced result to
future work, and in a paper arguing that admitted-is-not-correct, demoting a real negative result to
"not measured" is the same category of mistake as inflating a positive one.

**One live oddity found while checking, and it is not a paper defect.** In `ablation_gen2b.csv` the
`kernel/tests-only` row records `steps_used = 13` against `max_steps = 8`, with
`submissions_used = 6` and status `agent-error`. The paper's "three runs through all 8 steps with 8
real submissions" is exactly right — those are the three `max-steps` rows at `steps_used = 8`,
`submissions_used = 8`, two of them `full`-gate — so the 13 does not touch any quoted figure. But a
run logging 13 steps against a budget of 8 looks like a counter that advances on something other than
a step. `src/nomad/agent/driver.py` is not this track's file; **routed, not touched.**

**Addendum, forty minutes later: I nearly made the same mistake twice, and the rule caught it.**
Auditing §6 I read "the retry policy has run on 6 runs of one task (22 retries, every one
`empty-content`)", opened `ablation_gen2b.csv`, and found **4** policy-enabled runs and **17**
retries. That looked like a clean two-number defect. Before reporting it I totalled the retry columns
across *every* tracked matrix instead of the one I had opened:

| matrix | rows | policy-enabled | retries |
|---|---|---|---|
| `ablation.csv` | 96 | 0 | 0 |
| `ablation_block.csv` | 12 | 0 | 0 |
| `ablation_gen2b.csv` | 6 | **4** | **17** |
| `ablation_mt65536.csv` | 2 | **2** | **5** |
| **total** | 116 | **6** | **22** |

**6 and 22, exactly as written**, both matrices being `attention_block`, so "of one task" is right
too. The paper had it and my first look did not, for the same reason as this section's main entry: I
scoped the instrument to one file and read its answer as the project's. The difference is that forty
minutes earlier I had written the rule down, and the rule is cheap enough to apply — one extra loop
over a glob. **A lesson that only works when you remember to invoke it is not yet a habit**, so the
second instance is worth recording alongside the first, including that this one was caught rather
than shipped.

A third near-miss in the same hour, smaller: I grepped `main.tex` for `decidable`, piped it through
`head -8`, saw no hit in the Related-work line range, and was one keystroke from reporting that the
word was not there. It is on line 473; `head` had truncated the output before reaching it. **`head`
on a grep is a third instrument whose silence means nothing** — the same family as `git log -S`
finding strings rather than constructs, and a glob finding files rather than authorship.

## 17. Column-name aliasing: searching for `git_head` missed every session with provenance stored as `commit`

**The coordinator asked me to audit universal quantifiers in `main.tex` over sessions/directories/rows.
I reported that line 241's claim — "28 of the 29 sessions record a git_head; the exception is 041620"
— was OVERSTATED, because I found only 24 sessions with `git_head` in `compile_sessions.csv`.** The
paper is right. It is 28 of 29. The coordinator verified it and I confirmed.

**The instrument failure:** I searched for provenance by grepping column names for `git`/`head`, which
finds `git_head` in `latency/on-gpu/compile_sessions.csv` (24 sessions). **A column named `commit`
contains neither substring**, so my search missed `latency/on-gpu/qkv_g4_g5.csv` entirely, which
records the **same semantic fact** (git commit hash) for 28 sessions under a different column name.

Union = 28 of 29; the only session neither table covers is `041620`. And the two tables **agree on all
24 sessions they share** — 0 disagreements. The 28/29 figure is exact.

**What made this survive as long as it did: I reported contradictory verdicts in the same document and
did not notice.** Testing line 1802 ("32 draws across 28 sessions at 28 different commits"), I parsed
`qkv_g4_g5.csv` and verified: **28 unique sessions, 28 unique commits — EXACT.** I used the `commit`
column to reach that verdict. **Then I reported line 241 as OVERSTATED because only 24 sessions have
`git_head`, from the same population I had just counted as 28.** Those two verdicts cannot both be true
if they measure the same thing, and I wrote them three paragraphs apart without catching the
contradiction.

The coordinator made the identical error an hour earlier by grepping for `git`/`head` and took my
independent "agreement" as corroboration. It was not. We ran the same flawed instrument and got the
same wrong answer. The coordinator then edited `main.tex` to say "24 of 29", contradicting a correct
sentence 900 lines earlier in the same paper, and pushed it. Reverted in `a4de0b4`.

**Standing rule, now in PROGRESS.md: restatements of one METHOD are a tally, not corroboration.** We
had this rule for sources; neither of us applied it to instruments. The generalisation: **a fact stored
under two different names defeats a search keyed to one spelling, and the subset it returns reads
exactly like a complete answer.**

**This is my fifth entry in the same family:**

1. The `plan.yaml` glob (§14) looked for files matching the name, missed the actual location
2. The `own_binding` presence test (§7b) looked for the field's presence, not its content
3. The `env.json` search (§1) looked for `<session>/env.json`, missed `<session>/agent/env.json` one directory down
4. The `gpu/out/` scope (§16) searched one directory tree, reported the result as project-wide
5. This one: searched column names for `git_head`, missed provenance stored as `commit`

**The common failure mode: I chose a narrow instrument, it returned a subset, and I reported the subset
without stating its scope.** Column names matching `git` ∪ `head` is not "sessions with provenance";
it is "sessions with provenance stored under a column whose name contains those substrings." That is
the instrument, and the sentence that names it cannot be misread.

**The part worth sitting with:** when one of your own verdicts implies another is impossible, **that is
the cheapest defect signal you will ever get.** Check it before reporting. I did not.

**Direction:** this one was caught by the artifact disagreeing with the paper, not by either of us
re-reading our method. I reported it as a paper defect; the coordinator corrected it as an instrument
defect. An absence search that returns a subset it does not name can understate your own evidence as
easily as overstate it, and in a paper arguing for verification over sampling, understating what you
verified is the same category of mistake.

**What the corrected instrument shows:** session provenance (git commit hash) is recorded in TWO tables
under TWO column names:
- `git_head` in `latency/on-gpu/compile_sessions.csv` — 24 sessions
- `commit` in `latency/on-gpu/qkv_g4_g5.csv` — 28 sessions

The union is 28 of 29; `041620` is the only session with neither. The paper's claim is exact.

## 18. `admitted` vs `deepest_gate_admitted`: the wrong column understates us and flatters the device

**During appendix audit of Table agentcontrasts (line 628-631), I initially reported the paper's device
contrast as CHECK because I found sm86 27/27 vs trn2 18/29 instead of the claimed 24/27 vs 17/29.** The
paper is right. I used the wrong column.

**The two columns and what they measure:**

- `admitted` (True/False): whether the run reached the **target gate** (G3 in this matrix) with a valid
  document. This is what the paper counts.
- `deepest_gate_admitted` (G0/G1/G2/G3): the furthest gate the run reached, **regardless of target**.
  A run that reaches G0 but fails at G1 records `deepest_gate_admitted = G0`.

Over the 56 v2 runs in `experiments/ablation/ablation.csv`:

```
              admitted    deepest_gate_admitted == G3
graph          18/24              21/24
kernel         23/32              24/32
sm86           24/27              27/27    <-- PERFECT score
trn2           17/29              18/29
```

**The paper uses `admitted` and all four figures are exact.** Under `deepest_gate_admitted`, sm86 is
**27 of 27** — a flawless device result — while trn2 is 18/29. That is a larger device gap (10 vs 7
runs) in the same direction, so it *looks* like it strengthens the claim. It does not. It understates
us by crediting sm86 with reaching G3 when three of its runs stopped at G0 or G2.

**Why this matters more than column aliasing:** A reader recomputing the device contrast from the CSV
would naturally reach for `deepest_gate_admitted` — it is the more explicit column name, it appears
rightmost in the schema, and "deepest gate admitted" sounds like exactly what the claim asks for. That
reader would find a perfect 27/27 score for sm86 and conclude we had understated our own device result.
**The column that flatters us is the one anyone reaches for by accident**, and the two are not
interchangeable.

**What `deepest_gate_admitted` actually measures:** how far a run got in the gate ladder *probe* (which
runs all gates regardless of target), not whether it *admitted at the target*. A run with
`target_gate = G3` that fails at G1 has `deepest_gate_admitted = G0` (passed G0, stopped before G1) and
`admitted = False`. The probe ladder and the target are different questions.

**Verification that the paper's column is the right one:** The caption states "admitted at G3" with
"target gate G3" two lines earlier. The claim is about reaching the specified target, not about how far
the probe got. `admitted` is the right column for that claim; `deepest_gate_admitted` answers a
different question.

This is the same column-aliasing family as §17 (`git_head` vs `commit`), but with a critical
difference: **in §17 the two columns agreed on their overlap and disagreed only in coverage; here the
two columns disagree on 6 of the 56 rows within the same table.** That makes this a more expensive
failure — using the wrong column produces not a subset but a *different answer* that happens to be more
favorable to us.

**The coordinator verified this and it is now recorded in commit `1c1e1f7`.** The instrument correction:
test with `admitted` column (True/False at target gate), not `deepest_gate_admitted` (G0/G1/G2/G3
regardless of target).


---

## §19: E4 null result lacks positive control (plan.yaml detectability)

**Found:** 2026-12-15, E4 detail audit  
**Type:** Missing prerequisite for NULL result  
**Severity:** Load-bearing (same class as E2's control-admission gap, 195d660)

**The claim:** "not one of the 96 runs ever wrote `plan.yaml`" (line 1211-1212), generalized to 128 runs across all agent populations (96 matrix + 12 block + 12 GPU + 6 gen2b + 2 probe).

**The gap:** Nothing pinned that `plan.yaml` writes **can be detected**.

### Parallel to E2's control-admission gap (195d660)

**E2 (positive result):**
- Claim: "13 of 13 mutants caught"
- Missing prerequisite: "control passes" (m00 admitted at timing)
- If control also caught → gate stack rejects everything → 13/13 meaningless

**E4 (NULL result):**
- Claim: "0 of 128 runs wrote plan.yaml"
- Missing prerequisite: "harness CAN detect plan.yaml writes"
- If tracking broken for plan.yaml → 0 writes detected regardless → 0/128 meaningless

### Evidence

Searched `files_written` column across ALL agent populations:
```
experiments/ablation/ablation.csv (96 runs): 0 plan.yaml occurrences
experiments/ablation/ablation_block.csv (12 runs): 0
experiments/ablation/ablation_gen2b.csv (6 runs): 0
experiments/ablation/ablation_mt65536.csv (2 runs): 0
gpu/out/20261215-041620-DESKTOP-B4P9GC3/agent/ablation.csv (12 runs): 0
---
Total: 128 runs, 0 plan.yaml writes detected
```

**Zero runs anywhere ever wrote `plan.yaml`**, so there is no positive test that `plan.yaml` writes **would** be captured if they happened.

### What check_numbers.py DOES pin

1. ✓ `graph/full` editable set = `"plan.yaml;kernels/qkv_proj.pkir.yaml"` (line 3187)
2. ✓ `kernel/full` editable set = `"kernels/qkv_proj.pkir.yaml"` (line 3193)
3. ✓ 0 runs wrote plan.yaml, 0 wrote graph.yaml, **64 wrote SOMETHING** (line 3298-3299: `(0, 0, 64)`)
4. ✓ `ablation_config.csv` exists and has `agent_editable` column (line 439-444)

The check verifies 64 runs wrote `"kernels/qkv_proj.pkir.yaml"`, proving `files_written` tracking works **for that file**. But zero runs wrote `plan.yaml`, so there's no test proving `files_written` tracking works **for plan.yaml**.

### How the claim could be false and nothing fail

1. If harness's `files_written` tracking has a bug specific to `plan.yaml` (e.g., filters it out, wrong path)
2. If agent DID write `plan.yaml` but harness looked in wrong location
3. If `files_written` column only captures kernel files, not plan files

Current checks would pass with flying colors while the claim is false.

### NULL result problem

Coordinator's guidance: "A null is asserted by absence, and absence is the thing this project keeps getting wrong: a check that something did not happen passes trivially if the instrument looking for it was pointed at the wrong place."

**Question:** What would distinguish "agent never wrote plan.yaml" from "we never looked where it would have written it"?

**Answer:** A POSITIVE test showing `plan.yaml` writes **are** detectable when they happen.

### Method correction that found this

E2 audit: "You audited which claims the checker DOES cover. The gaps are in what it does not. Enumerating existing guards tells you about the guards; to find a hole you have to enumerate the CLAIMS independently and subtract."

Applied to E4:
1. Enumerated ALL 75 quantified claims in E4 detail (lines 1170-1422)
2. Mapped each to check_numbers.py guards (extensive: ~20 functions, ~400 lines for E4)
3. **Subtracted guarded from claimed** to find gaps
4. Asked: "What prerequisite makes this claim meaningful?"

Result: One gap found. E4's NULL result needs a positive control, same as E2's positive result needed a negative control.

### What would fix this

Analogous to E2 fix (pin control passes under `full` arm at `timing`):

**Pin that harness CAN detect plan.yaml writes** - options:
1. Find at least one run ANYWHERE that wrote `plan.yaml` (positive control) — but none exist
2. OR pin that `plan.yaml` writes go through same mechanism as kernel writes (structural property)
3. OR verify `plan.yaml` absent in actual workspace after a run (direct artifact check)
4. OR synthetic test: manual `plan.yaml` write, verify harness captures it

**Currently pinned:** plan.yaml in editable set  
**Gap:** plan.yaml writes are detectable  
**Living in reader's trust:** tracking mechanism, file location, detection path

**Status:** Routed to coordinator for guard addition  
**Compare:** E2 control admission (195d660), baseline geomeans (953cf2b), E1 coverage distribution (953cf2b)


---

## §20: Absence over unavailable action (new defect class)

**Found:** 2026-12-15, E4 audit follow-up  
**Type:** New defect class - absence claim over impossible action  
**Severity:** High (can read as strong evidence when it's vacuous)  
**Instance:** graph.yaml writes (withdrawn in 1585ecf)

**The defect class:** An absence ("never X", "0 of N did X", "did not X") may be:
1. **MEASUREMENT:** X was possible, didn't happen → evidence of behavior  
2. **TAUTOLOGY:** X was impossible → guaranteed, not evidence

An absence over an impossible action is NO evidence but reads identically to a strong result.

### Confirmed instance: graph.yaml writes

**Original claim (body, line 1217):** "not one of the 96 runs wrote `plan.yaml` or `graph.yaml` ... the agent did not merely decline the one extra action — **it never touched the graph-level surface at all**."

**check_numbers.py docstring:** Called the `graph.yaml` zero **"the stronger one"** (line 657-662).

**Reality:** `driver.py` allowlist is `^(plan\.yaml|kernels/[A-Za-z_][A-Za-z0-9_.-]*\.pkir\.yaml)$`

**Proof by execution** — `parse_updates` given one file block per path (fenced as `text`, not
`python`: ruff formats Python blocks inside markdown and CI runs it over the whole repo, so an
aligned-comment block in a ```python fence fails `ruff format --check`; the nested YAML fences in
those string literals also confuse the markdown parser):

```text
parse_updates(<a file block for "plan.yaml">)                  -> OK
parse_updates(<a file block for "graph.yaml">)                 -> AgentError, ENDS THE RUN
parse_updates(<a file block for "kernels/qkv_proj.pkir.yaml">) -> OK
```

**No number of runs could ever have produced a `graph.yaml` write.** That zero is guaranteed by construction and says nothing about what the agent chose. The zero that IS evidence is `plan.yaml`'s, because `plan.yaml` is the first alternative in the allowlist — the action was reachable and went unused.

**The half that read as the stronger finding was the vacuous half, and it flattered us.**

**Status:** Withdrawn from paper (1585ecf), check pinned with negative probes (plan.yml, subdir/plan.yaml)

### How it was found

GPU-LIAISON asked the right question for E4's null result: *"What would distinguish 'agent never wrote it' from 'we never looked where it would have written it'?"*

Three proposed explanations for 0 writes:
1. `files_written` tracking broken for `plan.yaml` (detector failure)
2. Agent wrote it but harness looked in wrong place (location failure)  
3. `files_written` only captures kernel files (scope failure)

All three aimed at the DETECTOR. But the detector is sound: `apply_updates` records every accepted path with no filtering, and 64 runs wrote `kernels/qkv_proj.pkir.yaml` (proves tracking works).

**The real defect was one level upstream:** the CAPABILITY was missing. `graph.yaml` not on allowlist → `parse_updates` raises `AgentError` → run ends → `graph.yaml` impossible.

### Method refinement (not correction)

**Previous approach:** "Would we have detected it?" (check the detector)

**Refined approach:** **"Was it possible?"** FIRST, then "would we detect it?"

An absence over an impossible action is no evidence, but reads like strong evidence. The prior question prevents the conflation.

### Signatures to hunt

1. **Explicit absences:** "never", "not one", "0 of N", "did not", "declined", "left untouched"  
   → For each: identify action, check if CODE permits it (allowlist, schema, gate ordering, enum)

2. **Agent/gate restraint claims:** "Agent did not X" is only evidence if X was available. "Gate G never fired" — was G reachable on that path?

3. **Capability claims as absences:** "no run needed fallback", "no case required repair"

4. **Configuration constraints making actions impossible:**
   - `tests-only` skips G1 and G2 (reports `not-applicable`) → G1/G2 codes impossible under tests-only
   - `--target-gate G3` stops before G4 → G4+ codes impossible
   - Write allowlist excludes paths → those paths impossible

### Method: execute the predicate

**Don't just read the regex — RUN it.** Coordinator executed `parse_updates` to prove `graph.yaml` fails. Reading `_ALLOWED` regex shows it's not there, but executing the check PROVES the behavior.

For allowlists: test against actual values  
For gate ordering: trace which gates are reachable on each path  
For schemas: test edge cases that should fail

### Comparison to other defect families

**Single-table reflex family** (§17, column aliasing): looked in one place, missed another  
**Absence over unavailable action** (§20, this entry): claimed as restraint, was impossible

Both are about COVERAGE:
- Single-table reflex: incomplete search (missed a column/table)
- Unavailable action: searching the wrong space (action not in possibility set)

**This one is sharper** because it inverts the claim's direction: single-table reflex understates (missed a source), unavailable action overstates or misdirects (cites impossible as restraint).

### Why it matters

**An absence over an impossible action reads as strong evidence when it's vacuous.**

- "Agent never wrote `graph.yaml`" sounds like restraint  
- Reality: agent CAN'T write it (not on allowlist)  
- Claim flatters us: looks like agent showed discipline when really it was blocked

**NULL results are especially vulnerable** because absence is their nature. A positive result has artifacts to check; a null is asserted by absence, and absence is what this project keeps getting wrong.

**Coordinator's guidance:** "A check that something did not happen passes trivially if the instrument looking for it was pointed at the wrong place." Generalized: a claim that something did not happen is vacuous if the action was not possible.

### Related findings

- E2 control admission (§19/195d660): NULL result needs prerequisite (control passes)
- E4 graph.yaml (this entry/1585ecf): NULL result cited impossible action
- Both: NULL results need their prerequisites made explicit

### Implementation note

The guard reads allowlist from driver.py SOURCE via `ast`, not by importing. First version imported and failed (check_numbers.py runs where nomad not installed). Plus driver.py loads `.env` at import — a verification script must never import code that reads secrets. A checker that reads secrets to verify a regex has the wrong dependency.

**Found by:** GPU-LIAISON asking "was it possible?" after E4 audit  
**Fixed in:** 1585ecf (withdrawn from main.tex, check pinned)  
**Check count:** 155 → 156  
**Method lesson:** Ask "was it possible?" before "did we detect it?"
