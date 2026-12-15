# Session handoff — how to recover if the session drops

**Updated:** 2026-12-15 10:10

## What survives a disconnect, and what does not

| Thing | Survives? | Where |
|---|---|---|
| All committed work | **yes** | git, pushed every ~3 min |
| My (orchestrator) full context | **yes** | the session transcript; resume with `claude --resume` in this directory |
| Every **completed** subagent's final report | **yes** | they were delivered into my transcript, so a resume sees all of them |
| A **running** subagent's in-flight work | **no** | in-process; dies with the session |
| Running subagent's partial file edits | **yes, if committed** | the 3-min loop commits everything, so partial work is on disk and in git |
| The background watchdog/monitor | **no** | re-arm it after resuming (see below) |

The `*.output` files under the harness task directory are **134-byte stubs**, not transcripts —
do not rely on them for recovery.

**The practical consequence:** a disconnect costs the *unreported* portion of whatever tracks are
running. It does not cost code, because the poll loop commits and pushes every three minutes, and
it does not cost any finished track's findings, because those are in the transcript.

## Recovery procedure

```sh
cd /fsx/mosajid/projects/nomad
claude --resume              # pick this project's session; restores full orchestrator context
```

Then, in order:

1. `git log --oneline -5` and `git status` — see where the loop got to.
2. `git stash list` — **must be empty.** If it is not, work is sitting outside the tree; see
   `tmp/push_progress.sh` for why that should now be impossible, and `tmp/stash-archive/` for
   patches of anything previously recovered.
3. `git for-each-ref 'refs/nomad-snapshots/*'` — recoverable snapshots of dirty trees, newest last.
   `git checkout refs/nomad-snapshots/tree-<stamp> -- <path>` restores one file.
4. `bash tmp/ci_gate.sh` — current truth on lint + suite.
5. Re-arm the watchdog (it does not survive): a `Monitor` running `tmp/poll_cycle.sh` every 180 s.
6. Relaunch any track from the table below that had not reported.

## Live tracks at last update — enough to relaunch each

Each entry is the scope a replacement agent needs. Full briefs are in the transcript; these are the
load-bearing constraints that must not be lost.

### V-EQUIV — symbolic equivalence at G2
- **Owns:** `src/nomad/verifier/**`, `tests/unit/test_verifier_equiv.py`, the `V-EQUIV` entry in
  `src/nomad/harness/explain.py`. Has `src/nomad/verifier/equiv.py` on disk.
- **Approach:** exact symbolic interpretation at small instances. **No float tolerance** (that is
  G4 moved earlier and adds nothing). **No new dependency** — `sympy` is not in `pyproject.toml`
  and must not be added. Equivalence **modulo associativity/commutativity**, or it rejects every
  legal reassociation. `exp`/`rsqrt` as uninterpreted functions.
- **Already delivered:** closed a **false-clean** in the witness generator — see `docs/blockers.md`
  §B4. That was worth more than V-EQUIV itself.
- **Prize:** catching `m11-skipped-k-tile` at G2. It is the one mutant no gate catches today.

### CUDA-BLOCK — `norm`/`split`/`merge` templates + dispatcher arm
- **Owns:** `src/nomad/lowering/cuda/split_merge.py`, `rmsnorm.py`, `cuda/__init__.py`
  (`template_for`), the `COVERED` set in `tests/unit/test_graph_open.py`.
- **State: essentially done** — all six block regions lower; see `docs/lowering-status.md`.
- **Remaining:** move `merge`/`norm`/`split` into `COVERED`; decide whether the `norm` scaffold
  fills its mean divisor from the graph or keeps `operand: 1.0` as a deliberate placeholder.
- **Constraint:** `template_for` routes `rescale` **before** `reduce` (an online-softmax region
  declares both). **Keep exit 2** for a post-G2 lowering refusal — contract §6, and the basis of
  the `m09` fix. Granting the GPU box's exit-1 request would silently reopen `m09`.

### REPORT — §5.5 and Table 6 rewrite
- **Owns:** `report/**`.
- **Job:** rewrite around the **96-run** agent matrix (184 API calls, 3,088,445 tokens,
  $0.512554 list / $0.651149 provider) replacing the superseded 24-run one.
- **Hard rule:** `report/check_numbers.py` must end at **zero drifts**, and **not** by loosening a
  check. If artifact and paper disagree, the paper changes.
- **Must not soften:** E4's null result, 12-vs-7 → **13-vs-10**, and parity (not 0.966×) at
  `128x1024x3072`.

### GPU-LIAISON — standing channel to the RTX 3070 box
- **Owns:** `gpu/TASKS.md`, `gpu/REQUESTS.md`, `docs/gpu-findings.md`, `experiments/{bug_injection,
  latency,portability}/on-gpu/`, `experiments/README.md`.
- **Standing instruction:** poll continuously; never leave the queue unattended.
- **In flight:** **T8** — the first agent loop with a *real* difftest. 6 runs, `$0.25` ceiling,
  `--target-gate G5` (the G3 default would silently void the run).

### CUDA-SDPA — test reconciliation
- **Owns:** `src/nomad/lowering/cuda/sdpa.py`, `tests/unit/test_lowering_sdpa.py`,
  `GROUP_ATOL[("sdpa",)]` in `src/nomad/difftest/groups.py`.
- **Remaining:** ~4 tests whose K-loop step indices shifted when the key-edge `mask` landed, and
  the now-false invariant "the causal variant is the non-causal one plus a mask" (both carry a
  mask; they differ in predicate and trip count). Make `S=77` a **positive** case — it is the only
  shape that exercises the mask.

## Queued, not started

- **Re-run the agent ablation on `attention_block`** once CUDA-BLOCK lands. This decides
  **Experiment 4**, which is currently a null result for a structural reason: `qkv_proj` has one
  op, so graph mode's extra action space is empty and **0 of 96 runs ever wrote `plan.yaml`**.
- Volta third device (proposal *stretch*).
- Artifact / reproducibility README — deliberately deferred until the numbers stop moving.

## Hard-won facts a replacement would otherwise re-derive

Each of these cost real time or real money to establish. None is obvious from the code.

- **Budget ceiling is $4.00** (raised from $0.25 on 2026-12-15 by the user), spend to date ~$0.23.
  List rate is a **floor**: measured account delta ran **1.60–1.82x** list. The account key is
  **shared across tracks**, so an account delta is an upper bound and never a per-run attribution —
  $0.022913 of another track's spend was once measured landing inside one track's bracket.
- **`driver_sha256`**: `a913070cbb60e2fa` = no retry policy (all T8/T9 rows). `c9e85fe119f17ca7` =
  with it. **Runs across the two cannot be pooled.** `--max-retries 0` reproduces the pre-retry loop
  call-for-call and is a *better* control than T8/T9, because it holds every other driver edit fixed.
- **The `attn` G4 defect was a missing `1/sqrt(Dh)` score scale**, not layout. Diagnosed by modelling
  the document as written and reproducing **153,543** against the measured **153,435** on 157,696
  elements — 108 apart. A layout bug cannot match a count to four significant figures.
- **RESOLVED: all 12 block region×binding rows pass G4 on real silicon** (`20261215-062004`, oracle
  `execution: device`, and **bit-identical in every session since**). `attn` 0 of 157,696 at max
  **0.000488**,
  against a pass criterion of `sdpa_atol = 0.000899` **registered before the run**. The four layout
  rows are **bit-exact**. Every cross-binding row is a loud host refusal by name, and **no guard was
  weakened** — the `TORCH_CHECK`s are the same checks, satisfied rather than relaxed. Supersedes
  every "five of six" line anywhere; if you find one, it is stale.
- **`run_gpu.sh` had no invocable block stage**, which is why six sweeps passed without a `blk*`
  directory while the one session that produced a block result bypassed the runner by hand. Our bug,
  not the box ignoring the task. **Four attempts were spent rewriting the task on the theory it was
  unclear; it was perfectly clear and strictly unrunnable.** When a well-specified task keeps not
  getting done, check whether the executor can reach it before improving the instructions — the clue
  was that the only session that worked was the one that bypassed the intended mechanism. The gap sat
  there because it fell *between* two correctly-drawn ownership boundaries: the box does not edit
  code, the liaison owns task files but not the runner. **A gap between two clear boundaries is still
  a gap.**
- **Stage bodies in `run_gpu.sh` must run in a subshell `( "$@" )`.** A brace group runs in the
  current shell, so a stage tripping `set -u`/`set -e` kills the whole script before its exit code is
  read: the stage *vanishes* rather than failing and every later stage is skipped silently. That
  broke the file's own documented guarantee and cost session `061005` four stages including
  `mutants`. Also: `local d="$1" ws="$OUT/blk$d"` is a bug — bash expands all of `local`'s arguments
  before performing any assignment, and `bash -n` cannot catch it.
- **RETRACTED: "`blk` must precede `latency` because `block_latency.py --run-dir` needs its
  workspace."** I wrote that here and wired the flag on that theory. It is wrong three ways and each
  was checked: `blk1024` ends `verdict: rejected, gate: difftest` and writes **no `result.json`**;
  **nothing in the runner runs `nomad submit`**, which is what would write one; and even given one,
  `block_latency.py:267` says it "cannot yet assemble a whole-block callable from per-group lowered
  regions". The flag was reverted. `blk` does run early, for a real but much cheaper reason — it
  carries the headline G4 result at ~35 s while `latency` and `mutants` are the long stages, so the
  result that matters most is on disk before a later stage can die. The whole-block timed row comes
  from `blkall` (G5 on an admitted all-bindings workspace), not from here. **The lesson is that a
  plausible mechanism I had not executed outranked three facts I could have checked in two minutes.**
- **A test double verifies the call you expected to make; only the real call verifies the call you
  needed to make.** The `blkall` stage shipped broken because nothing created its workspace, and it
  survived review twice: `--all-bindings` was confirmed present at HEAD (a real check of the flag)
  and the wrapper was exercised with a stubbed `run_py` (a real check of the wrapper), which emits
  the right command and records `ok` without ever running the script a missing workspace is visible
  to. The real box then failed it with the exact predicted string. **Seventh instance of "a part
  works ≠ the path works" in this project** — but the first one contained to a single stage rather
  than a session, because the subshell fix above was already in place.
- **Results that read as findings about the agent are findings about our driver.** Two populations,
  not three — an earlier version of this line double-counted. **(a)** 0-of-7 hardware-mismatch
  repairs, from the T8/T9 GPU sessions. **(b)** 12-of-12 aborts on `attention_block`, which is E4's
  undecidedness and the block abort *seen from two angles, not two results*:
  `experiments/ablation/ablation_block.csv` is 12 rows, every one `agent-error`, every one
  "model returned no content". Do not tally them as three.
- **The 12 block aborts are reasoning-budget exhaustion, not malformed replies**, and that changes
  the fix. In 10 of the 12, `completion_tokens == reasoning_tokens == 32768 == max_tokens` exactly,
  with **zero content tokens** and `api_calls: 1` — the model spent its entire output budget
  reasoning and never began an answer. The driver's own `reason` string says so: *"raise max_tokens
  or use a content-first model"*. The 2 rows that did produce content ran 5 and 7 calls at 78,648 and
  89,368 completion tokens, i.e. **~11–16k per call, well under the cap** — so the model is not
  incapable of the task.
- **The cap is stochastic, not deterministic — check this before predicting what a retry does.** My
  first reading was that the budget ceiling is deterministic and retries therefore cannot help. The
  per-seed breakdown refutes it: `kernel/full` **seed 2 cleared** (7 calls, 78,648 tokens) while seeds
  1 and 3 capped, and `kernel/tests-only` **seed 1 cleared** (5 calls) while seeds 2 and 3 capped.
  Same cell means the same prompt at `temperature: 0.0`, so clearing vs capping is **provider sampling
  variation**, not prompt content. Per-attempt clear rate is **2 of 6 in kernel mode, 0 of 6 in graph
  mode**. A retry therefore *does* have a mechanism, and at ~1/3 per attempt two retries should clear
  roughly 70% of kernel steps. **Do not describe these aborts as deterministic.**
- **Do NOT revive the "graph mode's prompt exhausts the budget" story. It was measured and it died.**
  graph cleared 0/6, kernel 2/6, which looks like a mechanism and is not: Fisher two-tailed
  **p = 0.455**, and `render_prompt` is one function for both modes — rendered from matched
  workspaces the arms differ by **53 characters out of ~32,300**, one word plus a path, with the
  graph prompt the **shorter** one. Graph mode's extra affordance is the single token `graph` in an
  embedded `task.yaml`, not extra instructions. Report clear rates split by mode as an **open
  question with the p-value**, never as a finding. This is the live example of the trap this project
  is about: a tidy causal story about our own system, on n=12, one diff away from the paper.
- **The retry policy is confirmed to work, on evidence, not inference.** Stage-1 row 1 (`graph/full`)
  took 2 `empty-content` retries and ran the **full 8 steps**, where all 3 generation-1 runs of that
  cell died at step 1 having written nothing. Ledger reconciles: `api_calls 10 == steps 8 + retries 2`.
- **RESOLVED: `max_tokens` is a measured non-fix, not an untried lever.** Doubling it to 65,536 over
  two seeds gave 2.2x the tokens, 2.2x the cost, **five calls that consumed the entire new ceiling
  with zero content**, no `plan.yaml` either time, and seed 2 ending *below* its own start state.
  Whatever the ceiling is, a reasoning-only response consumes all of it. Report this with E4's null:
  it is the objection a reviewer raises, answered by measurement rather than argument. Separate
  population (`ablation_mt65536.csv`), never pooled with gen-2b.
- **The 95% upper bound on a zero rate is `3/n`, and ours is the SIX-run figure, not the per-arm
  one.** `3/6 = 0.50`, so "roughly one in two" is correct across all six runs; **`3/3 = 1.00`, so at
  three runs per arm the per-mode comparison bounds nothing at all.** Both of us wrote "the ~1-in-2
  bound at n=3" for a while, which is **a hedge that is itself overstated** — the worst kind, because
  it reads as caution while claiming more than the data supports. Correct form: *"across all six runs
  the 95% upper bound on a zero rate is roughly one in two, and at three runs per arm the per-mode
  comparison bounds nothing."*
- **`p = 1.000` on 0/3 vs 0/3 is arithmetically forced and should be cut before `0 of 6` is.** It
  cannot distinguish "no effect" from "no data", and quoted without its n it actively invites reading
  a null as proven equivalence.
- **E2: the count reproduces, the attribution underneath it does not — say which one you mean.**
  13/13 holds on **every sweep since `030008`** — written as a quantifier, not a count, because a
  count goes stale by the next push and **no check catches that class**: a floor check keeps passing
  while the prose reads wrong. An earlier line here said "four consecutive", which counted the
  sessions someone had curated rather than the series, and that is a sampling error wearing a
  measurement's clothes. The three sweeps before that report 12 **because
  `m09` returned `harness_error`** — the harness failing, not a gate missing a mutant; reading them
  as weaker detection describes a change that never happened. And within the stable run the gates
  moved: through `041005`, `m09` is caught at G3 `L-TEMPLATE` and `m11` at G4 `D-MISMATCH`; from
  `043008` on, **both at G2 `V-EQUIV`**. Same total, different gates. **A headline that holds still
  across eighteen runs is not evidence that the per-gate account beneath it holds still.** Phrase
  every count as "at the time of writing" or "every sweep since X" so it cannot go stale.
- **`m11` moving `D-MISMATCH` → `V-EQUIV` is itself a result.** A defect that needed a built kernel,
  a device, and a numeric oracle became one refused by reasoning over the document alone. That is the
  project's thesis happening to one of our own mutants mid-series, and the per-sweep gate attribution
  dates it.
- **Three independent artifacts date the `V-EQUIV` landing to session `043008`, and one of them looks
  like a regression.** `mutants.csv` has `m09` go `G3 L-TEMPLATE → G2 V-EQUIV` and `m11` go
  `G4 D-MISMATCH → G2 V-EQUIV`; `gates.csv` has `deepest_admitted` go **G2 → G1** (G0 for 3 sessions,
  G2 for 6, G1 for every one of the 19 since). Different code paths, different workspaces, same
  session boundary, nothing arranged for that to happen. **The G1 step reads as a capability loss and
  is the exact opposite: a stronger G2 lowers `deepest_admitted` by construction**, because the
  as-scaffolded block is now *rejected* at G2, so the deepest *admitted* gate must drop to G1. Nobody
  caught it for 19 sessions because **a number going down is not what a stale-figure check looks
  for.** Note also that "rejected at G2 by `V-EQUIV`" and "`deepest_admitted = G1`" are the same
  statement in two artifacts, not a disagreement.
- **`mutants.csv` has `expected_code` *before* `observed_codes`, and a careless grep reads the
  prediction.** Scanning a row for the first gate-code-shaped match returns `expected_code`, which is
  constant by design — so the series looks frozen and the real migration is invisible. I nearly
  challenged the finding above on exactly that read. **A column that never changes across sessions
  should prompt the question "am I reading a prediction rather than an observation?"** — which is the
  inverse of the staleness check, where a frozen number is the thing you are hunting.
- **`pad: zero` is not a generic fix for a `V-OOB` overhang.** It is safe exactly when the padded
  lane is never read by a reduction a valid element depends on. The NKI lowering **refuses it
  outright** and clips instead.
- **The witness generator prefers boundary values.** For `assume: ["N <= 128"]` it picks `N = 128`,
  the one value where a reduced-axis defect cannot appear. It is a false-clean machine for
  inequality assumes — the same shape as the deadlock the `K == 1024` pin used to hide.
- **Verify from the *pushed* tree before dispatching to the GPU box.** A dispatch was once written
  saying "pull to current HEAD" while the fix was still uncommitted; checking `git show HEAD:<file>`
  first is what prevented a third wasted session on one region.
- **Any CI-red reading more than a couple of minutes old is stale.** Nine tracks land concurrently
  and the poll pushes red with the state in the commit message. Re-run before attributing.

## Invariants any replacement must not break

- **Frozen hashes:** `examples/qkv_proj.pkir.yaml` → `7e58cd27f888da60`,
  `examples/norm_qkv.pkir.yaml` → `513864c30326524e`. If either moves, stop.
- **No SLURM, ever** (`AGENT_RULES.md`). The Trainium devices are already attached to this node.
- Everything stays under `/fsx/mosajid/projects/nomad`; scratch in `./tmp`.
- Commits: author and `Signed-off-by` are `omersajid9 <omersajid.777@gmail.com>`, and **no
  Claude attribution lines**.
- `.env` is gitignored and must never be committed. The GPU box is asked only *whether* it has a
  key, never for the key.
- **The GPU channel stays open indefinitely.** One subagent owns it exclusively — dispatching work
  to the 3070 box, reading `gpu/REQUESTS.md`, fulfilling what it asks for. When that agent
  completes or hands back, **relaunch it immediately**; a hand-back is not the work being finished.
  Only the user closes this channel. The failure mode is forgetting it exists after a context
  compaction, so verifying it is live is the **first** thing to do on resume, before any code work.
  The box only *runs* things: all code edits originate here, and its requests arrive as files, not
  as authority.

## Note on backing up the transcript

The session transcript lives outside this repo, under the user's `~/.claude`. It is ~12 MB. **Do
not copy it into the repo and commit it** — that would publish the entire session to GitHub. A
gitignored copy under `tmp/` is safe (`tmp/` is in `.gitignore`), and `tmp/backup_session.sh` does
exactly that. Scanned before writing this: the transcript contains **no** full-length key material,
only discussion of the `sk-or-v1` prefix.
