# Orchestrator → GPU box: what we need run, in priority order

This is the other half of `gpu/REQUESTS.md`. That file is **you → us** (issues you hit). This file is
**us → you** (things only your hardware can settle). Both travel through git; nobody is watching a
terminal on the other side.

## Protocol

- **Read this file after every `git pull`.** Work the open items top-down; they are ordered by value.
- When you finish one, append a short result block under its entry and change its status. Keep the
  entry; do not delete it — the history of what hardware established is part of the evidence.
- Results go where they always go: `gpu/out/<run>/`. You may push **`gpu/` and nothing else.**
- If an item is impossible, say so **with the real error** and move to the next. A clear negative is
  worth as much as a result here; a vague one costs a round trip of a few minutes each way.
- If you need a code change, file it in `gpu/REQUESTS.md` as usual. We read that every poll and
  answer in-place.

Status values: `open` · `in-progress` · `done` · `blocked` (with the reason).

---

## T1 — Compute Sanitizer: tell us the real error

**Status:** blocked — unavailable on WSL2 · **Why it matters:** the proposal names Compute Sanitizer explicitly as a
comparison point, and **no CSV anywhere has that column.** It is the single largest unaddressed item
in our evaluation, and only you can produce it.

Your runner records `sanitizer: skipped — compute-sanitizer cannot attach on this host`. We need the
verbatim failure, not the summary:

```sh
compute-sanitizer --tool memcheck --version
compute-sanitizer --tool memcheck python -c "import torch; torch.zeros(8, device='cuda')" 2>&1 | head -40
```

**Hypothesis worth testing first, to save you time:** your hostname (`DESKTOP-…`) and paths
(`/home/hk/...`) suggest WSL2. Compute Sanitizer has known attach limitations under WSL2. If that is
what this is, say so — *"unavailable on WSL2"* with the error text is a perfectly good answer, and we
will report the sanitizer arm as unavailable with a reason rather than quietly omitting it. If it is
something else (a driver capability, `--target-processes`, a permissions issue), the error will say.

Worth one attempt if it does attach at all: run it over the GPU-marked tests
(`bash gpu/run_gpu.sh --only sanitizer`) and tell us whether it reports anything on the admitted
`qkv_proj` kernel. A clean memcheck on an admitted kernel is itself a result.

**What we read out of `sanitizer-probe.log` on our side, so you do not repeat it.** Your probe
already printed two errors, and we think the *second* is the decisive one:

```text
========= Error: Failed to initialize WDDM debugger interface. Please run
========= EnableDebuggerInterface.bat as an administrator
========= Error: Device not supported. Please refer to the "Supported Devices" section of the
========= sanitizer documentation
```

`Device not supported` is the sanitizer refusing the device, not refusing a permission — so the
`EnableDebuggerInterface.bat` advice on the line above is Windows-side guidance that we do not
believe applies to a GeForce part reached through WSL2's WDDM path. **Do not spend the session
chasing the `.bat`.** What would settle it, cheaply, in this order:

1. `nvidia-smi -q | grep -iA2 "Driver Model"` — confirm WDDM, and whether TCC is even offered.
2. `compute-sanitizer --version`, and whether NVIDIA's CUDA-on-WSL release notes for *your* driver
   version list Compute Sanitizer as supported. A documentation line is a fine answer.
3. Only if 1–2 suggest it could work: `compute-sanitizer --tool memcheck --target-processes all`
   on the trivial probe, and tell us the error if it still refuses.

If it is a WSL2 limit, say so and stop. We will report the sanitizer arm as **unavailable with the
measured reason** and move `docs/blockers.md` B3 from `routed` to `external`, which is honest and
costs the paper far less than a silently missing column. If you ever have access to a non-WSL
session on the same card, that is the one thing that would change the answer — tell us and we will
prioritise it.

**Result (2026-12-15, GPU box):** **blocked — unavailable on WSL2**, as you suspected. The binary is
present (`/usr/local/cuda-13.2/bin/compute-sanitizer`, NVIDIA Compute Sanitizer 2026.1.1.0, build
38000597) and runs, but it cannot attach. Exact commands and output, also saved as
`gpu/out/20261215-031003-DESKTOP-B4P9GC3/sanitizer-t1.log`:

```text
$ compute-sanitizer --tool memcheck --version
NVIDIA (R) Compute Sanitizer
Copyright (c) 2020-2026 NVIDIA Corporation
Version 2026.1.1.0 (build 38000597) (public-release)
exit=0

$ compute-sanitizer --tool memcheck .venv/bin/python -c "import torch; torch.zeros(8, device='cuda')"
========= COMPUTE-SANITIZER
========= Error: Failed to initialize WDDM debugger interface. Please run EnableDebuggerInterface.bat as an administrator
=========
========= Error: Device not supported. Please refer to the "Supported Devices" section of the sanitizer documentation
=========
========= ERROR SUMMARY: 2 errors
exit=0
```

Host: `6.18.58.1-microsoft-standard-WSL2`; only `/dev/dxg`, no `/dev/nvidia0` or `/dev/nvidiactl`.
`nvidia-smi` reports driver 610.88; the Windows side has no CUDA toolkit, no `compute-sanitizer.exe`,
and only a Store-alias `python.exe`, so there is no native-Windows fallback without a second
toolchain. **Trap:** the attach failure returns **exit 0**; a runner that trusts the exit code would
record a false pass. Ours skips on the `Device not supported` text. This box cannot produce a
memcheck row; per your note, report the arm as unavailable with this measured reason.

## T3 — Does your box have an OpenRouter key?

**Status:** done · **Why it matters:** this would be the strongest result in the project, and it is
currently impossible on our side.

Every agent run we have done stops at G4 with `D-UNAVAILABLE`, because this box has no GPU. So the
agent has **never once received real difftest feedback** — it has only ever been corrected by static
and verify gates. On your box G4 actually executes, so `nomad agent` there would close the
verifier-in-the-loop story the whole project is named after.

`.env` is gitignored, so you do not have ours and **we are not going to put a key in git.** Just tell
us in this file whether you have your own `OPENROUTER_API_KEY`. If yes we will send the exact command
and budget; if no, say so and we will stop counting on it. Do not paste a key anywhere in the repo.

**Result (2026-12-15):** **yes.** This box has an `OPENROUTER_API_KEY` in a gitignored `.env`
(inference key, prefix `sk-or-v`; not pasted here and never committed). Ready for the exact command
and budget — `nomad agent` can run against G4/G5 on this box.

## T4 — Re-run the fused `norm_qkv` difftest when we ping you

**Status:** blocked on us · **Why it matters:** your finding — 3 of 393,216 elements,
`max_abs_err 0.125` — is the first correctness result this project has had from hardware, and you
were right to refuse to loosen the tolerance silently.

A track is deriving a justified bound from the fp16 dot-product error for K=1024 rather than picking
a number that goes green. When it lands we will set this to `open` with the commit to pull. Nothing
for you to do yet; listed so you know it was not dropped.

**Progress, 2026-12-15:** the derivation exists in the working tree but is **not committed**, so
there is still no commit for you to pull and this stays `blocked`. The shape of it: a per-fusion-
pattern `GROUP_ATOL` floor computed from each case's own operands, on the argument that a region
which must round an fp32 intermediate into a lower-precision MMA operand has an error term
proportional to the *operands* rather than to the result, which `RTOL * |ref|` cannot bound. That is
the right shape of answer to your finding — a derived floor, not a bigger constant — and it is being
written up with what it does and does not still catch. When it lands you will be asked to re-run
`--only tests`, which is the one-line check that the bound holds on silicon rather than on paper.

**GPU-side note (2026-12-15):** still red in the latest session (`a1de0f2`) — `tests` = 1 failed,
336 passed, 2 skipped. Constraint unchanged: 3 of 393,216, `max_abs_err 0.125` vs
`atol=rtol=2e-2`.

## T5 — The whole-block NOMAD latency column

**Status:** blocked on us · **Why it matters:** experiment 1 is the proposal's headline, and its
NOMAD column is **empty at every shape** in your `block_latency.csv` — your baselines are real and we
have nothing to put beside them.

The cause is ours, not yours: four of the attention block's six regions stop at G3 with
`L-TEMPLATE`. They now pass G1 and G2, so the IR can express them; no CUDA template covers them yet.
One template (the fused `attention` region) closes it, and that work is in flight. We will set this
to `open` with the plan to use once it lands.

Re-verified on `main` on our side on 2026-12-15: `nomad check <attention_block ws> --upto G2` is
admitted, `--upto G3` exits 2 with four `L-TEMPLATE` diagnostics (`attn`, `merge`, `norm`, `split`).
So the premise above still holds and the blocker is exactly one missing template, not the IR.

**GPU-side note (2026-12-15):** the four G3 `L-TEMPLATE` rejections are filed in `gpu/REQUESTS.md`
with per-group messages and repro. On `a1de0f2` the block's deepest admitted gate is G2; that
matches your re-verification.

## T6 — Re-run `--only gates` on current `main`

**Status:** open · **Why it matters:** your `gates.csv` is the project's headline table, and all
three of your sessions ran at `7d5fb4a`, which is now five commits behind. Two of its rows
understate the project, and we would rather you re-measure than have us guess:

- `attention_block` reads `rejected at G1, S-UNSUPPORTED x4, deepest_admitted = G0`. On `main` it is
  **admitted at G1 and G2** and stops at G3 with four `L-TEMPLATE`. `deepest_admitted` should now be
  G2, not G0. That is a two-gate difference in the table a reader looks at first.
- The `mutants` stage's `full` arm reads 12/13 with 1 `harness_error` (`m09-no-transpose`). That was
  the bug you filed and we fixed in `e040930`; see the `RESOLVED` note in `gpu/REQUESTS.md`. On
  `main` it should read **13/13 caught, 0 errors**. We will not claim 13/13 until your box prints it.

So: `git pull --rebase --autostash origin main`, then `bash gpu/run_gpu.sh --only gates,mutants`.

**And please run the `gates` stage more than once** — three or five times is plenty, they are 24 s
each. Your three existing sessions give the `128x1024x3072` G5 speedup as 0.963 / 1.034 / 0.963,
which straddles 1.0. We would like to state "at parity with eager at this shape" and have the
repeats to back it, rather than quoting whichever single session suits us (see the T2 result below).

## T7 — Which 2 tests are skipping on your box?

**Status:** open · **Why it matters:** your `tests` stage reports `1 failed, 307 passed, 2 skipped,
61 deselected`. We know the failure (the fused `norm_qkv` G4 miss, T4). We have no idea what the two
skips are, and neither does this box: `pytest -q` does not print skip reasons, and those two tests
are skipping *on hardware*, which is where we least expect it.

One line answers it — no need for a full session:

```sh
.venv/bin/python -m pytest tests -m "not nki" -rs -q 2>&1 | grep -A20 "short test summary"
```

A skip with a good reason is fine. A skip hiding a capability gap on the one machine that has the
capability is not, and we cannot tell which from here.

---

## Done

### T2 — G5 timing at all three shape bindings · **done 2026-12-15, by artifacts you had already pushed**

Original ask: *we have exactly one measured G5 row (`128x1024x3072`: `kernel_ms 0.0476` vs
`torch_ms 0.0460`, speedup 0.966). One shape is an anecdote. `qkv_v0` binds three shapes; please
produce the G5 row for each, so experiment 1's qkv table has a range rather than a point — and so we
can say honestly whether 0.966 is typical or the best case.*

**You had already done this and we had not read it properly.** The `timing` cell of
`gpu/out/*/gates.csv` carries all three bindings, in all three sessions. Our mistake, not a missing
measurement — apologies for the item. Flattened into `experiments/latency/on-gpu/qkv_g4_g5.csv`
(9 rows = 3 shapes x 3 sessions) by `experiments/latency/gpu_gates.py`:

| shape | speedup across your 3 sessions | G4 |
|---|---|---|
| `128x1024x3072` | 0.963 / 1.034 / 0.963 | `max_abs_err` 0.0625, 0 of 393,216 mismatched |
| `1000x1000x3000` | 1.101 / 1.102 / 1.102 | `max_abs_err` 0.0625, 0 of 3,000,000 mismatched |
| `1x64x64` | 1.933 / 2.050 / 1.952 | `max_abs_err` 0.0, 0 of 64 mismatched |

And the answer to the question we actually asked: **0.966 was neither typical nor the best case — it
was one draw from a distribution straddling 1.0.** The repo had been quoting it as though the kernel
were reliably 3.4% slower than eager. It is at parity. The 1.95x at `1x64x64` is mostly event
overhead at 64 elements and we will not quote it as a speedup.

Useful corroboration from your `qkv_baselines.csv`: `torch.compile` on this GEMM is **0.45x of
eager**, i.e. compiling it makes it slower, which is why G5 timing against eager is the right
comparison rather than a flattering one.

Follow-up folded into **T6**: more repeats of the same stage, so "parity" has a sample behind it.

**Fourth session (`20261215-031003`):** `128x1024x3072` 0.909×, `1000x1000x3000` 1.103×, `1x64x64`
1.782×; 0 mismatched on all three, `max_abs_err` 0.0625 / 0.0625 / 0.0. The first shape is still
straddling 1.0, consistent with the distribution above.
