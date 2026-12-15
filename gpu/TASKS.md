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

**Status:** open · **Why it matters:** the proposal names Compute Sanitizer explicitly as a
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

## T2 — G5 timing at all three shape bindings

**Status:** open · **Why it matters:** we have exactly one measured G5 row
(`128x1024x3072`: `kernel_ms 0.0476` vs `torch_ms 0.0460`, speedup 0.966). One shape is an anecdote.

`qkv_v0` binds three shapes. Please produce the G5 row for each, so experiment 1's qkv table has a
range rather than a point — and so we can say honestly whether 0.966 is typical or the best case. If
a binding cannot run, record which and why.

## T3 — Does your box have an OpenRouter key?

**Status:** open · **Why it matters:** this would be the strongest result in the project, and it is
currently impossible on our side.

Every agent run we have done stops at G4 with `D-UNAVAILABLE`, because this box has no GPU. So the
agent has **never once received real difftest feedback** — it has only ever been corrected by static
and verify gates. On your box G4 actually executes, so `nomad agent` there would close the
verifier-in-the-loop story the whole project is named after.

`.env` is gitignored, so you do not have ours and **we are not going to put a key in git.** Just tell
us in this file whether you have your own `OPENROUTER_API_KEY`. If yes we will send the exact command
and budget; if no, say so and we will stop counting on it. Do not paste a key anywhere in the repo.

## T4 — Re-run the fused `norm_qkv` difftest when we ping you

**Status:** blocked on us · **Why it matters:** your finding — 3 of 393,216 elements,
`max_abs_err 0.125` — is the first correctness result this project has had from hardware, and you
were right to refuse to loosen the tolerance silently.

A track is deriving a justified bound from the fp16 dot-product error for K=1024 rather than picking
a number that goes green. When it lands we will set this to `open` with the commit to pull. Nothing
for you to do yet; listed so you know it was not dropped.

## T5 — The whole-block NOMAD latency column

**Status:** blocked on us · **Why it matters:** experiment 1 is the proposal's headline, and its
NOMAD column is **empty at every shape** in your `block_latency.csv` — your baselines are real and we
have nothing to put beside them.

The cause is ours, not yours: four of the attention block's six regions stop at G3 with
`L-TEMPLATE`. They now pass G1 and G2, so the IR can express them; no CUDA template covers them yet.
One template (the fused `attention` region) closes it, and that work is in flight. We will set this
to `open` with the plan to use once it lands.

---

## Done

_(nothing yet — T1–T3 are the live ones)_
