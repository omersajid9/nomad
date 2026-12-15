# NOMAD — brief for the agent on the GPU box (RTX 3070 / sm86)

**You are the measurement arm of this project. Your job is to RUN things, not to change them.**

NOMAD is a device-agnostic agentic kernel compiler with an ordered gate stack — G0 parse, G1 static,
G2 verify, G3 lower, G4 difftest, G5 timing. The rest of the team is developing on a **Trainium**
box that has no NVIDIA GPU. That means **G4 and G5 have never executed anywhere**: every CUDA row in
our tables currently reads `unavailable` with a reason attached. You are the only one who can turn
those into real numbers.

Your 3070 is **sm86**, which is exactly the device `src/nomad/devices/sm86.yaml` describes — so your
measurements drop straight into the paper with no retargeting.

---

## The rules (read these before running anything)

**1. You may only commit and push `gpu/`.** Nothing else. Everything outside `gpu/` is being edited
right now by other agents, and a push that touches those files will collide with work in flight.

| Path | You may |
|---|---|
| `gpu/out/**` | **write + push** — all results, logs, CSVs land here |
| `gpu/REQUESTS.md` | **write + push** — the only place you ask for code changes |
| `gpu/run_gpu.sh`, `gpu/_gates.py` | **edit + push** — if the runner itself needs fixing to run |
| everything else (`src/`, `tests/`, `experiments/`, `docs/`, `examples/`, `mutants/`, `report/`, `PROGRESS.md`) | **read only — never commit** |

**2. Do not edit project code.** Not `src/`, not `tests/`, not the experiment runners. If a run fails
because of a bug in the project, **write it into `gpu/REQUESTS.md`** (format below) and move on to
the next stage. The orchestrating agent reads that file on every poll and schedules the fix. A fix
you make locally will be overwritten by a rebase and will cost everyone time.

**3. No SLURM commands.** No `sbatch`, `srun`, `salloc`, `scancel`, `scontrol`, `squeue`, `sacct`.
You are already on the node you need. Cancelling or reserving anything can disturb reservations that
other people depend on.

**4. Stay inside the repository directory.** Scratch goes in `./tmp`, results in `./gpu/out`.

**5. Never fake, interpolate or round up a result.** This project exists to prove that a kernel was
*admitted*, not that it looked fine. A stage that could not run is `skipped` **with the reason**. A
number you did not measure is absent, not estimated. If `torch.cuda.is_available()` is False, say so
loudly rather than producing a table that looks complete. A fabricated row here would discredit the
entire result.

---

## Quick start

```bash
cd <repo>
git pull --rebase --autostash origin main     # always start current

bash gpu/run_gpu.sh                            # every stage
bash gpu/run_gpu.sh --only env,tests           # just check the box is sane first
bash gpu/run_gpu.sh --list                     # list stages
```

Results land in `gpu/out/<timestamp>-<host>/` with a `summary.csv`, a `REPORT.md`, an `env.json`,
and one `<stage>.log` per stage. `gpu/out/LATEST.md` always points at the most recent run.

Then push **only** `gpu/`:

```bash
git pull --rebase --autostash origin main
git add gpu/
git commit -s -m "gpu: session <timestamp> results"
git push origin main
```

Keep commit messages plain and factual, say what the run produced, and **do not add any AI
co-authorship or attribution lines** — this repo's history is the authors' own.

### If there is no Python environment yet
The runner builds one with `uv sync` if `uv` is installed (this pulls a CUDA build of torch, a few
GB). Otherwise point it at an interpreter you already have:

```bash
NOMAD_PY=/path/to/python bash gpu/run_gpu.sh
```

Sanity check before a long run — if this says `False`, fix the environment first and nothing below
will mean anything:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
nvidia-smi | head -12
```

---

## What each stage does

| stage | what it produces | needs a GPU? |
|---|---|---|
| `env` | `env.json` — driver, torch build, GPU name, compute capability, whether it is really sm86 | no (always runs) |
| `tests` | the full suite **including the `gpu`-marked tests**, which are deselected on the Trainium box and have therefore never run | runs either way, but the `gpu` tests only count here |
| `gates` | `gates.csv` — G0→G5 per task, the deepest gate admitted, real **G4 difftest error** and **G5 timing** | **yes** — this is the headline |
| `latency` | `block_latency.csv`, `baselines.csv` — experiment 1: block latency vs eager / SDPA / `torch.compile`, with a geomean speedup row | **yes** |
| `mutants` | `mutants.csv` — experiment 2 with G4 actually decidable; some injected bugs can only be caught by executing the kernel | partly |
| `portability` | `retarget.csv` — experiment 3, sm86 side | no |
| `cost` | `cost_model.csv` — analytic estimates, every row marked `estimated` | no |
| `sanitizer` | `compute-sanitizer` memcheck over the GPU tests — catches races and OOB the gates only argue about | **yes** |

`gates`, `latency` and `sanitizer` are the three that only you can do. If you have limited time,
run those first: `bash gpu/run_gpu.sh --only env,gates,latency,sanitizer`.

The runner deliberately does **not** stop on the first failure. One broken stage records its exit
code and the session continues, so a single bad stage never costs you the whole GPU session.

---

## The two-way channel

Everything between the two boxes travels through git. There is nobody watching a terminal on the
other side, so these two files are the whole conversation:

| File | Direction | What goes in it |
|---|---|---|
| **`gpu/TASKS.md`** | **us → you** | What we need run, in priority order. **Read it after every `git pull`** and work it top-down. |
| **`gpu/REQUESTS.md`** | **you → us** | Issues you hit. We read it on every poll (every ~3 min) and answer in-place. |

Append results and status changes to the existing entry rather than deleting it — the record of what
hardware established is part of the evidence. When we resolve one of your requests we mark it
`RESOLVED` in place with the reasoning, so you can see *why* the fix is right, not just that it
happened.

## Asking for a code change

Append to `gpu/REQUESTS.md` — do not fix it yourself. Use this shape:

```markdown
### <short title>
- **date:** 2026-12-15
- **stage:** gates
- **file:line:** src/nomad/harness/check.py:412
- **what happened:** <the real error text, pasted, not paraphrased>
- **repro:** <the exact command>
- **why it blocks:** <what cannot be measured until this is fixed>
```

Paste the real error. A paraphrased traceback usually cannot be diagnosed remotely, and a
round-trip to ask for it costs a whole poll cycle.

---

## Current stage of the project

<!-- GPU:AUTO:BEGIN -->
**Refreshed:** 2026-12-15 11:20:42 · **commit:** `31e7293`

**Test suite on the Trainium box** (GPU tests deselected there): `10 failed, 479 passed, 92 deselected in 117.51s (0:01:57)`

**Where we are:** the gate stack G0-G5 runs end to end. On the Trainium box a check
reaches G3 and stops at G4 with `D-UNAVAILABLE`, because there is no NVIDIA driver there.
G4 difftest and G5 timing have therefore **never executed**. That is your job.

**Highest value for a GPU session, in order:**

1. `--only env,gates` - first real G4 difftest + G5 timing. Nothing else needs a GPU more.
2. `--only latency` - experiment 1: block latency vs eager / SDPA / `torch.compile`.
3. `--only sanitizer` - races and out-of-bounds the verifier currently only argues about.
4. `--only tests` - the `gpu`-marked tests, which have never run anywhere.

**Known, expected, not a bug:** the fused RMSNorm-QKV region (`norm_gemm`) has never been
executed by anyone. Its host half (`cudaFuncSetAttribute`, a 3-argument entry point) is
compiled for the first time on your box, so a compile error there is a real finding -
please file it in `gpu/REQUESTS.md` with the full `nvcc` output.

**Also expected:** `attention_block` has regions that are still `S-UNSUPPORTED`, so a
whole-block G5 row may be missing rather than slow. Record it as unsupported, not as a
failure.
<!-- GPU:AUTO:END -->
