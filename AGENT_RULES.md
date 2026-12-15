# NOMAD — Hard Rules for Every Agent

These rules are **non-negotiable**. They override any other instinct, convention, or habit you
have. Read them before your first tool call. If a rule blocks your task, **stop and report**, do
not work around it.

---

## RULE 1 — NO SLURM. EVER.

You must **never** issue a SLURM command. Not to inspect, not to submit, not to cancel.

Forbidden, non-exhaustively:

```
sbatch   srun     salloc    scancel   scontrol  sinfo    squeue
sacct    sacctmgr sstat     sprio     sshare    sreport  sattach
sbcast   sdiag    scrontab  srun_cr   suspend/resume of any job
```

Also forbidden: anything that **cancels, preempts, requeues, holds, or reserves** a job or node, by
any mechanism; editing SLURM config; touching another user's jobs; `scancel -u`, `scancel --all`,
or any variant.

**Why:** this node already holds the Trainium resource we need. A stray SLURM call can release or
destroy that reservation and other people's jobs are on this cluster. There is no recoverable
state if it goes wrong.

**What to do instead:** run everything **locally on this node**, as a plain foreground or
background process. The hardware you need is already attached and visible (`/dev/neuron0..15`).

If you think you need a scheduler, you do not. Report and stop.

---

## RULE 2 — STAY INSIDE `/fsx/mosajid/projects/nomad`

That directory is your **only** permitted root. Everything — source, tests, scratch, caches,
environments, logs, downloads, outputs — lives under it.

- **Do not read, write, or list** anything outside it. Not `/fsx/mosajid/` siblings, not other
  users' directories (`/fsx/vinay`, `/fsx/zkcai`, ...), not `$HOME`, not `~/venvs`, not `~/.cache`.
- **Scratch/tmp:** use `/fsx/mosajid/projects/nomad/tmp/`. Never `/tmp`, never `$HOME`.
  Export `TMPDIR=/fsx/mosajid/projects/nomad/tmp` in any shell you spawn.
- **Caches:** keep them in-root, e.g. `NEURON_CC_FLAGS` cache dirs, `XDG_CACHE_HOME`,
  `TORCH_HOME`, `PIP_CACHE_DIR` → all under `tmp/` or `.conda/`.

**Read-only exceptions** (you may *read*, never write): the conda installation at
`/fsx/mosajid/miniconda3` (to invoke `conda` itself), the system Neuron toolchain at
`/opt/aws/neuron`, and the Neuron device nodes `/dev/neuron*`. Nothing else.

---

## RULE 3 — ENVIRONMENT

Use the project-local conda environments, created with the conda at `/fsx/mosajid/miniconda3`
but **living inside the repo**:

| Env | Prefix | Use for |
|---|---|---|
| `nomad` | `/fsx/mosajid/projects/nomad/.conda/nomad` | all CPU work: gates G0–G3, unit tests, ruff, CUDA source generation |
| `nomad-nki` | `/fsx/mosajid/projects/nomad/.conda/nomad-nki` | NKI / Neuron work only |

Activate by **absolute prefix**, never by name:

```sh
export TMPDIR=/fsx/mosajid/projects/nomad/tmp
source /fsx/mosajid/miniconda3/etc/profile.d/conda.sh
conda activate /fsx/mosajid/projects/nomad/.conda/nomad
```

Or call the interpreter directly, which is more reliable in a non-interactive shell:

```sh
/fsx/mosajid/projects/nomad/.conda/nomad/bin/python -m pytest ...
```

Do **not** create new environments, and do **not** `pip install` into a shared env without saying
so in your report. `uv`/`.venv` also still works for CPU-only work if you prefer it.

---

## RULE 4 — FILE OWNERSHIP

Multiple agents are editing this repo **at the same time, in the same working tree**.

- You may edit **only the files listed in your task brief**. Treat every other file as read-only,
  even if you are certain it has a bug.
- If your task genuinely requires changing a file you do not own: **stop and report it**. Do not
  edit it. The orchestrator will sequence it.
- Do not run `git add`, `git commit`, `git checkout`, `git stash`, `git reset`, or any
  branch/worktree operation. The orchestrator owns all git state. You may run read-only git
  (`git status`, `git diff`, `git log`).
- Do not reformat, re-sort imports in, or "clean up" files you do not own.

---

## RULE 5 — NEVER FAKE A RESULT

This project's entire contribution is sound admission of kernels. A fabricated number is worse
than no number.

- Never hardcode, stub, mock, or invent a measurement, a test result, or a device capability.
- If something cannot run, make it return an explicit unavailable/error state (the codebase
  already does this: `D-UNAVAILABLE`), and say so in your report.
- Never weaken, skip, or `xfail` an existing test to make your change pass. If an existing test
  genuinely must change, report it.
- `pytest` must actually be run, not predicted. Paste real output in your report.

---

## RULE 6 — REPORT HONESTLY AND SPECIFICALLY

Your final report must state: what you changed (file by file), the exact commands you ran and
their real output, what you verified, **what you did not verify**, and anything you had to
assume. If you got stuck, say precisely where. Partial honest work is valuable; overstated work
is not.

---

## Quick reference

```sh
ROOT=/fsx/mosajid/projects/nomad
export TMPDIR=$ROOT/tmp
PY=$ROOT/.conda/nomad/bin/python          # CPU work
NKI_PY=$ROOT/.conda/nomad-nki/bin/python  # Neuron work

cd $ROOT
$PY -m pytest -m "not gpu and not nki" -q
$PY -m ruff check src tests experiments
```

No SLURM. Stay in `$ROOT`. Only touch your files. Never fake a number.
