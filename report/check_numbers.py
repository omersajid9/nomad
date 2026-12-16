#!/usr/bin/env python3
"""Re-derive every artifact-backed number in report/main.tex and fail loudly on drift.

The paper's whole argument is that a number must trace to an artifact. This script is how that
claim is kept true while the other tracks keep landing code: it reads the experiment CSVs and the
DeviceSpec YAMLs, recomputes each figure the paper quotes, and compares it to the value restated
here beside the table it appears in.

TWO COPIES OF EVERY TABLE EXIST.
  ``experiments/<exp>/*.csv``  the curated, committed copy -- what a reader of the repo sees.
  ``results/<exp>/*.csv``      the raw output of the most recent runner invocation.
``experiments/README.md`` §5 says the first is produced by copying the second. They can therefore
disagree, and on 2026-12-15 they did, in both directions at different times. This script checks
BOTH and reports the divergence, because silently preferring whichever one agrees with the paper is
exactly the failure mode the paper is about.
Curation also RENAMES two of them -- the runner writes one ``ablation.csv`` per output directory --
so the second copy is not always at the same relative path. ``_RESULTS_PATH_MAP`` carries those two
and ``_NO_RESULTS_COUNTERPART`` the three tables that genuinely have one copy on this host. Until
2026-12-15 neither existed, and both halves of this design were therefore inert for five tables:
``--source results`` aborted on a missing artifact, and the divergence report -- which looks only
at the same relative path -- found nothing there, took its ``continue``, and said nothing. A
comparison that cannot fail is worse than no comparison, because it reads as a passing one.

A THIRD KIND OF TABLE HAS NO SECOND COPY: ``experiments/*/on-gpu/*.csv``, curated from the GPU
box's sessions (``experiments/README.md`` §5.1). Those are read through ``_on_gpu`` and ignore
``--source``, because the one thing §5.1 forbids is overwriting a GPU-less table with a GPU one or
the reverse: the two answer the same question on different hardware and, for E2, their
*disagreement* is the paper's result. Likewise ``experiments/trn2_device/`` carries the on-silicon
Trainium run and ``experiments/ablation/ablation_config.csv`` the no-model configuration arm.

A FOURTH KIND IS NOT A TABLE AT ALL: two GPU sessions the paper cites have not been curated into
``experiments/`` yet, so they are read out of ``gpu/out/<session-id>/`` directly, pinned by full
session id in ``_SESSION_DIRS`` (see the note there). For the 6-run agent session this goes down to
each run's raw ``log.jsonl``, and that is not incidental. The session's summary CSV describes the
*post-run probe ladder*; §5.5's claims are about what the loop saw *while it was running*, and the
two give different answers -- 8 ``D-MISMATCH`` checks in the logs, of which 3 are the harness's own
probe and only 5 were ever visible to the agent, and a per-code reading of the CSV suggests the
agent repaired a binding when per-binding it repaired none. Checking the summary would have
confirmed a claim the logs refute, so these checks read the logs.

WHERE A CHECK IS ROUNDED, THAT IS DELIBERATE. The GPU track appends sessions to its curated tables
as the box runs, so a check pinned to five decimal places would fire on a fresh session rather than
on a changed claim. Checks over those tables therefore pin the precision the paper actually
states -- "1.10x", "both about 1.7x" -- plus the structural facts the prose rests on: that the
``128x1024x3072`` ratio straddles 1.0, and that its ``torch_ms`` values are bimodal with a gap.
If the physics behind the parity claim changes, those fire. If a session is appended, they do not.

It deliberately does **not** parse main.tex. A regex over LaTeX would be a second thing to trust;
the EXPECTED column below is the human-readable restatement of what the paper says, and keeping
the two in sync is a review step, not an automated one.

Run (stdlib only, no third-party imports)::

    python3 report/check_numbers.py                      # exits non-zero on any mismatch
    python3 report/check_numbers.py --show               # print every checked value
    python3 report/check_numbers.py --source results     # check the raw run instead

Numbers the paper quotes that this script CANNOT check are listed in ``UNCHECKABLE`` with the
command that produces them: they come from running a tool, not from a committed file.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Which tree the CSVs are read from. Set by --source; see the module docstring.
SOURCE = "experiments"

#: experiments/<exp>/<file> -> results/<exp>/<file>.
#: ``ablation/ablation_config.csv`` is deliberately absent: the E4 configuration arm exists only
#: under ``experiments/``, so there is nothing to compare it against. ``_ablation_editable`` reads
#: it directly and raises if it disappears.
_EXPERIMENT_FILES = {
    "bug_injection/summary.csv",
    "bug_injection/mutants.csv",
    "bug_injection/gate_delta.csv",
    # Measured directly on the trn2 host at a stated HEAD rather than produced by the mutant
    # runner, so it has no results/ counterpart and _divergence skips it. Declared here anyway so
    # the file is not invisible to a reader auditing which tables the paper reads.
    "bug_injection/m12_cross_device.csv",
    "portability/retarget_summary.csv",
    "latency/block_latency.csv",
    "latency/cost_model.csv",
    "ablation/ablation.csv",
    "ablation/ablation_summary.csv",
    "ablation/ablation_crosscheck.csv",
    "ablation/ablation_block.csv",
    # The second `attention_block` generation: one pinned start state, retry policy enabled. A THIRD
    # population again -- it is the clean one, and the only one where the agent had a real chance to
    # write `plan.yaml`, so Sec.5.5 quotes its 0 of 6 alongside generation 1's 0 of 12.
    "ablation/ablation_gen2b.csv",
    # The output-budget probe. A SEPARATE POPULATION from ablation.csv: different driver_sha256 and
    # max_tokens 65536 against the matrix's 32768, so its rows are never pooled with the 96.
    "ablation/ablation_mt65536.csv",
    # T10, the retry-policy control. A FOURTH population, and the first in this project to vary
    # exactly one knob on the agent loop: `max_retries` 0 vs 2, six seeds each, every other column
    # (cell, mode, gates, task, start, device, model, prompt_arm, driver_sha256, target_gate,
    # max_steps, max_tokens, start_sha256) identical across all 12 rows -- which is checked
    # mechanically by `_ablation_t10`, not asserted. A separate FILE rather than a column on
    # ablation.csv for the reason the two files above are separate: a shared file invites the
    # pooling that the differing driver_sha256 forbids.
    "ablation/ablation_t10.csv",
    # T10 re-gated through the full static stack, token-free. Separate from the 33-document
    # cross-check (ablation_crosscheck.csv) because T10 carries its own driver_sha256.
    "ablation/ablation_t10_crosscheck.csv",
}

#: GPU-session tables, which have no ``results/`` counterpart: the GPU box pushes to ``gpu/out/``
#: and ``experiments/README.md`` §5.1 curates them into ``experiments/*/on-gpu/``. They are read
#: through ``_on_gpu`` and are deliberately exempt from ``--source``: there is only one copy, and
#: overwriting a GPU-less table with a GPU one (or the reverse) is the thing §5.1 forbids.
_ON_GPU_FILES = {
    "bug_injection/on-gpu/summary.csv",
    "bug_injection/on-gpu/mutants.csv",
    "bug_injection/on-gpu/gate_delta.csv",
    "latency/on-gpu/qkv_g4_g5.csv",
    "latency/on-gpu/block_latency.csv",
    "latency/on-gpu/baselines.csv",
    "latency/on-gpu/qkv_baselines.csv",
    "latency/on-gpu/agent_g5.csv",
    "latency/on-gpu/compile_sessions.csv",
    "latency/on-gpu/block_g5.csv",
    "latency/on-gpu/block_g4.csv",
}


#: Committed GPU session directories that the paper cites *directly*, because the session has not
#: been curated into ``experiments/*/on-gpu/`` yet. They are pinned by full session id so that a
#: later session cannot silently substitute for the one the paper read; the ids are immutable once
#: pushed. Read through ``_session``/``_session_json``, exempt from ``--source`` for the same
#: reason ``_ON_GPU_FILES`` is. Curating either of these is strictly an improvement -- when it
#: happens, move the accessor to ``_on_gpu`` and the expectations do not change.
#: 20261215-041620 SUPERSEDES 20261215-034029: same experiment carried to 6 seeds per arm, with
#: seeds 1-3 being the earlier session's runs reused rather than re-spent. The later session
#: CONTAINS the earlier one, so they must never be pooled.
_SESSION_G4LOOP = "gpu/out/20261215-041620-DESKTOP-B4P9GC3"
#: Supersedes 20261215-050410 (five of six regions, `attn` wrong at D=1024 and crashing at D=256).
#: In THIS session both failures are repaired and every region passes its own binding at BOTH
#: declared bindings. The earlier ids are kept out of _SESSION_DIRS so the paper cannot cite a
#: weaker run by accident. Sec.5.4 reads blk1024 AND blk256: the whole point of the result is that
#: it holds at both, so a check reading one of them would not be checking the claim.
_SESSION_BLOCK_G4 = "gpu/out/20261215-062004-DESKTOP-B4P9GC3"
#: T10, the retry control. Its 12 runs are curated as `ablation/ablation_t10.csv`, but Sec.5.5's
#: diagnostic-locality argument reads two things the CSV cannot carry: the archived diagnostic
#: POINTERS, and the in-loop gate SEQUENCE (the CSV has a code tally, which cannot show an order and
#: therefore cannot show a regression). Note the layout differs from the other two: workspaces are
#: under `<arm>/agentws/`, not `agentws/`, because the session runs two arms.
_SESSION_T10 = "gpu/out/20261215-133708-DESKTOP-B4P9GC3"
_SESSION_DIRS = {_SESSION_G4LOOP, _SESSION_BLOCK_G4, _SESSION_T10}

#: First committed sweep in which the `full` arm reports 13 of 13. The three sweeps before it
#: report 12 because m09 came back `harness_error` -- a harness fault, not a missed mutant -- and
#: Sec.5.2 quotes them for exactly that reason. Read as a boundary, never as a window: sweeps
#: keep landing and _full_arm_sweep_reproducibility asserts a floor on the suffix, not a count.
_SWEEP_BOUNDARY = "20261215-030008"

#: The two mutants whose catching GATE moved inside the reproducing suffix (m09: G3 L-TEMPLATE to
#: G2 V-EQUIV; m11: G4 D-MISMATCH to G2 V-EQUIV). The 13-of-13 total is blind to both moves.
_SWEEP_MIGRATED = ("m09-no-transpose", "m11-skipped-k-tile")

#: The sweep in which V-EQUIV landed and both of the above migrated, together. Keyed on the session
#: id rather than on a position in the series, because the date is the claim Sec.5.2 makes: m11 is a
#: defect that needed a device difftest until this sweep and is refused statically from here on.
_SWEEP_MIGRATION = "20261215-043008"

#: The block G4 session in which `attn` still carried its arithmetic defect (one mismatched row).
#: Every later session is clean, and Sec.5.4's repair claim needs both halves to stay true.
_SESSION_BLOCK_G4_PRE_REPAIR = "20261215-050410-DESKTOP-B4P9GC3"

#: How many committed sessions measured eager-vs-``torch.compile`` on the same host and the same
#: three bindings. Sec.5.4 quotes a RANGE over all of them rather than one session's triple: a
#: single triple cannot answer "does 0.448 reproduce?", and the drift between sessions is itself
#: the measurement -- the real GEMM holds to ~22% while the 64-element binding swings 45%, which is
#: what shows the small one is timing launch overhead rather than arithmetic.
#:
#: ``_qkv_baselines_across_sessions`` GLOBS for these rather than listing ids, so a new session
#: cannot be silently excluded from a published range.
#:
#: This is a FLOOR, not an equality. It was an equality for two sessions' worth of history and
#: fired on both: correctly on the 13th, which pushed the GEMM's floor from 0.430 to 0.411 and made
#: the published range false, and pointlessly on the 14th, which landed inside every range and
#: changed nothing. Sessions arrive roughly every 15 minutes, so an equality costs a round trip per
#: session to re-stamp a figure that is not moving.
#:
#: The count is now used only to support the n quoted in prose. What guards the numbers is the
#: containment test below. Raise this floor only to quote a larger n.
_N_QKV_BASELINE_SESSIONS_FLOOR = 32

#: The ranges Sec.5.4 publishes. The check asserts CONTAINMENT against these -- every session's
#: value falls inside -- rather than re-deriving them from a fixed session set.
#:
#: This is the claim the paper actually makes. Re-derivation asserts something stronger and
#: different: that these endpoints are exactly attained by one set of sessions, which a new session
#: can falsify without anything being wrong. A range that is too WIDE is conservative and still
#: true; one that is too NARROW is false. Only the second is a correctness failure, and containment
#: is precisely the test for it. Validated against the only two real firings: session 13 at 0.4107
#: fell below the then-published 0.430 floor and fires; session 14 at 0.4354/0.3887 is inside and is
#: silent.
#:
#: The cost, which ``_qkv_narrowing_note`` surfaces rather than hides: containment cannot detect
#: NARROWING. If every later session lands in 0.44-0.45 these stay unchallenged even though
#: something tighter is supportable. Tightening them should be a deliberate re-derivation, not
#: something a failing check nags you into, so narrowing is reported informationally and never
#: gates the run.
#:
#: Because containment and not attainment is what is verified, Sec.5.4 states the spreads as BOUNDS
#: ("within 11%"), not as attained values ("stable to 11%"). The paper must claim what the check
#: checks; an attained-spread claim would need the re-derivation this deliberately gives up.
#: At the artifact's OWN precision (four decimals), not rounded. An earlier version rounded these
#: to three places and compared them against four-decimal measurements with a 5e-4 epsilon. The
#: epsilon worked -- 0.4571, 0.4107 and 0.3547 all passed against three-decimal bounds -- but it was
#: a fudge covering a comparison of unlike things, and a reviewer reading the check could not tell
#: whether a near-bound session passed because it was inside or because the slack was wide enough.
#: Exact bounds need no slack. Sec.5.4 quotes these same four-decimal figures so the paper and the
#: check say the same thing.
#: THIRD widening of a magnitude band by an arriving session, after `qkv` at D=1024 (0.4% -> 5.0%)
#: and `norm` at D=256 (0.1% -> 9.9%). The GEMM floor moved 0.4107 -> 0.3156 and the geomean floor
#: 0.5354 -> 0.5017, both from session 154008 alone, and the cause is again one side of a ratio
#: rather than a change in the thing being measured: at that session `compile_ms` ran 1.54x its
#: 32-session median (0.167072 against 0.108336, the highest of all 32 and well clear of the next
#: at 0.114688) while `eager_ms` rose only 10%. The quantifier the paper actually publishes --
#: compile is slower than eager at every binding in every session -- is untouched, because 0.3156
#: is still far below 1.0. Widening is the CORRECT response here and not a concession: containment
#: is the test, and a band that fails to contain an observation is simply false. What would be
#: wrong is re-deriving these endpoints from a fixed session set, which is the mistake the `qkv`
#: 0.4% band made in prose.
_QKV_PUBLISHED_RANGES = {
    "M128-K1024-N3072": (0.3156, 0.7795),
    "M1000-K1000-N3000": (1.0, 1.0),
    "M1-K64-N64": (0.2640, 0.6625),
}
_QKV_PUBLISHED_GEOMEAN = (0.4881, 0.6781)

#: Both hosts' block-latency tables explain the empty NOMAD column with the SAME sentence, and
#: Table 5 quotes it. It is pinned once and composed, rather than written out twice, because the
#: two copies are regenerated independently and drifted apart for most of a day: Host A carried
#: correction 4 while Host B still claimed a G3 rejection and a fillable column. Keeping one
#: constant means a future divergence shows up as a drift on whichever host moved, instead of as
#: two long strings a reader has to diff by eye.
_BLOCK_REASON_PREFIX = (
    "no --run-dir given: there is no admitted attention_block workspace to time. "
)
_BLOCK_REASON_GEOMEAN_PREFIX = "no NOMAD measurement on any shape: "
_BLOCK_REASON_BODY = (
    "As scaffolded the block is rejected over its RMSNorm mean divisor, a placeholder `div "
    "1.0` that no `assume` pins -- deliberately, because block_v0 binds D to both 1024 and "
    "256, so no literal is right for the task and declaring the pin is the agent's edit. That "
    'edit has now been made and run on a GPU (`assume: ["D == 1024"]` and a matching 1024.0 '
    "divisor, sm_86, run 20261215-050410, real device oracle): the block is admitted at G3 "
    "with all six regions emitting CUDA, and is then REJECTED AT G4, so there is still no "
    "admitted workspace and this column is still empty. Earlier copies of this string said "
    "the column was fillable on a GPU host; G4 has now been measured and that was wrong. "
    "UPDATED after run 20261215-062004 (both bindings, via the blk stage, real device "
    "oracle): the two defects that rejection exposed are both FIXED and every region now "
    "passes on silicon -- 12 of 12 own-binding verdicts, 0 mismatched, attn 0/157,696 at "
    "D=1024 and 0/2,048 at D=256, atol=rtol=2e-2 unchanged. The workspace is STILL rejected "
    "at G4 and metrics.timing is still null, because G4 evaluates every binding the task "
    "declares while a workspace carries one document per region, so the other binding's "
    "shapes refuse against the document's own assume. The blocker is no longer the divisor, "
    "nor attn's numerics, nor head_dim == 32: it is that admission is quantified over "
    "bindings and a per-binding document answers for one. RESOLVED in run 20261215-072005 "
    "(--all-bindings, a document per region per binding): that workspace IS admitted at G5 "
    "with measured cuda-event timing. THE ADMISSION REPRODUCES IN EVERY SWEEP SINCE AND THE "
    "SPEEDUP DOES NOT -- every blkall session is admitted at gate timing with 0 diagnostics, "
    # NOTE, and it belongs here rather than in the quote: the `split` fix is b720aeb, not c657920.
    # The evidence to prefer is the ARCHIVE, not our commit history -- each session's env.json
    # records the git_head it ran at, and the coverage column flips exactly where b720aeb enters
    # and nowhere else:
    #
    #     072005  172f26a  no b720aeb   split NOT timed (TypeError)
    #     073006  2bf9349  no b720aeb   split NOT timed (TypeError)
    #     074007  248251e  no b720aeb   split NOT timed (TypeError)
    #     075008  3a11883  HAS b720aeb  split timed, 4.7668 / 4.4667
    #
    # That is evidence about the runs rather than about ourselves, for the same reason a device
    # oracle beats a CPU model. The diffstat argument -- c657920's subject describes the fix in the
    # first person while touching no src/ file -- reaches the same answer by reading the same git
    # history, so it is the SAME check, not a second one, and is recorded here as corroboration
    # rather than counted. A commit message is a claim; the archive is the artifact.
    #
    # Do not re-add any of this INSIDE the string below. It is a byte-exact quote of the CSV field,
    # commentary in it is drift, and a `reason` field saying which commit carries a fix stops being
    # a reason and becomes a changelog -- after which the caption's claim to quote it VERBATIM has
    # to survive every future editorial addition. This check caught exactly that on the first try.
    "and every one reports a different geomean (over 8 of its 12 rows before b720aeb and 10 "
    "of 12 after, so two reported geomeans are comparable only at equal coverage: norm had no "
    "torch baseline, split raised TypeError in the timing path, fixed at b720aeb). "
    "Per-session geomeans and the per-region spread are in "
    "experiments/latency/on-gpu/block_g5.csv; do not quote one session's figure as a property "
    "of the block. What holds in every session is per region, at the large binding: qkv at "
    "D=1024 and attn at D=1024 are both reproducibly SLOWER than eager. This column is STILL "
    "unavailable, for a new reason: those are per-region speedups against each region's own "
    "torch equivalent, the report carries no whole-block aggregate, and summing regions that "
    "were never timed end to end -- with split missing from the sum -- would manufacture the "
    "number rather than measure it. The block's timing is in "
    "experiments/latency/on-gpu/block_g5.csv, keyed by region. See nomad_candidate's "
    "docstring, corrections 4 through 6."
)
_BLOCK_REASON = _BLOCK_REASON_PREFIX + _BLOCK_REASON_BODY
_BLOCK_REASON_GEOMEAN = _BLOCK_REASON_GEOMEAN_PREFIX + _BLOCK_REASON

#: Host B's copy LAGS Host A's: this is the 20261215-050410 generation, which still says
#: five of six regions pass and that attn fails. Host A was regenerated after 062004 and
#: says every region passes. The two are regenerated independently and have now diverged
#: twice, so each is pinned separately and Table 5 names which is which rather than
#: claiming they agree.
_BLOCK_REASON_BODY_HOST_B = (
    "As scaffolded the block is rejected over its RMSNorm mean divisor, a placeholder "
    "`div 1.0` that no `assume` pins -- deliberately, because block_v0 binds D to both "
    "1024 and 256, so no literal is right for the task and declaring the pin is the "
    "agent's edit. That edit has now been made and run on a GPU (`assume: [\"D == "
    '1024"]` and a matching 1024.0 divisor, sm_86, run 20261215-050410, real device '
    "oracle): the block is admitted at G3 with all six regions emitting CUDA, and is "
    "then REJECTED AT G4, so there is still no admitted workspace and this column is "
    "still empty. Earlier copies of this string said the column was fillable on a GPU "
    "host; G4 has now been measured and that was wrong. At D=1024 five of six regions "
    "pass and `attn` fails (153,435/157,696 elements differ, worst |err| 4.048, "
    "atol=rtol=2e-2); at D=256 `attn`, `split` and `merge` crash on head_dim == 32. The "
    "blocker is no longer the divisor -- it is `attn`'s numerics plus head_dim == 32 "
    "support. See nomad_candidate's docstring, correction 4."
)
_BLOCK_REASON_HOST_B = _BLOCK_REASON_PREFIX + _BLOCK_REASON_BODY_HOST_B
_BLOCK_REASON_GEOMEAN_HOST_B = _BLOCK_REASON_GEOMEAN_PREFIX + _BLOCK_REASON_HOST_B


#: Tables that curation RENAMES, so ``results/<relative>`` is the wrong place to look for them.
#: The runner writes one ``ablation.csv`` per output directory and curation files it under a name
#: that says which population it is; see ``_EXPERIMENT_FILES`` for why these are separate files.
#: Without this map both halves of the dual-source design fail SILENTLY-ish: ``--source results``
#: dies with a missing-artifact error, and -- worse, because it is quiet -- ``_divergence`` finds
#: no file at the same path, hits its ``continue``, and reports no disagreement for a pair it never
#: compared. Both copies are in fact byte-identical today; that is a check, not an assumption.
_RESULTS_PATH_MAP = {
    "ablation/ablation_gen2b.csv": "ablation-gen2b/ablation.csv",
    "ablation/ablation_mt65536.csv": "ablation-mt65536/ablation.csv",
}

#: Tables with NO raw counterpart on this host, read from ``experiments/`` under both modes.
#: ``--source results`` is a cross-check of two copies, so where there is only one copy the honest
#: answer is to say which copy was read, not to invent a second or to abort the whole run over a
#: table that was never going to have one. ``main`` prints these whenever ``--source results`` is
#: used, because a fallback nobody can see is how a one-copy table gets mistaken for a checked one.
_NO_RESULTS_COUNTERPART = {
    # Measured directly on the trn2 host at a stated HEAD, never produced by the mutant runner.
    "bug_injection/m12_cross_device.csv",
    # The E4 six-op generation; no run directory under results/ on this node.
    "ablation/ablation_block.csv",
    # T10 was run on the GPU box, which pushes to gpu/out/ and never writes this node's results/.
    "ablation/ablation_t10.csv",
    # Derived from that session by re-gating copies under tmp/, so there is no runner output for it
    # here either; the provenance JSON beside it records exactly how it was produced.
    "ablation/ablation_t10_crosscheck.csv",
}


def _results_counterpart(relative: str) -> Path | None:
    """``results/`` path for a curated table, or ``None`` if it has no raw counterpart."""
    if relative in _NO_RESULTS_COUNTERPART:
        return None
    return ROOT / "results" / _RESULTS_PATH_MAP.get(relative, relative)


def _resolve(relative: str) -> Path:
    if SOURCE == "results":
        raw = _results_counterpart(relative)
        if raw is not None:
            return raw
    return ROOT / "experiments" / relative


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing artifact: {path.relative_to(ROOT)}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _rows(relative: str) -> list[dict[str, str]]:
    return _read(_resolve(relative))


def _on_gpu(relative: str) -> list[dict[str, str]]:
    """A curated GPU-session table. Always read from ``experiments/``; see ``_ON_GPU_FILES``."""
    if relative not in _ON_GPU_FILES:
        raise KeyError(f"{relative} is not a declared on-gpu table")
    return _read(ROOT / "experiments" / relative)


def _session_path(session: str, relative: str) -> Path:
    if session not in _SESSION_DIRS:
        raise KeyError(f"{session} is not a declared session directory")
    return ROOT / session / relative


def _session(session: str, relative: str) -> list[dict[str, str]]:
    """A CSV inside a committed, uncurated GPU session directory. See ``_SESSION_DIRS``."""
    return _read(_session_path(session, relative))


def _session_json(session: str, relative: str) -> dict:
    path = _session_path(session, relative)
    if not path.is_file():
        raise FileNotFoundError(f"missing artifact: {path.relative_to(ROOT)}")
    return json.loads(path.read_text(encoding="utf-8"))


def _session_logs(session: str, pattern: str) -> dict[str, list[dict]]:
    """``{run_id: [log.jsonl records]}`` for every agent workspace matching ``pattern``."""
    base = _session_path(session, "agentws")
    runs = sorted(p for p in base.glob(pattern) if (p / "log.jsonl").is_file())
    if not runs:
        raise FileNotFoundError(f"no agent workspaces under {base.relative_to(ROOT)}/{pattern}")
    return {
        p.name: [
            json.loads(line)
            for line in (p / "log.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for p in runs
    }


# --------------------------------------------------------------------------------------------
# Accessors. Each raises rather than defaulting: a missing row must be an error, never a zero.
# --------------------------------------------------------------------------------------------


def _summary(gates: str, klass: str, column: str) -> int:
    for row in _rows("bug_injection/summary.csv"):
        if row["gates"] == gates and row["class"] == klass:
            return int(row[column])
    raise KeyError(f"no summary row for gates={gates} class={klass}")


def _summary_pct(gates: str) -> float:
    for row in _rows("bug_injection/summary.csv"):
        if row["gates"] == gates and row["class"] == "all":
            return float(row["caught_pct"])
    raise KeyError(gates)


def _delta_count(value: str) -> int:
    return sum(1 for row in _rows("bug_injection/gate_delta.csv") if row["delta"] == value)


def _delta_field(mutant: str, column: str) -> str:
    for row in _rows("bug_injection/gate_delta.csv"):
        if row["mutant_id"] == mutant:
            return row[column]
    raise KeyError(mutant)


def _mutant_field(mutant: str, gates: str, column: str) -> str:
    for row in _rows("bug_injection/mutants.csv"):
        if row["mutant_id"] == mutant and row["gates"] == gates:
            return row[column]
    raise KeyError((mutant, gates))


def _latency_counts() -> tuple[int, int]:
    rows = _rows("latency/block_latency.csv")
    return len(rows), sum(1 for row in rows if row["status"] == "unavailable")


def _latency_reasons() -> set[str]:
    """The distinct reason strings in the GPU-less block-latency table, verbatim.

    Table 5 quotes these in its caption, so they are pinned here. They are also the *most*
    volatile thing the paper quotes: the latency track owns ``block_latency.py``, the sentence has
    already been rewritten once (``S-UNSUPPORTED`` at G1 -> ``L-TEMPLATE`` at G3), and it was being
    rewritten again while this draft was written. If this check fires, the artifact is right and
    Table 5's caption needs re-stamping -- that is the check working, not breaking.
    """
    return {row["reason"] for row in _rows("latency/block_latency.csv") if row["reason"]}


def _retarget(arm: str, phase_prefix: str, column: str) -> str:
    for row in _rows("portability/retarget_summary.csv"):
        if row["arm"] == arm and row["phase"].startswith(phase_prefix):
            return row[column]
    raise KeyError((arm, phase_prefix))


def _cost_field(group: str, column: str) -> str:
    for row in _rows("latency/cost_model.csv"):
        if row["task"] == "qkv_proj" and row["group"] == group:
            return row[column]
    raise KeyError(group)


def _cost_unsupported() -> int:
    return sum(1 for row in _rows("latency/cost_model.csv") if row["status"] == "unsupported")


def _ablation_editable(cell: str) -> str:
    """Editable set, from the ablation track's *configuration* arm.

    The E4 runner splits into two files: ``ablation_config.csv`` records what each cell permits
    with no agent at all (the action-space measurement the paper cites), and ``ablation.csv`` /
    ``ablation_summary.csv`` record the measured agent matrix. Only ``experiments/`` carries the
    config arm, so this accessor is pinned there and ignores ``--source``.
    """
    path = ROOT / "experiments/ablation/ablation_config.csv"
    if not path.is_file():
        raise FileNotFoundError(
            "missing artifact: experiments/ablation/ablation_config.csv -- the action-space claim "
            "in Sec.5.5 has no source"
        )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if rows and "agent_editable" not in rows[0]:
        raise KeyError(
            "experiments/ablation/ablation_config.csv no longer carries 'agent_editable'; "
            "the paper's action-space claim in Sec.5.5 needs a new source"
        )
    for row in rows:
        if row["cell"] == cell:
            return row["agent_editable"]
    raise KeyError(cell)


def _agent_runs() -> list[dict[str, str]]:
    return _rows("ablation/ablation.csv")


def _arm(row: dict[str, str]) -> str:
    """``v1`` or ``v2``, from the authoritative ``prompt_arm`` column.

    ``prompt_arm`` is one of ``v{1,2}-{inferred,measured}``. Do NOT infer the arm from the
    ``--v2`` run-id suffix instead: 8 rows were created after the prompt edit without carrying the
    suffix, so the two groupings differ (33 tests-only documents split 10/23 by ``prompt_arm`` and
    16/17 by suffix), and only ``prompt_arm`` is what the runner measured.
    """
    return "v1" if row["prompt_arm"].startswith("v1") else "v2"


def _admitted(rows: list[dict[str, str]]) -> int:
    return sum(1 for r in rows if r["admitted"] == "True")


def _fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-tailed Fisher exact p for [[a, b], [c, d]], by exact enumeration (stdlib only)."""
    n, r1, r2, c1 = a + b + c + d, a + b, c + d, a + c

    def point(x: int) -> float:
        y, z = r1 - x, c1 - x
        w = r2 - z
        if min(x, y, z, w) < 0:
            return 0.0
        return math.comb(r1, x) * math.comb(r2, z) / math.comb(n, c1)

    observed = point(a)
    total = sum(p for x in range(min(r1, c1) + 1) if (p := point(x)) <= observed * (1 + 1e-9))
    return min(1.0, total)


def _agent_status_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in _agent_runs():
        counts[row["agent_status"]] = counts.get(row["agent_status"], 0) + 1
    return counts


def _agent_totals() -> tuple[int, int, int, float]:
    """(runs, api_calls, total_tokens, list-rate cost_usd) over the agent matrix."""
    rows = _agent_runs()
    calls = sum(int(r["api_calls"]) for r in rows if r["api_calls"])
    tokens = sum(int(r["total_tokens"]) for r in rows if r["total_tokens"])
    cost = sum(float(r["cost_usd"]) for r in rows if r["cost_usd"])
    return len(rows), calls, tokens, round(cost, 6)


def _agent_cost_two_ways() -> tuple[float, float, float]:
    """(list-rate cost, provider's own summed ``usage.cost``, their ratio).

    The paper reports both columns and picks neither: the provider routes one model id to several
    upstream providers at different unit prices, so the implied rate is not constant across calls.
    """
    rows = _agent_runs()
    listed = sum(float(r["cost_usd"]) for r in rows if r["cost_usd"])
    provider = sum(float(r["provider_cost_usd"]) for r in rows if r["provider_cost_usd"])
    return round(listed, 6), round(provider, 6), round(provider / listed, 2)


def _agent_token_sums() -> tuple[int, int, int]:
    """(prompt, completion, reasoning) tokens summed over the agent matrix."""
    rows = _agent_runs()

    def total(column: str) -> int:
        return sum(int(r[column]) for r in rows if r[column])

    return total("prompt_tokens"), total("completion_tokens"), total("reasoning_tokens")


def _agent_reached() -> tuple[int, int, int]:
    """(runs that drove the agent, admitted, agent-error) -- excludes harness failures.

    With the 4x matrix nothing died in the harness, so this must equal (96, 64, 32); a
    ``runner-error`` reappearing would make the first element drop below the row count and the
    check fires.
    """
    rows = [r for r in _agent_runs() if r["agent_status"] in ("admitted", "agent-error")]
    admitted = sum(1 for r in rows if r["agent_status"] == "admitted")
    return len(rows), admitted, len(rows) - admitted


def _agent_arm_table() -> dict[tuple[str, str], tuple[int, int, int, int]]:
    """(prompt arm, start) -> (runs, admitted at G3, invalid-YAML aborts, reasoning-only aborts).

    This is Table 6(b) in full. The two failure classes are read from the driver's own ``reason``
    string, and the four numbers per cell must account for every run: a run is admitted, or it
    aborted in one of these two ways. ``_schedule_rejections`` pins that there is no third class.
    """
    rows = _agent_runs()
    out: dict[tuple[str, str], tuple[int, int, int, int]] = {}
    for arm in ("v1", "v2"):
        for start in ("scratch", "unfused"):
            same = [r for r in rows if _arm(r) == arm and r["start"] == start]
            out[(arm, start)] = (
                len(same),
                _admitted(same),
                sum(1 for r in same if "invalid YAML" in r["reason"]),
                sum(1 for r in same if "no content" in r["reason"]),
            )
    return out


def _agent_contrast(key: str, lo: str, hi: str, arm: str | None = "v2") -> tuple[str, str, float]:
    """One row of Table 6(a): ("adm/n", "adm/n", two-tailed Fisher p)."""
    rows = [r for r in _agent_runs() if arm is None or _arm(r) == arm]
    a = [r for r in rows if r[key] == lo]
    b = [r for r in rows if r[key] == hi]
    if not a or not b:
        raise KeyError(f"no rows for {key} in ({lo!r}, {hi!r})")
    pa, pb = _admitted(a), _admitted(b)
    return (
        f"{pa}/{len(a)}",
        f"{pb}/{len(b)}",
        round(_fisher(pa, len(a) - pa, pb, len(b) - pb), 3),
    )


def _agent_yaml_fix() -> tuple[str, str, float]:
    """The prompt fix, as the paper states it: v1 scratch vs v2 scratch invalid-YAML aborts."""
    rows = _agent_runs()
    v1 = [r for r in rows if _arm(r) == "v1" and r["start"] == "scratch"]
    v2 = [r for r in rows if _arm(r) == "v2" and r["start"] == "scratch"]
    bad = lambda g: sum(1 for r in g if "invalid YAML" in r["reason"])  # noqa: E731
    return (
        f"{bad(v1)}/{len(v1)}",
        f"{bad(v2)}/{len(v2)}",
        round(_fisher(bad(v1), len(v1) - bad(v1), bad(v2), len(v2) - bad(v2)), 3),
    )


def _agent_yaml_by_start_v1() -> tuple[str, str, float]:
    """The mechanism: under v1 the failure class is start-state-specific."""
    rows = [r for r in _agent_runs() if _arm(r) == "v1"]
    s = [r for r in rows if r["start"] == "scratch"]
    u = [r for r in rows if r["start"] == "unfused"]
    bad = lambda g: sum(1 for r in g if "invalid YAML" in r["reason"])  # noqa: E731
    return (
        f"{bad(s)}/{len(s)}",
        f"{bad(u)}/{len(u)}",
        round(_fisher(bad(s), len(s) - bad(s), bad(u), len(u) - bad(u)), 3),
    )


def _agent_admission_did_not_move() -> tuple[str, str, float]:
    """The other half of the prompt-fix result: admission on ``scratch``, v1 vs v2."""
    rows = _agent_runs()
    v1 = [r for r in rows if _arm(r) == "v1" and r["start"] == "scratch"]
    v2 = [r for r in rows if _arm(r) == "v2" and r["start"] == "scratch"]
    return (
        f"{_admitted(v1)}/{len(v1)}",
        f"{_admitted(v2)}/{len(v2)}",
        round(
            _fisher(_admitted(v1), len(v1) - _admitted(v1), _admitted(v2), len(v2) - _admitted(v2)),
            3,
        ),
    )


def _yaml_failures_by_start() -> dict[str, tuple[int, int]]:
    """start -> (invalid-YAML failures, runs) over the whole matrix."""
    rows = _agent_runs()
    out: dict[str, tuple[int, int]] = {}
    for start in sorted({r["start"] for r in rows}):
        same = [r for r in rows if r["start"] == start]
        out[start] = (sum(1 for r in same if "invalid YAML" in r["reason"]), len(same))
    return out


def _schedule_rejections() -> int:
    """Agent failures attributable to the proposed schedule rather than to serialization.

    Every `agent-error` reason is matched against the two known pre-gate modes. Anything else is a
    schedule-level rejection and would falsify the paper's categorical claim, so it counts here.
    """
    pre_gate = ("invalid YAML", "no content")
    return sum(
        1
        for r in _agent_runs()
        if r["agent_status"] == "agent-error" and not any(m in r["reason"] for m in pre_gate)
    )


def _agent_reasoning_share() -> float:
    """Reasoning tokens as a share of completion tokens, to one decimal place."""
    rows = _agent_runs()
    reasoning = sum(int(r["reasoning_tokens"]) for r in rows if r["reasoning_tokens"])
    completion = sum(int(r["completion_tokens"]) for r in rows if r["completion_tokens"])
    return round(100 * reasoning / completion, 1)


def _agent_plan_writes() -> tuple[int, int, int]:
    """(runs that wrote ``plan.yaml``, runs that wrote ``graph.yaml``, runs that wrote anything).

    This is the whole of why E4 is a null result: ``mode: graph`` adds ``plan.yaml`` to the
    editable set and no run in either mode ever used it, because ``qkv_proj``'s graph has one op.
    If the first element ever stops being 0 the paper's structural explanation is wrong.

    **The second element is NOT the stronger one, and this docstring said it was.** It claimed that
    "never touching the graph-level surface at all" is a bigger result than declining the one extra
    action, and the body said the same. It is the opposite: ``driver.py``'s ``_ALLOWED`` admits
    exactly ``plan.yaml`` and ``kernels/*.pkir.yaml``, so a ``graph.yaml`` block raises
    ``AgentError`` and ENDS the run instead of being written. **No number of runs could ever have
    produced a ``graph.yaml`` write**, so that zero is guaranteed by construction and carries no
    information about what the agent chose to do.

    The two zeros are therefore not comparable evidence, and the one that looked stronger was the
    vacuous one. ``plan.yaml``'s zero is the real null: that path IS on the allowlist, so a run that
    wanted it could have had it. The third element is what makes even that readable -- 64 runs wrote
    SOMETHING, so ``files_written`` demonstrably records writes, and the first zero is a fact about
    agent behaviour rather than about a broken column.

    ``graph.yaml`` is still counted, because 0 is still the right answer and a nonzero would mean
    the allowlist had changed under us. But it is an invariant of the harness, not a finding.
    ``_agent_write_allowlist`` pins the asymmetry so this cannot be misread back into a result.
    """
    rows = _agent_runs()
    wrote = [r for r in rows if r["files_written"]]
    return (
        sum(1 for r in wrote if "plan.yaml" in r["files_written"]),
        sum(1 for r in wrote if "graph.yaml" in r["files_written"]),
        len(wrote),
    )


def _agent_write_allowlist() -> dict[str, object]:
    """Which paths the agent may write at all -- the premise under E4's null.

    E4's result is an ABSENCE, and an absence is only evidence if the thing was possible. This
    reads ``driver.py``'s actual regex rather than restating it, so the paper's "the agent declined
    the one extra action it was given" stays tied to what the code permits.

    The asymmetry is the whole point: ``plan.yaml`` is reachable and was never used (a measurement),
    ``graph.yaml`` is unreachable (a tautology). Pinning ``plan.yaml`` as reachable is what stops
    the null from quietly becoming the E2 control problem in reverse -- there, a missing control let
    a real result go unverified; here, an impossible action was being counted AS a result.

    ``plan.yml`` and ``subdir/plan.yaml`` are included as negative probes so that a future widening
    of the pattern to something like ``.*\\.yaml`` shows up here rather than silently making the
    null trivial for a new set of paths.

    The pattern is read out of the SOURCE rather than imported, for two reasons. This script runs in
    environments where ``nomad`` is not installed -- the first version of this check imported it and
    errored. And ``driver.py`` loads ``.env`` from the working directory at import, so a
    verification script must not import it: nothing here should be able to touch an API key, even
    by accident, and a checker that reads secrets to check a regex has the wrong dependency.
    """
    source = (ROOT / "src/nomad/agent/driver.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    literal: str | None = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_ALLOWED" for t in node.targets)
            and isinstance(node.value, ast.Call)
            and node.value.args
            and isinstance(node.value.args[0], ast.Constant)
        ):
            literal = node.value.args[0].value
    if literal is None:
        raise AssertionError(
            "could not find `_ALLOWED = re.compile(<literal>)` in src/nomad/agent/driver.py -- "
            "E4's null rests on which paths the agent may write, so this must not be guessed"
        )
    allowed = re.compile(literal)

    probe = (
        "plan.yaml",
        "kernels/qkv_proj.pkir.yaml",
        "graph.yaml",
        "task.yaml",
        "plan.yml",
        "subdir/plan.yaml",
    )
    return {
        "writable by the agent": sorted(p for p in probe if allowed.fullmatch(p)),
        "plan.yaml is reachable, so its zero is a measurement": bool(
            allowed.fullmatch("plan.yaml")
        ),
        "graph.yaml is NOT, so its zero is a tautology": not allowed.fullmatch("graph.yaml"),
    }


def _agent_start_states_identical() -> dict[tuple[str, str], int]:
    """(start, device) -> number of DISTINCT start documents across the two modes.

    All four must be 1: the two arms of E4 began from byte-identical documents, which is what makes
    the (null) comparison clean rather than confounded.
    """
    rows = _agent_runs()
    out: dict[tuple[str, str], int] = {}
    for start in ("scratch", "unfused"):
        for device in ("sm86", "trn2"):
            same = [r for r in rows if r["start"] == start and r["device"] == device]
            out[(start, device)] = len({r["start_sha256"] for r in same})
    return out


def _agent_ladder_health() -> tuple[int, int, int]:
    """(rows with ``ladder_status: ok``, rows with a ladder error, self-inconsistent rows).

    The third element is the bug the earlier draft of Sec.5.5 had to confess to: a row claiming
    ``admitted`` while recording ``deepest_gate_admitted: none``. The schema now carries
    ``ladder_status``/``ladder_error`` so "the ladder could not run" is statable, and the count
    must be 0.
    """
    rows = _agent_runs()
    ok = sum(1 for r in rows if r["ladder_status"] == "ok")
    errored = sum(1 for r in rows if r["ladder_error"])
    bad = sum(
        1
        for r in rows
        if r["admitted"] == "True" and r["deepest_gate_admitted"] in ("", "none", "unknown")
    )
    return ok, errored, bad


def _agent_g4_undecided() -> tuple[int, int]:
    """(rows undecided at G4, distinct harness reasons for it). G4 never ran in the agent matrix."""
    rows = [r for r in _agent_runs() if r["g4_status"] == "undecided"]
    if any(r["g4_codes"] != "D-UNAVAILABLE" for r in rows):
        raise AssertionError("an undecided G4 row without D-UNAVAILABLE")
    return len(rows), len({r["g4_reason"] for r in rows})


def _agent_steps_from_scratch() -> dict[str, tuple[int, int, int]]:
    """device -> (admitted from ``scratch``, runs, minimum steps among the admitted).

    The measured mechanism behind the device contrast: authoring for ``trn2`` from the empty
    skeleton never succeeded in under four steps.
    """
    rows = [r for r in _agent_runs() if r["start"] == "scratch"]
    out: dict[str, tuple[int, int, int]] = {}
    for device in ("sm86", "trn2"):
        same = [r for r in rows if r["device"] == device]
        steps = [int(r["steps_used"]) for r in same if r["admitted"] == "True"]
        out[device] = (len(steps), len(same), min(steps))
    return out


# -- Experiment 2's agent half: re-gating a tests-only loop's own output ----------------------


def _in_loop_tally() -> tuple[int, int, int, dict[str, int]]:
    """(runs, in-loop checks, all checks incl. the probe sweep, in-loop code tally) for the 96.

    This retires an UNCHECKABLE entry: the "536 checks, 0 D-MISMATCH" baseline used to be readable
    only by walking 96 gitignored `log.jsonl` files, and the runner now emits `in_loop_checks`,
    `in_loop_codes` and `log_checks_total` as columns. The committed sum reproduces the earlier
    grep EXACTLY at 536, which is why this check restates the same number rather than a new one.
    """
    rows = _rows("ablation/ablation.csv")
    tally: dict[str, int] = {}
    for row in rows:
        for part in (row["in_loop_codes"] or "").split(";"):
            match = re.fullmatch(r"([A-Z]-[A-Z-]+)x(\d+)", part.strip())
            if match:
                tally[match.group(1)] = tally.get(match.group(1), 0) + int(match.group(2))
    return (
        len(rows),
        sum(int(r["in_loop_checks"] or 0) for r in rows),
        sum(int(r["log_checks_total"] or 0) for r in rows),
        dict(sorted(tally.items(), key=lambda kv: -kv[1])),
    )


def _g4loop_in_loop_mismatch_codes() -> tuple[int, int]:
    """(in-loop, post-run-probe) D-MISMATCH **codes** on the GPU box -- one per failing binding.

    Deliberately counts CODES, not records, because that is the unit the 96-run matrix's
    `in_loop_codes` column uses and the 17-versus-0 contrast must compare like with like. The
    record count -- how many times the loop was *told* anything -- is `_g4loop_visible_mismatches`,
    and it is 7. Both appear in the paper, each named as what it is.
    """
    in_loop = probe = 0
    for run, records in _session_logs(_SESSION_G4LOOP, "graph-*").items():
        final = json.loads(
            (_session_path(_SESSION_G4LOOP, "agentws") / run / "run.json").read_text(
                encoding="utf-8"
            )
        )["submission"]
        for record in records:
            if record.get("gate") != "difftest":
                continue
            hits = sum(1 for c in (record.get("codes") or []) if c == "D-MISMATCH")
            if record.get("submission") == final:
                probe += hits
            else:
                in_loop += hits
    return in_loop, probe


def _ablation_block() -> tuple[int, int, set[str], set[str]]:
    """E4 re-run on the SIX-op task: (runs, admitted, statuses, files written).

    The qkv matrix is a null because graph mode's action space is empty on a one-op task. This one
    is a null for an unrelated reason -- the model writes nothing at all -- and the paper reports
    both rather than letting the second look like a confirmation of the first.
    """
    rows = _rows("ablation/ablation_block.csv")
    return (
        len(rows),
        sum(r["admitted"] == "True" for r in rows),
        {r["agent_status"] for r in rows},
        {r["files_written"] for r in rows},
    )


def _ablation_block_steps() -> dict[str, object]:
    """(runs that spent exactly one step, total runs) on the six-op task.

    The paper's "wrote nothing" claim must rest on this and NOT on ``files_written``, which is
    empty in all 12 only because the driver's file list is lost with the exception that ends the
    run. An empty file list is therefore not independent evidence of an empty document; a
    ``steps_used`` of 1 is evidence that the run died on its first model call.

    The third key is what licenses reading that column as STEPS at all. Per
    ``agent_ablation.py``'s own note, ``steps_used`` is ``result.steps if result else len(usages)``
    -- so on an ``agent-error`` row, and all 12 of these are, it counts model CALLS. Calls and steps
    coincide here for exactly one reason: the retry policy never ran on this matrix, so no step ever
    cost two calls. ``ablation_gen2b.csv`` shows what happens when it does -- one row there reads
    ``steps_used = 13`` against ``max_steps = 8``, which is 7 real steps (``steps_ledger``) plus 6
    retries, and is not a loop that overran its budget. Regenerate this matrix with retries enabled
    and the body's "mean of 1.83" silently becomes a mean over calls while every other check here
    stays green, so the condition is pinned next to the count it licenses rather than left implicit.
    """
    rows = _rows("ablation/ablation_block.csv")
    return {
        "died on step 1": sum(r["steps_used"] == "1" for r in rows),
        "total runs": len(rows),
        # Empty, not "0": these rows predate the policy's instrumentation. Either way no retry
        # happened, which is the thing that has to be true, so both spellings are accepted.
        "no retry ever ran, so calls == steps": all(r["retries"] in ("", "0") for r in rows),
    }


def _block_baseline_geomeans() -> dict[str, object]:
    """Sec.A.1: what we are competing against -- SDPA 1.7446x and torch.compile 1.8000x over eager.

    These were the only E1 figures in the appendix with NO guard, found by auditing which claims
    ``check_numbers.py`` already covers rather than re-deriving them. ``baselines.csv`` was declared
    in ``_ON_GPU_FILES`` but nothing computed anything from it.

    They matter more than their placement suggests. They are the denominator of the whole
    contribution: a reader asks "faster than what?", and if SDPA is already 1.74x eager then our own
    speedup is being measured against a baseline that is itself far from the floor. Quoting a
    SMALLER number here would flatter us, which is the direction an unguarded figure tends to drift.

    Three things are pinned together because any one of them alone can move the geomean without
    looking wrong:

    * **The ratios**, to four decimals, as the paper states them.
    * **The shape count.** A geomean is only comparable at equal coverage -- the same rule
      ``_block_g5`` enforces for per-session geomeans, where coverage went 8 of 12 to 10 of 12 and
      made two reported geomeans incomparable. A seventh shape would change this number while every
      per-shape row stayed correct.
    * **That every row is ``correct`` and ``ok``.** A baseline that produced wrong numbers, or
      errored and left a stale ``ms_median``, must never enter the geomean. This is the failure that
      would read as a *result* rather than as a bug: a mis-timed baseline makes us look better.

    The spread is checked as a range rather than a point: "about 3% apart" is prose, and pinning
    3.18% exactly would fail on a change the sentence does not claim.
    """
    rows = _on_gpu("latency/on-gpu/baselines.csv")
    by_shape: dict[str, dict[str, float]] = {}
    for r in rows:
        by_shape.setdefault(r["shape"], {})[r["baseline"]] = float(r["ms_median"])

    def _geomean(key: str) -> float:
        ratios = [b["eager"] / b[key] for b in by_shape.values()]
        return math.exp(statistics.fmean(math.log(v) for v in ratios))

    sdpa, compile_ = _geomean("sdpa"), _geomean("compile")
    return {
        "shapes": len(by_shape),
        "sdpa over eager, geomean of per-shape medians": round(sdpa, 4),
        "torch.compile over eager": round(compile_, 4),
        "and they are within 2-4% of each other": 2.0 <= (compile_ / sdpa - 1) * 100 <= 4.0,
        "every baseline row is correct and ok": {(r["correct"], r["status"]) for r in rows}
        == {("True", "ok")},
    }


def _tile_schedule_sweep() -> dict[str, object]:
    """Sec.5.3's tile sweep: the inherited sm86 schedule costs ~46x on trn2, at unchanged accuracy.

    The claim this guards is not "a bigger tile is faster" -- that is unsurprising -- but the two
    facts that make it a result about PKIR's region/schedule split rather than about GEMM tuning:

      * G4 is IDENTICAL at every tile. If accuracy moved with the schedule, the schedule would be
        part of the region's meaning and the whole separation would be in question. It does not: one
        `max_abs_err` per binding across all four tiles, `mismatched: 0` everywhere.
      * The per-trip cost is FLAT below n=512, so the kernel is bound by the NUMBER of inner-loop
        trips and the tile matters only because trips = ceil(M/m)*ceil(N/n)*ceil(K/k) divides by its
        volume. Pinned as a range over the n<=128 arms rather than as a mean, because a mean would
        pass on a set whose spread had doubled.

    The flatness bound deliberately EXCLUDES the n=512 arms (3.70-4.42 us/trip). They are not
    anomalies -- they are the first arms where a trip holds enough arithmetic to exceed the fixed
    cost, which is the point -- but folding them in would turn a tight claim into a loose one, and a
    reader cannot check "roughly flat".

    `g5_timing.csv` is NOT re-pinned here and is not superseded: it records the region as shipped.
    Dropping the slow measurement would drop the finding.
    """
    rows = [r for r in _read(ROOT / "experiments/trn2_device/tile_schedule.csv") if r["kernel_ms"]]
    by: dict[tuple[str, str], float] = {
        (f"{r['tile_m']},{r['tile_n']},{r['tile_k']}", r["binding"]): float(r["kernel_ms"])
        for r in rows
    }
    flat = [
        float(r["kernel_ms"]) * 1000 / int(r["trips"])
        for r in rows
        if r["binding"] != "1x64x64" and int(r["tile_n"]) <= 128
    ]
    gemms = ("128x1024x3072", "1000x1000x3000")
    return {
        "tiles swept": sorted({f"{r['tile_m']},{r['tile_n']},{r['tile_k']}" for r in rows}),
        "inherited sm86 tile over the trn2 maximum": {
            b: round(by[("64,64,32", b)] / by[("128,512,128", b)], 1) for b in gemms
        },
        "us per trip below n=512, as a range": (round(min(flat), 3), round(max(flat), 3)),
        "every arm passes G4": all(r["g4_ok"] == "True" for r in rows),
        "no mismatched element at any tile": {r["mismatched"] for r in rows} == {"0"},
        "one max_abs_err per binding, unchanged by the schedule": {
            b: sorted({r["max_abs_err"] for r in rows if r["binding"] == b})
            for b in ("128x1024x3072", "1x64x64")
        },
    }


def _curated_rows_naming_their_session() -> tuple[int, int, int, int]:
    """(rows naming a session, total curated rows, files carrying the column, files) -- Sec.5.2.

    Added because this pair drifted INVISIBLY. Sec.5.2 said "399 of the 505 curated rows name their
    session (5 of the 13 files carry the column)" and curating one more GPU session made it 453 of
    559 with nobody noticing: no check read either number, so it could not appear in a drift list.
    Every other figure in that paragraph is guarded, which is precisely why the gap mattered -- a
    reader has no way to tell a guarded number from an unguarded one, and the surrounding density
    of guards is what makes an unguarded figure credible.

    The file count is pinned alongside the row count because the ratio is only interesting if the
    denominator is the whole curated set; if a 14th file appears carrying the column, "5 of the 13"
    is wrong in a way the row counts alone would absorb silently.
    """
    rows = total = with_column = 0
    paths = sorted((ROOT / "experiments").glob("*/on-gpu/*.csv"))
    for path in paths:
        table = _read(path)
        total += len(table)
        if table and "session" in table[0]:
            with_column += 1
            rows += sum(1 for row in table if (row.get("session") or "").strip())
    return rows, total, with_column, len(paths)


def _on_gpu_provenance_coverage() -> dict[str, object]:
    """Sec.5.2 Host B: which curated sessions can be placed in the tree's history, and from where.

    **This check exists because its first version was WRONG, and the way it was wrong is the thing
    worth pinning.** Asked which sessions record a commit, I searched the curated tables' column
    names for ``git``/``head``, found the column in ``compile_sessions.csv`` alone, and concluded 24
    of 29 with five sessions unplaceable. The real answer is 28 of 29. The provenance for the other
    four lives in ``qkv_g4_g5.csv`` under a column named ``commit`` -- which contains neither
    ``git`` nor ``head``, so the instrument could not see it. The body had it right (``28 of the
    29``, exception ``041620``) and the "fix" contradicted it.

    So the shape to defend against is a fact stored under two different names: a search keyed to one
    spelling returns a subset and reads exactly like a complete answer. Both carriers are therefore
    enumerated by exact name here, and the function returns WHICH tables carry provenance rather
    than only a count, so adding a third spelling shows up as a changed list instead of silence.

    The agreement key is the point of the union. Two tables describing the same 24 sessions is only
    a cross-check if they concur; if they diverged, the union would be a pile of claims rather than
    corroboration, and the paper's "28 distinct commits" would be unsafe. They concur exactly.

    One genuine finding from the first pass survives: the three ``on-gpu/env.json`` files each carry
    a ``git_head``, so a directory-level claim reads as true, but it is ONE byte-identical value and
    it is the commit the snapshot was CURATED at. It dates the curation, not any run, and is not
    where the per-session figure comes from. Pinned so it is never re-read as per-session
    provenance.

    (The narrower trap is also real and also cost a wrong answer: grepping column names for ``head``
    matches ``n_heads`` in ``baselines.csv`` and ``block_latency.csv``. Match full names, not
    substrings, in both directions.)
    """
    sessions: set[str] = set()
    for name in _ON_GPU_FILES:
        rows = _read(ROOT / "experiments" / name)
        if rows and "session" in rows[0]:
            sessions |= {r["session"] for r in rows}
    # Exact column names, never substrings, and EVERY known spelling of the same fact.
    _SPELLINGS = ("commit", "git_head")
    carriers: dict[str, str] = {}
    covered: dict[str, dict[str, str]] = {}
    for name in _ON_GPU_FILES:
        rows = _read(ROOT / "experiments" / name)
        if not rows or "session" not in rows[0]:
            continue
        for col in _SPELLINGS:
            if col in rows[0]:
                carriers[name] = col
                for r in rows:
                    if r[col].strip():
                        covered.setdefault(name, {})[r["session"]] = r[col].strip()
    per_table = {n: set(v) & sessions for n, v in covered.items()}
    union = set().union(*per_table.values()) if per_table else set()
    # Do the two tables agree where they overlap? A union of disagreeing sources is not evidence.
    names = sorted(covered)
    overlap = set(covered[names[0]]) & set(covered[names[1]]) & sessions
    agree = all(
        covered[names[0]][s].startswith(covered[names[1]][s])
        or covered[names[1]][s].startswith(covered[names[0]][s])
        for s in overlap
    )
    # One canonical commit per session, then compare at a common length. The two carriers record
    # the SAME commit at DIFFERENT SHA lengths, so a naive set over both tables counts each
    # overlapping session twice and returns 52 for 28 sessions -- a "distinct commits" figure
    # larger than the session count, which is the tell that two spellings are being double-counted.
    canonical = {s: min((t[s] for t in covered.values() if s in t), key=len) for s in union}
    width = min(len(v) for v in canonical.values())
    commits = {v[:width] for v in canonical.values()}
    env_heads = {
        json.loads((ROOT / "experiments" / d / "on-gpu/env.json").read_text())["git_head"]
        for d in ("bug_injection", "latency", "portability")
    }
    return {
        "curated sessions": len(sessions),
        "placeable in the tree's history": len(union),
        "with no commit under any spelling": sorted(s.split("-")[1] for s in sessions - union),
        "carriers, by exact column name": dict(sorted(carriers.items())),
        "coverage per carrier": {n: len(v) for n, v in sorted(per_table.items())},
        "the two carriers overlap on this many sessions": len(overlap),
        "...and agree on every one of them": agree,
        "distinct commits over the placeable sessions": len(commits),
        "the three env.json git_heads are ONE shared curation commit": len(env_heads) == 1,
    }


def _reasoning_per_call_matrix() -> dict[str, int]:
    """Reasoning tokens per API call by gate arm, over BOTH committed matrices.

    Sec.5.5's confound paragraph also quotes 7,729 vs 15,499, which is the 12-run GPU session
    (``_g4loop_reasoning_per_call``) and a 2.0x ratio. This is the same quantity over the 96-run
    plus 12-run CSVs: a 1.46x ratio in the same direction. Both are real, they are DIFFERENT
    POPULATIONS, and the paper attributes each. This one exists because it is the one a reader can
    recompute from committed files, which the session figure needs ``gpu/out/`` to reproduce.
    """
    totals: dict[str, list[int]] = {}
    for name in ("ablation/ablation.csv", "ablation/ablation_block.csv"):
        for row in _rows(name):
            acc = totals.setdefault(row["gates"], [0, 0])
            acc[0] += int(row["reasoning_tokens"] or 0)
            acc[1] += int(row["api_calls"] or 0)
    return {arm: round(tok / calls) for arm, (tok, calls) in sorted(totals.items())}


def _abort_rate_per_call() -> dict[str, tuple[int, int]]:
    """Reasoning-only aborts as a fraction of MODEL CALLS, per task.

    This is the quantity the retry bound was derived from, so it is per call and not per run. The
    numerator counts runs whose terminal reason is the empty-content abort; the denominator is
    every API call the arm made. Sec.5.5 turns these into p^3 (the chance two retries still lose a
    step) and the paper's point is that 0.55 on the block does not come down far enough.
    """
    out: dict[str, tuple[int, int]] = {}
    for key, name in (
        ("qkv_proj", "ablation/ablation.csv"),
        ("attention_block", "ablation/ablation_block.csv"),
    ):
        rows = _rows(name)
        aborts = sum(r["reason"].startswith("model returned no content") for r in rows)
        out[key] = (aborts, sum(int(r["api_calls"] or 0) for r in rows))
    return out


def _retry_policy_has_not_run() -> tuple[set[str], set[str]]:
    """(driver digests in the committed matrices, values in the four retry columns).

    Sec.5.5 claims the retry policy has NOT been measured, and this is what backs it: every row
    carries the pre-retry digest and all four retry columns are empty. ``driver.py``'s own
    comparability rule says a run at a different digest cannot be pooled with these, so if this
    check ever fires with a new digest the retry paragraph is describing an outcome rather than a
    projection and must be rewritten, not re-stamped.
    """
    digests: set[str] = set()
    cells: set[str] = set()
    for name in ("ablation/ablation.csv", "ablation/ablation_block.csv"):
        for row in _rows(name):
            digests.add(row["driver_sha256"])
            cells.update(row[c] for c in ("attempts", "retries", "retry_kinds", "max_retries"))
    return digests, cells


def _curated_tables_declared_but_unread() -> dict[str, object]:
    """Two curated tables were DECLARED as artifacts and read by no check. This reads them.

    ``_ON_GPU_FILES`` lists every curated GPU table so a reader auditing which tables the paper
    depends on can see them all -- but declaring a file is not checking it, and two of them had no
    accessor at all: ``block_g4.csv`` (312 rows, behind Sec.5.4 and Sec.6) and
    ``qkv_baselines.csv``.
    The paper's block-G4 figures ARE guarded, by ``_block_g4_by_region`` reading the ``gpu/out/``
    session trees directly, so nothing was unchecked -- but the CURATED COPY could drift from the
    sessions it was curated from and no check would notice. That is the same shape as the
    ``--source results`` blindness fixed earlier today: a declaration that reads as coverage.

    Provenance is pinned AS SETS, which is the mechanism rather than the decoration. A simulator
    artifact copied over this one flips ``oracle_execution`` to ``cpu-simulator`` and
    ``oracle_simulated`` to ``True``, and both singleton sets fail. Shaped durably: the curated
    tables are frozen at the 150004 cutoff, so a new session cannot move these without a deliberate
    re-curation, which is exactly when the paper should be re-read.
    """
    g4 = _on_gpu("latency/on-gpu/block_g4.csv")
    qkv = _on_gpu("latency/on-gpu/qkv_baselines.csv")
    return {
        "block_g4 rows": len(g4),
        "block_g4 sessions": len({r["session"] for r in g4}),
        "block_g4 regions": sorted({r["region"] for r in g4}),
        "every block_g4 row is a device oracle, not a simulator": (
            {r["oracle_execution"] for r in g4},
            {r["oracle_simulated"] for r in g4},
        )
        == ({"device"}, {"False"}),
        "every block_g4 row reports zero mismatches": {r["mismatched"] for r in g4} == {"0"},
        # The curated single-session snapshot. The 36-session population behind Sec.A.8's band is a
        # DIFFERENT read (`_qkv_baselines_across_sessions` globs gpu/out/); this is the one copy a
        # reader of experiments/ sees, and it is pinned so the two cannot silently disagree.
        "qkv_baselines rows": len(qkv),
        "qkv_baselines: compile is slower than eager at every shape": all(
            float(r["compile_vs_eager"]) <= 1.0 for r in qkv
        ),
        "qkv_baselines is exact at every shape": {r["max_abs_err"] for r in qkv} == {"0.0"},
    }


def _admission_path_is_fail_closed() -> dict[str, object]:
    """Sec.3: the harness cannot write an admission it did not decide. A SOURCE fact, like the
    ``driver.py imports explain`` check -- it pins a property of the code, not a measurement.

    Everything downstream trusts ``diagnostics/latest.json``: six probe-and-read loops across
    ``experiments/`` and ``gpu/`` read its ``verdict`` and nothing else. Two audits of those loops
    found eight places where absence was scored as a decided outcome, so the obvious question is
    whether the file they trust has the same defect. It does not, and the reason is structural
    rather than disciplined:

    * ``_admit`` takes NO ``diagnostics`` parameter. An admitted report carrying diagnostics is not
      something the code declines to write -- it is not expressible.
    * ``_reject`` takes ``diagnostics`` as a REQUIRED POSITIONAL. A rejection without them is not
      expressible either.
    * G4 fails closed in both directions: ``_oracle_unavailable`` rejects BEFORE any comparison when
      the host cannot run the oracle, and an empty comparison rejects AFTER with ``D-UNAVAILABLE``.
      A non-decision is encoded as a rejection whose code says it was not decided, and that code is
      distinct from ``D-MISMATCH``, so no consumer reading only ``codes`` can confuse "wrong" with
      "unknown".

    The per-site guard precedence for G0-G3 was verified by reading rather than by AST: each of the
    four admits at 706/746/785/841 is the else-branch of ``if g0:``/``if g1:``/``if g2:``/``if g3:``
    at 695/736/774/825, where ``gN`` is that gate's own diagnostic list. Pinned here are the facts a
    refactor could silently break; the line numbers are in this docstring so a reader can re-check
    the branch structure, which is the part no assertion covers.

    THE ONE EXCEPTION IS REAL AND IS G5. ``check.py:1111`` admits at ``gate: timing`` for any
    non-CUDA backend having timed nothing, and a cost model that raises still admits. That is
    policy (agent-contract Sec.6), it is labelled three ways (``estimated``/``measured``/``source``
    plus a verbatim reason), and ``experiments/trn2_device/fallback/`` exhibits it:
    ``verdict: admitted`` with ``measured: False``, ``source: cost-model``. It is
    counted here rather than excused, because an admission that timed nothing is exactly the shape
    this paper criticizes in other people's work.
    """
    source = (ROOT / "src/nomad/harness/check.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in {"_admit", "_reject"}
    }
    admit, reject = funcs["_admit"], funcs["_reject"]
    calls: dict[str, int] = {}
    unavailable_in_reject = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"_admit", "_reject"}:
                calls[node.func.id] = calls.get(node.func.id, 0) + 1
            if node.func.id == "_reject" and "D-UNAVAILABLE" in ast.dump(node):
                unavailable_in_reject = True
    return {
        "an admitted report cannot carry diagnostics: _admit has no such parameter": (
            "diagnostics" not in {a.arg for a in admit.args.args + admit.args.kwonlyargs}
        ),
        "a rejection must carry them: _reject takes diagnostics positionally": (
            "diagnostics" in {a.arg for a in reject.args.args}
        ),
        "_admit call sites": calls.get("_admit", 0),
        "G4 encodes a non-decision as a rejection carrying D-UNAVAILABLE": unavailable_in_reject,
        "G5 admits without timing for non-CUDA backends (policy, labelled)": (
            'if backend != "cuda":' in source
        ),
    }


def _occupancy_is_absent_not_guessed() -> dict[str, object]:
    """Sec.6 and the Limitations appendix: the ``occupancy_hint: 774`` bug, and that it is FIXED.

    This entry was UNCHECKABLE and the paper had gone stale behind it in the WORST direction for a
    paper about honesty -- it confessed a defect as "a live bug" that had already been repaired, so
    a reader checking our own confession would find it false. Running ``nomad cost`` on a fresh
    ``trn2`` workspace reports ``occupancy_hint: null``.

    The arithmetic is pinned because the paper quotes it: 29360128 (SBUF capacity, ``trn2.yaml``)
    over 37888 (the region's scratch footprint) floors to 774. Both operands are still live -- the
    footprint is still REPORTED, correctly, because a footprint is a footprint fact -- so the check
    confirms the ratio is still computable and still not reported.

    THE BLAST-RADIUS FACT IS THE ONE WORTH PINNING. The paper told readers to discount every
    ``trn2`` cost-model figure. ``occupancy_hint`` has no consumer anywhere in ``src/``: it is a
    reported field, never passed to ``constructs``, which is what computes the rollup. So no time
    estimate could have carried it and the remedy was broader than the defect. That is a structural
    property a refactor could quietly undo by wiring occupancy into the estimate, which is exactly
    when someone would need to re-read this paragraph.
    """
    model = (ROOT / "src/nomad/cost/model.py").read_text(encoding="utf-8")
    spec = (ROOT / "src/nomad/devices/trn2.yaml").read_text(encoding="utf-8")
    tree = ast.parse(model)
    occupancy = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_occupancy"
    )
    body = ast.get_source_segment(model, occupancy) or ""
    guard = body.index("return None")
    ratio = body.index("capacity_bytes //")
    consumers = [
        path
        for path in (ROOT / "src/nomad").rglob("*.py")
        if "occupancy_hint" in path.read_text(encoding="utf-8")
    ]
    return {
        "the quoted ratio still floors to the published figure": 29360128 // 37888,
        "trn2.yaml still omits workers_per_unit_max on purpose": (
            "workers_per_unit_max" in spec and "workers_per_unit_max:" not in spec
        ),
        "absence returns null BEFORE any capacity ratio is formed": guard < ratio,
        "the whole repo reports occupancy_hint in exactly one place": len(consumers),
        "that place is the cost model, so nothing consumes it": [p.name for p in consumers],
        "constructs() -- which computes the rollup -- is not given it": (
            "occupancy"
            not in (
                ast.get_source_segment(
                    model,
                    next(
                        n
                        for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef) and n.name == "constructs"
                    ),
                )
                or ""
            )
        ),
    }


def _fused_g4_floor_on_silicon() -> dict[str, object]:
    """Sec.3 and Sec.5.2: the derived G4 floor as the GPU measured it. Was UNCHECKABLE for no good
    reason -- the evidence is a COMMITTED log, so the figures are as frozen as any CSV here; the
    script just was not reading it. Parsed from the one dict the run printed.

    The number that carries the argument is the RATIO, not the floor. 0.125 of a 0.34662 bound is
    0.36 of it, and a constant picked to go green would have sat just above 1.0 of it. That is what
    makes this an anti-fitting argument rather than a tolerance that happens to pass, so the ratio
    is pinned here as its own entry instead of being left for a reader to divide.

    DELIBERATELY NOT PINNED: the CPU cost model's ~0.344 prediction, which the same log records.
    The floor is operand-dependent, the two runs used different operands, and 12 draws at this shape
    span 0.3328-0.3640 (stdev 2.4%), so two figures 0.76% apart is a third of one stdev -- it cannot
    distinguish "the model is right" from "both drew from one distribution". The paper dropped that
    corroboration on purpose; re-adding it here would smuggle it back in through the guard.
    """
    path = ROOT / "gpu/out/20261215-031522-DESKTOP-B4P9GC3/fused-difftest-evidence.log"
    line = next(ln for ln in path.read_text(encoding="utf-8").splitlines() if "atol_floor" in ln)
    ev = ast.literal_eval(line[line.index("{") :])
    row = ev["results"][0]
    return {
        "atol_floor, to the 5 significant figures the paper quotes": round(ev["atol_floor"], 5),
        "max_abs_err": ev["max_abs_err"],
        "max_abs_err as a fraction of the derived bound": round(
            ev["max_abs_err"] / ev["atol_floor"], 2
        ),
        "elements that missed the old 2e-2 constant": ev["mismatched_at_the_old_2e-2_constant"],
        "the worst |ref| among those": round(ev["max_abs_ref_among_those"], 3),
        "rms |ref|": round(ev["rms_abs_ref"], 1),
        "max |ref|": ev["max_abs_ref"],
        "the shape binding, normalized axis included": row["shape"],
        "at the derived floor the row passes with zero mismatches": (
            row["ok"] is True and row["mismatched"] == 0
        ),
        "the floor is used, not merely computed: atol_used == atol_floor": (
            ev["atol_used"] == ev["atol_floor"]
        ),
    }


def _v_equiv_declared_incompleteness() -> dict[str, object]:
    """Sec.3 and Appendix: V-EQUIV's three incompletenesses, pinned as a SOURCE fact.

    This was one of the numbers this file declined to verify, and auditing it found the paper
    describing a NARROWER skip class than the code has. Sec.3 said "more than one opaque
    *transcendental* factor"; ``Algebra.opaque_degree`` counts every atom whose payload kind is not
    ``elem``, which is ``exp``, ``rsqrt``, a reciprocal by a non-constant AND a ``max``.
    Understating
    your own incompleteness is the failure mode Sec.4 is about, so the paper now names all three
    kinds and ``equiv.py``'s own Skip message does too -- it had said "two transcendental results",
    which is wrong for ``recip*recip``.

    What is pinned here is the structure a refactor could silently break; the CONSEQUENCE (a
    degree-2
    difference is declined rather than reported) is asserted by
    ``test_a_difference_carrying_two_opaque_factors_is_declined_rather_than_reported``, which the
    sibling degree test did not cover -- it pinned the degree and left the use of it to a comment.

    The ordering fact matters and is not cosmetic: the degree gate runs BEFORE ``has_max``, so a
    term
    with two ``max`` factors is declined by this branch and reads its message, which is why the
    message has to name ``max``.
    """
    source = (ROOT / "src/nomad/verifier/equiv.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    degree = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "opaque_degree"
    )
    gate = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and "opaque_degree" in ast.dump(node.test)
    )
    raised = gate.body[0]
    message = ast.dump(raised)
    return {
        "opaque_degree counts every non-element atom, so a max counts too": (
            '!= "elem"' in ast.get_source_segment(source, degree)
        ),
        "the threshold is more than one opaque factor in one product term": (
            "> 1" in ast.get_source_segment(source, gate.test)
        ),
        "a difference above the threshold raises Skip, so it is never reported": (
            isinstance(raised, ast.Raise)
            and isinstance(raised.exc, ast.Call)
            and getattr(raised.exc.func, "id", None) == "Skip"
        ),
        "its message names all three opaque kinds": all(
            kind in message for kind in ("transcendental", "reciprocal", "max")
        ),
        "the degree gate runs before the has_max decline": (
            source.index("opaque_degree(got)") < source.index("has_max(got)")
        ),
        "dtype, a declared dtype and the final rounding are all the identity": (
            "are all treated as the identity" in source
        ),
        "agreement is decided for one shape, not proved for every shape": (
            "not a proof for every shape" in source
        ),
    }


def _ablation_t10_crosscheck() -> dict[str, object]:
    """Sec.5.5: T10's 12 final documents re-gated through the full static stack, token-free.

    The defect class is NOT new -- the 33-document cross-check in the same section already reports
    malformed slot names as 12 of its 15 G1 rejections. Three things here are: the rate is 12 of 12
    rather than 15 of 33, it is the same defect in every run and seed of both arms, and this is the
    population that had a real difftest in the loop, so the comparison "59 D-MISMATCH repaired it
    zero times, G1 names it in five diagnostics" is made on ONE set of documents instead of across
    two experiments. T10 carries its own driver_sha256, so it is never pooled with the 33.

    Shaped to be durable: counts, a unanimity predicate and an exact code multiset, none of which a
    re-run can move while the artifact is fixed. The per-spelling tally is a dict rather than a
    range because the spellings are a closed set of four in this population, not a sample.

    REPRODUCING IT NEEDS A STEP, recorded in the provenance JSON beside the CSV: the workspaces must
    be copied and each copy's ``run.json`` have ``created`` and ``checks_used`` reset, because
    ``harness/check.py:630`` measures the wall-clock budget from workspace CREATION and every
    archived session is past its 120-minute limit. An earlier attempt without that got verdicts for
    3 of 6 runs and read the difference as a property of the documents; it was the clock. Those two
    fields gate WHETHER a check runs, not what it decides, and ``document_changed`` is ``yes`` on
    all 12 rows, so what was judged is the agent's own document.
    """
    rows = _rows("ablation/ablation_t10_crosscheck.csv")
    codes: dict[str, int] = {}
    slots: dict[str, int] = {}
    for row in rows:
        for code in (row["crosscheck_first_rejecting_codes"] or "").split("|"):
            if code:
                codes[code] = codes.get(code, 0) + 1
        message = row["reason"] or ""
        if message.startswith("slot '"):
            slots[message.split("'")[1]] = slots.get(message.split("'")[1], 0) + 1
    return {
        "runs": len(rows),
        "every ladder ran (no harness_error)": not any(
            "harness_error" in (r["crosscheck_ladder"] or "") for r in rows
        ),
        "every document is the agent's own": {r["document_changed"] for r in rows} == {"yes"},
        "rejected at G1 by the full stack": sum(
            1 for r in rows if r["crosscheck_first_rejecting_gate"] == "G1"
        ),
        "codes, with multiplicity": codes,
        "S-CAPABILITY per run": sorted(
            {
                sum(
                    1
                    for c in (r["crosscheck_first_rejecting_codes"] or "").split("|")
                    if c == "S-CAPABILITY"
                )
                for r in rows
            }
        ),
        "malformed slot spellings": slots,
    }


def _ablation_t10() -> dict[str, object]:
    """T10: the retry policy measured as a control, 6 seeds per arm, one knob varied.

    This is the counterpart to ``_retry_policy_has_not_run`` above, and the two must be read
    together or they look contradictory. That guard says the retry columns are empty across
    ``ablation.csv`` and ``ablation_block.csv``, and it still passes -- the 108 rows the matrix
    figures come from are all pre-retry and cannot be pooled with these. What changed is the
    *implicature*: the policy HAS now run on hardware, so Sec.5.5 may no longer say "none of it has
    run". Three populations have run it (``gen2b``, ``mt65536``, and this); none of them is the
    matrix.

    The first key is the design claim and the reason this table is worth having at all. A control is
    only a control if one knob moved, and that is checked here mechanically over thirteen columns
    rather than asserted in prose -- an earlier generation of this project compared arms that
    differed in ``max_steps`` and ``target_gate`` as well, and the paper had to carry a caveat
    saying so.

    ``survived`` is ``agent_status == "max-steps"``: the run exhausted its step budget instead of
    dying on an unusable reply. It is NOT a success -- ``admitted`` is False in all 12 -- which is
    the whole point of returning both. **Retries buy survival and do not buy repairs.** The two
    halves are deliberately in one dict so neither can be quoted without the other.
    """
    rows = _rows("ablation/ablation_t10.csv")
    held = (
        "cell",
        "mode",
        "gates",
        "task",
        "start",
        "device",
        "model",
        "prompt_arm",
        "driver_sha256",
        "target_gate",
        "max_steps",
        "max_tokens",
        "start_sha256",
    )
    per_arm: dict[str, object] = {}
    for arm in ("0", "2"):
        a = [r for r in rows if r["max_retries"] == arm]
        kinds = {k.split("x")[0] for r in a for k in (r["retry_kinds"] or "").split(";") if k}
        per_arm[arm] = {
            "runs": len(a),
            "survived (max-steps, not success)": sum(
                1 for r in a if r["agent_status"] == "max-steps"
            ),
            "died on an unusable reply": sum(1 for r in a if r["agent_status"] == "agent-error"),
            "retries": sum(int(r["retries"] or 0) for r in a),
            "retry kinds": sorted(kinds),
        }
    codes: dict[str, int] = {}
    for r in rows:
        for code, n in re.findall(r"([A-Z]-[A-Z]+)x(\d+)", r["in_loop_codes"] or ""):
            codes[code] = codes.get(code, 0) + int(n)
    return {
        "max_retries is the ONLY column that varies": sorted(
            c for c in held + ("max_retries",) if len({r[c] for r in rows}) > 1
        ),
        "rows": len(rows),
        "by arm": per_arm,
        # 0 of 12, at a driver digest the matrix does not share. Do NOT pool this with the earlier
        # 0 of 7 to claim 0 of 19 -- different driver, and the pooling rule is the same one that
        # keeps ablation_t10.csv out of ablation.csv.
        "admitted, over both arms": sum(1 for r in rows if r["admitted"] == "True"),
        "loop admissions, over both arms": sum(int(r["loop_admissions"] or 0) for r in rows),
        # The agent was shown real hardware mismatches, repeatedly, and repaired none. Counted with
        # multiplicity: `in_loop_codes` encodes `CODExN`, so a plain substring count returns the
        # number of RUNS carrying the code (12) rather than the number of codes (59). That is an
        # easy off-by-5x and it is the reason this is pinned here rather than recomputed in prose.
        "in-loop codes, with multiplicity": dict(sorted(codes.items())),
        "in-loop checks": sum(int(r["in_loop_checks"] or 0) for r in rows),
    }


def _agent_diagnostic_locality() -> dict[str, object]:
    """Sec.5.5: the loop acts on diagnostics that name a node and cycles on ones that do not.

    This is the mechanism behind 0-of-12, and every element of it is read from artifacts rather
    than argued. Four things are pinned.

    **The pointer asymmetry**, which is the whole claim. ``D-MISMATCH`` is emitted at ``/body`` --
    the entire region body -- so it tells the agent THAT the numbers are wrong and never WHERE;
    ``L-TEMPLATE`` is emitted at a specific node. If a future change gives ``D-MISMATCH`` a real
    pointer this check fires, which is correct: the paper's explanation would no longer apply and
    its prediction (the repair rate moves off zero) would be testable instead of pending.

    **Convergence on the located form.** The staged spelling ``a: A[kt]`` + ``stages: 2`` is what
    ``cuda/tiled_gemm.py`` demands at that pointer, and it is a two-line edit. Counting final
    documents in that form measures whether the located diagnostic was acted on at all.

    **The regressions, which need an ORDER and so cannot come from the curated CSV.**
    ``ablation_t10.csv`` carries a code TALLY per run; a tally cannot distinguish
    ``L -> D`` from ``D -> L``, and the direction is the finding. Hence ``log.jsonl``. Note the
    post-run probe must be stripped and its LENGTH VARIES -- five records for an admitted run
    (the full ladder) against three for one that dies -- so a fixed ``[:-3]`` silently corrupts the
    sequence. It is split at the probe's re-entry into ``parse`` instead; getting this wrong once
    made the control arm look like it regressed in every run.

    **The control, with its confound recorded in the same dict.** The ``full`` arm shows no gate
    regression, but it also ADMITS in five of six, so no oscillation could have arisen there
    whatever its pointers were. Both numbers are returned so the confound cannot be dropped when
    the control is quoted -- Sec.5.5 states it explicitly.
    """
    ladder = {"parse": 0, "static": 1, "verify": 2, "lower": 3, "difftest": 4, "timing": 5}

    def _in_loop(records: list[dict]) -> list[dict]:
        checks = [r for r in records if "submission" in r and "gate" in r]
        cut = len(checks)
        for i in range(len(checks) - 1, -1, -1):
            if checks[i]["gate"] == "parse":
                cut = i
                break
        return checks[:cut]

    def _runs(session: str, arm_dir: str, glob: str) -> dict[str, list[dict]]:
        base = _session_path(session, arm_dir)
        found = sorted(p for p in base.glob(glob) if (p / "log.jsonl").is_file())
        if not found:
            raise FileNotFoundError(f"no workspaces under {base.relative_to(ROOT)}/{glob}")
        return {
            f"{arm_dir}/{p.name}": [
                json.loads(line)
                for line in (p / "log.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for p in found
        }

    t10: dict[str, list[dict]] = {}
    for arm in ("retries0", "retries2"):
        t10.update(_runs(_SESSION_T10, f"{arm}/agentws", "graph-tests-only-scratch-sm86-s*"))

    regressed = deep = deep_regressed = 0
    for records in t10.values():
        gates = [ladder[r["gate"]] for r in _in_loop(records)]
        back = any(gates[i + 1] < gates[i] for i in range(len(gates) - 1))
        regressed += back
        if len(gates) >= 4:
            deep += 1
            deep_regressed += back

    # Archived diagnostic pointers, by code, over the whole T10 session.
    pointers: dict[str, set[str]] = {}
    for path in sorted((ROOT / _SESSION_T10).glob("**/diagnostics/*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload if isinstance(payload, list) else payload.get("diagnostics", [])
        for item in items:
            if isinstance(item, dict) and item.get("code"):
                pointers.setdefault(item["code"], set()).add(str(item.get("pointer")))

    staged = 0
    for arm in ("retries0", "retries2"):
        for path in sorted(
            _session_path(_SESSION_T10, f"{arm}/agentws").glob(
                "graph-tests-only-scratch-sm86-s*/kernels/*.pkir.yaml"
            )
        ):
            text = path.read_text(encoding="utf-8")
            staged += bool(re.search(r"a:\s*[\"']?\w+\[kt\]", text)) and "stages:" in text

    driver_src = (ROOT / "src/nomad/agent/driver.py").read_text(encoding="utf-8")

    control: dict[str, object] = {}
    for arm in ("full", "tests-only"):
        runs = _runs(_SESSION_G4LOOP, "agentws", f"graph-{arm}-scratch-sm86-s*")
        backs = admits = ends_at_difftest = 0
        for records in runs.values():
            loop = _in_loop(records)
            gates = [ladder[r["gate"]] for r in loop]
            backs += any(gates[i + 1] < gates[i] for i in range(len(gates) - 1))
            admits += any(r["exit"] == 0 for r in loop)
            ends_at_difftest += bool(loop) and loop[-1]["gate"] == "difftest"
        control[arm] = {
            "runs": len(runs),
            "regressed": backs,
            "admitted": admits,
            "ending at difftest": ends_at_difftest,
        }

    # ARCHIVED diagnostic records, which are NOT the in-loop multiplicity and must never be quoted
    # for it. `_ablation_t10` counts 59 D-MISMATCH and 23 L-TEMPLATE from the step ledger -- how
    # many times the loop was told something -- while `diagnostics/latest.json` is a single rolling
    # file per workspace, so what survives to the end of the session is 23 D-MISMATCH and 1
    # L-TEMPLATE. Sec.5.5 quotes both and they sit four lines apart, and the in-loop L-TEMPLATE
    # count is ALSO 23, which is a coincidence between two unrelated quantities and exactly the
    # kind of collision that gets transcribed into the wrong sentence. Pinned here so it cannot.
    archived: dict[str, int] = {}
    for report in sorted((ROOT / _SESSION_T10).rglob("diagnostics/latest.json")):
        try:
            payload = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for diag in payload.get("diagnostics") or []:
            code = str(diag.get("code", ""))
            archived[code] = archived.get(code, 0) + 1

    return {
        # The asymmetry. A set per code: D-MISMATCH must be {/body} and nothing else.
        "D-MISMATCH pointers": sorted(pointers.get("D-MISMATCH", set())),
        "L-TEMPLATE pointers": sorted(pointers.get("L-TEMPLATE", set())),
        "archived diagnostic records by code (NOT the in-loop count)": archived,
        "T10 runs": len(t10),
        "final documents in the staged form L-TEMPLATE asks for": staged,
        "runs with a D-MISMATCH -> L-TEMPLATE regression": regressed,
        "runs reaching a 4th in-loop check": deep,
        "...of those, how many regressed": deep_regressed,
        # Control AND confound together, deliberately.
        "control session 041620, by arm": control,
        # `explain` carries repair text for the semantic codes and the driver never imports it, so
        # none of it reaches the model. Checked as a source fact because Sec.5.5 asserts it.
        "driver.py imports explain": "explain" in driver_src,
    }


def _latency_reasons_on_gpu() -> set[str]:
    """The distinct non-empty reason strings in the GPU host's copy of the block-latency table.

    Table 5 quotes Host B verbatim in its caption, exactly as it quotes Host A, but only Host A was
    pinned -- so Host B's quote went two generations stale unnoticed (it still read "PKIR v0.1
    lowers only single linear regions ... S-UNSUPPORTED" after the artifact had twice moved on).
    Pinning both is the fix. Host B's current string is itself now false in two clauses, which the
    caption says: as scaffolded the block is rejected at G2 by V-EQUIV rather than at G3, and the
    column it calls fillable was not, because the block reached G4 and was rejected. That string is
    the latency track's to regenerate; this check only stops the paper from misquoting it.
    """
    rows = _on_gpu("latency/on-gpu/block_latency.csv")
    return {row["reason"] for row in rows if row["reason"]}


def _qkv_baselines_across_sessions() -> dict[str, object]:
    """compile-vs-eager over EVERY committed session that measured it, not one curated triple.

    Returns the per-shape range, the range of per-session geomeans, and whether the
    1000x1000x3000 binding is byte-identical in all of them. Sec.5.4 quotes ranges from this.

    This replaces a pin on one session's 0.448/1.000/0.453. That pin was correct and traceable --
    it is session 20261215-044007, curated -- but it was brittle in a way the paper could not
    defend: a reviewer asking "is 0.448 reproducible?" got no answer from it, and re-curating to
    any other session would have broken it for no reason the paper could state. Across sessions the
    question has a good answer, and the *drift* carries a result the single triple could not.

    The identity at 1000x1000x3000 is compared as raw STRINGS, not parsed floats, because the claim
    is that both paths agree to the last digit -- the signature of one cuBLAS kernel plus timer
    quantization -- and parsing would hide exactly the digits that make the point.

    Worth knowing when reading Sec.5.4: of the superseded triple, 0.448 and 1.000 sit well inside
    their ranges, but 0.453 is high on the small shape, so quoting that one alone flattered
    torch.compile on the binding whose spread is widest. The range says so; the single session
    could not.

    State that carefully, because two different quantities get called the same thing. Over the 25
    sessions at M1-K64-N64 the spread is 0.3469-0.6131 and 0.453 sits:

        - at the 88th PERCENTILE of the distribution -- only 3 of 25 observations are above it;
        - at 52% of the way along the RANGE, min to max.

    Those are not the same number and only the first is a percentile. An earlier correction to this
    comment proposed "63rd percentile", which is the range position wearing the distribution's name;
    on the measure the word denotes, the original "near the TOP" was substantially right and the
    proposed fix would have weakened a true statement. What was actually stale was the BOUND: the
    old 0.468 max predates session 064005's 0.5145, which session 133005's 0.5495 has now displaced
    in turn. Note that BOTH figures above fell when it did, and the range position fell further --
    0.453 did not move, the ceiling above it did.

    Quote the spread as a FLOOR, not as the extent. It has widened on four successive refreshes --
    32% -> 45% -> 48% -> 58% -- so the current figure bounds what we have seen rather than what the
    quantity does.

        A FIFTH widening landed on session 200011 at 0.6131, taking this shape 58% -> 77% and the
        geomean ceiling 0.6365 -> 0.6417. It is the second time the band was 'settled' and then was
    not, which is now the most-repeated finding in this paper rather than an anomaly in it.

    A SIXTH landed one session later, on 201011, and it is the more instructive of the two: the
    GEMM went 0.5013 -> 0.7795 (59% -> 147%) because `eager_ms` hit 1.77x its median, the highest
    of every session, while `compile_ms` sat at 1.01x its own. The fifth moved the compile side
    (154008, 1.54x) and the sixth moved the eager side, so the two excursions point in OPPOSITE
    directions and neither implicates the kernel. That is why the published floor for 'compile is
    slower' had to fall from 2.0x to 1.3x: in one session eager was simply having a bad run.

    Do NOT read the fourth widening as confirming the third. When 0.5495 arrived this comment was
    briefly rewritten to claim the series had predicted it, which was an overstatement in our own
    favour and is withdrawn: session 133005's eager at this binding ran 1.98x its cross-sweep median
    while its compile ran only 1.40x, so the ratio rose because the BASELINE degraded further than
    the compiled path. The two GEMM bindings in that same session are normal. That is a loaded host,
    not the quantity drifting, and the paper now attributes it. The honest series is three widenings
    plus one excursion. Note which way the error went: the tempting story was the one that made our
    "not converged" caveat look prescient.

    The GEMM shape, by contrast, has returned a bit-identical 1.000 in all 25 sessions, and the
    large shape has not moved since session 17; only this binding is still moving.

    Two sources are read and cross-checked: the session directories, and the curated
    ``latency/on-gpu/compile_sessions.csv`` that transcribes them with per-row provenance. The
    agreement asserted is PER SESSION, not between the two ranges, because the curated file is a
    transcription of a subset and legitimately lags by a session or two -- it did when this was
    written. Comparing ranges would turn "curation has not caught up yet" into a failure, which is
    not an error; comparing the sessions it does carry catches the thing that would be, a row
    transcribed wrongly. A session the curated file has never heard of is not an error here; a
    session it disagrees with is.
    """
    paths = sorted((ROOT / "gpu/out").glob("*/qkv_baselines.csv"))
    assert len(paths) >= _N_QKV_BASELINE_SESSIONS_FLOOR, (
        f"only {len(paths)} sessions measured qkv baselines, below the recorded floor of "
        f"{_N_QKV_BASELINE_SESSIONS_FLOOR}: sessions do not disappear, so either gpu/out has been "
        f"pruned or the glob has stopped matching -- Sec.5.4's n is no longer supported"
    )
    curated: dict[tuple[str, str], float] = {
        (row["session"], row["shape"]): float(row["eager_over_compile"])
        for row in _on_gpu("latency/on-gpu/compile_sessions.csv")
    }
    ratios: dict[str, list[float]] = {}
    geomeans: list[float] = []
    identical = True
    for path in paths:
        rows = _read(path)
        for row in rows:
            ratios.setdefault(row["shape"], []).append(float(row["compile_vs_eager"]))
            if row["shape"] == "M1000-K1000-N3000":
                identical = identical and row["eager_ms"] == row["compile_ms"]
        geomeans.append(
            math.exp(statistics.fmean(math.log(float(r["compile_vs_eager"])) for r in rows))
        )
    checked = 0
    for path in paths:
        session = path.parent.name
        for row in _read(path):
            key = (session, row["shape"])
            if key not in curated:
                continue
            mine = round(float(row["compile_vs_eager"]), 3)
            theirs = round(curated[key], 3)
            assert mine == theirs, (
                f"{session} {row['shape']}: the session directory says {mine} but the curated "
                f"compile_sessions.csv says {theirs} -- one is a bad transcription, and the "
                f"paper must not quote a range built on it"
            )
            checked += 1
    assert checked >= 3, f"cross-check matched only {checked} rows; the session key stopped joining"

    outside = {
        shape: sorted(v for v in vals if not (lo <= v <= hi))
        for shape, vals in sorted(ratios.items())
        for lo, hi in [_QKV_PUBLISHED_RANGES[shape]]
    }
    geo_outside = sorted(
        round(g, 4)
        for g in geomeans
        if not (_QKV_PUBLISHED_GEOMEAN[0] <= round(g, 4) <= _QKV_PUBLISHED_GEOMEAN[1])
    )
    return {
        "sessions at or above the recorded floor": len(paths) >= _N_QKV_BASELINE_SESSIONS_FLOOR,
        "shapes measured": tuple(sorted(ratios)),
        "values outside the published per-shape ranges": {k: v for k, v in outside.items() if v},
        "geomeans outside the published range": geo_outside,
        "1000x1000x3000 byte-identical in EVERY session": identical,
    }


def _trn2_torch_baseline() -> dict[str, object]:
    """Sec.5.3's torch-on-Trainium comparison: the six latencies and the two claims drawn from them.

    The headline is unfavourable to us -- torch eager beats the lowered trn2 kernel by ~69x and
    ~413x on the two real GEMMs -- so the risk this guard covers is not that we overstate a win but
    that we quietly stop reporting a loss, or that the loss drifts and the paper keeps the old
    ratios. Both halves are pinned: the per-arm milliseconds, and the DIRECTION of each comparison.

    `execution: device` is NOT pinned from the provenance file, deliberately. `torch_baseline.py`
    writes that key as a literal, so asserting it would test our own constant and report the result
    as hardware verification -- the same defect we found in `oracle_execution` elsewhere. What is
    pinned instead are the two fields that can only come from the machine: the Neuron host driver
    version, read out of `/sys/module/neuron/version`, and the `torch-neuronx` build, which is the
    one the loader actually accepted. A CPU-only run cannot produce either, and a run on a host
    whose driver changed will say so rather than silently re-baselining.

    The eager/compile ratio is the transferable result and is checked as a strict inequality at
    every binding, not as three numbers: the claim in the text is that compile is slower than eager
    *at every binding on Trainium too*, which is a quantifier, and a reader can check a quantifier
    against this but not against a rounded triple.
    """
    rows = _read(ROOT / "experiments/trn2_device/torch_baseline.csv")
    prov = json.loads(
        (ROOT / "experiments/trn2_device/torch_baseline_provenance.json").read_text(
            encoding="utf-8"
        )
    )
    by: dict[str, dict[str, float]] = {}
    for row in rows:
        assert row["measured"] == "True", f"{row['shape']} {row['arm']} is not a measurement"
        by.setdefault(row["shape"], {})[row["arm"]] = float(row["ms"])
    # The device-only figures Sec.5.3 already quotes, from the row the gate runner wrote. The two
    # files spell the binding differently -- `g5_timing.csv` writes `128x1024x3072` (M x K x N) and
    # the baseline writes `M128-K1024-N3072` -- so the join is by parsed extents, not by string. A
    # name-keyed join silently finds nothing and a KeyError is the lucky outcome; the unlucky one is
    # an empty intersection that reports every comparison as vacuously fine.
    ours: dict[str, float] = {}
    for row in _read(ROOT / "experiments/trn2_device/g5_timing.csv"):
        if not row["kernel_ms"]:
            continue
        extents = row["shape"].split("x")
        if len(extents) == 3:
            ours[f"M{extents[0]}-K{extents[1]}-N{extents[2]}"] = float(row["kernel_ms"])
    missing = set(by) - set(ours)
    assert not missing, f"no g5_timing row joins these bindings: {sorted(missing)}"
    gemms = ("M128-K1024-N3072", "M1000-K1000-N3000")
    return {
        "eager ms": {s: round(by[s]["eager"], 4) for s in sorted(by)},
        "compile ms": {s: round(by[s]["compile"], 4) for s in sorted(by)},
        "compile is SLOWER than eager at every binding": all(
            v["compile"] > v["eager"] for v in by.values()
        ),
        "how much slower we are than eager, the two real GEMMs": {
            s: int(round(ours[s] / by[s]["eager"])) for s in gemms
        },
        "the small shape inverts, which we do not claim": by["M1-K64-N64"]["eager"]
        > ours["M1-K64-N64"],
        "host driver, which no CPU-only run can report": prov["host_driver"],
        "the torch-neuronx build the loader accepted": prov["torch_neuronx"],
    }


def _fold_attn_scale_is_withdrawn() -> tuple[tuple[str, ...], bool, bool]:
    """(catalog rewrite ids, is fold_attn_scale among them, does anything read its flag).

    Sec.6 says the rule is withdrawn from the catalog and that its flag still has no consumer, and
    a peer reading the same tree reported the opposite -- so the claim is pinned rather than left
    as an assertion about a moving tree. ``rewrites.py`` still carries an ``apply_rule`` branch for
    the id, but ``feasible_sequences`` draws its rules from ``catalog.rewrites``, so a rule absent
    from the catalog is absent from the agent's action space, which is what the paper claims.

    The consumer half matters more now than when the rule was live: the scaffold applies the score
    scale itself, so a consumer added later would double-scale. If this check ever reports a reader,
    Sec.6's "inverted hazard" sentence has become a real bug and must be rewritten as one.
    """
    catalog = (ROOT / "src/nomad/graph/catalog/v0.yaml").read_text()
    # Scope to the `rewrites:` block: `groups:` uses the same `- id:` shape, so an unscoped
    # regex reports group names as rewrite rules.
    section = catalog.split("\nrewrites:\n", 1)[1].split("\nlayouts:", 1)[0]
    ids = tuple(re.findall(r"^  - id: (\S+)", section, flags=re.M))
    # Attribute *access*, via the AST, so that the many prose mentions of the flag in docstrings
    # and comments -- including this file's -- are not miscounted as consumers.
    readers = []
    for path in sorted((ROOT / "src/nomad").rglob("*.py")):
        if path.name == "rewrites.py":
            continue  # declares the field and sets it; the claim is that nothing *else* reads it
        tree = ast.parse(path.read_text())
        if any(
            isinstance(node, ast.Attribute) and node.attr == "attn_scale_folded"
            for node in ast.walk(tree)
        ):
            readers.append(path.name)
    return ids, "fold_attn_scale" in ids, bool(readers)


def _qkv_narrowing_note() -> list[str]:
    """INFORMATIONAL: report where the observed spread is materially tighter than the published one.

    Containment (``_qkv_baselines_across_sessions``) cannot detect narrowing: if every later session
    lands in 0.44-0.45, the published 0.411-0.457 goes unchallenged even though something tighter is
    supportable. That is the deliberate cost of asserting only what the paper claims, and this
    function stops it being absorbed silently -- it prints and never affects the exit code, in the
    same register as the ``results/`` divergence warning.

    If a reviewer asks why a published range is wider than the data behind it, this is the answer.
    "Materially" is a published span at least 1.5x the observed one, so ordinary slack does not
    nag; tightening remains a deliberate re-derivation rather than something a check demands.
    """
    ratios: dict[str, list[float]] = {}
    for path in sorted((ROOT / "gpu/out").glob("*/qkv_baselines.csv")):
        for row in _read(path):
            ratios.setdefault(row["shape"], []).append(float(row["compile_vs_eager"]))
    notes = []
    for shape, vals in sorted(ratios.items()):
        lo, hi = _QKV_PUBLISHED_RANGES[shape]
        published, observed = hi - lo, max(vals) - min(vals)
        if published > 0 and observed * 1.5 <= published:
            notes.append(
                f"{shape}: published {lo:.3f}-{hi:.3f} (span {published:.3f}) but {len(vals)} "
                f"sessions observe {min(vals):.3f}-{max(vals):.3f} (span {observed:.3f}) -- "
                f"a tighter range is now supportable; re-derive deliberately if you want it"
            )
    return notes


def _m12_is_indistinguishable_from_control() -> dict[str, object]:
    """Sec.5.2's sharpest row: m12 under tests-only versus the unmutated control, on silicon.

    The claim is not merely that m12 was admitted -- it is that its RECORD is indistinguishable
    from the control's, so a reader auditing the diagnostic output has nothing to notice. That
    needs the control row read alongside it, which is why this check returns both rather than
    pinning m12 alone.

    ``visible_to_execution`` is returned too, and deliberately not elided: the generated code DOES
    differ from the control, so this is not a defect execution could not in principle see. Omitting
    that would overstate the case into "difftest is blind here", when the honest and still-damning
    version is "difftest looked and reported it fine". The full-stack G2 catch is included so the
    contrast cannot be quoted without the gate that caught it.
    """
    rows = _on_gpu("bug_injection/on-gpu/mutants.csv")

    def one(mutant: str, gates: str) -> tuple[str, str, str, str]:
        for row in rows:
            if row["mutant_id"].startswith(mutant) and row["gates"] == gates:
                return (
                    row["observed_gate"],
                    row["observed_codes"],
                    row["exit_code"],
                    row["status"],
                )
        raise KeyError((mutant, gates))

    delta = next(
        r
        for r in _on_gpu("bug_injection/on-gpu/gate_delta.csv")
        if r["mutant_id"].startswith("m12")
    )
    return {
        "m12 tests-only": one("m12", "tests-only"),
        "control tests-only": one("m00-control", "tests-only"),
        "records match": one("m12", "tests-only") == one("m00-control", "tests-only"),
        "m12 full": one("m12", "full"),
        "visible to execution": delta["visible_to_execution"],
    }


def _e2_control_is_admitted_under_both_arms() -> dict[str, object]:
    """Sec.5.2/A.8: the unmutated control passes BOTH arms -- what makes 13 of 13 a result.

    This was the load-bearing unguarded fact in E2, found by asking which claims the checker does
    NOT cover rather than which it does. Plenty here pins the control's IDENTITY -- that ``m00`` is
    excluded from the 13 (``_mutant_prediction_agreement``), that ``m04``'s lowered artifact shares
    its digest, that ``m12``'s tests-only record is indistinguishable from it -- and nothing pinned
    its OUTCOME.

    **A gate stack that rejected everything would score 13 of 13 on the mutants and be worthless.**
    "Caught 100%" is only a result conditional on the control being admitted, so the condition
    belongs in a check rather than in the reader's trust. It is the experiment's false-positive arm
    and it has exactly one subject, which is probably why it reads as bookkeeping instead of as the
    control it is.

    Pinned per arm, not pooled, and the ``full`` arm is the one that matters: ``tests-only`` skips
    G1 and G2, so its admission says nothing about whether the static gates reject clean code. The
    gate name is pinned too -- ``admitted`` alone would be satisfied by a run that stopped early
    with nothing to say, and ``timing`` is the only value meaning it went the whole way through G5.

    ``summary.csv`` cannot answer this: it has rows for ``structural``, ``semantic`` and ``all``,
    and **no ``control`` row at all**, so the control's outcome exists only in ``mutants.csv``. A
    reader auditing the study from the summary table alone cannot see that the control passed.
    """
    rows = [
        r
        for r in _on_gpu("bug_injection/on-gpu/mutants.csv")
        if r["mutant_id"] == "m00-control-no-mutation"
    ]
    by_arm = {r["gates"]: r for r in rows}
    summary_classes = {r["class"] for r in _on_gpu("bug_injection/on-gpu/summary.csv")}
    return {
        "the control appears once per arm": sorted(by_arm) == ["full", "tests-only"],
        "and both arms admit it, all the way to timing, exit 0": {
            (r["status"], r["observed_gate_name"], r["exit_code"]) for r in rows
        }
        == {("admitted", "timing", "0")},
        "it is labelled control, not a mutant class": {r["class"] for r in rows} == {"control"},
        # The summary table a reader audits from cannot show this, which is the reason for the pin.
        "summary.csv has no control row": "control" not in summary_classes,
    }


def _m04_shares_the_control_digest() -> dict[str, bool]:
    """m04's lowered artifact is byte-identical to the control's -- the EQUALITY, not the digest.

    Sec.5.2's claim is that a plan-level defect leaves the generated code untouched, so a difftest
    cannot see it. That claim is relational. The digest value is incidental and NOT a constant: it
    tracks the emitter, and it has already moved once -- a 22-line PORTABILITY WARNING comment block
    landed in ``lowering/cuda/tiled_gemm.py`` after these rows were produced, which changes every
    digest in the next sweep while changing no verdict, gate, code or classification.

    Pinning the hex would therefore have scheduled a drift that says nothing is wrong, which is the
    same brittleness the torch.compile single-session pin had. So this asserts what the paper
    claims: the two digests are equal, on both hosts, and non-empty (a pair of blank strings would
    satisfy equality while meaning the artifact was never produced). The paper no longer quotes the
    hex either, for the same reason -- it carried no information a reader could use and one more
    stale number if the emitter moved.
    """
    pairs = {}
    for label, fetch in (("cpu", _mutant_field), ("gpu", _gpu_mutant_field)):
        pairs[label] = (
            fetch("m04-plan-pattern", "tests-only", "lowered_sha256"),
            fetch("m00-control-no-mutation", "tests-only", "lowered_sha256"),
        )
    return {
        "equal": all(a == b for a, b in pairs.values()),
        "non-empty": all(a and b for a, b in pairs.values()),
        "hosts agree": pairs["cpu"][0] == pairs["gpu"][0],
    }


def _m12_across_devices() -> dict[str, object]:
    """m12 on both devices: the verifier is device-independent, the code generators are not.

    Sec.5.2 claims (a) trn2's full stack rejects it at G2 with a witness byte-identical to sm86's,
    (b) with G2 off the two backends diverge -- sm86 emits a real unguarded out-of-extent load while
    trn2's executable body is unchanged, and (c) the trn2 difference is nonetheless VISIBLE, being
    prose and metadata. All three are pinned, because (b) and (c) pull against each other and the
    paragraph is only honest if both hold.

    ``executable_body_identical`` is the field that carries (b) and ``lowered_vs_control`` carries
    (c). Reporting only the first would license "the mutant is a no-op on trn2", which is false --
    an earlier version of this claim said exactly that, sourced from a comment the CUDA backend
    emits ABOUT the Trainium backend rather than from running it. A generated comment in one
    backend is not a measurement of another, so this reads the measured rows.

    The G1 row is included deliberately: a plain trn2 init fails for both arms, so it carries no
    information about m12, and Sec.5.2 must cite the portable-arm provenance rather than let a
    reader assume "qkv_proj on trn2".
    """
    rows = _rows("bug_injection/m12_cross_device.csv")

    def row(device: str, gates: str, origin: str) -> dict[str, str]:
        for r in rows:
            if r["device"] == device and r["gates"] == gates and origin in r["workspace_origin"]:
                return r
        raise KeyError((device, gates, origin))

    trn2_full = row("trn2", "full", "retarget.py")
    sm86_full = row("sm86", "full", "init")
    trn2_tests = row("trn2", "tests-only", "retarget.py")
    sm86_tests = row("sm86", "tests-only", "init")
    return {
        "witness identical across devices": trn2_full["witness"] == sm86_full["witness"],
        "trn2 full": (
            trn2_full["observed_gate"],
            trn2_full["observed_codes"],
            trn2_full["exit_code"],
        ),
        "trn2 tests-only body unchanged": trn2_tests["executable_body_identical"],
        "trn2 tests-only still differs": trn2_tests["lowered_vs_control"],
        "trn2 lines control/mutant": (
            trn2_tests["artifact_lines_control"],
            trn2_tests["artifact_lines_mutant"],
        ),
        "sm86 tests-only body unchanged": sm86_tests["executable_body_identical"],
        "sm86 lines control/mutant": (
            sm86_tests["artifact_lines_control"],
            sm86_tests["artifact_lines_mutant"],
        ),
        "plain trn2 init rejecting gate": row("trn2", "full", "init qkv_proj")["observed_gate"],
        "no row reaches G4": all(r["observed_gate"] in {"G1", "G2", "G3"} for r in rows),
    }


def _difftest_count_reproducibility() -> dict[str, object]:
    """Whether a difftest mismatch COUNT reproduces, per mutant, across every committed session.

    Sec.5.2 claims the reproducibility of a count is itself a classifier for the kind of defect,
    and this is the measurement behind it. m11 omits a k-tile -- a deterministic wrong answer --
    and reports the identical count in every session. m05 drops a barrier (a race) and m13 drops a
    mask (a read of memory the program never defined); both are undefined behaviour, and their
    counts are different in every session, because the observable extent of UB is not a function
    of the program.

    This check exists because two pins here were WRONG IN KIND, not stale. m05's and m13's counts
    were pinned to specific values and re-stamped at least twice; measuring across sessions shows
    18 distinct counts in 18 sessions for each, so any value that could be stamped is already
    falsified by the next sweep. A pin that cannot hold is worse than no pin: it trains a reader
    to re-stamp on drift without asking whether the quantity was ever pinnable. So the structural
    facts are asserted (the code, and that the count is a strict subset of the elements) and the
    paper quotes a RANGE for those two, with the variation named as the finding.

    m11's exact count stays pinned in the paper and here: it is the control that makes the
    contrast legible, and if it ever varies the classifier claim is dead and must be withdrawn.
    """
    import re

    seen: dict[str, set[str]] = {"m05": set(), "m11": set(), "m13": set()}
    worst: dict[str, set[str]] = {"m05": set(), "m11": set(), "m13": set()}
    for path in sorted((ROOT / "gpu/out").glob("*/mutants/mutants.csv")):
        for row in _read(path):
            key = row["mutant_id"][:3]
            if key in seen and " of " in row["reason"]:
                for match in re.finditer(r"(\d[\d,]*) of ([\d,]*) elements", row["reason"]):
                    seen[key].add(match.group(1))
                for match in re.finditer(r"worst \|err\| (\S+?) at", row["reason"]):
                    worst[key].add(match.group(1))
    return {
        "m05 distinct counts": len(seen["m05"]) > 1,
        "m13 distinct counts": len(seen["m13"]) > 1,
        "m11 distinct counts": len(seen["m11"]),
        "m11 count": sorted(seen["m11"]),
        "m11 worst": sorted(worst["m11"]),
    }


def _full_arm_sweep_reproducibility() -> dict[str, object]:
    """Sec.5.2: the 13-of-13 count reproduces across sweeps, but the GATE under it moved.

    Two separable claims, and the paragraph makes both because only the first is reproducibility:

      1. Every committed `full`-arm sweep from _SWEEP_BOUNDARY onward reports 13 caught and 0
         undecided. The three sweeps before it report 12, and the paper says WHY: m09 came back
         `harness_error`, which is the harness failing rather than a gate missing a mutant. That
         distinction is the whole reason the earlier sweeps are quoted at all instead of dropped.

      2. Within the reproducing suffix the attribution is NOT stable: m09 migrated from G3
         L-TEMPLATE to G2 V-EQUIV and m11 from G4 D-MISMATCH to G2 V-EQUIV, at the same boundary.
         Sec.5.2 already self-corrects the m11 claim on this basis; this check pins the shape of
         the evidence so the self-correction cannot quietly lose its support.

    Written as FLOORS and suffix-properties, not equalities, because sessions keep landing: the
    count of reproducing sweeps only grows, the five early-migration sweeps are historical and
    frozen, and everything after them must be V-EQUIV. An equality here would be re-stamped on
    every sweep, which is the failure mode _difftest_count_reproducibility documents.
    """
    by_session: dict[str, dict[str, object]] = {}
    for path in sorted((ROOT / "gpu/out").glob("*/mutants/summary.csv")):
        session = path.parts[-3]
        for row in _read(path):
            if row["gates"] == "full" and row["class"] == "all":
                by_session.setdefault(session, {})["totals"] = (
                    row["caught"],
                    row["undecided"],
                )
    for path in sorted((ROOT / "gpu/out").glob("*/mutants/mutants.csv")):
        session = path.parts[-3]
        for row in _read(path):
            if row["gates"] == "full" and row["mutant_id"] in _SWEEP_MIGRATED:
                key = row["mutant_id"][:3]
                by_session.setdefault(session, {})[key] = (
                    row["status"],
                    row["observed_codes"].split("|")[0],
                )
    sessions = sorted(by_session)
    before = [s for s in sessions if s < _SWEEP_BOUNDARY]
    after = [s for s in sessions if s >= _SWEEP_BOUNDARY]
    early = [s for s in after if s < _SWEEP_MIGRATION]
    late = [s for s in after if s >= _SWEEP_MIGRATION]
    return {
        "reproducing sweeps (floor 17)": len(after) >= 17,
        "earlier sweeps": len(before),
        "all since boundary are 13/0": {by_session[s]["totals"] for s in after} == {("13", "0")},
        "all before are 12/0": {by_session[s]["totals"] for s in before} == {("12", "0")},
        "m09 before is a harness error": {by_session[s]["m09"] for s in before}
        == {("harness_error", "")},
        "sweeps before the migration": len(early),
        "pre-migration: m09 at L-TEMPLATE, m11 at D-MISMATCH": (
            {by_session[s]["m09"] for s in early} == {("caught", "L-TEMPLATE")}
            and {by_session[s]["m11"] for s in early} == {("caught", "D-MISMATCH")}
        ),
        "from the migration on: both at V-EQUIV": (
            {by_session[s]["m09"] for s in late}
            == {by_session[s]["m11"] for s in late}
            == {("caught", "V-EQUIV")}
        ),
    }


def _block_g4_reproduces_since_repair() -> dict[str, object]:
    """Sec.5.4/Sec.6: the block's G4 result reproduces in EVERY session since the `attn` repair.

    Read across every committed block session rather than the two pinned ones, because the paper's
    claim is universally quantified and a two-session tally went stale within the afternoon: more
    sessions landed while the sentence said "two independent sessions". A quantifier is also the
    STRONGER claim -- "every session we have run" asserts more than any particular count of them --
    so the prose carries the quantifier and the magnitude lives here.

    The pre-repair session is kept in the result rather than filtered out, because it is the
    contrast that makes the claim mean anything: _SESSION_BLOCK_G4_PRE_REPAIR is the run where
    `attn` still carried its arithmetic defect, and it reports exactly one mismatched row. If that
    session ever reads 0 mismatched, the repair claim has lost its before-picture and the sentence
    in Sec.5.4 about hardware finding the defect no longer has an artifact behind it.

    This check deliberately does NOT re-derive the paper's "12 of 12", which is a per-binding slice
    already checked exactly by _block_g4_by_region. Summing raw cases across both runs gives a
    DIFFERENT and larger tally (qkv and out pass at both bindings, so each run reports 8 passes and
    4 refusals), and publishing two differently-sliced counts of the same thing is how a reader ends
    up unable to reconcile either. So the assertion here is reproduction only: every post-repair
    session carries zero mismatches and an identical tally to the others.
    """
    per_session: dict[str, dict[str, int]] = {}
    unrecognised: set[str] = set()
    for path in sorted((ROOT / "gpu/out").glob("*/blk*/diagnostics/latest.json")):
        session, workspace = path.parts[-4], path.parts[-3]
        # `blk*` also matches `blkall`, a DIFFERENT population: that workspace carries a document
        # per region per binding, so selection resolves every binding to a covering document, there
        # is no other binding to refuse, and all its rows are own-binding with 0 refusals. Summed
        # into this tally it would read 36 cases / 28 ok / 8 refused for one session and compare
        # unlike slices across sessions. It has not fired yet only because the first `blkall` run
        # failed at `init`; the next sweep produces a real one. Anything neither per-binding nor
        # `blkall` is surfaced rather than skipped, so a new workspace name cannot pass unnoticed.
        if workspace == "blkall":
            continue
        # `blk` with no suffix is the earliest naming (session 041509, three regions only); it is
        # per-binding like `blk1024`/`blk256` and sits before the repair, so it is classified, not
        # flagged -- but it is why this pattern is `blk\d*` rather than `blk\d+`.
        if not re.fullmatch(r"blk\d*", workspace):
            unrecognised.add(workspace)
            continue
        tally = per_session.setdefault(session, {"ok": 0, "mismatched": 0, "refused": 0})
        for cases in json.loads(path.read_text(encoding="utf-8"))["metrics"]["difftest"].values():
            for case in cases:
                if case.get("numel") == 0:
                    tally["refused"] += 1
                elif case.get("mismatched", 0) == 0:
                    tally["ok"] += 1
                else:
                    tally["mismatched"] += 1
    since = {s: t for s, t in per_session.items() if s > _SESSION_BLOCK_G4_PRE_REPAIR}
    pre = per_session.get(_SESSION_BLOCK_G4_PRE_REPAIR, {})
    tallies = {tuple(sorted(t.items())) for t in since.values()}
    return {
        "sessions since the repair (floor 4)": len(since) >= 4,
        "every one is 0 mismatched": all(t["mismatched"] == 0 for t in since.values()),
        "all of them report the identical tally": len(tallies) == 1,
        "the pre-repair session still carries a mismatch": pre.get("mismatched", 0) >= 1,
        "no unrecognised blk* workspace": sorted(unrecognised),
    }


def _max_tokens_probe() -> dict[str, object]:
    """Sec.5.5: doubling the output budget is a MEASURED non-fix, not an untried lever.

    This is the first objection a reader raises against E4's null -- "you just ran out of tokens" --
    so the answer belongs next to the null rather than in a footnote. What makes it a non-fix is not
    that the runs failed but WHERE they failed: the saturating-call signature reappears unchanged at
    twice the ceiling, so the claim generalises past the two settings measured instead of being a
    statement about 32,768.

    n = 2 and the check says so. A separate population from the 96-run matrix (different
    `driver_sha256`, different `max_tokens`), so these rows must never be pooled with it.
    """
    rows = _rows("ablation/ablation_mt65536.csv")
    return {
        "runs": len(rows),
        "every run at max_tokens 65536": {r["max_tokens"] for r in rows} == {"65536"},
        "none admitted": not any(r["admitted"] == "True" for r in rows),
        "none wrote plan.yaml": not any("plan.yaml" in r["files_written"] for r in rows),
        "every run hit max-steps": {r["agent_status"] for r in rows} == {"max-steps"},
        "a separate driver from the matrix": {r["driver_sha256"] for r in rows}.isdisjoint(
            {"a913070cbb60e2fa"}
        ),
        # The body once said doubling the budget "changed nothing". That is false, and NOTHING above
        # could see it: `plan.yaml` went unwritten either way, so every check stayed green while the
        # sentence contradicted its own appendix. What actually happened is that both seeds started
        # rejected at the SAME gate and then moved in OPPOSITE directions -- one deeper, one
        # shallower than where it began. So no "changed nothing" claim can be true of both, and no
        # single-direction claim can either. Pin the start gate and the two end gates together: the
        # pair is the evidence, which is why this is one check over both rows and not two.
        "both seeds START rejected at the same gate": {
            r["start_first_rejecting_gate"] for r in rows
        }
        == {"G2"},
        "and END on opposite sides of it": sorted(r["first_rejecting_gate"] for r in rows)
        == ["G1", "G3"],
    }


def _gen2b() -> dict[str, object]:
    """Sec.5.5/Sec.6: the CLEAN `attention_block` population, and the retry policy that did run.

    Generation 1 (`ablation_block.csv`) is the 12 runs that died `agent-error`, 10 on their first
    call. Quoting only that population overstates the failure in OUR OWN FAVOUR for a null: it makes
    "graph mode never used its action space" look like a property of the agent when it is mostly a
    property of a crash. This generation is the defensible one -- one pinned start state across all
    six runs, the retry policy enabled, three runs going the full 8 steps with 8 real submissions,
    the `full`-gate ones reaching G2 -- and it STILL writes `plan.yaml` zero times. A weaker-looking
    0 of 6 that the agent actually had a chance to avoid is worth more than a 0 of 12 it never
    reached.

    The retry tally is here because Sec.6 once called the retry policy "a projection that has not
    run" while the probe paragraph eighty lines earlier reported results that only exist BECAUSE it
    ran. A false limitation is worse than a missing one: it reads as candour. Counted over both
    retry-enabled populations, because the limitation is about the policy and not about one file.
    """
    rows = _rows("ablation/ablation_gen2b.csv")
    probe = _rows("ablation/ablation_mt65536.csv")
    retried = [r for r in rows + probe if int(r["retries"] or 0)]
    kinds = {k.split("x")[0] for r in retried for k in [r["retry_kinds"]] if k}
    full_loop = [r for r in rows if r["steps_used"] == "8" and r["submissions_used"] == "8"]
    return {
        "runs": len(rows),
        "one task only": sorted({r["task"] for r in rows}),
        "every run from ONE pinned start state": len({r["start_sha256"] for r in rows}) == 1,
        "none admitted": not any(r["admitted"] == "True" for r in rows),
        "none wrote plan.yaml": not any("plan.yaml" in r["files_written"] for r in rows),
        "runs that went 8 steps with 8 submissions": len(full_loop),
        # Split by gate set, because `tests-only` reports G0 by construction -- its static gates are
        # disabled, so a deepest-gate figure pooled across arms would read as a failure of the agent
        # rather than of the arm. Only the `full` arm's depth says anything about what it produced.
        "the full-gate ones reached G2": {
            r["deepest_gate_admitted"] for r in full_loop if r["gates"] == "full"
        }
        == {"G2"},
        # Sec.6 states both halves: how many retries, and over how many runs.
        "retries actually spent": sum(int(r["retries"]) for r in retried),
        "runs that spent one": len(retried),
        "every retry is empty-content": sorted(kinds) == ["empty-content"],
    }


def _mutant_prediction_agreement() -> dict[str, object]:
    """Sec.6: how the 13 registered predictions actually came out, under the `full` arm.

    Sec.6 said "two of our own three pre-registrations were wrong", which is not a slice of
    anything: there are THIRTEEN registered predictions, and the paper's own Sec.5.2 and appendix
    both say one was wrong (`m12`). "Caught earlier" and "wrong" are also different outcomes in
    opposite directions -- the first is the gate stack beating its own registration -- so collapsing
    them into one count loses the fact that most of the misses went the honest way.
    """
    return _agreement_buckets(_rows("bug_injection/mutants.csv"), "full")


def _agreement_buckets(all_rows: list[dict[str, str]], arm: str) -> dict[str, object]:
    rows = [r for r in all_rows if r["gates"] == arm]
    buckets: dict[str, list[str]] = {}
    for row in rows:
        verdict = row["agreement"].split(":")[0].strip()
        if verdict.startswith("caught EARLIER"):
            verdict = "caught EARLIER"
        buckets.setdefault(verdict, []).append(row["mutant_id"].split("-")[0])
    return {
        "registered predictions (excluding the control)": len(
            [r for r in rows if r["agreement"] != "control"]
        ),
        **{k: sorted(v) for k, v in sorted(buckets.items())},
    }


def _gpu_mutant_prediction_agreement() -> dict[str, object]:
    """The same tally on sm86 SILICON, which is a different tally, and both are in the paper.

    Sec.6 once gave the GPU-less numbers (10 match, `m12`/`m13` earlier, `m11` undecidable) with no
    host named, and appended "and `m12` was simply wrong" -- which is true of a THIRD population,
    the tests-only arm on silicon, where `m12` is `MISS: admitted`. Three (host, arm) pairs in one
    sentence, each half true, which is the same defect shape as a span taken from one shape binding
    and a count from another. Pinning the silicon `full` arm beside the GPU-less one is what makes
    the difference visible: here `m09` joins the caught-earlier group and the match count is 9, not
    10, because `V-EQUIV` reaches it on this host.
    """
    return _agreement_buckets(_on_gpu("bug_injection/on-gpu/mutants.csv"), "full")


def _gpu_mutant_tests_only_miss() -> list[str]:
    """Which registered predictions are outright WRONG, and only on the tests-only silicon arm.

    This is the one `MISS` in the whole study and it is the one Sec.6 calls "simply wrong": the
    manifest predicted G4 would catch `m12` and a tests-only loop admitted it instead. Kept
    separate from the caught-earlier bucket on purpose -- those are opposite outcomes, and the
    paper's older phrasing collapsed them.
    """
    return sorted(
        r["mutant_id"].split("-")[0]
        for r in _on_gpu("bug_injection/on-gpu/mutants.csv")
        if r["gates"] == "tests-only" and r["agreement"].startswith("MISS")
    )


def _speedups(rows: list[dict[str, str]], region: str, binding: str) -> list[float]:
    """Every speedup this region actually carries at this binding -- possibly none.

    A row with an empty ``speedup`` is a region that was TIMED and not COMPARED: it has a device
    ``kernel_ms`` and no ``torch`` reference to divide by. Those rows are skipped rather than read
    as 0.0, which would invert every comparison that uses this. The empty list is a real answer
    (``split`` before it was timeable at all), so callers must guard it -- the counts above use a
    walrus so a region compared in no session simply drops out instead of raising on ``max()``.
    """
    return [
        float(r["speedup"])
        for r in rows
        if r["region"] == region and r["binding"] == binding and r["speedup"].strip()
    ]


def _block_g5() -> dict[str, object]:
    """Sec.5.4: the block's first G5. The ADMISSION reproduces; the SPEEDUP does not.

    Both halves are asserted because the paper makes both, and they are different kinds of claim.
    G4 is bit-identical across sessions because it compares a deterministic computation to a
    deterministic oracle; G5 is wall-clock on a desktop GPU, so a four-digit repeat would be
    suspicious rather than reassuring. That asymmetry is why the aggregate is never quoted as a
    single figure, and why `qkv` at D=1024 is pinned as a tight range (0.4% across every session)
    while `attn`'s magnitude is pinned only as a full extent: its sign reproduces and its magnitude
    does not.

    Coverage is asserted as CHANGING rather than as a constant. Four sessions are committed: the
    earlier ones count 8 of 12 and the later ones 10, because `split` raised a harness TypeError in
    the timing path until b720aeb, and `norm`'s two rows are uncounted in every committed session
    because all four PREDATE 786f8e3, which added the missing rmsnorm entry to GROUP_BASELINES.
    That cause is worth stating exactly: an earlier version of this docstring said the rows were
    uncounted "for want of an rmsnorm entry", which was true when written and is now false about
    the SOURCE while remaining true about the ARCHIVE -- the entry exists at
    src/nomad/reference/block.py, and no committed session carries the commit that added it. Prose
    describing an artifact inherits the artifact's tense, so a reader who checks GROUP_BASELINES,
    finds the entry and concludes this docstring is wrong would have the cause right and the
    conclusion wrong. So no session reports all 12, the excluded rows are
    biased in our favour, and two reported geomeans are comparable only at equal coverage -- which
    is why the per-binding geomeans here are taken over the regions timed in EVERY session rather
    than over whatever each session managed.

    THIS DOCSTRING ONCE PREDICTED THE GEOMEAN WOULD MOVE "PROBABLY DOWNWARD" WHEN `split` BEGAN
    TIMING. IT MOVED UP. `split` came back as the FASTEST row (4.77x), because the reasoning behind
    the prediction -- a region doing a global round trip must be slow -- is true absolutely and
    irrelevant to a ratio: its `eager_layout` baseline pays the same round trip, so the ratio is
    copy-against-copy. The prediction is kept here rather than deleted because it erred in the
    direction that flattered us, and because it is the same mistake as quoting one session's
    geomean -- reasoning about a numerator without looking at its denominator.

    When this fires: re-derive the counts and the per-region points from the artifact, and do NOT
    widen `qkv` into a range without checking the sessions still agree, since agreeing to 0.4% is
    the whole reason it is quoted as a point.
    """
    rows = _on_gpu("latency/on-gpu/block_g5.csv")
    sessions: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        sessions.setdefault(row["session"][:15], []).append(row)

    def geomean(values: list[float]) -> float:
        return math.exp(sum(math.log(v) for v in values) / len(values))

    # Per-binding geomeans are taken over the regions timed in EVERY session, never over whatever
    # each session happened to time. The coverage genuinely changes -- `split` was untimeable until
    # a harness fix, `norm` still has no baseline -- so a per-session geomean over "the rows that
    # worked" compares different region sets and is not a series. Computing it that way made one
    # session read 1.74 against 1.17--1.29 and invited exactly the movement claim the paper forbids;
    # held to the common four it reads 1.0319 against 0.8682--1.0057, i.e. unremarkable.
    common = set.intersection(
        *({r["region"] for r in group if r["speedup"]} for group in sessions.values())
    )
    per_session: dict[str, dict[str, object]] = {}
    for name, group in sessions.items():
        counted = [r for r in group if r["contributes_to_geomean"] == "yes"]
        fixed = [r for r in group if r["region"] in common and r["speedup"]]
        d1024 = [float(r["speedup"]) for r in fixed if r["binding"] == "D=1024"]
        d256 = [float(r["speedup"]) for r in fixed if r["binding"] == "D=256"]
        per_session[name] = {
            "rows": len(group),
            "counted": len(counted),
            "d1024": round(geomean(d1024), 4),
            "d256": round(geomean(d256), 4),
        }
    excluded = {r["excluded_because"].split("(")[0].strip() for r in rows if r["excluded_because"]}
    qkv_large = sorted(
        round(float(r["speedup"]), 4)
        for r in rows
        if r["region"] == "qkv" and r["binding"] == "D=1024" and r["speedup"]
    )
    attn_large = sorted(
        round(float(r["speedup"]), 4)
        for r in rows
        if r["region"] == "attn" and r["binding"] == "D=1024" and r["speedup"]
    )
    # norm is keyed on kernel_ms, NOT speedup: it has no torch reference, so filtering it the way
    # the two above are filtered would yield an empty list and make `min()` raise.
    norm_large = [
        float(r["kernel_ms"]) for r in rows if r["region"] == "norm" and r["binding"] == "D=1024"
    ]
    norm_small = [
        float(r["kernel_ms"]) for r in rows if r["region"] == "norm" and r["binding"] == "D=256"
    ]
    return {
        "every row admitted at timing on device": {
            (r["verdict"], r["gate"], r["oracle_execution"], r["timing_measured"]) for r in rows
        }
        == {("admitted", "timing", "device", "True")},
        "sessions (floor 4)": len(sessions) >= 4,
        # Was "every session is 12 rows, never all counted", a universal that session 133005
        # falsified by counting all 12. A boolean whose KEY asserts the negation is the exact shape
        # of defect this file has caught three times, so it is a count now: the quantifier cannot
        # silently invert, and the trajectory 8 -> 10 -> 12 is visible rather than hidden behind a
        # True.
        "every session is 12 rows": all(s["rows"] == 12 for s in per_session.values()),
        "sessions counting all 12": sum(s["counted"] == 12 for s in per_session.values()),
        "coverage DIFFERS between sessions": len({s["counted"] for s in per_session.values()}) > 1,
        # The line above only says coverage VARIES -- it passes on 8/9/9/11 as readily as on the
        # real 8/8/8/10. Sec.A.1 states the distribution, not just that one exists ("8 rows in three
        # of the four, 10 in 075008"), so the distribution is what gets pinned. Sorted counts rather
        # than a session->count map: which session is the generous one is not the claim, and tying
        # the check to `075008` by name would fail on the next sweep for no reason the prose cares
        # about.
        "counted rows per session, sorted": sorted(int(s["counted"]) for s in per_session.values()),
        "reasons rows are excluded": sorted(excluded),
        # This key used to read "norm has never been timed" while testing for the absence of a
        # SPEEDUP -- the predicate was right and the name asserted something stronger and false.
        # `norm` IS timed: all 8 rows carry a device `kernel_ms` with `timing_measured: true`.
        # What it lacks is a `torch` reference, so there is nothing to divide by. The body said
        # "never timed" in seven places, which understated our own measurement; a missing baseline
        # is not a missing number. Both halves are returned so the distinction cannot collapse.
        # Was "norm has never been COMPARED (no speedup)". Commit 786f8e3 gave norm a baseline and
        # session 133005 is the first to carry it, so that name now asserts the negation of its own
        # value. Counted, for the same reason as above. Sec.A.1 PREDICTED this ("a later run that
        # supplies its baseline would compare 12 rows and move these figures again") -- the
        # prediction landing is worth more than the count.
        "norm rows carrying a speedup": sum(
            1 for r in rows if r["region"] == "norm" and r["speedup"]
        ),
        "...but norm IS timed, in every one of its rows": all(
            r["kernel_ms"] and r["timing_measured"] == "True" for r in rows if r["region"] == "norm"
        ),
        # Sec.A.1 now quotes norm's device timings, so they are pinned at the precision quoted. Two
        # decimal widths because the bindings differ by an order of magnitude: rounding D=256 to
        # four decimals collapses its range to one repeated value, which prints as "0.0306--0.0306"
        # and reads as a transcription error rather than as a 0.1% spread.
        "norm kernel_ms at D=1024": (round(min(norm_large), 4), round(max(norm_large), 4)),
        "norm kernel_ms at D=256": (round(min(norm_small), 6), round(max(norm_small), 6)),
        # Was "qkv at D=1024 within 0.8432--0.8465", a containment band quoted at four decimals off
        # five sessions that happened to cluster. Sessions 144009 and 145006 broke it in OPPOSITE
        # directions within a day -- 0.8542 high, then 0.8132 low -- so this is the `attn` lesson
        # twenty lines down arriving at the sibling row, and it gets the same treatment: the exact
        # extent, not a band, so quoting any proper subset of the sessions fails here.
        #
        # Why the 0.4% was never a property of the measurement. Over seven sessions `kernel_ms`
        # spans 0.05406--0.05767 (6.67%) and `torch_ms` spans 0.04566--0.04867 (6.60%); the two
        # correlate at r = 0.860 because host load moves both, which is why the RATIO (5.04%) is
        # tighter than either part. A ratio of two 6.6% quantities cannot be a 0.4% quantity, and
        # five agreeing draws were not evidence that it was. The sign is the finding; the
        # magnitude is not, and "the tightest reproducing speedup in this paper" is withdrawn.
        "qkv at D=1024 spans exactly 0.8132--0.8542": (
            (min(qkv_large), max(qkv_large)) == (0.8132, 0.8542)
        ),
        "attn at D=1024 below 1.0 in EVERY session": max(attn_large) < 1.0,
        # Equality, not containment, and the reason is a drift this check did not catch: the paper
        # once quoted `attn` as "0.5574 and 0.6316", which were the two LOWEST of four observations
        # and understated its best by 27% in our favour. The sign reproduces (always < 1.0) and the
        # magnitude does not (a 1.44x spread), so the only honest point quote is the full extent.
        # Pinning min AND max means quoting any proper subset of the sessions as the range drifts.
        "attn at D=1024 spans exactly 0.5574--0.8012": (
            (min(attn_large), max(attn_large)) == (0.5574, 0.8012)
        ),
        "qkv below 1.0 in EVERY session": max(qkv_large) < 1.0,
        # `norm`'s band, pinned the same way its two siblings above are, and for the same reason:
        # the paper quotes 0.5029--0.6276 in FOUR places and nothing pinned any of them, while
        # `qkv`'s and `attn`'s exact bands were both guarded. That asymmetry is how the undercount
        # survived -- the region the paper was quietest about was also the one no check watched.
        # Equality rather than containment, so quoting any proper subset of the four comparing
        # sessions fails here instead of reading as a narrower, more flattering result.
        "norm at D=1024 spans exactly 0.5029--0.6276": (
            (
                round(min(_speedups(rows, "norm", "D=1024")), 4),
                round(max(_speedups(rows, "norm", "D=1024")), 4),
            )
            == (0.5029, 0.6276)
        ),
        "regions timed in EVERY session": sorted(common),
        # THE COUNT ITSELF, because the prose states a count and nothing pinned it. Sec.5.4, Sec.6
        # and the intro all say how MANY regions are slower than eager at the production binding,
        # and that sentence was wrong -- it said "two" (qkv, attn) while `norm` is slower than both
        # and worse than either, in all four sessions that compare it. It read true for as long as
        # `norm` had no torch baseline and went stale the moment commit 786f8e3 gave it one, which
        # is exactly the kind of drift a hand-transcribed figure cannot be trusted to track. A
        # region counts as slower only if it is below 1.0 in EVERY session that compares it, so a
        # region compared once cannot enter the count on one draw; `norm` qualifies on 4 of 4.
        "regions BELOW 1.0 at D=1024, each in every session comparing it": tuple(
            sorted(
                region
                for region in {r["region"] for r in rows}
                if (vals := _speedups(rows, region, "D=1024")) and max(vals) < 1.0
            )
        ),
        "regions ABOVE 1.0 at D=1024, each in every session comparing it": tuple(
            sorted(
                region
                for region in {r["region"] for r in rows}
                if (vals := _speedups(rows, region, "D=1024")) and min(vals) > 1.0
            )
        ),
        # No region may sit on BOTH sides across sessions: the paper's durable claim is the sign,
        # so a region whose sign is not stable would falsify the framing, not just the count.
        "every region's sign at D=1024 is stable across sessions": all(
            max(vals) < 1.0 or min(vals) > 1.0
            for region in {r["region"] for r in rows}
            if (vals := _speedups(rows, region, "D=1024"))
        ),
        # `norm` is the lowest of the three at BOTH ends of its band -- but its band OVERLAPS
        # `attn`'s rather than sitting beneath it, so "uniformly worse" is false and the stronger
        # ordering must not be re-asserted later. Both halves are returned precisely so the weaker
        # true claim cannot be rounded up into the stronger false one: this check first went red
        # against `max(norm) < min(attn)`, which is how the overlap was found at all.
        "norm at D=1024 is lowest at BOTH ends of its band": (
            min(_speedups(rows, "norm", "D=1024")) < min(_speedups(rows, "attn", "D=1024"))
            and max(_speedups(rows, "norm", "D=1024")) < max(_speedups(rows, "attn", "D=1024"))
        ),
        "...but norm's band OVERLAPS attn's, so it is not uniformly worse": (
            max(_speedups(rows, "norm", "D=1024")) > min(_speedups(rows, "attn", "D=1024"))
        ),
        "D=256 wins in every session": all(s["d256"] > 1.0 for s in per_session.values()),
        "D=1024 over the FIXED set spans 0.87--1.03, straddling 1.0": (
            round(min(s["d1024"] for s in per_session.values()), 2) == 0.87
            and round(max(s["d1024"] for s in per_session.values()), 2) == 1.03
        ),
    }


def _block_latency_runner_declines() -> bool:
    """Sec.5.4 quotes the runner refusing to time a whole block; this pins the quote to its source.

    There are two independent preconditions between the project and a NOMAD latency row, and the
    paragraph names both: an admitted workspace (which does not exist -- every committed block
    session is `rejected` at difftest with `timing: null`), AND a runner that can assemble a
    whole-block callable from per-group regions, which this one says it cannot. Pinning the
    sentence matters because the gap is easy to state as one problem, and because the quote tells a
    future reader which code path a real number would come from (`nomad check --upto G5`, reading
    `metrics.timing`) rather than this table.
    """
    text = (ROOT / "experiments/latency/block_latency.py").read_text(encoding="utf-8")
    return (
        "cannot yet assemble a whole-block callable from " in text
        and "time it through `nomad check --upto G5` instead and read" in text
    )


def _crosscheck_rows() -> list[dict[str, str]]:
    return _rows("ablation/ablation_crosscheck.csv")


def _crosscheck_counts() -> tuple[int, int, int]:
    """(tests-only runs re-gated, of those admitted at G3, how many the full stack rejects at G1).

    A re-gated run that the full stack also admits stops at G2, because ``crosscheck.py`` probes
    G0-G2 only -- that is the point: this claim needs no GPU. So "rejected" is read off
    ``crosscheck_first_rejecting_gate``, never off ``crosscheck_deepest_gate_admitted != G3``.
    """
    regated = [r for r in _crosscheck_rows() if r["crosscheck_gates"] == "full"]
    at_g3 = [r for r in regated if r["as_run_deepest_gate_admitted"] == "G3"]
    rejected = [r for r in at_g3 if r["crosscheck_first_rejecting_gate"] == "G1"]
    return len(regated), len(at_g3), len(rejected)


def _crosscheck_defects() -> dict[str, int]:
    """What the full stack rejected those documents for, one entry per document.

    Keyed by the *first* code, because a G1 report carries up to five and the paper counts
    documents rather than diagnostics. ``slot-name`` splits the ``S-CAPABILITY`` bucket by the
    harness's own message, which is the distinction the paper draws (a malformed slot name is a
    different defect from a copy-granule violation).
    """
    regated = [r for r in _crosscheck_rows() if r["crosscheck_gates"] == "full"]
    rejected = [
        r
        for r in regated
        if r["as_run_deepest_gate_admitted"] == "G3"
        and r["crosscheck_first_rejecting_gate"] == "G1"
    ]
    out: dict[str, int] = {}
    for row in rejected:
        first = row["crosscheck_first_rejecting_codes"].split("|")[0]
        key = "S-CAPABILITY (slot name)" if "slot " in row["reason"] else first
        out[key] = out.get(key, 0) + 1
    return out


def _crosscheck_agent_authored() -> tuple[int, int]:
    """(agent-authored documents rejected at G1, agent-authored documents admitted at G3).

    Two of the 15 rejections re-gate the *start* scaffold, because the agent produced no document
    at all. The paper reports both the 15/33 figure and this 13/31 one rather than only the
    flattering or only the conservative one.
    """
    regated = [r for r in _crosscheck_rows() if r["crosscheck_gates"] == "full"]
    at_g3 = [
        r
        for r in regated
        if r["as_run_deepest_gate_admitted"] == "G3" and r["document_changed"] == "yes"
    ]
    return sum(1 for r in at_g3 if r["crosscheck_first_rejecting_gate"] == "G1"), len(at_g3)


def _crosscheck_split(column: str) -> dict[str, tuple[int, int]]:
    """``column`` value -> (rejected at G1, admitted at G3), to show the effect is not one cell."""
    regated = [r for r in _crosscheck_rows() if r["crosscheck_gates"] == "full"]
    at_g3 = [r for r in regated if r["as_run_deepest_gate_admitted"] == "G3"]
    by_id = {r["run_id"]: r for r in _agent_runs()}
    out: dict[str, tuple[int, int]] = {}
    for row in at_g3:
        key = _arm(by_id[row["run_id"]]) if column == "prompt_arm" else row[column]
        hit, total = out.get(key, (0, 0))
        out[key] = (hit + (row["crosscheck_first_rejecting_gate"] == "G1"), total + 1)
    return out


# -- Host B, the sm86 GPU box ----------------------------------------------------------------


def _gpu_summary(gates: str, klass: str, column: str) -> int:
    for row in _on_gpu("bug_injection/on-gpu/summary.csv"):
        if row["gates"] == gates and row["class"] == klass:
            return int(row[column])
    raise KeyError(f"no on-gpu summary row for gates={gates} class={klass}")


def _gpu_delta_field(mutant: str, column: str) -> str:
    for row in _on_gpu("bug_injection/on-gpu/gate_delta.csv"):
        if row["mutant_id"] == mutant:
            return row[column]
    raise KeyError(mutant)


def _gpu_mutant_field(mutant: str, gates: str, column: str) -> str:
    for row in _on_gpu("bug_injection/on-gpu/mutants.csv"):
        if row["mutant_id"] == mutant and row["gates"] == gates:
            return row[column]
    raise KeyError((mutant, gates))


def _gpu_admitted_under_tests_only() -> list[str]:
    """Which mutants a tests-only loop admits on silicon. The headline of Sec.5.2."""
    return sorted(
        row["mutant_id"]
        for row in _on_gpu("bug_injection/on-gpu/mutants.csv")
        if row["gates"] == "tests-only"
        and row["status"] == "admitted"
        and row["mutant_id"] != "m00-control-no-mutation"
    )


def _gpu_g4_clean() -> tuple[int, set[str], set[str], int]:
    """(measured rows, distinct ``mismatched``, distinct ``max_abs_err``, worst per-shape spread).

    ``qkv_proj``'s G4 verdict is identical in every session, which is why the paper is willing to
    state it flatly. Appending another session must not change the second or third element. The
    fourth is the sharper claim and the one that survives accumulation: within any one shape
    binding, ``max_abs_err`` takes exactly ONE distinct value across every session, so the figure
    the paper quotes per binding is the only one the artifact has ever produced. The third element
    pools all three bindings and would stay {0.0625, 0.0} even if a binding started varying.
    """
    rows = _on_gpu("latency/on-gpu/qkv_g4_g5.csv")
    if any(r["g4_ok"] != "True" for r in rows):
        raise AssertionError("a G4 row on sm86 is not ok")
    worst = max(
        len({r["max_abs_err"] for r in rows if r["shape"] == shape})
        for shape in {r["shape"] for r in rows}
    )
    return len(rows), {r["mismatched"] for r in rows}, {r["max_abs_err"] for r in rows}, worst


def _gpu_speedup(shape: str) -> tuple[int, float, float, float]:
    """(draws, median, min, max) of the measured G5 speedup at one shape binding.

    Rounded to 3 dp. Pinning more digits than that would make the check fire on a new session
    rather than on a changed claim -- and the claims the paper makes at these three shapes
    ("1.10x", "parity", "launch overhead") are each checked separately below.
    """
    values = sorted(
        float(r["speedup"]) for r in _on_gpu("latency/on-gpu/qkv_g4_g5.csv") if r["shape"] == shape
    )
    if not values:
        raise KeyError(shape)
    return (
        len(values),
        round(statistics.median(values), 3),
        round(values[0], 3),
        round(values[-1], 3),
    )


def _gpu_1x64x64_mirror_excursions() -> dict[str, object]:
    """Sec.A.8's claim that ``1x64x64``'s two extremes are mirror images of one host effect.

    The paper declines to quote this shape, and the reason it gives is structural rather than a
    shrug about noise: the ceiling and the floor are each ONE session, they move in opposite
    directions, and in each case the moving side is the one the speedup is NOT about. Pinned here
    because the argument is only as good as that symmetry.

    Each session's two figures are expressed as a MULTIPLE OF THAT COLUMN'S MEDIAN, not as the raw
    ms -- the raw numbers drift with every arriving session (the kernel median moved 0.01046 ->
    0.01095 while this very paragraph was being written, which silently falsified an earlier
    "dead on the median, unmoved" phrasing), whereas the structure the paper argues from is the
    ratio. A guard pinned to the raw ms would fire on arrival; one pinned to the ratio fires on a
    changed claim.

    The last two keys carry the cross-shape half: 145006 is a whole-session excursion that spares
    the compute-bound shape, which is what the paper offers as its reason for quoting
    ``1000x1000x3000`` and nothing else. If that ever stops holding, the quoting decision loses its
    stated justification and the prose has to change with it.
    """
    rows = _on_gpu("latency/on-gpu/qkv_g4_g5.csv")
    small = [r for r in rows if r["shape"] == "1x64x64" and r["speedup"]]
    k_med = statistics.median(float(r["kernel_ms"]) for r in small)
    t_med = statistics.median(float(r["torch_ms"]) for r in small)

    def _at(prefix: str) -> tuple[float, float]:
        row = next(r for r in small if r["session"].startswith(prefix))
        return (
            round(float(row["kernel_ms"]) / k_med, 2),
            round(float(row["torch_ms"]) / t_med, 2),
        )

    speedups = [float(r["speedup"]) for r in small]
    hi = max(small, key=lambda r: float(r["speedup"]))["session"][:15]
    lo = min(small, key=lambda r: float(r["speedup"]))["session"][:15]

    # Does 145006 hold the max kernel_ms at each shape, and how far above that shape's median is it?
    per_shape: dict[str, object] = {}
    for shape in ("1x64x64", "128x1024x3072", "1000x1000x3000"):
        draws = [r for r in rows if r["shape"] == shape and r["kernel_ms"]]
        med = statistics.median(float(r["kernel_ms"]) for r in draws)
        mine = next(r for r in draws if r["session"].startswith("20261215-145006"))
        per_shape[shape] = round(float(mine["kernel_ms"]) / med, 2)

    return {
        "draws above 1.0": sum(1 for s in speedups if s > 1.0),
        "draws below 1.0": sum(1 for s in speedups if s < 1.0),
        "the ceiling session": hi,
        "ceiling (kernel, torch) as multiples of each median": _at("20261215-133005"),
        "the floor session": lo,
        "floor (kernel, torch) as multiples of each median": _at("20261215-145006"),
        # The symmetry itself, as a predicate rather than as two numbers a reader must compare:
        # at the ceiling the BASELINE moved and the kernel did not; at the floor, the reverse.
        "ceiling moved the baseline, floor moved the kernel": (
            _at("20261215-133005")[1] > 1.5 >= _at("20261215-133005")[0]
            and _at("20261215-145006")[0] > 1.5 >= _at("20261215-145006")[1]
        ),
        "145006 kernel_ms as a multiple of each shape's median": per_shape,
    }


def _gpu_parity_structure() -> dict[str, object]:
    """Everything Sec.5.4's parity paragraph asserts about ``128x1024x3072``.

    (1) the measured ratio straddles 1.0, so no single draw is quotable;
    (2) ``torch_ms`` is bimodal, so most of the spread is the baseline's, not the kernel's;
    (3) how many draws sit in the fast ``torch_ms`` cluster -- also, exactly, the number below 1.0;
    (4) and that coincidence is not one: the separation is PERFECT. Every slow-cluster draw is
        above 1.0 and every fast-cluster draw below it, which is what licenses attributing the
        sign of the comparison to eager's dispatch rather than to the kernel;
    (5)/(6) the high ``kernel_ms`` draws are the lowest speedups, so the bottom of the published
        range is a kernel excursion rather than baseline behaviour.

    **This used to hardcode 0.0470 / 0.0485 / 0.0500 and those constants were fitted to an observed
    gap, which made the guard look structural while actually being three magic numbers.** They were
    eroding: the ``kernel_ms`` gap they sat in the middle of fell from 2.661 to 1.688 us when a
    third outlier landed, and the docstring's "the other 30 occupy 0.0473--0.0480 ms, 1.3% wide" was
    by then 0.047340--0.048937, 3.4% wide. The window 0.0470--0.0485 was 1.5 us of a 3.45 us
    observed range -- 43% of it -- with only 0.698 us of margin below and 0.447 us above, so one
    draw in that window would have falsified "bimodal" AND "perfect separation" at once and taken
    the paper's licence with it. Splits are therefore DERIVED from the data here.

    The two columns get different treatment because they have different structure, which is the
    point the old docstring made and then undercut by using one threshold style for both.
    ``torch_ms`` is genuinely bimodal: its largest gap is 2.645 us against a next-largest of 0.135,
    a dominance of ~19x, so splitting at the largest gap is well posed. ``kernel_ms`` is a TAIL, not
    two clusters: its largest gap (1.688) is only 1.35x its second (1.251), so a dominance test is
    the wrong instrument and a split point there would be arbitrary. The claim the paper actually
    makes about it needs no threshold at all -- it is a statement about RANKS -- so that is how it
    is checked: are the k highest ``kernel_ms`` draws exactly the k lowest speedups.

    ``bimodality margin`` is returned as a floor rather than a value so the check acts as a LEADING
    indicator: it fires while the gap is merely narrowing, not at the cliff where bimodality fails.
    """
    rows = [r for r in _on_gpu("latency/on-gpu/qkv_g4_g5.csv") if r["shape"] == "128x1024x3072"]
    draws = [(float(r["torch_ms"]), float(r["kernel_ms"]), float(r["speedup"])) for r in rows]
    ratios = [d[2] for d in draws]

    def _largest_gap(values: list[float]) -> tuple[float, float, float]:
        """(widest gap, the value below it, the next-widest gap) over a sorted copy."""
        ordered = sorted(values)
        spans = sorted(
            ((ordered[i + 1] - ordered[i], ordered[i]) for i in range(len(ordered) - 1)),
            reverse=True,
        )
        return spans[0][0], spans[0][1], spans[1][0]

    t_gap, t_below, t_next = _largest_gap([d[0] for d in draws])
    fast = [d for d in draws if d[0] <= t_below]
    slow = [d for d in draws if d[0] > t_below]

    # How many of the highest kernel_ms draws are exactly the lowest speedups: walk k upward while
    # the two rank sets agree, and report the largest k that holds.
    by_kernel = [d for d in sorted(draws, key=lambda d: -d[1])]
    by_ratio = [d for d in sorted(draws, key=lambda d: d[2])]
    k = 0
    while k < len(draws) and set(by_kernel[: k + 1]) == set(by_ratio[: k + 1]):
        k += 1

    return {
        "straddles 1.0": min(ratios) < 1.0 < max(ratios),
        "torch_ms is bimodal, split DERIVED at its widest gap": len(fast) > 0 and len(slow) > 0,
        # 19.6x today. A floor, not the value: this fires at 5x, long before bimodality breaks.
        "...and that gap dominates the next by at least 5x": t_gap >= 5 * t_next,
        "draws in the fast torch_ms cluster": len(fast),
        "...which is exactly the number below 1.0": len(fast) == sum(1 for r in ratios if r < 1.0),
        "sign separation across that split is PERFECT": (
            all(d[2] < 1.0 for d in fast) and all(d[2] > 1.0 for d in slow)
        ),
        # Threshold-free: the claim is about ranks, so k is the claim.
        "the k highest kernel_ms draws are exactly the k lowest speedups, k =": k,
    }


def _gpu_headline_invariants() -> tuple[int, int, bool, bool]:
    """(draws, sessions, every draw above 1.09, every draw above 1.00) at the one quotable shape.

    The extremal pin above catches a changed interval; this one catches a changed CLAIM. The
    paper's sentence is a quantifier -- every draw from every session is a win -- and a reader
    updating ``n`` and the median mechanically after a new session would leave that sentence
    unguarded. Note that both pins fire on exactly the same events, because ``n`` is pinned in
    both: any new row changes the draw count. So this is coverage added, not firing added.
    """
    rows = [r for r in _on_gpu("latency/on-gpu/qkv_g4_g5.csv") if r["shape"] == "1000x1000x3000"]
    values = [float(r["speedup"]) for r in rows]
    return (
        len(values),
        len({r["session"] for r in rows}),
        all(v > 1.09 for v in values),
        all(v > 1.00 for v in values),
    )


def _gpu_baseline_geomeans() -> tuple[int, float, float]:
    """(shapes, SDPA geomean vs eager, torch.compile geomean vs eager), to one decimal.

    One decimal is the precision the paper claims ("both about 1.7x, within a percent of each
    other"); the GPU track re-curates this file as new sessions land, and pinning more digits
    would make the check fire on a fresh session rather than on a changed claim.
    """
    by_shape: dict[str, dict[str, float]] = {}
    for row in _on_gpu("latency/on-gpu/baselines.csv"):
        if row["status"] != "ok":
            raise AssertionError(f"baseline row not ok: {row['shape']} {row['baseline']}")
        by_shape.setdefault(row["shape"], {})[row["baseline"]] = float(row["ms_median"])
    sdpa = [d["eager"] / d["sdpa"] for d in by_shape.values()]
    compiled = [d["eager"] / d["compile"] for d in by_shape.values()]
    return (
        len(by_shape),
        round(statistics.geometric_mean(sdpa), 1),
        round(statistics.geometric_mean(compiled), 1),
    )


def _gpu_block_latency() -> tuple[int, int, int]:
    """(rows, measured, unavailable) in the GPU copy of the block-latency table."""
    rows = _on_gpu("latency/on-gpu/block_latency.csv")
    return (
        len(rows),
        sum(1 for r in rows if r["status"] == "ok"),
        sum(1 for r in rows if r["status"] == "unavailable"),
    )


def _gpu_block_latency_geomeans() -> tuple[int, float, float]:
    """(shapes, SDPA geomean, torch.compile geomean) from the E1 TABLE's own 24 measured rows.

    Not the same numbers as ``_gpu_baseline_geomeans``, and that is the point. The two files time
    the same six shapes in different runs and disagree in the first decimal: ``baselines.csv`` gives
    1.74/1.80 and this table 1.70/1.74. Sec.5.4 once said "both about 1.8x", which is true of
    neither file -- generous to SDPA on both -- so both pairs are pinned here and the paper names
    the source beside each. Two decimals rather than one, because at one decimal 1.6975 and 1.7394
    both read 1.7 and the check could no longer tell the two baselines apart.
    """
    by_shape: dict[str, dict[str, float]] = {}
    for row in _on_gpu("latency/on-gpu/block_latency.csv"):
        if row["status"] == "ok":
            by_shape.setdefault(row["shape"], {})[row["impl"]] = float(row["ms_median"])
    sdpa = [d["eager"] / d["sdpa"] for d in by_shape.values()]
    compiled = [d["eager"] / d["compile"] for d in by_shape.values()]
    return (
        len(by_shape),
        round(statistics.geometric_mean(sdpa), 2),
        round(statistics.geometric_mean(compiled), 2),
    )


def _gpu_nomad_column_reason() -> bool:
    """Every unavailable row in the GPU table blames the missing template, not the missing GPU.

    This is ``experiments/README.md`` §5.1 rule 3: a GPU session's reason string is never replaced
    by the GPU-less host's reason for the same gap. The two tables are empty in the NOMAD column
    for different reasons and both strings are carried.
    """
    rows = [r for r in _on_gpu("latency/on-gpu/block_latency.csv") if r["status"] == "unavailable"]
    return bool(rows) and all("no admitted attention_block workspace" in r["reason"] for r in rows)


# -- Trainium on silicon ----------------------------------------------------------------------


def _trn2_device_rows(name: str) -> list[dict[str, str]]:
    path = ROOT / "experiments/trn2_device" / name
    if not path.is_file():
        raise FileNotFoundError(
            f"missing artifact: experiments/trn2_device/{name} -- Sec.5.3's silicon claim has "
            "no source"
        )
    return _read(path)


def _trn2_g4() -> tuple[int, set[str], set[str], set[str]]:
    """(bindings, ``mismatched``, ``execution``, ``simulated``) for G4 on an attached NeuronCore."""
    rows = _trn2_device_rows("g4_difftest.csv")
    if any(r["ok"] != "True" for r in rows):
        raise AssertionError("a trn2 device G4 binding is not ok")
    return (
        len(rows),
        {r["mismatched"] for r in rows},
        {r["execution"] for r in rows},
        {r["simulated"] for r in rows},
    )


def _trn2_achieved_gflops(shape: str) -> float:
    """Measured GFLOP/s at one binding. Sec.5.3 states this and declines to divide it by the
    vendor peak, per ``docs/blockers.md`` B9."""
    for row in _trn2_device_rows("g5_timing.csv"):
        if row["shape"] == shape:
            return round(float(row["achieved_flops"]) / 1e9, 2)
    raise KeyError(shape)


def _trn2_g5() -> tuple[set[str], set[str], set[str]]:
    """(``measured``, ``source``, ``speedup``) for G5 on the device.

    ``speedup`` must stay empty: there is no device-side baseline to divide by, and a host-side
    eager number is not a Trainium number (``docs/blockers.md`` B1).
    """
    rows = _trn2_device_rows("g5_timing.csv")
    return (
        {r["measured"] for r in rows},
        {r["source"] for r in rows},
        {r["speedup"] for r in rows},
    )


def _trn2_text() -> str:
    return (ROOT / "src/nomad/devices/trn2.yaml").read_text(encoding="utf-8")


def _unverified_fields() -> int:
    """YAML *fields* carrying a trailing `# UNVERIFIED`, not prose mentions of the word."""
    pattern = re.compile(r"^\s+[A-Za-z_]+:.*#\s*UNVERIFIED")
    return sum(1 for line in _trn2_text().splitlines() if pattern.match(line))


# ---- The 6-run session with a real G4 inside the agent loop (Tab.6c, Sec.5.5) ----------------
#
# These read the session directory directly (see ``_SESSION_DIRS``). Where a figure can be taken
# either from ``agent/ablation.csv`` or from the per-run ``log.jsonl``, it is taken from the LOG:
# the CSV describes the post-run probe ladder, and the paper's claims are about what the loop saw
# while it was running. ``_g4loop_visible_mismatches`` exists precisely because the two disagree.


def _g4loop_rows() -> list[dict[str, str]]:
    rows = _session(_SESSION_G4LOOP, "agent/ablation.csv")
    if len(rows) != 12:
        raise AssertionError(f"the G4-in-the-loop session has {len(rows)} rows, expected 12")
    return rows


def _g4loop_no_document() -> dict[str, str]:
    """The runs that wrote nothing at all, keyed by arm -- one per arm.

    Each is excluded from the secondary contrast for the reason Sec.5.3 already excludes E3's
    no-document runs: what the ladder rejected is the UNTOUCHED skeleton, so their
    ``first_rejecting_codes`` are a property of the start state, not of anything the agent made.
    The paper leads with the INCLUSIVE figure and reports this one as a sensitivity check.
    """
    return {
        r["gates"]: f"{r['first_rejecting_gate_name']} {r['first_rejecting_codes']}"
        for r in _g4loop_rows()
        if r["submissions_used"] == "0"
    }


def _g4loop_admitted_excluding_no_document(gates: str) -> tuple[int, int]:
    arm = [r for r in _g4loop_rows() if r["gates"] == gates and r["submissions_used"] != "0"]
    return sum(r["admitted"] == "True" for r in arm), len(arm)


def _g4loop_tests_only_abort_class() -> tuple[int, int]:
    """(tests-only runs that produced a document, how many died on the reasoning-only abort).

    A tests-only run does not end on a mismatch it declined to fix; it ends on the model spending
    its whole output budget reasoning. If these ever diverge, Sec.5.5's confound is overstated.
    """
    arm = [r for r in _g4loop_rows() if r["gates"] == "tests-only" and r["submissions_used"] != "0"]
    return len(arm), sum("reasoning-only response" in r["reason"] for r in arm)


def _g4loop_admitted(gates: str) -> tuple[int, int]:
    arm = [r for r in _g4loop_rows() if r["gates"] == gates]
    return sum(r["admitted"] == "True" for r in arm), len(arm)


def _g4loop_arms_comparable() -> bool:
    """The two arms differ in `gates` and in nothing else that could explain the split."""
    held = (
        "model",
        "prompt_arm",
        "driver_sha256",
        "target_gate",
        "max_steps",
        "max_tokens",
        "start_sha256",
        "mode",
        "start",
        "device",
        "task",
    )
    rows = _g4loop_rows()
    return all(len({r[k] for r in rows}) == 1 for k in held)


def _g4loop_start_first_rejection() -> dict[str, str]:
    """Identical start bytes, different first diagnostic -- that difference IS the treatment."""
    out: dict[str, str] = {}
    for row in _g4loop_rows():
        key = f"{row['start_first_rejecting_gate']} {row['start_codes']}"
        prior = out.setdefault(row["gates"], key)
        if prior != key:
            raise AssertionError(f"{row['gates']} arm disagrees on its start rejection")
    return out


def _g4loop_full_g4_clean() -> tuple[int, int, set[int], set[str], bool]:
    """(runs with a G4 verdict, cases, mismatched values, shapes, all executed on device).

    The device flag comes from the ADMITTING records' ``oracle`` dict. A rejecting G4 record
    carries no ``oracle`` at all -- ``src/nomad/harness/check.py`` assembles it only on the admit
    path -- so the hardware attribution for the D-MISMATCH side rests on these records plus the
    session, not on the rejecting records. Sec.5.5 states that chain rather than implying the
    rejection record asserts it.
    """
    runs, cases, mismatched, shapes, device = 0, 0, set(), set(), True
    for run in sorted(_session_path(_SESSION_G4LOOP, "agentws").glob("graph-full-*")):
        latest = json.loads((run / "diagnostics/latest.json").read_text(encoding="utf-8"))
        results = ((latest.get("metrics") or {}).get("difftest") or {}).get("qkv_proj") or []
        if not results:
            continue  # the run that wrote no document; see _g4loop_no_document
        runs += 1
        oracle = (latest.get("metrics") or {}).get("oracle") or {}
        device &= oracle.get("execution") == "device" and oracle.get("simulated") is False
        for case in results:
            cases += 1
            mismatched.add(int(case["mismatched"]))
            shapes.add(case["shape"])
    return runs, cases, mismatched, shapes, device


def _g4loop_tests_only_mismatch_range() -> tuple[int, int, int]:
    """(runs rejected at G4, min, max) mismatched at 128x1024x3072 in the FINAL document."""
    counts = []
    for row in _g4loop_rows():
        if row["gates"] != "tests-only":
            continue
        if row["g4_status"] != "rejected":
            raise AssertionError(f"{row['run_id']} is not G4-rejected")
        if row["submissions_used"] == "0":
            continue  # wrote no document, so its reason is the skeleton's own L-UNSUPPORTED
        match = re.search(r"128x1024x3072: (\d+) of 393216", row["g4_reason"])
        if not match:
            raise AssertionError(f"{row['run_id']}: unparsed g4_reason {row['g4_reason']!r}")
        counts.append(int(match.group(1)))
    return len(counts), min(counts), max(counts)


def _g4loop_visible_mismatches() -> tuple[int, int, int]:
    """(all D-MISMATCH checks, post-run ladder probes, agent-visible).

    The last difftest record of a run is the harness's own probe, fired after the loop ended at
    ``run.json: submission``; the agent never saw it. Counting codes without this split inflates
    the result, which is the error this check exists to prevent.
    """
    total = probes = 0
    for run, records in _session_logs(_SESSION_G4LOOP, "graph-tests-only-*").items():
        final = json.loads(
            (_session_path(_SESSION_G4LOOP, "agentws") / run / "run.json").read_text(
                encoding="utf-8"
            )
        )["submission"]
        hits = [
            r
            for r in records
            if r.get("gate") == "difftest" and "D-MISMATCH" in (r.get("codes") or [])
        ]
        total += len(hits)
        probes += sum(1 for r in hits if r.get("submission") == final)
    return total, probes, total - probes


def _g4loop_repairs() -> tuple[int, int, int]:
    """(real-binding trajectories, how many end worse than they began, toy bindings repaired).

    A "repair" is only readable by following to the next check that actually REACHED difftest; the
    check right after a mismatch is usually ``parse`` or ``lower``, which says nothing about the
    numbers. Per binding, not per code count.
    """
    real = ("128x1024x3072", "1000x1000x3000")
    worse = trajectories = toy_fixed = 0
    for records in _session_logs(_SESSION_G4LOOP, "graph-tests-only-*").values():
        series: dict[str, list[int]] = {}
        for record in records:
            for case in ((record.get("metrics") or {}).get("difftest") or {}).get("qkv_proj", []):
                series.setdefault(case["shape"], []).append(int(case["mismatched"]))
        for shape in real:
            if len(series.get(shape, [])) >= 2:
                trajectories += 1
                worse += series[shape][-1] > series[shape][0]
        toy = series.get("1x64x64", [])
        toy_fixed += bool(toy) and toy[0] > 0 and toy[-1] == 0
    return trajectories, worse, toy_fixed


def _g4loop_reasoning_per_call() -> dict[str, int]:
    out = {}
    for gates in ("full", "tests-only"):
        arm = [r for r in _g4loop_rows() if r["gates"] == gates]
        tokens = sum(int(r["reasoning_tokens"] or 0) for r in arm)
        out[gates] = round(tokens / sum(int(r["api_calls"] or 0) for r in arm))
    return out


def _g4loop_cost_three_ways() -> tuple[float, float, float]:
    rows = _g4loop_rows()
    credits = _session_json(_SESSION_G4LOOP, "agentws/credits.json")
    delta = credits["credits_after"]["total_usage"] - credits["credits_before"]["total_usage"]
    return (
        round(sum(float(r["cost_usd"] or 0) for r in rows), 6),
        # one run has no provider figure: its model request failed before a billable call
        round(sum(float(r["provider_cost_usd"] or 0) for r in rows), 6),
        round(delta, 6),
    )


def _g4loop_tolerance_by_seed() -> dict[str, set]:
    """Which seeds' ShapeResults state the tolerance they compared at, and which do not.

    Seeds 1-3 are carried forward from the superseded session and record ``atol: null``; seeds 4-6
    ran after the fix and record ``atol: 0.02``. Sec.5.5 states the split. An earlier draft of this
    file made the blanket claim "no result in this session states its tolerance", which was true of
    the 6-run session and is false of the 12-run one -- exactly the drift this file exists to catch.
    """
    out: dict[str, set] = {}
    for run, records in _session_logs(_SESSION_G4LOOP, "graph-*").items():
        seed = run.rsplit("-s", 1)[-1]
        bucket = out.setdefault("seeds 1-3" if seed in {"1", "2", "3"} else "seeds 4-6", set())
        for record in records:
            for case in ((record.get("metrics") or {}).get("difftest") or {}).get("qkv_proj", []):
                bucket.add(case.get("atol"))
    return out


def _g4loop_speedups(shape: str) -> list[float]:
    out = []
    for records in _session_logs(_SESSION_G4LOOP, "graph-full-*").values():
        for record in records:
            for case in ((record.get("metrics") or {}).get("timing") or {}).get("qkv_proj", []):
                if case["shape"] == shape:
                    out.append(round(float(case["speedup"]), 3))
    return sorted(out)


# ---- The first whole-block G4, Host B (Sec.5.4, Sec.6) ---------------------------------------


def _gpu_delta_tally() -> dict[str, int]:
    """How the 13 mutants split by delta. Moves whenever a gate takes back a question."""
    out: dict[str, int] = {}
    for row in _on_gpu("bug_injection/on-gpu/gate_delta.csv"):
        out[row["delta"]] = out.get(row["delta"], 0) + 1
    return out


def _agent_g5() -> tuple[int, set[str], set[str], set[str], set[str]]:
    """The committed `admitted != good` artifact: every row clean at G4, spread wide at G5."""
    rows = _on_gpu("latency/on-gpu/agent_g5.csv")
    return (
        len(rows),
        {r["g4_ok"] for r in rows},
        {r["mismatched"] for r in rows},
        {r["oracle_execution"] for r in rows},
        {r["author"] for r in rows},
    )


def _agent_g5_speedups(shape: str) -> list[float]:
    return sorted(
        round(float(r["speedup"]), 3)
        for r in _on_gpu("latency/on-gpu/agent_g5.csv")
        if r["shape"] == shape
    )


def _agent_g5_landing_spots() -> tuple[list[float], int, int]:
    """Where the five agent-authored kernels land at the OTHER binding, plus the quoted counts.

    The ``1000x1000x3000`` enumeration is pinned above. This pins ``128x1024x3072`` as well,
    because Sec.5.5 once took its span from the first binding and its count ("three of the five at
    or below parity") from the second. Both halves were individually true, which is why the
    sentence read fine, and nothing in this file could see the mismatch while only one binding was
    pinned. The two counts are over ``1000x1000x3000``, the binding the sentence actually quotes:
    how many kernels are slower than eager, and how many land within 1.1% of it. The phrase "at
    parity" is gone from that sentence for the reason this check exists -- it has no agreed
    boundary, so 1.009 falls inside or outside it depending on the reader and no count built on it
    can be checked at all.
    """
    headline = _agent_g5_speedups("1000x1000x3000")
    return (
        _agent_g5_speedups("128x1024x3072"),
        sum(1 for v in headline if v < 1.0),
        sum(1 for v in headline if 0.989 <= v <= 1.011),
    )


def _block_g4(run: str = "blk1024") -> dict:
    return _session_json(_SESSION_BLOCK_G4, f"{run}/diagnostics/latest.json")


def _block_g4_verdict() -> tuple[str, int, int]:
    """(verdict, regions that lowered, diagnostics)."""
    latest = _block_g4()
    return latest["verdict"], len(latest["metrics"]["lowered"]), len(latest["diagnostics"])


def _block_g4_by_region() -> dict[str, tuple[str, str]]:
    """region -> (binding 1, binding 2), each 'pass' | 'mismatch' | 'refused'.

    Per BINDING, because the two are different claims: a refusal is the host declining a shape the
    document is not pinned to (``assume violated``, ``head_dim == 64, got 32``), which arrives as
    ``ok: False`` with ``0 of 0`` elements, and calling that a mismatch would report a loud refusal
    as a wrong answer. Sec.5.4 makes exactly that distinction, so the check has to as well.
    """
    latest = _block_g4()
    out: dict[str, tuple[str, str]] = {}
    for region, cases in latest["metrics"]["difftest"].items():
        verdicts = []
        for case in cases:
            if case["ok"]:
                verdicts.append("pass")
            elif int(case["numel"]) == 0:
                verdicts.append("refused")
            else:
                verdicts.append("mismatch")
        out[region] = tuple(verdicts)  # type: ignore[assignment]
    return out


def _block_g4_refusals() -> dict[str, str]:
    """The second binding's refusals, by region, as the host's own message. All trace to B13."""
    out = {}
    for diagnostic in _block_g4()["diagnostics"]:
        message = diagnostic["message"]
        if diagnostic["code"] == "D-CRASH" and "RuntimeError" in message:
            out[diagnostic["group"]] = message.split("RuntimeError: ", 1)[1][:48]
    return out


def _block_g4_attn_repaired() -> dict[str, object]:
    """`attn` at BOTH bindings, after the score-scale and head_dim fixes.

    This replaces a pin on the 153,435-of-157,696 mismatch at D=1024 and the head_dim == 32 crash
    at D=256. Both are now zero. The pin is kept rather than dropped because "the mismatch is gone"
    is the claim Sec.5.4 makes, and a check that merely asserted the region passes would not notice
    a tolerance having been widened to get it there -- so atol and rtol are returned too, and
    Sec.5.4 states that they are unchanged at 2e-2.
    """
    out: dict[str, object] = {}
    for run, shape in (("blk1024", "2x16x77x64x2x2"), ("blk256", "1x8x8x32x1x1")):
        for case in _block_g4(run)["metrics"]["difftest"]["attn"]:
            if case["shape"] == shape:
                out[run] = (case["mismatched"], case["numel"], case["atol"], case["rtol"])
                break
        else:
            raise KeyError((run, shape))
    return out


def _block_g4_both_bindings() -> dict[str, object]:
    """The headline: every region passes its OWN binding in both runs, and nothing is mismatched.

    ``own-binding passes`` counts, across both runs, the regions whose own-binding case is ok;
    ``mismatched anywhere`` is the honest guard -- a refusal arrives as ok: False with numel 0, so
    counting only failures would conflate the guard firing with a wrong answer. Sec.5.4 claims 12
    of 12 and zero mismatches, and both halves have to be checked or the paragraph overstates.
    """
    own = 0
    mismatched = 0
    refused = 0
    for run in ("blk1024", "blk256"):
        for cases in _block_g4(run)["metrics"]["difftest"].values():
            for case in cases:
                if not case["ok"] and int(case["numel"]) == 0:
                    refused += 1
                elif not case["ok"]:
                    mismatched += 1
        # the own-binding case is the one the run is named for
        for cases in _block_g4(run)["metrics"]["difftest"].values():
            index = 0 if run == "blk1024" else 1
            if cases[index]["ok"]:
                own += 1
    return {
        "own-binding passes (of 12)": own,
        "mismatched cases anywhere": mismatched,
        "refused cases": refused,
        "verdicts": tuple(_block_g4(r)["verdict"] for r in ("blk1024", "blk256")),
        "timing": tuple(_block_g4(r)["metrics"].get("timing") for r in ("blk1024", "blk256")),
    }


def _sdpa_ragged_key_mask() -> tuple[bool, bool, bool]:
    """Sec.6's counterexample: the ragged-key-edge defect, and the repair now in the document.

    Three things are pinned, because the paper quotes the document rather than a CSV: that the
    ``mask`` step on the key axis is still there (remove it and the defect returns), that its
    predicate is the key-index bound and not a query-axis one (the whole point is the AXIS), and
    that the document still records the figures Sec.6 quotes. This is a weaker kind of check than
    the rest of this file -- it pins a source file, not a measurement -- and it is here because
    the alternative is quoting a number with nothing behind it at all.
    """
    text = (ROOT / "examples/sdpa.pkir.yaml").read_text(encoding="utf-8")
    return (
        'where: "kt*tile.n + k_idx < S"' in text,
        "value: -.inf" in text,
        "202 of 616" in text and "1.23x" in text,
    )


def _block_g4_passing_counts() -> dict[str, list[int]]:
    latest = _block_g4()
    return {
        region: [c["numel"] for c in cases]
        for region, cases in latest["metrics"]["difftest"].items()
        if all(c["ok"] for c in cases)
    }


# -- Retired literals: the one check that looks at the PROSE ----------------------------------
#
# Every other check in this file compares the artifact against a TRANSCRIPTION of the paper -- the
# `expected` column. That design is deliberate and `:41` defends it: a regex over LaTeX would be a
# second thing to trust. But it has a consequence that bit us on 2026-12-15, and the lesson is a
# procedure, not a bug. If you update the transcription BEFORE the prose, the window between the
# two edits is GREEN AND WRONG -- the guard compares the artifact to a claim about a paper that
# does not yet say it, agrees with itself, and exits 0. Every downstream reader, including the
# coordinator who was about to commit, reads that 0 as "the paper agrees with the artifact". Edit
# the prose FIRST and the pin LAST: then the window is red and wrong, which is the safe failure.
#
# This check covers the gap that order leaves open, and it is a substring COUNT, never an
# extraction: it does not parse LaTeX and does not pull a value out of prose, so it is not a second
# thing to trust. Reading main.tex is already established here (see the `N figures` self-count).
#
# It is a count rather than an absence test because THIS paper deliberately carries its own retired
# figures -- Table 5's caption keeps four superseded reason strings, and Sec.5.4 names the 11-draw
# band it replaced. An absence test would forbid exactly that honesty, the same trap as a rule
# banning any point quote of `attn` (which would have banned the honest full range). A count fires
# in both directions: upward when a retired figure is quoted as current again, and downward when
# the sentence that records the supersession is deleted.
_RETIRED_LITERALS: dict[str, int] = {
    # 11 draws / 7 sessions / 33 rows, superseded 2026-12-15 by 32 draws / 28 sessions / 96 rows.
    "1.101--1.109": 0,  # Sec.A.8 names it as the superseded band, and says what it excluded
    # Was 1, requiring Sec.5.4 to name the sweep the median grew out of. The 2026-12-16 page
    # trim removed that body mention, and the disclosure is unharmed: Sec.A.8 still calls it
    # "the earlier 11-draw figure", gives its band and says it excluded 19 of the 36 draws we
    # now have. The GUARANTEE that the superseded band is named lives in the "1.101--1.109"
    # entry above, which is the stronger of the two anyway -- it pins the band itself, not a
    # phrase about it. At 0 this now also forbids reintroducing the old wording.
    "11 draws": 0,
    # Was `"seven sessions": 1`, tracking the retired '25% the first seven sessions showed' spread
    # that went with the 1x64x64 rewrite (its ceiling is now attributed to one loaded host, not to a
    # trend). That bare substring has stopped discriminating: the block population REACHED seven
    # sessions on 2026-12-15, so "seven sessions" is now a literally correct phrase appearing seven
    # times in Sec.5.4 and Sec.A.1, and the guard fired on true statements. Retargeted at the
    # distinctive wording of the retired claim instead, which is strictly better aimed -- the old
    # form permitted one occurrence of ANY text containing the substring, where this permits none of
    # the claim itself. If the trend reading ever comes back it still trips.
    "first seven sessions": 0,
    "33 measured": 0,
    "10 of 11": 0,
    "stable to under 2": 0,  # false at 32 draws: kernel_ms spans 2.86%
    # The misattached count: the span was 1000x1000x3000's and the count was 128x1024x3072's.
    "three of the five": 0,  # Sec.A.5 names the count it replaced; the span stays this binding's
    # `at parity` as a countable category -- it has no agreed boundary, so no count over it checks.
    "are at or below parity": 0,
    # Sec.7 claimed G1 and G2 ask questions "decidable from the document plus a YAML file" while
    # Sec.6, nine lines earlier, calls V-EQUIV "complete for nothing", V-OOB "a 32-witness bug
    # finder" and S-UNSUPPORTED "a conservative refusal, not a proof of inexpressibility" -- and
    # Sec.7 itself disclaimed it four lines later. A contradiction, not a stale figure, and it
    # survived because Sec.7 is the one section with no checker coverage: nothing there is a number.
    # It cannot be rescued by scoping to G1 alone; S-UNSUPPORTED is a G1 code and is incomplete too.
    "decidable from the document": 0,
}


def _retired_literals() -> dict[str, int]:
    """How many times each formally retired figure still appears in ``main.tex``.

    Whitespace is normalised first, because LaTeX wraps: a grep for a body sentence has already
    returned one false negative on this file by splitting across a line break, and a count that
    silently drops a wrapped occurrence would be worse than no count at all.
    """
    text = re.sub(r"\s+", " ", (ROOT / "report/main.tex").read_text())
    return {literal: text.count(literal) for literal in _RETIRED_LITERALS}


# --------------------------------------------------------------------------------------------
# (label, fetch, expected, where it appears in main.tex)
# --------------------------------------------------------------------------------------------

CHECKS: list[tuple[str, object, object, str]] = [
    (
        "retired figures still present in main.tex, by occurrence count",
        _retired_literals,
        _RETIRED_LITERALS,
        "whole paper",
    ),
    # ---- E2, Table 2 (summary) -------------------------------------------------------------
    ("E2 full all mutants", lambda: _summary("full", "all", "mutants"), 13, "Tab.2, abstract"),
    ("E2 full all caught", lambda: _summary("full", "all", "caught"), 12, "Tab.2, abstract"),
    ("E2 full all undecided", lambda: _summary("full", "all", "undecided"), 1, "Tab.2"),
    ("E2 full all admitted", lambda: _summary("full", "all", "admitted"), 0, "Tab.2, abstract"),
    ("E2 full caught_pct", lambda: _summary_pct("full"), 92.3, "Tab.2"),
    (
        "E2 full structural n/caught",
        lambda: (
            _summary("full", "structural", "mutants"),
            _summary("full", "structural", "caught"),
        ),
        (6, 6),
        "Tab.2",
    ),
    (
        "E2 full semantic n/caught",
        lambda: (_summary("full", "semantic", "mutants"), _summary("full", "semantic", "caught")),
        (7, 6),
        "Tab.2",
    ),
    (
        "E2 tests-only all caught",
        lambda: _summary("tests-only", "all", "caught"),
        7,
        "Tab.2, abstract",
    ),
    ("E2 tests-only all undecided", lambda: _summary("tests-only", "all", "undecided"), 6, "Tab.2"),
    ("E2 tests-only all admitted", lambda: _summary("tests-only", "all", "admitted"), 0, "Tab.2"),
    ("E2 tests-only caught_pct", lambda: _summary_pct("tests-only"), 53.8, "Tab.2"),
    (
        "E2 tests-only structural caught",
        lambda: _summary("tests-only", "structural", "caught"),
        5,
        "Tab.2",
    ),
    (
        "E2 tests-only semantic caught",
        lambda: _summary("tests-only", "semantic", "caught"),
        2,
        "Tab.2",
    ),
    # ---- E2, Table 3 (gate delta) ------------------------------------------------------------
    (
        "E2 'caught only with gates'",
        lambda: _delta_count("caught only with gates"),
        5,
        "Tab.3, Sec.5.2",
    ),
    (
        "E2 'gates catch it earlier'",
        lambda: _delta_count("gates catch it earlier"),
        5,
        "Tab.3, Sec.5.2",
    ),
    (
        "E2 'caught only without gates'",
        lambda: _delta_count("caught only without gates"),
        0,
        "Sec.5.2",
    ),
    (
        "m04 full",
        lambda: (
            _delta_field("m04-plan-pattern", "full_gate"),
            _delta_field("m04-plan-pattern", "full_codes"),
        ),
        ("G1", "S-PATTERN"),
        "Tab.3",
    ),
    (
        "m04 tests-only gate",
        lambda: _delta_field("m04-plan-pattern", "tests_only_gate"),
        "G4",
        "Tab.3",
    ),
    (
        "m04 artifact identical to control",
        lambda: _delta_field("m04-plan-pattern", "visible_to_execution"),
        "no (lowered artifact identical to control)",
        "Tab.3, Sec.5.2",
    ),
    (
        "m04 lowered sha == control sha (the EQUALITY, not the digest)",
        _m04_shares_the_control_digest,
        {"equal": True, "non-empty": True, "hosts agree": True},
        "Sec.5.2",
    ),
    (
        "m05 full",
        lambda: (
            _delta_field("m05-dropped-barrier", "full_gate"),
            _delta_field("m05-dropped-barrier", "full_status"),
        ),
        ("G2", "caught"),
        "Tab.3",
    ),
    (
        "m06 full",
        lambda: (
            _delta_field("m06-missing-store-wait", "full_gate"),
            _delta_field("m06-missing-store-wait", "full_codes"),
        ),
        ("G2", "V-RACE"),
        "Tab.3",
    ),
    (
        "m12 full",
        lambda: (
            _delta_field("m12-missing-pad", "full_gate"),
            _delta_field("m12-missing-pad", "full_codes"),
        ),
        ("G2", "V-OOB"),
        "Tab.3, Sec.5.2",
    ),
    (
        "m13 full",
        lambda: (
            _delta_field("m13-missing-mask", "full_gate"),
            _delta_field("m13-missing-mask", "full_codes"),
        ),
        ("G2", "V-OOB"),
        "Tab.3, Sec.5.2",
    ),
    (
        "m12/m13 predictions still say G4 (manifest unedited)",
        lambda: (
            _mutant_field("m12-missing-pad", "full", "expected_first_gate"),
            _mutant_field("m13-missing-mask", "full", "expected_first_gate"),
        ),
        ("G4", "G4"),
        "Sec.5.2",
    ),
    (
        "m10 full",
        lambda: (
            _delta_field("m10-oob-tile", "full_gate"),
            _delta_field("m10-oob-tile", "full_codes"),
        ),
        ("G1", "S-SLICE"),
        "Tab.3, Sec.5.2",
    ),
    (
        "m10 tests-only gate",
        lambda: _delta_field("m10-oob-tile", "tests_only_gate"),
        "G3",
        "Tab.3, Sec.5.2",
    ),
    (
        "m11 full",
        lambda: (
            _delta_field("m11-skipped-k-tile", "full_gate"),
            _delta_field("m11-skipped-k-tile", "full_status"),
        ),
        ("G4", "undecided"),
        "Tab.3, Sec.5.2",
    ),
    (
        "m11 artifact differs from control",
        lambda: _delta_field("m11-skipped-k-tile", "visible_to_execution"),
        "yes (lowered artifact differs from control)",
        "Sec.5.2",
    ),
    # m07/m08 were recorded as caught at G3 (`L-TEMPLATE`), i.e. LATER than the manifest predicted.
    # That was a stale artifact: a fresh local run and the GPU box's silicon run both catch them at
    # G1 (`S-CAPABILITY`), which is exactly what the manifest predicted, so `agreement` is now
    # `match` rather than "caught LATER than predicted". Triangulated three ways before changing.
    (
        "m07 full gate (matches prediction)",
        lambda: _delta_field("m07-stages-mismatch", "full_gate"),
        "G1",
        "Sec.5.2",
    ),
    (
        "m08 full gate (matches prediction)",
        lambda: _delta_field("m08-bad-stride", "full_gate"),
        "G1",
        "Sec.5.2",
    ),
    ("m09 full gate", lambda: _delta_field("m09-no-transpose", "full_gate"), "G3", "Tab.3"),
    ("m01 full gate", lambda: _delta_field("m01-unknown-key", "full_gate"), "G0", "Tab.3"),
    # ---- E2 on sm86 SILICON (Host B) -- the row the paper says matters -----------------------
    # 12-vs-7 is what a host that cannot run G4 reports. On silicon `full` is 13/13 and
    # `tests-only` is 10/13 with THREE ADMITTED, so the advantage is 3 mutants, not 5. Both pairs
    # are pinned here because the paper states both and calls the difference the result.
    (
        "E2 sm86 full (caught, undecided, admitted)",
        lambda: (
            _gpu_summary("full", "all", "caught"),
            _gpu_summary("full", "all", "undecided"),
            _gpu_summary("full", "all", "admitted"),
        ),
        (13, 0, 0),
        "Tab.2, abstract, Sec.5.2",
    ),
    (
        "E2 sm86 tests-only (caught, undecided, admitted)",
        lambda: (
            _gpu_summary("tests-only", "all", "caught"),
            _gpu_summary("tests-only", "all", "undecided"),
            _gpu_summary("tests-only", "all", "admitted"),
        ),
        (10, 0, 3),
        "Tab.2, abstract, Sec.5.2",
    ),
    (
        "E2 sm86 full structural/semantic caught",
        lambda: (
            _gpu_summary("full", "structural", "caught"),
            _gpu_summary("full", "semantic", "caught"),
        ),
        (6, 7),
        "Tab.2",
    ),
    (
        "E2 sm86 tests-only structural/semantic caught",
        lambda: (
            _gpu_summary("tests-only", "structural", "caught"),
            _gpu_summary("tests-only", "semantic", "caught"),
        ),
        (5, 5),
        "Tab.2",
    ),
    (
        "E2 sm86: WHICH mutants a tests-only loop admits",
        _gpu_admitted_under_tests_only,
        ["m04-plan-pattern", "m06-missing-store-wait", "m12-missing-pad"],
        "Tab.3, abstract, Sec.5.2",
    ),
    (
        "m06 on sm86: lowered artifact differs, and tests-only still admits it at G5",
        lambda: (
            _gpu_delta_field("m06-missing-store-wait", "tests_only_gate"),
            _gpu_delta_field("m06-missing-store-wait", "tests_only_status"),
            _gpu_mutant_field("m06-missing-store-wait", "tests-only", "lowered_vs_control"),
        ),
        ("G5", "admitted", "differs"),
        "Tab.3, Sec.5.2 (the V-RACE argument)",
    ),
    (
        "m05 on sm86: the OTHER race, which difftest does catch",
        lambda: (
            _gpu_delta_field("m05-dropped-barrier", "tests_only_gate"),
            _gpu_delta_field("m05-dropped-barrier", "tests_only_codes"),
        ),
        ("G4", "D-MISMATCH|D-MISMATCH|D-MISMATCH"),
        "Sec.5.2 (keeps the V-RACE claim honest)",
    ),
    (
        "m05/m13 counts do NOT reproduce (UB) while m11's does (deterministic) -- Sec.5.2",
        _difftest_count_reproducibility,
        {
            "m05 distinct counts": True,
            "m13 distinct counts": True,
            "m11 distinct counts": 1,
            "m11 count": ["363626"],
            "m11 worst": ["30.25"],
        },
        "Sec.5.2",
    ),
    (
        "doubling max_tokens is a MEASURED non-fix, n=2 -- Sec.5.5",
        _max_tokens_probe,
        {
            "runs": 2,
            "every run at max_tokens 65536": True,
            "none admitted": True,
            "none wrote plan.yaml": True,
            "every run hit max-steps": True,
            "a separate driver from the matrix": True,
            "both seeds START rejected at the same gate": True,
            "and END on opposite sides of it": True,
        },
        "Sec.5.5",
    ),
    (
        "attention_block generation 2b: the clean 0 of 6, and the retry policy DID run -- Sec.5.5",
        _gen2b,
        {
            "runs": 6,
            "one task only": ["attention_block"],
            "every run from ONE pinned start state": True,
            "none admitted": True,
            "none wrote plan.yaml": True,
            "runs that went 8 steps with 8 submissions": 3,
            "the full-gate ones reached G2": True,
            "retries actually spent": 22,
            "runs that spent one": 6,
            "every retry is empty-content": True,
        },
        "Sec.5.5, Sec.6",
    ),
    (
        "the E2 control passes BOTH arms -- the condition that makes 13 of 13 a result",
        _e2_control_is_admitted_under_both_arms,
        {
            "the control appears once per arm": True,
            "and both arms admit it, all the way to timing, exit 0": True,
            "it is labelled control, not a mutant class": True,
            "summary.csv has no control row": True,
        },
        "Sec.5.2, Sec.A.8",
    ),
    (
        "how the 13 registered mutant predictions came out -- Sec.6",
        _mutant_prediction_agreement,
        {
            "registered predictions (excluding the control)": 13,
            "control": ["m00"],
            "match": ["m01", "m02", "m03", "m04", "m05", "m06", "m07", "m08", "m09", "m10"],
            "caught EARLIER": ["m12", "m13"],
            "undecided": ["m11"],
        },
        "Sec.6",
    ),
    (
        "...and the SAME tally on sm86 silicon, which differs (m09 joins, match is 9 not 10)",
        _gpu_mutant_prediction_agreement,
        {
            "registered predictions (excluding the control)": 13,
            "control": ["m00"],
            "match": ["m01", "m02", "m03", "m04", "m05", "m06", "m07", "m08", "m10"],
            "caught EARLIER": ["m09", "m11", "m12", "m13"],
        },
        "Sec.6",
    ),
    (
        "...and the one prediction that was outright WRONG: tests-only on silicon admitted it",
        _gpu_mutant_tests_only_miss,
        ["m12"],
        "Sec.6, Sec.A.8",
    ),
    (
        "block G5: the ADMISSION reproduces, the SPEEDUP does not -- Sec.5.4",
        _block_g5,
        {
            "every row admitted at timing on device": True,
            "sessions (floor 4)": True,
            "every session is 12 rows": True,
            "sessions counting all 12": 4,
            "coverage DIFFERS between sessions": True,
            "counted rows per session, sorted": [8, 8, 8, 10, 12, 12, 12, 12],
            "reasons rows are excluded": [
                "no torch reference for this region",
                "timing harness error",
            ],
            "norm rows carrying a speedup": 8,
            "...but norm IS timed, in every one of its rows": True,
            "norm kernel_ms at D=1024": (0.1398, 0.1429),
            "norm kernel_ms at D=256": (0.030586, 0.033625),
            "qkv at D=1024 spans exactly 0.8132--0.8542": True,
            "attn at D=1024 below 1.0 in EVERY session": True,
            "attn at D=1024 spans exactly 0.5574--0.8012": True,
            "qkv below 1.0 in EVERY session": True,
            "norm at D=1024 spans exactly 0.5029--0.6276": True,
            "regions timed in EVERY session": ["attn", "merge", "out", "qkv"],
            "regions BELOW 1.0 at D=1024, each in every session comparing it": (
                "attn",
                "norm",
                "qkv",
            ),
            "regions ABOVE 1.0 at D=1024, each in every session comparing it": (
                "merge",
                "out",
                "split",
            ),
            "every region's sign at D=1024 is stable across sessions": True,
            "norm at D=1024 is lowest at BOTH ends of its band": True,
            "...but norm's band OVERLAPS attn's, so it is not uniformly worse": True,
            "D=256 wins in every session": True,
            "D=1024 over the FIXED set spans 0.87--1.03, straddling 1.0": True,
        },
        "Sec.5.4",
    ),
    (
        "block G4 reproduces in EVERY session since the attn repair (quantifier, not a tally)",
        _block_g4_reproduces_since_repair,
        {
            "sessions since the repair (floor 4)": True,
            "every one is 0 mismatched": True,
            "all of them report the identical tally": True,
            "the pre-repair session still carries a mismatch": True,
            "no unrecognised blk* workspace": [],
        },
        "Sec.5.4, Sec.6",
    ),
    (
        "full-arm 13/13 reproduces across sweeps, but the gate under it moved -- Sec.5.2",
        _full_arm_sweep_reproducibility,
        {
            "reproducing sweeps (floor 17)": True,
            "earlier sweeps": 3,
            "all since boundary are 13/0": True,
            "all before are 12/0": True,
            "m09 before is a harness error": True,
            "sweeps before the migration": 5,
            "pre-migration: m09 at L-TEMPLATE, m11 at D-MISMATCH": True,
            "from the migration on: both at V-EQUIV": True,
        },
        "Sec.5.2",
    ),
    (
        "m13 on sm86: ONE D-MISMATCH, at the one bound shape that exposes it (count varies: UB)",
        lambda: (
            _gpu_delta_field("m13-missing-mask", "tests_only_codes"),
            # The shape and the strict-subset property are pinnable; the count is not -- see
            # _difftest_count_reproducibility. An unmasked read is undefined behaviour and the
            # number of elements it disturbs is different in every session.
            _gpu_mutant_field("m13-missing-mask", "tests-only", "reason").split(":")[0],
            bool(
                re.match(
                    r"^1000x1000x3000: \d[\d,]* of 3,?000,?000 elements differ",
                    _gpu_mutant_field("m13-missing-mask", "tests-only", "reason"),
                )
            ),
        ),
        ("D-MISMATCH", "1000x1000x3000", True),
        "Tab.3, Sec.5.2 (the shape-witness argument)",
    ),
    (
        "m12 on sm86: predicted G4, ADMITTED, prediction left unedited",
        lambda: (
            _gpu_mutant_field("m12-missing-pad", "tests-only", "expected_first_gate"),
            _gpu_mutant_field("m12-missing-pad", "tests-only", "status"),
            _gpu_mutant_field("m12-missing-pad", "tests-only", "agreement"),
        ),
        ("G4", "admitted", "MISS: admitted"),
        "Tab.3, Sec.5.2",
    ),
    (
        "m04 on sm86: admitted, and byte-identical to the control",
        lambda: _gpu_mutant_field("m04-plan-pattern", "tests-only", "status"),
        "admitted",
        "Tab.3, abstract, Sec.5.2",
    ),
    (
        "m11 on sm86: the full stack's one undecided row is decided here",
        lambda: (
            _gpu_delta_field("m11-skipped-k-tile", "full_gate"),
            _gpu_delta_field("m11-skipped-k-tile", "full_status"),
        ),
        ("G2", "caught"),
        "Tab.3",
    ),
    # ---- E1, Table 5 (latency), BOTH hosts ----------------------------------------------------
    ("E1 total rows (Host A)", lambda: _latency_counts()[0], 31, "Tab.5, Sec.5.4"),
    ("E1 unavailable rows (Host A)", lambda: _latency_counts()[1], 31, "Tab.5, Sec.5.4"),
    (
        "E1 on sm86 (rows, measured, unavailable)",
        _gpu_block_latency,
        (31, 24, 7),
        "Tab.5, Sec.5.4",
    ),
    (
        "E1 on sm86: the empty NOMAD column blames the template, not the GPU",
        _gpu_nomad_column_reason,
        True,
        "Tab.5, Sec.5.4",
    ),
    (
        "E1 Host A reason strings, quoted verbatim in Tab.5's caption",
        _latency_reasons,
        {
            "no CUDA runtime on this host (torch.cuda.is_available() is False; this box is "
            "a trn2.48xlarge with no NVIDIA driver). G4/G5 and Compute Sanitizer cannot run "
            "here.",
            _BLOCK_REASON_GEOMEAN,
        },
        "Tab.5 (VOLATILE -- the latency track is still editing this sentence)",
    ),
    # ---- qkv_proj on sm86 silicon: G4 and the one quotable speedup ---------------------------
    (
        "qkv G4 on sm86 (rows, mismatched, max_abs_err, worst per-shape spread)",
        _gpu_g4_clean,
        (108, {"0"}, {"0.0625", "0.0"}, 1),
        "Sec.5.4",
    ),
    (
        "qkv G5 1000x1000x3000 -- the one defensible speedup (n, median, min, max)",
        lambda: _gpu_speedup("1000x1000x3000"),
        (36, 1.108, 1.096, 1.127),
        "Sec.5.4, abstract",
    ),
    (
        "qkv G5 1000x1000x3000 invariants (n, sessions, all above 1.09, all above 1.00)",
        _gpu_headline_invariants,
        (36, 32, True, True),
        "Sec.5.4, abstract",
    ),
    (
        "qkv G5 128x1024x3072 is PARITY: straddle, bimodal baseline, perfect sign separation, "
        "kernel excursions at the bottom of the range",
        _gpu_parity_structure,
        {
            "straddles 1.0": True,
            "torch_ms is bimodal, split DERIVED at its widest gap": True,
            "...and that gap dominates the next by at least 5x": True,
            "draws in the fast torch_ms cluster": 29,
            "...which is exactly the number below 1.0": True,
            "sign separation across that split is PERFECT": True,
            # 4, not the 3 the old hardcoded 0.0500 ms threshold reported. The rank coincidence runs
            # one draw deeper than the fitted constant could see, so retiring the threshold did not
            # just de-fragilise the check -- it found a slightly stronger version of the claim.
            "the k highest kernel_ms draws are exactly the k lowest speedups, k =": 4,
        },
        "Sec.5.4, abstract",
    ),
    (
        "qkv G5 1x64x64 is launch overhead, recorded and not quoted (n, median, min, max)",
        lambda: _gpu_speedup("1x64x64"),
        (36, 1.847, 0.942, 4.324),
        "Sec.5.4",
    ),
    (
        "qkv G5 1x64x64's ceiling and floor are mirror images of one host effect",
        _gpu_1x64x64_mirror_excursions,
        {
            "draws above 1.0": 35,
            "draws below 1.0": 1,
            "the ceiling session": "20261215-133005",
            "ceiling (kernel, torch) as multiples of each median": (0.96, 2.16),
            "the floor session": "20261215-145006",
            "floor (kernel, torch) as multiples of each median": (2.03, 1.0),
            "ceiling moved the baseline, floor moved the kernel": True,
            "145006 kernel_ms as a multiple of each shape's median": {
                "1x64x64": 2.03,
                "128x1024x3072": 1.1,
                "1000x1000x3000": 1.01,
            },
        },
        "Sec.A.8",
    ),
    # ---- Trainium on silicon -------------------------------------------------------------------
    (
        "trn2 G4 on device (bindings, mismatched, execution, simulated)",
        _trn2_g4,
        (3, {"0"}, {"device"}, {"False"}),
        "Sec.5.3, abstract",
    ),
    (
        "trn2 G5 measured, and speedup deliberately empty",
        _trn2_g5,
        ({"True"}, {"nrtpy-device-benchmark"}, {""}),
        "Sec.5.3",
    ),
    (
        "trn2 achieved GFLOP/s at 128x1024x3072 (stated; NOT divided by the vendor peak)",
        lambda: _trn2_achieved_gflops("128x1024x3072"),
        88.56,
        "Sec.5.3",
    ),
    (
        "E1 sm86 baselines (shapes, SDPA geomean, torch.compile geomean, vs eager)",
        _gpu_baseline_geomeans,
        (6, 1.7, 1.8),
        "Sec.5.4",
    ),
    (
        "...and the E1 table's own 24 rows, which disagree in the first decimal (shapes, SDPA, "
        "compile)",
        _gpu_block_latency_geomeans,
        (6, 1.70, 1.74),
        "Sec.5.4, Sec.A.11",
    ),
    # ---- E1, cost model ------------------------------------------------------------------------
    ("cost qkv flops", lambda: int(_cost_field("qkv_proj", "flops")), 805306368, "Sec.5.4"),
    (
        "cost qkv bytes/block",
        lambda: int(_cost_field("qkv_proj", "bytes_per_block")),
        270336,
        "Sec.5.4",
    ),
    (
        "cost qkv shared",
        lambda: int(_cost_field("qkv_proj", "shared_bytes")),
        37888,
        "Sec.5.3, Sec.5.4",
    ),
    (
        "cost qkv register",
        lambda: int(_cost_field("qkv_proj", "register_bytes")),
        16384,
        "Sec.5.3, Sec.5.4",
    ),
    ("cost qkv occupancy", lambda: int(_cost_field("qkv_proj", "occupancy_hint")), 2, "Sec.5.4"),
    ("cost rows unsupported", _cost_unsupported, 4, "Sec.5.4"),
    # ---- E3, Table 4 (portability) ---------------------------------------------------------------
    (
        "E3 portable retarget cost",
        lambda: (
            int(_retarget("portable", "retarget-devicespec-only", "files_changed")),
            int(_retarget("portable", "retarget-devicespec-only", "pkir_edits")),
            _retarget("portable", "retarget-devicespec-only", "files_changed_list"),
        ),
        (1, 0, "devicespec.yaml"),
        "Tab.4, abstract, Sec.5.3",
    ),
    (
        "E3 portable deepest admitted",
        lambda: _retarget("portable", "retarget-devicespec-only", "deepest_admitted_gate"),
        "G3",
        "Tab.4, Sec.5.3",
    ),
    (
        "E3 as-scaffolded first rejection",
        lambda: (
            _retarget("as-scaffolded", "retarget-devicespec-only", "first_rejecting_gate"),
            _retarget("as-scaffolded", "retarget-devicespec-only", "first_rejecting_codes"),
        ),
        ("G1", "S-CAPACITY|S-CAPABILITY|S-CAPABILITY|S-CAPABILITY|S-PLACEMENT"),
        "Tab.4, Sec.5.3",
    ),
    (
        "E3 as-scaffolded capacity reason (256 B register)",
        lambda: _retarget("as-scaffolded", "retarget-devicespec-only", "reason"),
        "register footprint 16384 B exceeds memory_tiers.register.capacity_bytes 256 B",
        "Sec.5.3",
    ),
    (
        "E3 as-scaffolded repaired cost",
        lambda: (
            int(
                _retarget(
                    "as-scaffolded", "retarget-after-placement-rekey+tier-roles", "files_changed"
                )
            ),
            int(
                _retarget(
                    "as-scaffolded", "retarget-after-placement-rekey+tier-roles", "pkir_edits"
                )
            ),
            _retarget(
                "as-scaffolded",
                "retarget-after-placement-rekey+tier-roles",
                "deepest_admitted_gate",
            ),
        ),
        (2, 1, "G3"),
        "Tab.4, Sec.5.3",
    ),
    (
        "E3 default-placement repaired cost",
        lambda: (
            int(_retarget("default-placement", "retarget-after-tier-roles", "files_changed")),
            int(_retarget("default-placement", "retarget-after-tier-roles", "pkir_edits")),
            _retarget("default-placement", "retarget-after-tier-roles", "deepest_admitted_gate"),
        ),
        (2, 1, "G3"),
        "Tab.4",
    ),
    # ---- E4 ablation ---------------------------------------------------------------
    (
        "E4 graph/full editable set",
        lambda: _ablation_editable("graph/full"),
        "plan.yaml;kernels/qkv_proj.pkir.yaml",
        "Sec.5.5",
    ),
    (
        "E4 kernel/full editable set",
        lambda: _ablation_editable("kernel/full"),
        "kernels/qkv_proj.pkir.yaml",
        "Sec.5.5",
    ),
    # ---- The agent matrix, Table 6 (96 runs, 2026-12-15T08:16--09:09Z) ------------------------
    # The earlier 24-run matrix lost 8 runs to a transient `ImportError` and left two
    # `kernel/tests-only` cells empty. This one drops nothing; `_agent_reached` pins that.
    # NOTE: these accessors aggregate over `ablation.csv` (one row per run) rather than indexing
    # `ablation_summary.csv` by (cell, start), which is no longer a key: the summary now has 33
    # rows keyed by (cell, start, device, prompt_arm), so the old accessor silently returned
    # whichever row came first. Aggregating from the per-run table is strictly stronger -- it
    # cannot be satisfied by a reordering -- and it is what the paper's own counts are.
    (
        "agent status counts",
        _agent_status_counts,
        {"admitted": 64, "agent-error": 32},
        "Tab.6, Sec.5.5",
    ),
    (
        "agent totals (runs, api_calls, tokens, list-rate usd)",
        _agent_totals,
        (96, 184, 3088445, 0.512554),
        "Tab.6, Sec.5.5",
    ),
    (
        "agent cost two ways (list rate, provider usage.cost, ratio)",
        _agent_cost_two_ways,
        (0.512554, 0.651149, 1.27),
        "Sec.5.5",
    ),
    (
        "agent reasoning share of completion tokens (%)",
        _agent_reasoning_share,
        95.8,
        "Sec.5.5, abstract",
    ),
    (
        "agent runs that reached the agent (total, admitted, failed)",
        _agent_reached,
        (96, 64, 32),
        "Tab.6, Sec.5.5",
    ),
    (
        "agent token sums (prompt, completion, reasoning)",
        _agent_token_sums,
        (577665, 2510780, 2406141),
        "Sec.5.5",
    ),
    (
        "invalid-YAML failures by start state (bad, n)",
        _yaml_failures_by_start,
        {"scratch": (6, 48), "unfused": (0, 48)},
        "Sec.5.5",
    ),
    (
        "agent failures attributable to the proposed schedule",
        _schedule_rejections,
        0,
        "Sec.5.5 (the categorical claim)",
    ),
    (
        "Table 6(b): (arm, start) -> (runs, admitted, invalid-YAML, reasoning-only)",
        _agent_arm_table,
        {
            ("v1", "scratch"): (22, 12, 6, 4),
            ("v1", "unfused"): (18, 11, 0, 7),
            ("v2", "scratch"): (26, 17, 0, 9),
            ("v2", "unfused"): (30, 24, 0, 6),
        },
        "Tab.6b, Sec.5.5",
    ),
    # Table 6(a). E4 is the first of these and it is a NULL RESULT: p = 1.000. The paper leads
    # with the mechanism (`_agent_plan_writes`) rather than the p-value, and says plainly that E4
    # is not decided by this data.
    (
        "Tab.6a mode: graph vs kernel (the E4 null)",
        lambda: _agent_contrast("mode", "graph", "kernel"),
        ("18/24", "23/32", 1.0),
        "Tab.6a, Sec.5.5",
    ),
    (
        "Tab.6a gates: full vs tests-only",
        lambda: _agent_contrast("gates", "full", "tests-only"),
        ("19/24", "22/32", 0.544),
        "Tab.6a, Sec.5.5",
    ),
    (
        "Tab.6a device: sm86 vs trn2 (the one significant contrast)",
        lambda: _agent_contrast("device", "sm86", "trn2"),
        ("24/27", "17/29", 0.015),
        "Tab.6a, Sec.5.5",
    ),
    (
        "Tab.6a start: scratch vs unfused",
        lambda: _agent_contrast("start", "scratch", "unfused"),
        ("17/26", "24/30", 0.243),
        "Tab.6a, Sec.5.5",
    ),
    (
        "device contrast pooled over both prompt arms",
        lambda: _agent_contrast("device", "sm86", "trn2", arm=None),
        ("39/48", "25/48", 0.004),
        "Sec.5.5",
    ),
    (
        "E4's mechanism: plan.yaml / graph.yaml writes, over runs that wrote anything",
        _agent_plan_writes,
        (0, 0, 64),
        "Sec.5.5 (why E4 is null)",
    ),
    (
        "...and WHICH of those two the agent could have written -- the premise under the null",
        _agent_write_allowlist,
        {
            "writable by the agent": ["kernels/qkv_proj.pkir.yaml", "plan.yaml"],
            "plan.yaml is reachable, so its zero is a measurement": True,
            "graph.yaml is NOT, so its zero is a tautology": True,
        },
        "Sec.5.5",
    ),
    (
        "E4's two arms started byte-identically: distinct start docs per (start, device)",
        _agent_start_states_identical,
        {
            ("scratch", "sm86"): 1,
            ("scratch", "trn2"): 1,
            ("unfused", "sm86"): 1,
            ("unfused", "trn2"): 1,
        },
        "Sec.5.5",
    ),
    (
        "the schema fix: (ladder ok, ladder errors, self-inconsistent rows)",
        _agent_ladder_health,
        (96, 0, 0),
        "Sec.5.5",
    ),
    (
        "G4 never ran in the agent matrix (undecided rows, distinct reasons)",
        _agent_g4_undecided,
        (71, 2),
        "Sec.5.5",
    ),
    (
        "device mechanism: from scratch, (admitted, runs, min steps) per device",
        _agent_steps_from_scratch,
        {"sm86": (20, 24, 1), "trn2": (9, 24, 4)},
        "Sec.5.5",
    ),
    (
        "prompt fix removed the failure class: v1 vs v2 invalid-YAML on scratch",
        _agent_yaml_fix,
        ("6/22", "0/26", 0.006),
        "Sec.5.5",
    ),
    (
        "prompt fix mechanism: under v1, scratch vs unfused",
        _agent_yaml_by_start_v1,
        ("6/22", "0/18", 0.024),
        "Sec.5.5",
    ),
    (
        "...and admission did NOT move: v1 vs v2 admitted on scratch",
        _agent_admission_did_not_move,
        ("12/22", "17/26", 0.557),
        "Sec.5.5 (the half that is a negative)",
    ),
    (
        "E4 on the six-op task: runs, admitted, statuses, files written (a null of a second kind)",
        _ablation_block,
        (12, 0, {"agent-error"}, {""}),
        "Sec.5.5",
    ),
    (
        "...and how many of those 12 died on step 1 (NOT read off the cleared files_written)",
        _ablation_block_steps,
        {"died on step 1": 10, "total runs": 12, "no retry ever ran, so calls == steps": True},
        "Sec.5.5",
    ),
    (
        "what we compete against: SDPA 1.7446x and torch.compile 1.8000x over eager, 6 shapes",
        _block_baseline_geomeans,
        {
            "shapes": 6,
            "sdpa over eager, geomean of per-shape medians": 1.7446,
            "torch.compile over eager": 1.8000,
            "and they are within 2-4% of each other": True,
            "every baseline row is correct and ok": True,
        },
        "Sec.A.1",
    ),
    (
        "trn2 tile sweep: the inherited sm86 schedule costs ~46x, at identical accuracy",
        _tile_schedule_sweep,
        {
            "tiles swept": ["128,128,128", "128,128,32", "128,512,128", "64,64,32"],
            "inherited sm86 tile over the trn2 maximum": {
                "128x1024x3072": 46.1,
                "1000x1000x3000": 39.4,
            },
            "us per trip below n=512, as a range": (2.668, 2.935),
            "every arm passes G4": True,
            "no mismatched element at any tile": True,
            "one max_abs_err per binding, unchanged by the schedule": {
                "128x1024x3072": ["0.0625"],
                "1x64x64": ["0.000244140625"],
            },
        },
        "Sec.5.3",
    ),
    (
        "curated rows that name their own session, and the files carrying the column",
        _curated_rows_naming_their_session,
        (615, 721, 5, 13),
        "Sec.5.2",
    ),
    (
        "Host B provenance: 32 of 33 sessions placeable, from two columns that agree",
        _on_gpu_provenance_coverage,
        {
            "curated sessions": 33,
            "placeable in the tree's history": 32,
            "with no commit under any spelling": ["041620"],
            "carriers, by exact column name": {
                "latency/on-gpu/compile_sessions.csv": "git_head",
                "latency/on-gpu/qkv_g4_g5.csv": "commit",
            },
            "coverage per carrier": {
                "latency/on-gpu/compile_sessions.csv": 28,
                "latency/on-gpu/qkv_g4_g5.csv": 32,
            },
            "the two carriers overlap on this many sessions": 28,
            "...and agree on every one of them": True,
            "distinct commits over the placeable sessions": 32,
            "the three env.json git_heads are ONE shared curation commit": True,
        },
        "Sec.5.2",
    ),
    (
        "reasoning tokens per API call by arm over BOTH committed matrices (1.46x, 206 calls)",
        _reasoning_per_call_matrix,
        {"full": 11691, "tests-only": 17074},
        "Sec.5.5 (the confound, the reproducible half)",
    ),
    (
        "the empty-content abort rate PER MODEL CALL that the retry bound was derived from",
        _abort_rate_per_call,
        {"qkv_proj": (26, 184), "attention_block": (12, 22)},
        "Sec.5.5",
    ),
    (
        "retry policy has not run ON THE MATRIX: pre-retry digest, retry columns empty",
        _retry_policy_has_not_run,
        ({"", "a913070cbb60e2fa"}, {""}),
        "Sec.5.5",
    ),
    (
        "the two curated tables that no check was reading: provenance pinned as sets",
        _curated_tables_declared_but_unread,
        {
            "block_g4 rows": 312,
            "block_g4 sessions": 9,
            "block_g4 regions": ["attn", "merge", "norm", "out", "qkv", "split"],
            "every block_g4 row is a device oracle, not a simulator": True,
            "every block_g4 row reports zero mismatches": True,
            "qkv_baselines rows": 3,
            "qkv_baselines: compile is slower than eager at every shape": True,
            "qkv_baselines is exact at every shape": True,
        },
        "Sec.5.4",
    ),
    (
        "the admission path is fail-closed by construction, with G5 the labelled exception",
        _admission_path_is_fail_closed,
        {
            "an admitted report cannot carry diagnostics: _admit has no such parameter": True,
            "a rejection must carry them: _reject takes diagnostics positionally": True,
            "_admit call sites": 8,
            "G4 encodes a non-decision as a rejection carrying D-UNAVAILABLE": True,
            "G5 admits without timing for non-CUDA backends (policy, labelled)": True,
        },
        "Sec.3",
    ),
    (
        "the occupancy_hint 774 bug is FIXED: absence returns null, and the field has no consumer",
        _occupancy_is_absent_not_guessed,
        {
            "the quoted ratio still floors to the published figure": 774,
            "trn2.yaml still omits workers_per_unit_max on purpose": True,
            "absence returns null BEFORE any capacity ratio is formed": True,
            "the whole repo reports occupancy_hint in exactly one place": 1,
            "that place is the cost model, so nothing consumes it": ["model.py"],
            "constructs() -- which computes the rollup -- is not given it": True,
        },
        "Sec.6",
    ),
    (
        "the derived G4 floor on silicon: 0.125 is 0.36 of a 0.34662 bound, so it was not fitted",
        _fused_g4_floor_on_silicon,
        {
            "atol_floor, to the 5 significant figures the paper quotes": 0.34662,
            "max_abs_err": 0.125,
            "max_abs_err as a fraction of the derived bound": 0.36,
            "elements that missed the old 2e-2 constant": 3,
            "the worst |ref| among those": 0.282,
            "rms |ref|": 31.3,
            "max |ref|": 154.875,
            "the shape binding, normalized axis included": "128x1024x1024x3072",
            "at the derived floor the row passes with zero mismatches": True,
            "the floor is used, not merely computed: atol_used == atol_floor": True,
        },
        "Sec.3",
    ),
    (
        "V-EQUIV declares three incompletenesses, and the opaque set includes max",
        _v_equiv_declared_incompleteness,
        {
            "opaque_degree counts every non-element atom, so a max counts too": True,
            "the threshold is more than one opaque factor in one product term": True,
            "a difference above the threshold raises Skip, so it is never reported": True,
            "its message names all three opaque kinds": True,
            "the degree gate runs before the has_max decline": True,
            "dtype, a declared dtype and the final rounding are all the identity": True,
            "agreement is decided for one shape, not proved for every shape": True,
        },
        "Sec.3",
    ),
    (
        "T10 re-gated: 12 of 12 rejected at G1, 60 S-CAPABILITY, one defect in four spellings",
        _ablation_t10_crosscheck,
        {
            "runs": 12,
            "every ladder ran (no harness_error)": True,
            "every document is the agent's own": True,
            "rejected at G1 by the full stack": 12,
            "codes, with multiplicity": {"S-CAPABILITY": 60},
            "S-CAPABILITY per run": [5],
            "malformed slot spellings": {"A_free": 8, "free_a": 2, "A": 1, "free": 1},
        },
        "Sec.5.5",
    ),
    (
        "T10: retries buy survival (4/6 vs 1/6) and do not buy repairs (0/12), one knob varied",
        _ablation_t10,
        {
            "max_retries is the ONLY column that varies": ["max_retries"],
            "rows": 12,
            "by arm": {
                "0": {
                    "runs": 6,
                    "survived (max-steps, not success)": 1,
                    "died on an unusable reply": 5,
                    "retries": 0,
                    "retry kinds": [],
                },
                "2": {
                    "runs": 6,
                    "survived (max-steps, not success)": 4,
                    "died on an unusable reply": 2,
                    "retries": 8,
                    "retry kinds": ["empty-content"],
                },
            },
            "admitted, over both arms": 0,
            "loop admissions, over both arms": 0,
            "in-loop codes, with multiplicity": {"D-MISMATCH": 59, "L-TEMPLATE": 23},
            "in-loop checks": 47,
        },
        "Sec.5.5",
    ),
    (
        "Sec.5.5's mechanism: D-MISMATCH names no node, L-TEMPLATE does, and the loop cycles",
        _agent_diagnostic_locality,
        {
            "D-MISMATCH pointers": ["/body"],
            "archived diagnostic records by code (NOT the in-loop count)": {
                "L-UNSUPPORTED": 2,
                "D-MISMATCH": 23,
                "L-TEMPLATE": 1,
            },
            "L-TEMPLATE pointers": ["/body/1/for/body/2/matmul/a"],
            "T10 runs": 12,
            "final documents in the staged form L-TEMPLATE asks for": 11,
            "runs with a D-MISMATCH -> L-TEMPLATE regression": 7,
            "runs reaching a 4th in-loop check": 6,
            "...of those, how many regressed": 6,
            "control session 041620, by arm": {
                "full": {"runs": 6, "regressed": 0, "admitted": 5, "ending at difftest": 0},
                "tests-only": {"runs": 6, "regressed": 1, "admitted": 0, "ending at difftest": 5},
            },
            "driver.py imports explain": False,
        },
        "Sec.5.5",
    ),
    (
        "Host B's block-latency reason strings, which Table 5 also quotes verbatim",
        _latency_reasons_on_gpu,
        {
            "fastest of eager, sdpa, compile: compile",
            "fastest of eager, sdpa, compile: sdpa",
            _BLOCK_REASON_HOST_B,
            _BLOCK_REASON_GEOMEAN_HOST_B,
        },
        "Sec.5.4, Table 5 caption",
    ),
    (
        "compile-vs-eager: every session inside the published ranges, identity in all of them",
        _qkv_baselines_across_sessions,
        {
            "sessions at or above the recorded floor": True,
            "shapes measured": ("M1-K64-N64", "M1000-K1000-N3000", "M128-K1024-N3072"),
            "values outside the published per-shape ranges": {},
            "geomeans outside the published range": [],
            "1000x1000x3000 byte-identical in EVERY session": True,
        },
        "Sec.5.4",
    ),
    (
        "trn2 torch baseline: compile loses to eager everywhere, and we lose to both on the GEMMs",
        _trn2_torch_baseline,
        {
            "eager ms": {
                "M1-K64-N64": 0.111,
                "M1000-K1000-N3000": 0.1827,
                "M128-K1024-N3072": 0.1313,
            },
            "compile ms": {
                "M1-K64-N64": 0.1443,
                "M1000-K1000-N3000": 0.2084,
                "M128-K1024-N3072": 0.1604,
            },
            "compile is SLOWER than eager at every binding": True,
            "how much slower we are than eager, the two real GEMMs": {
                "M128-K1024-N3072": 69,
                "M1000-K1000-N3000": 401,
            },
            "the small shape inverts, which we do not claim": True,
            "host driver, which no CPU-only run can report": "2.32.6.0",
            "the torch-neuronx build the loader accepted": "2.13.3.0.1907+a64e62ea3.dev",
        },
        "Sec.5.3",
    ),
    (
        "m12 under tests-only is byte-for-byte the control's record, and G2 catches it",
        _m12_is_indistinguishable_from_control,
        {
            "m12 tests-only": ("G5", "", "0", "admitted"),
            "control tests-only": ("G5", "", "0", "admitted"),
            "records match": True,
            "m12 full": ("G2", "V-OOB", "1", "caught"),
            "visible to execution": "yes (lowered artifact differs from control)",
        },
        "Sec.5.2",
    ),
    (
        "m12 across devices: one witness, two code generators, and the trn2 diff is prose",
        _m12_across_devices,
        {
            "witness identical across devices": True,
            "trn2 full": ("G2", "V-OOB", "1"),
            "trn2 tests-only body unchanged": "yes",
            "trn2 tests-only still differs": "differs",
            "trn2 lines control/mutant": ("72", "72"),
            "sm86 tests-only body unchanged": "no",
            "sm86 lines control/mutant": ("156", "178"),
            "plain trn2 init rejecting gate": "G1",
            "no row reaches G4": True,
        },
        "Sec.5.2",
    ),
    (
        "the block-latency runner's own refusal to time a whole block, quoted in Sec.5.4",
        _block_latency_runner_declines,
        True,
        "Sec.5.4",
    ),
    (
        "fold_attn_scale is out of the catalog and its flag still has no consumer",
        _fold_attn_scale_is_withdrawn,
        (("fold_norm_gain", "norm_as_row_scale"), False, False),
        "Sec.6",
    ),
    (
        "the in-loop diagnostic tally over the 96 runs: runs, in-loop checks, all checks, codes",
        _in_loop_tally,
        (96, 152, 536, {"S-CAPABILITY": 74, "L-TEMPLATE": 65, "V-RACE": 28, "P-UNKNOWN-KEY": 2}),
        "Sec.5.5, Sec.8",
    ),
    (
        "...and the same count on the GPU box, in CODES so the units match: in-loop vs probe",
        _g4loop_in_loop_mismatch_codes,
        (17, 10),
        "Sec.5.5, Sec.8",
    ),
    # ---- Experiment 2's agent half: re-gating a tests-only loop's own output ------------------
    (
        "crosscheck (tests-only runs re-gated, admitted at G3, rejected at G1)",
        _crosscheck_counts,
        (48, 33, 15),
        "Sec.5.5",
    ),
    (
        "crosscheck: what the full stack rejected them for, per document",
        _crosscheck_defects,
        {"S-CAPABILITY (slot name)": 12, "S-CAPABILITY": 1, "S-CAPACITY": 2},
        "Sec.5.5",
    ),
    (
        "crosscheck: agent-authored only (rejected, admitted at G3)",
        _crosscheck_agent_authored,
        (13, 31),
        "Sec.5.5",
    ),
    (
        "crosscheck holds in both prompt arms",
        lambda: _crosscheck_split("prompt_arm"),
        {"v1": (6, 10), "v2": (9, 23)},
        "Sec.5.5",
    ),
    (
        "crosscheck holds on both devices",
        lambda: _crosscheck_split("device"),
        {"sm86": (9, 21), "trn2": (6, 12)},
        "Sec.5.5",
    ),
    # ---- Table 6(c): the 6 runs with a real G4 inside the loop --------------------------------
    #
    # Read the module note above ``_g4loop_rows``: where the CSV and the per-run log disagree, these
    # check the LOG, because every claim in Sec.5.5 about this session is about what the loop saw
    # while running. ``p = 0.100 at n = 6`` is not significance and the paper says so in the same
    # sentence; this check exists so that the number cannot drift into looking like one.
    (
        "Tab.6c gates: full vs tests-only, admitted with a real G4 in the loop (INCLUSIVE)",
        lambda: (
            _g4loop_admitted("full"),
            _g4loop_admitted("tests-only"),
            round(_fisher(5, 1, 0, 6), 5),
        ),
        ((5, 6), (0, 6), 0.01515),
        "Tab.6c, Sec.5.5, abstract",
    ),
    (
        "...and the same contrast excluding the one run per arm that wrote no document",
        lambda: (
            _g4loop_admitted_excluding_no_document("full"),
            _g4loop_admitted_excluding_no_document("tests-only"),
            round(_fisher(5, 0, 0, 5), 5),
        ),
        ((5, 5), (0, 5), 0.00794),
        "Tab.6c, Sec.5.5",
    ),
    (
        "...the two no-document runs, one per arm, and what the ladder rejected (the SKELETON)",
        _g4loop_no_document,
        {"full": "static S-CAPABILITY|S-CAPABILITY", "tests-only": "lower L-UNSUPPORTED"},
        "Sec.5.5",
    ),
    (
        "every tests-only run that wrote a document died on the reasoning-only abort",
        _g4loop_tests_only_abort_class,
        (5, 5),
        "Sec.5.5 (the confound)",
    ),
    (
        "Tab.6c arms differ in `gates` and nothing else",
        _g4loop_arms_comparable,
        True,
        "Tab.6c, Sec.5.5",
    ),
    (
        "...and identical start bytes get a different first diagnostic (that IS the treatment)",
        _g4loop_start_first_rejection,
        {"full": "G1 S-CAPABILITY|S-CAPABILITY", "tests-only": "G3 L-TEMPLATE"},
        "Sec.5.5",
    ),
    (
        "G4-loop full arm: cases, mismatched values, bindings, executed-on-device",
        _g4loop_full_g4_clean,
        (5, 15, {0}, {"128x1024x3072", "1000x1000x3000", "1x64x64"}, True),
        "Sec.5.5",
    ),
    (
        "G4-loop tests-only arm: G4-rejected runs and their final mismatch count of 393,216",
        _g4loop_tests_only_mismatch_range,
        (5, 300936, 311791),
        "Sec.5.5",
    ),
    (
        "G4-loop D-MISMATCH checks: total, post-run ladder probes, AGENT-VISIBLE",
        _g4loop_visible_mismatches,
        (12, 5, 7),
        "Sec.5.5, Sec.8",
    ),
    (
        "G4-loop real-binding trajectories, how many ended worse, toy bindings repaired",
        _g4loop_repairs,
        (10, 8, 1),
        "Sec.5.5 (the agent repaired 0 of 7)",
    ),
    (
        "G4-loop reasoning tokens per API call, by arm (the confound)",
        _g4loop_reasoning_per_call,
        {"full": 7729, "tests-only": 15499},
        "Sec.5.5, Sec.6",
    ),
    (
        "G4-loop cost: list rate, provider usage.cost, account total_usage delta",
        _g4loop_cost_three_ways,
        (0.086272, 0.126954, 0.137735),
        "Sec.5.5",
    ),
    (
        "which seeds state the tolerance they compared at -- 1-3 (carried forward) do NOT, 4-6 do",
        _g4loop_tolerance_by_seed,
        {"seeds 1-3": {None}, "seeds 4-6": {0.02}},
        "Sec.5.5",
    ),
    (
        "G4-loop admitted kernels' speedup at 1000x1000x3000 -- G4 clean, G5 says one is slow",
        lambda: _g4loop_speedups("1000x1000x3000"),
        [0.591, 0.958, 1.009, 1.01, 1.088],
        "Sec.3, Sec.5.5",
    ),
    (
        "G4-loop admitted kernels' speedup at 128x1024x3072",
        lambda: _g4loop_speedups("128x1024x3072"),
        [0.612, 0.938, 0.98, 1.054, 1.057],
        "Sec.5.5",
    ),
    (
        "E2 delta tally over the 13 mutants -- moves when a gate takes back a question",
        _gpu_delta_tally,
        {"gates catch it earlier": 9, "caught only with gates": 3, "same": 1},
        "Tab.3, Sec.5.2",
    ),
    (
        "admitted != good: every agent-authored G5 row is clean at G4 and executed on device",
        _agent_g5,
        (15, {"True"}, {"0"}, {"device"}, {"agent"}),
        "Sec.3, Sec.5.5",
    ),
    (
        "...and their G5 spread at 1000x1000x3000, against our hand-written median 1.109",
        lambda: _agent_g5_speedups("1000x1000x3000"),
        [0.591, 0.958, 1.009, 1.01, 1.088],
        "Sec.5.5",
    ),
    (
        "...and the other binding, with the two counts Sec.5.5 quotes (slower, within 1.1%)",
        _agent_g5_landing_spots,
        ([0.612, 0.938, 0.98, 1.054, 1.057], 2, 2),
        "Sec.5.5",
    ),
    # ---- The first whole-block G4, Host B -----------------------------------------------------
    (
        "block G4: verdict, regions lowered, diagnostics",
        _block_g4_verdict,
        ("rejected", 6, 4),
        "Sec.5.4, Sec.6, abstract",
    ),
    (
        "block G4 per region/binding at D=1024 -- ALL six pass; refusals are not mismatches",
        _block_g4_by_region,
        {
            "norm": ("pass", "refused"),
            "qkv": ("pass", "pass"),
            "split": ("pass", "refused"),
            "attn": ("pass", "refused"),
            "merge": ("pass", "refused"),
            "out": ("pass", "pass"),
        },
        "Sec.5.4, Sec.6",
    ),
    (
        "block G4: every region passes its own binding in BOTH runs, nothing mismatched anywhere",
        _block_g4_both_bindings,
        {
            "own-binding passes (of 12)": 12,
            "mismatched cases anywhere": 0,
            "refused cases": 8,
            "verdicts": ("rejected", "rejected"),
            "timing": (None, None),
        },
        "Sec.5.4, Sec.6, abstract",
    ),
    (
        "block G4: attn repaired at both bindings, with the tolerance UNCHANGED at 2e-2",
        _block_g4_attn_repaired,
        {"blk1024": (0, 157696, 0.02, 0.02), "blk256": (0, 2048, 0.02, 0.02)},
        "Sec.5.4, Sec.6",
    ),
    (
        "block G4: the element counts behind the two regions that pass",
        _block_g4_passing_counts,
        {"qkv": [473088, 6144], "out": [157696, 2048]},
        "Sec.5.4",
    ),
    (
        "...and the second binding refuses BY NAME in every region that does not serve it (B13)",
        _block_g4_refusals,
        {
            "norm": "assume violated: D == 1024",
            "split": "assume violated: D == 1024",
            "merge": "assume violated: D == 1024",
            "attn": "this kernel was lowered for head_dim == 64, got ",
        },
        "Sec.5.4",
    ),
    (
        "sdpa ragged-key mask: predicate on the KEY axis, -inf fill, 202/616 and 1.23x recorded",
        _sdpa_ragged_key_mask,
        (True, True, True),
        "Sec.6 (the counterexample to static admission)",
    ),
    # ---- DeviceSpec honesty markers ------------------------------------------------
    ("trn2 fields marked UNVERIFIED", _unverified_fields, 3, "Sec.2.3, Sec.6"),
    (
        "trn2 peak_flops declared empty",
        lambda: "peak_flops: {}" in _trn2_text(),
        True,
        "Sec.2.3, Sec.5.3",
    ),
    (
        "trn2 register capacity 256 B",
        lambda: "capacity_bytes: 256" in _trn2_text(),
        True,
        "Sec.5.3",
    ),
]


# Numbers in the paper that come from running a tool, or from raw runner output that
# ``.gitignore`` excludes, rather than from a committed file. Each carries the command that
# reproduces it. These are a review step, not an automated one.
UNCHECKABLE: list[tuple[str, str]] = [
    (
        "CPU suite: 562 passed, 92 deselected (measured at ba77b36, 2026-12-16T00:55Z; was 354 at "
        "7fc0150 09:45Z -- pure growth, the deselect count never moved). Re-stamp the commit AND "
        "the time with the number: the stamp is the only thing telling a reader this is a hand "
        "figure. The previous stamp read '2db3b11, 17:20Z', but 2db3b11 was committed 14:57Z and "
        "17:20Z had not happened yet -- a stamp whose time no clock could have produced. CHECK A "
        "RE-STAMP AGAINST `git show -s --format=%cI <commit>` AND against the wall clock: a wrong "
        "time looks exactly like a right one, and this one survived every green run",
        '.conda/nomad/bin/python -m pytest -m "not gpu and not nki" -q',
    ),
    (
        "The appendix's '37 unit tests' for the fused norm_gemm template is "
        "tests/unit/test_lowering_fused.py, which collects exactly 37. Re-derive it from THAT "
        "file: "
        "`-k fused` across tests/unit collects 112 and test_fused_difftest.py collects 32, so the "
        "figure is only reproducible against the named file. Never obtain a test count by grepping "
        "for a marker: three files carry a module-level `pytestmark`, so grepping "
        "`pytest.mark.gpu` "
        "undercounts the gpu suite to 5 where `--collect-only` reports 22 of 653",
        ".conda/nomad/bin/python -m pytest tests/unit/test_lowering_fused.py --collect-only -q",
    ),
    (
        "Neuron suite: 66 passed, 4 skipped (re-measured at ba77b36, 2026-12-16T00:30Z, SEPARATELY "
        "from the CPU half -- different env, so one commit stamp covers both only when both were "
        "actually re-run; do not carry one half's stamp over to the other). The 4 are "
        "tests/nki/test_nki_device.py:146,160,179,193, which skip in this env because `nrtpy` is "
        "installed in .conda/nomad-trn-dev instead -- verified both ways: find_spec('nrtpy') is "
        "None under .conda/nomad-nki and resolves under .conda/nomad-trn-dev. Read the skip text "
        "carefully: its second clause blames the PLATFORM (libnrt ships only for amd64 Linux), "
        "which is NOT why it skips here -- this host is amd64 Linux with /dev/neuron0 present. It "
        "is the missing wheel, and the paper says so",
        "PATH=/opt/aws/neuron/bin:$PATH .conda/nomad-nki/bin/python -m pytest -m nki -q -rs",
    ),
    (
        # Re-measured 2026-12-15 and the paper was stale on all four figures: it said 14/5820/8/2.
        # The old attribution was also wrong once the counts moved -- "the 8 deletions ARE the
        # inverted assertion" was true at 8 and is false at 13, where the inversion accounts for 5
        # (test_harness_workspace.py) and a SECOND inversion of the same block-admission fact for 4
        # more (test_agent_loop.py). A claim of the form "all of X is Y" has to be re-derived when
        # X changes, not carried forward; that is why the grep is in the command below.
        "21 added test files (9839 insertions at a754ab7, 13 deletions) + 4 extended since "
        "e8d9b5c. THE PAPER SAYS 'over 9,800', a floor, because this drifted 9805 -> 9839 "
        "within a day on our own test additions, and a floor can only be confirmed by more "
        "of them; the 13 "
        "deletions are replaced expectations -- TWO block-admission inversions (5 + 4 lines), the "
        "default model id and the rewrite-sequence count -- not a weakening, and no xfail exists",
        "git diff --stat e8d9b5c HEAD -- tests/ ; git diff e8d9b5c HEAD -- tests/ | grep '^-'",
    ),
    (
        "portable PKIR md5 654d986cfb6ce19a9ed14e71013174d3 admitted G3 on sm86 and G1 on trn2 "
        "(G4/G5 on each box need that box's runtime; see the two device checks above)",
        "nomad init qkv_proj <ws> --device {sm86,trn2}; cp the portable doc; "
        "nomad check <ws> --upto {G3,G1}",
    ),
    (
        "trn2 lowered artifacts: qkv_proj.py 3616 B, qkv_proj.neff ~7 kB (6991 B in the committed "
        "device run, 6996 B in the simulator run -- the NEFF is NOT byte-reproducible, which is "
        "why Sec.5.3 quotes a magnitude and not a digit)",
        "ls -l results/runs/trn2-device-qkv/lowered/",
    ),
    (
        "sm86 lowered: qkv_proj.cu 6893 B, qkv_proj.ptx 23074 B, "
        ".version 9.2 .target sm_86, nvcc 13.2.86",
        "nomad check <sm86-ws> --upto G3 ; nvcc --version",
    ),
    (
        "Sec.5.3's join between E3 and the execution results: the portable document and the "
        "device-keyed scaffold lower to BYTE-IDENTICAL sm86 CUDA -- both 6893 B, "
        "sha256 7e58cd27f888da6060004085a076f42eba97489022e1629f6b3cd16d5a245d50. Five PKIR "
        "lines differ (two tiers -> roles, placement.sm86 -> placement.default); zero bytes of "
        ".cu differ. This is what lets G4/G5 on the GPU box count as evidence about the PORTABLE "
        "document and not merely about the scaffold",
        "nomad init qkv_proj <a> --device sm86 ; nomad init qkv_proj <b> --device sm86 ; "
        "sed -i 's/tier: shared/tier: scratch/;s/tier: register/tier: accumulator/;"
        "s/^\\( *\\)sm86:$/\\1default:/' <b>/kernels/qkv_proj.pkir.yaml ; "
        "for w in <a> <b>; do nomad check $w --upto G3; done ; "
        "sha256sum <a>/lowered/qkv_proj.cu <b>/lowered/qkv_proj.cu",
    ),
    (
        # ONLY the test count is a paper figure (Sec.A at `covered by 37 unit tests`); the line
        # count and footprint are context and the paper quotes neither. Recorded because the 840
        # was stale by 47 lines while this list told a reader to run `wc -l` -- which is how a
        # verification aid becomes a false alarm. Re-measured 2026-12-15: 887 lines, 37 tests pass.
        "fused norm_gemm template: 37 unit tests pass (THE paper figure); "
        "887 lines and 43584 B scratch / 49408 B register are context, not quoted",
        "wc -l src/nomad/lowering/cuda/fused_norm_gemm.py ; "
        "pytest tests/unit/test_lowering_fused.py -q",
    ),
    (
        "Compute Sanitizer unavailable on the GPU box: 'Device not supported' under WSL2/WDDM, "
        "only /dev/dxg present, and the attach failure returns exit 0",
        "gpu/out/20261215-031003-DESKTOP-B4P9GC3/sanitizer-t1.log ; docs/blockers.md B3",
    ),
    (
        "trn2 vendor peak quoted in Sec.5.3: _PEAK_OPS_PER_SEC['trn2'] = 128*128*2*2.4e9 "
        "(78.64 TFLOP/s/NeuronCore), from the pinned neuronx-cc 2.29.16866.0",
        "sed -n '701,714p' .conda/nomad-trn-dev/lib/python3.11/site-packages/nki/compiler/"
        "ncc_driver.py",
    ),
    (
        "what the agent wrote, Sec.5.5: across the 29 scratch-admitted documents the buffer tiers "
        "are scratch x67, accumulator x29, global x3 (no shared, no register); 29/29 use "
        "worker_tile (27 with .unit, 2 with the .mma alias); 5/29 key placement under `default`. "
        "NOT CHECKED HERE because it is derived from the run trees under results/, which "
        ".gitignore excludes -- if this claim needs pinning, the runner should emit the tally "
        "into a curated CSV column",
        "grep -h '  *tier:' results/ablation/*/kernels/qkv_proj.pkir.yaml | sort | uniq -c",
    ),
    (
        "5 diagnostics when the legacy doc is retargeted to trn2 (the report cap is 5)",
        "nomad init qkv_proj <ws> --device trn2; cp the sm86 scaffold over kernels/; "
        "nomad check <ws> --upto G1",
    ),
    (
        "pilot-03 admitted G0/G1/G2 with 0 diagnostics, rejected at G3 L-TEMPLATE "
        "'expected fill, for, copy, copy'. The three pilots ran at max_tokens 4096 and are NOT "
        "pooled with the 96-run matrix, which ran at 32768",
        "cat results/runs/pilot-03/log.jsonl results/runs/pilot-03/diagnostics/latest.json",
    ),
    (
        "nomad explain V-OOB / V-EQUIV strings quoted in Sec.3. HAND-VERIFIED 2026-12-15: V-OOB's "
        "quoted clause matches the live output verbatim. V-EQUIV's three incompletenesses all "
        "match equiv.py, but Sec.3 had narrowed the third to a 'transcendental' factor when "
        "opaque_degree counts a reciprocal and a max as well -- paper and Skip message both fixed, "
        "and the structure is now pinned by the V-EQUIV check above rather than left to a reader",
        "nomad explain V-OOB ; nomad explain V-EQUIV ; nomad explain V-DEADLOCK",
    ),
    (
        "27 diagnostic codes: P-* 2, S-* 10, V-* 4, L-* 7, D-* 4. V-EQUIV is no longer a "
        "reserved code: src/nomad/verifier/equiv.py implements it, check.py wires it into "
        "G2, and tests/unit/test_verifier_equiv.py is 53 passing tests (the paper quotes no "
        "number here; this one is context and was stale at 42)",
        "grep -rhoE '\"[PSVLD]-[A-Z-]+\"' src/nomad --include=*.py | sort -u | wc -l",
    ),
    (
        "Sec.4's 'over 18,000 lines': a bound rather than a digit, because four tracks are still "
        "landing code (it moved by 739 lines during one editing session)",
        "find src/nomad -name '*.py' | xargs wc -l | tail -1",
    ),
    (
        "Sec.5.4, BOTH halves, and they moved in opposite directions on 2026-12-15. (a) AS "
        "SCAFFOLDED the block is now rejected at G2: `rejected at verify`, exit 1, ONE V-EQUIV on "
        "kernels/norm.pkir.yaml, and ZERO *.cu emitted -- re-verified here after the equivalence "
        "gate landed, and it replaces the earlier `admitted through G2, five of six lower, one "
        "L-TEMPLATE`, which is now false. (b) WITH the two pinning edits (assume D == 1024 and a "
        "matching 1024.0 divisor) it is `admitted at lower` and all SIX regions emit .cu/.ptx. "
        "Count regions with a glob that excludes `*.ptx.cu`: nvcc -ptx is handed a name.ptx.cu "
        "half, so an unfiltered glob reports 12 files for 6 regions. This pair is the "
        "fastest-moving thing in the paper -- uncovered regions went 4, 3, 1, 0 and the rejecting "
        "gate went G1, G3, G2 -- so RE-RUN IT LAST",
        "nomad init attention_block <ws> --device sm86 && nomad check <ws> --upto G3; "
        "find <ws> -name '*.cu' ! -name '*.ptx.cu' | wc -l",
    ),
    (
        "Sec.5.5's G4-in-the-loop contrast stops at 6 seeds per arm because the BUDGET stopped "
        "it, not because the curve flattened. The two sessions' own account deltas sum to "
        "$0.231805 of a $0.25 ceiling ($0.094070 + $0.137735); the account total moved "
        "$0.295023 over the whole span, but that includes other sessions and is NOT this "
        "experiment's bill. A further arm was cancelled for funding. At 8 seeds per arm the "
        "same split would give Fisher p = 0.000155; we do not have those runs and quote that "
        "only as a power note",
        "cat gpu/out/20261215-034029-DESKTOP-B4P9GC3/agentws/credits.json "
        "gpu/out/20261215-041620-DESKTOP-B4P9GC3/agentws/credits.json",
    ),
]


def _divergence() -> list[str]:
    """Report any experiments/ CSV that differs from its results/ counterpart."""
    out: list[str] = []
    for relative in sorted(_EXPERIMENT_FILES):
        curated = ROOT / "experiments" / relative
        raw = _results_counterpart(relative)
        if raw is None or not curated.is_file() or not raw.is_file():
            continue
        if curated.read_bytes() != raw.read_bytes():
            out.append(relative)
    return out


def main() -> int:
    global SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="print every checked value")
    parser.add_argument(
        "--source",
        choices=("experiments", "results"),
        default="experiments",
        help="which copy of the tables to check (default: the committed experiments/ copy)",
    )
    args = parser.parse_args()
    SOURCE = args.source

    diverged = _divergence()
    if diverged:
        print("WARNING: curated experiments/ and raw results/ disagree for:")
        for relative in diverged:
            print(f"  - {relative}")
        print(
            "  This is INFORMATIONAL and never fails the run. results/ is git-ignored scratch\n"
            "  (.gitignore:15, experiments/README.md §2; `git ls-files results/` is empty), so\n"
            "  experiments/ is the authoritative committed copy and a divergence is staleness in\n"
            "  the untracked side, not a conflict between artifacts. Pin against experiments/.\n"
            "  It is still printed because it is how a half-finished re-copy becomes visible.\n"
            f"  Checking the {args.source!r} copy.\n"
        )

    if args.source == "results":
        present = sorted(
            r
            for r in _EXPERIMENT_FILES
            if (raw := _results_counterpart(r)) is not None and raw.is_file()
        )
        print(
            f"Reading the 'results' copy: {len(present)} of {len(_EXPERIMENT_FILES)} curated "
            f"tables have a raw counterpart on this host.\n"
            f"  The remaining {len(_EXPERIMENT_FILES) - len(present)} are read from "
            f"'experiments' because there is only one copy to read:"
        )
        for relative in sorted(_EXPERIMENT_FILES - set(present)):
            why = "no raw counterpart" if relative in _NO_RESULTS_COUNTERPART else "not run here"
            print(f"  - {relative} ({why})")
        print(
            "  So a green run in this mode does NOT mean every number was checked twice.\n"
            "  It means the tables that exist in both copies agree with the paper.\n"
        )

    for note in _qkv_narrowing_note():
        print(f"NOTE (informational, does not affect the exit code): {note}\n")

    failures: list[str] = []
    for label, fetch, expected, where in CHECKS:
        try:
            actual = fetch()
        except Exception as exc:  # noqa: BLE001 - the reason belongs in the report
            failures.append(f"ERROR  {label} [{where}]: {type(exc).__name__}: {exc}")
            continue
        if actual != expected:
            failures.append(
                f"DRIFT  {label} [{where}]: artifact says {actual!r}, paper says {expected!r}"
            )
        elif args.show:
            print(f"ok     {label:48s} = {actual!r}   [{where}]")

    # Sec.4 states the number of checks this script runs, which makes the paper's own sentence a
    # figure that drifts every time a check is added -- and it drifted twice in one afternoon
    # (140 -> 141 -> 142), silently, because no check covered it. It does now. Kept out of CHECKS
    # and run here instead, since it has to count CHECKS and cannot be an element of it.
    stated = re.search(
        r"(?:\\textbf\{)?(\d+) figures, all matching", (ROOT / "report/main.tex").read_text()
    )
    if stated is None:
        failures.append("ERROR  Sec.4's 'N figures, all matching' sentence is missing [Sec.4]")
    elif int(stated.group(1)) != len(CHECKS):
        failures.append(
            f"DRIFT  Sec.4's check count [Sec.4]: artifact says {len(CHECKS)}, "
            f"paper says {stated.group(1)}"
        )

    # The SAME sentence also states how many numbers this script declines to check, and that half
    # was unguarded until an audit retired an entry by making it checkable -- which moves BOTH
    # counts in opposite directions at once. An honesty claim that miscounts its own exceptions is
    # worse than no claim, so the exception count is now covered on the same footing as the first.
    declined = re.search(
        # Tolerant of the surrounding prose on purpose: this pins the COUNT, and a page trim
        # that rewords the sentence must not read as a missing clause. It did once -- the trim
        # dropped "listed" and this fired as ERROR rather than DRIFT, which is a confusing way
        # to report an edit that changed no number at all.
        r"with a further (\d+)\s+(?:listed\s+)?in its \\code\{UNCHECKABLE\}",
        (ROOT / "report/main.tex").read_text(),
    )
    if declined is None:
        failures.append("ERROR  Sec.4's 'a further N listed' clause is missing [Sec.4]")
    elif int(declined.group(1)) != len(UNCHECKABLE):
        failures.append(
            f"DRIFT  Sec.4's UNCHECKABLE count [Sec.4]: artifact says {len(UNCHECKABLE)}, "
            f"paper says {declined.group(1)}"
        )

    print()
    if failures:
        print(f"{len(failures)} problem(s) against the {args.source!r} copy:")
        for line in failures:
            print("  " + line)
        print("\nFix the PAPER to match the artifact, or re-run the experiment. Never the reverse.")
        return 1

    print(
        f"all {len(CHECKS)} artifact-backed numbers in report/main.tex "
        f"match the {args.source!r} copy."
    )
    print(
        f"\n{len(UNCHECKABLE)} further number(s) come from running a tool "
        "and must be re-run by hand:"
    )
    for label, command in UNCHECKABLE:
        print(f"  - {label}\n      $ {command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
