"""Experiment 4, agent half: kernel-only vs graph-level agent, driven against a real model.

`run_ablation.py` measures what each `mode` x `gates` cell *permits* with no model in the loop.
This runner measures what the loop in `src/nomad/agent/driver.py` actually *does* in each cell:
how deep the submission gets, how many submissions it spends, how many tokens it burns, and what
that costs in dollars at the pinned model's list price.

One row per run, `--seeds` repeats per cell, one workspace per run under
`results/ablation/<mode>-<gates>-<start>-<device>-s<seed>/` so every number is re-checkable:
the workspace holds `log.jsonl`, every admitted `snapshots/<n>/`, the final
`diagnostics/latest.json` and this runner's own `record.json` (the row, plus the per-call API
usage it was computed from).

Measurement notes, because they are the point:

  * **Tokens are the provider's own numbers.** Each row's `prompt_tokens` / `completion_tokens`
    come from the `usage` object of each `/chat/completions` response, summed over the run. The
    driver's own counter only keeps `total_tokens`, and input is ~11x cheaper than output on this
    model, so the split is recovered by teeing the driver's HTTP response (`_record_usage`). The
    request and the response are the driver's own; nothing here changes the loop it measures.
    A field the provider omits is written as the empty string, never as an estimate.
  * **Cost is computed from the two list rates below**, which are recorded in every row so the
    arithmetic is re-checkable without this file. `provider_cost_usd` is what OpenRouter says it
    charged (`usage.cost`, summed), and the two do not have to agree: OpenRouter routes the same
    model id to several upstream providers whose unit prices differ, which shows up as a varying
    implied rate in `usage.cost_details` per call. Both columns are reported; neither is dropped
    in favour of the other. `--credits` additionally reads account usage before and after the
    matrix (see `credits.json`); that number is account-wide, so it bounds this matrix's spend
    rather than attributing it.
  * **G4 and G5 cannot run on a host with no NVIDIA driver.** An `sm86` run that is admitted at G3
    is then *rejected* at G4 with `D-UNAVAILABLE`, which is undecided, not failed. The `g4_*`
    columns carry the harness's own reason string for exactly that row.
  * **Seeds are repeats, not seeded sampling.** The driver calls the model at `temperature: 0.0`
    and `task.yaml`'s `seed` is fixed at 0 by `init_run`, which takes no seed argument; the
    spread across seeds is provider nondeterminism at fixed inputs.

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    uv run python experiments/ablation/agent_ablation.py --seeds 1 --cells graph/full  # pilot
    uv run python experiments/ablation/agent_ablation.py --seeds 3 --out results/ablation
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from nomad.agent.driver import (
    MAX_RETRIES,
    OPENROUTER_MODEL,
    AgentError,
    OpenRouterCompleter,
    run_agent,
)
from nomad.harness.check import GATES, BudgetExhausted, HarnessError

REPO_ROOT = Path(__file__).resolve().parents[2]

#: OpenRouter list price for `deepseek/deepseek-v4.1-flash-1214`, USD per 1e6 tokens, as pinned by
#: the experiment brief. Output is ~11x input, so the completion column is the one that costs.
RATE_IN_USD_PER_MTOK = 0.018
RATE_OUT_USD_PER_MTOK = 0.20

#: `gates: tests-only` is "G0, G3, G4, G5" (agent-contract §9). `run_check` enforces it by raising
#: a harness error for `--upto G1` / `--upto G2`, so the skip set is derived from that, and the
#: order from `nomad.harness.check.GATES`, rather than restated here.
TESTS_ONLY_SKIPS = ("G1", "G2")

CELLS = ("graph/full", "graph/tests-only", "kernel/full", "kernel/tests-only")

FIELDS = [
    "run_id",
    "cell",
    "mode",
    "gates",
    "task",
    "start",
    "device",
    "seed",
    "model",
    "prompt_arm",
    "driver_sha256",
    "tag",
    "target_gate",
    "max_steps",
    "max_tokens",
    "max_retries",
    "start_sha256",
    "start_first_rejecting_gate",
    "start_codes",
    "admitted",
    "agent_status",
    "steps_used",
    "submissions_used",
    "loop_admissions",
    "files_written",
    "attempts",
    "retries",
    "retry_kinds",
    "retry_tokens",
    "steps_ledger",
    "in_loop_checks",
    "in_loop_codes",
    "log_checks_total",
    "ladder_status",
    "deepest_gate_admitted",
    "first_rejecting_gate",
    "first_rejecting_gate_name",
    "first_rejecting_codes",
    "gate_ladder",
    "ladder_error",
    "g4_status",
    "g4_codes",
    "g4_reason",
    "api_calls",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_prompt_tokens",
    "total_tokens",
    "rate_in_usd_per_mtok",
    "rate_out_usd_per_mtok",
    "cost_usd",
    "provider_cost_usd",
    "wall_clock_s",
    "jobs",
    "final_verdict",
    "final_gate",
    "reason",
    "workspace",
]

SUMMARY_FIELDS = [
    "cell",
    "mode",
    "gates",
    "task",
    "start",
    "device",
    "prompt_arm",
    "runs",
    "admitted",
    "admitted_pct",
    "agent_statuses",
    "deepest_gate_admitted",
    "first_rejecting_gates",
    "steps_mean",
    "steps_min",
    "steps_max",
    "submissions_mean",
    "prompt_tokens_mean",
    "completion_tokens_mean",
    "total_tokens_mean",
    "cost_usd_mean",
    "cost_usd_min",
    "cost_usd_max",
    "cost_usd_total",
    "provider_cost_usd_total",
    "wall_clock_s_mean",
    "wall_clock_s_min",
    "wall_clock_s_max",
]


def prompt_arm() -> str:
    """Which version of the driver's prompt this process is about to use, read from the prompt.

    The cheat-sheet in `render_prompt` showed affine slices unquoted until 2026-12-15T08:42:24Z. A
    slice contains `: `, which YAML reads as a mapping key, so an unquoted slice is a parse error
    before any gate runs - the single largest failure class in the first matrix. The fixed prompt
    states the quoting rule, and this function detects which of the two is in the tree by looking
    at the text itself rather than at a flag someone typed.
    """
    from nomad.agent.driver import PKIR_CHEATSHEET

    return "v2-measured" if "QUOTED YAML string" in PKIR_CHEATSHEET else "v1-measured"


def inferred_prompt_arm(run_dir: Path, root: Path) -> str:
    """Prompt version of a run measured before `prompt_arm` was recorded in-process.

    A child process imports the driver once, at start, so the prompt a run used is the one in the
    tree when its workspace was created. This compares `run.json: created` against the mtime of
    the slice-quoting edit, which `prompt_versions.json` records next to the run trees along with
    both file digests. The result is suffixed `-inferred`: it is a timestamp comparison, not the
    in-process observation that `prompt_arm()` makes for every run from here on.
    """
    meta_path = root / "prompt_versions.json"
    state_path = run_dir / "run.json"
    if not meta_path.is_file() or not state_path.is_file():
        return ""
    try:
        cutoff = datetime.fromisoformat(
            json.loads(meta_path.read_text(encoding="utf-8"))["v2_mtime_utc"].replace("Z", "+00:00")
        )
        created = datetime.fromisoformat(
            json.loads(state_path.read_text(encoding="utf-8"))["created"]
        )
    except (KeyError, ValueError, json.JSONDecodeError):
        return ""
    return "v1-inferred" if created < cutoff else "v2-inferred"


def driver_sha256() -> str:
    """Digest of the agent loop's own source, so a row names the code that produced it."""
    import nomad.agent.driver as driver

    return hashlib.sha256(Path(driver.__file__).read_bytes()).hexdigest()[:16]


def loop_admissions(run_dir: Path, submissions: Any) -> Any:
    """How many of the agent loop's own submissions were admitted (agent-contract §8).

    Read from `log.jsonl` rather than `run.json`, because the post-run gate probes admit snapshots
    too: the loop's submissions are the first `submissions` check events in the log, in order.
    """
    path = run_dir / "log.jsonl"
    if not isinstance(submissions, int) or not path.is_file():
        return ""
    checks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("cmd") == "check":
            checks.append(event)
    return sum(1 for event in checks[:submissions] if event.get("exit") == 0)


def in_loop_summary(run_dir: Path, submissions: Any) -> dict[str, Any]:
    """The diagnostic codes the agent itself saw, as distinct from the post-run gate probes.

    The probes run `nomad check` over the same workspace and append their own `check` events to the
    same `log.jsonl`, and they admit at every gate below the first rejecting one - so a naive scan
    of the log credits the loop with verdicts it never saw. `run.json: checks_used` is read before
    the probes run (`one_run` reads it first on purpose), so that count is the honest boundary, and
    the loop's own submissions are the first `check` events in the log.

    Without that boundary the two views cannot be separated, and guessing the split is the one
    thing these columns exist to prevent: the tally is then left empty rather than filled in.

    `log_checks_total` counts every `check` record in the workspace, loop and probes together,
    because that total is the denominator for "no D-MISMATCH was ever returned in the loop" - a
    claim that until now was recoverable only by re-walking `results/`, which is gitignored, so
    only the final-probe view survived into a committed table.
    """
    path = run_dir / "log.jsonl"
    if not path.is_file():
        return {"in_loop_checks": "", "in_loop_codes": "", "log_checks_total": ""}
    checks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("cmd") == "check":
            checks.append(event)
    if not isinstance(submissions, int):
        return {"in_loop_checks": "", "in_loop_codes": "", "log_checks_total": len(checks)}
    counts: dict[str, int] = {}
    for event in checks[:submissions]:
        for code in event.get("codes") or []:
            counts[str(code)] = counts.get(str(code), 0) + 1
    return {
        "in_loop_checks": submissions,
        "in_loop_codes": ";".join(f"{code}x{count}" for code, count in sorted(counts.items())),
        "log_checks_total": len(checks),
    }


def attempt_summary(run_dir: Path) -> dict[str, Any]:
    """The retry history, from the driver's own `agent-attempt` records in `log.jsonl`.

    `src/nomad/agent/driver.py` writes one record per model call - kept or discarded - carrying
    `step`, `attempt`, `ok`, `kind`, `reason` and `tokens`, appended *before* each retry and
    before any re-raise, so the history survives a run that dies on its last attempt. That is the
    authoritative source, rather than `AgentRun.retries`, because it is also readable for a run
    that ended in an exception and for a row rebuilt by `--assemble`.

    Why this is a column and not a footnote: a retry costs a call, so the retried arm spends more
    per run, and if retries fire unevenly across the `mode` or `gates` factor then an arm
    difference is confounded with how many retries that arm needed. The pre-retry block matrix
    says they will fire unevenly - **6 of 6 `graph` runs died on a single call at the token cap
    against 4 of 6 `kernel` runs**, so the graph arm is the one a retry policy rescues - and that
    asymmetry has to be visible in the table rather than reconstructed later.

    A run measured before the retry policy existed has no such records. Its columns are left
    **empty, not zero**: zero would assert "no retry fired" where the truth is "retries did not
    exist", and the blank is also what makes the two driver generations visibly non-poolable.
    """
    blank = {
        "attempts": "",
        "retries": "",
        "retry_kinds": "",
        "retry_tokens": "",
        "steps_ledger": "",
    }
    path = run_dir / "log.jsonl"
    if not path.is_file():
        return blank
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("cmd") == "agent-attempt":
            records.append(event)
    if not records:
        return blank
    # A retry is an extra call the policy actually spent, which is exactly a record the driver
    # marked `retrying` - not merely a failed one. The difference is `not-retryable` (401/402/429,
    # dead socket, timeout, path escape): the driver refuses to re-call those, and logs them so the
    # ledger reconciles 1:1 against `api_calls`, but counting them as retries would inflate the
    # retry rate with calls no retry policy ever made. `retrying` is false on a step's last
    # attempt, so it also excludes the terminal failure of an exhausted step.
    retried = [event for event in records if event.get("retrying") is True]
    kinds: dict[str, int] = {}
    for event in retried:
        kind = str(event.get("kind") or "unknown")
        kinds[kind] = kinds.get(kind, 0) + 1
    # `tokens` is null when no token_counter was given and 0 for a `malformed-body` attempt, where
    # the provider returned no usage object at all; that zero is a missing number, not a free call.
    # Sum only when every retried attempt carried an integer, so the column is never a total that
    # silently treats an absent number as zero.
    spent = [event["tokens"] for event in retried if isinstance(event.get("tokens"), int)]
    # `steps_used` is `result.steps if result else len(usages)`, so on a run that raised it counts
    # CALLS, not steps, and with retries those differ. Criterion A ("did the loop get past step 1")
    # cannot be read off that column at all for an `agent-error` row, so take the real step count
    # from the distinct `step` values the ledger records.
    steps = {event.get("step") for event in records if isinstance(event.get("step"), int)}
    return {
        "attempts": len(records),
        "retries": len(retried),
        "retry_kinds": ";".join(f"{kind}x{count}" for kind, count in sorted(kinds.items())),
        "retry_tokens": sum(spent) if len(spent) == len(retried) else "",
        "steps_ledger": len(steps) if steps else "",
    }


def enabled_gates(gates: str) -> tuple[str, ...]:
    if gates == "full":
        return tuple(GATES)
    return tuple(gate for gate in GATES if gate not in TESTS_ONLY_SKIPS)


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("TMPDIR", str(REPO_ROOT / "tmp"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _relative(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def _usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens * RATE_IN_USD_PER_MTOK + completion_tokens * RATE_OUT_USD_PER_MTOK
    ) / 1_000_000


@contextmanager
def _record_usage() -> Iterator[list[dict[str, Any]]]:
    """Tee the `usage` object out of every `/chat/completions` response the driver receives.

    Observation only: the driver builds the request, makes the call and parses the body exactly as
    it does in production; this wrapper reads the same bytes on their way past. It exists because
    `OpenAICompleter` keeps only `total_tokens`, and input and output are priced 11x apart.

    `provider` and `id` are kept beside `usage` because an earlier version of this function kept
    only `payload["usage"]`, which looks like the whole record of a call and is a slice of one.
    OpenRouter returns the serving provider at the **top level** of the body, so the identity was
    in bytes this runner had already read and dropped - and the gap surfaced only much later, when
    "were these three failures served by the same upstream?" had to be answered by inferring
    identity from price instead of reading it. A missing column announces itself; a missing field
    beside the one you kept does not. Runs before 2026-12-15 lack both keys and cannot be
    back-filled, so `provider` is absent rather than empty on every generation-2b row.
    """
    usages: list[dict[str, Any]] = []
    real_urlopen = urllib.request.urlopen

    class _Tee:
        def __init__(self, response: Any) -> None:
            self._response = response

        def read(self, *args: Any) -> bytes:
            data = self._response.read(*args)
            try:
                payload = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return data
            if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
                record = dict(payload["usage"])
                for key in ("provider", "id"):
                    if key in payload:
                        record[key] = payload[key]
                usages.append(record)
            return data

        def __getattr__(self, name: str) -> Any:
            return getattr(self._response, name)

        def __enter__(self) -> _Tee:
            return self

        def __exit__(self, *exc: Any) -> Any:
            return self._response.__exit__(*exc)

    def patched(*args: Any, **kwargs: Any) -> Any:
        return _Tee(real_urlopen(*args, **kwargs))

    urllib.request.urlopen = patched  # type: ignore[assignment]
    try:
        yield usages
    finally:
        urllib.request.urlopen = real_urlopen  # type: ignore[assignment]


def totals(usages: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum the provider's usage objects. A field no response carried stays empty, never zero."""

    def total(key: str) -> Any:
        values = [usage[key] for usage in usages if isinstance(usage.get(key), int)]
        return sum(values) if values else ""

    def nested(outer: str, inner: str) -> Any:
        values = [
            details[inner]
            for usage in usages
            for details in [usage.get(outer) or {}]
            if isinstance(details, dict) and isinstance(details.get(inner), int)
        ]
        return sum(values) if values else ""

    charged = [usage["cost"] for usage in usages if isinstance(usage.get("cost"), (int, float))]
    return {
        "api_calls": len(usages),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "total_tokens": total("total_tokens"),
        "reasoning_tokens": nested("completion_tokens_details", "reasoning_tokens"),
        "cached_prompt_tokens": nested("prompt_tokens_details", "cached_tokens"),
        "provider_cost_usd": round(sum(charged), 6) if charged else "",
    }


def run_gate(run_dir: Path, gate: str, *, timeout: int = 1800) -> dict[str, Any]:
    """One `nomad check --upto GATE` in a fresh process, read back from its own report.

    The report is REMOVED before the probe runs, so what is read back cannot be a report some
    earlier run left behind. This used to test `report_path.is_file()` only -- existence where it
    needed freshness -- and on any workspace that had already reached difftest (every G4-loop run,
    since the loop writes `diagnostics/latest.json` on every check) a probe that died was scored
    from the STALE report instead: non-empty `codes`, so neither the missing-file guard above nor
    the empty-codes guard below fired. That produced rows asserting the impossible, e.g. `rejected
    at G0 ... D-MISMATCH` -- a parse gate rejecting a document for a numeric mismatch. Deleting
    first turns every such case back into the `harness_error` it always was.
    """
    report_path = run_dir / "diagnostics" / "latest.json"
    report_path.unlink(missing_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "nomad.harness.cli", "check", str(run_dir), "--upto", gate],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        env=_env(),
        check=False,
    )
    stderr = (proc.stderr or "").strip().splitlines()
    tail = (stderr[-1] if stderr else f"exit {proc.returncode}")[:300]
    if not report_path.is_file():
        return {"gate": gate, "exit": proc.returncode, "status": "harness_error", "reason": tail}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    diags = report.get("diagnostics") or []
    codes = [str(diag.get("code", "")) for diag in diags]
    row = {
        "gate": gate,
        "exit": proc.returncode,
        "verdict": str(report.get("verdict") or ""),
        "report_gate": str(report.get("gate") or ""),
        "codes": codes,
        "reason": (str(diags[0].get("message", "")) if diags else "")[:300],
    }
    if proc.returncode == 0 and row["verdict"] == "admitted":
        row["status"] = "admitted"
    elif not codes:
        # exit != 0 with an empty diagnostic list: the harness refused before any gate ran.
        row["status"] = "harness_error"
        row["reason"] = tail
    elif all(code.endswith("-UNAVAILABLE") or code == "L-TOOLCHAIN" for code in codes):
        row["status"] = "undecided"
    else:
        row["status"] = "rejected"
    return row


def gate_ladder(run_dir: Path, gates: str, *, upto: str = "G4") -> list[dict[str, Any]]:
    """Probe each enabled gate up to `upto`, each in its own process, lowest first.

    Gates stop at the first failure, so a probe above the first rejecting gate reports that same
    rejection; `deepest_gate_admitted` is therefore read off the admitted probes, not inferred.
    """
    ladder: list[dict[str, Any]] = []
    for gate in enabled_gates(gates):
        if GATES.index(gate) > GATES.index(upto):
            break
        ladder.append(run_gate(run_dir, gate))
    return ladder


def ladder_summary(ladder: list[dict[str, Any]], gates: str) -> dict[str, Any]:
    """Collapse the probes into "how deep did this document get", or say the probe could not run.

    A probe that the harness refused to start (`harness_error`: a changed read-only file, a broken
    import in the tree) did **not** reject the document - it never judged it. Calling that a
    rejection at G0 produced rows that read as self-contradictory (`admitted` from the agent loop
    beside `first_rejecting_gate=G0` with no codes), so it gets its own `ladder_status` and leaves
    the deepest/first-rejecting columns `unknown` / empty rather than asserting a verdict.
    """
    admitted = [row["gate"] for row in ladder if row["status"] == "admitted"]
    judged = [row for row in ladder if row["status"] != "harness_error"]
    rejecting = next((row for row in judged if row["status"] != "admitted"), None)
    unavailable = [row for row in ladder if row["status"] == "harness_error"]
    pretty = []
    for row in ladder:
        codes = "|".join(row.get("codes") or [])
        pretty.append(f"{row['gate']}={row['status']}" + (f"({codes})" if codes else ""))
    skipped = [gate for gate in GATES if gate not in enabled_gates(gates)]
    g4 = next((row for row in ladder if row["gate"] == "G4"), None)
    if unavailable and not admitted:
        deepest = "unknown"
    elif admitted:
        deepest = admitted[-1]
    else:
        deepest = "none"
    return {
        "ladder_status": "incomplete" if unavailable else "ok",
        "deepest_gate_admitted": deepest,
        "first_rejecting_gate": rejecting["gate"] if rejecting else "",
        "first_rejecting_gate_name": (rejecting or {}).get("report_gate", ""),
        "first_rejecting_codes": "|".join((rejecting or {}).get("codes") or []),
        "gate_ladder": ";".join(pretty + [f"{gate}=disabled" for gate in skipped]),
        "ladder_error": (unavailable[0].get("reason", "") if unavailable else ""),
        "g4_status": (g4 or {}).get("status", "not-probed"),
        "g4_codes": "|".join((g4 or {}).get("codes") or []),
        "g4_reason": (g4 or {}).get("reason", ""),
    }


def set_gates(run_dir: Path, gates: str) -> None:
    """Harness-side edit of `task.yaml`, with the read-only hash set re-pinned via the library."""
    from nomad.harness.workspace import hash_readonly, read_state, write_state

    path = run_dir / "task.yaml"
    task = yaml.safe_load(path.read_text(encoding="utf-8"))
    if task.get("gates") == gates:
        return
    task["gates"] = gates
    path.write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
    state = read_state(run_dir)
    state["hashes"] = hash_readonly(run_dir, state.get("mode", "graph"))
    write_state(run_dir, state)


def submission_sha256(run_dir: Path) -> str:
    """Digest of the agent-editable documents: `plan.yaml` plus every PKIR region, in path order."""
    digest = hashlib.sha256()
    for path in [run_dir / "plan.yaml", *sorted((run_dir / "kernels").glob("*.pkir.yaml"))]:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def scaffold_sha256(task: str, start: str, device: str, root: Path) -> str:
    """Digest of what `init` emits for this start state *right now*, from a throwaway tree.

    Measured rather than cached on every call, because the scaffold is generated by `nomad.graph`
    and `nomad.harness`: it moves whenever they move. Generation 2 of experiment 4 learned this the
    expensive way - a `templates.py` repair to the SDPA score scale rewrote `attn.pkir.yaml`
    mid-stage, and the caches below went on serving the tree they had built first.

    The throwaway tree goes in a directory unique to this call, which is not fussiness: every run
    is a separate process and `--jobs` puts several in flight at once, so a probe path shared by
    `(task, start, device)` is a race. One process's `rmtree` lands inside another's `init_run` and
    both fail - measured, 2 of 3 concurrent callers, which is how three cells of this stage came
    back `runner-error` having spent nothing.
    """
    from nomad.harness.workspace import init_run

    probe = root / "_probe"
    probe.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"{task}-{start}-{device}-", dir=probe))
    try:
        init_run(task, scratch / "ws", mode="graph", start=start, device=device)
        return submission_sha256(scratch / "ws")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def pristine_start(task: str, start: str, device: str, root: Path) -> Path:
    """A never-touched graph-mode workspace used as `start:` for the kernel-mode cells.

    `run_ablation.py` starts its kernel cell from the graph cell's workspace, which is fine with no
    agent in the loop. With an agent it would make the two arms start from different documents, so
    experiment 4 needs this: both arms are initialised from the same pristine tree, and
    `start_sha256` in each row proves they were byte-identical.

    Keyed on the scaffold digest, not on `(task, start, device)` alone. The knobs alone are not
    what decides these bytes, so a cache keyed on them keeps serving a tree the scaffold no longer
    produces - and the staleness is *asymmetric*, which is what makes it dangerous rather than
    merely untidy: graph cells call `init_run` directly and pick a scaffold change up, kernel cells
    read this cache and do not. Two arms then start from different documents while every row still
    reports a `start_sha256`, which is the exact failure the column exists to rule out. With the
    digest in the path, a changed scaffold gets its own directory instead of a stale hit.
    """
    digest = scaffold_sha256(task, start, device, root)
    return _published(root / "_start" / f"{task}-{start}-{device}-{digest}", task, start, device)


def _published(path: Path, task: str, start: str, device: str, gates: str = "") -> Path:
    """`path`, built once and published atomically, whichever process gets there first.

    `if not path.exists(): init_run(...)` is not safe when `--jobs` has several runs in flight: two
    processes both see it missing, and the loser either collides or - worse - a third reads the
    half-written tree as if it were finished. Building into a private directory and `rename`-ing it
    into place makes publication atomic, so a reader sees the complete tree or nothing at all.
    """
    from nomad.harness.workspace import init_run

    if path.is_dir():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"{path.name}-", dir=path.parent))
    try:
        init_run(task, scratch / "ws", mode="graph", start=start, device=device)
        if gates:
            set_gates(scratch / "ws", gates)
        try:
            (scratch / "ws").rename(path)
        except OSError:
            # Another process published first; its tree is as good as ours, so keep theirs.
            if not path.is_dir():
                raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return path


def baseline(task: str, start: str, device: str, gates: str, root: Path) -> dict[str, Any]:
    """Where the start state itself lands, measured in a throwaway workspace (no tokens)."""
    # `ladder.json` is keyed on the digest for the same reason the tree above is, and the stakes are
    # a little worse: a stale tree at least announces itself in `start_sha256`, whereas a stale
    # verdict here would have reported `start_first_rejecting_gate` from the previous scaffold
    # while the bytes column correctly reported the new one, with nothing to say they disagreed.
    digest = scaffold_sha256(task, start, device, root)
    name = f"{task}-{start}-{device}-{gates}-{digest}"
    path = _published(root / "_baseline" / name, task, start, device, gates=gates)
    if not (path / "ladder.json").is_file():
        ladder = gate_ladder(path, gates)
        # Written to a private name and renamed, so a concurrent reader never sees a partial file.
        scratch = path / f".ladder.{os.getpid()}.json"
        scratch.write_text(json.dumps(ladder, indent=2) + "\n", encoding="utf-8")
        scratch.replace(path / "ladder.json")
    ladder = json.loads((path / "ladder.json").read_text(encoding="utf-8"))
    summary = ladder_summary(ladder, gates)
    return {
        "start_first_rejecting_gate": summary["first_rejecting_gate"] or "none (admitted)",
        "start_codes": summary["first_rejecting_codes"],
    }


def build_workspace(spec: dict[str, Any], root: Path) -> Path:
    from nomad.harness.workspace import init_run

    run_dir = root / spec["run_id"]
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists; remove it or pass a different --out")
    start: str = spec["start"]
    if spec["mode"] == "kernel":
        start = str(pristine_start(spec["task"], spec["start"], spec["device"], root))
    init_run(spec["task"], run_dir, mode=spec["mode"], start=start, device=spec["device"])
    set_gates(run_dir, spec["gates"])
    return run_dir


def resume(spec: dict[str, Any], root: Path) -> dict[str, Any] | None:
    """Reuse a finished run's own `record.json` instead of paying for it twice.

    Only when the knobs that define the cell are identical; anything else is a different run and
    must be measured, not inherited. `--force` removes the workspace and re-measures.
    """
    record_path = root / spec["run_id"] / "record.json"
    if not record_path.is_file():
        return None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    row = record.get("row") or {}
    # Columns added, or summary rules changed, after the row was written are recomputed from the
    # raw material this run already recorded - the provider's usage objects and the gate probes -
    # never left blank and never guessed. Everything else is exactly what was measured.
    for key, value in totals(record.get("usage_per_call") or []).items():
        row.setdefault(key, value)
    if record.get("gate_ladder") is not None:
        row.update(ladder_summary(record["gate_ladder"], str(row.get("gates", "full"))))
    # Recomputed, not defaulted: `log.jsonl` is the raw material this run already recorded, so a
    # run measured before these columns existed gets the real tally rather than a blank.
    row.update(in_loop_summary(record_path.parent, row.get("submissions_used")))
    row.update(attempt_summary(record_path.parent))
    row.setdefault("max_retries", "")
    row.setdefault(
        "loop_admissions", loop_admissions(record_path.parent, row.get("submissions_used"))
    )
    row.setdefault("prompt_arm", inferred_prompt_arm(record_path.parent, root))
    row.setdefault("driver_sha256", "")
    row.setdefault("tag", "")
    pinned = ("cell", "mode", "gates", "task", "start", "device", "model", "target_gate")
    mismatched = [key for key in pinned if str(row.get(key, "")) != str(spec[key])]
    if mismatched:
        raise ValueError(
            f"{record_path} was measured with different knobs ({', '.join(mismatched)}); "
            "pass --force to re-measure or --workdir to keep it"
        )
    return row


def one_run(spec: dict[str, Any], root: Path) -> dict[str, Any]:
    """Build one cell's workspace, drive the real agent loop over it, then probe every gate."""
    from nomad.harness.workspace import read_state

    if spec.get("force") and (root / spec["run_id"]).exists():
        shutil.rmtree(root / spec["run_id"])
    reused = resume(spec, root)
    if reused is not None:
        return reused
    run_dir = build_workspace(spec, root)
    row: dict[str, Any] = {
        **{key: spec[key] for key in ("run_id", "cell", "mode", "gates", "task", "device", "seed")},
        "start": spec["start"],
        "prompt_arm": prompt_arm(),
        "driver_sha256": driver_sha256(),
        "tag": spec.get("tag", ""),
        "target_gate": spec["target_gate"],
        "max_steps": spec["max_steps"],
        "max_tokens": spec["max_tokens"],
        "max_retries": spec["max_retries"],
        "jobs": spec.get("jobs", 1),
        "start_sha256": submission_sha256(run_dir),
        "rate_in_usd_per_mtok": RATE_IN_USD_PER_MTOK,
        "rate_out_usd_per_mtok": RATE_OUT_USD_PER_MTOK,
        "workspace": _relative(run_dir),
        "reason": "",
        **baseline(spec["task"], spec["start"], spec["device"], spec["gates"], root),
    }
    pin = spec.get("pin_start") or ""
    if pin and row["start_sha256"] != pin:
        # Checked here, before the first token is bought, because a run that starts from different
        # bytes than its own matrix is not a cheap row to discard - it is an expensive one that
        # looks poolable. Reported as a row rather than raised so the drift lands in the table.
        row.update(
            {
                "agent_status": "start-drift",
                "model": spec["model"],
                "reason": f"start_sha256 {row['start_sha256']} != pinned {pin}; no tokens spent",
            }
        )
        (run_dir / "record.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        return row
    try:
        completer = OpenRouterCompleter(
            model=spec["model"], max_tokens=spec["max_tokens"], timeout=spec["timeout"]
        )
    except AgentError as exc:
        row.update(
            {"agent_status": "unavailable", "model": spec["model"], "reason": str(exc)[:300]}
        )
        (run_dir / "record.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        return row
    row["model"] = completer.model

    started = time.monotonic()
    result = None
    status = ""
    reason = ""
    with _record_usage() as usages:
        try:
            result = run_agent(
                run_dir,
                completer,
                upto=spec["target_gate"],
                max_steps=spec["max_steps"],
                max_retries=spec["max_retries"],
                token_counter=completer.tokens,
            )
            status = result.status
        except AgentError as exc:
            status, reason = "agent-error", str(exc)[:300]
        except HarnessError as exc:
            status, reason = "harness-error", str(exc)[:300]
        except BudgetExhausted as exc:
            status, reason = "budget-exhausted", str(exc)[:300]
        except Exception as exc:  # a crash is a row with a status, never a dropped row
            status, reason = "error", f"{type(exc).__name__}: {exc}"[:300]
    wall = time.monotonic() - started

    usage = totals(usages)
    state = read_state(run_dir)
    report = (result.report if result else None) or {}
    ladder = gate_ladder(run_dir, spec["gates"])
    prompt_tokens = usage["prompt_tokens"] or 0
    completion_tokens = usage["completion_tokens"] or 0
    row.update(
        {
            "admitted": status == "admitted",
            "agent_status": status,
            "steps_used": result.steps if result else len(usages),
            "submissions_used": state.get("checks_used", ""),
            "loop_admissions": loop_admissions(run_dir, state.get("checks_used")),
            "files_written": ";".join(dict.fromkeys(result.files)) if result else "",
            "final_verdict": str(report.get("verdict") or ""),
            "final_gate": str(report.get("gate") or ""),
            "wall_clock_s": round(wall, 1),
            "cost_usd": round(_usd(prompt_tokens, completion_tokens), 6),
            "reason": reason,
            **usage,
            **attempt_summary(run_dir),
            **in_loop_summary(run_dir, state.get("checks_used")),
            **ladder_summary(ladder, spec["gates"]),
        }
    )
    record = {
        "row": row,
        "usage_per_call": usages,
        "driver_total_tokens": completer.tokens(),
        "agent_report": report,
        "gate_ladder": ladder,
        "submission_sha256_after": submission_sha256(run_dir),
    }
    (run_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return row


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # `prompt_arm` is a grouping key, not a column to average over: the two prompt versions are
    # different conditions and pooling them would hide the thing they were measured to show.
    # Read with `.get`: a `runner-error` row is assembled by `main` from the spec alone, because
    # the child died before writing one, so it carries no `prompt_arm` or `task`. Indexing it
    # raised KeyError and took down the whole summary - losing the eleven rows that did measure
    # cleanly along with the one that did not. A grouping key it lacks reads as empty instead.
    keys = ("cell", "mode", "gates", "task", "start", "device", "prompt_arm")
    out: list[dict[str, Any]] = []

    def key_of(row: dict[str, Any]) -> tuple[str, ...]:
        return tuple(str(row.get(key, "")) for key in keys)

    for group in dict.fromkeys(key_of(row) for row in rows):
        cell_rows = [row for row in rows if key_of(row) == group]

        def numbers(field: str, rows_: list[dict[str, Any]] = cell_rows) -> list[float]:
            return [float(row[field]) for row in rows_ if str(row.get(field, "")) != ""]

        def tally(field: str, rows_: list[dict[str, Any]] = cell_rows) -> str:
            counts: dict[str, int] = {}
            for row in rows_:
                counts[str(row.get(field) or "-")] = counts.get(str(row.get(field) or "-"), 0) + 1
            return ";".join(f"{name}x{count}" for name, count in sorted(counts.items()))

        def mean(field: str) -> str:
            values = numbers(field)
            return f"{statistics.fmean(values):.4g}" if values else ""

        costs = numbers("cost_usd")
        charged = numbers("provider_cost_usd")
        steps = numbers("steps_used")
        wall = numbers("wall_clock_s")
        admitted = sum(1 for row in cell_rows if row.get("admitted") is True)
        out.append(
            {
                **dict(zip(keys, group, strict=True)),
                "runs": len(cell_rows),
                "admitted": admitted,
                "admitted_pct": round(100.0 * admitted / len(cell_rows), 1),
                "agent_statuses": tally("agent_status"),
                "deepest_gate_admitted": tally("deepest_gate_admitted"),
                "first_rejecting_gates": tally("first_rejecting_codes"),
                "steps_mean": mean("steps_used"),
                "steps_min": min(steps) if steps else "",
                "steps_max": max(steps) if steps else "",
                "submissions_mean": mean("submissions_used"),
                "prompt_tokens_mean": mean("prompt_tokens"),
                "completion_tokens_mean": mean("completion_tokens"),
                "total_tokens_mean": mean("total_tokens"),
                "cost_usd_mean": f"{statistics.fmean(costs):.6f}" if costs else "",
                "cost_usd_min": f"{min(costs):.6f}" if costs else "",
                "cost_usd_max": f"{max(costs):.6f}" if costs else "",
                "cost_usd_total": f"{sum(costs):.6f}" if costs else "",
                "provider_cost_usd_total": f"{sum(charged):.6f}" if charged else "",
                "wall_clock_s_mean": mean("wall_clock_s"),
                "wall_clock_s_min": min(wall) if wall else "",
                "wall_clock_s_max": max(wall) if wall else "",
            }
        )
    return out


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def fetch_credits() -> dict[str, Any]:
    """OpenRouter's own account usage, as a cross-check on the computed cost.

    Account-wide, so the before/after delta bounds this matrix's spend rather than attributing it.
    The key is read from the environment by the driver's own loader and never written anywhere.
    """
    from nomad.agent.driver import _load_local_env

    _load_local_env()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return {"status": "unavailable", "reason": "OPENROUTER_API_KEY is not set"}
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/credits", headers={"Authorization": f"Bearer {key}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8")).get("data") or {}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:200]}
    return {"status": "ok", **{key_: data[key_] for key_ in sorted(data)}}


def environment(model: str) -> dict[str, Any]:
    """What ran this matrix, so a reader holding only the CSVs can answer "at which commit".

    The GPU runners write one of these per session (`gpu/out/<id>/env.json`); the agent runner did
    not, so an agent session's `agent/` + `agentws/` carried no code state at all and the commit
    its artifacts were *pushed* under was being read as the commit that *ran* them. Those differ
    whenever the tree moves mid-matrix, which it does.

    `git_dirty` is the porcelain list, not a boolean: G0-G3 are host-independent, so a gate
    disagreement between two tables is a code difference (`experiments/README.md` §5.2), and an
    uncommitted edit to `src/nomad/verifier` is exactly the kind that moves a verdict without
    moving `git_head`.
    """

    def git(*args: str) -> str:
        try:
            done = subprocess.run(
                ["git", *args], capture_output=True, text=True, cwd=str(REPO_ROOT), check=False
            )
        except OSError as exc:
            return f"unavailable: {type(exc).__name__}"
        if done.returncode != 0:
            return f"unavailable: exit {done.returncode}"
        return done.stdout.strip()

    cuda: Any
    torch_version: Any
    try:
        import torch

        torch_version = torch.__version__
        cuda = bool(torch.cuda.is_available())
    except Exception as exc:  # torch absent or broken is a fact to record, not a crash
        torch_version = f"unavailable: {type(exc).__name__}"
        cuda = f"unavailable: {type(exc).__name__}"
    try:
        import importlib.util

        nki = importlib.util.find_spec("nki") is not None
    except (ImportError, ValueError):
        nki = False
    # Stated as what was observed, never as what the gates "should" do: G4/G5 need a backend
    # oracle, so each is listed executable only when this process can actually see one.
    executable = ["G0", "G1", "G2", "G3"]
    unavailable = [gate for gate in GATES if gate not in executable]
    return {
        "generated": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "git_head": git("rev-parse", "HEAD"),
        "git_dirty": git("status", "--porcelain").splitlines(),
        "driver_sha256": driver_sha256(),
        "prompt_arm": prompt_arm(),
        "model": model,
        "rates_usd_per_mtok": {"input": RATE_IN_USD_PER_MTOK, "output": RATE_OUT_USD_PER_MTOK},
        "torch": torch_version,
        "cuda_available": cuda,
        "nki_importable": nki,
        "gates_executable_here": executable,
        "gates_unavailable_here": unavailable,
        "unavailable_reason": (
            "G4 difftest and G5 timing need a backend oracle this process could not see: "
            f"torch.cuda.is_available()={cuda!r} for the `cuda` backend and the `nki` package "
            f"{'is' if nki else 'is not'} importable for the Neuron simulator. An sm86 run "
            "admitted at G3 is therefore undecided at G4 (D-UNAVAILABLE), not failed."
        ),
    }


def dropped_runs(root: Path, assembled: list[str]) -> dict[str, list[str]]:
    """Run trees that belong in an assembled table but produced no row, from two directions.

    `--assemble` globs `*/record.json`, so a run whose child process died before writing one
    leaves **no row at all** rather than a `runner-error` row, and a rebuilt table silently
    under-counts. A missing measurement that announces itself is recoverable; one that looks like
    a complete table is not, and that asymmetry is this project's whole argument.

    Two independent checks, because each catches what the other misses:

    * `no_record` -- a directory that `init_run` created (it has `run.json`) but that never wrote
      `record.json`. Catches a crash regardless of how the run was launched.
    * `missing_from_credits` -- a `run_id` the parent planned, per `credits.json`, that is absent
      from the assembled rows. `credits.json` records only the LAST invocation's plan, so a
      workdir built by several invocations legitimately assembles MORE rows than it lists; only
      the absent direction is a fault, and only that direction is reported.
    """
    no_record = sorted(
        path.parent.name
        for path in root.glob("*/run.json")
        if not path.parent.name.startswith(("_", "ws-"))
        and not (path.parent / "record.json").is_file()
    )
    planned: list[str] = []
    credits_path = root / "credits.json"
    if credits_path.is_file():
        try:
            meta = json.loads(credits_path.read_text(encoding="utf-8"))
            planned = [str(run) for run in (meta.get("runs") or [])]
        except json.JSONDecodeError:
            planned = []
    have = set(assembled)
    return {
        "no_record": no_record,
        "missing_from_credits": sorted(set(planned) - have),
        "credits_checked": [] if credits_path.is_file() else ["credits.json absent"],
    }


def prepare_shared(plan: list[dict[str, Any]], root: Path, pin: str = "") -> str:
    """Create the shared start trees and start-state baselines once, in the parent.

    Both are per-(task, start, device[, gates], scaffold digest) and free; doing them here keeps
    concurrent child runs from racing to create the same tree, and keeps the measured baseline
    identical across the cells that share a start state.

    Also resolves the start pin every row is then held to. Given `--pin-start`, the scaffold must
    already match it or nothing runs; without one, the digest measured here becomes the pin, so a
    scaffold that moves mid-matrix stops the stage instead of splitting it across two start states.
    """
    digests: dict[str, str] = {}
    for spec in plan:
        key = f"{spec['task']}-{spec['start']}-{spec['device']}"
        digests.setdefault(key, scaffold_sha256(spec["task"], spec["start"], spec["device"], root))
        pristine_start(spec["task"], spec["start"], spec["device"], root)
        baseline(spec["task"], spec["start"], spec["device"], spec["gates"], root)
    if len(set(digests.values())) > 1:
        raise SystemExit(
            "refusing to run: the planned cells do not share one start state: "
            + ", ".join(f"{key}={value}" for key, value in sorted(digests.items()))
        )
    measured = next(iter(digests.values()), "")
    if pin and measured and pin != measured:
        raise SystemExit(
            f"refusing to run: --pin-start {pin} but the scaffold now emits {measured}. "
            "The start state moved; re-pin deliberately or restore the scaffold."
        )
    resolved = pin or measured
    for spec in plan:
        spec["pin_start"] = resolved
    return resolved


def specs(args: argparse.Namespace) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cell in args.cells:
        mode, gates = cell.split("/")
        for start in args.starts:
            for device in args.devices:
                for seed in range(1, args.seeds + 1):
                    suffix = f"--{args.tag}" if args.tag else ""
                    out.append(
                        {
                            "run_id": f"{mode}-{gates}-{start}-{device}-s{seed}{suffix}",
                            "tag": args.tag,
                            "cell": cell,
                            "mode": mode,
                            "gates": gates,
                            "task": args.task,
                            "start": start,
                            "device": device,
                            "seed": seed,
                            "model": args.model,
                            "target_gate": args.target_gate,
                            "max_steps": args.max_steps,
                            "max_tokens": args.max_tokens,
                            "max_retries": args.max_retries,
                            "timeout": args.request_timeout,
                            "jobs": args.jobs,
                            "force": args.force,
                        }
                    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", default="qkv_proj", choices=["qkv_proj", "attention_block"])
    parser.add_argument(
        "--cells",
        default=",".join(CELLS),
        help=f"comma-separated mode/gates cells (default: {', '.join(CELLS)})",
    )
    parser.add_argument("--starts", default="scratch", help="comma-separated: scratch, unfused")
    parser.add_argument("--devices", default="sm86", help="comma-separated DeviceSpec names")
    parser.add_argument("--seeds", type=int, default=3, help="repeats per cell")
    parser.add_argument(
        "--target-gate",
        default="G3",
        help=(
            "gate the agent is told to reach. The G3 default suits a host with no accelerator, "
            "where G4 can only return D-UNAVAILABLE. ON A HOST WITH A GPU, PASS --target-gate G5: "
            "leaving it at G3 tells the agent to stop before difftest, so it is never corrected "
            "by a numeric mismatch and the run silently measures the wrong thing."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32768,
        help="per-step completion budget; 4096 makes this model return reasoning and no content",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=MAX_RETRIES,
        help="extra model calls per repair step on an unusable reply (empty content, non-JSON "
        "body, unparseable YAML, no file block). The driver's default is "
        f"{MAX_RETRIES}; 0 reproduces the pre-retry loop call-for-call, which is the control for "
        "whether a result is the retry policy or some other driver change",
    )
    parser.add_argument("--model", default=OPENROUTER_MODEL)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--workdir", default=None, help="default: results/ablation")
    parser.add_argument("--out", default=None, help="directory for the two CSVs")
    parser.add_argument("--jobs", type=int, default=1, help="runs in flight at once")
    parser.add_argument("--credits", action="store_true", help="read account usage before/after")
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-measure a run whose workspace already holds a record.json (it is kept otherwise)",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="suffix for every run_id, so a second arm (e.g. a changed prompt) lives beside the "
        "first instead of overwriting it",
    )
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="write the CSVs from every run tree already under --workdir and exit; no model calls",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="assemble even when a planned run produced no row; the omission is then named in "
        "env.json instead of silently shortening the table",
    )
    parser.add_argument(
        "--pin-start",
        default="",
        help="required start_sha256; abort before spending if the scaffold emits anything else, "
        "and skip any run whose own start state disagrees. Default: pin to whatever the scaffold "
        "emits at launch, so a mid-matrix change stops the stage instead of splitting it",
    )
    parser.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.cells = [cell.strip() for cell in args.cells.split(",") if cell.strip()]
    args.starts = [start.strip() for start in args.starts.split(",") if start.strip()]
    args.devices = [device.strip() for device in args.devices.split(",") if device.strip()]
    root = Path(args.workdir) if args.workdir else REPO_ROOT / "results" / "ablation"
    root.mkdir(parents=True, exist_ok=True)

    if args.one:
        spec = json.loads(Path(args.one).read_text(encoding="utf-8"))
        row = one_run(spec, root)
        print(json.dumps(row))
        return 0

    if args.assemble:
        rows = []
        for record_path in sorted(root.glob("*/record.json")):
            if record_path.parent.name.startswith(("_", "ws-")):
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            spec = {key: (record.get("row") or {}).get(key) for key in ("cell", "mode", "gates")}
            spec.update(
                {
                    key: (record.get("row") or {}).get(key)
                    for key in ("task", "start", "device", "model", "target_gate")
                }
            )
            spec["run_id"] = record_path.parent.name
            rows.append(resume(spec, root) or {})
        out_dir = Path(args.out) if args.out else root
        dropped = dropped_runs(root, [str(row.get("run_id", "")) for row in rows])
        lost = dropped["no_record"] + dropped["missing_from_credits"]
        if lost and not args.allow_missing:
            print(
                f"# refusing to write: {len(set(lost))} planned run(s) produced no row, so the "
                f"table would under-count {len(rows)} as the whole matrix.",
                file=sys.stderr,
            )
            for run_id in dropped["no_record"]:
                print(
                    f"#   no record.json (child died before writing one): {run_id}", file=sys.stderr
                )
            for run_id in dropped["missing_from_credits"]:
                print(
                    f"#   planned in credits.json but absent from the table: {run_id}",
                    file=sys.stderr,
                )
            print(
                "# re-measure them, or pass --allow-missing to assemble anyway (the omission is "
                "then recorded in env.json rather than hidden).",
                file=sys.stderr,
            )
            return 1
        if dropped["credits_checked"]:
            print(
                "# note: no credits.json in the workdir, so the row count could not be "
                "cross-checked against a planned run list.",
                file=sys.stderr,
            )
        text = write_csv(out_dir / "ablation.csv", FIELDS, rows)
        write_csv(out_dir / "ablation_summary.csv", SUMMARY_FIELDS, summarize(rows))
        env = environment(args.model)
        # An assembled table is re-derived now, from run trees measured earlier: say so, rather
        # than let this `git_head` be read as the commit the runs were measured at.
        env["note"] = (
            "written by --assemble: describes the tree that ASSEMBLED these rows, which is not "
            "necessarily the tree each run was measured on. Per-run code state is in each run's "
            "record.json (driver_sha256) and in the row's own driver_sha256 column."
        )
        # The pin cannot be read from argv here - `--assemble` does not plan a matrix - so it is
        # recovered from the rows, which is where it was actually enforced. Agreement across every
        # row IS the pin having held; disagreement is recorded rather than reduced to one value.
        measured = sorted({str(row.get("start_sha256") or "") for row in rows})
        env["pin_start"] = measured[0] if len(measured) == 1 else ""
        if len(measured) > 1:
            env["start_sha256_disagreement"] = measured
            env["start_sha256_note"] = (
                f"these {len(rows)} rows span {len(measured)} start states and are NOT one "
                "population; compare only within a start state."
            )
        if lost:
            # Assembled under --allow-missing: the gap travels with the artifact, so a reader of
            # the CSV alone cannot mistake a short table for a complete one.
            env["assemble_missing_runs"] = sorted(set(lost))
            env["assemble_missing_note"] = (
                f"{len(set(lost))} planned run(s) produced no row; this table is NOT the whole "
                "matrix. Written with --allow-missing."
            )
        (out_dir / "env.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
        print(text, end="")
        print(f"# assembled {len(rows)} run(s) into {out_dir / 'ablation.csv'}")
        return 0

    plan = specs(args)
    pin = prepare_shared(plan, root, args.pin_start)
    out_dir = Path(args.out) if args.out else root
    out_dir.mkdir(parents=True, exist_ok=True)
    # Written BEFORE the matrix runs, so the code state is on disk even if the matrix crashes.
    env = environment(args.model)
    env["pin_start"] = pin
    (out_dir / "env.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    meta: dict[str, Any] = {
        "started": datetime.now(UTC).isoformat(),
        "model": args.model,
        "rates_usd_per_mtok": {"input": RATE_IN_USD_PER_MTOK, "output": RATE_OUT_USD_PER_MTOK},
        "runs": [spec["run_id"] for spec in plan],
    }
    if args.credits:
        meta["credits_before"] = fetch_credits()

    rows: list[dict[str, Any]] = []
    queue = list(plan)
    while queue:
        batch, queue = queue[: max(1, args.jobs)], queue[max(1, args.jobs) :]
        procs = []
        for spec in batch:
            spec_path = root / "_specs" / f"{spec['run_id']}.json"
            spec_path.parent.mkdir(parents=True, exist_ok=True)
            spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
            print(f"# starting {spec['run_id']}", file=sys.stderr, flush=True)
            procs.append(
                (
                    spec,
                    subprocess.Popen(
                        [sys.executable, __file__, "--workdir", str(root), "--one", str(spec_path)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        cwd=str(REPO_ROOT),
                        env=_env(),
                    ),
                )
            )
        for spec, proc in procs:
            out, err = proc.communicate()
            try:
                row = json.loads(out.strip().splitlines()[-1])
            except (ValueError, IndexError):
                tail = (err or "").strip().splitlines()
                row = {
                    **{
                        key: spec[key]
                        for key in ("run_id", "cell", "mode", "gates", "task", "device", "seed")
                    },
                    "start": spec["start"],
                    "model": spec["model"],
                    # The parent imported the driver too, so this is observed, not inferred - and
                    # it keeps a runner-error row groupable by `summarize`.
                    "prompt_arm": prompt_arm(),
                    "agent_status": "runner-error",
                    "reason": (tail[-1] if tail else f"exit {proc.returncode}")[:300],
                    "workspace": _relative(root / spec["run_id"]),
                }
            rows.append(row)
            print(
                f"[{row['run_id']:44s}] {str(row.get('agent_status')):14s} "
                f"steps={row.get('steps_used', '')} "
                f"deepest={row.get('deepest_gate_admitted', '')} "
                f"codes={row.get('first_rejecting_codes', '')} "
                f"${row.get('cost_usd', '')} {row.get('wall_clock_s', '')}s",
                file=sys.stderr,
                flush=True,
            )
        if any(row.get("agent_status") == "start-drift" for row in rows):
            # The scaffold moved under a running matrix. Finishing the queue would buy more rows on
            # a second start state, and rows spanning two start states are worth less than fewer
            # rows on one - so stop here and let the partial table say which runs got in.
            print(
                f"# ABORTING: start state drifted from pinned {pin}; "
                f"{len(queue)} run(s) not started",
                file=sys.stderr,
                flush=True,
            )
            meta["aborted_on_start_drift"] = [spec["run_id"] for spec in queue]
            queue = []

    if args.credits:
        meta["credits_after"] = fetch_credits()
    costs = [float(row["cost_usd"]) for row in rows if str(row.get("cost_usd", "")) != ""]
    meta["finished"] = datetime.now(UTC).isoformat()
    meta["cost_usd_total"] = round(sum(costs), 6)
    meta["prompt_tokens_total"] = sum(
        int(row["prompt_tokens"]) for row in rows if str(row.get("prompt_tokens", "")) != ""
    )
    meta["completion_tokens_total"] = sum(
        int(row["completion_tokens"]) for row in rows if str(row.get("completion_tokens", "")) != ""
    )
    (root / "credits.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    text = write_csv(out_dir / "ablation.csv", FIELDS, rows)
    write_csv(out_dir / "ablation_summary.csv", SUMMARY_FIELDS, summarize(rows))
    print(text, end="")
    print(f"# wrote {out_dir / 'ablation.csv'} and {out_dir / 'ablation_summary.csv'}")
    print(f"# total cost: ${meta['cost_usd_total']:.6f} over {len(rows)} run(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
