#!/usr/bin/env python3
"""Flatten an agent session's G4/G5 metrics into one row per (run, shape).

`experiments/latency/on-gpu/qkv_g4_g5.csv` holds the G4/G5 numbers for the kernel *we* wrote. The
agent writes its own, and on a GPU host those also reach G4 and G5 -- but they are a different kind
of claim and must not share a table with ours. A reader comparing a speedup column has to be able to
tell who authored the kernel, so these go in their own file with an explicit `author` column.

What this exists to pin: in T8/T9 the agent's admitted kernels passed G4 with zero mismatched
elements and then measured anywhere from 0.59x to 1.09x of eager, while our hand-written kernel
holds 1.101-1.109 at the same binding. That `admitted != good` gap is one of the strongest results
the project has from hardware, and it currently lives only in prose and in `agentws/**/log.jsonl`.

Like `gpu_gates.py`, this does **no arithmetic**: every number is copied from the record the harness
wrote, and provenance is copied from the run's own row in `ablation.csv`. A run that never reached
G5 is skipped with its reason rather than written as a blank.

    python experiments/latency/agent_g5.py --session gpu/out/<id> --out on-gpu/agent_g5.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

#: Same timer as every other G5 row in this project, and the same baseline, so the `speedup` column
#: means what it means in `qkv_g4_g5.csv`. The difference between the two files is the author.
TIMER = "cuda_event_loop_mean_100iter_10warmup"
BASELINE = "eager fp16 (GROUP_BASELINES), same timer"

COLUMNS = [
    "task",
    "cell",
    "seed",
    "author",
    "group",
    "shape",
    "g4_ok",
    "max_abs_err",
    "mismatched",
    "numel",
    "atol",
    "rtol",
    "kernel_ms",
    "torch_ms",
    "speedup",
    "timer",
    "baseline",
    "submission",
    "agent_status",
    "deepest_gate_admitted",
    "oracle_execution",
    "host",
    "sm",
    "model",
    "driver_sha256",
    "session",
    "run_id",
]


def _records(path: Path) -> list[dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _last_timing(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest `check` record that carries G5 timing metrics, i.e. the admitted submission.

    A run can reach `timing` more than once; the last one is the state the run ended in, which is
    what `ablation.csv`'s verdict describes.
    """
    found = None
    for rec in records:
        if rec.get("cmd") != "check":
            continue
        metrics = rec.get("metrics") or {}
        if metrics.get("timing"):
            found = rec
    return found


def rows_for_session(session: Path) -> tuple[list[dict[str, Any]], list[str]]:
    csv_path = session / "agent" / "ablation.csv"
    if not csv_path.is_file():
        raise SystemExit(f"no ablation.csv under {session / 'agent'}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))

    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for run in runs:
        workspace = Path(run.get("workspace") or "")
        log = workspace / "log.jsonl"
        if not log.is_file():
            skipped.append(f"{run['run_id']}: no log.jsonl at {log}")
            continue
        records = _records(log)
        timing = _last_timing(records)
        if timing is None:
            skipped.append(
                f"{run['run_id']}: never reached G5 "
                f"(agent_status={run.get('agent_status')}, "
                f"deepest={run.get('deepest_gate_admitted')})"
            )
            continue

        metrics = timing.get("metrics") or {}
        oracle = metrics.get("oracle") or {}
        difftest = metrics.get("difftest") or {}
        for group, shapes in (metrics.get("timing") or {}).items():
            # Index this group's G4 rows by shape so each timing row carries its own verdict.
            g4_by_shape = {r.get("shape"): r for r in difftest.get(group, [])}
            for shape in shapes:
                g4 = g4_by_shape.get(shape.get("shape"), {})
                rows.append(
                    {
                        "task": run.get("task"),
                        "cell": run.get("cell"),
                        "seed": run.get("seed"),
                        "author": "agent",
                        "group": group,
                        "shape": shape.get("shape"),
                        "g4_ok": g4.get("ok"),
                        "max_abs_err": g4.get("max_abs_err"),
                        "mismatched": g4.get("mismatched"),
                        "numel": g4.get("numel"),
                        "atol": g4.get("atol"),
                        "rtol": g4.get("rtol"),
                        "kernel_ms": shape.get("kernel_ms"),
                        "torch_ms": shape.get("torch_ms"),
                        "speedup": shape.get("speedup"),
                        "timer": TIMER,
                        "baseline": BASELINE,
                        "submission": timing.get("submission"),
                        "agent_status": run.get("agent_status"),
                        "deepest_gate_admitted": run.get("deepest_gate_admitted"),
                        # Absent on a rejected G4 (harness/check.py reject path omits it).
                        "oracle_execution": oracle.get("execution"),
                        "host": run.get("device"),
                        "sm": run.get("device"),
                        "model": run.get("model"),
                        "driver_sha256": run.get("driver_sha256"),
                        "session": session.name,
                        "run_id": run.get("run_id"),
                    }
                )
    return rows, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", action="append", required=True, help="gpu/out/<session-id>")
    parser.add_argument("--out", default=None, help="CSV path (default: stdout)")
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for name in args.session:
        session_rows, session_skipped = rows_for_session(Path(name))
        rows.extend(session_rows)
        skipped.extend(session_skipped)

    for note in skipped:
        print(f"# skipped {note}", file=sys.stderr)
    if not rows:
        print("no G5 rows in any session given; refusing to write an empty table", file=sys.stderr)
        return 1

    handle = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
    try:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.out:
            handle.close()
    print(f"# {len(rows)} row(s), {len(skipped)} run(s) skipped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
