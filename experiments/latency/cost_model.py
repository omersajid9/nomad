"""Analytic cost-model table (`nomad cost`) for the regions a workspace contains.

This is the only performance-shaped number this host can produce: it is a *formula*, not a
measurement, and every row carries `estimated=true` so it can never be confused with a G5 timing.
On `trn2` the cost model is also what G5 itself reports (agent-contract §6: "`trn2`: cost-model
estimate, marked `estimated`"), so this table is the trn2 half of experiment 1 until NEFF timing
lands.

With no `--run-dir`, a throwaway workspace is created under `results/latency/` so the table can be
produced from a clean checkout.

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    uv run python experiments/latency/cost_model.py --out results/latency/cost_model.csv
    uv run python experiments/latency/cost_model.py --run-dir results/runs/pass-qkv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nomad.cost.model import estimate

REPO_ROOT = Path(__file__).resolve().parents[2]

FIELDS = [
    "task",
    "device",
    "model",
    "shapes",
    "group",
    "status",
    "M",
    "N",
    "K",
    "tile_m",
    "tile_n",
    "tile_k",
    "flops",
    "bytes_per_block",
    "shared_bytes",
    "register_bytes",
    "occupancy_hint",
    "estimated",
    "note",
]


def rows_for(run_dir: Path, task: str) -> list[dict[str, Any]]:
    result = estimate(run_dir)
    out: list[dict[str, Any]] = []
    for group in result["groups"]:
        shape = group.get("shape") or {}
        tile = group.get("tile") or {}
        out.append(
            {
                "task": task,
                "device": result.get("device"),
                "model": result.get("model"),
                "shapes": result.get("shapes"),
                "group": group.get("group"),
                "status": group.get("status"),
                "M": shape.get("M", ""),
                "N": shape.get("N", ""),
                "K": shape.get("K", ""),
                "tile_m": tile.get("m", ""),
                "tile_n": tile.get("n", ""),
                "tile_k": tile.get("k", ""),
                "flops": group.get("flops", ""),
                "bytes_per_block": group.get("bytes_per_block", ""),
                "shared_bytes": group.get("shared_bytes", ""),
                "register_bytes": group.get("register_bytes", ""),
                # null, not a guess, when the DeviceSpec omits the terms it needs
                # (portability-contract §7).
                "occupancy_hint": ""
                if group.get("occupancy_hint") is None
                else group.get("occupancy_hint"),
                "estimated": True,
                "note": ""
                if group.get("status") == "ok"
                else "no estimate: PKIR v0.1 cannot express this group (S-UNSUPPORTED)",
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-dir", default=None, help="existing workspace; default: build one")
    parser.add_argument(
        "--task",
        action="append",
        default=None,
        choices=["qkv_proj", "attention_block"],
        help="tasks to build workspaces for (default: both)",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--keep", action="store_true", help="keep generated workspaces")
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    scratch: list[Path] = []
    if args.run_dir:
        run_dir = Path(args.run_dir)
        task = json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("task", "?")
        rows.extend(rows_for(run_dir, task))
    else:
        from nomad.harness.workspace import init_run

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        for task in args.task or ["qkv_proj", "attention_block"]:
            run_dir = REPO_ROOT / "results" / "latency" / f"cost-{task}-{stamp}"
            init_run(task, run_dir, start="unfused")
            scratch.append(run_dir)
            rows.extend(rows_for(run_dir, task))

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buffer.getvalue()
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"# wrote {path}", file=sys.stderr)
    print(text, end="")
    if not args.keep:
        for path in scratch:
            shutil.rmtree(path, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
