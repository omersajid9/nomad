#!/usr/bin/env python3
"""Flatten a GPU session's ``gates.csv`` into one measured G4/G5 row per shape binding.

``gpu/_gates.py`` records G4 difftest and G5 timing as JSON blobs inside two cells of
``gpu/out/<run>/gates.csv``, because a gate reports per-shape and the rest of that table is per
gate. Those two cells are the only G4/G5 numbers this project has ever measured on silicon, so
they need to be readable as a table rather than parsed by hand out of a CSV cell.

This script does **no arithmetic**: every field is copied out of the session's own artifacts, and
the provenance columns come from the same session's ``env.json``. Nothing is interpolated, and a
shape whose blob carries an ``error`` keeps the error string. If the session reports no timing at
all, the output has no rows and the script exits 1 rather than emitting an empty-but-plausible
table.

Run::

    python experiments/latency/gpu_gates.py \
        --session gpu/out/20261215-025134-DESKTOP-B4P9GC3 \
        --out experiments/latency/on-gpu/qkv_g4_g5.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

COLUMNS = [
    "task",
    "group",
    "shape",
    "g4_ok",
    "max_abs_err",
    "mismatched",
    "numel",
    "worst_index",
    "g4_error",
    "kernel_ms",
    "torch_ms",
    "speedup",
    "timer",
    "baseline",
    "host",
    "gpu_name",
    "sm",
    "torch",
    "commit",
    "session",
]

#: How G5 measures. Stated here because it is NOT the same method as `block_latency.py`:
#: `nomad.difftest.harness.time_ms` is a loop mean over 100 iters after 10 warmups with one CUDA
#: event pair around the whole loop, while `block_latency.py`'s `ms_median` is the median of 100
#: per-call event pairs. The two numbers are not comparable and must not be put in one column.
TIMER = "cuda_event_loop_mean_100iter_10warmup"

#: What `speedup` is relative to -- `nomad.difftest.groups` times against the group's eager fp16
#: baseline (`GROUP_BASELINES`), not against the fp32 correctness oracle and not against SDPA or
#: `torch.compile`. Both sides use the same timer on the same inputs.
BASELINE = "eager fp16 (GROUP_BASELINES), same timer"


def _blob(cell: str) -> dict[str, list[dict[str, object]]]:
    """A gates.csv difftest/timing cell: ``{group: [per-shape dict, ...]}``, or empty."""
    if not cell.strip():
        return {}
    return json.loads(cell)


def rows_for(session: Path) -> list[dict[str, object]]:
    gates_csv = session / "gates.csv"
    env_json = session / "env.json"
    if not gates_csv.is_file():
        raise FileNotFoundError(f"no gates.csv in {session}")
    env = json.loads(env_json.read_text(encoding="utf-8")) if env_json.is_file() else {}

    out: list[dict[str, object]] = []
    with gates_csv.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            if record["upto"] == "SUMMARY":
                continue
            difftest = _blob(record.get("max_abs_err") or "")
            timing = _blob(record.get("timing") or "")
            for group in sorted(set(difftest) | set(timing)):
                timed = {str(t.get("shape")): t for t in timing.get(group, [])}
                for shape_result in difftest.get(group, []):
                    shape = str(shape_result.get("shape"))
                    t = timed.pop(shape, {})
                    out.append(
                        {
                            "task": record["task"],
                            "group": group,
                            "shape": shape,
                            "g4_ok": shape_result.get("ok"),
                            "max_abs_err": shape_result.get("max_abs_err"),
                            "mismatched": shape_result.get("mismatched"),
                            "numel": shape_result.get("numel"),
                            "worst_index": shape_result.get("worst_index"),
                            "g4_error": shape_result.get("error"),
                            "kernel_ms": t.get("kernel_ms"),
                            "torch_ms": t.get("torch_ms"),
                            "speedup": t.get("speedup"),
                            "timer": TIMER if t else "",
                            "baseline": BASELINE if t else "",
                            "host": session.name.split("-", 2)[-1],
                            "gpu_name": env.get("gpu_name", ""),
                            "sm": env.get("sm", ""),
                            "torch": env.get("torch", ""),
                            "commit": (env.get("git_head") or "")[:7],
                            "session": session.name,
                        }
                    )
                # A shape that was timed but not difftested would otherwise vanish silently.
                for shape, t in timed.items():
                    out.append(
                        {
                            "task": record["task"],
                            "group": group,
                            "shape": shape,
                            "g4_ok": "",
                            "max_abs_err": "",
                            "mismatched": "",
                            "numel": "",
                            "worst_index": "",
                            "g4_error": "no G4 result for this shape in gates.csv",
                            "kernel_ms": t.get("kernel_ms"),
                            "torch_ms": t.get("torch_ms"),
                            "speedup": t.get("speedup"),
                            "timer": TIMER,
                            "baseline": BASELINE,
                            "host": session.name.split("-", 2)[-1],
                            "gpu_name": env.get("gpu_name", ""),
                            "sm": env.get("sm", ""),
                            "torch": env.get("torch", ""),
                            "commit": (env.get("git_head") or "")[:7],
                            "session": session.name,
                        }
                    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session",
        action="append",
        required=True,
        help="a gpu/out/<run> directory; repeat to put several sessions in one table",
    )
    parser.add_argument("--out", required=True, help="CSV to write")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    for name in args.session:
        rows.extend(rows_for(Path(name) if Path(name).is_absolute() else ROOT / name))

    if not rows:
        print("no G4/G5 rows in any session: nothing measured, so nothing written", file=sys.stderr)
        return 1

    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"# wrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
