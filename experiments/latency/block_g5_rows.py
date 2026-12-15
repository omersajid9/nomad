#!/usr/bin/env python
"""Flatten a whole-block **G5 timing** session into one row per (region, binding).

`block_g4.py --all-bindings` *runs* the block; this reads what the run already wrote and turns it
into a CSV, the same way `block_g4_rows.py` does for the difftest half. It performs **no
arithmetic** beyond copying fields: curation must never re-run or re-derive anything, so the
committed table is the numbers the GPU host actually produced.

    python experiments/latency/block_g5_rows.py gpu/out/<session> --out <path>.csv

**Why this is a separate table from `block_g4.csv`.** G4 answers "is the region correct"; G5 answers
"how fast is it". They have different columns, different failure modes and different reasons for a
blank, and a reader who joins them on (region, shape) should be doing that deliberately rather than
because one file happened to carry both.

**The three things that make `geomean_speedup` easy to misquote, all of them columns here.**

1. ``contributes_to_geomean`` -- the harness's geomean covers only rows that have *both* a
   ``kernel_ms`` and a ``torch_ms``. In `20261215-072005` that is **8 of 12 rows**: both ``norm``
   rows carry ``torch_ms: null`` (no torch reference for the fused rmsnorm) and both ``split`` rows
   carry a ``TypeError`` from the timing harness. The excluded regions are not a random sample --
   ``split`` is one of the two layout regions that does a full round trip through global memory, so
   it is among the rows most likely to be slow, and leaving it out biases the geomean *upward*.
2. ``binding`` -- the headline is carried almost entirely by the small binding. Same session:
   **D=1024 geomean 1.0057, D=256 geomean 1.6155.** At the binding the block's shape table is
   actually written over (D=1024, H=16), the block is at parity, and ``attn`` is **0.6316**, about
   1.6x *slower*. Quoting one number across both bindings hides a factor of 1.6 in each direction.
3. ``speedup_is_vs`` -- every ``speedup`` is this region against **its own** torch equivalent. It is
   **not** comparable to the whole-block ``sdpa``/``compile`` baselines in `block_latency.csv`
   (~0.24 ms), and the report contains no whole-block aggregate at all: ``metrics.timing`` is keyed
   by region only. A fused flash-attention kernel beats ``split`` + ``attn`` + ``merge`` *as a
   sequence*; beating each of them separately is a different and weaker claim. Summing the regions
   that timed at D=1024 gives 0.2668 ms, but that sum is missing ``split`` entirely and still models
   no launch gaps and no fusion, so it is **not** published here as an end-to-end figure.

``timing_source`` is carried per row so a measured number can never be confused with an estimated
one; `072005` reports ``{"estimated": false, "measured": true, "source": "cuda-events"}``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import yaml

FIELDS = [
    "session",
    "workspace",
    "workspace_kind",
    "region",
    "shape",
    "binding",
    "verdict",
    "gate",
    "kernel_ms",
    "torch_ms",
    "speedup",
    "speedup_is_vs",
    "contributes_to_geomean",
    "excluded_because",
    "error",
    "timing_measured",
    "timing_source",
    "oracle_execution",
    "oracle_simulated",
]


def rows_for(ws: Path, session: str) -> list[dict[str, Any]]:
    """One row per (region, binding) for a `blkall` workspace that reached G5.

    **How a row is attributed to a binding.** `metrics.timing` lists a region's rows in the task's
    declared binding order, exactly as `metrics.difftest` does, so *position* is the mapping. The
    shape *string* is not usable: `attn`'s D=1024 shape is `2x16x77x64x2x2`, which carries the head
    dimension (64) and not `D` at all, so a substring test on "1024" silently mislabels it. When the
    row count and the declared binding count disagree, `binding` is left **blank** and the mismatch
    goes to stderr -- an unlabelled row a reader must resolve is safer than a confidently wrong one.
    """
    report = ws / "diagnostics" / "latest.json"
    if not report.is_file():
        return []
    data = json.loads(report.read_text(encoding="utf-8"))
    metrics = data.get("metrics") or {}
    timing = metrics.get("timing")
    if not timing:
        sys.stderr.write(f"{ws.name}: no metrics.timing -- this session reached no G5\n")
        return []
    oracle = metrics.get("oracle") or {}
    source = metrics.get("timing_source") or {}

    bindings: list[dict[str, Any]] = []
    task_path = ws / "task.yaml"
    if task_path.is_file():
        task = yaml.safe_load(task_path.read_text(encoding="utf-8")) or {}
        chosen = (task.get("shape_sets") or {}).get(task.get("shapes")) or []
        bindings = [dict(b) for b in chosen]

    out: list[dict[str, Any]] = []
    for region, region_rows in sorted(timing.items()):
        if bindings and len(region_rows) != len(bindings):
            sys.stderr.write(
                f"{ws.name}/{region}: {len(region_rows)} timing rows against {len(bindings)} "
                "declared bindings; `binding` left blank rather than guessed\n"
            )
        for index, row in enumerate(region_rows):
            if bindings and len(region_rows) == len(bindings):
                label = f"D={bindings[index].get('D', '')}"
            else:
                label = ""
            error = (row.get("error") or "").strip()
            kernel_ms, torch_ms = row.get("kernel_ms"), row.get("torch_ms")
            if error:
                contributes, why = "no", "timing harness error (see `error`)"
            elif torch_ms is None:
                contributes, why = "no", "no torch reference for this region (torch_ms is null)"
            else:
                contributes, why = "yes", ""
            out.append(
                {
                    "session": session,
                    "workspace": ws.name,
                    "workspace_kind": "all-bindings",
                    "region": region,
                    "shape": str(row.get("shape", "")),
                    "binding": label,
                    "verdict": data.get("verdict", ""),
                    "gate": data.get("gate", ""),
                    "kernel_ms": "" if kernel_ms is None else kernel_ms,
                    "torch_ms": "" if torch_ms is None else torch_ms,
                    "speedup": "" if row.get("speedup") is None else row["speedup"],
                    "speedup_is_vs": "this region's own torch equivalent, NOT the whole block",
                    "contributes_to_geomean": contributes,
                    "excluded_because": why,
                    "error": error.splitlines()[0] if error else "",
                    "timing_measured": source.get("measured", ""),
                    "timing_source": source.get("source", ""),
                    "oracle_execution": oracle.get("execution", ""),
                    "oracle_simulated": oracle.get("simulated", ""),
                }
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "session",
        nargs="+",
        help="one or more gpu/out/<id> directories containing a blkall workspace. Pass every "
        "session you have: a timing number from a single session cannot be distinguished from a "
        "property of that session, and these numbers do not reproduce (see the module docstring).",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    for name in args.session:
        session_dir = Path(name)
        workspaces = sorted(p for p in session_dir.glob("blkall*") if p.is_dir())
        if not workspaces:
            sys.stderr.write(f"no blkall workspace under {session_dir}: G5 needs --all-bindings\n")
            return 1
        for ws in workspaces:
            rows.extend(rows_for(ws, session_dir.name))
    if not rows:
        sys.stderr.write("no G5 timing rows: refusing to write an empty table\n")
        return 1

    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counted = [r for r in rows if r["contributes_to_geomean"] == "yes"]
    print(f"wrote {args.out} -- {len(rows)} rows, {len(counted)} contributing to the geomean")
    sessions = sorted({r["session"] for r in rows})
    for session in sessions:
        for label in sorted({r["binding"] for r in rows if r["binding"]}):
            sub = [r for r in counted if r["binding"] == label and r["session"] == session]
            if sub:
                product = 1.0
                for r in sub:
                    product *= float(r["speedup"])
                geo = product ** (1 / len(sub))
                print(f"  {session[9:15]} {label}: n={len(sub)} geomean {geo:.4f}")
    for r in rows:
        if r["contributes_to_geomean"] == "no":
            print(
                f"  EXCLUDED {r['session'][9:15]} {r['region']} {r['binding']}: "
                f"{r['excluded_because']}"
            )
    if len(sessions) > 1:
        # The spread *is* the result. Printed, never written into the table, because the table
        # carries measurements only -- a derived range belongs in prose that can state its n.
        print(f"\n  per-region spread across {len(sessions)} sessions (min, max, max/min):")
        for key in sorted({(r["region"], r["binding"]) for r in counted}):
            vals = [float(r["speedup"]) for r in counted if (r["region"], r["binding"]) == key]
            if len(vals) > 1:
                flag = "  <-- BELOW 1.0 IN EVERY SESSION" if max(vals) < 1.0 else ""
                print(
                    f"    {key[0]:6} {key[1]:7} {min(vals):.4f} {max(vals):.4f} "
                    f"{max(vals) / min(vals):.2f}x{flag}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
