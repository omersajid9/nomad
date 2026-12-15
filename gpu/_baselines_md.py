#!/usr/bin/env python3
"""Render `baselines.csv` as a per-shape eager / SDPA / torch.compile comparison.

The baselines stage already measures all three; this only makes the comparison readable in the
session directory, with the same medians the CSV carries. Never invents a row: a shape that was
not measured prints as `unavailable` with its reason.

    python gpu/_baselines_md.py gpu/out/<run>/baselines.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def cell(rows: dict[str, dict], name: str) -> str:
    row = rows.get(name)
    if row is None:
        return "—"
    if row.get("status") != "ok":
        reason = (row.get("reason") or "unavailable").replace("|", "/")[:48]
        return f"unavailable ({reason})"
    return f"{float(row['ms_median']):.3f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="baselines.csv written by experiments/latency/baselines.py")
    args = ap.parse_args()

    rows = list(csv.DictReader(Path(args.csv).open(encoding="utf-8")))
    if not rows:
        print("no baseline rows", flush=True)
        return 1
    meta = rows[0]
    by_shape: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_shape.setdefault(row["shape"], {})[row["baseline"]] = row

    print("# Block latency: eager vs SDPA vs torch.compile\n")
    print(
        f"Device `{meta.get('device')}`, dtype `{meta.get('dtype')}`, timer `{meta.get('timer')}`. "
        "Median of per-call events (ms), lower is better. `compile / eager` is "
        "`eager_ms / compile_ms`; >1 means torch.compile is faster.\n"
    )
    print("| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |")
    print("|---|---:|---:|---:|---:|---:|---|")

    ratios: dict[str, list[float]] = {"sdpa": [], "compile": []}
    for shape, variants in by_shape.items():
        eager = variants.get("eager")
        for name in ("sdpa", "compile"):
            other = variants.get(name)
            if eager and other and eager.get("status") == "ok" and other.get("status") == "ok":
                em, om = float(eager["ms_median"]), float(other["ms_median"])
                if om > 0:
                    ratios[name].append(em / om)

        def speedup(
            name: str,
            variants: dict[str, dict] = variants,
            eager: dict | None = eager,
        ) -> str:
            other = variants.get(name)
            if (
                eager
                and other
                and eager.get("status") == "ok"
                and other.get("status") == "ok"
                and float(other["ms_median"]) > 0
            ):
                return f"{float(eager['ms_median']) / float(other['ms_median']):.2f}×"
            return "—"

        ok = {
            name: float(row["ms_median"])
            for name, row in variants.items()
            if row.get("status") == "ok"
        }
        fastest = min(ok, key=ok.get) if ok else "—"
        print(
            f"| {shape} | {cell(variants, 'eager')} | {cell(variants, 'sdpa')} | "
            f"{cell(variants, 'compile')} | {speedup('sdpa')} | {speedup('compile')} | {fastest} |"
        )

    def geomean(values: list[float]) -> str:
        if not values:
            return "—"
        return f"{math.exp(sum(math.log(v) for v in values) / len(values)):.2f}×"

    n = len(ratios["compile"])
    print(
        f"\nGeometric-mean speedup vs eager over {n} shape(s): "
        f"SDPA {geomean(ratios['sdpa'])}, torch.compile {geomean(ratios['compile'])}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
