#!/usr/bin/env python
"""Measure the SAME trn2 region at several tile schedules, on real silicon, through the real gates.

    cd /fsx/mosajid/projects/nomad
    source experiments/trn2_device/env.sh
    "$PY" experiments/trn2_device/tile_schedule.py

WHY THIS EXISTS
---------------
``examples/qkv_proj_trn2.pkir.yaml`` says, in its own header, that ``tile``/``stages``/``stride``
are "inherited unchanged from the sm86 document so the two are the same region, not two regions".
That is a claim about PKIR's region/schedule split, and until now the paper asserted it without
measuring what the inherited schedule costs. It costs a factor of ~46.

This sweep is the evidence. Every arm is the same PKIR document with three integers changed, run
through ``nomad check --upto G5`` -- the same gate stack, the same G4 difftest, the same nrtpy
device benchmark -- so a reader can see that the region is portable and the schedule is not.

WHAT IT DOES NOT DO
-------------------
It does not overwrite ``g5_timing.csv``. That file records the region as shipped, at the inherited
tile, and it stays the paper's §5.3 number; this adds a second artifact rather than retiring the
first. Deleting the slow measurement would also delete the finding.

READ THE ENV REQUIREMENT AS A HARD ONE
--------------------------------------
Without ``env.sh`` sourced, ``.conda/nomad-nki`` has no ``nrtpy`` and the system ``libnrt``
(2.34.10.0) rejects this compiler's NEFF, so G5 falls back to the COST MODEL and emits no device
rows at all -- while still exiting 0 and printing "admitted at timing". Three separate attempts at
this measurement were lost that way. The script therefore refuses to run if ``selfcheck()`` says
the device is unavailable, rather than quietly reporting estimates as measurements.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
#: The workspace whose kernel is the REPAIRED trn2 document. `nomad init --device trn2` scaffolds
#: the sm86 spellings, which G1 rejects on trn2 (Sec.5.3's `as-scaffolded` row), so the base here is
#: the admitted artifact rather than a fresh scaffold.
BASE_RUN = REPO_ROOT / "results/runs/trn2-device-qkv"

#: (m, n, k). The first is what the document ships with, inherited from sm86; the last is the
#: largest tile `nc_matmul` permits on NeuronCore-v3 (stationary 128x128, moving free 512, which is
#: one full fp32 PSUM bank). The two in between are there so the trend is a law and not a pair.
TILES: list[tuple[int, int, int]] = [
    (64, 64, 32),
    (128, 128, 32),
    (128, 128, 128),
    (128, 512, 128),
]

#: M, K, N per binding id, for the inner-loop trip count.
BINDINGS = {
    "128x1024x3072": (128, 1024, 3072),
    "1000x1000x3000": (1000, 1000, 3000),
    "1x64x64": (1, 64, 64),
}


def _trips(binding: str, tile: tuple[int, int, int]) -> int | None:
    """Inner-loop trips = ceil(M/m) * ceil(N/n) * ceil(K/k).

    Each trip issues a fixed pair of transposing DMAs plus one `nc_matmul`, and the DMA pair is
    what the kernel is bound by -- so this, not the tile's PE occupancy, is the quantity the
    measured time tracks. Reported per row so the reader can divide.
    """
    if binding not in BINDINGS:
        return None
    m_, k_, n_ = BINDINGS[binding]
    tm, tn, tk = tile
    return math.ceil(m_ / tm) * math.ceil(n_ / tn) * math.ceil(k_ / tk)


#: The probe MUST run as its own program. An initialized Neuron Runtime holds the NeuronCore it
#: claimed for the life of the process, so a parent that has selfchecked makes every `nomad check`
#: child fail to initialize NRT -- and the child then reports "device unavailable" and falls back to
#: the COST MODEL, which is an estimate wearing a measurement's clothes. `run_device_gates.py:174`
#: documents this; the first run of this script re-discovered it the hard way, and only the
#: not-device-rows guard below stopped it being written to a CSV.
_PROBE = """
import json
from nomad.lowering.nki.runtime import selfcheck
print(json.dumps(selfcheck().as_dict()))
"""


def _require_device() -> dict[str, Any]:
    """Abort unless a NeuronCore is reachable, probing from a short-lived child."""
    done = subprocess.run(
        [sys.executable, "-c", _PROBE], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    status: dict[str, Any] = {}
    for line in reversed((done.stdout or "").strip().splitlines()):
        try:
            status = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    if not status.get("available"):
        raise SystemExit(
            "refusing to run: no device. selfcheck says: "
            f"{status.get('reason') or done.stderr[-500:]}\n"
            "Did you `source experiments/trn2_device/env.sh`?"
        )
    return status


def _run_tile(tile: tuple[int, int, int], *, keep: bool) -> dict[str, Any]:
    """Set the tile on a private copy of the base workspace and take it to G5."""
    m, n, k = tile
    work = REPO_ROOT / f"tmp/tile-schedule-{m}x{n}x{k}"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(BASE_RUN, work)
    # Snapshots and lowered artifacts belong to the base run, not to this arm.
    for stale in ("snapshots", "lowered"):
        shutil.rmtree(work / stale, ignore_errors=True)
    # The report that fooled an earlier attempt: a copied workspace carries the base run's
    # diagnostics, and a `check` that never runs leaves them in place looking like fresh output.
    (work / "diagnostics/latest.json").unlink(missing_ok=True)

    kernel = work / "kernels/qkv_proj.pkir.yaml"
    doc = yaml.safe_load(kernel.read_text(encoding="utf-8"))
    doc["tile"] = {"m": m, "n": n, "k": k}
    with kernel.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(doc, handle, sort_keys=False)

    # The copy inherits `created`, and `task.yaml` caps the run at 120 wall-clock minutes, so an
    # hours-old base run makes every arm raise BudgetExhausted before doing any work.
    state_path = work / "run.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(created=datetime.now(UTC).isoformat(), checks_used=0, submission=0)
    state["admitted_snapshots"] = []
    state_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")

    done = subprocess.run(
        [sys.executable, "-m", "nomad.harness.cli", "check", str(work), "--upto", "G5"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    report_path = work / "diagnostics/latest.json"
    if not report_path.is_file():
        raise SystemExit(
            f"tile {tile}: check produced no diagnostics/latest.json (exit {done.returncode}).\n"
            f"{done.stdout[-2000:]}{done.stderr[-2000:]}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return {"exit_code": done.returncode, "report": report}


def _rows(tile: tuple[int, int, int], outcome: dict[str, Any]) -> list[dict[str, Any]]:
    report = outcome["report"]
    metrics = report.get("metrics") or {}
    timing = metrics.get("timing") or {}
    difftest = metrics.get("difftest") or {}
    g4: dict[str, dict[str, Any]] = {}
    for rows in difftest.values():
        for row in rows if isinstance(rows, list) else []:
            if row.get("shape"):
                g4[row["shape"]] = row
    out: list[dict[str, Any]] = []
    for group, rows in timing.items():
        if not isinstance(rows, list):
            # The cost-model branch returns a dict. That is an estimate, never a measurement.
            raise SystemExit(f"tile {tile}: timing[{group}] is not device rows: {rows!r}")
        for row in rows:
            shape = row.get("shape")
            mine = g4.get(shape or "", {})
            out.append(
                {
                    "tile_m": tile[0],
                    "tile_n": tile[1],
                    "tile_k": tile[2],
                    "binding": shape,
                    "trips": _trips(shape or "", tile),
                    "kernel_ms": row.get("kernel_ms"),
                    "kernel_ms_std": row.get("kernel_ms_std"),
                    "achieved_flops": row.get("achieved_flops"),
                    "mac_count": row.get("mac_count"),
                    "iterations": row.get("iterations"),
                    "warmup": row.get("warmup"),
                    "g4_ok": mine.get("ok"),
                    "mismatched": mine.get("mismatched"),
                    "max_abs_err": mine.get("max_abs_err"),
                    "gate": report.get("gate"),
                    "exit_code": outcome["exit_code"],
                    "error": row.get("error"),
                }
            )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(REPO_ROOT / "experiments/trn2_device"))
    parser.add_argument("--keep", action="store_true", help="keep each arm's workspace in tmp/")
    args = parser.parse_args()

    status = _require_device()
    print(f"device available: {status.get('available')}")

    rows: list[dict[str, Any]] = []
    for tile in TILES:
        print(f"### tile {tile}")
        outcome = _run_tile(tile, keep=args.keep)
        new = _rows(tile, outcome)
        for row in new:
            per_trip = (
                f"{row['kernel_ms'] * 1000 / row['trips']:.3f}"
                if row.get("kernel_ms") and row.get("trips")
                else "-"
            )
            print(
                f"  {row['binding']:17s} kernel_ms={row['kernel_ms']} "
                f"trips={row['trips']} us/trip={per_trip} g4_ok={row['g4_ok']}"
            )
        rows += new

    out = Path(args.out)
    fields: list[str] = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    csv_path = out / "tile_schedule.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    from importlib.metadata import PackageNotFoundError, version

    def _v(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    driver = Path("/sys/module/neuron/version")
    (out / "tile_schedule_provenance.json").write_text(
        json.dumps(
            {
                "execution": "device",
                "device": "trn2",
                "source": "nrtpy-device-benchmark via nomad check --upto G5",
                "selfcheck_available": status.get("available"),
                "nki": _v("nki"),
                "neuronx_cc": _v("neuronx-cc"),
                "nrtpy": _v("nrtpy"),
                "host_driver": driver.read_text().strip() if driver.exists() else None,
                "python": platform.python_version(),
                "executable": sys.executable,
                "git_head": head or None,
                "base_workspace": str(BASE_RUN.relative_to(REPO_ROOT)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
