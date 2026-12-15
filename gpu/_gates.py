#!/usr/bin/env python3
"""Run the full gate stack G0..G5 on a GPU host and record what each gate actually said.

This is the stage the Trainium box cannot do. There, `nomad check --upto G5` stops at G3 with
`D-UNAVAILABLE` because `torch.cuda.is_available()` is False, so **G4 difftest and G5 timing have
never executed anywhere**. Everything this script reports comes from `diagnostics/latest.json`,
the artifact the agent contract defines, not from parsing console output.

Called by `gpu/run_gpu.sh`. Safe to run by hand:

    python gpu/_gates.py --out gpu/out/manual/gates.csv --device sm86
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATES = ["G0", "G1", "G2", "G3", "G4", "G5"]


def nomad(*args: str) -> tuple[int, str]:
    """Invoke the documented CLI, not the library: it is the stable surface."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "nomad.harness.cli", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def report_of(run_dir: Path) -> dict:
    path = run_dir / "diagnostics" / "latest.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        return {"_unreadable": f"{type(exc).__name__}: {exc}"}


def groups_of(run_dir: Path) -> list[str]:
    import yaml

    plan = yaml.safe_load((run_dir / "plan.yaml").read_text()) or {}
    return [g["id"] for g in plan.get("groups", []) if "id" in g]


def row(task: str, gate: str, rc: int, rep: dict, note: str = "") -> dict:
    diags = rep.get("diagnostics") or []
    metrics = rep.get("metrics") or {}
    return {
        "task": task,
        "upto": gate,
        "verdict": rep.get("verdict", "no-report"),
        "stopped_at": rep.get("gate", ""),
        "exit": rc,
        "codes": "|".join(d.get("code", "?") for d in diags),
        "n_diagnostics": len(diags),
        # G4/G5 numbers, when they exist at all. Absent stays absent.
        "max_abs_err": json.dumps(metrics.get("difftest")) if metrics.get("difftest") else "",
        "timing": json.dumps(metrics.get("timing")) if metrics.get("timing") else "",
        "first_message": (diags[0].get("message", "")[:200] if diags else ""),
        "note": note,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="sm86")
    ap.add_argument("--tasks", default="qkv_proj,attention_block")
    ap.add_argument("--workdir", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(args.workdir) if args.workdir else out.parent / "work" / "gates"
    workdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        run_dir = workdir / task
        if run_dir.exists():
            import shutil

            shutil.rmtree(run_dir)

        rc, log = nomad("init", task, str(run_dir), "--device", args.device, "--start", "unfused")
        if rc != 0:
            rows.append(row(task, "-", rc, {}, f"init failed: {log[:200]}"))
            continue

        # Scaffold every group the plan names. A group the scaffolder refuses is recorded, not
        # silently dropped -- an unsupported region is a real result.
        scaffolded, refused = [], []
        for gid in groups_of(run_dir):
            rc, log = nomad("scaffold", str(run_dir), gid)
            (scaffolded if rc == 0 else refused).append(gid if rc == 0 else f"{gid}:{log[:80]}")
        note = f"scaffolded={len(scaffolded)}"
        if refused:
            note += f" refused={';'.join(refused)}"

        # Descend from G5 until something is admitted, so the table shows the deepest gate the
        # kernel actually clears rather than only its first failure.
        deepest = ""
        for gate in reversed(GATES):
            rc, _ = nomad("check", str(run_dir), "--upto", gate)
            rep = report_of(run_dir)
            rows.append(row(task, gate, rc, rep, note))
            if rep.get("verdict") == "admitted":
                deepest = gate
                break
        rows.append(
            {
                **row(task, "SUMMARY", 0, {}, note),
                "verdict": "admitted" if deepest else "rejected",
                "stopped_at": deepest or "none",
                "note": f"{note} deepest_admitted={deepest or 'none'}",
            }
        )

    fields = list(rows[0].keys()) if rows else ["task"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {out} ({len(rows)} rows)")
    for r in rows:
        if r["upto"] == "SUMMARY":
            print(f"  {r['task']}: {r['note']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
