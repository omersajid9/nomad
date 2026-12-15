#!/usr/bin/env python3
"""Pin the attention block's RMSNorm divisor and run it to G4, reporting per region.

The whole-block G4 row is the last thing experiment 1 needs and it has been asked for twice without
arriving. The reason is almost certainly that the ask was *"edit `kernels/norm.pkir.yaml` by hand,
then run `nomad check`"*, and that edit is easy to get wrong: at least one agent on this project
tried it and broke the YAML parse. This script does the edit mechanically so no one has to.

What the edit is, and why it is the caller's to make rather than the scaffold's: the `norm` region
expresses its mean as a placeholder `div 1.0` and leaves `D` unpinned, **on purpose**, because
`block_v0` binds `D` to two different values (1024 with `H=16`, 256 with `H=8`) so no literal is
right for the task. Declaring `assume: ["D == <n>"]` and dividing by the same `n` is one edit to one
document, and the G2 `V-EQUIV` diagnostic asks for exactly it by name.

    python experiments/latency/block_g4.py --run-dir gpu/out/<id>/blk --d 1024

One binding per workspace: `--d 1024` is the `B=2, S=77, H=16` shape and `--d 256` is `B=1, S=8,
H=8`. A full two-shape block row therefore needs two runs, which is a property of the task, not a
limitation here.

Reports every region's verdict separately, because *which* region fails is the whole point of
per-group difftest -- a bare pass/fail throws away the only thing the run is for.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

#: `D` -> the rest of that `block_v0` binding, for the message only. Kept here so a reader of the
#: output can tell which shape a verdict belongs to without going to `reference/block.py`.
BINDINGS = {1024: "B=2, S=77, H=16 (head_dim 64)", 256: "B=1, S=8, H=8 (head_dim 32)"}


def pin_divisor(run_dir: Path, d: int) -> tuple[bool, str]:
    """Declare `assume: ["D == d"]` and set the mean divisor to `d`. Idempotent."""
    path = run_dir / "kernels" / "norm.pkir.yaml"
    if not path.is_file():
        return False, f"{path} not found: is this an attention_block workspace?"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))

    predicate = f"D == {d}"
    assume = list(doc.get("assume") or [])
    # Drop any existing `D == <n>` so re-running with a different --d is not a contradiction.
    assume = [a for a in assume if not str(a).replace(" ", "").startswith("D==")]
    doc["assume"] = [predicate, *assume]

    # The mean is the third top-level step; it is the one whose operand is the placeholder divisor.
    try:
        step = doc["body"][2]["elementwise"]
    except (KeyError, IndexError, TypeError):
        return False, "body[2].elementwise not found: the scaffold's shape has changed, not pinning"
    before = step.get("operand")
    step["operand"] = float(d)

    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return True, f"assume += {predicate!r}; body[2].elementwise.operand {before} -> {float(d)}"


def check(run_dir: Path, upto: str) -> tuple[int, dict]:
    """Run `nomad check` in a fresh process and return `(exit_code, latest.json)`."""
    proc = subprocess.run(
        [sys.executable, "-m", "nomad.harness.cli", "check", str(run_dir), "--upto", upto],
        capture_output=True,
        text=True,
    )
    sys.stderr.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    report = run_dir / "diagnostics" / "latest.json"
    data = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
    return proc.returncode, data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="an `init attention_block` workspace")
    parser.add_argument("--d", type=int, default=1024, choices=sorted(BINDINGS), help="which D")
    parser.add_argument("--upto", default="G4", help="deepest gate to run (default G4)")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    ok, note = pin_divisor(run_dir, args.d)
    print(f"# pin D == {args.d} [{BINDINGS[args.d]}]: {note}")
    if not ok:
        return 1

    code, data = check(run_dir, args.upto)
    print(f"\n# nomad check --upto {args.upto}: exit {code}, {data.get('verdict')} at {data.get('gate')}")

    emitted = sorted(
        p.name for p in (run_dir / "lowered").glob("*.cu") if not p.name.endswith(".ptx.cu")
    )
    print(f"# regions emitting CUDA ({len(emitted)}): {' '.join(emitted) or 'none'}")

    diags = data.get("diagnostics") or []
    if not diags:
        print("# no diagnostics: every region passed this gate")
    else:
        print(f"\n# {len(diags)} diagnostic(s), per region:")
        for d in diags:
            print(f"  {d.get('code'):<12} {(d.get('message') or '')[:160]}")

    # The per-region difftest numbers, which the diagnostics summarise but do not carry in full.
    difftest = (data.get("metrics") or {}).get("difftest") or {}
    if difftest:
        print("\n# G4 per region and binding:")
        for group, rows in sorted(difftest.items()):
            for row in rows:
                verdict = "ok" if row.get("ok") else "FAIL"
                detail = (
                    f"{row['mismatched']}/{row['numel']} differ, max_abs_err {row['max_abs_err']}"
                    if row.get("error") is None
                    else str(row["error"])[:90]
                )
                print(
                    f"  {group:<7} {row.get('shape','?'):<18} {verdict:<4} {detail}"
                    f"  [atol={row.get('atol')} rtol={row.get('rtol')}]"
                )
    oracle = (data.get("metrics") or {}).get("oracle")
    print(f"\n# oracle: {oracle if oracle else 'ABSENT (pre-fix reject path, or G4 did not run)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
