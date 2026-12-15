"""Experiment 2, the gate study: inject bugs into the QKV PKIR region and record what catches them.

Each mutant is one edit to the scaffolded `kernels/qkv_proj.pkir.yaml`, the file the agent owns.
Every mutant gets two measurements, each in fresh processes so a CUDA fault cannot leak into the
next one:

  full        `nomad check --upto G5` with every gate: the first gate that rejects, and its code.
  tests-only  the same edit with G1 static and G2 verify skipped (`gates: tests-only`), repeated
              `--repeats` times because a race need not show on every run. Only the template (G3)
              and the differential test (G4) can catch the bug here.

`baseline`, `stride-unpadded` and `stages-4` are controls: correct kernels that should be admitted.

The proposal also planned a Compute Sanitizer column. It is omitted: on our RTX 3070 under WSL2,
compute-sanitizer cannot attach without the Windows WDDM debugger interface.

    uv run python experiments/bug_injection/mutants.py
    uv run python experiments/bug_injection/mutants.py --only drop-pad-both --repeats 1

Results go to results/bug_injection/<timestamp>/: mutants.csv, meta.json and one run workspace per
mutant and mode. Rows are written as they finish, so an interrupted study keeps what it measured.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from nomad.harness.workspace import hash_readonly, init_run, read_state, write_state

GATE_NUMBER = {
    "parse": "G0",
    "static": "G1",
    "verify": "G2",
    "lower": "G3",
    "difftest": "G4",
    "timing": "G5",
}
TIMEOUT_S = 1200  # one check: a first build of a new kernel takes about a minute

Doc = dict[str, Any]


def _loop(doc: Doc) -> list[Doc]:
    """The K-loop body: [x copy into A, w copy into B, matmul]."""
    return doc["body"][1]["for"]["body"]


def _drop(step: Doc, key: str) -> None:
    del step[key]  # a KeyError means the scaffold changed: better than a silent no-op mutant


def _drop_pad_both(doc: Doc) -> None:
    for step in _loop(doc)[:2]:
        _drop(step["copy"], "pad")


def _stride_unpadded(doc: Doc) -> None:
    for name in ("A", "B"):
        doc["buffers"][name]["stride"] = ["tile.k", 1]


def _stages_4(doc: Doc) -> None:
    for name in ("A", "B"):
        doc["buffers"][name]["stages"] = 4


def _skip_last_k_tile(doc: Doc) -> None:
    doc["body"][1]["for"]["trips"] = "ceil_div(K, tile.k) - 1"


def _x_slice_shifted(doc: Doc) -> None:
    rows = "bm*tile.m + 1 : bm*tile.m + tile.m + 1"
    _loop(doc)[0]["copy"]["src"] = f"x[{rows}, kt*tile.k : kt*tile.k + tile.k]"


@dataclass(frozen=True)
class Mutant:
    name: str
    kind: str
    bug: str
    apply: Callable[[Doc], None]


MUTANTS = [
    Mutant("baseline", "control", "unmodified template", lambda d: None),
    Mutant(
        "stride-unpadded",
        "control",
        "A/B rows unpadded (stride tile.k): still correct, more bank conflicts",
        _stride_unpadded,
    ),
    Mutant(
        "stages-4",
        "control",
        "4 pipeline stages on A and B (58 KiB: needs the dynamic shared-memory opt-in)",
        _stages_4,
    ),
    Mutant(
        "drop-wait-A-free",
        "sync",
        "x copy refills a stage without waiting for A.free",
        lambda d: _drop(_loop(d)[0]["copy"], "wait"),
    ),
    Mutant(
        "drop-matmul-wait",
        "sync",
        "matmul reads A/B without waiting for A.full/B.full",
        lambda d: _drop(_loop(d)[2]["matmul"], "wait"),
    ),
    Mutant(
        "drop-matmul-signal",
        "sync",
        "matmul never releases A.free/B.free",
        lambda d: _drop(_loop(d)[2]["matmul"], "signal"),
    ),
    Mutant(
        "drop-C-full-signal",
        "sync",
        "accumulator copy into C never signals C.full",
        lambda d: _drop(d["body"][2]["copy"], "signal"),
    ),
    Mutant(
        "drop-store-wait",
        "sync",
        "store reads C without waiting for C.full",
        lambda d: _drop(d["body"][3]["copy"], "wait"),
    ),
    Mutant(
        "skip-last-k-tile",
        "loop",
        "K loop runs ceil_div(K, tile.k) - 1 trips",
        _skip_last_k_tile,
    ),
    Mutant(
        "drop-pad-x",
        "bounds",
        "x tile loads past the edges without zero fill",
        lambda d: _drop(_loop(d)[0]["copy"], "pad"),
    ),
    Mutant(
        "drop-pad-both",
        "bounds",
        "x and w tile loads past the edges without zero fill",
        _drop_pad_both,
    ),
    Mutant(
        "drop-mask",
        "bounds",
        "y store writes past the edges",
        lambda d: _drop(d["body"][3]["copy"], "mask"),
    ),
    Mutant("x-slice-shifted", "bounds", "x tile read one row off", _x_slice_shifted),
    Mutant(
        "tile-256",
        "resource",
        "256x256 block tile",
        lambda d: d["tile"].update(m=256, n=256),
    ),
    Mutant(
        "transpose-b-false",
        "structure",
        "matmul treats w as [K, N]",
        lambda d: _loop(d)[2]["matmul"].update(transpose_b=False),
    ),
    Mutant(
        "drop-cast",
        "structure",
        "store writes f32 accumulators into the f16 output",
        lambda d: _drop(d["body"][3]["copy"], "cast"),
    ),
    Mutant("unknown-key", "structure", "misspelled key in tile", lambda d: d["tile"].update(bad=1)),
]


@dataclass(frozen=True)
class Outcome:
    verdict: str  # admitted, rejected, timeout or error
    gate: str  # G0..G5, or "" without a report
    code: str
    message: str
    geomean: float | None = None

    def label(self) -> str:
        if self.verdict == "admitted":
            return f"admitted ({self.gate})"
        return f"{self.gate} {self.code}".strip() or self.verdict


def make_run(path: Path, mutant: Mutant, gates: str) -> Path:
    run = init_run("qkv_proj", path, start="unfused")
    if gates != "full":
        # `nomad init` always writes `gates: full`. The study plays the harness here: it edits
        # task.yaml and re-records the read-only hashes that `nomad check` verifies.
        task_path = run / "task.yaml"
        task = yaml.safe_load(task_path.read_text(encoding="utf-8"))
        task["gates"] = gates
        task_path.write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
        state = read_state(run)
        state["hashes"] = hash_readonly(run, state["mode"])
        write_state(run, state)
    kernel = run / "kernels" / "qkv_proj.pkir.yaml"
    doc = yaml.safe_load(kernel.read_text(encoding="utf-8"))
    mutant.apply(doc)
    kernel.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return run


def check(run: Path, upto: str) -> Outcome:
    """One `nomad check` in its own process; a CUDA fault cannot poison the next check."""
    cmd = [sys.executable, "-m", "nomad.harness", "check", str(run), "--upto", upto]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return Outcome("timeout", "", "", f"no result after {TIMEOUT_S} s")
    if proc.returncode not in (0, 1):
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        return Outcome("error", "", "", lines[-1] if lines else f"exit {proc.returncode}")
    report = json.loads((run / "diagnostics" / "latest.json").read_text(encoding="utf-8"))
    first = (report.get("diagnostics") or [{}])[0]
    return Outcome(
        report["verdict"],
        GATE_NUMBER.get(report["gate"], report["gate"]),
        first.get("code", ""),
        first.get("message", ""),
        (report.get("metrics") or {}).get("geomean_speedup"),
    )


FIELDS = [
    "mutant",
    "kind",
    "bug",
    "full",
    "full_message",
    "geomean_speedup",
    "tests_only_caught",
    "tests_only",
    "tests_only_message",
]


def study(mutant: Mutant, root: Path, repeats: int) -> dict[str, Any]:
    full = check(make_run(root / mutant.name / "full", mutant, "full"), "G5")

    run = make_run(root / mutant.name / "tests-only", mutant, "tests-only")
    outcomes: list[Outcome] = []
    for _ in range(repeats):
        outcomes.append(check(run, "G4"))
        if outcomes[-1].gate != "G4":
            break  # G0 and G3 are deterministic; only the kernel run can vary between repeats
    caught = [o for o in outcomes if o.verdict != "admitted"]
    shown = caught[0] if caught else outcomes[0]
    return {
        "mutant": mutant.name,
        "kind": mutant.kind,
        "bug": mutant.bug,
        "full": full.label(),
        "full_message": full.message,
        "geomean_speedup": f"{full.geomean:.3f}" if full.geomean else "",
        "tests_only_caught": f"{len(caught)}/{len(outcomes)}",
        "tests_only": shown.label(),
        "tests_only_message": shown.message,
    }


def write_meta(root: Path, args: argparse.Namespace) -> None:
    import torch

    meta: dict[str, Any] = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "repeats": args.repeats,
        "commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "dirty": bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--", "src"], capture_output=True, text=True
            ).stdout.strip()
        ),
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", action="append", help="run just this mutant (repeatable)")
    parser.add_argument("--repeats", type=int, default=3, help="tests-only checks per mutant")
    parser.add_argument("--out", type=Path, help="output folder (default: a new timestamped one)")
    parser.add_argument("--list", action="store_true", help="print the mutants and exit")
    args = parser.parse_args()

    if args.list:
        for m in MUTANTS:
            print(f"{m.name:20} {m.kind:10} {m.bug}")
        return

    chosen = [m for m in MUTANTS if not args.only or m.name in args.only]
    unknown = set(args.only or []) - {m.name for m in MUTANTS}
    if unknown or not chosen:
        parser.error(f"unknown mutant(s): {', '.join(sorted(unknown))}; see --list")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    root = args.out or Path("results") / "bug_injection" / stamp
    root.mkdir(parents=True, exist_ok=False)
    write_meta(root, args)

    out = root / "mutants.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        print(f"{'mutant':20} {'full gates':24} tests-only (G1/G2 off)")
        for mutant in chosen:
            row = study(mutant, root, args.repeats)
            writer.writerow(row)
            handle.flush()
            tests = f"{row['tests_only']} [{row['tests_only_caught']} caught]"
            print(f"{row['mutant']:20} {row['full']:24} {tests}", flush=True)
    print(f"results: {out}")


if __name__ == "__main__":
    main()
