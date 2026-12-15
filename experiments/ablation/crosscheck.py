"""Post-hoc re-gating: what would the *other* `gates` setting have said about this document?

`agent_ablation.py` records how deep each run's final submission got under the `gates` setting it
ran with. That leaves the experiment-2 question half answered on a host with no GPU: a
`gates: tests-only` run admitted at G3 has never been shown G1 or G2 at all, and G4 — the gate a
KernelBench-style loop would lean on — cannot run here.

This runner closes that gap without a GPU and without spending a token. For every finished agent
run it copies the workspace, flips `task.yaml` to `gates: full`, re-pins the read-only hash set
through the harness's own library call, and runs G0-G2 in fresh processes over the *same* final
document. The result is a measured answer to "did the tests-only loop admit a document the gate
stack rejects", rather than an argument about one.

Nothing is mutated in place: each cross-check lives in `<out>/_crosscheck/<run_id>/`, so the
original run tree stays exactly as the agent left it.

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    uv run python experiments/ablation/crosscheck.py --runs results/ablation --out results/ablation
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from agent_ablation import REPO_ROOT, gate_ladder, ladder_summary, set_gates, submission_sha256

FIELDS = [
    "run_id",
    "cell",
    "mode",
    "gates",
    "start",
    "device",
    "seed",
    "agent_status",
    "document_changed",
    "as_run_deepest_gate_admitted",
    "as_run_first_rejecting_codes",
    "crosscheck_gates",
    "crosscheck_deepest_gate_admitted",
    "crosscheck_first_rejecting_gate",
    "crosscheck_first_rejecting_codes",
    "crosscheck_ladder",
    "delta",
    "reason",
    "workspace",
]


def delta_of(row: dict[str, Any]) -> str:
    """How the two gate settings disagree about the same document, in words."""
    if row["crosscheck_gates"] == "not-applicable":
        return "not-applicable (this run already used the full stack)"
    if row["document_changed"] == "no":
        return "no document to judge: the agent never produced one, so this re-gates the start"
    as_run = row["as_run_deepest_gate_admitted"]
    rejected_at = row["crosscheck_first_rejecting_gate"]
    # An empty `rejected_at` means one of TWO things and they are not interchangeable: nothing
    # rejected the document, or no gate ever ran and we never found out. Distinguish them before
    # the `not rejected_at` branch below, which otherwise reads the second as the first and reports
    # "the full stack also admits it through G2" off a ladder of three harness errors -- an
    # admission claim manufactured from the absence of evidence. That is the one thing the honesty
    # doctrine forbids (absent inputs yield null, never a guess), and it is the failure mode this
    # whole experiment is about. Reproduce by re-gating any `gpu/out/` session: those workspaces
    # carry their original wall-clock state, so the budget guard refuses every probe.
    if row["crosscheck_deepest_gate_admitted"] == "unknown" or "harness_error" in (
        row["crosscheck_ladder"] or ""
    ):
        return "no verdict: the cross-check ladder did not run, so the full stack has not judged it"
    # The cross-check probes G0-G2 only: G1 and G2 are exactly the gates `tests-only` skips, and
    # G3 already ran in the original run. So "deepest = G2, nothing rejecting" is the full stack
    # agreeing as far as it was asked, not a failure to reach G3.
    if not rejected_at:
        if as_run == "G3":
            return "admitted at G3 by tests-only; the full stack also admits it through G2"
        return f"tests-only reached {as_run}; the full stack admits it through G2"
    if as_run == "G3":
        return f"admitted at G3 by tests-only, rejected at {rejected_at} by the full stack"
    return f"tests-only reached {as_run}, the full stack rejects at {rejected_at}"


def crosscheck(record_path: Path, out_root: Path) -> dict[str, Any]:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    row = record.get("row") or {}
    run_dir = record_path.parent
    changed = "yes" if record.get("submission_sha256_after") != row.get("start_sha256") else "no"
    base = {
        **{
            key: row.get(key, "")
            for key in ("run_id", "cell", "mode", "gates", "start", "device", "seed")
        },
        "agent_status": row.get("agent_status", ""),
        "document_changed": changed,
        "as_run_deepest_gate_admitted": row.get("deepest_gate_admitted", ""),
        "as_run_first_rejecting_codes": row.get("first_rejecting_codes", ""),
        "workspace": str(run_dir.relative_to(REPO_ROOT))
        if run_dir.is_relative_to(REPO_ROOT)
        else str(run_dir),
    }
    if row.get("gates") != "tests-only":
        return {
            **base,
            "crosscheck_gates": "not-applicable",
            "crosscheck_deepest_gate_admitted": "",
            "crosscheck_first_rejecting_gate": "",
            "crosscheck_first_rejecting_codes": "",
            "crosscheck_ladder": "",
            "delta": delta_of({**base, "crosscheck_gates": "not-applicable"}),
            "reason": "",
        }
    target = out_root / "_crosscheck" / str(row["run_id"])
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(run_dir, target)
    (target / "record.json").unlink(missing_ok=True)
    set_gates(target, "full")
    ladder = gate_ladder(target, "full", upto="G2")
    summary = ladder_summary(ladder, "full")
    out = {
        **base,
        "crosscheck_gates": "full",
        "crosscheck_deepest_gate_admitted": summary["deepest_gate_admitted"],
        "crosscheck_first_rejecting_gate": summary["first_rejecting_gate"],
        "crosscheck_first_rejecting_codes": summary["first_rejecting_codes"],
        "crosscheck_ladder": summary["gate_ladder"].split(";G3=")[0],
        "reason": next(
            (entry["reason"] for entry in ladder if entry["status"] != "admitted"),
            "",
        ),
        "workspace": str(target.relative_to(REPO_ROOT))
        if target.is_relative_to(REPO_ROOT)
        else str(target),
    }
    out["document_sha256"] = submission_sha256(target)
    out["delta"] = delta_of(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", default="results/ablation", help="root holding the run trees")
    parser.add_argument("--out", default=None, help="directory for ablation_crosscheck.csv")
    args = parser.parse_args(argv)

    runs_root = Path(args.runs)
    records = sorted(
        path
        for path in runs_root.glob("*/record.json")
        if not path.parent.name.startswith(("_", "ws-"))
    )
    rows = [crosscheck(path, runs_root) for path in records]
    for row in rows:
        print(f"[{row['run_id']:44s}] {row['delta']}", file=sys.stderr)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buffer.getvalue()
    out_dir = Path(args.out) if args.out else runs_root
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_crosscheck.csv").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"# wrote {out_dir / 'ablation_crosscheck.csv'} over {len(rows)} run(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
