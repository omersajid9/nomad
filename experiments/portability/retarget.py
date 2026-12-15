"""Experiment 3: retarget an admitted `sm86` workspace by swapping only `devicespec.yaml`.

The headline the proposal wants is **files changed = 1, PKIR edits = 0**. This runner measures both
instead of asserting them:

  * every agent-visible file (`plan.yaml`, `kernels/*.pkir.yaml`) and `devicespec.yaml` is hashed
    before and after the swap, so `files_changed` is counted, not claimed;
  * `pkir_edits` counts PKIR files whose bytes changed, so a retarget that needs the agent to
    touch a region cannot be reported as free.

Two arms, because the answer depends on how the admitted workspace spelled its placement:

  arm A `as-scaffolded`  `placement:` is keyed by the source device name (`sm86`), which is what
                         `nomad scaffold` emits today. Retargeting then needs the key re-written,
                         and the runner applies that minimal edit and *counts* it.
  arm B `default-placement`  `placement:` uses the reserved `default` key
                         (docs/portability-contract.md §3), prepared once on `sm86` and re-admitted
                         there before the swap. If `default` is supported, this arm is the one that
                         can reach PKIR edits = 0.

Every gate is run in its own fresh process via `nomad check --upto Gn`, so the table shows where a
retarget stops rather than only the first failure. Nothing is hardcoded about the target: the
device spec is discovered with `load_device(name)`, and when it is absent the runner emits an
explicit `unavailable` row naming the missing file instead of a placeholder number.

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    uv run python experiments/portability/retarget.py --to trn2 --out results/portability
    uv run python experiments/portability/retarget.py --to sm86   # self-test: a no-op retarget
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

FIELDS = [
    "arm",
    "from_device",
    "to_device",
    "phase",
    "gate",
    "verdict",
    "codes",
    "exit",
    "status",
    "files_changed",
    "files_changed_list",
    "pkir_edits",
    "plan_edits",
    "reason",
    "workspace",
]

SUMMARY_FIELDS = [
    "arm",
    "from_device",
    "to_device",
    "phase",
    "files_changed",
    "files_changed_list",
    "pkir_edits",
    "deepest_admitted_gate",
    "first_rejecting_gate",
    "first_rejecting_codes",
    "undecided_gates",
    "reason",
]


# Files the agent owns or reads that count towards "retarget cost". Harness bookkeeping
# (run.json, log.jsonl, diagnostics/, snapshots/, lowered/) is excluded: it changes on every check.
def tracked_files(run_dir: Path) -> dict[str, str]:
    tracked: dict[str, str] = {}
    for name in ("devicespec.yaml", "plan.yaml", "task.yaml", "graph.yaml", "catalog.yaml"):
        path = run_dir / name
        if path.is_file():
            tracked[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted((run_dir / "kernels").glob("*.pkir.yaml")):
        tracked[f"kernels/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return tracked


def diff_tracked(before: dict[str, str], after: dict[str, str]) -> list[str]:
    names = sorted(set(before) | set(after))
    return [name for name in names if before.get(name) != after.get(name)]


@dataclass
class GateResult:
    gate: str
    exit_code: int
    verdict: str
    codes: tuple[str, ...]
    reason: str


def run_gate(run_dir: Path, gate: str, *, timeout: int = 1800) -> GateResult:
    env = dict(os.environ)
    env.setdefault("TMPDIR", str(REPO_ROOT / "tmp"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "nomad.harness.cli", "check", str(run_dir), "--upto", gate],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        env=env,
        check=False,
    )
    report_path = run_dir / "diagnostics" / "latest.json"
    stderr = (proc.stderr or "").strip().splitlines()
    if proc.returncode == 2 or not report_path.is_file():
        return GateResult(
            gate,
            proc.returncode,
            "harness-error",
            (),
            (stderr[-1] if stderr else f"exit {proc.returncode}")[:300],
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    diags = report.get("diagnostics") or []
    return GateResult(
        gate,
        proc.returncode,
        str(report.get("verdict") or ""),
        tuple(str(diag.get("code", "")) for diag in diags),
        (str(diags[0].get("message", "")) if diags else "")[:300],
    )


def status_of(result: GateResult) -> str:
    if result.exit_code == 0:
        return "admitted"
    if result.exit_code == 2:
        return "harness_error"
    if result.codes and all(
        code.endswith("-UNAVAILABLE") or code == "L-TOOLCHAIN" for code in result.codes
    ):
        return "undecided"
    return "rejected"


def load_target_spec(name: str, path: str | None) -> tuple[dict[str, Any] | None, str]:
    """Discover the target DeviceSpec. Absent spec -> an explicit unavailable reason."""
    if path:
        source = Path(path)
        if not source.is_file():
            return None, f"--device-spec {path} not found"
        return yaml.safe_load(source.read_text(encoding="utf-8")), ""
    try:
        from nomad.devicespec.spec import DEFAULT_DEVICES_DIR, load_device

        spec = load_device(name)
    except FileNotFoundError:
        from nomad.devicespec.spec import DEFAULT_DEVICES_DIR

        return None, (
            f"{DEFAULT_DEVICES_DIR / (name + '.yaml')} does not exist in this checkout: the "
            f"{name} DeviceSpec has not landed yet. Re-run this script unchanged once it does; "
            "nothing here hardcodes the target."
        )
    except Exception as exc:
        return None, f"cannot load device {name!r}: {type(exc).__name__}: {exc}"[:300]
    _ = DEFAULT_DEVICES_DIR
    return spec.model_dump(by_alias=True, exclude_none=True), ""


def refresh_hashes(run_dir: Path) -> None:
    """Re-pin the harness-owned read-only hashes after a harness-side file swap."""
    from nomad.harness.workspace import hash_readonly, read_state, write_state

    state = read_state(run_dir)
    state["hashes"] = hash_readonly(run_dir, state.get("mode", "graph"))
    write_state(run_dir, state)


def rekey_placement(run_dir: Path, to_key: str, from_keys: set[str]) -> list[str]:
    """Rewrite `placement.<from>` to `placement.<to>` in every PKIR file. Returns edited files."""
    edited: list[str] = []
    for path in sorted((run_dir / "kernels").glob("*.pkir.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        placement = doc.get("placement") or {}
        present = set(placement) & from_keys
        if not present or to_key in placement:
            continue
        for key in present:
            placement[to_key] = placement.pop(key)
        doc["placement"] = placement
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        edited.append(f"kernels/{path.name}")
    return edited


def _matmul_accumulators(body: Any) -> set[str]:
    """Buffer names used as a `matmul.acc`, at any nesting depth."""
    found: set[str] = set()
    if isinstance(body, list):
        for step in body:
            found |= _matmul_accumulators(step)
    elif isinstance(body, dict):
        if "matmul" in body and isinstance(body["matmul"], dict):
            acc = body["matmul"].get("acc")
            if isinstance(acc, str):
                found.add(acc)
        if "for" in body and isinstance(body["for"], dict):
            found |= _matmul_accumulators(body["for"].get("body"))
    return found


def rewrite_tier_roles(run_dir: Path) -> list[str]:
    """Replace physical tier names in `buffers[*].tier` with portable role names.

    docs/portability-contract.md §2 closes the role set to `global | scratch | accumulator |
    register` and makes `resolve_tier` try the physical name first, then the role. A PKIR document
    that names roles is therefore device-neutral. The mapping applied here is the one the contract
    fixes for sm86: `shared` -> `scratch`, and a register-tier buffer -> `accumulator` when a
    `matmul` names it as its accumulator, `register` otherwise.
    """
    mapping = {"shared": "scratch", "global": "global"}
    edited: list[str] = []
    for path in sorted((run_dir / "kernels").glob("*.pkir.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        buffers = doc.get("buffers") or {}
        accumulators = _matmul_accumulators(doc.get("body"))
        changed = False
        for name, buffer in buffers.items():
            tier = buffer.get("tier")
            want = "accumulator" if name in accumulators else mapping.get(tier, tier)
            if want != tier:
                buffer["tier"] = want
                changed = True
        if changed:
            path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
            edited.append(f"kernels/{path.name}")
    return edited


# Repairs the runner may apply after a devicespec-only swap is rejected, with the diagnostic code
# that triggers each. Codes are matched as substrings so a renamed/extended code set still works.
REPAIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("placement-rekey", ("S-PLACEMENT",)),
    ("tier-roles", ("S-CAPACITY", "S-CAPABILITY")),
)


def build_baseline(run_dir: Path, task: str, baseline_gate: str) -> GateResult:
    from nomad.harness.workspace import init_run

    init_run(task, run_dir, start="unfused")
    return run_gate(run_dir, baseline_gate)


def gate_sweep(
    run_dir: Path,
    gates: list[str],
    row_base: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for gate in gates:
        result = run_gate(run_dir, gate)
        rows.append(
            {
                **row_base,
                "gate": gate,
                "verdict": result.verdict,
                "codes": "|".join(result.codes),
                "exit": result.exit_code,
                "status": status_of(result),
                "reason": result.reason,
            }
        )
    return rows


def run_arm(
    arm: str,
    *,
    task: str,
    from_device: str,
    to_device: str,
    target_spec: dict[str, Any],
    workdir: Path,
    gates: list[str],
    baseline_gate: str,
) -> list[dict[str, Any]]:
    run_dir = workdir / f"{arm}_{from_device}_to_{to_device}"
    rows: list[dict[str, Any]] = []
    base = {
        "arm": arm,
        "from_device": from_device,
        "to_device": to_device,
        "workspace": str(run_dir.relative_to(REPO_ROOT))
        if run_dir.is_relative_to(REPO_ROOT)
        else str(run_dir),
        "files_changed": "",
        "files_changed_list": "",
        "pkir_edits": "",
        "plan_edits": "",
    }

    baseline = build_baseline(run_dir, task, baseline_gate)
    prepare_edits: list[str] = []
    prepared: list[str] = []
    if arm in {"default-placement", "portable"}:
        prepare_edits += rekey_placement(run_dir, "default", {from_device})
        prepared.append("placement -> `default`")
    if arm == "portable":
        prepare_edits += rewrite_tier_roles(run_dir)
        prepared.append("buffer tiers -> portable role names")
    if prepare_edits:
        baseline = run_gate(run_dir, baseline_gate)
    rows.append(
        {
            **base,
            "phase": f"baseline-{from_device}" + (f" ({'; '.join(prepared)})" if prepared else ""),
            "gate": baseline_gate,
            "verdict": baseline.verdict,
            "codes": "|".join(baseline.codes),
            "exit": baseline.exit_code,
            "status": status_of(baseline),
            "pkir_edits": len(set(prepare_edits)),
            "files_changed": len(set(prepare_edits)),
            "files_changed_list": ";".join(sorted(set(prepare_edits))),
            "reason": baseline.reason
            or (
                "authoring edits, applied and re-admitted on the source device before the swap; "
                "they are not retarget cost"
                if prepare_edits
                else ""
            ),
        }
    )
    if baseline.exit_code != 0:
        rows.append(
            {
                **base,
                "phase": "retarget-devicespec-only",
                "gate": "",
                "verdict": "",
                "codes": "",
                "exit": "",
                "status": "skipped",
                "reason": f"the {from_device} baseline for this arm was not admitted "
                f"({baseline.verdict} at {baseline.gate}: {'|'.join(baseline.codes)}), so there is "
                "nothing to retarget",
            }
        )
        return rows

    # ---- the retarget itself: write the new DeviceSpec and nothing else ----------------------
    before = tracked_files(run_dir)
    (run_dir / "devicespec.yaml").write_text(
        yaml.safe_dump(target_spec, sort_keys=False), encoding="utf-8"
    )
    refresh_hashes(run_dir)
    changed = diff_tracked(before, tracked_files(run_dir))
    swap_base = {
        **base,
        "files_changed": len(changed),
        "files_changed_list": ";".join(changed),
        "pkir_edits": sum(1 for name in changed if name.startswith("kernels/")),
        "plan_edits": sum(1 for name in changed if name == "plan.yaml"),
    }
    swap_rows = gate_sweep(run_dir, gates, {**swap_base, "phase": "retarget-devicespec-only"})
    rows.extend(swap_rows)

    # ---- repair loop: apply the minimal PKIR edit each rejection calls for, and count it -------
    applied: list[str] = []
    phase_rows = swap_rows
    for _ in range(len(REPAIRS)):
        bad = next((row for row in phase_rows if row["status"] == "rejected"), None)
        if bad is None:
            break
        codes = str(bad["codes"])
        repair = next(
            (
                name
                for name, triggers in REPAIRS
                if name not in applied and any(trigger in codes for trigger in triggers)
            ),
            None,
        )
        if repair is None:
            break
        if repair == "placement-rekey":
            edited = rekey_placement(run_dir, to_device, {from_device, "default"})
        else:
            edited = rewrite_tier_roles(run_dir)
        applied.append(repair)
        after = diff_tracked(before, tracked_files(run_dir))
        fix_base = {
            **base,
            "files_changed": len(after),
            "files_changed_list": ";".join(after),
            "pkir_edits": sum(1 for name in after if name.startswith("kernels/")),
            "plan_edits": sum(1 for name in after if name == "plan.yaml"),
        }
        phase = f"retarget-after-{'+'.join(applied)}"
        if not edited:
            rows.append(
                {
                    **fix_base,
                    "phase": phase,
                    "gate": "",
                    "verdict": "",
                    "codes": "",
                    "exit": "",
                    "status": "skipped",
                    "reason": f"{codes} asks for the {repair!r} repair but no PKIR field matched, "
                    "so no minimal edit exists; this rejection is not a re-keying problem",
                }
            )
            break
        phase_rows = gate_sweep(run_dir, gates, {**fix_base, "phase": phase})
        rows.extend(phase_rows)
    return rows


def summarize(rows: list[dict[str, Any]], gates: list[str]) -> list[dict[str, Any]]:
    """One line per (arm, phase): the retarget cost and how deep the gates got."""
    out: list[dict[str, Any]] = []
    seen: list[tuple[str, str]] = []
    for row in rows:
        key = (row["arm"], row["phase"])
        if key in seen:
            continue
        seen.append(key)
        same = [r for r in rows if (r["arm"], r["phase"]) == key]
        admitted = [r["gate"] for r in same if r["status"] == "admitted" and r["gate"]]
        rejected = [r for r in same if r["status"] in {"rejected", "harness_error"}]
        undecided = [r for r in same if r["status"] == "undecided"]
        out.append(
            {
                "arm": row["arm"],
                "from_device": row["from_device"],
                "to_device": row["to_device"],
                "phase": row["phase"],
                "files_changed": row["files_changed"],
                "files_changed_list": row["files_changed_list"],
                "pkir_edits": row["pkir_edits"],
                "deepest_admitted_gate": max(admitted, key=gates.index) if admitted else "",
                "first_rejecting_gate": rejected[0]["gate"] if rejected else "",
                "first_rejecting_codes": rejected[0]["codes"] if rejected else "",
                "undecided_gates": "|".join(r["gate"] for r in undecided),
                "reason": (rejected[0]["reason"] if rejected else same[0]["reason"]),
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", default="qkv_proj", choices=["qkv_proj", "attention_block"])
    parser.add_argument("--from-device", default="sm86")
    parser.add_argument("--to", dest="to_device", default="trn2")
    parser.add_argument("--device-spec", default=None, help="explicit target DeviceSpec YAML path")
    parser.add_argument(
        "--gates",
        default="G0,G1,G2,G3",
        help="gates to sweep after the swap, each in a fresh process (default: G0..G3, the gates "
        "that need no device in the loop)",
    )
    parser.add_argument(
        "--baseline-gate",
        default="G3",
        help="gate the source-device workspace must be admitted at before retargeting",
    )
    parser.add_argument(
        "--arm",
        action="append",
        default=None,
        choices=["as-scaffolded", "default-placement", "portable"],
        help="default: all three",
    )
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--out", default=None, help="directory for retarget.csv")
    parser.add_argument("--keep", action="store_true", help="keep the run workspaces")
    args = parser.parse_args(argv)

    gates = [gate.strip() for gate in args.gates.split(",") if gate.strip()]
    arms = args.arm or ["as-scaffolded", "default-placement", "portable"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    workdir = (
        Path(args.workdir)
        if args.workdir
        else (REPO_ROOT / "results" / "portability" / f"ws-{stamp}")
    )
    workdir.mkdir(parents=True, exist_ok=True)

    target_spec, reason = load_target_spec(args.to_device, args.device_spec)
    rows: list[dict[str, Any]] = []
    if target_spec is None:
        rows.append(
            {
                "arm": "n/a",
                "from_device": args.from_device,
                "to_device": args.to_device,
                "phase": "retarget-devicespec-only",
                "gate": "",
                "verdict": "",
                "codes": "",
                "exit": "",
                "status": "unavailable",
                "files_changed": "",
                "files_changed_list": "",
                "pkir_edits": "",
                "plan_edits": "",
                "reason": reason,
                "workspace": "",
            }
        )
        print(f"target DeviceSpec unavailable: {reason}", file=sys.stderr)
    else:
        for arm in arms:
            arm_rows = run_arm(
                arm,
                task=args.task,
                from_device=args.from_device,
                to_device=args.to_device,
                target_spec=target_spec,
                workdir=workdir,
                gates=gates,
                baseline_gate=args.baseline_gate,
            )
            rows.extend(arm_rows)
            for row in arm_rows:
                print(
                    f"[{arm}] {row['phase']:42s} {row['gate'] or '-':>3s} "
                    f"{row['status']:12s} files={row['files_changed']} "
                    f"pkir={row['pkir_edits']} {row['codes']}",
                    file=sys.stderr,
                )

    def to_csv(payload: list[dict[str, Any]], fields: list[str]) -> str:
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(payload)
        return buffer.getvalue()

    text = to_csv(rows, FIELDS)
    summary = summarize(rows, gates) if target_spec is not None else []
    summary_text = to_csv(summary, SUMMARY_FIELDS)
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "retarget.csv").write_text(text, encoding="utf-8")
        (out_dir / "retarget_summary.csv").write_text(summary_text, encoding="utf-8")
        print(f"# wrote {out_dir / 'retarget.csv'} and retarget_summary.csv", file=sys.stderr)
    print("# retarget.csv")
    print(text, end="")
    if summary:
        print("\n# retarget_summary.csv")
        print(summary_text, end="")
    print(f"# workspaces: {workdir}")
    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0 if any(row["status"] == "admitted" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
