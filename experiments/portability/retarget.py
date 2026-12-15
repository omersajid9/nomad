"""Experiment 3: retarget an admitted `sm86` workspace by swapping only `devicespec.yaml`.

The headline the proposal wants is **files changed = 1, PKIR edits = 0**. This runner measures both
instead of asserting them:

  * every agent-visible file (`plan.yaml`, `kernels/*.pkir.yaml`) and `devicespec.yaml` is hashed
    before and after the swap, so `files_changed` is counted, not claimed;
  * `pkir_edits` counts PKIR files whose bytes changed, so a retarget that needs the agent to
    touch a region cannot be reported as free.

Two arms, because the answer depends on how the admitted workspace spelled its placement:

  arm A `as-scaffolded`  `placement:` is keyed by the source device name (`sm86`), which is what
                         `nomad scaffold` emits for a v0.1 document. Retargeting then needs the key
                         re-written, and the runner applies that minimal edit and *counts* it. A
                         subject that already uses `default` is re-keyed *onto* the device name
                         first, so the arm keeps measuring the device-named spelling rather than
                         silently duplicating arm B.
  arm B `default-placement`  `placement:` uses the reserved `default` key
                         (docs/portability-contract.md §3), prepared once on `sm86` and re-admitted
                         there before the swap. If `default` is supported, this arm is the one that
                         can reach PKIR edits = 0.

Every gate is run in its own fresh process via `nomad check --upto Gn`, so the table shows where a
retarget stops rather than only the first failure. Nothing is hardcoded about the target: the
device spec is discovered with `load_device(name)`, and when it is absent the runner emits an
explicit `unavailable` row naming the missing file instead of a placeholder number.

Two *subjects*, because "one file changed" is a much weaker claim about a single GEMM than about a
fused region:

  `--task qkv_proj`  the plain tiled GEMM of `examples/qkv_proj.pkir.yaml`, scaffolded by
                     `nomad init` as a one-group `single` plan.
  `--task norm_qkv`  the FUSED RMSNorm -> QKV region of `examples/norm_qkv.pkir.yaml`, as a
                     one-group `norm_gemm` plan. The scaffold cannot be the subject here: the
                     `norm_qkv` graph states its normalized axis symbolically, so a scaffolded
                     region is left unpinned and stops at G3 on the *source* device (see
                     `harness/templates.py:_norm_gemm_doc`), and a retarget needs an admitted
                     baseline to start from. The worked region is copied in instead.

A repair the runner applies is not assumed to be source-compatible. After every repair the arm
re-runs the *source* device's baseline gate and records it as a `source-recheck` phase: a PKIR edit
that un-admits sm86 is a fork of the region, not a retarget of it, and the table has to be able to
say so.

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    uv run python experiments/portability/retarget.py --to trn2 --out results/portability
    uv run python experiments/portability/retarget.py --to trn2 --task norm_qkv   # the fused arm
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
    report_path = run_dir / "diagnostics" / "latest.json"
    before_mtime = report_path.stat().st_mtime_ns if report_path.is_file() else None
    proc = subprocess.run(
        [sys.executable, "-m", "nomad.harness.cli", "check", str(run_dir), "--upto", gate],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        env=env,
        check=False,
    )
    stderr = (proc.stderr or "").strip().splitlines()
    # `check` exits 2 for a post-G2 `L-*`, which agent-contract §6 charges to the harness rather
    # than to the agent -- and it still writes a full report. That is a *measurement* (it names the
    # backend gap), not a crash, so the report is read whenever this run actually rewrote it. Only
    # an exit that left the previous gate's report in place is reported with no codes at all.
    fresh = report_path.is_file() and report_path.stat().st_mtime_ns != before_mtime
    if not fresh:
        return GateResult(
            gate,
            proc.returncode,
            "harness-error",
            (),
            (stderr[-1] if stderr else f"exit {proc.returncode}, no new report")[:300],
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
    """`admitted` / `rejected` / `undecided` / `harness_error`, from the exit code and the codes.

    `harness_error` is `check`'s exit 2: the region passed G1 and G2 and the *backend* still
    refused it, which agent-contract §6 charges to us. It is a rejection of the retarget either
    way, so `summarize` counts it as one -- but it must not be reported as the region's fault, and
    the codes carried with it name which backend gap it is.
    """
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


def rewrite_register_to_scratch(run_dir: Path) -> list[str]:
    """Re-place every non-accumulator `register`-role buffer into `scratch`. Returns edited files.

    This is the re-placement a device whose `register` role holds only *scalars* forces: trn2
    declares `memory_tiers.register.capacity_bytes: 256` precisely because its 64 engine-sequencer
    registers hold loop bounds and predicates, never tiles. A region that stages f32 tiles in the
    `register` role therefore cannot be admitted there at any tile size, and the only re-placement
    the role set offers is `scratch`.

    It is applied as a *counted repair*, never as a free one, and the arm re-checks the source
    device afterwards: whether the source backend's template still accepts the region is a measured
    fact, not an assumption (`tiled_gemm`/`fused_norm_gemm` do constrain some operand tiers).
    """
    edited: list[str] = []
    for path in sorted((run_dir / "kernels").glob("*.pkir.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        buffers = doc.get("buffers") or {}
        accumulators = _matmul_accumulators(doc.get("body"))
        changed = False
        for name, buffer in buffers.items():
            if buffer.get("tier") == "register" and name not in accumulators:
                buffer["tier"] = "scratch"
                changed = True
        if changed:
            path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
            edited.append(f"kernels/{path.name}")
    return edited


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
# Tried in order; a repair that matches the codes but finds no field to edit is recorded as such
# and the next candidate is tried, so one arm can report "this rejection is not a re-keying problem"
# and still measure the repair that does apply.
REPAIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("placement-rekey", ("S-PLACEMENT",)),
    ("tier-roles", ("S-CAPACITY", "S-CAPABILITY")),
    ("register-to-scratch", ("S-CAPACITY",)),
)

REPAIR_FNS = {
    "tier-roles": rewrite_tier_roles,
    "register-to-scratch": rewrite_register_to_scratch,
}


def fuse_norm_gemm(run_dir: Path) -> None:
    """Turn a freshly-initialized `norm_qkv` workspace into a one-group fused `norm_gemm` plan.

    `init_run(..., start="unfused")` gives one `single` group per op, so the fused region is not
    the subject of the run until the plan says `pattern: norm_gemm`. The worked region of
    `examples/norm_qkv.pkir.yaml` is copied in as that group's kernel -- see the module docstring
    for why the scaffold cannot stand in for it.
    """
    plan_path = run_dir / "plan.yaml"
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    plan["groups"] = [
        {
            "id": "norm_qkv",
            "pattern": "norm_gemm",
            "ops": ["norm", "qkv"],
            "pkir": "kernels/norm_qkv.pkir.yaml",
        }
    ]
    plan_path.write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    for name in ("norm", "qkv"):
        (run_dir / "kernels" / f"{name}.pkir.yaml").unlink(missing_ok=True)
    shutil.copy2(
        REPO_ROOT / "examples" / "norm_qkv.pkir.yaml", run_dir / "kernels" / "norm_qkv.pkir.yaml"
    )


def build_baseline(run_dir: Path, task: str, baseline_gate: str) -> GateResult:
    from nomad.harness.workspace import init_run

    init_run(task, run_dir, start="unfused")
    if task == "norm_qkv":
        fuse_norm_gemm(run_dir)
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
    if arm == "as-scaffolded":
        # A subject written portably (the fused region) is re-keyed ONTO the device name, so this
        # arm measures the device-named spelling for every subject instead of collapsing onto
        # arm B whenever the region already uses `default`.
        prepare_edits += rekey_placement(run_dir, from_device, {"default"})
        if prepare_edits:
            prepared.append(f"placement -> `{from_device}` (the device-named spelling)")
    if arm in {"default-placement", "portable"}:
        edited = rekey_placement(run_dir, "default", {from_device})
        prepare_edits += edited
        prepared.append("placement -> `default`" + ("" if edited else " (already)"))
    if arm == "portable":
        edited = rewrite_tier_roles(run_dir)
        prepare_edits += edited
        prepared.append("buffer tiers -> portable role names" + ("" if edited else " (already)"))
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
    applied: list[str] = []  # repairs that actually rewrote a field, in order
    tried: set[str] = set()  # every repair considered, so a no-op is never retried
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
                if name not in tried and any(trigger in codes for trigger in triggers)
            ),
            None,
        )
        if repair is None:
            break
        tried.add(repair)
        if repair == "placement-rekey":
            edited = rekey_placement(run_dir, to_device, {from_device, "default"})
        else:
            edited = REPAIR_FNS[repair](run_dir)
        after = diff_tracked(before, tracked_files(run_dir))
        fix_base = {
            **base,
            "files_changed": len(after),
            "files_changed_list": ";".join(after),
            "pkir_edits": sum(1 for name in after if name.startswith("kernels/")),
            "plan_edits": sum(1 for name in after if name == "plan.yaml"),
        }
        if not edited:
            # The repair matched the codes but found no field to rewrite. Record that and try the
            # next candidate: "this rejection is not a re-keying problem" is itself a measurement,
            # and the repair that does apply still has to be measured.
            rows.append(
                {
                    **fix_base,
                    "phase": f"retarget-after-{'+'.join([*applied, repair])}",
                    "gate": "",
                    "verdict": "",
                    "codes": "",
                    "exit": "",
                    "status": "skipped",
                    "reason": f"{codes} asks for the {repair!r} repair but no PKIR field matched, "
                    "so no minimal edit exists; this rejection is not a re-keying problem",
                }
            )
            continue
        applied.append(repair)
        phase = f"retarget-after-{'+'.join(applied)}"
        phase_rows = gate_sweep(run_dir, gates, {**fix_base, "phase": phase})
        rows.extend(phase_rows)
        # A repair is only a retarget if the source device still admits the region. Measure it.
        rows.append(source_recheck(run_dir, from_device, baseline_gate, fix_base, phase))
    return rows


def source_recheck(
    run_dir: Path,
    from_device: str,
    baseline_gate: str,
    fix_base: dict[str, Any],
    phase: str,
) -> dict[str, Any]:
    """Re-admit the repaired region on the SOURCE device, then restore the target DeviceSpec.

    A repair that only the target accepts is a second version of the region, not a retarget of the
    first, and `files_changed = 2` would read as if one workspace served both devices. The only
    way to know is to swap the source spec back in and run its baseline gate.
    """
    from nomad.devicespec.spec import load_device

    spec_path = run_dir / "devicespec.yaml"
    target_text = spec_path.read_text(encoding="utf-8")
    source = load_device(from_device).model_dump(by_alias=True, exclude_none=True)
    spec_path.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")
    refresh_hashes(run_dir)
    result = run_gate(run_dir, baseline_gate)
    spec_path.write_text(target_text, encoding="utf-8")
    refresh_hashes(run_dir)
    status = status_of(result)
    return {
        **fix_base,
        "phase": f"source-recheck-after-{phase.removeprefix('retarget-after-')}",
        "gate": baseline_gate,
        "verdict": result.verdict,
        "codes": "|".join(result.codes),
        "exit": result.exit_code,
        "status": status,
        "reason": result.reason
        or (
            f"the repaired region is still admitted on {from_device}: one workspace serves both "
            "devices"
            if status == "admitted"
            else f"the repaired region is NO LONGER admitted on {from_device}, so this is a fork "
            "of the region rather than a retarget of it"
        ),
    }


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
    parser.add_argument(
        "--task", default="qkv_proj", choices=["qkv_proj", "norm_qkv", "attention_block"]
    )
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
    # One file per subject. `qkv_proj` keeps the original names because `docs/results-tables.md` §6
    # and `report/check_numbers.py` read them; a second subject must not land in the same table, or
    # a lookup by (arm, phase) would silently answer about whichever region came first.
    stem = "retarget" if args.task == "qkv_proj" else f"retarget_{args.task}"
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{stem}.csv").write_text(text, encoding="utf-8")
        (out_dir / f"{stem}_summary.csv").write_text(summary_text, encoding="utf-8")
        print(f"# wrote {out_dir / f'{stem}.csv'} and {stem}_summary.csv", file=sys.stderr)
    print(f"# {stem}.csv")
    print(text, end="")
    if summary:
        print(f"\n# {stem}_summary.csv")
        print(summary_text, end="")
    print(f"# workspaces: {workdir}")
    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0 if any(row["status"] == "admitted" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
