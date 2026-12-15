"""Experiment 2 (mutant half): run every injected bug in `mutants/` through `nomad check`.

For each mutant and each `gates` configuration the runner

  1. creates a FRESH run workspace with `nomad init`,
  2. checks that the *unmutated* workspace is admitted (agent-contract §9: "each mutant is an
     admitted workspace with one injected bug"),
  3. applies exactly one edit from `mutants/manifest.yaml`,
  4. runs `nomad check` in a FRESH PROCESS (§9 again: a CUDA fault poisons a process, and a stale
     import would hide a `src/` change), and
  5. records the first rejecting gate, its diagnostic codes and the process exit code.

Nothing about the gate stack is hardcoded: gate order comes from `nomad.harness.check.GATES` and
the observed gate comes from the report itself, falling back to the §7 code-prefix convention. A
new code such as `V-DEADLOCK` therefore needs no change here.

Honesty rules this runner enforces (AGENT_RULES §5):

  * A gate that cannot run on this host is reported as `status=undecided` with the reason the
    harness gave (`D-UNAVAILABLE`, `L-TOOLCHAIN`, ...). It is never counted as "caught" and never
    silently dropped, so a table built from this CSV cannot look complete when it is not.
  * `expected_first_gate` is a prediction written before the run; `observed_gate` is what happened.
    The `agreement` column flags every disagreement.

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    uv run python experiments/bug_injection/run_study.py --out results/bug_injection
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mutate import (  # noqa: E402  (local module, path set above)
    DEFAULT_MANIFEST,
    Manifest,
    Mutant,
    MutantError,
    apply_mutant,
    load_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Gate ids in order, and the report's gate *names* (agent-contract §6). The code set is NOT
# hardcoded; only the gate vocabulary is, and that is fixed by the contract.
GATE_NAME_TO_ID = {
    "parse": "G0",
    "static": "G1",
    "verify": "G2",
    "lower": "G3",
    "difftest": "G4",
    "timing": "G5",
}
CODE_PREFIX_TO_ID = {"P": "G0", "S": "G1", "V": "G2", "L": "G3", "D": "G4"}

# agent-contract §9: `gates: tests-only` is "G0, G3, G4, G5: what a KernelBench-style loop sees".
TESTS_ONLY_GATES = ("G0", "G3", "G4", "G5")

FIELDS = [
    "mutant_id",
    "class",
    "named_class",
    "gates",
    "upto",
    "device",
    "target_field",
    "expected_first_gate",
    "expected_code",
    "observed_gate",
    "observed_gate_name",
    "observed_codes",
    "exit_code",
    "status",
    "agreement",
    "reason",
    "baseline_gate",
    "baseline_status",
    "lowered_vs_control",
    "lowered_sha256",
    "workspace",
]


def gate_order() -> list[str]:
    """Ordered gate ids, read from the harness so a new gate shows up automatically."""
    try:
        from nomad.harness.check import GATES

        return list(GATES)
    except Exception:  # pragma: no cover - only if the harness moves GATES
        return ["G0", "G1", "G2", "G3", "G4", "G5"]


def gate_index(gate: str, order: list[str]) -> int:
    return order.index(gate) if gate in order else len(order) + 1


def is_unavailable(code: str) -> bool:
    """A code that means 'this gate could not run here', not 'the submission is wrong'."""
    return code.endswith("-UNAVAILABLE") or code in {"L-TOOLCHAIN"}


@dataclass
class CheckOutcome:
    exit_code: int
    gate_name: str
    gate_id: str
    codes: tuple[str, ...]
    verdict: str
    reason: str

    @property
    def status(self) -> str:
        if self.exit_code == 0:
            return "admitted"
        if self.exit_code == 2 and not self.codes:
            # Exit 2 with no report is a genuine harness refusal (a read-only file changed).
            # Exit 2 WITH diagnostics is agent-contract §6's "a post-G2 lowering failure is charged
            # to the compiler, not the agent" -- the bug was still caught by a gate, so it falls
            # through to the normal classification below.
            return "harness_error"
        if self.exit_code == 3:
            return "budget_exhausted"
        if self.codes and all(is_unavailable(code) for code in self.codes):
            return "undecided"
        if not self.codes:
            return "rejected_without_diagnostics"
        return "caught"


def _python() -> str:
    return sys.executable


def run_check(run_dir: Path, upto: str, *, timeout: int = 1800) -> CheckOutcome:
    """Run `nomad check` in a fresh process and read back `diagnostics/latest.json`.

    The report is REMOVED first, so what is read back cannot be one an earlier probe left behind.
    Existence is not freshness, and in THIS runner that gap is live rather than theoretical: every
    mutant is probed twice in one ``run_dir`` (``run_mutant`` runs the baseline, returns early
    unless it exits 0, then runs the mutant), so at the second probe the report on disk is an
    ADMITTED one carrying no diagnostics. A mutant probe that wrote nothing was therefore read as
    ``verdict: admitted, codes: ()`` and recorded as "the mutant was not caught" -- understating the
    catch rate under ``gates: full`` and inflating the admitted count under ``tests-only``, which is
    the abstract's claim. No committed row has this shape (neither ``mutants.csv`` nor its
    ``on-gpu/`` copy has a row with ``observed_gate`` empty or ``unknown``). It has not fired
    because every committed artifact was produced in one pass over a freshly created workspace,
    which is exactly the condition under which existence and freshness coincide.
    """
    (run_dir / "diagnostics" / "latest.json").unlink(missing_ok=True)
    env = dict(os.environ)
    env.setdefault("TMPDIR", str(REPO_ROOT / "tmp"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [_python(), "-m", "nomad.harness.cli", "check", str(run_dir), "--upto", upto],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        env=env,
        check=False,
    )
    report_path = run_dir / "diagnostics" / "latest.json"
    stderr = (proc.stderr or "").strip().splitlines()
    # The guard below is sound because this function unlinked the report before probing; see the
    # docstring for why existence alone was not enough in this runner specifically.
    # Exit 2 no longer means "the harness refused to run". Since agent-contract §6 landed, a G3
    # rejection under `gates: full` also exits 2 (G1 and G2 passed, so lowering is at fault) and it
    # DOES write a report. Treating that as a harness error loses a real gate catch: `m09` showed up
    # as `harness_error` with "no report written" while its `latest.json` recorded a located
    # `L-TEMPLATE`. So trust the report whenever one exists, whatever the exit code.
    if not report_path.is_file():
        return CheckOutcome(
            exit_code=proc.returncode,
            gate_name="",
            gate_id="",
            codes=(),
            verdict="",
            reason=(stderr[-1] if stderr else f"exit {proc.returncode}, no report written")[:300],
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    codes = tuple(str(diag.get("code", "")) for diag in report.get("diagnostics") or [])
    gate_name = str(report.get("gate") or "")
    gate_id = GATE_NAME_TO_ID.get(gate_name, "")
    if not gate_id and codes:
        gate_id = CODE_PREFIX_TO_ID.get(codes[0].split("-", 1)[0], "")
    messages = [str(diag.get("message", "")) for diag in report.get("diagnostics") or []]
    return CheckOutcome(
        exit_code=proc.returncode,
        gate_name=gate_name,
        gate_id=gate_id or "unknown",
        codes=codes,
        verdict=str(report.get("verdict") or ""),
        reason=(messages[0] if messages else "")[:300],
    )


def set_gates(run_dir: Path, gates: str) -> None:
    """Rewrite `task.yaml`'s `gates` knob and refresh the workspace's read-only hashes.

    `task.yaml` is harness-owned and hash-pinned (agent-contract §2), so changing it is a harness
    operation, not an agent one. The study *is* the harness here, and it goes through the library's
    own `hash_readonly`/`write_state` rather than editing `run.json` by hand.
    """
    from nomad.harness.workspace import hash_readonly, read_state, write_state

    task_path = run_dir / "task.yaml"
    task = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    if task.get("gates") == gates:
        return
    task["gates"] = gates
    task_path.write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
    state = read_state(run_dir)
    state["hashes"] = hash_readonly(run_dir, state.get("mode", "graph"))
    write_state(run_dir, state)


def init_workspace(run_dir: Path, manifest: Manifest, gates: str) -> None:
    from nomad.harness.workspace import init_run

    baseline = manifest.baseline
    init_run(
        baseline.get("task", "qkv_proj"),
        run_dir,
        mode=baseline.get("mode", "graph"),
        start=baseline.get("start", "unfused"),
    )
    set_gates(run_dir, gates)


def device_name(run_dir: Path) -> str:
    try:
        spec = yaml.safe_load((run_dir / "devicespec.yaml").read_text(encoding="utf-8"))
        return str(spec.get("name", ""))
    except OSError:
        return ""


def lowered_digest(run_dir: Path) -> str:
    """sha256 over every generated backend source in `lowered/`, or "" when none was written.

    This is what makes a `D-UNAVAILABLE` row interpretable without a GPU: if a mutant's lowered
    artifact is byte-identical to the control's, then no execution-based gate - G4 difftest, G5
    timing, or any `np.allclose` loop - can possibly distinguish it, on any host.
    """
    root = run_dir / "lowered"
    if not root.is_dir():
        return ""
    digest = hashlib.sha256()
    seen = 0
    for path in sorted(root.iterdir()):
        # .cu / .py are the generated sources; .ptx and .json carry toolchain-dependent bytes.
        if path.suffix not in {".cu", ".py"}:
            continue
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
        seen += 1
    return digest.hexdigest()[:16] if seen else ""


def classify(mutant: Mutant, outcome: CheckOutcome, order: list[str], gates: str) -> str:
    """Compare the prediction in the manifest with what the gate stack actually did."""
    expected_i = gate_index(mutant.expected_first_gate, order)
    observed_i = gate_index(outcome.gate_id, order)
    status = outcome.status
    disabled = set(order) - set(TESTS_ONLY_GATES) if gates == "tests-only" else set()
    if mutant.expected_first_gate in disabled and status != "caught":
        return f"n/a: {mutant.expected_first_gate} is disabled by gates: {gates}"
    if status == "admitted":
        return "MISS: admitted"
    if status in {"harness_error", "budget_exhausted", "rejected_without_diagnostics"}:
        return f"ERROR: {status}"
    if status == "undecided":
        if observed_i <= expected_i:
            # The predicted gate is at or after the gate that could not run: consistent with the
            # prediction, but unverified on this host.
            return "undecided: predicted gate not reachable here"
        return "MISS: survived its predicted gate, later gate unavailable"
    # status == caught
    if outcome.gate_id == mutant.expected_first_gate:
        if mutant.expected_code in outcome.codes:
            return "match"
        return f"gate match, code differs (expected {mutant.expected_code})"
    if observed_i < expected_i:
        return f"caught EARLIER than predicted ({outcome.gate_id} < {mutant.expected_first_gate})"
    return f"caught LATER than predicted ({outcome.gate_id} > {mutant.expected_first_gate})"


def study_row(
    mutant: Mutant,
    gates: str,
    upto: str,
    run_dir: Path,
    baseline: CheckOutcome,
    outcome: CheckOutcome,
    order: list[str],
    control_digest: str = "",
) -> dict[str, Any]:
    digest = lowered_digest(run_dir)
    if not digest:
        lowered_vs_control = "absent"
    elif not control_digest:
        lowered_vs_control = "no-control"
    else:
        lowered_vs_control = "identical" if digest == control_digest else "differs"
    return {
        "mutant_id": mutant.id,
        "class": mutant.cls,
        "named_class": mutant.named_class,
        "gates": gates,
        "upto": upto,
        "device": device_name(run_dir),
        "target_field": f"{Path(mutant.file).name}{mutant.target_field}",
        "expected_first_gate": mutant.expected_first_gate,
        "expected_code": mutant.expected_code,
        "observed_gate": outcome.gate_id,
        "observed_gate_name": outcome.gate_name,
        "observed_codes": "|".join(outcome.codes),
        "exit_code": outcome.exit_code,
        "status": outcome.status,
        "agreement": classify(mutant, outcome, order, gates),
        "reason": outcome.reason,
        "baseline_gate": baseline.gate_id,
        "baseline_status": baseline.status,
        "lowered_vs_control": lowered_vs_control,
        "lowered_sha256": digest,
        "workspace": str(run_dir.relative_to(REPO_ROOT))
        if run_dir.is_relative_to(REPO_ROOT)
        else str(run_dir),
    }


def run_one(
    mutant: Mutant,
    manifest: Manifest,
    gates: str,
    upto: str,
    workdir: Path,
    baseline_upto: str,
    order: list[str],
    control_digest: str = "",
) -> dict[str, Any]:
    run_dir = workdir / f"{gates}_{mutant.id}"
    init_workspace(run_dir, manifest, gates)
    baseline = run_check(run_dir, baseline_upto)
    if baseline.exit_code != 0:
        not_run = CheckOutcome(-1, "", "", (), "", "baseline not admitted; mutant not run")
        row = study_row(mutant, gates, upto, run_dir, baseline, not_run, order, control_digest)
        row["status"] = "baseline_not_admitted"
        row["agreement"] = "ERROR: baseline_not_admitted"
        row["reason"] = baseline.reason or f"baseline exit {baseline.exit_code}"
        return row
    # The baseline check already wrote `lowered/`. Clear it so `lowered_vs_control` reflects what
    # the *mutated* check produced, not what the admitted baseline left behind.
    shutil.rmtree(run_dir / "lowered", ignore_errors=True)
    try:
        _, diff = apply_mutant(run_dir, mutant)
    except MutantError as exc:
        failed = CheckOutcome(-1, "", "", (), "", str(exc))
        row = study_row(mutant, gates, upto, run_dir, baseline, failed, order, control_digest)
        row["status"] = "mutant_not_applied"
        row["agreement"] = "ERROR: mutant_not_applied"
        return row
    (run_dir / "mutant.diff").write_text(diff, encoding="utf-8")
    (run_dir / "mutant.json").write_text(
        json.dumps({**asdict(mutant), "gates": gates, "upto": upto}, indent=2) + "\n",
        encoding="utf-8",
    )
    outcome = run_check(run_dir, upto)
    return study_row(mutant, gates, upto, run_dir, baseline, outcome, order, control_digest)


def control_row(
    manifest: Manifest, gates: str, upto: str, workdir: Path, order: list[str]
) -> tuple[dict[str, Any], str]:
    """The unmutated workspace, through the same pipeline. Without it, a `D-UNAVAILABLE` row for a
    mutant is unreadable: the control shows that the same row appears with no bug injected."""
    control = Mutant(
        id="m00-control-no-mutation",
        cls="control",
        named_class="no defect injected",
        description="unmutated admitted workspace",
        file="kernels/{group}.pkir.yaml",
        pointer="/",
        field="",
        edit={},
        expected_first_gate=upto,
        expected_code="",
        rationale="",
    )
    run_dir = workdir / f"{gates}_{control.id}"
    init_workspace(run_dir, manifest, gates)
    baseline = run_check(run_dir, upto)
    digest = lowered_digest(run_dir)
    row = study_row(control, gates, upto, run_dir, baseline, baseline, order, digest)
    row["agreement"] = "control"
    return row, digest


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for gates in dict.fromkeys(row["gates"] for row in rows):
        for cls in ("structural", "semantic", "all"):
            subset = [
                row
                for row in rows
                if row["gates"] == gates
                and row["class"] != "control"
                and (cls == "all" or row["class"] == cls)
            ]
            if not subset:
                continue
            counts = Counter(row["status"] for row in subset)
            out.append(
                {
                    "gates": gates,
                    "class": cls,
                    "mutants": len(subset),
                    "caught": counts["caught"],
                    "undecided": counts["undecided"],
                    "admitted": counts["admitted"],
                    "error": len(subset)
                    - counts["caught"]
                    - counts["undecided"]
                    - counts["admitted"],
                    "caught_pct": round(100.0 * counts["caught"] / len(subset), 1),
                }
            )
    return out


def gate_delta(rows: list[dict[str, Any]], order: list[str]) -> list[dict[str, Any]]:
    """`gates: full` vs `gates: tests-only`, per mutant: the experiment-2 headline."""
    by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if row["class"] == "control":
            continue
        by_id.setdefault(row["mutant_id"], {})[row["gates"]] = row
    out: list[dict[str, Any]] = []
    for mutant_id, modes in by_id.items():
        full, tests = modes.get("full"), modes.get("tests-only")
        if full is None or tests is None:
            continue
        full_i = gate_index(full["observed_gate"], order)
        tests_i = gate_index(tests["observed_gate"], order)
        if full["status"] == "caught" and tests["status"] != "caught":
            delta = "caught only with gates"
        elif full["status"] != "caught" and tests["status"] == "caught":
            delta = "caught only without gates"
        elif full["status"] == tests["status"] == "caught" and full_i < tests_i:
            delta = "gates catch it earlier"
        elif full["status"] == tests["status"] == "caught" and full_i > tests_i:
            delta = "gates catch it later"
        else:
            delta = "same"
        # If the tests-only run produced a lowered artifact byte-identical to the control's, then
        # G4/G5 - and any np.allclose loop over the same artifact - provably cannot see the defect
        # on ANY host. That turns a `D-UNAVAILABLE` row into a conclusion rather than a gap.
        reachable = {
            "identical": "no (lowered artifact identical to control)",
            "differs": "yes (lowered artifact differs from control)",
            "absent": "unknown (no lowered artifact: rejected before G3)",
            "no-control": "unknown (no control run)",
        }[tests["lowered_vs_control"]]
        out.append(
            {
                "mutant_id": mutant_id,
                "class": full["class"],
                "named_class": full["named_class"],
                "full_gate": full["observed_gate"],
                "full_codes": full["observed_codes"],
                "full_status": full["status"],
                "tests_only_gate": tests["observed_gate"],
                "tests_only_codes": tests["observed_codes"],
                "tests_only_status": tests["status"],
                "delta": delta,
                "visible_to_execution": reachable,
            }
        )
    return out


def write_csv(path: Path | None, rows: list[dict[str, Any]], fields: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buffer.getvalue()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return text


def host_note() -> dict[str, Any]:
    """What this host can and cannot execute; written next to the CSV so a table is never read
    without it."""
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        torch_version = torch.__version__
    except Exception as exc:  # pragma: no cover
        cuda, torch_version = False, f"import failed: {exc}"
    try:
        from nomad.harness.lower import find_nvcc

        nvcc = find_nvcc()
    except Exception:  # pragma: no cover
        nvcc = None
    return {
        "generated": datetime.now(UTC).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch_version,
        "cuda_runtime_available": cuda,
        "nvcc": nvcc,
        "gates_executable_here": ["G0", "G1", "G2", "G3"] + (["G4", "G5"] if cuda else []),
        "gates_unavailable_here": [] if cuda else ["G4", "G5"],
        "unavailable_reason": None
        if cuda
        else "no CUDA runtime on this host (no NVIDIA driver); G4 difftest and G5 timing "
        "cannot execute a lowered sm86 kernel, and Compute Sanitizer cannot run either",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--out",
        default=None,
        help="directory for mutants.csv/summary.csv/gate_delta.csv (default: stdout only)",
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help="where run workspaces are built (default: results/bug_injection/ws-<stamp>)",
    )
    parser.add_argument("--upto", default=None, help="deepest gate to attempt (default: manifest)")
    parser.add_argument(
        "--baseline-upto",
        default="G3",
        help="gate the unmutated workspace must be admitted at (default: G3, the deepest gate "
        "that does not need a CUDA runtime)",
    )
    parser.add_argument(
        "--gates",
        default=None,
        help="comma-separated gates configurations (default: manifest, i.e. full,tests-only)",
    )
    parser.add_argument("--only", default=None, help="comma-separated mutant ids")
    parser.add_argument("--no-control", action="store_true", help="skip the unmutated control row")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    order = gate_order()
    upto = args.upto or manifest.baseline.get("upto", "G5")
    modes = (
        [m.strip() for m in args.gates.split(",") if m.strip()]
        if args.gates
        else list(manifest.baseline.get("gates", ["full"]))
    )
    selected = (
        [manifest.get(i.strip()) for i in args.only.split(",") if i.strip()]
        if args.only
        else list(manifest.mutants)
    )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    default_workdir = REPO_ROOT / "results" / "bug_injection" / f"ws-{stamp}"
    workdir = Path(args.workdir) if args.workdir else default_workdir
    workdir.mkdir(parents=True, exist_ok=True)

    note = host_note()
    print(json.dumps(note, indent=2), file=sys.stderr)

    rows: list[dict[str, Any]] = []
    for gates in modes:
        control_digest = ""
        if not args.no_control:
            row, control_digest = control_row(manifest, gates, upto, workdir, order)
            rows.append(row)
            print(
                f"[{gates}] control -> {row['status']} lowered={control_digest or '-'}",
                file=sys.stderr,
            )
        for mutant in selected:
            row = run_one(
                mutant,
                manifest,
                gates,
                upto,
                workdir,
                args.baseline_upto,
                order,
                control_digest,
            )
            rows.append(row)
            print(
                f"[{gates}] {mutant.id:24s} {row['observed_gate'] or '-':>7s} "
                f"{row['observed_codes'] or '-':24s} {row['status']:12s} "
                f"lowered={row['lowered_vs_control']:9s} {row['agreement']}",
                file=sys.stderr,
            )

    out_dir = Path(args.out) if args.out else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "host.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
    mutants_csv = write_csv(out_dir / "mutants.csv" if out_dir else None, rows, FIELDS)
    summary = summarize(rows)
    summary_csv = write_csv(
        out_dir / "summary.csv" if out_dir else None,
        summary,
        ["gates", "class", "mutants", "caught", "undecided", "admitted", "error", "caught_pct"],
    )
    delta = gate_delta(rows, order)
    delta_csv = write_csv(
        out_dir / "gate_delta.csv" if out_dir else None,
        delta,
        [
            "mutant_id",
            "class",
            "named_class",
            "full_gate",
            "full_codes",
            "full_status",
            "tests_only_gate",
            "tests_only_codes",
            "tests_only_status",
            "delta",
            "visible_to_execution",
        ],
    )

    print("# mutants.csv")
    print(mutants_csv, end="")
    print("\n# summary.csv")
    print(summary_csv, end="")
    if delta:
        print("\n# gate_delta.csv")
        print(delta_csv, end="")
    if out_dir is not None:
        print(f"\n# wrote {out_dir}/mutants.csv, summary.csv, gate_delta.csv, host.json")
    print(f"# workspaces: {workdir}")

    bad = [
        row
        for row in rows
        if row["status"]
        in {"admitted", "mutant_not_applied", "baseline_not_admitted", "harness_error"}
    ]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
