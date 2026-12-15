"""Run the gate stack on `trn2` with the **device** G4 oracle, and record what came off silicon.

Companion to `experiments/portability/retarget.py`, which answers "does the portable region reach
G3 on trn2 by swapping only the DeviceSpec". This runner answers the next question: once there,
does the lowered kernel actually *execute* on the attached NeuronDevices, and what does it measure?

    cd /fsx/mosajid/projects/nomad
    source experiments/trn2_device/env.sh
    $PY experiments/trn2_device/run_device_gates.py

Each gate runs in its own fresh `nomad check --upto Gn` process, so the table shows where the stack
stops rather than only the first failure, and every row records `oracle.execution` --
`device` or `cpu-simulator` -- exactly as the artifact does. **No SLURM**: the devices are attached
to this node (AGENT_RULES.md rule 1).

Outputs, all under `experiments/trn2_device/`:

* `environment.json`  the interpreter, the package versions, the Neuron driver/runtime/compiler
                      versions and the device probe, captured from the process that ran the gates.
* `gates.json`        per-gate verdict, exit code, diagnostics and the report's metrics.
* `g4_difftest.csv`   per-shape G4 correctness, with the oracle that produced it.
* `g5_timing.csv`     per-shape G5 latency, with `measured` stating whether a device timed it.

Nothing here invents a number: when the device is unreachable the rows say `cpu-simulator` and
`measured=false`, which is the honest result for a host in that state.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = REPO_ROOT / "results" / "runs" / "trn2-device-qkv"
DEFAULT_OUT = REPO_ROOT / "experiments" / "trn2_device"

GATES = ("G0", "G1", "G2", "G3", "G4", "G5")

#: Read-only system tools that state the node's own versions (AGENT_RULES.md rule 2 allows reading
#: /opt/aws/neuron). Recorded verbatim so the environment block is evidence, not a claim.
SYSTEM_PROBES = {
    "neuron_ls": ["/opt/aws/neuron/bin/neuron-ls"],
    "neuronx_cc_version": ["neuronx-cc", "--version"],
}


# --------------------------------------------------------------------- the portable PKIR arm


def _matmul_accumulators(node: Any) -> set[str]:
    """Buffer names a `matmul` step names as its accumulator, at any loop depth."""
    found: set[str] = set()
    if isinstance(node, list):
        for step in node:
            found |= _matmul_accumulators(step)
    elif isinstance(node, dict):
        matmul = node.get("matmul")
        if isinstance(matmul, dict) and isinstance(matmul.get("acc"), str):
            found.add(matmul["acc"])
        loop = node.get("for")
        if isinstance(loop, dict):
            found |= _matmul_accumulators(loop.get("body"))
    return found


def make_portable(run_dir: Path, device: str) -> list[str]:
    """Rewrite the scaffolded PKIR into the portable spellings; return the edits applied.

    The same two edits `experiments/portability/retarget.py`'s `portable` arm applies, repeated here
    so this runner does not depend on that one: `placement.<device>` becomes the reserved
    `placement.default` (contract §3), and `buffers[*].tier` names portable roles instead of the
    CUDA tier names (contract §2) -- `shared` -> `scratch`, and a `register` buffer a `matmul`
    accumulates into -> `accumulator`.

    `nomad scaffold` still emits the sm86 spellings, so these are an agent-side edit, not a
    harness-side one, and they are reported as edits rather than folded into "only the DeviceSpec
    changed".
    """
    edits: list[str] = []
    for path in sorted((run_dir / "kernels").glob("*.pkir.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        changed = False

        placement = doc.get("placement") or {}
        if device in placement and "default" not in placement:
            placement["default"] = placement.pop(device)
            doc["placement"] = placement
            changed = True
            edits.append(f"kernels/{path.name}: placement.{device} -> placement.default")

        accumulators = _matmul_accumulators(doc.get("body"))
        for name, buffer in (doc.get("buffers") or {}).items():
            tier = buffer.get("tier")
            want = "accumulator" if name in accumulators else {"shared": "scratch"}.get(tier, tier)
            if want != tier:
                buffer["tier"] = want
                changed = True
                edits.append(f"kernels/{path.name}: buffers.{name}.tier {tier} -> {want}")

        if changed:
            path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return edits


# --------------------------------------------------------------------------- running the gates


def _run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault("TMPDIR", str(REPO_ROOT / "tmp"))
    return subprocess.run(
        argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False, **kwargs
    )


def init_workspace(run_dir: Path, task: str, device: str) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    done = _run(
        [
            sys.executable,
            "-m",
            "nomad.harness.cli",
            "init",
            task,
            str(run_dir),
            "--start",
            "unfused",
            "--device",
            device,
        ]
    )
    if done.returncode != 0:
        raise SystemExit(f"`nomad init` failed ({done.returncode}):\n{done.stdout}{done.stderr}")


def run_gate(run_dir: Path, gate: str) -> dict[str, Any]:
    """One gate on the device, with a field in which "this gate did not run" can be said.

    Two defects fixed here together, both the same shape. (1) The report was read on EXISTENCE, so
    re-gating an archived workspace relabelled the previous gate's report as this gate's -- and this
    tool is a re-gating path, which is how that stops being theoretical. (2) With no report the row
    still asserted ``"gate": gate`` and returned ``codes: []``, the signature of an admission, with
    no field anywhere in the dict distinguishing "ran and passed" from "did not run". That is the
    `delta_of()` defect in a different file: a verdict-shaped return value that cannot express "I
    don't know". ``ran`` is that field. The committed artifacts are clean -- ``gates.json`` has all
    six ladder rows at ``exit=0`` with real verdicts, and ``g4_difftest.csv``/``g5_timing.csv``
    carry ``execution: device`` throughout -- so nothing published moves; this only stops the next
    re-gate from inventing one.
    """
    report_path = run_dir / "diagnostics" / "latest.json"
    report_path.unlink(missing_ok=True)
    done = _run([sys.executable, "-m", "nomad.harness.cli", "check", str(run_dir), "--upto", gate])
    report: dict[str, Any] = {}
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = report.get("metrics") or {}
    oracle = metrics.get("oracle") or {}
    timing_source = metrics.get("timing_source") or {}
    return {
        "gate": gate,
        # The distinguishing column. False means every other field in this row is absence, not
        # measurement, and must not be read as one.
        "ran": report_path.is_file(),
        "exit": done.returncode,
        "verdict": report.get("verdict"),
        "stopped_at": report.get("gate"),
        "codes": [diag.get("code") for diag in report.get("diagnostics") or []],
        "diagnostics": report.get("diagnostics") or [],
        "oracle": oracle,
        "execution": oracle.get("execution"),
        "timing_source": timing_source,
        "metrics": metrics,
        "stderr_tail": done.stderr.strip().splitlines()[-6:],
    }


# ------------------------------------------------------------------------------- what we ran on


#: Device probe, run as its own program. It must NOT run in this process: an initialized Neuron
#: Runtime keeps the NeuronCore it claimed for the life of the process, so a parent that has
#: selfchecked makes every `nomad check` child fail with `NRT_FAILURE(1): Failed to initialize NRT
#: runtime` -- which the child then correctly, and uselessly, reports as "device unavailable".
_PROBE_PROGRAM = """
import json
from nomad.lowering.nki.runtime import probe_device, selfcheck
print(json.dumps({"probe_device": probe_device().as_dict(), "selfcheck": selfcheck().as_dict()}))
"""


def probe_device_out_of_process() -> dict[str, Any]:
    """`probe_device()` + `selfcheck()` from a short-lived child, so no core stays claimed."""
    done = _run([sys.executable, "-c", _PROBE_PROGRAM])
    for line in reversed((done.stdout or "").strip().splitlines()):
        try:
            return dict(json.loads(line))
        except json.JSONDecodeError:
            continue
    return {
        "error": f"the device probe exited {done.returncode} with no JSON on stdout",
        "stderr_tail": done.stderr.strip().splitlines()[-8:],
    }


def environment() -> dict[str, Any]:
    """Everything needed to reproduce, read off the process that is about to run the gates."""
    from importlib.metadata import PackageNotFoundError, version

    packages: dict[str, str | None] = {}
    for name in ("nki", "nrtpy", "neuronx-cc", "libneuronxla", "torch-neuronx", "torch", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    system: dict[str, Any] = {}
    for key, argv in SYSTEM_PROBES.items():
        done = _run(argv)
        system[key] = (done.stdout or done.stderr).strip().splitlines()[:8]
    driver = Path("/sys/module/neuron/version")
    system["driver_version"] = driver.read_text().strip() if driver.is_file() else None
    system["libnrt"] = (
        sorted(str(path) for path in Path("/opt/aws/neuron/lib").glob("libnrt.so.*")) or None
    )

    return {
        "captured": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "env": {
            key: os.environ.get(key)
            for key in (
                "LD_LIBRARY_PATH",
                "PATH",
                "TMPDIR",
                "NEURON_LOGICAL_NC_CONFIG",
                "NEURON_RT_VISIBLE_CORES",
                "NKI_SIMULATOR",
            )
        },
        "system": system,
        "device": probe_device_out_of_process(),
    }


# ------------------------------------------------------------------------------------- tables


def difftest_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    oracle = result.get("oracle") or {}
    rows: list[dict[str, Any]] = []
    for group, cases in (result.get("metrics", {}).get("difftest") or {}).items():
        for case in cases:
            rows.append(
                {
                    "group": group,
                    "shape": case.get("shape"),
                    "ok": case.get("ok"),
                    "numel": case.get("numel"),
                    "mismatched": case.get("mismatched"),
                    "max_abs_err": case.get("max_abs_err"),
                    "error": case.get("error"),
                    "oracle_runner": oracle.get("runner"),
                    "execution": oracle.get("execution"),
                    "simulated": oracle.get("simulated"),
                }
            )
    return rows


def timing_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    source = result.get("timing_source") or {}
    timing = result.get("metrics", {}).get("timing") or {}
    rows: list[dict[str, Any]] = []
    if not isinstance(timing, dict) or "estimated" in timing:
        # The cost-model branch: one row saying plainly that nothing was timed.
        rows.append(
            {
                "group": "",
                "shape": "",
                "kernel_ms": None,
                "measured": source.get("measured", False),
                "source": source.get("source"),
                "reason": source.get("reason"),
            }
        )
        return rows
    for group, group_rows in timing.items():
        for row in group_rows if isinstance(group_rows, list) else []:
            rows.append(
                {
                    "group": group,
                    "shape": row.get("shape"),
                    "kernel_ms": row.get("kernel_ms"),
                    "kernel_ms_min": row.get("kernel_ms_min"),
                    "kernel_ms_max": row.get("kernel_ms_max"),
                    "kernel_ms_std": row.get("kernel_ms_std"),
                    "iterations": row.get("iterations"),
                    "warmup": row.get("warmup"),
                    "mac_count": row.get("mac_count"),
                    "achieved_flops": row.get("achieved_flops"),
                    "torch_ms": row.get("torch_ms"),
                    "speedup": row.get("speedup"),
                    "error": row.get("error"),
                    "measured": source.get("measured", False),
                    "source": source.get("source"),
                }
            )
    return rows


def _display(path: Path) -> str:
    """Repo-relative when it is inside the repo, absolute otherwise (`--out` may point anywhere)."""
    path = path.resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--task", default="qkv_proj")
    parser.add_argument("--device", default="trn2")
    parser.add_argument("--upto", default="G5", choices=GATES)
    parser.add_argument(
        "--keep",
        action="store_true",
        help="reuse an existing workspace instead of re-initializing it",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    edits: list[str] = []
    if not args.keep:
        init_workspace(run_dir, args.task, args.device)
        edits = make_portable(run_dir, args.device)

    env = environment()
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    print("device available:", env.get("device", {}).get("selfcheck", {}).get("available"))

    wanted = GATES[: GATES.index(args.upto) + 1]
    results = [run_gate(run_dir, gate) for gate in wanted]
    for result in results:
        print(
            f"{result['gate']}: exit={result['exit']} verdict={result['verdict']} "
            f"stopped_at={result['stopped_at']} execution={result['execution']} "
            f"codes={','.join(code for code in result['codes'] if code) or '-'}"
        )

    (out / "gates.json").write_text(
        json.dumps(
            {
                "run_dir": _display(run_dir),
                "task": args.task,
                "device": args.device,
                "pkir_edits": edits,
                "environment": _display(out / "environment.json"),
                "gates": results,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    g4 = next((r for r in reversed(results) if r["metrics"].get("difftest")), None)
    write_csv(out / "g4_difftest.csv", difftest_rows(g4) if g4 else [])
    g5 = next((r for r in reversed(results) if r["metrics"].get("timing_source")), None)
    write_csv(out / "g5_timing.csv", timing_rows(g5) if g5 else [])
    return 0 if all(r["exit"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
