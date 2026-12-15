"""Experiments 2 and 4: the `mode` x `gates` ablation from agent-contract §9.

Four cells:

    mode: graph  x gates: full         the full system
    mode: graph  x gates: tests-only   graph-level agent, KernelBench-style admission (exp. 2)
    mode: kernel x gates: full         kernel-only agent, full gate stack      (exp. 4)
    mode: kernel x gates: tests-only   kernel-only agent, tests only

Two things are measured, and they are kept apart because only one of them needs a model:

  * **configuration** - what each cell actually permits and rejects, with no agent at all: which
    gates run, which files the agent may edit (read back from the workspace's own read-only hash
    set, not assumed), and where the start state lands. This runs anywhere and is what the runner
    produces by default.
  * **agent** - `nomad agent` driving a model against the cell, recording status, steps and tokens.
    This needs an OpenRouter key and spends tokens, so it is opt-in with `--agent`. Without a key
    the agent columns are `unavailable` with the reason, never a guessed step count.

`mode: kernel` requires `start: <plan>` (agent-contract §8), so each kernel cell starts from the
graph-mode workspace of the same `gates` setting, admitted first on this host. That is the
proposal's setup: same plan, agent restricted to the regions.

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    uv run python experiments/ablation/run_ablation.py --out results/ablation
    uv run python experiments/ablation/run_ablation.py --out results/ablation --agent
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# agent-contract §9: `gates: tests-only` is "G0, G3, G4, G5".
GATES_BY_MODE = {
    "full": ("G0", "G1", "G2", "G3", "G4", "G5"),
    "tests-only": ("G0", "G3", "G4", "G5"),
}

FIELDS = [
    "cell",
    "mode",
    "gates",
    "start",
    "agent_editable",
    "agent_read_only",
    "gate",
    "gate_enabled",
    "verdict",
    "codes",
    "exit",
    "status",
    "agent_status",
    "agent_steps",
    "agent_tokens",
    "reason",
    "workspace",
]


@dataclass
class GateResult:
    gate: str
    exit_code: int
    verdict: str
    codes: tuple[str, ...]
    reason: str


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("TMPDIR", str(REPO_ROOT / "tmp"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_gate(run_dir: Path, gate: str, *, timeout: int = 1800) -> GateResult:
    proc = subprocess.run(
        [sys.executable, "-m", "nomad.harness.cli", "check", str(run_dir), "--upto", gate],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        env=_env(),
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


def set_gates(run_dir: Path, gates: str) -> None:
    """Harness-side edit of `task.yaml`; the read-only hash set is re-pinned via the library."""
    from nomad.harness.workspace import hash_readonly, read_state, write_state

    path = run_dir / "task.yaml"
    task = yaml.safe_load(path.read_text(encoding="utf-8"))
    if task.get("gates") == gates:
        return
    task["gates"] = gates
    path.write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
    state = read_state(run_dir)
    state["hashes"] = hash_readonly(run_dir, state.get("mode", "graph"))
    write_state(run_dir, state)


def editable_files(run_dir: Path) -> tuple[str, str]:
    """What the agent may edit in this workspace, read back from its own read-only hash set.

    `nomad check` refuses to run if a hashed file changed (agent-contract §2), so the hash set is
    the authoritative answer to "what is read-only here" - including `plan.yaml` in kernel mode.
    """
    state = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    read_only = sorted(state.get("hashes", {}))
    kernels = sorted(f"kernels/{p.name}" for p in (run_dir / "kernels").glob("*.pkir.yaml"))
    candidates = ["plan.yaml", *kernels]
    return (
        ";".join(name for name in candidates if name not in read_only),
        ";".join(read_only),
    )


def have_api_key() -> bool:
    """Mirror the driver's own key resolution, including the git-ignored local `.env`."""
    if os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY"):
        return True
    for candidate in (Path.cwd() / ".env", REPO_ROOT / ".env"):
        if not candidate.is_file():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            key = line.split("=", 1)[0].strip()
            if key in {"OPENROUTER_API_KEY", "OPENAI_API_KEY"}:
                return True
    return False


def run_agent(
    run_dir: Path,
    upto: str,
    max_steps: int,
    max_tokens: int,
    timeout: int = 3600,
) -> dict[str, Any]:
    """Drive `nomad agent`. Returns a row fragment; never raises on a missing key.

    `--max-tokens` is passed explicitly: the CLI default (4096) is too small for the default
    OpenRouter model (`deepseek/deepseek-v4-flash`), which spends it on reasoning and returns no
    content, so the step fails with "model returned no content". Measured on this host: 4096 fails,
    16000 admits at G1 in one step.
    """
    if not have_api_key():
        return {
            "agent_status": "unavailable",
            "reason": "no OPENROUTER_API_KEY / OPENAI_API_KEY in the environment or in a local "
            ".env: the agent half of this ablation needs a model endpoint and spends tokens, so "
            "it is not run by default. The configuration half above is unaffected.",
        }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nomad.harness.cli",
            "agent",
            str(run_dir),
            "--upto",
            upto,
            "--max-steps",
            str(max_steps),
            "--max-tokens",
            str(max_tokens),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        env=_env(),
        check=False,
    )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        stderr = (proc.stderr or "").strip().splitlines()
        return {
            "agent_status": "error",
            "reason": (stderr[-1] if stderr else f"exit {proc.returncode}")[:300],
        }
    return {
        "agent_status": payload.get("status", "?"),
        "agent_steps": payload.get("steps", ""),
        "agent_tokens": payload.get("tokens", ""),
        "reason": "",
    }


def build_cell(run_dir: Path, task: str, mode: str, gates: str, start: str) -> None:
    from nomad.harness.workspace import init_run

    init_run(task, run_dir, mode=mode, start=start)
    set_gates(run_dir, gates)


def run_cell(
    *,
    task: str,
    mode: str,
    gates: str,
    start: str,
    workdir: Path,
    sweep: list[str],
    with_agent: bool,
    agent_upto: str,
    agent_steps: int,
    agent_max_tokens: int,
) -> list[dict[str, Any]]:
    cell = f"{mode}/{gates}"
    run_dir = workdir / f"{mode}_{gates}"
    build_cell(run_dir, task, mode, gates, start)
    edit, read_only = editable_files(run_dir)
    enabled = GATES_BY_MODE[gates]
    base = {
        "cell": cell,
        "mode": mode,
        "gates": gates,
        "start": start,
        "agent_editable": edit,
        "agent_read_only": read_only,
        "agent_status": "",
        "agent_steps": "",
        "agent_tokens": "",
        "workspace": str(run_dir.relative_to(REPO_ROOT))
        if run_dir.is_relative_to(REPO_ROOT)
        else str(run_dir),
    }
    rows: list[dict[str, Any]] = []
    for gate in sweep:
        if gate not in enabled:
            rows.append(
                {
                    **base,
                    "gate": gate,
                    "gate_enabled": False,
                    "verdict": "",
                    "codes": "",
                    "exit": "",
                    "status": "not-applicable",
                    "reason": f"{gate} does not run under gates: {gates} "
                    f"(enabled: {', '.join(enabled)})",
                }
            )
            continue
        result = run_gate(run_dir, gate)
        rows.append(
            {
                **base,
                "gate": gate,
                "gate_enabled": True,
                "verdict": result.verdict,
                "codes": "|".join(result.codes),
                "exit": result.exit_code,
                "status": status_of(result),
                "reason": result.reason,
            }
        )
    if with_agent:
        rows.append(
            {
                **base,
                "gate": agent_upto,
                "gate_enabled": agent_upto in enabled,
                "verdict": "",
                "codes": "",
                "exit": "",
                "status": "agent-run",
                **run_agent(run_dir, agent_upto, agent_steps, agent_max_tokens),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", default="qkv_proj", choices=["qkv_proj", "attention_block"])
    parser.add_argument(
        "--sweep",
        default="G0,G1,G2,G3,G4",
        help="gates to probe per cell, each in a fresh process (default: G0..G4)",
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help="also drive `nomad agent` (spends tokens; needs OPENROUTER_API_KEY)",
    )
    parser.add_argument("--agent-upto", default="G1")
    parser.add_argument("--agent-steps", type=int, default=8)
    parser.add_argument(
        "--agent-max-tokens",
        type=int,
        default=16000,
        help="per-step completion budget; the CLI default of 4096 is empirically too small for "
        "the default reasoning model (see run_agent's docstring)",
    )
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--out", default=None, help="directory for ablation.csv")
    args = parser.parse_args(argv)

    sweep = [gate.strip() for gate in args.sweep.split(",") if gate.strip()]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    workdir = (
        Path(args.workdir) if args.workdir else (REPO_ROOT / "results" / "ablation" / f"ws-{stamp}")
    )
    workdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for gates in ("full", "tests-only"):
        graph_rows = run_cell(
            task=args.task,
            mode="graph",
            gates=gates,
            start="unfused",
            workdir=workdir,
            sweep=sweep,
            with_agent=args.agent,
            agent_upto=args.agent_upto,
            agent_steps=args.agent_steps,
            agent_max_tokens=args.agent_max_tokens,
        )
        rows.extend(graph_rows)
        # kernel mode needs a concrete start plan: reuse the graph cell's workspace.
        graph_dir = workdir / f"graph_{gates}"
        rows.extend(
            run_cell(
                task=args.task,
                mode="kernel",
                gates=gates,
                start=str(graph_dir),
                workdir=workdir,
                sweep=sweep,
                with_agent=args.agent,
                agent_upto=args.agent_upto,
                agent_steps=args.agent_steps,
                agent_max_tokens=args.agent_max_tokens,
            )
        )
    for row in rows:
        print(
            f"[{row['cell']:20s}] {row['gate']:>3s} enabled={str(row['gate_enabled']):5s} "
            f"{row['status']:14s} {row['codes']}",
            file=sys.stderr,
        )

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buffer.getvalue()
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ablation.csv").write_text(text, encoding="utf-8")
        print(f"# wrote {out_dir / 'ablation.csv'}", file=sys.stderr)
    print(text, end="")
    print(f"# workspaces: {workdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
