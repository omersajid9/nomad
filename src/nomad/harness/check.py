"""``nomad check``: G0 parse -> G1 static -> G2 verify -> G3 lower -> G4 diff -> G5 time."""

from __future__ import annotations

import importlib.util
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from nomad.cost.model import estimate
from nomad.devicespec.spec import load_device_from_path
from nomad.diagnostics import Diagnostic, Report, write_report
from nomad.difftest.groups import group_case, run_group, run_group_nki, shape_bindings, time_group
from nomad.difftest.harness import ShapeResult
from nomad.graph.catalog import load_catalog
from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.graph.static import check_plan, is_supported_group
from nomad.harness.lower import artifact_metrics, artifact_name, find_compiler, lower_run
from nomad.harness.workspace import (
    admit_snapshot,
    log_event,
    read_state,
    read_task,
    verify_readonly,
    write_state,
)
from nomad.lowering import LoweringError, backend_for
from nomad.pkir.expr import try_eval
from nomad.pkir.models import PkirDoc, parse_pkir
from nomad.pkir.static import check_pkir
from nomad.verifier import equivalence_report, verify_region_detail
from nomad.verifier.shapes import tile_env
from nomad.yaml_lines import LineMap, YamlLoadError, load_yaml, loc_line, loc_pointer, normalize_loc

GATES = ("G0", "G1", "G2", "G3", "G4", "G5")


class HarnessError(Exception):
    """Exit 2: a harness-owned file is missing or changed; never charged to the budget."""


class BudgetExhausted(Exception):
    """Exit 3."""


def _plan_diagnostics(exc: ValidationError, lines: LineMap) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    for error in exc.errors():
        loc = tuple(error.get("loc", ()))
        code = "P-UNKNOWN-KEY" if error.get("type") == "extra_forbidden" else "P-SCHEMA"
        if code == "P-UNKNOWN-KEY" and loc:
            message = f"unknown key {loc[-1]!r}"
        else:
            message = str(error.get("msg", "invalid value"))
        diags.append(
            Diagnostic(
                code=code,
                message=message,
                file="plan.yaml",
                line=loc_line(lines, normalize_loc(loc)),
                pointer=loc_pointer(loc),
            )
        )
    return diags


def _load_plan(run_dir: Path) -> tuple[PlanDoc | None, LineMap, list[Diagnostic]]:
    try:
        data, lines = load_yaml(run_dir / "plan.yaml")
    except YamlLoadError as exc:
        return None, LineMap(), [Diagnostic("P-SCHEMA", exc.message, "plan.yaml", exc.line, "")]
    try:
        return PlanDoc.model_validate(data), lines, []
    except ValidationError as exc:
        return None, lines, _plan_diagnostics(exc, lines)


def _load_harness_files(run_dir: Path) -> tuple[dict[str, Any], GraphDoc, Any]:
    try:
        task = read_task(run_dir)
        graph_data, _ = load_yaml(run_dir / "graph.yaml")
        graph = GraphDoc.model_validate(graph_data)
        catalog = load_catalog(run_dir / "catalog.yaml")
    except (FileNotFoundError, YamlLoadError, ValidationError) as exc:
        raise HarnessError(f"cannot load harness files: {exc}") from exc
    return task, graph, catalog


def _write_and_log(
    run_dir: Path,
    report: Report,
    exit_code: int,
    hashes: dict[str, str] | None = None,
) -> None:
    write_report(run_dir / "diagnostics" / "latest.json", report)
    log_event(
        run_dir,
        {
            "cmd": "check",
            "submission": report.submission,
            "exit": exit_code,
            "gate": report.gate,
            "codes": [diag.code for diag in report.bounded()],
            "hashes": hashes or {},
            "budget": report.to_dict()["budget"],
            "metrics": report.metrics,
        },
    )


def _reject(
    run_dir: Path,
    state: dict[str, Any],
    gate: str,
    diagnostics: list[Diagnostic],
    *,
    checks_left: int,
    tokens_used: int | None,
    metrics: dict[str, Any] | None = None,
    exit_code: int = 1,
) -> tuple[int, Report]:
    report = Report(
        submission=state["submission"],
        verdict="rejected",
        gate=gate,
        diagnostics=diagnostics,
        checks_left=checks_left,
        tokens_used=tokens_used,
        metrics=metrics,
    )
    write_report(run_dir / "diagnostics" / "latest.json", report)
    write_state(run_dir, state)
    _write_and_log(run_dir, report, exit_code, state.get("hashes"))
    return exit_code, report


#: The only G3 code the agent can act on: register or shared over-subscription, fixable by changing
#: tiles or placement (agent-contract §6). Every other `L-*` after G1 and G2 passed is a lowering
#: bug by definition (pkir-spec §8) and is ours to fix, not the agent's.
_AGENT_FIXABLE_LOWERING = {"L-RESOURCE"}


def _lower_exit_code(diagnostics: list[Diagnostic], gates_mode: str) -> int:
    """Exit code for a G3 rejection (agent-contract §6).

    `2` when G1 and G2 ran, passed, and the lowering still refused the region -- that combination is
    a lowering bug, charged to us and logged for us to fix rather than reported as the agent's
    mistake. `L-RESOURCE` is the stated exception, and under `gates: tests-only` G1 and G2 never
    ran, so a G3 failure there says nothing about the lowering and stays a plain rejection.
    """
    if gates_mode != "full":
        return 1
    codes = {diag.code for diag in diagnostics}
    return 1 if codes and codes <= _AGENT_FIXABLE_LOWERING else 2


def _admit(
    run_dir: Path,
    state: dict[str, Any],
    gate: str,
    *,
    checks_left: int,
    tokens_used: int | None,
    metrics: dict[str, Any] | None = None,
) -> tuple[int, Report]:
    report = Report(
        submission=state["submission"],
        verdict="admitted",
        gate=gate,
        checks_left=checks_left,
        tokens_used=tokens_used,
        metrics=metrics,
    )
    write_report(run_dir / "diagnostics" / "latest.json", report)
    state.setdefault("admitted_snapshots", []).append(
        admit_snapshot(run_dir, metrics=metrics, submission=state["submission"]).name
    )
    write_state(run_dir, state)
    _write_and_log(run_dir, report, 0, state.get("hashes"))
    return 0, report


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a project dependency
        return False
    return torch.cuda.is_available()


def _nki_available() -> bool:
    """True when the `nki` package is importable, i.e. the CPU simulator can run (G4's NKI oracle).

    This is the *floor* for G4 on `nki`, not the whole story: on-device execution is a separate,
    stricter condition (`lowering/nki/runtime.selfcheck`) which, when met, supplies a better oracle.
    `nki.simulate` remains the only one a host with no NeuronDevice can have, so it decides whether
    G4 can run at all.
    """
    try:
        return importlib.util.find_spec("nki") is not None
    except (ImportError, ValueError):  # pragma: no cover - a broken `nki` install
        return False


#: Per backend: how a G4 candidate is run, and what that means for the results table. `cuda` runs
#: the lowered extension on the GPU; `nki` runs the generated kernel on the CPU simulator.
_ORACLE = {
    "cuda": {"runner": "lowered CUDA extension", "execution": "device", "simulated": False},
    "nki": {"runner": "nki.simulate", "execution": "cpu-simulator", "simulated": True},
}

#: The `nki` backend has a *second* oracle: the same generated source compiled to a NEFF and run on
#: an attached NeuronCore (`lowering/nki/runtime.py`). It is preferred over `nki.simulate` when, and
#: only when, `selfcheck()` has actually executed a kernel on this host's silicon -- so a host with
#: no device, or one whose runtime cannot load what its compiler emits, keeps the simulator oracle.
_NKI_DEVICE_ORACLE = {
    "runner": "nrtpy on an attached NeuronCore",
    "execution": "device",
    "simulated": False,
}


def _nki_oracle() -> tuple[Any, dict[str, Any]]:
    """`(DeviceStatus, oracle metadata)` for the `nki` backend's G4 oracle on this host.

    Imported lazily: `nomad.lowering.nki.runtime` must not be on the import path of a CPU-only run.
    The status -- including the reason the device was *not* used -- is recorded either way, so a
    reader of the report can always tell which of the two oracles produced the verdict.
    """
    from nomad.lowering.nki.runtime import selfcheck

    status = selfcheck()
    oracle = dict(_NKI_DEVICE_ORACLE if status.available else _ORACLE["nki"])
    return status, {"backend": "nki", **oracle, "device": status.as_dict()}


def _record_execution(artifacts: dict[str, Any], execution: str) -> None:
    """Rewrite `lowered/GROUP.json`'s `provenance.execution` once G4 has shown what actually ran.

    G3 writes the backend's default (`cpu-simulator` on `nki`) because at that point nothing has
    executed. `device` is written here and only here: after a kernel ran on silicon.
    """
    for artifact in artifacts.values():
        provenance = artifact.meta.setdefault("provenance", {})
        if provenance.get("execution") == execution:
            continue
        provenance["execution"] = execution
        artifact.meta_path.write_text(json.dumps(artifact.meta, indent=2) + "\n", encoding="utf-8")


def _oracle_unavailable(backend: str) -> Diagnostic | None:
    """`D-UNAVAILABLE` when this host cannot run the backend's G4 oracle at all, else `None`."""
    if backend == "cuda":
        if _cuda_available():
            return None
        return Diagnostic(
            code="D-UNAVAILABLE",
            message="G4 needs a CUDA runtime; the lowered source is available under lowered/",
            file="task.yaml",
            line=1,
            pointer="/device",
            hint="run this gate on the sm86 GPU box, or stop at --upto G3",
        )
    if backend == "nki":
        if _nki_available():
            return None
        return Diagnostic(
            code="D-UNAVAILABLE",
            message=(
                "G4 needs the nki package for the CPU simulator; the lowered source is available "
                "under lowered/"
            ),
            file="task.yaml",
            line=1,
            pointer="/device",
            hint="run this gate in the Neuron environment (.conda/nomad-nki), or stop at --upto G3",
        )
    return Diagnostic(
        code="D-UNAVAILABLE",
        message=f"no G4 oracle is defined for backend {backend!r}",
        file="devicespec.yaml",
        line=1,
        pointer="/backend",
    )


def run_check(run_dir: str | Path, upto: str = "G1") -> tuple[int, Report]:
    """Run the ordered gate stack through ``upto``.

    G0 parse -> G1 static -> G2 verify -> G3 lower -> G4 difftest -> G5 timing. G3 dispatches on the
    DeviceSpec's backend and writes the generated source even without a toolchain. G4 needs that
    backend's oracle — a CUDA runtime on `cuda`, the `nki` package on `nki` — so a host without one
    stops at G3 with a `D-UNAVAILABLE` diagnostic rather than pretending a kernel ran. On `nki` the
    oracle is the attached NeuronCore when one is proven usable and `nki.simulate` otherwise, and
    the artifact's `provenance.execution` records which. G5 is a measurement on `cuda` and on a
    usable NeuronCore, and the cost-model estimate, marked `estimated`, everywhere else; it never
    rejects.
    """
    run_dir = Path(run_dir)
    if upto not in GATES:
        raise HarnessError(f"unknown gate {upto!r}; choose one of {', '.join(GATES)}")

    state = read_state(run_dir)
    if state.get("closed"):
        raise HarnessError("run is closed; start a new run")
    problem = verify_readonly(run_dir, state)
    if problem:
        raise HarnessError(problem)
    task, graph, catalog = _load_harness_files(run_dir)
    if task.get("contract") != 0:
        raise HarnessError(f"unsupported task contract {task.get('contract')!r}")
    gates_mode = task.get("gates", "full")
    if gates_mode not in {"full", "tests-only"}:
        raise HarnessError(f"unknown task.gates value {gates_mode!r}")

    budget = task.get("budget") or {}
    limit = budget.get("checks")
    used = int(state.get("checks_used", 0))
    if isinstance(limit, int) and used >= limit:
        raise BudgetExhausted(f"check budget exhausted ({used}/{limit})")
    wall_limit = budget.get("wall_clock_min")
    if isinstance(wall_limit, (int, float)):
        created = datetime.fromisoformat(state["created"])
        elapsed_min = (datetime.now(UTC) - created).total_seconds() / 60.0
        if elapsed_min >= float(wall_limit):
            raise BudgetExhausted(
                f"wall clock budget exhausted ({elapsed_min:.1f}/{wall_limit} min)"
            )

    state["submission"] = int(state.get("submission", 0)) + 1
    state["checks_used"] = used + 1
    checks_left = (limit - state["checks_used"]) if isinstance(limit, int) else 0
    tokens_used = state.get("tokens_used")
    device = load_device_from_path(run_dir / "devicespec.yaml")

    plan, plan_lines, plan_diags = _load_plan(run_dir)

    # G0: parse the plan and every PKIR file named by it.
    if plan_diags:
        return _reject(
            run_dir,
            state,
            "parse",
            plan_diags,
            checks_left=checks_left,
            tokens_used=tokens_used,
        )

    assert plan is not None
    docs: dict[str, PkirDoc] = {}
    g0: list[Diagnostic] = []
    for group in plan.groups:
        path = run_dir / group.pkir
        if not path.is_file():
            g0.append(
                Diagnostic(
                    code="P-SCHEMA",
                    message=f"group {group.id!r} names missing PKIR file {group.pkir!r}",
                    file="plan.yaml",
                    line=loc_line(plan_lines, ("groups", plan.groups.index(group))),
                    pointer=f"/groups/{plan.groups.index(group)}/pkir",
                    group=group.id,
                    hint=f"run `nomad scaffold {group.id}`",
                )
            )
            continue
        doc, diags = parse_pkir(path, display=group.pkir)
        g0.extend(diags)
        if doc is not None:
            docs[group.id] = doc

    referenced = {group.pkir for group in plan.groups}
    for path in sorted((run_dir / "kernels").glob("*.pkir.yaml")):
        relative = str(path.relative_to(run_dir))
        if relative in referenced:
            continue
        _, diags = parse_pkir(path, display=relative)
        g0.extend(diags)

    if g0:
        return _reject(
            run_dir,
            state,
            "parse",
            g0,
            checks_left=checks_left,
            tokens_used=tokens_used,
        )

    if upto == "G0":
        return _admit(run_dir, state, "parse", checks_left=checks_left, tokens_used=tokens_used)

    if gates_mode == "tests-only" and upto in {"G1", "G2"}:
        raise HarnessError("gates: tests-only starts at G3; use --upto G3, G4 or G5")

    #: What G2 could not decide, per group. Carried into every later gate's metrics so an
    #: un-instantiated check is never indistinguishable from a passing one (agent-contract §7).
    verify_metrics: dict[str, Any] = {}

    if gates_mode == "full":
        # G1: plan legality, then supported PKIR regions.
        g1 = check_plan(plan, graph, catalog, run_dir, plan_lines)
        if not g1:
            for group in plan.groups:
                if not is_supported_group(graph, catalog, group):
                    continue
                doc = docs[group.id]
                _, lines = load_yaml(run_dir / group.pkir)
                g1.extend(check_pkir(doc, device, group, graph, plan, group.pkir, lines))

        if g1:
            return _reject(
                run_dir,
                state,
                "static",
                g1,
                checks_left=checks_left,
                tokens_used=tokens_used,
            )
        if upto == "G1":
            return _admit(
                run_dir, state, "static", checks_left=checks_left, tokens_used=tokens_used
            )

        # G2: slot discipline, memory safety, deadlock freedom, and symbolic equivalence of the
        # region to its group's reference. `verify_region_detail` and `equivalence_report` return
        # what they could *not* instantiate alongside their diagnostics; that goes into `metrics`
        # rather than into the diagnostic list, because failing to decide is not a rejection.
        g2: list[Diagnostic] = []
        for group in plan.groups:
            if not is_supported_group(graph, catalog, group):
                continue
            doc = docs[group.id]
            _, lines = load_yaml(run_dir / group.pkir)
            detail = verify_region_detail(doc, group, group.pkir, lines)
            equivalence = equivalence_report(doc, group, graph, plan, group.pkir, lines)
            g2.extend(detail.diagnostics)
            g2.extend(equivalence.diagnostics)
            verify_metrics[group.id] = {**detail.as_dict(), "equivalence": equivalence.as_dict()}
        if g2:
            return _reject(
                run_dir,
                state,
                "verify",
                g2,
                checks_left=checks_left,
                tokens_used=tokens_used,
                metrics={"verify": verify_metrics},
            )
        if upto == "G2":
            return _admit(
                run_dir,
                state,
                "verify",
                checks_left=checks_left,
                tokens_used=tokens_used,
                metrics={"verify": verify_metrics},
            )

    # G3: lower every region for the device's backend and write its source artifact (+ the compiled
    # binary when this host has the compiler: PTX via nvcc on cuda, NEFF via neuronx-cc on nki).
    try:
        backend = backend_for(device)
    except LoweringError as exc:
        target = [
            Diagnostic(
                code=exc.code,
                message=exc.message,
                file="devicespec.yaml",
                line=1,
                pointer="/arch",
                hint="declare `backend: cuda` or `backend: nki` in the DeviceSpec",
            )
        ]
        return _reject(
            run_dir,
            state,
            "lower",
            target,
            checks_left=checks_left,
            tokens_used=tokens_used,
            exit_code=_lower_exit_code(target, gates_mode),
        )
    artifacts, g3 = lower_run(
        run_dir,
        plan,
        docs,
        device,
        want_binary=find_compiler(backend) is not None,
    )
    if g3:
        return _reject(
            run_dir,
            state,
            "lower",
            g3,
            checks_left=checks_left,
            tokens_used=tokens_used,
            exit_code=_lower_exit_code(g3, gates_mode),
        )
    lower_metrics = {**artifact_metrics(artifacts, run_dir), "verify": verify_metrics}
    if upto == "G3":
        return _admit(
            run_dir,
            state,
            "lower",
            checks_left=checks_left,
            tokens_used=tokens_used,
            metrics=lower_metrics,
        )

    unavailable = _oracle_unavailable(backend)
    if unavailable is not None:
        return _reject(
            run_dir,
            state,
            "difftest",
            [unavailable],
            checks_left=checks_left,
            tokens_used=tokens_used,
            metrics=lower_metrics,
        )

    # G4: run each lowered region against its reference over the task's shape bindings. On `cuda`
    # the candidate is the built extension; on `nki` it is the kernel on a NeuronCore when one is
    # usable, and the kernel under `nki.simulate` when it is not.
    oracle_meta: dict[str, Any] = {"backend": backend, **_ORACLE.get(backend, {})}
    device_status: Any = None
    nki_candidates: dict[str, Any] = {}
    if backend == "nki":
        device_status, oracle_meta = _nki_oracle()
        if device_status.available:
            from nomad.lowering.nki.runtime import DeviceOracle

            nki_candidates = {name: DeviceOracle(art.kernel) for name, art in artifacts.items()}
    built: dict[str, Any] = {}
    g4: list[Diagnostic] = []
    if backend == "cuda":
        for group, artifact in artifacts.items():
            try:
                built[group] = artifact.kernel.build()
            except Exception as exc:  # external compiler output; keep the diagnostic bounded
                detail = f"cannot build lowered {group!r}: {type(exc).__name__}: {exc}"
                g4.append(
                    Diagnostic(
                        code="D-CRASH",
                        message=detail[:300],
                        file=group,
                        line=1,
                        pointer="/kernel",
                        group=group,
                    )
                )
        if g4:
            return _reject(
                run_dir,
                state,
                "difftest",
                g4,
                checks_left=checks_left,
                tokens_used=tokens_used,
                metrics=lower_metrics,
            )

    difftest_metrics: dict[str, Any] = {}
    for group, artifact in artifacts.items():
        try:
            if backend == "cuda":
                results = run_group(
                    built[group],
                    artifact.kernel.function,
                    graph,
                    plan,
                    plan.group(group),
                    task,
                    lowered=artifact.kernel,
                )
            else:
                results = run_group_nki(
                    nki_candidates.get(group, artifact.kernel),
                    graph,
                    plan,
                    plan.group(group),
                    task,
                )
        except Exception as exc:
            g4.append(
                Diagnostic(
                    code="D-CRASH",
                    message=f"{type(exc).__name__}: {exc}"[:300],
                    file=plan.group(group).pkir,
                    line=1,
                    pointer="/kernel",
                    group=group,
                )
            )
            continue
        difftest_metrics[group] = [result.__dict__ for result in results]
        for result in results:
            if result.error:
                g4.append(
                    Diagnostic(
                        code="D-CRASH",
                        message=f"{result.shape}: {result.error}"[:300],
                        file=plan.group(group).pkir,
                        line=1,
                        pointer="/body",
                        group=group,
                    )
                )
            elif not result.ok:
                worst = result.worst_index
                g4.append(
                    Diagnostic(
                        code="D-MISMATCH",
                        message=(
                            f"{result.shape}: {result.mismatched} of {result.numel} elements "
                            f"differ; worst |err| {result.max_abs_err:.4g} at {worst}"
                        )[:300],
                        file=plan.group(group).pkir,
                        line=1,
                        pointer="/body",
                        group=group,
                        where={"shape": result.shape, "index": worst},
                    )
                )
    if g4:
        return _reject(
            run_dir,
            state,
            "difftest",
            g4,
            checks_left=checks_left,
            tokens_used=tokens_used,
            # The oracle belongs on the *reject* path more than on the admit path. A rejection is
            # precisely when a reader needs to know whether the verdict came from real silicon, the
            # NKI simulator, or a CPU stand-in -- and it was missing here, exactly and only here, so
            # every `D-MISMATCH` the project has recorded carried no execution provenance in its own
            # artifact. The attribution was still recoverable from the admitted records plus the
            # session `env.json`, but a reviewer should not have to leave the artifact to get it.
            metrics={**lower_metrics, "difftest": difftest_metrics, "oracle": oracle_meta},
        )
    if not any(difftest_metrics.values()):
        return _reject(
            run_dir,
            state,
            "difftest",
            [
                Diagnostic(
                    code="D-UNAVAILABLE",
                    message="G4 has no shape bindings for this task",
                    file="task.yaml",
                    line=1,
                    pointer="/shape_sets",
                )
            ],
            checks_left=checks_left,
            tokens_used=tokens_used,
            metrics=lower_metrics,
        )

    if nki_candidates:
        # Something ran on silicon; say so in the artifact, not only in the report.
        _record_execution(artifacts, _NKI_DEVICE_ORACLE["execution"])
    g4_metrics = {
        **lower_metrics,
        "difftest": difftest_metrics,
        "oracle": oracle_meta,
    }
    if upto == "G4":
        return _admit(
            run_dir,
            state,
            "difftest",
            checks_left=checks_left,
            tokens_used=tokens_used,
            metrics=g4_metrics,
        )

    if nki_candidates:
        # G5 measured on silicon: `nrtpy` times the loaded NEFF on the device across repeats. There
        # is no *device* baseline to divide by -- `torch-neuronx` is not installed and a host-side
        # eager baseline would not be a Trainium number -- so `speedup` stays null rather than
        # becoming a ratio against something that never ran here.
        device_timing: dict[str, Any] = {}
        for group in artifacts:
            rows: list[dict[str, Any]] = []
            for binding in shape_bindings(task):
                try:
                    case = group_case(graph, plan, plan.group(group), binding, device="cpu")
                    measured = nki_candidates[group].benchmark(*case.inputs)
                except Exception as exc:
                    rows.append({"shape": str(binding), "error": f"{type(exc).__name__}: {exc}"})
                    continue
                rows.append({"shape": case.shape_id, **measured, "torch_ms": None, "speedup": None})
            device_timing[group] = rows
        return _admit(
            run_dir,
            state,
            "timing",
            checks_left=checks_left,
            tokens_used=tokens_used,
            metrics={
                **g4_metrics,
                "timing": device_timing,
                "timing_source": {
                    "estimated": False,
                    "measured": True,
                    "source": "nrtpy-device-benchmark",
                    "device": device_status.as_dict(),
                },
                "geomean_speedup": None,
            },
        )

    if backend != "cuda":
        # G5 without hardware in the loop (agent-contract §6: `trn2` reports the cost-model
        # estimate, marked `estimated`). Nothing here is a measurement, so nothing is reported as
        # one; the model never rejects, so this still admits.
        try:
            cost: dict[str, Any] = estimate(run_dir)
        except Exception as exc:  # the cost model is feedback, never a gate
            cost = {"error": f"{type(exc).__name__}: {exc}"[:300], "estimated": True}
        timing_source: dict[str, Any] = {
            "estimated": True,
            "measured": False,
            "source": "cost-model",
            "reason": f"no timed execution path for backend {backend!r} on this host",
        }
        if device_status is not None:  # why the NeuronCore was not used, in its own words
            timing_source["device"] = device_status.as_dict()
        return _admit(
            run_dir,
            state,
            "timing",
            checks_left=checks_left,
            tokens_used=tokens_used,
            metrics={
                **g4_metrics,
                "timing": {"estimated": True, "cost": cost},
                "timing_source": timing_source,
                "geomean_speedup": None,
            },
        )

    # G5: measured timing for each group; never rejects.
    timing: dict[str, Any] = {}
    speedups: list[float] = []
    for group, artifact in artifacts.items():
        try:
            rows = time_group(
                built[group],
                artifact.kernel.function,
                graph,
                plan,
                plan.group(group),
                task,
                lowered=artifact.kernel,
            )
        except Exception as exc:
            timing[group] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        timing[group] = rows
        speedups.extend(
            float(row["speedup"])
            for row in rows
            if row.get("speedup") is not None and float(row["speedup"]) > 0
        )
    geomean = (
        math.exp(sum(math.log(value) for value in speedups) / len(speedups)) if speedups else None
    )
    return _admit(
        run_dir,
        state,
        "timing",
        checks_left=checks_left,
        tokens_used=tokens_used,
        metrics={
            **g4_metrics,
            "timing": timing,
            "timing_source": {"estimated": False, "measured": True, "source": "cuda-events"},
            "geomean_speedup": geomean,
        },
    )
