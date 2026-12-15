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


# ------------------------------------------------------------------------------------------
# Binding selection: which of a group's documents answers for which of the task's shape bindings.
#
# A PKIR document can be pinned to one shape binding -- `assume: ["D == 1024"]` -- while the task
# binds several (`block_v0` binds D to 1024 *and* 256). The pin is frequently forced rather than
# chosen: PKIR v0.3's `elementwise` operand must be a literal, so an RMSNorm mean divisor cannot be
# the symbol it divides by, and in the head templates `tile.k` *is* the head dimension
# (docs/blockers.md B13). A group may therefore name one document per binding, and the gates have to
# decide which document answers for which binding. The information is already in the documents: each
# one's `assume` states the bindings it is valid for. These helpers read it.
#
# The one rule that matters: a binding is NEVER dropped. A binding no document covers, and a binding
# two documents cover, are both loud located failures naming the binding and what each candidate
# assumes -- never a pass, never an omission, never a guess at which document was meant.
# ------------------------------------------------------------------------------------------

#: How many candidate documents a refusal names before it elides the rest. A diagnostic message is
#: capped at 300 characters (`diagnostics.MAX_MESSAGE`) and the binding has to fit in it too.
_MAX_NAMED_CANDIDATES = 3


def _binding_label(binding: Mapping[str, int]) -> str:
    """`{B: 1, S: 8, D: 256, H: 8}` -- the binding as the task spells it, for a diagnostic."""
    return "{" + ", ".join(f"{name}: {value}" for name, value in binding.items()) + "}"


def _document_env(
    doc: PkirDoc, graph: GraphDoc, binding: Mapping[str, int]
) -> dict[str, int | float]:
    """The environment a region's own expressions are read in at one of the task's shape bindings.

    A region's `params` are its own namespace, not the graph's: `attention_block` declares
    `B, S, D, H` while every tiled region declares `M, N, K` (`verifier/equiv.py::_declared_shape`
    makes the same point). A shape binding is in the *graph's* namespace, so it cannot simply be
    handed to a region's `assume`. Two sources bridge the gap, and the order between them is the
    honest part:

    1. **The document's own tensor declarations.** G1 has already checked that a region declares
       exactly its group's boundary tensors, by the graph's names (see `_check_boundary` in
       `pkir/static.py`),
       so a document axis that is a bare param name is *determined* by the graph's extent for the
       same tensor and axis: `qkv`'s `h: [M, K]` against the graph's `h: [B * S, D]` gives
       `M = B * S` and `K = D` at this binding. This is evidence from the document, and it wins.
    2. **The graph's params, by name.** `norm` declares `B, S, D, H` and uses `H` in no tensor
       shape at all, so nothing in rule 1 determines it; the scaffolder writes a region's params
       from the graph's, so taking the graph's value for a name the graph also binds is right for
       every document this harness generates. It is a naming convention rather than a derivation,
       which is exactly why rule 1 overrides it.

    A param two tensors determine *differently* is dropped rather than guessed at: the document's
    declarations are then not simultaneously satisfiable here, and leaving the param unbound makes
    the predicates that mention it undecidable, which `_covers` treats as "do not rule this document
    out" -- the conservative direction, since an unsound call still fails loudly at G4 while a
    dropped binding would not fail at all.
    """
    outer = {str(name): int(value) for name, value in binding.items()}
    env: dict[str, int | float] = {**tile_env(doc), **outer}
    params = {str(name) for name in doc.params if isinstance(name, str)}
    solved: dict[str, int] = {}
    conflicting: set[str] = set()
    for name, tensor in doc.tensors.items():
        declared = graph.tensors.get(name)
        if declared is None or len(declared.shape) != len(tensor.shape):
            continue
        for part, extent in zip(tensor.shape, declared.shape, strict=True):
            key = str(part).strip()
            if key not in params:
                continue
            value = try_eval(str(extent), dict(outer))
            if value is None or int(value) != value:
                continue
            if solved.setdefault(key, int(value)) != int(value):
                conflicting.add(key)
    for key in conflicting:
        solved.pop(key, None)
    env.update(solved)
    return env


def _covers(doc: PkirDoc, env: Mapping[str, int | float]) -> tuple[bool, str | None, list[str]]:
    """Does this document's `assume` admit this binding? `(covers, refusing predicate, undecided)`.

    Three outcomes per predicate, and keeping the third apart from the second is the whole point:

    * **false** -- the binding violates the region's own stated precondition, so this document does
      not cover it. The predicate is returned, because that sentence is the diagnostic.
    * **true** -- this predicate admits the binding.
    * **undecidable** -- the predicate names something this binding does not bind, or does not
      evaluate (`try_eval` returns `None` for an unbound name, an unparsable expression and a
      division by zero alike). It is recorded and the document is *not* ruled out.

    `verifier/shapes.py::satisfies` is the same evaluation with the third case folded into the
    second, which is right for a witness search -- a witness it cannot verify is a witness it should
    not use -- and wrong here: folding it in would let an unevaluable `assume` silently remove a
    binding from the run, and a dropped binding is the one outcome this mechanism must never have.
    The evaluator itself (`pkir.expr`) is the same one, and is not reimplemented.
    """
    undecided: list[str] = []
    for predicate in doc.assume:
        text = str(predicate)
        value = try_eval(text, dict(env))
        if value is None:
            undecided.append(text)
        elif not value:
            return False, text, undecided
    return True, None, undecided


@dataclass(frozen=True)
class BindingChoice:
    """The document chosen for one shape binding, or why no single one could be."""

    binding: dict[str, int]
    #: Index into the group's `documents`, or `None` when selection refused this binding.
    index: int | None
    #: The sentence a G1 diagnostic and a G4 result row carry when `index` is `None`.
    refusal: str | None = None
    #: `assume` predicates of the candidates that this binding could not decide, as
    #: `"<document>: <predicate>"`. Carried into the metrics so that a selection which was not
    #: decided by evidence is distinguishable from one that was.
    undecided: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"binding": dict(self.binding), "document_index": self.index}
        if self.refusal is not None:
            out["refused"] = self.refusal
        if self.undecided:
            out["undecided"] = list(self.undecided)
        return out


@dataclass(frozen=True)
class GroupSelection:
    """Which of one group's documents answers for each of the task's shape bindings."""

    group: str
    documents: tuple[str, ...]
    choices: tuple[BindingChoice, ...]  # one per shape binding, in the task's order
    unused: tuple[str, ...] = ()  # documents no binding selected
    problems: tuple[str, ...] = field(default_factory=tuple)

    def document_for(self, position: int) -> str | None:
        index = self.choices[position].index
        return None if index is None else self.documents[index]

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "documents": list(self.documents),
            "bindings": [choice.as_dict() for choice in self.choices],
        }
        if self.unused:
            out["unused"] = list(self.unused)
        if self.problems:
            out["problems"] = list(self.problems)
        return out


def group_selection(
    group: Group,
    parsed: Sequence[PkirDoc],
    graph: GraphDoc,
    bindings: Sequence[Mapping[str, int]],
) -> GroupSelection:
    """Select one document per shape binding for `group`, or refuse, naming the binding.

    A group naming a **single** document is returned unchanged: that document answers for every
    binding, exactly as it did before a group could name several. There is nothing to select
    between, and its `assume` is still enforced -- by the lowering, which emits the pin as a runtime
    check, so a binding the document does not fit is already a loud per-binding G4 failure quoting
    the violated predicate (`gpu/out/*/blk1024`: "assume violated: D == 1024"). Refusing it here
    instead would change the verdict of every single-document plan in the repo, which is a policy
    change and not this mechanism.

    With two or more documents there *is* a choice, and the rules are:

    * exactly one covering document -- selected;
    * **none** -- refused, naming the binding and what each candidate assumes. Never skipped: a
      skipped binding is a silent omission, which this project holds to be strictly worse than the
      crash it would replace, since a crash is at least visible;
    * **more than one** -- refused, naming both. Not the first, not the most specific: two documents
      that both claim a binding is a plan the author has to disambiguate, and picking one would mean
      the admitted result depends on document order.

    A document no binding selects is also reported. It lowers and verifies but is never
    differentially tested, so leaving it silent would admit an untested artifact.
    """
    documents = group.documents
    if len(documents) == 1:
        return GroupSelection(
            group=group.id,
            documents=documents,
            choices=tuple(BindingChoice(dict(binding), 0) for binding in bindings),
        )

    choices: list[BindingChoice] = []
    problems: list[str] = []
    for binding in bindings:
        label = _binding_label(binding)
        covering: list[int] = []
        refusals: list[str] = []
        undecided: list[str] = []
        for index, (display, doc) in enumerate(zip(documents, parsed, strict=True)):
            covers, refused, unknown = _covers(doc, _document_env(doc, graph, binding))
            undecided.extend(f"{display}: {text}" for text in unknown)
            if covers:
                covering.append(index)
            else:
                refusals.append(f"{display} assumes {refused}")
        if len(covering) == 1:
            choices.append(BindingChoice(dict(binding), covering[0], None, tuple(undecided)))
            continue
        if not covering:
            named = "; ".join(refusals[:_MAX_NAMED_CANDIDATES])
            elided = len(refusals) - _MAX_NAMED_CANDIDATES
            refusal = f"no document of group {group.id!r} covers shape binding {label}: {named}" + (
                f"; and {elided} more" if elided > 0 else ""
            )
        else:
            named = ", ".join(documents[index] for index in covering[:_MAX_NAMED_CANDIDATES])
            refusal = (
                f"shape binding {label} is covered by {len(covering)} documents of group "
                f"{group.id!r} ({named}); selection will not guess between them -- narrow one "
                f"document's assume so that exactly one covers it"
            )
        problems.append(refusal)
        choices.append(BindingChoice(dict(binding), None, refusal, tuple(undecided)))

    selected = {choice.index for choice in choices}
    unused = tuple(path for index, path in enumerate(documents) if index not in selected)
    if unused and bindings:
        problems.append(
            f"group {group.id!r} names {len(unused)} document(s) no shape binding selects "
            f"({', '.join(unused[:_MAX_NAMED_CANDIDATES])}); they would be lowered and verified "
            f"but never differentially tested"
        )
    return GroupSelection(
        group=group.id,
        documents=documents,
        choices=tuple(choices),
        unused=unused,
        problems=tuple(problems),
    )


def select_documents(
    plan: PlanDoc,
    docs: Mapping[str, Sequence[PkirDoc]],
    graph: GraphDoc,
    bindings: Sequence[Mapping[str, int]],
) -> dict[str, GroupSelection]:
    """`group_selection` for every group of the plan, keyed by group id."""
    return {
        group.id: group_selection(group, docs[group.id], graph, bindings) for group in plan.groups
    }


def _selection_diagnostics(
    plan: PlanDoc, selection: Mapping[str, GroupSelection], lines: LineMap
) -> list[Diagnostic]:
    """G1's view of selection: the plan's documents must cover the task's bindings, one each.

    Reported as `S-PARTITION`, the static code for "the plan does not partition what it must" --
    today the graph's ops over the groups, here the task's shape bindings over a group's documents.
    It is a **static** property of plan plus task plus `assume`, decidable before anything is
    lowered, so it is answered at G1 where a rejection costs the agent one check and exits 1. G3
    deliberately does not select: it lowers *every* document a group names, because selection is per
    binding and G3 has no bindings, so no selection failure is reachable there and §6's exit rule
    for a post-G2 G3 refusal is untouched.
    """
    diags: list[Diagnostic] = []
    for index, group in enumerate(plan.groups):
        for problem in selection[group.id].problems:
            diags.append(
                Diagnostic(
                    code="S-PARTITION",
                    message=problem,
                    file="plan.yaml",
                    line=loc_line(lines, ("groups", index, "pkir")),
                    pointer=f"/groups/{index}/pkir",
                    group=group.id,
                    hint=(
                        "each binding of task.shapes needs exactly one document whose assume holds"
                    ),
                )
            )
    return diags


def _task_for_bindings(task: Mapping[str, Any], bindings: Sequence[Mapping[str, int]]) -> dict:
    """`task` with its active shape set narrowed to `bindings`, in that order.

    How one document is run over only the bindings it was selected for, without teaching
    `difftest/groups.py` about documents: `run_group`, `run_group_nki` and `time_group` all read
    their shapes through `shape_bindings(task)`, so narrowing the set narrows the loop, and every
    result still comes back as one row per binding -- which is what keeps `_run_case`'s "a crash is
    a result, not an error" true per binding rather than per document.
    """
    name = task.get("shapes")
    shape_sets = {**(task.get("shape_sets") or {}), name: [dict(binding) for binding in bindings]}
    return {**task, "shape_sets": shape_sets}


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
    #: Group id -> the group's documents, **in plan order**. The list is only ever read once G0 has
    #: passed, which is what keeps it aligned with `group.documents`: a document that is missing or
    #: unparsable adds a diagnostic and no entry, and any G0 diagnostic rejects below.
    docs: dict[str, list[PkirDoc]] = {}
    g0: list[Diagnostic] = []
    for index, group in enumerate(plan.groups):
        parsed: list[PkirDoc] = []
        for display in group.documents:
            path = run_dir / display
            if not path.is_file():
                g0.append(
                    Diagnostic(
                        code="P-SCHEMA",
                        message=f"group {group.id!r} names missing PKIR file {display!r}",
                        file="plan.yaml",
                        line=loc_line(plan_lines, ("groups", index)),
                        pointer=f"/groups/{index}/pkir",
                        group=group.id,
                        hint=f"run `nomad scaffold {group.id}`",
                    )
                )
                continue
            doc, diags = parse_pkir(path, display=display)
            g0.extend(diags)
            if doc is not None:
                parsed.append(doc)
        docs[group.id] = parsed

    referenced = set(plan.documents())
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

    #: Which document answers for which shape binding, per group. Computed once and used by G1 (as a
    #: static property of plan + task) and by G4 (to run each document over its own bindings), so
    #: the gate that reports the problem and the gate that would trip over it never disagree.
    bindings = shape_bindings(task)
    selection = select_documents(plan, docs, graph, bindings)
    selection_metrics = {name: choice.as_dict() for name, choice in selection.items()}

    if gates_mode == "full":
        # G1: plan legality, then supported PKIR regions, then document/binding coverage.
        g1 = check_plan(plan, graph, catalog, run_dir, plan_lines)
        if not g1:
            for group in plan.groups:
                if not is_supported_group(graph, catalog, group):
                    continue
                # Every document of the group, not just the first: a document that is never checked
                # here but is lowered at G3 and run at G4 would be admitted unverified.
                for display, doc in zip(group.documents, docs[group.id], strict=True):
                    _, lines = load_yaml(run_dir / display)
                    g1.extend(check_pkir(doc, device, group, graph, plan, display, lines))
            g1.extend(_selection_diagnostics(plan, selection, plan_lines))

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
            # Per document, for the same reason as G1: an unverified document must not reach G4.
            per_document: dict[str, Any] = {}
            for display, doc in zip(group.documents, docs[group.id], strict=True):
                _, lines = load_yaml(run_dir / display)
                detail = verify_region_detail(doc, group, display, lines)
                equivalence = equivalence_report(doc, group, graph, plan, display, lines)
                g2.extend(detail.diagnostics)
                g2.extend(equivalence.diagnostics)
                per_document[display] = {**detail.as_dict(), "equivalence": equivalence.as_dict()}
            # One document: the group's entry is that document's report, as it has always been.
            # Several: the entry is the map, so no document's verdict is hidden behind another's.
            verify_metrics[group.id] = (
                next(iter(per_document.values()))
                if len(per_document) == 1
                else {"documents": per_document}
            )
        if g2:
            return _reject(
                run_dir,
                state,
                "verify",
                g2,
                checks_left=checks_left,
                tokens_used=tokens_used,
                metrics={"verify": verify_metrics, "selection": selection_metrics},
            )
        if upto == "G2":
            return _admit(
                run_dir,
                state,
                "verify",
                checks_left=checks_left,
                tokens_used=tokens_used,
                metrics={"verify": verify_metrics, "selection": selection_metrics},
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
    lower_metrics = {
        **artifact_metrics(artifacts, run_dir),
        "verify": verify_metrics,
        "selection": selection_metrics,
    }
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
        for name, artifact in artifacts.items():
            try:
                built[name] = artifact.kernel.build()
            except Exception as exc:  # external compiler output; keep the diagnostic bounded
                detail = f"cannot build lowered {name!r}: {type(exc).__name__}: {exc}"
                g4.append(
                    Diagnostic(
                        code="D-CRASH",
                        message=detail[:300],
                        file=name,
                        line=1,
                        pointer="/kernel",
                        group=artifact.group,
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
    for group in plan.groups:
        chosen = selection[group.id]
        #: One row per shape binding, in the task's order, each produced by the document that
        #: binding selected. The results stay **per binding**, not per document: that is what keeps
        #: `difftest/groups.py::_run_case`'s "a crash is a result, not an error" true of a binding,
        #: and what keeps `metrics.difftest[region]` the one-row-per-shape table it has always been.
        rows: list[tuple[ShapeResult, str | None] | None] = [None] * len(bindings)
        for index, document in enumerate(chosen.documents):
            positions = [at for at, choice in enumerate(chosen.choices) if choice.index == index]
            name = artifact_name(group.id, document, only=len(chosen.documents) == 1)
            artifact = artifacts.get(name)
            if not positions or artifact is None:
                continue  # no binding selected it, or G3 did not produce it and already rejected
            # Each document sees only the bindings it was selected for. `run_group` reads its
            # shapes through `shape_bindings(task)`, so narrowing the task narrows the loop.
            narrowed = _task_for_bindings(task, [bindings[at] for at in positions])
            try:
                if backend == "cuda":
                    results = run_group(
                        built[name],
                        artifact.kernel.function,
                        graph,
                        plan,
                        group,
                        narrowed,
                        lowered=artifact.kernel,
                    )
                else:
                    results = run_group_nki(
                        nki_candidates.get(name, artifact.kernel),
                        graph,
                        plan,
                        group,
                        narrowed,
                    )
            except Exception as exc:
                g4.append(
                    Diagnostic(
                        code="D-CRASH",
                        message=f"{type(exc).__name__}: {exc}"[:300],
                        file=document,
                        line=1,
                        pointer="/kernel",
                        group=group.id,
                    )
                )
                continue
            for at, result in zip(positions, results, strict=True):
                rows[at] = (result, document)
        for at, choice in enumerate(chosen.choices):
            if choice.index is not None:
                continue
            # A binding selection refused. It becomes a failing **row**, exactly as an artifact
            # whose declared arity cannot be supplied already does (`groups.py::_call_args`), so it
            # reaches the agent as a located per-binding `D-CRASH` naming the binding and what each
            # candidate document assumes. In `gates: full` this is unreachable -- G1 rejected the
            # same selection as `S-PARTITION` before anything was lowered -- and under
            # `gates: tests-only`, where G1 never ran, it is the only place the fact can be told.
            # What it must never be is absent: a binding missing from the table is the silent
            # omission the whole gate stack exists to prevent.
            refusal = (
                choice.refusal
                or f"no document covers shape binding {_binding_label(choice.binding)}"
            )
            # `None` for the document, because no document produced it -- that is the point.
            rows[at] = (ShapeResult(_binding_label(choice.binding), ok=False, error=refusal), None)
        produced = [pair for pair in rows if pair is not None]
        if produced:
            difftest_metrics[group.id] = [
                # `document` is added only for a group that names several, so every row a
                # single-document group has ever recorded keeps exactly the keys it had.
                (
                    {**result.__dict__, "document": document}
                    if len(chosen.documents) > 1
                    else result.__dict__
                )
                for result, document in produced
            ]
        for result, document in produced:
            if result.error:
                g4.append(
                    Diagnostic(
                        code="D-CRASH",
                        message=f"{result.shape}: {result.error}"[:300],
                        file=document or group.pkir,
                        line=1,
                        pointer="/body",
                        group=group.id,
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
                        file=document or group.pkir,
                        line=1,
                        pointer="/body",
                        group=group.id,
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
        for group in plan.groups:
            chosen = selection[group.id]
            timing_rows: list[dict[str, Any]] = []
            # One row per binding, from the document that binding selected -- a binding no document
            # covers is timed by none of them and says so, rather than going missing from the table.
            for at, choice in enumerate(chosen.choices):
                binding = bindings[at]
                if choice.index is None:
                    timing_rows.append({"shape": _binding_label(binding), "error": choice.refusal})
                    continue
                document = chosen.documents[choice.index]
                name = artifact_name(group.id, document, only=len(chosen.documents) == 1)
                try:
                    case = group_case(graph, plan, group, binding, device="cpu")
                    measured = nki_candidates[name].benchmark(*case.inputs)
                except Exception as exc:
                    timing_rows.append(
                        {"shape": str(binding), "error": f"{type(exc).__name__}: {exc}"}
                    )
                    continue
                timing_rows.append(
                    {"shape": case.shape_id, **measured, "torch_ms": None, "speedup": None}
                )
            device_timing[group.id] = timing_rows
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
    excluded: dict[str, list[str]] = {"error": [], "no-baseline": [], "other": []}
    for group in plan.groups:
        chosen = selection[group.id]
        # One row per binding again, each timed by the document that binding selected, and a
        # binding no document covers carries its refusal instead of disappearing from the table.
        measured_rows: list[dict[str, Any] | None] = [
            None
            if choice.index is not None
            else {"shape": _binding_label(choice.binding), "error": choice.refusal}
            for choice in chosen.choices
        ]
        only = len(chosen.documents) == 1
        failed: str | None = None
        for index, document in enumerate(chosen.documents):
            positions = [at for at, choice in enumerate(chosen.choices) if choice.index == index]
            name = artifact_name(group.id, document, only=only)
            artifact = artifacts.get(name)
            if not positions or artifact is None:
                continue
            try:
                rows = time_group(
                    built[name],
                    artifact.kernel.function,
                    graph,
                    plan,
                    group,
                    _task_for_bindings(task, [bindings[at] for at in positions]),
                    lowered=artifact.kernel,
                )
            except Exception as exc:
                failed = f"{type(exc).__name__}: {exc}"
                for at in positions:  # this document's bindings are not timed, and say so
                    measured_rows[at] = {"shape": _binding_label(bindings[at]), "error": failed}
                continue
            for at, row in zip(positions, rows, strict=True):
                measured_rows[at] = row
        if only and failed is not None:
            # A one-document group that raised keeps the whole-group error entry it always had.
            timing[group.id] = {"error": failed}
            continue
        rows = [row for row in measured_rows if row is not None]
        timing[group.id] = rows
        for row in rows:
            value = row.get("speedup")
            if value is not None and float(value) > 0:
                speedups.append(float(value))
            elif "error" in row:
                # Timed nothing: the row carries its own reason string already.
                excluded["error"].append(f"{group.id}/{row.get('shape')}")
            elif row.get("torch_ms") is None:
                # Timed fine, but the group has no entry in `GROUP_BASELINES`, so there is no
                # denominator -- `norm` is the standing case. Not a failure, and not a speedup.
                excluded["no-baseline"].append(f"{group.id}/{row.get('shape')}")
            else:
                excluded["other"].append(f"{group.id}/{row.get('shape')}")
    geomean = (
        math.exp(sum(math.log(value) for value in speedups) / len(speedups)) if speedups else None
    )
    # A bare `geomean_speedup` says nothing about how many rows it covers, and the first whole-block
    # G5 (20261215-072005) covered 8 of 12: two `split` rows erroring and two `norm` rows with no
    # baseline. Quoted alone that is a block-wide speedup over a subset chosen by which rows
    # happened to work -- the exact shape of claim §7 forbids. So the denominator ships beside the
    # number, and it ships *even when coverage is total*, so that "every row counted" is
    # distinguishable from "nobody looked".
    counted = len(speedups)
    missing = sum(len(names) for names in excluded.values())
    coverage = {
        "rows_counted": counted,
        "rows_total": counted + missing,
        "excluded": {reason: names for reason, names in excluded.items() if names},
    }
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
            "geomean_coverage": coverage,
        },
    )
