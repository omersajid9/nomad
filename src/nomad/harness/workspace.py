"""Run workspace lifecycle (agent-contract §2, §8)."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from nomad.devicespec.spec import DeviceSpec, load_device
from nomad.graph.catalog import DEFAULT_CATALOG
from nomad.graph.ingest import graph_from_export, load_export
from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.harness.templates import kernel_doc_for_binding, scaffold_group
from nomad.pkir.models import PkirDoc
from nomad.reference.block import (
    TASK_SHAPES,
    graph_attention_block,
    graph_norm_qkv,
    graph_qkv_proj,
)
from nomad.yaml_lines import load_yaml

READ_ONLY = ["task.yaml", "devicespec.yaml", "graph.yaml", "catalog.yaml"]


def resolve_run_dir(run_dir: str | Path) -> Path:
    path = Path(run_dir)
    if not path.is_absolute() and path.parent == Path("."):
        return Path("results") / "runs" / path
    return path


def _dump(path: Path, data: Any) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _builtin_graph(task: str) -> dict[str, Any]:
    if task == "qkv_proj":
        return graph_qkv_proj()
    if task == "attention_block":
        return graph_attention_block()
    if task == "norm_qkv":
        # The attention block's first two ops as a standalone graph, so the fused RMSNorm->QKV
        # region can be the subject of a run instead of only a hand-built workspace.
        return graph_norm_qkv()
    raise ValueError(f"unknown task {task!r}; expected qkv_proj, attention_block or norm_qkv")


def _plan_unfused(graph: GraphDoc) -> dict[str, Any]:
    return {
        "plan": 0,
        "graph": graph.graph,
        "groups": [
            {
                "id": op.id,
                "pattern": "single",
                "ops": [op.id],
                "pkir": f"kernels/{op.id}.pkir.yaml",
            }
            for op in graph.ops
        ],
        "layouts": {},
        "rewrites": [],
    }


def task_bindings(task_doc: dict[str, Any]) -> list[dict[str, int]]:
    """The task's active shape bindings, read without importing the difftest stack (and torch).

    Same rule as `difftest.groups.shape_bindings`, which is the authority; this is a scaffold-time
    reader, and `nomad init` must not pull torch in to answer it.
    """
    shapes = (task_doc.get("shape_sets") or {}).get(task_doc.get("shapes")) or []
    return [{str(k): int(v) for k, v in binding.items()} for binding in shapes]


def _document_stem(path: str) -> str:
    name = Path(path).name
    return name[: -len(".pkir.yaml")] if name.endswith(".pkir.yaml") else Path(path).stem


def _binding_suffix(doc: PkirDoc, fallback: int) -> str:
    """`_d1024` for a document whose `assume` pins `D == 1024`; `_s3` when it pins nothing.

    The name is read back out of the document's own pins rather than invented from the binding, so
    the file name and the `assume` the gates select on can never disagree. `pins_from_assume` is the
    existing reader of exactly that (`verifier/shapes.py`), and is reused rather than re-derived.
    """
    from nomad.verifier.shapes import pins_from_assume, tile_env

    params = {str(name) for name in doc.params if isinstance(name, str)}
    pins = pins_from_assume(doc, params, tile_env(doc))
    if not pins:
        return f"_s{fallback}"
    return "".join(f"_{name.lower()}{value}" for name, value in sorted(pins.items()))


def scaffold_group_per_binding(
    run_dir: str | Path,
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    device: str,
    bindings: list[dict[str, int]],
    *,
    template: bool = True,
) -> list[str]:
    """Scaffold one PKIR document per shape binding for `group`; return the plan-relative paths.

    The scaffold-side half of the per-binding mechanism, and the only `src/` caller of
    `templates.kernel_doc_for_binding`. A region whose document bakes a bound extent in -- the
    RMSNorm mean divisor, the head templates' `tile.k`, which PKIR v0.3 can only spell as literals
    (`docs/blockers.md` B13) -- gets one document per binding, each stating in its own `assume` what
    it is correct for, which is what `harness/check.py` selects on.

    **Two bindings that produce the same document get one document, not two.** `qkv` and `out` are
    plain GEMMs: they bake in nothing, come back byte-identical at both of the block's bindings, and
    are measured correct at both on silicon. A second copy would be covered by two documents at
    every binding, which selection must then refuse as ambiguous -- so deduplicating here is not an
    optimization, it is the difference between a legal plan and an illegal one. Deduplication is on
    the serialized document, so it is exact rather than a guess about which regions are general.

    The single-document case keeps the group's canonical `kernels/<group>.pkir.yaml` name, so a task
    that binds one shape -- and any region needing only one document -- scaffolds exactly the file
    it always did.
    """
    run_dir = Path(run_dir)
    ordered: list[tuple[str, dict[str, Any]]] = []
    for binding in bindings:
        doc = kernel_doc_for_binding(graph, plan, group, device, binding, template=template)
        text = yaml.safe_dump(doc, sort_keys=False)
        if text not in {seen for seen, _ in ordered}:
            ordered.append((text, doc))
    if not ordered:  # a task with no shape bindings has nothing to specialize for
        return [
            str(
                scaffold_group(run_dir, graph, plan, group, device, template=template).relative_to(
                    run_dir
                )
            )
        ]

    stem = _document_stem(group.pkir)
    paths: list[str] = []
    for index, (text, doc) in enumerate(ordered):
        parsed = PkirDoc.model_validate(doc)
        name = (
            group.pkir
            if len(ordered) == 1
            else f"kernels/{stem}{_binding_suffix(parsed, index)}.pkir.yaml"
        )
        path = run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        paths.append(name)
    return paths


def _task_doc(
    task: str, mode: str = "graph", start: str = "unfused", device: str = "sm86"
) -> dict[str, Any]:
    shape_name = "block_v0" if task == "attention_block" else "qkv_v0"
    return {
        "contract": 0,
        "task": task,
        "device": device,
        "shapes": shape_name,
        "shape_sets": TASK_SHAPES,
        "mode": mode,
        "gates": "full",
        "start": start,
        "seed": 0,
        "budget": {"checks": 40, "tokens": None, "wall_clock_min": 120},
    }


def hash_readonly(run_dir: str | Path, mode: str = "graph") -> dict[str, str]:
    run_dir = Path(run_dir)
    names = list(READ_ONLY)
    if mode == "kernel":
        names.append("plan.yaml")
    hashes: dict[str, str] = {}
    for name in names:
        path = run_dir / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def read_task(run_dir: str | Path) -> dict[str, Any]:
    data, _ = load_yaml(Path(run_dir) / "task.yaml")
    return data


def read_state(run_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))


def write_state(run_dir: str | Path, state: dict[str, Any]) -> None:
    (Path(run_dir) / "run.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def log_event(run_dir: str | Path, event: dict[str, Any]) -> None:
    event = {"ts": datetime.now(UTC).isoformat(), **event}
    with (Path(run_dir) / "log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def verify_readonly(run_dir: str | Path, state: dict[str, Any]) -> str | None:
    current = hash_readonly(run_dir, state.get("mode", "graph"))
    expected = state.get("hashes", {})
    for name, digest in expected.items():
        if current.get(name) != digest:
            return f"read-only file changed: {name}"
    return None


def admit_snapshot(
    run_dir: str | Path,
    metrics: dict[str, Any] | None = None,
    submission: int | None = None,
) -> Path:
    run_dir = Path(run_dir)
    index_path = run_dir / "snapshots" / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else []
    number = len(index) + 1
    target = run_dir / "snapshots" / f"{number:03d}"
    target.mkdir(parents=True, exist_ok=False)
    for name in ["plan.yaml", "task.yaml", "devicespec.yaml", "graph.yaml", "catalog.yaml"]:
        if (run_dir / name).is_file():
            shutil.copy2(run_dir / name, target / name)
    if (run_dir / "kernels").is_dir():
        shutil.copytree(run_dir / "kernels", target / "kernels")
    if (run_dir / "lowered").is_dir():
        shutil.copytree(run_dir / "lowered", target / "lowered")
    latest = run_dir / "diagnostics" / "latest.json"
    if latest.is_file():
        (target / "diagnostics").mkdir(exist_ok=True)
        shutil.copy2(latest, target / "diagnostics" / "latest.json")
    if submission is None:
        submission = read_state(run_dir).get("submission", 0)
    index.append(
        {
            "snapshot": f"snapshots/{number:03d}",
            "submission": submission,
            "metrics": metrics,
        }
    )
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return target


def init_run(
    task: str,
    run_dir: str | Path,
    *,
    graph_path: str | Path | None = None,
    export_path: str | Path | None = None,
    mode: str = "graph",
    start: str = "unfused",
    device: str = "sm86",
    per_binding: bool = False,
) -> Path:
    """Create a run workspace. ``init`` is harness-only; the agent never calls it.

    ``per_binding`` scaffolds **one document per shape binding** for any region whose document bakes
    a bound extent in, and writes the group's ``pkir`` as the list of them (`graph/plan.py`). It is
    off by default on purpose, and the default is a *contract* decision rather than a wiring one:
    `start: unfused` is agent-contract §8's start state, the measured "one agent repair spent on a
    schema limitation" of `docs/blockers.md` B13 is a claim about exactly that start state, and
    several tests and `scripts/repro_cpu.sh` assert the unpinned scaffold by name. Flipping the
    default is one word here; what it costs is those claims, so it is not this function's call.
    """

    if mode == "kernel" and start in {"unfused", "scratch"}:
        raise ValueError("kernel mode requires start: <plan path or run dir>")

    if graph_path is not None:
        data, _ = load_yaml(graph_path)
        graph = GraphDoc.model_validate(data)
        graph_doc = graph.model_dump(by_alias=True, exclude_none=True)
        task = graph.graph
    elif export_path is not None:
        graph_doc = graph_from_export(load_export(export_path), name=task)
        graph = GraphDoc.model_validate(graph_doc)
        task = graph.graph
    else:
        graph_doc = _builtin_graph(task)
        graph = GraphDoc.model_validate(graph_doc)

    run_dir = resolve_run_dir(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "kernels").mkdir()
    (run_dir / "diagnostics").mkdir()
    (run_dir / "snapshots").mkdir()

    task_doc = _task_doc(task, mode=mode, start=start, device=device)
    _dump(run_dir / "task.yaml", task_doc)
    device: DeviceSpec = load_device(task_doc["device"])
    _dump(run_dir / "devicespec.yaml", device.model_dump(by_alias=True))
    _dump(run_dir / "graph.yaml", graph_doc)
    shutil.copy2(DEFAULT_CATALOG, run_dir / "catalog.yaml")

    template = True
    if start == "unfused":
        plan_doc = _plan_unfused(graph)
    elif start == "scratch":
        plan_doc = _plan_unfused(graph)
        template = False
    else:
        source = Path(start)
        plan_path = source / "plan.yaml" if source.is_dir() else source
        data, _ = load_yaml(plan_path)
        plan_doc = PlanDoc.model_validate(data).model_dump()
        if plan_doc["graph"] != graph.graph:
            raise ValueError(f"start plan targets graph {plan_doc['graph']!r}, not {graph.graph!r}")
        if source.is_dir() and (source / "kernels").is_dir():
            shutil.copytree(source / "kernels", run_dir / "kernels", dirs_exist_ok=True)
        template = False
    plan = PlanDoc.model_validate(plan_doc)
    bindings = task_bindings(task_doc)
    for index, group in enumerate(plan.groups):
        if (run_dir / group.pkir).is_file():
            continue  # a `start: <plan>` run brought its own documents, list spelling included
        if per_binding:
            names = scaffold_group_per_binding(
                run_dir, graph, plan, group, device.name, bindings, template=template
            )
            # One name stays the bare string every plan has always written; several become the
            # list, which is the whole point of the group carrying more than one document.
            plan_doc["groups"][index]["pkir"] = names[0] if len(names) == 1 else names
        else:
            scaffold_group(run_dir, graph, plan, group, device.name, template=template)
    # Dumped after scaffolding, not before: per-binding scaffolding is what decides how many
    # documents a group names, so the plan on disk has to be written once that is known.
    _dump(run_dir / "plan.yaml", plan_doc)
    plan = PlanDoc.model_validate(plan_doc)

    state = {
        "run_id": run_dir.name,
        "task": task,
        "mode": mode,
        "start": start,
        "created": datetime.now(UTC).isoformat(),
        "closed": False,
        "submission": 0,
        "checks_used": 0,
        "tokens_used": None,
        "admitted_snapshots": [],
        "hashes": hash_readonly(run_dir, mode),
    }
    write_state(run_dir, state)
    (run_dir / "log.jsonl").touch()
    log_event(run_dir, {"cmd": "init", "task": task, "exit": 0})
    return run_dir


def submit(run_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    run_dir = Path(run_dir)
    state = read_state(run_dir)
    index_path = run_dir / "snapshots" / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else []
    admitted = [entry for entry in index if entry.get("metrics") is not None]
    if not admitted:
        admitted = index  # v0 G1 has no metrics; the latest admitted snapshot is the fallback
    chosen = admitted[-1] if admitted else None
    metrics = chosen.get("metrics") if chosen else None
    if metrics and "timing" in metrics:
        note = "admitted with measured G5 timing"
    elif metrics and "difftest" in metrics:
        note = "admitted at G4; G5 timing not recorded"
    elif metrics and "lowered" in metrics:
        note = "admitted at G3; difftest and timing not recorded"
    else:
        note = "admitted at G1; lowering and timing not recorded"
    result = {
        "status": "admitted" if chosen else "failed",
        "snapshot": chosen["snapshot"] if chosen else None,
        "submission": state.get("submission", 0),
        "checks_used": state.get("checks_used", 0),
        "metrics": metrics,
        "note": note,
    }
    path = run_dir / "result.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    state["closed"] = True
    write_state(run_dir, state)
    log_event(run_dir, {"cmd": "submit", "exit": 0, "result": result})
    return path, result
