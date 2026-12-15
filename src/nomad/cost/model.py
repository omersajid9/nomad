"""Analytic cost estimate for ``nomad cost`` (pkir-spec §6; G5 is not implemented)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nomad.devicespec.spec import DeviceSpec, load_device_from_path
from nomad.graph.catalog import load_catalog
from nomad.graph.plan import PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.graph.static import is_supported_group
from nomad.harness.workspace import read_task
from nomad.pkir.expr import try_eval
from nomad.pkir.models import Buffer, PkirDoc, Placement, parse_pkir
from nomad.yaml_lines import load_yaml

_ELEM_BYTES = {"f16": 2, "f32": 4}


def _shape(shape: list[Any], env: dict[str, int]) -> list[int] | None:
    out: list[int] = []
    for part in shape:
        if isinstance(part, int):
            out.append(part)
            continue
        value = try_eval(str(part), env)
        if value is None:
            return None
        out.append(int(value))
    return out


def _footprint(buffer: Buffer, tile: dict[str, int]) -> int | None:
    if not buffer.shape:
        return None
    rows = try_eval(str(buffer.shape[0]), tile)
    if rows is None:
        return None
    if buffer.stride:
        width = try_eval(str(buffer.stride[0]), tile)
    elif len(buffer.shape) > 1:
        width = try_eval(str(buffer.shape[1]), tile)
    else:
        width = 1
    if width is None:
        return None
    return int(rows) * int(width) * _ELEM_BYTES[buffer.dtype] * (buffer.stages or 1)


def _tier_bytes(doc: PkirDoc, device: DeviceSpec, tile: dict[str, int]) -> dict[str, int]:
    """Footprint per resolved physical tier name (contract §5.1)."""

    totals: dict[str, int] = {}
    for buffer in doc.buffers.values():
        try:
            name = device.tier_name_for(buffer.tier)
        except KeyError:
            continue  # G1 reports the unresolvable tier; cost stays silent rather than guessing.
        size = _footprint(buffer, tile)
        if size is None:
            continue
        totals[name] = totals.get(name, 0) + size
    return totals


def _role_bytes(device: DeviceSpec, tier_bytes: dict[str, int], role: str) -> int:
    """Bytes resident in the tier(s) carrying ``role``; the legacy shared/register columns."""

    tiers = device.memory_tiers
    return sum(size for name, size in tier_bytes.items() if role in tiers[name].roles)


def _occupancy(
    device: DeviceSpec, tier_bytes: dict[str, int], placement: Placement | None
) -> int | None:
    """Regions resident per parallel unit, over only the terms the device declares (contract §7).

    The two terms are the on-chip staging capacity (the ``scratch``-role tier) and the resident
    worker budget (``runtime.workers_per_unit_max``). A device declaring neither yields ``None``:
    a guessed occupancy is indistinguishable from a measured one in the final table.
    """

    terms: list[int] = []
    for name, size in tier_bytes.items():
        tier = device.memory_tiers[name]
        if size > 0 and "scratch" in tier.roles:
            terms.append(tier.capacity_bytes // size)
    workers_per_unit = device.runtime.workers_per_unit_max
    if workers_per_unit is not None and placement is not None:
        terms.append(workers_per_unit // placement.workers)
    return min(terms) if terms else None


def estimate(run_dir: str | Path, group_id: str | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    task = read_task(run_dir)
    graph_data, _ = load_yaml(run_dir / "graph.yaml")
    graph = GraphDoc.model_validate(graph_data)
    plan_data, _ = load_yaml(run_dir / "plan.yaml")
    plan = PlanDoc.model_validate(plan_data)
    catalog = load_catalog(run_dir / "catalog.yaml")
    device = load_device_from_path(run_dir / "devicespec.yaml")

    shape_name = task.get("shapes")
    shape_sets = task.get("shape_sets") or {}
    bindings = (shape_sets.get(shape_name) or [{}])[0]
    env = {k: int(v) for k, v in bindings.items()}

    groups: list[dict[str, Any]] = []
    for group in plan.groups:
        if group_id is not None and group.id != group_id:
            continue
        if not is_supported_group(graph, catalog, group):
            groups.append({"group": group.id, "status": "unsupported"})
            continue
        doc, diags = parse_pkir(run_dir / group.pkir, display=group.pkir)
        if doc is None:
            groups.append({"group": group.id, "status": "unparsed", "diagnostics": diags})
            continue
        op = graph.op(group.ops[0])
        act_shape = _shape(graph.tensors[op.in_[0]].shape, env)
        weight_shape = _shape(graph.tensors[op.in_[1]].shape, env)
        if (
            act_shape is None
            or weight_shape is None
            or len(act_shape) < 2
            or len(weight_shape) != 2
        ):
            groups.append({"group": group.id, "status": "symbolic"})
            continue
        m, k = act_shape[0], act_shape[-1]
        n, wk = weight_shape
        if wk != k:
            groups.append({"group": group.id, "status": "shape-mismatch"})
            continue
        tile = {"tile.m": doc.tile.m, "tile.n": doc.tile.n, "tile.k": doc.tile.k}
        k_tiles = (k + doc.tile.k - 1) // doc.tile.k
        flops = 2 * m * n * k
        bytes_per_block = (doc.tile.m + doc.tile.n) * doc.tile.k * 2 * k_tiles
        bytes_per_block += doc.tile.m * doc.tile.n * 2
        tier_bytes = _tier_bytes(doc, device, tile)
        placement = doc.placement_for(device.name)
        groups.append(
            {
                "group": group.id,
                "status": "ok",
                "kernel": doc.kernel,
                "shape": {"M": m, "N": n, "K": k},
                "tile": {"m": doc.tile.m, "n": doc.tile.n, "k": doc.tile.k},
                "flops": flops,
                "bytes_per_block": bytes_per_block,
                "tier_bytes": tier_bytes,
                "shared_bytes": _role_bytes(device, tier_bytes, "scratch"),
                "register_bytes": _role_bytes(device, tier_bytes, "register"),
                "occupancy_hint": _occupancy(device, tier_bytes, placement),
                "estimated": True,
            }
        )

    if group_id is not None and not groups:
        raise KeyError(f"unknown group {group_id!r}")
    return {
        "device": device.name,
        "model": device.model,
        "shapes": shape_name,
        "bindings": env,
        "groups": groups,
        "estimated": True,
    }
