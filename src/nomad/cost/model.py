"""Analytic cost estimate for ``nomad cost`` (pkir-spec §6; G5 is not implemented).

The model reads the PKIR a group declares and the target ``DeviceSpec``, and reports *what the
document asks the device to do*: footprint per memory tier, occupancy, and one contribution per
construct in the region's body. Nothing here is a measurement; every group carries
``estimated: true``.

Two rules govern the numbers:

**Count from the document, not from the shape table.** A construct's element-ops are counted per
execution (one tile) and multiplied by the enclosing loop trip counts and the grid's block count,
so a fused prologue recomputed once per column block is counted once per column block — which is
exactly the cost a fusion pays and the reason `nomad cost` must not report a fused region's cost as
its GEMM's cost.

**An absent device constant propagates as ``null``** (portability contract §7). Each time term
names the ``cost.*`` key its rate came from; when the spec does not carry that key the term is
``null`` and the key is named in ``missing``. ``trn2.yaml`` declares ``cost.peak_flops: {}`` because
no clock figure could be sourced, so every arithmetic term on `trn2` is ``null``; no DeviceSpec key
carries an *on-chip* movement rate at all, so a movement-only construct (``broadcast``, ``layout``,
``fill``, and a ``copy`` between two on-chip buffers) is ``null`` on **both** devices. A guessed
constant would be indistinguishable from a sourced one in the final table, which is the failure mode
this project exists to criticize.

``estimate.seconds`` is therefore ``null`` whenever any declared term is ``null``;
``estimate.seconds_costed`` is the partial sum over the terms that *are* costable and is a lower
bound, never the region's time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nomad.devicespec.spec import DeviceSpec, load_device_from_path
from nomad.graph.catalog import load_catalog
from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc, OpDecl
from nomad.graph.static import is_supported_group
from nomad.harness.workspace import read_task
from nomad.pkir.expr import try_eval
from nomad.pkir.models import STEP_KINDS, Buffer, PkirDoc, Placement, parse_pkir, step_kind
from nomad.yaml_lines import load_yaml

_ELEM_BYTES = {"f16": 2, "f32": 4}

#: Constructs whose time term is arithmetic. Their on-chip operand traffic is implied by the op
#: count (a lane op reads and writes its own operands), so it is counted in ``bytes`` but not
#: charged a second time as movement.
_ARITHMETIC = frozenset({"matmul", "reduce", "elementwise"})

#: Constructs that only move data; their time term is a movement rate.
_MOVEMENT = frozenset({"copy", "fill", "broadcast", "layout"})

#: Why there is no on-chip movement rate to charge against. Named in full so a reader of the
#: estimate sees which DeviceSpec key would have to exist, rather than an unexplained ``null``.
_NO_ON_CHIP_RATE = (
    "no DeviceSpec key carries an on-chip movement rate: `cost` declares peak_flops and "
    "bandwidth_bytes_s (off-chip) only"
)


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
    """Regions resident per parallel unit, or ``None`` when the device declares no residency.

    Occupancy is only a quantity on a device that *has* block residency: one that states how many
    workers stay resident per parallel unit (``runtime.workers_per_unit_max`` -- an SM's warp
    budget) and a region that states how many workers it uses (``placement.workers``). That pair is
    the rule; the on-chip staging capacity (the ``scratch``-role tier) only caps it.

    Trainium has no SM-style residency of several regions per NeuronCore, and ``trn2.yaml`` omits
    ``workers_per_unit_max`` on purpose and says so in a comment. The capacity ratio on its own --
    ``sbuf_capacity // footprint`` -- is a footprint fact, not an occupancy, and reporting it as one
    put a fabricated ``occupancy_hint: 774`` inside an admitted trn2 report. That is the guessed
    ``or 48`` default this model already had removed once (contract §7), so absence propagates:
    no declared residency, no number.
    """

    workers_per_unit = device.runtime.workers_per_unit_max
    if workers_per_unit is None or placement is None:
        return None
    terms = [workers_per_unit // placement.workers]
    for name, size in tier_bytes.items():
        tier = device.memory_tiers[name]
        if size > 0 and "scratch" in tier.roles:
            terms.append(tier.capacity_bytes // size)
    return min(terms)


# --------------------------------------------------------------------- device rates


def _lane_rate(device: DeviceSpec, dtype: str) -> tuple[float | None, str]:
    """FLOP/s for lane-wise (non-matmul) arithmetic in ``dtype``, else ``None`` and the reason.

    ``cost.peak_flops`` is keyed by dtype, not by functional unit. When ``dtype`` is the dtype the
    device declares its *matmul* operands in, ``peak_flops[dtype]`` is that matmul unit's rate and
    the spec carries no lane rate for it (on an A40, ``peak_flops.f16`` is the tensor-core figure,
    not the CUDA-core one), so this yields ``None`` rather than charging lane-wise work at the
    tensor-core rate.
    """

    peak = device.cost.peak_flops.get(dtype)
    if peak is None:
        return None, f"cost.peak_flops.{dtype} is not declared"
    matmul = device.capabilities.matmul
    if matmul is not None and matmul.a.dtype == dtype:
        return None, (
            f"cost.peak_flops.{dtype} is the capabilities.matmul rate; the spec carries no "
            f"lane-arithmetic rate for {dtype}"
        )
    return float(peak), ""


def _matmul_rate(device: DeviceSpec, dtype: str) -> tuple[float | None, str]:
    """FLOP/s for the declared matmul unit, else ``None`` and the ``cost.*`` key that is absent."""

    peak = device.cost.peak_flops.get(dtype)
    if peak is None:
        return None, f"cost.peak_flops.{dtype} is not declared"
    return float(peak), ""


def _global_rate(device: DeviceSpec) -> tuple[float | None, str]:
    """Bytes/s to and from the ``global``-role tier, else ``None`` and the absent key."""

    bandwidth = device.cost.bandwidth_bytes_s
    if bandwidth is None:
        return None, "cost.bandwidth_bytes_s is not declared"
    return float(bandwidth), ""


# ------------------------------------------------------- per-construct contributions


@dataclass
class _Work:
    """What one construct asks of the device, summed over every execution in the region."""

    steps: int = 0
    executions: int = 0
    elements: int = 0  # destination elements written
    flops: dict[str, int] = field(default_factory=dict)  # element-ops, per dtype computed in
    global_bytes: int = 0  # traffic to/from the global-role tier
    on_chip_bytes: int = 0  # traffic between on-chip buffers
    symbolic: list[str] = field(default_factory=list)  # extents/trips that did not evaluate


def _buffer_name(ref: str) -> str:
    """The buffer or tensor a step field names, with any slice or stage index dropped."""

    return str(ref).split("[", 1)[0].strip()


def _elements(buffer: Buffer, tile: dict[str, int]) -> int | None:
    """Logical elements in one slot of ``buffer`` (``stages`` rotates slots; a step touches one)."""

    total = 1
    for dim in buffer.shape:
        value = try_eval(str(dim), tile)
        if value is None:
            return None
        total *= int(value)
    return total


@dataclass(frozen=True)
class _Ref:
    name: str
    elements: int | None  # None for a tensor slice: the extent lives in the slice, not the shape
    dtype: str | None
    global_: bool


def _resolve(ref: str, doc: PkirDoc, tile: dict[str, int]) -> _Ref:
    """Classify one ``src``/``dst``/``a``/``b``/``acc``/``operand`` reference."""

    name = _buffer_name(ref)
    buffer = doc.buffers.get(name)
    if buffer is not None:
        return _Ref(name, _elements(buffer, tile), buffer.dtype, global_=False)
    tensor = doc.tensors.get(name)
    if tensor is not None:
        return _Ref(name, None, tensor.dtype, global_=True)
    return _Ref(name, None, None, global_=False)


def _step_refs(kind: str, payload: Any) -> tuple[list[str], list[str]]:
    """``(reads, writes)`` for one step, as reference strings."""

    if kind == "fill":
        return [], [payload.dst]
    if kind == "copy":
        return [payload.src], [payload.dst]
    if kind == "matmul":
        return [payload.a, payload.b, payload.acc], [payload.acc]
    if kind == "elementwise":
        reads = [payload.src]
        if isinstance(payload.operand, str):
            reads.append(payload.operand)
        return reads, [payload.dst]
    if kind in {"reduce", "broadcast", "layout"}:
        return [payload.src], [payload.dst]
    return [], []


def _ops(
    kind: str, payload: Any, doc: PkirDoc, tile: dict[str, int], refs: list[_Ref]
) -> tuple[int, str | None]:
    """``(element-ops, the dtype they are computed in)`` for one execution.

    Movement-only constructs perform none. A matmul's ops are charged in its *operand* dtype, which
    is the unit ``capabilities.matmul`` describes; its accumulator dtype is a different unit's.
    """

    if kind == "elementwise":
        return (refs[-1].elements or 0), refs[-1].dtype  # one op per destination element
    if kind == "reduce":
        return (refs[0].elements or 0), refs[-1].dtype  # one accumulate per source element
    if kind == "matmul":
        acc = refs[-1].elements or 0
        operand = doc.buffers.get(_buffer_name(payload.a))
        if operand is None or not operand.shape:
            return 0, None
        contraction = try_eval(str(operand.shape[-1]), tile)
        if contraction is None:
            return 0, None
        return 2 * acc * int(contraction), operand.dtype
    return 0, None


def _account(
    kind: str, payload: Any, doc: PkirDoc, tile: dict[str, int], count: int, work: _Work
) -> None:
    """Add ``count`` executions of one step to ``work``."""

    read_refs, write_refs = _step_refs(kind, payload)
    reads = [_resolve(ref, doc, tile) for ref in read_refs]
    writes = [_resolve(ref, doc, tile) for ref in write_refs]
    known = [ref.elements for ref in reads + writes if ref.elements is not None]
    # A copy's global side carries its extent in the slice, not in a shape; the on-chip side of the
    # same copy fixes it, which is the only shape a template realizes (pkir-spec §8).
    extent = max(known) if known else None
    if extent is None:
        work.symbolic.append(f"no buffer extent to size {[ref.name for ref in writes]}")
        work.steps += 1
        return

    work.steps += 1
    work.executions += count
    for ref in writes:
        work.elements += count * (ref.elements if ref.elements is not None else extent)
    ops, dtype = _ops(kind, payload, doc, tile, reads + writes)
    if ops and dtype:
        work.flops[dtype] = work.flops.get(dtype, 0) + count * ops
    for ref in reads + writes:
        elements = ref.elements if ref.elements is not None else extent
        if ref.dtype is None:
            continue
        moved = count * elements * _ELEM_BYTES[ref.dtype]
        if ref.global_:
            work.global_bytes += moved
        else:
            work.on_chip_bytes += moved


def _walk(
    body: list[Any],
    doc: PkirDoc,
    tile: dict[str, int],
    env: dict[str, int],
    count: int | None,
    out: dict[str, _Work],
    uncosted: dict[str, int],
) -> None:
    """Accumulate every step in ``body``, ``count`` executions each, into ``out``."""

    for step in body:
        kind, payload = _step_of(step)
        if kind is None:
            continue
        if kind == "for":
            trips = try_eval(str(payload.trips), {**env, **tile})
            inner = None if trips is None or count is None else count * int(trips)
            _walk(payload.body, doc, tile, env, inner, out, uncosted)
            continue
        if kind not in _ARITHMETIC and kind not in _MOVEMENT:
            uncosted[kind] = uncosted.get(kind, 0) + 1  # v0.3 constructs: rescale, mask
            continue
        work = out.setdefault(kind, _Work())
        if count is None:
            work.steps += 1
            work.symbolic.append(
                "the grid's block count or an enclosing `for.trips` does not evaluate"
            )
            continue
        _account(kind, payload, doc, tile, count, work)


def _step_of(step: Any) -> tuple[str | None, Any]:
    """The YAML kind and body of a parsed ``Step`` (each step model carries exactly one branch)."""

    try:
        kind = step_kind(step)
    except TypeError:  # pragma: no cover - a step branch the schema does not know
        return None, None
    return kind, getattr(step, STEP_KINDS[kind])


def _contribution(device: DeviceSpec, kind: str, work: _Work) -> dict[str, Any]:
    """One construct's reported contribution, with the rate each time term used.

    ``seconds`` is the construct's time and is ``null`` the moment any one of its terms has no
    declared rate. ``seconds_costed`` is the partial sum over the terms that *do*, so a construct
    mixing a costable dtype with an uncostable one still reports the half it can — labelled as the
    lower bound it is, never as the construct's time.
    """

    missing: list[str] = list(dict.fromkeys(work.symbolic))
    costed = 0.0
    rates: dict[str, Any] = {}
    rate_for = _matmul_rate if kind == "matmul" else _lane_rate
    for dtype, flops in sorted(work.flops.items()):
        rate, why = rate_for(device, dtype)
        if rate is None:
            missing.append(why)
            continue
        rates[f"cost.peak_flops.{dtype}"] = rate
        costed += flops / rate
    if kind in _MOVEMENT:
        if work.global_bytes:
            rate, why = _global_rate(device)
            if rate is None:
                missing.append(why)
            else:
                rates["cost.bandwidth_bytes_s"] = rate
                costed += work.global_bytes / rate
        if work.on_chip_bytes:
            missing.append(_NO_ON_CHIP_RATE)
    missing = list(dict.fromkeys(missing))
    return {
        "steps": work.steps,
        "executions": work.executions,
        "elements": work.elements,
        "flops": dict(sorted(work.flops.items())),
        "global_bytes": work.global_bytes,
        "on_chip_bytes": work.on_chip_bytes,
        "seconds": None if missing else costed,
        "seconds_costed": costed,
        "rates": rates,
        "missing": missing,
    }


def constructs(
    doc: PkirDoc, device: DeviceSpec, tile: dict[str, int], env: dict[str, int], blocks: int | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Per-construct contributions for one region, and the region's rolled-up time estimate.

    ``blocks`` is the grid's block count; ``None`` when the grid does not evaluate, which makes
    every execution count — and therefore every time term — ``null`` rather than wrong.
    """

    works: dict[str, _Work] = {}
    uncosted: dict[str, int] = {}
    _walk(doc.body, doc, tile, env, blocks, works, uncosted)
    reported = {kind: _contribution(device, kind, work) for kind, work in sorted(works.items())}

    missing: list[str] = []
    costed = 0.0
    complete = True
    for kind, entry in reported.items():
        if entry["seconds"] is None:
            complete = False
            missing.extend(f"{kind}: {reason}" for reason in entry["missing"])
        costed += entry["seconds_costed"]
    for kind, count in sorted(uncosted.items()):
        complete = False
        missing.append(f"{kind}: {count} step(s) have no contribution rule in this model")
    estimate_block = {
        "seconds": costed if complete else None,
        "seconds_costed": costed,
        "complete": complete,
        "missing": list(dict.fromkeys(missing)),
    }
    return reported, estimate_block


# ---------------------------------------------------------------------------- group


def gemm_op(graph: GraphDoc, group: Group) -> OpDecl:
    """The op whose shapes a tiled GEMM region is costed from.

    A ``norm_gemm`` group's *first* op is the rmsnorm, whose second input is the rank-1 gain;
    reading ``(activation, weight)`` off it yields a rank-1 "weight" and the whole group falls out
    as ``symbolic``. The contraction shapes come from the group's ``linear``.
    """

    for op_id in group.ops:
        op = graph.op(op_id)
        if op.kind == "linear":
            return op
    return graph.op(group.ops[0])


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
        op = gemm_op(graph, group)
        # A group with no contraction to read shapes off -- an `attention` region's first op is a
        # `layout` with one input -- is reported as unshaped, not indexed past the end.
        act_shape = _shape(graph.tensors[op.in_[0]].shape, env) if op.in_ else None
        weight_shape = _shape(graph.tensors[op.in_[1]].shape, env) if len(op.in_) > 1 else None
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
        # The region's own parameter names, bound from the group's resolved contraction shape. A
        # document naming its params anything other than M/N/K leaves its grid and trip counts
        # unevaluable, which surfaces as `missing` on every construct rather than as a wrong count.
        region_env = {**env, "M": m, "N": n, "K": k, **tile}
        grid = [try_eval(getattr(doc.grid, axis), region_env) for axis in ("bm", "bn")]
        blocks = None if any(extent is None for extent in grid) else int(grid[0]) * int(grid[1])
        contributions, rollup = constructs(doc, device, tile, region_env, blocks)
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
                "blocks": blocks,
                "constructs": contributions,
                "estimate": rollup,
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
