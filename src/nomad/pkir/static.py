"""G1 PKIR checks: capabilities, slices, placement and capacity (agent-contract §6).

Structural checks only. Slot discipline, equivalence and timing belong to G2/G4/G5.
Every failure carries a file, line, JSON Pointer and group.

Device knowledge enters only through ``DeviceSpec``: tiers are resolved by name *or* portable
role, placement is worker-generic, and a check whose DeviceSpec input is absent is **skipped**
rather than run against a guessed CUDA default (``docs/portability-contract.md`` §5, §7).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from math import prod
from typing import Any

from nomad.devicespec.spec import DeviceSpec
from nomad.diagnostics import Diagnostic
from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.graph.static import group_inputs, group_outputs
from nomad.pkir.expr import ExprError, names, parse_expr, parse_slice, try_eval
from nomad.pkir.models import (
    AXIS_INDEX,
    DEFAULT_PLACEMENT_KEY,
    READ_FIELDS,
    REDUCE_AXIS_SCOPE,
    STEP_KINDS,
    TRANSCENDENTAL_ELEMENTWISE_OPS,
    WRITE_FIELDS,
    Buffer,
    CopyBody,
    ForBody,
    PkirDoc,
    Placement,
    Step,
    step_kind,
)
from nomad.yaml_lines import LineMap, loc_line, loc_pointer

_ELEM_BYTES = {"f16": 2, "f32": 4}
_EXPR_CALLS = {"ceil", "ceil_div", "min", "max"}
#: Bindings a slice's free block/loop indices are probed with when measuring its width; see `_span`.
_INDEX_PROBES = (0, 1, 7)


class _Check:
    def __init__(
        self,
        doc: PkirDoc,
        device: DeviceSpec,
        display: str,
        lines: LineMap,
        group: str,
    ) -> None:
        self.doc = doc
        self.device = device
        self.display = display
        self.lines = lines
        self.group = group
        self.params = set(doc.params)
        self.tile = {"tile.m": doc.tile.m, "tile.n": doc.tile.n, "tile.k": doc.tile.k}
        self.diags: list[Diagnostic] = []
        #: buffer name -> resolved physical tier name (``None`` when the device has no such tier).
        self.tier_of: dict[str, str | None] = {}

    def add(
        self,
        code: str,
        message: str,
        path: tuple[Any, ...],
        hint: str | None = None,
        where: dict[str, Any] | None = None,
    ) -> None:
        self.diags.append(
            Diagnostic(
                code=code,
                message=message,
                file=self.display,
                line=loc_line(self.lines, path),
                pointer=loc_pointer(path),
                group=self.group,
                hint=hint,
                where=where,
            )
        )

    def expr(
        self, expr: str, allowed: set[str], path: tuple[Any, ...], code: str = "S-CAPABILITY"
    ) -> None:
        try:
            used = names(expr)
        except ExprError as exc:
            self.add(code, str(exc), path)
            return
        unknown = sorted(used - allowed - _EXPR_CALLS)
        if unknown:
            self.add(code, f"expression {expr!r} uses undeclared name(s) {unknown}", path)

    def spelled(self, base: tuple[Any, ...], *candidates: str) -> str:
        """Pick whichever of ``candidates`` the document actually writes, for a truthful pointer."""

        for candidate in candidates:
            if base + (candidate,) in self.lines.lines:
                return candidate
        return candidates[0]


@dataclass(frozen=True)
class _Loop:
    """An enclosing ``for``: its variable, and the path of the loop step itself."""

    var: str
    path: tuple[Any, ...]


def _iter_steps(body: list[Step], path: tuple[Any, ...], loops: tuple[_Loop, ...] = ()):
    """Walk steps in document order, carrying the loops that enclose each one."""

    for index, step in enumerate(body):
        here = path + (index,)
        yield step, here, loops
        if hasattr(step, "for_"):
            for_body: ForBody = step.for_
            yield from _iter_steps(
                for_body.body, here + ("for", "body"), loops + (_Loop(for_body.var, here),)
            )


def _buffer_name(ref: Any) -> str | None:
    """The buffer or tensor a step field names, with any slice stripped off."""

    if not isinstance(ref, str):
        return None  # a float operand/factor names nothing
    return ref.strip().split("[", 1)[0].strip() or None


def _before(path: tuple[Any, ...], other: tuple[Any, ...]) -> bool:
    """True when ``path`` precedes ``other`` in document order, at their first divergence."""

    for left, right in zip(path, other):
        if left == right:
            continue
        return isinstance(left, int) and isinstance(right, int) and left < right
    return False  # one is a prefix of the other: an enclosing step, not an earlier one


def _buffer_bytes(buffer: Buffer, tile: dict[str, int]) -> int | None:
    rows = try_eval(str(buffer.shape[0]), tile)
    width = (
        try_eval(str(buffer.stride[0]), tile)
        if buffer.stride
        else try_eval(str(buffer.shape[1]), tile)
        if len(buffer.shape) > 1
        else 1
    )
    if rows is None or width is None:
        return None
    return int(rows) * int(width) * _ELEM_BYTES[buffer.dtype] * (buffer.stages or 1)


def _as_int(value: int | float | None) -> int | None:
    return None if value is None else int(value)


def _span(chk: _Check, lo: str, hi: str) -> int | None:
    """``hi - lo`` for one slice axis, when the span does not depend on the indices it mentions.

    A tile slice is written against block and loop indices (``bm``, ``kt``) that have no value at
    check time, but the *width* it moves is normally independent of them: ``kt*tile.k + tile.k``
    minus ``kt*tile.k`` is ``tile.k`` whatever ``kt`` is. So evaluate the difference at several
    bindings of the free indices and accept it only when they all agree; a span that varies is
    reported as unknown and its check is skipped rather than guessed (contract §7).
    """

    try:
        free = (names(lo) | names(hi)) - set(chk.tile)
    except ExprError:
        return None
    spans = set()
    for probe in _INDEX_PROBES:
        env: dict[str, int | float] = dict(chk.tile)
        env.update({name: probe for name in free})
        value = _as_int(try_eval(f"({hi}) - ({lo})", env))
        if value is None:
            return None
        spans.add(value)
    return spans.pop() if len(spans) == 1 else None


def _ref_extents(chk: _Check, ref: str) -> list[int] | None:
    """Extents of a buffer/tensor (slice) reference, or ``None`` when not statically known.

    A staged reference ``A[kt]`` denotes one stage, so its extents are the buffer's declared
    ``shape`` -- never ``stride``, which is bank padding and not part of the logical rectangle.
    """

    name = ref.strip()
    ranges: tuple[tuple[str, str | None], ...] = ()
    if "[" in name:
        try:
            part = parse_slice(name)
        except ExprError:
            return None
        name, ranges = part.name, () if part.staged_index else part.ranges
    if name in chk.doc.buffers:
        shape: list[Any] = list(chk.doc.buffers[name].shape)
    elif name in chk.doc.tensors:
        shape = list(chk.doc.tensors[name].shape)
    else:
        return None
    if ranges:
        extents = []
        for lo, hi in ranges:
            if hi is None:
                return None
            extents.append(_span(chk, lo, hi))
    else:
        extents = [_as_int(try_eval(str(extent), chk.tile)) for extent in shape]
    if any(extent is None for extent in extents):
        return None
    return [int(extent) for extent in extents]


def _check_extents(
    chk: _Check,
    src: str,
    dst: str,
    path: tuple[Any, ...],
    key: str,
    *,
    per_axis: bool = True,
) -> None:
    """A step's ``src`` and ``dst`` must name the same rectangle (contract §9.4).

    Nothing else before G3 compares the two: a copy can otherwise read a 64-wide rectangle into a
    32-wide stage and only a template's string comparison notices. ``pad: zero`` and ``mask: true``
    do not excuse a mismatch -- they read out-of-extent elements as zero and predicate stores on
    the tensor extent, which changes the *values* moved, never the size of the rectangle.

    Located at whichever side is larger, since that is the side whose memory cannot satisfy the
    move. Ranks that differ are compared by element count only, so squeezing a unit axis is legal.
    """

    src_extents, dst_extents = _ref_extents(chk, src), _ref_extents(chk, dst)
    if src_extents is None or dst_extents is None:
        return  # §7: an extent that is not statically known is not checked against a guess.
    if per_axis and len(src_extents) == len(dst_extents):
        axis = next(
            (
                index
                for index, (left, right) in enumerate(zip(src_extents, dst_extents, strict=True))
                if left != right
            ),
            None,
        )
        if axis is None:
            return
        field = "src" if src_extents[axis] > dst_extents[axis] else "dst"
        chk.add(
            "S-SLICE",
            f"{key} moves a {src_extents} rectangle from {src!r} into {dst!r}, whose extents are "
            f"{dst_extents}; they disagree on axis {axis}",
            path + (key, field),
            where={"src": src_extents, "dst": dst_extents, "axis": axis},
        )
        return
    if prod(src_extents) != prod(dst_extents):
        field = "src" if prod(src_extents) > prod(dst_extents) else "dst"
        chk.add(
            "S-SLICE",
            f"{key} does not conserve elements: {src!r} has {prod(src_extents)} "
            f"{src_extents}, {dst!r} has {prod(dst_extents)} {dst_extents}",
            path + (key, field),
            where={"src": src_extents, "dst": dst_extents},
        )


def _is_vector(extents: list[int]) -> bool:
    """Rank-1, or rank-2 with a unit axis (contract §9.1's permitted destination shapes)."""

    return len(extents) == 1 or (len(extents) == 2 and 1 in extents)


def _resolve_tiers(chk: _Check) -> None:
    """Resolve every ``buffers.*.tier`` once, by tier name or portable role (contract §2)."""

    for name, buffer in chk.doc.buffers.items():
        try:
            chk.tier_of[name] = chk.device.tier_name_for(buffer.tier)
        except KeyError as exc:
            chk.tier_of[name] = None
            chk.add("S-CAPABILITY", str(exc.args[0]), ("buffers", name, "tier"))


def _unit_divides_shape(unit: list[int], shape: list[int]) -> bool:
    if len(shape) < len(unit):
        return False
    return all(extent > 0 and extent % shape[axis] == 0 for axis, extent in enumerate(unit))


def _check_worker_tile(chk: _Check, placement: Placement, base: tuple[Any, ...]) -> None:
    tile_key = chk.spelled(base, "worker_tile", "warp_tile")
    if placement.worker_tile is None:
        if any(hasattr(step, "matmul") for step, _, _ in _iter_steps(chk.doc.body, ("body",))):
            chk.add(
                "S-PLACEMENT",
                f"{tile_key} is required for a region containing a matmul step",
                base,
            )
        return
    unit_key = chk.spelled(base + (tile_key,), "unit", "mma")
    path = base + (tile_key, unit_key)
    unit = placement.worker_tile.unit
    if len(unit) not in (2, 3):
        chk.add("S-PLACEMENT", f"{tile_key}.{unit_key} must have two or three extents", path)
    extents = (chk.doc.tile.m, chk.doc.tile.n, chk.doc.tile.k)
    values: list[int | None] = []
    for axis, expr in enumerate(unit):
        value = _as_int(try_eval(str(expr), chk.tile))
        here = path + (axis,)
        if value is None:
            chk.add(
                "S-PLACEMENT",
                f"{tile_key}.{unit_key}[{axis}] {expr!r} is not numeric in tile sizes",
                here,
            )
            values.append(None)
            continue
        values.append(value)
        if axis < len(extents) and (value <= 0 or extents[axis] % value != 0):
            chk.add(
                "S-PLACEMENT",
                f"{tile_key}.{unit_key}[{axis}]={value} does not divide the tile extent "
                f"{extents[axis]}",
                here,
            )
    matmul = chk.device.capabilities.matmul
    if matmul is None or any(value is None or value <= 0 for value in values):
        return  # §7: no matmul capability declared -> the shape check is skipped, not guessed.
    concrete = [int(value) for value in values if value is not None]
    if not any(_unit_divides_shape(concrete, shape) for shape in matmul.shapes):
        chk.add(
            "S-PLACEMENT",
            f"{tile_key}.{unit_key} {concrete} is not a multiple of any "
            f"capabilities.matmul.shapes entry {matmul.shapes}",
            path,
        )


def _check_placement(chk: _Check) -> None:
    device = chk.device
    key = chk.doc.placement_key(device.name)
    if key is None:
        chk.add(
            "S-PLACEMENT",
            f"placement has no entry for the target device {device.name!r} and no "
            f"{DEFAULT_PLACEMENT_KEY!r} entry; found {sorted(chk.doc.placement)}",
            ("placement",),
        )
        return
    placement = chk.doc.placement[key]
    base = ("placement", key)
    runtime = device.runtime
    workers_key = chk.spelled(base, "workers", "warps")
    limit = runtime.workers_per_block_max
    if limit is not None and placement.workers > limit:
        chk.add(
            "S-PLACEMENT",
            f"{workers_key} {placement.workers} exceeds runtime.workers_per_block_max {limit}",
            base + (workers_key,),
        )
    if runtime.worker_lanes is not None and runtime.lanes_per_block_max is not None:
        lanes = placement.workers * runtime.worker_lanes
        if lanes > runtime.lanes_per_block_max:
            chk.add(
                "S-PLACEMENT",
                f"{placement.workers} workers of {runtime.worker_lanes} lanes implies {lanes} "
                f"lanes, over runtime.lanes_per_block_max {runtime.lanes_per_block_max}",
                base + (workers_key,),
            )
    _check_worker_tile(chk, placement, base)


def _check_capacity(chk: _Check) -> None:
    """Footprint per *resolved physical tier*, against that tier's own ceiling (contract §5.1)."""

    totals: dict[str, int] = {}
    for name, buffer in chk.doc.buffers.items():
        tier_name = chk.tier_of.get(name)
        if tier_name is None:
            continue
        size = _buffer_bytes(buffer, chk.tile)
        if size is None:
            continue
        totals[tier_name] = totals.get(tier_name, 0) + size
    for tier_name, total in totals.items():
        tier = chk.device.tier(tier_name)
        limit = tier.limit_bytes
        if total > limit:
            chk.add(
                "S-CAPACITY",
                f"{tier_name} footprint {total} B exceeds "
                f"memory_tiers.{tier_name}.{tier.limit_key} {limit} B",
                ("buffers",),
                where={"tier": tier_name, "bytes": total, "limit": limit},
            )


def _check_slice_ref(
    chk: _Check,
    ref: str,
    path: tuple[Any, ...],
    *,
    allow_overrun: bool,
) -> None:
    if "[" not in ref:
        if ref.strip() not in chk.doc.tensors and ref.strip() not in chk.doc.buffers:
            chk.add("S-SLICE", f"undeclared tensor or buffer {ref.strip()!r}", path)
        return
    try:
        part = parse_slice(ref)
    except ExprError as exc:
        chk.add("S-SLICE", str(exc), path)
        return
    if part.name not in chk.doc.tensors and part.name not in chk.doc.buffers:
        chk.add("S-SLICE", f"undeclared tensor or buffer {part.name!r}", path)
        return
    if part.staged_index:
        buffer = chk.doc.buffers.get(part.name)
        if buffer is None or buffer.stages is None:
            chk.add(
                "S-SLICE",
                f"{part.name!r} is indexed as a staged buffer but is not declared with stages",
                path,
            )
        return
    if part.name in chk.doc.buffers and chk.doc.buffers[part.name].stages is not None:
        chk.add(
            "S-SLICE",
            f"staged buffer {part.name!r} must be addressed as {part.name}[trip]",
            path,
        )
    shape = (
        chk.doc.tensors[part.name].shape
        if part.name in chk.doc.tensors
        else chk.doc.buffers[part.name].shape
    )
    extents = [try_eval(str(extent), {}) for extent in shape]
    for axis, (lo_expr, hi_expr) in enumerate(part.ranges):
        if hi_expr is None:
            chk.add(
                "S-SLICE",
                f"unbounded slice {part.name}[...] on axis {axis}; give an explicit hi bound",
                path,
            )
            continue
        lo, hi = try_eval(lo_expr, {}), try_eval(hi_expr, {})
        if lo is not None and hi is not None and hi < lo:
            chk.add("S-SLICE", f"empty range {lo_expr}:{hi_expr}", path)
        extent = extents[axis] if axis < len(extents) else None
        if extent is not None and hi is not None and hi > extent and not allow_overrun:
            chk.add(
                "S-SLICE",
                f"range {lo_expr}:{hi_expr} exceeds extent {extent} on axis {axis}",
                path,
            )


def _ref_dtype(chk: _Check, ref: str) -> str | None:
    name = ref.strip()
    if "[" in name:
        try:
            name = parse_slice(name).name
        except ExprError:
            return None
    if name in chk.doc.buffers:
        return chk.doc.buffers[name].dtype
    if name in chk.doc.tensors:
        return chk.doc.tensors[name].dtype
    return None


def _check_slot(chk: _Check, slot: str, path: tuple[Any, ...]) -> None:
    if "." not in slot:
        chk.add("S-CAPABILITY", f"slot {slot!r} must be <buffer>.<full|free>", path)
        return
    buffer_name, state = slot.rsplit(".", 1)
    if buffer_name not in chk.doc.buffers:
        chk.add("S-CAPABILITY", f"slot names unknown buffer {buffer_name!r}", path)
    elif state not in {"full", "free"}:
        chk.add("S-CAPABILITY", f"slot state {state!r} must be full or free", path)


def _check_role(chk: _Check, role: str, path: tuple[Any, ...]) -> None:
    if role not in chk.doc.roles:
        chk.add("S-CAPABILITY", f"unknown role {role!r}", path)


def _check_slots(chk: _Check, body: Any, path: tuple[Any, ...], key: str) -> None:
    for index, slot in enumerate((body.wait or []) + (body.signal or [])):
        _check_slot(chk, slot, path + (key, index))


def _check_copy(chk: _Check, copy: CopyBody, path: tuple[Any, ...]) -> None:
    _check_role(chk, copy.role, path + ("copy", "role"))
    _check_slice_ref(chk, copy.src, path + ("copy", "src"), allow_overrun=copy.pad == "zero")
    _check_slice_ref(chk, copy.dst, path + ("copy", "dst"), allow_overrun=bool(copy.mask))
    _check_extents(chk, copy.src, copy.dst, path, "copy")
    # `copy_engines.async` and `copy_engines.zero_fill_on_guard_false` are deliberately NOT gates
    # here. pkir-spec §10 defines the latter as "whether `pad: zero` is *the engine's own
    # behavior*", and §8 obliges every lowering to realize a capability the target lacks anyway:
    # "without an asynchronous copy engine, `async: true` becomes a synchronous copy that still
    # signals the slot once the data lands", and "pads and masks never weakened". Both are
    # realization-strategy facts, so a backend that cannot realize one says so at G3 with
    # `L-TEMPLATE`. Rejecting them statically would contradict the normative example's own header
    # and would reject a region Trainium runs correctly (its DMA skips out-of-extent elements
    # rather than zero-filling, which the NKI lowering realizes by clipping the slice).
    if copy.cast == "f16":
        convert = chk.device.capabilities.convert
        if convert is None:
            chk.add(
                "S-CAPABILITY",
                "device declares no capabilities.convert; f32 -> f16 cast is unavailable",
                path + ("copy", "cast"),
            )
        elif ["f32", "f16"] not in convert.pairs:
            chk.add(
                "S-CAPABILITY",
                "f32 -> f16 cast is not available on this device",
                path + ("copy", "cast"),
            )
    src_dtype, dst_dtype = _ref_dtype(chk, copy.src), _ref_dtype(chk, copy.dst)
    if src_dtype and dst_dtype and src_dtype != dst_dtype and copy.cast != dst_dtype:
        chk.add(
            "S-CAPABILITY",
            f"copy converts {src_dtype} to {dst_dtype} without cast: {dst_dtype}",
            path + ("copy", "cast"),
        )
    _check_slots(chk, copy, path, "copy")


def _check_matmul(chk: _Check, mm: Any, path: tuple[Any, ...]) -> None:
    doc, cap = chk.doc, chk.device.capabilities.matmul
    _check_role(chk, mm.role, path + ("matmul", "role"))
    if cap is None:
        chk.add(
            "S-CAPABILITY",
            "device declares no capabilities.matmul; this region cannot run here",
            path + ("matmul",),
        )
    acc = doc.buffers.get(mm.acc)
    acc_tier = chk.tier_of.get(mm.acc)
    acc_roles = chk.device.tier(acc_tier).roles if acc_tier is not None else []
    if acc is None:
        chk.add(
            "S-CAPABILITY",
            f"matmul accumulator {mm.acc!r} is not a buffer",
            path + ("matmul", "acc"),
        )
    elif cap is not None and acc_tier is not None and cap.accumulate_in not in acc_roles:
        chk.add(
            "S-CAPABILITY",
            f"matmul accumulator {mm.acc!r} is in tier {acc_tier!r} with role(s) "
            f"{list(acc_roles)}; capabilities.matmul.accumulate_in requires the "
            f"{cap.accumulate_in!r} role",
            path + ("matmul", "acc"),
        )
    elif cap is not None and acc.dtype != cap.acc:
        chk.add(
            "S-CAPABILITY",
            f"matmul accumulator {mm.acc!r} must be {cap.acc} (capabilities.matmul.acc)",
            path + ("matmul", "acc"),
        )
    operand_dtype = {"a": cap.a.dtype, "b": cap.b.dtype} if cap is not None else {}
    for field, name in (("a", mm.a), ("b", mm.b)):
        ref = name
        if "[" in name:
            try:
                ref = parse_slice(name).name
            except ExprError as exc:
                chk.add("S-SLICE", str(exc), path + ("matmul", field))
                continue
        dtype = (
            doc.buffers[ref].dtype
            if ref in doc.buffers
            else doc.tensors[ref].dtype
            if ref in doc.tensors
            else None
        )
        required = operand_dtype.get(field)
        if dtype is None:
            chk.add(
                "S-CAPABILITY",
                f"matmul input {name!r} is not declared",
                path + ("matmul", field),
            )
        elif required is not None and dtype != required:
            chk.add(
                "S-CAPABILITY",
                f"matmul input {name!r} must be {required} (capabilities.matmul.{field}.dtype)",
                path + ("matmul", field),
            )
    _check_slots(chk, mm, path, "matmul")


def _check_reduce(chk: _Check, red: Any, path: tuple[Any, ...]) -> None:
    _check_role(chk, red.role, path + ("reduce", "role"))
    _check_slice_ref(chk, red.src, path + ("reduce", "src"), allow_overrun=False)
    _check_slice_ref(chk, red.dst, path + ("reduce", "dst"), allow_overrun=False)
    cap = chk.device.capabilities.reduce
    scope = REDUCE_AXIS_SCOPE[red.axis]
    if cap is None:
        chk.add(
            "S-CAPABILITY",
            "device declares no capabilities.reduce; this region cannot run here",
            path + ("reduce",),
        )
    else:
        if red.op not in cap.ops:
            chk.add(
                "S-CAPABILITY",
                f"reduce op {red.op!r} is not in capabilities.reduce.ops {cap.ops}",
                path + ("reduce", "op"),
            )
        if scope not in cap.scopes:
            chk.add(
                "S-CAPABILITY",
                f"reduce axis {red.axis!r} needs scope {scope!r}, not in "
                f"capabilities.reduce.scopes {cap.scopes}",
                path + ("reduce", "axis"),
            )
    extents = _ref_extents(chk, red.dst)
    if extents is not None and not _is_vector(extents):
        chk.add(
            "S-SLICE",
            f"reduce destination {red.dst!r} has extents {extents}; it must be rank-1 or "
            "rank-2 with a unit axis",
            path + ("reduce", "dst"),
        )
    _check_slots(chk, red, path, "reduce")


def _check_broadcast(chk: _Check, bcast: Any, path: tuple[Any, ...]) -> None:
    _check_role(chk, bcast.role, path + ("broadcast", "role"))
    _check_slice_ref(chk, bcast.src, path + ("broadcast", "src"), allow_overrun=False)
    _check_slice_ref(chk, bcast.dst, path + ("broadcast", "dst"), allow_overrun=False)
    src = _ref_extents(chk, bcast.src)
    if src is not None and not _is_vector(src):
        chk.add(
            "S-SLICE",
            f"broadcast source {bcast.src!r} has extents {src}; it must be rank-1 or rank-2 "
            "with a unit axis",
            path + ("broadcast", "src"),
        )
    dst = _ref_extents(chk, bcast.dst)
    if dst is not None and len(dst) != 2:
        chk.add(
            "S-SLICE",
            f"broadcast destination {bcast.dst!r} has extents {dst}; it must be rank-2",
            path + ("broadcast", "dst"),
        )
    _check_slots(chk, bcast, path, "broadcast")


def _check_elementwise(chk: _Check, ew: Any, path: tuple[Any, ...]) -> None:
    _check_role(chk, ew.role, path + ("elementwise", "role"))
    _check_slice_ref(chk, ew.src, path + ("elementwise", "src"), allow_overrun=False)
    _check_slice_ref(chk, ew.dst, path + ("elementwise", "dst"), allow_overrun=False)
    if isinstance(ew.operand, str):
        _check_slice_ref(chk, ew.operand, path + ("elementwise", "operand"), allow_overrun=False)
    if ew.op in TRANSCENDENTAL_ELEMENTWISE_OPS:
        cap = chk.device.capabilities.transcendental
        if cap is None:
            chk.add(
                "S-CAPABILITY",
                f"device declares no capabilities.transcendental; op {ew.op!r} is unavailable",
                path + ("elementwise", "op"),
            )
        elif ew.op not in cap.ops:
            chk.add(
                "S-CAPABILITY",
                f"op {ew.op!r} is not in capabilities.transcendental.ops {cap.ops}",
                path + ("elementwise", "op"),
            )
    _check_extents(chk, ew.src, ew.dst, path, "elementwise")
    _check_slots(chk, ew, path, "elementwise")


def _check_layout(chk: _Check, lay: Any, path: tuple[Any, ...]) -> None:
    _check_role(chk, lay.role, path + ("layout", "role"))
    _check_slice_ref(chk, lay.src, path + ("layout", "src"), allow_overrun=False)
    _check_slice_ref(chk, lay.dst, path + ("layout", "dst"), allow_overrun=False)
    src, dst = _ref_extents(chk, lay.src), _ref_extents(chk, lay.dst)
    if lay.kind == "transpose":
        perm = lay.perm or []
        rank = len(src) if src is not None else len(perm)
        if sorted(perm) != list(range(rank)):
            chk.add(
                "S-SLICE",
                f"perm {perm} is not a permutation of the {rank} source axes",
                path + ("layout", "perm"),
            )
        elif src is not None and dst is not None and [src[axis] for axis in perm] != dst:
            chk.add(
                "S-SLICE",
                f"transpose of {src} by {perm} is {[src[axis] for axis in perm]}, "
                f"not the destination extents {dst}",
                path + ("layout", "dst"),
            )
    else:
        if src is not None and lay.axis is not None and lay.axis >= len(src):
            chk.add(
                "S-SLICE",
                f"axis {lay.axis} is out of range for source extents {src}",
                path + ("layout", "axis"),
            )
        elif (
            lay.kind == "split"
            and src is not None
            and lay.axis is not None
            and lay.parts is not None
            and src[lay.axis] % lay.parts != 0
        ):
            chk.add(
                "S-SLICE",
                f"parts {lay.parts} does not divide source extent {src[lay.axis]} on axis "
                f"{lay.axis}",
                path + ("layout", "parts"),
            )
        # split/merge deliberately re-rank the extents, so only the element count must hold.
        _check_extents(chk, lay.src, lay.dst, path, "layout", per_axis=False)
    _check_slots(chk, lay, path, "layout")


def _check_steps(chk: _Check) -> None:
    doc = chk.doc
    base = chk.params | {"tile.m", "tile.n", "tile.k", "bm", "bn"}
    for step, path, loops in _iter_steps(doc.body, ("body",)):
        allowed = base | {loop.var for loop in loops}
        if hasattr(step, "fill"):
            fill = step.fill
            _check_role(chk, fill.role, path + ("fill", "role"))
            if fill.dst not in doc.buffers:
                chk.add(
                    "S-CAPABILITY",
                    f"fill destination {fill.dst!r} is not a buffer",
                    path + ("fill", "dst"),
                )
        if hasattr(step, "copy_"):
            _check_copy(chk, step.copy_, path)
        if hasattr(step, "matmul"):
            _check_matmul(chk, step.matmul, path)
        if hasattr(step, "reduce"):
            _check_reduce(chk, step.reduce, path)
        if hasattr(step, "broadcast"):
            _check_broadcast(chk, step.broadcast, path)
        if hasattr(step, "elementwise"):
            _check_elementwise(chk, step.elementwise, path)
        if hasattr(step, "layout"):
            _check_layout(chk, step.layout, path)
        if hasattr(step, "for_"):
            for_body: ForBody = step.for_
            chk.expr(for_body.trips, allowed | {for_body.var}, path + ("for", "trips"))
            if for_body.var in base:
                chk.add(
                    "S-CAPABILITY",
                    f"loop variable {for_body.var!r} shadows an existing name",
                    path + ("for", "var"),
                )


def _check_boundary(chk: _Check, group: Group, graph: GraphDoc, plan: PlanDoc) -> None:
    expected_in = group_inputs(graph, plan, group)
    expected_out = group_outputs(graph, plan, group)
    expected = set(expected_in) | set(expected_out)
    actual = set(chk.doc.tensors)
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing:
        chk.add(
            "S-CAPABILITY",
            f"PKIR tensors are missing group boundary tensor(s) {missing}",
            ("tensors",),
        )
    if extra:
        chk.add(
            "S-CAPABILITY",
            f"PKIR tensors include non-boundary tensor(s) {extra}; "
            "internal data belongs in buffers",
            ("tensors",),
        )
    out_names = {name for name, tensor in chk.doc.tensors.items() if tensor.out}
    if out_names != set(expected_out):
        chk.add(
            "S-CAPABILITY",
            f"out: true tensors {sorted(out_names)} do not match group outputs "
            f"{sorted(expected_out)}",
            ("tensors",),
        )


def check_pkir(
    doc: PkirDoc,
    device: DeviceSpec,
    group: Group,
    graph: GraphDoc,
    plan: PlanDoc,
    display: str,
    lines: LineMap,
) -> list[Diagnostic]:
    chk = _Check(doc, device, display, lines, group.id)
    if doc.kernel != group.id:
        chk.add(
            "S-CAPABILITY",
            f"kernel {doc.kernel!r} does not match group id {group.id!r}",
            ("kernel",),
        )
    _resolve_tiers(chk)
    _check_placement(chk)
    _check_capacity(chk)
    _check_steps(chk)
    _check_boundary(chk, group, graph, plan)

    shape_names = chk.params | {"tile.m", "tile.n", "tile.k"}
    for name, tensor in doc.tensors.items():
        for axis, part in enumerate(tensor.shape):
            if isinstance(part, str):
                chk.expr(part, shape_names, ("tensors", name, "shape", axis))
    for name, buffer in doc.buffers.items():
        for axis, part in enumerate(buffer.shape):
            if isinstance(part, str):
                chk.expr(part, shape_names, ("buffers", name, "shape", axis))
        for axis, part in enumerate(buffer.stride or []):
            if isinstance(part, str):
                chk.expr(part, shape_names, ("buffers", name, "stride", axis))
    for index, assumption in enumerate(doc.assume):
        chk.expr(assumption, chk.params, ("assume", index))
    for key in ("bm", "bn"):
        chk.expr(getattr(doc.grid, key), chk.params | set(chk.tile) | {"bm", "bn"}, ("grid", key))
    return chk.diags
