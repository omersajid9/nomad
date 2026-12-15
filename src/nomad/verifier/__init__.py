"""G2 verifier: slot discipline, memory safety, deadlock freedom and symbolic equivalence.

Every check is phrased in PKIR names (`A.full`, buffer and step ids, JSON Pointers) and never in
device instructions, so the same diagnostics serve every backend.

* **Slot discipline** (`V-RACE`). The publication/consumption edges the lowering's template relies
  on: a staged operand copy waits for its `free` slot and publishes `full`; the matmul consumes
  `full` and releases `free`; the epilogue publishes `C.full` before the store consumes it.
* **Memory safety** (`V-OOB`). Whether a declared slice can leave its buffer or tensor extent *for
  some trip of the enclosing `for` loops*. `pkir/static.py` already rejects a structurally
  unbounded or numerically over-long slice as `S-SLICE`; what a structural check cannot see is
  loop-dependent indexing, where every bound is well formed but the affine expression walks off the
  extent at a particular trip. We evaluate each affine bound over the trip range implied by the
  enclosing `trips` and the grid extents and report the step, the offending expression and the trip
  at which it escapes. Extents that depend on `params` are instantiated at shape witnesses that
  satisfy the region's `assume` predicates, so every report is backed by a concrete trip: the check
  never flags a clean region, but over parametric shapes it is a bug finder at those witnesses, not
  a proof for every shape. An overrun is excused exactly where the IR excuses it (`pad: zero` on a
  source, `mask: true` on a destination), which is the same rule G1 applies.

  **What an unexcused overhang means is currently backend-dependent, and that is why this check
  keeps reporting one.** `docs/pkir-spec.md` §5 slice safety says both "every `copy` slice is the
  intersection of its affine range with the tensor or buffer extent" *and* "`pad: zero` on reads and
  `mask: true` on the store are what make ragged `M`/`N` safe", and the two backends have each
  implemented one of those: `lowering/nki/vector_region.py` clips (`mh = min(BM, M - m0)`, and every
  downstream tile slice uses the clipped extent, so an out-of-extent lane is never materialized at
  all) while `lowering/cuda/tiled_gemm.py` emits `// no pad declared: unguarded` -- a real
  out-of-bounds global read. So an overhang is an intersection on one device and a memory fault on
  the other, from one document, which contract §3 says must not happen. The repair is a schema
  spelling for clipping (or a per-axis `pad`), **not** `pad: zero`: `pad` is one flag per `copy`, so
  on a *reduced* axis it licenses exactly the contamination `V-EQUIV`'s pad-neutrality check
  reports. Until the IR can say which realization a document intends, silence here would be a
  guess, so the overhang is reported and the hint names the intersection rather than the pad.
* **Instantiation, and saying when there is none** (`ShapeCoverage`). Both of the above need a
  concrete `params` binding, so a region for which no admissible shape can be constructed gets no
  diagnostics *because nothing ran*, which is indistinguishable from a pass unless it is reported.
  `shape_coverage` therefore (a) honours an `assume` equality as a pin rather than discarding every
  ladder value that contradicts it, and widens to the bounds `assume` names **and values strictly
  inside them** when the two-tile ladder admits nothing at all -- a bound written against the tile
  width is the one value at which the axis exactly fills the tile, so probing only the boundary
  reports clean on precisely the ragged-edge defect the widening exists to find -- and (b) returns
  the fact when even that finds nothing, so a caller
  can record "not checked" instead of "clean". `verify_region_detail` is the entry point that
  carries it; `verify_region` keeps the plain diagnostic list.
* **Deadlock freedom** (`V-DEADLOCK`). Over the wait/signal slot graph of the region, a `wait` no
  step can ever satisfy. Two shapes: a slot that no step in the region signals (`full` has no
  initial credit, so it is unsatisfiable outright; `free` holds initially, so it is unsatisfiable
  only once the buffer's `stages` credits are spent inside a loop), and a wait that precedes every
  signal of its slot in program order -- the cyclic wait ordering a mis-rotated pipeline produces,
  where each stage waits for a publication that only a later stage makes. Both are distinct from
  `V-RACE`, which reports a *missing* edge rather than an unsatisfiable one.
* **Equivalence** (`V-EQUIV`, `nomad.verifier.equiv`). Whether the body computes the function its
  group's reference computes. The region is instantiated at one small admissible shape and
  interpreted **exactly** -- each buffer element holds a symbolic expression over symbolic
  input-tensor elements, canonicalized as a multiset of rational-weighted products, so
  reassociating or recommuting an accumulation is never a difference and no tolerance exists to
  tune. Agreement is decided for the probed shape and is **not** a proof for every shape; anything
  outside the covered class skips, and a skip is not a pass. That module's docstring states the
  class, and `nomad explain V-EQUIV` states the limit.

What is *not* decided here: rounding. Every `cast`, every buffer `dtype` and the reference's own
final rounding are treated as the identity, because holding a fused region to an intermediate it
deliberately never materializes would reject a correct kernel. Floating-point agreement is G4's,
against the tolerance `difftest.groups` derives.

Step walking is deliberately generic: a step's body is whichever of its model fields is set, and
anything carrying `var`/`trips`/`body` is treated as a loop. New PKIR v0.2 step kinds (`reduce`,
`broadcast`, `elementwise`, `layout`) therefore get the slot, slice and deadlock checks for free
instead of crashing the walk.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

from nomad.diagnostics import Diagnostic
from nomad.graph.plan import Group
from nomad.pkir.expr import ExprError, names, parse_slice, try_eval
from nomad.pkir.models import PkirDoc, Step
from nomad.verifier.equiv import EquivalenceResult, equivalence_report, verify_equivalence
from nomad.verifier.shapes import ShapeCoverage, shape_coverage, tile_env
from nomad.yaml_lines import LineMap, loc_line, loc_pointer

__all__ = [
    "EquivalenceResult",
    "RegionVerification",
    "ShapeCoverage",
    "equivalence_report",
    "shape_coverage",
    "verify_equivalence",
    "verify_region",
    "verify_region_detail",
]

_SLOT_STATES = {"full", "free"}
# Fields that may carry a `name[...]` slice on any step kind, v0.1 or v0.2.
_SLICE_FIELDS = ("src", "dst", "a", "b", "operand")
_MAX_INDEX_VALUES = 16
_MAX_EXPR_CHARS = 90


@dataclass(frozen=True)
class _Loop:
    """An enclosing loop: its variable and the expression for its trip count."""

    var: str
    trips: str


@dataclass(frozen=True)
class _StepRef:
    """One step, located, in program order, with the loops enclosing it."""

    kind: str
    body: Any
    path: tuple[Any, ...]
    order: int
    loops: tuple[_Loop, ...]


def _step_body(step: Any) -> tuple[str, Any]:
    """Return ``(yaml key, body)`` for any step model, including kinds added after this file."""
    fields = getattr(type(step), "model_fields", None) or {}
    for name, info in fields.items():
        body = getattr(step, name, None)
        if body is None:
            continue
        alias = getattr(info, "alias", None)
        return (alias or name).rstrip("_"), body
    return "", None


def _iter_steps(
    body: list[Step], base: tuple[Any, ...], loops: tuple[_Loop, ...], counter: list[int]
):
    """Walk steps in program order, carrying the enclosing loops. Unknown kinds are generic."""
    for index, step in enumerate(body):
        here = base + (index,)
        kind, inner = _step_body(step)
        if inner is None:
            continue
        counter[0] += 1
        yield _StepRef(kind=kind, body=inner, path=here, order=counter[0], loops=loops)
        nested_body = getattr(inner, "body", None)
        if isinstance(nested_body, list):
            var, trips = getattr(inner, "var", None), getattr(inner, "trips", None)
            inner_loops = loops
            if isinstance(var, str) and isinstance(trips, str):
                inner_loops = loops + (_Loop(var=var, trips=trips),)
            yield from _iter_steps(nested_body, here + (kind, "body"), inner_loops, counter)


def _buffer(name: str) -> str:
    return name.strip().split("[", 1)[0].strip()


def _slots(value: Any) -> set[str]:
    if not isinstance(value, (list, tuple, set)):
        return set()
    return {slot for slot in value if isinstance(slot, str)}


def _clip(text: str, limit: int = _MAX_EXPR_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _num(value: Any) -> Any:
    try:
        return int(value) if float(value).is_integer() else value
    except (TypeError, ValueError):
        return value


def _diag(
    code: str,
    message: str,
    display: str,
    lines: LineMap,
    path: tuple[Any, ...],
    group: str | Group,
    hint: str | None = None,
    where: dict[str, Any] | None = None,
):
    return Diagnostic(
        code=code,
        message=message,
        file=display,
        line=loc_line(lines, path),
        pointer=loc_pointer(path),
        group=group.id if isinstance(group, Group) else group,
        hint=hint,
        where=where,
    )


def _check_slots(
    slots: set[str],
    buffers: dict[str, Any],
    display: str,
    lines: LineMap,
    path: tuple[Any, ...],
    group: str,
) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    for slot in sorted(slots):
        name, _, edge = slot.partition(".")
        if name not in buffers:
            diags.append(
                _diag(
                    "V-OOB",
                    f"slot {slot!r} names unknown buffer {name!r}",
                    display,
                    lines,
                    path,
                    group,
                )
            )
        elif edge not in _SLOT_STATES:
            diags.append(
                _diag(
                    "V-RACE",
                    f"slot {slot!r} must end in .full or .free",
                    display,
                    lines,
                    path,
                    group,
                )
            )
    return diags


# --------------------------------------------------------------------------------------------
# V-OOB: can an affine slice leave its extent for some trip of the enclosing loops?
# --------------------------------------------------------------------------------------------


def _witnesses(doc: PkirDoc) -> list[dict[str, int]]:
    """The admissible shapes of `shape_coverage`, as a list."""

    return [dict(witness) for witness in shape_coverage(doc).witnesses]


def _index_values(count: int) -> list[int]:
    if count <= 0:
        return []
    if count <= _MAX_INDEX_VALUES:
        return list(range(count))
    return sorted({0, 1, 2, count // 2, count - 2, count - 1})


def _extents(doc: PkirDoc, name: str) -> tuple[list[str] | None, str]:
    tensor = doc.tensors.get(name)
    if tensor is not None:
        return [str(part) for part in tensor.shape], "tensor"
    buffer = doc.buffers.get(name)
    if buffer is not None:
        return [str(part) for part in buffer.shape], "buffer"
    return None, ""


@dataclass(frozen=True)
class _Escape:
    axis: int
    expr: str
    reason: str
    value: Any
    extent: Any
    index: dict[str, int]
    shape: dict[str, int]


def _find_escape(
    doc: PkirDoc,
    part: Any,
    extents: list[str],
    domains: dict[str, str],
    witnesses: list[dict[str, int]],
) -> _Escape | None:
    """First trip at which an affine range leaves ``extents``, or None if it never does."""
    tile = tile_env(doc)
    params = {name for name in doc.params if isinstance(name, str)}
    for axis, (lo_expr, hi_expr) in enumerate(part.ranges):
        if hi_expr is None or axis >= len(extents):
            continue  # S-SLICE already reports an unbounded range; rank is a structural matter
        extent_expr = extents[axis]
        try:
            used = names(lo_expr) | names(hi_expr) | names(extent_expr)
        except ExprError:
            continue
        free = {name for name in used if name not in tile}
        if free - set(domains) - params:
            continue  # an undeclared name is G1's S-CAPABILITY, not a safety fact
        index_vars = sorted(name for name in free if name in domains)
        shape_names = sorted(name for name in free if name in params)
        for witness in witnesses:
            env: dict[str, int | float] = {**tile, **witness}
            counts = [try_eval(str(domains[var]), env) for var in index_vars]
            if any(count is None for count in counts):
                continue  # a trip count we cannot bound: say nothing rather than guess
            extent = try_eval(extent_expr, env)
            if extent is None:
                continue
            grids = [_index_values(int(count)) for count in counts]
            for combo in itertools.product(*grids):
                point = dict(env)
                point.update(dict(zip(index_vars, combo, strict=True)))
                hi, lo = try_eval(hi_expr, point), try_eval(lo_expr, point)
                reason = expr = value = None
                if hi is not None and hi > extent:
                    reason, expr, value = "upper bound", hi_expr, hi
                elif lo is not None and lo < 0:
                    reason, expr, value = "lower bound", lo_expr, lo
                if reason is None:
                    continue
                return _Escape(
                    axis=axis,
                    expr=str(expr),
                    reason=reason,
                    value=_num(value),
                    extent=_num(extent),
                    index={var: int(point[var]) for var in index_vars},
                    shape={name: int(witness[name]) for name in shape_names},
                )
    return None


def _check_memory_safety(
    doc: PkirDoc,
    steps: list[_StepRef],
    display: str,
    lines: LineMap,
    group: str,
    witnesses: list[dict[str, int]],
) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    if not witnesses:
        return diags  # nothing to instantiate; `ShapeCoverage` reports that it did not run
    grid = {"bm": doc.grid.bm, "bn": doc.grid.bn}
    for ref in steps:
        for field in _SLICE_FIELDS:
            value = getattr(ref.body, field, None)
            if not isinstance(value, str) or "[" not in value:
                continue
            if field == "src" and getattr(ref.body, "pad", None) == "zero":
                continue  # out-of-extent source elements read as zero (pkir-spec §4)
            if field == "dst" and getattr(ref.body, "mask", None):
                continue  # the store is predicated on the destination extent
            try:
                part = parse_slice(value)
            except ExprError:
                continue  # an unparsable slice is G1's S-SLICE
            if part.staged_index or not part.ranges:
                continue  # `A[kt]` is stage `kt mod stages`, in range by construction
            extents, owner = _extents(doc, part.name)
            if extents is None:
                continue
            domains: dict[str, str] = {loop.var: loop.trips for loop in ref.loops}
            for key, expr in grid.items():
                domains.setdefault(key, expr)
            escape = _find_escape(doc, part, extents, domains, witnesses)
            if escape is None:
                continue
            at = ", ".join(f"{var} = {val}" for var, val in escape.index.items())
            at = ", ".join(filter(None, [at, *(f"{k} = {v}" for k, v in escape.shape.items())]))
            diags.append(
                _diag(
                    "V-OOB",
                    f"{ref.kind} {field} slice {_clip(value)!r} leaves the {owner} extent of "
                    f"{part.name!r}: axis {escape.axis} {escape.reason} "
                    f"{_clip(escape.expr, 40)!r} reaches {escape.value} "
                    f"against extent {escape.extent} at {at or 'every trip'}",
                    display,
                    lines,
                    ref.path + (ref.kind, field),
                    group,
                    hint=(
                        "intersect the affine range with the extent, as pkir-spec §5 slice safety "
                        "requires"
                    ),
                    where={
                        "slice": _clip(value),
                        "axis": escape.axis,
                        "bound": escape.value,
                        "extent": escape.extent,
                        "index": escape.index,
                        "shape": escape.shape,
                    },
                )
            )
            break  # one escaping axis per field is enough to locate the defect
    return diags


# --------------------------------------------------------------------------------------------
# V-DEADLOCK: a wait no step in the region can satisfy.
# --------------------------------------------------------------------------------------------


def _acquisitions(
    loops: tuple[_Loop, ...],
    tile: dict[str, int | float],
    witnesses: list[dict[str, int]],
    credits: int,
) -> int | None:
    """How many times the enclosing loops acquire a slot, if that outruns ``credits``."""
    for witness in witnesses:
        env: dict[str, int | float] = {**tile, **witness}
        total = 1
        for loop in loops:
            trips = try_eval(str(loop.trips), env)
            if trips is None:
                total = 0
                break
            total *= int(trips)
        if total > credits:
            return total
    return None


def _check_deadlock(
    doc: PkirDoc,
    steps: list[_StepRef],
    display: str,
    lines: LineMap,
    group: str,
    missing_signals: set[str],
    witnesses: list[dict[str, int]],
) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    tile = tile_env(doc)
    signals: dict[str, list[_StepRef]] = {}
    waits: list[tuple[str, _StepRef]] = []
    for ref in steps:
        for slot in sorted(_slots(getattr(ref.body, "signal", None))):
            signals.setdefault(slot, []).append(ref)
        for slot in sorted(_slots(getattr(ref.body, "wait", None))):
            waits.append((slot, ref))

    for slot, ref in waits:
        name, _, state = slot.partition(".")
        if name not in doc.buffers or state not in _SLOT_STATES:
            continue  # malformed slots are already reported by the slot-discipline checks
        here = loc_pointer(ref.path)
        producers = signals.get(slot, [])
        if producers:
            if state == "free" or any(producer.order < ref.order for producer in producers):
                continue  # `free` holds initially; an earlier signal satisfies the first trip
            where = ", ".join(loc_pointer(producer.path) for producer in producers[:3])
            diags.append(
                _diag(
                    "V-DEADLOCK",
                    f"step {here} ({ref.kind}) waits for {slot!r} before any step signals it: "
                    f"{slot!r} is signalled only at {where}, so the first trip blocks",
                    display,
                    lines,
                    ref.path + (ref.kind, "wait"),
                    group,
                    hint="publish the slot before the step that acquires it",
                    where={"slot": slot, "waits_at": here, "signals_at": where},
                )
            )
            continue
        if slot in missing_signals:
            continue  # already reported as a missing edge (V-RACE), which is the sharper message
        if state == "full":
            diags.append(
                _diag(
                    "V-DEADLOCK",
                    f"step {here} ({ref.kind}) waits for {slot!r}, which no step in the region "
                    f"ever signals",
                    display,
                    lines,
                    ref.path + (ref.kind, "wait"),
                    group,
                    hint="every wait on .full needs a producing step that signals it",
                    where={"slot": slot, "waits_at": here},
                )
            )
            continue
        if not ref.loops:
            continue  # a single `free` acquire is covered by the initial credit
        credits = doc.buffers[name].stages or 1
        acquisitions = _acquisitions(ref.loops, tile, witnesses, credits)
        if acquisitions is None:
            continue  # we cannot show the loops outrun the credits, so we say nothing
        loop = ref.loops[-1]
        diags.append(
            _diag(
                "V-DEADLOCK",
                f"step {here} ({ref.kind}) consumes {slot!r} on every trip of {loop.var!r} but no "
                f"step signals it: the {credits} initial credit(s) of {name!r} cover only "
                f"{credits} of {acquisitions} acquisitions",
                display,
                lines,
                ref.path + (ref.kind, "wait"),
                group,
                hint="a consumer of the buffer must release the slot each trip",
                where={
                    "slot": slot,
                    "waits_at": here,
                    "stages": credits,
                    "acquisitions": acquisitions,
                },
            )
        )
    return diags


@dataclass(frozen=True)
class RegionVerification:
    """Everything G2 decided about one region: its diagnostics *and* what it could not decide.

    `diagnostics` is what the gate rejects on. `coverage` is the honesty half: it says whether the
    shape-dependent checks were instantiated at all, so "no diagnostics" can be told apart from
    "nothing ran". `equivalence` carries the same for `V-EQUIV` once a caller supplies the graph.
    """

    diagnostics: list[Diagnostic]
    coverage: ShapeCoverage

    def as_dict(self) -> dict[str, Any]:
        return {
            "codes": [diag.code for diag in self.diagnostics],
            "shapes": self.coverage.as_dict(),
        }


def verify_region_detail(
    doc: PkirDoc,
    group: Group,
    display: str,
    lines: LineMap,
) -> RegionVerification:
    """`verify_region`, plus the `ShapeCoverage` saying which checks could be instantiated."""

    coverage = shape_coverage(doc)
    return RegionVerification(
        diagnostics=_verify_region(doc, group, display, lines, coverage),
        coverage=coverage,
    )


def verify_region(
    doc: PkirDoc,
    group: Group,
    display: str,
    lines: LineMap,
) -> list[Diagnostic]:
    """Return G2 diagnostics for one region, empty when its declared edges are complete.

    An empty list is *not* a proof: use `verify_region_detail` when the caller wants to record
    which checks could be instantiated at all for this region's shapes.
    """

    return verify_region_detail(doc, group, display, lines).diagnostics


def _verify_region(
    doc: PkirDoc,
    group: Group,
    display: str,
    lines: LineMap,
    coverage: ShapeCoverage,
) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    buffers = doc.buffers
    steps = list(_iter_steps(doc.body, ("body",), (), [0]))
    group_id = group.id if isinstance(group, Group) else group
    # Slots a V-RACE already blames a producer for not signalling; V-DEADLOCK stays quiet on those.
    missing_signals: set[str] = set()

    for ref in steps:
        step, path = ref.body, ref.path
        for edge in ("wait", "signal"):
            diags.extend(
                _check_slots(
                    _slots(getattr(step, edge, None)),
                    buffers,
                    display,
                    lines,
                    path + (ref.kind, edge),
                    group_id,
                )
            )
        if ref.kind == "copy":
            copy = step
            src_buf, dst_buf = _buffer(copy.src), _buffer(copy.dst)
            waits, signals = _slots(copy.wait), _slots(copy.signal)
            src = buffers.get(src_buf)
            dst = buffers.get(dst_buf)
            staged = bool(
                (src and src.stages and src.stages > 1) or (dst and dst.stages and dst.stages > 1)
            )
            if copy.async_ and dst is not None:
                full = f"{dst_buf}.full"
                if full not in signals:
                    missing_signals.add(full)
                    diags.append(
                        _diag(
                            "V-RACE",
                            f"async copy into {dst_buf!r} must signal {full!r}",
                            display,
                            lines,
                            path + ("copy", "signal"),
                            group_id,
                        )
                    )
            if staged and dst is not None:
                free = f"{dst_buf}.free"
                if free not in waits:
                    diags.append(
                        _diag(
                            "V-RACE",
                            f"staged copy into {dst_buf!r} must wait for {free!r}",
                            display,
                            lines,
                            path + ("copy", "wait"),
                            group_id,
                        )
                    )
            # Epilogue: shared/register -> global must consume the epilogue publication.
            if src is not None and dst is None and src.tier == "shared":
                full = f"{src_buf}.full"
                if full not in waits:
                    diags.append(
                        _diag(
                            "V-RACE",
                            f"store from {src_buf!r} must wait for {full!r}",
                            display,
                            lines,
                            path + ("copy", "wait"),
                            group_id,
                        )
                    )
            if src is not None and dst is not None and src.tier == "register":
                full = f"{dst_buf}.full"
                if full not in signals:
                    missing_signals.add(full)
                    diags.append(
                        _diag(
                            "V-RACE",
                            f"register->shared copy into {dst_buf!r} must signal {full!r}",
                            display,
                            lines,
                            path + ("copy", "signal"),
                            group_id,
                        )
                    )
        elif ref.kind == "matmul":
            mm = step
            waits, signals = _slots(mm.wait), _slots(mm.signal)
            for operand in (mm.a, mm.b):
                name = _buffer(operand)
                if name not in buffers:
                    diags.append(
                        _diag(
                            "V-OOB",
                            f"matmul operand {operand!r} names unknown buffer {name!r}",
                            display,
                            lines,
                            path + ("matmul", "a" if operand == mm.a else "b"),
                            group_id,
                        )
                    )
                    continue
                if f"{name}.full" not in waits:
                    diags.append(
                        _diag(
                            "V-RACE",
                            f"matmul must wait for {name}.full",
                            display,
                            lines,
                            path + ("matmul", "wait"),
                            group_id,
                        )
                    )
                if f"{name}.free" not in signals:
                    missing_signals.add(f"{name}.free")
                    diags.append(
                        _diag(
                            "V-RACE",
                            f"matmul must release {name}.free",
                            display,
                            lines,
                            path + ("matmul", "signal"),
                            group_id,
                        )
                    )

    witnesses = [dict(witness) for witness in coverage.witnesses]
    diags.extend(_check_memory_safety(doc, steps, display, lines, group_id, witnesses))
    diags.extend(_check_deadlock(doc, steps, display, lines, group_id, missing_signals, witnesses))
    return diags
