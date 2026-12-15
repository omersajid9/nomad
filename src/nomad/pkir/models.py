"""PKIR document models (docs/pkir-spec.md §3) and YAML loading with located errors.

v0.2 widens v0.1 additively (``docs/portability-contract.md`` §3, §9): placement is
worker-generic with the CUDA spellings kept as aliases, ``buffers.*.tier`` may name a portable
tier *role*, ``placement`` accepts the reserved ``default`` key, and ``reduce`` / ``broadcast`` /
``elementwise`` / ``layout`` join ``fill`` / ``copy`` / ``matmul`` / ``for`` as step branches.

v0.3 adds the two constructs the fused attention region needs (contract §10), again additively:
``buffers.*.carry`` declares loop-carried running state (online softmax's row max and row sum),
and ``rescale`` / ``mask`` join the step branches -- the per-trip rescale of carried state, and a
tile masked by an affine predicate over bound tile-local indices.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError, model_validator

from nomad.diagnostics import Diagnostic
from nomad.yaml_lines import YamlLoadError, load_yaml, loc_line, loc_pointer, normalize_loc

Expr = str | int

#: Reserved ``placement`` key used when a document is written device-independently (contract §3).
DEFAULT_PLACEMENT_KEY = "default"

#: ``elementwise`` ops that take no ``operand`` (contract §9.3).
UNARY_ELEMENTWISE_OPS: frozenset[str] = frozenset({"exp", "rsqrt"})

#: ``elementwise`` ops whose accuracy contract is ``capabilities.transcendental``.
TRANSCENDENTAL_ELEMENTWISE_OPS: frozenset[str] = frozenset({"exp", "rsqrt"})

#: PKIR reduction/broadcast axis -> the ``capabilities.reduce.scopes`` entry it needs.
REDUCE_AXIS_SCOPE: dict[str, str] = {"row": "tile_row", "col": "tile_col"}

#: ``row``/``col`` as the destination axis they index (``rescale``, contract §10.2).
AXIS_INDEX: dict[str, int] = {"row": 0, "col": 1}

#: Step body fields naming a buffer the step writes; ``matmul.acc`` is read *and* written (§10.1).
WRITE_FIELDS: tuple[str, ...] = ("dst", "acc")

#: Step body fields naming a buffer the step reads.
READ_FIELDS: tuple[str, ...] = ("src", "a", "b", "acc", "operand", "factor")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Tensor(_Model):
    shape: list[Expr]
    dtype: Literal["f16", "f32"]
    out: bool = False


class Tile(_Model):
    m: int = Field(gt=0)
    n: int = Field(gt=0)
    k: int = Field(gt=0)


class Grid(_Model):
    bm: str
    bn: str


class Role(_Model):
    #: ``vector`` covers the v0.2 lane-wise constructs (reduce/broadcast/elementwise/layout).
    kind: Literal["move", "matrix", "vector"]


class WorkerTile(_Model):
    """The per-worker tile. ``unit`` is the portable spelling of the CUDA ``mma`` extents."""

    unit: list[Expr] = Field(
        validation_alias=AliasChoices("unit", "mma"), serialization_alias="mma"
    )

    @model_validator(mode="before")
    @classmethod
    def _one_spelling(cls, data: Any) -> Any:
        if isinstance(data, dict) and "unit" in data and "mma" in data:
            raise ValueError("give either 'unit' or 'mma', not both")
        return data

    @property
    def mma(self) -> list[Expr]:
        """Legacy CUDA accessor for ``unit``."""

        return self.unit


#: Back-compat alias for the pre-portability class name.
WarpTile = WorkerTile


class Placement(_Model):
    """Worker-generic placement; ``warps``/``warp_tile`` stay accepted as aliases (contract §3)."""

    workers: int = Field(
        gt=0, validation_alias=AliasChoices("workers", "warps"), serialization_alias="warps"
    )
    specialize: bool = False
    worker_tile: WorkerTile | None = Field(
        default=None,
        validation_alias=AliasChoices("worker_tile", "warp_tile"),
        serialization_alias="warp_tile",
    )

    @model_validator(mode="before")
    @classmethod
    def _one_spelling(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        for portable, legacy in (("workers", "warps"), ("worker_tile", "warp_tile")):
            if portable in data and legacy in data:
                raise ValueError(f"give either {portable!r} or {legacy!r}, not both")
        return data

    @property
    def warps(self) -> int:
        """Legacy CUDA accessor for ``workers``."""

        return self.workers

    @property
    def warp_tile(self) -> WorkerTile | None:
        """Legacy CUDA accessor for ``worker_tile``."""

        return self.worker_tile


class Buffer(_Model):
    """A tile-resident buffer. ``tier`` names a DeviceSpec tier *or* a portable role (§2)."""

    tier: str = Field(min_length=1)
    shape: list[Expr] = Field(min_length=1)
    dtype: Literal["f16", "f32"]
    stages: int | None = Field(default=None, gt=0)
    stride: list[Expr] | None = None
    #: Loop-carried running state: the value survives every trip of the loop that writes it (§10.1).
    carry: bool = False

    @model_validator(mode="after")
    def _carry_is_not_staged(self) -> Buffer:
        """``stages`` rotates a slot array per trip; ``carry`` keeps one value across trips."""

        if self.carry and self.stages is not None:
            raise ValueError("a carried buffer holds one running value and cannot declare 'stages'")
        return self


class FillBody(_Model):
    role: str
    dst: str
    value: float


class CopyBody(_Model):
    role: str
    src: str
    dst: str
    pad: Literal["zero"] | None = None
    async_: bool | None = Field(default=None, alias="async")
    cast: Literal["f16"] | None = None
    mask: bool | None = None
    wait: list[str] | None = None
    signal: list[str] | None = None


class MatmulBody(_Model):
    role: str
    acc: str
    a: str
    b: str
    transpose_b: bool = False
    wait: list[str] | None = None
    signal: list[str] | None = None


class ReduceBody(_Model):
    """Intra-tile reduction (contract §9.1)."""

    role: str
    src: str
    dst: str
    op: Literal["add", "max"]
    axis: Literal["row", "col"]
    init: float | None = None
    wait: list[str] | None = None
    signal: list[str] | None = None


class BroadcastBody(_Model):
    """Vector -> tile broadcast (contract §9.2)."""

    role: str
    src: str
    dst: str
    axis: Literal["row", "col"]
    wait: list[str] | None = None
    signal: list[str] | None = None


class ElementwiseBody(_Model):
    """Unary and binary tile math (contract §9.3)."""

    role: str
    src: str
    dst: str
    op: Literal["exp", "rsqrt", "mul", "add", "sub", "div", "scale", "max"]
    operand: str | float | None = None
    wait: list[str] | None = None
    signal: list[str] | None = None

    @model_validator(mode="after")
    def _operand_matches_arity(self) -> ElementwiseBody:
        unary = self.op in UNARY_ELEMENTWISE_OPS
        if unary and self.operand is not None:
            raise ValueError(f"unary op {self.op!r} takes no 'operand'")
        if not unary and self.operand is None:
            raise ValueError(f"binary op {self.op!r} requires an 'operand'")
        return self


class LayoutBody(_Model):
    """First-class layout transform (contract §9.4)."""

    role: str
    src: str
    dst: str
    kind: Literal["split", "merge", "transpose"]
    parts: int | None = Field(default=None, gt=1)
    axis: int | None = Field(default=None, ge=0)
    perm: list[int] | None = Field(default=None, min_length=2)
    wait: list[str] | None = None
    signal: list[str] | None = None

    @model_validator(mode="after")
    def _fields_match_kind(self) -> LayoutBody:
        if self.kind == "transpose":
            if self.perm is None:
                raise ValueError("kind: transpose requires 'perm'")
            if self.parts is not None:
                raise ValueError("kind: transpose takes no 'parts'")
        else:
            if self.parts is None:
                raise ValueError(f"kind: {self.kind} requires 'parts'")
            if self.axis is None:
                raise ValueError(f"kind: {self.kind} requires 'axis'")
            if self.perm is not None:
                raise ValueError(f"kind: {self.kind} takes no 'perm'")
        return self


class RescaleBody(_Model):
    """Scale carried state by a per-row (or per-column) vector, in place (contract §10.2)."""

    role: str
    dst: str
    factor: str | float
    axis: Literal["row", "col"]
    op: Literal["mul", "div"] = "mul"
    wait: list[str] | None = None
    signal: list[str] | None = None


class MaskBody(_Model):
    """A tile masked by an affine predicate over bound tile-local indices (contract §10.3)."""

    role: str
    #: Absent means in place: the predicate selects between ``dst``'s own value and ``value``.
    src: str | None = None
    dst: str
    index: list[str] = Field(min_length=1)
    where: str
    value: float
    wait: list[str] | None = None
    signal: list[str] | None = None


class FillStep(_Model):
    fill: FillBody


class CopyStep(_Model):
    copy_: CopyBody = Field(alias="copy")


class MatmulStep(_Model):
    matmul: MatmulBody


class ReduceStep(_Model):
    reduce: ReduceBody


class BroadcastStep(_Model):
    broadcast: BroadcastBody


class ElementwiseStep(_Model):
    elementwise: ElementwiseBody


class LayoutStep(_Model):
    layout: LayoutBody


class RescaleStep(_Model):
    rescale: RescaleBody


class MaskStep(_Model):
    mask: MaskBody


class ForBody(_Model):
    var: str
    trips: str
    body: list[Step]


class ForStep(_Model):
    for_: ForBody = Field(alias="for")


Step = (
    FillStep
    | ForStep
    | CopyStep
    | MatmulStep
    | ReduceStep
    | BroadcastStep
    | ElementwiseStep
    | LayoutStep
    | RescaleStep
    | MaskStep
)

ForBody.model_rebuild()


class PkirDoc(_Model):
    pkir: Literal[0]
    kernel: str
    params: list[str]
    assume: list[str] = Field(default_factory=list)
    tensors: dict[str, Tensor]
    tile: Tile
    grid: Grid
    roles: dict[str, Role]
    buffers: dict[str, Buffer]
    placement: dict[str, Placement]
    body: list[Step]

    def placement_key(self, device_name: str) -> str | None:
        """The ``placement`` key serving ``device_name``, or ``None`` (contract §3)."""

        if device_name in self.placement:
            return device_name
        if DEFAULT_PLACEMENT_KEY in self.placement:
            return DEFAULT_PLACEMENT_KEY
        return None

    def placement_for(self, device_name: str) -> Placement | None:
        """``placement[device]`` falling back to ``placement['default']`` (contract §3)."""

        key = self.placement_key(device_name)
        return self.placement[key] if key is not None else None


PkirDoc.model_rebuild()


_STEP_CLASSES = {
    "FillStep": "fill",
    "ForStep": "for",
    "CopyStep": "copy",
    "MatmulStep": "matmul",
    "ReduceStep": "reduce",
    "BroadcastStep": "broadcast",
    "ElementwiseStep": "elementwise",
    "LayoutStep": "layout",
    "RescaleStep": "rescale",
    "MaskStep": "mask",
}

#: YAML key -> body attribute, so callers can dispatch over a step without ``hasattr`` chains.
STEP_KINDS: dict[str, str] = {
    "fill": "fill",
    "for": "for_",
    "copy": "copy_",
    "matmul": "matmul",
    "reduce": "reduce",
    "broadcast": "broadcast",
    "elementwise": "elementwise",
    "layout": "layout",
    "rescale": "rescale",
    "mask": "mask",
}


def lowering_view(
    doc: PkirDoc,
    device_name: str,
    tier_name_for: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """The dumped document a lowering consumes (contract §3).

    ``model_dump(by_alias=True)`` keeps the legacy CUDA spelling (``warps``, ``warp_tile.mma``) so
    the frozen sm86 template needs no edit. This additionally resolves the reserved ``default``
    placement key onto ``device_name`` and rewrites each ``buffers.*.tier`` to the physical tier
    name ``tier_name_for`` reports, so a *device-independent* document lowers with zero PKIR edits.

    ``tier_name_for`` is passed in (``DeviceSpec.tier_name_for``) rather than imported, so the IR
    keeps knowing nothing about device specs.
    """

    data = doc.model_dump(by_alias=True, exclude_none=True)
    key = doc.placement_key(device_name)
    if key is not None:
        data["placement"][device_name] = data["placement"][key]
    if tier_name_for is not None:
        for buffer in data.get("buffers", {}).values():
            try:
                buffer["tier"] = tier_name_for(buffer["tier"])
            except KeyError:
                pass  # G1 already reported the unresolvable tier; do not mask it here.
    return data


def step_kind(step: Step) -> str:
    """The YAML key naming ``step``'s branch (``copy``, ``reduce``, ...)."""

    for key, attr in STEP_KINDS.items():
        if hasattr(step, attr):
            return key
    raise TypeError(f"unknown step branch {type(step).__name__}")  # pragma: no cover


def _lookup(data, path: tuple) -> object:
    value = data
    for part in path:
        try:
            value = value[part]
        except (KeyError, IndexError, TypeError):
            return None
    return value


def _filter_union_errors(errors: list[dict], data) -> list[dict]:
    """Pydantic's smart union reports every branch; keep only the step's own branch.

    Step unions are nested (a ``for`` body contains steps), so walk the loc once, dropping
    branch class names and rejecting an error whose branch does not match the actual YAML key.
    """

    kept: list[dict] = []
    for error in errors:
        filtered: list = []
        path: list = []
        drop = False
        for part in error.get("loc", ()):
            if part in _STEP_CLASSES:
                step = _lookup(data, tuple(path))
                actual = next(
                    (
                        key
                        for key in _STEP_CLASSES.values()
                        if isinstance(step, dict) and key in step
                    ),
                    None,
                )
                if actual is not None and _STEP_CLASSES[part] != actual:
                    drop = True
                    break
                continue
            if part == "root":
                continue
            filtered.append(part)
            path.append(part)
        if drop:
            continue
        kept.append({**error, "loc": tuple(filtered)})

    seen: set[tuple] = set()
    unique: list[dict] = []
    for error in kept:
        key = (error.get("type"), tuple(error.get("loc", ())), error.get("msg"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(error)
    return unique


def _diagnostic_from_error(
    exc: ValidationError,
    display: str,
    lines,
    data,
) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    for error in _filter_union_errors(exc.errors(), data):
        loc = tuple(error.get("loc", ()))
        code = "P-UNKNOWN-KEY" if error.get("type") == "extra_forbidden" else "P-SCHEMA"
        if code == "P-UNKNOWN-KEY" and loc:
            message = f"unknown key {loc[-1]!r}"
        else:
            message = str(error.get("msg", "invalid value"))
        line = loc_line(lines, normalize_loc(loc))
        diags.append(
            Diagnostic(
                code=code,
                message=message,
                file=display,
                line=line,
                pointer=loc_pointer(loc),
            )
        )
    return diags


def parse_pkir(
    path: str | Path, display: str | None = None
) -> tuple[PkirDoc | None, list[Diagnostic]]:
    """Parse one PKIR document. Returns ``(doc, [])`` or ``(None, diagnostics)``."""

    path = Path(path)
    display = display or str(path)
    try:
        data, lines = load_yaml(path)
    except YamlLoadError as exc:
        return None, [
            Diagnostic(
                code="P-SCHEMA", message=exc.message, file=display, line=exc.line, pointer=""
            )
        ]
    try:
        return PkirDoc.model_validate(data), []
    except ValidationError as exc:
        return None, _diagnostic_from_error(exc, display, lines, data)
