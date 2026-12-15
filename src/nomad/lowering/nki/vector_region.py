"""The PKIR v0.2 tile constructs on a NeuronCore: `reduce`, `broadcast`, `elementwise`, `layout`.

`nomad.lowering.nki.rmsnorm` and `nomad.lowering.nki.softmax` are two *region shapes* built out of
these constructs; everything they share -- how a tile buffer maps onto SBUF, how a rank-1 buffer is
oriented, how each construct is realized, and the generated-source skeleton -- lives here, so the
two matchers differ only in the step sequence they accept.

How the contract §9 constructs are realized on a NeuronCore-v3 (pkir-spec §4/§8):

| PKIR | trn2 realization |
|---|---|
| a rank-2 `buffers.*` | SBUF tile, PKIR axis 0 on the 128 partitions, axis 1 on the free dim |
| a rank-1 `buffers.*` (§9.5) | an SBUF tile with a unit axis: a per-row statistic is `(rows, 1)`, |
| | a per-column statistic is `(1, cols)`. SBUF has no rank-1 tensor ("SBUF |
| | and PSUM tensors must have at least 2 dimensions") |
| `copy` global -> scratch | `nisa.dma_copy`, clipped to the tensor extent |
| `copy` scratch -> global, `cast` | `nl.store`, whose DMA converts f32 -> f16 in flight |
| `fill` | `nisa.memset` |
| `reduce` `axis: row` | `nisa.tensor_reduce(..., axis=1)`: the Vector Engine reduces **free** |
| | dims only, and `row` is exactly the free axis |
| `reduce` `axis: col` | `nisa.nc_transpose` -> `tensor_reduce(axis=1)` -> `nc_transpose` back. |
| | This is the transpose `capabilities.reduce.scopes: [tile_col]` promised |
| | on trn2: there is no partition-axis reduction instruction |
| `broadcast` | `nl.broadcast_to`, along the free axis (`row`) or the partitions (`col`) |
| `elementwise` unary | `nl.exp` / `nl.rsqrt` (Scalar Engine activation tables) |
| `elementwise` binary | `nl.multiply` / `nl.add` / `nl.subtract` / `nl.maximum` |
| `elementwise` `op: div` | **no divide exists on this device** -- see the caveat below |
| `layout` `kind: transpose` | `nisa.nc_transpose` through PSUM (an identity `nc_matmul`) |
| `layout` `kind: split/merge` | **not covered**; `match` says `L-TEMPLATE` rather than guessing |
| `wait`/`signal` slots | the generated dataflow, as in the tiled-GEMM lowering: a `full` edge is |
| | the read-after-write on the tile, a `free` edge the write-after-read |

Honest caveats, recorded in `meta` rather than hidden:

* **`op: div` has no realization on Trainium.** Both spellings the device rejects are explicit:
  `tensor_scalar` says "no engine runs divide, mod or fmod as an arithmetic tensor_scalar
  operator", and `tensor_tensor` says divide "is only supported on integer tiles". Division by a
  *literal* is therefore realized as multiplication by the literal's trace-time reciprocal, and
  division by a *buffer* as `nl.reciprocal` followed by a multiply. Both can differ from exact
  division in the last ulp, and `nl.reciprocal`'s own documented accuracy is 400 ULP over
  2^-42 <= |x| < 2^42 (`nki/language/_operators.py`). `meta["div_realization"]` records which
  spelling each `div` step got; `capabilities` has no field for a `div`/`reciprocal` accuracy
  bound, so nothing here is checked against one.
* **The transcendental bound is not measured.** `capabilities.transcendental.max_rel_error` is
  `1.0e-3` on trn2 and is marked UNVERIFIED there. `nki.simulate` evaluates `exp`/`rsqrt` in numpy,
  so a simulator run says nothing about the Scalar Engine's lookup tables; `meta` carries the
  declared bound and `transcendental_bound_verified: false`.
* **`buffers.*.stride` padding is not reproduced**, for the same reason as the tiled-GEMM lowering:
  SBUF is partition-addressed and has no bank-conflict rule. Recorded in `meta["declared_stride"]`.
* **Dtypes are promoted to each step's destination.** A PKIR step carries no dtype of its own, so
  every realization computes in the dtype of its declared `dst` buffer (`dtype=` on the `nl` call)
  and lets f16 inputs promote. `meta["dtype_rule"]` states this.
* **Nothing here ran on silicon.** `meta["execution"] = "cpu-simulator"`.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from string import Template
from typing import Any

from nomad.devicespec.spec import DeviceSpec
from nomad.lowering.common import LoweringError, const_int
from nomad.lowering.nki.kernel import (
    DTYPE_BYTES,
    NL_BUFFER,
    NL_DTYPE,
    NkiTarget,
    expect,
    resolve_tier,
    tier,
)

#: PKIR tile axes, in `tile` declaration order.
TILE_AXES = ("m", "n", "k")

#: PKIR elementwise op -> the `nki.language` call realizing it. `div` is deliberately absent: no
#: Trainium engine divides (see the module docstring), so it is realized through `nl.reciprocal`.
NL_ELEMENTWISE = {
    "exp": "nl.exp",
    "rsqrt": "nl.rsqrt",
    "mul": "nl.multiply",
    "scale": "nl.multiply",
    "add": "nl.add",
    "sub": "nl.subtract",
    "max": "nl.maximum",
}
#: `elementwise` ops that take no `operand` (contract §9.3).
UNARY_OPS = frozenset({"exp", "rsqrt"})
#: `elementwise` ops whose accuracy contract is `capabilities.transcendental` (contract §9.3).
TRANSCENDENTAL_OPS = frozenset({"exp", "rsqrt"})
#: PKIR reduce op -> the `nki.language` reduction `nisa.tensor_reduce` takes, and its identity.
NL_REDUCE = {"add": ("nl.add", 0.0), "max": ("nl.max", None)}
#: PKIR reduce/broadcast axis -> the `capabilities.reduce.scopes` entry it needs (contract §9.1).
AXIS_SCOPE = {"row": "tile_row", "col": "tile_col"}


def flat(text: Any) -> str:
    return re.sub(r"\s+", "", str(text))


def slots(step: Mapping, *keys: str) -> list[str]:
    out: set[str] = set()
    for key in keys:
        out |= set(step.get(key) or [])
    return sorted(out)


# --------------------------------------------------------------------------- the tile model


@dataclass(frozen=True)
class TileBuffer:
    """A PKIR buffer as a NeuronCore tile.

    `axes` is the pair of *tile-axis tokens* the tile's (partition, free) dimensions span, where
    `"1"` marks a unit axis. `[tile.m, tile.k]` is `("m", "k")`; the rank-1 per-row statistic
    `[tile.m]` is `("m", "1")`; a transposed tile `[tile.n, tile.m]` is `("n", "m")`.
    """

    name: str
    tier: str  # resolved physical DeviceSpec tier name
    role: str  # the portable role it was resolved for
    dtype: str  # PKIR dtype
    axes: tuple[str, str]
    extents: tuple[int, int]  # concrete (partition, free) extents of one stage
    stages: int
    declared_shape: tuple[str, ...]
    declared_stride: tuple[str, ...]

    @property
    def is_vector(self) -> bool:
        return "1" in self.axes

    @property
    def orientation(self) -> str:
        """`tile`, `partition_vector` (one value per row) or `free_vector` (one per column)."""
        if self.axes[1] == "1":
            return "partition_vector"
        if self.axes[0] == "1":
            return "free_vector"
        return "tile"

    @property
    def bytes(self) -> int:
        return self.extents[0] * self.extents[1] * DTYPE_BYTES[self.dtype] * self.stages


@dataclass(frozen=True)
class Scratch:
    """A tile a *realization* needs that the document does not declare.

    Transposes land in PSUM and reciprocals need somewhere to go; those tiles are real on-chip
    footprint, so they are matched, costed and reported next to the declared buffers rather than
    appearing from nowhere inside the emitter.
    """

    name: str
    dtype: str
    axes: tuple[str, str]
    extents: tuple[int, int]
    role: str
    pointer: str
    purpose: str

    @property
    def bytes(self) -> int:
        return self.extents[0] * self.extents[1] * DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class TileStep:
    """One realized PKIR step. `kind` is the PKIR step kind, narrowed for copies."""

    kind: str  # fill | load | store | reduce | broadcast | elementwise | layout
    pointer: str
    dst: str = ""  # the destination buffer; empty on a `store`, whose destination is a tensor
    src: str = ""  # the source buffer; empty on a `load`/`fill`
    op: str = ""
    axis: str = ""
    operand: str | float | None = None
    value: float | None = None
    init: float | None = None
    perm: tuple[int, ...] = ()
    layout_kind: str = ""
    src_stage: str = ""  # loop variable indexing a staged `src`
    dst_stage: str = ""  # loop variable indexing a staged `dst`
    tensor: str = ""  # the global tensor a load reads / a store writes
    tensor_axes: tuple[str, ...] = ()  # its axes, as tile-axis tokens, in tensor order
    cast: str = ""
    pad: bool = False
    mask: bool = False
    slots: tuple[str, ...] = ()


@dataclass(frozen=True)
class TileLoop:
    """A `for` step over one tile axis of a tensor dimension."""

    var: str
    axis: str
    param: str
    pointer: str
    body: tuple[TileStep, ...]


@dataclass(frozen=True)
class LoopHeader:
    """What `VectorReader.loop` found: a template reads `steps`, then rebuilds a `TileLoop`.

    The trip count is checked in `loop()` rather than when the header is read, because which tensor
    dimension the loop's axis spans is only known once the *slices inside the loop* have been read.
    """

    var: str
    axis: str
    pointer: str
    trips: str
    steps: Sequence
    reader: VectorReader

    @property
    def base(self) -> str:
        """The JSON Pointer prefix of the loop's own body, for the steps inside it."""
        return f"{self.pointer}/body"

    def loop(self, *body: TileStep) -> TileLoop:
        param, _ = self.reader.axis_cover.get(self.axis, ("", ""))
        expect(
            param != "",
            f"{self.pointer}/trips",
            f"no slice in this loop blocks tile.{self.axis}, so a loop over it has no extent",
        )
        expect(
            self.trips == f"ceil_div({param},tile.{self.axis})",
            f"{self.pointer}/trips",
            f"expected ceil_div({param}, tile.{self.axis})",
        )
        return TileLoop(self.var, self.axis, param, self.pointer, tuple(body))


@dataclass(frozen=True)
class VectorRegion:
    """What the v0.2 NKI emitter needs from a matched document. Engine-agnostic by construction."""

    kernel: str
    template: str
    tile: tuple[int, int, int]
    rows_axis: str
    free_axis: str
    #: tile axis -> (tensor param it spans, how it is covered: a grid index, a loop var, or "whole")
    axis_cover: dict[str, tuple[str, str]]
    grid_order: tuple[str, ...]  # grid index names, in document order, that actually block an axis
    buffers: dict[str, TileBuffer]
    scratch: tuple[Scratch, ...]
    inputs: tuple[tuple[str, str, tuple[str, ...]], ...]  # (name, dtype, param shape)
    output: tuple[str, str, tuple[str, ...]]
    params: tuple[str, ...]
    body: tuple[Any, ...]  # TileStep | TileLoop
    assume: tuple[str, ...]
    #: param -> the value an `assume: ["P == v"]` predicate pins it to.
    pins: dict[str, int]
    footprint: dict[str, int]
    slot_edges: dict[str, list[str]]
    notes: dict[str, Any] = field(default_factory=dict)
    workers: int | None = None

    @property
    def stages(self) -> int:
        return max((buf.stages for buf in self.buffers.values()), default=1)

    @property
    def scratch_bytes(self) -> int:
        return self.footprint.get("scratch", 0)

    @property
    def accumulator_bytes(self) -> int:
        return self.footprint.get("accumulator", 0)

    @property
    def dtypes(self) -> tuple[str, ...]:
        return tuple(dtype for _, dtype, _ in self.inputs) + (self.output[1],)

    @property
    def tensors(self) -> tuple[str, ...]:
        return tuple(name for name, _, _ in self.inputs) + (self.output[0],)

    def trace_inputs(
        self, shape: tuple[int, ...] | None = None
    ) -> tuple[tuple[str, tuple[int, ...], str], ...]:
        """The `(tensor, shape, dtype)` triples `compile_neff` traces this region at.

        One block of the region's own tile: every param takes the tile extent of the axis it spans,
        so the traced NEFF covers exactly one grid step -- *except* a param an `assume` predicate
        pins to a value (RMSNorm's `K == 256`), which is traced at that value. Tracing a pinned
        param at anything else would trip the generated `assert` instead of compiling.
        """
        extents = dict(zip(TILE_AXES, shape or self.tile, strict=True))
        sizes = {
            param: self.pins.get(param, extents[axis])
            for axis, (param, _) in self.axis_cover.items()
        }
        return tuple(
            (name, tuple(sizes[param] for param in params), dtype)
            for name, dtype, params in self.inputs
        )


# --------------------------------------------------------------------------- reading a document


class VectorReader:
    """Reads the pieces of a v0.2 vector region that every region of this shape shares.

    A template's `match` drives it: it asks for the buffers it expects, reads each step in the
    order its region shape fixes, and calls `finish`. Everything device-specific comes from
    `device`/`target`, never from the document.
    """

    def __init__(
        self,
        doc: Mapping,
        device: DeviceSpec,
        target: NkiTarget,
        *,
        template: str,
        rows_axis: str,
        free_axis: str,
    ) -> None:
        self.doc = doc
        self.device = device
        self.target = target
        self.template = template
        self.rows_axis = rows_axis
        self.free_axis = free_axis
        expect(doc.get("pkir") == 0, "/pkir", "the template reads PKIR revision 0")
        kernel = str(doc.get("kernel", ""))
        expect(re.fullmatch(r"[A-Za-z_]\w*", kernel), "/kernel", "must be a Python identifier")
        self.kernel = kernel
        tile = {k: const_int(v, {}, f"/tile/{k}") for k, v in dict(doc["tile"]).items()}
        expect(set(tile) == set(TILE_AXES), "/tile", "expected tile.m, tile.n, tile.k")
        self.tile_sizes = tile
        self.tensors: Mapping[str, Mapping] = doc["tensors"]
        self.params = tuple(str(p) for p in doc.get("params", []))
        self.assume = tuple(str(p) for p in doc.get("assume", []))
        self._bounds = tuple(
            (match.group(1), match.group(2), int(match.group(3)))
            for match in (
                re.fullmatch(r"\s*(\w+)\s*(==|<=)\s*([0-9]+)\s*", predicate)
                for predicate in self.assume
            )
            if match is not None
        )
        self.buffers: dict[str, TileBuffer] = {}
        self.scratch: list[Scratch] = []
        self.slot_edges: dict[str, list[str]] = {}
        self.axis_cover: dict[str, tuple[str, str]] = {}
        self._div_realization: dict[str, str] = {}
        self._transcendental: list[str] = []
        self.grid_keys = tuple(doc.get("grid") or {})
        self._loop_vars: set[str] = set()
        self.declare_buffers()

    # ---------------------------------------------------------------- buffers

    def _token(self, expr: Any, pointer: str) -> str:
        """The tile-axis token a buffer extent spells: `tile.k` -> `"k"`, `1` -> `"1"`."""
        text = flat(expr)
        if text in {f"tile.{axis}" for axis in TILE_AXES}:
            return text.split(".")[1]
        if text == "1":
            return "1"
        raise LoweringError(
            "L-TEMPLATE",
            pointer,
            f"a vector-region buffer extent must be tile.m, tile.n, tile.k or 1; got {text!r}",
        )

    def declare_buffers(self) -> None:
        """Resolve every declared buffer into a tile, before any step references one.

        All of them, not only the referenced ones: a declared buffer occupies its tier whether the
        body uses it or not, and `finish` costs the footprint against the device's own ceiling.
        """
        for name in self.doc["buffers"]:
            self.buffer(name)

    def _role_for(self, name: str, ref: str) -> str:
        """The portable role a vector-region buffer's declared tier plays.

        A vector region has no matmul, so there is no `accumulate_in` to read: a buffer is scratch
        unless its tier only carries the accumulator role (which is where a transpose lands).
        """
        pointer = f"/buffers/{name}/tier"
        first: LoweringError | None = None
        for role in ("scratch", self.target.accumulate_in):
            try:
                resolve_tier(self.device, ref, role, pointer)
            except LoweringError as exc:
                first = first or exc
                continue
            return role
        assert first is not None
        raise first

    def buffer(
        self, name: str, pointer: str | None = None, *, role: str | None = None
    ) -> TileBuffer:
        """Resolve one declared buffer into a tile, or reject a shape this template cannot hold."""
        declared = self.doc["buffers"]
        pointer = pointer or f"/buffers/{name}"
        expect(name in declared, pointer, f"no buffer {name!r} is declared")
        buf = declared[name]
        where = f"/buffers/{name}"
        role = role or self._role_for(name, str(buf.get("tier", "")))
        shape = list(buf["shape"])
        expect(1 <= len(shape) <= 2, f"{where}/shape", "a vector-region buffer is rank 1 or rank 2")
        tokens = [self._token(extent, f"{where}/shape") for extent in shape]
        if len(tokens) == 1:
            # contract §9.5: a rank-1 buffer is a per-row or per-column statistic. Which one it is
            # follows from the axis it spans -- the region's partition axis means one value per
            # row, the free axis one value per column. Rank-2 spellings say it positionally.
            axis = tokens[0]
            if axis == self.rows_axis:
                axes = (axis, "1")
            elif axis == self.free_axis:
                axes = ("1", axis)
            else:
                raise LoweringError(
                    "L-TEMPLATE",
                    f"{where}/shape",
                    f"rank-1 buffer {name!r} spans tile.{axis}, which is neither this region's "
                    f"partition axis (tile.{self.rows_axis}) nor its free axis "
                    f"(tile.{self.free_axis}); spell it rank-2 to say which",
                )
        else:
            axes = (tokens[0], tokens[1])
        expect(axes != ("1", "1"), f"{where}/shape", f"buffer {name!r} has no non-unit axis")
        dtype = str(buf.get("dtype", ""))
        expect(dtype in NL_DTYPE, f"{where}/dtype", f"expected one of {', '.join(NL_DTYPE)}")
        stages = const_int(buf.get("stages", 1), self.tile_sizes, f"{where}/stages")
        expect(stages >= 1, f"{where}/stages", "stages must be positive")
        resolved = resolve_tier(self.device, str(buf.get("tier", "")), role, f"{where}/tier")
        tile = TileBuffer(
            name=name,
            tier=resolved,
            role=role,
            dtype=dtype,
            axes=axes,
            extents=(self.extent_of(axes[0]), self.extent_of(axes[1])),
            stages=stages,
            declared_shape=tuple(str(e) for e in shape),
            declared_stride=tuple(str(e) for e in (buf.get("stride") or [])),
        )
        self.buffers[name] = tile
        return tile

    def extent_of(self, token: str) -> int:
        return 1 if token == "1" else self.tile_sizes[token]

    # ---------------------------------------------------------------- steps

    def step(self, steps: Sequence, index: int, kind: str, base: str) -> tuple[Mapping, str]:
        """The `index`-th step of `steps`, which must be a `kind` step."""
        pointer = f"{base}/{index}"
        expect(0 <= index < len(steps), base, f"expected a `{kind}` step at {pointer}")
        step = steps[index]
        expect(
            isinstance(step, Mapping) and list(step) == [kind],
            pointer,
            f"expected `{kind}`, got {list(step) if isinstance(step, Mapping) else type(step)}",
        )
        body = step[kind]
        self.slot_edges[f"{pointer}/{kind}"] = slots(body, "wait", "signal")
        return body, f"{pointer}/{kind}"

    def _tensor_slice(self, ref: str, pointer: str) -> tuple[str, tuple[str, ...]]:
        """Read `x[bm*tile.m : bm*tile.m + tile.m, 0 : tile.k]` into (tensor, axis tokens).

        Each axis is either *blocked* by a grid index or loop variable over one tile extent, or
        covered *whole* by a single tile. Both forms are recorded in `axis_cover`, which is what
        the emitter turns into loops and what `trace_inputs` turns into a NEFF shape.
        """
        text = flat(ref)
        match = re.fullmatch(r"(\w+)\[([^\]]*)\]", text)
        expect(match, pointer, f"expected a tensor slice, got {ref!r}")
        assert match is not None
        name, body = match.group(1), match.group(2)
        expect(name in self.tensors, pointer, f"undeclared tensor {name!r}")
        shape = [str(d) for d in self.tensors[name]["shape"]]
        axis_parts = body.split(",")
        expect(
            len(axis_parts) == len(shape),
            pointer,
            f"{name} has {len(shape)} axes; the slice names {len(axis_parts)}",
        )
        tokens: list[str] = []
        for axis, part in enumerate(axis_parts):
            param = shape[axis]
            expect(
                param in self.params,
                f"/tensors/{name}/shape/{axis}",
                f"expected a bare parameter, got {param!r}",
            )
            blocked = re.fullmatch(r"(\w+)\*tile\.(\w+):\1\*tile\.\2\+tile\.\2", part)
            whole = re.fullmatch(r"0:tile\.(\w+)", part)
            if blocked:
                index, token = blocked.group(1), blocked.group(2)
                expect(
                    index in self.grid_keys or index in self._loop_vars,
                    pointer,
                    f"{index!r} is neither a `grid` index nor an enclosing loop variable",
                )
                # A loop-blocked axis is covered by whichever trip the *enclosing* loop is on, so
                # it is recorded as `loop` rather than by name: two passes over the same axis
                # (RMSNorm's `ks` and `kt`) are the same cover, and the emitter reads the variable
                # off the loop it is generating.
                cover = index if index in self.grid_keys else "loop"
            elif whole:
                token, cover = whole.group(1), "whole"
            else:
                raise LoweringError(
                    "L-TEMPLATE",
                    pointer,
                    f"axis {axis} of {ref!r} must be `i*tile.a : i*tile.a + tile.a` or "
                    f"`0 : tile.a`",
                )
            expect(token in TILE_AXES, pointer, f"unknown tile axis tile.{token}")
            previous = self.axis_cover.get(token)
            expect(
                previous in (None, (param, cover)),
                pointer,
                f"tile.{token} already covers {previous}, not {(param, cover)}",
            )
            self.axis_cover[token] = (param, cover)
            tokens.append(token)
        return name, tuple(tokens)

    def _buffer_ref(self, ref: str, pointer: str) -> tuple[str, str]:
        """Read a buffer reference, which is either `A` or the staged `A[kt]`."""
        text = flat(ref)
        staged = re.fullmatch(r"(\w+)\[(\w+)\]", text)
        name, stage = (staged.group(1), staged.group(2)) if staged else (text, "")
        expect(
            name in self.buffers,
            pointer,
            f"{name!r} is not one of this region's buffers ({', '.join(self.buffers)})",
        )
        if stage:
            expect(
                self.buffers[name].stages > 1,
                pointer,
                f"{name!r} is indexed as a staged buffer but declares no `stages`",
            )
        return name, stage

    def fill(self, steps: Sequence, index: int, base: str) -> TileStep:
        body, pointer = self.step(steps, index, "fill", base)
        name, _ = self._buffer_ref(str(body["dst"]), f"{pointer}/dst")
        return TileStep(
            kind="fill",
            pointer=pointer,
            dst=name,
            value=float(body.get("value", 0.0)),
            slots=tuple(self.slot_edges[pointer]),
        )

    def load(self, steps: Sequence, index: int, base: str) -> TileStep:
        body, pointer = self.step(steps, index, "copy", base)
        tensor, axes = self._tensor_slice(str(body["src"]), f"{pointer}/src")
        name, stage = self._buffer_ref(str(body["dst"]), f"{pointer}/dst")
        expect(
            body.get("cast") is None,
            f"{pointer}/cast",
            "a global -> scratch copy is a DMA, which does not convert; drop `cast`",
        )
        expect(
            str(self.tensors[tensor]["dtype"]) == self.buffers[name].dtype,
            f"{pointer}/dst",
            f"{tensor} is {self.tensors[tensor]['dtype']} but {name} is "
            f"{self.buffers[name].dtype}; a DMA does not convert",
        )
        return TileStep(
            kind="load",
            pointer=pointer,
            dst=name,
            dst_stage=stage,
            tensor=tensor,
            tensor_axes=axes,
            pad=body.get("pad") == "zero",
            slots=tuple(self.slot_edges[pointer]),
        )

    def store(self, steps: Sequence, index: int, base: str) -> TileStep:
        body, pointer = self.step(steps, index, "copy", base)
        name, stage = self._buffer_ref(str(body["src"]), f"{pointer}/src")
        tensor, axes = self._tensor_slice(str(body["dst"]), f"{pointer}/dst")
        out_dtype = str(self.tensors[tensor]["dtype"])
        cast = str(body.get("cast") or "")
        if self.buffers[name].dtype != out_dtype:
            expect(
                cast == out_dtype,
                f"{pointer}/cast",
                f"the store converts {self.buffers[name].dtype} -> {out_dtype}; declare "
                f"`cast: {out_dtype}`",
            )
        return TileStep(
            kind="store",
            pointer=pointer,
            src=name,
            src_stage=stage,
            tensor=tensor,
            tensor_axes=axes,
            cast=cast,
            mask=body.get("mask") is True,
            slots=tuple(self.slot_edges[pointer]),
        )

    def reduce(
        self, steps: Sequence, index: int, base: str, *, op: str, axis: str | None = None
    ) -> TileStep:
        body, pointer = self.step(steps, index, "reduce", base)
        expect(body.get("op") == op, f"{pointer}/op", f"expected op: {op}")
        got_axis = str(body.get("axis", ""))
        expect(axis is None or got_axis == axis, f"{pointer}/axis", f"expected axis: {axis}")
        expect(got_axis in AXIS_SCOPE, f"{pointer}/axis", "expected axis: row or col")
        self._require_reduce(op, got_axis, pointer)
        src, src_stage = self._buffer_ref(str(body["src"]), f"{pointer}/src")
        dst, dst_stage = self._buffer_ref(str(body["dst"]), f"{pointer}/dst")
        source, target_buf = self.buffers[src], self.buffers[dst]
        expect(
            source.orientation == "tile",
            f"{pointer}/src",
            f"the reduction source {src!r} is a {source.orientation}, not a tile",
        )
        want = (source.axes[0], "1") if got_axis == "row" else ("1", source.axes[1])
        expect(
            target_buf.axes == want,
            f"{pointer}/dst",
            f"a {got_axis} reduction of {source.axes} lands in {want}; {dst!r} is "
            f"{target_buf.axes}",
        )
        init = None if body.get("init") is None else float(body["init"])
        if got_axis == "col":
            self._require_transpose(source, pointer)
            self.scratch.extend(self._col_reduce_scratch(source, target_buf, pointer))
        return TileStep(
            kind="reduce",
            pointer=pointer,
            src=src,
            src_stage=src_stage,
            dst=dst,
            dst_stage=dst_stage,
            op=op,
            axis=got_axis,
            init=init,
            slots=tuple(self.slot_edges[pointer]),
        )

    def broadcast(
        self, steps: Sequence, index: int, base: str, *, axis: str | None = None
    ) -> TileStep:
        body, pointer = self.step(steps, index, "broadcast", base)
        got_axis = str(body.get("axis", ""))
        expect(axis is None or got_axis == axis, f"{pointer}/axis", f"expected axis: {axis}")
        expect(got_axis in AXIS_SCOPE, f"{pointer}/axis", "expected axis: row or col")
        src, src_stage = self._buffer_ref(str(body["src"]), f"{pointer}/src")
        dst, dst_stage = self._buffer_ref(str(body["dst"]), f"{pointer}/dst")
        source, target_buf = self.buffers[src], self.buffers[dst]
        expect(
            target_buf.orientation == "tile",
            f"{pointer}/dst",
            f"a broadcast destination must be a tile; {dst!r} is a {target_buf.orientation}",
        )
        want = (target_buf.axes[0], "1") if got_axis == "row" else ("1", target_buf.axes[1])
        expect(
            source.axes == want,
            f"{pointer}/src",
            f"a {got_axis} broadcast into {target_buf.axes} reads a {want} vector; {src!r} is "
            f"{source.axes}",
        )
        return TileStep(
            kind="broadcast",
            pointer=pointer,
            src=src,
            src_stage=src_stage,
            dst=dst,
            dst_stage=dst_stage,
            axis=got_axis,
            slots=tuple(self.slot_edges[pointer]),
        )

    def elementwise(self, steps: Sequence, index: int, base: str, *, op: str) -> TileStep:
        body, pointer = self.step(steps, index, "elementwise", base)
        expect(body.get("op") == op, f"{pointer}/op", f"expected op: {op}")
        src, src_stage = self._buffer_ref(str(body["src"]), f"{pointer}/src")
        dst, dst_stage = self._buffer_ref(str(body["dst"]), f"{pointer}/dst")
        source, target_buf = self.buffers[src], self.buffers[dst]
        expect(
            source.axes == target_buf.axes,
            f"{pointer}/dst",
            f"elementwise {op} maps {source.axes} onto {target_buf.axes}",
        )
        raw = body.get("operand")
        unary = op in UNARY_OPS
        expect(
            (raw is None) == unary,
            f"{pointer}/operand",
            f"{'unary' if unary else 'binary'} op {op!r} "
            f"{'takes no' if unary else 'requires an'} `operand`",
        )
        if op in TRANSCENDENTAL_OPS:
            self._require_transcendental(op, pointer)
        operand: str | float | None = None
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            operand = float(raw)
            if op == "div":
                expect(operand != 0.0, f"{pointer}/operand", "division by the literal zero")
                self._div_realization[pointer] = (
                    f"multiply by the trace-time reciprocal 1/{operand!r}"
                )
        elif isinstance(raw, str):
            name, stage = self._buffer_ref(raw, f"{pointer}/operand")
            expect(
                stage == "" or self.buffers[name].stages > 1,
                f"{pointer}/operand",
                "staged operand",
            )
            other = self.buffers[name]
            expect(
                other.axes == target_buf.axes
                or (other.is_vector and other.axes[0] in (target_buf.axes[0], "1")),
                f"{pointer}/operand",
                f"operand {name!r} is {other.axes}, which neither matches {target_buf.axes} nor "
                f"broadcasts onto it",
            )
            operand = f"{name}[{stage}]" if stage else name
            if op == "div":
                self.scratch.append(
                    Scratch(
                        name=f"_rcp{len(self.scratch)}",
                        dtype=target_buf.dtype,
                        axes=other.axes,
                        extents=other.extents,
                        role="scratch",
                        pointer=pointer,
                        purpose=f"reciprocal of {name} ({op} has no Trainium instruction)",
                    )
                )
                self._div_realization[pointer] = f"nl.reciprocal({name}) then multiply"
        elif raw is not None:
            raise LoweringError("L-TEMPLATE", f"{pointer}/operand", f"unsupported operand {raw!r}")
        expect(
            op in NL_ELEMENTWISE or op == "div",
            f"{pointer}/op",
            f"the NKI backend realizes {', '.join(sorted({*NL_ELEMENTWISE, 'div'}))}",
        )
        if op == "scale":
            expect(
                isinstance(operand, float),
                f"{pointer}/operand",
                "`scale` multiplies by a scalar; use `mul` for a tile operand",
            )
        return TileStep(
            kind="elementwise",
            pointer=pointer,
            src=src,
            src_stage=src_stage,
            dst=dst,
            dst_stage=dst_stage,
            op=op,
            operand=operand,
            slots=tuple(self.slot_edges[pointer]),
        )

    def layout(self, steps: Sequence, index: int, base: str, *, kind: str) -> TileStep:
        body, pointer = self.step(steps, index, "layout", base)
        got = str(body.get("kind", ""))
        # The "not covered" answer comes first: a `split` here is better reported as a construct
        # this backend does not realize than as the wrong kind for this position in the region.
        if got != "transpose":
            raise LoweringError(
                "L-TEMPLATE",
                f"{pointer}/kind",
                f"the NKI backend does not cover `layout` kind {got!r}: a split/merge re-ranks the "
                "tile, and a NeuronCore tile's axis 0 is its partition axis, so neither is the "
                "reindexing it is on a flat address space. Only `transpose` is realized here",
            )
        expect(got == kind, f"{pointer}/kind", f"expected kind: {kind} at this step")
        perm = tuple(int(axis) for axis in (body.get("perm") or ()))
        expect(perm == (1, 0), f"{pointer}/perm", "the NKI backend realizes perm: [1, 0]")
        src, src_stage = self._buffer_ref(str(body["src"]), f"{pointer}/src")
        dst, dst_stage = self._buffer_ref(str(body["dst"]), f"{pointer}/dst")
        source, target_buf = self.buffers[src], self.buffers[dst]
        expect(
            target_buf.axes == (source.axes[1], source.axes[0]),
            f"{pointer}/dst",
            f"transposing {source.axes} gives {(source.axes[1], source.axes[0])}; {dst!r} is "
            f"{target_buf.axes}",
        )
        self._require_transpose(source, pointer)
        if target_buf.role != self.target.accumulate_in or target_buf.dtype != source.dtype:
            # nc_transpose on the Tensor Engine writes PSUM and (gen3+) keeps the input dtype, so a
            # destination that is neither needs a staging tile plus a copy.
            self.scratch.append(
                Scratch(
                    name=f"_tr{len(self.scratch)}",
                    dtype=source.dtype,
                    axes=target_buf.axes,
                    extents=target_buf.extents,
                    role=self.target.accumulate_in,
                    pointer=pointer,
                    purpose=f"nc_transpose destination for {src} (PSUM, input dtype)",
                )
            )
        return TileStep(
            kind="layout",
            pointer=pointer,
            layout_kind=got,
            perm=perm,
            src=src,
            src_stage=src_stage,
            dst=dst,
            dst_stage=dst_stage,
            slots=tuple(self.slot_edges[pointer]),
        )

    def loop(self, steps: Sequence, index: int, base: str, *, axis: str) -> LoopHeader:
        """Read a `for` step tripping over `axis`, returning its body, pointer and variable."""
        body, pointer = self.step(steps, index, "for", base)
        var = str(body.get("var", ""))
        expect(re.fullmatch(r"[A-Za-z_]\w*", var), f"{pointer}/var", "must be an identifier")
        expect(
            var not in self.grid_keys and var not in self.params,
            f"{pointer}/var",
            f"loop variable {var!r} shadows a grid index or a parameter",
        )
        self._loop_vars.add(var)
        return LoopHeader(
            var=var,
            axis=axis,
            pointer=pointer,
            trips=flat(body.get("trips")),
            steps=body["body"],
            reader=self,
        )

    # ---------------------------------------------------------------- capability gates

    def _require_reduce(self, op: str, axis: str, pointer: str) -> None:
        cap = getattr(self.device.capabilities, "reduce", None)
        scope = AXIS_SCOPE[axis]
        if cap is None:
            raise LoweringError(
                "L-TARGET",
                pointer,
                f"device {self.device.name!r} declares no `capabilities.reduce`; this region "
                "cannot be lowered for it",
            )
        if op not in cap.ops:
            raise LoweringError(
                "L-TARGET",
                f"{pointer}/op",
                f"reduce op {op!r} is not in capabilities.reduce.ops {list(cap.ops)}",
            )
        if scope not in cap.scopes:
            raise LoweringError(
                "L-TARGET",
                f"{pointer}/axis",
                f"reduce axis {axis!r} needs scope {scope!r}, not in capabilities.reduce.scopes "
                f"{list(cap.scopes)}",
            )

    def _require_transcendental(self, op: str, pointer: str) -> None:
        cap = getattr(self.device.capabilities, "transcendental", None)
        if cap is None:
            raise LoweringError(
                "L-TARGET",
                pointer,
                f"device {self.device.name!r} declares no `capabilities.transcendental`; op "
                f"{op!r} is unavailable",
            )
        if op not in cap.ops:
            raise LoweringError(
                "L-TARGET",
                f"{pointer}/op",
                f"op {op!r} is not in capabilities.transcendental.ops {list(cap.ops)}",
            )
        self._transcendental.append(op)

    def _require_transpose(self, source: TileBuffer, pointer: str) -> None:
        """A transpose is an identity `nc_matmul` on the PE array: gate it on the Tensor Engine."""
        if not self.target.has_matmul:
            raise LoweringError(
                "L-TARGET",
                pointer,
                f"device {self.device.name!r} declares no `capabilities.matmul`; on a NeuronCore a "
                "tile transpose (and so a tile_col reduction) is an identity matmul on the Tensor "
                "Engine, so it cannot be realized here",
            )
        limit = self.target.transpose_fmax
        for extent, which in ((source.extents[0], "partition"), (source.extents[1], "free")):
            if extent > limit:
                raise LoweringError(
                    "L-RESOURCE",
                    pointer,
                    f"a transpose of a {source.extents[0]}x{source.extents[1]} tile exceeds the "
                    f"Tensor Engine's {limit}x{limit} transpose window on its {which} axis",
                )

    def _col_reduce_scratch(
        self, source: TileBuffer, target_buf: TileBuffer, pointer: str
    ) -> tuple[Scratch, ...]:
        """The three tiles a `tile_col` reduction needs: transpose, column, transpose back."""
        n = len(self.scratch)
        flipped = (source.axes[1], source.axes[0])
        flipped_extents = (source.extents[1], source.extents[0])
        return (
            Scratch(
                name=f"_ct{n}",
                dtype=source.dtype,
                axes=flipped,
                extents=flipped_extents,
                role=self.target.accumulate_in,
                pointer=pointer,
                purpose="nc_transpose of the reduction source (PSUM, input dtype)",
            ),
            Scratch(
                name=f"_cv{n}",
                dtype=target_buf.dtype,
                axes=(flipped[0], "1"),
                extents=(flipped_extents[0], 1),
                role="scratch",
                pointer=pointer,
                purpose="the free-axis reduction of the transposed tile",
            ),
            Scratch(
                name=f"_cb{n}",
                dtype=target_buf.dtype,
                axes=("1", flipped[0]),
                extents=(1, flipped_extents[0]),
                role=self.target.accumulate_in,
                pointer=pointer,
                purpose="nc_transpose of that column vector back onto the free axis",
            ),
        )

    # ---------------------------------------------------------------- finishing up

    def pinned(self, param: str) -> int | None:
        """The tightest upper bound an `assume` predicate puts on `param` (`P == v` or `P <= v`)."""
        bounds = [value for name, _, value in self._bounds if name == param]
        return min(bounds) if bounds else None

    @property
    def pins(self) -> dict[str, int]:
        """`param -> v` for every `assume: ["P == v"]`, which fixes the param exactly."""
        return {name: value for name, op, value in self._bounds if op == "=="}

    def require_whole_axes(self) -> None:
        """Every axis one tile covers whole must be pinned by `assume` to fit that tile.

        Without the predicate the region is silently wrong on a larger tensor: a softmax whose row
        does not fit the tile would normalize over a prefix of the row. The generated kernel turns
        each `assume` into a trace-time assert, so the predicate is also *checked*, not just read.
        """
        for axis, (param, cover) in self.axis_cover.items():
            if cover != "whole":
                continue
            extent = self.tile_sizes[axis]
            pin = self.pinned(param)
            if pin is None or pin > extent:
                raise LoweringError(
                    "L-RESOURCE",
                    "/assume",
                    f"one tile covers all of {param} (tile.{axis} = {extent}), so the region is "
                    f'only correct while {param} <= {extent}; declare `assume: ["{param} <= '
                    f'{extent}"]`'
                    + ("" if pin is None else f" (the document pins {param} <= {pin})"),
                )

    def finish(
        self,
        body: Sequence,
        *,
        inputs: Sequence[str],
        output: str,
        notes: Mapping[str, Any] | None = None,
    ) -> VectorRegion:
        """Check the device limits and build the region."""
        self.require_whole_axes()
        for name, tensor in self.tensors.items():
            is_out = bool(tensor.get("out"))
            expect(
                (name == output) == is_out,
                f"/tensors/{name}/out",
                f"{output!r} is this region's only `out: true` tensor",
            )
        grid = dict(self.doc.get("grid") or {})
        covers = {cover for _, cover in self.axis_cover.values()}
        grid_order = tuple(key for key in grid if key in covers)
        for key, trips in grid.items():
            axis = next(
                (a for a, (_, cover) in self.axis_cover.items() if cover == key),
                None,
            )
            if axis is None:
                expect(
                    flat(trips) == "1",
                    f"/grid/{key}",
                    f"no slice blocks on {key!r}, so its extent must be the literal 1",
                )
                continue
            param, _ = self.axis_cover[axis]
            expect(
                flat(trips) == f"ceil_div({param},tile.{axis})",
                f"/grid/{key}",
                f"expected ceil_div({param}, tile.{axis})",
            )
        # Footprint: declared buffers plus the tiles the realizations themselves need.
        footprint: dict[str, int] = {}
        for buf in self.buffers.values():
            footprint[buf.role] = footprint.get(buf.role, 0) + buf.bytes
        for scratch in self.scratch:
            footprint[scratch.role] = footprint.get(scratch.role, 0) + scratch.bytes
        for role, used in footprint.items():
            limit = tier(self.device, role, "/buffers").limit_bytes
            expect(
                used <= limit,
                "/buffers",
                f"{used} B in the {role} tier exceeds its {limit} B limit on device "
                f"{self.device.name!r}",
                "L-RESOURCE",
            )
        for buf in self.buffers.values():
            if buf.extents[0] > self.target.partitions:
                raise LoweringError(
                    "L-RESOURCE",
                    f"/buffers/{buf.name}/shape",
                    f"axis 0 of {buf.name!r} is {buf.extents[0]} elements and lands on the "
                    f"{self.target.partitions} SBUF partitions",
                )
        placement = self.doc.get("placement") or {}
        place = placement.get(self.device.name) or placement.get("default")
        workers = place.get("workers", place.get("warps")) if isinstance(place, Mapping) else None
        limit = self.device.runtime.workers_per_block_max
        if workers is not None and limit is not None:
            expect(
                int(workers) <= int(limit),
                f"/placement/{self.device.name if self.device.name in placement else 'default'}"
                "/workers",
                f"{workers} workers exceeds runtime.workers_per_block_max ({limit}) on device "
                f"{self.device.name!r}",
                "L-RESOURCE",
            )
        tensors = self.tensors
        region_notes: dict[str, Any] = {
            "div_realization": dict(self._div_realization),
            "transcendental_ops": sorted(set(self._transcendental)),
            "dtype_rule": "each step computes in its destination buffer's dtype; inputs promote",
            "rank1_orientation": {
                name: buf.orientation for name, buf in self.buffers.items() if buf.is_vector
            },
            "declared_stride": {
                name: list(buf.declared_stride)
                for name, buf in self.buffers.items()
                if buf.declared_stride
            },
            "stride_reproduced": False,
            "realization_scratch": [
                {
                    "name": s.name,
                    "tier": self.device.tier_name_for(s.role),
                    "role": s.role,
                    "dtype": s.dtype,
                    "shape": list(s.extents),
                    "bytes": s.bytes,
                    "step": s.pointer,
                    "why": s.purpose,
                }
                for s in self.scratch
            ],
        }
        region_notes.update(dict(notes or {}))
        return VectorRegion(
            kernel=self.kernel,
            template=self.template,
            tile=tuple(self.tile_sizes[axis] for axis in TILE_AXES),  # type: ignore[arg-type]
            rows_axis=self.rows_axis,
            free_axis=self.free_axis,
            axis_cover=dict(self.axis_cover),
            grid_order=grid_order,
            buffers=dict(self.buffers),
            scratch=tuple(self.scratch),
            inputs=tuple(
                (name, str(tensors[name]["dtype"]), tuple(str(d) for d in tensors[name]["shape"]))
                for name in inputs
            ),
            output=(
                output,
                str(tensors[output]["dtype"]),
                tuple(str(d) for d in tensors[output]["shape"]),
            ),
            params=self.params,
            body=tuple(body),
            assume=self.assume,
            pins=self.pins,
            footprint=footprint,
            slot_edges=dict(self.slot_edges),
            notes=region_notes,
            workers=int(workers) if workers is not None else None,
        )


# --------------------------------------------------------------------------- emitting NKI


def _const(token: str) -> str:
    return "1" if token == "1" else f"B{token.upper()}"


def _extent(token: str) -> str:
    return "1" if token == "1" else f"{token}h"


def _tile_slice(buf: TileBuffer | Scratch, stage: str = "") -> str:
    index = f"[{stage} % STAGES]" if stage else ""
    return f"{buf.name}{index}[0:{_extent(buf.axes[0])}, 0:{_extent(buf.axes[1])}]"


def _tensor_slice(step: TileStep) -> str:
    axes = ", ".join(f"{axis}0 : {axis}0 + {_extent(axis)}" for axis in step.tensor_axes)
    return f"{step.tensor}[{axes}]"


def _nl(dtype: str) -> str:
    return f"nl.{NL_DTYPE[dtype]}"


def _scratch_for(region: VectorRegion, step: TileStep) -> list[Scratch]:
    return [s for s in region.scratch if s.pointer == step.pointer]


def _emit_step(step: TileStep, region: VectorRegion) -> list[str]:
    """The NKI lines realizing one PKIR step, with the step's pointer as a comment."""
    buffers = region.buffers
    lines: list[str] = []
    if step.kind == "fill":
        dst = buffers[step.dst]
        lines.append(f"# {step.pointer}: fill {step.dst} <- {step.value!r}")
        lines.append(f"nisa.memset({_tile_slice(dst, step.dst_stage)}, {step.value!r})")
        return lines
    if step.kind == "load":
        dst = buffers[step.dst]
        pad = " (`pad: zero` needs no fill)" if step.pad else ""
        lines.append(f"# {step.pointer}: copy {_tensor_slice(step)} -> {step.dst}")
        lines.append(f"#   clipped to the tensor extent{pad}")
        lines.append(
            f"nisa.dma_copy(dst={_tile_slice(dst, step.dst_stage)}, src={_tensor_slice(step)})"
        )
        return lines
    if step.kind == "store":
        src = buffers[step.src]
        cast = f"converting to {NL_DTYPE[step.cast]} in flight" if step.cast else "no conversion"
        mask = " (`mask: true`)" if step.mask else ""
        lines.append(f"# {step.pointer}: copy {step.src} -> {_tensor_slice(step)}")
        lines.append(f"#   the store's DMA is {cast}; the slice is clipped{mask}")
        lines.append(f"nl.store({_tensor_slice(step)}, value={_tile_slice(src, step.src_stage)})")
        return lines
    if step.kind == "reduce":
        return _emit_reduce(step, region)
    if step.kind == "broadcast":
        src, dst = buffers[step.src], buffers[step.dst]
        along = "the free axis" if step.axis == "row" else "the partitions"
        lines.append(f"# {step.pointer}: broadcast {step.src} -> {step.dst} along {along}")
        shape = f"({_extent(dst.axes[0])}, {_extent(dst.axes[1])})"
        lines.append(
            f"{_tile_slice(dst, step.dst_stage)} = nl.broadcast_to("
            f"{_tile_slice(src, step.src_stage)}, {shape}, dtype={_nl(dst.dtype)})"
        )
        return lines
    if step.kind == "elementwise":
        return _emit_elementwise(step, region)
    if step.kind == "layout":
        return _emit_transpose(step, region)
    raise LoweringError("L-TEMPLATE", step.pointer, f"no NKI realization for {step.kind!r}")


def _emit_reduce(step: TileStep, region: VectorRegion) -> list[str]:
    src, dst = region.buffers[step.src], region.buffers[step.dst]
    op, identity = NL_REDUCE[step.op]
    lines = [f"# {step.pointer}: reduce {step.op} along {'rows' if step.axis == 'row' else 'cols'}"]
    if step.axis == "row":
        lines.append(
            f"nisa.tensor_reduce({_tile_slice(dst, step.dst_stage)}, {op}, "
            f"{_tile_slice(src, step.src_stage)}, axis=1, keepdims=True)"
        )
    else:
        transposed, column, back = _scratch_for(region, step)
        lines.append("#   trn2 reduces free dims only, so transpose, reduce, and transpose back")
        lines.append(
            f"nisa.nc_transpose({_tile_slice(transposed)}, {_tile_slice(src, step.src_stage)})"
        )
        lines.append(
            f"nisa.tensor_reduce({_tile_slice(column)}, {op}, {_tile_slice(transposed)}, "
            f"axis=1, keepdims=True)"
        )
        lines.append(f"nisa.nc_transpose({_tile_slice(back)}, {_tile_slice(column)})")
        lines.append(
            f"nisa.tensor_copy(dst={_tile_slice(dst, step.dst_stage)}, src={_tile_slice(back)})"
        )
    if step.init is not None and step.init != identity:
        # A declared non-identity `init` is one extra op against the reduced vector, not a silently
        # dropped field: `reduce` has no init operand on any Trainium engine.
        call = "nl.add" if step.op == "add" else "nl.maximum"
        lines.append(f"#   `init: {step.init!r}` is not {step.op}'s identity, so fold it in")
        lines.append(
            f"{_tile_slice(dst, step.dst_stage)} = {call}({_tile_slice(dst, step.dst_stage)}, "
            f"{step.init!r}, dtype={_nl(dst.dtype)})"
        )
    return lines


def _emit_elementwise(step: TileStep, region: VectorRegion) -> list[str]:
    src, dst = region.buffers[step.src], region.buffers[step.dst]
    lines = [f"# {step.pointer}: elementwise {step.op}"]
    operand = step.operand
    if step.op == "div":
        if isinstance(operand, float):
            reciprocal = 1.0 / operand
            lines.append(
                f"#   no Trainium engine divides, so multiply by the trace-time reciprocal "
                f"1/{operand!r}"
            )
            lines.append(
                f"{_tile_slice(dst, step.dst_stage)} = nl.multiply("
                f"{_tile_slice(src, step.src_stage)}, {reciprocal!r}, dtype={_nl(dst.dtype)})"
            )
            return lines
        assert isinstance(operand, str)
        name, stage = _split_ref(operand)
        other = region.buffers[name]
        (reciprocal_tile,) = _scratch_for(region, step)
        lines.append("#   no Trainium engine divides, so take the reciprocal and multiply")
        lines.append(
            f"{_tile_slice(reciprocal_tile)} = nl.reciprocal({_tile_slice(other, stage)}, "
            f"dtype={_nl(reciprocal_tile.dtype)})"
        )
        lines.append(
            f"{_tile_slice(dst, step.dst_stage)} = nl.multiply("
            f"{_tile_slice(src, step.src_stage)}, {_tile_slice(reciprocal_tile)}, "
            f"dtype={_nl(dst.dtype)})"
        )
        return lines
    call = NL_ELEMENTWISE[step.op]
    args = [_tile_slice(src, step.src_stage)]
    if isinstance(operand, float):
        args.append(repr(operand))
    elif isinstance(operand, str):
        name, stage = _split_ref(operand)
        args.append(_tile_slice(region.buffers[name], stage))
    lines.append(
        f"{_tile_slice(dst, step.dst_stage)} = {call}({', '.join(args)}, dtype={_nl(dst.dtype)})"
    )
    return lines


def _emit_transpose(step: TileStep, region: VectorRegion) -> list[str]:
    src, dst = region.buffers[step.src], region.buffers[step.dst]
    lines = [
        f"# {step.pointer}: layout transpose perm {list(step.perm)}: {step.src} {list(src.axes)} "
        f"-> {step.dst} {list(dst.axes)}",
        "#   an identity nc_matmul on the Tensor Engine, which writes PSUM",
    ]
    staging = _scratch_for(region, step)
    if not staging:
        lines.append(
            f"nisa.nc_transpose({_tile_slice(dst, step.dst_stage)}, "
            f"{_tile_slice(src, step.src_stage)})"
        )
        return lines
    (tile,) = staging
    lines.append(f"nisa.nc_transpose({_tile_slice(tile)}, {_tile_slice(src, step.src_stage)})")
    if tile.dtype == dst.dtype:
        lines.append(
            f"nisa.tensor_copy(dst={_tile_slice(dst, step.dst_stage)}, src={_tile_slice(tile)})"
        )
    else:
        lines.append(
            f"{_tile_slice(dst, step.dst_stage)} = nl.copy({_tile_slice(tile)}, "
            f"dtype={_nl(dst.dtype)})"
        )
    return lines


def _split_ref(ref: str) -> tuple[str, str]:
    match = re.fullmatch(r"(\w+)\[(\w+)\]", ref)
    return (match.group(1), match.group(2)) if match else (ref, "")


def _declare(buf: TileBuffer | Scratch, comment: str) -> list[str]:
    shape = f"({_const(buf.axes[0])}, {_const(buf.axes[1])})"
    allocation = f"nl.ndarray({shape}, dtype={_nl(buf.dtype)}, buffer=nl.{NL_BUFFER[buf.role]})"
    stages = getattr(buf, "stages", 1)
    if stages > 1:
        allocation = f"[{allocation} for _ in range(STAGES)]"
    return [f"# {comment}", f"{buf.name} = {allocation}"]


def _axis_setup(region: VectorRegion, axis: str, indent: str, index: str = "") -> list[str]:
    """The offset/extent bindings for one tile axis, given how the region covers it."""
    param, cover = region.axis_cover[axis]
    const = _const(axis)
    if cover == "whole":
        return [
            f"{indent}{axis}0 = 0",
            f"{indent}{_extent(axis)} = min({const}, {param})  # one tile covers all of {param}",
        ]
    return [
        f"{indent}{axis}0 = {index or cover} * {const}",
        f"{indent}{_extent(axis)} = min({const}, {param} - {axis}0)",
    ]


def emit(region: VectorRegion, target: NkiTarget) -> str:
    """Render the NKI source for a matched v0.2 vector region."""
    body: list[str] = []
    indent = "    "
    # Grid loops first, then any axis a single tile covers whole, then the region's own steps.
    for index in region.grid_order:
        axis = next(a for a, (_, cover) in region.axis_cover.items() if cover == index)
        param, _ = region.axis_cover[axis]
        body.append(
            f"{indent}for {index} in range(({param} + {_const(axis)} - 1) // {_const(axis)}):"
            f"  # grid.{index}"
        )
        indent += "    "
        body.extend(_axis_setup(region, axis, indent))
    for axis, (_, cover) in region.axis_cover.items():
        if cover == "whole":
            body.extend(_axis_setup(region, axis, indent))

    def walk(steps: Sequence, level: str) -> None:
        for step in steps:
            if isinstance(step, TileLoop):
                const = _const(step.axis)
                body.append(
                    f"{level}for {step.var} in range(({step.param} + {const} - 1) // {const}):"
                    f"  # {step.pointer}, trips = ceil_div({step.param}, tile.{step.axis})"
                )
                body.extend(_axis_setup(region, step.axis, level + "    ", step.var))
                walk(step.body, level + "    ")
                continue
            for line in _emit_step(step, region):
                body.append(f"{level}{line}")

    walk(region.body, indent)

    declarations: list[str] = []
    for name, buf in region.buffers.items():
        stages = f", {buf.stages} stage(s)" if buf.stages > 1 else ""
        declarations += _declare(
            buf, f"buffers.{name}: {buf.role} -> {buf.tier}{stages}, {buf.orientation}"
        )
    for scratch in region.scratch:
        declarations += _declare(scratch, f"realization scratch: {scratch.purpose}")

    out_name, out_dtype, out_shape = region.output
    params: list[str] = []
    for param in region.params:
        source = next(
            (
                (name, axis)
                for name, _, shape in region.inputs
                for axis, dim in enumerate(shape)
                if dim == param
            ),
            None,
        )
        expect(
            source is not None,
            "/params",
            f"parameter {param!r} is not an extent of any input tensor, so the kernel cannot bind "
            f"it",
        )
        assert source is not None
        params.append(f"    {param} = {source[0]}.shape[{source[1]}]")
    constants = ", ".join(f"B{axis.upper()}" for axis in TILE_AXES)
    values = ", ".join(str(extent) for extent in region.tile)
    scratch_note = "\n".join(
        _wrap(f"{s.name} {list(s.extents)} {s.dtype} in {s.role}, for {s.purpose}")
        for s in region.scratch
    ) or _wrap("none: every tile this region uses is declared in the PKIR")
    return _PY.substitute(
        kernel=region.kernel,
        template=region.template,
        target=target.name,
        signature=", ".join(name for name, _, _ in region.inputs),
        param_binds="\n".join(params),
        assume_checks=_assume_asserts(region.assume),
        out=out_name,
        out_shape=", ".join(out_shape),
        out_dtype=_nl(out_dtype),
        constants=constants,
        values=values,
        stages=region.stages,
        declarations="\n".join(f"    {line}" for line in declarations),
        body="\n".join(body),
        summary=_summary(region),
        realization="\n".join(_wrap(note) for note in _realization_notes(region)),
        scratch_note=scratch_note or "none: every tile this region uses is declared in the PKIR",
        footprint=textwrap.fill(
            "Footprint per region instance: "
            + ", ".join(f"{used} B of {role}" for role, used in sorted(region.footprint.items()))
            + f". A tile's axis 0 lands on the {target.partitions} SBUF partitions. Nothing in "
            "this file has run on silicon: `nki.simulate` is a CPU interpreter.",
            width=98,
        ),
    )


def _wrap(note: str) -> str:
    """One realization bullet, wrapped so the generated docstring stays readable."""
    return textwrap.fill(
        " ".join(note.split()), width=98, initial_indent="  * ", subsequent_indent="    "
    )


#: tile axis -> its index in `region.tile`.
TILE_INDEX = {axis: index for index, axis in enumerate(TILE_AXES)}


def region_meta(region: VectorRegion, device: DeviceSpec, target: NkiTarget) -> dict[str, Any]:
    """`lowered/GROUP.json` for a v0.2 vector region: what was realized, and what was not."""
    transcendental = getattr(device.capabilities, "transcendental", None)
    rows = region.tile[TILE_INDEX[region.rows_axis]]
    cols = region.tile[TILE_INDEX[region.free_axis]]
    operand = region.inputs[0][1]
    meta: dict[str, Any] = {
        "backend": "nki",
        "device": device.name,
        "nki_target": target.nki_target,
        "template": region.template,
        "kernel": region.kernel,
        "tile": list(region.tile),
        "stages": region.stages,
        "tiers": {name: buf.tier for name, buf in region.buffers.items()},
        "roles": {name: buf.role for name, buf in region.buffers.items()},
        "bytes": {
            device.tier_name_for(role): used for role, used in sorted(region.footprint.items())
        },
        "dtypes": {name: buf.dtype for name, buf in region.buffers.items()},
        # pkir-spec §6 cost hooks, for one tile of this region only. A vector region streams bytes
        # through lane-wise engines; it has no FLOP count a roofline would use, so none is invented.
        "bytes_per_tile": rows * cols * DTYPE_BYTES[operand],
        "slot_edges": region.slot_edges,
        "slot_edges_realized_by": "dataflow+compiler-semaphores",
        "assume": list(region.assume),
        "neff_shape": list(region.tile),
        "neff_inputs": [
            {"tensor": name, "shape": list(shape), "dtype": dtype}
            for name, shape, dtype in region.trace_inputs(None)
        ],
        "execution": "cpu-simulator",
        # The accuracy contract, and the honest statement of what was checked against it.
        "transcendental_max_rel_error": (
            None if transcendental is None else transcendental.max_rel_error
        ),
        "transcendental_bound_verified": False,
        "transcendental_bound_note": "nki.simulate evaluates exp/rsqrt in numpy, so a simulator "
        "run cannot measure the Scalar Engine's lookup tables; the declared bound is UNVERIFIED in "
        "devices/trn2.yaml and stays unverified here",
    }
    meta.update(region.notes)
    if region.workers is not None:
        meta["workers"] = region.workers
    return meta


def _summary(region: VectorRegion) -> str:
    inputs = ", ".join(
        f"{name}[{', '.join(shape)}] {dtype}" for name, dtype, shape in region.inputs
    )
    name, dtype, shape = region.output
    return f"{inputs} -> {name}[{', '.join(shape)}] {dtype}"


def _realization_notes(region: VectorRegion) -> list[str]:
    notes = [
        f"tile ({', '.join(str(e) for e in region.tile)}) over axes "
        f"{dict(region.axis_cover)}, partition axis tile.{region.rows_axis}",
        region.notes["dtype_rule"],
    ]
    if region.notes["transcendental_ops"]:
        notes.append(
            f"transcendental ops {region.notes['transcendental_ops']} are the Scalar Engine's "
            f"tables; their accuracy is NOT measured here (nki.simulate evaluates them in numpy)"
        )
    for pointer, how in region.notes["div_realization"].items():
        notes.append(f"{pointer} realizes `op: div` as: {how} -- no Trainium engine divides")
    if region.notes["declared_stride"]:
        notes.append(
            f"declared stride padding {region.notes['declared_stride']} is NOT reproduced: SBUF is "
            f"partition-addressed and has no bank-conflict rule"
        )
    notes.append(
        "slot edges are the generated dataflow, which the Neuron compiler orders with semaphores"
    )
    return notes


def _assume_asserts(assume: Sequence[str]) -> str:
    """`assume` predicates as trace-time asserts (pkir-spec §8's host-side checks)."""
    if not assume:
        return "    # the region declares no `assume` predicates"
    return "\n".join(
        f'    assert {predicate}, "assume violated: {predicate.replace(chr(34), chr(39))}"'
        for predicate in assume
    )


_PY = Template('''"""PKIR kernel `$kernel` lowered for $target by nomad.lowering.nki.$template.

Do not edit: change the PKIR document and lower again.

Region: $summary.

Realization of the declared semantics (pkir-spec §8, portability contract §9):
$realization

Tiles the realization needs beyond the declared buffers:
$scratch_note

$footprint
"""

import nki
import nki.isa as nisa
import nki.language as nl

$constants = $values  # tile.m, tile.n, tile.k
STAGES = $stages  # max buffers.*.stages


@nki.jit
def $kernel($signature):
$param_binds
$assume_checks
    $out = nl.ndarray(($out_shape), dtype=$out_dtype, buffer=nl.shared_hbm)

$declarations

$body
    return $out
''')
