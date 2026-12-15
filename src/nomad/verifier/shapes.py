"""Shape instantiation for the shape-dependent G2 checks, and honest reporting of its gaps.

`V-OOB` on a *tensor* extent, `V-DEADLOCK`'s slot-credit arithmetic and `V-EQUIV`'s symbolic
interpretation all need a concrete binding of the region's `params` before they can say anything:
trip counts and tensor extents are symbolic until one is chosen. This module builds those bindings
from the region's own `assume` predicates, and -- the part that matters more than the search --
says when it could not build one, so a check that never ran is not mistaken for a check that
passed.

The rule a witness search has to respect is that an `assume` equality is the region's own statement
of the only extent its caller may legally pass. Probing a fixed ladder and discarding whatever
contradicts the pin leaves a pinned region with an *empty* witness set, and an empty witness set
makes every shape-dependent check silently vacuous: `examples/norm_qkv.pkir.yaml` pins
`K == 1024`, matched no ladder value, and came back clean from a verifier that had not looked at
it. `_pins` reads the pin instead, and `ShapeCoverage` carries the fact when even that finds
nothing.
"""

from __future__ import annotations

import ast
import itertools
from dataclasses import dataclass
from typing import Any

from nomad.pkir.expr import ExprError, eval_expr, parse_expr, try_eval
from nomad.pkir.models import PkirDoc

_MAX_WITNESSES = 32
_MAX_WITNESS_TRIES = 2048


def tile_env(doc: PkirDoc) -> dict[str, int | float]:
    """The region's tile sizes, as the environment every PKIR expression is read in."""

    return {"tile.m": doc.tile.m, "tile.n": doc.tile.n, "tile.k": doc.tile.k}


def _conjuncts(node: ast.AST):
    """Walk a predicate's top-level ``&&`` chain, so ``A && B`` yields ``A`` and ``B``."""
    if isinstance(node, ast.Expression):
        yield from _conjuncts(node.body)
    elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        for value in node.values:
            yield from _conjuncts(value)
    else:
        yield node


def _assume_trees(doc: PkirDoc) -> list[ast.Expression]:
    trees: list[ast.Expression] = []
    for predicate in doc.assume:
        try:
            trees.append(parse_expr(str(predicate)))
        except ExprError:
            continue  # an unparsable assumption is G1's S-SLICE; say nothing about it here
    return trees


def pins_from_assume(
    doc: PkirDoc, params: set[str], tile: dict[str, int | float]
) -> dict[str, int]:
    """Params an `assume` equality pins to one value, e.g. ``K == 1024`` -> ``{"K": 1024}``.

    A pin is the region's own statement of the only extent its caller may pass, so it is the only
    honest witness for that param: probing a ladder and discarding everything that does not fit
    leaves the shape-dependent checks with nothing to instantiate.
    """
    pins: dict[str, int] = {}
    for tree in _assume_trees(doc):
        for node in _conjuncts(tree):
            if not isinstance(node, ast.Compare) or len(node.ops) != 1:
                continue
            if not isinstance(node.ops[0], ast.Eq):
                continue
            for name_node, value_node in (
                (node.left, node.comparators[0]),
                (node.comparators[0], node.left),
            ):
                if not isinstance(name_node, ast.Name) or name_node.id not in params:
                    continue
                value = try_eval(ast.unparse(value_node), dict(tile))
                if value is None or int(value) != value or int(value) <= 0:
                    continue  # a pin we cannot evaluate, or one no extent can take
                pins.setdefault(name_node.id, int(value))
    return pins


def assume_literals(doc: PkirDoc) -> tuple[int, ...]:
    """Positive integer literals the region's own `assume` names, smallest first.

    These are the extents a predicate like ``N <= 128`` is written *about*, so they are where a
    satisfying shape lives when the tile ladder misses the admissible range entirely.
    """
    found: set[int] = set()
    for tree in _assume_trees(doc):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or isinstance(node.value, bool):
                continue
            if isinstance(node.value, int) and node.value > 0:
                found.add(int(node.value))
    return tuple(sorted(found))


def interior_candidates(doc: PkirDoc) -> tuple[int, ...]:
    """`assume`'s literals *and* values strictly inside them, smallest first.

    The literal alone is a **boundary** witness, and for a bound written against the tile width --
    ``assume: ["N <= 128"]`` on a 128-wide tile -- the boundary is the one value at which the axis
    exactly fills the tile. At exactly that value no slice overhangs on that axis and no padded lane
    exists, so a generator that probes only the literal probes the single shape where a ragged-edge
    defect *cannot* appear. That is the same false-clean shape as the pin that used to hide the
    `Gs.free` deadlock, arrived at from the other direction, and it would silently weaken the
    pad-neutrality check: the interesting witness for a reduced axis is strictly below the tile.

    So each literal contributes itself, one short of itself, and half of itself. The boundary is
    kept because a region may only be legal there; the interior values are what make the overhang
    visible. Any of them that `assume` in fact forbids is dropped by `satisfies`.
    """

    found: set[int] = set()
    for literal in assume_literals(doc):
        found.add(literal)
        for inside in (literal - 1, literal // 2):
            if inside > 0:
                found.add(inside)
    return tuple(sorted(found))


def satisfies(doc: PkirDoc, env: dict[str, int | float]) -> bool:
    for predicate in doc.assume:
        try:
            if not eval_expr(str(predicate), env):
                return False
        except (ExprError, ZeroDivisionError):
            # An assumption we cannot evaluate may well exclude this shape: drop the witness
            # rather than risk blaming a region for a shape its caller never passes.
            return False
    return True


def _search(
    doc: PkirDoc,
    params: list[str],
    grids: list[tuple[int, ...]],
    tile: dict[str, int | float],
) -> list[dict[str, int]]:
    out: list[dict[str, int]] = []
    for tries, values in enumerate(itertools.product(*grids)):
        if len(out) >= _MAX_WITNESSES or tries >= _MAX_WITNESS_TRIES:
            break
        witness = dict(zip(params, values, strict=True))
        if satisfies(doc, {**tile, **witness}):
            out.append(witness)
    return out


@dataclass(frozen=True)
class ShapeCoverage:
    """Whether G2's *shape-dependent* checks could be instantiated for a region.

    `V-OOB` on a tensor extent and `V-DEADLOCK`'s slot-credit arithmetic both need a concrete
    `params` binding before they can say anything, so when `witnesses` is empty neither check runs
    and the region comes back with no diagnostics **because nothing was decided**, not because it is
    safe. That is a false clean, and the one failure this gate must not have, so the fact is
    returned here rather than left to look like a pass. `reason` is the sentence a report should
    carry when `instantiated` is false.
    """

    witnesses: tuple[dict[str, int], ...]
    params: tuple[str, ...]
    pinned: dict[str, int]
    widened: bool
    reason: str | None

    @property
    def instantiated(self) -> bool:
        """True when at least one admissible shape was found (vacuously so for a fixed region)."""

        return bool(self.witnesses)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "instantiated": self.instantiated,
            "witnesses": len(self.witnesses),
            "params": list(self.params),
            "pinned": dict(self.pinned),
            "widened": self.widened,
            "checks": ["V-OOB (tensor extents)", "V-DEADLOCK (slot credits)"],
        }
        if self.reason is not None:
            out["unchecked"] = self.reason
        return out


def shape_coverage(doc: PkirDoc) -> ShapeCoverage:
    """Shape instantiations for `params` that satisfy every `assume` predicate, and whether any.

    Trip counts and tensor extents are symbolic in `params`, so bounding a loop requires a concrete
    shape. Witnesses are built in two steps, widening only when the first step finds nothing, so a
    region whose ladder already works keeps exactly the witness set it had:

    1. every param an `assume` equality **pins** takes that value (`K == 1024` -> `K = 1024`); the
       rest take a ladder two tiles wide (never sub-tile, so a region is not blamed for shapes
       smaller than its own tile) covering the three divisibility cases the ragged-tile obligation
       turns on: exactly tile aligned, element aligned but tile ragged, and fully ragged.
    2. when step 1 yields no admissible shape at all, the free params additionally take the bounds
       the region's own `assume` names **and values strictly inside them**
       (`interior_candidates`). A region bounded *below* its tile (`assume: ["N <= 128"]` on a
       128-wide tile) has no two-tile shape at all, and the ladder alone would leave every
       shape-dependent check uninstantiated and silent. Probing only the literal is barely better:
       at `N = 128` the axis exactly fills the tile, which is the one shape where no lane of it is
       ever padded, so a bound-only generator reports clean on precisely the defect it was widened
       to find.

    An empty result is reported, not swallowed: see `ShapeCoverage`.
    """
    tile = tile_env(doc)
    base = 2 * max(int(value) for value in tile.values())
    ladder = (base, base + 8, base + 1)
    params = [name for name in doc.params if isinstance(name, str)]
    if not params:
        return ShapeCoverage(
            witnesses=({},), params=(), pinned={}, widened=False, reason=None
        )  # a region with no symbolic extent is already concrete
    pinned = pins_from_assume(doc, set(params), tile)
    grids = [(pinned[name],) if name in pinned else ladder for name in params]
    found = _search(doc, params, grids, tile)
    widened = False
    if not found:
        widened = True
        extra = tuple(value for value in interior_candidates(doc) if value not in ladder)
        grids = [(pinned[name],) if name in pinned else ladder + extra for name in params]
        found = _search(doc, params, grids, tile)
    reason = None
    if not found:
        reason = (
            f"no shape satisfying assume {list(doc.assume)} was constructed from the tile ladder "
            f"{list(ladder)} or the bounds {list(interior_candidates(doc))}, so the tensor-extent "
            f"half of V-OOB and the slot-credit half of V-DEADLOCK did not run for this region"
        )
    return ShapeCoverage(
        witnesses=tuple(found),
        params=tuple(params),
        pinned=pinned,
        widened=widened,
        reason=reason,
    )
