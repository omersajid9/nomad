"""G2 symbolic equivalence (`V-EQUIV`): does the region compute its group's reference?

Sound reporting, bounded completeness -- and here the bound is on the *shape*, not on the
arithmetic. The check instantiates the region at one small admissible shape, interprets its body
**exactly** -- every buffer element holds a symbolic expression over symbolic input-tensor
elements, never a float -- evaluates the group's reference symbolically over the same inputs, and
compares the two as canonicalized expressions. A disagreement is reported as `V-EQUIV` at the step
that wrote the first differing output element, with both expressions.

**What a report means, and what it does not.** When `V-EQUIV` fires, the region computes a
different function from its reference *at the shape that was probed*. Agreement is the weaker
statement: it is a decision for that one shape and is **not a proof for every shape**, in the same
way `V-OOB`'s shape witnesses are a bug finder over parametric extents rather than a proof. Nothing
here replaces G4: a region that agrees symbolically can still fail a differential test on
precision, overflow, or anything else that lives in the floating-point realization rather than in
the function the document denotes.

**Why this is not a difftest moved earlier.** There is no tolerance and no float anywhere in the
decision. Coefficients are `fractions.Fraction`, every sum is canonicalized as a multiset of
products, and two expressions are equal exactly when their canonical forms are identical. That is
also what keeps the check from rejecting valid realizations: portability-contract §8 lets a
realization reassociate a sum, put `eps` inside the `rsqrt`, or fuse two declared `elementwise`
multiplies into one product, and a multiset-of-products canonical form is invariant under all
three. `(a+b)+c` and `a+(b+c)` are the *same* expression here, by construction.

**dtype is not modelled.** `cast: f16`, a buffer's declared `dtype` and the reference's final
rounding are all treated as the identity, so both sides are compared as exact real arithmetic. That
is deliberate: `reference.block.group_norm_gemm` keeps the normalized activation in fp32 precisely
because a fused region never materializes it, and holding the region to the oracle's rounding --
or the oracle to the region's -- would reject a correct kernel. Rounding is G4's to judge, and
`difftest.groups.GROUP_ATOL` is where its budget is derived.

**Transcendentals are uninterpreted and injective.** `exp`, `rsqrt` and a reciprocal by a
non-constant are opaque applications: `rsqrt(X)` equals `rsqrt(Y)` exactly when `X` and `Y` are
equal expressions. Both functions really are injective, so *differing arguments give differing
values* and the real bug class -- `rsqrt(mean + eps)` against `rsqrt(mean) + eps` -- is decided
rather than guessed. What uninterpreted comparison cannot settle is an identity that mixes a
transcendental with the polynomial part (`rsqrt(Q)*rsqrt(Q) = 1/Q`, `exp(a)*exp(b) = exp(a+b)`), so
a product term carrying **more than one** opaque factor is reported as outside the class and
**skipped**, never reported as a difference. `Algebra.opaque_degree` counts every non-element
atom, so a `max` counts here too -- it is declined in its own right above, and this check runs
first, which is why its message names all three kinds. Where both expressions are opaque-free --
every
`linear` region -- a difference is exact polynomial disequality over the rationals and carries no
caveat at all.

**The report names the repair, not only the symptom.** Deciding earlier is only an improvement if
the diagnostic is still actionable: this check pre-empts a G3 `L-TEMPLATE` that ended by naming its
own edit, and trading that for a stricter but blinder message would be a bad trade. So `Algebra.
repair` reads four residual *shapes* back into the edit that produces them -- a transcendental
argument off by a rational factor (a sum never divided by its extent, and when a probed parameter
*is* that factor the extent has a name), two arguments apart by a constant alone (`eps` outside the
`rsqrt`), an element that is a rational multiple of the reference (a factor dropped outright), and
a residual that is exactly some of the reference's own products with their signs flipped (a trip or
tile of the contracted axis never accumulated). Each is an equality over canonical expressions, so
a clause is appended only when it is *provably* the residual's shape; any other residual gets no
clause rather than a plausible-sounding one. The symbolic residual stays in the message as the
evidence, shortened by `_fit` until the repair fits beside it, and `Algebra.render`'s `(n terms)`
marker keeps a shortened residual honest about how much it elided.

**Pad neutrality, which needs no reference.** `V-EQUIV` reports a second, narrower fact that is
decided without comparing anything to a group reference: *a valid output element must not depend on
a source position the caller never supplied.* Or, in the form the CUDA-BLOCK track arrived at from
measurement rather than from symbols --

    `pad: zero` is safe exactly when the padded lane is never read by a reduction that a valid
    element depends on.

-- which is the same rule, and this module is its decision procedure. `pad: zero` is sound exactly
while the padded lane is **still zero where it is additively accumulated** -- reducing `0` into a
sum adds nothing and
multiplying by it contributes nothing, which is why padding a ragged contracted axis is correct and
common. It stops being sound the moment a function with `f(0) != 0` comes between the pad and the
sum: `exp(0 - m)` is a large term, and a padded key carrying it into a softmax denominator corrupts
every query row, including the rows a store's `mask: true` keeps -- no store mask can undo a
contamination that arrives *along* the reduction axis rather than beside it. That is a real defect
found in `examples/sdpa.pkir.yaml` by a G4 difftest at a ragged shape, which G1 and G2 both passed.

This is why it matters: it needs no reference, so it reaches **attention**, the class equivalence
proper declines. Provenance is tracked as a property of the region's own index maps -- which lanes
are the image of an absent position -- and two rules keep the report sound rather than suggestive:

* only **additive** mixing is checked. A row `max` over padded zeros is contaminated in the same
  sense, but softmax is invariant to the constant it subtracts, so reporting it would be a false
  positive. (Same conclusion as `_compare`'s, by a different route: `max` is not injective.)
* contamination is **propagated to the output** and reported only if it is still reachable there,
  so a region that cancels it downstream is not accused of anything.

A `mask`, or a predicate that already excludes the edge, *launders* a padded lane: the document
chose that lane's value, so it is no longer the image of anything. That is how a region excuses a
ragged edge, and recognizing it is what makes the check verify the `sdpa` fix instead of nagging
about it. `EquivalenceResult.pad_neutral` records the shape at which neutrality was shown, and is
`None` when the instance never read outside an extent -- never-padded is not known-sound.

The rule also decides a question about documents that do *not* pad. Adding `pad: zero` to the
loading copy of `examples/softmax.pkir.yaml` or `softmax_col.pkir.yaml` -- which would silence their
`V-OOB`, and which those documents' own headers refuse -- is reported here, at the denominator sum,
because `pad` is one flag per `copy` rather than one per axis: licensing the ragged *strided* axis,
where zero is neutral because no valid row's reduction sees it, also licenses the ragged *reduced*
axis, where it is the `sdpa` key-edge defect exactly. So the pad those regions are missing is not a
pad they should have, and this check says so rather than only the `V-OOB` that asked for it.

Covered today:

* **patterns** `("linear",)`, `("rmsnorm",)` and `("rmsnorm", "linear")`, i.e. the tiled GEMM, the
  two-pass RMSNorm and the fused RMSNorm -> GEMM. The symbolic reference is the composition of its
  ops' references (agent-contract §3), matching `reference.block.group_linear`,
  `reference.block.rmsnorm` and `reference.block.group_norm_gemm`.
* **step kinds** `fill`, `for`, `copy` (including `pad: zero`, `mask: true` and `cast`), `matmul`
  (including `transpose_b`), `reduce`, `broadcast`, `elementwise`, `layout` (`transpose`),
  `rescale` and `mask`.

Skipped -- and a skip is never a pass (agent-contract §7):

* **equivalence** for any pattern containing `sdpa` or `softmax`. A softmax region subtracts the row
  maximum before the `exp`, which is *mathematically* invariant and *symbolically* not: with `exp`
  uninterpreted, `exp(s - m)` and `exp(s)` are different expressions, so both a region that
  subtracts the maximum and one that does not would be reported against the other spelling of the
  reference. Rather than pick a spelling and reject the other, equivalence declines them outright --
  their *pad neutrality* is still decided, which is the paragraph above.
* any output element built from a `max`. `max` is commutative and idempotent, which the canonical
  form handles, but it is *not* injective: `max(a, a + 1)` and `a + 1` are one function and two
  expressions, so an inequality carrying one is not yet a difference. `exp` and `rsqrt` are
  injective and are therefore decided.
* a contamination that reaches an output only through a row `max`, and one that is not additive at
  all -- `-inf` summed rather than exponentiated, for instance. Both are *incompleteness*, stated
  rather than papered over: the first is the shift-invariance rule above, the second is a use of
  `-.inf` no document here makes.
* `layout` of kind `split`/`merge`, a `+inf` or `nan` anywhere, an infinity that is multiplied or
  that cancels to `inf - inf`, a `rsqrt` or reciprocal of one,
  a read of an uninitialized buffer element, a read outside an extent that no `pad: zero` excuses,
  a store outside an extent that no `mask: true` excuses, a step whose source and destination are
  *overlapping* rectangles of one buffer (the result depends on the element order), two blocks
  writing one output element differently, a plan that declares a `rewrite` (the host-side transform
  is not modelled), a region whose boundary tensors are not the group's, and any instance too large
  for the exact-algebra budget.

Cost, for a gate that runs per region: the tiled GEMM decides in ~0.04 s and the fused
RMSNorm -> GEMM (whose `assume` pins `K == 1024`, so 32 trips must actually be interpreted) in
~1.4 s. A whole-region attention body costs ~1.5-3 s for its pad check, and reports a contamination
in ~0.1 s, because the first contaminated output element ends the run. An instance the budgets
decline costs the budget, which is why `MAX_REFERENCE_TERMS` is checked from the declared extents
before anything is built. A region with no live padding pays nothing at all for the provenance
tracking: `_Interpreter._tracking` stays false until a `pad: zero` read actually leaves an extent,
and every flag operation is a no-op until it does.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from nomad.diagnostics import MAX_MESSAGE, Diagnostic
from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.graph.static import group_inputs, group_kinds, group_outputs
from nomad.pkir.expr import ExprError, eval_expr, parse_slice
from nomad.pkir.models import AXIS_INDEX, STEP_KINDS, PkirDoc, step_kind
from nomad.verifier.shapes import pins_from_assume, satisfies, shape_coverage, tile_env
from nomad.yaml_lines import LineMap, loc_line, loc_pointer

#: RMSNorm epsilon when neither the graph op nor the caller declares one. Mirrors
#: `reference.block.DEFAULT_EPS`, kept local so G2 does not import torch;
#: `tests/unit/test_verifier_equiv.py` asserts the two agree.
DEFAULT_EPS = 1e-6

#: Group op-kind tuples this check decides. Anything else skips (see the module docstring).
COVERED_PATTERNS: frozenset[tuple[str, ...]] = frozenset(
    {("linear",), ("rmsnorm",), ("rmsnorm", "linear")}
)

#: Exact-algebra operations one region instance may spend before it is declared too large.
MAX_ALGEBRA_OPS = 4_000_000
#: Element visits (reads, writes, index pairings) one region instance may spend.
MAX_ELEMENT_VISITS = 4_000_000
#: Terms one canonical expression may carry. A region whose output is a wider polynomial than this
#: is not something a located diagnostic could explain anyway.
MAX_TERMS = 200_000
#: Trips a single `for` may take, and blocks a grid may have, before the instance is declined.
MAX_TRIPS = 4096
MAX_BLOCKS = 256
#: Product terms the *reference* may carry, checked from the declared extents before anything is
#: built. The reference's volume is exactly `rows * cols * depth`, so this declines an oversized
#: instance in constant time instead of letting it burn the algebra budget first -- which matters
#: because a declined instance is on the path of every region that falls through to the next one.
MAX_REFERENCE_TERMS = 500_000
#: Characters of each expression a `V-EQUIV` message carries.
MAX_EXPR_CHARS = 90

#: Outer extents tried for a param that is neither pinned nor contracted, smallest first. `3` is
#: deliberately ragged against every tile this repo declares, so `pad: zero` and `mask: true` are
#: exercised rather than stepped around.
_OUTER_CANDIDATES = (3, 8)

_ONE = Fraction(1)
_ZERO = Fraction(0)

#: A canonical expression: a sum of `(sorted atom ids, non-zero rational coefficient)` terms,
#: itself sorted, so equality is `==` and the form is invariant under reassociation and
#: recommutation of both the sum and the products.
Factors = tuple[int, ...]
Term = tuple[Factors, Fraction]
Expr = tuple[Term, ...]

ZERO_EXPR: Expr = ()


class Skip(Exception):
    """This region, or this instance of it, is outside the class the check decides."""


class Mismatch(Exception):
    """The region provably computes something else. Carries the located explanation.

    `repair` is the edit that closes the gap when the difference names one (`Algebra.repair`). It
    is carried separately as well as appended to `message`, because `Diagnostic.message` is bounded
    at 300 characters and the repair must survive a truncation of the evidence.
    """

    def __init__(
        self,
        message: str,
        path: tuple[Any, ...],
        where: dict[str, Any],
        repair: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.path = path
        self.where = where
        self.repair = repair


# --------------------------------------------------------------------------------------------
# Exact algebra: rationals over opaque atoms, canonicalized as a multiset of products.
# --------------------------------------------------------------------------------------------


class Algebra:
    """Canonicalizing exact arithmetic over input elements and opaque applications.

    Atoms are interned to small integers so a product is a sorted tuple of ints and an expression
    hashes and compares in one step, however deep the application nesting goes.
    """

    __slots__ = ("_ids", "_neg_inf", "_payloads", "algebra_ops", "element_visits")

    def __init__(self) -> None:
        self._ids: dict[Any, int] = {}
        self._payloads: list[tuple[Any, ...]] = []
        #: Interned first, so `-inf` is always atom 0 and `_infinite` tests one tuple.
        self._neg_inf: Factors = (self._atom(("-inf",)),)
        self.algebra_ops = 0
        self.element_visits = 0

    # -- budget ------------------------------------------------------------------------------

    def spend(self, cost: int) -> None:
        self.algebra_ops += cost
        if self.algebra_ops > MAX_ALGEBRA_OPS:
            raise Skip(
                f"the instance needs more than {MAX_ALGEBRA_OPS} exact-algebra operations to "
                f"interpret"
            )

    def visit(self, cost: int = 1) -> None:
        self.element_visits += cost
        if self.element_visits > MAX_ELEMENT_VISITS:
            raise Skip(f"the instance touches more than {MAX_ELEMENT_VISITS} tile elements")

    # -- construction ------------------------------------------------------------------------

    def _atom(self, payload: tuple[Any, ...]) -> int:
        found = self._ids.get(payload)
        if found is None:
            found = len(self._payloads)
            self._ids[payload] = found
            self._payloads.append(payload)
        return found

    def element(self, tensor: str, index: tuple[int, ...]) -> Expr:
        """One element of a symbolic input tensor."""

        return (((self._atom(("elem", tensor, index)),), _ONE),)

    def const(self, value: Fraction | int | float) -> Expr:
        frac = value if isinstance(value, Fraction) else Fraction(value)
        return (((), frac),) if frac else ZERO_EXPR

    def as_const(self, expr: Expr) -> Fraction | None:
        if not expr:
            return _ZERO
        if len(expr) == 1 and not expr[0][0]:
            return expr[0][1]
        return None

    def minus_infinity(self) -> Expr:
        """`-inf`, as an atom rather than a `Fraction`.

        An online softmax cannot be interpreted without it: both `examples/sdpa*.pkir.yaml` open by
        filling the running row max with `-.inf`, and the `mask` that excludes a ragged key edge
        writes the same value. The two IEEE facts this check relies on are both exact, not
        approximations -- `max(-inf, x) = x` and `exp(-inf + finite) = 0` -- and they are applied in
        `maximum` and `apply` respectively. Everything else about an infinity is declined: a
        cancellation to `inf - inf` raises, and so does a `rsqrt` or a reciprocal of one.
        """

        return ((self._neg_inf, _ONE),)

    def _infinite(self, expr: Expr) -> Fraction:
        """The coefficient `-inf` carries in `expr`, which is `0` for every finite expression.

        Constant time, not a scan: `-inf` is interned first, so its factors tuple is `(0,)`, which
        a sorted canonical form can only place at index 0 or 1 (behind the bare constant `()`).
        `mul` keeps that invariant by declining to build any product that carries the atom.
        """

        for factors, coeff in expr[:2]:
            if factors == self._neg_inf:
                return coeff
        return _ZERO

    # -- operations --------------------------------------------------------------------------

    def add(self, left: Expr, right: Expr) -> Expr:
        if not left:
            return right
        if not right:
            return left
        self.spend(len(left) + len(right))
        merged: dict[Factors, Fraction] = dict(left)
        for factors, coeff in right:
            total = merged.get(factors, _ZERO) + coeff
            if total:
                merged[factors] = total
            else:
                merged.pop(factors, None)
                # An infinity that cancels is `inf - inf`, which is NaN in IEEE and not the 0 this
                # algebra would otherwise report. The online softmax reaches it honestly -- on the
                # first trip `m_prev - m_new` is `-inf - -inf` when every key of the tile is masked
                # -- so it has to be declined rather than quietly simplified.
                if factors == self._neg_inf:
                    raise Skip("an infinity cancels (`inf - inf`), which has no exact value")
        return self._pack(merged)

    def total(self, parts: Iterable[Expr]) -> Expr:
        """Sum many expressions in one pass.

        Folding `add` over a long sum costs its length *squared*, which is the whole cost of a
        K = 1024 dot product; merging once is linear. It is also the operation the canonical form
        exists for: a sum is a multiset of products, so accumulation order cannot be observed.
        """

        merged: dict[Factors, Fraction] = {}
        spent = 0
        for part in parts:
            spent += len(part)
            for factors, coeff in part:
                running = merged.get(factors, _ZERO) + coeff
                if running:
                    merged[factors] = running
                else:
                    merged.pop(factors, None)
                    if factors == self._neg_inf:  # `inf - inf`; see `add`
                        raise Skip("an infinity cancels (`inf - inf`), which has no exact value")
        self.spend(spent)
        return self._pack(merged)

    def neg(self, expr: Expr) -> Expr:
        return tuple((factors, -coeff) for factors, coeff in expr)

    def sub(self, left: Expr, right: Expr) -> Expr:
        return self.add(left, self.neg(right))

    def mul(self, left: Expr, right: Expr) -> Expr:
        if not left or not right:
            return ZERO_EXPR
        if self._infinite(left) or self._infinite(right):
            # `-inf * x` is `+-inf` for finite non-zero `x`, `NaN` for `x = 0` and `+inf` for
            # another infinity. None of those is a product this algebra can carry, so the one
            # invariant it keeps instead is that `-inf` only ever appears as a bare term -- which
            # is what makes `_infinite` a constant-time test on a sorted canonical form.
            raise Skip("an infinity is multiplied, which has no exact product here")
        self.spend(len(left) * len(right))
        merged: dict[Factors, Fraction] = {}
        for lf, lc in left:
            for rf, rc in right:
                factors = tuple(sorted(lf + rf))
                total = merged.get(factors, _ZERO) + lc * rc
                if total:
                    merged[factors] = total
                else:
                    merged.pop(factors, None)
        return self._pack(merged)

    def divide(self, left: Expr, right: Expr) -> Expr:
        constant = self.as_const(right)
        if constant is not None:
            if not constant:
                raise Skip("the region divides by a literal zero")
            return self.mul(left, self.const(_ONE / constant))
        return self.mul(left, self.apply("recip", right))

    def apply(self, name: str, argument: Expr) -> Expr:
        """An opaque, injective unary application: equal arguments and nothing else are equal."""

        infinite = self._infinite(argument)
        if infinite:
            # `exp(-inf + finite) = 0`, exactly, in IEEE and in the limit. This is the *only*
            # interpreted fact about `exp` in this module, and it is what lets a `mask` excluding a
            # ragged key edge with `-.inf` be recognized as excluding it: the masked lane
            # contributes exactly nothing to the softmax denominator. A positive coefficient is
            # `-inf`; a negative one is `+inf`, where `exp` overflows rather than vanishing.
            if name == "exp" and infinite > 0:
                return ZERO_EXPR
            raise Skip(f"`{name}` is applied to an infinity, which has no exact value here")
        return (((self._atom((name, argument)),), _ONE),)

    def maximum(self, left: Expr, right: Expr) -> Expr:
        # `max(-inf, x) = x` for every real `x`: an online softmax's running row max starts at
        # `-.inf` precisely so the first tile replaces it, and carrying the `max` instead would
        # make every later expression unreadable and every later comparison undecidable.
        if self._infinite(left) == _ONE and len(left) == 1:
            return right
        if self._infinite(right) == _ONE and len(right) == 1:
            return left
        lc, rc = self.as_const(left), self.as_const(right)
        if lc is not None and rc is not None:
            return self.const(max(lc, rc))
        if self._infinite(left) or self._infinite(right):
            raise Skip("a `max` mixes an infinity into a finite expression")
        operands = self._max_operands(left) | self._max_operands(right)
        if len(operands) == 1:
            return next(iter(operands))
        return (((self._atom(("max", frozenset(operands))),), _ONE),)

    def _max_operands(self, expr: Expr) -> set[Expr]:
        if len(expr) == 1 and expr[0][1] == _ONE and len(expr[0][0]) == 1:
            payload = self._payloads[expr[0][0][0]]
            if payload[0] == "max":
                return set(payload[1])
        return {expr}

    def _pack(self, merged: dict[Factors, Fraction]) -> Expr:
        if len(merged) > MAX_TERMS:
            raise Skip(f"an expression grew past {MAX_TERMS} terms")
        return tuple(sorted(merged.items()))

    # -- inspection --------------------------------------------------------------------------

    def opaque_degree(self, expr: Expr) -> int:
        """The most opaque factors any one product term of `expr` carries.

        `0` means the expression is a plain rational polynomial in the input elements, where a
        disagreement is exact polynomial disequality. `1` is still decided, because `exp`, `rsqrt`
        and reciprocal are injective. `2` or more admits identities this algebra does not know.
        """

        worst = 0
        for factors, _ in expr:
            opaque = sum(1 for atom in factors if self._payloads[atom][0] != "elem")
            worst = max(worst, opaque)
        return worst

    def has_max(self, expr: Expr) -> bool:
        """Whether `expr` carries a `max`, which is commutative and idempotent but *not* injective.

        `exp` and `rsqrt` are injective, so unequal arguments are unequal values and a difference
        involving them is decided. `max` is not: `max(a, a + 1)` and `a + 1` are the same function
        and different expressions, so a difference carrying one is declined rather than reported.
        """

        return any(self._payloads[atom][0] == "max" for factors, _ in expr for atom in factors)

    def render(self, expr: Expr, limit: int = MAX_EXPR_CHARS) -> str:
        """A readable prefix of `expr`, with the term count when it is cut short.

        Factors are ordered by their *rendered* name rather than by interning order, so two
        expressions that differ only deep inside a transcendental argument do not read as if they
        differed in the order of a product -- which is exactly the complaint this check must never
        appear to be making.
        """

        if not expr:
            return "0"
        parts: list[str] = []
        for factors, coeff in expr:
            names = sorted(self._render_atom(atom, 1) for atom in factors)
            pieces = ([] if coeff == _ONE and factors else [self._number(coeff)]) + names
            parts.append("*".join(pieces))
            if sum(len(part) + 3 for part in parts) > limit:
                break
        text = " + ".join(parts)
        if len(text) > limit:
            text = text[: max(0, limit - 3)] + "..."
        if len(parts) < len(expr):
            text = f"{text} ({len(expr)} terms)"
        return text

    def _render_atom(self, atom: int, depth: int) -> str:
        payload = self._payloads[atom]
        if payload[0] == "elem":
            return f"{payload[1]}[{','.join(str(part) for part in payload[2])}]"
        if payload[0] == "-inf":
            return "-inf"
        if payload[0] == "max":
            return f"max({len(payload[1])} operands)"
        inner = "..." if depth > 1 else self.render(payload[1], 36)
        return f"{payload[0]}({inner})"

    def difference(self, left: Expr, right: Expr, limit: int = 110) -> str:
        """Why two expressions differ, drilling into a transcendental argument when that is why.

        Rendering both sides is not enough when the whole difference sits inside a `rsqrt`: the
        two spellings then look identical once truncated. When the difference is carried by one
        opaque application per side, under the same function, this reports how far apart their
        *arguments* are, which is the fact a reader needs.
        """

        delta = self.sub(left, right)
        pair = self._opaque_pair(delta, left)
        if pair is not None:
            name, mine, theirs = pair
            return (
                f"the argument of {name} differs: the region's exceeds the reference's by "
                f"{self.render(self.sub(mine, theirs), limit)}"
            )
        return f"they differ by {self.render(delta, limit)}"

    def _opaque_pair(self, delta: Expr, left: Expr) -> tuple[str, Expr, Expr] | None:
        """`(function, region argument, reference argument)` when that is the whole difference."""

        opaque = {
            atom
            for factors, _ in delta
            for atom in factors
            if self._payloads[atom][0] not in ("elem", "max", "-inf")
        }
        if len(opaque) != 2:
            return None
        mine = {atom for factors, _ in left for atom in factors} & opaque
        if len(mine) != 1:
            return None
        ours = next(iter(mine))
        theirs = next(iter(opaque - mine))
        if self._payloads[ours][0] != self._payloads[theirs][0]:
            return None
        return self._payloads[ours][0], self._payloads[ours][1], self._payloads[theirs][1]

    # -- the repair ---------------------------------------------------------------------------

    def repair(self, got: Expr, want: Expr, instance: Mapping[str, int]) -> str | None:
        """The edit that closes the gap, when the *shape* of the residual names one.

        A residual is evidence, not an instruction. `L-TEMPLATE` -- the G3 diagnostic that used to
        answer the unpinned RMSNorm divisor one gate later -- ended by naming its own repair, and a
        stricter diagnostic that is harder to act on is a bad trade. So four residual shapes are
        read back into the edit that produces them, and nothing else claims one:

        * the whole difference sits inside one transcendental argument, and that argument is a
          rational multiple of the reference's apart from its constant term (the `eps`). A sum that
          is `n` times the reference's mean is a sum that was never divided by `n` -- and when some
          parameter of the probed instance *is* `n`, the extent to divide by has a name.
        * the two transcendental arguments agree except for a constant. A term the reference adds
          *inside* the function is outside it, which is `eps` on the wrong side of an `rsqrt`.
        * the element is a rational multiple of the reference. A factor is missing outright.
        * the residual is exactly some of the reference's own products, with their signs flipped and
          nothing else. The region never accumulates them: a trip or a tile of the contracted axis
          is skipped.

        Each test is an equality over canonical expressions, so a clause is only ever appended when
        it is *provably* the residual's shape -- never guessed from the step kinds.
        """

        pair = self._opaque_pair(self.sub(got, want), got)
        if pair is not None:
            name, mine, theirs = pair
            varying, reference = self._varying(mine), self._varying(theirs)
            if varying == reference:
                shift = self.as_const(self.sub(mine, theirs))
                if shift is not None and shift != 0:
                    return (
                        f"the arguments differ by the constant {float(shift):.3g} alone: a term "
                        f"the reference adds inside the {name} is outside it"
                    )
                return None
            factor = self._ratio(varying, reference)
            if factor is not None and factor != _ONE:
                extent = self._named_extent(factor, instance)
                if extent is None:
                    return (
                        f"its argument is {self._number(factor)}x the reference's: divide the "
                        f"reduced sum by the extent it is reduced over"
                    )
                return (
                    f"its argument is {self._number(factor)}x the reference's: divide the reduced "
                    f'sum by {extent}, declaring `assume: ["{extent} == <length>"]`'
                )
            return None
        factor = self._ratio(got, want)
        if factor is not None and factor != _ONE:
            return (
                f"the region computes {self._number(factor)}x its reference at this element, so a "
                f"factor of {self._number(1 / factor)} is missing from the step that scales it"
            )
        delta = self.sub(got, want)
        reference = dict(want)
        if (
            delta
            and len(delta) < len(reference)
            and all(reference.get(monomial) == -coeff for monomial, coeff in delta)
        ):
            return (
                f"the region accumulates {len(reference) - len(delta)} of the reference's "
                f"{len(reference)} products and omits {len(delta)}: a trip or a tile of the "
                f"contracted axis is never accumulated"
            )
        return None

    @staticmethod
    def _varying(expr: Expr) -> Expr:
        """`expr` without its constant term -- for RMSNorm, the sum without the `eps`."""

        return tuple((factors, coeff) for factors, coeff in expr if factors)

    @staticmethod
    def _ratio(left: Expr, right: Expr) -> Fraction | None:
        """`f` with `left == f * right`, or `None` when no single rational relates them."""

        if not left or not right or len(left) != len(right):
            return None
        other = dict(right)
        factor: Fraction | None = None
        for monomial, coeff in left:
            theirs = other.get(monomial)
            if theirs is None:
                return None
            here = coeff / theirs
            if factor is not None and here != factor:
                return None
            factor = here
        return factor

    @staticmethod
    def _named_extent(factor: Fraction, instance: Mapping[str, int]) -> str | None:
        """The probed parameter whose value *is* the factor, so the repair can name it.

        Exactly one, or none: at a small instance two parameters can share a value by accident, and
        naming the wrong axis to divide by is worse than naming none.
        """

        if factor.denominator == 1:
            named = sorted(name for name, value in instance.items() if value == factor.numerator)
            if len(named) == 1:
                return named[0]
        return None

    @staticmethod
    def _number(coeff: Fraction) -> str:
        if coeff.denominator == 1:
            return str(coeff.numerator)
        return f"{coeff.numerator}/{coeff.denominator}"


# --------------------------------------------------------------------------------------------
# Rectangles: a step's operand, resolved against the instance.
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Rect:
    """One step operand: a rectangle inside a tensor or a (possibly staged) buffer."""

    owner: str  # "tensor" | "buffer"
    name: str
    stages: tuple[int | None, ...]  # every stage a bare reference touches; one when indexed
    start: tuple[int, ...]
    extent: tuple[int, ...]
    bound: tuple[int, ...]  # the owner's own extents, which `extent` may exceed when ragged
    text: str
    #: Derived once, because the hot loops ask for them per element.
    squeezed: tuple[int, ...]
    axes: tuple[int, ...]
    flat: bool  # no unit axis to squeeze: the squeezed index *is* the rectangle index
    direct: bool  # at the owner's origin and inside its extent: no offset, no bounds test

    @classmethod
    def make(
        cls,
        owner: str,
        name: str,
        stages: tuple[int | None, ...],
        start: tuple[int, ...],
        extent: tuple[int, ...],
        bound: tuple[int, ...],
        text: str,
    ) -> _Rect:
        axes = tuple(axis for axis, size in enumerate(extent) if size != 1)
        inside = all(
            low >= 0 and low + size <= limit
            for low, size, limit in zip(start, extent, bound, strict=True)
        )
        return cls(
            owner=owner,
            name=name,
            stages=stages,
            start=start,
            extent=extent,
            bound=bound,
            text=text,
            squeezed=tuple(size for size in extent if size != 1),
            axes=axes,
            flat=axes == tuple(range(len(extent))),
            direct=inside and not any(start),
        )

    def expand(self, point: tuple[int, ...]) -> tuple[int, ...]:
        """A point of the squeezed index space, back in the rectangle's own rank."""

        if self.flat:
            return point
        out = [0] * len(self.extent)
        for axis, value in zip(self.axes, point, strict=True):
            out[axis] = value
        return tuple(out)


#: `(buffer, stage, index)` -- the identity of one element, for the pad-provenance flags.
_Place = tuple[str, "int | None", tuple[int, ...]]


def _rank2(rect: _Rect, what: str) -> tuple[int, int]:
    shape = rect.squeezed
    if len(shape) != 2:
        raise Skip(f"{what} {rect.text!r} is not a rank-2 tile at this instance")
    return shape[0], shape[1]


def _rank1(rect: _Rect, what: str) -> int:
    shape = rect.squeezed
    if len(shape) != 1:
        raise Skip(f"{what} {rect.text!r} is not a rank-1 vector at this instance")
    return shape[0]


# --------------------------------------------------------------------------------------------
# The interpreter.
# --------------------------------------------------------------------------------------------


class _Interpreter:
    """Executes one block of the region over symbolic elements, exactly."""

    def __init__(self, doc: PkirDoc, alg: Algebra, instance: dict[str, int]) -> None:
        self.doc = doc
        self.alg = alg
        self.instance = instance
        self.base_env: dict[str, int | float] = {**tile_env(doc), **instance}
        self.buffers: dict[tuple[str, int | None], dict[tuple[int, ...], Expr]] = {}
        #: output tensor -> index -> (value, pointer path of the step that wrote it)
        self.stores: dict[str, dict[tuple[int, ...], tuple[Expr, tuple[Any, ...]]]] = {}
        #: Elements that are the IMAGE OF A SOURCE POSITION THAT DOES NOT EXIST -- a lane a
        #: `pad: zero` read filled from outside a tensor's extent, and everything the index map
        #: carries that lane into. A property of the map, not of the value: a padded lane whose
        #: value happens to be zero is still a lane the reference never sums over.
        self.tainted: set[_Place] = set()
        #: Elements whose value ADDITIVELY ABSORBED a padded lane that was not zero there, mapped
        #: to their entry in `evidence`. This is the violation; taint on its own never is.
        self.dirty: dict[_Place, int] = {}
        #: Output tensor elements that inherited a contamination, same mapping.
        self.store_dirty: dict[tuple[str, tuple[int, ...]], int] = {}
        self.evidence: list[dict[str, Any]] = []
        #: Whether the last `read` fell outside its extent and was excused by `pad: zero`.
        self._pad_hit = False
        #: Set the first time that happens. Until then no element can be tainted, so every flag
        #: operation is a no-op and a region with no live padding pays nothing for this.
        self._tracking = False

    # -- environment -------------------------------------------------------------------------

    def _int(self, expr: Any, env: dict[str, int | float], what: str) -> int:
        try:
            value = eval_expr(str(expr), env)
        except (ExprError, ZeroDivisionError) as exc:
            raise Skip(f"{what} {expr!r} cannot be evaluated at this instance: {exc}") from exc
        if int(value) != value:
            raise Skip(f"{what} {expr!r} is not an integer at this instance")
        return int(value)

    def _extents(self, name: str, env: dict[str, int | float]) -> tuple[str, tuple[int, ...]]:
        tensor = self.doc.tensors.get(name)
        if tensor is not None:
            return "tensor", tuple(self._int(part, env, "tensor extent") for part in tensor.shape)
        buffer = self.doc.buffers.get(name)
        if buffer is not None:
            return "buffer", tuple(self._int(part, env, "buffer extent") for part in buffer.shape)
        raise Skip(f"step names {name!r}, which is neither a tensor nor a buffer")

    def resolve(self, text: Any, env: dict[str, int | float], what: str) -> _Rect:
        if not isinstance(text, str):
            raise Skip(f"{what} {text!r} does not name a tensor or buffer")
        text = text.strip()
        if "[" not in text:
            owner, bound = self._extents(text, env)
            return _Rect.make(
                owner, text, self._bare_stages(text), (0,) * len(bound), bound, bound, text
            )
        try:
            part = parse_slice(text)
        except ExprError as exc:
            raise Skip(f"{what} {text!r} does not parse as a slice: {exc}") from exc
        owner, bound = self._extents(part.name, env)
        if part.staged_index:
            buffer = self.doc.buffers.get(part.name)
            if buffer is None or not buffer.stages:
                raise Skip(f"{what} {text!r} indexes a buffer that declares no `stages`")
            index = text.split("[", 1)[1].rsplit("]", 1)[0]
            trip = self._int(index, env, f"{what} stage index")
            stage = trip % int(buffer.stages)
            return _Rect.make(owner, part.name, (stage,), (0,) * len(bound), bound, bound, text)
        if len(part.ranges) != len(bound):
            raise Skip(f"{what} {text!r} has rank {len(part.ranges)} against extents {list(bound)}")
        starts: list[int] = []
        extents: list[int] = []
        for lo_expr, hi_expr in part.ranges:
            if hi_expr is None:
                raise Skip(f"{what} {text!r} has an unbounded range")
            lo = self._int(lo_expr, env, "slice lower bound")
            hi = self._int(hi_expr, env, "slice upper bound")
            if hi < lo:
                raise Skip(f"{what} {text!r} has an empty range at this instance")
            starts.append(lo)
            extents.append(hi - lo)
        return _Rect.make(
            owner,
            part.name,
            self._bare_stages(part.name),
            tuple(starts),
            tuple(extents),
            bound,
            text,
        )

    # -- element access ----------------------------------------------------------------------

    def _sentinel(self, value: Any, what: str) -> Expr:
        """A literal a step writes, which may be the `-.inf` an online softmax opens with.

        `fill`, a `reduce`'s `init` and `mask` are the three places a document legitimately writes
        an infinity -- the running row max, and the value that excludes a masked lane. `+inf` and
        `nan` have no such idiom and are declined, as is an infinite `elementwise` operand or
        `rescale` factor, where the algebra would have to multiply by one.
        """

        number = float(value)
        if number == float("-inf"):
            return self.alg.minus_infinity()
        if not math.isfinite(number):
            raise Skip(f"{what} writes the non-finite value {value!r}, which has no exact value")
        return self.alg.const(Fraction(number))

    def _bare_stages(self, name: str) -> tuple[int | None, ...]:
        """Every stage a reference without a stage index touches (`fill A` fills all of them)."""

        buffer = self.doc.buffers.get(name)
        if buffer is not None and buffer.stages:
            return tuple(range(int(buffer.stages)))
        return (None,)

    def read(self, rect: _Rect, index: tuple[int, ...], *, pad: bool, what: str) -> Expr:
        if rect.direct:
            globally = index
        else:
            globally = tuple(
                start + offset for start, offset in zip(rect.start, index, strict=True)
            )
            if any(
                value < 0 or value >= size for value, size in zip(globally, rect.bound, strict=True)
            ):
                if pad:
                    # `pad: zero`: out-of-extent elements read as zero -- and the destination lane
                    # becomes the image of a source position that does not exist, which is what
                    # `_do_copy` records. The value is honestly zero; the lane is honestly absent.
                    self._pad_hit = self._tracking = True
                    return ZERO_EXPR
                raise Skip(
                    f"{what} reads {rect.name}{list(globally)} outside its extent "
                    f"{list(rect.bound)} and the step declares no `pad: zero`"
                )
        if rect.owner == "tensor":
            if self.doc.tensors[rect.name].out:
                raise Skip(f"{what} reads the region's own output tensor {rect.name!r}")
            return self.alg.element(rect.name, globally)
        if len(rect.stages) != 1:
            raise Skip(f"{what} reads staged buffer {rect.name!r} without naming a stage")
        cell = self.buffers.get((rect.name, rect.stages[0]), {}).get(globally)
        if cell is None:
            raise Skip(
                f"{what} reads {rect.name}{list(globally)} before any step in the region writes it"
            )
        return cell

    def write(
        self,
        rect: _Rect,
        index: tuple[int, ...],
        value: Expr,
        *,
        masked: bool,
        what: str,
        path: tuple[Any, ...],
    ) -> None:
        if rect.direct:
            globally = index
        else:
            globally = tuple(
                start + offset for start, offset in zip(rect.start, index, strict=True)
            )
            if any(
                place < 0 or place >= size for place, size in zip(globally, rect.bound, strict=True)
            ):
                if masked:
                    return  # `mask: true`: the store is predicated on the destination extent
                raise Skip(
                    f"{what} writes {rect.name}{list(globally)} outside its extent "
                    f"{list(rect.bound)} and the step declares no `mask: true`"
                )
        if rect.owner == "tensor":
            self.stores.setdefault(rect.name, {})[globally] = (value, path)
            return
        for stage in rect.stages:
            self.buffers.setdefault((rect.name, stage), {})[globally] = value

    # -- pad provenance ----------------------------------------------------------------------
    #
    # `pad: zero` is sound exactly while the padded lane is STILL ZERO where it is additively
    # accumulated. Reducing `0` into a sum adds nothing, and multiplying by it contributes nothing,
    # so zero-padding a contracted axis is correct -- which is why `examples/qkv_proj.pkir.yaml`
    # and the RMSNorm pass may pad a ragged `K` and be right. It stops being sound the moment a
    # function with `f(0) != 0` comes between the pad and the sum: `exp(0 - m)` is a LARGE term,
    # and a padded key carrying it into a softmax denominator corrupts every query row, including
    # the rows a store's `mask: true` keeps. That is one real defect found in
    # `examples/sdpa.pkir.yaml` by a G4 difftest at a ragged shape, which G1 and G2 both passed.
    #
    # Two rules keep the report sound rather than merely suggestive:
    #
    # * only ADDITIVE mixing is checked. A row `max` over padded zeros is contaminated too, but
    #   softmax is invariant to the constant it subtracts, so reporting that would be a false
    #   positive -- and it is the same reason `max` is excluded from `_compare`.
    # * contamination is PROPAGATED to the output and reported only if it is still there, so a
    #   region that cancels it downstream is not accused of anything.

    def flags_of(self, rect: _Rect, index: tuple[int, ...]) -> tuple[bool, int | None]:
        """`(tainted, contamination)` for one element, in constant time and usually for free."""

        if not self._tracking or rect.owner != "buffer":
            return (False, None)
        place = self._place(rect, index, rect.stages[0] if len(rect.stages) == 1 else None)
        return (place in self.tainted, self.dirty.get(place))

    def _place(self, rect: _Rect, index: tuple[int, ...], stage: int | None) -> _Place:
        globally = (
            index
            if rect.direct
            else tuple(start + offset for start, offset in zip(rect.start, index, strict=True))
        )
        return (rect.name, stage, globally)

    def set_flags(
        self, rect: _Rect, index: tuple[int, ...], tainted: bool, contamination: int | None
    ) -> None:
        """Record -- or *clear* -- the provenance of an element a step has just written.

        Clearing matters as much as setting: a `fill` or a `mask` writing a constant over a padded
        lane launders it, and that is precisely how a region excuses a ragged edge. The fix to
        `examples/sdpa.pkir.yaml` is one `mask` on the key edge, and this is the line that makes
        the check recognize it rather than keep complaining.
        """

        if not self._tracking:
            return
        if rect.owner == "tensor":
            # Only a store that actually landed: a `mask: true` store outside the destination
            # extent wrote nothing, so there is nothing of it to be contaminated.
            globally = self._place(rect, index, None)[2]
            if contamination is not None and globally in self.stores.get(rect.name, {}):
                self.store_dirty[(rect.name, globally)] = contamination
            return
        for stage in rect.stages:
            place = self._place(rect, index, stage)
            if tainted:
                self.tainted.add(place)
            else:
                self.tainted.discard(place)
            if contamination is None:
                self.dirty.pop(place, None)
            else:
                self.dirty[place] = contamination

    def contaminate(
        self, lane: str, value: Expr, where: str, path: tuple[Any, ...], extra: str = ""
    ) -> int:
        """Record that a padded lane reached an additive accumulation carrying `value != 0`."""

        self.evidence.append(
            {
                "lane": lane,
                "value": self.alg.render(value, 44),
                "step_path": path,
                "where": where,
                "extra": extra,
            }
        )
        return len(self.evidence) - 1

    def _zip(self, rects: list[_Rect], what: str):
        """Pair the rectangles element by element, unit axes squeezed out (an index map)."""

        ranks = {len(rect.extent) for rect in rects}
        exact = {rect.extent for rect in rects}
        shapes = {rect.squeezed for rect in rects}
        # Squeezing a unit axis is an index map between *different* ranks (a `[1, 1, s, d]` tensor
        # slice into a `[s, d]` tile). Between equal ranks it would silently reinterpret a
        # transpose as a straight copy, so there the extents must match outright.
        if len(shapes) != 1 or (len(ranks) == 1 and len(exact) != 1):
            spelled = "; ".join(f"{rect.text!r} {list(rect.extent)}" for rect in rects)
            raise Skip(
                f"{what} operands do not name the same rectangle at this instance: {spelled}"
            )
        shape = next(iter(shapes))
        for rect in rects[1:]:
            if (rect.owner, rect.name, rect.stages) == (
                rects[0].owner,
                rects[0].name,
                rects[0].stages,
            ) and rect.start != rects[0].start:
                raise Skip(
                    f"{what} reads and writes overlapping rectangles of {rect.name!r}, whose "
                    f"result depends on the order the elements are visited"
                )
        total = math.prod(shape) if shape else 1
        self.alg.visit(total)
        for point in itertools.product(*(range(size) for size in shape)):
            yield tuple(rect.expand(point) for rect in rects)

    # -- steps -------------------------------------------------------------------------------

    def run(self, body: list[Any], env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        for index, step in enumerate(body):
            try:
                kind = step_kind(step)
            except TypeError as exc:  # pragma: no cover - the union covers every branch
                raise Skip(str(exc)) from exc
            inner = getattr(step, STEP_KINDS[kind])
            here = path + (index, kind)
            handler = getattr(self, f"_do_{kind}", None)
            if handler is None:
                raise Skip(f"step kind {kind!r} is outside the class this check interprets")
            handler(inner, env, here)

    def _do_fill(self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        expr = self._sentinel(body.value, "a `fill`")
        rect = self.resolve(body.dst, env, "fill dst")
        if rect.owner != "buffer":
            raise Skip("a `fill` of a tensor is outside the class this check interprets")
        for (index,) in self._zip([rect], "fill"):
            self.write(rect, index, expr, masked=False, what="fill", path=path + ("dst",))
            self.set_flags(rect, index, False, None)  # a constant everywhere: nothing is padded

    def _do_copy(self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        src = self.resolve(body.src, env, "copy src")
        dst = self.resolve(body.dst, env, "copy dst")
        pad = body.pad == "zero"
        masked = bool(body.mask)
        for s_index, d_index in self._zip([src, dst], "copy"):
            # `cast` rounds; rounding is not modelled here (see the module docstring).
            self._pad_hit = False
            value = self.read(src, s_index, pad=pad, what="copy src")
            tainted, contamination = self.flags_of(src, s_index)
            self.write(dst, d_index, value, masked=masked, what="copy dst", path=path + ("dst",))
            self.set_flags(dst, d_index, self._pad_hit or tainted, contamination)

    def _do_for(self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        trips = self._int(body.trips, env, "for trips")
        if trips < 0 or trips > MAX_TRIPS:
            raise Skip(f"loop {body.var!r} takes {trips} trips at this instance")
        for value in range(trips):
            self.run(body.body, {**env, body.var: value}, path + ("body",))

    def _do_matmul(self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        acc = self.resolve(body.acc, env, "matmul acc")
        a = self.resolve(body.a, env, "matmul a")
        b = self.resolve(body.b, env, "matmul b")
        rows, cols = _rank2(acc, "matmul acc")
        a_rows, depth = _rank2(a, "matmul a")
        b0, b1 = _rank2(b, "matmul b")
        # pkir-spec §3: `acc += a . b^T`, and `transpose_b` says which layout `b` arrives in.
        declared = (b0, b1) == ((cols, depth) if body.transpose_b else (depth, cols))
        flipped = (b0, b1) == ((depth, cols) if body.transpose_b else (cols, depth))
        if not declared:
            if flipped:
                want = "[k, n]" if body.transpose_b else "[n, k]"
                repair = (
                    f"declare transpose_b: {str(not body.transpose_b).lower()} here, or stage "
                    f"{b.text!r} in {'[k, n]' if body.transpose_b else '[n, k]'} order"
                )
                raise Mismatch(
                    f"matmul reads {b.text!r} as "
                    f"{'[n, k]' if body.transpose_b else '[k, n]'} because transpose_b is "
                    f"{str(body.transpose_b).lower()}, but its extents {list(b.squeezed)} are "
                    f"{want} against acc {list(acc.squeezed)} and a {list(a.squeezed)}: the "
                    f"operand layout is the other way round, so the step contracts the wrong "
                    f"axis; {repair}",
                    path + ("transpose_b",),
                    {
                        "operand": b.text,
                        "transpose_b": bool(body.transpose_b),
                        "extents": list(b.squeezed),
                        "acc": list(acc.squeezed),
                        "a": list(a.squeezed),
                        "repair": repair,
                    },
                    repair,
                )
            raise Skip(
                f"matmul operand extents acc {list(acc.squeezed)}, a {list(a.squeezed)}, "
                f"b {list(b.squeezed)} do not form a contraction under either layout"
            )
        if a_rows != rows:
            raise Skip(f"matmul a has {a_rows} rows against acc's {rows}")
        self.alg.visit(rows * cols)
        # Zero products are pruned, but their PROVENANCE is not: a padded lane whose product is
        # zero contributes nothing to the sum (which is why padding a contracted axis is sound)
        # yet still marks the result as the image of an absent position when the whole row or
        # column is padded. The two are tracked separately for exactly that reason.
        a_terms: list[dict[int, Expr]] = []
        a_taint: list[set[int]] = []
        a_dirt: list[dict[int, int]] = []
        for i in range(rows):
            row: dict[int, Expr] = {}
            marks: set[int] = set()
            dirt: dict[int, int] = {}
            for k in range(depth):
                point = a.expand((i, k))
                value = self.read(a, point, pad=False, what="matmul a")
                if value:
                    row[k] = value
                tainted, contamination = self.flags_of(a, point)
                if tainted:
                    marks.add(k)
                if contamination is not None:
                    dirt[k] = contamination
            a_terms.append(row)
            a_taint.append(marks)
            a_dirt.append(dirt)
        b_terms: list[dict[int, Expr]] = []
        b_taint: list[set[int]] = []
        b_dirt: list[dict[int, int]] = []
        for j in range(cols):
            column: dict[int, Expr] = {}
            marks = set()
            dirt = {}
            for k in range(depth):
                point = b.expand((j, k) if body.transpose_b else (k, j))
                value = self.read(b, point, pad=False, what="matmul b")
                if value:
                    column[k] = value
                tainted, contamination = self.flags_of(b, point)
                if tainted:
                    marks.add(k)
                if contamination is not None:
                    dirt[k] = contamination
            b_terms.append(column)
            b_taint.append(marks)
            b_dirt.append(dirt)
        for i in range(rows):
            if not a_terms[i] and not self._tracking:
                continue  # every product of this row is zero: nothing to accumulate
            whole_row = len(a_taint[i]) == depth
            for j in range(cols):
                column = b_terms[j]
                if not column and not self._tracking:
                    continue
                index = acc.expand((i, j))
                was_tainted, contamination = self.flags_of(acc, index)
                # The result lane is the image of an absent position when the ENTIRE row of `a` or
                # column of `b` is: a ragged contracted axis taints only some `k`, and the lane it
                # accumulates into is a real one.
                tainted = was_tainted or whole_row or len(b_taint[j]) == depth
                if self._tracking:
                    shared = a_terms[i].keys() & column.keys()
                    for k in sorted((a_taint[i] | b_taint[j]) & shared):
                        # A padded lane with a NON-ZERO product: the contraction sums a term the
                        # reference has no operand for. (Zero products are not in `shared`.)
                        contamination = self.contaminate(
                            f"{a.name}[{i}, {k}] x {b.name}[{j}, {k}]",
                            self.alg.mul(a_terms[i][k], column[k]),
                            "a matmul contraction",
                            path,
                        )
                    for k in sorted(set(a_dirt[i]) | set(b_dirt[j])):
                        if k in shared:
                            contamination = a_dirt[i].get(k, b_dirt[j].get(k))
                if a_terms[i] and column:
                    parts = [self.read(acc, index, pad=False, what="matmul acc")]
                    for k in a_terms[i].keys() & column.keys():
                        parts.append(self.alg.mul(a_terms[i][k], column[k]))
                    self.write(
                        acc,
                        index,
                        self.alg.total(parts),
                        masked=False,
                        what="matmul acc",
                        path=path + ("acc",),
                    )
                self.set_flags(acc, index, tainted, contamination)

    def _do_reduce(self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        src = self.resolve(body.src, env, "reduce src")
        dst = self.resolve(body.dst, env, "reduce dst")
        rows, cols = _rank2(src, "reduce src")
        length = _rank1(dst, "reduce dst")
        outer, inner = (rows, cols) if body.axis == "row" else (cols, rows)
        if length != outer:
            raise Skip(f"reduce dst has {length} lanes against {outer} on axis {body.axis!r}")
        self.alg.visit(rows * cols)
        start = None if body.init is None else self._sentinel(body.init, "a `reduce` init")
        for position in range(outer):
            lanes = []
            marks: list[bool] = []
            dirt: list[int | None] = []
            for other in range(inner):
                point = src.expand((position, other) if body.axis == "row" else (other, position))
                lanes.append(self.read(src, point, pad=False, what="reduce src"))
                tainted, contamination = self.flags_of(src, point)
                marks.append(tainted)
                dirt.append(contamination)
            if not lanes and start is None:
                raise Skip("a `reduce` over an empty axis has no value")
            if body.op == "add":
                total = self.alg.total(lanes if start is None else [start, *lanes])
            else:
                total = start
                for value in lanes:
                    total = value if total is None else self.alg.maximum(total, value)
            index = dst.expand((position,))
            contamination = next((found for found in dirt if found is not None), None)
            if self._tracking and body.op == "add":
                for other, (tainted, value) in enumerate(zip(marks, lanes, strict=True)):
                    # A padded lane that is still zero adds nothing and is sound; one that is not
                    # is a term the reference has no operand for. `max` is deliberately exempt:
                    # softmax is invariant to the constant it subtracts, so a contaminated row max
                    # is not a wrong answer and reporting it would be a false positive.
                    if tainted and value:
                        contamination = self.contaminate(
                            f"{src.name}[{position}, {other}]"
                            if body.axis == "row"
                            else f"{src.name}[{other}, {position}]",
                            value,
                            f"a `reduce op: add` over {body.axis}s",
                            path,
                        )
            self.write(dst, index, total, masked=False, what="reduce dst", path=path)
            # The reduced lane exists unless EVERY lane it sums is the image of an absent one.
            self.set_flags(dst, index, bool(marks) and all(marks), contamination)

    def _do_broadcast(self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        src = self.resolve(body.src, env, "broadcast src")
        dst = self.resolve(body.dst, env, "broadcast dst")
        length = _rank1(src, "broadcast src")
        rows, cols = _rank2(dst, "broadcast dst")
        axis = AXIS_INDEX[body.axis]
        if length != (rows if axis == 0 else cols):
            raise Skip(f"broadcast src has {length} lanes against axis {body.axis!r} of its dst")
        self.alg.visit(rows * cols)
        lanes = [
            self.read(src, src.expand((lane,)), pad=False, what="broadcast src")
            for lane in range(length)
        ]
        flags = [self.flags_of(src, src.expand((lane,))) for lane in range(length)]
        for i in range(rows):
            for j in range(cols):
                lane = i if axis == 0 else j
                index = dst.expand((i, j))
                self.write(dst, index, lanes[lane], masked=False, what="broadcast dst", path=path)
                self.set_flags(dst, index, *flags[lane])

    def _do_elementwise(
        self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]
    ) -> None:
        src = self.resolve(body.src, env, "elementwise src")
        dst = self.resolve(body.dst, env, "elementwise dst")
        scalar: Expr | None = None
        operand: _Rect | None = None
        if isinstance(body.operand, str):
            operand = self.resolve(body.operand, env, "elementwise operand")
        elif body.operand is not None:
            value = float(body.operand)
            if not math.isfinite(value):
                raise Skip("an `elementwise` operand that is non-finite has no exact expression")
            scalar = self.alg.const(Fraction(value))
        rects = [src, dst] + ([operand] if operand is not None else [])
        for indices in self._zip(rects, "elementwise"):
            s_index, d_index = indices[0], indices[1]
            left = self.read(src, s_index, pad=False, what="elementwise src")
            tainted, contamination = self.flags_of(src, s_index)
            if body.op == "exp" or body.op == "rsqrt":
                value = self.alg.apply(body.op, left)
            else:
                right = scalar
                if operand is not None:
                    right = self.read(operand, indices[2], pad=False, what="elementwise operand")
                    other, spread = self.flags_of(operand, indices[2])
                    tainted = tainted or other
                    contamination = contamination if contamination is not None else spread
                assert right is not None
                value = self._binary(body.op, left, right)
            self.write(
                dst, d_index, value, masked=False, what="elementwise dst", path=path + ("op",)
            )
            self.set_flags(dst, d_index, tainted, contamination)

    def _binary(self, op: str, left: Expr, right: Expr) -> Expr:
        if op in ("mul", "scale"):  # `scale` is a multiply (lowering/nki/vector_region.py)
            return self.alg.mul(left, right)
        if op == "add":
            return self.alg.add(left, right)
        if op == "sub":
            return self.alg.sub(left, right)
        if op == "div":
            return self.alg.divide(left, right)
        if op == "max":
            return self.alg.maximum(left, right)
        raise Skip(f"elementwise op {op!r} is outside the class this check interprets")

    def _do_layout(self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        if body.kind != "transpose" or body.perm is None:
            raise Skip(f"layout kind {body.kind!r} is outside the class this check interprets")
        src = self.resolve(body.src, env, "layout src")
        dst = self.resolve(body.dst, env, "layout dst")
        perm = [int(axis) for axis in body.perm]
        source, target = src.squeezed, dst.squeezed
        if sorted(perm) != list(range(len(source))) or len(target) != len(source):
            raise Skip(f"layout perm {perm} is not a permutation of rank {len(source)}")
        if any(target[axis] != source[perm[axis]] for axis in range(len(perm))):
            raise Skip(f"layout extents {list(source)} and {list(target)} disagree under {perm}")
        self.alg.visit(math.prod(source) if source else 1)
        for point in itertools.product(*(range(size) for size in source)):
            here = src.expand(point)
            value = self.read(src, here, pad=False, what="layout src")
            flags = self.flags_of(src, here)
            moved = dst.expand(tuple(point[perm[axis]] for axis in range(len(perm))))
            self.write(dst, moved, value, masked=False, what="layout dst", path=path)
            self.set_flags(dst, moved, *flags)

    def _do_rescale(self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        dst = self.resolve(body.dst, env, "rescale dst")
        axis = AXIS_INDEX[body.axis]
        shape = dst.squeezed
        if len(shape) not in (1, 2):
            raise Skip(f"rescale dst {dst.text!r} is not a rank-1 or rank-2 tile")
        if len(shape) == 1 and axis != 0:
            raise Skip("rescale of a rank-1 dst takes axis: row")
        factors: list[Expr]
        if isinstance(body.factor, str):
            rect = self.resolve(body.factor, env, "rescale factor")
            length = _rank1(rect, "rescale factor")
            if length != shape[axis if len(shape) == 2 else 0]:
                raise Skip(f"rescale factor has {length} lanes against axis {body.axis!r}")
            factors = [
                self.read(rect, rect.expand((lane,)), pad=False, what="rescale factor")
                for lane in range(length)
            ]
            lane_flags = [self.flags_of(rect, rect.expand((lane,))) for lane in range(length)]
        else:
            value = float(body.factor)
            if not math.isfinite(value):
                raise Skip("a `rescale` by a non-finite factor has no exact expression")
            factors = [self.alg.const(Fraction(value))] * shape[axis if len(shape) == 2 else 0]
            lane_flags = [(False, None)] * len(factors)
        self.alg.visit(math.prod(shape))
        for point in itertools.product(*(range(size) for size in shape)):
            index = dst.expand(point)
            current = self.read(dst, index, pad=False, what="rescale dst")
            lane = point[axis] if len(shape) == 2 else point[0]
            factor = factors[lane]
            value_ = (
                self.alg.mul(current, factor)
                if body.op == "mul"
                else self.alg.divide(current, factor)
            )
            self.write(dst, index, value_, masked=False, what="rescale dst", path=path)
            here, carried = self.flags_of(dst, index)
            other, spread = lane_flags[lane]
            self.set_flags(dst, index, here or other, carried if carried is not None else spread)

    def _predicate(self, where: Any, env: dict[str, int | float]) -> bool:
        try:
            return bool(eval_expr(str(where), env))
        except (ExprError, ZeroDivisionError) as exc:
            raise Skip(f"mask predicate {where!r} cannot be evaluated: {exc}") from exc

    def _do_mask(self, body: Any, env: dict[str, int | float], path: tuple[Any, ...]) -> None:
        masked = self._sentinel(body.value, "a `mask`")
        dst = self.resolve(body.dst, env, "mask dst")
        src = self.resolve(body.src, env, "mask src") if body.src else dst
        if len(body.index) != len(dst.extent):
            raise Skip("mask `index` does not name one name per axis of its dst")
        if src.extent != dst.extent:
            raise Skip("mask src and dst do not name the same rectangle at this instance")
        self.alg.visit(math.prod(dst.extent) if dst.extent else 1)
        for point in itertools.product(*(range(size) for size in dst.extent)):
            local = dict(zip((str(name) for name in body.index), point, strict=True))
            keep = self._predicate(body.where, {**env, **local})
            current = self.read(src, point, pad=False, what="mask src") if keep else masked
            # A masked lane holds a value the document chose, so whatever it was the image of is
            # gone: this is how a region EXCUSES a ragged edge, and the key-edge `mask` added to
            # `examples/sdpa.pkir.yaml` is exactly that. A kept lane keeps its provenance.
            flags = self.flags_of(src, point) if keep else (False, None)
            self.write(dst, point, current, masked=False, what="mask dst", path=path + ("where",))
            self.set_flags(dst, point, *flags)


# --------------------------------------------------------------------------------------------
# The reference: the composition of the group's ops' references, symbolically.
# --------------------------------------------------------------------------------------------


def _op_eps(graph: GraphDoc, op_id: str) -> float:
    op = graph.op(op_id)
    declared = (op.model_extra or {}).get("eps")
    return float(declared) if declared is not None else DEFAULT_EPS


def _declared_shape(doc: PkirDoc, name: str, env: dict[str, int | float]) -> tuple[int, ...]:
    """A boundary tensor's extents, from the *region's own* declaration.

    The region's `params` and the graph's need not be the same names -- `attention_block` declares
    `B, S, D, H` while every tiled region declares `M, N, K` -- so the graph's shapes cannot be
    evaluated in the instance at all. The region's own `tensors` block is the right authority
    anyway: G1 has already checked that it names exactly the group's boundary.
    """

    tensor = doc.tensors.get(name)
    if tensor is None:
        raise Skip(f"the region declares no boundary tensor {name!r}")
    try:
        return tuple(int(eval_expr(str(part), env)) for part in tensor.shape)
    except (ExprError, ZeroDivisionError, ValueError) as exc:
        raise Skip(f"tensor {name!r} has no concrete shape at this instance: {exc}") from exc


def _afford(terms: int, what: str) -> None:
    """Decline an instance whose reference alone is past `MAX_REFERENCE_TERMS`, up front."""

    if terms > MAX_REFERENCE_TERMS:
        raise Skip(f"{what} is {terms} product terms, past the {MAX_REFERENCE_TERMS} this decides")


@dataclass
class _Reference:
    """The group's reference, built op by op over the same symbolic input elements."""

    alg: Algebra
    values: dict[str, dict[tuple[int, ...], Expr]]
    shapes: dict[str, tuple[int, ...]]

    def operand(self, name: str) -> dict[tuple[int, ...], Expr]:
        found = self.values.get(name)
        if found is None:
            raise Skip(f"the reference needs tensor {name!r}, which no earlier op produced")
        return found

    def shape(self, name: str) -> tuple[int, ...]:
        found = self.shapes.get(name)
        if found is None:
            raise Skip(f"the reference needs the extents of {name!r}, which nothing declares")
        return found


def _reference(
    doc: PkirDoc,
    graph: GraphDoc,
    group: Group,
    plan: PlanDoc,
    env: dict[str, int | float],
    alg: Algebra,
) -> dict[str, dict[tuple[int, ...], Expr]]:
    """Symbolic value of every tensor the group produces, over the same input atoms.

    The composition of the group's ops' references (agent-contract §3). Internal tensors -- the
    normalized activation a fused region never materializes -- take the shape their producing op
    gives them, since the region declares only its boundary.
    """

    reference = _Reference(alg=alg, values={}, shapes={})
    for name in group_inputs(graph, plan, group):
        shape = _declared_shape(doc, name, env)
        reference.shapes[name] = shape
        alg.visit(math.prod(shape) if shape else 1)
        reference.values[name] = {
            index: alg.element(name, index)
            for index in itertools.product(*(range(size) for size in shape))
        }
    for op_id in group.ops:
        op = graph.op(op_id)
        if op.kind == "rmsnorm":
            _reference_rmsnorm(reference, op, _op_eps(graph, op_id))
        elif op.kind == "linear":
            _reference_linear(reference, op)
        else:  # pragma: no cover - COVERED_PATTERNS gates this
            raise Skip(f"op kind {op.kind!r} has no symbolic reference")
    return reference.values


def _reference_rmsnorm(reference: _Reference, op: Any, eps: float) -> None:
    """`h = x * rsqrt(mean_k(x^2) + eps) * g`, with `eps` inside the `rsqrt` (block.rmsnorm)."""

    if len(op.in_) != 2 or len(op.out_) != 1:
        raise Skip("the rmsnorm reference takes (x, g) and produces one tensor")
    alg = reference.alg
    x = reference.operand(op.in_[0])
    gain = reference.operand(op.in_[1])
    shape = reference.shape(op.in_[0])
    if len(shape) != 2:
        raise Skip(f"the rmsnorm reference covers a rank-2 activation, not {list(shape)}")
    rows, width = shape
    if reference.shape(op.in_[1]) != (width,):
        raise Skip("the rmsnorm reference takes a gain of the normalized extent")
    _afford(rows * width, f"rmsnorm over {rows} x {width}")
    alg.visit(rows * width)
    out: dict[tuple[int, ...], Expr] = {}
    epsilon = alg.const(Fraction(eps))
    for i in range(rows):
        total = alg.total(alg.mul(x[(i, k)], x[(i, k)]) for k in range(width))
        inverse = alg.apply("rsqrt", alg.add(alg.divide(total, alg.const(width)), epsilon))
        for k in range(width):
            out[(i, k)] = alg.mul(alg.mul(x[(i, k)], inverse), gain[(k,)])
    reference.values[op.out_[0]] = out
    reference.shapes[op.out_[0]] = shape


def _reference_linear(reference: _Reference, op: Any) -> None:
    """`y = x @ w^T` (`block.group_linear`, i.e. `F.linear`'s `[N, K]` weight layout)."""

    if len(op.in_) != 2 or len(op.out_) != 1:
        raise Skip("the linear reference takes (x, w) and produces one tensor")
    alg = reference.alg
    x = reference.operand(op.in_[0])
    w = reference.operand(op.in_[1])
    x_shape = reference.shape(op.in_[0])
    w_shape = reference.shape(op.in_[1])
    if len(x_shape) != 2 or len(w_shape) != 2:
        raise Skip(
            f"the linear reference covers rank-2 operands, not {list(x_shape)} @ {list(w_shape)}"
        )
    rows, depth = x_shape
    cols, depth_w = w_shape
    if depth != depth_w:
        raise Skip(f"the linear reference needs a shared contraction, not {depth} and {depth_w}")
    _afford(rows * cols * depth, f"a {rows} x {cols} x {depth} contraction")
    alg.visit(rows * cols)
    out: dict[tuple[int, ...], Expr] = {}
    for i in range(rows):
        row = [x[(i, k)] for k in range(depth)]
        for j in range(cols):
            out[(i, j)] = alg.total(alg.mul(row[k], w[(j, k)]) for k in range(depth))
    reference.values[op.out_[0]] = out
    reference.shapes[op.out_[0]] = (rows, cols)


# --------------------------------------------------------------------------------------------
# Instance selection.
# --------------------------------------------------------------------------------------------


def _bare_param(shape: list[Any], axis: int, params: set[str]) -> str | None:
    if not shape or axis >= len(shape):
        return None
    part = str(shape[axis]).strip()
    return part if part in params else None


def _roles(
    doc: PkirDoc, graph: GraphDoc, group: Group, params: set[str]
) -> tuple[set[str], set[str], set[str]]:
    """`(contracted, row, column)` params, read off the region's own boundary declarations.

    The contracted extent is the last axis of an op's activation, the row extent its first, and the
    column extent a `linear` weight's leading axis. A name the region does not declare -- a fused
    region's internal activation -- contributes nothing rather than a guess.
    """

    contracted: set[str] = set()
    row: set[str] = set()
    column: set[str] = set()
    for op_id in group.ops:
        op = graph.op(op_id)
        activation = doc.tensors.get(op.in_[0]) if op.in_ else None
        if activation is not None:
            last = _bare_param(activation.shape, len(activation.shape) - 1, params)
            if last is not None:
                contracted.add(last)
            first = _bare_param(activation.shape, 0, params)
            if first is not None:
                row.add(first)
        if op.kind == "linear" and len(op.in_) > 1:
            weight = doc.tensors.get(op.in_[1])
            if weight is not None:
                lead = _bare_param(weight.shape, 0, params)
                if lead is not None:
                    column.add(lead)
                depth = _bare_param(weight.shape, len(weight.shape) - 1, params)
                if depth is not None:
                    contracted.add(depth)
    return contracted, row - contracted, column - contracted


def _tile_for(doc: PkirDoc, name: str, row: set[str], column: set[str]) -> int:
    if name in row:
        return int(doc.tile.m)
    if name in column:
        return int(doc.tile.n)
    return max(int(doc.tile.m), int(doc.tile.n), int(doc.tile.k))


def _instances(doc: PkirDoc, graph: GraphDoc, group: Group) -> list[tuple[dict[str, int], str]]:
    """Admissible shapes to probe, cheapest first. Pins always win over a candidate value."""

    params = [name for name in doc.params if isinstance(name, str)]
    tile = tile_env(doc)
    if not params:
        return [({}, "fixed")]
    pinned = pins_from_assume(doc, set(params), tile)
    contracted, row, column = _roles(doc, graph, group, set(params))
    depth = 2 * int(doc.tile.k)  # two K-trips, so an accumulation across trips is exercised
    out: list[tuple[dict[str, int], str]] = []
    seen: set[tuple[tuple[str, int], ...]] = set()

    def offer(binding: dict[str, int], label: str) -> None:
        key = tuple(sorted(binding.items()))
        if key in seen or not satisfies(doc, {**tile, **binding}):
            return
        seen.add(key)
        out.append((binding, label))

    def bind(outer: int | None) -> dict[str, int]:
        return {
            name: pinned.get(
                name,
                depth
                if name in contracted
                else min(outer or 1 << 30, _tile_for(doc, name, row, column)),
            )
            for name in params
        }

    for outer in _OUTER_CANDIDATES:
        offer(bind(outer), f"sub-tile (outer {outer})")
    offer(bind(None), "tile aligned")
    for witness in shape_coverage(doc).witnesses[:2]:
        offer({**witness, **pinned}, "shape witness")
    return out


# --------------------------------------------------------------------------------------------
# The gate entry points.
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EquivalenceResult:
    """What `V-EQUIV` decided for one region, including when it decided nothing.

    `status` is `agrees` (the region computes its reference at `instance`), `differs` (it provably
    does not, and `diagnostics` says where) or `skipped` (outside the covered class, and `reason`
    says which part). A `skipped` region is **not** a region that passed.
    """

    status: str
    reason: str
    instance: dict[str, int] | None
    diagnostics: list[Diagnostic]
    #: Instances that were offered and declined, with why. A region that *agrees* at a tile-aligned
    #: shape after its ragged shape was declined has not been checked on the ragged path, and this
    #: is where that shows.
    declined: tuple[str, ...] = ()
    #: The shape at which the region's `pad: zero` lanes were shown to be neutral, when one was
    #: reached. `None` means either that the instance never read outside an extent or that the body
    #: could not be interpreted -- never that the padding is known to be sound.
    pad_neutral: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "instance": dict(self.instance) if self.instance is not None else None,
            "declined": list(self.declined),
            "pad_neutral": self.pad_neutral,
            "proves": (
                "the region computes its group's reference at this one instance, which is not a "
                "proof for every shape"
                if self.status == "agrees"
                else None
            ),
        }


def _diag(
    doc: PkirDoc,
    group: Group,
    display: str,
    lines: LineMap,
    path: tuple[Any, ...],
    message: str,
    where: dict[str, Any],
    hint: str,
) -> Diagnostic:
    return Diagnostic(
        code="V-EQUIV",
        message=message,
        file=display,
        line=loc_line(lines, path),
        pointer=loc_pointer(path),
        group=group.id if isinstance(group, Group) else group,
        hint=hint,
        where=where,
    )


def _compare(
    doc: PkirDoc,
    graph: GraphDoc,
    group: Group,
    plan: PlanDoc,
    instance: dict[str, int],
    alg: Algebra,
    expected: dict[str, dict[tuple[int, ...], Expr]],
    stores: dict[str, dict[tuple[int, ...], tuple[Expr, tuple[Any, ...]]]],
) -> None:
    """Raise `Mismatch` at the first output element the region and the reference disagree on."""

    env: dict[str, int | float] = {**tile_env(doc), **instance}
    for name in group_outputs(graph, plan, group):
        shape = _declared_shape(doc, name, env)
        want_all = expected.get(name)
        if want_all is None:
            raise Skip(f"the group's reference produces no value for output {name!r}")
        got_all = stores.get(name, {})
        for index in itertools.product(*(range(size) for size in shape)):
            want = want_all[index]
            found = got_all.get(index)
            if found is None:
                repair = (
                    "widen `grid` or the storing `copy`'s destination rectangle so every element "
                    "of the output is written at this shape"
                )
                raise Mismatch(
                    _fit(
                        f"the region never writes {name}{list(index)} at shape "
                        f"{_spell(instance)}, so that output element keeps whatever was in "
                        f"memory while the reference gives ",
                        functools.partial(alg.render, want),
                        repair,
                    ),
                    ("body",),
                    {
                        "tensor": name,
                        "index": list(index),
                        "shape": dict(instance),
                        "repair": repair,
                    },
                    repair,
                )
            got, path = found
            if got == want:
                continue
            if max(alg.opaque_degree(got), alg.opaque_degree(want)) > 1:
                raise Skip(
                    f"{name}{list(index)} multiplies two opaque results in one term -- a "
                    f"transcendental, a reciprocal by a non-constant or a `max` -- "
                    f"which uninterpreted comparison cannot settle"
                )
            if alg.has_max(got) or alg.has_max(want):
                raise Skip(
                    f"{name}{list(index)} is built from a `max`, which is not injective, so "
                    f"unequal expressions are not yet an unequal function"
                )
            repair = alg.repair(got, want, instance)
            head = (
                f"{name}{list(index)} at shape {_spell(instance)} is not what its "
                f"{'->'.join(group_kinds(graph, group))} reference computes: "
            )
            raise Mismatch(
                _fit(head, functools.partial(alg.difference, got, want), repair),
                path,
                {
                    "tensor": name,
                    "index": list(index),
                    "shape": dict(instance),
                    "region": alg.render(got, 160),
                    "reference": alg.render(want, 160),
                    "difference": alg.difference(got, want, 160),
                    "repair": repair,
                },
                repair,
            )


def _spell(instance: dict[str, int]) -> str:
    return ", ".join(f"{name} = {value}" for name, value in sorted(instance.items())) or "fixed"


def _fit(head: str, evidence: Callable[[int], str], repair: str | None) -> str:
    """`head` + as much residual as fits beside `repair`, inside `MAX_MESSAGE`.

    The residual is the evidence and the repair is the next step; a diagnostic that carries only
    one of them is half a diagnostic. `Diagnostic.message` is cut at 300 characters, so rather than
    let that cut fall wherever it lands -- which is always on the repair, because the repair comes
    last -- the residual is re-rendered shorter until both fit. Its `(n terms)` marker is produced
    by `Algebra.render` and says how much was elided, so a shorter residual stays honest.
    """

    tail = f"; {repair}" if repair else ""
    for limit in (120, 90, 64, 44, 30, 20, 12, 1):
        message = f"{head}{evidence(limit)}{tail}"
        if len(message) <= MAX_MESSAGE:
            return message
    return message


def _report_contamination(block: _Interpreter, instance: dict[str, int]) -> None:
    """Raise if a VALID output element of this block depends on a source position that is absent.

    This is the pad-neutrality half of `V-EQUIV`, and it needs **no reference at all** -- which is
    what lets it reach attention, where uninterpreted `exp` makes equivalence proper undecidable.
    The claim it makes is narrow and does not mention the group's function: an element the store
    kept is a function of data the caller never supplied.

    Every element here is in-extent by construction, because `_Interpreter.write` either refuses an
    out-of-extent store or `mask: true` drops it, so the rows a store masks away cannot raise this.
    That is the point: on a ragged *reduction* axis no store mask can help, because the padding
    arrives inside the sum rather than beside it.
    """

    if not block.store_dirty:
        return
    (name, index), slot = min(block.store_dirty.items())
    found = block.evidence[slot]
    repair = "`mask` the ragged edge before the step that makes it non-zero"
    raise Mismatch(
        _fit(
            f"{name}{list(index)} is valid at {_spell(instance)} but depends on {found['lane']}, "
            f"padded from outside its tensor, reaching {found['where']} with ",
            lambda limit: f"{found['value'][:limit]}, not 0",
            repair,
        ),
        tuple(found["step_path"]),
        {
            "tensor": name,
            "index": list(index),
            "shape": dict(instance),
            "padded_lane": found["lane"],
            "contributes": found["value"],
            "absorbed_at": found["where"],
            "repair": repair,
        },
        repair,
    )


@dataclass(frozen=True)
class _Run:
    """What interpreting every block of the grid produced."""

    stores: dict[str, dict[tuple[int, ...], tuple[Expr, tuple[Any, ...]]]]
    #: Whether any `pad: zero` read actually fell outside an extent here. `False` means the
    #: instance never exercised the padding, so its neutrality was not checked -- not that it holds.
    padded: bool


def _interpret(doc: PkirDoc, instance: dict[str, int], alg: Algebra) -> _Run:
    """Run every block of the grid, and return the output-tensor elements they wrote."""

    env: dict[str, int | float] = {**tile_env(doc), **instance}
    probe = _Interpreter(doc, alg, instance)
    extents = {key: probe._int(getattr(doc.grid, key), env, f"grid.{key}") for key in ("bm", "bn")}
    blocks = max(0, extents["bm"]) * max(0, extents["bn"])
    if blocks <= 0 or blocks > MAX_BLOCKS:
        raise Skip(f"the grid has {blocks} blocks at this instance")
    stores: dict[str, dict[tuple[int, ...], tuple[Expr, tuple[Any, ...]]]] = {}
    padded = False
    for bm in range(extents["bm"]):
        for bn in range(extents["bn"]):
            block = _Interpreter(doc, alg, instance)
            block.run(doc.body, {**env, "bm": bm, "bn": bn}, ("body",))
            _report_contamination(block, instance)
            for name, written in block.stores.items():
                target = stores.setdefault(name, {})
                for index, value in written.items():
                    earlier = target.get(index)
                    if earlier is not None and earlier[0] != value[0]:
                        raise Skip(
                            f"two blocks write {name}{list(index)} with different values, so the "
                            f"result depends on the order the grid runs in"
                        )
                    target[index] = value
            padded = padded or block._tracking
    return _Run(stores, padded)


def equivalence_report(
    doc: PkirDoc,
    group: Group,
    graph: GraphDoc,
    plan: PlanDoc,
    display: str,
    lines: LineMap,
) -> EquivalenceResult:
    """Decide `V-EQUIV` for one region, or say why it was not decided.

    Never raises: a region outside the covered class comes back `skipped` with the reason, which is
    the one thing a caller must not read as a pass.
    """

    kinds = tuple(group_kinds(graph, group))
    if kinds not in COVERED_PATTERNS:
        return _pad_neutrality_only(doc, group, graph, display, lines, kinds)
    if plan.rewrites:
        rules = ", ".join(sorted(rule.rule for rule in plan.rewrites))
        return _skipped(
            f"the plan declares rewrite(s) {rules}, whose host-side transform of the group's "
            f"inputs this check does not model"
        )
    boundary = set(group_inputs(graph, plan, group)) | set(group_outputs(graph, plan, group))
    missing = sorted(boundary - set(doc.tensors))
    if missing:
        return _skipped(
            f"the region does not declare the group's boundary tensor(s) {missing}, which is G1's "
            f"S-CAPABILITY rather than an equivalence fact"
        )
    candidates = _instances(doc, graph, group)
    if not candidates:
        return _skipped(f"no shape satisfying assume {list(doc.assume)} could be constructed")
    declined: list[str] = []
    for instance, label in candidates:
        alg = Algebra()
        try:
            # The reference first: it is the cheaper half, and an instance whose extents it cannot
            # take is declined before the body is interpreted at all.
            env: dict[str, int | float] = {**tile_env(doc), **instance}
            expected = _reference(doc, graph, group, plan, env, alg)
            run = _interpret(doc, instance, alg)
            _compare(doc, graph, group, plan, instance, alg, expected, run.stores)
        except Skip as exc:
            declined.append(f"{label} shape {_spell(instance)}: {exc}")
            continue
        except Mismatch as exc:
            return EquivalenceResult(
                status="differs",
                reason=exc.message,
                instance=instance,
                diagnostics=[
                    _diag(
                        doc,
                        group,
                        display,
                        lines,
                        exc.path,
                        exc.message,
                        exc.where,
                        # The repair leads, so it survives `Diagnostic`'s own 300-character cut
                        # even when the message's residual had to be shortened to make room.
                        (f"{exc.repair}. " if exc.repair else "")
                        + "Compare the step against its op's reference in "
                        "`nomad.reference.block`; the shape above is small enough to work by hand",
                    )
                ],
                declined=tuple(declined),
            )
        return EquivalenceResult(
            status="agrees",
            reason=(
                f"the region computes its {'->'.join(kinds)} reference exactly at {label} shape "
                f"{_spell(instance)}; agreement at one instance is not a proof for every shape"
            ),
            instance=instance,
            diagnostics=[],
            declined=tuple(declined),
            pad_neutral=_spell(instance) if run.padded else None,
        )
    return EquivalenceResult(
        status="skipped",
        reason=declined[0] if declined else "no instance of this region could be interpreted",
        instance=None,
        diagnostics=[],
        declined=tuple(declined),
    )


def _pad_neutrality_only(
    doc: PkirDoc,
    group: Group,
    graph: GraphDoc,
    display: str,
    lines: LineMap,
    kinds: tuple[str, ...],
) -> EquivalenceResult:
    """For a pattern with no symbolic reference: check the region's padding, decide nothing else.

    This is why the pad-neutrality check is worth having separately. Attention has no reference this
    module can compare against -- a softmax subtracts its row max, and with `exp` uninterpreted
    either spelling of the reference would falsely reject the other -- so `V-EQUIV` proper declines
    it. Pad neutrality needs no reference at all: it asks only whether a valid output element
    depends on a source position the caller never supplied, which is a property of the region's own
    index maps. So the body is still interpreted, and the one question that *is* decidable is
    decided. The status stays `skipped`, because equivalence was not decided and a caller must
    never read this as a pass; `pad_neutral` is where the narrower fact is recorded.
    """

    covered = "; ".join(" -> ".join(key) for key in sorted(COVERED_PATTERNS))
    undecided = f"group covers {' -> '.join(kinds) or '(no ops)'}, and V-EQUIV decides {covered}"
    declined: list[str] = []
    for instance, label in _instances(doc, graph, group):
        alg = Algebra()
        try:
            run = _interpret(doc, instance, alg)
        except Skip as exc:
            declined.append(f"{label} shape {_spell(instance)}: {exc}")
            continue
        except Mismatch as exc:
            return EquivalenceResult(
                status="differs",
                reason=exc.message,
                instance=instance,
                diagnostics=[
                    _diag(
                        doc,
                        group,
                        display,
                        lines,
                        exc.path,
                        exc.message,
                        exc.where,
                        (
                            f"{exc.repair}, or narrow the rectangle so `pad: zero` is not needed. "
                            if exc.repair
                            else ""
                        )
                        + "`pad: zero` is sound only while the padded lane is still zero where it "
                        "is summed; no store `mask: true` can undo a contamination that arrives "
                        "along the reduction axis rather than beside it",
                    )
                ],
                declined=tuple(declined),
            )
        if not run.padded:
            declined.append(
                f"{label} shape {_spell(instance)}: no `pad: zero` read fell outside an extent, "
                f"so this instance did not exercise the padding"
            )
            continue
        return EquivalenceResult(
            status="skipped",
            reason=(
                f"{undecided}. Its padding *was* decided: at {label} shape {_spell(instance)} no "
                f"`pad: zero` lane reaches an additive accumulation carrying a non-zero value, so "
                f"no valid output element depends on a source position outside its tensor"
            ),
            instance=instance,
            diagnostics=[],
            declined=tuple(declined),
            pad_neutral=_spell(instance),
        )
    return EquivalenceResult(
        status="skipped",
        reason=undecided,
        instance=None,
        diagnostics=[],
        declined=tuple(declined),
    )


def _skipped(reason: str) -> EquivalenceResult:
    return EquivalenceResult(status="skipped", reason=reason, instance=None, diagnostics=[])


def verify_equivalence(
    doc: PkirDoc,
    group: Group,
    graph: GraphDoc,
    plan: PlanDoc,
    display: str,
    lines: LineMap,
) -> list[Diagnostic]:
    """`V-EQUIV` diagnostics for one region: one when it provably differs, none otherwise.

    An empty list means *either* "agrees at the probed instance" *or* "outside the covered class".
    Use `equivalence_report` when the caller needs to tell those apart, which it should.
    """

    return equivalence_report(doc, group, graph, plan, display, lines).diagnostics
