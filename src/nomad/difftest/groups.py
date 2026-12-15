"""G4: differential-test one lowered group against its PyTorch reference.

A group's reference is the composition of its ops' references (agent-contract §3); the table of
them lives in `nomad.reference.block.GROUP_REFERENCES`, keyed by the op *kinds* the group covers.
This module turns one into a runnable case: it builds the group's inputs from the graph's tensor
shapes under one shape binding, calls the candidate with them, and compares.

**Input arity is the region's, not the harness's.** The `single` linear region's host entry is
`f(x, w)`; the fused `norm_gemm` region's is `f(x, g, w)`, because the RMSNorm gain is a third
input. The harness therefore never assumes two: a case's positional arguments are the group's
inputs in graph order (`nomad.graph.static.group_inputs`), which is the order every lowering's host
entry takes them, and a lowered artifact that *declares* its inputs (`LoweredKernel.inputs`, a tuple
of names) is asked and cross-checked rather than guessed at. An artifact whose declared arity
disagrees with the group's is reported as a `D-CRASH`-shaped result instead of being called with the
wrong number of tensors.

The shape bindings come from `task.yaml` (`shape_sets`), not from the lowering, so a wider tile or a
different schedule is tested over the same block shapes.

**The tolerance is per-pattern and derived, not a constant.** `ATOL + RTOL * |ref|` only works when
every error term is proportional to the result. For a region whose realization must round an fp32
intermediate into a lower-precision MMA operand -- which the fused `norm_gemm` must and the unfused
GEMM need not -- one term is proportional to the *operands* instead, and survives cancellation in
the result. `GROUP_ATOL` carries that floor per fusion pattern, computed from the case's own
operands; `docs/tolerances.md` derives it and shows what it does and does not still catch.

Both backends compare against the **same** reference; only the way the candidate is run differs:
`run_group` calls the built CUDA extension on the GPU, `run_group_nki` calls
`LoweredNkiKernel.simulate()` on the CPU (portability contract §6). A result from the simulator is
therefore a real correctness verdict, but not a measurement on silicon.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import torch

from nomad.difftest.harness import ShapeResult, compare
from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.graph.static import group_inputs, group_kinds, group_outputs
from nomad.pkir.expr import try_eval
from nomad.reference.block import DEFAULT_EPS, GROUP_BASELINES, GROUP_REFERENCES, rmsnorm

#: The closeness rule of docs/pkir-spec.md §8, `|y - ref| <= ATOL + RTOL * |ref|`. `RTOL` bounds
#: every error term that is *proportional to the result*: the declared `rsqrt` accuracy
#: (`capabilities.transcendental.max_rel_error`, 1e-3 on sm86 and trn2, applied coherently to a
#: whole row) and the two f16 output roundings, the candidate's and the oracle's (2 * U16). That
#: budget is 1.98e-3, so 2e-2 covers it ten times over. `ATOL` bounds what is left, and what is
#: left is *not* proportional to the result -- see `GROUP_ATOL` and docs/tolerances.md.
ATOL = RTOL = 2e-2

#: Unit roundoff (half an ulp, relative) of the formats a region's realization computes in.
U16 = 2.0**-11
U32 = 2.0**-24

#: Attribute a lowered artifact may carry to state its host entry's positional inputs, one name per
#: argument (`("x", "w")` for the tiled GEMM, `("x", "g", "w")` for the fused RMSNorm -> GEMM). The
#: harness asks for it; a lowering that does not declare it is read off the generated host entry
#: instead, and failing that taken at the group's arity.
INPUTS_ATTR = "inputs"


class GroupCaseError(ValueError):
    """The group is not covered by the v0 G4 adapter."""


@dataclass(frozen=True)
class GroupCase:
    """One shape's worth of a group's differential test."""

    shape_id: str
    names: tuple[str, ...]  # the graph tensor each positional argument carries
    inputs: tuple[torch.Tensor, ...]  # the candidate's positional arguments, in host-entry order
    #: The oracle. One tensor for a single-output region (the fp32 reference, rounded to the
    #: activation dtype once); a tuple for a region whose op declares several outputs, one per
    #: output in graph order -- the attention head `split` is the only such region today.
    reference: torch.Tensor | tuple[torch.Tensor, ...]
    baseline: Callable[..., Any] | None  # eager fp16 latency baseline, options bound
    atol_floor: float = 0.0  # `GROUP_ATOL`: the absolute error this realization cannot avoid
    #: The shape binding this case was built under, by the graph's own param names. Carried so that
    #: an artifact declaring a trailing *shape param* -- the head `split`'s `(qkv, B, H)`, because
    #: `[B*S, parts*D]` determines neither -- can have it resolved **by exact name**. Never used to
    #: fill a tensor argument, and never matched approximately: see `_call_args`.
    binding: dict[str, int] = field(default_factory=dict)

    @property
    def arity(self) -> int:
        """How many *tensors* the group feeds its candidate. Shape params are not counted here."""
        return len(self.inputs)


def shape_bindings(task: dict[str, Any]) -> list[dict[str, int]]:
    shapes = task.get("shape_sets", {}).get(task.get("shapes"), [])
    return [{str(k): int(v) for k, v in binding.items()} for binding in shapes]


#: A generated host entry: `torch::Tensor NAME(torch::Tensor a, torch::Tensor b)` (CUDA) or
#: `def NAME(a, b)` (NKI). Used only to *read back* the arity a lowering already emitted.
def _entry_pattern(function: str) -> re.Pattern[str]:
    name = re.escape(function)
    return re.compile(rf"(?:torch::Tensor\s+{name}|def\s+{name})\s*\(([^)]*)\)")


def entry_inputs(kernel: Any) -> tuple[str, ...] | None:
    """The host entry's parameter names, read off the source a lowering generated.

    A fallback for an artifact that does not declare `inputs`: the arity is already a fact of the
    emitted entry point, so it can be read rather than assumed. Returns `None` when there is no
    source, no entry point name, or nothing that parses -- never a guess.
    """
    source = getattr(kernel, "source", None)
    function = getattr(kernel, "function", None)
    if not isinstance(source, str) or not isinstance(function, str) or not function:
        return None
    match = _entry_pattern(function).search(source)
    if match is None:
        return None
    names: list[str] = []
    for argument in match.group(1).split(","):
        words = argument.replace("*", " ").replace("&", " ").split()
        if not words:
            return None  # an empty or unparsable parameter: report nothing rather than a bad arity
        names.append(words[-1])
    return tuple(names)


def kernel_inputs(kernel: Any) -> tuple[str, ...] | None:
    """The input names a lowered artifact states, or `None` when it states none.

    The kernel knows its own host entry; the harness asks rather than inferring the arity from the
    group's id. An explicit `inputs` attribute wins; otherwise the entry point's own parameter list
    is read back out of the generated source. `None` means "not stated", which is not the same as
    "no inputs" and must never be read as an arity of zero.
    """
    declared = getattr(kernel, INPUTS_ATTR, None)
    if declared is not None and not isinstance(declared, (str, bytes)):
        try:
            return tuple(str(name) for name in declared)
        except TypeError:
            return None
    return entry_inputs(kernel)


def _shape(tensor_shape: list[Any], env: dict[str, int]) -> tuple[int, ...]:
    out: list[int] = []
    for part in tensor_shape:
        value = try_eval(str(part), env)
        if value is None:
            raise GroupCaseError(f"cannot evaluate shape component {part!r} with {env}")
        out.append(int(value))
    return tuple(out)


def _inputs(
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    binding: dict[str, int],
    *,
    device: str,
    seed: int,
) -> tuple[tuple[str, ...], tuple[torch.Tensor, ...]]:
    """The group's inputs in graph order, drawn from one generator so a shape is reproducible."""
    names = tuple(group_inputs(graph, plan, group))
    generator = torch.Generator(device=device).manual_seed(seed)
    tensors: list[torch.Tensor] = []
    for name in names:
        shape = _shape(graph.tensors[name].shape, binding)
        tensors.append(torch.randn(*shape, dtype=torch.float16, device=device, generator=generator))
    return names, tuple(tensors)


def _shape_id(inputs: tuple[torch.Tensor, ...]) -> str:
    """`128x1024x3072` for `f(x[128,1024], w[3072,1024])`.

    The activation's full shape, then each later input's leading extent: every independent extent
    once, and for a two-input linear region exactly the `MxKxN` spelling G4 has always used.
    """
    extents = list(inputs[0].shape) if inputs else []
    extents += [tensor.shape[0] for tensor in inputs[1:] if tensor.dim()]
    return "x".join(str(int(extent)) for extent in extents)


def _eps(graph: GraphDoc, group: Group) -> float:
    """The `eps` the group's rmsnorm declares, or the reference default."""
    for op_id in group.ops:
        op = graph.op(op_id)
        if op.kind != "rmsnorm":
            continue
        declared = (op.model_extra or {}).get("eps")
        if declared is not None:
            return float(declared)
    return DEFAULT_EPS


def _head_axes(
    graph: GraphDoc, plan: PlanDoc, group: Group, binding: dict[str, int]
) -> dict[str, int]:
    """`{"batch": B, "heads": H}` for a `layout` group whose input is the flat activation.

    The split direction's oracle is under-determined by its input: `[B*S, parts*D]` names neither
    the batch nor the head count, which is the same reason the lowered host entry takes them as
    arguments. They are read off the group's declared *output* shape -- `[B, H, S, D/H]` in the
    graph, evaluated under this binding -- so they are facts of the document rather than a
    convention invented at the G4 boundary. Returns `{}` for the merge direction, which needs
    nothing: `[B, H, S, Dh]` carries its whole geometry.
    """
    inputs = group_inputs(graph, plan, group)
    if len(inputs) != 1 or len(graph.tensors[inputs[0]].shape) != 2:
        return {}
    for name in group_outputs(graph, plan, group):
        shape = _shape(graph.tensors[name].shape, binding)
        if len(shape) == 4:
            return {"batch": int(shape[0]), "heads": int(shape[1])}
    return {}


def _gamma(n: int, u: float) -> float:
    """Higham's `gamma_n = n*u / (1 - n*u)`: `n` chained roundings at unit roundoff `u`."""
    return n * u / (1.0 - n * u) if n * u < 1.0 else float("inf")


def norm_gemm_atol(
    x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, *, eps: float = DEFAULT_EPS
) -> float:
    """The absolute error a *correct* fused RMSNorm -> GEMM realization cannot avoid, bounded.

    The oracle (`reference.block.group_norm_gemm`) keeps the normalized activation `h` in fp32 on
    purpose: a fused region never materializes it, so rounding it in the oracle would hold the
    kernel to an intermediate the fusion exists to avoid. Every realization that uses a tensor-core
    MMA must round it anyway, because the MMA takes f16 operands -- a region declaring an f32
    operand tile is a G1 `S-CAPABILITY` rejection, so this is not a choice the lowering makes. For
    one output element the candidate therefore computes

        sum_k fl16(h_ik) * w_jk    where the oracle computes    sum_k h_ik * w_jk

    with `fl16(h) = h * (1 + d)`, `|d| <= U16`, one rounding per term, and sums the products in an
    fp32 accumulator (at worst `gamma_K(U32)` over the chain of K adds). So for every element

        |y_ij - ref_ij| <= (U16 + gamma_K(U32)) * sum_k |h_ik| |w_jk|  +  (terms RTOL covers)

    -- Higham, *Accuracy and Stability of Numerical Algorithms* 2nd ed. Lemma 3.1, applied to an
    operand rounded once *before* the dot product rather than during it.

    The point is what the bound is proportional to. `sum_k |h_ik| |w_jk|` is a property of the
    operands, not of the result: a dot product whose terms cancel still carries the full
    quantization of its operands, so at K = 1024 with unit-variance operands this is ~0.35 while
    `|ref_ij|` can be ~0. No constant `ATOL` can be right, because the term scales with the operand
    magnitudes and with K. The unfused GEMM needs none of this: its operands arrive from memory
    already in f16, so it has no operand-quantization term and its error really is relative.

    `max` over the output tile is the right scalarization, because `compare` takes a scalar and it
    must cover every element. Per-element would be tighter for data whose rows differ wildly in
    scale; over these shape bindings it is within 25%. docs/tolerances.md carries the full
    derivation, the measured evidence and the probabilistic alternative that was not taken.
    """
    h = rmsnorm(x.float(), g.float(), eps=eps)
    worst = float((h.abs() @ w.float().abs().T).max())  # max_ij sum_k |h_ik| |w_jk|
    return (U16 + _gamma(int(x.shape[-1]), U32)) * worst


def sdpa_atol(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = False) -> float:
    """The absolute error a *correct* online-softmax attention realization cannot avoid, bounded.

    Same shape of argument as `norm_gemm_atol`, same cause: the oracle
    (`reference.block.group_sdpa`) keeps the softmax weights `P` in fp32, because a fused region
    never materializes them, while every tensor-core realization must round `P` into an f16 MMA
    operand before `P @ V`. The realization's two reductions are *not* symmetric about this -- the
    running row sum `l` is accumulated from the fp32 scores and the numerator from the f16
    operand -- which is exactly what flash-attention does and what the region declares. So for one
    output element, with `|fl16(P) - P| <= U16 * P`, `P >= 0`, and an fp32 accumulator over the
    key axis,

        |o_id - ref_id| <= (U16 + gamma_S(U32)) * sum_j P_ij |V_jd| / l_i   (+ terms RTOL covers)

    The difference from `norm_gemm_atol` is in what that sum is proportional to, and it is a
    structural one worth stating rather than a smaller constant. There, the weights are arbitrary
    operand magnitudes, so the term grows with the reduction length and no constant can be right.
    Here `sum_j P_ij / l_i == 1` by construction, so the bound is a *softmax-weighted mean of
    |V|* -- bounded by `max |V|` however long the key axis is, and smaller the more attention
    spreads. Over the block's bindings it comes out at 7e-4 to 1.7e-3, i.e. more than ten times
    below `ATOL`, so this pattern's floor **raises nothing and changes no verdict**. It is
    recorded anyway because a tolerance that was derived is checkable and a constant that happens
    to pass is not: if a future schedule rounds something else, or a longer key axis moves the
    `gamma_S(U32)` term, this function says so instead of the suite quietly still passing.

    What it does *not* catch, per docs/tolerances.md §7.5: `ATOL` sits ~12x above this floor, so
    there is a band in which a genuine precision defect at a heavily cancelled output element
    would pass. What holds that band is not the tolerance -- it is G1 refusing a region that
    declares an f16 accumulator (`S-CAPABILITY` on the declared fp32 tiers) and the source-level
    obligations the lowering tests pin. The tolerance is the last line, not the first.

    `causal` is accepted to mirror `group_sdpa`'s signature; it only ever *lowers* the bound (a
    masked position contributes nothing to either side), so the unmasked weights are a safe
    envelope and are what this returns.
    """
    scale = q.shape[-1] ** -0.5
    scores = (q.float() @ k.float().transpose(-2, -1)) * scale
    weights = scores.softmax(-1)  # the oracle's own weights: already divided by `l`
    worst = float((weights @ v.float().abs()).max())  # max_id sum_j P_ij |V_jd| / l_i
    return (U16 + _gamma(int(q.shape[-2]), U32)) * worst


#: Fusion pattern -> the absolute floor *that pattern's realization* provably needs, derived from
#: the case's own operands. Same keys and argument order as `GROUP_REFERENCES`. A pattern absent
#: here has no operand-quantization term and keeps `ATOL` alone; a pattern present here is one
#: whose realization must round an intermediate the oracle deliberately keeps in fp32, and the
#: floor is how much that costs. The floor only ever *raises* a caller's `atol` (`max` in
#: `_run_case`): it is what a correct realization cannot do better than, so asking for less is a
#: false failure, not a stricter test. A floor below `ATOL` therefore changes no verdict -- see
#: `sdpa_atol`, which is recorded precisely so that it is checked rather than assumed.
GROUP_ATOL: dict[tuple[str, ...], Callable[..., float]] = {
    ("rmsnorm", "linear"): norm_gemm_atol,
    ("sdpa",): sdpa_atol,
}


def group_case(
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    binding: dict[str, int],
    *,
    device: str = "cuda",
    seed: int = 0,
) -> GroupCase:
    """Build one group's differential-test case under one shape binding.

    `device` is where the inputs and the reference are built: `cuda` for a lowered extension, `cpu`
    for the NKI simulator or a CPU stand-in. The seed and the reference are identical either way.
    """
    kinds = tuple(group_kinds(graph, group))
    reference = GROUP_REFERENCES.get(kinds)
    if reference is None:
        covered = "; ".join(" -> ".join(key) for key in GROUP_REFERENCES)
        raise GroupCaseError(
            f"group {group.id!r} covers {' -> '.join(kinds) or '(no ops)'}, which has no group "
            f"reference in nomad.reference.block; G4 covers {covered}"
        )
    names, inputs = _inputs(graph, plan, group, binding, device=device, seed=seed)
    options: dict[str, Any] = {"eps": _eps(graph, group)} if "rmsnorm" in kinds else {}
    if "layout" in kinds:
        options |= _head_axes(graph, plan, group, binding)
    try:
        expected = reference(*inputs, **options)
    except (RuntimeError, TypeError) as exc:
        raise GroupCaseError(
            f"group {group.id!r}: its reference rejected inputs "
            f"{[tuple(t.shape) for t in inputs]}: {exc}"
        ) from exc
    eager = GROUP_BASELINES.get(kinds)
    floor = GROUP_ATOL.get(kinds)
    return GroupCase(
        shape_id=_shape_id(inputs),
        names=names,
        inputs=inputs,
        reference=expected,
        baseline=partial(eager, **options) if eager is not None else None,
        atol_floor=floor(*inputs, **options) if floor is not None else 0.0,
        binding=dict(binding),
    )


def linear_case(
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    binding: dict[str, int],
    *,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Return `(x, w, reference, shape_id)` for one single-linear group.

    Kept as the two-input spelling the pre-v0.2 harness and its tests use; `group_case` is the
    general form and the only one the gate calls.
    """
    if tuple(group_kinds(graph, group)) != ("linear",):
        raise GroupCaseError(
            f"group {group.id!r} is not a single linear; use group_case for a fused region"
        )
    op = graph.op(group.ops[0])
    if len(op.in_) != 2 or len(op.out_) != 1:
        raise GroupCaseError(f"linear {op.id!r} must have two inputs and one output")
    y_shape = _shape(graph.tensors[op.out_[0]].shape, binding)
    case = group_case(graph, plan, group, binding, device=device)
    x, w = case.inputs
    if x.dim() != 2 or w.dim() != 2 or len(y_shape) != 2:
        raise GroupCaseError("G4 v0 supports 2-D linear regions only")
    m, k = tuple(x.shape)
    n, k_w = tuple(w.shape)
    if k_w != k or y_shape != (m, n):
        raise GroupCaseError(
            f"linear shapes disagree: x{tuple(x.shape)}, w{tuple(w.shape)}, y{y_shape}"
        )
    return x, w, case.reference, "x".join(str(v) for v in (m, k, n))


def _call_args(
    case: GroupCase, declared: tuple[str, ...] | None, group: Group
) -> tuple[tuple[Any, ...], str | None]:
    """The candidate's positional arguments, or an explanation of why they cannot be built.

    An artifact that declares no `inputs` is called with the group's tensors, as it always was.
    One that declares them is taken at its word, in two parts:

    * the leading `case.arity` arguments are the group's tensors **positionally**, which is the
      existing contract -- the GEMM templates declare role names (`("x", "w")`) rather than graph
      tensor names (`("h", "w_qkv")`), so resolving tensors by name would break three templates
      that are correct today;
    * anything beyond them is a **shape param**, resolved against this case's binding **by exact
      name**. The head `split` declares `(qkv, B, H)` because `[B*S, parts*D]` determines neither.

    An extra the binding does not name is refused, naming it. There is deliberately no fallback to
    positional order and no near-matching: `split` and `merge` share a kind without sharing a
    function, and filling an argument by convention is how a confident wrong oracle gets built.
    """
    if declared is None:
        return case.inputs, None
    if len(declared) < case.arity:
        return (), (
            f"group {group.id!r} has {case.arity} inputs {list(case.names)} but its lowered "
            f"artifact declares only {len(declared)} ({list(declared)}); refusing to call it "
            f"with the wrong arity"
        )
    extras = declared[case.arity :]
    unknown = [name for name in extras if name not in case.binding]
    if unknown:
        return (), (
            f"group {group.id!r}: its lowered artifact declares {list(declared)}, whose trailing "
            f"argument(s) {unknown} are not shape params of this binding "
            f"{sorted(case.binding)}; a trailing argument past the group's {case.arity} tensor(s) "
            f"is resolved by exact param name, never by position"
        )
    return (*case.inputs, *(int(case.binding[name]) for name in extras)), None


# `_arity_error` -- a wrapper returning only `_call_args`'s error half -- used to live here and is
# deliberately gone. Its only caller was `time_group`, which asked it whether the call was legal and
# then made a different call than the one it had just validated. A helper that answers half a
# question invites exactly that, so there is no longer a way to ask for the complaint without the
# resolution.


def _run_case(
    call: Callable[..., Any],
    case: GroupCase,
    args: tuple[Any, ...] | None = None,
    *,
    synchronize: bool,
    atol: float,
    rtol: float,
    normalize: Callable[[Any], torch.Tensor] | None = None,
) -> ShapeResult:
    """Call one candidate with the case's inputs and compare; a crash is a result, not an error.

    The absolute tolerance is `max(atol, case.atol_floor)`: a caller may ask for more than the
    region's realization provably needs, never for less (`GROUP_ATOL`).
    """
    try:
        y = call(*(case.inputs if args is None else args))
        if synchronize:
            torch.cuda.synchronize()
    except Exception as exc:
        return ShapeResult(case.shape_id, ok=False, error=f"{type(exc).__name__}: {exc}")
    tolerance = {"atol": max(atol, case.atol_floor), "rtol": rtol}
    if isinstance(case.reference, tuple):
        return _compare_many(y, case.reference, case.shape_id, normalize, **tolerance)
    if normalize is not None:
        y = normalize(y)
    return compare(y, case.reference, case.shape_id, **tolerance)


def _compare_many(
    got: Any,
    reference: tuple[torch.Tensor, ...],
    shape_id: str,
    normalize: Callable[[Any], torch.Tensor] | None,
    *,
    atol: float,
    rtol: float,
) -> ShapeResult:
    """Compare a multi-output region part by part and fold the verdicts into one row.

    A region whose op declares several outputs -- the attention head `split` declares `q`, `k`, `v`
    -- hands back one tensor per output, so a single `compare` cannot judge it. Each part is
    compared on its own and the results are folded: `ok` is the conjunction, the counts sum, and
    `worst_index` is prefixed with the index of the part it came from so a failure says *which*
    output was wrong. A candidate that returns the wrong number of parts is a shape error, which is
    what `compare` already calls a mismatch with no numeric verdict.
    """
    parts = list(got) if isinstance(got, (tuple, list)) else [got]
    if len(parts) != len(reference):
        return ShapeResult(
            shape_id,
            ok=False,
            error=f"got {len(parts)} output tensor(s), expected {len(reference)}",
        )
    folded: list[ShapeResult] = []
    for index, (part, want) in enumerate(zip(parts, reference, strict=True)):
        if normalize is not None:
            part = normalize(part)
        result = compare(part, want, shape_id, atol=atol, rtol=rtol)
        folded.append(
            result
            if result.worst_index is None
            else replace(result, worst_index=(index, *result.worst_index))
        )
    worst = max(folded, key=lambda result: result.max_abs_err)
    errors = [f"output {i}: {r.error}" for i, r in enumerate(folded) if r.error]
    return ShapeResult(
        shape_id,
        ok=all(result.ok for result in folded),
        error="; ".join(errors) or None,
        max_abs_err=worst.max_abs_err,
        mismatched=sum(result.mismatched for result in folded),
        numel=sum(result.numel for result in folded),
        worst_index=worst.worst_index,
        atol=atol if not errors else None,
        rtol=rtol if not errors else None,
    )


def _cases(
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    task: dict[str, Any],
    *,
    device: str,
) -> list[GroupCase]:
    return [
        group_case(graph, plan, group, binding, device=device) for binding in shape_bindings(task)
    ]


def run_group(
    module: Any,
    kernel: str,
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    task: dict[str, Any],
    *,
    atol: float = ATOL,
    rtol: float = RTOL,
    device: str = "cuda",
    lowered: Any = None,
) -> list[ShapeResult]:
    """Run a lowered extension function over every bound shape and compare to PyTorch.

    `lowered` is the `LoweredKernel` the module was built from; when it declares `inputs`, its
    arity is checked against the group's before the function is called.
    """
    fn = getattr(module, kernel)
    declared = kernel_inputs(lowered)
    results: list[ShapeResult] = []
    for case in _cases(graph, plan, group, task, device=device):
        args, problem = _call_args(case, declared, group)
        if problem is not None:
            results.append(ShapeResult(case.shape_id, ok=False, error=problem))
            continue
        results.append(
            _run_case(fn, case, args, synchronize=device == "cuda", atol=atol, rtol=rtol)
        )
    return results


def _as_tensor(value: Any) -> torch.Tensor:
    """Normalize whatever the NKI simulator returns (torch tensor, numpy array, 1-tuple) to CPU."""
    if isinstance(value, (tuple, list)) and len(value) == 1:
        value = value[0]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return torch.as_tensor(value)


def run_group_nki(
    kernel: Any,
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    task: dict[str, Any],
    *,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> list[ShapeResult]:
    """Run a lowered NKI region through `nki.simulate` and compare to the PyTorch reference.

    `kernel` is the `LoweredNkiKernel` of contract §6. The simulator runs on the CPU and takes no
    Neuron device, so this is a correctness verdict only: G5 on `trn2` reports an estimate, never a
    simulated latency.
    """
    simulate = getattr(kernel, "simulate", None)
    if simulate is None:
        raise GroupCaseError(
            f"the lowered kernel for {group.id!r} exposes no simulate(); G4 has no NKI oracle"
        )
    declared = kernel_inputs(kernel)
    results: list[ShapeResult] = []
    for case in _cases(graph, plan, group, task, device="cpu"):
        args, problem = _call_args(case, declared, group)
        if problem is not None:
            results.append(ShapeResult(case.shape_id, ok=False, error=problem))
            continue
        results.append(
            _run_case(
                simulate, case, args, synchronize=False, atol=atol, rtol=rtol, normalize=_as_tensor
            )
        )
    return results


def time_group(
    module: Any,
    kernel: str,
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    task: dict[str, Any],
    *,
    lowered: Any = None,
) -> list[dict[str, Any]]:
    """Time one lowered function against its group's eager fp16 baseline over the shape bindings.

    The baseline is `GROUP_BASELINES`, not the fp32 oracle: the oracle judges correctness and would
    flatter any kernel it was timed against (agent-contract §6 times against eager / SDPA /
    `torch.compile`).
    """
    from nomad.difftest.harness import time_ms

    fn = getattr(module, kernel)
    declared = kernel_inputs(lowered)
    rows: list[dict[str, Any]] = []
    for case in _cases(graph, plan, group, task, device="cuda"):
        row: dict[str, Any] = {"shape": case.shape_id}
        # `_call_args`, not `_arity_error`: the two difftest paths above both call the *resolving*
        # half, and this one used to call only the *complaining* half and then invoke `fn` with
        # `case.inputs`. For a group whose lowered artifact declares trailing shape params -- which
        # `split` and `merge` do -- that drops them, and the extension raises `TypeError:
        # split(): incompatible function arguments`. The guard stayed silent because it had nothing
        # to complain about: the arity resolves fine, the resolution was simply thrown away. So
        # `split` passed G4 byte-exact on silicon and then failed G5, in the same run.
        #
        # The baseline keeps `case.inputs` deliberately. `GROUP_BASELINES` entries are built as
        # `partial(eager, **options)` with the shape options already bound, so they take tensors
        # only; handing them the trailing extents would break the one call that currently works.
        args, problem = _call_args(case, declared, group)
        if problem is not None:
            rows.append({**row, "error": problem})
            continue
        ours = time_ms(partial(fn, *args))
        theirs = time_ms(partial(case.baseline, *case.inputs)) if case.baseline else None
        rows.append(
            {
                **row,
                "kernel_ms": ours,
                "torch_ms": theirs,
                "speedup": theirs / ours if theirs is not None and ours > 0 else None,
            }
        )
    return rows
