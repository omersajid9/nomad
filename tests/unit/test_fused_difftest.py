"""G4 for the fused RMSNorm -> QKV region: a `norm_gemm` reference and a three-input call path.

The fused region's host entry is `f(x, g, w)` -- the RMSNorm gain is a third input -- while G4 was
written around the two-input `f(x, w)` of the plain GEMM. These tests pin the two halves of closing
that gap:

1. `nomad.reference.block.group_norm_gemm` is the group reference the gate compares against, and it
   is the composition of the `rmsnorm` and `linear` op references (agent-contract §3).
2. `nomad.difftest.groups` builds a case of *the group's* arity, asks the lowered artifact what its
   host entry takes instead of assuming two, and refuses to call it when the two disagree.

**Nothing here claims the fused CUDA kernel is numerically correct.** This host has no NVIDIA
driver, so the kernel cannot execute; the faithful candidate below is a CPU stand-in that exercises
the *wiring*, and the one test that would run the real kernel carries the `gpu` marker and is
deselected here. The honest end state on this host is the `D-UNAVAILABLE` rejection at the bottom.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from nomad.devicespec.spec import load_device
from nomad.difftest.groups import (
    ATOL,
    GROUP_ATOL,
    RTOL,
    U16,
    U32,
    GroupCaseError,
    _call_args,
    entry_inputs,
    group_case,
    kernel_inputs,
    norm_gemm_atol,
    run_group,
    shape_bindings,
)
from nomad.graph.plan import PlanDoc, load_plan
from nomad.graph.schema import GraphDoc, load_graph
from nomad.harness.check import run_check
from nomad.harness.templates import kernel_doc_for_group
from nomad.harness.workspace import init_run, read_task
from nomad.lowering import lower
from nomad.pkir.models import PkirDoc
from nomad.reference.block import (
    GROUP_BASELINES,
    GROUP_REFERENCES,
    TASK_SHAPES,
    eager_norm_gemm,
    graph_attention_block,
    graph_norm_qkv,
    graph_qkv_proj,
    group_layout,
    group_norm_gemm,
    rmsnorm,
)

ROOT = Path(__file__).resolve().parents[2]
FUSED_PKIR = ROOT / "examples" / "norm_qkv.pkir.yaml"
KINDS = ("rmsnorm", "linear")


# --------------------------------------------------------------------------- helpers


def fused_run(tmp_path: Path, device: str = "sm86") -> Path:
    """A run workspace holding the worked fused region as its one group.

    The graph is `graph_norm_qkv()` -- the attention block's first two ops on their own -- so the
    plan is a single `norm_gemm` group and G1 is not stopped by the SDPA groups it still rejects.
    """
    graph_path = tmp_path / "graph.yaml"
    graph_path.write_text(yaml.safe_dump(graph_norm_qkv(), sort_keys=False), encoding="utf-8")
    run = init_run("norm_qkv", tmp_path / "run", graph_path=graph_path, device=device)
    plan = yaml.safe_load((run / "plan.yaml").read_text())
    plan["groups"] = [
        {
            "id": "norm_qkv",
            "pattern": "norm_gemm",
            "ops": ["norm", "qkv"],
            "pkir": "kernels/norm_qkv.pkir.yaml",
        }
    ]
    (run / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    for scaffolded in ("norm", "qkv"):
        (run / "kernels" / f"{scaffolded}.pkir.yaml").unlink(missing_ok=True)
    shutil.copy2(FUSED_PKIR, run / "kernels" / "norm_qkv.pkir.yaml")
    return run


def pieces(run: Path) -> tuple[Any, Any, Any, dict[str, Any]]:
    graph, _ = load_graph(run / "graph.yaml")
    plan, _ = load_plan(run / "plan.yaml")
    return graph, plan, plan.groups[0], read_task(run)


def stand_in(fn) -> SimpleNamespace:
    """A stand-in for a built extension module: one attribute, named like the PKIR kernel."""
    return SimpleNamespace(norm_qkv=fn)


# ------------------------------------------------------------- the group reference (§3)


def test_norm_gemm_reference_is_the_composition_of_its_ops() -> None:
    """`group_norm_gemm` == `linear(rmsnorm(x, g), w)`, computed in fp32 (agent-contract §3)."""
    torch.manual_seed(0)
    x = torch.randn(17, 64, dtype=torch.float16)
    g = torch.randn(64, dtype=torch.float16)
    w = torch.randn(96, 64, dtype=torch.float16)

    composed = (rmsnorm(x.float(), g.float(), eps=1e-6) @ w.float().T).to(torch.float16)
    assert torch.equal(group_norm_gemm(x, g, w, eps=1e-6), composed)


def test_norm_gemm_reference_normalizes_rows_and_applies_the_gain() -> None:
    """The row scale is `rsqrt(mean_k(x^2) + eps)` per row, and `g` scales columns of `h`."""
    x = torch.tensor([[3.0, 4.0], [0.0, 0.0]], dtype=torch.float16)
    g = torch.tensor([2.0, 5.0], dtype=torch.float16)
    w = torch.eye(2, dtype=torch.float16)
    eps = 1e-6

    y = group_norm_gemm(x, g, w, eps=eps).float()
    scale = (3.0**2 + 4.0**2) / 2  # mean of the squares of row 0
    assert y[0, 0] == pytest.approx(3.0 / (scale + eps) ** 0.5 * 2.0, rel=1e-3)
    assert y[0, 1] == pytest.approx(4.0 / (scale + eps) ** 0.5 * 5.0, rel=1e-3)
    # An all-zero row is finite only because eps is inside the rsqrt: 0 * rsqrt(eps) == 0.
    assert torch.all(y[1] == 0.0)


def test_eps_is_inside_the_rsqrt() -> None:
    """Adding eps to the reciprocal instead changes the answer; the reference adds it inside."""
    x = torch.full((1, 4), 1e-3, dtype=torch.float32)
    g = torch.ones(4)
    w = torch.eye(4)
    inside = group_norm_gemm(x, g, w, eps=1.0)[0, 0].item()
    outside = (x * (1.0 / x.pow(2).mean(-1, keepdim=True).sqrt() + 1.0))[0, 0].item()
    assert inside == pytest.approx(1e-3 / (1e-6 + 1.0) ** 0.5, rel=1e-6)
    assert inside != pytest.approx(outside, rel=1e-3)


def test_the_catalog_pattern_has_a_reference_and_a_baseline() -> None:
    """A fused group is difftestable only if its op kinds key both tables."""
    assert GROUP_REFERENCES[KINDS] is group_norm_gemm
    assert GROUP_BASELINES[KINDS] is eager_norm_gemm


def test_the_timing_baseline_is_eager_fp16_not_the_fp32_oracle() -> None:
    """G5 times against eager (§6). The oracle would flatter any kernel measured against it."""
    torch.manual_seed(0)
    x = torch.randn(8, 32, dtype=torch.float16)
    g = torch.randn(32, dtype=torch.float16)
    w = torch.randn(16, 32, dtype=torch.float16)
    assert eager_norm_gemm(x, g, w).dtype == torch.float16
    # Same math, different precision: close, but not the same tensor.
    assert torch.allclose(
        eager_norm_gemm(x, g, w).float(), group_norm_gemm(x, g, w).float(), atol=2e-2
    )


# ------------------------------------------------------------------- the G4 call path


def test_group_case_has_the_regions_three_inputs(tmp_path) -> None:
    """The case's arity is the group's, and its order is the host entry's `(x, g, w)`."""
    run = fused_run(tmp_path)
    graph, plan, group, _ = pieces(run)
    case = group_case(graph, plan, group, {"M": 64, "N": 192, "K": 128}, device="cpu")

    assert case.names == ("x", "g", "w_qkv")
    assert case.arity == 3
    assert [tuple(t.shape) for t in case.inputs] == [(64, 128), (128,), (192, 128)]
    assert tuple(case.reference.shape) == (64, 192)
    assert case.reference.dtype == torch.float16


def test_group_case_uses_the_graphs_declared_eps(tmp_path) -> None:
    """`eps` comes from the graph's rmsnorm op, not from a constant in the harness."""
    run = fused_run(tmp_path)
    graph, plan, group, _ = pieces(run)
    binding = {"M": 8, "N": 24, "K": 16}
    case = group_case(graph, plan, group, binding, device="cpu")
    declared = float((graph.op("norm").model_extra or {})["eps"])

    assert declared == 1.0e-6
    expected = group_norm_gemm(*case.inputs, eps=declared)
    assert torch.equal(case.reference, expected)
    # A different eps would give a different reference, so the gate really reads the graph.
    assert not torch.equal(case.reference, group_norm_gemm(*case.inputs, eps=1.0))


def test_run_group_calls_a_three_input_kernel_and_accepts_a_faithful_one(tmp_path) -> None:
    """The whole call path, on the CPU: three tensors in, one compared result out per shape."""
    run = fused_run(tmp_path)
    graph, plan, group, task = pieces(run)
    seen: list[int] = []

    def candidate(x, g, w):
        seen.append(len((x, g, w)))
        return group_norm_gemm(x, g, w, eps=1.0e-6)

    results = run_group(stand_in(candidate), "norm_qkv", graph, plan, group, task, device="cpu")

    assert len(results) == len(shape_bindings(task)) == 3
    assert seen == [3, 3, 3]
    assert all(result.ok and result.error is None for result in results)
    assert results[0].shape == "128x1024x1024x3072"


def test_run_group_catches_a_candidate_that_ignores_the_gain(tmp_path) -> None:
    """The comparison has teeth: dropping `g` is the bug a two-input call path cannot even see."""
    run = fused_run(tmp_path)
    graph, plan, group, task = pieces(run)

    def gainless(x, g, w):
        return group_norm_gemm(x, torch.ones_like(g), w, eps=1.0e-6)

    results = run_group(stand_in(gainless), "norm_qkv", graph, plan, group, task, device="cpu")
    assert [result.ok for result in results] == [False, False, False]
    assert all(result.mismatched > 0 and result.max_abs_err > 0 for result in results)


def test_run_group_reports_a_crash_as_a_result(tmp_path) -> None:
    """A candidate called with three tensors that only takes two is a result, not an exception."""
    run = fused_run(tmp_path)
    graph, plan, group, task = pieces(run)
    results = run_group(
        stand_in(lambda x, w: x), "norm_qkv", graph, plan, group, task, device="cpu"
    )
    assert all(not result.ok and "TypeError" in (result.error or "") for result in results)


def test_a_group_without_a_reference_is_named_not_guessed(tmp_path) -> None:
    """G4 refuses a pattern it has no reference for instead of comparing against something else.

    The pattern used to be `["norm"]` -- rmsnorm alone -- which stopped being uncovered when
    `GROUP_REFERENCES[("rmsnorm",)]` landed for the standalone norm region. The property under
    test was never about that particular gap, so it is restated over a pattern that is absent for
    a *structural* reason: a group's kinds are ordered, so `linear -> rmsnorm` is a different
    fusion pattern from the registered `rmsnorm -> linear` and must not be quietly matched to it.
    A reference that gets guessed by order would compare a normalized GEMM against a GEMM of a
    normalized input, which is a different function.
    """
    run = fused_run(tmp_path)
    graph, plan, group, _ = pieces(run)
    group.ops = ["qkv", "norm"]  # kinds `("linear", "rmsnorm")`: the registered pattern, reversed
    assert ("linear", "rmsnorm") not in GROUP_REFERENCES, "this test needs an uncovered pattern"
    with pytest.raises(GroupCaseError, match="no group reference") as info:
        group_case(graph, plan, group, {"M": 8, "N": 24, "K": 16}, device="cpu")
    # "named, not guessed": the diagnostic names the group's own pattern AND what G4 does cover
    assert "linear -> rmsnorm" in str(info.value)
    assert "rmsnorm -> linear" in str(info.value)


# ------------------------------------------- the tolerance the realization needs (G4)
#
# The first execution of this region on sm86 missed `atol = rtol = 2e-2` at 3 of 393,216 elements
# (gpu/REQUESTS.md). These pin why, and pin the shape of the answer: the fused region's realization
# must round the normalized activation into an f16 MMA operand, which costs an absolute error
# proportional to the *operands* and therefore surviving at a cancelled output, where
# `atol + rtol|ref|` has nothing left. docs/tolerances.md carries the derivation.


def test_the_absolute_floor_is_the_operand_quantization_bound() -> None:
    """`norm_gemm_atol` is `(u16 + gamma_K(u32)) * max_ij sum_k |h_ik| |w_jk|`, nothing fitted."""
    torch.manual_seed(0)
    x = torch.randn(9, 128, dtype=torch.float16)
    g = torch.randn(128, dtype=torch.float16)
    w = torch.randn(32, 128, dtype=torch.float16)

    h = rmsnorm(x.float(), g.float(), eps=1e-6)
    gamma = 128 * U32 / (1 - 128 * U32)
    expected = (U16 + gamma) * float((h.abs() @ w.float().abs().T).max())
    assert norm_gemm_atol(x, g, w, eps=1e-6) == pytest.approx(expected, rel=1e-12)
    # It is the *operands* that set it, so it grows with K at a fixed operand scale: eight times
    # the operand sum, plus the ~11% by which gamma_K grows with the fp32 accumulation depth.
    wide = norm_gemm_atol(x.repeat(1, 8), g.repeat(8), w.repeat(1, 8), eps=1e-6)
    assert 8 * expected < wide < 9 * expected


def test_the_floor_does_not_shrink_when_the_result_cancels() -> None:
    """The crux. A dot product that cancels to zero still carries its operands' quantization.

    `atol + rtol * |ref|` is at its smallest exactly where the fused region is least able to be
    accurate, which is why the 3 failing elements were the near-zero ones and not the large ones.
    """
    k = 512
    x = torch.full((1, k), 1.5, dtype=torch.float16)
    g = torch.ones(k, dtype=torch.float16)
    w = torch.ones(1, k, dtype=torch.float16)
    w[0, ::2] = -1.0  # sum_k h_k w_k == 0 exactly, while sum_k |h_k| |w_k| == k * |h|

    ref = group_norm_gemm(x, g, w, eps=1e-6)
    cancelled = float(ref.abs().max())
    assert cancelled < 1e-5  # the oracle cancels to (almost exactly) zero
    assert ATOL + RTOL * cancelled == pytest.approx(ATOL)  # so the tolerance is just `ATOL`
    # The floor, meanwhile, is `u16 * sum_k |h_k| |w_k|` = `u16 * 512 * 1.0` = 0.25, thirteen times
    # the constant it replaces -- set by the operands, which cancellation does not touch.
    assert norm_gemm_atol(x, g, w, eps=1e-6) > 12 * ATOL


def test_the_floor_covers_the_f16_operand_rounding_and_nothing_more(tmp_path) -> None:
    """A candidate that rounds `h` once passes; twice the floor's worth of error still fails.

    The candidate is the emitted algorithm's one numerical choice -- round the normalized
    activation into the f16 operand tile -- replayed on the CPU at the binding that failed on the
    GPU. At `2e-2` it misses on some elements, as the hardware did; at the derived floor it passes,
    and the floor is still small enough to reject a realization twice as inaccurate.
    """
    run = fused_run(tmp_path)
    graph, plan, group, task = pieces(run)
    task = {**task, "shape_sets": {"k1024": [{"M": 128, "N": 3072, "K": 1024}]}, "shapes": "k1024"}

    def rounds_h_once(x, g, w):
        h = rmsnorm(x.float(), g.float(), eps=1.0e-6).half()  # the one rounding the MMA forces
        return (h.float() @ w.float().T).half()

    case = group_case(graph, plan, group, {"M": 128, "N": 3072, "K": 1024}, device="cpu")
    assert case.atol_floor > ATOL
    strict = run_group(
        stand_in(rounds_h_once), "norm_qkv", graph, plan, group, task, device="cpu", atol=0.0
    )
    assert [result.ok for result in strict] == [True]  # a floor: `atol=0` cannot lower it
    assert float(strict[0].max_abs_err) <= case.atol_floor  # the bound is not exceeded
    assert strict[0].mismatched == 0

    # The same candidate against the old constant: this is the failure gpu/REQUESTS.md filed.
    ref = case.reference.float()
    y = rounds_h_once(*case.inputs).float()
    missed = ~torch.isclose(y, ref, atol=ATOL, rtol=RTOL)
    assert int(missed.sum()) > 0, "the 2e-2 constant was not the thing that failed"
    # ... and it misses at the cancelled elements, not the large ones (the GPU's worst element, at
    # `max_abs_err`, was not among its 3 mismatches either).
    assert float(ref[missed].abs().max()) < float(ref.abs().max()) / 50

    # The floor is a bound, not a blanket: at a cancelled element it still rejects twice as much.
    flat = ref.abs().argmin()
    worst = y.clone().flatten()
    worst[flat] = ref.flatten()[flat] + 2 * (case.atol_floor + RTOL * float(ref.flatten()[flat]))
    assert not torch.isclose(worst.view_as(ref), ref, atol=case.atol_floor, rtol=RTOL).all(), (
        "the floor admits an element twice as far out as it bounds"
    )


def test_only_a_region_that_must_round_an_intermediate_gets_a_floor(tmp_path) -> None:
    """The unfused GEMM's operands arrive from memory already in f16, so its G4 is unchanged.

    Scoping the floor by fusion pattern is the whole reason this does not invalidate the difftests
    that already pass: a pattern with no operand-quantization term keeps `ATOL` alone.

    The membership is pinned both ways, because each direction is a separate claim. A pattern is
    *in* `GROUP_ATOL` exactly when its realization must round an intermediate the oracle keeps in
    fp32 -- `h` for the fused norm, the softmax weights `P` for the online-softmax attention
    region, both because a tensor-core MMA takes f16 operands and a region declaring an f32 operand
    tile is a G1 rejection. It is *out* when there is nothing to round, which is the unfused GEMM.
    Note that `("sdpa",)`'s floor lands an order of magnitude below `ATOL` and so raises nothing
    today; it is registered anyway so that the claim is recomputed per case rather than assumed
    (`nomad.difftest.groups.sdpa_atol`, and docs/tolerances.md §7.5 on what that band still misses).
    """
    assert ("linear",) not in GROUP_ATOL  # nothing to round: no floor, `ATOL` alone
    assert set(GROUP_ATOL) == {("rmsnorm", "linear"), ("sdpa",)}
    assert set(GROUP_ATOL) < set(GROUP_REFERENCES)

    graph_path = tmp_path / "graph.yaml"
    graph_path.write_text(yaml.safe_dump(graph_qkv_proj(), sort_keys=False), encoding="utf-8")
    run = init_run("qkv_proj", tmp_path / "linear", graph_path=graph_path, device="sm86")
    graph, _ = load_graph(run / "graph.yaml")
    plan, _ = load_plan(run / "plan.yaml")
    case = group_case(graph, plan, plan.groups[0], {"M": 64, "N": 192, "K": 128}, device="cpu")
    assert case.names == ("x", "w")
    assert case.atol_floor == 0.0


# ------------------------------------------------- the arity comes from the artifact


def test_kernel_inputs_prefers_an_explicit_declaration() -> None:
    """A lowering that declares `inputs` is authoritative; the harness asks before it assumes."""
    declared = SimpleNamespace(inputs=("x", "g", "w"), function="norm_qkv", source="")
    assert kernel_inputs(declared) == ("x", "g", "w")
    assert kernel_inputs(SimpleNamespace()) is None


def test_kernel_inputs_reads_the_generated_host_entry() -> None:
    """Undeclared, the arity is still a fact of the emitted entry point, so it is read back."""
    cuda = SimpleNamespace(
        function="norm_qkv",
        source="torch::Tensor norm_qkv(torch::Tensor x, torch::Tensor g, torch::Tensor w) {}",
    )
    nki = SimpleNamespace(function="norm_qkv", source="def norm_qkv(x, g, w):\n    pass\n")
    gemm = SimpleNamespace(
        function="qkv_proj", source="torch::Tensor qkv_proj(torch::Tensor x, torch::Tensor w) {}"
    )
    assert entry_inputs(cuda) == ("x", "g", "w")
    assert entry_inputs(nki) == ("x", "g", "w")
    assert entry_inputs(gemm) == ("x", "w")
    # Nothing to read is `None` -- "not stated", never an arity of zero.
    assert entry_inputs(SimpleNamespace(function="norm_qkv", source="// no entry here")) is None


def test_the_fused_lowering_declares_three_inputs(tmp_path) -> None:
    """The real artifact, not a stand-in: the fused template's host entry takes `(x, g, w)`."""
    pytest.importorskip("yaml")
    from nomad.devicespec.spec import load_device
    from nomad.lowering import lower
    from nomad.pkir.models import parse_pkir

    doc, diags = parse_pkir(FUSED_PKIR)
    assert diags == [] and doc is not None
    kernel = lower(doc, load_device("sm86"))
    assert kernel_inputs(kernel) == ("x", "g", "w")


def test_an_artifact_declaring_the_wrong_arity_is_not_called(tmp_path) -> None:
    """A two-input artifact under a three-input group is reported, never called with three."""
    run = fused_run(tmp_path)
    graph, plan, group, task = pieces(run)
    called = False

    def candidate(*args):
        nonlocal called
        called = True
        return args[0]

    two_input = SimpleNamespace(
        function="norm_qkv", source="torch::Tensor norm_qkv(torch::Tensor x, torch::Tensor w) {}"
    )
    results = run_group(
        stand_in(candidate),
        "norm_qkv",
        graph,
        plan,
        group,
        task,
        device="cpu",
        lowered=two_input,
    )
    assert not called
    assert all(not result.ok for result in results)
    assert "refusing to call it with the wrong arity" in (results[0].error or "")


# ---------------------------------------------------- what this host can and cannot do


def test_the_fused_region_reaches_g4_and_stops_at_d_unavailable(tmp_path) -> None:
    """The honest end state without a GPU: G0-G3 admit, G4 refuses rather than pretending.

    This is the path the whole file exists to make reachable. It must stay a rejection, not a pass:
    the fused kernel's numerics are unproven until someone runs this on the sm86 box.
    """
    if torch.cuda.is_available():  # pragma: no cover - the GPU box runs the real G4
        pytest.skip("CUDA is available here, so G4 runs for real")
    run = fused_run(tmp_path)
    for gate in ("G1", "G2", "G3"):
        code, report = run_check(run, upto=gate)
        assert code == 0, report.summary()
    assert (run / "lowered" / "norm_qkv.cu").is_file()

    code, report = run_check(run, upto="G4")
    assert code == 1
    assert report.gate == "difftest"
    assert [diag.code for diag in report.diagnostics] == ["D-UNAVAILABLE"]
    assert report.metrics["lowered"]["norm_qkv"]["source"] == "lowered/norm_qkv.cu"


def test_dropping_the_weight_transpose_is_now_caught_at_g2(tmp_path) -> None:
    """`transpose_b: false` is a semantic defect, and G2 stopped letting it through to G3.

    This test used to assert the opposite end of the ladder: that G1 and G2 both **admit**
    `transpose_b: false` and G3 refuses it as `L-TEMPLATE`, exit 2, which agent-contract §6 charges
    to us rather than to the agent. That was never a property of the defect. Dropping the transpose
    makes the region compute `x @ w` where its reference computes `x @ w.T` -- a different function
    on a non-symmetric weight -- so the only reason it reached G3 was that G2 could compare declared
    shapes and slots but not *meaning*. `V-EQUIV` closed that, and this is the honest assertion.

    §6's end-to-end coverage does not disappear with the fixture: it moves onto a region that is
    genuinely equivalent and genuinely uncoverable, which is what `L-UNSUPPORTED` reports for the
    `softmax*.pkir.yaml` family. The exit rule itself stays pinned directly by
    `test_the_lowering_exit_rule_spares_the_agent_fixable_code` below.
    """
    run = fused_run(tmp_path)
    kernel = run / "kernels" / "norm_qkv.pkir.yaml"
    doc = yaml.safe_load(kernel.read_text())
    doc["body"][6]["for"]["body"][7]["matmul"]["transpose_b"] = False
    kernel.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    code, report = run_check(run, upto="G2")
    assert code == 1, report.summary()  # the agent wrote it, so the agent fixes it: exit 1
    assert report.gate == "verify"
    assert [diag.code for diag in report.diagnostics] == ["V-EQUIV"]
    # The region, not the harness, is named -- and it is named before anything is lowered.
    assert not (run / "lowered").exists() or not any((run / "lowered").glob("*.cu"))


def test_the_lowering_exit_rule_spares_the_agent_fixable_code() -> None:
    """`L-RESOURCE` stays exit 1 -- the agent fixes it by changing tiles or placement.

    Pinned on the rule rather than end to end: every over-subscription this template can reach is
    already a G1 `S-CAPACITY` rejection, so G3 never sees it on the examples we have.
    """
    from nomad.diagnostics import Diagnostic
    from nomad.harness.check import _lower_exit_code

    def diag(code: str) -> Diagnostic:
        return Diagnostic(code=code, message="", file="k.pkir.yaml", line=1, pointer="/buffers")

    assert _lower_exit_code([diag("L-RESOURCE")], "full") == 1
    assert _lower_exit_code([diag("L-TEMPLATE")], "full") == 2
    assert _lower_exit_code([diag("L-RESOURCE"), diag("L-TEMPLATE")], "full") == 2
    # Under `gates: tests-only` G1 and G2 never ran, so a G3 failure implicates nothing.
    assert _lower_exit_code([diag("L-TEMPLATE")], "tests-only") == 1


@pytest.mark.gpu
def test_the_fused_kernel_matches_its_reference_on_the_gpu(tmp_path) -> None:
    """The real G4: build the lowered extension and difftest it. Deselected without a GPU.

    Only the `K == 1024` binding is exercised: the region pins the normalized extent with an
    `assume` (PKIR v0.2 cannot name `K` as an `elementwise` operand), so its host entry rejects any
    other `K` by design. That restriction is the region's, not this test's.

    The tolerance is `max(ATOL, GROUP_ATOL[("rmsnorm", "linear")])`: the constant `2e-2` cannot
    bound the f16 operand quantization a tensor-core realization of this region is obliged to
    commit (docs/tolerances.md). The `evidence` dict prints the whole analysis from one run -- the
    derived floor, the verdict, and whether the elements that still miss the old constant are the
    near-zero ones the derivation predicts. Paste it into gpu/REQUESTS.md.
    """
    from nomad.harness.lower import lower_workspace

    run = fused_run(tmp_path)
    artifacts, diags, _ = lower_workspace(run)
    assert diags == [], [diag.to_dict() for diag in diags]
    module = artifacts["norm_qkv"].kernel.build()

    graph, plan, group, task = pieces(run)
    binding = {"M": 128, "N": 3072, "K": 1024}
    task = {**task, "shape_sets": {"k1024": [binding]}, "shapes": "k1024"}
    case = group_case(graph, plan, group, binding)
    results = run_group(
        module,
        "norm_qkv",
        graph,
        plan,
        group,
        task,
        lowered=artifacts["norm_qkv"].kernel,
    )

    y = module.norm_qkv(*case.inputs)
    torch.cuda.synchronize()
    ref32, y32 = case.reference.float(), y.float()
    missed = ~torch.isclose(y32, ref32, atol=ATOL, rtol=RTOL)
    evidence = {
        "atol_floor": case.atol_floor,
        "atol_used": max(ATOL, case.atol_floor),
        "rtol": RTOL,
        "max_abs_err": float((y32 - ref32).abs().max()),
        "rms_abs_ref": float(ref32.pow(2).mean().sqrt()),
        "max_abs_ref": float(ref32.abs().max()),
        "mismatched_at_the_old_2e-2_constant": int(missed.sum()),
        "max_abs_ref_among_those": float(ref32[missed].abs().max()) if int(missed.sum()) else None,
        "results": [result.__dict__ for result in results],
    }
    print(f"\nG4 fused norm_qkv evidence: {evidence}")
    assert [result.ok for result in results] == [True], evidence
    if evidence["mismatched_at_the_old_2e-2_constant"]:
        # The derivation's central claim: the constant fails only where the dot product cancels.
        assert evidence["max_abs_ref_among_those"] < evidence["max_abs_ref"] / 10, evidence


# ------------------------------------------- the `layout` group reference (the block's G4 blocker)
#
# The pinned attention block went G3-admitted and then G4 `D-CRASH` x3, because `group_case` raises
# `GroupCaseError` for a pattern with no reference and `check.py` catches that as a bare exception.
# `("rmsnorm",)` landed separately; `("layout",)` is the remaining one, and it is the awkward one:
# `split` and `merge` share a kind but are inverse index maps of different arity and output count.


def _block_pieces() -> tuple[Any, Any]:
    """The attention block and a plan giving each of its six ops a group of its own."""
    graph = GraphDoc.model_validate(graph_attention_block())
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "attention_block",
            "groups": [
                {
                    "id": name,
                    "pattern": "single",
                    "ops": [name],
                    "pkir": f"kernels/{name}.pkir.yaml",
                }
                for name in ("norm", "qkv", "split", "attn", "merge", "out")
            ],
        }
    )
    return graph, plan


def _task_stub() -> dict[str, Any]:
    """A task whose one shape binding is small enough for the CPU stand-ins below."""
    return {"shapes": "s", "shape_sets": {"s": [{"B": 1, "S": 4, "D": 64, "H": 2}]}}


def test_the_split_reference_is_the_index_map_the_template_declares() -> None:
    """Checked against the formula elementwise, not against another reshape of the same reasoning.

    `split q/k/v[b, h, s, d] = qkv[b*S + s, (t*H + h)*Dh + d]`, which is also what the generated
    document's slices say -- the flat column offset is `(bn % H + t * H) * tile.k`. A distinct value
    per element means a transposed or rolled axis cannot coincidentally agree.
    """
    batch, seq, heads, head_dim, parts = 2, 3, 2, 4, 3
    qkv = torch.arange(batch * seq * parts * heads * head_dim, dtype=torch.float16).reshape(
        batch * seq, parts * heads * head_dim
    )
    got = group_layout(qkv, batch=batch, heads=heads)
    # one output per head tensor the op declares
    assert isinstance(got, tuple) and len(got) == parts
    for t, part in enumerate(got):
        assert tuple(part.shape) == (batch, heads, seq, head_dim)
        assert part.dtype == qkv.dtype  # a pure move: no conversion, hence nothing to round
        for b in range(batch):
            for h in range(heads):
                for s in range(seq):
                    for d in range(head_dim):
                        want = qkv[b * seq + s, (t * heads + h) * head_dim + d]
                        assert part[b, h, s, d] == want, (t, b, h, s, d)


def test_the_merge_reference_is_the_inverse_index_map() -> None:
    """`merge o2[b*S + s, h*Dh + d] = o[b, h, s, d]`, the other direction of the same region."""
    batch, seq, heads, head_dim = 2, 3, 2, 4
    o = torch.arange(batch * heads * seq * head_dim, dtype=torch.float16).reshape(
        batch, heads, seq, head_dim
    )
    got = group_layout(o)
    assert isinstance(got, torch.Tensor)  # one output, because the op declares one
    assert tuple(got.shape) == (batch * seq, heads * head_dim)
    assert got.dtype == o.dtype
    for b in range(batch):
        for h in range(heads):
            for s in range(seq):
                for d in range(head_dim):
                    assert got[b * seq + s, h * head_dim + d] == o[b, h, s, d], (b, h, s, d)


def test_the_split_reference_refuses_to_guess_its_shape_params() -> None:
    """`[B*S, parts*D]` names neither `B` nor `H`, so the oracle is under-determined without them.

    The same reason the lowered host entry takes `(flat, batch, heads)`. Guessing a plausible
    factorization would produce a confident wrong oracle, which is worse than no reference at all.
    """
    flat = torch.zeros(6, 24, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="determines neither"):
        group_layout(flat)
    with pytest.raises(RuntimeError, match="does not factor"):
        group_layout(flat, batch=4, heads=2)  # 6 rows do not split into 4 batches


def test_every_region_of_the_pinned_block_now_builds_a_g4_case() -> None:
    """The blocker itself: six regions, six cases, no `GroupCaseError` -- hence no `D-CRASH`.

    `group_case` raising is what G4 reported as `D-CRASH`, which reads as a harness fault rather
    than the missing reference it was. With `("rmsnorm",)` and `("layout",)` registered, every
    region of `graph_attention_block()` produces a case under the block's own first binding.
    """
    graph, plan = _block_pieces()
    binding = TASK_SHAPES["block_v0"][0]
    arities, outputs = {}, {}
    for group in plan.groups:
        case = group_case(graph, plan, group, binding, device="cpu")
        arities[group.id] = case.arity
        reference = case.reference
        outputs[group.id] = len(reference) if isinstance(reference, tuple) else 1
    assert arities == {"norm": 2, "qkv": 2, "split": 1, "attn": 3, "merge": 1, "out": 2}
    assert outputs == {"norm": 1, "qkv": 1, "split": 3, "attn": 1, "merge": 1, "out": 1}


def test_a_layout_group_takes_no_tolerance_floor() -> None:
    """A pure index map has no error terms, so it must not acquire a floor it does not need.

    `GROUP_ATOL` only ever *raises* a tolerance. A wrong index is not rounding and does not get
    smaller as the tolerance grows, so a floor here would hide the one failure mode the region
    has. The membership assertion in the floor test above is the guard; this states why.
    """
    graph, plan = _block_pieces()
    assert ("layout",) not in GROUP_ATOL
    for name in ("split", "merge"):
        group = next(g for g in plan.groups if g.id == name)
        case = group_case(graph, plan, group, TASK_SHAPES["block_v0"][0], device="cpu")
        assert case.atol_floor == 0.0


def test_a_multi_output_region_is_compared_part_by_part_and_the_failure_is_named() -> None:
    """A folded verdict must name *which* output was wrong, or a 3-output region is unreadable."""
    graph, plan = _block_pieces()
    group = next(g for g in plan.groups if g.id == "split")
    task = _task_stub()
    faithful = stand_in(lambda qkv: group_layout(qkv, batch=1, heads=2))
    results = run_group(faithful, "norm_qkv", graph, plan, group, task, device="cpu")
    assert [r.ok for r in results] == [True] * len(results), [r.error for r in results]

    def wrong_second(qkv):
        parts = list(group_layout(qkv, batch=1, heads=2))
        parts[1] = parts[1] + 1  # only `k` is wrong
        return tuple(parts)

    bad = [
        r
        for r in run_group(
            stand_in(wrong_second), "norm_qkv", graph, plan, group, task, device="cpu"
        )
        if not r.ok
    ]
    assert bad, "a wrong output must not pass"
    assert bad[0].worst_index is not None and bad[0].worst_index[0] == 1  # named: output index 1
    assert bad[0].mismatched > 0 and bad[0].numel > 0  # the counts sum over all three parts

    short = stand_in(lambda qkv: group_layout(qkv, batch=1, heads=2)[0])
    results = run_group(short, "norm_qkv", graph, plan, group, task, device="cpu")
    assert all("expected 3" in (r.error or "") for r in results), [r.error for r in results]


def test_the_split_entry_declares_shape_params_by_the_documents_own_names() -> None:
    """`(qkv, B, H)`, not `(qkv, batch, heads)`: the names are the graph's, so G4 can resolve them.

    `[B*S, parts*D]` determines neither `B` nor `H`, so the host entry is told them -- and naming
    them the way the document does is what lets the difftest resolve them against a shape binding
    by exact name instead of by a convention about argument order.
    """
    graph, plan = _block_pieces()
    group = next(g for g in plan.groups if g.id == "split")
    doc = kernel_doc_for_group(graph, plan, group, "sm86")
    artifact = lower(PkirDoc.model_validate(doc), load_device("sm86"))
    assert kernel_inputs(artifact) == ("qkv", "B", "H")
    # ... and `merge` needs none: [B, H, S, Dh] carries its whole geometry
    merge = next(g for g in plan.groups if g.id == "merge")
    merge_doc = kernel_doc_for_group(graph, merge_plan := plan, merge, "sm86")
    assert merge_plan is plan
    assert kernel_inputs(lower(PkirDoc.model_validate(merge_doc), load_device("sm86"))) == ("o",)


def test_a_declared_shape_param_is_resolved_by_name_and_an_unknown_one_is_refused() -> None:
    """The arity gap closes by *name*. A trailing argument is never filled positionally.

    That is the whole point: `split` and `merge` share a kind without sharing a function, so an
    argument supplied by convention is how a confident wrong call gets made. An extra the binding
    does not name is refused, naming it and listing what the binding does carry.
    """
    graph, plan = _block_pieces()
    group = next(g for g in plan.groups if g.id == "split")
    binding = {"B": 2, "S": 77, "D": 1024, "H": 16}
    case = group_case(graph, plan, group, binding, device="cpu")
    assert case.binding == binding and case.arity == 1  # the params are not counted as inputs

    args, problem = _call_args(case, ("qkv", "B", "H"), group)
    assert problem is None
    assert len(args) == 3 and tuple(args[0].shape) == (2 * 77, 3 * 1024)
    assert args[1:] == (2, 16)  # ints, read off the binding by name

    _, refusal = _call_args(case, ("qkv", "batch", "heads"), group)
    assert refusal is not None and "['batch', 'heads']" in refusal
    assert "never by position" in refusal
    _, short = _call_args(case, (), group)
    assert short is not None and "wrong arity" in short
    assert _call_args(case, None, group) == (case.inputs, None)  # undeclared: unchanged behaviour


def test_the_split_region_now_produces_a_real_g4_row() -> None:
    """End of the blocker: a faithful three-argument candidate is called and compared, not refused.

    Before this, `split`'s artifact declared 3 inputs against a 1-input group and G4 wrote an arity
    refusal. The candidate here is a CPU stand-in with the real signature -- this host has no NVIDIA
    driver, so it exercises the *call path*, not the kernel.
    """
    graph, plan = _block_pieces()
    group = next(g for g in plan.groups if g.id == "split")
    declared = SimpleNamespace(inputs=("qkv", "B", "H"), function="norm_qkv", source="")
    faithful = stand_in(lambda qkv, b, h: group_layout(qkv, batch=b, heads=h))
    results = run_group(
        faithful, "norm_qkv", graph, plan, group, _task_stub(), device="cpu", lowered=declared
    )
    assert results and [r.ok for r in results] == [True] * len(results), [r.error for r in results]
    assert all(r.error is None and r.numel > 0 for r in results)  # compared, not skipped
