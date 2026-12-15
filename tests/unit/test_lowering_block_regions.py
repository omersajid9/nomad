"""The two CUDA templates that complete the attention block, on CPU (runs in CI).

`lowering/cuda/split_merge.py` covers the boundary head split/merge (`single` over `layout`) and
`lowering/cuda/rmsnorm.py` the standalone two-pass RMSNorm (`single` over `rmsnorm`). Together with
`sdpa.py` they are what takes `attention_block` from "three regions have no template" to a whole
block that lowers; `test_graph_open.py` and `test_harness_workspace.py` assert that end of it, and
this file asserts the templates themselves.

Five things are checked here:

1. the regions match and emit, and the emitted device source really compiles for sm_86
   (`nvcc -ptx`, which needs no GPU);
2. the **index maps** are what `reference.block.block` means by a head split and merge. A CPU replay
   of the grid/block/thread arithmetic the kernel emits reproduces `unflatten/transpose` exactly,
   covers every element once, and leaves none unwritten. It is a replay of the *emitted algorithm*,
   not of the kernel -- the same standing caveat as `docs/tolerances.md` §4 -- but it is the only
   way to check an index map without a device, and an index map is all a layout region is;
3. `pad: zero` and `mask: true` guard the **same** axis in both templates. That is not a detail: in
   `examples/sdpa.pkir.yaml` a `pad: zero` on the *key* axis contaminated the softmax denominator of
   every query row while the store's `mask: true` only dropped padded *query* rows, and a mask on
   one axis does not undo contamination on another. Here the only ragged axis is the sequence row,
   both the read and the write guard it, and a layout region has no reduction for a padded element
   to contaminate at all;
4. the located refusals: the RMSNorm mean divisor against its `assume` pin, a lossy `cast` on a
   layout copy, and the dtype of the statistic chain;
5. the dispatcher's `L-UNSUPPORTED` arm, which is what makes all of the above *honest*: a region no
   template covers says exactly that at `/body` and still exits 2 (agent-contract §6), rather than
   falling into whichever template reduces and being told its body is malformed. The three
   `softmax*.pkir.yaml` examples keep that arm reachable, and the counterfactual -- what the
   RMSNorm matcher says about them when it is handed one -- is pinned beside it.

Correctness against the PyTorch reference is a G4 question and cannot be answered on this machine:
there is no NVIDIA driver here, so nothing in this file executes a kernel.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml

from nomad.devicespec.spec import load_device
from nomad.diagnostics import Diagnostic
from nomad.graph.plan import PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.harness.check import _lower_exit_code
from nomad.harness.lower import compile_ptx, find_nvcc, lower_run
from nomad.harness.templates import kernel_doc_for_binding, kernel_doc_for_group
from nomad.lowering import lower as lower_for
from nomad.lowering import target_for
from nomad.lowering.common import LoweringError
from nomad.lowering.cuda import lower as lower_cuda
from nomad.lowering.cuda import template_for
from nomad.lowering.cuda.rmsnorm import lower as lower_rmsnorm
from nomad.lowering.cuda.split_merge import lower as lower_layout
from nomad.pkir.expr import names as expr_names
from nomad.pkir.models import parse_pkir
from nomad.reference.block import TASK_SHAPES, BlockShape, graph_attention_block, make_inputs

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
SM86 = target_for(load_device("sm86"))

needs_nvcc = pytest.mark.skipif(find_nvcc() is None, reason="nvcc is not available on this host")

#: The block binding the templates are exercised at: `block_v0`'s first shape, whose sequence
#: length is deliberately *not* a multiple of `tile.m` (77 over 64), so the ragged edge is live.
SHAPE = BlockShape(batch=2, seq=77, d_model=1024, n_heads=16)

#: Regions no CUDA template covers, which is what keeps the `L-UNSUPPORTED` arm reachable. All
#: three reduce without an `rsqrt`, so they are exactly the documents a `reduce`-only RMSNorm arm
#: would have misrouted; `softmax_transposed` also declares a `layout` step without being one.
UNCOVERED_EXAMPLES = ("softmax.pkir.yaml", "softmax_col.pkir.yaml", "softmax_transposed.pkir.yaml")

#: For each softmax example: the axis its grid strides (so its last tile is ragged) and the axis its
#: `reduce` consumes. They are always *different* axes, and that is the whole of the pad question
#: below -- zero is neutral on the first and catastrophic on the second.
SOFTMAX_AXES = {
    "softmax.pkir.yaml": {"strided": "M", "reduced": "N"},
    "softmax_col.pkir.yaml": {"strided": "N", "reduced": "M"},
    "softmax_transposed.pkir.yaml": {"strided": "N", "reduced": "M"},
}


def unfused_plan(graph: GraphDoc) -> PlanDoc:
    """The one-group-per-op plan `nomad init --start unfused` writes."""
    return PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": graph.graph,
            "groups": [
                {
                    "id": op.id,
                    "pattern": "single",
                    "ops": [op.id],
                    "pkir": f"kernels/{op.id}.pkir.yaml",
                }
                for op in graph.ops
            ],
        }
    )


def scaffold(group_id: str) -> dict:
    """The unfused scaffold of one `attention_block` group, as `nomad scaffold` writes it."""
    graph = GraphDoc.model_validate(graph_attention_block())
    plan = unfused_plan(graph)
    doc = kernel_doc_for_group(graph, plan, plan.group(group_id), "sm86")
    assert doc is not None, group_id
    return doc


def pinned_norm() -> dict:
    """The `norm` scaffold with the repair its own G3 diagnostic asks for (see `templates.py`)."""
    doc = copy.deepcopy(scaffold("norm"))
    doc["assume"] = [f"D == {SHAPE.d_model}", *doc["assume"]]
    doc["body"][2]["elementwise"]["operand"] = float(SHAPE.d_model)
    return doc


# --------------------------------------------------------------------- routing and emission


def test_the_dispatcher_routes_each_block_region_to_its_own_template() -> None:
    """Positive discrimination: every arm names a construct the covered region must declare."""

    assert template_for(scaffold("split")) == "layout"
    assert template_for(scaffold("merge")) == "layout"
    assert template_for(scaffold("norm")) == "rmsnorm"
    assert template_for(scaffold("attn")) == "sdpa"
    assert template_for(scaffold("qkv")) == "tiled_gemm"
    assert template_for(yaml.safe_load((EXAMPLES / "norm_qkv.pkir.yaml").read_text())) == (
        "fused_norm_gemm"
    )
    # A body with no construct any template claims routes nowhere, which `lower` turns into
    # `L-UNSUPPORTED`. A softmax reduces but has no `rsqrt`, so it is not an RMSNorm region.
    assert template_for(yaml.safe_load((EXAMPLES / "softmax.pkir.yaml").read_text())) is None
    assert template_for({"body": []}) is None


@pytest.mark.parametrize("example", UNCOVERED_EXAMPLES)
def test_an_uncovered_region_reports_l_unsupported_and_exits_2(example: str, tmp_path) -> None:
    """A region no template covers says so, at `/body`, and the refusal is still charged to us.

    Run through `harness.lower.lower_run` and `harness.check._lower_exit_code` rather than read off
    the raise, because the exit code is the whole point: agent-contract §6 charges a post-G2 G3
    refusal to the harness with exit **2**, and `L-UNSUPPORTED` must not accidentally join
    `L-RESOURCE` in the agent-fixable set. The `tests-only` arm is the contract's other half --
    there G1 and G2 never ran, so a G3 refusal says nothing about the lowering.
    """

    path = tmp_path / "kernels" / "softmax.pkir.yaml"
    path.parent.mkdir()
    path.write_text((EXAMPLES / example).read_text(encoding="utf-8"), encoding="utf-8")
    doc, parse_diags = parse_pkir(path, display="kernels/softmax.pkir.yaml")
    assert parse_diags == [] and doc is not None  # the refusal below is G3's, not G0's
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "softmax",
            "groups": [
                {
                    "id": "softmax",
                    "pattern": "single",
                    "ops": ["softmax"],
                    "pkir": "kernels/softmax.pkir.yaml",
                }
            ],
        }
    )

    artifacts, diags = lower_run(tmp_path, plan, {"softmax": doc}, load_device("sm86"))
    assert artifacts == {}
    assert [d.code for d in diags] == ["L-UNSUPPORTED"]
    assert diags[0].pointer == "/body"
    assert diags[0].file == "kernels/softmax.pkir.yaml"
    assert diags[0].group == "softmax"
    assert diags[0].line > 0  # located in the document, not just named
    # It names what the region declares and what the device covers, so the reader can tell "no
    # template for this" from "this template says your body is wrong".
    assert "no CUDA template covers a region whose body declares" in diags[0].message
    assert "reduce" in diags[0].message and "sm86 covers" in diags[0].message

    assert _lower_exit_code(diags, "full") == 2
    assert _lower_exit_code(diags, "tests-only") == 1
    resource = [Diagnostic(code="L-RESOURCE", message="x", file=diags[0].file, line=1, pointer="/")]
    assert _lower_exit_code(resource, "full") == 1  # the discrimination is live, not vacuous


@pytest.mark.parametrize("example", UNCOVERED_EXAMPLES)
def test_without_the_rsqrt_discriminator_a_softmax_would_be_misdiagnosed(example: str) -> None:
    """Why the RMSNorm arm requires a `reduce` *and* an `elementwise rsqrt`, as a test.

    A softmax reduces and has no `matmul`, so a dispatcher that routed on `reduce` alone would hand
    it to `lowering/cuda/rmsnorm.py` -- which then complains about **its own** step pattern, i.e.
    accuses a perfectly well-formed document of being malformed. That is the exact class of untruth
    `L-UNSUPPORTED` exists to kill, so the counterfactual is pinned here next to the real behaviour.
    """

    doc = yaml.safe_load((EXAMPLES / example).read_text(encoding="utf-8"))

    # The counterfactual: routed to the RMSNorm matcher, the document is blamed for its own body.
    with pytest.raises(LoweringError) as misdiagnosis:
        lower_rmsnorm(doc, SM86)
    assert misdiagnosis.value.code == "L-TEMPLATE"
    assert "expected fill, for, elementwise" in misdiagnosis.value.message

    # What actually happens: the arm is not taken, and the refusal is about coverage.
    assert template_for(doc) is None
    with pytest.raises(LoweringError) as refusal:
        lower_cuda(doc, SM86)
    assert refusal.value.code == "L-UNSUPPORTED"
    assert refusal.value.pointer == "/body"
    assert "expected fill" not in refusal.value.message


@pytest.mark.parametrize("example", UNCOVERED_EXAMPLES)
def test_the_softmax_loads_must_not_declare_pad_zero(example: str) -> None:
    """`pad: zero` is the wrong repair for these documents' `V-OOB`, and this makes that executable.

    G2 reports `V-OOB` at `/body/0/copy/src` on all three, because the load slice overhangs the
    extent on the axis the grid strides. `pad: zero` would silence it and must not be added, for
    three independent reasons:

    1. the same flag covers **both** axes. `pad` is one `Literal["zero"] | None` per `copy`
       (`pkir/models.py`), not one per axis, so licensing the ragged *strided* axis -- where zero is
       neutral -- also licenses the ragged *reduced* axis, where it is the `examples/sdpa.pkir.yaml`
       key-edge defect exactly. `assume: ["<reduced> <= 128"]` permits that, and the companion test
       below measures what it costs;
    2. the Trainium lowering **refuses** it, at `/body/0/copy/pad`, because zeros entering
       `reduce max` change the maximum of an all-negative row. It clips every slice instead, which
       is strictly stronger than a zero fill. These three documents are the only trn2 softmax
       examples, so adding `pad: zero` would trade a G2 diagnostic for a G3 refusal on the device
       they exist to demonstrate;
    3. nothing is silently wrong today. A loud `V-OOB` beats a quiet contaminated denominator.

    The repair, if the project decides an overhang must be *declared* rather than clipped, is a
    schema spelling for "clip" (or a per-axis pad) -- not `pad: zero`. See `docs/blockers.md` B13.
    """

    doc = yaml.safe_load((EXAMPLES / example).read_text(encoding="utf-8"))
    assert "pad" not in doc["body"][0]["copy"], "see this test's docstring before adding it"

    trn2 = load_device("trn2")
    assert lower_for(doc, trn2) is not None  # as shipped, the region lowers for Trainium

    padded = copy.deepcopy(doc)
    padded["body"][0]["copy"]["pad"] = "zero"
    with pytest.raises(LoweringError) as refusal:
        lower_for(padded, trn2)
    assert refusal.value.pointer == "/body/0/copy/pad"
    assert "reduce max" in refusal.value.message


def test_zero_fill_is_neutral_on_the_strided_axis_and_ruinous_on_the_reduced_one() -> None:
    """Why `pad: zero` cannot be judged per *document*: it has to be judged per *axis*.

    A replay of the eight vector steps (`max`, `sub`, `exp`, `sum`, `div`) over one zero-filled
    tile, with rows made all-negative -- the case `examples/softmax.pkir.yaml`'s own header calls
    out. The two cases differ only in which axis the fill lands on:

    * the axis the grid strides is the **independent** one. Its padded lanes are whole fictitious
      rows, each its own softmax, and the store's `mask: true` drops them. Zero is neutral there not
      because zero is special but because no valid row's reduction ever sees it;
    * the axis the `reduce` consumes is a different axis, and a zero lane there enters a *valid*
      row's `max` and contributes `exp(0 - m)` to its denominator. Not neutral, and not recoverable
      by any later mask -- a mask on one axis does not undo contamination on another.

    This is the generalization of the `examples/sdpa.pkir.yaml` finding, and the rule it yields is
    the one worth carrying: `pad: zero` is safe exactly when the padded lane is never read by a
    reduction whose output a valid element depends on.
    """

    tile, rows = 128, 77
    torch.manual_seed(0)
    s = -torch.rand(tile, tile).abs() - 0.5  # every row strictly negative

    def replay(valid_rows: int, valid_cols: int) -> torch.Tensor:
        staged = torch.zeros(tile, tile)  # what `pad: zero` stages
        staged[:valid_rows, :valid_cols] = s[:valid_rows, :valid_cols]
        shifted = staged - staged.amax(dim=1, keepdim=True)
        exp = shifted.exp()
        return exp / exp.sum(dim=1, keepdim=True)

    # Ragged STRIDED axis: 77 valid rows of 128. The valid rows are untouched.
    got = replay(rows, tile)[:rows]
    reference = torch.softmax(s[:rows], dim=1)
    assert torch.allclose(got, reference, atol=1e-6)
    assert torch.allclose(got.sum(dim=1), torch.ones(rows))

    # Ragged REDUCED axis: 64 valid columns of 128, which `assume: ["N <= 128"]` permits.
    cols = 64
    got = replay(tile, cols)[:, :cols]
    reference = torch.softmax(s[:, :cols], dim=1)
    relative = ((got - reference).abs() / reference).max().item()
    assert relative > 0.5, relative  # measured 0.74: every element wrong, not a rounding edge
    assert not torch.allclose(got.sum(dim=1), torch.ones(tile))  # rows no longer normalize
    # The mechanism, stated as arithmetic: the denominator gains one term per padded lane.
    row = s[0, :cols]
    honest = (row - row.max()).exp().sum()
    contaminated = (torch.cat([row, torch.zeros(tile - cols)]) - torch.zeros(1)).exp().sum()
    assert contaminated > 2 * honest


@pytest.mark.parametrize("binding", TASK_SHAPES["block_v0"], ids=["binding1", "binding2"])
def test_every_region_has_a_document_for_every_binding(binding: dict) -> None:
    """The B13 repair: one document per (group, binding), each right about its own extent.

    Five of six regions were numerically correct on silicon at binding 1 and **four refused at
    binding 2**, every refusal a B13 cause -- `norm` on `assume violated: D == 1024`, `split` and
    `merge` on `Dh == tile.k`, `attn` on `lowered for head_dim == 64, got 32`. This asserts each
    region now lowers for each binding with the extent that binding actually has, which is what
    makes those four refusals go away without weakening a single guard.
    """

    graph = GraphDoc.model_validate(graph_attention_block())
    plan = unfused_plan(graph)
    head_dim = binding["D"] // binding["H"]
    device = load_device("sm86")

    for group_id in ("norm", "qkv", "split", "attn", "merge", "out"):
        doc = kernel_doc_for_binding(graph, plan, plan.group(group_id), "sm86", binding)
        kernel = lower_for(doc, device)  # G3 for this binding, not for the first one
        if group_id in ("split", "merge", "attn"):
            assert doc["tile"]["k"] == head_dim, group_id
            assert f"BK = {head_dim}" in kernel.source, group_id
        if group_id == "norm":
            assert doc["body"][2]["elementwise"]["operand"] == float(binding["D"])
            assert f'"assume violated: D == {binding["D"]}"' in kernel.source


def test_a_shape_general_region_is_not_given_a_needless_second_document() -> None:
    """`qkv` and `out` were correct at *both* bindings on silicon, so they stay one document.

    Pinning them would refuse a binding they are in fact correct for -- the opposite failure to the
    one B13 describes, and just as wrong.
    """

    graph = GraphDoc.model_validate(graph_attention_block())
    plan = unfused_plan(graph)
    for group_id in ("qkv", "out"):
        docs = [
            kernel_doc_for_binding(graph, plan, plan.group(group_id), "sm86", binding)
            for binding in TASK_SHAPES["block_v0"]
        ]
        assert docs[0] == docs[1], group_id
        assert not any("D ==" in pin for pin in docs[0].get("assume", [])), group_id


def test_a_pin_the_document_cannot_declare_is_dropped_rather_than_emitted() -> None:
    """A fused group's document may be written in a different namespace from the graph.

    `_axes_the_document_pins` reads axes off the **graph**, but a fused `norm_gemm` declares the
    GEMM's `['M', 'N', 'K']` -- it has no `D`. Injecting the graph's `D == 1024` there emitted
    `S-CAPABILITY: expression 'D == 1024' uses undeclared name(s) ['D']` and failed the whole
    workspace at G1, on the function whose own docstring calls it "the single function the
    binding-selection wiring should call".

    Dropping an undeclared pin is sound rather than merely convenient: the same fact is already
    expressible in the namespace the document *does* declare (`K == 1024`), and a pin that cannot
    be written here cannot be the only thing making a literal inside it sound. Asserted as a
    property over every group of the real block rather than only the fused case, so no future
    template can reintroduce a pin its own document would reject.
    """

    graph = GraphDoc.model_validate(graph_attention_block())

    # The FUSED group is the case that actually fails -- `norm`+`qkv` as one `norm_gemm` region,
    # whose document declares the GEMM's ['M', 'N', 'K'] while the graph's axis for it is `D`.
    # Checked first and on its own, because a property asserted over the *unfused* plan alone is
    # vacuous: every shipped document there already declares every name it pins, so that version of
    # this test passed with the guard removed. Verified by removing it.
    fused = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": graph.graph,
            "groups": [
                {
                    "id": "norm_qkv",
                    "pattern": "norm_gemm",
                    "ops": ["norm", "qkv"],
                    "pkir": "kernels/norm_qkv.pkir.yaml",
                },
                *(
                    {
                        "id": op.id,
                        "pattern": "single",
                        "ops": [op.id],
                        "pkir": f"kernels/{op.id}.pkir.yaml",
                    }
                    for op in graph.ops
                    if op.id not in ("norm", "qkv")
                ),
            ],
        }
    )

    for plan in (fused, unfused_plan(graph)):
        for binding in TASK_SHAPES["block_v0"]:
            for group in plan.groups:
                doc = kernel_doc_for_binding(graph, plan, group, "sm86", binding)
                declared = {str(name) for name in (doc.get("params") or [])}
                for pin in doc.get("assume") or []:
                    undeclared = sorted(expr_names(pin) - declared)
                    assert not undeclared, (
                        f"group {group.id!r} at binding {dict(binding)} assumes {pin!r}, which "
                        f"names {undeclared} that its own `params` {sorted(declared)} does not "
                        "declare; G1 would reject this with S-CAPABILITY"
                    )


def test_halving_the_head_dimension_also_moves_the_sdpa_worker_tile() -> None:
    """The trap: `tile.k` alone is not the whole per-binding edit for an attention region.

    `worker_tile.unit` must tile the **carried accumulator** `acc[tile.m, tile.k]` into exactly
    `workers` units. The scaffold used to write `[tile.m / 2, tile.n]`, which is right at binding 1
    only because `tile.n` *happens* to equal `tile.k / 2` there; halve `tile.k` and that becomes a
    2x1 grid for 4 workers, which the CUDA template refuses by name.

    `_sdpa_doc` now writes `[tile.m / 2, tile.k / 2]` at *both* bindings -- identical in value at 64
    (verified byte-identical in the emitted source, so no frozen hash moved) and correct at 32 --
    so the coincidence is gone from what the scaffold emits and `_fit_worker_unit` has nothing to
    repair here. It is still load-bearing for a hand-written document that declares the
    coincidence, which is what the second half of this test pins.
    """

    graph = GraphDoc.model_validate(graph_attention_block())
    plan = unfused_plan(graph)
    device = load_device("sm86")
    attn = plan.group("attn")
    wide, narrow = TASK_SHAPES["block_v0"]

    # both bindings now carry the expression that is right at both: no per-binding repair needed
    for binding in (wide, narrow):
        assert kernel_doc_for_binding(graph, plan, attn, "sm86", binding)["placement"]["default"][
            "worker_tile"
        ]["unit"] == ["tile.m / 2", "tile.k / 2"]

    # And the repair is load-bearing: the tile.k edit alone is refused, naming the worker grid.
    unrepaired = kernel_doc_for_group(graph, plan, attn, "sm86", binding=narrow)
    unrepaired["placement"]["default"]["worker_tile"]["unit"] = ["tile.m / 2", "tile.n"]
    with pytest.raises(LoweringError) as info:
        lower_for(unrepaired, device)
    assert info.value.pointer == "/placement/default/workers"
    assert "carried accumulator" in info.value.message


@pytest.mark.parametrize("binding", TASK_SHAPES["block_v0"], ids=["binding1", "binding2"])
def test_the_fused_attention_plan_also_lowers_once_its_grid_is_pinned(binding: dict) -> None:
    """A side-effect worth keeping: the three-region plan lowers too, at both bindings.

    Folding `split` and `merge` into the `attention` region leaves the host entry a single
    `qkv[B*S, 3*D]`, and the launch grid `ceil_div(S, tile.m) x B*H` cannot be recovered from its
    two extents -- `H` follows from the column count and `tile.k`, the `(B, S)` split of the row
    count follows from nothing. The template refused at `/assume` and asked for the pin, which a
    binding supplies, so `kernel_doc_for_binding` pins it. Before this the fused region was refused
    at G3 for *every* binding, including the first.
    """

    graph = GraphDoc.model_validate(graph_attention_block())
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": graph.graph,
            "groups": [
                {
                    "id": "attention",
                    "pattern": "attention",
                    "ops": ["split", "attn", "merge"],
                    "pkir": "kernels/attention.pkir.yaml",
                }
            ],
        }
    )
    group = plan.group("attention")

    # Unpinned, the region is refused -- and the refusal names the pin it needs.
    with pytest.raises(LoweringError) as unpinned:
        lower_for(kernel_doc_for_group(graph, plan, group, "sm86"), load_device("sm86"))
    assert unpinned.value.pointer == "/assume"
    assert "S == <length>" in unpinned.value.message

    doc = kernel_doc_for_binding(graph, plan, group, "sm86", binding)
    assert f"S == {binding['S']}" in doc["assume"]
    assert doc["tile"]["k"] == binding["D"] // binding["H"]
    lower_for(doc, load_device("sm86"))


def test_the_split_region_matches_and_states_its_geometry() -> None:
    kernel = lower_layout(scaffold("split"), SM86)
    region = kernel.region
    assert region.to_heads is True
    assert region.flat == "qkv" and region.heads == ("q", "k", "v")
    assert region.parts == 3
    assert region.space == ("B", "H", "S", "D / H")
    assert region.pad == (True, True, True) and region.mask == (True, True, True)
    # `[B*S, 3*D]` carries neither B nor H, so the entry is told them; merge needs no such thing.
    # They are declared by the DOCUMENT's own names for those extents -- `region.space[:2]`, i.e.
    # the declared shape of `q` -- so `difftest.groups` resolves them against a shape binding by
    # exact param name rather than by a convention about argument order. The C++ parameters keep
    # their descriptive spelling, because a param name need not be a C++ identifier.
    assert kernel.inputs == ("qkv", *region.space[:2]) == ("qkv", "B", "H")
    assert "int64_t batch, int64_t heads" in kernel.prototype
    assert kernel.prototype.startswith("std::vector<torch::Tensor> split(")


def test_the_merge_region_matches_and_states_its_geometry() -> None:
    kernel = lower_layout(scaffold("merge"), SM86)
    assert kernel.region.to_heads is False
    assert kernel.region.flat == "o2" and kernel.region.heads == ("o",)
    assert kernel.inputs == ("o",)
    assert kernel.prototype == "torch::Tensor merge(torch::Tensor o);"


def test_the_rmsnorm_region_matches_both_spellings_of_pass_two() -> None:
    """The gain form the scaffolder writes, and the gain-free `examples/rmsnorm.pkir.yaml`."""

    gained = lower_rmsnorm(pinned_norm(), SM86)
    assert gained.region.gained is True
    assert gained.inputs == ("x", "g")
    assert gained.meta["mean_divisor"] == float(SHAPE.d_model)
    assert gained.meta["pinned_axis"] == SHAPE.d_model
    assert gained.meta["h_roundings_to_f16"] == 1

    plain = lower_rmsnorm(yaml.safe_load((EXAMPLES / "rmsnorm.pkir.yaml").read_text()), SM86)
    assert plain.region.gained is False
    assert plain.inputs == ("x",)
    assert "this region declares no gain" in plain.source


@needs_nvcc
@pytest.mark.parametrize("group_id", ["split", "merge", "norm"])
def test_the_emitted_device_source_compiles_for_sm86(group_id: str, tmp_path: Path) -> None:
    """`nvcc -ptx` over the device-only half: no GPU needed, and it is a real compile."""

    doc = pinned_norm() if group_id == "norm" else scaffold(group_id)
    lower = lower_rmsnorm if group_id == "norm" else lower_layout
    ptx = compile_ptx(lower(doc, SM86), tmp_path / f"{group_id}.ptx")
    assert ptx.is_file() and ptx.stat().st_size > 0
    # the kernel lives in an anonymous namespace, so its PTX entry is local, not `.visible`
    assert ".entry" in ptx.read_text(encoding="utf-8")


@needs_nvcc
def test_the_gain_free_rmsnorm_example_also_compiles(tmp_path: Path) -> None:
    """The proposal's named fallback region, unchanged, on the CUDA backend as well as on NKI."""

    doc = yaml.safe_load((EXAMPLES / "rmsnorm.pkir.yaml").read_text())
    assert compile_ptx(lower_rmsnorm(doc, SM86), tmp_path / "rmsnorm.ptx").is_file()


# ------------------------------------------------------------------------ the index maps


def replay_split(qkv: torch.Tensor, shape: BlockShape, tile_m: int, tile_k: int):
    """Replay the emitted `split` kernel's addressing on the CPU, element by element.

    Every loop bound and every index below is the emitted source's: the grid is
    `(B*H, ceil_div(S, BM))`, `b = bn / H` and `h = bn % H`, the flat column of part `t` of head `h`
    starts at `(h + t*H) * BK`, the head element is `((b*H + h)*S + s)*BK + d`, the read is guarded
    by `pad: zero` on `s0 + row < S` and the write by `mask: true` on the same predicate.

    Returns `(q, k, v, writes)` where `writes` counts how many times each output element was
    written, so "covers everything exactly once" is checkable rather than assumed.
    """
    heads = [
        torch.full((shape.batch, shape.n_heads, shape.seq, tile_k), float("nan")) for _ in range(3)
    ]
    writes = [torch.zeros_like(heads[0], dtype=torch.int32) for _ in range(3)]
    for bn in range(shape.batch * shape.n_heads):
        b, h = bn // shape.n_heads, bn % shape.n_heads
        for bm in range(-(-shape.seq // tile_m)):
            s0 = bm * tile_m
            for part in range(3):
                staged = torch.zeros(tile_m, tile_k)  # the scratch tile
                for row in range(tile_m):
                    ok = s0 + row < shape.seq  # pad: zero
                    if ok:
                        staged[row] = qkv[b * shape.seq + s0 + row][
                            (h + part * shape.n_heads) * tile_k : (h + part * shape.n_heads + 1)
                            * tile_k
                        ]
                for row in range(tile_m):
                    if s0 + row < shape.seq:  # mask: true
                        heads[part][b, h, s0 + row, :] = staged[row]
                        writes[part][b, h, s0 + row, :] += 1
    return (*heads, writes)


def test_the_split_index_map_is_the_reference_head_split() -> None:
    """The emitted addressing reproduces `unflatten(-1, (H, Dh)).transpose(1, 2)`, exactly.

    `reference.block.block` splits `F.linear(h, w_qkv).chunk(3, dim=-1)` and then re-ranks each
    chunk, so `q[b, h, s, d] == qkv[b*S + s, h*Dh + d]`, `k` is one whole `D` further along and `v`
    two. A layout region moves elements unchanged, so this is an equality and not a tolerance.
    """

    torch.manual_seed(0)
    qkv = torch.randn(SHAPE.batch * SHAPE.seq, 3 * SHAPE.d_model)
    want = [
        t.unflatten(-1, (SHAPE.n_heads, SHAPE.head_dim)).transpose(1, 2)
        for t in qkv.unflatten(0, (SHAPE.batch, SHAPE.seq)).chunk(3, dim=-1)
    ]
    q, k, v, writes = replay_split(qkv, SHAPE, tile_m=64, tile_k=SHAPE.head_dim)
    for got, expected, name in zip((q, k, v), want, "qkv", strict=True):
        assert torch.equal(got, expected), name
    # Every element written exactly once: no gap at the ragged edge, no element written twice.
    for part, counts in enumerate(writes):
        assert int(counts.min()) == 1 and int(counts.max()) == 1, part
    assert not torch.isnan(q).any() and not torch.isnan(k).any() and not torch.isnan(v).any()


def test_the_merge_index_map_is_the_reference_head_merge() -> None:
    """`o2[b*S + s, h*Dh + d] == o[b, h, s, d]`, i.e. `transpose(1, 2).flatten(2)`."""

    torch.manual_seed(0)
    o = torch.randn(SHAPE.batch, SHAPE.n_heads, SHAPE.seq, SHAPE.head_dim)
    want = o.transpose(1, 2).flatten(2).flatten(0, 1)
    tile_m, tile_k = 64, SHAPE.head_dim
    got = torch.full((SHAPE.batch * SHAPE.seq, SHAPE.n_heads * tile_k), float("nan"))
    writes = torch.zeros_like(got, dtype=torch.int32)
    for bn in range(SHAPE.batch * SHAPE.n_heads):
        b, h = bn // SHAPE.n_heads, bn % SHAPE.n_heads
        for bm in range(-(-SHAPE.seq // tile_m)):
            s0 = bm * tile_m
            staged = torch.zeros(tile_m, tile_k)
            for row in range(tile_m):
                if s0 + row < SHAPE.seq:  # pad: zero
                    staged[row] = o[b, h, s0 + row, :]
            for row in range(tile_m):
                if s0 + row < SHAPE.seq:  # mask: true
                    got[b * SHAPE.seq + s0 + row, h * tile_k : (h + 1) * tile_k] = staged[row]
                    writes[b * SHAPE.seq + s0 + row, h * tile_k : (h + 1) * tile_k] += 1
    assert torch.equal(got, want)
    assert int(writes.min()) == 1 and int(writes.max()) == 1


def test_split_then_merge_round_trips_through_the_reference() -> None:
    """The two regions are inverses on the q part, which is the cheapest end-to-end statement."""

    torch.manual_seed(1)
    qkv = torch.randn(SHAPE.batch * SHAPE.seq, 3 * SHAPE.d_model)
    q, _, _, _ = replay_split(qkv, SHAPE, tile_m=64, tile_k=SHAPE.head_dim)
    back = q.transpose(1, 2).flatten(2).flatten(0, 1)
    assert torch.equal(back, qkv[:, : SHAPE.d_model])


# --------------------------------------------------------- what `pad: zero` is allowed to do


def test_pad_and_mask_guard_the_same_axis_in_both_templates() -> None:
    """The lesson from `examples/sdpa.pkir.yaml`: a mask on one axis cannot clean another.

    There, `pad: zero` made a padded *key* score 0, so it contributed `exp(0 - m)` to the softmax
    denominator of every query row, while the store's `mask: true` only dropped padded *query*
    rows -- different axis, so 202 of 616 valid elements were wrong. Both templates here are built
    so that cannot happen, and the emitted source is the evidence:

    * the layout regions guard read and write with the *same* predicate on the *same* (sequence row)
      axis, and the column axis is never ragged because the host checks `Dh == tile.k`. A layout
      region also has no reduction at all, so there is nothing a padded element could contaminate;
    * the RMSNorm region does have a reduction, and zero is `add`'s identity, so a zero-padded
      element contributes exactly nothing to a sum of squares -- and the mean divides by the
      *pinned* extent, not by the padded tile width, so the statistic is the reference's.
    """

    layout = lower_layout(scaffold("split"), SM86).source
    assert layout.count("const bool ok = s0 + row < S;  // pad: zero") == 3
    assert layout.count("if (s0 + row < S)  // mask: true") == 3
    assert "TORCH_CHECK(DH == BK," in layout  # the column axis is never ragged
    for reducing in ("reduce", "rescale", "matmul", "wmma"):
        assert reducing not in layout, reducing

    norm = lower_rmsnorm(pinned_norm(), SM86).source
    # the read guards both axes, the store guards both axes: same predicate, same axes
    assert "const bool ok = m0 + r < M && k0 + col < K;  // pad: zero" in norm
    assert "if (m0 + r < M && k0 + c < K) y[" in norm
    # the mean divides by the pinned extent, not by the staged tile width
    assert "float ms = sq[r] / 1024.0f;" in norm


def test_the_rmsnorm_numerics_are_the_reference_obligations() -> None:
    """fp32 statistic, `eps` inside the rsqrt, and `h` rounded to f16 exactly once.

    The same three obligations `reference.block.rmsnorm` and `fused_norm_gemm` carry. The third is
    what decides this region's G4 tolerance: with one rounding and no dot product, every error term
    is proportional to the result (`docs/tolerances.md` §7 step 2), so no derived absolute floor is
    needed and `GROUP_ATOL` deliberately has no entry for this pattern.
    """

    source = lower_rmsnorm(pinned_norm(), SM86).source
    assert "float rowsum = 0.0f;" in source and "rowsum += v * v;" in source
    assert "ms = ms + RMS_EPS;" in source and "inv[r] = rsqrtf(ms);" in source
    assert source.index("ms = ms + RMS_EPS;") < source.index("inv[r] = rsqrtf(ms);")
    # exactly one f16 rounding on the activation path: the store
    assert source.count("__float2half(h)") == 1
    assert source.count("__float2half") == 2  # the store, and the gain's zero pad

    from nomad.difftest.groups import GROUP_ATOL

    assert ("rmsnorm",) not in GROUP_ATOL


# ------------------------------------------------------------------------- located refusals


def test_an_unpinned_mean_divisor_is_refused_at_the_operand() -> None:
    """The v0.2 expressiveness gap, located: the divisor and the `assume` must agree."""

    with pytest.raises(LoweringError) as info:
        lower_rmsnorm(scaffold("norm"), SM86)
    assert info.value.code == "L-TEMPLATE"
    assert info.value.pointer == "/body/2/elementwise/operand"

    disagreeing = copy.deepcopy(scaffold("norm"))
    disagreeing["assume"] = ["D == 512", *disagreeing["assume"]]
    disagreeing["body"][2]["elementwise"]["operand"] = 1024.0
    with pytest.raises(LoweringError) as mismatch:
        lower_rmsnorm(disagreeing, SM86)
    assert mismatch.value.pointer == "/body/2/elementwise/operand"


def test_an_f16_row_statistic_is_refused_before_g4_can_miss_it() -> None:
    """`docs/tolerances.md` §5 relies on this: precision defects are rejected at G3, not at G4."""

    for name in ("sq", "Xsq", "inv"):
        doc = pinned_norm()
        doc["buffers"][name]["dtype"] = "f16"
        with pytest.raises(LoweringError) as info:
            lower_rmsnorm(doc, SM86)
        assert info.value.code == "L-TEMPLATE", name
        assert info.value.pointer == f"/buffers/{name}/dtype", name


def test_a_lossy_cast_on_a_layout_copy_is_refused() -> None:
    """A layout region has no error budget: it moves elements, so a converting copy is not one."""

    doc = copy.deepcopy(scaffold("merge"))
    doc["body"][1]["copy"]["cast"] = "f16"
    with pytest.raises(LoweringError) as info:
        lower_layout(doc, SM86)
    assert info.value.code == "L-TEMPLATE"
    assert info.value.pointer == "/body/1/copy/cast"


def test_a_layout_body_that_covers_only_part_of_its_tensor_is_refused() -> None:
    """`qkv[B*S, 3*D]` with two `copy` pairs would leave a third of the tensor unread."""

    doc = copy.deepcopy(scaffold("split"))
    doc["body"] = doc["body"][:4]
    doc["tensors"].pop("v")
    with pytest.raises(LoweringError) as info:
        lower_layout(doc, SM86)
    assert info.value.code == "L-TEMPLATE"
    assert info.value.pointer == "/tensors/qkv/shape/1"


def test_a_layout_tile_k_off_the_copy_chunk_is_refused() -> None:
    """The move is realized in 16-byte chunks, so a head dimension off that is not lowerable."""

    doc = copy.deepcopy(scaffold("split"))
    doc["tile"]["k"] = 60
    with pytest.raises(LoweringError) as stride:
        lower_layout(doc, SM86)
    assert stride.value.pointer == "/buffers/Ts/stride/0"  # tile.k + 8 is off the chunk too

    doc["buffers"]["Ts"]["stride"] = [64, 1]  # a conforming stride isolates the tile itself
    with pytest.raises(LoweringError) as info:
        lower_layout(doc, SM86)
    assert info.value.code == "L-TEMPLATE"
    assert info.value.pointer == "/tile/k"


def test_the_block_inputs_the_templates_will_be_handed_are_the_shapes_they_declare() -> None:
    """A cheap guard that the geometry in the docstrings is the geometry the reference uses."""

    x, params = make_inputs(SHAPE, device="cpu")
    assert tuple(x.flatten(0, 1).shape) == (SHAPE.batch * SHAPE.seq, SHAPE.d_model)
    assert tuple(params.g.shape) == (SHAPE.d_model,)
    assert SHAPE.head_dim == scaffold("split")["tile"]["k"]
