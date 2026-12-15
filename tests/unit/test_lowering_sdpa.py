"""The fused SDPA (online-softmax) CUDA lowering on CPU, plus the GPU difftest it hands over.

Four things are checked here, none of which needs an NVIDIA GPU:

* the two normative regions (`examples/sdpa.pkir.yaml` and its causal diff) match and emit, and the
  `attention` scaffold -- the group that closes the whole attention block -- matches once its
  sequence length is pinned;
* the emitted device source really compiles for sm_86 (`nvcc -ptx`);
* the emitted source realizes **what the document declares and nothing more**: dropping a `wait`,
  a `pad`, a `mask` or the store's `mask: true` removes exactly the corresponding barrier or guard,
  which is the property the mutation study depends on;
* a region the template does not cover is refused with a **located** `L-TEMPLATE`/`L-RESOURCE`
  whose message names the repair.

**Correctness is not checked here and cannot be.** This machine has no NVIDIA driver, so nothing in
this file executes a kernel. `test_difftest_against_the_group_reference` is the `gpu`-marked
handover: it is the thing the RTX 3070 box runs to judge the region against
`GROUP_REFERENCES[("sdpa",)]`, and it is deselected everywhere else.
"""

import copy
import math
from pathlib import Path

import pytest
import yaml

from nomad.devicespec.spec import load_device
from nomad.harness.lower import compile_ptx, find_nvcc
from nomad.harness.templates import kernel_doc_for_group
from nomad.lowering import target_for
from nomad.lowering.common import LoweringError
from nomad.lowering.cuda import lower as lower_cuda
from nomad.lowering.cuda import template_for
from nomad.lowering.cuda.sdpa import lower, match
from nomad.pkir.models import PkirDoc, lowering_view

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "sdpa.pkir.yaml"
CAUSAL = ROOT / "examples" / "sdpa_causal.pkir.yaml"
GEMM_EXAMPLE = ROOT / "examples" / "qkv_proj.pkir.yaml"

#: The sha256 of the tiled-GEMM lowering of `examples/qkv_proj.pkir.yaml`, which adding a third
#: CUDA template must not perturb by a single byte.
QKV_SHA256_PREFIX = "7e58cd27f888da60"

needs_nvcc = pytest.mark.skipif(find_nvcc() is None, reason="nvcc is not available on this host")


def read(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture
def doc() -> dict:
    return read(EXAMPLE)


@pytest.fixture
def causal_doc() -> dict:
    return read(CAUSAL)


@pytest.fixture(scope="module")
def target():
    return target_for(load_device("sm86"))


def view(doc: dict) -> dict:
    """What `nomad.lowering.lower` hands a template: tiers and placement resolved for sm86."""
    device = load_device("sm86")
    return lowering_view(PkirDoc.model_validate(doc), device.name, device.tier_name_for)


def loop_body(doc: dict) -> list:
    return doc["body"][4]["for"]["body"]


def with_scale(doc: dict, operand: float = 0.125) -> dict:
    """The region plus the `elementwise` score scale the reference applies before the softmax."""
    doc = copy.deepcopy(doc)
    loop_body(doc).insert(
        4,
        {
            "elementwise": {
                "role": "vec",
                "src": "Sc",
                "dst": "Sc",
                "op": "scale",
                "operand": operand,
            }
        },
    )
    return doc


def attention_doc(seq: int | None = 77) -> dict:
    """The `attention` group's scaffold: one flattened `qkv` in, one flattened output out."""
    from nomad.graph.plan import PlanDoc
    from nomad.graph.schema import GraphDoc
    from nomad.reference.block import graph_attention_block

    graph = GraphDoc.model_validate(graph_attention_block())
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "attention_block",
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
    doc = kernel_doc_for_group(graph, plan, plan.groups[0], "sm86")
    if seq is not None:
        doc["assume"] = [f"S == {seq}", *doc["assume"]]
    return doc


# --------------------------------------------------------------------------- matching and routing


def test_the_cuda_entry_point_routes_an_online_softmax_region_here(doc, causal_doc, target):
    assert template_for(doc) == "sdpa"
    assert template_for(causal_doc) == "sdpa"
    assert template_for(read(GEMM_EXAMPLE)) == "tiled_gemm"
    assert template_for(read(ROOT / "examples" / "norm_qkv.pkir.yaml")) == "fused_norm_gemm"
    # routing through the package entry point must agree with calling the template directly
    assert lower_cuda(view(doc), target).source == lower(view(doc), target).source


def test_adding_a_third_template_does_not_perturb_the_gemm_lowering():
    import hashlib

    from nomad.lowering.cuda.tiled_gemm import lower as lower_tiled_gemm

    source = lower_tiled_gemm(read(GEMM_EXAMPLE)).source
    assert hashlib.sha256(source.encode()).hexdigest().startswith(QKV_SHA256_PREFIX)


def test_the_normative_region_matches(doc, target):
    region = match(view(doc), target)
    assert region.tile == (64, 32, 64)
    assert region.stages == 2
    # `worker_tile.unit` is [tile.m / 2, tile.n] = [32, 32]; `workers: 4` is only consistent with
    # that unit tiling the CARRIED accumulator [tile.m, tile.k] = [64, 64] as a 2x2 worker grid.
    assert region.warps == (2, 2)
    assert region.threads == 128
    assert region.form == "head"
    assert region.params == ("B", "S", "D", "H")
    assert region.mask is None
    assert region.scale is None
    assert region.pad == (True, True, True)
    assert region.async_copy == (True, True, True)
    assert region.store_mask is True


def test_the_causal_variant_differs_only_by_the_mask_and_the_trip_count(doc, causal_doc, target):
    plain, causal = (match(view(d), target) for d in (doc, causal_doc))
    assert plain.mask is None
    assert causal.mask is not None
    predicate, value = causal.mask
    # the predicate is in GLOBAL coordinates, with `index` bound to the tile-local row/column
    assert predicate == "(((bm * BM) + r) >= ((kt * BN) + c))"
    assert value == "-INFINITY"
    assert plain.trips == "((S + BN - 1) / BN)"
    assert causal.trips == "(((bm * BM) + BM) / BN)"  # truncated at the diagonal (contract §10.3)


def test_the_attention_scaffold_matches_once_its_sequence_length_is_pinned(target):
    region = match(view(attention_doc()), target)
    assert region.form == "flat"
    assert region.tensors == ("qkv",)
    assert region.out_tensor == "o2"
    assert region.pinned == ("S", 77)


def test_the_optional_score_scale_is_realized_only_when_declared(doc, target):
    assert match(view(doc), target).scale is None
    assert match(view(with_scale(doc)), target).scale == 0.125
    plain = lower(view(doc), target).source
    scaled = lower(view(with_scale(doc)), target).source
    assert "SCORE_SCALE" not in plain
    assert "constexpr float SCORE_SCALE = 0.125f" in scaled
    # the scale reaches the exponential's argument: it is applied before the row max, which is
    # where a row *scale* has to go (softmax is invariant under a row offset, not a row scale)
    assert scaled.index("SCORE_SCALE;") < scaled.index("rmax[r] = mx;")


# ------------------------------------------------------------------------------------- emission


def test_the_emitted_source_accumulates_in_fp32_and_rounds_f16_once_per_path(doc, target):
    source = lower(view(with_scale(doc)), target).source
    # both matmuls accumulate in fp32
    assert source.count("wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float>") == 2
    assert "half, wmma::row_major>" in source and "half, wmma::col_major>" in source
    # exactly two __float2half conversions: P into the mma operand tile, and the store
    assert source.count("__float2half") == 2
    assert "Ph[r][c] = __float2half(Pf[r][c]);" in source
    # the epilogue normalizes by a true fp32 division, not a reciprocal multiply
    assert "Cs[r][c] / lrun[r]" in source
    # the running statistics are fp32 and the carried max starts at -inf
    assert "mrun[r] = -INFINITY;" in source
    assert "alpha[r] = __expf(dmax[r]);" in source


def test_the_carried_state_lives_in_the_tier_the_document_declares(doc, target):
    source = lower(view(doc), target).source
    # m and l are declared `tier: scratch` -> shared f32 row vectors, hoisted out of the K-loop
    assert "float* mrun" in source or "float mrun[BM]" in source
    assert source.index("mrun[r] = -INFINITY;") < source.index("for (int kt = 0;")
    # acc is declared `tier: accumulator` -> WMMA fragments declared before the loop
    assert source.index("wmma::fill_fragment(acc[i][j]") < source.index("for (int kt = 0;")


def test_the_rescale_never_materializes_a_tile_shaped_factor(doc, target):
    source = lower(view(doc), target).source
    # the declared broadcast destination `mt` is applied at the point of use, so no [BM][BN] f32
    # staging tile for it is ever declared (the same fusion `fused_norm_gemm` does)
    assert "mt)[" not in source and "mt[BM]" not in source
    assert match(view(doc), target).shared_bytes < sum(
        # the document's own footprint, which includes the broadcast tile this fuses away
        [9216, 9216, 9216, 5120, 9216, 5120, 9216, 7 * 256, 17408]
    )
    assert "Pf[r][c] = __expf(Pf[r][c] - mnew[r]);" in source
    assert "lrun[r] = lrun[r] * alpha[r];" in source
    assert "Cs[r][c] = Cs[r][c] * alpha[r];" in source


def test_shared_memory_is_taken_dynamically_above_the_static_limit(doc, target):
    region = match(view(doc), target)
    assert region.shared_bytes > 48 * 1024  # the declared footprint needs the dynamic path
    source = lower(view(doc), target).source
    assert "extern __shared__" in source
    assert f"cudaFuncAttributeMaxDynamicSharedMemorySize, {region.shared_bytes_aligned}" in source


def test_the_two_index_map_forms_emit_their_own_host_entry(doc, target):
    head = lower(view(doc), target)
    flat = lower(view(attention_doc()), target)
    assert head.inputs == ("q", "k", "v")
    assert flat.inputs == ("qkv",)
    assert f"torch::Tensor {head.function}(torch::Tensor q, torch::Tensor k, torch::Tensor v)" in (
        head.source
    )
    assert f"torch::Tensor {flat.function}(torch::Tensor qkv)" in flat.source
    # the flat form folds the head split into the base pointers: part t starts at column t * D
    assert "base, base + D, base + 2 * D" in flat.source
    # both pin the head dimension to tile.k rather than silently truncating a wider one
    for source in (head.source, flat.source):
        assert "head_dim == " in source


@needs_nvcc
@pytest.mark.parametrize("path", [EXAMPLE, CAUSAL])
def test_the_emitted_device_source_compiles_for_sm86(path, target, tmp_path):
    kernel = lower(view(with_scale(read(path))), target)
    ptx = compile_ptx(kernel, tmp_path / f"{path.stem}.ptx")
    text = ptx.read_text(encoding="utf-8")
    assert "wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32" in text  # fp32 tensor-core accumulate
    assert "ex2.approx.f32" in text  # the `elementwise exp` realization
    assert "cvt.rn.f16.f32" in text  # the two roundings, nearest-even
    assert "div.rn.f32" in text  # the epilogue `rescale op: div`
    assert "cp.async.cg.shared.global" in text  # the declared `async: true` staging
    assert ("selp.f32" in text) == (path is CAUSAL)  # the `mask` step's predicated select


@needs_nvcc
def test_the_attention_region_compiles_for_sm86(target, tmp_path):
    kernel = lower(view(with_scale(attention_doc())), target)
    assert compile_ptx(kernel, tmp_path / "attention.ptx").exists()


# ----------------------------------------------------- realize only what the document declares


def test_dropping_a_declared_wait_removes_exactly_that_barrier(doc, target):
    before = lower(view(doc), target).source
    mutant = copy.deepcopy(doc)
    loop_body(mutant)[17]["matmul"].pop("wait")  # the output matmul's Ph.full / Vt.full
    after = lower(view(mutant), target).source
    assert "operand `full`: Ph and Vt are published" in before
    assert "operand `full`: Ph and Vt are published" not in after
    assert "the output matmul declares no `full` wait: none emitted" in after
    assert after.count("__syncthreads();") == before.count("__syncthreads();") - 1


def test_dropping_a_declared_pad_removes_exactly_that_guard(doc, target):
    before = lower(view(doc), target).source
    mutant = copy.deepcopy(doc)
    loop_body(mutant)[0]["copy"].pop("pad")  # the key tile's `pad: zero`
    after = lower(view(mutant), target).source
    assert before.count("// pad: zero") == 3
    assert after.count("// pad: zero") == 2
    assert "no pad declared: unguarded" in after


def test_dropping_the_stores_mask_removes_the_bounds_check(doc, target):
    mutant = copy.deepcopy(doc)
    mutant["body"][7]["copy"].pop("mask")
    assert "if (m0 + r < S) Og[" not in lower(view(mutant), target).source
    assert "if (m0 + r < S) Og[" in lower(view(doc), target).source


def test_dropping_the_mask_step_removes_the_predicate(causal_doc, target):
    before = lower(view(causal_doc), target).source
    mutant = copy.deepcopy(causal_doc)
    mutant["body"][4]["for"]["body"].pop(4)
    after = lower(view(mutant), target).source
    assert "// mask: `value` where FALSE" in before
    assert "mask" not in after[after.index("sdpa_kernel(") :].replace("Og[", "")


def test_dropping_async_removes_the_cp_async_pipeline(doc, target):
    mutant = copy.deepcopy(doc)
    for step in (mutant["body"][0], *loop_body(mutant)[:2]):
        step["copy"].pop("async")
    after = lower(view(mutant), target).source
    assert "cp_async_16(" not in after.split("__global__")[1]
    assert "no async copies: nothing to commit" in after


# ------------------------------------------------------------------- located refusals (G3)


def located(exc_info) -> tuple[str, str]:
    error = exc_info.value
    return error.code, error.pointer


def test_a_carry_declaration_is_load_bearing(doc, target):
    """`carry: true` is the construct the region exists for, so losing it must not lower."""
    mutant = copy.deepcopy(doc)
    mutant["buffers"]["m"].pop("carry")
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    assert located(exc) == ("L-TEMPLATE", "/buffers/m/carry")
    assert "carry: true" in exc.value.message


def test_a_carried_buffer_may_not_also_be_staged(doc, target):
    """G1 already rejects `carry` + `stages`, so this is checked on the raw mapping G1 skipped."""
    with pytest.raises(ValueError, match="cannot declare 'stages'"):
        PkirDoc.model_validate(
            {**doc, "buffers": {**doc["buffers"], "l": {**doc["buffers"]["l"], "stages": 2}}}
        )
    mutant = view(doc)
    mutant["buffers"]["l"] = {**mutant["buffers"]["l"], "stages": 2}
    with pytest.raises(LoweringError) as exc:
        lower(mutant, target)
    assert located(exc) == ("L-TEMPLATE", "/buffers/l/stages")


def test_a_wrong_step_kind_is_refused_at_its_own_index(doc, target):
    mutant = copy.deepcopy(doc)
    loop_body(mutant)[12] = {"copy": {"role": "vec", "src": "rsum", "dst": "l"}}
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    code, pointer = located(exc)
    assert code == "L-TEMPLATE"
    assert pointer.startswith("/body/4/for/body")


def test_an_extra_step_is_refused_with_the_expected_sequence(doc, target):
    mutant = copy.deepcopy(doc)
    loop_body(mutant).append({"fill": {"role": "vec", "dst": "rsum", "value": 0.0}})
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    assert located(exc)[0] == "L-TEMPLATE"
    assert "online-softmax steps" in exc.value.message


def test_a_where_predicate_over_an_unknown_name_names_what_is_in_scope(causal_doc, target):
    mutant = copy.deepcopy(causal_doc)
    loop_body(mutant)[4]["mask"]["where"] = "bm*tile.m + q_idx >= nonsense"
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    code, pointer = located(exc)
    assert code == "L-TEMPLATE"
    assert pointer.endswith("/mask/where")
    assert "the names in scope are" in exc.value.message


def test_a_where_that_is_not_a_predicate_is_refused(causal_doc, target):
    mutant = copy.deepcopy(causal_doc)
    loop_body(mutant)[4]["mask"]["where"] = "bm*tile.m + q_idx"
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    assert located(exc)[0] == "L-TEMPLATE"
    assert "must be a predicate" in exc.value.message


def test_a_where_may_name_a_param_and_combine_comparisons(causal_doc, target):
    """The ragged-key-edge repair: a conjunction over a `param`, which §10.3 allows."""
    mutant = copy.deepcopy(causal_doc)
    mutant["body"][4]["for"]["body"][4]["mask"]["where"] = (
        "bm*tile.m + q_idx >= kt*tile.n + k_idx && kt*tile.n + k_idx < S"
    )
    region = match(view(mutant), target)
    assert region.mask is not None
    assert region.mask[0] == "((((bm * BM) + r) >= ((kt * BN) + c)) && (((kt * BN) + c) < S))"


def test_the_flat_form_without_a_pinned_extent_names_the_repair(target):
    with pytest.raises(LoweringError) as exc:
        lower(view(attention_doc(seq=None)), target)
    code, pointer = located(exc)
    assert (code, pointer) == ("L-TEMPLATE", "/assume")
    assert 'assume: ["S == <length>"]' in exc.value.message


def test_a_footprint_over_the_device_ceiling_is_a_resource_diagnostic(doc, target):
    mutant = copy.deepcopy(doc)
    mutant["buffers"]["Ks"]["stages"] = 16
    mutant["buffers"]["Vs"]["stages"] = 16
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    assert located(exc) == ("L-RESOURCE", "/buffers")
    assert "memory_tiers.shared.max_per_block_bytes" in exc.value.message


def test_a_worker_grid_that_does_not_tile_the_carried_accumulator_is_refused(doc, target):
    mutant = copy.deepcopy(doc)
    mutant["placement"]["default"]["workers"] = 2
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    code, pointer = located(exc)
    assert code == "L-TEMPLATE"
    # `lowering_view` resolves `default` onto the device and dumps the legacy `warps` spelling
    assert pointer == "/placement/sm86/warps"
    assert "carried accumulator" in exc.value.message


def test_a_gemm_document_is_not_mistaken_for_an_attention_region(target):
    with pytest.raises(LoweringError) as exc:
        lower(read(GEMM_EXAMPLE), target)
    assert located(exc)[0] == "L-TEMPLATE"


# ------------------------------------------------------------------------------ the GPU handover


def sdpa_atol_floor(q, k, v) -> float:
    """The absolute error a correct tensor-core online-softmax realization cannot avoid.

    `docs/tolerances.md` §7's recipe, applied to this region. The realization must round `P` into
    an f16 MMA operand while the oracle keeps it in fp32, so for one output element the candidate
    computes `sum_j fl16(P_ij) V_jd / l_i` against the oracle's `sum_j P_ij V_jd / l_i`. With
    `|fl16(P) - P| <= U16 * P` and `P >= 0`,

        |o_id - ref_id| <= (U16 + gamma_S(U32)) * sum_j P_ij |V_jd| / l_i    (+ what RTOL covers)

    The structural difference from `norm_gemm_atol` is in what that sum is proportional to. There
    the weights are arbitrary operand magnitudes, so the term grows with the reduction length and
    no constant can be right. Here `sum_j P_ij / l_i == 1` by construction, so the bound is a
    *softmax-weighted mean of |V|* -- it is bounded by `max|V|` however long the key axis is, and
    it shrinks as attention spreads. Modelled over the block's bindings it is 7e-4 to 1.7e-3, i.e.
    more than ten times below the standing `ATOL`, so unlike the fused region this one needs no
    raised floor -- but the floor is still computed per case here, so the claim is checked against
    the hardware's own numbers rather than asserted.
    """
    import torch

    from nomad.difftest.groups import U16, U32, _gamma

    seq = q.shape[-2]
    scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    weights = torch.softmax(scores, dim=-1)  # the oracle's own weights, already divided by l
    worst = float((weights @ v.float().abs()).max())
    return (U16 + _gamma(int(seq), U32)) * worst


@pytest.mark.gpu
def test_difftest_against_the_group_reference(capsys):
    """G4 for the `single` `sdpa` group, on hardware. Deselected everywhere without a GPU.

    This is the judgement this box cannot make. It builds the region lowered from
    `examples/sdpa.pkir.yaml` **plus the score scale the reference applies**, runs it over the
    block's own shape bindings and compares against `GROUP_REFERENCES[("sdpa",)]` at
    `max(ATOL, sdpa_atol_floor(...))` -- derived per case, never a constant picked to pass.

    Two expectations are stated here rather than hidden, because they are properties of the
    *document*, not of the kernel, and a failure should be read as such:

    * without the `elementwise` score scale the region computes an unscaled softmax and misses the
      reference by O(1) -- which is why `with_scale` is applied. The other sound spelling is the
      catalog's `fold_attn_scale` rewrite, which scales the q rows of `w_qkv` upstream instead;
    * the non-causal region visits `ceil_div(S, tile.n)` key tiles, so when `tile.n` does not
      divide `S` the zero-padded keys of the last tile each contribute `exp(0 - m)` to the softmax
      denominator of every query row -- the store's `mask: true` only drops padded query *rows*.
      `S = 77` with `tile.n = 32` is exactly that case, and it is excluded here rather than
      silently expected to pass. The repair is one more predicate on the score tile
      (`mask: {where: "kt*tile.n + k_idx < S"}`); causal regions do not need it, because
      `q_idx >= k_idx` already excludes every key past the query index.

    The margin of every binding is printed, because §7.5 asks for the margin to be published
    alongside the verdict.
    """
    import torch

    from nomad.difftest.groups import RTOL
    from nomad.difftest.harness import ATOL, compare
    from nomad.reference.block import group_sdpa

    if not torch.cuda.is_available():
        pytest.skip("requires an NVIDIA GPU")
    doc = with_scale(read(EXAMPLE))
    head_dim = doc["tile"]["k"]
    tile_n = doc["tile"]["n"]
    doc["body"][4]["for"]["body"][4]["elementwise"]["operand"] = 1.0 / math.sqrt(head_dim)
    module = lower(view(doc), target_for(load_device("sm86"))).build()
    failures, rows = [], []
    for batch, seq, model, heads in ((1, 64, 512, 8), (2, 128, 256, 4), (1, 1024, 512, 8)):
        assert model // heads == head_dim, "the document's tile.k pins the head dimension"
        assert seq % tile_n == 0, "a ragged key edge is a document defect, not a kernel one"
        generator = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = (
            torch.randn(
                batch, heads, seq, head_dim, dtype=torch.float16, device="cuda", generator=generator
            )
            for _ in range(3)
        )
        got = getattr(module, doc["kernel"])(q, k, v)
        torch.cuda.synchronize()
        reference = group_sdpa(q, k, v)
        floor = sdpa_atol_floor(q, k, v)
        atol = max(ATOL, floor)
        shape_id = f"{batch}x{seq}x{model}x{heads}"
        result = compare(got, reference, shape_id, atol=atol, rtol=RTOL)
        bound = atol + RTOL * reference.double().abs()
        margin = float(((got.double() - reference.double()).abs() / bound).max())
        rows.append(f"{shape_id:20s} floor {floor:.5f}  atol {atol:.5f}  margin {margin:.3f}")
        if not result.ok:
            failures.append(result)
    with capsys.disabled():
        print("\n" + "\n".join(rows))
    assert not failures, "\n".join(str(result) for result in failures)
