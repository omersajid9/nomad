"""The fused RMSNorm -> GEMM CUDA lowering on CPU (runs in CI).

Three things are checked here: the fused region matches and emits, the emitted device source really
compiles for sm_86 (`nvcc -ptx`, which needs no GPU), and the RMSNorm math in the generated source
is structurally what the reference computes -- fp32 accumulation, `eps` inside the `rsqrt`, and the
normalized activation rounded to f16 exactly once. Correctness against the PyTorch reference is a
G4 question and cannot be answered on this machine: there is no NVIDIA driver here, so nothing in
this file executes a kernel.

The existing `single` / tiled-GEMM path is covered here too, because the CUDA entry point now
routes between two templates and the GEMM route must be bit-identical to calling it directly.
"""

import copy
from pathlib import Path

import pytest
import yaml

from nomad.devicespec.spec import load_device
from nomad.graph.plan import PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.harness.lower import compile_ptx, find_nvcc
from nomad.harness.templates import kernel_doc_for_group
from nomad.lowering import target_for
from nomad.lowering.common import LoweringError
from nomad.lowering.cuda import lower as lower_cuda
from nomad.lowering.cuda import template_for
from nomad.lowering.cuda.fused_norm_gemm import lower, match
from nomad.lowering.cuda.tiled_gemm import lower as lower_tiled_gemm
from nomad.pkir.models import PkirDoc
from nomad.reference.block import graph_attention_block

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "norm_qkv.pkir.yaml"
GEMM_EXAMPLE = ROOT / "examples" / "qkv_proj.pkir.yaml"

needs_nvcc = pytest.mark.skipif(find_nvcc() is None, reason="nvcc is not available on this host")


@pytest.fixture
def doc() -> dict:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


@pytest.fixture
def gemm_doc() -> dict:
    return yaml.safe_load(GEMM_EXAMPLE.read_text(encoding="utf-8"))


def merge_epilogue(doc: dict) -> dict:
    """Rewrite the §7 region's two epilogue steps as the single `acc` -> tensor copy."""
    doc = copy.deepcopy(doc)
    store = doc["body"][-1]["copy"]
    doc["buffers"].pop(store["src"])
    doc["body"] = doc["body"][:2] + [{"copy": {**store, "role": "mma", "src": "acc"}}]
    doc["body"][-1]["copy"].pop("wait", None)
    return doc


def stat_step(doc: dict, i: int) -> dict:
    return next(iter(doc["body"][1]["for"]["body"][i].values()))


def gemm_step(doc: dict, i: int) -> dict:
    return next(iter(doc["body"][6]["for"]["body"][i].values()))


def lowering_error(doc: dict) -> LoweringError:
    with pytest.raises(LoweringError) as info:
        lower(doc)
    return info.value


def fused_plan() -> tuple[GraphDoc, PlanDoc]:
    """The reference attention block with `norm` and `qkv` fused into one `norm_gemm` group."""
    graph = GraphDoc.model_validate(graph_attention_block())
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "attention_block",
            "groups": [
                {
                    "id": "norm_qkv",
                    "pattern": "norm_gemm",
                    "ops": ["norm", "qkv"],
                    "pkir": "kernels/norm_qkv.pkir.yaml",
                },
                *(
                    {
                        "id": op,
                        "pattern": "single",
                        "ops": [op],
                        "pkir": f"kernels/{op}.pkir.yaml",
                    }
                    for op in ("split", "attn", "merge", "out")
                ),
            ],
        }
    )
    return graph, plan


# ---- the example is a valid document that this template covers -------------------------------


def test_the_example_is_a_schema_valid_pkir_document(doc: dict) -> None:
    PkirDoc.model_validate(doc)


def test_the_cuda_entry_point_routes_the_fused_region_to_this_template(doc: dict) -> None:
    gemm = yaml.safe_load(GEMM_EXAMPLE.read_text(encoding="utf-8"))
    assert template_for(doc) == "fused_norm_gemm"
    assert template_for(gemm) == "tiled_gemm"


def test_the_example_reads_the_regions_constants(doc: dict) -> None:
    r = match(doc)
    assert (r.tile, r.stages, r.warps, r.threads) == ((64, 64, 32), 2, (2, 2), 128)
    assert (r.ldx, r.lda, r.ldb, r.ldc) == (40, 40, 40, 68)
    # Xs 10,240 + A 5,120 + B 10,240 + Gs 64 + sq 256 + inv 256 + C 17,408.
    assert r.shared_bytes == 43_584
    assert (r.mean_op, r.mean_operand, r.pinned_k, r.eps) == ("div", 1024.0, 1024, 1.0e-6)


def test_lowering_is_deterministic(doc: dict) -> None:
    assert lower(doc) == lower(copy.deepcopy(doc))


def test_the_region_names_three_inputs_and_one_output(doc: dict) -> None:
    source = lower(doc).source
    assert "torch::Tensor norm_qkv(torch::Tensor x, torch::Tensor g, torch::Tensor w)" in source
    assert "TORCH_CHECK(g.dim() == 1 && g.size(0) == x.size(1)" in source
    assert "const half* __restrict__ G," in source


# ---- the RMSNorm math in the generated source -------------------------------------------------


def test_the_row_statistic_accumulates_in_fp32(doc: dict) -> None:
    source = lower(doc).source
    assert "float sq[BM];" in source  # the carried statistic is fp32, not f16
    assert "float rowsum = 0.0f;  // reduce.init" in source
    assert "const float v = __half2float(Xs[s][r][c]);" in source
    assert "rowsum += v * v;" in source
    assert "sq[r] = rowsum + sq[r];" in source


def test_eps_is_inside_the_rsqrt_and_the_mean_divides_by_the_pinned_extent(doc: dict) -> None:
    source = lower(doc).source
    assert "constexpr float RMS_EPS = 1e-06f;" in source
    assert "float ms = sq[r] / 1024.0f;" in source
    assert "ms = ms + RMS_EPS;" in source
    assert "inv[r] = rsqrtf(ms);" in source
    # ... and the pinned extent the literal divisor relies on is a host-side check (spec §8).
    assert 'TORCH_CHECK(K == 1024, "assume violated: K == 1024");' in source
    assert 'TORCH_CHECK((K % 8) == 0, "assume violated: K % 8 == 0");' in source


def test_the_normalized_activation_is_rounded_to_f16_exactly_once(doc: dict) -> None:
    source = lower(doc).source
    prologue = source.split("const int r = i / BK, c = i % BK;")[1].split("}")[0]
    assert prologue.count("__float2half") == 1, prologue
    assert "const float scale = __half2float(Gs[c]) * inv[r];" in prologue
    assert "As[r][c] = __float2half(__half2float(Xs[s][r][c]) * scale);" in prologue
    # The GEMM epilogue is the activation's only other rounding, and the accumulator stays fp32.
    assert "wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> acc[FM][FN];" in source
    assert source.count("__float2half(Cs[r][c])") == 1


def test_the_mean_divisor_must_be_justified_by_an_assume(doc: dict) -> None:
    doc["assume"] = ["K % 8 == 0"]  # drop the predicate that pins K
    err = lowering_error(doc)
    assert (err.code, err.pointer) == ("L-TEMPLATE", "/body/2/elementwise/operand")
    assert "PKIR v0.2 cannot name K as an operand" in err.message


def test_a_mean_divisor_disagreeing_with_the_assume_is_rejected(doc: dict) -> None:
    doc["body"][2]["elementwise"]["operand"] = 512.0  # the assume still pins K == 1024
    assert lowering_error(doc).pointer == "/body/2/elementwise/operand"


def test_a_reciprocal_scale_is_accepted_when_it_matches_the_assume(doc: dict) -> None:
    doc["body"][2]["elementwise"].update({"op": "scale", "operand": 1.0 / 1024.0})
    assert "float ms = sq[r] * 0.0009765625f;" in lower(doc).source


# ---- the template realizes what the document declares, and nothing more ------------------------


def test_the_example_realizes_every_declared_edge_pad_and_mask(doc: dict) -> None:
    source = lower(doc).source
    # statistics full + free, the row scale, the staged activation + gain, the normalization's
    # publish, the operand free, and the epilogue: one per declared slot edge the realization needs.
    assert source.count("__syncthreads();") == 7
    assert source.count("cp_async_wait<STAGES - 1>();") == 2  # one per pass
    assert source.count("cp_async_wait<0>();") == 1  # pass 1 drained before pass 2 reuses a stage
    assert source.count("const bool ok") == 3  # x, w and the gain all declare `pad: zero`
    assert "if (m0 + r < M && n0 + c < N)" in source


def test_dropping_the_statistics_full_wait_drops_its_barrier(doc: dict) -> None:
    del stat_step(doc, 1)["wait"]
    source = lower(doc).source
    assert source.count("__syncthreads();") == 6
    assert source.count("cp_async_wait<STAGES - 1>();") == 1


def test_dropping_the_operand_full_wait_drops_the_publish_barrier(doc: dict) -> None:
    del gemm_step(doc, 7)["wait"]
    assert lower(doc).source.count("__syncthreads();") == 6


def test_dropping_the_gain_pad_drops_its_zero_fill(doc: dict) -> None:
    del gemm_step(doc, 2)["pad"]
    source = lower(doc).source
    assert source.count("const bool ok") == 2
    assert "Gs[c] = G[k0 + c];  // no pad declared: unguarded" in source


def test_dropping_the_mask_stores_unguarded(doc: dict) -> None:
    del doc["body"][8]["copy"]["mask"]
    assert "if (m0 + r < M" not in lower(doc).source


def test_sync_copies_need_no_cp_async(doc: dict) -> None:
    for step in (stat_step(doc, 0), gemm_step(doc, 0), gemm_step(doc, 1)):
        del step["async"]
    source = lower(doc).source
    assert "cp_async_16(" not in source.split("}  // namespace")[0].split("load_x")[1]
    assert "cp_async_wait<" not in source


def test_a_non_transposed_weight_is_a_template_limit(doc: dict) -> None:
    gemm_step(doc, 7)["transpose_b"] = False
    err = lowering_error(doc)
    assert (err.code, err.pointer) == ("L-TEMPLATE", "/body/6/for/body/7/matmul/transpose_b")


def test_a_non_canonical_slice_names_its_field(doc: dict) -> None:
    gemm_step(doc, 0)["src"] = "x[bm*tile.m : bm*tile.m + tile.m, 0 : tile.k]"
    assert lowering_error(doc).pointer == "/body/6/for/body/0/copy/src"


def test_a_rank_two_gain_is_rejected(doc: dict) -> None:
    doc["tensors"]["g"]["shape"] = ["M", "K"]
    assert lowering_error(doc).pointer == "/tensors/g/shape"


def test_a_misshapen_document_is_a_template_error_not_a_crash(doc: dict) -> None:
    del doc["buffers"]
    assert lowering_error(doc).code == "L-TEMPLATE"


def test_a_tile_that_does_not_fit_in_static_shared_memory_is_a_resource_error(doc: dict) -> None:
    for name in ("Xs", "B"):
        doc["buffers"][name]["stages"] = 4  # 64,064 B > 48 KiB static
    err = lowering_error(doc)
    assert (err.code, err.pointer) == ("L-RESOURCE", "/buffers")


def test_role_named_tiers_lower_without_a_devicespec(doc: dict) -> None:
    """The document names portable roles; the matcher resolves them (contract §2)."""
    assert doc["buffers"]["Xs"]["tier"] == "scratch"
    assert doc["buffers"]["acc"]["tier"] == "accumulator"
    assert lower(doc).function == "norm_qkv"


# ---- it compiles ------------------------------------------------------------------------------


@needs_nvcc
def test_the_generated_device_source_compiles_to_ptx_for_sm86(doc: dict, tmp_path: Path) -> None:
    kernel = lower(doc)
    ptx = compile_ptx(kernel, tmp_path / "norm_qkv.ptx")
    text = ptx.read_text(encoding="utf-8")
    assert ".target sm_86" in text
    assert "mma.sync.aligned" in text  # the tensor-core matmul really is in there
    assert "rsqrt" in text  # and so is the RMSNorm scale
    assert "cp.async.cg.shared.global" in text


# ---- the GEMM / `single` path is unchanged ------------------------------------------------------


def test_the_gemm_example_lowers_identically_through_the_cuda_entry_point() -> None:
    gemm = yaml.safe_load(GEMM_EXAMPLE.read_text(encoding="utf-8"))
    assert lower_cuda(gemm) == lower_tiled_gemm(gemm)


def test_a_portable_gemm_document_lowers_without_lowering_view() -> None:
    """Role-named tiers resolve in the matcher, so a portable document lowers on a direct call.

    `nomad.lowering.lower` normally hands the template a `lowering_view`, which has already
    rewritten each tier onto its physical name; resolving roles here as well means the document
    does not have to be pre-processed to reach the CUDA template (contract §2, §3).
    """
    portable = yaml.safe_load(
        (ROOT / "examples" / "qkv_proj_trn2.pkir.yaml").read_text(encoding="utf-8")
    )
    assert portable["buffers"]["A"]["tier"] == "scratch"
    assert portable["buffers"]["acc"]["tier"] == "accumulator"
    assert list(portable["placement"]) == ["default"]
    region = lower_tiled_gemm(portable).region
    assert region.tile == (64, 64, 32)
    assert region.warps == (1, 1)  # the portable document places one worker over the whole tile


def test_a_merged_epilogue_is_the_same_region(gemm_doc: dict) -> None:
    """`fill, for, copy` -- the epilogue written as one acc -> tensor copy -- is covered too.

    An agent that does not stage the accumulator through a declared scratch tile has written the
    same region with a shorter schedule; the template realizes it per warp, one MMA fragment at a
    time, which is the sm86 realization of a register -> memory accumulator move (pkir-spec §4).
    """
    merged = merge_epilogue(gemm_doc)
    r = lower_tiled_gemm(merged).region
    assert r.merged_epilogue is True
    assert r.smem_parts == (10_240, 10_240, 4_096)  # no tile-sized scratch, 1 KiB per warp
    source = lower_tiled_gemm(merged).source
    assert "wmma::store_matrix_sync(&Fs[warp][0][0], acc[i][j], LDC," in source
    assert source.count("__syncwarp();") == 2
    assert "__float2half(Fs[warp][idx / MMA_N][idx % MMA_N])" in source
    assert "if (m0 + r < M && n0 + c < N)" in source  # `mask: true` is still a bounds check


def test_a_merged_epilogue_still_realizes_the_loop_edges(gemm_doc: dict) -> None:
    merged = merge_epilogue(gemm_doc)
    source = lower_tiled_gemm(merged).source
    # operand full + operand free; the merged epilogue needs no block-wide barrier of its own.
    assert source.count("__syncthreads();") == 2
    assert source.count("cp_async_wait<STAGES - 1>();") == 1


def test_an_unknown_top_level_arity_says_which_shapes_are_covered(gemm_doc: dict) -> None:
    gemm_doc["body"].append(gemm_doc["body"][-1])
    with pytest.raises(LoweringError) as info:
        lower_tiled_gemm(gemm_doc)
    assert info.value.pointer == "/body"
    assert "the epilogue merged into one acc -> tensor copy" in info.value.message
    assert "this body has 5 top-level steps" in info.value.message


def test_a_footprint_over_the_static_limit_takes_shared_memory_dynamically(gemm_doc: dict) -> None:
    """G1 checks `memory_tiers.shared.max_per_block_bytes`, so G3 must admit the same ceiling.

    Past 48 KiB a `__shared__` array does not compile, so the template slices one dynamic block
    and the host raises `cudaFuncAttributeMaxDynamicSharedMemorySize` to match.
    """
    target = target_for(load_device("sm86"))
    assert (target.static_shared_bytes, target.max_shared_bytes) == (49_152, 101_376)
    for name in ("A", "B"):
        gemm_doc["buffers"][name]["stages"] = 4  # 58,368 B: over 48 KiB, under the device ceiling
    kernel = lower_tiled_gemm(gemm_doc, target)
    assert kernel.region.shared_bytes == 58_368
    source = kernel.source
    assert "extern __shared__ __align__(16) char nomad_smem[];" in source
    assert "half (*As)[BM][LDA] = reinterpret_cast<half (*)[BM][LDA]>(nomad_smem);" in source
    assert "float (*Cs)[LDC] = reinterpret_cast<float (*)[LDC]>(nomad_smem + 40960);" in source
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize, 58368));" in source
    assert "gemm_kernel<<<grid, THREADS, 58368, at::cuda::getCurrentCUDAStream()>>>(" in source


def test_a_footprint_over_the_device_ceiling_is_still_a_resource_error(gemm_doc: dict) -> None:
    target = target_for(load_device("sm86"))
    for name in ("A", "B"):
        gemm_doc["buffers"][name]["stages"] = 9  # 109,568 B > memory_tiers.shared's 101,376 B
    with pytest.raises(LoweringError) as info:
        lower_tiled_gemm(gemm_doc, target)
    assert (info.value.code, info.value.pointer) == ("L-RESOURCE", "/buffers")
    assert "101376 B per-block ceiling" in info.value.message


def test_the_fused_region_takes_shared_memory_dynamically_too(doc: dict) -> None:
    target = target_for(load_device("sm86"))
    for name in ("Xs", "B"):
        doc["buffers"][name]["stages"] = 3
    kernel = lower(doc, target)
    assert kernel.region.shared_bytes == 53_824
    source = kernel.source
    assert "extern __shared__ __align__(16) char nomad_smem[];" in source
    assert "float* sq = reinterpret_cast<float*>(nomad_smem" in source
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize, 53824));" in source


def test_the_gemm_scaffold_is_unchanged() -> None:
    """`_gemm_doc` is what every agent run starts from, so it must not drift."""
    from nomad.reference.block import graph_qkv_proj

    graph = GraphDoc.model_validate(graph_qkv_proj())
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "qkv_proj",
            "groups": [
                {
                    "id": "qkv_proj",
                    "pattern": "single",
                    "ops": ["qkv_proj"],
                    "pkir": "kernels/qkv_proj.pkir.yaml",
                }
            ],
        }
    )
    scaffold = kernel_doc_for_group(graph, plan, plan.groups[0], "sm86")
    example = yaml.safe_load(GEMM_EXAMPLE.read_text(encoding="utf-8"))
    # The scaffold is the §7 region with the group's own boundary names.
    assert scaffold["buffers"] == example["buffers"]
    assert scaffold["placement"] == example["placement"]
    assert scaffold["tile"] == example["tile"] and scaffold["grid"] == example["grid"]
    assert len(scaffold["body"]) == 4
    assert lower_cuda(scaffold).region == lower_tiled_gemm(example).region


# ---- the scaffold ------------------------------------------------------------------------------


def test_a_norm_gemm_group_scaffolds_the_fused_region() -> None:
    graph, plan = fused_plan()
    scaffold = kernel_doc_for_group(graph, plan, plan.groups[0], "sm86")
    PkirDoc.model_validate(scaffold)
    assert scaffold["kernel"] == "norm_qkv"
    # The group's boundary tensors, in group-input order, and the graph's own eps.
    assert list(scaffold["tensors"]) == ["x", "g", "w_qkv", "qkv"]
    assert scaffold["tensors"]["qkv"]["out"] is True
    assert scaffold["body"][3]["elementwise"]["operand"] == 1.0e-6
    assert template_for(scaffold) == "fused_norm_gemm"


def test_an_unpinned_scaffold_reports_where_to_pin_the_normalized_axis() -> None:
    """The attention block's `D` is symbolic, so the scaffold cannot pin it -- and says so."""
    graph, plan = fused_plan()
    scaffold = kernel_doc_for_group(graph, plan, plan.groups[0], "sm86")
    assert scaffold["assume"] == ["K % 8 == 0"]
    err = lowering_error(scaffold)
    assert (err.code, err.pointer) == ("L-TEMPLATE", "/body/2/elementwise/operand")


def test_a_pinned_scaffold_lowers() -> None:
    graph, plan = fused_plan()
    scaffold = kernel_doc_for_group(graph, plan, plan.groups[0], "sm86")
    scaffold["assume"] = ["K == 1024", "K % 8 == 0"]
    scaffold["body"][2]["elementwise"]["operand"] = 1024.0
    assert lower_cuda(scaffold).function == "norm_qkv"


def test_an_unfused_group_still_scaffolds_the_skeleton() -> None:
    """An op kind no template covers keeps its v0 behaviour: a schema-valid skeleton.

    This read `fused_plan()`'s `plan.groups[1]` -- the block's `split` -- while a `layout` group
    had no template at all. It has one now (`harness/templates.py` emits the head split and merge
    as index maps), so the case moved to an op kind the IR itself cannot spell. The point is
    unchanged and still worth holding: a group the scaffolder declines gets a document that
    *parses*, so the agent's first diagnostic is the honest one about the op kind
    (`S-UNSUPPORTED`, pinned in `test_graph_open.py`) and never a schema error about the skeleton.
    """
    graph = GraphDoc.model_validate(
        {
            "graph": "activation",
            "params": ["M", "K"],
            "tensors": {
                "x": {"shape": ["M", "K"], "dtype": "f16"},
                "y": {"shape": ["M", "K"], "dtype": "f16", "out": True},
            },
            "ops": [{"id": "act", "kind": "gelu", "in": ["x"], "out": ["y"]}],
        }
    )
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "activation",
            "groups": [
                {"id": "act", "pattern": "single", "ops": ["act"], "pkir": "kernels/act.pkir.yaml"}
            ],
        }
    )
    skeleton = kernel_doc_for_group(graph, plan, plan.groups[0], "sm86")
    PkirDoc.model_validate(skeleton)
    assert skeleton["body"] == [] and skeleton["tensors"] == {}
