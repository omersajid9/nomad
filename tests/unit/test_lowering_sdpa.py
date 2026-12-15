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
HEAD32 = ROOT / "examples" / "sdpa_head32.pkir.yaml"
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


def step_at(body: list, kind: str, **fields) -> int:
    """The index of the one step of `kind` whose fields match -- located by what the step *is*.

    Hard-coded step indices are a liability in this file. The normative region gained a `mask` on
    the ragged key edge after these tests were written and every index below it shifted by one, so
    a mutation test aimed at `body[17]` silently started mutating the `layout`. Locating a step by
    its kind and a discriminating field survives the next insertion too.
    """
    hits = [
        i
        for i, step in enumerate(body)
        if list(step) == [kind] and all(step[kind].get(k) == v for k, v in fields.items())
    ]
    assert len(hits) == 1, f"expected exactly one `{kind}` step with {fields}, found {hits}"
    return hits[0]


def with_scale(doc: dict, operand: float = 0.125) -> dict:
    """The region plus *another* `elementwise` score scale -- only useful as a double-scale mutant.

    Every normative document and the scaffold now declare the scale themselves, so this no longer
    repairs anything; what it builds is a document that scales twice. It is kept for exactly that
    test (`test_a_second_score_scale_is_refused_rather_than_applied_twice`).
    """
    doc = copy.deepcopy(doc)
    body = loop_body(doc)
    body.insert(
        step_at(body, "matmul", acc="Sc") + 1,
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


def without_scale(doc: dict) -> dict:
    """The region with its score scale dropped -- what the documents said before the scale landed.

    The step is *optional* in the template, which is a real capability rather than a leftover: a
    plan that folds the scale upstream would emit a region without it. This builds that document.
    """
    doc = copy.deepcopy(doc)
    body = loop_body(doc)
    body.pop(step_at(body, "elementwise", op="scale"))
    return doc


def without_mask(doc: dict) -> dict:
    """The region with its score `mask` step dropped -- the mutant the realization must follow."""
    doc = copy.deepcopy(doc)
    body = loop_body(doc)
    body.pop(step_at(body, "mask", dst="Sc"))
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
    # the ragged-key-edge mask, in GLOBAL key coordinates against the `S` param
    assert region.mask == ("(((kt * BN) + c) < S)", "-INFINITY")
    assert region.scale == 0.125  # 1/sqrt(tile.k): the attention scale, before the softmax
    assert region.pad == (True, True, True)
    assert region.async_copy == (True, True, True)
    assert region.store_mask is True


def test_the_causal_variant_differs_by_the_predicate_and_the_trip_count(doc, causal_doc, target):
    """Both regions mask; causality is in the *predicate* and the trip count, not in the step.

    An earlier version of this test asserted "the causal variant is the non-causal one plus a
    `mask`". That was a coincidence of a defective document, not a property of causality: the
    non-causal region needs a `mask` of its own on the ragged key edge, because a zero-padded key
    scores 0.0 and `exp(0 - m)` lands in the softmax denominator of every query row.

    The causal region needs no *separate* key-edge predicate, and the reason is the non-obvious
    part: a key index at or past `S` is greater than every valid query index (queries are also
    bounded by `S`), so `q_idx >= k_idx` already excludes it. One predicate does both jobs.
    """
    plain, causal = (match(view(d), target) for d in (doc, causal_doc))
    assert plain.mask is not None and causal.mask is not None
    # both predicates are in GLOBAL coordinates, with `index` bound to the tile-local row/column
    assert plain.mask[0] == "(((kt * BN) + c) < S)"
    assert causal.mask[0] == "(((bm * BM) + r) >= ((kt * BN) + c))"
    assert plain.mask[1] == causal.mask[1] == "-INFINITY"  # -inf before the softmax, not 0 after
    assert plain.trips == "((S + BN - 1) / BN)"
    assert causal.trips == "(((bm * BM) + BM) / BN)"  # truncated at the diagonal (contract §10.3)


def test_the_head_dimension_is_the_tile_so_the_second_binding_is_its_own_document(target):
    """`TASK_SHAPES["block_v0"]` binds `D/H` to 64 and to 32, and those are two documents.

    `tile.k` *is* the head dimension -- every slice reads `0 : tile.k` and the body declares no loop
    over the head axis -- so a binding whose `D / H` differs is a different document, not a
    different launch. `examples/sdpa_head32.pkir.yaml` is the 32-wide one, and this pins that it
    differs from the 64-wide document in exactly the two lines its header claims.
    """
    region = match(view(read(HEAD32)), target)
    assert region.tile == (64, 32, 32)
    assert region.warps == (2, 2) and region.threads == 128  # the same block, a narrower tile
    assert region.mask == ("(((kt * BN) + c) < S)", "-INFINITY")  # the key-edge repair came along
    base, narrow = (read(path) for path in (EXAMPLE, HEAD32))
    assert narrow["tile"] == {**base["tile"], "k": 32}
    assert narrow["placement"]["default"]["worker_tile"]["unit"] == ["tile.m / 2", "tile.k / 2"]
    # the attention scale tracks tile.k, because tile.k IS the head dimension
    assert region.scale == 32**-0.5 == 0.1767766952966369
    for key in ("buffers", "tensors", "grid", "assume", "params"):
        assert narrow[key] == base[key], f"{key} must be identical: it is written in tile.* terms"
    # the bodies differ in exactly one place: that operand. Everything else is in tile.* terms.
    assert without_scale(narrow)["body"] == without_scale(base)["body"]


def test_a_worker_unit_that_only_coincidentally_partitions_is_refused_when_narrowed(target):
    """The trap the normative documents no longer contain, and that the lowering must still catch.

    `placement` describes how the workers tile the carried accumulator `acc [tile.m, tile.k]`, not
    the score tile. `[tile.m / 2, tile.n]` tiles `[64, 64]` as 2x2 and is consistent with
    `workers: 4` -- but only because `tile.n` *happens* to equal `tile.k / 2` at the block's first
    binding. Halve `tile.k` and that same unit tiles `[64, 32]` as a 2x1 grid: two workers, not the
    four declared.

    The examples and `_sdpa_doc` now write `[tile.m / 2, tile.k / 2]`, which is identical in value
    at 64 and correct at 32, so narrowing them is genuinely the one-line `tile.k` edit it looks
    like -- asserted first here. The coincidence is still legal PKIR that an agent can write by
    hand, so the refusal is asserted too, located and naming the grid it got.
    """
    # the normative spelling narrows cleanly: no placement edit needed
    narrowed = read(EXAMPLE)
    narrowed["tile"]["k"] = 32
    assert narrowed["placement"]["default"]["worker_tile"]["unit"] == ["tile.m / 2", "tile.k / 2"]
    assert match(view(narrowed), target).warps == (2, 2)

    # the coincidental spelling does not, and says so
    mutant = read(EXAMPLE)
    mutant["tile"]["k"] = 32
    mutant["placement"]["default"]["worker_tile"]["unit"] = ["tile.m / 2", "tile.n"]
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    code, pointer = located(exc)
    assert (code, pointer) == ("L-TEMPLATE", "/placement/sm86/warps")
    assert "expected 2" in exc.value.message
    assert "carried accumulator [64, 32] as a 2x1 worker grid" in exc.value.message


def test_a_narrower_tile_drops_out_of_the_dynamic_shared_memory_path(target):
    """The footprint is the document's, so the 32-wide region fits the 48 KiB static limit.

    Not cosmetic: the dynamic path costs a `cudaFuncSetAttribute` call per launch and an
    `extern __shared__` base pointer, and emitting it for a region that does not need it would be
    realizing something the document does not ask for.
    """
    wide, narrow = (lower(view(read(path)), target).source for path in (EXAMPLE, HEAD32))
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize" in wide
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize" not in narrow
    assert "__shared__ __align__(128) half Qs[BM][LDQ];" in narrow


def test_the_attention_scaffold_matches_once_its_sequence_length_is_pinned(target):
    region = match(view(attention_doc()), target)
    assert region.form == "flat"
    assert region.tensors == ("qkv",)
    assert region.out_tensor == "o2"
    assert region.pinned == ("S", 77)


def test_the_score_scale_is_realized_only_when_declared(doc, target):
    """The step is optional, and the realization follows the document in both directions."""
    assert match(view(doc), target).scale == 0.125
    assert match(view(without_scale(doc)), target).scale is None
    scaled = lower(view(doc), target).source
    plain = lower(view(without_scale(doc)), target).source
    assert "constexpr float SCORE_SCALE = 0.125f" in scaled
    assert "SCORE_SCALE" not in plain
    assert "the document declares no score scale" in plain  # said, not silently dropped
    # the scale reaches the exponential's argument: it is applied before the row max, which is
    # where a row *scale* has to go (softmax is invariant under a row offset, not a row scale)
    assert scaled.index("SCORE_SCALE;") < scaled.index("rmax[r] = mx;")


# ------------------------------------------------------------------------------------- emission


def test_the_emitted_source_accumulates_in_fp32_and_rounds_f16_once_per_path(doc, target):
    source = lower(view(doc), target).source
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
@pytest.mark.parametrize(
    ("path", "masked"),
    [(EXAMPLE, True), (CAUSAL, True), (HEAD32, True), (EXAMPLE, False)],
    ids=["key-edge", "causal", "head32", "unmasked"],
)
def test_the_emitted_device_source_compiles_for_sm86(path, masked, target, tmp_path):
    doc = read(path)
    kernel = lower(view(doc if masked else without_mask(doc)), target)
    ptx = compile_ptx(kernel, tmp_path / f"{path.stem}-{masked}.ptx")
    text = ptx.read_text(encoding="utf-8")
    assert "wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32" in text  # fp32 tensor-core accumulate
    assert "ex2.approx.f32" in text  # the `elementwise exp` realization
    assert "cvt.rn.f16.f32" in text  # the two roundings, nearest-even
    assert "div.rn.f32" in text  # the epilogue `rescale op: div`
    assert "cp.async.cg.shared.global" in text  # the declared `async: true` staging
    # the `mask` step is the only source of a predicated select, in either predicate's spelling:
    # both normative documents declare one, and dropping it takes the `selp` out of the PTX
    assert ("selp.f32" in text) == masked


@needs_nvcc
def test_the_attention_region_compiles_for_sm86(target, tmp_path):
    """The scaffold now carries its own score scale, so this must *not* add a second one."""
    doc = attention_doc()
    body = loop_body(doc)
    # 1/sqrt(tile.k): the scaffold's own scale, not one this test supplied
    assert body[step_at(body, "elementwise", op="scale")]["elementwise"]["operand"] == 0.125
    kernel = lower(view(doc), target)
    assert "constexpr float SCORE_SCALE = 0.125f" in kernel.source
    assert compile_ptx(kernel, tmp_path / "attention.ptx").exists()


def test_a_second_score_scale_is_refused_rather_than_applied_twice(target):
    """Double-scaling is a G4-only defect in general, but on *this* path G3 catches it.

    `harness/templates.py::_sdpa_doc` emits the scale itself now, so a document that also carries
    an agent-added one scores `1/tile.k` instead of `1/sqrt(tile.k)` -- a wrong answer that G1 and
    G2 cannot see, because both documents are well formed. Here the step *sequence* catches it: the
    template admits at most one optional `elementwise` between the matmul and the fifteen
    online-softmax steps, so a 22-step loop body is refused, located, at the loop.

    This does not generalize. A consumer of `rewrites.Facts.attn_scale_folded` that scaled the `q`
    rows of `w_qkv` would double-scale with *no* change to this body, and nothing short of G4 would
    notice -- which is why that field is documented as recorded-and-not-consumed.
    """
    with pytest.raises(LoweringError) as exc:
        lower(view(with_scale(attention_doc())), target)
    code, pointer = located(exc)
    assert (code, pointer) == ("L-TEMPLATE", "/body/4/for/body")
    assert "22 steps" in exc.value.message


# ----------------------------------------------------- realize only what the document declares


def test_dropping_a_declared_wait_removes_exactly_that_barrier(doc, target):
    before = lower(view(doc), target).source
    mutant = copy.deepcopy(doc)
    body = loop_body(mutant)
    body[step_at(body, "matmul", acc="acc")]["matmul"].pop("wait")  # the output matmul's Ph/Vt full
    after = lower(view(mutant), target).source
    assert "operand `full`: Ph and Vt are published" in before
    assert "operand `full`: Ph and Vt are published" not in after
    assert "the output matmul declares no `full` wait: none emitted" in after
    assert after.count("__syncthreads();") == before.count("__syncthreads();") - 1


def test_dropping_a_declared_pad_removes_exactly_that_guard(doc, target):
    before = lower(view(doc), target).source
    mutant = copy.deepcopy(doc)
    body = loop_body(mutant)
    body[step_at(body, "copy", dst="Ks[kt]")]["copy"].pop("pad")  # the key tile's `pad: zero`
    after = lower(view(mutant), target).source
    assert before.count("// pad: zero") == 3
    assert after.count("// pad: zero") == 2
    assert "no pad declared: unguarded" in after


def test_dropping_the_stores_mask_removes_the_bounds_check(doc, target):
    """`mask: true` on the store is the QUERY-axis guard -- a different axis from the score mask."""
    mutant = copy.deepcopy(doc)
    mutant["body"][step_at(mutant["body"], "copy", mask=True)]["copy"].pop("mask")
    assert "if (m0 + r < S) Og[" not in lower(view(mutant), target).source
    assert "if (m0 + r < S) Og[" in lower(view(doc), target).source


@pytest.mark.parametrize("name", ["doc", "causal_doc"])
def test_dropping_the_mask_step_removes_the_predicate(name, target, request):
    """Both normative documents declare a score `mask`, so both must lose its guard when it goes."""
    source = request.getfixturevalue(name)
    before = lower(view(source), target).source
    after = lower(view(without_mask(source)), target).source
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
    body = loop_body(mutant)
    body[step_at(body, "rescale", dst="l")] = {"copy": {"role": "vec", "src": "rsum", "dst": "l"}}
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
    body = loop_body(mutant)
    body[step_at(body, "mask", dst="Sc")]["mask"]["where"] = "bm*tile.m + q_idx >= nonsense"
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    code, pointer = located(exc)
    assert code == "L-TEMPLATE"
    assert pointer.endswith("/mask/where")
    assert "the names in scope are" in exc.value.message


def test_a_where_that_is_not_a_predicate_is_refused(causal_doc, target):
    mutant = copy.deepcopy(causal_doc)
    body = loop_body(mutant)
    body[step_at(body, "mask", dst="Sc")]["mask"]["where"] = "bm*tile.m + q_idx"
    with pytest.raises(LoweringError) as exc:
        lower(view(mutant), target)
    assert located(exc)[0] == "L-TEMPLATE"
    assert "must be a predicate" in exc.value.message


def test_a_where_may_name_a_param_and_combine_comparisons(causal_doc, target):
    """A conjunction over a `param`, which §10.3 allows: causality AND the key edge together.

    The causal region does not *need* the second clause -- a key past `S` is above every valid
    query index -- but spelling it is legal, and the printer must handle `&&` and a `param`.
    """
    mutant = copy.deepcopy(causal_doc)
    body = loop_body(mutant)
    body[step_at(body, "mask", dst="Sc")]["mask"]["where"] = (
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


def test_the_derived_tolerance_for_this_pattern_is_registered():
    """The floor is production data, not a number this test invented: `GROUP_ATOL[("sdpa",)]`.

    `docs/tolerances.md` §7 asks for a floor derived from the case's own operands. It lives in
    `nomad.difftest.groups.sdpa_atol`, keyed exactly as `GROUP_REFERENCES[("sdpa",)]` is, so G4
    picks it up for any `sdpa` group without a caller choosing a constant. This test needs no GPU:
    it checks the wiring, and the GPU handover below checks the number.
    """
    from nomad.difftest.groups import GROUP_ATOL, sdpa_atol
    from nomad.reference.block import GROUP_REFERENCES

    assert ("sdpa",) in GROUP_REFERENCES
    assert GROUP_ATOL[("sdpa",)] is sdpa_atol


@pytest.mark.gpu
def test_difftest_against_the_group_reference(capsys):
    """G4 for the `single` `sdpa` group, on hardware. Deselected everywhere without a GPU.

    This is the judgement this box cannot make. It builds the region lowered from
    `examples/sdpa.pkir.yaml` **plus the score scale the reference applies**, runs it over the
    block's own shape bindings and compares against `GROUP_REFERENCES[("sdpa",)]` at
    `max(ATOL, GROUP_ATOL[("sdpa",)](...))` -- derived per case, never a constant picked to pass.

    Two things are stated here rather than hidden, because they are properties of the *document*,
    not of the kernel, and a failure should be read as such:

    * the `elementwise` score scale is the document's own now, and it is asserted here rather than
      supplied, because omitting it was the defect behind the block's first G4 result: 153,435 of
      157,696 elements wrong. `1/sqrt(tile.k)` is checked against `1/sqrt(head_dim)` so that a
      document narrowed to another head dimension cannot drift from the reference's scale;
    * `S = 77` with `tile.n = 32` is the RAGGED KEY EDGE, and it is a deliberate positive case: it
      is the only binding here that exercises the document's score `mask`. The last key tile holds
      19 padded columns, each reading as zero under `pad: zero` and therefore scoring exactly 0.0;
      `exp(0 - m)` would land in the softmax denominator of every query row, valid rows included,
      and the store's `mask: true` is on the query axis and cannot undo it. Without the mask this
      binding fails by max|err| 0.073 with the row-0 denominator inflated 1.23x. If it fails *with*
      the mask, the realization of the predicate is wrong, not the document.

    The margin of every binding is printed, because §7.5 asks for the margin to be published
    alongside the verdict.
    """
    import torch

    from nomad.difftest.groups import RTOL, sdpa_atol
    from nomad.difftest.harness import ATOL, compare
    from nomad.reference.block import group_sdpa

    if not torch.cuda.is_available():
        pytest.skip("requires an NVIDIA GPU")
    doc = read(EXAMPLE)
    head_dim = doc["tile"]["k"]
    body = loop_body(doc)
    declared = body[step_at(body, "elementwise", op="scale")]["elementwise"]["operand"]
    assert declared == pytest.approx(1.0 / math.sqrt(head_dim)), (
        "the document's score scale must be 1/sqrt(tile.k): the reference scales by "
        "1/sqrt(head_dim) and tile.k is the head dimension"
    )
    module = lower(view(doc), target_for(load_device("sm86"))).build()
    failures, rows = [], []
    # 77 is the block's own sequence length and the ragged-key-edge case; the rest divide tile.n
    shapes = ((1, 64, 512, 8), (2, 77, 256, 4), (2, 128, 256, 4), (1, 1024, 512, 8))
    for batch, seq, model, heads in shapes:
        assert model // heads == head_dim, "the document's tile.k pins the head dimension"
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
        floor = sdpa_atol(q, k, v)  # GROUP_ATOL[("sdpa",)], the derived floor G4 itself applies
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
