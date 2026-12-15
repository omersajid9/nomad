"""PKIR v0.3: carried running state, predicated tiles, and two checks the mutants found missing.

These are the constructs `docs/portability-contract.md` §10 adds and `docs/pkir-spec.md` §9 asks
for: register-resident running state for online softmax (§9's "the construct that makes SDPA
organizable as a region") and masks beyond rectangular tiles. The claims here are *static* ones
only -- schema, extents, carry discipline, device capability -- because there is no GPU and no
Trainium runtime on the machine this file was written on. Whether a lowering realizes them
correctly is G3/G4's question, and `test_the_region_reaches_the_lowering_and_is_now_covered` pins
the honest split from the G3 side: the region is admitted at G1/G2 and, since
`lowering/cuda/sdpa.py` landed, *lowers* at G3 with the three constructs visible in the emitted
source. It asserted `L-TEMPLATE` while no backend covered the region; that premise is obsolete, and
the uncovered-region half of the split is still pinned by `test_graph_open.py`.

Half of this file is deliberately about *not* rejecting valid programs. A checker that rejects a
correct online-softmax region would block the agent loop more effectively than no checker at all,
so every obligation has a positive case next to its negative one.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from nomad.devicespec.spec import DeviceSpec, load_device, load_device_from_path
from nomad.diagnostics import Diagnostic
from nomad.graph.plan import Group, PlanDoc, load_plan
from nomad.graph.schema import GraphDoc, load_graph
from nomad.harness.workspace import init_run
from nomad.lowering import lower
from nomad.lowering.common import LoweringError
from nomad.pkir.models import STEP_KINDS, Buffer, PkirDoc, parse_pkir, step_kind
from nomad.pkir.static import check_pkir
from nomad.reference.block import graph_attention_block
from nomad.verifier import verify_region
from nomad.yaml_lines import load_yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
DEVICES = ROOT / "src" / "nomad" / "devices"
SDPA = EXAMPLES / "sdpa.pkir.yaml"
SDPA_CAUSAL = EXAMPLES / "sdpa_causal.pkir.yaml"
KERNEL = "kernels/qkv_proj.pkir.yaml"

needs_trn2 = pytest.mark.skipif(
    not (DEVICES / "trn2.yaml").is_file(),
    reason="devices/trn2.yaml is the TRN2 track's deliverable",
)


# --------------------------------------------------------------------------- helpers


def attn_plan() -> tuple[GraphDoc, PlanDoc]:
    """The reference attention block, with the `sdpa` op as its own group."""

    graph = GraphDoc.model_validate(graph_attention_block())
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "attention_block",
            "groups": [
                {
                    "id": op,
                    "pattern": "attention" if op == "attn" else "single",
                    "ops": [op],
                    "pkir": f"kernels/{op}.pkir.yaml",
                }
                for op in ("norm", "qkv", "split", "attn", "merge", "out")
            ],
        }
    )
    return graph, plan


def sdpa_doc(path: Path = SDPA) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def g1_attn(tmp_path: Path, data: dict[str, Any], device: DeviceSpec) -> list[Diagnostic]:
    """Run G1 for an `attn`-group document against `device`."""

    graph, plan = attn_plan()
    path = tmp_path / "attn.pkir.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    doc, diags = parse_pkir(path, display="attn.pkir.yaml")
    assert diags == [], [d.to_dict() for d in diags]
    assert doc is not None
    _, lines = load_yaml(path)
    return check_pkir(doc, device, plan.group("attn"), graph, plan, "attn.pkir.yaml", lines)


def parse_errors(tmp_path: Path, data: dict[str, Any]) -> list[Diagnostic]:
    path = tmp_path / "attn.pkir.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    doc, diags = parse_pkir(path, display="attn.pkir.yaml")
    assert doc is None, "expected a schema rejection"
    return diags


def qkv_run(tmp_path: Path) -> Path:
    return init_run("qkv_proj", tmp_path / "run", start="unfused")


def g1_qkv(run: Path, data: dict[str, Any], device: DeviceSpec) -> list[Diagnostic]:
    """Run G1 for the canonical GEMM scaffold, the region every agent run starts from."""

    (run / KERNEL).write_text(yaml.safe_dump(data, sort_keys=False))
    doc, diags = parse_pkir(run / KERNEL, display=KERNEL)
    assert diags == [], [d.to_dict() for d in diags]
    assert doc is not None
    _, lines = load_yaml(run / KERNEL)
    graph, _ = load_graph(run / "graph.yaml")
    plan, _ = load_plan(run / "plan.yaml")
    return check_pkir(doc, device, plan.groups[0], graph, plan, KERNEL, lines)


def codes(diags: list[Diagnostic]) -> set[str]:
    return {d.code for d in diags}


def messages(diags: list[Diagnostic]) -> str:
    return " | ".join(d.message for d in diags)


def loop_body(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The K-loop's step list: the one `for` among the top-level steps."""

    return next(step["for"]["body"] for step in data["body"] if "for" in step)


def device_without(tmp_path: Path, dotted: str) -> DeviceSpec:
    """`sm86.yaml` with one key removed, to exercise contract §7's skip rule."""

    data = yaml.safe_load((DEVICES / "sm86.yaml").read_text())
    node = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node.pop(parts[-1], None)
    path = tmp_path / "device.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return load_device_from_path(path)


# ------------------------------------------------------- the worked regions (positive)


@pytest.mark.parametrize("path", [SDPA, SDPA_CAUSAL], ids=["sdpa", "sdpa_causal"])
def test_the_online_softmax_region_is_a_valid_document(path: Path) -> None:
    doc, diags = parse_pkir(path)
    assert diags == [], [d.to_dict() for d in diags]
    assert doc is not None
    assert doc.kernel == "attn"
    carried = sorted(name for name, buffer in doc.buffers.items() if buffer.carry)
    assert carried == ["acc", "l", "m"], "the running output, row sum and row max are the carry"


@pytest.mark.parametrize("path", [SDPA, SDPA_CAUSAL], ids=["sdpa", "sdpa_causal"])
def test_the_online_softmax_region_passes_g1_on_both_devices(tmp_path, path: Path) -> None:
    """The headline, for the SDPA region: one document, two devices, zero PKIR edits."""

    data = sdpa_doc(path)
    names = ["sm86", "trn2"] if (DEVICES / "trn2.yaml").is_file() else ["sm86"]
    for name in names:
        diags = g1_attn(tmp_path, data, load_device(name))
        assert diags == [], [d.to_dict() for d in diags]


@pytest.mark.parametrize("path", [SDPA, SDPA_CAUSAL], ids=["sdpa", "sdpa_causal"])
def test_the_online_softmax_region_is_also_g2_clean(path: Path) -> None:
    """Carried state and a predicated tile do not break the slot/safety verifier."""

    doc, _ = parse_pkir(path)
    _, lines = load_yaml(path)
    group = Group(id="attn", pattern="attention", ops=["attn"], pkir="kernels/attn.pkir.yaml")
    assert doc is not None
    diags = verify_region(doc, group, str(path), lines)
    assert diags == [], [d.to_dict() for d in diags]


def test_the_causal_variant_differs_by_its_predicate_and_its_trip_count() -> None:
    """§10.3's two-line diff, stated as what it actually is: the same steps, a different `where`.

    This test used to assert "the causal variant is the non-causal one PLUS a `mask`". That was
    never a property of causality -- it was a property of a defective non-causal document, which
    scored zero-padded keys at 0.0 and let `exp(0 - m)` into the softmax denominator of every
    query row (the store's `mask: true` is on the query axis and cannot undo it). The non-causal
    region now carries a `mask` of its own on the ragged key edge, so **both** documents mask and
    the diff is in the predicate.

    The causal region needs no separate key-edge clause, and that is the non-obvious part worth
    writing down: queries are bounded by `S` too, so a key index at or past `S` is above every
    valid query index and `q_idx >= k_idx` already excludes it. One predicate does both jobs.
    """

    plain, causal = sdpa_doc(SDPA), sdpa_doc(SDPA_CAUSAL)
    masks = {}
    for name, data in (("plain", plain), ("causal", causal)):
        found = [step for step in loop_body(data) if "mask" in step]
        assert len(found) == 1, f"the {name} region declares exactly one score mask"
        masks[name] = found[0]["mask"]
        # both bind the same tile-local axis names and write -inf BEFORE the softmax, not 0 after
        assert masks[name]["index"] == ["q_idx", "k_idx"]
        assert masks[name]["dst"] == "Sc"
        assert masks[name]["value"] == float("-inf")
    assert masks["plain"]["where"] == "kt*tile.n + k_idx < S"
    assert masks["causal"]["where"] == "bm*tile.m + q_idx >= kt*tile.n + k_idx"
    # the step SEQUENCE is identical: drop each region's mask and the two bodies coincide
    assert [step for step in loop_body(causal) if "mask" not in step] == [
        step for step in loop_body(plain) if "mask" not in step
    ]
    # The only other edit: the loop stops at the diagonal, so no trip sees an all-masked row.
    plain_for = next(step["for"] for step in plain["body"] if "for" in step)
    causal_for = next(step["for"] for step in causal["body"] if "for" in step)
    assert plain_for["trips"] == "ceil_div(S, tile.n)"
    assert causal_for["trips"].startswith("(bm*tile.m + tile.m) / tile.n")


@pytest.mark.parametrize("path", [SDPA, SDPA_CAUSAL], ids=["sdpa", "sdpa_causal"])
def test_the_region_reaches_the_lowering_and_is_now_covered(path: Path) -> None:
    """The other half of the honest split, now that `lowering/cuda/sdpa.py` has landed.

    This test used to assert `L-TEMPLATE` at `/body` -- the correct answer while no backend covered
    the region. The layering it was protecting is unchanged and still asserted: G1/G2 ask only
    whether the IR can express the region (the tests above), and G3 asks whether *this backend* has
    a template. The answer at G3 is now yes, so what is pinned here is that the region lowers and
    that the three §10 constructs survive into the emitted source. `L-TEMPLATE` for a region sm86
    genuinely does not cover is still pinned, by `test_graph_open.py` for `norm`/`split`/`merge`.

    Nothing here executes a kernel: `lower` emits CUDA C++ and this host has no NVIDIA driver.
    Whether the kernel is numerically right is G4's question, on the GPU box.
    """

    doc, _ = parse_pkir(path)
    assert doc is not None
    kernel = lower(doc, load_device("sm86"))
    assert kernel.function == "attn"
    assert kernel.inputs == ("q", "k", "v")  # the 4-D head-split form's host entry
    source = kernel.source
    # `carry`: the running row max and sum are hoisted out of the K-loop, not re-initialized in it
    assert source.index("mrun[r] = -INFINITY;") < source.index("for (int kt = 0;")
    assert source.index("wmma::fill_fragment(acc[i][j]") < source.index("for (int kt = 0;")
    # `rescale`: a read-modify-write by a per-row vector, on both carried targets
    assert "lrun[r] = lrun[r] * alpha[r];" in source
    assert "Cs[r][c] = Cs[r][c] * alpha[r];" in source
    # `mask`: both documents mask, in global coordinates; the CAUSAL predicate only the causal one
    assert "// mask: `value` where FALSE" in source
    causal_predicate = "if (!(((bm * BM) + r) >= ((kt * BN) + c)))" in source
    key_edge_predicate = "if (!(((kt * BN) + c) < S))" in source
    assert causal_predicate == (path is SDPA_CAUSAL)
    assert key_edge_predicate == (path is SDPA)
    # fp32 accumulators, and f16 exactly twice: P into the mma operand tile, and the store
    assert source.count("wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float>") == 2
    assert source.count("__float2half") == 2


def test_a_region_this_backend_has_no_template_for_is_still_located() -> None:
    """The layering in the other direction: `L-TEMPLATE` is still the answer for an uncovered shape.

    A tiled GEMM document carries none of §10's constructs, so routing it at the SDPA template is a
    region mismatch -- the point being that "no template covers this" is still reported, located,
    rather than a template guessing at a shape it was never meant to cover.
    """

    from nomad.lowering.cuda.sdpa import lower as lower_sdpa

    doc, _ = parse_pkir(EXAMPLES / "qkv_proj.pkir.yaml")
    assert doc is not None
    with pytest.raises(LoweringError) as info:
        lower_sdpa(doc.model_dump(by_alias=True, exclude_none=True))
    assert info.value.code == "L-TEMPLATE"


def test_the_new_step_kinds_are_dispatchable() -> None:
    """`step_kind` is how every walker routes a step; the v0.3 branches must be in it."""

    assert STEP_KINDS["rescale"] == "rescale" and STEP_KINDS["mask"] == "mask"
    doc, _ = parse_pkir(SDPA)
    assert doc is not None
    kinds = {step_kind(step) for step in doc.body}
    assert {"rescale", "copy", "fill", "for"} <= kinds
    inner = {step_kind(step) for step in next(s for s in doc.body if hasattr(s, "for_")).for_.body}
    assert {"rescale", "reduce", "broadcast", "elementwise", "layout", "matmul"} <= inner


# --------------------------------------------------------- back-compat (§1 is mandatory)


def test_carry_defaults_to_false_everywhere_it_is_not_written() -> None:
    """Every pre-v0.3 document keeps its meaning: `carry` is absent and therefore false."""

    for name in ("qkv_proj", "norm_qkv"):
        doc, diags = parse_pkir(EXAMPLES / f"{name}.pkir.yaml")
        assert diags == [] and doc is not None
        assert not any(buffer.carry for buffer in doc.buffers.values())


def test_the_canonical_gemm_region_stays_clean(tmp_path) -> None:
    """The v0.3 checks must not touch the region every agent run starts from."""

    run = qkv_run(tmp_path)
    data = yaml.safe_load((run / KERNEL).read_text())
    assert g1_qkv(run, data, load_device("sm86")) == []


def test_the_fused_norm_gemm_region_stays_clean(tmp_path) -> None:
    """It mixes a staged and an unstaged matmul operand, which §10.5 exempts on purpose."""

    graph, plan = attn_plan()
    path = EXAMPLES / "norm_qkv.pkir.yaml"
    doc, diags = parse_pkir(path)
    assert diags == [] and doc is not None
    assert doc.buffers["A"].stages is None and doc.buffers["B"].stages == 2
    _, lines = load_yaml(path)
    group = Group(id="norm_qkv", pattern="norm_gemm", ops=["norm", "qkv"], pkir="k.yaml")
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "attention_block",
            "groups": [
                {
                    "id": "norm_qkv",
                    "pattern": "norm_gemm",
                    "ops": ["norm", "qkv"],
                    "pkir": "k.yaml",
                },
                *(
                    {"id": op, "pattern": "single", "ops": [op], "pkir": f"{op}.yaml"}
                    for op in ("split", "attn", "merge", "out")
                ),
            ],
        }
    )
    diags = check_pkir(doc, load_device("sm86"), group, graph, plan, str(path), lines)
    assert diags == [], [d.to_dict() for d in diags]


# ------------------------------------------------------------------- §10.1 carried state


def test_a_carried_buffer_cannot_be_staged(tmp_path) -> None:
    """`stages` rotates a slot array per trip; `carry` keeps one value across trips."""

    with pytest.raises(ValidationError, match="cannot declare 'stages'"):
        Buffer.model_validate(
            {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32", "carry": True, "stages": 2}
        )
    data = sdpa_doc()
    data["buffers"]["m"]["stages"] = 2
    diags = parse_errors(tmp_path, data)
    assert codes(diags) == {"P-SCHEMA"}
    assert "cannot declare 'stages'" in messages(diags)


def test_a_carry_no_loop_updates_is_rejected(tmp_path) -> None:
    data = sdpa_doc()
    # `rmax` is written only inside the loop; make a buffer that is written only outside one.
    data["buffers"]["spare"] = {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"}
    data["buffers"]["spare"]["carry"] = True
    data["body"].insert(1, {"fill": {"role": "vec", "dst": "spare", "value": 0.0}})
    data["body"].insert(
        2, {"elementwise": {"role": "vec", "src": "spare", "dst": "rmax", "op": "exp"}}
    )
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert codes(diags) == {"S-CAPABILITY"}
    assert any(d.pointer == "/buffers/spare/carry" for d in diags)
    assert "no step inside a for loop writes it" in messages(diags)
    assert any("drop `carry: true`" in (d.hint or "") for d in diags)


def test_a_carry_initialized_only_after_the_loop_is_rejected(tmp_path) -> None:
    """The defect: the running value starts from whatever the buffer happened to hold."""

    data = sdpa_doc()
    fill = next(step for step in data["body"] if step.get("fill", {}).get("dst") == "m")
    data["body"].remove(fill)
    data["body"].append(fill)  # after the loop, which is no initialization at all
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-CAPABILITY" in codes(diags)
    offender = next(d for d in diags if d.pointer == "/buffers/m/carry")
    assert "is not initialized before the 'kt' loop" in offender.message
    assert "before the loop" in (offender.hint or "")


def test_a_fill_inside_the_carrying_loop_is_rejected(tmp_path) -> None:
    """The classic online-softmax bug: the running max is zeroed every trip."""

    data = sdpa_doc()
    loop_body(data).insert(0, {"fill": {"role": "vec", "dst": "m", "value": 0.0}})
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-CAPABILITY" in codes(diags)
    offender = next(d for d in diags if "destroys the carry" in d.message)
    # Located at the offending fill, not at the buffer: that is the line to delete.
    assert offender.pointer == "/body/4/for/body/0/fill/dst"
    assert offender.hint == "move the fill before the loop"


def test_a_carry_nothing_reads_is_rejected(tmp_path) -> None:
    data = sdpa_doc()
    body = loop_body(data)
    # Drop both readers of `l` (the rescale's accumulate operand and the epilogue divisor).
    for step in list(body):
        if step.get("elementwise", {}).get("dst") == "l":
            step["elementwise"]["operand"] = "rsum"
    data["body"] = [step for step in data["body"] if step.get("rescale", {}).get("factor") != "l"]
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert any(d.pointer == "/buffers/l/carry" and "never read" in d.message for d in diags), [
        d.to_dict() for d in diags
    ]


def test_twice_per_trip_is_legal_for_an_accumulator(tmp_path) -> None:
    """§10.1 note 1: "exactly once per trip" is NOT the obligation, and must not be.

    `acc` is written twice on every trip -- the rescale, then the matmul that accumulates into
    it -- and that is what a correct online softmax does.
    """

    data = sdpa_doc()
    writes = [
        step
        for step in loop_body(data)
        if step.get("rescale", {}).get("dst") == "acc" or step.get("matmul", {}).get("acc") == "acc"
    ]
    assert len(writes) == 2
    assert g1_attn(tmp_path, data, load_device("sm86")) == []


def test_the_running_max_need_not_be_read_after_the_loop(tmp_path) -> None:
    """§10.1 note 2: requiring that would reject this document, which is correct."""

    data = sdpa_doc()
    after = data["body"][data["body"].index(next(s for s in data["body"] if "for" in s)) + 1 :]
    readers = [step for step in after if "m" in str(step)]
    assert not any(
        body.get("src") == "m" or body.get("operand") == "m" or body.get("factor") == "m"
        for step in readers
        for body in step.values()
    ), "the running max is consumed only inside the loop"
    assert g1_attn(tmp_path, data, load_device("sm86")) == []


def test_a_carry_initialized_inside_an_outer_loop_is_accepted(tmp_path) -> None:
    """Anti-false-positive: with two levels of tiling the init belongs in the OUTER loop."""

    data = sdpa_doc()
    inner = next(step for step in data["body"] if "for" in step)
    fills = [step for step in data["body"] if "fill" in step]
    for step in fills:
        data["body"].remove(step)
    data["body"].remove(inner)
    data["body"].append(
        {"for": {"var": "qt", "trips": "ceil_div(S, tile.m)", "body": [*fills, inner]}}
    )
    assert g1_attn(tmp_path, data, load_device("sm86")) == []


# ----------------------------------------------------------------------- §10.2 rescale


def test_rescale_requires_a_carried_destination(tmp_path) -> None:
    data = sdpa_doc()
    data["buffers"]["acc"]["carry"] = False
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-CAPABILITY" in codes(diags)
    offender = next(d for d in diags if "not declared carry: true" in d.message)
    assert offender.pointer.endswith("/rescale/dst")
    assert "add `carry: true` to buffers.acc" in (offender.hint or "")


def test_a_rescale_factor_must_be_a_vector(tmp_path) -> None:
    data = sdpa_doc()
    next(step for step in loop_body(data) if "rescale" in step)["rescale"]["factor"] = "Pf"
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    assert "it must be rank-1 or rank-2 with a unit axis" in messages(diags)


def test_a_rescale_factor_must_match_the_axis_it_indexes(tmp_path) -> None:
    data = sdpa_doc()
    data["buffers"]["short"] = {"tier": "scratch", "shape": ["tile.n"], "dtype": "f32"}
    next(step for step in loop_body(data) if "rescale" in step)["rescale"]["factor"] = "short"
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    offender = next(d for d in diags if d.code == "S-SLICE")
    assert offender.where == {"factor": [32], "dst": [64], "axis": 0}
    assert "has 32 element(s) but 'l' has 64 on its row axis" in offender.message


def test_rescale_axis_must_be_in_range_for_the_destination(tmp_path) -> None:
    data = sdpa_doc()
    next(step for step in loop_body(data) if "rescale" in step)["rescale"]["axis"] = "col"
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    assert "indexes axis 1 of 'l', whose extents are [64]" in messages(diags)


def test_a_float_rescale_factor_is_accepted(tmp_path) -> None:
    data = sdpa_doc()
    next(step for step in loop_body(data) if "rescale" in step)["rescale"]["factor"] = 0.5
    assert g1_attn(tmp_path, data, load_device("sm86")) == []


# -------------------------------------------------------------------------- §10.3 mask


def causal_mask(data: dict[str, Any]) -> dict[str, Any]:
    return next(step for step in loop_body(data) if "mask" in step)["mask"]


def test_mask_binds_one_index_per_axis(tmp_path) -> None:
    data = sdpa_doc(SDPA_CAUSAL)
    causal_mask(data)["index"] = ["q_idx"]
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    offender = next(d for d in diags if d.code == "S-SLICE")
    assert offender.where == {"index": ["q_idx"], "dst": [64, 32]}
    assert offender.pointer.endswith("/mask/index")


def test_mask_index_names_must_be_distinct(tmp_path) -> None:
    data = sdpa_doc(SDPA_CAUSAL)
    causal_mask(data)["index"] = ["q_idx", "q_idx"]
    causal_mask(data)["where"] = "q_idx >= 0"
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-CAPABILITY" in codes(diags)
    assert "must be distinct" in messages(diags)


def test_a_mask_index_may_not_shadow_an_existing_name(tmp_path) -> None:
    data = sdpa_doc(SDPA_CAUSAL)
    causal_mask(data)["index"] = ["kt", "k_idx"]
    causal_mask(data)["where"] = "kt >= k_idx"
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-CAPABILITY" in codes(diags)
    assert "shadow an existing name" in messages(diags)


def test_a_mask_predicate_must_be_a_predicate(tmp_path) -> None:
    """`where: q_idx - k_idx` silently masks on nonzero-ness; it is rejected instead."""

    data = sdpa_doc(SDPA_CAUSAL)
    causal_mask(data)["where"] = "bm*tile.m + q_idx - k_idx"
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    assert "is not a predicate" in messages(diags)


@pytest.mark.parametrize(
    "where,fragment",
    [
        ("q_idx >= j_idx", "undeclared name(s) ['j_idx']"),
        ("q_idx >= k_idx && !(q_idx < 0)", ""),
        ("!(q_idx < k_idx)", ""),
    ],
)
def test_mask_predicate_names_and_forms(tmp_path, where: str, fragment: str) -> None:
    data = sdpa_doc(SDPA_CAUSAL)
    causal_mask(data)["where"] = where
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    if fragment:
        assert "S-SLICE" in codes(diags)
        assert fragment in messages(diags)
    else:
        assert diags == [], [d.to_dict() for d in diags]


def test_a_masks_src_and_dst_must_name_the_same_rectangle(tmp_path) -> None:
    data = sdpa_doc(SDPA_CAUSAL)
    causal_mask(data)["src"] = "acc"  # [64, 64] into a [64, 32] score tile
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    assert "disagree on axis 1" in messages(diags)


def test_the_mask_step_is_not_the_copy_mask_flag() -> None:
    """Two different constructs with one name; §10.3 says so and the schema keeps them apart."""

    data = sdpa_doc(SDPA_CAUSAL)
    store = data["body"][-1]["copy"]
    assert store["mask"] is True  # the v0.1 ragged-extent flag, a bool on `copy`
    assert set(causal_mask(data)) == {"role", "dst", "index", "where", "value"}
    doc = PkirDoc.model_validate(data)
    assert doc.body[-1].copy_.mask is True


# ------------------------------------------- §10.5 the two checks the mutants found missing


def test_m07_staged_operands_of_one_matmul_must_agree(tmp_path) -> None:
    """`m07-stages-mismatch`: predicted G1, observed G3. Now G1, at the disagreeing buffer."""

    run = qkv_run(tmp_path)
    data = yaml.safe_load((run / KERNEL).read_text())
    assert data["buffers"]["A"]["stages"] == 2
    data["buffers"]["B"]["stages"] = 3
    diags = g1_qkv(run, data, load_device("sm86"))
    offender = next(d for d in diags if d.pointer == "/buffers/B/stages")
    assert offender.code == "S-CAPABILITY"
    assert offender.where == {"buffers": ["A", "B"], "stages": [2, 3]}
    assert offender.hint == "give every staged operand of one matmul the same stages (2)"


def test_m07_does_not_fire_on_a_staged_plus_unstaged_pair(tmp_path) -> None:
    """Mixing one staged operand with one unstaged operand is legal (the fused region does it)."""

    run = qkv_run(tmp_path)
    data = yaml.safe_load((run / KERNEL).read_text())
    data["buffers"]["A"].pop("stages")
    data["body"][1]["for"]["body"][0]["copy"]["dst"] = "A"
    data["body"][1]["for"]["body"][2]["matmul"]["a"] = "A"
    diags = g1_qkv(run, data, load_device("sm86"))
    assert not any("stages" in d.message for d in diags), [d.to_dict() for d in diags]


def test_m08_a_row_stride_off_the_copy_granule_is_rejected(tmp_path) -> None:
    """`m08-bad-stride`: predicted G1, observed G3. 36 halves = 72 B is not a 16 B multiple."""

    run = qkv_run(tmp_path)
    data = yaml.safe_load((run / KERNEL).read_text())
    data["buffers"]["A"]["stride"][0] = "tile.k + 4"
    diags = g1_qkv(run, data, load_device("sm86"))
    offender = next(d for d in diags if d.pointer == "/buffers/A/stride/0")
    assert offender.code == "S-CAPABILITY"
    assert "copy_engines.chunk_bytes 16 B" in offender.message
    assert offender.where == {"stride": 36, "bytes": 72, "chunk_bytes": 16}
    assert offender.hint == "pad the row to a multiple of 8 f16 element(s)"


def test_a_matmul_operand_leading_dimension_must_divide(tmp_path) -> None:
    """The second half of the stride rule: `capabilities.matmul.ldm_multiple`."""

    run = qkv_run(tmp_path)
    data = yaml.safe_load((run / KERNEL).read_text())
    # An operand with no declared stride: its leading dimension is its row width.
    data["buffers"]["A2"] = {"tier": "shared", "shape": ["tile.m", 12], "dtype": "f16"}
    data["body"][1]["for"]["body"][2]["matmul"]["a"] = "A2"
    diags = g1_qkv(run, data, load_device("sm86"))
    offender = next(d for d in diags if "ldm_multiple" in d.message)
    assert offender.code == "S-CAPABILITY"
    assert offender.pointer == "/buffers/A2/shape"
    assert offender.where == {"ldm": 12, "ldm_multiple": 8}


def test_a_device_without_an_ldm_rule_is_not_checked_against_one(tmp_path) -> None:
    """§7: trn2 declares no `ldm_multiple`, so the rule is skipped, never guessed."""

    run = qkv_run(tmp_path)
    data = yaml.safe_load((run / KERNEL).read_text())
    data["buffers"]["A2"] = {"tier": "shared", "shape": ["tile.m", 12], "dtype": "f16"}
    data["body"][1]["for"]["body"][2]["matmul"]["a"] = "A2"
    device = device_without(tmp_path, "capabilities.tensor_core_mma.ldm_multiple")
    assert device.capabilities.matmul is not None
    assert device.capabilities.matmul.ldm_multiple is None
    diags = g1_qkv(run, data, device)
    assert not any("ldm_multiple" in d.message for d in diags), [d.to_dict() for d in diags]


@needs_trn2
def test_the_stride_rules_do_not_reject_the_sdpa_region_on_trn2(tmp_path) -> None:
    """trn2 keeps `chunk_bytes`, so the granule rule still runs there; the region satisfies it."""

    data = sdpa_doc()
    strided = {name: buf["stride"][0] for name, buf in data["buffers"].items() if "stride" in buf}
    assert strided, "the region pads its rows on purpose"
    assert g1_attn(tmp_path, data, load_device("trn2")) == []


def test_an_unstrided_statistic_vector_is_not_measured_against_the_granule(tmp_path) -> None:
    """A rank-1 running statistic has a row width of one element and is not a copy granule."""

    data = sdpa_doc()
    assert "stride" not in data["buffers"]["m"]
    assert data["buffers"]["m"]["shape"] == ["tile.m"]
    assert g1_attn(tmp_path, data, load_device("sm86")) == []


# ----------------------------------------------------------------- capacity still accounts


def test_carried_buffers_are_counted_in_the_footprint(tmp_path) -> None:
    """Running state is live for the whole region, so it pays for its tier like any buffer."""

    data = sdpa_doc()
    data["buffers"]["bloat"] = {
        "tier": "scratch",
        "shape": ["tile.m", "tile.n"],
        "dtype": "f32",
        "carry": True,
        "stride": ["tile.n + 4", 1],
    }
    for index in range(8):
        clone = copy.deepcopy(data["buffers"]["bloat"])
        data["buffers"][f"bloat{index}"] = clone
    diags = g1_attn(tmp_path, data, load_device("sm86"))
    capacity = [d for d in diags if d.code == "S-CAPACITY"]
    assert capacity, [d.to_dict() for d in diags]
    assert "shared footprint" in capacity[0].message
