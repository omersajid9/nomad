"""Opening the attention block to the gate stack: expressibility is G1's, templates are G3's.

Four of the block's six regions -- `norm` (rmsnorm), `split` and `merge` (layout) and `attn`
(sdpa) -- used to be refused at the *plan* check with `S-UNSUPPORTED`, before `check_pkir` ever
looked at them, because `is_supported_group` hardcoded "a one-op group must be a linear". That was
true of PKIR v0.1. It stopped being true when contract §9 added reduce/broadcast/elementwise/layout
and §10 added carry/rescale/mask, and `examples/sdpa.pkir.yaml` became a region that passes G1 and
G2 on both devices.

What this file pins is the *layering*, in both directions:

* G1 asks only whether the IR can express the region, so all four reach `check_pkir` and their
  scaffolds are clean there and at G2;
* G3 still asks whether *this backend* has a template, and answers per region: `attn` lowers, now
  that `lowering/cuda/sdpa.py` covers the online-softmax region, and `norm`, `split` and `merge`
  are still refused, located, with `L-TEMPLATE` -- which is the correct answer for a region no
  backend covers yet, not a failure to work around. `COVERED` is the boundary between the two, and
  both sides of it are asserted;
* an op kind the IR genuinely cannot spell is still `S-UNSUPPORTED`. The set is enumerated.

Nothing here runs a kernel. This host has no GPU and no on-device Trainium: G3 emits source, and
G4 returns `D-UNAVAILABLE`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from nomad.devicespec.spec import load_device
from nomad.graph.catalog import load_catalog
from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.graph.static import SINGLE_OP_KINDS, is_supported_group
from nomad.harness.templates import kernel_doc_for_group
from nomad.lowering import lower
from nomad.lowering.common import LoweringError
from nomad.pkir.models import PkirDoc, parse_pkir
from nomad.pkir.static import check_pkir
from nomad.reference.block import graph_attention_block
from nomad.verifier import verify_region
from nomad.yaml_lines import load_yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
DEVICES = ROOT / "src" / "nomad" / "devices"

#: The unfused start state: one `single` group per op (agent-contract §8).
UNFUSED = ("norm", "qkv", "split", "attn", "merge", "out")

#: The ops the four newly-opened regions cover, and the op kind each one is.
OPENED = {"norm": "rmsnorm", "split": "layout", "attn": "sdpa", "merge": "layout"}

#: Of those four, the ones the sm86 backend now has a template for. `attn` moved into this set when
#: `lowering/cuda/sdpa.py` landed; the other three are still answered `L-TEMPLATE` at G3, which is
#: what keeps the "expressible, but not covered by this backend" state under test.
COVERED = {"attn"}

needs_trn2 = pytest.mark.skipif(
    not (DEVICES / "trn2.yaml").is_file(),
    reason="devices/trn2.yaml is the TRN2 track's deliverable",
)


def unfused_plan() -> tuple[GraphDoc, PlanDoc]:
    graph = GraphDoc.model_validate(graph_attention_block())
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "attention_block",
            "groups": [
                {"id": op, "pattern": "single", "ops": [op], "pkir": f"kernels/{op}.pkir.yaml"}
                for op in UNFUSED
            ],
        }
    )
    return graph, plan


def fused_attention_plan() -> tuple[GraphDoc, PlanDoc]:
    """`split` -> `attn` -> `merge` as one `attention` group: the catalog pattern, in a plan."""

    graph = GraphDoc.model_validate(graph_attention_block())
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "attention_block",
            "groups": [
                {"id": "norm", "pattern": "single", "ops": ["norm"], "pkir": "kernels/n.pkir.yaml"},
                {"id": "qkv", "pattern": "single", "ops": ["qkv"], "pkir": "kernels/q.pkir.yaml"},
                {
                    "id": "attention",
                    "pattern": "attention",
                    "ops": ["split", "attn", "merge"],
                    "pkir": "kernels/a.pkir.yaml",
                },
                {"id": "out", "pattern": "single", "ops": ["out"], "pkir": "kernels/o.pkir.yaml"},
            ],
        }
    )
    return graph, plan


def scaffold(graph: GraphDoc, plan: PlanDoc, group_id: str) -> dict[str, Any]:
    doc = kernel_doc_for_group(graph, plan, plan.group(group_id), "sm86")
    PkirDoc.model_validate(doc)  # every scaffold is a parseable document, by construction
    return doc


def g1_g2(
    tmp_path: Path, doc: dict[str, Any], graph: GraphDoc, plan: PlanDoc, group: Group, device: str
) -> list:
    """Run the two static gates over a scaffold, exactly as `nomad check` runs them."""

    path = tmp_path / f"{group.id}.pkir.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    parsed, diags = parse_pkir(path, display=group.pkir)
    assert diags == [], [d.to_dict() for d in diags]
    assert parsed is not None
    _, lines = load_yaml(path)
    g1 = check_pkir(parsed, load_device(device), group, graph, plan, group.pkir, lines)
    return g1 + verify_region(parsed, group, group.pkir, lines)


# --------------------------------------------------------------- the gate that was in the way


def test_the_catalog_reflects_what_the_ir_can_express() -> None:
    catalog = load_catalog()
    assert catalog.pattern("attention").supported is True
    assert "§10" in (catalog.pattern("attention").note or "")
    # Nothing has built `attn_out`, and the catalog must not claim otherwise.
    assert catalog.pattern("attn_out").supported is False


def test_every_expressible_one_op_group_is_supported() -> None:
    graph, plan = unfused_plan()
    catalog = load_catalog()
    assert {graph.op(op).kind for op in UNFUSED} <= SINGLE_OP_KINDS
    for op in UNFUSED:
        assert is_supported_group(graph, catalog, plan.group(op)), op


def test_an_unknown_op_kind_is_not_supported() -> None:
    """The set is enumerated, not open: a kind with no PKIR spelling stays `S-UNSUPPORTED`."""

    graph = GraphDoc.model_validate(
        {
            "graph": "g",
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
            "graph": "g",
            "groups": [
                {"id": "act", "pattern": "single", "ops": ["act"], "pkir": "kernels/a.pkir.yaml"}
            ],
        }
    )
    assert "gelu" not in SINGLE_OP_KINDS
    assert not is_supported_group(graph, load_catalog(), plan.group("act"))


def test_an_unknown_op_kind_still_scaffolds_the_skeleton() -> None:
    """A region no template covers keeps its v0 behaviour, which G1 then refuses by kind."""

    graph = GraphDoc.model_validate(
        {
            "graph": "g",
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
            "graph": "g",
            "groups": [
                {"id": "act", "pattern": "single", "ops": ["act"], "pkir": "kernels/a.pkir.yaml"}
            ],
        }
    )
    skeleton = scaffold(graph, plan, "act")
    assert skeleton["body"] == [] and skeleton["tensors"] == {}


# ------------------------------------------------------------------------- the scaffolds


@pytest.mark.parametrize("group_id", sorted(OPENED))
def test_each_opened_region_scaffolds_its_group_boundary(group_id: str) -> None:
    """The bookkeeping failure this work removed: a scaffold with no boundary tensors."""

    graph, plan = unfused_plan()
    doc = scaffold(graph, plan, group_id)
    plan.group(group_id)
    assert doc["kernel"] == group_id
    assert doc["tensors"], "a scaffold that declares no tensors cannot pass G1's boundary check"
    assert doc["body"], "nor can an empty body be a starting point to edit"
    # Device-independent: portable tier roles and the reserved `default` placement key (§3).
    assert set(doc["placement"]) == {"default"}
    assert {buffer["tier"] for buffer in doc["buffers"].values()} <= {
        "global",
        "scratch",
        "accumulator",
        "register",
    }


@pytest.mark.parametrize("group_id", sorted(OPENED))
def test_each_opened_region_is_g1_and_g2_clean_on_sm86(tmp_path, group_id: str) -> None:
    graph, plan = unfused_plan()
    doc = scaffold(graph, plan, group_id)
    diags = g1_g2(tmp_path, doc, graph, plan, plan.group(group_id), "sm86")
    assert diags == [], [d.to_dict() for d in diags]


@needs_trn2
@pytest.mark.parametrize("group_id", sorted(OPENED))
def test_each_opened_region_is_g1_and_g2_clean_on_trn2(tmp_path, group_id: str) -> None:
    """The same document, the other device, zero PKIR edits -- what §3 buys the retarget run."""

    graph, plan = unfused_plan()
    doc = scaffold(graph, plan, group_id)
    diags = g1_g2(tmp_path, doc, graph, plan, plan.group(group_id), "trn2")
    assert diags == [], [d.to_dict() for d in diags]


def test_the_sdpa_scaffold_is_the_normative_region() -> None:
    """The `attn` scaffold *is* `examples/sdpa.pkir.yaml`, which is why it passes both gates."""

    graph, plan = unfused_plan()
    doc = scaffold(graph, plan, "attn")
    example = yaml.safe_load((EXAMPLES / "sdpa.pkir.yaml").read_text(encoding="utf-8"))
    assert doc == example


def test_the_layout_scaffolds_are_the_head_split_and_merge_index_maps() -> None:
    """The split's parts are a whole `D` apart in `qkv`, so the index map is the only spelling.

    A PKIR `layout` step re-ranks a buffer's own axes (contract §9.4) and cannot reach three parts
    that far apart in the source tensor, so the op is realized the way agent-contract §4 says a
    boundary layout is: as an index map inside the region. Checking the exact slices here is what
    keeps that claim honest -- they are the inverse of each other and of the reference's own
    `unflatten(-1, (H, Dh)).transpose(1, 2)`.
    """

    graph, plan = unfused_plan()
    split, merge = scaffold(graph, plan, "split"), scaffold(graph, plan, "merge")
    assert [step["copy"]["src"] for step in split["body"][::2]] == [
        "qkv[(bn / H) * S + bm*tile.m : (bn / H) * S + bm*tile.m + tile.m, "
        "(bn % H) * tile.k : (bn % H) * tile.k + tile.k]",
        "qkv[(bn / H) * S + bm*tile.m : (bn / H) * S + bm*tile.m + tile.m, "
        "(bn % H + 1 * H) * tile.k : (bn % H + 1 * H) * tile.k + tile.k]",
        "qkv[(bn / H) * S + bm*tile.m : (bn / H) * S + bm*tile.m + tile.m, "
        "(bn % H + 2 * H) * tile.k : (bn % H + 2 * H) * tile.k + tile.k]",
    ]
    assert [step["copy"]["dst"] for step in split["body"][1::2]] == [
        f"{name}[bn / H : bn / H + 1, bn % H : bn % H + 1, "
        "bm*tile.m : bm*tile.m + tile.m, 0 : tile.k]"
        for name in ("q", "k", "v")
    ]
    # `merge` is the same move in reverse, part 0.
    assert merge["body"][0]["copy"]["src"] == split["body"][1]["copy"]["dst"].replace("q[", "o[")
    assert merge["body"][1]["copy"]["dst"] == split["body"][0]["copy"]["src"].replace("qkv[", "o2[")


def test_a_causal_sdpa_op_scaffolds_the_masked_variant() -> None:
    """The graph's own `causal` key, not an assumption: §10.3's mask and the truncated K-loop."""

    data = graph_attention_block()
    next(op for op in data["ops"] if op["id"] == "attn")["causal"] = True
    graph = GraphDoc.model_validate(data)
    _, plan = unfused_plan()
    doc = scaffold(graph, plan, "attn")
    loop = next(step["for"] for step in doc["body"] if "for" in step)
    mask = next(step["mask"] for step in loop["body"] if "mask" in step)
    assert mask["where"] == "bm*tile.m + q_idx >= kt*tile.n + k_idx"
    assert mask["index"] == ["q_idx", "k_idx"]
    assert loop["trips"] == "(bm*tile.m + tile.m) / tile.n"


def test_the_fused_attention_group_folds_the_split_and_merge_into_the_region(tmp_path) -> None:
    """The catalog's `attention` pattern, scaffolded: one region, `qkv` in and `o2` out."""

    graph, plan = fused_attention_plan()
    group = plan.group("attention")
    assert is_supported_group(graph, load_catalog(), group)
    doc = scaffold(graph, plan, "attention")
    assert sorted(doc["tensors"]) == ["o2", "qkv"]
    assert doc["tensors"]["o2"]["out"] is True
    # The q/k/v tiles are three parts of one flattened tensor; the online softmax is unchanged.
    reads = [step["copy"]["src"] for step in doc["body"][:1]] + [
        step["copy"]["src"]
        for step in next(step["for"] for step in doc["body"] if "for" in step)["body"][:2]
    ]
    assert all(ref.startswith("qkv[") for ref in reads)
    assert [name for name, buffer in doc["buffers"].items() if buffer.get("carry")] == [
        "m",
        "l",
        "acc",
    ]
    diags = g1_g2(tmp_path, doc, graph, plan, group, "sm86")
    assert diags == [], [d.to_dict() for d in diags]


# ------------------------------------------------------- G3 is where the template question lives


@pytest.mark.parametrize("group_id", sorted(set(OPENED) - COVERED))
def test_each_uncovered_region_reaches_a_located_l_template(group_id: str) -> None:
    """The honest outcome for a region no backend covers: G1/G2 clean, `L-TEMPLATE` at G3.

    It is not a failure being worked around: the sm86 backend has templates for a tiled GEMM, a
    fused RMSNorm -> GEMM and the fused online-softmax attention region, and says so, located,
    about everything else. `attn` is excluded because it is now covered -- see
    `test_each_covered_region_lowers`, which asserts the *other* half of the same split.
    """

    graph, plan = unfused_plan()
    doc = scaffold(graph, plan, group_id)
    with pytest.raises(LoweringError) as info:
        lower(PkirDoc.model_validate(doc), load_device("sm86"))
    assert info.value.code == "L-TEMPLATE"
    assert info.value.pointer == "/body"


@pytest.mark.parametrize("group_id", sorted(COVERED))
def test_each_covered_region_lowers(group_id: str) -> None:
    """The regions whose G3 answer has become "yes": they emit CUDA, they do not raise.

    `attn` is the `single` `sdpa` group, lowered by `lowering/cuda/sdpa.py` as the fused
    online-softmax region of `examples/sdpa.pkir.yaml`. The scaffold reads the 4-D head-split
    tensors, so its host entry takes `(q, k, v)`, which is also the group's input arity -- the fact
    G4 checks before it calls the artifact.
    """

    graph, plan = unfused_plan()
    doc = scaffold(graph, plan, group_id)
    kernel = lower(PkirDoc.model_validate(doc), load_device("sm86"))
    assert kernel.function == group_id
    assert kernel.inputs == ("q", "k", "v")
    assert "online (streaming) softmax" in kernel.source
    # the carried state is declared outside the K-loop, which is what `carry: true` means
    assert kernel.source.index("mrun[r] = -INFINITY;") < kernel.source.index("for (int kt = 0;")
