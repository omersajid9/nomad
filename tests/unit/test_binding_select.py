"""A group may name one PKIR document per shape binding, and the gates pick between them.

The defect this closes, measured: `block_v0` binds `D` to 1024 **and** 256, `plan.yaml` allowed one
document per group, and G4 ran that document at every binding -- so a document correct at the first
binding was called at the second and crashed (`gpu/out/20261215-050410-*/blk1024`: four of six
regions refused the second binding, all with "assume violated"). `assume` already stated which
bindings each document is valid for; nothing read it. These tests pin that the gates now do, and --
far more important than the happy path -- that **no binding is ever quietly dropped** in the
process: a binding no document covers, and a binding two documents cover, are both loud located
failures that name the binding and what each candidate assumes.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.harness.check import (
    _covers,
    _document_env,
    _task_for_bindings,
    group_selection,
    run_check,
)
from nomad.harness.lower import artifact_name
from nomad.harness.workspace import init_run
from nomad.pkir.models import parse_pkir

#: The attention block's two bindings, i.e. the shape set this whole mechanism exists for.
BLOCK = ({"B": 2, "S": 77, "D": 1024, "H": 16}, {"B": 1, "S": 8, "D": 256, "H": 8})
#: `qkv_v0`, the shape set `init_run("qkv_proj")` writes.
QKV = (
    {"M": 128, "K": 1024, "N": 3072},
    {"M": 1000, "K": 1000, "N": 3000},
    {"M": 1, "K": 64, "N": 64},
)


def _group(*documents: str) -> Group:
    return Group(id="norm", pattern="single", ops=["norm"], pkir=list(documents))


def _doc(tmp_path: Path, name: str, assume: list[str], **extra) -> object:
    """A minimal parseable region: only `params`, `assume` and `tensors` matter to selection."""
    data = {
        "pkir": 0,
        "kernel": "norm",
        "params": ["B", "S", "D", "H"],
        "assume": assume,
        "tensors": {
            "x": {"shape": ["B * S", "D"], "dtype": "f16"},
            "g": {"shape": ["D"], "dtype": "f16"},
            "h": {"shape": ["B * S", "D"], "dtype": "f16", "out": True},
        },
        "tile": {"m": 64, "n": 1, "k": 32},
        "grid": {"bm": "ceil_div(B * S, tile.m)", "bn": "1"},
        "roles": {"load": {"kind": "move"}},
        "buffers": {"Xs": {"tier": "scratch", "shape": ["tile.m", "tile.k"], "dtype": "f16"}},
        "placement": {"default": {"workers": 1, "specialize": False}},
        "body": [{"fill": {"role": "load", "dst": "Xs", "value": 0.0}}],
        **extra,
    }
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    doc, diags = parse_pkir(path, display=name)
    assert diags == [] and doc is not None, diags
    return doc


BLOCK_GRAPH = GraphDoc.model_validate(
    {
        "graph": "block",
        "params": ["B", "S", "D", "H"],
        "tensors": {
            "x": {"shape": ["B * S", "D"], "dtype": "f16"},
            "g": {"shape": ["D"], "dtype": "f16", "weight": True},
            "h": {"shape": ["B * S", "D"], "dtype": "f16", "out": True},
        },
        "ops": [{"id": "norm", "kind": "rmsnorm", "in": ["x", "g"], "out": ["h"]}],
    }
)


# --- the plan schema -------------------------------------------------------------------------


def test_a_bare_pkir_string_is_untouched() -> None:
    """Every plan, test and experiment in the repo writes a bare string; that must not move."""
    group = Group(id="n", pattern="single", ops=["n"], pkir="kernels/n.pkir.yaml")
    assert group.pkir == "kernels/n.pkir.yaml"
    assert group.variants == ()
    assert group.documents == ("kernels/n.pkir.yaml",)
    # The dump is byte-identical to the pre-change one: no `variants` key appears, so a plan round
    # -tripped through the schema by `init_run(start=...)` is unchanged.
    assert group.model_dump() == {
        "id": "n",
        "pattern": "single",
        "ops": ["n"],
        "pkir": "kernels/n.pkir.yaml",
    }


def test_a_pkir_list_names_several_documents_and_round_trips() -> None:
    group = _group("kernels/a.pkir.yaml", "kernels/b.pkir.yaml")
    assert group.pkir == "kernels/a.pkir.yaml"  # still a `str` for every existing reader
    assert group.documents == ("kernels/a.pkir.yaml", "kernels/b.pkir.yaml")
    # Round-tripping must not lose the second document: `init_run(start=<plan>)` does just that.
    again = Group.model_validate(group.model_dump())
    assert again.documents == group.documents
    plan = PlanDoc.model_validate({"plan": 0, "graph": "g", "groups": [group.model_dump()]})
    assert plan.documents() == group.documents


@pytest.mark.parametrize(
    ("documents", "message"),
    [([], "names no document"), (["a", "a"], "more than once")],
)
def test_a_malformed_document_list_is_refused(documents: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Group.model_validate({"id": "n", "pattern": "single", "ops": ["n"], "pkir": documents})


def test_the_artifact_name_only_grows_when_a_group_names_several() -> None:
    """`lowered/qkv_proj.cu` must keep its name; two documents cannot both be called `norm`."""
    assert artifact_name("norm", "kernels/norm.pkir.yaml", only=True) == "norm"
    assert artifact_name("norm", "kernels/norm_d256.pkir.yaml", only=False) == "norm.norm_d256"


# --- deciding whether one document covers one binding ----------------------------------------


def test_covers_separates_a_violated_assumption_from_an_undecidable_one(tmp_path: Path) -> None:
    """False and "could not tell" must not be the same answer, or a binding gets dropped.

    `verifier/shapes.py::satisfies` folds them together, which is right for a witness search and
    wrong here: an `assume` naming something the binding does not bind would then silently remove
    the binding from the run, and a missing binding is exactly the silent omission this project
    holds to be worse than a crash.
    """
    doc = _doc(tmp_path, "pinned.pkir.yaml", ["D == 1024"])
    assert _covers(doc, {"D": 1024}) == (True, None, [])
    assert _covers(doc, {"D": 256}) == (False, "D == 1024", [])
    # Nothing binds `D`: undecidable, so the document is NOT ruled out, and the fact is recorded.
    assert _covers(doc, {}) == (True, None, ["D == 1024"])


def test_a_document_in_its_own_param_namespace_is_resolved_from_its_tensors(
    tmp_path: Path,
) -> None:
    """`qkv`'s `K % 8 == 0` has to be decidable at a binding that never mentions `K`.

    The tiled regions declare `M, N, K` while `attention_block` binds `B, S, D, H`, and that is why
    `qkv` and `out` pass at both bindings today. G1 has already pinned the region's boundary tensors
    to the graph's names, so a bare axis is *determined*: `h: [M, K]` against the graph's
    `h: [B * S, D]` gives `M = 154` and `K = 1024`. Without this, the shape-general regions would
    come back undecidable at every binding.
    """
    doc = _doc(
        tmp_path,
        "tiled.pkir.yaml",
        ["K % 8 == 0"],
        params=["M", "N", "K"],
        tensors={
            "x": {"shape": ["M", "K"], "dtype": "f16"},
            "g": {"shape": ["K"], "dtype": "f16"},
            "h": {"shape": ["M", "K"], "dtype": "f16", "out": True},
        },
        grid={"bm": "ceil_div(M, tile.m)", "bn": "1"},
    )
    env = _document_env(doc, BLOCK_GRAPH, BLOCK[0])
    assert env["M"] == 2 * 77 and env["K"] == 1024
    assert _covers(doc, env) == (True, None, [])


def test_the_graph_binding_fills_a_param_no_tensor_determines(tmp_path: Path) -> None:
    """`norm`'s `H` appears in no tensor shape, so only the graph's own binding can supply it."""
    doc = _doc(tmp_path, "norm.pkir.yaml", ["D == 1024", "D % H == 0"])
    env = _document_env(doc, BLOCK_GRAPH, BLOCK[0])
    assert env["D"] == 1024 and env["H"] == 16
    assert _covers(doc, env) == (True, None, [])


# --- selecting a document per binding ---------------------------------------------------------


def test_one_document_still_answers_for_every_binding(tmp_path: Path) -> None:
    """A single-document group is not re-litigated: it runs at every binding, as it always has.

    Its `assume` is still enforced -- the lowering emits the pin as a runtime check, so a binding it
    does not fit is a loud per-binding G4 failure quoting the predicate. Refusing it *here* would
    change the verdict of every single-document plan in the repo, which is a policy change and not
    this mechanism.
    """
    doc = _doc(tmp_path, "norm.pkir.yaml", ["D == 1024"])
    selection = group_selection(_group("norm.pkir.yaml"), [doc], BLOCK_GRAPH, BLOCK)
    assert [choice.index for choice in selection.choices] == [0, 0]
    assert selection.problems == ()


def test_two_documents_partition_the_task_bindings(tmp_path: Path) -> None:
    """The fix, stated: `D == 1024` answers binding 1 and `D == 256` answers binding 2."""
    group = _group("norm_d1024.pkir.yaml", "norm_d256.pkir.yaml")
    docs = [
        _doc(tmp_path, "norm_d1024.pkir.yaml", ["D == 1024"]),
        _doc(tmp_path, "norm_d256.pkir.yaml", ["D == 256"]),
    ]
    selection = group_selection(group, docs, BLOCK_GRAPH, BLOCK)
    assert [choice.index for choice in selection.choices] == [0, 1]
    assert selection.document_for(0) == "norm_d1024.pkir.yaml"
    assert selection.document_for(1) == "norm_d256.pkir.yaml"
    assert selection.problems == () and selection.unused == ()


def test_a_binding_no_document_covers_is_a_loud_refusal_not_a_skip(tmp_path: Path) -> None:
    """The one outcome this must never have is an omission, so it is tested as such."""
    group = _group("norm_d1024.pkir.yaml", "norm_d512.pkir.yaml")
    docs = [
        _doc(tmp_path, "norm_d1024.pkir.yaml", ["D == 1024"]),
        _doc(tmp_path, "norm_d512.pkir.yaml", ["D == 512"]),
    ]
    selection = group_selection(group, docs, BLOCK_GRAPH, BLOCK)
    assert [choice.index for choice in selection.choices] == [0, None]
    # Still one choice per binding: the refused binding is present and explained, never missing.
    assert len(selection.choices) == len(BLOCK)
    refusal = selection.choices[1].refusal or ""
    assert "{B: 1, S: 8, D: 256, H: 8}" in refusal  # the binding, by name and value
    assert "norm_d1024.pkir.yaml assumes D == 1024" in refusal  # and what each candidate assumes
    assert "norm_d512.pkir.yaml assumes D == 512" in refusal
    assert refusal in selection.problems


def test_two_documents_covering_one_binding_is_an_error_naming_both(tmp_path: Path) -> None:
    """Not the first, not the most specific. Picking either makes the verdict order-dependent."""
    group = _group("norm_d1024.pkir.yaml", "norm_any.pkir.yaml")
    docs = [
        _doc(tmp_path, "norm_d1024.pkir.yaml", ["D == 1024"]),
        _doc(tmp_path, "norm_any.pkir.yaml", []),  # no assume: shape-general, covers anything
    ]
    selection = group_selection(group, docs, BLOCK_GRAPH, BLOCK)
    assert selection.choices[0].index is None
    refusal = selection.choices[0].refusal or ""
    assert "covered by 2 documents" in refusal
    assert "norm_d1024.pkir.yaml" in refusal and "norm_any.pkir.yaml" in refusal
    # The shape-general document alone covers the second binding, so that one still selects.
    assert selection.choices[1].index == 1


def test_a_document_no_binding_selects_is_reported(tmp_path: Path) -> None:
    """It would lower and verify but never be differentially tested -- i.e. admitted untested."""
    group = _group("a.pkir.yaml", "b.pkir.yaml", "c.pkir.yaml")
    docs = [
        _doc(tmp_path, "a.pkir.yaml", ["D == 1024"]),
        _doc(tmp_path, "b.pkir.yaml", ["D == 256"]),
        _doc(tmp_path, "c.pkir.yaml", ["D == 512"]),
    ]
    selection = group_selection(group, docs, BLOCK_GRAPH, BLOCK)
    assert [choice.index for choice in selection.choices] == [0, 1]
    assert selection.unused == ("c.pkir.yaml",)
    assert any("no shape binding selects" in problem for problem in selection.problems)


def test_a_narrowed_task_carries_only_the_bindings_the_document_was_selected_for() -> None:
    """How one document is run over its own bindings without `difftest/groups.py` knowing why."""
    task = {"shapes": "qkv_v0", "shape_sets": {"qkv_v0": [dict(b) for b in QKV]}, "seed": 0}
    narrowed = _task_for_bindings(task, [QKV[2]])
    assert narrowed["shape_sets"]["qkv_v0"] == [dict(QKV[2])]
    assert narrowed["seed"] == 0  # everything else survives
    assert task["shape_sets"]["qkv_v0"] == [dict(b) for b in QKV]  # the caller's task is untouched


# --- end to end through the real gates ---------------------------------------------------------


def _three_pinned_documents(run: Path) -> None:
    """Split `qkv_proj`'s scaffold into one document per `qkv_v0` binding, pinned by `assume`."""
    base = yaml.safe_load((run / "kernels" / "qkv_proj.pkir.yaml").read_text(encoding="utf-8"))
    names = []
    for binding in QKV:
        data = {**base, "assume": [*base["assume"], f"K == {binding['K']}"]}
        name = f"kernels/qkv_k{binding['K']}.pkir.yaml"
        (run / name).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        names.append(name)
    (run / "kernels" / "qkv_proj.pkir.yaml").unlink()
    plan = yaml.safe_load((run / "plan.yaml").read_text(encoding="utf-8"))
    plan["groups"][0]["pkir"] = names
    (run / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")


def test_g3_lowers_one_artifact_per_document_and_records_the_selection(tmp_path: Path) -> None:
    """Three documents, three bindings, three artifacts, and a selection map that says which."""
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    _three_pinned_documents(run)
    code, report = run_check(run, upto="G3")
    assert code == 0, report.summary()
    metrics = report.metrics or {}
    assert sorted(metrics["lowered"]) == [
        "qkv_proj.qkv_k1000",
        "qkv_proj.qkv_k1024",
        "qkv_proj.qkv_k64",
    ]
    for name in metrics["lowered"]:
        assert (run / "lowered" / f"{name}.cu").is_file()
    chosen = metrics["selection"]["qkv_proj"]
    assert [entry["document_index"] for entry in chosen["bindings"]] == [0, 1, 2]
    assert [entry["binding"]["K"] for entry in chosen["bindings"]] == [1024, 1000, 64]
    assert "unused" not in chosen and "problems" not in chosen


def test_init_scaffolds_one_document_per_binding_and_dedupes_the_general_regions(
    tmp_path: Path,
) -> None:
    """The scaffold side, through the real `init_run` -- not by asserting the call site exists.

    What it has to produce, region by region, is the table `docs/blockers.md` B13 says no single
    document can: the head templates' `tile.k` is the head dimension, so `split`/`attn`/`merge` need
    one document per binding; the RMSNorm mean divisor must be a literal, so `norm` does; and a
    plain GEMM bakes in nothing, so `qkv` and `out` must come back as **one** document covering both
    bindings. The last part is not an optimization: two byte-identical documents would be covered by
    two documents at every binding, which selection then has to refuse as ambiguous.

    The emitted constants are read out of the generated CUDA rather than off the document, because
    the document is only a claim until a template reads it: `BK` *is* the head dimension in these
    templates, and the score scale is `BK ** -0.5`.
    """
    run = init_run("attention_block", tmp_path / "run", device="sm86", per_binding=True)
    plan = yaml.safe_load((run / "plan.yaml").read_text(encoding="utf-8"))
    named = {group["id"]: group["pkir"] for group in plan["groups"]}
    assert named["norm"] == ["kernels/norm_d1024.pkir.yaml", "kernels/norm_d256.pkir.yaml"]
    assert named["attn"] == ["kernels/attn_d1024_h16.pkir.yaml", "kernels/attn_d256_h8.pkir.yaml"]
    # Shape-general: one document, and the bare-string spelling every plan has always written.
    assert named["qkv"] == "kernels/qkv.pkir.yaml"
    assert named["out"] == "kernels/out.pkir.yaml"

    code, report = run_check(run, upto="G3")
    assert code == 0, report.summary()
    emitted = {
        path.name: path.read_text(encoding="utf-8")
        for path in (run / "lowered").glob("*.cu")
        if not path.name.endswith(".ptx.cu")
    }
    assert len(emitted) == 10  # 6 regions, 4 of which carry a document per binding
    # The head dimension tracks the binding instead of being frozen at the first one.
    assert "BK = 64" in emitted["attn.attn_d1024_h16.cu"]
    assert "BK = 32" in emitted["attn.attn_d256_h8.cu"]
    assert "SCORE_SCALE = 0.125" in emitted["attn.attn_d1024_h16.cu"]  # 64 ** -0.5
    assert "SCORE_SCALE = 0.1767766952966369" in emitted["attn.attn_d256_h8.cu"]  # 32 ** -0.5
    # And the RMSNorm divides by the axis it actually normalized.
    assert "/ 1024.0f" in emitted["norm.norm_d1024.cu"]
    assert "/ 256.0f" in emitted["norm.norm_d256.cu"]

    chosen = (report.metrics or {})["selection"]
    assert [entry["document_index"] for entry in chosen["attn"]["bindings"]] == [0, 1]
    # Both bindings answered by the one shape-general document: correct, not a selection failure.
    assert [entry["document_index"] for entry in chosen["qkv"]["bindings"]] == [0, 0]
    assert all("problems" not in group for group in chosen.values())


def test_g1_refuses_a_plan_whose_documents_leave_a_binding_uncovered(tmp_path: Path) -> None:
    """The cheap, early half: decidable from plan + task + `assume`, before anything is lowered.

    Reported at G1 with exit 1, because it is the agent's plan that is wrong and G1 is where a
    static property of the plan belongs. G3 deliberately does not select -- it lowers every document
    a group names -- so §6's "a post-G2 G3 refusal is exit 2" is untouched by this change.
    """
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    _three_pinned_documents(run)
    plan = yaml.safe_load((run / "plan.yaml").read_text(encoding="utf-8"))
    dropped = plan["groups"][0]["pkir"].pop()  # the K == 64 document
    (run / dropped).unlink()
    (run / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert report.gate == "static"
    coverage = [diag for diag in report.diagnostics if diag.code == "S-PARTITION"]
    assert coverage, report.summary()
    assert "{M: 1, K: 64, N: 64}" in coverage[0].message
    assert "K == 1024" in coverage[0].message and "K == 1000" in coverage[0].message
    assert coverage[0].file == "plan.yaml" and coverage[0].line > 0
    assert coverage[0].pointer == "/groups/0/pkir"
