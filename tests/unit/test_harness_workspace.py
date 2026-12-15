"""Workspace lifecycle, G0/G1, diagnostics, budget, submit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from nomad.harness.check import BudgetExhausted, HarnessError, run_check
from nomad.harness.workspace import init_run, read_state, submit, write_state

ROOT = Path(__file__).resolve().parents[2]


def qkv_run(tmp_path: Path) -> Path:
    return init_run("qkv_proj", tmp_path / "run", start="unfused")


def block_run(tmp_path: Path) -> Path:
    return init_run("attention_block", tmp_path / "block", start="unfused")


def load_yaml(path: Path):
    return yaml.safe_load(path.read_text())


def dump_yaml(path: Path, data) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def test_init_writes_workspace_and_scaffold(tmp_path):
    run = qkv_run(tmp_path)
    for name in [
        "task.yaml",
        "devicespec.yaml",
        "graph.yaml",
        "catalog.yaml",
        "plan.yaml",
        "run.json",
    ]:
        assert (run / name).is_file(), name
    plan = load_yaml(run / "plan.yaml")
    assert plan["groups"] == [
        {
            "id": "qkv_proj",
            "pattern": "single",
            "ops": ["qkv_proj"],
            "pkir": "kernels/qkv_proj.pkir.yaml",
        }
    ]
    kernel = load_yaml(run / "kernels" / "qkv_proj.pkir.yaml")
    assert kernel["kernel"] == "qkv_proj"
    assert kernel["placement"].keys() == {"sm86"}
    assert read_state(run)["hashes"]["task.yaml"]


def test_qkv_is_admitted_and_snapshotted(tmp_path):
    run = qkv_run(tmp_path)
    code, report = run_check(run, upto="G1")
    assert code == 0
    assert report.verdict == "admitted"
    report_json = json.loads((run / "diagnostics" / "latest.json").read_text())
    assert report_json["verdict"] == "admitted"
    assert report_json["diagnostics"] == []
    assert report_json["gate"] == "static"
    assert (run / "snapshots" / "001" / "plan.yaml").is_file()
    assert (run / "log.jsonl").read_text().strip()


def test_unknown_key_is_located(tmp_path):
    run = qkv_run(tmp_path)
    kernel = run / "kernels" / "qkv_proj.pkir.yaml"
    text = kernel.read_text().replace("tile:\n  m: 64", "tile:\n  m: 64\n  mm: 1")
    kernel.write_text(text)
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert report.gate == "parse"
    unknown = [d for d in report.bounded() if d.code == "P-UNKNOWN-KEY"]
    assert unknown and unknown[0].line > 0
    assert unknown[0].pointer.endswith("/tile/mm")


def test_missing_kernel_is_parse_failure(tmp_path):
    run = qkv_run(tmp_path)
    (run / "kernels" / "qkv_proj.pkir.yaml").unlink()
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert report.gate == "parse"
    assert any(d.code == "P-SCHEMA" for d in report.bounded())


def test_plan_partition_error(tmp_path):
    run = qkv_run(tmp_path)
    plan = load_yaml(run / "plan.yaml")
    plan["groups"][0]["ops"] = []
    dump_yaml(run / "plan.yaml", plan)
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert [d.code for d in report.bounded()] == ["S-PARTITION"]


def test_plan_pattern_error(tmp_path):
    run = qkv_run(tmp_path)
    plan = load_yaml(run / "plan.yaml")
    plan["groups"][0]["pattern"] = "norm_gemm"
    dump_yaml(run / "plan.yaml", plan)
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert [d.code for d in report.bounded()] == ["S-PATTERN"]


def test_layout_must_be_in_catalog(tmp_path):
    run = qkv_run(tmp_path)
    plan = load_yaml(run / "plan.yaml")
    plan["layouts"] = {"y": "nonsense"}
    dump_yaml(run / "plan.yaml", plan)
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert [d.code for d in report.bounded()] == ["S-LAYOUT"]


def test_rewrite_side_condition(tmp_path):
    run = qkv_run(tmp_path)
    plan = load_yaml(run / "plan.yaml")
    plan["rewrites"] = [{"rule": "fold_norm_gain"}]
    dump_yaml(run / "plan.yaml", plan)
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert [d.code for d in report.bounded()] == ["S-REWRITE"]


def test_placement_key_and_capacity(tmp_path):
    run = qkv_run(tmp_path)
    kernel = run / "kernels" / "qkv_proj.pkir.yaml"
    doc = load_yaml(kernel)
    doc["placement"] = {"a40": doc["placement"]["sm86"]}
    dump_yaml(kernel, doc)
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert any(d.code == "S-PLACEMENT" for d in report.bounded())

    doc["placement"] = {"sm86": doc["placement"]["a40"]}
    doc["buffers"]["A"]["stages"] = 10
    doc["buffers"]["B"]["stages"] = 10
    dump_yaml(kernel, doc)
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert any(d.code == "S-CAPACITY" for d in report.bounded())


def test_kernel_name_must_match_group(tmp_path):
    run = qkv_run(tmp_path)
    kernel = run / "kernels" / "qkv_proj.pkir.yaml"
    doc = load_yaml(kernel)
    doc["kernel"] = "not_qkv"
    dump_yaml(kernel, doc)
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert any(d.code == "S-CAPABILITY" for d in report.bounded())


def test_readonly_change_is_harness_error(tmp_path):
    run = qkv_run(tmp_path)
    (run / "task.yaml").write_text((run / "task.yaml").read_text() + "\n# edited\n")
    with pytest.raises(HarnessError):
        run_check(run, upto="G1")


def test_budget_exhaustion(tmp_path):
    run = qkv_run(tmp_path)
    state = read_state(run)
    state["checks_used"] = 40
    write_state(run, state)
    with pytest.raises(BudgetExhausted):
        run_check(run, upto="G1")


def test_submit_chooses_admitted_snapshot(tmp_path):
    run = qkv_run(tmp_path)
    run_check(run, upto="G1")
    path, result = submit(run)
    assert path.is_file()
    assert result["status"] == "admitted"
    assert result["snapshot"] == "snapshots/001"


def test_attention_block_unfused_is_admitted_at_g1(tmp_path):
    """All six regions of the unfused block are expressible, so G1 admits the start state.

    This assertion used to be its opposite -- `set(codes) == {"S-UNSUPPORTED"}` with
    norm/split/attn/merge among the rejected groups -- and that was right while PKIR could spell
    only a linear region. `rmsnorm` and `layout` became expressible with contract §9's
    reduce/broadcast/elementwise/layout and `sdpa` with §10's carry/rescale/mask, so refusing them
    here would now be G1 answering a question it does not own: whether a *backend* has a template
    is G3's, and `test_the_block_lowers_once_the_normalized_axis_is_pinned` (this file, below) pins
    that it is answered there. The scaffold itself no longer reaches G3 at all -- `V-EQUIV` stops it
    at G2 over the RMSNorm mean divisor -- so what G1 must not do is pre-judge a question a later
    gate owns, whichever gate that turns out to be.

    This docstring was stale twice: it named a test deleted when the pin was rewritten, and it said
    the question is "still asked" at G3 when a stronger G2 now stops the scaffold before it gets
    there. Both drifted the same way -- the code was updated and the prose explaining it was not.
    """

    run = block_run(tmp_path)
    code, report = run_check(run, upto="G1")
    assert code == 0, report.summary()
    assert report.verdict == "admitted" and report.diagnostics == []
    scaffolds = sorted(path.name for path in (run / "kernels").glob("*.pkir.yaml"))
    assert scaffolds == [
        "attn.pkir.yaml",
        "merge.pkir.yaml",
        "norm.pkir.yaml",
        "out.pkir.yaml",
        "qkv.pkir.yaml",
        "split.pkir.yaml",
    ]
    # Each scaffold declares its own group boundary: that is what G1 just checked for all six.
    boundaries = {
        path.stem.removesuffix(".pkir"): sorted(load_yaml(path)["tensors"])
        for path in (run / "kernels").glob("*.pkir.yaml")
    }
    assert boundaries["norm"] == ["g", "h", "x"]
    assert boundaries["split"] == ["k", "q", "qkv", "v"]
    assert boundaries["attn"] == ["k", "o", "q", "v"]
    assert boundaries["merge"] == ["o", "o2"]


def test_the_unpinned_normalized_axis_is_caught_at_g2_not_g3(tmp_path):
    """The scaffold's deliberate hole is answered by G2 symbolically, a gate before lowering.

    `norm`'s scaffold leaves the RMSNorm mean divisor at a placeholder, because `block_v0` binds
    `D` to **two** values (1024 and 256) and PKIR v0.3 cannot name a tensor extent as an
    `elementwise` operand -- so no literal is right for the task, and the document is deliberately
    incomplete rather than unfinished (`harness/templates.py` says so at both operand sites).

    This test used to assert the hole surfaced at **G3 as `L-TEMPLATE`** on
    `/body/2/elementwise/operand`, exit 2. That was not a property of the defect, it was the
    deepest gate that could see it: G2 could compare declared shapes and slots but not *meaning*.
    With `V-EQUIV` symbolic equivalence in place, G2 now rejects it for the right reason and names
    the residual -- the argument of `rsqrt` exceeds the reference's by `63/64 * sum(x*x)`, which is
    exactly a mean divided by 1 where it should be divided by 64. Earlier, cheaper, and about the
    computation instead of about template coverage.

    The pinned arm -- that one edit to one document clears both G2 and G3 and emits CUDA for all six
    regions -- is `test_the_block_lowers_once_the_normalized_axis_is_pinned` below. The two together
    are what make the gate's earliness a measured property rather than a claim.

    Nothing here runs a kernel: this host has no GPU.
    """

    run = block_run(tmp_path)
    code, report = run_check(run, upto="G3")
    assert code == 1, report.summary()  # a G2 rejection is the agent's to fix, so exit 1
    assert report.gate == "verify"
    assert {d.code for d in report.bounded()} == {"V-EQUIV"}
    # Located, not global: five of the six regions are equivalent to their references.
    assert {d.file for d in report.bounded()} == {"kernels/norm.pkir.yaml"}
    assert all(d.line > 0 for d in report.bounded())
    # The residual is evidence, not just a verdict -- it says which term is wrong and by how much.
    message = " ".join(d.message for d in report.bounded())
    assert "rsqrt" in message and "63/64" in message
    # G2 rejected, so nothing lowered at all -- not even the five regions that would have.
    assert not (run / "lowered").exists() or not any((run / "lowered").glob("*.cu"))


def test_the_block_lowers_once_the_normalized_axis_is_pinned(tmp_path):
    """The whole block at G3, after the one edit its own G3 diagnostic asks for.

    The scaffold leaves the RMSNorm mean divisor at a placeholder and the normalized axis unpinned,
    because `block_v0` binds `D` to **two** different values (1024 and 256), so no literal is right
    for the task -- see `harness/templates.py`. Declaring the pin and dividing by it is one edit to
    one document, and it is the agent's to make. With it, every region of the attention block
    lowers and emits CUDA: the proposal's full-block lowering, which is what G4/G5 need to exist at
    all.
    """

    run = block_run(tmp_path)
    doc = load_yaml(run / "kernels" / "norm.pkir.yaml")
    doc["assume"] = ["D == 1024", *doc["assume"]]
    doc["body"][2]["elementwise"]["operand"] = 1024.0
    dump_yaml(run / "kernels" / "norm.pkir.yaml", doc)

    code, report = run_check(run, upto="G3")
    assert code == 0, report.summary()
    assert report.verdict == "admitted" and report.gate == "lower"
    # `*.ptx.cu` is the device-only half `nvcc -ptx` is handed, not a region's artifact.
    emitted = sorted(
        path.name for path in (run / "lowered").glob("*.cu") if not path.name.endswith(".ptx.cu")
    )
    assert emitted == ["attn.cu", "merge.cu", "norm.cu", "out.cu", "qkv.cu", "split.cu"]
    # G4 is the next question, and which answer is correct depends on the host. Asserting
    # `D-UNAVAILABLE` unconditionally made this test fail on the one machine it matters most on:
    # a GPU box *executes* G4 here and returns real block diagnostics, so the bare assertion was
    # only ever true by accident of running on a CPU node.
    code, report = run_check(run, upto="G4")
    codes = [d.code for d in report.bounded()]
    if torch.cuda.is_available():  # pragma: no cover - only the GPU box reaches this
        # Whether the block *passes* G4 is not settled -- `attn` is currently wrong at this
        # binding -- so pin only the thing that is: G4 actually ran, rather than declining.
        assert "D-UNAVAILABLE" not in codes, report.summary()
    else:
        assert codes == ["D-UNAVAILABLE"]


def test_an_unknown_op_kind_is_still_unsupported(tmp_path):
    """The coverage the rewrite above must not lose: an op kind PKIR cannot spell is refused.

    `SINGLE_OP_KINDS` is enumerated, not open. A graph whose op is not in it reaches
    `S-UNSUPPORTED` at the plan check, before any PKIR document is examined.
    """

    graph = {
        "graph": "gelu_only",
        "params": ["M", "K"],
        "tensors": {
            "x": {"shape": ["M", "K"], "dtype": "f16"},
            "y": {"shape": ["M", "K"], "dtype": "f16", "out": True},
        },
        "ops": [{"id": "act", "kind": "gelu", "in": ["x"], "out": ["y"]}],
    }
    path = tmp_path / "graph.yaml"
    dump_yaml(path, graph)
    run = init_run("gelu_only", tmp_path / "gelu", start="unfused", graph_path=path)
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert [d.code for d in report.bounded()] == ["S-UNSUPPORTED"]
    assert report.bounded()[0].group == "act"
    assert "'gelu'" in report.bounded()[0].message


def test_attention_target_plan_still_unsupported(tmp_path):
    run = block_run(tmp_path)
    plan = load_yaml(run / "plan.yaml")
    plan["rewrites"] = [{"rule": "norm_as_row_scale"}, {"rule": "fold_norm_gain"}]
    dump_yaml(run / "plan.yaml", plan)
    code, report = run_check(run, upto="G1")
    assert code == 1
    rewrite = [d for d in report.bounded() if d.code == "S-REWRITE"]
    assert rewrite and "fold_norm_gain" in rewrite[0].message
