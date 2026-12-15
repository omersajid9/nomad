"""Cost contributions for the PKIR v0.2 constructs, and the honesty rule that governs them.

`nomad cost` costed a region's `matmul` and nothing else, so a fused group's estimate silently
omitted its whole normalization prologue -- a wrong number presented as a right one. These tests pin
the fix and, more importantly, pin its limits:

* **counted from the document.** A construct's element-ops are counted per execution and multiplied
  by the enclosing trip counts and the grid's block count, so a prologue recomputed once per column
  block is counted once per column block.
* **absent input -> `null`** (portability contract §7). `trn2.yaml` declares `cost.peak_flops: {}`
  because no clock figure could be sourced, so every arithmetic term on `trn2` is `null` and names
  the key it wanted. No DeviceSpec key carries an *on-chip* movement rate at all, so a movement-only
  construct is `null` on **both** devices. Neither is ever filled in with a default.

The unfused `qkv_proj` numbers are pinned too: adding the construct rules must not move them.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from nomad.cost.model import estimate
from nomad.harness.workspace import init_run
from nomad.reference.block import graph_norm_qkv

ROOT = Path(__file__).resolve().parents[2]
FUSED_PKIR = ROOT / "examples" / "norm_qkv.pkir.yaml"

#: The first `qkv_v0` binding, which is what `estimate` costs.
BINDING = {"M": 128, "N": 3072, "K": 1024}


# --------------------------------------------------------------------------- helpers


def fused_run(tmp_path: Path, device: str = "sm86") -> Path:
    """A one-group `norm_gemm` workspace holding the worked fused region."""
    graph_path = tmp_path / f"graph-{device}.yaml"
    graph_path.write_text(yaml.safe_dump(graph_norm_qkv(), sort_keys=False), encoding="utf-8")
    run = init_run("norm_qkv", tmp_path / f"run-{device}", graph_path=graph_path, device=device)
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


def fused_group(tmp_path: Path, device: str = "sm86") -> dict[str, Any]:
    return estimate(fused_run(tmp_path, device), "norm_qkv")["groups"][0]


def qkv_group(tmp_path: Path) -> dict[str, Any]:
    run = init_run("qkv_proj", tmp_path / "qkv", start="unfused")
    return estimate(run, "qkv_proj")["groups"][0]


# ------------------------------------------------- the fused region becomes costable


def test_the_fused_group_is_costed_at_its_gemms_shape(tmp_path) -> None:
    """A `norm_gemm` group's shapes come from its `linear`, not from its first op.

    Its first op is the rmsnorm, whose second input is the rank-1 gain; reading (activation, weight)
    off that yielded a rank-1 "weight" and the whole group fell out as `symbolic` -- uncosted.
    """
    group = fused_group(tmp_path)
    assert group["status"] == "ok"
    assert group["shape"] == BINDING
    assert group["flops"] == 2 * 128 * 3072 * 1024
    assert group["blocks"] == 2 * 48  # ceil(128/64) x ceil(3072/64)


def test_every_v02_construct_in_the_region_contributes(tmp_path) -> None:
    """`reduce`, `broadcast` and `elementwise` are all in the fused body, and all now counted."""
    constructs = fused_group(tmp_path)["constructs"]
    assert {"reduce", "broadcast", "elementwise", "matmul", "copy", "fill"} <= set(constructs)
    for kind in ("reduce", "broadcast", "elementwise"):
        assert constructs[kind]["steps"] > 0
        assert constructs[kind]["executions"] > 0
        assert constructs[kind]["elements"] > 0


def test_construct_executions_count_every_block_and_trip(tmp_path) -> None:
    """One `reduce`, inside a 32-trip loop, over 96 blocks: 3072 executions, not one."""
    constructs = fused_group(tmp_path)["constructs"]
    blocks, trips = 96, 32  # ceil(1024/32) K-tiles

    assert constructs["reduce"]["steps"] == 1
    assert constructs["reduce"]["executions"] == blocks * trips
    # Its source is the squared activation tile, 64 x 32 elements, one accumulate each.
    assert constructs["reduce"]["flops"] == {"f32": blocks * trips * 64 * 32}
    # The two broadcasts fill a 64 x 32 tile each and perform no arithmetic.
    assert constructs["broadcast"]["steps"] == 2
    assert constructs["broadcast"]["flops"] == {}
    assert constructs["broadcast"]["elements"] == 2 * blocks * trips * 64 * 32


def test_the_prologue_is_a_real_share_of_the_regions_work(tmp_path) -> None:
    """The point of the exercise: the omitted prologue is not noise.

    Lane-wise ops in the normalization are a few percent of the GEMM's FLOPs, but they run on the
    lane datapath (`cost.peak_flops.f32`), which is 4x slower than the matmul unit here -- so
    omitting them understated the region, and by more than their FLOP share suggests.
    """
    group = fused_group(tmp_path)
    constructs = group["constructs"]
    lane_flops = sum(
        sum(constructs[kind]["flops"].values()) for kind in ("reduce", "elementwise", "broadcast")
    )
    matmul_flops = sum(constructs["matmul"]["flops"].values())
    assert 0.01 < lane_flops / matmul_flops < 0.10
    # And the region reads its activation twice -- once per pass over K -- which is traffic the
    # old estimate's single `bytes_per_block` term never showed.
    assert constructs["copy"]["global_bytes"] > 2 * 128 * 1024 * 2


def test_the_fused_estimate_changes_once_the_rules_exist(tmp_path) -> None:
    """Before: `{status: symbolic}`. After: a breakdown whose GEMM term alone is not the total."""
    group = fused_group(tmp_path)
    matmul_only = group["constructs"]["matmul"]["seconds_costed"]
    assert matmul_only > 0
    assert group["estimate"]["seconds_costed"] > matmul_only


# ------------------------------------------------------- §7: absence propagates as null


def test_lane_arithmetic_is_costed_from_the_declared_peak_flops(tmp_path) -> None:
    """A costed term names the `cost.*` key its rate came from, so the input is auditable."""
    constructs = fused_group(tmp_path)["constructs"]
    reduce_entry = constructs["reduce"]

    assert reduce_entry["missing"] == []
    assert reduce_entry["rates"] == {"cost.peak_flops.f32": 3.74e13}
    assert reduce_entry["seconds"] == pytest.approx(
        reduce_entry["flops"]["f32"] / 3.74e13, rel=1e-9
    )
    # The matmul is charged at the matmul unit's rate, keyed on its *operand* dtype.
    assert constructs["matmul"]["rates"] == {"cost.peak_flops.f16": 1.497e14}


def test_movement_only_constructs_are_null_on_sm86_too(tmp_path) -> None:
    """`broadcast` moves data between on-chip buffers and no DeviceSpec key rates that.

    This is `null` on a device whose spec is otherwise complete, which is the point: the gap is in
    the spec's vocabulary, not in one device's calibration, and saying so beats inventing a rate.
    """
    broadcast = fused_group(tmp_path)["constructs"]["broadcast"]
    assert broadcast["seconds"] is None
    assert broadcast["on_chip_bytes"] > 0
    assert broadcast["rates"] == {}
    assert any("on-chip movement rate" in reason for reason in broadcast["missing"])


def test_a_mixed_dtype_construct_reports_the_half_it_cannot_cost(tmp_path) -> None:
    """The fused `elementwise` chain computes in f32 and in f16; only f32 has a lane rate here.

    `cost.peak_flops.f16` on sm86 is the tensor-core figure (`capabilities.matmul`), not a
    CUDA-core one, so charging lane-wise f16 work against it would be a 2x-optimistic guess.
    """
    elementwise = fused_group(tmp_path)["constructs"]["elementwise"]
    assert set(elementwise["flops"]) == {"f16", "f32"}
    assert elementwise["seconds"] is None  # incomplete, so no number is offered
    assert elementwise["seconds_costed"] > 0  # but the f32 half is still reported
    assert any("capabilities.matmul rate" in reason for reason in elementwise["missing"])


def test_every_arithmetic_term_is_null_on_trn2(tmp_path) -> None:
    """`trn2.yaml` declares `cost.peak_flops: {}`; no term may invent a rate from thin air."""
    group = fused_group(tmp_path, device="trn2")
    constructs = group["constructs"]

    for kind in ("reduce", "elementwise", "matmul"):
        entry = constructs[kind]
        assert entry["seconds"] is None, kind
        assert entry["seconds_costed"] == 0.0, kind
        assert entry["rates"] == {}, kind
        assert any("cost.peak_flops" in reason for reason in entry["missing"]), kind
    # Off-chip movement too: trn2 declares no HBM bandwidth either, and says why in the file.
    assert any("cost.bandwidth_bytes_s" in r for r in constructs["copy"]["missing"])
    assert group["estimate"]["seconds"] is None
    assert group["estimate"]["seconds_costed"] == 0.0


def test_trn2_still_reports_the_work_the_document_asks_for(tmp_path) -> None:
    """Absence of a *rate* must not erase the counts: those come from the PKIR, not the device."""
    sm86 = fused_group(tmp_path)["constructs"]
    trn2 = fused_group(tmp_path, device="trn2")["constructs"]
    for kind in ("reduce", "broadcast", "elementwise", "matmul", "copy", "fill"):
        for key in ("steps", "executions", "elements", "flops", "global_bytes", "on_chip_bytes"):
            assert sm86[kind][key] == trn2[kind][key], (kind, key)


def test_an_incomplete_estimate_never_reports_a_total(tmp_path) -> None:
    """§7's rule, at the group level: one null term makes the region's time null, with reasons."""
    rollup = fused_group(tmp_path)["estimate"]
    assert rollup["complete"] is False
    assert rollup["seconds"] is None
    assert rollup["seconds_costed"] > 0  # explicitly a lower bound, not the region's time
    assert len(rollup["missing"]) >= 2
    assert all(": " in reason for reason in rollup["missing"])  # every reason names its construct


def test_layout_is_costed_and_v03_constructs_are_listed_as_uncosted() -> None:
    """The fourth v0.2 construct, plus the rule for a construct this model has no rule for.

    `layout` appears in no region the fused track owns, so it is exercised on the SDPA example --
    which also carries the v0.3 `rescale`, whose absence from this model is *reported* rather than
    silently dropped. Dropping it would understate the region while still printing a total.
    """
    from nomad.cost.model import constructs as contributions
    from nomad.devicespec.spec import load_device
    from nomad.pkir.models import parse_pkir

    sdpa = ROOT / "examples" / "sdpa.pkir.yaml"
    if not sdpa.is_file():  # pragma: no cover - the SDPA track owns this example
        pytest.skip("examples/sdpa.pkir.yaml is not present")
    doc, diags = parse_pkir(sdpa)
    assert diags == [] and doc is not None
    tile = {"tile.m": doc.tile.m, "tile.n": doc.tile.n, "tile.k": doc.tile.k}
    env = {**tile, "B": 2, "S": 128, "D": 1024, "H": 16}
    blocks = 2 * 16 * (128 // tile["tile.m"])  # grid: bn = B * H, bm = ceil_div(S, tile.m)
    reported, rollup = contributions(doc, load_device("sm86"), tile, env, blocks)

    layout = reported["layout"]
    assert layout["steps"] == 1 and layout["executions"] > 0
    assert layout["flops"] == {} and layout["on_chip_bytes"] > 0  # a move, not arithmetic
    assert layout["seconds"] is None  # on-chip movement, same gap as `broadcast`
    assert rollup["complete"] is False
    assert any("rescale: 3 step(s) have no contribution rule" in r for r in rollup["missing"])
    # Each reason names its construct exactly once.
    assert not any(
        reason.startswith(("layout: layout:", "copy: copy:")) for reason in rollup["missing"]
    )


# ----------------------------------------------- occupancy propagates absence too (§7)


def test_occupancy_is_null_on_a_device_without_block_residency(tmp_path) -> None:
    """`trn2.yaml` omits `workers_per_unit_max` on purpose, so there is no occupancy to report.

    The on-chip capacity ratio on its own -- `sbuf_capacity // footprint` -- is a footprint fact,
    not an occupancy. Reported as one it put `occupancy_hint: 774` (29360128 // 37888) inside an
    admitted trn2 report; a portable document is what surfaces it, because its `tier: scratch`
    resolves onto SBUF where the legacy `tier: shared` simply fails to resolve.
    """
    run = init_run("qkv_proj", tmp_path / "trn2", start="unfused", device="trn2")
    shutil.copy2(
        ROOT / "examples" / "qkv_proj_trn2.pkir.yaml", run / "kernels" / "qkv_proj.pkir.yaml"
    )
    group = estimate(run, "qkv_proj")["groups"][0]

    assert group["tier_bytes"] == {"sbuf": 37888, "psum": 16384}  # the footprint is still reported
    assert group["occupancy_hint"] is None
    assert fused_group(tmp_path, device="trn2")["occupancy_hint"] is None


def test_occupancy_on_sm86_still_comes_from_both_declared_terms(tmp_path) -> None:
    """sm86 declares `warps_per_sm_max: 48`; 48 // 4 warps = 12, capped by 102400 // 37888 = 2."""
    assert qkv_group(tmp_path)["occupancy_hint"] == 2
    assert fused_group(tmp_path)["occupancy_hint"] == 2


def test_a_group_with_no_contraction_is_unshaped_not_a_crash(tmp_path) -> None:
    """An `attention` region's first op is a one-input `layout`; costing must not index past it."""
    from nomad.cost.model import gemm_op
    from nomad.graph.plan import Group
    from nomad.graph.schema import GraphDoc
    from nomad.reference.block import graph_attention_block

    graph = GraphDoc.model_validate(graph_attention_block())
    group = Group(
        id="attention", pattern="attention", ops=["split", "attn", "merge"], pkir="k.pkir.yaml"
    )
    op = gemm_op(graph, group)
    assert op.id == "split" and len(op.in_) == 1  # no weight to read a contraction off


# ------------------------------------------------- the unfused region must not move


def test_the_unfused_qkv_numbers_are_unchanged(tmp_path) -> None:
    """The reported sm86 footprint for the plain GEMM is a fixed point of this change."""
    group = qkv_group(tmp_path)
    assert group["shared_bytes"] == 37888
    assert group["register_bytes"] == 16384
    assert group["occupancy_hint"] == 2
    assert group["tier_bytes"] == {"shared": 37888, "register": 16384}
    assert group["flops"] == 2 * 128 * 3072 * 1024
    assert group["bytes_per_block"] == 270336


def test_the_unfused_region_declares_no_v02_construct(tmp_path) -> None:
    """Nothing is attributed to the plain GEMM that its document does not declare."""
    constructs = qkv_group(tmp_path)["constructs"]
    assert set(constructs) == {"copy", "fill", "matmul"}
    assert constructs["matmul"]["flops"] == {"f16": 2 * 128 * 3072 * 1024}
