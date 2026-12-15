"""A G4 verdict records the tolerance it was judged at.

`ShapeResult` used to carry `max_abs_err`, `mismatched` and `numel` but not the threshold those
were decided against. That was tolerable while the threshold was the constant `ATOL = RTOL = 2e-2`
of `docs/pkir-spec.md` §8 -- a reader could look it up. It stopped being tolerable when the fused
`norm_gemm` pattern's absolute tolerance became **derived per shape binding** from the case's own
operands (`nomad.difftest.groups.GROUP_ATOL`, derived in `docs/tolerances.md` §3): "G4: match" in
`diagnostics/latest.json` then names a verdict whose threshold is a function of data the record
does not contain, which is not a claim anyone can check.

So `compare` records `atol` and `rtol`, and `harness/check.py` already copies `result.__dict__`
into `metrics.difftest`, which is what `test_the_recorded_result_is_what_the_run_record_carries`
pins. The encoding of "no threshold" matters as much as the threshold: both fields are `None`
exactly when no element was compared, so an absent tolerance can never be misread as the default
one.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from nomad.difftest.groups import ATOL, RTOL, group_case, run_group, shape_bindings
from nomad.difftest.harness import ShapeResult, compare
from nomad.graph.plan import load_plan
from nomad.graph.schema import load_graph
from nomad.harness.workspace import init_run, read_task
from nomad.reference.block import graph_norm_qkv, group_norm_gemm

ROOT = Path(__file__).resolve().parents[2]
FUSED_PKIR = ROOT / "examples" / "norm_qkv.pkir.yaml"


# --------------------------------------------------------------------------- helpers


def fused_run(tmp_path: Path) -> Path:
    """A run workspace whose one group is the fused `norm_gemm` region (as `test_fused_difftest`).

    `graph_norm_qkv()` is the attention block's first two ops on their own, so the plan is a single
    `norm_gemm` group and the derived `GROUP_ATOL` floor applies to it.
    """
    graph_path = tmp_path / "graph.yaml"
    graph_path.write_text(yaml.safe_dump(graph_norm_qkv(), sort_keys=False), encoding="utf-8")
    run = init_run("norm_qkv", tmp_path / "run", graph_path=graph_path)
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


def faithful(x, g, w):
    """The group's own oracle as the candidate: every shape passes, so `ok` is not the subject."""
    return group_norm_gemm(x, g, w, eps=1.0e-6)


def stand_in(name: str, fn) -> SimpleNamespace:
    """A stand-in for a built extension module: one attribute, named like the PKIR kernel."""
    return SimpleNamespace(**{name: fn})


# ------------------------------------------------------------------- `compare` records both


def test_compare_records_the_tolerance_it_used() -> None:
    y = torch.zeros(4, 4)
    result = compare(y, y.clone(), "4x4", atol=0.5, rtol=0.125)
    assert (result.atol, result.rtol) == (0.5, 0.125)
    assert result.ok


def test_compare_records_the_default_tolerance_when_the_caller_names_none() -> None:
    y = torch.zeros(4, 4)
    assert (compare(y, y.clone(), "4x4").atol, compare(y, y.clone(), "4x4").rtol) == (ATOL, RTOL)


def test_a_result_with_no_comparison_records_no_tolerance() -> None:
    """A shape/dtype mismatch judged nothing, so claiming a threshold would be a false record."""

    result = compare(torch.zeros(4, 4), torch.zeros(4, 5), "4x4")
    assert not result.ok and result.error is not None
    assert result.atol is None and result.rtol is None


def test_a_crash_records_no_tolerance() -> None:
    """`run_group`'s crash path constructs `ShapeResult` directly; it must stay `None` there too."""

    assert ShapeResult("s", ok=False, error="TypeError: boom").atol is None
    assert ShapeResult("s", ok=False, error="TypeError: boom").rtol is None


def test_a_mismatch_records_the_threshold_it_failed() -> None:
    """The case the record exists for: a rejection must say what it was rejected against."""

    y, ref = torch.tensor([1.0]), torch.tensor([2.0])
    result = compare(y, ref, "1", atol=0.1, rtol=0.0)
    assert not result.ok and result.mismatched == 1
    assert (result.atol, result.rtol) == (0.1, 0.0)
    # The record is self-contained: the verdict can be re-derived from the numbers it carries.
    assert result.max_abs_err > result.atol


# --------------------------------------------- the derived per-binding floor reaches the record


def test_the_fused_group_records_its_derived_floor_not_the_constant(tmp_path: Path) -> None:
    """`GROUP_ATOL`'s floor is per *binding*, so each shape must record its own threshold.

    `_run_case` compares at `max(atol, case.atol_floor)`; this asserts the record agrees with
    `group_case`'s independently-computed floor for every binding, which is the only way a reader
    of `metrics.difftest` can re-derive the verdict.
    """
    run = fused_run(tmp_path)
    graph, plan, group, task = pieces(run)
    bindings = shape_bindings(task)

    results = run_group(
        stand_in("norm_qkv", faithful),
        "norm_qkv",
        graph,
        plan,
        group,
        task,
        device="cpu",
    )

    assert len(results) == len(bindings) == 3
    floors = [group_case(graph, plan, group, b, device="cpu").atol_floor for b in bindings]
    assert [result.atol for result in results] == [max(ATOL, floor) for floor in floors]
    assert all(result.rtol == RTOL for result in results)
    # Not a constant: all three bindings sit above `ATOL` and all three differ, so a record
    # carrying `2e-2` for any of them would be carrying the wrong number.
    assert all(floor > ATOL for floor in floors)
    assert len(set(floors)) == 3


def test_an_unfused_group_records_the_plain_constant(tmp_path: Path) -> None:
    """`GROUP_ATOL` is keyed by fusion pattern: a `single` `linear` has no E1 term and no floor.

    Recording the threshold is what makes that distinction visible in the artifact. Without it the
    two patterns' passes are indistinguishable even though they were judged differently.
    """
    run = init_run("qkv_proj", tmp_path / "run")
    graph, plan, group, task = pieces(run)

    def linear(x, w):
        return (x.float() @ w.float().T).to(x.dtype)

    results = run_group(
        stand_in("qkv_proj", linear),
        "qkv_proj",
        graph,
        plan,
        group,
        task,
        device="cpu",
    )
    assert results and all(result.atol == ATOL and result.rtol == RTOL for result in results)


def test_a_caller_may_raise_the_tolerance_and_the_record_says_so(tmp_path: Path) -> None:
    """`max(atol, floor)`: an explicit, looser `atol` is recorded as the one that was used."""

    run = fused_run(tmp_path)
    graph, plan, group, task = pieces(run)
    loose = 1.0e3
    results = run_group(
        stand_in("norm_qkv", faithful),
        "norm_qkv",
        graph,
        plan,
        group,
        task,
        device="cpu",
        atol=loose,
    )
    assert all(result.atol == loose for result in results)


# ------------------------------------------------------------------- it reaches the run record


def test_the_recorded_result_is_what_the_run_record_carries(tmp_path: Path) -> None:
    """`harness/check.py` writes `result.__dict__` into `metrics.difftest`, verbatim and as JSON.

    Pinning the serialized form rather than the dataclass is the point: the claim is about what
    `diagnostics/latest.json` contains, and a field that is not JSON-serializable would be dropped
    or crash the report writer rather than be recorded.
    """
    run = fused_run(tmp_path)
    graph, plan, group, task = pieces(run)
    results = run_group(
        stand_in("norm_qkv", faithful),
        "norm_qkv",
        graph,
        plan,
        group,
        task,
        device="cpu",
    )

    recorded = json.loads(json.dumps({"norm_qkv": [result.__dict__ for result in results]}))
    for entry, result in zip(recorded["norm_qkv"], results, strict=True):
        assert entry["atol"] == pytest.approx(result.atol)
        assert entry["rtol"] == pytest.approx(result.rtol)
        assert entry["ok"] is True
        # The whole point: the verdict is re-checkable from the record alone.
        assert entry["max_abs_err"] <= entry["atol"]
