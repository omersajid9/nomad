"""The portability contract: role-tagged tiers, worker-generic placement, honest skips.

Every claim here is the type-level half of "only the DeviceSpec changes between an NVIDIA GPU and
AWS Trainium" (``docs/portability-contract.md``). The legacy CUDA spellings keep working
alongside, because back-compat is what lets the rest of the stack stay unmodified.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from nomad.cost.model import estimate
from nomad.devicespec.spec import DeviceSpec, load_device, load_device_from_path
from nomad.diagnostics import Diagnostic
from nomad.graph.plan import load_plan
from nomad.graph.schema import load_graph
from nomad.harness.check import run_check
from nomad.harness.workspace import init_run
from nomad.pkir.models import PkirDoc, Placement, lowering_view, parse_pkir
from nomad.pkir.static import check_pkir
from nomad.yaml_lines import load_yaml

ROOT = Path(__file__).resolve().parents[2]
DEVICES = ROOT / "src" / "nomad" / "devices"
KERNEL = "kernels/qkv_proj.pkir.yaml"


# --------------------------------------------------------------------------- helpers


def qkv_run(tmp_path: Path) -> Path:
    return init_run("qkv_proj", tmp_path / "run", start="unfused")


def kernel_doc(run: Path) -> dict[str, Any]:
    return yaml.safe_load((run / KERNEL).read_text())


def write_kernel(run: Path, doc: dict[str, Any]) -> None:
    (run / KERNEL).write_text(yaml.safe_dump(doc, sort_keys=False))


def device_yaml(tmp_path: Path, mutate) -> DeviceSpec:
    """Load ``sm86.yaml`` with ``mutate`` applied to the raw mapping."""

    data = yaml.safe_load((DEVICES / "sm86.yaml").read_text())
    mutate(data)
    path = tmp_path / "device.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return load_device_from_path(path)


def drop(data: dict[str, Any], dotted: str) -> None:
    node = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node.pop(parts[-1], None)


def g1(run: Path, doc_data: dict[str, Any], device: DeviceSpec) -> list[Diagnostic]:
    """Run the G1 static checks for one kernel document against an arbitrary DeviceSpec."""

    write_kernel(run, doc_data)
    doc, diags = parse_pkir(run / KERNEL, display=KERNEL)
    assert diags == [], [d.to_dict() for d in diags]
    assert doc is not None
    _, lines = load_yaml(run / KERNEL)
    graph, _ = load_graph(run / "graph.yaml")
    plan, _ = load_plan(run / "plan.yaml")
    return check_pkir(doc, device, plan.groups[0], graph, plan, KERNEL, lines)


def codes(diags: list[Diagnostic]) -> set[str]:
    return {d.code for d in diags}


def portable_doc(run: Path) -> dict[str, Any]:
    """The worked GEMM rewritten with tier *roles* and a device-independent placement."""

    doc = kernel_doc(run)
    for name in ("A", "B", "C"):
        doc["buffers"][name]["tier"] = "scratch"
    doc["buffers"]["acc"]["tier"] = "accumulator"
    doc["placement"] = {
        "default": {
            "workers": 4,
            "specialize": False,
            "worker_tile": {"unit": ["tile.m / 2", "tile.n / 2"]},
        }
    }
    return doc


# --------------------------------------------------------------------------- §2 tiers


def test_tiers_resolve_by_name_and_by_role():
    device = load_device("sm86")
    assert device.tier_name_for("shared") == "shared"
    assert device.tier_name_for("scratch") == "shared"
    assert device.tier_name_for("register") == "register"
    # One physical tier may serve two roles (contract §2).
    assert device.tier_name_for("accumulator") == "register"
    assert device.resolve_tier("scratch") is device.tier("shared")
    assert device.tier_roles("accumulator") == ["register", "accumulator"]


def test_unknown_tier_reference_names_memory_tiers():
    device = load_device("sm86")
    with pytest.raises(KeyError) as exc:
        device.tier_name_for("psum")
    message = str(exc.value)
    assert "memory_tiers" in message and "psum" in message
    assert "shared (roles: scratch)" in message


def test_role_defaults_from_the_legacy_tier_name(tmp_path):
    """A tier with no declared role keeps its v0.1 meaning (contract §2)."""

    device = device_yaml(
        tmp_path,
        lambda data: [
            drop(data["memory_tiers"]["global"], "role"),
            drop(data["memory_tiers"]["shared"], "role"),
            data["memory_tiers"]["register"].pop("roles"),
        ],
    )
    assert device.tier("global").roles == ["global"]
    assert device.tier("shared").roles == ["scratch"]
    assert device.tier("register").roles == ["register"]
    assert device.tier_name_for("scratch") == "shared"


def test_role_and_roles_together_are_rejected(tmp_path):
    with pytest.raises(ValidationError, match="role"):
        device_yaml(tmp_path, lambda data: data["memory_tiers"]["shared"].update(roles=["scratch"]))


# ------------------------------------------------------------------ §3 placement/doc


def test_role_named_tiers_and_default_placement_pass_g1(tmp_path):
    """The headline: a device-independent document is admitted against sm86."""

    run = qkv_run(tmp_path)
    write_kernel(run, portable_doc(run))
    code, report = run_check(run, upto="G1")
    assert code == 0, [d.to_dict() for d in report.bounded()]
    assert report.verdict == "admitted"


def test_legacy_tiers_and_warps_still_pass_g1(tmp_path):
    """Back-compat: the unmodified v0.1 document still passes, unchanged."""

    run = qkv_run(tmp_path)
    doc = kernel_doc(run)
    assert doc["buffers"]["A"]["tier"] == "shared"
    assert doc["buffers"]["acc"]["tier"] == "register"
    assert doc["placement"]["sm86"]["warps"] == 4
    assert doc["placement"]["sm86"]["warp_tile"]["mma"]
    code, report = run_check(run, upto="G1")
    assert code == 0, [d.to_dict() for d in report.bounded()]


def test_placement_aliases_are_readable_both_ways():
    doc, diags = parse_pkir(ROOT / "examples" / "qkv_proj.pkir.yaml")
    assert diags == [] and doc is not None
    place = doc.placement["sm86"]
    assert place.workers == 4 and place.warps == 4
    assert place.worker_tile is not None
    assert place.warp_tile is place.worker_tile
    assert place.warp_tile.mma == place.worker_tile.unit
    # The dict the lowering consumes keeps the CUDA spelling, so `tiled_gemm.py` needs no edit.
    dumped = doc.model_dump(by_alias=True, exclude_none=True)["placement"]["sm86"]
    assert dumped["warps"] == 4
    assert dumped["warp_tile"]["mma"] == ["tile.m / 2", "tile.n / 2"]


def test_lowering_view_retargets_a_device_independent_document(tmp_path):
    """A `default`-placement, role-named document reaches the frozen CUDA template unchanged."""

    from nomad.lowering import lower

    device = load_device("sm86")
    run = qkv_run(tmp_path)
    legacy = PkirDoc.model_validate(kernel_doc(run))
    portable = PkirDoc.model_validate(portable_doc(run))

    view = lowering_view(portable, device.name, device.tier_name_for)
    assert set(view["placement"]) == {"default", "sm86"}
    assert view["placement"]["sm86"]["warps"] == 4
    assert view["buffers"]["A"]["tier"] == "shared"
    assert view["buffers"]["acc"]["tier"] == "register"

    # Byte-identical CUDA source from both spellings: PKIR edits to retarget = 0.
    assert (
        lower(view, device).source
        == lower(lowering_view(legacy, device.name, device.tier_name_for), device).source
    )


def test_mixing_warps_and_workers_is_a_schema_error():
    with pytest.raises(ValidationError, match="not both"):
        Placement.model_validate({"warps": 4, "workers": 4, "warp_tile": {"mma": [32, 32]}})
    with pytest.raises(ValidationError, match="not both"):
        Placement.model_validate(
            {"warps": 4, "warp_tile": {"mma": [32, 32]}, "worker_tile": {"unit": [32, 32]}}
        )


def test_default_placement_is_only_a_fallback(tmp_path):
    """``placement[device]`` wins over ``placement['default']`` (contract §3)."""

    run = qkv_run(tmp_path)
    doc = kernel_doc(run)
    doc["placement"] = {
        "sm86": {"warps": 4, "specialize": False, "warp_tile": {"mma": [32, 32]}},
        "default": {"workers": 999, "worker_tile": {"unit": [32, 32]}},
    }
    parsed = PkirDoc.model_validate(doc)
    assert parsed.placement_key("sm86") == "sm86"
    assert parsed.placement_for("sm86").workers == 4
    assert parsed.placement_key("trn2") == "default"
    assert g1(run, doc, load_device("sm86")) == []


def test_placement_for_an_unknown_device_is_s_placement(tmp_path):
    run = qkv_run(tmp_path)
    doc = kernel_doc(run)
    doc["placement"] = {"a40": doc["placement"]["sm86"]}
    diags = g1(run, doc, load_device("sm86"))
    assert "S-PLACEMENT" in codes(diags)
    message = next(d.message for d in diags if d.code == "S-PLACEMENT")
    assert "sm86" in message and "default" in message and "a40" in message


def test_three_extent_worker_tile_is_accepted(tmp_path):
    run = qkv_run(tmp_path)
    doc = portable_doc(run)
    doc["placement"]["default"]["worker_tile"]["unit"] = ["tile.m / 2", "tile.n / 2", "tile.k / 2"]
    assert g1(run, doc, load_device("sm86")) == []


def test_worker_tile_off_the_matmul_shape_is_rejected(tmp_path):
    run = qkv_run(tmp_path)
    doc = portable_doc(run)
    doc["placement"]["default"]["worker_tile"]["unit"] = ["tile.m / 2", "tile.n / 8"]
    diags = g1(run, doc, load_device("sm86"))
    assert "S-PLACEMENT" in codes(diags)
    assert any("capabilities.matmul.shapes" in d.message for d in diags)


# --------------------------------------------------------- §4 optional CUDA fields


def test_devicespec_without_any_cuda_field_loads(tmp_path):
    """No ``tensor_core_mma``, no ``threads_per_warp``, no ``sync.barrier_scope``."""

    device = device_yaml(
        tmp_path,
        lambda data: [
            drop(data, "capabilities.tensor_core_mma"),
            drop(data, "runtime.threads_per_warp"),
            drop(data, "sync.barrier_scope"),
        ],
    )
    assert device.capabilities.matmul is None
    assert device.capabilities.tensor_core_mma is None
    assert device.runtime.worker_lanes is None
    assert device.runtime.threads_per_warp is None
    assert device.sync.barrier_scope is None
    assert device.sync.primitives == ["barrier"]


def test_runtime_legacy_and_portable_spellings_agree(tmp_path):
    legacy = load_device("sm86")
    portable = device_yaml(
        tmp_path,
        lambda data: data.update(
            runtime={
                "workers_per_block_max": 32,
                "worker_lanes": 32,
                "lanes_per_block_max": 1024,
                "workers_per_unit_max": 48,
                "parallel_units": 84,
            }
        ),
    )
    for field in (
        "workers_per_block_max",
        "worker_lanes",
        "lanes_per_block_max",
        "workers_per_unit_max",
        "parallel_units",
    ):
        assert getattr(legacy.runtime, field) == getattr(portable.runtime, field)
    assert legacy.runtime.threads_per_warp == 32
    assert legacy.runtime.sm_count == 84


def test_backend_is_inferred_from_arch(tmp_path):
    assert load_device("sm86").backend == "cuda"
    trn = device_yaml(tmp_path, lambda data: data.update(name="trn2", arch="trn2", backend=None))
    assert trn.backend == "nki"
    unknown = device_yaml(
        tmp_path, lambda data: data.update(name="mystery", arch="xyz9", backend=None)
    )
    assert unknown.backend is None


def test_devicespec_round_trips_through_its_own_dump(tmp_path):
    """``harness/workspace`` writes ``devicespec.yaml`` from a dump; it must reload."""

    device = load_device("sm86")
    path = tmp_path / "devicespec.yaml"
    path.write_text(yaml.safe_dump(device.model_dump(by_alias=True), sort_keys=False))
    assert load_device_from_path(path) == device


# ------------------------------------------------------------- §5/§7 capability gates


def test_matmul_without_a_matmul_capability_is_rejected(tmp_path):
    run = qkv_run(tmp_path)
    device = device_yaml(tmp_path, lambda data: drop(data, "capabilities.tensor_core_mma"))
    diags = g1(run, kernel_doc(run), device)
    assert "S-CAPABILITY" in codes(diags)
    assert any("capabilities.matmul" in d.message for d in diags)
    assert any(d.pointer.endswith("/matmul") for d in diags)


def test_elementwise_exp_without_transcendental_is_rejected(tmp_path):
    run = qkv_run(tmp_path)
    doc = portable_doc(run)
    doc["roles"]["vec"] = {"kind": "vector"}
    doc["body"].insert(1, {"elementwise": {"role": "vec", "src": "acc", "dst": "acc", "op": "exp"}})
    assert g1(run, doc, load_device("sm86")) == []

    device = device_yaml(tmp_path, lambda data: drop(data, "capabilities.transcendental"))
    diags = g1(run, doc, device)
    assert "S-CAPABILITY" in codes(diags)
    assert any("capabilities.transcendental" in d.message for d in diags)


def test_reduce_without_a_reduce_capability_is_rejected(tmp_path):
    run = qkv_run(tmp_path)
    doc = portable_doc(run)
    doc["roles"]["vec"] = {"kind": "vector"}
    doc["buffers"]["rowsum"] = {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"}
    doc["body"].insert(
        1,
        {"reduce": {"role": "vec", "src": "acc", "dst": "rowsum", "op": "add", "axis": "row"}},
    )
    assert g1(run, doc, load_device("sm86")) == []

    device = device_yaml(tmp_path, lambda data: drop(data, "capabilities.reduce"))
    diags = g1(run, doc, device)
    assert "S-CAPABILITY" in codes(diags)
    assert any("capabilities.reduce" in d.message for d in diags)


def test_cast_without_a_convert_capability_is_rejected(tmp_path):
    run = qkv_run(tmp_path)
    device = device_yaml(tmp_path, lambda data: drop(data, "capabilities.convert"))
    diags = g1(run, kernel_doc(run), device)
    assert any("capabilities.convert" in d.message for d in diags)


def test_absent_runtime_limits_skip_their_checks(tmp_path):
    """§7: a device that declares no worker limits is not checked against CUDA defaults."""

    device = device_yaml(
        tmp_path,
        lambda data: data.update(
            runtime={}, memory_tiers=data["memory_tiers"], capabilities=data["capabilities"]
        ),
    )
    run = qkv_run(tmp_path)
    doc = kernel_doc(run)
    doc["placement"]["sm86"]["warps"] = 4096  # no ceiling is declared, so nothing to exceed
    assert g1(run, doc, device) == []


def test_capacity_names_the_resolved_tier(tmp_path):
    run = qkv_run(tmp_path)
    doc = portable_doc(run)
    doc["buffers"]["A"]["stages"] = 10
    doc["buffers"]["B"]["stages"] = 10
    diags = g1(run, doc, load_device("sm86"))
    capacity = [d for d in diags if d.code == "S-CAPACITY"]
    assert capacity, [d.to_dict() for d in diags]
    # The role was `scratch`; the diagnostic names the physical tier it resolved to.
    assert "shared footprint" in capacity[0].message
    assert "memory_tiers.shared.max_per_block_bytes" in capacity[0].message
    assert capacity[0].where == {"tier": "shared", "bytes": 119808, "limit": 101376}


def test_accumulator_role_is_checked_against_accumulate_in(tmp_path):
    run = qkv_run(tmp_path)
    doc = portable_doc(run)
    doc["buffers"]["acc"]["tier"] = "scratch"  # a scratch tier carries no `register` role
    diags = g1(run, doc, load_device("sm86"))
    assert "S-CAPABILITY" in codes(diags)
    assert any("accumulate_in" in d.message for d in diags)


def test_unresolvable_tier_is_a_capability_error(tmp_path):
    run = qkv_run(tmp_path)
    doc = kernel_doc(run)
    doc["buffers"]["A"]["tier"] = "psum"
    diags = g1(run, doc, load_device("sm86"))
    assert "S-CAPABILITY" in codes(diags)
    assert any(d.pointer == "/buffers/A/tier" for d in diags)


def test_occupancy_is_null_without_declared_inputs(tmp_path):
    """§7: no occupancy input declared means ``null``, never a guessed number."""

    run = qkv_run(tmp_path)
    doc = kernel_doc(run)
    for buffer in doc["buffers"].values():
        buffer["tier"] = "global"
    write_kernel(run, doc)
    spec = yaml.safe_load((run / "devicespec.yaml").read_text())
    spec["runtime"] = {}
    spec["memory_tiers"] = {"dram": spec["memory_tiers"]["global"]}
    (run / "devicespec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))

    group = estimate(run, "qkv_proj")["groups"][0]
    assert group["status"] == "ok"
    assert group["occupancy_hint"] is None
    assert group["shared_bytes"] == 0 and group["register_bytes"] == 0
    assert group["tier_bytes"] == {"dram": 54272}


def test_occupancy_for_sm86_is_unchanged(tmp_path):
    run = qkv_run(tmp_path)
    group = estimate(run, "qkv_proj")["groups"][0]
    assert group["shared_bytes"] == 37888
    assert group["register_bytes"] == 16384
    assert group["occupancy_hint"] == 2
    assert group["tier_bytes"] == {"shared": 37888, "register": 16384}


def test_cost_resolves_a_default_placement(tmp_path):
    run = qkv_run(tmp_path)
    write_kernel(run, portable_doc(run))
    group = estimate(run, "qkv_proj")["groups"][0]
    assert group["occupancy_hint"] == 2


# ------------------------------------------------------------------ §9 v0.2 constructs


def v2_doc(run: Path) -> dict[str, Any]:
    """A portable document exercising every v0.2 construct."""

    doc = portable_doc(run)
    doc["roles"]["vec"] = {"kind": "vector"}
    doc["buffers"]["rowsum"] = {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"}
    doc["buffers"]["scale"] = {"tier": "scratch", "shape": ["tile.m", "tile.n"], "dtype": "f32"}
    doc["buffers"]["accT"] = {"tier": "scratch", "shape": ["tile.n", "tile.m"], "dtype": "f32"}
    doc["body"][1:1] = [
        {"reduce": {"role": "vec", "src": "acc", "dst": "rowsum", "op": "add", "axis": "row"}},
        {"elementwise": {"role": "vec", "src": "rowsum", "dst": "rowsum", "op": "rsqrt"}},
        {"broadcast": {"role": "vec", "src": "rowsum", "dst": "scale", "axis": "row"}},
        {
            "elementwise": {
                "role": "vec",
                "src": "acc",
                "dst": "acc",
                "op": "mul",
                "operand": "scale",
            }
        },
        {
            "layout": {
                "role": "vec",
                "src": "acc",
                "dst": "accT",
                "kind": "transpose",
                "perm": [1, 0],
            }
        },
    ]
    return doc


def test_v02_constructs_parse_and_pass_g1(tmp_path):
    run = qkv_run(tmp_path)
    doc = v2_doc(run)
    assert g1(run, doc, load_device("sm86")) == []
    parsed = PkirDoc.model_validate(doc)
    kinds = [type(step).__name__ for step in parsed.body]
    assert kinds[:6] == [
        "FillStep",
        "ReduceStep",
        "ElementwiseStep",
        "BroadcastStep",
        "ElementwiseStep",
        "LayoutStep",
    ]


def test_rank_one_buffers_are_accounted_for(tmp_path):
    run = qkv_run(tmp_path)
    doc = v2_doc(run)
    write_kernel(run, doc)
    group = estimate(run, "qkv_proj")["groups"][0]
    # rowsum 64*4 B + scale 64*64*4 B + accT 64*64*4 B on top of the GEMM's 37,888 B.
    assert group["tier_bytes"]["shared"] == 37888 + 256 + 16384 + 16384


@pytest.mark.parametrize(
    "step,match",
    [
        (
            {
                "elementwise": {
                    "role": "vec",
                    "src": "acc",
                    "dst": "acc",
                    "op": "exp",
                    "operand": 2.0,
                }
            },
            "takes no 'operand'",
        ),
        (
            {"elementwise": {"role": "vec", "src": "acc", "dst": "acc", "op": "mul"}},
            "requires an 'operand'",
        ),
        (
            {"layout": {"role": "vec", "src": "acc", "dst": "acc", "kind": "transpose"}},
            "requires 'perm'",
        ),
        (
            {"layout": {"role": "vec", "src": "acc", "dst": "acc", "kind": "split", "axis": 0}},
            "requires 'parts'",
        ),
    ],
)
def test_v02_schema_errors_are_p_schema(tmp_path, step, match):
    run = qkv_run(tmp_path)
    doc = v2_doc(run)
    doc["body"].insert(1, step)
    write_kernel(run, doc)
    parsed, diags = parse_pkir(run / KERNEL, display=KERNEL)
    assert parsed is None
    assert {d.code for d in diags} == {"P-SCHEMA"}
    assert any(match in d.message for d in diags), [d.message for d in diags]


def test_layout_must_conserve_elements(tmp_path):
    run = qkv_run(tmp_path)
    doc = v2_doc(run)
    doc["buffers"]["half"] = {"tier": "scratch", "shape": ["tile.m", 3], "dtype": "f32"}
    doc["body"].insert(
        1,
        {
            "layout": {
                "role": "vec",
                "src": "acc",
                "dst": "half",
                "kind": "split",
                "parts": 3,
                "axis": 1,
            }
        },
    )
    diags = g1(run, doc, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    assert any("conserve elements" in d.message for d in diags)


def test_transpose_perm_must_be_a_permutation(tmp_path):
    run = qkv_run(tmp_path)
    doc = v2_doc(run)
    doc["body"][5]["layout"]["perm"] = [1, 1]
    diags = g1(run, doc, load_device("sm86"))
    assert any("not a permutation" in d.message for d in diags)


def test_reduce_destination_must_be_a_vector(tmp_path):
    run = qkv_run(tmp_path)
    doc = v2_doc(run)
    doc["body"][1]["reduce"]["dst"] = "scale"
    diags = g1(run, doc, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    assert any("rank-1" in d.message for d in diags)


def test_unknown_role_in_a_v02_step_is_reported(tmp_path):
    run = qkv_run(tmp_path)
    doc = v2_doc(run)
    doc["body"][1]["reduce"]["role"] = "nope"
    diags = g1(run, doc, load_device("sm86"))
    assert any("unknown role 'nope'" in d.message for d in diags)


# ------------------------------------------- realization strategy is not an admission gate
#
# `pkir-spec` §10 defines `copy_engines.zero_fill_on_guard_false` as "whether `pad: zero` is *the
# engine's own behavior*", and §8 obliges every lowering to realize a capability the target lacks
# anyway. Both flags are therefore realization-strategy facts, and a backend that cannot realize
# one says so at G3 with `L-TEMPLATE` -- never at G1.


@pytest.mark.parametrize("flag", ["zero_fill_on_guard_false", "async"])
def test_a_copy_engine_gap_is_not_a_g1_rejection(tmp_path, flag):
    """§8: `pad: zero` stays a zero fill and `async: true` degrades to a synchronous copy."""

    run = qkv_run(tmp_path)
    device = device_yaml(tmp_path, lambda data: data["copy_engines"].update({flag: False}))
    assert device.copy_engines.model_dump(by_alias=True)[flag] is False
    doc = kernel_doc(run)
    assert doc["body"][1]["for"]["body"][0]["copy"]["pad"] == "zero"
    assert doc["body"][1]["for"]["body"][0]["copy"]["async"] is True
    assert g1(run, doc, device) == []


@pytest.mark.skipif(
    not (DEVICES / "trn2.yaml").is_file(),
    reason="devices/trn2.yaml is the TRN2 track's deliverable",
)
def test_one_document_passes_g1_on_both_devices(tmp_path):
    """The headline: files changed to retarget = 1 (`devicespec.yaml`), PKIR edits = 0."""

    run = qkv_run(tmp_path)
    doc = portable_doc(run)
    # A worker tile both devices' matmul shapes divide: sm86 [16,16,16], trn2 [32,1,32].
    doc["placement"]["default"] = {
        "workers": 1,
        "specialize": False,
        "worker_tile": {"unit": ["tile.m", "tile.n"]},
    }
    write_kernel(run, doc)
    for name in ("sm86", "trn2"):
        diags = g1(run, doc, load_device(name))
        assert diags == [], [d.to_dict() for d in diags]


@pytest.mark.skipif(
    not (DEVICES / "trn2.yaml").is_file(),
    reason="devices/trn2.yaml is the TRN2 track's deliverable",
)
def test_a_legacy_document_genuinely_does_not_retarget(tmp_path):
    """The negative control: without the portable spelling, retargeting is not free."""

    run = qkv_run(tmp_path)
    diags = g1(run, kernel_doc(run), load_device("trn2"))
    assert {d.code for d in diags} >= {"S-CAPABILITY", "S-PLACEMENT", "S-CAPACITY"}
    assert any(d.pointer == "/buffers/A/tier" and "sbuf" in d.message for d in diags)


# ------------------------------------------------- copy src/dst extent conformance (§9.4)
#
# Nothing before G3 compared a copy's source rectangle to its destination, so a 64-wide read into
# a 32-wide stage was caught only by a template string comparison. `mutants/manifest.yaml`
# predicts G1 `S-SLICE` for exactly that (`m10-oob-tile`), and §9.4 already assigns the analogous
# `layout` disagreement to `S-SLICE`, so one rule now covers copy, elementwise and layout.

A_OPERAND = "kt*tile.k : kt*tile.k + tile.k]"


def test_the_canonical_region_has_conforming_copies(tmp_path):
    """The legal staged case: `A[kt]`'s stage shape genuinely matches the moved rectangle."""

    run = qkv_run(tmp_path)
    # Every agent run starts from this scaffold, so it must stay clean.
    assert g1(run, kernel_doc(run), load_device("sm86")) == []
    doc, diags = parse_pkir(ROOT / "examples" / "qkv_proj.pkir.yaml")
    assert diags == [] and doc is not None


def test_a_copy_overrunning_its_stage_is_caught_at_g1(tmp_path):
    """`m10-oob-tile`: the A-operand read widens to 2*tile.k; the stage stays tile.k wide."""

    run = qkv_run(tmp_path)
    text = (run / KERNEL).read_text()
    assert A_OPERAND in text
    (run / KERNEL).write_text(text.replace(A_OPERAND, "kt*tile.k : kt*tile.k + 2*tile.k]", 1))
    code, report = run_check(run, upto="G1")
    assert code == 1
    slices = [d for d in report.bounded() if d.code == "S-SLICE"]
    assert slices, [d.to_dict() for d in report.bounded()]
    # Located at the larger side: the source is what cannot be satisfied.
    assert slices[0].pointer == "/body/1/for/body/0/copy/src"
    assert slices[0].where == {"src": [64, 64], "dst": [64, 32], "axis": 1}


def test_a_stage_wider_than_its_read_is_located_at_the_destination(tmp_path):
    run = qkv_run(tmp_path)
    doc = kernel_doc(run)
    doc["body"][1]["for"]["body"][0]["copy"]["src"] = (
        "x[bm*tile.m : bm*tile.m + tile.m, kt*tile.k : kt*tile.k + tile.k / 2]"
    )
    diags = g1(run, doc, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    offender = next(d for d in diags if d.code == "S-SLICE")
    assert offender.pointer == "/body/1/for/body/0/copy/dst"
    assert offender.where == {"src": [64, 16], "dst": [64, 32], "axis": 1}


@pytest.mark.parametrize("relaxation", ["pad", "mask"])
def test_pad_and_mask_do_not_excuse_a_size_mismatch(tmp_path, relaxation):
    """They change which *values* move, never the size of the rectangle."""

    run = qkv_run(tmp_path)
    doc = kernel_doc(run)
    copy_body = doc["body"][1]["for"]["body"][0]["copy"]
    copy_body["src"] = "x[bm*tile.m : bm*tile.m + tile.m, kt*tile.k : kt*tile.k + 2*tile.k]"
    copy_body.pop("pad", None)
    copy_body[relaxation] = "zero" if relaxation == "pad" else True
    diags = g1(run, doc, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    assert any("disagree on axis 1" in d.message for d in diags)


def test_a_width_that_varies_with_the_loop_index_is_skipped(tmp_path):
    """§7: a span that is not invariant is unknown, so the check is skipped, not guessed."""

    run = qkv_run(tmp_path)
    doc = kernel_doc(run)
    doc["body"][1]["for"]["body"][0]["copy"]["src"] = (
        "x[bm*tile.m : bm*tile.m + tile.m, 0 : kt*tile.k]"
    )
    diags = g1(run, doc, load_device("sm86"))
    assert "S-SLICE" not in codes(diags), [d.to_dict() for d in diags]


def test_elementwise_and_layout_share_the_rule(tmp_path):
    run = qkv_run(tmp_path)
    doc = v2_doc(run)
    doc["body"][4]["elementwise"]["dst"] = "rowsum"  # [64, 64] -> [64]
    diags = g1(run, doc, load_device("sm86"))
    assert "S-SLICE" in codes(diags)
    assert any("does not conserve elements" in d.message for d in diags)


def test_deferred_constructs_are_not_in_the_schema(tmp_path):
    """§9.6: online-softmax state and masks must not sneak into v0.2."""

    run = qkv_run(tmp_path)
    doc = copy.deepcopy(kernel_doc(run))
    doc["body"].insert(1, {"softmax_state": {"role": "mma", "dst": "acc"}})
    write_kernel(run, doc)
    parsed, diags = parse_pkir(run / KERNEL, display=KERNEL)
    assert parsed is None and diags
