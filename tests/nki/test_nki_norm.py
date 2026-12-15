"""G1/G3/G4 on Trainium2 for the PKIR v0.2 regions: RMSNorm, softmax, and `layout` transposes.

Needs the Neuron environment:

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp NEURON_LOGICAL_NC_CONFIG=1 NKI_LNC1_SHARED_HBM=0
    .conda/nomad-nki/bin/python -m pytest -m nki tests/nki -q

What is checked, and with what authority:

* **G1** is the real static checker (`nomad.pkir.static.check_pkir`) run against `devices/trn2.yaml`
  with a minimal one-op graph, so the capability gating (`capabilities.reduce`,
  `capabilities.transcendental`) is exercised, not assumed.
* **G4 numerics** come from `nki.simulate`, which interprets the traced kernel on the CPU. Every
  shape list below includes ragged cases, because that is where a pad/mask bug shows up: a tile
  whose rows or columns run past the tensor must never contribute to a reduction.
* **G3 compilation** is a real `neuronx-cc` invocation producing a real `.neff`. For the column
  softmax this is the only check with any authority over the `nc_transpose` realization, since the
  simulator will happily transpose shapes and dtypes the Tensor Engine would refuse.
* **Nothing here ran on silicon.** `nki.runtime` cannot bind this machine's `libnrt`, so no test
  claims a device measurement; `meta["execution"]` stays `cpu-simulator`.
* **The transcendental accuracy bound is NOT measured** and the tests say so rather than pretending:
  `nki.simulate` evaluates `exp`/`rsqrt` in numpy, so its error is ~0 and tells us nothing about the
  Scalar Engine's lookup tables.

`nki` is imported inside the tests, not at module scope, so a CPU checkout collects and deselects
this file instead of erroring.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from nomad.devicespec.spec import DeviceSpec, load_device
from nomad.diagnostics import Diagnostic
from nomad.graph.plan import PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.lowering import lower
from nomad.lowering.common import LoweringError
from nomad.lowering.nki import find_neuronx_cc, template_for
from nomad.lowering.nki import lower as lower_nki
from nomad.pkir.models import parse_pkir
from nomad.pkir.static import check_pkir
from nomad.yaml_lines import load_yaml

pytestmark = pytest.mark.nki

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"

#: Every v0.2 region this track lowers, and the template that covers it.
REGIONS = {
    "rmsnorm": "rmsnorm",
    "rmsnorm_ragged": "rmsnorm",
    "softmax": "softmax",
    "softmax_col": "softmax",
    "softmax_transposed": "softmax",
}

#: RMSNorm shapes: tile multiples, then ragged partition counts. `K` is pinned by each document's
#: `assume`, so the ragged free axis lives in `rmsnorm_ragged` (K = 200 over tile.k = 96).
RMSNORM_SHAPES = {
    "rmsnorm": [(128, 256), (256, 256), (64, 256), (300, 256), (1, 256), (127, 256)],
    "rmsnorm_ragged": [(64, 200), (128, 200), (100, 200), (1, 200), (63, 200), (129, 200)],
}

#: Softmax shapes. The reduced axis must fit one tile (`assume`); the other is free to be ragged.
ROW_SOFTMAX_SHAPES = [(128, 128), (64, 128), (128, 100), (17, 33), (1, 1), (300, 128)]
COLUMN_SOFTMAX_SHAPES = [(128, 128), (128, 64), (100, 128), (33, 17), (1, 1), (128, 300)]

#: The f16 store rounds once, so a result lands within an f16 ulp of the fp32 reference. `atol`
#: covers the near-zero entries, where that ulp is larger than any sensible relative bound.
RMSNORM_TOLERANCE = {"atol": 2e-3, "rtol": 2e-3}
SOFTMAX_TOLERANCE = {"atol": 1e-3, "rtol": 1e-3}

EPS = 1.0e-6


@pytest.fixture(scope="module")
def trn2() -> DeviceSpec:
    return load_device("trn2")


def _doc(name: str) -> dict[str, Any]:
    return yaml.safe_load((EXAMPLES / f"{name}.pkir.yaml").read_text(encoding="utf-8"))


def _kernel(name: str, device: DeviceSpec):
    return lower_nki(_doc(name), device)


def _without(device: DeviceSpec, **capabilities: Any) -> DeviceSpec:
    """A copy of the real trn2 spec with capabilities removed -- never with any invented."""
    copied = device.model_copy(deep=True)
    for key, value in capabilities.items():
        setattr(copied.capabilities, key, value)
    return copied


def _g1(name: str, device: DeviceSpec) -> list[Diagnostic]:
    """The real G1 checks for one example document, with a minimal single-op graph around it."""
    path = EXAMPLES / f"{name}.pkir.yaml"
    doc, diags = parse_pkir(path)
    assert diags == [], [d.to_dict() for d in diags]
    assert doc is not None
    _, lines = load_yaml(path)
    inputs = [n for n, tensor in doc.tensors.items() if not tensor.out]
    outputs = [n for n, tensor in doc.tensors.items() if tensor.out]
    graph = GraphDoc.model_validate(
        {
            "graph": "one_region",
            "params": doc.params,
            "tensors": {
                n: {"shape": list(t.shape), "dtype": t.dtype, "out": t.out}
                for n, t in doc.tensors.items()
            },
            "ops": [{"id": doc.kernel, "kind": doc.kernel, "in": inputs, "out": outputs}],
        }
    )
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "one_region",
            "groups": [
                {"id": doc.kernel, "pattern": doc.kernel, "ops": [doc.kernel], "pkir": path.name}
            ],
        }
    )
    return check_pkir(doc, device, plan.groups[0], graph, plan, path.name, lines)


def _rmsnorm_reference(x: np.ndarray) -> np.ndarray:
    wide = x.astype(np.float32)
    return wide * (1.0 / np.sqrt((wide**2).mean(axis=1, keepdims=True) + EPS))


def _softmax_reference(x: np.ndarray, axis: int) -> np.ndarray:
    wide = x.astype(np.float32)
    weights = np.exp(wide - wide.max(axis=axis, keepdims=True))
    return weights / weights.sum(axis=axis, keepdims=True)


# ------------------------------------------------------------------ the regions lower at all


@pytest.mark.parametrize(("name", "template"), sorted(REGIONS.items()))
def test_each_example_region_routes_to_its_template(
    trn2: DeviceSpec, name: str, template: str
) -> None:
    """Routing is by the constructs the body declares, so adding a region edits no dispatch code."""
    doc = _doc(name)
    assert template_for(doc) == template
    kernel = lower(doc, trn2)  # through the backend dispatcher, as the harness calls it
    assert kernel.function == doc["kernel"]
    assert kernel.suffix == ".py"
    assert kernel.meta["template"] == template
    assert kernel.meta["backend"] == "nki"
    assert kernel.meta["device"] == "trn2"
    assert kernel.meta["execution"] == "cpu-simulator"


@pytest.mark.parametrize("name", sorted(REGIONS))
def test_generated_source_is_valid_python_and_builds(trn2: DeviceSpec, name: str) -> None:
    kernel = _kernel(name, trn2)
    compile(kernel.source, "<generated>", "exec")
    assert callable(kernel.build())


@pytest.mark.parametrize("name", sorted(REGIONS))
def test_each_example_region_passes_g1_on_trn2(trn2: DeviceSpec, name: str) -> None:
    """The capability gates are real: `reduce`, `transcendental` and the tier roles all resolve."""
    assert _g1(name, trn2) == []


def test_the_ragged_rmsnorm_document_passes_g1_on_both_devices() -> None:
    """One document, two devices, zero PKIR edits -- the E3 claim at the construct level.

    Only `rmsnorm_ragged` is small enough to clear sm86's 100 KB shared-memory ceiling; the
    128-wide documents are rejected there with `S-CAPACITY`, which is the *right* answer and is
    checked below. Passing G1 is not a lowering: the CUDA backend has no standalone RMSNorm
    template, so sm86 would report `L-TEMPLATE` at G3. The portable part is the region, not yet the
    code generator.
    """
    assert _g1("rmsnorm_ragged", load_device("sm86")) == []
    assert _g1("rmsnorm_ragged", load_device("trn2")) == []


def test_a_tile_too_large_for_a_devices_scratch_is_s_capacity_not_a_silent_pass() -> None:
    diags = _g1("softmax", load_device("sm86"))
    assert [d.code for d in diags] == ["S-CAPACITY"]
    assert "shared" in diags[0].message


# ------------------------------------------------------------------ what `meta` admits


def test_rmsnorm_meta_records_the_realization_and_its_footprint(trn2: DeviceSpec) -> None:
    kernel = _kernel("rmsnorm", trn2)
    meta = kernel.meta
    assert meta["tile"] == [128, 1, 128]
    assert meta["stages"] == 2
    assert set(meta["tiers"].values()) == {"sbuf"}
    # Footprint is computed, not guessed: 2 staged f16 tiles, three f32 tiles, three f32 vectors.
    expected = 2 * (128 * 128 * 2) + 3 * (128 * 128 * 4) + 3 * (128 * 4)
    assert meta["bytes"] == {"sbuf": expected}
    assert meta["passes"] == 2 and meta["online_state"] is False
    assert meta["mean_divisor"] == 256.0 and meta["eps"] == 1.0e-6
    assert meta["mask"] is True and meta["pad_zero"] == [True, True]
    assert meta["stride_reproduced"] is False
    assert meta["rank1_orientation"] == {
        "sqt": "partition_vector",
        "sq": "partition_vector",
        "inv": "partition_vector",
    }


def test_the_transcendental_bound_is_carried_and_marked_unverified(trn2: DeviceSpec) -> None:
    """The bound is `devices/trn2.yaml`'s declared 1e-3, and it is NOT measured here.

    `nki.simulate` evaluates `exp`/`rsqrt` in numpy, so a simulator agreement of 1e-7 would say
    nothing about the Scalar Engine. Recording the bound as unverified is the whole point of the
    DeviceSpec honesty rule (contract §7).
    """
    for name, op in (("rmsnorm", "rsqrt"), ("softmax", "exp")):
        meta = _kernel(name, trn2).meta
        assert meta["transcendental_ops"] == [op]
        assert meta["transcendental_max_rel_error"] == 1.0e-3
        assert meta["transcendental_bound_verified"] is False
        assert "numpy" in meta["transcendental_bound_note"]


def test_div_is_realized_without_a_divide_instruction(trn2: DeviceSpec) -> None:
    """No Trainium engine divides floats, so `op: div` is a reciprocal plus a multiply.

    Both spellings are recorded: RMSNorm divides by a literal (folded at trace time) and softmax by
    a tile (`nl.reciprocal`). A reader of `lowered/GROUP.json` can see that an extra approximation
    was introduced, which is not visible from the PKIR alone.
    """
    norm = _kernel("rmsnorm", trn2)
    assert norm.meta["div_realization"] == {
        "/body/2/elementwise": "multiply by the trace-time reciprocal 1/256.0"
    }
    assert "0.00390625" in norm.source  # 1/256 exactly, folded while matching
    soft = _kernel("softmax", trn2)
    assert soft.meta["div_realization"] == {
        "/body/7/elementwise": "nl.reciprocal(sb) then multiply"
    }
    assert "nl.reciprocal(" in soft.source
    for kernel in (norm, soft):
        assert "nl.divide" not in kernel.source


def test_a_column_reduction_reports_the_tiles_its_transpose_needs(trn2: DeviceSpec) -> None:
    """`tile_col` is a transpose on trn2, and the PSUM it costs is reported, not hidden.

    `devices/trn2.yaml` declares `scopes: [tile_col]` as *realizable*, not as a single instruction.
    The realization needs three tiles per column reduction that the PKIR never mentions; they are
    matched, costed against the tier ceiling, and listed in `meta`.
    """
    meta = _kernel("softmax_col", trn2).meta
    scratch = meta["realization_scratch"]
    assert [s["name"] for s in scratch] == ["_ct0", "_cv0", "_cb0", "_ct3", "_cv3", "_cb3", "_rcp6"]
    transposes = [s for s in scratch if s["name"].startswith("_ct")]
    assert [s["tier"] for s in transposes] == ["psum", "psum"]
    # The first transposes the f16 logit tile, the second the f32 exponentials: on NeuronCore-v3 an
    # `nc_transpose` destination must carry the source's dtype.
    assert [s["dtype"] for s in transposes] == ["f16", "f32"]
    assert [s["shape"] for s in transposes] == [[128, 128], [128, 128]]
    assert meta["bytes"]["psum"] == 128 * 128 * 2 + 128 * 128 * 4 + 2 * 128 * 4
    assert meta["softmax_axis"] == "col" and meta["reduced_axis"] == "M"
    assert meta["explicit_transpose"] is False
    assert _kernel("softmax_transposed", trn2).meta["explicit_transpose"] is True


# ------------------------------------------------------------------ G4: the numbers


@pytest.mark.parametrize("name", sorted(RMSNORM_SHAPES))
def test_rmsnorm_simulate_matches_numpy(trn2: DeviceSpec, name: str) -> None:
    """G4: `y = x * rsqrt(mean(x^2) + eps)` with an fp32 statistic, including ragged edges."""
    kernel = _kernel(name, trn2)
    for rows, cols in RMSNORM_SHAPES[name]:
        rng = np.random.default_rng(0xA11CE + rows * 1000 + cols)
        x = rng.standard_normal((rows, cols)).astype(np.float16)
        got = kernel.simulate(x)
        assert got.shape == (rows, cols)
        assert got.dtype == np.float16
        np.testing.assert_allclose(
            got.astype(np.float32), _rmsnorm_reference(x), **RMSNORM_TOLERANCE
        )


def test_softmax_simulate_matches_numpy(trn2: DeviceSpec) -> None:
    """G4: a row softmax, including a tile whose rows and columns both run past the tensor."""
    kernel = _kernel("softmax", trn2)
    for rows, cols in ROW_SOFTMAX_SHAPES:
        rng = np.random.default_rng(0xBEE + rows * 1000 + cols)
        logits = (rng.standard_normal((rows, cols)) * 4.0).astype(np.float16)
        got = np.asarray(kernel.simulate(logits)).astype(np.float32)
        assert got.shape == (rows, cols)
        np.testing.assert_allclose(got, _softmax_reference(logits, 1), **SOFTMAX_TOLERANCE)
        np.testing.assert_allclose(got.sum(axis=1), np.ones(rows), atol=1e-3)


@pytest.mark.parametrize("name", ["softmax_col", "softmax_transposed"])
def test_column_softmax_simulate_matches_numpy(trn2: DeviceSpec, name: str) -> None:
    """G4: the same softmax down the partition axis, which is where the transpose is exercised."""
    kernel = _kernel(name, trn2)
    for rows, cols in COLUMN_SOFTMAX_SHAPES:
        rng = np.random.default_rng(0xC01 + rows * 1000 + cols)
        logits = (rng.standard_normal((rows, cols)) * 4.0).astype(np.float16)
        got = np.asarray(kernel.simulate(logits)).astype(np.float32)
        assert got.shape == (rows, cols)
        np.testing.assert_allclose(got, _softmax_reference(logits, 0), **SOFTMAX_TOLERANCE)
        np.testing.assert_allclose(got.sum(axis=0), np.ones(cols), atol=1e-3)


def test_the_two_column_softmax_spellings_agree_bit_for_bit(trn2: DeviceSpec) -> None:
    """`axis: col` and an explicit `layout: transpose` pair must be the same mathematics.

    This is the evidence that the implicit `tile_col` realization really is the transpose it
    documents: one document asks the lowering for a column reduction, the other writes the
    transposes into the IR, and the two agree exactly rather than approximately.
    """
    implicit = _kernel("softmax_col", trn2)
    explicit = _kernel("softmax_transposed", trn2)
    for rows, cols in COLUMN_SOFTMAX_SHAPES:
        rng = np.random.default_rng(0xD0E + rows * 1000 + cols)
        logits = (rng.standard_normal((rows, cols)) * 4.0).astype(np.float16)
        np.testing.assert_array_equal(
            np.asarray(implicit.simulate(logits)), np.asarray(explicit.simulate(logits))
        )


def test_an_assume_violation_is_reported_not_computed(trn2: DeviceSpec) -> None:
    """pkir-spec §8: `assume: ["K == 256"]` is a trace-time check, not a wrong mean."""
    kernel = _kernel("rmsnorm", trn2)
    with pytest.raises(LoweringError) as info:
        kernel.simulate(np.zeros((8, 128), dtype=np.float16))
    assert info.value.code == "L-RESOURCE"
    assert "K == 256" in info.value.message


# ------------------------------------------------------------------ what the lowering refuses


def test_a_mean_divisor_the_assume_does_not_pin_is_refused(trn2: DeviceSpec) -> None:
    """The literal divisor is only sound while `assume` fixes the normalized axis to it."""
    doc = _doc("rmsnorm")
    doc["assume"] = ["K % 8 == 0"]
    with pytest.raises(LoweringError) as info:
        lower_nki(doc, trn2)
    assert info.value.code == "L-RESOURCE"
    assert info.value.pointer == "/assume"
    assert "256" in info.value.message


def test_a_mean_divisor_that_disagrees_with_the_pin_is_refused(trn2: DeviceSpec) -> None:
    doc = _doc("rmsnorm")
    doc["body"][2]["elementwise"]["operand"] = 128.0
    with pytest.raises(LoweringError) as info:
        lower_nki(doc, trn2)
    assert info.value.code == "L-RESOURCE"
    assert info.value.pointer == "/assume"


def test_a_softmax_whose_reduced_axis_may_exceed_the_tile_is_refused(trn2: DeviceSpec) -> None:
    """Without the pin the region would normalize over a prefix of the row and look plausible."""
    doc = _doc("softmax")
    doc["assume"] = []
    with pytest.raises(LoweringError) as info:
        lower_nki(doc, trn2)
    assert info.value.code == "L-RESOURCE"
    assert info.value.pointer == "/assume"
    assert "N <= 128" in info.value.message


def test_pad_zero_on_a_softmax_load_is_refused(trn2: DeviceSpec) -> None:
    """A zero pad would become the maximum of an all-negative row; clipping never reads one."""
    doc = _doc("softmax")
    doc["body"][0]["copy"]["pad"] = "zero"
    with pytest.raises(LoweringError) as info:
        lower_nki(doc, trn2)
    assert info.value.code == "L-TEMPLATE"
    assert info.value.pointer == "/body/0/copy/pad"


def test_layout_split_is_refused_by_name(trn2: DeviceSpec) -> None:
    """`split`/`merge` are *not* implemented on this backend, and say so with their own name."""
    doc = _doc("softmax_transposed")
    doc["body"][1]["layout"] = {
        "role": "vec",
        "src": "Ss",
        "dst": "St",
        "kind": "split",
        "parts": 2,
        "axis": 1,
    }
    with pytest.raises(LoweringError) as info:
        lower_nki(doc, trn2)
    assert info.value.code == "L-TEMPLATE"
    assert info.value.pointer == "/body/1/layout/kind"
    assert "split" in info.value.message


def test_a_transpose_past_the_tensor_engine_window_is_l_resource(trn2: DeviceSpec) -> None:
    """`nc_transpose` handles at most 128x128; a wider tile is refused, not silently clipped."""
    doc = _doc("softmax_transposed")
    doc["tile"]["n"] = 256
    with pytest.raises(LoweringError) as info:
        lower_nki(doc, trn2)
    assert info.value.code == "L-RESOURCE"
    assert "128x128" in info.value.message


def test_a_device_without_the_tile_col_scope_refuses_the_column_softmax(trn2: DeviceSpec) -> None:
    device = copy.deepcopy(trn2)
    device.capabilities.reduce.scopes = ["tile_row"]
    with pytest.raises(LoweringError) as info:
        lower_nki(_doc("softmax_col"), device)
    assert info.value.code == "L-TARGET"
    assert "tile_col" in info.value.message
    # The row softmax still lowers on that device: only the scope it needs was removed.
    assert lower_nki(_doc("softmax"), device).meta["template"] == "softmax"


def test_a_device_without_capabilities_reduce_refuses_both_regions(trn2: DeviceSpec) -> None:
    device = _without(trn2, reduce=None)
    for name in ("rmsnorm", "softmax"):
        with pytest.raises(LoweringError) as info:
            lower_nki(_doc(name), device)
        assert info.value.code == "L-TARGET"
        assert "capabilities.reduce" in info.value.message


def test_a_device_without_capabilities_transcendental_refuses_both_regions(
    trn2: DeviceSpec,
) -> None:
    device = _without(trn2, transcendental=None)
    for name in ("rmsnorm", "softmax"):
        with pytest.raises(LoweringError) as info:
            lower_nki(_doc(name), device)
        assert info.value.code == "L-TARGET"
        assert "capabilities.transcendental" in info.value.message


def test_a_device_without_a_tensor_engine_hosts_rmsnorm_but_no_transpose(
    trn2: DeviceSpec,
) -> None:
    """A Trainium-like device declaring no `capabilities.matmul` is a real, partial target.

    RMSNorm needs no Tensor Engine and lowers. A `layout: transpose` -- and therefore a `tile_col`
    reduction -- is an identity `nc_matmul` on the PE array, so it is refused with `L-TARGET` naming
    the key the device is missing, rather than being realized some other way behind the user's back.
    """
    device = _without(trn2, matmul=None)
    assert lower_nki(_doc("rmsnorm"), device).meta["template"] == "rmsnorm"
    assert lower_nki(_doc("softmax"), device).meta["template"] == "softmax"
    for name in ("softmax_col", "softmax_transposed"):
        with pytest.raises(LoweringError) as info:
            lower_nki(_doc(name), device)
        assert info.value.code == "L-TARGET"
        assert "capabilities.matmul" in info.value.message


def test_a_fused_norm_gemm_region_reports_that_no_nki_template_covers_it(
    trn2: DeviceSpec,
) -> None:
    """`examples/norm_qkv.pkir.yaml` lowers on CUDA and has no Trainium counterpart. Say so."""
    with pytest.raises(LoweringError) as info:
        lower_nki(_doc("norm_qkv"), trn2)
    assert info.value.code == "L-TEMPLATE"
    assert info.value.pointer == "/body"
    assert "fused" in info.value.message


# ------------------------------------------------------------------ G3: real NEFFs


@pytest.mark.parametrize("name", sorted(REGIONS))
def test_compile_neff_writes_a_neff(trn2: DeviceSpec, name: str, tmp_path: Path) -> None:
    """G3 on trn2: `neuronx-cc` accepts the generated kernel, transposes and all.

    This is the only check with authority over the `nc_transpose` realization's shape and dtype
    rules -- the simulator does not enforce the Tensor Engine's. The NEFF is shape-specialized, so
    the kernel is traced at one block of its own tile, except for a parameter an `assume` pins.
    """
    if find_neuronx_cc() is None:  # pragma: no cover - the Neuron env always has it
        pytest.skip("neuronx-cc is not installed in this environment")
    kernel = _kernel(name, trn2)
    out = tmp_path / f"{name}.neff"
    assert kernel.compile_neff(out) == out
    assert out.is_file() and out.stat().st_size > 0
    assert kernel.meta["neff_shape"] == list(kernel.region.tile)
    assert [spec["tensor"] for spec in kernel.meta["neff_inputs"]] == [
        name for name, _, _ in kernel.region.inputs
    ]
