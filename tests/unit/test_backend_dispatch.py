"""Backend dispatch (portability contract §6): one `lower()`, two backends, no silent defaults.

Everything here runs on a CPU checkout. The NKI-specific cases **skip** with a named reason when
the piece they need has not landed: the `nki` package, `src/nomad/lowering/nki.lower`, or
`src/nomad/devices/trn2.yaml`. None of them is stubbed in.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from nomad.devicespec.spec import DEFAULT_DEVICES_DIR, DeviceSpec, load_device
from nomad.difftest.groups import _as_tensor
from nomad.harness.lower import (
    BINARY_SUFFIX,
    SOURCE_SUFFIX,
    _artifact_meta,
    _region_meta,
    find_compiler,
    find_neuronx_cc,
    find_nvcc,
)
from nomad.lowering import BACKENDS, LoweringError, backend_for, lower
from nomad.pkir.models import PkirDoc, parse_pkir

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "qkv_proj.pkir.yaml"
TRN2_SPEC = DEFAULT_DEVICES_DIR / "trn2.yaml"


def _nki_installed() -> bool:
    try:
        return importlib.util.find_spec("nki") is not None
    except (ImportError, ValueError):
        return False


def _nki_lowering_available() -> bool:
    """True once TRN2's `lowering/nki.lower` exists and imports in this environment."""
    try:
        from nomad.lowering.nki import lower as _  # noqa: F401
    except ImportError:
        return False
    return True


needs_nki = pytest.mark.skipif(not _nki_installed(), reason="the nki package is not importable")
needs_nki_lowering = pytest.mark.skipif(
    not _nki_lowering_available(),
    reason="src/nomad/lowering/nki.lower has not landed (TRN2 track)",
)
needs_trn2_spec = pytest.mark.skipif(
    not TRN2_SPEC.is_file(), reason="src/nomad/devices/trn2.yaml has not landed (TRN2 track)"
)


@pytest.fixture
def doc() -> dict:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


@pytest.fixture
def sm86() -> DeviceSpec:
    return load_device("sm86")


def retargeted(device: DeviceSpec, **update: object) -> DeviceSpec:
    """A copy of a real DeviceSpec with `arch`/`backend` changed: no invented capabilities."""
    return device.model_copy(update=update, deep=True)


# ---------------------------------------------------------------- backend resolution (§4, §6)


def test_sm86_resolves_to_the_cuda_backend(sm86: DeviceSpec) -> None:
    assert backend_for(sm86) == "cuda"
    assert set(BACKENDS) == {"cuda", "nki"}


@pytest.mark.parametrize("arch", ["trn2", "trn1", "inf2"])
def test_trainium_and_inferentia_archs_resolve_to_nki(sm86: DeviceSpec, arch: str) -> None:
    assert backend_for(retargeted(sm86, arch=arch, backend=None)) == "nki"


def test_an_unclaimed_arch_is_l_target_not_a_cuda_default(sm86: DeviceSpec) -> None:
    with pytest.raises(LoweringError) as info:
        backend_for(retargeted(sm86, arch="tpuv5", backend=None))
    assert info.value.code == "L-TARGET"
    assert "tpuv5" in info.value.message


def test_a_declared_backend_overrides_the_arch_default(sm86: DeviceSpec) -> None:
    if "backend" not in type(sm86).model_fields:  # pragma: no cover - NEUTRAL has landed it
        pytest.skip("DeviceSpec.backend has not landed (NEUTRAL track)")
    assert backend_for(retargeted(sm86, backend="nki")) == "nki"
    assert backend_for(retargeted(sm86, arch="trn2", backend="cuda")) == "cuda"


def test_an_unknown_declared_backend_is_rejected(sm86: DeviceSpec) -> None:
    if "backend" not in type(sm86).model_fields:  # pragma: no cover - NEUTRAL has landed it
        pytest.skip("DeviceSpec.backend has not landed (NEUTRAL track)")
    spec = retargeted(sm86)
    object.__setattr__(spec, "backend", "rocm")  # bypass validation: a stale/hand-edited spec
    with pytest.raises(LoweringError) as info:
        backend_for(spec)
    assert info.value.code == "L-TARGET"


# ---------------------------------------------------------------- dispatch behaviour


def test_the_cuda_branch_never_imports_nki(doc: dict, sm86: DeviceSpec) -> None:
    before = "nki" in sys.modules
    kernel = lower(doc, sm86)
    assert kernel.source.startswith("// PKIR kernel")
    assert ("nki" in sys.modules) == before, "the cuda path must not import nki"


def test_nki_dispatch_reports_a_lowering_error_not_an_import_error(
    doc: dict, sm86: DeviceSpec
) -> None:
    """Whatever is missing, G3 gets an `L-*` diagnostic it can localize - never a bare ImportError.

    With the NKI backend absent this is `L-TOOLCHAIN`; once it lands, the sm86-shaped document is
    rejected by its matcher (`L-TEMPLATE`/`L-TARGET`/`L-RESOURCE`) or lowered.
    """
    device = retargeted(sm86, arch="trn2", backend="nki")
    try:
        kernel = lower(doc, device)
    except LoweringError as exc:
        assert exc.code in {"L-TOOLCHAIN", "L-TARGET", "L-TEMPLATE", "L-RESOURCE"}
        assert exc.code != "L-TOOLCHAIN" or "nki" in exc.message
    else:
        assert hasattr(kernel, "simulate"), "a LoweredNkiKernel must expose the G4 oracle"


@needs_nki_lowering
@needs_trn2_spec
def test_a_trn2_spec_dispatches_to_the_nki_lowering() -> None:
    device = load_device("trn2")
    assert backend_for(device) == "nki"


def test_a_device_independent_document_lowers_byte_identically(sm86: DeviceSpec) -> None:
    """The E3 claim at the dispatch boundary: role-named tiers + `default` placement, 0 PKIR edits.

    `lower()` hands the template a `lowering_view`, which resolves the reserved `default` key onto
    the target device and each tier role onto its physical tier name. The emitted CUDA must
    therefore be identical to the legacy, sm86-spelled document's.
    """
    legacy, diags = parse_pkir(EXAMPLE)
    assert not diags and legacy is not None
    data = legacy.model_dump(by_alias=True, exclude_none=True)
    roles = {"shared": "scratch", "register": "accumulator"}
    for buffer in data["buffers"].values():
        buffer["tier"] = roles.get(buffer["tier"], buffer["tier"])
    place = data["placement"].pop("sm86")
    data["placement"]["default"] = {
        "workers": place["warps"],
        "specialize": place["specialize"],
        "worker_tile": {"unit": place["warp_tile"]["mma"]},
    }
    portable = PkirDoc.model_validate(data)
    assert sorted(portable.placement) == ["default"]
    assert {buf.tier for buf in portable.buffers.values()} == {"scratch", "accumulator"}
    assert lower(portable, sm86).source == lower(legacy, sm86).source


# ---------------------------------------------------------------- artifact shape (§6)


def test_the_two_backends_have_distinct_artifact_suffixes() -> None:
    assert (SOURCE_SUFFIX["cuda"], BINARY_SUFFIX["cuda"]) == (".cu", ".ptx")
    assert (SOURCE_SUFFIX["nki"], BINARY_SUFFIX["nki"]) == (".py", ".neff")


def test_find_compiler_is_per_backend() -> None:
    assert find_compiler("cuda") == find_nvcc()
    assert find_compiler("nki") == find_neuronx_cc()
    assert find_compiler("rocm") is None


class _TrainiumRegion:
    """A region with no warps, threads or shared tier - what a Trainium lowering reports."""

    tile = (128, 512, 128)
    stages = 2


class _FakeKernel:
    name = "nomad_qkv_proj_deadbeef"
    function = "qkv_proj"
    source = "# generated\n"
    region = _TrainiumRegion()
    meta = {"tiers": {"sbuf": 65536, "psum": 16384}}
    suffix = ".py"


def test_region_metadata_omits_keys_a_backend_does_not_have() -> None:
    cuda_like = _region_meta(lower(yaml.safe_load(EXAMPLE.read_text()), load_device("sm86")).region)
    assert cuda_like["shared_bytes"] == 37_888
    assert cuda_like["threads"] == 128
    trainium_like = _region_meta(_TrainiumRegion())
    assert trainium_like == {"tile": [128, 512, 128], "stages": 2}
    assert "shared_bytes" not in trainium_like and "threads" not in trainium_like


def test_artifact_metadata_is_useful_for_a_region_without_threads(tmp_path: Path) -> None:
    meta = _artifact_meta(
        group="qkv_proj",
        backend="nki",
        kernel=_FakeKernel(),
        run_dir=tmp_path,
        source_path=tmp_path / "lowered" / "qkv_proj.py",
        binary_path=None,
        compiled=False,
        compile_error=None,
        binary_error=None,
    )
    assert meta["backend"] == "nki"
    assert meta["source"] == "lowered/qkv_proj.py"
    assert meta["kernel"] == "qkv_proj" and meta["module"] == "nomad_qkv_proj_deadbeef"
    assert meta["neff"] is None and meta["binary"] is None
    assert meta["tiers"] == {"sbuf": 65536, "psum": 16384}  # the lowering's own metadata survives
    assert meta["tile"] == [128, 512, 128]
    assert "shared_bytes" not in meta and "threads" not in meta
    # The provenance block is what tells a reader of the results table simulation from silicon.
    assert meta["provenance"] == {
        "backend": "nki",
        "toolchain": "neuronx-cc",
        "execution": "cpu-simulator",
    }
    assert json.loads(json.dumps(meta))["group"] == "qkv_proj"


def test_cuda_metadata_keeps_its_legacy_keys(tmp_path: Path, doc: dict, sm86: DeviceSpec) -> None:
    kernel = lower(doc, sm86)
    meta = _artifact_meta(
        group="qkv_proj",
        backend="cuda",
        kernel=kernel,
        run_dir=tmp_path,
        source_path=tmp_path / "lowered" / "qkv_proj.cu",
        binary_path=tmp_path / "lowered" / "qkv_proj.ptx",
        compiled=False,
        compile_error=None,
        binary_error=None,
    )
    assert meta["ptx"] == "lowered/qkv_proj.ptx" == meta["binary"]
    assert meta["shared_bytes"] == 37_888 and meta["threads"] == 128
    assert meta["cuda_cflags"] and meta["provenance"]["execution"] == "device"


# ---------------------------------------------------------------- the G4 oracle adapter


def test_simulator_output_is_normalized_to_a_cpu_tensor() -> None:
    import numpy as np
    import torch

    assert _as_tensor(np.zeros((2, 3), dtype=np.float16)).shape == (2, 3)
    assert _as_tensor((torch.zeros(2, 3),)).shape == (2, 3)
    assert _as_tensor(torch.zeros(2, 3)).device.type == "cpu"


@pytest.mark.nki
@needs_nki
def test_the_nki_simulator_is_the_declared_g4_oracle() -> None:
    """The oracle G4 uses on this node exists and runs on the CPU: `nki.simulate`."""
    import nki

    assert callable(nki.simulate)
