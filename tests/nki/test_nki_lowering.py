"""G3/G4 on Trainium2: lower the QKV projection region to NKI, compile it, and check it.

Needs the Neuron environment:

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    .conda/nomad-nki/bin/python -m pytest -m nki tests/nki -q

What is checked, and with what authority:

* **G4 numerics** come from `nki.simulate`, which runs the traced kernel on the CPU. That is the
  oracle the proposal asks for; nothing here claims a silicon measurement, and the lowering records
  `meta["execution"] = "cpu-simulator"` so a results table cannot confuse the two.
* **G3 compilation** is a real `neuronx-cc` invocation producing a real `.neff`.
* **The device constants** in `devices/trn2.yaml` and `NkiTarget` are re-read from the installed
  `nki` package here. A value that drifts from the toolchain fails this file rather than quietly
  becoming a plausible-looking number in a paper table.

`nki` is imported inside the tests, not at module scope, so a CPU checkout collects and deselects
this file instead of erroring.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from nomad.devicespec.spec import DeviceSpec, load_device
from nomad.lowering import lower
from nomad.lowering.common import LoweringError
from nomad.lowering.nki import NkiTarget, find_neuronx_cc
from nomad.lowering.nki import lower as lower_nki

pytestmark = pytest.mark.nki

ROOT = Path(__file__).resolve().parents[2]
#: The canonical I1 region, in the pre-contract tier spelling (`shared` / `register`).
CANONICAL = ROOT / "examples" / "qkv_proj.pkir.yaml"
#: The same region in the portable spelling (roles + a `default` placement), contract §2/§3.
PORTABLE = ROOT / "examples" / "qkv_proj_trn2.pkir.yaml"

#: (M, N, K). Square tile multiples first, then ragged M/N/K edges that exercise `pad`/`mask`.
SHAPES = [
    (64, 64, 32),
    (128, 128, 64),
    (65, 67, 40),
    (31, 17, 8),
    (192, 64, 96),
]

#: `nki.simulate` accumulates in fp32 and rounds once to f16, so the result should land within an
#: f16 ulp of the fp32 reference; this is the same tolerance the CUDA oracle uses (pkir-spec §8).
TOLERANCE = {"atol": 2e-2, "rtol": 2e-2}


@pytest.fixture(scope="module")
def trn2() -> DeviceSpec:
    return load_device("trn2")


def _doc(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def kernel(trn2: DeviceSpec):
    return lower(_doc(CANONICAL), trn2)


# ------------------------------------------------------------------ the device constants are real


def test_target_constants_match_installed_nki() -> None:
    """`NkiTarget`'s Tensor Engine maxima are the installed toolchain's, not remembered numbers."""
    import nki
    import nki.language as nl

    @nki.jit
    def probe(x):
        # `nl.tile_size`'s version-dependent members need an active backend, so read them while
        # tracing and smuggle them out through the closure.
        sizes["sbuf_size_bytes"] = nl.tile_size.sbuf_size_bytes
        sizes["sbuf_fmax_bytes"] = nl.tile_size.sbuf_fmax_bytes
        sizes["psum_num_banks"] = nl.tile_size.psum_num_banks
        y = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
        nl.store(y, value=nl.load(x))
        return y

    sizes: dict[str, int] = {}
    nki.simulate(probe)(np.zeros((1, 1), dtype=np.float32))

    target = NkiTarget()
    assert target.partitions == nl.tile_size.pmax
    assert target.stationary_fmax == nl.tile_size.gemm_stationary_fmax
    assert target.moving_fmax == nl.tile_size.gemm_moving_fmax
    assert target.psum_bank_fmax == nl.tile_size.psum_bank_fmax
    # The two on-chip capacities trn2.yaml states, recomputed from the package's own constants.
    assert target.scratch_bytes == nl.tile_size.pmax * sizes["sbuf_fmax_bytes"]
    assert target.accumulator_bytes == (
        nl.tile_size.pmax * sizes["psum_num_banks"] * nl.tile_size.psum_bank_fmax_bytes
    )


def test_device_spec_capacities_match_installed_nki(trn2: DeviceSpec) -> None:
    """`devices/trn2.yaml`'s SBUF/PSUM numbers are the ones `nki` publishes for gen3."""
    import nki
    import nki.language as nl

    @nki.jit
    def probe(x):
        sizes["sbuf_size_bytes"] = nl.tile_size.sbuf_size_bytes
        sizes["sbuf_fmax_bytes"] = nl.tile_size.sbuf_fmax_bytes
        sizes["psum_num_banks"] = nl.tile_size.psum_num_banks
        y = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
        nl.store(y, value=nl.load(x))
        return y

    sizes: dict[str, int] = {}
    nki.simulate(probe)(np.zeros((1, 1), dtype=np.float32))

    sbuf, psum = trn2.tier("sbuf"), trn2.tier("psum")
    assert sbuf.capacity_bytes == sizes["sbuf_size_bytes"]
    assert sbuf.max_per_block_bytes == nl.tile_size.pmax * sizes["sbuf_fmax_bytes"]
    assert psum.capacity_bytes == (
        nl.tile_size.pmax * sizes["psum_num_banks"] * nl.tile_size.psum_bank_fmax_bytes
    )
    assert trn2.runtime.worker_lanes == nl.tile_size.pmax
    assert sbuf.alignment_bytes == nl.tile_size.sbuf_min_align
    assert psum.alignment_bytes == nl.tile_size.psum_min_align


def test_declared_transcendental_ops_exist(trn2: DeviceSpec) -> None:
    """`capabilities.transcendental.ops` names only ops `nki.language` actually has."""
    import nki.language as nl

    transcendental = trn2.capabilities.transcendental
    assert transcendental is not None
    for op in transcendental.ops:
        assert callable(getattr(nl, op, None)), f"nki.language has no {op!r}"


# ------------------------------------------------------------------ the lowering itself


def test_the_canonical_region_lowers_for_trn2(kernel) -> None:
    assert kernel.function == "qkv_proj"
    assert kernel.suffix == ".py"
    assert kernel.name.startswith("nomad_qkv_proj_")
    assert "nisa.nc_matmul" in kernel.source
    assert kernel.meta["backend"] == "nki"
    assert kernel.meta["device"] == "trn2"
    assert kernel.meta["execution"] == "cpu-simulator"
    # The accumulator landed in PSUM and the operands in SBUF: the roles resolved, not the names.
    assert kernel.meta["tiers"] == {"A": "sbuf", "B": "sbuf", "acc": "psum", "C": "sbuf"}
    assert kernel.meta["tile"] == [64, 64, 32]
    assert kernel.meta["stages"] == 2
    # Footprint is computed, not guessed: 2 stages x (64x32 + 64x32) f16 + 64x64 f32.
    assert kernel.meta["bytes"]["sbuf"] == 2 * (64 * 32 + 64 * 32) * 2 + 64 * 64 * 4
    assert kernel.meta["bytes"]["psum"] == 64 * 64 * 4
    # The declared stride padding is recorded and honestly marked as not reproduced.
    assert kernel.meta["stride_reproduced"] is False
    assert kernel.meta["declared_stride"]["A"] == ["tile.k + 8", "1"]


def test_the_portable_and_canonical_spellings_lower_identically(trn2: DeviceSpec) -> None:
    """Contract §2/§3: role-named tiers and a `default` placement are pure aliases here.

    This is the portability claim at its sharpest -- the two documents differ only in spelling, so
    the generated NKI must be byte-identical.
    """
    canonical = lower_nki(_doc(CANONICAL), trn2)
    portable = lower_nki(_doc(PORTABLE), trn2)
    assert portable.source == canonical.source
    assert portable.name == canonical.name


def test_generated_source_is_valid_python_and_builds(kernel) -> None:
    compile(kernel.source, "<generated>", "exec")
    built = kernel.build()
    assert callable(built)


@pytest.mark.parametrize(("m", "n", "k"), SHAPES)
def test_simulate_matches_numpy(kernel, m: int, n: int, k: int) -> None:
    """G4: `nki.simulate` reproduces `Y = X @ W.T` with fp32 accumulation, including ragged edges.

    The ragged shapes are what prove the `pad: zero` and `mask: true` realizations: the lowering
    clips every slice to the tensor extent, so an out-of-extent element is never read.
    """
    rng = np.random.default_rng(0xC0FFEE + m * 1000 + n)
    x = rng.standard_normal((m, k)).astype(np.float16)
    w = rng.standard_normal((n, k)).astype(np.float16)

    got = kernel.simulate(x, w)

    assert got.shape == (m, n)
    assert got.dtype == np.float16
    reference = x.astype(np.float32) @ w.astype(np.float32).T
    np.testing.assert_allclose(got.astype(np.float32), reference, **TOLERANCE)


def test_an_assume_violation_is_reported_not_computed(kernel) -> None:
    """pkir-spec §8: `assume: K % 8 == 0` becomes a trace-time check, not a wrong answer."""
    bad = np.zeros((16, 9), dtype=np.float16)
    with pytest.raises(LoweringError) as info:
        kernel.simulate(bad, bad)
    assert info.value.code == "L-RESOURCE"
    assert "K % 8 == 0" in info.value.message


# ------------------------------------------------------------------ G3: a real NEFF


def test_compile_neff_writes_a_neff(kernel, tmp_path: Path) -> None:
    """G3 on trn2: `neuronx-cc` produces a real artifact at the path we asked for."""
    if find_neuronx_cc() is None:  # pragma: no cover - the Neuron env always has it
        pytest.skip("neuronx-cc is not installed in this environment")
    out = tmp_path / "qkv_proj.neff"
    written = kernel.compile_neff(out)
    assert written == out
    assert out.is_file()
    assert out.stat().st_size > 0
    # The NEFF is shape-specialized; the lowering records which shape it chose.
    assert kernel.meta["neff_shape"] == list(kernel.region.tile)


# ------------------------------------------------------------------ what the lowering refuses


def test_a_tile_too_deep_for_the_contraction_axis_is_l_resource(trn2: DeviceSpec) -> None:
    """tile.k becomes the operand partition extent, so it cannot exceed the partition count."""
    doc = _doc(PORTABLE)
    doc["tile"]["k"] = trn2.runtime.worker_lanes * 2
    with pytest.raises(LoweringError) as info:
        lower_nki(doc, trn2)
    assert info.value.code == "L-RESOURCE"
    assert info.value.pointer == "/tile/k"


def test_a_nonzero_accumulator_fill_is_refused(trn2: DeviceSpec) -> None:
    """The fill is realized as the first matmul's PSUM overwrite, which can only produce zero."""
    doc = _doc(PORTABLE)
    doc["body"][0]["fill"]["value"] = 1.0
    with pytest.raises(LoweringError) as info:
        lower_nki(doc, trn2)
    assert info.value.code == "L-RESOURCE"
    assert info.value.pointer == "/body/0/fill/value"


def test_a_device_that_accumulates_in_registers_is_l_target(trn2: DeviceSpec) -> None:
    """A CUDA-shaped device reaching the NKI backend is rejected, never half-realized."""
    device = trn2.model_copy(deep=True)
    device.capabilities.matmul.accumulate_in = "register"
    with pytest.raises(LoweringError) as info:
        lower_nki(_doc(PORTABLE), device)
    assert info.value.code == "L-TARGET"
    assert "register" in info.value.message
