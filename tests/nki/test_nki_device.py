"""On-device Trainium execution: the G4 oracle that runs on silicon (blockers §B1).

Counterpart to `test_nki_lowering.py`, which checks the same region through `nki.simulate` on the
CPU. Everything here is about the *other* oracle in `nomad.lowering.nki.runtime`: compile the
generated source to a NEFF and execute it on an attached NeuronCore through `nrtpy`.

    cd /fsx/mosajid/projects/nomad
    source experiments/trn2_device/env.sh
    $PY -m pytest -m nki tests/nki/test_nki_device.py -q

Two classes of test live here and they are deliberately separate:

* **Selection logic** -- `probe_device` refusing, and refusing *for the right reason*. These need no
  accelerator and are the tests that keep a device-less host working, so they must keep passing on
  a plain CPU checkout of the Neuron environment.
* **Silicon** -- a kernel actually executing, and a latency actually measured. These skip, with the
  probe's own reason, when this host cannot reach a device. A skip here is an honest "not measured";
  there is no fallback that would turn one into a pass.

`nki` and the runtime are imported inside the tests and fixtures so a checkout without them
collects and deselects this file rather than erroring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from nomad.devicespec.spec import DeviceSpec, load_device
from nomad.lowering.nki import lower as lower_nki
from nomad.lowering.nki.runtime import (
    DEVICE_EXECUTION,
    SIMULATOR_EXECUTION,
    DeviceOracle,
    probe_device,
    selfcheck,
)

pytestmark = pytest.mark.nki

ROOT = Path(__file__).resolve().parents[2]
#: The canonical I1 region, the one the portability experiment retargets.
CANONICAL = ROOT / "examples" / "qkv_proj.pkir.yaml"

#: One tile of the region. A NEFF is shape-specialized and every shape costs a `neuronx-cc` run, so
#: the device tests trace the smallest shape that still exercises a full `nc_matmul`.
TILE = (64, 64, 32)
#: f16 in, fp32 accumulate, one rounding on store -- the same tolerance the simulator test uses.
TOLERANCE = {"atol": 2e-2, "rtol": 2e-2}


@pytest.fixture(scope="module")
def trn2() -> DeviceSpec:
    return load_device("trn2")


@pytest.fixture(scope="module")
def kernel(trn2: DeviceSpec):
    return lower_nki(yaml.safe_load(CANONICAL.read_text(encoding="utf-8")), trn2)


@pytest.fixture(scope="module")
def device() -> Any:
    """The proven device status, or a skip carrying the exact reason the device was refused."""
    status = selfcheck()
    if not status.available:
        pytest.skip(f"no usable NeuronDevice: {status.reason}")
    return status


@pytest.fixture(scope="module")
def oracle(kernel, device) -> DeviceOracle:
    return DeviceOracle(kernel)


def _operands(m: int, n: int, k: int, seed: int = 0xD0D0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + m * 1000 + n)
    return (
        rng.standard_normal((m, k)).astype(np.float16),
        rng.standard_normal((n, k)).astype(np.float16),
    )


# ------------------------------------------------------- selecting an oracle, with no device needed


def test_probe_states_a_reason_whenever_it_refuses() -> None:
    """A refusal must name its failing condition; an acceptance must not invent one."""
    status = probe_device()
    if status.available:
        assert status.reason is None
    else:
        assert status.reason and status.reason.strip()
    # The evidence is recorded either way, so a report can say which host this was decided on.
    assert set(status.detail) >= {"system", "machine", "device_nodes", "nki", "nrtpy"}


def test_a_host_with_no_device_node_keeps_the_simulator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guardrail: with no `/dev/neuron*`, the device oracle is refused, naming that."""
    monkeypatch.setattr("nomad.lowering.nki.runtime.glob", lambda pattern: [])
    status = probe_device()
    assert status.available is False
    assert "/dev/neuron" in (status.reason or "")
    assert status.detail["device_nodes"] == []


def test_forcing_the_simulator_forbids_a_device_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    """`NKI_SIMULATOR=1` makes `nki.jit` simulate, so no result may be labelled `device`."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setattr(
        "nomad.lowering.nki.runtime.glob", lambda pattern: ["/dev/neuron0"]
    )  # past the node check, so the simulator flag is what decides
    status = probe_device()
    assert status.available is False
    assert "NKI_SIMULATOR" in (status.reason or "")


def test_the_two_execution_labels_stay_distinct() -> None:
    """The whole point: a simulated run and a device run can never carry the same label."""
    assert DEVICE_EXECUTION == "device"
    assert SIMULATOR_EXECUTION == "cpu-simulator"
    assert DEVICE_EXECUTION != SIMULATOR_EXECUTION


def test_the_device_oracle_is_a_drop_in_g4_candidate(kernel) -> None:
    """`run_group_nki` reads `simulate`, `source`, `function` and the arity off its candidate."""
    from nomad.difftest.groups import kernel_inputs

    wrapped = DeviceOracle(kernel)
    assert wrapped.source == kernel.source
    assert wrapped.function == kernel.function
    assert kernel_inputs(wrapped) == kernel_inputs(kernel)
    # `simulate` is the name the harness looks up; on this object it *is* `execute`, and it reports
    # itself as silicon. Constructing it takes no device, so this runs on a CPU-only host too.
    assert wrapped.simulate.__func__ is DeviceOracle.execute
    assert wrapped.execution == DEVICE_EXECUTION


# ------------------------------------------------------------------------ actual silicon required


def test_a_kernel_executes_on_silicon(device) -> None:
    """The headline: `selfcheck` proved a NKI kernel ran on a NeuronCore, with real numerics.

    The selfcheck is `exp` over a 2x1 fp32 tile, compared against numpy. It is *not* exact -- the
    device's transcendental unit is an approximation where `nki.simulate` is not -- so this asserts
    a nonzero-but-small error. An exact 0.0 here would mean the simulator answered.
    """
    assert device.available is True
    error = device.detail["selfcheck_max_abs_err"]
    assert 0.0 <= error <= 1e-3
    assert device.detail["selfcheck_neff_bytes"] > 0
    assert device.detail["nrtpy"], "nrtpy is what binds libnrt; without it nothing reaches silicon"


def test_device_and_simulator_agree_on_the_same_region(kernel, oracle) -> None:
    """Both G4 oracles answer the same region the same way, within the f16 tolerance.

    This is what makes the fallback sound: when a host loses its device the verdict does not move.
    They are compared against the fp32 reference rather than each other, so a shared bug in the two
    cannot pass as agreement.
    """
    m, n, k = TILE
    x, w = _operands(m, n, k)
    reference = x.astype(np.float32) @ w.astype(np.float32).T

    on_device = np.asarray(oracle.execute(x, w))
    simulated = np.asarray(kernel.simulate(x, w))

    assert on_device.shape == (m, n) and on_device.dtype == np.float16
    np.testing.assert_allclose(on_device.astype(np.float32), reference, **TOLERANCE)
    np.testing.assert_allclose(simulated.astype(np.float32), reference, **TOLERANCE)


def test_benchmark_returns_a_measured_latency(oracle) -> None:
    """G5 on trn2 becomes a measurement: `nrtpy` times the loaded NEFF on the device itself."""
    x, w = _operands(*TILE)
    row = oracle.benchmark(x, w, warmup=2, iterations=5)

    assert row["kernel_ms"] > 0.0
    assert row["iterations"] == 5 and row["warmup"] == 2
    assert row["kernel_ms_min"] <= row["kernel_ms"] <= row["kernel_ms_max"]
    # The MAC count is the compiler's static count for this NEFF, so the rate is measured time over
    # a known amount of work -- not a utilization figure, which would need a peak trn2.yaml has not
    # sourced (blockers §B9).
    assert row["mac_count"] > 0 and row["achieved_flops"] > 0.0


def test_a_second_shape_recompiles_rather_than_reusing_a_neff(oracle) -> None:
    """A NEFF is shape-specialized; the oracle must key its cache on the shape, not the kernel."""
    m, n, k = TILE
    x, w = _operands(m, n, k)
    oracle.execute(x, w)
    before = len(oracle._compiled)

    wide_x, wide_w = _operands(m, n, k * 2, seed=7)
    got = np.asarray(oracle.execute(wide_x, wide_w))

    assert len(oracle._compiled) == before + 1
    reference = wide_x.astype(np.float32) @ wide_w.astype(np.float32).T
    np.testing.assert_allclose(got.astype(np.float32), reference, **TOLERANCE)
