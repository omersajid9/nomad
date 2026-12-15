"""The Trainium2 DeviceSpec: it loads, and it says what the portability contract needs it to say.

These are marker-free on purpose. `devices/trn2.yaml` is plain data, so a checkout with no Neuron
toolchain -- CI, the CUDA box -- must still be able to validate the device the whole trn2 story
rests on. The numbers themselves are sourced in the YAML's own comments; the assertions here pin
the *shape* of the spec (roles, capability keys, which fields are deliberately absent), which is
what every consumer in the stack reads.

`tests/nki/test_nki_lowering.py` is the other half: it re-reads the hardware constants out of the
installed `nki` package, so a value drifting from the toolchain fails there rather than silently.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nomad.devicespec.spec import DeviceSpec, load_device, load_device_from_path

TRN2_YAML = Path(__file__).resolve().parents[2] / "src" / "nomad" / "devices" / "trn2.yaml"


@pytest.fixture(scope="module")
def trn2() -> DeviceSpec:
    return load_device_from_path(TRN2_YAML)


def test_loads_from_path_and_by_name(trn2: DeviceSpec) -> None:
    assert trn2.name == "trn2"
    assert trn2.arch == "trn2"
    assert trn2.model == "trainium2"
    # The canonical loader must find it too, which is what `nomad check --device trn2` uses.
    assert load_device("trn2").model_dump() == trn2.model_dump()


def test_backend_is_nki(trn2: DeviceSpec) -> None:
    """Contract §4: `backend` is what §6's dispatch keys on."""
    assert trn2.backend == "nki"


def test_tier_roles(trn2: DeviceSpec) -> None:
    """Contract §2: every tier carries a role from the closed portable set."""
    assert {name: tier.roles for name, tier in trn2.memory_tiers.items()} == {
        "hbm": ["global"],
        "sbuf": ["scratch"],
        "psum": ["accumulator"],
        "register": ["register"],
    }


@pytest.mark.parametrize(
    ("ref", "physical"),
    [
        ("global", "hbm"),
        ("scratch", "sbuf"),
        ("accumulator", "psum"),
        ("register", "register"),
        # A physical name resolves to itself (contract §2, resolution step 1).
        ("sbuf", "sbuf"),
        ("psum", "psum"),
    ],
)
def test_roles_resolve_to_physical_tiers(trn2: DeviceSpec, ref: str, physical: str) -> None:
    assert trn2.tier_name_for(ref) == physical
    assert trn2.resolve_tier(ref) is trn2.memory_tiers[physical]


def test_no_cuda_tier_names(trn2: DeviceSpec) -> None:
    """Trainium has no tier named `shared`: that is the leak contract §2 exists to remove."""
    assert "shared" not in trn2.memory_tiers
    with pytest.raises(KeyError, match="memory_tiers offers"):
        trn2.tier_name_for("shared")


def test_on_chip_capacities_are_ordered(trn2: DeviceSpec) -> None:
    """HBM > SBUF > PSUM > registers, and the per-region SBUF limit is below its capacity.

    The SBUF limit is lower than the capacity because 16 KiB of every partition is reserved; a spec
    that forgot that would over-promise scratch space to the footprint check.
    """
    hbm, sbuf, psum = (trn2.tier(n) for n in ("hbm", "sbuf", "psum"))
    assert hbm.capacity_bytes > sbuf.capacity_bytes > psum.capacity_bytes
    assert psum.capacity_bytes > trn2.tier("register").capacity_bytes
    assert sbuf.limit_bytes < sbuf.capacity_bytes
    assert sbuf.limit_key == "max_per_block_bytes"
    # PSUM declares no per-region limit: a region owns the whole accumulator tier.
    assert psum.limit_key == "capacity_bytes"


def test_runtime_is_worker_generic(trn2: DeviceSpec) -> None:
    """Contract §4: portable spellings only, and absent fields stay absent (§7)."""
    assert trn2.runtime.worker_lanes == 128  # the SBUF/PSUM partition count
    assert trn2.runtime.workers_per_block_max == 5  # engine sequencers per NeuronCore
    assert trn2.runtime.parallel_units == 4  # NeuronCores per NeuronDevice
    # Deliberately absent: trn2 has no SM-style residency and no shared lane budget, so the checks
    # that need these are skipped rather than fed a CUDA default.
    assert trn2.runtime.workers_per_unit_max is None
    assert trn2.runtime.lanes_per_block_max is None


def test_matmul_capability(trn2: DeviceSpec) -> None:
    matmul = trn2.capabilities.matmul
    assert matmul is not None
    # The headline field: a Trainium matmul accumulates in PSUM, not in registers.
    assert matmul.accumulate_in == "accumulator"
    assert trn2.tier_name_for(matmul.accumulate_in) == "psum"
    assert matmul.acc == "f32"
    assert matmul.a.dtype == "f16" and matmul.b.dtype == "f16"
    # Both operands put the contraction axis on the partition dimension; neither is row/col major.
    assert matmul.a.layout == matmul.b.layout == "partition_contraction"
    # No leading-dimension rule exists on trn2 (contract §4 makes `ldm_multiple` optional).
    assert matmul.ldm_multiple is None
    assert matmul.shapes and all(len(shape) == 3 for shape in matmul.shapes)
    # The legacy accessor still reads it, so nothing upstream has to learn a new name.
    assert trn2.capabilities.tensor_core_mma is matmul


def test_transcendental_and_reduce_capabilities(trn2: DeviceSpec) -> None:
    transcendental = trn2.capabilities.transcendental
    assert transcendental is not None
    assert set(transcendental.ops) == {"exp", "rsqrt"}
    assert transcendental.max_rel_error is not None and transcendental.max_rel_error > 0
    reduce = trn2.capabilities.reduce
    assert reduce is not None
    assert set(reduce.ops) == {"add", "max"}
    assert set(reduce.scopes) == {"tile_row", "tile_col"}


def test_convert_capability(trn2: DeviceSpec) -> None:
    convert = trn2.capabilities.convert
    assert convert is not None
    assert ["f32", "f16"] in convert.pairs  # the epilogue `cast: f16` the GEMM region declares
    assert convert.rounding == "nearest_even"


def test_sync_primitives(trn2: DeviceSpec) -> None:
    """Neuron orders engines with semaphores; it has no block barrier and no cp.async group."""
    assert trn2.sync.primitives == ["semaphore"]
    assert trn2.sync.barrier_scope is None
    assert trn2.sync.async_wait is None


def test_copy_engines_do_not_claim_cuda_behaviour(trn2: DeviceSpec) -> None:
    """A Neuron DMA is asynchronous, but it has neither commit groups nor zero-fill-on-guard."""
    engines = trn2.copy_engines
    assert engines.async_ is True
    assert engines.commit_groups is False
    assert engines.zero_fill_on_guard_false is False
    assert engines.chunk_bytes == trn2.tier("hbm").alignment_bytes == 16


def test_peak_flops_is_declared_empty_not_guessed(trn2: DeviceSpec) -> None:
    """Contract §7: an unsourceable cost term is absent, never a plausible-looking default.

    No clock frequency or FLOP rate is published by neuronx-cc, nki or /opt/aws/neuron, and this
    track does not benchmark on device, so no peak is declared. A consumer must report `null`
    rather than a number, which is the whole point of the honesty rule.
    """
    assert trn2.cost.peak_flops == {}
    assert trn2.cost.bandwidth_bytes_s is None


def test_every_number_carries_provenance() -> None:
    """Each scalar value in the YAML is either commented in place or inside a commented block.

    This is the mechanical half of "no silently-guessed device constant": a value added later
    without a `probe:` / `pkg:` / `tool:` / `UNVERIFIED` note somewhere in its vicinity fails here.
    """
    text = TRN2_YAML.read_text(encoding="utf-8")
    markers = ("probe:", "pkg:", "tool:", "UNVERIFIED")
    assert all(marker in text for marker in markers)
    lines = text.splitlines()
    # A commented block is a run of comment lines; a value may lean on the one directly above it.
    unexplained = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        if stripped.endswith(":") or stripped.endswith(("{}", "[]")):
            continue  # a mapping header or an explicitly empty value
        context = [line, *lines[max(0, index - 6) : index], *lines[index + 1 : index + 7]]
        if not any("#" in near for near in context):
            unexplained.append(stripped)
    assert unexplained == [], f"values with no provenance comment nearby: {unexplained}"
