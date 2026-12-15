"""The FUSED region retargets without naming a device -- experiment E3's strongest form.

`examples/qkv_proj.pkir.yaml` is a plain GEMM, and "one file changed, zero PKIR edits" is a much
weaker claim about one matmul than about a *multi-op* region. `examples/norm_qkv.pkir.yaml` is the
fused RMSNorm -> QKV region, and until this track it keyed `placement` by the literal device name
`sm86`, so retargeting it needed a PKIR edit and E3 could not be claimed for a fused region at all.

What is pinned here:

* the fused example and the scaffold that `harness/templates.py` emits for a `norm_gemm` group
  both name **only** portable tier roles and the reserved `default` placement key -- and *agree*,
  so the agent loop and the worked example cannot drift apart;
* the emitted CUDA is **byte-identical** to what the device-keyed form produced
  (`FUSED_SHA256_PREFIX`), because the portable spelling must be a renaming and nothing else;
* the region is still G1-clean and G2-clean on sm86 at every pin of its normalized axis.

That last one is not decoration. The region's two `for` loops re-acquire an unstaged buffer's one
`free` credit every trip, and `assume: K == 1024` makes the deadlock *invisible*: the witness
generator probes shapes two tiles wide, so at K == 1024 the `kt` loop is never instantiated with
enough trips to exhaust the credit. A placement edit that looked clean at K == 1024 alone would
have re-hidden a real `V-DEADLOCK` rather than preserved its repair, so each pin is checked
separately and `test_the_three_pins_would_each_catch_a_dropped_credit` proves the instrument works
by dropping the credit and demanding the diagnostic back.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from nomad.devicespec.spec import load_device
from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.harness.templates import kernel_doc_for_group
from nomad.lowering.cuda import lower as lower_cuda
from nomad.pkir.models import DEFAULT_PLACEMENT_KEY, PkirDoc, parse_pkir
from nomad.pkir.static import check_pkir
from nomad.reference.block import graph_norm_qkv
from nomad.verifier import verify_region
from nomad.yaml_lines import load_yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
FUSED = EXAMPLES / "norm_qkv.pkir.yaml"
DEVICES = ROOT / "src" / "nomad" / "devices"

#: sha256 prefix of the CUDA source `lower(examples/norm_qkv.pkir.yaml)` emits. Frozen: making the
#: region portable may rename placement keys, never change one byte of the kernel it lowers to.
FUSED_SHA256_PREFIX = "513864c30326524e"

#: The closed portable role set of `docs/portability-contract.md` §2. A PKIR document that names a
#: tier outside it has named a *physical* tier, which is a device by another name.
ROLES = frozenset({"global", "scratch", "accumulator", "register"})

#: `assume` lists to re-check the region under. `K == 1024` is what the example declares (its mean
#: divisor is the literal 1024); `K == 128` and the unpinned form widen the witness shapes the
#: verifier instantiates its loop trips at.
PINS = {
    "K == 1024": ["K == 1024", "K % 8 == 0"],
    "K == 128": ["K == 128", "K % 8 == 0"],
    "unpinned": ["K % 8 == 0"],
}

needs_trn2 = pytest.mark.skipif(
    not (DEVICES / "trn2.yaml").is_file(),
    reason="devices/trn2.yaml is the TRN2 track's deliverable",
)


# --------------------------------------------------------------------------- helpers


GROUP = Group(id="norm_qkv", pattern="norm_gemm", ops=["norm", "qkv"], pkir=str(FUSED))


def fused_plan() -> tuple[GraphDoc, PlanDoc]:
    """`graph_norm_qkv()` with its two ops fused into one `norm_gemm` group."""

    graph = GraphDoc.model_validate(graph_norm_qkv())
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": "norm_qkv",
            "groups": [GROUP.model_dump()],
            "layouts": {},
            "rewrites": [],
        }
    )
    return graph, plan


def scaffolded() -> dict[str, Any]:
    """What `nomad scaffold` writes for a fused `norm_gemm` group."""

    graph, plan = fused_plan()
    return kernel_doc_for_group(graph, plan, plan.groups[0], "sm86")


def g2(data: dict[str, Any], tmp_path: Path) -> list[str]:
    """`"<code> <pointer>"` for every G2 diagnostic, located against the region's own YAML."""

    path = tmp_path / "norm_qkv.pkir.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    doc = PkirDoc.model_validate(data)
    _, lines = load_yaml(path)
    return [f"{d.code} {d.pointer}" for d in verify_region(doc, GROUP, str(path), lines)]


# ------------------------------------------------------- the region names no device (contract §3)


def test_the_fused_region_names_no_device_anywhere() -> None:
    """`placement` carries exactly the reserved `default` key, and tiers are roles."""

    doc, diags = parse_pkir(FUSED)
    assert diags == [] and doc is not None
    assert list(doc.placement) == [DEFAULT_PLACEMENT_KEY]
    assert {buffer.tier for buffer in doc.buffers.values()} <= ROLES
    # `placement_for` is how every gate resolves the entry; `default` must serve both devices.
    for device in ("sm86", "trn2"):
        assert doc.placement_for(device) is not None


def test_the_fused_region_uses_the_worker_generic_spelling() -> None:
    """`workers` / `worker_tile.unit`, not `warps` / `warp_tile.mma` (contract §3).

    The aliases stay legal, so this is a style claim rather than a soundness one -- but a document
    that still says `warps` invites the next author to add the `sm86:` key back underneath it.
    """

    raw = yaml.safe_load(FUSED.read_text(encoding="utf-8"))
    place = raw["placement"][DEFAULT_PLACEMENT_KEY]
    assert set(place) == {"workers", "specialize", "worker_tile"}
    assert set(place["worker_tile"]) == {"unit"}


def test_the_scaffolded_fused_region_is_portable_too() -> None:
    """The agent's starting point and the worked example must not disagree about portability.

    `harness/templates.py:_norm_gemm_doc` emits this region for every `norm_gemm` group. If it
    kept writing `placement: {<device>: ...}` the measured E3 number would depend on whether the
    region came from the example or from the scaffold.
    """

    doc = scaffolded()
    assert list(doc["placement"]) == [DEFAULT_PLACEMENT_KEY]
    assert {buffer["tier"] for buffer in doc["buffers"].values()} <= ROLES
    example = yaml.safe_load(FUSED.read_text(encoding="utf-8"))
    assert doc["placement"] == example["placement"]
    assert {name: buf["tier"] for name, buf in doc["buffers"].items()} == {
        name: buf["tier"] for name, buf in example["buffers"].items()
    }


def test_no_template_emits_a_device_name_in_a_fused_region() -> None:
    """The scaffold must not smuggle the device in through some other field."""

    text = yaml.safe_dump(scaffolded(), sort_keys=False)
    assert "sm86" not in text and "trn2" not in text


# ----------------------------------------------- the emitted kernel is unchanged (contract §1)


def test_the_portable_form_lowers_to_byte_identical_cuda() -> None:
    """Making the region portable renames placement keys; it must emit the same kernel."""

    data = yaml.safe_load(FUSED.read_text(encoding="utf-8"))
    source = lower_cuda(data).source
    assert hashlib.sha256(source.encode()).hexdigest().startswith(FUSED_SHA256_PREFIX)


def test_the_device_keyed_spelling_still_lowers_to_the_same_kernel() -> None:
    """Back-compat is mandatory (contract §1): the legacy spelling is an alias, not a fork.

    This is also the control for the frozen hash: if `default` + `workers` lowered differently from
    `sm86` + `warps`, the portable form would have changed the kernel rather than renamed a key.
    """

    data = yaml.safe_load(FUSED.read_text(encoding="utf-8"))
    legacy = copy.deepcopy(data)
    place = legacy["placement"].pop(DEFAULT_PLACEMENT_KEY)
    legacy["placement"]["sm86"] = {
        "warps": place["workers"],
        "specialize": place["specialize"],
        "warp_tile": {"mma": place["worker_tile"]["unit"]},
    }
    assert lower_cuda(legacy).source == lower_cuda(data).source


# ------------------------------------------------- still admitted on the source device (G1, G2)


def test_the_fused_region_is_g1_clean_on_sm86() -> None:
    graph, plan = fused_plan()
    doc, diags = parse_pkir(FUSED)
    assert diags == [] and doc is not None
    _, lines = load_yaml(FUSED)
    found = check_pkir(doc, load_device("sm86"), plan.groups[0], graph, plan, str(FUSED), lines)
    assert [d.to_dict() for d in found] == []


@pytest.mark.parametrize("pin", sorted(PINS))
def test_the_fused_region_is_g2_clean_at_every_pin(pin: str, tmp_path: Path) -> None:
    """One assertion per pin, so a failure names which pin stopped being clean."""

    data = yaml.safe_load(FUSED.read_text(encoding="utf-8"))
    data["assume"] = PINS[pin]
    assert g2(data, tmp_path) == []


@pytest.mark.parametrize("pin", sorted(PINS))
def test_the_three_pins_would_each_catch_a_dropped_credit(pin: str, tmp_path: Path) -> None:
    """The instrument works: drop `Gs.free` and every pin must report `V-DEADLOCK`.

    `Gs` is unstaged, so it holds one `free` credit that the gain copy re-acquires every trip of
    `kt`; the `broadcast` that consumes it is the only step that can release it. Without this test
    the clean-at-every-pin result above would be worth nothing -- a checker that reports nothing
    and a region with nothing to report are the same observation until you make the defect and
    watch it come back.

    `K == 1024` is the pin that matters most here. A `V-DEADLOCK` that the *declared* shape hides
    is the worst case for this gate, and the shape witnesses are what decide it: the credit runs
    out only once the `kt` loop is instantiated at enough trips, so the witness generator has to
    honour the `assume` rather than probe a shape two tiles wide. It does -- the message counts 32
    acquisitions at this pin -- and this parametrization is what keeps it honouring it.
    """

    data = yaml.safe_load(FUSED.read_text(encoding="utf-8"))
    data["assume"] = PINS[pin]
    broadcast = next(
        step["broadcast"]
        for step in data["body"][6]["for"]["body"]
        if "broadcast" in step and step["broadcast"]["src"] == "Gs"
    )
    assert broadcast.pop("signal") == ["Gs.free"]
    codes = g2(data, tmp_path)
    assert "V-DEADLOCK /body/6/for/body/2/copy/wait" in codes, codes


# ------------------------------------------------------- the retarget itself (experiment E3)


@needs_trn2
def test_retargeting_the_fused_region_needs_no_pkir_edit_to_resolve_its_placement() -> None:
    """The measured claim, at the gate that used to reject it: `placement` resolves on trn2.

    This is deliberately narrower than "the region is admitted on trn2". It is not: G1 rejects it
    with `S-CAPACITY` because trn2's `register` role holds 256 B of scalars and the region stages
    five f32 tiles there (`experiments/portability/retarget_norm_qkv_summary.csv` measures the
    whole ladder). What the portable spelling buys is that *placement* is no longer one of the
    reasons, and that is the part a PKIR edit used to be needed for.
    """

    graph, plan = fused_plan()
    doc, diags = parse_pkir(FUSED)
    assert diags == [] and doc is not None
    _, lines = load_yaml(FUSED)
    found = check_pkir(doc, load_device("trn2"), plan.groups[0], graph, plan, str(FUSED), lines)
    codes = {d.code for d in found}
    assert "S-PLACEMENT" not in codes
    # And the one rejection that does remain is the register-tier footprint, named at `buffers`
    # and at the DeviceSpec key that sets the limit -- not at anything device-specific in the IR.
    assert codes == {"S-CAPACITY"}
    assert [d.pointer for d in found] == ["/buffers"], [d.to_dict() for d in found]
    assert "memory_tiers.register.capacity_bytes" in found[0].message
