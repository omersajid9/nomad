"""G2 memory safety (`V-OOB`) and deadlock freedom (`V-DEADLOCK`) on the QKV projection region.

Every case starts from the canonical region (`examples/qkv_proj.pkir.yaml`), which must verify
clean, and mutates exactly one thing. A verifier that rejects correct regions would block the agent
loop, so the clean cases are as load-bearing as the rejecting ones.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml
from pydantic import BaseModel

from nomad.graph.plan import Group
from nomad.harness.check import run_check
from nomad.harness.workspace import init_run
from nomad.pkir.models import parse_pkir
from nomad.verifier import verify_region
from nomad.yaml_lines import load_yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "qkv_proj.pkir.yaml"
DISPLAY = "kernels/qkv_proj.pkir.yaml"
GROUP = Group(id="qkv_proj", pattern="single", ops=["qkv"], pkir=DISPLAY)

VENDOR_WORDS = (
    "cp.async",
    "wmma",
    "__syncthreads",
    "cuda",
    "ptx",
    "nki",
    "neuron",
    "blockidx",
    "threadidx",
    "warp",
)


def region(tmp_path: Path, mutate=None):
    """Parse the canonical region, optionally mutated, and return ``(doc, line map)``."""
    data = yaml.safe_load(EXAMPLE.read_text())
    if mutate is not None:
        mutate(data)
    path = tmp_path / "qkv_proj.pkir.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    doc, diags = parse_pkir(path, display=DISPLAY)
    assert diags == [], [d.message for d in diags]
    assert doc is not None
    _, lines = load_yaml(path)
    return doc, lines


def verify(tmp_path: Path, mutate=None):
    doc, lines = region(tmp_path, mutate)
    diags = verify_region(doc, GROUP, DISPLAY, lines)
    for diag in diags:
        # agent-contract §7: bounded, located, device-free.
        assert len(diag.message) <= 300, diag.message
        assert diag.file == DISPLAY
        assert diag.line > 0
        assert diag.pointer.startswith("/body/")
        assert diag.group == "qkv_proj"
        lowered = f"{diag.message} {diag.hint or ''}".lower()
        for word in VENDOR_WORDS:
            assert word not in lowered, f"{diag.code} names a device term {word!r}: {diag.message}"
    return diags


def codes(diags) -> list[str]:
    return sorted(diag.code for diag in diags)


def loop_body(data) -> list:
    return data["body"][1]["for"]["body"]


# ------------------------------------------------------- clean regions (no false positives)


def test_canonical_region_verifies_clean(tmp_path):
    assert verify(tmp_path) == []


def test_scaffolded_run_passes_the_real_g2_gate(tmp_path):
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    code, report = run_check(run, upto="G2")
    assert code == 0, report.summary()
    assert report.gate == "verify"
    assert report.diagnostics == []


def test_explicitly_clipped_slices_are_not_flagged(tmp_path):
    """A range intersected with the extent is the §5 obligation itself: it must verify clean.

    `pad: zero` is dropped, so the only thing keeping this safe is the `min(...)` clip -- which is
    what proves the trip-range evaluation actually runs instead of short-circuiting.
    """

    def mutate(data):
        step = loop_body(data)[0]["copy"]
        del step["pad"]
        step["src"] = (
            "X[bm*tile.m : min(bm*tile.m + tile.m, M), kt*tile.k : min(kt*tile.k + tile.k, K)]"
        )

    assert verify(tmp_path, mutate) == []


def test_in_extent_buffer_slice_is_not_flagged(tmp_path):
    def mutate(data):
        data["body"][3]["copy"]["src"] = "C[0 : tile.m, 0 : tile.n]"

    assert verify(tmp_path, mutate) == []


# ------------------------------------------------------------------ V-OOB


def test_unpadded_global_read_escapes_the_tensor_extent(tmp_path):
    """Dropping `pad: zero` leaves the ragged last tile reading past `X`."""

    def mutate(data):
        del loop_body(data)[0]["copy"]["pad"]

    diags = verify(tmp_path, mutate)
    assert codes(diags) == ["V-OOB"]
    diag = diags[0]
    assert diag.pointer == "/body/1/for/body/0/copy/src"
    assert "tensor extent of 'X'" in diag.message
    assert diag.where["index"] and diag.where["bound"] > diag.where["extent"]


def test_unmasked_store_escapes_the_tensor_extent(tmp_path):
    def mutate(data):
        del data["body"][3]["copy"]["mask"]

    diags = verify(tmp_path, mutate)
    assert codes(diags) == ["V-OOB"]
    assert diags[0].pointer == "/body/3/copy/dst"
    assert "tensor extent of 'Y'" in diags[0].message


def test_loop_dependent_buffer_write_escapes_at_a_named_trip(tmp_path):
    """`C` is 64 rows; `kt*tile.k + tile.k` walks off it at kt = 2 -- exactly, for every shape."""

    def mutate(data):
        step = loop_body(data)[0]["copy"]
        step["dst"] = "C[kt*tile.k : kt*tile.k + tile.k, 0 : tile.n]"
        step["signal"] = ["C.full"]
        step["wait"] = ["C.free"]

    diags = [d for d in verify(tmp_path, mutate) if d.code == "V-OOB"]
    assert len(diags) == 1
    diag = diags[0]
    assert diag.pointer == "/body/1/for/body/0/copy/dst"
    assert "buffer extent of 'C'" in diag.message
    assert diag.where["index"] == {"kt": 2}
    assert (diag.where["bound"], diag.where["extent"]) == (96, 64)
    assert "kt = 2" in diag.message


def test_negative_lower_bound_is_out_of_bounds(tmp_path):
    def mutate(data):
        step = loop_body(data)[0]["copy"]
        del step["pad"]
        step["src"] = "X[bm*tile.m - tile.m : bm*tile.m, kt*tile.k : min(kt*tile.k + tile.k, K)]"

    diags = [d for d in verify(tmp_path, mutate) if d.code == "V-OOB"]
    assert len(diags) == 1
    assert "lower bound" in diags[0].message
    assert diags[0].where["bound"] < 0


# ------------------------------------------------------------------ V-DEADLOCK


def test_wait_on_a_slot_nothing_signals_is_a_deadlock(tmp_path):
    """`acc.full` is a declared buffer's slot that no step ever publishes."""

    def mutate(data):
        data["body"][3]["copy"]["wait"] = ["C.full", "acc.full"]

    diags = verify(tmp_path, mutate)
    assert codes(diags) == ["V-DEADLOCK"]
    diag = diags[0]
    assert diag.pointer == "/body/3/copy/wait"
    assert "'acc.full'" in diag.message
    assert "no step in the region ever signals" in diag.message
    assert diag.where == {"slot": "acc.full", "waits_at": "/body/3"}


def test_free_credit_exhaustion_in_a_loop_is_a_deadlock(tmp_path):
    """Acquiring an unreplenished `free` slot every trip blocks once the stage credits are gone."""

    def mutate(data):
        loop_body(data)[0]["copy"]["wait"] = ["A.free", "C.free"]

    diags = verify(tmp_path, mutate)
    assert codes(diags) == ["V-DEADLOCK"]
    diag = diags[0]
    assert "'C.free'" in diag.message
    assert "1 initial credit(s) of 'C' cover only 1 of 4 acquisitions" in diag.message
    assert diag.where["stages"] == 1 and diag.where["acquisitions"] == 4


def test_free_credits_are_counted_across_nested_loops(tmp_path):
    """One acquire per inner trip is within the credit; re-entering the inner loop is not."""

    def mutate(data):
        loop_body(data).append(
            {
                "for": {
                    "var": "kj",
                    "trips": "1",
                    "body": [
                        {
                            "copy": {
                                "role": "load",
                                "src": "C[0 : tile.m, 0 : tile.n]",
                                "dst": "C",
                                "wait": ["C.free"],
                            }
                        }
                    ],
                }
            }
        )

    diags = verify(tmp_path, mutate)
    assert codes(diags) == ["V-DEADLOCK"]
    assert diags[0].where["acquisitions"] == 4
    assert diags[0].pointer == "/body/1/for/body/3/for/body/0/copy/wait"


def test_cyclic_wait_ordering_across_pipeline_stages_is_a_deadlock(tmp_path):
    """Rotating the matmul ahead of its producers makes every `full` wait precede its signal."""

    def mutate(data):
        body = loop_body(data)
        body[:] = [body[2], body[0], body[1]]

    diags = verify(tmp_path, mutate)
    assert codes(diags) == ["V-DEADLOCK", "V-DEADLOCK"]
    slots = sorted(diag.where["slot"] for diag in diags)
    assert slots == ["A.full", "B.full"]
    for diag in diags:
        assert diag.pointer == "/body/1/for/body/0/matmul/wait"
        assert "before any step signals it" in diag.message
        assert diag.where["signals_at"].startswith("/body/1/for/body/")


def test_self_signalled_wait_is_a_deadlock(tmp_path):
    def mutate(data):
        step = loop_body(data)[2]["matmul"]
        step["wait"] = ["A.full", "B.full", "C.full"]
        step["signal"] = ["A.free", "B.free", "C.full"]

    diags = [d for d in verify(tmp_path, mutate) if d.code == "V-DEADLOCK"]
    assert [d.where["slot"] for d in diags] == ["C.full"]


def test_a_missing_signal_stays_a_race_and_is_not_double_reported(tmp_path):
    """G2 already blames the producer for a dropped edge; the deadlock check must not pile on."""

    def mutate(data):
        del data["body"][2]["copy"]["signal"]

    diags = verify(tmp_path, mutate)
    assert codes(diags) == ["V-RACE"]
    assert "must signal 'C.full'" in diags[0].message


def test_existing_slot_discipline_checks_still_fire(tmp_path):
    def mutate(data):
        for step in loop_body(data)[:2]:
            del step["copy"]["wait"]

    assert codes(verify(tmp_path, mutate)) == ["V-RACE", "V-RACE"]


# ------------------------------------------------------------------ forward compatibility


class _NewBody(BaseModel):
    role: str
    src: str
    dst: str
    op: str
    wait: list[str] | None = None
    signal: list[str] | None = None


class _NewStep(BaseModel):
    """Stands in for a PKIR v0.2 step kind the verifier has never heard of."""

    reduce: _NewBody


def _with_new_step(tmp_path: Path, **fields):
    doc, lines = region(tmp_path)
    body = {"role": "mma", "src": "C[0 : tile.m, 0 : tile.n]", "dst": "C", "op": "add"}
    body.update(fields)
    doc.body.insert(3, _NewStep(reduce=_NewBody(**body)))
    return verify_region(doc, GROUP, DISPLAY, lines)


def test_unknown_step_kind_does_not_crash_and_stays_clean(tmp_path):
    assert _with_new_step(tmp_path, wait=["C.full"]) == []


def test_unknown_step_kind_gets_the_new_checks_generically(tmp_path):
    oob = _with_new_step(tmp_path, src="C[0 : 2*tile.m, 0 : tile.n]")
    assert codes(oob) == ["V-OOB"]
    assert oob[0].pointer == "/body/3/reduce/src"
    assert oob[0].message.startswith("reduce src slice")

    deadlock = _with_new_step(tmp_path, wait=["acc.full"])
    assert codes(deadlock) == ["V-DEADLOCK"]
    assert deadlock[0].pointer == "/body/3/reduce/wait"

    unknown_slot = _with_new_step(tmp_path, wait=["Z.full"])
    assert codes(unknown_slot) == ["V-OOB"]
    assert "unknown buffer 'Z'" in unknown_slot[0].message


def test_step_without_a_recognised_body_is_skipped(tmp_path):
    class _Empty(BaseModel):
        note: str | None = None

    doc, lines = region(tmp_path)
    doc.body.append(_Empty())
    assert verify_region(doc, GROUP, DISPLAY, lines) == []


def test_nested_loops_bound_the_inner_trip_range(tmp_path):
    """A loop nested inside the K loop must still have its trips carried into the slice check."""

    def mutate(data):
        inner = copy.deepcopy(data["body"][1])
        inner["for"]["var"] = "kj"
        inner["for"]["trips"] = "4"
        inner["for"]["body"] = [
            {
                "copy": {
                    "role": "load",
                    "src": "C[kj*tile.k : kj*tile.k + tile.k, 0 : tile.n]",
                    "dst": "C",
                }
            }
        ]
        loop_body(data).append(inner)

    diags = [d for d in verify(tmp_path, mutate) if d.code == "V-OOB"]
    assert len(diags) == 1
    assert diags[0].where["index"] == {"kj": 2}
    assert diags[0].pointer == "/body/1/for/body/3/for/body/0/copy/src"
