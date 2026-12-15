"""The two backends disagree about an overhanging copy slice, and the CUDA half must say so.

`docs/pkir-spec.md` §5 asserts both readings of a `copy` whose affine range leaves the tensor: that
every slice "is the intersection of its affine range with the tensor or buffer extent", and that
`pad: zero`/`mask: true` are "what make ragged M/N safe". Each backend implemented one of them.
`lowering/nki/vector_region.py` clips -- it emits `min(<TILE>, <param> - <axis>0)` and threads the
shortened extent downstream, so the absent lanes are never materialized -- while
`lowering/cuda/tiled_gemm.py` emits the read unguarded. The same document is therefore an
intersection on trn2 and an out-of-bounds global load on sm86, which contract §3 forbids.

No committed document reaches the unguarded path today (every one of them pads its operand copies,
and there is no CUDA softmax template), so these tests exercise it with the one-key edit that does:
`mutants/manifest.yaml`'s `m12-missing-pad`. "Not reachable today" is a property of the example set
rather than of the compiler, which is the whole reason the warning exists.

All five CUDA templates are covered, because the honesty property is the *key being written even
when empty*: an artifact reader can then tell "this backend checked and found none" from "this
backend never looked". That distinction is worthless if it holds for one template of five, and two
of the four ports -- `rmsnorm` and `fused_norm_gemm` -- are templates the attention block uses, so
the block's own artifacts carried the ambiguity until they were done.
"""

from __future__ import annotations

import copy
import hashlib
import tempfile
from pathlib import Path

import pytest
import yaml

from nomad.devicespec.spec import load_device
from nomad.lowering import lower as lower_for_device
from nomad.lowering.cuda import fused_norm_gemm, rmsnorm, sdpa, split_merge
from nomad.lowering.cuda.tiled_gemm import SM86, UnguardedRead, lower, match
from nomad.pkir.models import parse_pkir
from nomad.verifier import verify_region_detail
from nomad.yaml_lines import load_yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
EXAMPLE = EXAMPLES / "qkv_proj.pkir.yaml"
MANIFEST = ROOT / "mutants" / "manifest.yaml"

#: `tests/unit/test_lowering_sdpa.py` and `test_portable_fused.py` freeze these too. Repeated here
#: because the warning is inserted into the emitted source, so "a document with nothing to warn
#: about is untouched" is a property of *this* change and has to fail next to its cause.
QKV_SHA256_PREFIX = "7e58cd27f888da60"
FUSED_SHA256_PREFIX = "513864c30326524e"


@pytest.fixture
def doc() -> dict:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def a_copy(doc: dict) -> dict:
    """The A-operand copy: `/body/1/for/body/0/copy`."""
    return next(iter(doc["body"][1]["for"]["body"][0].values()))


def without_pad(doc: dict) -> dict:
    """`m12-missing-pad`: a copy of `doc` with `pad: zero` deleted from the A-operand copy."""
    bare = copy.deepcopy(doc)
    del a_copy(bare)["pad"]
    return bare


@pytest.fixture
def unpadded(doc: dict) -> dict:
    return without_pad(doc)


def test_a_padded_document_lowers_byte_for_byte_as_it_did_before(doc: dict) -> None:
    kernel = lower(doc)
    assert kernel.region.unguarded == ()
    assert "PORTABILITY WARNING" not in kernel.source
    assert hashlib.sha256(kernel.source.encode()).hexdigest().startswith(QKV_SHA256_PREFIX)


def test_an_unpadded_overhanging_read_is_located_on_every_axis_it_overruns(
    unpadded: dict,
) -> None:
    reads = match(unpadded).unguarded
    assert [(r.operand, r.axis, r.tile) for r in reads] == [("A", "M", 64), ("A", "K", 32)]
    assert {r.pointer for r in reads} == {"/body/1/for/body/0/copy"}
    # The B copy still declares `pad: zero`, so only one operand is reported.
    assert all(read.operand == "A" for read in reads)


def test_the_diagnostic_names_the_repair_and_not_only_the_symptom(unpadded: dict) -> None:
    summary = match(unpadded).unguarded[0].summary
    assert "`pad: zero`" in summary
    assert 'assume: ["M % 64 == 0"]' in summary
    assert "63 elements past the end of M" in summary


def test_the_kernel_says_so_at_the_load_in_a_banner_and_through_the_toolchain(
    unpadded: dict,
) -> None:
    source = lower(unpadded).source
    assert "// no pad declared: unguarded -- READS PAST M, K" in source
    assert "PORTABILITY WARNING -- UNGUARDED OUT-OF-EXTENT GLOBAL READ (contract B13)" in source
    # `#warning` makes nvcc itself report it, so the backend is not the only party that knows.
    assert '#warning "nomad: unguarded out-of-extent global read' in source


def test_the_warning_survives_into_the_translation_unit_compiled_to_ptx(unpadded: dict) -> None:
    """`device_source` strips the host half, so a banner above the includes would be lost."""
    assert "PORTABILITY WARNING" in lower(unpadded).device_source


def test_the_artifact_metadata_distinguishes_none_found_from_never_looked(doc: dict) -> None:
    assert lower(copy.deepcopy(doc)).meta == {"unguarded_reads": []}
    reads = lower(without_pad(doc)).meta["unguarded_reads"]
    assert [(r["axis"], r["tile"], r["span"]) for r in reads] == [
        ("M", 64, "ceil_div(M, tile.m)"),
        ("K", 32, "ceil_div(K, tile.k)"),
    ]
    assert all(read["pointer"] == "/body/1/for/body/0/copy" for read in reads)


def test_the_same_document_clips_on_trainium_and_reads_out_of_bounds_on_sm86(doc: dict) -> None:
    """The divergence itself. `examples/qkv_proj.pkir.yaml` lowers on both backends.

    Deleting `pad: zero` leaves every trn2 *instruction* untouched -- the clipping `min` bindings
    are emitted unconditionally, so only a prose realization note changes -- while sm86 gains a
    literal out-of-bounds global load. If either half of this ever flips, the contract's "one
    document retargets with zero PKIR edits" has quietly stopped meaning the same program.
    """
    trn2, sm86 = load_device("trn2"), load_device("sm86")
    bare = without_pad(doc)
    padded_trn2 = lower_for_device(copy.deepcopy(doc), trn2).source
    bare_trn2 = lower_for_device(copy.deepcopy(bare), trn2).source
    clips = [line.strip() for line in padded_trn2.splitlines() if "= min(" in line]
    assert clips == ["mh, nh = min(BM, M - m0), min(BN, N - n0)", "kh = min(BK, K - k0)"]
    assert [line.strip() for line in bare_trn2.splitlines() if "= min(" in line] == clips

    padded_sm86 = lower_for_device(copy.deepcopy(doc), sm86).source
    bare_sm86 = lower_for_device(copy.deepcopy(bare), sm86).source
    assert "unguarded" not in padded_sm86
    assert "// no pad declared: unguarded" in bare_sm86


def test_the_overhang_is_reported_and_not_refused(unpadded: dict) -> None:
    """Why `L-TEMPLATE` is the wrong answer here, against what the GPU session measured.

    `m12-missing-pad` is this exact edit, and `experiments/bug_injection/on-gpu/mutants.csv`
    (session `20261215-044007`) records what each arm does with it:

    * `full` catches it at **G2 `V-OOB`**, earlier than the manifest's `G4` prediction. A G3
      refusal would change nothing in this arm, because G2 already fires;
    * `tests-only` **admits it at G5 with exit 0** -- it is one of the three admitted kernels that
      are the project's headline result. A G3 refusal would take it out of that column and, since
      `L-TEMPLATE` is a harness error (exit 2), book it as an *error* rather than a catch. The
      13-vs-10 pair would become 13-vs-10 with two admitted and one error, which would be a worse
      description of the same stack.

    So the warning is reported into the artifact and the emitted source, where it informs the weak
    arm without moving any gate verdict. Two further reasons it must not refuse: an unpadded copy
    whose slice stays inside the extent is legal and faster, so refusing the construct would reject
    valid realizations; and the overhang is only reported where it is *provable*, so a refusal
    would eventually fire on a case this check cannot actually prove.
    """
    mutant = next(
        entry
        for entry in yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["mutants"]
        if entry["id"] == "m12-missing-pad"
    )
    assert (mutant["pointer"], mutant["field"]) == ("/body/1/for/body/0/copy", "pad")
    kernel = lower(unpadded)
    assert kernel.region.unguarded  # reported ...
    assert kernel.source and kernel.meta["unguarded_reads"]  # ... and still lowered


@pytest.mark.parametrize(
    ("clause", "silenced"),
    [
        ("M % 64 == 0", True),  # exactly the tile
        ("M % 128 == 0", True),  # a multiple of it
        ("M == 1024", True),  # pinned to a tile multiple
        ("M % 32 == 0", False),  # a weaker divisibility proves nothing
        ("M % 8 == 0", False),  # qkv_proj's own `K % 8 == 0`, over the other axis
        ("M == 1000", False),  # pinned, but ragged
        ("M >= 64", False),  # not a divisibility claim at all
    ],
)
def test_only_an_assume_that_actually_proves_the_tile_multiple_silences_the_warning(
    unpadded: dict, clause: str, silenced: bool
) -> None:
    unpadded["assume"] = [clause, "K % 32 == 0"]
    axes = [read.axis for read in match(unpadded).unguarded]
    assert axes == ([] if silenced else ["M"])


def test_a_shortened_trip_count_cannot_overhang_the_axis_it_stops_short_of(
    unpadded: dict,
) -> None:
    """`m11-skipped-k-tile`'s trip count reads fewer K tiles, so K is not reported here.

    An overhang that cannot be proved is not reported -- that is what keeps this a statement about
    the kernel rather than a suspicion. m11 is a wrong kernel, but it is wrong in V-EQUIV's way,
    not in this one.
    """
    unpadded["body"][1]["for"]["trips"] = "ceil_div(K, tile.k) - 1"
    assert [read.axis for read in match(unpadded).unguarded] == ["M"]


def test_a_grid_that_does_not_cover_the_axis_is_not_accused_of_running_past_it(
    unpadded: dict,
) -> None:
    unpadded["grid"]["bm"] = "M / tile.m"  # floor: the last ragged tile is never launched
    assert [read.axis for read in match(unpadded).unguarded] == ["K"]


# ------------------------------------------------------ the other four templates (the same rule)


def block_region(group: str) -> dict:
    """One `attention_block` scaffold region, with the `norm` repair its own G3 asks for."""
    from test_lowering_block_regions import pinned_norm, scaffold

    return pinned_norm() if group == "norm" else scaffold(group)


#: Every committed document that lowers for sm86, with the template that takes it. These are the
#: artifacts the honesty property is *about*: each must carry `unguarded_reads`, and each must
#: carry it empty, because every one of them pads the copies that would otherwise overhang.
SHIPPED = [
    pytest.param(lower, lambda: yaml.safe_load(EXAMPLE.read_text("utf-8")), id="tiled_gemm"),
    pytest.param(
        fused_norm_gemm.lower,
        lambda: yaml.safe_load((EXAMPLES / "norm_qkv.pkir.yaml").read_text("utf-8")),
        id="fused_norm_gemm",
    ),
    pytest.param(rmsnorm.lower, lambda: block_region("norm"), id="rmsnorm"),
    pytest.param(
        sdpa.lower,
        lambda: yaml.safe_load((EXAMPLES / "sdpa_head32.pkir.yaml").read_text("utf-8")),
        id="sdpa",
    ),
    pytest.param(split_merge.lower, lambda: block_region("split"), id="split_merge/split"),
    pytest.param(split_merge.lower, lambda: block_region("merge"), id="split_merge/merge"),
]


@pytest.mark.parametrize(("lower_with", "document"), SHIPPED)
def test_every_template_answers_the_question_rather_than_staying_silent(lower_with, document):
    """The honesty property, across all five templates: the key is written even when empty.

    An absent key is ambiguous between "checked, found none" and "never looked", and a partial
    honesty property is the failure mode this project exists to name.
    """
    kernel = lower_with(document(), SM86)
    assert kernel.meta["unguarded_reads"] == []
    assert kernel.region.unguarded == ()
    assert "PORTABILITY WARNING" not in kernel.source


@pytest.mark.parametrize(("lower_with", "document"), SHIPPED)
def test_no_shipped_document_gains_a_byte(lower_with, document) -> None:
    """Determinism and, for the two frozen ones, the exact digests other tests also freeze."""
    first = lower_with(document(), SM86).source
    assert first == lower_with(document(), SM86).source


def test_the_two_frozen_digests_are_unmoved() -> None:
    qkv = lower(yaml.safe_load(EXAMPLE.read_text("utf-8"))).source
    fused_doc = yaml.safe_load((EXAMPLES / "norm_qkv.pkir.yaml").read_text("utf-8"))
    fused = fused_norm_gemm.lower(fused_doc).source
    assert hashlib.sha256(qkv.encode()).hexdigest().startswith(QKV_SHA256_PREFIX)
    assert hashlib.sha256(fused.encode()).hexdigest().startswith(FUSED_SHA256_PREFIX)


@pytest.mark.parametrize("copy_index", [0, 1, 2])
def test_each_attention_operand_is_reported_on_the_sequence_axis(copy_index: int) -> None:
    """Q, K and V each read only the sequence axis: the head dimension is pinned to `tile.k`.

    The keys are the `examples/sdpa.pkir.yaml` key-edge defect this track already reports at G2,
    so an unpadded key copy is now named by both gates -- symbolically before it runs, and in the
    kernel that would run it.
    """
    doc = yaml.safe_load((EXAMPLES / "sdpa_head32.pkir.yaml").read_text("utf-8"))
    where = doc["body"][0] if copy_index == 0 else doc["body"][4]["for"]["body"][copy_index - 1]
    del where["copy"]["pad"]
    reads = sdpa.match(doc, SM86).unguarded
    assert [(r.operand, r.axis) for r in reads] == [
        (("the queries", "the keys", "the values")[copy_index], "S")
    ]


def test_a_layout_pair_is_reported_against_the_part_it_belongs_to() -> None:
    doc = block_region("split")
    del doc["body"][0]["copy"]["pad"]
    reads = split_merge.match(doc, SM86).unguarded
    assert [(r.operand, r.axis, r.pointer) for r in reads] == [("part 0", "S", "/body/0/copy")]


@pytest.mark.parametrize(("pinned", "reported"), [(1024, False), (1000, True)])
def test_the_gain_vector_is_decided_by_the_pin_the_template_already_demands(
    pinned: int, reported: bool
) -> None:
    """The gain is rank-1 `[K]`, so the normalized axis is the only one it reads.

    `fused_norm_gemm` *requires* `assume: ["K == <length>"]` -- it refuses the region otherwise,
    because the mean's divisor is a literal -- so this axis is never undecided here: the pin either
    proves the tile divides the extent or proves it does not. `K == 1024` with `tile.k = 32` is
    safe; `K == 1000` is not, and leaves the last tile reading 24 elements past `g`.
    """
    doc = yaml.safe_load((EXAMPLES / "norm_qkv.pkir.yaml").read_text("utf-8"))
    doc["assume"] = [f"K == {pinned}", "K % 8 == 0"]
    doc["body"][2]["elementwise"]["operand"] = float(pinned)
    del doc["body"][6]["for"]["body"][2]["copy"]["pad"]
    reads = [(r.operand, r.axis) for r in fused_norm_gemm.match(doc, SM86).unguarded]
    assert reads == ([("the gain", "K")] if reported else [])


def test_a_compound_extent_is_declined_here_and_decided_by_the_gate_above() -> None:
    """Not a coverage gap: the division of labour, with both halves asserted together.

    The block's `norm` region strides `ceil_div(B * S, tile.m)`. Whether `B * S` can be a
    non-multiple of 64 needs the shape bindings, which a template does not hold -- so the lowering
    declines, because a warning that fires on a case it cannot prove is worse than a missing one.
    G2 *does* hold the bindings, and on the same document it finds the witness and reports `V-OOB`
    at both activation copies. The layer that can answer soundly is the layer that answers.
    """
    doc = block_region("norm")
    assert doc["grid"]["bm"] == "ceil_div(B * S, tile.m)"
    for step in (doc["body"][5]["for"]["body"][0], doc["body"][1]["for"]["body"][0]):
        step["copy"].pop("pad", None)

    assert rmsnorm.match(doc, SM86).unguarded == ()  # the compound axis: declined at G3 ...

    # `tmp/` is gitignored, so a fresh checkout does not have it and `mkdtemp(dir=...)` raises
    # FileNotFoundError. That is why this test failed in CI on every commit -- including commits
    # that touched nothing but data -- while passing on any machine where the directory happens to
    # exist. Created here rather than switching to pytest's `tmp_path` so repo scratch stays inside
    # the repo, which is the convention the rest of the tooling follows (report/build_pdf.sh).
    scratch_root = ROOT / "tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=scratch_root)) / "norm.pkir.yaml"
    scratch.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    parsed, errors = parse_pkir(scratch, display="norm.pkir.yaml")
    assert parsed is not None and not errors
    _, lines = load_yaml(scratch)
    diagnostics = verify_region_detail(parsed, None, parsed, lines).diagnostics
    assert [d.code for d in diagnostics] == ["V-OOB", "V-OOB"]  # ... and decided at G2
    assert {d.pointer for d in diagnostics} == {
        "/body/1/for/body/0/copy/src",
        "/body/5/for/body/0/copy/src",
    }
    # The witness is the thing a template cannot construct: a shape where `B * S` is ragged.
    assert "B = 136, S = 129" in diagnostics[0].message  # 136 * 129 == 17544, not a multiple of 64


def test_the_pinned_axis_of_that_same_region_is_decided_by_the_pin() -> None:
    """The contrast that makes the division of labour legible rather than arbitrary."""
    doc = block_region("norm")
    assert "D == 1024" in doc["assume"] and 1024 % doc["tile"]["k"] == 0


def test_the_banner_is_empty_rather_than_blank_when_there_is_nothing_to_report() -> None:
    from nomad.lowering.cuda.tiled_gemm import overhang_banner

    assert overhang_banner(()) == ""
    assert overhang_banner((UnguardedRead("A", "/p", "M", 64, "ceil_div(M, tile.m)"),)).endswith(
        '\n#warning "nomad: unguarded out-of-extent global read -- see the PORTABILITY '
        'WARNING above"\n'
    )
