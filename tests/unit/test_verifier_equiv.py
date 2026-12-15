"""G2 symbolic equivalence (`V-EQUIV`) and the shape instantiation both G2 halves depend on.

Every region case starts from a normative example (`examples/qkv_proj.pkir.yaml` or
`examples/norm_qkv.pkir.yaml`), which must come back `agrees`, and mutates exactly one thing. The
clean cases carry most of the weight: a `V-EQUIV` that fires on a correct kernel -- or on a correct
kernel written in a *different but equivalent* spelling -- would reject every region this project
has, so the reassociation, re-commutation and alternative-spelling cases are tests of the gate
rather than of the examples.
"""

from __future__ import annotations

import copy
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import yaml

from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.pkir.models import PkirDoc, parse_pkir
from nomad.verifier import equivalence_report, shape_coverage, verify_equivalence
from nomad.verifier.equiv import DEFAULT_EPS, Algebra
from nomad.verifier.shapes import assume_literals, interior_candidates
from nomad.yaml_lines import LineMap, load_yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"

#: Device terms a G2 diagnostic may never name (agent-contract §7).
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

LINEAR_GRAPH: dict[str, Any] = {
    "graph": "qkv_proj",
    "params": ["M", "N", "K"],
    "assume": ["K % 8 == 0"],
    "tensors": {
        "X": {"shape": ["M", "K"], "dtype": "f16"},
        "W": {"shape": ["N", "K"], "dtype": "f16", "weight": True},
        "Y": {"shape": ["M", "N"], "dtype": "f16", "out": True},
    },
    "ops": [{"id": "qkv", "kind": "linear", "in": ["X", "W"], "out": ["Y"]}],
}

NORM_GEMM_GRAPH: dict[str, Any] = {
    "graph": "norm_qkv",
    "params": ["M", "N", "K"],
    "assume": ["K % 8 == 0"],
    "tensors": {
        "x": {"shape": ["M", "K"], "dtype": "f16"},
        "g": {"shape": ["K"], "dtype": "f16", "weight": True},
        "w_qkv": {"shape": ["N", "K"], "dtype": "f16", "weight": True},
        "h": {"shape": ["M", "K"], "dtype": "f16"},
        "qkv": {"shape": ["M", "N"], "dtype": "f16", "out": True},
    },
    "ops": [
        {"id": "norm", "kind": "rmsnorm", "in": ["x", "g"], "out": ["h"], "eps": 1.0e-6},
        {"id": "qkv", "kind": "linear", "in": ["h", "w_qkv"], "out": ["qkv"]},
    ],
}

SDPA_GRAPH: dict[str, Any] = {
    "graph": "attn",
    "params": ["B", "S", "D", "H"],
    "assume": ["D % H == 0"],
    "tensors": {
        "q": {"shape": ["B", "H", "S", "D / H"], "dtype": "f16"},
        "k": {"shape": ["B", "H", "S", "D / H"], "dtype": "f16"},
        "v": {"shape": ["B", "H", "S", "D / H"], "dtype": "f16"},
        "o": {"shape": ["B", "H", "S", "D / H"], "dtype": "f16", "out": True},
    },
    "ops": [{"id": "attn", "kind": "sdpa", "in": ["q", "k", "v"], "out": ["o"], "causal": False}],
}

ROWWISE_GRAPH: dict[str, Any] = {
    "graph": "rowwise",
    "params": ["M", "N"],
    "tensors": {
        "s": {"shape": ["M", "N"], "dtype": "f32"},
        "r": {"shape": ["M"], "dtype": "f32", "out": True},
    },
    # `softmax` so the pattern is one V-EQUIV does not cover: the point of the pair below is the
    # pad-neutrality path, which runs without any reference at all.
    "ops": [{"id": "rows", "kind": "softmax", "in": ["s"], "out": ["r"]}],
}

SOFTMAX_GRAPH: dict[str, Any] = {
    "graph": "sm",
    "params": ["M", "N"],
    "tensors": {
        "s": {"shape": ["M", "N"], "dtype": "f16"},
        "p": {"shape": ["M", "N"], "dtype": "f16", "out": True},
    },
    "ops": [{"id": "sm", "kind": "softmax", "in": ["s"], "out": ["p"]}],
}

CASES = {
    "qkv_proj": (LINEAR_GRAPH, "single", ["qkv"]),
    "norm_qkv": (NORM_GEMM_GRAPH, "norm_gemm", ["norm", "qkv"]),
    "sdpa": (SDPA_GRAPH, "single", ["attn"]),
    "sdpa_causal": (SDPA_GRAPH, "single", ["attn"]),
    "rowwise": (ROWWISE_GRAPH, "single", ["rows"]),
    "softmax": (SOFTMAX_GRAPH, "single", ["sm"]),
    "softmax_col": (SOFTMAX_GRAPH, "single", ["sm"]),
}


def _rowwise_doc(op: str) -> dict[str, Any]:
    """`exp` over a zero-padded tile, then one row-wise reduction, parametrized by the reduction.

    The `exp` is the whole point: it is what turns a padded zero into `exp(0) = 1`, so the padded
    lane reaches the reduction carrying something. `op: max` and `op: add` then differ by one word
    and by nothing else, so whichever way the pad check decides them, the reduction is the reason.
    """

    return {
        "pkir": 0,
        "kernel": "rowwise",
        "params": ["M", "N"],
        "tile": {"m": 4, "n": 4, "k": 1},
        "grid": {"bm": "ceil_div(M, tile.m)", "bn": "1"},
        "tensors": {
            "s": {"shape": ["M", "N"], "dtype": "f32"},
            "r": {"shape": ["M"], "dtype": "f32", "out": True},
        },
        "buffers": {
            "St": {"tier": "scratch", "shape": ["tile.m", "tile.n"], "dtype": "f32"},
            "rt": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
        },
        "roles": {"load": {"kind": "move"}, "vec": {"kind": "vector"}},
        "placement": {"default": {"workers": 1, "specialize": False}},
        "body": [
            {
                "copy": {
                    "role": "load",
                    "src": "s[bm*tile.m : bm*tile.m + tile.m, 0 : tile.n]",
                    "dst": "St",
                    "pad": "zero",
                }
            },
            {"elementwise": {"role": "vec", "src": "St", "dst": "St", "op": "exp"}},
            {"reduce": {"role": "vec", "src": "St", "dst": "rt", "op": op, "axis": "row"}},
            {
                "copy": {
                    "role": "store",
                    "src": "rt",
                    "dst": "r[bm*tile.m : bm*tile.m + tile.m]",
                    "mask": True,
                }
            },
        ],
    }


def report(kernel: str, mutate=None, *, rewrites: list[str] = (), doc: PkirDoc | None = None):
    """Run `V-EQUIV` over one example region, optionally mutated."""

    graph_data, pattern, ops = CASES[kernel]
    display = f"kernels/{kernel}.pkir.yaml"
    lines = LineMap()
    if doc is None:
        data = yaml.safe_load((EXAMPLES / f"{kernel}.pkir.yaml").read_text())
        if mutate is not None:
            mutate(data)
        doc = PkirDoc.model_validate(data)
    group = Group(id=doc.kernel, pattern=pattern, ops=ops, pkir=display)
    plan = PlanDoc.model_validate(
        {
            "plan": 0,
            "graph": graph_data["graph"],
            "groups": [group.model_dump()],
            "rewrites": [{"rule": rule} for rule in rewrites],
        }
    )
    graph = GraphDoc.model_validate(graph_data)
    result = equivalence_report(doc, group, graph, plan, display, lines)
    for diag in result.diagnostics:
        # agent-contract §7: bounded, located, device-free.
        assert diag.code == "V-EQUIV"
        assert len(diag.to_dict()["message"]) <= 300, diag.message
        assert diag.file == display
        assert diag.pointer.startswith("/body")
        assert diag.group == doc.kernel
        lowered = f"{diag.message} {diag.hint or ''}".lower()
        for word in VENDOR_WORDS:
            assert word not in lowered, f"V-EQUIV names a device term {word!r}: {diag.message}"
    return result


def loop(data: dict) -> dict:
    """The K loop of the canonical GEMM region."""

    return data["body"][1]["for"]


# ------------------------------------------------------------------ clean regions (no false alarm)


def test_the_canonical_gemm_region_computes_its_linear_reference() -> None:
    result = report("qkv_proj")
    assert result.status == "agrees", result.reason
    assert result.diagnostics == []
    assert result.instance is not None and result.instance["K"] >= 2 * 32  # two K-trips
    assert "not a proof for every shape" in result.reason


def test_the_fused_region_computes_its_norm_gemm_reference() -> None:
    """RMSNorm -> GEMM, with `eps` inside the `rsqrt` and the gain folded into the operand tile."""

    result = report("norm_qkv")
    assert result.status == "agrees", result.reason
    assert result.instance == {"M": 3, "N": 3, "K": 1024}  # `assume: K == 1024` is honoured


def test_a_dropped_slot_edge_is_not_an_equivalence_difference() -> None:
    """`m05`/`m06` are synchronization defects; the function the document denotes is unchanged."""

    for mutate in (
        lambda data: loop(data)["body"][2]["matmul"].pop("wait"),
        lambda data: data["body"][3]["copy"].pop("wait"),
    ):
        result = report("qkv_proj", mutate)
        assert result.status == "agrees", result.reason


def test_a_transposed_operand_is_an_equivalent_spelling_not_a_difference() -> None:
    """`layout transpose` + `transpose_b: false` computes `x @ w^T` too (portability §8).

    The same function by a different route: this is the case a layout check that matched on the
    document's literal spelling would reject, and the reason `transpose_b` is only reported when the
    declared layout is provably backwards.
    """

    def mutate(data: dict) -> None:
        data["buffers"]["Bt"] = {
            "tier": "shared",
            "shape": ["tile.k", "tile.n"],
            "dtype": "f16",
        }
        body = loop(data)["body"]
        body.insert(
            2,
            {
                "layout": {
                    "role": "mma",
                    "src": "B[kt]",
                    "dst": "Bt",
                    "kind": "transpose",
                    "perm": [1, 0],
                }
            },
        )
        body[3]["matmul"]["b"] = "Bt"
        body[3]["matmul"]["transpose_b"] = False

    result = report("qkv_proj", mutate)
    assert result.status == "agrees", result.reason


def test_a_predicate_that_holds_everywhere_is_not_a_difference() -> None:
    def mutate(data: dict) -> None:
        data["body"].insert(
            2,
            {
                "mask": {
                    "role": "mma",
                    "dst": "acc",
                    "index": ["qi", "qj"],
                    "where": "qi >= 0 && qj >= 0",
                    "value": 0.0,
                }
            },
        )

    assert report("qkv_proj", mutate).status == "agrees"


def test_a_rescale_by_one_is_not_a_difference() -> None:
    def mutate(data: dict) -> None:
        data["buffers"]["acc"]["carry"] = True
        data["body"].insert(
            2, {"rescale": {"role": "mma", "dst": "acc", "factor": 1.0, "axis": "row"}}
        )

    assert report("qkv_proj", mutate).status == "agrees"


# ------------------------------------------------------------------ real differences, located


def test_the_skipped_k_tile_mutant_is_caught_at_g2() -> None:
    """`m11-skipped-k-tile`: the one mutant the gate stack leaves to G4, decided statically.

    The K loop runs one trip short, so the accumulation drops the last K-tile. Every slot edge is
    intact, every extent is legal and the trip count is a legal affine expression, so nothing before
    a reference comparison can see it -- and on a host with no GPU, G4 cannot run at all.
    """

    def mutate(data: dict) -> None:
        loop(data)["trips"] = "ceil_div(K, tile.k) - 1"

    result = report("qkv_proj", mutate)
    assert result.status == "differs", result.reason
    assert len(result.diagnostics) == 1
    diag = result.diagnostics[0]
    assert diag.code == "V-EQUIV"
    assert diag.where is not None and diag.where["tensor"] == "Y"
    # The dropped contribution is the second K-tile: 32 products of the 64 the reference sums.
    assert "32 terms" in diag.message
    assert "X[0,32]" in diag.message and "W[0,32]" in diag.message


def test_the_non_transposed_weight_mutant_is_caught_at_g2() -> None:
    """`m09-no-transpose`: a `[N, K]` weight read as `[K, N]` is not the reference's contraction."""

    def mutate(data: dict) -> None:
        loop(data)["body"][2]["matmul"]["transpose_b"] = False

    result = report("qkv_proj", mutate)
    assert result.status == "differs", result.reason
    diag = result.diagnostics[0]
    assert diag.pointer.endswith("/matmul/transpose_b")
    assert diag.where is not None and diag.where["transpose_b"] is False


def test_a_scaled_operand_is_caught() -> None:
    """A halved operand tile: legal everywhere, and wrong by a rational factor the check names."""

    def mutate(data: dict) -> None:
        loop(data)["body"].insert(
            2,
            {
                "elementwise": {
                    "role": "mma",
                    "src": "A[kt]",
                    "dst": "A[kt]",
                    "op": "scale",
                    "operand": 0.5,
                }
            },
        )

    result = report("qkv_proj", mutate)
    assert result.status == "differs", result.reason
    assert "1/2" in result.diagnostics[0].message


def test_eps_outside_the_rsqrt_is_caught() -> None:
    """`rsqrt(mean) + eps` against `rsqrt(mean + eps)`: the bug class opaque `rsqrt` exists for.

    `exp` and `rsqrt` are opaque *and injective*, so differing arguments are a differing value; this
    is decided, not guessed, and the message reports how far apart the two arguments are.
    """

    def mutate(data: dict) -> None:
        body = data["body"]
        add_eps = body.pop(3)  # `elementwise {src: sq, dst: sq, op: add, operand: 1e-6}`
        assert add_eps["elementwise"]["op"] == "add", add_eps
        assert body[3]["elementwise"]["op"] == "rsqrt", body[3]
        add_eps["elementwise"]["src"] = "inv"  # eps now lands *after* the rsqrt, not inside it
        add_eps["elementwise"]["dst"] = "inv"
        body.insert(4, add_eps)

    result = report("norm_qkv", mutate)
    assert result.status == "differs", result.reason
    assert "rsqrt" in result.diagnostics[0].message


def test_a_mean_divisor_that_is_not_the_normalized_extent_is_caught() -> None:
    """The region divides the row sum of squares by a literal; a wrong literal is a wrong mean."""

    def mutate(data: dict) -> None:
        divisor = data["body"][2]["elementwise"]
        assert divisor["op"] == "div" and divisor["operand"] == 1024.0, divisor
        divisor["operand"] = 1.0  # no longer the pinned normalized extent

    result = report("norm_qkv", mutate)
    assert result.status == "differs", result.reason
    assert "the argument of rsqrt differs" in result.diagnostics[0].message


def test_an_unwritten_output_element_is_caught() -> None:
    """A grid that does not cover the output leaves elements holding whatever was in memory."""

    def mutate(data: dict) -> None:
        data["assume"] = ["K % 8 == 0", "M == 200"]  # pin M above one tile ...
        data["grid"]["bm"] = "1"  # ... while the grid launches a single row block

    result = report("qkv_proj", mutate)
    assert result.status == "differs", result.reason
    assert "never writes" in result.diagnostics[0].message
    assert result.diagnostics[0].where is not None
    assert result.diagnostics[0].where["index"][0] >= 64


# ------------------------------------------------------------------------- the repair it names


def _mean_divisor_is_not_the_extent(data: dict) -> None:
    divisor = data["body"][2]["elementwise"]
    assert divisor["op"] == "div" and divisor["operand"] == 1024.0, divisor
    data["assume"] = ["K % 8 == 0"]  # the fused scaffold's own spelling: axis left unpinned
    divisor["operand"] = 1.0


def _drops_the_last_k_tile(data: dict) -> None:
    loop(data)["trips"] = "ceil_div(K, tile.k) - 1"


def _halves_the_operand_tile(data: dict) -> None:
    loop(data)["body"].insert(
        2,
        {
            "elementwise": {
                "role": "mma",
                "src": "A[kt]",
                "dst": "A[kt]",
                "op": "scale",
                "operand": 0.5,
            }
        },
    )


def _reads_the_weight_the_other_way_round(data: dict) -> None:
    loop(data)["body"][2]["matmul"]["transpose_b"] = False


def _leaves_an_output_element_unwritten(data: dict) -> None:
    data["assume"] = ["K % 8 == 0", "M == 200"]
    data["grid"]["bm"] = "1"


REPAIRS = (
    ("norm_qkv", _mean_divisor_is_not_the_extent, 'declaring `assume: ["K == <length>"]`'),
    ("qkv_proj", _drops_the_last_k_tile, "a trip or a tile of the contracted axis"),
    ("qkv_proj", _halves_the_operand_tile, "a factor of 2 is missing"),
    ("qkv_proj", _reads_the_weight_the_other_way_round, "declare transpose_b: true here"),
    ("qkv_proj", _leaves_an_output_element_unwritten, "widen `grid`"),
)


@pytest.mark.parametrize(("kernel", "mutate", "clause"), REPAIRS)
def test_every_difference_names_the_edit_that_closes_it(kernel, mutate, clause) -> None:
    """A residual is evidence; the repair clause is the next step. §7 wants both, in one message.

    The G3 `L-TEMPLATE` this check now pre-empts for the unpinned RMSNorm divisor ended by naming
    its own repair, and a stricter diagnostic that is harder to act on would be a bad trade. So the
    clause has to survive `Diagnostic`'s 300-character cut *in the message*, not only in the hint:
    `_fit` shortens the symbolic residual until both fit, and `Algebra.render`'s `(n terms)` marker
    keeps the shortened residual honest about how much it elided.
    """

    result = report(kernel, mutate)
    assert result.status == "differs", result.reason
    diag = result.diagnostics[0]
    packed = diag.to_dict()
    assert clause in packed["message"], packed["message"]
    # Not merely present: present *after* truncation, which is what the agent actually reads.
    assert packed["message"].endswith(diag.where["repair"]), packed["message"]
    # And the hint leads with it, so it survives even when the message had to cut the residual.
    assert packed["hint"].startswith(diag.where["repair"]), packed["hint"]


def test_a_truncated_residual_still_says_how_much_it_elided() -> None:
    """Shortening the evidence to fit the repair must not quietly shorten the *claim*.

    `m11` drops 32 of 64 products. However few of them the message has room to print, it still has
    to say that 32 terms exist, or a reader would take the printed prefix for the whole residual.
    """

    result = report("qkv_proj", _drops_the_last_k_tile)
    message = result.diagnostics[0].to_dict()["message"]
    assert "(32 terms)" in message, message
    assert message.count("W[0,3") >= 1, message  # some of the omitted products, located


def test_the_repair_clause_is_only_claimed_when_the_residual_proves_it() -> None:
    """`Algebra.repair` is three equality tests over canonical expressions, not a guess.

    An arbitrary residual -- here one element perturbed by a single unrelated product -- fits none
    of the shapes, so no clause is appended rather than a plausible-sounding one.
    """

    alg = Algebra()
    want = alg.total(
        [alg.mul(alg.element("x", (0, k)), alg.element("w", (0, k))) for k in range(4)]
    )
    unrelated = alg.add(want, alg.mul(alg.element("x", (9, 9)), alg.element("w", (9, 9))))
    assert alg.repair(unrelated, want, {"K": 4}) is None
    # ... while a clean rational multiple of it is named.
    assert "1/2x" in (alg.repair(alg.mul(want, alg.const(Fraction(1, 2))), want, {"K": 4}) or "")


def test_the_named_extent_is_omitted_when_two_parameters_share_the_value() -> None:
    """Naming the wrong axis to divide by is worse than naming none (`Algebra._named_extent`)."""

    alg = Algebra()
    assert alg._named_extent(Fraction(64), {"D": 64, "S": 8}) == "D"
    assert alg._named_extent(Fraction(64), {"D": 64, "S": 64}) is None
    assert alg._named_extent(Fraction(1, 2), {"D": 64}) is None


# ------------------------------------------------- pad neutrality, which needs no reference


def _ragged_contracted_axis(data: dict) -> None:
    """Pin `K` to 40 against `tile.k` 32, so the second trip pads 24 of its 32 lanes."""

    data["assume"] = ["K % 8 == 0", "K == 40"]


def test_zero_padding_a_contracted_axis_is_neutral() -> None:
    """The false-positive guard that makes the `sdpa` report credible: padding a GEMM's `K`.

    `pad: zero` over a ragged contracted axis is correct and common -- the padded operand lane
    multiplies to zero and adds nothing to the accumulator -- so a check that flagged it would be
    useless. The lane is still *tainted* here (it is the image of a column of `X` that does not
    exist); taint alone is never a report, and the product being the constant zero is what makes it
    neutral. If this ever fires, the pad check has become a pad *ban*.
    """

    result = report("qkv_proj", _ragged_contracted_axis)
    assert result.status == "agrees", result.reason
    assert result.diagnostics == []
    # And the padding was genuinely exercised at this shape, so the agreement means something.
    assert result.pad_neutral is not None, result.declined


def test_zero_padding_the_rmsnorm_sum_of_squares_is_neutral() -> None:
    """The same guard one step harder: the padded lane is squared before it is summed.

    `0 * 0` is still `0`, so the row sum of squares is unaffected -- which is the whole reason a
    fused RMSNorm may pad a ragged normalized axis. It is also exactly one `exp` away from the
    `sdpa` defect: there the padded lane reaches the sum as `exp(0 - m)`, which is not zero.
    """

    def mutate(data: dict) -> None:
        data["assume"] = ["K % 8 == 0", "K == 40"]
        divisor = data["body"][2]["elementwise"]
        assert divisor["op"] == "div", divisor
        divisor["operand"] = 40.0  # the mean must divide by the extent it now normalizes over

    result = report("norm_qkv", mutate)
    assert result.status == "agrees", result.reason
    assert result.pad_neutral is not None, result.declined


def _no_key_edge_mask(data: dict) -> None:
    """The pre-fix spelling of `examples/sdpa.pkir.yaml`: drop the mask on the ragged key edge.

    Located by step *kind*, not by index: the document gained an `elementwise` score scale ahead of
    the mask when the attention scale landed, which shifted every index below it by one. A literal
    `loop[4]` silently became the scale step.
    """

    loop = data["body"][4]["for"]["body"]
    masks = [i for i, step in enumerate(loop) if next(iter(step)) == "mask"]
    assert len(masks) == 1, masks
    assert loop[masks[0]]["mask"]["dst"] == "Sc", loop[masks[0]]
    del loop[masks[0]]


def test_a_padded_key_reaching_the_softmax_denominator_is_caught() -> None:
    """The defect a G4 difftest at a ragged shape found, decided statically instead.

    A key past `S` reads as zeros under `pad: zero` and therefore scores exactly `0.0`, so
    `exp(0 - m)` lands in the softmax denominator of *every* query row. The store's `mask: true` is
    on the query axis and cannot undo it: it zeroes padded output rows, while the contamination
    arrives along the reduction axis. G1 and G2 were both clean on this spelling.

    Note what the check does NOT need: any reference for `sdpa`. It asks only whether a valid
    output element depends on a source position the caller never supplied, which is a property of
    the region's own index maps -- and that is what lets it reach a class `_compare` cannot.
    """

    result = report("sdpa", _no_key_edge_mask)
    assert result.status == "differs", result.reason
    diag = result.diagnostics[0]
    assert diag.where is not None
    assert diag.where["tensor"] == "o"
    # The blame lands on the DENOMINATOR, and names what the padded lane contributes to it.
    assert "reduce op: add" in diag.where["absorbed_at"], diag.where
    assert diag.where["contributes"].startswith("exp("), diag.where
    assert "/reduce" in diag.pointer, diag.pointer


def test_a_contaminated_row_max_is_not_reported_because_softmax_is_shift_invariant() -> None:
    """The second soundness rule: only ADDITIVE mixing is a violation.

    A row `max` over padded zeros is contaminated in exactly the same sense as the denominator --
    `max(valid, 0)` is not `max(valid)` -- but softmax is invariant to the constant it subtracts,
    so the value it feeds is unchanged and reporting it would be a false positive. The guard is the
    same one `_compare` already applies for a different reason: `max` is not injective.

    One program, one word changed, so the rule is the only difference between the two arms.
    """

    neutral = report("rowwise", doc=PkirDoc.model_validate(_rowwise_doc("max")))
    assert neutral.status == "skipped", neutral.reason
    assert neutral.pad_neutral is not None, neutral.declined
    summed = report("rowwise", doc=PkirDoc.model_validate(_rowwise_doc("add")))
    assert summed.status == "differs", summed.reason
    assert summed.diagnostics[0].where["padded_lane"].startswith("St["), summed.diagnostics[0].where


def test_a_mask_on_the_ragged_edge_launders_the_padding() -> None:
    """How a region *excuses* a ragged edge, and the check recognizing it rather than nagging.

    `examples/sdpa.pkir.yaml` carries an explicit `mask` on the key edge writing `-.inf`, and
    `exp(-inf + finite) = 0` exactly, so the masked lane contributes nothing. A masked lane also
    stops being the image of anything, because the document chose its value: that is the one line
    in `set_flags` that turns this from a complaint into a verified fix.

    `sdpa_causal` needs no such step -- its predicate already excludes every key index above the
    query index, and a key past `S` is above every valid query -- which this also confirms.
    """

    for kernel in ("sdpa", "sdpa_causal"):
        result = report(kernel)
        assert result.status == "skipped", result.reason
        # Equivalence is still undecided for an attention group, and says so ...
        assert "V-EQUIV decides" in result.reason
        # ... while the narrower question that *is* decidable was decided.
        assert result.pad_neutral is not None, result.declined
        assert "no `pad: zero` lane reaches an additive accumulation" in result.reason


@pytest.mark.parametrize("example", ["softmax", "softmax_col"])
def test_the_pad_the_softmax_regions_are_missing_is_not_a_pad_they_should_have(example) -> None:
    """Adding `pad: zero` to silence these documents' `V-OOB` is itself a reportable defect.

    `tests/unit/test_lowering_block_regions.py` refuses that repair for three measured reasons; this
    is the same conclusion reached symbolically rather than by replay, which is why it is worth
    having twice. The decisive one is that `pad` is one `Literal["zero"] | None` per `copy`, not one
    per axis: licensing the ragged *strided* axis -- where zero is neutral, because the padded lanes
    are whole fictitious rows, each its own softmax, that no valid row's reduction ever reads --
    also licenses the ragged *reduced* axis, where a zero lane enters a valid row's sum as
    `exp(0 - m)`. That is the `examples/sdpa.pkir.yaml` key-edge defect exactly.

    Note *where* the blame lands: the denominator, not the row max, which is contaminated too and
    deliberately exempt.
    """

    def add_the_pad(data: dict) -> None:
        assert "pad" not in data["body"][0]["copy"], "the document is supposed to lack it"
        data["body"][0]["copy"]["pad"] = "zero"

    result = report(example, add_the_pad)
    assert result.status == "differs", result.reason
    where = result.diagnostics[0].where
    assert where["tensor"] == "p"
    assert "reduce op: add" in where["absorbed_at"], where
    assert where["contributes"].startswith("exp("), where


def test_an_instance_that_never_pads_does_not_claim_the_padding_is_sound() -> None:
    """`pad_neutral` is `None` unless a `pad: zero` read actually fell outside an extent.

    A tile-aligned shape exercises no padding at all, so it proves nothing about the ragged path,
    and saying otherwise would be the same false-clean as an un-instantiated witness set.
    """

    def tile_aligned(data: dict) -> None:
        data["assume"] = ["K % 8 == 0", "M == 64", "N == 64", "K == 64"]

    result = report("qkv_proj", tile_aligned)
    assert result.status == "agrees", result.reason
    assert result.pad_neutral is None


# ------------------------------------------------------------------ skips, which are never passes


def test_an_attention_region_skips_rather_than_being_judged() -> None:
    """Softmax subtracts the row max, which uninterpreted `exp` cannot see as an identity."""

    result = report("sdpa")
    assert result.status == "skipped"
    assert "sdpa" in result.reason
    assert result.diagnostics == []


def test_a_region_missing_the_group_boundary_skips() -> None:
    """`examples/rmsnorm.pkir.yaml` declares no gain, so its boundary is G1's business, not ours."""

    doc, diags = parse_pkir(EXAMPLES / "rmsnorm.pkir.yaml")
    assert doc is not None and diags == []
    graph = GraphDoc.model_validate(
        {
            "graph": "rmsnorm",
            "params": ["M", "K"],
            "tensors": {
                "x": {"shape": ["M", "K"], "dtype": "f16"},
                "g": {"shape": ["K"], "dtype": "f16", "weight": True},
                "y": {"shape": ["M", "K"], "dtype": "f16", "out": True},
            },
            "ops": [{"id": "norm", "kind": "rmsnorm", "in": ["x", "g"], "out": ["y"]}],
        }
    )
    group = Group(id="rmsnorm", pattern="single", ops=["norm"], pkir="kernels/rmsnorm.pkir.yaml")
    plan = PlanDoc.model_validate({"plan": 0, "graph": "rmsnorm", "groups": [group.model_dump()]})
    result = equivalence_report(doc, group, graph, plan, group.pkir, LineMap())
    assert result.status == "skipped"
    assert "'g'" in result.reason and "S-CAPABILITY" in result.reason


def test_a_plan_that_declares_a_rewrite_skips() -> None:
    """A rewrite transforms the group's inputs on the host; this check models no such transform."""

    result = report("qkv_proj", rewrites=["fold_attn_scale"])
    assert result.status == "skipped"
    assert "fold_attn_scale" in result.reason


def test_a_missing_pad_declines_the_ragged_instance_instead_of_passing_it() -> None:
    """`m12-missing-pad`: the ragged probe is declined (that fact is `V-OOB`'s), not swallowed."""

    def mutate(data: dict) -> None:
        loop(data)["body"][0]["copy"].pop("pad")

    result = report("qkv_proj", mutate)
    assert result.declined, "the declined instance must be recorded, not dropped"
    assert any("pad: zero" in reason for reason in result.declined)
    # It still agrees where it *can* be interpreted, and says which shape that was.
    assert result.status == "agrees"
    assert "tile aligned" in result.reason


def test_a_missing_mask_declines_the_ragged_instance_instead_of_passing_it() -> None:
    def mutate(data: dict) -> None:
        data["body"][3]["copy"].pop("mask")

    result = report("qkv_proj", mutate)
    assert any("mask: true" in reason for reason in result.declined)


def test_a_predicate_that_holds_nowhere_is_a_difference() -> None:
    def mutate(data: dict) -> None:
        data["body"].insert(
            2,
            {
                "mask": {
                    "role": "mma",
                    "dst": "acc",
                    "index": ["qi", "qj"],
                    "where": "qi < 0",
                    "value": 0.0,
                }
            },
        )

    assert report("qkv_proj", mutate).status == "differs"


def test_a_difference_carrying_a_max_is_declined_rather_than_reported() -> None:
    """`max` is commutative and idempotent but not injective, so it decides nothing on its own.

    Clamping the accumulator at zero really does change the function, and the check still declines
    to say so: `max(a, a + 1)` and `a + 1` are the same function spelled two ways, and there is no
    sound way to tell that case from this one with `max` left opaque.
    """

    def mutate(data: dict) -> None:
        data["body"].insert(
            2,
            {
                "elementwise": {
                    "role": "mma",
                    "src": "acc",
                    "dst": "acc",
                    "op": "max",
                    "operand": 0.0,
                }
            },
        )

    result = report("qkv_proj", mutate)
    assert result.status == "skipped", result.reason
    assert "not injective" in result.reason


def test_a_difference_carrying_two_opaque_factors_is_declined_rather_than_reported() -> None:
    """The paper's third declared incompleteness, asserted as a *consequence* and not a degree.

    `test_transcendentals_are_injective_and_opaque` pins `opaque_degree` itself; this pins what the
    degree is *for*. `rsqrt(acc) * rsqrt(acc)` is a real difference from the linear reference and
    the check still declines it, because settling it needs `rsqrt(Q)*rsqrt(Q) = 1/Q` -- an identity
    mixing a transcendental with the polynomial part, which uninterpreted comparison does not know.
    A skip is never a pass (agent-contract §7), so the difference is not lost, only deferred to G4.
    """

    def mutate(data: dict) -> None:
        data["body"].insert(
            2,
            {"elementwise": {"role": "mma", "src": "acc", "dst": "acc", "op": "rsqrt"}},
        )
        data["body"].insert(
            3,
            {
                "elementwise": {
                    "role": "mma",
                    "src": "acc",
                    "dst": "acc",
                    "op": "mul",
                    "operand": "acc",
                }
            },
        )

    result = report("qkv_proj", mutate)
    assert result.status == "skipped", result.reason
    assert "opaque" in result.reason, result.reason
    assert not result.diagnostics, "a skip must not also report the difference it declined to judge"


def test_overlapping_in_place_rectangles_are_declined() -> None:
    """A step whose source and destination are shifted views of one buffer has no element order."""

    def mutate(data: dict) -> None:
        data["body"].insert(
            3,
            {
                "copy": {
                    "role": "mma",
                    "src": "C[0 : tile.m - 1, 0 : tile.n]",
                    "dst": "C[1 : tile.m, 0 : tile.n]",
                }
            },
        )

    result = report("qkv_proj", mutate)
    assert result.status == "skipped", result.reason
    assert "overlapping" in result.reason


def test_a_rescale_by_two_is_a_difference() -> None:
    def mutate(data: dict) -> None:
        data["buffers"]["acc"]["carry"] = True
        data["body"].insert(
            2, {"rescale": {"role": "mma", "dst": "acc", "factor": 2.0, "axis": "row"}}
        )

    assert report("qkv_proj", mutate).status == "differs"


def test_verify_equivalence_returns_only_diagnostics() -> None:
    """The gate-facing entry point: a list, empty for both `agrees` and `skipped`."""

    graph = GraphDoc.model_validate(LINEAR_GRAPH)
    doc, _ = parse_pkir(EXAMPLES / "qkv_proj.pkir.yaml")
    assert doc is not None
    group = Group(id="qkv_proj", pattern="single", ops=["qkv"], pkir="kernels/qkv_proj.pkir.yaml")
    plan = PlanDoc.model_validate({"plan": 0, "graph": "qkv_proj", "groups": [group.model_dump()]})
    _, lines = load_yaml(EXAMPLES / "qkv_proj.pkir.yaml")
    assert verify_equivalence(doc, group, graph, plan, group.pkir, lines) == []


def test_the_located_diagnostic_names_a_real_line(tmp_path: Path) -> None:
    """With a real line map the pointer resolves to the step that wrote the differing element."""

    data = yaml.safe_load((EXAMPLES / "qkv_proj.pkir.yaml").read_text())
    loop(data)["trips"] = "ceil_div(K, tile.k) - 1"
    path = tmp_path / "qkv_proj.pkir.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    doc, diags = parse_pkir(path, display="kernels/qkv_proj.pkir.yaml")
    assert doc is not None and diags == []
    _, lines = load_yaml(path)
    graph = GraphDoc.model_validate(LINEAR_GRAPH)
    group = Group(id="qkv_proj", pattern="single", ops=["qkv"], pkir="kernels/qkv_proj.pkir.yaml")
    plan = PlanDoc.model_validate({"plan": 0, "graph": "qkv_proj", "groups": [group.model_dump()]})
    found = verify_equivalence(doc, group, graph, plan, group.pkir, lines)
    assert len(found) == 1
    assert found[0].line > 1, "the diagnostic must name the step's own line"


# ------------------------------------------------------------------ the exact algebra itself


def test_accumulation_is_compared_modulo_associativity_and_commutativity() -> None:
    """`(a+b)+c == a+(b+c)` and `a*b == b*a`, by construction, not by a tolerance."""

    alg = Algebra()
    a, b, c = (alg.element("x", (index,)) for index in range(3))
    assert alg.add(alg.add(a, b), c) == alg.add(a, alg.add(b, c))
    assert alg.mul(a, b) == alg.mul(b, a)
    assert alg.add(a, b) == alg.add(b, a)
    # A sum of products is a multiset of products, whatever order it is built in.
    left = alg.total([alg.mul(a, b), alg.mul(b, c), alg.mul(a, c)])
    right = alg.total([alg.mul(c, a), alg.mul(a, b), alg.mul(c, b)])
    assert left == right


def test_rational_coefficients_are_exact() -> None:
    """A tenth plus two tenths is three tenths, which no float arithmetic would agree with."""

    alg = Algebra()
    x = alg.element("x", (0,))
    tenth = alg.mul(x, alg.const(Fraction(1, 10)))
    assert alg.add(alg.add(tenth, tenth), tenth) == alg.mul(x, alg.const(Fraction(3, 10)))
    assert 0.1 + 0.1 + 0.1 != 0.3  # the float the comparison deliberately does not use


def test_transcendentals_are_injective_and_opaque() -> None:
    alg = Algebra()
    x, y = alg.element("x", (0,)), alg.element("x", (1,))
    assert alg.apply("rsqrt", x) == alg.apply("rsqrt", x)
    assert alg.apply("rsqrt", x) != alg.apply("rsqrt", y)
    assert alg.apply("rsqrt", x) != alg.apply("exp", x)
    # `rsqrt(x) * rsqrt(x)` is degree 2 in opaque factors, which the comparison declines to judge.
    assert alg.opaque_degree(alg.mul(alg.apply("rsqrt", x), alg.apply("rsqrt", x))) == 2
    assert alg.opaque_degree(alg.mul(alg.apply("rsqrt", x), y)) == 1
    assert alg.opaque_degree(alg.mul(x, y)) == 0


def test_the_epsilon_matches_the_reference_block() -> None:
    """The local constant exists only so G2 does not import torch; it must not drift."""

    from nomad.reference.block import DEFAULT_EPS as REFERENCE_EPS

    assert DEFAULT_EPS == REFERENCE_EPS


# ------------------------------------------------------------------ shape instantiation


def region(name: str) -> PkirDoc:
    doc, diags = parse_pkir(EXAMPLES / f"{name}.pkir.yaml")
    assert doc is not None and diags == [], [diag.message for diag in diags]
    return doc


def test_an_assume_equality_pins_the_witness_instead_of_emptying_it() -> None:
    """`K == 1024` matches no value of the two-tile ladder, and used to yield zero witnesses.

    Zero witnesses silently disables the tensor-extent half of `V-OOB` and the slot-credit half of
    `V-DEADLOCK`, so the region came back clean because nothing had looked at it.
    """

    coverage = shape_coverage(region("norm_qkv"))
    assert coverage.pinned == {"K": 1024}
    assert coverage.instantiated
    assert all(witness["K"] == 1024 for witness in coverage.witnesses)
    assert coverage.reason is None


def test_a_region_bounded_below_its_tile_still_instantiates() -> None:
    """`assume: ["N <= 128"]` on a 128-wide tile admits no two-tile shape at all."""

    coverage = shape_coverage(region("softmax"))
    assert coverage.instantiated and coverage.widened
    assert all(witness["N"] <= 128 for witness in coverage.witnesses)


def test_a_bounded_axis_is_probed_strictly_inside_its_bound_and_not_only_at_it() -> None:
    """A generator that probes only the boundary is a false-clean machine.

    `assume: ["M <= 128"]` on a 128-wide tile has one boundary value, `M = 128` -- and that is
    exactly the value at which the axis fills the tile, so no lane of it is padded and no ragged
    edge exists. Probing only the literal therefore reports clean on precisely the defect the
    widening exists to find; `softmax_col.pkir.yaml` needed `M == 64` pinned by hand before its
    reduced-axis overhang was visible at all. Same failure mode as the pin that used to hide the
    `Gs.free` deadlock, reached from the other side.
    """

    coverage = shape_coverage(region("softmax_col"))
    assert coverage.instantiated and coverage.widened
    values = {witness["M"] for witness in coverage.witnesses}
    assert values & {64, 127}, values  # strictly inside the bound, where the overhang shows
    assert all(value <= 128 for value in values), values
    # And the interior witness is what makes the *reduced* axis's overhang reportable: without it
    # the only witnesses sit at M = 128, where axis 0 of the load slice does not overhang at all.
    assert any(value < 128 for value in values), values


def test_interior_candidates_keeps_the_boundary_as_well() -> None:
    """Inside values are added, not substituted: a region may only be legal at its own bound."""

    data = yaml.safe_load((EXAMPLES / "softmax.pkir.yaml").read_text())
    doc = PkirDoc.model_validate(data)
    assert assume_literals(doc) == (128,)
    assert interior_candidates(doc) == (64, 127, 128)


def test_an_uninstantiable_region_says_so_instead_of_looking_clean() -> None:
    data = yaml.safe_load((EXAMPLES / "qkv_proj.pkir.yaml").read_text())
    data["assume"] = ["K % 8 == 0", "M == K + 1", "M % 8 == 0"]  # no shape satisfies both
    coverage = shape_coverage(PkirDoc.model_validate(data))
    assert not coverage.instantiated
    assert coverage.reason is not None
    assert "V-OOB" in coverage.reason and "V-DEADLOCK" in coverage.reason
    assert coverage.as_dict()["unchecked"] == coverage.reason


def test_the_ladder_is_unchanged_for_a_region_that_already_had_witnesses() -> None:
    """The widening is a fallback: a region the ladder already serves keeps its own witness set."""

    coverage = shape_coverage(region("qkv_proj"))
    assert not coverage.widened
    assert len(coverage.witnesses) == 18
    assert all(witness["K"] % 8 == 0 for witness in coverage.witnesses)


def test_region_verification_carries_the_coverage_alongside_the_diagnostics() -> None:
    from nomad.verifier import verify_region_detail

    doc = region("qkv_proj")
    group = Group(id="qkv_proj", pattern="single", ops=["qkv"], pkir="kernels/qkv_proj.pkir.yaml")
    _, lines = load_yaml(EXAMPLES / "qkv_proj.pkir.yaml")
    detail = verify_region_detail(doc, group, group.pkir, lines)
    assert detail.diagnostics == []
    assert detail.coverage.instantiated
    recorded = detail.as_dict()
    assert recorded["codes"] == []
    assert recorded["shapes"]["instantiated"] is True
    assert "unchecked" not in recorded["shapes"]


def test_every_example_region_is_either_clean_or_explains_itself() -> None:
    """No example may come back clean *and* uninstantiated: that combination is the false clean."""

    for path in sorted(EXAMPLES.glob("*.pkir.yaml")):
        doc, diags = parse_pkir(path)
        assert doc is not None and diags == [], path.name
        coverage = shape_coverage(doc)
        assert coverage.instantiated, f"{path.name}: {coverage.reason}"


def test_mutating_an_example_does_not_mutate_the_file() -> None:
    """The mutation helper works on a copy; a test that edited `examples/` would be a disaster."""

    before = (EXAMPLES / "qkv_proj.pkir.yaml").read_text()
    data = yaml.safe_load(before)
    copy.deepcopy(data)["tile"]["m"] = 1
    assert (EXAMPLES / "qkv_proj.pkir.yaml").read_text() == before
