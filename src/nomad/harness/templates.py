"""Scaffold PKIR documents for plan groups.

One template per region shape the IR can express, each named after the normative example it is
taken from, each emitting the *group's own* boundary tensors so a scaffold never fails G1 for
bookkeeping:

|group|template|example|
|---|---|---|
|``single`` over ``linear``|tiled GEMM|``examples/qkv_proj.pkir.yaml``|
|``norm_gemm`` (``rmsnorm`` -> ``linear``)|fused RMSNorm -> GEMM|``examples/norm_qkv.pkir.yaml``|
|``single`` over ``rmsnorm``|two-pass RMSNorm with the gain|``examples/rmsnorm.pkir.yaml``|
|``single`` over ``layout``|staged head split / merge|index maps, agent-contract §4|
|``single`` over ``sdpa``|online softmax|``examples/sdpa.pkir.yaml``|
|``attention`` (``layout``->``sdpa``->``layout``)|online softmax, split/merge folded in|same|

A pattern no template covers still gets the schema-valid skeleton.

**What a scaffold is and is not.** It is a *starting point to edit*: a document that parses, that
declares the group's boundary, and that G1 and G2 accept, so the first thing the agent sees is the
region's real structure rather than a schema complaint. It is not a kernel claimed to be correct.
Three gaps are visible in the emitted document. Two are deliberate -- the mean divisor and the head
templates' ``tile.k``, both pinned by nothing the document contains, so declining to guess is the
honest answer. The third was filed here as deliberate and **was not**; it is kept in place, marked,
because the justification written here is what let it survive:

* the RMSNorm mean divisor is a literal, which is only sound while ``assume`` pins the normalized
  axis; when the graph states that axis symbolically the scaffold leaves it unpinned and G3 reports
  a located ``L-TEMPLATE`` at the operand (same rule as the fused template). **This placeholder is
  deliberate, not a gap waiting to be filled.** The graph states the axis as a *parameter* (``D``
  for the attention block), not as an integer, and ``task.yaml`` binds that parameter per shape --
  ``block_v0`` binds ``D`` to 1024 *and* to 256. There is therefore no literal the scaffold could
  write that is correct for the task, and no ``assume: ["D == n"]`` that is true at every binding.
  Writing one anyway would hand the agent a document that is silently wrong at one of its own
  shapes instead of loudly incomplete at G3, so the scaffold writes a value no shape can satisfy and
  lets the lowering locate it. When the graph *does* state the axis as an integer -- a graph
  ingested at fixed shapes -- ``extent`` is not ``None`` and both the operand and the ``assume`` are
  filled in, which is the path to take if this ever needs to be right by construction. The real fix
  is a schema one (a parameter-valued ``elementwise`` operand, or a ``mean`` reduce op) and is
  recorded as a v0.4 item, because it widens what every backend matches against;
* **(not a deliberate gap -- a defect, recorded here because this docstring is what justified it.)**
  The SDPA region scored ``Q.K^T`` **unscaled**, and the reason given was that a symbolic head
  dimension left the scaffold unable to write ``1/sqrt(D/H)``. That reasoning is **false**: in this
  region the head dimension *is* ``tile.k``, and the emitted host entry refuses any other value
  (``TORCH_CHECK(HD == BK)``), so ``1/sqrt(tile.k)`` is a document-*internal* constant owing nothing
  to a shape binding. The omission cost 153,543 of 157,696 elements at G4 -- unscaled scores make
  the softmax nearly one-hot, so the region returns about one row of ``V`` where the reference
  averages 77. Do not file this with the divisor and ``tile.k`` below: those are pinned by nothing
  and refusing is correct, this one was pinned by the document itself all along
  (``docs/blockers.md`` B13 draws the line). **Repaired:** ``_sdpa_doc`` now emits an
  ``elementwise`` scale of ``1/sqrt(tile.k)`` on the score tile, before the row max, and the same
  measurement over the same inputs reports 0 of 157,696 outside tolerance. The catalog's
  ``fold_attn_scale`` is **not** an alternative repair and never was: ``graph/rewrites.py`` sets
  ``attn_scale_folded`` and nothing reads it, so the rule performs no transform -- and anything that
  starts consuming it must remove this step, or the scores get scaled twice;
* the head templates (``attention``, ``split``, ``merge``) are scaffolded **64 wide**, because in
  them ``tile.k`` *is* the head dimension and a symbolic ``D / H`` cannot be resolved without a
  shape binding the scaffold path does not receive. That is right at ``block_v0``'s first binding
  and must be narrowed by hand at its second; the emitted host entry refuses loudly rather than
  computing something wrong. See ``_tile_k`` for why deriving it is ill-posed rather than merely
  unplumbed, and ``docs/blockers.md`` B13 for the shared root cause.

Every template above except the v0.1 tiled GEMM is written device-independently -- portable tier
*roles* and the reserved ``default`` placement key -- so retargeting them edits no PKIR
(contract §3). That now includes the **fused** ``norm_gemm`` region, which is the strongest form of
experiment E3: a multi-op region, not only a plain GEMM, retargets for one file changed and zero
PKIR edits. The tiled GEMM and the uncovered-pattern skeleton still key ``placement`` by device
name, which is what ``nomad scaffold`` emits for a v0.1 document and what the experiment's
``as-scaffolded`` arm measures the cost of.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.graph.static import group_inputs, group_outputs
from nomad.pkir.models import PkirDoc

#: dtypes a PKIR tensor can declare. A graph tensor outside this set has no PKIR spelling, so the
#: templates decline the group rather than guess one.
_PKIR_DTYPES = frozenset({"f16", "f32"})


def _names(graph: GraphDoc, plan: PlanDoc, group: Group) -> tuple[str, str, str]:
    inputs = group_inputs(graph, plan, group)
    outputs = group_outputs(graph, plan, group)
    activation = inputs[0] if inputs else "x"
    weight = inputs[1] if len(inputs) > 1 else "w"
    out = outputs[0] if outputs else "y"
    return activation, weight, out


def _gemm_doc(activation: str, weight: str, out: str, kernel: str, device: str) -> dict[str, Any]:
    return {
        "pkir": 0,
        "kernel": kernel,
        "params": ["M", "N", "K"],
        "assume": ["K % 8 == 0"],
        "tensors": {
            activation: {"shape": ["M", "K"], "dtype": "f16"},
            weight: {"shape": ["N", "K"], "dtype": "f16"},
            out: {"shape": ["M", "N"], "dtype": "f16", "out": True},
        },
        "tile": {"m": 64, "n": 64, "k": 32},
        "grid": {"bm": "ceil_div(M, tile.m)", "bn": "ceil_div(N, tile.n)"},
        "roles": {"load": {"kind": "move"}, "mma": {"kind": "matrix"}},
        "buffers": {
            "A": {
                "tier": "shared",
                "shape": ["tile.m", "tile.k"],
                "dtype": "f16",
                "stages": 2,
                "stride": ["tile.k + 8", 1],
            },
            "B": {
                "tier": "shared",
                "shape": ["tile.n", "tile.k"],
                "dtype": "f16",
                "stages": 2,
                "stride": ["tile.k + 8", 1],
            },
            "acc": {"tier": "register", "shape": ["tile.m", "tile.n"], "dtype": "f32"},
            "C": {
                "tier": "shared",
                "shape": ["tile.m", "tile.n"],
                "dtype": "f32",
                "stride": ["tile.n + 4", 1],
            },
        },
        "placement": {
            device: {
                "warps": 4,
                "specialize": False,
                "warp_tile": {"mma": ["tile.m / 2", "tile.n / 2"]},
            }
        },
        "body": [
            {"fill": {"role": "mma", "dst": "acc", "value": 0.0}},
            {
                "for": {
                    "var": "kt",
                    "trips": "ceil_div(K, tile.k)",
                    "body": [
                        {
                            "copy": {
                                "role": "load",
                                "src": (
                                    f"{activation}[bm*tile.m : bm*tile.m + tile.m, "
                                    "kt*tile.k : kt*tile.k + tile.k]"
                                ),
                                "dst": "A[kt]",
                                "pad": "zero",
                                "async": True,
                                "wait": ["A.free"],
                                "signal": ["A.full"],
                            }
                        },
                        {
                            "copy": {
                                "role": "load",
                                "src": (
                                    f"{weight}[bn*tile.n : bn*tile.n + tile.n, "
                                    "kt*tile.k : kt*tile.k + tile.k]"
                                ),
                                "dst": "B[kt]",
                                "pad": "zero",
                                "async": True,
                                "wait": ["B.free"],
                                "signal": ["B.full"],
                            }
                        },
                        {
                            "matmul": {
                                "role": "mma",
                                "acc": "acc",
                                "a": "A[kt]",
                                "b": "B[kt]",
                                "transpose_b": True,
                                "wait": ["A.full", "B.full"],
                                "signal": ["A.free", "B.free"],
                            }
                        },
                    ],
                }
            },
            {"copy": {"role": "mma", "src": "acc", "dst": "C", "signal": ["C.full"]}},
            {
                "copy": {
                    "role": "load",
                    "src": "C",
                    "dst": f"{out}[bm*tile.m : bm*tile.m + tile.m, bn*tile.n : bn*tile.n + tile.n]",
                    "cast": "f16",
                    "mask": True,
                    "wait": ["C.full"],
                }
            },
        ],
    }


def _norm_names(graph: GraphDoc, plan: PlanDoc, group: Group) -> tuple[str, str, str, str]:
    """``(activation, gain, weight, out)`` of a ``rmsnorm`` -> ``linear`` group's boundary."""
    inputs = group_inputs(graph, plan, group)
    outputs = group_outputs(graph, plan, group)
    activation = inputs[0] if inputs else "x"
    gain = inputs[1] if len(inputs) > 1 else "g"
    weight = inputs[2] if len(inputs) > 2 else "w"
    out = outputs[0] if outputs else "y"
    return activation, gain, weight, out


def _norm_eps(graph: GraphDoc, group: Group) -> float:
    """The ``rmsnorm`` op's own ``eps``. Never defaulted silently when the graph states one."""
    for op_id in group.ops:
        op = graph.op(op_id)
        if op.kind == "rmsnorm":
            eps = getattr(op, "eps", None)
            if eps is not None:
                return float(eps)
    return 1.0e-6


def _norm_extent(graph: GraphDoc, activation: str) -> int | None:
    """The activation's normalized axis, when the graph declares it as an integer."""
    shape = graph.tensors[activation].shape if activation in graph.tensors else []
    last = shape[-1] if shape else None
    return int(last) if isinstance(last, int) else None


def _norm_gemm_doc(
    activation: str,
    gain: str,
    weight: str,
    out: str,
    kernel: str,
    *,
    eps: float,
    extent: int | None,
) -> dict[str, Any]:
    """The fused RMSNorm -> GEMM region of ``examples/norm_qkv.pkir.yaml``, renamed for a group.

    ``extent`` pins the normalized axis. PKIR v0.2 cannot name the parameter ``K`` as an
    ``elementwise`` operand, so the mean divisor has to be a literal, and a literal is only sound
    while an ``assume`` pins that axis -- which the fused template checks and emits as a host-side
    check. When the graph does not state the axis as an integer the scaffold leaves it unpinned,
    and G3 reports a located ``L-TEMPLATE`` at the operand telling the agent what to add. That is
    a starting point to edit, not a kernel claimed to be correct.

    Takes **no device name**: like the other v0.2/v0.3 templates it writes portable tier roles and
    the reserved ``default`` placement key, so a scaffolded fused region retargets with zero PKIR
    edits (contract §3). That is the fused arm of experiment E3, and it is why the parameter the
    v0.1 ``_gemm_doc`` still takes is absent here.
    """
    assume = ["K % 8 == 0"] if extent is None else [f"K == {extent}", "K % 8 == 0"]
    return {
        "pkir": 0,
        "kernel": kernel,
        "params": ["M", "N", "K"],
        "assume": assume,
        "tensors": {
            activation: {"shape": ["M", "K"], "dtype": "f16"},
            gain: {"shape": ["K"], "dtype": "f16"},
            weight: {"shape": ["N", "K"], "dtype": "f16"},
            out: {"shape": ["M", "N"], "dtype": "f16", "out": True},
        },
        "tile": {"m": 64, "n": 64, "k": 32},
        "grid": {"bm": "ceil_div(M, tile.m)", "bn": "ceil_div(N, tile.n)"},
        "roles": {
            "load": {"kind": "move"},
            "vec": {"kind": "vector"},
            "mma": {"kind": "matrix"},
        },
        "buffers": {
            "Xs": {
                "tier": "scratch",
                "shape": ["tile.m", "tile.k"],
                "dtype": "f16",
                "stages": 2,
                "stride": ["tile.k + 8", 1],
            },
            "A": {
                "tier": "scratch",
                "shape": ["tile.m", "tile.k"],
                "dtype": "f16",
                "stride": ["tile.k + 8", 1],
            },
            "B": {
                "tier": "scratch",
                "shape": ["tile.n", "tile.k"],
                "dtype": "f16",
                "stages": 2,
                "stride": ["tile.k + 8", 1],
            },
            "Gs": {"tier": "scratch", "shape": ["tile.k"], "dtype": "f16"},
            "sq": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "inv": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "sqt": {"tier": "register", "shape": ["tile.m"], "dtype": "f32"},
            "Xsq": {"tier": "register", "shape": ["tile.m", "tile.k"], "dtype": "f32"},
            "rs": {"tier": "register", "shape": ["tile.m", "tile.k"], "dtype": "f32"},
            "gt": {"tier": "register", "shape": ["tile.m", "tile.k"], "dtype": "f32"},
            "st": {"tier": "register", "shape": ["tile.m", "tile.k"], "dtype": "f32"},
            "acc": {"tier": "accumulator", "shape": ["tile.m", "tile.n"], "dtype": "f32"},
            "C": {
                "tier": "scratch",
                "shape": ["tile.m", "tile.n"],
                "dtype": "f32",
                "stride": ["tile.n + 4", 1],
            },
        },
        "placement": {
            "default": {
                "workers": 4,
                "specialize": False,
                "worker_tile": {"unit": ["tile.m / 2", "tile.n / 2"]},
            }
        },
        "body": [
            {"fill": {"role": "vec", "dst": "sq", "value": 0.0}},
            {
                "for": {
                    "var": "ks",
                    "trips": "ceil_div(K, tile.k)",
                    "body": [
                        {
                            "copy": {
                                "role": "load",
                                "src": (
                                    f"{activation}[bm*tile.m : bm*tile.m + tile.m, "
                                    "ks*tile.k : ks*tile.k + tile.k]"
                                ),
                                "dst": "Xs[ks]",
                                "pad": "zero",
                                "async": True,
                                "wait": ["Xs.free"],
                                "signal": ["Xs.full"],
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "Xs[ks]",
                                "dst": "Xsq",
                                "op": "mul",
                                "operand": "Xs[ks]",
                                "wait": ["Xs.full"],
                            }
                        },
                        {
                            "reduce": {
                                "role": "vec",
                                "src": "Xsq",
                                "dst": "sqt",
                                "op": "add",
                                "axis": "row",
                                "init": 0.0,
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "sqt",
                                "dst": "sq",
                                "op": "add",
                                "operand": "sq",
                                "signal": ["Xs.free"],
                            }
                        },
                    ],
                }
            },
            {
                "elementwise": {
                    "role": "vec",
                    "src": "sq",
                    "dst": "sq",
                    "op": "div",
                    # `1.0` is a deliberate placeholder, not an unfinished default: a symbolic
                    # normalized axis has no literal that is right for every shape binding of the
                    # task (`block_v0` binds `D` to 1024 *and* 256; `qkv_v0` binds `K` to three
                    # values), so the scaffold declines to guess and G3 locates it at this field.
                    # See the module docstring for why that is better than filling it in.
                    "operand": float(extent) if extent is not None else 1.0,
                }
            },
            {
                "elementwise": {
                    "role": "vec",
                    "src": "sq",
                    "dst": "sq",
                    "op": "add",
                    "operand": eps,
                }
            },
            {
                "elementwise": {
                    "role": "vec",
                    "src": "sq",
                    "dst": "inv",
                    "op": "rsqrt",
                    "signal": ["inv.full"],
                }
            },
            {"fill": {"role": "mma", "dst": "acc", "value": 0.0}},
            {
                "for": {
                    "var": "kt",
                    "trips": "ceil_div(K, tile.k)",
                    "body": [
                        {
                            "copy": {
                                "role": "load",
                                "src": (
                                    f"{activation}[bm*tile.m : bm*tile.m + tile.m, "
                                    "kt*tile.k : kt*tile.k + tile.k]"
                                ),
                                "dst": "Xs[kt]",
                                "pad": "zero",
                                "async": True,
                                "wait": ["Xs.free"],
                                "signal": ["Xs.full"],
                            }
                        },
                        {
                            "copy": {
                                "role": "load",
                                "src": (
                                    f"{weight}[bn*tile.n : bn*tile.n + tile.n, "
                                    "kt*tile.k : kt*tile.k + tile.k]"
                                ),
                                "dst": "B[kt]",
                                "pad": "zero",
                                "async": True,
                                "wait": ["B.free"],
                                "signal": ["B.full"],
                            }
                        },
                        {
                            "copy": {
                                "role": "load",
                                "src": f"{gain}[kt*tile.k : kt*tile.k + tile.k]",
                                "dst": "Gs",
                                "pad": "zero",
                                "wait": ["Gs.free"],
                                "signal": ["Gs.full"],
                            }
                        },
                        {
                            "broadcast": {
                                "role": "vec",
                                "src": "inv",
                                "dst": "rs",
                                "axis": "row",
                                "wait": ["inv.full"],
                            }
                        },
                        {
                            "broadcast": {
                                "role": "vec",
                                "src": "Gs",
                                "dst": "gt",
                                "axis": "col",
                                "wait": ["Gs.full"],
                                # `Gs` is unstaged, so it carries one `free` credit that the
                                # `kt` copy above re-acquires every trip. This broadcast is its
                                # only consumer, so it must release the credit or the second
                                # trip blocks forever. Dropping this `signal` is a real
                                # deadlock that `V-DEADLOCK` reports at every shape the region
                                # admits, its own `assume: K == 1024` pin included: the witness
                                # generator derives shapes that *satisfy* an equality rather
                                # than probing a fixed two-tile ladder (`verifier/shapes.py`).
                                # An earlier note here said the pin hid it; that stopped being
                                # true when the generator was fixed.
                                "signal": ["Gs.free"],
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "gt",
                                "dst": "st",
                                "op": "mul",
                                "operand": "rs",
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "Xs[kt]",
                                "dst": "A",
                                "op": "mul",
                                "operand": "st",
                                "wait": ["Xs.full", "A.free"],
                                "signal": ["A.full", "Xs.free"],
                            }
                        },
                        {
                            "matmul": {
                                "role": "mma",
                                "acc": "acc",
                                "a": "A",
                                "b": "B[kt]",
                                "transpose_b": True,
                                "wait": ["A.full", "B.full"],
                                "signal": ["A.free", "B.free"],
                            }
                        },
                    ],
                }
            },
            {"copy": {"role": "mma", "src": "acc", "dst": "C", "signal": ["C.full"]}},
            {
                "copy": {
                    "role": "load",
                    "src": "C",
                    "dst": f"{out}[bm*tile.m : bm*tile.m + tile.m, bn*tile.n : bn*tile.n + tile.n]",
                    "cast": "f16",
                    "mask": True,
                    "wait": ["C.full"],
                }
            },
        ],
    }


# --------------------------------------------------------------- v0.2 / v0.3 region templates


def _boundary_tensors(graph: GraphDoc, plan: PlanDoc, group: Group) -> dict[str, Any] | None:
    """The group's boundary tensors, with the graph's own shapes and dtypes.

    ``None`` when the graph declares a dtype PKIR has no spelling for: a scaffold that renamed it
    to ``f16`` would be a silent guess about the region's numerics. Inputs come first, in group
    input order, and every group output carries ``out: true`` -- which is exactly what G1's
    boundary check compares against (``pkir/static.py:_check_boundary``).
    """

    inputs = group_inputs(graph, plan, group)
    outputs = group_outputs(graph, plan, group)
    tensors: dict[str, Any] = {}
    for name in inputs + [name for name in outputs if name not in inputs]:
        decl = graph.tensors[name]
        if decl.dtype not in _PKIR_DTYPES:
            return None
        tensors[name] = {"shape": list(decl.shape), "dtype": decl.dtype}
        if name in outputs:
            tensors[name]["out"] = True
    return tensors


def _int_or_none(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _tile_k(head_dim: Any) -> int | None:
    """``tile.k`` for a head-dimension axis: the axis itself when the graph states it as an int.

    ``None`` means "this template declines the group": a concrete head dimension that is not a
    multiple of 8 would give the staged f16 tiles a row stride off ``copy_engines.chunk_bytes``,
    and emitting a document G1 rejects for its padding is worse than emitting the skeleton.

    **A symbolic head dimension gets 64, and that is a decision, not a default.** In the head
    templates ``tile.k`` *is* the head dimension, so this value is load-bearing rather than a free
    tile choice -- but a symbolic axis (``D / H``) cannot be resolved without a shape binding, and
    the scaffold path deliberately does not receive one. Deriving it would not help even if it did:
    ``block_v0`` binds two shapes with two *different* head dimensions (``D=1024, H=16`` -> 64 and
    ``D=256, H=8`` -> 32), so there is no single value to derive and whichever was picked would be
    wrong at the other binding. 64 is the normative example's own width and is right at the first
    binding; at the second the agent must narrow it, and the emitted host entry says so --
    ``TORCH_CHECK(DH == BK, ...)`` names ``Dh == tile.k`` and the module to read. G4 turns that into
    a failing row for that binding alone (``difftest/groups.py::_run_case``: "a crash is a result,
    not an error"), so the first binding still reports, and nothing is silently wrong.

    See ``docs/blockers.md`` B13: this is the same frozen-schema limitation as the RMSNorm mean
    divisor -- one PKIR document is pinned to one shape binding -- reached by a different route.
    """

    extent = _int_or_none(head_dim)
    if extent is None:
        return 64
    return extent if extent > 0 and extent % 8 == 0 else None


@dataclass(frozen=True)
class _HeadSpace:
    """The four axes of a ``b h s d`` tensor, as PKIR expressions over the graph's own params.

    The entries are whatever the graph wrote -- the names ``B``/``H``/``S``/``D / H`` for the
    symbolic block graph, plain integers for a graph ingested at fixed shapes -- so every index map
    below is built from the document and never from an assumed naming convention.
    """

    batch: str
    heads: str
    seq: str
    head_dim: str
    tile_k: int


def _head_space(shape: list[Any]) -> _HeadSpace | None:
    """Read a ``[batch, heads, seq, head_dim]`` tensor shape, or ``None`` if it is not one."""

    if len(shape) != 4:
        return None
    tile_k = _tile_k(shape[3])
    if tile_k is None:
        return None
    batch, heads, seq, head_dim = (str(part) for part in shape)
    return _HeadSpace(batch, heads, seq, head_dim, tile_k)


def _head_slice(space: _HeadSpace, tensor: str, rows: str, count: str) -> str:
    """One (batch, head) plane's tile of a ``b h s d`` tensor, as ``examples/sdpa.pkir.yaml``.

    ``bn`` indexes (batch, head) jointly, decoded as ``bn / H`` and ``bn % H``; the head dimension
    is the whole ``tile.k``.
    """

    batch = f"bn / {space.heads}"
    head = f"bn % {space.heads}"
    return (
        f"{tensor}[{batch} : {batch} + 1, {head} : {head} + 1, "
        f"{rows} : {rows} + {count}, 0 : tile.k]"
    )


def _flat_slice(space: _HeadSpace, tensor: str, rows: str, count: str, part: int = 0) -> str:
    """The same tile of a flattened ``(b s) (t h d)`` tensor: the head split as an index map.

    Row ``(b, s)`` is ``b * S + s`` and column ``(t, h, d)`` is ``(t * H + h) * head_dim + d``, so
    part ``t`` of head ``bn % H`` starts at ``(bn % H + t * H) * tile.k``. This is what
    agent-contract §4 means by a boundary layout becoming an index map: the PKIR ``layout`` step
    re-ranks a buffer's own axes, which cannot express a split whose parts are a whole ``D`` apart
    in the source tensor.
    """

    row = f"(bn / {space.heads}) * {space.seq} + {rows}"
    head = f"bn % {space.heads}" if part == 0 else f"bn % {space.heads} + {part} * {space.heads}"
    col = f"({head}) * tile.k"
    return f"{tensor}[{row} : {row} + {count}, {col} : {col} + tile.k]"


def _rmsnorm_doc(
    activation: str,
    gain: str,
    out: str,
    kernel: str,
    *,
    tensors: dict[str, Any],
    params: list[str],
    assume: list[str],
    rows: str,
    cols: str,
    eps: float,
    extent: int | None,
) -> dict[str, Any]:
    """``examples/rmsnorm.pkir.yaml``, plus the gain the graph's ``rmsnorm`` op applies.

    Two passes over the normalized axis: pass one accumulates the row sum of squares in f32, then
    ``eps`` goes *inside* the ``rsqrt`` (the obligation the op reference states), and pass two
    re-stages the activation, broadcasts the row scale and the gain over the tile, and stores the
    product rounded to f16 exactly once. ``extent`` pins the mean divisor; see the module docstring
    for why an unpinned one is left for G3 to locate.
    """

    tile_k = "tile.k"
    trips = f"ceil_div({cols}, tile.k)"
    return {
        "pkir": 0,
        "kernel": kernel,
        "params": params,
        "assume": assume,
        "tensors": tensors,
        "tile": {"m": 64, "n": 1, "k": 32},
        "grid": {"bm": f"ceil_div({rows}, tile.m)", "bn": "1"},
        "roles": {"load": {"kind": "move"}, "vec": {"kind": "vector"}},
        "buffers": {
            "Xs": {
                "tier": "scratch",
                "shape": ["tile.m", tile_k],
                "dtype": tensors[activation]["dtype"],
                "stages": 2,
                "stride": ["tile.k + 8", 1],
            },
            "Gs": {"tier": "scratch", "shape": [tile_k], "dtype": tensors[gain]["dtype"]},
            "Xsq": {"tier": "scratch", "shape": ["tile.m", tile_k], "dtype": "f32"},
            "sqt": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "sq": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "inv": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "rs": {"tier": "scratch", "shape": ["tile.m", tile_k], "dtype": "f32"},
            "gt": {"tier": "scratch", "shape": ["tile.m", tile_k], "dtype": "f32"},
            "st": {"tier": "scratch", "shape": ["tile.m", tile_k], "dtype": "f32"},
            "H": {"tier": "scratch", "shape": ["tile.m", tile_k], "dtype": "f32"},
        },
        # One worker: a chain of lane-wise ops over one tile has no parallel decomposition to
        # place, and no matmul to give a worker tile. The agent widens it.
        "placement": {"default": {"workers": 1, "specialize": False}},
        "body": [
            {"fill": {"role": "vec", "dst": "sq", "value": 0.0}},
            {
                "for": {
                    "var": "ks",
                    "trips": trips,
                    "body": [
                        {
                            "copy": {
                                "role": "load",
                                "src": (
                                    f"{activation}[bm*tile.m : bm*tile.m + tile.m, "
                                    "ks*tile.k : ks*tile.k + tile.k]"
                                ),
                                "dst": "Xs[ks]",
                                "pad": "zero",
                                "async": True,
                                "wait": ["Xs.free"],
                                "signal": ["Xs.full"],
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "Xs[ks]",
                                "dst": "Xsq",
                                "op": "mul",
                                "operand": "Xs[ks]",
                                "wait": ["Xs.full"],
                            }
                        },
                        {
                            "reduce": {
                                "role": "vec",
                                "src": "Xsq",
                                "dst": "sqt",
                                "op": "add",
                                "axis": "row",
                                "init": 0.0,
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "sqt",
                                "dst": "sq",
                                "op": "add",
                                "operand": "sq",
                                "signal": ["Xs.free"],
                            }
                        },
                    ],
                }
            },
            {
                "elementwise": {
                    "role": "vec",
                    "src": "sq",
                    "dst": "sq",
                    "op": "div",
                    # `1.0` is a deliberate placeholder, not an unfinished default: a symbolic
                    # normalized axis has no literal that is right for every shape binding of the
                    # task (`block_v0` binds `D` to 1024 *and* 256; `qkv_v0` binds `K` to three
                    # values), so the scaffold declines to guess and G3 locates it at this field.
                    # See the module docstring for why that is better than filling it in.
                    "operand": float(extent) if extent is not None else 1.0,
                }
            },
            {
                "elementwise": {
                    "role": "vec",
                    "src": "sq",
                    "dst": "sq",
                    "op": "add",
                    "operand": eps,
                }
            },
            {
                "elementwise": {
                    "role": "vec",
                    "src": "sq",
                    "dst": "inv",
                    "op": "rsqrt",
                    "signal": ["inv.full"],
                }
            },
            {
                "for": {
                    "var": "kt",
                    "trips": trips,
                    "body": [
                        {
                            "copy": {
                                "role": "load",
                                "src": (
                                    f"{activation}[bm*tile.m : bm*tile.m + tile.m, "
                                    "kt*tile.k : kt*tile.k + tile.k]"
                                ),
                                "dst": "Xs[kt]",
                                "pad": "zero",
                                "async": True,
                                "wait": ["Xs.free"],
                                "signal": ["Xs.full"],
                            }
                        },
                        {
                            "copy": {
                                "role": "load",
                                "src": f"{gain}[kt*tile.k : kt*tile.k + tile.k]",
                                "dst": "Gs",
                                "pad": "zero",
                                "signal": ["Gs.full"],
                            }
                        },
                        {
                            "broadcast": {
                                "role": "vec",
                                "src": "inv",
                                "dst": "rs",
                                "axis": "row",
                                "wait": ["inv.full"],
                            }
                        },
                        {
                            "broadcast": {
                                "role": "vec",
                                "src": "Gs",
                                "dst": "gt",
                                "axis": "col",
                                "wait": ["Gs.full"],
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "gt",
                                "dst": "st",
                                "op": "mul",
                                "operand": "rs",
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "Xs[kt]",
                                "dst": "H",
                                "op": "mul",
                                "operand": "st",
                                "wait": ["Xs.full"],
                            }
                        },
                        {
                            "copy": {
                                "role": "load",
                                "src": "H",
                                "dst": (
                                    f"{out}[bm*tile.m : bm*tile.m + tile.m, "
                                    "kt*tile.k : kt*tile.k + tile.k]"
                                ),
                                "cast": "f16",
                                "mask": True,
                                "signal": ["Xs.free"],
                            }
                        },
                    ],
                }
            },
        ],
    }


def _layout_doc(
    space: _HeadSpace,
    flat: str,
    heads: list[str],
    kernel: str,
    *,
    tensors: dict[str, Any],
    params: list[str],
    assume: list[str],
    to_heads: bool,
) -> dict[str, Any]:
    """The head split (``to_heads``) or merge: one staged tile move per head tensor.

    ``split`` reads part ``t`` of the flattened ``(b s) (t h d)`` tensor and writes the ``b h s d``
    one; ``merge`` is the same move in reverse. Each pair stages through one scratch tile so the
    move is a copy the backend can realize with its own engine, and the re-indexing lives entirely
    in the two slices (``_flat_slice``). Reads ``pad: zero`` and writes ``mask: true``, so the
    ragged last tile of a sequence is handled the way the IR handles every ragged edge.
    """

    rows, count = "bm*tile.m", "tile.m"
    body: list[dict[str, Any]] = []
    for part, head in enumerate(heads):
        flat_ref = _flat_slice(space, flat, rows, count, part)
        head_ref = _head_slice(space, head, rows, count)
        src, dst = (flat_ref, head_ref) if to_heads else (head_ref, flat_ref)
        body.append(
            {
                "copy": {
                    "role": "load",
                    "src": src,
                    "dst": "Ts",
                    "pad": "zero",
                    "wait": ["Ts.free"],
                    "signal": ["Ts.full"],
                }
            }
        )
        body.append(
            {
                "copy": {
                    "role": "load",
                    "src": "Ts",
                    "dst": dst,
                    "mask": True,
                    "wait": ["Ts.full"],
                    "signal": ["Ts.free"],
                }
            }
        )
    return {
        "pkir": 0,
        "kernel": kernel,
        "params": params,
        "assume": assume,
        "tensors": tensors,
        "tile": {"m": 64, "n": 1, "k": space.tile_k},
        "grid": {
            "bm": f"ceil_div({space.seq}, tile.m)",
            "bn": f"{space.batch} * {space.heads}",
        },
        "roles": {"load": {"kind": "move"}},
        "buffers": {
            "Ts": {
                "tier": "scratch",
                "shape": ["tile.m", "tile.k"],
                "dtype": tensors[flat]["dtype"],
                "stride": ["tile.k + 8", 1],
            }
        },
        # A pure data movement: no matmul, so no worker tile to declare.
        "placement": {"default": {"workers": 1, "specialize": False}},
        "body": body,
    }


def _sdpa_doc(
    kernel: str,
    *,
    tensors: dict[str, Any],
    params: list[str],
    assume: list[str],
    space: _HeadSpace,
    q_src: str,
    k_src: str,
    v_src: str,
    o_dst: str,
    causal: bool,
) -> dict[str, Any]:
    """``examples/sdpa.pkir.yaml``: online softmax in one pass over the keys.

    The running row max ``m``, row sum ``l`` and output ``acc`` are ``carry: true`` and each trip
    rescales them by ``alpha = exp(m_prev - m_new)`` (contract §10.1/§10.2). ``causal`` switches to
    ``examples/sdpa_causal.pkir.yaml``: one ``mask`` step on the score tile, and a K-loop that
    stops at the diagonal so no trip ever sees an entirely masked row.

    The four slices are passed in because the same region serves two groups: a ``single`` ``sdpa``
    group reads ``b h s d`` tensors, and an ``attention`` group reads the flattened ``qkv`` and
    writes the flattened output -- the head split and merge folded into these index maps, which is
    the whole content of the catalog's ``attention`` pattern.
    """

    trips = "(bm*tile.m + tile.m) / tile.n" if causal else f"ceil_div({space.seq}, tile.n)"
    score_steps: list[dict[str, Any]] = [
        {
            "matmul": {
                "role": "mma",
                "acc": "Sc",
                "a": "Qs",
                "b": "Ks[kt]",
                "transpose_b": True,
                "wait": ["Qs.full", "Ks.full"],
                "signal": ["Qs.free", "Ks.free"],
            }
        }
    ]
    # The attention scale, applied to the scores BEFORE the row max and the exponential.
    #
    # `tile.k` IS the head dimension in this region -- every slice reads `0 : tile.k`, the body
    # declares no loop over the head axis, and the emitted host entry `TORCH_CHECK`s `HD == BK` --
    # so `1/sqrt(tile.k)` is a document-INTERNAL constant, exactly as determinate as `tile.k`
    # itself. Writing it invents nothing.
    #
    # That is the difference from the RMSNorm mean divisor above, which these two cases are easy to
    # confuse (docs/blockers.md B13 grouped them): that axis is pinned by *no* tile -- the `norm`
    # region's `tile.k` is 32 while `D` is 1024 or 256 -- so no literal is right at both bindings
    # and refusing is the honest answer. This axis is pinned by `tile.k`, so exactly one literal is
    # right and a document narrowed to another head dimension gets the matching constant for free.
    #
    # Omitting this step was a real defect, not a conservative choice: the reference `sdpa` op
    # scales by `1/sqrt(D/H)` before the softmax, so an unscaled region computes an almost one-hot
    # softmax and returns approximately a single row of `V` where the oracle averages all of them.
    # Measured at `B=2 S=77 D=1024 H=16`: 153,543 of 157,696 elements (97.4%) outside tolerance at
    # max|err| 3.45, against 0 of 157,696 once this step is present.
    #
    # It must not be folded into the exponent instead: softmax is invariant under a shared row
    # *offset*, which is what the online-softmax rescale exploits, but not under a row *scale*.
    score_steps.append(
        {
            "elementwise": {
                "role": "vec",
                "src": "Sc",
                "dst": "Sc",
                "op": "scale",
                "operand": float(space.tile_k) ** -0.5,
            }
        }
    )
    # Both forms mask the score tile; they differ in the predicate, not in whether one is needed.
    #
    # Causal: the diagonal predicate. It also covers the ragged key edge for free, because a key
    # index past `seq` is above every valid query index and is therefore already excluded.
    #
    # Non-causal: the ragged KEY edge must be masked explicitly. `pad: zero` makes a key past `seq`
    # read as zeros, so it scores exactly 0.0 -- and `exp(0 - m)` is a large contribution to the
    # softmax denominator of EVERY query row, valid rows included. The store's `mask: true` is on
    # the query axis and cannot undo it: it zeroes padded output ROWS, while the contamination
    # arrives along the reduction axis. Measured on the unmasked form at seq=77, tile.n=32:
    # 202 of 616 valid-row elements outside tolerance, row-0 denominator inflated 1.23x.
    #
    # This scaffold is what the AGENT receives, so omitting the step here would hand every agent
    # run a document that is wrong at any sequence length the tile does not divide.
    score_steps.append(
        {
            "mask": {
                "role": "vec",
                "dst": "Sc",
                "index": ["q_idx", "k_idx"],
                "where": (
                    "bm*tile.m + q_idx >= kt*tile.n + k_idx"
                    if causal
                    else f"kt*tile.n + k_idx < {space.seq}"
                ),
                "value": float("-inf"),
            }
        }
    )
    return {
        "pkir": 0,
        "kernel": kernel,
        "params": params,
        "assume": assume,
        "tensors": tensors,
        "tile": {"m": 64, "n": 32, "k": space.tile_k},
        "grid": {
            "bm": f"ceil_div({space.seq}, tile.m)",
            "bn": f"{space.batch} * {space.heads}",
        },
        "roles": {
            "load": {"kind": "move"},
            "vec": {"kind": "vector"},
            "mma": {"kind": "matrix"},
        },
        "buffers": {
            "Qs": {
                "tier": "scratch",
                "shape": ["tile.m", "tile.k"],
                "dtype": "f16",
                "stride": ["tile.k + 8", 1],
            },
            "Ks": {
                "tier": "scratch",
                "shape": ["tile.n", "tile.k"],
                "dtype": "f16",
                "stages": 2,
                "stride": ["tile.k + 8", 1],
            },
            "Vs": {
                "tier": "scratch",
                "shape": ["tile.n", "tile.k"],
                "dtype": "f16",
                "stages": 2,
                "stride": ["tile.k + 8", 1],
            },
            "Vt": {
                "tier": "scratch",
                "shape": ["tile.k", "tile.n"],
                "dtype": "f16",
                "stride": ["tile.n + 8", 1],
            },
            "Sc": {"tier": "accumulator", "shape": ["tile.m", "tile.n"], "dtype": "f32"},
            "Pf": {
                "tier": "scratch",
                "shape": ["tile.m", "tile.n"],
                "dtype": "f32",
                "stride": ["tile.n + 4", 1],
            },
            "Ph": {
                "tier": "scratch",
                "shape": ["tile.m", "tile.n"],
                "dtype": "f16",
                "stride": ["tile.n + 8", 1],
            },
            "mt": {
                "tier": "scratch",
                "shape": ["tile.m", "tile.n"],
                "dtype": "f32",
                "stride": ["tile.n + 4", 1],
            },
            "rmax": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "mnew": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "dmax": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "alpha": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "rsum": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32"},
            "m": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32", "carry": True},
            "l": {"tier": "scratch", "shape": ["tile.m"], "dtype": "f32", "carry": True},
            "acc": {
                "tier": "accumulator",
                "shape": ["tile.m", "tile.k"],
                "dtype": "f32",
                "carry": True,
            },
            "C": {
                "tier": "scratch",
                "shape": ["tile.m", "tile.k"],
                "dtype": "f32",
                "stride": ["tile.k + 4", 1],
            },
        },
        "placement": {
            "default": {
                "workers": 4,
                "specialize": False,
                "worker_tile": {"unit": ["tile.m / 2", "tile.n"]},
            }
        },
        "body": [
            {
                "copy": {
                    "role": "load",
                    "src": q_src,
                    "dst": "Qs",
                    "pad": "zero",
                    "async": True,
                    "wait": ["Qs.free"],
                    "signal": ["Qs.full"],
                }
            },
            {"fill": {"role": "vec", "dst": "m", "value": float("-inf")}},
            {"fill": {"role": "vec", "dst": "l", "value": 0.0}},
            {"fill": {"role": "mma", "dst": "acc", "value": 0.0}},
            {
                "for": {
                    "var": "kt",
                    "trips": trips,
                    "body": [
                        {
                            "copy": {
                                "role": "load",
                                "src": k_src,
                                "dst": "Ks[kt]",
                                "pad": "zero",
                                "async": True,
                                "wait": ["Ks.free"],
                                "signal": ["Ks.full"],
                            }
                        },
                        {
                            "copy": {
                                "role": "load",
                                "src": v_src,
                                "dst": "Vs[kt]",
                                "pad": "zero",
                                "async": True,
                                "wait": ["Vs.free"],
                                "signal": ["Vs.full"],
                            }
                        },
                        {"fill": {"role": "mma", "dst": "Sc", "value": 0.0}},
                        *score_steps,
                        {
                            "reduce": {
                                "role": "vec",
                                "src": "Sc",
                                "dst": "rmax",
                                "op": "max",
                                "axis": "row",
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "rmax",
                                "dst": "mnew",
                                "op": "max",
                                "operand": "m",
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "m",
                                "dst": "dmax",
                                "op": "sub",
                                "operand": "mnew",
                            }
                        },
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "dmax",
                                "dst": "alpha",
                                "op": "exp",
                            }
                        },
                        {"broadcast": {"role": "vec", "src": "mnew", "dst": "mt", "axis": "row"}},
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "Sc",
                                "dst": "Pf",
                                "op": "sub",
                                "operand": "mt",
                            }
                        },
                        {"elementwise": {"role": "vec", "src": "Pf", "dst": "Pf", "op": "exp"}},
                        {
                            "reduce": {
                                "role": "vec",
                                "src": "Pf",
                                "dst": "rsum",
                                "op": "add",
                                "axis": "row",
                            }
                        },
                        {"rescale": {"role": "vec", "dst": "l", "factor": "alpha", "axis": "row"}},
                        {
                            "elementwise": {
                                "role": "vec",
                                "src": "rsum",
                                "dst": "l",
                                "op": "add",
                                "operand": "l",
                            }
                        },
                        {
                            "rescale": {
                                "role": "mma",
                                "dst": "acc",
                                "factor": "alpha",
                                "axis": "row",
                            }
                        },
                        {
                            "copy": {
                                "role": "vec",
                                "src": "Pf",
                                "dst": "Ph",
                                "cast": "f16",
                                "wait": ["Ph.free"],
                                "signal": ["Ph.full"],
                            }
                        },
                        {
                            "layout": {
                                "role": "vec",
                                "src": "Vs[kt]",
                                "dst": "Vt",
                                "kind": "transpose",
                                "perm": [1, 0],
                                "wait": ["Vs.full", "Vt.free"],
                                "signal": ["Vt.full", "Vs.free"],
                            }
                        },
                        {
                            "matmul": {
                                "role": "mma",
                                "acc": "acc",
                                "a": "Ph",
                                "b": "Vt",
                                "transpose_b": True,
                                "wait": ["Ph.full", "Vt.full"],
                                "signal": ["Ph.free", "Vt.free"],
                            }
                        },
                        {"copy": {"role": "vec", "src": "mnew", "dst": "m"}},
                    ],
                }
            },
            {"rescale": {"role": "mma", "dst": "acc", "factor": "l", "axis": "row", "op": "div"}},
            {"copy": {"role": "mma", "src": "acc", "dst": "C", "signal": ["C.full"]}},
            {
                "copy": {
                    "role": "load",
                    "src": "C",
                    "dst": o_dst,
                    "cast": "f16",
                    "mask": True,
                    "wait": ["C.full"],
                }
            },
        ],
    }


def _rmsnorm_scaffold(
    graph: GraphDoc, plan: PlanDoc, group: Group, tensors: dict[str, Any]
) -> dict[str, Any] | None:
    """A ``single`` ``rmsnorm`` group: ``(activation, gain) -> normalized``, both rank 2."""

    inputs, outputs = group_inputs(graph, plan, group), group_outputs(graph, plan, group)
    if len(inputs) != 2 or len(outputs) != 1:
        return None
    activation, gain, out = inputs[0], inputs[1], outputs[0]
    shape = list(graph.tensors[activation].shape)
    if len(shape) != 2 or len(graph.tensors[gain].shape) != 1:
        return None
    if list(graph.tensors[out].shape) != shape:
        return None
    if str(graph.tensors[gain].shape[0]) != str(shape[1]):
        return None
    return _rmsnorm_doc(
        activation,
        gain,
        out,
        group.id,
        tensors=tensors,
        params=list(graph.params),
        assume=list(graph.assume),
        rows=str(shape[0]),
        cols=str(shape[1]),
        eps=_norm_eps(graph, group),
        extent=_int_or_none(shape[1]),
    )


def _layout_scaffold(
    graph: GraphDoc, plan: PlanDoc, group: Group, tensors: dict[str, Any]
) -> dict[str, Any] | None:
    """A ``single`` ``layout`` group, when it is a head split or merge between ``(b s) (t h d)``
    and ``b h s d``. Any other layout op declines: see the module docstring."""

    inputs, outputs = group_inputs(graph, plan, group), group_outputs(graph, plan, group)

    def flat_side(names: list[str]) -> bool:
        return len(names) == 1 and len(graph.tensors[names[0]].shape) == 2

    if flat_side(inputs) and outputs:
        flat, heads, to_heads = inputs[0], outputs, True
    elif flat_side(outputs) and inputs:
        flat, heads, to_heads = outputs[0], inputs, False
    else:
        return None
    spaces = [_head_space(list(graph.tensors[name].shape)) for name in heads]
    if not spaces or any(space is None for space in spaces) or len(set(spaces)) != 1:
        return None
    space = spaces[0]
    assert space is not None
    if len({tensors[name]["dtype"] for name in [flat, *heads]}) != 1:
        return None
    return _layout_doc(
        space,
        flat,
        list(heads),
        group.id,
        tensors=tensors,
        params=list(graph.params),
        assume=list(graph.assume),
        to_heads=to_heads,
    )


def _sdpa_scaffold(
    graph: GraphDoc, plan: PlanDoc, group: Group, tensors: dict[str, Any]
) -> dict[str, Any] | None:
    """A ``single`` ``sdpa`` group: ``(q, k, v) -> o``, all four ``b h s d``."""

    inputs, outputs = group_inputs(graph, plan, group), group_outputs(graph, plan, group)
    if len(inputs) != 3 or len(outputs) != 1:
        return None
    names = [*inputs, outputs[0]]
    if any(tensors[name]["dtype"] != "f16" for name in names):
        return None
    spaces = [_head_space(list(graph.tensors[name].shape)) for name in names]
    if any(space is None for space in spaces) or len(set(spaces)) != 1:
        return None
    space = spaces[0]
    assert space is not None
    q, k, v, out = names
    return _sdpa_doc(
        group.id,
        tensors=tensors,
        params=list(graph.params),
        assume=list(graph.assume),
        space=space,
        q_src=_head_slice(space, q, "bm*tile.m", "tile.m"),
        k_src=_head_slice(space, k, "kt*tile.n", "tile.n"),
        v_src=_head_slice(space, v, "kt*tile.n", "tile.n"),
        o_dst=_head_slice(space, out, "bm*tile.m", "tile.m"),
        causal=_is_causal(graph, group),
    )


def _attention_scaffold(
    graph: GraphDoc, plan: PlanDoc, group: Group, tensors: dict[str, Any]
) -> dict[str, Any] | None:
    """An ``attention`` group (``layout`` -> ``sdpa`` -> ``layout``): one flattened in, one out.

    The group's boundary is the *flattened* ``qkv`` and output, because the split and merge are
    inside the region; the sdpa op's own ``q``/``k``/``v``/``o`` never cross it. The head geometry
    therefore has to come from the sdpa op's tensors, which the graph still declares.
    """

    inputs, outputs = group_inputs(graph, plan, group), group_outputs(graph, plan, group)
    if len(inputs) != 1 or len(outputs) != 1:
        return None
    qkv, out = inputs[0], outputs[0]
    if len(graph.tensors[qkv].shape) != 2 or len(graph.tensors[out].shape) != 2:
        return None
    if any(tensors[name]["dtype"] != "f16" for name in (qkv, out)):
        return None
    attn = next((graph.op(op_id) for op_id in group.ops if graph.op(op_id).kind == "sdpa"), None)
    if attn is None or len(attn.in_) != 3:
        return None
    spaces = [_head_space(list(graph.tensors[name].shape)) for name in attn.in_]
    if any(space is None for space in spaces) or len(set(spaces)) != 1:
        return None
    space = spaces[0]
    assert space is not None
    return _sdpa_doc(
        group.id,
        tensors=tensors,
        params=list(graph.params),
        assume=list(graph.assume),
        space=space,
        q_src=_flat_slice(space, qkv, "bm*tile.m", "tile.m", 0),
        k_src=_flat_slice(space, qkv, "kt*tile.n", "tile.n", 1),
        v_src=_flat_slice(space, qkv, "kt*tile.n", "tile.n", 2),
        o_dst=_flat_slice(space, out, "bm*tile.m", "tile.m", 0),
        causal=_is_causal(graph, group),
    )


def _is_causal(graph: GraphDoc, group: Group) -> bool:
    """Whether the group's ``sdpa`` op asks for a causal mask (graph.yaml's own ``causal`` key)."""

    return any(bool(getattr(graph.op(op_id), "causal", False)) for op_id in group.ops)


def _skeleton_doc(kernel: str, device: str) -> dict[str, Any]:
    return {
        "pkir": 0,
        "kernel": kernel,
        "params": ["M", "N", "K"],
        "assume": [],
        "tensors": {},
        "tile": {"m": 64, "n": 64, "k": 32},
        "grid": {"bm": "ceil_div(M, tile.m)", "bn": "ceil_div(N, tile.n)"},
        "roles": {},
        "buffers": {},
        "placement": {
            device: {
                "warps": 4,
                "specialize": False,
                "warp_tile": {"mma": [32, 32]},
            }
        },
        "body": [],
    }


#: ``(pattern, op kinds)`` -> the builder for that region shape. Each builder returns ``None`` when
#: the group's declared shapes are not the form it covers, and the caller falls back to the
#: skeleton: a template that guessed instead would emit a document claiming a region it cannot know.
_TEMPLATES = {
    ("single", ("rmsnorm",)): _rmsnorm_scaffold,
    ("single", ("layout",)): _layout_scaffold,
    ("single", ("sdpa",)): _sdpa_scaffold,
    ("attention", ("layout", "sdpa", "layout")): _attention_scaffold,
}


def kernel_doc_for_group(
    graph: GraphDoc, plan: PlanDoc, group: Group, device: str, *, template: bool = True
) -> dict[str, Any]:
    kinds = [graph.op(op_id).kind for op_id in group.ops]
    if template and group.pattern == "single" and kinds == ["linear"]:
        activation, weight, out = _names(graph, plan, group)
        return _gemm_doc(activation, weight, out, group.id, device)
    if template and group.pattern == "norm_gemm" and kinds == ["rmsnorm", "linear"]:
        activation, gain, weight, out = _norm_names(graph, plan, group)
        return _norm_gemm_doc(
            activation,
            gain,
            weight,
            out,
            group.id,
            eps=_norm_eps(graph, group),
            extent=_norm_extent(graph, activation),
        )
    builder = _TEMPLATES.get((group.pattern, tuple(kinds))) if template else None
    if builder is not None:
        tensors = _boundary_tensors(graph, plan, group)
        doc = builder(graph, plan, group, tensors) if tensors is not None else None
        if doc is not None:
            return doc
    return _skeleton_doc(group.id, device)


def scaffold_group(
    run_dir: str | Path,
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    device: str,
    *,
    template: bool = True,
) -> Path:
    run_dir = Path(run_dir)
    doc = kernel_doc_for_group(graph, plan, group, device, template=template)
    PkirDoc.model_validate(doc)
    path = run_dir / group.pkir
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def scaffold_all(
    run_dir: str | Path, graph: GraphDoc, plan: PlanDoc, device: str, *, template: bool = True
) -> list[Path]:
    return [
        scaffold_group(run_dir, graph, plan, group, device, template=template)
        for group in plan.groups
    ]
