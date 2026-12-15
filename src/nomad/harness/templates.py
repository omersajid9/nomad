"""Scaffold PKIR documents for plan groups.

A ``single`` linear group gets the v0 GEMM template from ``examples/qkv_proj.pkir.yaml`` with the
group's boundary tensor names. A ``norm_gemm`` group (``rmsnorm`` -> ``linear``) gets the fused
v0.2 template from ``examples/norm_qkv.pkir.yaml``, with the group's boundary tensor names and the
graph's own ``eps``. Other groups get a schema-valid skeleton; G1 then reports ``S-UNSUPPORTED``
until PKIR v0.2 can express them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.graph.static import group_inputs, group_outputs
from nomad.pkir.models import PkirDoc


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
    device: str,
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
            device: {
                "warps": 4,
                "specialize": False,
                "warp_tile": {"mma": ["tile.m / 2", "tile.n / 2"]},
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
            device,
            eps=_norm_eps(graph, group),
            extent=_norm_extent(graph, activation),
        )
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
