"""G4: differential-test one lowered group against its PyTorch reference.

v0 covers the `single` linear region because that is the only PKIR v0.1 template. The shape
bindings come from `task.yaml` (`shape_sets`), not from the lowering, so a wider tile or a different
schedule is tested over the same block shapes.

Both backends compare against the **same** reference (`F.linear` in fp32, cast back to fp16); only
the way the candidate is run differs: `run_group` calls the built CUDA extension on the GPU,
`run_group_nki` calls `LoweredNkiKernel.simulate()` on the CPU (portability contract §6). A result
from the simulator is therefore a real correctness verdict, but not a measurement on silicon.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from nomad.difftest.harness import ShapeResult, compare
from nomad.graph.plan import Group, PlanDoc
from nomad.graph.schema import GraphDoc
from nomad.pkir.expr import try_eval

ATOL = RTOL = 2e-2


class GroupCaseError(ValueError):
    """The group is not covered by the v0 G4 adapter."""


def shape_bindings(task: dict[str, Any]) -> list[dict[str, int]]:
    shapes = task.get("shape_sets", {}).get(task.get("shapes"), [])
    return [{str(k): int(v) for k, v in binding.items()} for binding in shapes]


def _shape(tensor_shape: list[Any], env: dict[str, int]) -> tuple[int, ...]:
    out: list[int] = []
    for part in tensor_shape:
        value = try_eval(str(part), env)
        if value is None:
            raise GroupCaseError(f"cannot evaluate shape component {part!r} with {env}")
        out.append(int(value))
    return tuple(out)


def linear_case(
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    binding: dict[str, int],
    *,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Return `(x, w, reference, shape_id)` for one single-linear group.

    `device` is where the inputs and the reference are built: `cuda` for a lowered extension, `cpu`
    for the NKI simulator. The seed and the reference computation are identical either way.
    """
    if len(group.ops) != 1 or graph.op(group.ops[0]).kind != "linear":
        raise GroupCaseError(
            f"group {group.id!r} is not a single linear; G4 v0 has no adapter for it"
        )
    op = graph.op(group.ops[0])
    if len(op.in_) != 2 or len(op.out_) != 1:
        raise GroupCaseError(f"linear {op.id!r} must have two inputs and one output")
    x_name, w_name = op.in_
    y_name = op.out_[0]
    x_shape = _shape(graph.tensors[x_name].shape, binding)
    w_shape = _shape(graph.tensors[w_name].shape, binding)
    y_shape = _shape(graph.tensors[y_name].shape, binding)
    if len(x_shape) != 2 or len(w_shape) != 2 or len(y_shape) != 2:
        raise GroupCaseError("G4 v0 supports 2-D linear regions only")
    m, k = x_shape
    n, k_w = w_shape
    if k_w != k or y_shape != (m, n):
        raise GroupCaseError(f"linear shapes disagree: x{x_shape}, w{w_shape}, y{y_shape}")
    shape_id = "x".join(str(v) for v in (m, k, n))
    generator = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(m, k, dtype=torch.float16, device=device, generator=generator)
    w = torch.randn(n, k, dtype=torch.float16, device=device, generator=generator)
    ref = F.linear(x.float(), w.float()).half()
    return x, w, ref, shape_id


def run_group(
    module: Any,
    kernel: str,
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    task: dict[str, Any],
    *,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> list[ShapeResult]:
    """Run a lowered extension function over every bound shape and compare to PyTorch."""
    fn = getattr(module, kernel)
    results: list[ShapeResult] = []
    for binding in shape_bindings(task):
        x, w, ref, shape_id = linear_case(graph, plan, group, binding)
        try:
            y = fn(x, w)
            torch.cuda.synchronize()
        except Exception as exc:
            results.append(ShapeResult(shape_id, ok=False, error=f"{type(exc).__name__}: {exc}"))
            continue
        results.append(compare(y, ref, shape_id, atol=atol, rtol=rtol))
    return results


def _as_tensor(value: Any) -> torch.Tensor:
    """Normalize whatever the NKI simulator returns (torch tensor, numpy array, 1-tuple) to CPU."""
    if isinstance(value, (tuple, list)) and len(value) == 1:
        value = value[0]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return torch.as_tensor(value)


def run_group_nki(
    kernel: Any,
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    task: dict[str, Any],
    *,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> list[ShapeResult]:
    """Run a lowered NKI region through `nki.simulate` and compare to the PyTorch reference.

    `kernel` is the `LoweredNkiKernel` of contract §6. The simulator runs on the CPU and takes no
    Neuron device, so this is a correctness verdict only: G5 on `trn2` reports an estimate, never a
    simulated latency.
    """
    simulate = getattr(kernel, "simulate", None)
    if simulate is None:
        raise GroupCaseError(
            f"the lowered kernel for {group.id!r} exposes no simulate(); G4 has no NKI oracle"
        )
    results: list[ShapeResult] = []
    for binding in shape_bindings(task):
        x, w, ref, shape_id = linear_case(graph, plan, group, binding, device="cpu")
        try:
            y = _as_tensor(simulate(x, w))
        except Exception as exc:
            results.append(ShapeResult(shape_id, ok=False, error=f"{type(exc).__name__}: {exc}"))
            continue
        results.append(compare(y, ref, shape_id, atol=atol, rtol=rtol))
    return results


def time_group(
    module: Any,
    kernel: str,
    graph: GraphDoc,
    plan: PlanDoc,
    group: Group,
    task: dict[str, Any],
) -> list[dict[str, Any]]:
    """Time one lowered function against PyTorch over the shape bindings."""
    from functools import partial

    from nomad.difftest.harness import time_ms

    fn = getattr(module, kernel)
    rows: list[dict[str, Any]] = []
    for binding in shape_bindings(task):
        x, w, _, shape_id = linear_case(graph, plan, group, binding)
        ours = time_ms(partial(fn, x, w))
        theirs = time_ms(partial(F.linear, x, w))
        rows.append(
            {
                "shape": shape_id,
                "kernel_ms": ours,
                "torch_ms": theirs,
                "speedup": theirs / ours if ours > 0 else None,
            }
        )
    return rows
