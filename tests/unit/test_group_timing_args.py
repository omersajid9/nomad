"""G5 must time the call G4 validated, not a different one.

`time_group` used to ask `_arity_error` whether the call was legal and then invoke the function with
`case.inputs`, discarding the trailing shape params that `_call_args` resolves by exact name. For
the head `split` -- whose lowered host entry is `(qkv, B, H)`, because `[B*S, parts*D]` determines
neither `B` nor `H` -- that dropped two arguments, and the extension raised

    TypeError: split(): incompatible function arguments

on a run whose *own* G4 had just reported `split` byte-exact on silicon
(`gpu/out/20261215-072005-DESKTOP-B4P9GC3`, 2 of 12 timing rows lost this way). The guard stayed
silent because it had nothing to complain about: the arity resolves, the resolution was thrown away.

These tests pin the call, not the plumbing: one asserts the kernel receives the resolved arguments,
the other asserts the baseline does **not** -- `GROUP_BASELINES` entries are `partial(eager,
**options)` with the shape options already bound, so they take tensors only and handing them the
extents would break the call that already worked. Both run on the CPU: `time_group` hardcodes
`device="cuda"` for case construction, so `_cases` and `time_ms` are substituted, which is exactly
the seam the bug lived behind.
"""

from __future__ import annotations

from typing import Any

import torch

from nomad.difftest import groups as groups_mod
from nomad.difftest.groups import GroupCase, time_group


def _case() -> GroupCase:
    """A `split`-shaped case: one tensor input, two trailing shape params in the binding."""
    qkv = torch.zeros((8, 12), dtype=torch.float16)
    return GroupCase(
        shape_id="2x2x2x2",
        names=("qkv",),
        inputs=(qkv,),
        reference=qkv,
        baseline=lambda *args: args,
        binding={"B": 2, "H": 2},
    )


class _Recorder:
    """Stands in for the built extension module; records what the kernel was really called with."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def split(self, *args: Any) -> torch.Tensor:
        self.calls.append(args)
        return torch.zeros((1,))


def _run(monkeypatch, module: _Recorder, declared: tuple[str, ...]) -> list[dict[str, Any]]:
    baseline_calls: list[tuple[Any, ...]] = []
    case = _case()

    def fake_baseline(*args: Any) -> torch.Tensor:
        baseline_calls.append(args)
        return torch.zeros((1,))

    case = GroupCase(
        shape_id=case.shape_id,
        names=case.names,
        inputs=case.inputs,
        reference=case.reference,
        baseline=fake_baseline,
        binding=dict(case.binding),
    )
    monkeypatch.setattr(groups_mod, "_cases", lambda *a, **k: [case])
    monkeypatch.setattr(groups_mod, "kernel_inputs", lambda _kernel: declared)
    # `time_ms` normally runs warmup + repeats behind cuda events; here it calls once and returns a
    # fixed duration, so the assertion is about the arguments rather than about any timing.
    monkeypatch.setattr("nomad.difftest.harness.time_ms", lambda fn: (fn(), 1.0)[1])
    rows = time_group(module, "split", None, None, _group(), {}, lowered=object())
    _run.baseline_calls = baseline_calls  # type: ignore[attr-defined]
    return rows


def _group() -> Any:
    class _G:
        id = "split"

    return _G()


def test_the_kernel_is_timed_with_the_arguments_call_args_resolved(monkeypatch):
    """The trailing shape params reach the kernel. With the fix removed this is `(qkv,)` and the
    real extension raises `TypeError: incompatible function arguments`."""
    module = _Recorder()
    rows = _run(monkeypatch, module, ("qkv", "B", "H"))

    assert len(module.calls) == 1, "the kernel was not called exactly once"
    args = module.calls[0]
    assert len(args) == 3, f"kernel got {len(args)} argument(s), expected the resolved 3: {args!r}"
    assert torch.is_tensor(args[0])
    assert args[1:] == (2, 2), f"trailing shape params were not resolved by name: {args[1:]!r}"
    assert rows and "error" not in rows[0], rows


def test_the_baseline_is_not_handed_the_trailing_extents(monkeypatch):
    """`GROUP_BASELINES` bind their shape options already, so the baseline takes tensors only."""
    module = _Recorder()
    _run(monkeypatch, module, ("qkv", "B", "H"))

    calls = _run.baseline_calls  # type: ignore[attr-defined]
    assert len(calls) == 1, "the baseline was not called exactly once"
    assert len(calls[0]) == 1, f"baseline got the extents it must not receive: {calls[0]!r}"


def test_a_genuine_arity_mismatch_is_still_refused_rather_than_called(monkeypatch):
    """The complaint half still works: fewer declared inputs than tensors is an error row, not a
    call. Deleting `_arity_error` must not have deleted the refusal it used to carry."""
    module = _Recorder()
    rows = _run(monkeypatch, module, ())

    assert module.calls == [], "a kernel declaring too few inputs was called anyway"
    assert rows and "error" in rows[0]
    assert "wrong arity" in rows[0]["error"]


def test_the_standalone_rmsnorm_group_has_a_latency_baseline():
    """The block's `norm` region is a standalone `("rmsnorm",)`, and this key used to be absent.

    `_cases` then set `baseline=None`, both `norm` rows reported `torch_ms: null`, and the two rows
    dropped out of `geomean_speedup` -- which is why the first whole-block G5
    (`20261215-072005`) covered 8 of 12 rows rather than 10.
    """
    from nomad.reference.block import GROUP_BASELINES

    assert ("rmsnorm",) in GROUP_BASELINES, sorted(GROUP_BASELINES)


def test_the_rmsnorm_latency_baseline_is_not_the_fp32_oracle():
    """Timing against `group_rmsnorm` would flatter our own kernel, so the baseline must not be it.

    `GROUP_BASELINES`'s own header says using the fp32 oracle as a timing baseline flatters every
    kernel measured against it: `group_rmsnorm` upcasts to fp32 and rounds once, so it does roughly
    twice the arithmetic the region does. This asserts the registered callee computes in the input
    dtype and is a *different* computation from the oracle -- if the two ever agree bit-for-bit on
    f16 input, the baseline has become the oracle and every `norm` speedup is inflated.
    """
    import torch

    from nomad.reference.block import GROUP_BASELINES, group_rmsnorm

    baseline = GROUP_BASELINES[("rmsnorm",)]
    assert baseline is not group_rmsnorm

    torch.manual_seed(0)
    x = torch.randn(64, 128, dtype=torch.float16)
    g = torch.randn(128, dtype=torch.float16)
    timed, oracle = baseline(x, g), group_rmsnorm(x, g)

    assert timed.dtype == x.dtype, "the latency baseline must stay in the activation dtype"
    assert timed.shape == oracle.shape
    assert not torch.equal(timed, oracle), "the latency baseline has become the correctness oracle"
