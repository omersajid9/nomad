"""PyTorch reference for the fused attention block: RMSNorm -> QKV -> SDPA -> out-proj (fp16).

`block` is the math. Its realizations:
  reference_fp32  correctness oracle: fp32 throughout, rounded to the input dtype exactly once
  eager           fp16 eager with an explicit softmax              (latency baseline)
  sdpa            fp16 eager with F.scaled_dot_product_attention   (latency baseline)
  compiled        torch.compile over the eager block               (latency baseline)
Only the oracle judges correctness; the baselines are what NOMAD's kernels are timed against.
Keep torch.backends.cuda.matmul.allow_tf32 at its default (False) or the oracle loses ~3 digits.

`GROUP_REFERENCES` is the other half: one reference per *fusion pattern* in the catalog, keyed by
the op kinds a group covers. Agent-contract §3 fixes the rule -- "a group's reference is the
composition of its ops' references" -- and that per-group reference is what lets a G4 failure name
one group instead of the whole block. Each group reference follows `reference_fp32`'s convention:
the math runs in fp32 and is rounded to the activation's dtype exactly once, at the end.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from typing import Any

import torch
import torch.nn.functional as F

#: RMSNorm epsilon used when neither the graph op nor the caller declares one.
DEFAULT_EPS = 1e-6


@dataclass(frozen=True)
class BlockShape:
    batch: int
    seq: int
    d_model: int
    n_heads: int
    causal: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def qkv_gemm(self) -> tuple[int, int, int]:
        """(M, K, N) of the fused QKV projection, in tests/gpu/test_qkv_tile.py's convention."""
        return self.batch * self.seq, self.d_model, 3 * self.d_model

    @property
    def id(self) -> str:
        causal = "c" if self.causal else ""
        return f"b{self.batch}s{self.seq}d{self.d_model}h{self.n_heads}{causal}"


# Block shape table; the first four reproduce the (M, K, N) rows of tests/gpu/test_qkv_tile.py.
SHAPES: tuple[BlockShape, ...] = (
    BlockShape(batch=1, seq=128, d_model=1024, n_heads=16),
    BlockShape(batch=4, seq=256, d_model=1024, n_heads=16),
    BlockShape(batch=4, seq=1024, d_model=1024, n_heads=16),
    BlockShape(batch=1, seq=2048, d_model=2048, n_heads=16),
    BlockShape(batch=2, seq=77, d_model=1024, n_heads=16),  # ragged: seq not a multiple of 64
    BlockShape(batch=2, seq=256, d_model=1024, n_heads=16, causal=True),
)


@dataclass(frozen=True)
class BlockParams:
    g: torch.Tensor  # [D] RMSNorm gain
    w_qkv: torch.Tensor  # [3D, D] nn.Linear layout, rows ordered q | k | v
    w_o: torch.Tensor  # [D, D]
    eps: float = 1e-6

    def to(self, dtype: torch.dtype) -> BlockParams:
        return BlockParams(self.g.to(dtype), self.w_qkv.to(dtype), self.w_o.to(dtype), self.eps)


def make_inputs(
    shape: BlockShape, *, dtype: torch.dtype = torch.float16, device: str = "cuda", seed: int = 0
) -> tuple[torch.Tensor, BlockParams]:
    """Seeded inputs, drawn in fp32 and cast so every dtype sees the same values."""
    gen = torch.Generator(device=device).manual_seed(seed)
    d = shape.d_model
    x = torch.randn(shape.batch, shape.seq, d, generator=gen, device=device)
    params = BlockParams(
        g=1.0 + 0.1 * torch.randn(d, generator=gen, device=device),
        w_qkv=torch.randn(3 * d, d, generator=gen, device=device) / math.sqrt(d),
        w_o=torch.randn(d, d, generator=gen, device=device) / math.sqrt(d),
    )
    return x.to(dtype), params.to(dtype)


def rmsnorm(x: torch.Tensor, g: torch.Tensor, *, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """`rmsnorm` op reference: `x * rsqrt(mean_k(x^2) + eps) * g`, in whatever dtype it is given.

    `eps` is inside the `rsqrt`, which is the obligation a lowering of this op inherits: adding it
    to the reciprocal instead changes the result at small row norms.
    """
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g


def block(
    x: torch.Tensor, p: BlockParams, shape: BlockShape, *, attention: str = "explicit"
) -> torch.Tensor:
    """x [B, S, D] -> out_proj(attention(split_heads(rmsnorm(x) @ w_qkv^T))) [B, S, D]."""
    h = rmsnorm(x, p.g, eps=p.eps)
    q, k, v = (
        t.unflatten(-1, (shape.n_heads, shape.head_dim)).transpose(1, 2)  # [B, H, S, Dh]
        for t in F.linear(h, p.w_qkv).chunk(3, dim=-1)
    )
    if attention == "sdpa":
        o = F.scaled_dot_product_attention(q, k, v, is_causal=shape.causal)
    else:
        s = (q @ k.transpose(-2, -1)) * shape.head_dim**-0.5
        if shape.causal:
            future = torch.ones(shape.seq, shape.seq, dtype=torch.bool, device=x.device).triu(1)
            s = s.masked_fill(future, float("-inf"))
        o = s.softmax(-1) @ v
    return F.linear(o.transpose(1, 2).flatten(2), p.w_o)


def reference_fp32(x: torch.Tensor, p: BlockParams, shape: BlockShape) -> torch.Tensor:
    """Correctness oracle: the same math in fp32, rounded to x.dtype exactly once."""
    return block(x.float(), p.to(torch.float32), shape).to(x.dtype)


@cache
def _compiled_block():
    return torch.compile(block, dynamic=False)


def compiled(x: torch.Tensor, p: BlockParams, shape: BlockShape) -> torch.Tensor:
    return _compiled_block()(x, p, shape)


BASELINES = {"eager": block, "sdpa": partial(block, attention="sdpa"), "compile": compiled}


# --------------------------------------------------------------- per-group references (§3)


def group_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """`single` linear group: `y = x @ w^T`, computed in fp32 and rounded to `x.dtype` once."""
    return F.linear(x.float(), w.float()).to(x.dtype)


def group_rmsnorm(x: torch.Tensor, g: torch.Tensor, *, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """`single` rmsnorm group: the `rmsnorm` op reference, in fp32, rounded to `x.dtype` once.

    Distinct from `group_norm_gemm`, which fuses this with a GEMM and deliberately does *not* round
    the normalized activation on the way into the matmul. Here the normalized activation **is** the
    output, so it is rounded exactly once, which is what the sm86 `rmsnorm` template emits.

    The error budget this implies is in `docs/tolerances.md`: the declared `rsqrt` bound plus two
    f16 roundings, all proportional to the result, so this group takes **no** derived `atol` floor.
    There is no dot product here, hence no intermediate rounded into an mma operand -- that term is
    what forces the fused group's floor and it is absent from this one.
    """
    return rmsnorm(x.float(), g.float(), eps=eps).to(x.dtype)


def group_norm_gemm(
    x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, *, eps: float = DEFAULT_EPS
) -> torch.Tensor:
    """`norm_gemm` group: `y = (x * rsqrt(mean_k(x^2) + eps) * g) @ w^T`.

    The composition of the `rmsnorm` and `linear` op references (agent-contract §3), in fp32 and
    rounded to `x.dtype` exactly once. The normalized activation `h` is *not* rounded on the way
    into the GEMM: a fused realization keeps it on chip, so rounding it here would hold the kernel
    to an intermediate the fusion deliberately never materializes.

    A realization that *does* round it (the sm86 template rounds `h` once, into the mma operand
    tile) does **not** fit a 2e-2 absolute tolerance: on an RTX 3070 it missed 3 of 393,216
    elements at `M=128 K=1024 N=3072`. The operand-quantization term is `u16 * sum_k |h_k||w_k|`,
    which scales with `K` and with the operand magnitudes, so it does not shrink where the dot
    product cancels -- and a cancelled output is exactly where a constant 2e-2 has no room left.
    The tolerance is therefore derived per binding, not fixed; see `docs/tolerances.md` and
    `GROUP_ATOL` in `nomad.difftest.groups`.
    """
    h = rmsnorm(x.float(), g.float(), eps=eps)
    return F.linear(h, w.float()).to(x.dtype)


def eager_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Latency baseline for a `single` linear group: `F.linear` in the input dtype."""
    return F.linear(x, w)


def eager_rmsnorm(x: torch.Tensor, g: torch.Tensor, *, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """Latency baseline for a `single` rmsnorm group: the same op in the input dtype.

    **Not `group_rmsnorm`.** That one upcasts to fp32 and rounds once -- it is the correctness
    oracle, and timing against it would hand the baseline twice the arithmetic and flatter our
    kernel by exactly that much, which is what this table's own header forbids. Like `eager_layout`
    and unlike `eager_sdpa` this is a soft baseline: eager RMSNorm is a reduction plus a scale, the
    same algorithm the template emits, so a speedup here means the emitted kernel moves bytes
    better, not that it found a better method.
    """
    return rmsnorm(x, g, eps=eps)


def eager_norm_gemm(
    x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, *, eps: float = DEFAULT_EPS
) -> torch.Tensor:
    """Latency baseline for a `norm_gemm` group: eager RMSNorm then `F.linear`, no fusion.

    This is what the fused region has to beat: two kernels, with `h` written to and read back from
    global memory in between.
    """
    return F.linear(rmsnorm(x, g, eps=eps), w)


def group_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = False
) -> torch.Tensor:
    """`sdpa` group: `softmax(q @ k^T / sqrt(Dh)) @ v`, in fp32 and rounded to `q.dtype` once.

    The same math as `block`'s explicit branch, lifted out so a standalone `attn` group can be
    judged. Inputs are `[B, H, S, Dh]`, i.e. already head-split, which is the group's boundary.

    Two obligations a lowering inherits, both of which an online-softmax realization satisfies
    differently from this formulation and must still match:

    * the scale is applied to the scores *before* the softmax, so a realization that folds
      `1/sqrt(Dh)` into `q` (the catalog's `fold_attn_scale` rewrite) is equivalent only because
      softmax is invariant under a shared row offset, not under a row *scale* -- folding it into
      the exponent instead would be wrong;
    * masked positions are `-inf` before the softmax, not zero after it. A fully masked row is
      therefore `0/0`; `block` never produces one and a causal region must truncate its K-loop at
      the diagonal rather than rely on this reference to define that case.
    """
    scale = q.shape[-1] ** -0.5
    s = (q.float() @ k.float().transpose(-2, -1)) * scale
    if causal:
        seq = s.shape[-2]
        future = torch.ones(seq, s.shape[-1], dtype=torch.bool, device=s.device).triu(1)
        s = s.masked_fill(future, float("-inf"))
    return (s.softmax(-1) @ v.float()).to(q.dtype)


def eager_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = False
) -> torch.Tensor:
    """Latency baseline for an `sdpa` group: PyTorch's fused SDPA in the input dtype.

    This is a *hard* baseline on purpose -- `F.scaled_dot_product_attention` dispatches to
    FlashAttention on sm86 -- so a NOMAD attention region measured against it is being compared
    with the best thing the platform already has, not with a naive four-kernel expansion.
    """
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def group_layout(
    x: torch.Tensor, *, batch: int | None = None, heads: int | None = None
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """`layout` group: the attention head split/merge, as a pure index map.

    One reference for both directions, because they are one region: the sm86 template matches them
    with the same matcher and the PKIR differs only in which side of the move is the flat tensor
    (`lowering/cuda/split_merge.py`). The direction is read off the **declared rank of the input**,
    which is a fact of the graph rather than a guess about the group -- a 4-D `[B, H, S, Dh]` input
    can only be the merge and a 2-D `[B*S, parts*D]` input can only be the split. The index maps are
    the template's own, transcribed:

        split   q/k/v[b, h, s, d] = qkv[b * S + s, (t * H + h) * Dh + d]     t = 0, 1, 2
        merge   o2[b * S + s, h * Dh + d] = o[b, h, s, d]

    **There are no numerics.** Every element is moved unchanged in its declared dtype: no
    conversion, no arithmetic, no accumulation. So this reference does *not* round-trip through
    fp32 the way the arithmetic references do -- there is nothing to round -- and the region's error
    budget is exactly zero. `GROUP_ATOL` therefore has no entry for `("layout",)` and must not grow
    one: a floor only ever *raises* a tolerance, and this pattern needs none. Any difference from
    this reference is a wrong index, not rounding, and a wrong index does not get smaller as the
    tolerance grows.

    **The split direction needs its shape params, and that is intrinsic rather than an omission.**
    `[B*S, 3*D]` determines neither `B` nor `H`, so no function of that tensor alone can produce
    `[B, H, S, Dh]` -- the oracle is under-determined for exactly the reason the template's host
    entry takes `(flat, batch, heads)`. `difftest.groups.group_case` resolves both from the group's
    declared *output* shape under the shape binding, so they are read off the graph and not
    conventions invented at the boundary. Called without them, this raises rather than picking a
    plausible factorization.
    """
    if x.dim() == 4:  # merge: [B, H, S, Dh] -> [B*S, H*Dh]
        b, h, s, dh = x.shape
        return x.permute(0, 2, 1, 3).reshape(b * s, h * dh).contiguous()
    if x.dim() != 2:
        raise RuntimeError(
            f"a layout group's input is the flat [B*S, parts*D] activation or the per-head "
            f"[B, H, S, Dh] one; got rank {x.dim()} {tuple(x.shape)}"
        )
    if batch is None or heads is None:
        raise RuntimeError(
            "the split direction needs `batch` and `heads`: [B*S, parts*D] determines neither, so "
            "no function of it alone yields [B, H, S, Dh]; pass them from the shape binding"
        )
    rows, cols = x.shape
    parts, seq = 3, rows // batch
    head_dim = cols // (parts * heads)
    if batch * seq != rows or parts * heads * head_dim != cols:
        raise RuntimeError(
            f"[{rows}, {cols}] does not factor as [batch {batch} * seq, {parts} * heads {heads} "
            f"* head_dim]; the binding and the tensor disagree"
        )
    # columns are indexed `(t * H + h) * Dh + d`: parts major, then heads, then the head dimension
    staged = x.view(batch, seq, parts, heads, head_dim)
    return tuple(staged[:, :, t].permute(0, 2, 1, 3).contiguous() for t in range(parts))


def eager_layout(
    x: torch.Tensor, *, batch: int | None = None, heads: int | None = None
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Latency baseline for a `layout` group: the same index map, which is what eager torch does.

    A reshape/permute/contiguous chain *is* the eager spelling of this region -- there is no
    smarter thing for PyTorch to dispatch to, because the work is one pass of copies. So unlike
    `eager_sdpa` this is not a hard baseline, it is the same algorithm, and a speedup over it means
    only that the emitted kernel moves bytes better than `torch.contiguous`.
    """
    return group_layout(x, batch=batch, heads=heads)


#: Fusion pattern -> group reference, keyed by the op *kinds* the group covers, so a difftest
#: harness dispatches on the group's structure and never on its id. The key order is the group's
#: op order; the reference's positional arguments are the group's inputs in graph order, which is
#: also the order a lowered region's host entry takes them.
#:
#: `("layout",)` previously had deliberately no entry, on the reasoning that a boundary layout is
#: realized as an index map over the group's slices (agent-contract §4) rather than as a kernel, so
#: there would be nothing for G4 to execute and a `layout` group reaching G4 was a planning bug.
#:
#: **That reasoning was true when written and is now false.** The sm86 `layout` template emits a
#: real kernel with its own grid and block shape, which writes every output element once, and which
#: is correct only where `Dh == tile.k` (its host entry `TORCH_CHECK`s this, because the flat column
#: offset `(h + t*H)*tile.k` is an index and padding cannot repair an index). A kernel that executes
#: must be judged, so the entry is registered. Leaving it absent made `group_case` raise and G4
#: report `D-CRASH`, which reads as a harness fault rather than as the missing reference it was.
#:
#: One entry's return type is wider than the rest: `("layout",)`'s split direction produces the
#: three head tensors its op declares, so the value type admits a tuple. A reference returning a
#: tuple is a statement that the region has several outputs, not a convenience.
GROUP_REFERENCES: dict[tuple[str, ...], Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]] = {
    ("linear",): group_linear,
    ("rmsnorm",): group_rmsnorm,
    ("rmsnorm", "linear"): group_norm_gemm,
    ("sdpa",): group_sdpa,
    ("layout",): group_layout,
}

#: Fusion pattern -> eager latency baseline, same keys and argument order as `GROUP_REFERENCES`.
#: `GROUP_REFERENCES` judges correctness, these are what a lowered region is timed against; using
#: the fp32 oracle as a timing baseline would flatter every kernel measured against it.
GROUP_BASELINES: dict[tuple[str, ...], Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]] = {
    ("linear",): eager_linear,
    # The block's `norm` region is a standalone `("rmsnorm",)`, and this key was missing -- so
    # `_cases` set `baseline=None` and both `norm` rows reported `torch_ms: null`. That null was
    # honest output, not a bug: the two rows were simply excluded from `geomean_speedup`, which is
    # why the first whole-block G5 covered 8 of 12 rows. See `geomean_coverage` in `harness/check`.
    ("rmsnorm",): eager_rmsnorm,
    ("rmsnorm", "linear"): eager_norm_gemm,
    ("sdpa",): eager_sdpa,
    ("layout",): eager_layout,
}


def graph_qkv_proj() -> dict[str, Any]:
    return {
        "graph": "qkv_proj",
        "params": ["M", "K", "N"],
        "assume": ["K % 8 == 0"],
        "tensors": {
            "x": {"shape": ["M", "K"], "dtype": "f16"},
            "w": {"shape": ["N", "K"], "dtype": "f16", "weight": True},
            "y": {"shape": ["M", "N"], "dtype": "f16", "out": True},
        },
        "ops": [{"id": "qkv_proj", "kind": "linear", "in": ["x", "w"], "out": ["y"]}],
    }


def graph_norm_qkv() -> dict[str, Any]:
    """The `norm_gemm` pattern on its own: RMSNorm -> QKV projection, nothing else.

    The attention block's first two ops, lifted into a graph a run can be initialized from, so the
    fused region can be gated end to end without the SDPA groups (which G1 still rejects as
    `S-UNSUPPORTED`) standing in the way. Its params are `M`, `N`, `K`, so the `qkv_v0` shape set
    binds it.
    """
    return {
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


def graph_attention_block() -> dict[str, Any]:
    return {
        "graph": "attention_block",
        "params": ["B", "S", "D", "H"],
        "assume": ["D % H == 0"],
        "tensors": {
            "x": {"shape": ["B * S", "D"], "dtype": "f16"},
            "g": {"shape": ["D"], "dtype": "f16", "weight": True},
            "w_qkv": {"shape": ["3 * D", "D"], "dtype": "f16", "weight": True},
            "w_o": {"shape": ["D", "D"], "dtype": "f16", "weight": True},
            "h": {"shape": ["B * S", "D"], "dtype": "f16"},
            "qkv": {"shape": ["B * S", "3 * D"], "dtype": "f16"},
            "q": {"shape": ["B", "H", "S", "D / H"], "dtype": "f16"},
            "k": {"shape": ["B", "H", "S", "D / H"], "dtype": "f16"},
            "v": {"shape": ["B", "H", "S", "D / H"], "dtype": "f16"},
            "o": {"shape": ["B", "H", "S", "D / H"], "dtype": "f16"},
            "o2": {"shape": ["B * S", "D"], "dtype": "f16"},
            "y": {"shape": ["B * S", "D"], "dtype": "f16", "out": True},
        },
        "ops": [
            {"id": "norm", "kind": "rmsnorm", "in": ["x", "g"], "out": ["h"], "eps": 1.0e-6},
            {"id": "qkv", "kind": "linear", "in": ["h", "w_qkv"], "out": ["qkv"]},
            {"id": "split", "kind": "layout", "in": ["qkv"], "out": ["q", "k", "v"]},
            {"id": "attn", "kind": "sdpa", "in": ["q", "k", "v"], "out": ["o"], "causal": False},
            {"id": "merge", "kind": "layout", "in": ["o"], "out": ["o2"]},
            {"id": "out", "kind": "linear", "in": ["o2", "w_o"], "out": ["y"]},
        ],
    }


TASK_SHAPES = {
    "qkv_v0": [
        {"M": 128, "K": 1024, "N": 3072},
        {"M": 1000, "K": 1000, "N": 3000},
        {"M": 1, "K": 64, "N": 64},
    ],
    "block_v0": [
        {"B": 2, "S": 77, "D": 1024, "H": 16},
        {"B": 1, "S": 8, "D": 256, "H": 8},
    ],
}
