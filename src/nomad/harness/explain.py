"""``nomad explain CODE`` documentation for the initial diagnostic codes."""

from __future__ import annotations

EXPLAIN: dict[str, str] = {
    "P-SCHEMA": (
        "A YAML document does not match its pydantic schema: missing required key, wrong type, "
        "or an expression that cannot be parsed. Fix the pointed-to line."
    ),
    "P-UNKNOWN-KEY": (
        "A mapping contains a key the schema does not define. PKIR and the plan are closed "
        "vocabularies; remove the key or use the nearest allowed one."
    ),
    "S-PARTITION": (
        "plan.groups must be an ordered partition of graph.ops: every op exactly once, groups "
        "contiguous in graph order, and every group's pkir file present under kernels/."
    ),
    "S-ORDER": ("A group reads a tensor produced by a later group. Reorder groups topologically."),
    "S-PATTERN": (
        "A group's op kinds do not match the fusion pattern named in plan.groups[*].pattern, "
        "or the pattern is not in catalog.yaml."
    ),
    "S-LAYOUT": (
        "A layout names an unknown tensor, a tensor that does not cross a group boundary, or a "
        "layout not in the catalog's layout set."
    ),
    "S-REWRITE": (
        "A rewrite rule is unknown, duplicated, or its side condition does not hold on this "
        "graph (for example fold_norm_gain needs a weight gain feeding a linear)."
    ),
    "S-CAPABILITY": (
        "A PKIR construct is not available on the target DeviceSpec, or a region does not match "
        "its group boundary (kernel name, tensors, out flags, roles, slots)."
    ),
    "S-SLICE": (
        "A slice names an undeclared tensor or buffer, is empty, exceeds its extent without "
        "pad: zero / mask: true, or addresses a staged buffer without a trip index."
    ),
    "S-PLACEMENT": (
        "placement names neither the target device nor the reserved `default` key, or "
        "workers/worker_tile (legacy spelling: warps/warp_tile) exceed the device's runtime, do "
        "not divide the tile, or do not match capabilities.matmul.shapes."
    ),
    "S-CAPACITY": (
        "The region's shared or register footprint exceeds the target DeviceSpec's memory tier. "
        "Reduce tile sizes or stages."
    ),
    "S-UNSUPPORTED": (
        "The group needs a construct PKIR v0.1 cannot express (reductions, online softmax, "
        "layout transforms, or a norm-GEMM epilogue). It is scaffolded but cannot be admitted "
        "until PKIR v0.2."
    ),
    "V-OOB": (
        "Verifier: an index provably leaves the bounds of the buffer or tensor it addresses, or a "
        "slot or operand names a buffer the region does not declare. Buffer indexing is decided "
        "exactly; tensor indexing is checked against a bounded set of shape witnesses, so an "
        "absent diagnostic is not a proof of safety. Add the missing `pad`/`mask`, or fix the "
        "slice."
    ),
    "V-RACE": (
        "Verifier: a declared copy/matmul/store edge is missing, or a slot is malformed. "
        "Async producers must signal full; staged consumers must wait for free."
    ),
    "V-DEADLOCK": (
        "Verifier: the declared wait/signal slots form a cycle, so no execution order satisfies "
        "them and the region would hang. Break the cycle: a staged consumer waits for `free` and "
        "signals `full`, never the reverse."
    ),
    "V-EQUIV": (
        "Verifier: the region provably computes a different function from its group's reference. "
        "The region is instantiated at one small admissible shape and its body interpreted "
        "exactly -- every buffer element is a symbolic expression over symbolic input elements, "
        "not a float -- then compared with the reference over the same inputs. There is no "
        "tolerance: sums are canonicalized as multisets of products, so reassociating or "
        "recommuting an accumulation is never a difference, and dtype rounding is not modelled at "
        "all (that is G4's). `exp` and `rsqrt` are compared as opaque injective functions, so "
        "`rsqrt(mean + eps)` and `rsqrt(mean) + eps` differ while nothing is claimed about their "
        "numerics. The message carries the symbolic residual as evidence and, when the residual's "
        "shape provably names one, the edit that closes it -- which extent a reduced sum was never "
        "divided by, which factor is missing, or how many of the reference's products the region "
        "never accumulates. It also reports a second, narrower fact that needs no reference and so "
        "reaches attention too: a valid output element must not depend on a source position the "
        "caller never supplied. `pad: zero` is sound only while the padded lane is still zero "
        "where it is additively accumulated -- padding a ragged contracted axis is fine, since the "
        "product is zero, but `exp(0 - m)` in a softmax denominator corrupts every row, and no "
        "store `mask: true` undoes a contamination arriving along the reduction axis. A `mask` on "
        "the edge launders it. A contaminated row `max` is NOT reported: softmax is invariant to "
        "the constant it subtracts. Agreement is decided for the probed shape only and is NOT a "
        "proof for every shape; a region outside the covered class (equivalence for attention and "
        "softmax, `layout` split/merge, `+inf`, an uninterpretable instance) is skipped, not "
        "passed, and an instance that never padded proves nothing about the ragged path."
    ),
    "L-TARGET": (
        "Lowering: no backend or template exists for the target DeviceSpec. The backend comes from "
        "`backend` (cuda | nki), or from `arch` when it is absent."
    ),
    "L-TEMPLATE": (
        "Lowering: the region does not match the available template (shape, slice, operand "
        "layout, or placement). The pointer names the rejected field."
    ),
    "L-RESOURCE": (
        "Lowering: register or shared over-subscription; change tiles, stages or placement."
    ),
    "L-TOOLCHAIN": (
        "Lowering: the backend's compiler is not available on this machine (nvcc for cuda, "
        "neuronx-cc for nki), or the backend itself is not installed. The generated source is "
        "still written under lowered/."
    ),
    "L-COMPILE": (
        "Lowering: the generated source failed to compile; see log.jsonl for compiler output."
    ),
    "D-UNAVAILABLE": (
        "Difftest: this host cannot run the backend's oracle - no CUDA runtime for cuda, no nki "
        "package for the nki simulator - so no lowered kernel can be exercised."
    ),
    "D-MISMATCH": "Difftest: lowered output differs from the PyTorch reference over a shape.",
    "D-NONFINITE": (
        "Difftest found NaN/Inf (reserved; compare uses non-finite values as mismatches)."
    ),
    "D-CRASH": "Difftest: the lowered extension failed to build or the kernel raised.",
}
