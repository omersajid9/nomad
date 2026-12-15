# G4 tolerances — what a differential test may admit, and why

This file exists because of one result. On 2026-12-15 the fused RMSNorm → QKV region executed on an
RTX 3070 (sm86) for the first time and failed its own G4:

```text
ShapeResult(shape='128x1024x1024x3072', ok=False, error=None,
            max_abs_err=0.125, mismatched=3, numel=393216, worst_index=(34, 682))
```

Three elements in 393,216 are the whole difference between *admitted* and *rejected* for the
project's headline fused region, so the question "is the kernel wrong or is the test wrong?" had to
be answered by derivation rather than by trying numbers until the bar went green. The answer, and
the method, generalize to every region added after this one — hence a document rather than a commit
message.

**Summary.** The kernel is right; the *form* of the test's tolerance was wrong. `ATOL = RTOL = 2e-2`
assumes every error term is proportional to the result. The fused region has one that is not: a
tensor-core realization is obliged to round the normalized activation into an f16 MMA operand, which
costs an absolute error proportional to the **operands** and therefore surviving undiminished when
the dot product cancels. `nomad.difftest.groups.GROUP_ATOL` now carries that floor per fusion
pattern, derived from the case's own operands. `RTOL` is unchanged, and so is every other
difftest's tolerance.

---

## 1. The rule, and what each half of it has to bound

G4 compares with `torch.isclose`'s rule, fixed at `atol = rtol = 2e-2` by `docs/pkir-spec.md` §8:

```text
accept element (i, j)  iff  |y_ij - ref_ij| <= atol + rtol * |ref_ij|
```

`rtol` bounds the error terms that scale with the result. `atol` bounds everything else. The two are
not interchangeable, and which of them a given error source lands in is a property of the
*realization*, not a matter of taste.

## 2. The error terms of a `norm_gemm` realization

The oracle is `reference.block.group_norm_gemm`: `h = x * rsqrt(mean_k(x^2) + eps) * g` then
`y = h @ w^T`, all in fp32, rounded to f16 exactly once at the end. It deliberately does **not**
round `h`: a fused region never materializes `h`, so rounding it in the oracle would hold the kernel
to an intermediate the fusion exists to avoid.

With `u16 = 2^-11` and `u32 = 2^-24` (unit roundoff = half an ulp, relative) and
`gamma_n(u) = n*u / (1 - n*u)`:

| # | source | size | proportional to | covered by |
|---|---|---|---|---|
| E1 | `h` rounded once into the f16 MMA operand | `u16 * sum_k abs(h_ik) abs(w_jk)` ≈ **0.34** at K=1024 | the **operands** | `atol` |
| E2 | fp32 MMA accumulation over K | `gamma_K(u32) * sum_k abs(h_ik) abs(w_jk)` ≈ 0.04 (worst case; ~1e-5 measured) | the operands | `atol` |
| E3 | `rsqrt`, per declared capability | `1e-3 * abs(y)`, one coherent factor per row | the result | `rtol` |
| E4 | the f16 store, candidate's and oracle's | `2 * u16 * abs(ref)` = `9.8e-4 * abs(ref)` | the result | `rtol` |

E3 is `capabilities.transcendental.max_rel_error`, which both the sm86 and trn2 DeviceSpecs declare
as `1e-3`. The gate must admit any realization inside the declared capability, so E3 is budgeted at
its declared value and not at what `rsqrtf` actually delivers (~1e-7). The row statistic itself is
fp32 in the kernel and fp32 in the oracle over the same f16 inputs, and `eps` is inside the `rsqrt`
in both; neither contributes a term.

**`RTOL = 2e-2` is therefore sound and is left alone:** the relative budget it has to cover is
`E3 + E4 = 1.978e-3`, so the spec's constant covers it ten times over.

**`ATOL = 2e-2` is not sound, and no constant can be**, because E1 does not scale with `|ref|`.

## 3. The absolute floor, derived

For one output element the candidate computes `sum_k fl16(h_ik) * w_jk` where the oracle computes
`sum_k h_ik * w_jk`, with `fl16(h) = h * (1 + d)`, `abs(d) <= u16`, **one rounding per term** (not a
chain), and sums the products in an fp32 accumulator. So

```text
abs(y_ij - ref_ij)  <=  (u16 + gamma_K(u32)) * sum_k abs(h_ik) * abs(w_jk)  +  (E3 + E4)
```

which is Higham, *Accuracy and Stability of Numerical Algorithms* 2nd ed., Lemma 3.1, applied to an
operand that was rounded once *before* the dot product rather than during it. Scalarized over the
output tile — `compare` takes a scalar, so it must be one that covers every element — this is
exactly `nomad.difftest.groups.norm_gemm_atol`:

```text
atol_floor = (u16 + gamma_K(u32)) * max_ij sum_k abs(h_ik) * abs(w_jk)
```

one fp32 GEMM of `abs(h)` against `abs(w)`, alongside the one G4 already runs for the reference.

### Why a constant cannot do this job

`sum_k abs(h_k) abs(w_k)` is a property of the operands and of K, not of the result. Two
consequences, both of which the measurements below show:

* **It survives cancellation.** `atol + rtol*abs(ref)` is smallest exactly where the region is least
  able to be accurate — at an output whose terms cancelled — while the operand quantization that
  produced the miss is unchanged there. At K = 1024 with unit-variance operands the floor is ~0.34
  while `abs(ref)` can be ~0.
* **It grows with K.** The worst case grows like `K` (every rounding adversarial); the *observed*
  error grows like `sqrt(K)` (random signs, `u16 * norm2(h .* w)`). `ATOL = 2e-2` is, to two digits,
  the floor at the smallest binding in `qkv_v0` (K = 64 → 0.0204). It was never wrong at the shapes
  it was used on; it was a K-dependent quantity written as a constant.

The unfused `single` linear region needs none of this: its operands arrive from global memory
already in f16, so it has no E1 term at all and its error really is relative. That is why
`GROUP_ATOL` is keyed by fusion pattern and why this change does not touch the tolerance of any
difftest that currently passes.

## 4. The evidence

This host has no NVIDIA GPU, so the kernel cannot be executed here. `tmp/fused-acc/model.py` instead
re-implements the *emitted algorithm* step by step on the CPU — the fp32 row statistic in the
kernel's tile order, the literal divisor, `rsqrt`, `scale = f32(Gs[c]) * inv[r]`, the single
`__float2half` into the operand tile, the fp32 accumulation MMA_K at a time, the f16 store — and
compares it to the same oracle over the same input generator. The CUDA RNG stream differs from the
CPU one, so this reproduces the *rate*, not the same element indices.

```text
M=128 K=1024 N=3072, atol=rtol=2e-2, numel 393216
  seed 0:  3 mismatched, max_abs_err 0.0625      (hardware: 3 mismatched, max_abs_err 0.125)
  seed 1:  1 mismatched, max_abs_err 0.125
  seed 2:  5 mismatched, max_abs_err 0.125
  abs(ref) at the mismatched elements: <= 0.32   with rms abs(ref) = 32, max abs(ref) = 151
  abs(ref) at the max_abs_err element: ~131      -- threshold there is 2.64, so it is not a miss
  max(abs(err) / tolerance) over all elements:   1.006 - 1.174  (i.e. it fails, barely, every time)
```

Both halves of the diagnosis are in those numbers. The elements that miss are three orders of
magnitude below the typical output: they are cancelled dot products, where `rtol * abs(ref)`
contributes nothing and `2e-2` alone has to cover the operand quantization of a length-1024 f16 dot
product, which it cannot. And `max_abs_err = 0.125` is not a mismatch at all — it is one ulp of f16
at magnitude 128–256, i.e. the output rounding E4 at the largest element in the tensor.

With the derived floor, over all three `qkv_v0` bindings:

```text
binding                numel      floor   rms abs(ref)   max_abs_err   margin   at 2e-2
M128  K1024 N3072     393216     0.3443         31.867        0.0625    0.086    3 miss
M1000 K1000 N3000    3000000     0.3315         30.410        0.1250    0.081   10 miss
M1    K64   N64            64     0.0204          6.743        0.0078    0.126    0 miss
```

`margin` is `max(abs(err) / (atol + rtol*abs(ref)))`; below 1 passes. The kernel sits at 8–13% of
its bound, so the pass is not a scrape.

## 5. What the floor still catches — and what G4 was never the right gate for

A tolerance is only honest if you also state what it stops seeing. Raising the absolute floor can
only change the verdict for elements with `abs(ref) < atol/rtol` ≈ 17; above that the `rtol` term
dominated before and after. So the question is what defect produces a *sub-0.34 absolute* error at a
cancelled output. Measured against the oracle at the failing binding:

```text
candidate                                     max_abs_err   miss at 2e-2   miss at the floor
the emitted kernel (one f16 round, fp32 acc)       0.0625              3                   0
no gain (g == 1)                                 228.0000         390586              388344
mean divided by K/2                               45.1250         392468              380738
h rounded to f16 twice                             0.1250             67                   0
f16 accumulator instead of fp32                    0.4375           2148                   0
row scale rounded to f16 first                     0.1250              1                   0
```

The semantic defects — the ones G4 exists for — are caught by five or six orders of magnitude. The
three that the floor stops seeing are all *precision* defects, and G4 is not the gate that owns
them. Mutating the declared region into each of them:

```text
f16 matmul accumulator  (/buffers/acc)   -> G1  S-CAPABILITY  /body/6/for/body/7/matmul/acc
f16 epilogue tile       (/buffers/C)     -> G1  S-CAPABILITY  /buffers/C/stride/0
f32 MMA operand tile    (/buffers/A)     -> G1  S-CAPABILITY  /body/6/for/body/7/matmul/a
f16 row statistic       (/buffers/sq)    -> G3  L-TEMPLATE    /buffers/sq
f16 square tile         (/buffers/Xsq)   -> G3  L-TEMPLATE    /buffers/Xsq
f16 row/col scale tile  (/buffers/st)    -> G3  L-TEMPLATE    /buffers/st
```

Every precision-reducing realization of this region is rejected **before G4 runs**, by the declared
capability or by the template. The one case nothing catches is rounding `h` twice instead of once
(error × √2, which is inside any tolerance that admits rounding it once); what holds that is the
source-level obligation in `lowering/cuda/fused_norm_gemm.py` and the mutation study, not an
absolute tolerance. Stating that is better than implying G4 covers it.

## 6. The tighter bound that was available, and why it was not taken

The probabilistic rounding-error model (Higham & Mary 2019) treats the `d_k` as independent,
mean-zero and bounded by `u16`; Hoeffding plus a union bound over `numel` elements at a false-failure
budget `p` then gives

```text
atol_prob = lambda * u16 * max_ij norm2(h_i .* w_j),   lambda = sqrt(2 * ln(2 * numel / p))
```

which is 0.159 at the failing binding (`lambda = 6.40` for `numel = 393216`, `p = 1e-3`) against the
worst case's 0.344 — 2.2× tighter, and it grows like `sqrt(K)` rather than `K`. It was not taken.
Its only advantage over the worst-case bound is a 11–30 element catch on the f16-accumulator mutant,
which §5 shows G1 already rejects statically; against that it introduces a false-failure probability,
a dependence on `numel`, and a tunable `p`. For a project whose claim is *sound* admission, a bound
with no free parameter — `u16` and `u32` are properties of the formats, K is the shape,
`sum abs(h) abs(w)` is the data — is worth 2.2×. If a future region needs the tighter one, the
derivation is here and the swap is one function.

## 7. The rule for the next region

1. Write down every error term of the *realization*, and for each, what it is proportional to.
2. Terms proportional to the result go in `rtol`; check the budget rather than assuming it.
3. Terms proportional to the operands go in `atol`, **derived from the operands** — a region whose
   realization must round an intermediate that the oracle keeps in fp32 always has one.
4. Scalarize with `max` over the output, because the comparison takes a scalar.
5. Measure the margin, and publish what the tolerance stops catching along with what it catches.
6. If the derived floor is not well below the thing the test is supposed to see, the region's
   accuracy is the problem, not the tolerance.
7. **Record the threshold with the verdict.** `ShapeResult` now carries the `atol` and `rtol` that
   `compare` actually used, and `harness/check.py` copies them into `metrics.difftest` with the
   rest of the result, so `diagnostics/latest.json` says what a "G4: match" matched *to*. Once
   rule 3 makes the absolute tolerance a function of the case's operands, a recorded verdict
   without its own threshold cannot be re-derived by anyone reading the artifact — the reader
   would have to re-run the data to learn what the bar was, which is exactly the unfalsifiable
   claim this file exists to avoid. Both fields are `None` when **no element was compared** (a
   crash, or a shape/dtype mismatch), so an absent threshold always reads as "nothing was judged"
   and never as "the default was used".

## 8. What is not verified

The conclusion is **unverified on hardware**. Everything in §4 was produced by a CPU model of the
emitted algorithm, not by the kernel: this box has no NVIDIA driver. What the GPU box must run is
`tests/unit/test_fused_difftest.py::test_the_fused_kernel_matches_its_reference_on_the_gpu`, which
now prints an `evidence` dict carrying the derived floor, the verdict, `max_abs_err`, and whether the
elements that still miss `2e-2` are the near-zero ones this derivation predicts. One run confirms or
refutes the whole analysis.

**Both of those are now closed by measurement.**

The confirming run came back from the RTX 3070 and the derivation holds: predicted floor ≈ 0.344,
**measured `atol_floor` 0.34662**; `max_abs_err` **0.125** at a `|ref|` of **0.282** while
`max|ref|` is **154.875** — the cancellation signature the analysis predicts, not the largest
element. The prediction was falsifiable and stated as such beforehand ("if `max_abs_err` comes back
near 0.34 the CPU model is wrong and this must be reopened"); it did not. The kernel sits at 0.36 of
its own bound, where a tolerance fitted to the observed failure would have landed just above 0.125.

`ShapeResult` now carries the `atol` and `rtol` a verdict was reached at, `None` meaning *nothing
was compared* rather than "the default". Because `_run_case` compares at `max(atol, atol_floor)`,
the **derived** floor is what gets recorded. Measured on CPU for the fused group over `qkv_v0`:
`0.34430 / 0.33149 / 0.02035` — three different per-binding floors, all three above the standing
`ATOL = 2e-2`, while an unfused `single` `linear` group records a plain `2e-2`. That difference was
previously invisible in the artifact.
