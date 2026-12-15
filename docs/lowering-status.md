# Pipeline status: QKV end to end, full block still PKIR v0.2

**Updated 2026-11-15** after merging `origin/hkohli/lower-cuda` and wiring the gate stack.

## What now works

| stage | state |
|---|---|
| PyTorch → `graph.yaml` | one bias-free linear via `--from-export`; the reference attention block is recognized structurally and mapped to the canonical graph |
| `graph.yaml` → plan/catalog | partition, pattern, order, layout and rewrite checks (G1) |
| plan → PKIR | scaffolded GEMM template; agent edits `plan.yaml` and `kernels/*.pkir.yaml` |
| PKIR → CUDA | `src/nomad/lowering/cuda/tiled_gemm.py` emits the tiled-GEMM extension source |
| CUDA → PTX | `nomad lower --ptx` / G3 when `nvcc` is on PATH; device-only source compiles with `nvcc -ptx` |
| G2 | slot-discipline verifier (`V-*`) checks async/full/free and epilogue edges |
| G4 | builds the lowered extension and compares each shape to `F.linear`; `D-*` diagnostics |
| G5 | CUDA-event timing and speedup; cost estimate on hosts without hardware |
| agent | `nomad agent` defaults to OpenRouter + `deepseek/deepseek-v4.1-flash-1214` through the file-update protocol |

The QKV region is admitted through **G3 on a CPU checkout** (source generated; PTX if `nvcc`
exists). **G4/G5 require the `sm86` GPU box**; on this Mac G4 returns `D-UNAVAILABLE`, not a fake
pass.

## Verified here

```text
uv run pytest -m "not gpu and not nki"  ->  73 passed
G2 (canonical qkv)                      ->  admitted
G3 (canonical qkv)                      ->  lowered/qkv_proj.cu, 37,888 B shared, 128 threads
G4 (this Mac)                           ->  D-UNAVAILABLE (no CUDA runtime)
generated device source                 ->  nvcc 12.6.3 -arch=sm_86 -ptx succeeds (22,933 B PTX)
```

The PTX was compiled in the `nvidia/cuda:12.6.3-devel-ubuntu22.04` container; no GPU was needed
for `nvcc -ptx`.

## Missing, by scope

1. **Full attention-block lowering — now a G3 gap, not a G1 one.** All six regions (`rmsnorm`,
   `qkv`, `split`, `attn`, `merge`, `out`) pass **G1 and G2**: PKIR v0.2 added reductions,
   broadcasts, `exp`/`rsqrt` and layout transforms, and v0.3 (`docs/portability-contract.md` §10)
   added the carried running-softmax state and causal masks. Four of them now stop at G3 with a
   **located `L-TEMPLATE`** because no CUDA template covers them yet. The question moved to where
   the contract says it belongs: G1 asks whether the IR can express the region, G3 whether a
   backend can realize it.
2. **Symbolic equivalence (G2 v1).** The current verifier checks slot discipline and bounds, not
   region equivalence. G4 supplies the numeric oracle check. `V-EQUIV` remains a declared code with
   no implementation — the proposal's own fallback (static plus differential) is what exists.
3. **NKI lowering — landed, simulator-verified, partial.** `src/nomad/lowering/nki/` lowers tiled
   GEMM, RMSNorm and softmax (row and column) to real `neuronx-cc` NEFFs, verified against
   `nki.simulate` over 30 shape/region combinations with every `max_rel ≤ 4.9e-4` (one f16 ulp).
   Not covered: `layout kind: split`/`merge`, a matmul fused with a reduction, and the gain variant
   of RMSNorm — each refused with a located `L-TEMPLATE`. Nothing has executed on silicon.
4. **GPU validation — partially done, on the collaborator's box.** `qkv_proj` is **admitted through
   G5 on a real RTX 3070 (sm_86)**: G4 `max_abs_err 0.0625` with 0 of 393,216 mismatched, G5
   `kernel_ms 0.0476` vs `torch_ms 0.0460` (speedup 0.966, i.e. slightly slower than torch at that
   shape). The fused RMSNorm→QKV kernel ran for the first time and **missed its tolerance** at 3 of
   393,216 elements (`max_abs_err 0.125`) — unresolved; see `gpu/REQUESTS.md`. This machine has no
   NVIDIA GPU, so everything here is still source plus PTX only.
5. **Measured block latency and ablations.** Real eager / SDPA / `torch.compile` baselines exist
   from the GPU box, but **the NOMAD column of experiment 1 is empty at every shape** because the
   block has no admitted whole-block workspace — see item 1. The ± gates ablation has run (13
   mutants; 12/13 caught with gates, 7/13 tests-only here, 10/13 tests-only on a GPU where G4 can
   decide), and the retarget experiment reaches its target of 1 file changed and 0 PKIR edits.
6. **Agent reliability.** The local 2.9B reasoning model completes a scaffold edit/repair, but
   its full-file rewrite of the GEMM template produced an invalid slice in a manual trial. The
   default now points at OpenRouter `deepseek/deepseek-v4.1-flash-1214`; the driver still rejects any
   malformed response with a located diagnostic, never a silent edit.
