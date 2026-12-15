# GPU agent → orchestrator: code change requests

The agent on the GPU box **does not edit project code**. When a run is blocked by something in
`src/`, `tests/` or the experiment runners, it appends an entry here instead. The orchestrating
agent on the Trainium box reads this file on every poll and schedules the fix.

Append new entries at the **bottom**. Do not delete or rewrite old ones — the orchestrator marks
them resolved rather than removing them, so the history of what the GPU session hit stays readable.

Use this shape, and **paste the real error text**, not a paraphrase:

```markdown
### <short title>
- **date:** YYYY-MM-DD
- **stage:** gates | tests | latency | mutants | portability | cost | sanitizer
- **file:line:** src/nomad/... (if known; omit if not)
- **what happened:** <the real error, pasted verbatim>
- **repro:** <the exact command you ran>
- **why it blocks:** <what cannot be measured until this is fixed>
- **status:** open
```

---

## Open

### `transpose_b: false` is rejected by the CUDA template but charged as a harness error, so m09 cannot count as a gate catch
- **date:** 2026-12-15
- **stage:** mutants
- **file:line:** src/nomad/lowering/cuda/tiled_gemm.py:254 (same message in `lowering/nki/tiled_gemm.py:180` and `lowering/cuda/fused_norm_gemm.py:244`)
- **what happened:** `run_study.py --gates full` reports `m09-no-transpose` as `harness_error`, not `caught`:

  ```
  m09-no-transpose,semantic,non-transposed weight,full,G5,sm86,{group}.pkir.yaml/body/1/for/body/2/matmul/transpose_b,G3,L-TEMPLATE,,,,2,harness_error,ERROR: harness_error,"exit 2, no report written",G3,admitted,absent,,
  ```

  The CLI did write a report; it exits **2** on purpose (`_lower_exit_code`: G1+G2 passed, lowering refused → charged to us). Report:

  ```json
  {"contract":0,"submission":4,"verdict":"rejected","gate":"lower",
   "diagnostics":[{"code":"L-TEMPLATE","file":"kernels/qkv_proj.pkir.yaml","line":116,
   "pointer":"/body/1/for/body/2/matmul/transpose_b","message":"only W[N, K] operands","group":"qkv_proj"}]}
  ```

  Under `--gates tests-only` the same mutant is a plain rejection (exit 1, caught at G3).
- **repro:**
  ```sh
  python experiments/bug_injection/run_study.py \
    --out gpu/out/manual/m09 --workdir gpu/out/manual/m09ws \
    --only m09-no-transpose --gates full
  PYTHONPATH=src python -m nomad.harness.cli check \
    gpu/out/manual/m09ws/full_m09-no-transpose --upto G5
  ```
- **why it blocks:** the full-gate bug-injection table reads 12/13 caught with one `harness_error`. Until either G1 rejects `transpose_b: false` with `S-UNSUPPORTED` or `tiled_gemm` lowers it, the paper cannot state a single caught/undecided number for m09. This is not a GPU-only issue: it reproduces on CPU.
- **status:** open

## Resolved

_(none yet)_
