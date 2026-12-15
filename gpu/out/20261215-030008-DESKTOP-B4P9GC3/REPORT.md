# GPU session 20261215-030008-DESKTOP-B4P9GC3

- host: `DESKTOP-B4P9GC3`  ·  sm: `sm_86`  ·  cuda_available: `yes`
- commit: `2a5b35e`
- stages requested: `env tests gates qkvcompile latency mutants portability cost sanitizer`

| stage | status | exit | seconds | artifact |
|---|---|---:|---:|---|
| env | ok | 0 | 0 | env.json |
| tests | FAILED | 1 | 25 | - |
| gates | ok | 0 | 25 | 20261215-030008-DESKTOP-B4P9GC3/gates |
| qkvcompile | ok | 0 | 7 | qkv_baselines.csv |
| latency | ok | 0 | 7 | block_latency.csv |
| baselines | ok | 0 | 8 | baselines.csv |
| mutants | ok | 1 | 100 | mutants/ |
| portability | ok | 0 | 9 | portability/ |
| cost | ok | 0 | 2 | cost_model.csv |
| sanitizer | skipped | - | 0 | - |

Full logs: `gpu/out/20261215-030008-DESKTOP-B4P9GC3/<stage>.log`. Environment: `gpu/out/20261215-030008-DESKTOP-B4P9GC3/env.json`.
