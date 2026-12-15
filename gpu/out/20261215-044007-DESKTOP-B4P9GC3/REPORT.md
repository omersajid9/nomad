# GPU session 20261215-044007-DESKTOP-B4P9GC3

- host: `DESKTOP-B4P9GC3`  ·  sm: `sm_86`  ·  cuda_available: `yes`
- commit: `6f3ad4e`
- stages requested: `env tests gates qkvcompile latency mutants portability cost sanitizer`

| stage | status | exit | seconds | artifact |
|---|---|---:|---:|---|
| env | ok | 0 | 0 | env.json |
| tests | FAILED | 1 | 67 | - |
| gates | ok | 0 | 26 | 20261215-044007-DESKTOP-B4P9GC3/gates |
| qkvcompile | ok | 0 | 6 | qkv_baselines.csv |
| latency | ok | 0 | 8 | block_latency.csv |
| baselines | ok | 0 | 7 | baselines.csv |
| mutants | ok | 1 | 105 | mutants/ |
| portability | ok | 0 | 13 | portability/ |
| cost | ok | 0 | 2 | cost_model.csv |
| sanitizer | skipped | - | 0 | - |

Full logs: `gpu/out/20261215-044007-DESKTOP-B4P9GC3/<stage>.log`. Environment: `gpu/out/20261215-044007-DESKTOP-B4P9GC3/env.json`.
