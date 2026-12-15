# GPU session 20261215-053008-DESKTOP-B4P9GC3

- host: `DESKTOP-B4P9GC3`  ·  sm: `sm_86`  ·  cuda_available: `yes`
- commit: `65ea721`
- stages requested: `env tests gates qkvcompile latency mutants portability cost sanitizer`

| stage | status | exit | seconds | artifact |
|---|---|---:|---:|---|
| env | ok | 0 | 0 | env.json |
| tests | FAILED | 1 | 93 | - |
| gates | ok | 0 | 34 | 20261215-053008-DESKTOP-B4P9GC3/gates |
| qkvcompile | ok | 0 | 7 | qkv_baselines.csv |
| latency | ok | 0 | 7 | block_latency.csv |
| baselines | ok | 0 | 7 | baselines.csv |
| mutants | ok | 1 | 108 | mutants/ |
| portability | ok | 0 | 12 | portability/ |
| cost | ok | 0 | 1 | cost_model.csv |
| sanitizer | skipped | - | 0 | - |

Full logs: `gpu/out/20261215-053008-DESKTOP-B4P9GC3/<stage>.log`. Environment: `gpu/out/20261215-053008-DESKTOP-B4P9GC3/env.json`.
