# GPU session 20261215-024012-DESKTOP-B4P9GC3

- host: `DESKTOP-B4P9GC3`  ·  sm: `sm_86`  ·  cuda_available: `yes`
- commit: `595c074`
- stages requested: `env tests gates latency mutants portability cost sanitizer`

| stage | status | exit | seconds | artifact |
|---|---|---:|---:|---|
| env | ok | 0 | 0 | env.json |
| tests | FAILED | 1 | 62 | - |
| gates | ok | 0 | 24 | 20261215-024012-DESKTOP-B4P9GC3/gates |
| latency | ok | 0 | 8 | block_latency.csv |
| baselines | ok | 0 | 9 | baselines.csv |
| mutants | ok | 1 | 98 | mutants/ |
| portability | ok | 0 | 12 | portability/ |
| cost | ok | 0 | 1 | cost_model.csv |
| sanitizer | skipped | - | 0 | - |

Full logs: `gpu/out/20261215-024012-DESKTOP-B4P9GC3/<stage>.log`. Environment: `gpu/out/20261215-024012-DESKTOP-B4P9GC3/env.json`.
