# GPU session 20261215-201011-DESKTOP-B4P9GC3

- host: `DESKTOP-B4P9GC3`  ·  sm: `sm_86`  ·  cuda_available: `yes`
- commit: `bcdd1a8`
- stages requested: `env tests gates qkvcompile blk blkall latency mutants portability cost sanitizer`

| stage | status | exit | seconds | artifact |
|---|---|---:|---:|---|
| env | ok | 0 | 0 | env.json |
| tests | ok | 0 | 142 | - |
| gates | ok | 0 | 35 | 20261215-201011-DESKTOP-B4P9GC3/gates |
| qkvcompile | ok | 0 | 6 | qkv_baselines.csv |
| latency | ok | 0 | 8 | block_latency.csv |
| baselines | ok | 0 | 10 | baselines.csv |
| blk1024 | ok | 0 | 35 | 20261215-201011-DESKTOP-B4P9GC3/blk1024 |
| blk256 | ok | 0 | 14 | 20261215-201011-DESKTOP-B4P9GC3/blk256 |
| blkall | ok | 0 | 44 | 20261215-201011-DESKTOP-B4P9GC3/blkall |
| mutants | ok | 1 | 107 | mutants/ |
| portability | ok | 0 | 13 | portability/ |
| cost | ok | 0 | 1 | cost_model.csv |
| sanitizer | skipped | - | 0 | - |

Full logs: `gpu/out/20261215-201011-DESKTOP-B4P9GC3/<stage>.log`. Environment: `gpu/out/20261215-201011-DESKTOP-B4P9GC3/env.json`.
