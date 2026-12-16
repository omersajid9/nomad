# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.437 | 0.286 | 0.255 | 1.53× | 1.72× | compile |
| b4s256d1024h16 | 0.601 | 0.380 | 0.396 | 1.58× | 1.52× | sdpa |
| b4s1024d1024h16 | 3.449 | 1.552 | 1.605 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.199 | 2.753 | 2.634 | 1.53× | 1.59× | compile |
| b2s77d1024h16 | 0.473 | 0.264 | 0.254 | 1.79× | 1.86× | compile |
| b2s256d1024h16c | 0.571 | 0.291 | 0.282 | 1.96× | 2.03× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.80×.
