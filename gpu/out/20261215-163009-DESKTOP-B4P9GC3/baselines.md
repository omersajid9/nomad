# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.391 | 0.246 | 0.217 | 1.59× | 1.80× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.431 | 1.44× | 1.40× | sdpa |
| b4s1024d1024h16 | 3.439 | 1.546 | 1.608 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.209 | 2.755 | 2.638 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.525 | 0.281 | 0.290 | 1.86× | 1.81× | sdpa |
| b2s256d1024h16c | 0.553 | 0.286 | 0.306 | 1.94× | 1.81× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.74×.
