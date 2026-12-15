# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.388 | 0.242 | 0.216 | 1.60× | 1.80× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.442 | 1.546 | 1.605 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.208 | 2.758 | 2.641 | 1.53× | 1.59× | compile |
| b2s77d1024h16 | 0.451 | 0.242 | 0.250 | 1.86× | 1.80× | sdpa |
| b2s256d1024h16c | 0.619 | 0.315 | 0.321 | 1.96× | 1.93× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.78×.
