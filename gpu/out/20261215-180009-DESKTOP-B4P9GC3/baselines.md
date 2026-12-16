# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.390 | 0.246 | 0.233 | 1.58× | 1.67× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.431 | 1.44× | 1.40× | sdpa |
| b4s1024d1024h16 | 3.442 | 1.546 | 1.599 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.208 | 2.751 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.490 | 0.275 | 0.287 | 1.78× | 1.70× | sdpa |
| b2s256d1024h16c | 0.610 | 0.309 | 0.328 | 1.97× | 1.86× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.72×.
