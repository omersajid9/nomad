# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.418 | 0.274 | 0.245 | 1.53× | 1.71× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.431 | 1.44× | 1.39× | sdpa |
| b4s1024d1024h16 | 3.455 | 1.549 | 1.597 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.210 | 2.757 | 2.637 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.480 | 0.260 | 0.287 | 1.85× | 1.67× | sdpa |
| b2s256d1024h16c | 0.589 | 0.309 | 0.315 | 1.90× | 1.87× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.72×.
