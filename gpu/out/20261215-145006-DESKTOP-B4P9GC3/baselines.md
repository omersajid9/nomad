# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.389 | 0.240 | 0.254 | 1.62× | 1.53× | sdpa |
| b4s256d1024h16 | 0.602 | 0.417 | 0.397 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.442 | 1.549 | 1.608 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.216 | 2.751 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.440 | 0.234 | 0.245 | 1.89× | 1.80× | sdpa |
| b2s256d1024h16c | 0.544 | 0.281 | 0.279 | 1.94× | 1.95× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.74×.
