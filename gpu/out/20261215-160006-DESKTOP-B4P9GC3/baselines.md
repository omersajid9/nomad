# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.390 | 0.268 | 0.247 | 1.45× | 1.58× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.397 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.442 | 1.548 | 1.598 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.207 | 2.751 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.468 | 0.240 | 0.243 | 1.95× | 1.92× | sdpa |
| b2s256d1024h16c | 0.581 | 0.285 | 0.280 | 2.04× | 2.07× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.79×.
