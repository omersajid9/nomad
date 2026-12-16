# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.431 | 0.278 | 0.216 | 1.55× | 1.99× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.454 | 1.549 | 1.608 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.206 | 2.756 | 2.637 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.468 | 0.240 | 0.249 | 1.95× | 1.88× | sdpa |
| b2s256d1024h16c | 0.548 | 0.282 | 0.307 | 1.94× | 1.78× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.80×.
