# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.407 | 0.263 | 0.224 | 1.55× | 1.82× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.397 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.442 | 1.545 | 1.601 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.208 | 2.752 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.449 | 0.261 | 0.289 | 1.72× | 1.55× | sdpa |
| b2s256d1024h16c | 0.537 | 0.282 | 0.281 | 1.90× | 1.91× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.71×, torch.compile 1.74×.
