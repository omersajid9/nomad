# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.394 | 0.259 | 0.220 | 1.52× | 1.80× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.397 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.416 | 1.540 | 1.593 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.197 | 2.756 | 2.634 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.463 | 0.260 | 0.262 | 1.78× | 1.77× | sdpa |
| b2s256d1024h16c | 0.581 | 0.307 | 0.311 | 1.89× | 1.87× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.71×, torch.compile 1.77×.
