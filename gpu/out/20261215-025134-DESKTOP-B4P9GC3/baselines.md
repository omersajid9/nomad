# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.390 | 0.253 | 0.226 | 1.54× | 1.72× | compile |
| b4s256d1024h16 | 0.601 | 0.416 | 0.398 | 1.45× | 1.51× | compile |
| b4s1024d1024h16 | 3.458 | 1.552 | 1.614 | 2.23× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.198 | 2.767 | 2.648 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.454 | 0.240 | 0.246 | 1.90× | 1.85× | sdpa |
| b2s256d1024h16c | 0.552 | 0.281 | 0.281 | 1.97× | 1.97× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.78×.
