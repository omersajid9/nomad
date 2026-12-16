# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.385 | 0.252 | 0.212 | 1.53× | 1.82× | compile |
| b4s256d1024h16 | 0.601 | 0.382 | 0.398 | 1.57× | 1.51× | sdpa |
| b4s1024d1024h16 | 3.458 | 1.549 | 1.611 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.205 | 2.759 | 2.640 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.443 | 0.242 | 0.285 | 1.83× | 1.55× | sdpa |
| b2s256d1024h16c | 0.552 | 0.286 | 0.286 | 1.93× | 1.93× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.74×.
