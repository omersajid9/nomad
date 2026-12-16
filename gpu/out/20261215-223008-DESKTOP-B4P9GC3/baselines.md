# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.383 | 0.236 | 0.232 | 1.62× | 1.65× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.397 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.448 | 1.552 | 1.607 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.205 | 2.759 | 2.640 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.473 | 0.246 | 0.245 | 1.92× | 1.93× | compile |
| b2s256d1024h16c | 0.581 | 0.286 | 0.318 | 2.03× | 1.82× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.77×, torch.compile 1.76×.
