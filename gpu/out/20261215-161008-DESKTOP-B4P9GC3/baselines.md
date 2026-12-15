# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.381 | 0.263 | 0.249 | 1.45× | 1.53× | compile |
| b4s256d1024h16 | 0.601 | 0.381 | 0.398 | 1.58× | 1.51× | sdpa |
| b4s1024d1024h16 | 3.442 | 1.546 | 1.602 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.205 | 2.755 | 2.638 | 1.53× | 1.59× | compile |
| b2s77d1024h16 | 0.464 | 0.263 | 0.259 | 1.76× | 1.79× | compile |
| b2s256d1024h16c | 0.573 | 0.306 | 0.305 | 1.88× | 1.88× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.72×, torch.compile 1.73×.
