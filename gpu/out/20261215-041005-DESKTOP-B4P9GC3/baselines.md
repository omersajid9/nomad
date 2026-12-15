# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.403 | 0.260 | 0.231 | 1.55× | 1.74× | compile |
| b4s256d1024h16 | 0.602 | 0.418 | 0.397 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.451 | 1.560 | 1.606 | 2.21× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.189 | 2.753 | 2.635 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.478 | 0.273 | 0.285 | 1.75× | 1.68× | sdpa |
| b2s256d1024h16c | 0.582 | 0.305 | 0.311 | 1.91× | 1.87× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.71×, torch.compile 1.75×.
