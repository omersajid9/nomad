# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.401 | 0.308 | 0.218 | 1.30× | 1.84× | compile |
| b4s256d1024h16 | 0.601 | 0.416 | 0.431 | 1.44× | 1.39× | sdpa |
| b4s1024d1024h16 | 3.459 | 1.549 | 1.602 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.193 | 2.759 | 2.634 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.452 | 0.298 | 0.254 | 1.52× | 1.78× | compile |
| b2s256d1024h16c | 0.568 | 0.286 | 0.339 | 1.99× | 1.68× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.64×, torch.compile 1.72×.
