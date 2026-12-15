# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.387 | 0.248 | 0.234 | 1.56× | 1.66× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.465 | 1.558 | 1.607 | 2.22× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.190 | 2.759 | 2.639 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.479 | 0.257 | 0.258 | 1.87× | 1.86× | sdpa |
| b2s256d1024h16c | 0.548 | 0.286 | 0.311 | 1.92× | 1.76× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.74×.
