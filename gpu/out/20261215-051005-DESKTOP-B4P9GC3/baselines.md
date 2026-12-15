# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.395 | 0.246 | 0.219 | 1.61× | 1.80× | compile |
| b4s256d1024h16 | 0.600 | 0.417 | 0.431 | 1.44× | 1.39× | sdpa |
| b4s1024d1024h16 | 3.414 | 1.541 | 1.593 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.192 | 2.756 | 2.632 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.440 | 0.242 | 0.250 | 1.82× | 1.76× | sdpa |
| b2s256d1024h16c | 0.548 | 0.286 | 0.301 | 1.92× | 1.82× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.74×.
