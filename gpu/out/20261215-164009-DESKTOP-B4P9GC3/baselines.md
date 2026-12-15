# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.391 | 0.241 | 0.240 | 1.62× | 1.63× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.397 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.438 | 1.546 | 1.604 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.202 | 2.757 | 2.639 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.469 | 0.262 | 0.263 | 1.79× | 1.78× | sdpa |
| b2s256d1024h16c | 0.580 | 0.306 | 0.281 | 1.89× | 2.07× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.77×.
