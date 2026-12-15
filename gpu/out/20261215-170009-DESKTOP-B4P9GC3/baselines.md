# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.395 | 0.253 | 0.214 | 1.56× | 1.85× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.449 | 1.546 | 1.604 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.205 | 2.746 | 2.630 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.450 | 0.302 | 0.247 | 1.49× | 1.82× | compile |
| b2s256d1024h16c | 0.604 | 0.291 | 0.318 | 2.07× | 1.90× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.70×, torch.compile 1.79×.
