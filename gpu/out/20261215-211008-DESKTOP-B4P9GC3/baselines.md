# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.381 | 0.268 | 0.218 | 1.42× | 1.74× | compile |
| b4s256d1024h16 | 0.601 | 0.418 | 0.433 | 1.44× | 1.39× | sdpa |
| b4s1024d1024h16 | 3.458 | 1.546 | 1.605 | 2.24× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.205 | 2.754 | 2.634 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.437 | 0.245 | 0.281 | 1.78× | 1.56× | sdpa |
| b2s256d1024h16c | 0.582 | 0.289 | 0.316 | 2.01× | 1.84× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.71×, torch.compile 1.70×.
