# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.388 | 0.276 | 0.219 | 1.40× | 1.77× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.397 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.443 | 1.547 | 1.604 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.209 | 2.751 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.491 | 0.274 | 0.290 | 1.79× | 1.69× | sdpa |
| b2s256d1024h16c | 0.609 | 0.311 | 0.316 | 1.96× | 1.92× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.70×, torch.compile 1.76×.
