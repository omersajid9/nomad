# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.404 | 0.263 | 0.216 | 1.54× | 1.87× | compile |
| b4s256d1024h16 | 0.601 | 0.382 | 0.398 | 1.57× | 1.51× | sdpa |
| b4s1024d1024h16 | 3.449 | 1.546 | 1.604 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.209 | 2.758 | 2.641 | 1.53× | 1.59× | compile |
| b2s77d1024h16 | 0.492 | 0.274 | 0.259 | 1.79× | 1.90× | compile |
| b2s256d1024h16c | 0.600 | 0.310 | 0.323 | 1.93× | 1.86× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.80×.
