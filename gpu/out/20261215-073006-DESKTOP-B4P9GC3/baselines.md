# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.382 | 0.244 | 0.213 | 1.56× | 1.79× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.431 | 1.44× | 1.40× | sdpa |
| b4s1024d1024h16 | 3.418 | 1.542 | 1.592 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.194 | 2.755 | 2.633 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.466 | 0.332 | 0.243 | 1.40× | 1.92× | compile |
| b2s256d1024h16c | 0.585 | 0.302 | 0.303 | 1.94× | 1.93× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.66×, torch.compile 1.78×.
