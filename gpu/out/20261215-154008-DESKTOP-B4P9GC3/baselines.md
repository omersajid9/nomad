# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.390 | 0.253 | 0.236 | 1.54× | 1.65× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.444 | 1.549 | 1.606 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.209 | 2.755 | 2.638 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.490 | 0.274 | 0.257 | 1.78× | 1.90× | compile |
| b2s256d1024h16c | 0.568 | 0.287 | 0.310 | 1.98× | 1.83× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.76×.
