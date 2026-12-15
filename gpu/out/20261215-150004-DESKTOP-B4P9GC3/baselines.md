# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.390 | 0.239 | 0.214 | 1.64× | 1.83× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.460 | 1.549 | 1.606 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.215 | 2.751 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.458 | 0.245 | 0.260 | 1.87× | 1.76× | sdpa |
| b2s256d1024h16c | 0.565 | 0.288 | 0.310 | 1.96× | 1.82× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.76×, torch.compile 1.77×.
