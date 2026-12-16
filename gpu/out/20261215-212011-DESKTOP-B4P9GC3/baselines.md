# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.383 | 0.254 | 0.215 | 1.51× | 1.78× | compile |
| b4s256d1024h16 | 0.601 | 0.471 | 0.398 | 1.28× | 1.51× | compile |
| b4s1024d1024h16 | 3.451 | 1.545 | 1.604 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.212 | 2.754 | 2.632 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.486 | 0.275 | 0.284 | 1.77× | 1.71× | sdpa |
| b2s256d1024h16c | 0.544 | 0.280 | 0.302 | 1.94× | 1.80× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.68×, torch.compile 1.75×.
