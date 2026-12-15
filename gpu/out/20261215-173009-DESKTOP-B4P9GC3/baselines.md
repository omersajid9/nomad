# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.441 | 0.253 | 0.223 | 1.74× | 1.98× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.446 | 1.548 | 1.598 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.210 | 2.753 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.489 | 0.270 | 0.281 | 1.81× | 1.74× | sdpa |
| b2s256d1024h16c | 0.553 | 0.285 | 0.302 | 1.94× | 1.83× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.76×, torch.compile 1.79×.
