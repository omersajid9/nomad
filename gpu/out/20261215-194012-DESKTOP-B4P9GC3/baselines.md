# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.405 | 0.251 | 0.243 | 1.61× | 1.67× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.452 | 1.551 | 1.599 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.199 | 2.754 | 2.634 | 1.53× | 1.59× | compile |
| b2s77d1024h16 | 0.491 | 0.250 | 0.246 | 1.96× | 2.00× | compile |
| b2s256d1024h16c | 0.601 | 0.311 | 0.280 | 1.93× | 2.15× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.76×, torch.compile 1.83×.
