# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.444 | 0.275 | 0.223 | 1.61× | 1.99× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.447 | 1.543 | 1.597 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.204 | 2.754 | 2.634 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.472 | 0.267 | 0.265 | 1.77× | 1.78× | compile |
| b2s256d1024h16c | 0.545 | 0.283 | 0.305 | 1.93× | 1.79× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.79×.
