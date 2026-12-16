# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.387 | 0.259 | 0.223 | 1.50× | 1.73× | compile |
| b4s256d1024h16 | 0.601 | 0.381 | 0.396 | 1.58× | 1.52× | sdpa |
| b4s1024d1024h16 | 3.454 | 1.553 | 1.604 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.205 | 2.754 | 2.634 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.489 | 0.255 | 0.254 | 1.92× | 1.93× | compile |
| b2s256d1024h16c | 0.550 | 0.285 | 0.318 | 1.93× | 1.73× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.76×, torch.compile 1.76×.
