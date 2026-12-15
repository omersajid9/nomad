# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.386 | 0.238 | 0.247 | 1.62× | 1.56× | sdpa |
| b4s256d1024h16 | 0.601 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.419 | 1.550 | 1.601 | 2.21× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.197 | 2.750 | 2.628 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.488 | 0.264 | 0.261 | 1.85× | 1.87× | compile |
| b2s256d1024h16c | 0.576 | 0.298 | 0.304 | 1.93× | 1.90× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.75×.
