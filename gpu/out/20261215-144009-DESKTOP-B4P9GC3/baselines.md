# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.386 | 0.239 | 0.244 | 1.61× | 1.58× | sdpa |
| b4s256d1024h16 | 0.601 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.464 | 1.546 | 1.606 | 2.24× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.204 | 2.747 | 2.631 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.438 | 0.237 | 0.285 | 1.84× | 1.54× | sdpa |
| b2s256d1024h16c | 0.586 | 0.310 | 0.301 | 1.89× | 1.95× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.71×.
