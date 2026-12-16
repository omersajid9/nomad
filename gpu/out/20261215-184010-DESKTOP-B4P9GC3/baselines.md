# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.445 | 0.285 | 0.221 | 1.56× | 2.02× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.446 | 1.547 | 1.606 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.211 | 2.753 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.458 | 0.263 | 0.265 | 1.74× | 1.73× | sdpa |
| b2s256d1024h16c | 0.577 | 0.300 | 0.319 | 1.92× | 1.81× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.72×, torch.compile 1.79×.
