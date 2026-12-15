# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.391 | 0.248 | 0.239 | 1.58× | 1.63× | compile |
| b4s256d1024h16 | 0.600 | 0.417 | 0.396 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.419 | 1.548 | 1.595 | 2.21× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.196 | 2.750 | 2.628 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.500 | 0.240 | 0.242 | 2.09× | 2.07× | sdpa |
| b2s256d1024h16c | 0.547 | 0.315 | 0.279 | 1.73× | 1.96× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.80×.
