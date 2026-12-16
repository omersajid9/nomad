# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.432 | 0.269 | 0.248 | 1.61× | 1.74× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.449 | 1.550 | 1.603 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.197 | 2.748 | 2.629 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.441 | 0.258 | 0.251 | 1.71× | 1.76× | compile |
| b2s256d1024h16c | 0.582 | 0.282 | 0.323 | 2.07× | 1.80× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.75×.
