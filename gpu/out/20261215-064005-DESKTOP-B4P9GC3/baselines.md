# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.443 | 0.281 | 0.205 | 1.58× | 2.17× | compile |
| b4s256d1024h16 | 0.600 | 0.417 | 0.395 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.418 | 1.545 | 1.597 | 2.21× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.190 | 2.746 | 2.625 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.441 | 0.236 | 0.246 | 1.86× | 1.79× | sdpa |
| b2s256d1024h16c | 0.591 | 0.310 | 0.317 | 1.90× | 1.86× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.83×.
