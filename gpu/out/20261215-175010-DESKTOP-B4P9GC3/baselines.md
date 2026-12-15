# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.407 | 0.258 | 0.252 | 1.58× | 1.62× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.431 | 1.44× | 1.40× | sdpa |
| b4s1024d1024h16 | 3.439 | 1.547 | 1.598 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.208 | 2.752 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.472 | 0.254 | 0.261 | 1.86× | 1.81× | sdpa |
| b2s256d1024h16c | 0.535 | 0.278 | 0.275 | 1.92× | 1.94× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.73×.
