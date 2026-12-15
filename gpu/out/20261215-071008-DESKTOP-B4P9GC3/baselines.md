# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.388 | 0.240 | 0.222 | 1.62× | 1.75× | compile |
| b4s256d1024h16 | 0.601 | 0.418 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.416 | 1.543 | 1.591 | 2.21× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.198 | 2.750 | 2.628 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.445 | 0.240 | 0.251 | 1.86× | 1.78× | sdpa |
| b2s256d1024h16c | 0.537 | 0.283 | 0.284 | 1.90× | 1.89× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.77×.
