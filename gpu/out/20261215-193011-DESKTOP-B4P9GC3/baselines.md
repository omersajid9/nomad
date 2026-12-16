# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.392 | 0.251 | 0.216 | 1.56× | 1.81× | compile |
| b4s256d1024h16 | 0.601 | 0.381 | 0.396 | 1.58× | 1.52× | sdpa |
| b4s1024d1024h16 | 3.450 | 1.552 | 1.605 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.207 | 2.754 | 2.634 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.438 | 0.272 | 0.283 | 1.61× | 1.54× | sdpa |
| b2s256d1024h16c | 0.601 | 0.308 | 0.316 | 1.95× | 1.90× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.72×, torch.compile 1.74×.
