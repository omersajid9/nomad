# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.395 | 0.253 | 0.242 | 1.56× | 1.63× | compile |
| b4s256d1024h16 | 0.601 | 0.418 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.450 | 1.547 | 1.604 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.215 | 2.748 | 2.630 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.485 | 0.237 | 0.247 | 2.05× | 1.97× | sdpa |
| b2s256d1024h16c | 0.577 | 0.334 | 0.286 | 1.72× | 2.02× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.80×.
