# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.446 | 0.284 | 0.319 | 1.57× | 1.40× | sdpa |
| b4s256d1024h16 | 0.601 | 0.416 | 0.398 | 1.45× | 1.51× | compile |
| b4s1024d1024h16 | 3.453 | 1.551 | 1.613 | 2.23× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.185 | 2.759 | 2.639 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.434 | 0.240 | 0.248 | 1.81× | 1.75× | sdpa |
| b2s256d1024h16c | 0.635 | 0.312 | 0.325 | 2.04× | 1.96× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.70×.
