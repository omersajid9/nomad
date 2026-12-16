# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.427 | 0.279 | 0.244 | 1.53× | 1.75× | compile |
| b4s256d1024h16 | 0.601 | 0.416 | 0.398 | 1.45× | 1.51× | compile |
| b4s1024d1024h16 | 3.452 | 1.550 | 1.610 | 2.23× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.201 | 2.759 | 2.640 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.492 | 0.269 | 0.274 | 1.83× | 1.79× | sdpa |
| b2s256d1024h16c | 0.586 | 0.306 | 0.315 | 1.91× | 1.86× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.72×, torch.compile 1.76×.
