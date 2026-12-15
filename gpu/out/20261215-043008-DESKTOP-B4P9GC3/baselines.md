# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.387 | 0.250 | 0.239 | 1.55× | 1.62× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.450 | 1.550 | 1.606 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.197 | 2.758 | 2.639 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.453 | 0.240 | 0.241 | 1.89× | 1.88× | sdpa |
| b2s256d1024h16c | 0.552 | 0.287 | 0.280 | 1.93× | 1.97× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.77×.
