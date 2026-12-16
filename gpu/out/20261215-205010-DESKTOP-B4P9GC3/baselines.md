# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.387 | 0.239 | 0.226 | 1.62× | 1.71× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.453 | 1.551 | 1.611 | 2.23× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.208 | 2.756 | 2.639 | 1.53× | 1.59× | compile |
| b2s77d1024h16 | 0.440 | 0.240 | 0.260 | 1.84× | 1.69× | sdpa |
| b2s256d1024h16c | 0.545 | 0.292 | 0.304 | 1.87× | 1.79× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.73×.
