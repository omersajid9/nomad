# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.387 | 0.247 | 0.213 | 1.57× | 1.82× | compile |
| b4s256d1024h16 | 0.601 | 0.418 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.418 | 1.541 | 1.593 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.201 | 2.756 | 2.634 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.442 | 0.239 | 0.243 | 1.85× | 1.82× | sdpa |
| b2s256d1024h16c | 0.609 | 0.312 | 0.314 | 1.95× | 1.94× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.79×.
