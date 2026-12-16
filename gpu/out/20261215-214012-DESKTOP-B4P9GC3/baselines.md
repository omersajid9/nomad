# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.410 | 0.278 | 0.234 | 1.48× | 1.75× | compile |
| b4s256d1024h16 | 0.601 | 0.418 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.454 | 1.545 | 1.602 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.199 | 2.754 | 2.634 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.474 | 0.248 | 0.275 | 1.91× | 1.72× | sdpa |
| b2s256d1024h16c | 0.580 | 0.303 | 0.288 | 1.91× | 2.01× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.78×.
