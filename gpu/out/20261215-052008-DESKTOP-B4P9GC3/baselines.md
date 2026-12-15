# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.385 | 0.232 | 0.209 | 1.66× | 1.85× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.397 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.419 | 1.547 | 1.597 | 2.21× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.200 | 2.756 | 2.634 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.436 | 0.242 | 0.245 | 1.80× | 1.78× | sdpa |
| b2s256d1024h16c | 0.540 | 0.272 | 0.276 | 1.99× | 1.95× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.79×.
