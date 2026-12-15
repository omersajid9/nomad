# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.390 | 0.239 | 0.214 | 1.63× | 1.82× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.416 | 1.540 | 1.592 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.192 | 2.756 | 2.633 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.450 | 0.247 | 0.247 | 1.82× | 1.82× | compile |
| b2s256d1024h16c | 0.551 | 0.282 | 0.276 | 1.96× | 1.99× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.80×.
