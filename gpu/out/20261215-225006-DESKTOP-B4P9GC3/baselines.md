# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.389 | 0.241 | 0.225 | 1.61× | 1.73× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.399 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.453 | 1.554 | 1.612 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.194 | 2.728 | 2.609 | 1.54× | 1.61× | compile |
| b2s77d1024h16 | 0.478 | 0.259 | 0.264 | 1.85× | 1.81× | sdpa |
| b2s256d1024h16c | 0.578 | 0.304 | 0.304 | 1.90× | 1.90× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.77×.
