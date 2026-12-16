# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.418 | 0.271 | 0.226 | 1.54× | 1.85× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.454 | 1.551 | 1.602 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.210 | 2.754 | 2.634 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.465 | 0.245 | 0.243 | 1.90× | 1.91× | compile |
| b2s256d1024h16c | 0.551 | 0.288 | 0.302 | 1.92× | 1.83× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.80×.
