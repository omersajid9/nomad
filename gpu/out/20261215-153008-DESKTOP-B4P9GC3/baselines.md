# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.411 | 0.269 | 0.217 | 1.53× | 1.89× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.446 | 1.545 | 1.596 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.206 | 2.751 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.453 | 0.273 | 0.276 | 1.66× | 1.64× | sdpa |
| b2s256d1024h16c | 0.555 | 0.284 | 0.305 | 1.96× | 1.82× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.70×, torch.compile 1.76×.
