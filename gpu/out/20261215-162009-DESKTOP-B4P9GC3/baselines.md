# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.382 | 0.274 | 0.241 | 1.39× | 1.58× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.442 | 1.545 | 1.599 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.208 | 2.751 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.454 | 0.234 | 0.258 | 1.94× | 1.76× | sdpa |
| b2s256d1024h16c | 0.574 | 0.352 | 0.315 | 1.63× | 1.82× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.67×, torch.compile 1.73×.
