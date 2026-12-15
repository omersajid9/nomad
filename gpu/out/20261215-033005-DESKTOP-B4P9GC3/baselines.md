# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.376 | 0.234 | 0.239 | 1.61× | 1.58× | sdpa |
| b4s256d1024h16 | 0.601 | 0.417 | 0.399 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.461 | 1.555 | 1.606 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.197 | 2.759 | 2.639 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.434 | 0.241 | 0.244 | 1.80× | 1.77× | sdpa |
| b2s256d1024h16c | 0.574 | 0.301 | 0.305 | 1.91× | 1.89× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.73×.
