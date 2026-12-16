# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.387 | 0.268 | 0.222 | 1.45× | 1.74× | compile |
| b4s256d1024h16 | 0.601 | 0.416 | 0.396 | 1.45× | 1.52× | compile |
| b4s1024d1024h16 | 3.441 | 1.547 | 1.606 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.204 | 2.751 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.471 | 0.239 | 0.284 | 1.97× | 1.66× | sdpa |
| b2s256d1024h16c | 0.554 | 0.285 | 0.306 | 1.94× | 1.81× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.73×.
