# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.391 | 0.245 | 0.214 | 1.59× | 1.83× | compile |
| b4s256d1024h16 | 0.601 | 0.382 | 0.397 | 1.57× | 1.51× | sdpa |
| b4s1024d1024h16 | 3.444 | 1.545 | 1.604 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.204 | 2.763 | 2.640 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.432 | 0.238 | 0.251 | 1.81× | 1.72× | sdpa |
| b2s256d1024h16c | 0.555 | 0.296 | 0.304 | 1.87× | 1.83× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.76×.
