# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.392 | 0.312 | 0.239 | 1.26× | 1.64× | compile |
| b4s256d1024h16 | 0.600 | 0.411 | 0.426 | 1.46× | 1.41× | sdpa |
| b4s1024d1024h16 | 3.450 | 1.549 | 1.602 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.206 | 2.759 | 2.639 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.537 | 0.277 | 0.282 | 1.94× | 1.90× | sdpa |
| b2s256d1024h16c | 0.594 | 0.282 | 0.312 | 2.11× | 1.90× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.72×, torch.compile 1.75×.
