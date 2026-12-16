# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.428 | 0.265 | 0.226 | 1.61× | 1.89× | compile |
| b4s256d1024h16 | 0.601 | 0.393 | 0.409 | 1.53× | 1.47× | sdpa |
| b4s1024d1024h16 | 3.446 | 1.551 | 1.605 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.207 | 2.754 | 2.634 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.471 | 0.242 | 0.280 | 1.94× | 1.68× | sdpa |
| b2s256d1024h16c | 0.580 | 0.341 | 0.308 | 1.70× | 1.88× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.76×.
