# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.386 | 0.279 | 0.219 | 1.38× | 1.76× | compile |
| b4s256d1024h16 | 0.602 | 0.387 | 0.402 | 1.56× | 1.50× | sdpa |
| b4s1024d1024h16 | 3.446 | 1.541 | 1.596 | 2.24× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.201 | 2.753 | 2.635 | 1.53× | 1.59× | compile |
| b2s77d1024h16 | 0.466 | 0.287 | 0.280 | 1.63× | 1.67× | compile |
| b2s256d1024h16c | 0.594 | 0.282 | 0.293 | 2.11× | 2.03× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.71×, torch.compile 1.77×.
