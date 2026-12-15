# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.412 | 0.262 | 0.218 | 1.57× | 1.89× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.470 | 1.44× | 1.28× | sdpa |
| b4s1024d1024h16 | 3.420 | 1.548 | 1.597 | 2.21× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.198 | 2.750 | 2.628 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.446 | 0.243 | 0.267 | 1.84× | 1.67× | sdpa |
| b2s256d1024h16c | 0.563 | 0.293 | 0.280 | 1.92× | 2.01× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.74×.
