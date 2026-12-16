# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.430 | 0.280 | 0.214 | 1.54× | 2.01× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.431 | 1.44× | 1.39× | sdpa |
| b4s1024d1024h16 | 3.446 | 1.545 | 1.602 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.198 | 2.753 | 2.634 | 1.53× | 1.59× | compile |
| b2s77d1024h16 | 0.440 | 0.237 | 0.241 | 1.85× | 1.83× | sdpa |
| b2s256d1024h16c | 0.538 | 0.276 | 0.278 | 1.95× | 1.94× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.73×, torch.compile 1.80×.
