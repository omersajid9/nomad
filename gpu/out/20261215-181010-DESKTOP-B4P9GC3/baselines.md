# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.439 | 0.376 | 0.221 | 1.17× | 1.99× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.445 | 1.546 | 1.602 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.209 | 2.752 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.428 | 0.237 | 0.280 | 1.81× | 1.53× | sdpa |
| b2s256d1024h16c | 0.537 | 0.277 | 0.278 | 1.94× | 1.93× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.65×, torch.compile 1.77×.
