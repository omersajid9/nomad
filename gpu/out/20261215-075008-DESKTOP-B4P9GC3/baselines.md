# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.384 | 0.236 | 0.213 | 1.63× | 1.80× | compile |
| b4s256d1024h16 | 0.802 | 0.417 | 0.398 | 1.92× | 2.01× | compile |
| b4s1024d1024h16 | 3.414 | 1.541 | 1.593 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.201 | 2.756 | 2.634 | 1.52× | 1.60× | compile |
| b2s77d1024h16 | 0.456 | 0.245 | 0.249 | 1.86× | 1.83× | sdpa |
| b2s256d1024h16c | 0.540 | 0.280 | 0.276 | 1.93× | 1.95× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.83×, torch.compile 1.88×.
