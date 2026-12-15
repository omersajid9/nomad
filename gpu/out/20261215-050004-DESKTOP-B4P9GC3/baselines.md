# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.442 | 0.278 | 0.218 | 1.59× | 2.03× | compile |
| b4s256d1024h16 | 0.600 | 0.417 | 0.397 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.417 | 1.541 | 1.592 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.201 | 2.756 | 2.633 | 1.52× | 1.60× | compile |
| b2s77d1024h16 | 0.537 | 0.276 | 0.289 | 1.94× | 1.86× | sdpa |
| b2s256d1024h16c | 0.554 | 0.280 | 0.287 | 1.98× | 1.93× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.76×, torch.compile 1.83×.
