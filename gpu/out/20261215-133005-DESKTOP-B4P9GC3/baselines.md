# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.426 | 0.268 | 0.225 | 1.59× | 1.89× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.398 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.445 | 1.548 | 1.605 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.214 | 2.762 | 2.640 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.441 | 0.237 | 0.239 | 1.86× | 1.85× | sdpa |
| b2s256d1024h16c | 0.550 | 0.285 | 0.283 | 1.93× | 1.95× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.81×.
