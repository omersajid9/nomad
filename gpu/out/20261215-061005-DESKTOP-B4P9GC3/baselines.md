# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.394 | 0.255 | 0.219 | 1.55× | 1.80× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.431 | 1.44× | 1.39× | sdpa |
| b4s1024d1024h16 | 3.415 | 1.541 | 1.592 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.193 | 2.756 | 2.620 | 1.52× | 1.60× | compile |
| b2s77d1024h16 | 0.484 | 0.311 | 0.291 | 1.55× | 1.66× | compile |
| b2s256d1024h16c | 0.613 | 0.337 | 0.293 | 1.82× | 2.09× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.66×, torch.compile 1.76×.
