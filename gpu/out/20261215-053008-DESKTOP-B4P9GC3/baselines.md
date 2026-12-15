# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.387 | 0.239 | 0.233 | 1.62× | 1.66× | compile |
| b4s256d1024h16 | 0.600 | 0.417 | 0.396 | 1.44× | 1.51× | compile |
| b4s1024d1024h16 | 3.417 | 1.548 | 1.595 | 2.21× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.196 | 2.750 | 2.628 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.500 | 0.252 | 0.260 | 1.98× | 1.92× | sdpa |
| b2s256d1024h16c | 0.573 | 0.288 | 0.306 | 1.99× | 1.87× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.77×, torch.compile 1.77×.
