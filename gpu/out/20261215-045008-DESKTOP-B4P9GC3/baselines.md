# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.428 | 0.275 | 0.216 | 1.56× | 1.98× | compile |
| b4s256d1024h16 | 0.600 | 0.417 | 0.431 | 1.44× | 1.39× | sdpa |
| b4s1024d1024h16 | 3.417 | 1.546 | 1.591 | 2.21× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.201 | 2.756 | 2.633 | 1.52× | 1.60× | compile |
| b2s77d1024h16 | 0.474 | 0.259 | 0.254 | 1.83× | 1.87× | compile |
| b2s256d1024h16c | 0.538 | 0.271 | 0.279 | 1.98× | 1.93× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.80×.
