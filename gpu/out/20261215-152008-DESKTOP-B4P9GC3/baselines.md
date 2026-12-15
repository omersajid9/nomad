# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.404 | 0.276 | 0.239 | 1.46× | 1.69× | compile |
| b4s256d1024h16 | 0.602 | 0.475 | 0.398 | 1.27× | 1.51× | compile |
| b4s1024d1024h16 | 3.441 | 1.547 | 1.606 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.204 | 2.751 | 2.635 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.443 | 0.241 | 0.252 | 1.84× | 1.76× | sdpa |
| b2s256d1024h16c | 0.588 | 0.281 | 0.294 | 2.10× | 2.00× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.70×, torch.compile 1.77×.
