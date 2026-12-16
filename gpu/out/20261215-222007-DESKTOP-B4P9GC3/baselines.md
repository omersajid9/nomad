# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.389 | 0.244 | 0.228 | 1.60× | 1.71× | compile |
| b4s256d1024h16 | 0.601 | 0.382 | 0.399 | 1.57× | 1.51× | sdpa |
| b4s1024d1024h16 | 3.449 | 1.552 | 1.610 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.206 | 2.728 | 2.627 | 1.54× | 1.60× | compile |
| b2s77d1024h16 | 0.452 | 0.248 | 0.248 | 1.82× | 1.82× | compile |
| b2s256d1024h16c | 0.572 | 0.317 | 0.326 | 1.80× | 1.76× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.74×.
