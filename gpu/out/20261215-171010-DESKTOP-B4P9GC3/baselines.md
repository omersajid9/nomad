# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.397 | 0.274 | 0.232 | 1.45× | 1.71× | compile |
| b4s256d1024h16 | 0.602 | 0.417 | 0.397 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.443 | 1.543 | 1.596 | 2.23× | 2.16× | sdpa |
| b1s2048d2048h16 | 4.209 | 2.755 | 2.638 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.467 | 0.298 | 0.266 | 1.57× | 1.76× | compile |
| b2s256d1024h16c | 0.558 | 0.283 | 0.312 | 1.97× | 1.79× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.67×, torch.compile 1.74×.
