# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.393 | 0.251 | 0.216 | 1.56× | 1.82× | compile |
| b4s256d1024h16 | 0.601 | 0.417 | 0.396 | 1.44× | 1.52× | compile |
| b4s1024d1024h16 | 3.416 | 1.541 | 1.594 | 2.22× | 2.14× | sdpa |
| b1s2048d2048h16 | 4.202 | 2.756 | 2.634 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.447 | 0.249 | 0.244 | 1.80× | 1.83× | compile |
| b2s256d1024h16c | 0.582 | 0.285 | 0.283 | 2.04× | 2.05× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.74×, torch.compile 1.81×.
