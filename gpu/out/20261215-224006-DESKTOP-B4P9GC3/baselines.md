# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.384 | 0.257 | 0.210 | 1.49× | 1.83× | compile |
| b4s256d1024h16 | 0.600 | 0.382 | 0.397 | 1.57× | 1.51× | sdpa |
| b4s1024d1024h16 | 3.457 | 1.552 | 1.607 | 2.23× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.203 | 2.753 | 2.634 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.500 | 0.283 | 0.275 | 1.77× | 1.81× | compile |
| b2s256d1024h16c | 0.586 | 0.289 | 0.286 | 2.03× | 2.05× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.75×, torch.compile 1.81×.
