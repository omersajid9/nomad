# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.396 | 0.248 | 0.239 | 1.60× | 1.66× | compile |
| b4s256d1024h16 | 0.839 | 0.502 | 0.485 | 1.67× | 1.73× | compile |
| b4s1024d1024h16 | 3.452 | 1.556 | 1.604 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.186 | 2.759 | 2.637 | 1.52× | 1.59× | compile |
| b2s77d1024h16 | 0.486 | 0.271 | 0.253 | 1.79× | 1.92× | compile |
| b2s256d1024h16c | 0.563 | 0.289 | 0.306 | 1.95× | 1.84× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.78×, torch.compile 1.81×.
