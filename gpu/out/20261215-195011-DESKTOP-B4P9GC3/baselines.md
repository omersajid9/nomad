# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.418 | 0.276 | 0.242 | 1.51× | 1.73× | compile |
| b4s256d1024h16 | 0.601 | 0.382 | 0.397 | 1.57× | 1.51× | sdpa |
| b4s1024d1024h16 | 3.441 | 1.551 | 1.597 | 2.22× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.201 | 2.754 | 2.634 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.489 | 0.270 | 0.280 | 1.81× | 1.75× | sdpa |
| b2s256d1024h16c | 0.607 | 0.287 | 0.316 | 2.12× | 1.92× | sdpa |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.77×, torch.compile 1.76×.
