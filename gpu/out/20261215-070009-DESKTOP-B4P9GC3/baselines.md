# Block latency: eager vs SDPA vs torch.compile

Device `cuda`, dtype `float16`, timer `cuda_event`. Median of per-call events (ms), lower is better. `compile / eager` is `eager_ms / compile_ms`; >1 means torch.compile is faster.

| shape | eager | SDPA | torch.compile | SDPA / eager | compile / eager | fastest |
|---|---:|---:|---:|---:|---:|---|
| b1s128d1024h16 | 0.392 | 0.240 | 0.250 | 1.63× | 1.57× | sdpa |
| b4s256d1024h16 | 0.601 | 0.398 | 0.414 | 1.51× | 1.45× | sdpa |
| b4s1024d1024h16 | 3.413 | 1.543 | 1.591 | 2.21× | 2.15× | sdpa |
| b1s2048d2048h16 | 4.195 | 2.750 | 2.628 | 1.53× | 1.60× | compile |
| b2s77d1024h16 | 0.444 | 0.241 | 0.247 | 1.84× | 1.80× | sdpa |
| b2s256d1024h16c | 0.602 | 0.284 | 0.283 | 2.12× | 2.13× | compile |

Geometric-mean speedup vs eager over 6 shape(s): SDPA 1.79×, torch.compile 1.76×.
