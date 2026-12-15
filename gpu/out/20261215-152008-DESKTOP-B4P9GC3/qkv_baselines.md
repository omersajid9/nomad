# QKV linear reference: eager vs torch.compile

Device `NVIDIA GeForce RTX 3070`, fp16. Median of per-call CUDA events (ms); 100 iters, 20 warmups. Not a NOMAD measurement.

Per-call event timing carries ~0.05–0.09 ms of event overhead, so for the tiny shape read the ratio, not the absolute value. G5's `torch_ms` is a loop mean and is not directly comparable to these medians; the CSV also carries `eager_loop_mean` / `compile_loop_mean`.

| shape | eager ms | torch.compile ms | compile / eager | max_abs_err |
|---|---:|---:|---:|---:|
| M128-K1024-N3072 | 0.0492 | 0.1075 | 0.46× | 0.00e+00 |
| M1000-K1000-N3000 | 0.2437 | 0.2437 | 1.00× | 0.00e+00 |
| M1-K64-N64 | 0.0430 | 0.0958 | 0.45× | 0.00e+00 |

Geometric-mean torch.compile speedup over eager: 0.59×.
