"""Block latency of the PyTorch baselines only (eager, SDPA, torch.compile).

This is the thin variant of `block_latency.py`: no NOMAD column, no speedup, no geomean - just the
three baselines over `nomad.reference.block.SHAPES`, which is what you want when you have a GPU
session and no admitted workspace to compare against yet. It is a `--impl-only` view of the same
measurement, so the two scripts agree by construction: both call `compare` first (which also pays
`torch.compile`'s build cost outside the timed region) and both time with `block_latency.time_cuda`.

Runs non-interactively and never raises on a host without a GPU: it emits one `unavailable` row per
(shape, baseline) with the reason, so a table built from this CSV cannot silently look complete.

    export TMPDIR=/fsx/mosajid/projects/nomad/tmp
    uv run python experiments/latency/baselines.py --out results/latency/baselines.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from block_latency import (  # noqa: E402  (local module, path set above)
    NO_CUDA_REASON,
    baseline_rows,
    time_cpu,
    time_cuda,
)

from nomad.reference.block import SHAPES  # noqa: E402

FIELDS = [
    "shape",
    "batch",
    "seq",
    "d_model",
    "n_heads",
    "causal",
    "baseline",
    "device",
    "dtype",
    "timer",
    "ms_median",
    "ms_loop_mean",
    "ms_p10",
    "ms_p90",
    "max_abs_err",
    "correct",
    "status",
    "reason",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default=None, choices=["f16", "f32"])
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out", default=None, help="CSV path (default: stdout)")
    args = parser.parse_args(argv)

    dtype = {"f16": torch.float16, "f32": torch.float32}[
        args.dtype or ("f16" if args.device == "cuda" else "f32")
    ]
    cuda_ok = torch.cuda.is_available()
    timer, timer_name = (
        (time_cuda, "cuda_event") if args.device == "cuda" else (time_cpu, "perf_counter")
    )
    print(
        json.dumps(
            {
                "host": platform.node(),
                "torch": torch.__version__,
                "cuda_build": torch.version.cuda,
                "cuda_runtime_available": cuda_ok,
                "gpu": torch.cuda.get_device_name() if cuda_ok else None,
                "device": args.device,
                "dtype": str(dtype),
            },
            indent=2,
        ),
        file=sys.stderr,
    )

    rows: list[dict[str, Any]] = []
    for shape in SHAPES:
        base = {
            "shape": shape.id,
            "batch": shape.batch,
            "seq": shape.seq,
            "d_model": shape.d_model,
            "n_heads": shape.n_heads,
            "causal": shape.causal,
            "device": args.device,
            "dtype": str(dtype).removeprefix("torch."),
            "timer": timer_name,
        }
        if args.device == "cuda" and not cuda_ok:
            for name in ("eager", "sdpa", "compile"):
                rows.append(
                    {**base, "baseline": name, "status": "unavailable", "reason": NO_CUDA_REASON}
                )
            continue
        for row in baseline_rows(
            shape,
            device=args.device,
            dtype=dtype,
            iters=args.iters,
            warmup=args.warmup,
            timer=timer,
            timer_name=timer_name,
        ):
            rows.append({**base, **row, "baseline": row["impl"]})

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buffer.getvalue()
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"# wrote {path}", file=sys.stderr)
    print(text, end="")
    return 0 if any(row["status"] == "ok" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
