#!/usr/bin/env python3
"""Reference comparison for the QKV linear: eager `F.linear` vs `torch.compile`.

This is not a NOMAD measurement and is not folded into any gate. It exists so the G5 row has a
like-for-like `torch.compile` number beside its eager `torch_ms`, on exactly the `qkv_v0` shapes,
dtype, and CUDA-event methodology the rest of the session uses.

Writes `<out>.csv` and `<out>.md`; never fabricates a row (no CUDA -> exit 1, no files).

    python gpu/_qkv_compile.py --iters 100 --warmup 20 --out gpu/out/<run>/qkv_baselines.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "latency"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from block_latency import time_cuda  # noqa: E402

from nomad.reference.block import TASK_SHAPES  # noqa: E402

FIELDS = [
    "shape",
    "eager_ms",
    "compile_ms",
    "compile_vs_eager",
    "eager_loop_mean",
    "compile_loop_mean",
    "max_abs_err",
    "device",
    "dtype",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", required=True, help="CSV path; the Markdown lands beside it")
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("torch.cuda.is_available() is False: no reference measurement", file=sys.stderr)
        return 1

    rows: list[dict[str, object]] = []
    for shape in TASK_SHAPES["qkv_v0"]:
        m, k, n = shape["M"], shape["K"], shape["N"]
        torch.manual_seed(0)
        x = torch.randn(m, k, device="cuda", dtype=torch.float16)
        w = torch.randn(n, k, device="cuda", dtype=torch.float16)

        def eager(x: torch.Tensor = x, w: torch.Tensor = w) -> torch.Tensor:
            return F.linear(x, w)

        compiled = torch.compile(eager)
        y_eager = eager()
        y_comp = compiled()
        max_abs_err = float((y_eager.float() - y_comp.float()).abs().max().item())

        t_eager = time_cuda(eager, args.iters, args.warmup)
        t_comp = time_cuda(compiled, args.iters, args.warmup)
        ratio = t_eager["median"] / t_comp["median"] if t_comp["median"] > 0 else float("nan")
        rows.append(
            {
                "shape": f"M{m}-K{k}-N{n}",
                "eager_ms": round(t_eager["median"], 6),
                "compile_ms": round(t_comp["median"], 6),
                "compile_vs_eager": round(ratio, 4) if ratio == ratio else "",
                "eager_loop_mean": round(t_eager["loop_mean"], 6),
                "compile_loop_mean": round(t_comp["loop_mean"], 6),
                "max_abs_err": max_abs_err,
                "device": torch.cuda.get_device_name(0),
                "dtype": "float16",
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    md = out.with_suffix(".md")
    lines = [
        "# QKV linear reference: eager vs torch.compile\n",
        f"Device `{rows[0]['device']}`, fp16. Median of per-call CUDA events (ms); "
        f"{args.iters} iters, {args.warmup} warmups. Not a NOMAD measurement.\n",
        "Per-call event timing carries ~0.05–0.09 ms of event overhead, so for the tiny shape read "
        "the ratio, not the absolute value. G5's `torch_ms` is a loop mean and is not directly "
        "comparable to these medians; the CSV also carries `eager_loop_mean` / "
        "`compile_loop_mean`.\n",
        "| shape | eager ms | torch.compile ms | compile / eager | max_abs_err |",
        "|---|---:|---:|---:|---:|",
    ]
    ratios = [float(r["compile_vs_eager"]) for r in rows if r["compile_vs_eager"] != ""]
    for r in rows:
        ratio = f"{float(r['compile_vs_eager']):.2f}×" if r["compile_vs_eager"] != "" else "—"
        lines.append(
            f"| {r['shape']} | {float(r['eager_ms']):.4f} | {float(r['compile_ms']):.4f} | "
            f"{ratio} | {float(r['max_abs_err']):.2e} |"
        )
    geo = math.exp(sum(math.log(v) for v in ratios) / len(ratios)) if ratios else 0.0
    lines.append(f"\nGeometric-mean torch.compile speedup over eager: {geo:.2f}×.")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"# wrote {out} and {md}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
