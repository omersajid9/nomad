#!/usr/bin/env python
"""Time torch eager and ``torch.compile`` for the ``qkv_proj`` region on a real NeuronCore.

Sec.5.3 reports `speedup: null` on trn2 because there was no device-side baseline to divide by.
This produces one. It is a SEPARATE script from ``run_device_gates.py`` on purpose: the gate runner
must keep working in the environment that can lower NKI (``.conda/nomad-nki``, nki 0.8.0), and the
only ``torch-neuronx`` build that loads on this host needs torch 2.13, which that environment does
not have. See ``docs/trainium-torch-baseline.md`` for why those two facts cannot be reconciled in
one interpreter.

WHAT IS TIMED, AND WHY IT IS NOT THE NUMBER IN ``g5_timing.csv``
---------------------------------------------------------------
``g5_timing.csv``'s ``kernel_ms`` comes from ``nrtpy``, which times the NEFF *on the device*, so it
excludes host dispatch. Everything here is HOST wall-clock around a synchronized call, so it
includes dispatch. Dividing one by the other would flatter us by exactly the overhead we excluded
from our own number and left in theirs. So this script does not compute a speedup at all -- it
emits host-measured torch latencies and lets ``merge_baseline.py`` pair them with a host-measured
NOMAD number produced the same way. The device-only figure stays in ``g5_timing.csv``, where it
means what it has always meant.

THE REGION
----------
``examples/qkv_proj_trn2.pkir.yaml`` computes ``Y[M,N] = X[M,K] @ W[N,K]^T`` with f16 inputs, f32
accumulate and an f16 result. The baseline is the same arithmetic in torch: ``x @ w.t()`` on f16
tensors. We do NOT write ``(x.float() @ w.float().t()).half()``; that is a different and much more
expensive kernel (it materializes two f32 operands), and quoting it as "torch" would inflate the
baseline we are measuring ourselves against.

Shapes are given as M-K-N and match ``g5_timing.csv``'s bindings exactly, so the rows join.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

#: (M, K, N) -- the three bindings `g5_timing.csv` carries, under the same names.
SHAPES: list[tuple[str, int, int, int]] = [
    ("M128-K1024-N3072", 128, 1024, 3072),
    ("M1000-K1000-N3000", 1000, 1000, 3000),
    ("M1-K64-N64", 1, 64, 64),
]

#: Matched to `LoweredNkiKernel.benchmark`'s defaults so the two measurements are drawn the same
#: way. Changing one without the other makes the columns incomparable.
WARMUP = 5
ITERATIONS = 20


def _sync() -> None:
    """Block until the device has finished.

    Neuron reports errors asynchronously, so an unsynchronized loop measures enqueue time rather
    than execution time -- it would report a fast kernel and then raise on the next line.
    """
    import torch_neuronx

    torch_neuronx.synchronize()


def _time(
    fn: Callable[[], Any], *, warmup: int = WARMUP, iters: int = ITERATIONS
) -> dict[str, Any]:
    """Mean/min/max/std host milliseconds per call, synchronizing every iteration.

    Per-iteration sync, not one sync at the end: the batched form lets the runtime overlap
    successive launches and reports a throughput number under a latency column. ``g5_timing.csv``
    quotes per-call latency, so this must too.
    """
    for _ in range(warmup):
        fn()
    _sync()
    samples: list[float] = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        _sync()
        samples.append((time.perf_counter() - start) * 1e3)
    return {
        "ms": statistics.fmean(samples),
        "ms_min": min(samples),
        "ms_max": max(samples),
        "ms_std": statistics.pstdev(samples) if len(samples) > 1 else 0.0,
        "iterations": iters,
        "warmup": warmup,
    }


def _provenance() -> dict[str, Any]:
    """Record what measured this, so a reader can tell the device apart from a simulator."""
    from importlib.metadata import PackageNotFoundError, version

    def _v(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # pragma: no cover - a tarball checkout has no git dir
        head = None
    driver = Path("/sys/module/neuron/version")
    return {
        "execution": "device",
        "device": "trn2",
        "timer": "host perf_counter around torch_neuronx.synchronize()",
        "torch": _v("torch"),
        "torch_neuronx": _v("torch-neuronx"),
        "neuronx_cc": _v("neuronx-cc"),
        "nki": _v("nki"),
        "host_driver": driver.read_text().strip() if driver.exists() else None,
        "python": platform.python_version(),
        "executable": sys.executable,
        "git_head": head,
        "logical_nc_config": os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
    }


def _run_shape(
    torch: Any, name: str, m: int, k: int, n: int, *, arms: list[str]
) -> list[dict[str, Any]]:
    """Time the requested arms for one binding. A failing arm records its error, not a gap."""
    dev = "neuron"
    base = {"shape": name, "M": m, "K": k, "N": n, "dtype": "f16", "mac_count": m * k * n}
    try:
        x = torch.randn(m, k, dtype=torch.float16, device=dev)
        w = torch.randn(n, k, dtype=torch.float16, device=dev)
    except Exception as exc:
        # Allocation itself can raise when a previous arm left the compiler in a bad state. Record
        # it per arm and keep going, rather than losing every shape after the first bad one.
        detail = " ".join(str(exc).split())[:400]
        print(f"  allocation failed: {detail[:200]}")
        return [{**base, "arm": arm, "measured": False, "error": detail} for arm in arms]

    def eager() -> Any:
        return x @ w.t()

    rows: list[dict[str, Any]] = []
    for arm in arms:
        row: dict[str, Any] = {**base, "arm": arm}
        try:
            if arm == "eager":
                fn = eager
            elif arm == "compile":
                # `dynamic=False` is REQUIRED, not a tuning knob. With the default, dynamo sees a
                # second shape, recompiles the graph with symbolic dimensions, and hands the Neuron
                # compiler `f16[?,?]` -- which it rejects outright (`NCC_EMOD025: Dynamic shape is
                # not supported`). The failure does not surface on the compile arm that caused it:
                # it poisons the process and the next *device tensor creation* raises, which is how
                # an earlier run of this script died at `torch.randn` for an unrelated shape.
                torch._dynamo.reset()
                fn = torch.compile(eager, backend="neuron", dynamic=False)
            else:  # pragma: no cover - argparse constrains the choices
                raise ValueError(arm)
            # A failed first call must not be charged to the timed loop.
            fn()
            _sync()
            row.update(_time(fn))
            # 2 FLOPs per MAC, reported at the same convention as `achieved_flops` in g5_timing.
            row["achieved_flops"] = (2 * m * k * n) / (row["ms"] / 1e3)
            row["measured"] = True
        except Exception as exc:
            row["measured"] = False
            row["error"] = " ".join(str(exc).split())[:400]
        rows.append(row)
        print(f"  {arm:8s} {row.get('ms', float('nan')):12.4f} ms  measured={row['measured']}")
        if row.get("error"):
            print(f"           error: {row['error'][:200]}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(REPO_ROOT / "experiments/trn2_device"))
    parser.add_argument("--arms", default="eager,compile")
    parser.add_argument(
        "--shapes",
        default="all",
        help="comma-separated shape ids from SHAPES, or 'all'",
    )
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    wanted = (
        [s for s in SHAPES]
        if args.shapes == "all"
        else [s for s in SHAPES if s[0] in {t.strip() for t in args.shapes.split(",")}]
    )
    if not wanted:
        print(f"no shape matched {args.shapes!r}", file=sys.stderr)
        return 2

    import torch
    import torch._dynamo  # noqa: F401 - `_dynamo.reset()` is called per compile arm
    import torch_neuronx  # noqa: F401 - registers the native `neuron` device

    acc = getattr(torch, "accelerator", None)
    current = str(acc.current_accelerator()) if acc else None
    print(f"torch {torch.__version__}  accelerator={current}")
    if current is not None and "neuron" not in current:
        print(f"refusing to run: accelerator is {current!r}, not neuron", file=sys.stderr)
        return 2

    rows: list[dict[str, Any]] = []
    for name, m, k, n in wanted:
        print(f"{name}  ({m}x{k}x{n})")
        rows += _run_shape(torch, name, m, k, n, arms=arms)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    csv_path = out / "torch_baseline.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    prov_path = out / "torch_baseline_provenance.json"
    prov_path.write_text(json.dumps(_provenance(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {prov_path}")
    return 0 if all(r["measured"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
