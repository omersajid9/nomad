#!/usr/bin/env python3
"""Collect the `torch.compile` vs eager baseline across every GPU session that measured it.

One session's three ratios are a brittle thing to quote: the same host, the same shapes and the same
commit family produced geomeans of 0.59, 0.56, 0.55, 0.57 and 0.58 on five different days' sessions.
A reader asking "is 0.448 reproducible?" cannot answer that from a single curated file. This builds
the cross-session table so the spread is visible as a measurement rather than found later as drift.

    python experiments/latency/compile_sessions.py \
        --out experiments/latency/on-gpu/compile_sessions.csv

It **adds** rather than replaces: `on-gpu/qkv_baselines.csv` keeps whatever its curated session
wrote (rule 3), and nothing pinned to that file moves. No arithmetic beyond the ratio itself, which
is recomputed from the two millisecond columns in each session's own CSV rather than copied from a
summary line.

**`speedup` below 1.0 is a slowdown**, and on these shapes all but one are. The column is named
`eager_over_compile` rather than `speedup` for that reason: "0.45x speedup" reads as a win and is
not one. `slower_by` gives the same fact the other way up.

**`identical` is the column that matters most.** At `M1000-K1000-N3000` both implementations return
byte-identical millisecond strings in every session measured so far. That is not a tie on the
merits -- it is the signature of both paths dispatching the same cuBLAS kernel, with the event
timer quantizing both to the same value. It contributes an exact 1.000 and pulls any geomean toward
1 for a reason unrelated to `torch.compile`'s quality, so it must never be presented as
`torch.compile` "matching" eager there. The column compares the raw strings, not parsed floats,
because "equal to the last digit" is the claim.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

FIELDS = [
    "session",
    "git_head",
    "sm",
    "shape",
    "eager_ms",
    "compile_ms",
    "identical",
    "eager_over_compile",
    "slower_by",
]


def session_rows(session: Path) -> list[dict]:
    """The three shape rows from one session, or [] when it did not run `qkvcompile`."""
    csv_path = session / "qkv_baselines.csv"
    if not csv_path.is_file():
        return []

    git_head, sm = "", ""
    env_path = session / "env.json"
    if env_path.is_file():
        env = json.loads(env_path.read_text(encoding="utf-8"))
        git_head, sm = (env.get("git_head") or "")[:8], env.get("sm") or ""

    out: list[dict] = []
    for row in csv.DictReader(csv_path.open(encoding="utf-8")):
        eager_raw, compile_raw = row.get("eager_ms"), row.get("compile_ms")
        if not eager_raw or not compile_raw:
            continue
        eager, compiled = float(eager_raw), float(compile_raw)
        if compiled == 0:
            continue
        ratio = eager / compiled
        out.append(
            {
                "session": session.name,
                "git_head": git_head,
                "sm": sm,
                # The first column is the shape id, whatever this generation of the CSV calls it.
                "shape": next(iter(row.values())),
                "eager_ms": eager_raw,
                "compile_ms": compile_raw,
                # Raw string comparison on purpose -- see the module docstring.
                "identical": "yes" if eager_raw == compile_raw else "no",
                "eager_over_compile": f"{ratio:.4f}",
                "slower_by": f"{1 / ratio:.4f}x" if ratio else "",
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", default="gpu/out", help="directory of session directories")
    parser.add_argument("--out", required=True, help="CSV to write")
    args = parser.parse_args(argv)

    root = Path(args.sessions)
    rows: list[dict] = []
    for session in sorted(p for p in root.iterdir() if p.is_dir()):
        rows.extend(session_rows(session))

    if not rows:
        sys.stderr.write(f"no qkv_baselines.csv under {root}: refusing to write an empty table\n")
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    sessions = {r["session"] for r in rows}
    print(f"wrote {out} -- {len(rows)} rows across {len(sessions)} session(s)")
    for shape in dict.fromkeys(r["shape"] for r in rows):
        same = [r for r in rows if r["shape"] == shape]
        ratios = sorted(float(r["eager_over_compile"]) for r in same)
        ident = sum(1 for r in same if r["identical"] == "yes")
        flag = f"  [IDENTICAL in {ident}/{len(same)} -- same kernel, not a tie]" if ident else ""
        print(f"  {shape:<20} n={len(same)}  {ratios[0]:.3f}..{ratios[-1]:.3f}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
