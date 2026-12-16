#!/usr/bin/env python3
"""List every number `main.tex` states, so a page trim cannot silently drop a result.

WHY THIS EXISTS, AND WHY `check_numbers.py` IS NOT ENOUGH. That script verifies 168 figures
against artifacts, but it *deliberately does not parse the paper* -- it compares artifacts to a
hand-maintained transcription inside itself. So deleting a number from `main.tex` leaves it
perfectly green. For every other kind of edit that is the right design (it is what lets it say "fix
the paper to match the artifact"), but it means the number guard offers NO protection against a
trim that removes a figure. `build_pdf.sh` covers the other two failure modes a trim has -- a
dangling `\\ref` shows up as `undefined_refs` and a dropped citation as `unresolved_cites` -- and
this covers the third.

Usage:

    python report/trim_guard.py snapshot tmp/trim_before.json
    ...edit main.tex...
    python report/trim_guard.py compare tmp/trim_before.json

`compare` exits non-zero if any number present in the snapshot is gone from the paper, and prints
each one with the line it used to sit on. A trim is allowed to remove numbers -- what it is not
allowed to do is remove one WITHOUT THE AUTHOR NOTICING, which is the whole point.

Deliberately dumb about what a "number" is: every numeric literal in the source, normalized for
LaTeX's thousands separator (`29{,}360{,}128`) and math escapes. False positives (page numbers in
the preamble, font sizes) are harmless here, because the output is a diff and an unchanged line
never appears in it.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "report/main.tex"

# A numeric literal, after `{,}` separators are folded away: 168, 0.8132, 29360128, 2e-2.
NUMBER = re.compile(r"\d[\d.]*(?:[eE][-+]?\d+)?")


def numbers(text: str) -> Counter[str]:
    """Every numeric literal in the source, with multiplicity and the lines it appears on."""

    folded = text.replace("{,}", "").replace(",", "")
    found: Counter[str] = Counter()
    for raw in NUMBER.findall(folded):
        token = raw.rstrip(".")
        if token:
            found[token] += 1
    return found


def lines_for(text: str, token: str) -> list[int]:
    """Which 1-indexed source lines state `token`, for pointing the author at what moved."""

    hits = []
    for i, line in enumerate(text.splitlines(), 1):
        folded = line.replace("{,}", "").replace(",", "")
        if any(m.rstrip(".") == token for m in NUMBER.findall(folded)):
            hits.append(i)
    return hits


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in {"snapshot", "compare"}:
        print(__doc__)
        return 2
    mode, path = sys.argv[1], Path(sys.argv[2])
    text = PAPER.read_text(encoding="utf-8")
    current = numbers(text)

    if mode == "snapshot":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(current), indent=1, sort_keys=True), encoding="utf-8")
        print(f"snapshot: {len(current)} distinct numbers, {sum(current.values())} mentions")
        print(f"  written to {path}")
        return 0

    before = Counter(json.loads(path.read_text(encoding="utf-8")))
    gone = {t: n for t, n in before.items() if current[t] == 0}
    fewer = {t: (n, current[t]) for t, n in before.items() if 0 < current[t] < n}
    added = {t: n for t, n in current.items() if before[t] == 0}

    print(f"before {sum(before.values())} mentions / {len(before)} distinct")
    print(f"after  {sum(current.values())} mentions / {len(current)} distinct")
    if added:
        print(f"\nNEW ({len(added)}): {' '.join(sorted(added, key=len, reverse=True)[:20])}")
    if fewer:
        print(f"\nFEWER MENTIONS ({len(fewer)}) -- a duplicate removed is usually fine:")
        for token, (was, now) in sorted(fewer.items(), key=lambda kv: -kv[1][0]):
            print(f"  {token:<18} {was} -> {now}")
    if gone:
        print(f"\nGONE FROM THE PAPER ({len(gone)}) -- each needs a reason:")
        for token in sorted(gone, key=len, reverse=True):
            print(f"  {token:<18} was on line(s) {lines_for(before_text(), token)}")
        return 1
    print("\nno number left the paper.")
    return 0


def before_text() -> str:
    """The reference copy, for reporting WHERE a vanished number used to live."""

    backup = ROOT / "report/reference/main_6pp_full.tex"
    return backup.read_text(encoding="utf-8") if backup.is_file() else ""


if __name__ == "__main__":
    raise SystemExit(main())
