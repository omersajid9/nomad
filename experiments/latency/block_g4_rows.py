#!/usr/bin/env python3
"""Flatten a whole-block G4 session's per-region reports into one table. No arithmetic.

`block_g4.py` *runs* the block; this reads what a run already produced and turns it into a CSV, the
same way `gpu_gates.py` flattens `gates.csv`. Kept separate because curation must never re-run
anything: the committed table has to be the numbers the GPU host actually wrote.

    python experiments/latency/block_g4_rows.py gpu/out/<session> --out <path>.csv

One row per (binding, region, shape). The binding comes from the workspace directory name (`blk1024`
-> `D = 1024`), not from the report, because `latest.json` does not record which `D` was pinned --
that is the gap `block_g4.py --out` closes going forward and cannot be closed retroactively.

**Why `own_binding` is a column.** Each workspace pins one `D`, and G4 then evaluates *every* shape
the task binds, so each report contains rows for the other binding too. Those off-binding rows are
`assume violated` by construction and are not findings. A reader who averages them, or counts them
as failures, gets a materially wrong answer -- so the column states, per row, whether the shape is
the one this workspace was pinned for. Only `own_binding = yes` rows are verdicts about the kernel.

**`outcome` separates a refusal from a wrong answer**, because they are different kinds of claim:

* `pass`    -- ran, 0 elements outside tolerance
* `mismatch`-- ran, elements outside tolerance: a wrong answer, and `max_abs_err` means something
* `refused` -- did not run; the host entry declined (`numel == 0` and an `error` string). A kernel
  that refuses a shape it was not lowered for is behaving correctly, and recording that as a
  mismatch would manufacture a defect.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

FIELDS = [
    "session",
    "workspace",
    "d_pinned",
    "workspace_kind",
    "region",
    "shape",
    "own_binding",
    "document",
    "document_sha256",
    "outcome",
    "mismatched",
    "numel",
    "max_abs_err",
    "worst_index",
    "atol",
    "rtol",
    "error",
    "oracle_execution",
    "oracle_simulated",
    "start",
    "created",
]


def classify(row: dict) -> str:
    """`pass` / `mismatch` / `refused` -- the docstring says why these are three and not two."""
    if row.get("error"):
        # `numel == 0` alongside an error is the host entry declining the shape, not a comparison
        # that came out wrong. Only call it refused when nothing was actually compared.
        return "refused" if not row.get("numel") else "mismatch"
    return "pass" if row.get("ok") else "mismatch"


def rows_for(ws: Path, session: str) -> list[dict]:
    """Every per-region difftest row in one pinned workspace."""
    report = ws / "diagnostics" / "latest.json"
    if not report.is_file():
        return []
    data = json.loads(report.read_text(encoding="utf-8"))
    metrics = data.get("metrics") or {}
    difftest = metrics.get("difftest") or {}
    oracle = metrics.get("oracle") or {}

    # `blk1024` -> 1024. The report does not carry the pinned D, so the directory name is the only
    # record of it; say so rather than guessing when the name does not encode one.
    #
    # **`blkall` is a different kind of workspace and must not be read with this rule.** It carries
    # a document per region *per binding*, so every binding is served by a document selection
    # actually resolved -- there is no "other" binding to refuse, and every row is at its own
    # binding by construction. The directory-name rule would give it `d_pinned = ""`, which compares
    # unequal to every declared `D`, silently marking all twelve of its rows off-binding and
    # corrupting the own-binding tally this file exists to protect. Found before it fired: `071008`
    # failed `blkall` at `init` so no directory existed, and the next successful sweep would have
    # been the first to produce one. The `blk*` glob in `main` matches both names.
    #
    # **A third name exists and is historical.** Session `041509` carries a workspace named plain
    # `blk`, from before per-binding pinning: one document per region with no `_d<n>` suffix, and a
    # `difftest` with three rows against six regions. It pins no `D` and it is not all-bindings, so
    # the own-binding question has no answer for it -- but it is a *known* shape rather than an
    # unrecognised one, and the distinction is worth a column value: a reader who sees `unknown`
    # should go looking for a bug in this script, and a reader who sees `single-document` should
    # not. The pattern across the corpus is therefore `blk\d*`, not `blk\d+` (found by REPORT while
    # hardening their own `blk*` glob, and verified here against `gpu/out/`).
    if ws.name == "blkall":
        kind, d_pinned = "all-bindings", ""
    elif match := re.search(r"(\d+)$", ws.name):
        kind, d_pinned = "per-binding", match.group(1)
    elif ws.name == "blk":
        kind, d_pinned = "single-document", ""
    else:
        # Not a name we know. Refuse rather than invent an own-binding verdict for unplaceable rows.
        sys.stderr.write(
            f"{ws.name}: not `blk<D>`, `blkall` or `blk`, so which binding each row belongs to is "
            "unknown; emitting rows with `own_binding` blank rather than guessing\n"
        )
        kind, d_pinned = "unknown", ""

    run = {}
    if (ws / "run.json").is_file():
        run = json.loads((ws / "run.json").read_text(encoding="utf-8"))

    # Which document answered for this region, and what was actually in it. `metrics.selection`
    # names the path; the digest is taken from the pushed workspace.
    #
    # **The path alone does not identify the document, and that is the whole point of the column.**
    # Both pinned workspaces call the file `kernels/attn.pkir.yaml`, so a table carrying only the
    # path makes `blk1024`'s `attn` row and `blk256`'s `attn` row look like two attempts at one
    # thing. They are two different documents for two different bindings -- at `20261215-062004`,
    # `1ba3da6e...` against `2a04073d...` -- and the digest is what lets a reader check that rather
    # than take it on trust. Blank when the workspace was not pushed, never a path with no content
    # behind it.
    selection = metrics.get("selection") or {}
    docs: dict[str, str] = {}
    digests: dict[str, str] = {}
    for region_name, info in selection.items():
        names = (info or {}).get("documents") or []
        docs[region_name] = "|".join(str(n) for n in names)
        parts = []
        for name in names:
            path = ws / str(name)
            if path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
                parts.append(digest)
            else:
                parts.append("")
        digests[region_name] = "|".join(parts)

    # Which `D` each difftest row belongs to, read from the task's own binding list rather than
    # guessed from the shape string. Guessing does not work: `qkv`'s D=1024 shape is `154x1024x3072`
    # and contains the literal, but `attn`'s is `2x16x77x64x2x2` and `merge`'s is `2x16x77x64` --
    # both express the head dimension, not `D`, so a substring test silently calls them off-binding
    # and the real `attn` mismatch disappears from the tally. G4 evaluates the bindings in declared
    # order, so row *position* is the mapping, and `task.yaml` is where that order is stated.
    bindings: list[str] = []
    task_path = ws / "task.yaml"
    if task_path.is_file():
        task = yaml.safe_load(task_path.read_text(encoding="utf-8")) or {}
        chosen = (task.get("shape_sets") or {}).get(task.get("shapes"), [])
        bindings = [str(b.get("D", "")) for b in chosen]

    out: list[dict] = []
    for region, shape_rows in sorted(difftest.items()):
        if bindings and len(shape_rows) != len(bindings):
            # Don't map positionally against a list that does not line up -- say so instead.
            sys.stderr.write(
                f"{ws.name}/{region}: {len(shape_rows)} rows against {len(bindings)} bindings; "
                "own_binding left blank for this region rather than guessed\n"
            )
        for index, row in enumerate(shape_rows):
            shape = str(row.get("shape", ""))
            if kind == "all-bindings":
                # Every binding has its own covering document here, so every row is a verdict about
                # a document built for the shape it was given.
                own = "yes"
            elif kind == "per-binding" and bindings and len(shape_rows) == len(bindings):
                own = "yes" if bindings[index] == d_pinned else "no"
            else:
                own = ""
            out.append(
                {
                    "session": session,
                    "workspace": ws.name,
                    "d_pinned": d_pinned,
                    "workspace_kind": kind,
                    "region": region,
                    "shape": shape,
                    "own_binding": own,
                    "document": docs.get(region, ""),
                    "document_sha256": digests.get(region, ""),
                    "outcome": classify(row),
                    "mismatched": row.get("mismatched", ""),
                    "numel": row.get("numel", ""),
                    "max_abs_err": row.get("max_abs_err", ""),
                    "worst_index": row.get("worst_index", ""),
                    "atol": row.get("atol", ""),
                    "rtol": row.get("rtol", ""),
                    "error": row.get("error") or "",
                    "oracle_execution": oracle.get("execution", ""),
                    "oracle_simulated": oracle.get("simulated", ""),
                    "start": run.get("start", ""),
                    "created": run.get("created", ""),
                }
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "session",
        nargs="+",
        help="one or more gpu/out/<id> directories containing blk* workspaces",
    )
    parser.add_argument("--out", required=True, help="CSV to write")
    args = parser.parse_args(argv)

    rows: list[dict] = []
    for name in args.session:
        session_dir = Path(name)
        workspaces = sorted(p for p in session_dir.glob("blk*") if p.is_dir())
        if not workspaces:
            sys.stderr.write(f"no blk* workspaces under {session_dir}\n")
            return 1
        for ws in workspaces:
            found = rows_for(ws, session_dir.name)
            if not found:
                # A workspace that reached no G4 is worth naming, not silently dropping.
                sys.stderr.write(f"{ws.name}: no difftest metrics (did it reach G4?)\n")
            rows.extend(found)

    if not rows:
        sys.stderr.write("no G4 rows in any workspace: refusing to write an empty table\n")
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    own = [r for r in rows if r["own_binding"] == "yes"]
    tally = {k: sum(1 for r in own if r["outcome"] == k) for k in ("pass", "mismatch", "refused")}
    print(f"wrote {out} -- {len(rows)} rows, {len(own)} at their own binding")
    print(
        f"  at own binding: {tally['pass']} pass, {tally['mismatch']} mismatch, "
        f"{tally['refused']} refused"
    )

    # **Bit-identity across sessions is the expectation here, and a difference must be loud.**
    # G4 compares a deterministic computation against a deterministic oracle, so the same
    # (workspace, region, shape) must give the same `max_abs_err` in every session; a repeat that
    # *differed* would be a finding about the kernel, not noise to average away. This is the mirror
    # of the G5 table, where the numbers are wall-clock and a repeat that *matched* to four digits
    # would be the suspicious result -- so the two tables get opposite checks rather than one
    # check applied to both. Construction borrowed from REPORT's `_block_g5`, which pins its
    # non-reproduction as the expectation so a future agreement fails rather than slips through.
    sessions = sorted({r["session"] for r in rows})
    if len(sessions) > 1:
        keyed: dict[tuple[str, str, str], set[str]] = {}
        for r in rows:
            keyed.setdefault((r["workspace"], r["region"], r["shape"]), set()).add(r["max_abs_err"])
        unstable = {k: v for k, v in keyed.items() if len(v) > 1}
        print(f"  across {len(sessions)} sessions: {len(keyed)} (workspace, region, shape) keys")
        if unstable:
            sys.stderr.write(
                f"NOT BIT-IDENTICAL across sessions: {len(unstable)} key(s) disagree on "
                "max_abs_err. G4 is deterministic, so this is a finding about the kernel or the "
                "oracle, not run-to-run variation -- investigate before curating:\n"
            )
            for key, values in sorted(unstable.items()):
                sys.stderr.write(f"  {'/'.join(key)}: {sorted(values)}\n")
            return 1
        print("  max_abs_err bit-identical on every repeated key, as a deterministic gate requires")
    return 0


if __name__ == "__main__":
    sys.exit(main())
