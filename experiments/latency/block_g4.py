#!/usr/bin/env python3
"""Pin the attention block's RMSNorm divisor and run it to G4, reporting per region.

The whole-block G4 row is the last thing experiment 1 needs and it has been asked for twice without
arriving. The reason is almost certainly that the ask was *"edit `kernels/norm.pkir.yaml` by hand,
then run `nomad check`"*, and that edit is easy to get wrong: at least one agent on this project
tried it and broke the YAML parse. This script does the edit mechanically so no one has to.

What the edit is, and why it is the caller's to make rather than the scaffold's: the `norm` region
expresses its mean as a placeholder `div 1.0` and leaves `D` unpinned, **on purpose**, because
`block_v0` binds `D` to two different values (1024 with `H=16`, 256 with `H=8`) so no literal is
right for the task. Declaring `assume: ["D == <n>"]` and dividing by the same `n` is one edit to one
document, and the G2 `V-EQUIV` diagnostic asks for exactly it by name.

    python experiments/latency/block_g4.py --run-dir gpu/out/<id>/blk --d 1024

One binding per workspace: `--d 1024` is the `B=2, S=77, H=16` shape and `--d 256` is `B=1, S=8,
H=8`. A full two-shape block row therefore needs two runs, which is a property of the task, not a
limitation here.

Reports every region's verdict separately, because *which* region fails is the whole point of
per-group difftest -- a bare pass/fail throws away the only thing the run is for.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

#: `D` -> the rest of that `block_v0` binding, for the message only. Kept here so a reader of the
#: output can tell which shape a verdict belongs to without going to `reference/block.py`.
BINDINGS = {1024: "B=2, S=77, H=16 (head_dim 64)", 256: "B=1, S=8, H=8 (head_dim 32)"}


def rewrite_for_binding(run_dir: Path, d: int) -> tuple[bool, str]:
    """Regenerate **every** region's document for this binding, via `kernel_doc_for_binding`.

    This supersedes `pin_divisor` below and does strictly more. The divisor was never the only
    per-binding literal in the block: the `attn`, `split` and `merge` regions each fix the head
    dimension to one unlooped `tile.k`, scaffolded **64 wide**, so at `D=256` (head_dim 32) their
    emitted entries refuse by name -- which is correct behaviour and also four G4 verdicts we never
    get. `kernel_doc_for_binding` is the harness's own answer to that: it returns a document whose
    tile, baked-in literals and `assume` are all consistent with one binding, and its docstring
    names itself "the single function the binding-selection wiring should call".

    At the time of writing **nothing in `src/` calls it** -- only `tests/`. So the scaffold still
    emits the 64-wide document at both bindings, and a G4 run gets the same `head_dim == 32`
    refusals it got before the function existed. Calling it from here is what makes the second
    binding measurable without touching `src/` or weakening a guard; the production wiring is
    routed and is not ours.
    """
    try:
        from nomad.devicespec.spec import load_device_from_path
        from nomad.graph.plan import PlanDoc
        from nomad.graph.schema import GraphDoc
        from nomad.harness.templates import kernel_doc_for_binding
    except ImportError as exc:  # a tree without the function is a tree that cannot do this
        return False, f"cannot import the binding-selection path ({exc}); is this tree current?"

    graph_path, plan_path = run_dir / "graph.yaml", run_dir / "plan.yaml"
    if not graph_path.is_file() or not plan_path.is_file():
        return False, f"{run_dir} has no graph.yaml/plan.yaml: is this a workspace?"
    graph = GraphDoc.model_validate(yaml.safe_load(graph_path.read_text(encoding="utf-8")))
    plan = PlanDoc.model_validate(yaml.safe_load(plan_path.read_text(encoding="utf-8")))

    binding = binding_for(run_dir, d)
    if binding is None:
        return False, f"task.yaml declares no binding with D == {d}"

    device = run_dir / "devicespec.yaml"
    device_name = load_device_from_path(device).name if device.is_file() else "sm86"

    written = []
    for group in plan.groups:
        doc = kernel_doc_for_binding(graph, plan, group, device_name, binding)
        path = run_dir / "kernels" / f"{group.id}.pkir.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        written.append(f"{group.id}(tile.k={doc.get('tile', {}).get('k')})")
    return True, f"regenerated {len(written)} regions for {binding}: {' '.join(written)}"


def rewrite_for_all_bindings(run_dir: Path) -> tuple[bool, str]:
    """Give every region a document for **each** of the task's bindings, and list them in the plan.

    This is what `rewrite_for_binding` above should have done from the start, and the difference is
    the whole remaining gap in experiment 1's NOMAD column.

    **Why one document per region was never enough.** G4 evaluates *every* binding the task
    declares. A document pinned to one binding is correct about that binding and refuses the other
    *by name* -- which is right, and is also a rejection. So run `20261215-062004` could have all
    twelve own-binding region verdicts pass with zero mismatched elements and still come back
    `verdict: rejected, gate: difftest, metrics.timing: null`, because each of its two workspaces
    carried one document per region and therefore failed the binding it was not built for. Being
    right everywhere you were asked is not the same as being admitted: admission is quantified over
    bindings.

    **Nothing here is new machinery.** `graph/plan.py` already accepts a list-valued `pkir:` and
    normalizes it to `pkir` + `variants`; `harness/check.py::group_selection` already picks the
    covering document per binding and refuses loudly when two documents cover one binding or none
    does; `harness/workspace.py::scaffold_group_bindings` already scaffolds this shape. This
    function is the missing caller, exactly as `kernel_doc_for_binding` was before.

    **Deduplication is required, not an optimization**, and it is the same rule
    `scaffold_group_bindings` states: two bindings that produce the same document get *one*
    document. `qkv` and `out` are plain GEMMs that bake in nothing and come back byte-identical at
    both bindings -- measured, as `experiments/latency/on-gpu/block_g4.csv`'s `document_sha256`
    column shows (`a52731d62d37e72d` and `2f5026fdb7bb2926` at both). A second copy would leave both
    documents covering every binding, which selection must then refuse as ambiguous. Deduplicating
    on the serialized text is exact rather than a guess about which regions are shape-general.

    Verified on this host before being offered: all six regions, ten documents (four regions with
    two, two with one), `nomad check --upto G3` **admitted**, and `metrics.selection` resolves
    `D=1024 -> document_index 0` and `D=256 -> document_index 1` for `attn`, `merge`, `norm` and
    `split`, with both bindings mapping to index 0 for `qkv` and `out`, no `unused` documents and no
    ambiguity. G4 needs a CUDA runtime and so is still the GPU box's to run.
    """
    try:
        from nomad.devicespec.spec import load_device_from_path
        from nomad.graph.plan import PlanDoc
        from nomad.graph.schema import GraphDoc
        from nomad.harness.templates import kernel_doc_for_binding
    except ImportError as exc:
        return False, f"cannot import the binding-selection path ({exc}); is this tree current?"

    graph_path, plan_path = run_dir / "graph.yaml", run_dir / "plan.yaml"
    if not graph_path.is_file() or not plan_path.is_file():
        return False, f"{run_dir} has no graph.yaml/plan.yaml: is this a workspace?"
    graph = GraphDoc.model_validate(yaml.safe_load(graph_path.read_text(encoding="utf-8")))
    plan = PlanDoc.model_validate(yaml.safe_load(plan_path.read_text(encoding="utf-8")))

    bindings = bindings_for(run_dir)
    if not bindings:
        return False, "task.yaml declares no shape bindings to specialize for"

    device = run_dir / "devicespec.yaml"
    # A NAME, not the DeviceSpec: `kernel_doc_for_binding` annotates `device: str` and uses it as a
    # placement key. Passing the object raises `unhashable type: 'DeviceSpec'` deep inside
    # `_gemm_doc`, which reads like a bug in templates.py and is not one.
    device_name = load_device_from_path(device).name if device.is_file() else "sm86"

    plan_raw = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    groups_raw = plan_raw.get("groups") or []
    if len(groups_raw) != len(plan.groups):
        return False, (
            f"plan.yaml has {len(groups_raw)} raw groups against {len(plan.groups)} parsed; "
            "refusing to rewrite a plan I cannot line up"
        )

    written: list[str] = []
    for group_raw, group in zip(groups_raw, plan.groups, strict=True):
        texts: list[str] = []
        paths: list[str] = []
        for binding in bindings:
            doc = kernel_doc_for_binding(graph, plan, group, device_name, binding)
            text = yaml.safe_dump(doc, sort_keys=False)
            if text in texts:  # same document at both bindings: one document, not two
                continue
            texts.append(text)
            paths.append(f"kernels/{group.id}_d{binding['D']}.pkir.yaml")
        if not paths:
            return False, f"no document produced for group {group.id!r}"
        # A region that dedups to a single document is shape-general, so an `_d<n>` suffix would
        # name a binding it is not specific to. Write it under the plain name instead.
        if len(paths) == 1:
            paths = [f"kernels/{group.id}.pkir.yaml"]
        for path, text in zip(paths, texts, strict=True):
            (run_dir / path).write_text(text, encoding="utf-8")
        # Remove any document this rewrite did not just write, so a re-run with a different task
        # cannot leave a stale file that selection would then have to adjudicate.
        keep = {(run_dir / p).name for p in paths}
        for stale in (run_dir / "kernels").glob(f"{group.id}*.pkir.yaml"):
            if stale.name not in keep:
                stale.unlink()
        group_raw["pkir"] = paths[0] if len(paths) == 1 else paths
        written.append(f"{group.id}({len(paths)})")

    plan_path.write_text(yaml.safe_dump(plan_raw, sort_keys=False), encoding="utf-8")
    total = sum(int(w.split("(")[1].rstrip(")")) for w in written)
    return True, (
        f"{total} documents across {len(written)} regions for "
        f"{[b['D'] for b in bindings]}: {' '.join(written)}"
    )


def bindings_for(run_dir: Path) -> list[dict[str, int]]:
    """Every `task.yaml` shape binding, in declared order (the order G4 evaluates them in)."""
    task_path = run_dir / "task.yaml"
    if not task_path.is_file():
        return []
    task = yaml.safe_load(task_path.read_text(encoding="utf-8")) or {}
    chosen = (task.get("shape_sets") or {}).get(task.get("shapes"))
    return [dict(b) for b in chosen] if chosen else []


def binding_for(run_dir: Path, d: int) -> dict[str, int] | None:
    """The `task.yaml` shape binding whose `D` is `d`, or `None`."""
    task_path = run_dir / "task.yaml"
    if not task_path.is_file():
        return None
    task = yaml.safe_load(task_path.read_text(encoding="utf-8")) or {}
    for candidate in (task.get("shape_sets") or {}).get(task.get("shapes"), []):
        if int(candidate.get("D", -1)) == d:
            return {k: int(v) for k, v in candidate.items()}
    return None


def pin_divisor(run_dir: Path, d: int) -> tuple[bool, str]:
    """Declare `assume: ["D == d"]` and set the mean divisor to `d`. Idempotent.

    Kept as the `--pin-only` fallback: it is what to use against a tree whose
    `kernel_doc_for_binding` is missing or broken, and it is the edit the `V-EQUIV` diagnostic
    actually asks for. It fixes `norm` and nothing else.
    """
    path = run_dir / "kernels" / "norm.pkir.yaml"
    if not path.is_file():
        return False, f"{path} not found: is this an attention_block workspace?"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))

    predicate = f"D == {d}"
    assume = list(doc.get("assume") or [])
    # Drop any existing `D == <n>` so re-running with a different --d is not a contradiction.
    assume = [a for a in assume if not str(a).replace(" ", "").startswith("D==")]
    doc["assume"] = [predicate, *assume]

    # The mean is the third top-level step; it is the one whose operand is the placeholder divisor.
    try:
        step = doc["body"][2]["elementwise"]
    except (KeyError, IndexError, TypeError):
        return False, "body[2].elementwise not found: the scaffold's shape has changed, not pinning"
    before = step.get("operand")
    step["operand"] = float(d)

    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return True, f"assume += {predicate!r}; body[2].elementwise.operand {before} -> {float(d)}"


def check(run_dir: Path, upto: str) -> tuple[int, dict]:
    """Run `nomad check` in a fresh process and return `(exit_code, latest.json)`."""
    proc = subprocess.run(
        [sys.executable, "-m", "nomad.harness.cli", "check", str(run_dir), "--upto", upto],
        capture_output=True,
        text=True,
    )
    sys.stderr.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    report = run_dir / "diagnostics" / "latest.json"
    data = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
    return proc.returncode, data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="an `init attention_block` workspace")
    parser.add_argument("--out", help="copy the G4 report JSON here, for curation off the host")
    parser.add_argument(
        "--pin-only",
        action="store_true",
        help="only pin norm's divisor, leaving the head-dim regions 64-wide (the old behaviour; "
        "use against a tree without kernel_doc_for_binding)",
    )
    parser.add_argument("--d", type=int, default=1024, choices=sorted(BINDINGS), help="which D")
    parser.add_argument(
        "--all-bindings",
        action="store_true",
        help="give every region a document for EVERY declared binding and list them in the plan, "
        "so one workspace covers the whole task. This is the mode that can produce an ADMITTED "
        "block and therefore a G5 timing; --d is ignored.",
    )
    parser.add_argument(
        "--upto",
        default="G4",
        choices=["G0", "G1", "G2", "G3", "G4", "G5"],
        help="deepest gate to run (default G4)",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if args.all_bindings and args.pin_only:
        parser.error("--all-bindings and --pin-only ask for opposite things; pick one")
    if args.all_bindings:
        ok, note = rewrite_for_all_bindings(run_dir)
        print(f"# ALL declared bindings, one document per (region, binding):\n#   {note}")
    else:
        if args.pin_only:
            ok, note = pin_divisor(run_dir, args.d)
            how = "pin-only (norm's divisor; the head-dim regions stay 64-wide)"
        else:
            ok, note = rewrite_for_binding(run_dir, args.d)
            how = "per-binding documents for every region"
        print(f"# D == {args.d} [{BINDINGS[args.d]}] via {how}:\n#   {note}")
    if not ok:
        return 1

    code, data = check(run_dir, args.upto)
    verdict, gate = data.get("verdict"), data.get("gate")
    print(f"\n# nomad check --upto {args.upto}: exit {code}, {verdict} at {gate}")

    emitted = sorted(
        p.name for p in (run_dir / "lowered").glob("*.cu") if not p.name.endswith(".ptx.cu")
    )
    print(f"# regions emitting CUDA ({len(emitted)}): {' '.join(emitted) or 'none'}")

    diags = data.get("diagnostics") or []
    if not (run_dir / "diagnostics" / "latest.json").is_file():
        # `data` is {} both when every region passed and when no report was written, and this
        # branch used to print "every region passed this gate" for both. That is a manufactured
        # admission, and it is the most dangerous instance of the shape in this repo because THIS
        # TOOL'S STDOUT IS PROSE: the GPU box transcribes it into gpu/TASKS.md and REPORT.md, which
        # is the one route into the paper with no checker on it. Distinguish the two before saying
        # anything, and say the honest thing when the check did not run. Re-stat the path here
        # rather than widen `check`'s return: `data == {}` cannot tell the two apart, and the file
        # is the only thing that can.
        print(f"# NO REPORT WRITTEN (exit {code}): this gate did not decide anything.")
        print("#   Do not transcribe this as a pass. Re-run, or report it as a harness error.")
    elif not diags:
        print("# no diagnostics: every region passed this gate")
    else:
        print(f"\n# {len(diags)} diagnostic(s), per region:")
        for d in diags:
            # `group` is the field that makes this per-region rather than per-block; print it.
            group = d.get("group") or "-"
            print(f"  [{group:<6}] {d.get('code'):<13} {(d.get('message') or '')[:150]}")

    # The per-region difftest numbers, which the diagnostics summarise but do not carry in full.
    difftest = (data.get("metrics") or {}).get("difftest") or {}
    if difftest:
        print("\n# G4 per region and binding:")
        for group, rows in sorted(difftest.items()):
            for row in rows:
                status = "ok" if row.get("ok") else "FAIL"
                detail = (
                    f"{row['mismatched']}/{row['numel']} differ, max_abs_err {row['max_abs_err']}"
                    if row.get("error") is None
                    else str(row["error"])[:90]
                )
                print(
                    f"  {group:<7} {row.get('shape', '?'):<18} {status:<4} {detail}"
                    f"  [atol={row.get('atol')} rtol={row.get('rtol')}]"
                )
    # `oracle` is only built once G4 has an oracle to describe (`check.py:529`), and the
    # `D-UNAVAILABLE` return above it (`check.py:514`) carries only `lower_metrics`. So on a host
    # with no CUDA runtime its absence is the correct answer, not a reporting gap.
    oracle = (data.get("metrics") or {}).get("oracle")
    if oracle:
        print(f"\n# oracle: {oracle}")
    else:
        print("\n# oracle: none recorded -- G4 did not reach an oracle on this host")

    if args.out:
        # The report verbatim, plus which binding produced it -- `latest.json` does not say, and a
        # D=1024 report and a D=256 report are otherwise indistinguishable once off the host.
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"d": args.d, "report": data}, indent=2), encoding="utf-8")
        print(f"# wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
