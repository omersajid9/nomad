"""Materialize one mutant from `mutants/manifest.yaml` into a run workspace.

The manifest stores a *patch*, not a frozen file: a JSON Pointer to a container, a field inside it,
and one edit. Applying it here keeps the mutants valid as `src/nomad/harness/templates.py` changes,
and makes every mutant exactly one edit by construction.

Importable (the study runner uses it) and runnable on its own:

    uv run python experiments/bug_injection/mutate.py --list
    uv run python experiments/bug_injection/mutate.py --id m05-dropped-barrier --run-dir RUNDIR
"""

from __future__ import annotations

import argparse
import copy
import difflib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "mutants" / "manifest.yaml"


class MutantError(Exception):
    """The manifest and the workspace disagree: the patch does not apply."""


@dataclass(frozen=True)
class Mutant:
    id: str
    cls: str
    named_class: str
    description: str
    file: str
    pointer: str
    field: str
    edit: dict[str, Any]
    expected_first_gate: str
    expected_code: str
    rationale: str

    @property
    def target_field(self) -> str:
        return f"{self.pointer}/{self.field}"


@dataclass(frozen=True)
class Manifest:
    version: int
    baseline: dict[str, Any]
    mutants: tuple[Mutant, ...]

    def get(self, mutant_id: str) -> Mutant:
        for mutant in self.mutants:
            if mutant.id == mutant_id:
                return mutant
        raise KeyError(mutant_id)


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> Manifest:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    mutants = tuple(
        Mutant(
            id=entry["id"],
            cls=entry["class"],
            named_class=entry.get("named_class", ""),
            description=" ".join(str(entry["description"]).split()),
            file=entry["file"],
            pointer=entry["pointer"],
            field=str(entry["field"]),
            edit=dict(entry["edit"]),
            expected_first_gate=entry["expected_first_gate"],
            expected_code=entry["expected_code"],
            rationale=" ".join(str(entry.get("rationale", "")).split()),
        )
        for entry in data["mutants"]
    )
    ids = [mutant.id for mutant in mutants]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise MutantError(f"duplicate mutant id(s) in {path}: {duplicates}")
    return Manifest(version=int(data["version"]), baseline=dict(data["baseline"]), mutants=mutants)


def _resolve_pointer(doc: Any, pointer: str) -> Any:
    """Walk an RFC 6901 pointer to the container it names."""
    node = doc
    for raw in pointer.strip("/").split("/"):
        if raw == "":
            continue
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            try:
                node = node[int(token)]
            except (ValueError, IndexError) as exc:
                raise MutantError(f"pointer {pointer!r}: no index {token!r}") from exc
        elif isinstance(node, dict):
            if token not in node:
                raise MutantError(f"pointer {pointer!r}: no key {token!r} (have {sorted(node)})")
            node = node[token]
        else:
            raise MutantError(f"pointer {pointer!r}: {token!r} descends into a scalar")
    return node


def _apply_edit(container: Any, field: str, edit: dict[str, Any], where: str) -> None:
    op = edit.get("op")
    if isinstance(container, list):
        try:
            index = int(field)
        except ValueError as exc:
            raise MutantError(f"{where}: field {field!r} is not a list index") from exc
        if op != "set":
            raise MutantError(f"{where}: op {op!r} is not supported on a list element")
        if not -len(container) <= index < len(container):
            raise MutantError(f"{where}: index {index} out of range")
        container[index] = edit["value"]
        return
    if not isinstance(container, dict):
        raise MutantError(f"{where}: pointer does not name a mapping or sequence")
    if op == "set":
        if field not in container:
            raise MutantError(f"{where}: key {field!r} absent (have {sorted(container)})")
        container[field] = edit["value"]
    elif op == "delete":
        if field not in container:
            raise MutantError(f"{where}: key {field!r} absent, nothing to delete")
        del container[field]
    elif op == "rename_key":
        if field not in container:
            raise MutantError(f"{where}: key {field!r} absent, nothing to rename")
        new_key = edit["to"]
        if new_key in container:
            raise MutantError(f"{where}: key {new_key!r} already present")
        container[new_key] = container.pop(field)
    elif op == "replace_text":
        if field not in container:
            raise MutantError(f"{where}: key {field!r} absent")
        text = container[field]
        if not isinstance(text, str):
            raise MutantError(f"{where}: key {field!r} is not a string")
        needle = edit["from"]
        if text.count(needle) != 1:
            raise MutantError(
                f"{where}: {needle!r} occurs {text.count(needle)} times in {text!r}; "
                "a replace_text edit must match exactly once"
            )
        container[field] = text.replace(needle, edit["to"])
    else:
        raise MutantError(f"{where}: unknown edit op {op!r}")


def target_path(run_dir: str | Path, mutant: Mutant) -> Path:
    """Resolve a manifest `file` against a workspace, substituting `{group}`."""
    run_dir = Path(run_dir)
    name = mutant.file
    if "{group}" in name:
        plan = yaml.safe_load((run_dir / "plan.yaml").read_text(encoding="utf-8"))
        groups = plan.get("groups") or []
        if not groups:
            raise MutantError(f"{run_dir}/plan.yaml has no groups to resolve {{group}} against")
        name = name.replace("{group}", str(groups[0]["id"]))
    path = run_dir / name
    if not path.is_file():
        raise MutantError(f"mutant {mutant.id}: target {name!r} not found under {run_dir}")
    return path


def apply_mutant(run_dir: str | Path, mutant: Mutant) -> tuple[Path, str]:
    """Apply one mutant in place. Returns (mutated file, unified diff)."""
    path = target_path(run_dir, mutant)
    before_text = path.read_text(encoding="utf-8")
    doc = yaml.safe_load(before_text)
    mutated = copy.deepcopy(doc)
    container = _resolve_pointer(mutated, mutant.pointer)
    _apply_edit(container, mutant.field, mutant.edit, f"mutant {mutant.id}")
    if mutated == doc:
        raise MutantError(f"mutant {mutant.id}: the edit changed nothing")
    after_text = yaml.safe_dump(mutated, sort_keys=False)
    path.write_text(after_text, encoding="utf-8")
    # Diff the normalized baseline so the only lines shown are the injected defect, not the
    # round-trip reformatting that safe_dump applies to the whole document.
    normalized = yaml.safe_dump(doc, sort_keys=False)
    diff = "".join(
        difflib.unified_diff(
            normalized.splitlines(keepends=True),
            after_text.splitlines(keepends=True),
            fromfile=f"a/{path.name}",
            tofile=f"b/{path.name}",
        )
    )
    return path, diff


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--list", action="store_true", help="print the manifest and exit")
    parser.add_argument("--id", help="mutant id to apply")
    parser.add_argument("--run-dir", help="run workspace to mutate in place")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    if args.list or not args.id:
        print(f"manifest version {manifest.version}, {len(manifest.mutants)} mutants")
        for mutant in manifest.mutants:
            print(
                f"  {mutant.id:24s} {mutant.cls:10s} "
                f"{mutant.expected_first_gate} {mutant.expected_code:14s} {mutant.target_field}"
            )
        return 0
    if not args.run_dir:
        parser.error("--id needs --run-dir")
    try:
        path, diff = apply_mutant(args.run_dir, manifest.get(args.id))
    except KeyError:
        print(f"unknown mutant id {args.id!r}", file=sys.stderr)
        return 2
    except MutantError as exc:
        print(f"mutant failed to apply: {exc}", file=sys.stderr)
        return 2
    print(f"mutated {path}")
    print(diff, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
