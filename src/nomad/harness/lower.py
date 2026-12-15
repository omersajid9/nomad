"""G3: lower PKIR regions, write the backend's source artifact, and optionally compile it.

The harness owns this step; the agent only edits PKIR. A lowering error is an `L-*` diagnostic
located by the PKIR JSON Pointer the template rejected. Source generation is always available;
compiling it needs a toolchain and is reported separately so a checkout without one can still
inspect the generated source.

Two backends, one artifact shape (portability contract §6):

| backend | source            | binary              | compiler     |
|---------|-------------------|---------------------|--------------|
| `cuda`  | `lowered/G.cu`    | `lowered/G.ptx`     | `nvcc -ptx`  |
| `nki`   | `lowered/G.py`    | `lowered/G.neff`    | `neuronx-cc` |

`lowered/GROUP.json` describes either one. Only keys the backend actually has are written: a
Trainium region has no `threads` and no `shared_bytes`, and contract §7 forbids substituting a CUDA
default to keep a key alive.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nomad.devicespec.spec import DeviceSpec, load_device_from_path
from nomad.diagnostics import Diagnostic
from nomad.graph.plan import PlanDoc
from nomad.lowering import LoweredKernel, LoweringError, backend_for, lower
from nomad.pkir.models import PkirDoc, parse_pkir
from nomad.yaml_lines import LineMap, load_yaml, loc_line

LOWERED_DIR = "lowered"
_POINTER_KEYS = {"async": "async_", "for": "for_", "copy": "copy_", "matmul": "matmul"}

#: Source suffix per backend; a lowering may override it with its own `suffix` field.
SOURCE_SUFFIX = {"cuda": ".cu", "nki": ".py"}
#: Compiled-artifact suffix per backend.
BINARY_SUFFIX = {"cuda": ".ptx", "nki": ".neff"}
#: The compiler each backend's binary artifact needs, for honest `L-TOOLCHAIN` messages.
BINARY_COMPILER = {"cuda": "nvcc", "nki": "neuronx-cc"}
#: Where a number produced *downstream* of this artifact comes from. `nki` artifacts are exercised
#: by `nki.simulate` on the CPU, so a reader of the results table can tell simulation from silicon.
BINARY_EXECUTION = {"cuda": "device", "nki": "cpu-simulator"}

#: Region facts worth recording when a backend exposes them (contract §7: never defaulted).
_REGION_FACTS = ("tile", "stages", "warps", "workers", "threads", "shared_bytes")
#: Keys lifted from `lowered/GROUP.json` into the gate report's metrics.
_METRIC_KEYS = (
    "document",
    "backend",
    "source",
    "binary",
    "ptx",
    "compiled",
    "shared_bytes",
    "threads",
    "compile_error",
    "binary_error",
    "ptx_error",
)


@dataclass(frozen=True)
class LoweredArtifact:
    group: str
    kernel: Any  # LoweredKernel (cuda) | LoweredNkiKernel (nki)
    source_path: Path
    meta_path: Path
    backend: str = "cuda"
    binary_path: Path | None = None  # .ptx on cuda, .neff on nki
    compiled: bool = False
    compile_error: str | None = None
    binary_error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    #: The PKIR document this artifact was lowered from, as the plan spells it. A group may name
    #: several (`graph/plan.py`), one per shape binding, and then it has one artifact per document;
    #: the group alone no longer identifies an artifact, so the document is carried with it.
    document: str = ""

    @property
    def ptx_path(self) -> Path | None:
        """Back-compat alias: the CUDA binary artifact, `None` on any other backend."""
        return self.binary_path if self.backend == "cuda" else None

    @property
    def ptx_error(self) -> str | None:
        return self.binary_error if self.backend == "cuda" else None


def _pointer_loc(pointer: str) -> tuple[Any, ...]:
    if not pointer:
        return ()
    parts: list[Any] = []
    for raw in pointer.strip("/").split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        parts.append(int(part) if part.isdigit() else _POINTER_KEYS.get(part, part))
    return tuple(parts)


def _lower_diag(
    exc: LoweringError,
    group: str,
    display: str,
    lines: LineMap,
) -> Diagnostic:
    path = _pointer_loc(exc.pointer)
    return Diagnostic(
        code=exc.code,
        message=exc.message,
        file=display,
        line=loc_line(lines, path),
        pointer=exc.pointer,
        group=group,
    )


def _which(program: str) -> str | None:
    """`program` on PATH, or beside the running interpreter (conda envs are not on PATH here)."""
    found = shutil.which(program)
    if found:
        return found
    candidate = Path(sys.executable).resolve().parent / program
    return str(candidate) if candidate.is_file() else None


def find_nvcc() -> str | None:
    """Locate nvcc on PATH or under CUDA_HOME/CUDA_PATH. CUDA only."""
    found = shutil.which("nvcc")
    if found:
        return found
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(variable)
        if root:
            candidate = Path(root) / "bin" / "nvcc"
            if candidate.is_file():
                return str(candidate)
    return None


def find_neuronx_cc() -> str | None:
    """Locate neuronx-cc on PATH, beside the interpreter, or under NEURON_HOME. NKI only."""
    found = _which("neuronx-cc")
    if found:
        return found
    root = os.environ.get("NEURON_HOME")
    if root:
        candidate = Path(root) / "bin" / "neuronx-cc"
        if candidate.is_file():
            return str(candidate)
    return None


def find_compiler(backend: str) -> str | None:
    """The compiler `backend`'s binary artifact needs, or `None` when this host has none."""
    if backend == "cuda":
        return find_nvcc()
    if backend == "nki":
        return find_neuronx_cc()
    return None


def compile_ptx(kernel: LoweredKernel, output: Path, *, timeout: int = 180) -> Path:
    """Compile the device-only half of a lowered CUDA kernel to PTX with `nvcc -ptx`."""
    nvcc = find_nvcc()
    if nvcc is None:
        raise LoweringError(
            "L-TOOLCHAIN",
            "",
            "nvcc not found on PATH or under CUDA_HOME; cannot emit PTX on this machine",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    source = output.with_suffix(".ptx.cu")
    source.write_text(kernel.device_source, encoding="utf-8")
    target_arch = kernel.cuda_cflags[-1].rsplit("_", 1)[-1] if kernel.cuda_cflags else "86"
    command = [
        nvcc,
        "-ptx",
        f"-arch=sm_{target_arch}",
        "-O3",
        "-std=c++17",
        str(source),
        "-o",
        str(output),
    ]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LoweringError("L-COMPILE", "", f"nvcc failed: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        message = detail[-1] if detail else f"nvcc exited {proc.returncode}"
        raise LoweringError("L-COMPILE", "", message[:300])
    return output


def compile_neff(kernel: Any, output: Path) -> Path:
    """Compile a lowered NKI kernel to a NEFF through the lowering's own `compile_neff`."""
    compiler = getattr(kernel, "compile_neff", None)
    if compiler is None:
        raise LoweringError(
            "L-TOOLCHAIN",
            "",
            "the nki lowering exposes no compile_neff; cannot emit a NEFF on this machine",
        )
    if find_neuronx_cc() is None:
        raise LoweringError(
            "L-TOOLCHAIN",
            "",
            "neuronx-cc not found on PATH or under NEURON_HOME; cannot emit a NEFF on this machine",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    return Path(compiler(output))


def compile_binary(kernel: Any, backend: str, output: Path) -> Path:
    """Compile the backend's binary artifact: PTX on `cuda`, NEFF on `nki`."""
    if backend == "cuda":
        return compile_ptx(kernel, output)
    if backend == "nki":
        return compile_neff(kernel, output)
    raise LoweringError("L-TARGET", "", f"no binary artifact defined for backend {backend!r}")


def _region_meta(region: Any) -> dict[str, Any]:
    """Collect only the region facts the backend's lowering actually exposes.

    A Trainium region has neither `threads` nor `shared_bytes`; those keys are therefore written
    when the lowering has them and omitted otherwise. Contract §7 forbids guessing them.
    """
    out: dict[str, Any] = {}
    for name in _REGION_FACTS:
        value = getattr(region, name, None)
        if value is None:
            continue
        out[name] = list(value) if isinstance(value, (tuple, list)) else value
    return out


def _artifact_meta(
    *,
    group: str,
    backend: str,
    kernel: Any,
    run_dir: Path,
    source_path: Path,
    binary_path: Path | None,
    compiled: bool,
    compile_error: str | None,
    binary_error: str | None,
    document: str = "",
) -> dict[str, Any]:
    """Build `lowered/GROUP.json` for either backend."""
    binary = str(binary_path.relative_to(run_dir)) if binary_path is not None else None
    # A lowering's own metadata first (NKI tiles, tiers, byte footprints per contract §6), then the
    # region facts it exposes, then the harness-owned identity and paths, which always win.
    meta: dict[str, Any] = dict(getattr(kernel, "meta", None) or {})
    meta.update(_region_meta(getattr(kernel, "region", None)))
    meta.update(
        {
            "group": group,
            # Which of the group's documents this is. A one-document group names the same file its
            # plan entry always named; a group with one document per shape binding needs it to tell
            # its artifacts apart.
            "document": document,
            "backend": backend,
            "kernel": kernel.function,
            "module": kernel.name,
            "source": str(source_path.relative_to(run_dir)),
            "binary": binary,
            "compiled": compiled,
            "compile_error": compile_error,
            "binary_error": binary_error,
            "provenance": {
                "backend": backend,
                "toolchain": BINARY_COMPILER.get(backend),
                # Where downstream numbers come from: silicon on `cuda`, the CPU simulator on `nki`.
                "execution": BINARY_EXECUTION.get(backend),
            },
        }
    )
    if backend == "cuda":  # back-compat aliases for the CUDA artifact readers
        meta["ptx"] = binary
        meta["ptx_error"] = binary_error
        meta["cuda_cflags"] = list(getattr(kernel, "cuda_cflags", ()))
    elif backend == "nki":
        meta["neff"] = binary
    return meta


def artifact_name(group_id: str, document: str, *, only: bool) -> str:
    """The artifact key and file stem for one of a group's documents.

    A group with a single document keeps the group id it has always used, so `lowered/qkv_proj.cu`
    and every reader of `metrics.lowered[group]` are untouched. A group that names one document per
    shape binding gets one artifact per document, which cannot all be called `norm`: the document's
    own file stem disambiguates them (`norm.norm_d1024`, `norm.norm_d256`), and the group id stays
    the prefix so `lowered/` still sorts by region.
    """
    if only:
        return group_id
    stem = Path(document).name
    for suffix in (".pkir.yaml", ".pkir.yml", ".yaml", ".yml"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return f"{group_id}.{stem}"


def _documents_of(group: Any, docs: Any) -> list[tuple[str, PkirDoc]]:
    """Pair a group's document paths with their parsed documents, in plan order.

    `docs[group.id]` is either one `PkirDoc` (the spelling every caller used before a group could
    name several) or a sequence of them, and a sequence must be exactly as long as the group's
    document list: a short one would silently lower fewer regions than the plan names, which is the
    one failure mode this whole mechanism exists to prevent. `zip(strict=True)` is what says so.
    """
    parsed = docs[group.id]
    if isinstance(parsed, PkirDoc):
        parsed = [parsed]
    return list(zip(group.documents, parsed, strict=True))


def lower_run(
    run_dir: str | Path,
    plan: Any,
    docs: dict[str, Any],
    device: DeviceSpec,
    *,
    want_binary: bool = False,
    build: bool = False,
    group_id: str | None = None,
) -> tuple[dict[str, LoweredArtifact], list[Diagnostic]]:
    """Lower every document of every group and write its source (+ the binary when requested).

    Keyed by `artifact_name`, i.e. by group id while a group names one document, which is every
    plan written before groups could name several.
    """
    run_dir = Path(run_dir)
    root = run_dir / LOWERED_DIR
    root.mkdir(exist_ok=True)
    artifacts: dict[str, LoweredArtifact] = {}
    diags: list[Diagnostic] = []

    for group in plan.groups:
        if group_id is not None and group.id != group_id:
            continue
        documents = _documents_of(group, docs)
        for display, doc in documents:
            name = artifact_name(group.id, display, only=len(documents) == 1)
            _, lines = load_yaml(run_dir / display)
            try:
                backend = backend_for(device)
                kernel = lower(doc, device)
            except LoweringError as exc:
                diags.append(_lower_diag(exc, group.id, display, lines))
                continue

            suffix = str(getattr(kernel, "suffix", None) or SOURCE_SUFFIX.get(backend, ".txt"))
            source_path = root / f"{name}{suffix}"
            meta_path = root / f"{name}.json"
            source_path.write_text(kernel.source, encoding="utf-8")

            binary_path: Path | None = None
            binary_error: str | None = None
            if want_binary:
                try:
                    binary_path = compile_binary(
                        kernel, backend, root / f"{name}{BINARY_SUFFIX.get(backend, '.bin')}"
                    )
                except LoweringError as exc:
                    binary_error = exc.message
                    diags.append(_lower_diag(exc, group.id, display, lines))

            compiled = False
            compile_error: str | None = None
            if build:
                try:
                    kernel.build()
                    compiled = True
                except Exception as exc:  # compilation is external; keep the message bounded
                    compile_error = f"{type(exc).__name__}: {exc}"[:300]

            meta = _artifact_meta(
                group=group.id,
                document=display,
                backend=backend,
                kernel=kernel,
                run_dir=run_dir,
                source_path=source_path,
                binary_path=binary_path,
                compiled=compiled,
                compile_error=compile_error,
                binary_error=binary_error,
            )
            meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            artifacts[name] = LoweredArtifact(
                group=group.id,
                kernel=kernel,
                source_path=source_path,
                meta_path=meta_path,
                backend=backend,
                binary_path=binary_path,
                compiled=compiled,
                compile_error=compile_error,
                binary_error=binary_error,
                meta=meta,
                document=display,
            )

    return artifacts, diags


def artifact_metrics(artifacts: dict[str, LoweredArtifact], run_dir: str | Path) -> dict[str, Any]:
    """Project each artifact's metadata into the gate report (`run_dir` fixes the paths' root)."""
    run_dir = Path(run_dir)
    return {
        "lowered": {
            group: {key: art.meta[key] for key in _METRIC_KEYS if key in art.meta}
            for group, art in artifacts.items()
        }
    }


def lower_workspace(
    run_dir: str | Path,
    *,
    want_ptx: bool = False,
    group_id: str | None = None,
) -> tuple[dict[str, LoweredArtifact], list[Diagnostic], dict[str, Any]]:
    """Load a run's plan and PKIR, lower it, and return artifacts, diagnostics and metrics.

    `want_ptx` also compiles the backend's binary artifact: PTX on `cuda`, NEFF on `nki`.
    """
    run_dir = Path(run_dir)
    plan_data, _ = load_yaml(run_dir / "plan.yaml")
    plan = PlanDoc.model_validate(plan_data)
    if group_id is not None and group_id not in {group.id for group in plan.groups}:
        raise ValueError(f"unknown group {group_id!r}")
    docs: dict[str, list[PkirDoc]] = {}
    for group in plan.groups:
        if group_id is not None and group.id != group_id:
            continue
        parsed: list[PkirDoc] = []
        for display in group.documents:
            doc, diags = parse_pkir(run_dir / display, display=display)
            if diags or doc is None:
                return {}, diags, {}
            parsed.append(doc)
        docs[group.id] = parsed
    device = load_device_from_path(run_dir / "devicespec.yaml")
    artifacts, diags = lower_run(
        run_dir,
        plan,
        docs,
        device,
        want_binary=want_ptx,
        group_id=group_id,
    )
    return artifacts, diags, artifact_metrics(artifacts, run_dir)
