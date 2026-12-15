"""DeviceSpec models and loader: one YAML per device parameterizes the whole stack.

Portability contract (``docs/portability-contract.md`` §2-§4): the portable spellings are the
canonical field names, the CUDA spellings stay readable as validation aliases and properties, and
every CUDA-shaped field is optional so a non-warp device (Trainium) can be described at all. A
check that needs an absent field is skipped, never guessed (§7).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from nomad.yaml_lines import load_yaml

#: The closed portable set of memory-tier roles (contract §2).
TierRole = Literal["global", "scratch", "accumulator", "register"]

#: Role a tier carries when the YAML declares none, keyed by the legacy tier name (contract §2).
DEFAULT_TIER_ROLES: dict[str, tuple[TierRole, ...]] = {
    "global": ("global",),
    "shared": ("scratch",),
    "register": ("register",),
}

Backend = Literal["cuda", "nki"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def _reject_mixed(data: Any, *pairs: tuple[str, str]) -> Any:
    """Reject a mapping that spells the same field both portably and legacily."""

    if isinstance(data, dict):
        for portable, legacy in pairs:
            if portable in data and legacy in data:
                raise ValueError(f"give either {portable!r} or {legacy!r}, not both")
    return data


def _choices(*names: str) -> AliasChoices:
    return AliasChoices(*names)


class RuntimeSpec(_Model):
    """Worker-generic execution-resource limits; every field is optional (contract §4)."""

    workers_per_block_max: int | None = Field(
        default=None,
        gt=0,
        validation_alias=_choices("workers_per_block_max", "warps_per_block_max"),
    )
    worker_lanes: int | None = Field(
        default=None, gt=0, validation_alias=_choices("worker_lanes", "threads_per_warp")
    )
    workers_per_unit_max: int | None = Field(
        default=None, gt=0, validation_alias=_choices("workers_per_unit_max", "warps_per_sm_max")
    )
    parallel_units: int | None = Field(
        default=None, gt=0, validation_alias=_choices("parallel_units", "sm_count")
    )
    lanes_per_block_max: int | None = Field(
        default=None,
        gt=0,
        validation_alias=_choices("lanes_per_block_max", "threads_per_block_max"),
    )

    @model_validator(mode="before")
    @classmethod
    def _one_spelling(cls, data: Any) -> Any:
        return _reject_mixed(
            data,
            ("workers_per_block_max", "warps_per_block_max"),
            ("worker_lanes", "threads_per_warp"),
            ("workers_per_unit_max", "warps_per_sm_max"),
            ("parallel_units", "sm_count"),
            ("lanes_per_block_max", "threads_per_block_max"),
        )

    # Legacy CUDA accessors, kept readable so the sm86 lowering needs no edit.
    @property
    def threads_per_warp(self) -> int | None:
        return self.worker_lanes

    @property
    def warps_per_block_max(self) -> int | None:
        return self.workers_per_block_max

    @property
    def threads_per_block_max(self) -> int | None:
        return self.lanes_per_block_max

    @property
    def warps_per_sm_max(self) -> int | None:
        return self.workers_per_unit_max

    @property
    def sm_count(self) -> int | None:
        return self.parallel_units


class MemoryTier(_Model):
    """One physical memory tier. ``roles`` tags it with portable role names (contract §2)."""

    capacity_bytes: int = Field(gt=0)
    alignment_bytes: int = Field(gt=0)
    max_per_block_bytes: int | None = Field(default=None, gt=0)
    roles: list[TierRole] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _role_is_sugar_for_roles(cls, data: Any) -> Any:
        """``role: scratch`` is sugar for ``roles: [scratch]``; giving both is an error."""

        if not isinstance(data, dict) or "role" not in data:
            return data
        data = dict(data)
        role = data.pop("role")
        if role is None:
            return data
        if data.get("roles"):
            raise ValueError("give either 'role' or 'roles', not both")
        data["roles"] = [role]
        return data

    @property
    def limit_bytes(self) -> int:
        """The per-region ceiling a footprint is checked against."""

        return self.max_per_block_bytes or self.capacity_bytes

    @property
    def limit_key(self) -> str:
        """Which DeviceSpec key ``limit_bytes`` came from, for diagnostics."""

        return "max_per_block_bytes" if self.max_per_block_bytes else "capacity_bytes"


class CopyEngines(_Model):
    chunk_bytes: int = Field(gt=0)
    element_bytes: int = Field(gt=0)
    async_: bool = Field(default=False, alias="async")
    commit_groups: bool = False
    zero_fill_on_guard_false: bool = False


class MmaOperand(_Model):
    dtype: str
    layout: str


class MatmulCapability(_Model):
    """``capabilities.matmul`` (legacy ``capabilities.tensor_core_mma``)."""

    shapes: list[list[int]]
    a: MmaOperand
    b: MmaOperand
    acc: str
    ldm_multiple: int | None = Field(default=None, gt=0)
    accumulate_in: TierRole = "register"


#: Back-compat alias for the pre-portability class name.
TensorCoreMma = MatmulCapability


class Transcendental(_Model):
    """``capabilities.transcendental``: which unary ops exist and their accuracy contract."""

    ops: list[str] = Field(default_factory=list)
    max_rel_error: float | None = Field(default=None, gt=0)


class ReduceCapability(_Model):
    """``capabilities.reduce``: which intra-tile reductions and scopes exist."""

    ops: list[str] = Field(default_factory=list)
    scopes: list[str] = Field(default_factory=list)


class Convert(_Model):
    pairs: list[list[str]]
    rounding: str


class Capabilities(_Model):
    matmul: MatmulCapability | None = Field(
        default=None, validation_alias=_choices("matmul", "tensor_core_mma")
    )
    convert: Convert | None = None
    transcendental: Transcendental | None = None
    reduce: ReduceCapability | None = None

    @model_validator(mode="before")
    @classmethod
    def _one_spelling(cls, data: Any) -> Any:
        return _reject_mixed(data, ("matmul", "tensor_core_mma"))

    @property
    def tensor_core_mma(self) -> MatmulCapability | None:
        return self.matmul


class SyncSpec(_Model):
    primitives: list[str] = Field(default_factory=list)
    barrier_scope: str | None = None
    async_wait: str | None = None


class CostSpec(_Model):
    peak_flops: dict[str, float]
    bandwidth_bytes_s: float | None = None


def _backend_for_arch(arch: str) -> Backend | None:
    if arch.startswith("sm"):
        return "cuda"
    if arch.startswith(("trn", "inf")):
        return "nki"
    return None


class DeviceSpec(_Model):
    name: str
    model: str | None = None
    arch: str
    backend: Backend | None = None
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    memory_tiers: dict[str, MemoryTier]
    copy_engines: CopyEngines
    capabilities: Capabilities = Field(default_factory=Capabilities)
    sync: SyncSpec = Field(default_factory=SyncSpec)
    cost: CostSpec

    @model_validator(mode="after")
    def _apply_defaults(self) -> DeviceSpec:
        """Infer ``backend`` from ``arch`` and give unnamed tiers their legacy role (§2, §4)."""

        if self.backend is None:
            self.backend = _backend_for_arch(self.arch)
        for name, tier in self.memory_tiers.items():
            if not tier.roles:
                tier.roles = list(DEFAULT_TIER_ROLES.get(name, ()))
        return self

    def tier(self, name: str) -> MemoryTier:
        try:
            return self.memory_tiers[name]
        except KeyError as exc:
            raise KeyError(f"device {self.name!r} has no memory tier {name!r}") from exc

    def tier_name_for(self, ref: str) -> str:
        """Resolve a tier name *or* portable role to a physical tier name (contract §2).

        First match wins: an exact tier name, then a tier carrying ``ref`` as a role. Raises
        ``KeyError`` naming ``memory_tiers`` and what the device does offer.
        """

        if ref in self.memory_tiers:
            return ref
        for name, tier in self.memory_tiers.items():
            if ref in tier.roles:
                return name
        offered = ", ".join(
            f"{name} (roles: {'/'.join(tier.roles) or 'none'})"
            for name, tier in self.memory_tiers.items()
        )
        raise KeyError(
            f"{ref!r} is not a memory_tiers name or role on device {self.name!r}; "
            f"memory_tiers offers {offered}"
        )

    def resolve_tier(self, ref: str) -> MemoryTier:
        """The tier a PKIR ``buffers.*.tier`` reference denotes, by name or by role."""

        return self.memory_tiers[self.tier_name_for(ref)]

    def tier_roles(self, ref: str) -> list[TierRole]:
        """The portable roles of the tier ``ref`` resolves to."""

        return list(self.resolve_tier(ref).roles)


DEFAULT_DEVICES_DIR = Path(__file__).resolve().parents[1] / "devices"


def load_device(name: str, specs_dir: str | Path | None = None) -> DeviceSpec:
    """Load ``<specs_dir>/<name>.yaml``; defaults to the canonical ``src/nomad/devices``."""

    root = Path(specs_dir) if specs_dir is not None else DEFAULT_DEVICES_DIR
    path = root / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"device spec not found: {path}")
    data, _ = load_yaml(path)
    spec = DeviceSpec.model_validate(data)
    if spec.name != name:
        raise ValueError(f"device file {path} declares name {spec.name!r}, expected {name!r}")
    return spec


def load_device_from_path(path: str | Path) -> DeviceSpec:
    data, _ = load_yaml(path)
    return DeviceSpec.model_validate(data)
