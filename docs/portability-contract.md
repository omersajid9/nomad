# Portability Contract v1 — making "only the DeviceSpec changes" true

**Status:** authoritative interface for the final push. Every agent implements *against* this
document. If an item here is wrong or infeasible, **report it** — do not silently redesign.

## 0. Why this exists

The proposal's central claim is:

> Can one agent + verifier stack, working from a portable IR parameterized by a device spec,
> soundly gate a fused attention block for NVIDIA GPUs and Trainium, with only the `DeviceSpec`
> changing between them?

Today that claim is **false at the type level**, not merely unimplemented:

| Leak | Location |
|---|---|
| `Buffer.tier: Literal["shared", "register"]` | `pkir/models.py:52` |
| `Placement.warps`, `WarpTile.mma` | `pkir/models.py:41-48` |
| `RuntimeSpec` *requires* `threads_per_warp`, `warps_per_block_max`, `threads_per_block_max` | `devicespec/spec.py:16-21` |
| `Capabilities` *requires* `tensor_core_mma` | `devicespec/spec.py:56-58` |
| `SyncSpec` *requires* `barrier_scope`, `async_wait` | `devicespec/spec.py:61-63` |
| footprint keyed on the literal tiers `"shared"` / `"register"` | `pkir/static.py:157-170, 321` |
| occupancy computed in warps/SM | `cost/model.py:67, 110-113` |

Trainium has no warps, no threads, and no tier named `shared`. A valid `trn2.yaml` **cannot be
written** against the current schema. This contract removes the leaks.

## 1. The one non-negotiable design rule

**Backwards compatibility is mandatory.** Every change below is *additive with aliases*. The
existing CUDA path — `lowering/cuda/tiled_gemm.py`, `harness/templates.py`,
`examples/qkv_proj.pkir.yaml`, `tests/unit/test_lowering_cuda.py` — must keep working
**unmodified**. `pytest -m "not gpu and not nki"` must stay green (73 passed) throughout.

This is what makes five agents able to work at once: the blast radius stays inside the schema and
the static checker.

## 2. Memory tiers become role-tagged

A `DeviceSpec` tier gains an optional `role`, drawn from a **closed portable set**:

```
global | scratch | accumulator | register
```

- `global` — off-chip device memory (sm86 `global`, trn2 `hbm`)
- `scratch` — on-chip, compute-addressable staging (sm86 `shared`, trn2 `sbuf`)
- `accumulator` — on-chip accumulation target for matmul (sm86 `register`, trn2 `psum`)
- `register` — per-worker private storage (sm86 `register`, trn2 `register`)

```yaml
memory_tiers:
  global:   {role: global,   capacity_bytes: 48000000000, alignment_bytes: 256}
  shared:   {role: scratch,  capacity_bytes: 102400, max_per_block_bytes: 101376, alignment_bytes: 16}
  register: {role: register, capacity_bytes: 262144, alignment_bytes: 4}
```

**Default when `role:` is absent** (back-compat): tier named `global` → `global`, `shared` →
`scratch`, `register` → `register`. Any other unnamed-role tier is an error only if a PKIR document
references it by role.

A device may map two roles onto one tier (sm86: `register` serves both `register` and
`accumulator`). Add `roles: [register, accumulator]` as the plural form; `role:` is sugar for a
one-element `roles:`.

### Required `DeviceSpec` API

```python
class DeviceSpec:
    def tier(self, name: str) -> MemoryTier: ...          # existing, unchanged
    def resolve_tier(self, ref: str) -> MemoryTier: ...    # NEW
    def tier_name_for(self, ref: str) -> str: ...          # NEW: ref -> physical tier name
```

`resolve_tier(ref)` resolution order, first match wins:
1. a tier whose **name** is exactly `ref` (so legacy `shared` keeps working);
2. a tier whose **roles** contain `ref`;
3. raise `KeyError` → the caller emits `S-CAPABILITY` naming `memory_tiers` and the available
   names/roles.

## 3. Placement becomes worker-generic

`Placement` gains portable spellings; CUDA spellings stay as **aliases**:

| portable (new) | legacy alias (keep working) |
|---|---|
| `workers: int` | `warps: int` |
| `worker_tile: {unit: [...]}` | `warp_tile: {mma: [...]}` |
| `specialize: bool` | `specialize: bool` (unchanged) |

A document uses **one** spelling; mixing `warps` and `workers` in the same placement entry is
`P-SCHEMA`. Internally, normalize to `workers` / `worker_tile.unit` and have `.warps` /
`.warp_tile.mma` remain readable properties so `tiled_gemm.py` needs no edit.

`worker_tile.unit` accepts **2 or 3** extents (sm86 uses 2).

### Device-independent placement

`PkirDoc.placement` is `dict[str, Placement]` keyed by device name. That is itself a portability
leak: retargeting would force the agent to edit the PKIR.

Add the reserved key **`default`**. Resolution order for target device `D`:

1. `placement[D.name]`
2. `placement["default"]`
3. otherwise `S-PLACEMENT`, message naming the device and the keys present.

A PKIR document that uses only `default` retargets with **zero PKIR edits** — this is precisely the
number experiment E3 reports.

## 4. DeviceSpec: CUDA fields become optional

### `runtime`

| portable (new, all optional) | meaning | legacy alias |
|---|---|---|
| `workers_per_block_max` | parallel workers per region | `warps_per_block_max` |
| `worker_lanes` | lanes inside one worker (32 = warp; 128 = trn2 partitions) | `threads_per_warp` |
| `workers_per_unit_max` | workers resident per parallel unit → occupancy | `warps_per_sm_max` |
| `parallel_units` | SMs / NeuronCores | `sm_count` |
| `lanes_per_block_max` | hard lane ceiling | `threads_per_block_max` |

**Every field becomes optional.** Legacy names are accepted and normalized onto the portable ones;
the portable names are the canonical accessors. A check that needs an absent field is **skipped**,
never guessed — see §7.

### `capabilities`

- `tensor_core_mma` → `matmul` (**alias `tensor_core_mma` kept**), and becomes **optional**.
  - `shapes`, `a`, `b`, `acc` as today.
  - `ldm_multiple` becomes optional (Trainium has no `ldm` rule).
  - **NEW** `accumulate_in: <role>`, default `register` — the tier role a matmul accumulator must
    live in. sm86: `register`. trn2: `accumulator` (PSUM).
- **NEW, optional** `transcendental: {ops: [exp, rsqrt], max_rel_error: 1.0e-3}`
- **NEW, optional** `reduce: {ops: [add, max], scopes: [tile_row, tile_col]}`
- `convert` stays, becomes optional.

If a PKIR region uses a capability the device does not declare → `S-CAPABILITY`, naming the
missing `capabilities.*` key. **This is the gate that makes capability-gating real.**

### `sync`

```yaml
sync:
  primitives: [barrier]        # NEW: barrier | semaphore ; optional
  barrier_scope: block         # now optional
  async_wait: group            # now optional
```

### `backend` (new, top level)

```yaml
backend: cuda    # cuda | nki
```

Optional. Default inferred from `arch`: `sm*` → `cuda`; `trn*` / `inf*` → `nki`. This is what
§6's dispatch keys on.

## 5. Static checker changes (`pkir/static.py`)

1. **Footprint** (`:157-170`): accumulate per **resolved physical tier name**, not per literal
   `"shared"`. Limit = that tier's `max_per_block_bytes or capacity_bytes`. The `S-CAPACITY`
   message must name the resolved tier.
2. **Placement** (`:113-127`): `workers` vs `runtime.workers_per_block_max`; lane ceiling
   vs `lanes_per_block_max`. Skip either when the device omits it.
3. **Worker tile** (`:128-150`): divisibility unchanged; when `capabilities.matmul` is present,
   also require `unit` to be divisible by one of `matmul.shapes`. When absent, skip.
4. **Accumulator** (`:321`): replace `acc.tier != "register"` with
   `resolved_role(acc.tier) != capabilities.matmul.accumulate_in`.
5. New code `S-CAPABILITY` cases for missing `matmul` / `transcendental` / `reduce`.

Diagnostics stay device-free: name `DeviceSpec` keys and PKIR pointers, never vendor instructions.

## 6. Backend dispatch

`src/nomad/lowering/__init__.py`:

```python
def lower(doc, device) -> LoweredKernel | LoweredNkiKernel:
    backend = device.backend            # 'cuda' | 'nki'
    if backend == "cuda": return lower_cuda(data, target_for(device))
    if backend == "nki":  return lower_nki(data, device)
    raise LoweringError("L-TARGET", "", f"no backend for arch {device.arch!r}")
```

`lower_nki` is imported **lazily inside the branch** so the CPU/CUDA path never imports `nki`.

### The NKI lowering interface (frozen — TRN2 and DISPATCH both code to this)

```python
# src/nomad/lowering/nki/__init__.py
@dataclass(frozen=True)
class LoweredNkiKernel:
    name: str                 # generated module name, unique per source
    function: str             # entry point == PKIR `kernel`
    source: str               # generated NKI Python source
    region: Any               # matched-region metadata (engine-agnostic)
    meta: dict[str, Any]      # tiles, tiers, byte footprints -> lowered/GROUP.json
    suffix: str = ".py"       # artifact extension

    def build(self): ...
        # exec the generated source, return the @nki.jit callable. Needs the nki package.
    def simulate(self, *args): ...
        # run via nki.simulate (CPU, no device). THIS is the G4 oracle path.
    def compile_neff(self, out: Path) -> Path: ...
        # neuronx-cc -> .neff. G3 on trn2. Raise LoweringError('L-COMPILE', ...) on failure.

def lower(doc, device: DeviceSpec) -> LoweredNkiKernel: ...
```

Artifacts land as `lowered/GROUP.py` (+ `lowered/GROUP.neff`), mirroring `.cu` / `.ptx`.

## 7. The honesty rule for absent capabilities

When a device omits a field a check needs:

- **skip the check** and record it as skipped;
- **never** substitute a CUDA default to keep a check alive;
- **never** report a cost/occupancy number derived from a guess — emit `null`.

`cost/model.py` occupancy becomes `min()` over only the terms the device actually declares; with
no declared term, `occupancy_hint: null`.

A silently-defaulted device constant is indistinguishable from a measured one in the final table.
That is exactly the failure mode this project exists to criticize.

## 8. Definition of done

```sh
PY=/fsx/mosajid/projects/nomad/.conda/nomad/bin/python
$PY -m pytest -m "not gpu and not nki" -q     # 73 passed, nothing weakened
$PY -m ruff check src tests experiments && $PY -m ruff format --check src tests experiments
$PY -m nomad.harness.cli cost <run> --group qkv_proj    # unchanged numbers for sm86
```

Plus: `devices/trn2.yaml` loads through `load_device_from_path` and a PKIR document using only
role-named tiers and a `default` placement passes G1 **for both devices**.

The headline number this unlocks: **files changed to retarget sm86 → trn2 = 1** (`devicespec.yaml`),
**PKIR edits = 0**.

## 9. PKIR v0.2 constructs (frozen schema)

These unlock RMSNorm, softmax and the layout regions (`docs/pkir-spec.md §9`). The **schema and
static checks** are owned by the NEUTRAL track; the **lowerings** are separate tracks that code
against exactly these shapes. Each is a new `Step` branch, same `wait`/`signal` slot fields as
`copy`/`matmul`.

### 9.1 `reduce` — intra-tile reduction

```yaml
- reduce:
    role: <role name>
    src: <buffer[slice]>
    dst: <buffer[slice]>        # rank-1 (vector) or rank-2 with a unit axis
    op: add | max
    axis: row | col             # row = reduce along the free axis, producing one value per row
    init: 0.0                   # optional; identity for `op` when absent
    wait: [...]
    signal: [...]
```

Requires `capabilities.reduce` to declare both `op` and `axis` (`scopes: [tile_row, tile_col]`),
else `S-CAPABILITY`.

### 9.2 `broadcast` — vector → tile

```yaml
- broadcast: {role: ..., src: <rank-1 buffer>, dst: <rank-2 buffer>, axis: row | col, wait: [...], signal: [...]}
```

### 9.3 `elementwise` — unary and binary tile math

```yaml
- elementwise:
    role: ...
    src: <buffer[slice]>
    dst: <buffer[slice]>
    op: exp | rsqrt | mul | add | sub | div | scale | max
    operand: <buffer[slice] | float>   # required for binary ops, forbidden for unary
    wait: [...]
    signal: [...]
```

`op: exp | rsqrt` requires `capabilities.transcendental.ops` to contain it → otherwise
`S-CAPABILITY`. The accuracy contract is `capabilities.transcendental.max_rel_error`; a lowering
realizing it with a faster approximation must stay inside that bound, and the bound is what G4's
tolerance is justified against. Unary ops with `operand` set, or binary without, are `P-SCHEMA`.

### 9.4 `layout` — first-class layout transform

```yaml
- layout:
    role: ...
    src: <buffer[slice]>
    dst: <buffer[slice]>
    kind: split | merge | transpose
    parts: 3                    # split/merge only: Q|K|V is parts: 3
    axis: 0                     # axis split or merged; transpose uses `perm`
    perm: [1, 0]                # transpose only
    wait: [...]
    signal: [...]
```

`split`/`merge` must conserve element count; `transpose` must be a permutation of the rank. A
`layout` step whose `src` and `dst` extents disagree is `S-SLICE`, located at the offending field.

### 9.5 Rank-1 buffers

`Buffer.shape` may now be rank 1 (a per-row vector, e.g. RMSNorm's row statistic, softmax's
row max/sum). Footprint accounting treats rank-1 like any other buffer.

### 9.6 Deferred to a later track (do **not** implement in the schema yet)

- register-resident **running softmax state** carried across K-trips with rescale (proposal's
  online softmax);
- **causal masks** / non-rectangular predicates;
- multi-region programs sharing buffers.

These are named here only so nobody designs them into v0.2 by accident. They arrive after the
`reduce`/`elementwise` constructs are green on both backends.
