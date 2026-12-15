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
    def tier(self, name: str) -> MemoryTier: ...  # existing, unchanged
    def resolve_tier(self, ref: str) -> MemoryTier: ...  # NEW
    def tier_name_for(self, ref: str) -> str: ...  # NEW: ref -> physical tier name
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
    backend = device.backend  # 'cuda' | 'nki'
    if backend == "cuda":
        return lower_cuda(data, target_for(device))
    if backend == "nki":
        return lower_nki(data, device)
    raise LoweringError("L-TARGET", "", f"no backend for arch {device.arch!r}")
```

`lower_nki` is imported **lazily inside the branch** so the CPU/CUDA path never imports `nki`.

### The NKI lowering interface (frozen — TRN2 and DISPATCH both code to this)

```python
# src/nomad/lowering/nki/__init__.py
@dataclass(frozen=True)
class LoweredNkiKernel:
    name: str  # generated module name, unique per source
    function: str  # entry point == PKIR `kernel`
    source: str  # generated NKI Python source
    region: Any  # matched-region metadata (engine-agnostic)
    meta: dict[str, Any]  # tiles, tiers, byte footprints -> lowered/GROUP.json
    suffix: str = ".py"  # artifact extension

    def build(self):
        ...
        # exec the generated source, return the @nki.jit callable. Needs the nki package.

    def simulate(self, *args):
        ...
        # run via nki.simulate (CPU, no device). THIS is the G4 oracle path.

    def compile_neff(self, out: Path) -> Path:
        ...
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

## 10. PKIR v0.3 constructs: carried state and predicated tiles (frozen schema)

§9.6 deferred two constructs until `reduce`/`elementwise` were green on both backends. They are
green, so these land here. Together they make the **fused attention region** (`RMSNorm → QKV →
SDPA → out-proj`) expressible as PKIR: without carried state, online softmax needs a second pass
over the scores; without a predicate, a causal tile has to be cut into rectangles.

As in §9, the **schema and the G1 static checks** are owned by the NEUTRAL/SDPA track; the two
lowerings code against exactly these shapes. Both additions are **additive**: `carry` defaults to
`false`, the two step kinds are new `Step` branches with the same `wait`/`signal` slot fields as
`copy`/`matmul`, and every v0.1/v0.2 document keeps its meaning byte-for-byte.

### 10.1 `carry` — loop-carried running state

```yaml
buffers:
  m:   {tier: scratch,     shape: [tile.m], dtype: f32, carry: true}   # running row max
  l:   {tier: scratch,     shape: [tile.m], dtype: f32, carry: true}   # running row sum
  acc: {tier: accumulator, shape: [tile.m, tile.k], dtype: f32, carry: true}
```

`carry: true` declares that the buffer holds **one running value that survives every trip of the
loop that updates it**, instead of being re-initialized per trip. That is the whole construct: the
proposal's online softmax is exactly "a max and a sum carried across K-trips, with a rescale".

Why a buffer flag and not a separate `state:` block: everything else a running value needs — a
tier, a shape, a dtype, a footprint — is already a buffer's, and `reduce`/`broadcast`/
`elementwise` already read and write buffers by name. A second declaration would double the
grammar and force every step to know two namespaces. The flag adds exactly the one fact the
checker cannot otherwise infer: *this buffer's value crosses a trip boundary*.

**"Register-resident" is a realization, not the contract.** The spec calls this
"register-resident running state" after its CUDA form. The portable contract is weaker and is
deliberately so: the state is *resident for the region and carried across trips*, and which tier
holds it stays a schedule decision like every other `buffers.*.tier`. A device whose `register`
role holds only scalars (so no tile or vector buffer can live there at all) must be able to carry
the same state in its `scratch` or `accumulator` tier, so **G1 does not constrain a carried
buffer's tier.** Constraining it to the `register` role would make the construct unportable, which
is the exact failure §0 exists to remove.

A carried buffer may not declare `stages`: staging rotates a slot array per trip, which is the
opposite of carrying one value across trips. Both keys together is `P-SCHEMA`.

#### What G1 proves about a carried buffer

Let its **carrying loop** be the innermost `for` enclosing the first step that writes it. Writes
are the `dst` of any step and the `acc` of a `matmul`; reads are `src`, `a`, `b`, `operand` and
`factor`. For every buffer declared `carry: true`:

|obligation|diagnostic|located at|
|---|---|---|
|some step **inside a loop** writes it — otherwise it is loop-invariant and `carry` is a false declaration|`S-CAPABILITY`|`/buffers/<name>/carry`|
|some step **outside that loop and before it** writes it — the initialization|`S-CAPABILITY`|`/buffers/<name>/carry`|
|**no `fill` inside the carrying loop** targets it — a `fill` sets a constant, which destroys the carry every trip|`S-CAPABILITY`|the offending `fill`'s `dst`|
|some step **reads** it — otherwise the carry is dead|`S-CAPABILITY`|`/buffers/<name>/carry`|

Three honest notes on this table, because a checker that rejects a valid program is worse than
none:

1. **"updated exactly once per trip" is not the obligation, and must not be.** A running
   accumulator is legitimately written *twice* per trip — once by the `rescale` and once by the
   `matmul` that accumulates into it. The defect that "exactly once" was aiming at is
   *re-initialization*, which row 3 catches exactly and decidably.
2. **"read after the loop" is not the obligation either.** A running row max is consumed only
   *inside* the loop, by the rescale factor it computes; requiring a read after the loop would
   reject a correct flash-attention region. G1 therefore proves the decidable half — the carry is
   consumed somewhere — and whether the epilogue actually normalizes by the carried denominator is
   a numeric fact only G4's differential test can judge.
3. No new `S-*` code is introduced. `S-CAPABILITY` is already this file's code for "the region is
   structurally not something this stack can run" (`unknown role`, `fill destination is not a
   buffer`, `loop variable shadows an existing name`), and every message below names the PKIR
   pointer and the repair.

### 10.2 `rescale` — scale carried state by a per-row vector

```yaml
- rescale:
    role: <role name>
    dst: <buffer[slice]>        # must be declared `carry: true`; rescaled in place
    factor: <buffer[slice] | float>
    axis: row | col             # row = one factor per row (indexes axis 0)
    op: mul | div               # optional, default `mul`
    wait: [...]
    signal: [...]
```

Semantics, for `axis: row`: `dst[i, j] ← dst[i, j] ∘ factor[i]`, where `∘` is `op`. For
`axis: col` the factor indexes axis 1. A rank-1 `dst` takes `axis: row` and the operation is
elementwise. A float `factor` scales uniformly.

Why this is not `broadcast` + `elementwise mul`: it is, *semantically* — and that composition is
the right spelling for an ordinary tile (§9.2/§9.3). What it is not is the same program. The
composition materializes a full tile-shaped buffer of the broadcast factor, which is precisely
what an online-softmax region must not do: the factor is one value per row, the target is carried
accumulator state, and the per-trip rescale is the step whose cost the whole construct exists to
avoid. `rescale` names that read-modify-write directly, so both backends can realize it inside
their accumulator tier with no staging buffer, and so the checker has a single step to hang the
carry obligations on.

`rescale` requires **no new capability**: it is a multiply (or divide) by a broadcast operand, and
every device that can run §9's `elementwise` can run it. Restricting `dst` to a carried buffer is
deliberate — for a non-carried tile, use `broadcast` + `elementwise`.

G1 checks, beyond the shared role/slot checks:

|check|code|
|---|---|
|`dst` names a declared buffer|`S-CAPABILITY`|
|`dst` is declared `carry: true`|`S-CAPABILITY`|
|`axis` is in range for `dst`'s rank (`col` on a rank-1 `dst` is not)|`S-SLICE`|
|a buffer `factor` is rank-1, or rank-2 with a unit axis|`S-SLICE`|
|the `factor`'s length equals `dst`'s extent on the axis `axis` names|`S-SLICE`|

### 10.3 `mask` — a tile masked by a predicate

```yaml
- mask:
    role: <role name>
    src: <buffer[slice]>        # optional; absent means in place (src = dst)
    dst: <buffer[slice]>
    index: [q_idx, k_idx]       # one name per axis of `dst`, in axis order
    where: "bm*tile.m + q_idx >= kt*tile.n + k_idx"
    value: -.inf                # written where the predicate is FALSE
    wait: [...]
    signal: [...]
```

Semantics: `dst[i0, i1, ...] ← src[i0, i1, ...] if where else value`, with `index[a]` bound to the
tile-local index of axis `a` of `dst`. A causal mask is the one-liner above: `index` names the
query and key axes of the score tile, and `where` states the condition in **global** coordinates,
built from the block and loop indices the region already has in scope. Nothing else in the grammar
changes — a slice stays rectangular, and the predicate is what makes the *tile* non-rectangular.

This is §3's slice grammar extended by an explicitly **bound** index, which matters: writing the
predicate over free names inside the slice string would leave "what is `q_idx`?" to each lowering
to guess. `index` binds it to an axis, once, in the document.

`where` is an ordinary PKIR affine predicate (spec §3's expression grammar: comparisons, `&&`,
`||`, `!`), so it needs no new expression support. Its free names may be the `index` names,
`params`, `tile.*`, `bm`/`bn`, and any enclosing loop variable.

**`mask` (the step) is not `copy`'s `mask: true` (the flag).** The flag predicates a store on the
*destination tensor extent* — the ragged-edge rule from v0.1. The step predicates a tile on an
*affine condition over its own indices*. They compose; neither replaces the other.

No capability gates `mask`. A predicated select is realizable on every target, and this file's
standing rule (§9.3's note, and `static.py`'s comment on `copy_engines`) is that a *realization
strategy* is not an admission gate: a backend that cannot realize one says so at G3 with
`L-TEMPLATE`, never at G1.

G1 checks, beyond the shared role/slot checks:

|check|code|
|---|---|
|`index` names one name per axis of `dst`|`S-SLICE`|
|`index` names are distinct|`S-CAPABILITY`|
|no `index` name shadows a `param`, `tile.*`, `bm`/`bn` or an enclosing loop variable|`S-CAPABILITY`|
|`where` parses, and is a **predicate** (a comparison or a boolean combination), not an arithmetic expression|`S-SLICE`|
|`where` uses only the names above|`S-SLICE`|
|`src` and `dst` name the same rectangle, when both are given|`S-SLICE`|

**Numerics, which is G4's to judge, not G1's.** `value: -.inf` makes the subsequent `exp` return
exactly zero, which is what a masked softmax means. A row in which *every* element is masked then
has no finite maximum, and `exp(m - m)` on two infinities is NaN. With `where: q_idx >= k_idx` and
equal query/key tiling the diagonal tile always has unmasked elements, but a tile strictly above
the diagonal is entirely masked, and a region must not visit one (a causal schedule stops the
K-loop at the diagonal). That is a schedule obligation the differential test judges; G1 cannot see
it, and does not pretend to.

### 10.4 The worked region

`examples/sdpa.pkir.yaml` is the normative online-softmax region (carried `m`/`l`/`acc`, a
`rescale` per trip, no mask — the reference block's `attn` op is `causal: false`), and
`examples/sdpa_causal.pkir.yaml` is the same region plus the one `mask` step, so a lowering author
can read the causal variant as a diff. Both are written with portable tier **roles** and a
`default` placement, so they retarget with zero PKIR edits, and both pass G1 **and** G2 clean on
sm86 and trn2 today.

What a lowering actually receives, through `lowering_view` / `model_dump(by_alias=True,
exclude_none=True)` — these are the exact keys to match on:

```python
{"tier": "shared", "shape": ["tile.m"], "dtype": "f32", "carry": True}  # buffers.m
{"rescale": {"role": "vec", "dst": "l", "factor": "alpha", "axis": "row", "op": "mul"}}
{
    "mask": {
        "role": "vec",
        "dst": "Sc",
        "index": ["q_idx", "k_idx"],
        "where": "bm*tile.m + q_idx >= kt*tile.n + k_idx",
        "value": float("-inf"),
    }
}
```

`carry` is present on **every** buffer (`False` when unwritten, since it is not `None`), `op`
defaults in as `"mul"`, and `src`/`wait`/`signal` are absent when the document omits them.

### 10.5 Two G1 checks the mutation study found missing

Neither is an SDPA construct; both are static facts about any document that the CUDA template was
catching at G3 by string match, which means the NKI backend was not catching them at all
(`mutants/manifest.yaml` predicts G1 for both). Both reuse `S-CAPABILITY`, which is the code the
manifest already predicts, and both carry a `hint` naming the repair.

1. **Co-consumed staged buffers agree on `stages`** (`m07-stages-mismatch`). Among the operand
   buffers of one `matmul`, those that declare `stages` must declare the *same* depth: one
   consumer cannot drain two slot arrays of different lengths per trip. Operands that declare no
   `stages` are exempt — mixing a staged operand with an unstaged one is legal and the fused
   RMSNorm→GEMM region does exactly that. Located at the disagreeing buffer's own `stages` key.

2. **Buffer row strides respect the device's alignment rules** (`m08-bad-stride`). Two rules, each
   **skipped when the DeviceSpec omits its input** (§7):
   - a declared `stride[0]`, in bytes, must be a multiple of `copy_engines.chunk_bytes` — the
     granule a tile copy moves, which is why the reference region pads its rows to
     `tile.k + 8` halves;
   - a `matmul` operand's leading dimension (its `stride[0]`, or its row width when no stride is
     declared), in elements, must be a multiple of `capabilities.matmul.ldm_multiple` when the
     device declares one. `trn2.yaml` deliberately declares none, so the rule is not applied there
     rather than guessed.

   The first rule is applied only to a buffer that *declares* a stride, because `stride` is by
   definition the padding a lowering must preserve (spec §3); an implied row width of a rank-1
   statistic vector is not a copy granule and is not checked against one.

### 10.6 The vector steps carry no slot fields, and what that costs

`reduce`, `broadcast`, `elementwise`, `rescale` and `mask` take no `wait`/`signal`. That was a
deliberate simplification in v0.2 — vector steps were read as operating inside one worker's own
tile, which needs no cross-worker handshake — and `examples/sdpa.pkir.yaml` consequently declares
no slot on any of its thirteen steps of those five kinds (12 in the K-loop body of 20, plus the
top-level `rescale acc/l`). Its `copy Pf->Ph` and `layout` steps are `role: vec` too, but are
`copy`/`layout` kinds, which do take slots and do declare them — the role and whether a step bears
slots are independent, and conflating them overstates the gap.

**The sm86 attention lowering falsifies the premise**, for two distinct reasons that are worth
separating, because only the first is about the tier:

1. *register -> scratch.* A `reduce ... axis: row` over a `register`-role score tile must pass
   through shared memory, because a WMMA fragment's element-to-row mapping is not public API — so
   the worker that *wrote* a score is not the worker that reduces its row.
2. *Row vectors read across workers.* `mnew`, `alpha` and the carried `l` are `[tile.m]` vectors
   produced by one worker's rows and read by all four on the next step. This is intrinsic to
   splitting a 1-D row vector across workers whose `worker_tile.unit` tiles a 2-D accumulator.

Four barriers per K-trip are therefore emitted *unconditionally*, as a property of the realization
rather than of the document. They are commented
`realization fence` in the emitted source and are never attributed to a document edge, which is the
honest treatment available — but it has a measurable consequence worth stating rather than filing
as an implementation detail:

> **The mutation study has no slot-mutation sensitivity on the vector steps.** Mutants `m05` and
> `m06` work by deleting a declared `wait`, and the test that a realization emits *only* what the
> document declares is checked per slot edge. Neither instrument can reach a barrier that no slot
> declares. So "G2 `V-RACE` catches dropped synchronization" is demonstrated for the slots the
> document carries, and is **untested** for these four fences.

Sharper than "untested": these fences are **unverifiable by any gate we have**. G2's `V-RACE`
analysis reasons over declared slots, so it can neither flag a missing fence nor confirm a present
one. This is still a gap in coverage rather than in soundness — the fences are emitted
unconditionally, so no document edit can drop them — but what holds that soundness up is a template
author having placed them correctly, and nothing downstream checks that. The region is safe; the
claim about *why* it is safe is narrower than it reads, and the warrant is a human, not an
instrument.

**Decision: v0.3 stays frozen, and this stays a stated limitation.** Adding optional slots to the
vector steps is the right v0.4 change — it would let a document say where a fence is required and
let the mutation study reach it — but it widens the schema every backend matches against, five CUDA
templates (`tiled_gemm`, `fused_norm_gemm`, `sdpa`, `layout`, `rmsnorm`) and the NKI templates all
match on exact step sequences today, and the deadline does not have room to re-verify that surface.
That the registered surface has grown from three to five since this was first written strengthens
the case for freezing rather than weakening it.

If v0.4 is ever scoped from this text, note the split above: "give the accumulator tier row
addressing" fixes cause (1), which is two of the four fences. Cause (2) survives it. Recording the
reasoning so the next person does not have to rediscover why the steps look asymmetric: it is not
that vector steps are inherently slot-free, it is that v0.2 assumed a tier that sm86 does not have.

### 10.7 An overhanging `copy` slice has no spelling for "clip", and the backends disagree

This one is a live violation of §1 rather than a gap in coverage, so it is written up here with the
same discipline as §10.6: what the two backends actually do, measured; why no document edit fixes
it; and the v0.4 key that would.

**The spec asserts both readings.** `docs/pkir-spec.md` §5, in a single sentence, says that every
`copy` slice "is the intersection of its affine range with the tensor or buffer extent" **and** that
`pad: zero` on reads and `mask: true` on the store are "what make ragged `M`/`N` safe". Those are
two different programs for the last tile of a ragged axis, and each backend implemented one:

| | what it emits for an unpadded overhanging read | consequence |
|---|---|---|
| **trn2** (`lowering/nki/vector_region.py`) | `<axis>_n = min(<TILE>, <param> - <axis>0)`, and every downstream tile slice uses the shortened extent | the absent lanes are **never materialized**; a reduction's trip count shortens with them |
| **sm86** (`lowering/cuda/tiled_gemm.py`) | the load, unguarded | a **literal out-of-bounds global read** |

Measured on `examples/qkv_proj.pkir.yaml`, which lowers on both backends: deleting `pad: zero` from
the A-operand copy (this is `mutants/manifest.yaml`'s `m12-missing-pad`) leaves every trn2
*instruction* byte-identical — the clipping bindings are emitted unconditionally, so only a prose
realization note changes — while sm86 gains the out-of-bounds load. One document, two backends,
opposite semantics, which is exactly what §1 and §3 exist to forbid.
`tests/unit/test_portability_overhang.py` pins both halves so neither can flip quietly.

**Why no document edit fixes it.** A v0.3 document has exactly two spellings for a tile that
overhangs — `pad: zero`, or nothing — and **neither of them says "clip"**:

- `pad: zero` is right for a *contracted operand*, whose padded lanes contribute `0` to the dot
  product and therefore change nothing. It is wrong for a *reduction over the ragged axis itself*:
  `softmax`'s denominator would sum `exp(0 - m)` for every absent lane, which is the defect
  `V-EQUIV`'s pad-neutrality check reports at `/body/5/reduce` on both `softmax.pkir.yaml` and
  `softmax_col.pkir.yaml` the moment the key is added. Measured by replay in
  `tests/unit/test_lowering_block_regions.py`: max relative error **0.74** at 64 valid columns of
  128 — every element of every valid row wrong, and the rows no longer sum to 1.
- Omitting it is right only when the slice provably stays inside the extent, and silent otherwise.

So the three `softmax*.pkir.yaml` documents are **correct as written** and must not gain `pad: zero`
— they say what they require in a comment, because the schema gives them no field to say it in. A
requirement written in a comment is the definition of a schema gap.

**The v0.4 key** (B13's expressiveness family — see `docs/blockers.md` §B13): a per-axis spelling of
what the last tile does, e.g. `clip: [m]` alongside the existing `pad`, or promoting `pad` from a
scalar to a per-axis mapping whose values are `zero | clip`. `clip` means the slice is the
intersection, the extent passed downstream is the clipped one, and a reduction over a clipped axis
has a correspondingly shorter trip count. Two things make this more than a spelling convenience:

1. **The two realizations are observably different, not two ways to write one thing.** Clipping
   shortens a reduction's trip count; zero-filling does not. For a softmax denominator clip is right
   and zero-fill is wrong by the whole padded width; for a GEMM operand tile zero-fill is right and
   clip is *unexpressible*, because clipping the contraction would change `K`. **A flag correct for
   one region shape and catastrophic for the other cannot have a silent default.** That sentence is
   the reason `clip` has to be written down per axis rather than inferred from the step kind.
2. **It is what lets a backend refuse honestly.** `lowering/nki/softmax.py` already rejects
   `pad: zero` at `/body/0/copy/pad` — the Trainium side can say "I will not realize that". The CUDA
   side cannot say the converse, because a document that *needs* clipping is spelled identically to
   one that needs nothing. With `clip` in the schema, `tiled_gemm` refuses with `L-TEMPLATE` and the
   hazard is a gate failure instead of a warning.

**Decision: v0.3 stays frozen, and the CUDA lowering warns instead.** No committed document reaches
the unguarded path — every one pads its operand copies, and there is no CUDA softmax template — so
the hazard is **latent, not live**. But "not reachable today" is a property of the example set, not
of the compiler: the next CUDA softmax template gets a silent out-of-bounds read. **All five CUDA
templates** now locate each provable overhang (`tiled_gemm.UnguardedRead`), print it into the
emitted kernel under a `#warning` so the toolchain reports it too, and carry it into
`lowered/<group>.json` as `unguarded_reads` — written even when empty, so an artifact reader can
tell "checked, none found" from "never looked".

That last guarantee is the reason the port covered all five rather than the one template where the
hazard was found. An absent key is ambiguous, so the property is worth nothing while it holds for
one template of five — and two of the four ports, `rmsnorm` and `fused_norm_gemm`, are templates
the attention block uses, so the block's own artifacts carried the ambiguity until they were done.
Each copy's axes are supplied by its own `match`, which is the only place that knows which loop or
grid index covers what, but the *decision* is one function in one place so the five cannot drift.

Two structural results fell out of doing all five, both worth keeping:

- **the gain vector is never undecided.** `rmsnorm` and `fused_norm_gemm` already *require*
  `assume: ["K == <length>"]` — they refuse the region otherwise, because the mean's divisor is a
  literal — so the pin always settles whether the tile divides the extent. `K == 1024` with
  `tile.k = 32` proves the rank-1 `[K]` gain is safe; `K == 1000` proves it reads 24 elements past
  the end. Worth naming as a design observation rather than a coincidence: **a pin introduced for
  arithmetic soundness also buys decidability for an unrelated check.** Nothing about the mean's
  divisor has anything to do with memory safety, yet requiring it is what makes this axis always
  answerable;
- **a compound extent is declined by the template and decided by the gate above it.** The block's
  `norm` region strides `ceil_div(B * S, tile.m)`, and proving whether `B * S` can be a non-multiple
  of 64 needs the shape bindings, which a template does not hold. So the lowering says nothing
  there. **G2 does**, on the same region, with the witness the template could not construct:

  ```text
  V-OOB /body/1/for/body/0/copy/src
    copy src slice 'x[bm*tile.m : bm*tile.m + tile.m, ks*tile.k : ks*tile.k + tile.k]' leaves the
    tensor extent of 'x': axis 0 upper bound 'bm*tile.m + tile.m' reaches 17600 against extent
    17544 at bm = 274, B = 136, S = 129
  ```

  This is the layering working as designed, not a hole: the layer that holds the bindings decides
  what the layer that does not must decline. It is the same division of labour as `pad: zero` being
  refused by `lowering/nki/softmax.py` at G3 while `V-EQUIV` reports the resulting contamination at
  G2 — each check answers where it has the information to answer soundly.

That raises the obvious follow-up — if `V-OOB` decides *every* unpadded overhang, compound or
simple, what is the G3 warning for? **The arm where G2 is switched off.** `m12-missing-pad` is
caught by `V-OOB` under `full` and admitted at G5 with exit 0 under `tests-only`, and measured
end to end on this host the mutated region under `tests-only` produces a diagnostic set
*byte-identical to the control's* — no `V-OOB`, because G2 never ran. The warning in the emitted
kernel and in `unguarded_reads` is the only thing that arm says about a read that leaves the
tensor, and it says it without changing the arm's verdict. The two layers are not redundant; they
cover different gate configurations, and the weaker configuration is the one a reader of this
contract is most likely to be running.

It is a warning and **not** an `L-*` refusal, and the measurement is what settles it.
`m12-missing-pad` is precisely this edit, and `experiments/bug_injection/on-gpu/mutants.csv`
(session `20261215-044007`) records that the `full` arm catches it at **G2 `V-OOB`** while the
`tests-only` arm **admits it at G5 with exit 0** — it is one of the three admitted kernels that are
the project's headline result. A G3 refusal would therefore change nothing in the `full` arm, where
G2 already fires, and in the `tests-only` arm would pull a mutant out of the admitted column and
book it as a harness error (`L-TEMPLATE` is exit 2). Reporting a hazard must not move the thing it
is reporting on. Two further reasons, independent of the study: an unpadded copy whose slice stays
inside the extent is legal and faster, so refusing the construct outright would reject valid
realizations; and the overhang is reported only where it is *provable*, so a refusal would
eventually have to fire on a case this check cannot actually prove.

Worth recording, because it is the sharpest single argument for the warning: on sm86 that
out-of-bounds read **ran and was admitted**. It did not fault, and whatever it read from beyond `x`
left the result inside G4's tolerance. Under `tests-only` nothing in the stack says a word about
it, which is the failure mode this project exists to name — so the warning is the only signal that
arm produces, and it produces it without changing the arm's verdict.
