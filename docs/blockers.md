# Blockers — what is stopping a real measurement, and who is fixing it

Policy: **we run on real devices.** We are sitting on a trn2.48xlarge and have a GPU box; anything
reported as "cannot run here" must first be proven to be a hardware limit rather than a missing
package or an unwired code path. Most of what was filed as a blocker turned out to be the latter.

Status values: `fixing` (a track owns it now) · `routed` (owner notified) · `open` (nobody yet) ·
`external` (needs hardware or a human decision we do not control).

| # | Blocker | Status | Owner | Real fix |
|---|---|---|---|---|
| B1 | **On-device Trainium execution** | **resolved** | TRN-DEVICE | NKI kernels now execute on this node's silicon; G4 **and** G5 measured on NeuronDevice 0. Root cause was *not* the hypothesis below. |
| B1b | trn2 G5 is an estimate, not a measurement | fixing | TRN-DEVICE | Falls out of B1: with the runtime bound, `measured: false` becomes a real timing. |
| B2 | No NVIDIA GPU on this node | external | GPU box | `gpu/run_gpu.sh` is shipped; the GPU agent runs it. Not fixable here. |
| B3 | Compute Sanitizer arm of E2 unrun | **external** | GPU box | Unavailable on WSL2 (WDDM): "Device not supported", measured 2026-12-15, `gpu/out/20261215-031003-*/sanitizer-t1.log`. Report the arm as unavailable **with the reason**. |
| B4 | `V-EQUIV` symbolic equivalence unimplemented | fixing | V-EQUIV | Largest gap vs the proposal. Fallback (static + differential) is what exists. The same track already closed a **false-clean** in the witness generator — see §B4 below. |
| B5 | trn2 `occupancy_hint: 774` is fabricated | routed | FUSED-G4 | Must emit `null` when the DeviceSpec omits `workers_per_unit_max`. |
| B6 | 8 of 24 agent-ablation runs are `runner-error` | routed | AGENT-EVAL | Caused by a transient `GROUP_BASELINES` import break; re-run those cells. |
| B12 | **Agent submissions thrown out as invalid YAML** | **fixed** | ORCH | The prompt showed slices unquoted; a slice contains `: `, so YAML read it as a mapping. 4 of 6 agent failures. Prompt now requires quoted slices; re-run queued. |
| B7 | 4 of 6 attention-block regions `S-UNSUPPORTED` | fixing | GRAPH-OPEN | G1 wrongly answers "is there a template"; that is a G3 question. |
| B8 | The **fused** region is not portable | **partly resolved** | PORTABLE-FUSED | Placement is portable now (1 file changed, 0 PKIR edits, `S-PLACEMENT` gone). It still stops at G1 `S-CAPACITY` on trn2, and that part is **not** a portability leak — see §B8. |
| B9 | trn2 peak FLOPs / HBM bandwidth unsourced | **vendor figure found** | — | `nki/compiler/ncc_driver.py:701-714` ships `_PEAK_OPS_PER_SEC['trn2'] = 128*128*2*2.4e9` (78.64 TFLOP/s/NeuronCore) and `_PEAK_HBM_BW = 716e9`. Vendor-shipped, not published docs — see below before quoting. |
| B10 | The paper has never been typeset | **RESOLVED 2026-12-15** | `report/build_pdf.sh` | `tectonic` 0.17.0 (conda-forge) renders it: **22 pages, body ends p9 → body is 8.08 pp against a 5-page target**, 0 undefined refs, 0 unresolved cites. Tectonic fetches its own package bundle, so it supplied both missing halves — engine *and* `acmart.cls` — where every earlier route supplied one. **Page counts may now be claimed; measure with the script, do not model from words/page.** PDF-extracted word counts undercount ~16% (lost spaces in justified text). See §B10. |
| B11 | Duplicate gate study in `experiments/bug_injection/` | external | human | Ours and Hemank's are complementary; merging is a conversation, not a patch. |
| B13 | A PKIR document is pinned to one shape binding | **partly resolved** | CUDA-BLOCK / BINDING-SELECT | `kernel_doc_for_binding` now emits one document per binding — all six block regions × both `block_v0` bindings pass G0–G3 and compile, against four binding-2 refusals before. Plan-level selection of them is BINDING-SELECT's. What is left for v0.4 is the expressiveness that would make one document do (first instance: portability-contract §10.6) — see §B13. |

---

## B1 — on-device Trainium: what the error actually means

`import nki.runtime` fails with:

```
ImportError: nki.runtime is not available on this platform. The Neuron Runtime (libnrt) is only
shipped for amd64 Linux. Compile NKI kernels on any platform, but execute them on an amd64 Linux
host with a Neuron accelerator attached.
```

**That message is misleading here, and I previously took it at face value. The host already meets
every condition it names.** Measured on this node:

```
$ uname -m                        → x86_64            (amd64 Linux)
$ ls /dev/neuron*                 → /dev/neuron0 .. /dev/neuron15   (driver present)
$ /opt/aws/neuron/bin/neuron-ls   → instance-type: trn2.48xlarge
                                    16 NeuronDevices x 4 cores, 96 GB each  (devices visible)
$ ls /opt/aws/neuron/lib/libnrt.so.2.34.10.0  → present, 136 MB
```

So the accelerator, the driver and a system `libnrt` are all there. It is a packaging gap, not a
hardware limit.

### RESOLVED 2026-12-15 — and my hypothesis above was wrong

I guessed the missing pieces were `libneuronxla` and `torch-neuronx`. **They are not**, and neither
was installed in the fix. Listing both wheels shows neither bundles a `libnrt` at all —
`libneuronxla` ships `libneuronpjrt.so` plus a locator, and it serves the torch/JAX-XLA path, which
the NKI device route does not use. Recording the wrong guess here rather than quietly replacing it,
because the misdiagnosis is itself the useful part: that `ImportError` collapses *any* failure from
`from nrtpy import ...` into one "only shipped for amd64 Linux" message, which is what sent me down
the wrong path.

Three real gaps, in the order they bite:

1. **`nrtpy` was not installed.** `nki/runtime/__init__.py` is a thin re-export of the standalone
   `nrtpy` wheel, which is **not a declared dependency of `nki`**.
2. **`libnrt.so.1` was not on the loader path.** `/opt/aws/neuron/lib/libnrt.so.1` existed; it was
   simply not on `LD_LIBRARY_PATH`.
3. **The system `libnrt` was too old for the installed compiler.** `neuronx-cc 2.29.16866.0` emits
   NEFF feature bit 31; `libnrt 2.34.10.0` supports up to bit 29, so the kernel compiled and then
   failed at load with `NRT_UNSUPPORTED_NEFF_VERSION(10)`. Fixed by unpacking
   `aws-neuronx-runtime-lib 2.36.8` **into the repo** and putting it first on `LD_LIBRARY_PATH` — no
   root, nothing written to `/opt/aws/neuron`, nothing installed system-wide.

Note that gap 3 passes every *static* availability check and only fails at `nrt_load`. That is why
`src/nomad/lowering/nki/runtime.py` gates on a `selfcheck()` that actually compiles and runs a tiny
kernel, not on a probe: a probe alone would have reported a confident, wrong "device available".

**What is now measured on silicon** (`experiments/trn2_device/`): G4 correctness at all three shape
bindings (0 mismatched of 393,216 / 3,000,000 / 64) and G5 latency with
`{estimated: false, measured: true, source: nrtpy-device-benchmark}`. Independently confirmed by me:
`probe_device()` and `selfcheck()` both return available with `selfcheck_max_abs_err = 2.03e-06`,
and the *same* kernel under `nki.simulate` returns exactly `0.0` — the simulator is bit-exact where
the device's transcendental unit approximates, so the two oracles are distinguishable.

**`speedup` on trn2 stays `null`.** There is no device-side baseline to divide by: `torch-neuronx`
is not installed, and a host-side eager number is not a Trainium number. We do not report a trn2
speedup.

### Why it mattered
G4 on trn2 was `nki.simulate`, a CPU oracle, so every trn2 correctness number was *simulated* and G5
was a cost-model *estimate* with `measured: false`. The Trainium half of the evaluation is now
measured rather than argued.

### Guardrails
- `nki.simulate` must keep working. It is the only oracle on a machine without devices, and the
  mutation study depends on it.
- A lowered artifact's `provenance.execution` must distinguish `cpu-simulator` from `device`. A run
  that executed on silicon and a run that did not must never be indistinguishable in the artifact.
- **No SLURM.** The devices are already attached to this node.

## B9 — the trn2 peak figures: a source exists, and what we will and won't do with it

The installed compiler ships its own trn2 constants, at
`.conda/nomad-trn-dev/lib/python3.11/site-packages/nki/compiler/ncc_driver.py:701-714`:

```text
_PEAK_OPS_PER_SEC = {"trn2": 128 * 128 * 2 * 2.4e9}   # 78.64 TFLOP/s per NeuronCore
_PEAK_HBM_BW      = {"trn2": 716e9}                   # 716 GB/s per NeuronCore
```

This is a **vendor-shipped figure from a version-pinned artifact**, which is a better source than
nothing and a worse source than published documentation. It is reasonable to cite as
"`neuronx-cc 2.29.16866.0`, `ncc_driver.py`" — the exact string is reproducible from the pinned
environment, which is more than a datasheet URL gives us.

**What we do with it:** record it, with that provenance, as the origin of the constant.

**What we do not do with it: quote a utilization or roofline percentage as a result.** Our measured
88.56 GFLOP/s is ~0.11% of that peak. That number is *true* and it is in `experiments/trn2_device/`,
but publishing it as a headline would misrepresent what this project measures. NOMAD's claim is
about **admission** — that a portable region is lowered, verified and shown correct on two unlike
accelerators — not about peak throughput. The lowered trn2 kernel is a staged 64×64×32 tiled GEMM
written to be *checkable*, not tuned for the PE array, and a reader who sees "0.11% of peak" without
that context learns the wrong thing in both directions: it undersells the portability result and
oversells the kernel as an attempt at performance.

So: state the measured GFLOP/s, state the vendor peak and where it came from, and let a reader do
the division if they want it. Do not do the division for them in a headline, and do not omit the
peak to avoid the comparison.

## B4 — the false-clean the V-EQUIV track found on the way in

Worth separating from `V-EQUIV` itself, because it was the more urgent of the two.

`_witnesses()` generated only shapes **two tiles wide**. A region whose `assume` pinned a parameter
outside that set got an **empty witness set**, so the credit checks had nothing to instantiate and
the region came back **clean because the verifier went blind** — not because it was safe. Measured
on `examples/norm_qkv.pkir.yaml`, which pins `K == 1024`:

```text
as committed, K == 1024   ->  CLEAN         (0 witnesses generated)
re-pinned     K == 128    ->  V-DEADLOCK    (same region, same bug, now visible)
unpinned                  ->  V-DEADLOCK
```

The underlying defect was real: a `broadcast` consuming an unstaged `Gs` waited on `Gs.full` and
never signalled `Gs.free`, so the second `kt` trip would block forever. Fixed in the example and in
`harness/templates.py`; emitted CUDA byte-identical before and after (`513864c30326524e`).

**An unimplemented check is honest about covering nothing; a check that reports clean because it
could not run is not.** That is why this was taken ahead of `V-EQUIV` proper. The generator now
honours `assume`, and the fix was confirmed from outside: another track using the same deadlock as a
test fixture watched it change under them mid-run, from clean-at-`K == 1024` to *"the 1 initial
credit of `Gs` covers only 1 of 32 acquisitions"* at every pin.

## B8 — the fused region's trn2 rejection is real, and we did not paper over it

The portability half is done: `placement` uses the reserved `default` key, the retarget costs
**1 file changed (`devicespec.yaml`), 0 PKIR edits, 0 plan edits**, and `S-PLACEMENT` has dropped
out of the rejection set entirely. Proven stronger than a hash match —
`lower(legacy).source == lower(portable).source` as whole strings, so the portable spelling is
provably a renaming.

What remains is **not** a portability leak and must not be reported as one. The fused region
declares five `register`-role buffers (`sqt`, `Xsq`, `rs`, `gt`, `st`) totalling **33,024 B**, and
trn2's `register` role is **256 B of engine-sequencer scalars** — "no PKIR tile buffer can live
here", per `devices/trn2.yaml`. Three orders of magnitude. The plain GEMM dodges this because its
only `register` buffer is the matmul accumulator, which maps onto trn2's `accumulator` (PSUM) role.

The repair ladder was measured rather than asserted:

| repair | cost | result on trn2 |
|---|---|---|
| `tier-roles` | 0 edits | **no-op** — the tiers are already roles |
| `register`→`scratch` | 1 PKIR edit, 2 files | G1 ✓, G2 ✓, then G3 `L-TEMPLATE`: no NKI fused template |

**And that repair is a fork, not a retarget.** With `register`→`scratch`, *sm86 stops admitting the
region* (G3 `L-TEMPLATE` at `/buffers/sqt`, because the CUDA fused template requires those buffers
to resolve to the `register` role). One workspace cannot serve both devices here. Re-tiering would
have produced a much better headline by declaring a shared footprint the sm86 kernel does not have,
and it was correctly refused.

So the claim for the paper is: **the fused region retargets for one file and zero PKIR edits, and is
admitted to G0 on trn2.** Two things stand in the way and neither is a spelling problem — a tier
role whose capacity genuinely differs by 1000×, and a missing NKI fused template.

---

## B13 — a PKIR document is pinned to one shape binding

Two independent routes to the same limitation. The first is the one that cost an agent repair on
the attention block; the second is below it.

**What this entry does *not* cover: the attention score scale.** That one looks identical and is
not, and conflating the two cost the proposal's §3(1) table an empty NOMAD column, so the line is
worth drawing explicitly. The test is *what pins the value*:

| | pinned by | so a literal is |
|---|---|---|
| RMSNorm mean divisor | **nothing in the document** — `norm`'s `tile.k` is 32 while `D` is 1024 or 256 | wrong at one binding, so refusing is correct |
| head templates' `tile.k` | **nothing in the document** — a symbolic `D / H` with two bindings | no single value exists to write |
| attention score scale | **`tile.k`**, enforced by the emitted `TORCH_CHECK(HD == BK)` | uniquely determined, so the scaffold can and should write `1/sqrt(tile.k)` |

In the SDPA region the head dimension *is* `tile.k` and the host entry refuses any other value, so
`1/sqrt(tile.k)` is a document-**internal** constant — as determinate as `tile.k` itself, and owing
nothing to a shape binding. Omitting it was never a schema limitation; the scaffold's docstring
justified the omission by calling the head dimension symbolic, which is false here. The cost of
believing that justification was measured: the unscaled region makes the softmax nearly one-hot
(mean max row weight 0.788 against 0.096 scaled), so it returns roughly a single row of `V` where
the oracle averages 77, and **153,543 of 157,696 elements** missed at G4. With the scale, zero.
A value a document pins itself is not a blocker — it is a bug, and it is fixed by writing it.

### An `elementwise` operand cannot name a parameter, so a mean divisor is a literal

An `elementwise` step's `operand` must be a number. A normalized axis, however, is often a *symbol*:
`graph_attention_block` states its model dimension as the parameter `D`. So an RMSNorm region cannot
say "divide the sum of squares by the length of the axis I just reduced" — it must write a literal,
and that literal is sound only while `assume` pins the axis to the same length. Both CUDA RMSNorm
templates therefore refuse a divisor that disagrees with the pin, located at `/body/*/elementwise/
operand`, and `harness/templates.py` ships `operand: 1.0` as a **deliberate** placeholder rather
than guessing (commented at both sites, because otherwise it reads as an unfinished default).

Two costs, both real and both worth stating rather than hiding:

1. **One document serves one shape binding.** `block_v0` binds `D` to **1024 and 256**, so no single
   literal — and no single `assume: ["D == n"]` — is correct for the task. A two-shape block row
   needs two runs over two documents. Filling the placeholder in from the first binding would make
   the document *quietly wrong* at the second, which is strictly worse than loudly incomplete: a
   wrong divisor is a wrong `rsqrt` argument, i.e. a numerical defect a gate has to catch.
2. **It spends an agent repair on a schema limitation.** The scaffolded block cannot lower until an
   agent writes the pin and the divisor — two lines that teach nothing about kernel authoring.

**Decision: v0.3 stays frozen, same reasoning as portability-contract §10.6** — five CUDA templates
and the NKI templates all match on exact step sequences, and widening the operand surface means
re-verifying all of them. The v0.4 change is to let an operand name a symbol the document's shape
environment already binds (`operand: {symbol: D}` or similar), so the divisor is *derived from the
binding* instead of pinned against it. That removes the placeholder, the pin, and both costs above.

### The same limitation reached by a second route: `tile.k` in the head templates

**The head-split scaffolds are 64 wide by default and must be narrowed per binding.** In the
`attention`, `split` and `merge` templates `tile.k` *is* the head dimension — the move steps whole
heads by `tile.k` in the flattened tensor — so it is load-bearing, not a free tile choice.
`harness/templates.py::_tile_k` already derives it from the declared head extent whenever the graph
states that extent as an **integer** (and returns `None`, declining the group, when a concrete
extent is not a multiple of 8 rather than emitting a document G1 would reject for its padding). The
64 is the fallback for a **symbolic** extent, which is what the block graph declares: `q` is
`[B, H, S, D / H]`.

Deriving it for *the task* is **ill-posed, not merely unplumbed**. `block_v0` binds two shapes with
two different head dimensions — `{B:2, S:77, D:1024, H:16}` gives 64, `{B:1, S:8, D:256, H:8}` gives
32 — so there is no single value to derive, and whichever the generator picked would be wrong at the
other binding.

**It fails loudly, never silently.** The emitted host entry carries
`TORCH_CHECK(DH == BK, "... only correct at Dh == tile.k; see nomad.lowering.cuda.split_merge")`,
and `difftest/groups.py::_run_case` catches a candidate's exception **per binding** — "a crash is a
result, not an error" — so the second binding becomes one failing G4 row naming the repair while
the first still reports normally.

### Resolved per binding — `harness/templates.py::kernel_doc_for_binding`

The question "what literal is right for the task" was the wrong question: **a PKIR document is
correct for a *binding*, not for a task**, which is what this entry's title says and what the fix
follows from. Given a binding, `kernel_doc_for_binding` emits the document that binding needs —
`tile.k` at its head dimension, the mean divisor at its normalized extent, and an `assume` pinning
exactly the params whose values the document bakes in, so `verifier/shapes.pins_from_assume` can
decide which document covers which binding. Measured over `block_v0`: all six regions × both
bindings pass G0–G3 and compile under `nvcc -ptx`, against four binding-2 refusals before
(`norm` on `assume violated: D == 1024`, `split`/`merge` on `Dh == tile.k`, `attn` on
`lowered for head_dim == 64, got 32`).

Three properties worth keeping when this is wired into plan selection:

* **no guard is weakened.** The temptation is to loosen an `assume` so one document covers both
  bindings; that is the silently-wrong outcome this project argues against. A binding with no
  covering document must still be refused by name.
* **shape-general regions get one document, not two.** `qkv` and `out` were measured correct at
  *both* bindings on silicon, carry no bound literal, and are returned unchanged with no pins.
  Over-pinning refuses a binding the document is in fact correct for — the opposite failure, and
  just as wrong.
* **halving `tile.k` is not the whole edit for an attention region.** `worker_tile.unit` must tile
  the carried accumulator `acc[tile.m, tile.k]` into exactly `workers` units. The scaffold writes
  `[tile.m / 2, tile.n]`, which is right at binding 1 only because `tile.n` *happens* to equal
  `tile.k / 2` there; at 32 it silently becomes a 2×1 grid for 4 workers, which the CUDA template
  refuses at `/placement/default/workers`. `[tile.m / 2, tile.k / 2]` is correct at both.

What remains a v0.4 item is only the expressiveness: the IR still cannot say "divide by the axis I
just reduced", so this takes N documents where one would do.

## B10 — RESOLVED 2026-12-15. The paper renders; the page count is measured.

**`tectonic` 0.17.0 from conda-forge typesets `report/main.tex`.** `report/build_pdf.sh` builds it
and measures it. The first render: **22 pages, body ends on page 9, 0 undefined refs, 0 unresolved
citations**, `acmart[sigconf,nonacm,10pt]` as declared. So the body is **8.08 pages against a 5-page
target** — a fact, where for most of the project there was only an inference.

**Why the workarounds below all failed and this did not.** Every earlier attempt treated the problem
as *install a TeX distribution*. Two things were missing — an engine with a macro tree, and
`acmart.cls` — and each route solved at most one. `texlive-core` gave binaries with no macro tree;
`install-tl` would have given both but is a downloaded installer and the sandbox refused it,
correctly. Tectonic is a single binary that **fetches its own package bundle on demand**, so the
class arrives with the engine and neither half is a separate problem. The lesson is not about LaTeX:
**two blockers that are always reported together can hide that one tool closes both, and a fix
abandoned for the harder half is abandoned for the easier half too.**

Install (idempotent; `tmp/` is gitignored, so a fresh clone re-runs this):

```text
conda create -y -p tmp/tectonic -c conda-forge tectonic
bash report/build_pdf.sh
```

Cost of the measurement: 234 MB of toolchain, 34 MB of font/package cache, ~40 s per warm render.
**Measure, do not model.** A words-per-page figure is a model of the renderer and we now have the
renderer; the figures below stop being true the moment a float reflows. Cut until `BODY_PAGES`
reads 5.

**One caveat survives.** `pypdf`'s text extraction loses inter-word spaces in justified acmart text
(251 glued tokens across 22 pages, e.g. `coulddecidethequestionare...`), so every per-page **word**
count it prints **undercounts by about 16%** — calibrated against known source counts. Page
boundaries are exact; word counts from the PDF are ratios at best and never a budget.

### Superseded: the pre-render inference (kept because its arithmetic was checked and was close)

**Not blocked: how many words fit on an acmart page.** acmart's CTAN distribution ships
`samples/sigconf.pdf`, a real render of the real class at letter size, and `pdftotext` is available:

```text
sigconf.pdf  —  6 pages, 612x792 pts, 4,598 words total
  p1 (title block + abstract + body start)   423
  p2 (float-heavy)                           805
  p3 (dense body)                            863
  p4 (float-heavy)                           560
  p5 (dense body)                            981
  p6 (dense body)                            966
```

**Dense body text runs ~937 words/page; float-bearing pages 560–805; page 1 yields only ~423**
because the title block takes a third of it. So 5 pp. ≈ `423 + 4 pages at 560–937` ≈ **3,100–4,200
words**, against the ~1,050/page we had been assuming — **optimistic by 12–27%**.

This is a *calibration*, not a render: one six-page sample with a different float density from ours.
Quote it as an estimate and say so, every time. It is strictly better than the folklore figure it
replaces and strictly worse than building the PDF.

**The budget this implies** assumes 5 pages of body with references excluded and appendices
unlimited, which is what naming ASPLOS imports — `docs/proposal.pdf` says only *"Final report (ASPLOS
acmart, 5 pp.)"* and does not say what counts. **If that reading is wrong the plan changes**, because
on the strict reading nothing fits without deleting measured results.
