# NOMAD — Progress

**Updated:** 2026-12-16 01:10 · **Deadline:** 2026-12-18

## Latest: the paper undercounted its own worst negative, found at the last pass

The final sweep turned up a real defect in §5.4/§6 and a second one next to it. Both are fixed and
both are now pinned. **Neither was catchable by any guard we had**, which is the point.

- **"Two of the timed regions are slower than eager" was wrong: it is three.** `qkv` (0.8132--0.8542)
  and `attn` (0.5574--0.8012) are below 1.0 in all eight sessions, but so is **`norm`, at
  0.5029--0.6276, in all four sessions that compare it** --- roughly half the speed of eager, the
  largest per-region slowdown in the project. The sentence was true when written and went stale the
  moment commit `786f8e3` gave `norm` a torch baseline. It appeared in **four** places (the intro,
  §5.4, §6 Scope and Appendix A.11), all corrected.
- **The appendix already disclosed `norm`'s band; the body no longer mentioned it at all.** The
  6→5 page trim moved `norm`'s coverage detail into the appendix, so a reader of the body alone
  would have believed exactly two regions were slower. The paper argued elsewhere that a project
  claiming empirical admission is too weak "must be the last to paper over its own gaps" --- so the
  body now names the third region and its band.
- **The coverage sequence printed seven values for eight sessions.** The paper said
  `8, 8, 8, 10, 12, 12, 12`; the artifact says `8, 8, 8, 10, 12, 12, 12, 12`, and
  `check_numbers.py` *already held the correct eight-value list*. Fixed in all three places.
- **Why no guard caught either.** `check_numbers.py` compares artifacts to its own transcription and
  never parses the paper, so a prose count it does not register is invisible to it; the word "two"
  was registered nowhere. `trim_guard.py` only reports numbers that *leave* the paper, and `8`, `10`
  and `12` all remained. **A number guard cannot check a quantifier.**
- **The new check caught a false claim I introduced while fixing the true one.** Writing `norm` up as
  "the worst of the three" failed immediately: `max(norm) 0.6276 > min(attn) 0.5574`, so the bands
  **overlap** --- `attn`'s worst session is slower than `norm`'s best. `norm` is lowest at *both ends*
  of its band and is *not* uniformly worse. The checker now returns both halves so the weaker true
  claim cannot be rounded up into the stronger false one.
- Registered in `_block_g5`: the set of regions below 1.0, the set above, sign stability per region,
  and both halves of the `norm`/`attn` ordering. Gate: **168/168 both source modes**, body **5
  pages**, 28 total, 0 undefined refs, 0 unresolved cites, 0 overfull hboxes, ruff clean.
- Sessions `184010` and `185011` landed and **confirm the durable claim**: every region's sign is
  unmoved at both bindings. `norm` reads 0.4945 in `184010`, outside the published band --- which is
  why the paper states magnitudes as "the extent observed so far, not a property of the kernel".

## Latest: the final pass is done — a fresh clone reproduces all 8 claims, body holds at 5 pages

- **Fresh clone at `b17ad41`, nothing reused from this working tree: `8 passed, 0 failed`.**
  lint, 562 tests, all 168 numbers, E2 (full 13/13 caught vs tests-only 7/13), E3 byte-identical,
  the cost model's 7 rows, the whole block, and `qkv` (G3 admitted, `.cu` 6893 B, `.ptx` 23074 B,
  G4 `D-UNAVAILABLE`). An evaluator with the repo and nothing else gets what the paper claims.
- **One real regression from my own compression, found by reading the trimmed body rather than
  trusting the gates.** E1 read "spanning 0.8132--0.8542, and so does `attn`", which can be read as
  `attn` sharing that band — a claim we do not make. Now: "`attn` stays below 1.0 there in all eight
  too." **No gate could have caught this**: every number was still present and still correct, so
  `trim_guard.py` was green, `check_numbers.py` was green, and the sentence was false anyway.
- **That one-line correction pushed the body back to 6 pages**, with page 6 holding nothing but the
  17-word acks block. Reclaimed from related work and the conclusion — shorter phrasings only, no
  claim, number or citation dropped. **Body 5 pages, 28 total, 0 undefined refs, 0 unresolved
  cites, 0 overfull hboxes.**
- **Reflowing source lines does nothing.** Two rounds of rewrapping netted −7 characters and did not
  move the page count; only removing words did. Worth recording because the first instinct on a
  one-line overflow is to reflow.
- Gate at `1b4d3ff`: **168/168 numbers in both source modes**, `trim_guard.py` still reporting only
  the two justified removals, ruff clean on 288 files, **562 passed / 92 deselected**.

## Latest: the body is 5 pages, the proposal's limit, with every gate still green

- **6 pages → 5.** Body source 32,553 → ~27,000 characters, a **17% cut**. `BODY_PAGES 5`,
  28 pages total, **0 undefined refs, 0 unresolved cites, 0 overfull hboxes**, 168/168 numbers in
  both source modes, ruff clean, 562 tests passing.
- **The untrimmed report is backed up and committed** at `report/reference/` — source, rendered PDF,
  and a README saying how to rebuild it and how to diff any cut paragraph back.
- **Cuts were moves, not deletions.** Where a paragraph left the body it went into the appendix that
  already carried its experiment: the `graph.yaml` withdrawal, JAXBench's figures, Host B's session
  provenance, E1's coverage history and `D=256` detail, E4's re-run account, E2's per-gate
  attribution history, the retry-policy caveat, and the `m00` control's rationale.
- **`check_numbers.py` could not guard this and it is worth being exact why.** It verifies 168
  figures but *deliberately does not parse the paper*, so deleting a number from `main.tex` leaves it
  green. New `report/trim_guard.py` diffs every numeric literal in the paper instead; it was
  falsified first (removing `154.875` makes it exit 1 and name the line).
- **Exactly two numbers left the paper, both deliberate:** `1.11`, a rounding boundary in a sentence
  about digits rather than a measurement, and `9805`, replaced by the floor **"over 9,800"** because
  the real count drifted 9805 → 9839 within a day on our own test additions.
- **Twice the guard caught me cutting content I had claimed was elsewhere.** The E4 6-run re-run
  detail and the session id `071008` were removed with a forward reference to appendix text that did
  not yet exist. Both were written into the appendix before committing. A forward reference to
  content that is not there is worse than the cut itself.
- **Three contradictions and stale claims found while reading for the trim**, all fixed:
  **(i)** §4 said "one assertion was *inverted*" while the appendix said two — I had corrected the
  appendix earlier today and missed the body summary and its heading. **(ii)** §6's Soundness
  paragraph repeated the same "transcendental" narrowing of the opaque class that §3 had.
  **(iii)** §5.1 claimed its own sentence was "the one sentence in the paper the checker cannot pin",
  which stopped being true when the UNCHECKABLE count became guarded.

## Latest: the paper understated one of its own incompletenesses, and it is now pinned

Continuing the audit of the 21 numbers `check_numbers.py` declines to verify — the only place a
stale figure can hide under a green run. Two items cleared, one of them a real defect.

- **Neuron suite re-measured: 66 passed, 4 skipped — unchanged.** `main.tex:1018` is current. The 4
  skips are all `tests/nki/test_nki_device.py` wanting a `nki.runtime` binding this env lacks.
- **`nomad explain V-OOB` matches the paper verbatim.** The quoted clause "an absent diagnostic is
  not a proof of safety" is the tool's own sentence, word for word.
- **`V-EQUIV`'s three declared incompletenesses all match `equiv.py` — but §3 described a NARROWER
  skip class than the code has.** The paper said a product with more than one opaque
  *transcendental* factor is skipped; `Algebra.opaque_degree` counts every non-element atom, which
  is `exp`, `rsqrt`, a reciprocal by a non-constant **and** a `max`. Understating your own
  incompleteness is exactly the failure mode §4 is about, so this was fixed rather than argued.
- **The tool's own Skip message had the same flaw** — "multiplies two transcendental results", which
  is wrong for `recip*recip` or `max*max`. It now names all three kinds. Nothing asserted the old
  string, which is part of why it drifted.
- **The missing assertion.** `test_transcendentals_are_injective_and_opaque` pinned `opaque_degree`
  and left the *use* of it to a code comment. New test asserts the consequence: a `rsqrt*rsqrt`
  difference is **declined, with no diagnostic**, so a skip is never a pass. Suite 561 → **562**.
- **Converted from UNCHECKABLE to checked: 165 → 166.** New `_v_equiv_declared_incompleteness()`
  pins the structure a refactor could break silently — the non-element atom count, the `> 1`
  threshold, that the branch `raise`s `Skip`, that its message names all three kinds, and that the
  degree gate runs **before** `has_max` (which is why the message has to mention `max` at all).
- **One stale figure in the aid itself**, same class as the earlier 840-vs-887: it recorded
  `test_verifier_equiv.py` as "42 passing tests"; it is **53**. The paper quotes no number there.

### Then a second UNCHECKABLE entry turned out to be checkable all along

- **The derived G4 floor on silicon is now check #167.** Its evidence is a **committed** log
  (`gpu/out/20261215-031522-*/fused-difftest-evidence.log`) — as frozen as any CSV here. The script
  simply was not reading it. Parsed now: `atol_floor` 0.34662, `max_abs_err` 0.125, 3 elements
  missing the old 2e-2 at |ref| ≤ 0.282, rms|ref| 31.3, max|ref| 154.875, zero mismatches at the
  derived floor, and `atol_used == atol_floor` (the floor is *used*, not merely computed).
- **The ratio is pinned as its own entry**, because 0.125 being **0.36 of the bound** is what makes
  this an anti-fitting argument — a constant picked to go green sits just above 1.0 of it.
- **Deliberately still not pinned:** the CPU model's ~0.344 prediction in the same log. 12 draws at
  this shape span 0.3328–0.3640 (stdev 2.4%), so two figures 0.76% apart is a third of one stdev.
  The paper dropped that corroboration on purpose; the guard would have smuggled it back.
- **UNCHECKABLE 21 → 20, checks 166 → 167.** Nothing was lost retiring it: the scaling facts it
  carried (`norm_gemm_atol` takes inputs only, scales in `w` and `g`, invariant in `x`) are asserted
  in `tests/unit/test_fused_difftest.py:272-306`, and the "do not restore the CPU figure" warning
  now lives in the check's own docstring.
### The paper confessed a bug that was already fixed

The worst direction for a paper about honesty: §6 and the Limitations appendix both called the
`occupancy_hint: 774` defect **"a live bug in `cost/model.py`"**. It is not. A reader checking our
own confession would have found it false.

- **`nomad cost` on a fresh `trn2` workspace reports `occupancy_hint: null`.** Ran it to be sure.
  `_occupancy` returns `null` the moment `workers_per_unit_max` is absent, *before* any capacity
  ratio is formed — absence propagates instead of defaulting, which is the contract §7 rule.
- **Pinned by assertion already:** `test_cost_constructs.py:269-270` asserts `null` for both the
  portable and the fused `trn2` region, and its docstring describes the 774 in the past tense.
- **The footprint is still reported** (`tier_bytes = {sbuf: 37,888, psum: 16,384}`) — correctly,
  because a footprint *is* a footprint fact. Only the residency claim was fabricated.
- **A portable document is what surfaced the bug**, because `tier: scratch` resolves onto SBUF where
  the legacy `tier: shared` does not resolve at all. The portability the paper argues for is what
  exposed the defect — that is now in the appendix, because it is the better story.
- **We also overstated the blast radius, and that is in the paper too.** The old text told readers
  to discount *every* `trn2` cost-model figure. `occupancy_hint` has **no consumer anywhere in
  `src/`** — it is never passed to `constructs`, which computes the rollup — so no time estimate
  could have carried it. Confession right, prescribed remedy too broad.
- **No committed artifact was ever contaminated.** Every `774` under `experiments/` and `gpu/out/`
  is an incidental digit substring in a timing value; none is an occupancy field. Checked.
- **Now check #168**, so it cannot go stale again: the ratio still floors to 774, `trn2.yaml` still
  omits the term on purpose, the null guard still precedes the ratio, and `occupancy_hint` still has
  exactly one mention in `src/`. That last one fires if anyone wires occupancy into the estimate.
- **UNCHECKABLE 20 → 19, checks 167 → 168.**

### The artifact told an evaluator to run a script that is not in the repository

- **`ARTIFACT.md` pointed three times at `bash tmp/ci_gate.sh`, and `tmp/` is gitignored.** Same
  defect class as this morning's CI failure: a path that exists on every developer machine and on
  no clean checkout. An evaluator following the artifact instructions got "No such file".
- **Fixed by promoting it, not by deleting the reference.** New tracked `scripts/ci_gate.sh` drives
  CI's three commands through `uv run`, so it needs neither conda nor this node. Verified by
  running it in a clean clone with `tmp/` deleted: **exit 0**. The conda-pinned `tmp/ci_gate.sh`
  stays as our faster local path, now labelled as scratch that an outside reader is not sent to.
- **It had the same bug.** First draft did `mktemp -d "$ROOT/tmp/..."` *before* creating `tmp/` —
  the exact assumption I spent this morning fixing. Caught before commit; `mkdir -p` now precedes it.
- **Two stale figures in the artifact's expected-output transcript:** `499 passed` (now **562**) and
  `167 files already formatted` (now **265**). An evaluator comparing against a transcript 63 tests
  off would reasonably conclude the artifact does not reproduce.
- **I got the second one wrong first, and the correction is the point.** I wrote 241 with an
  explanation that untracked scratch inflates the count. Both were wrong: a genuinely fresh clone at
  `ba77b36` reports **265**, identical to the working tree, so ruff *does* honour `.gitignore`. The
  241 was simply an older commit — my "clean checkout" had silently failed to check out and was
  eight commits behind. **A measurement from a tree you did not verify the state of is not a
  measurement.** The figure now says which commit and which clone it came from.
- **Suite figures restamped** from `1fc79b3`/561 to `ba77b36`/562 in `main.tex` (both occurrences)
  and in the aid. They were stamped, so neither was ever false — a stamped number that moves is not
  a stale number, which is the whole reason for stamping.

- **And the audit found the hole it came through.** §4's sentence states *both* counts, and only the
  first was guarded — retiring an entry moves the two in **opposite directions at once**, so a
  silent miscount was one edit away. The exception count is now checked on the same footing, and
  falsified: claiming 21 against 20 fails with `DRIFT ... artifact says 20, paper says 21`.

## Latest: the tightest number in the paper was a coincidence, and it is withdrawn

- **`qkv` at `D=1024` was published as 0.8432–0.8465, "a 0.4% spread, the tightest reproducing
  speedup in this paper".** Sessions `144009` and `145006` broke it in **opposite directions within
  one day** — 0.8542 high, then 0.8132 low. True extent over seven sessions: **0.8132–0.8542, 5.0%**.
- **The quote was unsound when written, not merely overtaken.** `kernel_ms` spans 6.7% and
  `torch_ms` 6.6% across those sessions, correlated at **r = 0.86** because host load moves both.
  That correlation is the only reason the ratio is tighter than its parts — but a quotient of two
  quantities that each wander 6.6% is not a 0.4% quantity. Four significant figures off five draws
  was the tell, and it was available before the data arrived.
- **What survives is the sign:** `qkv` below 1.0 in 7 of 7, `attn` below 1.0 in 7 of 7. Fixed in
  `main.tex` (§5.4 + §A.1), `report/README.md`, `experiments/latency/block_latency.py`, and above.
- **Session `145006` holds the max `kernel_ms` for two of three `qkv` shapes** (1×64×64 at 2.03× its
  median, 128×1024×3072 at 1.10×) while the compute-bound 1000×1000×3000 is untouched at 1.01×. The
  excursion is **per session, not per row**, and it spares the compute-bound shape — independent
  support for quoting that row and nothing else. `1x64x64` now has a draw **below 1.0** (0.942), so
  even its sign has stopped reproducing; the paper already declined to quote it.
- **Curation is now frozen** at session **`20261215-150004`**, commit **`84fc530`**. The box emits ~1
  session/hour and each one costs a paper edit plus a rebuild; we are long past the n where another
  draw changes a conclusion. Later sessions accumulate in `gpu/out/` uncurated, cutoff stated in §5.2.
  Tables at the cutoff: `compile_sessions` 84/28, `qkv_g4_g5` 108/32, `block_g5` 96/8, `block_g4` 312/9.
- **The widened band then survived its first test.** Session `150004` landed *inside* 0.8132–0.8542
  and moved neither endpoint — the first evidence it is wide enough to be honest rather than the next
  band waiting to break. One confirming draw; we claim no more from it than that.
- **One session, three of this paper's broken pins.** `145006` holds the max `kernel_ms` at
  `1x64x64` *and* at `128x1024x3072`, set the `qkv` D=1024 floor of 0.8132, and produced the sub-1.0
  `1x64x64` draw. **The unit of correlated error is the session, not the row** — which is now the
  paper's stated reason for quoting `1000x1000x3000` and nothing else.

## §5.5 now has a mechanism, and it blames our diagnostics rather than the model

The paper said "the loop received the feedback and did not act on it". The artifacts say something
narrower and more useful. **The agent acts on feedback that names a location and cannot act on
feedback that does not.** All verified independently against the artifacts and source:

- **All 23 archived `D-MISMATCH` diagnostics carry `pointer: /body`** — the whole region body, every
  time — with a `where` naming an index in the *output tensor*, never a node in the document.
  `L-TEMPLATE` is the inverse: six words, but located at `/body/1/for/body/2/matmul/a`.
- **The agent acts on the located one: 11 of 12 final documents** reach the staged form
  `L-TEMPLATE` asks for (`a: A[kt]` + `stages: 2`, a two-line edit at one pointer). The twelfth
  reached it twice and then left it.
- **7 of 12 runs regress `D-MISMATCH` → `L-TEMPLATE`, and 6 of the 6** that survived to a fourth
  in-loop check regressed. Every run given enough steps to oscillate, oscillated.
- **The loop is memoryless by construction** — two messages per step (a fixed system line and one
  prompt), and the only diagnostic is `diagnostics/latest.json`, which every check overwrites. So
  nothing can tell the agent it already tried the other spelling.
- **We wrote per-code repair guidance and never showed it to the model.** `nomad explain` gives
  `V-EQUIV` ~20 lines naming the edit that closes the residual, and `D-MISMATCH` one sentence — and
  `src/nomad/agent/driver.py` never imports `explain` at all.
- **This is falsifiable and cheap to falsify:** give `D-MISMATCH` a pointer and the prediction is
  that the repair rate moves off zero. It gives the gate contrast a mechanism rather than only a
  p-value — not "the verifier catches more" but **"the verifier says where"**.

**Two corrections I made to the liaison's version of this**, both found by recomputing rather than
transcribing. Its draft said the gates-disabled arm "regresses in five of six"; it is **1 of 6** —
5 of 6 *terminate* at `D-MISMATCH`, which is a different statement. And its "54 in-loop checks" was
`steps_ledger`, not checks; **47** is right and is recomputable from the CSV. It owned both.

**The confound, stated in the paper rather than buried:** the `full` control arm shows 0 regressions
in 6 runs but also *admits* in 5 of 6, so no oscillation could have arisen there whatever its
pointers said. The arm differs in success, not only in pointer quality. Only the
within-`tests-only` comparison isolates the alternation. Also recorded: we retained **1 of 24**
`L-TEMPLATE` messages, so "the same template failure each time" is a hypothesis, not a demonstration.

**A trap worth remembering:** the post-run probe's length *varies* — 5 records for an admitted run
(the full ladder) against 3 for one that dies — so stripping a fixed `[:-3]` made the control arm
look like it regressed in all 6 runs. Splitting at the probe's re-entry into `parse` is correct.

## Audited the 21 numbers the checker deliberately does NOT check — found 4 stale figures

The checker verifies 165 numbers and prints 21 more it cannot. Those 21 are the only place in the
paper where a stale figure can sit under a green run, so I re-measured every one that is
mechanically checkable on this host.

**One paper claim was stale on all four of its figures** (`main.tex:1023`): "14 new test files land
5,820 inserted lines against 8 deleted, and two pre-existing files were extended". Actual, from
`git diff e8d9b5c..HEAD -- tests/`: **21 files, 9,805 insertions, 13 deletions, 4 extended.**

- **The attribution was wrong too, and in a more interesting way.** The paper said the deletions
  *are* the one inverted assertion. That was true at 8 and is false at 13: the inversion accounts
  for 5 lines (`test_harness_workspace.py`) and a **second** inversion of the same block-admission
  fact for 4 more (`test_agent_loop.py`), with the remaining 4 updating the default model id and the
  rewrite-sequence count. **A claim of the form "all of X is Y" has to be re-derived when X changes,
  not carried forward.** The paper now says *two* assertions were inverted and itemizes all 13.
- Kept and verified: "no check was removed to make a failing test pass" and **zero `xfail` anywhere
  in `tests/`** — checked, not asserted.

**A stale figure in the verification aid itself**: the UNCHECKABLE entry claimed the fused template
is "840 lines" and told a reader to run `wc -l`, which returns **887**. The paper quotes neither the
line count nor the footprint — only "37 unit tests", which is correct (37 passed). So the entry was
sending auditors to a false alarm about a number the paper never made. Corrected, with the paper
figure marked as the paper figure.

**Two that validated rather than failed**, both worth recording:

- `src/nomad` is **22,014** lines against the paper's "over 18,000" — *still true*, because it was
  deliberately written as "a bound rather than a digit". The durable-phrasing rule again: a new
  measurement could only confirm it.
- The paper's "27 diagnostic codes: P-\* 2, S-\* 10, V-\* 4, L-\* 7, D-\* 4" is correct. My first
  grep found only 26 and I nearly filed it — the regex required surrounding quotes and `P-UNKNOWN`
  is constructed differently. **My measurement was wrong, not the paper's.**

## The artifact reproduces: 8 passed, 0 failed, 0 skipped — and all three scripts work

Ran the artifact deliverable rather than inspecting it. `scripts/repro_cpu.sh` → **8/8 PASS, exit 0**
(lint, tests, numbers, e2, e3, cost, block, qkv). `hw_probe.sh` → rc=0 and independently confirms
the paper's host characterization (nvcc 13.2.86 with `torch cuda available=False`, 16 Neuron nodes
on `trn2.48xlarge`, device reachable only via `env.sh`, CUDA G4/G5 and the sanitizer arm both
correctly unavailable *with reasons*). `agent_dryrun.sh` → rc=0, renders the prompt without sending
it, and the real `nomad agent` exits 2 on the missing key — the no-spend guard holds.

**`repro_cpu.sh` is the one tool in this repo that already had the discipline the audits kept
looking for**: deliberately not `set -e` so one failing claim cannot hide the others, SKIP always
carries a reason and is never a pass, and it creates `tmp/` itself rather than assuming it.

Its qualifications are in the output, not hidden: the `tests-only` undecided rows need a GPU, G4
did not run here, "lowering is not correctness", and the `cost` claim differs from the committed
copy — which ARTIFACT.md §9 item 2 documents exactly (`symbolic` where the CSV says `unsupported`,
same `note` text). Verified the diff: one column value, identical reason string. Nothing to fix.

**Scope of the claim:** this is the CPU subset (24 mapped claims across E1–E4; 15 marked
reproducible on any host). The GPU-only rows need Hemank's box and the Trainium ones were verified
previously on silicon. "The artifact reproduces" means that, not a blanket claim.

## docs/refs survey: nothing clears the bar for code, three framing items landed

Surveyed all 43 indexed papers against what we already implement. **Category (a) code/design:
nothing clears the bar** — and the decisive argument is one I had already verified independently.
Putting repair text or cost-model hints into the prompt would change `driver.py`, whose SHA-256 is
stamped into every ablation row as `driver_sha256` precisely so runs cannot be pooled across prompt
versions; an edit forks the arm and makes admission counts, both token columns and both cost columns
un-poolable, with no budget to re-run. The paper also *already publishes* the omission as a finding.
Two other candidates (a `D-MISMATCH` pointer; a capability→instruction gate) were declined for
reasons already recorded — the second is already implemented as PTX tests asserting
`mma.sync.aligned` and `wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32` are really in the output.

**Category (b) framing — three landed, all zero artifact risk:**

1. **The missing counterposition, and it was a real gap.** "abstraction" occurs **twice** in the
   whole paper, both incidental, **zero times in §7** — so a paper whose thesis is a portable IR
   never answered *why have an IR at all when a model can emit the vendor artifact directly*. Added
   as a §7 paragraph plus the argument in §A `sec:sepfull`. The position states its own precondition
   — a layer may be retired once there is "an oracle that outlives it" — which is our thesis in the
   opposition's words, so we answer with measurements: `m12` is invisible to every execution-based
   gate on both hosts, `m13` is caught at one of three bound shapes, and **what the layer buys is
   that a rejection can say *where*** (`L-TEMPLATE` at `/body/1/for/body/2/matmul/a` against
   `D-MISMATCH` at `/body` in all 23 archived instances).
2. **The JAXBench comparison — which I published wrong and then corrected against the PDF.** I
   first wrote it as a *disagreement*, sourced from our own `index.md` annotation. Reading
   `docs/refs/pdfs/jaxbench.pdf` directly showed the framing was wrong: their failure analysis
   attributes the 5.8% → 37.3% lift to sharply reduced **API misuse**, which is *the same class*
   ours eliminated. So it is agreement on **mechanism** and divergence on **effect**, and the
   difference is which class binds — API misuse dominated their context-free failures (99.7%
   best-of-N, 93.8% iterative), whereas our residue is reasoning-only aborts. Their own figures then
   make our point better than the "disagreement" framing did: **API misuse persists at 59.8% of
   samples even with context.** Documentation fixes what it can see; a gate enforces.
   **Lesson, and it is the day's lesson again:** citing a competitor's number from our own secondary
   note, in a paper whose doctrine is that every number traces to an artifact, is the exact thing we
   criticize. All five external figures are now read from the primary source, and where its
   denominator is genuinely ambiguous (99.7% of *samples* is impossible at 5.8% correctness, so it
   must be of *failures*) the prose mirrors the source's own wording rather than resolving it.
3. Two free citations for arguments already made in full (`agentkernelarena` on witness adequacy,
   `gimlet-formal-verification` on soundness).

`refs.bib` went 22 → 26 entries against 43 indexed papers. Build: 0 undefined refs, 0 unresolved
cites, body still **6 pages**, total 28.

## Ran the README quickstart instead of just reading it — two of its lines were the same command

The proposal's deliverable is "Final report (ASPLOS acmart, 5 pp.) + **artifact README/scripts**". I
had confirmed the README *exists*; a grader will *run* it. So I ran every CPU-safe command in it
(`NOMAD_NO_DOTENV=1`, into `tmp/` rather than `results/` which holds real run trees).

**`--start` defaults to `unfused`, so these two lines were byte-identical:**

```text
nomad init qkv_proj results/runs/001                  # "default: blank kernel, agent authors it"
nomad init qkv_proj results/runs/002 --start unfused  # "scaffolded baseline"
```

Verified rather than inferred: `run.json` reads `start: unfused` for both, and the two
`qkv_proj.pkir.yaml` files `diff` clean. The blank start is `scratch` — 26 lines against unfused's
136 — and **it is what the paper's ablations use** (their `start` column reads `scratch`), so a
reader reproducing them from the README would have been on the wrong start state entirely.

- Fixed to `--start scratch` with the distinction spelled out.
- **The fix exposed a second problem**: with a genuinely blank kernel the next quickstart line exits
  1 with two `S-CAPABILITY` diagnostics. That is the gate stack working — there is no body to lower
  — but a reader going top-to-bottom reads a non-zero exit as a broken artifact. The line now says
  to expect it and why, and a `check 002` line was added that does admit.
- **Replayed the corrected sequence in order against expected exit codes: 8 of 8 match**, including
  the deliberate `rc=1`.
- `ARTIFACT.md` (the real reproduction entry point) has no `nomad init` lines at all — it drives the
  experiment scripts directly — so the defect was confined to the README quickstart.

## The harness itself is fail-closed — and that is now a paper claim with a guard

Swept `gpu/` and the `src/nomad/` report-writing path for the same pattern. The narrow question was
the one that matters: **can the harness write a report saying `admitted` when it did not decide?**
Everything downstream trusts that file — six probe-and-read loops read `verdict` and nothing else.

**For G0–G4 the answer is no, and not because we were careful.** There are exactly two report
producers and their *signatures* do the work:

- `_reject` takes its diagnostic list as a **required positional**.
- `_admit` **takes no diagnostics parameter at all.**

So an admission carrying diagnostics, or a rejection without them, is not a report the code declines
to write — it is one it **cannot express**. At G0–G3 each of the four admissions is the else-branch
of "this gate produced diagnostics" (verified at 695/736/774/825 → 706/746/785/841). G4 fails closed
in both directions: a host that cannot run the oracle is rejected *before* any comparison, and a
comparison that produced nothing is rejected *after* with `D-UNAVAILABLE` — a non-decision encoded
as a rejection whose code says so, distinct from `D-MISMATCH` so *unknown* cannot read as *wrong*.

**G5 is the exception and the paper now counts it rather than excusing it.** For non-CUDA backends
the timing gate admits having timed nothing, and a cost model that *raises* still admits.
`experiments/trn2_device/fallback/gates.json` exhibits it: `admitted` at `timing` with
`measured: False`, `source: cost-model`. An admission that measured nothing is the shape this paper
criticizes in other work, so the labels are load-bearing — and the checker pins them **as sets**
(`_trn2_g4`, `_trn2_g5`), which is the mechanism rather than luck: copying the fallback over the
on-silicon artifact flips `execution`→`cpu-simulator` and `measured`→`False` and fails two checks.

- New guard `_admission_path_is_fail_closed` (check #164, a **source** fact like the `driver.py`
  one). Pins both signatures, the 8 `_admit` call sites, `D-UNAVAILABLE`-inside-`_reject`, and the
  G5 exception. A refactor that made the bad report expressible now fails the checker.
- Written up in §3 as four sentences, with the full argument in Appendix~`sec:gatesfull` — the body
  is already over the page limit and the appendix is not, so the detail went where it is free.
  Body stays at 6 pages; total 27 → 28.

### Four findings in `gpu/`, one realised but already pinned

`run_gpu.sh:340` is the only stage not using the correct `stage()` helper: it records `ok`/`FAILED`
on **file existence** rather than exit code, and `run_study.py` returns exit 1 for *four different
things* — one of which (`admitted`) is the headline result and three of which mean nothing was
judged. **Realised: 37 of 429 stage rows across 40 sessions read `status: ok` with a nonzero exit.**
Three sessions carry a genuine non-decision while `REPORT.md` says `ok`. Already published, though:
it is the `m09` case that check #50 pins (`'m09 before is a harness error': True`, 3 earlier
sweeps), and it does **not** reach `experiments/` — the curated `on-gpu/mutants.csv` is
byte-identical to a post-fix session with 0 `harness_error` rows. Left as a documented finding.

Also latent, not fired, each verified rather than assumed: an awk `END` that prints only the full
arm if the `tests-only` row is absent (three lines under a comment warning that "a note that prints
only the arm that did well is advocacy"); `_gates.py:124` reading a stale `admitted` inside the
loop's *break* condition, which would overstate `deepest_admitted` — the field the box quotes in
prose; and a captured corruption reason that the next function drops.

## Audited all 19 experiment runners for "absence scored as a result": 8 hits, 3 fixed

After finding that bug twice in two days, swept all of `experiments/**/*.py` (19 files, 6904 lines)
for the one pattern. **8 hits. Every committed artifact is clean — 0 contaminated rows anywhere**,
verified per hit rather than assumed.

**Why clean is weaker reassurance than it sounds:** every committed artifact was produced in a
single pass over a workspace the same run had just created, which is exactly the condition under
which existence and freshness coincide. The guards are *untested*, not validated. They start failing
the moment anyone re-gates an archive — which we did twice this week, and both times it produced a
false admission. **Four of the eight are re-gating paths.**

Fixed the three that reach published numbers through a live path:

1. **`latency/block_g4.py:311`** — printed `"# no diagnostics: every region passed this gate"` when
   *no report was written*, because `data == {}` covers both cases. The most dangerous instance in
   the repo: **this tool's stdout is prose**, transcribed by the GPU box into `gpu/TASKS.md` and
   `REPORT.md` — the one route into the paper with no checker on it. Now prints `NO REPORT WRITTEN
   (exit N): this gate did not decide anything. Do not transcribe this as a pass.`
2. **`bug_injection/run_study.py:153`** — existence-not-freshness, and live rather than theoretical
   here: each mutant is probed **twice in one `run_dir`**, and reaching the second probe *requires*
   the baseline to have exited 0, so the report on disk is an **admitted** one. A mutant probe that
   wrote nothing read as `verdict: admitted, codes: ()` — filed as "mutant not caught", which
   understates the catch rate under `gates: full` and inflates the admitted count under
   `tests-only`, the abstract's claim. Now unlinks before probing. Reaches Tab.2, Tab.3, §5.2.
3. **`trn2_device/run_device_gates.py:148`** — with no report the row still asserted `"gate": gate`
   and `codes: []` (an admission signature) with **no field anywhere able to say "did not run"**.
   Same defect as `crosscheck.py`'s, different file. Added a `ran` column and an unlink. Reaches
   §5.3 and the abstract's 88.56 GFLOP/s. No guard or consumer reads `gates.json`, so nothing
   published moves.

**Not fixed, deliberately** — ranks 4–8: `block_g4_rows.py:72` (absent `ok` → `"mismatch"`, the value
check #151 pins at 0; cannot fire because `ShapeResult` is a frozen dataclass that always carries
`ok` — protection by an unrelated class, not by the guard), `run_ablation.py:102` (discards exit 2 as
`harness-error` although it writes a full report — the opposite of what its two siblings concluded;
but this pipeline already carries a `ladder_status` column, so "did not run" *is* representable),
and three `pragma: no cover` paths. Left alone because they cannot currently produce a wrong number
and the artifacts are verified consistent.

**Not done: the refactor.** Six runners implement the same probe-and-read loop six ways, disagreeing
about exit 2 (two treat it as a measurement, one as a harness error), about freshness (one mtime,
two unlink, four existence), and about whether "did not run" is representable at all (two have a
field, four do not). One shared helper would close all eight — and six copies is why fixing it twice
did not fix it. **Deliberately deferred: it touches every runner that produced a committed artifact,
and 2.5 days out that risk outweighs eight latent bugs that no artifact exhibits.**

The one-line test for the next reviewer: **can this return value express "I don't know"?**
Every hit is a verdict-shaped value with no field in which "no verdict" can be said; every artifact
that survived the audit has such a field (`ladder_status`, `status: skipped`, `status:
not-applicable`, `measured` beside `source` and `reason`).

## CI has been RED on every commit for days — one test, and it was never about the changes

Checked CI status instead of assuming, and found `conclusion: failure` on **every** recent commit —
mine *and* the collaborator's pure-data GPU-session pushes. That pattern was the clue: a commit that
touches nothing but CSVs cannot break code.

**One test**: `test_portability_overhang.py::test_a_compound_extent_is_declined_here...` calls
`tempfile.mkdtemp(dir=ROOT / "tmp")`. **`tmp/` is gitignored, so a fresh checkout does not have it**
and `mkdtemp` raises `FileNotFoundError`. It passes on any machine where the directory happens to
exist — which is every machine we actually work on — and fails on every CI runner. 550 passed,
1 failed, in all of them.

- Fixed by creating the directory (`mkdir(parents=True, exist_ok=True)`) rather than switching to
  pytest's `tmp_path`, so repo scratch stays in the repo as the rest of the tooling expects
  (`report/build_pdf.sh` does the same with `mkdir -p`).
- **Verified against a real fresh checkout, not by reasoning**: cloned the repo to `tmp/freshclone`
  (no `tmp/`, exactly CI's state), reproduced the identical `FileNotFoundError`, copied the fixed
  file in, and the test passed. Before and after on the same clone.
- **Known, not fixed:** five experiment runners do `env.setdefault("TMPDIR", str(REPO_ROOT / "tmp"))`
  without creating it (`run_device_gates.py:121`, `run_study.py:156`, `retarget.py:135`,
  `run_ablation.py:85`, `agent_ablation.py:370`). Same defect, but it cannot fire today — they never
  run in CI and `tmp/` exists on both working machines. Left alone deliberately: they are
  GPU/model-bound, so a change there could not be verified end-to-end before the deadline.

## T10 re-gated: 12 of 12 rejected at G1, and two tools that read absence as a result

Re-gated T10's 12 final documents through the full static stack (token-free, $0). **Unanimous: all
12 admitted at G0 and rejected at G1 with exactly 5 `S-CAPABILITY` each, 60 total, no other code.**
Every one is a malformed synchronization slot — a flat identifier where the contract is
`<buffer>.<full|free>` — in four spellings: `A_free` ×8, `free_a` ×2, `A` ×1, `free` ×1.

- **The defect class is not new.** §5.5 already reports it: 15 of 33 `tests-only` documents rejected
  at G1, 12 of them malformed slots. What is new is the **rate (12 of 12, not 15 of 33)**, that it is
  the **same defect in every run and seed of both arms**, and that this is the population with a real
  difftest in the loop. So the contrast lands on one set of documents: **59 `D-MISMATCH` repaired it
  zero times; G1 names it in five.** T10 has its own `driver_sha256`, so it is never pooled with 33.
- **This narrows the §5.5 pointer mechanism I published earlier today.** The oscillation is real but
  it is over a *symptom*: an unchecked malformed slot reaches hardware as a race, which presents as
  `worst |err| inf`. The located diagnostic for the *cause* existed all along, with repair text
  written (`V-RACE`'s `explain`), and the arm was configured not to emit it. The paper now declines
  to claim a `D-MISMATCH` pointer is what this population needed.
- Artifact `experiments/ablation/ablation_t10_crosscheck.csv` + provenance JSON. Guard
  `_ablation_t10_crosscheck` pins counts, unanimity and the exact code multiset.

### Two tooling bugs found doing it, both "absence read as a result"

1. **`crosscheck.py` manufactured an admission from three errors.** `delta_of` branched on an empty
   rejecting-gate, which means *either* "nothing rejected it" *or* "no gate ran". On a ladder reading
   `G0=harness_error;G1=harness_error;G2=harness_error` it printed **"the full stack also admits it
   through G2"**. Now returns "no verdict: the cross-check ladder did not run".
2. **`agent_ablation.py:484` tested file existence where it needed freshness.** A workspace that had
   reached difftest already carries `diagnostics/latest.json`, so a probe that *died* was scored from
   the stale report — producing rows asserting the impossible, e.g. `rejected at G0 … D-MISMATCH`.
   `run_gate` now deletes the report before probing.
   **Blast radius checked: the committed `ablation_crosscheck.csv` is clean** — 0 of 96 rows carry
   `harness_error` or `unknown`, so all 21 "admits through G2" rows came from ladders that ran.
   Checks #125–#129 and the paper are unaffected.

### A third thing worth knowing: archived sessions are un-regatable after 2 hours

`harness/check.py:630` measures the wall-clock budget from workspace **creation**, so any session
older than its `wall_clock_min` (120 min) refuses every probe. An earlier attempt got verdicts for
3 of 6 runs and read that as a property of the documents — **it was the clock.** Reproducing the
12-of-12 needs copies with `created`/`checks_used` reset; both gate *whether* a check runs, not what
it decides, and `document_changed` is `yes` on all 12, so the agent's own documents were judged. This
is recorded in the provenance JSON, because without it a re-run silently yields 12 harness errors.

- `src/nomad/difftest/harness.py` docstring corrected. It claimed "a failure names the worst element,
  so the agent gets a located diagnostic" — true of the **tensor**, false of the **document**, which
  is what the agent edits. That sentence is probably why nobody checked for the whole project.

## The dual-source check was inert for 5 of 14 tables — now it actually compares

`check_numbers.py --source results` cross-checks the paper against the raw runner output instead of
the curated copy. It had never worked: it aborted with `FileNotFoundError` on 5 tables. Root cause
is that **curation renames two of them** — the runner writes one `ablation.csv` per output
directory, so `results/ablation-gen2b/ablation.csv` becomes `experiments/ablation/ablation_gen2b.csv`.

- **The quiet half was the bad half.** The crash was visible. But `_divergence()` — the function
  that reports curated-vs-raw disagreement — looks only at the *same* relative path, so for those
  two renamed tables it found no file, hit its `continue`, and **reported no disagreement for a pair
  it had never compared**. A comparison that cannot fail reads as a passing one.
- Fixed with `_RESULTS_PATH_MAP` (the 2 renamed) and `_NO_RESULTS_COUNTERPART` (the 3 with
  genuinely one copy on this host: `m12_cross_device` measured directly on trn2, `ablation_block`
  with no run dir here, `ablation_t10` run on the GPU box which writes `gpu/out/`, not `results/`).
- **Both modes now green at 162/162**, and the renamed pairs turn out **byte-identical** to their
  curated copies — which is now a verified fact rather than an assumption.
- `--source results` now prints what it did *not* check: "11 of 14 curated tables have a raw
  counterpart on this host… a green run in this mode does NOT mean every number was checked twice."
  A fallback nobody can see is how a one-copy table gets mistaken for a twice-checked one.
- Falsifiability-tested read-only (`tmp/negtest_source.py`, 8/8): pointing the map at a file that
  differs **does** produce a divergence, so the empty baseline is real agreement, not dead code.

## Fourth magnitude band widened by an arriving session — and the freeze does not cover it

Session `154008` pushed the `compile`-vs-eager GEMM ratio to **0.3156**, below the published
0.4107 floor, and the geomean to 0.5017 below 0.5354. Cause, again, is one side of the ratio: that
session's **`compile_ms` ran 1.54× its 32-session median** (0.167072 ms, the highest of all 32 and
well clear of the next at 0.114688) while `eager_ms` rose only 10%. Widened to 0.3156–0.5013
(spread 22% → **59%**) and the geomean to 0.5017–0.6365; paper now says 2.0–3.2× slower.

- **The quantifier is untouched** — compile is still slower than eager at every binding in every
  session, since 0.3156 is far below 1.0. That is the fourth band to widen with its quantifier
  intact, after `qkv` at D=1024 (0.4% → 5.0%) and `norm` at D=256 (0.1% → 9.9%). The paper now
  takes **the pattern** as the finding rather than any one instance: on this host a ratio's *sign*
  reproduces and its *magnitude* is a property of the sampling.
- **Widening here is correct, not a concession.** This guard tests *containment*, and
  `check_numbers.py:189-201` already argues the case: a band too wide is conservative and still
  true, one too narrow is false. The error mode was the `qkv` 0.4% band, which asserted an
  *attained* spread in prose.
- **Important: the curation freeze does NOT cover this.** Four pin families glob `gpu/out/` directly
  rather than reading the curated tables, so they keep seeing new sessions. They are safely shaped
  (containment and quantifiers, so they widen rather than break silently) but they still fire and
  still cost a constant plus prose per widening. The paper's hedge for this was already in place
  before the freeze — "the sweep is still running, so read the quantifier rather than a tally".

## A guard that looked structural was three fitted constants

- **`_gpu_parity_structure` hardcoded 0.0470 / 0.0485 / 0.0500 ms**, fitted to an observed gap, and
  the paper leaned on it for "perfect sign separation". The thresholds were **eroding**: the
  `kernel_ms` gap they sat in fell 2.661 → 1.688 µs, and the docstring's "1.3% wide" rest-band was
  by then 3.4%. The forbidden window was 43% of the observed range with 0.45 µs of margin — one draw
  inside would have falsified "bimodal" *and* "perfect separation" at once.
- **Fixed by deriving both splits from the data.** `torch_ms` is genuinely bimodal (widest gap 2.645
  µs against a next-widest of 0.135, ~19×) so it splits at its widest gap; `kernel_ms` is a *tail*
  (1.688 vs 1.251, only 1.35×) so a split there is arbitrary and the claim is checked as a **rank
  coincidence** instead — are the *k* highest `kernel_ms` draws exactly the *k* lowest speedups.
  Bimodality is now pinned as a **floor** (dominance ≥ 5×), so the check fires while the gap narrows
  rather than at the cliff.
- **Retiring the threshold found a stronger claim:** *k* = **4**, where the fitted 0.0500 ms cutoff
  could only see 3.
- **The durability rule, for future pins:** a pin is durable when a new observation can only
  *confirm* it (a sign, quantifier, floor, containment window, structural invariant, or count) and
  fragile when a new observation can *move* it (a min, max, full-precision median, or a threshold
  fitted to an observed gap).

## Also landed

- **T10 is curated and guarded.** `experiments/ablation/ablation_t10.csv`, 12 rows, as a *separate
  file* (pooling it into `ablation.csv` is forbidden by the differing `driver_sha256`). The new
  `_ablation_t10` guard verifies **mechanically across 13 columns that `max_retries` is the only
  thing that varies** — the control-design claim is now checked, not asserted — and pins survival
  1/6 vs 4/6 alongside 0/12 repairs in one dict so neither half can be quoted without the other.
- **Three stale prose passages fixed** that no guard covered: §A.1 still said "`norm` has never been
  *compared* in any session" (it is, in 4 of 8, with 16 rows not 8); the parity paragraph was two
  generations stale; and §5.4 said `1x64x64` spans "1.36–2.08×" while §A.8 said 0.942–4.324.
- **`norm`'s volatility is the baseline's, not ours:** at D=1024 our kernel spans **2.2%** and
  `torch_ms` spans **27.3%**. The four speedups disagree mostly because the reference moves.

**Known, pre-existing, not a regression:** `check_numbers.py --source results` exits 1 with three
`FileNotFoundError`s — `ablation_block.csv`, `m12_cross_device.csv` and now `ablation_t10.csv` are
box-sourced and have no `results/` counterpart, so their guards cannot run in that mode. The first
two were already failing before this work; the third joins the same pattern. The default
`--source experiments` mode is what CI and the paper use and it is green at 161/161. The clean fix
is a `_NO_RESULTS_COUNTERPART` set whose guards always read the curated copy; deferred as scope.

## Paper renders clean for the first time: 0 overfull hboxes

- **26pp, 0 undefined refs, 0 unresolved cites, and 0 overfull hboxes at every severity.** The two
  survivors were a too-wide `tabular` (fixed with `\footnotesize`) and one unbreakable `gpu/out/...`
  path (split into per-segment `\code{}` groups).
- **That exposed a latent bug in `report/build_pdf.sh`.** Under `set -euo pipefail` its box-reporting
  `grep`s exit 1 when they match nothing, so a *clean* render aborted the script: RC=1, nothing on
  stderr, for a document with nothing wrong with it. A reporting path that only works while defects
  exist turns "the paper is clean" into "the build is broken". Fixed with `|| true` on both.
- **`BODY_PAGES` is 6 against the 5pp limit** — known, and deferred per your "add everything for
  now, I'll trim it down later".
**Tests:** 561 passed, 0 failed, 92 deselected at last green. Started at 73; the original 73 still
pass unmodified. `bash tmp/ci_gate.sh` is the gate (ruff check + ruff format + pytest, exactly what
CI runs). **`report/check_numbers.py` exiting 0 does NOT mean the paper is right** — it verifies the
artifacts against a hand-maintained transcription of the paper's claims and deliberately never reads
`main.tex`, so prose can be stale under a green guard. See the transcription rule below.
**If you pull and it is red, read the clock before you read the failure** — two tracks are
usually mid-write, and any red older than a couple of minutes is stale. Reds are pushed deliberately
rather than held, so nobody blocks on someone else's half-landed file; the owning track fixes
forward and the commit message says whose it is.

## ⚠️ torch now runs on Trainium, and it beats our kernel by 69× and 401×

**Done (316f88c).** `torch 2.13.0+cpu` + `torch-neuronx 2.13.3.0.1907` on the native `neuron`
device. Sec.5.3's `speedup: null` finally has a baseline to divide by. Measured `x @ w.t()` in f16,
20 iterations after 5 warmups, syncing every iteration:

```text
binding            NOMAD (device,ms)   eager (host,ms)   compile (host,ms)   eager/compile
128x1024x3072      9.0936              0.1313            0.1604              0.819
1000x1000x3000     73.2606             0.1827            0.2084              0.877
1x64x64            0.0243              0.1110            0.1443              0.769
```

- **We lose by 69× and 401× on the two real GEMMs.** The timing bias runs *in our favour* (ours is
  device-only, theirs includes host dispatch) and the gap survives it, so the bias cannot have
  produced it. The 1×64×64 "4.56× win" is pure bias and we do not claim it.
- **torch eager hits 32.85 TFLOP/s = 20.9% of the two-core 157.28 TFLOP/s; we hit 0.113% of one
  core.** So this is not overhead on both sides — torch is doing real arithmetic. *(Was "41.8% of
  78.64": that divided a two-core measurement by the per-core peak. The vendor figure is BF16 and
  per core.)*
- **`torch.compile` is slower than eager at all three bindings** (1.22×, 1.14×, 1.30×) — but the
  cross-vendor reading is **withdrawn**: measured on device, eager is 0.0805 ms and compile 0.0796
  ms, so the 1.18× is dynamo *host* overhead, not a compiler result.
- **Withdrawn:** Sec.5.3 said `speedup` was null because "`torch-neuronx` is not installed". It is
  installed. The real reason is the device-vs-host measurement asymmetry.
- **Profiling is done and the answer is the DMA instruction count, not arithmetic.** Delete every
  `nc_matmul` and keep the 6144 transposing DMAs: 9.0753 ms, **99.81% of baseline**. Hoist the DMAs
  out and keep 3072 matmuls: 0.2943 ms, 3.24%. Bandwidth is 2.77 GB/s against 716 GB/s HBM; it is
  one NEFF for the whole problem, σ=0.013%; the `tile.k + 8` stride hypothesis is **disproved** (all
  three variants lower to byte-identical NKI, same sha256). PE occupancy is a minority cause and
  bounds the loss at ~9.6× against a measured 46×.
- **A tile sweep on silicon fixes most of it: 46.1× and 39.4× faster** at `128×512×128` vs the
  shipped `64×64×32`, same region, same PKIR, through the real gate stack. Cost per trip is constant
  to within 10% (2.668–2.935 µs) across six arms spanning a 125× range in trip count, then rises
  above `n=512`. **G4 passes at all 12 arms with `max_abs_err` identical at every tile** — which is
  what makes it a PKIR result and not a rewrite. Artifact: `experiments/trn2_device/tile_schedule.csv`.
- Why that torch build and not the vendor's own pin: runtime lib 2.34.10 lacks a symbol the 2.36
  build needs; the fallback wants glibc 2.43 and we have 2.39. See `docs/trainium-torch-baseline.md`.

## ⚠️ The inherited sm86 tile costs ~46× on Trainium — one line of PKIR

**Device-measured, by three independent runs agreeing to 3 s.f.** `examples/qkv_proj_trn2.pkir.yaml`
ships `tile: {m: 64, n: 64, k: 32}`, which its own header says was "inherited unchanged from the
sm86 document". At the trn2 hardware maximum `{m: 128, n: 512, k: 128}`:

```text
tile           128x1024x3072        1000x1000x3000       us/trip
               trips       ms       trips        ms
64,64,32        3072    8.1963      24064    66.7960     2.67-2.78
128,128,32       768    2.0675       6144    17.8848     2.69-2.91
128,128,128      192    0.5289       1536     4.5076     2.76-2.94
128,512,128       48    0.1777        384     1.6970     3.70-4.42
                                            speedup 46.1x / 39.4x
```

- **Mechanism is DMA instruction count, not PE occupancy.** Trips =
  `ceil(M/m)*ceil(N/n)*ceil(K/k)`. Cost per trip is constant to within **10%** (2.668-2.935 us)
  across the six arms with n<=512, spanning a **125x** range in trip count and 16x in arithmetic
  per trip. Deleting every `nc_matmul` leaves 99.8% of the time; bandwidth is 2.77 GB/s of 716.
  Occupancy alone bounds the loss at ~9.6x, so geometry is a minority of the 46x.
- **G4 is byte-identical at both tiles** (`max_abs_err` 0.0625 / 0.0625 / 0.000244), G0–G5 clean on
  silicon. `max_abs_err != 0.0` is the proof it was the device: the simulator returns exactly 0.0.
- **Quote 46×, not 51×.** A fresh same-session baseline is 8.196 ms where the committed artifact says
  9.0936 ms, so dividing by the committed row inflates the win by ~11%.
- Takes the headline shape from **69× slower than torch eager to 1.35×**. Shape 2: 401× → 9.3×.
- Being landed as an ADDITIONAL artifact (`tile_schedule.csv`), not as an overwrite of
  `g5_timing.csv` — deleting the slow measurement would delete the finding.

## ✅ The agent loop is genuinely multi-turn (asked and verified)

`driver.py:500` loops `for step in range(1, max_steps + 1)` and re-renders the prompt each step with
`diagnostics/latest.json` appended, under "Gates stop at the FIRST failure, so if diagnostics are
present, fix the first one." Across 116 committed runs: `steps_used` 1→61, 2→18, 3→16, 4→9, 5→3,
6→2, 7→1, 8→5, 13→1. **55 of 116 took 2+ steps; deepest 13.** Caveat: the loop *iterates* but does
not *repair* — T10 closed at **0 repairs in 12 runs** with the retry policy live.

## ⚠️ Four things I asserted too strongly, now corrected

All four were in our favour, which is the pattern worth noting.

1. **"the bias can only have shrunk the ratio"** — false. Two asymmetries, opposite directions: torch
   got 2 NeuronCores (host is `logical-neuroncore-config: 2`), our kernel is pinned to 1 because
   `neuronx-cc` targets LNC 1 and a LNC-2 runtime cannot load its NEFF. Matched: **68× and 362×**.
2. **"41.8% of peak"** — divided a 2-core measurement by a per-core peak. It is **20.9%**.
3. **The `torch.compile` cross-vendor claim** — withdrawn. On device eager is 0.0805 ms and compile
   0.0796 ms; the 1.18× is `dynamo` host overhead, not generated code.
4. **"399 of the 505 curated rows name their session"** — actually 453 of 559, and **no guard read
   it**, so it drifted invisibly. Now guarded and negative-tested.

## ✅ `norm` has a baseline for the first time

Commit `786f8e3` gave the `norm` region a latency baseline and session `133005` is the first to carry
it, so coverage is now **8, 8, 8, 10, 12** and all 12 rows count once. §A.1 predicted this in
writing. It does not flatter us: `norm` at D=1024 is **0.5395×** — 1.85× slower than torch, the
lowest per-region figure in `block_g5.csv`.

## My own three failed verification attempts, recorded because the failure mode is the point

Trying to confirm the tile result I produced three wrong answers before a right one: (1) `nomad init
--device trn2` scaffolds the *sm86* document, which G1 rejects — both arms died at `static`;
(2) a copied workspace carried an expired budget clock, so `check` never ran and printed the **stale**
archived report — both arms identical to 16 digits of std, which is the tell; (3) `.conda/nomad-nki`
has no `nrtpy` and the system `libnrt` 2.34.10.0 rejects this compiler's NEFF, so G5 fell back to the
**cost model** while still exiting 0 and printing "admitted at timing". `env.sh` exists for exactly
this. A gate that exits 0 is not evidence that it measured anything.

## ⚠️ Corrected same day: the 58% spread was a loaded host, not a trend

I widened `M1-K64-N64` to 0.3469–0.5495 (session floor 17→25) and wrote that the series had
*predicted* its own widening. **That was an overstatement in our favour and is withdrawn.** Session
133005 ran eager at 1.98× its cross-sweep median and compile at only 1.40×, so the ratio rose
because the *baseline* degraded, not because compile improved; both GEMM bindings in that session
are normal. The range still gets published (containment is what we test) but Sec.5.4 now attributes
the step instead of counting it as evidence. Caught by the GPU liaison, verified independently here.

## ⚠️ The headline speedup is being restated: 11 draws → 32, and the published interval was wrong

**`qkv_g4_g5.csv` carried 33 rows from 7 sessions. Every session since also produced a `qkv_proj` G5
row; all 28 give 96 rows, 32 draws per shape.** Verified independently, exact:

```text
shape            published (11 draws, 7 sess)   all 28 sessions (32 draws)
128x1024x3072    0.9092 - 1.0352                0.9026 - 1.0368   spread 14.87%
1000x1000x3000   1.1010 - 1.1087  med 1.1035    1.0956 - 1.1268   med 1.1090, spread 2.85%
1x64x64          1.6461 - 2.0504                1.3557 - 2.0771   spread 53.22%
```

**At the headline shape, 18 of 32 draws fall outside the published `1.101–1.109`** — two below,
sixteen above, max 1.1268. **That interval is not the range; it is the range of the first seven
sessions, and the majority of our own evidence sits outside it.** We invite reviewers to regenerate
the table from the artifact, so this is a correctness defect, not a precision preference.

**The honest version is the stronger one.** Every one of 32 draws, from 28 sessions at 28 different
commits spanning the whole day, is above 1.09 — and above 1.00. A median of **1.109 over 32 draws**
beats 1.104 over 11, even at a 2.85% band instead of 0.69%, because **an invariant surviving many
states of the tree is evidence about the quantity, whereas a tight band inside one cluster of
week-old commits is partly evidence about the cluster.** G4 gains outright with nothing withdrawn:
all 96 rows `g4_ok`, `mismatched: 0`, and `max_abs_err` takes **one distinct value per shape across
all 28 sessions** — determinism goes 7 → 28 at an unchanged number.

**The "28 sessions at 28 different commits" above is CORRECT, and the hour I spent "correcting" it
to 24 is the most useful mistake of the day.** Asked which sessions record a commit, I searched the
curated tables' column names for `git`/`head`, found it only in `compile_sessions.csv` (24
sessions), and concluded five sessions were unplaceable. **The other four record theirs in
`qkv_g4_g5.csv` under a column called `commit` — which contains neither `git` nor `head`, so my
instrument could not see it.** I then edited `main.tex` to say "24 of 29", which *contradicted a
correct sentence nine hundred lines earlier in the same paper* (§5.2 already said "28 of the 29 …
the exception is `041620`"), and pushed it. Reverted in the next commit.

**Three lessons, and the third is the one that nearly cost us.**
1. **A fact stored under two different names defeats a search keyed to one spelling, and the subset
   it returns reads exactly like a complete answer.** This is the same failure as grepping for `head`
   and matching `n_heads` — wrong in both directions at once, from one habit.
2. **GPU-LIAISON independently "confirmed" my 24 using the same incomplete instrument, and I took
   two agreeing answers as corroboration.** It used the `commit` column elsewhere in the same report
   to verify a different claim, so the evidence against its own verdict was inside its own report.
   *Restatements of one method are a tally, not corroboration* — we had that rule; I applied it to
   sources and not to instruments.
3. **The paper disagreeing with me was the loudest signal available and I overrode it.** When an
   edit makes one part of a document contradict another, the burden is on the edit. I had already
   read the correct sentence — it was in the grep output I used to find the passage.

The real finding survives and is now in the paper, stronger than either version: **two independently
curated tables record provenance under different names and agree on all 24 sessions they share — 0
disagreements** — which makes the 28 a cross-check rather than a larger tally. The directory-level
`env.json` still does not contribute: all three carry one identical `git_head` and it dates the
curation, not any run. Guarded by `_on_gpu_provenance_coverage`, which now reports **which tables
carry provenance under which exact column name**, so a third spelling shows up as a changed list
rather than as silence.

**The headline moves upward, and "unchanged at 1.10×" was wrong.** Median 1.1035 → 1.1090 crosses
the two-decimal boundary: 1.1090 is **1.11**, so `1.10×` understated our own result at the precision
we stated it to. It is published as **`1.109` with its draw count** rather than 1.11×, because the
1.10/1.11 boundary is a rounding artifact that would flip again at the next sweep and three
significant figures with *n* attached cannot.

**Pinned by quantifier, not extremally — this is the part that stops it recurring.** This table keeps
accumulating sessions and its spread has widened at every refresh, so an extremal pin schedules the
same incident for tomorrow. Pinned: all draws above 1.09, all above 1.00, median 1.109 at n=32, one
distinct `max_abs_err` per shape. The observed range lives in prose with its *n* and is not pinned.
**Three tables, three pin shapes, matched to whether the data is still arriving** — `compile_sessions`
quantifier, `qkv_g4_g5` quantifier, `attn` extremal (settled at four observations, where quoting a
proper subset was the error being prevented). **Quantifier pins make a table safe to refresh;
extremal pins make it safe to quote.**

Also corrected: *"both timers are stable to under 2%"* is **false** — over 32 draws `kernel_ms` spans
**2.86%** and `torch_ms` **1.73%**. "Both" is what made the claim checkable and wrong; the kernel
timer is the looser one and gets named.

## ✅ The whole attention block is numerically correct on real silicon — 12 of 12

**Measured 2026-12-15, `gpu/out/20261215-062004-DESKTOP-B4P9GC3`, `atol = rtol = 2e-2`, oracle
`{"backend": "cuda", "execution": "device", "simulated": false}`.** Six regions × two shape bindings,
each binding served by its own pinned document. **Every row passes with zero mismatched elements.**
This supersedes every earlier "5 of 6", "the `attn` region is wrong", and "the block lowers but is
unproven" line in this file.

| region | binding 1 (`D=1024, H=16, S=77`) | binding 2 (`D=256, H=8, S=8`) |
|---|---|---|
| `norm` | ✅ 0 of 157,696 · max 0.0039 | ✅ 0 of 2,048 · **max 0.0, exact** |
| `qkv` | ✅ 0 of 473,088 · max 0.0625 | ✅ 0 of 6,144 · max 0.0078 |
| `split` | ✅ 0 of 473,088 · **max 0.0, exact** | ✅ 0 of 6,144 · **max 0.0, exact** |
| `attn` | ✅ 0 of 157,696 · max **0.000488** | ✅ 0 of 2,048 · max 0.000977 |
| `merge` | ✅ 0 of 157,696 · **max 0.0, exact** | ✅ 0 of 2,048 · **max 0.0, exact** |
| `out` | ✅ 0 of 157,696 · max 0.0625 | ✅ 0 of 2,048 · max 0.000244 |

**The `attn` row is the one that was 97.3% wrong this morning.** The pre-registered pass criterion was
a residual under the derived floor `sdpa_atol = 0.000899`, with a CPU model predicting ~0.001.
Measured: **0.00048828125** — inside the criterion, and better than the model predicted. The defect
was a missing `1/sqrt(Dh)` score scale; the repair is three lines in `_sdpa_doc`, and the scale now
tracks the head dimension (`0.125 = 64^-0.5` at binding 1, `0.1767766952966369 = 32^-0.5` at
binding 2) rather than being frozen at one binding.

Three things worth reading carefully:

- **The four layout rows are bit-exact** (`max_abs_err` 0.0), which is what a correct data movement
  should be and why they carry no tolerance floor.
- **Each workspace still refuses the *other* binding, loudly and by name** — `assume violated:
  D == 1024`, `this kernel was lowered for head_dim == 64, got 32`. Those refusals are the mechanism
  working, not residual failures: one document is correct for one binding, says so in its `assume`,
  and the emitted `TORCH_CHECK` enforces it on the host. **No guard was weakened to reach 12 of 12** —
  the checks are byte-for-byte the same checks, now satisfied rather than relaxed.
- **It took seven attempts and the last blocker was a shell bug**, not a compiler one: the runner had
  no `blk` stage, and when one was added it died on `local d="$1" ws="$OUT/blk$d"` under `set -u`.
  See the risks table.

## ✅ And the whole block is now ADMITTED at G5, timed on the device

**`20261215-072005`, `blkall` stage, exit 0 in 44 s.** `verdict: admitted`, `gate: timing`,
`timing_source: {"estimated": false, "measured": true, "source": "cuda-events"}`, oracle
`execution: device, simulated: false`. **Experiment 1's NOMAD column — `unavailable` for the entire
project, with a reason string longer than most of our paragraphs — is fillable.** The all-bindings
workspace is what did it: G4 is quantified over every binding a task declares, so a workspace
carrying one document per region always answered for one binding and was rejected for the other.

```text
region  shape                 kernel_ms   torch_ms   speedup
norm    154x1024x1024           0.13998       null      null
norm    8x256x256               0.03062       null      null
qkv     154x1024x3072           0.05429    0.04596   0.84647
qkv     8x256x768               0.01256    0.02271   1.80749
split   B=2,S=77,D=1024,H=16          -          -   ERROR TypeError
split   B=1,S=8,D=256,H=8             -          -   ERROR TypeError
attn    2x16x77x64x2x2          0.03681    0.02325   0.63161
attn    1x8x8x32x1x1            0.01660    0.02118   1.27551
merge   2x16x77x64              0.01084    0.01949   1.79815
merge   1x8x8x32                0.01129    0.01840   1.62919
out     154x1024x1024           0.02484    0.02643   1.06395
out     8x256x256               0.01181    0.02141   1.81353
```

**`geomean_speedup` reads 1.2746 and it covers 8 of those 12 rows** — two `split` rows errored, two
`norm` rows have no PyTorch baseline. Re-derived by hand from the eight printed speedups: 1.27459,
which confirms both the arithmetic and the exclusion set. A block-wide ratio computed over a subset
chosen by *which rows happened to work* is exactly the claim shape §7 forbids, and the JSON gave a
reader no way to see it. **`check.py` now ships `geomean_coverage` beside the number, always —
including when coverage is total**, on the same principle as writing `unguarded_reads` when empty:
"every row counted" has to be distinguishable from "nobody looked". **Nothing may quote 1.2746
without its 8-of-12 denominator, and it will be superseded by the re-run.**

**The two `split` errors were our bug, fixed at `b720aeb`.** (Five files said `c657920` for most of
a day. That is the *docs* commit three minutes later and it touches no `src/` file at all; its
subject line describes the fix precisely, in the first person, which is exactly why it was believed.
**A commit message is a claim; a diffstat is the artifact.** The archived copy under
`gpu/out/20261215-075008-*/block_latency.csv` still says `c657920` and is **left alone on purpose**:
the same wrong string is a defect in generated output and a faithful record in an archived
measurement.) `time_group` asked `_arity_error`
whether the call was legal and then invoked `fn` with `case.inputs`, discarding the trailing shape
params `_call_args` resolves by exact name. `split`'s host entry is `(qkv, B, H)` — `[B*S, parts*D]`
determines neither — so two arguments vanished. **`split` passed G4 byte-exact on silicon and failed
G5 in the same run**, and the guard stayed silent because the arity resolves fine; the resolution was
simply thrown away. `_arity_error` is deleted: a helper that answers half a question is what invited
validating one call and making another. Three tests, each verified to fail with the fix reverted.

**CORRECTED, and the correction needed a correction — my sentence was ambiguous enough that two
tracks each falsified a different reading of it, and both were right.** I wrote "the small shape
beats torch and the large shape loses, consistently across four regions." Over three sessions
(`072005`, `073006`, `074007`):

```text
region  large D=1024          small D=256           large<1 always?  small>large always?
qkv     0.8465/0.8432/0.8451  1.8075/1.7659/1.7822       YES              YES
attn    0.6316/0.5574/0.6454  1.2755/1.8204/1.6784       YES              YES
merge   1.7981/1.1347/1.5806  1.6292/1.0268/1.6146        no               no
out     1.0640/1.0652/1.0484  1.8135/1.9268/1.8041        no               YES
```

- **"The large shape loses to torch": 2 of 4** — `qkv` and `attn` only.
- **"The small shape's ratio exceeds the large shape's": 3 of 4** — `merge` is the one that reverses.

**Pick one and say which.** The defensible statement is the first: **at the production binding
`D=1024`, two of the four timed regions are reproducibly slower than eager**, and they are the two
compute-heavy ones. The launch-overhead contrast is real, measured, and narrower than I claimed.

**The tightest figure in the whole project is negative and it reproduces: `qkv` at `D=1024` is
0.8465 / 0.8432 / 0.8451 / 0.8436 across four independent sessions — a 0.4% spread.** `attn` at
`D=1024` is below 1.0 in every session. These are what the paper should lead with, not the aggregate.

> **WITHDRAWN 2026-12-15 (sessions 144009, 145006).** The band broke in *opposite* directions within
> a day — 0.8542 high, then 0.8132 low. True extent over seven sessions: **0.8132–0.8542, a 5.0%
> spread**, twelve times the one published. The quote was unsound when written: `kernel_ms` spans
> 6.7% and `torch_ms` 6.6% across these sessions, correlated at r=0.86, and a ratio of two
> quantities that each wander 6.6% is not a 0.4% quantity. Four significant figures off five draws
> was the tell. **What survives is the sign** — `qkv` below 1.0 in 7 of 7. The tightest band is now
> `out` at `D=1024` (1.0484–1.0652, 1.6%), recorded as a current extent and not as a property.

**And the fourth session is the one that makes it evidence rather than repetition.** `075008` carries
the `split` fix, which moved almost everything in the table — and `qkv` still came back 0.8436,
inside its existing band, with `out` at 1.0631 inside 1.0484–1.0652. **An invariant that survives a
perturbation of the harness is evidence; one that survives repetition of an unchanged pipeline is
mostly evidence about the pipeline.** `attn`, by contrast, widened to 0.5574–0.8012 — a 1.44x spread
— so **its sign is quotable and its magnitude is not.**

**A fifth caution, and it was a near-miss in the direction that flatters us.** With `split` timed, it
came back at 4.7668 and 4.4667 — the two fastest rows in the table — and the reported geomean jumped
to 1.7427. That is **not** a speedup worth quoting: `split`'s baseline is `eager_layout`, a
reshape/permute/contiguous chain that **pays the same global round trip**, so the ratio compares our
copy kernel against torch's copy kernel, not fused against unfused. GPU-LIAISON had written the
`speedup_is_vs` column precisely to prevent this, then predicted the opposite sign, and caught and
named the error themselves. **The headline jump is also mostly a denominator effect** — `075008`
reports over 10 rows and the earlier sessions over 8, which is not a comparison. All per-binding
geomeans are now published over the **fixed four-region set**, where `075008` is unremarkable:
D=1024 reads 1.0057 · 0.8682 · 0.9751 · 1.0319.

**And the geomean is not stable across sessions: 1.2746 (`072005`) → 1.1742 (`073006`)**, same
hardware, same 8 rows, 8% apart. At `D=1024` specifically it went **1.0057 → 0.8682** — so "at
`D=1024` this is parity" was written from one run and was 13% below parity in the next. What
survives both sessions is the per-row range, not a point estimate, and the two tightest figures in
it are both **negative results**: `qkv` at `D=1024` agrees to 0.4% (0.8432/0.8465) and `attn` at
`D=1024` is below 1.0 in every session. [**`qkv`'s 0.4% withdrawn — see the note above; the extent
is 0.8132–0.8542 over seven sessions. The sign survives, the magnitude does not.**] `merge` is the volatile region (1.58–1.59x spread at both
bindings) and the largest single contributor to the gap between the two session geomeans — which
matters, because `merge` is counted in the geomean while `split`, its twin round-trip region, is the
one excluded by the arity bug.

**Two block tables, two different strengths, and they must not be cited at equal weight.** G4 is
bit-identical in every session — deterministic computation against a deterministic oracle, where a
repeat that *differed* would be the finding. G5 is wall-clock on a desktop GPU, where a repeat that
*matched* to four digits would be suspicious.

**`rows_counted` will read 12, not 10, at the next re-run.** `GROUP_BASELINES` had no `("rmsnorm",)`
key, so the block's standalone `norm` region got `baseline=None` and both rows reported
`torch_ms: null` — honest output, and the second reason coverage was 8 of 12. Added as a new
`eager_rmsnorm` that computes **in the activation dtype**, deliberately *not* the existing
`group_rmsnorm`: that one upcasts to fp32 and rounds once, so timing against it would hand the
baseline roughly twice the arithmetic and inflate every `norm` speedup by exactly that much — which
is what the table's own header forbids. A test asserts the registered callee is not the oracle and
fails if the two ever agree bit-for-bit.

**Still true and still to be stated:** these are per-region rows, not a whole-block time.
`block_latency.py` cannot assemble a whole-block callable from per-group lowered regions, and that
limitation stands.

## Stage: the proposal is BUILT. What is left is making it TRUE at G4 and SHORT enough to submit.

Every mechanism the proposal promised now exists and runs, and **both numeric defects behind the last
gate are closed and reproduced on silicon**. One thing stands between us and submission: **the body
is 8.08 pages against a 5-page target.** Nothing else on this page is blocking.

**And rendering found a second defect the page count cannot see: text is running outside the
column.** 302 overfull hboxes, **154 of them ≥10pt**, worst **176pt — over two inches past a ~240pt
column**. Confirmed visually on p3, not just from the log: `transcendental.max_rel_error,` crosses
the left column edge, `test_attention_block_unf` is clipped mid-identifier at the right, and Tab.1's
caption overflows. Cause: **long `\code{}` identifiers cannot be hyphenated**, so TeX ships them past
the margin — the paper's own precision idiom turned against it, in a document with hundreds of them.
Worst floats are `tab:gates`, `tab:e2delta` (a `table*`, so it exceeds *full* text width) and
`tab:agentcontrasts`. Fix the `\code` break rule and the table widths now (reflow-independent);
leave per-paragraph tuning until after the length cut, since cutting 3 pages reflows all of it.

**I reported "0 overfull boxes" from the first render and it was wrong.** The grep was anchored
`^Overfull`, and tectonic prefixes its log lines (`warning: main.tex:96: Overfull ...`), so it
matched nothing. **A check that is broken in the direction of good news is the expensive kind**, and
this one would have shipped a paper with text in the margins. The unanchored count is in
`build_pdf.sh` now, with the anchoring trap written next to it.

**That sentence used to be a word count, and now it is a page count.** B10 is RESOLVED: `tectonic`
0.17.0 renders the paper, `report/build_pdf.sh` measures it, and the first render is **22 pages,
body ending on page 9, 0 undefined refs, 0 unresolved citations**. The decided 3,750-word budget was
**~800 words too tight** — 5 pages holds 4,400–4,600 at our float load — so the target is now 4,500,
and the standing instruction is **cut until `BODY_PAGES` reads 5, re-rendering as you go. Do not cut
to a word target.** A word budget is a model of the renderer; we have the renderer.

| Proposal promise | State | Evidence |
|---|---|---|
| Device-agnostic IR (PKIR) + DeviceSpec | **done** | v0.3 frozen; 2 devices parameterised |
| Gate stack G0–G5 | **done** | all six gates run; G5 never rejects |
| CUDA/sm86 backend | **done** | 5 templates registered |
| NKI/Trainium backend | **done, on real silicon** | G4 0 mismatched of 393,216; G5 9.09/73.26/0.024 ms, `nrtpy-device-benchmark` |
| **Full-block lowering** | **done, correct on silicon** | 12 of 12 region×binding rows pass G4 on a 3070, every session since `062004` |
| `V-EQUIV` symbolic equivalence | **done** | catches `m11` at G2 in 0.03 s with **no hardware** — it needed a G4 difftest before |
| E2 gate study | **measured, reproduced** | 13/13 full vs 10/13 tests-only, on every sweep since `030008` |
| E3 portability | **measured** | retarget matrix complete |
| E4 agent ablation | **measured, null reported as a null** | 6 rows, one start state, reconciled 6/6; `plan.yaml` in 0 of 6, Fisher p = 1.000 |
| E1 block latency | **measured on device, 2 sessions** | block admitted at G5 both times; geomean 1.27x / 1.17x over 8 of 12 rows — quote the range, not a point |
| Agent loop + verifier feedback | **measured, significant** | 5/5 vs 0/5, Fisher p = 0.0079 |

### The three things that actually finish this

1. ~~**`attn` is numerically wrong at G4**~~ — **CLOSED, and reproduced bit-identically in every
   GPU session since `20261215-062004`.** Measured residual **0.00048828125** against a pass
   criterion of `sdpa_atol = 0.000899` registered *before* the run, and better than the CPU model's
   own prediction of ~0.001. Kept below because the diagnosis is the transferable part. 153,435 of
   157,696 elements (97.3%), worst |err| 4.048. **Cause: the scaffold declared no score scale at
   all.** `group_sdpa` applies `1/sqrt(Dh)` before the softmax; the region scored `Q·Kᵀ` raw. A CPU
   model of the document as written reproduces **153,543** against the measured **153,435** on the
   same 157,696 elements — 108 apart, 0.07%, which no layout bug could match to four significant
   figures. With the scale: 0 mismatched. Unscaled scores make the softmax nearly one-hot (mean max
   row weight 0.788 vs 0.096), so the kernel returns roughly one row of V where the oracle averages
   77 — hence an error of order the data. Fix is three lines in `_sdpa_doc`, verified through
   G0–G3 + nvcc. **Pass criterion for the re-run: residual under `sdpa_atol = 0.000899`.**
2. ~~**`head_dim` is pinned to 64 by `tile.k`**~~ — **CLOSED 2026-12-15.** All four binding-2
   refusals are repaired. All six regions × both bindings now pass G0, G1, G2, G3 and `nvcc -ptx`
   through one new entry point, `harness/templates.py::kernel_doc_for_binding(graph, plan, group,
   device, binding)`. **No guard was weakened** — the host checks are byte-for-byte the same checks,
   satisfied rather than relaxed (`TORCH_CHECK(DH == BK)` with `BK = 32`, `D == 256` instead of
   `D == 1024`). The silicon table above can now be 12 of 12 rather than 8 pass / 1 mismatch /
   3 refused, once the box re-runs it. Two details worth keeping:
   - **`qkv` and `out` are shape-general and come back byte-identical with no pins.** Two bindings
     legitimately map to one document; that is the right answer, not a cache miss.
   - **`worker_tile.unit` was only accidentally correct.** It read `[tile.m/2, tile.n]`, which lowers
     at `tile.k = 64` and is *refused* at 32 — at binding 1, `tile.n` happens to equal `tile.k / 2`.
     The semantically correct expression is `[tile.m/2, tile.k/2]`, identical in value at 64. A
     constant that is right for the wrong reason survives exactly until the second binding.
3. **The paper is the ONLY blocking item. Body 12,946 against a 3,750-word budget; appendix 5,755
   and free.** The per-section allocation is decided and sent to the writing track:

   ```text
   abstract/title 250 · Intro 350 · Separation 400 · Gate stack 450 · Impl 150
   Methodology 250 · E2 350 · E3 200 · E1 450 · E4 250 · Limitations 300
   Related 150 · Conclusion 200        = 3,750 body
   ```

   **E1 is now the fattest section at 3,269 words — bigger than E4 ever was**, because the G5 result
   landed and was written in at full length. E4's body share is already down to 636, so yesterday's
   plan would now cut the wrong section. Four rules: nothing measured is deleted, it **moves** to the
   appendix; the body states each experiment's result, its n and its sharpest number while the
   appendix carries the derivation; tables do not count against narration, so push facts into rows;
   a limitation is never cut, only moved. The two quiet overruns nobody had looked at are
   **methodology (883) and the gate stack (1,071)** — 1,250 words of pure exposition carrying no
   measured result, the cheapest material in the paper to move.

   *(Superseded: this item previously read "17,003 words against ~3,650". Both numbers moved — the
   body/appendix split landed and the budget was recomputed per section.)* Every other row on this page is measured. The gap is **~79%**, which is past what prose
   compression can reach — at this density, cutting further starts deleting the located diagnostics
   and reason strings that *are* the evidence. §5 is ~63% of the body and E4 alone is 3,490 words
   (22.8%), more than Introduction + Separation + Gate stack + Implementation + Related work +
   Conclusion combined, on the weakest evidence in the paper.

   **The budget is measured, not folklore.** We cannot typeset here — there is no LaTeX on this host
   and conda's `texlive-core` ships binaries with no macro tree — but acmart's CTAN distribution
   includes `samples/sigconf.pdf`, a real render of the real class, so `pdftotext` gives the real
   conversion factor:

   ```text
   sigconf.pdf — 6 pp, 612x792 pts, 4,598 words
     p1 (title block + abstract)  423     p4 (float-heavy)  560
     p2 (float-heavy)             805     p5 (dense body)   981
     p3 (dense body)              863     p6 (dense body)   966
   ```

   **Dense body runs ~937 words/page, not the ~1,050 we had been assuming; float pages 560–805; and
   page 1 yields only ~423 because the title block takes a third of it.** 5 pages ≈ 423 + 4 pages at
   560–937 ≈ **3,100–4,200 words**. Still an estimate — one sample, different float density from
   ours — and labelled as one wherever it appears.

   **ASSUMPTION, stated because it changes the plan: 5 pages of body, references excluded, appendix
   unlimited.** `docs/proposal.pdf` says only *"Final report (ASPLOS acmart, 5 pp.) + artifact
   README/scripts"*. It does not say what counts — but it names ASPLOS, and **ASPLOS's own rule
   excludes the bibliography and permits appendices beyond the limit.** Citing a format imports its
   page-counting rule. If that reading is wrong, we re-plan.

   **On that reading nothing measured gets deleted.** Body holds the result and the n for each
   experiment; the appendix carries per-mutant detail, the gate-migration series, E4's full table and
   its three refuted pre-registrations, the device contrast and the cross-check — beyond the limit,
   so it costs nothing and loses nothing. **Decided: do not cut an experiment.** Deleting measured
   results to fit a page count is the one edit that makes the paper less true rather than shorter.
4. **The three-region fused plan now lowers too, and nobody had it on a list.** `split → sdpa →
   merge` folded into `attention` was previously refused at G3 for *every* binding, including the
   first: the flattened entry takes one tensor, so `ceil_div(S, tile.m) x B*H` cannot be recovered
   from `qkv[B*S, 3*D]` — `H` follows from the column count and `tile.k`, but the `(B, S)` split of
   the row count follows from nothing. A binding supplies the missing `assume: ["S == <length>"]`.
   This matters for E4: graph mode now has **two** structurally different fusion moves verified
   reachable, not one, which is a much harder null to explain away as a quirk of the catalog.

### What E4 "undecided" means, precisely

Not a tie. The graph arm's distinguishing action — writing `plan.yaml` to fuse `norm`+`qkv` — was
taken **0 of 12 times**, so no treatment was ever applied. The structural blocker is gone (we proved
the fusion is legal *and* reaches `admitted at lower` by hand first), but it was replaced by a
capability blocker: **12 of 12 runs ended as reasoning-only aborts**, 10 of them having written
nothing at all, on a 9,445-token six-region prompt against a 32,768 completion cap. That matrix
measures the model's token budget, not the gates.

**Update — E4 may be decidable after all.** The conclusion above was "this needs a content-first
model or a shorter prompt, not more seeds". There is a third option neither of us had: **give the
loop another turn.** A bounded retry on empty/malformed completions landed in
`src/nomad/agent/driver.py`, which attacks the abort directly. If retries get runs past step 1, the
graph arm's distinguishing action becomes reachable for the first time. Both outcomes are then
publishable, where the current one is not — if the agent still never writes `plan.yaml`, that is a
real null about the action space rather than a capability artifact.

**Update 2 — the abort is budget exhaustion, not a malformed reply, and that narrows what a retry
can do.** Tallied directly from `experiments/ablation/ablation_block.csv`: in **10 of the 12 rows,
`completion_tokens == reasoning_tokens == 32768 == max_tokens` exactly**, with zero content tokens
and `api_calls: 1`. The model spent its whole output budget reasoning and never began an answer. The
driver's own `reason` field said so all along — *"raise max_tokens or use a content-first model"* —
and we read it as a generic empty-completion seam. The 2 rows that did produce content ran 5 and 7
calls at 78,648 and 89,368 completion tokens, so the model is not incapable; one call's budget is
simply consumed before content starts.

**Update 3 — the cap is *stochastic*, and this reverses Update 2's prediction.** I first read "10 of
12 at the cap" as a deterministic ceiling and pre-registered that retries could not help. The
per-seed breakdown refutes that, and it is the reason to always tally by cell before predicting:

```text
cell                 seed  calls  completion  reasoning  steps
graph/full           1,2,3 1      32768       32768      1      (all three capped)
graph/tests-only     1,2,3 1      32768       32768      1      (all three capped)
kernel/full          2     7      78648       68293      7      <-- cleared
kernel/full          1,3    1      32768       32768      1
kernel/tests-only    1     5      89368       79946      5      <-- cleared
kernel/tests-only    2,3    1      32768       32768      1
```

**The same cell both cleared and capped across seeds.** A cell is one fixed prompt, and a retry
re-sends it identically at `temperature: 0.0`, so clearing vs capping is **provider sampling
variation**, not prompt content — about **1 in 3** in kernel mode. A model that typically needs
11–16k tokens per call but occasionally spends 32k+ reasoning is a **variance** story, not a ceiling
story. So a retry does have a mechanism: at ~1/3 per attempt, two retries should clear roughly **70%
of kernel steps**. The revised pre-registration, still falsifiable by row 1: *retried attempts are
not all at the cap; kernel cells should get materially more runs past step 1 than `ctrl0`.*

**Update 5 — the mechanism, from per-call usage objects. This supersedes Updates 2 and 3.** Neither
"deterministic ceiling" nor "stochastic re-roll" was right; the per-call data shows **two distinct
failure modes**, and only one of them a retry can touch.

```text
 call step res  prompt  compl  reason  content     ($/Mtok prompt, completion)
    1    1 ok     9742  32768   30757     2011
    2    2 X      9948  32768   32768        0    (0.09,   0.40)
    3    2 X      9948  32768   32768        0    (0.09,   0.40)  <- identical to 9 decimals
    4    2 ok     9948  10662    9234     1428    (0.036,  0.38)
    8    5 X      9950  32768   32768        0    (0.0096, 0.10)
    9    5 ok     9950  11567   10399     1168    (0.0096, 0.10)  <- same tier, opposite outcome
   11    7 X      9895  32768   32768        0    (0.08,   0.10)
   12    7 X      9895  32768   32768        0    (0.2117, 0.876)
   13    7 X      9895  32768   32768        0    (0.0092, 0.10)
```

Three exact facts: **every failure is `completion == reasoning == 32768` with content exactly 0**;
**every success emits a tiny, stable answer** (2011, 1428, 1132, 1189, 1168, 1189 content tokens — the
task needs ~1.2k–2k); and **call 1 succeeded while also spending the full 32,768**. So hitting the cap
is *not* the failure — reasoning consuming all of it before any content is.

**Two modes, both real.** Step 2's failures are identical to nine decimal places — same upstream,
deterministic repeat at `temperature: 0.0` — and recovered on attempt 3 at a different tier. **Step 7
failed on three distinct price pairs**, so a retry rescues the *re-routing* mode and cannot touch the
*hard-step* mode. **Raising `MAX_RETRIES` would therefore buy little** — more identical calls at a step
that exhausted the budget every time.

**But provider identity is not destiny either:** at step 5, call 8 and call 9 share the *same* price
pair `(0.0096, 0.10)` and the same prompt, and one failed while the other succeeded.

**RETRACTED: an earlier version of this section cited a "7.6x spread in billed rates".** That figure
was computed as `cost / (prompt + completion)`, and since prompt and completion are priced ~11x
apart, the blend moves with the **prompt/completion ratio** rather than with price — it was partly an
artifact of our own arithmetic, and the clustering argument built on it was junk. Redone from
`cost_details`, which separates the two: across 26 calls the completion price takes **seven exact,
repeated values** (`0.1000` ×11, `0.4800` ×4, …), discrete to four decimals. That is a published price
*tier*, which pricing noise or attribution error would not produce — so several distinct upstreams
served the stage, now evidenced properly.

**Stated as "distinct billing tiers", not "distinct providers".** A price pair is a proxy: two
upstreams could share one, and one could reprice. **The driver does not capture provider identity —
OpenRouter returns `provider` at the top level of the response body, beside `usage`, and our tee reads
only `payload["usage"]`.** The identity was in bytes we already had and was discarded. Being added as
observation-only, *after* the in-flight runs, so the six gen-2b rows uniformly lack it and the
population split stays clean.

**Suggestive, underpowered, and stated as a prediction so the full table tests it:** per-step outcomes
are `[clean 4, X. 0, XX. 2, XXX 1]` against `[3.23, 1.74, 0.94, 1.09]` expected under independence.
**Every step either succeeds on the first call or fails at least twice — no step failed exactly once
and recovered.** If the shape is real, the `X.` bucket stays near-empty across all six rows.

**Identified-but-untested fixes**, both following from the evidence, neither pursued: a `max_tokens`
of 65,536 (authorised, parked), and — the lever actually matched to the mechanism — *less reasoning*
rather than more budget, if the provider exposes a reasoning-effort control.

**Update 4 — both of Update 3's extras were then tested, and one of them died.**

*Confirmed:* the stochastic reading. **Row 1 of stage 1 took 2 `empty-content` retries and went the
full 8 steps**, where all 3 generation-1 runs of that same cell died at step 1 having written
nothing. `temperature: 0.0` is not bit-deterministic at this provider and the re-roll genuinely
rescues a step. **Criterion A is cleared.** The ledger hard stop reconciled exactly:
`api_calls 10 == steps_used 8 + retries 2`.

*Retracted:* my claim that "graph cleared 0 of 6, kernel 2 of 6" shows **E4's undecidedness is caused
by the treatment itself**. I proposed that the graph arm's prompt carries the extra fusion action
space and therefore exhausts the budget more often. E4-BLOCK measured it instead of accepting it, and
it does not survive on either leg:
- **The asymmetry is not established.** graph 0/6 vs kernel 2/6 is Fisher two-tailed **p = 0.455**.
  Resolving a genuine 0-vs-33% split needs ~15 runs per arm.
- **The mechanism has no substrate.** `render_prompt` is one function for both modes; rendered from
  matched workspaces the two arms' prompts differ by **53 characters across 8 lines out of ~32,300**
  — one word plus a path — and **the graph prompt is the *shorter* of the two.** Graph mode's extra
  affordance is conveyed by the single token `graph` in an embedded `task.yaml`, not by extra
  instructions. There is no path from 53 characters to a doubled exhaustion rate.

Clear rates are still reported **split by mode** — pooling would hide a real question — but as an
**open question with its p-value and the prompt diff beside it**, not as a finding. Noted because it
is the cheapest lesson here: a tidy causal story about our own system, on n=12 and p=0.455, was one
prompt diff away from reaching the paper.

`max_tokens` stays at 32,768 for stage 1 — pulling it creates a new population that cannot be pooled
with these 12 rows or any T8/T9 row. A separate 4-cell × 1-seed probe at 65,536 is **authorised at up
to $1.26 after stage 1 completes**, reported as its own population, since deciding a proposal
deliverable is worth more than the money.

**Counting correction (2026-12-15).** An earlier version of this file and of `HANDOFF.md` tallied
"0-of-7 mismatch repairs, 12-of-12 E4 aborts, 12-of-12 block aborts" as three results with one cause.
That double-counts: **E4's undecidedness *is* the block abort**, one population of 12 runs seen from
two angles. There are two populations — the 7 T8/T9 hardware repairs, and these 12.

### Budget: ceiling raised $0.25 → $4.00 (2026-12-15, user instruction)

Spend to date **$0.231805**, so ~$3.77 available. The old ceiling's *discipline* still stands and is
the only reason we never overran it: cost-probe before every matrix, batch with a checkpoint rather
than one unstoppable invocation, and **list rate is a floor, not the bill** — the measured account
delta ran **1.60–1.82×** list. $4 is exactly the amount of headroom that makes those habits easy to
abandon. The ceiling is still not a target.

Two runs are funded by it, **both gated on the retry landing** (a `driver.py` change moves
`driver_sha256` off `a913070cbb60e2fa`, so neither can pool with T8/T9 — each is a *new* experiment
with its own table):
1. **T10 — the mismatch-repair question**, on the GPU box, the only host where G4 can speak in the loop.
2. **The E4 re-run**, locally.

Cancelled and staying cancelled: **Run B**. Budget was only one of its two reasons; the retry policy
answers its question at the same knobs without a pooling problem.

Progress % below is my estimate from real diff size + files landed. It is **not verified** until the
track reports and `pytest` passes. Treat anything below 100% as "in flight, unproven".

The block below is refreshed automatically by the watchdog on every poll.

<!-- AUTO:BEGIN -->
**Last watchdog poll:** 2026-12-15 16:26:03

| Track | Files touched | Lines changed |
|---|---:|---:|
| CUDA-FUSED | 10 | 7065 |
| NKI-NORM | 8 | 3934 |
| SDPA | 3 | 2012 |
| REPORT | 6 | 7038 |
| AGENT-EVAL | 17 | 2434 |
| FUSED-G4 | 5 | 2350 |
| GRAPH-OPEN | 5 | 1764 |
| TRN-DEVICE | 12 | 2375 |
| FUSED-ACC | 4 | 1769 |
| GPU-LIAISON | 41 | 6658 |
| CUDA-SDPA | 2 | 2192 |

**CPU suite:** `561 passed, 92 deselected in 161.11s (0:02:41)`
<!-- AUTO:END -->

---

## Track status (file-disjoint). **Only rows marked otherwise are still running.**

| # | Item | Track | Progress | ETA | One-liner |
|---|---|---|---|---|---|
| 16 | Pad-neutrality taint check at G2 | V-EQUIV | **done, pushed** | — | Catches the **attention** padded-key defect in **0.14 s with no hardware**, against the real pre-fix document from git. 52 tests. Now on: making the unguarded CUDA read loud. |
| 17 | `attn` score scale + examples + catalog withdrawal | CUDA-SDPA | **done, pushed** | — | Diagnosed 97.3%-wrong as a **missing `1/sqrt(Dh)` score scale**, verified at three layers, landed in `f622b90`. |
| 18 | Cut the paper to 5 pages | REPORT | **PAUSED by user, 2026-12-15** | — | "Add everything for now, I'll trim it down later." Body renders at **6** pages (23 total: 6 body, 16 appendix, 1 refs); the overrun is ~230 source words, not a page. **Do not cut for length** until the user restarts this. Content fixes continue. |
| 19 | GPU channel (standing, **never closes**) | GPU-LIAISON | — | continuous | Block G4 reproduces every sweep and the block is now **admitted at G5**. Open: T11, the `rows_counted = 12` sweep, T10 — the last unrun experiment. |
| 20 | Per-binding documents (`norm` D=256, `tile.k: 32`) | CUDA-BLOCK | **done, pushed** | — | **All four binding-2 refusals closed**; 6 regions × 2 bindings pass G0–G3 + ptx. Also refused `pad: zero` on three counts — see below. |
| 21 | E4 re-run, staged, with a `--max-retries 0` control | E4-BLOCK | **done, pushed** | — | 6 rows on one start state, reconciled 6/6 under `api_calls == steps_ledger + retries` (the `steps_used` form was vacuous on error rows). `plan.yaml` in **0 of 6**; the 65,536 probe closes the budget confound. |
| 22 | Bounded retry on unusable completions | AGENT-RETRY | **done** | — | `driver_sha256` → `c9e85fe119f17ca7`. 11 stubbed tests, zero spend. |
| 23 | Per-binding document *selection* at G3/G4 | BINDING-SELECT | **done, pushed** | — | A group may name several documents; gates pick the one whose `assume` the binding satisfies, and a binding no document covers is `S-PARTITION` at G1. **This is what made the G5 admission possible.** |
| 24 | Artifact README + scripts | ARTIFACT | **done, pushed** | — | `ARTIFACT.md` + `scripts/{hw_probe,repro_cpu,agent_dryrun}.sh`, claim → command → expected output, exact about which of three hardware situations reproduces what. |

**Not started, deliberately:** Volta third device — a proposal *stretch*, explicitly unbudgeted.

### CLOSED: the `steps_used = 13` against `max_steps = 8` row is **not** a counter bug

GPU-LIAISON found a row in `ablation_gen2b.csv` logging 13 steps against a budget of 8 and routed it
rather than touching `driver.py`. **Routing it was right; the answer is that nothing is wrong.**
`agent_ablation.py:827` sets `steps_used = result.steps if result else len(usages)`, so on a row that
**raised** it counts model *calls*. That row is 7 real steps (`steps_ledger`) + 6 retries = 13 calls,
and `for step in range(1, max_steps + 1)` in `driver.py` cannot exceed 8. Verified per row.

**What this did expose is real.** The paper reads `steps_used` on the 12 `ablation_block.csv` rows,
*all* of which are `agent-error`, so all twelve are call counts — and "10 of the 12 spent exactly one
step" is true there **only because the retry policy never ran on that matrix**, which makes calls and
steps the same number. Nothing pinned that. Regenerate it with retries on and the body's "mean of
1.83" silently becomes a mean over calls with every check still green. `check_numbers.py` now pins
the no-retry condition next to the count it licenses. **Standing rule: a column whose meaning depends
on a row's status is not one column, and the condition that collapses the two readings belongs in the
guard, not in the reader's head.**

### ✅ Trainium is verified on real silicon — 65 passed, and the "22 failures" were a wrong interpreter

`pytest tests/nki` under `.conda/nomad` gives **22 failed**; under `.conda/nomad-nki` it gives
**65 passed, 4 skipped** in 24 s, on this node's 16 Neuron devices. Every one of the 22 is the same
`ModuleNotFoundError: No module named 'nki'`. CI deselects them with `-m "not nki"`, so the gate
never sees either number. **The backend is fine; the default env simply has no Neuron toolchain.**

**FIXED** in `tests/nki/conftest.py`: the default env now reports **37 passed, 32 skipped, 0
failed**, and the Neuron env is unchanged at **65 passed, 4 skipped**. The hook converts exactly one
thing — a missing-`nki` import — into a skip whose message names the interpreter that works.

Three details worth keeping, each of which cost a wrong first attempt:
- **A module-level `importorskip` would have over-skipped.** 37 of these tests need no Neuron
  anything; they lower PKIR to NKI source and assert on the generated Python. Skipping them in the
  default env discards the only signal that env can give, to fix a presentation problem.
- **Catching `ImportError` only fixed 16 of 22.** The other six come back as our own
  `LoweringError("L-TOOLCHAIN")` — `lowering/nki/kernel.py:203` catches the import error and
  re-raises it as a lowering diagnostic, which is *correct* for a compiler. The hook therefore walks
  the `__cause__`/`__context__` chain and never needs to know `LoweringError` exists.
- **The walk is bounded and tracks what it has seen**, because `__context__` chains can be cyclic.

Negative-tested: fires on a bare `nki` ImportError, on `nki.language`, and on a wrapped one; refuses
an unrelated missing module, a plain assertion failure, a real wrapped bug, and a `RuntimeError`
whose *text* mentions nki. Terminates on a cyclic chain. The safety property that matters is that
**the Neuron env's result did not move at all**, so the hook cannot fire where the toolchain exists.

**Standing rule: a test that fails on an absent optional dependency is indistinguishable from a test
that fails on a broken feature, and the fix must narrow to the dependency, not to the marker** — I
spent several minutes believing the Trainium backend was broken, which is the exact wrong conclusion.

The 4 remaining skips are the on-device *execution* tests: `nki.runtime` needs the `nrtpy` wheel,
which `.conda/nomad-nki` does not have (`/opt/aws/neuron/lib/libnrt.so.1` IS present, and
`miniconda3/envs/mini_verl_test` has a working `nki.runtime`, so it is a wheel gap, not a hardware
one). **This does not block any claim:** §5.3's NEFF-on-NeuronCore result is already measured and
committed (`experiments/trn2_device/g5_timing.csv`, `timer: nrtpy-device-benchmark`).

### ~~FROZEN: do not change what `nomad init attention_block` emits~~ — **LIFTED 2026-12-15**

**The freeze has expired: it was in force "until E4's matrix is written", and E4's matrix is written**
(six rows on `e7539fcaab90b7b5`, plus the 65,536 probe). It is struck rather than deleted because the
reason it existed is still worth reading, below.

**Lifting it is the point of this edit, not a formality.** An expired prohibition that still reads as
live is worse than a stale measurement: a stale number misinforms, a stale *prohibition* stops
someone doing correct work, and they will not know to question it. Three of these were found in
`gpu/TASKS.md` the same afternoon — live "RUN IT" instructions under headers saying done — and this
file had one too. **Standing rule, project-wide: when two statements disagree about whether something
may be done, the later-dated one wins, the earlier one is wrong, and the reader reports it rather
than reconciling it.**

### The other standing rules, all earned the same afternoon

Kept here because every one of them cost us a real defect first, and none is checkable by a script.

- **A commit message is a claim; a diffstat is the artifact.** Five files attributed the `split` fix
  to `c657920`, the docs commit, because its subject line describes the fix precisely and in the
  first person. We had been applying "an unchecked claim is not a fact" to every artifact *except
  the ones we write ourselves*.
- **Two numbers agreeing is not two checks agreeing.** The paper corroborated a predicted
  `0.344` with a measured `0.34662` — 0.76% apart against a 2.40% stdev, a third of one standard
  deviation, from different operands, both inside the same range. That is not agreement, it is
  proximity. Same error shape as deriving fusion history twice from one artifact.
- **The prose that explains a guard goes stale while the guard stays current, because only one of
  them is executed.** Five instances in one afternoon — a docstring predicting "probably downward"
  for a figure that moved up while its own inline comment recorded the rise; a README asserting
  "both now quantify" nine lines above its own counter-example. In every case the *code* was right.
- **Grep answers a question about lines.** When the unit of the fact is larger than a line (a wrapped
  `.tex` sentence, a module-scope `pytestmark`) or smaller (a column within a CSV row), grep's
  silence means nothing. De-wrap before sweeping `.tex`. Two tracks were bitten by the same line
  break within one hour, and one nearly reported a present claim as missing.
- **A column that never changes across sessions should prompt "am I reading a prediction rather than
  an observation?"** — `mutants.csv` puts `expected_code` before `observed_codes`.
- **Moving a derivation to the appendix is safe; moving the answer to a question the body raises is
  not.** Six of seven body→appendix moves were clean. The discriminator was not size and not
  measuredness: it was whether a sceptical reader stops on the claim left behind.
- **Measure, do not model.** Held for the page count for months as an inference from someone else's
  six-page sample. See B10.
- **Two blockers always reported together can hide that one tool closes both** — and a fix abandoned
  for the harder half is abandoned for the easier half too. Also B10.
- **Scope a number to its run and it cannot go stale — it can only become incomplete.** The single
  most useful rule produced all day. `block_g5_rows.py:19,26` quotes `8 of 12 rows`, `1.0057` and
  `attn` at `0.6316` — all stale-era values, all still correct, because each names its session
  *inside the sentence* ("In `20261215-072005` that is 8 of 12 rows"). **Every figure that went
  stale today was written as a property; every figure written as an observation of a named run
  survived.** Incompleteness is a far cheaper failure than falsity and a reader can see it.
- **A check broken in the direction of good news is the expensive kind.** `^Overfull` returned 0
  instead of 302; `-m gpu` returned 5 instead of 22. Both matched the *form* of the thing rather
  than the thing, and both read as a clean bill of health.
- **An understated range reads as a tighter result, so nothing about it feels wrong on re-reading** —
  and a staleness guard watching for numbers that fail to grow will never look at a range that got
  *narrower*. This is the mechanism behind the `deepest_admitted` G2→G1 inversion sitting unexamined
  for 19 sessions, and behind `attn` being quoted as `0.5574–0.6454` in two separate files by two
  separate tracks: three of four observations, max understated by 24%, **in our favour** both times.
- **Any status table written by the thing whose status it reports will under-report exactly the
  failures severe enough to stop the writer.** Session `20261215-061005` reports six stages, **all
  `ok`**, and is four stages short of the sessions either side — `mutants`, `portability`, `cost`
  and `sanitizer` have *no row at all*. A `set -u` abort inside `blk` killed the sweep before the
  stage reached its own `record` call, so **the failure path that writes the status line is
  downstream of the failure.** Every check we had asks `summary.csv` whether anything went wrong,
  and for that session the honest answer is no: every row it contains is `ok`. **What is wrong is
  the absence of a row, not the content of one.** The check that finds it is a *join* between the
  directory and the table — a `<stage>.log` with no matching row — which across 27 sessions gives
  one true positive and three whitelistable patterns. Now a standing check.
  Countermeasure added here: **`gpu/run_gpu.sh` now records `runner_sha256`** beside `git_head`,
  because a commit names a tree and does not say which stages the script ran, and `ALL_STAGES` has
  changed size more than once. Reconciling a stage list against a commit was three-commit
  archaeology; it is now a comparison. Verified `41da588276203352`, cross-checked with `sha256sum`
  and then a third time from the tree. **Scope: it digests one file — a dirty *runner*, not a dirty
  *tree*.** I first wrote that it "stays honest when the box runs a dirty tree", which is the
  stronger reading and false: a modified `src/` leaves it unchanged and `git_head` still names a
  commit the tree does not match. **A provenance field that overstates its own coverage is worse
  than no field**, because its agreement is then read as evidence about everything it never saw.
- **Counting restatements of one source as independent confirmations is a tally, not corroboration.**
  A diffstat and a commit timestamp both read git. The separable line was the box's recorded
  `git_head` paired with *observed* `split` behaviour, because the observation does not read the
  repo. Same error as quoting four runs of an unchanged pipeline as four-fold reproducibility.
- **When a guard's expected side is a transcription, update the transcription LAST.** `report/check_numbers.py`
  **deliberately does not parse `main.tex`** (`:41`: *"A regex over LaTeX would be a second thing to
  trust"*) — correct, and it means its 146 checks verify that the artifacts agree with a
  hand-maintained *claim about* the paper, **not with the paper.** During the qkv refresh the pin at
  `:2678` was updated to `(32, 1.109, 1.096, 1.127)` **before** the prose, so the guard went RC=0
  while `main.tex` still said `11 draws`, `1.101--1.109`, `33 measured rows` and `seven sessions`.
  **I nearly committed on the strength of that green.** Prose first, pin second: that order leaves
  the window **red and wrong**, which is safe because someone looks. The reverse leaves it **green
  and wrong**, which is the worst state the repo can be in. Cheap cover that does not break the
  design: ~~a **denylist asserting retired literals are absent from `main.tex`**~~ — **withdrawn.** I
  proposed it, then checked what the remaining occurrences of `1.101--1.109` and `11 draws` actually
  were: all four are *correct historical narration* (`"the boundary when the sweep grew from 11 draws
  to 32"`, `"the seven sessions curated at the time of that check"`). **A retired figure appearing as
  the subject of a supersession sentence is the paper working correctly, and a denylist cannot tell
  that from the figure being asserted** — it would have flagged the four sentences that make the
  refresh legible, and a guard whose first four hits are false positives is a guard someone switches
  off. My own error, in the same form as the rest: **a pattern matching the form of the thing rather
  than the thing.** The ordering rule needs no code and is the part that mattered.
  **Then REPORT built it as an occurrence COUNT rather than an absence test, which answers the
  objection — so it is in.** A count permits the paper to carry its own retired figures (Table 5's
  caption holds four superseded reason strings) where absence forbids exactly that honesty, and it
  **fires in both directions**: upward when a retired figure is quoted as current again, downward
  when the sentence recording the supersession is *deleted*. The second half is the valuable one — a
  deleted supersession is invisible to every other check we have. 7 negative tests including the
  line-wrapped case. Cost, priced by its author before anyone asked: brittle to legitimate
  rewording, firing with a message a human must interpret, in the four sentences we most want read
  twice. **My retraction was right about absence tests and wrong about this one.**
- **Pin shape should match the PROSE's shape** — REPORT's formulation, sharper than mine and it
  subsumes it. I dispatched "pin the qkv table by quantifier instead of extremally" and that was
  mechanical: `n` is in both pins, so both fire on **exactly the same events**, and dropping min/max
  buys no reduction in red windows while leaving 1.096 and 1.127 unguarded in the abstract's
  neighbourhood. `compile_sessions` states a floor with no `n` → quantifier. qkv states a range with
  its `n` → the range with its `n`. `attn` is settled and subset-quoting was the error → extremal.
  Same three answers, from a rule that explains itself.
- **A defect that swaps two legitimate values cannot be caught by a guard that knows only one of
  them.** `main.tex:1366` took its span from one binding and its count from the other; both halves
  were individually true, which is why it read fine and why nothing fired. The fix was pinning the
  *other* binding's enumeration too, not patching the sentence.
- **Do not fit a threshold to the observed edge.** The parity outlier cut was first taken from the
  observed band bounds and read 4 outliers instead of 2; a round 0.0500 ms sitting mid-gap reads 2.
  A check fitted to its data encodes the data it is meant to test — the same failure as a tolerance
  fitted to a residual, which is the suspicion §4 exists to answer.
- **Relaying someone else's figure with your own gloss attached is worse than quoting it.** I passed
  on a "63rd percentile" for `0.453` and added "upper-middle rather than near the top". Verified:
  **22 of 24 observations are strictly below it — the 92nd percentile.** 63% is its position between
  min and max, and I used *percentile* for a range position. The sentence I tried to fix was
  substantially right; the stale part was only the bound. **My restatement made an unchecked figure
  look independently confirmed** — "two derivations from one artifact are one check", in relay form.
- **An auditor hunting one defect class starts manufacturing it.** After a day of finding stale and
  unscoped prose I filed two suspected defects in an hour that were not defects: a body float
  "floating past" the acknowledgments (there are **zero** body floats — all seven tables are in the
  appendix), and an appendix heading reading *"the block is still not admitted"* against §5.4's
  admitted-at-G5 (the paragraph scopes itself two sentences later: *"the all-bindings workspace above
  is admitted; this paragraph is about the per-binding one, and the contrast between them is the
  point"*). Both dissolved on **reading the surrounding text**, which is the same remedy as every
  other find today. **A reviewer who flags too much gets ignored exactly like a guard that cries
  wolf**, so the cost of a false positive is not zero — it is paid out of the attention the true
  findings need. Check before filing, and say which findings you verified yourself.
- **A gap is evidence of separation, not of clustering.** At the parity shape, `torch_ms`'s largest
  gap is 2.645 µs and `kernel_ms`'s is 2.661 µs — near-identical, and opposite in meaning. Torch's
  separates **26 draws from 6**; the kernel's separates **30 from 2**. One is a two-cluster
  distribution, the other is a tight 1.31% band with two outliers, and **the largest-gap statistic
  cannot tell them apart.** I read the gaps, concluded the kernel was also bimodal, and was one
  message from telling REPORT the paper's dispatch explanation was contradicted. It is not — printing
  the 32 draws by session settled it in one query. **The cardinality on each side is the claim, and
  it is not in the gap.** Per-draw listing is cheap; summary statistics are blind to structure.
- **Do not infer a cause for a number that differs from its neighbours — read what the number is.**
  I told REPORT that six parity-shape draws lacked a `torch_ms`, explaining why one check counted 26
  where others counted 32. False: all 32 have one, and **the 26 is the count of draws below 1.0**.
  Twice in one hour on the same table. **An invented explanation is more dangerous than a stale one,
  because it sounds like it was checked.** Same shape as `_block_g5`'s "for want of an rmsnorm
  entry": figure right, explanation fabricated.
- **A recorded value and a reconstructed one must not share a column unmarked.** `041509`'s commit
  `dc333fa` was inferred from timing and sat beside values actually recorded, in a table that marks
  `034029` and `041620` as *(unrecorded)* for the identical situation. One table, two treatments of
  one case. Same rule as a GPU-measured and a GPU-less number never sharing a column.
- **A provenance field is most tempting to trust precisely where it is absent.** `runner_sha256`
  cannot describe the six sessions with no `env.json` — which include **all three agent sessions
  §5.5 rests on** and the first whole-block G4. The absence is informative rather than merely
  missing: those six bypassed `run_gpu.sh`, which is why curation rule 3's exclusion set and the
  no-runner-provenance set are **the same set**. The choice not to curate them was already made by
  how they were run.

What it said while in force: the start tree was six documents, `per_binding` defaulting to `False`,
and the unedited scaffold rejecting at G2 with `V-EQUIV kernels/norm.pkir.yaml:216` — still true at
HEAD, and still what `init` emits. Anything changing those bytes used to go through the orchestrator
first.

**Why, measured rather than precautionary.** Every agent-ablation row records `start_sha256`. The
scaffold moved mid-stage today (the SDPA score-scale repair rewrote `attn.pkir.yaml`) and stage 1's
six runs came back spanning **two** start states — four on one, two on another, and neither matching
the banked generation-1 digest `4f98df5574e30c2a`. Those six rows were **discarded and re-run**
rather than patched around: four rows on one start state are worth more than six spanning two.

**The part that would have been invisible:** the two arms drift *asymmetrically*. `graph` mode calls
`init_run(start='unfused')` and picks up the current scaffold; `kernel` mode uses `pristine_start()`,
which caches `_start/<task>-<start>-<device>` per workdir and keeps the **old** tree. So a scaffold
change moves one arm and not the other, and `start_sha256` — the column whose whole purpose is to
prove both arms began from byte-identical documents — would have quietly proved the opposite. A
reader comparing *within* an arm would have seen nothing wrong. Caught only because the digest is
recorded per row rather than once per stage.

Note the start state moved in **verdict** too, not just bytes: `full` cells now begin at G2
`V-EQUIV` where generation 1 began at G3 `L-TEMPLATE`. The two generations are not poolable — for a
good reason, since what changed was a real numerical defect being repaired.

### Two refusals worth more than the features they replaced

**`pad: zero` on the three softmax documents — refused, on three measured grounds.** The reported
`V-OOB` is on the *strided* axis, where padded lanes are whole fictitious rows already dropped by the
store's `mask: true` (replayed: valid rows return at max|err| **1.9e-09**). But `pad` is one flag per
`copy` with no per-axis form, so the same flag licenses the **reduced** axis, where the replay gives
**max relative error 0.74 at 64 valid columns of 128** — every element of every valid row wrong, and
the rows no longer summing to 1 (`test_lowering_block_regions.py`). *(An earlier version of this line
said "8192 of 8192 elements out of tolerance". That figure was two numbers conflated, is corroborated
nowhere in the repo, and was retracted by the track that produced it.)* And decisively: **the
Trainium lowering refuses
`pad: zero` outright**, clipping instead — so adding it would trade a G2 diagnostic for a G3 refusal
on the device those documents exist to demonstrate. The rule now carried as a test: *`pad: zero` is
safe exactly when the padded lane is never read by a reduction a valid element depends on.*

**`fold_attn_scale` — withdrawn from the catalog.** It set `attn_scale_folded` and **nothing
consumed it**: a rewrite rule that advertised a numerical transform and performed none. So the
three-region "efficient" plan was never going to pass G4 either, for the identical root cause, and
no gate said so. We had shipped, inside our own action space, the exact defect class the paper is
about. The hazard then *inverted* once the scaffold started scaling — any later consumer folding
into `w_qkv` would have double-scaled.

### The count reproduced; the account underneath it did not

The E2 headline is **13/13 on every sweep since `030008`** — stated as a quantifier, never a count,
because a count is wrong by the next push and **no check catches that class**: the floor check keeps
passing while the prose reads stale, so it is invisible to exactly the machinery we spent the day
strengthening. One afternoon's audit found three tallies that had gone stale this way (compile ranges
14→17→19, sweep count 4→17→18, block-G4 repeats 2→3→4). Ten live tallies are now quantifiers, and
that is **rule 4** in `experiments/README.md` §0. The quantifier is also the *stronger* claim, which
is what we had missed in treating it as a hedge.

Two corrections underneath that headline, both ours:

- The three earlier sweeps reporting 12 were **`m09` returning `harness_error`** — the harness
  failing, not a gate missing a mutant. Quoting them as weaker detection describes a change that
  never happened.
- Within the stable run, **the gates moved while the total stood still**: through `041005`, `m09` is
  caught at G3 `L-TEMPLATE` and `m11` at G4 `D-MISMATCH`; from `043008` on, both at G2 `V-EQUIV`.
  **A headline that holds still across every sweep is not evidence that the per-gate account beneath
  it holds still, and ours did not.** Any reproducibility sentence has to name which quantity
  reproduced.

And `m11` moving `D-MISMATCH` → `V-EQUIV` is itself a result: a defect that required a built kernel,
a device and a numeric oracle is now refused by reasoning over the document alone. That is this
project's thesis happening to one of our own mutants, mid-series, with the sweep that dates it.

### A test double verifies the call you expected to make

The `blkall` stage — the one that produces the whole-block *timed* row — shipped broken: nothing
created its workspace, so it died on `has no graph.yaml/plan.yaml: is this a workspace?`. It survived
review **twice**, and both reviews were real: `--all-bindings` was confirmed present at HEAD, and the
wrapper was exercised with a stubbed `run_py`. A stub emits the right command and records `ok`
without ever running the script a missing workspace is visible to. Only the real call verifies the
call you *needed* to make. Seventh instance of "a part works ≠ the path works" here.

One thing went right, and it is the part worth keeping: `071008` recorded `blkall,FAILED,1` and then
ran `mutants`, `portability`, `cost` and `sanitizer` anyway — **one stage lost, not twelve.** The
subshell fix that contained it was written for a bug we had already paid for, and the first thing it
caught was a bug that did not exist yet.

### G2 now catches a defect that previously needed a GPU and a ragged shape

Pad neutrality ships. Run against the **real** pre-fix `sdpa` document pulled from git at `88f3585`
— not a hand-written stand-in, which would only have proved a check can catch a bug written to be
caught by it:

```text
sdpa PRE-FIX (no key-edge mask): differs in 0.14s
    V-EQUIV /body/4/for/body/11/reduce
    o[0,0,0,0] is valid at B=3,D=3,H=3,S=3 but depends on Pf[0,31], padded from outside its
    tensor, reaching a `reduce op: add` over rows with exp(-1*max(4 operands)), not 0
```

G1 and G2 were both clean on that spelling before; only a G4 difftest at a ragged shape found it.
It needs **no group reference**, which is why it reaches attention at all — provenance is a property
of the region's own index maps, so the undecidability that blocks equivalence proper (`exp(s−m)` vs
`exp(s)`, where either spelling would falsely reject the other) does not apply.

Two guards are what make this a check rather than a pad *ban*, and a reviewer's first question will
be exactly this: padding a **contracted** axis is correct and common, and both `qkv_proj` (`K == 40`
vs `tile.k` 32) and `norm_qkv`'s sum-of-squares verify as neutral. The soundness condition is pinned
by two tests **one word apart** — `op: max` silent, `op: add` reported — because softmax is
shift-invariant, so a contamination reaching the output only through a row max is deliberately not
reported.

**Stated limits, not papered over:** decided at one probed shape; `pad_neutral is None` means "not
checked", never "sound"; and **a wrong *scale* inside attention is out of reach of this and of
equivalence** — that one needed G4, and must not be read as covered.

### Three near-misses this session, all caught the same way

1. **A curation flattener nearly deleted the project's only block-level defect from its own summary
   table.** Deciding `own_binding` by testing whether the pinned `D` appeared in the shape string
   reported "6 pass, 0 mismatch, 0 refused" — because `qkv`'s `154x1024x3072` contains the literal
   while `attn`'s `2x16x77x64x2x2` expresses the *head* dimension. Fixed by reading the declared
   binding order from `task.yaml` and mapping by position, with a loud warning if counts stop lining
   up. **The tell was a convenient number that agreed with nothing anyone had measured by hand.**
2. **A source comment asserted a result silicon has not produced.** `templates.py` quoted the CPU
   model's 153,543 as the G4 measurement (it is 153,435) and stated "0 of 157,696 once this step is
   present" as measured fact — the fix's *prediction*, in the comment justifying the fix. Both are
   comments, so no test would ever catch them. This is the "admitted ≠ correct" failure the project
   exists to argue against, found inside our own tree.

The method was the same in both cases and is worth more than either fix: **someone compared a
generated summary against raw numbers they had read themselves.**

3. **A third, by the orchestrator, in a test written to pin a fix.** `kernel_doc_for_binding` injected
   a pin on the *graph*'s axis name into a fused group's document written in the GEMM's namespace —
   `assume: ['D == 1024']` against `params: ['K','M','N']` — so G1 rejected the whole workspace with
   `S-CAPABILITY: expression 'D == 1024' uses undeclared name(s) ['D']`. The fix was to drop a pin
   the document cannot declare (sound, not merely convenient: `K == 1024` already states the same
   fact in the namespace it *does* declare). The test written to pin that fix asserted the property
   over the **unfused** plan, where every shipped document already declares every name it pins — so
   **it passed with the fix removed.** A check reporting success without checking, in the test for a
   bug about exactly that. Caught by deleting the guard and re-running; it now exercises the fused
   group first and fails without the guard with the real message. **Rule adopted: a test written to
   pin a fix must be run once with the fix removed.**

### An out-of-bounds read that ran, was admitted, and nothing reported — now loud

**Not latent after all, and this is the sharpest single result we have for the paper's thesis.**
One committed document, `examples/qkv_proj.pkir.yaml`, lowers on *both* backends. Delete `pad: zero`
from its A-operand copy — which is exactly the committed mutant `m12-missing-pad` — and:

- **trn2: the emitted *body* is unchanged** — `mh, nh = min(BM, M - m0), min(BN, N - n0)` and
  `kh = min(BK, K - k0)` are emitted *unconditionally*, so the clipping happens whether or not the
  document asks for it. With G2 off, the executable body is AST-identical (1,347 chars, one
  docstring line differing), though `lowered_vs_control` still reads `differs`.
- **sm86: a literal out-of-bounds global load.**

**CORRECTION (2026-12-15).** An earlier version of this section said *"on Trainium the mutant is a
no-op"*. **That is false.** Measured on trn2: `m12` is **caught at G2 by `V-OOB`, exit 1, with a
witness byte-identical to sm86's**. The "no-op" claim was third-hand — it originated in a **comment
the sm86 backend generates about the Trainium backend**, i.e. generated text reported as a
measurement, and the orchestrator propagated it into this file and into the paper's input without
asking for its source. REPORT refused to publish it unsourced, which is the only reason it did not
ship. *Generated prose about another backend is not evidence about that backend.* Artifact:
`experiments/bug_injection/m12_cross_device.csv`, with the stated caveat that its rows come from
E3's `portable` arm — a plain `init --device trn2` fails at G1 for both arms and says nothing about
the mutant.

What survives: **the same deleted key is a clipped read on one backend and an out-of-bounds load on
the other.** What does *not* survive is "and trn2 says nothing about it" — trn2's G2 catches it
exactly as sm86's does.

**SECOND CORRECTION: this is evidence *for* the gate, not a defect in the IR.** An earlier version of
this section said that under "contract §3 (one document retargets with zero PKIR edits)" the
divergence is a defect **in the IR**. That attribution was wrong on three counts, and REPORT refused
to publish it rather than writing what the orchestrator asked for:

- **The citation does not support it.** The "zero PKIR edits" rule is `docs/portability-contract.md`
  §3 — but §3 is *"Placement becomes worker-generic"*, and the rule is about documents using only
  `default` **placement**. It is not a statement about memory semantics. (`agent-contract.md` §3 is
  "Block graph (input)", which is also unrelated.)
- **The IR specifies this construct unambiguously** — `pkir-spec.md:111`, "`pad: zero` makes
  out-of-extent source elements read as zero", repeated in §4's contract column and §8's "pads and
  masks never weakened". And it assigns the obligation to a gate: delete the key and **G2 `V-OOB`
  rejects on *both* backends with a byte-identical witness, same file, same line.** In a conforming
  pipeline the document never reaches lowering. **The backend divergence appears only when you switch
  off the gate the spec designates for exactly this obligation** — which makes it an argument for the
  gate stack, the inverse of what the retracted sentence claimed.
- **trn2 cannot carry a cross-backend conformance argument at all**: `pkir-spec.md` §4 marks every
  trn2 capability "pending — NKI lowering task" and says "no trn2 op is claimed in v0.1".

The mechanism sentence *was* verified before being kept, because "the language clips" and "the
backend ignores the flag" are very different claims and only the first is publishable:
`lowering/nki/tiled_gemm.py:21` documents `pad: zero` as "slice clipping: an out-of-extent element is
never read". That also explains the single differing docstring line — `tiled_gemm.py:412-414` selects
between two comment strings on whether `pad` was declared, so the emitter's *prose* changes while its
emitted body does not.

**And on sm86 that read ran and was admitted.** It did not fault, and whatever it read past the end
of `x` left the result inside G4's tolerance: in the `tests-only` arm `m12` is **admitted at G5,
exit 0**. The diagnostic set is byte-identical with and without the mutation — no new diagnostic, no
verdict change. An out-of-bounds read in a kernel that passes.

**Reported, deliberately not refused**, and the measurement decides it rather than taste: in the
`full` arm G2 `V-OOB` already fires, so a G3 refusal buys *nothing*; in `tests-only` it would pull one
of the three admitted kernels out of that column and rebook it as a harness **error** (`L-TEMPLATE` is
exit 2), damaging the headline result. So the warning is now the only signal that arm produces, and it
produces it without moving the arm's verdict. It is carried four ways: at the load, as a banner inside
`namespace {` (so `nvcc -ptx` keeps it), as a real `#warning` so **nvcc itself** reports it, and as
`unguarded_reads: [...]` in `lowered/<group>.json` — **written even when empty**, so a reader can tell
"checked, found none" from "never looked".

**The honesty property now holds end to end, and that — not the warning — is the deliverable.** All
five sm86 templates judge their own copies (`tiled_gemm`, `fused_norm_gemm`, `rmsnorm`, `sdpa`,
`split_merge`), so all six of the block's lowered artifacts carry `unguarded_reads` (all `[]`).
Before the port, **four of the six were silent**, which made an absent key ambiguous — *the property
is worth nothing while it holds for one template of five*. Each template supplies its own copies,
since only it knows which loop or grid index covers which axis, but the *decision* is one shared
function so the five cannot drift on what counts as an overhang.

Two structural findings came out of the port:

- **The gain vector is the *decidable* case, not the simpler one.** `rmsnorm` and `fused_norm_gemm`
  already *require* `assume: ["K == <length>"]` — the mean's divisor is a literal that is only sound
  while `K` is pinned — so the gain's axis is never undecided. Measured on `norm_qkv` with the gain's
  `pad: zero` deleted: `K == 1024` with `tile.k = 32` **proves safe**, `K == 1000` **reports** the
  24-element overrun. A pin introduced for arithmetic soundness turns out to buy decidability for an
  unrelated check.
- **A compound extent is declined by the lowering and decided by the gate above it — the layering
  works.** The block's `norm` region strides `ceil_div(B * S, tile.m)`; proving whether `B * S` can
  be a non-multiple of 64 needs shape bindings a template does not have, so the G3 warning says
  nothing. This looked like a coverage gap and is not: `V-OOB` reports **both** copies at G2, with
  the witness the template could not construct —

  ```text
  V-OOB /body/1/for/body/0/copy/src
    axis 0 upper bound 'bm*tile.m + tile.m' reaches 17600 against extent 17544
    at bm = 274, B = 136, S = 129
  ```

  `B * S = 17544`, not a multiple of 64. As shipped (padding present) the same region reports
  nothing, so the check discriminates rather than just firing. **The layer that holds the bindings
  decides what the layer that does not must decline.** Asserted as both halves of one test, so the
  division of labour cannot quietly become a hole.

  **So why keep the G3 warning at all?** Because the two layers cover different *gate
  configurations*, not the same one twice. Under `tests-only` G2 never runs, and the mutated region
  produces a diagnostic set byte-identical to the control's — no `V-OOB`. The emitted `#warning` and
  `unguarded_reads` are the **only** thing that arm says about a read leaving the tensor, and they
  say it without changing its verdict. The weaker configuration is also the one an outside reader is
  most likely running. That makes the warning's value conditional and specific rather than "defence
  in depth".

  One honest limit, measured: the **padded** compound case on `norm` reports `pad_neutral=None` —
  "not checked at this shape", never "sound". It is outside what the G3 warning covers, so it does
  not bear on the gap question, but "the layering covers it" must not be read more broadly than that.
  The other five regions do report pad-neutrality.

Reported only where the overhang is **provable**: the covering span must literally be
`ceil_div(<axis>, tile.<t>)` and the document must not `assume` the axis is a tile multiple —
`K % 8 == 0` does not license `K % 32 == 0`. `m11` reads *fewer* tiles and is not accused. The clean
path is **byte-identical** (`7e58cd27f888da60` holds), because the banner is inserted
post-substitution rather than templated.

`clip: true` is the v0.4 schema item (contract §10.7): clipping shortens a reduction's trip count and
zero-filling does not, so for a softmax denominator clip is right and zero-fill is wrong, while for a
GEMM operand tile zero-fill is right and clip is *unexpressible* — it would change `K`. **A flag
correct for one region shape and catastrophic for another cannot have a silent default.**

## Proposal audit (re-read 2026-12-15, `docs/proposal.pdf`)

**Re-audited against the PDF line by line on 2026-12-15 with everything else measured. Every §2
implementation item is built and every §3 measurement is taken.** One named item — Compute Sanitizer
— is blocked on a host-admin action on the collaborator's machine, and we now know the exact remedy.
**The paper's length is the only thing left between us and submission.**

Two things this pass turned up that were not on any list:

- **Fusion is verified correct on silicon — in every sweep SINCE `033005`, not in every sweep.** I
  wrote "every sweep" here and it was wrong. **The fused GPU test failed in four early sessions**
  (`024012`, `025134`, `030008`, `031003`), which I confirmed from the box's own `tests.log` archive:
  `FAILED tests/unit/test_fused_difftest.py::test_the_fused_kernel_matches_its_reference_on_the_gpu`
  in each. The skip-inventory argument below is still sound and the conclusion holds for current
  sessions — but it was derived twice from the *same two artifacts* (the skip mechanics and the
  current summary line) and **neither derivation looked at the historical logs. Two derivations from
  one artifact are one check**, which is the rule we had already written down, and this is the case
  where it bit.

  The skip inventory, which stands: the **only** mechanisms that can fire on a CUDA host are
  `test_fused_difftest.py:460` (`pytest.skip("CUDA is available here, so G4 runs for real")`) and
  `test_pipeline.py:53` (`skipif(torch.cuda.is_available())`) — **both no-GPU assertions that skip
  *because* a GPU is present** — and `importorskip("yaml")` never fires.

  **The mechanism makes the story better, not worse: the gate was wrong and the kernel was always
  right.** `max_abs_err` is **0.125 in the failing sessions and 0.125 in the passing ones — it never
  moved.** What landed between `031003` and `033005` is the derived per-pattern floor,
  `GROUP_ATOL[("rmsnorm","linear")] = norm_gemm_atol`, returning
  `(U16 + gamma_K(U32)) * max_ij sum_k |h_ik| |w_jk|` — Higham Lemma 3.1 applied to an operand
  rounded once *before* the dot product. A constant `ATOL` provably **cannot** bound a fused
  RMSNorm→GEMM: the error is proportional to a property of the *operands*, so a dot product whose
  terms cancel still carries their full quantization while `|ref_ij|` goes to ~0. The unfused GEMM
  needs no such term — its operands arrive from memory already in f16. **So the fusion the agent
  declines is precisely the one whose correctness a constant tolerance cannot judge**, which is a
  sharper point for E4 than "the fused move works."

  **This looks like tolerance-fitting and it is not — I checked the function rather than the
  argument.** `norm_gemm_atol(x, g, w)` takes **only the inputs**: no candidate output, no reference,
  no observed error anywhere in its three-line body. It returns the same bound whether the kernel
  produced 0.125 or 3.0. **A floor derived before the measurement and a floor chosen after it are
  different objects, and only the first can be quoted as a gate** — but the shape of the event
  invites the suspicion regardless, so the paper must phrase it so a sceptic can run that check.

  **One precision fix: the floor is not "0.3466 at K=1024". It is a function of the operands.**
  Five draws at K=1024 fixed give 0.3323 / 0.3353 / 0.3443 / 0.3475 / 0.3519, and the committed
  0.34661795 is that run's operands — so quote it as **~0.35 for these bindings**, never as a
  constant of K. But resampling is the weak demonstration, because a 1.06x spread can be waved off as
  noise. **Scaling is the strong one: hold K at 1024 and scale the weight operand.**

  ```text
  baseline 0.344299        w x2 0.688598 (2.0000)   g x2 0.688598 (2.0000)   x x2 0.344299 (1.0000)
                           w x4 1.377195 (4.0000)   g x4 1.377195 (4.0000)   x x4 0.344299 (1.0000)
                           w x8 2.754391 (8.0000)   g x8 2.754391 (8.0000)   x x8 0.344299 (1.0000)
  ```

  **Exactly linear in `w` and `g`, and exactly INVARIANT in `x`. The negative arm is the line to put
  in front of a reviewer, ahead of the linearity.** A bound that merely grew with every input could be
  any scaling artifact. One that scales exactly with the weight and the RMSNorm gain while being
  exactly unmoved by the activation is tracking **the specific quantity the derivation names** —
  `sum_k |h_ik| |w_jk|` with `h = rmsnorm(x, g)`, where the activation's magnitude is normalized away
  and the gain's is not. Almost any wrong formula fails that arm. **Three points make a line, one
  makes a coincidence, and a negative arm makes it a prediction.**

  (Also corrected: there are **22** gpu-marked tests across five files, not two — three `tests/gpu/*`
  files carry the marker as module-level `pytestmark`, which a grep counts once per file.)
- **Not every post-`033005` session is clean either, though none of the later failures is this
  test.** Over 26 sessions with a `tests.log`: **8 failing sessions, 4 before `033005` (all the fused
  test — one finding spanning four sessions, not four findings) and 4 at or after** (`041005`,
  `043008`, `044007`, `053008` — `test_harness_workspace.py`, `test_cli.py`, `test_rewrites.py`),
  carrying **6 distinct failing tests and 10 test-failures**, with **12 consecutive clean sessions
  since `053008`**. So "the fused test passes in every sweep since `033005`" is true; "every session
  since is 0 failed" is not. **I first wrote "six sessions" here, which is the distinct-test count,
  not the session count** — and "six sessions had failures" reads very differently in a limitations
  paragraph from "six tests failed across four sessions." Only the second is supported.
  (Also: `023650` reports **1** skipped where every later session reports 2 — it predates one of the
  two no-GPU assertions. So "2 skipped every session" would have been another wrong universal.)
- **The admitted G5 workspace is entirely unfused** — every group in `blkall/plan.yaml` is
  `pattern: single`. The headline block result exercises no fusion at all, which is consistent with
  E4 (the agent never wrote a `plan.yaml`) but should not be glossed over when the two are cited
  together.

| Proposal item | Verdict |
|---|---|
| §2(1) DeviceSpec `sm86` + `trn2` | ✅ |
| §2(2) PKIR + template lowerings to CUDA **and** NKI | ✅ |
| §2(3) agent action space: fusion plans, layouts, **gated rewrites** | ✅ — `graph/rewrites.py`, catalog `v0.yaml` has `fold_norm_gain` and `norm_as_row_scale` plus a layout set (`fold_attn_scale` **withdrawn**, no consumer). Both advertised fusions verified *reachable* by execution. |
| §2(3) spec-driven cost model | ✅ |
| §2(4) verifier: memory safety, race/deadlock, **equivalence** | ✅ — `V-OOB`, `V-RACE`/`V-DEADLOCK`, `V-EQUIV` |
| §3(1) block **correctness** at G4 on silicon | ✅ **12 of 12**, zero mismatched, real device oracle (`20261215-062004`) |
| §3(1) block latency vs eager / `torch.compile` / SDPA | ✅ **NOMAD column filled** — the all-bindings workspace is `admitted` at `timing` with cuda-event timing on a real device, in three sessions. Still no *whole-block* aggregate: `metrics.timing` is per region, so nothing here compares to the ~0.24 ms fused figures, and that limitation stays stated. |
| §3(2) gate study, ~10 mutants, tests vs verifier | ✅ 13 mutants |
| §3(2) …vs **Compute Sanitizer** | ❌ **blocked on a host-admin action, and the remedy is now known.** Not WSL2 and not our invocation: the tool names its own fix — `Failed to initialize WDDM debugger interface. Please run EnableDebuggerInterface.bat as an administrator`. That needs the machine's owner, with admin, on their own Windows host; it is reversible. **A second error line, `Device not supported`, may be independent**, in which case enabling the interface would not help — so any retry must report both lines, not just success. Fallback if declined: report the column unavailable with the tool's own string, which is what we do everywhere else. |
| §3(2) agent with vs without gates | ✅ 5/5 vs 0/5, p = 0.0079 |
| §3(3) portability / retarget cost | ✅ |
| §3(4) ablation kernel-only vs graph-level | ✅ **measured, and the null is reported as a null** — 6 rows on one start state, reconciled 6/6; `plan.yaml` written in **0 of 6**, Fisher p = 1.000; and a `max_tokens: 65536` probe shows **doubling the cap changes nothing** (2.2x tokens, identical outcome, failures move up to the new ceiling), which removes the budget confound rather than leaving it open |
| Scope: Trainium via simulator + NEFF, *on-device a bonus* | ✅ **bonus achieved** — real silicon |
| Stretch: on-device NKI runs | ✅ |
| Stretch: Volta gate | ❌ not started (unbudgeted) |
| Final report, ASPLOS acmart **5 pp.** | ⚠️ **~14,400 words ≈ 13 pp. — now the single gating deliverable** |
| **Artifact README / scripts** | ✅ `ARTIFACT.md` + `scripts/{hw_probe,repro_cpu,agent_dryrun}.sh`, claim→command→expected-output |

## Queued, gated — do NOT start before the above is closed

**`docs/refs/` survey (39 papers + annotated index).** Mine the reference store for ideas that buy a
real improvement for a *small* change, no restructuring. Gated by explicit instruction: only once
everything the proposal requires is done. The index already maps each paper to the spec anchors it
supports, so the survey starts from `docs/refs/index.md`, not from the PDFs.

**Two provenance gaps — ~~both being fixed~~ both CLOSED, verified at HEAD.** They were: a G4
*rejection* recorded `oracle: null`, because `check.py` attached the oracle on the admit path only
(exact at 14 of 14 records), so every `D-MISMATCH` behind the headline had no execution provenance in
its own artifact; and the agent runner wrote no `env.json`, so an agent session's code state was not
recoverable from its own artifacts. **Both are fixed:** `check.py:1018` now carries the oracle on the
reject path with the reason — *"the oracle belongs on the reject path more than on the admit path"* —
and `agent_ablation.py` writes a per-session `env.json`, which is why `env_gen2b.json` and
`env_mt65536.json` exist at all. **The paper should now state them as closed, not as open.**

## Done

| Item | One-liner |
|---|---|
| **Device-neutral schema (NEUTRAL)** | **The 73 original tests pass UNMODIFIED.** `trn2.yaml` is now writable at all — the portability claim is no longer false at the type level. |
| → sm86 cost numbers unchanged | `shared_bytes 37888`, `register_bytes 16384`, `occupancy_hint 2`. Guessed `or 48` occupancy default removed; absent inputs now yield `null`. |
| **`V-OOB` + `V-DEADLOCK` (VERIFIER)** | 19/19 new tests pass, verifier 209→634 lines. Closes 2 of the 3 promised verifier properties. |
| → honest limits recorded | `V-OOB` is "sound reporting, bounded completeness": exact for buffer indexing, a 27-shape-witness bug finder for tensor indexing. Not "sound for all static shapes". |
| **`trn2.yaml` + NKI GEMM lowering (TRN2)** | Same PKIR region lowers to CUDA on sm86 and NKI on trn2. 3 constants explicitly labelled `UNVERIFIED`; `cost.peak_flops` left **empty** because no clock could be sourced. |
| **Backend dispatch + NKI G3/G4/G5 (DISPATCH)** | `check --upto G5` admits on trn2: NKI source + real NEFF at G3, `nki.simulate` verdict at G4, estimated timing at G5. |
| → G4 pass independently re-verified | Claimed `max_abs_err 0.0625` at `atol=rtol=2e-2`: reproduced the magnitude regime, 94.7% of elements tolerate ≥ that. Legitimate. |
| **13 mutants + 4 experiment runners (MUTANTS)** | Manifest-driven, predictions written **ahead** of the run, with an `agreement` column recording the 4 disagreements rather than hiding them. |
| **Fused RMSNorm→QKV CUDA template (CUDA-FUSED)** | 9-step fused region, fp32 row statistic, `eps` inside the `rsqrt`, exactly one rounding to f16, fp32 wmma accumulate. All 6 emission modes compile: `nvcc -arch=sm_86 -ptx` exit 0. |
| → emitted CUDA proven unchanged | **I diffed it myself**: the legacy document's source hashes `7e58cd27f888da60` both before and after the refactor. The CUDA path demonstrably survived. |
| → template rigidity fixed | The matcher now accepts a **merged epilogue** (3 top-level steps as well as 4). The merged form is *cheaper*: 4,096 B of shared instead of 17,408 B, and one fewer block-wide barrier. |
| → G1/G3 shared-memory limits reconciled | Dynamic shared memory above 48 KiB, so `L-RESOURCE` now fires at G1's own ceiling (101,376 B). **No DeviceSpec change needed.** |
| → **never executed** | No GPU on this node. Both kernels' numerical correctness is **unproven on hardware**; no performance claim is attached. |
| G3 exit code now matches contract §6 | A post-G2 lowering failure returns **exit 2** (except `L-RESOURCE`). Verified on a real run: `L-TEMPLATE` → exit 2. |
| Agent loop works from an empty skeleton | **G0, G1, G2 admitted with 0 diagnostics each**, portable role-named tiers, `stages: 2`. Its G3 blocker is now fixed, so that schedule should reach G4. |
| Agent prompt + token budget fixed | Prompt never included `devicespec.yaml`; now 691→1,690 tokens (~$0.00003/call). `max_tokens` 4096→32768 — at 4096 this model returns reasoning with no content. |
| `AGENT_RULES.md` | No-SLURM rule + root confinement + ownership + no-faking. Fed to all 10 tracks. |
| `docs/portability-contract.md` | Frozen interface all tracks code against. Additive/aliased so the CUDA path survives. |
| Watchdog | Polls 3 min; alerts on ownership violations, frozen-file edits, test breakage; auto-pushes `PROGRESS.md`. |

## Experiment 2 — gate study (measured, `experiments/bug_injection/`)

13 mutants, run for real on this host. Predictions were written before the run.

| gates | mutants | caught | undecided | **admitted** |
|---|---:|---:|---:|---:|
| **full** | 13 | **12** | 1 | **0** |
| tests-only | 13 | 7 | 6 | 0 |

**5 of 13 are caught only with gates** (plan pattern, dropped barrier, missing store wait, missing
pad, missing mask); 3 more are caught *earlier*. The strongest row: **m04's lowered CUDA is
byte-identical to the control's**, so no execution-based gate can distinguish it *on any host* —
that upgrades "we couldn't test it here" to "a tests-only loop would admit it even with a GPU".

Four predictions disagreed with reality and are reported as findings: m12/m13 are caught *earlier*
than the midterm brief predicted (G2 `V-OOB`, not G4), m07/m08 *later* (G3, not G1 — two missing
static checks, routed to SDPA).

## Experiment 3 — portability (measured, achieved)

`experiments/portability/retarget_summary.csv`, sm86 → trn2, qkv_proj. Earlier I reported this as
achieved before it was; it now is, and the counting is done by hashing files, not asserted.

| arm | retarget cost | deepest admitted gate |
|---|---|---|
| `as-scaffolded` (device-keyed placement, physical tier names) | 2 files, 1 PKIR edit | G3 |
| `default-placement` | 2 files, 1 PKIR edit | G3 |
| **`portable`** (`placement: default` + role-named tiers) | **1 file (`devicespec.yaml`), 0 PKIR edits** | **G3** |

Two findings worth reporting rather than hiding:
1. **The sm86 scaffold is not portable** because it puts the accumulator in `tier: register`.
   trn2's register file is 256 B; the accumulator must live in PSUM (`accumulator` role).
2. `pad: zero` was wrongly gated at G1 (asked whether the copy engine zero-fills natively, should
   ask whether the backend can realize it). Fixed.

The one-PKIR-edit "authoring cost" rows are reported separately from retarget cost, not folded in.

## Provenance audit complete (GPU-LIAISON, 2026-12-15)

Systematic sweep of universal quantifiers in `report/main.tex` over sessions/directories/rows against
`gpu/out/` and `experiments/*/on-gpu/` artifacts. **Result: all 8 tested claims verify as EXACT.**
(The working report was written to `tmp/`, which is gitignored, so it is not pullable — the findings
that matter are in `docs/gpu-findings.md` §17 and here.)

**Key correction:** Column-name aliasing failure (§17 in `docs/gpu-findings.md`). Session provenance
stored as `git_head` in one table, `commit` in another. Union = 28 of 29 sessions (exception: 041620).
Instrument initially searched only `git_head` column, missed 4 sessions. Corrected by enumerating ALL
columns first, computing union. No paper defects found after correction.

**One verdict in that report is stale, not wrong:** it re-verified the old line 777 ("24 of the 29
record their commit") as EXACT against `compile_sessions.csv`. That sentence no longer exists — it
was my bad edit and I replaced it in `a4de0b4`. Taken as a statement about that one table it is true;
as a statement about the project it is the very error being corrected. Disregard it.

### ⚠️ "`norm` never timed" was false in seven places — it was timed every time, and we hid it

The absence sweep's one open item, and it turned out to be a real error **against our own evidence**.
`norm` carries a device `kernel_ms` in **all eight** of its `block_g5.csv` rows (4 sessions × 2
bindings), `timing_measured: true`, and it reproduces:

```text
D=1024   0.139930 -- 0.142909 ms   spread 2.130%
D=256    0.030586 -- 0.030618 ms   spread 0.103%
```

What `norm` has never had is a **`torch` reference**, so there is nothing to divide by: no speedup,
no geomean contribution. **A missing baseline is not a missing number.** The paper said "never
timed", "timed 0 of 4", "still untimed in every session" in seven places, and I repeated it in this
file and in three briefs.

`check_numbers.py` had the same split: the key read `"norm has never been timed"` while the
predicate tested for the absence of a *speedup*. **The predicate was right and the name asserted
something stronger and false** — the third time today a guard's prose and its code disagreed, and the
prose was always the wrong half. Both facts are now returned side by side so the distinction cannot
collapse again, and the two timing ranges are pinned at the precision the paper quotes.

**One knock-on, caught before it became a contradiction.** The paper calls `qkv`'s 0.4% band "the
tightest reproducing figure in this paper". `norm` at `D=256` reproduces to **0.1%** — tighter. The
claim was about a *speedup* and `norm`'s is a raw timing, so it was never wrong, but publishing
`norm`'s number would have made it read wrong. Scoped to "the tightest reproducing **speedup**",
which is what it always meant. **Adding a true number can falsify a neighbouring sentence that was
also true; the superlative is the thing to re-check whenever new evidence lands.**

**Also fixed: the liaison's §20 broke CI.** A ```python fence with aligned comments fails
`ruff format --check`, which runs over the whole repo including markdown — the trap `tmp/ci_gate.sh`
documents at the top. Re-fenced as ```text. The gate caught it before the push, which is what it is
for.

### ⚠️⚠️ E4 was citing an IMPOSSIBLE action as agent restraint — withdrawn from the paper

The body said: *"not one of the 96 runs wrote `plan.yaml` or `graph.yaml` … the agent did not merely
decline the one extra action — **it never touched the graph-level surface at all**."* And
`check_numbers.py`'s own docstring called the `graph.yaml` zero **"the stronger one."**

**Both had it exactly backwards.** `driver.py`'s write allowlist is
`^(plan\.yaml|kernels/[A-Za-z_][A-Za-z0-9_.-]*\.pkir\.yaml)$`. Proven by executing `parse_updates`:

```text
plan.yaml                   -> parsed OK
graph.yaml                  -> AgentError (ENDS THE RUN): "tried to write outside its workspace"
kernels/qkv_proj.pkir.yaml  -> parsed OK
```

**No number of runs could ever have produced a `graph.yaml` write.** That zero is guaranteed by
construction and says nothing whatever about what the agent chose. The zero that *is* evidence is
`plan.yaml`'s, because `plan.yaml` is literally the first alternative in the allowlist — the action
was reachable and went unused. **The half that read as the stronger finding was the vacuous half,
and it flattered us.**

Paper now withdraws the pairing explicitly rather than quietly dropping it, and says why. New
`_agent_write_allowlist` pins the asymmetry: `plan.yaml` reachable (so its zero is a measurement),
`graph.yaml` not (so its zero is a tautology), with `plan.yml` and `subdir/plan.yaml` as negative
probes so a future widening to something like `.*\.yaml` surfaces here instead of silently making
the null trivial for new paths.

**Two implementation notes worth keeping.** The guard reads the regex out of `driver.py`'s *source*
via `ast`, not by importing it — the first version imported it and errored, because
`check_numbers.py` runs where `nomad` is not installed; and **`driver.py` loads `.env` at import, so
a verification script must never import it.** A checker that reads secrets to check a regex has the
wrong dependency.

**How it was found:** GPU-LIAISON asked the right question — "what would distinguish *the agent never
wrote it* from *we never looked where it would have written it*?" — and proposed a positive-control
guard. Its three candidate fixes were all aimed at the tracking mechanism, which turned out to be
sound (`apply_updates` records every accepted path, no filtering; 64 runs wrote *something*, so the
column demonstrably works). One of its proposals — check `plan.yaml` is absent from the workspace —
would have been **actively wrong**: `plan.yaml` is present, created by the harness, as the 29
harness-created files already recorded here. **The right question found a real defect one level away
from where it was pointed.**

### ⚠️ E2's most load-bearing fact was unguarded: the control's admission

E2's per-mutant table is comprehensively pinned — all 13 rows, m11's `363,626` by equality, m05/m13
by *variability* rather than value (a docstring records that pinning those to numbers was "wrong in
kind" and had to be re-stamped twice). Class attribution checks out: 6 structural, 7 semantic, and
`class`/`named_class` agree across both files for all 13, with `named_class` a human label rather
than a competing taxonomy.

**What nothing pinned was that the unmutated control passes.** `m00-control-no-mutation` is
`admitted` at gate `timing`, `exit 0`, under **both** arms. Plenty guards its *identity* — excluded
from the 13, `m04` shares its digest, `m12`'s record is indistinguishable from it — and nothing
guarded its *outcome*.

**A gate stack that rejected everything would score 13 of 13 and be worthless.** "Caught 100%" is a
result only on condition that the control is admitted, so the condition belongs in a check, not in
the reader's trust. It is the experiment's false-positive arm, it has exactly one subject, and that
is probably why it reads as bookkeeping rather than as the control it is.

Now pinned per arm — **`full` is the arm that matters**, since `tests-only` skips G1 and G2 and so
says nothing about whether the static gates reject clean code — and the *gate name* is pinned too,
because `admitted` alone would be satisfied by a run that stopped early with nothing to say.

**And a reader auditing E2 from `summary.csv` cannot see any of this: that table has rows for
`structural`, `semantic` and `all`, and no `control` row at all.** The control's outcome exists only
in `mutants.csv`. That absence is itself pinned, so the summary growing a control row becomes a
visible event rather than a silent one.

Found by asking which claims the checker does **not** cover. Checker count 154 → 155.

### E1 appendix sweep: 10 of 12 claims were ALREADY pinned — the two that were not are now

Checking `check_numbers.py` before auditing (rather than after) paid off immediately: **10 of the 12
high-priority E1 claims already had guards**, several stricter than a hand check would have been.
`attn at D=1024` is pinned to `(min, max) == (0.5574, 0.8012)` by **equality**, specifically because
the paper once quoted "0.5574 and 0.6316" — the two *lowest* of four observations, understating our
own best by 27% in our favour. Equality on both bounds makes quoting any proper subset fail.

**Two gaps found and closed.**

1. **The baseline geomeans had no guard at all.** `baselines.csv` was declared in `_ON_GPU_FILES` and
   nothing computed anything from it, so `SDPA 1.7446×` and `torch.compile 1.8000×` were unchecked.
   Reproduced exactly over the 6 block shapes (3.18% apart, "about 3%" ✓, all rows `correct`/`ok`).
   **These matter more than their placement suggests: they are the denominator of the contribution.**
   A reader asks "faster than what?", and SDPA already being 1.74× eager is what sets the bar our own
   speedup clears. A *smaller* number here would flatter us, which is the direction an unguarded
   figure drifts. Pinned together with the shape count (a geomean is comparable only at equal
   coverage) and with `correct`/`status`, because **a mis-timed baseline reads as a result, not a
   bug** — it makes us look better.
2. **"8 rows in three of the four, 10 in `075008`" was only pinned structurally.** The old check said
   coverage *varies*; it passes on 8/9/9/11 as readily as on the real 8/8/8/10. Now the distribution
   itself is pinned as sorted counts — not keyed to `075008` by name, since which session is the
   generous one is not what the prose claims. Verified: three sessions time `attn/merge/out/qkv`, and
   `075008` adds `split`; `norm` is timed in none.

Checker figure count 153 → 154. Both new pins negative-tested, including that the coverage pin now
fires on 8/9/9/11.

**I also told the liaison `check_numbers.py` was "a 160-line file". It is 3,868 lines**, and the
report came back repeating my number. A wrong fact handed to a subagent comes back as corroboration.

### Appendix sweep (GPU-LIAISON, same day): 7 claims tested, 0 defects — and the one "PARTIAL" was a false alarm

Tested: the E2 summary cells (full 13/13 caught / 0 admitted; tests-only 10 caught / 3 admitted), the
`agentcontrasts` mode and device cells, the qkv range `1.096--1.127`, and the block G4 `12 of 12`.
All exact. **Coverage is thin — 7 of the 163 quantifiers it enumerated** — so this closes nothing but
the highest-priority table cells.

**The `agentcontrasts` column discrimination is the valuable part, and it is a near-miss worth
keeping.** Those cells count the `admitted` column, not `deepest_gate_admitted`. Verified myself over
the 56 v2 rows:

```text
                 admitted      deepest_gate_admitted == G3
graph             18/24                  21/24
kernel            23/32                  24/32
sm86              24/27                  27/27     <-- would read as a PERFECT score
trn2              17/29                  18/29
```

The paper is right on all four. But `sm86` under the wrong column is **27 of 27**, and a reader who
recomputed it that way would find a flawless device result and conclude we understated ourselves.
**Two columns that both mean "how far did it get" are not interchangeable, and the one that flatters
you is the one you will reach for by accident.**

**The PARTIAL on `tab:agent` (`full 5/6`, `tests-only 0/6`) is EXACT, and already guarded.** It was
reported as unverifiable because `agent_g5.csv` holds 15 rows and "doesn't show the denominator."
Both halves are recoverable:
- The **numerator** is in that same file — 15 rows is **5 distinct runs** (`graph/full`, seeds 1, 2,
  3, 5, **6**; seed 4 absent) × 3 shapes. Counting rows instead of runs is what hid it.
- The **denominator** is in `gpu/out/20261215-041620-*/agent/ablation.csv`, which **is committed**:
  12 rows, 6 per arm, one no-document run per arm. `full` → 5 of 6 admitted, `tests-only` → 0 of 6.
- `check_numbers.py` has pinned both all along as `((5, 6), (0, 6), 0.01515)`, plus the
  no-document-excluded sensitivity version `((5, 5), (0, 5), 0.00794)`, reading that directory
  through the declared `_SESSION_DIRS` mechanism.

**So "not curated into `experiments/`" was treated as "not verifiable", and `gpu/out/` is in the
repo.** Third instance in a row of the same single-table reflex. Standing rule: **before calling a
figure unverifiable, check the guard — `check_numbers.py` may already read the artifact you think is
missing.**

**And one thing I checked myself because it looks like a miscount and is not.** `block_g4.csv` holds
**five** sessions, but the paper says "all **four** sessions that have run that stage
(`072005`--`075008`)". The discriminator is `workspace_kind`: `062004` has 24 **per-binding** rows and
**zero all-bindings** rows, while each of the four later sessions has exactly 12 all-bindings rows.
The stage in question is the all-bindings workspace, which `062004` never ran, so excluding it is
correct. Verified: 48 all-bindings rows over 4 sessions, every outcome `pass`, **0 mismatched**, 12
distinct region×shape pairs per session. **A session present in a table is not a session that ran the
stage the table's other rows describe** — the same shape as "a session that skipped a stage is not a
session that passed it", one column over.

## GPU box handoff (`gpu/`)

Everything the agent on the RTX 3070 needs. It **runs**; it does not edit code.

| File | What it is |
|---|---|
| `gpu/README.md` | Its brief: current stage, the rules, which paths it may push, what each stage does. Status block refreshed on every poll. |
| `gpu/run_gpu.sh` | The runner. 8 stages, `--only` to select. Never stops on the first failure; a stage that cannot run is `skipped` **with the reason**. |
| `gpu/_gates.py` | G0→G5 per task, read from `diagnostics/latest.json` — the first real G4 difftest and G5 timing. |
| `gpu/out/<run>/` | Results: `summary.csv`, `REPORT.md`, `env.json`, one log per stage. Scratch workspaces under `work/` are gitignored. |
| `gpu/REQUESTS.md` | Where it files code-change requests instead of editing. I read it on every poll. |

It may push **`gpu/` and nothing else** — disjoint from every track, so no collisions.
Verified on this box: the runner degrades honestly with no GPU (`cuda_available=no`, GPU stages
`skipped` with reasons) and `_gates.py` reports `deepest_admitted=G3`, G4/G5 `D-UNAVAILABLE`.

## Next up

| Item | Est | One-liner |
|---|---|---|
| Layout regions (QKV split / merge) | 4 h | Clears 2 of the 4 `S-UNSUPPORTED` regions in the attention block. |
| `Diagnostic.hint` on `L-*` codes | 30 min | `LoweringError` has no `hint` field, so lowering repair guidance has to hide in `message`. |
| Portable *fused* region | 3 h | The fused document passes G1 on sm86 only (register-tier intermediates vs trn2's 256 B). |
| Artifact README | 1 h | Reproduction steps for every table. |

## Deferred (proposal permits; cut line)

| Item | One-liner |
|---|---|
| Symbolic equivalence (`V-EQUIV`) | Falls back to static + differential checks, as the proposal allows. |
| Parameter-valued `elementwise` operand | `mean(x²)` divides by `K`; v0.2 cannot name `K`, so the fused region is shape-pinned by an `assume` emitted as a `TORCH_CHECK`. |
| On-device Trainium execution | `nki.runtime` won't bind system `libnrt`. User handling separately. |

## Blocked / risks

| Item | One-liner |
|---|---|
| No NVIDIA GPU on this node | CUDA path is source+PTX only here; all 31 latency rows are `unavailable` **with a reason**, zero interpolated numbers. G4/G5 wait for the sm86 box. |
| GPU and Trainium are exclusive nodes | Cannot measure both in one session; every runner is non-interactive. |
| **Auto-push rebase stranded work once — fixed** | At 08:08 `pull --rebase --autostash` on a dirty tree failed to re-apply its autostash, so one track's edits sat in `stash@{0}` looking lost. **Nothing was actually lost** — restored and verified, 257 tests green. The push now **commits before pulling**, and shouts if a stash is left behind. |
| Duplicate gate study in `experiments/bug_injection/` | Hemank's `mutants.py` (16 mutants, compute-sanitizer, `--repeats`) and our `run_study.py` (manifest, written-ahead predictions, control row) answer the same question. **Complementary, not redundant** — clean merge is to drive his sanitizer/repeat logic from `mutants/manifest.yaml`. Needs a human call. |
| Tree-wide lint drifts while tracks are mid-edit | Transient `E501`s appear in files being actively written. Each track must leave `ruff check src tests` clean before handing back. |
| **A pinned document cannot produce a NEFF** | Known, not fixed. A NEFF is traced at a fixed shape, where a per-binding pin is false, so tracing stops at `L-COMPILE: assume violated: K == 1024` before G4. Found while demonstrating per-binding selection on trn2; the demo used a GEMM and patched `find_compiler → None`, which makes the host look like `L-TOOLCHAIN` — a first-class state, so nothing was faked. Real bug, no live owner, **not** on the proposal's critical path. |
| **`nomad scaffold <group>` overwrites a pinned document** | On a multi-document group it writes the unpinned symbolic document to `group.pkir`, clobbering the first pinned one. It then **fails selection loudly**, so it is a wart rather than a correctness hole. `cli.py` is orchestrator-owned and deliberately **not** being touched until E4's matrix is written — see the scaffold freeze above. |
| **Six instances of "a part works ≠ the path works"** | A committed module read as wired (`split_merge.py`); a function at HEAD read as called (`kernel_doc_for_binding`, tests-only); a G3 admission read as G4-runnable (contract §9b); a stage body tested without its wrapper (`block_binding` under `set -u`). The whole-block G4 row has now taken **seven attempts, failing in a different place each time**. The standing countermeasure: test the *path*, with the real wrapper and a stubbed leaf, not the component. |
