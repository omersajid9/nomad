# Reference copy: the untrimmed report

This directory holds the report **as it stood before the page trim**, so any claim, number or
paragraph that the trim removed can be recovered and re-checked at any time.

| file | what it is |
|---|---|
| `main_6pp_full.tex` | `report/main.tex` at `sha256:c550f093603d40f1`, **body 6 pages**, 28 pages total |
| `main_6pp_full.pdf` | that source rendered by `report/build_pdf.sh` (tectonic 0.17.0) |

At the moment it was taken, that source was green on every gate we run:

```text
check_numbers.py            168/168, both --source experiments and --source results
ruff check . / format       clean
pytest -m "not gpu and not nki"   562 passed, 92 deselected
build_pdf.sh                28 pages, BODY_PAGES 6, 0 undefined refs,
                            0 unresolved cites, 0 overfull hboxes
```

## Why it exists

The proposal states a **5-page body**; this copy is the 6-page version that preceded the cut. The
trim removes *prose*, never a result: no number, table, figure or citation is dropped.

**`check_numbers.py` cannot enforce that, and it is worth being exact about why.** It verifies 168
figures against artifacts but *deliberately does not parse the paper* — it compares artifacts to a
transcription held inside itself. Deleting a number from `main.tex` therefore leaves it green. That
is the right design for every other kind of edit, and it is exactly the wrong safety net for a trim.
So the trim is guarded three ways instead:

| failure mode | what catches it |
|---|---|
| a result silently deleted | `report/trim_guard.py`, which diffs every numeric literal in the paper |
| a `\ref` left dangling by a cut label | `build_pdf.sh` → `undefined_refs` must stay 0 |
| a citation orphaned by a cut `\cite` | `build_pdf.sh` → `unresolved_cites` must stay 0 |

`trim_guard.py` was falsified before being relied on: removing `154.875` from the paper made it exit
1 and name the line. If a number does leave the paper, that is allowed — what is not allowed is it
leaving without the author noticing, and this file is what to diff against when one does.

## What the trim actually did

The body went from **6 pages to 5** (32,553 → 27,000 source characters, a 17% cut) with every gate
still green. `trim_guard.py` reports exactly **two** numbers gone from the paper, both deliberate:

| gone | why it is not a lost result |
|---|---|
| `1.11` | a rounding *boundary* in a sentence about digits ("the median crossed the 1.10/1.11 boundary"), never a measurement |
| `9805` | replaced by the floor **"over 9,800"**, because the true count drifted 9805 → 9839 within a day on our own test additions; 9839 is stamped in the checker |

Nothing else left. Where a paragraph was cut from the body it was **moved into the matching
appendix**, not deleted — the `graph.yaml` withdrawal, the JAXBench figures, Host B's session
provenance, E1's coverage history and the `D=256` detail, E4's re-run account, E2's per-gate
attribution history, the retry-policy caveat, and the `m00` control's rationale all now live in the
appendix sections that already carried their experiment. Two were caught by checking rather than by
assumption: the E4 re-run detail and the session id `071008` were cut with a forward reference to an
appendix that did not yet contain them, and both were written in before the commit landed.

### The follow-up round, and the one thing no gate caught

Reading the *trimmed* body afterwards found a regression none of the gates could see. E1 had been
compressed to "spanning 0.8132--0.8542, and so does `attn`", which can be read as `attn` sharing
that band — a claim the paper does not make. Every number in it was present and correct, so
`trim_guard.py` was green and `check_numbers.py` was green, and the sentence was wrong anyway.
**A number guard cannot check a predicate.** It now reads "`attn` stays below 1.0 there in all eight
too".

That fix cost one typeset line and put the body back on 6 pages, with page 6 holding nothing but the
acks block. It was reclaimed from Related Work and the Conclusion by shortening phrasings only — no
claim, number or citation was dropped, which is why the two-number table above is still complete.
Worth recording: **reflowing source lines does not move the page count.** Two rounds of rewrapping
netted −7 characters and changed nothing; only removing words worked.

## Rebuilding it

`build_pdf.sh` renders `report/main.tex` by name and copies nothing else, so building this copy
means putting it there first. Do that on a scratch branch or a copy of the tree, never over a
working `main.tex`:

```sh
cp report/reference/main_6pp_full.tex report/main.tex   # only on a throwaway tree
bash report/build_pdf.sh
```

To read it instead, open `main_6pp_full.pdf` directly — it is the rendered output, committed so that
no rebuild is needed to see what was there.

## Diffing a trimmed paragraph back

```sh
diff -u report/reference/main_6pp_full.tex report/main.tex | less   # everything the trim changed
git log --oneline -- report/main.tex                                # the trim commits themselves
```
