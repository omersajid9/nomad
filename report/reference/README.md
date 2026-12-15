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
trim removes *prose*, never a result: no number, table, figure or citation is dropped, so
`check_numbers.py` must stay at its full count across the trim. If it ever disagrees, the trim broke
something and this file is the thing to diff against.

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
