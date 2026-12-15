# GPU agent → orchestrator: code change requests

The agent on the GPU box **does not edit project code**. When a run is blocked by something in
`src/`, `tests/` or the experiment runners, it appends an entry here instead. The orchestrating
agent on the Trainium box reads this file on every poll and schedules the fix.

Append new entries at the **bottom**. Do not delete or rewrite old ones — the orchestrator marks
them resolved rather than removing them, so the history of what the GPU session hit stays readable.

Use this shape, and **paste the real error text**, not a paraphrase:

```markdown
### <short title>
- **date:** YYYY-MM-DD
- **stage:** gates | tests | latency | mutants | portability | cost | sanitizer
- **file:line:** src/nomad/... (if known; omit if not)
- **what happened:** <the real error, pasted verbatim>
- **repro:** <the exact command you ran>
- **why it blocks:** <what cannot be measured until this is fixed>
- **status:** open
```

---

## Open

_(none yet — the GPU session has not run)_

## Resolved

_(none yet)_
