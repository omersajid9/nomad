"""The agent loop around the harness CLI, with a deliberately small file-update protocol.

The agent never writes Python, CUDA or NKI: it returns YAML patches for `plan.yaml` and
`kernels/*.pkir.yaml`, and the harness runs the gate stack. This keeps the same driver usable with
any OpenAI-compatible endpoint. `nomad agent` defaults to OpenRouter and
`deepseek/deepseek-v4.1-flash-1214`; a local endpoint can still be selected explicitly.

Response format (one or more blocks):

    ### FILE: kernels/qkv_proj.pkir.yaml
    ```yaml
    pkir: 0
    ...
    ```

`render_prompt` is deterministic and bounded: graph, catalog, plan, kernels and the latest
diagnostics. An unsafe path is an agent error, never a silent edit. A reply that cannot be turned
into an update at all (empty content, a non-JSON body, unparseable YAML, no file block) costs a
**retry** rather than ending the run; see `run_agent` and `MAX_RETRIES`.

Comparability, because this file's digest is a recorded experiment variable
---------------------------------------------------------------------------
`experiments/ablation/agent_ablation.py` stamps every row with `driver_sha256`, the first 16 hex
digits of this file's SHA-256, precisely so two arms can be checked for comparability. Every T8/T9
agent run was measured at `a913070cbb60e2fa`, which is this file **without** the retry policy
below. Any edit here - including that one - changes the digest, so runs made with a different
digest **cannot be pooled with T8/T9**: a retried run makes more model calls per step than those
rows did, which moves `api_calls`, every token column and both cost columns. Report any experiment
that uses a new digest as a new experiment, and do not re-stamp or re-interpret a committed CSV.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from nomad.harness.check import run_check
from nomad.harness.workspace import log_event, read_state
from nomad.pkir.models import STEP_KINDS

_UPDATE = re.compile(
    r"^###\s*FILE:\s*(?P<path>[^\s`]+)\s*$\n```(?:yaml|yml)?\s*\n(?P<body>.*?)^```",
    re.MULTILINE | re.DOTALL,
)
_ALLOWED = re.compile(r"^(plan\.yaml|kernels/[A-Za-z_][A-Za-z0-9_.-]*\.pkir\.yaml)$")

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"

#: Default bound on *extra* model calls per repair step when a reply cannot be used at all.
#:
#: Two, so a step costs at most three calls and a run at most `max_steps * (1 + max_retries)`.
#: Defensible from the measured per-call rate of the abort this absorbs, which is one empty
#: completion per call, roughly independently: `experiments/ablation/ablation.csv` is 26 of 184
#: calls (p = 0.141) and `ablation_block.csv` is 12 of 22 (p = 0.545). Two retries take the
#: probability that a *step* is lost from p to p**3 - 14.1% to 0.28% on `qkv_proj`, and 54.5% to
#: 16.2% on `attention_block` - while the *expected* cost multiplier is only 1 + p + p**2, i.e.
#: 1.16x and 1.84x, far below the 3x worst case.
#:
#: State the limit plainly, because the cap is a knob a result may turn on: on `attention_block`
#: two retries do **not** close the seam. 16.2% per step is ~65% over six steps, and closing it to
#: 5% there would need four retries (5x worst-case spend). Two is where the recovery-per-dollar
#: stops being steep, not where the problem ends; report the value used, and if a run is decided
#: by it, report that too. It is a parameter and not a constant because the right value is a
#: property of the model being driven, which is a measurement rather than a default.
MAX_RETRIES = 2

#: What a reply with content but no `### FILE:` block is recorded as. Kept as `run_agent`'s own
#: `no-updates` terminal status once the retries are spent, rather than promoted to an exception.
NO_UPDATES_REASON = "the reply contained no `### FILE:` block"


def _load_local_env() -> None:
    """Load a git-ignored .env from the current workspace, without overriding real env vars."""
    if os.environ.get("NOMAD_NO_DOTENV") == "1":
        return
    candidates = (Path.cwd() / ".env", Path(__file__).resolve().parents[3] / ".env")
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


class AgentError(RuntimeError):
    """The model did not produce a usable, safe update."""


class UnusableCompletion(AgentError):
    """A reply that could not be turned into an update, in a way another call might fix.

    Split out of `AgentError` so `run_agent` can re-call on exactly this class while everything
    else still ends the run on the first occurrence. Deliberately **not** in it: a request-level
    failure (no API key, HTTP 401/402/429, a socket timeout), because a re-call spends money or
    wall clock without changing the answer and a rate limit needs backoff rather than a retry; and
    a path outside the workspace, because that is a safety refusal and must stay loud.

    `kind` is the short machine-readable shape, written to `log.jsonl` so a reader can tell why
    each retry fired:

      * ``empty-content``     - `choices[0].message.content` is empty: the reasoning-only abort
        that ended every T8/T9 run which produced a document at all, and 12 of the 12
        `attention_block` runs (26 of 184 `qkv_proj` calls, 12 of 22 block calls).
      * ``malformed-body``    - the HTTP body was not JSON at all. This, not an empty completion,
        is what T9 `tests-only` s6 hit (`Expecting value: line 5 column 1`), with zero API calls
        and zero submissions recorded - its `L-UNSUPPORTED` "body declares no steps" is the
        untouched `start=scratch` scaffold (`body: []`) being probed, not model output.
      * ``malformed-choices`` - JSON, but without the `choices[0].message` the API promises.
      * ``invalid-yaml``      - content present, but a file block YAML cannot parse.
      * ``no-updates``        - content present, but no `### FILE:` block in it.
    """

    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind
        #: Retry records that preceded this failure, attached by `run_agent` before it re-raises
        #: so the history is not lost with the exception. The same records are in `log.jsonl`.
        self.retries: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class Update:
    path: str
    text: str


@dataclass(frozen=True)
class AgentRun:
    status: str
    steps: int
    tokens: int | None
    report: dict | None
    files: tuple[str, ...]
    #: Extra model calls spent on unusable replies, and the `kind` of each in the order they
    #: fired. `retries == 0` is a run that got a usable reply on every first attempt, which is
    #: what distinguishes it from one that needed three attempts. The per-attempt detail (step,
    #: attempt number, reason text) is in the workspace's `log.jsonl` as `agent-attempt` records,
    #: which are written as they happen and so survive a run that dies on the last attempt.
    retries: int = 0
    retry_kinds: tuple[str, ...] = ()


def _read(path: Path, *, limit: int = 120_000) -> str:
    text = path.read_text(encoding="utf-8")
    return text if len(text) <= limit else text[:limit] + "\n... [truncated]\n"


PKIR_CHEATSHEET = """\
A PKIR document is tile-level dataflow. Required top-level keys:
  pkir: 0 · kernel · params · assume · tensors · tile{m,n,k} · grid{bm,bn} · roles · buffers
  · placement · body

tensors:  NAME: {shape: [exprs], dtype: f16|f32, out: bool}
roles:    NAME: {kind: move|matrix|vector}
buffers:  NAME: {tier: <role or device tier name>, shape: [exprs], dtype: f16|f32,
                 stages: int (optional), stride: [exprs] (optional)}
placement: {<device name> or `default`: {workers: int, specialize: bool,
                                         worker_tile: {unit: [m, n]}}}

Buffer `tier` should use a PORTABLE ROLE so one document targets every device:
  global | scratch | accumulator | register
(`accumulator` is where a matmul accumulator must live; see
capabilities.matmul.accumulate_in in the devicespec below. Legacy device-specific tier
names like `shared` also parse, but they do not retarget.)

body is an ordered list of steps. Allowed step kinds: __STEPS__
  fill:        {role, dst, value}
  copy:        {role, src, dst, pad: zero?, async: bool?, cast: f16?, mask: bool?,
                wait: [slots]?, signal: [slots]?}
  for:         {var, trips, body: [steps]}
  matmul:      {role, acc, a, b, transpose_b: bool?, wait: [...]?, signal: [...]?}
  reduce:      {role, src, dst, op: add|max, axis: row|col, init: float?}
  broadcast:   {role, src, dst, axis: row|col}
  elementwise: {role, src, dst, op: exp|rsqrt|mul|add|sub|div|scale|max, operand: ref|float?}
  layout:      {role, src, dst, kind: split|merge|transpose, parts|axis|perm}

Slices are affine, and **every slice must be a QUOTED YAML string**. A slice contains `: `
(colon-space), which YAML reads as a mapping key, so an unquoted slice is a parse error -
this is the single most common way a submission is thrown out before any gate runs:

  src: "X[bm*tile.m : bm*tile.m + tile.m, kt*tile.k : kt*tile.k + tile.k]"   # correct
  src: X[bm*tile.m : bm*tile.m + tile.m]                                     # PARSE ERROR

Quote every `src`, `dst`, `a`, `b` and `acc` value. A staged buffer is indexed `"A[kt]"`.
Rules the gates enforce:
  - a copy's src and dst must move the SAME rectangle (extents from `shape`, not `stride`);
    `pad: zero` / `mask: true` change which values move, never the size.
  - every read waits `full`, every write waits `free`; an async copy must `signal` the slot
    it fills, and a matmul must release `free`. A wait nothing signals is a deadlock.
  - buffer footprints must fit the tier capacity in the devicespec below.
  - `exp`/`rsqrt` and `reduce` require the device to declare that capability.
"""


def render_prompt(run_dir: str | Path, *, gate: str = "G1", steps_left: int | None = None) -> str:
    """Build the next prompt from the workspace's read-only inputs and current submission.

    Static, identical-every-step context (instructions, schema, task, graph, catalog,
    devicespec) is emitted FIRST so a provider can prefix-cache it; the volatile parts
    (plan, kernels, diagnostics) come last. Input is ~11x cheaper than output on the
    default model, so the device facts and the schema are included in full: the agent
    cannot satisfy capacity, capability or placement checks without them.
    """
    run_dir = Path(run_dir)
    task = _read(run_dir / "task.yaml")
    graph = _read(run_dir / "graph.yaml")
    catalog = _read(run_dir / "catalog.yaml")
    device = _read(run_dir / "devicespec.yaml")
    plan = _read(run_dir / "plan.yaml")
    kernels = []
    for path in sorted((run_dir / "kernels").glob("*.pkir.yaml")):
        kernels.append(f"### FILE: {path.relative_to(run_dir)}\n```yaml\n{_read(path)}```\n")
    latest = run_dir / "diagnostics" / "latest.json"
    diagnostics = _read(latest) if latest.is_file() else "none yet"
    budget = f"\nYou have {steps_left} step(s) left." if steps_left is not None else ""
    cheatsheet = PKIR_CHEATSHEET.replace("__STEPS__", ", ".join(sorted(STEP_KINDS)))
    return f"""You are the NOMAD kernel agent. Your job is to make the submission pass gate {gate}.

Edit ONLY `plan.yaml` and `kernels/*.pkir.yaml`. Never edit `task.yaml`, `graph.yaml`,
`devicespec.yaml` or `catalog.yaml` - they are hashed and the harness will refuse the run.
You never write CUDA, NKI or Python; the harness owns all code generation.

Reply with ONLY the files you actually changed, each as:
### FILE: <relative path>
```yaml
<the complete file>
```
Do not re-emit a file you did not change. Do not add prose outside the fences.
Target gate: {gate}. Gates stop at the FIRST failure, so if diagnostics are present, fix
the first one.{budget}

## PKIR reference
{cheatsheet}
## task.yaml
```yaml
{task}```

## graph.yaml
```yaml
{graph}```

## catalog.yaml
```yaml
{catalog}```

## devicespec.yaml (read-only device facts: tiers, capacities, capabilities)
```yaml
{device}```

## plan.yaml
```yaml
{plan}```

## kernels
{kernels}
## latest diagnostics
```json
{diagnostics}```
"""


def parse_updates(text: str) -> list[Update]:
    """Parse and validate file blocks.

    An unsafe path raises `AgentError` and ends the run. A non-YAML block raises the retryable
    `UnusableCompletion` subclass instead: both are still agent errors and both still refuse the
    edit, but one of them is worth asking again for.
    """
    updates: list[Update] = []
    for match in _UPDATE.finditer(text):
        path = match.group("path").strip()
        if path.startswith("/") or ".." in Path(path).parts or not _ALLOWED.fullmatch(path):
            raise AgentError(f"agent tried to write outside its workspace: {path!r}")
        body = match.group("body")
        try:
            yaml.safe_load(body)
        except yaml.YAMLError as exc:
            raise UnusableCompletion(
                f"agent returned invalid YAML for {path}: {exc}", "invalid-yaml"
            ) from exc
        updates.append(Update(path, body if body.endswith("\n") else body + "\n"))
    return updates


def apply_updates(run_dir: str | Path, updates: Iterable[Update]) -> tuple[str, ...]:
    """Write validated updates atomically enough for a single-writer workspace."""
    run_dir = Path(run_dir)
    written: list[str] = []
    for update in updates:
        target = run_dir / update.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.parent.is_relative_to(run_dir):
            raise AgentError(f"agent path escaped the workspace: {update.path!r}")
        target.write_text(update.text, encoding="utf-8")
        written.append(update.path)
    return tuple(written)


def _attempt(
    complete: Callable[[str], str], prompt: str
) -> tuple[list[Update], UnusableCompletion | None]:
    """One model call, classified. A usable reply returns its updates and no error.

    "No file block" is returned as an error object rather than as an empty list so the retry loop
    has one predicate - "this call produced zero usable updates" - instead of two.
    """
    try:
        updates = parse_updates(complete(prompt))
    except UnusableCompletion as exc:
        return [], exc
    if not updates:
        return [], UnusableCompletion(NO_UPDATES_REASON, "no-updates")
    return updates, None


def _updates_with_retries(
    run_dir: Path,
    complete: Callable[[str], str],
    prompt: str,
    *,
    step: int,
    max_retries: int,
    token_counter: Callable[[], int | None] | None = None,
) -> tuple[list[Update], list[dict[str, object]]]:
    """One repair step's model call, re-called up to `max_retries` times on an unusable reply.

    The retry re-sends the **identical** prompt. Nothing was written, so nothing about the
    workspace changed, and appending a "you returned nothing, try again" nudge would introduce a
    second prompt variant that is confounded with the retry itself - the whole point of this change
    is to move exactly one variable.

    **Every** attempt is logged, not only the failed ones, because the question a reader asks of
    this record is "what did a *successful* step cost", and answering it needs the tokens of the
    attempt that worked as well as of the ones thrown away. One `agent-attempt` record per model
    call, with no exceptions - including a call that failed in a way this policy will *not*
    re-call, which is recorded with `kind: not-retryable` - carrying `step`, `attempt`, `ok`,
    `kind`, `reason`, `retrying`, `tokens`, `tokens_total`.

    `tokens` is that one attempt's own spend, taken as the difference of the completer's running
    total across the call, so a discarded attempt is billed in the artifact exactly like a kept
    one. It is `null` when no `token_counter` was given, and `0` for a `malformed-body` attempt,
    where the provider returned no parseable `usage` object to read - that zero is the absence of
    the provider's number, not a claim that the call was free. Cost is deliberately *not* computed
    here: the driver does not know the rates, and the two cost columns in `experiments/README.md`
    §6 disagree by design. Tokens per attempt times the runner's own rates is the honest route.

    Returns the step's updates and one record per retry that fired. On exhaustion the terminal
    behaviour is exactly what it was before this policy existed: the last failure is re-raised,
    except `no-updates`, which stays `run_agent`'s own `no-updates` status. `max_retries=0`
    therefore reproduces the pre-retry loop call-for-call.
    """
    retries: list[dict[str, object]] = []

    def record_of(
        attempt: int,
        *,
        kind: str,
        reason: str,
        retrying: bool,
        before: int | None,
        after: int | None,
    ) -> dict[str, object]:
        spent = (after - before) if isinstance(before, int) and isinstance(after, int) else None
        return {
            "step": step,
            "attempt": attempt,
            "ok": not kind,
            "kind": kind,
            "reason": reason[:300],
            "retrying": retrying,
            "tokens": spent,
            "tokens_total": after,
        }

    def log(record: dict[str, object]) -> dict[str, object]:
        # Appended before the retry and before any re-raise, so the history is on disk even when
        # the run dies right here - which is how every T8/T9 agent run ended. `cmd` is new, so
        # existing readers (which select `cmd == "check"`) are unaffected by these records.
        log_event(run_dir, {"cmd": "agent-attempt", "exit": 0 if record["ok"] else 1, **record})
        return record

    while True:
        attempt = len(retries) + 1
        before = token_counter() if token_counter else None
        try:
            updates, error = _attempt(complete, prompt)
        except AgentError as fatal:
            # A failure this policy will not re-call (a path escape, a rejected key, a dead
            # socket) still made a call that was billed, so it still gets a ledger record: one
            # `agent-attempt` per model call, with no exceptions, is what makes the record
            # reconcilable against the provider's own `api_calls`.
            after = token_counter() if token_counter else None
            log(
                record_of(
                    attempt,
                    kind="not-retryable",
                    reason=str(fatal),
                    retrying=False,
                    before=before,
                    after=after,
                )
            )
            raise
        after = token_counter() if token_counter else None
        exhausted = error is not None and len(retries) >= max_retries
        record = log(
            record_of(
                attempt,
                kind=error.kind if error is not None else "",
                reason=str(error) if error is not None else "",
                retrying=error is not None and not exhausted,
                before=before,
                after=after,
            )
        )
        if error is None:
            return updates, retries
        if exhausted:
            if error.kind == "no-updates":
                return [], retries
            error.retries = tuple(retries)
            raise error
        retries.append(record)


def run_agent(
    run_dir: str | Path,
    complete: Callable[[str], str],
    *,
    upto: str = "G1",
    max_steps: int = 8,
    max_retries: int = MAX_RETRIES,
    token_counter: Callable[[], int | None] | None = None,
) -> AgentRun:
    """Prompt, apply, gate, repeat. The run ends at admission or `max_steps`.

    A reply that cannot be turned into an update (`UnusableCompletion`: empty content, a non-JSON
    body, unparseable YAML, no file block) costs a **retry**, not a step. The same prompt is
    re-sent up to `max_retries` times before the step is given up on, so `max_steps` keeps meaning
    "repair steps the agent got" and a retry can never silently consume one; `AgentRun.steps` is
    unchanged in meaning, and a run's model calls are bounded by `max_steps * (1 + max_retries)`.

    No retry is silent, and the record is meant to be sufficient on its own. Every model call -
    kept or discarded - appends an `agent-attempt` record to the workspace's `log.jsonl` with its
    step, attempt number, `ok`, failure `kind`, reason and token spend, so a reader with no
    transcript can reconstruct how many retries fired at each step, which shape each failure was,
    and what a *successful* step cost as against a discarded attempt. The run-level tally is on
    `AgentRun.retries` / `AgentRun.retry_kinds`, and when the retries are spent and the failure is
    re-raised the same history travels on the exception. Two identities hold for a returned
    `AgentRun`: `retries == len(retry_kinds)`, and `steps + retries` is the number of model calls
    the run made, which is the `api_calls` an experiment runner will see.

    A retry is not a free call. `token_counter` reads the completer's own running total, and
    `OpenAICompleter` adds each response's `usage` to it *before* it inspects the content, so a
    retried empty reply's tokens are counted rather than dropped. The one call this cannot bill is
    `malformed-body`, where the response carried no parseable `usage` object to read - the tokens
    are missing from the provider's answer, not discarded here.

    What is deliberately **not** retried, because the boundary matters: a document that parses and
    is applied, and is then *rejected by a gate* - including a well-formed region whose `body` is
    empty, which G3 refuses as `L-UNSUPPORTED`. That is a verdict on a real submission, and the
    loop already answers it the right way, by handing the diagnostic back on the next step. Having
    the driver re-roll a reply a gate has judged would be the driver overruling a gate, which is
    the exact failure mode this project exists to criticise.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")
    run_dir = Path(run_dir)
    files: list[str] = []
    retries: list[dict[str, object]] = []
    last: dict | None = None

    def finish(status: str, steps: int, report: dict | None) -> AgentRun:
        return AgentRun(
            status,
            steps,
            token_counter() if token_counter else None,
            report,
            tuple(files),
            len(retries),
            tuple(str(record["kind"]) for record in retries),
        )

    for step in range(1, max_steps + 1):
        try:
            updates, step_retries = _updates_with_retries(
                run_dir,
                complete,
                render_prompt(run_dir, gate=upto, steps_left=max_steps - step + 1),
                step=step,
                max_retries=max_retries,
                token_counter=token_counter,
            )
        except UnusableCompletion as exc:
            # Earlier steps' retries belong to this run too, so the exception carries the whole
            # history rather than only the step that died.
            exc.retries = (*retries, *exc.retries)
            raise
        retries.extend(step_retries)
        if not updates:
            return finish("no-updates", step, last)
        files.extend(apply_updates(run_dir, updates))
        code, report = run_check(run_dir, upto=upto)
        last = report.to_dict()
        if code == 0:
            return finish("admitted", step, last)
    state = read_state(run_dir)
    return finish(
        "max-steps",
        max_steps,
        {
            "verdict": "rejected",
            "diagnostics": (last or {}).get("diagnostics", []),
            "checks_used": state.get("checks_used", 0),
        },
    )


class OpenAICompleter:
    """Minimal OpenAI-compatible chat client; no SDK dependency."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api_key: str | None = None,
        max_tokens: int = 32768,
        temperature: float = 0.0,
        timeout: float = 180.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        endpoint = endpoint.rstrip("/")
        self.url = (
            endpoint if endpoint.endswith("/chat/completions") else f"{endpoint}/chat/completions"
        )
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})
        self.tokens_used = 0

    def __call__(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are the NOMAD kernel agent. Return complete YAML files only, each "
                        "preceded by `### FILE: <relative path>` and a fenced yaml block."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            hint = ""
            if exc.code == 401:
                hint = (
                    " OpenRouter rejected the key. A provisioning/management key cannot call "
                    "/chat/completions; create an inference key and put it in "
                    "OPENROUTER_API_KEY."
                )
            raise AgentError(f"model request failed ({exc.code}): {detail[:300]}{hint}") from exc
        except json.JSONDecodeError as exc:
            # The request succeeded and the body is not JSON: a proxy error page, a truncated
            # read, or OpenRouter's keep-alive padding. Retryable, and separated from the network
            # failures below because those are not a reply at all.
            raise UnusableCompletion(
                f"model returned a non-JSON response body: {exc}", "malformed-body"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise AgentError(f"model request failed: {exc}") from exc
        # Counted before the content is inspected, on purpose: an empty or malformed-shape reply
        # was still generated and still billed, and a retry must not drop it from the tally.
        usage = body.get("usage") or {}
        self.tokens_used += int(usage.get("total_tokens") or 0)
        try:
            content = body["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError) as exc:
            raise UnusableCompletion(
                f"unexpected model response: {body}", "malformed-choices"
            ) from exc
        if not content:
            raise UnusableCompletion(
                "model returned no content (a reasoning-only response); raise max_tokens or "
                "use a content-first model",
                "empty-content",
            )
        return str(content)

    def tokens(self) -> int:
        return self.tokens_used


class OpenRouterCompleter(OpenAICompleter):
    """OpenRouter client with the project defaults and attribution headers.

    The key is read from ``OPENROUTER_API_KEY`` when not supplied explicitly. It is never written
    to a run workspace or log.
    """

    def __init__(
        self,
        endpoint: str = OPENROUTER_ENDPOINT,
        model: str | None = None,
        *,
        api_key: str | None = None,
        max_tokens: int = 32768,
        temperature: float = 0.0,
        timeout: float = 180.0,
    ) -> None:
        _load_local_env()
        resolved = api_key or os.environ.get(OPENROUTER_API_KEY_ENV)
        if not resolved:
            raise AgentError(
                f"{OPENROUTER_API_KEY_ENV} is not set; export the OpenRouter key before running "
                "`nomad agent`"
            )
        super().__init__(
            endpoint,
            model or os.environ.get("OPENROUTER_MODEL") or OPENROUTER_MODEL,
            api_key=resolved,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            extra_headers={
                "HTTP-Referer": "https://github.com/omersajid9/nomad",
                "X-Title": "NOMAD",
            },
        )
