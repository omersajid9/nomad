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
diagnostics. A missing response, an unsafe path or a non-YAML block is an agent error, never a
silent edit.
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
from nomad.harness.workspace import read_state
from nomad.pkir.models import STEP_KINDS

_UPDATE = re.compile(
    r"^###\s*FILE:\s*(?P<path>[^\s`]+)\s*$\n```(?:yaml|yml)?\s*\n(?P<body>.*?)^```",
    re.MULTILINE | re.DOTALL,
)
_ALLOWED = re.compile(r"^(plan\.yaml|kernels/[A-Za-z_][A-Za-z0-9_.-]*\.pkir\.yaml)$")

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"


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
    """Parse and validate file blocks. Unsafe or non-YAML updates raise `AgentError`."""
    updates: list[Update] = []
    for match in _UPDATE.finditer(text):
        path = match.group("path").strip()
        if path.startswith("/") or ".." in Path(path).parts or not _ALLOWED.fullmatch(path):
            raise AgentError(f"agent tried to write outside its workspace: {path!r}")
        body = match.group("body")
        try:
            yaml.safe_load(body)
        except yaml.YAMLError as exc:
            raise AgentError(f"agent returned invalid YAML for {path}: {exc}") from exc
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


def run_agent(
    run_dir: str | Path,
    complete: Callable[[str], str],
    *,
    upto: str = "G1",
    max_steps: int = 8,
    token_counter: Callable[[], int | None] | None = None,
) -> AgentRun:
    """Prompt, apply, gate, repeat. The run ends at admission or `max_steps`."""
    run_dir = Path(run_dir)
    files: list[str] = []
    last: dict | None = None
    for step in range(1, max_steps + 1):
        text = complete(render_prompt(run_dir, gate=upto, steps_left=max_steps - step + 1))
        updates = parse_updates(text)
        if not updates:
            return AgentRun(
                "no-updates",
                step,
                token_counter() if token_counter else None,
                last,
                tuple(files),
            )
        files.extend(apply_updates(run_dir, updates))
        code, report = run_check(run_dir, upto=upto)
        last = report.to_dict()
        if code == 0:
            return AgentRun(
                "admitted",
                step,
                token_counter() if token_counter else None,
                last,
                tuple(files),
            )
    state = read_state(run_dir)
    return AgentRun(
        "max-steps",
        max_steps,
        token_counter() if token_counter else None,
        {
            "verdict": "rejected",
            "diagnostics": (last or {}).get("diagnostics", []),
            "checks_used": state.get("checks_used", 0),
        },
        tuple(files),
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
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise AgentError(f"model request failed: {exc}") from exc
        usage = body.get("usage") or {}
        self.tokens_used += int(usage.get("total_tokens") or 0)
        try:
            content = body["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError) as exc:
            raise AgentError(f"unexpected model response: {body}") from exc
        if not content:
            raise AgentError(
                "model returned no content (a reasoning-only response); raise max_tokens or "
                "use a content-first model"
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
