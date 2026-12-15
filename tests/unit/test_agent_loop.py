"""The contract loop: init -> edit -> check -> repair -> check -> submit."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import yaml

from nomad.agent.driver import (
    MAX_RETRIES,
    AgentError,
    OpenAICompleter,
    OpenRouterCompleter,
    UnusableCompletion,
    run_agent,
)
from nomad.graph.ingest import graph_from_export
from nomad.harness.check import run_check
from nomad.harness.workspace import init_run, submit


def test_repair_loop(tmp_path):
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    code, report = run_check(run, upto="G1")
    assert code == 0 and report.verdict == "admitted"

    kernel = run / "kernels" / "qkv_proj.pkir.yaml"
    original = kernel.read_text()
    kernel.write_text(original.replace("tile:\n  m: 64", "tile:\n  m: 64\n  mm: 1"))
    code, report = run_check(run, upto="G1")
    assert code == 1
    assert any(d.code == "P-UNKNOWN-KEY" for d in report.bounded())

    kernel.write_text(original)
    code, report = run_check(run, upto="G1")
    assert code == 0
    _, result = submit(run)
    assert result["status"] == "admitted"
    assert result["checks_used"] == 3
    assert json.loads((run / "result.json").read_text())["status"] == "admitted"


def test_export_ingest_linear(tmp_path):
    torch = __import__("torch")
    export = __import__("torch.export", fromlist=["export"])

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(3072, 1024, dtype=torch.float16))

        def forward(self, x):
            return torch.nn.functional.linear(x, self.w)

    ep = export.export(M(), (torch.randn(128, 1024, dtype=torch.float16),))
    graph = graph_from_export(ep, "qkv_proj")
    assert graph["tensors"]["x"]["shape"] == [128, 1024]
    assert graph["tensors"]["w"]["shape"] == [3072, 1024]
    assert graph["tensors"]["y"]["shape"] == [128, 3072]
    assert graph["ops"][0]["kind"] == "linear"

    decomposed = ep.run_decompositions()
    graph2 = graph_from_export(decomposed, "qkv_proj")
    assert graph2["tensors"]["w"]["shape"] == [3072, 1024]


def test_init_from_graph_file(tmp_path):
    graph = {
        "graph": "my_linear",
        "params": ["M", "K", "N"],
        "assume": ["K % 8 == 0"],
        "tensors": {
            "a": {"shape": ["M", "K"], "dtype": "f16"},
            "b": {"shape": ["N", "K"], "dtype": "f16", "weight": True},
            "c": {"shape": ["M", "N"], "dtype": "f16", "out": True},
        },
        "ops": [{"id": "proj", "kind": "linear", "in": ["a", "b"], "out": ["c"]}],
    }
    path = tmp_path / "graph.yaml"
    path.write_text(yaml.safe_dump(graph, sort_keys=False))
    run = init_run("ignored", tmp_path / "run", start="unfused", graph_path=path)
    plan = yaml.safe_load((run / "plan.yaml").read_text())
    assert plan["graph"] == "my_linear"
    assert plan["groups"][0]["id"] == "proj"
    code, report = run_check(run, upto="G1")
    assert code == 0, report.summary()


def test_init_from_export_factory(tmp_path):
    run = init_run(
        "qkv_proj",
        tmp_path / "run",
        start="unfused",
        export_path=Path(__file__).resolve().parents[1] / "fixtures" / "export_qkv.py",
    )
    graph = yaml.safe_load((run / "graph.yaml").read_text())
    assert graph["graph"] == "qkv_proj"
    assert graph["tensors"]["x"]["shape"] == [128, 1024]
    code, report = run_check(run, upto="G1")
    assert code == 0, report.summary()


def test_init_from_attention_export(tmp_path):
    run = init_run(
        "attention_block",
        tmp_path / "block",
        start="unfused",
        export_path=Path(__file__).resolve().parents[1] / "fixtures" / "export_block.py",
    )
    graph = yaml.safe_load((run / "graph.yaml").read_text())
    assert graph["graph"] == "attention_block"
    assert [op["id"] for op in graph["ops"]] == [
        "norm",
        "qkv",
        "split",
        "attn",
        "merge",
        "out",
    ]
    # The ingested block is admitted at G1: every one of its six ops is expressible as a region.
    # This assertion used to be `S-UNSUPPORTED`, which was right while `rmsnorm`, `layout` and
    # `sdpa` had no PKIR spelling. They have one now (portability-contract §9, §10), so a refusal
    # here would be G1 standing in for G3; `test_harness_workspace.py` pins that an op kind the IR
    # genuinely cannot spell is still `S-UNSUPPORTED`.
    code, report = run_check(run, upto="G1")
    assert code == 0, report.summary()
    assert report.verdict == "admitted" and report.diagnostics == []


def test_openrouter_defaults(monkeypatch):
    # `NOMAD_NO_DOTENV=1` so the suite never loads the real, git-ignored `.env` into the test
    # process just to assert a URL. The stub key below is what the client is built with either way.
    monkeypatch.setenv("NOMAD_NO_DOTENV", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    completer = OpenRouterCompleter()
    assert completer.url == "https://openrouter.ai/api/v1/chat/completions"
    assert completer.model == "deepseek/deepseek-v4.1-flash-1214"
    assert completer.extra_headers["X-Title"] == "NOMAD"


def test_openrouter_requires_key(monkeypatch):
    monkeypatch.setenv("NOMAD_NO_DOTENV", "1")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(AgentError, match="OPENROUTER_API_KEY"):
        OpenRouterCompleter()


# --- the retry policy -------------------------------------------------------------------------
#
# Every test below drives the loop against a stub: either a fake `complete` callable, or the real
# `OpenAICompleter` with `urllib.request.urlopen` replaced by a queue of canned response bodies.
# No test here makes a network call or reads `.env`, and `OpenAICompleter` (unlike
# `OpenRouterCompleter`) never loads one, so the retry policy is proved without spending anything.


class _FakeResponse:
    """Just enough of an `http.client.HTTPResponse` for `OpenAICompleter` to read one body."""

    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def read(self, *_: object) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_: object) -> bool:
        return False


def fake_transport(monkeypatch: pytest.MonkeyPatch, bodies: list[Any]) -> list[str]:
    """Serve `bodies` in order to the driver's own HTTP call; returns the list of prompts sent.

    A body may be a string (the raw response text) or an exception instance to raise instead.
    """
    sent: list[str] = []
    queue = list(bodies)

    def urlopen(request: Any, *_: object, **__: object) -> Any:
        sent.append(json.loads(request.data.decode("utf-8"))["messages"][-1]["content"])
        if not queue:  # pragma: no cover - a test that over-calls should fail loudly
            raise AssertionError("the driver made more calls than the test queued")
        nxt = queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return _FakeResponse(nxt)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return sent


def reply(content: str, *, total_tokens: int = 0) -> str:
    return json.dumps(
        {
            "usage": {"total_tokens": total_tokens},
            "choices": [{"message": {"role": "assistant", "content": content}}],
        }
    )


def file_block(path: str, text: str) -> str:
    return f"### FILE: {path}\n```yaml\n{text}```\n"


def attempt_log(run: Path) -> list[dict[str, Any]]:
    events = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    return [event for event in events if event.get("cmd") == "agent-attempt"]


def test_retry_recovers_from_empty_then_malformed_then_valid(tmp_path, monkeypatch):
    """The brief's scenario, end to end: empty, then malformed, then usable - in one step.

    Driven through the real `OpenAICompleter`, so the classification of each shape is under test
    and not assumed, and the admitted run is the *third* attempt of the *first* repair step.
    """
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    plan = (run / "plan.yaml").read_text()
    # An unquoted affine slice: the exact YAML failure 6 of the 96 `qkv_proj` runs died on.
    broken = file_block("kernels/qkv_proj.pkir.yaml", "pkir: 0\nsrc: X[bm : bm + 1]\n")
    sent = fake_transport(
        monkeypatch,
        [
            reply("", total_tokens=100),
            reply(broken, total_tokens=70),
            reply(file_block("plan.yaml", plan), total_tokens=30),
        ],
    )
    completer = OpenAICompleter("https://example.invalid/v1", "stub-model")

    result = run_agent(run, completer, upto="G1", max_steps=4, token_counter=completer.tokens)

    assert result.status == "admitted"
    # The retries cost calls, not steps: three calls, one repair step, one gate check.
    assert len(sent) == 3
    assert result.steps == 1
    assert result.files == ("plan.yaml",)
    # Recorded, not silent - this is the assertion the policy exists for.
    assert result.retries == 2
    assert result.retry_kinds == ("empty-content", "invalid-yaml")
    # The whole history is on disk: three calls, the two shapes told apart, and the per-attempt
    # spend - so "what did the successful step cost" is 30 of the 200 tokens, computable from
    # `log.jsonl` alone with no transcript.
    records = attempt_log(run)
    assert [record["kind"] for record in records] == ["empty-content", "invalid-yaml", ""]
    assert [record["attempt"] for record in records] == [1, 2, 3]
    assert [record["step"] for record in records] == [1, 1, 1]
    assert [record["ok"] for record in records] == [False, False, True]
    assert [record["retrying"] for record in records] == [True, True, False]
    assert [record["tokens"] for record in records] == [100, 70, 30]
    assert [record["tokens_total"] for record in records] == [100, 170, 200]
    assert "reasoning-only" in records[0]["reason"] and "invalid YAML" in records[1]["reason"]
    # Every call is billed, including the two that produced nothing usable.
    assert result.tokens == 200
    # `steps + retries` is the call count an experiment runner will see as `api_calls`.
    assert result.steps + result.retries == len(sent)
    # The retry re-sends the identical prompt: one variable moved, not two.
    assert sent[0] == sent[1] == sent[2]


def test_a_first_time_success_records_no_retry(tmp_path):
    """The other half of "a reader can tell them apart": a clean run carries zero retries."""
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    plan = (run / "plan.yaml").read_text()
    result = run_agent(run, lambda _: file_block("plan.yaml", plan), upto="G1", max_steps=2)
    assert result.status == "admitted"
    assert (result.retries, result.retry_kinds) == (0, ())
    # One attempt record, and it is the successful one: a clean run is one `ok` call per step,
    # never an absent record, so "no retries" is stated in the artifact rather than inferred.
    assert [(record["attempt"], record["ok"]) for record in attempt_log(run)] == [(1, True)]


def test_retries_are_bounded_and_the_last_failure_still_ends_the_run(tmp_path):
    """A model that never returns content costs `1 + max_retries` calls, then ends the run."""
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    calls = []

    def complete(_: str) -> str:
        calls.append(1)
        raise UnusableCompletion("model returned no content", "empty-content")

    with pytest.raises(UnusableCompletion) as caught:
        run_agent(run, complete, upto="G1", max_steps=5, max_retries=2)

    # Bounded: the retries do not re-enter the step loop, so this is 3 calls and not 15.
    assert len(calls) == 3
    assert caught.value.kind == "empty-content"
    # The history survives the exception, both on it and on disk.
    assert [record["kind"] for record in caught.value.retries] == ["empty-content"] * 2
    records = attempt_log(run)
    assert [record["attempt"] for record in records] == [1, 2, 3]
    assert [record["retrying"] for record in records] == [True, True, False]
    assert [record["ok"] for record in records] == [False, False, False]
    # No `token_counter` was given, so the spend is recorded as unknown, never as zero.
    assert [record["tokens"] for record in records] == [None, None, None]


def test_max_retries_zero_reproduces_the_pre_retry_loop(tmp_path):
    """`max_retries=0` is the pre-retry loop call-for-call. This is an experiment's control cell.

    E4-BLOCK uses this knob to separate "the retry policy caused this" from "something else moved
    between `a913070cbb60e2fa` and the current digest", so both terminal paths out of an unusable
    reply are pinned here, not just the one the headline tests exercise:

      * an unusable reply that is an error (`empty-content` here) raises on the FIRST call, and
      * `no-updates` returns the loop's own `no-updates` status on the FIRST call,

    each for exactly one model call, with no second turn and no step consumed. The only thing
    `max_retries=0` does that the pre-retry loop did not is *write the ledger record*; it changes
    no call, no status and no control flow.
    """
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    calls = []

    def complete(_: str) -> str:
        calls.append(1)
        raise UnusableCompletion("model returned no content", "empty-content")

    with pytest.raises(UnusableCompletion):
        run_agent(run, complete, upto="G1", max_steps=3, max_retries=0)
    assert len(calls) == 1
    assert [record["retrying"] for record in attempt_log(run)] == [False]

    # The other terminal path, at the same floor: one call, the loop's own status, no retry.
    quiet = init_run("qkv_proj", tmp_path / "quiet", start="unfused")
    said = []

    def prose(_: str) -> str:
        said.append(1)
        return "nothing to change."

    result = run_agent(quiet, prose, upto="G1", max_steps=3, max_retries=0)
    assert (result.status, result.steps, result.retries) == ("no-updates", 1, 0)
    assert len(said) == 1
    assert [(record["kind"], record["retrying"]) for record in attempt_log(quiet)] == [
        ("no-updates", False)
    ]

    with pytest.raises(ValueError, match="max_retries must be >= 0"):
        run_agent(run, complete, upto="G1", max_retries=-1)


def test_a_retry_never_consumes_a_repair_step(tmp_path):
    """One empty reply, then a document the gate rejects: both repair steps are still spent."""
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    kernel = (run / "kernels" / "qkv_proj.pkir.yaml").read_text()
    rejected = kernel.replace("tile:\n  m: 64", "tile:\n  m: 64\n  mm: 1")
    calls: list[int] = []

    def complete(_: str) -> str:
        calls.append(1)
        if len(calls) == 1:
            raise UnusableCompletion("model returned no content", "empty-content")
        return file_block("kernels/qkv_proj.pkir.yaml", rejected)

    result = run_agent(run, complete, upto="G1", max_steps=2, max_retries=2)

    assert result.status == "max-steps"
    assert result.steps == 2  # both steps were used on documents, not on the empty reply
    assert len(calls) == 3  # 1 retried call + 2 steps
    assert result.retries == 1
    assert any(diag["code"] == "P-UNKNOWN-KEY" for diag in result.report["diagnostics"])
    # Reconstructible per step without the transcript: step 1 took two attempts (one empty, one
    # usable), step 2 took one. `max_steps=2` bought two documents, which is the whole point.
    records = attempt_log(run)
    assert [(record["step"], record["attempt"], record["kind"]) for record in records] == [
        (1, 1, "empty-content"),
        (1, 2, ""),
        (2, 1, ""),
    ]


def test_no_file_block_is_retried_then_keeps_its_own_terminal_status(tmp_path):
    """Prose with no `### FILE:` block is retryable, but ends as `no-updates`, not as an error."""
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    calls = []

    def complete(_: str) -> str:
        calls.append(1)
        return "I think the plan is already fine, so I have not changed anything."

    result = run_agent(run, complete, upto="G1", max_steps=4, max_retries=2)
    assert result.status == "no-updates"
    assert len(calls) == 3
    assert result.retry_kinds == ("no-updates", "no-updates")
    assert [record["kind"] for record in attempt_log(run)] == ["no-updates"] * 3


def test_an_unsafe_path_is_never_retried(tmp_path):
    """A path escape is a safety refusal, not a bad draft: it ends the run on the first reply."""
    run = init_run("qkv_proj", tmp_path / "run", start="unfused")
    calls = []

    def complete(_: str) -> str:
        calls.append(1)
        return file_block("../plan.yaml", "plan: 0\n")

    with pytest.raises(AgentError, match="outside its workspace") as caught:
        run_agent(run, complete, upto="G1", max_steps=4, max_retries=2)
    assert not isinstance(caught.value, UnusableCompletion)
    assert len(calls) == 1
    # One call, one ledger record, no retry: the call is still accounted for (it was billed), and
    # `kind` says the driver classified it as something it will not re-call.
    records = attempt_log(run)
    assert [(record["kind"], record["retrying"]) for record in records] == [
        ("not-retryable", False)
    ]
    assert "outside its workspace" in records[0]["reason"]


def test_malformed_body_and_missing_choices_are_retryable_and_classified(tmp_path, monkeypatch):
    """The two non-content shapes, including the one T9 `tests-only` s6 actually hit.

    That run died on a non-JSON response body (`Expecting value: line 5 column 1`) with zero API
    calls recorded and zero submissions; the `L-UNSUPPORTED` "body declares no steps" in its
    artifact is the untouched `start=scratch` scaffold (`body: []`), not model output.
    """
    fake_transport(monkeypatch, ["\n\n\n\n<html>502 Bad Gateway</html>", '{"id": "x"}'])
    completer = OpenAICompleter("https://example.invalid/v1", "stub-model")

    with pytest.raises(UnusableCompletion) as body_error:
        completer("prompt")
    assert body_error.value.kind == "malformed-body"

    with pytest.raises(UnusableCompletion) as shape_error:
        completer("prompt")
    assert shape_error.value.kind == "malformed-choices"


def test_request_failures_are_not_retryable(tmp_path, monkeypatch):
    """A rejected key or a dead socket is a request failure: re-calling it only burns budget."""
    fake_transport(
        monkeypatch,
        [
            urllib.error.HTTPError("https://example.invalid/v1", 401, "Unauthorized", {}, None),
            urllib.error.URLError("connection refused"),
        ],
    )
    completer = OpenAICompleter("https://example.invalid/v1", "stub-model", api_key="stub")

    for expected in ("model request failed (401)", "model request failed:"):
        with pytest.raises(AgentError) as caught:
            completer("prompt")
        assert expected in str(caught.value)
        assert not isinstance(caught.value, UnusableCompletion)


def test_retried_calls_are_added_to_the_token_tally(tmp_path, monkeypatch):
    """Cost accounting already understates; a retry must not make it worse by dropping a call."""
    fake_transport(
        monkeypatch,
        [
            reply("", total_tokens=4096),
            json.dumps({"usage": {"total_tokens": 11}, "choices": []}),
            reply("### FILE: plan.yaml\n```yaml\nplan: 0\n```\n", total_tokens=512),
        ],
    )
    completer = OpenAICompleter("https://example.invalid/v1", "stub-model")
    for _ in range(2):
        with pytest.raises(UnusableCompletion):
            completer("prompt")
    completer("prompt")
    # Each response's `usage` is banked before the content is inspected, so the two unusable
    # replies are billed exactly like the usable one.
    assert completer.tokens() == 4096 + 11 + 512


def test_default_retry_bound_is_small_and_documented():
    """The default is a pinned, small number: a step can cost at most three calls."""
    assert MAX_RETRIES == 2
