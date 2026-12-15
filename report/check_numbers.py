#!/usr/bin/env python3
"""Re-derive every artifact-backed number in report/main.tex and fail loudly on drift.

The paper's whole argument is that a number must trace to an artifact. This script is how that
claim is kept true while the other tracks keep landing code: it reads the experiment CSVs and the
DeviceSpec YAMLs, recomputes each figure the paper quotes, and compares it to the value restated
here beside the table it appears in.

TWO COPIES OF EVERY TABLE EXIST.
  ``experiments/<exp>/*.csv``  the curated, committed copy -- what a reader of the repo sees.
  ``results/<exp>/*.csv``      the raw output of the most recent runner invocation.
``experiments/README.md`` §5 says the first is produced by copying the second. They can therefore
disagree, and on 2026-12-15 they did: ``experiments/`` was overwritten with an older pre-fix run.
This script checks BOTH and reports the divergence, because silently preferring whichever one
agrees with the paper is exactly the failure mode the paper is about.

It deliberately does **not** parse main.tex. A regex over LaTeX would be a second thing to trust;
the EXPECTED column below is the human-readable restatement of what the paper says, and keeping
the two in sync is a review step, not an automated one.

Run (stdlib only, no third-party imports)::

    python3 report/check_numbers.py                      # exits non-zero on any mismatch
    python3 report/check_numbers.py --show               # print every checked value
    python3 report/check_numbers.py --source results     # check the raw run instead

Numbers the paper quotes that this script CANNOT check are listed in ``UNCHECKABLE`` with the
command that produces them: they come from running a tool, not from a committed file.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Which tree the CSVs are read from. Set by --source; see the module docstring.
SOURCE = "experiments"

#: experiments/<exp>/<file> -> results/<exp>/<file>.
#: ``ablation/ablation_config.csv`` is deliberately absent: the E4 configuration arm exists only
#: under ``experiments/``, so there is nothing to compare it against. ``_ablation_editable`` reads
#: it directly and raises if it disappears.
_EXPERIMENT_FILES = {
    "bug_injection/summary.csv",
    "bug_injection/mutants.csv",
    "bug_injection/gate_delta.csv",
    "portability/retarget_summary.csv",
    "latency/block_latency.csv",
    "latency/cost_model.csv",
    "ablation/ablation.csv",
}


def _resolve(relative: str) -> Path:
    if SOURCE == "results":
        return ROOT / "results" / relative
    return ROOT / "experiments" / relative


def _rows(relative: str) -> list[dict[str, str]]:
    path = _resolve(relative)
    if not path.is_file():
        raise FileNotFoundError(f"missing artifact: {path.relative_to(ROOT)}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------------------------
# Accessors. Each raises rather than defaulting: a missing row must be an error, never a zero.
# --------------------------------------------------------------------------------------------


def _summary(gates: str, klass: str, column: str) -> int:
    for row in _rows("bug_injection/summary.csv"):
        if row["gates"] == gates and row["class"] == klass:
            return int(row[column])
    raise KeyError(f"no summary row for gates={gates} class={klass}")


def _summary_pct(gates: str) -> float:
    for row in _rows("bug_injection/summary.csv"):
        if row["gates"] == gates and row["class"] == "all":
            return float(row["caught_pct"])
    raise KeyError(gates)


def _delta_count(value: str) -> int:
    return sum(1 for row in _rows("bug_injection/gate_delta.csv") if row["delta"] == value)


def _delta_field(mutant: str, column: str) -> str:
    for row in _rows("bug_injection/gate_delta.csv"):
        if row["mutant_id"] == mutant:
            return row[column]
    raise KeyError(mutant)


def _mutant_field(mutant: str, gates: str, column: str) -> str:
    for row in _rows("bug_injection/mutants.csv"):
        if row["mutant_id"] == mutant and row["gates"] == gates:
            return row[column]
    raise KeyError((mutant, gates))


def _latency_counts() -> tuple[int, int]:
    rows = _rows("latency/block_latency.csv")
    return len(rows), sum(1 for row in rows if row["status"] == "unavailable")


def _retarget(arm: str, phase_prefix: str, column: str) -> str:
    for row in _rows("portability/retarget_summary.csv"):
        if row["arm"] == arm and row["phase"].startswith(phase_prefix):
            return row[column]
    raise KeyError((arm, phase_prefix))


def _cost_field(group: str, column: str) -> str:
    for row in _rows("latency/cost_model.csv"):
        if row["task"] == "qkv_proj" and row["group"] == group:
            return row[column]
    raise KeyError(group)


def _cost_unsupported() -> int:
    return sum(1 for row in _rows("latency/cost_model.csv") if row["status"] == "unsupported")


def _ablation_editable(cell: str) -> str:
    """Editable set, from the ablation track's *configuration* arm.

    The E4 runner splits into two files: ``ablation_config.csv`` records what each cell permits
    with no agent at all (the action-space measurement the paper cites), and ``ablation.csv`` /
    ``ablation_summary.csv`` record the measured agent matrix. Only ``experiments/`` carries the
    config arm, so this accessor is pinned there and ignores ``--source``.
    """
    path = ROOT / "experiments/ablation/ablation_config.csv"
    if not path.is_file():
        raise FileNotFoundError(
            "missing artifact: experiments/ablation/ablation_config.csv -- the action-space claim "
            "in Sec.5.5 has no source"
        )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if rows and "agent_editable" not in rows[0]:
        raise KeyError(
            "experiments/ablation/ablation_config.csv no longer carries 'agent_editable'; "
            "the paper's action-space claim in Sec.5.5 needs a new source"
        )
    for row in rows:
        if row["cell"] == cell:
            return row["agent_editable"]
    raise KeyError(cell)


def _agent_summary(cell: str, start: str, column: str) -> str:
    for row in _rows("ablation/ablation_summary.csv"):
        if row["cell"] == cell and row["start"] == start:
            return row[column]
    raise KeyError((cell, start))


def _agent_status_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in _rows("ablation/ablation.csv"):
        counts[row["agent_status"]] = counts.get(row["agent_status"], 0) + 1
    return counts


def _agent_totals() -> tuple[int, int, int, float]:
    """(runs, api_calls, total_tokens, total_cost_usd) over the agent matrix."""
    rows = _rows("ablation/ablation.csv")
    calls = sum(int(r["api_calls"]) for r in rows if r["api_calls"])
    tokens = sum(int(r["total_tokens"]) for r in rows if r["total_tokens"])
    cost = sum(float(r["cost_usd"]) for r in rows if r["cost_usd"])
    return len(rows), calls, tokens, round(cost, 6)


def _agent_token_sums() -> tuple[int, int, int]:
    """(prompt, completion, reasoning) tokens summed over the agent matrix."""
    rows = _rows("ablation/ablation.csv")

    def total(column: str) -> int:
        return sum(int(r[column]) for r in rows if r[column])

    return total("prompt_tokens"), total("completion_tokens"), total("reasoning_tokens")


def _agent_reached() -> tuple[int, int, int]:
    """(runs that drove the agent, admitted, agent-error) -- excludes harness failures."""
    rows = [
        r
        for r in _rows("ablation/ablation.csv")
        if r["agent_status"] in ("admitted", "agent-error")
    ]
    admitted = sum(1 for r in rows if r["agent_status"] == "admitted")
    return len(rows), admitted, len(rows) - admitted


def _yaml_failures_by_start() -> dict[str, tuple[int, int]]:
    """start -> (invalid-YAML failures, runs that drove the agent)."""
    rows = [
        r
        for r in _rows("ablation/ablation.csv")
        if r["agent_status"] in ("admitted", "agent-error")
    ]
    out: dict[str, tuple[int, int]] = {}
    for start in sorted({r["start"] for r in rows}):
        same = [r for r in rows if r["start"] == start]
        bad = sum(1 for r in same if "invalid YAML" in r["reason"])
        out[start] = (bad, len(same))
    return out


def _schedule_rejections() -> int:
    """Agent failures attributable to the proposed schedule rather than to serialization.

    Every `agent-error` reason is matched against the two known pre-gate modes. Anything else is a
    schedule-level rejection and would falsify the paper's categorical claim, so it counts here.
    """
    pre_gate = ("invalid YAML", "no content")
    return sum(
        1
        for r in _rows("ablation/ablation.csv")
        if r["agent_status"] == "agent-error" and not any(m in r["reason"] for m in pre_gate)
    )


def _agent_reasoning_share() -> int:
    """Reasoning tokens as a whole-percent share of completion tokens."""
    rows = _rows("ablation/ablation.csv")
    reasoning = sum(int(r["reasoning_tokens"]) for r in rows if r["reasoning_tokens"])
    completion = sum(int(r["completion_tokens"]) for r in rows if r["completion_tokens"])
    return round(100 * reasoning / completion)


def _trn2_text() -> str:
    return (ROOT / "src/nomad/devices/trn2.yaml").read_text(encoding="utf-8")


def _unverified_fields() -> int:
    """YAML *fields* carrying a trailing `# UNVERIFIED`, not prose mentions of the word."""
    pattern = re.compile(r"^\s+[A-Za-z_]+:.*#\s*UNVERIFIED")
    return sum(1 for line in _trn2_text().splitlines() if pattern.match(line))


# --------------------------------------------------------------------------------------------
# (label, fetch, expected, where it appears in main.tex)
# --------------------------------------------------------------------------------------------

CHECKS: list[tuple[str, object, object, str]] = [
    # ---- E2, Table 2 (summary) -------------------------------------------------------------
    ("E2 full all mutants", lambda: _summary("full", "all", "mutants"), 13, "Tab.2, abstract"),
    ("E2 full all caught", lambda: _summary("full", "all", "caught"), 12, "Tab.2, abstract"),
    ("E2 full all undecided", lambda: _summary("full", "all", "undecided"), 1, "Tab.2"),
    ("E2 full all admitted", lambda: _summary("full", "all", "admitted"), 0, "Tab.2, abstract"),
    ("E2 full caught_pct", lambda: _summary_pct("full"), 92.3, "Tab.2"),
    (
        "E2 full structural n/caught",
        lambda: (
            _summary("full", "structural", "mutants"),
            _summary("full", "structural", "caught"),
        ),
        (6, 6),
        "Tab.2",
    ),
    (
        "E2 full semantic n/caught",
        lambda: (_summary("full", "semantic", "mutants"), _summary("full", "semantic", "caught")),
        (7, 6),
        "Tab.2",
    ),
    (
        "E2 tests-only all caught",
        lambda: _summary("tests-only", "all", "caught"),
        7,
        "Tab.2, abstract",
    ),
    ("E2 tests-only all undecided", lambda: _summary("tests-only", "all", "undecided"), 6, "Tab.2"),
    ("E2 tests-only all admitted", lambda: _summary("tests-only", "all", "admitted"), 0, "Tab.2"),
    ("E2 tests-only caught_pct", lambda: _summary_pct("tests-only"), 53.8, "Tab.2"),
    (
        "E2 tests-only structural caught",
        lambda: _summary("tests-only", "structural", "caught"),
        5,
        "Tab.2",
    ),
    (
        "E2 tests-only semantic caught",
        lambda: _summary("tests-only", "semantic", "caught"),
        2,
        "Tab.2",
    ),
    # ---- E2, Table 3 (gate delta) ------------------------------------------------------------
    (
        "E2 'caught only with gates'",
        lambda: _delta_count("caught only with gates"),
        5,
        "Tab.3, Sec.5.2",
    ),
    (
        "E2 'gates catch it earlier'",
        lambda: _delta_count("gates catch it earlier"),
        5,
        "Tab.3, Sec.5.2",
    ),
    (
        "E2 'caught only without gates'",
        lambda: _delta_count("caught only without gates"),
        0,
        "Sec.5.2",
    ),
    (
        "m04 full",
        lambda: (
            _delta_field("m04-plan-pattern", "full_gate"),
            _delta_field("m04-plan-pattern", "full_codes"),
        ),
        ("G1", "S-PATTERN"),
        "Tab.3",
    ),
    (
        "m04 tests-only gate",
        lambda: _delta_field("m04-plan-pattern", "tests_only_gate"),
        "G4",
        "Tab.3",
    ),
    (
        "m04 artifact identical to control",
        lambda: _delta_field("m04-plan-pattern", "visible_to_execution"),
        "no (lowered artifact identical to control)",
        "Tab.3, Sec.5.2",
    ),
    (
        "m04 lowered sha == control sha",
        lambda: (
            _mutant_field("m04-plan-pattern", "tests-only", "lowered_sha256"),
            _mutant_field("m00-control-no-mutation", "tests-only", "lowered_sha256"),
        ),
        ("e45f3f1dceddc91a", "e45f3f1dceddc91a"),
        "Sec.5.2",
    ),
    (
        "m05 full",
        lambda: (
            _delta_field("m05-dropped-barrier", "full_gate"),
            _delta_field("m05-dropped-barrier", "full_status"),
        ),
        ("G2", "caught"),
        "Tab.3",
    ),
    (
        "m06 full",
        lambda: (
            _delta_field("m06-missing-store-wait", "full_gate"),
            _delta_field("m06-missing-store-wait", "full_codes"),
        ),
        ("G2", "V-RACE"),
        "Tab.3",
    ),
    (
        "m12 full",
        lambda: (
            _delta_field("m12-missing-pad", "full_gate"),
            _delta_field("m12-missing-pad", "full_codes"),
        ),
        ("G2", "V-OOB"),
        "Tab.3, Sec.5.2",
    ),
    (
        "m13 full",
        lambda: (
            _delta_field("m13-missing-mask", "full_gate"),
            _delta_field("m13-missing-mask", "full_codes"),
        ),
        ("G2", "V-OOB"),
        "Tab.3, Sec.5.2",
    ),
    (
        "m12/m13 predictions still say G4 (manifest unedited)",
        lambda: (
            _mutant_field("m12-missing-pad", "full", "expected_first_gate"),
            _mutant_field("m13-missing-mask", "full", "expected_first_gate"),
        ),
        ("G4", "G4"),
        "Sec.5.2",
    ),
    (
        "m10 full",
        lambda: (
            _delta_field("m10-oob-tile", "full_gate"),
            _delta_field("m10-oob-tile", "full_codes"),
        ),
        ("G1", "S-SLICE"),
        "Tab.3, Sec.5.2",
    ),
    (
        "m10 tests-only gate",
        lambda: _delta_field("m10-oob-tile", "tests_only_gate"),
        "G3",
        "Tab.3, Sec.5.2",
    ),
    (
        "m11 full",
        lambda: (
            _delta_field("m11-skipped-k-tile", "full_gate"),
            _delta_field("m11-skipped-k-tile", "full_status"),
        ),
        ("G4", "undecided"),
        "Tab.3, Sec.5.2",
    ),
    (
        "m11 artifact differs from control",
        lambda: _delta_field("m11-skipped-k-tile", "visible_to_execution"),
        "yes (lowered artifact differs from control)",
        "Sec.5.2",
    ),
    # m07/m08 were recorded as caught at G3 (`L-TEMPLATE`), i.e. LATER than the manifest predicted.
    # That was a stale artifact: a fresh local run and the GPU box's silicon run both catch them at
    # G1 (`S-CAPABILITY`), which is exactly what the manifest predicted, so `agreement` is now
    # `match` rather than "caught LATER than predicted". Triangulated three ways before changing.
    (
        "m07 full gate (matches prediction)",
        lambda: _delta_field("m07-stages-mismatch", "full_gate"),
        "G1",
        "Sec.5.2",
    ),
    (
        "m08 full gate (matches prediction)",
        lambda: _delta_field("m08-bad-stride", "full_gate"),
        "G1",
        "Sec.5.2",
    ),
    ("m09 full gate", lambda: _delta_field("m09-no-transpose", "full_gate"), "G3", "Tab.3"),
    ("m01 full gate", lambda: _delta_field("m01-unknown-key", "full_gate"), "G0", "Tab.3"),
    # ---- E1, Table 5 (latency) ----------------------------------------------------------------
    ("E1 total rows", lambda: _latency_counts()[0], 31, "Tab.5, abstract"),
    ("E1 unavailable rows", lambda: _latency_counts()[1], 31, "Tab.5, abstract"),
    # ---- E1, cost model ------------------------------------------------------------------------
    ("cost qkv flops", lambda: int(_cost_field("qkv_proj", "flops")), 805306368, "Sec.5.4"),
    (
        "cost qkv bytes/block",
        lambda: int(_cost_field("qkv_proj", "bytes_per_block")),
        270336,
        "Sec.5.4",
    ),
    (
        "cost qkv shared",
        lambda: int(_cost_field("qkv_proj", "shared_bytes")),
        37888,
        "Sec.5.3, Sec.5.4",
    ),
    (
        "cost qkv register",
        lambda: int(_cost_field("qkv_proj", "register_bytes")),
        16384,
        "Sec.5.3, Sec.5.4",
    ),
    ("cost qkv occupancy", lambda: int(_cost_field("qkv_proj", "occupancy_hint")), 2, "Sec.5.4"),
    ("cost rows unsupported", _cost_unsupported, 4, "Sec.5.4"),
    # ---- E3, Table 4 (portability) ---------------------------------------------------------------
    (
        "E3 portable retarget cost",
        lambda: (
            int(_retarget("portable", "retarget-devicespec-only", "files_changed")),
            int(_retarget("portable", "retarget-devicespec-only", "pkir_edits")),
            _retarget("portable", "retarget-devicespec-only", "files_changed_list"),
        ),
        (1, 0, "devicespec.yaml"),
        "Tab.4, abstract, Sec.5.3",
    ),
    (
        "E3 portable deepest admitted",
        lambda: _retarget("portable", "retarget-devicespec-only", "deepest_admitted_gate"),
        "G3",
        "Tab.4, Sec.5.3",
    ),
    (
        "E3 as-scaffolded first rejection",
        lambda: (
            _retarget("as-scaffolded", "retarget-devicespec-only", "first_rejecting_gate"),
            _retarget("as-scaffolded", "retarget-devicespec-only", "first_rejecting_codes"),
        ),
        ("G1", "S-CAPACITY|S-CAPABILITY|S-CAPABILITY|S-CAPABILITY|S-PLACEMENT"),
        "Tab.4, Sec.5.3",
    ),
    (
        "E3 as-scaffolded capacity reason (256 B register)",
        lambda: _retarget("as-scaffolded", "retarget-devicespec-only", "reason"),
        "register footprint 16384 B exceeds memory_tiers.register.capacity_bytes 256 B",
        "Sec.5.3",
    ),
    (
        "E3 as-scaffolded repaired cost",
        lambda: (
            int(
                _retarget(
                    "as-scaffolded", "retarget-after-placement-rekey+tier-roles", "files_changed"
                )
            ),
            int(
                _retarget(
                    "as-scaffolded", "retarget-after-placement-rekey+tier-roles", "pkir_edits"
                )
            ),
            _retarget(
                "as-scaffolded",
                "retarget-after-placement-rekey+tier-roles",
                "deepest_admitted_gate",
            ),
        ),
        (2, 1, "G3"),
        "Tab.4, Sec.5.3",
    ),
    (
        "E3 default-placement repaired cost",
        lambda: (
            int(_retarget("default-placement", "retarget-after-tier-roles", "files_changed")),
            int(_retarget("default-placement", "retarget-after-tier-roles", "pkir_edits")),
            _retarget("default-placement", "retarget-after-tier-roles", "deepest_admitted_gate"),
        ),
        (2, 1, "G3"),
        "Tab.4",
    ),
    # ---- E4 ablation ---------------------------------------------------------------
    (
        "E4 graph/full editable set",
        lambda: _ablation_editable("graph/full"),
        "plan.yaml;kernels/qkv_proj.pkir.yaml",
        "Sec.5.5",
    ),
    (
        "E4 kernel/full editable set",
        lambda: _ablation_editable("kernel/full"),
        "kernels/qkv_proj.pkir.yaml",
        "Sec.5.5",
    ),
    # ---- The agent matrix, Table 6 (results/ only; the schema landed 2026-12-15T08:16Z) --
    (
        "agent graph/full+scratch admitted",
        lambda: (
            _agent_summary("graph/full", "scratch", "admitted"),
            _agent_summary("graph/full", "scratch", "runs"),
        ),
        ("2", "3"),
        "Tab.6, abstract, Sec.5.5",
    ),
    (
        "agent graph/full+scratch deepest gate",
        lambda: _agent_summary("graph/full", "scratch", "deepest_gate_admitted"),
        "G0x1;G3x2",
        "Tab.6, Sec.5.5",
    ),
    (
        "agent graph/full+unfused admitted",
        lambda: _agent_summary("graph/full", "unfused", "admitted"),
        "2",
        "Tab.6",
    ),
    (
        "agent graph/tests-only+unfused admitted",
        lambda: _agent_summary("graph/tests-only", "unfused", "admitted"),
        "3",
        "Tab.6, Sec.5.5",
    ),
    (
        "agent kernel/tests-only has no data",
        lambda: (
            _agent_summary("kernel/tests-only", "scratch", "agent_statuses"),
            _agent_summary("kernel/tests-only", "unfused", "agent_statuses"),
        ),
        ("runner-errorx3", "runner-errorx3"),
        "Tab.6, Sec.5.5",
    ),
    (
        "agent status counts",
        _agent_status_counts,
        {"admitted": 10, "agent-error": 6, "runner-error": 8},
        "Sec.5.5",
    ),
    (
        "agent totals (runs, api_calls, tokens, usd)",
        _agent_totals,
        (24, 23, 408631, 0.069836),
        "Tab.6, Sec.5.5",
    ),
    ("agent reasoning share of completion tokens (%)", _agent_reasoning_share, 96, "Sec.5.5"),
    (
        "agent runs that reached the agent (total, admitted, failed)",
        _agent_reached,
        (16, 10, 6),
        "Sec.5.5",
    ),
    (
        "agent token sums (prompt, completion, reasoning)",
        _agent_token_sums,
        (65329, 343302, 330092),
        "Sec.5.5",
    ),
    (
        "invalid-YAML failures by start state (bad, n)",
        _yaml_failures_by_start,
        {"scratch": (4, 9), "unfused": (0, 7)},
        "Sec.5.5",
    ),
    (
        "agent failures attributable to the proposed schedule",
        _schedule_rejections,
        0,
        "Sec.5.5 (the categorical claim)",
    ),
    # ---- DeviceSpec honesty markers ------------------------------------------------
    ("trn2 fields marked UNVERIFIED", _unverified_fields, 3, "Sec.2.3, Sec.6"),
    (
        "trn2 peak_flops declared empty",
        lambda: "peak_flops: {}" in _trn2_text(),
        True,
        "Sec.2.3, Sec.5.3",
    ),
    (
        "trn2 register capacity 256 B",
        lambda: "capacity_bytes: 256" in _trn2_text(),
        True,
        "Sec.5.3",
    ),
]


# Numbers in the paper that come from running a tool, not from a committed file.
UNCHECKABLE: list[tuple[str, str]] = [
    (
        "CPU suite: 257 passed, 37 deselected (at 3b6dc54, 2026-12-15T08:24:24Z)",
        '.conda/nomad/bin/python -m pytest -m "not gpu and not nki" -q',
    ),
    (
        "Neuron suite: 17 passed",
        "PATH=/opt/aws/neuron/bin:$PATH .conda/nomad-nki/bin/python -m pytest -m nki -q",
    ),
    (
        "7 added test files (2923 insertions) + 1 modified (3 lines) since e8d9b5c",
        "git diff --stat e8d9b5c HEAD -- tests/",
    ),
    (
        "portable PKIR md5 654d986cfb6ce19a9ed14e71013174d3 admitted G3 on sm86 and G1 on trn2",
        "nomad init qkv_proj <ws> --device {sm86,trn2}; cp the portable doc; "
        "nomad check <ws> --upto {G3,G1}",
    ),
    (
        "trn2 G5 admitted: NKI 3616 B, NEFF 6994 B, nki.simulate max_abs_err "
        "0.0625 / 0.0625 / 0.000244140625 over 3 shapes, 0 mismatched",
        "PATH=/opt/aws/neuron/bin:$PATH .conda/nomad-nki/bin/python "
        "-m nomad.harness.cli check <trn2-ws> --upto G5",
    ),
    (
        "sm86 lowered: qkv_proj.cu 6893 B, qkv_proj.ptx 23074 B, "
        ".version 9.2 .target sm_86, nvcc 13.2.86",
        "nomad check <sm86-ws> --upto G3 ; nvcc --version",
    ),
    (
        "trn2 occupancy_hint 774 == floor(29360128 / 37888)  [the Sec.6 self-reported bug]",
        "nomad cost <trn2-ws> --group qkv_proj",
    ),
    (
        "attention_block: 4 of 6 groups S-UNSUPPORTED; with a fused norm_gemm group, 3 of 5",
        "nomad init attention_block <ws>; nomad check <ws> --upto G3",
    ),
    (
        "fused template: 789 lines, 9798 B CUDA, 31 unit tests pass, "
        "footprint 43584 B scratch / 49408 B register",
        "wc -l src/nomad/lowering/cuda/fused_norm_gemm.py ; "
        "pytest tests/unit/test_lowering_fused.py -q",
    ),
    (
        "5 diagnostics when the legacy doc is retargeted to trn2 (the report cap is 5)",
        "nomad init qkv_proj <ws> --device trn2; cp the sm86 scaffold over kernels/; "
        "nomad check <ws> --upto G1",
    ),
    (
        "3 agent pilots, all 'model returned no content'; no cmd:agent record in any log.jsonl",
        "cat tmp/pilot0*.log ; grep '\"cmd\"' results/runs/*/log.jsonl",
    ),
    (
        "pilot-03 admitted G0/G1/G2 with 0 diagnostics, rejected at G3 L-TEMPLATE "
        "'expected fill, for, copy, copy'",
        "cat results/runs/pilot-03/log.jsonl results/runs/pilot-03/diagnostics/latest.json",
    ),
    (
        "Fisher exact p = 0.0885 two-tailed (4/9 scratch vs 0/7 unfused YAML failures)",
        "derived from the 'invalid-YAML failures by start state' check above with math.comb; "
        "a derivation, not an artifact -- re-derive if the matrix is re-run",
    ),
    (
        "nomad explain V-OOB / V-EQUIV strings quoted in Sec.3 (fixed 2026-12-15T08:33Z)",
        "nomad explain V-OOB ; nomad explain V-EQUIV ; nomad explain V-DEADLOCK",
    ),
    (
        "25 diagnostic codes",
        "grep -rhoE '\"[PSVLD]-[A-Z-]+\"' src/nomad --include=*.py | sort -u | wc -l",
    ),
    ("line counts in Sec.4", "wc -l src/nomad/**/*.py"),
]


def _divergence() -> list[str]:
    """Report any experiments/ CSV that differs from its results/ counterpart."""
    out: list[str] = []
    for relative in sorted(_EXPERIMENT_FILES):
        curated = ROOT / "experiments" / relative
        raw = ROOT / "results" / relative
        if not curated.is_file() or not raw.is_file():
            continue
        if curated.read_bytes() != raw.read_bytes():
            out.append(relative)
    return out


def main() -> int:
    global SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="print every checked value")
    parser.add_argument(
        "--source",
        choices=("experiments", "results"),
        default="experiments",
        help="which copy of the tables to check (default: the committed experiments/ copy)",
    )
    args = parser.parse_args()
    SOURCE = args.source

    diverged = _divergence()
    if diverged:
        print("WARNING: curated experiments/ and raw results/ disagree for:")
        for relative in diverged:
            print(f"  - {relative}")
        print(
            "  experiments/README.md §5 says experiments/ is a copy of results/. Re-copy, or\n"
            "  re-run the runner, before trusting either. Checking the "
            f"{args.source!r} copy.\n"
        )

    failures: list[str] = []
    for label, fetch, expected, where in CHECKS:
        try:
            actual = fetch()
        except Exception as exc:  # noqa: BLE001 - the reason belongs in the report
            failures.append(f"ERROR  {label} [{where}]: {type(exc).__name__}: {exc}")
            continue
        if actual != expected:
            failures.append(
                f"DRIFT  {label} [{where}]: artifact says {actual!r}, paper says {expected!r}"
            )
        elif args.show:
            print(f"ok     {label:48s} = {actual!r}   [{where}]")

    print()
    if failures:
        print(f"{len(failures)} problem(s) against the {args.source!r} copy:")
        for line in failures:
            print("  " + line)
        print("\nFix the PAPER to match the artifact, or re-run the experiment. Never the reverse.")
        return 1

    print(
        f"all {len(CHECKS)} artifact-backed numbers in report/main.tex "
        f"match the {args.source!r} copy."
    )
    print(
        f"\n{len(UNCHECKABLE)} further number(s) come from running a tool "
        "and must be re-run by hand:"
    )
    for label, command in UNCHECKABLE:
        print(f"  - {label}\n      $ {command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
