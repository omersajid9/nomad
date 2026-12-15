"""Rewrite exploration is over subsets (which rules) and orders (when they apply)."""

from __future__ import annotations

from nomad.graph.catalog import load_catalog
from nomad.graph.rewrites import apply_rule, feasible_sequences, initial_facts
from nomad.graph.schema import GraphDoc
from nomad.reference.block import graph_attention_block


def block():
    return GraphDoc.model_validate(graph_attention_block())


def test_order_matters_for_norm_rules():
    graph = block()
    facts = initial_facts(graph)
    assert facts.norm_to_linear and facts.norm_has_gain
    assert apply_rule(facts, "norm_as_row_scale")[0] is None
    after_fold, reason = apply_rule(facts, "fold_norm_gain")
    assert reason is None and after_fold is not None
    assert apply_rule(after_fold, "norm_as_row_scale")[0] is not None


def test_feasible_sequences_are_order_sensitive():
    sequences = feasible_sequences(block(), load_catalog())
    assert ("fold_norm_gain", "norm_as_row_scale") in sequences
    assert ("norm_as_row_scale", "fold_norm_gain") not in sequences
    assert ("norm_as_row_scale",) not in sequences
    # `fold_attn_scale` was WITHDRAWN from the catalog on 2026-12-15: it set
    # `Facts.attn_scale_folded` and nothing consumed it, so a plan that applied it still scored
    # Q.K^T unscaled (153,435 of 157,696 elements wrong at the block's first G4). The action space
    # is two rules now, and these counts are what that costs -- see src/nomad/graph/catalog/v0.yaml.
    assert len(sequences) == 2
    assert all(len(set(sequence)) == len(sequence) for sequence in sequences)


def test_depth_limit():
    sequences = feasible_sequences(block(), load_catalog(), max_depth=1)
    # only `fold_norm_gain` is applicable to the block at depth 1: `norm_as_row_scale` requires the
    # gain folded first, and `fold_attn_scale` is withdrawn (see above).
    assert {sequence[0] for sequence in sequences} == {"fold_norm_gain"}
    assert all(len(sequence) == 1 for sequence in sequences)
