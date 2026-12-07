"""Unit tests for the ranking metrics, on tiny hand-checked examples."""

import numpy as np

from recsys.metrics import catalog_coverage, evaluate, ndcg_at_k, recall_at_k


def test_recall_counts_hits_over_relevant():
    # 1 hit ("b") out of 2 relevant items -> 0.5
    assert recall_at_k(["a", "b", "c"], {"b", "z"}, 3) == 0.5


def test_recall_respects_k():
    # "c" is at position 2, outside the top-2 window
    assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0.0


def test_recall_nan_when_no_relevant():
    assert np.isnan(recall_at_k(["a", "b"], set(), 5))


def test_ndcg_perfect_ordering_is_one():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == 1.0


def test_ndcg_rewards_higher_rank():
    top = ndcg_at_k(["a", "x"], {"a"}, 2)
    low = ndcg_at_k(["x", "a"], {"a"}, 2)
    assert top > low


def test_ndcg_nan_when_no_relevant():
    assert np.isnan(ndcg_at_k(["a"], set(), 3))


def test_coverage_is_distinct_items_over_catalog():
    recs = {"u1": ["a", "b"], "u2": ["b", "c"]}
    assert catalog_coverage(recs, 4) == 0.75  # {a, b, c} / 4


def test_evaluate_returns_expected_keys_and_values():
    recs = {"u1": ["a", "b", "c"]}
    gt = {"u1": {"a"}}
    out = evaluate(recs, gt, n_items=3, ks_recall=(2,), k_ndcg=2)
    assert set(out) == {"Recall@2", "NDCG@2", "Coverage"}
    assert out["Recall@2"] == 1.0
    assert out["NDCG@2"] == 1.0
    assert out["Coverage"] == 1.0  # {a, b, c} / 3
