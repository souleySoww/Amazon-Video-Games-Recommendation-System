"""Unit tests for the MMR re-ranking (src/recsys/mmr.py)."""

import numpy as np

from recsys.mmr import intra_list_diversity, mmr_rerank


def _two_clusters():
    # Two tight clusters (A near [1,0], B near [0,1]); relevance favours cluster A.
    vecs = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]])
    rel = np.array([1.0, 0.9, 0.3, 0.2])
    return rel, vecs


def test_lambda_one_is_pure_relevance_order():
    rel, vecs = _two_clusters()
    order = mmr_rerank(rel, vecs, lambda_=1.0, k=4)
    assert order == list(np.argsort(-rel))


def test_selects_k_items_and_no_duplicates():
    rel, vecs = _two_clusters()
    order = mmr_rerank(rel, vecs, lambda_=0.5, k=3)
    assert len(order) == 3
    assert len(set(order)) == 3


def test_k_capped_at_candidate_count():
    rel, vecs = _two_clusters()
    assert len(mmr_rerank(rel, vecs, lambda_=0.5, k=10)) == 4


def test_diversity_increases_as_lambda_drops():
    rel, vecs = _two_clusters()
    top_relevance = vecs[mmr_rerank(rel, vecs, lambda_=1.0, k=2)]
    top_diverse = vecs[mmr_rerank(rel, vecs, lambda_=0.3, k=2)]
    # Pure relevance keeps the two near-duplicate cluster-A items; MMR spreads across clusters.
    assert intra_list_diversity(top_diverse) > intra_list_diversity(top_relevance)


def test_intra_list_diversity_bounds():
    orthogonal = np.array([[1.0, 0.0], [0.0, 1.0]])
    identical = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert abs(intra_list_diversity(orthogonal) - 1.0) < 1e-9
    assert abs(intra_list_diversity(identical)) < 1e-9
    assert intra_list_diversity(np.array([[1.0, 0.0]])) == 0.0
