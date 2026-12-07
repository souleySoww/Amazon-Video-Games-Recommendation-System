"""Ranking metrics for top-K recommendation: Recall@K, NDCG@K, catalog coverage.

A recommendation is a *ranked* list of item ids per user. Ground truth is the set of
items the user actually liked (positive = rating >= 4) in the held-out period. We use
binary relevance: an item is relevant if it is in the user's ground-truth set.

These functions are model-agnostic: the retrieval models (MF-BPR, Two-Tower) and the
ranker will reuse them. The evaluation *protocol* (which users/items are eligible) lives
in the notebooks, not here.
"""

from __future__ import annotations

import numpy as np


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    """Fraction of the user's relevant items that appear in the top-k list."""
    if not relevant:
        return np.nan
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    """Position-weighted ranking quality in [0, 1] (binary relevance).

    DCG credits a hit at position i (0-indexed) with 1/log2(i+2); IDCG is the DCG of
    the best possible ordering (all relevant items first).
    """
    if not relevant:
        return np.nan
    dcg = sum(
        1.0 / np.log2(i + 2)
        for i, item in enumerate(recommended[:k])
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg else 0.0


def catalog_coverage(recommendations: dict, n_items: int) -> float:
    """Share of the catalog that appears in at least one user's recommendation list."""
    recommended = set()
    for recs in recommendations.values():
        recommended.update(recs)
    return len(recommended) / n_items


def evaluate(
    recommendations: dict,
    ground_truth: dict,
    n_items: int,
    ks_recall=(20, 50),
    k_ndcg: int = 10,
) -> dict:
    """Average metrics over all users that have at least one ground-truth item.

    recommendations : dict user_id -> ranked list of item ids
    ground_truth    : dict user_id -> set of relevant item ids
    n_items         : catalog size used as the coverage denominator
    """
    users = [u for u, rel in ground_truth.items() if rel]
    out = {}
    for k in ks_recall:
        out[f"Recall@{k}"] = float(
            np.mean(
                [
                    recall_at_k(recommendations.get(u, []), ground_truth[u], k)
                    for u in users
                ]
            )
        )
    out[f"NDCG@{k_ndcg}"] = float(
        np.mean(
            [
                ndcg_at_k(recommendations.get(u, []), ground_truth[u], k_ndcg)
                for u in users
            ]
        )
    )
    out["Coverage"] = catalog_coverage(recommendations, n_items)
    return out
