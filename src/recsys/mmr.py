"""Maximal Marginal Relevance (MMR) re-ranking — Part 6 bonus.

Re-orders a candidate list to trade relevance against intra-list diversity. At each step it
greedily picks the item maximising::

    lambda * rel(i)  -  (1 - lambda) * max_{j in selected} sim(i, j)

``rel`` is the relevance score (min-max normalised per list so it is comparable to the cosine
term) and ``sim`` is cosine similarity on the learned item embeddings. ``lambda_=1`` is pure
relevance (the original ranking); ``lambda_=0`` is pure diversity.
"""

from __future__ import annotations

import numpy as np


def _unit(vectors: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors, dtype="float64")
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(norm, 1e-8, None)


def mmr_rerank(
    relevance: np.ndarray, item_vectors: np.ndarray, lambda_: float = 0.5, k: int = 10
) -> list[int]:
    """Return the indices of the ``k`` selected candidates, in MMR selection order.

    ``relevance`` and ``item_vectors`` are aligned over the same candidate list. The result
    indexes into that list.
    """
    relevance = np.asarray(relevance, dtype="float64")
    n = len(relevance)
    k = int(min(k, n))
    span = relevance.max() - relevance.min()
    rel = (relevance - relevance.min()) / span if span > 0 else np.zeros(n)
    sim = _unit(item_vectors) @ _unit(item_vectors).T

    chosen = np.zeros(n, dtype=bool)
    max_sim = np.zeros(n)  # max similarity of each candidate to the already-selected set
    order: list[int] = []
    for _ in range(k):
        score = lambda_ * rel - (1.0 - lambda_) * max_sim
        score[chosen] = -np.inf
        j = int(np.argmax(score))
        order.append(j)
        chosen[j] = True
        max_sim = np.maximum(max_sim, sim[j])
    return order


def intra_list_diversity(item_vectors: np.ndarray) -> float:
    """Mean pairwise dissimilarity ``1 - cosine`` within a list (0 for fewer than 2 items)."""
    v = _unit(item_vectors)
    if len(v) < 2:
        return 0.0
    sim = v @ v.T
    upper = np.triu_indices(len(v), k=1)
    return float(1.0 - sim[upper].mean())
