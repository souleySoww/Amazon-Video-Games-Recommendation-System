"""Online serving logic for the demo webapp (retrieval + optional re-rank).

Framework-free and PyTorch-free: it works on the **precomputed vectors** exported by the
retrieval notebook (``*_user_vecs.npy`` / ``*_item_vecs.npy``). A logged-in user's vector is
a table lookup; an unknown / logged-out user falls back to popularity (cold start). Nearest
-neighbour search uses **FAISS** when it is importable and an identical NumPy fallback
otherwise, so the exact ranking + sampling logic is unit-testable in CI without installing
FAISS or Torch.

Everything is in integer ``item_idx`` / ``user_idx`` space. The web layer (FastAPI) maps the
returned ``item_idx`` values to titles / images via PostgreSQL.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

try:  # FAISS is used in the API container; CI exercises the NumPy fallback.
    import faiss

    _HAS_FAISS = True
except ImportError:  # pragma: no cover - env without faiss
    faiss = None
    _HAS_FAISS = False


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norm, 1e-8, None)


class VectorIndex:
    """Inner-product top-k over item vectors (FAISS ``IndexFlatIP``; NumPy fallback)."""

    def __init__(self, item_vecs: np.ndarray, use_faiss: bool = True):
        self.item_vecs = np.ascontiguousarray(item_vecs, dtype="float32")
        self.n, self.dim = self.item_vecs.shape
        self._index = None
        if use_faiss and _HAS_FAISS:
            self._index = faiss.IndexFlatIP(self.dim)
            self._index.add(self.item_vecs)

    @property
    def backend(self) -> str:
        return "faiss" if self._index is not None else "numpy"

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (item_idx, score) for the top-k items by inner product with ``query``."""
        q = np.ascontiguousarray(query, dtype="float32").reshape(1, -1)
        k = int(min(k, self.n))
        if self._index is not None:
            scores, items = self._index.search(q, k)
            return items[0], scores[0]
        s = self.item_vecs @ q[0]
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return top.astype(np.int64), s[top]


class Recommender:
    """Serve the four webapp behaviours from exported vectors + a popularity fallback.

    Parameters
    ----------
    item_vecs : (n_items, d) exported item vectors; row index == ``item_idx``.
    user_vecs : (n_users, d) exported user vectors; row index == ``user_idx``. ``None`` puts
        the recommender in popularity-only mode (e.g. before the retriever is trained).
    popularity : item_idx ordered by descending train frequency (the popularity baseline).
        Defaults to natural order, which is only meaningful once a real order is supplied.
    reranker : optional callable ``(user_idx, items, retrieval_rank) -> (items, scores)`` that
        re-orders the retrieved candidates (the LightGBM stage). ``None`` serves the raw
        Two-Tower retrieval order. Kept as an injected callable so this module stays free of
        LightGBM / the ranking feature code and remains unit-testable in CI.
    """

    def __init__(
        self,
        item_vecs: np.ndarray,
        user_vecs: np.ndarray | None = None,
        popularity: np.ndarray | None = None,
        use_faiss: bool = True,
        seed: int = 42,
        reranker: Callable[[int, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
        | None = None,
    ):
        self.index = VectorIndex(item_vecs, use_faiss=use_faiss)
        self.item_vecs = self.index.item_vecs
        self.n_items = self.index.n
        self.reranker = reranker
        self.user_vecs = None if user_vecs is None else np.asarray(user_vecs, dtype="float32")
        if popularity is None:
            self.popularity = np.arange(self.n_items, dtype=np.int64)
        else:
            self.popularity = np.asarray(popularity, dtype=np.int64)
        self._unit = _l2_normalize(self.item_vecs)  # for cosine "similar"
        self.rng = np.random.default_rng(seed)

    # -- helpers -----------------------------------------------------------------
    @property
    def personalized(self) -> bool:
        """True when a retriever has been exported (otherwise popularity-only)."""
        return self.user_vecs is not None

    def knows_user(self, user_idx: int | None) -> bool:
        return (
            self.user_vecs is not None
            and user_idx is not None
            and 0 <= int(user_idx) < len(self.user_vecs)
        )

    def _sample(self, items: np.ndarray, scores: np.ndarray, k: int, temperature: float):
        """Top-k deterministically when ``temperature<=0``; else softmax sampling (variety).

        Scores are standardised (z-score) before the softmax so the temperature means the same
        thing whatever the score scale — bounded dot products from retrieval or unbounded
        LightGBM scores from the re-ranker. Sampling is restricted to the strongest candidates
        (a small pool) so "variety" reshuffles good items rather than surfacing the long tail.
        """
        items = np.asarray(items)
        scores = np.asarray(scores, dtype="float64")
        k = int(min(k, len(items)))
        if temperature is None or temperature <= 0 or k >= len(items):
            return items[:k]
        pool = int(min(len(items), max(4 * k, 20)))
        items, scores = items[:pool], scores[:pool]
        std = scores.std()
        z = (scores - scores.mean()) / std if std > 0 else np.zeros_like(scores)
        logits = z / float(temperature)
        logits = logits - logits.max()
        p = np.exp(logits)
        p = p / p.sum()
        chosen = self.rng.choice(len(items), size=k, replace=False, p=p)
        return items[chosen]

    # -- behaviours --------------------------------------------------------------
    def popular(self, k: int = 10, exclude: set[int] | None = None) -> dict:
        """Homepage (logged out): trending items (popularity baseline)."""
        exclude = exclude or set()
        items = [int(i) for i in self.popularity if int(i) not in exclude][:k]
        return {"model": "Popular right now", "items": items}

    def recommend(
        self,
        user_idx: int | None,
        history: list[int] | None = None,
        k: int = 10,
        candidate_k: int = 100,
        temperature: float = 1.0,
    ) -> dict:
        """Homepage (logged in): personalized top-k, with popularity cold-start fallback.

        Flow: user-tower vector lookup -> top-``candidate_k`` retrieval (already-seen items
        dropped first, so ``retrieval_rank`` is 1..N over the *kept* candidates, exactly as the
        ranking notebooks build it) -> optional LightGBM re-rank -> temperature sampling ->
        top-k. ``history`` is the exclusion set the caller supplies (train-seen ∪ recent
        activity); dropping it before ranking keeps the candidate set identical to training.
        """
        exclude = {int(i) for i in (history or [])}
        if not self.knows_user(user_idx):
            out = self.popular(k, exclude=exclude)
            out["model"] = "Popular right now (cold start)"
            return out
        # Over-fetch so that, after removing seen items, we still have candidate_k candidates.
        search_k = min(self.n_items, candidate_k + len(exclude))
        items, scores = self.index.search(self.user_vecs[int(user_idx)], search_k)
        keep = [j for j in range(len(items)) if int(items[j]) not in exclude][:candidate_k]
        items, scores = items[keep], scores[keep]
        model = "Two-tower retrieval"
        if self.reranker is not None and len(items):
            retrieval_rank = np.arange(1, len(items) + 1)
            items, scores = self.reranker(int(user_idx), items, retrieval_rank)
            model = "Two-tower + LightGBM"
        picked = self._sample(items, scores, k, temperature)
        return {"model": model, "items": [int(i) for i in picked]}

    def similar(self, item_idx: int, k: int = 10) -> dict:
        """Item page: nearest items by cosine similarity on the learned embeddings."""
        item_idx = int(item_idx)
        s = self._unit @ self._unit[item_idx]
        s[item_idx] = -np.inf
        kk = int(min(k, self.n_items - 1))
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top])]
        return {"model": "Item embedding similarity", "items": [int(i) for i in top]}

    def because_you_liked(self, history: list[int] | None, k: int = 10) -> dict:
        """"Because you liked X": pick a seed from history, return items similar to it.

        ``history`` arrives newest-first (the API orders by descending timestamp), so the seed
        is ``history[0]`` — the user's most recent liked item.
        """
        history = [int(i) for i in (history or []) if 0 <= int(i) < self.n_items]
        if not history:
            out = self.popular(k)
            out["model"] = "Popular right now (no history)"
            out["seed"] = None
            return out
        seed = history[0]
        out = self.similar(seed, k)
        out["model"] = "Item embedding similarity"
        out["seed"] = seed
        return out
