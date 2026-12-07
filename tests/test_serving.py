"""Unit tests for the online serving logic (NumPy path; FAISS-free)."""

import numpy as np

from recsys.serving import Recommender, VectorIndex


def _toy(n_items=12, n_users=5, dim=4, seed=0):
    rng = np.random.default_rng(seed)
    item_vecs = rng.normal(size=(n_items, dim)).astype("float32")
    user_vecs = rng.normal(size=(n_users, dim)).astype("float32")
    popularity = np.arange(n_items)[::-1].copy()  # item 11 most popular
    return item_vecs, user_vecs, popularity


def test_vector_index_topk_matches_bruteforce():
    item_vecs, user_vecs, _ = _toy()
    idx = VectorIndex(item_vecs, use_faiss=False)
    q = user_vecs[0]
    items, scores = idx.search(q, 5)
    brute = np.argsort(-(item_vecs @ q))[:5]
    assert list(items) == list(brute)
    assert scores[0] >= scores[-1]  # sorted descending


def test_popular_respects_order_and_exclude():
    item_vecs, user_vecs, pop = _toy()
    rec = Recommender(item_vecs, user_vecs, pop, use_faiss=False)
    out = rec.popular(k=3)
    assert out["items"] == [11, 10, 9]
    out2 = rec.popular(k=3, exclude={11, 10})
    assert out2["items"] == [9, 8, 7]


def test_recommend_excludes_history_and_returns_k():
    item_vecs, user_vecs, pop = _toy()
    rec = Recommender(item_vecs, user_vecs, pop, use_faiss=False)
    history = [0, 1, 2]
    out = rec.recommend(user_idx=0, history=history, k=5, temperature=0.0)
    assert out["model"] == "Two-tower retrieval"
    assert len(out["items"]) == 5
    assert not (set(out["items"]) & set(history))


def test_recommend_unknown_user_falls_back_to_popularity():
    item_vecs, user_vecs, pop = _toy()
    rec = Recommender(item_vecs, user_vecs, pop, use_faiss=False)
    out = rec.recommend(user_idx=999, history=None, k=4, temperature=0.0)
    assert "cold start" in out["model"]
    assert out["items"] == [11, 10, 9, 8]


def test_popularity_only_mode_without_vectors():
    item_vecs, _, pop = _toy()
    rec = Recommender(item_vecs, user_vecs=None, popularity=pop, use_faiss=False)
    assert rec.personalized is False
    out = rec.recommend(user_idx=0, k=3, temperature=0.0)
    assert out["items"] == [11, 10, 9]


def test_similar_excludes_self_and_ranks_by_cosine():
    item_vecs, user_vecs, pop = _toy()
    rec = Recommender(item_vecs, user_vecs, pop, use_faiss=False)
    out = rec.similar(item_idx=3, k=4)
    assert 3 not in out["items"]
    assert len(out["items"]) == 4


def test_temperature_sampling_varies_but_zero_is_deterministic():
    item_vecs, user_vecs, pop = _toy(n_items=50)
    rec = Recommender(item_vecs, user_vecs, pop, use_faiss=False)
    a = rec.recommend(0, k=5, temperature=0.0)["items"]
    b = rec.recommend(0, k=5, temperature=0.0)["items"]
    assert a == b  # deterministic
    hot = rec.recommend(0, k=5, temperature=1.0)["items"]
    assert len(set(hot)) == 5  # no duplicates when sampling without replacement


def test_because_you_liked_seeds_on_newest_history_item():
    item_vecs, user_vecs, pop = _toy()
    rec = Recommender(item_vecs, user_vecs, pop, use_faiss=False)
    # history arrives newest-first (API orders by ts DESC) -> seed is the first element.
    out = rec.because_you_liked(history=[7, 5, 2], k=3)
    assert out["seed"] == 7
    assert 7 not in out["items"]
    empty = rec.because_you_liked(history=[], k=3)
    assert empty["seed"] is None


def test_reranker_reorders_candidates_and_sets_badge():
    item_vecs, user_vecs, pop = _toy(n_items=30)
    seen = {}

    def reverse_reranker(user_idx, items, retrieval_rank):
        # Record what the stage received, then return the candidates reversed.
        seen["items"] = np.asarray(items)
        seen["ranks"] = np.asarray(retrieval_rank)
        rev = np.asarray(items)[::-1]
        return rev, np.arange(len(rev))[::-1].astype(float)

    base = Recommender(item_vecs, user_vecs, pop, use_faiss=False)
    ranked = Recommender(item_vecs, user_vecs, pop, use_faiss=False, reranker=reverse_reranker)

    out = ranked.recommend(user_idx=0, history=[0, 1], k=5, temperature=0.0)
    assert out["model"] == "Two-tower + LightGBM"
    # retrieval_rank handed to the re-ranker is 1..N over the *kept* candidates, no seen items.
    assert list(seen["ranks"]) == list(range(1, len(seen["items"]) + 1))
    assert not ({int(i) for i in seen["items"]} & {0, 1})
    # The re-ranked order (reversed) differs from the raw retrieval order.
    raw = base.recommend(user_idx=0, history=[0, 1], k=5, temperature=0.0)["items"]
    assert out["items"] != raw
    assert out["items"] == [int(i) for i in seen["items"][::-1][:5]]
