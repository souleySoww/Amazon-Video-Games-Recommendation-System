"""FastAPI service: loads the exported vectors + FAISS index at startup and serves the four
recommendation behaviours. Interactive docs at ``/docs`` (Swagger).

Online path for a logged-in user:
    PostgreSQL history  ->  user vector lookup  ->  FAISS top-100  ->  (LightGBM re-rank)
    ->  temperature sampling  ->  top-10.

If no retriever has been exported yet (``models/*_item_vecs.npy`` missing) the service still
runs in **popularity-only** mode, so the webapp can be demoed from day one.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query

from recsys.serving import Recommender

from . import db
from .ranker import LgbmReranker
from .schemas import Item, LatencyStat, Metrics, RecResponse

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "data/processed"))
# Prefer the two-tower export; fall back to MF-BPR. (name_item, name_user)
_CANDIDATES = [
    ("two_tower_item_vecs.npy", "two_tower_user_vecs.npy"),
    ("mfbpr_item_vecs.npy", "mfbpr_user_vecs.npy"),
]


def _load_vectors():
    for item_f, user_f in _CANDIDATES:
        ip, up = MODELS_DIR / item_f, MODELS_DIR / user_f
        if ip.exists():
            item_vecs = np.load(ip)
            user_vecs = np.load(up) if up.exists() else None
            return item_vecs, user_vecs, item_f.split("_item")[0]
    return None, None, None


@asynccontextmanager
async def lifespan(app: FastAPI):
    pop = db.popularity_order()
    item_vecs, user_vecs, name = _load_vectors()
    # The LightGBM re-rank activates only once the ranking artefacts are present (post-merge);
    # otherwise the service serves raw Two-Tower retrieval.
    reranker = LgbmReranker.maybe_load(MODELS_DIR, DATA_DIR) if item_vecs is not None else None
    app.state.pop_order = pop
    app.state.model_name = name
    app.state.rec = (
        Recommender(item_vecs, user_vecs, popularity=pop, reranker=reranker)
        if item_vecs is not None
        else None
    )
    app.state.reranked = reranker is not None
    app.state.latency = defaultdict(lambda: [0, 0.0])  # path -> [count, total_ms]
    yield


app = FastAPI(title="Amazon Video Games — Recommender API", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def _timing(request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    dt = (time.perf_counter() - t0) * 1000.0
    stat = request.app.state.latency[request.url.path.split("?")[0]]
    stat[0] += 1
    stat[1] += dt
    response.headers["X-Response-Time-ms"] = f"{dt:.1f}"
    return response


def _to_items(idxs: list[int]) -> list[Item]:
    meta = db.items_meta(idxs)
    out = []
    for i in idxs:
        m = meta.get(int(i), {})
        out.append(Item(item_idx=int(i), **{k: m.get(k) for k in
                   ("item_id", "title", "main_category", "price", "image_url")}))
    return out


def _popular_only(k: int, exclude=None) -> list[int]:
    exclude = exclude or set()
    return [int(i) for i in app.state.pop_order if int(i) not in exclude][:k]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics", response_model=Metrics)
def metrics():
    rec = app.state.rec
    lat = [
        LatencyStat(endpoint=p, count=c, avg_ms=round(t / c, 2))
        for p, (c, t) in app.state.latency.items()
        if c
    ]
    return Metrics(
        backend=(rec.index.backend if rec else "none"),
        personalized=bool(rec and rec.personalized),
        reranked=bool(getattr(app.state, "reranked", False)),
        latency=sorted(lat, key=lambda s: s.endpoint),
    )


@app.get("/popular", response_model=RecResponse)
def popular(k: int = Query(10, ge=1, le=50)):
    idxs = app.state.rec.popular(k)["items"] if app.state.rec else _popular_only(k)
    return RecResponse(model="Popular right now", items=_to_items(idxs))


@app.get("/recommend/{user_idx}", response_model=RecResponse)
def recommend(
    user_idx: int,
    k: int = Query(10, ge=1, le=50),
    temperature: float = Query(1.0, ge=0.0, le=5.0),
):
    history = db.user_history(user_idx)
    rec = app.state.rec
    if rec is None:
        idxs = _popular_only(k, exclude=set(history))
        return RecResponse(model="Popular right now (no retriever)", user_idx=user_idx,
                           items=_to_items(idxs))
    # Exclude both recent (test-period) activity and anything the user already saw in training,
    # so retrieval/ranking operate on the same candidate pool as the notebooks.
    exclude = set(history)
    if rec.reranker is not None:
        exclude |= rec.reranker.seen.get(int(user_idx), set())
    out = rec.recommend(user_idx, history=list(exclude), k=k, temperature=temperature)
    return RecResponse(model=out["model"], user_idx=user_idx, items=_to_items(out["items"]))


@app.get("/items/search", response_model=RecResponse)
def items_search(q: str = Query(..., min_length=1), k: int = Query(24, ge=1, le=60)):
    """Search the catalogue by title so the UI can pick any item (not just popular ones)."""
    fields = ("item_id", "title", "main_category", "price", "image_url")
    items = [
        Item(item_idx=int(r["item_idx"]), **{c: r.get(c) for c in fields})
        for r in db.search_items(q, k)
    ]
    return RecResponse(model="Search", items=items)


@app.get("/similar/{item_idx}", response_model=RecResponse)
def similar(item_idx: int, k: int = Query(10, ge=1, le=50)):
    if app.state.rec is None:
        raise HTTPException(503, "No retriever exported yet (item embeddings unavailable).")
    out = app.state.rec.similar(item_idx, k=k)
    return RecResponse(model=out["model"], items=_to_items(out["items"]))


@app.get("/because-you-liked/{user_idx}", response_model=RecResponse)
def because_you_liked(user_idx: int, k: int = Query(10, ge=1, le=50)):
    if app.state.rec is None:
        raise HTTPException(503, "No retriever exported yet (item embeddings unavailable).")
    history = db.user_history(user_idx, only_positive=True)
    out = app.state.rec.because_you_liked(history, k=k)
    seed = _to_items([out["seed"]])[0] if out.get("seed") is not None else None
    return RecResponse(model=out["model"], user_idx=user_idx, seed=seed,
                       items=_to_items(out["items"]))


@app.get("/users/sample")
def users_sample(limit: int = Query(20, ge=1, le=100)):
    """A handful of user_idx that have served-period history (for the demo login picker)."""
    return {"user_idx": db.sample_user_idxs(limit)}
