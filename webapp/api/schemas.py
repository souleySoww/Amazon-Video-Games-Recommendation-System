"""Pydantic response models (shape of the JSON + Swagger docs at /docs)."""

from __future__ import annotations

from pydantic import BaseModel


class Item(BaseModel):
    item_idx: int
    item_id: str | None = None
    title: str | None = None
    main_category: str | None = None
    price: float | None = None
    image_url: str | None = None


class RecResponse(BaseModel):
    model: str  # badge shown in the UI, e.g. "Two-tower retrieval"
    user_idx: int | None = None
    seed: Item | None = None  # for /because-you-liked
    items: list[Item]


class LatencyStat(BaseModel):
    endpoint: str
    count: int
    avg_ms: float


class Metrics(BaseModel):
    backend: str  # "faiss" or "numpy"
    personalized: bool  # whether a retriever is loaded
    reranked: bool  # whether the LightGBM re-rank stage is active
    latency: list[LatencyStat]
