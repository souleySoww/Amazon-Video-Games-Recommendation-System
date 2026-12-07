"""PostgreSQL access for the API: user history, item metadata, popularity order.

Thin SQLAlchemy-Core helpers (no ORM). The connection string comes from ``DATABASE_URL``
(set by docker-compose), e.g. ``postgresql+psycopg2://recsys:recsys@postgres:5432/recsys``.
"""

from __future__ import annotations

import os

import numpy as np
from sqlalchemy import create_engine, text

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg2://recsys:recsys@localhost:5432/recsys"
)

_engine = create_engine(DATABASE_URL, pool_pre_ping=True, future=True)


def engine():
    return _engine


def popularity_order() -> np.ndarray:
    """All item_idx ordered by descending train frequency (the popularity baseline)."""
    sql = text("SELECT item_idx FROM items ORDER BY train_pop DESC, item_idx ASC")
    with _engine.connect() as c:
        rows = c.execute(sql).scalars().all()
    return np.asarray(rows, dtype=np.int64)


def user_exists(user_idx: int) -> bool:
    sql = text("SELECT 1 FROM users WHERE user_idx = :u LIMIT 1")
    with _engine.connect() as c:
        return c.execute(sql, {"u": int(user_idx)}).first() is not None


def user_history(user_idx: int, only_positive: bool = False) -> list[int]:
    """Item_idx the user interacted with in the served (test) period, newest first.

    This is the logged-in user's "recent activity" — interactions the retriever was **not**
    trained on, which is what the webapp serves against.
    """
    cond = "AND is_pos = 1" if only_positive else ""
    sql = text(
        f"SELECT item_idx FROM interactions WHERE user_idx = :u {cond} ORDER BY ts DESC"
    )
    with _engine.connect() as c:
        return [int(x) for x in c.execute(sql, {"u": int(user_idx)}).scalars().all()]


def items_meta(idxs: list[int]) -> dict[int, dict]:
    """Map item_idx -> {title, main_category, price, image_url, item_id}."""
    if not idxs:
        return {}
    sql = text(
        "SELECT item_idx, item_id, title, main_category, price, image_url "
        "FROM items WHERE item_idx = ANY(:ids)"
    )
    with _engine.connect() as c:
        rows = c.execute(sql, {"ids": [int(i) for i in idxs]}).mappings().all()
    return {int(r["item_idx"]): dict(r) for r in rows}


def search_items(query: str, limit: int = 24) -> list[dict]:
    """Items whose title matches ``query`` (case-insensitive), most popular first."""
    sql = text(
        "SELECT item_idx, item_id, title, main_category, price, image_url "
        "FROM items WHERE title ILIKE :q ORDER BY train_pop DESC, item_idx ASC LIMIT :n"
    )
    with _engine.connect() as c:
        rows = c.execute(sql, {"q": f"%{query.strip()}%", "n": int(limit)}).mappings().all()
    return [dict(r) for r in rows]


def sample_user_idxs(limit: int = 20) -> list[int]:
    """A few user_idx that actually have served-period history (for the demo picker)."""
    sql = text(
        "SELECT DISTINCT user_idx FROM interactions ORDER BY user_idx LIMIT :n"
    )
    with _engine.connect() as c:
        return [int(x) for x in c.execute(sql, {"n": int(limit)}).scalars().all()]
