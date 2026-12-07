"""Offline ETL: load the processed parquet into PostgreSQL.

Fills three tables (see ``db/init.sql``):
  * ``items``        — train-universe items + metadata + ``train_pop`` (popularity baseline),
  * ``users``        — every user seen in the data,
  * ``interactions`` — the **test-period** interactions, used as the logged-in user's history.

Idempotent: it clears the tables first, so re-running refreshes the demo data. Run it once
after the DB is up (docker-compose does this automatically via the ``etl`` service).

    python -m etl.populate_db
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

DATA_DIR = Path(os.environ.get("DATA_DIR", "data/processed"))
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg2://recsys:recsys@localhost:5432/recsys"
)
HISTORY_SPLIT = os.environ.get("HISTORY_SPLIT", "test")  # what counts as "recent activity"


def main() -> None:
    engine = create_engine(DATABASE_URL, future=True)
    inter = pd.read_parquet(DATA_DIR / "interactions.parquet")
    meta = pd.read_parquet(DATA_DIR / "items_meta.parquet")

    # --- items: train universe only (item_idx is null for non-train items) -----------
    meta = meta[meta["item_idx"].notna()].copy()
    meta["item_idx"] = meta["item_idx"].astype(int)
    pop = (
        inter[inter["split"] == "train"]
        .groupby("item_idx")
        .size()
        .rename("train_pop")
    )
    items = meta.merge(pop, on="item_idx", how="left")
    items["train_pop"] = items["train_pop"].fillna(0).astype(int)
    items = items[
        ["item_idx", "item_id", "title", "main_category", "price", "image_url", "train_pop"]
    ].drop_duplicates("item_idx")

    # --- users: everyone seen in the data ---------------------------------------------
    users = (
        inter[["user_idx", "user_id"]]
        .dropna()
        .drop_duplicates("user_idx")
        .astype({"user_idx": int})
    )

    # --- interactions: the served (test) period only ----------------------------------
    # Drop test rows whose user/item never appeared in training (no index): the models can't
    # serve them, and they carry NA ids that would break the int cast below.
    hist = inter[inter["split"] == HISTORY_SPLIT][
        ["user_idx", "item_idx", "rating", "is_pos", "split", "timestamp"]
    ].rename(columns={"timestamp": "ts"})
    hist = hist.dropna(subset=["user_idx", "item_idx"])
    hist = hist.astype({"user_idx": int, "item_idx": int, "is_pos": int})

    with engine.begin() as c:
        c.execute(text("TRUNCATE users, items, interactions RESTART IDENTITY"))
    users.to_sql("users", engine, if_exists="append", index=False, chunksize=5000)
    items.to_sql("items", engine, if_exists="append", index=False, chunksize=5000)
    hist.to_sql("interactions", engine, if_exists="append", index=False, chunksize=5000)

    print(f"inserted: {len(users)} users, {len(items)} items, {len(hist)} interactions "
          f"(history split = {HISTORY_SPLIT!r})")


if __name__ == "__main__":
    main()
