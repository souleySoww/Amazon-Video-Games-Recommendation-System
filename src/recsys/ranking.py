"""Feature engineering for the LightGBM ranking stage (Part 4).

One row per (user, candidate item). Features are built **only from past interactions** up to a
``cutoff`` timestamp, so the same function produces the training, validation and test feature
tables without leakage — and the webapp rebuilds the exact same features at serving time. The
notebooks (``02_…`` for train/val, ``04_…`` for test) and the serving layer must all import
this one function so train/serve features can never drift.

``candidates`` carries ``user_idx, item_idx`` (plus pass-through columns such as
``retrieval_rank`` and ``label``); ``past`` carries ``user_idx, item_idx, rating, is_pos,
timestamp`` (timestamps are epoch **milliseconds**). ``cutoff`` is the snapshot time: nothing
after it may appear in ``past``.
"""

from __future__ import annotations

import pandas as pd

DAY_MS = 24 * 60 * 60 * 1000
# Columns that are keys / targets, never fed to the model.
NON_FEATURE_COLUMNS = ("user_idx", "item_idx", "label")


def feature_columns(features: pd.DataFrame) -> list[str]:
    """Ordered prediction columns = every column except the ids and the label."""
    return [c for c in features.columns if c not in NON_FEATURE_COLUMNS]


def add_ranking_features(
    candidates: pd.DataFrame, past: pd.DataFrame, cutoff: float
) -> pd.DataFrame:
    """Attach the 14 ranking features to ``candidates`` from history before ``cutoff``.

    Returns ``candidates`` plus: user_interactions, user_mean_rating, user_positive_rate,
    item_interactions, item_mean_rating, item_positive_rate, user_recency_days, item_age_days,
    item_recency_days, item_recent_interactions, rating_preference_gap,
    positive_preference_gap, item_popularity_share. With ``retrieval_rank`` carried in by the
    candidate table, that is 14 model features.
    """
    past = past.copy()
    past["user_idx"] = past["user_idx"].astype(int)
    past["item_idx"] = past["item_idx"].astype(int)

    user_stats = past.groupby("user_idx").agg(
        user_interactions=("item_idx", "size"),
        user_mean_rating=("rating", "mean"),
        user_positive_rate=("is_pos", "mean"),
        user_last_time=("timestamp", "max"),
    )
    item_stats = past.groupby("item_idx").agg(
        item_interactions=("user_idx", "size"),
        item_mean_rating=("rating", "mean"),
        item_positive_rate=("is_pos", "mean"),
        item_first_time=("timestamp", "min"),
        item_last_time=("timestamp", "max"),
    )

    # Recent popularity: interactions in the 30 days preceding the cutoff.
    recent_counts = (
        past[past["timestamp"] >= cutoff - 30 * DAY_MS].groupby("item_idx").size()
    )

    features = candidates.merge(
        user_stats, on="user_idx", how="left", validate="many_to_one"
    ).merge(item_stats, on="item_idx", how="left", validate="many_to_one")

    features["user_recency_days"] = (cutoff - features.pop("user_last_time")) / DAY_MS
    features["item_age_days"] = (cutoff - features.pop("item_first_time")) / DAY_MS
    features["item_recency_days"] = (cutoff - features.pop("item_last_time")) / DAY_MS
    features["item_recent_interactions"] = features["item_idx"].map(recent_counts).fillna(0)
    features["rating_preference_gap"] = (
        features["item_mean_rating"] - features["user_mean_rating"]
    )
    features["positive_preference_gap"] = (
        features["item_positive_rate"] - features["user_positive_rate"]
    )
    features["item_popularity_share"] = features["item_interactions"] / len(past)
    return features
