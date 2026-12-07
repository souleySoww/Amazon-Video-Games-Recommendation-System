"""Unit tests for the ranking feature engineering (src/recsys/ranking.py).

These lock the train/val/test feature contract: the same function, the same 14 columns, no
leakage past the cutoff. The webapp reuses the same function at serving time.
"""

import numpy as np
import pandas as pd

from recsys.ranking import DAY_MS, add_ranking_features, feature_columns

EXPECTED_FEATURES = {
    "retrieval_rank",
    "user_interactions", "user_mean_rating", "user_positive_rate",
    "item_interactions", "item_mean_rating", "item_positive_rate",
    "user_recency_days", "item_age_days", "item_recency_days",
    "item_recent_interactions", "rating_preference_gap",
    "positive_preference_gap", "item_popularity_share",
}


def _past(cutoff):
    # user 0 reviewed items 0,1; user 1 reviewed item 0. One review is >30 days before cutoff.
    rows = [
        # user, item, rating, is_pos, timestamp
        (0, 0, 5.0, 1, cutoff - 10 * DAY_MS),   # within recent window
        (0, 1, 3.0, 0, cutoff - 40 * DAY_MS),   # outside recent window
        (1, 0, 4.0, 1, cutoff - 5 * DAY_MS),    # within recent window
    ]
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "is_pos", "timestamp"])


def _candidates():
    return pd.DataFrame(
        {"user_idx": [0, 0], "item_idx": [0, 1], "retrieval_rank": [1, 2], "label": [1, 0]}
    )


def test_produces_the_14_feature_columns():
    cutoff = 100 * DAY_MS
    feats = add_ranking_features(_candidates(), _past(cutoff), cutoff)
    assert set(feature_columns(feats)) == EXPECTED_FEATURES
    assert len(feature_columns(feats)) == 14


def test_no_leakage_recent_window_is_30_days_before_cutoff():
    cutoff = 100 * DAY_MS
    feats = add_ranking_features(_candidates(), _past(cutoff), cutoff).set_index("item_idx")
    # item 0 has two reviews, both within 30 days -> 2; item 1's only review is 40 days -> 0
    assert feats.loc[0, "item_recent_interactions"] == 2
    assert feats.loc[1, "item_recent_interactions"] == 0


def test_recency_and_popularity_share_values():
    cutoff = 100 * DAY_MS
    past = _past(cutoff)
    feats = add_ranking_features(_candidates(), past, cutoff).set_index("item_idx")
    # user 0 last interaction was 10 days before cutoff
    assert feats.loc[0, "user_recency_days"] == 10
    # item 0 seen by 2 users out of 3 total past rows
    assert feats.loc[0, "item_interactions"] == 2
    assert np.isclose(feats.loc[0, "item_popularity_share"], 2 / len(past))


def test_same_function_gives_identical_columns_for_train_and_test():
    """Train and test tables must come from the same function (no drift)."""
    cutoff = 100 * DAY_MS
    train = add_ranking_features(_candidates(), _past(cutoff), cutoff)
    test = add_ranking_features(_candidates(), _past(cutoff), cutoff)
    assert feature_columns(train) == feature_columns(test)


def test_features_finite_for_known_users_and_items():
    cutoff = 100 * DAY_MS
    feats = add_ranking_features(_candidates(), _past(cutoff), cutoff)
    cols = feature_columns(feats)
    assert np.isfinite(feats[cols].to_numpy(dtype=float)).all()
