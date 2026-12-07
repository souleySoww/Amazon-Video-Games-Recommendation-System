"""LightGBM re-ranking stage for the online serving path.

This wires the trained ranker (`models/lambdarank.txt`) into the webapp. For a retrieved
candidate set it rebuilds **the exact same 14 features used in training** — via the shared
``recsys.ranking.add_ranking_features`` — from the training-period history at the ``t_val``
snapshot, scores with the frozen booster, and returns the candidates in re-ranked order.
Reusing the one feature function is what guarantees train/serve parity (no feature drift).

``LgbmReranker.maybe_load`` returns ``None`` when the ranking artefacts are not present yet
(ranker file, feature columns, training history, or the ``recsys.ranking`` module). The API
then serves raw Two-Tower retrieval, so the webapp still runs before the ranking part is
merged in.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Columns pulled from the training history to rebuild features at serving time.
_PAST_COLUMNS = ["user_idx", "item_idx", "rating", "is_pos", "timestamp"]


class LgbmReranker:
    """Callable re-ranker: ``(user_idx, items, retrieval_rank) -> (items, scores)`` sorted."""

    def __init__(self, booster, feature_columns, add_features, past, cutoff):
        self._booster = booster
        self._feature_columns = feature_columns
        self._add_features = add_features
        self.past = past
        self.cutoff = float(cutoff)
        # Training-seen items per user: the webapp must exclude these before ranking, exactly
        # as the notebooks do, or the candidate distribution shifts away from training.
        self.seen = past.groupby("user_idx")["item_idx"].agg(set).to_dict()

    def __call__(
        self, user_idx: int, items: np.ndarray, retrieval_rank: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        items = np.asarray(items)
        candidates = pd.DataFrame(
            {
                "user_idx": int(user_idx),
                "item_idx": items.astype(int),
                "retrieval_rank": np.asarray(retrieval_rank, dtype=int),
            }
        )
        features = self._add_features(candidates, self.past, self.cutoff)
        x = features[self._feature_columns].to_numpy(dtype=float)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        scores = self._booster.predict(x, num_threads=1)
        order = np.argsort(-scores)
        return items[order], np.asarray(scores)[order]

    @classmethod
    def maybe_load(cls, models_dir: Path, data_dir: Path) -> LgbmReranker | None:
        """Build the re-ranker if every artefact is available; otherwise return ``None``."""
        models_dir, data_dir = Path(models_dir), Path(data_dir)
        model_file = models_dir / "lambdarank.txt"
        cols_file = models_dir / "ranking_feature_columns.json"
        inter_file = data_dir / "interactions.parquet"
        config_file = data_dir / "config.json"
        if not all(p.exists() for p in (model_file, cols_file, inter_file, config_file)):
            return None
        try:  # these live in the ranking / models stack, absent in the CI/test env
            import lightgbm as lgb

            from recsys.ranking import add_ranking_features
        except (ImportError, OSError):  # OSError: native lib (e.g. libgomp) missing
            return None

        feature_columns = json.loads(cols_file.read_text())
        booster = lgb.Booster(model_file=str(model_file))
        if booster.feature_name() != feature_columns:
            # A mismatched model would silently score garbage — refuse to re-rank instead.
            return None

        cutoff = json.loads(config_file.read_text())["t_val"]
        past = pd.read_parquet(inter_file, columns=["split", *_PAST_COLUMNS])
        past = past[past["split"] == "train"][_PAST_COLUMNS].dropna(
            subset=["user_idx", "item_idx"]
        )
        # Compact dtypes: keeps the resident training history small (~80 MB incl. the per-user
        # seen-item index). add_ranking_features re-casts its own copy, so this is loss-free.
        past = past.astype(
            {"user_idx": "int32", "item_idx": "int32", "rating": "float32", "is_pos": "int8"}
        )
        return cls(booster, feature_columns, add_ranking_features, past, cutoff)
