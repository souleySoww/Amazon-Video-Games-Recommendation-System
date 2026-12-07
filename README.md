# Amazon Video Games — Recommendation System

A real-time recommendation system built on the **Amazon Reviews 2023 `Video_Games`**
category (~4.6M ratings). The pipeline goes from raw reviews to a served model:

1. **Data prep & exploration** — clean, 5-core filter, define positives (rating ≥ 4),
   **time-based** train/val/test split, ID encoding. → `notebook/processed.ipynb`
2. **Baselines** — Random & Popularity with Recall@K, NDCG@10, Catalog Coverage.
   → `notebook/baselines.ipynb`, metrics in `src/recsys/metrics.py`
3. **Retrieval** — MF-BPR & Two-Tower (from scratch, PyTorch) + FAISS top-100.
   → retrieval notebooks, models in `src/recsys/models/`
4. **Ranking** — LightGBM LambdaRank re-ranks the Two-Tower candidates with 14 features.
   → ranking notebooks, feature engineering in `src/recsys/ranking.py`
5. *(next)* Webapp (FastAPI + PostgreSQL + Streamlit)

The split is **time-based by design** (train on the past, serve the future); a random
split would leak future information and is not acceptable here.

## Quickstart (uv)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync                 # create .venv and install the project + dev tools (ruff, flake8, pytest)
cp .env.example .env     # local config (git-ignored)
```

Run the checks (exactly what CI runs):

```bash
uv run ruff check .
uv run flake8 .
uv run pytest -q
```

Run the notebooks locally:

```bash
uv sync --group notebook     # adds JupyterLab
uv run jupyter lab           # open notebook/processed.ipynb or notebook/baselines.ipynb
```

> The notebooks were written to run on **Google Colab** too (mount Drive, adapt the data
> paths at the top of each notebook).

## Data

Processed artifacts live in `data/processed/` (produced by `notebook/processed.ipynb`):

| File | Content |
|---|---|
| `interactions.parquet` | 814,586 interactions with `split`, `is_pos`, integer `user_idx`/`item_idx` |
| `items_meta.parquet` | item metadata (title, category, price, image URL, …) |
| `id_maps.pkl` | `user2idx` / `item2idx` built from **train only** |
| `config.json` | split cut dates and hyperparameters |

## Baseline results (validation)

| Baseline | Recall@20 | Recall@50 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Random | 0.0010 | 0.0027 | 0.0003 | **1.000** |
| Popularity | **0.0312** | **0.0458** | **0.0157** | 0.0024 |

Popularity is the bar to beat: strong recall but it only ever shows the same ~50 games
(0.24% coverage). Future models must beat its recall **while** keeping coverage high.

## Ranking results (Part 4 — LightGBM LambdaRank)

LambdaRank re-ranks the **Two-Tower top-100** candidates using 14 user / item / preference /
temporal features (built by `src/recsys/ranking.py`, the same function used at serving time).
Two-Tower is chosen as the candidate generator for its far higher recall@100 and catalog
coverage, not its raw NDCG. Metrics below are at **top-10** on unseen items.

| Split | Method | NDCG@10 | Coverage@10 |
|---|---|---:|---:|
| Validation | Popularity (strongest baseline) | 0.01577 | ~0.0005 |
| Validation | Two-Tower retrieval | 0.00828 | 0.22108 |
| Validation | **Two-Tower + LambdaRank** | **0.02031** | 0.15320 |
| Validation | LambdaRank − temporal features | 0.01042 | 0.17848 |
| Test | Two-Tower retrieval | 0.00538 | 0.19966 |
| Test | **Two-Tower + LambdaRank** | **0.01358** | 0.13333 |

- **Accuracy:** re-ranking beats the strongest baseline (Popularity) by **~28%** on NDCG@10
  (0.02031 vs 0.01577) and more than doubles the Two-Tower retriever's own NDCG@10.
- **Coverage is the real win:** the ranked list still covers **~300×** more of the catalog than
  Popularity (0.153 vs ~0.0005 at top-10) — accurate *and* diverse.
- **Temporal features matter:** removing the 4 temporal features drops NDCG@10 to 0.01042. The
  dominant feature by gain is `item_recent_interactions` (≈6× the next), i.e. the ranker partly
  re-learns *recent* popularity — which is why it closes the gap with the popularity baseline.

**Known limits (be ready to defend):** features use a frozen `t_val` snapshot (recency is
measured to that snapshot, not the test date); the ranker is trained on an *earlier-period*
retriever's candidates but evaluated on the full-training retriever (a deliberate anti-leakage
choice, at the cost of a train/serve distribution shift and only 2,731 training groups); a
`label == 0` means "no observed positive", not a confirmed dislike; `item_popularity_share` is
a degenerate duplicate of `item_interactions` (gain ≈ 0). Gain importance is a training-split
measure, not a causal effect.

**Serving contract (for the webapp):** `models/lambdarank.txt` (saved ranker) +
`models/ranking_feature_columns.json` (exact prediction-column order). At serving time: FAISS
top-100 → rebuild the 14 features with `recsys.ranking.add_ranking_features` from training
history at the `t_val` snapshot → predict → sort by score (ties broken by `retrieval_rank`).
Labels are never features; new users fall back to popularity.

## Repo structure

```
notebook/        processed.ipynb (data prep), baselines.ipynb, retrieval + ranking notebooks
src/recsys/      metrics.py (Recall@K/NDCG@K/coverage), models/ (MF-BPR, Two-Tower),
                 ranking.py (ranking features) — all reused by notebooks, tests and the webapp
tests/           unit tests (run in CI)
data/            raw/ (LFS) and processed/ parquet
pyproject.toml   dependencies + tooling config (single source of truth)
```

## Dev workflow

- Branch off `develop` → `feature/<stage>`; never push straight to `develop`/`main`.
- Before pushing, the checks above must pass (`ruff`, `flake8`, `pytest`).
- Open a PR to `develop`; CI (`.github/workflows/ci.yml`) re-runs the checks.
- Merge with **Squash and merge**. `develop` is promoted to `main` the same way.
