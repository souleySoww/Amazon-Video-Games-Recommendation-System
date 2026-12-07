# Analysis — Amazon Video Games Recommender

Dataset: Amazon Reviews 2023, Video_Games (814,586 interactions; 86,162 users / 20,490 items).
Time-based 80/10/10 split; positives = rating ≥ 4. Metrics on held-out positives.

## 1. Final comparison — all methods (validation)

Retrieval metrics over the top-100 candidate set:

| Method | Recall@20 | Recall@50 | Recall@100 | NDCG@10 | Coverage |
|---|---:|---:|---:|---:|---:|
| Random | 0.0010 | 0.0027 | — | 0.0003 | 1.0000 |
| Popularity | **0.0312** | 0.0457 | 0.0613 | 0.0158 | 0.0066 |
| MF-BPR | 0.0310 | 0.0463 | 0.0624 | 0.0145 | 0.0083 |
| Two-Tower | 0.0244 | **0.0472** | **0.0744** | 0.0083 | **0.3969** |

Two-Tower is the candidate generator: best Recall@100 (0.0744) and ~60× the catalog coverage
of Popularity, despite lower raw NDCG. The ranking stage (§2) then fixes the top-10 ordering.

## 2. Ablation — retrieval-only vs + LightGBM ranking

Top-10 after re-ranking the Two-Tower top-100 (14 features, LambdaRank, 95 trees):

| Split | Method | NDCG@10 | Coverage@10 |
|---|---|---:|---:|
| Validation | Two-Tower retrieval | 0.00828 | 0.22108 |
| Validation | **Two-Tower + LambdaRank** | **0.02031** | 0.15320 |
| Validation | LambdaRank − temporal features | 0.01042 | 0.17848 |
| Test | Two-Tower retrieval | 0.00538 | 0.19966 |
| Test | **Two-Tower + LambdaRank** | **0.01358** | 0.13333 |

Re-ranking lifts NDCG@10 **+145%** over its own retriever and **+28%** over the strongest
baseline (Popularity, 0.01577) while covering ~300× more of the catalog. Removing the 4
temporal features halves the gain (0.02031 → 0.01042).

## 3. Cold-start — performance by user activity level (test)

Test users bucketed by number of training interactions:

| Activity quartile | Users | Train interactions | Retrieval NDCG@10 | + LightGBM | Δ |
|---|---:|---|---:|---:|---:|
| Q1 (least active) | 2019 | 1–2 | 0.00507 | 0.01421 | **+0.00914** |
| Q2 | 1905 | 3–4 | 0.00592 | 0.01338 | +0.00746 |
| Q3 | 1350 | 5–7 | 0.00418 | 0.01208 | +0.00790 |
| Q4 (most active) | 1388 | 8–266 | 0.00627 | 0.01439 | +0.00812 |
| All | 6662 | 1–266 | 0.00538 | 0.01358 | +0.00820 |

Re-ranking helps at every activity level and most (absolute) for the least-active users
(×2.8). Quality becomes far more uniform across buckets (0.012–0.014 vs a noisy 0.004–0.006).

## 4. Feature importance (LightGBM gain)

| Feature | Gain | | Feature | Gain |
|---|---:|---|---|---:|
| item_recent_interactions | 43411 | | user_recency_days | 1920 |
| retrieval_rank | 7119 | | positive_preference_gap | 1904 |
| item_recency_days | 5967 | | user_interactions | 671 |
| item_age_days | 3949 | | rating_preference_gap | 529 |
| item_interactions | 3134 | | user_mean_rating | 162 |
| item_mean_rating | 2325 | | user_positive_rate | 146 |
| item_positive_rate | 2264 | | item_popularity_share | 0 |

`item_recent_interactions` dominates (≈6× the next): the ranker largely re-learns *recent*
popularity. `item_popularity_share` is a degenerate duplicate of `item_interactions` (gain 0).

## 5. Latency breakdown

Per-component, in-process (single-threaded, FAISS, 20,490 items):

| Component | Mean |
|---|---:|
| DB query (history + item metadata) | ~3–4 ms |
| User tower (embedding lookup) | 0.003 ms |
| FAISS top-100 (+ filter) | 0.40 ms |
| Feature rebuild (`add_ranking_features`) | ~70–90 ms |
| LightGBM predict | 0.40 ms |

Measured live end-to-end on the running Docker stack (server-side via `/metrics`, **incl.
PostgreSQL**), averaged over 12 users × 3 calls:

| Endpoint | Model | Mean |
|---|---|---:|
| `/popular` | Popularity | 4.0 ms |
| `/similar/{item}` | Cosine embeddings | 8.8 ms |
| `/because-you-liked/{user}` | Cosine embeddings | 7.7 ms |
| `/recommend/{user}` | **Two-Tower + LightGBM** | **79 ms** |

The model itself is cheap (FAISS + predict ≈ 0.8 ms) and DB queries are single-digit ms; the
`/recommend` cost is the per-request feature rebuild (`groupby` over 651k training rows).
Caching the static per-item/per-user aggregates at startup collapses it to ~1–2 ms.

## 6. Limitation & next step

The ranker only reorders the Two-Tower top-100, so recall is capped by retrieval (Recall@100 =
0.0744): relevant games the retriever misses can never be recommended. **With more time:**
deepen/hybridise retrieval (e.g. Two-Tower ∪ popularity ∪ content candidates) and cache the
ranking features (§5) so a larger candidate set stays cheap to score.

## 7. Bonus — MMR re-ranking (relevance ↔ diversity)

Maximal Marginal Relevance re-ranks the LightGBM-scored top-100: at each step it picks
`argmax  λ·rel(i) − (1−λ)·max_{j∈selected} cos(i, j)` on the learned item embeddings
(`src/recsys/mmr.py`; sweep in `notebook/mmr_bonus.ipynb`). λ=1 is pure relevance, λ=0 pure
diversity. Diversity = mean intra-list dissimilarity (1 − cosine); test set, top-10.

| λ | NDCG@10 | Diversity (ILD) | Coverage@10 |
|---:|---:|---:|---:|
| 0.0 | 0.00324 | 0.85430 | 0.21264 |
| 0.2 | 0.00807 | 0.84446 | 0.17633 |
| 0.4 | 0.01034 | 0.79395 | 0.13338 |
| 0.6 | 0.01274 | 0.73376 | 0.12592 |
| 0.8 | 0.01334 | 0.68867 | 0.12918 |
| **1.0** | **0.01358** | 0.65638 | 0.13333 |

![MMR relevance–diversity trade-off](results/mmr_tradeoff.png)

λ=1 exactly reproduces the pure LightGBM ranker (NDCG@10 0.01358, Coverage@10 0.133 — matches
§2), confirming the implementation. Lowering λ trades relevance for diversity: intra-list
dissimilarity climbs 0.66 → 0.85 and catalog coverage@10 up to 0.21, but NDCG falls. A **sweet
spot at λ ≈ 0.6–0.8** keeps **~94–98 %** of the ranker's NDCG while raising diversity (0.69–0.73
vs 0.66); below λ ≈ 0.4 relevance collapses — a little diversity is nearly free, strong
diversification costs accuracy.
