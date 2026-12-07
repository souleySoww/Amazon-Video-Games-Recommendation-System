# Demo Webapp — PostgreSQL · FastAPI · Streamlit · Docker

A portfolio-style demo that serves the recommendation pipeline the way a product would:
different pages use different models, behind a REST API, with the database, model-serving and
UI as independent services.

## Architecture (offline / online split)

**Offline (batch, in the notebooks):** train the models, export item/user vectors + the FAISS
index to `models/`, and the LightGBM ranker (`models/lambdarank.txt`). The ETL loads item
metadata + interaction history into PostgreSQL.

**Online (per request):**
```
PostgreSQL history → user-tower vector lookup → drop already-seen → FAISS top-100
                   → LightGBM re-rank → temperature sampling → top-10
```
No PyTorch at serving time: the two-tower **user tower is an ID embedding table**, so the
"forward pass" for a `user_idx` is exactly the row lookup `user_vecs[user_idx]`. The ranker
rebuilds its 14 features with the *same* `recsys.ranking.add_ranking_features` used in training
(no train/serve feature drift).

## Sections (each uses a different model)

| Section | Model badge | Endpoint |
|---|---|---|
| Homepage (logged out) | `Popular right now` | `GET /popular` |
| Homepage (logged in) | `Two-tower + LightGBM` * | `GET /recommend/{user_idx}` |
| Item page — "Similar items" | `Item embedding similarity` | `GET /similar/{item_idx}` |
| Row — "Because you liked …" | `Item embedding similarity` | `GET /because-you-liked/{user_idx}` |

\* Falls back to `Two-tower retrieval` if the ranking artefacts aren't present, and to
`Popular right now` for unknown / logged-out users (cold start).

## Run it

### Docker (the demo path)
```bash
# from the repo root, with data/processed/ present (and models/ for personalization):
docker compose up --build
#   API docs (Swagger): http://localhost:8001/docs   (host 8001 -> container 8000)
#   Frontend:           http://localhost:8502   (host 8502 -> container 8501)
```
Boot order: `postgres` → `etl` (loads the parquet, then exits) → `api` (loads vectors + FAISS
+ ranker) → `frontend`.

### Local, no Docker (development)
```bash
uv sync --group webapp
docker compose up postgres -d                  # just the DB
uv run python -m webapp.etl.populate_db         # load it
uv run uvicorn webapp.api.main:app --reload     # terminal A
uv run streamlit run webapp/frontend/app.py     # terminal B
```

## Behaviours
- **Cold start:** unknown / logged-out user → popularity baseline.
- **Graceful degradation:** no ranker → Two-tower retrieval; no vectors → popularity-only. The
  app runs at every level. `GET /metrics` reports `backend`, `personalized`, `reranked`.
- **Variety on reload:** `temperature` query param → softmax sampling over the strongest
  candidates (scores standardised first). `temperature=0` gives the deterministic top-k; the
  Streamlit "Shuffle" button reruns it.
- **Latency logging:** middleware adds an `X-Response-Time-ms` header; per-endpoint averages
  are at `GET /metrics`.

## Measured latency (live Docker stack, server-side via `/metrics`, incl. PostgreSQL)

| Endpoint | Mean |
|---|---:|
| `/popular` | ~4 ms |
| `/similar/{item}` | ~9 ms |
| `/because-you-liked/{user}` | ~8 ms |
| `/recommend/{user}` (Two-Tower + LightGBM) | ~79 ms |

The re-rank cost is the per-request feature rebuild over the 651k-row training history inside
`add_ranking_features`; it can be dropped to ~2 ms by caching the static per-item/per-user
aggregates at startup. Report the end-to-end numbers from `/metrics` during the demo (they add
PostgreSQL + HTTP on top).

## Services & files
- `webapp/api/` — FastAPI (`main.py`), Postgres access (`db.py`), LightGBM re-rank (`ranker.py`),
  response models (`schemas.py`), `Dockerfile`, `requirements.txt`.
- `webapp/frontend/` — Streamlit UI (`app.py`), `Dockerfile`, `requirements.txt`.
- `webapp/etl/populate_db.py` — parquet → PostgreSQL loader (test-period interactions become the
  logged-in user's recent history).
- `webapp/db/init.sql` — schema (`users`, `items`, `interactions`).
- `src/recsys/serving.py` — framework-free online logic (reused by the API, unit-tested in CI).

## Inputs (not committed — bind-mounted / from Drive)
`models/`: `two_tower_{item,user}_vecs.npy` (+ MF-BPR fallback), and for the re-rank
`lambdarank.txt` + `ranking_feature_columns.json`. `data/processed/`:
`interactions.parquet`, `items_meta.parquet`, `config.json`. The API needs `~80 MB` RAM to hold
the training history for the re-rank.
