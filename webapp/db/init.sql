-- Schema for the demo webapp. Postgres runs every *.sql in /docker-entrypoint-initdb.d
-- once, on first boot of an empty data volume. The ETL (etl/populate_db.py) fills the rows.

CREATE TABLE IF NOT EXISTS users (
    user_idx INTEGER PRIMARY KEY,
    user_id  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS items (
    item_idx      INTEGER PRIMARY KEY,   -- retriever index space (0 .. n_items_train-1)
    item_id       TEXT NOT NULL,
    title         TEXT,
    main_category TEXT,
    price         REAL,
    image_url     TEXT,
    train_pop     INTEGER NOT NULL DEFAULT 0  -- # train interactions (popularity baseline)
);

CREATE TABLE IF NOT EXISTS interactions (
    id       BIGSERIAL PRIMARY KEY,
    user_idx INTEGER NOT NULL,
    item_idx INTEGER NOT NULL,
    rating   REAL,
    is_pos   SMALLINT,
    split    TEXT,
    ts       BIGINT
);

CREATE INDEX IF NOT EXISTS idx_interactions_user ON interactions (user_idx);
CREATE INDEX IF NOT EXISTS idx_items_pop ON items (train_pop DESC);
