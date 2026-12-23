-- Fruit Salad Optimizer schema. Idempotent: safe to run on every start.

CREATE TABLE IF NOT EXISTS region (
    code        TEXT PRIMARY KEY,            -- 'US', 'NE', 'MW', 'S', 'W', or an AMS region like 'AMS_SOUTHEAST'
    name        TEXT NOT NULL,
    level       TEXT NOT NULL CHECK (level IN ('national', 'census_region', 'ams_region', 'metro')),
    parent_code TEXT REFERENCES region(code)  -- AMS regions roll up to a census region
);

CREATE TABLE IF NOT EXISTS commodity (
    id        SERIAL PRIMARY KEY,
    slug      TEXT UNIQUE NOT NULL,           -- 'bananas', 'tomatoes_field'
    name      TEXT NOT NULL,
    category  TEXT NOT NULL CHECK (category IN ('fruit', 'vegetable')),
    unit      TEXT NOT NULL                   -- canonical unit for all prices: 'lb', 'each', '12oz'
);

-- Every price we ingest, normalised to the commodity's canonical unit.
CREATE TABLE IF NOT EXISTS price_observation (
    id           BIGSERIAL PRIMARY KEY,
    source       TEXT NOT NULL,               -- 'bls_ap', 'ams_retail', 'ams_terminal', 'store_csv', 'demo'
    price_type   TEXT NOT NULL CHECK (price_type IN ('retail_avg', 'retail_advertised', 'wholesale', 'store_shelf')),
    commodity_id INT  NOT NULL REFERENCES commodity(id),
    region_code  TEXT NOT NULL REFERENCES region(code),
    obs_date     DATE NOT NULL,               -- period end (BLS month -> 15th, AMS week -> report date)
    variant      TEXT NOT NULL DEFAULT '',    -- organic / variety / store id; part of the natural key
    price        NUMERIC(10,4) NOT NULL,      -- in commodity.unit
    price_low    NUMERIC(10,4),
    price_high   NUMERIC(10,4),
    sample_n     INT,                         -- store count etc.
    raw          JSONB,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source, price_type, commodity_id, region_code, obs_date, variant)
);
CREATE INDEX IF NOT EXISTS price_obs_lookup ON price_observation (commodity_id, region_code, obs_date);

-- Non-price drivers: CPI indexes, diesel, weather aggregates. Keyed by series code.
CREATE TABLE IF NOT EXISTS covariate_observation (
    series_code  TEXT NOT NULL,               -- 'CPI_FV', 'DIESEL', 'WX_PRECIP:salinas_ca' ...
    region_code  TEXT NOT NULL REFERENCES region(code),
    obs_date     DATE NOT NULL,
    value        DOUBLE PRECISION NOT NULL,
    source       TEXT NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (series_code, region_code, obs_date)
);

-- One row per ingest attempt; the pipeline uses it to decide whether predictions are stale.
CREATE TABLE IF NOT EXISTS ingest_run (
    id           BIGSERIAL PRIMARY KEY,
    source       TEXT NOT NULL,
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    status       TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'ok', 'failed', 'skipped')),
    rows_upserted INT NOT NULL DEFAULT 0,
    rows_changed  INT NOT NULL DEFAULT 0,      -- inserts + value changes; >0 triggers re-prediction
    message      TEXT
);

CREATE TABLE IF NOT EXISTS model_run (
    id           BIGSERIAL PRIMARY KEY,
    trained_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    kind         TEXT NOT NULL,                -- 'lgbm_quantile' or 'naive'
    train_rows   INT NOT NULL,
    metrics      JSONB,
    artifact     BYTEA                         -- pickled model bundle
);

CREATE TABLE IF NOT EXISTS prediction (
    id            BIGSERIAL PRIMARY KEY,
    model_run_id  BIGINT REFERENCES model_run(id),
    commodity_id  INT  NOT NULL REFERENCES commodity(id),
    region_code   TEXT NOT NULL REFERENCES region(code),
    target_date   DATE NOT NULL,
    p10           NUMERIC(10,4) NOT NULL,
    p50           NUMERIC(10,4) NOT NULL,
    p90           NUMERIC(10,4) NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (commodity_id, region_code, target_date)
);

-- v0.2: store-level normal range, and the date of the BLS price the prediction was anchored on.
ALTER TABLE prediction ADD COLUMN IF NOT EXISTS anchor_date DATE;
ALTER TABLE prediction ADD COLUMN IF NOT EXISTS store_low  NUMERIC(10,4);
ALTER TABLE prediction ADD COLUMN IF NOT EXISTS store_high NUMERIC(10,4);

-- v0.3: items dropped from catalog.py keep their history but are hidden (init-db sets this flag).
ALTER TABLE commodity ADD COLUMN IF NOT EXISTS active BOOLEAN NOT NULL DEFAULT true;

-- v0.3: the item's usual price for this time of year (today's money) and how far years normally stray from it.
ALTER TABLE prediction ADD COLUMN IF NOT EXISTS usual       NUMERIC(10,4);
ALTER TABLE prediction ADD COLUMN IF NOT EXISTS usual_sigma NUMERIC(10,4);
ALTER TABLE prediction ADD COLUMN IF NOT EXISTS usual_years INT;

-- v0.4: regional rows scaled from the national price with USDA regional ads (fso/region_scale.py).
ALTER TABLE prediction ADD COLUMN IF NOT EXISTS scaled_from   TEXT;
ALTER TABLE prediction ADD COLUMN IF NOT EXISTS region_factor NUMERIC(8,4);

DROP VIEW IF EXISTS latest_prediction;
CREATE VIEW latest_prediction AS
SELECT DISTINCT ON (p.commodity_id, p.region_code)
       c.slug AS commodity, c.name AS commodity_name, c.category, c.unit, p.region_code, r.name AS region_name,
       p.target_date, p.anchor_date, p.p10, p.p50, p.p90, p.store_low, p.store_high,
       p.usual, p.usual_sigma, p.usual_years, p.created_at, p.model_run_id, p.scaled_from, p.region_factor
FROM prediction p
JOIN commodity c ON c.id = p.commodity_id
JOIN region r ON r.code = p.region_code
WHERE c.active
ORDER BY p.commodity_id, p.region_code, p.target_date DESC;

-- v0.2: older error messages could hold API keys from request URLs; mask them.
UPDATE ingest_run SET message = regexp_replace(message, '(api_key|registrationkey)=[^&[:space:]'']+', '\1=***', 'gi')
WHERE message ~* '(api_key|registrationkey)=[^*]';

-- v0.5: accuracy over time (fso/accuracy.py). One row per month and item/region once BLS publishes the month:
-- the month's stored predictions averaged ('live'), or a model trained only on earlier data ('replay').
CREATE TABLE IF NOT EXISTS prediction_score (
    kind            TEXT NOT NULL CHECK (kind IN ('live', 'replay')),
    commodity_id    INT  NOT NULL REFERENCES commodity(id),
    region_code     TEXT NOT NULL REFERENCES region(code),
    month           DATE NOT NULL,                -- first day of the BLS month
    actual          NUMERIC(10,4) NOT NULL,       -- the BLS average price
    p10             NUMERIC(10,4) NOT NULL,
    p50             NUMERIC(10,4) NOT NULL,
    p90             NUMERIC(10,4) NOT NULL,
    naive           NUMERIC(10,4),                -- last month's BLS price: the no-model forecast
    n_predictions   INT NOT NULL,                 -- daily predictions averaged (1 for replay)
    model_run_id    BIGINT,
    first_scored_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    scored_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (kind, commodity_id, region_code, month)
);
