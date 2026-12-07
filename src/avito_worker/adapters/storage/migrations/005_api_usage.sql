CREATE TABLE api_usage (
    id TEXT PRIMARY KEY,
    item_id TEXT REFERENCES items (id),
    service TEXT NOT NULL,
    operation TEXT NOT NULL,
    provider_request_id TEXT,
    model TEXT,
    prompt_version TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost TEXT,
    currency TEXT,
    cost_kind TEXT CHECK (cost_kind IN ('actual', 'estimated')),
    duration_ms INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('succeeded', 'failed', 'cancelled')),
    started_at TEXT NOT NULL
);
CREATE INDEX api_usage_by_item ON api_usage (item_id, started_at);
CREATE INDEX api_usage_by_service ON api_usage (service, started_at);
