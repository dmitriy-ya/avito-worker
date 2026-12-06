CREATE TABLE items (
    id TEXT PRIMARY KEY,
    owner_id INTEGER NOT NULL,
    revision INTEGER NOT NULL CHECK (revision >= 1),
    status TEXT NOT NULL,
    facts TEXT NOT NULL,
    purchase_kopecks INTEGER CHECK (purchase_kopecks >= 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    UNIQUE (id, owner_id)
);

CREATE TABLE photos (
    id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL REFERENCES items (id),
    position INTEGER CHECK (position >= 0),
    original_path TEXT NOT NULL UNIQUE,
    processed_path TEXT,
    sha256 TEXT NOT NULL,
    role TEXT NOT NULL,
    transform TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    UNIQUE (item_id, position)
);

CREATE TABLE conversations (
    owner_id INTEGER PRIMARY KEY,
    item_id TEXT,
    state TEXT NOT NULL,
    data TEXT NOT NULL,
    FOREIGN KEY (item_id, owner_id) REFERENCES items (id, owner_id)
);

CREATE TABLE processed_updates (
    update_id INTEGER PRIMARY KEY,
    processed_at TEXT NOT NULL
);

CREATE TABLE stage_runs (
    id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL REFERENCES items (id),
    item_revision INTEGER NOT NULL CHECK (item_revision >= 1),
    stage TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    implementation_version TEXT NOT NULL,
    input_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
    output_path TEXT,
    error_code TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    invalidated INTEGER NOT NULL DEFAULT 0 CHECK (invalidated IN (0, 1))
);

CREATE INDEX stage_runs_lookup ON stage_runs (item_id, stage, invalidated, status);
CREATE UNIQUE INDEX one_current_stage_run ON stage_runs (item_id, stage, status)
    WHERE invalidated = 0 AND status IN ('running', 'succeeded');

CREATE TABLE comparables (
    id INTEGER PRIMARY KEY,
    item_id TEXT NOT NULL REFERENCES items (id),
    run_id TEXT REFERENCES stage_runs (id),
    url TEXT NOT NULL,
    price_kopecks INTEGER NOT NULL CHECK (price_kopecks > 0),
    observed_at TEXT NOT NULL,
    data TEXT NOT NULL
);

CREATE TABLE drafts (
    item_id TEXT NOT NULL REFERENCES items (id),
    version INTEGER NOT NULL CHECK (version >= 1),
    item_revision INTEGER NOT NULL CHECK (item_revision >= 1),
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    price_kopecks INTEGER NOT NULL CHECK (price_kopecks > 0),
    photo_ids TEXT NOT NULL,
    approved_at TEXT,
    schema_version INTEGER NOT NULL,
    PRIMARY KEY (item_id, version)
);

CREATE TABLE queue_entries (
    id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL,
    draft_version INTEGER NOT NULL,
    consent_at TEXT NOT NULL,
    scheduled_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('scheduled', 'snoozed', 'done', 'cancelled')),
    last_reminded_at TEXT,
    FOREIGN KEY (item_id, draft_version) REFERENCES drafts (item_id, version)
);

CREATE UNIQUE INDEX one_active_queue_entry ON queue_entries (item_id)
    WHERE status IN ('scheduled', 'snoozed');

CREATE TABLE reminder_jobs (
    id TEXT PRIMARY KEY,
    queue_id TEXT NOT NULL REFERENCES queue_entries (id),
    due_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    lease_until TEXT,
    status TEXT NOT NULL
);

CREATE TABLE outbox (
    event_key TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    status TEXT NOT NULL,
    telegram_message_ids TEXT
);
