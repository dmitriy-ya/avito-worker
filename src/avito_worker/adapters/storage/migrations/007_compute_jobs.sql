CREATE TABLE compute_jobs (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    owner_id INTEGER NOT NULL,
    item_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('photos','listing')),
    bundle TEXT NOT NULL,
    group_no INTEGER,
    photo_id TEXT,
    frame TEXT,
    manual INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN
        ('queued','running','ready','sending','succeeded','failed','uncertain')),
    attempts INTEGER NOT NULL DEFAULT 0,
    recoveries INTEGER NOT NULL DEFAULT 0,
    run_id TEXT,
    error_code TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    duration_ms INTEGER,
    cpu_ms INTEGER,
    rss_mib INTEGER,
    child_cpu_ms INTEGER,
    child_mib INTEGER,
    FOREIGN KEY(item_id,owner_id) REFERENCES items(id,owner_id)
);
CREATE UNIQUE INDEX one_active_compute ON compute_jobs(item_id)
    WHERE status IN ('queued','running','ready','sending');
CREATE INDEX compute_status ON compute_jobs(owner_id,status,seq);
