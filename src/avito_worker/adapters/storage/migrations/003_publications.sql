CREATE TABLE publications (
    item_id TEXT PRIMARY KEY,
    owner_id INTEGER NOT NULL,
    queue_id TEXT NOT NULL UNIQUE REFERENCES queue_entries (id),
    draft_version INTEGER NOT NULL,
    title TEXT NOT NULL,
    facts TEXT NOT NULL,
    asking_price_kopecks INTEGER NOT NULL CHECK (asking_price_kopecks > 0),
    purchase_price_kopecks INTEGER CHECK (purchase_price_kopecks >= 0),
    published_at TEXT NOT NULL,
    FOREIGN KEY (item_id, owner_id) REFERENCES items (id, owner_id),
    FOREIGN KEY (item_id, draft_version) REFERENCES drafts (item_id, version)
);

CREATE INDEX publications_by_owner_and_date ON publications (owner_id, published_at);
