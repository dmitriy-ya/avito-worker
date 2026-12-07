CREATE TABLE photo_batches (
    item_id TEXT PRIMARY KEY,
    owner_id INTEGER NOT NULL,
    revision INTEGER NOT NULL CHECK (revision >= 1),
    data TEXT NOT NULL,
    FOREIGN KEY (item_id, owner_id) REFERENCES items (id, owner_id)
);

CREATE TABLE preliminary_drafts (
    item_id TEXT NOT NULL REFERENCES items (id),
    item_revision INTEGER NOT NULL CHECK (item_revision >= 1),
    data TEXT NOT NULL,
    PRIMARY KEY (item_id, item_revision)
);
