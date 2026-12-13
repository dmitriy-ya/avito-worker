"""SQLite transactions for items, conversations, drafts and stage attempts."""

import asyncio
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal
from importlib.resources import files
from pathlib import Path
from uuid import UUID, uuid4

from avito_worker.adapters.storage.jobs import checkpoint, enqueue
from avito_worker.application.api_usage import ApiUsage
from avito_worker.application.dependencies import changed_stages, downstream, same_listing_inputs
from avito_worker.application.queue import QueuePolicy
from avito_worker.application.reminders import ReminderClaim
from avito_worker.domain.batches import Batch, PreliminaryDraft
from avito_worker.domain.conversation import Conversation as Conversation
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import (
    Comparable,
    Draft,
    Item,
    ItemStatus,
    Photo,
    Publication,
    QueueEntry,
    QueueListing,
    StageName,
    StageRun,
)

STAGE_LEASE = timedelta(minutes=10)


def _utc(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required")
    return value.astimezone(UTC).isoformat()


def _kopecks(value: Decimal | None) -> int | None:
    if value is None:
        return None
    amount = value * 100
    if amount != amount.to_integral_value():
        raise ValueError("Money must be expressible in whole kopecks")
    return int(amount)


def _rubles(value: int | None) -> Decimal | None:
    return Decimal(value).scaleb(-2) if value is not None else None


def _relative(value: str | None) -> str | None:
    if value is not None:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("Expected a relative storage path")
    return value


class Database:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.compute_kind: str | None = None

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def migrate(self) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        migrations = files(__package__) / "migrations"
        with self.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            version = self._schema_version(connection)
            scripts = sorted(p for p in migrations.iterdir() if p.name.endswith(".sql"))
            latest = int(scripts[-1].name.split("_", 1)[0])
            if version > latest:
                raise RuntimeError("Database schema is newer than this application")
            for script in scripts:
                number = int(script.name.split("_", 1)[0])
                if number <= version:
                    continue
                statement = ""
                for line in script.read_text(encoding="utf-8").splitlines(keepends=True):
                    statement += line
                    if sqlite3.complete_statement(statement):
                        connection.execute(statement)
                        statement = ""
                if statement.strip():
                    raise RuntimeError("Incomplete SQL migration")
                connection.execute(
                    "INSERT INTO schema_migrations VALUES (?, ?)",
                    (number, _utc(datetime.now(UTC))),
                )
                version = number
            return version

    @staticmethod
    def _schema_version(connection: sqlite3.Connection) -> int:
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
        ).fetchone()
        if not exists:
            return 0
        return connection.execute(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations"
        ).fetchone()[0]

    def schema_version(self) -> int:
        if not self.path.exists():
            return 0
        connection = sqlite3.connect(self.path.absolute().as_uri() + "?mode=ro", uri=True)
        try:
            return self._schema_version(connection)
        finally:
            connection.close()

    @staticmethod
    def _get(connection: sqlite3.Connection, item_id: UUID) -> Item:
        row = connection.execute("SELECT * FROM items WHERE id = ?", (str(item_id),)).fetchone()
        if row is None:
            raise KeyError(item_id)
        photos = []
        for photo_row in connection.execute(
            "SELECT * FROM photos WHERE item_id = ? AND position IS NOT NULL ORDER BY position",
            (str(item_id),),
        ):
            photo = dict(photo_row)
            del photo["item_id"], photo["position"]
            photo["transform"] = json.loads(photo["transform"])
            photos.append(Photo.model_validate(photo))
        item = dict(row)
        item["facts"] = json.loads(item["facts"])
        item["purchase_price"] = _rubles(item.pop("purchase_kopecks"))
        return Item.model_validate(item | {"photos": photos})

    async def get(self, item_id: UUID) -> Item:
        def query() -> Item:
            with self.transaction(write=False) as connection:
                return self._get(connection, item_id)

        return await asyncio.to_thread(query)

    async def save_owner_preferences(self, owner_id: int, parameters: dict[str, object]) -> None:
        def save() -> None:
            with self.transaction() as con:
                con.executemany(
                    "INSERT INTO settings (owner_id, name, value) VALUES (?, ?, ?) "
                    "ON CONFLICT(owner_id, name) DO UPDATE SET value = excluded.value",
                    [(owner_id, name, json.dumps(value, allow_nan=False))
                     for name, value in parameters.items()],
                )

        await asyncio.to_thread(save)

    async def latest_item_with_photos(self, owner_id: int) -> Item | None:
        def query() -> Item | None:
            with self.transaction(write=False) as connection:
                row = connection.execute(
                    """
                    SELECT items.id
                    FROM items
                    WHERE items.owner_id = ? AND NOT EXISTS (
                        SELECT 1 FROM photo_batches WHERE photo_batches.item_id = items.id
                    ) AND EXISTS (
                        SELECT 1 FROM photos
                        WHERE photos.item_id = items.id AND photos.position IS NOT NULL
                    )
                    ORDER BY items.created_at DESC, items.id DESC
                    LIMIT 1
                    """,
                    (owner_id,),
                ).fetchone()
                return self._get(connection, UUID(row["id"])) if row else None

        return await asyncio.to_thread(query)

    @staticmethod
    def _write_photos(connection: sqlite3.Connection, item: Item) -> None:
        # Keep departed photos addressable by historical draft versions.
        connection.execute("UPDATE photos SET position = NULL WHERE item_id = ?", (str(item.id),))
        for position, photo in enumerate(item.photos):
            result = connection.execute(
                """
                INSERT INTO photos VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET position = excluded.position,
                    processed_path = excluded.processed_path, role = excluded.role,
                    transform = excluded.transform, schema_version = excluded.schema_version
                WHERE photos.item_id = excluded.item_id
                    AND photos.original_path = excluded.original_path
                    AND photos.sha256 = excluded.sha256
                    AND photos.position IS NULL
                """,
                (str(photo.id), str(item.id), position, _relative(photo.original_path),
                 _relative(photo.processed_path), photo.sha256, photo.role,
                 json.dumps(photo.transform), photo.schema_version),
            )
            if result.rowcount == 0:
                raise ValueError("Photo originals are immutable and can appear once per item")

    @staticmethod
    def _invalidate(
        connection: sqlite3.Connection, item_id: UUID, stages: set[StageName]
    ) -> None:
        connection.executemany(
            "UPDATE stage_runs SET invalidated = 1 "
            "WHERE item_id = ? AND stage = ? AND invalidated = 0",
            [(str(item_id), stage) for stage in stages],
        )

    def _write_item(
        self, connection: sqlite3.Connection, item: Item, expected_revision: int | None
    ) -> None:
        data = (
            item.revision, item.status, json.dumps(item.model_dump(mode="json")["facts"]),
            _kopecks(item.purchase_price), _utc(item.updated_at), item.schema_version,
        )
        if expected_revision is None:
            if item.revision != 1:
                raise ValueError("New items start at revision 1")
            connection.execute(
                "INSERT INTO items "
                "(revision, status, facts, purchase_kopecks, updated_at, schema_version, "
                "id, owner_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (*data, str(item.id), item.owner_id, _utc(item.created_at)),
            )
            self._write_photos(connection, item)
            return
        previous = self._get(connection, item.id)
        if previous.revision != expected_revision or item.revision != expected_revision + 1:
            raise StaleRevisionError("Item revision changed")
        if (previous.owner_id, previous.created_at) != (item.owner_id, item.created_at):
            raise ValueError("Item owner and creation time are immutable")
        connection.execute(
            "UPDATE items SET revision = ?, status = ?, facts = ?, purchase_kopecks = ?, "
            "updated_at = ?, schema_version = ? WHERE id = ?",
            (*data, str(item.id)),
        )
        self._write_photos(connection, item)
        self._invalidate(connection, item.id, changed_stages(previous, item))
        checkpoint(connection, item)

    async def create(self, item: Item) -> None:
        await self._save(item, None)

    async def save(self, item: Item, *, expected_revision: int) -> None:
        await self._save(item, expected_revision)

    async def save_for_stage(
        self, item: Item, *, expected_revision: int, run: StageRun,
    ) -> None:
        """Apply a successful stage result only while it is still current for this item."""
        def save() -> None:
            with self.transaction() as connection:
                row = connection.execute(
                    "SELECT * FROM stage_runs WHERE id = ? AND item_id = ? AND stage = ? "
                    "AND status = 'succeeded' AND invalidated = 0",
                    (str(run.id), str(item.id), run.stage),
                ).fetchone()
                if row is None or self._stage_run(row) != run:
                    raise StaleRevisionError("Stage result is no longer current")
                old_item = self._get(connection, item.id)
                self._write_item(connection, item, expected_revision)
                if run.stage == StageName.PHOTOS and item.status == ItemStatus.PRELIMINARY:
                    if same_listing_inputs(old_item, item):
                        draft_row = connection.execute(
                            "SELECT data FROM preliminary_drafts "
                            "WHERE item_id = ? AND item_revision = ?",
                            (str(item.id), expected_revision),
                        ).fetchone()
                        if draft_row is not None:
                            draft = PreliminaryDraft.model_validate_json(draft_row["data"])
                            updated = draft.model_copy(update={"item_revision": item.revision})
                            connection.execute(
                                "INSERT INTO preliminary_drafts VALUES (?, ?, ?)",
                                (str(item.id), item.revision, updated.model_dump_json()),
                            )

        await asyncio.to_thread(save)

    async def _save(self, item: Item, expected_revision: int | None) -> None:
        def save() -> None:
            with self.transaction() as connection:
                self._write_item(connection, item, expected_revision)

        await asyncio.to_thread(save)

    async def get_conversation(self, owner_id: int) -> Conversation | None:
        def query() -> Conversation | None:
            with self.transaction(write=False) as connection:
                row = connection.execute(
                    "SELECT * FROM conversations WHERE owner_id = ?", (owner_id,)
                ).fetchone()
                if not row:
                    return None
                return Conversation(
                    owner_id, UUID(row["item_id"]) if row["item_id"] else None,
                    row["state"], json.loads(row["data"]),
                )

        return await asyncio.to_thread(query)

    async def has_processed_update(self, update_id: int) -> bool:
        def query() -> bool:
            with self.transaction(write=False) as connection:
                return connection.execute(
                    "SELECT 1 FROM processed_updates WHERE update_id = ?", (update_id,)
                ).fetchone() is not None

        return await asyncio.to_thread(query)

    async def apply_intake(
        self, update_id: int, conversation: Conversation, *,
        item: Item | None = None, expected_revision: int | None = None,
        start_batch: bool = False,
    ) -> bool:
        def save() -> bool:
            with self.transaction() as connection:
                claimed = connection.execute(
                    "INSERT INTO processed_updates VALUES (?, ?) ON CONFLICT DO NOTHING",
                    (update_id, _utc(datetime.now(UTC))),
                )
                if claimed.rowcount == 0:
                    return False
                if item is not None:
                    if item.owner_id != conversation.owner_id:
                        raise ValueError("Conversation and item owners differ")
                    self._write_item(connection, item, expected_revision)
                    if (self.compute_kind and item.status == ItemStatus.PROCESSING
                            and conversation.data.get("batch_id") != str(item.id)):
                        enqueue(connection, item, self.compute_kind)
                    if start_batch:
                        batch = Batch(item_id=item.id, owner_id=item.owner_id)
                        connection.execute(
                            "INSERT INTO photo_batches VALUES (?, ?, ?, ?)",
                            (str(item.id), item.owner_id, batch.revision, batch.model_dump_json()),
                        )
                connection.execute(
                    "INSERT INTO conversations VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(owner_id) DO UPDATE SET item_id = excluded.item_id, "
                    "state = excluded.state, data = excluded.data",
                    (conversation.owner_id,
                     str(conversation.item_id) if conversation.item_id else None,
                     conversation.state, json.dumps(conversation.data)),
                )
                return True

        return await asyncio.to_thread(save)

    async def get_batch(self, owner_id: int, item_id: UUID) -> Batch | None:
        def query() -> Batch | None:
            with self.transaction(write=False) as connection:
                row = connection.execute(
                    "SELECT data FROM photo_batches WHERE item_id = ? AND owner_id = ?",
                    (str(item_id), owner_id),
                ).fetchone()
                return Batch.model_validate_json(row["data"]) if row else None

        return await asyncio.to_thread(query)

    async def save_batch(self, batch: Batch, *, items: list[Item] | None = None) -> None:
        def save() -> None:
            with self.transaction() as connection:
                source = self._get(connection, batch.item_id)
                if source.owner_id != batch.owner_id or source.revision != batch.source_revision:
                    raise StaleRevisionError("Batch source changed")
                result = connection.execute(
                    "UPDATE photo_batches SET data = ?, revision = ? "
                    "WHERE item_id = ? AND owner_id = ? AND revision = ?",
                    (batch.model_dump_json(), batch.revision, str(batch.item_id),
                     batch.owner_id, batch.revision - 1),
                )
                if result.rowcount != 1:
                    raise StaleRevisionError("Batch layout changed")
                groups = {child: group for group, child in batch.children.items()}
                for item in items or []:
                    self._write_item(connection, item, None)
                    if self.compute_kind:
                        enqueue(connection, item, "listing", bundle=str(batch.item_id),
                                group=groups[item.id])

        await asyncio.to_thread(save)

    async def get_preliminary_draft(self, item: Item) -> PreliminaryDraft | None:
        def query() -> PreliminaryDraft | None:
            with self.transaction(write=False) as connection:
                row = connection.execute(
                    "SELECT data FROM preliminary_drafts WHERE item_id = ? AND item_revision = ?",
                    (str(item.id), item.revision),
                ).fetchone()
                return PreliminaryDraft.model_validate_json(row["data"]) if row else None

        return await asyncio.to_thread(query)

    async def save_preliminary_item(
        self, item: Item, draft: PreliminaryDraft | None, *, expected_revision: int,
    ) -> None:
        def save() -> None:
            with self.transaction() as connection:
                self._write_item(connection, item, expected_revision)
                if draft is not None:
                    if (draft.item_id, draft.item_revision) != (item.id, item.revision):
                        raise ValueError("Draft targets a different item revision")
                    selected = set(draft.photo_ids)
                    if not selected or draft.photo_ids != [
                        photo.id for photo in item.photos if photo.id in selected
                    ]:
                        raise ValueError("Draft photos do not match the item")
                    connection.execute(
                        "INSERT INTO preliminary_drafts VALUES (?, ?, ?)",
                        (str(item.id), item.revision, draft.model_dump_json()),
                    )

        await asyncio.to_thread(save)

    async def save_draft(self, draft: Draft) -> None:
        def save() -> None:
            with self.transaction() as connection:
                item = self._get(connection, draft.item_id)
                if item.revision != draft.item_revision:
                    raise StaleRevisionError("Draft targets an outdated item")
                if not set(draft.photo_ids).issubset({photo.id for photo in item.photos}):
                    raise ValueError("Draft photo belongs to another item")
                version = connection.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM drafts WHERE item_id = ?",
                    (str(draft.item_id),),
                ).fetchone()[0]
                if draft.version != version + 1:
                    raise StaleRevisionError("Draft revision changed")
                self._insert_draft(connection, draft)

        await asyncio.to_thread(save)

    @staticmethod
    def _insert_draft(connection: sqlite3.Connection, draft: Draft) -> None:
        connection.execute(
            "INSERT INTO drafts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(draft.item_id), draft.version, draft.item_revision, draft.title,
             draft.description, _kopecks(draft.price),
             json.dumps([str(i) for i in draft.photo_ids]),
             _utc(draft.approved_at) if draft.approved_at else None, draft.schema_version),
        )

    async def approve_listing(
        self, owner_id: int, item_id: UUID, revision: int, now: datetime, policy: QueuePolicy,
    ) -> QueueEntry:
        def save() -> QueueEntry:
            with self.transaction() as connection:
                item = self._get(connection, item_id)
                if item.owner_id != owner_id:
                    raise KeyError(item_id)
                key = str(item.id)
                existing = connection.execute(
                    "SELECT q.*, d.item_revision FROM queue_entries AS q "
                    "JOIN drafts AS d ON d.item_id = q.item_id AND d.version = q.draft_version "
                    "WHERE q.item_id = ? AND q.status IN ('scheduled', 'snoozed')",
                    (key,),
                ).fetchone()
                if existing:
                    entry = dict(existing)
                    if entry.pop("item_revision") != revision:
                        raise StaleRevisionError("A different revision is queued")
                    return QueueEntry.model_validate(entry)
                if item.revision != revision or item.status != ItemStatus.PRELIMINARY:
                    raise StaleRevisionError("Listing changed")
                row = connection.execute(
                    "SELECT data FROM preliminary_drafts WHERE item_id = ? AND item_revision = ?",
                    (key, revision),
                ).fetchone()
                if row is None:
                    raise StaleRevisionError("Listing draft missing")
                draft = PreliminaryDraft.model_validate_json(row["data"])
                ready_photos = {photo.id for photo in item.photos if photo.processed_path}
                if (
                    draft.price is None or not draft.is_ready(item.facts)
                    or not draft.photo_ids or not set(draft.photo_ids) <= ready_photos
                ):
                    raise ValueError(
                        "Откройте объявление и завершите подготовку цены и фотографий."
                    )

                day = now.astimezone(policy.timezone).date()
                scheduled = policy.next_slot(now, [
                    datetime.fromisoformat(row["scheduled_at"])
                    for row in connection.execute(
                        "SELECT q.scheduled_at FROM queue_entries AS q "
                        "JOIN items AS i ON i.id = q.item_id "
                        "WHERE i.owner_id = ? AND q.status != 'cancelled' "
                        "AND q.scheduled_at >= ? AND q.scheduled_at < ?",
                        (owner_id, _utc(datetime.combine(day, time.min, policy.timezone)),
                         _utc(datetime.combine(
                             day + timedelta(days=policy.days), time.min, policy.timezone,
                         ))),
                    )
                ]).astimezone(UTC)
                version = connection.execute(
                    "SELECT COALESCE(MAX(version), 0) + 1 FROM drafts WHERE item_id = ?", (key,),
                ).fetchone()[0]
                self._insert_draft(connection, Draft(
                    item_id=item_id, item_revision=revision, version=version, title=draft.title,
                    description=draft.description, price=draft.price, photo_ids=draft.photo_ids,
                    approved_at=now,
                ))
                entry = QueueEntry(
                    id=uuid4(), item_id=item_id, draft_version=version, consent_at=now,
                    scheduled_at=scheduled, status="scheduled",
                )
                connection.execute(
                    "INSERT INTO queue_entries "
                    "(id, item_id, draft_version, consent_at, scheduled_at, status) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (str(entry.id), key, version, _utc(now), _utc(scheduled), entry.status),
                )
                connection.execute(
                    "INSERT INTO reminder_jobs (id, queue_id, due_at, kind, status) "
                    "VALUES (?, ?, ?, 'publication', 'pending')",
                    (str(uuid4()), str(entry.id), _utc(scheduled)),
                )
                self._write_item(connection, item.model_copy(update={
                    "revision": revision + 1, "status": ItemStatus.QUEUED, "updated_at": now,
                }), revision)
                return entry

        return await asyncio.to_thread(save)

    async def get_draft(self, item_id: UUID, version: int | None = None) -> Draft | None:
        def query() -> Draft | None:
            with self.transaction(write=False) as connection:
                row = connection.execute(
                    "SELECT * FROM drafts WHERE item_id = ? AND (? IS NULL OR version = ?) "
                    "ORDER BY version DESC LIMIT 1",
                    (str(item_id), version, version),
                ).fetchone()
                return self._draft(row) if row is not None else None

        return await asyncio.to_thread(query)

    @staticmethod
    def _draft(row: sqlite3.Row) -> Draft:
        draft = dict(row)
        draft["price"] = _rubles(draft.pop("price_kopecks"))
        draft["photo_ids"] = json.loads(draft["photo_ids"])
        return Draft.model_validate(draft)

    async def list_active_queue(
        self, owner_id: int, *, offset: int, limit: int,
    ) -> list[QueueListing]:
        def query() -> list[QueueListing]:
            with self.transaction(write=False) as connection:
                rows = connection.execute(
                    "SELECT q.id AS queue_id, q.scheduled_at, d.title, d.price_kopecks "
                    "FROM queue_entries AS q "
                    "JOIN items AS i ON i.id = q.item_id "
                    "JOIN drafts AS d ON d.item_id = q.item_id AND d.version = q.draft_version "
                    "WHERE i.owner_id = ? AND i.status = 'queued' "
                    "AND q.status IN ('scheduled', 'snoozed') "
                    "ORDER BY q.scheduled_at, q.id LIMIT ? OFFSET ?",
                    (owner_id, limit, offset),
                )
                return [
                    QueueListing(
                        queue_id=row["queue_id"], scheduled_at=row["scheduled_at"],
                        title=row["title"], price=_rubles(row["price_kopecks"]),
                    )
                    for row in rows
                ]

        return await asyncio.to_thread(query)

    @staticmethod
    def _queued_draft(
        connection: sqlite3.Connection, owner_id: int, queue_id: UUID,
    ) -> Draft:
        row = connection.execute(
            "SELECT d.* FROM queue_entries AS q "
            "JOIN items AS i ON i.id = q.item_id "
            "JOIN drafts AS d ON d.item_id = q.item_id AND d.version = q.draft_version "
            "WHERE q.id = ? AND i.owner_id = ? AND i.status = 'queued' "
            "AND q.status IN ('scheduled', 'snoozed') AND d.approved_at IS NOT NULL "
            "AND i.revision = d.item_revision + 1",
            (str(queue_id), owner_id),
        ).fetchone()
        if row is None:
            raise StaleRevisionError("Listing no longer in queue")
        return Database._draft(row)

    async def queued_package(self, owner_id: int, queue_id: UUID) -> tuple[Draft, list[str]]:
        def query() -> tuple[Draft, list[str]]:
            with self.transaction(write=False) as connection:
                draft = self._queued_draft(connection, owner_id, queue_id)
                item = self._get(connection, draft.item_id)
                paths = {
                    photo.id: photo.processed_path for photo in item.photos if photo.processed_path
                }
                if not set(draft.photo_ids) <= paths.keys():
                    raise FileNotFoundError("Approved photos missing")
                return draft, [paths[photo_id] for photo_id in draft.photo_ids]

        return await asyncio.to_thread(query)

    @staticmethod
    def _publication(row: sqlite3.Row) -> Publication:
        data = dict(row)
        data["facts"] = json.loads(data["facts"])
        data["asking_price"] = _rubles(data.pop("asking_price_kopecks"))
        data["purchase_price"] = _rubles(data.pop("purchase_price_kopecks"))
        return Publication.model_validate(data)

    async def get_publication(self, owner_id: int, item_id: UUID) -> Publication | None:
        def query() -> Publication | None:
            with self.transaction(write=False) as connection:
                row = connection.execute(
                    "SELECT * FROM publications WHERE owner_id = ? AND item_id = ?",
                    (owner_id, str(item_id)),
                ).fetchone()
                return self._publication(row) if row else None

        return await asyncio.to_thread(query)

    async def record_price_snapshot(
        self, run: StageRun, offers: list[Comparable], recommendation: Decimal | None = None,
    ) -> None:
        def save() -> None:
            with self.transaction() as connection:
                connection.executemany(
                    "INSERT INTO price_analogs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(run_id, position) DO NOTHING",
                    [
                        (str(run.id), str(run.item_id), position, offer.title,
                         _kopecks(offer.price), offer.url, offer.source, offer.condition,
                         str(offer.relevance) if offer.relevance is not None else None,
                         _utc(offer.observed_at))
                        for position, offer in enumerate(offers)
                    ],
                )
                if run.stage == StageName.PRICING:
                    connection.execute(
                        "INSERT INTO price_estimates VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                        (str(run.id), str(run.item_id), _kopecks(recommendation)),
                    )

        await asyncio.to_thread(save)

    async def record_api_usage(self, event: ApiUsage) -> None:
        def save() -> None:
            with self.transaction() as con:
                con.execute(
                    "INSERT INTO api_usage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (str(event.id), str(event.item_id) if event.item_id else None,
                     event.service, event.operation, event.provider_request_id, event.model,
                     event.prompt_version, event.input_tokens, event.output_tokens,
                     str(event.cost) if event.cost is not None else None, event.currency,
                     event.cost_kind, event.duration_ms, event.status, _utc(event.started_at)),
                )

        await asyncio.to_thread(save)

    @staticmethod
    def _cancel_reminder_jobs(connection: sqlite3.Connection, queue_id: str) -> None:
        connection.execute(
            "UPDATE reminder_jobs SET status = 'cancelled', lease_until = NULL "
            "WHERE queue_id = ? AND status IN ('pending', 'running')",
            (queue_id,),
        )

    async def remove_from_queue(self, owner_id: int, queue_id: UUID, now: datetime) -> None:
        def save() -> None:
            with self.transaction() as connection:
                draft = self._queued_draft(connection, owner_id, queue_id)
                item = self._get(connection, draft.item_id)
                row = connection.execute(
                    "SELECT data FROM preliminary_drafts WHERE item_id = ? AND item_revision = ?",
                    (str(item.id), draft.item_revision),
                ).fetchone()
                if row is None:
                    raise StaleRevisionError("Original working draft missing")
                editable = PreliminaryDraft.model_validate_json(row["data"])
                updated = item.model_copy(update={
                    "revision": item.revision + 1, "status": ItemStatus.PRELIMINARY,
                    "updated_at": now,
                })
                self._write_item(connection, updated, item.revision)
                connection.execute(
                    "INSERT INTO preliminary_drafts VALUES (?, ?, ?)",
                    (str(item.id), updated.revision, editable.model_copy(
                        update={"item_revision": updated.revision},
                    ).model_dump_json()),
                )
                key = str(queue_id)
                connection.execute(
                    "UPDATE queue_entries SET status = 'cancelled' WHERE id = ?", (key,),
                )
                self._cancel_reminder_jobs(connection, key)

        await asyncio.to_thread(save)

    async def mark_published(
        self, owner_id: int, queue_id: UUID, published_at: datetime,
    ) -> Publication:
        timestamp = _utc(published_at)

        def save() -> Publication:
            with self.transaction() as connection:
                key = str(queue_id)
                existing = connection.execute(
                    "SELECT * FROM publications WHERE owner_id = ? AND queue_id = ?",
                    (owner_id, key),
                ).fetchone()
                if existing:
                    return self._publication(existing)
                draft = self._queued_draft(connection, owner_id, queue_id)
                item = self._get(connection, draft.item_id)
                record = Publication(
                    item_id=item.id, owner_id=owner_id, queue_id=queue_id,
                    draft_version=draft.version, title=draft.title, facts=item.facts,
                    asking_price=draft.price, purchase_price=item.purchase_price,
                    published_at=published_at.astimezone(UTC),
                )
                connection.execute(
                    "INSERT INTO publications "
                    "(item_id, owner_id, queue_id, draft_version, title, facts, "
                    "asking_price_kopecks, purchase_price_kopecks, published_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (str(item.id), owner_id, key, draft.version, draft.title,
                     json.dumps(item.model_dump(mode="json")["facts"]),
                     _kopecks(draft.price), _kopecks(item.purchase_price), timestamp),
                )
                connection.execute("UPDATE queue_entries SET status = 'done' WHERE id = ?", (key,))
                self._cancel_reminder_jobs(connection, key)
                self._write_item(connection, item.model_copy(update={
                    "revision": item.revision + 1, "status": ItemStatus.PUBLISHED,
                    "updated_at": record.published_at,
                }), item.revision)
                return record

        return await asyncio.to_thread(save)

    async def recover_reminders(self, owner_id: int) -> None:
        def recover() -> None:
            with self.transaction() as con:
                con.execute(
                    "UPDATE reminder_jobs SET status = 'uncertain', lease_until = NULL "
                    "WHERE status = 'running' AND queue_id IN ("
                    "SELECT q.id FROM queue_entries AS q JOIN items AS i ON i.id = q.item_id "
                    "WHERE i.owner_id = ?)", (owner_id,),
                )
                con.execute(
                    "UPDATE outbox SET status = 'uncertain' WHERE status = 'sending' "
                    "AND event_key LIKE ?", (f"reminder:{owner_id}:%",),
                )

        await asyncio.to_thread(recover)

    async def claim_reminder(
        self, owner_id: int, now: datetime, interval: timedelta,
    ) -> ReminderClaim | None:
        timestamp = _utc(now)
        next_time = _utc(now + interval)

        def claim() -> ReminderClaim | None:
            with self.transaction() as con:
                last = con.execute(
                    "SELECT value FROM settings WHERE owner_id = ? "
                    "AND name = 'last_reminder_claim'",
                    (owner_id,),
                ).fetchone()
                if last and datetime.fromisoformat(json.loads(last["value"])) + interval > now:
                    return None
                due = list(con.execute(
                    "SELECT j.id, j.queue_id FROM reminder_jobs AS j "
                    "JOIN queue_entries AS q ON q.id = j.queue_id "
                    "JOIN items AS i ON i.id = q.item_id "
                    "WHERE i.owner_id = ? AND i.status = 'queued' "
                    "AND q.status IN ('scheduled', 'snoozed') "
                    "AND j.status = 'pending' AND j.due_at <= ?",
                    (owner_id, timestamp),
                ))
                if not due:
                    return None
                queues = {row["queue_id"] for row in due}
                identifier = uuid4()
                con.execute(
                    "INSERT INTO outbox (event_key, payload, status) VALUES (?, ?, 'sending')",
                    (f"reminder:{owner_id}:{identifier}", json.dumps({"time": timestamp})),
                )
                con.execute(
                    "INSERT INTO settings (owner_id, name, value) "
                    "VALUES (?, 'last_reminder_claim', ?) "
                    "ON CONFLICT(owner_id, name) DO UPDATE SET value = excluded.value",
                    (owner_id, json.dumps(timestamp)),
                )
                con.executemany(
                    "UPDATE reminder_jobs SET status = 'running', attempts = attempts + 1 "
                    "WHERE id = ?", [(row["id"],) for row in due],
                )
                con.executemany(
                    "INSERT INTO reminder_jobs (id, queue_id, due_at, kind, status) "
                    "VALUES (?, ?, ?, 'publication', 'pending')",
                    [(str(uuid4()), queue, next_time) for queue in queues],
                )
                return ReminderClaim(
                    id=identifier, owner_id=owner_id, item_count=len(queues),
                    job_ids=tuple(UUID(row["id"]) for row in due), claimed_at=now,
                )

        return await asyncio.to_thread(claim)

    async def finish_reminder(
        self, claim: ReminderClaim, outcome: str, message_id: int | None = None,
    ) -> None:
        def save() -> None:
            with self.transaction() as con:
                updated = con.execute(
                    "UPDATE outbox SET status = ?, telegram_message_ids = ? "
                    "WHERE event_key = ? AND status = 'sending'",
                    (outcome, json.dumps([message_id]) if message_id is not None else None,
                     f"reminder:{claim.owner_id}:{claim.id}"),
                )
                if not updated.rowcount:
                    return
                con.executemany(
                    "UPDATE reminder_jobs SET status = ? WHERE id = ? AND status = 'running'",
                    [(outcome, str(job)) for job in claim.job_ids],
                )
                if message_id is not None:
                    con.executemany(
                        "UPDATE queue_entries SET last_reminded_at = ? WHERE id = "
                        "(SELECT queue_id FROM reminder_jobs WHERE id = ?)",
                        [(_utc(claim.claimed_at), str(job)) for job in claim.job_ids],
                    )

        await asyncio.to_thread(save)

    @staticmethod
    def _stage_run(row: sqlite3.Row) -> StageRun:
        data = dict(row)
        del data["invalidated"], data["item_revision"], data["input_json"]
        return StageRun.model_validate(data)

    async def current_runs(self, item_id: UUID) -> dict[StageName, StageRun]:
        def query() -> dict[StageName, StageRun]:
            with self.transaction(write=False) as connection:
                return {
                    StageName(row["stage"]): self._stage_run(row)
                    for row in connection.execute(
                        "SELECT * FROM stage_runs WHERE item_id = ? "
                        "AND status = 'succeeded' AND invalidated = 0",
                        (str(item_id),),
                    )
                }

        return await asyncio.to_thread(query)

    async def claim_run(
        self, run: StageRun, *, revision: int, input_json: str,
        dependency_ids: dict[StageName, UUID | None], force: bool,
    ) -> StageRun:
        def claim() -> StageRun:
            with self.transaction() as connection:
                item = self._get(connection, run.item_id)
                if item.revision != revision:
                    raise StaleRevisionError("Item revision changed")
                for stage, expected in dependency_ids.items():
                    dependency = connection.execute(
                        "SELECT id FROM stage_runs WHERE item_id = ? AND stage = ? "
                        "AND status = 'succeeded' AND invalidated = 0", (str(run.item_id), stage),
                    ).fetchone()
                    if (UUID(dependency["id"]) if dependency else None) != expected:
                        raise StaleRevisionError("Stage dependency changed")
                active = connection.execute(
                    "SELECT * FROM stage_runs WHERE item_id = ? AND stage = ? "
                    "AND invalidated = 0 AND status IN ('succeeded', 'running')",
                    (str(run.item_id), run.stage),
                ).fetchall()
                now = datetime.now(UTC)
                for row in active:
                    if row["status"] == "running":
                        started = datetime.fromisoformat(row["started_at"])
                        if row["item_revision"] == revision and now - started < STAGE_LEASE:
                            raise RuntimeError("Stage is already running")
                        connection.execute(
                            "UPDATE stage_runs SET status = 'failed', error_code = 'interrupted', "
                            "finished_at = ?, invalidated = 1 WHERE id = ?",
                            (_utc(now), row["id"]),
                        )
                    elif not force and row["input_hash"] == run.input_hash:
                        return self._stage_run(row)
                connection.execute(
                    "INSERT INTO stage_runs "
                    "(id, item_id, item_revision, stage, input_hash, implementation_version, "
                    "input_json, status, started_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)",
                    (str(run.id), str(run.item_id), revision, run.stage, run.input_hash,
                     run.implementation_version, input_json, _utc(now)),
                )
                checkpoint(connection, item, run.id)
                return run.model_copy(update={"started_at": now})

        return await asyncio.to_thread(claim)

    async def finish_run(
        self, run: StageRun, *, output_path: str | None = None, error_code: str | None = None
    ) -> StageRun:
        def finish() -> StageRun:
            with self.transaction() as connection:
                row = connection.execute(
                    "SELECT * FROM stage_runs WHERE id = ?", (str(run.id),)
                ).fetchone()
                if row is None or row["status"] != "running":
                    raise StaleRevisionError("Stage attempt is no longer active")
                item = self._get(connection, run.item_id)
                stale = row["invalidated"] or item.revision != row["item_revision"]
                error = "stale_revision" if stale else error_code
                if not error:
                    self._invalidate(connection, run.item_id, downstream(run.stage))
                now = _utc(datetime.now(UTC))
                saved = connection.execute(
                    "UPDATE stage_runs SET status = ?, output_path = ?, error_code = ?, "
                    "finished_at = ?, invalidated = ? WHERE id = ? RETURNING *",
                    ("failed" if error else "succeeded", _relative(output_path), error,
                     now, int(bool(stale)), str(run.id)),
                ).fetchone()
                return self._stage_run(saved)

        saved = await asyncio.to_thread(finish)
        if saved.error_code == "stale_revision":
            raise StaleRevisionError("Stage input changed during execution")
        return saved

    async def get_run(self, run_id: UUID) -> StageRun | None:
        def query() -> StageRun | None:
            with self.transaction(write=False) as connection:
                row = connection.execute(
                    "SELECT * FROM stage_runs WHERE id = ?", (str(run_id),)
                ).fetchone()
                return self._stage_run(row) if row else None

        return await asyncio.to_thread(query)


def open_database(path: Path) -> Database:
    database = Database(path)
    database.migrate()
    return database
