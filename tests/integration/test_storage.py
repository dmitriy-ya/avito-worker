import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from importlib.resources import files
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import Conversation, Database, open_database
from avito_worker.application.queue import QueuePolicy
from avito_worker.application.reminders import dispatch_due
from avito_worker.domain.batches import PreliminaryDraft
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import Draft, Item, ItemStatus, Photo


def new_item():
    now = datetime.now(timezone(timedelta(hours=3)))
    return Item(id=uuid4(), owner_id=42, created_at=now, updated_at=now)


async def test_migrations_and_item_survive_reopen(tmp_path):
    path = tmp_path / "nested" / "app.sqlite3"
    database = Database(path)
    assert database.schema_version() == 0
    assert not path.parent.exists()
    assert database.migrate() == 6
    original = new_item().model_copy(update={"purchase_price": Decimal("12.34")})
    await database.create(original)

    reopened = open_database(path)
    assert await reopened.get(original.id) == original
    with reopened.transaction(write=False) as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        row = connection.execute(
            "SELECT purchase_kopecks, created_at FROM items WHERE id = ?", (str(original.id),)
        ).fetchone()
        assert tuple(row) == (1234, original.created_at.astimezone(UTC).isoformat())
        assert connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0] == 6


async def test_batch_migration_preserves_existing_collection(tmp_path):
    path = tmp_path / "app.sqlite3"
    initial = files("avito_worker.adapters.storage") / "migrations" / "001_initial.sql"
    with sqlite3.connect(path) as connection:
        connection.executescript(initial.read_text(encoding="utf-8"))
        connection.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, "
                           "applied_at TEXT NOT NULL)")
        connection.execute("INSERT INTO schema_migrations VALUES (1, '2026-03-15T00:00:00Z')")
    database = Database(path)
    item = new_item().model_copy(update={
        "photos": [Photo(id=uuid4(), sha256="synthetic", original_path="originals/photo.jpg")],
    })
    conversation = Conversation(item.owner_id, item.id, "collecting", {"start_message_id": 1})
    assert await database.apply_intake(1, conversation, item=item)

    updated = open_database(path)
    assert updated.schema_version() == 6
    assert await updated.get(item.id) == item
    assert await updated.get_conversation(item.owner_id) == conversation
    assert await updated.latest_item_with_photos(item.owner_id) == item
    assert await updated.get_batch(item.owner_id, item.id) is None


async def test_publications_migration_preserves_queue_and_records_known_cost_once(tmp_path):
    path = tmp_path / "app.sqlite3"
    migrations = files("avito_worker.adapters.storage") / "migrations"
    with sqlite3.connect(path) as connection:
        for name in ("001_initial.sql", "002_batches.sql"):
            connection.executescript((migrations / name).read_text(encoding="utf-8"))
        connection.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, "
                           "applied_at TEXT NOT NULL)")
        connection.executemany("INSERT INTO schema_migrations VALUES (?, ?)", [
            (version, "2026-03-15T00:00:00Z") for version in (1, 2)
        ])

    database = Database(path)
    owner = 42
    now = datetime(2026, 12, 7, 8, tzinfo=UTC)
    photo = Photo(
        id=uuid4(), sha256="synthetic", original_path="originals/photo.jpg",
        processed_path="processed/photo.jpg",
    )
    item = Item(
        id=uuid4(), owner_id=owner, photos=[photo], purchase_price=Decimal("480.09"),
        status=ItemStatus.PRELIMINARY, created_at=now, updated_at=now,
    )
    await database.create(item)
    await database.save_preliminary_item(
        item.model_copy(update={"revision": 2}),
        PreliminaryDraft(
            item_id=item.id, item_revision=2, title="Куртка", description="Описание куртки",
            price=Decimal("1090.03"), photo_ids=[photo.id],
        ),
        expected_revision=1,
    )
    policy = QueuePolicy(ZoneInfo("Europe/Moscow"), (12,), days=7, daily_limit=3)
    queued = await database.approve_listing(owner, item.id, 2, now, policy)

    upgraded = open_database(path)
    assert upgraded.schema_version() == 6
    assert [row.queue_id for row in await upgraded.list_active_queue(owner, offset=0, limit=8)] == [
        queued.id,
    ]
    await upgraded.remove_from_queue(owner, queued.id, now)
    removed = await upgraded.get(item.id)
    assert removed.status == ItemStatus.PRELIMINARY
    assert (await upgraded.get_preliminary_draft(removed)).price == Decimal("1090.03")
    assert not await upgraded.list_active_queue(owner, offset=0, limit=8)
    with pytest.raises(StaleRevisionError):
        await upgraded.mark_published(owner, queued.id, now)
    queued = await upgraded.approve_listing(owner, item.id, removed.revision, now, policy)
    due = queued.scheduled_at
    interval = timedelta(days=1)
    missed = await upgraded.claim_reminder(owner, due, interval)
    assert missed is not None
    restarted = open_database(path)
    await restarted.recover_reminders(owner)
    assert await restarted.claim_reminder(owner, due, interval) is None
    delivered = []

    async def send(recipient, count):
        delivered.append((recipient, count))
        return 101

    async def reminders_at(when):
        return await dispatch_due(
            restarted, send, owner, when, interval, policy.timezone, 21, 10,
        )

    assert not await reminders_at(due + interval + timedelta(hours=12))
    assert not delivered
    later = due + 2 * interval
    assert await reminders_at(later)
    assert not await reminders_at(later)
    assert delivered == [(owner, 1)]
    with pytest.raises(StaleRevisionError):
        await upgraded.mark_published(999, queued.id, now)
    records = await asyncio.gather(
        upgraded.mark_published(owner, queued.id, later),
        upgraded.mark_published(owner, queued.id, later + timedelta(seconds=1)),
    )
    record = records[0]
    assert records[1] == record == await upgraded.get_publication(owner, item.id)
    assert record.purchase_price == Decimal("480.09")
    assert record.asking_price == Decimal("1090.03")
    assert record.draft_version == queued.draft_version
    assert not await reminders_at(later + interval)
    with upgraded.transaction(write=False) as con:
        row = con.execute(
            "SELECT title, user_price, published_price_kopecks, status, sold_at FROM announcements "
            "WHERE id = ?", (str(item.id),),
        ).fetchone()
        assert tuple(row) == ("Куртка", "1090.03", 109003, "published", None)


async def test_item_revision_and_photo_write_are_atomic(tmp_path):
    database = open_database(tmp_path / "app.sqlite3")
    original_photo = Photo(id=uuid4(), sha256="hash", original_path="originals/photo.jpg")
    item = new_item().model_copy(update={"photos": [original_photo]})
    await database.create(item)
    modified = item.model_copy(
        update={
            "revision": 2,
            "photos": [original_photo.model_copy(update={"sha256": "changed"})],
        }
    )
    with pytest.raises(ValueError, match="immutable"):
        await database.save(modified, expected_revision=1)
    assert await database.get(item.id) == item
    modified = item.model_copy(update={"revision": 2})
    await database.save(modified, expected_revision=1)
    with pytest.raises(StaleRevisionError):
        await database.save(modified, expected_revision=1)


async def test_intake_receipt_and_owner_check_share_transaction(tmp_path):
    path = tmp_path / "app.sqlite3"
    database = open_database(path)
    item = new_item()
    wrong_conversation = Conversation(item.owner_id + 1, item.id, "collecting")
    with pytest.raises(ValueError, match="owners differ"):
        await database.apply_intake(123, wrong_conversation, item=item)
    assert not await database.has_processed_update(123)
    conversation = Conversation(item.owner_id, item.id, "collecting", {"album_keys": []})
    results = await asyncio.gather(
        database.apply_intake(123, conversation, item=item),
        database.apply_intake(123, conversation, item=item),
    )
    assert sorted(results) == [False, True]
    reopened = open_database(path)
    assert await reopened.get_conversation(item.owner_id) == conversation
    assert await reopened.has_processed_update(123)
    with pytest.raises(sqlite3.IntegrityError):
        await reopened.apply_intake(124, wrong_conversation)
    assert not await reopened.has_processed_update(124)


async def test_draft_versions_are_immutable_and_use_current_item_revision(tmp_path):
    database = open_database(tmp_path / "app.sqlite3")
    item = new_item()
    await database.create(item)
    draft = Draft(
        item_id=item.id, item_revision=1, version=1, title="Title", description="Description",
        price=Decimal("1000.20"), photo_ids=[],
    )
    await database.save_draft(draft)
    await database.save(item.model_copy(update={"revision": 2}), expected_revision=1)
    with pytest.raises(StaleRevisionError):
        await database.save_draft(draft.model_copy(update={"version": 2}))
    draft_v2 = draft.model_copy(update={"item_revision": 2, "version": 2})
    await database.save_draft(draft_v2)
    assert await database.get_draft(item.id, 1) == draft
    assert await database.get_draft(item.id) == draft_v2


async def test_original_replay_and_output_replacement(tmp_path, monkeypatch):
    store = FileArtifactStore(tmp_path)
    item_id = uuid4()
    photo = await store.write_original(item_id, "photo.jpg", b"original")
    assert await store.write_original(item_id, "photo.jpg", b"original") == photo
    with pytest.raises(FileExistsError):
        await store.write_original(item_id, "photo.jpg", b"changed")
    assert await store.read(photo) == b"original"

    output = await store.write(item_id, "result.json", b"old")

    def fail_replace(*args, **kwargs):
        raise OSError("replacement failed")

    with monkeypatch.context() as patch:
        patch.setattr("avito_worker.adapters.storage.files.os.replace", fail_replace)
        with pytest.raises(OSError, match="replacement failed"):
            await store.write(item_id, "result.json", b"new")
    assert await store.read(output) == b"old"
    assert list((tmp_path / output.parent).iterdir()) == [tmp_path / output]
    await store.write(item_id, "result.json", b"new")
    assert await store.read(output) == b"new"


async def test_paths_reject_escape_components_and_symlinks(tmp_path):
    root, outside = tmp_path / "data", tmp_path / "outside"
    outside.mkdir()
    target = outside / "private"
    target.write_bytes(b"private")
    store = FileArtifactStore(root)
    item_id = uuid4()
    with pytest.raises(ValueError):
        await store.write_original(item_id, "../private", b"changed")
    with pytest.raises(ValueError):
        await store.read(target)
    photo = await store.write_original(item_id, "photo.jpg", b"original")
    (root / photo.parent / "escape.jpg").symlink_to(target)
    with pytest.raises(OSError):
        await store.read(photo.with_name("escape.jpg"))
    with pytest.raises(OSError):
        await store.write_original(item_id, "escape.jpg", b"changed")
    (root / photo.parent.parent / "runs").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        await store.write(item_id, "private", b"changed")
    assert target.read_bytes() == b"private"


def test_migration_rejects_newer_schema(tmp_path):
    database = open_database(tmp_path / "app.sqlite3")
    with database.transaction() as connection:
        connection.execute("INSERT INTO schema_migrations VALUES (99, 'future')")
    assert database.schema_version() == 99
    with pytest.raises(RuntimeError, match="newer"):
        database.migrate()


async def test_draft_rejects_another_owners_photo(tmp_path):
    database = open_database(tmp_path / "app.sqlite3")
    photo = Photo(id=uuid4(), sha256="hash", original_path="originals/photo.jpg")
    photographer = new_item().model_copy(update={"photos": [photo]})
    item = new_item().model_copy(update={"owner_id": photographer.owner_id + 1})
    await database.create(photographer)
    await database.create(item)
    draft = Draft(
        item_id=item.id, item_revision=1, version=1, title="Title", description="Description",
        price=Decimal("1000.20"), photo_ids=[photo.id],
    )
    with pytest.raises(ValueError, match="another item"):
        await database.save_draft(draft)
    assert await database.get_draft(item.id) is None
