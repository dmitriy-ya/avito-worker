import hashlib
from datetime import UTC, datetime
from io import BytesIO
from uuid import uuid4

import pytest
from PIL import Image

from avito_worker.adapters.images.pillow_processor import ImageOptions, build_image_processor
from avito_worker.adapters.images.service import PhotoStageError, PhotoStageService
from avito_worker.adapters.storage.files import build_artifact_store
from avito_worker.adapters.storage.sqlite import open_database
from avito_worker.application.stages.photos import PhotoManifest
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import Item, ItemStatus, Photo, StageName


async def create_item(db, store, *, wrong_checksum=False):
    buffer = BytesIO()
    Image.new("RGB", (40, 20), (20, 90, 30)).save(buffer, "PNG")
    original = buffer.getvalue()
    item_id = uuid4()
    original_path = await store.write_original(item_id, "original.png", original)
    checksum = hashlib.sha256(original).hexdigest()
    photo = Photo(
        id=uuid4(),
        original_path=original_path.as_posix(),
        sha256=checksum if not wrong_checksum else "0" * 64,
    )
    now = datetime.now(UTC)
    item = Item(
        id=item_id,
        owner_id=42,
        status=ItemStatus.PROCESSING,
        photos=[photo],
        created_at=now,
        updated_at=now,
    )
    await db.create(item)
    return item, original


@pytest.fixture
def photo_stage(tmp_path):
    db = open_database(tmp_path / "app.sqlite3")
    store = build_artifact_store(tmp_path)
    return db, store, PhotoStageService(db, store, build_image_processor())


async def test_photo_stage_persists_preview_export_and_reuses_current_manifest(photo_stage):
    db, store, service = photo_stage
    item, original = await create_item(db, store)
    updated = await service.apply(item)
    assert updated.revision == 2
    assert await db.get(item.id) == updated
    photo = updated.photos[0]
    run = (await db.current_runs(item.id))[StageName.PHOTOS]
    manifest = PhotoManifest.model_validate_json(await store.read(run.output_path))
    assert manifest.photos[0].photo_id == photo.id
    assert photo.transform["options"]["brightness"] == 100
    assert photo.transform["preview_transform"]["options"]["size"] == 800
    assert await store.read(photo.original_path) == original
    for path, expected_size in [
        (photo.processed_path, 1600),
        (photo.transform["preview_path"], 800),
    ]:
        with Image.open(BytesIO(await store.read(path))) as exported:
            assert exported.size == (expected_size, expected_size)
            assert not exported.getexif()
    assert await service.apply(updated) == updated
    assert (await db.current_runs(item.id))[StageName.PHOTOS].id == run.id


async def test_changed_options_keep_prior_artifacts_and_cannot_attach_superseded_run(photo_stage):
    db, store, service = photo_stage
    item, _ = await create_item(db, store)
    neutral = await service.apply(item, options=ImageOptions(size=32))
    old_photo = neutral.photos[0]
    old_run = (await db.current_runs(item.id))[StageName.PHOTOS]
    old_bytes = await store.read(old_photo.processed_path)
    brighter = await service.apply(neutral, options=ImageOptions(size=32, brightness=103))
    assert brighter.revision == neutral.revision + 1
    assert brighter.photos[0].processed_path != old_photo.processed_path
    assert await store.read(old_photo.processed_path) == old_bytes
    assert await service.apply(brighter) == brighter
    with pytest.raises(StaleRevisionError):
        await service.apply(neutral)
    with pytest.raises(StaleRevisionError, match="no longer current"):
        await db.save_for_stage(
            brighter.model_copy(update={"revision": 4, "photos": neutral.photos}),
            expected_revision=3,
            run=old_run,
        )
    assert await db.get(item.id) == brighter


async def test_checksum_mismatch_leaves_original_and_item_untouched(photo_stage):
    db, store, service = photo_stage
    item, original = await create_item(db, store, wrong_checksum=True)
    with pytest.raises(PhotoStageError):
        await service.apply(item)
    assert await db.get(item.id) == item
    assert not await db.current_runs(item.id)
    assert await store.read(item.photos[0].original_path) == original
