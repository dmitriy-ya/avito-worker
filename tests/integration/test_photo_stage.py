import hashlib
from datetime import UTC, datetime
from io import BytesIO
from uuid import uuid4

import pytest
from PIL import Image, ImageDraw

from avito_worker.adapters.images.pillow_processor import ImageOptions, build_image_processor
from avito_worker.adapters.images.service import PhotoStageError, PhotoStageService
from avito_worker.adapters.storage.files import build_artifact_store
from avito_worker.adapters.storage.sqlite import open_database
from avito_worker.application.stages.photos import PhotoManifest
from avito_worker.domain.batches import PreliminaryDraft
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import Item, ItemStatus, Photo, StageName


async def create_item(db, store, *, wrong_checksum=False):
    buffer = BytesIO()
    image = Image.new("RGB", (40, 20), (20, 90, 30))
    ImageDraw.Draw(image).rectangle((27, 4, 36, 16), fill=(120, 10, 10))
    image.save(buffer, "PNG")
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


async def test_photo_stage_persists_preview_export_and_reuses_current_manifest(
    photo_stage, monkeypatch,
):
    db, store, service = photo_stage
    item, original = await create_item(db, store)
    decode = service.processor._decode
    decoded = []

    def count_decodes(content):
        decoded.append(len(content))
        return decode(content)

    monkeypatch.setattr(service.processor, "_decode", count_decodes)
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
    assert decoded == [len(original)]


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


async def test_photo_reprocessing_keeps_preliminary_text_available(photo_stage):
    db, store, service = photo_stage
    item, _ = await create_item(db, store)
    initial = await service.apply(item, options=ImageOptions(size=32))
    with_text = initial.model_copy(update={
        "revision": initial.revision + 1, "status": ItemStatus.PRELIMINARY,
    })
    draft = PreliminaryDraft(
        item_id=with_text.id, item_revision=with_text.revision, title="Куртка",
        description="Размер — M", photo_ids=[photo.id for photo in with_text.photos],
    )
    await db.save_preliminary_item(with_text, draft, expected_revision=initial.revision)
    corrected = await service.apply(with_text, options=ImageOptions(size=32, brightness=103))
    assert corrected.revision == with_text.revision + 1
    assert await db.get_preliminary_draft(corrected) == draft.model_copy(
        update={"item_revision": corrected.revision},
    )
    assert await db.get_preliminary_draft(with_text) == draft


async def test_photo_action_cannot_claim_run_after_item_revision_changes(photo_stage, monkeypatch):
    db, store, service = photo_stage
    item, _ = await create_item(db, store)
    original_run = service.pipeline.run_stage
    newer = item.model_copy(update={"revision": item.revision + 1})

    async def change_before_claim(*args, **kwargs):
        await db.save(newer, expected_revision=item.revision)
        return await original_run(*args, **kwargs)

    monkeypatch.setattr(service.pipeline, "run_stage", change_before_claim)
    with pytest.raises(StaleRevisionError):
        await service.apply(item, options=ImageOptions(size=32))
    assert await db.get(item.id) == newer
    assert not await db.current_runs(item.id)


async def test_album_matches_brightness_and_contrast_and_keeps_background_fixed(photo_stage):
    db, store, service = photo_stage
    now = datetime.now(UTC)
    item_id = uuid4()
    photos = []
    independent_measurements = []
    settings = ImageOptions(
        size=200, framing="auto", auto_tone=True, subject_background=(48, 48, 48),
    )
    for index, (brightness, contrast) in enumerate(((77, 12), (104, 20), (137, 28))):
        source = Image.new("RGB", (240, 150), (232, 232, 232))
        draw = ImageDraw.Draw(source)
        for stripe, value in enumerate((brightness - contrast, brightness, brightness + contrast)):
            draw.rectangle((73 + stripe * 30, 34, 102 + stripe * 30, 120), fill=(value,) * 3)
        buffer = BytesIO()
        source.save(buffer, "JPEG")
        data = buffer.getvalue()
        original_path = await store.write_original(item_id, f"source-{index}.jpg", data)
        photos.append(Photo(
            id=uuid4(), original_path=str(original_path), sha256=hashlib.sha256(data).hexdigest(),
        ))
        solo = service.processor.process(data, settings)
        with Image.open(BytesIO(solo.jpeg)) as output:
            independent_measurements.append(
                (output.getpixel((100, 100))[0],
                 output.getpixel((140, 100))[0] - output.getpixel((60, 100))[0]),
            )

    item = Item(
        id=item_id, owner_id=42, status=ItemStatus.PROCESSING,
        photos=photos, created_at=now, updated_at=now,
    )
    await db.create(item)
    result = await service.apply(item, options=settings)
    references = [photo.transform["tone_reference"] for photo in result.photos]
    assert all(reference == references[0] for reference in references)
    assert references[0]["median"] == pytest.approx(104, abs=1)
    measurements = []
    for photo in result.photos:
        assert photo.transform["preview_transform"]["tone_reference"] == references[0]
        with Image.open(BytesIO(await store.read(photo.processed_path))) as output:
            assert output.getpixel((0, 0)) == (48, 48, 48)
            measurements.append(
                (output.getpixel((100, 100))[0],
                 output.getpixel((140, 100))[0] - output.getpixel((60, 100))[0]),
            )
    for component in (0, 1):
        solo_values = [value[component] for value in independent_measurements]
        matched_values = [value[component] for value in measurements]
        assert max(matched_values) - min(matched_values) < max(solo_values) - min(solo_values)

    only_dark_and_mid = await service.apply(
        result, tone_photo_ids=[photos[0].id, photos[1].id],
    )
    assert only_dark_and_mid.photos[0].transform["tone_reference"]["median"] < 100
    assert await service.apply(only_dark_and_mid) == only_dark_and_mid


@pytest.mark.parametrize("role", ["label", "defect"])
async def test_catalog_skips_segmentation_for_evidence(photo_stage, role):
    from avito_worker.adapters.images.catalog import Catalog

    class UnexpectedModel:
        def mask(self, image):
            pytest.fail("Evidence must bypass segmentation")

    db, store, _ = photo_stage
    processor = build_image_processor()
    service = PhotoStageService(
        db, store, processor, catalog=Catalog(processor, UnexpectedModel()),
    )
    item, original = await create_item(db, store)
    photo = item.photos[0].model_copy(update={"role": role})
    updated = item.model_copy(update={"photos": [photo], "revision": item.revision + 1})
    await db.save(updated, expected_revision=item.revision)
    result = await service.apply(updated)
    assert result.photos[0].transform["preserve_reason"] == role
    assert result.photos[0].transform["crop_box"] == [10, 0, 30, 20]
    assert result.photos[0].transform["grey"] is None
    assert await store.read(photo.original_path) == original


@pytest.mark.parametrize("version", ["general244-catalog-v1", "general244-catalog-v2"])
async def test_catalog_upgrade_reuses_manual_frame_but_rebuilds_export(
    photo_stage, monkeypatch, version,
):
    from avito_worker.adapters.images import service
    from avito_worker.adapters.images.catalog import Catalog

    class UnexpectedModel:
        def mask(self, image):
            pytest.fail("The saved keep override should bypass segmentation")

    db, store, _ = photo_stage
    processor = build_image_processor()
    catalog = Catalog(processor, UnexpectedModel())
    item, _ = await create_item(db, store)
    with monkeypatch.context() as patch:
        patch.setattr(service, "CATALOG_VERSION", version)
        old = PhotoStageService(db, store, processor, catalog=catalog)
        item = await old.apply(item, frame=(item.photos[0].id, "keep"))
    prior = (await db.current_runs(item.id))[StageName.PHOTOS]
    updated = await PhotoStageService(db, store, processor, catalog=catalog).apply(item)
    latest = (await db.current_runs(item.id))[StageName.PHOTOS]
    assert latest.id != prior.id
    assert latest.implementation_version == "general244-catalog-v3"
    assert updated.photos[0].transform["frame"] == "keep"
