import hashlib
from datetime import UTC, datetime
from io import BytesIO
from uuid import uuid4

import pytest
from PIL import Image, ImageDraw

from avito_worker.adapters.images.photoroom import SegmentationUnavailable
from avito_worker.adapters.images.pillow_processor import ImageOptions, build_image_processor
from avito_worker.adapters.images.service import PhotoStageService
from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import open_database
from avito_worker.domain.models import Item, ItemStatus, Photo

_SIZE = (160, 120)
_SUBJECT = (44, 22, 115, 97)


def encode(image, fmt="PNG", **kwargs):
    output = BytesIO()
    image.save(output, fmt, **kwargs)
    return output.getvalue()


def sample(*, difficult=True, garment=(32, 32, 32)):
    image = Image.new("RGB", _SIZE, "#c8aa77")
    draw = ImageDraw.Draw(image)
    if difficult:
        draw.rectangle((0, 60, 79, 119), fill="#539dc1")
        draw.rectangle((80, 60, 159, 119), fill="#a534aa")
        draw.rectangle((80, 0, 159, 59), fill="#927f99")
    draw.rectangle(_SUBJECT, fill=garment)
    draw.rectangle((72, 64, 82, 72), fill="#a82a2a")  # Visible defect.
    return image


class FakeCloud:
    version = "fake-mask-v1"

    def __init__(self, *, failure=None):
        self.sent = []
        self.failure = failure

    async def segment(self, jpeg):
        with Image.open(BytesIO(jpeg)) as image:
            assert image.size == _SIZE
            assert not image.getexif()
        self.sent.append(jpeg)
        if self.failure == "unavailable":
            raise SegmentationUnavailable("synthetic outage")
        if self.failure == "invalid":
            return encode(Image.new("L", _SIZE, 255))
        mask = Image.new("L", _SIZE)
        ImageDraw.Draw(mask).rectangle(_SUBJECT, fill=255)
        return encode(mask)


async def create_item(tmp_path, originals, segmenter):
    db = open_database(tmp_path / "app.sqlite3")
    store = FileArtifactStore(tmp_path)
    service = PhotoStageService(db, store, build_image_processor(), segmenter=segmenter)
    item_id = uuid4()
    photos = []
    for index, data in enumerate(originals):
        path = await store.write_original(item_id, f"source-{index}.jpg", data)
        photos.append(Photo(
            id=uuid4(), original_path=str(path), sha256=hashlib.sha256(data).hexdigest(),
        ))
    now = datetime.now(UTC)
    item = Item(
        id=item_id, owner_id=42, status=ItemStatus.PROCESSING,
        photos=photos, created_at=now, updated_at=now,
    )
    await db.create(item)
    return store, service, item


async def test_cloud_only_handles_difficult_photos_and_cache_reuses_mask(tmp_path):
    exif = Image.Exif()
    exif[270] = "synthetic metadata"
    originals = [encode(sample(difficult=difficult), "JPEG", exif=exif)
                 for difficult in (False, True)]
    cloud = FakeCloud()
    store, service, item = await create_item(tmp_path, originals, cloud)
    processed = await service.apply(item)

    assert len(cloud.sent) == 1
    assert [photo.transform["mask_source"] for photo in processed.photos] == ["local", "photoroom"]
    colors = [photo.transform["background_color"] for photo in processed.photos]
    assert colors[0] == colors[1] and colors[0][0] > 48
    for photo, original in zip(processed.photos, originals, strict=True):
        assert await store.read(photo.original_path) == original
        with Image.open(BytesIO(await store.read(photo.processed_path))) as output:
            assert output.size == (1600, 1600)
            assert output.getpixel((0, 0)) == tuple(colors[0])
            assert output.getpixel((750, 980))[0] > output.getpixel((750, 980))[1] + 30
    assert await service.apply(processed, force=True) == processed
    assert len(cloud.sent) == 1


@pytest.mark.parametrize("failure", ["unavailable", "invalid"])
async def test_missing_or_unusable_cloud_mask_preserves_original_background(tmp_path, failure):
    cloud = FakeCloud(failure=failure)
    source = encode(sample(), "JPEG")
    store, service, item = await create_item(tmp_path, [source], cloud)
    updated = await service.apply(item)
    photo = updated.photos[0]
    assert not photo.transform["background_replaced"]
    assert photo.transform["mask_source"] is None
    assert await store.read(photo.original_path) == source
    assert await service.apply(updated) == updated
    assert len(cloud.sent) == 1


def test_background_adapts_and_edge_feathers_inward():
    mask = Image.new("L", _SIZE)
    ImageDraw.Draw(mask).rectangle(_SUBJECT, fill=255)
    options = ImageOptions(
        framing="auto", subject_background=(48, 48, 48), adaptive_background=True,
    )
    processor = build_image_processor()
    result = []
    for value in (28, 211):
        original = encode(sample(garment=(value,) * 3))
        output, _ = processor.process_with_preview(
            original, options, 800, cloud_mask=encode(mask),
        )
        with Image.open(BytesIO(output.jpeg)) as pixels:
            bg = pixels.getpixel((0, 0))[0]
            assert pixels.getpixel((800, 550))[0] == pytest.approx(value, abs=2)
            along_edge = [pixels.getpixel((x, 600))[0] for x in range(1600)]
            lo, hi = sorted((value, bg))
            assert any(lo + 4 < pixel < hi - 4 for pixel in along_edge[20:250])
            result.append(bg)
    assert result[0] > 48 > result[1]


def test_rgb_grayscale_mask_is_accepted_but_a_color_image_is_not():
    mask = Image.new("L", _SIZE)
    ImageDraw.Draw(mask).rectangle(_SUBJECT, fill=255)
    processor = build_image_processor()
    decoded = processor.read_cloud_mask(encode(mask.convert("RGB")), _SIZE)
    assert decoded is not None
    with decoded:
        assert decoded.tobytes() == mask.tobytes()
    assert processor.read_cloud_mask(encode(sample()), _SIZE) is None
