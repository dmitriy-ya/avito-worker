import json
from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from avito_worker.adapters.images.pillow_processor import (
    ImageOptions,
    InvalidImageError,
    build_image_processor,
)


def encoded(image, image_format="PNG", **options):
    output = BytesIO()
    image.save(output, image_format, **options)
    return output.getvalue()


def exported(result):
    return Image.open(BytesIO(result.jpeg))


@pytest.mark.parametrize(
    ("source_size", "offset", "edge_pixel", "padding_pixel"),
    [((40, 20), (0, 20), (0, 20), (0, 0)), ((20, 40), (20, 0), (20, 0), (0, 0))],
)
def test_square_padding_preserves_edge_subject(source_size, offset, edge_pixel, padding_pixel):
    source = Image.new("RGB", source_size, (30, 60, 90))
    ImageDraw.Draw(source).rectangle((0, 0, 8, 8), fill=(200, 30, 30))
    result = build_image_processor().process(encoded(source), ImageOptions(size=80))

    with exported(result) as image:
        assert image.size == (80, 80)
        assert image.getpixel(edge_pixel) == pytest.approx((200, 30, 30), abs=4)
        assert image.getpixel(padding_pixel) == (255, 255, 255)
    assert result.transform.offset == offset
    assert result.transform.options.crop is None


def test_jpeg_rotates_before_cropping_and_strips_exif():
    source = Image.new("RGB", (40, 20), (20, 30, 200))
    ImageDraw.Draw(source).rectangle((0, 0, 19, 19), fill=(200, 30, 20))
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "synthetic private data"
    original = encoded(source, "JPEG", exif=exif)
    processor = build_image_processor()
    result = processor.process(original, ImageOptions(size=20, crop=(0, 0, 20, 20)))

    assert result.transform.source.size == (40, 20)
    assert result.transform.source.oriented_size == (20, 40)
    assert result.transform.source.exif_orientation == 6
    with exported(result) as image:
        assert len(image.getexif()) == 0
        assert image.getpixel((10, 10)) == pytest.approx((200, 30, 20), abs=4)
    with Image.open(BytesIO(original)) as image:
        assert image.getexif()[270] == "synthetic private data"


def test_alpha_composites_on_padding_and_saved_options_replay():
    source = Image.new("RGBA", (20, 20), (200, 0, 0, 128))
    original = encoded(source, "WEBP", lossless=True)
    processor = build_image_processor()
    result = processor.process(original, ImageOptions(size=10, padding=(0, 100, 200)))
    options = ImageOptions.from_dict(json.loads(json.dumps(result.transform.to_dict()))["options"])

    with exported(result) as image:
        assert image.mode == "RGB"
        assert image.getpixel((5, 5)) == pytest.approx((100, 50, 100), abs=3)
    assert processor.process(original, options) == result


def test_bounded_correction_is_optional():
    original = encoded(Image.new("RGB", (5, 5), (100, 100, 100)))
    processor = build_image_processor()
    plain = processor.process(original, ImageOptions(size=5))
    corrected = processor.process(original, ImageOptions(size=5, brightness=105))
    with exported(plain) as plain_image, exported(corrected) as corrected_image:
        assert plain_image.getpixel((2, 2)) == (100, 100, 100)
        assert corrected_image.getpixel((2, 2)) == pytest.approx((105, 105, 105), abs=1)
    with pytest.raises(ValueError):
        ImageOptions(contrast=115)


@pytest.mark.parametrize("crop", [(-1, 0, 3, 5), (0, 4, 3, 6), (0, 3, 3, 3)])
def test_invalid_crop_is_rejected(crop):
    original = encoded(Image.new("RGB", (5, 5)))
    with pytest.raises(ValueError, match="Координаты"):
        build_image_processor().process(original, ImageOptions(crop=crop))


def test_inspection_rejects_bad_formats_corruption_and_size_limits():
    image = Image.new("RGB", (10, 10))
    png = encoded(image)
    for invalid in (b"broken", png[:-12], encoded(image, "GIF")):
        with pytest.raises(InvalidImageError):
            build_image_processor().inspect(invalid)
    with pytest.raises(InvalidImageError, match="размера"):
        build_image_processor(max_file_bytes=len(png) - 1).inspect(png)
    with pytest.raises(InvalidImageError, match="пикселей"):
        build_image_processor(max_pixels=99).inspect(png)
    assert build_image_processor(max_pixels=100).inspect(png).size == (10, 10)


def test_inspection_rejects_animated_png():
    frame = Image.new("RGB", (10, 10))
    animated = encoded(frame, save_all=True, append_images=[Image.new("RGB", (10, 10), "red")])
    with pytest.raises(InvalidImageError, match="Многокадровые"):
        build_image_processor().inspect(animated)


def test_decoder_decompression_bomb_error_is_translated(monkeypatch):
    original = encoded(Image.new("RGB", (10, 10)))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 40)
    with pytest.raises(InvalidImageError, match="пикселей"):
        build_image_processor().inspect(original)


def test_very_narrow_source_retains_at_least_one_pixel():
    original = encoded(Image.new("RGB", (1, 200), (30, 60, 90)))
    result = build_image_processor().process(original, ImageOptions(size=5))
    assert result.transform.content_size == (1, 5)
    with exported(result) as image:
        assert image.getpixel((2, 2)) == pytest.approx((30, 60, 90), abs=4)
