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


@pytest.mark.parametrize("portrait", [False, True])
def test_auto_crop_follows_off_center_subject_and_keeps_defect(portrait):
    background = (183, 166, 152)
    defect = (210, 40, 40)
    source = Image.new("RGB", (240, 120), background)
    draw = ImageDraw.Draw(source)
    draw.rectangle((166, 21, 239, 93), fill=(37, 68, 96))
    draw.rectangle((229, 70, 235, 76), fill=defect)
    if portrait:
        source = source.transpose(Image.Transpose.TRANSPOSE)
    result = build_image_processor().process(
        encoded(source), ImageOptions(size=120, framing="auto"),
    )
    assert result.transform.crop_box == ((0, 120, 120, 240) if portrait else (120, 0, 240, 120))
    assert result.transform.offset == (0, 0)
    with exported(result) as image:
        assert image.size == (120, 120)
        assert image.getpixel((73, 112) if portrait else (112, 73)) == pytest.approx(defect, abs=5)
        assert image.getpixel((0, 0)) == pytest.approx(background, abs=4)


@pytest.mark.parametrize("scenario", ["long_item", "clutter", "small_mark"])
def test_auto_crops_even_with_clutter_or_long_subject(scenario):
    source = Image.new("RGB", (240, 120), (176, 163, 152))
    draw = ImageDraw.Draw(source)
    if scenario == "long_item":
        draw.rectangle((24, 25, 218, 91), fill=(40, 70, 90))
    elif scenario == "clutter":
        draw.rectangle((120, 0, 239, 59), fill=(180, 90, 38))
        draw.rectangle((0, 60, 119, 119), fill=(80, 90, 38))
        draw.rectangle((120, 60, 239, 119), fill=(80, 90, 138))
    else:
        draw.rectangle((170, 45, 181, 56), fill=(120, 40, 50))
    result = build_image_processor().process(
        encoded(source), ImageOptions(size=120, framing="auto"),
    )
    expected_offset = 61 if scenario == "long_item" else 60
    assert result.transform.crop_box == (expected_offset, 0, expected_offset + 120, 120)
    assert result.transform.offset == (0, 0)
    with exported(result) as image:
        assert image.size == (120, 120)
        assert image.getpixel((0, 0)) == pytest.approx((176, 163, 152), abs=4)


def test_auto_crop_uses_oriented_coordinates():
    upright = Image.new("RGB", (120, 240), "#a3afb4")
    ImageDraw.Draw(upright).rectangle((35, 155, 95, 217), fill="#1e3e55")
    rotated = upright.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[274] = 6
    result = build_image_processor().process(
        encoded(rotated, "JPEG", exif=exif), ImageOptions(size=120, framing="auto"),
    )
    assert result.transform.source.oriented_size == upright.size
    left, top, right, bottom = result.transform.crop_box
    assert (left, right) == (0, 120)
    assert top < 155 < 217 < bottom
    with exported(result) as image:
        assert image.size == (120, 120)
        assert not image.getexif()


@pytest.mark.parametrize(("base", "direction"), [(76, 1), (216, -1)])
def test_auto_crop_exports_visible_bounded_tone_correction(base, direction):
    source = Image.new("RGB", (160, 100), (base, base, base))
    ImageDraw.Draw(source).rectangle((42, 27, 105, 78), fill=(base - 25,) * 3)
    original = encoded(source)
    processor = build_image_processor()
    plain = processor.process(original, ImageOptions(size=100, framing="auto"))
    corrected = processor.process(original, ImageOptions(size=100, framing="auto", auto_tone=True))
    assert plain.transform.crop_box == corrected.transform.crop_box
    assert (corrected.transform.applied_brightness - 100) * direction > 0
    assert 102 <= corrected.transform.applied_contrast <= 108
    with exported(plain) as first, exported(corrected) as second:
        assert (second.getpixel((20, 10))[0] - first.getpixel((20, 10))[0]) * direction >= 4


def test_heic_limits_and_corrupt_input():
    raw = encoded(Image.new("RGB", (96, 128), "red"), "HEIF")
    with pytest.raises(InvalidImageError, match="пикселей"):
        build_image_processor(max_pixels=96 * 128 - 1).inspect(raw)
    with pytest.raises(InvalidImageError):
        build_image_processor().inspect(raw[:48])
    with pytest.raises(InvalidImageError, match="Многокадровые"):
        build_image_processor().inspect(encoded(
            Image.new("RGB", (96, 128)), "HEIF", save_all=True,
            append_images=[Image.new("RGB", (96, 128), "blue")],
        ))
