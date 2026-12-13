import pytest
from PIL import Image, ImageDraw

pytest.importorskip("numpy")
from avito_worker.adapters.images.finishing import Recipe, finish


@pytest.mark.parametrize(("color", "gray"), [(20, 222), (115, 192), (210, 76)])
def test_label_and_optical_margins(color, gray):
    im = Image.new("RGB", (120, 140), (color,) * 3)
    mask = Image.new("L", im.size)
    ImageDraw.Draw(mask).polygon([(5, 4), (118, 4), (5, 110)], fill=255)
    output, stats = finish(im, mask, Recipe("original", size=400))
    assert output.size == (400, 400)
    assert output.getpixel((0, 0)) == (gray,) * 3
    x, y, r, b = stats["box"]
    assert abs(max(r - x, b - y) - 348) <= 2
    assert min(x, y, 400 - r, 400 - b) >= 15


def test_catalog_preserves_color_ratios_and_source():
    im = Image.new("RGB", (48, 48), (70, 35, 14))
    a = Image.new("L", im.size, 255)
    result, stats = finish(im, a, Recipe("catalog", size=128))
    r, g, b = result.getpixel((64, 64))
    assert r > 70 and abs(r - 2 * g) <= 1 and abs(r - 5 * b) <= 3
    assert stats["white"] == [1, 1, 1]
    assert im.getpixel((0, 0)) == (70, 35, 14)


@pytest.mark.parametrize(
    ("size", "bounds"),
    [((40, 80), (0, 20, 40, 60)), ((81, 40), (20, 0, 60, 40)), ((40, 40), (0, 0, 40, 40))],
)
def test_preserve_center_crops_without_matte(size, bounds):
    im = Image.new("RGB", size, "blue")
    im.paste("red", bounds)
    a = Image.new("L", im.size, 0)
    with pytest.raises(ValueError, match="Empty"):
        finish(im, a)
    out, stats = finish(im, a, Recipe("original", 160, size=40), preserve=True)
    assert stats["box"] == [0, 0, 40, 40]
    assert stats["crop_box"] == list(bounds)
    assert stats["grey"] is None
    assert out.getextrema() == ((255, 255), (0, 0), (0, 0))


def test_dark_sleeve_does_not_get_dark_backdrop():
    im = Image.new("RGB", (80, 80), (180,) * 3)
    ImageDraw.Draw(im).rectangle((0, 0, 20, 20), fill=(15,) * 3)
    _, stats = finish(im, Image.new("L", im.size, 255), Recipe("original", size=128))
    assert stats["grey"] == 160


def test_catalog_light_can_be_applied_once_before_or_after_compositing():
    from avito_worker.adapters.images.finishing import apply_light

    recipe = Recipe("catalog", size=128)
    mask = Image.new("L", (128, 128))
    mask.paste(255, (40, 40, 88, 88))
    dark = Image.new("RGB", mask.size, (34, 20, 10))
    scene = Image.composite(dark, Image.new("RGB", mask.size, "white"), mask)
    before, _ = apply_light(dark, mask, recipe)
    masked, _ = apply_light(scene, mask, recipe)
    after, _ = apply_light(scene, Image.new("L", mask.size, 255), recipe)
    assert before.getpixel((64, 64)) == masked.getpixel((64, 64))
    assert before.getpixel((64, 64)) != after.getpixel((64, 64))
    assert scene.getpixel((64, 64)) == (34, 20, 10)
