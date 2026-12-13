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
