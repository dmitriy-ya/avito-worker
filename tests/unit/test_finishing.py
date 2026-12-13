import pytest
from PIL import Image, ImageDraw

pytest.importorskip("numpy")
from avito_worker.adapters.images.finishing import (
    _background,
    _catalog_light,
    _composite,
    _paper,
    _relight,
    finish,
)


@pytest.mark.parametrize("color", [20, 115, 210])
def test_label_and_optical_margins(color):
    im = Image.new("RGB", (120, 140), (color,) * 3)
    mask = Image.new("L", im.size)
    ImageDraw.Draw(mask).polygon([(5, 4), (118, 4), (5, 110)], fill=255)
    output, stats = finish(im, mask, side=400)
    assert output.size == (400, 400)
    assert output.getpixel((0, 0)) == _paper(400).getpixel((0, 0))
    assert stats["grey"] == 78 and stats["background"] == "charcoal_paper_r"
    x, y, r, b = stats["box"]
    assert abs(max(r - x, b - y) - 348) <= 2
    assert min(x, y, 400 - r, 400 - b) >= 15


def test_catalog_preserves_color_ratios_and_source():
    im = Image.new("RGB", (48, 48), (70, 35, 14))
    a = Image.new("L", im.size, 255)
    result, stats = finish(im, a, side=128)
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
    out, stats = finish(im, a, side=40, preserve=True)
    assert stats["box"] == [0, 0, 40, 40]
    assert stats["crop_box"] == list(bounds)
    assert stats["grey"] is None
    assert out.getextrema() == ((255, 255), (0, 0), (0, 0))


def test_paper_gradient_grain_and_shadow_are_deterministic():
    paper = _paper(400)
    pixels = paper.tobytes()
    assert paper.getpixel((65, 65))[0] > paper.getpixel((380, 380))[0] + 35
    assert len(set(paper.getpixel((x, 65)) for x in range(60, 75))) > 1
    mask = Image.new("L", (400, 400))
    mask.paste(255, (100, 100, 300, 300))
    shaded = _background(mask)

    def drop(y):
        return paper.getpixel((200, y))[0] - shaded.getpixel((200, y))[0]

    assert drop(300) > drop(305) > drop(320) >= 0
    assert drop(300) > drop(99)
    assert paper.tobytes() == pixels
    _paper.cache_clear()
    assert _background(mask).tobytes() == shaded.tobytes()


def test_r_preserves_paper_and_uses_scene_light_only_on_clothing():
    mask = Image.new("L", (128, 128))
    mask.paste(255, (40, 40, 88, 88))
    cloth = Image.new("RGB", mask.size, (34, 20, 10))
    background = _background(mask)
    scene = Image.composite(cloth, background, mask)
    corrected, _ = _catalog_light(scene, local=True)
    result, _ = _composite(cloth, mask)
    assert result.getpixel((64, 64)) == corrected.getpixel((64, 64))
    assert result.getpixel((64, 64)) != cloth.getpixel((64, 64))
    for point in [(0, 0), (64, 88), (127, 127)]:
        assert result.getpixel(point) == background.getpixel(point)
        assert result.getpixel(point) != corrected.getpixel(point)


def test_relight_does_not_double_blend_partial_alpha():
    mask = Image.new("L", (3, 1))
    mask.putdata([0, 128, 255])
    cloth = Image.new("RGB", mask.size, (100, 50, 20))
    background = Image.new("RGB", mask.size, (20, 20, 20))
    scene = Image.composite(cloth, background, mask)
    corrected = scene.point(lambda value: value * 2)
    result = Image.composite(_relight(cloth, scene, corrected, mask), background, mask)
    assert result.getpixel((0, 0)) == background.getpixel((0, 0))
    assert result.getpixel((2, 0)) == corrected.getpixel((2, 0))
    assert result.getpixel((1, 0)) == (110, 60, 30)
