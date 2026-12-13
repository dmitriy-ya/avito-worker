import pytest
from PIL import Image, ImageDraw

from avito_worker.adapters.images.catalog import preserve_reason
from avito_worker.adapters.images.finishing import Recipe, finish
from avito_worker.adapters.images.sam import patch, point
from avito_worker.adapters.images.studio import Studio


def test_rejects_wrong_weights_before_loading(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"not general")
    with pytest.raises(ValueError, match="General"):
        Studio(path, general_only=True)


def test_close_up_small_and_clipped_are_preserved():
    alpha = Image.new("L", (160, 160))
    assert preserve_reason(alpha) == "small_subject"
    ImageDraw.Draw(alpha).rectangle((0, 0, 100, 100), fill=255)
    assert preserve_reason(alpha) == "clipped"
    assert preserve_reason(Image.new("L", alpha.size, 255)) == "close_up"


@pytest.mark.parametrize(("color", "grey"), [(20, 160), (120, 160), (220, 76)])
def test_two_greys_and_shadow(color, grey):
    im = Image.new("RGB", (200, 200), (color,) * 3)
    alpha = Image.new("L", im.size)
    ImageDraw.Draw(alpha).rectangle((40, 40, 159, 159), fill=255)
    out, stats = finish(im, alpha, Recipe(light="original", size=400, two_greys=True))
    assert stats["grey"] == grey
    assert out.getpixel((0, 0)) == (grey,) * 3
    assert out.getpixel((200, 374))[0] < out.getpixel((200, 19))[0] < grey


def test_sam_edits_are_local_and_directional():
    assert point("+A1") == (4, 4)
    assert point("-T20") == (156, 156)
    for invalid in ("+U1", "-A0", "+A21", "keep", "B5"):
        with pytest.raises(ValueError):
            point(invalid)
    a = Image.new("L", (160, 160), 128)
    for add, value in [(True, 255), (False, 0)]:
        out = patch(a, Image.new("L", a.size, value), (80, 80), add)
        assert out.getpixel((80, 80)) == value and out.getpixel((0, 0)) == 128
        assert patch(a, Image.new("L", a.size, value), (80, 80), not add).getextrema() == (128, 128)


def test_off_center_subject_is_centered_and_detail_keeps_context():
    source = Image.new("RGB", (240, 160), "blue")
    mask = Image.new("L", source.size)
    ImageDraw.Draw(mask).rectangle((170, 15, 229, 144), fill=255)
    source.paste("red", (170, 15, 230, 145))
    result, _ = finish(source, mask, Recipe("original", 160))
    assert result.size == (1600, 1600)
    assert result.getpixel((800, 800)) == (255, 0, 0)
    assert result.getpixel((10, 800)) == (160, 160, 160)
    detail, _ = finish(source, mask, Recipe("original", 160), preserve=True)
    assert detail.getpixel((800, 800)) == (0, 0, 255)
