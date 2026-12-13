from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import paper_study

    return paper_study


def test_relight_does_not_double_blend_partial_alpha(study):
    mask = Image.new("L", (3, 1))
    mask.putdata([0, 128, 255])
    cloth = Image.new("RGB", mask.size, (100, 50, 20))
    background = Image.new("RGB", mask.size, (20, 20, 20))
    scene = Image.composite(cloth, background, mask)
    corrected = scene.point(lambda value: value * 2)
    result = Image.composite(study.relight(cloth, scene, corrected, mask), background, mask)
    assert result.getpixel((0, 0)) == background.getpixel((0, 0))
    assert result.getpixel((2, 0)) == corrected.getpixel((2, 0))
    assert result.getpixel((1, 0)) == (110, 60, 30)


def test_adaptive_background_limits_and_direction(study):
    assert [study.adaptive_shift(v) for v in [0, 120, 255]] == [44, 0, -16]


def test_compensation_approaches_original_background_after_catalog(study):
    size = (256, 256)
    mask = Image.new("L", size)
    mask.paste(255, (64, 64, 192, 192))
    paper = Image.new("RGB", size, (78, 78, 78))
    white = Image.new("RGB", size, "white")
    raw = Image.new("RGB", size, (140, 80, 60))
    shift = study.compensate(raw, mask, paper, white)

    def difference(change):
        scene = Image.composite(raw, study.adjust_paper(paper, white, change), mask)
        corrected, _ = study.apply_light(
            scene, Image.new("L", size, 255), study.Recipe("catalog", size=256)
        )
        return abs(corrected.getpixel((0, 0))[0] - 78)

    assert -36 <= shift < 0
    assert difference(shift) < difference(0)
