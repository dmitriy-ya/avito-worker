import importlib.util
from pathlib import Path

import pytest
from PIL import Image, ImageDraw


async def test_study_rejects_production_key_before_creating_session(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts/photo_study.py"
    spec = importlib.util.spec_from_file_location("study", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "dotenv_values", lambda: {"AW_PHOTOROOM_API_KEY": "live"})
    monkeypatch.setattr(module.aiohttp, "ClientSession", lambda **kw: pytest.fail("network"))
    with pytest.raises(SystemExit, match="Sandbox"):
        await module.sandbox(["studio"], 1)


def test_off_center_subject_is_centered_and_detail_keeps_context():
    pytest.importorskip("onnxruntime")
    from avito_worker.adapters.images.studio import compose

    source = Image.new("RGB", (240, 160), "blue")
    mask = Image.new("L", source.size)
    ImageDraw.Draw(mask).rectangle((170, 15, 229, 144), fill=255)
    source.paste("red", (170, 15, 230, 145))
    _, result = compose(source, mask)
    assert result.size == (1600, 1600)
    assert result.getpixel((800, 800)) == (255, 0, 0)
    assert result.getpixel((10, 800)) == (243, 243, 241)
    _, detail = compose(source, mask, detail=True)
    assert detail.getpixel((800, 800)) == (0, 0, 255)
