"""Contract checks for the background provider, with no external requests."""

from unittest.mock import MagicMock, Mock

import pytest

from avito_worker.adapters.images.photoroom import (
    Photoroom,
    SegmentationUnavailable,
    build_segmentation,
)
from avito_worker.config import Settings


async def chunks(_):
    yield b"synthetic"
    yield b"-mask"


@pytest.mark.parametrize(
    ("status", "uncertainty", "accepted"),
    [(200, "0.29", True), (200, None, True), (200, "0.60", False),
     (200, "-1", False), (402, "0.1", False)],
)
async def test_photoroom_mask_protocol(monkeypatch, status, uncertainty, accepted):
    headers = {} if uncertainty is None else {"x-uncertainty-score": uncertainty}
    response = Mock(
        status=status, content_type="image/png", headers=headers,
        content=Mock(iter_chunked=chunks),
    )
    exchange = MagicMock()
    exchange.__aenter__.return_value = response
    client = Mock(post=Mock(return_value=exchange))
    context = MagicMock()
    context.__aenter__.return_value = client
    monkeypatch.setattr("aiohttp.ClientSession", Mock(return_value=context))
    form = Mock()
    monkeypatch.setattr("aiohttp.FormData", Mock(return_value=form))
    provider = Photoroom("synthetic-key")

    if accepted:
        assert await provider.segment(b"photo") == b"synthetic-mask"
    else:
        with pytest.raises(SegmentationUnavailable):
            await provider.segment(b"photo")

    assert client.post.call_count == 1
    assert client.post.call_args.args == ("https://sdk.photoroom.com/v1/segment",)
    assert client.post.call_args.kwargs["allow_redirects"] is False
    assert form.add_field.call_args_list[1].args == ("channels", "alpha")


def test_photoroom_is_explicit_and_sandbox_cache_is_separate():
    assert build_segmentation(Settings(_env_file=None, photoroom_api_key="test-key")) is None
    with pytest.raises(ValueError, match="AW_PHOTOROOM_API_KEY"):
        build_segmentation(Settings(_env_file=None, background_mode="photoroom"))
    sandbox = build_segmentation(Settings(
        _env_file=None, background_mode="photoroom", photoroom_api_key="sandbox_test-key",
    ))
    assert sandbox.version != Photoroom("test-key").version
