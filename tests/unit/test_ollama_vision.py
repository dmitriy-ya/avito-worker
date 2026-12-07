"""Test provider routing and local vision response validation."""

from contextlib import AsyncExitStack
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import aiohttp
import pytest
from PIL import Image

from avito_worker.adapters.ai.ollama_client import OllamaRecognizer
from avito_worker.adapters.ai.openai_client import OpenAIRecognizer
from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.telegram.runtime import build_vision
from avito_worker.config import LocalInferenceUnavailableError, Settings
from avito_worker.domain.models import Photo
from avito_worker.domain.recognition import RecognitionError


async def test_local_and_paid_provider_choices_are_independent(tmp_path, monkeypatch):
    monkeypatch.setattr("avito_worker.config._IS_MACOS", False)
    store = FileArtifactStore(tmp_path)
    async with AsyncExitStack() as stack:
        assert await build_vision(Settings(_env_file=None, ai_mode="stub"), store, stack) is None
        local = await build_vision(Settings(_env_file=None, ai_mode="ollama"), store, stack)
        assert isinstance(local, OllamaRecognizer)
        assert local.model == "gemma4:latest"
        for mode in ("openai", "live"):
            with pytest.raises(ValueError, match="AW_OPENAI_API_KEY"):
                await build_vision(Settings(_env_file=None, ai_mode=mode), store, stack)
            settings = Settings(
                _env_file=None, ai_mode=mode, openai_api_key="test-key", openai_model=local.model,
            )
            paid = await build_vision(settings, store, stack)
            assert isinstance(paid, OpenAIRecognizer)
            assert paid.attempts == 1
            assert local.version != paid.version
            assert local.grouping_version != paid.grouping_version
        session = local.client
    assert session.closed


async def test_ollama_validates_local_grouping_and_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr("avito_worker.config._IS_MACOS", False)
    store = FileArtifactStore(tmp_path)
    async with AsyncExitStack() as stack:
        vision = await build_vision(Settings(_env_file=None, ai_mode="ollama"), store, stack)
        stream = BytesIO()
        Image.new("RGB", (10, 12), "blue").save(stream, "PNG")
        path = await store.write_original(uuid4(), "synthetic.png", stream.getvalue())
        photo = Photo(id=uuid4(), original_path=str(path), sha256="synthetic")
        response = Mock(status=200, json=AsyncMock())
        exchange = MagicMock()
        exchange.__aenter__.return_value = response
        client = Mock(post=Mock(return_value=exchange))
        vision.client = client

        response.json.return_value = {
            "done": True, "message": {"content": '{"assignments":[1]}'},
        }
        assert (await vision.group([photo])).groups == [[1]]
        request = client.post.call_args
        assert request.args == ("http://127.0.0.1:11434/api/chat",)
        assert request.kwargs["allow_redirects"] is False
        payload = request.kwargs["json"]
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][1]["images"][0].startswith("/9j/")
        assert payload["format"]["additionalProperties"] is False

        response.json.return_value["message"]["content"] = '{"assignments":[2]}'
        with pytest.raises(RecognitionError, match="invalid_evidence"):
            await vision.group([photo])
        response.json.return_value["message"]["content"] = (
            '{"observations":[{"field":"size","value":"M","source":"readable_label",'
            '"photo_number":2}]}'
        )
        with pytest.raises(RecognitionError, match="invalid_evidence"):
            await vision.recognize([photo])
        response.json.return_value["message"]["content"] = (
            '{"observations":[{"field":"size","value":"M","source":"readable_label",'
            '"photo_number":1}]}'
        )
        observation, = (await vision.recognize([photo])).observations
        assert observation.photo_id == str(photo.id)

        unknown = '{"observations":[]}'
        response.json.return_value = {"done": False, "message": {"content": unknown}}
        with pytest.raises(RecognitionError, match="incomplete_model_response"):
            await vision.recognize([photo])
        exchange.__aenter__.side_effect = aiohttp.ClientConnectionError("synthetic disconnect")
        before = client.post.call_count
        with pytest.raises(RecognitionError, match="provider_timeout_or_connection"):
            await vision.recognize([photo])
        assert client.post.call_count == before + 1


async def test_macos_rejects_ollama_before_opening_a_session(tmp_path, monkeypatch):
    monkeypatch.setattr("avito_worker.config._IS_MACOS", True)
    session = Mock(side_effect=AssertionError("Ollama transport must not be constructed"))
    monkeypatch.setattr("avito_worker.adapters.telegram.runtime.ClientSession", session)
    settings = Settings(_env_file=None, ai_mode="ollama")
    async with AsyncExitStack() as stack:
        with pytest.raises(LocalInferenceUnavailableError, match="macOS"):
            await build_vision(settings, FileArtifactStore(tmp_path), stack)
    session.assert_not_called()
