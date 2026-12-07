"""Contract checks against a simulated HTTP transport. No credentials or credits required."""

import json
from base64 import b64decode
from datetime import UTC, datetime
from decimal import Decimal
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import httpx
import pytest
from openai import AsyncOpenAI
from PIL import Image

from avito_worker.adapters.ai.openrouter_client import BASE_URL, OpenRouterVision
from avito_worker.adapters.images.pillow_processor import build_image_processor
from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import open_database
from avito_worker.application.api_usage import UsageMeter, usage_item
from avito_worker.config import Settings
from avito_worker.diagnostics import check_openrouter
from avito_worker.domain.models import Item, Photo
from avito_worker.domain.recognition import RecognitionError


async def test_openrouter_request_shapes_exclusions_copy_and_no_paid_retry(tmp_path):
    store = FileArtifactStore(tmp_path)
    source = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "synthetic-private-exif"
    Image.new("RGB", (20, 30), "navy").save(source, "JPEG", exif=exif)
    path = await store.write_original(uuid4(), "synthetic.jpg", source.getvalue())
    photos = [Photo(id=uuid4(), original_path=str(path), sha256=str(n)) for n in range(2)]
    requests = []
    now = datetime.now(UTC)
    item = Item(id=uuid4(), owner_id=1, created_at=now, updated_at=now)
    database = open_database(tmp_path / "ledger.sqlite3")
    await database.create(item)

    def respond(request):
        assert request.url == BASE_URL + "/chat/completions"
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 3:
            return httpx.Response(402, json={"error": {"message": "synthetic empty balance"}})
        if body["response_format"]["json_schema"]["name"] == "photo_groups":
            result = {"groups": [[1]], "unassigned": [], "excluded": [2]}
        else:
            result = {
                "observations": [], "main": "Текст описания.", "keywords": ["куртка"],
                "excluded_photo_ids": [str(photos[1].id)],
            }
        return httpx.Response(200, json={
            "id": "test", "model": body["model"], "object": "chat.completion", "created": 0,
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30,
                      "cost": 0.0000033},
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(result)}}],
        })

    async with AsyncOpenAI(
        api_key="synthetic", base_url=BASE_URL, max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        vision = OpenRouterVision(
            client, model="google/gemini-3.1-flash-lite", originals=store, max_photos=30,
            processor=build_image_processor(), meter=UsageMeter(database.record_api_usage),
        )
        with usage_item(item.id):
            proposal = await vision.group(photos)
            assert proposal.excluded_numbers == [2]
            listing = await vision.recognize(photos)
            assert listing.main == "Текст описания."
            assert listing.keywords == ["куртка"]
            assert listing.excluded_photo_ids == [str(photos[1].id)]
            with pytest.raises(RecognitionError, match="insufficient_credits"):
                await vision.recognize(photos)

    assert len(requests) == 3
    with database.transaction(write=False) as con:
        rows = list(con.execute("SELECT * FROM api_usage ORDER BY started_at"))
    assert [row["status"] for row in rows] == ["succeeded", "succeeded", "failed"]
    assert all(row["item_id"] == str(item.id) for row in rows)
    assert rows[-1]["cost"] is None
    assert rows[0]["input_tokens"] == 20
    assert rows[0]["output_tokens"] == 10
    assert rows[0]["cost_kind"] == "actual"
    assert Decimal(rows[0]["cost"]) == Decimal("0.0000033")
    for request in requests:
        assert request["provider"] == {"require_parameters": True, "allow_fallbacks": False}
        assert request["messages"][0]["role"] == "system"
        image = request["messages"][1]["content"][1]["image_url"]["url"]
        assert image.startswith("data:image/jpeg;base64,")
        with Image.open(BytesIO(b64decode(image.split(",", 1)[1]))) as sent:
            assert sent.size == (30, 20)
            assert not sent.getexif()


async def test_openrouter_readiness_uses_only_key_metadata(monkeypatch):
    metadata = Mock(status=200, json=AsyncMock(return_value={
        "data": {"label": "some-secret", "limit_remaining": 0},
    }))
    response = MagicMock()
    response.__aenter__.return_value = metadata
    client = Mock(get=Mock(return_value=response))
    context = MagicMock()
    context.__aenter__.return_value = client
    monkeypatch.setattr("aiohttp.ClientSession", Mock(return_value=context))
    assert await check_openrouter(Settings(_env_file=None, openrouter_api_key="test-key")) == {
        "status": "ok", "key_valid": True, "model": "google/gemini-3.1-flash-lite",
    }
    assert client.get.call_args.args == (BASE_URL + "/key",)
    assert client.get.call_args.kwargs["allow_redirects"] is False
