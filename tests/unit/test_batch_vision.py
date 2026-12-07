"""Check the real SDK's request encoding without calling the provider."""

import json
from io import BytesIO
from uuid import uuid4

import httpx
import pytest
from openai import AsyncOpenAI
from PIL import Image

from avito_worker.adapters.ai.openai_client import OpenAIRecognizer
from avito_worker.adapters.images.pillow_processor import build_image_processor
from avito_worker.domain.models import Photo
from avito_worker.domain.recognition import RecognitionError


async def test_openai_adapter_groups_numbered_images_and_reads_size():
    stream = BytesIO()
    Image.new("RGB", (8, 6), "#274567").save(stream, "PNG")
    photos = [Photo(id=uuid4(), original_path=f"{n}.png", sha256=str(n)) for n in range(2)]
    requests = []

    class FakeOriginals:
        async def read(self, path):
            assert path in {"0.png", "1.png"}
            return stream.getvalue()

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        name = body["text"]["format"]["name"]
        if name == "photo_groups":
            result = {"groups": [[1]], "unassigned": [2]}
        else:
            result = {"observations": [{
                "field": "size", "value": "44/46", "photo_id": str(photos[0].id),
                "source": "readable_label",
            }]}
        return httpx.Response(200, json={
            "status": "completed", "output": [{
                "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": json.dumps(result), "annotations": []}],
            }],
        })

    async with AsyncOpenAI(
        api_key="synthetic", base_url="https://test.invalid",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        vision = OpenAIRecognizer(
            client, model="fake", originals=FakeOriginals(), attempts=1,
            processor=build_image_processor(),
        )
        proposal = await vision.group(photos)
        assert proposal.groups == [[1]] and proposal.unassigned == [2]
        recognition = await vision.recognize(photos[:1])
        assert recognition.observations[0].value == "44/46"
        with pytest.raises(RecognitionError, match="invalid_evidence"):
            await vision.recognize(photos[1:])

    assert all(body["store"] is False for body in requests)
    grouped_input = requests[0]["input"][0]["content"]
    assert grouped_input[0]["text"] == "Photo number: 1"
    assert grouped_input[2]["text"] == "Photo number: 2"
    assert grouped_input[1]["image_url"].startswith("data:image/jpeg;base64,")
    assert str(photos[0].id) in requests[1]["input"][0]["content"][0]["text"]
