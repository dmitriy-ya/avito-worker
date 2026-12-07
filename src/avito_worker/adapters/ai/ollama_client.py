"""Local Ollama vision with the same validated results as the OpenAI adapter."""

import asyncio
from base64 import b64encode
from collections.abc import Callable

import aiohttp
from pydantic import BaseModel, ConfigDict, ValidationError

from avito_worker.adapters.ai.vision_inputs import (
    GROUPING_INSTRUCTIONS,
    GROUPING_VERSION,
    INSTRUCTIONS,
    PROMPT_VERSION,
    VisionImages,
)
from avito_worker.domain.batches import GroupingProposal
from avito_worker.domain.models import Photo
from avito_worker.domain.recognition import (
    FactField,
    ObservationSource,
    PhotoObservation,
    RecognitionError,
    RecognitionResult,
)

_CHAT_URL = "http://127.0.0.1:11434/api/chat"
_UNKNOWN_VALUES = {"n/a", "unknown", "неизвестно", "не указан", "не указано"}


class IndexedObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    field: FactField
    value: str
    photo_number: int
    source: ObservationSource


class IndexedObservations(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observations: list[IndexedObservation]


class GroupAssignments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    assignments: list[int]


class OllamaRecognizer:
    def __init__(self, client: aiohttp.ClientSession, *, model: str, images: VisionImages) -> None:
        self.client = client
        self.model = model
        self.images = images
        self.version = f"ollama:{PROMPT_VERSION}-indexed:{model}"
        self.grouping_version = f"ollama:{GROUPING_VERSION}-indexed:{model}"
        self.slot = asyncio.Lock()

    async def recognize(self, photos: list[Photo]) -> RecognitionResult:
        def validate(result: IndexedObservations) -> None:
            if any(not 1 <= entry.photo_number <= len(photos) for entry in result.observations):
                raise ValueError("Observation refers to a photo outside the request")

        instructions = INSTRUCTIONS.replace("photo ID", "1-based photo number") + (
            " Return only the value of the size, without 'SIZE' or 'Размер'."
            " Omit fields you cannot read, including 'N/A'."
            " Describe visible defects when present. Omit defects if none are visible."
        )
        result = await self._request(
            photos, instructions, f"The attached photos are numbered 1 to {len(photos)}.",
            IndexedObservations, validate,
        )
        try:
            return RecognitionResult(observations=[
                PhotoObservation(
                    field=entry.field, value=entry.value, source=entry.source,
                    photo_id=str(photos[entry.photo_number - 1].id),
                )
                for entry in result.observations
                if entry.value.strip().casefold() not in _UNKNOWN_VALUES
            ])
        except ValidationError:
            raise RecognitionError("invalid_model_response") from None

    async def group(self, photos: list[Photo]) -> GroupingProposal:
        def validate(result: GroupAssignments) -> None:
            if len(result.assignments) != len(photos) or any(
                not 0 <= group <= len(photos) for group in result.assignments
            ):
                raise ValueError("Expected one group number per photo")

        result = await self._request(
            photos,
            GROUPING_INSTRUCTIONS + (
                " The same item can look different from the front and back."
                " Match stable features such as fabric and color before comparing camera angles."
            ),
            f"Output exactly {len(photos)} integers in assignments, one per photo in input order. "
            "Use the same positive integer for photos of the same item. Use 0 for unclear photos.",
            GroupAssignments, validate, grouping=True,
        )
        groups: dict[int, list[int]] = {}
        for number, group in enumerate(result.assignments, start=1):
            groups.setdefault(group, []).append(number)
        return GroupingProposal(unassigned=groups.pop(0, []), groups=list(groups.values()))

    async def _request[Result: BaseModel](
        self, photos: list[Photo], instructions: str, prompt: str, result_type: type[Result],
        validate: Callable[[Result], None], *, grouping: bool = False,
    ) -> Result:
        async with self.slot:
            images = await self.images.prepare(photos, grouping=grouping)
            return await self._chat(images, instructions, prompt, result_type, validate)

    async def _chat[Result: BaseModel](
        self, images: list[bytes], instructions: str, prompt: str, result_type: type[Result],
        validate: Callable[[Result], None],
    ) -> Result:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": prompt,
                 "images": [b64encode(content).decode("ascii") for content in images]},
            ],
            "format": result_type.model_json_schema(),
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0, "num_ctx": max(4096, 2048 + 512 * len(images)),
                "num_predict": 2200,
            },
        }
        try:
            async with self.client.post(_CHAT_URL, json=payload, allow_redirects=False) as response:
                if response.status == 404:
                    raise RecognitionError("model_unavailable")
                if response.status != 200:
                    raise RecognitionError("provider_rejected_request")
                data = await response.json()
        except (aiohttp.ClientConnectionError, TimeoutError):
            raise RecognitionError("provider_timeout_or_connection") from None
        except (aiohttp.ClientError, ValueError):
            raise RecognitionError("invalid_model_response") from None

        if not isinstance(data, dict) or data.get("done") is not True:
            raise RecognitionError("incomplete_model_response")
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if data.get("done_reason") == "length" or not isinstance(content, str):
            raise RecognitionError("incomplete_model_response")
        if len(content) > 24_000:
            raise RecognitionError("invalid_model_response")
        try:
            result = result_type.model_validate_json(content)
            validate(result)
        except ValidationError:
            raise RecognitionError("invalid_model_response") from None
        except ValueError:
            raise RecognitionError("invalid_evidence") from None
        return result
