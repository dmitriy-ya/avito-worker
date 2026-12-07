"""OpenAI Responses adapter for structured recognition of local originals."""

import asyncio
import base64
import json
import logging
from collections.abc import Callable
from decimal import Decimal
from hashlib import sha256

from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from avito_worker.adapters.ai.vision_inputs import (
    GROUPING_INSTRUCTIONS,
    GROUPING_VERSION,
    INSTRUCTIONS,
    PROMPT_VERSION,
    OriginalReader,
    VisionImages,
)
from avito_worker.adapters.images.pillow_processor import PillowImageProcessor
from avito_worker.application.api_usage import UsageMeter
from avito_worker.application.style import prompt, style_instructions
from avito_worker.domain.batches import GroupingProposal, ListingCopy, StyledListingCopy
from avito_worker.domain.models import Comparable, Item, Photo
from avito_worker.domain.recognition import RecognitionError, RecognitionResult

LOGGER = logging.getLogger(__name__)


class ComparableScore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int = Field(ge=1)
    score: int = Field(ge=0, le=100)


class ComparableScores(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scores: list[ComparableScore]


def prompt_fingerprint(instructions: str) -> str:
    return sha256(instructions.encode()).hexdigest()[:16]


def _image_mime(content: bytes) -> str:
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "image/webp"
    raise RecognitionError("unsupported_original")


class OpenAIRecognizer:
    def __init__(
        self, client: AsyncOpenAI, *, model: str, originals: OriginalReader,
        timeout_seconds: float = 30, attempts: int = 2,
        max_photos: int = 12, max_input_bytes: int = 24 * 1024 * 1024,
        processor: PillowImageProcessor | None = None, sanitize_inputs: bool = False,
        meter: UsageMeter | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("An explicit recognition model is required")
        if not 0 < timeout_seconds <= 120 or not 1 <= attempts <= 3:
            raise ValueError("Invalid recognition retry limits")
        self.client = client
        self.model = model
        self.meter = meter or UsageMeter()
        self.timeout_seconds = timeout_seconds
        self.attempts = attempts
        self.images = VisionImages(
            originals, processor, max_photos=max_photos, max_input_bytes=max_input_bytes,
            sanitize=sanitize_inputs,
        )
        self.version = f"openai:{PROMPT_VERSION}:{model}"
        self.grouping_version = f"openai:{GROUPING_VERSION}:{model}"

    async def _images(self, photos: list[Photo], *, grouping: bool = False) -> list[dict]:
        contents = await self.images.prepare(photos, grouping=grouping)
        images = []
        for number, (photo, content) in enumerate(zip(photos, contents, strict=True), start=1):
            mime = _image_mime(content)
            encoded = base64.b64encode(content).decode("ascii")
            images.extend([
                {"type": "input_text", "text": (
                    f"Photo number: {number}" if grouping
                    else f"Photo ID: {photo.id}; role: {photo.role}"
                )},
                {
                    "type": "input_image", "image_url": f"data:{mime};base64,{encoded}",
                    "detail": "high",
                },
            ])
        return images

    async def recognize(self, photos: list[Photo]) -> RecognitionResult:
        return await self._request(
            await self._images(photos), INSTRUCTIONS, RecognitionResult, "photo_observations",
            lambda result: result.validate_photos(photos),
        )

    async def group(self, photos: list[Photo]) -> GroupingProposal:
        return await self._request(
            await self._images(photos, grouping=True), GROUPING_INSTRUCTIONS,
            GroupingProposal, "photo_groups",
            lambda result: result.validate_partition(len(photos)),
        )

    async def rewrite(self, copy: ListingCopy, feedback: str, facts: dict[str, str]) -> ListingCopy:
        data = {"current": copy.model_dump(), "owner_feedback": feedback, "allowed_facts": facts}
        return await self._request(
            [{"type": "input_text", "text": json.dumps(data, ensure_ascii=False)}],
            prompt("revision"),
            ListingCopy, "listing_revision", lambda result: None,
        )

    async def compose(
        self, copy: ListingCopy, facts: dict[str, str], examples: tuple[str, ...], variant: str,
    ) -> StyledListingCopy:
        data = {"current": copy.model_dump(), "facts": facts, "style_examples": examples}
        return await self._request(
            [{"type": "input_text", "text": json.dumps(data, ensure_ascii=False)}],
            style_instructions(variant), StyledListingCopy, "styled_copy", lambda result: None,
        )

    async def rank(self, item: Item, offers: list[Comparable]) -> list[Comparable]:
        candidates = offers[:12]
        data = {
            "facts": {key: fact.value for key, fact in item.facts.items()
                      if key in {"brand", "type", "category", "condition"} and fact.value},
            "offers": [{"index": n, "title": offer.title, "condition": offer.condition}
                       for n, offer in enumerate(candidates, 1)],
        }

        def validate(result: ComparableScores) -> None:
            expected = list(range(1, len(candidates) + 1))
            if sorted(score.index for score in result.scores) != expected:
                raise ValueError("Invalid comparable indices")

        result = await self._request(
            [{"type": "input_text", "text": json.dumps(data, ensure_ascii=False)}],
            prompt("relevance"), ComparableScores, "comparable_relevance", validate,
        )
        scores = {entry.index: Decimal(entry.score) / 100 for entry in result.scores}
        return [
            offer.model_copy(update={"relevance": scores[n]})
            for n, offer in enumerate(candidates, 1)
        ] + offers[12:]

    async def _request[Result: BaseModel](
        self, images: list[dict], instructions: str, result_type: type[Result], name: str,
        validate: Callable[[Result], None],
    ) -> Result:
        for attempt in range(self.attempts):
            try:
                async with self.meter.request(
                    "openai", name, model=self.model,
                    prompt_version=prompt_fingerprint(instructions),
                ) as event:
                    async with asyncio.timeout(self.timeout_seconds):
                        response = await self.client.responses.create(
                            model=self.model,
                            instructions=instructions,
                            input=[{"role": "user", "content": images}],
                            text={"format": {
                                "type": "json_schema", "name": name,
                                "schema": result_type.model_json_schema(), "strict": True,
                            }},
                            max_output_tokens=2200,
                            store=False,
                        )
                    event.provider_request_id = response.id
                    event.model = response.model or self.model
                    usage = response.usage
                    if usage:
                        event.input_tokens = usage.input_tokens
                        event.output_tokens = usage.output_tokens
                        LOGGER.info(
                            "Recognition token usage input=%d output=%d",
                            usage.input_tokens, usage.output_tokens,
                        )
                    if response.status != "completed" or len(response.output_text) > 24_000:
                        raise RecognitionError("incomplete_model_response")
                    result = result_type.model_validate_json(response.output_text)
                    validate(result)
                    return result
            except APIStatusError as error:
                if error.status_code >= 500 or error.status_code in {408, 429}:
                    code = "provider_unavailable"
                else:
                    if error.code == "model_not_found" or error.status_code in {403, 404}:
                        raise RecognitionError("model_unavailable") from None
                    raise RecognitionError("provider_rejected_request") from None
            except (TimeoutError, APIConnectionError):
                code = "provider_timeout_or_connection"
            except ValidationError:
                code = "invalid_model_response"
            except ValueError:
                code = "invalid_evidence"
            except RecognitionError as error:
                code = error.code
            if attempt + 1 < self.attempts:
                await asyncio.sleep(0.25 * (2**attempt))
        raise RecognitionError(code)

    async def close(self) -> None:
        await self.client.close()


def build_client(
    *, api_key: str, model: str, originals: OriginalReader,
    timeout_seconds: float = 30, attempts: int = 2,
    max_photos: int = 12, processor: PillowImageProcessor | None = None,
    meter: UsageMeter | None = None,
) -> OpenAIRecognizer:
    if not api_key.strip():
        raise ValueError("An explicit recognition API key is required")
    # Keep SDK retries disabled so there is one bounded retry budget for each request.
    return OpenAIRecognizer(
        AsyncOpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0),
        model=model, originals=originals, timeout_seconds=timeout_seconds, attempts=attempts,
        max_photos=max_photos, processor=processor, meter=meter,
    )
