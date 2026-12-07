"""OpenRouter vision over the OpenAI-compatible Chat Completions endpoint."""

import asyncio
from collections.abc import Callable

from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from pydantic import BaseModel, ValidationError

from avito_worker.adapters.ai.openai_client import OpenAIRecognizer, prompt_fingerprint
from avito_worker.adapters.ai.vision_inputs import (
    GROUPING_INSTRUCTIONS,
    INSTRUCTIONS,
    OriginalReader,
)
from avito_worker.adapters.images.pillow_processor import PillowImageProcessor
from avito_worker.application.api_usage import UsageMeter
from avito_worker.domain.batches import GroupingProposal, GroupingWithExclusions
from avito_worker.domain.models import Photo
from avito_worker.domain.recognition import ListingRecognition, RecognitionError

BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterVision(OpenAIRecognizer):
    def __init__(
        self, client: AsyncOpenAI, *, model: str, originals: OriginalReader, max_photos: int,
        processor: PillowImageProcessor, meter: UsageMeter | None = None,
    ) -> None:
        super().__init__(
            client, model=model, originals=originals, max_photos=max_photos, attempts=1,
            processor=processor, timeout_seconds=60, sanitize_inputs=True, meter=meter,
        )
        self.version = f"openrouter:listing-analysis-v1:{model}"
        self.grouping_version = f"openrouter:grouping-v1:{model}"

    async def recognize(self, photos: list[Photo]) -> ListingRecognition:
        return await self._request(
            await self._images(photos),
            INSTRUCTIONS + (
                " Also write main in Russian, one short paragraph about the visible item, "
                "and provide 3 to 8 distinct Russian keywords for search. "
                "Do not include size, condition, defects, price, sales claims, or contact details "
                "in main or keywords. Never invent brands, fabric or features. If the evidence is "
                "weak, use plain generic terms or leave main and keywords empty. "
                "Put a supplied photo ID in excluded_photo_ids only if the image is clearly "
                "unrelated and shows no part of the item, label, measurements or defects. "
                "Never use excluded photos as evidence. Use an empty list when in doubt."
            ),
            ListingRecognition, "listing_analysis", lambda result: result.validate_photos(photos),
        )

    async def group(self, photos: list[Photo]) -> GroupingProposal:
        return await self._request(
            await self._images(photos, grouping=True),
            GROUPING_INSTRUCTIONS + (
                " Use excluded only for unrelated images with clearly no sale item or relevant "
                "detail. Never exclude a label, close-up or defect that may belong to a sale item; "
                "use unassigned when uncertain. Count excluded images in the exact partition."
            ),
            GroupingWithExclusions, "photo_groups",
            lambda result: result.validate_partition(len(photos)),
        )

    async def _request[Result: BaseModel](
        self, images: list[dict], instructions: str, result_type: type[Result], name: str,
        validate: Callable[[Result], None],
    ) -> Result:
        content = [
            {"type": "text", "text": entry["text"]} if entry["type"] == "input_text" else {
                "type": "image_url", "image_url": {"url": entry["image_url"]},
            }
            for entry in images
        ]
        try:
            async with self.meter.request(
                "openrouter", name, model=self.model,
                prompt_version=prompt_fingerprint(instructions),
            ) as event:
                async with asyncio.timeout(self.timeout_seconds):
                    response = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": instructions},
                            {"role": "user", "content": content},
                        ],
                        response_format={"type": "json_schema", "json_schema": {
                            "name": name, "strict": True, "schema": result_type.model_json_schema(),
                        }},
                        max_tokens=2200,
                        extra_body={"provider": {
                            "require_parameters": True, "allow_fallbacks": False,
                        }},
                    )
                event.provider_request_id = response.id
                event.model = response.model or self.model
                if response.usage:
                    event.input_tokens = response.usage.prompt_tokens
                    event.output_tokens = response.usage.completion_tokens
                    event.set_cost(getattr(response.usage, "cost", None), "USD", "actual")
                if not response.choices or response.choices[0].finish_reason != "stop":
                    raise RecognitionError("incomplete_model_response")
                output = response.choices[0].message.content
                if not isinstance(output, str) or len(output) > 24_000:
                    raise RecognitionError("invalid_model_response")
                result = result_type.model_validate_json(output)
                validate(result)
                return result
        except APIStatusError as error:
            codes = {401: "invalid_credentials", 402: "insufficient_credits", 429: "rate_limited"}
            code = codes.get(error.status_code, "provider_rejected_request")
            raise RecognitionError(code) from None
        except (APIConnectionError, TimeoutError):
            raise RecognitionError("provider_timeout_or_connection") from None
        except ValidationError:
            raise RecognitionError("invalid_model_response") from None
        except ValueError:
            raise RecognitionError("invalid_evidence") from None


def build_openrouter(
    *, api_key: str, model: str, originals: OriginalReader, max_photos: int,
    processor: PillowImageProcessor, meter: UsageMeter | None = None,
) -> OpenRouterVision:
    return OpenRouterVision(
        AsyncOpenAI(api_key=api_key, base_url=BASE_URL, timeout=60, max_retries=0),
        model=model, originals=originals, max_photos=max_photos, processor=processor, meter=meter,
    )
