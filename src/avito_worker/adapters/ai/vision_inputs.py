"""Shared prompts and bounded preparation of photos for vision providers."""

import asyncio
from pathlib import Path
from typing import Protocol

from avito_worker.adapters.images.pillow_processor import ImageOptions, PillowImageProcessor
from avito_worker.application.style import fingerprint, prompt
from avito_worker.domain.batches import MAX_BATCH_PHOTOS
from avito_worker.domain.models import Photo
from avito_worker.domain.recognition import RecognitionError

INSTRUCTIONS = prompt("photos") + "\n\n" + prompt("recognition")
GROUPING_INSTRUCTIONS = prompt("grouping")
PROMPT_VERSION = fingerprint(INSTRUCTIONS)
GROUPING_VERSION = fingerprint(GROUPING_INSTRUCTIONS)


class OriginalReader(Protocol):
    async def read(self, path: str | Path) -> bytes: ...


class VisionImages:
    def __init__(
        self, originals: OriginalReader, processor: PillowImageProcessor | None,
        *, max_photos: int, max_input_bytes: int, sanitize: bool = False,
    ) -> None:
        if not 1 <= max_photos <= 50 or not 1 <= max_input_bytes <= 30 * 1024 * 1024:
            raise ValueError("Invalid recognition photo limits")
        self.originals = originals
        self.processor = processor
        self.max_photos = max_photos
        self.max_input_bytes = max_input_bytes
        self.sanitize = sanitize

    async def prepare(self, photos: list[Photo], *, grouping: bool) -> list[bytes]:
        if not 1 <= len(photos) <= (MAX_BATCH_PHOTOS if grouping else self.max_photos):
            raise RecognitionError("photo_count_out_of_range")
        if len({photo.id for photo in photos}) != len(photos):
            raise RecognitionError("duplicate_photo")
        images = []
        total_bytes = 0
        per_photo_budget = self.max_input_bytes // len(photos)
        for photo in photos:
            try:
                # Grouping precedes the photo stage. Preserve original label evidence.
                path = photo.original_path
                if not grouping and photo.role not in ("label", "defect") and photo.processed_path:
                    path = photo.processed_path
                content = await self.originals.read(path)
                heif = Path(path).suffix.lower() in {".heic", ".heif"}
                if heif and self.processor is None:
                    raise RecognitionError("unsupported_original")
                if self.processor is not None and (
                    heif or self.sanitize or grouping or len(content) > per_photo_budget
                ):
                    content = await self._resize_image(content, grouping, per_photo_budget)
            except (OSError, ValueError):
                raise RecognitionError("original_unavailable") from None
            total_bytes += len(content)
            if total_bytes > self.max_input_bytes:
                raise RecognitionError("originals_too_large")
            images.append(content)
        return images

    async def _resize_image(self, content: bytes, grouping: bool, budget: int) -> bytes:
        processor = self.processor
        if processor is None:
            return content
        sizes = [(768, 82), (512, 76)] if grouping else [(2048, 87), (1536, 82), (1024, 76)]
        for size, quality in sizes:
            options = ImageOptions(
                size=size, jpeg_quality=quality, framing="fit" if self.sanitize else "pad",
            )
            prepared = await asyncio.to_thread(processor.process, content, options)
            if len(prepared.jpeg) <= budget:
                return prepared.jpeg
        raise RecognitionError("originals_too_large")
