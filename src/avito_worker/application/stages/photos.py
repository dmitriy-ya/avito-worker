"""Build a manifest of photo derivatives from an immutable item snapshot."""

import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel

from avito_worker.application.operations import Timer
from avito_worker.application.pipeline import StageInput
from avito_worker.domain.errors import MissingRequiredDataError, ProcessingError
from avito_worker.domain.models import Photo
from avito_worker.domain.photo_tone import ToneProfile, reference_tone


@dataclass(frozen=True)
class RenderedPhoto:
    jpeg: bytes
    transform: dict


class PhotoStageArtifacts(Protocol):
    async def read(self, path: str | Path) -> bytes: ...
    async def write_processed(self, item_id: UUID, name: str, content: bytes) -> Path: ...


class PhotoDerivative(BaseModel):
    photo_id: UUID
    source_sha256: str
    processed_path: str
    preview_path: str
    transform: dict
    preview_transform: dict


class PhotoManifest(BaseModel):
    options: dict
    photos: list[PhotoDerivative]


def _derivative_name(jpeg: bytes, source_sha256: str) -> str:
    # Key the bytes as well as their source so codec changes cannot replace older media.
    output_hash = hashlib.sha256(jpeg).hexdigest()
    return f"{source_sha256[:16]}-{output_hash}.jpg"


async def _verified_original(artifacts: PhotoStageArtifacts, photo: Photo) -> bytes:
    original = await artifacts.read(photo.original_path)
    if hashlib.sha256(original).hexdigest() != photo.sha256:
        raise ProcessingError("input_corrupt")
    return original


async def process_photos(
    stage_input: StageInput, artifacts: PhotoStageArtifacts,
    render: Callable[
        [bytes, dict, ToneProfile | None, bytes | None], tuple[RenderedPhoto, RenderedPhoto],
    ],
    measure: Callable[[bytes, dict], ToneProfile],
    resolve_mask: Callable[[UUID, Photo, bytes], Awaitable[bytes]],
) -> dict:
    item = stage_input.item
    if not item.photos:
        raise MissingRequiredDataError("No source photos")
    parameters = stage_input.parameters.copy()
    tone_ids = set(parameters.pop("tone_photo_ids", []))
    tone_photos = [photo for photo in item.photos if not tone_ids or str(photo.id) in tone_ids]
    catalog = parameters.get("recipe") == "catalog"
    overrides = parameters.get("frames", {})
    reference = None
    if len(tone_photos) > 1 and parameters.get("auto_tone"):
        samples = []
        for photo in tone_photos:
            original = await _verified_original(artifacts, photo)
            samples.append(await asyncio.to_thread(measure, original, parameters))
        reference = reference_tone(samples)
    derivatives = []
    for number, photo in enumerate(item.photos, 1):
        timer = Timer()
        original = await _verified_original(artifacts, photo)
        options = parameters
        mask = None
        if catalog:
            frame = overrides.get(str(photo.id))
            options = parameters | {"role": photo.role, "frame": frame}
            if photo.role not in {"label", "defect"} and frame != "keep":
                mask = await resolve_mask(item.id, photo, original)
        processed, preview = await asyncio.to_thread(
            render, original, options, reference, mask,
        )
        processed_path = await artifacts.write_processed(
            item.id, _derivative_name(processed.jpeg, photo.sha256), processed.jpeg,
        )
        preview_path = await artifacts.write_processed(
            item.id, _derivative_name(preview.jpeg, photo.sha256), preview.jpeg,
        )
        logging.getLogger(__name__).info(
            "photo_completed", extra={"photo_number": number, **timer.metrics()}
        )
        derivatives.append(PhotoDerivative(
            photo_id=photo.id, source_sha256=photo.sha256,
            processed_path=processed_path.as_posix(), preview_path=preview_path.as_posix(),
            transform=processed.transform, preview_transform=preview.transform,
        ))
    return PhotoManifest(options=stage_input.parameters, photos=derivatives).model_dump(mode="json")
