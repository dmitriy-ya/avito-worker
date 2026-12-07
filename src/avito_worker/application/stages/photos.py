"""Build a manifest of square photo derivatives from an immutable item snapshot."""

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel

from avito_worker.application.pipeline import StageInput
from avito_worker.domain.errors import MissingRequiredDataError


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


async def process_photos(
    stage_input: StageInput, artifacts: PhotoStageArtifacts,
    render: Callable[[bytes, dict], tuple[RenderedPhoto, RenderedPhoto]],
) -> dict:
    item = stage_input.item
    if not item.photos:
        raise MissingRequiredDataError("No source photos")
    derivatives = []
    for photo in item.photos:
        original = await artifacts.read(photo.original_path)
        if hashlib.sha256(original).hexdigest() != photo.sha256:
            raise ValueError("Original checksum mismatch")
        processed, preview = await asyncio.to_thread(render, original, stage_input.parameters)
        processed_path = await artifacts.write_processed(
            item.id, _derivative_name(processed.jpeg, photo.sha256), processed.jpeg,
        )
        preview_path = await artifacts.write_processed(
            item.id, _derivative_name(preview.jpeg, photo.sha256), preview.jpeg,
        )
        derivatives.append(PhotoDerivative(
            photo_id=photo.id, source_sha256=photo.sha256,
            processed_path=processed_path.as_posix(), preview_path=preview_path.as_posix(),
            transform=processed.transform, preview_transform=preview.transform,
        ))
    return PhotoManifest(options=stage_input.parameters, photos=derivatives).model_dump(mode="json")
