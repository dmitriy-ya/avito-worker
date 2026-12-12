"""Connect Pillow and the media store to the versioned Photos stage."""

import asyncio
import logging
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Protocol
from uuid import UUID

from avito_worker.adapters.images import sam
from avito_worker.adapters.images.catalog import Catalog
from avito_worker.adapters.images.photoroom import SegmentationUnavailable, build_segmentation
from avito_worker.adapters.images.pillow_processor import ImageOptions, PillowImageProcessor
from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import Database
from avito_worker.application.api_usage import UsageMeter
from avito_worker.application.pipeline import Pipeline, Stage
from avito_worker.application.stages.photos import PhotoManifest, RenderedPhoto, process_photos
from avito_worker.config import LocalInferenceUnavailableError, Settings
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import Item, Photo, StageName, StageRun
from avito_worker.domain.photo_tone import ToneProfile

PHOTO_STAGE_VERSION = "pillow-segmentation-v7"
_PREVIEW_MAX_SIZE = 800
logger = logging.getLogger(__name__)


class Segmenter(Protocol):
    version: str

    async def segment(self, jpeg: bytes) -> bytes: ...


class PhotoStageError(RuntimeError):
    """The photo stage did not produce a usable manifest."""


class PhotoStageService:
    def __init__(
        self,
        db: Database,
        store: FileArtifactStore,
        processor: PillowImageProcessor,
        *,
        segmenter: Segmenter | None = None,
        catalog: Catalog | None = None,
    ) -> None:
        self.db = db
        self.store = store
        self.processor = processor
        self.segmenter = segmenter
        self.catalog = catalog
        self.version = "general244-catalog-v1" if catalog else PHOTO_STAGE_VERSION
        self.pipeline = Pipeline(
            db,
            store,
            {
                StageName.PHOTOS: Stage(
                    self.version,
                    partial(
                        process_photos,
                        artifacts=store,
                        render=self._render,
                        measure=self._measure,
                        resolve_mask=self._resolve_mask,
                    ),
                ),
            },
        )

    async def _resolve_mask(self, item_id: UUID, photo: Photo, original: bytes) -> Path | None:
        segmenter = self.catalog or self.segmenter
        if segmenter is None:
            return None
        name = f"{photo.sha256}-{segmenter.version}.png"
        path = Path("items", str(item_id), "processed", name)
        try:
            await self.store.read(path)
        except FileNotFoundError:
            pass
        else:
            return path
        if self.catalog:
            payload = await asyncio.to_thread(self.catalog.segment, original)
            return await self.store.write_processed(item_id, name, payload)
        upload = await asyncio.to_thread(self.processor.mask_upload, original)
        if upload is None:
            return None
        jpeg, size = upload
        try:
            payload = await segmenter.segment(jpeg)
        except SegmentationUnavailable:
            logger.warning("cloud_mask_unavailable")
            return None
        mask = await asyncio.to_thread(self.processor.read_cloud_mask, payload, size)
        if mask is None:
            logger.warning("cloud_mask_invalid")
            return None
        mask.close()
        return await self.store.write_processed(item_id, name, payload)

    def _measure(self, original: bytes, parameters: dict, mask: bytes | None) -> ToneProfile:
        return self.processor.sample_tone(original, ImageOptions.from_dict(parameters), mask)

    def _render(
        self,
        original: bytes,
        parameters: dict,
        reference: ToneProfile | None,
        mask: bytes | None,
    ) -> tuple[RenderedPhoto, RenderedPhoto]:
        if self.catalog:
            return self.catalog.render(original, mask, parameters["role"], parameters["frame"])
        options = ImageOptions.from_dict(parameters)
        processed, preview = self.processor.process_with_preview(
            original,
            options,
            _PREVIEW_MAX_SIZE,
            reference=reference,
            cloud_mask=mask,
        )
        return (
            RenderedPhoto(processed.jpeg, processed.transform.to_dict()),
            RenderedPhoto(preview.jpeg, preview.transform.to_dict()),
        )

    async def _manifest(self, run: StageRun) -> PhotoManifest:
        if run.status != "succeeded" or not run.output_path:
            raise PhotoStageError("Photos stage failed")
        return PhotoManifest.model_validate_json(await self.store.read(run.output_path))

    async def _current_run(self, item: Item) -> StageRun | None:
        run = (await self.db.current_runs(item.id)).get(StageName.PHOTOS)
        return run if run and run.implementation_version == self.version else None

    async def apply(
        self,
        item: Item,
        *,
        options: ImageOptions | None = None,
        force: bool = False,
        tone_photo_ids: list[UUID] | None = None,
        frame: tuple[UUID, str] | None = None,
    ) -> Item:
        parameters = asdict(
            options
            or ImageOptions(
                framing="auto",
                auto_tone=True,
                subject_background=(48, 48, 48),
                adaptive_background=True,
            )
        )
        if options is None:
            previous = await self._current_run(item)
            if previous is not None:
                parameters = (await self._manifest(previous)).options.copy()
        if self.catalog:
            if options is not None:
                raise ValueError("Catalog uses its own recipe")
            frames = dict(parameters.get("frames", {}))
            if frame:
                key, mode = frame
                if mode not in {"auto", "keep", "cut"}:
                    sam.point(mode)
                if key not in {p.id for p in item.photos}:
                    raise ValueError("Invalid frame")
                if mode == "auto":
                    frames.pop(str(key), None)
                else:
                    frames[str(key)] = mode
            parameters = {
                "recipe": "catalog",
                "frames": frames,
                "mask_provider": self.catalog.version,
            }
        elif frame:
            raise ValueError("Frame controls require General")
        elif self.segmenter is not None:
            parameters["mask_provider"] = self.segmenter.version
        else:
            parameters.pop("mask_provider", None)
        if tone_photo_ids is not None:
            selected = set(tone_photo_ids)
            numbers = [str(photo.id) for photo in item.photos if photo.id in selected]
            if not selected or len(numbers) != len(selected):
                raise ValueError("Selected photos do not belong to the item")
            if self.catalog or len(numbers) == len(item.photos):
                parameters.pop("tone_photo_ids", None)
            else:
                parameters["tone_photo_ids"] = numbers
        run = await self.pipeline.run_stage(
            item.id,
            StageName.PHOTOS,
            force=force,
            parameters=parameters,
            expected_revision=item.revision,
        )
        manifest = await self._manifest(run)
        expected = [(photo.id, photo.sha256) for photo in item.photos]
        if [(entry.photo_id, entry.source_sha256) for entry in manifest.photos] != expected:
            raise StaleRevisionError("Photo stage targets a different original set")
        photos = [
            photo.model_copy(
                update={
                    "processed_path": entry.processed_path,
                    "transform": entry.transform
                    | {
                        "preview_path": entry.preview_path,
                        "preview_transform": entry.preview_transform,
                    },
                }
            )
            for photo, entry in zip(item.photos, manifest.photos, strict=True)
        ]
        if photos == item.photos:
            current_item = await self.db.get(item.id)
            current_run = await self._current_run(item)
            if current_item.revision != item.revision or current_run != run:
                raise StaleRevisionError("Photo controls target an outdated item")
            return current_item
        updated = item.model_copy(
            update={
                "photos": photos,
                "revision": item.revision + 1,
                "updated_at": datetime.now(UTC),
            }
        )
        await self.db.save_for_stage(updated, expected_revision=item.revision, run=run)
        return updated


def build_photo_stage(
    settings: Settings, db: Database, store: FileArtifactStore, processor: PillowImageProcessor
) -> PhotoStageService:
    if settings.background_mode == "birefnet":
        from avito_worker.adapters.images.studio import Studio

        try:
            model = Studio(
                settings.birefnet_weights, threads=settings.birefnet_threads, general_only=True
            )
        except Exception as error:
            raise LocalInferenceUnavailableError(
                "Не удалось загрузить BiRefNet General. Проверьте AW_BIREFNET_WEIGHTS "
                "и файл epoch_244.onnx по docs/PHOTO_PIPELINE.md."
            ) from error
        return PhotoStageService(
            db, store, processor, catalog=Catalog(processor, model, settings.sam_weights)
        )
    return PhotoStageService(
        db,
        store,
        processor,
        segmenter=build_segmentation(settings, UsageMeter(db.record_api_usage)),
    )
