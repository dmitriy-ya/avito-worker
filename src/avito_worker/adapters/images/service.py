"""Connect Pillow and the media store to the versioned Photos stage."""

from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import partial

from avito_worker.adapters.images.pillow_processor import ImageOptions, PillowImageProcessor
from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import Database
from avito_worker.application.pipeline import Pipeline, Stage
from avito_worker.application.stages.photos import PhotoManifest, RenderedPhoto, process_photos
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import Item, StageName, StageRun

PHOTO_STAGE_VERSION = "pillow-square-v1"
_PREVIEW_MAX_SIZE = 800


class PhotoStageError(RuntimeError):
    """The photo stage did not produce a usable manifest."""


class PhotoStageService:
    def __init__(
        self, db: Database, store: FileArtifactStore, processor: PillowImageProcessor,
    ) -> None:
        self.db = db
        self.store = store
        self.processor = processor
        self.pipeline = Pipeline(db, store, {
            StageName.PHOTOS: Stage(
                PHOTO_STAGE_VERSION, partial(process_photos, artifacts=store, render=self._render),
            ),
        })

    def _render(self, original: bytes, parameters: dict) -> tuple[RenderedPhoto, RenderedPhoto]:
        options = ImageOptions.from_dict(parameters)
        processed = self.processor.process(original, options)
        preview = processed
        if options.size > _PREVIEW_MAX_SIZE:
            preview = self.processor.process(original, replace(options, size=_PREVIEW_MAX_SIZE))
        return (
            RenderedPhoto(processed.jpeg, processed.transform.to_dict()),
            RenderedPhoto(preview.jpeg, preview.transform.to_dict()),
        )

    async def _manifest(self, run: StageRun) -> PhotoManifest:
        if run.status != "succeeded" or not run.output_path:
            raise PhotoStageError("Photos stage failed")
        return PhotoManifest.model_validate_json(await self.store.read(run.output_path))

    async def _current_run(self, item: Item) -> StageRun | None:
        return (await self.db.current_runs(item.id)).get(StageName.PHOTOS)

    async def apply(
        self, item: Item, *, options: ImageOptions | None = None, force: bool = False,
    ) -> Item:
        if (await self.db.get(item.id)).revision != item.revision:
            raise StaleRevisionError("Photo controls target an outdated item")
        if options is None:
            previous = await self._current_run(item)
            if previous is not None:
                options = ImageOptions.from_dict((await self._manifest(previous)).options)
        run = await self.pipeline.run_stage(
            item.id, StageName.PHOTOS, force=force, parameters=asdict(options or ImageOptions()),
        )
        manifest = await self._manifest(run)
        expected = [(photo.id, photo.sha256) for photo in item.photos]
        if [(entry.photo_id, entry.source_sha256) for entry in manifest.photos] != expected:
            raise StaleRevisionError("Photo stage targets a different original set")
        photos = [
            photo.model_copy(update={
                "processed_path": entry.processed_path,
                "transform": entry.transform | {
                    "preview_path": entry.preview_path,
                    "preview_transform": entry.preview_transform,
                },
            })
            for photo, entry in zip(item.photos, manifest.photos, strict=True)
        ]
        if photos == item.photos:
            current_item = await self.db.get(item.id)
            current_run = await self._current_run(item)
            if current_item.revision != item.revision or current_run != run:
                raise StaleRevisionError("Photo controls target an outdated item")
            return current_item
        updated = item.model_copy(update={
            "photos": photos, "revision": item.revision + 1, "updated_at": datetime.now(UTC),
        })
        await self.db.save_for_stage(updated, expected_revision=item.revision, run=run)
        return updated
