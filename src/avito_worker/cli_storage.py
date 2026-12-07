"""Local, inspectable operations; fake execution always requires an explicit flag."""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from uuid import UUID, uuid4

from avito_worker.adapters.images.photoroom import build_segmentation
from avito_worker.adapters.images.pillow_processor import build_image_processor
from avito_worker.adapters.images.service import PhotoStageService
from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import open_database
from avito_worker.application.api_usage import UsageMeter
from avito_worker.application.pipeline import Pipeline, Stage, StageInput
from avito_worker.config import Settings
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import Item, StageName


def add_storage_commands(sub) -> None:
    db = sub.add_parser("db", help="Database operations")
    db.add_argument("action", choices=["init"])
    item = sub.add_parser("item", help="Local item inspection")
    item_sub = item.add_subparsers(dest="action", required=True)
    new = item_sub.add_parser("new")
    new.add_argument("--owner-id", type=int, required=True)
    show = item_sub.add_parser("show")
    show.add_argument("item_id", type=UUID)
    stage = sub.add_parser("stage", help="Run exactly one stage")
    stage.add_argument("action", choices=["run"])
    stage.add_argument("item_id", type=UUID)
    stage.add_argument("--name", choices=[name.value for name in StageName], default="photos")
    stage.add_argument("--fake", action="store_true", help="Explicit synthetic demonstration")
    stage.add_argument("--force", action="store_true")


async def fake_stage(snapshot: StageInput) -> dict:
    return {
        "fake": True,
        "note": "Synthetic result; no photo processing or AI was performed",
        "item_id": str(snapshot.item.id),
        "photos_count": len(snapshot.item.photos),
    }


def run_storage(args: argparse.Namespace, settings: Settings) -> int:
    database = open_database(settings.data_dir / "app.sqlite3")
    if args.command == "db":
        print(json.dumps({"schema_version": database.schema_version()}))
        return 0

    async def execute() -> int:
        if args.command == "item":
            if args.action == "new":
                if args.owner_id <= 0:
                    raise ValueError("Owner ID must be positive")
                now = datetime.now(UTC)
                item = Item(id=uuid4(), owner_id=args.owner_id, created_at=now, updated_at=now)
                await database.create(item)
            else:
                item = await database.get(args.item_id)
            print(item.model_dump_json(indent=2))
            return 0
        name = StageName(args.name)
        store = FileArtifactStore(settings.data_dir)
        if not args.fake:
            if name != StageName.PHOTOS:
                print("This stage is unavailable through the CLI.")
                return 2
            item = await database.get(args.item_id)
            if not item.photos:
                print("The item has no photos to process.")
                return 2
            processor = build_image_processor(
                max_file_bytes=settings.max_photo_file_bytes,
                max_pixels=settings.max_photo_pixels,
            )
            try:
                photos = PhotoStageService(
                    database, store, processor,
                    segmenter=build_segmentation(settings, UsageMeter(database.record_api_usage)),
                )
                prepared = await photos.apply(
                    item, force=args.force,
                )
            except (RuntimeError, StaleRevisionError):
                print("Photo processing did not finish. Check the original files and try again.")
                return 1
            print(prepared.model_dump_json(indent=2))
            return 0
        pipeline = Pipeline(
            database,
            store,
            {name: Stage("fake-demo-v1", fake_stage)},
        )
        result = await pipeline.run_stage(args.item_id, name, force=args.force)
        print(result.model_dump_json(indent=2))
        return 0 if result.status == "succeeded" else 1

    return asyncio.run(execute())
