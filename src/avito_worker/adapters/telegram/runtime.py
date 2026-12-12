"""Compose and run the Telegram long-polling intake."""

import asyncio
import logging
from contextlib import AsyncExitStack, ExitStack
from typing import Protocol
from zoneinfo import ZoneInfo

from aiogram import Bot, Dispatcher, Router
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.types import Message
from aiohttp import ClientSession, ClientTimeout

from avito_worker.adapters.ai.ollama_client import OllamaRecognizer
from avito_worker.adapters.ai.openai_client import OpenAIRecognizer, build_client
from avito_worker.adapters.ai.openrouter_client import build_openrouter
from avito_worker.adapters.ai.vision_inputs import VisionImages
from avito_worker.adapters.images.batch_sheet import render_batch_sheet
from avito_worker.adapters.images.pillow_processor import build_image_processor
from avito_worker.adapters.images.service import build_photo_stage
from avito_worker.adapters.images.validation import (
    ImageInspector,
    InvalidImageError,
    build_image_inspector,
)
from avito_worker.adapters.scheduling.worker import run_worker
from avito_worker.adapters.search.provider import build_search_provider
from avito_worker.adapters.storage.files import FileArtifactStore, build_artifact_store
from avito_worker.adapters.storage.sqlite import Database, open_database
from avito_worker.adapters.telegram.access import build_owner_guard
from avito_worker.adapters.telegram.connectivity import verify_connection
from avito_worker.adapters.telegram.handlers import batches, intake, listings, photos, queue
from avito_worker.application.api_usage import UsageMeter
from avito_worker.application.batches import BatchGrouper, BatchService
from avito_worker.application.intake import IncomingPhotoError, IntakeService
from avito_worker.application.ports import ListingEditor, MarketSearch, Recognizer, StyledCopyWriter
from avito_worker.application.preliminary import PreliminaryListings
from avito_worker.application.queue import QueuePolicy
from avito_worker.application.style import load_corpus
from avito_worker.config import Settings
from avito_worker.domain.batches import MAX_BATCH_PHOTOS, Batch
from avito_worker.domain.models import Item
from avito_worker.runtime import acquire_locks

logger = logging.getLogger(__name__)


class Vision(BatchGrouper, Recognizer, Protocol):
    version: str


def build_dispatcher(
    settings: Settings,
    db: Database,
    store: FileArtifactStore,
    processor: ImageInspector,
    *,
    on_finished: intake.FinishedHandler | None = None,
    vision: Vision | None = None,
    market_search: MarketSearch | None = None,
    editor: ListingEditor | None = None,
    stylist: StyledCopyWriter | None = None,
) -> Dispatcher:
    def inspect_format(content: bytes) -> str:
        try:
            return processor.inspect(content).format
        except InvalidImageError as error:
            raise IncomingPhotoError(str(error)) from None

    dispatcher = Dispatcher()
    router = Router(name="intake")
    guard = build_owner_guard(settings.telegram_owner_id)
    router.message.outer_middleware(guard)
    router.callback_query.outer_middleware(guard)
    service = IntakeService(
        db,
        store,
        inspect_format,
        max_files=settings.max_photo_files,
        max_file_bytes=settings.max_photo_file_bytes,
    )
    preview_processor = build_image_processor(
        max_file_bytes=settings.max_photo_file_bytes,
        max_pixels=settings.max_photo_pixels,
    )

    photo_stage = build_photo_stage(settings, db, store, preview_processor)
    if settings.photos_only:
        photo_router, preview = photos.configure_photo_router(
            photo_stage, db, store, guard, lambda _: False,
        )

        async def process_only(message: Message, item: Item) -> None:
            await preview(message, item)

        intake.register(router, service, on_finished=process_only, photos_only=True)
        dispatcher.include_router(router)
        dispatcher.include_router(photo_router)
        return dispatcher

    batch_service = BatchService(db, store, vision)
    cloud_vision = vision if isinstance(vision, OpenAIRecognizer) else None
    if editor is None:
        editor = cloud_vision
    if stylist is None:
        stylist = cloud_vision
    examples = load_corpus(settings.data_dir / "style").train if stylist else ()
    preliminary = PreliminaryListings(
        db, store, vision, recognition_version=vision.version if vision else "unconfigured",
        editor=editor, stylist=stylist, examples=examples,
        style_variant=settings.style_variant,
    )
    photo_router, show_previews = photos.configure_photo_router(
        photo_stage, db, store, guard, lambda item_id: item_id in listing_messages.tasks,
    )

    async def send_files(message: Message, paths: list[str]) -> None:
        await photos.send_photo_files(message, store, paths)

    listing_messages = listings.ListingMessages(preliminary, QueuePolicy(
        timezone=ZoneInfo(settings.timezone), hours=tuple(settings.reminder_hours),
        days=settings.planning_days, daily_limit=settings.daily_listing_limit,
    ), photo_stage.apply, send_files)
    async def make_sheet(batch: Batch, item: Item) -> bytes:
        return await render_batch_sheet(batch, item, store, preview_processor)

    async def prepare_single(message: Message, item: Item) -> None:
        if vision is not None:
            listing_messages.start(message, item)
        else:
            await show_previews(message, item)

    on_batch_finished = batches.register(router, batch_service, listing_messages, make_sheet)
    intake.register(
        router, service,
        on_finished=on_finished or prepare_single,
        on_batch_finished=on_batch_finished,
        quiet_single_finish=vision is not None and on_finished is None,
    )
    listings.register(
        router, listing_messages,
        market_search or build_search_provider(settings, UsageMeter(db.record_api_usage)),
        ranker=cloud_vision if settings.ai_rank_analogs else None,
    )
    queue.register(router, db, store, listing_messages.policy.timezone)
    dispatcher.include_router(router)
    dispatcher.include_router(photo_router)
    return dispatcher


async def run(settings: Settings) -> None:
    settings.validate_bot_credentials()
    if settings.photos_only:
        settings = settings.model_copy(update={
            "data_dir": settings.data_dir / "photos-only",
            "background_mode": "birefnet", "ai_mode": "stub",
        })
    else:
        settings.validate_ai_provider()
        settings.validate_background_provider()
        settings.validate_market_search()
    with ExitStack() as stack:
        acquire_locks(stack, settings)
        logger.info("bot_starting", extra={"ai_mode": settings.ai_mode})
        database = await asyncio.to_thread(open_database, settings.data_dir / "app.sqlite3")
        await database.save_owner_preferences(settings.telegram_owner_id, {
            "timezone": settings.timezone,
            "reminder_interval_minutes": settings.reminder_interval_minutes,
            "reminder_hours": settings.reminder_hours,
            "quiet_hours": [settings.quiet_start_hour, settings.quiet_end_hour],
            "planning_days": settings.planning_days,
            "daily_listing_limit": settings.daily_listing_limit,
            "photo_background_mode": settings.background_mode,
            "max_photo_pixels": settings.max_photo_pixels,
            "ai_mode": settings.ai_mode,
            "style_variant": settings.style_variant,
            "rank_comparables": settings.ai_rank_analogs,
            "pricing_strategy": "market",
        })
        store = build_artifact_store(settings.data_dir)
        processor = build_image_inspector(
            max_file_bytes=settings.max_photo_file_bytes,
            max_pixels=settings.max_photo_pixels,
        )
        async with AsyncExitStack() as async_stack:
            vision = None if settings.photos_only else await build_vision(
                settings, store, async_stack, UsageMeter(database.record_api_usage),
            )
            dispatcher = build_dispatcher(settings, database, store, processor, vision=vision)
            bot = await async_stack.enter_async_context(Bot(
                settings.telegram_bot_token.get_secret_value(),
                session=AiohttpSession(timeout=30),
            ).context())
            await verify_connection(bot)
            logger.info("bot_started")
            reminder_worker = None if settings.photos_only else asyncio.create_task(run_worker(
                bot, database, settings, settings.telegram_owner_id,
            ))
            try:
                await dispatcher.start_polling(bot, handle_as_tasks=False, close_bot_session=False)
            finally:
                if reminder_worker:
                    reminder_worker.cancel()
                    await asyncio.gather(reminder_worker, return_exceptions=True)
                logger.info("bot_stopped")


async def build_vision(
    settings: Settings, store: FileArtifactStore, stack: AsyncExitStack,
    meter: UsageMeter | None = None,
) -> Vision | None:
    settings.validate_ai_provider()
    if settings.ai_mode == "stub":
        return None
    processor = build_image_processor(
        max_file_bytes=settings.max_photo_file_bytes,
        max_pixels=settings.max_photo_pixels,
    )
    max_photos = max(MAX_BATCH_PHOTOS, settings.max_photo_files)
    if settings.ai_mode == "ollama":
        client = await stack.enter_async_context(ClientSession(
            timeout=ClientTimeout(total=90, connect=3), trust_env=False,
        ))
        return OllamaRecognizer(
            client, model=settings.ollama_model,
            images=VisionImages(store, processor, max_photos=max_photos, max_input_bytes=24 << 20),
        )
    if settings.ai_mode == "openrouter":
        vision = build_openrouter(
            api_key=settings.openrouter_api_key.get_secret_value(), model=settings.openrouter_model,
            originals=store, max_photos=max_photos, processor=processor,
            meter=meter,
        )
    else:
        vision = build_client(
            api_key=settings.openai_api_key.get_secret_value(), model=settings.openai_model,
            originals=store, max_photos=max_photos, processor=processor, attempts=1,
            meter=meter,
        )
    stack.push_async_callback(vision.close)
    return vision
