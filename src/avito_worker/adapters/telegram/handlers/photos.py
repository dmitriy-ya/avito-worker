"""Preview saved photos and apply explicit photo controls for one item revision."""

from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from pathlib import Path
from uuid import UUID

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputFile,
    InputMediaDocument,
    Message,
)
from aiohttp import ClientError

from avito_worker.adapters.images.photoroom import build_segmentation
from avito_worker.adapters.images.pillow_processor import build_image_processor
from avito_worker.adapters.images.service import PhotoStageService
from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import Database
from avito_worker.adapters.telegram.access import OwnerGuard
from avito_worker.application.api_usage import UsageMeter
from avito_worker.config import Settings
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import Item, ItemStatus

_PREFIX = "photos:"
_MAX_ALBUM = 10
_EDITABLE = {ItemStatus.PROCESSING, ItemStatus.NEEDS_INPUT, ItemStatus.PRELIMINARY}
PreviewHandler = Callable[[Message, Item, list[UUID] | None], Awaitable[Item | None]]
PhotoPreparer = Callable[[Item, list[UUID]], Awaitable[Item]]


class StoredPhoto(InputFile):
    def __init__(self, store: FileArtifactStore, path: str) -> None:
        super().__init__(filename=Path(path).name)
        self.store = store
        self.path = path

    async def read(self, bot: Bot) -> AsyncGenerator[bytes, None]:
        async with aclosing(self.store.stream(self.path, self.chunk_size)) as chunks:
            async for chunk in chunks:
                yield chunk


def _controls(item: Item) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(
            text="Оригинал", callback_data=f"{_PREFIX}o:{item.id.hex}:{item.revision}",
        ),
    ]])


def _resume_text(item_id: UUID) -> str:
    return f"/photos {item_id}"


async def send_photo_files(
    message: Message, store: FileArtifactStore, paths: list[str],
) -> None:
    for start in range(0, len(paths), _MAX_ALBUM):
        files = [StoredPhoto(store, path) for path in paths[start : start + _MAX_ALBUM]]
        if len(files) == 1:
            await message.answer_document(files[0])
        else:
            await message.answer_media_group([InputMediaDocument(media=file) for file in files])


def configure_photo_router(
    settings: Settings, db: Database, store: FileArtifactStore,
    guard: OwnerGuard, recognition_running: Callable[[UUID], bool],
) -> tuple[Router, PreviewHandler, PhotoPreparer]:
    router = Router(name="photos")
    router.message.outer_middleware(guard)
    router.callback_query.outer_middleware(guard)
    processor = build_image_processor(
        max_file_bytes=settings.max_photo_file_bytes, max_pixels=settings.max_photo_pixels,
    )
    service = PhotoStageService(
        db, store, processor,
        segmenter=build_segmentation(settings, UsageMeter(db.record_api_usage)),
    )

    async def find_item(owner_id: int, item_id: UUID) -> Item | None:
        try:
            item = await db.get(item_id)
        except KeyError:
            return None
        if (
            item.owner_id == owner_id and item.status in _EDITABLE and item.photos
            and await db.get_batch(owner_id, item_id) is None
        ):
            return item
        return None

    async def show_previews(
        message: Message, item: Item, photo_ids: list[UUID] | None = None,
        *, manual: bool = False,
    ) -> Item | None:
        if item.status == ItemStatus.PROCESSING and recognition_running(item.id):
            await message.answer(f"Идёт анализ вещи. Повторите после него: {_resume_text(item.id)}")
            return None
        try:
            result = await service.apply(item, tone_photo_ids=photo_ids)
            selected = set(photo_ids or [photo.id for photo in result.photos])
            paths = [
                photo.processed_path for photo in result.photos
                if photo.id in selected and photo.processed_path is not None
            ]
            if len(paths) != len(selected):
                raise RuntimeError("Missing export path")
        except StaleRevisionError:
            await message.answer(f"Карточка изменилась. Откройте её снова: {_resume_text(item.id)}")
            return
        except (RuntimeError, OSError, ValueError):
            await message.answer(
                f"Не удалось подготовить фото. Чтобы повторить: {_resume_text(item.id)}"
            )
            return
        try:
            await send_photo_files(message, store, paths)
        except (TelegramAPIError, ClientError, OSError, ValueError):
            await message.answer(
                "Telegram не подтвердил отправку всех фото. "
                f"Открыть снова: {_resume_text(item.id)}",
                reply_markup=_controls(result),
            )
            return None
        await message.answer(
            f"{len(paths)} фото обработаны",
            reply_markup=_controls(result) if manual else None,
        )
        return result

    @router.message(F.text, Command("photos"))
    async def resume(message: Message, command: CommandObject) -> None:
        try:
            item_id = UUID(command.args or "")
        except ValueError:
            await message.answer("Укажите идентификатор вещи: /photos <идентификатор>.")
            return
        item = await find_item(message.chat.id, item_id)
        if item is None:
            await message.answer("Карточка не найдена или сбор фото ещё не завершён.")
            return
        await show_previews(message, item, manual=True)

    @router.callback_query(F.data.startswith(_PREFIX))
    async def use_controls(callback: CallbackQuery) -> None:
        try:
            action, item_key, revision = callback.data.removeprefix(_PREFIX).split(":")
            item_id, expected_revision = UUID(hex=item_key), int(revision)
        except ValueError:
            await callback.answer("Кнопка устарела.")
            return
        item = await find_item(callback.from_user.id, item_id)
        if item is None or item.revision != expected_revision or action != "o":
            await callback.answer("Кнопка устарела.")
            return
        await callback.answer()
        message = callback.message
        try:
            paths = [photo.original_path for photo in item.photos]
            await send_photo_files(message, store, paths)
        except (TelegramAPIError, ClientError, OSError, ValueError):
            await message.answer("Не удалось подтвердить отправку всех оригиналов.")

    async def prepare(item: Item, photo_ids: list[UUID]) -> Item:
        return await service.apply(item, tone_photo_ids=photo_ids)

    return router, show_previews, prepare
