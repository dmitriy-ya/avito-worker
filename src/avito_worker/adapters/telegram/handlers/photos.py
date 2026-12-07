"""Preview saved photos and apply explicit photo controls for one item revision."""

from pathlib import Path
from uuid import UUID

from aiogram import F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaDocument,
    InputMediaPhoto,
    Message,
)
from aiohttp import ClientError
from pydantic import ValidationError

from avito_worker.adapters.images.pillow_processor import ImageOptions, build_image_processor
from avito_worker.adapters.images.service import PhotoStageError, PhotoStageService
from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import Database
from avito_worker.adapters.telegram.access import build_owner_guard
from avito_worker.adapters.telegram.handlers.intake import FinishedHandler
from avito_worker.config import Settings
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import Item, ItemStatus

_PREFIX = "photos:"
_BUTTONS = {"o": "Оригинал", "p": "С полями", "r": "Переработать"}
_OPTIONS = {"p": ImageOptions(), "r": ImageOptions(brightness=103, contrast=103)}
_MAX_ALBUM = 10


def _controls(item: Item) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(
            text=label, callback_data=f"{_PREFIX}{action}:{item.id.hex}:{item.revision}",
        )
        for action, label in _BUTTONS.items()
    ]])


def _resume_text(item_id: UUID) -> str:
    return f"/photos {item_id.hex}"


async def _send_media(message: Message, paths: list[Path], *, original: bool) -> None:
    for start in range(0, len(paths), _MAX_ALBUM):
        files = [FSInputFile(path) for path in paths[start : start + _MAX_ALBUM]]
        if len(files) == 1:
            if original:
                await message.answer_document(files[0])
            else:
                await message.answer_photo(files[0])
        elif original:
            await message.answer_media_group([InputMediaDocument(media=file) for file in files])
        else:
            await message.answer_media_group([InputMediaPhoto(media=file) for file in files])


def configure_photo_router(
    settings: Settings, db: Database, store: FileArtifactStore,
) -> tuple[Router, FinishedHandler]:
    router = Router(name="photos")
    guard = build_owner_guard(settings.telegram_owner_id)
    router.message.outer_middleware(guard)
    router.callback_query.outer_middleware(guard)
    processor = build_image_processor(
        max_file_bytes=settings.max_photo_file_bytes, max_pixels=settings.max_photo_pixels,
    )
    service = PhotoStageService(db, store, processor)

    async def find_item(owner_id: int, item_id: UUID) -> Item | None:
        try:
            item = await db.get(item_id)
        except KeyError:
            return None
        if item.owner_id == owner_id and item.status == ItemStatus.PROCESSING:
            return item
        return None

    async def show_previews(message: Message, item: Item, action: str | None = None) -> None:
        try:
            result = await service.apply(item, options=_OPTIONS.get(action), force=action == "r")
            paths = [store.resolve(photo.transform["preview_path"]) for photo in result.photos]
        except StaleRevisionError:
            await message.answer(f"Карточка изменилась. Откройте её снова: {_resume_text(item.id)}")
            return
        except (PhotoStageError, OSError, ValidationError):
            await message.answer(
                f"Не удалось подготовить фото. Чтобы повторить: {_resume_text(item.id)}"
            )
            return
        try:
            await _send_media(message, paths, original=False)
        except (TelegramAPIError, ClientError, OSError, TimeoutError):
            await message.answer(
                f"Telegram не подтвердил отправку всех фото. Чтобы открыть: {_resume_text(item.id)}"
            )
            return
        options = result.photos[0].transform["options"]
        brightness, contrast = options["brightness"], options["contrast"]
        correction = (
            f"Яркость {brightness}%, контраст {contrast}%."
            if (brightness, contrast) != (100, 100)
            else "Без коррекции яркости и контраста."
        )
        await message.answer(
            f"Квадратные фото готовы. {correction}\n{_resume_text(item.id)}",
            reply_markup=_controls(result),
        )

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
        await show_previews(message, item)

    @router.callback_query(F.data.startswith(_PREFIX))
    async def use_controls(callback: CallbackQuery) -> None:
        try:
            action, item_key, revision = callback.data.removeprefix(_PREFIX).split(":")
            item_id, expected_revision = UUID(hex=item_key), int(revision)
        except ValueError:
            await callback.answer("Кнопка устарела.")
            return
        item = await find_item(callback.from_user.id, item_id)
        if item is None or item.revision != expected_revision or action not in _BUTTONS:
            await callback.answer("Кнопка устарела.")
            return
        await callback.answer()
        message = callback.message
        if action != "o":
            await show_previews(message, item, action)
            return
        try:
            paths = [store.resolve(photo.original_path) for photo in item.photos]
            await _send_media(message, paths, original=True)
        except (TelegramAPIError, ClientError, OSError, TimeoutError):
            await message.answer("Не удалось подтвердить отправку всех оригиналов.")

    async def on_finished(message: Message, item: Item) -> None:
        await show_previews(message, item)

    return router, on_finished
