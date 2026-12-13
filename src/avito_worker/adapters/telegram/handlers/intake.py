"""Translate Telegram commands and files into intake operations."""

from collections.abc import Awaitable, Callable
from io import BytesIO
from uuid import UUID

from aiogram import F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    Update,
)
from aiohttp import ClientError

from avito_worker.application.intake import IncomingPhotoError, IntakeResult, IntakeService
from avito_worker.domain.models import Item, ItemStatus

_DONE_PREFIX = "intake:done:"
FinishedHandler = Callable[[Message, Item], Awaitable[None]]


class _BoundedDownload(BytesIO):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit

    def write(self, data: bytes) -> int:
        if self.tell() + len(data) > self.limit:
            raise IncomingPhotoError("Файл превышает ограничение размера.")
        return super().write(data)


def _done_keyboard(item: Item) -> InlineKeyboardMarkup:
    # The UUID identifies one collection. Photo writes advance the item revision while the
    # collection remains open, so the button targets the collection rather than a photo revision.
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Готово", callback_data=f"{_DONE_PREFIX}{item.id.hex}"),
            ]
        ]
    )


async def reply(message: Message, result: IntakeResult | None) -> None:
    if result is None:
        return
    keyboard = (
        _done_keyboard(result.item)
        if (result.item and result.item.status == ItemStatus.COLLECTING)
        else None
    )
    await message.answer(result.text, reply_markup=keyboard)


def register(
    router: Router,
    service: IntakeService,
    *,
    on_finished: FinishedHandler | None = None,
    on_batch_finished: FinishedHandler | None = None,
    quiet_single_finish: bool = False,
    photos_only: bool = False,
) -> None:
    @router.message(F.text, Command("status"))
    async def status_command(message: Message, event_update: Update) -> None:
        await reply(message, await service.status(message.chat.id, event_update.update_id))

    @router.message(F.text, Command("start", "help"))
    async def help_command(message: Message, event_update: Update) -> None:
        if photos_only:
            await message.answer(
                "Только фото. Отправьте /new, затем фото или альбом и нажмите «Готово». "
                "/health — состояние бота, /retry — повторить сбой. "
                "/status — ID, /photos ID — повторить, /cancel — отменить сбор."
            )
            return
        await reply(message, await service.help(message.chat.id, event_update.update_id))

    @router.message(F.text, Command("new", "batch"))
    async def new_command(message: Message, event_update: Update, command: CommandObject) -> None:
        if photos_only and command.command.lower() == "batch":
            await message.answer("В режиме фото отправьте /new и пришлите альбом.")
            return
        await reply(
            message,
            await service.new(
                message.chat.id,
                event_update.update_id,
                message.message_id,
                batch=command.command.lower() == "batch",
            ),
        )

    @router.message(F.text, Command("cancel"))
    async def cancel_command(message: Message, event_update: Update) -> None:
        await reply(
            message,
            await service.cancel(
                message.chat.id,
                event_update.update_id,
                message.message_id,
            ),
        )

    @router.message(F.photo | F.document)
    async def receive_photo(message: Message, event_update: Update) -> None:
        file = message.document or max(message.photo, key=lambda photo: photo.width * photo.height)

        async def fetch() -> bytes:
            with _BoundedDownload(service.max_file_bytes) as destination:
                try:
                    remote = await message.bot.get_file(file.file_id)
                    if not remote.file_path:
                        raise IncomingPhotoError(
                            "Telegram не предоставил файл. Пришлите его ещё раз."
                        )
                    if remote.file_size is not None and remote.file_size > service.max_file_bytes:
                        raise IncomingPhotoError("Файл превышает ограничение размера.")
                    await message.bot.download_file(
                        remote.file_path,
                        destination=destination,
                        timeout=30,
                    )
                except (TelegramAPIError, ClientError, OSError, TimeoutError):
                    raise IncomingPhotoError(
                        "Не удалось скачать фото. Отправьте его ещё раз."
                    ) from None
                return destination.getvalue()

        await reply(
            message,
            await service.photo(
                message.chat.id,
                event_update.update_id,
                message.message_id,
                message.media_group_id,
                file.file_size,
                fetch,
            ),
        )

    @router.callback_query(F.data.startswith(_DONE_PREFIX))
    async def finish_collection(callback: CallbackQuery, event_update: Update) -> None:
        try:
            item_id = UUID(hex=callback.data.removeprefix(_DONE_PREFIX))
        except ValueError:
            await callback.answer("Кнопка устарела.")
            return
        result = await service.finish(callback.from_user.id, event_update.update_id, item_id)
        await callback.answer()
        if result is None:
            return
        finished_handler = on_batch_finished if result.batch else on_finished
        if result.finished and finished_handler is None:
            await callback.message.answer(f"{result.text} Подготовка объявления пока недоступна.")
            return
        if not (quiet_single_finish and result.finished and not result.batch):
            await reply(callback.message, result)
        if result.finished and result.item is not None and finished_handler is not None:
            await finished_handler(callback.message, result.item)
