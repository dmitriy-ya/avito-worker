"""Owner-only publication queue and manual publication confirmation."""

from datetime import UTC, datetime
from uuid import UUID
from zoneinfo import ZoneInfo

from aiogram import F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from aiohttp import ClientError

from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.telegram.handlers.photos import send_photo_files
from avito_worker.application.preliminary import listing_with_price
from avito_worker.application.queue import QueueRepository
from avito_worker.domain.errors import StaleRevisionError

_PAGE_SIZE = 8
_PREFIX = "queue:"


def _remove_button(queue_id: UUID) -> InlineKeyboardButton:
    return InlineKeyboardButton(text="Убрать", callback_data=f"{_PREFIX}r:{queue_id.hex}")


def _published_button(queue_id: UUID) -> InlineKeyboardButton:
    return InlineKeyboardButton(text="Опубликовано", callback_data=f"{_PREFIX}p:{queue_id.hex}")


def register(
    router: Router, queue_repo: QueueRepository, store: FileArtifactStore, timezone: ZoneInfo,
) -> None:
    @router.message(F.text, Command("queue"))
    async def show_queue(message: Message, command: CommandObject) -> None:
        raw = (command.args or "1").strip()
        if not raw.isascii() or not raw.isdecimal() or len(raw) > 5 or int(raw) < 1:
            await message.answer("Откройте /queue или укажите номер страницы, например /queue 2.")
            return
        page = int(raw)
        first = (page - 1) * _PAGE_SIZE
        rows = await queue_repo.list_active_queue(
            message.chat.id, offset=first, limit=_PAGE_SIZE + 1,
        )
        if not rows:
            text = "Очередь пуста." if page == 1 else "Страница пуста. Откройте /queue."
            await message.answer(text)
            return
        heading = "Очередь" if page == 1 else f"Очередь · страница {page}"
        lines, buttons = [heading], []
        previous_day = None
        for number, row in enumerate(rows[:_PAGE_SIZE], start=first + 1):
            scheduled = row.scheduled_at.astimezone(timezone)
            if scheduled.date() != previous_day:
                lines += ["", f"{scheduled:%d.%m.%Y}"]
                previous_day = scheduled.date()
            title = " ".join(row.title.split())[:120]
            lines.append(f"{number}. {scheduled:%H:%M} · {title} · {row.price:f} ₽")
            buttons.append([
                InlineKeyboardButton(
                    text=f"Открыть №{number}", callback_data=f"{_PREFIX}o:{row.queue_id.hex}",
                ),
                _published_button(row.queue_id),
                _remove_button(row.queue_id),
            ])
        if page > 1:
            lines += ["", f"Назад: /queue {page - 1}"]
        if len(rows) > _PAGE_SIZE:
            lines += ["", f"Дальше: /queue {page + 1}"]
        await message.answer(
            "\n".join(lines), reply_markup=InlineKeyboardMarkup(inline_keyboard=buttons),
        )

    @router.callback_query(F.data.startswith(_PREFIX))
    async def queue_action(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message):
            await callback.answer("Откройте /queue.")
            return
        try:
            action, key = callback.data.removeprefix(_PREFIX).split(":")
            if action not in {"o", "p", "r"}:
                raise ValueError
            queue_id = UUID(key)
        except ValueError:
            await callback.answer("Откройте /queue.")
            return
        await callback.answer()
        message = callback.message
        try:
            if action == "r":
                await queue_repo.remove_from_queue(
                    callback.from_user.id, queue_id, datetime.now(UTC),
                )
                await message.answer("Объявление убрано из очереди. Черновик сохранён.")
            elif action == "p":
                record = await queue_repo.mark_published(
                    callback.from_user.id, queue_id, datetime.now(UTC),
                )
                when = record.published_at.astimezone(timezone)
                await message.answer(
                    f"Отмечено как опубликованное · {when:%d.%m.%Y %H:%M}\n"
                    f"{record.title}\nЦена объявления — {record.asking_price:f} ₽",
                )
            else:
                draft, paths = await queue_repo.queued_package(callback.from_user.id, queue_id)
                await send_photo_files(message, store, paths)
                await message.answer(
                    f"{draft.title}\n{listing_with_price(draft.description, draft.price)}",
                    reply_markup=InlineKeyboardMarkup(
                        inline_keyboard=[[_published_button(queue_id), _remove_button(queue_id)]],
                    ),
                )
        except StaleRevisionError:
            await message.answer("Объявление больше не в очереди. Откройте /queue.")
        except (OSError, TelegramAPIError, ClientError):
            text = (
                "Не удалось показать объявление. Откройте /queue и повторите."
                if action == "o" else "Проверьте результат в /queue."
            )
            await message.answer(text)
