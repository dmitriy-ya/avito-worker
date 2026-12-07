"""Telegram controls for reviewing, editing and confirming a photo batch."""

import logging
from collections.abc import Awaitable, Callable
from uuid import UUID

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from avito_worker.adapters.telegram.handlers import intake
from avito_worker.adapters.telegram.handlers.listings import ListingMessages, recognition_problem
from avito_worker.application.batches import BatchService
from avito_worker.domain.batches import Batch
from avito_worker.domain.errors import FeatureNotImplementedError, StaleRevisionError
from avito_worker.domain.models import Item, ItemStatus
from avito_worker.domain.recognition import RecognitionError

_CONFIRM_PREFIX = "batch:confirm:"
logger = logging.getLogger(__name__)
SheetRenderer = Callable[[Batch, Item], Awaitable[bytes]]


def register(
    router: Router, service: BatchService, listings: ListingMessages, render_sheet: SheetRenderer,
) -> intake.FinishedHandler:
    async def show_layout(message: Message, batch: Batch, source: Item) -> None:
        try:
            image = await render_sheet(batch, source)
        except (OSError, ValueError):
            await message.answer("Не удалось открыть лист проверки. Повторить: /batch_status")
            return
        markup = None
        if batch.groups and not batch.unassigned:
            markup = InlineKeyboardMarkup(inline_keyboard=[[
                InlineKeyboardButton(
                    text="Подтвердить все группы",
                    callback_data=f"{_CONFIRM_PREFIX}{batch.item_id.hex}:{batch.revision}",
                ),
            ]])
        await message.answer_photo(
            BufferedInputFile(image, filename="groups.jpg"),
            caption=(
                f"Партия {batch.item_id} · версия {batch.revision}\n\n"
                f"Вещей: {len(batch.groups)} · Фото без группы (G0): {len(batch.unassigned)}\n"
                f"Исключено (X): {len(batch.excluded)}\n"
                "На листе # — номер фото, G — номер вещи.\n\n"
                "Ответьте на этот лист командой /batch_move 4 2, чтобы перенести фото №4 "
                "в группу G2. Вместо 2 можно указать new для новой вещи или 0, "
                "чтобы отложить фото, или skip, чтобы исключить его.\n"
                "/batch_merge 2 1 объединит G2 с G1."
            ),
            reply_markup=markup,
        )

    async def resume(message: Message, batch: Batch, source: Item) -> None:
        if source.status == ItemStatus.ARCHIVED:
            await message.answer(f"Сбор партии отменён. Фото: {len(source.photos)}.")
            return
        if source.status == ItemStatus.COLLECTING:
            await intake.reply(message, intake.IntakeResult(
                f"Идёт сбор партии. Фото: {len(source.photos)}.", source,
            ))
            return
        if batch.children:
            statuses = {
                ItemStatus.PROCESSING: "в обработке",
                ItemStatus.NEEDS_INPUT: "нужны размер или состояние",
                ItemStatus.PRELIMINARY: "готово к уточнению или подтверждению",
                ItemStatus.QUEUED: "в очереди",
                ItemStatus.PUBLISHED: "опубликована",
            }
            lines = [f"Партия {batch.item_id}"]
            pending = []
            for group, item_id in sorted(batch.children.items()):
                item = await service.repo.get(item_id)
                lines.append(
                    f"Вещь {group} · {statuses.get(item.status, 'карточка сохранена')}\n"
                    f"/listing {item.id}",
                )
                if item.status == ItemStatus.PROCESSING:
                    pending.append((group, item))
            await message.answer("\n".join(lines))
            listings.start_many(message, pending)
            return
        try:
            if batch.proposal is None and service.grouper is not None:
                await message.answer("Распределяю фото по вещам.")
            batch = await service.propose(batch, source)
        except FeatureNotImplementedError:
            await message.answer(
                "Фото сохранены. Для группировки нужен настроенный режим AI. "
                "После настройки откройте /batch_status.",
            )
        except RecognitionError as error:
            logger.warning("batch_recognition_failed", extra={"result_code": error.code})
            reason = recognition_problem(error, "Не удалось распределить фото.")
            await message.answer(f"{reason} Повторить: /batch_status")
        except StaleRevisionError:
            await message.answer("Не удалось распределить фото. Повторить: /batch_status")
        else:
            logger.info("batch_recognition_completed")
            await show_layout(message, batch, source)

    @router.message(F.text, Command("batch_status"))
    async def batch_status(message: Message, command: CommandObject) -> None:
        try:
            item_id = UUID(command.args) if command.args else None
        except ValueError:
            await message.answer("Укажите ID партии: /batch_status <ID>.")
            return
        found = await service.find(message.chat.id, item_id)
        if found is None:
            await message.answer("Партия не найдена. Для новой партии отправьте /batch.")
            return
        await resume(message, *found)

    @router.message(F.text, Command("batch_move", "batch_merge"))
    async def edit(message: Message, command: CommandObject) -> None:
        original = message.reply_to_message
        try:
            if original is None or original.from_user is None:
                raise ValueError
            if original.from_user.id != message.bot.id or not original.caption:
                raise ValueError
            batch_key, version = original.caption.splitlines()[0].removeprefix("Партия ").split(
                " · версия ",
            )
            batch_id, revision = UUID(batch_key), int(version)
            origin, destination = (command.args or "").split()
            origin_number = int(origin)
            if destination == "new":
                destination_number = None
            else:
                destination_number = -1 if destination == "skip" else int(destination)
            if command.command.lower() == "batch_merge" and destination_number is None:
                raise ValueError
        except ValueError:
            await message.answer("Ответьте на лист проверки командой /batch_move или /batch_merge.")
            return
        found = await service.find(message.chat.id, batch_id)
        if found is None or found[0].revision != revision:
            await message.answer(f"Лист устарел. Откройте /batch_status {batch_id}")
            return
        batch, source = found
        try:
            if command.command.lower() == "batch_move":
                batch = await service.move(batch, origin_number, destination_number)
            else:
                batch = await service.merge(batch, origin_number, destination_number)
        except StaleRevisionError:
            await message.answer(f"Лист устарел. Откройте /batch_status {batch_id}")
        except ValueError as error:
            await message.answer(str(error))
        else:
            await show_layout(message, batch, source)

    @router.callback_query(F.data.startswith(_CONFIRM_PREFIX))
    async def confirm(callback: CallbackQuery) -> None:
        try:
            key, version = callback.data.removeprefix(_CONFIRM_PREFIX).split(":")
            item_id, revision = UUID(hex=key), int(version)
        except ValueError:
            await callback.answer("Кнопка устарела.")
            return
        found = await service.find(callback.from_user.id, item_id)
        if found is None:
            await callback.answer("Партия не найдена.")
            return
        batch, source = found
        if batch.revision != revision or batch.children:
            await callback.answer("Лист устарел. Откройте /batch_status.")
            return
        await callback.answer()
        try:
            confirmed = await service.confirm(batch, source, revision)
        except StaleRevisionError:
            await callback.message.answer(f"Лист устарел. Откройте /batch_status {item_id}")
        except ValueError as error:
            await callback.message.answer(str(error))
        except OSError:
            await callback.message.answer(f"Не удалось сохранить группы. /batch_status {item_id}")
        else:
            await callback.message.answer(
                f"Подтверждено вещей: {len(confirmed.children)}. "
                f"Проверяю фото каждой вещи.\n/batch_status {item_id}",
            )
            items = [
                (group, await service.repo.get(child_id))
                for group, child_id in sorted(confirmed.children.items())
            ]
            listings.start_many(callback.message, items)

    async def on_finished(message: Message, item: Item) -> None:
        found = await service.find(message.chat.id, item.id)
        if found is not None:
            await resume(message, *found)

    return on_finished
