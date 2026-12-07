"""Show preliminary listing text and correlate size replies to an item revision."""

import asyncio
import logging
from uuid import UUID

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import ForceReply, Message

from avito_worker.application.preliminary import PreliminaryListings
from avito_worker.domain.errors import FeatureNotImplementedError, StaleRevisionError
from avito_worker.domain.models import Item, ItemStatus

logger = logging.getLogger(__name__)
_SIZE_PROMPT = "Введите размер"


class ListingMessages:
    def __init__(self, service: PreliminaryListings) -> None:
        self.service = service
        self.tasks: dict[UUID, asyncio.Task] = {}
        self.slots = asyncio.Semaphore(3)

    async def show(self, message: Message, item: Item, group: int | None = None) -> None:
        heading = f"Вещь {group}\n" if group is not None else ""
        if item.status == ItemStatus.NEEDS_INPUT:
            await message.answer(
                f"{_SIZE_PROMPT}\n{heading}ID вещи: {item.id}\nВерсия: {item.revision}\n"
                "Ответьте на это сообщение. Если размер неизвестен, напишите «не знаю».",
                reply_markup=ForceReply(input_field_placeholder=_SIZE_PROMPT),
            )
            return
        draft = await self.service.repo.get_preliminary_draft(item)
        if draft is None:
            await message.answer("Для этой карточки пока нет предварительного текста.")
            return
        await message.answer(
            f"{heading}Предварительный текст объявления\n\n"
            f"{draft.title}\n\n{draft.description}\n\n"
            f"Фото: {len(item.photos)} · Цена не рассчитана\n/listing {item.id}",
        )

    def start(self, message: Message, item: Item, group: int | None = None) -> None:
        if item.id in self.tasks:
            return

        async def process() -> None:
            async with self.slots:
                try:
                    current = await self.service.process(item)
                except FeatureNotImplementedError:
                    await message.answer(
                        f"Для распознавания фото нужен настроенный режим AI.\n/listing {item.id}",
                    )
                    return
                except (RuntimeError, StaleRevisionError, OSError):
                    await message.answer(
                        f"Подготовку вещи не удалось завершить. Повторить: /listing {item.id}",
                    )
                    return
                await self.show(message, current, group)

        task = asyncio.create_task(process())
        self.tasks[item.id] = task

        def forget(completed: asyncio.Task) -> None:
            self.tasks.pop(item.id, None)
            if not completed.cancelled() and completed.exception() is not None:
                logger.warning("preliminary_listing_task_failed")

        task.add_done_callback(forget)

    async def shutdown(self) -> None:
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def register(router: Router, messages: ListingMessages) -> None:
    service = messages.service
    router.shutdown.register(messages.shutdown)

    @router.message(F.text, Command("listing"))
    async def show_listing(message: Message, command: CommandObject) -> None:
        try:
            item_id = UUID(command.args or "")
        except ValueError:
            await message.answer("Укажите ID вещи: /listing <ID>.")
            return
        item = await service.find(message.chat.id, item_id)
        if item is None:
            await message.answer("Вещь не найдена.")
        elif item.status == ItemStatus.PROCESSING:
            await message.answer("Подготавливаю текст объявления.")
            messages.start(message, item)
        elif item.status in {ItemStatus.NEEDS_INPUT, ItemStatus.PRELIMINARY}:
            await messages.show(message, item)
        else:
            await message.answer("Подготовка текста для этой карточки недоступна.")

    @router.message(F.text, F.reply_to_message.text.startswith(f"{_SIZE_PROMPT}\n"))
    async def reply_with_size(message: Message) -> None:
        prompt = message.reply_to_message
        if prompt.from_user is None or prompt.from_user.id != message.bot.id:
            return
        try:
            item_id = UUID(next(
                line.removeprefix("ID вещи: ") for line in prompt.text.splitlines()
                if line.startswith("ID вещи: ")
            ))
            revision = int(next(
                line.removeprefix("Версия: ") for line in prompt.text.splitlines()
                if line.startswith("Версия: ")
            ))
        except (ValueError, StopIteration):
            return
        item = await service.find(message.chat.id, item_id)
        if item is None:
            return
        try:
            updated = await service.answer_size(item, revision, message.text)
        except StaleRevisionError:
            current = await service.find(message.chat.id, item_id)
            if current and current.status == ItemStatus.PRELIMINARY:
                await messages.show(message, current)
            else:
                await message.answer(f"Вопрос устарел. Откройте вещь: /listing {item.id}")
        except ValueError as error:
            await message.answer(str(error))
        else:
            await messages.show(message, updated)
