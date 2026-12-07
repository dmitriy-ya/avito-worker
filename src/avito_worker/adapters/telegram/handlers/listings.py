"""Show preliminary listing text and correlate size replies to an item revision."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from uuid import UUID

from aiogram import F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    CallbackQuery,
    ForceReply,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    Message,
)
from aiohttp import ClientError

from avito_worker.application.manual_market import ManualMarket, parse_costs, parse_quotes
from avito_worker.application.ports import ComparableRanker, MarketSearch
from avito_worker.application.preliminary import PreliminaryListings, listing_with_price
from avito_worker.application.queue import QueuePolicy
from avito_worker.application.stages.comparables import ComparableSearch
from avito_worker.domain.errors import FeatureNotImplementedError, StaleRevisionError
from avito_worker.domain.models import Item, ItemStatus
from avito_worker.domain.recognition import FactField, RecognitionError

logger = logging.getLogger(__name__)
_PROMPTS = {FactField.SIZE: "Введите размер", FactField.CONDITION: "Опишите состояние"}
_PRICE_PROMPT = "Введите цену"
_EDIT_PROMPT = "Опишите, что изменить"
_ACTION_PREFIX = "list:"
PreparePhotos = Callable[[Item, list[UUID]], Awaitable[Item]]
SendFiles = Callable[[Message, list[str]], Awaitable[None]]

_PROVIDER_ERRORS = {
    "insufficient_credits": "Недостаточно кредитов OpenRouter. Проверьте баланс и лимит ключа.",
    "invalid_credentials": "OpenRouter отклонил ключ. Проверьте его и перезапустите бота.",
    "rate_limited": "OpenRouter ограничил частоту запросов. Повторите чуть позже.",
    "provider_timeout_or_connection": "Сервис распознавания не ответил вовремя.",
    "provider_rejected_request": "Сервис отклонил запрос. Проверьте настройки модели.",
}


def recognition_problem(error: RecognitionError, default: str) -> str:
    return _PROVIDER_ERRORS.get(error.code, default)


def _prompt_context(prompt: Message, bot_id: int) -> tuple[UUID, int]:
    if prompt.from_user is None or prompt.from_user.id != bot_id or not prompt.text:
        raise ValueError("Invalid listing prompt")
    lines = prompt.text.splitlines()
    item_id = next((line.removeprefix("ID вещи: ") for line in lines
                    if line.startswith("ID вещи: ")), "")
    revision = next((line.removeprefix("Версия: ") for line in lines
                     if line.startswith("Версия: ")), "")
    return UUID(item_id), int(revision)


class ListingMessages:
    def __init__(
        self, service: PreliminaryListings, policy: QueuePolicy,
        prepare_photos: PreparePhotos, send_files: SendFiles,
    ) -> None:
        self.service = service
        self.policy = policy
        self.tasks: dict[UUID, asyncio.Task] = {}
        self.slots = asyncio.Semaphore(3)
        self.prepare_photos = prepare_photos
        self.send_files = send_files
        self.market = ManualMarket(service.repo, service.artifacts)
        self.search: ComparableSearch | None = None

    async def ask_price(self, message: Message, item: Item, heading: str) -> None:
        async def recommend():
            try:
                cached = await self.market.current_price(item)
                if cached is not None or self.search is None:
                    return cached
                offers = await self.search.find(item)
                return await self.market.price(item, offers)
            except StaleRevisionError:
                raise
            except (RuntimeError, ValueError, OSError):
                return None

        async def prepare_copy():
            try:
                return await self.service.prepare_styled_copy(item)
            except StaleRevisionError:
                raise
            except (RuntimeError, ValueError, OSError):
                return None

        try:
            proposal, copy = await asyncio.gather(recommend(), prepare_copy())
            if copy is not None:
                item = await self.service.save_styled_copy(item, copy)
        except StaleRevisionError:
            await message.answer(f"Карточка изменилась. Откройте /listing {item.id}")
            return
        prompt = _PRICE_PROMPT
        if proposal and proposal.recommended is not None:
            prompt = f"{prompt} (рекомендуемая - {proposal.recommended:f} ₽)"
        await message.answer(
            f"{prompt}\n{heading}ID вещи: {item.id}\nВерсия: {item.revision}\n"
            "Ответьте на это сообщение ценой в рублях.",
            reply_markup=ForceReply(input_field_placeholder=_PRICE_PROMPT),
        )

    async def show(self, message: Message, item: Item, group: int | None = None) -> None:
        draft = await self.service.repo.get_preliminary_draft(item)
        if draft is None:
            await message.answer("Для этой карточки пока нет предварительного текста.")
            return
        heading = f"Вещь {group}\n" if group is not None else ""
        if draft.detail_step == "price":
            await self.ask_price(message, item, heading)
            return
        if draft.detail_step is not None:
            field = FactField(draft.detail_step)
            prompt = _PROMPTS[field]
            size = item.facts.get(FactField.SIZE)
            hint = ""
            if field == FactField.SIZE and size and size.value and not size.confirmed_by_user:
                hint = f"Размер по бирке: {size.value}.\n"
            await message.answer(
                f"{prompt}\n{heading}ID вещи: {item.id}\nВерсия: {item.revision}\n{hint}"
                "Ответьте на это сообщение. Можно написать «не знаю».",
                reply_markup=ForceReply(input_field_placeholder=prompt),
            )
            return

        ref = f"{item.id.hex}:{item.revision}"
        await message.answer(
            f"{heading}{draft.title}\n{listing_with_price(draft.description, draft.price)}",
            reply_markup=InlineKeyboardMarkup(inline_keyboard=[[
                InlineKeyboardButton(text="Уточнить", callback_data=f"{_ACTION_PREFIX}u:{ref}"),
                InlineKeyboardButton(
                    text="Редактировать", callback_data=f"{_ACTION_PREFIX}e:{ref}",
                ),
            ]]),
        )
        if draft.is_ready(item.facts):
            await message.answer(
                "Подтвердить и добавить в очередь?",
                reply_markup=InlineKeyboardMarkup(inline_keyboard=[[
                    InlineKeyboardButton(text="Да", callback_data=f"{_ACTION_PREFIX}a:{ref}"),
                ]]),
            )

    async def deliver(self, message: Message, items: list[tuple[int | None, Item]]) -> None:
        ready: list[tuple[int | None, Item, list[str]]] = []
        for group, item in items:
            try:
                original_ids = [photo.id for photo in item.photos]
                if item.status == ItemStatus.PROCESSING and original_ids:
                    item = await self.prepare_photos(item, original_ids)
                current = await self.service.process(item)
                draft = await self.service.repo.get_preliminary_draft(current)
                if draft is None:
                    raise RuntimeError("Missing draft")
                if draft.detail_step:
                    await self.show(message, current, group)
                    continue
                if original_ids == draft.photo_ids and all(
                    photo.processed_path for photo in current.photos
                ):
                    prepared = current
                else:
                    prepared = await self.prepare_photos(current, draft.photo_ids)
                by_id = {photo.id: photo.processed_path for photo in prepared.photos}
                paths = [by_id.get(photo_id) for photo_id in draft.photo_ids]
                if not all(paths):
                    raise RuntimeError("Missing export path")
                ready.append((group, prepared, [path for path in paths if path]))
            except FeatureNotImplementedError:
                await message.answer(
                    f"Для распознавания фото нужен настроенный режим AI.\n/listing {item.id}",
                )
            except RecognitionError as error:
                reason = recognition_problem(error, "Подготовку вещи не удалось завершить.")
                if error.code == "no_item_photos":
                    reason = "На фото не найдена вещь для объявления. Исходники сохранены."
                await message.answer(f"{reason}\nПовторить: /listing {item.id}")
            except (RuntimeError, ValueError, OSError):
                await message.answer(
                    f"Подготовку вещи не удалось завершить. Повторить: /listing {item.id}",
                )
        if not ready:
            return

        logger.info("listing_cards_prepared")
        await message.answer(f"{sum(len(paths) for _, _, paths in ready)} фото обработаны")
        for group, item, paths in ready:
            try:
                await self.send_files(message, paths)
            except (TelegramAPIError, ClientError, OSError, ValueError):
                logger.warning("listing_photo_delivery_failed")
                await message.answer(f"Не удалось отправить фото. Повторить: /listing {item.id}")
                continue
            await self.show(message, item, group)

    def start(self, message: Message, item: Item, group: int | None = None) -> None:
        self.start_many(message, [(group, item)])

    def start_many(self, message: Message, items: list[tuple[int | None, Item]]) -> None:
        pending = [(group, item) for group, item in items if item.id not in self.tasks]
        if not pending:
            return

        async def process() -> None:
            async with self.slots:
                await self.deliver(message, pending)

        task = asyncio.create_task(process())
        for _, item in pending:
            self.tasks[item.id] = task

        def forget(completed: asyncio.Task) -> None:
            for _, item in pending:
                self.tasks.pop(item.id, None)
            if not completed.cancelled() and completed.exception() is not None:
                logger.warning("preliminary_listing_task_failed")

        task.add_done_callback(forget)

    async def shutdown(self) -> None:
        tasks = set(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def register(
    router: Router, messages: ListingMessages, provider: MarketSearch | None = None,
    ranker: ComparableRanker | None = None,
) -> None:
    service = messages.service
    market = messages.market
    search = ComparableSearch(
        service.repo, service.artifacts, provider, ranker,
    ) if provider else None
    messages.search = search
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
            messages.start(message, await service.resume_legacy(item))
        elif item.status == ItemStatus.QUEUED:
            await message.answer("Объявление сохранено в очереди напоминаний. Открыть /queue.")
        elif item.status == ItemStatus.PUBLISHED:
            await message.answer("Объявление отмечено как опубликованное.")
        else:
            await message.answer("Подготовка текста для этой карточки недоступна.")

    @router.callback_query(F.data.startswith(_ACTION_PREFIX))
    async def listing_action(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message):
            await callback.answer("Откройте объявление заново.")
            return
        try:
            action, key, revision_text = callback.data.removeprefix(_ACTION_PREFIX).split(":")
            item_id, revision = UUID(key), int(revision_text)
            if action not in {"a", "e", "u"}:
                raise ValueError
        except ValueError:
            await callback.answer("Откройте объявление заново.")
            return
        await callback.answer()
        message = callback.message
        try:
            if action == "a":
                entry = await service.repo.approve_listing(
                    callback.from_user.id, item_id, revision, datetime.now(UTC), messages.policy,
                )
                slot = entry.scheduled_at.astimezone(messages.policy.timezone)
                logger.info("listing_queued")
                await message.answer(f"Объявление в очереди. Слот — {slot:%d.%m %H:%M}.\n/queue")
                return
            item = await service.find(callback.from_user.id, item_id)
            if item is None or item.status != ItemStatus.PRELIMINARY or item.revision != revision:
                raise StaleRevisionError("Listing changed")
            if action == "u":
                updated = await service.begin_details(item, revision)
                await messages.show(message, updated)
                return
            if service.editor is None:
                await message.answer("Для редактирования нужен режим OpenRouter или OpenAI.")
                return
            await message.answer(
                f"{_EDIT_PROMPT}\nID вещи: {item.id}\nВерсия: {item.revision}\n"
                "Ответьте на это сообщение. Я переделаю заголовок и основной текст.",
                reply_markup=ForceReply(input_field_placeholder=_EDIT_PROMPT),
            )
        except (StaleRevisionError, KeyError):
            await message.answer(f"Объявление изменилось. Откройте /listing {item_id}")
        except ValueError as error:
            await message.answer(str(error))
        except OSError:
            await message.answer("Не удалось сохранить объявление. Повторите подтверждение.")

    @router.message(F.text, F.reply_to_message.text.startswith(f"{_EDIT_PROMPT}\n"))
    async def reply_to_edit(message: Message) -> None:
        try:
            item_id, revision = _prompt_context(message.reply_to_message, message.bot.id)
        except ValueError:
            return
        item = await service.find(message.chat.id, item_id)
        if item is None:
            return
        try:
            changed = await service.revise(item, revision, message.text)
        except StaleRevisionError:
            await message.answer(f"Объявление изменилось. Откройте /listing {item.id}")
        except ValueError as error:
            await message.answer(str(error))
        except FeatureNotImplementedError as error:
            await message.answer(str(error))
        except (RuntimeError, OSError):
            await message.answer("Не удалось переделать текст. Повторите ответ с правкой.")
        else:
            await messages.show(message, changed)

    @router.message(F.text, Command("price"))
    async def manual_price(message: Message, command: CommandObject) -> None:
        try:
            key, raw = (command.args or "").split()
            item_id, price = UUID(key), Decimal(raw.replace(",", "."))
        except (ValueError, InvalidOperation):
            await message.answer("Укажите цену в рублях: /price <ID вещи> 2500")
            return
        item = await service.find(message.chat.id, item_id)
        if item is None:
            await message.answer("Вещь не найдена.")
            return
        try:
            changed = await service.set_manual_price(item, price)
        except StaleRevisionError:
            await message.answer(f"Карточка изменилась. Откройте /listing {item.id}")
        except ValueError as error:
            await message.answer(str(error))
        else:
            await messages.show(message, changed)

    @router.message(F.text, Command("correct"))
    async def correct_fact(message: Message, command: CommandObject) -> None:
        try:
            key, raw_field, value = (command.args or "").split(maxsplit=2)
            item_id, field = UUID(key), FactField(raw_field.casefold())
        except ValueError:
            await message.answer(
                "Укажите ID, поле size, condition, type, brand, color или material и новый ответ.\n"
                "Например: /correct <ID вещи> size M",
            )
            return
        item = await service.find(message.chat.id, item_id)
        if item is None:
            await message.answer("Вещь не найдена.")
            return
        try:
            changed = await service.correct(item, field, value)
        except StaleRevisionError:
            await message.answer(f"Карточка изменилась. Откройте /listing {item.id}")
        except ValueError as error:
            await message.answer(str(error))
        except OSError:
            await message.answer("Не удалось сохранить исправление. Повторите /correct.")
        else:
            await messages.show(message, changed)

    @router.message(F.text, Command("estimate"))
    async def estimate(message: Message, command: CommandObject) -> None:
        lines = (command.args or "").splitlines()
        try:
            item_id = UUID(lines[0].strip())
        except (ValueError, IndexError):
            await message.answer(
                "Поиск аналогов: /estimate <ID вещи>\n"
                "Для ручной оценки добавьте строки в формате «цена HTTPS-ссылка».",
            )
            return
        item = await service.find(message.chat.id, item_id)
        if item is None:
            await message.answer("Вещь не найдена.")
            return
        try:
            quote_lines = [line.strip() for line in lines[1:] if line.strip()]
            costs = None
            if quote_lines and quote_lines[0].split()[0].casefold() == "расходы":
                costs = parse_costs(quote_lines.pop(0))
            automatic = not quote_lines
            if automatic:
                if search is None:
                    await message.answer(
                        "Автопоиск аналогов не настроен. Добавьте к /estimate "
                        "строки с ценами и ссылками или выберите цену через /price.",
                    )
                    return
                try:
                    offers = await search.find(item)
                except (RuntimeError, OSError):
                    await message.answer(
                        "Поиск аналогов временно недоступен. Повторите /estimate, "
                        "добавьте свои аналоги или укажите цену через /price.",
                    )
                    return
            else:
                offers = parse_quotes(quote_lines)
            proposal = await market.price(item, offers, costs)
        except StaleRevisionError:
            await message.answer(f"Карточка изменилась. Откройте /listing {item.id}")
        except ValueError as error:
            await message.answer(str(error))
        except (RuntimeError, OSError):
            await message.answer("Не удалось сохранить оценку. Повторите /estimate.")
        else:
            result = [proposal.rationale]
            if proposal.recommended is not None:
                result[:0] = [
                    f"Оценка — {proposal.recommended:f} ₽",
                    f"Диапазон — {proposal.lower:f}–{proposal.upper:f} ₽",
                ]
            minimum = proposal.minimum_acceptable
            if minimum is not None:
                result.append(f"Минимум с учётом расходов и целевой прибыли — {minimum:f} ₽")
                if proposal.upper is not None and minimum > proposal.upper:
                    result.append("Рыночный диапазон ниже вашего минимума.")
                elif proposal.recommended is not None and minimum > proposal.recommended:
                    result.append("Рекомендованная цена ниже вашего минимума.")
            if proposal.recommended is None and automatic:
                result.append(f"В поисковых фрагментах найдено аналогов с ценой: {len(offers)}.")
            result.append(f"Указать цену вручную: /price {item.id} <цена>")
            if automatic and offers:
                result.append("Цены из поисковой выдачи могут устареть. Проверьте объявления.")
                included = set(proposal.evidence_urls)
                examples = [offer for offer in offers if offer.url in included or not included]
                result.extend(f"{offer.price:f} ₽ — {offer.url}" for offer in examples[:5])
            await message.answer(
                "\n".join(result), link_preview_options=LinkPreviewOptions(is_disabled=True),
            )
            draft = await service.repo.get_preliminary_draft(item)
            if draft is not None and draft.detail_step == "price":
                await messages.ask_price(message, item, "")

    @router.message(F.text, F.reply_to_message.text.startswith(_PRICE_PROMPT))
    async def reply_to_price(message: Message) -> None:
        try:
            item_id, revision = _prompt_context(message.reply_to_message, message.bot.id)
        except ValueError:
            return
        item = await service.find(message.chat.id, item_id)
        if item is None:
            return
        try:
            price = Decimal(message.text.strip().replace(",", "."))
            updated = await service.set_manual_price(item, price, revision=revision)
        except StaleRevisionError:
            await message.answer(f"Вопрос о цене устарел. Откройте /listing {item.id}")
        except (ValueError, InvalidOperation):
            await message.answer("Ответьте на вопрос о цене положительной суммой в рублях.")
        except OSError:
            await message.answer("Не удалось сохранить цену. Повторите ответ на вопрос.")
        else:
            await messages.show(message, updated)

    @router.message(F.text, F.reply_to_message.text.startswith(
        tuple(f"{prompt}\n" for prompt in _PROMPTS.values()),
    ))
    async def reply_to_listing_question(message: Message) -> None:
        prompt = message.reply_to_message
        try:
            item_id, revision = _prompt_context(prompt, message.bot.id)
            field = next(field for field, text in _PROMPTS.items()
                         if prompt.text.splitlines()[0] == text)
        except (ValueError, StopIteration):
            return
        item = await service.find(message.chat.id, item_id)
        if item is None:
            return
        try:
            updated = await service.answer(item, revision, field, message.text)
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
