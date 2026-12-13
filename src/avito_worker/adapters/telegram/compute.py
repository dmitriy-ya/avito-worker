"""Durable preparation and explicit delivery boundary for the single polling owner."""

import asyncio
import logging
import shutil
import sqlite3
from functools import partial
from uuid import UUID

from aiogram import F
from aiogram.filters import Command
from aiogram.types import ErrorEvent, Message

from avito_worker.adapters.images.service import PhotoStageError
from avito_worker.adapters.storage.jobs import Jobs
from avito_worker.adapters.telegram.handlers import photos
from avito_worker.adapters.telegram.handlers.listings import recognition_problem
from avito_worker.application.operations import Timer, operation, peak_mib
from avito_worker.domain.errors import ProcessingError, StaleRevisionError, error_code
from avito_worker.domain.models import ItemStatus
from avito_worker.domain.recognition import RecognitionError

logger = logging.getLogger(__name__)


class OwnerChat:
    """Only store the owner's numeric ID in SQLite, never serialize a Telegram update."""

    def __init__(self, bot, owner):
        self.answer = partial(bot.send_message, owner)
        self.answer_document = partial(bot.send_document, owner)
        self.answer_media_group = partial(bot.send_media_group, owner)


class ComputeWorker:
    def __init__(self, db, store, service, settings):
        self.repo = Jobs(db, settings.telegram_owner_id)
        self.store = store
        self.service = service
        self.settings = settings
        self.listings = None
        self.task = None
        self.wake = asyncio.Event()

    async def start(self, bot, **kwargs):
        count = await asyncio.to_thread(self.repo.recover)
        if count:
            logger.info("job_recovered")
        self.task = asyncio.create_task(self.loop(bot), name="compute")

    async def shutdown(self, **kwargs):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        await self.service.close()

    async def loop(self, bot):
        recover = False
        while True:
            try:
                if recover:
                    await asyncio.to_thread(self.repo.recover)
                    recover = False
                self.wake.clear()
                await self.drain(bot)
                try:
                    await asyncio.wait_for(self.wake.wait(), 5)
                except TimeoutError:
                    pass
            except Exception:
                recover = True
                logger.exception("queue_failed")
                await asyncio.sleep(2)

    async def notify(self, bot):
        if self.task is None:
            # Direct dispatcher.feed_update without a polling lifecycle.
            await self.drain(bot)
        else:
            self.wake.set()

    async def submit(self, message, items, kind, *, frame=None, manual=False):
        keys = await asyncio.to_thread(self.repo.submit, items, kind, frame, manual)
        if not keys:
            await message.answer("Задание уже принято. Посмотреть состояние — /health.")
            return
        await self.notify(message.bot)

    async def transition(self, job, status, code=None, metrics=None):
        return await asyncio.to_thread(self.repo.transition, job, status, code, metrics)

    async def checked(self, job):
        item = await self.repo.db.get(UUID(job["item_id"]))
        if (
            item.owner_id != self.repo.owner
            or item.revision != job["revision"]
            or item.status
            not in {ItemStatus.PROCESSING, ItemStatus.NEEDS_INPUT, ItemStatus.PRELIMINARY}
        ):
            raise StaleRevisionError("Obsolete job")
        return item

    async def compute(self, job):
        item = await self.checked(job)
        if job["kind"] == "listing":
            if not self.listings:
                raise ProcessingError("model_unavailable")
            await self.listings.prepare(item)
        else:
            frame = (UUID(job["photo_id"]), job["frame"]) if job["photo_id"] else None
            await self.service.apply(item, frame=frame)

    async def prepare(self, job, chat):
        if job["status"] == "queued":
            job = await self.transition(job, "running")
        with operation(job["id"], job["attempts"], tracking=job["status"] == "running") as op:
            timer = Timer()
            try:
                if job["status"] == "running":
                    logger.info("job_started")
                    await self.compute(job)
                    job = await self.transition(job, "ready", metrics=timer.metrics())
                    op.tracking = False
                item = await self.checked(job)
                if job["kind"] == "listing":
                    paths = await self.listings.paths(item)
                else:
                    paths = [
                        p.processed_path
                        for p in item.photos
                        if not job["photo_id"] or str(p.id) == job["photo_id"]
                    ]
                    if not paths or not all(paths):
                        raise ProcessingError("file_missing")
                return job, paths
            except Exception as exc:
                code = error_code(exc)
                logger.exception("job_failed", extra={"result_code": code, **timer.metrics()})
                await self.transition(job, "failed", code, timer.metrics())
                hint = recognition_problem(RecognitionError(code), "Не удалось подготовить вещь.")
                if code == "model_unavailable" and isinstance(exc, PhotoStageError):
                    hint = "Проверьте файл весов BiRefNet General и AW_BIREFNET_WEIGHTS."
                if code == "not_implemented" and job["kind"] == "listing":
                    hint = "Для распознавания фото нужен настроенный режим AI."
                if code == "no_item_photos":
                    hint = "На фото не найдена вещь для объявления. Исходники сохранены."
                if code == "stale_revision":
                    hint = "Карточка изменилась. Откройте актуальную версию через /status."
                else:
                    hint += f" Код {code}. Повторить — /retry {job['id']}"
                if job["kind"] == "listing":
                    hint += f"\n/listing {job['item_id']}"
                try:
                    await chat.answer(hint)
                except Exception:
                    logger.exception("operation_failed")
                return None

    async def deliver(self, chat, job, paths):
        with operation(job["id"], job["attempts"]):
            try:
                item = await self.checked(job)
            except (KeyError, StaleRevisionError):
                await self.transition(job, "failed", "stale_revision")
                return
            job = await self.transition(job, "sending")
            try:
                if paths:
                    await photos.send_photo_files(chat, self.store, paths)
                if job["kind"] == "photos":
                    await photos.send_result(chat, self.service, item, paths, job["manual"])
                else:
                    await self.listings.show(chat, item, job["group_no"])
            except Exception:
                logger.exception("delivery_uncertain")
                await self.transition(job, "uncertain", "delivery_uncertain")
                return
            await self.transition(job, "succeeded")
            logger.info("job_completed")

    async def drain(self, bot):
        chat = OwnerChat(bot, self.repo.owner)
        while jobs := await asyncio.to_thread(self.repo.pending):
            ready = []
            for job in jobs:
                prepared = await self.prepare(job, chat)
                if prepared:
                    ready.append(prepared)
            total = sum(len(paths) for job, paths in ready if job["kind"] == "listing")
            if total:
                try:
                    await chat.answer(f"{total} фото обработаны")
                except Exception:
                    logger.exception("operation_failed")
            for job, paths in ready:
                await self.deliver(chat, job, paths)

    def report(self):
        counts, last, issues = self.repo.health()
        free = shutil.disk_usage(self.store.root).free / 2**30
        model = self.settings.background_mode
        if model == "birefnet" and not self.settings.birefnet_weights.is_file():
            model += " (нет файла весов)"
        lines = [
            "Состояние бота",
            f"SQLite OK · свободно {free:.1f} ГиБ",
            f"Фото {model} · AI {self.settings.ai_mode}",
            f"Пик памяти бота {peak_mib()} МиБ",
            "Обработчик " + ("остановлен" if self.task and self.task.done() else "работает"),
            f"В очереди {counts.get('queued', 0)} · выполняются {counts.get('running', 0)}",
            f"Готовы к выдаче {counts.get('ready', 0)} · отправляются {counts.get('sending', 0)}",
            f"Завершены {counts.get('succeeded', 0)} · ошибки {counts.get('failed', 0)} · "
            f"доставка не подтверждена {counts.get('uncertain', 0)}",
        ]
        if last:
            lines.append(
                f"Последнее вычисление {last['duration_ms'] / 1000:.2f} с · "
                f"CPU {(last['cpu_ms'] + last['child_cpu_ms']) / 1000:.2f} с · "
                f"пик модели {last['child_mib']} МиБ"
            )
        for job in issues:
            cmd = "photos" if job["kind"] == "photos" else "listing"
            lines.append(
                f"{job['id']} · {job['error_code'] or job['status']} · попытка {job['attempts']}"
            )
            if job["status"] == "uncertain":
                lines.append(f"Проверьте чат. Открыть — /{cmd} {job['item_id']}")
            elif (
                job["error_code"] == "stale_revision"
                or job["revision"] != job["current_revision"]
                or job["item_status"] not in {"processing", "preliminary", "needs_input"}
            ):
                lines.append("Карточка изменилась. Сверьте /status.")
            elif job["status"] == "failed":
                if job["error_code"] == "provider_uncertain":
                    lines.append("Повтор может снова списать средства у провайдера.")
                lines.append(f"/retry {job['id']}")
        return "\n".join(lines)


def register(dispatcher, router, worker):
    dispatcher.startup.register(worker.start)
    dispatcher.shutdown.register(worker.shutdown)

    @dispatcher.update.outer_middleware()
    async def trace_update(handler, event, data):
        with operation() as op:
            data["operation_id"] = op.id
            return await handler(event, data)

    @router.message(F.text, Command("health"))
    async def health(message):
        try:
            report = await asyncio.to_thread(worker.report)
        except (sqlite3.Error, OSError) as exc:
            code = error_code(exc)
            logger.exception("operation_failed", extra={"result_code": code})
            report = f"Хранилище недоступно · {code}. Проверьте диск и журнал бота."
        await message.answer(report)

    @router.message(F.text, Command("retry"))
    async def retry(message, command, event_update):
        key = await asyncio.to_thread(
            worker.repo.retry, (command.args or "").strip(), event_update.update_id
        )
        if key is None:
            await message.answer("Нет подходящего сбоя текущей версии. Проверьте /health.")
            return
        await worker.notify(message.bot)
        await message.answer(f"Повтор принят · {key}")

    @dispatcher.error()
    async def unexpected(event: ErrorEvent, operation_id=None):
        update = event.update
        query = update.callback_query
        message = query.message if query else update.message
        actor = query.from_user if query else getattr(message, "from_user", None)
        with operation(operation_id) as op:
            logger.error(
                "unhandled_update",
                exc_info=event.exception,
                extra={"result_code": error_code(event.exception)},
            )
            if (
                isinstance(message, Message)
                and actor
                and worker.repo.owner
                and message.chat.type == "private"
                and actor.id == message.chat.id == worker.repo.owner
            ):
                try:
                    await message.answer(f"Сбой операции {op.id}. Проверьте /health.")
                except Exception:
                    logger.exception("operation_failed")
        return True
