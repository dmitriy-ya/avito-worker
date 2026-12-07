"""Background Telegram delivery for persisted reminders."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramRetryAfter

from avito_worker.application.reminders import ReminderRejected, ReminderRepository, dispatch_due
from avito_worker.config import Settings

logger = logging.getLogger(__name__)


async def run_worker(bot: Bot, repo: ReminderRepository, settings: Settings, owner_id: int) -> None:
    async def send(recipient: int, count: int) -> int:
        body = f"В очереди пора опубликовать объявлений: {count}. Откройте /queue."
        for attempt in range(2):
            try:
                result = await bot.send_message(recipient, body)
                return result.message_id
            except TelegramRetryAfter as error:
                if attempt or not 0 <= error.retry_after <= 30:
                    raise ReminderRejected from None
                await asyncio.sleep(error.retry_after)
            except (TelegramBadRequest, TelegramForbiddenError):
                raise ReminderRejected from None
        raise ReminderRejected

    timezone = ZoneInfo(settings.timezone)
    recovered = False
    while True:
        try:
            if not recovered:
                await repo.recover_reminders(owner_id)
                recovered = True
            await dispatch_due(
                repo, send, owner_id, datetime.now(UTC),
                timedelta(minutes=settings.reminder_interval_minutes), timezone,
                settings.quiet_start_hour, settings.quiet_end_hour,
            )
        except Exception:
            logger.warning("operation_failed")
        await asyncio.sleep(settings.scheduler_poll_seconds)
