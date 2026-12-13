"""Read-only Telegram diagnostics and bounded startup retries without secret output."""

import asyncio
import logging
from collections.abc import Awaitable, Callable

from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramConflictError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
    TelegramUnauthorizedError,
)

from avito_worker.domain.errors import AppError

logger = logging.getLogger(__name__)


class WebhookConfiguredError(AppError, RuntimeError):
    code = "webhook_configured"


def explain_error(error: TelegramAPIError) -> str:
    # Never echo exception text: SDK messages may contain request URLs with tokens.
    if isinstance(error, TelegramUnauthorizedError):
        return "Telegram отклонил токен (401). Проверьте AW_TELEGRAM_BOT_TOKEN в .env."
    if isinstance(error, TelegramConflictError):
        return "Конфликт Telegram (409): проверьте другой запущенный бот и наличие webhook."
    if isinstance(error, TelegramRetryAfter):
        return "Telegram ограничил частоту запросов (429). Подождите и повторите запуск."
    if isinstance(error, TelegramServerError):
        return "Временная ошибка сервера Telegram (5xx). Повторите запуск позже."
    if isinstance(error, TelegramNetworkError):
        reason = str(error).lower()
        if any(marker in reason for marker in ("certificate", "ssl", "tls")):
            return "Ошибка TLS при соединении с Telegram. Проверьте сертификаты и сетевой доступ."
        if any(
            marker in reason
            for marker in (
                "dns",
                "getaddrinfo",
                "name or service not known",
                "nodename nor servname",
            )
        ):
            return "Не удалось определить адрес api.telegram.org (DNS). Проверьте интернет/VPN."
        if "timeout" in reason or "timed out" in reason:
            return "Telegram не ответил вовремя. Проверьте интернет/VPN и повторите запуск."
        return "Нет соединения с Telegram API. Проверьте интернет, VPN и доступ к api.telegram.org."
    return "Запрос отклонён Telegram. Выполните doctor --telegram для проверки подключения."


async def verify_connection(
    bot: Bot,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Prime Bot.me cache, check webhook; never consume updates or remove a webhook."""
    for attempt in range(3):
        try:
            await bot.me()
            webhook = await bot.get_webhook_info()
            if webhook.url:
                raise WebhookConfiguredError
            return
        except (TelegramNetworkError, TelegramServerError):
            if attempt == 2:
                raise
            logger.warning("telegram_startup_retry")
            await sleep(2**attempt)
