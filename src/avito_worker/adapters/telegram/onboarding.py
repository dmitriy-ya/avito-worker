"""One-time local pairing. Prove control of a private chat with a random challenge."""

import asyncio
import secrets
from contextlib import ExitStack
from time import monotonic

from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.enums import ChatType
from aiogram.utils.token import TokenValidationError, validate_token

from avito_worker.config import Settings
from avito_worker.runtime import acquire_locks


async def find_owner(bot: Bot, challenge: str, *, timeout: float = 120) -> int | None:
    deadline = monotonic() + timeout
    offset = None
    while monotonic() < deadline:
        updates = await bot.get_updates(offset=offset, timeout=5, allowed_updates=["message"])
        for update in updates:
            offset = update.update_id + 1
            message = update.message
            if (
                message
                and message.chat.type == ChatType.PRIVATE
                and message.from_user
                and not message.from_user.is_bot
                and message.chat.id == message.from_user.id
                and message.text == f"/setup {challenge}"
            ):
                # No account data except the ID is returned or printed.
                return message.from_user.id
        if not updates:
            await asyncio.sleep(0.1)
    return None


async def setup_owner(settings: Settings) -> int:
    if settings.telegram_owner_id:
        raise ValueError("Owner is already configured")
    if not settings.telegram_bot_token:
        raise ValueError("Bot token required")
    token = settings.telegram_bot_token.get_secret_value()
    try:
        validate_token(token)
    except TokenValidationError:
        raise ValueError("Invalid token format") from None
    with ExitStack() as stack:
        acquire_locks(stack, settings)
        async with Bot(token, session=AiohttpSession(timeout=15)).context() as bot:
            info = await bot.get_me()
            challenge = secrets.token_hex(8)
            print(f"Откройте https://t.me/{info.username} и отправьте:", flush=True)
            print(f"/setup {challenge}", flush=True)
            print(
                "Ожидание 120 секунд. Это настройка владельца, не рабочий режим бота.", flush=True
            )
            owner = await find_owner(bot, challenge)
            if owner is None:
                print("Время истекло. Запустите setup-owner ещё раз.")
                return 1
            print(f"Добавьте в .env строку: AW_TELEGRAM_OWNER_ID={owner}")
            return 0
