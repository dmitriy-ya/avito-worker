"""Fail-closed ownership checks and serialized owner updates."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.enums import ChatType
from aiogram.types import CallbackQuery, Message, TelegramObject


class OwnerGuard(BaseMiddleware):
    def __init__(self, owner_id: int | None) -> None:
        self.owner_id = owner_id
        self.lock = asyncio.Lock()

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if isinstance(event, Message):
            actor, message = event.from_user, event
        elif isinstance(event, CallbackQuery):
            actor, message = event.from_user, event.message
        else:
            return None
        if (
            not self.owner_id
            or actor is None
            or actor.id != self.owner_id
            or not isinstance(message, Message)
            or message.chat.type != ChatType.PRIVATE
            or message.chat.id != self.owner_id
        ):
            return None
        async with self.lock:
            return await handler(event, data)


def build_owner_guard(owner_id: int | None) -> OwnerGuard:
    return OwnerGuard(owner_id)
