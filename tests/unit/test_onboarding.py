from datetime import UTC, datetime
from unittest.mock import AsyncMock

from aiogram.types import Chat, Message, Update, User

from avito_worker.adapters.telegram.onboarding import find_owner


def incoming(update_id, owner, text, chat_type="private"):
    return Update(
        update_id=update_id,
        message=Message(
            message_id=update_id,
            date=datetime.now(UTC),
            chat=Chat(id=owner, type=chat_type),
            from_user=User(id=owner, is_bot=False, first_name="Fixture"),
            text=text,
        ),
    )


async def test_pairing_ignores_stranger_without_challenge_and_groups():
    bot = AsyncMock()
    bot.get_updates.side_effect = [
        [incoming(1, 999, "/start"), incoming(2, 999, "/setup correct", "group")],
        [incoming(3, 42, "/setup wrong"), incoming(4, 42, "/setup correct")],
    ]
    assert await find_owner(bot, "correct") == 42
    assert bot.get_updates.call_args.kwargs["offset"] == 3


async def test_pairing_deadline_does_not_call_network():
    bot = AsyncMock()
    assert await find_owner(bot, "correct", timeout=0) is None
    bot.get_updates.assert_not_called()
