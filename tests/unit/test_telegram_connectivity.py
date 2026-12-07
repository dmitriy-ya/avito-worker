from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramConflictError,
    TelegramNetworkError,
    TelegramServerError,
    TelegramUnauthorizedError,
)
from aiogram.methods import GetMe

from avito_worker.adapters.telegram.connectivity import (
    WebhookConfiguredError,
    explain_error,
    verify_connection,
)


def error(kind, reason="secret-token"):
    return kind(method=GetMe(), message=reason)


async def test_transient_startup_failure_recovers_without_polling():
    bot, sleep = AsyncMock(), AsyncMock()
    bot.me.side_effect = [error(TelegramNetworkError), error(TelegramServerError), object()]
    bot.get_webhook_info.return_value = SimpleNamespace(url="")
    await verify_connection(bot, sleep=sleep)
    assert bot.me.await_count == 3
    assert [call.args[0] for call in sleep.await_args_list] == [1, 2]
    bot.get_updates.assert_not_called()
    bot.delete_webhook.assert_not_called()


async def test_network_retry_is_bounded():
    bot, sleep = AsyncMock(), AsyncMock()
    bot.me.side_effect = error(TelegramNetworkError)
    with pytest.raises(TelegramNetworkError):
        await verify_connection(bot, sleep=sleep)
    assert bot.me.await_count == 3
    assert sleep.await_count == 2


async def test_invalid_token_is_not_retried():
    bot, sleep = AsyncMock(), AsyncMock()
    bot.me.side_effect = error(TelegramUnauthorizedError)
    with pytest.raises(TelegramUnauthorizedError):
        await verify_connection(bot, sleep=sleep)
    assert bot.me.await_count == 1
    sleep.assert_not_called()


async def test_webhook_is_reported_without_deleting_it():
    bot = AsyncMock()
    bot.get_webhook_info.return_value = SimpleNamespace(url="https://private.example/token")
    with pytest.raises(WebhookConfiguredError):
        await verify_connection(bot)
    bot.delete_webhook.assert_not_called()
    bot.get_updates.assert_not_called()


@pytest.mark.parametrize(
    "kind,reason,expected",
    [
        (TelegramNetworkError, "DNS secret-token", "DNS"),
        (TelegramNetworkError, "certificate_verify_failed secret-token", "TLS"),
        (TelegramNetworkError, "timeout secret-token", "вовремя"),
        (TelegramNetworkError, "secret-token", "Нет соединения"),
        (TelegramUnauthorizedError, "secret-token", "401"),
        (TelegramConflictError, "secret-token", "409"),
        (TelegramServerError, "secret-token", "5xx"),
        (TelegramAPIError, "secret-token", "отклонён"),
    ],
)
def test_error_messages_are_actionable_and_do_not_echo_secret(kind, reason, expected):
    message = explain_error(error(kind, reason))
    assert expected in message
    assert "secret-token" not in message
