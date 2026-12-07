"""Explicit, offline checks. Does not create or migrate a database."""

import sqlite3
import tempfile
from contextlib import closing

from avito_worker.config import Settings


def doctor(settings: Settings) -> tuple[dict, int]:
    report = {"network_used": False, "timezone": settings.timezone, "checks": {}}
    checks = report["checks"]
    checks["configuration"] = "ok"
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryFile(dir=settings.data_dir) as probe:
            probe.write(b"probe")
            probe.flush()
        checks["storage"] = "ok"
    except OSError:
        checks["storage"] = "unavailable"
    database = settings.data_dir / "app.sqlite3"
    if not database.exists():
        checks["database_schema"] = "not_initialized"
    else:
        try:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
                row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
                checks["database_schema"] = row[0] if row else None
        except sqlite3.Error:
            checks["database_schema"] = "invalid"
    try:
        settings.validate_bot_credentials()
        checks["bot_credentials"] = "configured_not_verified"
    except ValueError:
        checks["bot_credentials"] = "missing_or_invalid"
    failed = checks["storage"] != "ok" or checks["database_schema"] == "invalid"
    report["status"] = "error" if failed else "ok"
    return report, 1 if failed else 0


async def check_telegram(settings: Settings) -> dict:
    """Explicit network check; no message sends, polling or configuration changes."""
    from aiogram import Bot
    from aiogram.client.session.aiohttp import AiohttpSession
    from aiogram.exceptions import TelegramAPIError

    from avito_worker.adapters.telegram.connectivity import (
        WebhookConfiguredError,
        explain_error,
        verify_connection,
    )

    if not settings.telegram_bot_token:
        return {"status": "error", "reason": "Задайте AW_TELEGRAM_BOT_TOKEN в .env."}
    try:
        async with Bot(
            settings.telegram_bot_token.get_secret_value(), session=AiohttpSession(timeout=12)
        ).context() as bot:
            await verify_connection(bot)
        return {"status": "ok", "token_valid": True, "webhook_configured": False}
    except WebhookConfiguredError:
        return {"status": "error", "reason": "У бота настроен webhook; он не изменён."}
    except TelegramAPIError as error:
        return {"status": "error", "reason": explain_error(error)}
    except ValueError:
        return {"status": "error", "reason": "Неверный формат токена Telegram."}
