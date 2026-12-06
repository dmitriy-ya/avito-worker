"""Future composition root: aiogram polling plus the reminder worker."""

from avito_worker.config import Settings
from avito_worker.domain.errors import FeatureNotImplementedError


async def run(settings: Settings) -> None:
    settings.validate_bot_credentials()
    raise FeatureNotImplementedError("Wire aiogram, SQLite, adapters and graceful shutdown")
