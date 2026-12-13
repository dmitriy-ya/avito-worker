"""Local process lifecycle. No SDK client is created until explicitly requested."""

import asyncio
import fcntl
import hashlib
import logging
import os
import signal
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import IO

from avito_worker.config import Settings
from avito_worker.domain.errors import AppError

logger = logging.getLogger(__name__)


class AlreadyRunningError(AppError, RuntimeError):
    code = "already_running"


class ProcessLock:
    """OS lock survives stale files and is released on crash; never unlink lock files."""

    def __init__(self, path: Path):
        self.path = path
        self.file: IO[str] | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        self.file = os.fdopen(fd, "w")
        try:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            self.file = None
            raise AlreadyRunningError("Another instance is already running") from None
        return self

    def __exit__(self, *exc):
        if self.file is not None:
            self.file.close()
            self.file = None


def acquire_locks(stack: ExitStack, settings: Settings) -> None:
    stack.enter_context(ProcessLock(settings.data_dir / ".process.lock"))
    if settings.telegram_bot_token:
        digest = hashlib.sha256(settings.telegram_bot_token.get_secret_value().encode()).hexdigest()
        # Shared per OS user even if a second instance selects another data directory.
        directory = Path(tempfile.gettempdir()) / f"avito-worker-locks-{os.getuid()}"
        stack.enter_context(ProcessLock(directory / f"{digest}.lock"))


async def lifecycle_check(settings: Settings, seconds: float | None = None) -> None:
    """Exercise signals and locking offline, without pretending to run a Telegram bot."""
    with ExitStack() as stack:
        acquire_locks(stack, settings)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
            stack.callback(loop.remove_signal_handler, sig)
        logger.info("runtime_check_started")
        if seconds is None:
            await stop.wait()
        else:
            try:
                await asyncio.wait_for(stop.wait(), timeout=seconds)
            except TimeoutError:
                pass
        logger.info("runtime_check_stopped")
