"""Random operation IDs travel through asyncio tasks and to_thread without user data."""

import resource
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from uuid import uuid4


def peak_mib() -> int:
    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024)
    )


@dataclass
class Operation:
    id: str
    attempt: int = 0
    tracking: bool = False
    child_cpu_ms: int = 0
    child_mib: int = 0


current: ContextVar[Operation | None] = ContextVar("operation", default=None)


@contextmanager
def operation(key=None, attempt=0, *, tracking=False):
    op = Operation(key or uuid4().hex, attempt, tracking)
    token = current.set(op)
    try:
        yield op
    finally:
        current.reset(token)


class Timer:
    def __init__(self):
        self.wall = time.monotonic()
        self.cpu = time.process_time()
        op = current.get()
        self.child = op.child_cpu_ms if op else 0

    def metrics(self):
        op = current.get()
        return dict(
            duration_ms=round((time.monotonic() - self.wall) * 1000),
            cpu_ms=round((time.process_time() - self.cpu) * 1000),
            rss_mib=peak_mib(),
            child_cpu_ms=op.child_cpu_ms - self.child if op else 0,
            child_mib=op.child_mib if op else 0,
        )
