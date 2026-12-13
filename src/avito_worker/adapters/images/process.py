"""One lazily spawned CPU model per bot. No SQLite or Telegram objects cross the pipe."""

import multiprocessing
import signal
import time
from pathlib import Path
from threading import Event

from PIL import Image

from avito_worker.application.operations import current, peak_mib
from avito_worker.domain.errors import ProcessingError


def _serve(conn, weights, threads):
    # The polling parent owns Ctrl+C and the durable shutdown boundary.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    session = None
    with conn:
        while True:
            try:
                size, pixels = conn.recv()
            except EOFError:
                return
            cpu = time.process_time()
            try:
                from avito_worker.adapters.images.studio import Studio

                if session is None:
                    session = Studio(weights, threads=threads, general_only=True)
                result = session.mask(Image.frombytes("RGB", size, pixels))
                del pixels
                code = None
            except MemoryError:
                code, result = "memory_limit", None
            except Exception:
                code, result = (
                    ("model_failed" if session is not None else "model_unavailable"),
                    None,
                )
            conn.send((code, result, round((time.process_time() - cpu) * 1000), peak_mib()))
            if code:
                return


class ModelProcess:
    """Catalog.lock serializes requests. A dead or timed-out child is never reused."""

    def __init__(self, weights: Path, threads: int, *, timeout=180):
        self.weights = weights
        self.threads = threads
        self.timeout = timeout
        self.process = None
        self.channel = None
        self.stopping = Event()

    def _stop(self):
        if self.channel:
            self.channel.close()
            self.channel = None
        if self.process:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
            self.process.close()
            self.process = None

    def close(self):
        self.stopping.set()
        self._stop()

    def mask(self, image):
        if self.stopping.is_set():
            raise ProcessingError("cancelled")
        if not self.process or not self.process.is_alive():
            self._stop()
            ctx = multiprocessing.get_context("spawn")
            self.channel, peer = ctx.Pipe()
            child = ctx.Process(target=_serve, args=(peer, self.weights, self.threads), daemon=True)
            with peer:
                child.start()
            self.process = child
        try:
            self.channel.send((image.size, image.convert("RGB").tobytes()))
            deadline = time.monotonic() + self.timeout
            while not self.channel.poll(0.25):
                if self.stopping.is_set() or time.monotonic() >= deadline:
                    raise ProcessingError("model_timeout")
            code, mask, cpu, rss = self.channel.recv()
            op = current.get()
            if op:
                op.child_cpu_ms += cpu
                op.child_mib = max(op.child_mib, rss)
            if code:
                raise ProcessingError(code)
            return mask
        except (EOFError, OSError) as exc:
            self._stop()
            raise ProcessingError("model_crashed") from exc
        except ProcessingError:
            self._stop()
            raise
