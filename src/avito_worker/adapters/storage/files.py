"""Immutable originals and atomic replacements under the configured media root."""

import asyncio
import os
import stat
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _validate(path: Path) -> None:
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Expected a relative storage path")


class FileArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @contextmanager
    def _directory(self, parts: tuple[str, ...], *, create: bool) -> Iterator[int]:
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.root, DIRECTORY_FLAGS)
        try:
            for part in parts:
                if create:
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=descriptor)
                    except FileExistsError:
                        pass
                child = os.open(part, DIRECTORY_FLAGS, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            yield descriptor
        finally:
            os.close(descriptor)

    @staticmethod
    @contextmanager
    def _open_file(directory: int, name: str) -> Iterator[int]:
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError("Expected a regular artifact file")
            yield descriptor
        finally:
            os.close(descriptor)

    def _read_at(self, directory: int, name: str) -> bytes:
        with self._open_file(directory, name) as descriptor:
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                return stream.read()

    def _write(self, path: Path, content: bytes, *, immutable: bool) -> Path:
        _validate(path)
        with self._directory(path.parent.parts, create=True) as directory:
            temp = f".{uuid4().hex}.tmp"
            descriptor = os.open(
                temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory
            )
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                if immutable:
                    try:
                        os.link(
                            temp, path.name, src_dir_fd=directory, dst_dir_fd=directory,
                            follow_symlinks=False,
                        )
                    except FileExistsError:
                        if self._read_at(directory, path.name) != content:
                            raise FileExistsError("Artifact already exists with different content")
                else:
                    os.replace(temp, path.name, src_dir_fd=directory, dst_dir_fd=directory)
            finally:
                try:
                    os.unlink(temp, dir_fd=directory)
                except FileNotFoundError:
                    pass
        return path

    async def _store(
        self, item_id: UUID, area: str, name: str, content: bytes, *, immutable: bool = False
    ) -> Path:
        path = Path(name)
        _validate(path)
        if path.parts != (name,):
            raise ValueError("Expected a single filename")
        return await asyncio.to_thread(
            self._write, Path("items", str(UUID(str(item_id))), area, name),
            content, immutable=immutable,
        )

    async def write_original(self, item_id: UUID, name: str, content: bytes) -> Path:
        return await self._store(item_id, "originals", name, content, immutable=True)

    async def write(self, item_id: UUID, name: str, content: bytes) -> Path:
        return await self._store(item_id, "runs", name, content)

    async def write_processed(self, item_id: UUID, name: str, content: bytes) -> Path:
        return await self._store(item_id, "processed", name, content, immutable=True)

    async def write_export(self, item_id: UUID, name: str, content: bytes) -> Path:
        return await self._store(item_id, "exports", name, content)

    async def read(self, path: str | Path) -> bytes:
        relative = Path(path)
        _validate(relative)

        def read() -> bytes:
            with self._directory(relative.parent.parts, create=False) as directory:
                return self._read_at(directory, relative.name)

        return await asyncio.to_thread(read)

    async def stream(self, path: str | Path, chunk_size: int) -> AsyncIterator[bytes]:
        relative = Path(path)
        _validate(relative)
        with self._directory(relative.parent.parts, create=False) as directory:
            with self._open_file(directory, relative.name) as descriptor:
                while True:
                    read = asyncio.create_task(asyncio.to_thread(os.read, descriptor, chunk_size))
                    try:
                        chunk = await asyncio.shield(read)
                    except asyncio.CancelledError:
                        # Keep the descriptor open until the worker has finished with it.
                        await read
                        raise
                    if not chunk:
                        return
                    yield chunk


def build_artifact_store(root: Path) -> FileArtifactStore:
    return FileArtifactStore(root)
