"""Validate file formats and limits before accepting immutable photo originals."""

from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from avito_worker.domain.errors import AppError

register_heif_opener()
_SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP", "HEIF")


class InvalidImageError(AppError, ValueError):
    """The original could not be decoded within the supported image limits."""

    code = "invalid_input"


@dataclass(frozen=True, slots=True)
class ImageInfo:
    format: str
    size: tuple[int, int]
    oriented_size: tuple[int, int]
    exif_orientation: int


class ImageInspector:
    def __init__(self, *, max_file_bytes: int, max_pixels: int) -> None:
        if max_file_bytes < 1 or max_pixels < 1:
            raise ValueError("Лимиты изображения должны быть положительными.")
        self.max_file_bytes = max_file_bytes
        self.max_pixels = max_pixels

    def _open(self, content: bytes) -> Image.Image:
        return Image.open(BytesIO(content), formats=list(_SUPPORTED_FORMATS))

    def _decode(
        self, content: bytes, *, sample_size: int | None = None,
    ) -> tuple[Image.Image, ImageInfo]:
        if not content or len(content) > self.max_file_bytes:
            raise InvalidImageError("Файл пуст или превышает ограничение размера.")
        try:
            with self._open(content) as source:
                width, height = source.size
                if width * height > self.max_pixels:
                    raise InvalidImageError("Изображение превышает ограничение числа пикселей.")
                if getattr(source, "n_frames", 1) != 1:
                    raise InvalidImageError("Многокадровые изображения не поддерживаются.")
                source_format = source.format or ""
                source.verify()

            with self._open(content) as source:
                orientation = source.getexif().get(274, 1)
                if sample_size is not None:
                    source.draft("RGB", (sample_size, sample_size))
                source.load()
                if source.width * source.height > self.max_pixels:
                    raise InvalidImageError("Изображение превышает ограничение числа пикселей.")
                oriented = ImageOps.exif_transpose(source)
                if sample_size is not None:
                    oriented.thumbnail((sample_size, sample_size), Image.Resampling.BOX)
                info = ImageInfo(source_format, (width, height), oriented.size, orientation)
                return oriented, info
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise InvalidImageError("Изображение превышает ограничение числа пикселей.") from None
        except InvalidImageError:
            raise
        except (OSError, ValueError, SyntaxError, EOFError, OverflowError, RuntimeError):
            raise InvalidImageError(
                "Не удалось прочитать изображение JPG, PNG, WebP или HEIC."
            ) from None

    def inspect(self, content: bytes) -> ImageInfo:
        """Validate the entire image and report dimensions before and after orientation."""
        image, info = self._decode(content)
        image.close()
        return info


def build_image_inspector(
    *, max_file_bytes: int = 20 * 1024 * 1024, max_pixels: int = 50_000_000
) -> ImageInspector:
    return ImageInspector(max_file_bytes=max_file_bytes, max_pixels=max_pixels)
