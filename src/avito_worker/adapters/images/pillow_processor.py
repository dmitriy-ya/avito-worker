"""Bounded decoding and reproducible square JPEG derivatives."""

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Self

from PIL import Image, ImageCms, ImageEnhance

from avito_worker.adapters.images.validation import ImageInfo, ImageInspector
from avito_worker.adapters.images.validation import InvalidImageError as InvalidImageError

_TRANSFORM_VERSION = 1


@dataclass(frozen=True, slots=True)
class ImageOptions:
    size: int = 1600
    crop: tuple[int, int, int, int] | None = None
    brightness: int = 100
    contrast: int = 100
    padding: tuple[int, int, int] = (255, 255, 255)
    jpeg_quality: int = 92

    def __post_init__(self) -> None:
        if type(self.size) is not int or not 1 <= self.size <= 4096:
            raise ValueError("Сторона квадрата должна быть от 1 до 4096 пикселей.")
        if any(
            type(value) is not int or not 95 <= value <= 105
            for value in (self.brightness, self.contrast)
        ):
            raise ValueError("Яркость и контраст должны быть в пределах 95–105%.")
        if len(self.padding) != 3 or any(
            type(channel) is not int or not 0 <= channel <= 255 for channel in self.padding
        ):
            raise ValueError("Цвет полей должен содержать три значения RGB от 0 до 255.")
        if type(self.jpeg_quality) is not int or not 1 <= self.jpeg_quality <= 100:
            raise ValueError("Качество JPEG должно быть от 1 до 100.")
        if self.crop is not None and (
            len(self.crop) != 4 or any(type(coordinate) is not int for coordinate in self.crop)
        ):
            raise ValueError("Обрезка требует четыре целочисленные координаты.")

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        options = dict(data)
        if options.get("crop") is not None:
            options["crop"] = tuple(options["crop"])
        if "padding" in options:
            options["padding"] = tuple(options["padding"])
        return cls(**options)


@dataclass(frozen=True, slots=True)
class ImageTransform:
    source: ImageInfo
    options: ImageOptions
    content_size: tuple[int, int]
    offset: tuple[int, int]
    version: int = _TRANSFORM_VERSION

    def to_dict(self) -> dict:
        """Return a JSON-serializable record of the derivative's inputs and geometry."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ProcessedImage:
    jpeg: bytes
    transform: ImageTransform


class PillowImageProcessor(ImageInspector):
    def process(self, content: bytes, options: ImageOptions | None = None) -> ProcessedImage:
        options = options or ImageOptions()
        oriented, info = self._decode(content)
        with oriented:
            image = oriented
            if options.crop is not None:
                left, top, right, bottom = options.crop
                if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
                    raise ValueError("Координаты обрезки выходят за границы повёрнутого фото.")
                image = image.crop(options.crop)

            alpha = None
            if "A" in image.getbands() or "transparency" in image.info:
                alpha = image.convert("RGBA").getchannel("A")

            pixels = self._to_rgb(image)
            if options.brightness != 100:
                pixels = ImageEnhance.Brightness(pixels).enhance(options.brightness / 100)
            if options.contrast != 100:
                pixels = ImageEnhance.Contrast(pixels).enhance(options.contrast / 100)
            if alpha is not None:
                pixels.putalpha(alpha)
            scale = options.size / max(pixels.size)
            size = tuple(max(1, round(dimension * scale)) for dimension in pixels.size)
            pixels = pixels.resize(size, Image.Resampling.LANCZOS)
            offset = ((options.size - pixels.width) // 2, (options.size - pixels.height) // 2)
            square = Image.new("RGB", (options.size, options.size), options.padding)
            square.paste(pixels, offset, pixels.getchannel("A") if alpha is not None else None)
            output = BytesIO()
            square.save(output, "JPEG", quality=options.jpeg_quality, subsampling=0)
        return ProcessedImage(output.getvalue(), ImageTransform(info, options, pixels.size, offset))

    @staticmethod
    def _to_rgb(image: Image.Image) -> Image.Image:
        profile = image.info.get("icc_profile")
        if profile:
            source = image if image.mode in ("RGB", "L", "CMYK", "LAB") else image.convert("RGB")
            if image.mode == "LA":
                source = image.getchannel("L")
            try:
                return ImageCms.profileToProfile(
                    source, BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB"
                )
            except ImageCms.PyCMSError:
                raise InvalidImageError("Не удалось преобразовать цветовой профиль фото.") from None
        return image.convert("RGB")


def build_image_processor(
    *, max_file_bytes: int = 20 * 1024 * 1024, max_pixels: int = 25_000_000
) -> PillowImageProcessor:
    return PillowImageProcessor(max_file_bytes=max_file_bytes, max_pixels=max_pixels)
