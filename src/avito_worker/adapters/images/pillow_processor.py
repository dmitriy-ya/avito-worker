"""Bounded decoding and reproducible JPEG derivatives."""

from dataclasses import asdict, dataclass, replace
from io import BytesIO
from typing import Literal, Self

from PIL import Image, ImageChops, ImageCms, ImageEnhance, ImageFilter, ImageStat

from avito_worker.adapters.images.framing import CropBox, guided_square, square_crop, subject_frame
from avito_worker.adapters.images.validation import ImageInfo, ImageInspector
from avito_worker.adapters.images.validation import InvalidImageError as InvalidImageError
from avito_worker.domain.photo_tone import ToneProfile, match_tone

_TRANSFORM_VERSION = 7
_TONE_SAMPLE_SIZE = 256
_MASK_INPUT_SIZE = 1600


@dataclass(frozen=True, slots=True)
class ImageOptions:
    size: int = 1600
    crop: tuple[int, int, int, int] | None = None
    brightness: int = 100
    contrast: int = 100
    padding: tuple[int, int, int] = (255, 255, 255)
    jpeg_quality: int = 92
    framing: Literal["pad", "auto", "fit"] = "pad"
    auto_tone: bool = False
    subject_background: tuple[int, int, int] | None = None
    adaptive_background: bool = False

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
        if self.framing not in {"pad", "auto", "fit"}:
            raise ValueError("Неизвестный режим кадрирования.")
        if self.subject_background is not None and (
            self.framing != "auto" or self.crop is not None or len(self.subject_background) != 3
            or any(type(c) is not int or not 0 <= c <= 255 for c in self.subject_background)
        ):
            raise ValueError("Замена фона требует автокропа и подходящего цвета RGB.")

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        options = dict(data)
        if options.get("crop") is not None:
            options["crop"] = tuple(options["crop"])
        if "padding" in options:
            options["padding"] = tuple(options["padding"])
        if options.get("subject_background") is not None:
            options["subject_background"] = tuple(options["subject_background"])
        return cls(**options)


@dataclass(frozen=True, slots=True)
class ImageTransform:
    source: ImageInfo
    options: ImageOptions
    content_size: tuple[int, int]
    offset: tuple[int, int]
    crop_box: CropBox | None = None
    applied_brightness: int = 100
    applied_contrast: int = 100
    crop_strategy: str = "none"
    background_replaced: bool = False
    version: int = _TRANSFORM_VERSION
    tone_reference: ToneProfile | None = None
    background_color: tuple[int, int, int] | None = None
    mask_source: Literal["local", "photoroom"] | None = None

    def to_dict(self) -> dict:
        """Return a JSON-serializable record of the derivative's inputs and geometry."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ProcessedImage:
    jpeg: bytes
    transform: ImageTransform


class PillowImageProcessor(ImageInspector):
    def process(self, content: bytes, options: ImageOptions | None = None) -> ProcessedImage:
        processed, _ = self._process(content, options or ImageOptions(), None)
        return processed

    def process_with_preview(
        self, content: bytes, options: ImageOptions, preview_size: int,
        *, reference: ToneProfile | None = None, cloud_mask: bytes | None = None,
    ) -> tuple[ProcessedImage, ProcessedImage]:
        processed, preview = self._process(content, options, preview_size, reference, cloud_mask)
        return processed, preview or processed

    def _process(
        self, content: bytes, options: ImageOptions, preview_size: int | None,
        reference: ToneProfile | None = None,
        cloud_mask: bytes | None = None,
    ) -> tuple[ProcessedImage, ProcessedImage | None]:
        oriented, info = self._decode(content)
        with oriented:
            alpha = None
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                alpha = oriented.convert("RGBA").getchannel("A")
            pixels = self._to_rgb(oriented)
            crop_box = options.crop
            strategy = "none" if crop_box is None else "explicit"
            supplied = self.read_cloud_mask(cloud_mask) if cloud_mask else None
            frame = (
                subject_frame(pixels, supplied if supplied is not None else alpha)
                if options.subject_background is not None else None
            )
            if frame is None and supplied is not None:
                supplied = None
                frame = subject_frame(pixels, alpha)
            if frame is not None:
                crop_box = frame.box
                strategy = "subject"
                output_size = (options.size, options.size)
                sx, sy = frame.mask.width / pixels.width, frame.mask.height / pixels.height
                left, top, right, bottom = crop_box
                alpha = frame.mask.transform(
                    output_size, Image.Transform.EXTENT,
                    (left * sx, top * sy, right * sx, bottom * sy),
                    resample=Image.Resampling.BILINEAR,
                )
                pixels = pixels.transform(
                    output_size, Image.Transform.EXTENT, crop_box,
                    resample=Image.Resampling.BICUBIC,
                )
            elif crop_box is None and options.framing == "auto":
                detect_subject = alpha is None and options.subject_background is None
                if alpha is None and options.subject_background is not None:
                    crop_box = guided_square(pixels)
                if crop_box is not None:
                    strategy = "guided"
                else:
                    crop_box = square_crop(pixels, detect_subject=detect_subject)
                    strategy = "square" if pixels.width == pixels.height else "center"
            if crop_box is not None and frame is None:
                left, top, right, bottom = crop_box
                if not (0 <= left < right <= pixels.width and 0 <= top < bottom <= pixels.height):
                    raise ValueError("Координаты обрезки выходят за границы повёрнутого фото.")
                pixels = pixels.crop(crop_box)
                if alpha is not None:
                    alpha = alpha.crop(crop_box)
            brightness, contrast = options.brightness, options.contrast
            background = options.subject_background if frame is not None else None
            profile = None
            if options.auto_tone:
                profile = self._tone_profile(pixels, alpha)
                brightness, contrast = (
                    match_tone(profile, reference) if reference else self._automatic_tone(profile)
                )
            if background is not None and options.adaptive_background:
                if reference is None and profile is None:
                    profile = self._tone_profile(pixels, alpha)
                target = reference or profile
                assert target is not None
                subject_tone = target.subject_median
                if subject_tone is None:
                    subject_tone = target.median
                delta = min(24, max(-8, round((130 - subject_tone) / 4)))
                background = tuple(min(255, max(0, c + delta)) for c in background)
            if brightness != 100:
                pixels = ImageEnhance.Brightness(pixels).enhance(brightness / 100)
            if contrast != 100:
                pixels = ImageEnhance.Contrast(pixels).enhance(contrast / 100)
            if alpha is not None:
                pixels.putalpha(alpha)
        transform = ImageTransform(
            info, options, pixels.size, (0, 0), crop_box, brightness, contrast,
            strategy, frame is not None, tone_reference=reference,
            background_color=background,
            mask_source=("photoroom" if supplied is not None else "local") if frame else None,
        )
        with pixels:
            processed = self._encode(pixels, transform)
            preview = None
            if preview_size is not None and preview_size < options.size:
                preview_options = replace(options, size=preview_size)
                preview = self._encode(pixels, replace(transform, options=preview_options))
        return processed, preview

    @staticmethod
    def _encode(pixels: Image.Image, transform: ImageTransform) -> ProcessedImage:
        options = transform.options
        scale = options.size / max(pixels.size)
        if options.framing == "fit":
            scale = min(scale, 1)
        size = tuple(max(1, round(dimension * scale)) for dimension in pixels.size)
        resized = pixels.resize(size, Image.Resampling.LANCZOS)
        target_size = (options.size, options.size) if options.framing == "pad" else size
        offset = ((target_size[0] - size[0]) // 2, (target_size[1] - size[1]) // 2)
        result = resized
        has_alpha = "A" in resized.getbands()
        if has_alpha or target_size != size:
            mask = resized.getchannel("A") if has_alpha else None
            if mask is not None and transform.background_replaced:
                # Soften inwards, so colours beyond the foreground mask stay invisible.
                softened = mask.filter(ImageFilter.GaussianBlur(radius=options.size / 1600))
                mask = ImageChops.darker(mask, softened)
            result = Image.new("RGB", target_size, transform.background_color or options.padding)
            result.paste(resized, offset, mask)
        output = BytesIO()
        result.save(output, "JPEG", quality=options.jpeg_quality, subsampling=0)
        resized_transform = replace(transform, content_size=size, offset=offset)
        return ProcessedImage(output.getvalue(), resized_transform)

    def sample_tone(
        self, content: bytes, options: ImageOptions, cloud_mask: bytes | None = None,
    ) -> ToneProfile:
        sample, info = self._decode(content, sample_size=_TONE_SAMPLE_SIZE)
        with sample, self._to_rgb(sample) as pixels:
            mask = self.read_cloud_mask(cloud_mask) if cloud_mask else None
            if mask is None and ("A" in sample.getbands() or "transparency" in sample.info):
                mask = sample.convert("RGBA").getchannel("A")
            if options.subject_background is not None:
                frame = subject_frame(pixels, mask)
                if frame is not None:
                    return self._tone_profile(pixels, frame.mask)
                if cloud_mask:
                    mask = None
            if options.crop is not None:
                sx = pixels.width / info.size[0]
                sy = pixels.height / info.size[1]
                if info.exif_orientation in {5, 6, 7, 8}:
                    sx, sy = pixels.width / info.size[1], pixels.height / info.size[0]
                left, top, right, bottom = options.crop
                box = (round(left * sx), round(top * sy), round(right * sx), round(bottom * sy))
            elif options.framing == "auto":
                box = square_crop(pixels, detect_subject=False)
                if mask is None:
                    box = guided_square(pixels) or box
            else:
                box = (0, 0, *pixels.size)
            if box[2] <= box[0] or box[3] <= box[1]:
                return self._tone_profile(pixels, mask)
            with pixels.crop(box) as view:
                return self._tone_profile(view, mask.crop(box) if mask is not None else None)

    def catalog_input(self, content: bytes) -> Image.Image:
        image, _ = self._decode(content)
        with image:
            pixels = self._to_rgb(image)
            if "A" in image.getbands() or "transparency" in image.info:
                opaque = Image.new("RGB", image.size, (160, 160, 160))
                opaque.paste(pixels, mask=image.convert("RGBA").getchannel("A"))
                pixels = opaque
            pixels.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
            return pixels

    def mask_upload(self, content: bytes) -> tuple[bytes, tuple[int, int]] | None:
        sample, _ = self._decode(content, sample_size=_TONE_SAMPLE_SIZE)
        with sample, self._to_rgb(sample) as pixels:
            alpha = None
            if "A" in sample.getbands() or "transparency" in sample.info:
                alpha = sample.convert("RGBA").getchannel("A")
            if subject_frame(pixels, alpha) is not None:
                return None
        prepared = self.process(content, ImageOptions(size=_MASK_INPUT_SIZE, framing="fit"))
        return prepared.jpeg, prepared.transform.content_size

    @staticmethod
    def read_cloud_mask(
        data: bytes, expected_size: tuple[int, int] | None = None,
    ) -> Image.Image | None:
        try:
            with Image.open(BytesIO(data), formats=["PNG"]) as source:
                if (
                    (expected_size is not None and source.size != expected_size)
                    or max(source.size) > _MASK_INPUT_SIZE
                    or source.mode not in {"1", "L", "RGB", "P"}
                    or getattr(source, "n_frames", 1) != 1
                ):
                    return None
                if source.mode in {"RGB", "P"}:
                    red, green, blue = source.convert("RGB").split()
                    if ImageChops.difference(red, green).getbbox() or ImageChops.difference(
                        red, blue,
                    ).getbbox():
                        return None
                    mask = red
                else:
                    mask = source.convert("L")
        except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            return None
        area = mask.width * mask.height
        strong = sum(mask.histogram()[128:])
        if not area * 0.02 <= strong <= area * 0.98:
            mask.close()
            return None
        return mask

    @staticmethod
    def _tone_profile(pixels: Image.Image, alpha: Image.Image | None) -> ToneProfile:
        # Point sampling keeps the texture's luminance spread instead of averaging it away.
        with pixels.resize((96, 96), Image.Resampling.NEAREST).convert("L") as sample:
            mask = None
            if alpha is not None:
                mask = alpha.resize(sample.size).point([0 if n < 128 else 255 for n in range(256)])
            has_subject = mask is not None and mask.getbbox() is not None
            if not has_subject:
                # Downweight the edges when the subject could not be separated.
                with sample.crop((15, 15, 81, 81)) as center:
                    stats = ImageStat.Stat(center)
            else:
                stats = ImageStat.Stat(sample, mask=mask)
        median = stats.median[0]
        return ToneProfile(median, stats.stddev[0], median if has_subject else None)

    @staticmethod
    def _automatic_tone(profile: ToneProfile) -> tuple[int, int]:
        # Limit the adjustment so dark fabric stays dark and visible wear remains visible.
        brightness = max(96, min(112, 100 + round((142 - profile.median) / 5)))
        contrast = max(102, min(108, 108 - round(profile.spread / 12)))
        return brightness, contrast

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
