"""Square framing based on the detected subject or the center of the original."""

from dataclasses import dataclass
from math import ceil, floor

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat

CropBox = tuple[int, int, int, int]
_SAMPLE_SIZE = 256
_BACKGROUND_TOLERANCE = 16
_FOREGROUND_TOLERANCE = 26


@dataclass(frozen=True)
class SubjectFrame:
    box: CropBox
    mask: Image.Image


def square_crop(image: Image.Image, *, detect_subject: bool = True) -> CropBox:
    width, height = image.size
    side = min(image.size)
    long_axis = max(image.size)
    if width == height:
        return (0, 0, width, height)
    foreground = _subject_extent(image) if detect_subject and side >= 2 else None
    offset = (long_axis - side) // 2
    if foreground is not None:
        first, last = foreground
        offset = min(max((first + last - side) // 2, 0), long_axis - side)
    return (offset, 0, offset + side, side) if width > height else (0, offset, side, offset + side)


def subject_frame(image: Image.Image, alpha: Image.Image | None) -> SubjectFrame | None:
    mask = alpha if alpha is not None else _foreground_mask(image)
    if mask is None:
        return None
    bounds = mask.getbbox()
    if bounds is None or bounds == (0, 0, *mask.size):
        return None
    x_scale, y_scale = image.width / mask.width, image.height / mask.height
    left, top = floor(bounds[0] * x_scale), floor(bounds[1] * y_scale)
    right, bottom = ceil(bounds[2] * x_scale), ceil(bounds[3] * y_scale)
    # Keep about four percent of the square on either side of the longest dimension.
    side = ceil(max(right - left, bottom - top) / 0.92)
    x, y = (left + right - side) // 2, (top + bottom - side) // 2
    return SubjectFrame((x, y, x + side, y + side), mask)


def _sample(image: Image.Image) -> Image.Image:
    scale = min(1, _SAMPLE_SIZE / max(image.size))
    sample_size = tuple(max(1, round(dimension * scale)) for dimension in image.size)
    return image.resize(sample_size, Image.Resampling.BOX)


def _color_distance(image: Image.Image, color: tuple[int, ...]) -> Image.Image:
    with Image.new("RGB", image.size, color) as reference:
        red, green, blue = ImageChops.difference(image, reference).split()
    return ImageChops.lighter(ImageChops.lighter(red, green), blue)


def guided_square(image: Image.Image) -> CropBox | None:
    """Recenter a square on a large coherent central region while keeping the short axis."""
    width, height = image.size
    side, long_axis = min(image.size), max(image.size)
    if width == height or side < 30:
        return None

    with _sample(image) as sample:
        w, h = sample.size
        with sample.crop((w * 2 // 5, h * 2 // 5, w * 3 // 5, h * 3 // 5)) as middle:
            color = tuple(ImageStat.Stat(middle).median)
        mask = _color_distance(sample, color).point([255 if n <= 42 else 0 for n in range(256)])
        mask = mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
        seed = (w // 2, h // 2)
        if mask.getpixel(seed) != 255:
            return None
        ImageDraw.floodfill(mask, seed, 128)
        if not w * h * 0.12 <= mask.histogram()[128] <= w * h * 0.65:
            return None
        box = mask.point([255 if n == 128 else 0 for n in range(256)]).getbbox()
        if box is None:
            return None

    start, end = (box[0], box[2]) if width > height else (box[1], box[3])
    sample_axis = max(w, h)
    first, last = floor(start * long_axis / sample_axis), ceil(end * long_axis / sample_axis)
    if first == 0 or last == long_axis or last - first > side:
        return None
    offset = min(max((first + last - side) // 2, 0), long_axis - side)
    if abs(offset - (long_axis - side) // 2) < long_axis * 0.02:
        return None
    return (offset, 0, offset + side, side) if width > height else (0, offset, side, offset + side)


def _foreground_mask(image: Image.Image) -> Image.Image | None:
    with _sample(image) as sample:
        sample_width, sample_height = sample.size
        patch = max(1, min(sample.size) // 20)
        corners = [
            (x, y, x + patch, y + patch)
            for x in (0, sample_width - patch) for y in (0, sample_height - patch)
        ]
        colors = []
        for box in corners:
            with sample.crop(box) as corner:
                channels = corner.split()
                color = tuple(ImageStat.Stat(corner).median)
                if all(
                    sum(channel.histogram()[max(0, value - 12) : value + 13])
                    >= patch**2 * 0.9
                    for channel, value in zip(channels, color, strict=True)
                ):
                    colors.append(color)

        background = next(
            (
                color for color in colors
                if sum(max(abs(a - b) for a, b in zip(color, other, strict=True))
                       <= _BACKGROUND_TOLERANCE for other in colors) >= 3
            ),
            None,
        )
        if background is None:
            return None
        foreground = _color_distance(sample, background).point([
            0 if n <= _FOREGROUND_TOLERANCE else 255 for n in range(256)
        ])
        count = foreground.histogram()[255]
        area = sample_width * sample_height
        if not area * 0.04 <= count <= area * 0.8:
            return None
        perimeter = [
            *((x, y) for x in range(sample_width) for y in (0, sample_height - 1)),
            *((x, y) for y in range(sample_height) for x in (0, sample_width - 1)),
        ]
        for point in perimeter:
            if foreground.getpixel(point) == 0:
                ImageDraw.floodfill(foreground, point, 128)
        # Preserve patches of similar colour inside the garment.
        return foreground.point([0 if n == 128 else 255 for n in range(256)])


def _subject_extent(image: Image.Image) -> tuple[int, int] | None:
    foreground = _foreground_mask(image)
    if foreground is None:
        return None
    box = foreground.getbbox()
    if box is None:
        return None
    width, height = image.size
    start, end = (box[0], box[2]) if width > height else (box[1], box[3])
    long_axis = max(image.size)
    sample_axis = max(foreground.size)
    margin = max(1, round(min(image.size) * 0.04))
    first = max(0, floor(start * long_axis / sample_axis) - margin)
    last = min(long_axis, ceil(end * long_axis / sample_axis) + margin)
    return first, last
