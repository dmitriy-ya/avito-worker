from collections import Counter
from io import BytesIO

import pytest
from PIL import Image, ImageChops, ImageDraw

from avito_worker.adapters.images.pillow_processor import ImageOptions, build_image_processor

_GRAY = (48, 48, 48)
_OPTIONS = ImageOptions(size=200, framing="auto", subject_background=_GRAY)


def fixtures():
    for width, height in ((320, 180), (180, 320), (220, 220)):
        for cx, cy in ((width // 4, height // 4), (width // 2, height // 2),
                       (width * 3 // 4, height * 3 // 4)):
            image = Image.new("RGB", (width, height), "#d3c3b4")
            draw = ImageDraw.Draw(image)
            draw.rectangle((cx - 33, cy - 34, cx + 34, cy + 36), fill="#263e83")
            draw.rectangle((cx + 4, cy + 12, cx + 10, cy + 19), fill="#b13a34")
            yield image, "subject"
    for width, height in ((320, 180), (180, 320)):
        for shift in range(3):
            image = Image.new("RGB", (width, height))
            draw = ImageDraw.Draw(image)
            for column, color in enumerate(("#c88e54", "#496e87", "#26363c", "#e594aa")):
                x = column % 2 * width // 2
                y = column // 2 * height // 2
                draw.rectangle((x, y, x + width // 2, y + height // 2), fill=color)
            draw.line((0, height // 2 + shift, width, height), fill="#111111", width=4)
            yield image, "center"
    for width, height in ((320, 180), (180, 320)):
        image = Image.new("RGBA", (width, height))
        ImageDraw.Draw(image).ellipse((22, 38, 95, 116), fill="#ae3264")
        yield image, "subject"
    for left in (67, 140):
        image = Image.new("RGB", (320, 180), "#a95211")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 90, 319, 179), fill="#1e6e8d")
        draw.rectangle((160, 0, 319, 89), fill="#ad699a")
        draw.rectangle((left, 22, left + 116, 153), fill="#655942")
        yield image, "guided"
        yield image.transpose(Image.Transpose.TRANSPOSE), "guided"
    yield Image.new("RGB", (200, 200), "#b9a98b"), "square"


def test_crop_statistics_and_centering():
    processor = build_image_processor()
    counts = Counter()
    for source, expected in fixtures():
        buffer = BytesIO()
        source.save(buffer, "PNG")
        result = processor.process(buffer.getvalue(), _OPTIONS)
        transform = result.transform
        counts[transform.crop_strategy] += 1
        assert transform.crop_strategy == expected
        with Image.open(BytesIO(result.jpeg)) as output:
            assert output.size == (200, 200)
            if expected == "subject":
                assert transform.background_replaced
                assert output.getpixel((0, 0)) == pytest.approx(_GRAY, abs=1)
                with Image.new("RGB", output.size, _GRAY) as reference:
                    mask = ImageChops.difference(output, reference).convert("L")
                bbox = mask.point([0 if n < 16 else 255 for n in range(256)]).getbbox()
                assert bbox is not None
                x, y, right, bottom = bbox
                assert (x + right) / 2 == pytest.approx(100, abs=3)
                assert (y + bottom) / 2 == pytest.approx(100, abs=3)
                assert min(x, y, 200 - right, 200 - bottom) == pytest.approx(8, abs=3)
            elif expected == "guided":
                assert not transform.background_replaced
                assert transform.crop_box is not None
                x, y, right, bottom = transform.crop_box
                assert right - x == bottom - y == min(source.size)
                assert (x, y) != (
                    (source.width - (right - x)) // 2, (source.height - (bottom - y)) // 2,
                )
            else:
                assert not transform.background_replaced
                side = min(source.size)
                x, y = (source.width - side) // 2, (source.height - side) // 2
                assert transform.crop_box == (x, y, x + side, y + side)
    print(
        f"Photos: {sum(counts.values())}; subject: {counts['subject']}; "
        f"guided: {counts['guided']}; "
        f"center: {counts['center']}; already square: {counts['square']}",
    )
