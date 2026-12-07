"""Render a compact, numbered contact sheet for Telegram batch review."""

import asyncio
from collections.abc import Mapping
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from avito_worker.adapters.images.pillow_processor import ImageOptions, PillowImageProcessor
from avito_worker.application.batches import ReadableOriginalStore
from avito_worker.domain.batches import Batch
from avito_worker.domain.models import Item

_TILE = 180
_HEADER = 37
_COLUMNS = 4


def _render(titles: Mapping[int, int], thumbnails: list[bytes]) -> bytes:
    rows = (len(titles) + _COLUMNS - 1) // _COLUMNS
    with Image.new("RGB", (_COLUMNS * _TILE, rows * (_TILE + _HEADER)), "#f3f4f6") as sheet:
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=26)
        for index, (photo, group) in enumerate(titles.items()):
            x = index % _COLUMNS * _TILE
            y = index // _COLUMNS * (_TILE + _HEADER)
            draw.rectangle((x, y, x + _TILE - 1, y + _HEADER - 1),
                           fill="#a6372a" if group <= 0 else "#233955")
            label = "X" if group < 0 else f"G{group}"
            draw.text((x + 7, y + 3), f"#{photo}   {label}", font=font, fill="white")
            with Image.open(BytesIO(thumbnails[index])) as thumbnail:
                sheet.paste(thumbnail, (x + 2, y + _HEADER + 2))
        output = BytesIO()
        sheet.save(output, "JPEG", quality=88)
    return output.getvalue()


async def render_batch_sheet(
    batch: Batch, item: Item, originals: ReadableOriginalStore, processor: PillowImageProcessor,
) -> bytes:
    titles = {
        photo: group
        for group, photos in [*sorted(batch.groups.items()), (0, batch.unassigned),
                              (-1, batch.excluded)]
        for photo in photos
    }
    options = ImageOptions(size=_TILE - 4, jpeg_quality=82)
    thumbnails = []
    for photo in titles:
        original = await originals.read(item.photos[photo - 1].original_path)
        result = await asyncio.to_thread(processor.process, original, options)
        thumbnails.append(result.jpeg)
    return await asyncio.to_thread(_render, titles, thumbnails)
