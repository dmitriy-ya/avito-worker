"""Local catalog adapter. A single CPU session is shared by all items."""

from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np
from PIL import Image

from avito_worker.adapters.images import sam
from avito_worker.adapters.images.finishing import Recipe, finish
from avito_worker.adapters.images.pillow_processor import PillowImageProcessor
from avito_worker.application.stages.photos import RenderedPhoto


class Matte(Protocol):
    def mask(self, image: Image.Image) -> Image.Image: ...


def preserve_reason(alpha: Image.Image) -> str | None:
    a = np.asarray(alpha.resize((160, 160))) > 127
    if a.mean() < 0.25:
        return "small_subject"
    if a.mean() > 0.80:
        return "close_up"
    edges = (a[:3], a[-3:], a[:, :3], a[:, -3:])
    if sum(edge.mean() > 0.15 for edge in edges) >= 2:
        return "clipped"
    return None


class Catalog:
    version = "general244-rgb2400-v1"

    def __init__(self, processor: PillowImageProcessor, model: Matte, sam_root: Path | None = None):
        self.sam_root = sam_root
        self.processor = processor
        self.model = model
        self.lock = Lock()

    def grid(self, content):
        return sam.grid(self.processor.catalog_input(content))

    def segment(self, content: bytes) -> bytes:
        with self.lock:
            pixels = self.processor.catalog_input(content)
            mask = self.model.mask(pixels)
            data = BytesIO()
            mask.save(data, format="PNG")
            return data.getvalue()

    def render(self, content: bytes, mask: bytes | None, role: str, frame: str | None = None):
        with self.lock:
            pixels = self.processor.catalog_input(content)
            if role in {"label", "defect"} or frame == "keep":
                alpha = Image.new("L", pixels.size, 255)
                reason = role if frame != "keep" else "manual"
            else:
                if not mask:
                    raise ValueError("Missing General mask")
                with Image.open(BytesIO(mask), formats=["PNG"]) as source:
                    if source.mode != "L" or source.size != pixels.size:
                        raise ValueError("Invalid General mask")
                    alpha = source.copy()
                if frame and frame.startswith(("+", "-")):
                    if not self.sam_root:
                        raise ValueError("SAM is not configured")
                    alpha = sam.correct(pixels, alpha, frame, self.sam_root)
                reason = None if frame else preserve_reason(alpha)
            output, stats = finish(
                pixels, alpha, Recipe(light="catalog", two_greys=True), preserve=bool(reason)
            )
            stats.update(
                frame=frame,
                provider=self.version,
                light="catalog",
                preserve_reason=reason,
                framing="center_crop" if reason else "optical",
                fill=None if reason else 0.87,
                shadow=not reason,
            )

            def encode(image, quality):
                buf = BytesIO()
                image.save(buf, "JPEG", quality=quality, subsampling=0)
                return RenderedPhoto(buf.getvalue(), stats | {"size": image.width})

            return encode(output, 95), encode(
                output.resize((800, 800), Image.Resampling.LANCZOS), 86
            )
