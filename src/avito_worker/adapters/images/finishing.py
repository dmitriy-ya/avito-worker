"""Catalog R. Pure, deterministic rendering from oriented RGB pixels and a General mask."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

SIDE = 1600
PAPER_LEVEL = 78


def _subject_bounds(image, alpha):
    box = alpha.point(lambda x: 255 if x >= 128 else 0).getbbox()
    if not box:
        raise ValueError("Empty subject")
    left, top, right, bottom = box
    fill = 0.87
    extent = max(right - left, bottom - top) / fill
    cx, cy = (right + left) / 2, (top + bottom) / 2
    y, x = np.nonzero(np.asarray(alpha.resize((160, 160))) >= 128)
    if x.size:
        # Limited optical shift keeps the shorter margin at least 4% of the square.
        cx += float(
            np.clip(
                ((x.mean() + 0.5) * image.width / 160 - cx) * 0.30,
                -0.024 * extent,
                0.024 * extent,
            )
        )
        cy += float(
            np.clip(
                ((y.mean() + 0.5) * image.height / 160 - cy) * 0.30 + 0.009 * extent,
                -0.024 * extent,
                0.024 * extent,
            )
        )
    return (cx - extent / 2, cy - extent / 2, cx + extent / 2, cy + extent / 2)


@lru_cache(maxsize=1)
def _paper(side):
    """Read-only surface shared across exports. Keep the RNG independent of global state."""
    y, x = np.ogrid[0 : 1 : complex(side), 0 : 1 : complex(side)]
    light = np.exp(-((x - 0.18) ** 2 + (y - 0.14) ** 2) / 0.48)
    tone = 52 * (light - 0.5) + np.random.default_rng(42).normal(0, 2.2, (side, side))
    rgb = np.rint(tone[:, :, None] + PAPER_LEVEL + [4, 2, -2])
    return Image.fromarray(rgb.clip(0, 255).astype("uint8"))


def _background(alpha):
    scale = alpha.width / SIDE
    light = Image.new("L", alpha.size, 255)
    # Contact and diffuse shadows, with the key light above and to the left.
    for dx, dy, radius, strength in [(2, 4, 5, 0.42), (10, 17, 26, 0.31)]:
        layer = Image.new("L", alpha.size)
        layer.paste(alpha, (round(dx * scale), round(dy * scale)))
        blurred = layer.filter(ImageFilter.GaussianBlur(radius * scale))
        attenuation = blurred.point(lambda v: 255 - round(strength * v))
        light = ImageChops.multiply(light, attenuation)
    return ImageChops.multiply(_paper(alpha.width), light.convert("RGB"))


def _catalog_light(rgb, *, local):
    """Meter the assembled scene once. A common channel gain preserves textile hues."""
    luminance = ImageOps.grayscale(rgb)
    y = np.asarray(luminance, dtype=np.float32)
    p5, mid, p95 = np.percentile(y, [5, 50, 95])
    strength = float(np.clip((154 - mid) / 140, 0.08, 1)) * 0.62
    gain = 1 + strength * (1 - y / 255) ** 1.65
    if local:
        field = (
            luminance.resize((64, 64))
            .filter(ImageFilter.GaussianBlur(6))
            .resize(rgb.size, Image.Resampling.BILINEAR)
        )
        illumination = np.asarray(field, dtype=np.float32)
        gain *= np.clip(1 + (mid - illumination) * 0.0014, 0.90, 1.12)
    pixels = np.asarray(rgb, dtype=np.float32)
    lift = float(np.clip((218 - p95) / 180, 0, 0.42)) * 0.52
    gain *= 1 + lift * np.minimum(y / 80, 1) * (1 - (y / 255) ** 3)
    gain = np.minimum(gain, 255 / np.maximum(pixels.max(axis=2), 1))
    corrected = Image.fromarray(np.rint(pixels * gain[:, :, None]).clip(0, 255).astype("uint8"))
    return corrected, dict(
        white=[1.0, 1.0, 1.0],
        median_in=float(mid),
        median_out=float(np.median(np.asarray(ImageOps.grayscale(corrected)))),
        p05=float(p5),
        p95=float(p95),
    )


def _relight(raw, scene, corrected, mask):
    # Reconstruct the common RGB gain of Catalog, including the highlight cap.
    # This avoids applying alpha twice to pixels on the garment boundary.
    before = np.asarray(scene).max(axis=2)
    after = np.asarray(corrected).max(axis=2)
    gain = after.astype(np.float32) / np.maximum(before, 1)
    rgb = np.asarray(raw, dtype=np.float32) * gain[..., None]
    result = Image.fromarray(np.rint(rgb).clip(0, 255).astype("uint8"))
    return Image.composite(corrected, result, mask.point(lambda v: 255 if v == 255 else 0))


def _composite(raw, alpha):
    background = _background(alpha)
    scene = Image.composite(raw, background, alpha)
    corrected, stats = _catalog_light(scene, local=True)
    garment = _relight(raw, scene, corrected, alpha)
    return Image.composite(garment, background, alpha), stats


def finish(image, alpha, *, preserve=False, side=SIDE):
    if image.size != alpha.size or image.mode != "RGB" or alpha.mode != "L":
        raise ValueError("RGB source and same-size L mask required")
    if preserve:
        extent = min(image.size)
        x = (image.width - extent) // 2
        y = (image.height - extent) // 2
        bounds = (x, y, x + extent, y + extent)
        rgb = image.resize((side, side), Image.Resampling.LANCZOS, box=bounds)
        canvas, stats = _catalog_light(rgb, local=False)
        box = [0, 0, side, side]
    else:
        bounds = _subject_bounds(image, alpha)

        def square(im):
            return im.transform(
                (side, side), Image.Transform.EXTENT, bounds, Image.Resampling.BICUBIC
            )

        a = square(alpha)
        canvas, stats = _composite(square(image), a)
        box = list(a.point(lambda v: 255 if v >= 128 else 0).getbbox())
    return canvas, dict(
        **stats,
        grey=None if preserve else PAPER_LEVEL,
        background="original" if preserve else "charcoal_paper_r",
        box=box,
        preserve=preserve,
        crop_box=list(bounds) if preserve else None,
    )
