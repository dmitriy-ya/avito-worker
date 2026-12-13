"""Reproducible, mask-aware studio lighting and placement. No model or disk access."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps


@dataclass(frozen=True)
class Recipe:
    light: str = "balanced"
    background: int | None = None
    framing: str = "optical"
    size: int = 1600
    two_greys: bool = False


def _subject_bounds(image, alpha, recipe):
    box = alpha.point(lambda x: 255 if x >= 128 else 0).getbbox()
    if not box:
        raise ValueError("Empty subject")
    left, top, right, bottom = box
    fill = {"tight": 0.94, "box": 0.84, "optical": 0.87}[recipe.framing]
    extent = max(right - left, bottom - top) / fill
    cx, cy = (right + left) / 2, (top + bottom) / 2
    if recipe.framing == "optical":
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


def apply_light(rgb, a, recipe, *, preserve=False):
    """Apply the existing light recipe at export resolution, without compositing."""
    side = recipe.size
    luminance = ImageOps.grayscale(rgb)
    y = np.asarray(luminance, dtype=np.float32)
    inside = np.asarray(a) > 127
    p5, mid, p95 = np.percentile(y[inside], [5, 50, 95])
    # Lift shadows with one shared RGB multiplier. Cap at channel headroom.
    white = np.ones(3)
    if recipe.light != "original":
        strong = recipe.light == "bright"
        strength = float(np.clip((154 - mid) / 140, 0.08, 1)) * (1.15 if strong else 0.62)
        gain = 1 + strength * (1 - y / 255) ** 1.65
        if not preserve:
            # Estimate smooth illumination without letting background pixels darken the edges.
            def blur(im):
                return np.asarray(
                    im.resize((64, 64))
                    .filter(ImageFilter.GaussianBlur(6))
                    .resize((side, side), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )

            local = (
                blur(Image.composite(luminance, Image.new("L", a.size), a))
                * 255
                / np.maximum(blur(a), 1)
            )
            gain *= np.clip(1 + (mid - local) * (0.0025 if strong else 0.0014), 0.90, 1.12)
        pixels = np.asarray(rgb, dtype=np.float32)
        if recipe.light in ("studio", "catalog"):
            # Trial only. A light, nearly achromatic textile may still be cream.
            neutral = inside & (y > 112) & (y < 240) & (np.ptp(pixels, axis=2) < 0.10 * y)
            if recipe.light == "studio" and neutral.sum() > 0.035 * inside.sum():
                sample = np.median(pixels[neutral], axis=0)
                white = np.clip(sample.mean() / sample, 0.968, 1.032)
                pixels *= white.astype(np.float32)
            # Anchor exposure to the lighter fabric, avoiding the darkest blacks.
            lift = float(np.clip((218 - p95) / 180, 0, 0.42))
            if recipe.light == "catalog":
                lift *= 0.52
            gain *= 1 + lift * np.minimum(y / 80, 1) * (1 - (y / 255) ** 3)
        gain = np.minimum(gain, 255 / np.maximum(pixels.max(axis=2), 1))
        rgb = Image.fromarray(np.rint(pixels * gain[:, :, None]).clip(0, 255).astype("uint8"))
    after = float(np.median(np.asarray(ImageOps.grayscale(rgb))[inside]))
    return rgb, dict(
        white=white.tolist(), median_in=float(mid), median_out=after,
        p05=float(p5), p95=float(p95),
    )


def finish(image, alpha, recipe=Recipe(), *, preserve=False):
    if image.size != alpha.size or image.mode != "RGB" or alpha.mode != "L":
        raise ValueError("RGB source and same-size L mask required")
    if recipe.light not in (
        "original",
        "balanced",
        "bright",
        "studio",
        "catalog",
    ) or recipe.framing not in ("optical", "tight", "box"):
        raise ValueError("Invalid recipe")
    if recipe.background is not None and not 0 <= recipe.background <= 255:
        raise ValueError("Invalid grey level")
    side = recipe.size
    if preserve:
        # Keep the original background. Crop before lighting so discarded edges
        # cannot affect the exposure or introduce synthetic pixels.
        extent = min(image.size)
        x = (image.width - extent) // 2
        y = (image.height - extent) // 2
        bounds = (x, y, x + extent, y + extent)
        rgb = image.resize((side, side), Image.Resampling.LANCZOS, box=bounds)
        a = Image.new("L", rgb.size, 255)
    else:
        bounds = _subject_bounds(image, alpha, recipe)

        def square(im):
            return im.transform(
                (side, side), Image.Transform.EXTENT, bounds, Image.Resampling.BICUBIC
            )

        rgb = square(image)
        a = square(alpha)
    rgb, stats = apply_light(rgb, a, recipe, preserve=preserve)
    after, p5 = stats["median_out"], stats["p05"]
    canvas = rgb
    grey = None
    if not preserve:
        grey = recipe.background
        if grey is None:
            grey = 222 if after < 100 else (192 if after < 136 else 76)
            if after >= 136 and p5 < 32:
                grey = 160  # Preserve dark sleeves on a light body.
            if recipe.two_greys:
                grey = 76 if after >= 136 and p5 >= 32 else 160
        canvas = Image.new("RGB", a.size, (grey,) * 3)
        shadow = Image.new("L", a.size)
        shadow.paste(a, (0, round(side * 0.009)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(side * 0.011)).point(
            lambda p: round(p * 0.21)
        )
        canvas.paste((12, 12, 12), (0, 0, side, side), shadow)
        canvas.paste(rgb, mask=a)
    return canvas, dict(
        **stats,
        grey=grey,
        box=list(a.point(lambda v: 255 if v >= 128 else 0).getbbox()),
        preserve=preserve,
        crop_box=list(bounds) if preserve else None,
    )
