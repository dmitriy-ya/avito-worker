"""Offline studio background experiment using the frozen Study 2 sources and masks."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps
from study2 import CONTEXT, ORDER, get_mask, source

from avito_worker.adapters.images.catalog import preserve_reason
from avito_worker.adapters.images.finishing import Recipe, _subject_bounds, apply_light, finish

OUT = Path("data/study3")
RECIPE = Recipe(light="catalog", two_greys=True)
SIDE = RECIPE.size
SIZE = (SIDE, SIDE)
ALL = Image.new("L", SIZE, 255)
VARIANTS = {
    "A": ("Как в боте", "Ровный серый · штатная тень"),
    "B": ("Выраженная тень", "Ровный серый · одна тень 40%"),
    "C": ("Двойная тень", "Контактная и рассеянная · ровный фон"),
    "D": ("Мягкий свет", "Градиент · коррекция вещи до сборки"),
    "E": ("Мягкий свет", "Градиент · коррекция всего кадра после"),
    "F": ("Светлый ламинат", "Крупный рисунок · до сборки"),
    "G": ("Светлый ламинат", "Крупный рисунок · после сборки"),
    "H": ("Тёмный ламинат", "Мелкий рисунок · до сборки"),
    "I": ("Тёмный ламинат", "Мелкий рисунок · после сборки"),
    "J": ("Приглушённый дуб", "Светлый ламинат · меньше контраста, мягкий свет"),
    "L": ("Дуб · короткая тень", "Как J · ближе к полу, без эффекта парения"),
    "K": ("Матовая бумага", "Тёплый серый · рассеянный свет и зерно"),
}


def backgrounds():
    files = sorted(Path("data/background").glob("*.jpg"))
    if len(files) != 2:
        raise ValueError("Expected two floor samples")
    result = []
    for path in files:
        with Image.open(path) as im:
            result.append(ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), SIZE))
    return result


def surface(grey, wood):
    y, x = np.ogrid[0 : 1 : complex(SIDE), 0 : 1 : complex(SIDE)]
    light = np.exp(-((x - 0.22) ** 2 + (y - 0.18) ** 2) / 0.56) - 0.45
    gradient = Image.fromarray(np.rint(grey + light * 42).astype("uint8")).convert("RGB")
    texture = np.random.default_rng(42).normal(0, 2.2, SIZE)
    tone = (166 if grey == 160 else 110) + 35 * light + texture
    paper = Image.fromarray((tone[:, :, None] + [4, 2, -2]).astype("uint8"))
    muted = ImageEnhance.Contrast(wood[0]).enhance(0.50).filter(ImageFilter.GaussianBlur(1.25))
    muted = Image.blend(muted, gradient, 0.32)
    return gradient, muted, paper


def shade(alpha, layers):
    """Stack independent occlusion layers without wrapping at the edges."""
    light = ALL.copy()
    for dx, dy, radius, strength in layers:
        shadow = Image.new("L", SIZE)
        shadow.paste(alpha, (dx, dy))
        light = ImageChops.multiply(
            light,
            shadow.filter(ImageFilter.GaussianBlur(radius)).point(
                lambda v: 255 - round(strength * v)
            ),
        )
    return light.convert("RGB")


def save(n, key, im, *, out=OUT):
    folder = out / n
    folder.mkdir(exist_ok=True, parents=True)
    im.save(folder / f"{key}.jpg", quality=95, subsampling=0)
    im = im.copy()
    im.thumbnail((520, 520), Image.Resampling.LANCZOS)
    im.save(folder / f"{key}-sm.jpg", quality=87)


def study_inputs(n):
    im = source(n)
    if n in CONTEXT:
        with Image.open(f"data/benchmark/IMG_{n}.png") as m:
            alpha = m.convert("L")
    else:
        alpha = get_mask(n, "general")
    return im, alpha


def render(n, wood, *, out=OUT, inputs=None, papers=None, test_edges=False, reuse=False):
    im, alpha = inputs or study_inputs(n)

    def export(key, image):
        if not reuse or key in "MNOP":
            save(n, key, image, out=out)

    export("source", im)
    reason = preserve_reason(alpha)
    control, stats = finish(im, alpha, RECIPE, preserve=bool(reason))
    export("A", control)
    if reason and not test_edges:
        return {"keep": reason}
    bounds = stats["crop_box"] if reason else _subject_bounds(im, alpha, RECIPE)

    def square(img):
        if reason:
            return img.resize(SIZE, Image.Resampling.LANCZOS, box=tuple(bounds))
        return img.transform(SIZE, Image.Transform.EXTENT, bounds, Image.Resampling.BICUBIC)

    raw, a = square(im), square(alpha)
    if reason:
        lit = control
        stats["grey"] = 160 if stats["median_out"] < 136 or stats["p05"] < 32 else 76
    else:
        lit, _ = apply_light(raw, a, RECIPE)
    flat = Image.new("RGB", SIZE, (stats["grey"],) * 3)
    strong = Image.new("L", SIZE)
    strong.paste(a, (0, round(SIDE * 0.009)))
    strong = strong.filter(ImageFilter.GaussianBlur(SIDE * 0.011)).point(lambda v: round(v * 0.40))
    single = flat.copy()
    single.paste((12, 12, 12), (0, 0, SIDE, SIDE), strong)
    export("B", Image.composite(lit, single, a))
    shadow = shade(a, [(2, 4, 5, 0.42), (10, 17, 26, 0.31)])
    gradient, muted, paper = surface(stats["grey"], wood)
    short = shade(a, [(1, 2, 3, 0.46), (4, 7, 16, 0.26)])
    export("L", Image.composite(lit, ImageChops.multiply(muted, short), a))
    metrics = {"grey": stats["grey"], "shifts": {}}
    if reason:
        metrics["detail"] = reason
    core = np.asarray(a.filter(ImageFilter.GaussianBlur(4))) >= 253
    reference = np.asarray(lit.convert("L"))[core].astype(float)
    surfaces = dict(zip("CDFHJK", [flat, gradient, *wood, muted, paper], strict=True))
    surfaces.update(papers or {})
    for key, bg in surfaces.items():
        base = ImageChops.multiply(bg, shadow)
        export(key, Image.composite(lit, base, a))
        if key in "DFHO":
            post = chr(ord(key) + 1)
            corrected, _ = apply_light(Image.composite(raw, base, a), ALL, RECIPE)
            export(post, corrected)
            delta = np.asarray(corrected.convert("L"))[core] - reference
            metrics["shifts"][post] = [
                round(float(f(delta)), 2)
                for f in (np.mean, lambda d: np.mean(abs(d)), lambda d: np.percentile(abs(d), 95))
            ]
    return metrics


if __name__ == "__main__":
    wood = backgrounds()
    results = {}
    for number in ORDER + sorted(CONTEXT):
        results[number] = render(number, wood)
        print(number, results[number], flush=True)
        (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
