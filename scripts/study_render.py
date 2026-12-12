"""Render controlled comparisons from cached masks. No inference or API calls."""

import json

from PIL import Image, ImageChops, ImageFilter
from study2 import CONTEXT, ORDER, ROOT, get_mask, source

from avito_worker.adapters.images.finishing import Recipe, finish

MASKS = {
    "lite": "BiRefNet Lite",
    "general": "BiRefNet General",
    "sam": "SAM 2 · точки",
    "refined": "SAM 2 · уточнение",
}
LIGHTS = {
    "original": "Без коррекции",
    "balanced": "Мягкий свет",
    "bright": "Сильный свет",
    "studio": "Экспозиция + баланс белого",
    "catalog": "Каталог · без сдвига цвета",
}
GREYS = {222: "Светлый", 160: "Средний", 76: "Тёмный"}
FRAMES = {"box": "По центру · 84%", "optical": "Оптический центр · 87%", "tight": "Крупно · 94%"}


def save(folder, n, image):
    path = ROOT / folder
    path.mkdir(exist_ok=True)
    image.save(path / f"IMG_{n}.jpg", quality=95, subsampling=0)


def render(n):
    im = source(n)
    save("source", n, im)
    context = n in CONTEXT
    alpha = Image.new("L", im.size, 255) if context else get_mask(n, "general")
    stats = {}

    def variant(name, recipe, mask=alpha):
        result, stats[name] = finish(im, mask, recipe, preserve=context)
        save(name, n, result)

    if not context:
        for method in MASKS:
            variant("mask-" + method, Recipe("original", 192, "box"), get_mask(n, method))
        for frame in FRAMES:
            variant(frame, Recipe("catalog", 192, frame))
    for light in LIGHTS:
        variant(light, Recipe(light, 192))
    for grey in GREYS:
        variant(str(grey), Recipe("catalog", grey))
    selected = alpha
    if n == "5346":
        # Manual review identified blanket beyond right cuff. Keep General elsewhere.
        selected = alpha.copy()
        region = (1510, 1280, 1740, 1790)
        patch = get_mask(n, "refined").crop(region).point(lambda v: v if v >= 150 else 0)
        blend = Image.new("L", patch.size, 255)
        for y in range(60):
            blend.paste(round(255 * y / 60), (0, y, patch.width, y + 1))
        edge = patch.filter(ImageFilter.GaussianBlur(1))
        selected.paste(ImageChops.darker(alpha.crop(region), edge), region, blend)
    variant("final", Recipe("balanced" if context else "catalog"), selected)
    stats["final"]["patch"] = n == "5346"
    (ROOT / f"{n}.json").write_text(json.dumps(stats, indent=2))
    print(n, stats["final"], flush=True)


if __name__ == "__main__":
    for number in ORDER + sorted(CONTEXT):
        render(number)
