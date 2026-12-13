"""Consolidated A–P study. Reuse General masks without touching bot data."""

import json
from pathlib import Path

import numpy as np
from background_study import RECIPE, VARIANTS, backgrounds, render
from PIL import Image
from study2 import CONTEXT, ORDER

ROOT = Path("data/study3-final")
PAPER = {
    "M": ("Бумага · дымка", "Серый 134 · свет сверху слева"),
    "N": ("Бумага · графит", "Серый 106 · свет сверху слева"),
    "O": ("Бумага · уголь", "Серый 78 · свет сверху слева"),
    "P": ("Уголь · после", "Как O · коррекция всей сцены"),
}


def papers(size):
    y, x = np.ogrid[0 : 1 : complex(size), 0 : 1 : complex(size)]
    light = np.exp(-((x - 0.18) ** 2 + (y - 0.14) ** 2) / 0.48)
    grain = np.random.default_rng(42).normal(0, 2.2, (size, size))
    tone = 52 * (light - 0.5) + grain
    return {
        key: Image.fromarray(
            np.rint(tone[:, :, None] + level + [4, 2, -2]).clip(0, 255).astype("uint8")
        )
        for key, level in zip("MNO", [134, 106, 78], strict=True)
    }


def extra_inputs(n):
    cache = ROOT / "cache"
    folder = Path("data/study3-more") if int(n) <= 3 else cache
    with Image.open(cache / f"{n}.png") as im, Image.open(folder / f"{n}-mask.png") as mask:
        return im.convert("RGB"), mask.convert("L")


if __name__ == "__main__":
    from background_gallery import build

    surfaces = papers(RECIPE.size)
    wood = backgrounds()
    rows = {}
    for number in ["03", "01", "02", *ORDER, *sorted(CONTEXT), "04", "05", "06", "07", "08", "09"]:
        inputs = extra_inputs(number) if len(number) == 2 else None
        prior = "study3" if inputs is None else ("study3-more" if int(number) <= 3 else None)
        rows[number] = render(
            number,
            wood,
            out=ROOT,
            inputs=inputs,
            papers=surfaces,
            test_edges=not prior,
            reuse=bool(prior),
        )
        if prior:
            rows[number]["prior"] = prior
        print(number, rows[number].get("keep", "ok"), flush=True)
        (ROOT / "metrics.json").write_text(json.dumps(rows, indent=2))
    build(ROOT, VARIANTS | PAPER)
