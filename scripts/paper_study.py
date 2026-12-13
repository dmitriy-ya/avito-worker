"""Final O–T comparison on the same subjects as the consolidated background study."""

import json
from pathlib import Path

import numpy as np
from background_final import ROOT, extra_inputs, papers
from background_study import ALL, RECIPE, SIZE, save, shade, study_inputs
from PIL import Image, ImageChops, ImageFilter

from avito_worker.adapters.images.finishing import Recipe, _subject_bounds, apply_light, finish

OUT = Path("data/paper-final")


def offset(paper, change):
    return paper.point(lambda v: max(0, min(255, v + change)))


def adjust_paper(paper, shadow, change):
    return ImageChops.multiply(offset(paper, change), shadow)


def compensate(raw, alpha, paper, shadow):
    # Estimate the necessary pre-darkening on small copies, then render once at 1600.
    size = (256, 256)
    raw, a, bg, sh = [
        im.resize(size, Image.Resampling.LANCZOS) for im in (raw, alpha, paper, shadow)
    ]
    outside = np.asarray(a) < 5
    if not outside.any():
        return -16
    target = np.asarray(adjust_paper(bg, sh, 0).convert("L"))[outside].mean()
    full = Image.new("L", size, 255)
    recipe = Recipe("catalog", size=size[0])
    best = (float("inf"), 0)
    for shift in range(-36, 1, 2):
        scene = Image.composite(raw, adjust_paper(bg, sh, shift), a)
        corrected, _ = apply_light(scene, full, recipe)
        measured = np.asarray(corrected.convert("L"))[outside].mean()
        best = min(best, (abs(measured - target), shift))
    return best[1]


def relight(raw, scene, corrected, mask):
    # Reconstruct the common RGB gain of Catalog, including the highlight cap.
    # This avoids applying alpha twice to pixels on the garment boundary.
    before = np.asarray(scene).max(axis=2)
    after = np.asarray(corrected).max(axis=2)
    gain = after.astype(np.float32) / np.maximum(before, 1)
    rgb = np.asarray(raw, dtype=np.float32) * gain[..., None]
    result = Image.fromarray(np.rint(rgb).clip(0, 255).astype("uint8"))
    return Image.composite(corrected, result, mask.point(lambda v: 255 if v == 255 else 0))


def adaptive_shift(brightness):
    # Dark clothes need more separation from the charcoal surface.
    return int(np.clip(round((120 - brightness) * 0.65), -16, 44))


def render(n, row, paper):
    im, alpha = extra_inputs(n) if len(n) == 2 else study_inputs(n)
    save(n, "source", im, out=OUT)
    if row.get("keep"):
        control, _ = finish(im, alpha, RECIPE, preserve=True)
        save(n, "crop", control, out=OUT)
        return {"keep": row["keep"]}
    if row.get("detail"):
        lit, stats = finish(im, alpha, RECIPE, preserve=True)
        raw, a = [
            img.resize(SIZE, Image.Resampling.LANCZOS, box=tuple(stats["crop_box"]))
            for img in (im, alpha)
        ]
    else:
        bounds = _subject_bounds(im, alpha, RECIPE)
        raw, a = [
            img.transform(SIZE, Image.Transform.EXTENT, bounds, Image.Resampling.BICUBIC)
            for img in (im, alpha)
        ]
        lit, _ = apply_light(raw, a, RECIPE)
    shadow = shade(a, [(2, 4, 5, 0.42), (10, 17, 26, 0.31)])
    base = adjust_paper(paper, shadow, 0)
    scene = Image.composite(raw, base, a)
    o = Image.composite(lit, base, a)
    p, _ = apply_light(scene, ALL, RECIPE)
    q_shift = compensate(raw, a, paper, shadow)
    q_base = adjust_paper(paper, shadow, q_shift)
    q, _ = apply_light(Image.composite(raw, q_base, a), ALL, RECIPE)
    garment = relight(raw, scene, p, a)
    r = Image.composite(garment, base, a)
    s = Image.blend(o, p, 0.5)
    blurred = np.asarray(a.filter(ImageFilter.GaussianBlur(4)))
    core = blurred >= 253
    exterior = blurred <= 2
    p_luma = np.asarray(p.convert("L"), dtype=float)
    t_shift = adaptive_shift(float(np.median(p_luma[core])))
    t = Image.composite(garment, adjust_paper(paper, shadow, t_shift), a)
    result = {"q": q_shift, "t": t_shift, "detail": bool(row.get("detail")), "stats": {}}
    orig = np.asarray(o.convert("L"), dtype=float)
    for key, image in zip("OPQRST", (o, p, q, r, s, t), strict=True):
        save(n, key, image, out=OUT)
        if key in "OP":
            if (ROOT / n / f"{key}.jpg").read_bytes() != (OUT / n / f"{key}.jpg").read_bytes():
                raise ValueError(f"Different control {n} {key}")
        y = np.asarray(image.convert("L"), dtype=float)
        result["stats"][key] = {
            "bg": round(float(y[exterior].mean()), 2) if exterior.any() else None,
            "bg_mae_o": round(float(abs(y - orig)[exterior].mean()), 2) if exterior.any() else None,
            "cloth_mae_p": round(float(abs(y - p_luma)[core].mean()), 3),
        }
    return result


if __name__ == "__main__":
    paper = papers(RECIPE.size)["O"]
    rows = {}
    for number, row in json.loads((ROOT / "metrics.json").read_text()).items():
        rows[number] = render(number, row, paper)
        print(number, rows[number].get("q"), rows[number].get("t"), flush=True)
        (OUT / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
