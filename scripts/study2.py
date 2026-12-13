"""Reproducible second study, isolated from Telegram and listing generation."""

import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path("data/study2")
FIRST = Path("data/photo-study")
CONTEXT = {"4317", "4324", "5344", "5350"}
ORDER = [
    "4707",
    "4711",
    "5366",
    "5346",
    "4322",
    "5362",
    "4629",
    "5090",
    "4275",
    "4638",
    "4314",
    "4642",
    "5342",
    "4405",
    "4634",
    "4164",
]


def prepare():
    from pillow_heif import register_heif_opener

    register_heif_opener()
    (FIRST / "source").mkdir(parents=True, exist_ok=True)
    for p in sorted(Path("data/photos").glob("IMG_*")):
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((2400, 2400))
            im.save(FIRST / "source" / (p.stem + ".jpg"), quality=96, subsampling=0)


def source(n):
    im = Image.open(FIRST / "source" / f"IMG_{n}.jpg").convert("RGB")
    return im.transpose(Image.Transpose.ROTATE_90) if n == "4629" else im


def get_mask(n, kind):
    path = FIRST / "masksbiref" if kind == "lite" else ROOT / kind
    return Image.open(path / f"IMG_{n}.png").convert("L")


def segment(mode):
    folder = FIRST / "masksbiref" if mode == "lite" else ROOT / mode
    ROOT.mkdir(parents=True, exist_ok=True)
    if mode in {"general", "lite"}:
        from avito_worker.adapters.images.studio import Studio

        weights = FIRST / "biref.onnx" if mode == "lite" else ROOT / "general.onnx"
        predict = Studio(weights, general_only=mode == "general").mask
    else:
        from study_sam import Sam

        predict = Sam(ROOT, refine=mode == "refined")
    folder.mkdir(exist_ok=True, parents=True)
    for n in ORDER:
        dst = folder / f"IMG_{n}.png"
        if dst.exists():
            continue
        t = time.monotonic()
        im = source(n)
        mask = predict(im) if mode in {"general", "lite"} else predict(im, n)
        mask.save(dst)
        elapsed = round(time.monotonic() - t, 2)
        print(n, elapsed, flush=True)
        with (ROOT / f"{mode}.txt").open("a") as f:
            print(n, elapsed, file=f)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif len(sys.argv) == 2 and sys.argv[1] in ("general", "lite", "sam", "refined"):
        segment(sys.argv[1])
    else:
        raise SystemExit("Choose prepare, general, lite, sam or refined")
