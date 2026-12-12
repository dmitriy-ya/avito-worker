"""Curated local exports for the December study only. No cloud output is used."""

import shutil
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from avito_worker.adapters.images.studio import compose

ROOT = Path("data/photo-study")
# Manual mask corrections on a 400 x 400 normalized coordinate grid.
OUTLINES = {
    "4707": [
        (20, 90),
        (89, 73),
        (91, 64),
        (136, 60),
        (160, 49),
        (192, 54),
        (241, 50),
        (292, 68),
        (326, 82),
        (351, 77),
        (364, 149),
        (330, 166),
        (335, 279),
        (357, 357),
        (295, 358),
        (264, 348),
        (138, 366),
        (46, 375),
        (67, 278),
        (77, 225),
        (71, 158),
        (39, 149),
    ],
    "4711": [
        (26, 121),
        (84, 102),
        (158, 70),
        (226, 67),
        (303, 95),
        (344, 104),
        (356, 143),
        (347, 158),
        (312, 184),
        (314, 283),
        (329, 388),
        (268, 373),
        (177, 368),
        (51, 380),
        (58, 321),
        (79, 260),
        (82, 176),
        (44, 167),
    ],
    "5346": [
        (38, 205),
        (69, 155),
        (73, 127),
        (111, 109),
        (163, 98),
        (180, 105),
        (224, 88),
        (241, 103),
        (300, 117),
        (337, 143),
        (370, 200),
        (366, 258),
        (358, 268),
        (369, 308),
        (260, 345),
        (225, 340),
        (208, 348),
        (106, 342),
        (113, 295),
        (48, 305),
    ],
    "5362": [
        (17, 207),
        (55, 152),
        (141, 119),
        (161, 119),
        (163, 110),
        (228, 113),
        (307, 125),
        (376, 187),
        (363, 309),
        (308, 310),
        (245, 322),
        (120, 321),
        (93, 310),
        (54, 252),
    ],
    "4275": [
        (20, 220),
        (84, 146),
        (93, 111),
        (221, 112),
        (241, 190),
        (297, 166),
        (397, 209),
        (387, 224),
        (400, 229),
        (400, 257),
        (280, 355),
        (24, 309),
    ],
}
HOLES = {
    "4322": [(174, 209), (198, 178), (216, 193), (222, 254), (228, 338), (208, 293)],
    "5366": [(149, 209), (193, 159), (217, 186), (239, 193), (190, 341), (165, 229)],
    "5362": [(292, 194), (313, 185), (315, 239), (308, 289), (299, 277), (289, 227)],
}


def polygon(size, points):
    layer = Image.new("L", size)
    ImageDraw.Draw(layer).polygon(
        [(round(x * size[0] / 400), round(y * size[1] / 400)) for x, y in points], 255
    )
    return layer.filter(ImageFilter.GaussianBlur(1.7))


def select():
    folder = ROOT / "selection"
    folder.mkdir(exist_ok=True)
    for p in sorted((ROOT / "source").glob("IMG_*.jpg")):
        n = p.stem[4:]
        mode = "local" if n in {"4629", "5090", "4317", "4324", "5344", "5350"} else "biref"
        if n not in OUTLINES and n not in HOLES:
            shutil.copyfile(ROOT / mode / p.name, folder / p.name)
            continue
        im = Image.open(p).convert("RGB")
        mask = Image.open(ROOT / "masksbiref" / (p.stem + ".png")).convert("L")
        if n in OUTLINES:
            mask = ImageChops.darker(mask, polygon(im.size, OUTLINES[n]))
        if n in HOLES:
            mask = ImageChops.subtract(mask, polygon(im.size, HOLES[n]))
        compose(im, mask)[1].save(folder / p.name, quality=95, subsampling=0)


if __name__ == "__main__":
    select()
