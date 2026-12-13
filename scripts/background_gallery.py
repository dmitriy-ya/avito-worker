"""Generate a local, network-free comparison page next to the study exports."""

import json
from pathlib import Path

from background_study import OUT, VARIANTS
from PIL import Image


def build(out=OUT, variants=VARIANTS):
    metrics = json.loads((out / "metrics.json").read_text())
    for number, row in metrics.items():
        for key in ["source", *(["A"] if "keep" in row else variants)]:
            root = out.parent / row["prior"] if "prior" in row and key not in "MNOP" else out
            for suffix in ["", "-sm"]:
                with Image.open(root / number / f"{key}{suffix}.jpg") as im:
                    if key != "source":
                        side = 520 if suffix else 1600
                        if im.size != (side, side):
                            raise ValueError(f"Incorrect size for {number}/{key}{suffix}")
                    im.verify()
    template = Path(__file__).with_name("background_gallery.html").read_text()
    page = template.replace("__DATA__", json.dumps(list(metrics.items()))).replace(
        "__VARIANTS__", json.dumps(variants, ensure_ascii=False)
    )
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    build()
