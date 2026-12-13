"""Validate all offline gallery assets and assemble the standalone study folder."""

import json
from pathlib import Path
from zipfile import ZipFile

from paper_study import OUT
from PIL import Image


def build():
    rows = json.loads((OUT / "metrics.json").read_text())
    files = []
    for n, row in rows.items():
        keys = ["crop"] if "keep" in row else list("OPQRST")
        for key in ["source", *keys]:
            for suffix in ("", "-sm"):
                path = OUT / n / f"{key}{suffix}.jpg"
                with Image.open(path) as im:
                    im.load()
                    size = 520 if suffix else 1600
                    if key != "source" and im.size != (size, size):
                        raise ValueError(f"Invalid export {path}")
                files.append(path)
    template = Path(__file__).with_name("paper_gallery.html").read_text()
    page = OUT / "index.html"
    page.write_text(template.replace("__ROWS__", json.dumps(list(rows.items()))))
    with ZipFile(OUT.with_suffix(".zip"), "w") as archive:
        for path in [page, OUT / "metrics.json", *files]:
            archive.write(path, path.relative_to(OUT))
    print(len(files), "verified JPEG files")


if __name__ == "__main__":
    build()
