"""Offline by default. Only the explicit sandbox command uploads prepared JPEGs."""

import argparse
import asyncio
import hashlib
import io
import json
import time
from pathlib import Path

import aiohttp
from dotenv import dotenv_values
from PIL import Image, ImageOps

ROOT = Path("data/photo-study")
PROMPT = (
    "Create a square professional resale studio product photograph of the exact "
    "garment or garments in this input. Center all visible garments against a light "
    "neutral grey seamless background with a delicate contact shadow and soft even light. "
    "Preserve exact cut, wear, logos, embroidery, lettering, texture and colors. "
    "Do not invent missing parts. For close-ups keep the exact original detail framing."
)


def prepare():
    from pillow_heif import register_heif_opener

    register_heif_opener()
    (ROOT / "source").mkdir(parents=True, exist_ok=True)
    for p in sorted(Path("data/photos").glob("IMG_*")):
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((2400, 2400))
            im.save(ROOT / "source" / (p.stem + ".jpg"), quality=96, subsampling=0)


def fields(mode):
    base = {"outputSize": "1600x1600", "export.format": "jpeg"}
    if mode == "generated":
        return base | {
            "removeBackground": "false",
            "describeAnyChange.mode": "ai.auto",
            "describeAnyChange.prompt": PROMPT,
        }
    if mode == "hybrid":
        return base | {
            "background.color": "F3F3F1",
            "padding": "0",
            "referenceBox": "originalImage",
        }
    return base | {
        "background.color": "F3F3F1",
        "padding": "0.065",
        "shadow.mode": "ai.soft",
        "lighting.mode": "ai.preserve-hue-and-saturation",
    }


async def sandbox(modes, limit):
    key = dotenv_values().get("AW_PHOTOROOM_API_KEY") or ""
    if not key.startswith("sandbox_"):
        raise SystemExit("Sandbox key required")
    gate = asyncio.Semaphore(3)

    async def request(session, mode, p):
        dst = ROOT / mode / p.name
        dst.parent.mkdir(exist_ok=True)
        if dst.exists():
            return
        async with gate:
            data = aiohttp.FormData()
            payload = p.read_bytes()
            data.add_field("imageFile", payload, filename="item.jpg", content_type="image/jpeg")
            for k, v in fields(mode).items():
                data.add_field(k, v)
            t = time.monotonic()
            record = dict(
                mode=mode,
                item=p.stem,
                sha256=hashlib.sha256(payload).hexdigest(),
                params=fields(mode),
            )
            try:
                async with session.post(
                    "https://image-api.photoroom.com/v2/edit",
                    data=data,
                    headers={"x-api-key": key},
                    allow_redirects=False,
                ) as r:
                    record["status"] = r.status
                    if r.status == 200:
                        body = await r.read()
                        with Image.open(io.BytesIO(body)) as im:
                            im.load()
                            record["size"] = im.size
                            if im.format != "JPEG":
                                raise ValueError("Unexpected export")
                        dst.write_bytes(body)
                    else:
                        print(r.status, (await r.text()).replace(key, "***")[:220], flush=True)
            except Exception as e:
                record["error"] = type(e).__name__
            record["seconds"] = round(time.monotonic() - t, 2)
            with (ROOT / "requests.jsonl").open("a") as f:
                print(json.dumps(record), file=f)
            print(
                p.stem,
                mode,
                record.get("status"),
                record.get("error"),
                record["seconds"],
                flush=True,
            )

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=130)) as session:
        await asyncio.gather(
            *(
                request(session, m, p)
                for m in modes
                for p in sorted(
                    (ROOT / ("framed" if m == "hybrid" else "source")).glob("IMG_*.jpg")
                )[:limit]
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "sandbox", "local", "biref"])
    parser.add_argument("--modes", nargs="+", choices=["studio", "hybrid", "generated"])
    parser.add_argument("--limit", type=int, default=20, choices=range(1, 21))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "sandbox":
        asyncio.run(sandbox(args.modes or ["studio"], args.limit))
    else:
        from avito_worker.adapters.images.studio import Studio, compose

        model = "isnet" if args.command == "local" else "biref"
        engine = Studio(ROOT / (model + ".onnx"))
        for folder in [
            args.command,
            ("framed" if model == "isnet" else "framedbiref"),
            ("masks" if model == "isnet" else "masksbiref"),
        ]:
            (ROOT / folder).mkdir(exist_ok=True)
        for p in sorted((ROOT / "source").glob("IMG_*.jpg")):
            t = time.monotonic()
            im = Image.open(p).convert("RGB")
            if p.stem == "IMG_4629":
                im = im.transpose(Image.Transpose.ROTATE_90)
            mask = engine.mask(im)
            mask.save(ROOT / ("masks" if model == "isnet" else "masksbiref") / (p.stem + ".png"))
            frame, local = compose(
                im, mask, detail=p.stem in {"IMG_4317", "IMG_4324", "IMG_5344", "IMG_5350"}
            )
            for name, img in [
                (args.command, local),
                (("framed" if model == "isnet" else "framedbiref"), frame),
            ]:
                img.save(ROOT / name / p.name, quality=95, subsampling=0)
            print(p.stem, round(time.monotonic() - t, 2), flush=True)
