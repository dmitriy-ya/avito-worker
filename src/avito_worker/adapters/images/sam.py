"""Optional, bounded SAM 2 Tiny corrections on the oriented original."""

import hashlib
import re
from io import BytesIO

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

HASHES = {
    "encoder": "df265cb552475e1b3a6cb57c939e57c95ed849bfc2f985c06efab85d8bca6db9",
    "decoder": "63198f1f1e273d8f2f4a9d1baf926e53a01d78dc50e0674640e1513dc00d9927",
}


def point(mode):
    if not re.fullmatch(r"[+-][A-T](?:[1-9]|1[0-9]|20)", mode):
        raise ValueError("Invalid grid cell")
    return ((ord(mode[1]) - 65) * 8 + 4, int(mode[2:]) * 8 - 4)


def grid(image):
    image.thumbnail((1400, 1400))
    w, h = image.size
    result = Image.new("RGB", (w + 38, h + 38), "#202020")
    result.paste(image, (38, 38))
    draw = ImageDraw.Draw(result, "RGBA")
    size = max(8, min(22, min(w, h) // 25))
    for i in range(20):
        x, y = 38 + w * i / 20, 38 + h * i / 20
        draw.line((x, 38, x, h + 38), fill=(255, 255, 255, 130), width=2)
        draw.line((38, y, w + 38, y), fill=(255, 255, 255, 130), width=2)
        draw.text((x + w / 40, 19), chr(65 + i), anchor="mm", font_size=size)
        draw.text((19, y + h / 40), str(i + 1), anchor="mm", font_size=size)
    out = BytesIO()
    result.save(out, "JPEG", quality=92)
    return out.getvalue()


def correct(image, alpha, mode, root):
    for name, digest in HASHES.items():
        with (root / (name + ".onnx")).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected SAM weights")
    target = point(mode)
    small = np.asarray(alpha.resize((160, 160)))
    pos = []
    for y in range(0, 160, 40):
        for x in range(0, 160, 40):
            yy, xx = np.where(small[y : y + 40, x : x + 40] > 210)
            if len(xx) < 180:
                continue
            idx = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
            candidate = (x + int(xx[idx]), y + int(yy[idx]))
            if max(abs(a - b) for a, b in zip(target, candidate, strict=True)) > 14:
                pos.append(candidate)
    if not pos:
        raise ValueError("No reliable foreground")
    add = mode.startswith("+")
    prediction = SamTiny(root, refine=True).predict(
        image, pos + [target] if add else pos, [] if add else [target]
    )
    return patch(alpha, prediction, target, add)


def patch(alpha, prediction, target, add):
    # Limit the change to a neighbourhood of the click, feather its boundary.
    region = Image.new("L", (160, 160))
    x, y = target
    ImageDraw.Draw(region).ellipse((x - 15, y - 15, x + 15, y + 15), fill=255)
    region = region.filter(ImageFilter.GaussianBlur(2)).resize(alpha.size)
    combine = ImageChops.lighter if add else ImageChops.darker
    return Image.composite(combine(alpha, prediction), alpha, region)


class SamTiny:
    def __init__(self, root, refine=False):
        import onnxruntime as ort

        self.refine = refine
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.encoder, self.decoder = [
            ort.InferenceSession(
                str(root / (n + ".onnx")), options, providers=["CPUExecutionProvider"]
            )
            for n in ("encoder", "decoder")
        ]

    def predict(self, image, pos, neg):
        pixels = (
            np.asarray(image.resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32)
            / 255
        )
        data = ((pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32)
        features = self.encoder.run(None, {"image": data.transpose(2, 0, 1)[None]})
        inputs = {x.name: f for x, f in zip(self.encoder.get_outputs(), features, strict=True)}
        masks, scores = self.decoder.run(
            None,
            inputs
            | dict(
                point_coords=np.array([pos + neg], np.float32) * 6.4,
                point_labels=np.array([[1] * len(pos) + [0] * len(neg)], np.float32),
                mask_input=np.zeros((1, 1, 256, 256), np.float32),
                has_mask_input=np.zeros(1, np.float32),
            ),
        )
        best = masks[0, int(scores[0].argmax())]
        if self.refine:
            # Upsample logits before the nonlinear decision to avoid a stair-stepped contour.
            logits = np.asarray(Image.fromarray(best).resize(image.size, Image.Resampling.BICUBIC))
            return Image.fromarray(
                np.rint(255 / (1 + np.exp(-np.clip(logits * 3, -50, 50)))).astype("uint8")
            )
        return Image.fromarray((best > 0).astype("uint8") * 255).resize(
            image.size, Image.Resampling.LANCZOS
        )
