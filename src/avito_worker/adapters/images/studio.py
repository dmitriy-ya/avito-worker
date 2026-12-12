"""Standalone local photo transform. No Telegram, database, text model or network."""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter, ImageOps

BG = (243, 243, 241)


class Studio:
    def __init__(self, weights: Path, *, threads: int = 4, general_only: bool = False):
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "md5").hexdigest()
        if general_only and digest != "7a35a0141cbbc80de11d9c9a28f52697":
            raise ValueError("Expected BiRefNet General epoch 244")
        self.biref = digest in {
            "4fab47adc4ff364be1713e97b7e66334",
            "7a35a0141cbbc80de11d9c9a28f52697",
        }
        if not self.biref and digest != "fc16ebd8b0c10d971d3513d564d01e29":
            raise ValueError("Unexpected segmentation weights")
        config = ort.SessionOptions()
        config.intra_op_num_threads = threads
        self.model = ort.InferenceSession(str(weights), config, providers=["CPUExecutionProvider"])

    def mask(self, image):
        small = image.resize((1024, 1024), Image.Resampling.LANCZOS)
        x = np.asarray(small, dtype=np.float32)
        x = x / max(float(x.max()), 1)
        if self.biref:
            x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                [0.229, 0.224, 0.225], dtype=np.float32
            )
        else:
            x -= 0.5
        pred = self.model.run(None, {self.model.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[
            0
        ][0, 0]
        if self.biref:
            pred = 1 / (1 + np.exp(-np.clip(pred, -60, 60)))
        alpha = (pred - pred.min()) / max(float(np.ptp(pred)), 1e-6)
        return Image.fromarray((alpha * 255).astype("uint8")).resize(
            image.size, Image.Resampling.LANCZOS
        )


def compose(image, mask, *, detail=False):
    box = mask.point(lambda p: 255 if p > 100 else 0).getbbox()
    lum = ImageOps.grayscale(image)
    median = float(np.median(np.asarray(lum)[np.asarray(mask) > 100])) if box else 100
    lift = min(0.24, max(0, (142 - median) / 420))
    curve = [round(255 * (v / 255) ** (1 - lift)) for v in range(256)]
    corrected = image.point(curve * 3)
    if detail or not box:
        return (ImageOps.pad(corrected, (1600, 1600), color=BG),) * 2
    left, t, r, b = box
    side = max(1, round(max(r - left, b - t) / 0.87))
    x, y = (r + left - side) // 2, (b + t - side) // 2
    bounds = (x, y, x + side, y + side)
    frame = corrected.transform(
        (1600, 1600), Image.Transform.EXTENT, bounds, Image.Resampling.BICUBIC, fillcolor=BG
    )
    a = mask.transform(frame.size, Image.Transform.EXTENT, bounds, Image.Resampling.BILINEAR)
    shadow = Image.new("L", frame.size)
    shadow.paste(a, (0, 11))
    shadow = shadow.filter(ImageFilter.GaussianBlur(14)).point(lambda p: round(p * 0.16))
    canvas = Image.new("RGB", frame.size, BG)
    canvas.paste((32, 32, 32), (0, 0, *frame.size), shadow)
    canvas.paste(frame, mask=a)
    return frame, canvas
