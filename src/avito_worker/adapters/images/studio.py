"""Standalone local photo transform. No Telegram, database, text model or network."""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


class Studio:
    def __init__(self, weights: Path, *, threads: int = 4, general_only: bool = True):
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "md5").hexdigest()
        expected = (
            "7a35a0141cbbc80de11d9c9a28f52697"
            if general_only
            else "4fab47adc4ff364be1713e97b7e66334"
        )
        if digest != expected:
            raise ValueError(
                "Expected BiRefNet General epoch 244" if general_only else "Expected BiRefNet Lite"
            )
        config = ort.SessionOptions()
        config.intra_op_num_threads = threads
        self.model = ort.InferenceSession(str(weights), config, providers=["CPUExecutionProvider"])

    def mask(self, image):
        small = image.resize((1024, 1024), Image.Resampling.LANCZOS)
        x = np.asarray(small, dtype=np.float32)
        x = x / max(float(x.max()), 1)
        x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        pred = self.model.run(None, {self.model.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[
            0
        ][0, 0]
        pred = 1 / (1 + np.exp(-np.clip(pred, -60, 60)))
        alpha = (pred - pred.min()) / max(float(np.ptp(pred)), 1e-6)
        return Image.fromarray((alpha * 255).astype("uint8")).resize(
            image.size, Image.Resampling.LANCZOS
        )
