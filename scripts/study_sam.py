"""SAM 2 Tiny prompted manually in normalized 160 x 160 image coordinates."""

import numpy as np
import onnxruntime as ort
from PIL import Image

# Foreground / background clicks. No contours copied from the comparison models.
CLICKS = {
    "4164": ([(75, 83), (53, 34), (99, 32), (48, 130), (114, 131)], [(80, 20), (134, 78)]),
    "4275": ([(62, 66), (32, 106), (105, 103), (135, 97)], [(111, 47), (52, 143)]),
    "4314": ([(70, 37), (50, 89), (100, 87), (55, 120)], [(80, 86), (129, 72)]),
    "4322": ([(66, 57), (56, 109), (105, 117), (116, 86)], [(84, 99), (79, 20)]),
    "4405": ([(77, 68), (17, 86), (139, 87), (62, 135)], [(31, 74), (129, 66)]),
    "4629": (
        [(75, 73), (31, 115), (43, 81), (117, 97), (82, 122)],
        [(44, 112), (107, 113), (84, 145)],
    ),
    "4634": ([(77, 69), (21, 97), (139, 115), (75, 127)], [(35, 88), (123, 97), (79, 150)]),
    "4638": ([(74, 83), (20, 69), (133, 73), (63, 124)], [(149, 109), (81, 13)]),
    "4642": ([(74, 82), (19, 73), (139, 70), (75, 134)], [(18, 108), (87, 12)]),
    "4707": (
        [(74, 65), (20, 47), (135, 46), (91, 116), (32, 138)],
        [(8, 92), (147, 93), (155, 55), (45, 153)],
    ),
    "4711": (
        [(82, 73), (22, 55), (129, 55), (47, 130), (111, 137)],
        [(142, 92), (146, 52), (18, 87)],
    ),
    "5090": ([(52, 53), (89, 86), (103, 119)], [(116, 140), (22, 105)]),
    "5342": ([(72, 64), (31, 69), (128, 72), (44, 125), (119, 122)], [(11, 97), (84, 23)]),
    "5346": (
        [(68, 75), (27, 96), (132, 96), (61, 125), (114, 123)],
        [(119, 77), (13, 42), (79, 32)],
    ),
    "5362": ([(73, 84), (28, 89), (138, 101), (86, 119)], [(121, 97), (73, 40), (24, 123)]),
    "5366": (
        [(78, 48), (50, 96), (105, 102), (58, 135), (102, 136)],
        [(77, 99), (80, 76), (15, 105)],
    ),
}


class Sam:
    def __init__(self, root, refine=False):
        self.refine = refine
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.encoder, self.decoder = [
            ort.InferenceSession(
                str(root / (n + ".onnx")), options, providers=["CPUExecutionProvider"]
            )
            for n in ("encoder", "decoder")
        ]

    def __call__(self, image, n):
        pixels = (
            np.asarray(image.resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32)
            / 255
        )
        data = ((pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32)
        features = self.encoder.run(None, {"image": data.transpose(2, 0, 1)[None]})
        inputs = {x.name: f for x, f in zip(self.encoder.get_outputs(), features, strict=True)}
        pos, neg = CLICKS[n]
        if self.refine:
            extra = {
                "4638": [(83, 137), (103, 138)],
                "4642": [(78, 141), (121, 139)],
                "5342": [(76, 45)],
                "4634": [(76, 137)],
                "5346": [(105, 119)],
                "4711": [(141, 53)],
            }
            pos = pos + extra.get(n, [])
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
        print(n, best.shape, best.min(), best.max(), scores, flush=True)
        if self.refine:
            # Upsample logits before the nonlinear decision to avoid a stair-stepped contour.
            logits = np.asarray(Image.fromarray(best).resize(image.size, Image.Resampling.BICUBIC))
            return Image.fromarray(
                np.rint(255 / (1 + np.exp(-np.clip(logits * 3, -50, 50)))).astype("uint8")
            )
        return Image.fromarray((best > 0).astype("uint8") * 255).resize(
            image.size, Image.Resampling.LANCZOS
        )
