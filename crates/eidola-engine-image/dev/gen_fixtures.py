#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "numpy==2.6.0",
#     "pillow==13.1.0",
#     "torch==2.16.0",
#     "torchvision==0.29.2",
#     "transformers @ git+https://github.com/huggingface/transformers@bca8e2bce57fcb10b418a54c37b8585d35449c16",
# ]
# ///
"""Record what the references make of images: pixels, resizes and patches.

Dev-only: the outputs are committed, and `cargo test` never runs Python.

    uv run --script dev/gen_fixtures.py

Writes, under `tests/fixtures/`:

- `*.jpg`: images drawn here, in the one form of JPEG the crate accepts;
- `images.json`: for each, its size, the SHA-256 of the pixels libjpeg-turbo
  decodes (through Pillow), and, for each model family, the grid of image tokens
  and the SHA-256 of the patches (little-endian f32) its Transformers image
  processor returns, set as the released models' `preprocessor_config.json` and
  `processor_config.json` set it;
- `resizes.json`: for generated pixels (`noise`, which the test repeats) of many
  shapes, the SHA-256 of what torchvision's antialiased resize returns.
"""

import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
import torchvision
import transformers
from PIL import Image, features
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tvF
from transformers.models.muse_glimmer.image_processing_muse_glimmer import (
    MuseGlimmerImageProcessor,
)
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
HALF = {"image_mean": [0.5] * 3, "image_std": [0.5] * 3}
PROCESSORS = {
    "qwen": Qwen2VLImageProcessor(
        size={"longest_edge": 16777216, "shortest_edge": 65536},
        patch_size=16, temporal_patch_size=2, merge_size=2, **HALF,
    ),
    "muse": MuseGlimmerImageProcessor(
        patch_size=14, temporal_patch_size=2, merge_size=2, max_image_tokens=4096,
        resample=1, rescale_factor=0.00392156862745098, **HALF,
    ),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def noise(width, height, seed):
    """Interleaved RGB from a 32-bit linear congruential generator's high bytes."""
    out, state = bytearray(), seed
    for _ in range(width * height * 3):
        state = (state * 1664525 + 1013904223) % 2**32
        out.append(state >> 24)
    return np.frombuffer(bytes(out), np.uint8).reshape(height, width, 3)


def drawing(width, height):
    """Smooth colour, hard edges and fine lines."""
    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    rgb = np.stack([x * 255 // max(width - 1, 1), y * 255 // max(height - 1, 1),
                    (x + 2 * y) % 256], -1)
    rgb[(x // 24 + y // 24) % 5 == 0] = [250, 250, 245]
    rgb[((x // 24 + y // 24) % 5 == 0) & ((x * 7 + y * 3) % 11 < 3)] = [10, 10, 30]
    rgb[(x - width // 2) ** 2 + (y - height // 2) ** 2 < (min(width, height) // 4) ** 2] = [220, 30, 40]
    return rgb.astype(np.uint8)


def segments(data):
    """A JPEG's segments up to its scan header, and the rest."""
    at, found = 2, []
    while True:
        length = int.from_bytes(data[at + 2:at + 4], "big") + 2
        found.append(data[at:at + length])
        at += length
        if found[-1][1] == 0xDA:
            return found, data[at:]


def jpeg(rgb, quality):
    """Pillow's file, its segments put in the accepted order."""
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, "JPEG", quality=quality, subsampling=0, optimize=False)
    found, scan = segments(buffer.getvalue())
    by = {}
    for segment in found:
        by.setdefault(segment[1], []).append(segment)
    tables = []
    for segment in by[0xC4]:
        at = 4
        while at < len(segment):
            size = 17 + sum(segment[at + 1:at + 17])
            tables.append(segment[at:at + size])
            at += size
    quant = b"".join(s[4:] for s in by[0xDB])
    assert len(quant) == 130 and len(tables) == 4
    tables.sort(key=lambda t: (t[0] & 15, t[0] >> 4))
    out = b"\xff\xd8" + by[0xC0][0]
    for i in range(2):
        out += b"\xff\xdb" + (67).to_bytes(2, "big") + quant[i * 65:(i + 1) * 65]
    for table in tables:
        out += b"\xff\xc4" + (len(table) + 2).to_bytes(2, "big") + table
    return out + by[0xDA][0] + scan


IMAGES = [
    # name, pixels, quality
    ("one", drawing(1, 1), 90),
    ("block", drawing(8, 8), 90),
    ("noise", noise(61, 47, 1), 100),
    ("coarse", noise(64, 64, 2), 3),
    ("tall", drawing(3, 600), 90),
    ("wide", drawing(600, 3), 75),
    ("square", drawing(64, 64), 90),
    ("odd", drawing(333, 251), 90),
    ("exact", drawing(448, 224), 95),
    ("screen", drawing(1920, 1080), 60),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    images = []
    for name, rgb, quality in IMAGES:
        data = jpeg(rgb, quality)
        (OUT / f"{name}.jpg").write_bytes(data)
        decoded = Image.open(io.BytesIO(data)).convert("RGB")
        case = {"name": name, "width": decoded.width, "height": decoded.height,
                "pixels": sha(decoded.tobytes()), "patches": {}}
        for family, processor in PROCESSORS.items():
            out = processor(images=[decoded], return_tensors="pt")
            _, rows, columns = out["image_grid_thw"][0].tolist()
            values = out["pixel_values"].numpy().astype("<f4")
            case["patches"][family] = {"rows": rows // 2, "columns": columns // 2,
                                       "values": sha(values.tobytes())}
        images.append(case)

    resizes = []
    rng = random.Random(7)
    shapes = [[rng.randint(1, 200) for _ in range(4)] for _ in range(40)]
    shapes += [[1, 1, 64, 64], [64, 64, 1, 1], [2, 700, 32, 64], [700, 2, 64, 32],
               [100, 50, 100, 90], [100, 50, 90, 50], [50, 50, 50, 50], [1500, 9, 30, 9],
               [900, 700, 896, 704]]
    for seed, (width, height, to_width, to_height) in enumerate(shapes):
        source = torch.from_numpy(noise(width, height, seed).copy()).permute(2, 0, 1)
        case = {"from": [width, height], "to": [to_width, to_height]}
        for filter in ("BICUBIC", "LANCZOS"):
            out = tvF.resize(source, [to_height, to_width],
                             interpolation=InterpolationMode[filter], antialias=True)
            case[filter.lower()] = sha(out.permute(1, 2, 0).contiguous().numpy().tobytes())
        resizes.append(case)

    meta = {"numpy": np.__version__, "pillow": Image.__version__,
            "libjpeg_turbo": features.version_feature("libjpeg_turbo"),
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "transformers": transformers.__version__,
            "transformers_commit": "bca8e2bce57fcb10b418a54c37b8585d35449c16"}
    for name, cases in (("images", images), ("resizes", resizes)):
        text = json.dumps({"meta": meta, "cases": cases}, indent=1)
        (OUT / f"{name}.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
