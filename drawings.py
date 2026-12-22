"""Small, reproducible Quick, Draw! subset. Source: https://github.com/googlecreativelab/quickdraw-dataset (CC BY 4.0)."""
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
WORDS = {"tree": "дерево", "house": "дом", "sun": "солнце", "apple": "яблоко", "car": "машина"}
N_TRAIN, N_TEST = 2048, 64


def subset(category):
    count = N_TRAIN + N_TEST
    path = ROOT / "data" / f"{category}_{count}.npy"
    if not path.exists():
        url = f"https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{category}.npy"
        limit = count * 784 + 4096
        with urlopen(Request(url, headers={"Range": f"bytes=0-{limit - 1}"}), timeout=25) as r:
            raw = BytesIO(r.read(limit))
        if np.lib.format.read_magic(raw) != (1, 0):
            raise ValueError("Expected NPY v1")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(raw)
        if fortran or dtype != np.uint8 or shape[1:] != (784,) or shape[0] < count:
            raise ValueError("Unexpected Quick Draw format")
        images = np.frombuffer(raw.read(count * 784), dtype=np.uint8).reshape(count, 28, 28)
        path.parent.mkdir(exist_ok=True)
        np.save(path, images, allow_pickle=False)
    return np.load(path, allow_pickle=False)


def pages(side):
    # The picture and the blank line are the only input. Labels never enter the conditioning image.
    images = np.stack([subset(c) for c in WORDS])
    if side < 64 or side % 8:
        raise ValueError("Choose a multiple of 8 >= 64")
    scale = side // 64
    labels = []
    font = ImageFont.truetype(str(ROOT / "upstream/assets/LiberationSans-Bold.ttf"), 13 * scale)
    for word in WORDS.values():
        strip = Image.new("L", (side, side // 4), 255)
        draw = ImageDraw.Draw(strip)
        left, top, right, bottom = draw.textbbox((0, 0), word, font=font)
        draw.text(((side - right - left) // 2, (side // 4 - bottom - top) // 2), word, font=font, fill=0)
        labels.append(np.asarray(strip))
    return images, np.stack(labels)


if __name__ == "__main__":
    for name in WORDS:
        print(name, subset(name).shape, flush=True)
