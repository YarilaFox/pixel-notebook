"""Fixed-grid black-on-white fraction and answer rasters."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _glyphs():
    path = Path(__file__).resolve().parent / "upstream/assets/LiberationMono-Regular.ttf"
    font = ImageFont.truetype(str(path), 16)
    image = Image.new("L", (110, 16), 255)
    draw = ImageDraw.Draw(image)
    draw.fontmode = "1"
    for i, char in enumerate("0123456789+"):
        draw.text((10*i, 0), char, font=font, fill=0)
    return np.asarray(image).reshape(16, 11, 10).transpose(1, 0, 2)


_INK = _glyphs()


def _digits(canvas, value, right, top):
    # The units cell stays fixed even when the tens cell is empty.
    for digit in reversed(str(value)):
        canvas[top:top+16, right-10:right] = _INK[int(digit)]
        right -= 10


def formula(a: int, b: int, c: int, wide: bool) -> np.ndarray:
    """Render (a+b)/c with a wide bar, or a + b/c with a short bar."""
    if not (1 <= a <= 99 and 1 <= b <= 99 and 2 <= c <= 6):
        raise ValueError("Expected a,b in 1..99 and c in 2..6")
    page = np.full((40, 80), 255, dtype=np.uint8)
    # In the short form the whole term and plus align with the bar.
    top = 1 if wide else 11
    _digits(page, a, 28, top)
    page[top:top+16, 35:45] = _INK[10]
    _digits(page, b, 68, 1)
    start = 6 if wide else 46
    page[19, start:74] = 0
    _digits(page, c, (start+74)//2 + 5, 21)
    return page


def number(n: int) -> np.ndarray:
    """Render a right-aligned answer with up to three digits."""
    if not 0 <= n <= 199:
        raise ValueError("Expected n in 0..199")
    line = np.full((16, 32), 255, dtype=np.uint8)
    _digits(line, n, 31, 0)
    return line
