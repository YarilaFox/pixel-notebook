"""Render selected held-out predictions: python geometry_sheet.py runs/geometry_first"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ASSETS = Path(__file__).resolve().parent / "upstream" / "assets"
INK, MUTED, BORDER = "#172937", "#506373", "#CFD9E0"
ORANGE, BLUE = "#D95B12", "#2563D9"
GREEN, RED = "#097653", "#BD303D"
SCALE = 2
MAX_CASES = 8
WORDS = ("Below", "Above")


def load_cases(path):
    with np.load(path, allow_pickle=False) as data:
        rows, draft, answers = (data[key] for key in ("rows", "draft", "answers"))
    n = len(rows) if rows.ndim else 0
    if not n:
        raise ValueError("rows contains no test cases")
    for name, a, width in (("rows", rows, 5), ("draft", draft, 25), ("answers", answers, 3)):
        if a.shape != (n, width):
            raise ValueError(f"{name}: expected shape ({n}, {width})")
        if a.dtype.kind not in "iu":
            if name != "rows":
                raise ValueError(f"{name}: expected an integer array")
            if a.dtype.kind != "f" or a.dtype.itemsize not in (4, 8):
                raise ValueError("rows: expected an integer, float32 or float64 array")
            if not np.isfinite(a).all():
                raise ValueError("rows: NaN and infinity are not allowed")
    for name, a, upper in (("rows", rows[:, :4], 24), ("draft", draft, 24),
                           ("above", rows[:, 4], 1), ("answers", answers, 1)):
        if a.min() < 0 or a.max() > upper:
            raise ValueError(f"{name}: values must be between 0 and {upper}")
    if rows.dtype.kind == "f":
        if np.any(rows[:, (0, 1, 2, 4)] % 1):
            raise ValueError("yA, yB, xC and above must be integers")
        if np.any(rows[:, 3] % 0.125):
            raise ValueError("yC must be a multiple of 1/8 of a grid cell")
    return rows, draft, answers


def select_cases(rows, answers):
    ok = answers == rows[:, 4:5]
    # At most eight distinct patterns of correct/incorrect answers across three models.
    first = {}
    for i, flags in enumerate(ok):
        first.setdefault(tuple(flags), i)
        if len(first) == MAX_CASES:
            break
    fill = range(min(MAX_CASES, len(rows)))
    return list(dict.fromkeys([*first.values(), *fill]))[:MAX_CASES]


@lru_cache(None)
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(ASSETS / f"LiberationSans-{weight}.ttf"), size * SCALE)


def sheet(rows, draft, answers):
    chosen = select_cases(rows, answers)
    edges = (32, 168, 420, 672, 816, 1016, 1224, 1432)
    centers = [(a + b) // 2 for a, b in zip(edges, edges[1:])]
    header, top, pitch = 110, 194, 232
    bottom = top + pitch * len(chosen)
    width, height = edges[-1] + 32, bottom + 60
    image = Image.new("RGB", (width * SCALE, height * SCALE), "white")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=18, color=INK, bold=False, anchor="mm"):
        draw.text((x * SCALE, y * SCALE), text, font=font(size, bold), fill=color, anchor=anchor)

    def line(points, color, size=1):
        draw.line([(x * SCALE, y * SCALE) for x, y in points], fill=color, width=size * SCALE)

    def dot(x, y, radius, color):
        draw.ellipse(tuple(round(v * SCALE) for v in (x-radius, y-radius, x+radius, y+radius)), fill=color)

    def plot(cx, cy, coords, prediction=None):
        ya, yb, xc, yc = coords
        x0, y0 = cx - 96, cy - 96
        for k in range(25):
            shade = BORDER if k % 6 == 0 else "#EDF1F4"
            x, y = x0 + 8*k, y0 + 8*k
            line([(x, y0), (x, y0+192)], shade)
            line([(x0, y), (x0+192, y)], shade)
        if prediction is not None:
            # The only curve is the 25 recorded y values, in their original x order.
            points = [(x0 + 8*x, y0 + 8*int(y)) for x, y in enumerate(prediction)]
            line(points, BLUE, 2)
        px, py = x0 + 8*xc, y0 + 8*yc
        for x, y, color in ((x0, y0 + 8*ya, INK), (x0+192, y0 + 8*yb, INK), (px, py, ORANGE)):
            dot(x, y, 7, "white")
            dot(x, y, 5.5, color)
        label(x0 - 16, y0 + 8*ya, "A", 16, bold=True)
        label(x0 + 208, y0 + 8*yb, "B", 16, bold=True)
        if prediction is not None:
            for x, y in points:
                # Shrink only overlapping markers, never move a prediction or C.
                overlaps = (x - px)**2 + (y - py)**2 <= (5.5 + 2.5)**2
                dot(x, y, 1 if overlaps else 2.5, BLUE)

    label(32, 38, "Is point C above line AB?", 36, bold=True, anchor="lm")
    label(32, 80, "Selected test cases on a 25 × 25 grid. Values of y increase downward.",
          19, MUTED, anchor="lm")
    dot(1050, 57, 6, ORANGE)
    label(1066, 57, "Point C", 19, bold=True, anchor="lm")
    line([(1184, 57), (1216, 57)], BLUE, 2)
    dot(1200, 57, 3, BLUE)
    label(1228, 57, "Predicted line", 19, bold=True, anchor="lm")

    draw.rectangle((edges[0]*SCALE, header*SCALE, edges[-1]*SCALE, top*SCALE), fill="#EAF0F4")
    draw.rectangle((edges[3]*SCALE, top*SCALE, edges[4]*SCALE, bottom*SCALE), fill="#F3F7FA")
    headings = (("Case", "Row in file"), ("Input", "Three points only"),
                ("Model draft", "25 predicted y-values"), ("Ground truth", "Position of C"),
                ("Direct model", "No drawing task"), ("Control model", "Trained to draw"),
                ("Drawing model", "Trained to draw"))
    for j, (title, subtitle) in enumerate(headings):
        label(centers[j], header + 22, title, 21, bold=True)
        label(centers[j], header + 48, subtitle, 16, MUTED)
    label(centers[5], header + 67, "Line hidden", 16, MUTED, True)
    label(centers[6], header + 67, "Line visible", 16, MUTED, True)

    for r, i in enumerate(chosen):
        cy = top + pitch*r + pitch//2
        ya, yb, xc = map(int, rows[i, :3])
        yc, above = float(rows[i, 3]), int(rows[i, 4])
        yc_text = f"{yc:.3f}".rstrip("0").rstrip(".")
        line([(edges[0], cy-pitch//2), (edges[-1], cy-pitch//2)], BORDER)
        label(centers[0], cy-48, f"#{i+1}", 21, bold=True)
        for j, text in enumerate((f"A (0, {ya})", f"B (24, {yb})", f"C ({xc}, {yc_text})")):
            label(centers[0], cy-8+26*j, text, 17, ORANGE if j == 2 else MUTED)
        plot(centers[1], cy, (ya, yb, xc, yc))
        plot(centers[2], cy, (ya, yb, xc, yc), draft[i])
        label(centers[3], cy, WORDS[above], 25, bold=True)
        for x, answer in zip(centers[4:], answers[i]):
            correct = answer == above
            color = GREEN if correct else RED
            label(x, cy-10, WORDS[answer], 25, color, True)
            label(x, cy+18, "Correct" if correct else "Incorrect", 16, color)

    line([(edges[0], bottom), (edges[-1], bottom)], BORDER)
    label(32, bottom+29, "Each blue dot marks a raw model prediction. Case numbers start at 1.",
          17, MUTED, anchor="lm")
    label(edges[-1], bottom+29, f"Showing {len(chosen)} of {len(rows):,} cases", 17, MUTED, True, "rm")
    return image.resize((width, height), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render selected test cases")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    output = args.run / "sheet.png"
    sheet(*load_cases(args.run / "examples.npz")).save(output)
    print(output)
