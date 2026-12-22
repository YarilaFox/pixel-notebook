"""Lay out saved pixels only. No model, OCR or replacement text for answers."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
FONT = ROOT / "upstream/assets/LiberationSans-Bold.ttf"
INK, MUTED, TEAL, LINE = "#152b35", "#526572", "#00695f", "#cdd9db"
VARIANTS = [("original", "Original"), ("regular", "Regular weight"),
            ("paraphrase", "Rephrased"), ("shift", "Shifted +6 px")]


def sheet(pixels, items, title, subtitle, dest):
    w, top, step = 1472, 128, 204
    img = Image.new("RGB", (w, top + step*len(items) + 8), "white")
    draw = ImageDraw.Draw(img)

    def text(x, y, s, size=20, fill=INK, anchor="mm"):
        draw.text((x, y), s, font=ImageFont.truetype(str(FONT), size), fill=fill, anchor=anchor)

    def paste(cx, cy, array):
        tile = Image.fromarray(array)
        tile = tile.resize((3*tile.width, 3*tile.height), Image.Resampling.NEAREST)
        img.paste(tile, (cx-tile.width//2, cy-tile.height//2))

    draw.rectangle((0, 0, w, 76), fill=INK)
    text(32, 36, title, 32, "white", "lm")
    text(w-32, 37, subtitle, 20, "#d8ebe7", "rm")
    draw.rectangle((0, 77, w, top-1), fill="#e8f2f0")
    for x, s in [(148, "Sketches"), (570, "First turn"),
                 (1164, "Second turn: two follow-ups")]:
        text(x, 101, s, 20, TEAL)
    for i, (scene, variant, label) in enumerate(items):
        y = top + step*i
        q = pixels[variant+"_prompts"]
        first = pixels[variant+"_first"][scene]
        second = pixels[variant+"_second"][scene]
        draw.line((24, y, w-24, y), fill=LINE, width=2)
        for x in (286, 854, 1164):
            draw.line((x, y+14, x, y+step-14), fill=LINE)
        draw.line((308, y+119, w-24, y+119), fill=LINE)
        text(148, y+35, label, 21, "#b23a1a" if "Error" in label else TEAL)
        for k in range(2):
            paste(90 + k*116, y+114, pixels["sketches"][scene, k])
            cy = y+84+70*k
            paste(448, cy, q[k])
            paste(726, cy, first[k])
            cx = 1008+310*k
            paste(cx, y+34, q[2+k])
            for j in range(2):
                paste(cx, y+84+70*j, second[j, k])
        text(448, y+34, "Question", 18, MUTED)
        text(726, y+34, "First response", 18, MUTED)
    with dest.open("xb") as f:
        img.save(f, format="PNG")


def render(name, report):
    if not name.startswith("dialog") or not name.replace("_", "").isalnum():
        raise ValueError("Expected a dialog run")
    if not report.startswith("test") or not report.replace("_", "").isalnum():
        raise ValueError("Expected a test report")
    out = ROOT / "runs" / name / report
    with np.load(out / "pixels.npz", allow_pickle=False) as archive:
        pixels = dict(archive)
    items = [(i, "original", f"Scene {i+1:02}") for i in range(6)]
    # Include failures for inspection, separately from the unfiltered sample.
    rows = json.loads((out / "readings.json").read_text(encoding="utf-8"))
    failures = [i for i, row in enumerate(rows)
                if [a["text"] for a in row["original"]["first"]] != row["expected_first"]]
    items.extend((i, "original", f"Scene {i+1:02}  /  Error") for i in failures[:2])
    sheet(pixels, items, "Two-turn pixel dialogue", "Original questions   /   Model output at 3× scale",
          out / "examples.png")
    sheet(pixels, [(0, v, label) for v, label in VARIANTS],
          "Only the questions change", "Scene 01   /   Same model",
          out / "variants.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--report", default="test")
    args = parser.parse_args()
    render(args.name, args.report)
