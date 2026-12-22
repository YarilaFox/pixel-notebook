"""Assemble separate test cells from saved readback strips, with no model or font rendering."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from drawings import ROOT, WORDS, N_TRAIN, N_TEST


def preview(run):
    run = run.resolve()
    if run.parent != ROOT / "runs" or not run.name.startswith("shifted"):
        raise ValueError("Expected a shifted run in runs/")
    ocr = run / "ocr"
    offsets = [-12, 0, 12]
    seed = 2026
    rng = np.random.default_rng(seed)
    samples = [int(i) * len(WORDS) + c for c in range(len(WORDS))
               for i in rng.choice(N_TEST, size=2, replace=False)]
    rng.shuffle(samples)
    # readback interleaves classes, then shuffles the OCR input sheets.
    correct = set(range(len(WORDS) * N_TEST))
    slots = {}
    for dx in offsets:
        rows = json.loads((ocr / f"words_{dx}.json").read_text(encoding="utf-8"))
        sheet = np.asarray(Image.open(ocr / f"strips_{dx}.png"))
        strips = sheet.reshape(-1, 16, 8, 64).transpose(0, 2, 1, 3).reshape(-1, 16, 64)
        correct.intersection_update(r["i"] for r in rows if r["text"] == r["expected"])
        for row, strip in zip(rows, strips, strict=True):
            slots[dx, row["i"]] = strip

    images = np.stack([np.load(ROOT / "data" / f"{c}_{N_TRAIN + N_TEST}.npy",
                               allow_pickle=False)[N_TRAIN:] for c in WORDS], axis=1)
    selected = torch.from_numpy(images.reshape(-1, 1, 28, 28)[samples])
    pictures = F.interpolate(selected.float(), size=32, mode="bilinear", align_corners=False)
    pictures = (255 - pictures[:, 0]).round().byte().numpy()
    pitch, gap = 66, 8
    group = 3 * pitch + gap
    grid = np.full((5 * pitch + 2, 6 * pitch + gap + 2), 204, dtype=np.uint8)
    for j, i in enumerate(samples):
        top = 2 + pitch * (j // 2)
        for k, dx in enumerate(offsets):
            left = 2 + group * (j % 2) + pitch * k
            cell = grid[top:top+64, left:left+64]
            cell[:] = 255
            cell[8:40, 16+dx:48+dx] = pictures[j]
            cell[47] = 191
            cell[48:] = slots[dx, i]
    image = Image.fromarray(grid)
    image.resize((image.width * 4, image.height * 4), Image.Resampling.NEAREST).save(run / "preview.png")
    info = dict(seed=seed, sample_ids=samples, offsets=offsets, exact_at_all=len(correct),
                total=len(WORDS) * N_TEST)
    (run / "preview.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    preview(parser.parse_args().run)
