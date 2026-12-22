"""Teach two new question readers from the original network without changing the scene or answer modules."""
import argparse
import math
import time

import numpy as np
from PIL import Image, ImageFont, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from dialog import Dialog, ROOT, conv, new_run, questions, FONT
from dialog_check import REGULAR, save_json
from text_control import TextQuery

LEFT = ("что слева?", "слева?", "что там слева", "назови слева", "а слева?", "слева кто?",
        "слева что там", "кто слева?", "покажи слева", "слева назови")
RIGHT = tuple(q.replace("слева", "справа") for q in LEFT)
OTHER = ("а другой?", "другой", "а ещё кто?", "что ещё?", "назови второй", "теперь иной",
         "а иной?", "другой кто?", "не этот", "покажи другой")
REPEAT = ("повтори", "снова", "повтори это", "скажи снова", "тот же", "ещё разок",
          "опять", "повтори-ка", "скажи ещё раз", "опять его")
TRAIN = LEFT + RIGHT + OTHER + REPEAT
BASE = ROOT / "runs/dialog_01/dialog.pt"


def pixel_reader():
    return nn.Sequential(conv(1, 32), nn.MaxPool2d(2), conv(32, 64), nn.MaxPool2d(2),
                         conv(64, 96), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(96, 3))


def variants():
    # Keep whole lines in frame, including glyphs that extend below the baseline.
    result = []
    for path in (FONT, REGULAR):
        for size in (12, 13):
            fonts = [ImageFont.truetype(path, s) for s in range(size, 8, -1)]
            for dx in (-9, -4, 0, 4, 9):
                rows = []
                for text in TRAIN:
                    canvas = Image.new("L", (96, 16), 0)
                    draw = ImageDraw.Draw(canvas)
                    for font in fonts:
                        l, t, r, b = draw.textbbox((0, 0), text, font=font)
                        w, h = r-l, b-t
                        if w <= 96 and h <= 16:
                            break
                    else:
                        raise ValueError(f"Oversize training text: {text}")
                    x = min(96-w, max(0, (96-w)//2 + dx))
                    draw.text((x-l, (16-h)//2-t), text, font=font, fill=255)
                    rows.append(np.asarray(canvas))
                result.append(np.stack(rows))
    return torch.from_numpy(np.stack(result)).float().unsqueeze(2) / 255


def base_net():
    net = Dialog()
    net.load_state_dict(torch.load(BASE, weights_only=True, map_location="cpu"))
    return net.eval()


def train(name, seed, steps=700, batch=64):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    pixels = variants().cuda()
    with torch.no_grad():
        # Match the original reader's attention signals, not a table of answers.
        teacher = base_net().query(questions()[:, None]).cuda()
    readers = {"pixel": pixel_reader().cuda(), "text": TextQuery().cuda()}
    ids = readers["text"].encode(TRAIN).cuda()
    targets = teacher.repeat_interleave(len(LEFT), dim=0)
    out = new_run(name)
    opt = torch.optim.AdamW([{"params": m.parameters()} for m in readers.values()], lr=.003)
    stats = dict(steps=steps, seed=seed, batch=batch, train_questions=TRAIN,
                 params={m: sum(p.numel() for p in r.parameters()) for m,r in readers.items()})
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1, steps+1):
        ids_q = torch.randint(len(TRAIN), (batch,), device="cuda")
        styles = torch.randint(len(pixels), (batch,), device="cuda")
        opt.zero_grad(set_to_none=True)
        px = readers["pixel"](pixels[styles, ids_q])
        chars = readers["text"](ids[ids_q])
        losses = [F.mse_loss(y, targets[ids_q]) for y in (px, chars)]
        sum(losses).backward()
        for group in opt.param_groups:
            group["lr"] = .002 * (.55 + .45 * math.cos(math.pi * step / steps))
            torch.nn.utils.clip_grad_norm_(group["params"], 2., error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 200 == 0 or step == steps:
            print(step, [round(l.item(), 5) for l in losses], flush=True)
    torch.cuda.synchronize()
    stats.update(seconds=round(time.perf_counter()-start, 2),
                 peak_tensor_mib=round(torch.cuda.max_memory_allocated()/2**20, 2))
    for kind, reader in readers.items():
        torch.save(reader.state_dict(), out / (kind + ".pt"))
    save_json(out / "settings.json", stats)
    print(stats["seconds"], stats["params"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--seed", type=int, default=483)
    args = parser.parse_args()
    train(args.run, args.seed)
