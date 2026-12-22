"""Pixel-only two-turn model and CUDA training. Run from Pixel-Notebook."""
import argparse
import json
import math
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from drawings import N_TEST, N_TRAIN, ROOT, WORDS, pages


QUESTIONS = ("что слева?", "что справа?", "а другой?", "повтори")
FONT = str(ROOT / "upstream/assets/LiberationSans-Bold.ttf")
DIM = 48


def new_run(name):
    if not name.startswith("dialog") or not name.replace("_", "").isalnum():
        raise ValueError("Choose a new name starting with dialog")
    out = ROOT / "runs" / name
    out.mkdir(exist_ok=False)
    return out


def data():
    for word in WORDS:
        path = ROOT / "data" / f"{word}_{N_TRAIN + N_TEST}.npy"
        if not path.is_file():
            raise FileNotFoundError(path)
    return pages(64)


def questions(texts=QUESTIONS, font_path=FONT, dx=0):
    font = ImageFont.truetype(font_path, 13)
    lines = []
    for text in texts:
        line = Image.new("L", (96, 16), 255)
        draw = ImageDraw.Draw(line)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        x, y = (96-l-r)//2 + dx, (16-t-b)//2
        if x+l < 0 or x+r > 96 or y+t < 0 or y+b > 16:
            raise ValueError("Clipped question")
        draw.text((x, y), text, font=font, fill=0)
        lines.append(np.asarray(line))
    return torch.from_numpy(255 - np.stack(lines)).float() / 255


def page(pictures, question, previous):
    """One grayscale page per example; 1 is black ink, 0 is white."""
    x = pictures.new_zeros(len(pictures), 1, 64, 96)
    x[:, 0, 2:30, 10:38] = pictures[:, 0]
    x[:, 0, 2:30, 58:86] = pictures[:, 1]
    x[:, 0, 32:48, 16:80] = previous
    x[:, 0, 48:64] = question
    return x


def conv(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False),
                         nn.BatchNorm2d(b), nn.SiLU())


class Dialog(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(
            conv(1, 24), conv(24, 32), nn.MaxPool2d(2),
            conv(32, 48), conv(48, 48), nn.MaxPool2d(2),
            conv(48, 64), conv(64, 96), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(96 * 3 * 3, DIM))
        self.history = nn.Sequential(nn.Flatten(), nn.Linear(1024, 128, bias=False),
                                     nn.SiLU(), nn.Linear(128, DIM, bias=False))
        self.query = nn.Sequential(nn.Flatten(), nn.Linear(1536, 64), nn.SiLU(),
                                   nn.Linear(64, 3))
        self.pen = nn.Sequential(nn.Linear(DIM, 256), nn.SiLU(),
                                 nn.Linear(256, 1024), nn.Unflatten(1, (16, 64)))

    def encode_line(self, line):
        return F.normalize(self.history(line).float(), dim=-1, eps=1e-5)

    def features(self, x, question_ids=None):
        images = torch.stack((x[:, :, 2:30, 10:38], x[:, :, 2:30, 58:86]), 1)
        images = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        visual = F.normalize(self.vision(images).float(), dim=-1).view(-1, 2, DIM)
        past = self.encode_line(x[:, :, 32:48, 16:80])
        q = self.query(x[:, :, 48:64] if question_ids is None else question_ids).float()
        # Two spatial biases and one signed content weight, all from question ink.
        similarity = (visual * past[:, None]).sum(-1)
        attention = (q[:, :2] + q[:, 2:] * similarity).softmax(-1)
        mixed = (attention.unsqueeze(-1) * visual).sum(1)
        return mixed, visual

    def forward(self, x, question_ids=None):
        mixed, _ = self.features(x, question_ids)
        return self.pen(8 * mixed).sigmoid()


def augment(pics):
    flat = pics.flatten(0, 1).unsqueeze(1)
    # Small independent translations, rotations, scale changes and reflections.
    random = torch.rand(len(flat), 6, device=pics.device) * 2 - 1
    a, b, c, d, dx, dy = random.unbind(1)
    theta = torch.stack((a.sign() * (1 + .09*b), .16*c, .11*dx,
                         -.16*c*a.sign(), 1 + .09*d, .11*dy), 1).view(-1, 2, 3)
    grid = F.affine_grid(theta, flat.shape, align_corners=False)
    return F.grid_sample(flat, grid, align_corners=False).reshape_as(pics)


def batch(ink, lines, prompts, size):
    n = len(ink)
    turn, direction, first, prompt = torch.randint(0, 2, (4, size), device=ink.device)
    left = torch.randint(n, (size,), device=ink.device)
    right = (left + 2 * direction - 1) % n
    classes = torch.stack((left, right), 1)
    ids = torch.randint(N_TRAIN, classes.shape, device=ink.device)
    pictures = augment(ink[classes, ids])

    # Supervision only: first two prompts ask a side, last two use the prior word.
    q = 2 * turn + prompt
    row = torch.arange(size, device=ink.device)
    prev = lines[classes[row, first]]
    prev = (prev + .04 * torch.randn_like(prev)).clamp(0, 1) * turn[:, None, None]
    target_side = torch.where(turn.bool(), first ^ (1 - prompt), prompt)
    return page(pictures, prompts[q], prev), classes, lines[classes[row, target_side]]


def objective(net, x, classes, target, lines):
    mixed, visual = net.features(x)
    # Align drawings with encodings of their printed strips. Clean strips are
    # training targets, never a lookup table or an extra input to forward().
    text = net.encode_line(lines)
    align = 1 - (visual * text[classes]).sum(-1).mean()
    gram = text @ text.T
    spread = (gram - torch.eye(len(lines), device=x.device)).square().mean()
    logits = net.pen(8 * torch.cat((mixed, text))).float()
    answer = F.binary_cross_entropy_with_logits(logits[:len(x)], target)
    copy = F.binary_cross_entropy_with_logits(logits[len(x):], lines)
    return answer + .25 * copy + .12 * align + .6 * spread


def train(name):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 required")
    images, labels = data()
    out = new_run(name)
    seed, steps, size, limit, lr = 107, 2400, 128, 135, .002
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.cuda.synchronize()
    start = time.perf_counter()
    ink = torch.from_numpy(images[:, :N_TRAIN].copy()).cuda().float() / 255
    del images
    lines = torch.from_numpy(255 - labels).cuda().float() / 255
    prompts = questions().cuda()
    net = Dialog().cuda().to(memory_format=torch.channels_last)
    ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(.94), use_buffers=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01, fused=True)
    log = []
    for step in range(1, steps+1):
        x, cls, y = batch(ink, lines, prompts, size)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(net, x, cls, y, lines)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = lr * min(1, step/80) * (.55 + .45*math.cos(math.pi*step/steps))
        opt.step()
        if step == 1 or step % 4 == 0:
            ema.update_parameters(net)
        if step == 1 or step % 10 == 0:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if step == 1 or step % 200 == 0 or step == steps or elapsed >= limit:
                log.append(dict(step=step, seconds=round(elapsed, 3), loss=loss.item()))
                print(log[-1], flush=True)
            if elapsed >= limit:
                break

    info = dict(seed=seed, train_seconds=round(elapsed, 3), limit_seconds=limit, steps=step,
                max_steps=steps, batch=size, lr=lr, train_per_class=N_TRAIN, offsets=[-1, 1],
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, precision="AMP bfloat16",
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 2),
                parameters=sum(p.numel() for p in net.parameters()), log=log)
    torch.save(ema.module.state_dict(), out / "dialog.pt")
    (out / "train.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out, info["train_seconds"], "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    train(parser.parse_args().name)
