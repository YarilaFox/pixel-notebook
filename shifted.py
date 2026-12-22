"""Fine-tune the 64px primer XS on translated drawings, without evaluating on test data."""
import argparse
import json
import math
import time

import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from drawings import ROOT, WORDS, N_TRAIN, N_TEST, pages
from upstream.pixel_models import model


def train(name):
    if not name.startswith("shifted") or not name.replace("_", "").isalnum():
        raise ValueError("Use a fresh run name such as shifted_02")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This run requires CUDA with BF16")
    for word in WORDS:
        path = ROOT / "data" / f"{word}_{N_TRAIN + N_TEST}.npy"
        if not path.is_file():
            raise FileNotFoundError(path)

    base = ROOT / "runs" / "primer"
    out = ROOT / "runs" / name
    out.mkdir(exist_ok=False)
    batch, steps, lr, limit = 32, 2200, 0.0002, 115
    torch.manual_seed(43)
    torch.set_num_threads(2)
    model.S = 64
    net = model.build("XS")
    net.load_state_dict(torch.load(base / "xs.pt", map_location="cpu", weights_only=True))
    net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0, fused=True)
    ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.95))

    images, labels = pages(64)
    train_ink = torch.as_tensor(images[:, :N_TRAIN].copy(), device="cuda")
    del images
    pics = F.interpolate(train_ink.reshape(-1, 1, 28, 28).float(), size=32,
                         mode="bilinear", align_corners=False)
    pics = 1 - pics / 127.5
    targets = torch.as_tensor(labels, device="cuda").float().unsqueeze(1) / 127.5 - 1
    columns = torch.arange(16, 48, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    log = []
    for step in range(1, steps + 1):
        idx = torch.randint(len(pics), (batch,), device="cuda")
        dx = torch.randint(-12, 13, (batch, 1, 1, 1), device="cuda")
        dx[:8] = 12 * torch.randint(-1, 2, (8, 1, 1, 1), device="cuda")
        x = torch.ones(batch, 1, 64, 64, device="cuda")
        x[:, :, 8:40].scatter_(3, (columns + dx).expand(-1, 1, 32, -1), pics[idx])
        x[:, :, 47] = 0.5
        y = x.clone()
        y[:, :, 48:] = targets[idx // N_TRAIN]

        # Same pixel flow objective as primer. Half the batch starts from pure noise.
        t = torch.randn(batch, device="cuda").sigmoid()
        t[::2] = 0
        mix = t.view(-1, 1, 1, 1)
        xt = mix * y + (1 - mix) * torch.randn_like(y)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            error = ((net(x, xt, t).float() - y) / (1 - mix).clamp(min=0.05)).square()
            loss = error[:, :, 48:].mean() + 0.1 * error[:, :, :48].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        decay = 0.55 + 0.45 * math.cos(math.pi * step / steps)
        opt.param_groups[0]["lr"] = lr * min(1, step / 50) * decay
        opt.step()
        if step == 1 or step % 4 == 0:
            ema.update_parameters(net)
        elapsed = time.perf_counter() - start
        if step == 1 or step % 200 == 0 or step == steps or elapsed >= limit:
            log.append(dict(step=step, seconds=round(elapsed, 2), loss=loss.item()))
            print(log[-1], flush=True)
        if elapsed >= limit:
            break

    torch.cuda.synchronize()
    settings = dict(name=name, source="primer/xs.pt", seed=43, side=64, batch=batch,
                    draw_steps=5, steps=step, max_steps=steps, max_seconds=limit, lr=lr,
                    train_per_class=N_TRAIN, dx=[-12, 12], anchor_count=8, ema_every=4, ema=0.95)
    info = dict(settings=settings, train_seconds=round(time.perf_counter() - start, 2),
                gpu=torch.cuda.get_device_name(), precision="torch.bfloat16", torch=torch.__version__,
                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20), log=log)
    torch.save(ema.module.state_dict(), out / "xs.pt")
    (out / "results.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out, info["train_seconds"], "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    train(parser.parse_args().name)
