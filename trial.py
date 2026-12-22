"""CUDA trial: the upstream XS network learns to fill a blank caption strip in pixels."""
import argparse
import json
import time

import torch
from PIL import Image
from torch.nn import functional as F

from drawings import ROOT, WORDS, N_TEST, N_TRAIN, pages
from upstream.pixel_models import model


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; not silently benchmarking the CPU")
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=False)
    side, batch = args.side, args.batch
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model.S = side
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    net = model.build("XS").cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0, fused=True)
    images, labels = pages(side)
    ink = torch.as_tensor(images, device="cuda")
    labels = torch.as_tensor(labels, device="cuda").float().div(127.5).sub(1).unsqueeze(1)
    n = len(WORDS)
    strip = side // 4
    draw_size = side // 2
    offset = (side - strip - draw_size) // 2
    test_y = torch.arange(n, device="cuda").repeat(N_TEST)
    test_i = torch.arange(N_TRAIN, N_TRAIN + N_TEST, device="cuda").repeat_interleave(n)

    def inputs(classes, indices):
        x = torch.ones(len(classes), 1, side, side, device="cuda")
        picture = ink[classes, indices].float().unsqueeze(1)
        picture = F.interpolate(picture, size=draw_size, mode="bilinear", align_corners=False)
        x[:, :, offset:offset + draw_size, side // 4:side // 4 + draw_size] -= picture / 127.5
        x[:, :, -strip - 1, :] = 0.5
        return x

    @torch.inference_mode()
    def check(step):
        net.eval()
        errors, examples = [], []
        rng = torch.Generator(device="cuda").manual_seed(812)
        for i in range(0, len(test_y), batch):
            x = inputs(test_y[i:i + batch], test_i[i:i + batch])
            xt = torch.randn(x.shape, device="cuda", generator=rng)
            with torch.autocast("cuda", dtype=amp):
                for k in range(args.draw_steps):
                    t = torch.full((len(x),), k / args.draw_steps, device="cuda")
                    guess = net(x, xt, t).float()
                    xt = xt + (guess - xt) / (args.draw_steps - k)
            caption = xt[:, :, -strip:].clamp(-1, 1)
            errors.append((caption[:, None] - labels[None]).square().mean((2, 3, 4)))
            if i < n * 5:
                x[:, :, -strip:] = caption
                examples.append(x)
        distances = torch.cat(errors)
        pred = distances.argmin(dim=1)
        result = dict(step=step, nearest_correct=int((pred == test_y).sum()), heldout=len(test_y),
                      caption_mse=round(distances[torch.arange(len(pred)), test_y].mean().item(), 5),
                      predictions=torch.bincount(pred, minlength=n).tolist())
        grid = torch.cat(examples)[:n * 5].reshape(5, n, side, side).permute(0, 2, 1, 3).reshape(5 * side, n * side)
        preview = Image.fromarray(((grid + 1) * 127.5).byte().cpu().numpy())
        preview.resize((n * side * 3, 5 * side * 3), Image.Resampling.NEAREST).save(out / f"preview_{step}.png")
        net.train()
        return result

    info = dict(gpu=torch.cuda.get_device_name(), precision=str(amp), torch=torch.__version__,
                params=sum(p.numel() for p in net.parameters()), settings=vars(args), words=list(WORDS.values()))
    print(json.dumps(info), flush=True)
    torch.cuda.reset_peak_memory_stats()
    if not args.benchmark:
        info["before"] = check(0)
        print(info["before"], flush=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        cls = torch.randint(n, (batch,), device="cuda")
        x = inputs(cls, torch.randint(N_TRAIN, (batch,), device="cuda"))
        y = x.clone()
        y[:, :, -strip:] = labels[cls]
        # Use the paper's flow loss, also training from pure noise for the first sampling step.
        t = torch.randn(batch, device="cuda").sigmoid()
        t[::2] = 0
        noise = torch.randn_like(y)
        mix = t.view(-1, 1, 1, 1)
        xt = mix * y + (1 - mix) * noise
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp):
            guess = net(x, xt, t)
            error = ((guess.float() - y) / (1 - mix).clamp(min=0.05)).square()
            loss = error[:, :, -strip:].mean() + 0.1 * error[:, :, :-strip].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = args.lr * min(1, step / 50)
        opt.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"step={step} loss={loss.item():.5f} peak={torch.cuda.max_memory_allocated()/2**20:.0f} MiB", flush=True)
    torch.cuda.synchronize()
    info["train_seconds"] = round(time.perf_counter() - start, 2)
    if not args.benchmark:
        info["after"] = check(args.steps)
        torch.save(net.state_dict(), out / "xs.pt")
    info["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    info["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    (out / "results.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--side", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--draw-steps", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.0004)
    p.add_argument("--benchmark", action="store_true")
    run(p.parse_args())
