"""Blind OCR of the pixel captions from a saved XS trial. No word list or picture is sent to OCR."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from drawings import ROOT, N_TEST, N_TRAIN, WORDS, pages
from upstream.pixel_models import model

OCR_DIR = ROOT / ".ocr_deps"
sys.path.insert(0, str(OCR_DIR))
from tesserocr import PyTessBaseAPI, PSM, OEM


def reader():
    # Tesseract on Windows fails on absolute paths containing Cyrillic characters.
    return PyTessBaseAPI(path=os.path.relpath(OCR_DIR), lang="rus", psm=PSM.SINGLE_LINE, oem=OEM.LSTM_ONLY,
                         variables={"load_system_dawg": "0", "load_freq_dawg": "0",
                                    "classify_enable_learning": "0"})


def read(ocr, strip):
    w, h = strip.size
    large = strip.resize((5*w, 5*h), Image.Resampling.LANCZOS)
    ocr.SetImage(ImageOps.expand(large, 20, 255))
    text = ocr.GetUTF8Text().strip()
    conf = ocr.MeanTextConf()
    ocr.Clear()
    return text, conf


def controls(ocr, labels):
    # Test both recall on clear text and rejection of blank / non-letter pixels.
    expected = list(WORDS.values())
    clear = [read(ocr, Image.fromarray(a))[0] for a in labels]
    noise = np.random.default_rng(42).integers(0, 256, labels.shape[1:], dtype=np.uint8)
    negatives = [read(ocr, Image.fromarray(a))[0] for a in (np.full_like(noise, 255), noise)]
    if clear != expected or any(t in expected for t in negatives):
        raise RuntimeError(f"OCR controls failed: {clear!r}, {negatives!r}")
    return {"clean": clear, "blank_and_noise": negatives}


@torch.inference_mode()
def generate(net, x, rng, steps):
    z = torch.randn(x.shape, device=x.device, generator=rng)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(steps):
            t = torch.full((len(x),), j / steps, device=x.device)
            z = z + (net(x, z, t).float() - z) / (steps - j)
    return ((z.clamp(-1, 1) + 1) * 127.5).byte().squeeze(1).cpu().numpy()


def summary(rows):
    exact = sum(r["text"] == r["expected"] for r in rows)
    other = sum(r["text"] in WORDS.values() and r["text"] != r["expected"] for r in rows)
    return dict(total=len(rows), exact=exact, wrong_word=other, unmatched=len(rows)-exact-other,
                exact_pct=round(100*exact/len(rows), 2))


def evaluate(run, out, offsets):
    settings = json.loads((run / "results.json").read_text(encoding="utf-8"))["settings"]
    if settings["side"] != 64:
        raise ValueError("This benchmark uses the original 64px caption layout.")
    model.S = 64
    torch.set_num_threads(1)
    net = model.build("XS")
    net.load_state_dict(torch.load(run / "xs.pt", map_location="cpu", weights_only=True))
    net.cuda().eval()
    images, labels = pages(64)
    test = images[:, N_TRAIN:].transpose(1, 0, 2, 3).reshape(-1, 1, 28, 28)
    pics = F.interpolate(torch.as_tensor(test, device="cuda").float(), size=32,
                         mode="bilinear", align_corners=False) / 127.5
    gold = list(WORDS.values()) * N_TEST
    result = {"model": run.name, "scores": {}}
    with reader() as ocr:
        result["controls"] = controls(ocr, labels)
        out.mkdir(parents=True, exist_ok=False)
        for dx in offsets:
            if abs(dx) > 16:
                raise ValueError("Do not crop the input")
            x = torch.ones(len(pics), 1, 64, 64, device="cuda")
            x[:, :, 8:40, 16+dx:48+dx] -= pics
            x[:, :, -17, :] = 0.5
            rng = torch.Generator(device="cuda").manual_seed(812)
            generated = np.concatenate([generate(net, b, rng, settings["draw_steps"])
                                        for b in x.split(settings["batch"])])
            strips = generated[:, -16:]
            rows = []
            for i in np.random.default_rng(7).permutation(len(strips)):
                word, conf = read(ocr, Image.fromarray(strips[i]))
                rows.append({"i": int(i), "text": word, "confidence": conf, "expected": gold[i]})
            # Save the exact inputs to OCR for independent manual inspection, in reading order.
            sheet = np.stack([strips[r["i"]] for r in rows]).reshape(-1, 8, 16, 64)
            sheet = sheet.transpose(0, 2, 1, 3).reshape(-1, 512)
            Image.fromarray(sheet).save(out / f"strips_{dx}.png")
            (out / f"words_{dx}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            result["scores"][dx] = summary(rows)
            print(dx, result["scores"][dx], flush=True)
    (out / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets", type=int, nargs="+", default=[0, -12, 12])
    args = parser.parse_args()
    evaluate(args.run, args.output, args.offsets)
