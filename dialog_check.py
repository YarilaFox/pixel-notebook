"""Paired tests: generate all turns before passing any strips to OCR."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from dialog import Dialog, FONT, QUESTIONS, data, page, questions
from drawings import N_TEST, N_TRAIN, ROOT, WORDS
from readback import controls, read, reader, summary


SEED = 761
REGULAR = str(ROOT / "upstream/assets/LiberationSans-Regular.ttf")
VARIANTS = {
    "original": (QUESTIONS, FONT, 0),
    "regular": (QUESTIONS, REGULAR, 0),
    "paraphrase": (("слева что?", "справа что?", "а второй?", "ещё раз"), FONT, 0),
    "shift": (QUESTIONS, FONT, 6),
}


def scenes(images):
    rng = np.random.default_rng(SEED)
    n = len(WORDS)
    pairs = np.array([(a, (a+d) % n) for a in range(n) for d in (-2, 2)] * 8)
    rng.shuffle(pairs)
    pools = [(N_TRAIN + rng.permutation(N_TEST)).tolist() for _ in WORDS]
    ids = np.array([[pools[a].pop(), pools[b].pop()] for a, b in pairs])
    assert ids.min() >= N_TRAIN and ids.max() < N_TRAIN + N_TEST
    assert set((pairs[:, 1]-pairs[:, 0]) % n) == {2, n-2}
    pixels = torch.tensor(images[pairs, ids]).float() / 255
    return pixels, ids, pairs


def raster(ink):
    return ((1 - ink) * 255).round().byte()


@torch.inference_mode()
def generate(net, pictures, p, reference=None, *, text_control=False):
    # Axes: scene, initial question, [follow-up question], height, width.
    n = len(pictures)
    blank = pictures.new_zeros(n, 16, 64)

    def draw(question, history):
        if text_control:
            # No pixels of the current question reach the text control.
            empty = pictures.new_zeros(16, 96)
            return raster(net(page(pictures, empty, history), question.expand(n, -1)))
        return raster(net(page(pictures, question, history)))

    def follow(strips):
        # Use exactly the 8-bit pixels sent to OCR, including errors and artifacts.
        history = 1 - strips.float() / 255
        return torch.stack([torch.stack([draw(q, h) for q in p[2:]], dim=1)
                            for h in history.unbind(1)], dim=1)

    first = torch.stack([draw(q, blank) for q in p[:2]], dim=1)
    second = follow(first)
    erased = torch.stack([draw(q, blank) for q in p[2:]], dim=1)
    result = dict(first=first, second=second, erased=erased)
    if reference is not None:
        result["fixed_history"] = follow(reference)
    return result


def transcribe(arrays, labels):
    strips = np.concatenate([a.reshape(-1, 16, 64) for a in arrays])
    readings = np.empty(len(strips), dtype=object)
    with reader() as ocr:
        checks = controls(ocr, labels)
        for i in np.random.default_rng(SEED+1).permutation(len(strips)):
            text, conf = read(ocr, Image.fromarray(strips[i]))
            readings[i] = dict(text=text, confidence=conf)
    groups = []
    offset = 0
    for a in arrays:
        count = a.size // 1024
        groups.append(readings[offset:offset+count].reshape(a.shape[:-2]))
        offset += count
    return checks, groups


def scored(ocr, gold):
    rows = [dict(expected=w, **r) for r, w in zip(ocr.flat, gold.flat, strict=True)]
    hits = np.array([r["text"] == r["expected"] for r in rows]).reshape(gold.shape)
    return summary(rows), hits


def rate(mask):
    return dict(exact=int(mask.sum()), total=mask.size,
                exact_pct=round(100*mask.mean(), 2) if mask.size else None)


def measure(pairs, groups, prompts):
    first, second, erased = (groups[k] for k in ("first", "second", "erased"))
    words = np.array(list(WORDS.values()))[pairs]
    expected = np.stack((words[:, ::-1], words), axis=2)
    main1, ok1 = scored(first, words)
    main2, ok2 = scored(second, expected)
    # The crossed design already contains each counterfactual: flipping the
    # first-question axis changes only the previous strip on the second page.
    swap, _ = scored(second[:, ::-1], expected)
    empty, _ = scored(np.broadcast_to(erased[:, None], expected.shape), expected)
    both = ok1[:, :, None] & ok2
    by_question = {}
    for k in range(2):
        by_question[prompts[k]] = scored(first[:, k], words[:, k])[0]
        by_question[prompts[k+2]] = scored(second[:, :, k], expected[:, :, k])[0]
    fixed = scored(groups.get("fixed_history", second), expected)[0]
    return dict(first=main1, second=main2, questions=by_question, two_turn=rate(both),
                paired_first=rate(ok1.all(1)), paired_context=rate(ok2.all(1)),
                all_six=rate(both.all((1, 2))), swapped_vs_original=swap,
                erased_vs_original=empty, second_if_first_correct=rate(ok2[ok1]),
                fixed_history_second=fixed)


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def check(name, report):
    if not name.startswith("dialog") or not name.replace("_", "").isalnum():
        raise ValueError("Expected a dialog run")
    if not report.startswith("test") or not report.replace("_", "").isalnum():
        raise ValueError("Choose a new report name starting with test")
    run = ROOT / "runs" / name
    weights = run / "dialog.pt"
    torch.set_num_threads(2)
    net = Dialog()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.cuda().eval()
    images, labels = data()
    pictures, ids, pairs = scenes(images)
    out = run / report
    out.mkdir(exist_ok=False)
    pictures = pictures.cuda()
    info = dict(seed=SEED, scenes=len(pictures), test_offsets=[-2, 2],
                sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                torch=torch.__version__, gpu=torch.cuda.get_device_name(), variants={})
    inputs = dict(sketches=raster(pictures).cpu().numpy())
    outputs = {}
    reference = None
    for key, args in VARIANTS.items():
        prompts = questions(*args).cuda()
        inputs[key + "_prompts"] = raster(prompts).cpu().numpy()
        turns = generate(net, pictures, prompts, reference)
        outputs[key] = {k: v.cpu().numpy() for k, v in turns.items()}
        if key == "original":
            reference = turns["first"]
    np.savez_compressed(out / "pixels.npz", **inputs,
                        **{f"{key}_{k}": v for key, d in outputs.items() for k, v in d.items()})
    print("All pixels saved. Starting blind OCR.", flush=True)

    rows = [dict(scene=i+1, classes=c, indices=idx, expected_first=[list(WORDS.values())[j] for j in c])
            for i, (c, idx) in enumerate(zip(pairs.tolist(), ids.tolist()))]
    for key, arrays in outputs.items():
        info["controls"], groups = transcribe(list(arrays.values()), labels)
        readings = dict(zip(arrays, groups, strict=True))
        texts, font, dx = VARIANTS[key]
        metrics = measure(pairs, readings, texts)
        metrics.update(prompts=texts, font=Path(font).name, dx=dx)
        info["variants"][key] = metrics
        print(key, metrics["first"], metrics["second"], metrics["two_turn"], flush=True)
        for i, row in enumerate(rows):
            row[key] = {k: v[i].tolist() for k, v in readings.items()}
    save_json(out / "readings.json", rows)
    save_json(out / "scores.json", info)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--report", default="test")
    args = parser.parse_args()
    check(args.name, args.report)
