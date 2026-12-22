"""Paired evaluation of the fixed pixels, new pixels and text question reader."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from blind_phrases import HELD_OUT
from dialog import data, questions, N_TRAIN, N_TEST, WORDS
from dialog_check import VARIANTS, generate, scenes, save_json, rate
from phrasing import TRAIN, base_net, pixel_reader
from readback import reader, read, controls
from text_control import TextQuery


def fresh_scenes(images):
    # Exclude every sketch in the first dialog benchmark. Preserve its held-out pair rule.
    _, used, paired = scenes(images)
    rng = np.random.default_rng(6239)
    pools = []
    for i in range(5):
        available = set(range(N_TRAIN, N_TRAIN+N_TEST)) - set(used[paired == i])
        pools.append(rng.permutation(sorted(available)).tolist())
    pairs = np.array([(i, (i+d) % 5) for i in range(5) for d in (-2, 2)] * 4)
    rng.shuffle(pairs)
    indices = np.array([[pools[a].pop(), pools[b].pop()] for a, b in pairs])
    pixels = torch.tensor(images[pairs, indices]).float()/255
    return pixels, indices, pairs


def cases():
    for name, args in VARIANTS.items():
        yield name, name, args[0], questions(*args)
    for group, rows in HELD_OUT.items():
        for i, terms in enumerate(rows):
            assert set(terms).isdisjoint(TRAIN)
            yield group, f"{group}_{i}", terms, questions(terms)


def benchmark(run, report):
    torch.set_num_threads(1)
    nets = {k: base_net() for k in ["original", "pixel", "text"]}
    nets["pixel"].query = pixel_reader()
    nets["text"].query = TextQuery()
    for key, net in nets.items():
        if key != "original":
            net.query.load_state_dict(torch.load(run / (key + ".pt"), weights_only=True, map_location="cpu"))
        net.cuda().eval()

    imgs, labels = data()
    test = {"old": scenes(imgs), "fresh": fresh_scenes(imgs)}
    folder = run / report
    folder.mkdir(exist_ok=False)
    groups, lines, outputs, truth = {}, {}, {}, {}
    for group, name, strings, q in cases():
        split = "fresh" if group in HELD_OUT else "old"
        pictures, idx, pairs = test[split]
        groups.setdefault(group, []).append(name)
        lines[name] = strings
        truth[name] = np.array(list(WORDS.values()))[pairs]
        for key, net in nets.items():
            text = key == "text"
            prompts = net.query.encode(strings) if text else q
            pred = generate(net, pictures.cuda(), prompts.cuda(), text_control=text)
            for turn in ("first", "second"):
                outputs[key, name, turn] = pred[turn].cpu().numpy()
    np.savez_compressed(folder / "predictions.npz", **{"_".join(k): a for k,a in outputs.items()})
    # Deduplicate pixel-identical strips only. Recognizer never sees the gold word or prompt.
    unique = {a.tobytes() for arr in outputs.values() for a in arr.reshape(-1,16,64)}
    print("distinct captions", len(unique), flush=True)
    decoded = {}
    with reader() as ocr:
        controls(ocr, labels)
        for raw in sorted(unique):
            decoded[raw] = read(ocr, Image.frombytes("L", (64,16), raw))[0]

    def decode(key):
        arr = outputs[key]
        return np.array([decoded[a.tobytes()] for a in arr.reshape(-1,16,64)]).reshape(arr.shape[:-2])

    details, scores = {}, {}
    for group,names in groups.items():
        scores[group] = {}
        for k in nets:
            hits1, hits2 = [], []
            for name in names:
                gold = truth[name]
                one, two = decode((k,name,"first")), decode((k,name,"second"))
                ok1 = one == gold
                ok2 = two == np.stack((gold[:,::-1], gold), axis=2)
                hits1.append(ok1)
                hits2.append(ok2)
                details.setdefault(name, {"questions": lines[name], "expected": gold.tolist()})[k] = dict(
                    first=one.tolist(), second=two.tolist(), by_prompt=[rate(ok1[:,0]),rate(ok1[:,1]),
                    rate(ok2[:,:,0]), rate(ok2[:,:,1])])
            h1, h2 = np.stack(hits1), np.stack(hits2)
            scores[group][k] = dict(first=rate(h1), second=rate(h2), both=rate(h1[...,None] & h2),
                                    other=rate(h2[...,0]), repeat=rate(h2[...,1]))
        print(group, {k:v["both"] for k,v in scores[group].items()}, flush=True)
    save_json(folder / "scores.json", scores)
    save_json(folder / "readings.json", details)
    save_json(folder / "scenes.json", {k:dict(ids=s[1].tolist(),pairs=s[2].tolist()) for k,s in test.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--report",default="paired")
    opt = parser.parse_args()
    benchmark(opt.run,opt.report)
