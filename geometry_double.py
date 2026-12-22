"""Keep all original tasks and add one near-line counterpart per row."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from geometry_trial import Geometry, MODES, SEEDS, LAST, measure, train
from geometry_data import dataset

RUNS = Path(__file__).resolve().parent / "runs"


def double_data():
    rows, lines, cut = dataset()
    a, b, x, y, above = rows.T
    raw = a*(LAST-x)+b*x
    offset = y-lines[np.arange(len(rows)),x]
    # Round to the nearest eighth using integers, then use signed offsets of 1, 2 or 3 eighths.
    close_y = ((8*raw+LAST//2)//LAST + offset)/8
    close = rows.astype(np.float32)
    close[:,3] = close_y
    margin = raw - LAST*close_y
    assert (np.abs(margin) < LAST/2).all() and np.all(margin != 0)
    assert np.all((margin > 0) == above)
    merged = np.concatenate((rows[:cut], close[:cut], rows[cut:], close[cut:])).astype(np.float32)
    assert len(np.unique(merged[:,:4], axis=0)) == 2*len(rows)
    endpoints = np.sort(merged[:,:2], axis=1)
    assert not set(map(tuple,endpoints[:2*cut])) & set(map(tuple,endpoints[2*cut:]))
    targets = np.concatenate((lines[:cut],lines[:cut],lines[cut:],lines[cut:]))
    return merged, targets, cut*2, np.abs(offset[cut:])


def run(name):
    if not name.startswith("geometry_") or not name.replace("_","").isalnum():
        raise ValueError("Use a new geometry_ run name")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    rows, lines, cut, bands = double_data()
    out = RUNS / name
    out.mkdir(exist_ok=False)
    coords = torch.tensor(rows[:,:4], device="cuda")
    above = torch.tensor(rows[:,4], device="cuda",dtype=torch.bool)
    target = torch.tensor(lines, device="cuda")
    bands = torch.tensor(bands, device="cuda")
    n = len(bands)
    assert len(rows) == cut+2*n
    print("training:",cut,"test:",2*n,"unique total:",len(rows),flush=True)
    batch, steps = 128, 1200
    report = dict(train=cut,test=2*n,steps=steps,batch=batch,seeds=SEEDS,baseline={},runs={m:[] for m in MODES})
    t0 = time.perf_counter()
    for seed in SEEDS:
        g = torch.Generator(device="cuda").manual_seed(seed+1)
        # Every example occurs at least twice. Same random order across all four arms.
        epochs = [torch.randperm(cut,device="cuda",generator=g) for _ in range((steps*batch+cut-1)//cut)]
        batches = torch.cat(epochs)[:steps*batch].view(steps,batch)
        predictions = []
        for mode in MODES:
            if seed == SEEDS[0]:
                old = Geometry().cuda().eval()
                old.load_state_dict(torch.load(RUNS/"geometry_first"/(mode+".pt"),weights_only=True,map_location="cpu"))
                report["baseline"][mode] = measure(old,mode,coords[-n:],above[-n:],target[-n:],bands)[0]
            net = train(coords[:cut],above[:cut],target[:cut],batches,mode,seed)
            original = measure(net,mode,coords[cut:cut+n],above[cut:cut+n],target[cut:cut+n],bands)[0]
            near, answers, draft = measure(net,mode,coords[-n:],above[-n:],target[-n:],bands)
            metrics = dict(original=original, near=near, overall=(original["correct"]+near["correct"])/2)
            report["runs"][mode].append(metrics)
            print(seed,mode,"original",original["correct"],"near",near["correct"],"pairs",near["pair"],
                  "overall",round(metrics["overall"],2),flush=True)
            if seed == SEEDS[0]:
                torch.save(net.state_dict(),out/(mode+".pt"))
                if mode != "list":
                    predictions.append(answers)
                if mode == "drawing":
                    np.savez_compressed(out/"examples.npz",rows=rows[-n:],draft=draft,answers=np.stack(predictions,axis=1))
    report["seconds"] = round(time.perf_counter()-t0,2)
    report["mean"] = {k:{s:round(float(np.mean([r[s]["correct"] for r in stats])),3)
                         for s in ("original","near")} for k,stats in report["runs"].items()}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report["mean"],report["seconds"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    run(parser.parse_args().run)
