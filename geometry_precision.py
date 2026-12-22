"""Within-network test: change only the resolution of the same predicted line."""
import argparse
import json
import time

import numpy as np
import torch

from geometry_double import RUNS, double_data
from geometry_trial import Geometry, SEEDS, LAST, SIZE, percent, train

STEPS = (1, 2, 4, 8)


@torch.inference_mode()
def compare(net, inputs, gold, exact, bands):
    stats, records = {}, {}
    for scale in STEPS:
        chunks = [net(x, "drawing", precision=scale) for x in inputs.split(512)]
        score, pred, written = (torch.cat(t) for t in zip(*chunks))
        raw = (pred+1)*(LAST/2)
        if scale == 1:
            original = raw
            base = score > 0
        else:
            assert torch.equal(original, raw), "Different underlying line predictions"
        cols = inputs[:,2].long().view(-1,1)
        index_y = written.gather(1,cols).flatten()
        correct = (score > 0) == gold
        base_ok = base == gold
        n = len(bands)
        near = correct[-n:]
        assert torch.equal(written*scale, (written*scale).round())
        stats[scale] = dict(
            original=percent(correct[:n]), near=percent(near),
            pair=percent(near.view(-1,2).all(1)),
            bands=[percent(near[bands == i]) for i in (1,2,3)],
            raw_mae=(raw-exact).abs().mean().item(),
            ink_mae=(written-exact).abs().mean().item(),
            ties=percent(index_y[-n:] == inputs[-n:,3]),
            gained=int((near & ~base_ok[-n:]).sum()),
            lost=int((~near & base_ok[-n:]).sum()))
        records[f"answers_{scale}"] = (score > 0)[-n:].cpu().numpy()
        records[f"line_{scale}"] = written[-n:].cpu().numpy()
    return stats, records


def main(name):
    if not name.startswith("geometry_") or not name.replace("_","").isalnum():
        raise ValueError("Choose a fresh geometry_ run name")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    rows, old, cut, bands = double_data()
    x = np.arange(SIZE, dtype=np.int32)
    numerators = rows[:,0:1].astype(np.int32)*(LAST-x) + rows[:,1:2].astype(np.int32)*x
    assert np.array_equal((numerators+LAST//2)//LAST,old)
    exact = torch.tensor(numerators[cut:],device="cuda").float()/LAST
    coord = torch.tensor(rows[:,:4],device="cuda")
    side = torch.tensor(rows[:,4],device="cuda",dtype=torch.bool)
    bands = torch.tensor(bands,device="cuda")
    options = torch.tensor(STEPS,device="cuda")
    trial = (coord[cut:],side[cut:],exact,bands)
    out = RUNS / name
    out.mkdir(exist_ok=False)
    report = {"seeds": SEEDS, "train": cut, "test": len(rows)-cut, "runs":{"coarse":[], "fine":[]}}
    legacy = Geometry().cuda().eval()
    legacy.load_state_dict(torch.load(RUNS/"geometry_double/drawing.pt",weights_only=True,map_location="cpu"))
    report["legacy"], _ = compare(legacy,*trial)
    print("old weights", [v["near"] for v in report["legacy"].values()], flush=True)
    start = time.perf_counter()
    for seed in SEEDS:
        g = torch.Generator(device="cuda").manual_seed(seed+1)
        epochs = [torch.randperm(cut, device="cuda",generator=g) for _ in range(3)]
        batches = torch.cat(epochs)[:1200*128].view(1200,128)
        # Randomize readback resolution independently of the example, in both training arms.
        order = torch.rand(1200,128,device="cuda",generator=g).argsort(1)
        schedule = options[order%len(options)].unsqueeze(2)
        for arm, resolution in (("coarse",1),("fine",8)):
            label = ((numerators[:cut]*resolution+LAST//2)//LAST)/resolution
            target = torch.tensor(label,dtype=torch.float32,device="cuda")
            net = train(coord[:cut],side[:cut],target,batches,"drawing",seed,precision_schedule=schedule)
            result, record = compare(net,*trial)
            report["runs"][arm].append(result)
            print(seed,arm,[(m["near"], round(m["ink_mae"],4)) for m in result.values()],flush=True)
            torch.save(net.state_dict(),out/f"{arm}_{seed}.pt")
            if seed == SEEDS[0]:
                np.savez_compressed(out/f"{arm}_paired.npz", rows=rows[-len(bands):], **record)
    report["mean"] = {arm:{p:{key:np.round(np.mean([s[p][key] for s in group],axis=0),5).tolist()
                           for key in group[0][p]} for p in STEPS} for arm,group in report["runs"].items()}
    report["seconds"] = round(time.perf_counter()-start,2)
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("seconds", report["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    main(parser.parse_args().run)
