"""Where is C relative to AB? Compare training to draw vs also reading one's own line."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from geometry_data import SIZE, dataset

MODES = ("direct", "hidden", "list", "drawing")
SEEDS = (123, 456, 789)
LAST = SIZE - 1


def scan(conv):
    return nn.Sequential(conv(2, 12, 5, padding=2), nn.ReLU(),
                         conv(12, 8, 3, padding=1), nn.ReLU(), nn.Flatten(2))


class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.ends = nn.Sequential(nn.Linear(2,48), nn.SiLU(), nn.Linear(48,48), nn.SiLU())
        self.pencil = nn.Linear(48, SIZE)
        self.read_list = scan(nn.Conv1d)
        self.read_page = scan(nn.Conv2d)
        self.decide = nn.Sequential(nn.Linear(48+4+16,64), nn.SiLU(), nn.Linear(64,32),
                                    nn.SiLU(), nn.Linear(32,1))

    def forward(self, coords, mode, intervene=None, *, precision=None):
        xy = coords.float() / LAST * 2 - 1
        endpoints = self.ends(xy[:, :2])
        # Only A and B are available to the line constructor. It predicts every column.
        pred = self.pencil(endpoints)
        height = (pred.detach()+1) * (LAST/2)
        if precision is None:
            written = height.round().clamp(0,LAST).long()
        else:
            written = ((height*precision).round()/precision).clamp(0,LAST)
        if intervene == "foreign":
            written = written.roll(139, dims=0)
        elif intervene == "empty":
            mode = "hidden"

        cx, cy = coords[:,2].long(), coords[:,3]
        index = cy.long() * SIZE + cx
        point = F.one_hot(index, SIZE*SIZE).float()
        if coords.is_floating_point():
            # Sub-cell C is split between adjacent rows. No answer or true line is needed.
            lower = F.one_hot((index+SIZE).clamp_max(SIZE*SIZE-1), SIZE*SIZE).float()
            point = torch.lerp(point,lower,cy.frac()[:,None])
        point = point.view(-1,SIZE,SIZE)
        point_list = F.one_hot(cx, SIZE).float() * ((cy.float()+1)/SIZE)[:,None]
        by_col = (written.float()+1)/SIZE if mode == "list" else torch.zeros_like(point_list)
        if mode == "drawing":
            raster = F.one_hot(written.long(), SIZE).float()
            if written.is_floating_point():
                # Fractional ink: total mass 1, vertical centroid exactly at 'written'.
                adjacent = F.one_hot((written.long()+1).clamp_max(LAST),SIZE).float()
                raster = torch.lerp(raster,adjacent,written.frac().unsqueeze(2))
            raster = raster.transpose(1,2)
        else:
            raster = torch.zeros_like(point)
        # Read the complete record, without computing the intersection at C in code.
        nums = self.read_list(torch.stack((point_list,by_col),1)).amax(2)
        pixels = self.read_page(torch.stack((point,raster),1)).amax(2)
        answer = self.decide(torch.cat((endpoints,xy,nums,pixels),1)).squeeze(1)
        return answer, pred, written


def percent(t):
    return round(100*t.float().mean().item(),3)


@torch.inference_mode()
def measure(net, mode, coords, above, target, distances=None):
    def run(what=None):
        chunks = [net(z,mode,what) for z in coords.split(512)]
        return tuple(torch.cat(v) for v in zip(*chunks))

    scores, _, ink = run()
    answers = scores > 0
    ok = answers == above
    distance = distances if distances is not None else (coords[:,3]-target.gather(1,coords[:,2:3].long()).squeeze(1)).abs()
    metrics = dict(correct=percent(ok), pair=percent(ok.view(-1,2).all(1)),
                   by_distance=[percent(ok[distance == d]) for d in (1,2,3)])
    if mode != "direct":
        correct_ink = ink == target
        metrics.update(pixels=percent(correct_ink), entire_line=percent(correct_ink.all(1)),
                       mae_cells=(ink-target).abs().float().mean().item())
    if mode in ("drawing","list"):
        for condition in ("foreign","empty"):
            changed = run(condition)[0] > 0
            metrics[condition] = percent(changed == above)
            metrics[condition+"_flip"] = percent(changed != answers)
    return metrics, answers.byte().cpu().numpy(), ink.byte().cpu().numpy()


def train(coords, above, target, batches, mode, seed, *, precision_schedule=None):
    torch.manual_seed(seed)
    net = Geometry().to(coords.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, fused=True)
    for i,ids in enumerate(batches.unbind()):
        opt.param_groups[0]["lr"] = .003 if i < len(batches)*.80 else .0006
        opt.zero_grad(set_to_none=True)
        precision = None if precision_schedule is None else precision_schedule[i]
        scores, pred, _ = net(coords[ids],mode,precision=precision)
        loss = F.binary_cross_entropy_with_logits(scores,above[ids].float())
        if mode != "direct":
            loss = loss + 4 * F.mse_loss(pred,target[ids].float() * (2/LAST) - 1)
        loss.backward()
        opt.step()
    return net.eval()


def main(name, steps):
    if not name.startswith("geometry_") or not name.replace("_","").isalnum():
        raise ValueError("Use a fresh geometry_ run")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rows, lines, cut = dataset()
    assert (rows[:,4].reshape(-1,2) == [1,0]).all()
    distances = np.abs(rows[:,3] - lines[np.arange(len(rows)),rows[:,2]])
    assert set(distances) == {1,2,3} and np.array_equal(distances[::2],distances[1::2])
    inputs = torch.as_tensor(rows[:,:4],dtype=torch.long,device="cuda")
    above = torch.as_tensor(rows[:,4],dtype=torch.bool,device="cuda")
    target = torch.as_tensor(lines,dtype=torch.long,device="cuda")
    out = Path(__file__).resolve().parent / "runs" / name
    out.mkdir(exist_ok=False)
    batch = 128
    report = dict(train=cut,test=len(rows)-cut,seeds=SEEDS,steps=steps,batch=batch,
                  gpu=torch.cuda.get_device_name(),runs={m:[] for m in MODES})
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for seed in SEEDS:
        batches = torch.randint(cut,(steps,batch),device="cuda",
                                generator=torch.Generator(device="cuda").manual_seed(seed+1))
        answer_rows = []
        for mode in MODES:
            net = train(inputs[:cut],above[:cut],target[:cut],batches,mode,seed)
            metrics, answers, ink = measure(net,mode,inputs[cut:],above[cut:],target[cut:])
            print(seed,mode,metrics,"sec",round(time.perf_counter()-start,1),flush=True)
            report["runs"][mode].append(metrics)
            if seed == SEEDS[0]:
                torch.save(net.state_dict(),out/(mode+".pt"))
                if mode != "list":
                    answer_rows.append(answers)
                if mode == "drawing":
                    np.savez_compressed(out/"examples.npz",rows=rows[cut:],draft=ink,
                                        answers=np.stack(answer_rows,axis=1))
    mean = {k:{v:np.round(np.mean([s[v] for s in group],axis=0),2).tolist() for v in group[0]}
            for k,group in report["runs"].items()}
    report.update(mean=mean,seconds=round(time.perf_counter()-start,2),
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                  parameters=sum(p.numel() for p in net.parameters()))
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(mean,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--steps",type=int,default=600)
    args = parser.parse_args()
    main(args.run,args.steps)
