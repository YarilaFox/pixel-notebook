"""Compare a visible intermediate with a direct answer, holding the training budget fixed."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fraction_ink import formula, number

ROOT = Path(__file__).resolve().parent
ALPHABET = " 0123456789+()/"
SEEDS = (123, 456, 789)


def problems():
    train, test = [], []
    rng = random.Random(2026)
    for c in range(2, 7):
        triples = [(a, b, c) for a in range(c, 37, c) for b in range(c, 61, c)]
        rng.shuffle(triples)
        triples.sort(key=lambda t: t != (8, 4, 2))
        cut = round(len(triples) / 5)
        test.extend(triples[:cut])
        train.extend(triples[cut:])
    assert not set(train).intersection(test)
    # Ordered pairs: long bar first, short bar second.
    return [(a,b,c,wide) for a,b,c in train + test for wide in (True,False)], len(train)*2


def solution(a,b,c,wide):
    assert a % c == b % c == 0
    if wide:
        return a + b, (a+b)//c
    return b//c, a + b//c


def expression(a,b,c,wide):
    return f"({a:2}+{b:2})/{c}" if wide else f"{a:2}+({b:2}/{c})"


def letters(strings):
    t = torch.tensor([[ALPHABET.index(ch) for ch in s] for s in strings])
    return F.one_hot(t, len(ALPHABET)).flatten(1).float()


def ink(images):
    return 1.0 - torch.from_numpy(np.stack(images)).flatten(1).float() / 255


def features(rows, cut, device):
    formulas = [letters([expression(*q) for q in rows]), ink([formula(*q) for q in rows])]
    digits = [letters([f"{v:2}" for v in range(100)]), ink([number(v) for v in range(100)])]
    # Discard only positions constant in training. Match total parameter counts by zero padding.
    for buffers, k in ((formulas,cut),(digits,100)):
        for i,x in enumerate(buffers):
            active = x[:k].amax(0) != x[:k].amin(0)
            buffers[i] = F.normalize(x[:,active],dim=1)
        width = max(x.size(1) for x in buffers)
        for i,x in enumerate(buffers):
            buffers[i] = F.pad(x, (0,width-x.size(1))).to(device)
    return dict(zip(("text","image"),zip(formulas,digits)))


class Arithmetic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width,192),nn.LayerNorm(192),nn.SiLU(),
                                 nn.Linear(192,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,20))

    def forward(self, x, written):
        return self.net(torch.cat((x,written),1)).view(-1,2,10)


def decode(logits):
    digits = logits.argmax(-1)
    return digits[:,0]*10 + digits[:,1]


def digit_loss(logits, values):
    digits = torch.stack((values // 10, values % 10),dim=1)
    return F.cross_entropy(logits.flatten(0,1), digits.flatten())


def train(x, bank, labels, cut, scratch, seed, steps):
    torch.manual_seed(seed)
    net = Arithmetic(x.size(1)+bank.size(1)).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=True)
    batch = 128
    blank = bank.new_zeros(batch, bank.size(1))
    # Same number of forward passes. Direct gets a second batch of problems;
    # scratch uses the same batch twice to write and read its intermediate.
    ids = torch.randint(cut, (steps,2,batch), device=x.device)
    for i, (one,two) in enumerate(ids.unbind()):
        opt.param_groups[0]["lr"] = .002 if i < .8*steps else .0005
        opt.zero_grad(set_to_none=True)
        first = net(x[one],blank)
        if scratch:
            # Discrete bottleneck. The second pass can only see the formula and what was
            # actually printed, never a gold intermediate or first-pass hidden states.
            second = net(x[one],bank[decode(first.detach())])
            target1 = labels[one,0]
            target2 = labels[one,1]
        else:
            second = net(x[two],blank)
            target1 = labels[one,1]
            target2 = labels[two,1]
        loss = .5*(digit_loss(first,target1)+digit_loss(second,target2))
        loss.backward()
        opt.step()
    return net.eval()


@torch.inference_mode()
def evaluate(net, x, bank, labels, scratch):
    blank = bank.new_zeros(len(x),bank.size(1))
    first = decode(net(x,blank))
    final = decode(net(x,bank[first])) if scratch else first
    correct = final == labels[:,1]
    def pct(mask):
        return round(100*mask.float().mean().item(), 2)
    metrics = dict(answer=pct(correct), pair=pct(correct.view(-1,2).all(1)))
    if scratch:
        metrics.update(step=pct(first == labels[:,0]), both=pct(correct & (first == labels[:,0])),
                       erased=pct(first == labels[:,1]),
                       shuffled=pct(decode(net(x,bank[first.roll(17)])) == labels[:,1]))
    return metrics, torch.stack((first,final),1).cpu().tolist()


def main(run, steps):
    if not run.startswith("fraction_") or not run.replace("_","").isalnum():
        raise ValueError("Use a new fraction_ run name")
    out = ROOT / "runs" / run
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows, cut = problems()
    labels = torch.tensor([solution(*row) for row in rows],device="cuda")
    inputs = features(rows,cut,"cuda")
    unseen = set(labels[cut:,1].tolist()) - set(labels[:cut,1].tolist())
    report = dict(train=cut, test=len(rows)-cut, steps=steps, seeds=SEEDS, unseen_answers=sorted(unseen), runs={})
    print("train/test",cut,len(rows)-cut,flush=True)
    torch.cuda.synchronize()
    tic = time.perf_counter()
    for seed in SEEDS:
        for mode,(x,bank) in inputs.items():
            for scratch in (False,True):
                name = f"{mode}_{'step' if scratch else 'direct'}"
                net = train(x,bank,labels,cut,scratch,seed,steps)
                metrics, pred = evaluate(net,x[cut:],bank,labels[cut:],scratch)
                print(seed,name,metrics,flush=True)
                report["runs"].setdefault(name,[]).append(metrics)
                if seed == SEEDS[0]:
                    torch.save(net.state_dict(),out/(name+".pt"))
                    (out/(name+".json")).write_text(json.dumps(pred),encoding="utf8")
    report.update(seconds=round(time.perf_counter()-tic,2),peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                  parameters=sum(p.numel() for p in net.parameters()))
    report["mean"] = {key:{m: round(float(np.mean([r[m] for r in records])),2)
                           for m in records[0]} for key,records in report["runs"].items()}
    (out/"questions.json").write_text(json.dumps(rows[cut:]),encoding="utf8")
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report["mean"],report["seconds"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--steps",type=int,default=900)
    args=parser.parse_args()
    main(args.run,args.steps)
