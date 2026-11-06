"""Train / evaluate one LPS-UNet on the synthetic PolSAR benchmark.

Example:
  uv run python train/train.py --model G-Herm --train-phase random --n-train 2000 --seed 0

Appends one JSON line with all metrics to train/results/results.jsonl.
Metrics (test set always has random global phase per tile):
  oa, f1 (macro), recall per class,
  crs   : circular-shift consistency (% pixels whose label moves with a 1..9 px roll)
  phs   : phase consistency (% pixels whose label is unchanged under e^{j phi})
  sel_flip : % tiles where any LPS index changes under e^{j phi}
  oa_zero  : OA on a test set with phase 0 (shows phase-shortcut learning)
  oa_tex   : OA on a test set with heavier-tailed texture (Gamma shape 1 instead of 3)

Restartable: with --ckpt-dir the run saves {model, optimizer, scheduler, step, RNG}
every --ckpt-every steps and resumes from it; the final weights go to final.pt there.
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from data import CLASS_NAMES, NUM_CLASSES, make_dataset
from models import build

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def predict(model, x, bs=64):
    outs, sels = [], []
    for i in range(0, len(x), bs):
        o, s = model(x[i:i + bs], return_sel=True)
        outs.append(o.argmax(1))
        sels.append(torch.stack(s, 1))
    return torch.cat(outs), torch.cat(sels)


def f1_recall(pred, y, ncls=NUM_CLASSES):
    f1s, rec = [], []
    for c in range(ncls):
        tp = ((pred == c) & (y == c)).sum().item()
        fp = ((pred == c) & (y != c)).sum().item()
        fn = ((pred != c) & (y == c)).sum().item()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        rec.append(tp / max(tp + fn, 1))
    return sum(f1s) / len(f1s), rec


@torch.no_grad()
def evaluate(model, x, y, x0, y0, seed, ncls=NUM_CLASSES, xt=None, yt=None):
    model.eval()
    g = torch.Generator(device=x.device).manual_seed(seed + 777)
    pred, sel = predict(model, x)
    f1, rec = f1_recall(pred, y, ncls)
    res = {"oa": (pred == y).float().mean().item(), "f1": f1,
           "recall": dict(zip(CLASS_NAMES[:ncls], rec))}

    # circular shift consistency
    s = torch.randint(1, 10, (2,), generator=g, device=x.device).tolist()
    ps, _ = predict(model, torch.roll(x, s, (2, 3)))
    res["crs"] = (ps == torch.roll(pred, s, (1, 2))).float().mean().item()

    # phase consistency + selector flips
    phi = torch.rand(len(x), 1, 1, 1, generator=g, device=x.device) * 2 * math.pi
    pp, selp = predict(model, x * torch.polar(torch.ones_like(phi), phi))
    res["phs"] = (pp == pred).float().mean().item()
    res["sel_flip"] = (selp != sel).any(1).float().mean().item()

    p0, _ = predict(model, x0)
    res["oa_zero"] = (p0 == y0).float().mean().item()
    if xt is not None:
        pt, _ = predict(model, xt)
        res["oa_tex"] = (pt == yt).float().mean().item()
    return res


def save_ckpt(path, model, opt, sched, step):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "step": step, "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state()}, tmp)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-phase", default="random", choices=["random", "zero"])
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=512)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "results.jsonl"))
    ap.add_argument("--n-classes", type=int, default=NUM_CLASSES,
                    help="5 drops the improper (non-circular) class")
    ap.add_argument("--ckpt-dir", default="", help="enables checkpoint/resume and saves final.pt")
    ap.add_argument("--ckpt-every", type=int, default=250)
    a = ap.parse_args()

    dev = "cuda"
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    nc = a.n_classes
    xtr, ytr = make_dataset(a.n_train, seed=a.seed, phase_mode=a.train_phase, device=dev, n_classes=nc)
    xte, yte = make_dataset(a.n_test, seed=10_000 + a.seed, phase_mode="random", device=dev, n_classes=nc)
    x0, y0 = make_dataset(a.n_test, seed=10_000 + a.seed, phase_mode="zero", device=dev, n_classes=nc)
    xt, yt = make_dataset(a.n_test, seed=20_000 + a.seed, phase_mode="random", device=dev, n_classes=nc,
                          texture_shape=1.0)

    model = build(a.model, nc).to(dev)
    nparams = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)

    start, ck = 0, None
    if a.ckpt_dir:
        os.makedirs(a.ckpt_dir, exist_ok=True)
        ck = os.path.join(a.ckpt_dir, "last.pt")
        if os.path.exists(ck):
            st = torch.load(ck, map_location=dev, weights_only=True)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            torch.set_rng_state(st["rng_cpu"].cpu())
            torch.cuda.set_rng_state(st["rng_cuda"].cpu())
            start = st["step"]
            print(f"  resumed from step {start}", flush=True)

    t0 = time.time()
    model.train()
    loss = torch.tensor(float("nan"))
    for step in range(start, a.steps):
        idx = torch.randint(0, a.n_train, (a.bs,), device=dev)
        tau = max(0.05, 0.05 ** (step / a.steps))  # 1 -> 0.05
        out = model(xtr[idx], tau=tau)
        loss = F.cross_entropy(out, ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if not math.isfinite(loss.item()):
            print("non-finite loss, abort")
            break
        if step % 500 == 0:
            print(f"  step {step:5d} loss {loss.item():.4f} tau {tau:.3f}", flush=True)
        if ck and (step + 1) % a.ckpt_every == 0 and step + 1 < a.steps:
            save_ckpt(ck, model, opt, sched, step + 1)
    train_s = time.time() - t0  # time of this (possibly resumed) session only

    if a.ckpt_dir:
        torch.save(model.state_dict(), os.path.join(a.ckpt_dir, "final.pt"))
    res = evaluate(model, xte, yte, x0, y0, a.seed, nc, xt, yt)
    res.update(model=a.model, train_phase=a.train_phase, n_train=a.n_train, seed=a.seed,
               steps=a.steps, params=nparams, train_s=round(train_s, 1),
               final_loss=loss.item(), tag=a.tag, n_classes=nc, resumed_from=start)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "recall"}))
    print("  recall:", {k: round(v, 3) for k, v in res["recall"].items()})


if __name__ == "__main__":
    main()
