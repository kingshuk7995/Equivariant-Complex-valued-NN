"""Multichannel test on real dual-pol SAR: S1SLC_CVDL (Sentinel-1 StripMap SLC, HH + HV, 7 land-cover classes).

Question: on two-channel data, does the inter-channel phase (the HH * conj(HV) cross term, kept by the exact
phase-invariant Hermitian features) improve classification over amplitude alone, especially for the urban
classes (HD, HR, LD, IR)? And does a model trained on two cities work on the third?

Models (all end in the same real CNN with real LPS, train/models.py:InvClassifier, 2 input channels):
  Real-Amp              |HH|, |HV|                                     phase discarded
  Real-ReIm             Re/Im of HH and HV                             the usual practice, not phase-invariant
  Inv-Herm              complex 5x5 filter bank over HH, HV -> Hermitian features (includes HH x HV* terms)
  Fuse-AmpHerm          [|HH|, |HV|, Hermitian features]
  Fuse-AmpHerm+dcanon   same, after the exact lag-1 Doppler canonicaliser
Splits:
  rand        stratified random 70 / 15 / 15 over the subset (like the base paper), test on the 15 %; seeds 0, 1, 2
  loco-<i>    leave one city out: train on the other two scenes, test on scene i; seed 0
Training: 6000 steps, batch 64, AdamW + OneCycle, Gumbel tau 1 -> 0.05, centre 96x96 crop of the 100x100 patch.
Input compression per channel: log1p(|z| / s_c) e^{j angle z}, s_c = RMS amplitude of the training patches.
Test metrics (strict float32): accuracy, macro-F1, per-class recall, and consistency under a random global
phase, a real +-2 px displacement (crop window moved inside the 100 px patch), a circular roll, and a 4-bin
Doppler ramp along each axis.

Data: the output of prepare_s1.py (X.npy, y.npy, city.npy, meta.json) in S1_DATA (default experiments/s1slc/data).
Patches stay on disk (memory-mapped) and are streamed to the GPU per batch, so 8 GB of GPU memory is enough.
Restartable: checkpoint every 250 steps (ckpt/<run>/last.pt); finished runs (results.jsonl) are skipped.

Usage:
  python s1.py grid [--shard i/n] [--steps 6000]      # 30 runs: 5 models x (3 rand seeds + 3 loco cities)
  python s1.py summarize                               # -> S1_RESULTS.md
Env: S1_DATA (prepared data folder), S1_OUT (results folder), CODE_ROOT (repo root).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.environ.get("CODE_ROOT", os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(CODE_ROOT, "train"))
from models import build_classifier  # noqa: E402

DATA = os.environ.get("S1_DATA", os.path.join(HERE, "data"))
OUT = os.environ.get("S1_OUT", os.path.join(HERE, "results"))
CLASSES = ["AG", "FR", "HD", "HR", "LD", "IR", "WR"]
URBAN = [2, 3, 4, 5]
FULL, CROP = 100, 96
MODELS = ["Real-Amp", "Real-ReIm", "Inv-Herm", "Fuse-AmpHerm", "Fuse-AmpHerm+dcanon"]
SEEDS = [0, 1, 2]
EVAL_SEED = 1234
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- data


def load():
    X = np.load(os.path.join(DATA, "X.npy"), mmap_mode="r")
    y = np.load(os.path.join(DATA, "y.npy")).astype(np.int64)
    city = np.load(os.path.join(DATA, "city.npy")).astype(np.int64)
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    return X, y, city, meta


def splits(y, city, ncity):
    out = {}
    rng = np.random.default_rng(0)
    tr, te = [], []
    for c in range(len(CLASSES)):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_tr, n_va = int(0.70 * len(idx)), int(0.15 * len(idx))
        tr.append(idx[:n_tr])
        te.append(idx[n_tr + n_va:])
    out["rand"] = (np.sort(np.concatenate(tr)), np.sort(np.concatenate(te)))
    for i in range(ncity):
        out[f"loco-{i}"] = (np.flatnonzero(city != i), np.flatnonzero(city == i))
    return out


def fetch(X, idx, scale, dy=0, dx=0):
    """Read patches idx from disk -> complex64 (B, 2, CROP, CROP) on DEV, compressed per channel; the crop window
    is shifted by (dy, dx) (each in [-2, 2]) inside the 100 px patch."""
    o = (FULL - CROP) // 2
    a = torch.from_numpy(np.asarray(X[np.sort(idx)], dtype=np.float32))
    order = np.argsort(np.argsort(idx))                       # undo the sort used for fast disk reads
    a = a[order]
    a = a[..., o + dy:o + dy + CROP, o + dx:o + dx + CROP].to(DEV)
    z = torch.complex(a[:, :, 0], a[:, :, 1])
    s = scale.to(DEV)[None, :, None, None]
    return torch.log1p(z.abs() / s) * torch.exp(1j * torch.angle(z))


def channel_scale(X, idx):
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(idx, size=min(3000, len(idx)), replace=False))
    a = np.asarray(X[sub], dtype=np.float32)
    p = (a[:, :, 0] ** 2 + a[:, :, 1] ** 2).mean((0, 2, 3))
    return torch.tensor(np.sqrt(p), dtype=torch.float32)


def rotate(z, phi):
    return z * torch.polar(torch.ones_like(phi), phi)


def modulate(z, k, axis):
    n = torch.arange(CROP, device=z.device, dtype=torch.float32)
    ph = 2 * math.pi * k * n / CROP
    ph = ph[:, None] if axis == 0 else ph[None, :]
    return z * torch.polar(torch.ones_like(ph), ph)


# ----------------------------------------------------------------- train / eval


def run_id(model, split, seed, steps):
    return f"{model.replace('/', '_')}__{split}__s{seed}__st{steps}"


@torch.no_grad()
def predict_all(model, X, idx, scale, transform=None, offsets=None, bs=256):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        if offsets is None:
            z = fetch(X, j, scale)
        else:   # per-patch displacement: group by offset
            z = torch.empty(len(j), 2, CROP, CROP, dtype=torch.complex64, device=DEV)
            off = offsets[i:i + bs]
            for (dy, dx) in set(map(tuple, off.tolist())):
                m = np.flatnonzero((off[:, 0] == dy) & (off[:, 1] == dx))
                z[torch.as_tensor(m, device=DEV)] = fetch(X, j[m], scale, dy, dx)
        if transform is not None:
            z = transform(z, i)
        out.append(model(z).argmax(1).cpu())
    return torch.cat(out)


def evaluate(model, X, te, y, scale):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        g = torch.Generator().manual_seed(EVAL_SEED)
        yt = torch.as_tensor(y[te])
        p0 = predict_all(model, X, te, scale)
        acc = lambda p: (p == yt).float().mean().item()
        cons = lambda p: (p == p0).float().mean().item()
        r = {"acc": acc(p0)}
        rec = [((p0 == c) & (yt == c)).sum().item() / max(1, (yt == c).sum().item()) for c in range(len(CLASSES))]
        prec = [((p0 == c) & (yt == c)).sum().item() / max(1, (p0 == c).sum().item()) for c in range(len(CLASSES))]
        f1 = [2 * a * b / (a + b) if a + b > 0 else 0.0 for a, b in zip(rec, prec)]
        present = [c for c in range(len(CLASSES)) if (yt == c).any()]
        r.update(macro_f1=float(np.mean([f1[c] for c in present])), urban_recall=float(np.mean([rec[c] for c in URBAN if c in present])),
                 recall={CLASSES[c]: rec[c] for c in present})
        phi = torch.rand(len(te), generator=g) * 2 * math.pi
        pp = predict_all(model, X, te, scale, lambda z, i: rotate(z, phi[i:i + len(z)].to(z.device)[:, None, None, None]))
        r.update(phase_acc=acc(pp), phase_cons=cons(pp))
        off = np.stack([np.asarray(torch.randint(-2, 3, (len(te),), generator=g)) for _ in range(2)], 1)
        pd = predict_all(model, X, te, scale, offsets=off)
        r.update(disp2_acc=acc(pd), disp2_cons=cons(pd))
        s = torch.randint(1, 16, (2,), generator=g).tolist()
        r["circ_cons"] = cons(predict_all(model, X, te, scale, lambda z, i: torch.roll(z, s, (2, 3))))
        for ax in (0, 1):
            pm = predict_all(model, X, te, scale, lambda z, i, ax=ax: modulate(z, 4, ax))
            r[f"dopp4_ax{ax}_acc"], r[f"dopp4_ax{ax}_cons"] = acc(pm), cons(pm)
        return r
    finally:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True


def train_one(model_name, split, seed, steps, bs, lr, data, results):
    X, y, city, meta, sp = data
    tr, te = sp[split]
    rid = run_id(model_name, split, seed, steps)
    ckdir = os.path.join(OUT, "ckpt", rid)
    os.makedirs(ckdir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    scale = channel_scale(X, tr)
    model = build_classifier(model_name, len(CLASSES), cin=2).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    start, ck = 0, os.path.join(ckdir, "last.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=DEV, weights_only=True)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["rng_cpu"].cpu())
        if DEV == "cuda":
            torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        start = st["step"]
        print(f"  resumed {rid} at step {start}", flush=True)
    rng = np.random.default_rng(seed * 100003 + start)
    ytr = torch.as_tensor(y)
    t0 = time.time()
    model.train()
    loss = torch.tensor(float("nan"))
    for step in range(start, steps):
        idx = rng.choice(tr, size=bs, replace=False)
        xb = fetch(X, idx, scale)
        tau = max(0.05, 0.05 ** (step / steps))
        loss = F.cross_entropy(model(xb, tau=tau), ytr[idx].to(DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"    {rid} step {step} loss {loss.item():.4f}", flush=True)
        if (step + 1) % 250 == 0 and step + 1 < steps:
            st = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1,
                  "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state() if DEV == "cuda" else torch.zeros(1)}
            torch.save(st, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    train_s = time.time() - t0
    torch.save(model.state_dict(), os.path.join(ckdir, "final.pt"))
    r = evaluate(model, X, te, y, scale)
    r.update(model=model_name, split=split, seed=seed, steps=steps, n_train=int(len(tr)), n_test=int(len(te)),
             test_city=(meta["cities"][int(split.split("-")[1])] if split.startswith("loco") else "all"),
             train_s=round(train_s, 1), final_loss=loss.item(), resumed_from=start,
             device=torch.cuda.get_device_name() if DEV == "cuda" else "cpu")
    with open(results, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"  {rid}: acc {100 * r['acc']:.2f} | macro-F1 {100 * r['macro_f1']:.2f} | urban recall {100 * r['urban_recall']:.2f} | "
          f"phase cons {100 * r['phase_cons']:.2f} | dopp4 ax0 acc {100 * r['dopp4_ax0_acc']:.2f} ({train_s:.0f} s)", flush=True)


def grid(a):
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(OUT, exist_ok=True)
    results = os.path.join(OUT, "results.jsonl")
    done = {run_id(r["model"], r["split"], r["seed"], r["steps"]) for r in map(json.loads, open(results))} \
        if os.path.exists(results) else set()
    X, y, city, meta = load()
    ncity = len(meta["cities"])
    configs = [(m, "rand", s) for s in SEEDS for m in MODELS] + [(m, f"loco-{i}", 0) for i in range(ncity) for m in MODELS]
    i, n = map(int, a.shard.split("/"))
    mine = [c for j, c in enumerate(configs) if j % n == i]
    todo = [c for c in mine if run_id(*c, a.steps) not in done]
    print(f"s1 grid shard {i}/{n}: {len(mine)} configs, {len(todo)} to run, {len(y)} patches, cities {meta['cities']}, device {DEV}", flush=True)
    data = (X, y, city, meta, splits(y, city, ncity))
    t_end = time.time() + a.max_hours * 3600
    for m, sp, s in todo:
        if time.time() > t_end:
            print("  time budget reached; rerun to continue", flush=True)
            break
        train_one(m, sp, s, a.steps, a.bs, a.lr, data, results)
    summarize()


def summarize():
    p = os.path.join(OUT, "results.jsonl")
    if not os.path.exists(p):
        return
    rows = [json.loads(l) for l in open(p)]
    from collections import defaultdict
    from statistics import mean, stdev
    ms = lambda v: "–" if not v else (f"{100 * v[0]:.1f}" if len(v) == 1 else f"{100 * mean(v):.1f} ± {100 * stdev(v):.1f}")
    g = defaultdict(list)
    for r in rows:
        g[(r["split"], r["model"])].append(r)
    L = ["# S1SLC_CVDL results (Sentinel-1 StripMap SLC, HH + HV, 7 classes)", "",
         "Strict float32 evaluation. 'cons' = share of test patches whose prediction is unchanged by the nuisance. "
         "Urban recall = mean recall of HD, HR, LD, IR. Random split: mean ± std over 3 seeds. Leave-one-city-out: "
         "one run per held-out city.", "",
         "## Random split (70 / 15 / 15)", "",
         "| model | seeds | acc | macro-F1 | urban recall | phase cons | ±2 px cons | circ cons | Doppler 4 acc ax0 / ax1 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        rr = g.get(("rand", m))
        if rr:
            c = lambda k: [r[k] for r in rr]
            L.append(f"| {m} | {len(rr)} | {ms(c('acc'))} | {ms(c('macro_f1'))} | {ms(c('urban_recall'))} | {ms(c('phase_cons'))} | "
                     f"{ms(c('disp2_cons'))} | {ms(c('circ_cons'))} | {ms(c('dopp4_ax0_acc'))} / {ms(c('dopp4_ax1_acc'))} |")
    loco = sorted({r["split"] for r in rows if r["split"].startswith("loco")})
    if loco:
        cities = {r["split"]: r["test_city"] for r in rows if r["split"].startswith("loco")}
        L += ["", "## Leave one city out (accuracy / macro-F1 on the held-out city)", "",
              "| model | " + " | ".join(f"test {cities[s]}" for s in loco) + " | mean acc |", "|---" * (len(loco) + 2) + "|"]
        for m in MODELS:
            cells, accs = [], []
            for s in loco:
                rr = g.get((s, m))
                if rr:
                    cells.append(f"{100 * rr[0]['acc']:.1f} / {100 * rr[0]['macro_f1']:.1f}")
                    accs.append(rr[0]["acc"])
                else:
                    cells.append("–")
            if accs:
                L.append(f"| {m} | " + " | ".join(cells) + f" | {100 * mean(accs):.1f} |")
    L += ["", "## Per-class recall, random split (mean over seeds)", "",
          "| model | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
    for m in MODELS:
        rr = g.get(("rand", m))
        if rr:
            L.append(f"| {m} | " + " | ".join(f"{100 * mean(r['recall'].get(c, 0) for r in rr):.1f}" for c in CLASSES) + " |")
    open(os.path.join(OUT, "S1_RESULTS.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "summarize"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-hours", type=float, default=1e9)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    grid(a) if a.cmd == "grid" else summarize()


if __name__ == "__main__":
    main()
