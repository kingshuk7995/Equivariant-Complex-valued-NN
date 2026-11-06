"""Item 1e: train the authors' PolSF segmentation UNet (their model code and config, our loop).

The released repo has no PolSF checkpoints, so we train them. Model = the authors' UNet built from
configs/polsf/polsf_cvnn_<proj>_lps.yml (proj in mod|poly|mlp; "mod" = the paper's Norm). What we
take from the config: architecture, Gumbel-tau schedule (start 10, x0.1 per epoch from epoch 10,
floor 1e-5), focal loss gamma = 3, AdamW lr 1e-3. What differs (flags):
  * --epochs (default 100; the paper uses 500 — this is a diagnostic model, not a reproduction);
  * --wd (default 5e-4 as in the paper; the repo config says 0.005);
  * --bs (default 64; the config uses 128).
Data: PolSF tiles [HH, (HV+VH)/2, VV], LogAmplitude with min/max amplitude of the training tiles,
70/15/15 split stratified by majority class, label 0 (unlabelled) ignored in loss and metrics.

Restartable: last.pt (model, optimizer, epoch, best, RNG) is written atomically after every epoch
and resumed from; best.pt keeps the best validation loss; done.json marks completion. Asking for
more --epochs than a finished run had continues it from last.pt.
Usage:  uv run python experiments/realdata/train_polsf.py --proj mod [--epochs 100]
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from common import EXT, RES, build_authors_model, load_tiles, log_amplitude, polsf_split, set_gumbel_tau, to3

DEV = "cuda"


def seg_logits(out):
    """The authors' UNet returns (x, x_projected); use the real-valued one."""
    cands = out if isinstance(out, (tuple, list)) else (out,)
    for t in reversed(cands):
        if isinstance(t, torch.Tensor) and not t.is_complex():
            return t
    t = cands[0]
    return t.abs() if t.is_complex() else t


def focal_loss(logits, y, gamma):
    ce = F.cross_entropy(logits, y, reduction="none", ignore_index=0)
    m = y != 0
    pt = torch.exp(-ce[m])
    return ((1 - pt) ** gamma * ce[m]).mean() if m.any() else logits.sum() * 0


def tau_at(epoch, gt):
    if epoch < gt["start_decay_epoch"]:
        return gt["start_value"]
    return max(gt["start_value"] * gt["gamma"] ** (epoch - gt["start_decay_epoch"]), gt["min_value"])


def prepare(seed):
    X4, Y = load_tiles("polsf")
    X3 = to3(np.asarray(X4))
    sp = polsf_split(Y, seed)
    amp = np.abs(X3[sp["train"]])
    vmin, vmax = float(amp[amp > 0].min()), float(amp.max())
    X = log_amplitude(X3, vmin, vmax)
    Yt = torch.as_tensor(Y.astype(np.int64))
    return X, Yt, sp, vmin, vmax


def build(proj, ncls=7):
    cfg = yaml.safe_load(open(EXT / "configs" / "polsf" / f"polsf_cvnn_{proj}_lps.yml"))
    cfg["data"]["inferred_input_channels"] = 3
    cfg["data"]["num_channels"] = 3
    cfg["data"]["inferred_input_size"] = 64
    cfg["model"]["inferred_num_classes"] = ncls
    return cfg, build_authors_model(cfg, "segmentation")


@torch.no_grad()
def val_pass(model, X, Y, idx, gamma, bs):
    model.eval()
    tot, n, correct, lab = 0.0, 0, 0, 0
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x, y = X[b].to(DEV), Y[b].to(DEV)
        lg = seg_logits(model(x))
        tot += focal_loss(lg, y, gamma).item() * len(b)
        n += len(b)
        m = y != 0
        correct += (lg.argmax(1)[m] == y[m]).sum().item()
        lab += m.sum().item()
    return tot / max(n, 1), correct / max(lab, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", default="mod", choices=["mod", "poly", "mlp"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = RES / f"polsf_{a.proj}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        if json.loads((out / "done.json").read_text())["epochs"] >= a.epochs:
            print(f"train_polsf {a.proj} seed {a.seed}: done ({out / 'done.json'})")
            return
        (out / "done.json").unlink()        # more epochs requested: continue from last.pt
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    X, Y, sp, vmin, vmax = prepare(a.seed)
    cfg, model = build(a.proj)
    model.to(DEV)
    gt = cfg["model"].get("gumbel_tau") or {"start_value": 10, "gamma": 0.1, "start_decay_epoch": 10,
                                            "min_value": 1e-5}
    gamma = cfg.get("loss", {}).get("gamma", 3)
    lr = cfg.get("training", {}).get("optim", {}).get("params", {}).get("lr", 1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.wd)
    meta = {"proj": a.proj, "seed": a.seed, "epochs": a.epochs, "bs": a.bs, "wd": a.wd, "lr": lr,
            "logamp_min": vmin, "logamp_max": vmax, "n_train": len(sp["train"]),
            "n_val": len(sp["val"]), "n_test": len(sp["test"])}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    start, best, hist = 0, float("inf"), []
    if (out / "last.pt").exists():
        st = torch.load(out / "last.pt", map_location=DEV, weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start, best = st["epoch"] + 1, st["best"]
        torch.set_rng_state(st["rng_cpu"].cpu())
        torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        hist = json.loads((out / "history.json").read_text()) if (out / "history.json").exists() else []
        print(f"  resumed after epoch {st['epoch']}", flush=True)

    tr = torch.as_tensor(sp["train"])
    for ep in range(start, a.epochs):
        t0 = time.time()
        set_gumbel_tau(model, tau_at(ep, gt))
        model.train()
        perm = tr[torch.randperm(len(tr))]
        tl, nb = 0.0, 0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            x, y = X[b].to(DEV, non_blocking=True), Y[b].to(DEV, non_blocking=True)
            loss = focal_loss(seg_logits(model(x)), y, gamma)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tl += loss.item()
            nb += 1
        vl, voa = val_pass(model, X, Y, sp["val"], gamma, a.bs)
        hist.append({"epoch": ep, "tau": tau_at(ep, gt), "train_loss": tl / max(nb, 1), "val_loss": vl,
                     "val_oa": voa, "sec": round(time.time() - t0, 1)})
        if vl < best:
            best = vl
            torch.save(model.state_dict(), out / "best.tmp")
            os.replace(out / "best.tmp", out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, out / "last.tmp")
        os.replace(out / "last.tmp", out / "last.pt")
        (out / "history.json").write_text(json.dumps(hist))
        eta = (a.epochs - ep - 1) * hist[-1]["sec"] / 60
        print(f"  [{a.proj}] epoch {ep + 1}/{a.epochs} train {tl / max(nb, 1):.4f} val {vl:.4f} "
              f"val OA {100 * voa:.2f} % tau {tau_at(ep, gt):.1e} ({hist[-1]['sec']} s, ETA {eta:.0f} min)",
              flush=True)
    (out / "done.json").write_text(json.dumps({"best_val_loss": best, **meta}))


if __name__ == "__main__":
    main()
