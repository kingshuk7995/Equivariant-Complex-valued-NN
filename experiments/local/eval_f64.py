"""Item 6: is the residual Ph.S < 100 % of the G-models float32 rounding?

For every trained G-model of items 2 and 3 (final.pt in experiments/results/ckpt/<run>/):
evaluate the same random-phase test tiles and the same rotations in three precisions:
  tf32 : complex64 with TF32 convolutions/matmuls (PyTorch's default for cuDNN convs, and
         what train/train.py enables) — the setting the pilot's Ph.S was measured in;
  f32  : complex64, TF32 off (strict IEEE float32);
  f64  : complex128.
Prediction: f64 gives 0 selector flips and Ph.S = 100 % exactly; tf32 is visibly worse
than f32 (TF32 keeps a 10-bit mantissa, relative error ~1e-3).

The test set is freshly drawn (seed 30000 + seed, 512 tiles), i.e. not the training run's
test set; phase consistency does not need the same tiles.

Restartable: runs already in results/item6.jsonl are skipped.
Usage:  uv run python experiments/local/eval_f64.py
"""

import json
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "train"))
from data import make_dataset  # noqa: E402
from models import build  # noqa: E402

RES = os.environ.get("EXP_RESULTS", os.path.join(ROOT, "experiments", "results"))
OUT = os.path.join(RES, "item6.jsonl")
PHIS = [math.pi / 4, math.pi / 2, math.pi, 2.0]


def to_dtype(model, f64):
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_complex():
            t.data = t.data.to(torch.complex128 if f64 else torch.complex64)
        elif t.is_floating_point():
            t.data = t.data.to(torch.float64 if f64 else torch.float32)
    return model


def rotate(x, phi):
    """Exact for pi/2 and pi: (a, b) -> (-b, a) and negation; polar() otherwise."""
    if phi == math.pi / 2:
        return torch.complex(-x.imag, x.real)
    if phi == math.pi:
        return -x
    return x * torch.polar(torch.ones((), dtype=x.real.dtype, device=x.device),
                           torch.tensor(phi, dtype=x.real.dtype, device=x.device))


@torch.no_grad()
def predict(model, x, bs=64):
    outs, sels = [], []
    for i in range(0, len(x), bs):
        o, s = model(x[i:i + bs], return_sel=True)
        outs.append(o.argmax(1))
        sels.append(torch.stack(s, 1))
    return torch.cat(outs), torch.cat(sels)


def runs_to_eval():
    rows = []
    for item in (2, 3):
        p = os.path.join(RES, f"item{item}.jsonl")
        if os.path.exists(p):
            rows += [r for r in map(json.loads, open(p)) if r["model"].startswith("G-")]
    return rows


def main():
    dev = "cuda"
    done = set()
    if os.path.exists(OUT):
        done = {r["run"] for r in map(json.loads, open(OUT))}
    rows = runs_to_eval()
    print(f"item 6: {len(rows)} trained G-models found, {len(done)} already evaluated", flush=True)
    for r in rows:
        rid = (f"{r['model'].replace('/', '_')}__{r['train_phase']}__n{r['n_train']}__s{r['seed']}"
               f"__st{r['steps']}__c{r.get('n_classes', 6)}")
        if rid in done:
            continue
        w = os.path.join(RES, "ckpt", rid, "final.pt")
        if not os.path.exists(w):
            print(f"  skip {rid}: no final.pt", flush=True)
            continue
        nc = r.get("n_classes", 6)
        x, _ = make_dataset(512, seed=30_000 + r["seed"], phase_mode="random", device=dev, n_classes=nc)
        res = {"run": rid, "model": r["model"], "seed": r["seed"]}
        for tag in ("tf32", "f32", "f64"):
            f64 = tag == "f64"
            torch.backends.cudnn.allow_tf32 = tag == "tf32"
            torch.backends.cuda.matmul.allow_tf32 = tag == "tf32"
            model = build(r["model"], nc).to(dev)
            model.load_state_dict(torch.load(w, map_location=dev, weights_only=True))
            to_dtype(model, f64).eval()
            xx = x.to(torch.complex128 if f64 else torch.complex64)
            p, s = predict(model, xx)
            for phi in PHIS:
                pp, sp = predict(model, rotate(xx, phi))
                k = f"{tag}_phi{phi:.3f}"
                res[k + "_phs"] = (pp == p).float().mean().item()
                res[k + "_flip"] = (sp != s).any(1).float().mean().item()
                res[k + "_changed_px"] = int((pp != p).sum().item())
        with open(OUT, "a") as f:
            f.write(json.dumps(res) + "\n")
        worst = {t: min(v for k, v in res.items() if k.startswith(t + "_") and k.endswith("_phs"))
                 for t in ("tf32", "f32", "f64")}
        print(f"  {rid}: worst Ph.S " + " | ".join(f"{t} {v:.5f}" for t, v in worst.items()), flush=True)


if __name__ == "__main__":
    main()
