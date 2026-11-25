"""Does an azimuth phase error (SAR defocus from uncompensated platform motion) hurt the trained MSTAR models?

A residual motion error multiplies each azimuth frequency of the image by e^{j phi(k)}. Here phi is
quadratic, phi(k) = alpha * (2k/N)^2 for k in [-N/2, N/2), i.e. alpha is the phase error at the band
edge (alpha = pi is about a quarter-wavelength of uncompensated motion). The error is applied to
the 96 px crop the networks see, along image axis 0 or axis 1 (which MSTAR axis is azimuth is not
recorded in the .mat files). No retraining: the saved final.pt weights of every 100 %-data model
are evaluated in strict float32.

Usage: MSTAR_OUT=experiments/mstar/results uv run python experiments/mstar/checks/defocus_probe.py
Writes experiments/mstar/results/defocus_probe.jsonl and prints a mean-over-seeds table.
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mstar as M  # noqa: E402

ALPHAS = [0.0, math.pi / 2, math.pi, 2 * math.pi, 4 * math.pi, 8 * math.pi]


def defocus(x, alpha, axis):
    n = x.shape[-2] if axis == 0 else x.shape[-1]
    k = torch.fft.fftfreq(n, d=1.0 / n)                    # integer frequencies in [-n/2, n/2)
    ph = alpha * (2 * k / n) ** 2
    h = torch.polar(torch.ones_like(ph), ph).to(x.dtype)
    dim = -2 if axis == 0 else -1
    h = h[:, None] if axis == 0 else h[None, :]
    return torch.fft.ifft(torch.fft.fft(x, dim=dim) * h, dim=dim)


def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    _, _, Xte, yte = M.load()
    xc = M.crop(Xte)
    names = {m.replace("/", "_"): m for m in M.MODELS + M.MODELS_AB}
    cks = {}
    for root in [os.path.join(M.OUT, "ckpt"), os.path.join(M.HERE, "kaggle_out"), os.path.join(M.HERE, "weights")]:
        for f in glob.glob(os.path.join(root, "**", "final.pt"), recursive=True):
            cks.setdefault(os.path.basename(os.path.dirname(f)), f)
    out = os.path.join(M.OUT, "defocus_probe.jsonl")
    done = {json.loads(l)["run"] for l in open(out)} if os.path.exists(out) else set()
    xs = {(a, ax): defocus(xc, a, ax) for a in ALPHAS for ax in (0, 1)}
    for rid in sorted(cks):
        mname, f_, s_, _ = rid.split("__")
        if f_ != "f1.0" or rid in done:
            continue
        model = M.build_classifier(M.base_name(names[mname]), len(M.CLASSES)).to(M.DEV)
        model.load_state_dict(torch.load(cks[rid], map_location=M.DEV, weights_only=True))
        r = {"run": rid, "model": names[mname], "seed": int(s_[1:])}
        for (a, ax), x in xs.items():
            r[f"acc_a{a:.3f}_ax{ax}"] = (M.predict(model, x)[0] == yte).float().mean().item()
        open(out, "a").write(json.dumps(r) + "\n")
        print(rid, " ".join(f"{100 * r[f'acc_a{a:.3f}_ax0']:.1f}" for a in ALPHAS), flush=True)

    rows = [json.loads(l) for l in open(out)]
    g = defaultdict(list)
    for r in rows:
        g[r["model"]].append(r)
    hdr = " ".join(f"{a / math.pi:>4.1f}pi" for a in ALPHAS)
    for ax in (0, 1):
        print(f"\nmean accuracy (%) vs band-edge phase error alpha, axis {ax}\n{'model':20s} {hdr}")
        for m in M.MODELS + M.MODELS_AB:
            if m in g:
                vals = [100 * sum(r[f"acc_a{a:.3f}_ax{ax}"] for r in g[m]) / len(g[m]) for a in ALPHAS]
                print(f"{m:20s} " + " ".join(f"{v:6.1f}" for v in vals))


if __name__ == "__main__":
    main()
