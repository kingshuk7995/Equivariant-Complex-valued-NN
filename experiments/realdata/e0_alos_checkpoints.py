"""Item 1d: E0 on the authors' RELEASED ALOS-2 autoencoder checkpoints (no training).

For every complex-valued checkpoint ext/Equivariant_CVNN/checkpoints/saved_cvnn_*:
  * rebuild the model from its config.yml with the authors' classes, load best_model.pt
    (weights_only=True unless TRUST_CHECKPOINTS=1), eval mode, strict float32 (TF32 off);
  * input = the checkpoint's own crop (2,380 tiles of 64x64, 4 channels HH/HV/VH/VV) with its own
    LogAmplitude(min, max) from config.yml — the authors' test pipeline (no complex-mean subtraction);
  * sanity: reconstruction MSE (the paper reports ~1e-4 for LPS models);
  * phase equivariance per tile: e(phi) = ||AE(e^{j phi} x) - e^{j phi} AE(x)|| / ||AE(x)||,
    phi in {pi/4, pi/2, pi, 2} (pi/2 and pi applied exactly);
  * polyphase selection flips under rotation (LPS/APS layers), i.e. "selector" sensitivity;
    tiles WITHOUT any flip isolate the non-selector part (bias, BN, ...);
  * circular-shift equivariance error (sanity: ~0 for LPS/APS, large for strided/LPF);
  * E0 linked prediction: Spearman correlation over tiles between e(phi) and the tile's
    circularity excess kappa^ - null max (from diagnostics, alos_ae, demodulated).

Restartable: checkpoints already in results/e0_alos.jsonl are skipped.
Usage:  uv run python experiments/realdata/e0_alos_checkpoints.py
"""

import json
import math
import os

import numpy as np
import torch
import yaml

from common import EXT, RES, build_authors_model, load_checkpoint, load_tiles, log_amplitude, lps_indices, \
    rotate, strict_fp32

DEV = "cuda"
PHIS = [math.pi / 4, math.pi / 2, math.pi, 2.0]
OUT = RES / "e0_alos.jsonl"


def rel(a, b):
    return (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1e-30)


@torch.no_grad()
def forward(model, x, bs=32):
    ys, ks = [], []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        z, probs = model.encode(xb, return_probs=True)
        ys.append(model.decode(z, probs=probs))
        k = lps_indices(probs)
        ks.append(k if k is not None else torch.zeros(len(xb), 0, dtype=torch.long, device=x.device))
    return torch.cat(ys), torch.cat(ks)


def evaluate(ckdir, X4, kappa_excess, trust):
    cfg = yaml.safe_load(open(ckdir / "config.yml"))
    if cfg["model"].get("layer_mode", "complex") != "complex":
        return None
    model = build_authors_model(cfg, "reconstruction")
    st = load_checkpoint(ckdir / "best_model.pt", trust)
    sd = st.get("model_state_dict", st)
    r = model.load_state_dict(sd, strict=False)
    model.to(DEV).eval()

    d = cfg["data"]
    x = log_amplitude(np.asarray(X4), min(d["min_real_value"]), max(d["max_real_value"])).to(DEV)
    y, k = forward(model, x)
    res = {"checkpoint": ckdir.name, "downsampling": cfg["model"].get("downsampling_layer"),
           "projection": cfg["model"].get("projection_layer") or cfg["model"].get("projection"),
           "missing_keys": len(r.missing_keys), "unexpected_keys": len(r.unexpected_keys),
           "n_tiles": len(x), "mse": ((y - x).abs() ** 2).mean().item(),
           "n_selection_layers": int(k.shape[1])}

    g = torch.Generator(device=DEV).manual_seed(0)
    s = torch.randint(1, 10, (2,), generator=g, device=DEV).tolist()
    ys, _ = forward(model, torch.roll(x, s, (2, 3)))
    res["shift_err_median"] = rel(ys, torch.roll(y, s, (2, 3))).median().item()

    from scipy.stats import spearmanr
    for phi in PHIS:
        yp, kp = forward(model, rotate(x, phi))
        e = rel(yp, rotate(y, phi))
        flip = (kp != k).any(1) if k.shape[1] else torch.zeros(len(x), dtype=torch.bool, device=DEV)
        key = f"phi{phi:.3f}"
        res[key] = {"err_median": e.median().item(), "err_p95": e.quantile(0.95).item(),
                    "flip_rate": flip.float().mean().item(),
                    "err_median_no_flip": e[~flip].median().item() if (~flip).any() else None,
                    "err_median_flip": e[flip].median().item() if flip.any() else None}
        if kappa_excess is not None:
            rho, p = spearmanr(e.cpu().numpy(), kappa_excess)
            res[key]["spearman_err_vs_kappa_excess"] = {"rho": float(rho), "p": float(p)}
    return res


def main():
    strict_fp32()
    trust = os.environ.get("TRUST_CHECKPOINTS") == "1"
    X4, _ = load_tiles("alos_ae")
    kx = None
    diag = RES / "diag_tiles_alos_ae.npz"
    if diag.exists():
        z = np.load(diag)
        kx = (z["kappa_demod"] - z["null_max_demod"]).mean(1)       # mean over channels
    else:
        print("  (no diagnostics for alos_ae yet: skipping the kappa correlation)")
    done = {json.loads(l)["checkpoint"] for l in open(OUT)} if OUT.exists() else set()
    cks = sorted(p for p in (EXT / "checkpoints").glob("saved_cvnn_*") if (p / "best_model.pt").exists())
    print(f"e0_alos: {len(cks)} complex checkpoints, {len(done)} done", flush=True)
    for ck in cks:
        if ck.name in done:
            continue
        print(f"  {ck.name} ...", flush=True)
        res = evaluate(ck, X4, kx, trust)
        if res is None:
            continue
        with open(OUT, "a") as f:
            f.write(json.dumps(res) + "\n")
        print("   ", {k: v for k, v in res.items() if not k.startswith("phi")}, flush=True)
        print("    phi=pi/4:", res[f"phi{math.pi / 4:.3f}"], flush=True)


if __name__ == "__main__":
    main()
