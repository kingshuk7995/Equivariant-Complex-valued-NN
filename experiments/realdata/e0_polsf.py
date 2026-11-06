"""Item 1f: E0 on the trained PolSF segmentation models (from train_polsf.py).

On the test split (labelled pixels only, classes 1-6), strict float32:
  * OA, macro-F1, per-class recall;
  * Cr.S (labels move with a random circular roll; sanity, ~100 % for LPS);
  * Ph.S per rotation phi in {pi/4, pi/2, pi, 2}: share of labelled pixels whose label is
    unchanged, overall and PER CLASS (by true label);
  * selection flips per tile, and Ph.S on tiles with NO flip (= head/backbone-only sensitivity);
  * E0 linked prediction, two versions:
      per class : excess drop (1 - Ph.S_c) - median over classes  vs  class kappa^ excess
                  (median kappa^ - null max of that class's regions, demodulated) — Spearman over 6 classes;
      per tile  : tile Ph.S drop vs tile kappa^ excess (mean over channels) — Spearman over test tiles.

Restartable: models already in results/e0_polsf.jsonl are skipped.
Usage:  uv run python experiments/realdata/e0_polsf.py
"""

import json
import math

import numpy as np
import torch

from common import POLSF_CLASSES, RES, lps_indices, rotate, strict_fp32
from train_polsf import build, prepare, seg_logits

DEV = "cuda"
PHIS = [math.pi / 4, math.pi / 2, math.pi, 2.0]
OUT = RES / "e0_polsf.jsonl"


@torch.no_grad()
def predict(model, x, bs=64):
    preds, ks = [], []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        z, probs, skips = model.encode(xb, return_probs=True)
        out = model.decode(z, probs=probs, skips=skips)
        preds.append(seg_logits(out).argmax(1))
        k = lps_indices(probs)
        ks.append(k if k is not None else torch.zeros(len(xb), 0, dtype=torch.long, device=x.device))
    return torch.cat(preds), torch.cat(ks)


def main():
    strict_fp32()
    from scipy.stats import spearmanr
    done = {json.loads(l)["run"] for l in open(OUT)} if OUT.exists() else set()
    runs = sorted(p for p in RES.glob("polsf_*_s*") if (p / "done.json").exists())
    print(f"e0_polsf: {len(runs)} trained models, {len(done)} done", flush=True)

    diag = RES / "diagnostics_polsf.json"
    dt = RES / "diag_tiles_polsf.npz"
    cls_kx = tile_kx = None
    if diag.exists():
        per = json.loads(diag.read_text())["kappa_demod"].get("per_class_region", {})
        cls_kx = {c: v["median_excess_over_null_max"] for c, v in per.items()}
        z = np.load(dt)
        tile_kx = (z["kappa_demod"] - z["null_max_demod"]).mean(1)

    for run in runs:
        if run.name in done:
            continue
        meta = json.loads((run / "meta.json").read_text())
        X, Y, sp, _, _ = prepare(meta["seed"])
        _, model = build(meta["proj"])
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
        model.to(DEV).eval()
        te = sp["test"]
        x, y = X[te].to(DEV), Y[te].to(DEV)
        lab = y != 0
        p, k = predict(model, x)

        res = {"run": run.name, "proj": meta["proj"], "epochs": meta["epochs"], "n_test_tiles": len(te),
               "oa": (p[lab] == y[lab]).float().mean().item()}
        f1s, rec = [], {}
        for c in range(1, 7):
            tp = ((p == c) & (y == c)).sum().item()
            fp = ((p == c) & (y != c) & lab).sum().item()
            fn = ((p != c) & (y == c)).sum().item()
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
            rec[POLSF_CLASSES[c]] = tp / max(tp + fn, 1)
        res["f1"], res["recall"] = float(np.mean(f1s)), rec

        g = torch.Generator(device=DEV).manual_seed(0)
        s = torch.randint(1, 10, (2,), generator=g, device=DEV).tolist()
        ps, _ = predict(model, torch.roll(x, s, (2, 3)))
        res["crs"] = (ps == torch.roll(p, s, (1, 2)))[torch.roll(lab, s, (1, 2))].float().mean().item()

        for phi in PHIS:
            pp, kp = predict(model, rotate(x, phi))
            same = pp == p
            flip = (kp != k).any(1) if k.shape[1] else torch.zeros(len(te), dtype=torch.bool, device=DEV)
            r = {"phs": same[lab].float().mean().item(), "flip_rate": flip.float().mean().item()}
            nf = ~flip
            r["phs_no_flip_tiles"] = same[nf][lab[nf]].float().mean().item() if nf.any() else None
            r["phs_per_class"] = {POLSF_CLASSES[c]: same[y == c].float().mean().item() for c in range(1, 7)
                                  if (y == c).any()}
            if cls_kx:
                drops = {c: 1 - v for c, v in r["phs_per_class"].items()}
                med = float(np.median(list(drops.values())))
                cs = [c for c in drops if c in cls_kx]
                if len(cs) >= 3:
                    rho, pv = spearmanr([drops[c] - med for c in cs], [cls_kx[c] for c in cs])
                    r["spearman_class_drop_vs_kappa_excess"] = {"rho": float(rho), "p": float(pv), "n": len(cs)}
            if tile_kx is not None:
                tdrop = 1 - torch.stack([same[i][lab[i]].float().mean() if lab[i].any() else torch.tensor(float("nan"), device=DEV)
                                         for i in range(len(te))]).cpu().numpy()
                kk = tile_kx[np.asarray(te)]
                ok = np.isfinite(tdrop)
                rho, pv = spearmanr(tdrop[ok], kk[ok])
                r["spearman_tile_drop_vs_kappa_excess"] = {"rho": float(rho), "p": float(pv), "n": int(ok.sum())}
            res[f"phi{phi:.3f}"] = r
        with open(OUT, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(f"  {run.name}: OA {100 * res['oa']:.2f} %, F1 {100 * res['f1']:.2f} %, Cr.S {100 * res['crs']:.2f} %, "
              f"Ph.S(pi/4) {100 * res[f'phi{math.pi / 4:.3f}']['phs']:.2f} %, "
              f"flips {100 * res[f'phi{math.pi / 4:.3f}']['flip_rate']:.1f} %", flush=True)


if __name__ == "__main__":
    main()
