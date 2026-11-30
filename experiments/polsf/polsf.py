"""Quad-pol PolSAR land-cover classification: does the polarimetric PHASE help? (PolSF, AIRSAR San Francisco)

QUESTION
  On dual-pol Sentinel-1 (S1SLC) the cross-channel phase added nothing: under reflection symmetry
  <S_HH S_HV*> ~ 0, so the only cross term carries no signal. Full quad-pol data also has the HH-VV
  correlation, whose phase separates single-bounce surfaces (arg ~ 0) from double-bounce buildings
  (arg ~ pi), and the HH-HV / HV-VV correlations, which are non-zero for buildings not aligned with the
  flight track (oriented urban areas, which look like vegetation in power alone). Does a classifier fed the
  phase-invariant Hermitian features (the covariance matrix C = <k k^H>, k = [HH, sqrt2 HV, VV]) beat one
  fed only the powers?

DATA
  AIRSAR L-band, San Francisco, 1988 (NASA/JPL), 900 x 1024 pixels, 4-look compressed Stokes matrix
  (10 bytes/pixel), as distributed by IETR (PolSARpro) and labelled by the PolSF project
  (github.com/liuxuvip/PolSF). The IETR server is offline; `prepare` fetches the archived copy
  (web.archive.org, 8.7 MB) and the label map from GitHub. Decoding follows GDAL's AIRSAR driver.
  Class names: the PolSF README lists "1 Mountain, 2 Water, 3 Urban, 4 Vegetation, 5 Bare soil" for
  AIRSAR, but its colour table (cyan, yellow, blue, red, green) and the data (class 3: low HV,
  Re<HH VV*> > 0 = water; class 4: Re<HH VV*> < 0 = urban double bounce; class 2 = Marin headlands;
  class 1 = Ocean Beach strip; class 5 = Golden Gate Park and Presidio) give
  1 Bare soil, 2 Mountain, 3 Water, 4 Urban, 5 Vegetation. These names are used here.

FEATURES (per pixel; all are invariant to a global phase, the covariance matrix already is)
  Pow       log C11, log C22, log C33                         (powers only: the "amplitude" model)
  Pow+Mag   + |rho12|, |rho13|, |rho23|                        (coherence magnitudes, no phase)
  Pow+HHVV  + Re, Im rho13                                     (adds the HH-VV phase only)
  Pow+Coh   + Re, Im of rho12, rho13, rho23                    (full covariance matrix, up to scale)
  rho_ij = C_ij / sqrt(C_ii C_jj). Pow+Mag vs Pow+Coh isolates the phase.

PROTOCOL
  Patch classification (16 x 16 patch, label of its centre pixel), real LPS CNN (InvClassifier backbone of
  train/models.py with an identity stem). Spatially disjoint split: the image is cut into 32 x 32 blocks,
  30 % of the blocks (random per seed, every class present) are training area, the rest test area; a
  patch is used only if its whole window lies in one area, so train and test patches never overlap.
  Training budget n patches per class (100 = label-scarce, 1000), 5 seeds, 2000 steps. A class with fewer
  valid training-area pixels than n uses all of them (bare soil, a thin coastal strip, in some 1000-splits):
  the actual counts are stored per run (n_train_per_class) and listed in the summary.
  Test: every valid labelled test pixel. Metrics: overall accuracy (OA), average per-class recall (AA),
  Cohen's kappa, per-class recall.

USAGE (repo root)
  uv run python experiments/polsf/polsf.py prepare     # download (8.7 MB) + decode -> experiments/polsf/data
  uv run python experiments/polsf/polsf.py grid        # 40 runs (4 features x 2 budgets x 5 seeds), ~30 s each on a laptop GPU (resumable)
  uv run python experiments/polsf/polsf.py summarize   # -> experiments/polsf/results/POLSF_RESULTS.md
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "train"))
from models import InvClassifier  # noqa: E402

DATA = os.environ.get("POLSF_DATA", os.path.join(HERE, "data"))
OUT = os.environ.get("POLSF_OUT", os.path.join(HERE, "results"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STK_URL = ("https://web.archive.org/web/20230331090552id_/https://ietr-lab.univ-rennes1.fr/polsarpro-bio/"
           "san-francisco/dataset/SAN_FRANCISCO_AIRSAR.zip")
LABEL_URL = "https://raw.githubusercontent.com/liuxuvip/PolSF/master/SF-AIRSAR/SF-AIRSAR-label2d.png"
H, W = 900, 1024
CLASSES = ["Bare soil", "Mountain", "Water", "Urban", "Vegetation"]   # label values 1..5 (see docstring)
MODELS = {"Pow": 3, "Pow+Mag": 6, "Pow+HHVV": 5, "Pow+Coh": 9}
NPC = [100, 1000]
SEEDS = [0, 1, 2, 3, 4]
P, BLOCK, TRAIN_SHARE = 16, 32, 0.3


# ----------------------------------------------------------------- data


def decode_stk(raw):
    """AIRSAR compressed Stokes matrix (10 signed bytes per pixel) -> covariance C (N, 3, 3), basis
    [HH, sqrt2 HV, VV]. Same formulas as GDAL frmts/airsar/airsardataset.cpp (gen_fac = 1)."""
    b = raw.reshape(-1, 10).astype(np.float64)
    M11 = (b[:, 1] / 254.0 + 1.5) * 2.0 ** b[:, 0]
    M12 = b[:, 2] * M11 / 127
    sq = lambda v: v * np.abs(v) * M11 / 127 ** 2
    M13, M14, M23, M24 = sq(b[:, 3]), sq(b[:, 4]), sq(b[:, 5]), sq(b[:, 6])
    M33, M34, M44 = b[:, 7] * M11 / 127, b[:, 8] * M11 / 127, b[:, 9] * M11 / 127
    M22 = M11 - M33 - M44
    C = np.zeros((len(b), 3, 3), np.complex128)
    C[:, 0, 0] = M11 + M22 + 2 * M12
    C[:, 1, 1] = 2 * (M11 - M22)
    C[:, 2, 2] = M11 + M22 - 2 * M12
    C[:, 0, 1] = np.sqrt(2) * (M13 + M23) - 1j * np.sqrt(2) * (M14 + M24)
    C[:, 0, 2] = (2 * M33 + M22 - M11) - 2j * M34
    C[:, 1, 2] = np.sqrt(2) * (M13 - M23) + 1j * np.sqrt(2) * (M24 - M14)
    C[:, 1, 0], C[:, 2, 0], C[:, 2, 1] = C[:, 0, 1].conj(), C[:, 0, 2].conj(), C[:, 1, 2].conj()
    return C


def prepare(a):
    out = os.path.join(DATA, "airsar_sf.npz")
    if os.path.exists(out):
        print(f"exists: {out}")
        return
    import io
    import urllib.request
    import zipfile
    from PIL import Image
    os.makedirs(DATA, exist_ok=True)
    get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=300).read()
    if a.src:
        raw = open(a.src, "rb").read()
        raw = zipfile.ZipFile(a.src).read(next(n for n in zipfile.ZipFile(a.src).namelist() if n.endswith(".stk"))) if a.src.endswith(".zip") else raw
    else:
        print("downloading AIRSAR SF (archived IETR copy, 8.7 MB) ...", flush=True)
        z = zipfile.ZipFile(io.BytesIO(get(STK_URL)))
        raw = z.read(next(n for n in z.namelist() if n.endswith(".stk")))
    raw = np.frombuffer(raw, np.int8)
    assert raw.size == H * W * 10, raw.size
    label = np.array(Image.open(io.BytesIO(get(LABEL_URL))))
    assert label.shape == (H, W), label.shape
    C = decode_stk(raw).reshape(H, W, 3, 3)
    ev = np.linalg.eigvalsh(C.reshape(-1, 3, 3))
    print(f"decoded C: span median {np.median(np.trace(C, axis1=2, axis2=3).real):.4f}; "
          f"pixels with eigenvalue < -1e-6 trace (quantisation): {100 * ((ev[:, 0] / ev.sum(1)) < -1e-6).mean():.2f} %")
    tri = np.stack([C[..., 0, 0].real, C[..., 1, 1].real, C[..., 2, 2].real, C[..., 0, 1], C[..., 0, 2], C[..., 1, 2]])
    np.savez(out + ".tmp.npz", C=tri.astype(np.complex64), label=label.astype(np.int64))
    os.replace(out + ".tmp.npz", out)
    print(f"saved {out}; label counts " + ", ".join(f"{n}: {(label == k + 1).sum()}" for k, n in enumerate(CLASSES)))
    # evidence for the class names (see docstring): per-class polarimetric statistics
    span = C[..., 0, 0].real + C[..., 1, 1].real + C[..., 2, 2].real
    rho13 = C[..., 0, 2] / np.sqrt(C[..., 0, 0].real * C[..., 2, 2].real + 1e-30)
    stats = {"label_counts_by_value": {int(k): int((label == k).sum()) for k in range(6)},
             "negative_eigenvalue_share": float(((ev[:, 0] / ev.sum(1)) < -1e-6).mean()), "per_class": {}}
    for k, n in enumerate(CLASSES, start=1):
        m = label == k
        stats["per_class"][f"{k} {n}"] = {
            "pixels": int(m.sum()), "mean_span_dB": float(10 * np.log10(span[m]).mean()),
            "mean_HV_over_span": float((C[..., 1, 1].real / span)[m].mean()),
            "mean_cos_arg_C13": float(np.cos(np.angle(C[..., 0, 2]))[m].mean()),
            "mean_abs_rho13": float(np.abs(rho13)[m].mean())}
        print(f"  {k} {n:10s} " + " ".join(f"{a} {b:.3f}" for a, b in stats["per_class"][f"{k} {n}"].items()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "label_check.json"), "w") as fh:
        json.dump(stats, fh, indent=1)
    print("  expected: water = low HV/span and cos arg C13 ~ +1 (surface); urban = cos arg C13 < 0 (double bounce); "
          f"vegetation = highest HV/span (volume). Saved {os.path.join(OUT, 'label_check.json')}")


def features(C, model):
    """C: (6, H, W) complex [C11, C22, C33, C12, C13, C23] -> (nfeat, H, W) float32."""
    p = np.maximum(C[:3].real, 1e-6)
    f = [np.log(p)]
    rho = lambda c, i, j: c / np.sqrt(p[i] * p[j])
    r12, r13, r23 = rho(C[3], 0, 1), rho(C[4], 0, 2), rho(C[5], 1, 2)
    if model == "Pow+Mag":
        f.append(np.abs(np.stack([r12, r13, r23])))
    elif model == "Pow+HHVV":
        f.append(np.stack([r13.real, r13.imag]))
    elif model == "Pow+Coh":
        f.append(np.stack([r12.real, r12.imag, r13.real, r13.imag, r23.real, r23.imag]))
    return np.concatenate(f).astype(np.float32)


def split(label, seed):
    """Block split; returns valid patch centres (r, c) for train and test (whole window in one area)."""
    rng = np.random.default_rng(seed)
    nb = (-(-H // BLOCK), -(-W // BLOCK))
    for _ in range(100):
        blk = rng.random(nb) < TRAIN_SHARE
        area = np.kron(blk, np.ones((BLOCK, BLOCK), bool))[:H, :W]
        t = torch.as_tensor(area[None, None].astype(np.float32))
        # window [r-P/2, r+P/2) fully train / fully test
        full_tr = -F.max_pool2d(-F.pad(t, (P // 2, P // 2 - 1, P // 2, P // 2 - 1), value=0), P, 1)[0, 0].numpy() > 0.5
        full_te = -F.max_pool2d(-F.pad(1 - t, (P // 2, P // 2 - 1, P // 2, P // 2 - 1), value=0), P, 1)[0, 0].numpy() > 0.5
        tr = np.argwhere(full_tr & (label > 0))
        te = np.argwhere(full_te & (label > 0))
        if all((label[tuple(tr.T)] == k).sum() >= 100 and (label[tuple(te.T)] == k).sum() >= 100 for k in range(1, 6)):
            return tr, te
    raise RuntimeError("no split with every class in both areas")


def patches(feat, rc):
    """feat (C, H+P, W+P) padded tensor on DEV, rc (B, 2) centres -> (B, C, P, P)."""
    d = torch.arange(P, device=feat.device)
    r = rc[:, 0, None, None] + d[None, :, None]
    c = rc[:, 1, None, None] + d[None, None, :]
    return feat[:, r, c].permute(1, 0, 2, 3)


class FeatStem(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.out = n

    def forward(self, x):
        return x


# ----------------------------------------------------------------- train / eval


def run_id(model, npc, seed, steps):
    return f"{model}__n{npc}__s{seed}__st{steps}"


def train_one(model_name, npc, seed, steps, C, label, results):
    torch.manual_seed(seed)
    tr, te = split(label, seed)
    rng = np.random.default_rng(seed + 100)
    ytr_all = label[tuple(tr.T)]
    pick = np.concatenate([rng.permutation(np.flatnonzero(ytr_all == k))[:npc] for k in range(1, 6)])
    per_class = [int(min(npc, (ytr_all == k).sum())) for k in range(1, 6)]
    if min(per_class) < npc:
        print(f"  note: budget {npc}/class not met: " + ", ".join(f"{c} {v}" for c, v in zip(CLASSES, per_class) if v < npc), flush=True)
    tr = tr[pick]
    f = features(C, model_name)
    mu = f[:, tr[:, 0], tr[:, 1]].mean(1, keepdims=True)[..., None]
    sd = f[:, tr[:, 0], tr[:, 1]].std(1, keepdims=True)[..., None] + 1e-6
    f = (f - mu) / sd
    feat = F.pad(torch.as_tensor(f), (P // 2, P // 2, P // 2, P // 2)).to(DEV)  # centre r -> window rows r .. r+P-1
    rc_tr = torch.as_tensor(tr, device=DEV)
    y_tr = torch.as_tensor(label[tuple(tr.T)] - 1, device=DEV)
    model = InvClassifier(len(CLASSES), FeatStem(MODELS[model_name])).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    model.train()
    for step in range(steps):
        idx = torch.randint(0, len(rc_tr), (128,), device=DEV)
        tau = max(0.05, 0.05 ** (step / steps))
        loss = F.cross_entropy(model(patches(feat, rc_tr[idx]), tau=tau), y_tr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    train_s = time.time() - t0
    model.eval()
    rc_te = torch.as_tensor(te, device=DEV)
    pred = []
    with torch.no_grad():
        for i in range(0, len(rc_te), 2048):
            pred.append(model(patches(feat, rc_te[i:i + 2048])).argmax(1).cpu())
    pred = torch.cat(pred).numpy()
    yt = label[tuple(te.T)] - 1
    K = len(CLASSES)
    cm = np.bincount(yt * K + pred, minlength=K * K).reshape(K, K)
    oa = np.trace(cm) / cm.sum()
    rec = cm.diagonal() / cm.sum(1)
    pe = (cm.sum(0) * cm.sum(1)).sum() / cm.sum() ** 2
    r = {"model": model_name, "npc": npc, "seed": seed, "steps": steps, "oa": oa, "aa": rec.mean(),
         "kappa": (oa - pe) / (1 - pe), "recall": dict(zip(CLASSES, rec.tolist())), "cm": cm.tolist(),
         "n_train": len(tr), "n_train_per_class": dict(zip(CLASSES, per_class)), "n_test": len(te), "train_s": round(train_s, 1), "final_loss": loss.item()}
    with open(results, "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(f"  {run_id(model_name, npc, seed, steps)}: OA {100 * oa:.2f} AA {100 * rec.mean():.2f} kappa {r['kappa']:.3f} | "
          + " ".join(f"{n[:5]} {100 * v:.0f}" for n, v in zip(CLASSES, rec)) + f" ({train_s:.0f} s, {len(te)} test px)", flush=True)


def grid(a):
    d = np.load(os.path.join(DATA, "airsar_sf.npz"))
    C, label = d["C"], d["label"]
    os.makedirs(OUT, exist_ok=True)
    results = os.path.join(OUT, "results.jsonl")
    done = {run_id(r["model"], r["npc"], r["seed"], r["steps"]) for r in map(json.loads, open(results))} if os.path.exists(results) else set()
    todo = [(m, n, s) for s in SEEDS for n in NPC for m in MODELS if run_id(m, n, s, a.steps) not in done]
    print(f"polsf grid: {len(todo)} runs to do, device {DEV}", flush=True)
    for m, n, s in todo:
        train_one(m, n, s, a.steps, C, label, results)
    summarize()


def summarize():
    p = os.path.join(OUT, "results.jsonl")
    rows = [json.loads(l) for l in open(p)]
    from collections import defaultdict
    from statistics import mean, stdev
    ms = lambda v: f"{100 * v[0]:.1f}" if len(v) == 1 else f"{100 * mean(v):.1f} ± {100 * stdev(v):.1f}"
    g = defaultdict(list)
    for r in rows:
        g[(r["npc"], r["model"])].append(r)
    L = ["# PolSF AIRSAR San Francisco (L-band quad-pol): does the polarimetric phase help?", "",
         "Patch classification (16×16), spatially disjoint block split (30 % of 32×32 blocks train area, "
         "no train/test window overlap), n training patches per class, mean ± std over 5 seeds (split and init). "
         "OA overall accuracy, AA mean per-class recall, κ Cohen's kappa; then recall per class. "
         "Pow = log powers only; +Mag = coherence magnitudes; +HHVV = HH–VV correlation (with phase); "
         "+Coh = full normalised covariance (all correlations with phase).", ""]
    short = [r for r in rows if r["model"] == "Pow" and r["n_train"] < 5 * r["npc"]]
    if short:
        L += ["Training budget not met in some splits (a class has fewer valid training-area pixels than n; it then "
              "uses all of them): " + "; ".join(f"n={r['npc']}, seed {r['seed']}: {r['n_train']} patches"
                                              + (" (" + ", ".join(f"{c} {v}" for c, v in r["n_train_per_class"].items() if v < r["npc"]) + ")"
                                                 if "n_train_per_class" in r else "")
                                              for r in sorted(short, key=lambda r: (r["npc"], r["seed"]))) + ".", ""]
    L.append("Test pixels per seed: " + ", ".join(f"{r['n_test']:,}" for r in sorted(
        {r["seed"]: r for r in rows}.values(), key=lambda r: r["seed"])) + ".")
    L.append("")
    for npc in NPC:
        L += [f"## {npc} training patches per class", "",
              "| features | seeds | OA | AA | κ | " + " | ".join(CLASSES) + " |", "|---" * (5 + len(CLASSES)) + "|"]
        for m in MODELS:
            rr = g.get((npc, m))
            if rr:
                L.append(f"| {m} | {len(rr)} | {ms([r['oa'] for r in rr])} | {ms([r['aa'] for r in rr])} | "
                         f"{mean(r['kappa'] for r in rr):.3f} | " + " | ".join(ms([r['recall'][c] for r in rr]) for c in CLASSES) + " |")
        L.append("")
    open(os.path.join(OUT, "POLSF_RESULTS.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "grid", "summarize"])
    ap.add_argument("--src", default="", help="local SAN_FRANCISCO_AIRSAR.zip or .stk instead of downloading")
    ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args()
    {"prepare": lambda: prepare(a), "grid": lambda: grid(a), "summarize": summarize}[a.cmd]()


if __name__ == "__main__":
    main()
