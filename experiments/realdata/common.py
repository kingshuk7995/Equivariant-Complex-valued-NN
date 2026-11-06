"""Shared helpers for item 1 (real PolSAR data): paths, tile caches, transforms, splits,
and building the authors' models from their configs.

Data layout (created by experiments/run_realdata.sh):
  experiments/realdata/data/SAN_FRANCISCO_ALOS2/...      unzipped IETR archive
      .../VOL-ALOS2044980750-150324-HBQR1.1__A           (+ IMG-*, LED-*, TRL-* next to it)
      .../SF-ALOS2-label2d.png                            PolSF labels, copied next to the VOL file
  experiments/realdata/ext/Equivariant_CVNN               authors' code, pinned commit
  experiments/realdata/results/                           everything we produce

Two tile sets are used:
  polsf   : PolSF crop (rows 2832:7888, cols 736:3520) -> 79 x 43 = 3,397 tiles of 64x64, with labels
            (exactly torchcvnn.datasets.PolSFDataset, used by the authors for segmentation);
  alos_ae : the crop in the authors' released ALOS-2 autoencoder checkpoints
            (rows 3000:7500, cols 1000:3200) -> 70 x 34 = 2,380 tiles, no labels.
Axis convention: tile axis 0 (rows) is taken as azimuth, axis 1 (cols) as range.
"""

import json
import os
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = pathlib.Path(os.environ.get("POLSAR_DATA", HERE / "data"))
EXT = HERE / "ext" / "Equivariant_CVNN"
RES = pathlib.Path(os.environ.get("POLSAR_RESULTS", HERE / "results"))
CACHE = RES / "cache"
VOL_NAME = "VOL-ALOS2044980750-150324-HBQR1.1__A"
PATCH = 64
POLSF_CLASSES = ["unlabel", "Mountain", "Water", "Vegetation", "High-Density Urban",
                 "Low-Density Urban", "Developed"]
ALOS_AE_CROP = ((3000, 1000), (7500, 3200))   # from checkpoints/saved_cvnn_*/config.yml


def alos_dir():
    hits = sorted(DATA.rglob(VOL_NAME))
    if not hits:
        sys.exit(f"cannot find {VOL_NAME} under {DATA}; run: bash experiments/run_realdata.sh fetch")
    return hits[0].parent


def _atomic_save(path, arr):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def load_tiles(kind):
    """Returns (X, Y): X complex64 (n, 4, 64, 64) as [HH, HV, VH, VV] (calibrated),
    Y uint8 (n, 64, 64) labels for 'polsf', None for 'alos_ae'. Cached under results/cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    fx, fy = CACHE / f"{kind}_X.npy", CACHE / f"{kind}_Y.npy"
    if fx.exists() and (kind != "polsf" or fy.exists()):
        return np.load(fx, mmap_mode="r"), (np.load(fy) if kind == "polsf" else None)

    from torchcvnn.datasets import ALOSDataset, PolSFDataset
    d = alos_dir()
    if kind == "polsf":
        ds = PolSFDataset(str(d), patch_size=(PATCH, PATCH), patch_stride=(PATCH, PATCH))
    elif kind == "alos_ae":
        ds = ALOSDataset(d / VOL_NAME, crop_coordinates=ALOS_AE_CROP,
                         patch_size=(PATCH, PATCH), patch_stride=(PATCH, PATCH))
    else:
        raise ValueError(kind)
    n = len(ds)
    print(f"  caching {n} {kind} tiles from {d} (one-off) ...", flush=True)
    X = np.empty((n, 4, PATCH, PATCH), np.complex64)
    Y = np.empty((n, PATCH, PATCH), np.uint8) if kind == "polsf" else None
    for i in range(n):
        item = ds[i]
        if kind == "polsf":
            X[i], Y[i] = item[0], item[1]
        else:
            X[i] = item
        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{n}", flush=True)
    _atomic_save(fx, X)
    if Y is not None:
        _atomic_save(fy, Y)
    return X, Y


def to3(x):
    """[HH, HV, VH, VV] -> [HH, (HV+VH)/2, VV] (torchcvnn PolSAR(out_channel=3), what the authors use)."""
    return np.stack([x[:, 0], 0.5 * (x[:, 1] + x[:, 2]), x[:, 3]], 1)


def log_amplitude(x, vmin, vmax):
    """torchcvnn LogAmplitude(keep_phase=True), batched: amplitude clipped to [vmin, vmax],
    log10-normalised to [0, 1], phase kept. Commutes with a global phase rotation."""
    from torchcvnn.transforms import LogAmplitude
    t = LogAmplitude(min_value=float(vmin), max_value=float(vmax), keep_phase=True)
    return t(torch.as_tensor(np.ascontiguousarray(x)))


def polsf_split(Y, seed=0):
    """70/15/15 split stratified by each tile's majority labelled class (cached in results/)."""
    p = RES / f"polsf_split_seed{seed}.json"
    if p.exists():
        return json.loads(p.read_text())
    rng = np.random.default_rng(seed)
    maj = np.array([np.bincount(y[y > 0].ravel(), minlength=7).argmax() if (y > 0).any() else 0 for y in Y])
    split = {"train": [], "val": [], "test": []}
    for c in np.unique(maj):
        idx = rng.permutation(np.flatnonzero(maj == c))
        n_te, n_va = int(round(0.15 * len(idx))), int(round(0.15 * len(idx)))
        split["test"] += idx[:n_te].tolist()
        split["val"] += idx[n_te:n_te + n_va].tolist()
        split["train"] += idx[n_te + n_va:].tolist()
    RES.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(split))
    return split


# ----------------------------------------------------------------- authors' code


def authors_code():
    """Make the authors' package importable (pinned clone in ext/). Only cvnn.config_utils and
    cvnn.models are imported (no wandb/hydra/torchinfo)."""
    src = EXT / "src"
    if not (src / "cvnn").exists():
        sys.exit(f"authors' code not found at {EXT}; run: bash experiments/run_realdata.sh fetch")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def build_authors_model(cfg, task):
    """Same as cvnn.model_utils.build_model_from_config, without its torchinfo import."""
    authors_code()
    from cvnn.config_utils import get_model_params
    from cvnn.models import AutoEncoder, UNet
    p = get_model_params(cfg)
    p.pop("latent_dim", None)
    if task == "reconstruction":
        p.pop("num_classes", None)
        return AutoEncoder(**p)
    if task == "segmentation":
        if "num_classes" not in p:
            p["num_classes"] = cfg["model"]["inferred_num_classes"]
        return UNet(**p)
    raise ValueError(task)


def load_checkpoint(path, trust=False):
    """weights_only=True by default (no arbitrary code). trust=True (env TRUST_CHECKPOINTS=1)
    falls back to full unpickling — only for files you trust."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if not trust:
            sys.exit(f"{path}: weights_only load failed ({type(e).__name__}: {str(e)[:200]}).\n"
                     "If you trust the file, rerun with TRUST_CHECKPOINTS=1.")
        return torch.load(path, map_location="cpu", weights_only=False)


def lps_indices(probs):
    """Down-block outputs -> per-layer selected component index (B,) or None (non-LPS layers)."""
    out = []
    for p in probs:
        if not isinstance(p, torch.Tensor):
            continue
        out.append(p.argmax(1) if p.dim() == 2 else p.reshape(p.shape[0], -1)[:, 0])
    return torch.stack(out, 1) if out else None


def set_gumbel_tau(model, tau):
    for m in model.modules():
        t = getattr(m, "gumbel_tau", None)
        if isinstance(t, torch.Tensor):
            t.fill_(tau)


def strict_fp32():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def rotate(x, phi):
    """Global phase rotation; exact for pi/2 and pi."""
    import math
    if abs(phi - math.pi / 2) < 1e-12:
        return torch.complex(-x.imag, x.real)
    if abs(phi - math.pi) < 1e-12:
        return -x
    return x * torch.polar(torch.ones((), dtype=x.real.dtype, device=x.device),
                           torch.tensor(phi, dtype=x.real.dtype, device=x.device))
