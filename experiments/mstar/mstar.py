"""Real-world test: SAR automatic target recognition on MSTAR complex chips.

Data: MSTAR public release (10 vehicle classes, X-band, single-look complex chips), from the
Kaggle dataset scream11/mstar-complex-mat (magnitude + phase per chip). SOC-style protocol with ALL
serial numbers: train on 17 deg depression angle (3,671 chips), test on 15 deg (3,203 chips). The usual
10-class SOC benchmark keeps only one serial of BMP2 (SN 9563) and T72 (SN 132): 2,747 / 2,425 chips.
This repository uses all serials (BMP2: 698 / 587 chips, T72: 691 / 582), so its accuracies are not
directly comparable with SOC numbers in the literature.

Why this is the right real-world check: in SAR ATR the nuisances are exactly the proposal's group.
  * global phase  : the absolute phase of a chip depends on the range to the target modulo the
                    wavelength (~3 cm at X-band) — physically arbitrary;
  * translation   : the target is not exactly centred in the chip (here: NON-circular crop shifts,
                    i.e. a real displacement, not the circular shift the theory covers);
  * Doppler       : a residual frequency offset = a linear phase ramp (modulation).

Preprocessing (phase-equivariant): centre 128x128, amplitude compression
z -> log(1 + |z|/s) e^{j arg z} with s = training RMS amplitude; the network sees the centre 96x96.

Models (train/models.py). All have 3 LPS downsamplings and a global mean, so they are exactly
circular-shift invariant:
  Real-Amp         real CNN on |z| (phase discarded)                         phase-invariant
  Real-ReIm        real CNN on [Re z, Im z] (common practice)                NOT phase-invariant
  Real-ReIm+phaug  same, trained with random global-phase augmentation       learned invariance
  Inv-Herm         complex 5x5 filter bank -> zero-lag Hermitian features -> real CNN   exact invariance
  Inv-Coh          complex 5x5 filter bank -> normalised coherency + log power -> real CNN
  P-Norm, G-Norm/H0  fully complex LPS networks (paper-style / proposal backbone); on speckled SLC
                   they learn very slowly (~30 % after 500 steps) — kept, 100 % data only, as a
                   documented negative result.
Training fractions 100 % and 20 % of the 17-deg chips (same number of steps).

Test metrics (15 deg):
  acc               clean accuracy
  phase_acc/_cons   accuracy with a random global phase per chip / share of unchanged predictions
  crop{k}_acc/_cons crop window shifted by k px (random direction, k = 2, 4, 8): real displacement
  circ_cons         prediction unchanged under a circular roll (theory sanity: 100 % for LPS)
  dopp{k}_acc/_cons modulation by k bins (k = 1, 2, 4) along a random axis
  sel_flip          share of chips whose LPS choice changes under the random phase

Restartable: every run checkpoints each 250 steps (ckpt/<run>/last.pt) and resumes; finished
runs (in results.jsonl) are skipped. Shard the grid over several machines with --shard i/n.

Usage:
  python mstar.py prepare                      # build the cache (once)
  python mstar.py grid [--shard 0/2] [--steps 3000]
  python mstar.py grid --grid af               # application: SAR autofocus models (see MODELS_AF)
  python mstar.py afeval                       # all saved models under motion phase errors -> AF_RESULTS.md
  python mstar.py reeval                       # re-evaluate all saved final.pt with evaluation v2
  python mstar.py summarize                    # -> MSTAR_RESULTS.md (v2) or MSTAR_RESULTS_v1.md
  python mstar.py --domain linear grid --grid af   # corrected autofocus pipeline (see DOMAIN below)
  python mstar.py --domain linear afeval           # -> results_af_linf.jsonl, AF_RESULTS_linf.md
  python mstar.py --domain linear --blur crop afeval   # earlier variant (blur on the crop) -> *_lin
Env: MSTAR_DIR (folder containing the .mat tree), MSTAR_OUT (results folder), CODE_ROOT (repo root).
"""

import argparse
import glob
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
from models import AutofocusCanon, PGAFocus, build_classifier  # noqa: E402

MSTAR_DIR = os.environ.get("MSTAR_DIR", os.path.join(HERE, "data"))
OUT = os.environ.get("MSTAR_OUT", os.path.join(HERE, "results"))
CLASSES = ["2S1", "BMP2", "BRDM_2", "BTR70", "BTR_60", "D7", "T62", "T72", "ZIL131", "ZSU_23_4"]
FULL, CROP = 128, 96
MODELS = ["Real-Amp", "Real-ReIm", "Real-ReIm+phaug", "Inv-Herm", "Inv-Coh", "P-Norm", "G-Norm/H0"]
COMPLEX_ONLY_FULL = {"P-Norm", "G-Norm/H0"}       # slow learners: 100 % data only
# Follow-up grid "ab" (2026-11-15):
#   A  does phase add to amplitude?   Fuse-AmpCoh / Fuse-AmpHerm = [|z|, invariant features] -> real LPS CNN
#   B  residual Doppler:  +dopaug = random linear phase ramps (±4 bins, both axes) in training;
#                         +dcanon = exact Doppler canonicalisation (lag-1 autocorrelation demodulation)
MODELS_AB = ["Fuse-AmpCoh", "Fuse-AmpHerm", "Real-ReIm+dopaug", "Inv-Coh+dopaug", "Inv-Coh+dcanon",
             "Fuse-AmpCoh+dcanon"]
# Application grid "af" (2026-11-25): SAR autofocus. Uncompensated platform motion = azimuth phase error.
#   +defaug  = random azimuth phase errors (quadratic defocus, vibration, random-walk motion) in training
#   +pga     = classical phase gradient autofocus front-end (the practical baseline)
#   +afcanon = exact autofocus canonicaliser (removes any azimuth phase error up to a global phase)
MODELS_AF = ["Real-Amp+defaug", "Real-ReIm+defaug", "Real-Amp+pga", "Real-Amp+afcanon", "Inv-Coh+afcanon",
             "Fuse-AmpCoh+afcanon"]
GRIDS = {"base": MODELS, "ab": MODELS_AB, "af": MODELS_AF}
ALL_MODELS = MODELS + MODELS_AB + MODELS_AF
TRAIN_SUFFIXES = ("+phaug", "+dopaug", "+defaug")  # training-only; "+dcanon", "+afcanon", "+pga" are part of the model
FRACS = [1.0, 0.2]
SEEDS = [0, 1, 2]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# MSTAR_GPU_DUTY < 1 pauses after each GPU step so the GPU is busy only about that fraction of the time
# (e.g. 0.6 -> ~60 % utilisation, ~1.7x wall time). Same computation, so results are unchanged; train_s includes pauses.
GPU_DUTY = float(os.environ.get("MSTAR_GPU_DUTY", "1.0"))
_t_last = [None]

# DOMAIN (2026-11-29, correction of the autofocus experiment).
#   "log"    (original): load() returns log(1 + |z|/s) e^{j arg z}; every nuisance and front-end acts on that.
#            Fine for global phase, Doppler ramps and crops (per-pixel phase factors / pixel moves commute with
#            the per-pixel amplitude compression), but NOT for motion phase errors: physically the azimuth
#            phase error convolves the LINEAR complex image, before any compression.
#   "linear" (corrected): load() returns z/s; motion errors, +defaug, +pga and +afcanon act on the linear
#            signal, and the compression log(1+|z|) e^{j arg z} is applied inside the network, right before the
#            classifier proper (a forward pre-hook on the innermost model, so state_dict keys are unchanged).
#            On clean / phase / Doppler / crop inputs this is the same function as "log", so the saved
#            weights of models without an autofocus component are reused as they are (AF_SENSITIVE below
#            must be retrained). Outputs get a "_lin" suffix: ckpt_lin/, results_lin.jsonl,
#            results_af_lin.jsonl, AF_RESULTS_lin.md.
DOMAIN = os.environ.get("MSTAR_DOMAIN", "log")
AF_SENSITIVE = ("+defaug", "+pga", "+afcanon")   # training or front-end touches the motion error

# BLUR (2026-11-30, linear domain only): where the motion phase error is applied.
#   "crop" (earlier): on the 96 x 96 crop the network sees. The FFT phase multiply is then circular over
#          exactly the network's window, i.e. exactly the operator +afcanon inverts and PGA models, so the
#          canonicaliser is flat BY CONSTRUCTION and blur wraps around the chip edges. Outputs "_lin".
#   "full" (default): on the full 128 x 128 chip, then the centre 96 x 96 is cropped. Energy now leaks into
#          and out of the window as with a real defocused scene, and no front-end is exact any more.
#          Outputs "_linf". Only the +defaug models must be retrained (their training blur moves to the
#          full chip too); +pga / +afcanon weights from ckpt_lin are reused (their training sees no blur).
BLUR = os.environ.get("MSTAR_BLUR", "full")


def sfx():
    if DOMAIN != "linear":
        return ""
    return "_linf" if BLUR == "full" else "_lin"


def ckpt_ok(rid, path):
    """Is checkpoint `path` (run id `rid`) valid for the current DOMAIN / BLUR?"""
    path = path.replace("\\", "/")
    lin, linf = "/ckpt_lin/" in path, "/ckpt_linf/" in path
    if DOMAIN != "linear":
        return not (lin or linf)                 # linear-domain weights are not valid in the log pipeline
    if not af_sensitive(rid):
        return True                              # same function in both domains (check_11)
    if "+defaug" in rid:                         # trained with blur: must match where the blur is applied
        return linf if BLUR == "full" else lin
    return lin or linf                           # +pga / +afcanon: trained without blur, linear domain


def find_checkpoints():
    """run id -> final.pt over every root, filtered by ckpt_ok; earlier roots win."""
    roots = [os.path.join(OUT, "ckpt" + sfx())]
    if DOMAIN == "linear":
        roots.append(os.path.join(OUT, "ckpt_lin"))
    roots += [os.path.join(OUT, "ckpt"), os.path.join(HERE, "kaggle_out"), os.path.join(HERE, "weights")]
    cks = {}
    for root in dict.fromkeys(roots):
        for f in sorted(glob.glob(os.path.join(root, "**", "final.pt"), recursive=True)):
            rid = os.path.basename(os.path.dirname(f))
            if ckpt_ok(rid, f):
                cks.setdefault(rid, f)
    return cks


def af_sensitive(model_name):
    return any(t in model_name for t in AF_SENSITIVE)


def _compress_hook(module, args, kwargs):
    x = args[0]
    return (torch.polar(torch.log1p(x.abs()), x.angle()),) + tuple(args[1:]), kwargs


def make_model(model_name):
    """build_classifier + (linear domain) amplitude compression right after the autofocus front-ends
    (+afcanon / +pga), i.e. in front of everything else, including +dcanon: a Doppler ramp commutes with the
    compression, and keeping +dcanon on compressed data keeps those saved models the same function."""
    model = build_classifier(base_name(model_name), len(CLASSES))
    if DOMAIN == "linear":
        inner = model
        while isinstance(inner, (AutofocusCanon, PGAFocus)):
            inner = inner.model
        inner.register_forward_pre_hook(_compress_hook, with_kwargs=True)
    return model


def throttle():
    if GPU_DUTY >= 1.0 or DEV != "cuda":
        return
    torch.cuda.synchronize()
    now = time.perf_counter()
    if _t_last[0] is not None:
        time.sleep(min(0.5, (now - _t_last[0]) * (1.0 / GPU_DUTY - 1.0)))
    _t_last[0] = time.perf_counter()


# ----------------------------------------------------------------- data


def prepare():
    cache = os.path.join(OUT, "mstar_cache.npz")
    if os.path.exists(cache):
        print(f"cache exists: {cache}")
        return
    import scipy.io
    files = sorted(glob.glob(os.path.join(MSTAR_DIR, "**", "*.mat"), recursive=True))
    if not files:
        sys.exit(f"no .mat files under {MSTAR_DIR}")
    X, y, dep, az = [], [], [], []
    skipped = 0
    for f in files:
        parts = f.replace("\\", "/").split("/")
        cls = next((p for p in parts if p in CLASSES), None)
        deg = next((p for p in parts if p.endswith("_DEG")), None)
        if cls is None or deg is None:
            skipped += 1
            continue
        m = scipy.io.loadmat(f)
        z = m["magnitude"].astype(np.float32) * np.exp(1j * m["phase"].astype(np.float32))
        H, W = z.shape
        if H < FULL or W < FULL:
            skipped += 1
            continue
        r0, c0 = (H - FULL) // 2, (W - FULL) // 2
        X.append(z[r0:r0 + FULL, c0:c0 + FULL].astype(np.complex64))
        y.append(CLASSES.index(cls))
        dep.append(int(deg.split("_")[0]))
        az.append(float(np.asarray(m.get("azimuth_deg", [[np.nan]])).ravel()[0]))
    os.makedirs(OUT, exist_ok=True)
    np.savez(cache + ".tmp.npz", X=np.stack(X), y=np.array(y), dep=np.array(dep), az=np.array(az))
    os.replace(cache + ".tmp.npz", cache)
    print(f"cached {len(X)} chips ({skipped} skipped): " +
          ", ".join(f"{d} deg: {int((np.array(dep) == d).sum())}" for d in sorted(set(dep))))


def load():
    d = np.load(os.path.join(OUT, "mstar_cache.npz"))
    X, y, dep = d["X"], d["y"], d["dep"]
    tr, te = dep == 17, dep == 15
    s = np.sqrt(np.mean(np.abs(X[tr]) ** 2))
    if DOMAIN == "linear":
        Xc = X / s                                                       # compression happens in make_model
    else:
        Xc = np.log1p(np.abs(X) / s) * np.exp(1j * np.angle(X))           # phase-equivariant compression
    Xt = torch.as_tensor(Xc.astype(np.complex64))[:, None]              # (n, 1, 128, 128)
    yt = torch.as_tensor(y.astype(np.int64))
    return Xt[tr], yt[tr], Xt[te], yt[te]


def crop(x, dy=0, dx=0):
    o = (FULL - CROP) // 2
    return x[..., o + dy:o + dy + CROP, o + dx:o + dx + CROP]


def rotate(x, phi):
    return x * torch.polar(torch.ones_like(phi), phi)


def modulate(x, k, axis):
    n = torch.arange(CROP, device=x.device, dtype=torch.float32)
    ph = 2 * math.pi * k * n / CROP
    ph = ph[:, None] if axis == 0 else ph[None, :]
    return x * torch.polar(torch.ones_like(ph), ph)


# ----------------------------------------------------------------- train / eval


def base_name(model_name):
    for suf in TRAIN_SUFFIXES:
        model_name = model_name.replace(suf, "")
    return model_name


def phase_error(x, phi, axis):
    """Apply an azimuth phase error: multiply each frequency of image axis `axis` (0 or 1) by e^{j phi}.
    phi has shape (B, N) in fftshift order (frequency -N/2 ... N/2-1)."""
    dim = -2 if axis == 0 else -1
    X = torch.fft.fftshift(torch.fft.fft(x, dim=dim), dim=dim)
    h = torch.polar(torch.ones_like(phi), phi)
    h = h[:, None, :, None] if axis == 0 else h[:, None, None, :]
    return torch.fft.ifft(torch.fft.ifftshift(X * h, dim=dim), dim=dim)


def random_phase_error(B, N, kind, strength, g=None, device="cpu"):
    """Phase-error families from platform motion, phi of shape (B, N); u = normalised frequency in [-1, 1).
    quad : +-strength * u^2                        (constant velocity error: defocus; strength = band-edge phase)
    sine : strength * sin(pi f u + theta), f=1..4  (vibration: paired echoes)
    rw   : smoothed random walk with RMS = strength (irregular motion)"""
    u = (torch.arange(N, dtype=torch.float32) - N // 2) / (N / 2)
    r = lambda *sh: torch.rand(*sh, generator=g)
    if kind == "quad":
        sign = torch.where(r(B, 1) < 0.5, -1.0, 1.0)
        phi = strength * sign * u ** 2
    elif kind == "sine":
        f = torch.randint(1, 5, (B, 1), generator=g).float()
        phi = strength * torch.sin(math.pi * f * u + 2 * math.pi * r(B, 1))
    elif kind == "rw":
        w = torch.cumsum(torch.randn(B, N, generator=g), -1)
        w = F.avg_pool1d(w[:, None], 9, 1, 4, count_include_pad=False)[:, 0]
        w = w - w.mean(-1, keepdim=True)
        phi = strength * w / w.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    else:
        raise ValueError(kind)
    return phi.to(device)


AF_TESTS = [("quad", math.pi), ("quad", 4 * math.pi), ("quad", 8 * math.pi), ("sine", math.pi),
            ("rw", math.pi / 2), ("rw", math.pi)]


def run_id(model, frac, seed, steps):
    return f"{model.replace('/', '_')}__f{frac}__s{seed}__st{steps}"


@torch.no_grad()
def predict(model, x, bs=256):
    model.eval()
    ps, ss = [], []
    for i in range(0, len(x), bs):
        o, s = model(x[i:i + bs].to(DEV), return_sel=True)
        ps.append(o.argmax(1).cpu())
        ss.append(torch.stack(s, 1).cpu())
        throttle()
    return torch.cat(ps), torch.cat(ss)


def evaluate(model, Xte, yte, seed):
    # strict float32 for evaluation: TF32 alone costs ~0.03 % phase consistency (item 6)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return _evaluate_v2(model, Xte, yte)
    finally:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True


def _evaluate(model, Xte, yte, seed):
    # v1 (used for the first grid; superseded by _evaluate_v2, kept for the record). Flaw: the
    # Doppler axis was drawn once per seed for all chips, so 'dopp' mixed up the axis with the seed
    # (seed 0 always got one axis, seeds 1-2 the other -> ±23 % std across seeds).
    g = torch.Generator().manual_seed(1000 + seed)
    xc = crop(Xte)
    p0, s0 = predict(model, xc)
    acc = lambda p: (p == yte).float().mean().item()
    cons = lambda p: (p == p0).float().mean().item()
    r = {"acc": acc(p0)}
    phi = torch.rand(len(xc), 1, 1, 1, generator=g) * 2 * math.pi
    pp, sp = predict(model, rotate(xc, phi))
    r.update(phase_acc=acc(pp), phase_cons=cons(pp), sel_flip=(sp != s0).any(1).float().mean().item())
    for k in (2, 4, 8):
        ang = torch.rand(len(xc), generator=g) * 2 * math.pi
        dy, dx = torch.round(k * torch.sin(ang)).long(), torch.round(k * torch.cos(ang)).long()
        xs = torch.stack([crop(Xte[i], int(dy[i]), int(dx[i])) for i in range(len(Xte))])
        ps, _ = predict(model, xs)
        r[f"crop{k}_acc"], r[f"crop{k}_cons"] = acc(ps), cons(ps)
    s = torch.randint(1, 16, (2,), generator=g).tolist()
    pc, _ = predict(model, torch.roll(xc, s, (2, 3)))
    r["circ_cons"] = cons(pc)
    for k in (1, 2, 4):
        ax = int(torch.randint(0, 2, (1,), generator=g))
        pd, _ = predict(model, modulate(xc, k, ax))
        r[f"dopp{k}_acc"], r[f"dopp{k}_cons"] = acc(pd), cons(pd)
    return r


@torch.no_grad()
def predict_logits(model, x, bs=256):
    model.eval()
    os_, ss = [], []
    for i in range(0, len(x), bs):
        o, s = model(x[i:i + bs].to(DEV), return_sel=True)
        os_.append(o.double().cpu())
        ss.append(torch.stack(s, 1).cpu())
        throttle()
    return torch.cat(os_), torch.cat(ss)


EVAL_SEED = 1234   # v2: one fixed set of nuisances for every model and seed (paired comparison)
TIE_REL = 1e-3     # top-2 logit gap below this (relative to the max |logit|) counts as a near-tie


def _evaluate_v2(model, Xte, yte):
    g = torch.Generator().manual_seed(EVAL_SEED)
    xc = crop(Xte)
    l0, s0 = predict_logits(model, xc)
    p0 = l0.argmax(1)
    acc = lambda p: (p == yte).float().mean().item()
    cons = lambda p: (p == p0).float().mean().item()
    top2 = l0.topk(2, 1).values
    tie = (top2[:, 0] - top2[:, 1]) < TIE_REL * l0.abs().amax(1).clamp_min(1e-12)
    r = {"acc": acc(p0), "eval": "v2", "n_pred_classes": int(p0.unique().numel()),
         "tie_frac": tie.float().mean().item()}
    phi = torch.rand(len(xc), 1, 1, 1, generator=g) * 2 * math.pi
    lp, sp = predict_logits(model, rotate(xc, phi))
    pp = lp.argmax(1)
    flip = pp != p0
    r.update(phase_acc=acc(pp), phase_cons=cons(pp), sel_flip=(sp != s0).any(1).float().mean().item(),
             phase_flip_at_tie=(flip & tie).float().sum().item() / max(1, int(flip.sum())),
             phase_logit_dev=((lp - l0).abs().amax(1) / l0.abs().amax(1).clamp_min(1e-12)).max().item())
    for k in (2, 4, 8):
        ang = torch.rand(len(xc), generator=g) * 2 * math.pi
        dy, dx = torch.round(k * torch.sin(ang)).long(), torch.round(k * torch.cos(ang)).long()
        xs = torch.stack([crop(Xte[i], int(dy[i]), int(dx[i])) for i in range(len(Xte))])
        ps = predict_logits(model, xs)[0].argmax(1)
        r[f"crop{k}_acc"], r[f"crop{k}_cons"] = acc(ps), cons(ps)
    s = torch.randint(1, 16, (2,), generator=g).tolist()
    r["circ_cons"] = cons(predict_logits(model, torch.roll(xc, s, (2, 3)))[0].argmax(1))
    for k in (1, 2, 4):
        a_, c_ = [], []
        for ax in (0, 1):                      # both image axes, every chip, separately reported
            pd = predict_logits(model, modulate(xc, k, ax))[0].argmax(1)
            r[f"dopp{k}_ax{ax}_acc"], r[f"dopp{k}_ax{ax}_cons"] = acc(pd), cons(pd)
            a_.append(acc(pd)); c_.append(cons(pd))
        r[f"dopp{k}_acc"], r[f"dopp{k}_cons"] = sum(a_) / 2, sum(c_) / 2
    return r


def reeval():
    """Re-evaluate every saved final.pt (local ckpt/ and kaggle_out/*/results/ckpt/) with _evaluate_v2.
    Training metadata is copied from results.jsonl. Writes results_v2.jsonl; finished runs are skipped."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    old = {}
    p1 = os.path.join(OUT, "results.jsonl")
    if os.path.exists(p1):
        old = {run_id(r["model"], r["frac"], r["seed"], r["steps"]): r for r in map(json.loads, open(p1))}
    p2 = os.path.join(OUT, f"results_v2{sfx()}.jsonl")
    done = {run_id(r["model"], r["frac"], r["seed"], r["steps"]) for r in map(json.loads, open(p2))} \
        if os.path.exists(p2) else set()
    cks = find_checkpoints()
    names = {m.replace("/", "_"): m for m in ALL_MODELS}
    todo = sorted(r for r in set(cks) - done if r.split("__")[0] in names)
    print(f"reeval: {len(cks)} checkpoints, {len(todo)} to evaluate", flush=True)
    if not todo:
        return
    _, _, Xte, yte = load()
    for rid in todo:
        mname, f_, s_, st_ = rid.split("__")
        model_name, frac, seed, steps = names[mname], float(f_[1:]), int(s_[1:]), int(st_[2:])
        model = make_model(model_name).to(DEV)
        model.load_state_dict(torch.load(cks[rid], map_location=DEV, weights_only=True))
        r = _evaluate_v2(model, Xte, yte)
        meta = old.get(rid, {})
        r.update(model=model_name, frac=frac, seed=seed, steps=steps,
                 **{k: meta[k] for k in ("n_train", "train_s", "final_loss", "resumed_from", "device") if k in meta})
        with open(p2, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"  {rid}: acc {100 * r['acc']:.2f} | phase cons {100 * r['phase_cons']:.2f} (ties {100 * r['tie_frac']:.2f}) "
              f"| dopp4 ax0/ax1 acc {100 * r['dopp4_ax0_acc']:.1f}/{100 * r['dopp4_ax1_acc']:.1f}", flush=True)


def train_one(model_name, frac, seed, steps, bs, lr, data, results):
    Xtr, ytr, Xte, yte = data
    rid = run_id(model_name, frac, seed, steps)
    ckdir = os.path.join(OUT, "ckpt" + sfx(), rid)
    os.makedirs(ckdir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if frac < 1.0:  # class-stratified subset, fixed per seed
        rng = np.random.default_rng(seed)
        keep = np.concatenate([rng.permutation(np.flatnonzero(ytr.numpy() == c))[:max(1, int(round(frac * (ytr == c).sum().item())))]
                               for c in range(len(CLASSES))])
        Xtr, ytr = Xtr[keep], ytr[keep]
    aug = model_name.endswith("+phaug")
    dopaug = model_name.endswith("+dopaug")
    defaug = model_name.endswith("+defaug")
    model = make_model(model_name).to(DEV)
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
    blur_full = defaug and DOMAIN == "linear" and BLUR == "full"
    assert not (blur_full and (aug or dopaug)), "full-chip blur is implemented for +defaug alone"
    xtr_c = (Xtr[:, :, :FULL, :FULL] if blur_full else crop(Xtr)).to(DEV)   # full chips: blur first, crop after
    ytr_d = ytr.to(DEV)
    t0 = time.time()
    model.train()
    loss = torch.tensor(float("nan"))
    for step in range(start, steps):
        idx = torch.randint(0, len(xtr_c), (bs,), device=DEV)
        xb = xtr_c[idx]
        if aug:
            xb = rotate(xb, torch.rand(bs, 1, 1, 1, device=DEV) * 2 * math.pi)
        if defaug:   # random motion phase error on each axis with prob 1/2 (azimuth axis is not recorded), plus global phase
            for ax in (0, 1):
                kind = ("quad", "sine", "rw")[int(torch.randint(0, 3, (1,)))]
                top = {"quad": 8 * math.pi, "sine": math.pi, "rw": math.pi}[kind]
                n_err = FULL if blur_full else CROP
                phi = random_phase_error(bs, n_err, kind, 1.0, device=DEV) * (torch.rand(bs, 1, device=DEV) * top)
                phi = phi * (torch.rand(bs, 1, device=DEV) < 0.5)
                xb = phase_error(xb, phi, ax)
            if blur_full:
                xb = crop(xb)
            xb = rotate(xb, torch.rand(bs, 1, 1, 1, device=DEV) * 2 * math.pi)
        if dopaug:   # random linear phase ramp, k ~ U(-4, 4) bins on each axis, plus a random global phase
            k = (torch.rand(bs, 2, device=DEV) * 8 - 4) * 2 * math.pi / CROP
            n = torch.arange(CROP, device=DEV, dtype=torch.float32)
            ph = k[:, 0, None, None, None] * n[:, None] + k[:, 1, None, None, None] * n[None, :]
            ph = ph + torch.rand(bs, 1, 1, 1, device=DEV) * 2 * math.pi
            xb = xb * torch.polar(torch.ones_like(ph), ph)
        tau = max(0.05, 0.05 ** (step / steps))
        loss = F.cross_entropy(model(xb, tau=tau), ytr_d[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        throttle()
        if step % 500 == 0:
            print(f"    {rid} step {step} loss {loss.item():.4f}", flush=True)
        if (step + 1) % 250 == 0 and step + 1 < steps:
            st = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "step": step + 1, "rng_cpu": torch.get_rng_state(),
                  "rng_cuda": torch.cuda.get_rng_state() if DEV == "cuda" else torch.zeros(1)}
            torch.save(st, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    train_s = time.time() - t0
    torch.save(model.state_dict(), os.path.join(ckdir, "final.pt"))
    r = evaluate(model, Xte, yte, seed)
    r.update(model=model_name, frac=frac, seed=seed, steps=steps, n_train=len(Xtr),
             train_s=round(train_s, 1), final_loss=loss.item(), resumed_from=start, device=torch.cuda.get_device_name() if DEV == "cuda" else "cpu")
    with open(results, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"  {rid}: acc {100 * r['acc']:.2f} | phase cons {100 * r['phase_cons']:.2f} | "
          f"crop8 cons {100 * r['crop8_cons']:.2f} | dopp2 cons {100 * r['dopp2_cons']:.2f} ({train_s:.0f} s)", flush=True)


def grid(a):
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    results = os.path.join(OUT, f"results{sfx()}.jsonl")
    done = set()
    if os.path.exists(results):
        done = {run_id(r["model"], r["frac"], r["seed"], r["steps"]) for r in map(json.loads, open(results))}
    configs = [(m, f, s) for s in SEEDS for f in FRACS for m in GRIDS[a.grid]
               if not (m in COMPLEX_ONLY_FULL and f < 1.0)]
    if DOMAIN == "linear":   # the other models are the same function in both domains: reuse their weights
        configs = [c for c in configs if af_sensitive(c[0])]
        if BLUR == "full":   # +pga / +afcanon see no blur in training: their ckpt_lin weights are reused
            configs = [c for c in configs if "+defaug" in c[0]]
    i, n = map(int, a.shard.split("/"))
    mine = [c for j, c in enumerate(configs) if j % n == i]
    todo = [c for c in mine if run_id(*c, a.steps) not in done]
    print(f"grid {a.grid} shard {i}/{n}: {len(mine)} configs, {len(todo)} to run, device {DEV}", flush=True)
    if not todo:
        return
    data = load()
    t_end = time.time() + a.max_hours * 3600
    for m, f, s in todo:
        if time.time() > t_end:
            print("  time budget reached; rerun to continue", flush=True)
            break
        train_one(m, f, s, a.steps, a.bs, a.lr, data, results)


def afeval():
    """Accuracy and consistency of every saved model (local ckpt/, kaggle_out/, weights/) under motion phase
    errors (AF_TESTS) along image axis 0 and 1, with one fixed set of errors for all models; strict float32.
    Writes results_af{sfx}.jsonl (resumable) and AF_RESULTS{sfx}.md; checkpoints are chosen by ckpt_ok.
    BLUR == "full" (linear domain): the error is applied to the full 128 x 128 chip, then cropped."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out = os.path.join(OUT, f"results_af{sfx()}.jsonl")
    done = {r["run"] for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    cks = find_checkpoints()
    names = {m.replace("/", "_"): m for m in ALL_MODELS}
    todo = sorted(r for r in cks if r not in done and r.split("__")[0] in names)
    print(f"afeval: {len(cks)} checkpoints, {len(todo)} to evaluate", flush=True)
    if todo:
        _, _, Xte, yte = load()
        xc = crop(Xte)
        g = torch.Generator().manual_seed(EVAL_SEED)
        tests = {}
        blur_full = DOMAIN == "linear" and BLUR == "full"
        for kind, st in AF_TESTS:
            for ax in (0, 1):
                if blur_full:   # blur the whole chip, then crop: not circular within the network's window
                    tests[f"{kind}{st / math.pi:g}pi_ax{ax}"] = crop(phase_error(Xte, random_phase_error(len(Xte), FULL, kind, st, g), ax))
                else:
                    tests[f"{kind}{st / math.pi:g}pi_ax{ax}"] = phase_error(xc, random_phase_error(len(xc), CROP, kind, st, g), ax)
        for rid in todo:
            mname, f_, s_, st_ = rid.split("__")
            model_name = names[mname]
            model = make_model(model_name).to(DEV)
            model.load_state_dict(torch.load(cks[rid], map_location=DEV, weights_only=True))
            p0 = predict(model, xc)[0]
            r = {"run": rid, "model": model_name, "frac": float(f_[1:]), "seed": int(s_[1:]),
                 "acc": (p0 == yte).float().mean().item()}
            for k, x in tests.items():
                p = predict(model, x)[0]
                r[k + "_acc"], r[k + "_cons"] = (p == yte).float().mean().item(), (p == p0).float().mean().item()
            open(out, "a").write(json.dumps(r) + "\n")
            print(f"  {rid}: clean {100 * r['acc']:.1f} | quad8pi ax0/ax1 {100 * r['quad8pi_ax0_acc']:.1f}/"
                  f"{100 * r['quad8pi_ax1_acc']:.1f} | rw1pi ax0/ax1 {100 * r['rw1pi_ax0_acc']:.1f}/{100 * r['rw1pi_ax1_acc']:.1f}", flush=True)
    summarize_af()


def summarize_af():
    p = os.path.join(OUT, f"results_af{sfx()}.jsonl")
    if not os.path.exists(p):
        return
    rows = [json.loads(l) for l in open(p)]
    from collections import defaultdict
    from statistics import mean, stdev
    ms = lambda v: f"{100 * v[0]:.1f}" if len(v) == 1 else f"{100 * mean(v):.1f} ± {100 * stdev(v):.1f}"
    g = defaultdict(list)
    for r in rows:
        g[(r["frac"], r["model"])].append(r)
    tests = [f"{k}{st / math.pi:g}pi" for k, st in AF_TESTS]
    L = ["# MSTAR under platform-motion phase errors (SAR defocus)" +
         ({"_linf": " — linear domain, blur on the full chip", "_lin": " — linear domain, blur on the crop"}.get(sfx(), "")), "",
         ("Linear-domain pipeline, blur on the full chip: the phase error is applied to the linear 128×128 chip and "
          "the centre 96×96 is cropped afterwards (energy leaks across the window edge, as for a real defocused "
          "scene); blur augmentation, PGA and the canonicaliser act on the linear signal; the amplitude compression "
          "log(1+|z|) is applied inside the network afterwards."
          if DOMAIN == "linear" and BLUR == "full" else
          "Linear-domain pipeline, blur on the 96×96 crop (superseded by AF_RESULTS_linf.md): the FFT phase error is "
          "circular over exactly the network's window, which is the operator the canonicaliser inverts, so its flat "
          "rows hold by construction."
          if DOMAIN == "linear" else
          "Original pipeline: the phase error is applied AFTER the amplitude compression log(1+|z|/s) "
          "(not physical; see AF_RESULTS_lin.md for the corrected version)."), "",
         "Accuracy (%) on the 15° test set, mean ± std over seeds, when every test chip gets an azimuth phase error "
         "along image axis 0 or 1. quadXpi: quadratic error with band-edge phase X·π (defocus); sine1pi: sinusoidal "
         "error, amplitude π, 1–4 cycles (vibration); rwXpi: smoothed random walk with RMS X·π (irregular motion). "
         "One fixed set of errors for all models; strict float32.", ""]
    for frac in FRACS:
        if not any(f == frac for f, _ in g):
            continue
        for ax in (0, 1):
            cols = ["clean"] + tests
            L += [f"## {int(100 * frac)} % training data, error along axis {ax}", "",
                  "| model | seeds | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
            for m in ALL_MODELS:
                rr = g.get((frac, m))
                if rr:
                    vals = [ms([r["acc"] for r in rr])] + [ms([r[f"{t}_ax{ax}_acc"] for r in rr]) for t in tests]
                    L.append(f"| {m} | {len(rr)} | " + " | ".join(vals) + " |")
            L.append("")
    open(os.path.join(OUT, f"AF_RESULTS{sfx()}.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


def summarize():
    # v2 rows (results_v2.jsonl from `reeval`, or grid rows evaluated with _evaluate_v2) take precedence;
    # with no v2 rows at all, fall back to the v1 table.
    p, p2 = os.path.join(OUT, "results.jsonl"), os.path.join(OUT, "results_v2.jsonl")
    rows1 = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    v2 = {run_id(r["model"], r["frac"], r["seed"], r["steps"]): r
          for r in ([json.loads(l) for l in open(p2)] if os.path.exists(p2) else []) + [r for r in rows1 if r.get("eval") == "v2"]}
    if not v2:
        return summarize_v1(rows1)
    rows = list(v2.values())
    from collections import defaultdict
    from statistics import mean, stdev
    ms = lambda v: "–" if not v else (f"{100 * v[0]:.1f}" if len(v) == 1 else f"{100 * mean(v):.1f} ± {100 * stdev(v):.1f}")
    L = ["# MSTAR results (real SAR, 10-class target recognition)", "",
         "Train 17°, test 15° (SOC), 3,203 test chips. Mean ± std over 3 training seeds. Evaluation v2: the same "
         "fixed nuisances for every model; strict float32. 'cons' = share of test chips whose predicted class is "
         "unchanged by the nuisance; 'acc' = accuracy under it. Doppler: linear phase ramp of k frequency bins "
         "along image axis 0 or 1. 'ties' = chips whose top-2 logits differ by < 0.1 % (argmax is then decided by "
         "float rounding).", ""]
    g = defaultdict(list)
    for r in rows:
        g[(r["frac"], r["model"])].append(r)
    cols = [("acc", "acc"), ("phase cons", "phase_cons"), ("sel. flips", "sel_flip"),
            ("crop ±2 cons", "crop2_cons"), ("crop ±8 acc", "crop8_acc"), ("crop ±8 cons", "crop8_cons"),
            ("circ cons", "circ_cons"), ("Dopp 1 ax0 cons", "dopp1_ax0_cons"), ("Dopp 1 ax1 cons", "dopp1_ax1_cons"),
            ("Dopp 4 ax0 acc", "dopp4_ax0_acc"), ("Dopp 4 ax1 acc", "dopp4_ax1_acc"), ("ties", "tie_frac")]
    for frac in FRACS:
        L += [f"## {int(100 * frac)} % of the training chips", "",
              "| model | seeds | " + " | ".join(c for c, _ in cols) + " |", "|---" * (len(cols) + 2) + "|"]
        for m in ALL_MODELS:
            rr = g.get((frac, m))
            if rr:
                L.append(f"| {m} | {len(rr)} | " + " | ".join(ms([r[k] for r in rr]) for _, k in cols) + " |")
        L.append("")
    out = os.path.join(OUT, "MSTAR_RESULTS.md")
    open(out, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


def summarize_v1(rows):
    """First-grid table (evaluation v1; Doppler axis confounded with the seed). Kept for the record."""
    from collections import defaultdict
    from statistics import mean, stdev
    ms = lambda v: "–" if not v else (f"{100 * v[0]:.1f}" if len(v) == 1 else f"{100 * mean(v):.1f} ± {100 * stdev(v):.1f}")
    L = ["# MSTAR results (real SAR, 10-class target recognition)", "",
         "Train 17°, test 15° (SOC). Mean ± std over seeds. 'cons' = share of test chips whose predicted class "
         "is unchanged by the nuisance; 'acc' = accuracy under it.", ""]
    g = defaultdict(list)
    for r in rows:
        g[(r["frac"], r["model"])].append(r)
    cols = [("acc", "acc"), ("phase acc", "phase_acc"), ("phase cons", "phase_cons"), ("sel. flips", "sel_flip"),
            ("crop ±2 cons", "crop2_cons"), ("crop ±4 cons", "crop4_cons"), ("crop ±8 acc", "crop8_acc"),
            ("crop ±8 cons", "crop8_cons"), ("circ cons", "circ_cons"), ("Doppler 1 bin cons", "dopp1_cons"),
            ("Doppler 4 bins acc", "dopp4_acc")]
    for frac in FRACS:
        L += [f"## {int(100 * frac)} % of the training chips", "",
              "| model | seeds | " + " | ".join(c for c, _ in cols) + " |", "|---" * (len(cols) + 2) + "|"]
        for m in ALL_MODELS:
            rr = g.get((frac, m))
            if rr:
                L.append(f"| {m} | {len(rr)} | " + " | ".join(ms([r[k] for r in rr]) for _, k in cols) + " |")
        L.append("")
    out = os.path.join(OUT, "MSTAR_RESULTS_v1.md")
    open(out, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["log", "linear"], default=None, help="see DOMAIN (default: env MSTAR_DOMAIN or log)")
    ap.add_argument("--blur", choices=["full", "crop"], default=None, help="see BLUR (default: env MSTAR_BLUR or full)")
    ap.add_argument("cmd", choices=["prepare", "grid", "reeval", "summarize", "afeval", "summarize-af"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--grid", default="base", choices=sorted(GRIDS))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-hours", type=float, default=1e9, help="stop starting new runs after this")
    a = ap.parse_args()
    global DOMAIN, BLUR
    if a.domain:
        DOMAIN = a.domain
    if a.blur:
        BLUR = a.blur
    print(f"domain: {DOMAIN}" + (f", blur on the {BLUR} chip, outputs *{sfx()}" if DOMAIN == "linear" else ""), flush=True)
    os.makedirs(OUT, exist_ok=True)
    {"prepare": prepare, "grid": lambda: grid(a), "reeval": reeval, "summarize": summarize,
     "afeval": afeval, "summarize-af": summarize_af}[a.cmd]()


if __name__ == "__main__":
    main()
