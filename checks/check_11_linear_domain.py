"""Check 11: the linear-domain MSTAR pipeline (mstar.py --domain linear), 2026-11-29.

L1  equivalence: for models without an autofocus component, "linear" (data z/s, compression inside the
    network) is the same function as "log" (data log(1+|z|/s) e^{j arg z}) on clean, phase-rotated and
    Doppler-modulated chips -> saved weights can be reused. Max |logit difference| over saved weights.
L2  the two orders differ under a motion phase error: relative difference between
    compress(defocus(z)) (physical) and defocus(compress(z)) (original pipeline), and the image entropy.
L3  exactness of +afcanon in the linear domain: logits of a random-init Inv-Coh+afcanon on clean vs
    defocused linear chips (any phase error, both axes).
Needs the MSTAR cache (mstar.py prepare) and the saved weights (git lfs pull). CPU is fine.
"""
import glob
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments", "mstar"))
import mstar  # noqa: E402

torch.manual_seed(0)
dev = mstar.DEV
N = 128


def logits(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + 64].to(dev)).double().cpu() for i in range(0, len(x), 64)])


def comp(x):
    return torch.polar(torch.log1p(x.abs()), x.angle())


def entropy(x):
    p = x.abs().pow(2).flatten(1)
    p = p / p.sum(1, keepdim=True)
    return -(p * p.clamp_min(1e-30).log()).sum(1).mean().item()


mstar.DOMAIN = "log"
_, _, Xlog, _ = mstar.load()
xlog = mstar.crop(Xlog[:N]).clone()
del Xlog
mstar.DOMAIN = "linear"
_, _, Xlin, _ = mstar.load()
xlin = mstar.crop(Xlin[:N]).clone()
del Xlin
print(f"data: max |compress(linear) - log| = {(comp(xlin) - xlog).abs().max().item():.2e}")

# ---- L1
weights = sorted(glob.glob(os.path.join(mstar.HERE, "weights", "*__s0__*", "final.pt")))
g = torch.Generator().manual_seed(1)
phi = torch.rand(N, 1, 1, 1, generator=g) * 2 * math.pi
worst = 0.0
for f in weights:
    rid = os.path.basename(os.path.dirname(f))
    name = {m.replace("/", "_"): m for m in mstar.ALL_MODELS}[rid.split("__")[0]]
    sd = torch.load(f, map_location=dev, weights_only=True)
    res = {}
    for dom in ("log", "linear"):
        mstar.DOMAIN = dom
        m = mstar.make_model(name).to(dev)
        m.load_state_dict(sd)
        x = xlog if dom == "log" else xlin
        res[dom] = [logits(m, x), logits(m, mstar.rotate(x, phi)), logits(m, mstar.modulate(x, 2, 0))]
    d = max((a - b).abs().max().item() / (a.abs().max().item() + 1e-12) for a, b in zip(res["log"], res["linear"]))
    agree = (res["log"][0].argmax(1) == res["linear"][0].argmax(1)).float().mean().item()
    worst = max(worst, d)
    print(f"L1 {name:22s} rel. max |dlogit| {d:.1e}  argmax agreement {100 * agree:.1f} %")
print(f"L1 worst relative logit difference: {worst:.1e} (float32 rounding; Inv-Herm is ill-conditioned in float32, see the G-Norm check)")

# ---- L2
for kind, st in [("quad", math.pi), ("quad", 8 * math.pi), ("rw", math.pi)]:
    ph = mstar.random_phase_error(N, mstar.CROP, kind, st, torch.Generator().manual_seed(2))
    a = comp(mstar.phase_error(xlin, ph, 0))           # physical: blur the linear signal, then compress
    b = mstar.phase_error(comp(xlin), ph, 0)            # original pipeline: compress, then blur
    rel = ((a - b).abs().pow(2).sum() / a.abs().pow(2).sum()).sqrt().item()
    print(f"L2 {kind}{st / math.pi:g}pi: ||phys - orig|| / ||phys|| = {rel:.3f}; entropy |z|^2 clean "
          f"{entropy(xlin):.3f}, blurred {entropy(mstar.phase_error(xlin, ph, 0)):.3f}; "
          f"compressed clean {entropy(comp(xlin)):.3f}, phys {entropy(a):.3f}, orig {entropy(b):.3f}")

# ---- L3
mstar.DOMAIN = "linear"
m = mstar.make_model("Inv-Coh+afcanon").to(dev)
for t in list(m.parameters()) + list(m.buffers()):
    t.data = t.data.to(torch.complex128 if t.is_complex() else torch.float64) if t.is_floating_point() or t.is_complex() else t.data
m.eval()
x64 = xlin.to(torch.complex128)
with torch.no_grad():
    l0 = m(x64.to(dev)).cpu()
    for kind, st in [("quad", 8 * math.pi), ("sine", math.pi), ("rw", math.pi)]:
        g2 = torch.Generator().manual_seed(3)
        x = x64
        for ax in (0, 1):
            x = mstar.phase_error(x, mstar.random_phase_error(N, mstar.CROP, kind, st, g2).double(), ax)
        x = mstar.rotate(x, torch.rand(N, 1, 1, 1, generator=g2).double() * 2 * math.pi)
        l1 = m(x.to(dev)).cpu()
        print(f"L3 Inv-Coh+afcanon (float64) {kind}{st / math.pi:g}pi both axes + global phase: "
              f"max |dlogit| = {(l1 - l0).abs().max().item():.1e}")
