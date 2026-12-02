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
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

def logits(model, x, bs=256):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + bs].to(dev)).double().cpu() for i in range(0, len(x), bs)])

def comp(x):
    return torch.polar(torch.log1p(x.abs()), x.angle())

def entropy(x):
    p = x.abs().pow(2).flatten(1)
    p = p / p.sum(1, keepdim=True)
    return -(p * p.clamp_min(1e-30).log()).sum(1).mean().item()

mstar.DOMAIN = "log"
_, _, Xlog, _ = mstar.load()
xlog = mstar.crop(Xlog).clone()
del Xlog
mstar.DOMAIN = "linear"
_, _, Xlin_full, yte = mstar.load()
xlin = mstar.crop(Xlin_full).clone()
N = len(xlin)
print(f"test chips: {N}; data: max |compress(linear) - log| = {(comp(xlin) - xlog).abs().max().item():.2e}")

# we compare log-domain vs linear-domain checkpoints on the same chips
names = {m.replace("/", "_"): m for m in mstar.ALL_MODELS}
weights = sorted(glob.glob(os.path.join(mstar.HERE, "weights", "*", "final.pt")))
g = torch.Generator().manual_seed(1)
phi = torch.rand(N, 1, 1, 1, generator=g) * 2 * math.pi
conds = ["clean", "phase", "dopp2_ax0", "dopp2_ax1"]
worst, worst_agree = 0.0, 1.0
for f in weights:
    rid = os.path.basename(os.path.dirname(f))
    name = names[rid.split("__")[0]]
    sd = torch.load(f, map_location=dev, weights_only=True)
    res = {}
    for dom in ("log", "linear"):
        mstar.DOMAIN = dom
        m = mstar.make_model(name).to(dev)
        m.load_state_dict(sd)
        x = xlog if dom == "log" else xlin
        res[dom] = [logits(m, x), logits(m, mstar.rotate(x, phi)), logits(m, mstar.modulate(x, 2, 0)),
                    logits(m, mstar.modulate(x, 2, 1))]
    d = max((a - b).abs().max().item() / (a.abs().max().item() + 1e-12) for a, b in zip(res["log"], res["linear"]))
    agree = [(a.argmax(1) == b.argmax(1)).double().mean().item() for a, b in zip(res["log"], res["linear"])]
    worst, worst_agree = max(worst, d), min(worst_agree, min(agree))
    print(f"L1 {rid:40s} rel. max |dlogit| {d:.1e} | argmax agreement " +
          " ".join(f"{c} {100 * a:.2f} %" for c, a in zip(conds, agree)))
print(f"L1 summary over {len(weights)} weights: worst relative logit difference {worst:.1e}, "
      f"lowest argmax agreement {100 * worst_agree:.2f} % (differences = float32 rounding; "
      f"ill-conditioned models such as G-Norm/H0 and Inv-Herm are the most sensitive)")

# we measure the discrepancy between physical blur-before-compression and blur-after-compression
for kind, st in [("quad", math.pi), ("quad", 8 * math.pi), ("rw", math.pi)]:
    ph = mstar.random_phase_error(N, mstar.CROP, kind, st, torch.Generator().manual_seed(2))
    a = comp(mstar.phase_error(xlin, ph, 0))
    b = mstar.phase_error(comp(xlin), ph, 0)
    rel = ((a - b).abs().pow(2).sum() / a.abs().pow(2).sum()).sqrt().item()
    print(f"L2 {kind}{st / math.pi:g}pi: ||phys - orig|| / ||phys|| = {rel:.3f}; entropy |z|^2 clean "
          f"{entropy(xlin):.3f}, blurred {entropy(mstar.phase_error(xlin, ph, 0)):.3f}; "
          f"compressed clean {entropy(comp(xlin)):.3f}, phys {entropy(a):.3f}, orig {entropy(b):.3f}")

# we compare crop-level circular blur against full-chip blur followed by cropping
mstar.DOMAIN = "linear"
m = mstar.make_model("Inv-Coh+afcanon").to(dev)
for t in list(m.parameters()) + list(m.buffers()):
    t.data = t.data.to(torch.complex128 if t.is_complex() else torch.float64) if t.is_floating_point() or t.is_complex() else t.data
m.eval()
n3 = 128
full64 = Xlin_full[:n3].to(torch.complex128)
x64 = mstar.crop(full64)
with torch.no_grad():
    l0 = m(x64.to(dev)).cpu()
    scale = l0.abs().max().item()
    for kind, st in [("quad", 8 * math.pi), ("sine", math.pi), ("rw", math.pi)]:
        for where in ("crop", "full"):
            g2 = torch.Generator().manual_seed(3)
            x = x64 if where == "crop" else full64
            n_err = mstar.CROP if where == "crop" else mstar.FULL
            for ax in (0, 1):
                x = mstar.phase_error(x, mstar.random_phase_error(n3, n_err, kind, st, g2).double(), ax)
            if where == "full":
                x = mstar.crop(x)
            x = mstar.rotate(x, torch.rand(n3, 1, 1, 1, generator=g2).double() * 2 * math.pi)
            l1 = m(x.to(dev)).cpu()
            tag = "L3 blur on the crop (circular)  " if where == "crop" else "L4 blur on the full chip, crop after"
            print(f"{tag}: Inv-Coh+afcanon (random init, float64) {kind}{st / math.pi:g}pi both axes + global phase: "
                  f"max |dlogit| = {(l1 - l0).abs().max().item():.1e} (logit scale {scale:.1e})")

# we evaluate trained Real-Amp+afcanon under crop vs full-chip defocus
ck = sorted(glob.glob(os.path.join(mstar.HERE, "weights", "ckpt_lin", "Real-Amp+afcanon__f1.0__s0__*", "final.pt")))
if ck:
    m = mstar.make_model("Real-Amp+afcanon").to(dev)
    m.load_state_dict(torch.load(ck[0], map_location=dev, weights_only=True))
    p0 = logits(m, xlin).argmax(1)
    g5 = torch.Generator().manual_seed(5)
    ph_c = mstar.random_phase_error(N, mstar.CROP, "quad", 8 * math.pi, g5)
    ph_f = mstar.random_phase_error(N, mstar.FULL, "quad", 8 * math.pi, torch.Generator().manual_seed(5))
    p_c = logits(m, mstar.phase_error(xlin, ph_c, 0)).argmax(1)
    p_f = logits(m, mstar.crop(mstar.phase_error(Xlin_full, ph_f, 0))).argmax(1)
    print(f"L5 Real-Amp+afcanon (trained, seed 0), quad 8pi axis 0: predictions unchanged by the blur "
          f"{100 * (p_c == p0).double().mean():.2f} % (blur on the crop) vs {100 * (p_f == p0).double().mean():.2f} % "
          f"(blur on the full chip); accuracy clean {100 * (p0 == yte).double().mean():.2f} %, "
          f"crop-blur {100 * (p_c == yte).double().mean():.2f} %, full-chip blur {100 * (p_f == yte).double().mean():.2f} %")
else:
    print("L5 skipped: weights/ckpt_lin/Real-Amp+afcanon__f1.0__s0__* not found (git lfs pull)")
