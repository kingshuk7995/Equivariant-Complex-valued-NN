"""Is G-Norm/H0's sub-100 % phase consistency on MSTAR a structural break or float rounding?

Re-runs the v2 global-phase test on the saved G-Norm/H0 (and Inv-Herm, as a control) weights in
strict float32 and in float64/complex128 on the same chips and phases. If the backbone is exactly
equivariant, float64 must bring the logit deviation down to ~1e-12 and the consistency to 100 %.
Usage: MSTAR_OUT=experiments/mstar/results uv run python experiments/mstar/checks/gnorm_f64.py [G-Norm_H0] [Inv-Herm]
"""
import glob, math, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mstar as M

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
_, _, Xte, yte = M.load()
xc = M.crop(Xte)
g = torch.Generator().manual_seed(M.EVAL_SEED)
phi = torch.rand(len(xc), 1, 1, 1, generator=g) * 2 * math.pi


def to(model, f64):
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_complex():
            t.data = t.data.to(torch.complex128 if f64 else torch.complex64)
        elif t.is_floating_point():
            t.data = t.data.to(torch.float64 if f64 else torch.float32)
    return model


@torch.no_grad()
def logits(model, x, f64):
    out = []
    for i in range(0, len(x), 256):
        xx = x[i:i + 256].to(M.DEV).to(torch.complex128 if f64 else torch.complex64)
        o = model(xx)                     # one forward pass (the first version called the model up to 3x)
        out.append((o[0] if isinstance(o, tuple) else o).double().cpu())
    return torch.cat(out)


for name in (sys.argv[1:] or ["G-Norm_H0", "Inv-Herm"]):   # optional: model names to run
    for f in sorted(glob.glob(os.path.join(M.HERE, "kaggle_out", "*", "results", "ckpt", f"{name}__f1.0__s*", "final.pt"))):
        rid = os.path.basename(os.path.dirname(f))
        for f64 in (False, True):
            model = M.build_classifier(name.replace("_", "/"), len(M.CLASSES)).to(M.DEV)
            model.load_state_dict(torch.load(f, map_location=M.DEV, weights_only=True))
            model = to(model.eval(), f64)
            l0, l1 = logits(model, xc, f64), logits(model, M.rotate(xc, phi), f64)
            dev = ((l1 - l0).abs().amax(1) / l0.abs().amax(1).clamp_min(1e-300)).max().item()
            cons = (l1.argmax(1) == l0.argmax(1)).double().mean().item()
            acc = (l0.argmax(1) == yte).double().mean().item()
            print(f"{rid:28s} {'f64' if f64 else 'f32'}  acc {100*acc:6.2f}  phase cons {100*cons:7.3f}  max rel logit dev {dev:.2e}", flush=True)
