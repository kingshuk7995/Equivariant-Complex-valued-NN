"""Check 10: the autofocus canonicaliser (train/models.py:AutofocusCanon) and the PGA baseline.

A1  canon(P_phi z) = e^{j phi(0)} canon(z) for ARBITRARY azimuth phase errors phi (independent random
    phase per frequency), on axis 0, axis 1, and both axes at once (float64).
A2  the same with an added global phase: the output only changes by a global phase.
A3  whole models (Real-Amp / Inv-Coh / Fuse-AmpCoh + afcanon, random weights, float64): logits unchanged
    under a random phase error on both axes plus a global phase.
A4  image restoration on a synthetic scene (point scatterers + clutter) defocused by a quadratic error
    (band-edge phase 8 pi): image entropy of |z|^2 (lower = sharper) for clean / defocused / PGA / canon.
A5  canonicaliser on a single range line (R = 1): output is the same for every scene with the same
    azimuth power spectrum, i.e. the method relies on many range lines sharing one phase error.

Runs on CPU in a few seconds:  CUDA_VISIBLE_DEVICES="" uv run python checks/check_10_autofocus_canon.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from models import AutofocusCanon, PGAFocus, build_classifier  # noqa: E402

torch.manual_seed(0)
D = torch.complex128


def perr(x, phi, axis):
    dim = -2 if axis == 0 else -1
    X = torch.fft.fftshift(torch.fft.fft(x, dim=dim), dim=dim)
    h = torch.polar(torch.ones_like(phi), phi)
    h = h[:, None, :, None] if axis == 0 else h[:, None, None, :]
    return torch.fft.ifft(torch.fft.ifftshift(X * h, dim=dim), dim=dim)


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def entropy(z):
    p = z.abs() ** 2
    p = p / p.sum((-2, -1), keepdim=True)
    return -(p * torch.log(p + 1e-30)).sum((-2, -1)).mean().item()


B, N = 4, 96
x = torch.randn(B, 1, N, N, dtype=D)

# A1, A2
for axis in (0, 1, "both"):
    y = x.clone()
    phis = {}
    for ax in ((0, 1) if axis == "both" else (axis,)):
        phis[ax] = torch.rand(B, N, dtype=torch.float64) * 2 * math.pi       # arbitrary error per frequency
        y = perr(y, phis[ax], ax)
    c0, c1 = AutofocusCanon.canon(x, axis), AutofocusCanon.canon(y, axis)
    # the leftover is a global phase per sample: e^{j phi(0)} for each axis -> compare after aligning it
    g = (c1 * c0.conj()).sum((1, 2, 3))
    g = g / g.abs()
    print(f"A1 axis={axis!s:5s}: canon(P_phi z) = e^(j c) canon(z), max rel. error {rel(c1, g[:, None, None, None] * c0):.1e}")
    yg = y * complex(math.cos(1.1), math.sin(1.1))
    c2 = AutofocusCanon.canon(yg, axis)
    g2 = (c2 * c0.conj()).sum((1, 2, 3))
    g2 = g2 / g2.abs()
    print(f"A2 axis={axis!s:5s}: plus a global phase, max rel. error {rel(c2, g2[:, None, None, None] * c0):.1e}")

# A3
for name in ["Real-Amp+afcanon", "Inv-Coh+afcanon", "Fuse-AmpCoh+afcanon"]:
    m = build_classifier(name, 10).eval()
    for t in list(m.parameters()) + list(m.buffers()):
        t.data = t.data.to(D) if t.is_complex() else (t.data.double() if t.is_floating_point() else t.data)
    y = perr(perr(x, torch.rand(B, N, dtype=torch.float64) * 2 * math.pi, 0),
             torch.rand(B, N, dtype=torch.float64) * 2 * math.pi, 1) * complex(math.cos(0.7), math.sin(0.7))
    with torch.no_grad():
        print(f"A3 {name:20s}: max rel. logit change under phase error (both axes) + global phase {rel(m(y), m(x)):.1e}")

# A4: synthetic scene, quadratic defocus along axis 0
scene = 0.05 * torch.randn(B, 1, N, N, dtype=D)
for b in range(B):
    for _ in range(12):
        i, j = torch.randint(10, N - 10, (2,))
        scene[b, 0, i, j] += 5 * torch.exp(1j * torch.rand(1, dtype=torch.float64) * 2 * math.pi)[0]
u = (torch.arange(N, dtype=torch.float64) - N // 2) / (N / 2)
blur = perr(scene, (8 * math.pi * u ** 2).expand(B, N), 0)
pga = PGAFocus.pga1(blur, -2)
can = AutofocusCanon.canon1(blur, -2)
print(f"A4 entropy of |z|^2 (lower = sharper): clean {entropy(scene):.3f} | defocused {entropy(blur):.3f} | "
      f"PGA {entropy(pga):.3f} | canon {entropy(can):.3f}")

# A5: one range line -> canon keeps only the azimuth power spectrum
a = torch.randn(1, 1, 1, N, dtype=D)
b_ = torch.fft.ifft(torch.fft.fft(a) * torch.polar(torch.ones(N, dtype=torch.float64), torch.rand(N, dtype=torch.float64) * 6.28))
ca, cb = AutofocusCanon.canon(a, 1), AutofocusCanon.canon(b_, 1)
gg = (cb * ca.conj()).sum()
print(f"A5 single range line: two different scenes with equal power spectrum -> same canonical form up to phase, "
      f"rel. difference {rel(cb, (gg / gg.abs()) * ca):.1e} (the method needs many range lines)")
