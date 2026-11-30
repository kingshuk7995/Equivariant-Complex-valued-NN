"""Builds notebook/sar_cvnn_project.ipynb (the self-contained project notebook for Kaggle).

The notebook is the presentation: markdown explanations and the code that runs each step live together.
This script only assembles the cells (python notebook/build_notebook.py); edit the cells here and rebuild.
"""
import os

import nbformat as nbf

CELLS = []


def md(s):
    CELLS.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    CELLS.append(nbf.v4.new_code_cell(s.strip("\n")))


# =====================================================================================================
md(r"""
# Exact symmetry for complex-valued neural networks on coherent SAR

**What this notebook is.** The whole project in one place: the idea, the theory with numerical checks, the
model code, the three real SAR datasets, the experiments, and the results with their interpretation.
It runs top to bottom on Kaggle (GPU T4 ×2, about 7–9 h). Saved weights from the project repository are
reused wherever a model does not need retraining, so the long experiments fit in one session.

**The question.** A synthetic aperture radar (SAR) image is complex-valued: every pixel has an amplitude
and a phase. The phase is physically meaningful only in *relative* terms, and SAR images carry nuisances
that have nothing to do with the scene: a global phase rotation, image shifts, residual Doppler (a linear
phase ramp) and motion errors of the platform (which blur the image). We ask:

1. Can a complex-valued network be made **exactly** invariant to these nuisances, and what does that cost?
2. On **real** SAR data, when does using the phase actually beat using the amplitude alone?

**Main results (details and numbers below).**
* Exact invariance to global phase, circular shifts and linear Doppler is cheap and can be verified to
  ~1e-15. Fully complex networks learn badly on speckled single-look data; computing exact phase
  invariants in the first layer (*invariant-first*) fixes this.
* Amplitude alone is best for target recognition (MSTAR) and for dual-pol HH+HV land cover (S1SLC).
* On **quad-pol** data (AIRSAR San Francisco, PolSF) the polarimetric phase gives a consistent gain.
* For platform-motion blur, classical autofocus (PGA) in front of an amplitude network is the practical
  answer; the exact autofocus canonicaliser is only exact for an idealised (circular) blur.

**Inputs (Kaggle "Add data").** `scream11/mstar-complex-mat` (MSTAR), `shubhajeetdas25/s1slc-subset`
(S1SLC_CVDL subset) and `kingshukpatra/ecvnn-sar-weights` (saved weights + the AIRSAR file).
""")

md(r"""
## 0. Setup

Two rules shape the code layout:
* The long experiments run as two background **worker processes**, one per GPU (section 7). They are
  started with `fork`, so this notebook process must **not** touch CUDA before then: everything up to
  section 7 runs on the CPU.
* `QUICK = True` runs a tiny version of everything (a few steps, small subsets) to test the notebook.
""")

code(r"""
import glob, io, json, math, os, sys, time, zipfile, urllib.request
import multiprocessing as mp
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

QUICK = os.environ.get("ECVNN_QUICK", "0") == "1"      # set True for a fast test run
ON_KAGGLE = os.path.isdir("/kaggle/input")
INPUT = "/kaggle/input" if ON_KAGGLE else os.environ.get("ECVNN_INPUT", "inputs")
WORK = "/kaggle/working" if ON_KAGGLE else os.environ.get("ECVNN_WORK", "work")
OUT = os.path.join(WORK, "results")
os.makedirs(OUT, exist_ok=True)
MAX_HOURS = 0.5 if QUICK else 11.0          # workers start no new job after this (Kaggle session limit: 12 h)
T_START = time.time()

N_GPU = torch.cuda.device_count()           # NVML query: does not initialise CUDA in this process
assert not torch.cuda.is_initialized()
torch.set_num_threads(4)
print(f"QUICK={QUICK}  input={INPUT}  output={OUT}  GPUs={N_GPU}  torch {torch.__version__}")


def find(pattern):
    hits = sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True))
    return hits


def ms(v):   # mean ± std in %, as in all tables of the project
    v = [x for x in v if x is not None]
    return "–" if not v else (f"{100 * v[0]:.1f}" if len(v) == 1 else f"{100 * mean(v):.1f} ± {100 * stdev(v):.1f}")
""")

# =====================================================================================================
md(r"""
## 1. Background in five minutes

**SAR.** A radar on an aircraft or satellite sends pulses sideways and records the echoes. Combining the
echoes along the flight path synthesises a long antenna and gives a sharp image. Two image directions:
*range* (distance from the radar) and *azimuth* (along the flight path).

**Complex pixels and phase.** Each pixel is a complex number $z = |z| e^{j\theta}$. The amplitude $|z|$ is
how strongly the ground reflects. The phase $\theta$ is the travel distance modulo the wavelength (a few cm),
so the *absolute* phase of an image is arbitrary: multiplying the whole image by $e^{j\phi}$ describes the
same scene. Only *relative* phases (between channels or neighbouring pixels) carry information.

**Speckle.** A pixel sums the echoes of many small scatterers with random phases, so single-look complex
(SLC) images look grainy and the per-pixel phase looks random. Averaging neighbouring pixels ("multilook")
reduces speckle.

**Polarisation.** The radar can transmit and receive horizontally (H) or vertically (V) polarised waves:
channels HH, HV, VV. *Dual-pol* data has two channels (e.g. HH+HV), *quad-pol* (PolSAR) all of them. The
covariance matrix $C = \langle k k^H\rangle$, $k=[S_{HH}, \sqrt2 S_{HV}, S_{VV}]$, describes how a pixel
scatters. Its HH–VV phase separates *surface* scattering (phase ≈ 0) from *double bounce* off buildings
(phase ≈ π); vegetation gives *volume* scattering with strong HV. For most natural areas the HH–HV
correlation is ≈ 0 (*reflection symmetry*).

**Nuisances.** (i) global phase $z\mapsto e^{j\phi}z$; (ii) shifts of the image; (iii) residual Doppler:
a linear phase ramp $e^{j(an+bm)}$; (iv) platform-motion errors: every azimuth frequency $k$ gets an
unknown phase $e^{j\phi(k)}$, which blurs (defocuses) the image. *Autofocus* (e.g. phase gradient
autofocus, PGA) estimates and removes that phase error.
""")

# =====================================================================================================
md(r"""
## 2. Theory, in short

Let $G=\mathbb{Z}^2\times U(1)$: circular shifts times global phase rotations. These two commute.

1. **Phase-equivariant polyphase sampling.** Learnable polyphase sampling (LPS) downsamples by choosing one
   of the four 2×2 polyphase components with a learned score. If that score is invariant to shifts *and* to
   a global phase, the downsampling is exactly $G$-equivariant. This needs bias-free complex convolutions,
   a magnitude normalisation instead of complex batch norm, circular padding and a phase-invariant head.
2. **Complete phase invariants.** All polynomial $U(1)$-invariants are generated by the Hermitian products
   $z_i\overline{z_j}$; the Gram matrix $zz^H$ determines $z$ up to a global phase. For polarimetric data,
   $zz^H$ averaged over looks *is* the covariance matrix. The polarisation identity
   $a\bar b = \tfrac14\sum_{k=0}^3 j^k |a+j^k b|^2$ shows that magnitudes of complex convolutions and
   Hermitian features span the same function class.
3. **Heisenberg no-go.** A shift $T$ and a modulation $M$ satisfy $TM = e^{2\pi j/N} MT$. The only linear
   map commuting with all shifts *and* all modulations is a multiple of the identity, so no convolutional
   layer can be Doppler-equivariant. Doppler has to be removed from the input: the lag-1 autocorrelation
   $\sum_n z[n+1]\overline{z[n]}$ is multiplied by exactly $e^{ja}$ by a ramp, so demodulating by its angle
   removes any ramp (**Doppler canonicaliser**, `+dcanon`).
4. **Autofocus canonicaliser** (`+afcanon`). The same trick on the azimuth spectrum: with
   $r(k)=\sum Z(k+1)\overline{Z(k)}$ (summed over range lines) and $\hat\phi(k)=\sum_{m<k}\arg r(m)$,
   removing $\hat\phi$ cancels *any* phase error $\phi(k)$ up to a global phase, **provided the error acts
   circularly on exactly the window the network sees**. Real defocus acts on the whole scene, and the chip
   is cut out afterwards; then the cancellation is no longer exact (checked in section 4).
""")

# =====================================================================================================
md(r"""
## 3. Model code

Everything the experiments use, in one place. Complex tensors are native PyTorch `complex64`.
**Building blocks:** circular complex convolution, modReLU, complex batch norm (Trabelsi et al., *not*
phase-equivariant), magnitude norm (phase-equivariant).
""")

code(r"""
def cpad(x, p):
    if p == 0:
        return x
    pad = (p, p, p, p)
    return torch.complex(F.pad(x.real, pad, mode="circular"), F.pad(x.imag, pad, mode="circular"))


class CConv(nn.Module):
    "Complex convolution with circular padding; bias=False keeps it phase-equivariant."
    def __init__(self, cin, cout, k=3, bias=True):
        super().__init__()
        std = 1 / math.sqrt(cin * k * k)
        self.w = nn.Parameter(torch.complex(torch.randn(cout, cin, k, k), torch.randn(cout, cin, k, k)) * std / math.sqrt(2))
        self.b = nn.Parameter(torch.zeros(cout, dtype=torch.complex64)) if bias else None
        self.k = k

    def forward(self, x):
        y = F.conv2d(cpad(x, self.k // 2), self.w)
        return y if self.b is None else y + self.b[:, None, None]


class ModReLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Parameter(torch.full((c,), -0.1))

    def forward(self, z):
        m = z.abs()
        return z * (F.relu(m + self.b[:, None, None]) / (m + 1e-6))


class ComplexBN(nn.Module):
    "Trabelsi et al. complex batch norm: 2x2 whitening of [Re, Im] + complex shift (breaks U(1))."
    def __init__(self, c, momentum=0.1, eps=1e-5):
        super().__init__()
        self.g_rr = nn.Parameter(torch.full((c,), 1 / math.sqrt(2)))
        self.g_ii = nn.Parameter(torch.full((c,), 1 / math.sqrt(2)))
        self.g_ri = nn.Parameter(torch.zeros(c))
        self.beta = nn.Parameter(torch.zeros(c, dtype=torch.complex64))
        self.register_buffer("rm", torch.zeros(c, dtype=torch.complex64))
        self.register_buffer("rV", torch.tensor([[0.5, 0.0, 0.5]]).repeat(c, 1))
        self.mom, self.eps = momentum, eps

    def forward(self, x):
        if self.training:
            m = x.mean((0, 2, 3))
            xc = x - m[:, None, None]
            Vrr = (xc.real ** 2).mean((0, 2, 3)) + self.eps
            Vii = (xc.imag ** 2).mean((0, 2, 3)) + self.eps
            Vri = (xc.real * xc.imag).mean((0, 2, 3))
            with torch.no_grad():
                self.rm.lerp_(m.detach(), self.mom)
                self.rV.lerp_(torch.stack([Vrr, Vri, Vii], 1).detach(), self.mom)
        else:
            m = self.rm
            xc = x - m[:, None, None]
            Vrr, Vri, Vii = self.rV.unbind(1)
        s = torch.sqrt(Vrr * Vii - Vri ** 2)
        t = torch.sqrt(Vrr + Vii + 2 * s)
        inv = 1 / (s * t)
        Wrr, Wii, Wri = (Vii + s) * inv, (Vrr + s) * inv, -Vri * inv
        e = lambda v: v[:, None, None]
        xr = e(Wrr) * xc.real + e(Wri) * xc.imag
        xi = e(Wri) * xc.real + e(Wii) * xc.imag
        yr = e(self.g_rr) * xr + e(self.g_ri) * xi
        yi = e(self.g_ri) * xr + e(self.g_ii) * xi
        return torch.complex(yr, yi) + e(self.beta)


class MagNorm(nn.Module):
    "z / RMS(|z|) * g with a real gain: phase-equivariant normalisation."
    def __init__(self, c, momentum=0.1, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(c))
        self.register_buffer("rv", torch.ones(c))
        self.mom, self.eps = momentum, eps

    def forward(self, x):
        if self.training:
            v = (x.abs() ** 2).mean((0, 2, 3))
            with torch.no_grad():
                self.rv.lerp_(v.detach(), self.mom)
        else:
            v = self.rv
        return x / torch.sqrt(v + self.eps)[:, None, None] * self.g[:, None, None]


class Block(nn.Module):
    def __init__(self, cin, cout, equiv, n=2, k=3):
        super().__init__()
        layers = []
        for i in range(n):
            layers += [CConv(cin if i == 0 else cout, cout, k, bias=not equiv),
                       MagNorm(cout) if equiv else ComplexBN(cout), ModReLU(cout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
""")

md(r"""
**Complex → real projections.** `NormProj` (|z|), the zero-lag `Hermitian` features $(Ay)\overline{(By)}$ and
the normalised `Coherency` $\langle ab^*\rangle/\sqrt{\langle|a|^2\rangle\langle|b|^2\rangle}$ (bounded, phase-invariant).
""")

code(r"""
class NormProj(nn.Module):
    def forward(self, z):
        return z.abs()


class Hermitian(nn.Module):
    "h_d[n] = (A y)[n] conj((B y)[n+d]) for lags d (circular), then a small MLP on [Re, Im]."
    LAGS = ((0, 0), (1, 0), (0, 1))

    def __init__(self, cin, r, cout, hidden, lags=LAGS):
        super().__init__()
        self.A = CConv(cin, r, 1, bias=False)
        self.B = CConv(cin, r, 1, bias=False)
        self.lags = lags
        self.mlp = nn.Sequential(nn.Conv2d(2 * r * len(lags), hidden, 1), nn.ReLU(), nn.Conv2d(hidden, cout, 1))

    def forward(self, y):
        Ay, By = self.A(y), self.B(y)
        feats = []
        for d in self.lags:
            h = Ay * torch.conj(torch.roll(By, (-d[0], -d[1]), (2, 3)))
            feats += [h.real, h.imag]
        return self.mlp(torch.cat(feats, 1))


def box3(x):
    C = x.shape[1]
    dt = x.real.dtype if x.is_complex() else x.dtype
    k = torch.ones(C, 1, 3, 3, dtype=dt, device=x.device) / 9
    f = lambda v: F.conv2d(F.pad(v, (1, 1, 1, 1), mode="circular"), k, groups=C)
    return torch.complex(f(x.real), f(x.imag)) if x.is_complex() else f(x)


class Coherency(nn.Module):
    def __init__(self, cin, r, cout, hidden, log_power=False, eps=1e-6):
        super().__init__()
        self.A = CConv(cin, r, 1, bias=False)
        self.B = CConv(cin, r, 1, bias=False)
        self.log_power, self.eps = log_power, eps
        nf = 2 * r + (2 * r if log_power else 0)
        self.mlp = nn.Sequential(nn.Conv2d(nf, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, cout, 1))

    def forward(self, y):
        a, b = self.A(y), self.B(y)
        cab = box3(a * torch.conj(b))
        pa, pb = box3(a.abs() ** 2), box3(b.abs() ** 2)
        g = cab / torch.sqrt(pa * pb + self.eps)
        feats = [g.real, g.imag]
        if self.log_power:
            feats += [torch.log(pa + self.eps), torch.log(pb + self.eps)]
        return self.mlp(torch.cat(feats, 1))
""")

md(r"""
**Fully complex LPS classifier** (`P-Norm`: standard backbone with bias + complex BN; `G-Norm/H0`: the
$G$-equivariant backbone with a zero-lag Hermitian head). Each LPS layer scores the four polyphase
components and keeps one (Gumbel-softmax during training, argmax at test time).
""")

code(r"""
OFFSETS = ((0, 0), (0, 1), (1, 0), (1, 1))


class Selector(nn.Module):
    def __init__(self, c, kind, equiv):
        super().__init__()
        assert kind == "norm"
        self.conv = Block(c, c, equiv, n=1)
        self.kind = kind
        self.proj = NormProj()

    def forward(self, comps):
        return self.proj(self.conv(comps)).mean((1, 2, 3))


class LPSDown(nn.Module):
    def __init__(self, c, kind, equiv):
        super().__init__()
        self.sel = Selector(c, kind, equiv)

    def forward(self, x, tau):
        B = x.shape[0]
        comps = torch.stack([x[:, :, dy::2, dx::2] for dy, dx in OFFSETS])
        logits = self.sel(comps.flatten(0, 1)).view(4, B).T
        w = F.gumbel_softmax(logits, tau=tau, hard=False) if self.training else F.one_hot(logits.argmax(1), 4).float()
        y = torch.einsum("bk,kbchw->bchw", w.to(comps.real.dtype), comps.real) \
            + 1j * torch.einsum("bk,kbchw->bchw", w.to(comps.real.dtype), comps.imag)
        return y, w, logits


class Head(nn.Module):
    def __init__(self, c, ncls, kind, equiv):
        super().__init__()
        self.kind = kind
        if kind == "herm0":
            self.net = Hermitian(c, 16, ncls, 64, ((0, 0),))
        else:
            self.conv = CConv(c, ncls, 1, bias=not equiv)
            self.proj = NormProj()

    def forward(self, z):
        return self.net(z) if self.kind == "herm0" else self.proj(self.conv(z))


class LPSClassifier(nn.Module):
    def __init__(self, ncls, equiv, sel, head, c=16, cin=1, levels=3, nfeat=32, k_stem=3, pool="mean"):
        super().__init__()
        chans = [c * 2 ** min(i, 2) for i in range(levels + 1)]
        self.pool = pool
        self.stem = Block(cin, chans[0], equiv, k=k_stem)
        self.downs = nn.ModuleList(LPSDown(chans[i], sel, equiv) for i in range(levels))
        self.blocks = nn.ModuleList(Block(chans[i], chans[i + 1], equiv) for i in range(levels))
        self.feat = Head(chans[-1], nfeat, head, equiv)
        self.fc = nn.Linear(nfeat, ncls)

    def forward(self, x, tau=1.0, return_sel=False):
        y = self.stem(x)
        sel = []
        for d, b in zip(self.downs, self.blocks):
            y, w, _ = d(y, tau)
            sel.append(w.argmax(1))
            y = b(y)
        f = self.feat(y)
        out = self.fc(f.mean((2, 3)))
        return (out, tuple(sel)) if return_sel else out
""")

md(r"""
**Invariant-first classifier.** A learned complex 5×5 filter bank, then exact phase invariants (zero-lag
Hermitian or normalised coherency + log power), then an ordinary real CNN whose downsampling is a real
LPS. The stem output is exactly phase-invariant; circular convolutions, LPS and a global mean make the
logits exactly invariant to circular shifts. The same backbone with an `amp` stem (|z|) or a `reim` stem
([Re z, Im z]) gives the real-valued baselines, and `FuseStem` concatenates |z| with the invariant features.
""")

code(r"""
def _rconv(cin, cout, k=3):
    return nn.Conv2d(cin, cout, k, padding=k // 2, padding_mode="circular", bias=False)


class RBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(_rconv(cin, cout), nn.BatchNorm2d(cout), nn.ReLU(),
                                 _rconv(cout, cout), nn.BatchNorm2d(cout), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class RealLPSDown(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.sel = nn.Sequential(_rconv(c, c), nn.ReLU(), _rconv(c, 1))

    def forward(self, x, tau):
        B = x.shape[0]
        comps = torch.stack([x[:, :, dy::2, dx::2] for dy, dx in OFFSETS])
        logits = self.sel(comps.flatten(0, 1)).mean((1, 2, 3)).view(4, B).T
        w = F.gumbel_softmax(logits, tau=tau, hard=False) if self.training else F.one_hot(logits.argmax(1), 4).to(x.dtype)
        return torch.einsum("bk,kbchw->bchw", w.to(x.dtype), comps), w, logits


class InvStem(nn.Module):
    def __init__(self, kind, cin=1, r=8, cout=32):
        super().__init__()
        self.kind = kind
        if kind in ("herm", "coh"):
            self.bank = CConv(cin, r, 5, bias=False)
            self.inv = Hermitian(r, 8, cout, 64, ((0, 0),)) if kind == "herm" else Coherency(r, 8, cout, 64, log_power=True)
            self.out = cout
        else:
            self.out = cin if kind == "amp" else 2 * cin

    def forward(self, z):
        if self.kind == "amp":
            return z.abs()
        if self.kind == "reim":
            return torch.cat([z.real, z.imag], 1)
        return self.inv(self.bank(z))


class FuseStem(nn.Module):
    def __init__(self, kind, cin=1):
        super().__init__()
        self.inv = InvStem(kind, cin)
        self.out = cin + self.inv.out

    def forward(self, z):
        return torch.cat([z.abs(), self.inv(z)], 1)


class InvClassifier(nn.Module):
    def __init__(self, ncls, stem, cin=1, c=32, levels=3):
        super().__init__()
        self.stem = InvStem(stem, cin) if isinstance(stem, str) else stem
        chans = [c * 2 ** min(i, 2) for i in range(levels + 1)]
        self.bn0 = nn.BatchNorm2d(self.stem.out)
        self.b0 = RBlock(self.stem.out, chans[0])
        self.downs = nn.ModuleList(RealLPSDown(chans[i]) for i in range(levels))
        self.blocks = nn.ModuleList(RBlock(chans[i], chans[i + 1]) for i in range(levels))
        self.fc = nn.Linear(chans[-1], ncls)

    def forward(self, x, tau=1.0, return_sel=False):
        y = self.b0(self.bn0(self.stem(x)))
        sel = []
        for d, b in zip(self.downs, self.blocks):
            y, w, _ = d(y, tau)
            sel.append(w.argmax(1))
            y = b(y)
        out = self.fc(y.mean((2, 3)))
        return (out, tuple(sel)) if return_sel else out
""")

md(r"""
**Front-ends.** `DopplerCanon` removes any linear phase ramp exactly (lag-1 autocorrelation).
`AutofocusCanon` removes any azimuth phase error that acts circularly on its input. `PGAFocus` is a
simplified phase gradient autofocus (Wahl et al., 1994): per range line, centre the brightest sample,
window it, estimate the phase gradient summed over range lines, integrate, remove the linear trend;
4 iterations with a shrinking window.
""")

code(r"""
class DopplerCanon(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    @staticmethod
    def canon(x):
        rh = (x[..., 1:, :] * x[..., :-1, :].conj()).sum((1, 2, 3))
        rw = (x[..., :, 1:] * x[..., :, :-1].conj()).sum((1, 2, 3))
        n = torch.arange(x.shape[-2], device=x.device, dtype=x.real.dtype)
        m = torch.arange(x.shape[-1], device=x.device, dtype=x.real.dtype)
        ph = torch.angle(rh)[:, None, None, None] * n[:, None] + torch.angle(rw)[:, None, None, None] * m[None, :]
        return x * torch.polar(torch.ones_like(ph), -ph)

    def forward(self, x, *a, **kw):
        return self.model(self.canon(x), *a, **kw)


class AutofocusCanon(nn.Module):
    def __init__(self, model, axis="both"):
        super().__init__()
        self.model, self.axis = model, axis

    @staticmethod
    def canon1(x, dim):
        Z = torch.fft.fftshift(torch.fft.fft(x, dim=dim), dim=dim).movedim(dim, -1)
        r = (Z[..., 1:] * Z[..., :-1].conj()).sum((1, 2))
        phi = torch.cat([torch.zeros_like(r[:, :1].real), torch.cumsum(torch.angle(r), -1)], -1)
        Z = Z * torch.polar(torch.ones_like(phi), -phi)[:, None, None, :]
        return torch.fft.ifft(torch.fft.ifftshift(Z.movedim(-1, dim), dim=dim), dim=dim)

    @classmethod
    def canon(cls, x, axis="both"):
        for d in ((-2, -1) if axis == "both" else ((-2,) if int(axis) == 0 else (-1,))):
            x = cls.canon1(x, d)
        return x

    def forward(self, x, *a, **kw):
        with torch.no_grad():
            x = self.canon(x, self.axis)
        return self.model(x, *a, **kw)


class PGAFocus(nn.Module):
    def __init__(self, model, axis="both", iters=4):
        super().__init__()
        self.model, self.axis, self.iters = model, axis, iters

    @staticmethod
    def pga1(x, dim, iters=4):
        x = x.movedim(dim, -1)
        N = x.shape[-1]
        n = torch.arange(N, device=x.device)
        kc = torch.arange(N, device=x.device, dtype=x.real.dtype) - N // 2
        for it in range(iters):
            p = x.abs().sum(1, keepdim=True).argmax(-1, keepdim=True)
            g = torch.gather(x, -1, ((n + p - N // 2) % N).expand(x.shape))
            w = max(8, N // (2 ** (it + 1)))
            g = g * ((n - N // 2).abs() <= w // 2).to(x.real.dtype)
            G = torch.fft.fftshift(torch.fft.fft(g, dim=-1), dim=-1)
            r = (G[..., 1:] * G[..., :-1].conj()).sum((1, 2))
            phi = torch.cat([torch.zeros_like(r[:, :1].real), torch.cumsum(torch.angle(r), -1)], -1)
            A = torch.stack([torch.ones_like(kc), kc], -1)
            phi = phi - (A @ torch.linalg.lstsq(A, phi.T).solution).T
            X = torch.fft.fftshift(torch.fft.fft(x, dim=-1), dim=-1) * torch.polar(torch.ones_like(phi), -phi)[:, None, None, :]
            x = torch.fft.ifft(torch.fft.ifftshift(X, dim=-1), dim=-1)
        return x.movedim(-1, dim)

    def forward(self, x, *a, **kw):
        with torch.no_grad():
            for d in ((-2, -1) if self.axis == "both" else ((-2,) if int(self.axis) == 0 else (-1,))):
                x = self.pga1(x, d, self.iters)
        return self.model(x, *a, **kw)
""")

md(r"""
**Model names and the builder.** Training-only suffixes (`+phaug` random global phase, `+dopaug` random
Doppler ramps, `+defaug` random motion blur) change the data, not the network. Front-end suffixes
(`+dcanon`, `+afcanon`, `+pga`) wrap the network. The data are kept **linear** (complex amplitude scaled by
the training RMS); the amplitude compression $\log(1+|z|)e^{j\arg z}$ happens inside the network, *after*
any autofocus front-end, because motion blur physically acts on the linear signal.
""")

code(r"""
LPS_MODELS = {"P-Norm": (False, "norm", "norm"), "G-Norm/H0": (True, "norm", "herm0")}
INV_MODELS = {"Real-Amp": "amp", "Real-ReIm": "reim", "Inv-Herm": "herm", "Inv-Coh": "coh"}
FUSE_MODELS = {"Fuse-AmpCoh": "coh", "Fuse-AmpHerm": "herm"}
TRAIN_SUFFIXES = ("+phaug", "+dopaug", "+defaug")


def base_name(name):
    for s in TRAIN_SUFFIXES:
        name = name.replace(s, "")
    return name


def build_classifier(name, ncls, cin=1):
    for suf, cls in (("+afcanon", AutofocusCanon), ("+pga", PGAFocus), ("+dcanon", DopplerCanon)):
        if name.endswith(suf):
            return cls(build_classifier(name[:-len(suf)], ncls, cin))
    if name in INV_MODELS:
        return InvClassifier(ncls, INV_MODELS[name], cin=cin)
    if name in FUSE_MODELS:
        return InvClassifier(ncls, FuseStem(FUSE_MODELS[name], cin), cin=cin)
    equiv, sel, head = LPS_MODELS[name]
    return LPSClassifier(ncls, equiv, sel, head, cin=cin)


def _compress_hook(module, args, kwargs):
    x = args[0]
    return (torch.polar(torch.log1p(x.abs()), x.angle()),) + tuple(args[1:]), kwargs


def make_model(name, ncls=10, cin=1, compress=True):
    "Network for a model name; compression log(1+|z|) right after the autofocus front-ends."
    model = build_classifier(base_name(name), ncls, cin)
    if compress:
        inner = model
        while isinstance(inner, (AutofocusCanon, PGAFocus)):
            inner = inner.model
        inner.register_forward_pre_hook(_compress_hook, with_kwargs=True)
    return model


for n in ["Real-Amp", "Inv-Coh+dcanon", "G-Norm/H0", "Real-Amp+pga", "Fuse-AmpCoh+afcanon"]:
    print(f"{n:22s} {sum(p.numel() for p in make_model(n).parameters()):>9,d} parameters")
""")

# =====================================================================================================
md(r"""
## 4. Numerical checks of the theory (CPU, float64)

Each claim of section 2 is tested on random inputs. Exact statements should hold to ~1e-15.
""")

code(r"""
torch.manual_seed(0)
c128 = torch.complex128


def to64(m):
    for t in list(m.parameters()) + list(m.buffers()):
        if t.is_complex():
            t.data = t.data.to(c128)
        elif t.is_floating_point():
            t.data = t.data.double()
    return m.eval()


# (a) polarisation identity
a, b = torch.randn(1000, dtype=c128), torch.randn(1000, dtype=c128)
pol = sum((1j ** k) * (a + (1j ** k) * b).abs() ** 2 for k in range(4)) / 4
print(f"(a) polarisation identity  a*conj(b) = 1/4 sum j^k |a + j^k b|^2 : max error {(pol - a * b.conj()).abs().max():.1e}")

# (b) Heisenberg no-go: dimension of the space of N x N matrices commuting with shift and modulation
N = 8
T = torch.roll(torch.eye(N, dtype=c128), 1, 0)
M = torch.diag(torch.exp(2j * math.pi * torch.arange(N, dtype=torch.float64) / N)).to(c128)
I = torch.eye(N, dtype=c128)
A = torch.cat([torch.kron(I, T) - torch.kron(T.T.contiguous(), I), torch.kron(I, M) - torch.kron(M.T.contiguous(), I)])
print(f"(b) linear maps commuting with all shifts and modulations (N={N}): dimension "
      f"{N * N - torch.linalg.matrix_rank(A).item()} (only multiples of the identity)")

# (c) phase equivariance of the networks
x = torch.randn(4, 1, 32, 32, dtype=c128)
phi = torch.rand(4, 1, 1, 1, dtype=torch.float64) * 2 * math.pi
for n in ["G-Norm/H0", "P-Norm", "Inv-Coh", "Real-ReIm"]:
    m = to64(make_model(n, compress=False))
    for mod in m.modules():      # P-Norm: give the conv biases and the complex-BN shifts non-zero values, as after training
        if isinstance(mod, CConv) and mod.b is not None:
            mod.b.data = 0.1 * torch.randn_like(mod.b)
        if isinstance(mod, ComplexBN):
            mod.beta.data, mod.rm.data = 0.1 * torch.randn_like(mod.beta), 0.1 * torch.randn_like(mod.rm)
    with torch.no_grad():
        d = (m(x * torch.exp(1j * phi)) - m(x)).abs().max().item()
    print(f"(c) global phase rotation, {n:10s}: max |logit change| = {d:.1e}")

# (d) circular-shift invariance (LPS + global mean)
for n in ["G-Norm/H0", "Inv-Coh"]:
    m = to64(make_model(n, compress=False))
    with torch.no_grad():
        d = (m(torch.roll(x, (5, 11), (2, 3))) - m(x)).abs().max().item()
    print(f"(d) circular shift (5, 11),  {n:10s}: max |logit change| = {d:.1e}")

# (e) Doppler canonicaliser: any (fractional) linear phase ramp
nn_, mm_ = torch.arange(32, dtype=torch.float64)[:, None], torch.arange(32, dtype=torch.float64)[None]
ramp = torch.exp(1j * (0.37 * nn_ + 1.9 * mm_ + 0.5))
d = (DopplerCanon.canon(x * ramp) - DopplerCanon.canon(x) * torch.exp(1j * torch.angle(
    (DopplerCanon.canon(x * ramp) / DopplerCanon.canon(x))[..., :1, :1]))).abs().max().item()
print(f"(e) Doppler canonicaliser, fractional ramp: canonical images equal up to a global phase, error {d:.1e}")
""")

md(r"""
**The autofocus canonicaliser and where the blur is applied.** A motion error multiplies the azimuth
spectrum by $e^{j\phi(k)}$. If that is done on exactly the window the network sees, it is a *circular*
operation and the canonicaliser undoes it exactly. A real defocus acts on the whole scene; the chip is cut
out afterwards, energy leaks across its border, and the cancellation is no longer exact. The project's
first two autofocus runs used the circular (idealised) version; this notebook uses the realistic one.
""")

code(r"""
def phase_error(x, phi, axis):
    "Multiply every frequency of image axis `axis` by e^{j phi}; phi (B, N) in fftshift order."
    dim = -2 if axis == 0 else -1
    X = torch.fft.fftshift(torch.fft.fft(x, dim=dim), dim=dim)
    h = torch.polar(torch.ones_like(phi), phi)
    h = h[:, None, :, None] if axis == 0 else h[:, None, None, :]
    return torch.fft.ifft(torch.fft.ifftshift(X * h, dim=dim), dim=dim)


def random_phase_error(B, N, kind, strength, g=None, device="cpu"):
    "quad: +-strength u^2 (defocus); sine: vibration; rw: smoothed random walk with RMS strength."
    u = (torch.arange(N, dtype=torch.float32) - N // 2) / (N / 2)
    r = lambda *sh: torch.rand(*sh, generator=g)
    if kind == "quad":
        phi = strength * torch.where(r(B, 1) < 0.5, -1.0, 1.0) * u ** 2
    elif kind == "sine":
        f = torch.randint(1, 5, (B, 1), generator=g).float()
        phi = strength * torch.sin(math.pi * f * u + 2 * math.pi * r(B, 1))
    else:
        w = torch.cumsum(torch.randn(B, N, generator=g), -1)
        w = F.avg_pool1d(w[:, None], 9, 1, 4, count_include_pad=False)[:, 0]
        w = w - w.mean(-1, keepdim=True)
        phi = strength * w / w.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    return phi.to(device)


FULL, CROP = 128, 96
crop = lambda x, dy=0, dx=0: x[..., (FULL - CROP) // 2 + dy:(FULL - CROP) // 2 + dy + CROP,
                                    (FULL - CROP) // 2 + dx:(FULL - CROP) // 2 + dx + CROP]

def gap(a, b):
    "relative difference of two images after removing the best global phase"
    c = torch.angle((a.conj() * b).sum((1, 2, 3), keepdim=True))
    return ((b - a * torch.exp(1j * c)).flatten(1).norm(dim=1) / a.flatten(1).norm(dim=1)).max().item()


scene = torch.randn(8, 1, FULL, FULL, dtype=c128) * torch.rand(8, 1, FULL, FULL, dtype=torch.float64) ** 3
canon0 = AutofocusCanon.canon(crop(scene))
for kind, st in [("quad", math.pi), ("quad", 8 * math.pi), ("sine", math.pi), ("rw", math.pi)]:
    g = torch.Generator().manual_seed(1)
    on_crop = phase_error(crop(scene), random_phase_error(8, CROP, kind, st, g).double(), 0)
    on_full = crop(phase_error(scene, random_phase_error(8, FULL, kind, st, g).double(), 0))
    print(f"{kind}{st / math.pi:g}pi: canonical image vs clean canonical image (relative difference) — "
          f"blur on the crop (circular): {gap(canon0, AutofocusCanon.canon(on_crop)):.1e} | "
          f"blur on the full scene, cropped after: {gap(canon0, AutofocusCanon.canon(on_full)):.2f}")
""")

# =====================================================================================================
md(r"""
## 5. Data

### 5.1 MSTAR (target recognition, X-band, single-channel SLC)

Ten vehicle classes; train at 17° depression angle, test at 15°. The Kaggle copy contains **all serial
numbers** of BMP2 and T72 (3,671 / 3,203 chips); the usual 10-class SOC benchmark keeps one serial of each
(2,747 / 2,425), so the accuracies here are not directly comparable with SOC numbers in the literature.
Chips are centre-cropped to 128 × 128 (the network sees the centre 96 × 96) and scaled by the RMS
amplitude of the training chips.
""")

code(r"""
MSTAR_CLASSES = ["2S1", "BMP2", "BRDM_2", "BTR70", "BTR_60", "D7", "T62", "T72", "ZIL131", "ZSU_23_4"]
cache = os.path.join(WORK, "mstar_cache.npz")
if not os.path.exists(cache):
    import scipy.io
    X, y, dep = [], [], []
    for f in find("*.mat"):
        parts = f.replace("\\", "/").split("/")
        cls = next((p for p in parts if p in MSTAR_CLASSES), None)
        deg = next((p for p in parts if p.endswith("_DEG")), None)
        if cls is None or deg is None:
            continue
        mat = scipy.io.loadmat(f)
        z = mat["magnitude"].astype(np.float32) * np.exp(1j * mat["phase"].astype(np.float32))
        H, W = z.shape
        if H < FULL or W < FULL:
            continue
        r0, c0 = (H - FULL) // 2, (W - FULL) // 2
        X.append(z[r0:r0 + FULL, c0:c0 + FULL].astype(np.complex64)); y.append(MSTAR_CLASSES.index(cls)); dep.append(int(deg.split("_")[0]))
    np.savez(cache, X=np.stack(X), y=np.array(y), dep=np.array(dep))
d = np.load(cache)
tr, te = d["dep"] == 17, d["dep"] == 15
s_rms = np.sqrt(np.mean(np.abs(d["X"][tr]) ** 2))
Xall = torch.as_tensor((d["X"] / s_rms).astype(np.complex64))[:, None]
yall = torch.as_tensor(d["y"].astype(np.int64))
Xtr_m, ytr_m, Xte_m, yte_m = Xall[tr], yall[tr], Xall[te], yall[te]
del d, Xall
if QUICK:
    Xte_m, yte_m = Xte_m[::12], yte_m[::12]
print(f"MSTAR: train {len(Xtr_m)}, test {len(Xte_m)} chips")
print("chips per class (train / test):", {c: (int((ytr_m == i).sum()), int((yte_m == i).sum())) for i, c in enumerate(MSTAR_CLASSES)})

fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
z = Xte_m[0, 0]
ax[0].imshow(torch.log1p(z.abs()), cmap="gray"); ax[0].set_title(f"{MSTAR_CLASSES[yte_m[0]]}: log(1+|z|)")
ax[1].imshow(z.angle(), cmap="twilight"); ax[1].set_title("phase (looks random: speckle)")
g = torch.Generator().manual_seed(0)
zb = phase_error(Xte_m[:1], random_phase_error(1, FULL, "quad", 8 * math.pi, g), 0)[0, 0]
ax[2].imshow(torch.log1p(zb.abs()), cmap="gray"); ax[2].set_title("quadratic 8π defocus along axis 0")
ax[3].imshow(torch.log1p(crop(zb).abs()), cmap="gray"); ax[3].set_title("what the network sees (96 × 96)")
for a_ in ax: a_.axis("off")
plt.tight_layout(); plt.show()

# the autofocus canonicaliser on real chips: blur on the crop vs on the full chip (cf. section 4)
xs = Xte_m[:32].to(torch.complex128)
c0 = AutofocusCanon.canon(crop(xs))
for kind, st in [("quad", math.pi), ("quad", 8 * math.pi), ("rw", math.pi)]:
    g = torch.Generator().manual_seed(2)
    a1 = AutofocusCanon.canon(phase_error(crop(xs), random_phase_error(32, CROP, kind, st, g).double(), 0))
    a2 = AutofocusCanon.canon(crop(phase_error(xs, random_phase_error(32, FULL, kind, st, g).double(), 0)))
    print(f"real chips, {kind}{st / math.pi:g}pi: canonical image vs clean (relative difference) — blur on the crop "
          f"{gap(c0, a1):.1e} | blur on the full chip {gap(c0, a2):.2f}")
""")

md(r"""
### 5.2 S1SLC_CVDL (Sentinel-1 StripMap, dual-pol HH + HV, 7 land-cover classes, 3 cities)

A subset of at most 2,400 patches per class per city (40,647 patches of 100 × 100, stored as float16; the
largest magnitude, 32,768, is the 16-bit integer limit of the original data, so float16 loses nothing
relevant). Classes: agriculture (AG), forest (FR), high-density (HD), high-rise (HR), low-density (LD) and
industrial (IR) urban, water (WR). Note the imbalance: Chicago has only 9 water and 191 high-rise patches.
""")

code(r"""
S1_CLASSES = ["AG", "FR", "HD", "HR", "LD", "IR", "WR"]
s1_dir = os.path.dirname(find("X.npy")[0])
S1_X = np.load(os.path.join(s1_dir, "X.npy"), mmap_mode="r" if QUICK else None)   # ~3.3 GB in RAM on Kaggle
S1_y = np.load(os.path.join(s1_dir, "y.npy")).astype(np.int64)
S1_city = np.load(os.path.join(s1_dir, "city.npy")).astype(np.int64)
S1_meta = json.load(open(os.path.join(s1_dir, "meta.json")))
print(f"S1SLC: {S1_X.shape} {S1_X.dtype}; cities {S1_meta['cities']}")
for i, c in enumerate(S1_meta["cities"]):
    print(f"  {c:10s}", {k: int(((S1_city == i) & (S1_y == j)).sum()) for j, k in enumerate(S1_CLASSES)})
""")

md(r"""
### 5.3 PolSF: AIRSAR San Francisco (L-band, quad-pol, 4-look)

The 1988 NASA/JPL AIRSAR image (900 × 1024) in the compressed Stokes-matrix format (10 bytes per pixel),
decoded to the 3 × 3 covariance matrix with the formulas of GDAL's AIRSAR driver. Labels from the PolSF
project. The PolSF README lists the AIRSAR class names in an order that matches neither its colour table
nor the data; the statistics below show which name each label value must have.
""")

code(r"""
def decode_stk(raw):
    b = raw.reshape(-1, 10).astype(np.float64)
    M11 = (b[:, 1] / 254.0 + 1.5) * 2.0 ** b[:, 0]
    M12 = b[:, 2] * M11 / 127
    sq = lambda v: v * np.abs(v) * M11 / 127 ** 2
    M13, M14, M23, M24 = sq(b[:, 3]), sq(b[:, 4]), sq(b[:, 5]), sq(b[:, 6])
    M33, M34, M44 = b[:, 7] * M11 / 127, b[:, 8] * M11 / 127, b[:, 9] * M11 / 127
    M22 = M11 - M33 - M44
    C = np.zeros((len(b), 3, 3), np.complex128)
    C[:, 0, 0], C[:, 1, 1], C[:, 2, 2] = M11 + M22 + 2 * M12, 2 * (M11 - M22), M11 + M22 - 2 * M12
    C[:, 0, 1] = np.sqrt(2) * (M13 + M23) - 1j * np.sqrt(2) * (M14 + M24)
    C[:, 0, 2] = (2 * M33 + M22 - M11) - 2j * M34
    C[:, 1, 2] = np.sqrt(2) * (M13 - M23) + 1j * np.sqrt(2) * (M24 - M14)
    C[:, 1, 0], C[:, 2, 0], C[:, 2, 1] = C[:, 0, 1].conj(), C[:, 0, 2].conj(), C[:, 1, 2].conj()
    return C


def fetch_url(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=300).read()


PH, PW = 900, 1024
stks, zips = find("san_francisco900x1024.stk"), find("SAN_FRANCISCO_AIRSAR.zip")
if stks:                      # Kaggle unpacks uploaded zip files
    raw = np.fromfile(stks[0], np.int8)
else:
    zbytes = open(zips[0], "rb").read() if zips else fetch_url(
        "https://web.archive.org/web/20230331090552id_/https://ietr-lab.univ-rennes1.fr/polsarpro-bio/san-francisco/dataset/SAN_FRANCISCO_AIRSAR.zip")
    zf = zipfile.ZipFile(io.BytesIO(zbytes))
    raw = np.frombuffer(zf.read(next(n for n in zf.namelist() if n.endswith(".stk"))), np.int8)
labs = find("SF-AIRSAR-label2d.png")
from PIL import Image
POL_label = np.array(Image.open(labs[0] if labs else io.BytesIO(fetch_url(
    "https://raw.githubusercontent.com/liuxuvip/PolSF/master/SF-AIRSAR/SF-AIRSAR-label2d.png")))).astype(np.int64)
Cfull = decode_stk(raw).reshape(PH, PW, 3, 3)
POL_C = np.stack([Cfull[..., 0, 0].real, Cfull[..., 1, 1].real, Cfull[..., 2, 2].real,
                  Cfull[..., 0, 1], Cfull[..., 0, 2], Cfull[..., 1, 2]]).astype(np.complex64)
ev = np.linalg.eigvalsh(Cfull.reshape(-1, 3, 3))
print(f"decoded covariance: {PH} x {PW}; pixels with a negative eigenvalue (8-bit quantisation): "
      f"{100 * ((ev[:, 0] / ev.sum(1)) < -1e-6).mean():.2f} %")

span = POL_C[0].real + POL_C[1].real + POL_C[2].real
print("\nlabel  pixels  HV/span  cos arg(C_HHVV)   -> name")
POL_CLASSES = ["Bare soil", "Mountain", "Water", "Urban", "Vegetation"]   # label values 1..5
for k in range(1, 6):
    msk = POL_label == k
    print(f"  {k}   {msk.sum():7d}   {(POL_C[1].real / span)[msk].mean():.3f}     {np.cos(np.angle(POL_C[4]))[msk].mean():+.2f}"
          f"          {POL_CLASSES[k - 1]}")
print("water: lowest HV and HH-VV in phase (surface); urban: HH-VV phase ~ pi (double bounce); vegetation: high HV (volume)")

P = np.stack([Cfull[..., 0, 0].real + Cfull[..., 2, 2].real - 2 * Cfull[..., 0, 2].real, Cfull[..., 1, 1].real,
              Cfull[..., 0, 0].real + Cfull[..., 2, 2].real + 2 * Cfull[..., 0, 2].real], -1)
P = np.sqrt(np.clip(P, 0, None)); P = np.clip(P / np.percentile(P, 98, axis=(0, 1)), 0, 1)
cols = np.array([[0, 0, 0], [0, 255, 255], [255, 255, 0], [0, 0, 255], [255, 0, 0], [0, 255, 0]]) / 255
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(P); ax[0].set_title("Pauli RGB: |HH−VV| (double bounce), HV (volume), |HH+VV| (surface)")
ax[1].imshow(cols[POL_label]); ax[1].set_title("labels: " + ", ".join(f"{c}" for c in POL_CLASSES))
for a_ in ax: a_.axis("off")
plt.tight_layout(); plt.show()
del Cfull, ev
""")

# =====================================================================================================
md(r"""
## 6. The experiments

All runs use the same recipe as the project repository: AdamW, one-cycle learning rate 2e-3, batch 64
(PolSF 128), gradient clipping, Gumbel temperature annealed from 1 to 0.05, strict float32 evaluation.

| experiment | question | models | runs here |
|---|---|---|---|
| A. MSTAR | phase vs amplitude for target recognition; exact phase / Doppler invariance | 13 families, 100 % and 20 % of the training chips, 3 seeds | **evaluation** of the 72 saved models |
| B. MSTAR autofocus | how much does platform-motion blur hurt, and what fixes it? | the 13 + `+defaug`, `+pga`, `+afcanon` | evaluation of 96 saved models + **training** of the 12 `+defaug` models |
| C. S1SLC | dual-pol HH+HV land cover, also across cities | 5 models, random split (3 seeds) + leave one city out | **training** of 30 models |
| D. PolSF | quad-pol land cover: does the polarimetric phase help? | 4 feature sets × 2 label budgets × 5 seeds | **training** of 40 models |

The saved weights come from the private dataset `ecvnn-sar-weights`; the next cell checks that every one
loads into the model code above.
""")

code(r"""
WROOT = os.path.dirname(os.path.dirname(find("Real-Amp__f1.0__s0__st3000/final.pt")[0]))
ckpts = {}
for f in sorted(glob.glob(os.path.join(WROOT, "**", "final.pt"), recursive=True)):
    ckpts.setdefault(os.path.basename(os.path.dirname(f)), f)
ALL_MSTAR = ["Real-Amp", "Real-ReIm", "Real-ReIm+phaug", "Inv-Herm", "Inv-Coh", "P-Norm", "G-Norm/H0",
             "Fuse-AmpCoh", "Fuse-AmpHerm", "Real-ReIm+dopaug", "Inv-Coh+dopaug", "Inv-Coh+dcanon", "Fuse-AmpCoh+dcanon",
             "Real-Amp+defaug", "Real-ReIm+defaug", "Real-Amp+pga", "Real-Amp+afcanon", "Inv-Coh+afcanon", "Fuse-AmpCoh+afcanon"]
# folder name -> model name; Kaggle drops "+" from top-level dataset folder names, so match without it
_key = lambda s: s.replace("/", "_").replace("+", "")
_names = {_key(m): m for m in ALL_MSTAR}


class _NameOf(dict):
    def __missing__(self, k):
        return _names[_key(k)]


name_of = _NameOf()
bad = []
for rid, f in ckpts.items():
    try:
        make_model(name_of[rid.split("__")[0]]).load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    except Exception as e:  # noqa: BLE001
        bad.append((rid, str(e)[:80]))
print(f"{len(ckpts)} saved MSTAR weights, {len(bad)} failed to load", bad[:3])
plain = sorted(r for r in ckpts if not any(t in r for t in ("+defaug", "+pga", "+afcanon")))
front = sorted(r for r in ckpts if any(t in r for t in ("+pga", "+afcanon")))
if QUICK:
    plain, front = plain[::12], front[::8]
print(f"evaluated here: {len(plain)} plain models, {len(front)} PGA / canonicaliser models")
""")

md(r"""
### 6.1 Experiment code

**MSTAR evaluation.** Accuracy, and the share of test chips whose prediction does not change ("consistency")
under: a random global phase, a real (non-circular) shift of the crop window by 2, 4, 8 px, a circular roll,
and Doppler ramps of 1, 2, 4 frequency bins along each axis. One fixed set of nuisances for every model.
""")

code(r"""
EVAL_SEED = 1234
DEV = "cpu"          # set per worker process


def rotate(x, phi):
    return x * torch.polar(torch.ones_like(phi), phi)


def modulate(x, k, axis):
    n = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32)
    ph = 2 * math.pi * k * n / x.shape[-1]
    ph = ph[:, None] if axis == 0 else ph[None, :]
    return x * torch.polar(torch.ones_like(ph), ph)


@torch.no_grad()
def logits_of(model, x, bs=256):
    model.eval()
    out, sel = [], []
    for i in range(0, len(x), bs):
        o, s = model(x[i:i + bs].to(DEV), return_sel=True)
        out.append(o.double().cpu()); sel.append(torch.stack(s, 1).cpu())
    return torch.cat(out), torch.cat(sel)


def mstar_eval(model):
    g = torch.Generator().manual_seed(EVAL_SEED)
    xc = crop(Xte_m)
    l0, s0 = logits_of(model, xc)
    p0 = l0.argmax(1)
    acc = lambda p: (p == yte_m).float().mean().item()
    cons = lambda p: (p == p0).float().mean().item()
    r = {"acc": acc(p0)}
    lp, sp = logits_of(model, rotate(xc, torch.rand(len(xc), 1, 1, 1, generator=g) * 2 * math.pi))
    r.update(phase_acc=acc(lp.argmax(1)), phase_cons=cons(lp.argmax(1)), sel_flip=(sp != s0).any(1).float().mean().item())
    for k in (2, 4, 8):
        ang = torch.rand(len(xc), generator=g) * 2 * math.pi
        dy, dx = torch.round(k * torch.sin(ang)).long(), torch.round(k * torch.cos(ang)).long()
        p = logits_of(model, torch.stack([crop(Xte_m[i], int(dy[i]), int(dx[i])) for i in range(len(Xte_m))]))[0].argmax(1)
        r[f"crop{k}_acc"], r[f"crop{k}_cons"] = acc(p), cons(p)
    s = torch.randint(1, 16, (2,), generator=g).tolist()
    r["circ_cons"] = cons(logits_of(model, torch.roll(xc, s, (2, 3)))[0].argmax(1))
    for k in (1, 2, 4):
        for ax in (0, 1):
            p = logits_of(model, modulate(xc, k, ax))[0].argmax(1)
            r[f"dopp{k}_ax{ax}_acc"], r[f"dopp{k}_ax{ax}_cons"] = acc(p), cons(p)
    return r
""")

md(r"""
**Autofocus evaluation.** Every test chip gets a platform-motion phase error along image axis 0 or 1,
applied to the **full 128 × 128 chip**; the network then sees the centre 96 × 96. Error families:
quadratic defocus with band-edge phase π, 4π, 8π; sinusoidal vibration (amplitude π, 1–4 cycles); smoothed
random walk with RMS π/2 and π. The errors are drawn once and shared by all models.
""")

code(r"""
AF_TESTS = [("quad", math.pi), ("quad", 4 * math.pi), ("quad", 8 * math.pi), ("sine", math.pi),
            ("rw", math.pi / 2), ("rw", math.pi)]
_g = torch.Generator().manual_seed(EVAL_SEED)
AF_PHI = {(kind, st, ax): random_phase_error(len(Xte_m), FULL, kind, st, _g) for kind, st in AF_TESTS for ax in (0, 1)}
af_name = lambda kind, st, ax: f"{kind}{st / math.pi:g}pi_ax{ax}"


def mstar_af_eval(model):
    xc = crop(Xte_m)
    p0 = logits_of(model, xc)[0].argmax(1)
    r = {"acc": (p0 == yte_m).float().mean().item()}
    for (kind, st, ax), phi in AF_PHI.items():
        xb = torch.cat([crop(phase_error(Xte_m[i:i + 512].to(DEV), phi[i:i + 512].to(DEV), ax)).cpu()
                        for i in range(0, len(Xte_m), 512)])
        p = logits_of(model, xb)[0].argmax(1)
        r[af_name(kind, st, ax) + "_acc"] = (p == yte_m).float().mean().item()
        r[af_name(kind, st, ax) + "_cons"] = (p == p0).float().mean().item()
    return r
""")

md(r"""
**Training with motion blur (`+defaug`).** Each batch gets, on each image axis with probability 1/2, a random
error (quadratic up to 8π, sinusoidal up to π, random walk up to π), applied to the full chip before the
crop, plus a random global phase. These are the only MSTAR models trained in this notebook: `+pga` and
`+afcanon` see no blur during training, so their saved weights are valid as they are.
""")

code(r"""
def train_loop(model, sample_batch, steps, lr=2e-3, log_every=500, tag=""):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    model.train()
    for step in range(steps):
        xb, yb = sample_batch(step)
        loss = F.cross_entropy(model(xb, tau=max(0.05, 0.05 ** (step / steps))), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if step % log_every == 0:
            print(f"    {tag} step {step} loss {loss.item():.4f}", flush=True)
    return loss.item()


def mstar_train_defaug(name, frac, seed, steps):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, ytr = Xtr_m, ytr_m
    if frac < 1.0:
        rng = np.random.default_rng(seed)
        keep = np.concatenate([rng.permutation(np.flatnonzero(ytr.numpy() == c))[:max(1, int(round(frac * (ytr == c).sum().item())))]
                               for c in range(10)])
        Xtr, ytr = Xtr[keep], ytr[keep]
    model = make_model(name).to(DEV)
    xg, yg = Xtr.to(DEV), ytr.to(DEV)

    def batch(step):
        idx = torch.randint(0, len(xg), (64,), device=DEV)
        xb = xg[idx]
        for ax in (0, 1):
            kind = ("quad", "sine", "rw")[int(torch.randint(0, 3, (1,)))]
            top = {"quad": 8 * math.pi, "sine": math.pi, "rw": math.pi}[kind]
            phi = random_phase_error(64, FULL, kind, 1.0, device=DEV) * (torch.rand(64, 1, device=DEV) * top)
            xb = phase_error(xb, phi * (torch.rand(64, 1, device=DEV) < 0.5), ax)
        return rotate(crop(xb), torch.rand(64, 1, 1, 1, device=DEV) * 2 * math.pi), yg[idx]

    t0 = time.time()
    loss = train_loop(model, batch, steps, tag=f"{name} f{frac} s{seed}")
    return model, {"n_train": len(Xtr), "train_s": round(time.time() - t0, 1), "final_loss": loss}
""")

md(r"""
**S1SLC.** Two channels (HH, HV), 96 × 96 crops of the 100 × 100 patches, per-channel compression
$\log(1+|z|/s)e^{j\arg z}$ with $s$ the training RMS of each channel. Random stratified 70/15/15 split (the
split is fixed; the 3 seeds change the initialisation) and leave-one-city-out (train on two cities, test on
the third). 6,000 steps. Metrics: accuracy, macro-F1, urban recall, and consistency under global phase,
±2 px displacement, circular roll and 4-bin Doppler ramps.
""")

code(r"""
S1_FULL, S1_CROP, S1_MODELS = 100, 96, ["Real-Amp", "Real-ReIm", "Inv-Herm", "Fuse-AmpHerm", "Fuse-AmpHerm+dcanon"]


def s1_splits():
    rng = np.random.default_rng(0)
    trs, tes = [], []
    for c in range(7):
        idx = rng.permutation(np.flatnonzero(S1_y == c))
        n_tr, n_va = int(0.70 * len(idx)), int(0.15 * len(idx))
        trs.append(idx[:n_tr]); tes.append(idx[n_tr + n_va:])
    out = {"rand": (np.sort(np.concatenate(trs)), np.sort(np.concatenate(tes)))}
    for i in range(len(S1_meta["cities"])):
        out[f"loco-{i}"] = (np.flatnonzero(S1_city != i), np.flatnonzero(S1_city == i))
    if QUICK:
        out = {k: (a[::40], b[::40]) for k, (a, b) in out.items()}
    return out


def s1_fetch(idx, scale, dy=0, dx=0):
    o = (S1_FULL - S1_CROP) // 2
    srt = np.sort(idx)
    a = torch.from_numpy(np.asarray(S1_X[srt], dtype=np.float32))[np.argsort(np.argsort(idx))]
    a = a[..., o + dy:o + dy + S1_CROP, o + dx:o + dx + S1_CROP].to(DEV)
    z = torch.complex(a[:, :, 0], a[:, :, 1])
    return torch.log1p(z.abs() / scale.to(DEV)[None, :, None, None]) * torch.exp(1j * torch.angle(z))


@torch.no_grad()
def s1_predict(model, idx, scale, transform=None, offsets=None, bs=256):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        if offsets is None:
            z = s1_fetch(j, scale)
        else:
            z = torch.empty(len(j), 2, S1_CROP, S1_CROP, dtype=torch.complex64, device=DEV)
            off = offsets[i:i + bs]
            for dy, dx in set(map(tuple, off.tolist())):
                msk = np.flatnonzero((off[:, 0] == dy) & (off[:, 1] == dx))
                z[torch.as_tensor(msk, device=DEV)] = s1_fetch(j[msk], scale, dy, dx)
        if transform is not None:
            z = transform(z, i)
        out.append(model(z).argmax(1).cpu())
    return torch.cat(out)


def s1_run(name, split, seed, steps):
    tr_i, te_i = s1_splits()[split]
    torch.manual_seed(seed); np.random.seed(seed)
    sub = np.sort(np.random.default_rng(0).choice(tr_i, size=min(3000, len(tr_i)), replace=False))
    a = np.asarray(S1_X[sub], dtype=np.float32)
    scale = torch.tensor(np.sqrt((a[:, :, 0] ** 2 + a[:, :, 1] ** 2).mean((0, 2, 3))), dtype=torch.float32)
    model = make_model(name, ncls=7, cin=2, compress=False).to(DEV)
    rng = np.random.default_rng(seed * 100003)
    yall = torch.as_tensor(S1_y)

    def batch(step):
        idx = rng.choice(tr_i, size=64, replace=False)
        return s1_fetch(idx, scale), yall[idx].to(DEV)

    t0 = time.time()
    loss = train_loop(model, batch, steps, tag=f"S1 {name} {split} s{seed}")
    train_s = time.time() - t0
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator().manual_seed(EVAL_SEED)
    yt = torch.as_tensor(S1_y[te_i])
    p0 = s1_predict(model, te_i, scale)
    acc = lambda p: (p == yt).float().mean().item()
    cons = lambda p: (p == p0).float().mean().item()
    present = [c for c in range(7) if (yt == c).any()]
    rec = {c: ((p0 == c) & (yt == c)).sum().item() / max(1, (yt == c).sum().item()) for c in range(7)}
    prec = {c: ((p0 == c) & (yt == c)).sum().item() / max(1, (p0 == c).sum().item()) for c in range(7)}
    f1 = {c: 2 * rec[c] * prec[c] / (rec[c] + prec[c]) if rec[c] + prec[c] > 0 else 0.0 for c in range(7)}
    r = {"acc": acc(p0), "macro_f1": float(np.mean([f1[c] for c in present])),
         "urban_recall": float(np.mean([rec[c] for c in (2, 3, 4, 5) if c in present])),
         "recall": {S1_CLASSES[c]: rec[c] for c in present}}
    phi = torch.rand(len(te_i), generator=g) * 2 * math.pi
    r["phase_cons"] = cons(s1_predict(model, te_i, scale, lambda z, i: rotate(z, phi[i:i + len(z)].to(z.device)[:, None, None, None])))
    off = np.stack([np.asarray(torch.randint(-2, 3, (len(te_i),), generator=g)) for _ in range(2)], 1)
    r["disp2_cons"] = cons(s1_predict(model, te_i, scale, offsets=off))
    s = torch.randint(1, 16, (2,), generator=g).tolist()
    r["circ_cons"] = cons(s1_predict(model, te_i, scale, lambda z, i: torch.roll(z, s, (2, 3))))
    for ax in (0, 1):
        r[f"dopp4_ax{ax}_acc"] = acc(s1_predict(model, te_i, scale, lambda z, i, ax=ax: modulate(z, 4, ax)))
    r.update(n_train=int(len(tr_i)), n_test=int(len(te_i)), train_s=round(train_s, 1), final_loss=loss,
             test_city=S1_meta["cities"][int(split.split("-")[1])] if split.startswith("loco") else "all")
    return r
""")

md(r"""
**PolSF.** Per-pixel features from the covariance matrix ($\rho_{ij}=C_{ij}/\sqrt{C_{ii}C_{jj}}$):

| features | content | what it tests |
|---|---|---|
| `Pow` | log C11, log C22, log C33 | channel powers only (the "amplitude" model) |
| `Pow+Mag` | + \|ρ12\|, \|ρ13\|, \|ρ23\| | coherence magnitudes, no phase |
| `Pow+HHVV` | + Re, Im ρ13 | the HH–VV correlation with its phase |
| `Pow+Coh` | + Re, Im of ρ12, ρ13, ρ23 | the full normalised covariance (all phase-invariant information) |

Patch classification (16 × 16 patch, label of its centre pixel) with the same real LPS backbone. **Spatially
disjoint split:** 32 × 32 blocks, 30 % of them training area; a patch is used only if its whole window lies
in one area, so training and test patches never overlap. 100 or 1,000 training patches per class (fewer if
a class has fewer valid pixels), 5 seeds (split and initialisation), 2,000 steps, every valid test pixel.
""")

code(r"""
P_PATCH, P_BLOCK, P_SHARE = 16, 32, 0.3
POL_FEATS = {"Pow": 3, "Pow+Mag": 6, "Pow+HHVV": 5, "Pow+Coh": 9}


def pol_features(kind):
    p = np.maximum(POL_C[:3].real, 1e-6)
    f = [np.log(p)]
    rho = lambda c, i, j: c / np.sqrt(p[i] * p[j])
    r12, r13, r23 = rho(POL_C[3], 0, 1), rho(POL_C[4], 0, 2), rho(POL_C[5], 1, 2)
    if kind == "Pow+Mag":
        f.append(np.abs(np.stack([r12, r13, r23])))
    elif kind == "Pow+HHVV":
        f.append(np.stack([r13.real, r13.imag]))
    elif kind == "Pow+Coh":
        f.append(np.stack([r12.real, r12.imag, r13.real, r13.imag, r23.real, r23.imag]))
    return np.concatenate(f).astype(np.float32)


def pol_split(seed):
    rng = np.random.default_rng(seed)
    nb = (-(-PH // P_BLOCK), -(-PW // P_BLOCK))
    for _ in range(100):
        area = np.kron(rng.random(nb) < P_SHARE, np.ones((P_BLOCK, P_BLOCK), bool))[:PH, :PW]
        t = torch.as_tensor(area[None, None].astype(np.float32))
        pad = (P_PATCH // 2, P_PATCH // 2 - 1, P_PATCH // 2, P_PATCH // 2 - 1)
        full_tr = -F.max_pool2d(-F.pad(t, pad, value=0), P_PATCH, 1)[0, 0].numpy() > 0.5
        full_te = -F.max_pool2d(-F.pad(1 - t, pad, value=0), P_PATCH, 1)[0, 0].numpy() > 0.5
        tr_ = np.argwhere(full_tr & (POL_label > 0)); te_ = np.argwhere(full_te & (POL_label > 0))
        if all((POL_label[tuple(tr_.T)] == k).sum() >= 100 and (POL_label[tuple(te_.T)] == k).sum() >= 100 for k in range(1, 6)):
            return tr_, te_
    raise RuntimeError("no valid split")


class FeatStem(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.out = n

    def forward(self, x):
        return x


def pol_run(kind, npc, seed, steps):
    torch.manual_seed(seed)
    tr_, te_ = pol_split(seed)
    rng = np.random.default_rng(seed + 100)
    ytr_all = POL_label[tuple(tr_.T)]
    tr_ = tr_[np.concatenate([rng.permutation(np.flatnonzero(ytr_all == k))[:npc] for k in range(1, 6)])]
    per_class = {c: int(min(npc, (ytr_all == k).sum())) for k, c in enumerate(POL_CLASSES, start=1)}
    f = pol_features(kind)
    mu = f[:, tr_[:, 0], tr_[:, 1]].mean(1, keepdims=True)[..., None]
    sd = f[:, tr_[:, 0], tr_[:, 1]].std(1, keepdims=True)[..., None] + 1e-6
    feat = F.pad(torch.as_tensor((f - mu) / sd), (P_PATCH // 2,) * 4).to(DEV)
    d = torch.arange(P_PATCH, device=DEV)
    patches = lambda rc: feat[:, rc[:, 0, None, None] + d[None, :, None], rc[:, 1, None, None] + d[None, None, :]].permute(1, 0, 2, 3)
    rc_tr = torch.as_tensor(tr_, device=DEV)
    y_tr = torch.as_tensor(POL_label[tuple(tr_.T)] - 1, device=DEV)
    model = InvClassifier(5, FeatStem(POL_FEATS[kind])).to(DEV)

    def batch(step):
        idx = torch.randint(0, len(rc_tr), (128,), device=DEV)
        return patches(rc_tr[idx]), y_tr[idx]

    t0 = time.time()
    loss = train_loop(model, batch, steps, log_every=10 ** 9)
    model.eval()
    rc_te = torch.as_tensor(te_, device=DEV)
    with torch.no_grad():
        pred = torch.cat([model(patches(rc_te[i:i + 2048])).argmax(1).cpu() for i in range(0, len(rc_te), 2048)]).numpy()
    yt = POL_label[tuple(te_.T)] - 1
    cm = np.bincount(yt * 5 + pred, minlength=25).reshape(5, 5)
    oa, rec = np.trace(cm) / cm.sum(), cm.diagonal() / cm.sum(1)
    pe = (cm.sum(0) * cm.sum(1)).sum() / cm.sum() ** 2
    return {"oa": oa, "aa": rec.mean(), "kappa": (oa - pe) / (1 - pe), "recall": dict(zip(POL_CLASSES, rec.tolist())),
            "n_train": len(tr_), "n_train_per_class": per_class, "n_test": len(te_), "train_s": round(time.time() - t0, 1),
            "final_loss": loss}
""")

# =====================================================================================================
md(r"""
## 7. Running everything on both GPUs

All jobs go into one queue. Two worker processes (one per GPU) take jobs from it until it is empty; each
result is appended to a JSON-lines file in `results/`. Order: the MSTAR blur-augmented training first (its
evaluation depends on it), then PolSF, the MSTAR evaluations, and S1SLC last (the longest, and already
reported in the repository; if the session runs out of time, it is the part that stays incomplete).
Re-running this cell skips finished jobs.
""")

code(r"""
STEPS_M, STEPS_S1, STEPS_P = (30, 30, 30) if QUICK else (3000, 6000, 2000)
DEFAUG = ["Real-Amp+defaug", "Real-ReIm+defaug"]
SEEDS_M, FRACS_M = ([0], [1.0]) if QUICK else ([0, 1, 2], [1.0, 0.2])
rid_m = lambda name, frac, seed: f"{name.replace('/', '_')}__f{frac}__s{seed}__st3000"


def done_ids(kind):
    ids = set()
    for f in glob.glob(os.path.join(OUT, f"{kind}__w*.jsonl")):
        ids |= {json.loads(l)["job"] for l in open(f)}
    return ids


jobs = []
jobs += [("defaug_train", (n, fr, s)) for s in SEEDS_M for fr in FRACS_M for n in DEFAUG]
jobs += [("polsf", (k, n, s)) for s in ([0] if QUICK else range(5)) for n in (100, 1000) for k in POL_FEATS]
jobs += [("mstar_eval", (r,)) for r in plain]
jobs += [("mstar_af", (r,)) for r in plain + front]
jobs += [("mstar_af", (rid_m(n, fr, s),)) for s in SEEDS_M for fr in FRACS_M for n in DEFAUG]
s1_cfg = [(m, "rand", s) for s in ([0] if QUICK else [0, 1, 2]) for m in S1_MODELS] + \
         [(m, f"loco-{i}", 0) for i in range(len(S1_meta["cities"])) for m in S1_MODELS]
jobs += [("s1", c) for c in (s1_cfg[:2] if QUICK else s1_cfg)]
job_id = lambda kind, args: kind + ":" + "|".join(map(str, args))
todo = [j for j in jobs if job_id(*j) not in done_ids(j[0])]
print(f"{len(jobs)} jobs, {len(todo)} to run on {max(1, N_GPU)} worker(s)")


def run_job(kind, args):
    if kind == "defaug_train":
        name, frac, seed = args
        model, info = mstar_train_defaug(name, frac, seed, STEPS_M)
        path = os.path.join(OUT, "ckpt_linf", rid_m(name, frac, seed), "final.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False   # strict float32 evaluation
        return {"model": name, "frac": frac, "seed": seed, **info, **mstar_eval(model)}
    if kind in ("mstar_eval", "mstar_af"):
        rid = args[0]
        path = ckpts.get(rid) or os.path.join(OUT, "ckpt_linf", rid, "final.pt")
        t_wait = time.time()
        while not os.path.exists(path):          # a +defaug model still being trained by the other worker
            if time.time() - t_wait > 3 * 3600:
                raise RuntimeError(f"{path} never appeared")
            time.sleep(20)
        model = make_model(name_of[rid.split("__")[0]]).to(DEV)
        model.load_state_dict(torch.load(path, map_location=DEV, weights_only=True))
        r = (mstar_eval if kind == "mstar_eval" else mstar_af_eval)(model)
        return {"model": name_of[rid.split("__")[0]], "frac": float(rid.split("__")[1][1:]), "seed": int(rid.split("__")[2][1:]), **r}
    if kind == "polsf":
        k, n, s = args
        return {"model": k, "npc": n, "seed": s, **pol_run(k, n, s, STEPS_P)}
    if kind == "s1":
        m, sp, s = args
        return {"model": m, "split": sp, "seed": s, **s1_run(m, sp, s, STEPS_S1)}


def worker(wid, q):
    global DEV
    torch.set_num_threads(1)     # first: the parent's CPU thread pool does not survive fork (deadlock otherwise)
    if N_GPU:
        torch.cuda.set_device(wid % N_GPU)
        DEV = "cuda"
    while True:
        item = q.get()
        if item is None or time.time() - T_START > MAX_HOURS * 3600:
            return
        kind, args = item
        t0 = time.time()
        torch.backends.cudnn.allow_tf32 = kind in ("defaug_train", "polsf", "s1")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32
        try:
            r = run_job(kind, args)
        except Exception as e:  # noqa: BLE001  (keep the other jobs running)
            print(f"[w{wid}] FAILED {job_id(kind, args)}: {e!r}", flush=True)
            continue
        r.update(job=job_id(kind, args), seconds=round(time.time() - t0, 1), worker=wid)
        with open(os.path.join(OUT, f"{kind}__w{wid}.jsonl"), "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"[w{wid}] done {job_id(kind, args)} in {time.time() - t0:.0f} s", flush=True)
""")

code(r"""
assert not torch.cuda.is_initialized(), "CUDA must not be initialised in the notebook process before forking"
ctx = mp.get_context("fork")
q = ctx.Queue()
for j in todo:
    q.put(j)
n_workers = max(1, N_GPU)
for _ in range(n_workers):
    q.put(None)
procs = [ctx.Process(target=worker, args=(w, q)) for w in range(n_workers)]
for p in procs:
    p.start()
while any(p.is_alive() for p in procs):
    time.sleep(60 if not QUICK else 5)
    n_done = sum(len(done_ids(k)) for k in {j[0] for j in jobs})
    print(f"  {time.strftime('%H:%M:%S')}  {n_done}/{len(jobs)} jobs finished, {(time.time() - T_START) / 3600:.2f} h elapsed", flush=True)
for p in procs:
    p.join()
print("all workers finished")
""")

# =====================================================================================================
md(r"""
## 8. Results

Tables are rebuilt from the JSON-lines files, so they show whatever has finished.
""")

code(r"""
def rows(kind):
    out = []
    for f in sorted(glob.glob(os.path.join(OUT, f"{kind}__w*.jsonl"))):
        out += [json.loads(l) for l in open(f)]
    return out


def table(header, lines):
    from IPython.display import Markdown, display
    display(Markdown("\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                               ["| " + " | ".join(map(str, l)) + " |" for l in lines])))


def group(rs, *keys):
    g = defaultdict(list)
    for r in rs:
        g[tuple(r[k] for k in keys)].append(r)
    return g
""")

md(r"""
### 8.1 A. MSTAR target recognition

Accuracy (%) on the 15° test set, mean ± std over 3 seeds, and consistency under the nuisances.
""")

code(r"""
RM = rows("mstar_eval")
gm = group(RM, "frac", "model")
cols = [("acc", "acc"), ("phase cons", "phase_cons"), ("crop ±8 acc", "crop8_acc"), ("crop ±8 cons", "crop8_cons"),
        ("circ cons", "circ_cons"), ("Doppler 4 acc ax0", "dopp4_ax0_acc"), ("Doppler 4 acc ax1", "dopp4_ax1_acc")]
for frac in (1.0, 0.2):
    print(f"{int(100 * frac)} % of the training chips")
    table(["model", "seeds"] + [c for c, _ in cols],
          [[m, len(gm[(frac, m)])] + [ms([r[k] for r in gm[(frac, m)]]) for _, k in cols]
           for m in ALL_MSTAR if (frac, m) in gm])
""")

md(r"""
**Reading the MSTAR table.**
* `Real-Amp` (amplitude only) is the most accurate model; using the single-look phase does not help on
  clean chips, and fully complex networks (`P-Norm`, `G-Norm/H0`) learn badly on speckled data.
* The invariant-first models (`Inv-*`, `Fuse-*`) have 100 % phase consistency by construction, while `[Re, Im]`
  input does not, even with phase augmentation.
* A 4-bin Doppler ramp along axis 0 halves the accuracy of every phase-using model without Doppler handling;
  `+dcanon` makes the accuracy under the ramp equal the clean accuracy (exactly), `+dopaug` nearly so.
* No model is fully consistent under a *real* 8-pixel shift of the crop window: circular-shift guarantees do
  not cover new content entering the chip.
""")

md(r"""
### 8.2 B. Platform-motion blur and autofocus

Accuracy (%) when every test chip is blurred by a motion phase error along axis 0 or 1, applied to the full
chip before cropping.
""")

code(r"""
RA = rows("mstar_af") + []
ga = group(RA, "frac", "model")
tests = [af_name(k, s, 0)[:-4] for k, s in AF_TESTS]
for frac in (1.0, 0.2):
    for ax in (0, 1):
        print(f"{int(100 * frac)} % training data, error along axis {ax}")
        table(["model", "seeds", "clean"] + tests,
              [[m, len(ga[(frac, m)]), ms([r["acc"] for r in ga[(frac, m)]])] +
               [ms([r[f"{t}_ax{ax}_acc"] for r in ga[(frac, m)]]) for t in tests]
               for m in ALL_MSTAR if (frac, m) in ga])

fig, axs = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
show = ["Real-Amp", "Inv-Coh", "Inv-Coh+dopaug", "Real-Amp+defaug", "Real-Amp+pga", "Real-Amp+afcanon"]
for ax in (0, 1):
    for m in show:
        if (1.0, m) in ga:
            rr = ga[(1.0, m)]
            axs[ax].plot(["clean"] + tests, [100 * mean(r["acc"] for r in rr)] + [100 * mean(r[f"{t}_ax{ax}_acc"] for r in rr) for t in tests],
                         marker="o", label=m)
    axs[ax].set_title(f"100 % data, blur along axis {ax}"); axs[ax].grid(alpha=0.3); axs[ax].tick_params(axis="x", rotation=30)
axs[0].set_ylabel("accuracy (%)"); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading the autofocus results.** Compare the rows directly; the cell below prints the key differences.
In the project's earlier, idealised test (blur applied circularly to the 96 × 96 crop, *Linear domain, blur on
the crop* in the repository), the canonicaliser was exactly flat at 84.4 % and PGA stayed at about 88 % under
every error, 3.5 points ahead. With the realistic blur used here, neither front-end is exact any more, and
the numbers above show how much each one keeps. Things to look at:
* how far `Real-Amp` falls under strong errors (the size of the problem);
* how close `Real-Amp+pga` stays to its clean accuracy (classical autofocus);
* whether `Real-Amp+afcanon` is still flat, and its gap to PGA;
* whether phase-aware models without autofocus (`Inv-Coh`, `Inv-Coh+dopaug`) are more robust than `Real-Amp`.
""")

code(r"""
def mean_acc(m, t, frac=1.0):
    rr = ga.get((frac, m), [])
    return 100 * mean(r[t] for r in rr) if rr else float("nan")


for frac in (1.0, 0.2):
    print(f"--- {int(100 * frac)} % training data")
    for t in ["quad8pi_ax0_acc", "rw1pi_ax0_acc", "quad8pi_ax1_acc"]:
        print(f"{t[:-4]:12s} Real-Amp {mean_acc('Real-Amp', t, frac):5.1f} | PGA {mean_acc('Real-Amp+pga', t, frac):5.1f} | "
              f"canonicaliser {mean_acc('Real-Amp+afcanon', t, frac):5.1f} (clean {mean_acc('Real-Amp+afcanon', 'acc', frac):5.1f}) | "
              f"blur-trained {mean_acc('Real-Amp+defaug', t, frac):5.1f} | Inv-Coh {mean_acc('Inv-Coh', t, frac):5.1f} | "
              f"Inv-Coh+dopaug {mean_acc('Inv-Coh+dopaug', t, frac):5.1f}")
""")

md(r"""
### 8.3 C. S1SLC_CVDL (dual-pol HH + HV)
""")

code(r"""
RS = rows("s1")
gs = group(RS, "split", "model")
table(["model", "seeds", "acc", "macro-F1", "urban recall", "phase cons", "±2 px cons", "circ cons", "Doppler 4 acc ax0 / ax1"],
      [[m, len(gs[("rand", m)])] + [ms([r[k] for r in gs[("rand", m)]]) for k in ("acc", "macro_f1", "urban_recall", "phase_cons", "disp2_cons", "circ_cons")]
       + [ms([r["dopp4_ax0_acc"] for r in gs[("rand", m)]]) + " / " + ms([r["dopp4_ax1_acc"] for r in gs[("rand", m)]])]
       for m in S1_MODELS if ("rand", m) in gs])
loco = sorted({r["split"] for r in RS if r["split"].startswith("loco")})
if loco:
    city = {r["split"]: r["test_city"] for r in RS if r["split"] in loco}
    table(["model"] + [f"test {city[s]} (acc / F1)" for s in loco] + ["mean acc"],
          [[m] + [f"{100 * gs[(s, m)][0]['acc']:.1f} / {100 * gs[(s, m)][0]['macro_f1']:.1f}" if (s, m) in gs else "–" for s in loco]
           + [f"{100 * mean(gs[(s, m)][0]['acc'] for s in loco if (s, m) in gs):.1f}"]
           for m in S1_MODELS if any((s, m) in gs for s in loco)])
""")

md(r"""
**Reading S1SLC.** All models are within about one point; amplitude alone is at least as good. This is what
polarimetry predicts: for reflection-symmetric scenes the HH–HV correlation is ≈ 0, so the only cross-channel
phase in dual-pol HH+HV data carries almost no signal. The invariant models still give exact phase
consistency (and `+dcanon` exact Doppler invariance) at no cost. Leave-one-city-out numbers are single runs.
""")

md(r"""
### 8.4 D. PolSF (quad-pol): does the polarimetric phase help?
""")

code(r"""
RP = rows("polsf")
gp = group(RP, "npc", "model")
for npc in (100, 1000):
    print(f"{npc} training patches per class")
    table(["features", "seeds", "OA", "AA", "κ"] + POL_CLASSES,
          [[k, len(gp[(npc, k)]), ms([r["oa"] for r in gp[(npc, k)]]), ms([r["aa"] for r in gp[(npc, k)]]),
            f"{mean(r['kappa'] for r in gp[(npc, k)]):.3f}"] + [ms([r["recall"][c] for r in gp[(npc, k)]]) for c in POL_CLASSES]
           for k in POL_FEATS if (npc, k) in gp])
short = [r for r in RP if r["model"] == "Pow" and r["n_train"] < 5 * r["npc"]]
for r in short:
    print(f"note: npc={r['npc']}, seed {r['seed']}: {r['n_train']} training patches "
          f"({', '.join(f'{c} {v}' for c, v in r['n_train_per_class'].items() if v < r['npc'])})")

by = {(r["model"], r["npc"], r["seed"]): r for r in RP}
print("\npaired gains of Pow+Coh (same split and seed), points:")
for npc in (100, 1000):
    seeds = sorted({s for (k, n, s) in by if n == npc and (("Pow", n, s) in by) and (("Pow+Coh", n, s) in by)})
    for ref in ("Pow", "Pow+Mag"):
        for met in ("oa", "aa"):
            d = [100 * (by[("Pow+Coh", npc, s)][met] - by[(ref, npc, s)][met]) for s in seeds if (ref, npc, s) in by]
            if d:
                print(f"  n={npc:4d} {met.upper()} vs {ref:8s}: " + " ".join(f"{x:+.1f}" for x in d) + f"   (positive in {sum(x > 0 for x in d)}/{len(d)})")

if gp:
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for i, npc in enumerate((100, 1000)):
        ks = [k for k in POL_FEATS if (npc, k) in gp]
        ax.bar(np.arange(len(ks)) + 0.4 * i, [100 * mean(r["oa"] for r in gp[(npc, k)]) for k in ks], 0.4, label=f"{npc}/class",
               yerr=[100 * (stdev([r["oa"] for r in gp[(npc, k)]]) if len(gp[(npc, k)]) > 1 else 0) for k in ks])
        ax.set_xticks(np.arange(len(ks)) + 0.2, ks)
    ax.set_ylim(85, 100); ax.set_ylabel("overall accuracy (%)"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.show()
""")

md(r"""
**Reading PolSF.** In the repository run, the full covariance (`Pow+Coh`) beat the powers (`Pow`) in every
paired comparison (OA +1.6 to +3.7 points), while coherence magnitudes alone (`Pow+Mag`) added little: the gain
comes from the **phase**, mostly the HH–VV phase that separates surface from double-bounce scattering. The
classes that gain most are those that power alone confuses (mountain and vegetation). This is the setting the
dual-pol data could not test. Caveats: one scene, 4-look data (so the learned complex filter bank of the
invariant-first SLC models is not tested here), and neighbouring blocks still share scene statistics.
""")

# =====================================================================================================
md(r"""
## 9. What the project shows, and what it does not

**Supported by the evidence**
1. Exact $\mathbb{Z}^2\times U(1)$ equivariance in complex LPS networks is simple and verifiable (section 4).
2. On real speckled SLC data, computing exact phase invariants first (invariant-first) is the workable way to
   use phase; fully complex networks learn badly.
3. Phase helps on **quad-pol** data (PolSF); it does not help for single-channel target recognition (MSTAR) or
   dual-pol HH+HV land cover (S1SLC), as scattering physics predicts.
4. Linear Doppler can be removed exactly at no cost (`+dcanon`).
5. For platform-motion blur, a classical autofocus front-end (PGA) is the practical solution; the exact
   canonicaliser's guarantee holds only for an idealised circular blur (section 8.2 shows what remains under a
   realistic one). The canonicaliser models with a phase-using classifier also lose Doppler robustness, because a
   ramp shifts the azimuth spectrum instead of changing its phase.

**Not shown**
* MSTAR here uses all serial numbers, not the standard SOC subset; results are not directly comparable with the
  literature. There is no separate validation set; all choices were made on the 15° test set.
* PolSF is one scene; S1SLC leave-one-city-out results are single runs.
* The synthetic polarimetric experiments and the remaining numerical checks of the repository are not re-run
  here (see `WRITEUP.md`).
""")

code(r"""
print("finished in", f"{(time.time() - T_START) / 3600:.2f} h; result files:")
for f in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
    print(" ", os.path.basename(f), sum(1 for _ in open(f)), "rows")
""")

import sys

name = "sar_cvnn_project.ipynb"
if "--plots" in sys.argv:   # edition with extra figures: cells from plot_cells.py inserted after their anchors
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from plot_cells import CELLS as PLOT_CELLS
    for anchor, extra in reversed(PLOT_CELLS):
        i = next(j for j, c in enumerate(CELLS) if c.cell_type == "code" and anchor in c.source)
        CELLS[i + 1:i + 1] = [nbf.v4.new_code_cell(e.strip("\n")) for e in extra]
    name = "sar_cvnn_project_with_plots.ipynb"

nb = nbf.v4.new_notebook()
nb["cells"] = CELLS
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
nbf.write(nb, out)
print("wrote", out, len(CELLS), "cells")
