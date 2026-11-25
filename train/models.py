"""Complex-valued UNet with Learnable Polyphase Sampling (LPS), configurable so
that the base paper's design and the proposal's G = Z^2 x U(1) design can be
compared piece by piece.

  equiv=False  ("paper"): conv bias + Trabelsi complex BN (2x2 whitening,
               2x2 gamma, complex beta), as in Equivariant_CVNN.
  equiv=True   ("G")    : no bias + magnitude norm (real gain). Phase-equivariant.

  selector kinds: norm | poly | mlp | herm | herm0       (C->R projection in LPS)
  head kinds    : norm | poly | mlp | herm | herm0       (per-pixel class logits)

The paper's code uses the same projection for selector and head; "herm" is the
proposal's Hermitian projection (lags (0,0),(1,0),(0,1), circular), "herm0" is
its zero-lag ablation.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ primitives


def cpad(x, p):
    if p == 0:
        return x
    pad = (p, p, p, p)
    return torch.complex(F.pad(x.real, pad, mode="circular"), F.pad(x.imag, pad, mode="circular"))


class CConv(nn.Module):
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
    """Trabelsi et al. complex batch norm (not phase-equivariant)."""

    def __init__(self, c, momentum=0.1, eps=1e-5):
        super().__init__()
        self.g_rr = nn.Parameter(torch.full((c,), 1 / math.sqrt(2)))
        self.g_ii = nn.Parameter(torch.full((c,), 1 / math.sqrt(2)))
        self.g_ri = nn.Parameter(torch.zeros(c))
        self.beta = nn.Parameter(torch.zeros(c, dtype=torch.complex64))
        self.register_buffer("rm", torch.zeros(c, dtype=torch.complex64))
        self.register_buffer("rV", torch.tensor([[0.5, 0.0, 0.5]]).repeat(c, 1))  # Vrr, Vri, Vii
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
    """Proposal: z / RMS(|z|) * g, real gain -> phase-equivariant."""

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


# ------------------------------------------------------------------ projections (C -> R)


class NormProj(nn.Module):
    def forward(self, z):
        return z.abs()


class PolyProj(nn.Module):
    """PolyCtoR: shared linear map of a^i b^j, 1 <= i+j <= 3, per element."""

    def __init__(self, order=3):
        super().__init__()
        self.exps = [(i, m - i) for m in range(1, order + 1) for i in range(m + 1)]
        self.lin = nn.Linear(len(self.exps), 1)

    def forward(self, z):
        a, b = z.real, z.imag
        feats = torch.stack([a ** i * b ** j for i, j in self.exps], -1)
        return self.lin(feats).squeeze(-1)


class MLPProj(nn.Module):
    """MLPCtoR: shared MLP [2 -> 8 -> 16 -> 1] on (Re, Im), per element."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, z):
        return self.mlp(torch.view_as_real(z)).squeeze(-1)


class Hermitian(nn.Module):
    """h_d[n] = (A y)[n] conj((B y)[n+d]) for d in lags (circular), MLP on [Re, Im]."""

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
    """Circular 3x3 mean (real or complex), per channel."""
    C = x.shape[1]
    dt = x.real.dtype if x.is_complex() else x.dtype
    k = torch.ones(C, 1, 3, 3, dtype=dt, device=x.device) / 9
    f = lambda v: F.conv2d(F.pad(v, (1, 1, 1, 1), mode="circular"), k, groups=C)
    return torch.complex(f(x.real), f(x.imag)) if x.is_complex() else f(x)


class Coherency(nn.Module):
    """Normalised coherency gamma = <a b*> / sqrt(<|a|^2> <|b|^2>), with a = A y, b = B y
    (1x1 complex convs) and <.> a circular 3x3 mean. |gamma| <= 1 (bounded features),
    phase-invariant, and invariant to a real texture scale that is constant over the window.
    log_power=True also feeds log <|a|^2>, log <|b|^2> (keeps span information)."""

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


def elementwise_proj(kind):
    return {"norm": NormProj, "poly": PolyProj, "mlp": MLPProj}[kind]()


# ------------------------------------------------------------------ LPS


class Selector(nn.Module):
    """LPSLogitLayers: conv block on each polyphase component -> projection -> mean."""

    def __init__(self, c, kind, equiv):
        super().__init__()
        self.conv = Block(c, c, equiv, n=1)
        self.kind = kind
        if kind in ("herm", "herm0"):
            lags = Hermitian.LAGS if kind == "herm" else ((0, 0),)
            self.proj = Hermitian(c, 8, 1, 16, lags)
        elif kind in ("coh", "cohl"):
            self.proj = Coherency(c, 8, 1, 16, log_power=kind == "cohl")
        else:
            self.proj = elementwise_proj(kind)

    def forward(self, comps):  # (4B, C, h, w) -> (4B,)
        return self.proj(self.conv(comps)).mean((1, 2, 3))


OFFSETS = ((0, 0), (0, 1), (1, 0), (1, 1))


class LPSDown(nn.Module):
    def __init__(self, c, kind, equiv):
        super().__init__()
        self.sel = Selector(c, kind, equiv)

    def forward(self, x, tau):
        B = x.shape[0]
        comps = torch.stack([x[:, :, dy::2, dx::2] for dy, dx in OFFSETS])  # (4,B,C,h,w)
        logits = self.sel(comps.flatten(0, 1)).view(4, B).T  # (B,4)
        if self.training:
            w = F.gumbel_softmax(logits, tau=tau, hard=False)
        else:
            w = F.one_hot(logits.argmax(1), 4).float()
        y = torch.einsum("bk,kbchw->bchw", w.to(comps.real.dtype), comps.real) \
            + 1j * torch.einsum("bk,kbchw->bchw", w.to(comps.real.dtype), comps.imag)
        return y, w, logits


LPF = (torch.tensor([1.0, 2.0, 1.0])[:, None] * torch.tensor([1.0, 2.0, 1.0])[None]) / 16 * 4


def lowpass(x):
    C = x.shape[1]
    k = LPF.to(device=x.device, dtype=x.real.dtype)[None, None].repeat(C, 1, 1, 1)
    f = lambda v: F.conv2d(F.pad(v, (1, 1, 1, 1), mode="circular"), k, groups=C)
    return torch.complex(f(x.real), f(x.imag))


def lps_up(y, w):
    B, C, h, wd = y.shape
    out = torch.zeros(B, C, 2 * h, 2 * wd, dtype=y.dtype, device=y.device)
    for k, (dy, dx) in enumerate(OFFSETS):
        out[:, :, dy::2, dx::2] = w[:, k, None, None, None] * y
    return lowpass(out)


# ------------------------------------------------------------------ heads


class Head(nn.Module):
    def __init__(self, c, ncls, kind, equiv):
        super().__init__()
        self.kind = kind
        if kind in ("herm", "herm0"):
            lags = Hermitian.LAGS if kind == "herm" else ((0, 0),)
            self.net = Hermitian(c, 16, ncls, 64, lags)
        elif kind in ("coh", "cohl"):
            self.net = Coherency(c, 16, ncls, 64, log_power=kind == "cohl")
        else:
            self.conv = CConv(c, ncls, 1, bias=not equiv)
            self.proj = elementwise_proj(kind)

    def forward(self, z):
        if self.kind in ("herm", "herm0", "coh", "cohl"):
            return self.net(z)
        return self.proj(self.conv(z))


# ------------------------------------------------------------------ UNet


class LPSUNet(nn.Module):
    def __init__(self, ncls, equiv, sel, head, c=16, cin=3):
        super().__init__()
        self.e1 = Block(cin, c, equiv)
        self.d1 = LPSDown(c, sel, equiv)
        self.e2 = Block(c, 2 * c, equiv)
        self.d2 = LPSDown(2 * c, sel, equiv)
        self.mid = Block(2 * c, 4 * c, equiv)
        self.r2 = CConv(4 * c, 2 * c, 1, bias=not equiv)
        self.u2 = Block(4 * c, 2 * c, equiv)
        self.r1 = CConv(2 * c, c, 1, bias=not equiv)
        self.u1 = Block(2 * c, c, equiv)
        self.head = Head(c, ncls, head, equiv)

    def forward(self, x, tau=1.0, return_sel=False):
        s1 = self.e1(x)
        y, w1, l1 = self.d1(s1, tau)
        s2 = self.e2(y)
        y, w2, l2 = self.d2(s2, tau)
        y = self.mid(y)
        y = self.r2(lps_up(y, w2))
        y = self.u2(torch.cat([y, s2], 1))
        y = self.r1(lps_up(y, w1))
        y = self.u1(torch.cat([y, s1], 1))
        out = self.head(y)
        if return_sel:
            return out, (w1.argmax(1), w2.argmax(1))
        return out


MODELS = {
    # name        equiv  selector  head
    "P-Poly":     (False, "poly",  "poly"),
    "P-Norm":     (False, "norm",  "norm"),
    "P-MLP":      (False, "mlp",   "mlp"),
    "G-Norm":     (True,  "norm",  "norm"),
    "G-Norm/HH":  (True,  "norm",  "herm"),
    "G-Herm":     (True,  "herm",  "herm"),
    "G-Herm0":    (True,  "herm0", "herm0"),
    # item 2: full 2x2 selector x head (zero-lag Hermitian, the v3 default)
    "G-Norm/H0":  (True,  "norm",  "herm0"),
    "G-Herm0/N":  (True,  "herm0", "norm"),
    # item 3: normalised coherency projection
    "G-Norm/C":   (True,  "norm",  "coh"),
    "G-Norm/CL":  (True,  "norm",  "cohl"),
    "G-Coh":      (True,  "coh",   "coh"),
    "G-CohL":     (True,  "cohl",  "cohl"),
}


def build(name, ncls):
    equiv, sel, head = MODELS[name]
    return LPSUNet(ncls, equiv, sel, head)


# ------------------------------------------------------------------ classifier (real-data MSTAR)


class LPSClassifier(nn.Module):
    """Encoder with `levels` LPS downsamplings, then per-pixel C->R features (the head
    projection, nfeat channels), global mean over space, real linear layer.
    With LPS + global mean the logits are invariant to circular shifts; with equiv=True and an
    invariant head they are also invariant to a global phase rotation."""

    def __init__(self, ncls, equiv, sel, head, c=16, cin=1, levels=3, nfeat=32, k_stem=3, pool="mean"):
        super().__init__()
        chans = [c * 2 ** min(i, 2) for i in range(levels + 1)]          # 16, 32, 64, 64
        self.pool = pool  # "mean" or "max" over space: both keep shift and phase invariance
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
        out = self.fc(f.mean((2, 3)) if self.pool == "mean" else f.amax((2, 3)))
        return (out, tuple(sel)) if return_sel else out


def build_classifier(name, ncls, cin=1, **kw):
    equiv, sel, head = MODELS[name]
    return LPSClassifier(ncls, equiv, sel, head, cin=cin, **kw)


# ------------------------------------------------------------------ invariant-first classifier (MSTAR)
# Real SLC data is speckled: the per-pixel phase is random, so stacking complex convolutions with
# phase-preserving activations keeps summing random phasors and learns slowly (MSTAR: ~30 % after
# 500 steps vs ~76 % for a real CNN on |z|). "Invariant-first" computes exact phase invariants in the
# first layer (Hermitian / coherency features of a learned complex filter bank) and continues with a
# real CNN whose downsampling is a real LPS. Exact U(1) invariance (the stem output is invariant) and
# exact circular-shift invariance (circular convs, LPS, global mean).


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
    """LPS on real feature maps: shift-invariant selector (circular convs + global mean)."""

    def __init__(self, c):
        super().__init__()
        self.sel = nn.Sequential(_rconv(c, c), nn.ReLU(), _rconv(c, 1))

    def forward(self, x, tau):
        B = x.shape[0]
        comps = torch.stack([x[:, :, dy::2, dx::2] for dy, dx in OFFSETS])       # (4,B,C,h,w)
        logits = self.sel(comps.flatten(0, 1)).mean((1, 2, 3)).view(4, B).T
        w = F.gumbel_softmax(logits, tau=tau, hard=False) if self.training else F.one_hot(logits.argmax(1), 4).to(x.dtype)
        return torch.einsum("bk,kbchw->bchw", w.to(x.dtype), comps), w, logits


class InvStem(nn.Module):
    """amp : log-amplitude |z| (phase discarded; invariant)
       reim: [Re z, Im z] as two real channels (common practice; NOT phase-invariant)
       herm: complex 5x5 filter bank a = K*z, then zero-lag Hermitian features (MLP of Re/Im a_i conj(a_j))
       coh : same filter bank, normalised coherency + log power (Coherency module)"""

    def __init__(self, kind, cin=1, r=8, cout=32):
        super().__init__()
        self.kind = kind
        if kind in ("herm", "coh"):
            self.bank = CConv(cin, r, 5, bias=False)
            self.inv = (Hermitian(r, 8, cout, 64, ((0, 0),)) if kind == "herm"
                        else Coherency(r, 8, cout, 64, log_power=True))
            self.out = cout
        else:
            self.out = cin if kind == "amp" else 2 * cin

    def forward(self, z):
        if self.kind == "amp":
            return z.abs()
        if self.kind == "reim":
            return torch.cat([z.real, z.imag], 1)
        return self.inv(self.bank(z))


class InvClassifier(nn.Module):
    def __init__(self, ncls, stem, cin=1, c=32, levels=3):
        super().__init__()
        self.stem = InvStem(stem, cin) if isinstance(stem, str) else stem   # str kind or a stem module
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


INV_MODELS = {"Real-Amp": "amp", "Real-ReIm": "reim", "Inv-Herm": "herm", "Inv-Coh": "coh"}
_build_classifier_complex = build_classifier


def build_classifier(name, ncls, cin=1, **kw):  # noqa: F811  (extends the complex-only builder above)
    if name in INV_MODELS:
        return InvClassifier(ncls, INV_MODELS[name], cin=cin)
    return _build_classifier_complex(name, ncls, cin=cin, **kw)


# ------------------------------------------------------------------ MSTAR follow-up A/B (2026-11-15)
# A: does phase add anything on top of amplitude?  Fusion stems: [|z|, phase-invariant features].
# B: residual Doppler.  DopplerCanon removes any linear phase ramp exactly: a ramp e^{j(a n + b m)}
#    multiplies the lag-1 autocorrelations r_h = sum z[n+1,m] z*[n,m] and r_w = sum z[n,m+1] z*[n,m]
#    by exactly e^{ja} and e^{jb}, so demodulating by their angles gives the same output for every
#    ramp (and every global phase). Exact for any ramp, not only whole bins; well defined unless r = 0.


class FuseStem(nn.Module):
    """amp+coh / amp+herm: |z| concatenated with the invariant-first features (all phase-invariant)."""

    def __init__(self, kind, cin=1):
        super().__init__()
        self.inv = InvStem(kind, cin)
        self.out = cin + self.inv.out

    def forward(self, z):
        return torch.cat([z.abs(), self.inv(z)], 1)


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


FUSE_MODELS = {"Fuse-AmpCoh": "coh", "Fuse-AmpHerm": "herm"}
_build_classifier_inv = build_classifier


def build_classifier(name, ncls, cin=1, **kw):  # noqa: F811  (adds fusion stems and +dcanon)
    if name.endswith("+dcanon"):
        return DopplerCanon(build_classifier(name[:-len("+dcanon")], ncls, cin=cin, **kw))
    if name in FUSE_MODELS:
        return InvClassifier(ncls, FuseStem(FUSE_MODELS[name], cin), cin=cin)
    return _build_classifier_inv(name, ncls, cin=cin, **kw)


# ------------------------------------------------------------------ MSTAR application: SAR autofocus (2026-11-25)
# Uncompensated platform motion leaves an azimuth phase error: every azimuth frequency k of the image
# is multiplied by e^{j phi(k)} (the same phi for every range line and channel). This defocuses |z|.
#
# AutofocusCanon removes ANY such phi exactly, up to a global phase (phase-gradient canonicaliser):
#   Z = FFT_az(z);  r(k) = sum_{c, range} Z(k+1) conj(Z(k))  ->  under the error r(k) gains e^{j(phi(k+1)-phi(k))}
#   phi_hat(k) = sum_{m<k} arg r(m);   Z' = Z e^{-j phi_hat}   =>   canon(P_phi z) = e^{j phi(0)} canon(z).
# The leftover global phase is removed by any phase-invariant stem (|z|, Hermitian, coherency).
# Side effects: it also removes azimuth circular shifts (a shift is a linear phase error) and any
# class information carried by the azimuth spectral phase. axis = 0, 1 or "both" (sequential; each
# step is unchanged by unitary circulant operators along the other axis, so both errors are removed).
#
# PGAFocus is the classical practical baseline: simplified phase gradient autofocus (Wahl et al. 1994):
# per range line, circularly centre the brightest sample, window it, estimate the phase gradient
# summed over range lines, integrate, remove the linear trend, apply; 4 iterations, shrinking window.


def _af_axes(axis):
    return (-2, -1) if axis == "both" else ((-2,) if int(axis) == 0 else (-1,))


class AutofocusCanon(nn.Module):
    def __init__(self, model, axis="both"):
        super().__init__()
        self.model, self.axis = model, axis

    @staticmethod
    def canon1(x, dim):
        Z = torch.fft.fftshift(torch.fft.fft(x, dim=dim), dim=dim).movedim(dim, -1)     # (B, C, R, N)
        r = (Z[..., 1:] * Z[..., :-1].conj()).sum((1, 2))                               # (B, N-1)
        phi = torch.cat([torch.zeros_like(r[:, :1].real), torch.cumsum(torch.angle(r), -1)], -1)
        Z = Z * torch.polar(torch.ones_like(phi), -phi)[:, None, None, :]
        return torch.fft.ifft(torch.fft.ifftshift(Z.movedim(-1, dim), dim=dim), dim=dim)

    @classmethod
    def canon(cls, x, axis="both"):
        for d in _af_axes(axis):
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
        x = x.movedim(dim, -1)                                                 # (B, C, R, N)
        N = x.shape[-1]
        n = torch.arange(N, device=x.device)
        kc = (torch.arange(N, device=x.device, dtype=x.real.dtype) - N // 2)
        for it in range(iters):
            p = x.abs().sum(1, keepdim=True).argmax(-1, keepdim=True)          # brightest sample per line
            idx = (n + p - N // 2) % N                                          # centre it (circular)
            g = torch.gather(x, -1, idx.expand(x.shape))
            w = max(8, N // (2 ** (it + 1)))
            g = g * ((n - N // 2).abs() <= w // 2).to(x.real.dtype)             # window around the centre
            G = torch.fft.fftshift(torch.fft.fft(g, dim=-1), dim=-1)
            r = (G[..., 1:] * G[..., :-1].conj()).sum((1, 2))
            phi = torch.cat([torch.zeros_like(r[:, :1].real), torch.cumsum(torch.angle(r), -1)], -1)
            A = torch.stack([torch.ones_like(kc), kc], -1)                     # remove the linear trend
            coef = torch.linalg.lstsq(A, phi.T).solution
            phi = phi - (A @ coef).T
            X = torch.fft.fftshift(torch.fft.fft(x, dim=-1), dim=-1) * torch.polar(torch.ones_like(phi), -phi)[:, None, None, :]
            x = torch.fft.ifft(torch.fft.ifftshift(X, dim=-1), dim=-1)
        return x.movedim(-1, dim)

    def forward(self, x, *a, **kw):
        with torch.no_grad():
            for d in _af_axes(self.axis):
                x = self.pga1(x, d, self.iters)
        return self.model(x, *a, **kw)


_build_classifier_dc = build_classifier


def build_classifier(name, ncls, cin=1, **kw):  # noqa: F811  (adds +afcanon and +pga front-ends)
    for suf, cls in (("+afcanon", AutofocusCanon), ("+pga", PGAFocus)):
        if name.endswith(suf):
            return cls(build_classifier(name[:-len(suf)], ncls, cin=cin, **kw))
    return _build_classifier_dc(name, ncls, cin=cin, **kw)
