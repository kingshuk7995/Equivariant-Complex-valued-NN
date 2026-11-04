"""Minimal numpy re-implementation of a complex-valued LPS down/up block.

Mirrors the structure of the authors' code (Equivariant_CVNN, commit 7033a4b):
  * backbone: complex 3x3 circular conv (+ optional bias) -> norm -> modReLU
  * selector (LPSLogitLayersV2): conv1 (no bias) -> modReLU -> conv2 (no bias)
    -> element-wise C->R projection -> mean over (C, H, W) -> one logit per
    polyphase component
  * PD: keep argmax component; PU: put it back at its offset; real LPF after PU.

Used only to check the *structural* claims of the proposal (equivariance,
invariance) with random, untrained weights. All arrays are (C, H, W).
"""

import numpy as np

# ---------------------------------------------------------------- primitives


def cconv(x, w, bias=None, circular=True):
    """2D 'same' convolution (cross-correlation). x: (Ci,H,W), w: (Co,Ci,k,k)."""
    co, ci, k, _ = w.shape
    r = k // 2
    if not circular:
        x = np.pad(x, ((0, 0), (r, r), (r, r)))
    out = np.zeros((co,) + x.shape[1:], dtype=np.result_type(x, w))
    for a in range(k):
        for b in range(k):
            xs = np.roll(x, (-(a - r), -(b - r)), axis=(1, 2))
            out += np.einsum("oi,ihw->ohw", w[:, :, a, b], xs)
    if not circular:
        out = out[:, r:-r, r:-r]
    if bias is not None:
        out = out + bias[:, None, None]
    return out


def modrelu(z, b):
    mag = np.abs(z)
    scale = np.maximum(mag + b[:, None, None], 0) / np.maximum(mag, 1e-12)
    return z * scale


def rand_c(rng, *shape, scale=1.0, dtype=np.complex128):
    z = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * scale / np.sqrt(2)
    return z.astype(dtype)


def poly(x, k):
    """k in 0..3 -> (dy, dx) offset of the 2x2 polyphase component."""
    dy, dx = divmod(k, 2)
    return x[:, dy::2, dx::2]


def ipoly(y, k, shape):
    out = np.zeros(shape, dtype=y.dtype)
    dy, dx = divmod(k, 2)
    out[:, dy::2, dx::2] = y
    return out


LPF = np.outer([1, 2, 1], [1, 2, 1]) / 16.0 * 4  # real binomial, x4 = upsampling gain


def lowpass(x):
    w = np.zeros((x.shape[0], x.shape[0], 3, 3))
    for c in range(x.shape[0]):
        w[c, c] = LPF
    return cconv(x, w)


# ---------------------------------------------------------------- norm layers


class TrabelsiBNEval:
    """Complex BN (Trabelsi et al.) in eval mode: fixed running mean / 2x2 cov,
    learned 2x2 real gamma and complex beta (what torchcvnn's BatchNorm does)."""

    def __init__(self, rng, C):
        self.mu = rand_c(rng, C, scale=0.1)
        A = rng.standard_normal((C, 2, 2)) * 0.3 + np.eye(2)
        self.cov = A @ A.transpose(0, 2, 1)
        self.gamma = np.eye(2) + rng.standard_normal((C, 2, 2)) * 0.3
        self.beta = rand_c(rng, C, scale=0.1)

    def __call__(self, z):
        out = np.empty_like(z)
        for c in range(z.shape[0]):
            v = np.stack([(z[c] - self.mu[c]).real, (z[c] - self.mu[c]).imag])
            ev, U = np.linalg.eigh(self.cov[c])
            W = U @ np.diag(ev ** -0.5) @ U.T
            v = self.gamma[c] @ (W @ v.reshape(2, -1))
            out[c] = (v[0] + 1j * v[1]).reshape(z.shape[1:]) + self.beta[c]
        return out


class MagnitudeNorm:
    """Proposal's replacement: z / RMS_c(|z|) * g_c with real gain g_c."""

    def __init__(self, rng, C):
        self.g = 1 + 0.1 * rng.standard_normal(C)

    def __call__(self, z):
        rms = np.sqrt(np.mean(np.abs(z) ** 2, axis=(1, 2), keepdims=True))
        return z / (rms + 1e-12) * self.g[:, None, None]


# ---------------------------------------------------------------- projections


class Norm:
    def __call__(self, z):
        return np.abs(z)


class PolyDec:
    """sum_{m=1..M} sum_i theta_{m,i} a^i b^(m-i) + beta, as in PolyCtoR."""

    def __init__(self, rng, order=3):
        self.exps = [(i, m - i) for m in range(1, order + 1) for i in range(m + 1)]
        self.theta = rng.standard_normal(len(self.exps))
        self.beta = rng.standard_normal()

    def __call__(self, z):
        a, b = z.real, z.imag
        return self.beta + sum(t * a ** i * b ** j for t, (i, j) in zip(self.theta, self.exps))


def _mlp(rng, sizes):
    return [(rng.standard_normal((o, i)) / np.sqrt(i), 0.1 * rng.standard_normal(o))
            for i, o in zip(sizes[:-1], sizes[1:])]


def _mlp_apply(layers, x):
    """x: (features, N)"""
    for n, (W, b) in enumerate(layers):
        x = W @ x + b[:, None]
        if n < len(layers) - 1:
            x = np.maximum(x, 0)
    return x


class MLPProj:
    """MLPCtoR: element-wise MLP on [Re z, Im z], hidden [8, 16]."""

    def __init__(self, rng):
        self.layers = _mlp(rng, [2, 8, 16, 1])

    def __call__(self, z):
        x = np.stack([z.real.ravel(), z.imag.ravel()])
        return _mlp_apply(self.layers, x).reshape(z.shape)


class Hermitian:
    """Proposal's Hermitian projection. Unlike the others it is not element-wise:
    it consumes the whole (C', h, w) map and returns a per-pixel real map.

    h_d[n] = (A y)[n] * conj((B y)[n + d]),  d in lags, then MLP([Re h, Im h]).
    circular=False uses zero padding for the lag (to show why it must be circular).
    """

    def __init__(self, rng, C, r=8, lags=((0, 0), (1, 0), (0, 1)), circular=True):
        self.A = rand_c(rng, r, C, scale=1 / np.sqrt(C))
        self.B = rand_c(rng, r, C, scale=1 / np.sqrt(C))
        self.lags = lags
        self.circular = circular
        self.layers = _mlp(rng, [2 * r * len(lags), 16, 1])

    def features(self, y):
        Ay = np.einsum("rc,chw->rhw", self.A, y)
        By = np.einsum("rc,chw->rhw", self.B, y)
        feats = []
        for d in self.lags:
            if self.circular:
                Bs = np.roll(By, (-d[0], -d[1]), axis=(1, 2))
            else:
                Bs = np.zeros_like(By)
                H, W = By.shape[1:]
                Bs[:, : H - d[0], : W - d[1]] = By[:, d[0]:, d[1]:]
            h = Ay * np.conj(Bs)
            feats += [h.real, h.imag]
        return np.concatenate(feats)  # (2 r |lags|, h, w)

    def __call__(self, y):
        f = self.features(y)
        return _mlp_apply(self.layers, f.reshape(f.shape[0], -1)).reshape(y.shape[1:])[None]


# ---------------------------------------------------------------- LPS block


class LPSBlock:
    """backbone conv -> norm -> modReLU -> LPS down -> (PU + LPF)."""

    def __init__(self, rng, Cin=3, C=8, proj="norm", bias=False, norm=None,
                 mixed_softmax=False, dtype=np.complex128, **proj_kw):
        self.w = rand_c(rng, C, Cin, 3, 3, scale=1 / np.sqrt(9 * Cin)).astype(dtype)
        self.bias = rand_c(rng, C, scale=0.1) if bias else None
        self.b_act = np.full(C, -0.1)
        self.norm = {"bn": TrabelsiBNEval, "mag": MagnitudeNorm}.get(norm, lambda r, c: None)(rng, C)
        # selector (LPSLogitLayersV2): two biasless convs + modReLU
        self.s1 = rand_c(rng, C, C, 3, 3, scale=1 / np.sqrt(9 * C)).astype(dtype)
        self.s2 = rand_c(rng, C, C, 3, 3, scale=1 / np.sqrt(9 * C)).astype(dtype)
        self.sb = np.full(C, -0.1)
        self.mixed_softmax = mixed_softmax  # MSoftmax: mean of softmax(Re), softmax(Im)
        self.proj = {
            "norm": lambda: Norm(),
            "polydec": lambda: PolyDec(rng),
            "mlp": lambda: MLPProj(rng),
            "msoftmax": lambda: None,
            "hermitian": lambda: Hermitian(rng, C, **proj_kw),
        }[proj]()
        self.proj_name = proj

    def features(self, x):
        z = cconv(x, self.w, self.bias)
        if self.norm is not None:
            z = self.norm(z)
        return modrelu(z, self.b_act)

    def logits(self, z):
        out = []
        for k in range(4):
            s = cconv(modrelu(cconv(poly(z, k), self.s1), self.sb), self.s2)
            if self.proj_name == "msoftmax":
                out.append(s.mean())  # complex logit; split below
            else:
                out.append(self.proj(s).mean())
        return np.array(out)

    def select(self, z):
        lg = self.logits(z)
        if self.proj_name == "msoftmax":
            sm = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
            p = 0.5 * (sm(lg.real) + sm(lg.imag))
            return int(np.argmax(p)), p
        return int(np.argmax(lg)), lg

    def __call__(self, x):
        z = self.features(x)
        k, lg = self.select(z)
        y = poly(z, k)
        u = lowpass(ipoly(y, k, z.shape))
        return {"k": k, "logits": lg, "down": y, "up": u}
