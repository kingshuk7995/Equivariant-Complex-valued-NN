"""Check 09 (item 5): a soft (weighted) Doppler frame instead of the hard coherence gate.

Hard canonicalization C(z) = M_{-k~(z)} z jumps where k~ crosses a rounding boundary.
Soft frame (Dym, Lawrence, Siegel 2024 style): average F over the K grid modulations nearest
to the continuous estimate  u(z) = N/(2 pi) * (-arg R(z))  (in bins), with weights

    w_m(z) = b(u - m) / sum_m' b(u - m'),   b(d) = max(0, 1 - |d| / h)^2  (bump, width h),

over the candidates m with |u - m| < h. Then  F_soft(z) = sum_m w_m(z) F(M_{-m} z).

  S1  exact invariance to grid modulations (weights permute with the candidates)
  S2  exact shift equivariance (u is shift-invariant; the leftover global phase is absorbed by U(1))
  S3  continuity: output jump across a rounding tie, hard vs soft (relative change for a
      perturbation that moves u by +-2e-3 bins around a half-integer)
  S4  cost: number of forward passes (candidates) per tile vs h
  S5  low-coherence tiles: u is noise-dominated; output change under 20 dB noise, hard vs soft

Run: uv run python checks/check_09_soft_frame.py
"""

import numpy as np

from toy_lps import LPSBlock, rand_c

rng = np.random.default_rng(9)
N = 32
n_ax = np.arange(N)[None, :, None]


def mod(z, k):
    return z * np.exp(2j * np.pi * k * n_ax / N)


def R(z):
    return np.sum(z * np.conj(np.roll(z, -1, axis=1)))


def u_est(z):
    return N / (2 * np.pi) * (-np.angle(R(z)))


net = LPSBlock(np.random.default_rng(3), Cin=3, C=8, proj="norm")   # G-equivariant toy
F = lambda x: np.abs(net(x)["up"])                                  # invariant readout


def hard(x):
    return F(mod(x, -int(np.round(u_est(x)))))


def soft(x, h=1.5):
    u = u_est(x)
    ms = np.arange(int(np.floor(u - h)) + 1, int(np.ceil(u + h)))
    b = np.clip(1 - np.abs(u - ms) / h, 0, None) ** 2
    keep = b > 0
    ms, b = ms[keep], b[keep] / b[keep].sum()
    return sum(wi * F(mod(x, -m)) for wi, m in zip(b, ms)), len(ms)


def slc_like(f0=0.15, bw=0.6, C=3):
    w = rand_c(rng, C, N, N)
    f = np.fft.fftfreq(N)[None, :, None]
    return np.fft.ifft(np.fft.fft(w, axis=1) * (np.abs((f - f0 + 0.5) % 1 - 0.5) < bw / 2), axis=1)


def rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


# S1, S2
e_mod, e_sh = [], []
for _ in range(20):
    x = slc_like(f0=rng.uniform(-0.3, 0.3))
    y, _ = soft(x)
    k = int(rng.choice([-4, -2, -1, 1, 2, 4]))
    s = tuple(int(v) for v in rng.integers(1, N, size=2))
    e_mod.append(rel(soft(mod(x, k))[0], y))
    e_sh.append(rel(soft(np.roll(x, s, axis=(1, 2)))[0], np.roll(y, s, axis=(1, 2))))
print(f"S1 soft frame, modulation invariance: max rel. err {max(e_mod):.1e}")
print(f"S2 soft frame, shift equivariance:    max rel. err {max(e_sh):.1e}")

# S3: find a fractional modulation d that puts u exactly on a half-integer (bisection;
# a fractional modulation is not N-periodic, so u does not move by exactly d), then compare
# two inputs on either side of the tie.
jh, js, ok = [], [], 0
for _ in range(20):
    x = slc_like(f0=rng.uniform(-0.3, 0.3))
    u0 = u_est(x)
    t = np.floor(u0) + 0.5
    lo, hi = t - u0 - 0.9, t - u0 + 0.9
    g = lambda d: u_est(mod(x, d)) - t
    if g(lo) * g(hi) > 0:
        continue
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(lo) * g(mid) > 0 else (lo, mid)
    a, b = mod(x, lo - 1e-3), mod(x, hi + 1e-3)
    if int(np.round(u_est(a))) == int(np.round(u_est(b))):
        continue
    ok += 1
    jh.append(rel(hard(a), hard(b)))
    js.append(rel(soft(a)[0], soft(b)[0]))
print(f"S3 jump across a rounding tie ({ok}/20 ties placed; inputs ~2e-3 bins apart): "
      f"hard median {np.median(jh):.3f}, soft median {np.median(js):.4f}")

# S4
for h in (1.0, 1.5, 2.5):
    cnt = [soft(slc_like(f0=rng.uniform(-0.3, 0.3)), h)[1] for _ in range(50)]
    print(f"S4 h = {h}: forward passes per tile mean {np.mean(cnt):.2f}, max {max(cnt)}")

# S5
for name, gen in (("white speckle", lambda: rand_c(rng, 3, N, N)), ("SLC-like", slc_like)):
    ch, cs = [], []
    for _ in range(30):
        z = gen()
        zn = z + rand_c(rng, *z.shape) * np.sqrt(np.mean(np.abs(z) ** 2) / 100)
        ch.append(rel(hard(zn), hard(z)))
        cs.append(rel(soft(zn)[0], soft(z)[0]))
    print(f"S5 {name:13s}: output change under 20 dB noise, hard median {np.median(ch):.3f}, "
          f"soft median {np.median(cs):.3f}")
