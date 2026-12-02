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


net = LPSBlock(np.random.default_rng(3), Cin=3, C=8, proj="norm")


def F(x):
    return np.abs(net(x)["up"])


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

# we verify modulation invariance and shift equivariance of the soft frame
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

# we compare hard vs soft frame jumps across a rounding tie
jh, js, ok = [], [], 0
for _ in range(20):
    x = slc_like(f0=rng.uniform(-0.3, 0.3))
    u0 = u_est(x)
    t = np.floor(u0) + 0.5
    lo, hi = t - u0 - 0.9, t - u0 + 0.9

    def g(d, field=x, target=t):
        return u_est(mod(field, d)) - target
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

# we count forward passes per tile across window widths h
for h in (1.0, 1.5, 2.5):
    cnt = [soft(slc_like(f0=rng.uniform(-0.3, 0.3)), h)[1] for _ in range(50)]
    print(f"S4 h = {h}: forward passes per tile mean {np.mean(cnt):.2f}, max {max(cnt)}")

# we compare hard and soft frames under 20 dB additive noise
for name, gen in (("white speckle", lambda: rand_c(rng, 3, N, N)), ("SLC-like", slc_like)):
    ch, cs = [], []
    for _ in range(30):
        z = gen()
        zn = z + rand_c(rng, *z.shape) * np.sqrt(np.mean(np.abs(z) ** 2) / 100)
        ch.append(rel(hard(zn), hard(z)))
        cs.append(rel(soft(zn)[0], soft(z)[0]))
    print(f"S5 {name:13s}: output change under 20 dB noise, hard median {np.median(ch):.3f}, "
          f"soft median {np.median(cs):.3f}")
