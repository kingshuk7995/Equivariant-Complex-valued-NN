import numpy as np

from toy_lps import LPSBlock, rand_c

rng = np.random.default_rng(8)
H, W = 32, 32
AX = {"az": (1, H), "rg": (2, W)}


def mod(z, k_az=0, k_rg=0):
    n = np.arange(H)[None, :, None]
    m = np.arange(W)[None, None, :]
    return z * np.exp(2j * np.pi * (k_az * n / H + k_rg * m / W))


def R(z, a):
    ax, _ = AX[a]
    return np.sum(z * np.conj(np.roll(z, -1, axis=ax)))


def kt(z, a):
    _, N = AX[a]
    return int(np.round(N / (2 * np.pi) * (-np.angle(R(z, a)))))


def rho(z, a):
    return abs(R(z, a)) / np.sum(np.abs(z) ** 2)


def canon(z, gate=None):
    on = {a: (gate is None or rho(z, a) > gate) for a in AX}
    return mod(z, -kt(z, "az") * on["az"], -kt(z, "rg") * on["rg"]), on


def slc_like(f_az=0.15, f_rg=-0.1, bw=0.6, C=3):
    w = np.fft.fft2(rand_c(rng, C, H, W), axes=(1, 2))
    fa = np.fft.fftfreq(H)[None, :, None]
    fr = np.fft.fftfreq(W)[None, None, :]
    win = (np.abs((fa - f_az + 0.5) % 1 - 0.5) < bw / 2) & (np.abs((fr - f_rg + 0.5) % 1 - 0.5) < bw / 2)
    return np.fft.ifft2(w * win, axes=(1, 2))


def rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


KS = (-4, -2, -1, 0, 1, 2, 4)

# we check per-axis modulation covariance and two-axis canonicalization phase factor
fail_own, fail_other, err2, n = 0, 0, [], 0
for _ in range(50):
    z = slc_like(f_az=rng.uniform(-0.3, 0.3), f_rg=rng.uniform(-0.3, 0.3))
    ka, kr = kt(z, "az"), kt(z, "rg")
    for _ in range(6):
        k = (int(rng.choice(KS)), int(rng.choice(KS)))
        s = (int(rng.integers(0, H)), int(rng.integers(0, W)))
        zm = mod(z, *k)
        n += 1
        fail_own += ((kt(zm, "az") - ka - k[0]) % H != 0) + ((kt(zm, "rg") - kr - k[1]) % W != 0)
        fail_other += (kt(mod(z, 0, k[1]), "az") != ka) + (kt(mod(z, k[0], 0), "rg") != kr)
        lhs = canon(np.roll(zm, (-s[0], -s[1]), axis=(1, 2)))[0]
        ph = np.exp(2j * np.pi * ((k[0] + ka) * s[0] / H + (k[1] + kr) * s[1] / W))
        err2.append(rel(lhs, ph * np.roll(canon(z)[0], (-s[0], -s[1]), axis=(1, 2))))
print(f"E1 per-axis covariance failures: own-axis {fail_own}/{2 * n}, cross-axis {fail_other}/{2 * n}")
print(f"E2 two-axis phase factor, max rel. error: {max(err2):.1e}")

# we check joint modulation and shift equivariance of the composed block
net = LPSBlock(np.random.default_rng(3), Cin=3, C=8, proj="norm")


def F(x, gate=None):
    return np.abs(net(canon(x, gate)[0])["up"])


em, es = [], []
for _ in range(20):
    x = slc_like(f_az=rng.uniform(-0.3, 0.3), f_rg=rng.uniform(-0.3, 0.3))
    k = (int(rng.choice(KS)), int(rng.choice(KS)))
    s = tuple(int(v) for v in rng.integers(1, 32, size=2))
    y = F(x)
    em.append(rel(F(mod(x, *k)), y))
    es.append(rel(F(np.roll(mod(x, *k), s, axis=(1, 2))), np.roll(y, s, axis=(1, 2))))
print(f"E3 two-axis F o C: joint-modulation err {max(em):.1e}, shift-after-modulation err {max(es):.1e}")

# we check that the coherence gate statistic rho_a is invariant to shifts, phase, and modulations
e4 = []
for _ in range(30):
    z = slc_like()
    t = mod(np.roll(z, (5, 9), axis=(1, 2)), 3, -2) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    e4 += [abs(rho(t, a) - rho(z, a)) / rho(z, a) for a in AX]
print(f"E4 gate statistic rho_a: max rel. change under shift + phase + 2-axis modulation {max(e4):.1e}")

# we evaluate the gated canonicalizer on mixed-bandwidth tiles
mix = [slc_like(bw=rng.uniform(0.3, 1.0)) for _ in range(100)]
rhos = np.array([rho(z, "az") for z in mix])
gate = float(np.median(rhos))
es_g, em_on, em_off, flips = [], [], [], 0
for x in mix:
    s = tuple(int(v) for v in rng.integers(1, 32, size=2))
    y = F(x, gate)
    es_g.append(rel(F(np.roll(x, s, axis=(1, 2)), gate), np.roll(y, s, axis=(1, 2))))
    on = canon(x, gate)[1]
    e = rel(F(mod(x, 2, 0), gate), y)
    (em_on if on["az"] else em_off).append(e)
    noise = rand_c(rng, *x.shape) * np.sqrt(np.mean(np.abs(x) ** 2) / 100)
    flips += canon(x + noise, gate)[1]["az"] != on["az"]
print(f"E5 gated (rho* = median = {gate:.3f}): shift err max {max(es_g):.1e}; "
      f"az-modulation err gated-on max {max(em_on):.1e}, gated-off median {np.median(em_off):.2f}; "
      f"gate decision flips under 20 dB noise: {flips}/100")
