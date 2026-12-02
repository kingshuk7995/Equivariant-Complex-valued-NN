import numpy as np

from toy_lps import LPSBlock, rand_c

rng = np.random.default_rng(7)
N = 32


def mod(z, k, N=N):
    n = np.arange(N)[None, :, None]
    return z * np.exp(2j * np.pi * k * n / N)


def R_hat(z):
    return np.sum(z * np.conj(np.roll(z, -1, axis=1)))


def k_tilde(z, N=N):
    return int(np.round(N / (2 * np.pi) * (-np.angle(R_hat(z)))))


def canon(z, N=N):
    return mod(z, -k_tilde(z, N), N)


def slc_like(C=3, H=N, W=N, f0=0.15, bw=0.6):
    w = rand_c(rng, C, H, W)
    f = np.fft.fftfreq(H)[None, :, None]
    d = (f - f0 + 0.5) % 1 - 0.5
    return np.fft.ifft(np.fft.fft(w, axis=1) * (np.abs(d) < bw / 2), axis=1)


def rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


# we compute the dimension of the linear space commuting with shifts and modulations
def commutant_dim(mats, n):
    rows = [np.kron(np.eye(n), A) - np.kron(A.T, np.eye(n)) for A in mats]
    s = np.linalg.svd(np.vstack(rows), compute_uv=False)
    return int(np.sum(s < 1e-9 * s[0]))


n1 = 8
T = np.roll(np.eye(n1), 1, axis=1)
M = np.diag(np.exp(2j * np.pi * np.arange(n1) / n1))
for C in (1, 2):
    TC, MC = np.kron(T, np.eye(C)), np.kron(M, np.eye(C))
    print(f"D1 N={n1}, C={C}: dim commutant(T) = {commutant_dim([TC], n1 * C):3d} | "
          f"dim commutant(T, M) = {commutant_dim([TC, MC], n1 * C)}  (Prop 3 predicts {C * C})")

# we check k_tilde covariance and canonicalization under modulation and shift
bad_k, bad_s, err3 = 0, 0, []
trials = 0
for _ in range(50):
    z = slc_like()
    kz = k_tilde(z)
    for k in (-4, -2, -1, 1, 2, 4):
        s = int(rng.integers(1, N))
        trials += 1
        bad_k += (k_tilde(mod(z, k)) - kz - k) % N != 0
        bad_s += k_tilde(np.roll(z, -s, axis=1)) != kz
        lhs = canon(np.roll(mod(z, k), -s, axis=1))
        rhs = np.exp(2j * np.pi * (k + kz) * s / N) * np.roll(canon(z), -s, axis=1)
        err3.append(rel(lhs, rhs))
print(f"D2 k~ covariance failures: modulation {bad_k}/{trials}, shift {bad_s}/{trials}")
print(f"D3 max rel. error of C(T_s M_k z) vs e^(2pi j(k+k~)s/N) T_s C(z): {max(err3):.1e}")

# we compose canonicalization with a bias-free toy LPS block and invariant readout
net = LPSBlock(np.random.default_rng(3), Cin=3, C=8, proj="norm")


def F(x):
    return np.abs(net(x)["up"])
e_mod, e_sh, e_raw, flips_raw, flips_c = [], [], [], 0, 0
for _ in range(20):
    x = slc_like()
    k = int(rng.choice([-4, -2, -1, 1, 2, 4]))
    s = tuple(int(v) for v in rng.integers(1, N, size=2))
    y = F(canon(x))
    e_mod.append(rel(F(canon(mod(x, k))), y))
    xs = np.roll(mod(x, k), s, axis=(1, 2))
    e_sh.append(rel(F(canon(xs)), np.roll(y, s, axis=(1, 2))))
    e_raw.append(rel(F(mod(x, k)), F(x)))
    flips_raw += net(mod(x, k))["k"] != net(x)["k"]
    flips_c += net(canon(mod(x, k)))["k"] != net(canon(x))["k"]
print(f"D4 F o C : modulation err {max(e_mod):.1e}, shift-after-modulation err {max(e_sh):.1e}, "
      f"LPS flips {flips_c}/20")
print(f"   F only: modulation err median {np.median(e_raw):.2f}, LPS flips {flips_raw}/20  (not invariant)")

# we measure residual frequency for off-grid offsets
res = []
for _ in range(200):
    z = slc_like(f0=rng.uniform(-0.4, 0.4))
    dk = rng.uniform(-0.5, 0.5)
    zc = canon(mod(z, 3 + dk))
    res.append(abs(np.angle(R_hat(zc))))
res = np.array(res)
print(f"D5 off-grid: residual |omega| median {np.median(res):.3f}, 95th pct {np.percentile(res, 95):.3f}, "
      f"max {res.max():.3f} rad/sample; bound pi/N = {np.pi / N:.3f} (+ estimator noise)")

# we compare estimator stability under 20 dB noise for white vs band-limited speckle
for name, gen in (("white speckle", lambda: rand_c(rng, 3, N, N)), ("SLC-like, bw=0.6", slc_like)):
    ch = 0
    for _ in range(200):
        z = gen()
        noise = rand_c(rng, *z.shape) * np.sqrt(np.mean(np.abs(z) ** 2) / 100)
        ch += k_tilde(z + noise) != k_tilde(z)
    coh = np.mean([abs(R_hat(z)) / np.sum(np.abs(z) ** 2) for z in (gen() for _ in range(50))])
    print(f"D6 {name:17s}: |R(1)|/R(0) = {coh:.3f}, k~ changes under 20 dB noise in {ch / 2:.1f}% of tiles")

# we check that a quadratic Doppler chirp is not removed by a single grid modulation
beta = 2.0 / N ** 2
n = np.arange(N)[None, :, None]
errs = []
for _ in range(20):
    x = slc_like()
    chirp = x * np.exp(1j * np.pi * beta * N * (n - N / 2) ** 2 / N)
    errs.append(rel(F(canon(chirp)), F(canon(x))))
print(f"D7 TOPS-like drift (2 bins across tile): F o C output change median {np.median(errs):.2f} "
      f"(not invariant; deramp first)")
