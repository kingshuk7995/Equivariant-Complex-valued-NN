import numpy as np

from toy_lps import Hermitian, rand_c

rng = np.random.default_rng(4)


def kappa(z):
    z = z.ravel()
    return abs(np.mean(z ** 2)) / np.mean(abs(z) ** 2)


# we verify kappa stays in [0, 1] and is phase-invariant
vals = []
for _ in range(2000):
    z = rand_c(rng, 64) * (1 + rng.uniform(0, 5)) + rng.standard_normal(64) * rng.uniform(0, 5)
    k = kappa(z)
    vals.append(k)
    assert abs(kappa(np.exp(1j * rng.uniform(0, 6.3)) * z) - k) < 1e-12
print(f"C1 kappa range over mixed proper/improper samples: [{min(vals):.3f}, {max(vals):.3f}], "
      "phase-invariant: OK")


# we measure the finite-sample kappa_hat noise floor under oversampling
def smooth(z, factor):
    Z = np.fft.fft2(z)
    f = np.fft.fftfreq(z.shape[0])
    mask = (abs(f)[:, None] < 0.5 / factor) & (abs(f)[None, :] < 0.5 / factor)
    return np.fft.ifft2(Z * mask)


print("C2 kappa_hat noise floor on a CIRCULAR 64x64 tile (true kappa = 0):")
for factor in (1, 2, 4):
    ks = [kappa(smooth(rand_c(rng, 64, 64), factor)) for _ in range(400)]
    neff = 4096 / factor ** 2
    print(f"    oversampling x{factor}: mean kappa_hat = {np.mean(ks):.4f}, 95th pct = "
          f"{np.percentile(ks, 95):.4f}  (theory sqrt(pi/(2 N_eff)) = "
          f"{np.sqrt(np.pi / (2 * neff)):.4f})")

ks = [kappa(rand_c(rng, 200)) for _ in range(400)]
print(f"    200-pixel class region: mean kappa_hat = {np.mean(ks):.4f}")

# we compare pooled local Hermitian features against a global |mean (Ay)^2| branch
H, C = 64, 4
herm = Hermitian(np.random.default_rng(0), C, r=8)


def pooled(y):
    return herm.features(y).mean(axis=(1, 2))


# coherent field vs locally randomized block phases
base = rng.standard_normal((C, H, H)) + 0j
y1 = np.exp(1j * 0.7) * base
blocks = np.exp(1j * rng.uniform(0, 2 * np.pi, (H // 16, H // 16)))
y2 = base * np.kron(blocks, np.ones((16, 16)))[None]
f1, f2 = pooled(y1), pooled(y2)
print(f"C3 kappa(field1) = {kappa(y1[0]):.3f}, kappa(field2) = {kappa(y2[0]):.3f}")
print(f"    relative difference of pooled Hermitian features = "
      f"{np.linalg.norm(f1 - f2) / np.linalg.norm(f1):.3f}  (only block borders differ)")
A = herm.A


def global_branch(y):
    return abs(np.mean(np.einsum("rc,chw->rhw", A, y) ** 2, axis=(1, 2)))


print(f"    global branch |mean (Ay)^2| : field1 {global_branch(y1).mean():.3f} vs field2 {global_branch(y2).mean():.3f} "
      f"(phase-invariant: {np.allclose(global_branch(y1), global_branch(np.exp(1j * 2.1) * y1))})")
