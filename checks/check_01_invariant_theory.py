import itertools

import numpy as np

from toy_lps import cconv, rand_c

rng = np.random.default_rng(1)
def ok(b):
    return "OK " if b else "FAIL"


def monomial(z, a, b):
    return np.prod(z ** np.array(a)) * np.prod(np.conj(z) ** np.array(b))


# we check that monomials pick up e^(j phi (|a|-|b|)) under phase rotation
n = 3
z = rand_c(rng, n)
worst = 0
for a in itertools.product(range(3), repeat=n):
    for b in itertools.product(range(3), repeat=n):
        phi = rng.uniform(0, 2 * np.pi)
        lhs = monomial(np.exp(1j * phi) * z, a, b)
        rhs = np.exp(1j * phi * (sum(a) - sum(b))) * monomial(z, a, b)
        worst = max(worst, abs(lhs - rhs) / max(abs(rhs), 1e-12))
print(f"[{ok(worst < 1e-10)}] T1 monomial phase factor, max rel err = {worst:.1e}")

# we verify Reynolds averaging over U(1) keeps only |a| == |b| terms
phis = np.linspace(0, 2 * np.pi, 64, endpoint=False)  # exact for degree < 64
worst_keep, worst_kill = 0, 0
for a in itertools.product(range(3), repeat=n):
    for b in itertools.product(range(3), repeat=n):
        avg = np.mean([monomial(np.exp(1j * p) * z, a, b) for p in phis])
        m = monomial(z, a, b)
        if sum(a) == sum(b):
            worst_keep = max(worst_keep, abs(avg - m) / max(abs(m), 1e-12))
        else:
            worst_kill = max(worst_kill, abs(avg) / max(abs(m), 1e-12))
print(f"[{ok(worst_keep < 1e-10 and worst_kill < 1e-10)}] T2 Reynolds: keeps |a|=|b| "
      f"(err {worst_keep:.1e}), kills others (residual {worst_kill:.1e})")

# we check that the Gram matrix separates phase orbits while |z| does not
z = rand_c(rng, 4)
w_same = np.exp(1j * 1.234) * z
w_rel = np.abs(z) * np.exp(1j * rng.uniform(0, 2 * np.pi, 4))  # same moduli, new relative phases


def G(v):
    return np.outer(v, np.conj(v))
print(f"[{ok(np.allclose(G(z), G(w_same)))}] T3a Gram equal for w = e^(j phi) z")
print(f"[{ok(not np.allclose(G(z), G(w_rel)) and np.allclose(abs(z), abs(w_rel)))}] "
      f"T3b same |z_i| but different relative phase: |.| equal, Gram differs "
      f"(||dG|| = {np.linalg.norm(G(z) - G(w_rel)):.2f})")

ev, U = np.linalg.eigh(G(z))
zr = U[:, -1] * np.sqrt(ev[-1])
c = np.vdot(zr, z) / abs(np.vdot(zr, z))
print(f"[{ok(np.allclose(zr * c, z))}] T3c z recovered from Gram up to a global phase")

# we check the Frobenius norm identity ||zz^H||_F = ||z||^2
print(f"[{ok(np.isclose(np.linalg.norm(G(z)), np.linalg.norm(z) ** 2))}] T4 ||zz^H||_F = ||z||^2")

# we verify the polarization identity for shifted Hermitian products
C, H, r = 4, 8, 3
y = rand_c(rng, C, H, H)
A = rand_c(rng, r, C)
B = rand_c(rng, r, C)
for d in [(0, 0), (1, 0), (0, 1)]:
    Ay = np.einsum("rc,chw->rhw", A, y)
    By_s = np.roll(np.einsum("rc,chw->rhw", B, y), (-d[0], -d[1]), axis=(1, 2))
    h = Ay * np.conj(By_s)
    KA = np.zeros((r, C, 3, 3), complex)
    KA[:, :, 1, 1] = A
    KB = np.zeros((r, C, 3, 3), complex)
    KB[:, :, 1 + d[0], 1 + d[1]] = B

    def sq(K):
        return np.abs(cconv(y, K)) ** 2
    re = (sq(KA + KB) - sq(KA - KB)) / 4
    im = (sq(KA + 1j * KB) - sq(KA - 1j * KB)) / 4
    err = max(np.abs(h.real - re).max(), np.abs(h.imag - im).max())
    print(f"[{ok(err < 1e-10)}] T5 lag {d}: Hermitian feature == linear comb. of |conv|^2, err {err:.1e}")

# we check that non-circularity is a degree-(2,2) Gram invariant
z = rand_c(rng, 50)
lhs = abs(np.sum(z ** 2)) ** 2
rhs = np.sum(np.outer(z, np.conj(z)) ** 2)
print(f"[{ok(np.isclose(lhs, rhs.real) and abs(rhs.imag) < 1e-8)}] T6 |sum z^2|^2 = sum (z_n conj z_m)^2")
