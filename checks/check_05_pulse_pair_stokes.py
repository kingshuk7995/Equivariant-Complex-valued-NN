"""Check 05: signal-processing interpretation claims.

  P1  Pulse-pair sign: with R(d) = sum z[n] conj(z[n+d]), omega_hat = -arg R(1).
  P2  R(d) is invariant to global phase, but NOT to a phase ramp e^{j w0 n}
      (it shifts omega_hat by w0) -> the layer is not invariant to Doppler /
      frequency offsets, only to constant phase.
  P3  Inside the selector the lag acts on a POLYPHASE component (stride 2), so
      lag 1 there = lag 2 on the parent grid: the estimate is 2*omega wrapped,
      i.e. it aliases for |omega| > pi/2.
  S1  Stokes parameters from the Gram entries of a Jones vector, S0^2 = S1^2+S2^2+S3^2
      for a pure state, and global-phase invariance.
  S2  Hopf map S^3 -> S^2: e^{j phi} E maps to the same Poincare-sphere point.

Run: uv run --no-project --with numpy python checks/check_05_pulse_pair_stokes.py
"""

import numpy as np

rng = np.random.default_rng(5)
n = np.arange(4096)


def R(z, d):
    return np.sum(z[:-d] * np.conj(z[d:]))


# P1 / P2 / P3 ------------------------------------------------------------
print("omega_true | -arg R(1) | after e^{j phi} | with ramp w0=0.3 | on polyphase comp. (/2)")
for w in (-2.5, -1.0, 0.2, 1.0, 1.4, 2.0, 2.8):
    z = np.exp(1j * w * n) + 0.3 * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))
    est = -np.angle(R(z, 1))
    est_rot = -np.angle(R(np.exp(1j * 1.1) * z, 1))
    est_ramp = -np.angle(R(z * np.exp(1j * 0.3 * n), 1))
    est_poly = -np.angle(R(z[::2], 1)) / 2
    print(f"  {w:6.2f}   | {est:8.3f}  | {est_rot:8.3f}        | {est_ramp:8.3f}         | {est_poly:8.3f}"
          + ("   <- aliased" if abs(w) > np.pi / 2 else ""))

# S1 / S2 -----------------------------------------------------------------
E = rng.standard_normal(2) + 1j * rng.standard_normal(2)
E /= np.linalg.norm(E)


def stokes(E):
    Ex, Ey = E
    return np.array([abs(Ex) ** 2 + abs(Ey) ** 2, abs(Ex) ** 2 - abs(Ey) ** 2,
                     2 * np.real(Ex * np.conj(Ey)), 2 * np.imag(Ex * np.conj(Ey))])


S = stokes(E)
print(f"S1 pure state: S0^2 - (S1^2+S2^2+S3^2) = {S[0]**2 - np.sum(S[1:]**2):.1e}")
print(f"S2 Hopf: max |S(e^jphi E) - S(E)| over 100 phases = "
      f"{max(np.abs(stokes(np.exp(1j*p)*E) - S).max() for p in rng.uniform(0, 6.3, 100)):.1e}; "
      f"point on unit sphere: |S[1:]| = {np.linalg.norm(S[1:]):.6f}")
