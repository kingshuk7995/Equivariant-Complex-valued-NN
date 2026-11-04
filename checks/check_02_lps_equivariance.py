"""Check 02: shift- and phase-equivariance of a toy LPS block, per design choice.

For every variant we measure, over random (untrained) models and random inputs:
  * shift error  : ||F(T_s x) - T_s F(x)|| / ||F(x)||   (circular shift s, 1..9 px)
  * phase error  : ||F(e^{jphi} x) - e^{jphi} F(x)|| / ||F(x)||
  * sel. flips   : fraction of inputs whose selected polyphase index changes
                   under the phase rotation.
Output F = PU o PD (+ LPF), at full resolution.

Run: uv run --no-project --with numpy python checks/check_02_lps_equivariance.py
"""

import numpy as np

from toy_lps import LPSBlock, rand_c

VARIANTS = [
    # name,                          kwargs
    ("Norm (paper)",                 dict(proj="norm")),
    ("PolyDec (paper)",              dict(proj="polydec")),
    ("MLP (paper)",                  dict(proj="mlp")),
    ("MSoftmax (paper)",             dict(proj="msoftmax")),
    ("Hermitian, circular lags",     dict(proj="hermitian")),
    ("Hermitian, zero-padded lags",  dict(proj="hermitian", circular=False)),
    ("Norm + conv bias",             dict(proj="norm", bias=True)),
    ("Hermitian + conv bias",        dict(proj="hermitian", bias=True)),
    ("Hermitian + Trabelsi BN(eval)", dict(proj="hermitian", norm="bn")),
    ("Hermitian + magnitude norm",   dict(proj="hermitian", norm="mag")),
]

PHIS = [np.pi / 4, np.pi / 2, np.pi, 2.0]


def rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


def run(n_models=6, n_inputs=12, H=32, seed=0):
    rows = []
    for name, kw in VARIANTS:
        se, pe, flips, total = [], [], 0, 0
        for m in range(n_models):
            rng = np.random.default_rng(seed + 1000 * m)
            net = LPSBlock(rng, **kw)
            for _ in range(n_inputs):
                x = rand_c(rng, 3, H, H)
                out = net(x)
                s = tuple(rng.integers(1, 10, size=2))
                outs = net(np.roll(x, s, axis=(1, 2)))
                se.append(rel(outs["up"], np.roll(out["up"], s, axis=(1, 2))))
                for phi in PHIS:
                    r = np.exp(1j * phi)
                    outp = net(r * x)
                    pe.append(rel(outp["up"], r * out["up"]))
                    flips += outp["k"] != out["k"]
                    total += 1
        rows.append((name, np.max(se), np.median(pe), np.max(pe), flips / total))
    return rows


if __name__ == "__main__":
    rows = run()
    print(f"{'variant':32s} {'max shift err':>14s} {'median ph err':>14s} {'max ph err':>11s} {'sel flips':>10s}")
    for name, s, pm, px, f in rows:
        print(f"{name:32s} {s:14.2e} {pm:14.2e} {px:11.2e} {f:10.1%}")
