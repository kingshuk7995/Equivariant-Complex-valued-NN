"""Item 1b: data-only diagnostics on real ALOS-2 SLC tiles (no model, no training).

For each tile set (polsf with labels, alos_ae without), on the calibrated complex data
[HH, (HV+VH)/2, VV]:

  * circularity  kappa^ = |sum z^2| / sum |z|^2, per tile and channel, and per (tile, class)
    region with >= 200 labelled pixels (PolSF);
  * its finite-sample NULL from phase-randomised surrogates: random phase per 2-D frequency,
    which keeps the tile's power spectrum (hence its spatial correlation / N_eff) but makes
    it exactly circular. Exact rank test: significant iff kappa^ > max of S surrogates
    (p = 1/(S+1) = 0.05 for S = 19);
  * all kappa^ statistics twice: on the data as stored, and after removing each tile's own
    frequency estimate (a Doppler offset rotates E[z^2] across pixels and hides
    non-circularity from a pooled estimate);
  * N_eff = N / sum_{|lag| <= 8} |rho(lag)|^2 from the measured 2-D autocorrelation, and
    the theory floor sqrt(pi / (2 N_eff)) for comparison with the surrogate null;
  * coherence ratio rho_a = |R_a(1)| / R(0) along azimuth (rows) and range (cols), channel-summed;
  * per-tile frequency (Doppler) estimate f_a = -arg R_a(1) / 2pi [cycles/sample] and the
    grid index k~_a = round(64 f_a); mean 2-D power spectrum and its centroid.

These decide (a) whether the real classes are non-circular at all (E0's prediction) and
(b) whether the Doppler workstream has anything to remove (centroid ~ 0? rho small?).

Restartable: each tile set's output is skipped if results/diagnostics_<kind>.json exists.
Usage:  uv run python experiments/realdata/diagnostics.py [--surrogates 19]
"""

import argparse
import json
import math

import numpy as np
import torch

from common import POLSF_CLASSES, RES, load_tiles, to3

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def kappa(z, mask=None):
    """z (..., H, W) complex; kappa over the masked pixels, per leading index."""
    if mask is None:
        return (z ** 2).sum((-2, -1)).abs() / (z.abs() ** 2).sum((-2, -1)).clamp_min(1e-30)
    m = mask.to(z.real.dtype)
    return ((z ** 2) * m).sum((-2, -1)).abs() / ((z.abs() ** 2) * m).sum((-2, -1)).clamp_min(1e-30)


def surrogate(z, g):
    Z = torch.fft.fft2(z)
    th = torch.rand(Z.shape, generator=g, device=z.device) * 2 * math.pi
    return torch.fft.ifft2(Z * torch.polar(torch.ones_like(th), th))


def n_eff(z, maxlag=8):
    P = torch.fft.fft2(z).abs() ** 2
    acf = torch.fft.ifft2(P).real  # circular autocorrelation, lag (0,0) at [0,0]
    rho = acf / acf[..., :1, :1]
    H, W = z.shape[-2:]
    lags = torch.cat([torch.arange(0, maxlag + 1), torch.arange(H - maxlag, H)]).to(z.device)
    r = rho.index_select(-2, lags).index_select(-1, lags)
    return H * W / (r ** 2).sum((-2, -1))


def coherence_doppler(z):
    """z (n, C, H, W) -> rho_az, rho_rg, f_az, f_rg (n,)."""
    p0 = (z.abs() ** 2).sum((1, 2, 3))
    out = {}
    for name, ax in (("az", 2), ("rg", 3)):
        R = (z * torch.conj(torch.roll(z, -1, ax))).sum((1, 2, 3))
        out["rho_" + name] = (R.abs() / p0).cpu().numpy()
        out["f_" + name] = (-torch.angle(R) / (2 * math.pi)).cpu().numpy()
    return out


def q(a, ps=(5, 25, 50, 75, 95)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {f"p{p}": float(np.percentile(a, p)) for p in ps} if len(a) else {}


def demodulate(X, f_az, f_rg, rho_az=None, rho_rg=None, gate=0.0):
    """Remove each tile's own (continuous) frequency estimate. A Doppler offset rotates the
    pseudo-covariance E[z^2] from pixel to pixel, so a non-circular region looks circular
    to the pooled kappa^ unless the offset is removed first. Coherence gate: an axis is only
    demodulated where rho_a > gate (on incoherent axes the estimate is noise, and removing it
    scrambles the phases — the instability of proposal section 6.5)."""
    if rho_az is not None:
        f_az = np.where(rho_az > gate, f_az, 0.0)
        f_rg = np.where(rho_rg > gate, f_rg, 0.0)
    n = torch.arange(X.shape[-2], device=X.device, dtype=torch.float32)
    m = torch.arange(X.shape[-1], device=X.device, dtype=torch.float32)
    fa = torch.as_tensor(f_az, device=X.device, dtype=torch.float32)[:, None, None, None]
    fr = torch.as_tensor(f_rg, device=X.device, dtype=torch.float32)[:, None, None, None]
    ph = -2 * math.pi * (fa * n[None, None, :, None] + fr * m[None, None, None, :])
    return X * torch.polar(torch.ones_like(ph), ph)


def kappa_block(X, Y, S, g):
    """Per-tile and per-(tile, class) kappa^ with an exact rank test against S
    phase-randomised surrogates: significant iff kappa^ > max(surrogates), p = 1/(S+1)."""
    n = X.shape[0]
    k_tile = torch.empty(n, 3, device=DEV)
    k_null = torch.empty(n, 3, S, device=DEV)
    region = []   # (tile, class, channel, kappa, null_max, null_mean, npix)
    for i0 in range(0, n, 128):
        z = X[i0:i0 + 128]
        sur = torch.stack([surrogate(z, g) for _ in range(S)], -3)     # (b, 3, S, H, W)
        k_tile[i0:i0 + 128] = kappa(z)
        k_null[i0:i0 + 128] = kappa(sur)
        if Y is not None:
            yb = torch.as_tensor(np.asarray(Y[i0:i0 + 128]).astype(np.int64), device=DEV)
            for c in range(1, 7):
                m = yb == c
                cnt = m.sum((1, 2))
                for b in torch.nonzero(cnt >= 200).flatten().tolist():
                    kr = kappa(z[b], m[b])                       # (3,)
                    kn = kappa(sur[b], m[b])                     # (3, S)
                    for ch in range(3):
                        region.append((i0 + b, c, ch, kr[ch].item(), kn[ch].max().item(),
                                       kn[ch].mean().item(), int(cnt[b].item())))
    kmax = k_null.max(-1).values
    sig = (k_tile > kmax).float()
    out = {"tile": {"median": k_tile.median().item(), "null_median": k_null.median().item(),
                    "frac_significant": sig.mean().item(),
                    "per_channel_frac_significant": sig.mean(0).tolist()}}
    per = {}
    reg = np.array(region)
    if Y is not None and len(reg):
        for c in range(1, 7):
            r = reg[reg[:, 1] == c]
            if len(r) == 0:
                continue
            per[POLSF_CLASSES[c]] = {
                "regions": int(len(r) / 3), "median_kappa": float(np.median(r[:, 3])),
                "median_null_mean": float(np.median(r[:, 5])),
                "median_excess_over_null_max": float(np.median(r[:, 3] - r[:, 4])),
                "frac_significant": float((r[:, 3] > r[:, 4]).mean()),
                "per_channel_frac_significant": [float((r[r[:, 2] == ch][:, 3] > r[r[:, 2] == ch][:, 4]).mean())
                                                 for ch in range(3)]}
        out["per_class_region"] = per
    arrays = {"kappa": k_tile.cpu().numpy(), "null_max": kmax.cpu().numpy(),
              "null_mean": k_null.mean(-1).cpu().numpy()}
    return out, arrays, reg


def run(kind, S, gate):
    X4, Y = load_tiles(kind)
    X = torch.as_tensor(to3(np.asarray(X4))).to(DEV)            # (n, 3, 64, 64)
    n = X.shape[0]
    g = torch.Generator(device=DEV).manual_seed(0)

    cd = coherence_doppler(X)
    ne = torch.cat([n_eff(X[i:i + 256]) for i in range(0, n, 256)])
    summ = {"kind": kind, "n_tiles": n, "surrogates": S, "p_value": 1 / (S + 1),
            "n_eff": q(ne.flatten().cpu().numpy()),
            "theory_floor_at_median_n_eff": math.sqrt(math.pi / (2 * ne.median().item())),
            "rho_az": q(cd["rho_az"]), "rho_rg": q(cd["rho_rg"]),
            "frac_rho_below": {str(t): {"az": float((cd["rho_az"] < t).mean()), "rg": float((cd["rho_rg"] < t).mean())}
                               for t in (0.1, 0.2, 0.3)},
            "f_az_cycles_per_sample": q(cd["f_az"]), "f_rg_cycles_per_sample": q(cd["f_rg"]),
            "k_tilde_az_hist": np.bincount((np.round(64 * cd["f_az"]).astype(int) + 32) % 64, minlength=64).tolist(),
            "k_tilde_rg_hist": np.bincount((np.round(64 * cd["f_rg"]).astype(int) + 32) % 64, minlength=64).tolist()}

    arrays = {"n_eff": ne.cpu().numpy(), **cd}
    summ["demod_gate"] = gate
    summ["frac_demodulated"] = {"az": float((cd["rho_az"] > gate).mean()), "rg": float((cd["rho_rg"] > gate).mean())}
    Xd = demodulate(X, cd["f_az"], cd["f_rg"], cd["rho_az"], cd["rho_rg"], gate)
    for variant, Xv in (("raw", X), ("demod", Xd)):
        out, arr, reg = kappa_block(Xv, Y, S, g)
        summ["kappa_" + variant] = out
        arrays.update({f"{k}_{variant}": v for k, v in arr.items()})
        if len(reg):
            np.save(RES / f"kappa_regions_{kind}_{variant}.npy", reg)

    P = (torch.fft.fft2(X).abs() ** 2).mean(0).cpu().numpy()                # (3, 64, 64)
    np.save(RES / f"mean_spectrum_{kind}.npy", P)
    f = np.fft.fftfreq(64)
    for name, ax in (("az", 1), ("rg", 2)):
        prof = P.sum(axis=(0, 3 - ax))       # power vs frequency along that axis
        summ[f"mean_spectrum_centroid_{name}"] = float(np.angle((prof * np.exp(2j * np.pi * f)).sum()) / (2 * np.pi))

    np.savez(RES / f"diag_tiles_{kind}.npz", **arrays)
    (RES / f"diagnostics_{kind}.json").write_text(json.dumps(summ, indent=1))
    return summ


def to_md(s):
    pct = f"{100 * s['p_value']:.0f} %"
    L = [f"### {s['kind']} ({s['n_tiles']} tiles, {s['surrogates']} surrogates per tile, rank test p = {s['p_value']:.3f})", "",
         f"- N_eff median {s['n_eff'].get('p50', float('nan')):.0f} of 4096 → theory floor "
         f"{s['theory_floor_at_median_n_eff']:.4f}",
         f"- coherence ratio ρ_az median {s['rho_az'].get('p50', float('nan')):.3f}, "
         f"ρ_rg median {s['rho_rg'].get('p50', float('nan')):.3f}; "
         f"ρ < 0.2 in {100 * s['frac_rho_below']['0.2']['az']:.1f} % (az) / {100 * s['frac_rho_below']['0.2']['rg']:.1f} % (rg) of tiles",
         f"- per-tile frequency estimate f_az median {s['f_az_cycles_per_sample'].get('p50', float('nan')):+.4f}, "
         f"IQR [{s['f_az_cycles_per_sample'].get('p25', float('nan')):+.4f}, {s['f_az_cycles_per_sample'].get('p75', float('nan')):+.4f}] "
         f"cycles/sample (1 grid bin = 0.0156); f_rg median {s['f_rg_cycles_per_sample'].get('p50', float('nan')):+.4f}",
         f"- mean-spectrum centroid: az {s['mean_spectrum_centroid_az']:+.4f}, rg {s['mean_spectrum_centroid_rg']:+.4f} cycles/sample",
         ""]
    L.insert(-1, f"- demodulation gate ρ > {s['demod_gate']}: applied on {100 * s['frac_demodulated']['az']:.1f} % (az) / "
                 f"{100 * s['frac_demodulated']['rg']:.1f} % (rg) of tiles")
    for variant, title in (("raw", "as stored"),
                           ("demod", "after removing each tile's frequency estimate (gated)")):
        k = s["kappa_" + variant]
        L += [f"**Circularity, {title}.** κ̂ per tile median {k['tile']['median']:.4f} (null median "
              f"{k['tile']['null_median']:.4f}); significant in {100 * k['tile']['frac_significant']:.1f} % of "
              f"(tile, channel) pairs ({pct} expected if circular); HH/HV/VV: "
              + " / ".join(f"{100 * v:.1f} %" for v in k["tile"]["per_channel_frac_significant"]), ""]
        if k.get("per_class_region"):
            L += ["| class | regions ≥ 200 px | median κ̂ | median null | median κ̂ − null max | significant | HH / HV / VV significant |",
                  "|---|---|---|---|---|---|---|"]
            for c, v in k["per_class_region"].items():
                L.append(f"| {c} | {v['regions']} | {v['median_kappa']:.4f} | {v['median_null_mean']:.4f} | "
                         f"{v['median_excess_over_null_max']:+.4f} | {100 * v['frac_significant']:.1f} % | "
                         + " / ".join(f"{100 * x:.0f} %" for x in v["per_channel_frac_significant"]) + " |")
            L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrogates", type=int, default=19)
    ap.add_argument("--demod-gate", type=float, default=0.2,
                    help="demodulate an axis only where its coherence ratio exceeds this")
    ap.add_argument("--kinds", nargs="+", default=["polsf", "alos_ae"])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    md = ["## Item 1b — data diagnostics", ""]
    for kind in a.kinds:
        p = RES / f"diagnostics_{kind}.json"
        if p.exists():
            print(f"diagnostics {kind}: done (delete {p.name} to recompute)")
            s = json.loads(p.read_text())
        else:
            print(f"diagnostics {kind}: computing ...", flush=True)
            s = run(kind, a.surrogates, a.demod_gate)
        md.append(to_md(s))
    (RES / "diagnostics.md").write_text("\n".join(md))
    print((RES / "diagnostics.md").read_text())


if __name__ == "__main__":
    main()
