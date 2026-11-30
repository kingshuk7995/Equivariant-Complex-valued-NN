"""Extra figure cells for the "with plots" edition of the project notebook (build_notebook.py --plots).

Each entry: (anchor, cells). The cells are inserted right after the first code cell whose source contains
`anchor`. Colours follow one validated categorical palette (fixed slot order, never cycled), one
sequential blue ramp for magnitudes and a blue-grey-red diverging ramp for signed differences.
"""

STYLE = r'''
# ---- figure style for this edition: one palette, thin marks, recessive axes ----
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_br", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#c22e2f"])
mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 160, "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 10, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 9,
    "lines.linewidth": 2.0, "lines.markersize": 6, "text.color": INK, "axes.prop_cycle": mpl.cycler(color=SER),
})


def suptitle(fig, title, sub=None):
    "Title (and subtitle) above the plotting area; call after tight_layout / subplots_adjust."
    h = fig.get_figheight()
    top = max(ax.get_position().y1 for ax in fig.axes) + 0.42 / h      # clear the axes titles
    fig.text(0.01, top + (0.30 if sub else 0.0) / h, title, ha="left", va="bottom", fontsize=13.5, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, top + 0.06 / h, sub, ha="left", va="bottom", fontsize=9.5, color=INK2)


def spread(vals, gap):
    "Nudge label positions apart (keeps order), so direct labels never overlap."
    idx = np.argsort(vals); out = np.array(vals, float)
    for a, b in zip(idx[:-1], idx[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def amp_img(z, lo=1, hi=99.5):
    a = np.log1p(np.abs(np.asarray(z)))
    return np.clip((a - np.percentile(a, lo)) / (np.percentile(a, hi) - np.percentile(a, lo) + 1e-12), 0, 1)
'''

MSTAR_GALLERY = r'''
# Figure: one test chip per class, amplitude (log scale)
fig, axs = plt.subplots(2, 5, figsize=(13, 5.6))
for c, ax in enumerate(axs.flat):
    i = int(torch.nonzero(yte_m == c)[0])
    ax.imshow(amp_img(crop(Xte_m[i, 0])), cmap="gray")
    ax.set_title(MSTAR_CLASSES[c].replace("_", "-"), fontsize=10.5, loc="center")
    ax.axis("off")
plt.tight_layout(); fig.subplots_adjust(hspace=0.22)
suptitle(fig, "MSTAR: the ten vehicle classes", "single-look complex X-band chips, 15° depression angle, amplitude log(1+|z|), centre 96 × 96")
plt.show()
'''

BLUR_ANATOMY = r'''
# Figure: what motion blur does to a chip, and what each front-end makes of it
g = torch.Generator().manual_seed(7)
i0 = int(torch.nonzero(yte_m == MSTAR_CLASSES.index("T72"))[0])
chip = Xte_m[i0:i0 + 1]
blurred = phase_error(chip, random_phase_error(1, FULL, "quad", 8 * math.pi, g), 0)
x_b = crop(blurred)
focused = PGAFocus.pga1(PGAFocus.pga1(x_b, -2), -1)
canon_clean, canon_blur = AutofocusCanon.canon(crop(chip)), AutofocusCanon.canon(x_b)
panels = [(crop(chip), "clean chip"), (x_b, "quadratic 8π defocus (azimuth)"), (focused, "after PGA"),
          (canon_clean, "canonical form of the clean chip"), (canon_blur, "canonical form of the blurred chip")]
fig, axs = plt.subplots(1, 5, figsize=(15, 3.6))
for ax, (z, t) in zip(axs, panels):
    ax.imshow(amp_img(z[0, 0]), cmap="gray"); ax.set_title(t, fontsize=9.5, loc="center"); ax.axis("off")
plt.tight_layout()
suptitle(fig, "Platform-motion blur and the two autofocus front-ends",
         "PGA refocuses the image; the canonicaliser maps every blurred version to one canonical form, which is not the focused image")
plt.show()
'''

POLSF_FIG = r'''
# Figure: the PolSF scene and why the class names follow from the physics
ORDER = ["Water", "Urban", "Vegetation", "Mountain", "Bare soil"]            # slot order: fixed palette slots 1..5
CCOL = {c: SER[i] for i, c in enumerate(ORDER)}
lab_rgb = np.ones((PH, PW, 3))
for k, c in enumerate(POL_CLASSES, start=1):
    lab_rgb[POL_label == k] = mpl.colors.to_rgb(CCOL[c])
fig = plt.figure(figsize=(15, 5.2))
gsp = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 0.9, 0.9], wspace=0.3, top=0.86)
ax0, ax1 = fig.add_subplot(gsp[0]), fig.add_subplot(gsp[1])
ax0.imshow(P); ax0.set_title("Pauli composite", loc="center"); ax0.axis("off")
ax1.imshow(lab_rgb); ax1.set_title("ground truth (white: unlabelled)", loc="center"); ax1.axis("off")
ax1.legend(handles=[mpl.patches.Patch(color=CCOL[c], label=c) for c in ORDER], loc="lower left", fontsize=8.5,
           frameon=True, framealpha=0.9, edgecolor="none")
hv = POL_C[1].real / span
cos13 = np.cos(np.angle(POL_C[4]))
rng_ = np.random.default_rng(0)
for j, (vals, name, xl) in enumerate([(hv, "cross-pol share\nHV / span (volume)", (0, 0.5)),
                                       (cos13, "cos arg(HH·VV*)\n+1 surface, −1 double bounce", (-1.05, 1.05))]):
    ax = fig.add_subplot(gsp[2 + j])
    for r_, c in enumerate(ORDER):
        k = POL_CLASSES.index(c) + 1
        v = vals[POL_label == k]
        v = v[rng_.choice(len(v), size=min(4000, len(v)), replace=False)]
        parts = ax.violinplot(v, positions=[r_], vert=False, widths=0.8, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(CCOL[c]); b.set_edgecolor("white"); b.set_alpha(0.9)
        ax.plot([np.median(v)] * 2, [r_ - 0.3, r_ + 0.3], color=INK, lw=1.5)
    ax.set_yticks(range(len(ORDER)), ORDER if j == 0 else [""] * len(ORDER)); ax.set_xlim(*xl)
    ax.invert_yaxis(); ax.set_title(name, fontsize=9.5, loc="center"); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", pad=8)
suptitle(fig, "PolSF: AIRSAR San Francisco, L-band quad-pol",
         "water is surface scattering (HH and VV in phase, little HV); urban shows double bounce; vegetation has the most HV (volume)")
plt.show()
'''

MSTAR_FIG = r'''
# Figure: accuracy and Doppler robustness of every MSTAR model (100 % of the training chips)
FAM = lambda m: 0 if m.startswith("Real-Amp") else 1 if m.startswith("Real-ReIm") else 3 if m in ("P-Norm", "G-Norm/H0") else 2
FAM_NAMES = ["amplitude only", "[Re, Im] input", "invariant-first (exact phase invariance)", "fully complex LPS"]
ms_ = [m for m in ALL_MSTAR if (1.0, m) in gm]
ms_ = sorted(ms_, key=lambda m: mean(r["acc"] for r in gm[(1.0, m)]))
fig, axs = plt.subplots(1, 3, figsize=(15, 6.4), sharey=True, gridspec_kw={"wspace": 0.08, "top": 0.86, "bottom": 0.14})
for ax, (k, t) in zip(axs, [("acc", "clean accuracy"), ("phase_cons", "unchanged under a random global phase"),
                             ("dopp4_ax0_acc", "accuracy under a 4-bin Doppler ramp (axis 0)")]):
    for y_, m in enumerate(ms_):
        v = [100 * r[k] for r in gm[(1.0, m)]]
        ax.plot([0, mean(v)], [y_, y_], color=SER[FAM(m)], lw=6, solid_capstyle="round", alpha=0.95)
        ax.plot(v, [y_] * len(v), "o", ms=3.5, color="white", mec=SER[FAM(m)], mew=1.2)
        ax.text(max(v) + 2, y_, f"{mean(v):.1f}", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 112); ax.set_title(t, fontsize=10.5); ax.grid(axis="y", visible=False)
    ax.set_xlabel("%")
axs[0].set_yticks(range(len(ms_)), ms_)
fig.legend(handles=[mpl.lines.Line2D([], [], color=SER[i], lw=6, label=n) for i, n in enumerate(FAM_NAMES)],
           loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
suptitle(fig, "MSTAR target recognition: what each model buys", "bars: mean of 3 seeds; dots: individual seeds; sorted by clean accuracy")
plt.show()
'''

AF_FIG = r'''
# Figure 1: heat map of accuracy under every motion error (100 % data, axis 0)
order = ["Real-Amp", "Real-ReIm", "P-Norm", "Inv-Herm", "Inv-Coh", "Fuse-AmpCoh", "Inv-Coh+dopaug", "Inv-Coh+dcanon",
         "Real-Amp+defaug", "Real-ReIm+defaug", "Real-Amp+afcanon", "Inv-Coh+afcanon", "Fuse-AmpCoh+afcanon", "Real-Amp+pga"]
order = [m for m in order if (1.0, m) in ga]
cols_ = ["clean"] + tests
fig, axs = plt.subplots(1, 2, figsize=(15, 6.6), sharey=True, gridspec_kw={"wspace": 0.05, "top": 0.86, "bottom": 0.12})
for ax, axis_ in zip(axs, (0, 1)):
    M_ = np.array([[mean_acc(m, "acc")] + [mean_acc(m, f"{t}_ax{axis_}_acc") for t in tests] for m in order])
    im = ax.imshow(M_, cmap=SEQ, vmin=20, vmax=95, aspect="auto")
    for (r_, c_), v in np.ndenumerate(M_):
        ax.text(c_, r_, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="white" if v > 70 else INK)
    ax.set_xticks(range(len(cols_)), [c.replace("pi", "π") for c in cols_], rotation=30, ha="right")
    ax.set_title(f"error along image axis {axis_}" + ("  (azimuth, most likely)" if axis_ == 0 else ""), fontsize=10.5)
    ax.grid(False); ax.spines[:].set_visible(False)
    for b in (2.5, 7.5, 9.5):
        ax.axhline(b, color="white", lw=3)
axs[0].set_yticks(range(len(order)), order)
fig.colorbar(im, ax=axs, shrink=0.7, pad=0.01, label="accuracy (%)")
suptitle(fig, "Motion blur on MSTAR: accuracy under every phase-error family",
         "blur applied to the full 128 × 128 chip before the 96 × 96 crop; 100 % training data; mean of 3 seeds")
plt.show()

# Figure 2: the four strategies, with seed spread (both data sizes, axis 0)
show_ = [("Real-Amp", "no defence"), ("Inv-Coh", "phase-aware, no autofocus"), ("Real-Amp+defaug", "trained on blur"),
         ("Real-Amp+afcanon", "autofocus canonicaliser"), ("Real-Amp+pga", "classical autofocus (PGA)")]
xs = np.arange(len(cols_))
fig, axs = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True, gridspec_kw={"wspace": 0.06, "top": 0.84, "bottom": 0.15})
for ax, frac in zip(axs, (1.0, 0.2)):
    ends = {}
    for i, (m, lab) in enumerate(show_):
        if (frac, m) not in ga:
            continue
        rr = ga[(frac, m)]
        mu = np.array([100 * mean(r["acc"] for r in rr)] + [100 * mean(r[f"{t}_ax0_acc"] for r in rr) for t in tests])
        sd = np.array([100 * stdev([r["acc"] for r in rr])] + [100 * stdev([r[f"{t}_ax0_acc"] for r in rr]) for t in tests]) if len(rr) > 1 else 0 * mu
        ax.fill_between(xs, mu - sd, mu + sd, color=SER[i], alpha=0.15, lw=0)
        ax.plot(xs, mu, "-o", color=SER[i], mec="white", mew=1.5, label=lab)
        ends[lab] = mu[-1]
    for (lab, y0), y1 in zip(ends.items(), spread(list(ends.values()), 2.6)):
        ax.text(xs[-1] + 0.15, y1, lab, va="center", fontsize=8.5, color=INK)
    ax.set_xticks(xs, [c.replace("pi", "π") for c in cols_], rotation=30, ha="right")
    ax.set_xlim(-0.3, len(cols_) + 1.9); ax.set_title(f"{int(100 * frac)} % of the training chips", fontsize=10.5)
axs[0].set_ylabel("accuracy (%)"); axs[0].legend(loc="lower left")
suptitle(fig, "Four ways to deal with motion blur", "error along image axis 0; line: mean of 3 seeds, band: ± 1 std")
plt.show()
'''

S1_FIG = r'''
# Figure: S1SLC per-class recall (random split) and accuracy per held-out city
if RS:
    ms_ = [m for m in S1_MODELS if ("rand", m) in gs]
    R_ = np.array([[100 * mean(r["recall"].get(c, np.nan) for r in gs[("rand", m)]) for c in S1_CLASSES] for m in ms_])
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.35, "top": 0.82, "bottom": 0.12})
    im = axs[0].imshow(R_, cmap=SEQ, vmin=50, vmax=100, aspect="auto")
    for (r_, c_), v in np.ndenumerate(R_):
        axs[0].text(c_, r_, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 85 else INK)
    names = {"AG": "agri-\nculture", "FR": "forest", "HD": "high-\ndensity", "HR": "high-\nrise", "LD": "low-\ndensity", "IR": "indus-\ntrial", "WR": "water"}
    axs[0].set_xticks(range(7), [names[c] for c in S1_CLASSES], fontsize=8.5); axs[0].set_yticks(range(len(ms_)), ms_)
    axs[0].grid(False); axs[0].spines[:].set_visible(False); axs[0].set_title("recall per class (random split, %)")
    fig.colorbar(im, ax=axs[0], shrink=0.8, pad=0.01)
    loco_ = sorted({r["split"] for r in RS if r["split"].startswith("loco")})
    city_ = {r["split"]: r["test_city"] for r in RS if r["split"] in loco_}
    for i, m in enumerate(ms_):
        v = [100 * gs[(s, m)][0]["acc"] for s in loco_ if (s, m) in gs]
        axs[1].plot(np.arange(len(v)) + (i - 2) * 0.09, v, "o", ms=8, color=SER[i], mec="white", mew=1.2, label=m)
    axs[1].set_xticks(range(len(loco_)), [f"test {city_[s]}" for s in loco_]); axs[1].set_ylabel("accuracy (%)")
    axs[1].set_xlim(-0.5, len(loco_) - 0.5); axs[1].grid(axis="x", visible=False)
    axs[1].set_title("accuracy on a held-out city (one run each)"); axs[1].legend(fontsize=8, loc="lower right")
    suptitle(fig, "S1SLC_CVDL (Sentinel-1, HH + HV): all models within about one point",
             "for reflection-symmetric scenes the HH–HV correlation is ≈ 0, so dual-pol cross-channel phase carries little information")
    plt.show()
'''

POLSF_RES_FIG = r'''
# Figure: PolSF, the gain from the polarimetric phase, seed by seed
if RP:
    feats_ = list(POL_FEATS)
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1, 1, 1.25], "wspace": 0.55, "top": 0.82, "bottom": 0.16})
    for ax, npc in zip(axs[:2], (100, 1000)):
        seeds_ = sorted({s for (k, n, s) in by if n == npc})
        for s in seeds_:
            ax.plot(range(len(feats_)), [100 * by[(k, npc, s)]["oa"] for k in feats_], color="#bdbdbd", lw=1.2, marker="o", ms=3.5)
        mu = [100 * mean(by[(k, npc, s)]["oa"] for s in seeds_) for k in feats_]
        ax.plot(range(len(feats_)), mu, color=SER[0], lw=2.5, marker="o", ms=7, mec="white", mew=1.5, label="mean")
        for x_, v in enumerate(mu):
            ax.text(x_, v + 0.35, f"{v:.1f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(feats_)), ["powers", "+ |coherence|", "+ HH–VV\nphase", "+ all\nphases"])
        ax.set_title(f"{npc} training patches per class"); ax.set_ylabel("overall accuracy (%)")
        ax.legend(handles=[mpl.lines.Line2D([], [], color="#bdbdbd", lw=1.2, label="one seed (split + init)"),
                           mpl.lines.Line2D([], [], color=SER[0], lw=2.5, label="mean of 5 seeds")], loc="lower right")
    D_ = np.array([[100 * (mean(r["recall"][c] for r in gp[(100, k)]) - mean(r["recall"][c] for r in gp[(100, "Pow")]))
                    for c in POL_CLASSES] for k in feats_[1:]])
    im = axs[2].imshow(D_, cmap=DIV, vmin=-15, vmax=15, aspect="auto")
    for (r_, c_), v in np.ndenumerate(D_):
        axs[2].text(c_, r_, f"{v:+.1f}", ha="center", va="center", fontsize=9, color=INK)
    axs[2].set_xticks(range(5), POL_CLASSES, rotation=20); axs[2].set_yticks(range(3), ["+ |coherence|", "+ HH–VV phase", "+ all phases"])
    axs[2].grid(False); axs[2].spines[:].set_visible(False); axs[2].set_title("recall change vs powers only (100/class, points)")
    fig.colorbar(im, ax=axs[2], shrink=0.8, pad=0.01)
    suptitle(fig, "PolSF quad-pol: adding the polarimetric phase helps on every seed",
             "coherence magnitudes alone add little; the HH–VV phase gives most of the gain; mountain and vegetation gain most")
    plt.show()
'''

CELLS = [
    ("def ms(v)", [STYLE]),
    ('print(f"MSTAR: train', [MSTAR_GALLERY, BLUR_ANATOMY]),
    ("decode_stk(raw).reshape", [POLSF_FIG]),
    ('RM = rows("mstar_eval")', [MSTAR_FIG]),
    ("def mean_acc", [AF_FIG]),
    ('RS = rows("s1")', [S1_FIG]),
    ('RP = rows("polsf")', [POLSF_RES_FIG]),
]
