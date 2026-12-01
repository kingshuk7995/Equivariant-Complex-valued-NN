"""Slide images for the presentation: the notebook's figure code without titles (the slide carries the title).
  ECVNN_INPUT=notebook/local_inputs_kg ECVNN_WORK=notebook/kaggle_build/run1 uv run python presentation/render_slide_images.py
"""
import contextlib, io, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "notebook"))
from plot_cells import CELLS as PLOT_CELLS, STYLE, MSTAR_GALLERY, BLUR_ANATOMY, POLSF_FIG, AF_FIG

src = nbformat.read(os.path.join(ROOT, "notebook", "sar_cvnn_project.ipynb"), as_version=4)
ns = {"__name__": "__main__"}
plt.show = lambda *a, **k: None
for c in src.cells:
    if c.cell_type != "code" or "ctx = mp.get_context" in c.source:
        continue
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(c.source.replace('mmap_mode="r" if QUICK else None', 'mmap_mode="r"'), "<cell>", "exec"), ns)
    plt.close("all")
exec(STYLE, ns)
ns["suptitle"] = lambda *a, **k: None
OUT = os.path.join(ROOT, "presentation", "img")
AMP_PHASE = r"""
i0 = int(torch.nonzero(yte_m == MSTAR_CLASSES.index("T72"))[0])
z = crop(Xte_m[i0, 0])
fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].imshow(amp_img(z), cmap="gray"); axs[0].set_title("amplitude  log(1+|z|)", loc="center")
axs[1].imshow(np.angle(np.asarray(z)), cmap="twilight"); axs[1].set_title("phase  arg z", loc="center")
for a in axs: a.axis("off")
plt.tight_layout()
"""
POLSF_MAPS = r"""
ORDER = ["Water", "Urban", "Vegetation", "Mountain", "Bare soil"]
CCOL = {c: SER[i] for i, c in enumerate(ORDER)}
lab_rgb = np.ones((PH, PW, 3))
for k, c in enumerate(POL_CLASSES, start=1):
    lab_rgb[POL_label == k] = mpl.colors.to_rgb(CCOL[c])
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
axs[0].imshow(P); axs[0].set_title("Pauli composite (HH−VV, HV, HH+VV)", loc="center")
axs[1].imshow(lab_rgb); axs[1].set_title("land-cover classes", loc="center")
axs[1].legend(handles=[mpl.patches.Patch(color=CCOL[c], label=c) for c in ORDER], loc="lower left", fontsize=8.5, frameon=True, framealpha=0.9, edgecolor="none")
for a in axs: a.axis("off")
plt.tight_layout()
"""
for name, code in [("amp_phase", AMP_PHASE), ("polsf_maps", POLSF_MAPS), ("mstar_gallery", MSTAR_GALLERY), ("blur_anatomy", BLUR_ANATOMY), ("polsf_scene", POLSF_FIG), ("af_heatmap", AF_FIG)]:
    plt.close("all")
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code, ns)
    for k, num in enumerate(plt.get_fignums()):
        f = os.path.join(OUT, f"{name}{'' if k == 0 else k + 1}.png")
        plt.figure(num).savefig(f, dpi=200, bbox_inches="tight", facecolor="white")
        print("wrote", f)
