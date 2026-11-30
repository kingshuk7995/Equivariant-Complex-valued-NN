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
for name, code in [("mstar_gallery", MSTAR_GALLERY), ("blur_anatomy", BLUR_ANATOMY), ("polsf_scene", POLSF_FIG), ("af_heatmap", AF_FIG)]:
    plt.close("all")
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code, ns)
    for k, num in enumerate(plt.get_fignums()):
        f = os.path.join(OUT, f"{name}{'' if k == 0 else k + 1}.png")
        plt.figure(num).savefig(f, dpi=200, bbox_inches="tight", facecolor="white")
        print("wrote", f)
