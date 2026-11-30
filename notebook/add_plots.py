"""Make notebook/sar_cvnn_project_executed_with_plots.ipynb without re-running the experiments.

Takes the executed notebook (outputs from the Kaggle run), runs only the cells the figures need (imports,
model code, MSTAR cache, PolSF decoding, result tables; no GPU workers, S1SLC patches memory-mapped),
renders the figure cells of plot_cells.py, and inserts them with their image outputs after their anchors.

  ECVNN_INPUT=notebook/local_inputs_kg ECVNN_WORK=notebook/kaggle_build/run1 uv run python notebook/add_plots.py
"""
import base64
import contextlib
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nbformat  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_cells import CELLS as PLOT_CELLS  # noqa: E402

src = nbformat.read(os.path.join(HERE, "sar_cvnn_project.ipynb"), as_version=4)
done = nbformat.read(os.path.join(HERE, "sar_cvnn_project_executed.ipynb"), as_version=4)
assert [c.source for c in src.cells] == [c.source for c in done.cells], "executed notebook is out of date"

SKIP = ("ctx = mp.get_context",)          # the cell that starts the GPU workers
ns = {"__name__": "__main__"}
plt.show = lambda *a, **k: None
for c in src.cells:
    if c.cell_type != "code" or any(s in c.source for s in SKIP):
        continue
    code = c.source.replace('mmap_mode="r" if QUICK else None', 'mmap_mode="r"')
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, "<cell>", "exec"), ns)
    plt.close("all")
print("notebook state rebuilt")


def render(code):
    plt.close("all")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "<plot>", "exec"), ns)
    outputs = []
    for num in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(num).savefig(buf, format="png", bbox_inches="tight", dpi=120)
        outputs.append(nbformat.v4.new_output("display_data", data={
            "image/png": base64.b64encode(buf.getvalue()).decode(), "text/plain": "<Figure>"}))
    plt.close("all")
    if out.getvalue().strip():
        outputs.insert(0, nbformat.v4.new_output("stream", name="stdout", text=out.getvalue()))
    return outputs


rendered = []                                  # render in notebook order (the style cell comes first)
for anchor, extra in PLOT_CELLS:
    new = []
    for e in extra:
        cell = nbformat.v4.new_code_cell(e.strip("\n"))
        cell.outputs = render(e)
        new.append(cell)
        print(f"  figure cell after '{anchor}': {sum(o.output_type == 'display_data' for o in cell.outputs)} image(s)")
    rendered.append((anchor, new))
cells = list(done.cells)
for anchor, new in reversed(rendered):         # insert from the end so earlier anchors keep their positions
    i = next(j for j, c in enumerate(cells) if c.cell_type == "code" and anchor in c.source)
    cells[i + 1:i + 1] = new
done.cells = cells
for k, c in enumerate(done.cells):
    if c.cell_type == "code":
        c.execution_count = None
out = os.path.join(HERE, "sar_cvnn_project_executed_with_plots.ipynb")
nbformat.write(done, out)
print("wrote", out)
