import glob
import os
import shutil
import subprocess
import sys

SHARD, NSHARDS, STEPS, MAX_HOURS = 0, 3, 3000, 10.5
GRID = "base"

W = "/kaggle/working"
code = os.path.join(W, "code")
os.makedirs(os.path.join(code, "train"), exist_ok=True)
os.makedirs(os.path.join(code, "experiments", "mstar"), exist_ok=True)


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        sys.exit(f"{name} not found under /kaggle/input")
    return hits[0]


shutil.copy(find("models.py"), os.path.join(code, "train", "models.py"))
shutil.copy(find("mstar.py"), os.path.join(code, "experiments", "mstar", "mstar.py"))

out = os.path.join(W, "results")
os.makedirs(out, exist_ok=True)
for prev in glob.glob("/kaggle/input/**/results/results.jsonl", recursive=True):  # we reuse outputs from earlier sessions
    pdir = os.path.dirname(prev)
    if not os.path.exists(os.path.join(out, "results.jsonl")):
        shutil.copy(prev, os.path.join(out, "results.jsonl"))
    if os.path.isdir(os.path.join(pdir, "ckpt")):
        shutil.copytree(os.path.join(pdir, "ckpt"), os.path.join(out, "ckpt"), dirs_exist_ok=True)
    print("resumed from", pdir, flush=True)

env = dict(os.environ, CODE_ROOT=code, MSTAR_DIR="/kaggle/input", MSTAR_OUT=out)
subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__, torch.cuda.get_device_name())"],
               env=env, check=True)
py = [sys.executable, "-u", os.path.join(code, "experiments", "mstar", "mstar.py")]
subprocess.run(py + ["prepare"], env=env, check=True)
subprocess.run(py + ["grid", "--grid", GRID, "--shard", f"{SHARD}/{NSHARDS}", "--steps", str(STEPS),
                     "--max-hours", str(MAX_HOURS)], env=env, check=True)
subprocess.run(py + ["summarize"], env=env, check=True)
if GRID == "af":
    subprocess.run(py + ["afeval"], env=env, check=True)
os.remove(os.path.join(out, "mstar_cache.npz"))
for f in glob.glob(os.path.join(out, "ckpt", "*", "last.pt")):
    os.remove(f)
