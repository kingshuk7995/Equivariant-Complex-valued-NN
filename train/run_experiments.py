"""Run the experiment grid sequentially (GPU is saturated by one run).
1000 steps per run (~3.5 min on an RTX 5060 laptop GPU).
Resumable: configs already present in results/grid.jsonl are skipped.

  A  realistic       : train phase random, n=2000, all 7 models, seeds 0-1   (E1)
  B  data efficiency : train phase random, n=200, 4 models, seeds 0-1       (E2)
  C  phase shortcut  : train phase ZERO,  n=2000, 5 models, seeds 0-1       (E0-like)

uv run python train/run_experiments.py
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "grid.jsonl")
STEPS = 1000

ALL = ["P-Poly", "P-Norm", "P-MLP", "G-Norm", "G-Norm/HH", "G-Herm", "G-Herm0"]
GRID = (
    [(m, "random", 2000, s) for s in range(2) for m in ALL]
    + [(m, "random", 200, s) for s in range(2) for m in ["P-Poly", "P-Norm", "G-Norm", "G-Herm"]]
    + [(m, "zero", 2000, s) for s in range(2) for m in ["P-Poly", "P-Norm", "P-MLP", "G-Norm", "G-Herm"]]
)
GRID = sorted(GRID, key=lambda g: g[3])  # all settings for seed 0 first


def done():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {(r["model"], r["train_phase"], r["n_train"], r["seed"]) for r in map(json.loads, f)}


if __name__ == "__main__":
    finished = done()
    todo = [g for g in GRID if g not in finished]
    print(f"{len(GRID)} configs, {len(todo)} to run", flush=True)
    for i, (m, ph, n, s) in enumerate(todo):
        print(f"[{i + 1}/{len(todo)}] {m} phase={ph} n={n} seed={s}", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "--model", m,
                        "--train-phase", ph, "--n-train", str(n), "--seed", str(s),
                        "--steps", str(STEPS), "--out", OUT], check=False)
