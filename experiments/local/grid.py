"""Resumable experiment grids for items 2-4 (synthetic data, local GPU).

  item 2  selector x head, full 2x2, zero-lag Hermitian; 5 seeds, 3000 steps
  item 3  normalised coherency projection (Norm selector + coherency head, coherency in both);
          5 seeds, 3000 steps; also reports oa_tex (heavier-tailed test texture)
  item 4  phase shortcut WITHOUT the improper class (5 circular classes), zero-phase training;
          3 seeds, 1000 steps (same steps as the 6-class grid C in train/results/grid.jsonl)

Two levels of restart:
  * a config already in results/item<N>.jsonl is skipped;
  * an interrupted config resumes from its checkpoint (train.py --ckpt-dir).

Usage:  uv run python experiments/local/grid.py 2 [--dry-run]
"""

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "train", "train.py")
RES = os.environ.get("EXP_RESULTS", os.path.join(ROOT, "experiments", "results"))

# (model, train_phase, n_train, seed, steps, n_classes)
GRIDS = {
    2: [(m, "random", 2000, s, 3000, 6) for s in range(5)
        for m in ["G-Norm", "G-Norm/H0", "G-Herm0/N", "G-Herm0"]],
    3: [(m, "random", 2000, s, 3000, 6) for s in range(5)
        for m in ["G-Norm/C", "G-Norm/CL", "G-Coh", "G-CohL"]],
    4: [(m, "zero", 2000, s, 1000, 5) for s in range(3)
        for m in ["P-Poly", "P-Norm", "P-MLP", "G-Norm"]],
}


def run_id(m, ph, n, s, steps, nc):
    return f"{m.replace('/', '_')}__{ph}__n{n}__s{s}__st{steps}__c{nc}"


def done(out):
    if not os.path.exists(out):
        return set()
    with open(out) as f:
        return {(r["model"], r["train_phase"], r["n_train"], r["seed"], r["steps"], r.get("n_classes", 6))
                for r in map(json.loads, f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("item", type=int, choices=sorted(GRIDS))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    out = os.path.join(RES, f"item{a.item}.jsonl")
    os.makedirs(RES, exist_ok=True)
    todo = [g for g in GRIDS[a.item] if g not in done(out)]
    print(f"item {a.item}: {len(GRIDS[a.item])} configs, {len(todo)} to run", flush=True)
    for i, (m, ph, n, s, steps, nc) in enumerate(todo):
        rid = run_id(m, ph, n, s, steps, nc)
        print(f"[{i + 1}/{len(todo)}] {rid}", flush=True)
        cmd = [sys.executable, TRAIN, "--model", m, "--train-phase", ph, "--n-train", str(n),
               "--seed", str(s), "--steps", str(steps), "--n-classes", str(nc),
               "--ckpt-dir", os.path.join(RES, "ckpt", rid), "--out", out, "--tag", f"item{a.item}"]
        if a.dry_run:
            print("  ", " ".join(cmd))
            continue
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"  FAILED (exit {r.returncode}); rerun the script to resume", flush=True)


if __name__ == "__main__":
    main()
