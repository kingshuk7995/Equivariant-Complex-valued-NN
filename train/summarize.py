"""Aggregate results/grid.jsonl into markdown tables (mean +- std over seeds).

uv run python train/summarize.py [path]
"""

import json
import os
import sys
from collections import defaultdict
from statistics import mean, stdev

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "grid.jsonl")
ORDER = ["P-Poly", "P-Norm", "P-MLP", "G-Norm", "G-Norm/HH", "G-Herm", "G-Herm0"]

rows = [json.loads(l) for l in open(path)]
groups = defaultdict(list)
for r in rows:
    groups[(r["train_phase"], r["n_train"], r["model"])].append(r)


def ms(vals, pct=True):
    k = 100 if pct else 1
    if len(vals) == 1:
        return f"{k * vals[0]:.1f}"
    return f"{k * mean(vals):.1f} ± {k * stdev(vals):.1f}"


for setting in sorted({(p, n) for p, n, _ in groups}, key=lambda s: (s[0] != "random", -s[1])):
    p, n = setting
    print(f"\n### train phase = {p}, n_train = {n}\n")
    print("| model | seeds | OA | F1 | recall coh-A/B (rel. phase) | recall vol / improper-vol | "
          "Cr.S | Ph.S | sel. flips | OA @ phase 0 | train s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in ORDER:
        g = groups.get((p, n, m))
        if not g:
            continue
        rec = lambda c: [r["recall"][c] for r in g]
        col = lambda k: [r[k] for r in g]
        relp = [(r["recall"]["coh-A"] + r["recall"]["coh-B"]) / 2 for r in g]
        print(f"| {m} | {len(g)} | {ms(col('oa'))} | {ms(col('f1'))} | {ms(relp)} | "
              f"{ms(rec('volume'))} / {ms(rec('improper-vol'))} | {ms(col('crs'))} | {ms(col('phs'))} | "
              f"{ms(col('sel_flip'))} | {ms(col('oa_zero'))} | {mean(col('train_s')):.0f} |")
