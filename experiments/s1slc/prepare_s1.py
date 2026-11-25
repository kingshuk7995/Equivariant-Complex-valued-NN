"""Preprocess S1SLC_CVDL (Sentinel-1 StripMap SLC, HH + HV, 100x100 patches, 7 classes, 3 cities) into a
class-balanced subset that fits in RAM and on Kaggle.

Source: https://ieee-dataport.org/open-access/s1slccvdl-complex-valued-annotated-single-look-complex-sentinel-1-sar-dataset-complex
  (open access, free IEEE login; 12.24 GB archive). After extracting it, the folder has one subfolder per
  scene (Chicago, Houston, Sao Paulo), each with .npy files for the HH patches, the HV patches and the labels.
  Labels are 1..7 = AG (agricultural), FR (forest), HD (high-density urban), HR (high-rise), LD (low-density
  urban), IR (industrial), WR (water).

The exact file names are not documented, so the script finds them by name: a file whose name contains "HH",
one with "HV", one with "lab" / "gt" / "class". Run --inspect first: it only prints what it found (names,
shapes, dtypes, label counts) and reads no patch data.

Output (default experiments/s1slc/data/):
  X.npy      float16, shape (N, 2 channels [HH, HV], 2 [Re, Im], 100, 100)   ~4 GB for 50k patches
  y.npy      int8, class 0..6        city.npy   int8, scene index        meta.json  names, counts, source info
Sampling: up to --per-class patches of each class from each city (seeded), so every city keeps every class
it has and the leave-one-city-out test stays meaningful.

Usage:
  uv run python experiments/s1slc/prepare_s1.py --src <extracted folder> --inspect
  uv run python experiments/s1slc/prepare_s1.py --src <extracted folder> [--per-class 2400] [--out DIR]
Memory: patches are read through memory-mapped .npy files, one city at a time; peak RAM ~ one city's selection.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

CLASSES = ["AG", "FR", "HD", "HR", "LD", "IR", "WR"]
HERE = os.path.dirname(os.path.abspath(__file__))


def find_scenes(src):
    files = sorted(glob.glob(os.path.join(src, "**", "*.npy"), recursive=True))
    if not files:
        sys.exit(f"no .npy files under {src} (extract the downloaded archive first)")
    scenes = {}
    for f in files:
        scenes.setdefault(os.path.dirname(f), []).append(f)
    out = {}
    for d, fs in scenes.items():
        role = {}
        for f in fs:
            n = os.path.basename(f).lower()
            if "hh" in n and "hv" not in n:
                role.setdefault("hh", []).append(f)
            elif "hv" in n:
                role.setdefault("hv", []).append(f)
            elif any(k in n for k in ("lab", "gt", "class", "target")):
                role.setdefault("label", []).append(f)
            else:
                role.setdefault("unknown", []).append(f)
        out[os.path.basename(d)] = role
    return out



def as_complex(a):
    """Accept complex arrays, or real arrays with a trailing / leading axis of size 2 holding (Re, Im)."""
    if np.iscomplexobj(a):
        return a
    if a.shape[-1] == 2:
        return a[..., 0] + 1j * a[..., 1]
    if a.ndim == 4 and a.shape[1] == 2:
        return a[:, 0] + 1j * a[:, 1]
    raise ValueError(f"cannot interpret real array of shape {a.shape} as complex patches")


def labels_of(f):
    lab = np.load(f, mmap_mode="r")
    lab = np.asarray(lab)
    if lab.ndim == 2 and lab.shape[1] == len(CLASSES):        # one-hot
        lab = lab.argmax(1) + 1
    lab = lab.reshape(-1).astype(np.int64)
    if lab.min() == 0 and lab.max() == len(CLASSES) - 1:      # already 0-based
        lab = lab + 1
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with the extracted S1SLC_CVDL scenes")
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    ap.add_argument("--per-class", type=int, default=2400, help="max patches per class per city")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inspect", action="store_true", help="only report the files found")
    a = ap.parse_args()

    scenes = find_scenes(a.src)
    plan = []
    for name, role in scenes.items():
        print(f"scene '{name}':")
        for k in ("hh", "hv", "label", "unknown"):
            for f in role.get(k, []):
                arr = np.load(f, mmap_mode="r")
                print(f"  {k:7s} {os.path.basename(f)}  shape {arr.shape}  dtype {arr.dtype}")
        if not all(len(role.get(k, [])) == 1 for k in ("hh", "hv", "label")):
            print("  -> skipped: need exactly one HH, one HV and one label file in this folder")
            continue
        lab = labels_of(role["label"][0])
        hh = np.load(role["hh"][0], mmap_mode="r")
        if len(lab) != hh.shape[0]:
            print(f"  -> skipped: {len(lab)} labels but {hh.shape[0]} patches")
            continue
        counts = {CLASSES[c - 1]: int((lab == c).sum()) for c in range(1, len(CLASSES) + 1)}
        print(f"  labels: {counts}")
        plan.append((name, role, lab))
    if not plan:
        sys.exit("no usable scene found; send the output above so the loader can be adapted")
    if a.inspect:
        return

    rng = np.random.default_rng(a.seed)
    picks = []
    for ci, (name, role, lab) in enumerate(plan):
        idx = np.concatenate([rng.permutation(np.flatnonzero(lab == c))[:a.per_class] for c in range(1, len(CLASSES) + 1)])
        picks.append(np.sort(idx))
    n = sum(len(p) for p in picks)
    os.makedirs(a.out, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(a.out, "X.npy.tmp"), mode="w+", dtype=np.float16,
                                  shape=(n, 2, 2, 100, 100))
    y = np.zeros(n, np.int8)
    city = np.zeros(n, np.int8)
    pos = 0
    for ci, ((name, role, lab), idx) in enumerate(zip(plan, picks)):
        print(f"writing {len(idx)} patches from '{name}' ...", flush=True)
        hh = np.load(role["hh"][0], mmap_mode="r")
        hv = np.load(role["hv"][0], mmap_mode="r")
        for s in range(0, len(idx), 2000):
            j = idx[s:s + 2000]
            for ch, src in enumerate((hh, hv)):
                z = as_complex(np.asarray(src[j]))
                if z.shape[-2:] != (100, 100):
                    sys.exit(f"unexpected patch shape {z.shape}")
                X[pos:pos + len(j), ch, 0] = z.real.astype(np.float16)
                X[pos:pos + len(j), ch, 1] = z.imag.astype(np.float16)
            y[pos:pos + len(j)] = lab[j] - 1
            city[pos:pos + len(j)] = ci
            pos += len(j)
    X.flush()
    del X
    os.replace(os.path.join(a.out, "X.npy.tmp"), os.path.join(a.out, "X.npy"))
    np.save(os.path.join(a.out, "y.npy"), y)
    np.save(os.path.join(a.out, "city.npy"), city)
    meta = {"cities": [p[0] for p in plan], "classes": CLASSES, "n": int(n), "per_class": a.per_class, "seed": a.seed,
            "counts": {p[0]: {CLASSES[c]: int(((y == c) & (city == ci)).sum()) for c in range(len(CLASSES))}
                       for ci, p in enumerate(plan)},
            "format": "X float16 (N, ch[HH,HV], [Re,Im], 100, 100); y int8 0..6; city int8"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))
    print(f"done: {n} patches, {os.path.getsize(os.path.join(a.out, 'X.npy')) / 1e9:.2f} GB in {a.out}")


if __name__ == "__main__":
    main()
