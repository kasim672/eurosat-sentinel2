"""Prithvi-EO-2.0 (100M-TL) frozen features and linear probe on EuroSAT. Not yet run.

Stage 1 (extract): the six Prithvi bands (Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2) are taken
from the 13-band cache, normalised with the mean and std of the model configuration, resized from
64 to 224 pixels and passed through the frozen encoder with a single time step and no location or
time metadata. The feature is the mean of the patch tokens concatenated with the class token
(1,536 values). Features are written to features/prithvi_eo_v2_100m_tl/{train,val,test}.npy
(float16) in the format of src/extract_features.py.

Stage 2 (probe): same protocol as src/linear_probe.py (logistic regression, weight decay chosen on
validation macro-F1, test evaluated once) on the committed nested subsets in data/splits/.
Outputs: results/prithvi_probe_runs.csv and results/prithvi_probe_summary.csv. Existing result
files are not touched.

Usage:
  python src/prithvi_probe.py extract
  python src/prithvi_probe.py probe
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from constants import NUM_CLASSES  # noqa: E402
from datasets.cache import load_cache  # noqa: E402
from evaluation.metrics import summary_metrics  # noqa: E402
from linear_probe import SEEDS, SPLITS, WD_GRID, standardize, train_logreg  # noqa: E402
from models.prithvi import build_prithvi, eurosat_to_prithvi  # noqa: E402

NAME = "prithvi_eo_v2_100m_tl"
FEATURES = REPO / "features" / NAME
RESULTS = REPO / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 64
FRACTIONS = [0.01, 0.05, 0.10, 1.00]


def extract():
    images, labels, split, _ = load_cache()
    model, normalizer, report = build_prithvi(device=DEVICE)
    print(f"[prithvi] encoder parameters {report['n_params']:,}, missing {report['missing']}")
    FEATURES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for sid, sname in [(0, "train"), (1, "val"), (2, "test")]:
        sel = np.where(split == sid)[0]
        feats = []
        for i in range(0, len(sel), CHUNK):
            x13 = torch.from_numpy(np.asarray(images[sel[i:i + CHUNK]]).astype(np.float32)).to(DEVICE)
            x = eurosat_to_prithvi(x13, normalizer)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                feats.append(model(x).float().cpu().numpy().astype(np.float16))
        np.save(FEATURES / f"{sname}.npy", np.concatenate(feats))
        np.save(FEATURES / f"{sname}_labels.npy", labels[sel].astype(np.int64))
    peak = torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else 0.0
    print(f"[prithvi] extraction {time.time() - t0:.1f} s, peak VRAM {peak:.0f} MB")


def load(sname):
    return (np.load(FEATURES / f"{sname}.npy").astype(np.float32),
            np.load(FEATURES / f"{sname}_labels.npy"))


def probe():
    Xtr, ytr = load("train")
    Xva, yva = load("val")
    Xte, yte = load("test")
    runs = []
    for seed in SEEDS:
        for frac in FRACTIONS:
            idx = np.load(SPLITS / f"train_idx_seed{seed}_frac{int(frac * 100)}.npy")
            Xs_z, Xva_z, Xte_z = standardize(Xtr[idx], [Xtr[idx], Xva, Xte])
            best = None
            for wd in WD_GRID:
                (W, b), vf1 = train_logreg(Xs_z, ytr[idx], Xva_z, yva, wd)
                if best is None or vf1 > best[0]:
                    best = (vf1, wd, W, b)
            vf1, wd, W, b = best
            with torch.no_grad():
                pred = (torch.from_numpy(Xte_z).to(DEVICE) @ W + b).argmax(1).cpu().numpy()
            m = summary_metrics(yte, pred, NUM_CLASSES)
            runs.append({"backbone": NAME, "fraction": frac, "seed": seed, "n_train_images": int(len(idx)),
                         "weight_decay": wd, "val_macro_f1": round(vf1, 4),
                         "test_accuracy": round(m["accuracy"], 4), "test_macro_f1": round(m["macro_f1"], 4)})
            print(f"[prithvi-probe] frac {frac} seed {seed} acc {m['accuracy']:.3f}")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "prithvi_probe_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)
    summary = []
    for frac in FRACTIONS:
        acc = np.array([r["test_accuracy"] for r in runs if r["fraction"] == frac])
        f1 = np.array([r["test_macro_f1"] for r in runs if r["fraction"] == frac])
        summary.append({"backbone": NAME, "fraction": frac, "n_seeds": len(acc),
                        "test_accuracy_mean": round(float(acc.mean()), 4),
                        "test_accuracy_std": round(float(acc.std()), 4),
                        "test_macro_f1_mean": round(float(f1.mean()), 4)})
    with open(RESULTS / "prithvi_probe_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "extract":
        extract()
    elif stage == "probe":
        probe()
    else:
        sys.exit("usage: prithvi_probe.py extract|probe")
