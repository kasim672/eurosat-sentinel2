"""Linear probe on GEO-Bench m-eurosat (external check). Not yet run.

Protocol, as in src/linear_probe.py: frozen backbone, 13 bands reordered as in the EuroSAT
experiments, bilinear resize 64 to 224, features standardised with the statistics of the labelled
subset, multinomial logistic regression, weight decay in {1e-4, 1e-2, 1.0} chosen on validation
macro-F1, the test partition evaluated once per run. Label subsets are nested and stratified
fractions (1, 5, 10, 100 %) of the 2,000 training images, seeds 0 to 2.

Differences from the EuroSAT experiments: the training set has 2,000 images (1 % is 20 images),
and the ImageNet normalisation statistics are computed on the m-eurosat training partition.

Requires data/geobench/m-eurosat (see docs/data_and_models.md) and h5py. The 4,000 images are held
in memory as float32 (852 MB); run it as
  python src/geobench_eval.py r50_ssl4eo_13 r50_imagenet_13

Outputs: results/geobench_eurosat_runs.csv, results/geobench_eurosat_summary.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from constants import NUM_CLASSES  # noqa: E402
from datasets import geobench_eurosat as G  # noqa: E402
from datasets.subsets import FRACTIONS, nested_stratified_subsets, verify_nested  # noqa: E402
from evaluation.metrics import summary_metrics  # noqa: E402
from linear_probe import WD_GRID, standardize, train_logreg  # noqa: E402
from models import backbones as B  # noqa: E402

RESULTS = REPO / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [0, 1, 2]
CHUNK = 64


def band_stats(X: np.ndarray, reorder) -> tuple[torch.Tensor, torch.Tensor]:
    flat = X[:, reorder].transpose(1, 0, 2, 3).reshape(len(reorder), -1).astype(np.float64)
    return (torch.tensor(flat.mean(1), dtype=torch.float32),
            torch.tensor(flat.std(1) + 1e-6, dtype=torch.float32))


def make_normalizer(name, X_train, reorder):
    if "imagenet" in name:
        mean, std = band_stats(X_train, reorder)
        return B.Normalizer("train_zscore", mean, std)
    return B.Normalizer("div10000", torch.zeros(len(reorder)), torch.full((len(reorder),), 10000.0))


@torch.no_grad()
def extract(model, X, reorder, normalizer, chunk=CHUNK):
    feats = []
    for i in range(0, len(X), chunk):
        x = torch.from_numpy(X[i:i + chunk][:, reorder]).to(DEVICE)
        x = B.resize_to_model(normalizer(x))
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            feats.append(model(x).float().cpu())
    return torch.cat(feats).numpy()


def probe(Xtr, ytr, Xva, yva, Xte, yte, subsets):
    rows = []
    for frac, idx in subsets.items():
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
        rows.append({"fraction": frac, "n_train_images": int(len(idx)), "weight_decay": wd,
                     "val_macro_f1": round(vf1, 4), "test_accuracy": round(m["accuracy"], 4),
                     "test_macro_f1": round(m["macro_f1"], 4)})
    return rows


def summarise(runs):
    import collections
    agg = collections.defaultdict(list)
    for r in runs:
        agg[(r["backbone"], r["fraction"])].append(r["test_accuracy"])
    return [{"backbone": b, "fraction": f, "n_seeds": len(v),
             "test_accuracy_mean": round(float(np.mean(v)), 4),
             "test_accuracy_std": round(float(np.std(v)), 4)} for (b, f), v in sorted(agg.items())]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(backbones, root=G.DEFAULT_ROOT, limit=None):
    RESULTS.mkdir(exist_ok=True)
    Xtr, ytr, _ = G.load_split("train", root, limit)
    Xva, yva, _ = G.load_split("val", root, limit)
    Xte, yte, _ = G.load_split("test", root, limit)
    subsets = {s: nested_stratified_subsets(ytr, FRACTIONS, seed=s) for s in SEEDS}
    assert all(verify_nested(v) for v in subsets.values())
    runs = []
    for name in backbones:
        _, reorder = B.backbone_bands(name)
        model, _ = B.build(name)
        model = model.to(DEVICE).eval()
        norm = make_normalizer(name, Xtr, reorder)
        F_tr, F_va, F_te = (extract(model, X, reorder, norm) for X in (Xtr, Xva, Xte))
        del model
        for seed in SEEDS:
            for row in probe(F_tr, ytr, F_va, yva, F_te, yte, subsets[seed]):
                runs.append({"backbone": name, "seed": seed, **row})
                print(f"[geobench] {name} seed{seed} frac{row['fraction']} acc={row['test_accuracy']:.3f}")
    write_csv(RESULTS / "geobench_eurosat_runs.csv", runs)
    write_csv(RESULTS / "geobench_eurosat_summary.csv", summarise(runs))


if __name__ == "__main__":
    main(sys.argv[1:] or ["r50_ssl4eo_13", "r50_imagenet_13"])
