"""Linear-probe matrix on the EuroSAT SPATIAL split (longitude 60/20/20).

The spatial split (TorchGeo `EuroSATSpatial`, versionadded 0.6) uses the SAME
27,000 images as the random split but assigns train/val/test by longitude. We do
NOT re-extract features: we reuse the saved random-split features and the cache
`names` ordering to build a global name -> feature-vector map, then re-partition
those same vectors according to data/eurosat/eurosat-spatial-{train,val,test}.txt.

Protocol is identical to src/linear_probe.py (full-batch L-BFGS logistic
regression, weight decay chosen on VAL macro-F1, TEST touched once, nested
stratified label fractions, seeds 0,1,2). No test data used for selection.

Outputs:
  experiments/linear_probe_spatial/<run_id>/{config.yaml,metrics.json,confusion_matrix.csv}
  results/linear_probe_spatial_runs.csv
  results/linear_probe_spatial_summary.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from constants import CLASSES, NUM_CLASSES  # noqa: E402
from datasets.subsets import FRACTIONS, nested_stratified_subsets, verify_nested  # noqa: E402
from evaluation.metrics import summary_metrics  # noqa: E402
from models import backbones as B  # noqa: E402

FEATURES = REPO / "features"
CACHE = REPO / "data" / "cache"
EUROSAT = REPO / "data" / "eurosat"
SPLITS = REPO / "data" / "splits_spatial"
EXP = REPO / "experiments" / "linear_probe_spatial"
RESULTS = REPO / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [0, 1, 2]
WD_GRID = [1e-4, 1e-2, 1.0]
EPOCHS = 300
SPATIAL_FILES = {0: "eurosat-spatial-train.txt", 1: "eurosat-spatial-val.txt",
                 2: "eurosat-spatial-test.txt"}


def load_meta_names():
    m = np.load(CACHE / "meta.npz", allow_pickle=True)
    return [str(x) for x in m["names"]], m["split"], m["labels"]


def global_feature_map(name, names, split):
    """Return dict stem -> feature vector by reading the 3 random-split feature files
    and matching each split's rows to the cache name ordering within that split."""
    d = FEATURES / name
    tr = np.load(d / "train.npy").astype(np.float32)
    va = np.load(d / "val.npy").astype(np.float32)
    te = np.load(d / "test.npy").astype(np.float32)
    feat_by_stem = {}
    for sid, arr in [(0, tr), (1, va), (2, te)]:
        sel = np.where(split == sid)[0]
        assert len(sel) == arr.shape[0], f"{name} split {sid}: {len(sel)} names vs {arr.shape[0]} rows"
        for row, gi in enumerate(sel):
            feat_by_stem[names[gi]] = arr[row]
    return feat_by_stem


def read_spatial_stems(sid):
    lines = (EUROSAT / SPATIAL_FILES[sid]).read_text().split()
    return [Path(x).stem for x in lines if x.strip()]


def build_spatial_arrays(name, names, split):
    fmap = global_feature_map(name, names, split)
    out = {}
    for sid in (0, 1, 2):
        stems = read_spatial_stems(sid)
        X = np.stack([fmap[s] for s in stems], axis=0)
        y = np.array([CLASSES.index(s.rsplit("_", 1)[0]) for s in stems], dtype=np.int64)
        out[sid] = (X, y)
    return out


def train_logreg(Xtr, ytr, Xva, yva, wd):
    torch.manual_seed(0)
    d = Xtr.shape[1]
    W = torch.zeros(d, NUM_CLASSES, device=DEVICE, requires_grad=True)
    b = torch.zeros(NUM_CLASSES, device=DEVICE, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=EPOCHS, line_search_fn="strong_wolfe")
    Xtr_t = torch.from_numpy(Xtr).to(DEVICE)
    ytr_t = torch.from_numpy(ytr).to(DEVICE)

    def closure():
        opt.zero_grad()
        logits = Xtr_t @ W + b
        loss = torch.nn.functional.cross_entropy(logits, ytr_t) + wd * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        va_logits = torch.from_numpy(Xva).to(DEVICE) @ W + b
        va_pred = va_logits.argmax(1).cpu().numpy()
    m = summary_metrics(yva, va_pred, NUM_CLASSES)
    return (W.detach(), b.detach()), m["macro_f1"]


def standardize(Xsub, X_list):
    mu = Xsub.mean(0, keepdims=True)
    sd = Xsub.std(0, keepdims=True) + 1e-6
    return [(X - mu) / sd for X in X_list]


def run_matrix(backbones):
    SPLITS.mkdir(parents=True, exist_ok=True)
    EXP.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    names, split, _ = load_meta_names()
    runs = []

    ref = backbones[0]
    arrays_ref = build_spatial_arrays(ref, names, split)
    ytr_ref = arrays_ref[0][1]
    subset_idx = {}
    for seed in SEEDS:
        subs = nested_stratified_subsets(ytr_ref, FRACTIONS, seed=seed)
        assert verify_nested(subs), f"subsets not nested seed={seed}"
        subset_idx[seed] = subs
        for frac, idx in subs.items():
            np.save(SPLITS / f"train_idx_seed{seed}_frac{int(frac*100)}.npy", idx)

    for name in backbones:
        arrays = build_spatial_arrays(name, names, split)
        Xtr, ytr = arrays[0]
        Xva, yva = arrays[1]
        Xte, yte = arrays[2]
        for seed in SEEDS:
            for frac in FRACTIONS:
                idx = subset_idx[seed][frac]
                Xs, ys = Xtr[idx], ytr[idx]
                Xs_z, Xva_z, Xte_z = standardize(Xs, [Xs, Xva, Xte])
                best = None
                for wd in WD_GRID:
                    (W, b), vf1 = train_logreg(Xs_z, ys, Xva_z, yva, wd)
                    if best is None or vf1 > best[0]:
                        best = (vf1, wd, W, b)
                vf1, wd, W, b = best
                with torch.no_grad():
                    te_pred = (torch.from_numpy(Xte_z).to(DEVICE) @ W + b).argmax(1).cpu().numpy()
                m = summary_metrics(yte, te_pred, NUM_CLASSES)

                run_id = f"{name}_frac{int(frac*100)}_seed{seed}"
                rdir = EXP / run_id
                rdir.mkdir(parents=True, exist_ok=True)
                cfg = {"backbone": name, "split": "spatial", "fraction": frac, "seed": seed,
                       "n_train_images": int(len(idx)), "weight_decay": wd,
                       "val_macro_f1": round(vf1, 4), "wd_grid": WD_GRID, "epochs": EPOCHS}
                (rdir / "config.yaml").write_text(
                    "\n".join(f"{k}: {v}" for k, v in cfg.items()))
                (rdir / "metrics.json").write_text(json.dumps(
                    {k: v for k, v in m.items() if k != "confusion_matrix"}, indent=2))
                cm = np.array(m["confusion_matrix"])
                with open(rdir / "confusion_matrix.csv", "w", newline="") as f:
                    wcsv = csv.writer(f)
                    wcsv.writerow([""] + CLASSES)
                    for ci, crow in zip(CLASSES, cm):
                        wcsv.writerow([ci] + crow.tolist())

                row = {"backbone": name, "fraction": frac, "seed": seed,
                       "n_train_images": int(len(idx)), "weight_decay": wd,
                       "val_macro_f1": round(vf1, 4),
                       "test_accuracy": round(m["accuracy"], 4),
                       "test_macro_precision": round(m["macro_precision"], 4),
                       "test_macro_recall": round(m["macro_recall"], 4),
                       "test_macro_f1": round(m["macro_f1"], 4)}
                for ci, f1 in zip(CLASSES, m["per_class_f1"]):
                    row[f"f1_{ci}"] = round(f1, 4)
                runs.append(row)
                print(f"[lp-spatial] {run_id} testF1={m['macro_f1']:.3f} acc={m['accuracy']:.3f}")

    fields = list(runs[0].keys())
    with open(RESULTS / "linear_probe_spatial_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(runs)

    import collections
    agg = collections.defaultdict(list)
    for r in runs:
        agg[(r["backbone"], r["fraction"])].append(r)
    metric_keys = ["test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1"]
    f1keys = [k for k in runs[0] if k.startswith("f1_")]
    sfields = ["backbone", "fraction", "n_seeds"] + \
        [f"{m}_mean" for m in metric_keys] + [f"{m}_std" for m in metric_keys] + \
        [f"{k}_mean" for k in f1keys]
    with open(RESULTS / "linear_probe_spatial_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sfields)
        w.writeheader()
        for (bb, fr), rs in sorted(agg.items()):
            out = {"backbone": bb, "fraction": fr, "n_seeds": len(rs)}
            for mk in metric_keys:
                vals = np.array([r[mk] for r in rs])
                out[f"{mk}_mean"] = round(float(vals.mean()), 4)
                out[f"{mk}_std"] = round(float(vals.std()), 4)
            for k in f1keys:
                out[f"{k}_mean"] = round(float(np.mean([r[k] for r in rs])), 4)
            w.writerow(out)
    print("linear_probe_spatial_runs.csv + linear_probe_spatial_summary.csv written")


if __name__ == "__main__":
    sel = sys.argv[1:] or [n for n in B.list_backbones()]
    sel = [n for n in sel if (FEATURES / n / "test.npy").exists()]
    print("running spatial linear probe for:", sel)
    run_matrix(sel)
