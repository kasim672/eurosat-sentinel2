"""Linear-probe matrix over backbones x label-fractions x seeds.

Classifier: multinomial logistic regression, full-batch GD on GPU (torch), on
standardized features (stats from the LABELLED SUBSET ONLY -> no leakage).
Weight decay chosen from a 3-value grid by VAL macro-F1; TEST evaluated once.

Nested stratified subsets saved to data/splits/ (committed, small).
Per run: experiments/linear_probe/<run_id>/{config.yaml,metrics.json,confusion_matrix.csv}
Aggregate: results/linear_probe_runs.csv and results/linear_probe_summary.csv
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
SPLITS = REPO / "data" / "splits"
EXP = REPO / "experiments" / "linear_probe"
RESULTS = REPO / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [0, 1, 2]
WD_GRID = [1e-4, 1e-2, 1.0]
EPOCHS = 300


def load_feats(name):
    d = FEATURES / name
    return (
        np.load(d / "train.npy").astype(np.float32),
        np.load(d / "train_labels.npy"),
        np.load(d / "val.npy").astype(np.float32),
        np.load(d / "val_labels.npy"),
        np.load(d / "test.npy").astype(np.float32),
        np.load(d / "test_labels.npy"),
    )


def train_logreg(Xtr, ytr, Xva, yva, wd):
    """Full-batch multinomial logistic regression on GPU. Returns model state + val macro-F1."""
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
    runs = []

    # Pre-compute & save nested subsets per seed (indices into train split order).
    # Use the first available backbone's train labels (identical ordering across backbones).
    ref = backbones[0]
    _, ytr_ref, _, _, _, _ = load_feats(ref)
    subset_idx = {}
    for seed in SEEDS:
        subs = nested_stratified_subsets(ytr_ref, FRACTIONS, seed=seed)
        assert verify_nested(subs), f"subsets not nested seed={seed}"
        subset_idx[seed] = subs
        for frac, idx in subs.items():
            np.save(SPLITS / f"train_idx_seed{seed}_frac{int(frac*100)}.npy", idx)

    for name in backbones:
        Xtr, ytr, Xva, yva, Xte, yte = load_feats(name)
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
                cfg = {"backbone": name, "fraction": frac, "seed": seed,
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
                print(f"[lp] {run_id} testF1={m['macro_f1']:.3f} acc={m['accuracy']:.3f}")

    # write runs csv
    fields = list(runs[0].keys())
    with open(RESULTS / "linear_probe_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(runs)

    # summary: mean/std over seeds
    import collections
    agg = collections.defaultdict(list)
    for r in runs:
        agg[(r["backbone"], r["fraction"])].append(r)
    metric_keys = ["test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1"]
    f1keys = [k for k in runs[0] if k.startswith("f1_")]
    sfields = ["backbone", "fraction", "n_seeds"] + \
        [f"{m}_mean" for m in metric_keys] + [f"{m}_std" for m in metric_keys] + \
        [f"{k}_mean" for k in f1keys]
    with open(RESULTS / "linear_probe_summary.csv", "w", newline="") as f:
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
    print("linear_probe_runs.csv + linear_probe_summary.csv written")


if __name__ == "__main__":
    sel = sys.argv[1:] or [n for n in B.list_backbones()]
    # only backbones that have extracted features
    sel = [n for n in sel if (FEATURES / n / "test.npy").exists()]
    print("running linear probe for:", sel)
    run_matrix(sel)
