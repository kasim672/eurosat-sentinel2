"""Label-equivalence analysis.

Question: to reach the accuracy an SSL4EO model gets at 1%/5%/10% labels, how many
labelled images would the matched ImageNet model need?

Method: for the ImageNet model build accuracy as a function of log10(n_labels) from
the 4 MEASURED points (1%,5%,10%,100%). For a target accuracy, find the smallest
measured bracket whose endpoints straddle the target and linearly interpolate in
log10(n_labels). If the target exceeds the ImageNet model's accuracy at 100%
labels, report '> 100%' (it never reaches it within the measured range; we do NOT
extrapolate beyond 16200 images).

This is interpolation from 4 measured points only; it is an estimate, not a fit.

Outputs: results/label_equivalence.csv
A unit test of the interpolation on a toy curve lives in tests/test_core.py.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

RESULTS = REPO / "results"
SPLITS = REPO / "data" / "splits"
FRACTIONS = [0.01, 0.05, 0.10, 1.00]


def n_labels_per_fraction():
    """Exact labelled-image count per fraction (seed 0 subset sizes; identical across
    seeds because per-class stratified counts are seed-independent)."""
    out = {}
    for frac in FRACTIONS:
        idx = np.load(SPLITS / f"train_idx_seed0_frac{int(frac*100)}.npy")
        out[frac] = int(len(idx))
    return out


def equivalent_labels(target_acc, n_by_frac, acc_by_frac):
    """Interpolate the number of labels an ImageNet model needs for target_acc.

    acc_by_frac: dict frac -> measured accuracy (monotone enough in practice).
    Returns (value, flag) where value is images (float) or np.nan with flag '>100%'
    if target exceeds the 100% accuracy; flag '<1%' if below the 1% accuracy
    (clamped to the 1% point, reported as the measured minimum)."""
    fracs = sorted(acc_by_frac)
    xs = np.array([np.log10(n_by_frac[f]) for f in fracs])
    ys = np.array([acc_by_frac[f] for f in fracs])
    if target_acc > ys[-1]:
        return np.nan, ">100%"
    if target_acc <= ys[0]:
        return float(n_by_frac[fracs[0]]), "<=1%"
    for i in range(len(fracs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if (y0 <= target_acc <= y1) or (y1 <= target_acc <= y0):
            if y1 == y0:
                return float(10 ** xs[i]), "flat"
            t = (target_acc - y0) / (y1 - y0)
            logn = xs[i] + t * (xs[i + 1] - xs[i])
            return float(10 ** logn), "interp"
    return np.nan, ">100%"


PAIRS = [
    ("r50_imagenet_13", "r50_ssl4eo_13"),
    ("vit_imagenet_13", "vit_ssl4eo_13"),
    ("r50_imagenet_rgb", "r50_ssl4eo_rgb"),
]
# Also: SSL4EO-13 (best SSL4EO) vs the best ImageNet config.
EXTRA = ("best_imagenet", "r50_ssl4eo_13")


def acc_map(summary, backbone):
    sub = summary[summary["backbone"] == backbone]
    return {float(r.fraction): float(r.test_accuracy_mean) for r in sub.itertuples()}


def best_imagenet_acc_map(summary):
    """Per fraction, the best accuracy among all ImageNet backbones (pointwise upper
    envelope). This is the strongest ImageNet baseline at each label budget."""
    im = summary[summary["backbone"].str.contains("imagenet")]
    out = {}
    for frac in FRACTIONS:
        out[frac] = float(im[im["fraction"] == frac]["test_accuracy_mean"].max())
    return out


def run(summary_path, out_path):
    summary = pd.read_csv(summary_path)
    n_by_frac = n_labels_per_fraction()
    rows = []
    pair_list = list(PAIRS) + [EXTRA]
    for im_name, ssl_name in pair_list:
        if im_name == "best_imagenet":
            im_acc = best_imagenet_acc_map(summary)
        else:
            im_acc = acc_map(summary, im_name)
        ssl_acc = acc_map(summary, ssl_name)
        if not ssl_acc or not im_acc:
            continue
        for frac in [0.01, 0.05, 0.10]:
            tgt = ssl_acc.get(frac)
            if tgt is None:
                continue
            val, flag = equivalent_labels(tgt, n_by_frac, im_acc)
            ssl_n = n_by_frac[frac]
            if np.isnan(val):
                need_str = ">16200 (>100%)"
                ratio = np.nan
            else:
                need_str = f"{val:.0f}"
                ratio = round(val / ssl_n, 2)
            rows.append({
                "imagenet_model": im_name,
                "ssl4eo_model": ssl_name,
                "ssl_fraction": frac,
                "ssl_n_labels": ssl_n,
                "ssl_target_accuracy": round(tgt, 4),
                "imagenet_labels_needed": need_str,
                "imagenet_to_ssl_label_ratio": ratio,
                "flag": flag,
            })
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out_path} ({len(rows)} rows)")
    for r in rows:
        print(r)


if __name__ == "__main__":
    run(RESULTS / "linear_probe_summary.csv", RESULTS / "label_equivalence.csv")
