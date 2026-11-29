"""Figures and agricultural-class analysis for the random-vs-spatial comparison, from saved CSVs only (no model runs).

Outputs: figures/random_vs_spatial.png, figures/label_equivalence.png,
         figures/agri_classes.png, results/agri_classes.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from constants import CLASSES  # noqa: E402

R, F = REPO / "results", REPO / "figures"
AGRI = ["AnnualCrop", "PermanentCrop", "Pasture", "HerbaceousVegetation"]
MODELS = {"ImageNet (best, r50_imagenet_rgb)": "r50_imagenet_rgb",
          "SSL4EO (best, r50_ssl4eo_13)": "r50_ssl4eo_13"}


def random_vs_spatial():
    rnd = pd.read_csv(R / "linear_probe_summary.csv")
    spa = pd.read_csv(R / "linear_probe_spatial_summary.csv")
    bbs = sorted(rnd.backbone.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, fr in zip(axes, [0.01, 1.0]):
        a = rnd[rnd.fraction == fr].set_index("backbone").test_accuracy_mean
        b = spa[spa.fraction == fr].set_index("backbone").test_accuracy_mean
        x = np.arange(len(bbs))
        ax.bar(x - 0.2, [a[k] for k in bbs], 0.4, label="random split")
        ax.bar(x + 0.2, [b[k] for k in bbs], 0.4, label="spatial split")
        ax.set_xticks(x); ax.set_xticklabels(bbs, rotation=40, ha="right", fontsize=8)
        ax.set_title(f"{int(fr*100)}% labels"); ax.set_ylim(0.7, 1.0); ax.grid(alpha=.3, axis="y")
    axes[0].set_ylabel("test accuracy (mean of 3 seeds)"); axes[0].legend()
    plt.tight_layout(); plt.savefig(F / "random_vs_spatial.png", dpi=130); plt.close()


def label_equivalence():
    d = pd.read_csv(R / "label_equivalence.csv")
    d["lab"] = d.imagenet_model + " -> " + d.ssl4eo_model + " @" + (d.ssl_fraction * 100).astype(int).astype(str) + "%"
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(d))
    ax.barh(y, d.ssl_n_labels, color="tab:green", label="SSL4EO labels used", height=0.4)
    need = pd.to_numeric(d.imagenet_labels_needed, errors="coerce")
    for i, (v, flag) in enumerate(zip(need, d.flag)):
        if np.isnan(v):
            ax.barh(i + 0.4, 16200, color="none", edgecolor="tab:red", hatch="//", height=0.4)
            ax.text(16200 * 1.1, i + 0.4, ">16200 (not reached at 100%)", va="center", fontsize=7)
        else:
            ax.barh(i + 0.4, v, color="tab:orange", height=0.4)
    from matplotlib.patches import Patch
    handles = [Patch(color="tab:green", label="SSL4EO labels used"), Patch(color="tab:orange", label="ImageNet labels needed (interpolated)"), Patch(facecolor="none", edgecolor="tab:red", hatch="//", label="not reached within 100% of labels")]
    ax.set_xscale("log"); ax.set_yticks(y + 0.2); ax.set_yticklabels(d.lab, fontsize=7)
    ax.invert_yaxis(); ax.set_xlabel("labelled training images (log scale)"); ax.set_xlim(100, 1e5)
    ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3); ax.set_title("Label equivalence (random split, interpolation in log10 labels)")
    plt.tight_layout(); plt.savefig(F / "label_equivalence.png", dpi=130); plt.close()


def cm_sum(split, bb, fr):
    base = "linear_probe" if split == "random" else "linear_probe_spatial"
    tot = 0
    for s in range(3):
        c = pd.read_csv(REPO / "experiments" / base / f"{bb}_frac{int(fr*100)}_seed{s}" / "confusion_matrix.csv", index_col=0)
        tot = tot + c.values
    return tot


def agri():
    rows = []
    for split in ["random", "spatial"]:
        summ = pd.read_csv(R / ("linear_probe_summary.csv" if split == "random" else "linear_probe_spatial_summary.csv"))
        for fr in [0.01, 1.0]:
            for lab, bb in MODELS.items():
                cm = cm_sum(split, bb, fr)
                srow = summ[(summ.backbone == bb) & (summ.fraction == fr)].iloc[0]
                for c in AGRI:
                    i = CLASSES.index(c)
                    off = cm[i].copy(); off[i] = 0
                    j = int(off.argmax())
                    rows.append({"split": split, "fraction": fr, "backbone": bb, "class": c,
                                 "f1_mean": srow[f"f1_{c}_mean"],
                                 "recall": round(cm[i, i] / cm[i].sum(), 4),
                                 "precision": round(cm[i, i] / cm[:, i].sum(), 4),
                                 "top_confusion_into": CLASSES[j],
                                 "top_confusion_share_of_class": round(off[j] / cm[i].sum(), 4)})
    df = pd.DataFrame(rows); df.to_csv(R / "agri_classes.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    for ax, (split, fr) in zip(axes.ravel(), [(s, f) for s in ["random", "spatial"] for f in [0.01, 1.0]]):
        sub = df[(df.split == split) & (df.fraction == fr)]
        x = np.arange(len(AGRI))
        for k, bb in enumerate(MODELS.values()):
            s2 = sub[sub.backbone == bb].set_index("class").loc[AGRI]
            ax.bar(x + (k - .5) * .4, s2.f1_mean, .4, label=bb)
            for xi, (v, t) in enumerate(zip(s2.f1_mean, s2.top_confusion_into)):
                ax.text(xi + (k - .5) * .4, v + .01, f"->{t[:5]}", ha="center", fontsize=6, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(AGRI, fontsize=8); ax.set_ylim(0, 1.15)
        ax.set_title(f"{split} split, {int(fr*100)}% labels", fontsize=9); ax.grid(alpha=.3, axis="y")
    axes[0, 0].legend(fontsize=7); axes[0, 0].set_ylabel("per-class F1"); axes[1, 0].set_ylabel("per-class F1")
    fig.suptitle("Agricultural classes: F1 and main confusion target (text above bar)", fontsize=10)
    plt.tight_layout(); plt.savefig(F / "agri_classes.png", dpi=130); plt.close()
    return df


if __name__ == "__main__":
    random_vs_spatial(); label_equivalence()
    pd.set_option("display.width", 250); print(agri().to_string())
