"""Make figures from saved CSVs only. No recomputation of model outputs."""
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

RESULTS = REPO / "results"
FIG = REPO / "figures"
FIG.mkdir(exist_ok=True)

SUMMARY = pd.read_csv(RESULTS / "linear_probe_summary.csv")
RUNS = pd.read_csv(RESULTS / "linear_probe_runs.csv")


def line_plot(metric, ylabel, fname):
    plt.figure(figsize=(7, 5))
    for bb in sorted(SUMMARY["backbone"].unique()):
        sub = SUMMARY[SUMMARY["backbone"] == bb].sort_values("fraction")
        x = sub["fraction"] * 100
        y = sub[f"{metric}_mean"]
        e = sub[f"{metric}_std"]
        plt.errorbar(x, y, yerr=e, marker="o", capsize=3, label=bb)
    plt.xscale("log")
    plt.xlabel("Label fraction (%)")
    plt.ylabel(ylabel)
    plt.title(f"Linear probe: {ylabel} vs label fraction (mean±std, 3 seeds)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / fname, dpi=130)
    plt.close()


def rgb_vs_13():
    pairs = [("r50_imagenet_rgb", "r50_imagenet_13"),
             ("r50_ssl4eo_rgb", "r50_ssl4eo_13"),
             ("vit_imagenet_rgb", "vit_imagenet_13")]
    plt.figure(figsize=(7, 5))
    for rgb, b13 in pairs:
        for bb, ls in [(rgb, "--"), (b13, "-")]:
            sub = SUMMARY[SUMMARY["backbone"] == bb].sort_values("fraction")
            if sub.empty:
                continue
            plt.plot(sub["fraction"] * 100, sub["test_macro_f1_mean"], ls, marker="o", label=bb)
    plt.xscale("log")
    plt.xlabel("Label fraction (%)"); plt.ylabel("Test macro-F1")
    plt.title("RGB (dashed) vs 13-band (solid)")
    plt.legend(fontsize=8); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(FIG / "rgb_vs_13band.png", dpi=130); plt.close()


def confusion_fig(backbone, frac, seed=0):
    cm_path = REPO / "experiments" / "linear_probe" / f"{backbone}_frac{frac}_seed{seed}" / "confusion_matrix.csv"
    if not cm_path.exists():
        return
    df = pd.read_csv(cm_path, index_col=0)
    cm = df.values.astype(float)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    plt.figure(figsize=(7, 6))
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(fraction=0.046)
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=90, fontsize=7)
    plt.yticks(range(len(CLASSES)), CLASSES, fontsize=7)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            plt.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                     fontsize=6, color="white" if cmn[i, j] > 0.5 else "black")
    plt.title(f"Row-normalized confusion: {backbone} @ {frac}% (seed{seed})")
    plt.ylabel("True"); plt.xlabel("Pred"); plt.tight_layout()
    plt.savefig(FIG / f"confusion_{backbone}_frac{frac}.png", dpi=130); plt.close()


def per_class_f1_heatmap(frac=1):
    f1cols = [f"f1_{c}" for c in CLASSES]
    sub = RUNS[RUNS["fraction"] == frac / 100.0]
    agg = sub.groupby("backbone")[f1cols].mean()
    plt.figure(figsize=(9, 5))
    plt.imshow(agg.values, cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto")
    plt.colorbar(fraction=0.046)
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=90, fontsize=7)
    plt.yticks(range(len(agg.index)), agg.index, fontsize=7)
    for i in range(agg.shape[0]):
        for j in range(agg.shape[1]):
            plt.text(j, i, f"{agg.values[i,j]:.2f}", ha="center", va="center", fontsize=6, color="white")
    plt.title(f"Per-class F1 heatmap @ {frac}% labels (mean over seeds)")
    plt.tight_layout(); plt.savefig(FIG / f"per_class_f1_frac{frac}.png", dpi=130); plt.close()


if __name__ == "__main__":
    line_plot("test_accuracy", "Test accuracy", "accuracy_vs_fraction.png")
    line_plot("test_macro_f1", "Test macro-F1", "macro_f1_vs_fraction.png")
    rgb_vs_13()
    # best ImageNet = r50_imagenet_rgb (highest IN F1); best SSL4EO = r50_ssl4eo_13
    for bb in ["r50_imagenet_rgb", "r50_ssl4eo_13"]:
        confusion_fig(bb, 1); confusion_fig(bb, 100)
    per_class_f1_heatmap(1)
    print("figures written:", sorted(p.name for p in FIG.glob("*.png")))
