"""Extract pooled features for every backbone on train/val/test.

For each backbone:
  * select + reorder bands from the cached uint16 memmap (chunked, never whole set)
  * resize 64->224 bilinear
  * normalize (ImageNet: per-band train z-score; SSL4EO: /10000)
  * forward frozen backbone with AMP, pool to a vector
  * save float16 arrays features/<name>/{train,val,test}.npy and labels
  * record params, extraction time, peak VRAM into results/compute_cost.csv

Memory discipline: chunk size small; features kept on CPU; one backbone at a time;
torch.cuda.empty_cache between backbones.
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
from constants import EUROSAT_BAND_ORDER  # noqa: E402
from datasets.cache import load_cache  # noqa: E402
from models import backbones as B  # noqa: E402

FEATURES = REPO / "features"
RESULTS = REPO / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 128  # images per forward batch


def train_band_stats(images, split, reorder_idx):
    """Per-band mean/std over the TRAIN split only (on reordered bands), float64.
    Streamed in chunks to bound RAM."""
    tr = np.where(split == 0)[0]
    c = len(reorder_idx)
    n = 0
    s = np.zeros(c, dtype=np.float64)
    ss = np.zeros(c, dtype=np.float64)
    for i in range(0, len(tr), 512):
        idx = tr[i : i + 512]
        batch = np.asarray(images[idx])[:, reorder_idx, :, :].astype(np.float64)
        flat = batch.reshape(len(idx), c, -1)
        s += flat.sum(axis=(0, 2))
        ss += (flat ** 2).sum(axis=(0, 2))
        n += len(idx) * flat.shape[2]
    mean = s / n
    var = ss / n - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-8))
    return mean.astype(np.float32), std.astype(np.float32)


def extract_one(name, images, labels, split, log_rows):
    model, report = B.build(name)
    model = model.to(DEVICE)
    bands, reorder = B.backbone_bands(name)
    reorder = np.asarray(reorder)

    if "imagenet" in name:
        mean, std = train_band_stats(images, split, reorder)
        mean_t = torch.tensor(mean); std_t = torch.tensor(std)
        norm_desc = "train_zscore"
    else:  # ssl4eo: /10000
        mean_t = torch.zeros(len(reorder)); std_t = torch.full((len(reorder),), 10000.0)
        norm_desc = "div10000"
    normalizer = B.Normalizer(norm_desc, mean_t, std_t)

    out_dir = FEATURES / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for split_id, split_name in [(0, "train"), (1, "val"), (2, "test")]:
        sel = np.where(split == split_id)[0]
        feats = []
        with torch.no_grad():
            for i in range(0, len(sel), CHUNK):
                idx = sel[i : i + CHUNK]
                batch = np.asarray(images[idx])[:, reorder, :, :].astype(np.float32)
                x = torch.from_numpy(batch).to(DEVICE)
                x = normalizer(x)
                x = B.resize_to_model(x)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                    f = model(x)
                feats.append(f.float().cpu().numpy().astype(np.float16))
        arr = np.concatenate(feats, axis=0)
        np.save(out_dir / f"{split_name}.npy", arr)
        np.save(out_dir / f"{split_name}_labels.npy", labels[sel].astype(np.int64))
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    row = {
        "backbone": name,
        "n_params": report["n_params"],
        "feat_dim": int(arr.shape[1]),
        "extraction_sec": round(dt, 2),
        "peak_vram_mb": round(peak, 1),
        "norm": norm_desc,
        "bands": "|".join(bands),
        "weight_enum": report.get("weight_enum", "timm_imagenet"),
    }
    log_rows.append(row)
    print(f"[done] {name} dim={arr.shape[1]} {dt:.1f}s vram={peak:.0f}MB")
    return row


def main(selected=None):
    FEATURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    images, labels, split, band_order = load_cache()
    assert band_order == EUROSAT_BAND_ORDER, f"band order mismatch: {band_order}"
    names = selected or B.list_backbones()
    rows = []
    for name in names:
        try:
            extract_one(name, images, labels, split, rows)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {name}: {e}")
            rows.append({"backbone": name, "n_params": "", "feat_dim": "",
                         "extraction_sec": "", "peak_vram_mb": "", "norm": "",
                         "bands": "", "weight_enum": f"ERROR: {e}"})
    # write compute cost
    fields = ["backbone", "n_params", "feat_dim", "extraction_sec", "peak_vram_mb", "norm", "bands", "weight_enum"]
    with open(RESULTS / "compute_cost.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("compute_cost.csv written")


if __name__ == "__main__":
    sel = sys.argv[1:] or None
    main(sel)
