"""End-to-end fine-tuning: r50_imagenet_13 vs r50_ssl4eo_13.

Fills the missing experimental arm (linear probe used frozen features; this
fine-tunes the whole backbone + a linear head).

Protocol (fixed, documented):
  AdamW lr 2e-4, weight decay 0.05, cosine schedule, AMP, batch 32, 300 steps,
  random horizontal+vertical flips. Model selection every 50 steps on a FIXED
  stratified 1,000-image VAL subset (seed 0). TEST evaluated once at the end on
  the selected checkpoint. Nested stratified label subsets reused from the random
  split (data/splits/), so fractions match the linear-probe study.

Memory: images streamed from the uint16 memmap per batch; one model at a time;
batch 32 at 224x224; AMP. Checks nvidia-smi budget is the caller's job; peak VRAM
is recorded per run.

Outputs: results/finetune_runs.csv  (merged by (backbone, fraction, seed), so a subset
of runs can be executed and added later).
Per run: <output-dir>/<run_id>/{config.yaml,metrics.json,confusion_matrix.csv}
         (--output-dir, default experiments/finetune)
Best-validation weights: <checkpoint-dir>/<run_id>.pt
         (--checkpoint-dir, default checkpoints/, which is git-ignored)

Usage: python src/finetune.py [--checkpoint-dir DIR] [--output-dir DIR] backbone:frac:seed ...
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from constants import CLASSES, NUM_CLASSES  # noqa: E402
from datasets.cache import load_cache  # noqa: E402
from datasets.subsets import nested_stratified_subsets, FRACTIONS  # noqa: E402
from evaluation.metrics import summary_metrics  # noqa: E402
from models import backbones as B  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO / "experiments" / "finetune"
DEFAULT_CHECKPOINT_DIR = REPO / "checkpoints"
RESULTS = REPO / "results"
SPLITS = REPO / "data" / "splits"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH = 32
STEPS = 300
SELECT_EVERY = 50
LR = 2e-4
WD = 0.05
VAL_SUBSET = 1000  # fixed stratified val subset for selection


class FineTuneModel(nn.Module):
    def __init__(self, name):
        super().__init__()
        backbone, report = B.build(name)
        for p in backbone.parameters():
            p.requires_grad_(True)
        backbone.train()
        self.backbone = backbone
        self.report = report
        # infer feature dim with a dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1, 13, B.IMG_SIZE_MODEL, B.IMG_SIZE_MODEL)
            feat = backbone(dummy)
        self.head = nn.Linear(feat.shape[1], NUM_CLASSES)

    def forward(self, x):
        return self.head(self.backbone(x))


def train_band_stats(images, split, reorder_idx):
    tr = np.where(split == 0)[0]
    c = len(reorder_idx)
    n = 0
    s = np.zeros(c, dtype=np.float64)
    ss = np.zeros(c, dtype=np.float64)
    for i in range(0, len(tr), 512):
        idx = tr[i:i + 512]
        batch = np.asarray(images[idx])[:, reorder_idx, :, :].astype(np.float64)
        flat = batch.reshape(len(idx), c, -1)
        s += flat.sum(axis=(0, 2))
        ss += (flat ** 2).sum(axis=(0, 2))
        n += len(idx) * flat.shape[2]
    mean = s / n
    var = ss / n - mean ** 2
    return mean.astype(np.float32), np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)


def make_normalizer(name, images, split, reorder):
    if "imagenet" in name:
        mean, std = train_band_stats(images, split, reorder)
        return B.Normalizer("train_zscore", torch.tensor(mean), torch.tensor(std))
    return B.Normalizer("div10000", torch.zeros(len(reorder)), torch.full((len(reorder),), 10000.0))


def load_batch(images, reorder, idx, normalizer, flip=False, rng=None):
    batch = np.asarray(images[idx])[:, reorder, :, :].astype(np.float32)
    x = torch.from_numpy(batch).to(DEVICE)
    x = normalizer(x)
    x = B.resize_to_model(x)
    if flip and rng is not None:
        if rng.random() < 0.5:
            x = torch.flip(x, dims=[3])
        if rng.random() < 0.5:
            x = torch.flip(x, dims=[2])
    return x


def fixed_val_subset(labels, val_global_idx, size, seed=0):
    """Stratified subset of the VAL split global indices, size ~= `size`."""
    rng = np.random.default_rng(seed)
    yv = labels[val_global_idx]
    per = max(1, size // NUM_CLASSES)
    chosen = []
    for c in range(NUM_CLASSES):
        pool = val_global_idx[yv == c]
        k = min(per, len(pool))
        chosen.append(rng.choice(pool, size=k, replace=False))
    return np.sort(np.concatenate(chosen))


@torch.no_grad()
def evaluate(model, images, reorder, global_idx, labels, normalizer):
    model.eval()
    preds = []
    for i in range(0, len(global_idx), 128):
        idx = global_idx[i:i + 128]
        x = load_batch(images, reorder, idx, normalizer)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
    model.train()
    y = labels[global_idx]
    return np.concatenate(preds), y


def train_step(model, opt, sched, scaler, lossfn, x, y):
    """One optimisation step (AMP on CUDA, plain fp32 on CPU). Returns the loss tensor."""
    opt.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        logits = model(x)
        loss = lossfn(logits, y)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    sched.step()
    return loss


def save_checkpoint(state_dict, checkpoint_dir, run_id):
    """Write weights to <checkpoint_dir>/<run_id>.pt, creating the directory if needed."""
    cdir = Path(checkpoint_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    path = cdir / f"{run_id}.pt"
    torch.save(state_dict, path)
    return path


def run_one(name, frac, seed, images, labels, split, subset_idx_map,
            output_dir=DEFAULT_OUTPUT_DIR, checkpoint_dir=DEFAULT_CHECKPOINT_DIR):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    bands, reorder = B.backbone_bands(name)
    reorder = np.asarray(reorder)
    normalizer = make_normalizer(name, images, split, reorder)

    tr_global = np.where(split == 0)[0]
    va_global = np.where(split == 1)[0]
    te_global = np.where(split == 2)[0]

    # labelled train subset: subset indices are into the TRAIN split order.
    sub_local = subset_idx_map[seed][frac]
    train_pool = tr_global[sub_local]
    ytr = labels[train_pool]

    val_sel = fixed_val_subset(labels, va_global, VAL_SUBSET, seed=0)

    model = FineTuneModel(name).to(DEVICE)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    lossfn = nn.CrossEntropyLoss()

    best_val = -1.0
    best_state = None
    t0 = time.time()
    for step in range(1, STEPS + 1):
        bidx = rng.choice(len(train_pool), size=min(BATCH, len(train_pool)), replace=len(train_pool) < BATCH)
        gidx = train_pool[bidx]
        x = load_batch(images, reorder, gidx, normalizer, flip=True, rng=rng)
        y = torch.from_numpy(ytr[bidx]).to(DEVICE)
        loss = train_step(model, opt, sched, scaler, lossfn, x, y)

        if step % SELECT_EVERY == 0 or step == STEPS:
            vp, vy = evaluate(model, images, reorder, val_sel, labels, normalizer)
            vm = summary_metrics(vy, vp, NUM_CLASSES)["macro_f1"]
            if vm > best_val:
                best_val = vm
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{name} f{int(frac*100)} s{seed}] step {step} loss {loss.item():.3f} valF1 {vm:.3f}")

    # restore best, TEST once
    model.load_state_dict(best_state)
    tp, ty = evaluate(model, images, reorder, te_global, labels, normalizer)
    m = summary_metrics(ty, tp, NUM_CLASSES)
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0

    run_id = f"{name}_frac{int(frac*100)}_seed{seed}"
    rdir = Path(output_dir) / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model.state_dict(), checkpoint_dir, run_id)
    cfg = {"backbone": name, "fraction": frac, "seed": seed,
           "n_train_images": int(len(train_pool)), "method": "finetune",
           "lr": LR, "weight_decay": WD, "batch": BATCH, "steps": STEPS,
           "select_every": SELECT_EVERY, "val_subset": int(len(val_sel)),
           "best_val_macro_f1": round(best_val, 4),
           "train_sec": round(dt, 1), "peak_vram_mb": round(peak, 1)}
    (rdir / "config.yaml").write_text("\n".join(f"{k}: {v}" for k, v in cfg.items()))
    (rdir / "metrics.json").write_text(json.dumps(
        {k: v for k, v in m.items() if k != "confusion_matrix"}, indent=2))
    cm = np.array(m["confusion_matrix"])
    with open(rdir / "confusion_matrix.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow([""] + CLASSES)
        for ci, crow in zip(CLASSES, cm):
            wcsv.writerow([ci] + crow.tolist())

    del model, best_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    row = {"backbone": name, "fraction": frac, "seed": seed,
           "n_train_images": int(len(train_pool)), "method": "finetune",
           "best_val_macro_f1": round(best_val, 4),
           "test_accuracy": round(m["accuracy"], 4),
           "test_macro_f1": round(m["macro_f1"], 4),
           "train_sec": round(dt, 1), "peak_vram_mb": round(peak, 1)}
    print(f"[ft-done] {run_id} testAcc={m['accuracy']:.3f} F1={m['macro_f1']:.3f} "
          f"{dt:.0f}s vram={peak:.0f}MB")
    return row


def merge_rows(new_rows):
    """Merge new rows into results/finetune_runs.csv keyed by (backbone,fraction,seed)."""
    path = RESULTS / "finetune_runs.csv"
    existing = {}
    fields = ["backbone", "fraction", "seed", "n_train_images", "method",
              "best_val_macro_f1", "test_accuracy", "test_macro_f1", "train_sec", "peak_vram_mb"]
    if path.exists():
        with open(path) as f:
            for r in csv.DictReader(f):
                existing[(r["backbone"], r["fraction"], r["seed"])] = r
    for r in new_rows:
        existing[(str(r["backbone"]), str(r["fraction"]), str(r["seed"]))] = {k: r[k] for k in fields}
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k in sorted(existing):
            w.writerow(existing[k])
    print(f"finetune_runs.csv now has {len(existing)} rows")


def main(jobs, output_dir=DEFAULT_OUTPUT_DIR, checkpoint_dir=DEFAULT_CHECKPOINT_DIR):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    images, labels, split, _ = load_cache()
    tr_global = np.where(split == 0)[0]
    ytr_ref = labels[tr_global]
    seeds = sorted({j[2] for j in jobs})
    subset_idx_map = {s: nested_stratified_subsets(ytr_ref, FRACTIONS, seed=s) for s in seeds}
    rows = []
    for (name, frac, seed) in jobs:
        rows.append(run_one(name, frac, seed, images, labels, split, subset_idx_map,
                            output_dir=output_dir, checkpoint_dir=checkpoint_dir))
        merge_rows(rows)  # checkpoint after each job


def parse_jobs(argv):
    """argv like: r50_imagenet_13:0.01:0 r50_ssl4eo_13:0.10:0 ..."""
    jobs = []
    for a in argv:
        name, frac, seed = a.split(":")
        jobs.append((name, float(frac), int(seed)))
    return jobs


def build_parser():
    import argparse
    ap = argparse.ArgumentParser(description="Full fine-tuning on EuroSAT (not yet run on real data).")
    ap.add_argument("jobs", nargs="+", help="backbone:fraction:seed, e.g. r50_ssl4eo_13:0.01:0")
    ap.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR,
                    help="directory for best-validation weights (default: checkpoints/, git-ignored)")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                    help="directory for per-run config, metrics and confusion matrix "
                         "(default: experiments/finetune)")
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    main(parse_jobs(args.jobs), output_dir=args.output_dir, checkpoint_dir=args.checkpoint_dir)
