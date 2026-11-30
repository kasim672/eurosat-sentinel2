"""LoRA fine-tuning of the SSL4EO-S12 ViT-S/16 on EuroSAT.

Low-rank adapters (peft) are attached to the attention projections of every transformer block.
The pretrained weights stay frozen. The adapters and a new linear head are trained. The protocol
(optimiser, schedule, batch size, steps, selection on a fixed validation subset, one test
evaluation, nested label subsets) is the one of src/finetune.py; only the trainable parameters
differ.

Default adapter: rank 8, alpha 16, dropout 0.05, target modules `attn.qkv` and `attn.proj`
(module names checked on the timm ViT-S/16 structure that TorchGeo uses).

Per run: <output-dir>/<run_id>/{config.yaml,metrics.json,confusion_matrix.csv}
Adapter and head weights (trainable parameters only): <checkpoint-dir>/<run_id>.pt
Summary rows: results/lora_runs.csv, merged by (backbone, method, split, fraction, seed).

Usage: python src/lora_finetune.py [--rank R] [--alpha A] [--split random|spatial]
           [--checkpoint-dir DIR] [--output-dir DIR] vit_ssl4eo_13:frac:seed ...
Not yet run on real data: only a two-step test on synthetic tensors exists.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import finetune as ft  # noqa: E402
from constants import NUM_CLASSES  # noqa: E402
from models import backbones as B  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO / "experiments" / "lora"
DEFAULT_CHECKPOINT_DIR = REPO / "checkpoints" / "lora"
LORA_RESULTS = REPO / "results" / "lora_runs.csv"
LORA_FIELDS = ft.BASE_FIELDS + ["lora_rank", "lora_alpha"] + ft.RESULT_FIELDS
RANK = 8
ALPHA = 16
DROPOUT = 0.05
TARGET_MODULES = ("attn.qkv", "attn.proj")
SUPPORTED = ("vit_ssl4eo_13", "vit_imagenet_13", "vit_imagenet_rgb")


class LoraClassifier(nn.Module):
    """Frozen backbone with low-rank adapters, plus a trainable linear head."""

    def __init__(self, backbone, feat_dim, rank=RANK, alpha=ALPHA, dropout=DROPOUT,
                 target_modules=TARGET_MODULES):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        for p in backbone.parameters():
            p.requires_grad_(False)
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                         target_modules=list(target_modules), bias="none")
        self.backbone = get_peft_model(backbone, cfg)
        self.head = nn.Linear(feat_dim, NUM_CLASSES)
        self.train()

    def forward(self, x):
        return self.head(self.backbone(x))


def build_model(name, rank=RANK, alpha=ALPHA, dropout=DROPOUT):
    if name not in SUPPORTED:
        raise ValueError(f"LoRA is implemented for ViT backbones {SUPPORTED}, got {name}")
    backbone, _ = B.build(name)
    with torch.no_grad():
        feat_dim = backbone(torch.zeros(1, 13 if name.endswith("13") else 3,
                                        B.IMG_SIZE_MODEL, B.IMG_SIZE_MODEL)).shape[1]
    return LoraClassifier(backbone, feat_dim, rank=rank, alpha=alpha, dropout=dropout)


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main(jobs, output_dir=DEFAULT_OUTPUT_DIR, checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
         split_name="random", steps=ft.STEPS, select_every=ft.SELECT_EVERY,
         rank=RANK, alpha=ALPHA):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    factory = lambda n: build_model(n, rank=rank, alpha=alpha)  # noqa: E731
    for rows in ft.run_jobs(jobs, ft.run_one, split_name=split_name, output_dir=output_dir,
                            checkpoint_dir=checkpoint_dir, steps=steps, select_every=select_every,
                            model_factory=factory, method="lora", trainable_only=True,
                            extra={"lora_rank": rank, "lora_alpha": alpha}):
        ft.merge_rows(rows, path=LORA_RESULTS, fields=LORA_FIELDS)


def build_parser():
    import argparse
    ap = argparse.ArgumentParser(description="LoRA fine-tuning of the SSL4EO ViT-S on EuroSAT "
                                             "(not yet run on real data).")
    ap.add_argument("jobs", nargs="+", help="backbone:fraction:seed, e.g. vit_ssl4eo_13:0.01:0")
    ap.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR,
                    help="directory for adapter and head weights (default: checkpoints/lora, git-ignored)")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                    help="directory for per-run config, metrics and confusion matrix "
                         "(default: experiments/lora)")
    ap.add_argument("--rank", type=int, default=RANK, help=f"LoRA rank (default {RANK})")
    ap.add_argument("--alpha", type=int, default=ALPHA, help=f"LoRA alpha (default {ALPHA})")
    ft.add_common_args(ap)
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    main(ft.parse_jobs(args.jobs), output_dir=args.output_dir, checkpoint_dir=args.checkpoint_dir,
         split_name=args.split, steps=args.steps, select_every=args.select_every,
         rank=args.rank, alpha=args.alpha)
