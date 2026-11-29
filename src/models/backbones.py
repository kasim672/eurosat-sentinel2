"""Build frozen backbones and their input transforms.

Backbones (feature extractors, all pooled to a vector):
  r50_imagenet_rgb      timm resnet50 pretrained ImageNet, 3ch (RGB)
  r50_imagenet_13       timm resnet50 pretrained ImageNet, in_chans=13
  r50_ssl4eo_rgb        torchgeo ResNet50_Weights.SENTINEL2_RGB_MOCO, 3ch
  r50_ssl4eo_13         torchgeo ResNet50_Weights.SENTINEL2_ALL_MOCO, 13ch
  vit_imagenet_rgb      timm vit_small_patch16_224 ImageNet, 3ch
  vit_imagenet_13       timm vit_small_patch16_224 ImageNet, in_chans=13
  vit_ssl4eo_13         torchgeo ViTSmall16_Weights.SENTINEL2_ALL_MOCO, 13ch

timm in_chans adaptation: when in_chans != 3, timm (timm.models._manipulate /
adapt_input_conv) sums the pretrained 3-channel conv weights over the input dim
and repeats the mean across the new channels so total signal is preserved.
Documented in docs/data_and_models.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constants import (  # noqa: E402
    EUROSAT_BAND_ORDER, RGB_BANDS, SSL4EO_BAND_ORDER, IMG_SIZE_MODEL, band_indices,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])


def list_backbones():
    return [
        "r50_imagenet_rgb", "r50_imagenet_13",
        "r50_ssl4eo_rgb", "r50_ssl4eo_13",
        "vit_imagenet_rgb", "vit_imagenet_13",
        "vit_ssl4eo_13",
    ]


def backbone_bands(name: str):
    """(band_names, reorder_indices_from_file) for the given backbone."""
    if name.endswith("rgb"):
        return RGB_BANDS, band_indices(RGB_BANDS)
    if "ssl4eo" in name:  # 13-band SSL4EO -> needs SSL4EO order
        return SSL4EO_BAND_ORDER, band_indices(SSL4EO_BAND_ORDER)
    # ImageNet 13-band: keep file order
    return EUROSAT_BAND_ORDER, band_indices(EUROSAT_BAND_ORDER)


def _report_load(name, msg):
    print(f"[weights:{name}] {msg}")


def build(name: str):
    """Return (model, load_report_dict). Model outputs pooled feature vector."""
    import timm

    report = {"name": name, "missing_keys": [], "unexpected_keys": []}

    if name.startswith("r50"):
        in_chans = 3 if name.endswith("rgb") else 13
        if "imagenet" in name:
            model = timm.create_model(
                "resnet50", pretrained=True, in_chans=in_chans, num_classes=0, global_pool="avg"
            )
        else:  # ssl4eo
            from torchgeo.models import ResNet50_Weights, resnet50
            w = ResNet50_Weights.SENTINEL2_RGB_MOCO if name.endswith("rgb") else ResNet50_Weights.SENTINEL2_ALL_MOCO
            model = resnet50(weights=w)
            model.reset_classifier(0, "avg")
            report["weight_enum"] = str(w)
    elif name.startswith("vit"):
        in_chans = 3 if name.endswith("rgb") else 13
        if "imagenet" in name:
            model = timm.create_model(
                "vit_small_patch16_224", pretrained=True, in_chans=in_chans, num_classes=0
            )
        else:
            from torchgeo.models import ViTSmall16_Weights, vit_small_patch16_224
            w = ViTSmall16_Weights.SENTINEL2_ALL_MOCO
            model = vit_small_patch16_224(weights=w)
            model.reset_classifier(0)
            report["weight_enum"] = str(w)
    else:
        raise ValueError(name)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    report["n_params"] = int(sum(p.numel() for p in model.parameters()))
    return model, report


class Normalizer:
    """Per-band normalization. ImageNet models: z-score from TRAIN stats.
    SSL4EO models: divide by 10000 (reflectance) then the weight transform's mean/std
    if available; we fall back to /10000 which matches torchgeo S2 preprocessing."""

    def __init__(self, mode: str, mean: torch.Tensor, std: torch.Tensor):
        self.mode = mode
        self.mean = mean
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] float
        m = self.mean.to(x.device).view(1, -1, 1, 1)
        s = self.std.to(x.device).view(1, -1, 1, 1)
        return (x - m) / s


def resize_to_model(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=(IMG_SIZE_MODEL, IMG_SIZE_MODEL), mode="bilinear", align_corners=False)
