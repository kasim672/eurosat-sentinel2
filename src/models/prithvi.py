"""Prithvi-EO-2.0 encoder and the EuroSAT band adapter.

Weights and model code come from the official Hugging Face repository
`ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL` (licence Apache-2.0, files `Prithvi_EO_V2_100M_TL.pt`,
`prithvi_mae.py`, `config.json`). The published model code is imported from the downloaded
snapshot; TerraTorch is not used.

Input contract (model card and `config.json`):
  six bands in this order: Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2
  (HLS names B02, B03, B04, B05, B06, B07; Sentinel-2 names B02, B03, B04, B8A, B11, B12),
  reflectance scaled by 10,000, normalised with the mean and std stored in `config.json`:
  (x - mean) / std with the raw digital numbers (`inference.py` applies the same rule).

EuroSAT files store 13 bands in the order B01..B08, B09, B10, B11, B12, B08A.
The six Prithvi bands are therefore at indices [1, 2, 3, 12, 10, 11].
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constants import EUROSAT_BAND_ORDER, IMG_SIZE_MODEL, band_indices  # noqa: E402

PRITHVI_REPO_ID = "ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL"
PRITHVI_WEIGHTS = "Prithvi_EO_V2_100M_TL.pt"
# Sentinel-2 names of the six Prithvi bands, in Prithvi order.
PRITHVI_BANDS_S2 = ["B02", "B03", "B04", "B08A", "B11", "B12"]
EUROSAT_TO_PRITHVI = band_indices(PRITHVI_BANDS_S2, EUROSAT_BAND_ORDER)  # [1, 2, 3, 12, 10, 11]


def snapshot_dir(path: str | os.PathLike | None = None) -> Path:
    """Local snapshot of the Hugging Face repository (no network access)."""
    if path is not None:
        return Path(path)
    if os.environ.get("PRITHVI_DIR"):
        return Path(os.environ["PRITHVI_DIR"])
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(PRITHVI_REPO_ID, local_files_only=True,
                                  allow_patterns=[PRITHVI_WEIGHTS, "config.json", "prithvi_mae.py"]))


def load_config(path=None) -> dict:
    return json.loads((snapshot_dir(path) / "config.json").read_text())["pretrained_cfg"]


class PrithviNormalizer:
    """(x - mean) / std on raw reflectance x 10,000, per Prithvi band."""

    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) / self.std.to(x.device)


def eurosat_to_prithvi(x13: torch.Tensor, normalizer: PrithviNormalizer,
                       size: int = IMG_SIZE_MODEL) -> torch.Tensor:
    """EuroSAT batch [B, 13, H, W] (file band order, raw uint16 values as float) to the Prithvi
    input [B, 6, size, size]: band selection, Prithvi normalisation, bilinear resize."""
    if x13.shape[1] != 13:
        raise ValueError(f"expected 13 bands in EuroSAT file order, got {x13.shape[1]}")
    x = x13[:, EUROSAT_TO_PRITHVI].float()
    x = normalizer(x)
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def _import_model_code(path=None):
    src = snapshot_dir(path) / "prithvi_mae.py"
    spec = importlib.util.spec_from_file_location("prithvi_mae_official", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PrithviFeatures(nn.Module):
    """Frozen Prithvi encoder for single-date input. Returns a pooled feature vector:
    the mean of the patch tokens concatenated with the class token (2 x embed_dim)."""

    def __init__(self, encoder: nn.Module, embed_dim: int):
        super().__init__()
        self.encoder = encoder
        self.embed_dim = embed_dim
        self.feature_dim = 2 * embed_dim

    @torch.no_grad()
    def forward(self, x6: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder.forward_features(x6)[-1]  # [B, 1 + N, D], final norm applied
        return torch.cat([tokens[:, 1:].mean(1), tokens[:, 0]], dim=1)


def build_prithvi(path=None, pretrained: bool = True, device="cpu"):
    """Return (PrithviFeatures, normalizer, report). num_frames is set to 1 (single date)."""
    snap = snapshot_dir(path)
    cfg = load_config(snap)
    code = _import_model_code(snap)
    enc_kwargs = {k: cfg[k] for k in ("img_size", "patch_size", "in_chans", "embed_dim", "depth",
                                      "num_heads", "mlp_ratio", "coords_encoding",
                                      "coords_scale_learn")}
    enc_kwargs["num_frames"] = 1
    encoder = code.PrithviViT(**enc_kwargs)
    report = {"repo": PRITHVI_REPO_ID, "bands": cfg["bands"], "missing": [], "unexpected": []}
    if pretrained:
        sd = torch.load(snap / PRITHVI_WEIGHTS, map_location="cpu", weights_only=True)
        enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        # Fixed sin/cos tables depend on the number of frames; they are rebuilt for one frame.
        enc_sd = {k: v for k, v in enc_sd.items() if k != "pos_embed"}
        res = encoder.load_state_dict(enc_sd, strict=False)
        report["missing"], report["unexpected"] = list(res.missing_keys), list(res.unexpected_keys)
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()
    model = PrithviFeatures(encoder, cfg["embed_dim"]).to(device).eval()
    report["n_params"] = int(sum(p.numel() for p in encoder.parameters()))
    return model, PrithviNormalizer(cfg["mean"], cfg["std"]), report
