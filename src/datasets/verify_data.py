"""Verify data + model facts and emit JSON evidence for docs/data_and_models.md.

Writes results/data_facts.json and results/model_facts.json. Everything printed
here must come from the installed packages / cached data -- no hardcoded numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from constants import EUROSAT_BAND_ORDER, SSL4EO_BAND_ORDER, RGB_BANDS, band_indices  # noqa: E402

RESULTS = REPO / "results"


def verify_data() -> dict:
    from datasets.cache import load_cache  # type: ignore

    images, labels, split, band_order = load_cache()
    N = images.shape[0]
    # sample a few images for dtype/range without loading all into RAM
    sample = np.asarray(images[:64]).astype(np.int64)
    facts = {
        "N_total": int(N),
        "image_shape": list(images.shape[1:]),
        "dtype": str(images.dtype),
        "band_order_in_file": band_order,
        "value_min_sample": int(sample.min()),
        "value_max_sample": int(sample.max()),
        "n_train": int((split == 0).sum()),
        "n_val": int((split == 1).sum()),
        "n_test": int((split == 2).sum()),
        "num_classes": int(len(np.unique(labels))),
        "class_counts_train": np.bincount(labels[split == 0]).tolist(),
        "rgb_band_indices_in_file": band_indices(RGB_BANDS),
        "ssl4eo_reorder_indices_from_file": band_indices(SSL4EO_BAND_ORDER),
    }
    return facts


def verify_models() -> dict:
    out: dict = {"errors": []}
    try:
        import torchgeo
        out["torchgeo_version"] = torchgeo.__version__
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"import torchgeo: {e}")
        return out

    from torchgeo.models import ResNet50_Weights, ViTSmall16_Weights

    def enum_info(weights_enum, names):
        info = {}
        for name in names:
            w = getattr(weights_enum, name, None)
            if w is None:
                info[name] = "MISSING"
                continue
            meta = dict(w.meta)
            bands = meta.get("bands")
            # transform / normalization
            tfm = None
            norm_mean = norm_std = None
            try:
                import torch as _t
                t = w.transforms  # nn.Sequential property
                tfm = repr(t)
                for mod in t.modules():
                    if mod.__class__.__name__ == "Normalize":
                        mm = getattr(mod, "mean", None)
                        ss = getattr(mod, "std", None)
                        norm_mean = mm.flatten().tolist() if _t.is_tensor(mm) else (list(mm) if mm is not None else None)
                        norm_std = ss.flatten().tolist() if _t.is_tensor(ss) else (list(ss) if ss is not None else None)
            except Exception as e:  # noqa: BLE001
                tfm = f"transforms error: {e}"
            info[name] = {
                "in_chans": meta.get("in_chans"),
                "bands": bands,
                "num_bands": len(bands) if bands else None,
                "transform_repr": tfm[:2000] if tfm else None,
                "norm_mean": norm_mean,
                "norm_std": norm_std,
                "meta_keys": sorted(meta.keys()),
            }
        return info

    out["ResNet50"] = enum_info(
        ResNet50_Weights, ["SENTINEL2_RGB_MOCO", "SENTINEL2_ALL_MOCO"]
    )
    # enumerate all ViTSmall16 weight member names for RGB availability check
    vit_names = [m.name for m in ViTSmall16_Weights]
    out["ViTSmall16_all_members"] = vit_names
    want_vit = [n for n in ["SENTINEL2_ALL_MOCO", "SENTINEL2_RGB_MOCO"]]
    out["ViTSmall16"] = enum_info(ViTSmall16_Weights, want_vit)
    out["vit_rgb_ssl4eo_available"] = "SENTINEL2_RGB_MOCO" in vit_names
    return out


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "models"):
        mf = verify_models()
        (RESULTS / "model_facts.json").write_text(json.dumps(mf, indent=2))
        print("model_facts.json written")
    if which in ("all", "data"):
        df = verify_data()
        (RESULTS / "data_facts.json").write_text(json.dumps(df, indent=2))
        print("data_facts.json written")
