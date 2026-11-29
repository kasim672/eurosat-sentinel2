"""Project-wide constants: EuroSAT bands, classes, and SSL4EO band ordering.

All facts here are VERIFIED against the TorchGeo source and the EuroSAT files by
`src/datasets/verify_data.py`; see docs/data_and_models.md for the evidence.
"""
from __future__ import annotations

# EuroSAT MS stores 13 Sentinel-2 bands in this physical band order in each GeoTIFF.
# (TorchGeo EuroSAT.all_band_names). B8A is stored LAST.
EUROSAT_BAND_ORDER = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08",
    "B09", "B10", "B11", "B12", "B08A",
]

# SSL4EO-S12 / torchgeo Sentinel-2 "all bands" weights expect this order:
# B1-B8, B8A, B9-B12 (B8A sits after B08, before B09).
SSL4EO_BAND_ORDER = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08",
    "B08A", "B09", "B10", "B11", "B12",
]

# RGB = (B04, B03, B02) = red, green, blue.
RGB_BANDS = ["B04", "B03", "B02"]

# 10 EuroSAT classes (alphabetical = label index order we use everywhere).
CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

IMG_SIZE_NATIVE = 64
IMG_SIZE_MODEL = 224


def band_indices(target_order: list[str], source_order: list[str] = EUROSAT_BAND_ORDER) -> list[int]:
    """Return indices into `source_order` that produce `target_order`.

    Example: band_indices(RGB_BANDS) -> positions of B04,B03,B02 in the stored file.
    """
    pos = {b: i for i, b in enumerate(source_order)}
    missing = [b for b in target_order if b not in pos]
    if missing:
        raise KeyError(f"Bands not in source order: {missing}")
    return [pos[b] for b in target_order]
