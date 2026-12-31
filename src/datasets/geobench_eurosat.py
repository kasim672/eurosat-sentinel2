"""Loader for GEO-Bench m-eurosat (classification_v1.0), read without the geobench package.

Layout after unzipping `m-eurosat.zip` into data/geobench/:
  m-eurosat/id_<n>.hdf5   one file per image, 13 datasets (one per band, 64 x 64) and a pickled
                          attribute with the label
  m-eurosat/default_partition.json   {"train": [...], "valid": [...], "test": [...]}
  m-eurosat/<f>x_train_partition.json  label-fraction partitions published by GEO-Bench
  m-eurosat/task_specs.pkl           class names

Pickled metadata are read with a restricted unpickler that maps every non-builtin class to an
inert stub, so no code from the pickle is executed.

Band order. The HDF5 dataset names of this release read "01 - Coastal aerosol", "02 - Blue", ...,
"08 - NIR", "08A - Vegetation Red Edge", "09 - Water vapour", "10 - SWIR - Cirrus", "11 - SWIR",
"12 - SWIR". The names do not describe the data. Per-band means
measured on 300 samples (see `check_band_order`) agree with EuroSAT only if the dataset at
position i (in the sorted name order above) holds the EuroSAT file band i, that is
B01..B08, B09, B10, B11, B12, B08A (B08A last). The names at positions 9 to 13 are therefore
not used as band labels. `read_sample` returns the 13 arrays in this positional order, the same
as the EuroSAT files of this repository; reorder with `constants.band_indices` as for EuroSAT.
"""
from __future__ import annotations

import ast
import io
import json
import pickle
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO / "data" / "geobench" / "m-eurosat"

# GEO-Bench class names mapped to the class names used in this repository (src/constants.py).
CLASS_NAME_MAP = {
    "Industrial Buildings": "Industrial", "Residential Buildings": "Residential",
    "Annual Crop": "AnnualCrop", "Permanent Crop": "PermanentCrop", "River": "River",
    "Sea and Lake": "SeaLake", "Herbaceous Vegetation": "HerbaceousVegetation",
    "Highway": "Highway", "Pasture": "Pasture", "Forest": "Forest",
}
POSITIONAL_BAND_KEYS = [
    "01 - Coastal aerosol", "02 - Blue", "03 - Green", "04 - Red", "05 - Vegetation Red Edge",
    "06 - Vegetation Red Edge", "07 - Vegetation Red Edge", "08 - NIR",
    "08A - Vegetation Red Edge", "09 - Water vapour", "10 - SWIR - Cirrus", "11 - SWIR", "12 - SWIR",
]
SPLIT_KEYS = {"train": "train", "val": "valid", "test": "test"}


class _Stub:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def __setstate__(self, state):
        self.state = state


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "builtins":
            return super().find_class(module, name)
        return type(name, (_Stub,), {})


def _safe_loads(raw: bytes):
    return _SafeUnpickler(io.BytesIO(raw)).load()


def class_names_geobench(root=DEFAULT_ROOT) -> list[str]:
    with open(Path(root) / "task_specs.pkl", "rb") as f:
        spec = _SafeUnpickler(f).load()
    return list(spec.state["label_type"].state["_class_names"])


def class_names(root=DEFAULT_ROOT) -> list[str]:
    """Class names in GEO-Bench label order, in the naming of this repository."""
    return [CLASS_NAME_MAP[n] for n in class_names_geobench(root)]


def label_to_repo_index(root=DEFAULT_ROOT) -> np.ndarray:
    """Array t with t[geobench_label] = index in src/constants.CLASSES."""
    from constants import CLASSES
    return np.array([CLASSES.index(n) for n in class_names(root)], dtype=np.int64)


def read_sample(path: Path) -> tuple[np.ndarray, int]:
    """One HDF5 file -> (array [13, 64, 64] float32 in EuroSAT file band order, GEO-Bench label)."""
    import h5py
    with h5py.File(path, "r") as f:
        missing = [k for k in POSITIONAL_BAND_KEYS if k not in f]
        if missing:
            raise KeyError(f"{path.name}: missing band datasets {missing}")
        x = np.stack([np.asarray(f[k], dtype=np.float32) for k in POSITIONAL_BAND_KEYS], axis=0)
        meta = _safe_loads(ast.literal_eval(f.attrs["pickle"]))
    return x, int(meta["label"])


def partition(root=DEFAULT_ROOT, split="train") -> list[str]:
    d = json.loads((Path(root) / "default_partition.json").read_text())
    return list(d[SPLIT_KEYS[split]])


def load_split(split: str, root=DEFAULT_ROOT, limit: int | None = None):
    """Whole split into memory: (X float32 [N, 13, 64, 64], y int64 in repository class order,
    ids). The full set is 4,000 x 13 x 64 x 64 x 4 B = 852 MB; run under the heavy-job lock."""
    root = Path(root)
    ids = partition(root, split)[:limit]
    table = label_to_repo_index(root)
    X = np.empty((len(ids), 13, 64, 64), dtype=np.float32)
    y = np.empty(len(ids), dtype=np.int64)
    for i, sid in enumerate(ids):
        X[i], lab = read_sample(root / f"{sid}.hdf5")
        y[i] = table[lab]
    return X, y, ids


def check_band_order(X: np.ndarray, eurosat_images: np.ndarray, tol: float = 0.25) -> dict:
    """Compare per-band means of m-eurosat with EuroSAT, both in EuroSAT file band order
    (B01..B08, B09..B12, B08A). Returns the relative differences and whether all are below `tol`.
    A swap of two bands changes the means by far more than `tol` (B10 is about 12 and B08A
    about 2,600 digital numbers). Run it on a sample before using the loader on new data."""
    a = X.mean(axis=(0, 2, 3))
    b = eurosat_images.astype(np.float64).mean(axis=(0, 2, 3))
    rel = np.abs(a - b) / np.maximum(b, 1.0)
    return {"relative_difference": rel.round(4).tolist(), "ok": bool((rel < tol).all())}
