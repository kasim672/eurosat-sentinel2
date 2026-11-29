"""Cache EuroSAT MS into a uint16 memmap so later passes don't re-read 27k GeoTIFFs.

Produces under data/cache/:
  images.mmap        : uint16 array [N, 13, 64, 64] in EUROSAT_BAND_ORDER
  meta.npz           : labels[N] int64, names[N] str, split[N] int8
                       (0=train,1=val,2=test), band_order (str list)

The zip layout is EuroSATallBands/<Class>/<Class>_<id>.tif. The split .txt lists
use the ".jpg" extension; we map by basename stem to the ".tif" file.

Reads one GeoTIFF at a time (rasterio) and writes straight into the memmap, so
peak RAM stays tiny regardless of dataset size (memory rule).
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from constants import CLASS_TO_IDX, EUROSAT_BAND_ORDER, NUM_CLASSES  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "eurosat"
CACHE = REPO / "data" / "cache"
ZIP = DATA / "EuroSATallBands.zip"
SPLIT_FILES = {0: "eurosat-train.txt", 1: "eurosat-val.txt", 2: "eurosat-test.txt"}


def _read_split_stems(split_id: int) -> list[str]:
    lines = (DATA / SPLIT_FILES[split_id]).read_text().split()
    return [Path(x).stem for x in lines if x.strip()]


def _unzip(dest: Path) -> Path:
    """Unzip to dest/EuroSAT_extracted once; return the dir containing class folders."""
    extract_dir = dest / "EuroSAT_extracted"
    marker = extract_dir / ".extracted"
    if marker.exists():
        return extract_dir
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as zf:
        zf.extractall(extract_dir)
    marker.write_text("ok")
    return extract_dir


def _find_tifs(extract_dir: Path) -> dict[str, Path]:
    """Map stem -> tif path for all class/*.tif under the extracted tree."""
    out: dict[str, Path] = {}
    for tif in extract_dir.rglob("*.tif"):
        out[tif.stem] = tif
    return out


def build_cache(force: bool = False) -> dict:
    import rasterio

    CACHE.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE / "meta.npz"
    mmap_path = CACHE / "images.mmap"
    if meta_path.exists() and mmap_path.exists() and not force:
        m = np.load(meta_path, allow_pickle=True)
        return {"N": int(m["labels"].shape[0]), "cached": True}

    extract_dir = _unzip(CACHE)
    tif_map = _find_tifs(extract_dir)

    # Build the ordered record list from the three split files.
    records: list[tuple[str, int, int]] = []  # (stem, label, split_id)
    for split_id in (0, 1, 2):
        for stem in _read_split_stems(split_id):
            cls = stem.rsplit("_", 1)[0]
            if cls not in CLASS_TO_IDX:
                raise ValueError(f"Unknown class in split: {cls}")
            if stem not in tif_map:
                raise FileNotFoundError(f"No tif for {stem}")
            records.append((stem, CLASS_TO_IDX[cls], split_id))

    N = len(records)
    images = np.memmap(mmap_path, dtype=np.uint16, mode="w+", shape=(N, 13, 64, 64))
    labels = np.zeros(N, dtype=np.int64)
    split = np.zeros(N, dtype=np.int8)
    names = np.array([r[0] for r in records], dtype=object)

    for i, (stem, label, split_id) in enumerate(records):
        with rasterio.open(tif_map[stem]) as src:
            arr = src.read()  # [bands, H, W], band order = file order
        if arr.shape[0] != 13:
            raise ValueError(f"{stem}: expected 13 bands got {arr.shape[0]}")
        images[i] = arr.astype(np.uint16)
        labels[i] = label
        split[i] = split_id
        if i % 2000 == 0:
            images.flush()
    images.flush()

    np.savez(
        meta_path,
        labels=labels,
        split=split,
        names=names,
        band_order=np.array(EUROSAT_BAND_ORDER, dtype=object),
        shape=np.array([N, 13, 64, 64]),
    )
    return {
        "N": N,
        "cached": False,
        "n_train": int((split == 0).sum()),
        "n_val": int((split == 1).sum()),
        "n_test": int((split == 2).sum()),
        "num_classes": NUM_CLASSES,
    }


def load_cache():
    m = np.load(CACHE / "meta.npz", allow_pickle=True)
    N = int(m["shape"][0])
    images = np.memmap(CACHE / "images.mmap", dtype=np.uint16, mode="r", shape=(N, 13, 64, 64))
    return images, m["labels"], m["split"], list(m["band_order"])


if __name__ == "__main__":
    import json

    info = build_cache(force="--force" in sys.argv)
    print(json.dumps(info, indent=2))
