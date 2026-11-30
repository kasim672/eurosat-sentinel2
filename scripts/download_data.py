"""Download the data and weights used in this repository.

Usage:
    python scripts/download_data.py splits       # six split lists, 1,044,857 bytes in total
    python scripts/download_data.py eurosat      # EuroSAT archive, 2,067,725,275 bytes
    python scripts/download_data.py prithvi      # Prithvi-EO-2.0-100M-TL files, about 455 MB
    python scripts/download_data.py geobench     # GEO-Bench m-eurosat archive, 275,741,001 bytes

The EuroSAT archive and the split lists are streamed with `src/common/download.py`,
which checks the byte count (and the SHA-256 checksum of the archive). The Prithvi
and m-eurosat downloads use `huggingface_hub` with pinned revisions and an explicit
file list; the large files are then checked against the byte count and SHA-256
checksum below, which were read from the Hugging Face file listing. Set the
environment variable DOWNLOAD_LOG to a file name to append one provenance line
per downloaded file.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from common.download import DownloadError, download, file_digest  # noqa: E402

EUROSAT_URL = "https://huggingface.co/datasets/torchgeo/eurosat/resolve/main/EuroSATallBands.zip"
EUROSAT_BYTES = 2067725275
EUROSAT_SHA256 = "751f070f9bffa2eed48b24ca2dd0b02959280c08837e8c9a5532a67ba611df59"

EUROSAT_REVISION = "68508cef507a0dca26a913adda91d5fc60b28d89"
SPLIT_BYTES = {
    "eurosat-train.txt": 313605, "eurosat-val.txt": 104659, "eurosat-test.txt": 104163,
    "eurosat-spatial-train.txt": 316710, "eurosat-spatial-val.txt": 99786,
    "eurosat-spatial-test.txt": 105934,
}

PRITHVI_REPO = "ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL"
PRITHVI_REVISION = "2c84e383194986040f883cc43d7869002c425e1b"
PRITHVI_FILES = ["Prithvi_EO_V2_100M_TL.pt", "config.json", "prithvi_mae.py",
                 "inference.py", "README.md", "requirements.txt"]

PRITHVI_CHECKS = {"Prithvi_EO_V2_100M_TL.pt": (454660610,
                  "d45406d5fc51af1d9657d48f2e2c3ff077408a2e1113f9a242889a4fe4469b17")}

GEOBENCH_REPO = "recursix/geo-bench-1.0"
GEOBENCH_REVISION = "1e5754337032f097396db62cc15a5ff88f4618e8"
GEOBENCH_FILES = ["classification_v1.0/m-eurosat.zip", "README.md"]
GEOBENCH_ZIP = "classification_v1.0/m-eurosat.zip"
GEOBENCH_CHECK = (275741001, "ea1d66258e7a789b24e9f7cfdf7498f3c12129f7725e4710a73547db72329804")


def _check(path: Path, size: int, sha256: str) -> None:
    if path.stat().st_size != size:
        raise DownloadError(f"{path}: expected {size} bytes, found {path.stat().st_size}")
    got = file_digest(path)
    if got != sha256:
        raise DownloadError(f"{path}: sha256 mismatch, expected {sha256}, got {got}")


def get_splits() -> None:
    base = f"https://huggingface.co/datasets/torchgeo/eurosat/resolve/{EUROSAT_REVISION}/"
    for name, size in SPLIT_BYTES.items():
        download(base + name, REPO / "data" / "eurosat" / name, expected_size=size)
    print("split lists verified in", REPO / "data" / "eurosat")


def get_eurosat() -> None:
    dest = download(EUROSAT_URL, REPO / "data" / "eurosat" / "EuroSATallBands.zip",
                    expected_size=EUROSAT_BYTES, sha256=EUROSAT_SHA256)
    print("EuroSAT archive verified:", dest)


def get_prithvi() -> None:
    from huggingface_hub import snapshot_download

    path = snapshot_download(PRITHVI_REPO, revision=PRITHVI_REVISION, allow_patterns=PRITHVI_FILES)
    for name, (size, sha) in PRITHVI_CHECKS.items():
        _check(Path(path) / name, size, sha)
    print("Prithvi files verified in", path, "(set PRITHVI_DIR to use another location)")


def get_geobench() -> None:
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(GEOBENCH_REPO, repo_type="dataset",
                                  revision=GEOBENCH_REVISION, allow_patterns=GEOBENCH_FILES))
    _check(path / GEOBENCH_ZIP, *GEOBENCH_CHECK)
    target = REPO / "data" / "geobench"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path / GEOBENCH_ZIP) as zf:
        zf.extractall(target)
    print("m-eurosat unzipped to", target)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["splits", "eurosat", "prithvi", "geobench"], nargs="+")
    args = ap.parse_args(argv)
    for item in args.what:
        {"splits": get_splits, "eurosat": get_eurosat, "prithvi": get_prithvi, "geobench": get_geobench}[item]()


if __name__ == "__main__":
    main()
