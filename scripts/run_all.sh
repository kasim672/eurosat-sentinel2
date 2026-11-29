#!/usr/bin/env bash
# Reproduce the EuroSAT label-efficiency study end to end.
# Assumes a Python environment with torch, torchgeo and timm (see requirements.txt) and
# EuroSATallBands.zip + split lists are in data/eurosat/.
set -euo pipefail

VENV="${PYTHON:-python}"
cd "$(dirname "$0")/.."

export TORCH_HOME="${TORCH_HOME:-$PWD/.cache/torch}"
mkdir -p "$TORCH_HOME"

echo "[1/6] Build uint16 memmap cache from the GeoTIFFs (one time)."
choom -n 900 -- "$VENV" src/datasets/cache.py

echo "[2/6] Verify data + model facts -> results/*_facts.json"
"$VENV" src/datasets/verify_data.py all

echo "[3/6] Extract frozen-backbone features (7 backbones) -> features/ + compute_cost.csv"
choom -n 900 -- "$VENV" src/extract_features.py

echo "[4/6] Linear-probe matrix (7 backbones x {1,5,10,100}% x seeds{0,1,2})"
choom -n 900 -- "$VENV" src/linear_probe.py

echo "[5/6] Figures from CSVs -> figures/"
"$VENV" src/make_figures.py

echo "[6/6] Tests -> docs/test_output.txt"
"$VENV" -m pytest tests/ -v | tee docs/test_output.txt

echo "Done. See results/ and figures/."
