# Reproducibility

This file records which command produces which output. Paths are relative to the repository root.
Wall-clock times that were not recorded are stated as not recorded.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA RTX 4060, 8 GB VRAM |
| CPU / RAM | 16 threads, 15 GB RAM |
| Python | 3.11.8 |
| Packages | `requirements.txt` (torch 2.11.0+cu128, torchgeo 0.8.1, timm 1.0.30, numpy 2.4.6, scikit-learn 1.9.1, rasterio 1.4.4) |

Install: `python -m pip install -r requirements.txt`. If the CUDA build differs, relax the torch pin.

## Data

`EuroSATallBands.zip` (2.07 GB, 27,011 archive entries including directories, 27,000 GeoTIFF images) from <https://huggingface.co/datasets/torchgeo/eurosat>
is placed in `data/eurosat/`. The archive is git-ignored. The split lists (`eurosat-{train,val,test}.txt`, `eurosat-spatial-{train,val,test}.txt`)
are committed. An interrupted download can be resumed with `curl -C - -O <url>`.

## Command to output map

| Command | Outputs |
|---|---|
| `python src/datasets/cache.py` | `data/cache/images.mmap`, `data/cache/meta.npz` (git-ignored; unzips the GeoTIFFs once into a uint16 memmap) |
| `python src/datasets/verify_data.py all` | `results/data_facts.json`, `results/model_facts.json` |
| `python src/extract_features.py` | `features/<backbone>/*.npy` (git-ignored), `results/compute_cost.csv` |
| `python src/linear_probe.py` | `experiments/linear_probe/<run>/{config.yaml,metrics.json,confusion_matrix.csv}`, `results/linear_probe_runs.csv`, `results/linear_probe_summary.csv`, `data/splits/*.npy` |
| `python src/linear_probe_spatial.py` | `experiments/linear_probe_spatial/<run>/...`, `results/linear_probe_spatial_runs.csv`, `results/linear_probe_spatial_summary.csv` |
| `python src/label_equivalence.py` | `results/label_equivalence.csv` |
| `python src/make_figures.py` | `figures/accuracy_vs_fraction.png`, `macro_f1_vs_fraction.png`, `rgb_vs_13band.png`, `per_class_f1_frac1.png`, `confusion_*.png` (8 figures) |
| `python src/agri_figures.py` | `figures/random_vs_spatial.png`, `figures/label_equivalence.png`, `figures/agri_classes.png`, `results/agri_classes.csv` |
| `python -m pytest tests -v` | `docs/test_output.txt` when redirected with `tee` |
| `python src/finetune.py [--checkpoint-dir DIR] [--output-dir DIR] backbone:fraction:seed ...` | Not run on real data. Would write `results/finetune_runs.csv`, `<output-dir>/<run>/...`, `<checkpoint-dir>/<run>.pt` |

`bash scripts/run_all.sh` runs the random-split part of this chain (cache, facts, features, linear probe, figures, tests).
The environment variable `PYTHON` selects the interpreter.

## Counts and sizes checked

- Linear-probe runs: 7 backbones x 4 fractions x 3 seeds = 84 per split, 168 in total (`results/linear_probe_runs.csv`, `results/linear_probe_spatial_runs.csv`).
- The ViT-S SSL4EO RGB cell is not available because TorchGeo 0.8.1 has no `SENTINEL2_RGB_MOCO` weight for ViT-S. It is not part of the grid.
- Split-list files have 16,199 / 5,399 / 5,399 newline-terminated lines because the last line has no trailing newline. The usable entries are 16,200 / 5,400 / 5,400.
  The lists name `.jpg` files while the multispectral archive stores `.tif` files with the same stem; they are matched by stem.
- Feature extraction time per backbone and peak VRAM are in `results/compute_cost.csv` (26 to 54 s, 523 to 1,213 MB).
- Wall-clock time of `src/linear_probe.py` and `src/linear_probe_spatial.py` was not recorded.

## Design decisions that affect reproduction

- Probe: full-batch L-BFGS logistic regression on GPU, deterministic given the labelled subset. Weight decay is chosen on validation macro-F1.
- Standardisation statistics come from the labelled subset only.
- One bilinear resize from 64 to 224 pixels is applied to all models, instead of the SSL4EO native Resize(256) then CenterCrop(224).
- Feature extraction reads the memmap in chunks, so peak RAM stays small.

## Tests

`python -m pytest tests -v` runs tests for band reordering, nested subsets, split disjointness, metrics against scikit-learn, label-equivalence interpolation,
a two-step synthetic fine-tuning smoke test and the fine-tuning directory options. Tests that need the dataset, the cache or CUDA skip when the files
or the device are absent. The saved output is `docs/test_output.txt`.

## Continuous integration

`.github/workflows/tests.yml` installs CPU PyTorch and the test dependencies and runs `python -m pytest tests -v -rs`. It has not been checked against a remote run from this working tree.
