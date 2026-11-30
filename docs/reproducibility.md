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
are committed. The split lists and the archive are downloaded with `python scripts/download_data.py splits eurosat`, which streams to a `.part` file and checks the size (2,067,725,275 bytes) and the SHA-256 checksum (`751f070f...611df59`) before renaming. An interrupted download is started again from the beginning. An existing file is verified and not fetched again.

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
| `python -m pytest -q -p no:cacheprovider` | `docs/test_output.txt` when redirected |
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

## Planned experiments (commands; none has been run on real data)

Common: batch 32; GPU jobs run one at a time; the output directory for weights is a parameter.
Results are written to CSV files only after a run. The packages `peft`, `h5py` and `einops` are required in addition to `requirements.txt`.

| Experiment | Command | Writes |
|---|---|---|
| Full fine-tuning, random split | `python src/finetune.py --checkpoint-dir $OUT/checkpoints/a1 --output-dir experiments/finetune <backbone>:<fraction>:<seed> ...` | `results/finetune_runs.csv`, `experiments/finetune/<run_id>/`, `$OUT/checkpoints/a1/<run_id>.pt` |
| Full fine-tuning, spatial split | same with `--split spatial` and `--checkpoint-dir $OUT/checkpoints/a2` | same files, `split` column `spatial` |
| LoRA on the SSL4EO ViT-S | `python src/lora_finetune.py --checkpoint-dir $OUT/adapters/a3 --output-dir experiments/lora vit_ssl4eo_13:<fraction>:<seed> ...` | `results/lora_runs.csv`, `experiments/lora/<run_id>/`, `$OUT/adapters/a3/<run_id>.pt` |
| Prithvi features | `python src/prithvi_probe.py extract` | `features/prithvi_eo_v2_100m_tl/` (git-ignored) |
| Prithvi probe | `python src/prithvi_probe.py probe` | `results/prithvi_probe_runs.csv`, `results/prithvi_probe_summary.csv` |
| GEO-Bench m-eurosat probe | `python src/geobench_eval.py r50_ssl4eo_13 r50_imagenet_13` | `results/geobench_eurosat_runs.csv`, `results/geobench_eurosat_summary.csv` |

Data and weights for the last three rows are fetched with `python scripts/download_data.py prithvi geobench`, which calls `huggingface_hub.snapshot_download` from `ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL` (files `Prithvi_EO_V2_100M_TL.pt`, `config.json`, `prithvi_mae.py`) and from `recursix/geo-bench-1.0` (file `classification_v1.0/m-eurosat.zip`, unzipped to `data/geobench/`). The location of the Prithvi snapshot can be set with the environment variable `PRITHVI_DIR`.

## Measured throughput and known limitations of the planned experiments

Throughput and memory were measured once on random tensors (30 steps, 3 warm-up steps, RTX 4060, single measurements):

| Model | Mode | Speed | Peak VRAM |
|---|---|---|---|
| ViT-S/16 SSL4EO, LoRA rank 8, batch 32, AMP | training | 16.22 steps/s | 1,161 MB |
| Prithvi-EO-2.0-100M-TL encoder, batch 64, fp16 | forward | 511 images/s | 1,144 MB |

The LoRA model has 225,034 trainable parameters of 22,873,738. The test suite gave 40 passed with data present (`docs/test_output.txt`); the 32 earlier tests gave 29 passed and 3 skipped without the cache and the Hugging Face cache. The extra packages were `peft==0.22.0`, `accelerate==1.16.0`, `psutil==7.2.2` and `h5py==3.16.0`; `einops==0.8.2` was already installed.

Limitations: no new script has been run on the full dataset, so small errors at scale are possible. The Prithvi 100M-TL variant was used instead of the 300M variant because of the download size; its time and location embeddings are unused here. The Prithvi band-name identification and the processing level of EuroSAT were not checked against external documentation. The licence statements of m-eurosat differ between the archive and the repository metadata. The m-eurosat band names do not match the data, and the loader relies on a measured comparison of 300 images. The learning rate 2e-4 is shared by all fine-tuning and LoRA runs and was not tuned.
