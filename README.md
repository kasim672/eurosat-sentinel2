# Label efficiency of Sentinel-2 foundation models on EuroSAT: SSL4EO-S12 versus ImageNet transfer

[![tests](https://github.com/kasim672/eurosat-sentinel2/actions/workflows/tests.yml/badge.svg)](https://github.com/kasim672/eurosat-sentinel2/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![Status: linear probes done, fine-tuning not run](https://img.shields.io/badge/status-linear%20probes%20done%2C%20fine--tuning%20not%20run-orange.svg)

This repository measures how many labelled images frozen backbones need for 10-class land-use classification on EuroSAT, comparing Sentinel-2 self-supervised weights (SSL4EO-S12) with ImageNet weights.
A logistic-regression head is trained on 1%, 5%, 10% and 100% of the labels, on a random split and on a longitude-based spatial split (168 linear-probe runs, 3 seeds).
With 1% of the labels (163 images) the SSL4EO ResNet50 on 13 bands reaches 0.940 test accuracy, against 0.789 for the ImageNet ResNet50 on 13 bands.
Fine-tuning, LoRA, Prithvi-EO-2.0 and GEO-Bench code is written and unit-tested but has not been run, so no result for those exists.

## At a glance

| Item | Detail |
|---|---|
| Research question | Do Sentinel-2 pretrained models need fewer labels than ImageNet models, and does the saving hold on a spatially separated test region? |
| Data | EuroSAT multispectral, 27,000 patches, 13 bands, 10 classes; random and longitude-based splits, 16,200 / 5,400 / 5,400 |
| Methods | 7 frozen backbones (ResNet50, ViT-S/16; ImageNet or SSL4EO; RGB or 13 bands), logistic-regression probe, 3 seeds, label-equivalence estimate |
| Status | Linear-probe results complete (168 runs). Fine-tuning, LoRA, Prithvi-EO-2.0 and GEO-Bench: code ready, not run |
| Hardware used | NVIDIA RTX 4060 (8 GB VRAM), 16 CPU threads, 15 GB RAM; feature extraction 26 to 54 s per backbone |

![Accuracy on the random and the spatial split](figures/random_vs_spatial.png)

*Test accuracy of the seven frozen backbones on the random and the spatial split, by label fraction.*

## Contents

- [Quick start](#quick-start)
- [Abstract](#abstract)
- [Key results](#key-results)
- [Motivation](#motivation) and [Contributions](#contributions)
- [Data](#data) and [Methods](#methods)
- [Results and discussion](#results-and-discussion)
- [Validity and limitations](#validity-and-limitations)
- [Reproducibility](#reproducibility) and [Repository structure](#repository-structure)
- [Planned work](#planned-work)
- [Citation](#citation), [Acknowledgements](#acknowledgements-and-data-licences) and [Licence](#licence)

## Quick start

```bash
git clone https://github.com/kasim672/eurosat-sentinel2.git
cd eurosat-sentinel2
python3.11 -m venv .venv && source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python scripts/download_data.py splits eurosat          # about 2.07 GB into data/eurosat/
python -m pytest -q -p no:cacheprovider                 # data and GPU tests skip when absent
python src/datasets/cache.py                            # one-time uint16 cache of the GeoTIFFs
python src/extract_features.py                          # first experiment: features of 7 backbones
python src/linear_probe.py                              # random-split linear probes (84 runs)
```

`bash scripts/run_all.sh` runs the random-split chain in one go (the script uses `choom`, which is Linux only).
Pretrained weights are fetched by TorchGeo and timm on first use.

## Abstract

We compare how many labelled images seven frozen backbones need for 10-class land-use classification on EuroSAT (27,000 Sentinel-2 patches, 13 bands).
The backbones are ResNet50 and ViT-S/16, pretrained either on ImageNet (timm) or on Sentinel-2 with self-supervised MoCo (SSL4EO-S12, TorchGeo), with RGB or 13-band input.
A logistic-regression head is trained on 1%, 5%, 10% and 100% of the training labels with 3 seeds, on a random split and on a longitude-based spatial split (168 linear-probe runs).
With 1% of the labels (163 images) the SSL4EO ResNet50 on 13 bands reaches 0.940 test accuracy, against 0.789 for the ImageNet ResNet50 on 13 bands and 0.850 for the best ImageNet model (ResNet50 on RGB).
Its accuracy with 163 labels equals that of the ImageNet 13-band ResNet50 trained on all 16,200 labels (0.9402 against 0.9396), but is below the ImageNet RGB models at 100% labels (0.961 to 0.963).
Under the spatial split, accuracy at 100% labels drops by 1.1 to 2.3 points for SSL4EO models and by 3.0 to 5.3 points for ImageNet models.
The main limitation is that only linear probes were run: end-to-end fine-tuning has not been run, so the results do not show whether the advantage persists when the whole network is trained.

## Key results

Test accuracy, mean over 3 seeds, linear probe on frozen features (`results/linear_probe_summary.csv`, `results/linear_probe_spatial_summary.csv`).

| Backbone | Random 1% | Random 100% | Spatial 1% | Spatial 100% | Drop at 100% (points) |
|---|---|---|---|---|---|
| r50_imagenet_rgb | 0.850 | 0.963 | 0.849 | 0.929 | 3.4 |
| r50_imagenet_13 | 0.789 | 0.940 | 0.779 | 0.887 | 5.3 |
| r50_ssl4eo_rgb | 0.918 | 0.980 | 0.904 | 0.957 | 2.3 |
| **r50_ssl4eo_13** | **0.940** | **0.985** | **0.939** | **0.974** | 1.1 |
| vit_imagenet_rgb | 0.886 | 0.961 | 0.837 | 0.920 | 4.1 |
| vit_imagenet_13 | 0.867 | 0.952 | 0.833 | 0.922 | 3.0 |
| vit_ssl4eo_13 | 0.932 | 0.979 | 0.930 | 0.967 | 1.1 |

The standard deviation over seeds, accuracy at 5% and 10% labels, and macro-F1 are in [`docs/results.md`](docs/results.md).
"Drop at 100%" is random-split accuracy minus spatial-split accuracy, in percentage points.

## Motivation

Labelled data is the limiting resource in many Earth-observation applications, while unlabelled Sentinel-2 archives are large.
Helber et al. (2019) introduced EuroSAT as a benchmark of 27,000 labelled Sentinel-2 patches in 10 classes with 13 spectral bands.
Self-supervised pretraining on unlabelled satellite imagery aims to reduce the labelling needed downstream; SSL4EO-S12 (Wang et al., 2023) is a large unlabelled Sentinel-1 and Sentinel-2 corpus built for this purpose, and TorchGeo (Stewart et al.) distributes pretrained weights from it.
Larger foundation models for Earth observation, for example Prithvi-EO-2.0 (Szwarcman et al., 2024), and benchmarks such as GEO-Bench (Lacoste et al., 2023) ask how well such models transfer with few labels.

Two questions remain less visible in the headline numbers of a saturated benchmark such as EuroSAT.
First, how many labels does a Sentinel-2 pretrained model save compared with the common practice of starting from ImageNet weights, under one identical protocol?
Second, how much of that saving remains when test images come from a geographic region separated from the training images, which is the situation of an operational user who maps a new region?
The review of the literature and of the pitfalls (band order, normalisation, spatial autocorrelation) is in [`docs/literature_review.md`](docs/literature_review.md).

## Contributions

- A comparison of seven backbones under one protocol: 3 seeds, nested stratified label subsets, model selection on validation data only, test data evaluated once per run.
- The same grid repeated on a longitude-based spatial split, with the random-minus-spatial difference reported per model.
- A label-equivalence estimate: how many ImageNet labels are needed to match an SSL4EO model at 1%, 5% and 10% labels, reported as `>100%` where no measured ImageNet accuracy reaches the target.
- Per-class F1 and the main confusions for the four vegetation classes (AnnualCrop, PermanentCrop, Pasture, HerbaceousVegetation) at 1% and 100% labels on both splits.
- A documented handling of two pitfalls: the position of band B08A in the EuroSAT files (last) against the SSL4EO band order (after B08), and the different normalisation of ImageNet and SSL4EO weights. Both are covered by unit tests.

## Data

| Item | Detail |
|---|---|
| Dataset | EuroSAT multispectral (`EuroSATallBands.zip`), 27,000 images, 13 Sentinel-2 bands, 64 x 64 pixels, uint16, 10 classes (`results/data_facts.json`) |
| Source | <https://huggingface.co/datasets/torchgeo/eurosat> (zip and split lists); original dataset: Helber et al. (2019) |
| Random split | TorchGeo `EuroSAT` lists, 16,200 / 5,400 / 5,400 (train / validation / test) |
| Spatial split | TorchGeo `EuroSATSpatial` lists (installed TorchGeo 0.8.1; class added in 0.6), 16,200 / 5,400 / 5,400 |
| Band order in the files | B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B08A (B08A last) |
| Licence | MIT (EuroSAT repository README and Hugging Face dataset card); Sentinel data are subject to the Copernicus Sentinel data terms |

The TorchGeo docstring of `EuroSATSpatial` reads: "Splits the data into training, validation, and test sets based on longitude. The splits are distributed as 60%, 20%, and 20%".
The original source of this split design is not stated there and was not verified (UNVERIFIED).
A longitude split reduces spatial dependence between training and test images, but tiles on either side of a boundary can still be correlated.
Further data and model facts are in [`docs/data_and_models.md`](docs/data_and_models.md).

## Methods

```mermaid
flowchart LR
  A[EuroSAT, 13 bands, uint16] --> B[reorder bands, normalise, resize 64 to 224]
  B --> C[frozen backbone, 7 variants]
  C --> D[pooled features, float16]
  D --> E[nested stratified subsets: 1, 5, 10, 100 percent, seeds 0 to 2]
  E --> F[logistic regression, weight decay chosen on validation macro-F1]
  F --> G[test set evaluated once per run: random and spatial split]
  G --> H[label equivalence and per-class analysis]
```

### Backbones (all frozen)

| Name | Architecture | Pretraining | Input | Normalisation |
|---|---|---|---|---|
| r50_imagenet_rgb | ResNet50 (timm) | ImageNet | B04, B03, B02 | per-band z-score, train-split statistics |
| r50_imagenet_13 | ResNet50 (timm, `in_chans=13`) | ImageNet | 13 bands | per-band z-score, train-split statistics |
| r50_ssl4eo_rgb | ResNet50 (TorchGeo) | SSL4EO-S12, MoCo, `SENTINEL2_RGB_MOCO` | B04, B03, B02 | reflectance / 10,000 |
| r50_ssl4eo_13 | ResNet50 (TorchGeo) | SSL4EO-S12, MoCo, `SENTINEL2_ALL_MOCO` | 13 bands, SSL4EO order | reflectance / 10,000 |
| vit_imagenet_rgb | ViT-S/16 (timm) | ImageNet | B04, B03, B02 | per-band z-score, train-split statistics |
| vit_imagenet_13 | ViT-S/16 (timm, `in_chans=13`) | ImageNet | 13 bands | per-band z-score, train-split statistics |
| vit_ssl4eo_13 | ViT-S/16 (TorchGeo) | SSL4EO-S12, MoCo, `SENTINEL2_ALL_MOCO` | 13 bands, SSL4EO order | reflectance / 10,000 |

TorchGeo 0.8.1 has no RGB SSL4EO weight for ViT-S, so that cell of the grid does not exist.
For `in_chans=13`, timm adapts the pretrained 3-channel stem by summing its weights over the input channels, dividing by 13 and repeating the result.
SSL4EO 13-band weights expect B08A after B08; the EuroSAT files store it last, so the input is permuted with the indices `[0,1,2,3,4,5,6,7,12,8,9,10,11]`.

### Experimental protocol

- **Preprocessing.** One bilinear resize from 64 to 224 pixels for all models. This is not the native pipeline of each model (the SSL4EO weight transform is Resize 256, CenterCrop 224).
- **Label subsets.** Stratified and nested (1% in 5% in 10% in 100%) per seed. 1% is 163 images (at least one per class), 5% is 810, 10% is 1,620, 100% is 16,200. Seeds are 0, 1 and 2.
- **Head.** Multinomial logistic regression, full-batch L-BFGS on GPU, on features standardised with the statistics of the labelled subset only.
- **Selection.** Weight decay in {1e-4, 1e-2, 1.0} is chosen on validation macro-F1. The test set is evaluated once per run.
- **Label equivalence.** Accuracy is interpolated linearly in log10(number of labels) between the four measured points. If the target exceeds the accuracy at 100% labels, the result is `>100%` and nothing is extrapolated.
- **Agricultural classes.** F1 is averaged over seeds. Recall, precision and the most frequent confusion use confusion matrices summed over the three seeds.

Details: [`docs/methodology.md`](docs/methodology.md).

## Results and discussion

Full tables (accuracy and macro-F1 on both splits, label equivalence, agricultural classes, compute cost): [`docs/results.md`](docs/results.md). Figure captions and a documentation index are in `docs/results.md` and [`docs/README.md`](docs/README.md).

![Label equivalence](figures/label_equivalence.png)

### Label efficiency

At every label fraction and on both splits, each SSL4EO model is more accurate than its ImageNet counterpart with the same architecture and input.
At 1% labels the random-split gap between `r50_ssl4eo_13` and `r50_imagenet_13` is 15.1 points, and between `vit_ssl4eo_13` and `vit_imagenet_13` it is 6.5 points.
At 100% labels the gaps are 4.6 and 2.7 points.
Against the best ImageNet model (`r50_imagenet_rgb`), `r50_ssl4eo_13` is 9.0 points higher at 1% and 2.2 points higher at 100%.

The label-equivalence estimate (`results/label_equivalence.csv`) gives, for `r50_ssl4eo_13` at 1% labels (163 images, accuracy 0.9402), about 1,359 labels for the best ImageNet model, a factor of 8.3.
For the 13-band ImageNet ResNet50 the target is not reached with all 16,200 labels (0.9396), so the entry is `>100%`.
For the ViT-S pair at 1% labels the estimate is 1,558 labels (a factor of 9.6). At 5% and 10% labels the ImageNet 13-band models do not reach the SSL4EO accuracy even with 100% of the labels (`>100%`).
These factors rest on four measured points per curve and a linear interpolation, so they are estimates.

### Spectral bands

For SSL4EO ResNet50, 13 bands are more accurate than RGB at every fraction on both splits. For ImageNet ResNet50, RGB is more accurate than 13 bands at every fraction on both splits.
For ImageNet ViT-S, RGB is more accurate on the random split; on the spatial split the 13-band model is equal or slightly higher from 5% labels (0.922 against 0.920 at 100%).
A possible reason for the ImageNet ResNet50 result is that the adapted 13-channel stem loses part of the RGB prior. This explanation was not tested.

### Spatial split

Under the spatial split, all models lose accuracy at 100% labels: SSL4EO models by 1.1 to 2.3 points and ImageNet models by 3.0 to 5.3 points.
The gap between `r50_ssl4eo_13` and `r50_imagenet_13` at 100% labels grows from 4.6 points (random) to 8.7 points (spatial), and at 1% labels from 15.1 to 16.0 points.
One reading is that SSL4EO features transfer better across regions. The data do not test the cause.

### Agricultural classes

Under the spatial split, Pasture is the weak class for the SSL4EO model. At 100% labels `r50_ssl4eo_13` has Pasture F1 0.778 (recall 0.670), and 21.7% of Pasture images are predicted as HerbaceousVegetation.
At 1% labels, Pasture F1 is 0.640 for `r50_ssl4eo_13` and 0.556 for `r50_imagenet_rgb`; 37.7% and 29.0% of Pasture images are predicted as HerbaceousVegetation.
On the random split at 1% labels, PermanentCrop F1 is 0.925 for `r50_ssl4eo_13` and 0.784 for `r50_imagenet_rgb`.
On the spatial split at 1% labels, `r50_imagenet_rgb` has PermanentCrop F1 0.549, and 22.9% of PermanentCrop images are predicted as Residential (`results/agri_classes.csv`).

### Earlier claim corrected

An earlier version of this README stated that SSL4EO at 1% labels exceeds every ImageNet model at 100% labels. That statement is wrong.
`r50_ssl4eo_13` at 1% (0.9402) is only marginally above `r50_imagenet_13` at 100% (0.9396), and the ImageNet RGB models reach 0.961 and 0.963 at 100%.

## Validity and limitations

**Fine-tuning has not been run.** `src/finetune.py` is written. It has been executed only for two optimisation steps (a unit test on random tensors with a small model, and a smoke run on one labelled subset whose metrics are not reported). No fine-tuning result is reported here, and the findings above apply to frozen features with a linear head only.

- **Validated:** unit tests for band reordering, nested subsets, split disjointness, metrics against scikit-learn, label-equivalence interpolation and a two-step training smoke test (`docs/test_output.txt`). Every number in this README is computed from a CSV in `results/`.
- **Not tested:** fine-tuning, LoRA, other foundation models, other datasets, non-European or arid and irrigated land, the cause of the spatial gap, other input resolutions.
- **Seeds and uncertainty.** Seeds change only the labelled subset. At 100% labels all seeds use the same training set and the L-BFGS fit is deterministic, so the standard deviation is 0.000 and is not a measure of uncertainty. At 1% the standard deviation over seeds is up to 0.026 (spatial split, `r50_imagenet_13`).
- **Benchmark saturation.** Accuracy at 100% labels is close to the ceiling (0.985 at most), so differences at 100% labels are small in absolute terms.
- **Hyperparameters.** Three seeds and a three-value weight-decay grid.
- **Preprocessing.** The same 64 to 224 resize is used for all models; it is not each model's native pipeline and may favour some models.
- **Label equivalence** uses four points per curve and linear interpolation in log10(labels).
- **Test-set selection.** Weight decay was selected on validation data only. The best ImageNet model (`r50_imagenet_rgb`) was identified after seeing test results, which slightly favours the ImageNet baseline in comparisons against "the best ImageNet model".
- **Spatial leakage.** A longitude split may still leave correlated tiles at the boundary. The origin of the split design is UNVERIFIED.
- **Scope.** EuroSAT consists of 64 x 64 scene patches from Europe. The results say nothing about pixel-level mapping.

## Reproducibility

Hardware used for all reported results: NVIDIA RTX 4060 (8 GB VRAM), 16 CPU threads, 15 GB RAM.
Environment: Python 3.11.8, torch 2.11.0+cu128, torchgeo 0.8.1, timm 1.0.30, scikit-learn 1.9.1 (`requirements.txt`).

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py splits eurosat   # split lists and EuroSATallBands.zip into data/eurosat/
```

The download step checks the byte count of every file and the SHA-256 checksum of the 2,067,725,275-byte archive, and re-checks an existing file instead of fetching it again.
The split lists are also committed. The optional files for the planned experiments (Prithvi-EO-2.0-100M-TL weights, about 455 MB, and GEO-Bench m-eurosat, 275,741,001 bytes) are fetched with `python scripts/download_data.py prithvi geobench`.

| Stage | Command | Measured runtime |
|---|---|---|
| Cache the GeoTIFFs as a uint16 memmap | `python src/datasets/cache.py` | not recorded |
| Data and model facts | `python src/datasets/verify_data.py all` | not recorded |
| Feature extraction, 7 backbones | `python src/extract_features.py` | 26 to 54 s per backbone (`results/compute_cost.csv`) |
| Linear probe, random split | `python src/linear_probe.py` | not recorded |
| Linear probe, spatial split | `python src/linear_probe_spatial.py` | not recorded |
| Label equivalence | `python src/label_equivalence.py` | a few seconds |
| Figures | `python src/make_figures.py` | a few seconds |
| Agricultural classes and split figures | `python src/agri_figures.py` | a few seconds |
| Tests | `python -m pytest tests -v` | see `docs/test_output.txt` |

Peak GPU memory during feature extraction is 523 to 1,213 MB (`results/compute_cost.csv`). `bash scripts/run_all.sh` runs the random-split part of the pipeline.
Which command writes which file: [`docs/reproducibility.md`](docs/reproducibility.md). Data-dependent and GPU-dependent tests skip when the data or the device is absent, as in continuous integration.

## Repository structure

```
src/             common/ (download helper), constants, datasets/, models/, evaluation/, extract_features.py, linear_probe.py,
                 linear_probe_spatial.py, label_equivalence.py, make_figures.py, agri_figures.py,
                 finetune.py, lora_finetune.py, prithvi_probe.py, geobench_eval.py (none run on real data)
data/eurosat/    split lists (the archive is git-ignored)
data/splits/     nested subset indices
experiments/     per-run config, metrics and confusion matrix (random and spatial)
results/         CSV summaries and fact files (read-only outputs)
figures/         PNG figures
docs/            README.md (index), methodology.md, results.md, model_card.md, data_and_models.md, reproducibility.md,
                 literature_review.md, references.bib, test_output.txt
tests/           pytest suite
scripts/         run_all.sh, download_data.py
.github/         workflows/tests.yml
```

## Planned work

Each item is a separate experiment. The code for all five exists and has been exercised only by unit tests and smoke tests (two optimisation steps, or forward passes on random tensors). No result of these experiments exists yet. Results will be added to `docs/results.md` only after they exist as CSV files. Commands are in [`docs/reproducibility.md`](docs/reproducibility.md).

1. **Full fine-tuning of the four 13-band backbones** (`src/finetune.py`) at 1%, 5%, 10% and 100% labels with 3 seeds, 1,500 steps per run. Question: does the SSL4EO advantage at low label fractions remain when the whole network is trained?
2. **Fine-tuning on the spatial split** (`--split spatial`). Question: does the smaller random-to-spatial drop of SSL4EO models also hold after fine-tuning?
3. **LoRA on the SSL4EO ViT-S** (`src/lora_finetune.py`, rank 8, 225,034 trainable parameters, 0.98% of the model). Question: how much of the full fine-tuning accuracy does a low-rank adapter recover with far fewer trainable parameters?
4. **Prithvi-EO-2.0-100M-TL on the six matching bands** (`src/models/prithvi.py`, `src/prithvi_probe.py`), frozen features and the same linear probe. The 300M and 600M variants are not planned: the 300M checkpoint is 1.3 GB, and full fine-tuning of it does not fit in 8 GB of GPU memory under the estimate in `docs/data_and_models.md`. Question: how does a larger Earth-observation foundation model compare with SSL4EO at the same label fractions?
5. **GEO-Bench m-eurosat** (`src/datasets/geobench_eurosat.py`, `src/geobench_eval.py`), linear probe of the SSL4EO and ImageNet 13-band ResNet50. Question: do the ranking and the label-efficiency findings hold on an independent version of EuroSAT? The m-eurosat band names do not match the data order (documented in `docs/data_and_models.md`).

## Citation

Metadata is in [`CITATION.cff`](CITATION.cff).

```bibtex
@software{ghanchi2026eurosat,
  author  = {Ghanchi, Kasim},
  title   = {{EuroSAT}: do {Sentinel-2} foundation models need fewer labels than {ImageNet} models?},
  year    = {2026},
  url     = {https://github.com/kasim672/eurosat-sentinel2},
  license = {MIT}
}
```

References used in the text are in [`docs/references.bib`](docs/references.bib).

## Acknowledgements and data licences

| Component | Licence | Status |
|---|---|---|
| EuroSAT dataset (Helber et al.) | MIT | Verified in the dataset README (github.com/phelber/EuroSAT) and the Hugging Face card `torchgeo/eurosat`. Sentinel data fall under the Copernicus Sentinel data terms. |
| SSL4EO-S12 weights, `torchgeo/resnet50_sentinel2_all_moco` | CC-BY-4.0 | Verified on the Hugging Face model card. Licences of the RGB ResNet50 and the ViT-S weight cards were not checked (UNVERIFIED). |
| TorchGeo (code) | MIT | Verified in the repository `LICENSE`. |
| timm (code) | Apache-2.0 | Verified in the repository `LICENSE`. Licences of the pretrained ImageNet weights used through timm were not checked (UNVERIFIED). |

The study uses EuroSAT (Helber et al.), SSL4EO-S12 (Wang et al.), TorchGeo and timm. Weights are downloaded by the libraries and are not redistributed in this repository.

## Licence

Code and documentation: MIT, see [`LICENSE`](LICENSE).
