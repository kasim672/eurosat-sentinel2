# Methodology

## Question
Do Sentinel-2 self-supervised backbones (SSL4EO-S12) need fewer labels than ImageNet backbones on EuroSAT MS?

## Data
EuroSAT MS: 27,000 images, 13 bands, 64x64, uint16, 10 classes (`results/data_facts.json`). Two splits, both 16,200 / 5,400 / 5,400:
- Random: TorchGeo `EuroSAT` default lists (`data/eurosat/eurosat-{train,val,test}.txt`).
- Spatial: TorchGeo `EuroSATSpatial`, lists `eurosat-spatial-*.txt`. The installed torchgeo 0.8.1 docstring: "Splits the data into training, validation, and test sets based on longitude. The splits are distributed as 60%, 20%, and 20% respectively." (`.. versionadded:: 0.6`). The split is described by this docstring. `tests/test_core.py::test_spatial_split_no_overlap` checks that the three lists are disjoint and cover 27,000 images.

## Backbones
Seven frozen feature extractors (README table). Band order of the files is B01..B08, B09..B12, B08A. SSL4EO 13-band weights expect B01..B08, B08A, B09..B12, so input is permuted with indices [0,1,2,3,4,5,6,7,12,8,9,10,11] (tested). ImageNet 13-band stems are timm `in_chans=13` adaptations (`docs/data_and_models.md`). Normalisation: ImageNet models use train-split per-band z-score, SSL4EO models use reflectance / 10000. All inputs are resized bilinearly from 64 to 224 pixels.

## Linear probe
Features are extracted once (ResNet50 2048-d, ViT-S 384-d, float16). Labelled subsets are nested and stratified at 1, 5, 10, 100% of the training split (163, 810, 1,620, 16,200 images), seeds 0, 1, 2. The classifier is multinomial logistic regression fitted with full-batch L-BFGS on standardised features (statistics from the labelled subset). Weight decay is selected from {1e-4, 1e-2, 1.0} on validation macro-F1. The test set is evaluated once per run. The spatial runs use the same code with the spatial lists (`src/linear_probe_spatial.py`).

At 100% labels every seed has the same training set and the solver is deterministic, so the std over seeds is 0.

## Label equivalence (`src/label_equivalence.py`)
For an SSL4EO model with accuracy a at n labels, find the number of labels n' at which the matched ImageNet model reaches a. Accuracy as a function of log10(labels) is linearly interpolated between the four measured points. If a exceeds the ImageNet accuracy at 100% the result is reported as `>100%` and no extrapolation is done. "best_imagenet" uses, per fraction, the highest accuracy over all ImageNet backbones. The estimate rests on four points per curve.

## Agricultural classes (`src/agri_figures.py`)
For AnnualCrop, PermanentCrop, Pasture and HerbaceousVegetation, at 1% and 100% labels, for the best ImageNet model at 100% labels (`r50_imagenet_rgb`) and the best SSL4EO model (`r50_ssl4eo_13`) on both splits. F1 is the mean over seeds from the summary CSV. Recall, precision and the main confusion use confusion matrices summed over the three seeds. Both splits have saved confusion matrices.

## Fine-tuning, LoRA, Prithvi and GEO-Bench code (included, covered by unit tests)
This section describes code that is included and tested with two-step runs or forward passes on random tensors.

**Full fine-tuning.** `src/finetune.py` implements AdamW (lr 2e-4, weight decay 0.05), cosine schedule, batch 32, 1,500 steps (2.96 epochs at 100% labels; `--steps`), validation on a fixed stratified 1,000-image subset every 100 steps (`--select-every`), test evaluation once on the best-validation weights. The default was 300 steps in an earlier version of the script, which is less than one epoch at 100% labels; it was changed before any run was made. `--split random|spatial` selects the split. The spatial label subsets are built in the order of the longitude list files, as in `src/linear_probe_spatial.py`. Result rows are keyed by (backbone, method, split, fraction, seed) in `results/finetune_runs.csv`. `--checkpoint-dir` (default `checkpoints/`, git-ignored) receives the best-validation weights and `--output-dir` (default `experiments/finetune`) the per-run logs.

**LoRA.** `src/lora_finetune.py` attaches low-rank adapters (peft, rank 8, alpha 16, dropout 0.05) to `attn.qkv` and `attn.proj` of every block of the SSL4EO ViT-S/16. The pretrained weights are frozen. The adapters and a new linear head are trained with the protocol of `src/finetune.py`. Trainable parameters: 225,034 of 22,873,738 (0.98%), of which the head has 3,850. Weights of the trainable parameters only are saved (about 0.9 MB per run) to `--checkpoint-dir` (default `checkpoints/lora`). Rows go to `results/lora_runs.csv`. The learning rate 2e-4 is shared with full fine-tuning and is the same value as in full fine-tuning.

**Prithvi-EO-2.0.** `src/models/prithvi.py` loads the encoder of `ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL` with the published `prithvi_mae.py`, with one time step and no location or time metadata. EuroSAT bands B02, B03, B04, B8A, B11, B12 (file indices 1, 2, 3, 12, 10, 11) are mapped to the six Prithvi bands (Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2). Normalisation is (x - mean) / std with the six values of `config.json` applied to the digital numbers (reflectance x 10,000), followed by the same bilinear resize to 224 pixels. The feature is the mean of the patch tokens concatenated with the class token (1,536 values). `src/prithvi_probe.py` extracts these features and fits the logistic-regression probe on the committed nested subsets (random split only).

**GEO-Bench m-eurosat.** `src/datasets/geobench_eurosat.py` reads the HDF5 files without the geobench package. `src/geobench_eval.py` runs the same probe protocol on the 2,000 / 1,000 / 1,000 images of the default partition (1% is 20 images). The HDF5 dataset names do not describe the band order: the data are in the EuroSAT file order (see `docs/data_and_models.md`).

## Scope
The reported results do not cover fine-tuning, LoRA, Prithvi or GEO-Bench (code is included, see above), non-European data or other splits. The GPU has 8 GB of VRAM, which excludes full fine-tuning of the 300M and 600M Prithvi variants under the memory estimate in `docs/data_and_models.md`.
