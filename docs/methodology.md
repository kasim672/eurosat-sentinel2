# Methodology

## Question
Do Sentinel-2 self-supervised backbones (SSL4EO-S12) need fewer labels than ImageNet backbones on EuroSAT MS?

## Data
EuroSAT MS: 27,000 images, 13 bands, 64x64, uint16, 10 classes (`results/data_facts.json`). Two splits, both 16,200 / 5,400 / 5,400:
- Random: TorchGeo `EuroSAT` default lists (`data/eurosat/eurosat-{train,val,test}.txt`).
- Spatial: TorchGeo `EuroSATSpatial`, lists `eurosat-spatial-*.txt`. The installed torchgeo 0.8.1 docstring: "Splits the data into training, validation, and test sets based on longitude. The splits are distributed as 60%, 20%, and 20% respectively." (`.. versionadded:: 0.6`). Origin of the split design: UNVERIFIED. `tests/test_core.py::test_spatial_split_no_overlap` checks that the three lists are disjoint and cover 27,000 images.

## Backbones
Seven frozen feature extractors (README table). Band order of the files is B01..B08, B09..B12, B08A. SSL4EO 13-band weights expect B01..B08, B08A, B09..B12, so input is permuted with indices [0,1,2,3,4,5,6,7,12,8,9,10,11] (tested). ImageNet 13-band stems are timm `in_chans=13` adaptations (`docs/data_and_models.md`). Normalisation: ImageNet models use train-split per-band z-score, SSL4EO models use reflectance / 10000. All inputs are resized bilinearly from 64 to 224 pixels.

## Linear probe
Features are extracted once (ResNet50 2048-d, ViT-S 384-d, float16). Labelled subsets are nested and stratified at 1, 5, 10, 100% of the training split (163, 810, 1,620, 16,200 images), seeds 0, 1, 2. The classifier is multinomial logistic regression fitted with full-batch L-BFGS on standardised features (statistics from the labelled subset). Weight decay is selected from {1e-4, 1e-2, 1.0} on validation macro-F1. The test set is evaluated once per run. The spatial runs use the same code with the spatial lists (`src/linear_probe_spatial.py`).

At 100% labels every seed has the same training set and the solver is deterministic, so the std over seeds is 0.

## Label equivalence (`src/label_equivalence.py`)
For an SSL4EO model with accuracy a at n labels, find the number of labels n' at which the matched ImageNet model reaches a. Accuracy as a function of log10(labels) is linearly interpolated between the four measured points. If a exceeds the ImageNet accuracy at 100% the result is reported as `>100%` and no extrapolation is done. "best_imagenet" uses, per fraction, the highest accuracy over all ImageNet backbones. The estimate rests on four points per curve.

## Agricultural classes (`src/agri_figures.py`)
For AnnualCrop, PermanentCrop, Pasture and HerbaceousVegetation, at 1% and 100% labels, for the best ImageNet (`r50_imagenet_rgb`) and best SSL4EO (`r50_ssl4eo_13`) model on both splits. F1 is the mean over seeds from the summary CSV. Recall, precision and the main confusion use confusion matrices summed over the three seeds. Both splits have saved confusion matrices.

## Fine-tuning (not run)
`src/finetune.py` implements AdamW (lr 2e-4, wd 0.05), cosine schedule, 300 steps, batch 32, validation-subset selection. It has never been run on real data. The only execution is a 2-step test on random tensors with a tiny model (`test_finetune_two_step_smoke`). The script accepts `--checkpoint-dir` (default `checkpoints/`, git-ignored) for best-validation weights and `--output-dir` (default `experiments/finetune`) for per-run logs.

## Not done
Fine-tuning, LoRA, Prithvi, GEO-Bench, non-European data, other splits. These were outside the scope of the study reported here; the GPU has 8 GB of VRAM.
