# Data and Models — Verified Facts

All facts below were produced by commands in this repo and saved as JSON:
`results/data_facts.json` and `results/model_facts.json`. Nothing here is hand-typed.
Verification scripts: `src/datasets/verify_data.py`, `src/datasets/cache.py`.

## EuroSAT MS (all 13 Sentinel-2 bands)

Source zip: `EuroSATallBands.zip` from
<https://huggingface.co/datasets/torchgeo/eurosat> (2.07 GB, 27,000 GeoTIFFs; 2,067,725,275 bytes, SHA-256 `751f070f9bffa2eed48b24ca2dd0b02959280c08837e8c9a5532a67ba611df59`). All downloads are made with `scripts/download_data.py`, which checks sizes and checksums where they are known; the Hugging Face files use pinned revisions.
Split lists (committed under `data/eurosat/`): `eurosat-{train,val,test}.txt`
from the same HF dataset repo.

| Fact | Verified value | Source |
|---|---|---|
| Total images | 27,000 | `data_facts.json:N_total` |
| Train / Val / Test | 16,200 / 5,400 / 5,400 | `data_facts.json:n_{train,val,test}` |
| Image shape | 13 × 64 × 64 | `data_facts.json:image_shape` |
| Dtype | uint16 | `data_facts.json:dtype` |
| Value range (64-image sample) | 1 … 20,962 | `data_facts.json:value_*_sample` |
| Classes | 10 | `data_facts.json:num_classes` |

Split list line counts are 16,199 / 5,399 / 5,399 because each file ends without a
trailing newline on the last entry; the actual usable entries (and cached images)
are 16,200 / 5,400 / 5,400. The split `.txt` files reference `.jpg` names; the MS
archive stores the same stems as `.tif`, mapped by basename.

### Band order stored in the GeoTIFF files (VERIFIED)
`B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B08A`

**B08A is stored LAST (index 12).** (`data_facts.json:band_order_in_file`.)

- RGB = (B04, B03, B02) → file indices **[3, 2, 1]**.
- Class counts (train, label-index order AnnualCrop…SeaLake):
  `[1791,1787,1799,1505,1492,1195,1481,1863,1460,1827]`.

## SSL4EO-S12 weights in the installed TorchGeo (0.8.1) — VERIFIED

`model_facts.json`:

### ResNet50
- `ResNet50_Weights.SENTINEL2_RGB_MOCO` — in_chans 3, bands `[B4, B3, B2]`.
- `ResNet50_Weights.SENTINEL2_ALL_MOCO` — in_chans 13, bands
  `[B1, B2, B3, B4, B5, B6, B7, B8, B8a, B9, B10, B11, B12]`.

### ViTSmall16
- `ViTSmall16_Weights.SENTINEL2_ALL_MOCO` — in_chans 13, same 13-band order.
- **No `SENTINEL2_RGB_MOCO` for ViTSmall16** (`vit_rgb_ssl4eo_available = false`).
  Available Sentinel-2 ViT-S members: `SENTINEL2_ALL_{CLOSP,DINO,MOCO,MAE,FGMAE}`
  (no RGB variant). The RGB-SSL4EO ViT-S cell in the results matrix is therefore
  **N/A** — not invented.

### Band ORDER mismatch and the required reorder (VERIFIED)
SSL4EO "all" weights expect B8A in position 9 (after B08), while EuroSAT files
store B8A last. The reorder indices from file order to SSL4EO order are:

`[0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 10, 11]`   (`data_facts.json:ssl4eo_reorder_indices_from_file`)

i.e. band index 12 (B08A) is lifted into slot 8. This is applied in
`src/models/backbones.py::backbone_bands` and tested in
`tests/test_core.py::test_ssl4eo_reorder_moves_b08a`.

### Normalization defined by the TorchGeo weight transforms (VERIFIED)
For all three S2 MoCo weights (`weights.transforms`, an `nn.Sequential`):

```
Resize(size=[256,256], bilinear, antialias) -> CenterCrop(224) -> Normalize(mean=[0], std=[10000])
```

So the SSL4EO preprocessing is **reflectance / 10000** (no per-band mean). We apply
`x / 10000` to the reordered bands for every SSL4EO backbone (the resize to 224 is
done identically for all models, see below). `norm_mean=[0]`, `norm_std=[10000]` are
recorded in `model_facts.json`.

ImageNet (timm) backbones instead get **per-band z-scores computed on the TRAIN
split only** (no leakage), see `src/extract_features.py::train_band_stats`.

### timm `in_chans` first-conv adaptation (for the 13-band ImageNet models)
When `in_chans != 3`, timm (`timm.models._manipulate.adapt_input_conv`) adapts the
pretrained 3-channel stem: it sums the pretrained conv weights across the 3 input
channels and divides by the new `in_chans`, then repeats that mean filter across all
new channels, preserving the aggregate response magnitude. This lets ImageNet weights
accept 13-band input without random re-initialization of the stem.

## Preprocessing common to ALL backbones
64 × 64 input → `F.interpolate(..., size=224, mode="bilinear")` → normalize → frozen
backbone → pooled feature vector (ResNet50: 2048-d global-avg-pool; ViT-S: 384-d CLS).
Features saved as float16 under `features/` (gitignored).

## Models and data for the planned experiments

### Prithvi-EO-2.0-100M-TL (downloaded, not yet used on EuroSAT)

| Item | Detail |
|---|---|
| Repository | `ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL`, revision `2c84e383194986040f883cc43d7869002c425e1b` |
| Files used | `Prithvi_EO_V2_100M_TL.pt` (454,660,610 bytes), `prithvi_mae.py`, `config.json`, `inference.py`, `README.md`, `requirements.txt` (454.7 MB in total) |
| Licence | Apache-2.0 (Hugging Face model card metadata) |
| Citation | Szwarcman et al. (2024), arXiv:2412.02732 (`docs/references.bib`) |
| Input | six bands in the order Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2; pretraining on HLS V2 at 30 m (model card) |
| `config.json` | `bands` B02, B03, B04, B05, B06, B07 (HLS band names), `mean` [1087, 1342, 1433, 2734, 1958, 1363], `std` [2248, 2179, 2178, 1850, 1242, 1049], `img_size` 224, patch size (1, 16, 16), `embed_dim` 768, `depth` 12, `num_frames` 4 |
| Measured | the encoder has 86,237,186 parameters; the checkpoint also holds the decoder |

The model card lists the band order in words. The mean and std values are read from `config.json`; the model card text does not state them. The HLS names B05, B06, B07 in `config.json` are the Landsat-style names of the Narrow NIR, SWIR 1 and SWIR 2 bands. Their Sentinel-2 counterparts are B8A, B11 and B12. This identification follows the model card band names and was not checked against HLS product documentation (UNVERIFIED).
The 300M and 600M variants were not downloaded: the 300M checkpoint is 1,326,660,716 bytes, which together with m-eurosat exceeds the download budget of this study. The 100M-TL variant is the smallest variant with more than 10M parameters (tiny-TL has 5M).
Two caveats for EuroSAT: the pretraining data are 30 m HLS surface reflectance products, while EuroSAT patches are 10 m Sentinel-2 (the processing level of EuroSAT was not verified here), and the position embeddings are rebuilt for one time step because the checkpoint was trained with four.

### GEO-Bench m-eurosat (downloaded, not yet used)

| Item | Detail |
|---|---|
| Source | `recursix/geo-bench-1.0` on Hugging Face (dataset), file `classification_v1.0/m-eurosat.zip`, revision `1e5754337032f097396db62cc15a5ff88f4618e8`; 275,741,001 bytes, 454 MB unzipped |
| Content | 4,000 HDF5 files (one image each, 13 bands, 64 x 64); default partition 2,000 train, 1,000 valid, 1,000 test; label-fraction partitions 0.01x to 1.00x |
| Licence | The `LICENSE` file inside the archive: images CC-BY-4.0, labels MIT. The Hugging Face repository metadata states `cc-by-sa-4.0`. The two statements differ and the difference was not resolved (UNVERIFIED). |
| Citation | Lacoste et al. (2023), GEO-Bench; original data Helber et al. (2019) |
| Band order | The dataset names read B01, B02, ..., B08, B8A, B09, B10, B11, B12. With the 13 datasets taken in this name order and compared with 300 EuroSAT images in EuroSAT file order (B01..B08, B09, B10, B11, B12, B8A), the per-band means of 300 m-eurosat training images differ by 1% to 7% (`check_band_order`). If the names are trusted and compared with EuroSAT in SSL4EO order (B8A after B08), the relative differences of the last five positions are 0.70, 0.98, 147, 0.40 and 1.33. The data are therefore in EuroSAT file order and the names at positions 9 to 13 are wrong. Measured once on 300 + 300 images; no other check was made. |
| Classes | 10, in the order Industrial Buildings, Residential Buildings, Annual Crop, Permanent Crop, River, Sea and Lake, Herbaceous Vegetation, Highway, Pasture, Forest (`task_specs.pkl`); mapped to the class names of this repository in `src/datasets/geobench_eurosat.py` |

The archive is unzipped to `data/geobench/` (git-ignored). Pickled metadata are read with a restricted unpickler that does not execute code.

## Deferred downloads

These files were not downloaded because of their size. To use them, fetch them with `huggingface_hub` (for example `snapshot_download(repo_id, allow_patterns=[...])`) and set `PRITHVI_DIR` to the directory that holds the files.

| Item | Size | Note |
|---|---|---|
| `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL` checkpoint | 1,326,660,716 bytes | Larger variant of the model in this study |
| `ibm-nasa-geospatial/Prithvi-EO-2.0-600M-TL` | not recorded | Larger variant |
