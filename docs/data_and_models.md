# Data and Models — Verified Facts

All facts below were produced by commands in this repo and saved as JSON:
`results/data_facts.json` and `results/model_facts.json`. Nothing here is hand-typed.
Verification scripts: `src/datasets/verify_data.py`, `src/datasets/cache.py`.

## EuroSAT MS (all 13 Sentinel-2 bands)

Source zip: `EuroSATallBands.zip` from
<https://huggingface.co/datasets/torchgeo/eurosat> (2.07 GB, 27,000 GeoTIFFs).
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
