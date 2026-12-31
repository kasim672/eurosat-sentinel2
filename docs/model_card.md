# Model card: frozen backbones with a linear probe

This repo uses existing pretrained backbones, with weights downloaded by the libraries. It evaluates them with a logistic-regression head.

| Item | Detail |
|---|---|
| Backbones | ResNet50 and ViT-S/16; ImageNet (timm) or SSL4EO-S12 MoCo (TorchGeo 0.8.1); RGB or 13 bands |
| Head | Multinomial logistic regression on frozen features (not released, refitted in seconds) |
| Task | 10-class land-use/land-cover scene classification, EuroSAT MS |
| Training data of the heads | 163 to 16,200 EuroSAT images (1 to 100%) |
| Evaluation | 5,400 test images, random and longitude-based spatial splits, 3 seeds |
| Headline | `r50_ssl4eo_13`: 0.985 (random) and 0.974 (spatial) accuracy at 100% labels; 0.940 and 0.939 at 1% |

## Intended use
Comparing pretraining sources for label efficiency. Not for operational mapping.

## Out of scope and caveats
- Images are 64x64 European scene patches. Results are not evidence for Saudi irrigated agriculture, other sensors, or pixel-level mapping.
- Input is upsampled to 224 pixels for all models, which is not the native pipeline of each backbone.
- Pretrained weights come from third parties; licences are listed in the README (EuroSAT MIT; `resnet50_sentinel2_all_moco` weights CC-BY-4.0; TorchGeo MIT; timm Apache-2.0). Other weight licences follow the terms of their providers.
- The spatial split is a longitude split and may still leave correlated neighbours.
- The results cover linear probes on frozen features. Fine-tuning code is included, and no fine-tuning result is reported.

Numbers: `docs/results.md`.
