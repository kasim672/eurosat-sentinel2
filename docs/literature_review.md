# Literature review: label efficiency of Sentinel-2 foundation models on EuroSAT

Every claim below is tied to a cited source. Items that were not checked against the primary
source are marked **UNVERIFIED** or **ASSUMPTION**.
Numbers are quoted only where I read them in the source; the location (table/section/page)
is given. See `references.bib` for full citation keys.

---

## 1. EuroSAT (Helber et al.)

- **Paper.** Helber, Bischke, Dengel, Borth, "EuroSAT: A Novel Dataset and Deep Learning
  Benchmark for Land Use and Land Cover Classification," *IEEE JSTARS* 12(7):2217–2226, 2019
  (DOI 10.1109/JSTARS.2019.2918242). An earlier workshop/preprint version appeared as
  arXiv:1709.00029 ("Introducing EuroSAT…", IGARSS 2018). **VERIFIED** title/abstract via
  arXiv:1709.00029 (abstract: "a novel dataset based on Sentinel-2 satellite images covering
  13 spectral bands … 10 classes with in total 27,000 labeled and geo-referenced images").
  Exact JSTARS volume/pages/DOI: **UNVERIFIED by direct fetch** (widely cited
  as JSTARS 2019; treat page numbers as needing a final check against IEEE Xplore).
- **Content (VERIFIED from arXiv abstract).** 27,000 labeled, geo-referenced images; 10 LULC
  classes; based on Sentinel-2 covering 13 spectral bands. Image patches are 64×64 px.
  Patch size 64×64 and 10 m GSD for the RGB/MS tiles are standard dataset facts; the 64×64
  size was measured on the files used in this repository (`results/data_facts.json`).
- **RGB vs MS.** EuroSAT ships two forms: a 3-band RGB JPEG version and a 13-band
  multispectral (MS) GeoTIFF version (EuroSATallBands). **VERIFIED** that the dataset covers
  13 bands (arXiv abstract). The split into an RGB-only distribution vs. the 13-band
  distribution is standard and corroborated by HuggingFace dataset cards
  (blanchon/EuroSAT_MSI) — **VERIFIED as commonly documented**, not from the original paper text.
- **The 13 bands and file/channel order.** Sentinel-2 MSI bands are
  B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12. In the EuroSAT MS GeoTIFF,
  the conventional channel order follows this Sentinel-2 band numbering (B01…B12 with B8A
  inserted after B08). **VERIFIED in this repository**: the files used here store B01 to B12 followed by
  B08A (B08A last, index 12; `results/data_facts.json`), which differs from the numbering above. One EuroSAT fork README explicitly notes
  "B01, B09 and B10 are intended … for the correction of atmospheric effects" — **VERIFIED**
  that the 13-band set includes the atmospheric bands. The band order of the files is recorded in
  `results/data_facts.json` and is not assumed.

### TorchGeo's EuroSAT split and spatial split
- TorchGeo exposes `EuroSAT` (13-band) and `EuroSAT100` plus predefined `train/val/test`
  splits distributed as text files of filenames. **UNVERIFIED against the TorchGeo source for the split file md5s.**
  The commonly cited origin of the random split is Neumann et al., "In-domain representation
  learning for remote sensing", 2019, which published reproducible EuroSAT splits
  (**UNVERIFIED** against the paper). A longitude-based variant (`EuroSATSpatial`, added in TorchGeo 0.6)
  exists in the installed TorchGeo 0.8.1; its original source is not stated in the docstring
  (**UNVERIFIED**). Split sizes (16,200 / 5,400 / 5,400) were measured in this repository.
- **Flag:** The default EuroSAT split is an **image-level random split**, which does NOT
  control for spatial autocorrelation (neighbouring patches from the same scene can land in
  both train and test). This is the core motivation for a spatial split. See §5 Pitfalls.

## 2. SSL4EO-S12 (Wang et al.)

- **Paper.** Wang, Braham, Xiong, Liu, Albrecht, Zhu, "SSL4EO-S12: A Large-Scale Multi-Modal,
  Multi-Temporal Dataset for Self-Supervised Learning in Earth Observation,"
  *IEEE Geoscience and Remote Sensing Magazine* (GRSM), 2023; arXiv:2211.07044.
  **VERIFIED** title and arXiv id. Exact GRSM volume/issue/pages: **UNVERIFIED**.
- **Methods (VERIFIED from arXiv abstract/snippet).** "We demonstrate SSL4EO-S12 to succeed in
  self-supervised pre-training for a set of representative methods: MoCo-v2, DINO, MAE and
  data2vec, and multiple downstream applications including scene classification, semantic
  segmentation and change detection."
- **Data (VERIFIED from abstract).** Unlabeled, global, multimodal (Sentinel-1 SAR +
  Sentinel-2 L1C and L2A), multi-seasonal corpus. The commonly cited size is ~1 million
  locations × 4 seasons; the exact patch count and size are **UNVERIFIED** against the SSL4EO-S12 repository
  (zhu-xlab/SSL4EO-S12) and are not used in this study.
- **v1.1 update.** SSL4EO-S12 v1.1 (arXiv:2503.00168, 2025) addresses data misalignment.
  **VERIFIED** title/abstract.
- **Weights TorchGeo exposes.** TorchGeo publishes SSL4EO-S12 pretrained weights (e.g.
  ResNet-18/50 and ViT-S backbones for MoCo/DINO/MAE on Sentinel-1/-2). The weight enums used here
  (`ResNet50_Weights.SENTINEL2_ALL_MOCO`, `SENTINEL2_RGB_MOCO`, `ViTSmall16_Weights.SENTINEL2_ALL_MOCO`)
  were listed programmatically in the installed TorchGeo 0.8.1, with bands, in_chans and
  normalisation, in `results/model_facts.json`.
- **Normalization.** SSL4EO-S12 weights expect a specific per-band mean/std (the published
  SSL4EO statistics), NOT ImageNet statistics, and typically operate on L2A reflectance / a
  fixed scaling. In the installed TorchGeo 0.8.1 the Sentinel-2 MoCo weight transform is
  Resize(256), CenterCrop(224), Normalize(mean 0, std 10000), as printed by `weights.transforms` and recorded in `docs/data_and_models.md`.
  Using ImageNet normalization with SSL4EO weights is a
  documented failure mode (see §5).

## 3. Other EO foundation models (brief)

- **SatMAE.** Cong et al., "SatMAE: Pre-training Transformers for Temporal and Multi-Spectral
  Satellite Imagery," *NeurIPS 2022*; arXiv:2207.08051. **VERIFIED** title + NeurIPS 2022
  (proceedings.neurips.cc). Groups multispectral bands with distinct spectral positional
  encodings; adds temporal embeddings. SatMAE++ (Noman et al., CVPR 2024, arXiv:2403.05419)
  adds multi-scale pretraining — **VERIFIED** title/abstract.
- **Prithvi-EO-2.0.** Szwarcman et al., "Prithvi-EO-2.0: A Versatile Multi-Temporal Foundation
  Model for Earth Observation Applications," arXiv:2412.02732 (2024), IBM/NASA.
  **VERIFIED** title, author list (lead Daniela Szwarcman), and that it is trained on
  "4.2 million global time series samples from NASA's Harmonized Landsat and Sentinel-2 … at
  30-m resolution" (abstract). Available on HuggingFace / IBM TerraTorch.
- **CROMA.** Fuller, Millard, Green, "CROMA: Remote Sensing Representations with Contrastive
  Radar-Optical Masked Autoencoders," *NeurIPS 2023*; arXiv:2311.00566. **PARTIALLY VERIFIED**:
  title/venue well-documented in the literature; not re-fetched, so the arXiv id is **UNVERIFIED**.
- **DOFA.** Xiong et al., "Neural Plasticity-Inspired Multimodal Foundation Model for Earth
  Observation" (DOFA, "Dynamic One-For-All"), arXiv:2403.15356 (2024). Wavelength-conditioned,
  handles arbitrary band sets. **PARTIALLY VERIFIED** (appears in GEO-Bench evaluations as
  "DOFA"); arXiv id **UNVERIFIED**.

## 4. Label-efficiency / foundation-model benchmarks

- **GEO-Bench.** Lacoste et al., "GEO-Bench: Toward Foundation Models for Earth Monitoring,"
  *NeurIPS 2023 Datasets & Benchmarks*; arXiv:2306.03831. **VERIFIED** title + NeurIPS 2023
  (proceedings.neurips.cc). Abstract (VERIFIED): "a benchmark comprised of six classification
  and six segmentation tasks." Designed to measure how pretrained EO models transfer,
  including few-shot/label-efficiency style evaluation.
- **GEO-Bench-2.** arXiv:2511.15658 (2025): "19 permissively-licensed datasets" spanning
  classification, segmentation, regression, detection, instance segmentation. **VERIFIED**
  abstract. (Newer; cite as the successor.)
- **PANGAEA.** A reproducible evaluation benchmark/protocol for geospatial foundation models
  (Marsocci et al., 2024, arXiv:2412.04204). **PARTIALLY VERIFIED**: known in the literature as
  a GFM benchmark; arXiv id and author list **UNVERIFIED**.
- **SSL4EO-L.** Stewart et al., "SSL4EO-L: Datasets and Foundation Models for Landsat Imagery,"
  *NeurIPS 2023 Datasets & Benchmarks*. **VERIFIED** title/venue (proceedings.neurips.cc) — the
  Landsat sibling of SSL4EO-S12, relevant for the TorchGeo weights ecosystem.

## 5. Pitfalls (directly relevant to this project)

1. **Adapting an ImageNet 3-channel first layer to 13 bands.** ImageNet-pretrained backbones
   have a `conv1` with `in_channels=3`. For 13-band EuroSAT you must either (a) inflate/replace
   `conv1` to 13 channels (random-init the extra channels or replicate/average RGB weights), or
   (b) use a model pretrained natively on 13 bands (SSL4EO-S12). Naively feeding 13 bands into a
   3-channel layer is impossible; silently selecting only RGB bands discards the MS advantage.
   This is a well-known transfer-learning issue; treat the exact strategy as a **design choice to
   document**, not a claimed result.
2. **Normalization mismatch.** SSL4EO-S12 / torchgeo weights expect SSL4EO per-band statistics
   (and a specific reflectance scaling), not ImageNet mean/std. Mixing them degrades accuracy.
   Read the stats from the weight `.meta` and apply exactly those. (See §2.)
3. **EuroSAT saturation / near-ceiling accuracy.** Modern backbones reach very high accuracy on
   EuroSAT (reported in the high 90s %), so EuroSAT is partly "saturated" — small absolute gaps
   are easy to over-interpret. This motivates studying **label efficiency** (few-shot /
   low-label regimes) rather than full-data top-1. (General community observation; specific
   numbers only where cited in §6.)
4. **Spatial autocorrelation in image-level splits.** The default random split can place spatially
   adjacent/overlapping patches in both train and test, inflating accuracy. A spatial/geographic
   split gives a more honest generalization estimate. This is the project's central methodological
   point.

## 6. Reported EuroSAT results in the literature (table)

Rows that were not checked against the primary source are marked **UNVERIFIED** and should not
be quoted as fact until read from the source.

| Setting | Model | Metric | Value | Source | Verification |
|---|---|---|---|---|---|
| Original benchmark, RGB, full data | ResNet-50 (ImageNet init) | Overall accuracy | ~98.57% (widely cited) | Helber et al. 2019 (JSTARS) | **UNVERIFIED** (not read from the paper table) |
| Original benchmark, all 13 bands | GoogLeNet/ResNet-50 CNNs | Overall accuracy | ~98%+ (abstract reports "benchmarks … with its spectral bands") | Helber arXiv:1709.00029 | abstract VERIFIED; exact value **UNVERIFIED** |
| SSL pretrain → EuroSAT linear/finetune | SSL4EO-S12 backbones | Accuracy | reported competitive/SOTA | Wang et al. 2023 | **UNVERIFIED numeric** — read from paper |
| Few-shot / label-efficiency | various GFMs | Accuracy vs #labels | varies | GEO-Bench (Lacoste 2023) | **UNVERIFIED numeric** |

> Note: the ~98.57% figure for the original EuroSAT ResNet-50 is widely quoted but was not read
> from the IEEE paper for this repository, so it carries an **UNVERIFIED** tag. It is not used in
> any comparison in this repository.

## 7. Research gap this project addresses

Prior work establishes (a) EuroSAT as a saturated, image-level-random-split benchmark, and
(b) a growing set of EO foundation models (SSL4EO-S12, SatMAE, Prithvi, CROMA, DOFA) with
pretrained weights exposed via TorchGeo. What is under-reported is a **controlled, honest
label-efficiency comparison** that (1) uses the native 13-band MS input with the *correct*
per-model normalization, (2) compares an ImageNet-adapted first-layer baseline against
SSL4EO-S12-pretrained backbones **under identical low-label budgets**, and (3) evaluates on a
**spatial split** to remove the autocorrelation inflation that image-level splits introduce.
The contribution of this repository is this controlled comparison: how much labelled EuroSAT data does each
pretraining strategy need to reach a target accuracy, measured without data leakage and without
normalization/first-layer confounds.
