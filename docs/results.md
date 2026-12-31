# Results tables

All tables are generated from CSVs in `results/` (linear probe on frozen features, test set, mean over seeds 0, 1, 2; ± is the standard deviation over seeds). At 100% labels all seeds use the same training set and the optimiser is deterministic, so the std is 0.000 (to 3 digits).

## Test accuracy, random split (`results/linear_probe_summary.csv`)
| Backbone | 1% | 5% | 10% | 100% |
|---|---|---|---|---|
| r50_imagenet_13 | 0.789 ± 0.004 | 0.888 ± 0.004 | 0.906 ± 0.002 | 0.940 ± 0.000 |
| r50_imagenet_rgb | 0.850 ± 0.002 | 0.920 ± 0.002 | 0.931 ± 0.001 | 0.963 ± 0.000 |
| r50_ssl4eo_13 | 0.940 ± 0.003 | 0.965 ± 0.002 | 0.972 ± 0.000 | 0.985 ± 0.000 |
| r50_ssl4eo_rgb | 0.918 ± 0.004 | 0.951 ± 0.003 | 0.959 ± 0.000 | 0.980 ± 0.000 |
| vit_imagenet_13 | 0.867 ± 0.007 | 0.922 ± 0.004 | 0.933 ± 0.003 | 0.952 ± 0.000 |
| vit_imagenet_rgb | 0.886 ± 0.006 | 0.934 ± 0.001 | 0.942 ± 0.004 | 0.961 ± 0.000 |
| vit_ssl4eo_13 | 0.932 ± 0.004 | 0.959 ± 0.003 | 0.965 ± 0.002 | 0.979 ± 0.000 |

## Test macro-F1, random split
| Backbone | 1% | 5% | 10% | 100% |
|---|---|---|---|---|
| r50_imagenet_13 | 0.781 | 0.885 | 0.904 | 0.938 |
| r50_imagenet_rgb | 0.844 | 0.917 | 0.929 | 0.962 |
| r50_ssl4eo_13 | 0.937 | 0.963 | 0.971 | 0.985 |
| r50_ssl4eo_rgb | 0.915 | 0.949 | 0.957 | 0.980 |
| vit_imagenet_13 | 0.863 | 0.920 | 0.931 | 0.950 |
| vit_imagenet_rgb | 0.882 | 0.932 | 0.941 | 0.960 |
| vit_ssl4eo_13 | 0.930 | 0.958 | 0.963 | 0.978 |

## Test accuracy, spatial split (`results/linear_probe_spatial_summary.csv`)
| Backbone | 1% | 5% | 10% | 100% |
|---|---|---|---|---|
| r50_imagenet_13 | 0.779 ± 0.026 | 0.839 ± 0.005 | 0.857 ± 0.010 | 0.887 ± 0.000 |
| r50_imagenet_rgb | 0.849 ± 0.010 | 0.899 ± 0.006 | 0.909 ± 0.002 | 0.929 ± 0.000 |
| r50_ssl4eo_13 | 0.939 ± 0.009 | 0.950 ± 0.004 | 0.957 ± 0.000 | 0.974 ± 0.000 |
| r50_ssl4eo_rgb | 0.904 ± 0.002 | 0.937 ± 0.009 | 0.943 ± 0.003 | 0.957 ± 0.000 |
| vit_imagenet_13 | 0.833 ± 0.004 | 0.894 ± 0.003 | 0.900 ± 0.003 | 0.922 ± 0.000 |
| vit_imagenet_rgb | 0.837 ± 0.008 | 0.883 ± 0.002 | 0.897 ± 0.007 | 0.920 ± 0.000 |
| vit_ssl4eo_13 | 0.930 ± 0.001 | 0.949 ± 0.005 | 0.955 ± 0.001 | 0.967 ± 0.000 |

## Test macro-F1, spatial split
| Backbone | 1% | 5% | 10% | 100% |
|---|---|---|---|---|
| r50_imagenet_13 | 0.714 | 0.793 | 0.819 | 0.851 |
| r50_imagenet_rgb | 0.785 | 0.861 | 0.876 | 0.906 |
| r50_ssl4eo_13 | 0.898 | 0.915 | 0.926 | 0.954 |
| r50_ssl4eo_rgb | 0.860 | 0.908 | 0.914 | 0.937 |
| vit_imagenet_13 | 0.763 | 0.846 | 0.854 | 0.881 |
| vit_imagenet_rgb | 0.769 | 0.838 | 0.853 | 0.883 |
| vit_ssl4eo_13 | 0.890 | 0.913 | 0.927 | 0.945 |

## Label equivalence, random split (`results/label_equivalence.csv`)
Number of labelled images the ImageNet model would need to match the SSL4EO model at 1/5/10% labels. Linear interpolation in log10(labels) between the four measured points. `>100%` means the ImageNet model never reaches that accuracy within the 16,200 available training images; no extrapolation is done.

| imagenet_model | ssl4eo_model | ssl_fraction | ssl_n_labels | ssl_target_accuracy | imagenet_labels_needed | imagenet_to_ssl_label_ratio | flag |
|---|---|---|---|---|---|---|---|
| r50_imagenet_13 | r50_ssl4eo_13 | 0.01 | 163 | 0.9402 | >16200 (>100%) | nan | >100% |
| r50_imagenet_13 | r50_ssl4eo_13 | 0.05 | 810 | 0.9648 | >16200 (>100%) | nan | >100% |
| r50_imagenet_13 | r50_ssl4eo_13 | 0.1 | 1620 | 0.9722 | >16200 (>100%) | nan | >100% |
| vit_imagenet_13 | vit_ssl4eo_13 | 0.01 | 163 | 0.9323 | 1558 | 9.56 | interp |
| vit_imagenet_13 | vit_ssl4eo_13 | 0.05 | 810 | 0.9594 | >16200 (>100%) | nan | >100% |
| vit_imagenet_13 | vit_ssl4eo_13 | 0.1 | 1620 | 0.9646 | >16200 (>100%) | nan | >100% |
| r50_imagenet_rgb | r50_ssl4eo_rgb | 0.01 | 163 | 0.918 | 776 | 4.76 | interp |
| r50_imagenet_rgb | r50_ssl4eo_rgb | 0.05 | 810 | 0.9507 | 6667 | 8.23 | interp |
| r50_imagenet_rgb | r50_ssl4eo_rgb | 0.1 | 1620 | 0.9587 | 11877 | 7.33 | interp |
| best_imagenet | r50_ssl4eo_13 | 0.01 | 163 | 0.9402 | 1359 | 8.34 | interp |
| best_imagenet | r50_ssl4eo_13 | 0.05 | 810 | 0.9648 | >16200 (>100%) | nan | >100% |
| best_imagenet | r50_ssl4eo_13 | 0.1 | 1620 | 0.9722 | >16200 (>100%) | nan | >100% |

## Agricultural classes (`results/agri_classes.csv`)
f1_mean is the mean over 3 seeds from the summary CSVs. recall, precision and the top confusion come from the confusion matrices summed over the 3 seeds (`experiments/linear_probe*/<run>/confusion_matrix.csv`). `top_confusion_into` is the most frequent wrong predicted class for true samples of that class; the share is relative to all true samples of the class.

| split | fraction | backbone | class | f1_mean | recall | precision | top_confusion_into | top_confusion_share_of_class |
|---|---|---|---|---|---|---|---|---|
| random | 0.01 | r50_imagenet_rgb | AnnualCrop | 0.881 | 0.907 | 0.856 | PermanentCrop | 0.024 |
| random | 0.01 | r50_imagenet_rgb | PermanentCrop | 0.784 | 0.735 | 0.842 | AnnualCrop | 0.08 |
| random | 0.01 | r50_imagenet_rgb | Pasture | 0.829 | 0.827 | 0.831 | PermanentCrop | 0.047 |
| random | 0.01 | r50_imagenet_rgb | HerbaceousVegetation | 0.834 | 0.828 | 0.84 | Forest | 0.106 |
| random | 0.01 | r50_ssl4eo_13 | AnnualCrop | 0.968 | 0.982 | 0.954 | PermanentCrop | 0.012 |
| random | 0.01 | r50_ssl4eo_13 | PermanentCrop | 0.925 | 0.915 | 0.934 | HerbaceousVegetation | 0.032 |
| random | 0.01 | r50_ssl4eo_13 | Pasture | 0.938 | 0.94 | 0.936 | HerbaceousVegetation | 0.034 |
| random | 0.01 | r50_ssl4eo_13 | HerbaceousVegetation | 0.942 | 0.956 | 0.927 | Forest | 0.015 |
| random | 1.0 | r50_imagenet_rgb | AnnualCrop | 0.972 | 0.973 | 0.97 | PermanentCrop | 0.015 |
| random | 1.0 | r50_imagenet_rgb | PermanentCrop | 0.932 | 0.907 | 0.959 | HerbaceousVegetation | 0.039 |
| random | 1.0 | r50_imagenet_rgb | Pasture | 0.95 | 0.96 | 0.941 | Forest | 0.01 |
| random | 1.0 | r50_imagenet_rgb | HerbaceousVegetation | 0.956 | 0.972 | 0.941 | Forest | 0.007 |
| random | 1.0 | r50_ssl4eo_13 | AnnualCrop | 0.992 | 0.997 | 0.988 | Highway | 0.002 |
| random | 1.0 | r50_ssl4eo_13 | PermanentCrop | 0.984 | 0.976 | 0.992 | HerbaceousVegetation | 0.011 |
| random | 1.0 | r50_ssl4eo_13 | Pasture | 0.98 | 0.985 | 0.975 | HerbaceousVegetation | 0.008 |
| random | 1.0 | r50_ssl4eo_13 | HerbaceousVegetation | 0.984 | 0.986 | 0.981 | Pasture | 0.009 |
| spatial | 0.01 | r50_imagenet_rgb | AnnualCrop | 0.906 | 0.877 | 0.936 | PermanentCrop | 0.033 |
| spatial | 0.01 | r50_imagenet_rgb | PermanentCrop | 0.549 | 0.46 | 0.693 | Residential | 0.229 |
| spatial | 0.01 | r50_imagenet_rgb | Pasture | 0.556 | 0.606 | 0.516 | HerbaceousVegetation | 0.29 |
| spatial | 0.01 | r50_imagenet_rgb | HerbaceousVegetation | 0.831 | 0.878 | 0.788 | Residential | 0.057 |
| spatial | 0.01 | r50_ssl4eo_13 | AnnualCrop | 0.972 | 0.968 | 0.977 | PermanentCrop | 0.014 |
| spatial | 0.01 | r50_ssl4eo_13 | PermanentCrop | 0.892 | 0.933 | 0.852 | HerbaceousVegetation | 0.027 |
| spatial | 0.01 | r50_ssl4eo_13 | Pasture | 0.64 | 0.493 | 0.919 | HerbaceousVegetation | 0.377 |
| spatial | 0.01 | r50_ssl4eo_13 | HerbaceousVegetation | 0.924 | 0.963 | 0.888 | PermanentCrop | 0.032 |
| spatial | 1.0 | r50_imagenet_rgb | AnnualCrop | 0.923 | 0.873 | 0.979 | PermanentCrop | 0.073 |
| spatial | 1.0 | r50_imagenet_rgb | PermanentCrop | 0.717 | 0.772 | 0.67 | HerbaceousVegetation | 0.137 |
| spatial | 1.0 | r50_imagenet_rgb | Pasture | 0.819 | 0.765 | 0.88 | HerbaceousVegetation | 0.156 |
| spatial | 1.0 | r50_imagenet_rgb | HerbaceousVegetation | 0.901 | 0.907 | 0.896 | PermanentCrop | 0.06 |
| spatial | 1.0 | r50_ssl4eo_13 | AnnualCrop | 0.98 | 0.978 | 0.982 | PermanentCrop | 0.017 |
| spatial | 1.0 | r50_ssl4eo_13 | PermanentCrop | 0.935 | 0.958 | 0.913 | HerbaceousVegetation | 0.016 |
| spatial | 1.0 | r50_ssl4eo_13 | Pasture | 0.778 | 0.67 | 0.928 | HerbaceousVegetation | 0.217 |
| spatial | 1.0 | r50_ssl4eo_13 | HerbaceousVegetation | 0.965 | 0.969 | 0.96 | PermanentCrop | 0.015 |

## Compute cost of feature extraction (`results/compute_cost.csv`, RTX 4060, AMP)
| backbone | n_params | extraction_sec | peak_vram_mb |
|---|---|---|---|
| r50_imagenet_rgb | 23508032 | 44.04 | 840.3 |
| r50_imagenet_13 | 23539392 | 46.33 | 1213.4 |
| r50_ssl4eo_rgb | 23508032 | 44.99 | 840.3 |
| r50_ssl4eo_13 | 23539392 | 54.04 | 1213.4 |
| vit_imagenet_rgb | 21665664 | 25.92 | 522.8 |
| vit_imagenet_13 | 22648704 | 32.25 | 892.6 |
| vit_ssl4eo_13 | 22648704 | 36.87 | 892.0 |

## Figures

All figures are written by `src/make_figures.py` or `src/agri_figures.py` from the CSV files in `results/`.

| Figure | Caption |
|---|---|
| `figures/accuracy_vs_fraction.png` | Test accuracy against label fraction (mean and standard deviation over 3 seeds) for the seven backbones, random split. |
| `figures/macro_f1_vs_fraction.png` | Test macro-F1 against label fraction, same setting. |
| `figures/rgb_vs_13band.png` | RGB input (dashed) against 13-band input (solid) for each backbone family, random split. |
| `figures/per_class_f1_frac1.png` | Per-class F1 for each backbone at 1% labels, mean over seeds. |
| `figures/confusion_r50_ssl4eo_13_frac1.png`, `figures/confusion_r50_ssl4eo_13_frac100.png` | Row-normalised confusion matrices of `r50_ssl4eo_13` at 1% and 100% labels (one seed). |
| `figures/confusion_r50_imagenet_rgb_frac1.png`, `figures/confusion_r50_imagenet_rgb_frac100.png` | Row-normalised confusion matrices of `r50_imagenet_rgb` at 1% and 100% labels (one seed). |
| `figures/random_vs_spatial.png` | Test accuracy on the random and the longitude-based spatial split at each label fraction. |
| `figures/label_equivalence.png` | Number of ImageNet labels that match the SSL4EO accuracy at 1%, 5% and 10% labels, random split. |
| `figures/agri_classes.png` | F1 of the four agricultural and vegetation classes and the main confusion target, on both splits. |

