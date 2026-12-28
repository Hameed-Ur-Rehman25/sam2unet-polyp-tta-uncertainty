# Measured results

Raw files behind these tables:

- `baseline/`: `eval.py` scores (`metrics*.txt`), per-image scores (`per_image.csv`), summaries (`comparison.csv`, `by_size*.csv`, `precision_recall.csv`) and `train_log.txt`.
- `tta/`: one summary and one per-image JSON file per test set, plus `tta_log.txt`.

## Baseline reproduction (20 epochs, batch 8, seed 1024, epoch-20 checkpoint, CPU inference)
| Dataset | n | mDice paper / ours | mIoU paper / ours | S_alpha | MAE |
|---|---|---|---|---|---|
| Kvasir | 100 | .928 / .918 | .879 / .872 | .936 | .023 |
| CVC-ClinicDB | 62 | .907 / .881 | .856 / .828 | .924 | .016 |
| CVC-ColonDB | 380 | .808 / .805 | .730 / .731 | .876 | .030 |
| CVC-300 | 60 | .894 / .890 | .827 / .828 | .938 | .009 |
| ETIS | 196 | .796 / .778 | .723 / .702 | .874 | .019 |

## Per-image analysis (threshold 0.5; differs from eval.py's mDice, which averages over thresholds)
| Dataset | precision | recall | Dice | failures (Dice<0.5) |
|---|---|---|---|---|
| CVC-300 | .874 | .946 | .899 | 2/60 |
| CVC-ClinicDB | .888 | .927 | .892 | 3/62 |
| CVC-ColonDB | .834 | .837 | .815 | 41/380 |
| ETIS | .761 | .873 | .789 | 25/196 |
| Kvasir | .948 | .930 | .928 | 4/100 |

Dice by polyp area (small <5%, medium 5-15%, large >15% of image), all test images:
small .799 (471), medium .915 (216), large .829 (111).

| Dataset | small | medium | large |
|---|---|---|---|
| CVC-300 | .891 (53) | .952 (6) | .979 (1) |
| CVC-ClinicDB | .841 (29) | .955 (24) | .887 (9) |
| CVC-ColonDB | .801 (227) | .897 (109) | .683 (44) |
| ETIS | .741 (141) | .883 (37) | .970 (18) |
| Kvasir | .889 (21) | .965 (40) | .911 (39) |

Mean of last 20 logged training losses: 0.610.

## Improvement: flip TTA + uncertainty (4 views; CPU; un-flipped view matches test.py output, mean diff 0.000)
| Dataset | mDice orig -> TTA | mIoU orig -> TTA | per-image Dice@0.5 orig -> TTA | images better/worse | error uncertain / confident |
|---|---|---|---|---|---|
| CVC-300 | .890 -> .897 | .828 -> .833 | .899 -> .915 | 12 / 10 | 22.7% / 0.28% |
| CVC-ClinicDB | .881 -> .892 | .828 -> .838 | .892 -> .909 | 20 / 5 | 46.8% / 0.53% |
| Kvasir | .918 -> .915 | .872 -> .866 | .928 -> .934 | 21 / 13 | 25.6% / 0.91% |
| ETIS | .778 -> .785 | .702 -> .710 | .789 -> .818 | 70 / 39 | 25.9% / 0.73% |
| CVC-ColonDB | .805 -> .805 | .731 -> .729 | .815 -> .825 | 120 / 79 | 34.9% / 1.59% |
Inference ~6.0 s/image -> ~24.2 s/image on Colab CPU. Params 216.5 M total, 4.4 M trainable.
