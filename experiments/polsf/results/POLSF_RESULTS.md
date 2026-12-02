# PolSF AIRSAR San Francisco (L-band quad-pol): does the polarimetric phase help?

Patch classification (16x16), spatially disjoint block split (30 % of 32x32 blocks train area, no train/test window overlap), n training patches per class, mean +/- std over 5 seeds (split and init). OA overall accuracy, AA mean per-class recall, kappa Cohen's kappa; then recall per class. Pow = log powers only; +Mag = coherence magnitudes; +HHVV = HH-VV correlation (with phase); +Coh = full normalised covariance (all correlations with phase).

## 100 training patches per class

| features | seeds | OA | AA | kappa | Bare soil | Mountain | Water | Urban | Vegetation |
|---|---|---|---|---|---|---|---|---|---|
| Pow | 5 | 91.1 +/- 0.7 | 85.8 +/- 2.3 | 0.864 | 80.2 +/- 12.6 | 83.2 +/- 8.1 | 96.8 +/- 1.2 | 89.6 +/- 2.0 | 79.4 +/- 6.5 |
| Pow+Mag | 5 | 91.8 +/- 0.9 | 86.8 +/- 2.7 | 0.876 | 76.9 +/- 13.4 | 89.8 +/- 2.1 | 96.9 +/- 0.8 | 89.8 +/- 1.9 | 80.4 +/- 3.6 |
| Pow+HHVV | 5 | 93.7 +/- 0.8 | 90.0 +/- 2.9 | 0.903 | 81.1 +/- 11.1 | 95.3 +/- 2.9 | 97.5 +/- 0.6 | 91.9 +/- 2.3 | 84.2 +/- 7.1 |
| Pow+Coh | 5 | 94.0 +/- 0.8 | 91.0 +/- 2.8 | 0.908 | 78.4 +/- 15.8 | 96.8 +/- 1.9 | 97.9 +/- 0.5 | 91.0 +/- 2.1 | 90.7 +/- 1.7 |

## 1000 training patches per class

| features | seeds | OA | AA | kappa | Bare soil | Mountain | Water | Urban | Vegetation |
|---|---|---|---|---|---|---|---|---|---|
| Pow | 5 | 94.2 +/- 0.7 | 87.9 +/- 2.5 | 0.911 | 76.1 +/- 12.3 | 88.4 +/- 4.0 | 98.2 +/- 0.8 | 94.2 +/- 0.9 | 82.6 +/- 4.8 |
| Pow+Mag | 5 | 94.4 +/- 0.8 | 88.1 +/- 2.1 | 0.914 | 75.4 +/- 13.6 | 91.2 +/- 5.4 | 98.4 +/- 0.5 | 94.1 +/- 1.8 | 81.2 +/- 2.7 |
| Pow+HHVV | 5 | 96.0 +/- 0.6 | 90.6 +/- 2.6 | 0.938 | 75.7 +/- 13.3 | 95.4 +/- 2.9 | 98.6 +/- 0.4 | 95.8 +/- 1.1 | 87.4 +/- 2.0 |
| Pow+Coh | 5 | 96.3 +/- 0.5 | 90.8 +/- 2.0 | 0.943 | 72.6 +/- 10.4 | 96.2 +/- 1.8 | 98.8 +/- 0.3 | 95.8 +/- 1.0 | 90.7 +/- 1.9 |
