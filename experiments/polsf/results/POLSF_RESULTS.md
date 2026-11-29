# PolSF AIRSAR San Francisco (L-band quad-pol): does the polarimetric phase help?

Patch classification (16×16), spatially disjoint block split (30 % of 32×32 blocks train area, no train/test window overlap), n training patches per class, mean ± std over 3 seeds (split and init). OA overall accuracy, AA mean per-class recall, κ Cohen's kappa; then recall per class. Pow = log powers only; +Mag = coherence magnitudes; +HHVV = HH–VV correlation (with phase); +Coh = full normalised covariance (all correlations with phase).

## 100 training patches per class

| features | seeds | OA | AA | κ | Bare soil | Mountain | Water | Urban | Vegetation |
|---|---|---|---|---|---|---|---|---|---|
| Pow | 3 | 90.8 ± 0.6 | 85.6 ± 2.7 | 0.860 | 82.3 ± 15.0 | 81.0 ± 9.1 | 97.3 ± 1.1 | 89.6 ± 1.6 | 77.7 ± 8.1 |
| Pow+Mag | 3 | 91.3 ± 0.6 | 86.6 ± 2.9 | 0.870 | 78.8 ± 13.0 | 89.1 ± 1.8 | 97.2 ± 0.8 | 89.1 ± 0.7 | 79.0 ± 4.2 |
| Pow+HHVV | 3 | 93.5 ± 0.8 | 90.1 ± 3.5 | 0.901 | 82.4 ± 13.3 | 95.3 ± 3.7 | 97.8 ± 0.5 | 91.4 ± 0.4 | 83.8 ± 9.3 |
| Pow+Coh | 3 | 93.8 ± 0.6 | 91.7 ± 2.9 | 0.906 | 83.6 ± 14.8 | 96.6 ± 2.1 | 98.0 ± 0.5 | 90.4 ± 1.0 | 89.9 ± 1.9 |

## 1000 training patches per class

| features | seeds | OA | AA | κ | Bare soil | Mountain | Water | Urban | Vegetation |
|---|---|---|---|---|---|---|---|---|---|
| Pow | 3 | 94.0 ± 0.8 | 88.0 ± 3.0 | 0.907 | 79.6 ± 12.4 | 86.5 ± 4.0 | 98.6 ± 0.1 | 94.1 ± 0.8 | 81.3 ± 6.2 |
| Pow+Mag | 3 | 94.2 ± 0.9 | 88.2 ± 2.1 | 0.911 | 79.7 ± 12.0 | 88.8 ± 6.0 | 98.4 ± 0.7 | 94.6 ± 1.9 | 79.7 ± 1.8 |
| Pow+HHVV | 3 | 96.0 ± 0.9 | 91.0 ± 2.3 | 0.938 | 78.3 ± 13.0 | 95.1 ± 3.7 | 98.8 ± 0.5 | 95.8 ± 1.0 | 87.1 ± 2.7 |
| Pow+Coh | 3 | 96.2 ± 0.7 | 91.0 ± 1.5 | 0.942 | 74.7 ± 8.0 | 96.2 ± 1.8 | 98.9 ± 0.2 | 95.8 ± 1.0 | 89.4 ± 0.7 |
