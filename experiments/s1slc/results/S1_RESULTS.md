# S1SLC_CVDL results (Sentinel-1 StripMap SLC, HH + HV, 7 classes)

Strict float32 evaluation. 'cons' = share of test patches whose prediction is unchanged by the nuisance. Urban recall = mean recall of HD, HR, LD, IR. Random split: mean +/- std over 3 seeds. Leave-one-city-out: one run per held-out city.

## Random split (70 / 15 / 15)

| model | seeds | acc | macro-F1 | urban recall | phase cons | +/-2 px cons | circ cons | Doppler 4 acc ax0 / ax1 |
|---|---|---|---|---|---|---|---|---|
| Real-Amp | 3 | 83.2 +/- 0.3 | 83.3 +/- 0.5 | 75.5 +/- 1.4 | 100.0 +/- 0.0 | 97.2 +/- 0.3 | 100.0 +/- 0.0 | 83.2 +/- 0.3 / 83.2 +/- 0.3 |
| Real-ReIm | 3 | 82.5 +/- 0.0 | 82.5 +/- 0.1 | 74.5 +/- 0.8 | 95.0 +/- 0.3 | 97.1 +/- 0.2 | 100.0 +/- 0.0 | 82.0 +/- 0.2 / 82.2 +/- 0.6 |
| Inv-Herm | 3 | 82.8 +/- 0.3 | 82.8 +/- 0.3 | 74.7 +/- 1.0 | 100.0 +/- 0.0 | 97.1 +/- 0.2 | 100.0 +/- 0.0 | 81.8 +/- 0.6 / 82.3 +/- 0.5 |
| Fuse-AmpHerm | 3 | 82.8 +/- 0.2 | 82.9 +/- 0.3 | 75.1 +/- 0.9 | 100.0 +/- 0.0 | 97.4 +/- 0.4 | 100.0 +/- 0.0 | 82.2 +/- 0.2 / 82.9 +/- 0.4 |
| Fuse-AmpHerm+dcanon | 3 | 82.9 +/- 0.3 | 82.9 +/- 0.3 | 75.0 +/- 0.9 | 100.0 +/- 0.0 | 97.3 +/- 0.4 | 98.4 +/- 0.4 | 82.9 +/- 0.3 / 82.9 +/- 0.3 |

## Leave one city out (accuracy / macro-F1 on the held-out city)

| model | test Chicago | test Houston | test Sao Paulo | mean acc |
|---|---|---|---|---|
| Real-Amp | 70.1 / 73.1 | 82.8 / 80.7 | 79.3 / 78.8 | 77.4 |
| Real-ReIm | 70.3 / 72.3 | 81.8 / 79.6 | 76.9 / 76.4 | 76.3 |
| Inv-Herm | 68.3 / 71.8 | 82.4 / 80.4 | 78.5 / 77.7 | 76.4 |
| Fuse-AmpHerm | 70.2 / 70.1 | 82.6 / 80.5 | 78.5 / 77.9 | 77.1 |
| Fuse-AmpHerm+dcanon | 70.0 / 71.4 | 82.9 / 80.8 | 79.0 / 78.4 | 77.3 |

## Per-class recall, random split (mean over seeds)

| model | AG | FR | HD | HR | LD | IR | WR |
|---|---|---|---|---|---|---|---|
| Real-Amp | 91.5 | 87.0 | 71.5 | 77.8 | 68.7 | 84.1 | 100.0 |
| Real-ReIm | 91.1 | 86.3 | 70.2 | 76.5 | 68.0 | 83.5 | 100.0 |
| Inv-Herm | 91.5 | 86.4 | 70.8 | 76.1 | 68.8 | 83.3 | 100.0 |
| Fuse-AmpHerm | 91.2 | 86.7 | 70.6 | 77.8 | 68.1 | 84.1 | 100.0 |
| Fuse-AmpHerm+dcanon | 91.4 | 87.2 | 71.5 | 77.1 | 67.7 | 83.7 | 100.0 |
