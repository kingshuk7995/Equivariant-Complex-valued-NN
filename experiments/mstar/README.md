# Real-world test: MSTAR SAR target recognition

The professor asked for real-world usage, not only mathematics. The ALOS-2 / PolSF source server (IETR) did not respond on 2026-11-13, so this test uses MSTAR instead. MSTAR is the standard real SAR automatic-target-recognition benchmark.

Full tables: [results/MSTAR_RESULTS.md](results/MSTAR_RESULTS.md). Raw rows: `results/results_v2.jsonl`.

## Setup

**Data**
- 10 vehicle classes of single-look complex X-band chips.
- Train on the 17° depression angle (3,671 chips), test on 15° (3,203 chips), with **all serial numbers**. The usual 10-class SOC benchmark keeps only one serial of BMP2 (SN 9563) and of T72 (SN 132), giving 2,747 / 2,425 chips; here BMP2 has 698 / 587 and T72 691 / 582 chips. Accuracies are therefore not directly comparable with SOC numbers in the literature.
- Source: Kaggle dataset `scream11/mstar-complex-mat`, which stores magnitude and phase. We rebuild `z = |z|·e^{j∠z}`.
- 128 px centre crop, compressed by `log1p(|z|/s)·e^{j∠z}` (phase-equivariant); the network sees the central 96 px.

**Models.** Every model ends in a real CNN with real LPS downsampling (`train/models.py:InvClassifier`), except the last two rows.

| name | input to the real CNN | phase invariance |
|---|---|---|
| Real-Amp | \|z\| | exact (phase discarded) |
| Real-ReIm | [Re z, Im z]: common practice | none |
| Real-ReIm+phaug | same, trained with a random global phase | learned only |
| Inv-Herm | complex 5×5 filter bank → zero-lag Hermitian/Gram features | exact |
| Inv-Coh | complex 5×5 filter bank → normalised coherency + log power | exact |
| P-Norm | fully complex LPS network, paper-style backbone | none |
| G-Norm/H0 | fully complex LPS network, the proposal's phase-equivariant backbone | exact (in exact arithmetic) |

**Training**
- 3,000 steps, batch 64, AdamW + OneCycle, Gumbel τ annealed from 1 to 0.05.
- 3 seeds each.
- Each model trains on 100 % and on 20 % of the training chips. P-Norm and G-Norm/H0 ran at 100 % only.
- 36 runs in total:
  - Kaggle T4, 2 shards, about 5 h each;
  - local RTX 5060, 1 shard.

**Tests.** Each test applies a real acquisition nuisance to every test chip. Evaluation runs in strict float32.

| test | physical meaning | simulation |
|---|---|---|
| phase cons | absolute phase = range mod λ, which is arbitrary | random global phase per chip |
| crop ±k | target not centred in the chip | crop window moved by k px in a random direction (a real, non-circular displacement) |
| circ cons | the LPS theory case | circular roll |
| Dopp k axN | residual Doppler / frequency offset | linear phase ramp of k frequency bins along image axis N |

"cons" is the share of test chips whose predicted class stays the same.

## Results (mean ± std over 3 seeds)

**100 % of the training chips**

| model | acc | phase cons | crop ±8 cons | circ cons | Dopp 1 cons (ax0 / ax1) | Dopp 4 acc (ax0 / ax1) |
|---|---|---|---|---|---|---|
| **Real-Amp** | **92.1 ± 0.9** | 100 | 96.3 | 100 | 100 / 100 | **92.1 / 92.1** |
| Real-ReIm | 84.5 ± 0.5 | 96.3 ± 0.4 | 95.4 | 100 | 95.9 / 96.0 | 47.4 / 89.5 |
| Real-ReIm+phaug | 84.6 ± 0.6 | 96.8 ± 0.3 | 95.1 | 100 | 96.3 / 96.5 | 48.5 / 88.7 |
| Inv-Herm | 85.0 ± 0.5 | **100** | 95.1 | 100 | 97.3 / 98.5 | 48.5 / 89.1 |
| Inv-Coh | 84.8 ± 0.8 | **100** | 95.0 | 100 | 98.7 / 98.1 | 58.0 / 90.6 |
| P-Norm | 68.6 ± 1.2 | 93.2 ± 0.8 | 92.5 | 100 | 87.7 / 91.4 | 28.0 / 74.1 |
| G-Norm/H0 | 29.9 ± 3.7 | 97.6 ± 3.5 (100 in float64) | 89.6 | 97.5 | 86.2 / 85.8 | 27.4 / 28.9 |

**20 % of the training chips**

| model | acc | phase cons | crop ±8 cons | Dopp 4 acc (ax0 / ax1) |
|---|---|---|---|---|
| **Real-Amp** | **82.1 ± 2.2** | 100 | 93.5 | 82.1 / 82.1 |
| Real-ReIm | 72.1 ± 1.0 | 89.3 ± 1.4 | 91.0 | 38.7 / 80.4 |
| Real-ReIm+phaug | 75.0 ± 1.0 | 96.1 ± 0.6 | 94.0 | 41.9 / 83.2 |
| Inv-Herm | 69.7 ± 2.1 | **100** | 93.0 | 38.3 / 77.0 |
| Inv-Coh | 73.8 ± 2.4 | **100** | 93.1 | 42.8 / 80.1 |

## Findings

### 1. The amplitude-only network is the best model on MSTAR

- Real-Amp reaches 92.1 %, about 7 points above every model that uses phase, and leads by 7–10 points with 20 % of the data.
- It is also trivially immune to global phase and to Doppler, since |z| does not change under either.

For single-channel MSTAR, the class is carried by the amplitude pattern (target shape and shadow). The single-look phase is speckle and acts as a nuisance input. In this benchmark, no phase-using architecture we tried turned phase into accuracy. This is the most important honest result. The case for complex/equivariant processing has to come from data where phase *between channels* carries information (PolSAR, InSAR), not from single-channel SLC classification.

### 2. Among models that use phase, exact invariance comes at no cost and augmentation does not reach it

- Inv-Herm and Inv-Coh match the standard Re/Im CNN in accuracy: 85.0 / 84.8 vs 84.5 %.
- They are exactly invariant to the arbitrary absolute phase: 100 % consistency, with a logit change of about 2e-6, i.e. float noise.
- The usual Re/Im network changes its answer on 3.7 % of the chips (10.7 % with 20 % data) when only the absolute phase changes, which carries no physical meaning.
- Random-phase augmentation improves this only to 96.8 % (96.1 % with 20 % data).

Exact invariance is a guarantee; augmentation only approximates it, even when the augmentation is exactly the transformation tested.

### 3. The LPS circular-shift guarantee does not carry over to real target displacement

- Every model with LPS downsampling has 100 % circular-roll consistency, as the theory says.
- When the target really moves inside the chip (crop window moved by ±8 px), every model loses about 4–5 %: 95–96 % consistency, with about the same spread across models.

Real displacement brings in new content at the borders, so the guarantee does not apply. This qualifies the proposal's shift claims: they hold for circular shifts, not for the displacement that occurs in practice.

### 4. Residual Doppler is the nuisance that matters most for phase-using models

- A 4-bin linear phase ramp along image axis 0 roughly halves the accuracy of every phase-using model:
  - 47–58 % at 100 % data;
  - 28 % for P-Norm.
- The same ramp along axis 1 costs only 2–10 points.
- Inv-Coh is the most robust phase-using model: 58.0 vs 47–48 % for the others.
- None of the phase-using models is protected: no model here is Doppler-invariant except Real-Amp.

This backs the proposal's concern that frequency offsets break phase-based features, which is the motivation for the coherence-gated Doppler canonicalisation (checks 07–09). The fix was not tested on real data here.

### 5. Fully complex LPS networks fail on speckled real data

- P-Norm reaches 68.6 % and G-Norm/H0 29.9 %, against 84–92 % for the networks that make real features first.
- Random per-pixel phase makes complex convolutions sum random phasors. The network then cannot build intensity-like features before its first nonlinearity, and bias-free MagNorm/modReLU (the G-backbone) makes this worse.
- Ablations at 500 steps (learning rate, pooling, stem size, width, near-hard selection) did not fix it. Taking the invariant first did.

**G-Norm/H0 is exactly invariant, but numerically fragile.** In float32 its phase consistency is 93.6 % / 100 % / 99.3 % for seeds 0 / 1 / 2, and its relative logit change reaches 98 %. In float64 it is 100 % on all 3 seeds, with a logit change of about 4e-6 (`checks/gnorm_f64.py`; numbers in [RESULTS.md](../../RESULTS.md) §6). So the architecture is exactly invariant, but the trained (mostly dead) network amplifies rounding error enormously: about 1e-7 rounding becomes about 1 in the logits, i.e. roughly 1e7×. Evidence: the same weights score 30.5 % on a Kaggle T4 and 26.0 % on the local GPU for seed 0. Proposal-level claims of "exact" phase invariance should therefore state the arithmetic precision and how well conditioned the trained network is.

## What this means for the proposal

1. **Use invariant-first, not fully complex.** On real SLC data the proposal's fully complex backbone does not learn. Computing Hermitian/coherency invariants first and then using a real LPS CNN works, and keeps exact phase invariance.
2. **The real-world value is guaranteed robustness, not accuracy.** On MSTAR, phase gave no accuracy gain. What the invariant design adds is robustness that is guaranteed rather than learned, in a setting where the standard practice (Re/Im input with augmentation) fails on 3–4 % of the chips.
3. **Choose a dataset where phase matters.** The single-channel MSTAR test is a lower bound: amplitude already contains the class information. The proposal's main experiment should use multi-channel data (PolSAR or InSAR coherence), where cross-channel Hermitian terms hold information that amplitude does not. That is the PolSF/ALOS-2 step (item 1), still waiting on the IETR server.
4. **Doppler is the open problem.** Global phase and circular shifts are solved by construction. Residual Doppler is not, and it costs phase-using models up to 40 points.

## Follow-up A/B (2026-11-15): does phase add to amplitude, and can Doppler be fixed?

This is grid `ab`: 36 further runs (6 models × 2 data fractions × 3 seeds), run on Kaggle T4s in 4 shards (`GRID=ab NSHARDS=4 bash experiments/mstar/kaggle_push.sh push|fetch`). It used 6.8 GPU-hours and was evaluated with v2.

**New models** (`train/models.py`, end of file):
- **`Fuse-AmpCoh` / `Fuse-AmpHerm`:** the stem gives [|z|, coherency or Hermitian features] to the same real LPS CNN. Everything stays phase-invariant.
- **`+dopaug`:** during training, every chip gets a random linear phase ramp of ±4 bins (continuous) on both axes, plus a random global phase.
- **`+dcanon`:** exact Doppler canonicalisation (`DopplerCanon`):
  - A ramp e^{j(an+bm)} multiplies the lag-1 autocorrelations r_h = Σ z[n+1,m] z*[n,m] and r_w = Σ z[n,m+1] z*[n,m] by exactly e^{ja} and e^{jb}.
  - Demodulating by ∠r_h and ∠r_w therefore removes every ramp, whole-bin or fractional, on both axes.
  - What is left is a global phase, which the invariant stem removes.
  - Verified in float64: the output deviation is 0 to 1e-19 (`+dcanon` models, ramp of 2.7 and −1.3 bins plus global phase).

**Results** (mean ± std over 3 seeds; earlier models repeated for comparison; "Dopp 4 ax0" is the shift that halved earlier models):

| model | acc (100 %) | Dopp 4 ax0 acc (100 %) | acc (20 %) | Dopp 4 ax0 acc (20 %) | phase cons |
|---|---|---|---|---|---|
| Real-Amp | **92.1 ± 0.9** | **92.1** | **82.1 ± 2.2** | **82.1** | 100 |
| Real-ReIm | 84.5 ± 0.5 | 47.4 | 72.1 ± 1.0 | 38.7 | 96.3 / 89.3 |
| Real-ReIm+dopaug | 87.3 ± 0.5 | 85.0 | 79.5 ± 0.2 | 77.5 | 97.5 / 96.1 |
| Inv-Coh | 84.8 ± 0.8 | 58.0 | 73.8 ± 2.4 | 42.8 | 100 |
| Inv-Coh+dopaug | **87.9 ± 0.4** | 86.3 | **78.4 ± 2.8** | 76.6 | 100 |
| Inv-Coh+dcanon | 86.1 ± 1.3 | 86.1 (= clean) | 74.1 ± 2.5 | 74.1 (= clean) | 100 |
| Fuse-AmpCoh | 85.5 ± 0.7 | 57.4 | 73.3 ± 2.1 | 46.9 | 100 |
| Fuse-AmpHerm | 84.5 ± 0.2 | 49.9 | 71.0 ± 3.0 | 38.5 | 100 |
| Fuse-AmpCoh+dcanon | 87.1 ± 0.7 | 87.1 (= clean) | 74.3 ± 2.5 | 74.3 (= clean) | 100 |

**A. Adding phase features to amplitude makes the model worse, not better.**
- Fusion reaches 85.5 % (Coh) and 84.5 % (Herm), against 92.1 % for amplitude alone. That is the same level as the phase-only invariant models.
- In single-channel MSTAR, the phase-derived features are not just useless. The network uses them in a way that fails to carry over from the 17° training angle to the 15° test angle, and it overfits.
- This confirms finding 1. A phase benefit has to come from multi-channel data (PolSAR/InSAR, cross-channel terms), not from single-look phase.

**B. Residual Doppler is solved, in two different ways.**
- **Exact canonicalisation (`+dcanon`)**
  - Doppler accuracy equals clean accuracy on every seed. This is a guarantee for any linear ramp, of any size, on either axis.
  - It costs no accuracy: 86.1 vs 84.8 % for Inv-Coh, and 87.1 vs 85.5 % for Fuse-AmpCoh.
  - It does cost exact circular-shift consistency, which falls to 97.0–97.1 % (100 % data) and 95.0–95.5 % (20 % data). Demodulating by a non-integer frequency leaves a non-periodic chip; rounding the frequency to a whole bin would keep circular shifts exact, but would only handle whole-bin ramps.
- **Doppler augmentation (`+dopaug`)**
  - It gets about 98 % of the robustness. Under the 4-bin shift it loses 1.6 points at 100 % data and 1.8 at 20 %.
  - It is the most accurate phase-using model: 87.9 % at 100 % data and 78.4 % at 20 %.
  - Part of the gain is regularisation: Real-ReIm goes from 72.1 to 79.5 % at 20 % data.
- Neither reaches the amplitude-only CNN, which is immune to both nuisances by construction.

**What this adds to "What this means for the proposal":**
- Item 4 (Doppler is the open problem) is now solved for linear ramps. The lag-1 autocorrelation canonicaliser is exact, simple, and costs no accuracy. This is the real-data version of the proposal's Doppler canonicalisation, and it needs no coherence gate to be exact.
  - Its frame is undefined only when r = 0, and in practice only noisy when |r| is small.
  - Real SAR chips are coherent enough that this did not hurt.
- The honest headline for the professor, from 72 real-data runs:
  - The invariant-first design gives exact, guaranteed robustness to absolute phase, circular shift and Doppler, at accuracy equal to or better than the standard phase-using CNN. The standard CNN is not robust to any of them.
  - For single-channel target recognition, though, amplitude alone is still the best input. The case for phase-aware invariant networks therefore has to be made on multi-channel data.
- Open, not done: a canonicaliser that combines Doppler with non-circular target displacement (crop ±8 consistency is still about 95 % everywhere), and the PolSF/ALOS-2 test (the IETR server was still down on 2026-11-15).

## Application: SAR autofocus (grid `af`; see the correction at the end of this section)

**Problem.** Small airborne and drone SAR systems often lack precise motion sensors. Uncompensated platform motion leaves an azimuth *phase error*: every azimuth frequency of the image is multiplied by e^{jφ(k)}, with the same φ for all range lines. This defocuses the amplitude image, and target recognition degrades. The usual fix is a separate autofocus step (phase gradient autofocus, PGA) before the classifier.

**What is compared.** Each model is trained under the usual protocol (3,000 steps, 3 seeds, 100 % and 20 % of the training chips):

| model | idea |
|---|---|
| Real-Amp+defaug | amplitude CNN trained on randomly defocused chips (learned robustness) |
| Real-ReIm+defaug | the usual Re/Im CNN, same augmentation |
| Real-Amp+pga | classical PGA front-end, then the amplitude CNN: the practical pipeline |
| Real-Amp+afcanon | exact autofocus canonicaliser, then the amplitude CNN |
| Inv-Coh+afcanon | canonicaliser, then the invariant coherency CNN |
| Fuse-AmpCoh+afcanon | canonicaliser, then amplitude + coherency |

The **autofocus canonicaliser** (`train/models.py:AutofocusCanon`) works as follows:
- It takes the azimuth spectrum Z(k) and computes the phase gradient arg Σ Z(k+1)·conj(Z(k)), summed over range lines.
- It integrates that gradient and removes the resulting phase.
- A phase error multiplies each term of the sum by exactly e^{j(φ(k+1)−φ(k))}. So the canonicaliser removes *any* azimuth phase error, up to a global phase that the phase-invariant stem then removes.

It is applied on both image axes, because the MSTAR files do not record which axis is azimuth. `checks/check_10_autofocus_canon.py` verifies it:
- the output changes by about 1e-14 under arbitrary phase errors plus a global phase;
- the full models' logits change by at most 2e-17.

**Caveats** (also printed by the check):
- The canonicaliser maps every defocused version of a scene to one canonical image, which is not necessarily the focused one. On a synthetic scene, PGA gives a sharper picture (entropy 4.22 vs 4.78; clean 3.19, defocused 6.34). So the canonicaliser is the tool for *recognition*, and PGA for *pictures*.
- It also removes azimuth position, and any class information in the azimuth spectral phase.
- It relies on many range lines sharing the same φ.

**Test** (`mstar.py afeval`): every saved model, the 39 earlier ones and the new ones, is evaluated with one fixed set of phase errors per chip, along axis 0 and axis 1:
- quadratic defocus with band-edge phase π, 4π and 8π;
- sinusoidal vibration with amplitude π;
- smoothed random-walk motion with RMS π/2 and π.

Results go to `results/results_af.jsonl` and `results/AF_RESULTS.md`. The quick probe `checks/defocus_probe.py` (quadratic error only, saved models only) is superseded by `afeval`.

**How to run (locally):**
```bash
git lfs pull                                        # the 39 saved weights (experiments/mstar/weights)
export MSTAR_OUT=experiments/mstar/results          # PowerShell: $env:MSTAR_OUT="experiments/mstar/results"
uv run python experiments/mstar/mstar.py prepare    # once, after downloading the data
uv run python experiments/mstar/mstar.py grid --grid af      # 36 trainings, about 5–7 h on a laptop GPU
uv run python experiments/mstar/mstar.py afeval              # all saved models under phase errors, ~1 h
```
The grid can be split across machines with `--shard i/n` (for example `--shard 0/2` and `--shard 1/2`). Both `grid` and `afeval` resume where they stopped.

**On Kaggle instead:**
```bash
GRID=af NSHARDS=4 bash experiments/mstar/kaggle_push.sh push 0 1    # later: push 2 3
GRID=af NSHARDS=4 bash experiments/mstar/kaggle_push.sh fetch 0 1 2 3
uv run python experiments/mstar/mstar.py afeval    # locally afterwards: adds the 39 earlier models
```

### Correction (2026-11-29): blur must act on the linear signal

> **Second correction (2026-11-30).** The results below still applied the phase error to the 96 × 96 crop the network sees. The FFT phase multiply is then circular over exactly that window, which is the operator `+afcanon` inverts (and the model PGA assumes), so the flat `+afcanon` rows hold by construction, and blur wraps around the chip edges. Real defocus blurs the whole scene. `mstar.py --blur full` (now the default) applies the error to the full 128 × 128 chip and crops afterwards; results go to `results/AF_RESULTS_linf.md`. Also note: the `+afcanon` models with a phase-using classifier (`Inv-Coh`, `Fuse-AmpCoh`) collapse under a Doppler ramp along axis 0 (35–46 % at 4 bins, `results/results_lin.jsonl`), because a ramp shifts the azimuth spectrum instead of changing its phase.

The first `af` run (`results/AF_RESULTS.md`) applied the phase error, the blur augmentation, PGA and the canonicaliser **after** the amplitude compression log(1+|z|/s). Physically, the phase error acts on the linear complex image before any compression. Because blur mixes pixels and the compression is non-linear, the two orders differ: by 14 % (quad1π) to 29 % (quad8π) of the signal norm (full test set) (`checks/check_11_linear_domain.py`).

`mstar.py --domain linear` keeps the data linear (z/s) and applies the compression inside the network, after `+afcanon` / `+pga` and before everything else (including `+dcanon`). Models without an autofocus component compute the same function in both pipelines: check 11 shows 100 % prediction agreement on clean, phase-rotated and Doppler-shifted chips. So their saved weights are reused, and only the 36 `af` models were retrained. The canonicaliser stays exact (logits change by ~1e-17). Run with `bash experiments/run_af_lin.sh`. Results: `results/AF_RESULTS_lin.md`, `results/results_af_lin.jsonl`, `results/results_lin.jsonl`.

**Corrected results** (100 % data, accuracy %, mean of 3 seeds):

| model | clean | quad1π ax0 | quad8π ax0 | rw1π ax0 | quad8π ax1 |
|---|---|---|---|---|---|
| Real-Amp | 92.1 | 87.7 (old 64.9) | 45.3 (old 33.2) | 44.6 (old 40.1) | 64.1 (old 34.5) |
| Inv-Coh | 84.8 | 84.8 | 48.0 (old 61.9) | 49.1 (old 66.7) | 58.5 (old 69.9) |
| Inv-Coh+dopaug | 87.9 | 88.2 | 50.0 (old 66.4) | 49.9 (old 69.9) | 63.1 (old 72.5) |
| Real-Amp+defaug | 88.7 | 84.0 | 79.2 | 75.1 | 78.6 |
| **Real-Amp+pga** | 87.9 | **87.8** | **88.0** | **86.6** | **86.9** |
| Real-Amp+afcanon | 84.4 | 84.4 | 84.4 | 84.4 | 84.4 (old 72.2 everywhere) |
| Inv-Coh+afcanon | 82.8 | 82.8 | 82.8 | 82.8 | 82.8 |

What changed:
1. **The robustness of phase-aware models was largely an artifact of the wrong order.** With physical blur, Inv-Coh beats Real-Amp by only about 3 points on axis 0 under strong errors. It is *worse* on axis 1 (58.5 vs 64.1) and under mild defocus (84.8 vs 87.7). The old "+22 to +33 points" claim does not hold.
2. **The canonicaliser improved by about 12 points** (72.2 → 84.4; at 20 % data 57.2 → 68.4). Most of the information loss blamed on it came from running it on compressed data. It remains exactly immune to every error, but it is 3.5 points below PGA (6.7 at 20 % data). It still discards the azimuth spectral phase structure, which PGA keeps.
3. **Classical PGA + amplitude CNN is the best practical pipeline:** it stays within about 1 point of its clean accuracy under every tested error. Training with blur augmentation is second (75–79 under strong errors).

## Evaluation correction (v1 → v2)

The first evaluation (v1, kept in `mstar.py:_evaluate`, its table regenerable with `summarize_v1`) drew the Doppler axis once per seed for all chips:
- seed 0 always got one axis, and seeds 1–2 the other;
- that produced a ±23 % std in "Doppler 4 bins" that came from the evaluation, not the models.

`mstar.py reeval` re-evaluated all 36 saved `final.pt` files with `_evaluate_v2`:
- both axes on every chip, reported separately;
- one fixed set of nuisances for every model;
- plus tie and logit-deviation diagnostics.

Clean accuracy is identical between v1 and v2 for every model except G-Norm/H0 (see finding 5).

## Files

| file | what |
|---|---|
| `mstar.py` | `prepare`, `grid [--shard i/n]`, `reeval`, `summarize` (restartable: checkpoint every 250 steps; finished runs skipped) |
| `kaggle_runner.py`, `kaggle_push.sh` | run grid shards as private Kaggle T4 kernels (code goes up as a private dataset) and `fetch` the results back |
| `checks/gnorm_f64.py` | float32 vs float64 phase test of G-Norm/H0 and the Inv-Herm control (3 seeds each); results in [RESULTS.md](../../RESULTS.md) §6, finding 6 |
| `results/results.jsonl` | 108 training runs (grids base, ab and the first af run), v1 metrics + training time |
| `results/results_v2.jsonl` | the 36 base-grid runs, v2 metrics (the ab runs were evaluated with v2 directly) |
| `results/MSTAR_RESULTS.md` | v2 tables |
| `kaggle_out/` | Kaggle kernel logs and the 60 Kaggle-trained weights (git-ignored) |

**Reproduce**
```
kaggle datasets download scream11/mstar-complex-mat -p experiments/mstar/data --unzip
export MSTAR_OUT=experiments/mstar/results
uv run python experiments/mstar/mstar.py prepare
uv run python experiments/mstar/mstar.py grid --shard 0/1         # or: bash experiments/mstar/kaggle_push.sh push
uv run python experiments/mstar/mstar.py summarize
```
