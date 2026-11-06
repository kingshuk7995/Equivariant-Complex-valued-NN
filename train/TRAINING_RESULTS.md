# Training experiments: testing the proposal's design choices on a synthetic PolSAR task

This file follows on from `../PLAUSIBILITY_CHECK.md`. Those numpy checks raised several questions that only training can answer:

1. Does the proposed **Hermitian/coherency projection** beat the paper's **Norm** projection, once both run on the same G-equivariant backbone? This is the missing baseline from §3.3 of the check.
2. Where does the projection matter: in the **LPS selector** or in the **head**?
3. Do the **spatial lags** help?
4. How badly do non-invariant models suffer from **phase-shortcut learning**? This is the E0 idea.
5. Does exact invariance buy **data efficiency**?

Everything ran on the local RTX 5060 laptop GPU, inside the project's uv environment (`uv add torch numpy`). Nothing was committed.

---

## 1. Code (all kept)

| File | What it does |
|---|---|
| `data.py` | Synthetic 3-channel Pauli-vector segmentation benchmark (described below) |
| `models.py` | Complex layers (circular conv, modReLU, Trabelsi BN, magnitude norm), projections (Norm, PolyDec, MLP, Hermitian with circular lags), LPS down/up, 2-level LPS-UNet, the `MODELS` table |
| `train.py` | Trains and evaluates one config and appends one JSON line of metrics |
| `run_experiments.py` | Runs the grid in sequence and can resume (skips finished configs) |
| `summarize.py` | Builds mean ± std markdown tables from the JSONL |
| `results/grid.jsonl` | **The 32 runs reported here** |
| `results/grid_1500steps_partial.jsonl` | One earlier run at 1500 steps; the first grid was killed when the session ended |
| `results/smoke.jsonl` | Smoke-test runs |
| `logs/*.log` | Raw stdout |

To reproduce: `cd train && uv run python run_experiments.py && uv run python summarize.py`. The full grid takes about 1.5 h.

### 1.1 Synthetic benchmark (`data.py`)

Each sample is a 64×64 tile split into toroidal Voronoi regions (6 seeds per tile), with one of 6 classes per region. Each pixel is k = √τ·L_c·w, where:
- τ is K-distributed texture, τ ~ Gamma(3, 1/3);
- w is CN(0, I) speckle.

| class | coherency T | why it is there |
|---|---|---|
| surface | diag(1, .1, .05) | easy |
| dihedral | diag(.1, 1, .05) | easy |
| volume | diag(.5, .5, .5) | hard pair with improper-vol |
| coh-A | powers (.6, .6, .05), ρ₁₂ = 0.9 | hard pair with coh-B: same powers, differ **only in relative inter-channel phase** |
| coh-B | as coh-A, ρ₁₂ = 0.9j | |
| improper-vol | same T as volume, **non-circular** speckle (κ ≈ 0.83) | same second-order Hermitian statistics as volume; differ **only in pseudo-covariance** |

- **Training set:** `train_phase=random` multiplies each tile by e^{jφ} with φ ~ U[0, 2π). `zero` leaves the phase at 0.
- **Test set:** always random phase. `oa_zero` re-tests on phase 0.

### 1.2 Models (`models.py`)

All models are LPS-UNets with 2 LPS levels, c = 16, about 0.25 M real parameters.
- **P-** is the paper-style, *non-equivariant* backbone: conv with bias, then Trabelsi complex BN, then modReLU.
- **G-** is the *G = Z²×U(1)-equivariant* backbone: bias-free conv, then magnitude norm, then modReLU.

| model | backbone | LPS selector projection | head projection |
|---|---|---|---|
| P-Poly | P | PolyDec (order 3) | PolyDec |
| P-Norm | P | Norm | Norm |
| P-MLP | P | MLP | MLP |
| G-Norm | G | Norm | Norm — **the missing baseline** |
| G-Norm/HH | G | Norm | Hermitian — projection only in the head |
| G-Herm | G | Hermitian, lags (0,0), (1,0), (0,1) — **the proposal** | Hermitian |
| G-Herm0 | G | Hermitian, zero lag only — lag ablation | Hermitian, zero lag |

### 1.3 Protocol (`train.py`)

| setting | value |
|---|---|
| optimizer | AdamW (lr 2e-3, wd 1e-4), OneCycle |
| steps / batch | 1000 steps, batch 32 |
| Gumbel τ | 1 → 0.05; hard argmax at eval |
| test set | 512 tiles |
| seeds | 2 |

Metrics:
- OA and macro-F1;
- per-class recall;
- **Cr.S**: labels move with a random 1–9 px circular roll;
- **Ph.S**: labels unchanged under a random e^{jφ} per tile;
- **sel. flips**: % of tiles where *any* LPS index changes under e^{jφ};
- **OA@phase 0**.

---

## 2. Results (mean ± std over 2 seeds)

### A. Realistic setting: random-phase training, n = 2000

| model | OA | F1 | coh-A/B recall | vol / improper-vol recall | Cr.S | Ph.S | sel. flips | train s |
|---|---|---|---|---|---|---|---|---|
| P-Poly | 88.2 ± 12.3 | 88.4 ± 12.0 | 96.8 | 70.2 / 74.5 | 100 | 95.5 | 81.2 | 173 |
| P-Norm | 88.4 ± 1.9 | 88.6 ± 1.5 | 96.0 | 77.3 / 71.0 | 100 | 95.6 | 9.3 | 142 |
| P-MLP | 93.7 ± 0.6 | 93.7 ± 0.6 | 95.8 | 91.2 / 88.6 | 100 | 96.6 | 75.3 | 175 |
| G-Norm | 92.7 ± 0.5 | 92.8 ± 0.6 | 95.6 | 89.4 / 85.8 | 100 | **100** | 0.1 | 109 |
| **G-Norm/HH** | **95.3 ± 0.0** | **95.4 ± 0.0** | 96.6 | **93.8 / 92.7** | 100 | **100** | 0.1 | 129 |
| G-Herm | 91.6 ± 5.6 | 91.7 ± 5.3 | 96.5 | 82.0 / 83.1 | 100 | **100** | 0.1 | 121 |
| G-Herm0 | 94.7 ± 0.3 | 94.8 ± 0.3 | 96.3 | 92.7 / 91.4 | 100 | **100** | 0.1 | 114 |

Per seed:
- G-Herm: 95.5 and 87.6. The seed-1 run stalled at loss 0.30, with volume/improper recall 70/73.
- P-Poly: 96.9 and 79.5.

### B. Data efficiency: random-phase training, n = 200

| model | OA | coh-A/B | vol / improper-vol | Ph.S | sel. flips |
|---|---|---|---|---|---|
| P-Poly | 80.2 ± 0.4 | 94.5 | 63.3 / 43.5 | 91.3 | 83.0 |
| P-Norm | 89.7 ± 4.4 | 94.5 | 85.8 / 76.8 | 95.8 | 13.4 |
| G-Norm | 90.0 ± 4.2 | 94.5 | 86.5 / 77.4 | 100 | 0.1 |
| G-Herm | 92.0 ± 3.3 | 96.1 | 86.9 / 82.1 | 100 | 0.0 |

### C. Phase shortcut: **zero-phase** training, random-phase test, n = 2000

| model | OA (random-φ test) | OA @ phase 0 | vol / improper-vol | Ph.S | sel. flips |
|---|---|---|---|---|---|
| P-Poly | 83.7 ± 4.0 | 95.6 | 97.1 / **28.0** | 90.3 | 79.6 |
| P-Norm | 83.3 ± 0.0 | 95.5 | 97.0 / **25.1** | 90.5 | 30.9 |
| P-MLP | 86.5 ± 0.1 | 98.3 | 98.8 / **30.8** | 91.6 | 65.8 |
| G-Norm | 93.0 ± 0.5 | 93.0 | 90.3 / 86.5 | 100 | 0.1 |
| G-Herm | 91.5 ± 5.7 | 91.5 | 81.8 / 83.0 | 100 | 0.0 |

---

## 3. What the results say

### 3.1 Relative inter-channel phase is *not* a differentiator: every model separates coh-A from coh-B

coh-A/B recall is 94–97 % for **all** models, including Norm. This matches the check's §3.3: Norm acts on *complex conv outputs*, so |a·k₁ + b·k₂|² already contains Re/Im(k₁k₂*). The proposal's main argument ("Norm discards relative phase") does not hold up empirically either.

### 3.2 The equivariant backbone does most of the work

On identical data, G-Norm beats P-Norm by +4.3 OA in setting A. It is also phase-consistent up to float32 near-ties (Ph.S 99.97–99.99 % vs 95.6 %; tables round to 100) and about 25 % faster.

**Most of what the proposal credits to the Hermitian projection is available from Norm on a G-backbone.** That is the baseline the proposal must include.

### 3.3 The Hermitian projection helps in the *head*, not in the selector

- **G-Norm/HH** (Norm selector + Hermitian head) is the best and most stable model: 95.3 ± 0.0.
- **G-Herm** (Hermitian in both) is *less* stable: one of two seeds stalled.
- So the gain comes from the richer per-pixel classifier features. Making the downsampling choice "coherency-aware" adds optimisation difficulty and no measured accuracy.

This supports the check's recommendation to ablate selector and head separately.

### 3.4 Spatial lags don't help here

G-Herm0 (zero lag) ≥ G-Herm (with lags) in mean and variance. Cross-channel zero-lag Gram terms are enough to separate improper from proper volume:
- improper speckle with a shared orientation across channels makes k₁k₂* concentrate on the real line;
- that remains visible after a global phase.

The lag/pulse-pair interpretation is therefore not backed by this benchmark. A task that needs Doppler-like *spatial* phase gradients would be required to justify it.

### 3.5 Phase-shortcut learning is real and large, and E0 should measure it like this

Trained at phase 0, non-invariant models reach 95–98 % on phase-0 test data. On randomly rotated tiles they **lose improper-volume almost entirely** (recall 25–31 %): they learned "orientation of the speckle in the complex plane" as an absolute-phase cue.

The G-models are immune by construction. Their zero-phase and random-phase results agree to within float noise, which also sanity-checks the implementation.

**This is the cleanest experiment for the proposal's motivation**, and it costs minutes, not A100-days.

### 3.6 Selector flips ≠ prediction changes

| model | sel. flips | Ph.S |
|---|---|---|
| P-Poly | 80 % | 95.5 % |
| P-Norm | 9–31 % (bias + BN break invariance, as §3.4 of the check predicted) | — |
| G-models | 0.0–0.2 % (float32 near-ties, as check 03 predicted) | 99.97–99.99 % (rounds to 100) |

E0 should report both numbers. Flips alone overstate the practical damage.

### 3.7 Data efficiency: a modest, noisy gain

At n = 200, the invariant models lead P-Poly by about 10 OA. However:
- P-Norm ≈ G-Norm;
- G-Herm leads G-Norm by only +2 OA, with ±3–4 std.

With 2 seeds this is suggestive, not significant.

---

## 4. Ideas this suggests for the proposal

1. **Reframe the contribution** around the equivariant backbone plus phase-shortcut robustness (setting C), not around "Norm loses relative phase".
2. **Use Norm in the LPS selector and the Gram/Hermitian features in the head.** This was the best and most stable model here, and it is cheaper.
3. **Make lags optional.** Keep them only if a real-data ablation shows a gain over zero-lag.
4. **Use setting C as E0:** train at a fixed phase, test at random phase. Report per-class recall for the class that differs only in pseudo-covariance, plus selector flips vs Ph.S.
5. **Add the global |mean (Ay)²| branch** (check 04) as a next ablation. Per-location Gram features detect improperness here only because channels share the orientation. With independent orientations per channel they would not.

## 5. Limitations

- Synthetic data; 2 seeds; 1000 steps per run. The G-Herm seed-1 stall may disappear with longer training.
- One model size (c = 16) and no hyper-parameter tuning per model.
- Not yet run on real PolSF / SF-ALOS2 data. That needs a download, which I haven't done without your OK.
