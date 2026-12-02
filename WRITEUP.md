# Exact Symmetry, Canonicalization, and Empirical Limits of Complex-Valued Neural Networks for Coherent SAR

## Abstract

Coherent synthetic aperture radar (SAR) images carry physical nuisances that standard complex-valued convolutional neural networks (CVNNs) do not handle by construction:
- spatial shifts;
- arbitrary global phase rotations;
- residual linear Doppler phase ramps;
- higher-order azimuth phase errors caused by uncompensated platform motion.

We build on learnable polyphase sampling (LPS) for shift-equivariant CVNNs (Gabot et al., 2026). This project studies, theoretically and empirically, exact invariance to each level of this hierarchy: global phase ($U(1)$), spatial shifts ($\mathbb{Z}^2$), linear frequency modulations (the Heisenberg group), and arbitrary 1D frequency-domain phase errors ($U(1)^N$).

We prove, and verify to machine precision:
1. A shift- and phase-invariant polyphase selector extends complex LPS to exact $G = \mathbb{Z}^2 \times U(1)$ equivariance. We also identify every architectural component of standard CVNNs that breaks $U(1)$.
2. Hermitian Gram products $z_i\overline{z_j}$ generate all polynomial $U(1)$-invariants, and the polarization identity links them to magnitude projections.
3. No non-trivial linear spatial layer commutes with both shifts and modulations (a Heisenberg no-go theorem). A lag-1 autocorrelation canonicalizer nevertheless achieves exact modulation invariance.
4. An azimuth phase-gradient canonicalizer removes arbitrary 1D frequency-domain phase errors up to a global phase, *provided the error acts circularly on exactly the window it sees*.

The current results rest on 178 training runs on real SAR data: 72 for MSTAR, 36 for MSTAR autofocus, 30 for S1SLC\_CVDL and 40 for PolSF. The S1SLC and PolSF runs were repeated independently in a single Kaggle notebook (70 more runs), which reproduces them. Another 48 autofocus runs were superseded by the corrections in Section 6.4. The four settings, reporting both where exact invariance helps and where it does not:
- single-channel target recognition (MSTAR, 17 deg/15 deg, all serial numbers);
- MSTAR under platform-motion phase errors (MSTAR-AF), with defocus applied to the linear signal of the whole chip;
- dual-polarization land cover in three cities (S1SLC\_CVDL);
- quad-polarization land cover (PolSF, AIRSAR San Francisco).

The main findings:

- **Fully complex LPS networks fail on real single-look speckled SAR.** They reach 29.9-68.6 % on MSTAR. One of them also suffers $10^7\times$ float32 rounding amplification despite exact theoretical invariance.
- **An invariant-first architecture fixes both problems.** It has three stages: a learned complex filter bank, then exact Hermitian/coherency invariants, then a real LPS CNN. It achieves exact $U(1)$ consistency.
  - It roughly matches the common `[Re, Im]` input: within about 1 point with 100 % of MSTAR, but not with 20 % (Inv-Herm 69.7 vs Re/Im 72.1).
  - It needs Doppler augmentation or canonicalization to clearly beat it (87.9 vs 84.5 % on MSTAR).
- **Amplitude alone is best on clean single-channel (MSTAR) and co-/cross-pol (S1SLC\_CVDL, HH+HV) data.** For HH+HV, this follows from reflection symmetry: $\langle S_{HH}\overline{S_{HV}} \rangle \approx 0$.
- **The full polarimetric phase helps on quad-pol data.** On AIRSAR San Francisco, adding the phase-invariant Hermitian (covariance) features to the channel powers raises overall accuracy from 91.1 to 94.0 % with 100 training patches per class, and from 94.2 to 96.3 % with 1,000.
  - The gain is positive on every one of the 5 split/initialization seeds, for both label budgets, in both runs (repository and Kaggle reproduction).
  - Coherence *magnitudes* alone add little, so the gain comes from the phase.
  - This is one scene, so it is evidence consistent with polarimetric theory rather than a general result.
- **Under realistic motion defocus, classical autofocus is the practical answer.** The defocus is applied to the linear signal of the whole chip before the network's window is cut out.
  - A phase-gradient-autofocus (PGA) front-end keeps an amplitude network within 2 points of its clean accuracy (86.2-88.5 % vs 88.0 %) under every tested error.
  - The autofocus canonicalizer is no longer mathematically exact in this setting, but its accuracy stays flat (84.4-86.1 %). It is 0.1-3.5 points below PGA with all the training data, and 4.7-7.3 points below with 20 %.
  - Without autofocus, phase-aware networks are only modestly more robust than amplitude networks: `Inv-Coh` is -5.7 to +5.6 points from `Real-Amp` with all the data, and -4.0 to +11.6 with 20 %.
  - The canonicalizer has a cost elsewhere: with a phase-using classifier behind it, a 4-bin Doppler ramp along axis 0 drops accuracy to 35-46 %.
- **Two earlier versions of the defocus test were flawed, and we report both corrections (Section 6.4).** The first applied the blur after the amplitude compression, which produced spurious +22 to +33-point advantages for phase models. The second applied it circularly on the network's own window, which made the canonicalizer flat by construction.

---

## 1. Motivation and Research Context

### 1.1 Physical Nuisances in Coherent SAR
Every complex SAR pixel $z[n, m] = |z[n, m]| e^{j\theta[n, m]}$ carries both backscatter amplitude and coherent phase. Coherent SAR measurements undergo a hierarchy of transformations that depend on acquisition geometry, sensor motion and processing, not on the scene class:

1. **Spatial shifts ($\mathbb{Z}^2$).** Strided convolutions and pooling break shift equivariance. Learnable polyphase sampling (LPS; Rojas-Gomez et al., 2022; Gabot et al., 2026) restores exact circular-shift equivariance by scoring the four polyphase sub-grids with a shift-invariant selector.
2. **Global phase rotations ($U(1)$).** The absolute phase of a coherent SAR image depends on the sensor-to-target slant range modulo the radar wavelength (a few centimetres).
   - Standard polarimetric models are strictly invariant to $z \mapsto e^{j\phi}z$: the circular complex Gaussian scattering model $k \sim \mathcal{CN}(0, T)$, and the Pauli, H-$\alpha$, Cameron and Krogager decompositions (Lee & Pottier, 2009).
   - The information lies in *relative* phases: between channels, between neighbouring pixels, or between acquisitions.
3. **Residual Doppler (linear phase ramps, i.e. modulations).** A constant residual Doppler-centroid offset multiplies the image by $e^{j(an + bm)}$. Unlike a global phase, a modulation does not commute with spatial shifts.
4. **Platform-motion phase errors (azimuth defocus).** Uncompensated trajectory errors on airborne or UAV SAR multiply every azimuth spatial frequency $k$ by an arbitrary phase error $e^{j\phi(k)}$, shared across range lines. Unlike a global phase or a linear Doppler ramp, a higher-order $\phi(k)$ smears the amplitude image $|z|$ itself, so it degrades even amplitude-only classifiers.

### 1.2 Relation to Prior Work
- **Shift-equivariant CVNNs.** Gabot et al. (2026) extended LPS to complex-valued networks with four complex-to-real selector projections (`Norm`, `PolyDec`, `MLP`, `MSoftmax`) and achieved 100 % circular-shift consistency on polarimetric SAR benchmarks. Their architecture does not enforce $U(1)$ global-phase equivariance.
- **Phase-equivariant complex learning.** Earlier constructions for complex scaling or phase symmetry include:
  - SurReal (Chakraborty et al., 2022);
  - co-domain symmetry (Singhal et al., 2022);
  - relative-phase-equivariant neural receivers for physical-layer communications (Gansekoele et al., 2025).
- **When CVNNs help.** A recent systematic benchmark (arXiv:2605.27673, 2026) shows that complex-valued inputs alone do not guarantee that CVNNs beat real-valued baselines. Gains depend on task geometry, symmetry alignment and fair optimization. Our results are consistent with this.
- **Canonicalization and frames.**
  - Equivariant canonicalization (Kaba et al., 2023) provides the formal lens for our discrete Doppler frames.
  - The impossibility of continuous crisp canonicalization, and the weighted/soft frames that work around it (Dym et al., 2024), explain the over-quotienting of the autofocus canonicalizer.
- **Doppler-invariant networks.** Bagchi & Hutchenson (2025) obtain frequency-bin Doppler invariance with complex layers and adaptive polyphase sampling applied in the frequency domain. This trades away spatial shift equivariance, a direct consequence of the Heisenberg obstruction formalized below.

---

## 2. Theoretical Framework

### 2.1 Exact $\mathbb{Z}^2 \times U(1)$ Equivariance for Complex LPS
Spatial shifts $(T_s z)[n] = z[n + s]$ and global phase rotations $(R_\phi z)[n] = e^{j\phi}z[n]$ commute. Together they form the direct product group $G = \mathbb{Z}^2 \times U(1)$.

**Proposition 1 (Phase-equivariant polyphase sampling).** *If the polyphase selector score $f(\mathrm{Poly}_k z)$ is shift-invariant and $U(1)$-invariant, then polyphase downsampling ($\mathrm{PD}$) and the down/up-sampling pair ($\mathrm{PU}\circ\mathrm{PD}$) are exactly equivariant to $G = \mathbb{Z}^2 \times U(1)$.*

*Proof.*
- $\mathrm{Poly}_k$ is $\mathbb{C}$-linear, so $\mathrm{Poly}_k(e^{j\phi} z) = e^{j\phi}\mathrm{Poly}_k(z)$.
- A phase-invariant selector produces identical logits for $z$ and $e^{j\phi}z$, and therefore selects the same index $k^*$. This also holds sample by sample during training, because the Gumbel noise is independent of $z$.
- Hence $\mathrm{PD}(e^{j\phi}z) = e^{j\phi}\mathrm{PD}(z)$, and likewise for $\mathrm{PU}\circ\mathrm{PD}$.
- Shift equivariance follows directly from LPS. $\square$

**Implementation requirements.** Every layer of a $G$-equivariant CVNN must commute with both factors:
- **Bias-free complex convolutions, including inside the selector.** A fixed bias breaks $U(1)$, because $e^{j\phi}(Wz) + b \neq e^{j\phi}(Wz + b)$.
- **Magnitude normalization** (channel-wise RMS of $|z|$ with a real gain) instead of complex batch normalization. Complex BN whitens $[\mathrm{Re}, \mathrm{Im}]$ with a $2\times 2$ covariance and adds a complex shift, which breaks $U(1)$.
- **Real input scaling** (e.g. $\log(1 + |z|/s)\,e^{j\angle z}$), never complex mean subtraction.
- **Circular padding** for all spatial convolutions, and for the spatial lags inside polyphase components. Zero padding breaks $\mathbb{Z}^2$ equivariance.
- **A phase-invariant readout head:** magnitudes or Hermitian/coherency features, followed by real layers.
- **Equivariant activations and filters.** $\mathrm{modReLU}$, real low-pass filters and magnitude-based max-pooling already commute with $G$.

### 2.2 Invariant Theory and the Polarization Identity
**Proposition 2 (Generators of $U(1)$-invariants).** *The Hermitian products $z_i\overline{z_j}$ generate all polynomial $U(1)$-invariants of $z \in \mathbb{C}^n$. The Gram map $z \mapsto zz^H$ separates $U(1)$ orbits and is proper ($\|zz^H\|_F = \|z\|^2$).*

*Proof sketch.*
- Under $z \mapsto e^{j\phi}z$, a monomial $z^\alpha \bar{z}^\beta$ scales by $e^{j\phi(|\alpha|-|\beta|)}$.
- Reynolds averaging over $U(1)$ therefore keeps exactly the terms with $|\alpha| = |\beta|$, each of which factors into products $z_i\overline{z_j}$.
- Moreover, $zz^H = ww^H \iff w = e^{j\phi}z$.
- So the Gram map embeds $\mathbb{C}^n / U(1)$ homeomorphically into the Hermitian matrices, which justifies per-location Hermitian features as complete phase-invariant descriptors. $\square$

**Norm and Hermitian families are equivalent, via the polarization identity.** For any $a, b \in \mathbb{C}$,
$$a\bar{b} = \frac{1}{4}\sum_{k=0}^{3} j^k \, |a + j^k b|^2.$$
So any Hermitian feature $(Ay)[n]\overline{(By)[n+\delta]}$ is a signed linear combination of four squared magnitudes of complex convolutions. Two consequences follow:
1. **`Norm` is not phase-blind** when applied after complex convolutions: $|\sum w_i z_i|$ already depends on the relative phases between channels and between pixels.
2. **At matched kernels, `Norm^2 + linear` and `Hermitian` span the same function class.** Empirical differences come from parameterization and optimization, not from expressivity.

**Signal-processing interpretation:**
- *Zero lag, quad-pol (Pauli basis):* $zz^H$ is the single-look coherency matrix $T = kk^H$. Averaged over looks, it is the covariance/coherency matrix that polarimetric SAR processing is built on. This is the object tested in Section 8.
- *Zero lag, dual-pol:* for a Jones vector $(E_x, E_y)$, the Hermitian products are the four **Stokes parameters**: $S_0 = |E_x|^2 + |E_y|^2$, $S_1 = |E_x|^2 - |E_y|^2$, $S_2 = 2\mathrm{Re}(E_x\overline{E_y})$ and $S_3 = 2\mathrm{Im}(E_x\overline{E_y})$. Quotienting out the global phase on unit vectors is the Hopf map $S^3 \to S^2$.
- *Lag 1:* the pooled $\hat{R}(1) = \sum z[n]\overline{z[n+1]}$ is the pulse-pair frequency estimator, $\hat{\omega} = -\arg \hat{R}(1)$. Inside a stride-2 polyphase component, lag 1 corresponds to lag 2 on the full grid, so it aliases for $|\omega| > \pi/2$.
- *Circularity:* the circularity coefficient $\kappa = |\mathbb{E}[z^2]| / \mathbb{E}[|z|^2] \in [0, 1]$ is $U(1)$-invariant.
  - On perfectly circular tiles its finite-sample noise floor is $\approx \sqrt{\pi / (2 N_{\text{eff}})}$.
  - Pooled local Hermitian features are nearly blind to global non-circularity. A global phase-invariant branch $|\mathrm{mean}_n (Ay)[n]^2|$ restores it.

### 2.3 Heisenberg No-Go Theorem and Doppler Canonicalization
On a circular axis of length $N$, a shift $T_s$ and a frequency modulation $(M_k z)[n] = e^{2\pi j k n / N} z[n]$ satisfy the Weyl-Heisenberg commutation relation
$$T_s M_k = e^{2\pi j k s / N} M_k T_s,$$
and together they generate a discrete Heisenberg group with centre $U(1)$.

**Proposition 3 (No-go for joint shift- and modulation-equivariant linear layers).** *Any linear map on $\mathbb{C}^N$ that commutes with all shifts and all modulations is a scalar multiple of the identity. With $C$ channels, it is restricted to $1\times 1$ channel mixing, $I_N \otimes A$.*

*Proof.* Shift equivariance forces the spatial operator to be circulant, hence diagonal in the DFT basis. A modulation permutes the DFT coefficients cyclically, which forces all diagonal entries to be equal. $\square$

Because no spatial CNN can be modulation-equivariant, residual Doppler has to be removed by canonicalizing the input.

**Proposition 4 (Lag-1 Doppler canonicalization).** *For each image axis $a$, let $\hat{R}_a(z) = \sum_c \sum_n z_c[n]\overline{z_c[n+e_a]}$.*
- *A linear phase ramp $e^{j(\omega_0 n_0 + \omega_1 n_1)}$ multiplies $\hat{R}_a$ by $e^{-j\omega_a}$ (up to sign convention); the ramp along the orthogonal axis cancels inside the product.*
- *Demodulating $z$ by the estimated angles therefore removes the ramp.*
- *Under a spatial shift, the canonicalized image differs only by a shift times a global phase, which a $G$-equivariant network absorbs.*

Three variants trade off exactness:
- **Quantised canonicalization** rounds the estimated frequency to the nearest DFT bin. It keeps exact circular-shift equivariance, but leaves an off-grid residual of at most $\pi/N$.
- **Unquantised canonicalization (`+dcanon`)** demodulates by the exact continuous angles $\arg \hat{R}_a$. It removes *any* linear ramp exactly, integer or fractional, but breaks strict circular periodicity under circular rolls.
- **Soft (weighted) frames** (following Dym et al., 2024) average predictions over neighbouring frequency bins. This smooths the discontinuities at rounding ties, at the cost of 2-5 forward passes.

### 2.4 Autofocus Canonicalization for Arbitrary Azimuth Phase Errors
Uncompensated platform motion multiplies the 1D azimuth spectrum $Z(k) = \mathrm{FFT}_{\text{az}}(z)$ by an arbitrary phase error $e^{j\phi(k)}$, shared across all range lines and channels. Define the range-summed spectral lag-1 autocorrelation and its integrated angle:
$$r(k) = \sum_{c,\text{range}} Z_c(k+1)\overline{Z_c(k)}, \qquad \hat{\phi}(k) = \sum_{m < k} \arg r(m).$$
Multiplying $Z'(k) = Z(k)e^{-j\hat{\phi}(k)}$ gives the **autofocus canonicalizer (`AutofocusCanon`)**.
- **Exactness.** $P_\phi$ multiplies $r(k)$ by $e^{j(\phi(k+1)-\phi(k))}$, so $\mathrm{canon}(P_\phi z) = e^{j\phi(0)}\mathrm{canon}(z)$ for *arbitrary* $\phi(k)$: linear, quadratic, sinusoidal or random-walk. Any phase-invariant stem then removes the remaining global phase $e^{j\phi(0)}$.
- **Over-quotienting.** `AutofocusCanon` maps every defocused version of a scene to a single canonical phase state that is **not** necessarily the focused image. It also discards azimuth position and any class-discriminative azimuth spectral phase.
- **Order of operations.** The phase error, and therefore its canonicalization, acts on the *linear* complex signal. Amplitude compression such as $\log(1+|z|/s)$ does not commute with the azimuth FFT, so the canonicalizer, and any autofocus, must run before the compression (Section 6.1).
- **Exactness needs a circular error on the observed window.** The argument assumes that the phase error multiplies the DFT of exactly the window the network sees. A real defocus acts on the whole scene, and the chip is cut out afterwards: energy leaks into and out of the window, and the cancellation is no longer exact. On real MSTAR chips, the canonical image of a chip blurred over the full 128 x 128 area and then cropped differs from the clean canonical image by 11 % (quadratic pi) to 77 % (random walk pi) of its norm, whereas a circular blur on the crop gives $\sim 10^{-14}$ (project notebook, Section 5.1).
- **Doppler.** A linear phase ramp shifts the azimuth spectrum rather than changing its phase, so the canonicalizer does not remove it (Section 6.3).

---

## 3. Machine-Precision Numerical Verification

All theoretical claims were verified numerically in `checks/check_01` through `checks/check_11`. The checks run in float64, except those that test float32 effects.

| Check | Property verified | Key numerical result |
| :--- | :--- | :--- |
| `check_01` | Monomial rotation, Reynolds averaging, Gram separation, polarization identity | Monomial error $1.9\times 10^{-15}$; Reynolds $5.3\times 10^{-16}$; polarization identity $8\times 10^{-15}$ to $3\times 10^{-14}$ |
| `check_02` | Symmetry audit of complex LPS (288 random rotations) | Selection flips under rotation: `PolyDec` **65 %**, `MLP` **60 %**, `MSoftmax` **79 %**, conv bias **10-12 %**, complex BN **45 %**. Bias-free `Norm`/`Hermitian` + MagNorm + circular lags: **0 % flips**, error $2.3\text{-}3.0\times 10^{-16}$. Zero-padded lags break shift equivariance (error **1.45**) |
| `check_03` | Float32 rounding and near-ties | A float32 rotation causes $1.8\times 10^{-7}$ to $5.6\times 10^{-5}$ relative logit drift; smooth inputs have polyphase score gaps down to $10^{-6}$ |
| `check_04` | Circularity noise floor and global branch | Empirical $\hat{\kappa}$ matches $\sqrt{\pi/(2 N_{\text{eff}})}$ at $1\times, 2\times, 4\times$ oversampling. Local Hermitian features differ by only 2.4 % for $\kappa=1.00$ vs $0.13$, while $|\mathrm{mean}(Ay)^2|$ separates them (0.597 vs 0.082) |
| `check_05` | Pulse-pair estimator and Stokes/Hopf identities | The pulse-pair estimator is phase-invariant and aliases above $\pi/2$ on polyphase sub-grids; Stokes/Hopf identities exact to $2.2\text{-}3.3\times 10^{-16}$ |
| `check_07-08` | Heisenberg no-go and two-axis Doppler canonicalization | Dimension of the commuting linear space: 1 ($C=1$) and 4 ($C=2$). Canonicalized toy LPS: modulation error $1.1\times 10^{-15}$ with 0/20 flips (vs error 0.69 and 14/20 flips without). Coherence gate invariant to $4.4\times 10^{-16}$. A quadratic chirp drift (2 bins) still changes the output by 8 % |
| `check_09` | Soft (weighted) Doppler frame | Exact modulation invariance ($1.3\times 10^{-15}$) and shift equivariance ($1.6\times 10^{-15}$). The output jump at a tie crossing drops from **0.143** (hard) to **0.0013** (soft), at 2-5 forward passes; no improvement under additive noise |
| `check_10` | `AutofocusCanon` exactness; entropy vs PGA | Arbitrary per-frequency phase error plus global phase: canonicalized-image error $6.9\times 10^{-15}$ to $1.3\times 10^{-14}$; full-model logit change $\le 1.6\times 10^{-16}$. Entropy of $|z|^2$ under synthetic $8\pi$ defocus: clean **3.185**, defocused **6.340**, PGA **4.224**, canonicalized **4.779**. A single range line keeps only the azimuth power spectrum (relative difference $1.9\times 10^{-15}$) |
| `check_11` | Linear-domain MSTAR pipeline (full 15 deg test set, all 39 saved full-data weights; log in `experiments/logs/check_11.log`) | Compressing inside the network instead of in the data gives **100 %** identical predictions on clean, phase-rotated and Doppler-shifted (both axes) chips for 37 of 39 weights; the two exceptions are `G-Norm/H0` seeds (93.6-99.5 %), whose float32 ill-conditioning is documented in Section 5.3. Blurring before vs after compression differs by **14 %** (`quad1pi`) to **29 %** (`quad8pi`) of the signal norm. `Inv-Coh+afcanon` in float64: logit change $\le 1.4\times 10^{-17}$ for a circular error on its window, but $\sim 10^{-5}$ (logit scale $8\times 10^{-2}$) when the error is applied to the full chip and cropped after. Trained `Real-Amp+afcanon`, `quad8pi`: predictions unchanged for **100 %** of chips with the blur on the crop, **96.0 %** with the blur on the full chip |

---

## 4. Synthetic Polarimetric SAR Experiments

### 4.1 Setup
- **Data.** $64\times 64$ tiles of 3-channel Pauli vectors, generated from K-distributed texture $\tau \sim \mathrm{Gamma}(3, 1/3)$ and complex speckle.
- **Classes (6):** surface, dihedral, volume, **improper volume**, **coherent A** and **coherent B**.
  - Improper volume has the same coherency matrix as volume and differs only in non-circularity ($\kappa \approx 0.83$).
  - Coherent A and B have identical channel powers and differ only in the relative inter-channel phase ($0.9$ vs $0.9j$).
- **Models.** Two-level LPS U-Nets (about 0.25 M parameters; 2 seeds; 1,000 steps). They compare a standard backbone (`P`: conv bias + complex BN) with an equivariant backbone (`G`: bias-free + MagNorm).

### 4.2 Results

**Random-phase training (2,000 tiles, random test phase):**

| Model | Backbone | Selector / Head | OA (%) | Coherent A/B Recall | Vol. / Improper Recall | Phase Cons. (%) | Selection Flips (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P-Poly` | P | PolyDec / PolyDec | 88.2 +/- 12.3 | 96.8 | 70.2 / 74.5 | 95.5 | 81.2 |
| `P-Norm` | P | Norm / Norm | 88.4 +/- 1.9 | 96.0 | 77.3 / 71.0 | 95.6 | 9.3 |
| `P-MLP` | P | MLP / MLP | 93.7 +/- 0.6 | 95.8 | 91.2 / 88.6 | 96.6 | 75.3 |
| `G-Norm` | G | Norm / Norm | 92.7 +/- 0.5 | 95.6 | 89.4 / 85.8 | $\ge 99.97$ | 0.1 |
| **`G-Norm/HH`** | **G** | **Norm / Hermitian** | **95.3 +/- 0.0** | **96.6** | **93.8 / 92.7** | **$\ge 99.97$** | **0.1** |
| `G-Herm` | G | Herm (lags) / Herm | 91.6 +/- 5.6 | 96.5 | 82.0 / 83.1 | $\ge 99.97$ | 0.1 |
| `G-Herm0` | G | Herm (lag 0) / Herm | 94.7 +/- 0.3 | 96.3 | 92.7 / 91.4 | $\ge 99.97$ | 0.1 |

**Phase-shortcut stress test (trained at fixed $\phi = 0$, tested at random $\phi$):**

| Model | OA, random $\phi$ (%) | OA, $\phi = 0$ (%) | Improper-volume recall, random $\phi$ (%) |
| :--- | :---: | :---: | :---: |
| `P-Poly` | 83.7 +/- 4.0 | 95.6 | **28.0** |
| `P-Norm` | 83.3 +/- 0.0 | 95.5 | **25.1** |
| `P-MLP` | 86.5 +/- 0.1 | 98.3 | **30.8** |
| **`G-Norm`** | **93.0 +/- 0.5** | **93.0** | **86.5** |
| `G-Herm` | 91.5 +/- 5.7 | 91.5 | 83.0 |

**Key findings:**
1. **The equivariant backbone accounts for most of the gain.** `G-Norm` beats `P-Norm` by 4.3 points and trains about 23 % faster (109 s vs 142 s). Under the phase-shortcut test it avoids the collapse on improper volume: 86.5 % recall vs 25-31 % for the `P` models.
2. **`Norm` is not phase-blind.** Every model separates coherent A from B at 95-97 %, as the polarization-identity analysis predicts.
3. **Hermitian features belong in the readout head, not the selector.** `G-Norm/HH` is the strongest and most stable model (95.3 +/- 0.0 %). Putting Hermitian projections inside the Gumbel selector made training unstable on one seed (95.5 vs 87.6).

These synthetic results come from a 2-seed, 1,000-step pilot.

---

## 5. Real SAR Experiments I: MSTAR Target Recognition (72 Runs)

### 5.1 Setup
- **Data.** MSTAR single-look complex X-band chips of 10 military vehicles, with the SOC angles: training at 17 deg depression angle (3,671 chips), test at 15 deg (3,203 chips).
  - The split uses **all serial numbers** of BMP2 and T72 (BMP2 698 / 587 chips, T72 691 / 582). The usual 10-class SOC benchmark keeps one serial of each (BMP2 SN 9563, T72 SN 132), giving 2,747 / 2,425 chips. Our accuracies are therefore not directly comparable with SOC numbers in the literature.
  - There is no separate validation set: all model choices were made on the 15 deg test set.
  - Chips are centre-cropped to 96 px with the phase-equivariant compression $\log(1 + |z|/s)\,e^{j\angle z}$.
- **Training.** All runs use 3 seeds, 3,000 steps, batch 64, AdamW + OneCycle, and strict float32 evaluation, with 100 % and 20 % of the training chips.

We compare:
- **Fully complex LPS classifiers:** `P-Norm` (standard backbone) and `G-Norm/H0` ($G$-equivariant backbone).
- **Invariant-first real-LPS classifiers (`InvClassifier`).** A learned $5\times 5$ complex filter bank maps $z$ to exact zero-lag Hermitian features (`Inv-Herm`), or to normalized coherency + log-power features (`Inv-Coh`). A real CNN with real LPS downsampling follows.
- **Baselines and extensions:**
  - `Real-Amp` ($|z|$) and `Real-ReIm` ($[\mathrm{Re}\, z, \mathrm{Im}\, z]$);
  - `Fuse-AmpCoh` / `Fuse-AmpHerm` ($[|z|, \text{inv}(z)]$);
  - `+phaug`: random global phase;
  - `+dopaug`: random continuous ramps of +/-4 bins, plus a global phase;
  - `+dcanon`: the unquantised lag-1 Doppler canonicalizer.

### 5.2 Results (mean +/- std over 3 seeds)

Column notes:
- Consistency = share of test chips whose predicted class does not change under the nuisance.
- Crop +/-8 = a non-circular shift of the crop window.
- Doppler 4 = a ramp of 4 frequency bins along image axis 0.

| Model | Acc 100 % | Acc 20 % | Phase Cons. (100 % / 20 %) | Crop +/-8 Cons. (100 %) | Circ. Cons. (100 %) | Doppler 4 Acc ax0 (100 % / 20 %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Real-Amp`** | **92.1 +/- 0.9** | **82.1 +/- 2.2** | **100 / 100** | **96.3** | **100** | **92.1 / 82.1** |
| `Real-ReIm` | 84.5 +/- 0.5 | 72.1 +/- 1.0 | 96.3 / 89.3 | 95.4 | 100 | 47.4 / 38.7 |
| `Real-ReIm+phaug` | 84.6 +/- 0.6 | 75.0 +/- 1.0 | 96.8 / 96.1 | 95.1 | 100 | 48.5 / 41.9 |
| `Real-ReIm+dopaug` | 87.3 +/- 0.5 | 79.5 +/- 0.2 | 97.5 / 96.1 | 95.4 | 100 | 85.0 / 77.5 |
| `Inv-Herm` | 85.0 +/- 0.5 | 69.7 +/- 2.1 | **100 / 100** | 95.1 | 100 | 48.5 / 38.3 |
| `Inv-Coh` | 84.8 +/- 0.8 | 73.8 +/- 2.4 | **100 / 100** | 95.0 | 100 | 58.0 / 42.8 |
| **`Inv-Coh+dopaug`** | **87.9 +/- 0.4** | **78.4 +/- 2.8** | **100 / 100** | 95.4 | **100** | 86.3 / 76.6 |
| `Inv-Coh+dcanon` | 86.1 +/- 1.3 | 74.1 +/- 2.5 | **100 / 100** | 95.4 | 97.0 | **86.1 / 74.1** (= clean) |
| `Fuse-AmpCoh` | 85.5 +/- 0.7 | 73.3 +/- 2.1 | **100 / 100** | 95.1 | 100 | 57.4 / 46.9 |
| `Fuse-AmpHerm` | 84.5 +/- 0.2 | 71.0 +/- 3.0 | **100 / 100** | 94.9 | 100 | 49.9 / 38.5 |
| `Fuse-AmpCoh+dcanon` | 87.1 +/- 0.7 | 74.3 +/- 2.5 | **100 / 100** | 95.5 | 97.1 | **87.1 / 74.3** (= clean) |
| `P-Norm` (fully complex) | 68.6 +/- 1.2 | -- | 93.2 / -- | 92.5 | 100 | 28.0 / -- |
| `G-Norm/H0` (fully complex) | 29.9 +/- 3.7 | -- | 97.6 (100 in fp64) | 89.6 | 97.5 | 27.4 / -- |

### 5.3 Key Findings on Clean MSTAR
1. **Fully complex LPS networks fail on real speckled single-look data.** `P-Norm` reaches 68.6 %, and `G-Norm/H0` collapses to 29.9 %.
   - Our explanation: random per-pixel speckle phase makes stacked complex convolutions sum random phasors before any intensity-like feature can form.
   - Computing exact invariants first (`Inv-Herm` / `Inv-Coh`) restores normal learning.
2. **Exact theoretical invariance still needs numerical conditioning.**
   - In float32, `G-Norm/H0` loses phase consistency (93.6 %, 100 % and 99.3 % across seeds), with relative logit changes up to **98 %**. The same weights score 30.5 % vs 26.0 % on two different GPUs.
   - In float64, all three seeds reach 100 % consistency (logit change about $4\times 10^{-6}$). Poor conditioning amplifies $10^{-7}$ rounding by about $10^7\times$.
   - `Inv-Herm` stays at 100 % in both precisions (logit change $2\text{-}3\times 10^{-6}$ in float32).
3. **On clean single-channel MSTAR, amplitude alone wins.**
   - `Real-Amp` (92.1 %) beats every phase-using model by 4.2-7.6 points (by 2.6-12.4 points with 20 % of the data).
   - Fusing phase features with amplitude (`Fuse-AmpCoh`, 85.5 %) *lowers* accuracy.
   - A plausible explanation is that single-look phase cues learned at 17 deg do not transfer to the 15 deg test angle; we did not test this directly.
4. **Exact phase and Doppler invariance cost nothing relative to `Real-ReIm`, but are not a large gain on their own.**
   - Without Doppler handling, the invariant-first models roughly match `Real-ReIm` with all the training data (84.8-85.0 vs 84.5 %). With 20 % of the data, `Inv-Herm` is below it (69.7 vs 72.1 %).
   - With Doppler handling, they beat it: `Inv-Coh+dopaug` 87.9 % and `Inv-Coh+dcanon` 86.1 %.
   - They reach 100 % phase consistency, which random-phase augmentation does not (96.8 %).
   - Without Doppler handling, a 4-bin ramp along axis 0 costs the phase-using models 27-37 points (`Inv-Coh` 84.8 -> 58.0, `Fuse-AmpCoh` 85.5 -> 57.4, `Real-ReIm` 84.5 -> 47.4). `+dcanon` removes this drop entirely: accuracy under a ramp equals the clean accuracy on every seed. The cost is that circular-roll consistency falls from 100 % to 97.0 %.
   - Doppler augmentation gives similar accuracy to canonicalization, without the guarantee.
5. **Circular-shift guarantees do not cover real displacement.** Under non-circular +/-8 px crop shifts, consistency drops to about 95-96 % for the invariant-first and real models (92.5 % for `P-Norm`, 89.6 % for `G-Norm/H0`), because new border content enters the chip.

---

## 6. Real SAR Experiments II: Platform-Motion Phase Errors and Autofocus (MSTAR-AF)

### 6.1 Setup
**Phase errors.** Every MSTAR test chip is corrupted by a 1D frequency-domain phase error along image axis 0 or axis 1:
- quadratic defocus with band-edge phase pi, 4pi and 8pi (`quad1pi`, `quad4pi`, `quad8pi`);
- sinusoidal vibration with amplitude pi and 1-4 cycles (`sine1pi`);
- smoothed random-walk motion with RMS pi/2 and pi (`rw0.5pi`, `rw1pi`).

Every model sees one fixed set of errors.

**How the blur is applied.** The data are kept linear ($z/s$). The phase error multiplies the azimuth spectrum of the **full 128 x 128 chip**, and the network then sees the centre 96 x 96. Energy therefore leaks across the window edge, as for a real defocused scene, and no front-end is exactly invariant. The amplitude compression $\log(1+|z|)\,e^{j\angle z}$ is applied inside the network, after any autofocus front-end and before everything else (including `+dcanon`).

**Models** (100 % and 20 % of the data, 3 seeds):
- `+defaug`: trained with random motion phase errors (the same families and ranges as the test, applied to the full chip): an optimistic, in-distribution baseline;
- `Real-Amp+pga`: a classical 4-iteration phase gradient autofocus front-end (Wahl et al., 1994) on the network's input window;
- `+afcanon`: the `AutofocusCanon` front-end on the network's input window, applied to both axes, because the MSTAR files do not record which axis is azimuth.

The 13 model families of Section 5 are evaluated with the same errors. For models without an autofocus component, the linear pipeline computes the same function as the Section 5 pipeline (`check_11`: identical predictions for 37 of 39 saved weights, 93.6-99.5 % for two seeds of the ill-conditioned `G-Norm/H0`), so their saved weights are reused. `+pga` and `+afcanon` see no blur during training, so their weights are shared with the earlier version of this experiment; only the 12 `+defaug` models are trained with the full-chip blur.

**Where the numbers come from.** Sections 6.2 and 6.3 report the project notebook's run on Kaggle (`notebook/sar_cvnn_project.ipynb`, GPU T4 x2), which evaluated all 108 models with this setup and trained the 12 `+defaug` models.

### 6.2 Results (100 % training data, error along axis 0; mean +/- std over 3 seeds)

| Model | Clean | `quad1pi` | `quad4pi` | `quad8pi` | `sine1pi` | `rw0.5pi` | `rw1pi` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Real-Amp` | **92.1 +/- 0.9** | 87.9 +/- 1.3 | 61.2 +/- 0.6 | 46.1 +/- 0.7 | 48.0 +/- 0.8 | 59.9 +/- 1.2 | 41.5 +/- 2.8 |
| `Real-ReIm` | 84.5 +/- 0.5 | 84.7 +/- 0.8 | 63.9 +/- 1.4 | 46.8 +/- 0.7 | 50.2 +/- 1.4 | 61.4 +/- 1.3 | 44.2 +/- 1.9 |
| `Inv-Coh` | 84.8 +/- 0.8 | 85.2 +/- 0.6 | 65.9 +/- 1.4 | 50.0 +/- 1.3 | 52.8 +/- 1.2 | 64.4 +/- 1.6 | 47.0 +/- 0.8 |
| `Fuse-AmpCoh` | 85.5 +/- 0.7 | 86.0 +/- 0.6 | 65.3 +/- 2.5 | 48.9 +/- 2.8 | 51.8 +/- 2.9 | 63.8 +/- 1.3 | 46.5 +/- 2.2 |
| `Inv-Coh+dopaug` | 87.9 +/- 0.4 | **88.4 +/- 0.5** | 67.3 +/- 1.6 | 51.7 +/- 1.5 | 54.5 +/- 1.0 | 66.7 +/- 2.0 | 47.8 +/- 1.0 |
| `Real-Amp+defaug` | 87.1 +/- 2.0 | 83.3 +/- 1.9 | 82.7 +/- 1.7 | 79.7 +/- 2.0 | 75.5 +/- 2.5 | 80.2 +/- 1.6 | 73.3 +/- 0.8 |
| `Real-ReIm+defaug` | 78.8 +/- 1.0 | 79.1 +/- 1.1 | 80.3 +/- 1.7 | 76.6 +/- 1.2 | 73.5 +/- 1.1 | 76.9 +/- 1.3 | 71.3 +/- 0.5 |
| **`Real-Amp+pga`** | 88.0 +/- 0.9 | 87.9 +/- 1.0 | **88.3 +/- 0.9** | **88.2 +/- 1.5** | **88.1 +/- 1.1** | **88.5 +/- 1.2** | **86.2 +/- 0.5** |
| `Real-Amp+afcanon` | 84.4 +/- 1.2 | 84.4 +/- 1.2 | 84.9 +/- 1.3 | 85.6 +/- 1.2 | 85.7 +/- 1.3 | 85.2 +/- 1.1 | 86.1 +/- 1.2 |
| `Inv-Coh+afcanon` | 82.8 +/- 0.6 | 82.7 +/- 0.5 | 82.9 +/- 0.7 | 83.6 +/- 0.8 | 84.2 +/- 0.9 | 83.1 +/- 0.7 | 84.3 +/- 0.6 |
| `Fuse-AmpCoh+afcanon` | 82.2 +/- 0.8 | 82.0 +/- 0.7 | 82.4 +/- 0.6 | 82.9 +/- 0.7 | 83.7 +/- 0.8 | 82.8 +/- 0.7 | 84.1 +/- 0.8 |

**Errors along axis 1.** Undefended models degrade less than on axis 0 (`Real-Amp`: 64.0 % at `quad8pi`, 61.4 % at `rw1pi`), so axis 0 is probably the azimuth axis. The defended models behave as on axis 0: `Real-Amp+pga` 87.4-88.2 %, `Real-Amp+afcanon` 84.5-85.8 %.

**With 20 % training data** (both axes): `Real-Amp+pga` 74.5-76.2 % under the errors (clean 75.0 %), `Real-Amp+afcanon` 68.2-70.1 % (clean 68.4 %), `Real-Amp+defaug` 65.4-71.5 % (clean 76.1 %), `Real-Amp` down to 38.7 % (`rw1pi`, axis 0).

The full tables, for both axes and both data sizes, are in the project notebook (`notebook/sar_cvnn_project.ipynb`, Section 8.2).

### 6.3 Key Findings on Defocused SAR
1. **Motion phase errors are a serious threat to an undefended classifier.** `Real-Amp` falls from 92.1 % to 46.1 % at `quad8pi` and to 41.5 % under random-walk motion (axis 0).
2. **Classical autofocus is the practical solution.**
   - A PGA front-end with an amplitude CNN stays within 2 points of its own clean accuracy under every tested error, on both axes and at both data sizes (100 % data: 86.2-88.5 % vs 88.0 % clean).
   - Its clean accuracy is 4 points below `Real-Amp` (88.0 vs 92.1 %); a plausible reason, not tested, is that PGA also modifies clean chips.
   - With all the data, it is the best model under every error except the mildest (`quad1pi`), where `Inv-Coh+dopaug` is 0.3-0.5 points higher. With 20 % of the data, `Real-ReIm+dopaug` beats it at `quad1pi` (both axes) and at `quad4pi` on axis 1.
3. **Training on blurred images helps, but less.** `Real-Amp+defaug` keeps 73-83 % under the errors, despite being trained on exactly the test error families, and loses 5 points of clean accuracy.
4. **The autofocus canonicalizer is no longer exact, but stays flat in accuracy.**
   - With the blur applied to the full chip, its canonical images differ from the clean ones by 11-77 % (Section 2.4), yet its accuracy does not fall: 84.4 % clean, 84.4-86.1 % under the errors. It even rises slightly under strong errors; we have not explained this.
   - It is 0.1-3.5 points below PGA with all the data (a tie at `rw1pi` on axis 0: 86.1 vs 86.2 %) and 4.7-7.3 points below with 20 % of the data.
   - A plausible reason for the gap is that the canonicalizer also removes signal structure that PGA keeps; we have not separated this from other causes (it runs on both axes, and also removes azimuth circular shifts).
5. **The canonicalizer costs Doppler robustness.** With a phase-using classifier behind it, a 4-bin Doppler ramp along axis 0 lowers accuracy to 35-46 % (`Inv-Coh+afcanon`; `Fuse-AmpCoh+afcanon` 38-43 %; clean 81-83 %), worse than plain `Inv-Coh` (58.0 %). A linear ramp shifts the azimuth spectrum instead of changing its phase, so the canonicalizer does not remove it. `Real-Amp+afcanon` is unaffected, since amplitude ignores the ramp.
6. **Phase-aware models without autofocus are only modestly more robust than amplitude.** Across all errors and both axes, `Inv-Coh` is -5.7 to +5.6 points from `Real-Amp` with all the data, and -4.0 to +11.6 points with 20 % of the data; `Inv-Coh+dopaug` is -1.1 to +6.8 and -0.9 to +9.9 points. None of them comes close to an autofocus front-end.

### 6.4 Corrections: Two Flaws in Earlier Versions of This Experiment
The defocus test went through three versions. Only the last is physically sound; the earlier results are kept in the repository for reference (`AF_RESULTS.md`, `AF_RESULTS_lin.md`), but no conclusion relies on them.

| Version | Where the phase error is applied | Flaw |
| :--- | :--- | :--- |
| 1 | the 96 x 96 crop, **after** the amplitude compression | not physical: the compression does not commute with the azimuth FFT (14-29 % signal difference) |
| 2 | the 96 x 96 crop, linear signal | circular over exactly the network's window: the operator `+afcanon` inverts, so it was flat **by construction** |
| 3 (current) | the full 128 x 128 chip, linear signal, then cropped | -- |

Key numbers (100 % data, axis 0):

| Model | Metric | Version 1 | Version 2 | Version 3 |
| :--- | :--- | :---: | :---: | :---: |
| `Real-Amp` | `quad1pi` | 64.9 | 87.7 | 87.9 |
| `Real-Amp` | `quad8pi` | 33.2 | 45.3 | 46.1 |
| `Inv-Coh+dopaug` | `quad8pi` | 66.4 | 50.0 | 51.7 |
| `Inv-Coh+dopaug` | `rw1pi` | 69.9 | 49.9 | 47.8 |
| `Real-Amp+pga` | `quad8pi` | 85.4 | 88.0 | 88.2 |
| `Real-Amp+afcanon` | clean / `rw1pi` | 72.2 / 72.2 | 84.4 / 84.4 | 84.4 / 86.1 |

- **Version 1** made mild defocus look far more harmful to amplitude networks than it is, made phase-aware networks look +22 to +33 points more robust (`Inv-Coh+dopaug`, axis 0), and made the canonicalizer look 12 points worse, because it ran on compressed data.
- **Version 2** fixed the order, which removed the large phase advantage. But its flat canonicalizer rows were guaranteed by the test design, not observed.
- **Version 3** confirms, on a realistic blur, the practical conclusions of version 2: PGA is best, and the canonicalizer stays within a few points of it.

---

## 7. Real SAR Experiments III: Dual-Pol S1SLC\_CVDL (30 Runs)

### 7.1 Setup
- **Data.** **S1SLC\_CVDL**: Sentinel-1 StripMap dual-pol **HH + HV** single-look complex patches, 7 land-cover classes (AG, FR, HD, HR, LD, IR, WR).
- **Subset.** We use at most 2,400 patches per class per city ($100\times 100$, centre-cropped to $96\times 96$): 40,647 patches in total, from Chicago (11,047), Houston (14,090) and Sao Paulo (15,510).
  - The subset is not fully balanced: Chicago has only 9 WR and 191 HR patches.
- **Models.** `Real-Amp`, `Real-ReIm`, `Inv-Herm`, `Fuse-AmpHerm` and `Fuse-AmpHerm+dcanon`, with 2 input channels and 6,000 steps.
- **Splits.**
  - A stratified random 70/15/15 split. The split itself is fixed; the 3 seeds change only the initialization and batch order. The 15 % validation part is not used.
  - **Leave one city out:** train on two cities, test on the third; one run per held-out city.
  - The random split ignores spatial adjacency between patches of the same city, which may make it optimistic; leave-one-city-out avoids this.

### 7.2 Results

**Random split (70/15/15, mean +/- std over 3 seeds):**

| Model | Acc (%) | Macro-F1 (%) | Urban Recall (%) | Phase Cons. (%) | +/-2 px Cons. (%) | Circ. Cons. (%) | Doppler 4 Acc ax0 / ax1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Real-Amp`** | **83.2 +/- 0.3** | **83.3 +/- 0.5** | **75.5 +/- 1.4** | **100.0** | 97.2 +/- 0.3 | **100.0** | **83.2 / 83.2** |
| `Real-ReIm` | 82.5 +/- 0.0 | 82.5 +/- 0.1 | 74.5 +/- 0.8 | 95.0 +/- 0.3 | 97.1 +/- 0.2 | 100.0 | 82.0 / 82.2 |
| `Inv-Herm` | 82.8 +/- 0.3 | 82.8 +/- 0.3 | 74.7 +/- 1.0 | **100.0** | 97.1 +/- 0.2 | 100.0 | 81.8 / 82.3 |
| `Fuse-AmpHerm` | 82.8 +/- 0.2 | 82.9 +/- 0.3 | 75.1 +/- 0.9 | **100.0** | **97.4 +/- 0.4** | 100.0 | 82.2 / 82.9 |
| `Fuse-AmpHerm+dcanon` | 82.9 +/- 0.3 | 82.9 +/- 0.3 | 75.0 +/- 0.9 | **100.0** | 97.3 +/- 0.4 | 98.4 +/- 0.4 | 82.9 / 82.9 |

**Leave one city out (accuracy / macro-F1 on the held-out city; one run each):**

| Model | Test Chicago | Test Houston | Test Sao Paulo | Mean Acc (%) |
| :--- | :---: | :---: | :---: | :---: |
| **`Real-Amp`** | 70.1 / 73.1 | 82.8 / 80.7 | **79.3 / 78.8** | **77.4** |
| `Real-ReIm` | **70.3** / 72.3 | 81.8 / 79.6 | 76.9 / 76.4 | 76.3 |
| `Inv-Herm` | 68.3 / 71.8 | 82.4 / 80.4 | 78.5 / 77.7 | 76.4 |
| `Fuse-AmpHerm` | 70.2 / 70.1 | 82.6 / 80.5 | 78.5 / 77.9 | 77.1 |
| `Fuse-AmpHerm+dcanon` | 70.0 / 71.4 | **82.9 / 80.8** | 79.0 / 78.4 | 77.3 |

### 7.3 Key Findings and Polarimetric Interpretation
1. **All five models are within about 1 point; amplitude alone is best.**
   - On the random split, `Real-Amp` leads with 83.2 %. The phase-using models are at 82.5-82.9 %.
   - Across cities, `Real-Amp` leads with 77.4 %. `Fuse-AmpHerm+dcanon` is close at 77.3 %, and `Real-ReIm` reaches 76.3 %.
   - The invariant models' advantage over `Real-ReIm` (+0.3 to +0.4 points on the random split, +0.1 to +1.0 points across cities) is within seed noise. The cross-city numbers come from single runs, and `Real-ReIm` is best on Chicago.
   - The independent rerun in the project notebook reproduces this: within 0.3 points on the random split and within 1.6 points across cities, with the same conclusion.
   - The invariant models' real benefit is a guarantee: 100 % phase consistency (vs 95.0 % for `Real-ReIm`) and, with `+dcanon`, exact Doppler invariance.
2. **Why phase cannot help here.**
   - Sentinel-1 StripMap dual-pol measures **co-pol + cross-pol (HH + HV)**.
   - For reflection-symmetric distributed media (agriculture, forest, water and most urban areas that are not rotated), the co-cross correlation vanishes: $\langle S_{HH}\overline{S_{HV}} \rangle \approx 0$ (Lee & Pottier, 2009).
   - The main polarimetric phase discriminant is the co-pol cross term $\langle S_{HH}\overline{S_{VV}} \rangle$, whose sign separates single-bounce surfaces from double-bounce dihedrals. It requires quad-pol or dual co-pol data, and Section 8 tests exactly that.

---

## 8. Real SAR Experiments IV: Quad-Pol PolSF, AIRSAR San Francisco (40 Runs)

### 8.1 Setup
**Data.**
- AIRSAR L-band quad-pol image of San Francisco (NASA/JPL, 1988): 900 x 1024 pixels, 4-look, stored as a compressed Stokes matrix (10 bytes per pixel).
- It was distributed by IETR (PolSARpro). The IETR server is offline, so the identical archived file was retrieved from the Internet Archive.
- We decode it to the 3 x 3 covariance matrix $C = \langle k k^H \rangle$, $k = [S_{HH}, \sqrt{2}S_{HV}, S_{VV}]$, with the formulas of GDAL's AIRSAR driver. The decoded Pauli image reproduces the well-known scene.
- 0.14 % of the pixels have a slightly negative eigenvalue, caused by the 8-bit quantization.

**Labels.**
- From the PolSF project (Liu et al., 2022), with 5 classes.
- The PolSF README lists the AIRSAR classes in an order that matches neither its own colour table nor the data. We use the names that agree with the colour table, the scene geography and the polarimetric statistics:
  - 1 bare soil (Ocean Beach);
  - 2 mountain (Marin headlands);
  - 3 water: low HV, $\mathrm{Re}\,C_{13} > 0$;
  - 4 urban: $\mathrm{Re}\,C_{13} < 0$, double bounce;
  - 5 vegetation (Golden Gate Park, Presidio).

**Features** (per pixel; all invariant to a global phase, since $C$ already is). With $\rho_{ij} = C_{ij}/\sqrt{C_{ii}C_{jj}}$:

| Name | Features | What it tests |
| :--- | :--- | :--- |
| `Pow` | $\log C_{11}, \log C_{22}, \log C_{33}$ | channel powers only: the "amplitude" model |
| `Pow+Mag` | + $|\rho_{12}|, |\rho_{13}|, |\rho_{23}|$ | coherence magnitudes, no phase |
| `Pow+HHVV` | + $\mathrm{Re}\,\rho_{13}, \mathrm{Im}\,\rho_{13}$ | adds the HH-VV correlation with its phase |
| `Pow+Coh` | + $\mathrm{Re}, \mathrm{Im}$ of $\rho_{12}, \rho_{13}, \rho_{23}$ | the full normalized covariance: the complete zero-lag Hermitian invariant of Proposition 2 |

Comparing `Pow+Mag` with `Pow+Coh` isolates the contribution of the phase.

**Protocol.**
- **Model.** Patch classification (16 x 16 patch, labelled by its centre pixel) with the same real LPS backbone as the invariant-first classifier.
- **Spatially disjoint split.** The image is cut into 32 x 32 blocks, and 30 % of the blocks (random per seed, every class present) form the training area. A patch is used only if its whole window lies in one area, so training and test patches never overlap.
- **Training.** 100 or 1,000 training patches per class, 2,000 steps, 5 seeds; each seed changes both the split and the initialization. A class with fewer valid training-area pixels than the budget uses all of them: with 1,000 per class, bare soil (a thin coastal strip) has only 534 (seed 2) and 652 (seed 4) training patches.
- **Test.** Every valid labelled test pixel: 371k-406k per seed.
- **Limitation of the design.** The backbone pools globally over the circular 16 x 16 patch, so it cannot tell which pixel is the centre; this mainly hurts pixels near class boundaries, equally for every feature set.
- **Metrics.** Overall accuracy (OA), average per-class recall (AA) and Cohen's $\kappa$.

### 8.2 Results (mean +/- std over 5 seeds)

**100 training patches per class:**

| Features | OA (%) | AA (%) | $\kappa$ | Bare soil | Mountain | Water | Urban | Vegetation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pow` | 91.1 +/- 0.7 | 85.8 +/- 2.3 | 0.864 | 80.2 +/- 12.6 | 83.2 +/- 8.1 | 96.8 +/- 1.2 | 89.6 +/- 2.0 | 79.4 +/- 6.5 |
| `Pow+Mag` | 91.8 +/- 0.9 | 86.8 +/- 2.7 | 0.876 | 76.9 +/- 13.4 | 89.8 +/- 2.1 | 96.9 +/- 0.8 | 89.8 +/- 1.9 | 80.4 +/- 3.6 |
| `Pow+HHVV` | 93.7 +/- 0.8 | 90.0 +/- 2.9 | 0.903 | 81.1 +/- 11.1 | 95.3 +/- 2.9 | 97.5 +/- 0.6 | 91.9 +/- 2.3 | 84.2 +/- 7.1 |
| **`Pow+Coh`** | **94.0 +/- 0.8** | **91.0 +/- 2.8** | **0.908** | 78.4 +/- 15.8 | **96.8 +/- 1.9** | **97.9 +/- 0.5** | 91.0 +/- 2.1 | **90.7 +/- 1.7** |

**1,000 training patches per class:**

| Features | OA (%) | AA (%) | $\kappa$ | Bare soil | Mountain | Water | Urban | Vegetation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pow` | 94.2 +/- 0.7 | 87.9 +/- 2.5 | 0.911 | 76.1 +/- 12.3 | 88.4 +/- 4.0 | 98.2 +/- 0.8 | 94.2 +/- 0.9 | 82.6 +/- 4.8 |
| `Pow+Mag` | 94.4 +/- 0.8 | 88.1 +/- 2.1 | 0.914 | 75.4 +/- 13.6 | 91.2 +/- 5.4 | 98.4 +/- 0.5 | 94.1 +/- 1.8 | 81.2 +/- 2.7 |
| `Pow+HHVV` | 96.0 +/- 0.6 | 90.6 +/- 2.6 | 0.938 | 75.7 +/- 13.3 | 95.4 +/- 2.9 | 98.6 +/- 0.4 | 95.8 +/- 1.1 | 87.4 +/- 2.0 |
| **`Pow+Coh`** | **96.3 +/- 0.5** | **90.8 +/- 2.0** | **0.943** | 72.6 +/- 10.4 | **96.2 +/- 1.8** | **98.8 +/- 0.3** | **95.8 +/- 1.0** | **90.7 +/- 1.9** |

**Paired gains of `Pow+Coh` (same split and seed), in points** (repository run; the 5 seeds are the independent units, since OA and AA, and the two budgets, share splits):

| Budget | OA vs `Pow` | AA vs `Pow` | OA vs `Pow+Mag` | AA vs `Pow+Mag` |
| :--- | :---: | :---: | :---: | :---: |
| 100 / class | +2.5 to +3.7 | +2.9 to +6.6 | +1.6 to +3.0 | +2.7 to +5.8 |
| 1,000 / class | +1.6 to +2.4 | +1.8 to +4.6 | +1.4 to +2.4 | +2.1 to +3.3 |

### 8.3 Key Findings
1. **On quad-pol data, the polarimetric phase gives a consistent real-world gain.**
   - The full phase-invariant Hermitian features beat the channel powers by 2.9 points OA and 5.1 points AA with 100 patches per class (paired means), and by 2.1 and 2.9 points with 1,000.
   - The gain is positive on all 5 seeds, for both budgets and both metrics.
   - The independent rerun in the project notebook reproduces it: OA within 0.3 points of the repository run, and again positive on every seed (OA +1.0 to +4.0 over `Pow`, +0.9 to +3.2 over `Pow+Mag`).
2. **The gain comes from the phase, not from coherence magnitude.** Adding $|\rho_{ij}|$ alone gives +0.2 to +0.7 points OA on average (and -0.03 points on one seed). Adding the phase on top of it gives a further +1.4 to +3.0 points OA on every seed.
3. **Most of the gain is in the HH-VV correlation, as polarimetric theory predicts.**
   - `Pow+HHVV` alone recovers most of it (93.7 vs 94.0 %; 96.0 vs 96.3 %).
   - Whether the HH-HV and HV-VV terms add anything beyond that is within noise: `Pow+HHVV` beats `Pow+Coh` on some seeds. The largest difference is for vegetation (84.2 -> 90.7 % with 100 patches per class), but its seed-to-seed spread is 7 points.
4. **The classes that gain most are those that power alone confuses.** With 100 patches per class:
   - mountain: 83.2 -> 96.8 %;
   - vegetation: 79.4 -> 90.7 %;
   - water and urban change little.
   
   Bare soil is a thin coastal strip; its recall varies widely between seeds, and the phase does not help it.
5. **This is consistent with the scattering physics, but not proof of it.** Phase-invariant Hermitian features help on the quad-pol scene, where the HH-VV phase carries information, and not on dual-pol HH+HV, where reflection symmetry removes it. The two datasets also differ in band (L vs C), number of looks, task, model and scene, and there is a single quad-pol scene.
6. **The class names were checked against the data.** The per-class statistics behind the corrected names are printed by `polsf.py prepare` (saved to `results/label_check.json`) and by the project notebook (Section 5.3).

---

## 9. Synthesis: Contributions, Limitations, and Open Problems

### 9.1 What the Evidence Supports
1. **Exact $\mathbb{Z}^2 \times U(1)$ equivariance in complex LPS is simple, cheap, and prevents phase shortcuts.** Removing biases, complex BN and Re/Im-splitting projections eliminates 45-79 % selector flips. It also prevents class collapse under phase-shortcut shifts (synthetic PolSAR).
2. **Invariant-first is the right way to use phase on real speckled SLC data.**
   - Stacking deep complex convolutions fails on single-look speckle, and can amplify float32 rounding by $10^7\times$.
   - Computing exact Hermitian/coherency invariants in the first layer, followed by a real LPS CNN, learns normally and keeps exact $U(1)$ consistency.
   - It roughly matches the common `[Re, Im]` input on MSTAR and S1SLC\_CVDL. It beats it clearly once Doppler is handled (MSTAR, 87.9 vs 84.5 %), but `Inv-Herm` is below it with 20 % of MSTAR (69.7 vs 72.1 %).
3. **When phase beats amplitude on real SAR:**
   - *Clean single-channel SLC (MSTAR):* no. Amplitude wins (92.1 vs 84.5-87.9 %).
   - *Dual-pol co/cross SLC (S1SLC\_CVDL, HH+HV):* no. All models are within about 1 point, as reflection symmetry predicts.
   - *Quad-pol (PolSF AIRSAR):* **yes.** The full covariance features beat powers alone by 2-3 points OA (3-5 points AA), on every seed, in two independent runs. The gain comes from the phase. One scene.
   - *Defocused SAR (MSTAR-AF):* not meaningfully. Without autofocus, phase-aware models gain a few points with all the data (up to about 12 with 20 %), and classical PGA makes the question moot.
4. **Canonicalization works fully for low-dimensional nuisances and over-quotients high-dimensional ones.**
   - 2D linear Doppler canonicalization (`+dcanon`) is exact and costs no accuracy on MSTAR or S1SLC\_CVDL.
   - Azimuth phase-error canonicalization (`+afcanon`, $N$-dimensional) is exact only for a circular error on the observed window. Under a realistic blur it is not exact but stays flat in accuracy, 0.1-3.5 points below classical PGA (4.7-7.3 with 20 % of the data), and with a phase-using classifier it gives up Doppler robustness.
5. **Corruptions must be simulated where they physically occur.** Applying motion errors after amplitude compression, and then circularly on the network's own window, each changed the conclusions of the autofocus study (Section 6.4). A test that uses the method's own assumptions to generate the corruption cannot test the method.

### 9.2 Limitations and Remaining Work
- **PolSF is one scene, and multilooked.**
  - The AIRSAR image is 4-look covariance data, not SLC. So the learned complex filter bank of the invariant-first models, which needs SLC input, is not tested there; only per-pixel invariants are.
  - The spatial block split prevents any overlap between training and test patches, but neighbouring blocks still share scene statistics.
  - Next steps: quad-pol *SLC* scenes (e.g. the RADARSAT-2 and ALOS-2 San Francisco images, once the IETR archive is available again), and cross-sensor or cross-scene tests.
- **Scoped autofocus canonicalization.** A canonicalizer that removes only low-order (e.g. quadratic) phase errors could keep more target information. Keeping it exact when the estimated phase wraps is an open problem.
- **Azimuth-only canonicalization.** `AutofocusCanon` is applied to both axes because MSTAR does not record the azimuth axis. An axis-0-only variant would discard less information, and would show how much of its gap to PGA comes from the second axis.
- **Autofocus on the whole image.** Here PGA and the canonicalizer run on the 96 x 96 chip the classifier sees. A real processor autofocuses the full image before chips are cut out, which would likely help both.
- **Evaluation protocol.** MSTAR uses all serial numbers rather than the standard SOC subset, and there is no validation set anywhere: every choice was made on the test sets. The `+defaug` baseline is trained on exactly the test error families.
- **Synthetic scale-up.** The synthetic study is a 2-seed, 1,000-step pilot. The prepared 5-seed, 3,000-step grid (`experiments/run_local.sh`) has not been run.
- **Backbone capacity on MSTAR.** Whether the clean amplitude-vs-phase gap persists with higher-capacity backbones (the 97-99 % regime) is untested.
- **Non-circular displacement and chirps.** Neither LPS nor lag-1 canonicalization is exactly invariant to real (non-circular) target displacement, or to spatially varying quadratic Doppler drift (chirps).

---

## 10. Reproducing the Experiments

| Component | Entry point / files | Artifacts |
| :--- | :--- | :--- |
| Theory and exactness checks | `checks/check_01_*.py` ... `checks/check_11_linear_domain.py` | `experiments/logs/check_10.log`, `experiments/logs/check_11.log` |
| Synthetic PolSAR (6-class K-distributed) | `train/run_experiments.py`, `train/summarize.py` | `train/results/grid.jsonl` |
| Synthetic 5-seed follow-up grid (not run) | `experiments/run_local.sh` | `experiments/local/results/` |
| MSTAR SOC + Doppler/fusion (72 runs) | `experiments/mstar/mstar.py` (`grid --grid base\|ab`, `reeval`) | `experiments/mstar/results/MSTAR_RESULTS.md` |
| MSTAR float32 vs float64 conditioning | `experiments/mstar/checks/gnorm_f64.py` | `experiments/mstar/README.md` |
| **Project notebook** (all real-data experiments; Kaggle GPU T4 x2, about 10 h) | `notebook/sar_cvnn_project.ipynb` (executed, with all outputs and figures) | raw results and run log in `notebook/kaggle_run1/` |
| MSTAR autofocus, version 3 (blur on the full chip; Section 6) | the project notebook, or `experiments/run_af_lin.sh` (`mstar.py --domain linear --blur full`) | `notebook/kaggle_run1/results/mstar_af__w*.jsonl`; `+defaug` weights in `experiments/mstar/weights/ckpt_linf` (Git LFS) |
| MSTAR autofocus, version 2 (blur on the crop; superseded) | `experiments/run_af_lin.sh` with `BLUR=crop` | `experiments/mstar/results/AF_RESULTS_lin.md`; weights in `experiments/mstar/weights/ckpt_lin` (Git LFS; the `+pga`/`+afcanon` ones are also used by version 3) |
| MSTAR autofocus, version 1 (superseded) | `experiments/run_af.sh`, `experiments/run_af.ps1` | `experiments/mstar/results/AF_RESULTS.md` |
| S1SLC\_CVDL dual-pol (30 runs, random + leave one city out) | `experiments/run_s1.ps1`, `experiments/s1slc/s1.py` | `experiments/s1slc/results/S1_RESULTS.md` |
| PolSF AIRSAR quad-pol (40 runs) | `experiments/polsf/polsf.py` (`prepare`, `grid`, `summarize`) | `experiments/polsf/results/POLSF_RESULTS.md` |
| ALOS-2 PolSF SLC pipeline (prepared; data unavailable) | `experiments/run_realdata.sh`, `experiments/realdata/` | `experiments/realdata/results/` |

Saved weights for the 39 full-data MSTAR models of Section 5 are in `experiments/mstar/weights` (Git LFS).

---

## References

1. Q. Gabot, T.-Y. Lim, J. Fix, J. Frontera-Pons, C. Ren, J.-P. Ovarlez. *Shift-Equivariant Complex-Valued Convolutional Neural Networks*. WACV 2026; arXiv:2511.21250.
2. R. Rojas-Gomez, T.-Y. Lim, A. Schwing, M. Do, R. Yeh. *Learnable Polyphase Sampling for Shift Invariant and Equivariant Convolutional Networks*. NeurIPS 2022.
3. A. Chaman, I. Dokmanic. *Truly Shift-Invariant Convolutional Neural Networks*. CVPR 2021.
4. U. Singhal, Y. Xing, S. X. Yu. *Co-Domain Symmetry for Complex-Valued Deep Learning*. CVPR 2022.
5. R. Chakraborty, Y. Xing, S. X. Yu. *SurReal: Complex-Valued Learning as Principled Transformations on a Scaling and Rotation Manifold*. IEEE TNNLS, 2022.
6. A. Gansekoele, S. Bhulai, M. Hoogendoorn, R. van der Mei. *Relative Phase Equivariant Deep Neural Systems for Physical Layer Communications*. TMLR 2025; arXiv:2501.04730.
7. *When Do Complex-Valued Neural Networks Help? A Study of Representation, Geometry, and Optimization*. arXiv:2605.27673, 2026.
8. A. Bagchi, D. Hutchenson. *Doppler Invariant CNN for Signal Classification*. arXiv:2511.14640, 2025.
9. N. Dym, H. Lawrence, J. W. Siegel. *Equivariant Frames and the Impossibility of Continuous Canonicalization*. ICML 2024.
10. S.-O. Kaba, A. K. Mondal, Y. Zhang, Y. Bengio, S. Ravanbakhsh. *Equivariance with Learned Canonicalization Functions*. ICML 2023.
11. D. E. Wahl, P. H. Eichel, D. C. Ghiglia, C. V. Jakowatz. *Phase Gradient Autofocus--A Robust Tool for High Resolution SAR Phase Correction*. IEEE TAES, 1994.
12. J.-S. Lee, E. Pottier. *Polarimetric Radar Imaging: From Basics to Applications*. CRC Press, 2009.
13. P. J. Schreier, L. L. Scharf. *Statistical Signal Processing of Complex-Valued Data*. Cambridge University Press, 2010.
14. R. M. Asiyabi, M. Datcu, A. Anghel, H. Nies. *Complex-Valued End-to-End Deep Network With Coherency Preservation for Complex-Valued SAR Data Reconstruction and Classification*. IEEE TGRS, 2023 (S1SLC\_CVDL dataset).
15. C. Trabelsi et al. *Deep Complex Networks*. ICLR 2018.
16. X. Liu, L. Jiao, F. Liu, D. Zhang, X. Tang. *PolSF: PolSAR Image Datasets on San Francisco*. International Conference on Intelligence Science, Springer, 2022, pp. 214-219.
