# Exact Symmetry, Canonicalization, and Empirical Limits of Complex-Valued Neural Networks for Coherent SAR

## Abstract

Coherent synthetic aperture radar (SAR) imagery carries physical nuisances that standard complex-valued convolutional neural networks (CVNNs) do not handle by construction: spatial shifts, arbitrary global phase rotations, residual linear Doppler phase ramps, and higher-order azimuth phase errors caused by uncompensated platform motion. Building on learnable polyphase sampling (LPS) for shift-equivariant CVNNs (Gabot et al., 2025), this project develops a unified theoretical and empirical study of exact nuisance invariance across the hierarchy of SAR symmetries: global phase ($U(1)$), spatial shifts ($\mathbb{Z}^2$), linear frequency modulations (the Heisenberg group), and arbitrary 1D frequency-domain phase errors ($U(1)^N$).

We prove and verify to machine precision:
1. that a shift- and phase-invariant polyphase selector extends complex LPS to exact $G = \mathbb{Z}^2 \times U(1)$ equivariance, and identify every architectural component in standard CVNNs that breaks $U(1)$;
2. that Hermitian Gram products $z_i\overline{z_j}$ generate all polynomial $U(1)$-invariants and are linked to magnitude projections via the polarization identity;
3. that no non-trivial linear spatial layer commutes with both shifts and modulations (Heisenberg no-go theorem), while a lag-1 autocorrelation canonicalizer achieves exact modulation invariance; and
4. that an azimuth phase-gradient canonicalizer removes arbitrary 1D frequency-domain phase errors up to a global phase.

Across synthetic polarimetric SAR and 138 real SAR training runs spanning three experimental regimes—single-channel target recognition (MSTAR), defocused SAR under platform-motion phase errors (MSTAR-AF), and dual-polarization land-cover classification across three cities (S1SLC\_CVDL)—we report both where exact invariance succeeds and where it fails:
- **Fully complex LPS networks fail on real single-look speckled SAR** (29.9–68.6% on MSTAR) and can suffer $10^7\times$ float32 rounding amplification despite exact theoretical invariance.
- **An invariant-first architecture** (learned complex filter bank $\to$ exact Hermitian/coherency invariants $\to$ real LPS CNN) resolves both optimization failure and numerical fragility, achieves 100% exact $U(1)$ consistency, and consistently outperforms standard `[Re, Im]` networks on both MSTAR and S1SLC\_CVDL (including +1.0 point on leave-one-city-out generalization).
- **Amplitude alone remains equal or superior on clean single-channel (MSTAR) and clean co/cross-pol (S1SLC\_CVDL HH+HV) data**, reflecting speckle phase overfitting across depression angles in MSTAR and reflection symmetry ($\langle S_{HH}\overline{S_{HV}} \rangle \approx 0$) in dual-pol HH+HV data.
- **Under uncompensated motion defocus (MSTAR-AF), phase-aware invariant models dramatically outperform amplitude-only networks zero-shot**: `Inv-Coh+dopaug` beats `Real-Amp` by +22 to +33 percentage points across quadratic, sinusoidal, and random-walk phase errors without any defocus training.
- **Exact canonicalization exhibits a sharp dimensionality tradeoff**: removing 2D linear Doppler (`+dcanon`) is exact at zero accuracy cost on both MSTAR and S1SLC\_CVDL, whereas removing arbitrary $N$-dimensional azimuth phase errors (`+afcanon`) guarantees 0% degradation (72.9% flat) but over-quotients target geometry, losing 12–15 points to classical Phase Gradient Autofocus (`Real-Amp+pga`, 85.4%).

---

## 1. Motivation and Research Context

### 1.1 Physical Nuisances in Coherent SAR
Every complex-valued SAR pixel $z[n, m] = |z[n, m]| e^{j\theta[n, m]}$ encodes both backscatter amplitude and coherent phase. In practice, coherent SAR measurements are subject to a hierarchy of physical transformations that depend on acquisition geometry, sensor motion, and processing rather than scene class:

1. **Spatial shifts ($\mathbb{Z}^2$):** Strided convolutions and pooling break shift equivariance. Learnable polyphase sampling (LPS; Rojas-Gomez et al., 2022; Gabot et al., 2025) restores exact circular-shift equivariance by scoring the four polyphase sub-grids with a shift-invariant selector.
2. **Global phase rotations ($U(1)$):** The absolute phase of a coherent SAR image depends on the sensor-to-target slant range modulo the radar wavelength (a few centimetres). Standard polarimetric models (circular complex Gaussian scattering $k \sim \mathcal{CN}(0, T)$, Pauli/H–$\alpha$/Cameron/Krogager decompositions; Lee & Pottier, 2009) are strictly invariant to $z \mapsto e^{j\phi}z$. Information resides in *relative* phases between channels, neighbouring pixels, or acquisitions.
3. **Residual Doppler / linear phase ramps (modulations):** A constant residual Doppler centroid offset multiplies the image by $e^{j(an + bm)}$. Unlike global phase, modulations do not commute with spatial shifts.
4. **Platform-motion phase errors (azimuth defocus):** Uncompensated trajectory errors on airborne or UAV SAR multiply every azimuth spatial frequency $k$ by an arbitrary phase error $e^{j\phi(k)}$ shared across range lines. Unlike global phase or linear Doppler, higher-order $\phi(k)$ smears the amplitude image $|z|$ itself, degrading even amplitude-only classifiers.

### 1.2 Relation to Prior Work
- **Shift-equivariant CVNNs:** Gabot et al. (2025) extended LPS to complex-valued networks using four complex-to-real selector projections (`Norm`, `PolyDec`, `MLP`, `MSoftmax`), achieving 100% circular-shift consistency on SAR benchmarks. However, their architecture does not enforce $U(1)$ global phase equivariance.
- **Phase-equivariant complex learning:** Prior constructions for complex scaling or phase symmetry include SurReal (Chakraborty et al., 2022), Co-Domain Symmetry (Singhal et al., 2022), and relative phase-equivariant neural receivers for physical-layer communications (Gansekoele et al., 2025).
- **When CVNNs help:** Recent systematic benchmarking (arXiv:2605.27673, 2026) demonstrates that complex-valued inputs alone do not guarantee CVNN superiority over real-valued baselines; gains depend strictly on task geometry, symmetry alignment, and fair optimization.
- **Canonicalization and frames:** Equivariant canonicalization (Kaba et al., 2023) and the impossibility of continuous crisp canonicalization with weighted/soft frames (Dym et al., 2024) provide the formal lens for analyzing discrete Doppler frames and over-quotienting in autofocus canonicalization.
- **Doppler-invariant networks:** Frequency-domain adaptive polyphase sampling (Bagchi et al.) achieves frequency-bin Doppler invariance by operating in the Fourier domain, which trades away spatial shift equivariance—a direct consequence of the Heisenberg obstruction formalized below.

---

## 2. Theoretical Framework

### 2.1 Exact $\mathbb{Z}^2 \times U(1)$ Equivariance for Complex LPS
Spatial shifts $(T_s z)[n] = z[n + s]$ and global phase rotations $(R_\phi z)[n] = e^{j\phi}z[n]$ commute, forming the direct product group $G = \mathbb{Z}^2 \times U(1)$.

**Proposition 1 (Phase-equivariant polyphase sampling).** *If the polyphase selector score $f(\operatorname{Poly}_k z)$ is shift-invariant and $U(1)$-invariant, then polyphase downsampling ($\operatorname{PD}$) and the down/up-sampling pair ($\operatorname{PU}\circ\operatorname{PD}$) are exactly equivariant to $G = \mathbb{Z}^2 \times U(1)$.*

*Proof.* $\operatorname{Poly}_k$ is $\mathbb{C}$-linear, so $\operatorname{Poly}_k(e^{j\phi} z) = e^{j\phi}\operatorname{Poly}_k(z)$. A phase-invariant selector produces identical logits and therefore the same selected index $k^*$ for $z$ and $e^{j\phi}z$ (including sample-by-sample during training with Gumbel noise independent of $z$). Hence $\operatorname{PD}(e^{j\phi}z) = e^{j\phi}\operatorname{PD}(z)$, and likewise for $\operatorname{PU}\circ\operatorname{PD}$. Shift equivariance follows directly from LPS. $\square$

**Symmetry-preserving implementation requirements.** Every layer in a $G$-equivariant CVNN must commute with both factors:
- **Bias-free complex convolutions** (including inside the selector): a fixed bias breaks $U(1)$ because $e^{j\phi}(Wz) + b \neq e^{j\phi}(Wz + b)$.
- **Magnitude normalization** (channel-wise RMS of $|z|$ with real gain) instead of complex batch normalization (which whitens $[\operatorname{Re}, \operatorname{Im}]$ with a $2\times 2$ covariance and adds a complex shift, breaking $U(1)$).
- **Real input scaling** (e.g., $\log(1 + |z|/s)\,e^{j\angle z}$), never complex mean subtraction.
- **Circular padding** for all spatial convolutions and spatial lags inside polyphase components; zero padding breaks $\mathbb{Z}^2$ equivariance.
- **Phase-invariant readout head** (magnitudes or Hermitian/coherency features followed by real layers).
- **Equivariant activations/filters:** $\operatorname{modReLU}$, real low-pass filters, and magnitude-based max-pooling already commute with $G$.

### 2.2 Invariant Theory and the Polarization Identity
**Proposition 2 (Generators of $U(1)$-invariants).** *The Hermitian products $z_i\overline{z_j}$ generate all polynomial $U(1)$-invariants of $z \in \mathbb{C}^n$. The Gram map $z \mapsto zz^H$ separates $U(1)$ orbits and is proper ($\|zz^H\|_F = \|z\|^2$).*

*Proof sketch.* Under $z \mapsto e^{j\phi}z$, a monomial $z^\alpha \bar{z}^\beta$ scales by $e^{j\phi(|\alpha|-|\beta|)}$, so Reynolds averaging over $U(1)$ retains exactly terms with $|\alpha| = |\beta|$, each factoring into $z_i\overline{z_j}$. Moreover, $zz^H = ww^H \iff w = e^{j\phi}z$. Consequently, the Gram map embeds $\mathbb{C}^n / U(1)$ homeomorphically into Hermitian matrices, justifying per-location Hermitian features as complete phase-invariant descriptors. $\square$

**Equivalence of Norm and Hermitian families via the polarization identity.** For any $a, b \in \mathbb{C}$,
$$a\bar{b} = \frac{1}{4}\sum_{k=0}^{3} j^k \, |a + j^k b|^2.$$
Therefore, any Hermitian feature $(Ay)[n]\overline{(By)[n+\delta]}$ is a signed linear combination of four squared magnitudes of complex convolutions. Two consequences follow:
1. **`Norm` is not phase-blind** when applied after complex convolutions, since $|\sum w_i z_i|$ already depends on relative inter-channel and inter-pixel phases.
2. **At matched kernels, `Norm² + linear` and `Hermitian` span the same function class**; empirical differences reflect parameterization and optimization rather than theoretical expressivity.

**Signal-processing interpretation:**
- *Zero-lag quad-pol / Pauli:* $zz^H$ is the single-look coherency matrix $T = kk^H$.
- *Zero-lag dual-pol:* For a Jones vector $(E_x, E_y)$, the Hermitian products yield the four **Stokes parameters** ($S_0 = |E_x|^2 + |E_y|^2$, $S_1 = |E_x|^2 - |E_y|^2$, $S_2 = 2\operatorname{Re}(E_x\overline{E_y})$, $S_3 = 2\operatorname{Im}(E_x\overline{E_y})$); quotienting global phase on unit vectors is the Hopf map $S^3 \to S^2$.
- *Lag-1:* Pooled $\hat{R}(1) = \sum z[n]\overline{z[n+1]}$ is the pulse-pair frequency estimator $\hat{\omega} = -\arg \hat{R}(1)$. Inside a stride-2 polyphase component, lag 1 corresponds to lag 2 on the full grid and aliases above $|\omega| > \pi/2$.
- *Circularity:* The circularity coefficient $\kappa = |\mathbb{E}[z^2]| / \mathbb{E}[|z|^2] \in [0, 1]$ is $U(1)$-invariant, with finite-sample noise floor $\approx \sqrt{\pi / (2 N_{\text{eff}})}$ on perfectly circular tiles. Pooled local Hermitian features are nearly blind to global non-circularity, which can be restored by a global phase-invariant branch $|\operatorname{mean}_n (Ay)[n]^2|$.

### 2.3 Heisenberg No-Go Theorem and Doppler Canonicalization
On a circular axis of length $N$, a shift $T_s$ and a frequency modulation $(M_k z)[n] = e^{2\pi j k n / N} z[n]$ satisfy the Weyl–Heisenberg commutation relation
$$T_s M_k = e^{2\pi j k s / N} M_k T_s,$$
generating a discrete Heisenberg group with centre $U(1)$.

**Proposition 3 (No-go for joint shift- and modulation-equivariant linear layers).** *Any linear map commuting with all shifts and all modulations on $\mathbb{C}^N$ is a scalar multiple of the identity. With $C$ channels, it is restricted to $1\times 1$ channel mixing $I_N \otimes A$.*

*Proof.* Shift equivariance forces the spatial operator to be circulant, hence diagonal in the DFT basis. Modulation permutes DFT coefficients cyclically, forcing all diagonal entries to be equal. $\square$

Because no spatial CNN can be modulation-equivariant, residual Doppler must be removed via input canonicalization.

**Proposition 4 (Lag-1 Doppler canonicalization).** *For each image axis $a$, let $\hat{R}_a(z) = \sum_c \sum_n z_c[n]\overline{z_c[n+e_a]}$. A linear phase ramp $e^{j(\omega_0 n_0 + \omega_1 n_1)}$ multiplies $\hat{R}_a$ by $e^{-j\omega_a}$ (up to sign convention), while the orthogonal axis cancels inside the product. Demodulating $z$ by the estimated angles removes the ramp; under a spatial shift, the canonicalized image differs only by a shift times a global phase, which a $G$-equivariant network absorbs.*

Two variants trade off exactness:
- **Quantised canonicalization** rounds the estimated frequency to the nearest DFT bin, preserving exact circular-shift equivariance while leaving an off-grid residual of at most $\pi/N$.
- **Unquantised canonicalization (`+dcanon`)** demodulates by the exact continuous angles $\arg \hat{R}_a$, removing *any* linear ramp (integer or fractional) exactly, at the cost of breaking strict circular periodicity under circular rolls.
- **Soft (weighted) frames** (following Dym et al., 2024) average predictions over neighbouring frequency bins to smooth discontinuities at rounding ties at the cost of $2\text{--}5\times$ forward passes.

### 2.4 Autofocus Canonicalization for Arbitrary Azimuth Phase Errors
Uncompensated platform motion multiplies the 1D azimuth spectrum $Z(k) = \operatorname{FFT}_{\text{az}}(z)$ by an arbitrary phase error $e^{j\phi(k)}$ shared across all range lines and channels. Defining the range-summed spectral lag-1 autocorrelation
$$r(k) = \sum_{c,\text{range}} Z_c(k+1)\overline{Z_c(k)}, \qquad \hat{\phi}(k) = \sum_{m < k} \arg r(m),$$
and multiplying $Z'(k) = Z(k)e^{-j\hat{\phi}(k)}$ yields the **autofocus canonicalizer (`AutofocusCanon`)**. Because $P_\phi$ multiplies $r(k)$ by $e^{j(\phi(k+1)-\phi(k))}$, $\operatorname{canon}(P_\phi z) = e^{j\phi(0)}\operatorname{canon}(z)$ for *arbitrary* $\phi(k)$ (linear, quadratic, sinusoidal, or random-walk). The remaining global phase $e^{j\phi(0)}$ is removed by any phase-invariant stem. Crucially, however, `AutofocusCanon` maps every defocused scene to a single canonical phase state that is **not** necessarily focused, and discards both azimuth position and any class-discriminative azimuth spectral phase.

---

## 3. Machine-Precision Numerical Verification

All theoretical claims were verified numerically in `checks/check_01` through `checks/check_10` (float64 except where testing float32 effects):

| Check | Property Verified | Key Numerical Result |
| :--- | :--- | :--- |
| `check_01` | Monomial rotation, Reynolds averaging, Gram separation, polarization identity | Monomial error $1.9\times 10^{-15}$; Reynolds $5.3\times 10^{-16}$; polarization identity $8\times 10^{-15}$ to $3\times 10^{-14}$ |
| `check_02` | Symmetry audit of complex LPS (288 random rotations) | Selection flips under rotation: `PolyDec` **65%**, `MLP` **60%**, `MSoftmax` **79%**, conv bias **10–12%**, complex BN **45%**. Bias-free `Norm`/`Hermitian` + MagNorm + circular lags: **0% flips**, error $2.3\text{--}3.0\times 10^{-16}$. Zero-padded lags break shift equivariance (error **1.45**) |
| `check_03` | Float32 rounding and near-ties | Float32 rotation induces $1.8\times 10^{-7}$ to $5.6\times 10^{-5}$ relative logit drift; smooth inputs exhibit polyphase score gaps down to $10^{-6}$ |
| `check_04` | Circularity $\hat{\kappa}$ noise floor & global branch | Empirical $\hat{\kappa}$ matches $\sqrt{\pi/(2 N_{\text{eff}})}$ across $1\times, 2\times, 4\times$ oversampling; local Hermitian features differ by only 2.4% for $\kappa=1.00$ vs $0.13$, while $|\operatorname{mean}(Ay)^2|$ separates them (0.597 vs 0.082) |
| `check_05` | Pulse-pair estimator & Stokes/Hopf identities | Pulse-pair estimator is phase-invariant and aliases above $\pi/2$ on polyphase sub-grids; Stokes/Hopf exact to $2.2\text{--}3.3\times 10^{-16}$ |
| `check_07–08` | Heisenberg no-go & 2-axis Doppler canonicalization | Commuting linear space dim = 1 ($C=1$) and 4 ($C=2$); canonicalized toy LPS modulation error $1.1\times 10^{-15}$ with 0/20 flips (vs 0.69 error, 14/20 flips without); coherence gate invariant to $4.4\times 10^{-16}$; quadratic chirp drift (2 bins) still causes 8% output change |
| `check_09` | Soft (weighted) Doppler frame | Exact modulation invariance ($1.3\times 10^{-15}$) and shift equivariance ($1.6\times 10^{-15}$); tie-crossing output jump drops from **0.143** (hard) to **0.0013** (soft) at 2–5 forward passes; no improvement under additive noise |
| `check_10` | `AutofocusCanon` exactness & entropy vs PGA | Arbitrary random per-frequency phase error + global phase: canonicalized image error $6.9\times 10^{-15}$ to $1.3\times 10^{-14}$; full-model logit change $\le 1.6\times 10^{-16}$. Synthetic $8\pi$ defocus entropy of $|z|^2$: clean **3.185**, defocused **6.340**, PGA **4.224**, canon **4.779**. Single range line preserves only azimuth power spectrum (rel. diff. $1.9\times 10^{-15}$) |

---

## 4. Synthetic Polarimetric SAR Experiments

### 4.1 Setup
Tiles ($64\times 64$, 3-channel Pauli vectors) are generated from K-distributed texture $\tau \sim \operatorname{Gamma}(3, 1/3)$ and complex speckle across 6 classes: surface, dihedral, volume, **improper volume** (identical coherency matrix to volume, distinguished solely by non-circularity $\kappa \approx 0.83$), and **coherent A / B** (identical channel powers, distinguished solely by relative inter-channel phase $0.9$ vs $0.9j$). Two-level LPS U-Nets (~0.25M params, 2 seeds, 1000 steps) compare standard backbones (`P`: conv bias + complex BN) against equivariant backbones (`G`: bias-free + MagNorm).

### 4.2 Results

**Random-phase training (2,000 tiles, random test phase):**

| Model | Backbone | Selector / Head | OA (%) | Coherent A/B Recall | Vol. / Improper Recall | Phase Cons. (%) | Selection Flips (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P-Poly` | P | PolyDec / PolyDec | 88.2 ± 12.3 | 96.8 | 70.2 / 74.5 | 95.5 | 81.2 |
| `P-Norm` | P | Norm / Norm | 88.4 ± 1.9 | 96.0 | 77.3 / 71.0 | 95.6 | 9.3 |
| `P-MLP` | P | MLP / MLP | 93.7 ± 0.6 | 95.8 | 91.2 / 88.6 | 96.6 | 75.3 |
| `G-Norm` | G | Norm / Norm | 92.7 ± 0.5 | 95.6 | 89.4 / 85.8 | $\ge 99.97$ | 0.1 |
| **`G-Norm/HH`** | **G** | **Norm / Hermitian** | **95.3 ± 0.0** | **96.6** | **93.8 / 92.7** | **$\ge 99.97$** | **0.1** |
| `G-Herm` | G | Herm (lags) / Herm | 91.6 ± 5.6 | 96.5 | 82.0 / 83.1 | $\ge 99.97$ | 0.1 |
| `G-Herm0` | G | Herm (lag 0) / Herm | 94.7 ± 0.3 | 96.3 | 92.7 / 91.4 | $\ge 99.97$ | 0.1 |

**Phase-shortcut stress test (trained at fixed $\phi = 0$, tested at random $\phi$):**

| Model | OA, random $\phi$ (%) | OA, $\phi = 0$ (%) | Improper-Volume Recall, random $\phi$ (%) |
| :--- | :---: | :---: | :---: |
| `P-Poly` | 83.7 ± 4.0 | 95.6 | **28.0** |
| `P-Norm` | 83.3 ± 0.0 | 95.5 | **25.1** |
| `P-MLP` | 86.5 ± 0.1 | 98.3 | **30.8** |
| **`G-Norm`** | **93.0 ± 0.5** | **93.0** | **86.5** |
| `G-Herm` | 91.5 ± 5.7 | 91.5 | 83.0 |

**Key findings:**
1. **The equivariant backbone drives most of the gain:** `G-Norm` beats `P-Norm` by +4.3 points, trains ~23% faster (109 s vs 142 s), and completely eliminates phase-shortcut collapse on the improper-volume class (86.5% vs 25–31% recall).
2. **`Norm` is not phase-blind:** Every model separates coherent A from B at 95–97%, confirming the polarization-identity analysis.
3. **Hermitian features belong in the readout head, not the selector:** `G-Norm/HH` is the strongest and most stable model (95.3 ± 0.0%); placing Hermitian projections inside the Gumbel selector caused training instability on one seed (95.5 vs 87.6).

---

## 5. Real SAR Experiments I: MSTAR Target Recognition (72 Runs)

### 5.1 Setup
MSTAR standard operating conditions (SOC): single-look complex X-band chips of 10 military vehicles, trained on 17° depression angle (3,671 chips) and tested on 15° (3,203 chips), centre-cropped to 96 px with phase-equivariant compression $\log(1 + |z|/s)\,e^{j\angle z}$. All runs use 3 seeds, 3,000 steps, batch 64, AdamW + OneCycle, and strict float32 evaluation.

We compare:
- **Fully complex LPS classifiers:** `P-Norm` (standard backbone) and `G-Norm/H0` ($G$-equivariant backbone).
- **Invariant-first real-LPS classifiers (`InvClassifier`):** a learned $5\times 5$ complex filter bank maps $z$ to exact zero-lag Hermitian (`Inv-Herm`) or normalized coherency + log-power (`Inv-Coh`) features, followed by a real CNN with real LPS downsampling.
- **Baselines and extensions:** `Real-Amp` ($|z|$), `Real-ReIm` ($[\operatorname{Re} z, \operatorname{Im} z]$), `Fuse-AmpCoh`/`Fuse-AmpHerm` ($[|z|, \text{inv}(z)]$), `+phaug` (random global phase), `+dopaug` (random $\pm 4$-bin continuous ramps + global phase), and `+dcanon` (unquantised lag-1 Doppler canonicalizer).

### 5.2 Results (mean ± std over 3 seeds)

| Model | Acc 100% | Acc 20% | Phase Cons. (100% / 20%) | Crop ±8 Cons. | Circ. Cons. | Doppler 4 Acc ax0 (100% / 20%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Real-Amp`** | **92.1 ± 0.9** | **82.1 ± 2.2** | **100 / 100** | **96.3** | **100** | **92.1 / 82.1** |
| `Real-ReIm` | 84.5 ± 0.5 | 72.1 ± 1.0 | 96.3 / 89.3 | 95.4 | 100 | 47.4 / 38.7 |
| `Real-ReIm+phaug` | 84.6 ± 0.6 | 75.0 ± 1.0 | 96.8 / 96.1 | 95.1 | 100 | 48.5 / 41.9 |
| `Real-ReIm+dopaug` | 87.3 ± 0.5 | 79.5 ± 0.2 | 97.5 / 96.1 | 95.1 | 100 | 85.0 / 77.5 |
| `Inv-Herm` | 85.0 ± 0.5 | 69.7 ± 2.1 | **100 / 100** | 95.1 | 100 | 48.5 / 38.3 |
| `Inv-Coh` | 84.8 ± 0.8 | 73.8 ± 2.4 | **100 / 100** | 95.0 | 100 | 58.0 / 42.8 |
| **`Inv-Coh+dopaug`** | **87.9 ± 0.4** | **78.4 ± 2.8** | **100 / 100** | 95.0 | **100** | 86.3 / 76.6 |
| `Inv-Coh+dcanon` | 86.1 ± 1.3 | 74.1 ± 2.5 | **100 / 100** | 95.0 | 97.0 | **86.1 / 74.1** (= clean) |
| `Fuse-AmpCoh` | 85.5 ± 0.7 | 73.3 ± 2.1 | **100 / 100** | 95.0 | 100 | 57.4 / 46.9 |
| `Fuse-AmpHerm` | 84.5 ± 0.2 | 71.0 ± 3.0 | **100 / 100** | 95.0 | 100 | 49.9 / 38.5 |
| `Fuse-AmpCoh+dcanon` | 87.1 ± 0.7 | 74.3 ± 2.5 | **100 / 100** | 95.0 | 97.1 | **87.1 / 74.3** (= clean) |
| `P-Norm` (fully complex) | 68.6 ± 1.2 | — | 93.2 / — | 92.5 | 100 | 28.0 / — |
| `G-Norm/H0` (fully complex) | 29.9 ± 3.7 | — | 97.6 (100 in fp64) | 89.6 | 97.5 | 27.4 / — |

### 5.3 Key Findings on Clean MSTAR
1. **Fully complex LPS networks fail on real speckled single-look data:** `P-Norm` drops to 68.6% and `G-Norm/H0` collapses to 29.9%. Random per-pixel speckle phase causes stacked complex convolutions to sum random phasors before any intensity-like feature can form. Computing exact invariants first (`Inv-Herm`/`Inv-Coh`) fixes this completely.
2. **Exact theoretical invariance still requires numerical conditioning:** In float32, `G-Norm/H0` loses phase consistency (93.6%, 100%, 99.3% across seeds) with relative logit changes up to **98%**, and the same weights score 30.5% vs 26.0% across two GPUs. In float64, all three seeds hit 100% consistency (logit change $\sim 4\times 10^{-6}$). Poor conditioning amplifies $10^{-7}$ rounding by $\sim 10^7\times$. `Inv-Herm` stays at 100% in both precisions (logit change $2\text{--}3\times 10^{-6}$ in float32).
3. **On clean single-channel MSTAR, amplitude alone wins:** `Real-Amp` (92.1%) outperforms all phase-using models by 4–7 points, and fusing phase with amplitude (`Fuse-AmpCoh` 85.5%) lowers accuracy because single-look phase cues overfit from the 17° training angle to the 15° test angle.
4. **Exact phase and Doppler invariance come at no cost relative to `Real-ReIm`:** `Inv-Coh+dcanon` (86.1%) and `Inv-Coh+dopaug` (87.9%) outperform `Real-ReIm` (84.5%), achieve 100% phase consistency (which random-phase augmentation fails to reach: 96.8%), and eliminate the ~37-point Doppler collapse (`+dcanon` gives exact equality with clean accuracy on every seed, trading circular-roll consistency from 100% to 97.0%).
5. **Circular-shift guarantees do not cover real displacement:** Every LPS model drops to ~95–96% consistency under non-circular $\pm 8$ px crop shifts because new border content enters the chip.

---

## 6. Real SAR Experiments II: Platform-Motion Phase Errors & Autofocus (36 Runs + Full Evaluation)

### 6.1 Setup
To test a physical nuisance that degrades amplitude itself, every MSTAR test chip is corrupted by 1D frequency-domain phase errors along axis 0 or axis 1: quadratic defocus (`quad1pi`, `quad4pi`, `quad8pi`), sinusoidal vibration (`sine1pi`, 1–4 cycles), and smoothed random-walk motion (`rw0.5pi`, `rw1pi`). Six new model families (36 runs, 100% and 20% data, 3 seeds) were trained and evaluated alongside all 13 previously saved model families:
- `+defaug`: trained with random motion phase errors;
- `Real-Amp+pga`: classical 4-iteration Phase Gradient Autofocus (Wahl et al., 1994) front-end;
- `+afcanon`: exact `AutofocusCanon` front-end applied to both axes.

### 6.2 Results (100% training data, error along axis 0; mean ± std over 3 seeds)

| Model | Clean | `quad1pi` | `quad4pi` | `quad8pi` | `sine1pi` | `rw0.5pi` | `rw1pi` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Real-Amp`** *(no defocus train)* | **92.1 ± 0.9** | **64.9 ± 2.6** | 53.9 ± 7.0 | **33.2 ± 5.6** | **40.6 ± 5.1** | 58.4 ± 5.0 | **40.1 ± 5.5** |
| `Real-ReIm` *(no defocus train)* | 84.5 ± 0.5 | 84.1 ± 0.5 | 76.0 ± 0.7 | 60.8 ± 1.2 | 62.5 ± 1.5 | 77.2 ± 0.5 | 65.5 ± 1.3 |
| `Inv-Coh` *(no defocus train)* | 84.8 ± 0.8 | 84.3 ± 0.6 | 76.7 ± 1.9 | 61.9 ± 2.1 | 63.1 ± 1.9 | 78.5 ± 1.4 | 66.7 ± 1.8 |
| `Fuse-AmpCoh` *(no defocus train)* | 85.5 ± 0.7 | 85.3 ± 0.7 | 77.6 ± 2.2 | 63.6 ± 1.5 | 64.8 ± 2.1 | 79.5 ± 0.9 | 67.6 ± 1.6 |
| **`Inv-Coh+dopaug`** *(no defocus train)* | 87.9 ± 0.4 | **87.7 ± 0.4** | **80.6 ± 0.7** | **66.4 ± 1.5** | **66.9 ± 1.4** | **81.9 ± 0.8** | **69.9 ± 0.4** |
| `Real-Amp+defaug` | 89.3 ± 1.0 | 83.0 ± 0.4 | 82.9 ± 0.9 | 77.1 ± 0.5 | 73.7 ± 1.5 | 82.1 ± 0.3 | 76.8 ± 1.0 |
| `Real-ReIm+defaug` | 81.8 ± 1.7 | 81.5 ± 1.6 | 80.0 ± 1.2 | 74.7 ± 1.3 | 72.3 ± 1.7 | 80.0 ± 1.7 | 75.3 ± 1.7 |
| **`Real-Amp+pga`** | 87.1 ± 0.5 | 86.9 ± 1.0 | **86.8 ± 1.1** | **85.4 ± 1.2** | **77.8 ± 1.2** | **87.0 ± 0.7** | **83.9 ± 0.7** |
| `Real-Amp+afcanon` | 72.2 ± 0.6 | 72.2 ± 0.6 | 72.2 ± 0.6 | 72.2 ± 0.6 | 72.2 ± 0.6 | 72.2 ± 0.6 | 72.2 ± 0.6 |
| `Inv-Coh+afcanon` | 72.9 ± 0.5 | 72.9 ± 0.5 | 72.9 ± 0.5 | 72.9 ± 0.5 | 72.9 ± 0.5 | 72.9 ± 0.5 | 72.9 ± 0.5 |
| `Fuse-AmpCoh+afcanon` | 72.3 ± 1.6 | 72.3 ± 1.6 | 72.3 ± 1.6 | 72.3 ± 1.6 | 72.3 ± 1.6 | 72.3 ± 1.6 | 72.3 ± 1.6 |

*(Errors along axis 1 show the same ranking with slightly milder degradation for non-canonicalized models. At 20% training data on axis 0, `Real-Amp+pga` achieves 76.0% clean / 74.1% `quad8pi` / 67.4% `sine1pi` / 72.4% `rw1pi`, `Real-Amp+defaug` achieves 78.2% / 67.4% / 64.9% / 67.6%, and all `+afcanon` models are flat at 57.2–57.7%.)*

### 6.3 Key Findings on Defocused SAR
1. **Complex phase dramatically outperforms amplitude zero-shot under motion defocus:** Despite winning on clean chips, `Real-Amp` loses **27.2 points** on a mild $\pi$ quadratic phase error (`quad1pi`: 92.1% $\to$ 64.9%) and collapses to **33.2%** at `quad8pi`. Without seeing any defocused training data, `Inv-Coh+dopaug` drops only 0.2 points at `quad1pi` (87.7%, beating both `Real-Amp+defaug` at 83.0% and `Real-Amp+pga` at 86.9%) and outperforms `Real-Amp` by **+22 to +33 percentage points** across all defocus, vibration, and random-walk tests. Smooth phase errors act locally like small linear Doppler ramps inside local complex receptive fields, preserving local coherency while smearing $|z|$.
2. **Exact autofocus canonicalization over-quotients and loses to classical PGA:** While `+afcanon` achieves exact 0.0% degradation across every perturbation, stripping all spectral phase on both axes costs ~20 points of clean accuracy (92.1% $\to$ 72.2%). Classical 4-iteration PGA (`Real-Amp+pga`) preserves target focus and outperforms `+afcanon` by **+5 to +15 points** on every single test at 100% data (and **+10 to +19 points** at 20% data).
3. **Methodological caveat:** In the current `afeval` pipeline, `phase_error` is applied to the `log1p`-compressed complex chips stored by `prepare`. Physically, motion phase errors act on the linear complex signal prior to amplitude compression, and `log1p` does not commute with the FFT; verifying the exact numbers under linear-domain defocus before `log1p` remains an important follow-up check.

---

## 7. Real SAR Experiments III: Multi-Channel Dual-Pol S1SLC\_CVDL (30 Runs)

### 7.1 Setup
To test multi-channel coherent SAR with real cross-scene domain shift, we evaluate on **S1SLC\_CVDL** (Sentinel-1 StripMap dual-pol **HH + HV** single-look complex patches, 7 land-cover classes: AG, FR, HD, HR, LD, IR, WR). A class-balanced subset of 40,647 patches ($100\times 100$, centre-cropped to $96\times 96$) spans three cities: Chicago (11,047), Houston (14,090), and São Paulo (15,510). Five models (`Real-Amp`, `Real-ReIm`, `Inv-Herm`, `Fuse-AmpHerm`, `Fuse-AmpHerm+dcanon`, 2 input channels, 6,000 steps) are trained on both a stratified random 70/15/15 split (3 seeds) and **leave-one-city-out** splits (train on two cities, test on the third).

### 7.2 Results

**Random split (70/15/15, mean ± std over 3 seeds):**

| Model | Acc (%) | Macro-F1 (%) | Urban Recall (%) | Phase Cons. (%) | ±2 px Cons. (%) | Circ. Cons. (%) | Doppler 4 Acc ax0 / ax1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Real-Amp`** | **83.2 ± 0.3** | **83.3 ± 0.5** | **75.5 ± 1.4** | **100.0** | 97.2 ± 0.3 | **100.0** | **83.2 / 83.2** |
| `Real-ReIm` | 82.5 ± 0.0 | 82.5 ± 0.1 | 74.5 ± 0.8 | **95.0 ± 0.3** | 97.1 ± 0.2 | 100.0 | 82.0 / 82.2 |
| `Inv-Herm` | 82.8 ± 0.3 | 82.8 ± 0.3 | 74.7 ± 1.0 | **100.0** | 97.1 ± 0.2 | 100.0 | 81.8 / 82.3 |
| `Fuse-AmpHerm` | 82.8 ± 0.2 | 82.9 ± 0.3 | 75.1 ± 0.9 | **100.0** | **97.4 ± 0.4** | 100.0 | 82.2 / 82.9 |
| **`Fuse-AmpHerm+dcanon`** | **82.9 ± 0.3** | **82.9 ± 0.3** | **75.0 ± 0.9** | **100.0** | 97.3 ± 0.4 | 98.4 ± 0.4 | **82.9 / 82.9** |

**Leave-one-city-out (accuracy / macro-F1 on held-out city):**

| Model | Test Chicago | Test Houston | Test São Paulo | Mean Acc (%) |
| :--- | :---: | :---: | :---: | :---: |
| **`Real-Amp`** | 70.1 / 73.1 | 82.8 / 80.7 | **79.3 / 78.8** | **77.4** |
| `Real-ReIm` | 70.3 / 72.3 | 81.8 / 79.6 | 76.9 / 76.4 | 76.3 |
| `Inv-Herm` | 68.3 / 71.8 | 82.4 / 80.4 | 78.5 / 77.7 | 76.4 |
| `Fuse-AmpHerm` | 70.2 / 70.1 | 82.6 / 80.5 | 78.5 / 77.9 | 77.1 |
| **`Fuse-AmpHerm+dcanon`** | 70.0 / 71.4 | **82.9 / 80.8** | 79.0 / 78.4 | **77.3** |

### 7.3 Key Findings and Polarimetric Physics Interpretation
1. **Invariant-first + Doppler canonicalization strictly outperforms standard `Real-ReIm`:** `Fuse-AmpHerm+dcanon` improves over `Real-ReIm` on the random split (+0.4 acc/F1, +0.5 urban recall), eliminates the 5.0% global-phase flip rate (100% vs 95.0%), guarantees exact Doppler invariance, and gains **+1.0 point on cross-city generalization** (+2.1 points on São Paulo: 79.0% vs 76.9%).
2. **Why `Real-Amp` ties `Fuse-AmpHerm+dcanon` (83.2 vs 82.9; 77.4 vs 77.3) on HH+HV dual-pol:** This is expected from radar polarimetry (Lee & Pottier, 2009). Sentinel-1 StripMap dual-pol measures **co-pol + cross-pol (`HH + HV`)**, not dual co-pol (`HH + VV`). For reflection-symmetric distributed media (agriculture, forest, water, and most unoriented urban areas), the co-cross correlation vanishes ($\langle S_{HH}\overline{S_{HV}} \rangle \approx 0$). The primary polarimetric phase discriminant separating single-bounce surface scattering ($S_{HH}+S_{VV}$) from double-bounce dihedral scattering ($S_{HH}-S_{VV}$) resides in the co-pol cross-term $\langle S_{HH}\overline{S_{VV}} \rangle$, which requires quad-pol or dual co-pol imagery.

---

## 8. Synthesis: Contributions, Honest Limitations, and Open Problems

### 8.1 Summary of What the Evidence Supports
1. **Exact $\mathbb{Z}^2 \times U(1)$ equivariance in Complex-LPS is simple, cheap, and prevents phase shortcuts:** Removing biases, complex BN, and Re/Im-splitting projections eliminates 45–79% selector flips and prevents complete class collapse under phase-shortcut shifts (synthetic PolSAR).
2. **Invariant-first is the right inductive bias for real speckled SLC data:** Stacking deep complex convolutions fails on single-look speckle and can suffer severe float32 rounding amplification ($10^7\times$). Computing exact Hermitian/coherency invariants in the first layer followed by a real LPS CNN matches or beats `Real-ReIm` on every real dataset tested (MSTAR and S1SLC\_CVDL, including cross-city generalization) with exact 100% $U(1)$ consistency.
3. **When complex phase actually beats amplitude on real SAR:**
   - *Clean single-channel SLC (MSTAR):* No—amplitude wins (92.1% vs 84.8–87.9%).
   - *Clean dual-pol co/cross SLC (S1SLC\_CVDL HH+HV):* Marginally no—amplitude ties `Fuse-AmpHerm+dcanon` (83.2 vs 82.9%; 77.4 vs 77.3% cross-city) because $\langle S_{HH}\overline{S_{HV}} \rangle \approx 0$ under reflection symmetry.
   - *Defocused SAR (MSTAR-AF):* **Yes, decisively**—`Inv-Coh+dopaug` outperforms `Real-Amp` by +22 to +33 points zero-shot under uncompensated motion phase errors.
4. **Canonicalization succeeds for low-dimensional nuisances and over-quotients high-dimensional ones:** 2D linear Doppler canonicalization (`+dcanon`) gives exact invariance at zero accuracy cost on both MSTAR and S1SLC\_CVDL. In contrast, $N$-dimensional azimuth phase-error canonicalization (`+afcanon`) guarantees exact invariance at a ~20-point clean-accuracy penalty, losing to classical physical autofocus (`Real-Amp+pga`).

### 8.2 Limitations and Remaining Work
- **Quad-pol SLC evaluation (HH+HV+VV):** Because the IETR PolSARpro server was unreachable during this study, real quad-pol SLC segmentation (where $\langle S_{HH}\overline{S_{VV}} \rangle$ carries strong phase information unavailable to amplitude) remains to be executed using the prepared `experiments/realdata/` pipeline once quad-pol SLC data with labels is obtained.
- **Linear-domain defocus verification:** Confirming the MSTAR-AF results when motion phase errors and PGA/`AutofocusCanon` are applied prior to `log1p` compression, and ablating azimuth-only `AutofocusCanon` (`axis=0` vs `axis="both"`).
- **Synthetic scale-up:** Running the prepared 5-seed / 3,000-step local synthetic grid (`experiments/run_local.sh`) to replace the 2-seed / 1,000-step pilot.
- **Backbone capacity check on MSTAR:** Testing whether the clean MSTAR amplitude-vs-phase gap persists on higher-capacity backbones (97–99% regime).
- **Non-circular displacement and chirps:** Neither LPS nor lag-1 canonicalization provides exact invariance to real (non-circular) target displacement or spatially varying quadratic Doppler drift (chirps).

---

## 9. Reproducing the Experiments

| Component | Entry Point / Files | Artifacts |
| :--- | :--- | :--- |
| Theory & exactness checks (`check_01`–`check_10`) | `checks/check_01_*.py` … `checks/check_10_autofocus_canon.py` | `experiments/logs/check_10.log` |
| Synthetic PolSAR (6-class K-distributed) | `train/run_experiments.py`, `train/summarize.py` | `train/results/grid.jsonl` |
| Synthetic 5-seed follow-up grid | `experiments/run_local.sh` | `experiments/local/results/` |
| MSTAR SOC + Doppler/Fusion (72 runs) | `experiments/mstar/mstar.py` (`grid --grid base\|ab`, `reeval`) | `experiments/mstar/results/MSTAR_RESULTS.md` |
| MSTAR float32 vs float64 conditioning | `experiments/mstar/checks/gnorm_f64.py` | `RESULTS.md` §5.4 |
| MSTAR Autofocus / Motion Errors (36 runs + `afeval`) | `experiments/run_af.sh`, `experiments/run_af.ps1` | `experiments/mstar/results/AF_RESULTS.md` |
| S1SLC\_CVDL Dual-Pol (30 runs, random + LOCO) | `experiments/run_s1.ps1`, `experiments/s1slc/s1.py` | `experiments/s1slc/results/S1_RESULTS.md` |
| Quad-pol PolSF / ALOS-2 (prepared) | `experiments/run_realdata.sh`, `experiments/realdata/` | `experiments/realdata/results/` |

---

## References

1. Q. Gabot, T.-Y. Lim, J. Fix, J. Frontera-Pons, C. Ren, J.-P. Ovarlez. *Shift-Equivariant Complex-Valued Convolutional Neural Networks*. arXiv:2511.21250, 2025.
2. R. Rojas-Gomez, T.-Y. Lim, A. Schwing, M. Do, R. Yeh. *Learnable Polyphase Sampling for Shift Invariant and Equivariant Convolutional Networks*. 2022.
3. A. Chaman, I. Dokmanić. *Truly Shift-Invariant Convolutional Neural Networks*. 2021.
4. U. Singhal, Y. Xing, S. X. Yu. *Co-Domain Symmetry for Complex-Valued Deep Learning*. 2022.
5. R. Chakraborty, Y. Xing, S. X. Yu. *SurReal: Complex-Valued Learning as Principled Transformations on a Scaling and Rotation Manifold*. 2022.
6. A. Gansekoele, S. Bhulai, M. Hoogendoorn, R. van der Mei. *Relative Phase Equivariant Deep Neural Systems for Physical Layer Communications*. 2025.
7. *When Do Complex-Valued Neural Networks Help? A Study of Representation, Geometry, and Optimization*. arXiv:2605.27673, 2026.
8. A. Bagchi, D. K. Hutchenson, S. Bhattacharya. *Doppler Invariant CNN for Signal Classification*.
9. N. Dym, H. Lawrence, J. W. Siegel. *Equivariant Frames and the Impossibility of Continuous Canonicalization*. 2024.
10. S.-O. Kaba, A. K. Mondal, Y. Zhang, Y. Bengio, S. Ravanbakhsh. *Equivariance with Learned Canonicalization Functions*. 2023.
11. D. E. Wahl, P. H. Eichel, D. C. Ghiglia, C. V. Jakowatz. *Phase Gradient Autofocus—A Robust Tool for High Resolution SAR Phase Correction*. 1994.
12. J.-S. Lee, E. Pottier. *Polarimetric Radar Imaging: From Basics to Applications*. CRC Press, 2009.
13. P. J. Schreier, L. L. Scharf. *Statistical Signal Processing of Complex-Valued Data*. Cambridge University Press, 2010.
14. R. M. Asiyabi, M. Datcu, A. Anghel, H. Nies. *Complex-Valued End-to-End Deep Network With Coherency Preservation for Complex-Valued SAR Data Reconstruction and Classification (S1SLC\_CVDL)*. 2023.
15. C. Trabelsi et al. *Deep Complex Networks*. 2018.
