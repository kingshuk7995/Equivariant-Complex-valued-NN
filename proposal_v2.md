# Phase-Equivariant Polyphase Sampling for Complex-Valued CNNs

**Exact Z² × U(1) equivariance, complete invariant selectors, and Doppler canonicalization for PolSAR**

Course project proposal, Signal Processing for AI, IIT Kharagpur. Revision 2, 6 Nov 2026.

This revision follows a code-level and numerical plausibility check of revision 1 against the base paper and the authors' repository (`QuentinGABOT/Equivariant_CVNN`, commit `7033a4b`). The motivation, novelty claims, baselines and compute plan are rewritten. Two optional workstreams are added. Appendix A lists every change from revision 1.

---

## Abstract

Gabot et al. (arXiv 2511.21250) make complex-valued CNNs exactly equivariant to integer circular shifts using Learnable Polyphase Sampling (LPS). Coherent images have a second symmetry: a global phase rotation $z \mapsto e^{j\varphi}z$ does not change the scene. The base paper's own statistical model and evaluation metrics treat it as a nuisance. The released models are nevertheless not phase-equivariant. The symmetry is broken by:

- convolution biases,
- complex batch normalisation,
- complex-mean input normalisation,
- the PolyDec, MLP and MSoftmax projections,
- readout heads that reuse those projections.

We make the entire LPS pipeline exactly equivariant to $G = \mathbb{Z}^2 \times U(1)$ and prove it. We show by invariant theory that Hermitian products $y_c\,\bar y_d$ generate all phase invariants. Through the polarization identity, this makes the Hermitian selector the complete generalisation of the paper's Norm projection rather than a replacement for it.

Two further workstreams use the remaining time:

1. **Doppler canonicalization.** No non-trivial linear layer can commute with both translations and frequency shifts (modulations). A pulse-pair demodulation front-end, combined with U(1) equivariance, nevertheless yields exact invariance to grid modulations while keeping exact shift equivariance.
2. **Shift robustness beyond the integer grid.** Fractional (sub-pixel) and crop-based shift tests, plus a check of each dataset's spectral support.

Evaluation uses PolSF segmentation and San Francisco ALOS-2 reconstruction, with seeds, a circularity test against its finite-sample null, and a compute plan sized for one 8 GB GPU.

---

## 1. Background: what the base paper does

Strided convolution and pooling break shift equivariance because they always keep the same sampling grid. LPS chooses, per input, which polyphase component $\mathrm{Poly}_k(z)$ to keep. A selector scores each component. If the score is shift-invariant, the choice permutes under a shift, and downsampling (PD) and the up/down pair (PU∘PD) become exactly shift-equivariant (the paper's Claims 1–3).

**What the selector actually sees.** The selector is a small complex CNN followed by a C→R projection and a global mean:

$$
\text{logit}_k = \operatorname{mean}_{c,\mathbf n}\ \mathrm{proj}\big(\mathrm{DoubleConv}(\mathrm{Poly}_k z)\big)_{c,\mathbf n}.
$$

The projection therefore acts on *complex-convolution outputs*, not raw pixels. The options studied are Norm $|\cdot|$, PolyDec (a polynomial in Re and Im), an MLP on [Re, Im] and implicit Softmax variants.

Norm already depends on relative phase between channels and neighbouring pixels, because $|\sum w\,z|$ does. The paper's remark that Norm discards phase (§3.3.2) is true of the pointwise projection, not of what the selector computes overall.

**Reported results.** Every LPS variant reaches 100% circular-shift consistency (Cr.S). This holds on PolSF segmentation, ALOS-2 reconstruction and S1SLC_CVDL classification (Tables 1–3). The reported numbers are single runs.

---

## 2. The gap: global phase is a nuisance, but the pipeline is not invariant to it

### 2.1 Why phase is a nuisance

The absolute phase of a coherent tile depends on the sensor-to-target distance modulo the wavelength. Information lives in relative phases, between polarimetric channels and between neighbouring pixels. The base paper implicitly agrees in two places:

- Appendix D.2 models the Pauli vector as circular complex Gaussian, $\mathbf k \sim \mathcal{CN}(0,\mathbf T)$. The distribution of $e^{j\varphi}\mathbf k$ is identical.
- Every polarimetric metric used for reconstruction is phase-invariant. H–α is computed from $\mathbf T = \mathbf k\mathbf k^H$, the Cameron descriptor is a ratio, and the Krogager decomposition factors out $e^{j\varphi}$ (Eqs. 35–39).

### 2.2 Where the released code breaks the symmetry

Each row below was confirmed in the repository, and the toy measurements come from a numpy re-implementation of one LPS block. The percentages are polyphase-selection flip rates under random global phase rotation (288 trials per variant, random untrained weights).

| Component | Code fact | Toy flip rate |
| --- | --- | --- |
| Convolution | `bias=True` by default (`conv.py`), initialised to 0.01; also inside the selector's `DoubleConv` | 12% (bias alone, Norm selector) |
| Batch norm | `torchcvnn` complex `BatchNorm2d` (2×2 whitening, complex shift) | 45% (eval mode) |
| Projection | PolyDec, MLP, MSoftmax act on Re and Im separately | 65%, 60%, 79% |
| Input normalisation | `GlobalScalarNormalize` subtracts a complex mean | breaks unless the mean is 0 |
| Readout heads | Segmentation and classification heads reuse the selected C→R projection (`models.py:452, 488`) | final logits also non-invariant for PolyDec and MLP |
| modReLU, real LPF after PU, `logamplitude` transform | act on magnitude or are C-linear | equivariant (0%) |

**Key observation.** With a bias-free selector (as in the older `LPSLogitLayersV2` code path), LPS-Norm already has 0% flips; it is already a G-invariant selector. The problem is not mainly the projection. It is the surrounding pipeline. Revision 1 framed this wrongly.

---

## 3. Contributions

1. **C1 — End-to-end G-equivariant LPS.** A complex LPS network (backbone, selector, readout, input normalisation) that is exactly equivariant to $G = \mathbb Z^2 \times U(1)$, with proofs extending the base paper's Claims 1–3.
2. **C2 — Completeness of the selector.** An invariant-theoretic characterisation of phase-invariant selector projections. Via the polarization identity it shows Norm-type features are the generating degree-2 invariants. The Hermitian selector is their complete generalisation, plus a global branch that keeps non-circularity visible.
3. **C3 — A diagnostic of the base paper.** Where its models break phase symmetry, separating selector flips from readout sensitivity, plus a circularity measurement of the datasets against a finite-sample null.
4. **C4 — Doppler canonicalization (workstream B).** A no-go theorem for modulation-equivariant linear layers. A demodulation front-end that, with U(1) equivariance, gives exact invariance to grid modulations while preserving exact shift equivariance.
5. **C5 — Shift robustness beyond the integer grid (workstream C).** Fractional-shift and crop-shift consistency, and a spectral-support check of the post-upsampling low-pass filter.

**Relation to prior work.** Co-Domain Symmetry (Singhal, Xing and Yu, CVPR 2022) already uses a conjugate layer $z_1\bar z_2$ to obtain phase invariance in complex-valued classifiers. SurReal (Chakraborty, Xing and Yu) obtains complex-scaling invariance through manifold distances. **The Hermitian product as an invariant feature is therefore not new.** What is new here:

- exact $\mathbb Z^2 \times U(1)$ equivariance of *polyphase sampling* (PD and PU∘PD);
- a completeness argument for the *selector*;
- dense PolSAR tasks (segmentation, reconstruction);
- the circularity diagnostic;
- the Heisenberg-group view behind the Doppler front-end.

---

## 4. Method

### 4.1 The group

Shifts act on positions; phase acts on values. The two actions commute, so $G$ is a direct product and equivariance can be proved one factor at a time:

$$
(T_{\mathbf s}z)[\mathbf n] = z[\mathbf n+\mathbf s],\qquad (R_\varphi z)[\mathbf n] = e^{j\varphi}z[\mathbf n],\qquad T_{\mathbf s}R_\varphi = R_\varphi T_{\mathbf s}.
$$

### 4.2 Proposition 1 — phase-equivariant polyphase sampling

Let the selector logit be $f(\mathrm{Poly}_k(z))$ with $f$ shift-invariant (as in the base paper) and phase-invariant, $f(e^{j\varphi}y) = f(y)$. Since $\mathrm{Poly}_k(e^{j\varphi}z) = e^{j\varphi}\mathrm{Poly}_k(z)$, the selected index $k^*$ does not change under phase rotation. Hence

$$
\mathrm{PD}(e^{j\varphi}z) = e^{j\varphi}\,\mathrm{PD}(z),\qquad (\mathrm{PU}\circ\mathrm{PD})(e^{j\varphi}z) = e^{j\varphi}\,(\mathrm{PU}\circ\mathrm{PD})(z).
$$

With Claims 1–3, PD and PU∘PD are G-equivariant. At training time the Gumbel noise is independent of $z$, so this holds sample-wise.

*Status:* verified numerically (shift error 0, phase error ~1e-16, 0% flips for the full proposed design).

### 4.3 Implementation requirements

Every one of these is necessary. The plausibility check showed each failure mode numerically.

| Requirement | Why |
| --- | --- |
| Bias-free complex convolutions everywhere, **including the selector's `DoubleConv`** | A complex bias does not rotate with the input |
| Magnitude normalisation instead of complex BN: divide each channel by the RMS of $\lvert z\rvert$, real gain only | The 2×2 whitening and the complex shift break U(1) |
| Input normalisation by a real scale only; no complex-mean subtraction | A fixed complex offset breaks U(1) |
| **Circular** lag indexing (`roll`) inside each polyphase component for Hermitian lag features | Zero padding breaks shift equivariance (toy error 1.45) |
| Invariant readout heads: $\lvert\cdot\rvert$ features or a per-pixel Hermitian MLP for segmentation and classification; no readout for the autoencoder (its output rotates with the input) | The released heads reuse the non-invariant projection |
| modReLU, the real LPF after PU, complex max-pool by $\lvert z\rvert$ | Already equivariant; keep |

### 4.4 Proposition 2 — the generators of phase invariants

U(1) acts on $\mathbb C^n$ by $z \mapsto e^{j\varphi}z$. A monomial transforms as

$$
z^\alpha\bar z^\beta \mapsto e^{j\varphi(|\alpha|-|\beta|)}\,z^\alpha\bar z^\beta,
$$

so it is invariant iff $|\alpha| = |\beta|$. The Reynolds operator (averaging over U(1)) projects any polynomial onto these monomials, and each factors into products $z_i\bar z_j$. Hence the Hermitian Gram entries generate the ring of polynomial invariants.

The Gram map also separates orbits, and it is proper because $\|zz^H\|_F = \|z\|^2$:

$$
zz^H = ww^H \iff w = e^{j\varphi}z\ \text{for some}\ \varphi.
$$

**Corollary (universality, scoped).** $z \mapsto zz^H$ embeds $\mathbb C^n/U(1)$ homeomorphically into the Hermitian matrices. Therefore an MLP on Re and Im of the **full** Gram matrix approximates any continuous phase-invariant function on compact sets.

The layer actually used (low rank, a few local lags, global mean of pointwise MLP outputs) is a much smaller class. It is not universal over phase-invariant functions of a whole polyphase component. The corollary justifies the *per-location features*, not the full selector.

*Status:* T1–T6 of the check pass, including orbit separation and properness.

### 4.5 The selector family

**Polarization identity.** For any complex $a$ and $b$,

$$
a\,\bar b = \tfrac14\sum_{k=0}^{3} j^k\,\big|a + j^k b\big|^2 .
$$

So a Hermitian feature $(Ay)[\mathbf n]\,\overline{(By)[\mathbf n+\delta]}$ is a signed combination of four squared moduli of complex convolutions, with kernels $A + j^kB\circ\mathrm{shift}_\delta$. In words, **Hermitian projection = one more complex conv → $|\cdot|^2$ → signed linear map → MLP**. It extends LPS-Norm by learned signed combinations after the modulus. It is not a different idea.

We compare four selectors, all phase-invariant:

| Selector | Features per location | Role |
| --- | --- | --- |
| Norm (clean) | $\lvert y_c[\mathbf n]\rvert$ after bias-free convs | Strongest simple baseline; may already be enough |
| Norm² + linear | $\lvert K_i * y\rvert^2$, learned signed combination | Isolates "squared plus signed" |
| Hermitian | Re, Im of $(Ay)[\mathbf n]\,\overline{(By)[\mathbf n+\delta]}$ for $\delta \in \{(0,0),(1,0),(0,1)\}$, rank $r$ | Complete degree-2 generalisation |
| Hermitian + global branch | adds $\big\lvert \operatorname{mean}_{\mathbf n}\,(Ay)[\mathbf n]^2\big\rvert$ | Keeps tile-level non-circularity visible |

**Why the global branch.** Local lags with mean pooling are nearly blind to global non-circularity. In the check, two fields with identical local statistics but κ = 1.00 and κ = 0.13 gave pooled Hermitian features differing by only 2.4%. The global branch separated them (0.60 vs 0.08). It is phase-invariant, because $(e^{j\varphi})^2$ has modulus 1, and shift-invariant through the global mean.

### 4.6 Readout

- **Segmentation:** per-pixel invariant features (magnitudes, or the Hermitian features at zero lag), then a real 1×1 convolution and softmax.
- **Classification:** global pooling of the same features, then a real linear layer.
- **Reconstruction:** none; the autoencoder is phase-equivariant end to end, $\mathrm{AE}(e^{j\varphi}z) = e^{j\varphi}\mathrm{AE}(z)$.

---

## 5. Signal-processing interpretation (scoped)

### 5.1 Zero lag: coherency and Stokes parameters

At zero lag the features are entries of a local Hermitian matrix. On the input Pauli vector this is the single-look coherency matrix $\mathbf T = \mathbf k\mathbf k^H$, the standard PolSAR representation behind H–α.

For **dual-pol** data with Jones vector $E = (E_x, E_y)$, the same quotient gives the Stokes parameters (the sign convention for $S_3$ varies between textbooks):

$$
S_0 = |E_x|^2+|E_y|^2,\quad S_1 = |E_x|^2-|E_y|^2,\quad S_2 = 2\,\mathrm{Re}(E_x\bar E_y),\quad S_3 = 2\,\mathrm{Im}(E_x\bar E_y).
$$

Quotienting unit Jones vectors $S^3$ by global phase is the Hopf fibration $S^3 \to S^2$, whose base is the Poincaré sphere. For 3-channel Pauli data the quotient of $S^5$ is $\mathbb{CP}^2$, not $S^2$, so the Hopf picture applies to dual-pol data only (e.g. S1SLC_CVDL).

### 5.2 Non-zero lag: the pulse-pair estimator

The pooled lag-1 product is the autocorrelation $\hat R(\delta) = \sum_{\mathbf n} z[\mathbf n]\,\overline{z[\mathbf n+\delta]}$, and $\hat\omega_\delta = -\arg\hat R(\delta)$ is the correlation (pulse-pair) estimator of local frequency. Three caveats apply:

- The reading is literal only at the **first** sampling layer on near-raw data. Deeper layers see learned features.
- Inside the selector, lag 1 on a polyphase component is lag 2 on the parent grid. The estimate aliases for $|\omega| > \pi/2$ (e.g. a true 2.0 reads as −1.14).
- $\hat R$ is invariant to global phase but **not** to a phase ramp: a ramp of 0.3 rad per sample shifts $\hat\omega$ by 0.3. That is correct behaviour for an estimator, but it means residual Doppler is a nuisance the U(1) symmetry does not cover. Workstream B addresses it.

### 5.3 Circularity

The circularity coefficient is phase-invariant and lies in [0, 1]:

$$
\kappa = \frac{|E[z^2]|}{E[|z|^2]} .
$$

Under the base paper's circular-Gaussian model, the sufficient statistic is the sample covariance, exactly the zero-lag Hermitian features. Noncircularity has been reported for man-made targets in SAR, so the model need not hold.

Phase invariance in principle loses nothing even then, because $|E[z^2]|^2$ is a degree-(2,2) invariant. The global branch in §4.5 makes sure the architecture can actually see it.

**Finite-sample null.** For a perfectly circular tile, the estimate $\hat\kappa$ is not zero. Its typical size is $\sqrt{\pi/(2N_{\text{eff}})}$:

| Case | Floor |
| --- | --- |
| 64×64 white tile | about 0.020 |
| 2× oversampled | about 0.039 |
| 4× oversampled | about 0.080 |
| 200-pixel class region | about 0.088 |

SLC data is usually oversampled, so $N_{\text{eff}} < 4096$. Measured values are judged against random-phase surrogates per tile, not against zero.

---

## 6. Workstream B — Doppler canonicalization

### 6.1 Motivation

Residual Doppler or frequency offsets appear in SLC data as linear phase ramps, i.e. **modulations** $(M_k z)[n] = e^{2\pi j kn/N}z[n]$. Two examples are a non-zero azimuth Doppler centroid and its drift within Sentinel-1 TOPS bursts. Like global phase, the absolute spectral position of a tile is set by acquisition geometry and processing, not by the scene class. A model that is exactly shift-equivariant may still be sensitive to it.

### 6.2 The Heisenberg structure

On $\mathbb Z_N$ (one axis, circular), translations and modulations do not commute; their commutator is a global phase:

$$
T_s M_k = e^{2\pi j ks/N}\,M_k T_s .
$$

Together with U(1), they generate the finite Heisenberg group, whose centre is exactly the global phase group. The base paper handles translations. This proposal adds the centre. Modulations are the remaining generator.

### 6.3 Proposition 3 — no-go for modulation-equivariant linear layers

Let $L: \mathbb C^N \to \mathbb C^N$ be linear and commute with all $T_s$ and all $M_k$. Then $L = cI$. For $C$ channels, $L = I_N \otimes A$, i.e. only channel mixing (a 1×1 convolution).

*Proof sketch.* Commuting with $T_s$ makes $L$ circulant, hence diagonal in the Fourier basis. $M_k$ cyclically permutes Fourier coefficients, so commuting with it forces all diagonal entries to be equal. (Equivalently, the Heisenberg representation is irreducible; Schur's lemma.) $\square$

So a CNN with non-trivial spatial kernels cannot be modulation-equivariant. Equivariance by architecture is impossible; we canonicalize instead.

### 6.4 Proposition 4 — canonicalization composes with U(1) equivariance

Along the chosen axis (azimuth by default), define the circular, channel-summed lag-1 autocorrelation, the quantized frequency estimate and the demodulated input:

$$
\hat R(z) = \sum_c\sum_n z_c[n]\,\overline{z_c[(n+1)\bmod N]},\qquad \tilde k(z) = \operatorname{round}\!\Big(\tfrac{N}{2\pi}\big(-\arg\hat R(z)\big)\Big),\qquad \mathcal C(z)[n] = e^{-2\pi j\,\tilde k(z)\,n/N}\,z[n].
$$

Quantization keeps the demodulated signal N-periodic, so circular structure is preserved. Then:

1. $\hat R$ is invariant to circular shifts, and $\hat R(M_k z) = e^{-2\pi jk/N}\hat R(z)$. Hence $\tilde k(M_k z) = \tilde k(z) + k$ (mod N), away from rounding ties.
2. Substituting gives

$$
\mathcal C(T_s M_k z) = e^{2\pi j (k+\tilde k(z))s/N}\;T_s\,\mathcal C(z).
$$

So after canonicalization, a modulation disappears and a shift becomes a shift **times a global phase**.

3. If $F$ is $\mathbb Z^2 \times U(1)$-equivariant with an invariant readout, then $F\circ\mathcal C$ is exactly shift-equivariant and exactly invariant to grid modulations. The U(1) equivariance from C1 is precisely what absorbs the Heisenberg commutator.

For an autoencoder, re-modulate the output by $e^{+2\pi j\tilde k n/N}$ to obtain full equivariance.

**Unifying view.** LPS itself is a canonicalization: it picks a coset representative of the sampling lattice. The Doppler front-end canonicalizes modulations. U(1) is handled by architecture, because it is the one factor where a continuous equivariant design exists.

### 6.5 Caveats

- **Discontinuity is unavoidable.** $\tilde k$ jumps at rounding boundaries (real codimension 1) and is undefined where $\hat R = 0$. A $\mathbb Z_N$-equivariant map into $\mathbb Z_N$ cannot be continuous on a connected domain. This is the same kind of discontinuity LPS already has, and Dym, Lawrence and Siegel (ICML 2024) show it is generic for canonicalization. Report flip rates near ties.
- **Off-grid offsets.** Invariance is exact only for grid modulations ($2\pi/N$ steps). Off-grid offsets leave a residual of at most $\pi/N$.
- **It may remove information.** If the spectral centroid correlates with class (e.g. moving targets), canonicalization removes that cue. E4 tests whether the centroid carries label information.

---

## 7. Workstream C — shifts beyond the integer circular grid

- **Fractional shifts.** SLC data is band-limited, and interferometric coregistration routinely resamples it by sub-pixel offsets, so the test is physically meaningful. Implement the shift as an exact FFT phase ramp with $\boldsymbol\tau \in \{0.25, 0.5\}^2$, and report a fractional Cr.S. In comparable real-valued experiments (Michaeli et al., CVPR 2023, Table 2), APS kept 82.11% clean accuracy but fell to 79.68% worst-case accuracy over half-pixel translations. Expect LPS variants to degrade similarly.
- **Spectral support.** Compute each dataset's mean 2D power spectrum. If the centroid $\omega_0$ is off-centre, the real symmetric low-pass filter after PU cuts signal. Then test a complex-modulated filter $h[n]\,e^{j\omega_0 n}$, which stays C-linear and hence phase-equivariant. If workstream B is active, the canonicalized input is already centred.
- **Crop-based shifts.** Real images are not circular. Since tiles are cut from one large scene, shift the crop window by k pixels and measure consistency on the overlap.

---

## 8. Experimental plan

### 8.1 Datasets

| Dataset | Task | Size (paper) | Paper training cost (A100) | Role |
| --- | --- | --- | --- | --- |
| San Francisco ALOS-2 | Reconstruction | 44,478 tiles of 64×64 from the full 22,608×8,080 image | 22 s/epoch × 50 epochs ≈ 0.3 h per run | **Main ablation bed** (cheap) |
| PolSF | Segmentation, 6 classes | stated 3,397 tiles of 64×64 | 38 s/epoch × 500 epochs ≈ 5.3 h per run | Main results, reduced grid |
| S1SLC_CVDL | Classification, 7 classes, dual-pol | 276,571 tiles | about 32.5 min/epoch × 100 epochs | Optional class-balanced subset; dual-pol makes the Hopf/Stokes reading literal |

**Data note.** The paper derives PolSF tiles from a 4200×2000 crop, which holds at most 2,015 non-overlapping 64×64 tiles, not 3,397. Check the data loader (overlap or a different crop) before reproducing.

**Config note.** The repo config `polsf_cvnn_poly_lps.yml` uses weight decay 0.005 and initial Gumbel τ = 10. The paper states 5e-4 and 1e-5. Pin and report the config actually used.

### 8.2 Models

1. Base paper as released: LPS-Norm, LPS-PolyDec, LPS-MLP, APS, LPF (CVNN).
2. **Clean LPS-Norm:** G-equivariant backbone and selector, Norm projection, invariant head. *The most important new baseline.*
3. Ours: clean backbone with Norm²+linear, Hermitian, and Hermitian+global selectors.
4. Ours with the released (non-invariant) backbone: isolates the selector's effect.
5. Base LPS-Norm with random global-phase augmentation: learned versus built-in invariance.
6. Workstream B: each of 2–3 plus the Doppler front-end.

### 8.3 Metrics

- **Task:** OA and F1 for segmentation; MSE, H–α and Cameron agreement for reconstruction.
- **Cr.S:** as in the base paper (integer circular shifts).
- **Ph.S (new):** under $e^{j\varphi}$, with $\varphi \in \{\pi/4, \pi/2, \pi, 2\}$. Report the **count of selection flips** and of changed pixel labels, plus the relative equivariance error for the autoencoder. Evaluate in float64, or report counts. In float32, logit noise under rotation reaches 6e-5 while top-2 gaps can be as small as 1e-6, so rare flips are possible even for exact models. Rotations by π/2 and π are exact in floating point.
- **Md.S (new, workstream B):** consistency under random grid modulations $k \in \{\pm1, \pm2, \pm4\}$ along azimuth.
- **Fractional Cr.S and crop Cr.S** (workstream C).
- Parameters and inference time, as in the paper's Tables 4–6.

All reported configurations use **3 seeds** (2 for E3), as mean ± std. The paper's single-run gaps between projections are large for a component that only picks one of four grid offsets per layer.

### 8.4 Experiments

| ID | Question | Setup | Expected result |
| --- | --- | --- | --- |
| E0 | Where do the released models break phase symmetry, and are the data circular? | Released models (pinned code version). Ph.S with **selector flips and head sensitivity measured separately**. κ̂ per class and channel vs random-phase surrogates. Mean 2D spectra and per-tile Doppler estimates. | Non-zero sensitivity for **all** released LPS variants, Norm included (bias, BN). κ̂ indistinguishable from the null for natural classes; possibly above it for urban classes. |
| E1 | Does exact G-equivariance cost or gain accuracy, and does the selector matter? | Models 1–5 on ALOS-2 (full grid) and PolSF (reduced grid, §9) | Ph.S flips = 0 (float64) for all clean models. Clean LPS-Norm close to Hermitian; both at or above the released models. |
| E2 | Does built-in invariance improve data efficiency? | 10/25/50/100% of PolSF training tiles; clean model vs phase augmentation | Largest gap at 10–25% |
| E3 | Which selector features matter? | Norm, Norm²+linear, Hermitian (rank r ∈ {4, 8, 16}, lags on/off), Hermitian+global; mainly on ALOS-2 | Small differences; the global branch matters only where κ̂ exceeds the null |
| E4 | Is Doppler a nuisance the models are sensitive to, and does canonicalization fix it? | Md.S for all models. Train with and without the front-end. **Real distribution shift:** train on tiles with estimated centroid below the median, test above. Tie and flip rates for $\tilde k$. | Released models sensitive to modulation; canonicalized models invariant at no accuracy cost; better on the centroid-split test |
| E5 | How much equivariance survives sub-pixel and non-circular shifts? | Fractional Cr.S (τ = 0.25, 0.5), crop Cr.S, modulated LPF if the spectra are off-centre | All LPS variants below 100% on fractional shifts; degradation quantified |

E0 needs only the reproduced models, so it gives a reportable result early. Either outcome is informative. If the released models flip under phase rotation, they rely on a nuisance. If they don't, invariance is free.

---

## 9. Compute plan

The check's estimate for revision 1's full grid was about 217 A100-hours on PolSF plus 11 on ALOS-2. With the assumed 3–6× slowdown of an 8 GB consumer GPU relative to an A100, that is 680–1,370 GPU-hours. That is not feasible as written, so the grid is restructured.

1. **Convergence first.** One PolSF run of the released LPS-Norm, logging validation F1 every 10 epochs, to set an epoch cap. About 2,378 training tiles probably do not need 500 epochs. Budgeting assumes a cap of about 150 epochs (≈ 1.6 A100-h per run).
2. **ALOS-2 is the ablation bed.** It is about 16× cheaper per run, so all of E3 and most of E4 run there.
3. **PolSF gets a reduced grid.** E1 uses 5 configurations × 3 seeds: released Norm, released PolyDec, clean Norm, clean Hermitian+global, phase-augmentation. E2 uses 2 models × 3 fractions × 3 seeds, which is cheaper because the training sets are smaller.

| Block | Runs | A100-h (approx.) | Local GPU-h at 3–6× |
| --- | --- | --- | --- |
| Convergence run (PolSF) | 1 | 5.3 | 16–32 |
| E1 PolSF | 15 | 24 | 72–144 |
| E1 + E3 + E4 ALOS-2 | about 60 | 18 | 54–108 |
| E2 PolSF | 18 | about 8 | 24–48 |
| E4 PolSF (front-end on 2 models) | 6 | 10 | 30–60 |
| **Total** | | **about 65** | **about 200–390** |

At roughly 200–390 GPU-hours spread across 10–12 weeks, the plan fits one GPU running most nights, with Colab used for overflow. All slowdown factors are assumptions; measure the real per-epoch time in the first week and resize the grid.

---

## 10. Risks and fallbacks

| Risk | Likelihood | Fallback |
| --- | --- | --- |
| Compute overruns | **High** | Lower the PolSF epoch cap; move more of E1 to ALOS-2; use 2 seeds where differences are large |
| Clean LPS-Norm matches the Hermitian selector | Medium–high | Report it: "the fix is the pipeline, not the projection" is a clean, useful finding; C2 remains a theory contribution |
| Accuracy differences within seed noise | Medium | Report exact equivariance at no cost, plus E0 and E4 diagnostics |
| Magnitude normalisation destabilises training | Medium | Phase-equivariant variant of complex BN (rotate-normalise-rotate back); or keep BN in the backbone only and report the partial guarantee |
| Cannot reproduce the paper's numbers | Medium | Pin the code version that matches; document deviations (tile count, config) |
| Doppler estimate unstable on low-coherence tiles ($\hat R \approx 0$) | Medium | Report tie and flip rates; fall back to a soft weighted frame over neighbouring $\tilde k$ (Dym et al.) |

---

## 11. Work plan

The work plan assumes about 12 weeks; scale the weeks to the actual deadline. The three workstreams can be split across team members after phase 2.

| Phase | Weeks | Work | Gate |
| --- | --- | --- | --- |
| 0. Reproduce | 1–2 | Pin the code version and config. Reproduce ALOS-2; one PolSF convergence run. Measure local per-epoch times. | Released numbers matched within noise; epoch cap fixed |
| 1. Diagnose (E0) | 2–3 | Ph.S (selector vs head), κ̂ with surrogates, spectra, per-tile Doppler estimates | E0 table and plots |
| 2. Build | 3–5 | Clean backbone, selectors, invariant heads; float64 unit tests for shift, phase and modulation; write the proofs of Props 1–4 | All exactness tests pass |
| 3. Core runs (E1–E3) | 5–9 | ALOS-2 full grid; PolSF reduced grid; data-efficiency sweep | Results tables with mean ± std |
| 3B. Doppler (E4) | 6–9, in parallel | Front-end, Md.S, centroid-split test | E4 table |
| 3C. Shifts (E5) | 7–9, in parallel | Fractional and crop Cr.S; spectral-support filter if needed | E5 table |
| 4. Write-up | 10–12 | Report with proofs, slides, cleaned code | Submission |

---

## 12. References

1. Q. Gabot, T.-Y. Lim, J. Fix, J. Frontera-Pons, C. Ren, J.-P. Ovarlez. Shift-Equivariant Complex-Valued Convolutional Neural Networks. arXiv:2511.21250, 2025. Code: github.com/QuentinGABOT/Equivariant_CVNN.
2. R. Rojas-Gomez, T.-Y. Lim, A. Schwing, M. Do, R. Yeh. Learnable Polyphase Sampling for Shift Invariant and Equivariant Convolutional Networks. NeurIPS 2022.
3. A. Chaman, I. Dokmanić. Truly Shift-Invariant Convolutional Neural Networks. CVPR 2021.
4. U. Singhal, Y. Xing, S. X. Yu. Co-Domain Symmetry for Complex-Valued Deep Learning. CVPR 2022.
5. R. Chakraborty, Y. Xing, S. X. Yu. SurReal: Complex-Valued Learning as Principled Transformations on a Scaling and Rotation Manifold. IEEE TNNLS, 2022 (venue to confirm).
6. J. Xu, H. Kim, T. Rainforth, Y. W. Teh. Group Equivariant Subsampling. NeurIPS 2021.
7. H. Michaeli, T. Michaeli, D. Soudry. Alias-Free Convnets: Fractional Shift Invariance via Polynomial Activations. CVPR 2023.
8. N. Dym, H. Lawrence, J. W. Siegel. Equivariant Frames and the Impossibility of Continuous Canonicalization. ICML 2024.
9. S.-O. Kaba, A. K. Mondal, Y. Zhang, Y. Bengio, S. Ravanbakhsh. Equivariance with Learned Canonicalization Functions. ICML 2023.
10. P. J. Schreier, L. L. Scharf. Statistical Signal Processing of Complex-Valued Data: The Theory of Improper and Noncircular Signals. Cambridge University Press, 2010.
11. K. El-Darymli et al. Work on linearity and circularity of single-channel complex SAR imagery (full title to confirm).
12. Adaptive Ship Detection for Single-Look Complex SAR Images Based on SVWIE-Noncircularity Decomposition. Sensors 18(10):3293, 2018.
13. C. Trabelsi et al. Deep Complex Networks. ICLR 2018.
14. J.-S. Lee, E. Pottier. Polarimetric Radar Imaging: From Basics to Applications. CRC Press, 2009.

---

## Appendix A — Changes from revision 1

| Area | Revision 1 | Revision 2 |
| --- | --- | --- |
| Gap | "Norm keeps only $\lvert z\rvert$ and loses relative phase" | Norm acts on conv outputs and is already invariant with bias-free convs. The symmetry is broken by biases, BN, input normalisation, PolyDec/MLP/MSoftmax and the readout heads |
| Hermitian selector | Presented as the missing projection | Presented as the complete generalisation of Norm (polarization identity); clean LPS-Norm added as the key baseline |
| Novelty | Implied the Hermitian feature was new | CDS conjugate layer and SurReal cited; novelty narrowed to polyphase sampling, selector completeness, dense tasks, diagnostics and the Heisenberg view |
| Universality | "Answers the open question" | Scoped to per-location Gram features; global non-circularity branch added |
| Implementation | Backbone table only | Explicit requirements: circular lags, selector `DoubleConv` bias-free, real-scale input normalisation, invariant heads |
| SP interpretation | Pulse-pair and Hopf stated generally | Pulse-pair literal at the first layer only, aliasing and ramp caveats; Hopf for dual-pol only ($\mathbb{CP}^2$ for Pauli) |
| Circularity | "κ near 0" expected | Judged against the $\sqrt{\pi/(2N_{\text{eff}})}$ floor with surrogates |
| Ph.S | "Exactly perfect" | Flip counts, float64 evaluation |
| E0 | PolyDec and MLP expected sensitive | All released variants expected sensitive; selector and head measured separately |
| Citations | Michaeli figures described as accuracy on a half-pixel grid; "conclusion" cited for the Norm remark | Worst-case accuracy over half-pixel translations; §3.3.2 cited |
| Data | PolSF count taken at face value | Tile-count inconsistency and config mismatch flagged |
| Compute | Risk "Medium" | Risk "High"; convergence-first, ALOS-2 as ablation bed, reduced PolSF grid, about 65 A100-h |
| Scope | Fractional shifts optional | New workstream B (Doppler canonicalization, Props 3–4); workstream C promoted to a planned experiment |
