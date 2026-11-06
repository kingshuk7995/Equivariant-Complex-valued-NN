# Phase-Equivariant Polyphase Sampling for Complex-Valued CNNs

**Exact Z² × U(1) equivariance, complete invariant selectors, and Doppler canonicalization for PolSAR**

Course project proposal, Signal Processing for AI, IIT Kharagpur. Revision 3, 6 Nov 2026.

Revision 3 applies the part-by-part check of revision 2 (`PROPOSAL_V2_CHECK.md`, cards V01–V25). It also folds in the synthetic training pilot (`train/TRAINING_RESULTS.md`, 32 runs) and the numerical check of workstream B (`checks/check_07_doppler_canonicalization.py`). Appendix C maps every check card to the change made. Where this revision deliberately departs from a check's recommendation, Appendix C says so and why.

---

## Abstract

Gabot et al. (arXiv 2511.21250) make complex-valued CNNs exactly equivariant to integer circular shifts using Learnable Polyphase Sampling (LPS). Coherent images have a second symmetry: a global phase rotation $z \mapsto e^{j\varphi}z$ does not change the scene. The base paper's own statistical model and evaluation metrics treat it as a nuisance. The released models are nevertheless not phase-equivariant. The symmetry is broken by:

- convolution biases,
- complex batch normalisation,
- complex-mean input normalisation,
- the PolyDec, MLP and MSoftmax projections,
- readout heads that reuse those projections.

We make the entire LPS pipeline exactly equivariant to $G = \mathbb{Z}^2 \times U(1)$ and prove it. We show by invariant theory that Hermitian products $y_c\,\bar y_d$ generate all phase invariants. Through the polarization identity, this makes the Hermitian projection the complete generalisation of the paper's Norm projection rather than a replacement for it.

We treat the selector and the readout head as separate design factors. A synthetic pilot suggests the head matters more than the selector.

Two further workstreams use the remaining time:

1. **Doppler canonicalization.** No non-trivial linear layer can commute with both translations and frequency shifts (modulations). A pulse-pair demodulation front-end, combined with U(1) equivariance, nevertheless yields exact invariance to grid modulations along each image axis while keeping exact circular-shift equivariance. It comes with a coherence gate for tiles where the frequency estimate is unstable.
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

**Reported results.** Every LPS variant reaches 100% circular-shift consistency (Cr.S). This holds on PolSF segmentation, ALOS-2 reconstruction and S1SLC_CVDL classification (Tables 1–3). The tables report single runs, with no ± values.

---

## 2. The gap: global phase is a nuisance, but the pipeline is not invariant to it

### 2.1 Why phase is a nuisance

The absolute phase of a coherent tile depends on the sensor-to-target distance modulo the wavelength. Information lives in relative phases, between polarimetric channels and between neighbouring pixels. The base paper implicitly agrees in two places:

- Appendix D.2 models the Pauli vector as circular complex Gaussian, $\mathbf k \sim \mathcal{CN}(0,\mathbf T)$. The distribution of $e^{j\varphi}\mathbf k$ is identical.
- Every polarimetric metric used for reconstruction is phase-invariant. H–α is computed from $\mathbf T = \mathbf k\mathbf k^H$, the Cameron descriptor is a ratio, and the Krogager decomposition factors out $e^{j\varphi}$ (Eqs. 35–39).

### 2.2 Where the released code breaks the symmetry

Each row below was confirmed in the repository, and the toy measurements come from a numpy re-implementation of one LPS block. The percentages are polyphase-selection flip rates under random global phase rotation (6 models × 12 inputs × 4 phases = 288 trials per variant, random untrained weights).

| Component | Code fact | Toy flip rate |
| --- | --- | --- |
| Convolution | `bias=True` by default (`conv.py`), initialised to 0.01; also inside the selector's `DoubleConv` | 12% (bias alone, Norm selector) |
| Batch norm | `torchcvnn` complex `BatchNorm2d` (2×2 whitening, complex shift) | 45% (eval mode, Hermitian selector) |
| Projection | PolyDec, MLP, MSoftmax act on Re and Im separately | 65%, 60%, 79% |
| Input normalisation | `GlobalScalarNormalize` subtracts a complex mean | breaks unless the mean is 0 |
| Readout heads | Segmentation and classification heads reuse the selected C→R projection (`models.py:452, 488`) | final logits also non-invariant for PolyDec and MLP |
| modReLU, real LPF after PU, `logamplitude` transform | act on magnitude or are C-linear | equivariant (0%) |

**Key observation.** With a bias-free selector, LPS-Norm already has 0% flips; it is already a G-invariant selector. The bias-free version is the stale `build/lib` copy of `LPSLogitLayersV2`; the current `src` version adds biases and BN. So the problem is not mainly the projection. It is the surrounding pipeline.

---

## 3. Contributions

1. **C1 — End-to-end G-equivariant LPS.** A complex LPS network (backbone, selector, readout, input normalisation) that is exactly equivariant to $G = \mathbb Z^2 \times U(1)$, with proofs extending the base paper's Claims 1–3.
2. **C2 — Completeness of the selector and head features.** An invariant-theoretic characterisation of phase-invariant projections. Via the polarization identity it shows Norm-type features are the generating degree-2 invariants and the Hermitian projection is their complete generalisation. A global branch keeps non-circularity visible. Selector and head are treated as **separate** design factors.
3. **C3 — A diagnostic of the base paper.** Where its models break phase symmetry, separating selector flips from readout sensitivity, plus a circularity measurement of the datasets against a finite-sample null. The two are linked by a testable prediction (E0).
4. **C4 — Doppler canonicalization (workstream B).** A no-go theorem for modulation-equivariant linear layers. A gated demodulation front-end that, with U(1) equivariance, gives exact invariance to grid modulations along each axis while preserving exact circular-shift equivariance.
5. **C5 — Shift robustness beyond the integer grid (workstream C).** Fractional-shift and crop-shift consistency, and a spectral-support check of the post-upsampling low-pass filter.

**Relation to prior work.** Co-Domain Symmetry (Singhal, Xing and Yu, CVPR 2022) already uses a conjugate layer $z_1\bar z_2$ to obtain phase invariance in complex-valued classifiers. SurReal (Chakraborty, Xing and Yu, IEEE TNNLS 2022) builds layers equivariant and invariant to complex scaling on a manifold. **The Hermitian product as an invariant feature is therefore not new.** What is new here:

- exact $\mathbb Z^2 \times U(1)$ equivariance of *polyphase sampling* (PD and PU∘PD);
- a completeness argument for the selector and head features;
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

*Status:* verified numerically (shift error 0, median phase error 2.3e-16, 0% flips for the full proposed design).

### 4.3 Implementation requirements

Every one of these is necessary. The plausibility check showed each failure mode numerically, and the pilot's G-backbone built to this list had Ph.S = 100.0% in all 18 runs.

| Requirement | Why |
| --- | --- |
| Bias-free complex convolutions everywhere, **including the selector's `DoubleConv`** | A complex bias does not rotate with the input |
| Magnitude normalisation instead of complex BN: divide each channel by the RMS of $\lvert z\rvert$, real gain only | The 2×2 whitening and the complex shift break U(1) |
| Input normalisation by a real scale only; no complex-mean subtraction | A fixed complex offset breaks U(1) |
| **Circular** lag indexing (`roll`) inside each polyphase component for any Hermitian lag features | Zero padding breaks shift equivariance (toy error 1.45) |
| Invariant readout heads for segmentation and classification (§4.6); no readout for the autoencoder, whose output rotates with the input | The released heads reuse the non-invariant projection |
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

The layers actually used (low rank, few or no lags, global mean of pointwise MLP outputs) form a much smaller class. They are not universal over phase-invariant functions of a whole polyphase component. The corollary justifies the *per-location features*, not the full selector.

*Status:* T1–T6 of the check pass, including orbit separation and properness.

### 4.5 Projection family (used in both selector and head)

**Polarization identity.** For any complex $a$ and $b$,

$$
a\,\bar b = \tfrac14\sum_{k=0}^{3} j^k\,\big|a + j^k b\big|^2 .
$$

So a Hermitian feature $(Ay)[\mathbf n]\,\overline{(By)[\mathbf n+\delta]}$ is a signed combination of four squared moduli of complex convolutions, with kernels $A + j^kB\circ\mathrm{shift}_\delta$. In words, **Hermitian projection = one more complex conv → $|\cdot|^2$ → signed linear map → MLP**.

**Consequence for the ablation.** At matched kernels, "Norm² + linear" and "Hermitian" span *the same* function class. Comparing them tests **parametrisation and optimisation**, not information content. The comparison is still worth running, because the pilot shows optimisation differences are real: one of two Hermitian-selector seeds stalled at loss 0.30 (Appendix B).

| Projection | Features per location | Role |
| --- | --- | --- |
| Norm (clean) | $\lvert y_c[\mathbf n]\rvert$ after bias-free convs | Strongest simple baseline |
| Norm² + linear | $\lvert K_i * y\rvert^2$, learned signed combination | Same class as Hermitian, different parametrisation |
| Hermitian (zero lag, default) | Re, Im of $(Ay)[\mathbf n]\,\overline{(By)[\mathbf n]}$, rank $r$ | Coherency-type features; the default |
| Hermitian + lags | adds $\delta \in \{(1,0),(0,1)\}$, circular | Ablation only (the pilot comparison is inconclusive; Appendix B) |
| + global branch | adds $\big\lvert \operatorname{mean}_{\mathbf n}\,(Ay)[\mathbf n]^2\big\rvert$ | Keeps tile-level non-circularity visible |

**Why the global branch.** Local features with mean pooling are nearly blind to global non-circularity. In the check, two fields with identical local statistics but κ = 1.00 and κ = 0.13 gave pooled Hermitian features differing by only 2.4%. The global branch separated them (0.60 vs 0.08). It is phase-invariant, because $(e^{j\varphi})^2$ has modulus 1, and shift-invariant through the global mean.

### 4.6 Readout

The head is an **explicit design factor**, varied independently of the selector:

- **Norm head:** per-pixel magnitudes → real 1×1 convolution → softmax.
- **Hermitian head:** per-pixel zero-lag Hermitian features (rank $r$) → real 1×1 convolution → softmax.
- **Classification:** global pooling of the same features → real linear layer.
- **Reconstruction:** none; the autoencoder is phase-equivariant end to end, $\mathrm{AE}(e^{j\varphi}z) = e^{j\varphi}\mathrm{AE}(z)$.

In the synthetic pilot, the head choice mattered more than the selector choice (Appendix B). The default model is therefore **Norm selector + Hermitian head**, pending real-data confirmation in E3.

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

Under the base paper's circular-Gaussian model, the sufficient statistic is the sample covariance, exactly the zero-lag Hermitian features. Noncircularity has been reported for man-made targets in SAR (ships against the sea, Zhao and Liu 2018), so the model need not hold.

Phase invariance in principle loses nothing even then, because $|E[z^2]|^2$ is a degree-(2,2) invariant. The global branch in §4.5 makes sure the architecture can actually see it.

**Finite-sample null.** For a perfectly circular tile, the estimate $\hat\kappa$ is not zero. Its typical size is $\sqrt{\pi/(2N_{\text{eff}})}$:

| Case | Floor |
| --- | --- |
| 64×64 white tile | about 0.020 |
| 2× oversampled in azimuth only | about 0.028 |
| 2× oversampled **per axis** | about 0.039 |
| 4× oversampled **per axis** | about 0.080 |
| 200-pixel class region | about 0.088 |

$N_{\text{eff}}$ is estimated from each dataset's **measured 2-D autocorrelation**, not from a nominal oversampling factor. Measured $\hat\kappa$ values are judged against random-phase surrogates per tile, not against zero.

---

## 6. Workstream B — Doppler canonicalization

### 6.1 Motivation

A constant residual Doppler offset appears in SLC data as a linear phase ramp along azimuth, i.e. a **modulation** $(M_k z)[n] = e^{2\pi j kn/N}z[n]$. The absolute spectral position of a tile is set by acquisition geometry and processing, not by scene class. A model that is exactly shift-equivariant may still be sensitive to it.

**Scope limit: drift is not a modulation.** A Doppler centroid that *drifts* linearly in azimuth, as within un-deramped Sentinel-1 TOPS bursts, produces a quadratic phase (a chirp). No single grid modulation removes it. In the check, a 2-bin drift across a tile still changed the canonicalized output by 8% (median). The front-end therefore assumes **deramped** data.

ALOS-2 and PolSF come from stripmap acquisitions, where the drift issue does not arise. S1SLC_CVDL is Sentinel-1 data, so its deramping status must be checked before applying the front-end there. Handling chirps would require quadratic-phase (metaplectic-type) symmetries; that is future work.

### 6.2 The Heisenberg structure

On $\mathbb Z_N$ (one axis, circular), translations and modulations do not commute; their commutator is a global phase:

$$
T_s M_k = e^{2\pi j ks/N}\,M_k T_s .
$$

The operators $T$ and $M$ alone generate the finite Heisenberg group $H(\mathbb Z_N)$, whose centre consists of the $N$-th roots of unity. Adding the global phases gives $H(\mathbb Z_N)$ **extended by U(1)**, an infinite group whose centre is U(1).

The base paper handles translations. This proposal adds the centre U(1). Modulations are the remaining generator.

### 6.3 Proposition 3 — no-go for modulation-equivariant linear layers

Let $L: \mathbb C^N \to \mathbb C^N$ be linear and commute with all $T_s$ and all $M_k$. Then $L = cI$. For $C$ channels, $L = I_N \otimes A$, i.e. only channel mixing (a 1×1 convolution).

*Proof sketch.* Commuting with $T_s$ makes $L$ circulant, hence diagonal in the Fourier basis. $M_k$ cyclically permutes Fourier coefficients, so commuting with it forces all diagonal entries to be equal. (Equivalently, the Heisenberg representation is irreducible; Schur's lemma.) $\square$

*Status:* commutant dimensions checked numerically (N = 8): 8 for $T$ alone, 1 for $\{T, M\}$; with $C = 2$, 32 and $4 = C^2$.

So a CNN with non-trivial spatial kernels cannot be modulation-equivariant. Equivariance by architecture is impossible; we canonicalize instead. The no-go concerns linear layers only: pointwise nonlinearities such as modReLU do commute with modulations.

### 6.4 Proposition 4 — canonicalization composes with U(1) equivariance

For each image axis $a \in \{\text{az}, \text{rg}\}$, define the circular, channel-summed lag-1 autocorrelation along that axis, its quantized frequency estimate, and the demodulated input (shown for azimuth):

$$
\hat R_a(z) = \sum_c\sum_{\mathbf n} z_c[\mathbf n]\,\overline{z_c[\mathbf n+\mathbf e_a]},\qquad \tilde k_a(z) = \operatorname{round}\!\Big(\tfrac{N_a}{2\pi}\big(-\arg\hat R_a(z)\big)\Big),\qquad \mathcal C(z)[\mathbf n] = e^{-2\pi j\left(\tilde k_{\text{az}} n_{\text{az}}/N_{\text{az}} + \tilde k_{\text{rg}} n_{\text{rg}}/N_{\text{rg}}\right)}\,z[\mathbf n].
$$

Indices are taken modulo the tile size. Quantization keeps the demodulated signal periodic, so circular structure is preserved.

1. **Covariance.** $\hat R_a$ is invariant to circular shifts and to global phase, and $\hat R_a(M_k z) = e^{-2\pi jk/N_a}\hat R_a(z)$ for a modulation along axis $a$. A modulation along the *other* axis cancels inside the product, because both factors share that index. Hence each $\tilde k_a$ shifts by exactly $k$ (mod $N_a$) under its own axis's modulation and is unchanged by the other's, away from rounding ties.
2. **Shift becomes shift × phase.** Substituting along one axis gives

$$
\mathcal C(T_s M_k z) = e^{2\pi j (k+\tilde k(z))s/N}\;T_s\,\mathcal C(z).
$$

The two-axis version multiplies two such factors. So after canonicalization, a modulation disappears and a shift becomes a shift **times a global phase**.

3. **Composition.** If $F$ is $\mathbb Z^2 \times U(1)$-equivariant with an invariant readout, then $F\circ\mathcal C$ is exactly circular-shift-equivariant and exactly invariant to grid modulations along both axes. The U(1) equivariance from C1 is precisely what absorbs the Heisenberg commutator.

For an autoencoder, re-modulate the output by the inverse factor to obtain full equivariance.

*Status:* the single-axis version is verified numerically:

- covariance: 0/300 failures for modulation and 0/300 for shift;
- phase factor: maximum error 5.5e-15;
- composition with a toy G-equivariant LPS: modulation error 1.1e-15, shift-after-modulation error 1.4e-15, 0/20 LPS flips;
- without $\mathcal C$: output change 0.69 and 14/20 flips.

The two-axis extension follows from the factorisation in point 1 but **still needs its own test** (extend `check_07`).

**Not covered:** crop (non-circular) shifts, off-grid offsets (§6.5) and Doppler drift (§6.1).

**Unifying view.** LPS itself is a canonicalization: it picks a coset representative of the sampling lattice. The Doppler front-end canonicalizes modulations. U(1) is handled by architecture, because it is the one factor where a continuous equivariant design exists.

### 6.5 Caveats

- **Discontinuity is unavoidable.** $\tilde k_a$ jumps at rounding boundaries (real codimension 1) and is undefined where $\hat R_a = 0$. A $\mathbb Z_N$-equivariant map into $\mathbb Z_N$ cannot be continuous on a connected domain. This is the same kind of discontinuity LPS already has, and Dym, Lawrence and Siegel (ICML 2024) show it is generic for canonicalization.
- **Low-coherence instability.** On spectrally white speckle, the coherence ratio $\rho_a = |\hat R_a(1)|/\hat R_a(0)$ was 0.015 in the check, and $\tilde k$ changed under 20 dB noise in 46% of tiles. On band-limited, SLC-like speckle ($\rho = 0.51$) it changed in 0%. Exact invariance still holds, but on low-coherence tiles the canonical frame is essentially random and noise-unstable.
- **Mitigation: a coherence gate.** Apply demodulation along axis $a$ only when $\rho_a$ exceeds a threshold $\rho_\star$. $\rho_a$ is itself invariant to shifts, global phase and modulations, so the gate is exact. The cost is that gated-off tiles lose modulation invariance. Report the gated-off fraction. A continuous alternative is a weighted frame over neighbouring $\tilde k$ values (Dym et al.), kept as future work.
- **Off-grid offsets.** Invariance is exact only for grid modulations ($2\pi/N$ steps). Off-grid offsets leave a residual of at most $\pi/N$ (check: maximum 0.096 against a bound of 0.098 rad per sample).
- **It may remove information.** If the spectral centroid correlates with class (e.g. moving targets), canonicalization removes that cue. E4 tests this.

---

## 7. Workstream C — shifts beyond the integer circular grid

- **Fractional shifts.** SLC data is band-limited, and interferometric coregistration routinely resamples it by sub-pixel offsets, so the test is physically meaningful. Implement the shift as an exact FFT phase ramp with $\boldsymbol\tau \in \{0.25, 0.5\}^2$, and report a fractional Cr.S. In comparable real-valued experiments (Michaeli et al., CVPR 2023, Table 2), APS kept 82.11% clean accuracy but fell to 79.68% worst-case accuracy over half-pixel translations. Expect LPS variants to degrade similarly.
- **Spectral support.** Compute each dataset's mean 2D power spectrum. If the centroid $\omega_0$ is off-centre, the real symmetric low-pass filter after PU cuts signal. Then test a complex-modulated filter $h[n]\,e^{j\omega_0 n}$, which is a convolution and hence C-linear and shift-equivariant. If workstream B is active, the canonicalized input is already centred.
- **Crop-based shifts.** Real images are not circular. Since tiles are cut from one large scene, shift the crop window by k pixels and measure consistency on the overlap. Neither LPS nor the Doppler front-end is guaranteed here.

---

## 8. Experimental plan

### 8.1 Datasets

| Dataset | Task | Tiles used | Paper training cost (A100) | Role |
| --- | --- | --- | --- | --- |
| San Francisco ALOS-2 | Reconstruction | ≤ 2,015 tiles of 64×64 from the **4200×2000 crop** used in the paper's experiments (App. E.1); 44,478 is the full-image count | 22 s/epoch × 50 epochs ≈ 0.31 h per run | **Main ablation bed** (≈ 5× cheaper than a capped PolSF run) |
| PolSF | Segmentation, 6 classes | 3,397 tiles of 64×64 from the 2784×5056 README crop box | 38 s/epoch × 500 epochs ≈ 5.3 h per run | Main results, reduced grid |
| S1SLC_CVDL | Classification, 7 classes, dual-pol | 276,571 tiles | about 32.5 min/epoch × 100 epochs | Optional class-balanced subset. Dual-pol makes the Hopf/Stokes reading literal. Check deramping before workstream B |

We train ALOS-2 on the paper's 4200×2000 crop, matching its reported timings.

**Config note.** The repo config `polsf_cvnn_poly_lps.yml` uses weight decay 0.005 and initial Gumbel τ = 10. The paper states 5e-4 and 1e-5. Pin and report the config actually used.

### 8.2 Models

1. Base paper as released: LPS-Norm, LPS-PolyDec, LPS-MLP, APS, LPF (CVNN).
2. **Clean LPS-Norm:** G-equivariant backbone, Norm selector, Norm head.
3. **Clean, Norm selector + Hermitian head:** the default model (best and most stable in the pilot).
4. Clean, Hermitian selector + Hermitian head, with and without the global branch.
5. Ours with the released (non-invariant) backbone: isolates the backbone's effect.
6. Base LPS-Norm with random global-phase augmentation: learned versus built-in invariance.
7. Workstream B: models 2–3 plus the gated Doppler front-end.

### 8.3 Metrics

- **Task:** OA and F1 for segmentation; MSE, H–α and Cameron agreement for reconstruction.
- **Cr.S:** as in the base paper (integer circular shifts).
- **Ph.S (new):** under $e^{j\varphi}$, with $\varphi \in \{\pi/4, \pi/2, \pi, 2\}$. Report **selection flips and pixel-label changes separately**; in the pilot they differed a lot (80% flips against 95.5% unchanged pixels). For the autoencoder, report the relative equivariance error.

  Evaluate in float64, or report counts. In float32, logit noise under rotation reaches 6e-5 while top-2 gaps can be as small as 1e-6, so rare flips are possible even for exact models.

  Rotations by π/2 and π are exact **only when applied as $(a, b) \mapsto (-b, a)$ or as negation**, not via `torch.polar` or `exp`: `exp(1j·π/2)` = 6.1e-17 + 1j.
- **Md.S (new, workstream B):** consistency under random grid modulations $k \in \{\pm1, \pm2, \pm4\}$ along each axis, plus the gated-off fraction.
- **Fractional Cr.S and crop Cr.S** (workstream C).
- Parameters and inference time, as in the paper's Tables 4–6.

All reported configurations use **3 seeds** (2 for E3), as mean ± std. The paper's single-run gaps between projections are large for a component that only picks one of four grid offsets per layer.

### 8.4 Experiments

| ID | Question | Setup | Expected result |
| --- | --- | --- | --- |
| E0 | Where do the released models break phase symmetry, and are the data circular? | Released models (pinned code version). Ph.S with selector flips and head sensitivity measured separately, **per class**. $\hat\kappa$ per class and channel vs random-phase surrogates. Mean 2D spectra; per-tile Doppler estimates and coherence ratios $\rho_a$. | Non-zero sensitivity for **all** released LPS variants, Norm included (bias, BN). **Linked prediction:** sensitivity concentrates in classes whose $\hat\kappa$ exceeds the null (seen in the pilot). Falsified if sensitivity is spread evenly or sits in circular classes. |
| E1 | Does exact G-equivariance cost or gain accuracy? | Models 1–6 on ALOS-2 (full grid) and PolSF (reduced grid, §9) | Ph.S flips = 0 (float64) for all clean models. Clean models at or above the released ones. |
| E2 | Does built-in invariance improve data efficiency? | 10/25/50/100% of PolSF training tiles; default clean model vs phase augmentation | Largest gap at 10–25% |
| E3 | Do the selector and the head matter, separately? | **2×2 crossed:** selector {Norm, Hermitian} × head {Norm, Hermitian}. Then, for the Hermitian selector: Norm² + linear vs Hermitian (parametrisation), lags on/off, rank r ∈ {4, 8, 16}, global branch on/off. Mainly on ALOS-2 (selector) and PolSF (head). | Head effect larger than selector effect (pilot). Lags inconclusive. Global branch matters only where $\hat\kappa$ exceeds the null. |
| E4 | Is Doppler a nuisance the models are sensitive to, and does canonicalization fix it? | Md.S for all models. Train with and without the gated front-end. **Real distribution shift:** train on tiles with estimated centroid below the median, test above. Report the gated-off fraction and $\tilde k$ flips near ties. | Released models sensitive to modulation; canonicalized models invariant at no accuracy cost; better on the centroid-split test |
| E5 | How much equivariance survives sub-pixel and non-circular shifts? | Fractional Cr.S (τ = 0.25, 0.5), crop Cr.S, modulated LPF if the spectra are off-centre | All LPS variants below 100% on fractional shifts; degradation quantified |

E0 needs only the reproduced models, so it gives a reportable result early. Either outcome is informative. If the released models flip under phase rotation, they rely on a nuisance. If they don't, invariance is free.

---

## 9. Compute plan

Revision 1's full grid was estimated at about 217 A100-hours on PolSF plus 11 on ALOS-2. With an **assumed** 3–6× slowdown of an 8 GB consumer GPU relative to an A100, that is 680–1,370 GPU-hours. That is not feasible, so the grid is restructured.

1. **Convergence first.** One PolSF run of the released LPS-Norm, logging validation F1 every 10 epochs, to set an epoch cap. About 2,378 training tiles probably do not need 500 epochs. Budgeting assumes a cap of about 150 epochs (≈ 1.58 A100-h per run).
2. **ALOS-2 is the ablation bed.** It is about 5× cheaper than a capped PolSF run (0.31 vs 1.58 A100-h), so most of E3 and E4 run there.
3. **PolSF gets a reduced grid.** E1 uses 6 configurations × 3 seeds: released Norm, released PolyDec, clean Norm, clean Norm-selector + Hermitian-head, clean Hermitian + global, phase-augmentation. E2 uses 2 models × 3 fractions × 3 seeds, which is cheaper because the training sets are smaller. The head factor of E3 on PolSF reuses E1 runs.

| Block | Runs | A100-h (approx.) | Local GPU-h at 3–6× |
| --- | --- | --- | --- |
| Convergence run (PolSF) | 1 | 5.3 | 16–32 |
| E1 PolSF | 18 | 28 | 85–170 |
| E1 + E3 + E4 ALOS-2 | about 60 | 18 | 55–110 |
| E2 PolSF | 18 | about 8 | 24–48 |
| E4 PolSF (front-end on 2 models) | 6 | 10 | 30–60 |
| **Total** | | **about 70** | **about 210–420** |

Spread across 10–12 weeks, the plan fits one GPU running most nights, with Colab used for overflow. All slowdown factors are assumptions; measure real per-epoch time in week 1 and resize the grid.

---

## 10. Risks and fallbacks

| Risk | Likelihood | Fallback |
| --- | --- | --- |
| Compute overruns | **High** | Lower the PolSF epoch cap; move more of E1 to ALOS-2; use 2 seeds where differences are large |
| Hermitian *selector* destabilises training (pilot: 1 of 2 seeds stalled at loss 0.30) | Medium | Default to Norm selector + Hermitian head; try Norm² + linear (same class, different parametrisation); lower its learning rate |
| Doppler frame unstable on low-coherence tiles (check: 46% $\tilde k$ changes under 20 dB noise on white speckle) | Medium–high on some datasets | Report $\rho_a$ per dataset in E0; gate the front-end at $\rho_\star$; report the gated-off fraction |
| Clean LPS-Norm matches every alternative | Medium–high | Report it: "the fix is the pipeline, not the projection" is a clean, useful finding; C2 remains a theory contribution |
| Pilot findings do not transfer to real data | Medium | The pilot only sets defaults and hypotheses; E3 re-tests them on real data |
| Accuracy differences within seed noise | Medium | Report exact equivariance at no cost, plus E0 and E4 diagnostics |
| Magnitude normalisation destabilises training | Medium | Phase-equivariant variant of complex BN; or keep BN in the backbone only and report the partial guarantee |
| Cannot reproduce the paper's numbers | Medium | Pin the code version that matches; document deviations (config) |
| S1SLC not deramped | Medium | Skip workstream B on S1SLC, or deramp first |

---

## 11. Work plan

The work plan assumes about 12 weeks; scale the weeks to the actual deadline. The three workstreams can be split across team members after phase 2.

| Phase | Weeks | Work | Gate |
| --- | --- | --- | --- |
| 0. Reproduce | 1–2 | Pin the code version and config. Reproduce ALOS-2 (4200×2000 crop); one PolSF convergence run. Measure local per-epoch times. | Released numbers matched within noise; epoch cap fixed |
| 1. Diagnose (E0) | 2–3 | Ph.S per class (selector vs head), $\hat\kappa$ with surrogates and measured $N_{\text{eff}}$, spectra, per-tile Doppler and $\rho_a$ | E0 table; κ–sensitivity prediction confirmed or falsified |
| 2. Build | 3–5 | Clean backbone, selectors, heads; float64 unit tests for shift, phase and modulation (including the two-axis front-end); proofs of Props 1–4 | All exactness tests pass |
| 3. Core runs (E1–E3) | 5–9 | ALOS-2 grid; PolSF reduced grid; data-efficiency sweep; 2×2 selector × head | Results tables with mean ± std |
| 3B. Doppler (E4) | 6–9, in parallel | Gated front-end, Md.S, centroid-split test | E4 table |
| 3C. Shifts (E5) | 7–9, in parallel | Fractional and crop Cr.S; spectral-support filter if needed | E5 table |
| 4. Write-up | 10–12 | Report with proofs, slides, cleaned code | Submission |

---

## 12. References

1. Q. Gabot, T.-Y. Lim, J. Fix, J. Frontera-Pons, C. Ren, J.-P. Ovarlez. Shift-Equivariant Complex-Valued Convolutional Neural Networks. arXiv:2511.21250, 2025. Code: github.com/QuentinGABOT/Equivariant_CVNN.
2. R. Rojas-Gomez, T.-Y. Lim, A. Schwing, M. Do, R. Yeh. Learnable Polyphase Sampling for Shift Invariant and Equivariant Convolutional Networks. NeurIPS 2022.
3. A. Chaman, I. Dokmanić. Truly Shift-Invariant Convolutional Neural Networks. CVPR 2021.
4. U. Singhal, Y. Xing, S. X. Yu. Co-Domain Symmetry for Complex-Valued Deep Learning. CVPR 2022.
5. R. Chakraborty, Y. Xing, S. X. Yu. SurReal: Complex-Valued Learning as Principled Transformations on a Scaling and Rotation Manifold. IEEE Transactions on Neural Networks and Learning Systems 33(3):940–951, 2022. doi:10.1109/TNNLS.2020.3030565. arXiv:1910.11334.
6. J. Xu, H. Kim, T. Rainforth, Y. W. Teh. Group Equivariant Subsampling. NeurIPS 2021.
7. H. Michaeli, T. Michaeli, D. Soudry. Alias-Free Convnets: Fractional Shift Invariance via Polynomial Activations. CVPR 2023.
8. N. Dym, H. Lawrence, J. W. Siegel. Equivariant Frames and the Impossibility of Continuous Canonicalization. ICML 2024 (PMLR 235:12228–12267).
9. S.-O. Kaba, A. K. Mondal, Y. Zhang, Y. Bengio, S. Ravanbakhsh. Equivariance with Learned Canonicalization Functions. ICML 2023.
10. P. J. Schreier, L. L. Scharf. Statistical Signal Processing of Complex-Valued Data: The Theory of Improper and Noncircular Signals. Cambridge University Press, 2010.
11. K. El-Darymli, C. Moloney, E. W. Gill, P. McGuire, D. Power. On circularity/noncircularity in single-channel synthetic aperture radar imagery. IEEE conference paper (venue and year to fill from IEEE Xplore). Related: K. El-Darymli, P. McGuire, E. W. Gill, D. Power, C. Moloney. Holism-based features for target classification in focused and complex-valued synthetic aperture radar imagery. IEEE Transactions on Aerospace and Electronic Systems 52(2):786–808, 2016.
12. Y.-H. Zhao, P. Liu. Adaptive Ship Detection for Single-Look Complex SAR Images Based on SVWIE-Noncircularity Decomposition. Sensors 18(10):3293, 2018. doi:10.3390/s18103293. (Uses ALOS-2 HH data.)
13. C. Trabelsi et al. Deep Complex Networks. ICLR 2018.
14. J.-S. Lee, E. Pottier. Polarimetric Radar Imaging: From Basics to Applications. CRC Press, 2009.

---

## Appendix A — Revision history

- **Revision 1 → 2.** The gap was reframed: Norm acts on conv outputs, and the symmetry is broken by the pipeline. Other changes:
  - clean LPS-Norm added as a baseline;
  - novelty narrowed (CDS, SurReal);
  - universality scoped;
  - implementation requirements made explicit;
  - signal-processing claims scoped;
  - circularity null added;
  - Ph.S reported as flip counts;
  - citations corrected;
  - compute risk raised to High;
  - workstream B (Doppler) added and workstream C promoted.
- **Revision 2 → 3.** See Appendix C.

## Appendix B — Preliminary evidence from the synthetic pilot

Source: `train/TRAINING_RESULTS.md` (32 runs on synthetic complex data, 2 seeds per configuration). **These are hypothesis-generating results only.** The synthetic classes were constructed to differ either in relative phase or in pseudo-covariance, so they do not establish what happens on PolSAR data.

| Finding | Numbers | How it is used here |
| --- | --- | --- |
| The G-backbone is exactly phase-invariant in practice | Ph.S = 100.0% in all 18 G-runs; zero-phase and random-phase training give the same result | Supports §4.3 |
| The head matters more than the selector | Norm selector + Hermitian head 95.3 ± 0.0 OA; Norm selector + Norm head 92.7 ± 0.5 | Default model (§4.6); 2×2 factor in E3 |
| The Hermitian selector can stall | Hermitian selector + Hermitian head 91.6 ± 5.6; 1 of 2 seeds stalled at loss 0.30 | Risk row; Norm² + linear ablation |
| Phase-shortcut damage is class-specific | Non-invariant models trained at phase 0: improper-class recall 25–31%; relative-phase classes 94–97% | Linked prediction in E0 |
| Selector flips and pixel changes differ | 80% selector flips vs Ph.S 95.5% | Report both (§8.3) |

**On lags.** The check reads zero-lag 94.7 ± 0.3 vs lags 91.6 ± 5.6 as "no gain from lags". The lag figure is the same configuration whose seed stalled, so the comparison is confounded by optimisation failure. We treat it as **inconclusive**: zero lag is the default for cost reasons, and lags stay as an ablation.

Two seeds also cannot support a "± 0.0". The head effect is a hypothesis for E3 to test on real data, not a finding.

## Appendix C — Changes from revision 2, by check card

| Card | Verdict | Change |
| --- | --- | --- |
| V03 | FIX | BN flip rate labelled "eval mode, Hermitian selector"; bias-free selector named as the stale `build/lib` copy of `LPSLogitLayersV2` (§2.2) |
| V08 | FIX | Norm² + linear and Hermitian stated to span the same class at matched kernels; the ablation now tests parametrisation and optimisation (§4.5) |
| V09 | FIX | Head made an explicit factor; default Norm selector + Hermitian head (§4.6) |
| V12 | FIX | Floors labelled "per axis"; azimuth-only case (0.028) added; $N_{\text{eff}}$ from measured autocorrelation (§5.3) |
| V13 | FIX | TOPS drift moved to a scope limit (chirp, needs deramping); S1SLC deramping check added; group corrected to $H(\mathbb Z_N)$ extended by U(1), centre U(1) (§6.1–6.2) |
| V14 | OK | Note added that the no-go concerns linear layers only (§6.3) |
| V15 | OK | Scope stated: circular shifts only; crop shifts not covered. **Departure:** instead of restricting to one axis, Prop 4 now covers both axes via the factorisation in point 1. The two-axis case still needs a test (§6.4) |
| V16 | FIX | Low-coherence instability and the coherence gate added (§6.5, §10, E0, E4) |
| V18 | WRONG → fixed | Data note replaced: PolSF 3,397 tiles from the README crop box; ALOS-2 trained on the 4200×2000 crop (≤ 2,015 tiles) (§8.1) |
| V19 | FIX | Model 3 (Norm selector + Hermitian head) added; E3 crosses selector × head (§8.2, §8.4) |
| V20 | FIX | Exact rotations only via $(a, b) \mapsto (-b, a)$ or negation (§8.3) |
| V21 | FIX | E0 per-class linked prediction added; pilot cited (Appendix B). **Departure:** lags reported as inconclusive, not "no gain", because the comparison is confounded by the stalled seed |
| V22 | FIX | ALOS-2 cost ratio corrected to ≈ 5× against capped PolSF; budget updated to about 70 A100-h after adding model 3 to E1 (§9) |
| V23 | FIX | Risk rows added for the Hermitian-selector stall and Doppler instability (§10) |
| V24 | FIX | Refs 5 and 12 resolved with volume, pages and DOI; ref 11 title and authors confirmed, venue still to fill; TAES 2016 paper added as a fully confirmed related reference |
| V25 | WRONG → fixed | Revision history rewritten; the incorrect "tile-count inconsistency" row removed (Appendix A) |
