# Shift- and Phase-Equivariant Complex-Valued CNNs: Coherency-Based Polyphase Sampling for PolSAR

Nov 4, 2026 · @Kingshuk

## Abstract

We extend Learnable Polyphase Sampling (LPS) for complex-valued CNNs so that it is provably equivariant to both integer shifts and global phase rotation, the group Z² × U(1). The base paper (Gabot et al., arXiv 2511.21250) guarantees shift equivariance but ignores phase. The absolute phase of a coherent SAR tile is physically arbitrary, yet its learnable C→R projections (PolyDec, MLP, MSoftmax) are not phase-invariant. Its only invariant option, the element-wise Norm, discards relative phase.

We replace the projection with a Hermitian (coherency) projection built from products y\_c(x)·conj(y\_d(x+δ)). We prove these products generate every polynomial phase invariant and separate phase orbits, so an MLP on them is universal for continuous phase-invariant functions. In signal-processing terms, the features are the polarimetric coherency matrix (Stokes parameters for two channels) and the pulse-pair (lag-1 autocorrelation) frequency estimator. This makes the polyphase selection rule physically interpretable.

We evaluate on PolSF segmentation and San Francisco ALOS-2 reconstruction. We report shift and phase consistency, accuracy across seeds, data efficiency, and a test of the data's complex circularity.

## Background and motivation

The base paper makes complex-valued CNNs shift-equivariant, but leaves a second, equally natural symmetry unhandled: global phase.

### What the base paper does

Strided convolution and pooling break shift equivariance because they always sample the same grid. LPS fixes this by choosing, per input, which polyphase component to keep. A selector network scores each component; if the score is shift-invariant, the choice permutes under a shift, and the layer becomes exactly shift-equivariant (Claims 1–3).

The selector's scores must be real for the Gumbel-Softmax. The paper therefore studies projections from C to R: Norm, PolyDec (a polynomial in Re z and Im z), an MLP on \[Re z, Im z\], and implicit Softmax variants. Experiments on PolSAR data report 100% circular-shift consistency for every LPS variant.

### The gap: global phase is a nuisance, but the networks are not invariant to it

A coherent image z and e^{jφ}z describe the same scene. The absolute phase depends on sensor-to-target distance modulo the wavelength. Information lives in relative phases, between channels and between neighbouring pixels.

The base paper implicitly agrees in three places:

- Appendix D.2 models the Pauli vector as a circular complex Gaussian CN(0, T), whose distribution is unchanged by e^{jφ}.
- The reconstruction metrics are all phase-invariant: H–α comes from T = k kᴴ, the Cameron descriptor is a ratio, and Krogager factors out e^{jφ}.
- The conclusion names the trade-off itself: Norm is cheap but discards phase, while MLP is expressive but unconstrained.

Yet the networks do not respect the symmetry. PolyDec, MLP and MSoftmax act on Re and Im separately, so they change under phase rotation. Complex batch normalisation with a learned 2×2 scaling, and convolution biases, also break it. Norm is invariant, but applied per element it keeps only |z| and loses relative phase.

The right projection lies between Norm and MLP: invariant to global phase, yet sensitive to relative phase. This proposal derives it rather than guessing it.

## Proposed method

We build an LPS network that is exactly equivariant to G = Z² × U(1): integer circular shifts of positions and global rotation of values.

### The symmetry group

Shifts act on the domain and phase acts on the co-domain:

```latex
(T_{\mathbf{s}}z)[\mathbf{n}] = z[\mathbf{n}+\mathbf{s}], \qquad (R_{\varphi}z)[\mathbf{n}] = e^{j\varphi}\,z[\mathbf{n}], \qquad T_{\mathbf{s}}R_{\varphi} = R_{\varphi}T_{\mathbf{s}}.
```

The two actions commute, so G is a direct product. Equivariance to G follows from equivariance to each factor separately, which keeps every proof short.

### Proposition 1: phase-equivariant polyphase sampling

Let the selector logit for component k be f(Poly\_k(z)). Suppose f is shift-invariant (as in the base paper) and also phase-invariant:

```latex
f\big(e^{j\varphi}\,y\big) = f(y) \quad \forall \varphi \in [0, 2\pi).
```

Since Poly\_k(e^{jφ}z) = e^{jφ}Poly\_k(z), the selected index k\* is unchanged by phase rotation. Hence:

```latex
\mathrm{PD}(e^{j\varphi}z) = e^{j\varphi}\,\mathrm{PD}(z), \qquad (\mathrm{PU}\circ\mathrm{PD})(e^{j\varphi}z) = e^{j\varphi}\,(\mathrm{PU}\circ\mathrm{PD})(z).
```

Combined with Claims 1–3 of the base paper, PD and PU∘PD are G-equivariant. At training time the Gumbel noise is independent of z, so the same holds sample-wise.

### Making the backbone G-equivariant

Every layer between sampling steps must commute with R\_φ. Each fix below costs at most a few lines of code.

| Layer | Base paper | This proposal | Phase-equivariant? |
| --- | --- | --- | --- |
| Convolution | Complex weights, likely with bias (to check in code) | Complex weights, no bias | Yes: C-linear |
| Activation | modReLU | modReLU | Yes: acts on magnitude only |
| Normalisation | Complex BN with 2×2 real scaling and complex shift | Magnitude normalisation: divide by per-channel RMS of abs(z), real gain | Yes |
| Anti-aliasing after PU | Real low-pass filter | Unchanged | Yes: C-linear |
| Selector projection | Norm, PolyDec, MLP, MSoftmax | Hermitian projection (below) | Yes, and keeps relative phase |
| Readout | Task-specific | Invariant features for classification and segmentation; none for the autoencoder | Invariant / equivariant |

### Proposition 2: the generators of phase invariants

U(1) acts on Cⁿ by z ↦ e^{jφ}z. A monomial picks up a phase factor:

```latex
z^{\alpha}\,\bar{z}^{\beta} \;\mapsto\; e^{j\varphi(|\alpha|-|\beta|)}\,z^{\alpha}\,\bar{z}^{\beta}.
```

So a monomial is invariant if and only if |α| = |β|. Averaging over U(1) (the Reynolds operator) projects any polynomial onto these monomials. Each such monomial factors into products z\_i·conj(z\_j). Therefore the Hermitian Gram entries generate the ring of polynomial invariants.

The Gram matrix also separates orbits:

```latex
z\,z^{H} = w\,w^{H} \iff w = e^{j\varphi}z \text{ for some } \varphi.
```

Corollary (universality). The map z ↦ z zᴴ embeds the orbit space Cⁿ/U(1) homeomorphically into Hermitian matrices. Any continuous phase-invariant function factors through it. By Tietze extension and the universal approximation theorem, an MLP on Re and Im of the Gram entries approximates any continuous phase-invariant function on compact sets.

This answers the base paper's open question. The projection should be a learned function of Hermitian products, not of Re and Im separately (not invariant) nor of |z| alone (invariant but too coarse).

### The Hermitian projection layer

The selector's complex feature map y (C' channels) is first mixed by two learned complex maps A, B to r channels each. The layer then forms products at a small set of lags Δ, applies an MLP, and pools globally:

```latex
h_{\delta}[\mathbf{n}] = (A y)[\mathbf{n}] \odot \overline{(B y)[\mathbf{n}+\delta]}, \qquad f(y) = \frac{1}{|\Omega|}\sum_{\mathbf{n}\in\Omega} \mathrm{MLP}\Big(\big[\mathrm{Re}\,h_{\delta}[\mathbf{n}],\ \mathrm{Im}\,h_{\delta}[\mathbf{n}]\big]_{\delta\in\Delta}\Big).
```

We use Δ = {(0,0), (1,0), (0,1)}. Each h is phase-invariant because the e^{jφ} factors cancel. Global pooling makes f shift-invariant, so Claims 1–2 still hold. The low-rank form costs O(r·C') per pixel instead of O(C'²) for the full Gram matrix; r is a hyperparameter (r = 8 as a starting point).

## Signal-processing interpretation

The Hermitian features are classical radar and statistical signal-processing quantities. This makes the polyphase selection rule interpretable instead of a black-box score.

### Zero lag: the coherency matrix and Stokes parameters

At δ = 0 the products are entries of a local Hermitian matrix. On the input Pauli vector k this is the single-look coherency matrix T = k kᴴ, the standard PolSAR representation behind H–α.

For a two-channel Jones vector E = (E\_x, E\_y), the same quotient gives the Stokes parameters:

```latex
S_0 = |E_x|^2 + |E_y|^2, \quad S_1 = |E_x|^2 - |E_y|^2, \quad S_2 = 2\,\mathrm{Re}(E_x\bar{E}_y), \quad S_3 = 2\,\mathrm{Im}(E_x\bar{E}_y).
```

Topologically, quotienting unit Jones vectors (S³) by global phase is the Hopf fibration S³ → S². Its base is the Poincaré sphere. So the invariant projection is the learned generalisation of a construction polarimetrists already use.

### Non-zero lag: the pulse-pair frequency estimator

At δ ≠ 0, the pooled product is a lag-1 autocorrelation:

```latex
\hat{R}(\delta) = \sum_{\mathbf{n}} z[\mathbf{n}]\,\overline{z[\mathbf{n}+\delta]}, \qquad \hat{\omega}_{\delta} = -\arg \hat{R}(\delta).
```

Its argument is the correlation (pulse-pair) estimator of local frequency. It is the same estimator used for SAR Doppler-centroid estimation and weather-radar Doppler. The selector can therefore prefer the polyphase component carrying the most coherent energy or the most consistent local frequency.

### Circularity: when is phase invariance free?

A complex random variable is circular (proper) when its pseudo-covariance E\[z²\] vanishes. The circularity coefficient measures the departure:

```latex
\kappa = \frac{|E[z^2]|}{E[|z|^2]} \in [0, 1].
```

Under the base paper's own model (circular Gaussian), the tile's absolute phase carries no information, and the sufficient statistic is the sample covariance, exactly our zero-lag features. Real SAR data can depart from this: noncircularity has been used to separate man-made targets from natural background.

Phase invariance still loses nothing there. The magnitude |E\[z²\]| is itself phase-invariant (its square is a degree-(2,2) invariant, a sum of products of Gram entries). Only the tile's absolute phase is discarded, which is physically arbitrary. We will measure κ per class and channel on each dataset (experiment E0) to make this claim empirical rather than assumed.

## Experimental plan

We run four experiments on the base paper's segmentation and reconstruction datasets, starting with diagnostics of the paper's own models.

### Datasets

| Dataset | Task | Size (from base paper) | Training cost in base paper (A100) | Use here |
| --- | --- | --- | --- | --- |
| PolSF | Semantic segmentation, 6 classes | 3,397 tiles of 64×64, 3 channels | about 38 s per epoch, 500 epochs (LPS PolyDec) | Main |
| San Francisco ALOS-2 | Reconstruction (autoencoder) | 64×64 tiles from a 4200×2000 crop | about 22 s per epoch, 50 epochs (LPS PolyDec) | Main |
| S1SLC\_CVDL | Classification, 7 classes | 276,571 two-channel tiles | about 32.5 min per epoch, 100 epochs (LPS PolyDec) | Class-balanced subset only, if time allows |

All splits follow the base paper (70/15/15). The full S1SLC run is out of reach on a single 8 GB GPU or Colab, so classification is secondary.

### Models compared

- Base-paper LPS with Norm, PolyDec and MLP projections, plus APS and LPF (reproduced from the authors' code).
- Ours: G-equivariant backbone with the Hermitian projection.
- Ours with a non-invariant backbone (isolates the projection's effect).
- Base-paper LPS trained with random global-phase augmentation (learned versus built-in invariance).

### Metrics

- Task metrics as in the base paper: OA and F1 for segmentation; MSE, H–α and Cameron agreement for reconstruction.
- Cr.S (circular-shift consistency), as in the base paper.
- Ph.S, a new phase-consistency score. For segmentation: the fraction of pixels whose label is unchanged when the input is multiplied by e^{jφ}. For reconstruction: the relative equivariance error below, averaged over φ ∈ {π/4, π/2, π}.

```latex
\varepsilon_{\varphi} = \frac{\big\|\,\mathrm{AE}(e^{j\varphi}z) - e^{j\varphi}\,\mathrm{AE}(z)\,\big\|_2}{\|\mathrm{AE}(z)\|_2}
```

- Parameters and inference time, as in the base paper's Tables 4–6.

Every configuration is trained with at least 3 seeds and reported as mean ± std. The base paper reports single runs, and some gaps between projections are large for a component that only picks one of four grid offsets per layer.

### Experiments

| ID | Question | Setup | Expected result |
| --- | --- | --- | --- |
| E0 | Are the base paper's models phase-sensitive, and are the data circular? | Rotate test inputs by e^{jφ}; record OA/F1 change, Ph.S, and how often the selected polyphase index flips. Estimate κ per class and channel. | Non-zero sensitivity for PolyDec and MLP; κ near 0 for natural classes, higher for urban |
| E1 | Does exact G-equivariance cost or gain accuracy? | All models in the list above on PolSF and ALOS-2, 3+ seeds | Ph.S exactly perfect for ours; task metrics on par or better |
| E2 | Does built-in invariance improve data efficiency? | Train on 10%, 25%, 50% and 100% of PolSF; compare with the phase-augmentation baseline | Largest gains at 10–25% |
| E3 | Which projection matters? | Ablate Norm, zero-lag Hermitian, zero-lag plus lag (pulse-pair), and non-invariant MLP; vary rank r | Hermitian with lags at or above MLP, and invariant |

E0 needs only the reproduced models, so it gives a first result within the first two weeks. Either outcome is reportable. If the paper's models flip under phase rotation, they have learned a nuisance; if they do not, invariance comes at no cost.

## Extension: sub-pixel and non-circular shifts

The base paper tests only integer circular shifts; we add two more realistic shift tests, time permitting (E4).

### Fractional shifts

SAR single-look complex data is band-limited, so a sub-pixel shift is exact as a Fourier phase ramp:

```latex
(T_{\tau}z)[\mathbf{n}] = \mathcal{F}^{-1}\Big\{ \hat{z}(\boldsymbol{\omega})\, e^{\,j\,\boldsymbol{\omega}\cdot\boldsymbol{\tau}} \Big\}[\mathbf{n}], \qquad \boldsymbol{\tau} \in \{0.25,\ 0.5\}^2.
```

This is physically meaningful: interferometric pipelines routinely resample SLC images to sub-pixel offsets during coregistration. A fractional Cr.S under these shifts will likely fall below 100% for every LPS variant, because polyphase selection only handles integer offsets. On ImageNet, APS accuracy dropped from 82.11% on the integer grid to 79.68% on a half-pixel grid (Michaeli et al., 2023).

### Spectral support check

The base paper's anti-aliasing filter after upsampling is a real, symmetric low-pass filter. For complex data with an off-centre spectrum (for example a non-zero Doppler centroid in azimuth), it would cut signal. We will compute each dataset's mean 2D power spectrum. If the centroid ω₀ is off-centre, we will test a complex-modulated filter h\[n\]·e^{jω₀n}, which stays C-linear and hence phase-equivariant.

### Crop-based shifts

Real images are not circular. Since all tiles are cut from one large scene, we can shift the crop window by k pixels instead of rolling the tile. We then measure consistency on the overlapping region. This quantifies how much of the 100% Cr.S survives real boundaries.

## Expected outcomes, risks and related work

The project's guaranteed deliverables are two proofs, an exactly G-equivariant model and a diagnostic of the base paper; accuracy gains are a hoped-for bonus.

### Deliverables

- Propositions 1 and 2 with proofs, extending the base paper's Claims 1–3 to Z² × U(1).
- An open implementation of the G-equivariant backbone and the Hermitian projection, as a fork of the authors' code.
- E0–E3 results with seeds, the new Ph.S metric, and circularity measurements for PolSF and ALOS-2.
- If time allows, E4: fractional-shift and crop-shift consistency, and the spectral-support check.

### Risks and fallbacks

| Risk | Likelihood | Fallback |
| --- | --- | --- |
| Accuracy gains are within seed noise | Medium | Report it as a clean negative result: exact invariance at no cost, plus E0's diagnostic |
| Magnitude normalisation destabilises training | Medium | Keep complex BN in the backbone; make only the selector invariant, and report the partial guarantee |
| Full Gram features are too memory-heavy | Low | Low-rank form with small r; zero-lag only |
| Authors' code is hard to modify | Low–medium | Re-implement LPS from the base paper and the original LPS paper; the method is short |
| Compute | Medium | PolSF and ALOS-2 only; S1SLC subset optional |

### Related work and novelty

- Learnable Polyphase Sampling (Rojas-Gomez et al., NeurIPS 2022) and APS (Chaman and Dokmanić, CVPR 2021) give the shift-equivariance framework; the base paper moves it to complex networks.
- Co-Domain Symmetry (Singhal, Xing and Yu, CVPR 2022) treats complex scaling as a symmetry for complex-valued classifiers. It is the closest prior work and a baseline in spirit.
- Group Equivariant Subsampling (Xu et al., NeurIPS 2021) extends subsampling to translations with 90° rotations and reflections, a domain symmetry.
- Alias-Free ConvNets (Michaeli et al., CVPR 2023) handle fractional shifts in real-valued networks.

What is new here: combining co-domain phase symmetry with provably equivariant polyphase sampling; deriving the C→R selector projection from invariant theory; applying it to dense PolSAR tasks; and the circularity-based justification.

## Timeline

&#91;embedded content: work plan · 5 phases, 4 gates\]

Each phase ends at a gate; the E0 diagnostic alone is a reportable result if later phases slip.

## References

1. Q. Gabot, T.-Y. Lim, J. Fix, J. Frontera-Pons, C. Ren, J.-P. Ovarlez. Shift-Equivariant Complex-Valued Convolutional Neural Networks. arXiv:2511.21250, 2025.
2. R. Rojas-Gomez, T.-Y. Lim, A. Schwing, M. Do, R. Yeh. Learnable Polyphase Sampling for Shift Invariant and Equivariant Convolutional Networks. NeurIPS 2022.
3. A. Chaman, I. Dokmanić. Truly Shift-Invariant Convolutional Neural Networks. CVPR 2021.
4. U. Singhal, Y. Xing, S. X. Yu. [Co-Domain Symmetry for Complex-Valued Deep Learning](https://openaccess.thecvf.com/content/CVPR2022/html/Singhal_Co-Domain_Symmetry_for_Complex-Valued_Deep_Learning_CVPR_2022_paper.html). CVPR 2022.
5. J. Xu, H. Kim, T. Rainforth, Y. W. Teh. [Group Equivariant Subsampling](https://arxiv.org/abs/2106.05886v1). NeurIPS 2021.
6. H. Michaeli, T. Michaeli, D. Soudry. [Alias-Free Convnets: Fractional Shift Invariance via Polynomial Activations](https://openaccess.thecvf.com/content/CVPR2023/html/Michaeli_Alias-Free_Convnets_Fractional_Shift_Invariance_via_Polynomial_Activations_CVPR_2023_paper.html). CVPR 2023.
7. P. J. Schreier, L. L. Scharf. [Statistical Signal Processing of Complex-Valued Data: The Theory of Improper and Noncircular Signals](https://assets.cambridge.org/97805218/97723/frontmatter/9780521897723_frontmatter.pdf). Cambridge University Press, 2010.
8. K. El-Darymli et al. [Study of linearity and circularity in single-channel complex-valued SAR imagery](https://research.library.mun.ca/11797/1/oa_El-Darymli.pdf) (full title to confirm before submission).
9. [Adaptive Ship Detection for Single-Look Complex SAR Images Based on SVWIE-Noncircularity Decomposition](https://www.mdpi.com/1424-8220/18/10/3293). Sensors, 2018 (noncircularity for man-made targets).
10. C. Trabelsi et al. Deep Complex Networks. ICLR 2018.
11. J.-S. Lee, E. Pottier. Polarimetric Radar Imaging: From Basics to Applications. CRC Press, 2009.
