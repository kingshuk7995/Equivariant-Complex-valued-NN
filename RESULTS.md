# Phase- and Shift-Equivariant Complex-Valued CNNs for SAR: Theory, Verification and Experiments

> **Superseded by [WRITEUP.md](WRITEUP.md)** This earlier report predates the autofocus, S1SLC_CVDL and PolSF experiments and some corrections (e.g. the MSTAR split uses all serial numbers, not the standard SOC subset). Kept for the record.

## Abstract

Complex-valued convolutional networks for synthetic aperture radar (SAR) are usually made robust to image shifts, but not to a second nuisance that every coherent image carries: an arbitrary global phase. Learnable polyphase sampling (LPS; Gabot et al., arXiv 2511.21250) makes complex CNNs exactly equivariant to integer circular shifts. This work extends that guarantee to the group G = Z^2 x U(1) of shifts and global phase rotations, and studies a third nuisance, residual Doppler (a linear phase ramp).

We prove and verify numerically:
- that a phase-invariant selector makes polyphase sampling phase-equivariant;
- that Hermitian products z_i*conj(z_j) generate all phase invariants;
- that no non-trivial linear layer can commute with both shifts and frequency modulations;
- that a demodulation front-end nevertheless gives exact modulation invariance.

On a synthetic polarimetric benchmark, removing the components that break phase symmetry (biases, complex batch normalisation) improves accuracy by 4.3 points and makes the network immune to a phase shortcut that collapses non-invariant models.

On real SAR data (MSTAR, 72 training runs) the picture changes:
- Fully complex LPS networks fail to learn on speckled single-look data.
- An *invariant-first* design learns normally. It computes exact phase invariants first, then uses a real CNN with real LPS. It is exactly invariant to absolute phase and circular shift, at the accuracy of the usual real/imaginary-channel network.
- A lag-1 autocorrelation canonicaliser removes residual Doppler exactly, at no accuracy cost.
- For single-channel target recognition, amplitude alone remains the most accurate input. Any accuracy benefit from phase must therefore be shown on multi-channel (polarimetric or interferometric) data.

---

## 1. Introduction

### 1.1 Shift equivariance and polyphase sampling

Strided convolution and pooling keep a fixed sampling grid, so shifting the input by one pixel can change the output completely. Polyphase sampling restores exact equivariance.
- A feature map z is split into its four polyphase components Poly_k(z), k in {0, 1, 2, 3} (the even/odd row and column sub-grids).
- A *selector* scores each component, and the best one is kept.
- If the score is shift-invariant, the chosen component moves consistently with the input, so downsampling (PD) and the down/up-sampling pair (PU o PD) become exactly shift-equivariant.

In *learnable* polyphase sampling (LPS), the selector is a small network:

  logit_k = mean over channels and positions of proj(CNN(Poly_k z)),

with Gumbel-softmax during training and argmax at test time. For complex data, the projection proj turns complex features into real scores. The base paper studies four choices:
- **Norm:** |.|.
- **PolyDec:** a polynomial in Re and Im.
- **MLP:** an MLP on [Re, Im].
- **MSoftmax:** a softmax variant.

All of them reach 100 % consistency under circular shifts on polarimetric segmentation (PolSF), reconstruction (San Francisco ALOS-2) and classification (S1SLC).

### 1.2 Global phase is a nuisance

The absolute phase of a coherent SAR pixel depends on the sensor-to-target distance modulo the wavelength (a few centimetres). It carries no information about the scene. The information is in *relative* phases: between polarimetric channels, between neighbouring pixels, or between acquisitions.

Standard polarimetric models agree:
- the scattering (Pauli) vector is modelled as circular complex Gaussian, k ~ CN(0, T), whose distribution is unchanged by k |-> e^{jphi}k;
- standard descriptors (the H-alpha decomposition built from T = kk^H, the Cameron and Krogager decompositions) are all invariant to a global phase.

A network for such data should therefore satisfy f(e^{jphi}z) = f(z) for classification, and f(e^{jphi}z) = e^{jphi}f(z) for complex-valued outputs.

### 1.3 Residual Doppler is a second phase nuisance

A constant residual Doppler (or frequency) offset multiplies the image by a linear phase ramp e^{j(an + bm)}, i.e. a *modulation* of the signal. Like global phase, it depends on acquisition geometry and processing, not on the scene. Unlike global phase, it does not commute with shifts. This makes it harder to handle by architecture (Sec. 2.5).

### 1.4 Contributions

1. A complex LPS pipeline that is exactly equivariant to G = Z^2 x U(1), with proofs (Proposition 1) and the implementation requirements it imposes.
2. An invariant-theoretic characterisation of phase-invariant features (Proposition 2). It shows that Hermitian (Gram) features are the complete generalisation of the Norm projection, and that the two are linked by the polarization identity.
3. An analysis of where a typical complex CNN implementation breaks phase symmetry.
4. A no-go theorem for modulation-equivariant linear layers (Proposition 3), and a canonicalisation that gives exact modulation invariance anyway (Proposition 4).
5. Numerical verification of every claim (Sec. 3), a synthetic study of design choices (Sec. 4), and a real-data study on MSTAR SAR target recognition (Sec. 5).

---

## 2. Theory

### 2.1 The group

Shifts act on positions, (T_s z)[n] = z[n + s]. Phase acts on values, (R_phi z)[n] = e^{jphi} z[n]. The two commute, so G = Z^2 x U(1) is a direct product, and equivariance can be shown one factor at a time.

### 2.2 Proposition 1: phase-equivariant polyphase sampling

*If the selector score f(Poly_k z) is shift-invariant and phase-invariant, then PD and PU o PD are equivariant to G.*

**Proof.** Poly_k is complex-linear, so Poly_k(e^{jphi}z) = e^{jphi}Poly_k(z). A phase-invariant score then gives the same selected index k\* for z and e^{jphi}z. The output is therefore e^{jphi}PD(z), and likewise for PU o PD. Shift equivariance is the base paper's result. During training the Gumbel noise does not depend on z, so the statement holds sample by sample. (QED)

**Implementation requirements.** Every component of the network must respect the symmetry:

| requirement | reason |
|---|---|
| bias-free complex convolutions, including inside the selector | a complex bias b does not rotate: e^{jphi}(Wz) + b != e^{jphi}(Wz + b) |
| magnitude normalisation (divide each channel by the RMS of \|z\|, real gain) instead of complex batch normalisation | complex BN whitens Re and Im jointly with a 2x2 matrix and adds a complex shift; neither commutes with rotation |
| input normalisation by a real scale, never by subtracting a complex mean | a fixed complex offset breaks U(1) |
| circular (wrap-around) indexing for any spatial lag inside a polyphase component | zero padding breaks shift equivariance |
| a phase-invariant readout head (e.g. magnitudes or Hermitian features followed by real layers) | a head that maps Re and Im separately is not invariant, even if the selector is |
| modReLU, real low-pass filters, magnitude-based max-pooling | already equivariant |

### 2.3 Proposition 2: the generators of phase invariants

*The Hermitian products z_i*conj(z_j) generate all polynomial phase invariants of z in C^n. The Gram map z |-> zz^H separates phase orbits and is proper.*

**Proof sketch.**
- A monomial z^alpha*conj(z)^beta picks up the factor e^{jphi(|alpha|-|beta|)} under rotation, so it is invariant exactly when |alpha| = |beta|.
- Averaging over U(1) (the Reynolds operator) keeps only these monomials, and each factors into products z_i*conj(z_j).
- zz^H = ww^H holds if and only if w = e^{jphi}z.
- ||zz^H||_F = ||z||^2, so the map is proper. (QED)

**Corollary.** The Gram map embeds the quotient C^n/U(1) homeomorphically into the Hermitian matrices. So an MLP on the full Gram matrix can approximate any continuous phase-invariant function on compact sets.

**Scope.** Practical layers use low-rank, local Gram features and pool them by a global mean. They are a much smaller class than this corollary describes, so the corollary justifies the *per-location* features, not universality of the whole selector.

### 2.4 Norm and Hermitian features are the same family

By the polarization identity, for complex a and b,

  a*conj(b) = 1/4 Sum_{k=0..3} j^k |a + j^k b|^2.

Hence a Hermitian feature (Ay)[n]*conj((By)[n+delta]) is a signed linear combination of four squared magnitudes of complex convolutions. In other words, "Hermitian projection" = "one more complex convolution -> |*|^2 -> signed linear map".

Two consequences:
- **Norm is not phase-blind.** Because it is applied to complex *convolution outputs*, |Sum w*z| already depends on the relative phase between channels and neighbouring pixels. The Hermitian projection is not a fix for a Norm that "discards phase"; it is the complete generalisation of Norm-type features.
- **At matched kernels, "Norm^2 + linear" and "Hermitian" span the same function class.** Comparing them tests parametrisation and optimisation, not information content.

Related constructions exist: Co-Domain Symmetry (Singhal et al., CVPR 2022) uses a conjugate layer z_1*conj(z_2) for phase invariance, and SurReal (Chakraborty et al., TNNLS 2022) builds layers equivariant to complex scaling. What is specific here is the exact Z^2 x U(1) equivariance of polyphase sampling, and the completeness argument for selector and head features.

### 2.5 Signal-processing reading of the features

- **Zero lag.** On a polarimetric Pauli vector, the Gram features are the single-look coherency matrix T = kk^H, the standard input to polarimetric decompositions.
  - For dual-polarisation data with Jones vector (E_x, E_y), they are the Stokes parameters S_0 = |E_x|^2 + |E_y|^2, S_1 = |E_x|^2 - |E_y|^2, S_2 = 2 Re(E_x*conj(E_y)), S_3 = 2 Im(E_x*conj(E_y)).
  - Removing the global phase from a unit Jones vector is the Hopf map S^3 -> S^2 onto the Poincare sphere. For 3-channel data the quotient is CP^2, not S^2.
- **Lag 1.** The pooled product R_hat(1) = Sum z[n]*conj(z[n+1]) is the pulse-pair (correlation) estimator of local frequency, omega_hat = -arg R_hat(1). It is invariant to global phase but shifted by any phase ramp. Inside a polyphase component, lag 1 corresponds to lag 2 on the full grid, so the estimate aliases above pi/2. The literal frequency reading only applies at the first layer.
- **Circularity.** The coefficient kappa = |E[z^2]| / E[|z|^2] in [0, 1] measures how far a complex signal is from circular.
  - It is phase-invariant, and |E[z^2]|^2 is itself a (degree-4) invariant, so invariance loses nothing in principle.
  - Local Gram features pooled by a mean are, however, nearly blind to *global* non-circularity. A global branch |mean_n (Ay)[n]^2| restores it.
  - On finite tiles the estimator kappa_hat has a noise floor of about sqrt(pi/(2N_eff)) even for perfectly circular data, so measured values must be compared with a random-phase surrogate null, not with zero.

### 2.6 Doppler: a no-go theorem and a canonicalisation

On one circular axis of length N, a modulation (M_k z)[n] = e^{2pijkn/N} z[n] and a shift T_s satisfy

  T_s M_k = e^{2pijks/N} M_k T_s.

So shifts, modulations and global phase together generate a Heisenberg group, whose centre is U(1).

**Proposition 3 (no-go).** *A linear map that commutes with all shifts and all modulations is a multiple of the identity. With C channels, it is a 1x1 channel mixing I_N (x) A.*

**Proof.** Commuting with shifts makes the map circulant, hence diagonal in the Fourier basis. A modulation permutes the Fourier coefficients cyclically, which forces all diagonal entries to be equal. (QED)

So no CNN with spatial kernels can be modulation-equivariant, and the modulation has to be removed from the input instead (canonicalisation).

**Proposition 4 (canonicalisation composes with phase equivariance).** For each image axis a, let R_hat_a(z) = Sum_c Sum_n z_c[n]*conj(z_c[n + e_a]) be the channel-summed lag-1 autocorrelation.
- A modulation along axis a multiplies R_hat_a by a unit factor, and a modulation along the other axis cancels inside the product.
- Demodulating z by the frequency estimated from arg R_hat_a therefore removes the modulation.
- What remains after a shift is the shift *times a global phase*. A phase-equivariant network with an invariant readout absorbs that phase.

The composition is therefore exactly shift-equivariant and modulation-invariant on both axes.

Two versions are used:
- **Quantised.** The frequency is rounded to the nearest bin, which keeps the demodulated signal periodic, so circular-shift equivariance is preserved exactly. Off-grid offsets leave a residual of at most pi/N.
- **Unquantised.** The input is demodulated by the angles of R_hat_a themselves. A ramp e^{j(an + bm)} multiplies R_hat_h and R_hat_w by exactly e^{ja} and e^{jb}, so demodulation removes *any* linear ramp, including fractional ones. Used with phase-invariant features, this gives exact invariance to global phase plus arbitrary linear ramps (the `+dcanon` models in Sec. 5.3).
  - The price is exact circular-shift equivariance. Demodulating by a non-integer frequency leaves a non-periodic image, so a circular roll is no longer a pure shift after canonicalisation.
  - The two versions trade off exactly: the quantised one keeps circular shifts and handles only grid modulations; the unquantised one handles every linear ramp but loses exactness for circular shifts.

**Caveats.**
- Any canonicalisation into a discrete set is discontinuous somewhere. Here the frame is undefined where R_hat = 0, and the quantised version jumps at rounding ties. A soft (weighted) frame removes the jumps at extra cost.
- On tiles with low spectral coherence, |R_hat(1)|/R_hat(0) is small and the frame is noise-sensitive. A gate on this ratio is itself exactly invariant, but gated-off tiles lose modulation invariance.
- A Doppler centroid that *drifts* across the tile (as in un-deramped Sentinel-1 TOPS bursts) is a quadratic phase (a chirp), not a modulation. It must be deramped first.
- If the spectral centroid carries class information, canonicalisation removes it.

---

## 3. Numerical verification

Every statement in Sec. 2 was checked numerically with the scripts in `checks/` (numpy only). Most use a reimplementation of one complex LPS block (`checks/toy_lps.py`):
- complex convolutions, optional bias and complex batch normalisation, magnitude normalisation and modReLU;
- the selector with the Norm, PolyDec, MLP, MSoftmax and Hermitian projections;
- polyphase down/up-sampling and a real low-pass filter.

Weights are random, so these checks test exact structural properties, not accuracy.

### 3.1 Invariant theory and the polarization identity (`check_01_invariant_theory.py`)

| test | result |
|---|---|
| monomial z^alpha*conj(z)^beta picks up e^{jphi(\|alpha\|-\|beta\|)} | error 1.9e-15 |
| Reynolds averaging keeps exactly the \|alpha\| = \|beta\| terms | error 5.3e-16 |
| Gram matrix identical for z and e^{jphi}z; z recovered from zz^H up to phase | pass |
| equal moduli, different relative phase: \|z\| identical, Gram matrices differ (||DeltaG|| = 3.88) | pass |
| ||zz^H||_F = ||z||^2 | pass |
| Hermitian feature = linear combination of four \|conv\|^2 terms, lags (0,0), (1,0), (0,1) | error 8e-15 to 3e-14 |
| \|Sumz^2\|^2 = Sum_{n,m} (z_n*conj(z_m))^2 | pass |

### 3.2 Which design choices break the symmetry (`check_02_lps_equivariance.py`)

Each variant was tested on 288 random rotations (6 networks x 12 inputs x 4 angles, phi in {pi/4, pi/2, pi, 2}).

| variant | shift error | phase error (median) | selection flips under rotation |
|---|---|---|---|
| Norm, bias-free | 0 | 2.3e-16 | 0 % |
| PolyDec | 0 | 1.38 | 65 % |
| MLP | 0 | 1.38 | 60 % |
| MSoftmax | 0 | 1.39 | 79 % |
| Hermitian, circular lags | 0 | 2.3e-16 | 0 % |
| Hermitian, zero-padded lags | **1.45** | 2.3e-16 | 0 % |
| Norm + conv bias | 0 | 0.18 | 12 % |
| Hermitian + conv bias | 0 | 0.18 | 10 % |
| Hermitian + complex batch norm (eval) | 0 | 0.94 | 45 % |
| Hermitian + magnitude normalisation | 2e-16 | 3e-16 | 0 % |

Biases, complex batch normalisation and projections that treat Re and Im separately all break phase symmetry. A bias-free Norm selector is already phase-invariant. Spatial lags must wrap around.

### 3.3 Floating-point ties (`check_03_float32_ties.py`)

- In float32, rotating the input changes the logits by a relative 1.8e-7 to 5.6e-5.
- On smooth (oversampled) inputs, the gap between the two best polyphase scores can be as small as 1e-6, so an exactly invariant network can still flip a selection by rounding.
- No flips occurred in 1,800 trials per setting, but phase consistency should be reported as flip counts or measured in float64.
- Rotations by pi/2 and pi are exact only when applied as (a, b) |-> (-b, a) or as negation; computing e^{jpi/2} with `exp` gives 6.1e-17 + 1j.

### 3.4 Circularity (`check_04_circularity.py`)

- kappa is phase-invariant and ranged over [0.005, 0.966] on mixed circular and non-circular samples.
- Noise floor of kappa_hat on a perfectly circular 64x64 tile:

| input | mean kappa_hat | sqrt(pi/(2N_eff)) |
|---|---|---|
| white | 0.0195 | 0.0196 |
| 2x oversampled per axis | 0.0388 | 0.0392 |
| 4x oversampled per axis | 0.0803 | 0.0783 |
| 200-pixel region | 0.0882 | -- |

- Two fields with identical local statistics but kappa = 1.00 and kappa = 0.13 differ by only 2.4 % in pooled local Hermitian features. The global branch |mean(Ay)^2| separates them (0.597 vs 0.082) and is phase-invariant.

### 3.5 Pulse-pair estimator and Stokes parameters (`check_05_pulse_pair_stokes.py`)

| true omega | -arg R_hat(1) | after global phase | with ramp 0.3 | on a polyphase component |
|---|---|---|---|---|
| -1.00 | -1.005 | -1.005 | -0.705 | -1.002 |
| 1.00 | 1.002 | 1.002 | 1.302 | 0.999 |
| 2.00 | 2.001 | 2.001 | 2.301 | -1.144 (aliased) |
| 2.80 | 2.801 | 2.801 | 3.101 | -0.342 (aliased) |

The Stokes pure-state identity holds to 2.2e-16, and invariance under the Hopf map to 3.3e-16.

### 3.6 Datasets and cost (`check_06_numbers_budget.py`)

- The San Francisco ALOS-2 image (22608 x 8080) gives 44,478 non-overlapping 64x64 tiles. The 4200 x 2000 crop used for reconstruction experiments gives at most 2,015.
- The PolSF segmentation crop (box 736, 2832, 3520, 7888; 2784 x 5056 px) gives exactly 3,397 tiles.
- At the base paper's A100 timings, one PolSF training run costs 5.3 GPU-hours and one ALOS-2 run 0.31.

### 3.7 Doppler canonicalisation (`check_07_doppler_canonicalization.py`, `check_08_two_axis_gate.py`)

| test | result |
|---|---|
| dimension of the linear maps commuting with shifts and modulations (N = 8) | 1 (one channel) and 4 = C^2 (two channels), as Proposition 3 predicts; shifts alone: 8 and 32 |
| estimated frequency shifts by exactly k under a modulation | 0/300 failures; shifts: 0/300 |
| C(T_s M_k z) = e^{2pij(k+k_tilde)s/N}*T_s C(z) | error 5.5e-15 |
| canonicalised toy LPS network, modulation | error 1.1e-15, 0/20 selection flips; without canonicalisation: error 0.69, 14/20 flips |
| both axes, joint modulation | error 3.0e-15; cross-axis covariance 0/600 failures |
| off-grid residual | max 0.096 rad/sample, within the bound pi/N = 0.098 |
| frame stability under 20 dB noise | white speckle (\|R_hat(1)\|/R_hat(0) = 0.015): frame changes in 46 % of tiles; band-limited, SLC-like speckle (0.51): 0 % |
| coherence gate statistic | invariant to shift, phase and modulation to 4.4e-16; 0/100 gate flips under noise |
| chirp (drift of 2 bins across the tile) | output still changes by 8 %: drift is not removed |

### 3.8 Soft canonicalisation frame (`check_09_soft_frame.py`)

A weighted frame averages the network over neighbouring frequency bins:
- It is exactly modulation-invariant (1.3e-15) and shift-equivariant (1.6e-15).
- Across a rounding tie, it changes the output by a median of 0.0013, against 0.143 for the hard frame.
- It costs 2, 3 or 5 forward passes per tile (bandwidth h = 1.0, 1.5, 2.5).
- It does not improve robustness to additive noise (white speckle 0.094 vs 0.076; SLC-like 0.076 for both).

---

## 4. Synthetic experiments

### 4.1 Setup

**Data (`train/data.py`).** Each sample is a 64x64 tile of a 3-channel polarimetric (Pauli) vector, divided into random regions with one of 6 classes each.
- Pixels follow k = sqrttau*L_c*w, with K-distributed texture tau ~ Gamma(3, 1/3), complex Gaussian speckle w ~ CN(0, I), and L_c a class-specific Cholesky factor of the coherency matrix.
- Two pairs of classes are deliberately hard:

| class | coherency | what distinguishes it |
|---|---|---|
| surface | diag(1, 0.1, 0.05) | power |
| dihedral | diag(0.1, 1, 0.05) | power |
| volume | diag(0.5, 0.5, 0.5) | -- |
| improper volume | same as volume, non-circular speckle (kappa ~ 0.83) | only the pseudo-covariance E[kk^T] |
| coherent A | powers (0.6, 0.6, 0.05), correlation 0.9 between channels 1 and 2 | only the relative inter-channel phase |
| coherent B | same, correlation 0.9j | |

**Models (`train/models.py`).** Two-level LPS U-Nets with about 0.25 M parameters, on two backbones:
- **P (standard):** complex convolutions with bias, complex batch normalisation, modReLU.
- **G (phase-equivariant):** bias-free convolutions, magnitude normalisation, modReLU.

| model | backbone | selector projection | head features |
|---|---|---|---|
| P-Poly | P | PolyDec | PolyDec |
| P-Norm | P | Norm | Norm |
| P-MLP | P | MLP | MLP |
| G-Norm | G | Norm | Norm |
| G-Norm/HH | G | Norm | Hermitian |
| G-Herm | G | Hermitian with lags (0,0), (1,0), (0,1) | Hermitian |
| G-Herm0 | G | Hermitian, zero lag | Hermitian |

**Training.** AdamW (learning rate 2e-3, OneCycle schedule), 1000 steps, batch 32, Gumbel temperature annealed from 1 to 0.05. Every test tile gets a random global phase.

**Metrics.**
- Overall accuracy (OA) and per-class recall.
- Circular-shift consistency.
- Phase consistency (Ph.S): the share of pixels whose label is unchanged when the tile is multiplied by a random e^{jphi}.
- Selection flips: the share of tiles where any LPS choice changes under rotation.

### 4.2 Results (mean +/- std over 2 seeds)

**Random-phase training, 2000 tiles.**

| model | OA | coherent A/B recall | volume / improper recall | Ph.S | selection flips |
|---|---|---|---|---|---|
| P-Poly | 88.2 +/- 12.3 | 96.8 | 70.2 / 74.5 | 95.5 | 81.2 |
| P-Norm | 88.4 +/- 1.9 | 96.0 | 77.3 / 71.0 | 95.6 | 9.3 |
| P-MLP | 93.7 +/- 0.6 | 95.8 | 91.2 / 88.6 | 96.6 | 75.3 |
| G-Norm | 92.7 +/- 0.5 | 95.6 | 89.4 / 85.8 | >= 99.97 | 0.1 |
| **G-Norm/HH** | **95.3 +/- 0.0** | 96.6 | **93.8 / 92.7** | >= 99.97 | 0.1 |
| G-Herm | 91.6 +/- 5.6 | 96.5 | 82.0 / 83.1 | >= 99.97 | 0.1 |
| G-Herm0 | 94.7 +/- 0.3 | 96.3 | 92.7 / 91.4 | >= 99.97 | 0.1 |

**Small training set, 200 tiles.**

| model | OA | Ph.S |
|---|---|---|
| P-Poly | 80.2 +/- 0.4 | 91.3 |
| P-Norm | 89.7 +/- 4.4 | 95.8 |
| G-Norm | 90.0 +/- 4.2 | >= 99.97 |
| G-Herm | 92.0 +/- 3.3 | >= 99.97 |

**Phase shortcut: training at a fixed phase (phi = 0), testing at random phase.**

| model | OA, random phase | OA, phase 0 | improper-volume recall |
|---|---|---|---|
| P-Poly | 83.7 +/- 4.0 | 95.6 | **28.0** |
| P-Norm | 83.3 +/- 0.0 | 95.5 | **25.1** |
| P-MLP | 86.5 +/- 0.1 | 98.3 | **30.8** |
| G-Norm | 93.0 +/- 0.5 | 93.0 | 86.5 |
| G-Herm | 91.5 +/- 5.7 | 91.5 | 83.0 |

### 4.3 Findings

1. **Relative inter-channel phase is not what separates the models.** Every model, including Norm, separates coherent A from B at 94-97 %, as Sec. 2.4 predicts.
2. **The equivariant backbone gives most of the gain.** G-Norm beats P-Norm by 4.3 points, needs about 23 % less training time (109 vs 142 s), and is phase-consistent up to float32 rounding. Its residual Ph.S below 100 % comes from near-ties (Sec. 3.3); on a GPU, TF32 matrix arithmetic alone accounts for about 0.007 %.
3. **Hermitian features help in the head, not in the selector.**
   - Norm selector + Hermitian head is the best and most stable model (95.3 +/- 0.0).
   - Hermitian features in the selector made one of two training runs stall (95.5 and 87.6).
   - Comparing the first seed of each, the Hermitian selector with lags reaches 95.5 and the zero-lag version 95.0, i.e. no measurable benefit from lags.
4. **Phase-shortcut learning is large and invariance prevents it.** Trained at a fixed phase, non-invariant models learn the orientation of the speckle in the complex plane as a cue. At random test phase they lose the improper-volume class almost completely (25-31 % recall). The invariant models give identical results at any phase.
5. **Selection flips overstate the damage.** P-Poly flips 80 % of selections but changes only 4.5 % of pixel labels.
6. **The data-efficiency gain is modest.** At 200 tiles, invariant models lead P-Poly by about 10 points, but P-Norm is close to G-Norm, and the spread across seeds is large.

---

## 5. Real-data experiments: MSTAR

### 5.1 Setup

**Data.**
- MSTAR standard operating conditions: single-look complex X-band chips of 10 military vehicle classes.
- Training uses the 17 deg depression angle (3,671 chips); testing uses 15 deg (3,203 chips).
- Chips are stored as magnitude and phase and rebuilt as z = |z|*e^{jangle z}.
- They are centre-cropped to 128 px and compressed by log1p(|z|/s)*e^{jangle z}, which preserves phase equivariance; s is the training-set RMS amplitude.
- Networks see the central 96 px.

**Models.** All models except the last two compute real features first and then use the same real CNN with real LPS downsampling (`InvClassifier` in `train/models.py`).

| model | input to the real CNN | phase invariance |
|---|---|---|
| Real-Amp | \|z\| | exact (phase discarded) |
| Real-ReIm | [Re z, Im z], the usual practice | none |
| Real-ReIm+phaug | same, trained with random global phase | learned only |
| Inv-Herm | complex 5x5 filter bank -> zero-lag Hermitian features | exact |
| Inv-Coh | complex 5x5 filter bank -> normalised coherency + log power | exact |
| P-Norm | -- (fully complex LPS network, standard backbone) | none |
| G-Norm/H0 | -- (fully complex LPS network, equivariant backbone) | exact in exact arithmetic |

**Training.**
- 3,000 steps, batch 64, AdamW with OneCycle, Gumbel temperature annealed to 0.05, 3 seeds.
- Each model was trained on 100 % and on 20 % of the training chips; the fully complex models only on 100 %.

**Tests.** Each test applies a physical acquisition nuisance to every test chip. A single fixed set of nuisances is shared by all models, and evaluation runs in strict float32. "Consistency" is the share of chips whose predicted class is unchanged.

| test | physical meaning | simulation |
|---|---|---|
| phase | absolute phase is range modulo wavelength | random global phase per chip |
| displacement +/-k | target not centred | crop window moved k px in a random direction (a real, non-circular shift) |
| circular shift | the case covered by LPS theory | circular roll |
| Doppler k, axis a | residual Doppler or frequency offset | linear phase ramp of k frequency bins along image axis a |

### 5.2 Results (mean +/- std over 3 seeds)

| model | accuracy, 100 % data | accuracy, 20 % data | phase consistency | displacement +/-8 consistency | circular-shift consistency | accuracy under Doppler 4, axis 0 / axis 1 |
|---|---|---|---|---|---|---|
| **Real-Amp** | **92.1 +/- 0.9** | **82.1 +/- 2.2** | 100 | 96.3 | 100 | 92.1 / 92.1 |
| Real-ReIm | 84.5 +/- 0.5 | 72.1 +/- 1.0 | 96.3 (89.3 at 20 %) | 95.4 | 100 | 47.4 / 89.5 |
| Real-ReIm+phaug | 84.6 +/- 0.6 | 75.0 +/- 1.0 | 96.8 (96.1 at 20 %) | 95.1 | 100 | 48.5 / 88.7 |
| Inv-Herm | 85.0 +/- 0.5 | 69.7 +/- 2.1 | **100** | 95.1 | 100 | 48.5 / 89.1 |
| Inv-Coh | 84.8 +/- 0.8 | 73.8 +/- 2.4 | **100** | 95.0 | 100 | 58.0 / 90.6 |
| P-Norm | 68.6 +/- 1.2 | -- | 93.2 | 92.5 | 100 | 28.0 / 74.1 |
| G-Norm/H0 | 29.9 +/- 3.7 | -- | 97.6 (100 in float64) | 89.6 | 97.5 | 27.4 / 28.9 |

### 5.3 Amplitude + phase fusion, and Doppler

A second set of 36 runs (same protocol) asked two questions: do phase features add anything on top of amplitude, and can residual Doppler be removed?

**New models:**
- **Fuse-AmpCoh / Fuse-AmpHerm:** [|z|, coherency or Hermitian features] -> the same real CNN. Fully phase-invariant.
- **+dopaug:** during training, each chip gets a random linear phase ramp of up to +/-4 bins on both axes, plus a random global phase.
- **+dcanon:** the unquantised lag-1 canonicaliser of Sec. 2.6 (`DopplerCanon`), applied before the network. In float64 the output is unchanged (error <= 1e-19) under a ramp of 2.7 and -1.3 bins combined with a global phase.

| model | accuracy, 100 % | accuracy under Doppler 4, axis 0, 100 % | accuracy, 20 % | accuracy under Doppler 4, axis 0, 20 % |
|---|---|---|---|---|
| Real-Amp | **92.1 +/- 0.9** | **92.1** | **82.1 +/- 2.2** | **82.1** |
| Real-ReIm | 84.5 +/- 0.5 | 47.4 | 72.1 +/- 1.0 | 38.7 |
| Real-ReIm+dopaug | 87.3 +/- 0.5 | 85.0 | 79.5 +/- 0.2 | 77.5 |
| Inv-Coh | 84.8 +/- 0.8 | 58.0 | 73.8 +/- 2.4 | 42.8 |
| Inv-Coh+dopaug | **87.9 +/- 0.4** | 86.3 | **78.4 +/- 2.8** | 76.6 |
| Inv-Coh+dcanon | 86.1 +/- 1.3 | 86.1 (= clean) | 74.1 +/- 2.5 | 74.1 (= clean) |
| Fuse-AmpCoh | 85.5 +/- 0.7 | 57.4 | 73.3 +/- 2.1 | 46.9 |
| Fuse-AmpHerm | 84.5 +/- 0.2 | 49.9 | 71.0 +/- 3.0 | 38.5 |
| Fuse-AmpCoh+dcanon | 87.1 +/- 0.7 | 87.1 (= clean) | 74.3 +/- 2.5 | 74.3 (= clean) |

Consistency of the new models:
- **Phase:** 100 % for all invariant models.
- **Circular shift:** 100 % for the `+dopaug` and fusion models. The `+dcanon` models drop to 97.0-97.1 % (100 % data) and 95.0-95.5 % (20 % data), the expected cost of unquantised canonicalisation (Sec. 2.6).
- **Real +/-8 px displacement:** 92.1-95.5 % for every model, the same range as before.

### 5.4 Findings

1. **Amplitude alone is the most accurate input for single-channel target recognition.**
   - Real-Amp reaches 92.1 %, about 7 points above every model that uses phase.
   - Adding phase features to amplitude lowers accuracy to 84.5-85.5 %: the network learns phase-derived cues that do not carry over from the 17 deg training angle to the 15 deg test angle.
   - In single-look single-channel data, the class is carried by the amplitude pattern (target shape and shadow), and the phase behaves like speckle.
2. **Exact phase invariance costs no accuracy, and augmentation does not achieve it.**
   - Inv-Herm and Inv-Coh match the Re/Im network (85.0 and 84.8 vs 84.5 %) and never change their prediction when only the absolute phase changes.
   - The Re/Im network changes it on 3.7 % of chips (10.7 % with 20 % data).
   - Training with random phase, which is exactly the tested transformation, only reduces this to 3.2 %.
3. **The LPS shift guarantee does not cover real displacement.** Every LPS model without the unquantised canonicaliser is 100 % consistent under circular shifts. When the target really moves 8 px inside the chip, every model changes its prediction on about 4-5 % of chips. Real displacement brings new content in at the borders, which the guarantee does not cover.
4. **Residual Doppler is the most damaging nuisance for phase-using models.**
   - A 4-bin ramp along axis 0 roughly halves their accuracy; along axis 1 it costs 2-10 points.
   - The canonicaliser removes the effect exactly: Doppler accuracy equals clean accuracy on every seed, and clean accuracy is slightly higher than without it (86.1 vs 84.8 %; 87.1 vs 85.5 %).
   - In exchange, consistency under *circular* shifts falls to 95-97 %. On real chips this matters less than the Doppler gain, since real displacement is not circular anyway.
   - Doppler augmentation reaches about 98 % of that robustness, with the best phase-using accuracy (87.9 %). Part of its gain is regularisation: the Re/Im network at 20 % data goes from 72.1 to 79.5 %.
5. **Fully complex LPS networks fail on real speckled data.**
   - P-Norm reaches 68.6 % and G-Norm/H0 29.9 %, against 84-92 % for networks that form real features first.
   - With random per-pixel phase, complex convolutions sum random phasors before any nonlinearity can form intensity-like features. The bias-free equivariant backbone has even less freedom to compensate.
   - Changing learning rate, pooling, stem size, width or selection hardness did not fix this; computing invariants first did.
6. **Exact invariance also requires a well-conditioned network.**
   - In float32, G-Norm/H0 keeps its prediction on 93.6, 100 and 99.3 % of chips under rotation (three seeds), and its logits change by up to 98 %.
   - In float64, all three seeds reach 100 %, with a logit change of about 4e-6. The architecture is invariant, but the trained network amplifies rounding errors of about 1e-7 into changes of order 1.
   - The same weights give 30.5 % accuracy on one GPU and 26.0 % on another.
   - Inv-Herm, by contrast, is at 100 % in both precisions on all seeds (logit change 2-3e-6 in float32, about 3e-7 in float64).

---

## 6. Discussion

**What the evidence supports.**
- A fully G-equivariant LPS pipeline is correct, cheap to build, and immune to phase-shortcut learning.
- Gram/coherency features are best understood as the complete generalisation of Norm, not as a remedy for a phase-blind Norm. The baseline that matters is Norm on the equivariant backbone, which delivers most of the gain.
- Hermitian features belong in the readout head more than in the selector.
- On real single-look data, phase invariance must come before any complex-valued depth: compute exact invariants, then use real layers.
- Residual Doppler can be removed exactly and cheaply with the lag-1 canonicaliser. The quantised form keeps circular-shift exactness; the unquantised form covers fractional ramps.
- Exactness claims should be reported as flip counts, in float64, together with the conditioning of the trained network.

**What the evidence does not yet support.**
- An *accuracy* benefit from phase. On MSTAR the value of the invariant design is guaranteed robustness, not accuracy: amplitude remains the best input. The natural test is multi-channel data, where cross-channel Hermitian terms carry information that amplitude does not: polarimetric segmentation on PolSF and San Francisco ALOS-2.

**Limitations.**
- The synthetic study used 2 seeds and 1000 steps.
- MSTAR is single-channel, with a single train/test split by depression angle.
- No experiment covers fractional (sub-pixel) shifts.

---

## 7. Future work

- **Polarimetric data (PolSF / San Francisco ALOS-2).** Code is ready in `experiments/realdata/` (driver `experiments/run_realdata.sh`):
  - kappa_hat of real classes against surrogate nulls;
  - Doppler and coherence statistics per tile;
  - phase sensitivity of the released base-paper models, per class, with selector and head separated;
  - a test of whether that sensitivity concentrates in non-circular classes.

  The public source of these datasets (the IETR PolSARpro server) was unreachable throughout this work. The full-polarimetric ALOS-PALSAR archive at NASA ASF is an alternative source of real multi-channel complex data.
- **Synthetic follow-ups** (code in `experiments/local/`, driver `experiments/run_local.sh`):
  - the full selector x head 2x2 design with 5 seeds and 3000 steps;
  - the normalised coherency projection on the synthetic task;
  - whether the phase shortcut requires a non-circular class;
  - a float32 / TF32 / float64 comparison on the synthetic models.
- **Displacement and Doppler together.** No model here is robust to real (non-circular) displacement, and neither LPS nor the canonicaliser covers it. A canonicaliser for displacement and modulation jointly is open.
- **Chirps.** Doppler drift across a tile needs quadratic-phase (deramping) treatment before canonicalisation.

---

## 8. Reproducing the results

| part | code | command |
|---|---|---|
| Theory checks (Sec. 3) | `checks/check_01` ... `check_09`, toy network `checks/toy_lps.py` | `uv run python checks/check_0X_<name>.py` |
| Synthetic experiments (Sec. 4) | `train/data.py`, `train/models.py`, `train/train.py`, `train/run_experiments.py`, `train/summarize.py`; results in `train/results/grid.jsonl` | `cd train && uv run python run_experiments.py && uv run python summarize.py` (about 1.5 h on a laptop GPU) |
| MSTAR (Sec. 5) | `experiments/mstar/mstar.py` (`prepare`, `grid --grid base\|ab`, `reeval`, `summarize`); details in `experiments/mstar/README.md`; per-run metrics in `experiments/mstar/results/results.jsonl` and `results_v2.jsonl`; tables in `experiments/mstar/results/MSTAR_RESULTS.md` | `uv run python experiments/mstar/mstar.py prepare && uv run python experiments/mstar/mstar.py grid`, or on Kaggle: `GRID=ab NSHARDS=4 bash experiments/mstar/kaggle_push.sh push\|status\|fetch` |
| float32 vs float64 check (Sec. 5.4, finding 6) | `experiments/mstar/checks/gnorm_f64.py` | `uv run python experiments/mstar/checks/gnorm_f64.py G-Norm_H0 Inv-Herm` |
| Future work (Sec. 7) | `experiments/realdata/`, `experiments/local/` | `bash experiments/run_realdata.sh`, `bash experiments/run_local.sh` |

The MSTAR data comes from the Kaggle dataset `scream11/mstar-complex-mat`. The base paper is in `paper/`.

---

## References

1. Q. Gabot, T.-Y. Lim, J. Fix, J. Frontera-Pons, C. Ren, J.-P. Ovarlez. Shift-Equivariant Complex-Valued Convolutional Neural Networks. arXiv:2511.21250, 2025.
2. R. Rojas-Gomez, T.-Y. Lim, A. Schwing, M. Do, R. Yeh. Learnable Polyphase Sampling for Shift Invariant and Equivariant Convolutional Networks. NeurIPS 2022.
3. A. Chaman, I. Dokmanic. Truly Shift-Invariant Convolutional Neural Networks. CVPR 2021.
4. U. Singhal, Y. Xing, S. X. Yu. Co-Domain Symmetry for Complex-Valued Deep Learning. CVPR 2022.
5. R. Chakraborty, Y. Xing, S. X. Yu. SurReal: Complex-Valued Learning as Principled Transformations on a Scaling and Rotation Manifold. IEEE TNNLS 33(3):940-951, 2022.
6. H. Michaeli, T. Michaeli, D. Soudry. Alias-Free Convnets: Fractional Shift Invariance via Polynomial Activations. CVPR 2023.
7. N. Dym, H. Lawrence, J. W. Siegel. Equivariant Frames and the Impossibility of Continuous Canonicalization. ICML 2024.
8. S.-O. Kaba, A. K. Mondal, Y. Zhang, Y. Bengio, S. Ravanbakhsh. Equivariance with Learned Canonicalization Functions. ICML 2023.
9. P. J. Schreier, L. L. Scharf. Statistical Signal Processing of Complex-Valued Data. Cambridge University Press, 2010.
10. K. El-Darymli, C. Moloney, E. W. Gill, P. McGuire, D. Power. On circularity/noncircularity in single-channel SAR imagery. OCEANS 2014.
11. Y.-H. Zhao, P. Liu. Adaptive Ship Detection for Single-Look Complex SAR Images Based on SVWIE-Noncircularity Decomposition. Sensors 18(10):3293, 2018.
12. C. Trabelsi et al. Deep Complex Networks. ICLR 2018.
13. J.-S. Lee, E. Pottier. Polarimetric Radar Imaging: From Basics to Applications. CRC Press, 2009.
14. X. Liu, L. Jiao, F. Liu, D. Zhang, X. Tang. PolSF: PolSAR Image Datasets on San Francisco. International Conference on Intelligence Science, 2022.
