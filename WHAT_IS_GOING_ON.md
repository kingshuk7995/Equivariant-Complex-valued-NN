# What is going on in this project?

A guide for the three of us. It assumes you know basic programming and basic machine learning (what a CNN is, what training and accuracy mean). It does not assume you know anything about radar. Every technical term is explained the first time it appears, and there is an alphabetical glossary in Section 8.

All numbers in this document come from the repo's own result files (mainly `WRITEUP.md`, which is the authoritative report). If this document and `WRITEUP.md` ever disagree, trust `WRITEUP.md`. `RESULTS.md` is an older report and is partly outdated.

## Contents

1. Summary
2. Radar and SAR background, from zero
3. Machine-learning background
4. The theory in plain words
5. The models
6. The experiments and results
7. So what? What we can and cannot claim
8. Glossary
9. Repo map and how to reproduce

---

## 1. Summary

The project asks: **if an image is complex-valued (every pixel has an amplitude and a phase, as in radar images), can we build neural networks that respect the physical symmetries of such images exactly, and does that help on real data?**

We started from a recent paper (Gabot et al., 2026) that makes complex-valued CNNs exactly shift-equivariant using a trick called learnable polyphase sampling (LPS). We extended the theory to also handle global phase rotations, residual Doppler, and platform-motion errors. We then tested everything on three real radar datasets (MSTAR, Sentinel-1 S1SLC_CVDL, and PolSF AIRSAR San Francisco), plus a synthetic one.

Main takeaways:

1. **The math works and is verified.** The proofs were checked numerically to about 1e-15 (machine precision in float64) in `checks/`.
2. **Fully complex networks failed on real single-look radar images.** Raw radar data is very noisy (speckle). Stacking complex convolutions on it learned badly (29.9 % to 68.6 % on MSTAR), and one model was also numerically fragile. The fix was "invariant-first": compute exact phase-invariant features in the first layer, then use a normal real-valued CNN.
3. **Phase information is not always useful.** On clean single-channel MSTAR and on dual-pol Sentinel-1 data (HH+HV), a network that sees only amplitude is as good or better. On quad-pol PolSF data, adding the phase-based features beat power-only features in every one of 20 paired comparisons (about +2 to +3 points overall accuracy).
4. **We made and corrected a mistake.** Our first motion-blur experiment applied the blur in the wrong order (after the amplitude compression), which exaggerated how much phase models help and made our canonicalizer look bad. The corrected experiment shows that a classical autofocus algorithm (PGA) plus an amplitude CNN is the best defense (about 88 % under every blur), and phase models are only modestly more robust.

---

## 2. Radar and SAR background, from zero

### 2.1 Radar and SAR

**Radar** sends out a radio pulse and listens for the echo. The time the echo takes to return tells you the distance to whatever reflected it. The strength of the echo tells you how strongly it reflected. Radar provides its own illumination, so it works at night, and radio waves of the wavelengths used pass through clouds and rain. That is why satellites and aircraft use radar for earth observation when optical cameras would see nothing.

A single radar antenna gives poor resolution along the direction of travel, because a small antenna produces a wide beam. **Synthetic aperture radar (SAR)** fixes this using motion. A plane or satellite flies along a line and sends pulses all the time. The echoes from many positions along the path are combined by computer as if they came from one very long antenna. A long antenna means a narrow beam, which means fine resolution. The antenna is "synthetic" because it never physically exists.

The two image directions have names:

- **Range**: the direction pointing away from the radar toward the scene (across the track). Resolution here comes from the pulse itself.
- **Azimuth**: the direction the platform flies (along the track). Resolution here comes from the synthetic aperture.

In MSTAR images we do not know which image axis is azimuth, which matters later. For the autofocus work, axis 0 is probably azimuth (Section 6.3).

### 2.2 Complex images: amplitude and phase

The echo is a wave, and a wave has both a strength and a timing. We store each pixel as a **complex number** $z = |z| e^{j\theta}$. The **amplitude** $|z|$ is how strong the echo is, and the **phase** $\theta$ (an angle) is how far into its oscillation cycle the wave was when it came back. (Radar people write $j$ for the imaginary unit, where mathematicians write $i$.)

What phase means physically: the wave travels to the target and back, a distance of twice the range. The phase is that distance **modulo the wavelength**. The wavelength is only a few centimetres, so moving the sensor by a centimetre changes the phase completely. Consequently the **absolute phase of a single pixel is essentially arbitrary**. Only phase *differences* (between channels, between neighbouring pixels, or between two acquisitions) carry reliable information. This idea, "the global phase does not matter, only relative phase does", is central to the whole project.

A picture usually shown to people is the amplitude image (the grey-level picture). A **single-look complex (SLC)** image keeps the full complex value at the original resolution. A **multilook** image averages several neighbouring looks (several pixels' products, or several sub-apertures) to reduce noise, which also loses the raw complex values. Multilooking trades resolution for smoothness.

### 2.3 Speckle

Each resolution cell on the ground contains many small scatterers (leaves, stones, roof tiles). Their echoes add up with random relative phases, sometimes reinforcing and sometimes cancelling. The result is a grainy salt-and-pepper look called **speckle**. It is not sensor noise: it is a real physical interference effect, and it is multiplicative (brighter areas have stronger speckle).

Two consequences matter for us:

- In an SLC image, the phase of a single pixel looks **random**, because it depends on the exact arrangement of scatterers inside the cell.
- A complex-valued network that stacks many linear complex filters on such data keeps summing random phasors, and can fail to learn anything useful. We observed this (Section 6.2).

Averaging neighbouring pixels (multilooking) tames speckle, which is why the PolSF data (4-look) behaves better than single-look data.

### 2.4 Polarization

A radio wave oscillates in a particular plane. This is its **polarization**. Radars usually transmit and receive in two orientations: **H** (horizontal) and **V** (vertical). Each combination gives a separate image channel:

- **HH**: transmit H, receive H.
- **VV**: transmit V, receive V.
- **HV**: transmit H, receive V (the **cross-pol** channel; VH is the same by reciprocity for most targets).

HH and VV are the **co-polarized** channels, and HV is **cross-polarized**.

- **Single-pol** SAR has one channel (MSTAR is like this).
- **Dual-pol** has two channels, for example HH+HV (the Sentinel-1 data we use).
- **Quad-pol** has all four (HH, HV, VH, VV; in practice three, since HV and VH agree). Using quad-pol data is called **PolSAR** (polarimetric SAR).

Different surfaces scatter the polarizations differently. Three classic **scattering mechanisms**:

- **Surface (single-bounce) scattering**: the wave bounces once off a flat surface such as bare soil or calm water. HH and VV echoes are in phase (relative phase near 0).
- **Double-bounce scattering**: the wave bounces off the ground and then off a vertical wall (or the reverse), which is typical of buildings. HH and VV end up about half a cycle apart (relative phase near $\pi$).
- **Volume scattering**: the wave bounces many times inside a cloud of random scatterers such as a forest canopy. This produces a strong HV echo.

**The covariance (or coherency) matrix.** For a pixel with scattering vector $k = [S_{HH}, \sqrt{2}S_{HV}, S_{VV}]$ (the $\sqrt{2}$ is a normalization), the matrix $C = \langle k k^H \rangle$ collects every product of two channels, e.g. $S_{HH}\,\overline{S_{VV}}$. The overline means complex conjugate (flip the sign of the phase), and $\langle\cdot\rangle$ means average over neighbouring looks. The diagonal holds the three channel powers. The off-diagonal entries are the **correlations between channels**, and each has a magnitude and a phase. The coherency matrix is the same information in a different basis (the Pauli basis). Almost all classical PolSAR analysis is built on this matrix.

**Why the HH–VV phase separates surface from double-bounce.** The correlation $\langle S_{HH}\overline{S_{VV}}\rangle$ has a real part that is positive for surface scattering (phase near 0) and negative for double bounce (phase near $\pi$). Two areas can have the same HH and VV *powers* and still be told apart by this phase. In PolSF, we exploit exactly this.

**Reflection symmetry.** For natural distributed areas (forest, farmland, water, many unrotated urban areas), the terrain looks statistically the same when mirrored left to right. This implies the correlation between a co-pol channel and the cross-pol channel is about zero: $\langle S_{HH}\overline{S_{HV}}\rangle \approx 0$. So in a **HH+HV dual-pol** product, the only cross term is (almost) zero on average, and there is no cross-channel phase information to exploit. This is our explanation for the negative Sentinel-1 result (Section 6.5). The informative term, HH–VV, needs HH and VV together, so you need quad-pol or dual-co-pol data.

### 2.5 Doppler, residual Doppler and defocus

A moving platform sees scatterers at different angles, and the echo frequency shifts accordingly (the **Doppler effect**). SAR processing uses this to focus the image in azimuth. If the processor estimates the Doppler centre slightly wrong, the leftover is a **residual Doppler**: the whole complex image gets multiplied by a **linear phase ramp** $e^{j(an+bm)}$, where $n,m$ are pixel coordinates. This is like a constant frequency offset. Unlike a global phase, it changes the pixel values in a position-dependent way.

**Platform-motion errors** are different. If the aircraft or drone wobbles off its assumed straight path, the azimuth processing is slightly wrong in a more complicated way: every azimuth frequency gets multiplied by some unknown phase $e^{j\phi(k)}$. A smooth quadratic $\phi$ is the textbook **defocus**: the image blurs along azimuth. Unlike a global phase or linear ramp, this phase error spreads energy between pixels, so even the plain amplitude picture $|z|$ becomes blurry and an amplitude-only classifier suffers.

**Autofocus** is the family of algorithms that estimate that unknown phase error from the image itself and remove it. **Phase gradient autofocus (PGA)** is the classic one (Wahl et al., 1994). Intuitively: bright point-like scatterers in a focused image should appear as sharp spikes. In a defocused image each of them is smeared by the same unknown phase error. In every range line, PGA shifts the brightest sample to the centre and windows around it, and estimates how the phase changes along the azimuth frequency axis (the phase gradient) by averaging across range lines. It then integrates that gradient and removes it. It repeats a few iterations (we use 4).

---

## 3. Machine-learning background

**CNN.** A convolutional neural network applies the same small filters at every location of an image. This makes it (roughly) **translation equivariant**.

**CVNN.** A complex-valued neural network has complex weights and activations. It can use phase directly instead of splitting the data into two real channels (real and imaginary part, "Re/Im").

**Invariance versus equivariance.** A function $f$ is **invariant** to a transformation if applying the transformation to the input does not change the output at all. Example: an image classifier should output the same label if you shift the picture a bit. A function is **equivariant** if transforming the input transforms the output in the matching way. Example: if you shift a cat photo to the right, a segmentation map (a per-pixel output) should shift to the right too. Invariance is the special case where the output transformation does nothing. Classifiers want invariance. Intermediate feature maps are usually equivariant.

**Shift equivariance and strided downsampling.** Convolutions are shift-equivariant, but downsampling by stride 2 breaks this: if you shift the input by one pixel, the stride-2 grid now picks different samples, and the outputs may be unrelated. A tiny example: a spike at position 0 survives a stride-2 subsampling, but the same spike shifted to position 1 gets thrown away.

**Polyphase components and LPS.** Subsampling a 2D grid by 2 can start at four possible offsets. These four sub-grids are the **polyphase components**. **Learnable polyphase sampling (LPS)** (Rojas-Gomez et al., 2022) scores the four components with a small network and keeps the best-scoring one. If the score itself does not change when the input is shifted, then a shifted input picks the shifted sub-grid and the whole pipeline becomes **exactly** shift equivariant (for circular shifts). The choice is made differentiable during training with a **Gumbel softmax**, a standard trick that makes picking one of several options smooth enough to train by gradient descent (a temperature, which we anneal from 1 down to 0.05, controls how sharp the pick is).

**Circular shift.** A shift where the part that falls off one edge re-enters at the opposite edge. The LPS guarantees are exact only for this idealised kind of shift. A real displacement of a target brings in new border content (see the "crop" results).

**Global phase invariance (U(1)).** Multiplying every pixel by the same $e^{j\phi}$ rotates all phases equally. The set of all these rotations is the group called **U(1)** (the circle group). Because absolute phase is arbitrary (Section 2.2), a good classifier should give the same answer for $z$ and $e^{j\phi}z$.

**The group $G = \mathbb{Z}^2 \times U(1)$ in plain words.** $\mathbb{Z}^2$ stands for all whole-pixel shifts in two directions, and U(1) is the global phase rotation. $G$ is "both kinds of symmetries together". Shifts and phase rotations do not interfere with each other (apply them in either order, get the same result), which is why the combined group is a simple product. "$G$-equivariant" means respecting both.

**Canonicalization.** Instead of building a network that is symmetric by design, first transform the input into a standard ("canonical") form that is the same for all versions of the input related by the nuisance. Example: if the only thing that varies is the direction a document is rotated, rotate every document until the text is horizontal, then classify. The network then never sees the nuisance. For us, canonicalization means estimating a phase ramp or phase error from the data and undoing it.

**Over-quotienting.** The risk of canonicalization: if the nuisance group is large, mapping every version to one standard form may also throw away real information that distinguishes classes. Our autofocus canonicalizer shows this (Section 6.3).

**Data augmentation versus built-in invariance.** Augmentation shows the network randomly transformed training examples and hopes it learns the invariance. It is approximate and costs capacity. Built-in invariance (by architecture or canonicalization) is exact by construction: consistency is 100 %, not 96 %.

**float32 versus float64, and rounding.** float32 numbers carry about 7 decimal digits, float64 about 16. Mathematically exact invariance can fail in float32 because of rounding errors, and if the network is **ill-conditioned** (tiny input changes get amplified a lot), a rounding error of $10^{-7}$ can grow to a visible change. We saw a model amplify rounding by about $10^7$ times.

**Seeds and mean ± std.** Training involves randomness (initial weights, data order, random noise in the selector). A **seed** fixes that randomness. Running 3 or 5 seeds and reporting the mean and standard deviation ("92.1 ± 0.9") shows how much a result changes from run to run. Differences smaller than the std are not trustworthy.

---

## 4. The theory in plain words

The theory (WRITEUP.md Section 2) has four main statements. All were checked numerically (`checks/check_01` to `check_11`), typically reaching errors around $10^{-15}$ to $10^{-16}$ in float64, which is the limit of the number format.

**Proposition 1: phase-equivariant LPS.** If the LPS selector's score is both shift-invariant and phase-invariant, then the whole polyphase down/up-sampling is exactly equivariant to $G$. Why it matters: the original complex LPS only handles shifts. If the selector's score changes when you rotate the phase, the network might pick a different sub-grid for a phase-rotated image. We found (`check_02`) that many standard CVNN building blocks break phase symmetry: the selector choice flipped in 65 % (PolyDec), 60 % (MLP) and 79 % (MSoftmax) of random-rotation tests, and also with convolution biases (10 to 12 %) and complex batch normalization (45 %). The fix is to build every layer so it commutes with a phase rotation: no biases, magnitude normalization (MagNorm) instead of complex batch norm, circular padding, real input scaling, and a phase-invariant readout. With these, flips were 0 % and errors about $10^{-16}$.

**Proposition 2: Hermitian products are the complete phase invariants.** The products $z_i \overline{z_j}$ (called **Hermitian** products, because the matrix $z z^H$ equals its own conjugate transpose) generate all the polynomial features that do not change under $z \mapsto e^{j\phi}z$. The matrix $zz^H$ also keeps everything about $z$ except the global phase: from it you can recover $z$ up to a global phase. So these features are "everything that is left once you throw away the arbitrary phase, and nothing else". For a polarimetric pixel this is the covariance/coherency matrix. For dual-pol it gives the **Stokes parameters** (four real numbers describing the polarization state: total power, the difference of the two powers, and the real and imaginary parts of the cross term).

A related fact is the **polarization identity**: $a\bar b$ equals a signed sum of four squared magnitudes $|a + j^k b|^2$. It means a "Hermitian" feature and a "norm of a complex convolution" feature span the same function class. So the common belief that taking magnitudes throws away phase is only partly true: a magnitude *after a complex convolution* already contains relative phases.

**Proposition 3: Heisenberg no-go.** On a circular axis, a shift $T$ and a frequency modulation $M$ (multiplying by a phase ramp) do not commute: doing them in different orders gives answers that differ by a phase factor. The proposition proves that the only linear layers commuting with both are trivial (a scalar, or $1\times1$ channel mixing). So no useful CNN layer can be both shift-equivariant and equivariant to a Doppler ramp. Therefore, **Doppler must be removed by canonicalization** before the network.

**Proposition 4: Doppler canonicalizer and autofocus canonicalizer.**

- *Lag-1 Doppler canonicalizer* (`+dcanon`): a phase ramp multiplies the neighbour-product $\sum z[n]\overline{z[n+1]}$ by a known factor. Measure that product's angle, divide the image by the matching ramp, and the ramp is gone, exactly, even for fractional ramps. (This is the same as the classical "pulse-pair" frequency estimator.)
- *Autofocus canonicalizer* (`+afcanon`): the same idea in the azimuth frequency domain. The product of neighbouring frequencies cancels the unknown phase error up to a global phase, for *any* error shape: quadratic, sinusoidal or random. It is exact (check_10: error $10^{-14}$). But it is over-quotienting: it maps every defocused version of a scene to one canonical phase state, which is not necessarily the focused picture, and it destroys azimuth spectral phase that may carry class information.

One more rule from this theory, learned the hard way: **order of operations**. A phase error acts on the linear complex signal. Amplitude compression such as $\log(1+|z|)$ does not commute with the azimuth Fourier transform, so any defocus simulation, autofocus, or canonicalizer must run before the compression (Section 6.3).

---

## 5. The models

### 5.1 Two ideas used throughout

**Invariant-first.** Instead of stacking complex layers, the first layer is a learned bank of complex 5x5 filters followed immediately by exact phase-invariant features (Hermitian products or normalized coherency). Everything after that is an ordinary real-valued CNN with a real LPS downsampling. The result is exactly phase-invariant and exactly circular-shift invariant, and it learns normally.

**Why fully complex networks failed on speckled data.** In a single-look image each pixel's phase is random (Section 2.3). A deep stack of complex linear filters keeps adding up random phasors, so useful intensity-like features form slowly or not at all. Our P-Norm reached 68.6 % and G-Norm/H0 only 29.9 % on MSTAR, versus 92.1 % for a plain CNN on amplitude. Computing invariants first avoids this.

### 5.2 Model table

All real-data classifiers except the last two end in the same real CNN with real LPS (`train/models.py:InvClassifier`). "+x" in a name is an add-on to the base model.

| Name | Plain explanation |
|---|---|
| **Real-Amp** | Real CNN fed the amplitude $\|z\|$ only. Phase is thrown away. Invariant to phase by construction. |
| **Real-ReIm** | Real CNN fed two channels, Re and Im. The common practice. Not phase-invariant. |
| **+phaug** | Trained with a random global phase added to every training image (augmentation, approximate invariance). |
| **+dopaug** | Trained with random Doppler ramps (plus a global phase) added. Approximate Doppler robustness. |
| **+defaug** | Trained with random platform-motion (defocus) phase errors added. |
| **+dcanon** | Apply the exact lag-1 Doppler canonicalizer to the input first. |
| **+afcanon** | Apply the exact autofocus canonicalizer (on both image axes) first. Exactly invariant to any azimuth phase error, but over-quotients. |
| **+pga** | Apply classical phase gradient autofocus (4 iterations) first, then the amplitude CNN. Used with Real-Amp. |
| **Inv-Herm** | Invariant-first: learned complex filter bank, then zero-lag Hermitian products, then real CNN. |
| **Inv-Coh** | Invariant-first with normalized coherency matrix plus log power as features instead. Bounded and less sensitive to brightness. |
| **Fuse-AmpCoh / Fuse-AmpHerm** | The amplitude $\|z\|$ concatenated with the Inv-Coh or Inv-Herm features, to test "amplitude plus phase". |
| **P-Norm** | Fully complex LPS network with the standard backbone (conv biases, complex batch norm) and a norm-based selector. Not phase-equivariant. |
| **G-Norm/H0** | Fully complex LPS network with our $G$-equivariant backbone (bias-free, MagNorm, circular padding) and a zero-lag Hermitian head. Exact in theory, ill-conditioned in float32. |
| **PolSF: Pow** | Per-pixel features: log of the three channel powers only. The "amplitude" model. |
| **PolSF: Pow+Mag** | Powers plus the magnitudes of the three channel correlations (no phase). |
| **PolSF: Pow+HHVV** | Powers plus the real and imaginary part of the HH-VV correlation. |
| **PolSF: Pow+Coh** | Powers plus real and imaginary parts of all three correlations (the full normalized covariance matrix). |

The synthetic experiment uses other names: `P-*` (standard backbone) and `G-*` (equivariant backbone) with different selectors and heads (Poly, Norm, MLP, Herm), e.g. `G-Norm/HH` (norm selector, Hermitian head). Two terms used in the model comments: **MagNorm** (normalize each channel by the RMS of its magnitude with a real gain; commutes with phase rotation) and **modReLU** (a complex activation: apply a ReLU-style threshold to the magnitude and keep the phase; commutes with phase rotation).

---

## 6. The experiments and results

Counts of runs given in WRITEUP.md: MSTAR 72, MSTAR autofocus 36, S1SLC 30, PolSF 40.

### 6.1 Synthetic PolSAR

**Question.** Does making an LPS network exactly phase-equivariant help, and what exactly breaks it?

**Data.** Computer-generated 64x64 tiles with three channels (Pauli basis) and speckle. Six classes: surface, dihedral (double bounce), volume, an "improper volume" (same covariance matrix as volume but non-circular, kappa about 0.83) and two "coherent" classes (coherent A and B) that have identical channel powers and differ only in a relative phase (0.9 versus 0.9j). So some classes can *only* be separated using phase.

**What was done.** Small LPS U-Nets (about 0.25 M parameters), 2 seeds, 1,000 steps, comparing standard-backbone ("P") and equivariant-backbone ("G") models, with a normal run and a stress test: train with phase fixed at 0 and test with random phase.

**Key numbers** (overall accuracy, OA):

| Model | OA (%) | Selection flips (%) |
|---|---|---|
| P-Norm | 88.4 ± 1.9 | 9.3 |
| P-MLP | 93.7 ± 0.6 | 75.3 |
| G-Norm | 92.7 ± 0.5 | 0.1 |
| G-Norm/HH (best) | 95.3 ± 0.0 | 0.1 |

In the stress test, improper-volume recall fell to 25 to 31 % for the P models and stayed at 83 to 86.5 % for G models.

**Conclusion.** The equivariant backbone accounts for most of the gain (G-Norm beat P-Norm by 4.3 points, and trained about 23 % faster). Hermitian features are best placed in the readout head, not inside the Gumbel selector (which became unstable on one seed). Honest caveat: this is only a 2-seed, 1,000-step pilot, on synthetic data; the larger prepared grid (`experiments/run_local.sh`) was never run.

### 6.2 MSTAR target recognition

**Question.** On a real, classic radar benchmark, do phase-aware networks beat amplitude-only ones?

**Dataset.** **MSTAR** is the standard SAR automatic target recognition benchmark: X-band single-look complex "chips" (small image crops) of 10 military vehicle classes. We use the standard operating conditions split: train on images taken at a 17 degree depression angle (3,671 chips) and test at 15 degrees (3,203 chips). Chips are centre-cropped to 96 pixels and compressed with $\log(1+|z|/s)\,e^{j\angle z}$ (the amplitude is compressed, the phase is kept).

**What was done.** 3 seeds, 3,000 steps, batch 64, strict float32 evaluation, at 100 % and 20 % of the training data. We also test nuisances: random global phase, a ±8 pixel crop shift, a circular roll, and a Doppler ramp of 4 bins.

**Key numbers** (accuracy at 100 % and 20 % of training data):

| Model | 100 % | 20 % | Phase consistency (100 %) | Doppler-4 accuracy, axis 0 (100 %) |
|---|---|---|---|---|
| Real-Amp | 92.1 ± 0.9 | 82.1 ± 2.2 | 100 | 92.1 |
| Real-ReIm | 84.5 ± 0.5 | 72.1 ± 1.0 | 96.3 | 47.4 |
| Inv-Herm | 85.0 ± 0.5 | 69.7 ± 2.1 | 100 | 48.5 |
| Inv-Coh | 84.8 ± 0.8 | 73.8 ± 2.4 | 100 | 58.0 |
| Inv-Coh+dopaug | 87.9 ± 0.4 | 78.4 ± 2.8 | 100 | 86.3 |
| Inv-Coh+dcanon | 86.1 ± 1.3 | 74.1 ± 2.5 | 100 | 86.1 (equals clean) |
| Fuse-AmpCoh | 85.5 ± 0.7 | 73.3 ± 2.1 | 100 | 57.4 |
| P-Norm (fully complex) | 68.6 ± 1.2 | not run | 93.2 | 28.0 |
| G-Norm/H0 (fully complex) | 29.9 ± 3.7 | not run | 97.6 (100 in float64) | 27.4 |

**Findings in plain language.**

- **Amplitude alone wins on clean MSTAR.** Real-Amp (92.1 %) beats every phase-using model by 4 to 7 points. Adding phase features to amplitude (Fuse-AmpCoh) even lowers accuracy. A plausible explanation is that phase cues learned at 17 degrees do not carry over to 15 degrees. We did not test this directly.
- **Fully complex networks failed**, as explained in Section 5.1.
- **Exact invariance needed good numerical conditioning.** G-Norm/H0 lost phase consistency in float32 (93.6 %, 100 % and 99.3 % on the three seeds, with logit changes up to 98 %), and the same weights scored 30.5 % versus 26.0 % on two different GPUs. In float64 all three seeds reached 100 %. Poor conditioning amplified rounding of about $10^{-7}$ by about $10^7$. Inv-Herm stayed at 100 % in both precisions.
- **Exact phase and Doppler invariance is free but not a big accuracy gain by itself.** Without Doppler handling the invariant models roughly match Real-ReIm (84.8 to 85.0 versus 84.5 %), and Inv-Herm is worse with 20 % data (69.7 versus 72.1). With Doppler handling they beat Real-ReIm (87.9 and 86.1 %). A Doppler ramp of 4 bins collapses the non-Doppler models by about 37 points, and the canonicalizer removes the collapse exactly (accuracy under the ramp equals clean accuracy on every seed), at the price of circular-roll consistency falling from 100 % to 97.0 %. Augmentation reaches similar accuracy but with no guarantee.
- **Circular-shift guarantees do not cover real displacement.** Under non-circular ±8 pixel crop shifts, all LPS models drop to about 95 to 96 % consistency, since new content enters the chip.

### 6.3 MSTAR with platform-motion blur and autofocus (MSTAR-AF)

**Question.** If the radar platform moved imperfectly (defocus), which defense works: amplitude only, phase models, training on blurred data, classical autofocus (PGA), or our exact canonicalizer?

**What was done.** Every test chip gets a 1D phase error along azimuth (applied along image axis 0 or 1, because MSTAR does not say which axis is azimuth):

- quadratic defocus with band-edge phase pi, 4pi and 8pi (`quad1pi`, `quad4pi`, `quad8pi`);
- sinusoidal vibration (`sine1pi`);
- smoothed random walk with RMS pi/2 and pi (`rw0.5pi`, `rw1pi`).

All models see the same fixed errors. 36 new models were trained (`+defaug`, `+pga`, `+afcanon` variants at 100 % and 20 % data, 3 seeds), and all earlier models were re-evaluated.

#### The correction: the first run used the wrong order

Physically, the blur happens to the **raw complex signal**, inside the radar processing, long before anyone looks at the picture. The amplitude compression $\log(1+|z|)$ is something we, as ML people, apply afterwards to make the images easier to learn from. The correct order is therefore:

1. take the raw (linear) complex chip;
2. apply the blur (the azimuth phase error);
3. then compress the amplitude (and run PGA or the canonicalizer before this step too, since they invert step 2).

Our **first run did it the other way around**: it compressed the chips first and then applied the blur. This was wrong.

An intuitive example of why order matters: imagine a very bright point and a faint neighbour. In the raw signal, defocus smears the bright point's energy over many pixels, so its smear can rise above the faint neighbour, and the log compression then sees the true smeared signal. If you compress first, the bright point is already squashed to look similar to everything else, and then smearing mixes values of similar size. The two orders produce different images (`check_11` measured a difference of 14 % to 28 % of the signal norm). In the wrong order the canonicalizer was still exact, because the blur and the canonicalizer both acted on the compressed chips. What went wrong is that every model, PGA and the canonicalizer included, was tested against a blur that does not happen physically, and PGA and the canonicalizer worked on compressed data instead of the raw signal.

What went wrong in the conclusions of the first run:

- Phase models looked much more robust than amplitude models (+22 to +33 points). In the correct order this advantage mostly disappears.
- The canonicalizer looked worse (72.2 %), because it was running on compressed data. Correctly ordered, it is flat at 84.4 %.
- Mild defocus looked far more harmful to Real-Amp than it is (64.9 % at `quad1pi`, versus the correct 87.7 %).

| Model (100 % data, axis 0) | Metric | Wrong order (blur after compression) | Correct order (linear) |
|---|---|---|---|
| Real-Amp | quad1pi | 64.9 | 87.7 |
| Real-Amp | quad8pi | 33.2 | 45.3 |
| Inv-Coh+dopaug | quad8pi | 66.4 | 50.0 |
| Inv-Coh+dopaug | rw1pi | 69.9 | 49.9 |
| Real-Amp+afcanon | all errors | 72.2 | 84.4 |
| Real-Amp+pga | quad8pi | 85.4 | 88.0 |

The old results stay in `experiments/mstar/results/AF_RESULTS.md` for reference only. For models without any autofocus component, the two pipelines are numerically the same function (check_11: 100 % identical predictions), so their saved weights were reused. The correct results are in `AF_RESULTS_lin.md`.

#### Corrected results

Accuracy (%), 100 % training data, error along axis 0, mean ± std over 3 seeds:

| Model | Clean | quad1pi | quad4pi | quad8pi | sine1pi | rw0.5pi | rw1pi |
|---|---|---|---|---|---|---|---|
| Real-Amp | 92.1 | 87.7 | 61.1 | 45.3 | 47.4 | 62.2 | 44.6 |
| Real-ReIm | 84.5 | 84.5 | 63.3 | 45.9 | 49.6 | 64.1 | 47.0 |
| Inv-Coh | 84.8 | 84.8 | 64.3 | 48.0 | 51.3 | 66.7 | 49.1 |
| Inv-Coh+dopaug | 87.9 | 88.2 | 66.5 | 50.0 | 53.4 | 69.4 | 49.9 |
| Real-Amp+defaug | 88.7 | 84.0 | 83.9 | 79.2 | 75.1 | 81.5 | 75.1 |
| **Real-Amp+pga** | 87.9 | 87.8 | 87.9 | 88.0 | 87.6 | 88.2 | 86.6 |
| Real-Amp+afcanon | 84.4 | 84.4 | 84.4 | 84.4 | 84.4 | 84.4 | 84.4 |
| Inv-Coh+afcanon | 82.8 | 82.8 | 82.8 | 82.8 | 82.8 | 82.8 | 82.8 |

(Standard deviations are in `AF_RESULTS_lin.md`; they are about 1 point.)

**Findings.**

- Motion errors are a serious threat to an undefended classifier: Real-Amp falls from 92.1 % to 45.3 % at `quad8pi`.
- **Classical autofocus (PGA) solves it.** Real-Amp+pga stays about 88 % under every error, on both axes and both data sizes. Its clean accuracy is 4 points below Real-Amp (87.9 versus 92.1 %), because PGA also modifies clean chips.
- **Training on blurred images helps less** (75 to 84 %), and costs 3.4 points of clean accuracy.
- **The exact canonicalizer is perfectly flat (84.4 %) but over-quotients.** It sits 3.5 points below PGA (6.7 points below with 20 % data), because it also removes azimuth spectral phase that carries class information, while PGA estimates only the error.
- **Phase-aware models without autofocus are only modestly more robust than amplitude.** Inv-Coh is between -5.6 and +4.6 points from Real-Amp across errors and axes (worse at `quad1pi` on axis 0, 84.8 versus 87.7), and Inv-Coh+dopaug between -1.0 and +7.2.
- With errors along axis 1, undefended models degrade less (Real-Amp 64.1 % at `quad8pi`), so axis 0 is probably azimuth. PGA stays at 86.9 to 87.8 %.
- With 20 % data (axis 0): PGA 75.1 % clean and 75.2 % at `quad8pi`; defaug 76.3 % clean and 68.0 % at `quad8pi`; the afcanon models are flat at 66.0 to 68.4 %.

### 6.4 S1SLC_CVDL: Sentinel-1 dual-pol land cover

**Question.** On two-channel data, does the HH-HV cross-channel phase help?

**Dataset.** **Sentinel-1** is a European satellite pair. **S1SLC_CVDL** (Asiyabi et al., 2023) provides Sentinel-1 StripMap single-look complex patches with HH and HV channels, labelled with 7 land-cover classes (AG, FR, HD, HR, LD, IR, WR; the urban ones are HD, HR, LD, IR). We use at most 2,400 patches per class per city, giving 40,647 patches of 100x100 pixels (centre-cropped to 96x96), from three cities: Chicago (11,047), Houston (14,090) and Sao Paulo (15,510). The subset is not fully balanced (Chicago has only 9 WR and 191 HR patches).

**What was done.** Five models (Real-Amp, Real-ReIm, Inv-Herm, Fuse-AmpHerm, Fuse-AmpHerm+dcanon), 6,000 steps, two split types:

- a stratified random 70/15/15 split, 3 seeds;
- **leave-one-city-out**: train on two cities and test on the third, once for each city. This is a harder test because the model must generalize to a different place with different landscape and acquisition conditions.

**Key numbers.**

| Model | Random split acc (%) | Phase consistency (%) | Leave-one-city-out mean acc (%) |
|---|---|---|---|
| Real-Amp | 83.2 ± 0.3 | 100.0 | 77.4 |
| Real-ReIm | 82.5 ± 0.0 | 95.0 | 76.3 |
| Inv-Herm | 82.8 ± 0.3 | 100.0 | 76.4 |
| Fuse-AmpHerm | 82.8 ± 0.2 | 100.0 | 77.1 |
| Fuse-AmpHerm+dcanon | 82.9 ± 0.3 | 100.0 | 77.3 |

**Conclusion.** All five models are within about 1 point; amplitude alone is best or tied. The invariant models' small advantage over Real-ReIm (+0.3 to +1.0) is inside seed noise, and the cross-city numbers are single runs (Real-ReIm is best on Chicago). The real benefit of the invariant models is the guarantee (100 % phase consistency, exact Doppler invariance with `+dcanon`), not accuracy. The reason phase cannot help here is reflection symmetry: with HH and HV the only cross term averages to about zero (Section 2.4).

### 6.5 PolSF AIRSAR San Francisco: the positive result

**Question.** On full quad-pol data, where the HH-VV phase exists, does the phase help?

**Dataset.**

- An L-band quad-pol image of San Francisco from NASA/JPL's AIRSAR sensor (1988), 900 x 1024 pixels, 4-look, stored as a compressed Stokes matrix (10 bytes per pixel). It was distributed by IETR (the PolSARpro software group). The IETR server is offline, so we retrieved the identical archived file from the Internet Archive (web.archive.org) and decoded it to the 3x3 covariance matrix using the formulas of GDAL's AIRSAR driver. The decoded Pauli image reproduces the well-known scene. Because of the 8-bit storage, 0.14 % of pixels have a slightly negative eigenvalue (a physically impossible rounding artifact).
- Labels come from the PolSF project (Liu et al., 2022), five classes.

**Class-name correction.** The PolSF README lists the AIRSAR classes in an order that matches neither its own colour table nor the data. We use the names that agree with the colour table, the geography and the polarimetric statistics: 1 bare soil (Ocean Beach strip), 2 mountain (Marin headlands), 3 water (low HV, positive real part of the HH-VV correlation), 4 urban (negative real part: double bounce), 5 vegetation (Golden Gate Park, Presidio).

**Protocol.**

- Patch classification: a 16x16 patch labelled by its centre pixel, same real LPS CNN backbone as the invariant-first models.
- **Spatially disjoint block split.** The image is cut into 32x32 blocks, and a random 30 % of the blocks (every class present) form the training area; the rest is the test area. A patch is used only if its whole window lies in one area. Why this matters: in a normal random pixel split, a test pixel's patch overlaps heavily with training patches of its neighbours, and the network can score well by memorizing location. Here no training and test patches overlap. (Neighbouring blocks still share scene statistics, so it is not a fully independent test.)
- 100 or 1,000 training patches per class, 2,000 steps, 5 seeds (each seed changes both the split and the initialization). Test on every labelled test pixel (370k to 393k per seed).

**Metrics.**

- **OA (overall accuracy)**: the fraction of all test pixels classified correctly. Dominated by big classes.
- **AA (average accuracy)**: the mean of the per-class recalls, so small classes count equally.
- **Kappa (Cohen's kappa)**: agreement with the truth corrected for the agreement expected by chance. 1 is perfect, 0 is chance level.

**Features** (all invariant to a global phase because the covariance matrix already is): Pow, Pow+Mag, Pow+HHVV and Pow+Coh (Section 5.2). Comparing Pow+Mag with Pow+Coh isolates the contribution of phase, since both have the same correlation magnitudes.

**Results** (mean ± std over 5 seeds):

| Features | OA 100/class | AA 100/class | kappa 100/class | OA 1000/class | AA 1000/class | kappa 1000/class |
|---|---|---|---|---|---|---|
| Pow | 91.1 ± 0.7 | 85.8 ± 2.3 | 0.864 | 94.2 ± 0.7 | 87.9 ± 2.5 | 0.911 |
| Pow+Mag | 91.8 ± 0.9 | 86.8 ± 2.7 | 0.876 | 94.4 ± 0.8 | 88.1 ± 2.1 | 0.914 |
| Pow+HHVV | 93.7 ± 0.8 | 90.0 ± 2.9 | 0.903 | 96.0 ± 0.6 | 90.6 ± 2.6 | 0.938 |
| Pow+Coh | 94.0 ± 0.8 | 91.0 ± 2.8 | 0.908 | 96.3 ± 0.5 | 90.8 ± 2.0 | 0.943 |

Per-class recall with 100 patches per class (Pow versus Pow+Coh): mountain 83.2 to 96.8 %, vegetation 79.4 to 90.7 %, water 96.8 to 97.9 %, urban 89.6 to 91.0 %. Bare soil (a thin coastal strip) varies a lot between seeds (80.2 ± 12.6 versus 78.4 ± 15.8) and does not benefit.

Paired gains of Pow+Coh (same split and seed): OA versus Pow is +2.5 to +3.7 (100/class) and +1.6 to +2.4 (1000/class); AA versus Pow is +2.9 to +6.6 and +1.8 to +4.6. Versus Pow+Mag, OA gains are +1.6 to +3.0 and +1.4 to +2.4.

**Conclusion.**

- Phase helps on quad-pol: the gain is positive in all 20 paired comparisons (5 seeds x 2 budgets x 2 metrics).
- **The gain is from phase, not from coherence magnitude.** Adding magnitudes alone (Pow+Mag) gives only +0.2 to +0.7 OA. Adding phase on top gives a further +1.4 to +3.0 OA in every paired comparison.
- Most of the gain is in the HH-VV correlation, as polarimetric theory predicts (Pow+HHVV recovers most of it). The HH-HV and HV-VV terms add the rest, mostly for vegetation.
- This is exactly the information the dual-pol Sentinel-1 data lacked, so the two results fit together: phase helps when the scattering physics puts information in the cross-channel phase.
- Caveat: one scene, and multilooked data. The complex filter bank (which needs SLC input) is not tested here, only per-pixel invariants.

---

## 7. So what?

**What we can honestly claim.**

- Exact $\mathbb{Z}^2 \times U(1)$ equivariance in complex LPS is simple, cheap, and prevents phase shortcuts (shown on synthetic data).
- "Invariant-first" is the right way to use phase on real speckled SLC data. It roughly matches the common Re/Im input on MSTAR and S1SLC, beats it once Doppler is handled (87.9 versus 84.5 % on MSTAR), but is worse with 20 % of MSTAR (69.7 versus 72.1).
- Phase beats amplitude only in one regime we tested: quad-pol, multilooked data (PolSF), and the gain is a modest 2 to 3 points OA.
- Canonicalization is fully exact for low-dimensional nuisances (the 2D Doppler ramp, costs no accuracy) but over-quotients high-dimensional ones (the autofocus canonicalizer costs 3.5 points versus PGA).
- Simulate corruptions in the domain where they physically happen. The order mistake changed several conclusions.

**What we cannot claim.**

- That complex-valued networks generally beat real-valued ones on SAR. On three of four real settings they did not.
- That the clean-MSTAR amplitude advantage would persist with larger backbones (97 to 99 % accuracy regime): untested.
- That PolSF generalizes: one scene, 4-look data, neighbouring blocks share statistics.
- That the synthetic result is solid: it is a small pilot.
- Exact invariance to real (non-circular) target displacement or to spatially varying Doppler chirps: not provided by LPS or lag-1 canonicalization.

**Open problems and next steps** (WRITEUP.md Section 9.2).

- Test on quad-pol SLC scenes (RADARSAT-2, ALOS-2 San Francisco) once the IETR archive is available again, and run cross-scene or cross-sensor tests.
- A canonicalizer that removes only low-order (for example quadratic) phase errors, to lose less class information; keeping it exact when the estimated phase wraps is open.
- An azimuth-axis-only canonicalizer (needs knowing the axis).
- Run the prepared 5-seed, 3,000-step synthetic grid.
- Higher-capacity backbones on MSTAR.

---

## 8. Glossary

- **AA (average accuracy)**: mean of the per-class recalls; treats every class equally regardless of size.
- **Amplitude**: the magnitude $|z|$ of a complex pixel; how strong the echo is.
- **Augmentation**: training on randomly transformed copies of the data so the model becomes approximately robust to the transformation.
- **Autofocus**: algorithms that estimate and remove unknown phase errors from the image itself to sharpen a defocused SAR image.
- **Azimuth**: the image direction along the flight path of the radar platform.
- **Canonicalization**: transforming an input to a standard form that is identical for all versions related by the nuisance, then processing that.
- **Circular shift**: a shift where pixels pushed off one edge reappear on the opposite edge.
- **Circularity coefficient (kappa)**: a number between 0 and 1 measuring whether a complex variable's phase is uniformly spread (circular, 0) or has a preferred direction (non-circular). Not to be confused with Cohen's kappa.
- **Cohen's kappa**: accuracy corrected for chance agreement; 1 is perfect.
- **Coherency / covariance matrix**: the matrix of averaged products of channel pairs, $\langle k k^H\rangle$; diagonal entries are powers and off-diagonal entries are cross-channel correlations with magnitude and phase.
- **Complex number**: a number $a + jb$, equivalently an amplitude and an angle.
- **Consistency**: share of test samples whose predicted class does not change under a nuisance.
- **CVNN**: complex-valued neural network.
- **Defocus**: blur in a SAR image caused by uncompensated phase errors (usually platform motion).
- **Dihedral / double bounce**: scattering off two perpendicular surfaces (ground plus wall); typical of buildings.
- **Doppler**: frequency shift due to relative motion. **Residual Doppler**: a leftover linear phase ramp across the image from a mis-estimated Doppler centre.
- **Dual-pol**: two polarization channels, e.g. HH and HV.
- **Equivariance**: transforming the input transforms the output in the matching way. **Invariance**: the output does not change at all.
- **float32 / float64**: 32-bit and 64-bit floating point numbers (about 7 versus 16 significant decimal digits).
- **G ($\mathbb{Z}^2 \times U(1)$)**: the combined symmetry group of whole-pixel shifts and global phase rotations.
- **Global phase**: a phase shift applied identically to every pixel.
- **Gumbel softmax**: a trick that makes a discrete choice among options differentiable by adding Gumbel noise and using a temperature-controlled softmax.
- **H, V**: horizontal and vertical polarization.
- **Hermitian**: a product like $z_i \overline{z_j}$ (second factor conjugated), or a matrix equal to its conjugate transpose. These products are the phase-invariant features.
- **HH, HV, VV**: polarimetric channels named transmit then receive polarization. HH and VV are co-pol, HV is cross-pol.
- **Heisenberg no-go**: shifts and frequency modulations do not commute, so no non-trivial linear layer is equivariant to both.
- **Ill-conditioned**: a computation in which tiny input errors are hugely amplified in the output.
- **Invariant-first**: architecture that computes exact phase-invariant features in the first layer, then uses real layers.
- **Kappa**: see Cohen's kappa and circularity coefficient.
- **Lag-1 autocorrelation**: the average of $z[n]\overline{z[n+1]}$, whose angle estimates a frequency (the pulse-pair estimator).
- **Leave-one-city-out**: train on all cities except one and test on that one.
- **LPS (learnable polyphase sampling)**: downsampling that chooses among the four stride-2 sub-grids using a learned, shift-invariant score, giving exact shift equivariance.
- **MagNorm**: normalization by the RMS of the magnitude with a real gain; keeps phase symmetry.
- **modReLU**: complex activation that thresholds the magnitude and keeps the phase.
- **MSTAR**: the standard benchmark of X-band SAR chips of 10 military vehicles.
- **Multilook**: averaging several looks to reduce speckle, at the cost of resolution.
- **OA (overall accuracy)**: fraction of all test samples classified correctly.
- **PGA (phase gradient autofocus)**: classic autofocus algorithm that estimates the phase error from bright scatterers.
- **Phase**: the angle of a complex number; physically the round-trip distance modulo the wavelength.
- **Polarization**: the orientation of the oscillation plane of the radio wave.
- **PolSAR**: polarimetric SAR (usually quad-pol).
- **PolSF**: a set of labelled PolSAR images of San Francisco (Liu et al., 2022); we use the AIRSAR scene.
- **Polarization identity**: $a\bar b$ as a signed sum of four squared magnitudes; links Hermitian and magnitude features.
- **Polyphase components**: the four sub-grids obtained by subsampling an image by 2 at the four possible offsets.
- **Over-quotienting**: canonicalizing away so much that class-relevant information is lost too.
- **Quad-pol**: all polarization channels (HH, HV, VH, VV).
- **Range**: the image direction pointing away from the radar.
- **Recall**: share of true members of a class that are correctly found.
- **Reflection symmetry**: statistical mirror symmetry of natural terrain, implying co-pol/cross-pol correlation near zero.
- **SAR**: synthetic aperture radar; imaging radar that simulates a long antenna by using platform motion.
- **Scattering mechanisms**: surface (single bounce), double bounce, volume.
- **Seed**: the number that fixes the random choices in a training run.
- **Sentinel-1**: ESA's radar satellites; source of the S1SLC_CVDL data.
- **SLC (single-look complex)**: SAR image at full resolution with complex pixel values.
- **Speckle**: grainy interference pattern in SAR images caused by random summation of many scatterers.
- **Stokes parameters**: four real numbers (total power, power difference, and real and imaginary parts of the cross term) describing a polarization state.
- **U(1)**: the group of all phase rotations (the circle).
- **Volume scattering**: scattering from a random cloud of scatterers such as a tree canopy; strong cross-pol return.

---

## 9. Repo map and reproduction

**Where things are**

| What | Where |
|---|---|
| Main report (authoritative) | `WRITEUP.md` |
| Older report (partly outdated) | `RESULTS.md` |
| Models: complex layers, LPS, U-Net, `InvClassifier`, Doppler canonicalizer | `train/models.py` |
| Synthetic data and training | `train/data.py`, `train/train.py`, `train/run_experiments.py`, `train/summarize.py` |
| Numerical checks (theory) | `checks/check_01_...py` to `checks/check_11_linear_domain.py` (plus `toy_lps.py`) |
| MSTAR code and docs | `experiments/mstar/mstar.py`, `experiments/mstar/README.md` |
| MSTAR results | `experiments/mstar/results/MSTAR_RESULTS.md`, `AF_RESULTS_lin.md` (correct autofocus), `AF_RESULTS.md` (old wrong order, reference only) |
| Saved MSTAR weights (Git LFS) | `experiments/mstar/weights/` (including `ckpt_lin`) |
| Sentinel-1 code and results | `experiments/s1slc/s1.py`, `prepare_s1.py`, `results/S1_RESULTS.md` |
| PolSF code and results | `experiments/polsf/polsf.py`, `results/POLSF_RESULTS.md` |
| Run scripts | `experiments/run_af_lin.sh`, `run_af.sh`, `run_af.ps1`, `run_s1.ps1`, `run_local.sh`, `run_realdata.sh` |
| Logs | `experiments/logs/` |
| Original paper (Gabot et al.) | `paper/` |
| Unused prepared pipelines | `experiments/realdata/` (ALOS-2 PolSF, data unavailable), `experiments/local/` (5-seed synthetic grid, not run) |

Large weight files are stored with Git LFS, so run `git lfs pull` after cloning. The project uses `uv` for the Python environment. Pushes go to `main`. This file (`WHAT_IS_GOING_ON.md`) is deliberately excluded from git.

**Reproducing each experiment** (from the repo root; see `WRITEUP.md` Section 10 and the READMEs)

- *Checks*: `uv run python checks/check_01_invariant_theory.py` and so on for each check.
- *Synthetic PolSAR*: `train/run_experiments.py`, then `train/summarize.py`.
- *MSTAR*: download the data with `kaggle datasets download scream11/mstar-complex-mat -p experiments/mstar/data --unzip`, then `uv run python experiments/mstar/mstar.py prepare && uv run python experiments/mstar/mstar.py grid [--shard i/n]`, then `summarize`. Long GPU jobs were run on Kaggle (`bash experiments/mstar/kaggle_push.sh push|status|fetch`); jobs checkpoint every 250 steps and resume.
- *MSTAR autofocus (correct)*: `bash experiments/run_af_lin.sh`.
- *S1SLC*: prepare the data with `experiments/s1slc/prepare_s1.py`, then `s1.py grid` and `s1.py summarize` (Windows script: `experiments/run_s1.ps1`).
- *PolSF*: `uv run python experiments/polsf/polsf.py prepare`, then `grid`, then `summarize`. About 1 to 2 minutes per run on a laptop GPU.
