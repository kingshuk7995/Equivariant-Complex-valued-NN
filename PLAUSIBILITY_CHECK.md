# Plausibility and Design Check — "Shift- and Phase-Equivariant Complex-Valued CNNs"

Date: 2026-11-04. This checks the proposal (`Shift- and Phase-Equivariant Complex-Valued CNNs Coherency-Based Polyphase Sampl.md`) against:
- the base paper (`paper/Shift-Equivariant Complex-Valued Convolutional Neural Networks.pdf`, arXiv 2511.21250, identical to `2511.21250v1.pdf`);
- the authors' code (github.com/QuentinGABOT/Equivariant_CVNN, commit `7033a4b`);
- numerical experiments.

Nothing was committed. All code is in [checks/](checks/), and each script's output is saved next to it as `results_XX.txt`.

---

## 1. Verdict in one paragraph

The core math is correct. Proposition 1 (a phase-invariant selector gives phase-equivariant PD and PU∘PD) holds. Proposition 2 (Gram entries generate the U(1) invariants and separate orbits; universality on compact sets) holds. The Stokes/Hopf, pulse-pair and circularity statements are also right. The proposal is plausible and worth doing.

Its main weakness is the motivation and novelty framing, not the math:
1. In the paper, **Norm is not applied to raw pixels**. It is applied after a complex conv block inside the selector, so it already uses relative phase.
2. **The proposed Hermitian projection is algebraically the same as "one more complex conv → |·|² → linear → MLP"**. That is a squared-Norm projection with an MLP on top.
3. **Co-Domain Symmetry (CVPR 2022) already has a "conjugate layer" z₁·conj(z₂)** for phase invariance.

The contribution is still valid, but it should be reframed: "make the whole LPS pipeline G-equivariant and generalise Norm in a principled way", not "Norm loses relative phase, here is the missing projection". The most important missing baseline is **LPS-Norm on the G-equivariant backbone**. Compute is also underestimated: about 220 A100-hours for PolSF alone.

---

## 2. What I did

| Step | What | Where |
|---|---|---|
| 1 | Extracted the paper text (19 pages) and read the method, appendices B–F and the tables | `checks/paper_text.txt` |
| 2 | Cloned the authors' repo (in the session scratchpad, not in this repo) and read the selector, projection, conv blocks, model heads, transforms and configs | see §4 |
| 3 | Wrote a numpy re-implementation of one complex LPS down/up block that mirrors the code structure | `checks/toy_lps.py` |
| 4 | Ran 6 check scripts (invariant theory, equivariance per design choice, float32 ties, circularity, pulse-pair/Stokes, dataset arithmetic and budget) | `checks/check_0*.py`, `checks/results_0*.txt` |
| 5 | Checked two citations online (Michaeli et al. 2023, Singhal et al. 2022) | §5 |

How to re-run (needs only numpy; `uv` pulls it in temporarily and `pyproject.toml` stays untouched):

```bash
cd checks
for f in check_0*.py; do uv run --no-project --with numpy python $f; done
```

All checks use random, untrained weights. They test structural properties (exact equivariance or invariance), not accuracy.

---

## 3. Claim-by-claim results

### 3.1 Proposition 1 (phase-equivariant polyphase sampling): correct

`check_02_lps_equivariance.py` builds conv → modReLU → LPS selector → PD → PU → real LPF, and measures the relative equivariance error and the polyphase selection flip rate over 288 phase trials per variant. φ ∈ {π/4, π/2, π, 2}.

| Variant | max shift err | median phase err | selection flips |
|---|---|---|---|
| Norm (bias-free selector, as in the old code) | 0 | 2e-16 | **0 %** |
| PolyDec (paper) | 0 | 1.38 | 65 % |
| MLP (paper) | 0 | 1.38 | 60 % |
| MSoftmax (paper) | 0 | 1.39 | 79 % |
| **Hermitian, circular lags (proposal)** | 0 | 2e-16 | **0 %** |
| Hermitian, zero-padded lags | **1.45** | 2e-16 | 0 % |
| Norm + conv bias | 0 | 0.18 | 12 % |
| Hermitian + conv bias | 0 | 0.18 | 10 % |
| Hermitian + Trabelsi BN (eval) | 0 | 0.94 | 45 % |
| Hermitian + magnitude norm (proposal) | 2e-16 | 3e-16 | 0 % |

Conclusions:
- The proposal's design (bias-free convs, magnitude norm, Hermitian projection) is exactly G-equivariant, as claimed.
- **The lag products must use circular indexing (`roll`) inside each polyphase component.** With zero padding, shift-equivariance breaks (error 1.45). The proposal does not say this; add it.
- The bias and BN rows confirm that the backbone fixes in the proposal's table are necessary.
- **The Norm row is the key finding.** With a bias-free selector, LPS-Norm already has 0 % flips: it is already a G-invariant selector (see 3.3).

### 3.2 Proposition 2 (invariant theory): correct

`check_01_invariant_theory.py`, all tests pass:
- T1: a monomial z^α z̄^β picks up the factor e^{jφ(|α|−|β|)}.
- T2: Reynolds averaging keeps exactly the |α| = |β| terms.
- T3: the Gram matrix separates phase orbits (z can be recovered from zzᴴ up to phase). Element-wise |z| cannot separate two vectors with the same moduli but different relative phase.
- T4: ‖zzᴴ‖_F = ‖z‖². So the Gram map is proper, which makes the "homeomorphic embedding of Cⁿ/U(1)" claim correct.
- T6: |Σz²|² = Σ_{n,m}(z_n z̄_m)², as the circularity section claims.

**Scope caveat.** The universality corollary is about an MLP on the full Gram matrix of one vector. The layer actually proposed uses a low rank (r = 8), three local lags and a global mean of pointwise MLP outputs. That is a much smaller function class, and it is not universal over phase-invariant functions of a polyphase component (see 3.5). The text "This answers the base paper's open question" should be scoped to the per-location projection.

### 3.3 Is "Norm discards relative phase" true? Mostly no. This is the main design issue

Code facts:
- Old code (`build/lib/.../lps_logit_layers.py`, `LPSLogitLayersV2`): `logit = mean_{C,H,W} proj(conv2(modReLU(conv1(Poly_k z))))`, where conv1 and conv2 are complex 3×3 with `bias=False`.
- Current code (`src/.../lps_logit_layers.py` + `blocks.py:76`): `logit = mean proj(DoubleConv(Poly_k z))`, where `DoubleConv` = 2 × (complex conv, `bias=True` by default, complex BN, modReLU) plus a residual.

In both versions, **the projection acts on the output of complex convolutions**, so |·| sees |Σ w·z|, which depends on relative phase between channels and neighbouring pixels. "Norm applied per element keeps only |z|" is true only for the raw input, which is never what the selector sees.

Polarization identity (`check_01`, T5, error ~1e-14): every Hermitian feature satisfies

```
(Ay)[n]·conj((By)[n+δ]) = ¼(|K₊*y|² − |K₋*y|²) + j·¼(|K₊ʲ*y|² − |K₋ʲ*y|²)
```

with four complex conv kernels K = A ± B∘shift_δ and A ± jB∘shift_δ. **So the Hermitian projection = 4r-channel complex conv → |·|² → linear map → MLP.** That is LPS-Norm squared, with one extra conv and an MLP after the modulus.

What this means for the proposal:
- Keep the invariant-theory derivation. It is the right justification for why |·|²-type features are complete (they generate all invariants). But present the layer as a principled generalisation of Norm, not as filling a gap Norm leaves.
- **Add the baseline "LPS-Norm on the G-equivariant backbone and selector".** Without it, a reviewer cannot tell whether gains come from the Hermitian projection or just from removing bias and BN. It is cheap and may already be the strongest invariant model.
- In the current code, LPS-Norm is phase-sensitive only through bias and BN in the selector `DoubleConv` and backbone. E0 should therefore show non-zero flips for Norm too (toy: about 12 % from bias alone). The proposal's expectation "non-zero sensitivity for PolyDec and MLP" should include Norm.

### 3.4 Backbone table: correct, with additions found in the code

| Item | Proposal says | Code says | Comment |
|---|---|---|---|
| Conv bias | "likely with bias (to check)" | `bias=True` by default (`conv.py`), initialised to 0.01 | Confirmed; must be removed, also in the selector's `DoubleConv` |
| BN | Trabelsi, 2×2 scaling | `torchcvnn BatchNorm2d`, `normalization_layer: batch` | Confirmed. Eval mode with running stats breaks equivariance (toy: 45 % flips) |
| modReLU | equivariant | `modReLU`, b initialised to 0.25 | Confirmed |
| LPF after PU | real, C-linear | `LowPassFilter`, 3×3, circular | Confirmed |
| **Readout heads** | "task-specific" | **The segmentation and classification heads reuse the same C→R projection** (`models.py:452, 488`: `projection="amplitude" if None else projection_layer`) | For PolyDec and MLP models the final logits are also non-invariant. E0 must separate selector flips from readout sensitivity. Your model needs an invariant head (|·| or a per-pixel Hermitian MLP) |
| Input transform | not mentioned | `logamplitude` (magnitude-only, phase kept) | Phase-equivariant, OK |
| Normalisation transform | not mentioned | `GlobalScalarNormalize` subtracts a complex mean | Breaks equivariance unless the mean is 0. Use scale only |

### 3.5 Circularity section: correct in theory, but E0 needs a null and the layer can't see κ

`check_04_circularity.py`:
- C1: κ ∈ [0, 1] and κ is phase-invariant. ✓
- **C2: the estimator has a noise floor.** For a perfectly circular 64×64 tile, κ̂ ≈ √(π/(2N_eff)): 0.020 for white data, 0.039 for 2× oversampling, 0.080 for 4× oversampling, and 0.088 for a 200-pixel class region. Theory and simulation agree. E0's "κ near 0 for natural classes" has to be judged against this floor, for example with random-phase surrogates per tile, or it is not interpretable. SLC data is usually oversampled, so N_eff < 4096.
- **C3: the proposed layer cannot represent global non-circularity.** Take two fields with the same local statistics, one with κ = 1.00 and one with κ = 0.13 (a random phase per 16×16 block). Their pooled Hermitian features differ by only 2.4 %. "Phase invariance loses nothing" is true for invariants in general, but the specific architecture (local lags + mean pool) drops |E z²|. Cheap fix: add a global branch |mean_n (Ay)[n]²|. It is phase-invariant and separates the two fields (0.60 vs 0.08).

### 3.6 Signal-processing interpretation: correct, with caveats

`check_05_pulse_pair_stokes.py`:
- The sign convention ω̂ = −arg R̂(1) is correct, and R̂ is invariant to global phase. ✓
- R̂ is **not invariant to a phase ramp**: a ramp of 0.3 shifts ω̂ by 0.3. Global phase is a weaker nuisance than a residual Doppler or frequency offset. Worth saying explicitly.
- **Aliasing:** inside the selector, the lag acts on a polyphase component (stride 2), so lag 1 there is lag 2 on the parent grid, and ω̂ aliases for |ω| > π/2 (e.g. true 2.0 → −1.14). The "pulse-pair estimator" reading is literal only for the first sampling layer on near-raw data. Deeper layers see learned features, so the interpretability claim should be softened.
- The Stokes identities and the Hopf invariance (S³ → S² Poincaré sphere) hold to 1e-16. ✓ The sign convention for S₃ varies between textbooks. For 3-channel Pauli data the quotient is CP², not S², so the Hopf picture only applies to dual-pol data.

### 3.7 "Ph.S exactly perfect" in float32: almost

`check_03_float32_ties.py`: in float32 the relative logit noise under rotation is about 1e-7 to 6e-5. Top-2 logit gaps can go down to about 1e-6 on oversampled (smooth) inputs. There were 0 flips in 1,800 trials per setting, but the worst-case noise exceeds the smallest gaps, so rare flips are possible. Report Ph.S as a count of flips, or evaluate it in float64, rather than promising exactly 100 %. Rotations by π/2 and π are exact in floating point.

### 3.8 Factual and citation checks

| Proposal statement | Status |
|---|---|
| Appendix D.2 models k ~ CN(0, T) | ✓ (paper p. 13) |
| H–α from T, Cameron is a ratio, Krogager factors out e^{jφ} | ✓ (Eqs. 35–39) |
| "The conclusion names the trade-off: Norm discards phase…" | ⚠ The "discards phase" remark is in §3.3.2. The conclusion frames Norm as non-learnable vs MLP unrestricted, with PolyDec in between. Cite §3.3.2 |
| 100 % Cr.S for every LPS variant | ✓ (Tables 1–3) |
| Training times: 38 s × 500, 22 s × 50, 32.5 min × 100 epochs | ✓ |
| PolSF: 3,397 tiles, 3 channels, 6 classes; S1SLC: 276,571 tiles, 2 channels, 7 classes | ✓ as stated. The paper says PolSF comes from the 4200×2000 crop, which holds at most 2,015 tiles. **Resolved later:** the PolSF README gives the ALOS-2 crop box (736, 2832, 3520, 7888), i.e. 2784×5056 px = 43×79 = **3,397 tiles** exactly. The paper just names the wrong crop size. 44,478 tiles matches the full 22608×8080 image ✓ |
| Michaeli et al. 2023: "APS accuracy dropped from 82.11 % to 79.68 % on half-pixel grid" | ⚠ Mis-stated. 82.11 % is clean accuracy and 79.68 % is **adversarial** accuracy (worst case over half-pixel translations; Table 2). Rephrase |
| Co-Domain Symmetry is the "closest prior work" | ✓, and closer than the proposal implies: CDS defines a **conjugate layer z₁·conj(z₂)** ("only induces invariance to phase") and a division layer. The Hermitian product as an invariant feature is not new; the new part is using it in the polyphase selector with exact G-equivariance proofs. Say so. Also cite SurReal (Chakraborty, Xing, Yu) |
| Weight decay etc. "as in the base paper" | ⚠ The repo config `polsf_cvnn_poly_lps.yml` uses `weight_decay 0.005` and Gumbel τ starting at 10, while the paper says 5e-4 and 1e-5. Reproduction risk; pin the config you reproduce |

---

## 4. Feasibility and compute

`check_06_numbers_budget.py`, using the paper's A100 timings and the proposal's run list (E1: 8 models × 3 seeds; E2: 3 fractions × 2 models × 3 seeds; E3: about 4 new variants × 3 seeds):
- One PolSF run = 5.3 A100-h. One ALOS-2 run = 0.3 A100-h.
- E1–E3 ≈ 217 A100-h on PolSF + 11 on ALOS-2.
- On an 8 GB GPU (assumed 3–6× slower) that is **680–1,370 GPU-h, i.e. 4–8 weeks of 24/7 compute**.
- Capping PolSF at 100 epochs gives 160–330 GPU-h.

The "Compute: Medium" risk should be **High**. Suggested mitigations: cap PolSF epochs (2,378 training tiles probably do not need 500 epochs; check convergence on one run first), run E3 with 2 seeds, and use ALOS-2 (16× cheaper) as the main ablation bed.

---

## 5. Recommended changes to the proposal (priority order)

1. **Reframe the gap.** The paper's Norm acts on complex-conv features and already uses relative phase. With bias-free convs it is already G-invariant. Present the Hermitian projection as the complete generalisation of Norm (via polarization: Hermitian = |conv|² + MLP), not as a fix for a phase-blind Norm.
2. **Add the baseline LPS-Norm on the G-equivariant backbone and selector**, and put it in E1 and E3.
3. **Cite CDS's conjugate layer (and SurReal)** and narrow the novelty claim to: exact Z²×U(1) equivariance of polyphase sampling; invariant-theory completeness of the selector; dense PolSAR tasks; a circularity diagnostic.
4. **Spell out the implementation requirements:**
   - circular lag indexing inside polyphase components;
   - no bias in the backbone and in the selector `DoubleConv`;
   - no complex-mean subtraction in the input normalisation;
   - an invariant readout head (the code's heads reuse the non-invariant projection).
5. **E0 design:**
   - measure selector flips and head sensitivity separately;
   - include Norm in the expected-sensitive set (because of bias and BN);
   - compare κ̂ against its finite-sample floor (about 0.02–0.08 per tile) using surrogates.
6. **Scope the universality claim** to the per-location Gram MLP. Optionally add a global branch |mean (Ay)²| so that non-circularity stays representable.
7. **Soften the pulse-pair interpretation:** literal only at the first layer, aliases above π/2 on polyphase components, not invariant to phase ramps.
8. Fix the Michaeli et al. wording (adversarial accuracy) and the "conclusion" citation. The PolSF crop is 2784×5056 (3,397 tiles), not 4200×2000.
9. Raise the compute risk to High and cut or cap the run grid.

---

## 6. Files produced

| File | Purpose |
|---|---|
| `checks/paper_text.txt` | Extracted text of the base paper |
| `checks/toy_lps.py` | numpy toy LPS block (conv, BN variants, modReLU, selector, projections Norm/PolyDec/MLP/MSoftmax/Hermitian, PD/PU/LPF) |
| `checks/check_01_invariant_theory.py` → `results_01.txt` | Proposition 2, orbit separation, polarization equivalence, κ identity |
| `checks/check_02_lps_equivariance.py` → `results_02.txt` | Shift and phase equivariance and selection flips per design choice |
| `checks/check_03_float32_ties.py` → `results_03.txt` | float32 rounding vs logit gaps (realism of "exact" Ph.S) |
| `checks/check_04_circularity.py` → `results_04.txt` | κ range, κ̂ noise floor, layer blindness to global κ and a fix |
| `checks/check_05_pulse_pair_stokes.py` → `results_05.txt` | Pulse-pair sign, ramp sensitivity, polyphase aliasing, Stokes/Hopf |
| `checks/check_06_numbers_budget.py` → `results_06.txt` | Tile-count arithmetic and compute budget |
| `PLAUSIBILITY_CHECK.md` | This report |

Two fixes were made during the work and are kept in the code:
- `check_03`: oversampled inputs are normalised to unit RMS. The first run had trivially tied (all-zero) features.
- `check_04`: the noise-floor formula was corrected from √π/(2√N) to √(π/(2N)). The simulation exposed the missing factor √2.

The authors' repo was cloned only for reading, into the session scratchpad (`/tmp/claude-1000/-home-kp-development-Equivariant-Complex-valued-NN/224b861d-c93c-4234-8f40-bcfbc5df44f8/scratchpad/ext_repo`), and is not part of this repo.

---

## 7. Follow-up: training experiments

I trained small LPS-UNets on a synthetic PolSAR benchmark to test the proposal's design questions. Code, results and write-up are in `train/`; see **`train/TRAINING_RESULTS.md`**. The setup was 7 models × 3 settings × 2 seeds, 32 runs in total.

Headline findings:
1. Every model separates the relative-phase-only class pair (94–97 %), including Norm. This confirms §3.3 empirically.
2. The G-equivariant backbone with Norm (G-Norm) beats the paper-style P-Norm by +4.3 OA, with exact Ph.S.
3. The best and most stable model is the Norm selector plus a Hermitian head (95.3 ± 0.0). Hermitian in the selector adds instability.
4. Spatial lags gave no gain over zero-lag.
5. Zero-phase training collapses non-invariant models on the pseudo-covariance-only class (recall 25–31 %) under random-phase test. That is a cheap, decisive E0.

---

## 8. Conclusion

**The proposal is mathematically sound, but its claimed contribution is in the wrong place.**

**What holds:**
- Propositions 1 and 2, the Stokes/Hopf and circularity theory are correct.
- A fully G = Z²×U(1)-equivariant LPS pipeline gives exact phase consistency (Ph.S = 100 %).
- It is immune to phase-shortcut learning: non-invariant models collapse to 25–31 % recall on the pseudo-covariance-only class, while G-models are unaffected.

**What does not hold:**
- "Norm discards relative phase" is false, both algebraically (§3.3) and empirically: all models separate coh-A/B at 94–97 %.
- The Hermitian projection equals |conv|² + MLP (polarization identity), and Co-Domain Symmetry's conjugate layer is prior art.
- Spatial lags gave no gain.
- Hermitian in the LPS *selector* made training less stable.

**Where the gain comes from:**

| change | gain |
|---|---|
| G-equivariant backbone | +4.3 OA (P-Norm → G-Norm), plus exactness |
| Hermitian features in the head | a further +2.6 OA (G-Norm → G-Norm/HH, the best model) |

**Recommended reframing:**
- Present the work as "a fully G-equivariant LPS pipeline, with Gram/coherency features as a principled generalisation of Norm".
- Use Norm in the selector, Hermitian in the head, and make lags optional.
- Add the G-Norm baseline.
- Use zero-phase training with random-phase testing as E0, reporting selector flips and Ph.S separately.
- Cap the compute plan, which is about 220 A100-h for PolSF alone.

**Caveat:** the training evidence is synthetic, with 2 seeds and 1000 steps. It must be confirmed on PolSF / SF-ALOS2 before it goes into a paper.
