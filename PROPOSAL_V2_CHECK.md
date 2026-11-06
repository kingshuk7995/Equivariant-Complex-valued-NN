# Check of proposal_v2.md (Revision 2, 6 Nov 2026)

This report checks `proposal_v2.md` part by part against:
- the base paper (`checks/paper_text.txt`, arXiv 2511.21250);
- the revision-1 check (`PLAUSIBILITY_CHECK.md`, checks 01–06);
- the synthetic training pilot (`train/TRAINING_RESULTS.md`, 32 runs);
- a new numerical check of workstream B (`checks/check_07_doppler_canonicalization.py` → `checks/results_07.txt`).

Nothing was committed and no code was deleted.

## How to read this report

Every part of the proposal gets the same check card. The fields, order and verdict scale are identical, so no part is checked more leniently or in a different format than another.

| Field | Meaning |
|---|---|
| **Claim** | What the proposal states, in one line |
| **Checked by** | Paper text (P), earlier check script (C01–C06), new script (C07), training pilot (T), or algebra by hand (A) |
| **Evidence** | The number or derivation that decides it |
| **Verdict** | **OK** = correct as written · **FIX** = correct in substance, wording or a number needs changing · **WRONG** = the statement is false |
| **Action** | What to change; "none" if OK |

## Summary

| ID | Part | Verdict |
|---|---|---|
| V01 | §1 Background and reported results | OK |
| V02 | §2.1 Phase as a nuisance | OK |
| V03 | §2.2 Where the code breaks the symmetry | FIX |
| V04 | §3 Contributions and prior work | OK |
| V05 | §4.2 Proposition 1 | OK |
| V06 | §4.3 Implementation requirements | OK |
| V07 | §4.4 Proposition 2 and universality | OK |
| V08 | §4.5 Selector family and global branch | FIX |
| V09 | §4.6 Readout | FIX |
| V10 | §5.1 Coherency, Stokes, Hopf | OK |
| V11 | §5.2 Pulse-pair caveats | OK |
| V12 | §5.3 Circularity and its null | FIX |
| V13 | §6.1–6.2 Doppler motivation and Heisenberg structure | FIX |
| V14 | §6.3 Proposition 3 (no-go) | OK |
| V15 | §6.4 Proposition 4 (canonicalization) | OK |
| V16 | §6.5 Canonicalization caveats | FIX |
| V17 | §7 Workstream C | OK |
| V18 | §8.1 Datasets and data note | WRONG |
| V19 | §8.2 Models | FIX |
| V20 | §8.3 Metrics | FIX |
| V21 | §8.4 Experiments | FIX |
| V22 | §9 Compute plan | FIX |
| V23 | §10 Risks | FIX |
| V24 | §12 References | FIX |
| V25 | Appendix A | WRONG |

**Overall:** 11 OK, 12 FIX, 2 WRONG; both WRONG verdicts concern the same tile-count note. Revision 2 has fixed every substantive issue from the revision-1 check, and the new math in workstream B (Props 3 and 4) passes exactly. What remains:
- one outdated data note;
- one cost ratio;
- a few scoping caveats for the Doppler front-end;
- the pilot's main design lesson (vary selector and head separately) is not yet in the experiment plan.

---

## Part-by-part checks

### V01 · §1 Background and reported results

| | |
|---|---|
| Claim | The selector is a complex CNN → C→R projection → mean. Every LPS variant has 100 % Cr.S in Tables 1–3, from single runs |
| Checked by | P, C02 |
| Evidence | Paper §4.2: "shift-invariant CVNNs and RVNNs score a perfect circular shift consistency". The tables give no ± values, so these are single runs. The selector structure matches the code facts in `PLAUSIBILITY_CHECK.md` §3.4 |
| Verdict | **OK** |
| Action | none |

### V02 · §2.1 Phase as a nuisance

| | |
|---|---|
| Claim | Appendix D.2 models k ~ CN(0, T). H–α, Cameron and Krogager are phase-invariant |
| Checked by | P (as in `PLAUSIBILITY_CHECK.md` §3.8) |
| Evidence | Both are confirmed in the paper (p. 13; Eqs. 35–39) |
| Verdict | **OK** |
| Action | none |

### V03 · §2.2 Where the code breaks the symmetry

| | |
|---|---|
| Claim | Bias, BN, input normalisation, PolyDec/MLP/MSoftmax and the heads break U(1). Toy flip rates are 12 / 45 / 65 / 60 / 79 % over 288 trials |
| Checked by | C02 (`results_02.txt`) |
| Evidence | 6 models × 12 inputs × 4 phases = 288 ✓. The rates match: 12.2, 44.8, 65.3, 60.1, 79.2 % ✓. Two details: the 45 % BN rate was measured with a **Hermitian** selector, not Norm; and the bias-free selector is the stale `build/lib` copy of `LPSLogitLayersV2`, not a separately named older class |
| Verdict | **FIX** (labels only) |
| Action | Write "45 % (eval mode, Hermitian selector)". Write "the stale `build/lib` copy of `LPSLogitLayersV2`" instead of "older code path" |

### V04 · §3 Contributions and prior work

| | |
|---|---|
| Claim | C1–C5. CDS's conjugate layer and SurReal are cited, and the novelty is narrowed to polyphase sampling, completeness, dense tasks, diagnostics and the Heisenberg view |
| Checked by | `PLAUSIBILITY_CHECK.md` §3.8 |
| Evidence | This is exactly the reframing the revision-1 check asked for |
| Verdict | **OK** |
| Action | none |

### V05 · §4.2 Proposition 1

| | |
|---|---|
| Claim | A phase-invariant selector makes PD and PU∘PD phase-equivariant, sample-wise even with Gumbel noise. Shift error 0, phase error ~1e-16, 0 % flips |
| Checked by | A, C02 |
| Evidence | Poly_k is C-linear, so k\* is unchanged under rotation. C02: shift error 0, median phase error 2.3e-16, 0 % flips ✓ |
| Verdict | **OK** |
| Action | none |

### V06 · §4.3 Implementation requirements

| | |
|---|---|
| Claim | Bias-free convs (including `DoubleConv`), magnitude norm, real-scale input normalisation, circular lags, invariant heads |
| Checked by | C02, T |
| Evidence | C02: zero-padded lags give shift error 1.45, magnitude norm gives 0 % flips. T: the G-backbone built to exactly this list has Ph.S ≥ 99.97 % in all 16 G-runs (float32 near-ties; corrected in V3 check, card W06), and its zero-phase and random-phase training give the same result |
| Verdict | **OK** |
| Action | none |

### V07 · §4.4 Proposition 2 and universality

| | |
|---|---|
| Claim | The Gram entries z_i z̄_j generate the U(1) invariants, separate orbits and form a proper map. Universality holds for per-location features only |
| Checked by | A, C01 |
| Evidence | A monomial z^α z̄^β is invariant iff \|α\| = \|β\|, and it then factors into pairs z_i z̄_j ✓. C01 tests T1–T6 pass ✓. The scoping to per-location features is correct |
| Verdict | **OK** |
| Action | none |

### V08 · §4.5 Selector family and global branch

| | |
|---|---|
| Claim | Polarization identity; four selectors (Norm, Norm² + linear, Hermitian, Hermitian + global); global branch figures 2.4 %, 0.60 vs 0.08 |
| Checked by | A, C01, C04 |
| Evidence | Identity checked by hand: Σ_k j^k \|a + j^k b\|² = 4 a b̄ ✓. C04 gives 0.024, 0.597 vs 0.082 ✓. **But:** by that same identity, Hermitian features with kernels (A, B, δ) are *exactly* a signed linear combination of \|(A + j^k B∘shift_δ) y\|². "Norm² + linear" with those kernels spans the same feature class, so E3's "isolates squared plus signed" compares two parametrisations of one function class, not two feature sets |
| Verdict | **FIX** (framing) |
| Action | Say that Norm² + linear and Hermitian are equally expressive at matched kernels, so the ablation tests parametrisation and optimisation, not information content. Keep the ablation |

### V09 · §4.6 Readout

| | |
|---|---|
| Claim | The segmentation head uses per-pixel magnitudes *or* zero-lag Hermitian features, then a real 1×1 conv |
| Checked by | T |
| Evidence | In the pilot, the head choice mattered more than the selector choice. With the same Norm selector, a Hermitian head gave 95.3 ± 0.0 OA against 92.7 ± 0.5 for a Norm head. Hermitian in *both* places gave 91.6 ± 5.6, because one seed stalled. The proposal leaves the head as an unspecified "or" |
| Verdict | **FIX** |
| Action | Make the head an explicit factor: Norm head vs Hermitian head, crossed with the selector (see V19) |

### V10 · §5.1 Coherency, Stokes, Hopf

| | |
|---|---|
| Claim | Zero lag gives the single-look T. Stokes parameters and Hopf S³ → S² apply to dual-pol only; Pauli gives CP² |
| Checked by | C05 |
| Evidence | Pure-state residual is −2.2e-16; Hopf invariance holds to 3.3e-16 ✓ |
| Verdict | **OK** |
| Action | none |

### V11 · §5.2 Pulse-pair caveats

| | |
|---|---|
| Claim | The reading is literal at the first layer only; it aliases above π/2 (2.0 reads as −1.14); a 0.3 ramp shifts ω̂ by 0.3 |
| Checked by | C05 |
| Evidence | `results_05.txt`: 2.00 → −1.144; a ramp of 0.3 gives a shift of +0.300 ✓ |
| Verdict | **OK** |
| Action | none |

### V12 · §5.3 Circularity and its null

| | |
|---|---|
| Claim | Noise floor √(π/(2N_eff)): 0.020 / 0.039 / 0.080 / 0.088 for white / 2× / 4× oversampling / a 200-pixel region |
| Checked by | C04 |
| Evidence | Simulated: 0.0195 / 0.0388 / 0.0803 / 0.0882 ✓. The 0.039 and 0.080 values assume oversampling on **both** axes (N_eff = 4096/4 and 4096/16). With 2× in azimuth only, the floor is 0.028 |
| Verdict | **FIX** (wording) |
| Action | Write "2× per axis" and "4× per axis". Estimate N_eff from each dataset's measured 2-D autocorrelation, not from a nominal factor |

### V13 · §6.1–6.2 Doppler motivation and Heisenberg structure

| | |
|---|---|
| Claim | Residual Doppler is a modulation, citing "a non-zero Doppler centroid and its drift within Sentinel-1 TOPS bursts". T, M and U(1) generate "the finite Heisenberg group, whose centre is exactly the global phase group" |
| Checked by | A, C07 (D7) |
| Evidence | (1) A constant centroid is a modulation ✓. A TOPS centroid *drift* is linear in azimuth, i.e. a quadratic phase (chirp), which no single grid modulation removes. D7: a 2-bin drift across a tile still changes F∘C output by 8 % (median). (2) T and M alone generate the finite Heisenberg group H(Z_N), whose centre is the N-th roots of unity. Adding U(1) gives an infinite group with centre U(1). "Finite" and "exactly U(1)" cannot both hold |
| Verdict | **FIX** |
| Action | (1) Drop TOPS drift from the motivation, or require deramping first. Note that S1SLC_CVDL is Sentinel-1 data, so its deramping status must be checked. (2) Write "H(Z_N) extended by U(1); its centre is U(1)" |

### V14 · §6.3 Proposition 3 (no-go)

| | |
|---|---|
| Claim | A linear L commuting with all T_s and M_k is cI; for C channels, L = I_N ⊗ A |
| Checked by | A, C07 (D1) |
| Evidence | The proof sketch is correct (circulant → Fourier-diagonal → cyclic permutation forces equal entries). D1, N = 8: commutant of T alone has dimension 8 (circulants); of {T, M}, 1. With C = 2: 32 and 4 = C² ✓ |
| Verdict | **OK** |
| Action | none. Optional: note that modReLU *does* commute with modulations, so the no-go is about linear layers only, as stated |

### V15 · §6.4 Proposition 4 (canonicalization)

| | |
|---|---|
| Claim | k̃(M_k z) = k̃(z) + k mod N; C(T_s M_k z) = e^{2πj(k+k̃)s/N} T_s C(z); F∘C is exactly shift-equivariant and modulation-invariant |
| Checked by | A, C07 (D2–D4) |
| Evidence | Algebra redone by hand: R̂(M_k z) = e^{−2πjk/N} R̂(z), and the phase factor follows by substitution ✓. D2: 0/300 failures for modulation and 0/300 for shift. D3: maximum error 5.5e-15. D4 (toy G-equivariant LPS + \|·\| readout): modulation error 1.1e-15, shift-after-modulation error 1.4e-15, 0/20 LPS flips. Without C: output change 0.69 and 14/20 flips |
| Verdict | **OK** |
| Action | none. State that it holds along one axis (azimuth) and for circular shifts only. Range modulations and crop shifts are not covered |

### V16 · §6.5 Canonicalization caveats

| | |
|---|---|
| Claim | Discontinuity at ties is unavoidable; off-grid residual ≤ π/N; canonicalization may remove label information |
| Checked by | C07 (D5, D6) |
| Evidence | D5: off-grid residual max 0.096 rad/sample against a bound of π/N = 0.098 ✓. **Missing caveat**, D6: on spectrally white speckle, \|R̂(1)\|/R̂(0) = 0.015, and k̃ changes under 20 dB noise in **46 %** of tiles. On band-limited, SLC-like speckle (ratio 0.51) it changes in 0 %. Exact invariance still holds, but on low-coherence tiles the canonical frame is essentially random and noise-unstable |
| Verdict | **FIX** |
| Action | Add D6 to §6.5 and §10. Report \|R̂(1)\|/R̂(0) per dataset in E0. Possible mitigation: gate on that ratio. It is shift-, phase- and modulation-invariant, so the gate itself is exact, but gated-off tiles lose modulation invariance |

### V17 · §7 Workstream C

| | |
|---|---|
| Claim | Fractional shifts via FFT ramp; Michaeli et al. APS 82.11 % clean vs 79.68 % worst case over half-pixel translations; modulated LPF; crop shifts |
| Checked by | `PLAUSIBILITY_CHECK.md` §3.8, A |
| Evidence | Michaeli et al. is now described correctly ✓. h[n]e^{jω₀n} is a convolution, so it is C-linear and shift-equivariant ✓ |
| Verdict | **OK** |
| Action | none |

### V18 · §8.1 Datasets and data note

| | |
|---|---|
| Claim | ALOS-2 has "44,478 tiles from the full 22,608×8,080 image". The data note says PolSF comes from a 4200×2000 crop, so 3,397 tiles is impossible and the loader should be checked |
| Checked by | P, C06 |
| Evidence | (1) Already resolved in revision-1 §3.8 and `results_06.txt`: the PolSF README crop box (736, 2832, 3520, 7888) is 2784×5056 px, which gives **exactly 3,397 tiles**. The paper names the wrong crop size; nothing is inconsistent. (2) Paper App. E.1: the ALOS-2 *experiments* use "a crop of the original image … 4200×2000", i.e. at most **2,015 tiles**, not 44,478. (3) Timings 38 s × 500, 22 s × 50 and 32 m 30 s × 100 ✓. Weight decay 5e-4 and τ 1e-5 for PolSF, and the repo config 0.005 / 10, are as in the revision-1 check ✓ |
| Verdict | **WRONG** (data note) |
| Action | Replace the data note with: "PolSF: 3,397 tiles from the 2784×5056 README crop box. ALOS-2: the experiments use a 4200×2000 crop (≤ 2,015 tiles); 44,478 is the full-image count." In the ALOS-2 row, say which of the two you train on |

### V19 · §8.2 Models

| | |
|---|---|
| Claim | Models 1–6, with clean LPS-Norm as the most important new baseline |
| Checked by | T |
| Evidence | The clean LPS-Norm baseline is present ✓. In the pilot, the best and most stable model was **Norm selector + Hermitian head** (95.3 ± 0.0). None of the listed models has that combination, because each model uses one projection for both selector and head |
| Verdict | **FIX** |
| Action | Add "clean, Norm selector + Hermitian head". In E3, cross selector {Norm, Hermitian} × head {Norm, Hermitian} |

### V20 · §8.3 Metrics

| | |
|---|---|
| Claim | Ph.S at φ ∈ {π/4, π/2, π, 2} with flip counts; float64; "rotations by π/2 and π are exact in floating point" |
| Checked by | C03, A |
| Evidence | The float32 noise (up to 6e-5) and gap (down to 1e-6) figures match `results_03.txt` ✓. Exactness holds only if the rotation is applied as an exact multiplication (−b + ja, or negation). `exp(1j·π/2)` = 6.1e-17 + 1j and `exp(1j·π)` = −1 + 1.2e-16j are not exact. T: selector flips (80 %) and pixel changes (Ph.S 95.5 %) differ a lot, so reporting both is right ✓ |
| Verdict | **FIX** (one sentence) |
| Action | Write "exact when applied as (a, b) → (−b, a) or negation, not via `torch.polar`/`exp`" |

### V21 · §8.4 Experiments

| | |
|---|---|
| Claim | E0–E5 with expected outcomes. E1: "clean LPS-Norm close to Hermitian" |
| Checked by | T |
| Evidence | The pilot agrees with the E1 expectation: G-Norm 92.7 vs G-Herm 91.6 ± 5.6. It adds two lessons the plan does not yet use. (1) The phase-shortcut damage is large only for the class that differs in pseudo-covariance: improper-vol recall drops to 25–31 % when non-invariant models are trained at phase 0. Classes that differ only in relative phase are unaffected (94–97 %). (2) Lags gave no gain (zero-lag 94.7 ± 0.3 vs lags 91.6 ± 5.6) |
| Verdict | **FIX** |
| Action | In E0, predict that the released models' Ph.S sensitivity is concentrated in classes whose κ̂ exceeds the null. That ties the two halves of E0 together and makes the outcome testable. Cite the pilot as preliminary evidence (new appendix) |

### V22 · §9 Compute plan

| | |
|---|---|
| Claim | Total ≈ 65 A100-h (5.3 + 24 + 18 + 8 + 10), i.e. 200–390 local GPU-h. "ALOS-2 is about 16× cheaper per run" |
| Checked by | C06, A |
| Evidence | Each row recomputed: 38 × 150 / 3600 = 1.58 h × 15 = 23.8 ✓; 60 × 0.31 = 18.3 ✓; 1.58 × 0.85 × 6 = 8.1 ✓; 1.58 × 6 = 9.5 ✓; sum 65 ✓. **But** 16× (exactly 17.3×) is the ratio against *uncapped* 500-epoch PolSF. Against the 150-epoch cap the plan actually uses, it is **5.2×** |
| Verdict | **FIX** |
| Action | Write "≈ 5× cheaper than a capped PolSF run" |

### V23 · §10 Risks

| | |
|---|---|
| Claim | Six risks with fallbacks |
| Checked by | T, C07 |
| Evidence | Two risks seen in the pilot or C07 are missing. (1) The Hermitian *selector* destabilises training: 1 of 2 seeds stalled at loss 0.30. (2) The Doppler frame is unstable on low-coherence tiles (V16) |
| Verdict | **FIX** |
| Action | Add both rows. Fallbacks: (1) Norm selector + Hermitian head; (2) report the coherence ratio and gate the front-end |

### V24 · §12 References

| | |
|---|---|
| Claim | 14 references; 5 and 11 are marked "to confirm" |
| Checked by | P, `PLAUSIBILITY_CHECK.md` §3.8 |
| Evidence | Refs 1–4, 6–9 and 13 match the venues already checked. Refs 5 and 11 are flagged by the authors themselves, and ref 12 (Sensors 18(10):3293) was not verified in this session (offline) |
| Verdict | **FIX** |
| Action | Resolve 5, 11 and 12 before submission |

### V25 · Appendix A

| | |
|---|---|
| Claim | Data row: "tile-count inconsistency and config mismatch flagged" |
| Checked by | same as V18 |
| Evidence | The tile count is not inconsistent (V18). The config mismatch is real ✓ |
| Verdict | **WRONG** (data row) |
| Action | Write "PolSF tile count explained by the README crop; ALOS-2 crop size clarified; config mismatch flagged" |

---

## Files added for this check

| File | Purpose |
|---|---|
| `checks/check_07_doppler_canonicalization.py` | D1–D7: Prop 3 commutant dimension; Prop 4 covariance, the phase factor and exact F∘C invariance with the toy G-equivariant LPS; off-grid bound; k̃ stability; TOPS-like drift |
| `checks/results_07.txt` | Its output |
| `PROPOSAL_V2_CHECK.md` | This report |

Rerun: `uv run python checks/check_07_doppler_canonicalization.py`.
