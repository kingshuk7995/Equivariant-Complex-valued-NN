# Check of proposal_v3.md (Revision 3, 6 Nov 2026)

This check uses the same format as `PROPOSAL_V2_CHECK.md`: one identical card per part, with the same fields, order and verdict scale. Cards are numbered W01–W27. W01–W25 cover the same parts as V01–V25, so the two reports can be read side by side. W26–W27 cover the new appendices.

Sources:
- the base paper (P);
- the earlier check scripts (C01–C07);
- the training pilot (T, `train/results/grid.jsonl`);
- algebra by hand (A);
- **new:** `checks/check_08_two_axis_gate.py` → `checks/results_08.txt` (C08);
- **new:** a web check of the references (W).

Nothing was committed and no code was deleted.

| Field | Meaning |
|---|---|
| **Claim** | What the proposal states, in one line |
| **Checked by** | P, C01–C08, T, A, W |
| **Evidence** | The number or derivation that decides it |
| **Verdict** | **OK** = correct as written · **FIX** = correct in substance, wording or a number needs changing · **WRONG** = the statement is false or the design cannot deliver what it says |
| **Action** | What to change; "none" if OK |

## Summary

| ID | Part | Verdict |
|---|---|---|
| W01 | §1 Background | OK |
| W02 | §2.1 Phase as a nuisance | OK |
| W03 | §2.2 Where the code breaks the symmetry | OK |
| W04 | §3 Contributions and prior work | OK |
| W05 | §4.2 Proposition 1 | OK |
| W06 | §4.3 Implementation requirements | FIX |
| W07 | §4.4 Proposition 2 | OK |
| W08 | §4.5 Projection family | OK |
| W09 | §4.6 Readout | OK |
| W10 | §5.1 Coherency, Stokes, Hopf | OK |
| W11 | §5.2 Pulse-pair caveats | OK |
| W12 | §5.3 Circularity | OK |
| W13 | §6.1–6.2 Motivation, scope, Heisenberg | OK |
| W14 | §6.3 Proposition 3 | OK |
| W15 | §6.4 Proposition 4, two-axis | OK |
| W16 | §6.5 Caveats and coherence gate | FIX |
| W17 | §7 Workstream C | OK |
| W18 | §8.1 Datasets | OK |
| W19 | §8.2 Models | FIX |
| W20 | §8.3 Metrics | OK |
| W21 | §8.4 Experiments | WRONG |
| W22 | §9 Compute plan | FIX |
| W23 | §10 Risks | OK |
| W24 | §12 References | FIX |
| W25 | Appendix A | OK |
| W26 | Appendix B (pilot) | FIX |
| W27 | Appendix C (change map) | OK |

**Overall:** 20 OK, 6 FIX, 1 WRONG.
- **All 14 FIX/WRONG items from the V-cards are applied correctly.** The two departures (two-axis Prop 4, lags "inconclusive") are justified: C08 confirms the two-axis case exactly.
- **The one WRONG card is a design gap.** The 2×2 selector × head experiment cannot run as specified. The autoencoder on ALOS-2 has no head, and the PolSF runs that E3 reuses from E1 cover only three of the four cells.
- **One FIX is my own earlier error:** the "Ph.S = 100.0 % in all 18 G-runs" figure from card V06. The pilot actually has 16 G-runs with Ph.S of 99.97–99.99 %. I have corrected it in `PROPOSAL_V2_CHECK.md` and `train/TRAINING_RESULTS.md`.

---

## Part-by-part checks

### W01 · §1 Background

| | |
|---|---|
| Claim | Same as V01; adds "the tables report single runs, with no ± values" |
| Checked by | P |
| Evidence | Unchanged from V01 ✓ |
| Verdict | **OK** |
| Action | none |

### W02 · §2.1 Phase as a nuisance

| | |
|---|---|
| Claim | Same as V02 |
| Checked by | P |
| Evidence | Unchanged ✓ |
| Verdict | **OK** |
| Action | none |

### W03 · §2.2 Where the code breaks the symmetry

| | |
|---|---|
| Claim | Toy rates with the trial count (6 × 12 × 4 = 288). BN rate labelled "eval mode, Hermitian selector". The stale `build/lib` copy is named |
| Checked by | C02 |
| Evidence | Both V03 label fixes are applied ✓ |
| Verdict | **OK** |
| Action | none |

### W04 · §3 Contributions and prior work

| | |
|---|---|
| Claim | C2 now covers selector *and* head features; SurReal described as scaling/rotation-equivariant layers on a manifold |
| Checked by | W |
| Evidence | SurReal: the convolution is a weighted Fréchet mean, equivariant to scaling and rotation, with an invariant distance transform ✓ |
| Verdict | **OK** |
| Action | none |

### W05 · §4.2 Proposition 1

| | |
|---|---|
| Claim | As V05, with "median phase error 2.3e-16" |
| Checked by | C02 |
| Evidence | `results_02.txt`: 2.29e-16 ✓ |
| Verdict | **OK** |
| Action | none |

### W06 · §4.3 Implementation requirements

| | |
|---|---|
| Claim | "the pilot's G-backbone built to this list had Ph.S = 100.0 % in all 18 runs" |
| Checked by | T |
| Evidence | `grid.jsonl` has **16** G-runs: 8 in setting A, 4 in B, 4 in C. Ph.S ranges from **99.966 % to 99.993 %**. Selector flips are 0–0.2 % (at most 1 of 512 tiles). The cause is float32 near-ties, exactly as C03 predicted. The tables printed 100 only because of rounding. **This error came from my card V06**, which the proposal copied faithfully |
| Verdict | **FIX** |
| Action | Write "Ph.S ≥ 99.97 % in all 16 runs; the residual is float32 near-ties (selector flips ≤ 0.2 %)". This supports the float64 evaluation rule in §8.3 |

### W07 · §4.4 Proposition 2

| | |
|---|---|
| Claim | Unchanged; the layer class is now described as "few or no lags" |
| Checked by | A, C01 |
| Evidence | As V07 ✓ |
| Verdict | **OK** |
| Action | none |

### W08 · §4.5 Projection family

| | |
|---|---|
| Claim | Norm² + linear and Hermitian span the same class at matched kernels, so the ablation tests parametrisation. Zero lag is the default; lags are an ablation |
| Checked by | A |
| Evidence | The V08 fix is applied correctly ✓ |
| Verdict | **OK** |
| Action | none |

### W09 · §4.6 Readout

| | |
|---|---|
| Claim | Head is an explicit factor; the default is Norm selector + Hermitian head, "pending real-data confirmation in E3" |
| Checked by | T |
| Evidence | Consistent with the pilot, and correctly hedged ✓ |
| Verdict | **OK** |
| Action | none |

### W10 · §5.1 Coherency, Stokes, Hopf

| | |
|---|---|
| Claim | Unchanged |
| Checked by | C05 |
| Evidence | As V10 ✓ |
| Verdict | **OK** |
| Action | none |

### W11 · §5.2 Pulse-pair caveats

| | |
|---|---|
| Claim | Unchanged |
| Checked by | C05 |
| Evidence | As V11 ✓ |
| Verdict | **OK** |
| Action | none |

### W12 · §5.3 Circularity

| | |
|---|---|
| Claim | Floors labelled per axis; azimuth-only floor 0.028; N_eff from the measured autocorrelation; ship noncircularity cited (Zhao and Liu 2018) |
| Checked by | C04, A, W |
| Evidence | √(π/(2·2048)) = 0.0277 ✓. The Zhao and Liu paper uses noncircularity for ship detection on ALOS-2 HH SLC data ✓. Also relevant: El-Darymli et al. (OCEANS 2014) report that SLC chips of *extended* targets are inherently noncircular, with strength depending on resolution. That is direct prior support for E0's κ hypothesis |
| Verdict | **OK** |
| Action | none. Optional: cite El-Darymli et al. 2014 here as well as in the reference list |

### W13 · §6.1–6.2 Motivation, scope, Heisenberg

| | |
|---|---|
| Claim | TOPS drift is a scope limit (needs deramping); S1SLC deramping must be checked; H(Z_N) extended by U(1) has centre U(1) |
| Checked by | A, C07 (D7) |
| Evidence | Both V13 fixes are applied ✓. "ALOS-2 and PolSF come from stripmap acquisitions" is consistent: PALSAR-2 full-pol data are stripmap, and the PolSF crop used is from the ALOS-2 scene |
| Verdict | **OK** |
| Action | none |

### W14 · §6.3 Proposition 3

| | |
|---|---|
| Claim | As V14; adds the commutant dimensions and the "linear layers only" note |
| Checked by | C07 (D1) |
| Evidence | 8 / 1 / 32 / 4 ✓ |
| Verdict | **OK** |
| Action | none |

### W15 · §6.4 Proposition 4, two-axis

| | |
|---|---|
| Claim | Per-axis estimators. A modulation along the other axis cancels inside R̂_a. The two-axis phase factor is the product of the per-axis factors. F∘C is invariant to modulations on both axes. "The two-axis extension … still needs its own test" |
| Checked by | A, **C08 (E1–E3)** |
| Evidence | Algebra: in z[**n**]·conj(z[**n**+e_a]), a modulation along the other axis contributes e^{2πjk n_b/N_b} to both factors, so it cancels ✓. C08 E1: 0/600 own-axis and 0/600 cross-axis covariance failures. E2: two-axis phase factor error at most 1.1e-14. E3: F∘C with the toy G-LPS gives a joint (az, rg) modulation error of 3.0e-15 and a shift-after-modulation error of 3.0e-15 |
| Verdict | **OK** (the departure from V15 is justified) |
| Action | Replace "still needs its own test" with the C08 numbers |

### W16 · §6.5 Caveats and coherence gate

| | |
|---|---|
| Claim | ρ_a = \|R̂_a(1)\|/R̂_a(0) is invariant to shifts, phase and modulations, so the gate is exact. Gated-off tiles lose modulation invariance |
| Checked by | C08 (E4, E5) |
| Evidence | E4: ρ_a changes by at most 4.4e-16 under shift + phase + two-axis modulation ✓. E5, gate at ρ\* = median: shift error at most 9.1e-16 ✓; gated-on azimuth modulation error 1.1e-15 ✓; gated-off median 0.27, i.e. not invariant, as the proposal states ✓. Gate decisions flipped under 20 dB noise in 0/100 tiles. **Notation:** §6.4 defines R̂_a(z) as a function of the input, with lag 1 built in, while §6.5 writes R̂_a(1) and R̂_a(0) as if the argument were a lag |
| Verdict | **FIX** (notation only) |
| Action | Write ρ_a(z) = \|R̂_a(z)\| / Σ_c Σ_**n** \|z_c[**n**]\|². Add a note that the hard gate is a second discontinuity at ρ_a = ρ\*, and report how many tiles fall within ±5 % of ρ\* |

### W17 · §7 Workstream C

| | |
|---|---|
| Claim | As V17; crop shifts are stated to be guaranteed by neither LPS nor the front-end |
| Checked by | A |
| Evidence | Correct, since both proofs need circular shifts ✓ |
| Verdict | **OK** |
| Action | none |

### W18 · §8.1 Datasets

| | |
|---|---|
| Claim | ALOS-2: ≤ 2,015 tiles from the 4200×2000 crop. PolSF: 3,397 tiles from the 2784×5056 box. Cost ratio ≈ 5×. Config note kept |
| Checked by | P, C06 |
| Evidence | The V18 fix is applied correctly ✓ |
| Verdict | **OK** |
| Action | none |

### W19 · §8.2 Models

| | |
|---|---|
| Claim | Seven models. Model 2 is Norm/Norm, model 3 is Norm/Hermitian (the default), model 4 is Hermitian/Hermitian ± global. Model 5 is "ours with the released backbone: isolates the backbone's effect" |
| Checked by | A |
| Evidence | **The ALOS-2 autoencoder has no head (§4.6).** On ALOS-2, models 2 and 3 are therefore the same network, and model 4 reduces to "Hermitian selector ± global". Running "Models 1–6 on ALOS-2" (E1) would spend seeds on duplicate configurations. Model 5 also does not say which "ours" it is (model 3 or 4) |
| Verdict | **FIX** |
| Action | State that on ALOS-2 the models collapse to selector variants {Norm, Hermitian, Hermitian + global}. Define model 5 as model 3 on the released backbone |

### W20 · §8.3 Metrics

| | |
|---|---|
| Claim | Exact rotations only via (a, b) → (−b, a) or negation; selector flips and pixel changes reported separately; Md.S on both axes plus the gated-off fraction |
| Checked by | A, T |
| Evidence | The V20 fix is applied ✓. "80 % flips against 95.5 % unchanged pixels" matches P-Poly in setting A ✓ |
| Verdict | **OK** |
| Action | none |

### W21 · §8.4 Experiments

| | |
|---|---|
| Claim | E3: "**2×2 crossed:** selector {Norm, Hermitian} × head {Norm, Hermitian} … mainly on ALOS-2 (selector) and PolSF (head)". §9: "the head factor of E3 on PolSF reuses E1 runs". E0: "sensitivity concentrates in classes whose κ̂ exceeds the null … falsified if sensitivity is spread evenly" |
| Checked by | A |
| Evidence | (1) A crossed design must run all four cells on **one** dataset, and only PolSF has a head. The PolSF runs in E1 are Norm/Norm, Norm/Herm and Herm/Herm **+ global**. The cells **Herm/Norm** and plain **Herm/Herm** are missing, so neither the interaction nor the selector main effect can be estimated. Splitting the factors across datasets also confounds them with the task. (2) For E0: the released models are sensitive *everywhere* through bias and BN (V03: 12 % / 45 % toy flips), so "spread evenly" will hold to first order whatever κ̂ is. The prediction must be about the **excess** over a class-independent baseline |
| Verdict | **WRONG** (E3 cannot deliver a 2×2) and **FIX** (E0 wording) |
| Action | (1) Run the full 2×2 on PolSF: add Herm/Norm and Herm/Herm, with global as a separate ablation. Run the remaining selector ablations (rank, lags, Norm² + linear) on ALOS-2. (2) Reword E0: "per-class Ph.S drop, minus the median drop over classes, correlates with κ̂ minus its null" (Spearman ρ over classes and channels). This is falsified if the correlation is ≤ 0 |

### W22 · §9 Compute plan

| | |
|---|---|
| Claim | E1 PolSF 18 runs, 28 A100-h; total about 70 A100-h, i.e. 210–420 local GPU-h |
| Checked by | A |
| Evidence | The arithmetic is correct: 18 × 1.58 = 28.5; 5.3 + 28 + 18 + 8 + 10 = 69.3 ✓. The two cells W21 adds are not budgeted. At 2 seeds (the E3 rule in §8.3) they cost 4 × 1.58 = 6.3 A100-h; at 3 seeds, 9.5 A100-h |
| Verdict | **FIX** |
| Action | Add an "E3 PolSF 2×2 completion" row: 4–6 runs, 6–10 A100-h. The new total is about 76–79 A100-h, or 230–475 local GPU-h |

### W23 · §10 Risks

| | |
|---|---|
| Claim | New rows: Hermitian-selector stall, Doppler instability, pilot transfer, S1SLC deramping |
| Checked by | T, C07 |
| Evidence | The V23 fix is applied, with extra useful rows ✓ |
| Verdict | **OK** |
| Action | none |

### W24 · §12 References

| | |
|---|---|
| Claim | Ref 5 has volume, pages and DOI; ref 8 has PMLR pages; ref 12 has authors and DOI; ref 11 "venue and year to fill"; TAES 2016 added |
| Checked by | W |
| Evidence | **Ref 5:** TNNLS 33(3):940–951, 2022 ✓ ([bib record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_pubmed_primary_33170785), [arXiv 1910.11334](https://arxiv.org/abs/1910.11334v3)). **Ref 8:** PMLR 235:12228–12267 ✓ ([PMLR](https://proceedings.mlr.press/v235/dym24a.html)). **Ref 12:** Yu-Huan Zhao and Peng Liu, Sensors 18(10):3293, doi 10.3390/s18103293, ALOS-2 HH ✓ ([MDPI](https://www.mdpi.com/1424-8220/18/10/3293)). **Ref 11 can now be filled:** OCEANS 2014, doi 10.1109/OCEANS.2014.7003163 ([record](https://researchr.org/publication/El-DarymliMGPM15/bibtex), [MUN repository](https://research.library.mun.ca/11797)). **TAES paper:** authors and title ✓, doi 10.1109/TAES.2015.140757 ([record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_journals_1792641179)); the volume and pages 52(2):786–808 were not confirmed by the search |
| Verdict | **FIX** |
| Action | Ref 11: "OCEANS 2014, doi:10.1109/OCEANS.2014.7003163". TAES: add the DOI and confirm the pages on IEEE Xplore |

### W25 · Appendix A

| | |
|---|---|
| Claim | Revision history; the incorrect tile-count row is removed |
| Checked by | — |
| Evidence | The V25 fix is applied ✓ |
| Verdict | **OK** |
| Action | none |

### W26 · Appendix B (pilot)

| | |
|---|---|
| Claim | Five findings. "Lags inconclusive" because the lag run is the stalled-seed configuration. "Two seeds cannot support ± 0.0" |
| Checked by | T |
| Evidence | (1) The row "Ph.S = 100.0 % in all 18 G-runs" has the same error as W06: 16 runs, 99.97–99.99 %. (2) The lags departure is justified. With the stalled seed excluded, seed 0 gives 95.5 (lags) vs 95.0 (zero lag), i.e. no measurable difference. My V21 wording "no gain" was too strong. (3) "The head matters more than the selector" rests on one comparison per factor. Head: +2.6 (G-Norm → G-Norm/HH). Selector: G-Norm/HH vs G-Herm, which seed 0 alone puts at about 0 (95.3 vs 95.5). The appendix already calls this a hypothesis ✓ |
| Verdict | **FIX** (item 1 only) |
| Action | Correct the Ph.S row as in W06 |

### W27 · Appendix C (change map)

| | |
|---|---|
| Claim | Every V-card is mapped to a change; two departures are explained |
| Checked by | this report, W01–W26 |
| Evidence | All 14 FIX/WRONG V-cards have a matching, correctly applied change ✓. Both departures are justified (W15, W26) ✓ |
| Verdict | **OK** |
| Action | Optionally add a "V06 → W06" row after correcting the run count |

---

## Files added or changed for this check

| File | Change |
|---|---|
| `checks/check_08_two_axis_gate.py` | **New.** E1–E5: per-axis and cross-axis covariance, two-axis phase factor, two-axis F∘C exactness, invariance of the gate statistic, gated F∘C and gate stability |
| `checks/results_08.txt` | **New.** Its output |
| `PROPOSAL_V3_CHECK.md` | **New.** This report |
| `PROPOSAL_V2_CHECK.md` | V06 evidence corrected (16 runs, Ph.S ≥ 99.97 %) |
| `train/TRAINING_RESULTS.md` | §3.2 and §3.6 corrected: Ph.S of G-models is 99.97–99.99 % (rounds to 100), and flips are 0–0.2 % |

Rerun: `uv run python checks/check_08_two_axis_gate.py`.
