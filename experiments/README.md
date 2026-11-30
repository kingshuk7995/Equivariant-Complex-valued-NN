# Follow-up experiments (items 1–6)

Code for the six follow-up items proposed after the v3 check. Two entry points, both restartable and documented at the top of each script:

| command | items | needs | time |
|---|---|---|---|
| `bash experiments/run_realdata.sh` | 1: E0 on real ALOS-2 / PolSF data | download (~a few GB), authors' code | ≈ ½–1 day, mostly 2 PolSF trainings; `fetch diag` alone ≈ 1 h |
| `bash experiments/run_local.sh` | 2–6: synthetic data | nothing | ≈ 5.5–6 h |

## Items

| item | question | code | output |
|---|---|---|---|
| 1b | Are real classes non-circular? Is there Doppler/coherence for workstream B? | `realdata/diagnostics.py` | `realdata/results/diagnostics.md` |
| 1d | Do the released ALOS-2 autoencoders break phase symmetry, and where (selector vs rest)? | `realdata/e0_alos_checkpoints.py` | `e0_alos.jsonl` |
| 1e–f | Same for PolSF segmentation, per class, plus the κ̂–sensitivity correlation | `realdata/train_polsf.py`, `realdata/e0_polsf.py` | `e0_polsf.jsonl` |
| 2 | Selector × head, full 2×2, 5 seeds, 3000 steps | `local/grid.py 2` | `results/item2.jsonl` |
| 3 | Normalised coherency projection (bounded, texture-invariant on its input) | `local/grid.py 3`, `train/models.py:Coherency` | `results/item3.jsonl` |
| 4 | Does the phase shortcut need a non-circular class? | `local/grid.py 4` | `results/item4.jsonl` |
| 5 | Soft (weighted) Doppler frame vs hard canonicalization | `checks/check_09_soft_frame.py` | `checks/results_09.txt` (regenerated on run; results in `RESULTS.md` §3) |
| 6 | Is the pilot's Ph.S < 100 % numerical? TF32 vs float32 vs float64 | `local/eval_f64.py` | `results/item6.jsonl` |

Tables: `results/LOCAL_RESULTS.md` and `realdata/results/REALDATA_RESULTS.md` (auto-generated).

## Real-world test on MSTAR (`mstar/`)

This was added because the course asks for real-world usage, and the ALOS-2 / PolSF source server (IETR) was unreachable on 2026-11-13.

**Task.** MSTAR is the standard real SAR automatic-target-recognition benchmark:
- single-look complex X-band chips, 10 vehicle classes;
- train on 17° depression angle (3,671 chips), test on 15° (3,203 chips), all serial numbers (the standard SOC subset has 2,747 / 2,425);
- data from the Kaggle dataset `scream11/mstar-complex-mat`, which stores magnitude and phase.

**Models:**
- real-CNN + real-LPS classifiers (`train/models.py:InvClassifier`): Real-Amp, Real-ReIm, Real-ReIm+phaug, and the invariant-first Inv-Herm and Inv-Coh;
- fully complex LPS networks (`LPSClassifier`): P-Norm and G-Norm/H0.

All models train on 100 % and 20 % of the training chips, except the fully complex ones, which ran at 100 % only. Each configuration ran with 3 seeds, 36 runs in total, finished on Kaggle plus the local GPU.

**Results and findings: see [mstar/README.md](mstar/README.md).** In short:
- The amplitude-only CNN is best: 92.1 %.
- Invariant-first matches Re/Im accuracy (85 %) with exact phase invariance. Re/Im reaches 96.3 % consistency, 96.8 % with augmentation.
- Fully complex LPS networks fail on speckled real data.
- Residual Doppler: solved by an exact lag-1 autocorrelation canonicaliser (follow-up grid A/B). Fusing amplitude with phase features does not beat amplitude alone.

**Tests.** Each test applies a real acquisition nuisance:

| nuisance | what it is physically | how it is simulated |
|---|---|---|
| global phase | range to the target modulo the ~3 cm wavelength | random phase per chip |
| target displacement | target not centred in the chip | crop window moved by 2, 4 or 8 px (a non-circular shift) |
| residual Doppler | frequency offset | modulation by 1, 2 or 4 bins |

Evaluation runs in strict float32.

**How to run:**
- **Local:** `uv run python experiments/mstar/mstar.py prepare && uv run python experiments/mstar/mstar.py grid [--shard i/n]`, then `summarize`. The data comes from `kaggle datasets download scream11/mstar-complex-mat -p experiments/mstar/data --unzip`.
- **Kaggle:** `bash experiments/mstar/kaggle_push.sh push|status|fetch`. The code goes up as a private dataset, and each shard runs as a private T4 kernel on your own account. `fetch` merges the shard results into `mstar/results/` and writes `MSTAR_RESULTS.md`.

**Restarts.** Runs checkpoint every 250 steps and resume. Finished runs are skipped. A Kaggle shard can continue from its previous version's output with `RESUME=1`.

## Changes to `train/` (additive, defaults unchanged)

- `models.py`: `Coherency` projection (`coh`, `cohl`), the new model names in `MODELS`, a `lowpass` dtype fix so float64 evaluation works, and `LPSClassifier` / `build_classifier` for MSTAR.
- `data.py`: `n_classes` (5 drops the improper class) and `texture_shape`.
- `train.py`:
  - `--n-classes`;
  - `--ckpt-dir` / `--ckpt-every`, for atomic checkpoints, exact resume (model, optimizer, scheduler, RNG) and saving `final.pt`;
  - an extra `oa_tex` metric (heavier-tailed test texture).

## What was tested before handing over

All tests were short, on this machine.

- **Items 2–6, end to end on small runs:**
  - all new models build;
  - kill-and-resume continues from the checkpoint;
  - the grid skips finished configs;
  - item 6 evaluates and skips evaluated models;
  - summaries render.

  Item 5 ran in full:
  - the soft frame is exact (about 1e-15);
  - the jump across a rounding tie drops from 0.143 to 0.0013;
  - it costs 3 forward passes at h = 1.5;
  - it gives no gain in noise robustness.
- **Item 6 smoke test:** with TF32 (PyTorch's default for cuDNN convolutions, and what `train.py` enables), worst-case Ph.S is 99.993 %. With strict float32 or float64 it is exactly 100 %.
- **Item 1b, on synthetic tiles with a planted non-circular class and a Doppler offset:**
  - the rank test is calibrated (≈ 5 % on circular classes);
  - the planted class is found (κ̂ 0.74 vs null 0.036) **only after coherence-gated demodulation**. A Doppler offset hides non-circularity from the pooled κ̂, and demodulating an incoherent axis destroys it. Both effects are now handled in the code.
- **Item 1e–f loop logic** (training, split, focal loss, τ schedule, checkpoint and resume, extending epochs, E0 metrics): tested with a stand-in model that has the authors' `encode`/`decode` interface.

**Not executed here:** anything that imports the authors' code or loads their checkpoints (steps `e0alos`, `train`, `e0polsf`). The sandbox does not let me run third-party repository code, so these paths were written against their source and the torchcvnn API but are untested. The real download was not run either. If a step fails, the scripts stop with the error and keep all finished work. Fix it and rerun the same command.
