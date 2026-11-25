#!/usr/bin/env bash
# =============================================================================
# run_af.sh — SAR autofocus application on MSTAR (grid "af")
# =============================================================================
#
# QUESTION
#   Uncompensated platform motion leaves an azimuth phase error in a SAR image, which defocuses it.
#   (1) How much does that hurt target recognition?
#   (2) Does an exact autofocus canonicaliser built into the network make recognition immune, and how
#       does it compare with classical autofocus (PGA) and with training on blurred images?
#   Details: experiments/mstar/README.md, section "Application: SAR autofocus".
#
# USAGE (from anywhere inside the repo; Linux, WSL or Git Bash on Windows)
#   bash experiments/run_af.sh                 # everything, in order (skips steps already done)
#   bash experiments/run_af.sh <step> [...]    # only the given steps, e.g.  bash experiments/run_af.sh probe
#   SHARD=0/2 bash experiments/run_af.sh train # train half of the grid (other machine: SHARD=1/2)
#
# STEPS                                                              time (laptop GPU, 8 GB)
#   setup   git lfs pull (39 saved weights) + uv sync               a few minutes
#   check   exactness check of the canonicaliser, CPU               seconds
#   data    download MSTAR from Kaggle (needs ~/.kaggle token)      ~580 MB download
#   prepare build the data cache                                    a few minutes, CPU, ~860 MB on disk
#   probe   afeval on the 39 saved models: does blur hurt them?     ~30–60 min
#   train   train the 36 "af" models (6 models x 2 fractions x 3 seeds)   ~5–7 h (resumable)
#   eval    afeval again: adds the newly trained models             ~20–40 min
#
# RESTARTABLE: every step can be re-run. Training checkpoints every 250 steps and skips finished
#   runs; afeval skips models already in results_af.jsonl. If anything stops, run the same command again.
#
# PREREQUISITES: git-lfs, uv, and a Kaggle API token (only for "data"). GPU recommended; CPU works but is slow.
#
# OUTPUT (send these back, or commit them):
#   experiments/mstar/results/AF_RESULTS.md       tables: accuracy under each phase error, per axis
#   experiments/mstar/results/results_af.jsonl    raw numbers
#   experiments/mstar/results/results.jsonl       training runs (standard metrics)
#   experiments/logs/run_af.log                   full log
#
# HOW TO READ THE RESULT: in AF_RESULTS.md, look at Real-Amp first. If its accuracy drops clearly
#   from "clean" to quad8pi / rw1pi, motion blur matters; then compare the +afcanon, +pga and
#   +defaug rows. One of the two axes should hurt much more: that one is azimuth.
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export MSTAR_OUT="experiments/mstar/results"
LOG="experiments/logs/run_af.log"
mkdir -p experiments/logs "$MSTAR_OUT"
PY="uv run python -u"
MS="experiments/mstar/mstar.py"
STEPS="${*:-setup check data prepare probe train eval}"

say() { echo -e "\n=== $* ($(date '+%F %T')) ===" | tee -a "$LOG"; }

for step in $STEPS; do
  case "$step" in
    setup)
      say "setup: LFS weights + environment"
      command -v git-lfs >/dev/null || git lfs version >/dev/null 2>&1 || { echo "install git-lfs first"; exit 1; }
      git lfs install --local >/dev/null
      git lfs pull 2>&1 | tee -a "$LOG"
      n=$(find experiments/mstar/weights -name final.pt -size +100k | wc -l)
      echo "saved weights present: $n / 39" | tee -a "$LOG"
      uv sync 2>&1 | tail -2 | tee -a "$LOG" ;;
    check)
      say "check: autofocus canonicaliser exactness (CPU)"
      CUDA_VISIBLE_DEVICES="" $PY checks/check_10_autofocus_canon.py 2>&1 | grep -v -i warn | tee -a "$LOG" ;;
    data)
      if find experiments/mstar/data -name "*.mat" 2>/dev/null | head -1 | grep -q .; then
        echo "data: already downloaded" | tee -a "$LOG"
      else
        say "data: download MSTAR (scream11/mstar-complex-mat)"
        command -v kaggle >/dev/null || { echo "install the Kaggle CLI (uv tool install kaggle) and add your API token"; exit 1; }
        kaggle datasets download scream11/mstar-complex-mat -p experiments/mstar/data --unzip 2>&1 | tail -2 | tee -a "$LOG"
      fi ;;
    prepare)
      say "prepare: data cache"
      $PY "$MS" prepare 2>&1 | tee -a "$LOG" ;;
    probe)
      say "probe: saved models under motion phase errors"
      $PY "$MS" afeval 2>&1 | grep -v -i warn | tee -a "$LOG" ;;
    train)
      say "train: grid af, shard ${SHARD:-0/1}"
      $PY "$MS" grid --grid af --shard "${SHARD:-0/1}" --steps 3000 2>&1 | grep -v -i warn | tee -a "$LOG" ;;
    eval)
      say "eval: all models under motion phase errors"
      $PY "$MS" afeval 2>&1 | grep -v -i warn | tee -a "$LOG"
      echo -e "\nTables: $MSTAR_OUT/AF_RESULTS.md" | tee -a "$LOG" ;;
    *)
      echo "unknown step: $step (setup check data prepare probe train eval)"; exit 2 ;;
  esac
done
