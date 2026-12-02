#!/usr/bin/env bash
# run_af.sh -- SAR autofocus application on MSTAR (grid "af")
#
# Steps: setup, check, data, prepare, probe, train, eval
# Usage:
#   bash experiments/run_af.sh
#   bash experiments/run_af.sh probe
#   SHARD=0/2 bash experiments/run_af.sh train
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
