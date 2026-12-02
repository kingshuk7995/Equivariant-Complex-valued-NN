#!/usr/bin/env bash
# run_af_lin.sh -- SAR autofocus experiment on MSTAR, linear-domain pipeline
#
# BLUR=full (default): applies phase error to full 128x128 chip and crops 96x96 after (*_linf).
# BLUR=crop: applies phase error to 96x96 crop (*_lin).
# Usage:
#   bash experiments/run_af_lin.sh
#   bash experiments/run_af_lin.sh train eval
#   SHARD=0/2 bash experiments/run_af_lin.sh train
set -o pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export MSTAR_OUT=experiments/mstar/results PYTHONIOENCODING=utf-8
BLUR=${BLUR:-full}
LOG=experiments/logs/run_af_lin.log
mkdir -p experiments/logs
MS="uv run python -u experiments/mstar/mstar.py --domain linear --blur $BLUR"
say() { echo -e "\n=== $1 ($(date '+%F %T')) ===" | tee -a "$LOG"; }
run() { "$@" 2>&1 | grep --line-buffered -vi warn | tee -a "$LOG"; local rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || { echo "FAILED ($rc): $*" | tee -a "$LOG"; exit "$rc"; }; }

[ -f "$MSTAR_OUT/mstar_cache.npz" ] || { echo "no data cache: run  bash experiments/run_af.sh data prepare"; exit 1; }
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(check probe train eval)
for step in "${STEPS[@]}"; do
  case "$step" in
    check) say "check_11: linear-domain pipeline"
           uv run python -u checks/check_11_linear_domain.py 2>&1 | grep --line-buffered -vi warn | tee experiments/logs/check_11.log | tee -a "$LOG"
           [ "${PIPESTATUS[0]}" = 0 ] || { echo "FAILED: check_11" | tee -a "$LOG"; exit 1; } ;;
    probe) say "probe: saved models, linear domain, blur on the $BLUR chip"; run $MS afeval ;;
    train) say "train: grid af (linear domain, blur on the $BLUR chip), shard ${SHARD:-0/1}"; run $MS grid --grid af --shard "${SHARD:-0/1}" --steps 3000 ;;
    eval)  say "eval: all models, linear domain, blur on the $BLUR chip"; run $MS afeval
           echo "Tables: $MSTAR_OUT/AF_RESULTS_$([ "$BLUR" = full ] && echo linf || echo lin).md" | tee -a "$LOG" ;;
    *) echo "unknown step: $step (check probe train eval)"; exit 2 ;;
  esac
done
