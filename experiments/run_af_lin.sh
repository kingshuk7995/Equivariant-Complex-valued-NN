#!/usr/bin/env bash
# =============================================================================
# run_af_lin.sh — corrected SAR autofocus experiment on MSTAR (linear-domain pipeline)
# =============================================================================
#
# WHY: the first autofocus run (run_af.sh, AF_RESULTS.md) applied the motion phase error, the blur
#   augmentation, PGA and the canonicaliser AFTER the amplitude compression log(1+|z|/s). Physically the
#   phase error acts on the linear complex image. Here the data stay linear (z/s) and the compression is
#   applied inside the network after the autofocus front-end (mstar.py --domain linear; see DOMAIN there).
#   Models without an autofocus component are the same function in both pipelines (checks/check_11), so
#   their saved weights are re-used; the 36 "af" models (+defaug, +pga, +afcanon) are retrained.
#
# USAGE (repo root; Linux / WSL)
#   bash experiments/run_af_lin.sh                  # check, probe, train, eval
#   bash experiments/run_af_lin.sh train eval       # only some steps
#   SHARD=0/2 bash experiments/run_af_lin.sh train  # half the grid (other machine: SHARD=1/2)
#
# STEPS                                                          time (RTX 5060 laptop)
#   check  check_11: pipeline equivalence + canonicaliser exactness    ~2 min
#   probe  afeval of the 51 saved non-autofocus checkpoints            ~30-60 min
#   train  36 af models (6 models x 2 fractions x 3 seeds), 3000 steps  ~5-7 h (resumable)
#   eval   afeval again with the new models -> AF_RESULTS_lin.md        ~20-40 min
# Needs the data cache (run_af.sh data prepare) and the LFS weights (git lfs pull).
# RESTARTABLE: re-run the same command after any stop.
#
# OUTPUT: experiments/mstar/results/{AF_RESULTS_lin.md, results_af_lin.jsonl, results_lin.jsonl},
#         experiments/logs/run_af_lin.log
# =============================================================================
set -o pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export MSTAR_OUT=experiments/mstar/results PYTHONIOENCODING=utf-8
LOG=experiments/logs/run_af_lin.log
mkdir -p experiments/logs
MS="uv run python -u experiments/mstar/mstar.py --domain linear"
say() { echo -e "\n=== $1 ($(date '+%F %T')) ===" | tee -a "$LOG"; }
run() { "$@" 2>&1 | grep --line-buffered -vi warn | tee -a "$LOG"; local rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || { echo "FAILED ($rc): $*" | tee -a "$LOG"; exit "$rc"; }; }

[ -f "$MSTAR_OUT/mstar_cache.npz" ] || { echo "no data cache: run  bash experiments/run_af.sh data prepare"; exit 1; }
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(check probe train eval)
for step in "${STEPS[@]}"; do
  case "$step" in
    check) say "check_11: linear-domain pipeline"; run uv run python -u checks/check_11_linear_domain.py ;;
    probe) say "probe: saved non-autofocus models, linear-domain phase errors"; run $MS afeval ;;
    train) say "train: grid af (linear domain), shard ${SHARD:-0/1}"; run $MS grid --grid af --shard "${SHARD:-0/1}" --steps 3000 ;;
    eval)  say "eval: all models, linear domain"; run $MS afeval; echo "Tables: $MSTAR_OUT/AF_RESULTS_lin.md" | tee -a "$LOG" ;;
    *) echo "unknown step: $step (check probe train eval)"; exit 2 ;;
  esac
done
