#!/usr/bin/env bash
# =============================================================================
# run_af_lin.sh — SAR autofocus experiment on MSTAR, linear-domain pipeline
# =============================================================================
#
# WHY: the first autofocus run (run_af.sh, AF_RESULTS.md) applied the motion phase error, the blur
#   augmentation, PGA and the canonicaliser AFTER the amplitude compression log(1+|z|/s). Physically the
#   phase error acts on the linear complex image. Here the data stay linear (z/s) and the compression is
#   applied inside the network after the autofocus front-end (mstar.py --domain linear; see DOMAIN there).
#   Models without an autofocus component are the same function in both pipelines (checks/check_11), so
#   their saved weights are re-used.
#
# BLUR (env BLUR, default "full"; see BLUR in mstar.py):
#   full  the phase error is applied to the full 128 x 128 chip and the centre 96 x 96 is cropped after,
#         so blur leaks across the window edge as for a real scene. Outputs *_linf. Trains only the 12
#         +defaug models; +pga / +afcanon reuse the weights in weights/ckpt_lin.
#   crop  earlier variant (2026-11-29): error on the 96 x 96 crop, circular over the network's window, so
#         +afcanon is flat by construction. Outputs *_lin (36 af models trained).
#
# USAGE (repo root; Linux / WSL)
#   bash experiments/run_af_lin.sh                  # check, probe, train, eval  (BLUR=full)
#   bash experiments/run_af_lin.sh train eval       # only some steps
#   BLUR=crop bash experiments/run_af_lin.sh eval   # the earlier variant
#   SHARD=0/2 bash experiments/run_af_lin.sh train  # half the grid (other machine: SHARD=1/2)
#
# STEPS                                                          time (RTX 5060 laptop)
#   check  check_11: pipeline equivalence on the full test set, canonicaliser exactness,
#          blur on crop vs full chip -> experiments/logs/check_11.log       ~5-10 min
#   probe  afeval of every valid saved checkpoint (72 non-autofocus + the reused af weights)   ~45-60 min
#   train  BLUR=full: 12 +defaug models; BLUR=crop: 36 af models (3000 steps each, resumable)
#                                                                  ~1 h (full) / ~5-7 h (crop)
#   eval   afeval again with the new models -> AF_RESULTS_linf.md (or _lin)  ~10-20 min
# Needs the data cache (run_af.sh data prepare) and the LFS weights (git lfs pull).
# RESTARTABLE: re-run the same command after any stop.
#
# OUTPUT: experiments/mstar/results/{AF_RESULTS_linf.md, results_af_linf.jsonl, results_linf.jsonl}
#         (BLUR=crop: *_lin), experiments/logs/run_af_lin.log, experiments/logs/check_11.log
# =============================================================================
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
