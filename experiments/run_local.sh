#!/usr/bin/env bash
# run_local.sh -- items 2-6 (synthetic data, local GPU only)
#
# Runs:
#   item 2  Selector x head, full 2x2 (zero-lag Hermitian), 5 seeds x 3000 steps. (20 runs)
#   item 3  Normalised coherency projection gamma = <ab*>/sqrt(<|a|^2><|b|^2>),
#           plus heavier-tailed texture test (Gamma(1)).                         (20 runs)
#   item 4  Phase-shortcut test with the improper (non-circular) class removed.  (12 runs)
#   item 5  Soft Doppler frame vs hard canonicalization (checks/check_09).       (1 script)
#   item 6  float32 vs float64 Ph.S for every G-model trained in items 2-3.      (~40 evals)
#   Writes experiments/results/LOCAL_RESULTS.md.
#
# Usage:
#   bash experiments/run_local.sh            # items 2-6, then summary
#   bash experiments/run_local.sh 4 5        # selected items only
#   bash experiments/run_local.sh --dry-run  # print commands without running
#
# Restartable: finished runs in item<N>.jsonl are skipped; interrupted training
# resumes from experiments/results/ckpt/<run>/last.pt.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p experiments/logs experiments/results

DRY=""
ITEMS=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY="--dry-run" ;;
    2|3|4|5|6) ITEMS+=("$a") ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $a (expected 2-6 or --dry-run)"; exit 2 ;;
  esac
done
[ ${#ITEMS[@]} -eq 0 ] && ITEMS=(2 3 4 5 6)

uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'" || exit 1

for it in "${ITEMS[@]}"; do
  log="experiments/logs/item${it}.log"
  echo "=== item ${it} ($(date '+%F %T')) -- log: ${log}"
  case "$it" in
    2|3|4) uv run python -u experiments/local/grid.py "$it" $DRY 2>&1 | tee -a "$log" ;;
    5)     [ -n "$DRY" ] && { echo "  (dry run) checks/check_09_soft_frame.py"; continue; }
           (cd checks && uv run python -u check_09_soft_frame.py) 2>&1 | tee checks/results_09.txt | tee -a "$log" ;;
    6)     [ -n "$DRY" ] && { echo "  (dry run) experiments/local/eval_f64.py"; continue; }
           uv run python -u experiments/local/eval_f64.py 2>&1 | tee -a "$log" ;;
  esac
done

[ -z "$DRY" ] && uv run python experiments/local/summarize.py
echo "=== done ($(date '+%F %T'))"
