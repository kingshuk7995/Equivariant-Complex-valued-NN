#!/usr/bin/env bash
# =============================================================================
# run_local.sh — items 2–6 of the follow-up plan (synthetic data, local GPU only)
# =============================================================================
#
# WHAT IT RUNS
#   item 2  Selector × head, full 2×2 (zero-lag Hermitian), 5 seeds × 3000 steps.
#           Tests the pilot's hypothesis "the head matters more than the selector"
#           with the missing cells, more seeds and longer training.       20 runs
#   item 3  Normalised coherency projection gamma = <ab*>/sqrt(<|a|²><|b|²>)
#           (bounded, phase- and texture-invariant): Norm selector + coherency
#           head, and coherency in both; with/without log-power features.
#           Also tests on a heavier-tailed texture (Gamma(1)).          20 runs
#   item 4  Phase-shortcut test with the improper (non-circular) class removed:
#           zero-phase training, random-phase test, 5 circular classes.   12 runs
#   item 5  Soft Doppler frame vs hard canonicalization (numpy check 09).  1 script
#   item 6  float32 vs float64 Ph.S for every G-model trained in items 2–3
#           (needs items 2/3 first; evaluates whatever exists).          ~40 evals
#   Finally writes experiments/results/LOCAL_RESULTS.md (tables for all items).
#
# USAGE (from anywhere)
#   bash experiments/run_local.sh            # all items: 2 3 4 5 6, then summary
#   bash experiments/run_local.sh 4 5        # only some items (summary is always written)
#   bash experiments/run_local.sh --dry-run  # print the training commands, run nothing
#
# RESTARTABLE
#   Safe to kill (Ctrl-C, reboot) and rerun with the same command:
#   * finished configs are skipped (they are in experiments/results/item<N>.jsonl);
#   * an interrupted training run resumes from its last checkpoint
#     (experiments/results/ckpt/<run>/last.pt, saved every 250 steps);
#   * item 6 skips models already in item6.jsonl; item 5 is a 1-minute rerun.
#   To redo an item from scratch, delete its item<N>.jsonl and ckpt/ dirs.
#
# TIME (RTX 5060 laptop GPU, one run at a time; measured pilot speed ~2.3 min/1000 steps)
#   item 2 ≈ 2.5 h · item 3 ≈ 2.5 h · item 4 ≈ 35 min · item 5 ≈ 1 min · item 6 ≈ 10 min
#   all ≈ 5.5–6 h. Runs are sequential on purpose: parallel runs were ~5× slower each.
#
# OUTPUT
#   experiments/results/item{2,3,4,6}.jsonl   one JSON line per run (all metrics)
#   experiments/results/ckpt/<run>/           last.pt (resume), final.pt (weights)
#   experiments/results/LOCAL_RESULTS.md      tables
#   experiments/logs/item<N>.log              full stdout/stderr per item
#   checks/results_09.txt                     item 5 output
#
# REQUIREMENTS
#   The project's uv environment (pyproject.toml); a CUDA GPU. Nothing is downloaded.
# =============================================================================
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
    -h|--help) sed -n '2,50p' "$0"; exit 0 ;;
    *) echo "unknown argument: $a (expected 2-6 or --dry-run)"; exit 2 ;;
  esac
done
[ ${#ITEMS[@]} -eq 0 ] && ITEMS=(2 3 4 5 6)

uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'" || exit 1

for it in "${ITEMS[@]}"; do
  log="experiments/logs/item${it}.log"
  echo "=== item ${it} ($(date '+%F %T')) — log: ${log}"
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
