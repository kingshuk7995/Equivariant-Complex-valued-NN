#!/usr/bin/env bash
# =============================================================================
# run_realdata.sh — item 1 of the follow-up plan: E0 on REAL PolSAR data
# =============================================================================
#
# WHAT IT DOES (steps, in order; each can be run alone)
#   fetch     Download the ALOS-2 San Francisco quad-pol SLC archive (IETR, a few GB) and the
#             PolSF label image (GitHub), unzip, and clone the authors' code
#             (QuentinGABOT/Equivariant_CVNN, pinned at commit 7033a4b; sparse checkout of
#             src/, configs/ and the released ALOS-2 checkpoints only, ~0.5 GB).
#   diag      Data-only diagnostics, NO model: circularity κ̂ per class against a surrogate
#             null (raw and Doppler-demodulated), N_eff, coherence ratio ρ, per-tile Doppler
#             estimate, mean spectrum. Decides whether the Doppler workstream is worth doing
#             and whether real classes are non-circular at all.               ~10–20 min
#   e0alos    E0 on the authors' RELEASED ALOS-2 autoencoder checkpoints (no training):
#             phase-equivariance error, selection flips, shift sanity, correlation with κ̂.
#                                                                             ~5–10 min
#   train     Train the authors' PolSF UNet (their model code + config, our loop) for the
#             released projections "mod" (= Norm) and "poly" (= PolyDec), 100 epochs each
#             (paper: 500; a diagnostic model, not a reproduction).   ~2–5 h of GPU per model
#   e0polsf   E0 on those trained UNets: per-class Ph.S, selector flips vs head-only
#             sensitivity, Cr.S, Spearman correlation with the class/tile κ̂ excess. ~5 min
#   summary   Write experiments/realdata/results/REALDATA_RESULTS.md.
#
# USAGE (from anywhere)
#   bash experiments/run_realdata.sh                 # everything: fetch diag e0alos train e0polsf summary
#   bash experiments/run_realdata.sh fetch diag      # only the cheap part (answers the Doppler question)
#   EPOCHS=50 PROJS="mod" bash experiments/run_realdata.sh train e0polsf summary
#
# ENVIRONMENT VARIABLES
#   EPOCHS=100           PolSF training epochs per model
#   PROJS="mod poly"     which released projections to train (mod | poly | mlp)
#   BS=64                PolSF batch size (lower it if the 8 GB GPU runs out of memory)
#   POLSAR_DATA=...      put the ~10 GB of data somewhere else (default experiments/realdata/data)
#   TRUST_CHECKPOINTS=1  allow full unpickling of the released checkpoints if the safe
#                        weights_only load fails. Unpickling can run arbitrary code: only set
#                        this if you trust the files.
#
# RESTARTABLE
#   Rerun the same command after any interruption:
#   * downloads resume (curl -C -) and are verified with `unzip -t`; finished steps leave
#     marker files in experiments/realdata/data/.done_*;
#   * the tile caches, diagnostics and E0 outputs are skipped once written;
#   * PolSF training checkpoints every epoch (results/polsf_<proj>_s0/last.pt) and resumes;
#     asking for more EPOCHS than a finished run had continues it.
#
# SECURITY NOTE
#   Steps e0alos, train and e0polsf import and run the authors' model code from
#   experiments/realdata/ext/Equivariant_CVNN (MIT licence, pinned commit). Read it first if you
#   want to. Their checkpoints are loaded with torch.load(weights_only=True) by default.
#
# OUTPUT (experiments/realdata/results/)
#   diagnostics.md, diagnostics_<polsf|alos_ae>.json, diag_tiles_*.npz, mean_spectrum_*.npy
#   e0_alos.jsonl, polsf_<proj>_s0/ (meta, history, best.pt, last.pt), e0_polsf.jsonl
#   REALDATA_RESULTS.md                       all tables
#   cache/                                    tile caches (~0.8 GB)
#   logs: experiments/logs/realdata_<step>.log
#
# DISK / TIME
#   ~10 GB for data + caches. Whole script ≈ half a day to a day, almost all of it the two
#   PolSF trainings; "fetch diag" alone ≈ 1 h (download speed dependent).
# =============================================================================
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RD="experiments/realdata"
DATA="${POLSAR_DATA:-$RD/data}"
EXTDIR="$RD/ext/Equivariant_CVNN"
EPOCHS="${EPOCHS:-100}"
PROJS="${PROJS:-mod poly}"
BS="${BS:-64}"
COMMIT="7033a4b"
ALOS_URL="https://ietr-lab.univ-rennes1.fr/polsarpro-bio/san-francisco/dataset/SAN_FRANCISCO_ALOS2.zip"
LABEL_URL="https://raw.githubusercontent.com/liuxuvip/PolSF/master/SF-ALOS2/SF-ALOS2-label2d.png"
VOL="VOL-ALOS2044980750-150324-HBQR1.1__A"
mkdir -p "$DATA" "$RD/results" experiments/logs

STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(fetch diag e0alos train e0polsf summary)

py() { (cd "$RD" && POLSAR_DATA="$(cd "$ROOT" && realpath "$DATA")" uv run python -u "$@"); }

step_fetch() {
  # 1) ALOS-2 archive (resumable, verified)
  local zip="$DATA/SAN_FRANCISCO_ALOS2.zip"
  if [ ! -f "$DATA/.done_zip" ] && [ -f "$zip" ] && unzip -tq "$zip" >/dev/null 2>&1; then
    touch "$DATA/.done_zip"            # complete file from an earlier run (curl -C - would 416)
  fi
  if [ ! -f "$DATA/.done_zip" ]; then
    echo "  downloading $ALOS_URL (resumable) ..."
    until curl -fL -C - --retry 20 --retry-delay 30 --connect-timeout 60 -o "$zip" "$ALOS_URL"; do
      echo "  download interrupted; retrying in 60 s (Ctrl-C to stop, rerun later to resume)"; sleep 60
    done
    unzip -tq "$zip" || { echo "  archive is corrupt; delete $zip and rerun"; return 1; }
    touch "$DATA/.done_zip"
  fi
  if [ ! -f "$DATA/.done_unzip" ]; then
    echo "  unzipping ..."
    mkdir -p "$DATA/SAN_FRANCISCO_ALOS2"
    unzip -nq "$zip" -d "$DATA/SAN_FRANCISCO_ALOS2" && touch "$DATA/.done_unzip" || return 1
  fi
  local voldir
  voldir="$(dirname "$(find "$DATA" -name "$VOL" -print -quit)")"
  [ -n "$voldir" ] && [ -f "$voldir/$VOL" ] || { echo "  $VOL not found after unzip"; return 1; }
  # 2) PolSF labels, next to the VOL file (where torchcvnn.PolSFDataset looks)
  if [ ! -f "$voldir/SF-ALOS2-label2d.png" ]; then
    curl -fL --retry 10 -o "$voldir/SF-ALOS2-label2d.png" "$LABEL_URL" || return 1
  fi
  # 3) authors' code + released checkpoints, pinned
  if [ ! -f "$DATA/.done_ext" ]; then
    if [ ! -d "$EXTDIR/.git" ]; then
      git clone --filter=blob:none --no-checkout https://github.com/QuentinGABOT/Equivariant_CVNN "$EXTDIR" || return 1
    fi
    git -C "$EXTDIR" sparse-checkout set --no-cone '/src/' '/configs/' '/LICENSE' \
      '/checkpoints/saved_cvnn_*/config.yml' '/checkpoints/saved_cvnn_*/best_model.pt' || return 1
    git -C "$EXTDIR" checkout -q "$COMMIT" || return 1
    touch "$DATA/.done_ext"
  fi
  echo "  data in $voldir; authors' code at $(git -C "$EXTDIR" rev-parse --short HEAD)"
}

for st in "${STEPS[@]}"; do
  log="experiments/logs/realdata_${st}.log"
  echo "=== $st ($(date '+%F %T')) — log: $log"
  case "$st" in
    fetch)   step_fetch 2>&1 | tee -a "$log" ;;
    diag)    py diagnostics.py 2>&1 | tee -a "$log" ;;
    e0alos)  py e0_alos_checkpoints.py 2>&1 | tee -a "$log" ;;
    train)   for p in $PROJS; do py train_polsf.py --proj "$p" --epochs "$EPOCHS" --bs "$BS" 2>&1 | tee -a "$log"; done ;;
    e0polsf) py e0_polsf.py 2>&1 | tee -a "$log" ;;
    summary) py summarize.py 2>&1 | tee -a "$log" ;;
    -h|--help) sed -n '2,75p' "$0"; exit 0 ;;
    *) echo "unknown step: $st (fetch diag e0alos train e0polsf summary)"; exit 2 ;;
  esac
  rc=${PIPESTATUS[0]}
  [ "$rc" -ne 0 ] && { echo "=== step $st failed (exit $rc); fix and rerun — finished work is kept"; exit "$rc"; }
done
echo "=== done ($(date '+%F %T'))"
