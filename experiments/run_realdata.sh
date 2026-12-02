#!/usr/bin/env bash
# run_realdata.sh -- E0 on real PolSAR data (ALOS-2 / PolSF)
#
# Steps (each can be run individually):
#   fetch     Download ALOS-2 SF archive + PolSF labels and clone QuentinGABOT/Equivariant_CVNN (@7033a4b).
#   diag      Data-only diagnostics (circularity kappa_hat vs surrogate null, N_eff, coherence rho, Doppler).
#   e0alos    E0 on the released ALOS-2 autoencoder checkpoints.
#   train     Train the authors' PolSF UNet for "mod" (Norm) and "poly" (PolyDec).
#   e0polsf   E0 on those trained UNets (per-class Ph.S, selector flips, kappa_hat excess correlation).
#   summary   Write experiments/realdata/results/REALDATA_RESULTS.md.
#
# Usage:
#   bash experiments/run_realdata.sh
#   bash experiments/run_realdata.sh fetch diag
#   EPOCHS=50 PROJS="mod" bash experiments/run_realdata.sh train e0polsf summary
#
# Env: EPOCHS=100, PROJS="mod poly", BS=64, POLSAR_DATA=experiments/realdata/data, TRUST_CHECKPOINTS=0/1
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
  echo "=== $st ($(date '+%F %T')) -- log: $log"
  case "$st" in
    fetch)   step_fetch 2>&1 | tee -a "$log" ;;
    diag)    py diagnostics.py 2>&1 | tee -a "$log" ;;
    e0alos)  py e0_alos_checkpoints.py 2>&1 | tee -a "$log" ;;
    train)   for p in $PROJS; do py train_polsf.py --proj "$p" --epochs "$EPOCHS" --bs "$BS" 2>&1 | tee -a "$log"; done ;;
    e0polsf) py e0_polsf.py 2>&1 | tee -a "$log" ;;
    summary) py summarize.py 2>&1 | tee -a "$log" ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown step: $st (fetch diag e0alos train e0polsf summary)"; exit 2 ;;
  esac
  rc=${PIPESTATUS[0]}
  [ "$rc" -ne 0 ] && { echo "=== step $st failed (exit $rc); fix and rerun -- finished work is kept"; exit "$rc"; }
done
echo "=== done ($(date '+%F %T'))"
