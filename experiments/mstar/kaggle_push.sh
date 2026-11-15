#!/usr/bin/env bash
# =============================================================================
# kaggle_push.sh — run shards of the MSTAR grid as private Kaggle GPU kernels
# =============================================================================
#
# The GitHub repo is private, so the code travels as a PRIVATE Kaggle dataset
# (<user>/ecvnn-code: train/models.py + experiments/mstar/mstar.py, flat). Each shard is a
# private script kernel <user>/ecvnn-mstar-shard<i> on a T4 GPU, internet off, with the inputs
# scream11/mstar-complex-mat and <user>/ecvnn-code. Uses the default Kaggle credentials
# (~/.kaggle/access_token, i.e. your own account).
#
# USAGE
#   bash experiments/mstar/kaggle_push.sh push   [shards]   # default shards "0 1" (of 3); shard 2 runs locally
#   bash experiments/mstar/kaggle_push.sh status [shards]
#   bash experiments/mstar/kaggle_push.sh fetch  [shards]   # download outputs, merge into results/, summarize
#   RESUME=1 bash experiments/mstar/kaggle_push.sh push 0  # new version that starts from the previous
#                                                          # version's output (finished runs skipped)
#   Local shard:  MSTAR_OUT=experiments/mstar/results uv run python experiments/mstar/mstar.py grid --shard 2/3
#
#   Follow-up grid A/B (fusion + Doppler, 36 runs in 4 shards; Kaggle allows 2 GPU sessions at once):
#   GRID=ab NSHARDS=4 bash experiments/mstar/kaggle_push.sh push 0 1     # later: push 2 3
#   GRID=ab NSHARDS=4 bash experiments/mstar/kaggle_push.sh status|fetch 0 1 2 3
#   Kernels for grid "ab" are named <user>/ecvnn-mstar-ab-shard<i> (the base grid keeps its names).
#
# COST: each shard is 12 runs × ~10–20 min ≈ 2.5–4 GPU-hours of the weekly Kaggle quota
#   (check with `kaggle quota`). Kernels stop starting new runs after 10.5 h (session limit 12 h).
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
CMD="${1:-status}"; shift || true
SHARDS="${*:-0 1}"
NSHARDS="${NSHARDS:-3}"
GRID="${GRID:-base}"
KPRE="ecvnn-mstar-shard"; [ "$GRID" = "base" ] || KPRE="ecvnn-mstar-$GRID-shard"
KUSER="$(kaggle config view 2>/dev/null | awk '/- username:/ {print $3}')"
[ -n "$KUSER" ] || { echo "kaggle CLI not authenticated"; exit 1; }
B="experiments/mstar/kaggle_build"
mkdir -p "$B"

push_code() {
  local d="$B/code"
  rm -rf "$d"; mkdir -p "$d"
  cp train/models.py experiments/mstar/mstar.py "$d/"
  cat > "$d/dataset-metadata.json" <<EOF
{"title": "ecvnn-code", "id": "$KUSER/ecvnn-code", "licenses": [{"name": "CC0-1.0"}]}
EOF
  if kaggle datasets status "$KUSER/ecvnn-code" >/dev/null 2>&1; then
    kaggle datasets version -p "$d" -m "code update $(date '+%F %T')"
  else
    kaggle datasets create -p "$d"            # private by default
  fi
  for _ in $(seq 1 30); do
    s="$(kaggle datasets status "$KUSER/ecvnn-code" 2>/dev/null || true)"
    [[ "$s" == *ready* ]] && { echo "  code dataset ready"; return 0; }
    sleep 10
  done
  echo "  code dataset not ready after 5 min; check: kaggle datasets status $KUSER/ecvnn-code"; return 1
}

push_kernel() {
  local i="$1" d="$B/k$i" src="[]"
  rm -rf "$d"; mkdir -p "$d"
  sed -e "s/^SHARD, NSHARDS, STEPS, MAX_HOURS = .*/SHARD, NSHARDS, STEPS, MAX_HOURS = $i, $NSHARDS, 3000, 10.5/" \
      -e "s/^GRID = .*/GRID = \"$GRID\"/" \
      experiments/mstar/kaggle_runner.py > "$d/runner.py"
  [ "${RESUME:-0}" = "1" ] && src="[\"$KUSER/$KPRE$i\"]"
  cat > "$d/kernel-metadata.json" <<EOF
{"id": "$KUSER/$KPRE$i", "title": "$KPRE$i", "code_file": "runner.py",
 "language": "python", "kernel_type": "script", "is_private": true,
 "enable_gpu": true, "enable_tpu": false, "enable_internet": false, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["scream11/mstar-complex-mat", "$KUSER/ecvnn-code"],
 "kernel_sources": $src, "competition_sources": []}
EOF
  kaggle kernels push -p "$d"
}

case "$CMD" in
  push)   push_code; for i in $SHARDS; do push_kernel "$i"; done ;;
  status) for i in $SHARDS; do printf "shard %s: " "$i"; kaggle kernels status "$KUSER/$KPRE$i" 2>&1 | tail -1; done ;;
  fetch)
    for i in $SHARDS; do
      o="experiments/mstar/kaggle_out/${GRID}_shard$i"; [ "$GRID" = "base" ] && o="experiments/mstar/kaggle_out/shard$i"; mkdir -p "$o"
      kaggle kernels output "$KUSER/$KPRE$i" -p "$o" -o 2>&1 | tail -2
    done
    uv run python - <<'EOF'
import glob, json, os
out = "experiments/mstar/results/results.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True)
key = lambda r: (r["model"], r["frac"], r["seed"], r["steps"])
rows = {key(r): r for p in [out] if os.path.exists(p) for r in map(json.loads, open(p))}
n0 = len(rows)
for p in glob.glob("experiments/mstar/kaggle_out/*/**/results.jsonl", recursive=True):
    for r in map(json.loads, open(p)):
        rows.setdefault(key(r), r)
open(out, "w").write("".join(json.dumps(r) + "\n" for r in rows.values()))
print(f"merged: {n0} -> {len(rows)} runs in {out}")
EOF
    MSTAR_OUT=experiments/mstar/results uv run python experiments/mstar/mstar.py summarize >/dev/null
    echo "  tables: experiments/mstar/results/MSTAR_RESULTS.md" ;;
  *) echo "usage: $0 push|status|fetch [shards]"; exit 2 ;;
esac
