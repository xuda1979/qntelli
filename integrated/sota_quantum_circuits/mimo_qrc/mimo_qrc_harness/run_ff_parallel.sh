#!/usr/bin/env bash
# Run a set of fast-fading methods across the 7-SNR grid, one process per
# (method, SNR). Collects per-SNR JSON rows into a merged report.
# Usage: bash run_ff_parallel.sh OUT_JSON METHOD [METHOD ...]
# Env: SPLIT (default development), FRAMES (default 10), DOPPLER (default 300)
set -u
OUT="$1"; shift
SPLIT="${SPLIT:-development}"
FRAMES="${FRAMES:-10}"
DOPPLER="${DOPPLER:-300}"
DIR="$(cd "$(dirname "$0")" && pwd)"
WORK="${OUT%.json}_rows"
mkdir -p "$WORK"
PIDS=()
for M in "$@"; do
  for SNR in 0 5 10 15 20 25 30; do
    python3 "$DIR/run_ff_worker.py" "$M" "$SNR" --split "$SPLIT" \
      --frames "$FRAMES" --doppler "$DOPPLER" \
      --out "$WORK/rows.jsonl" > "$WORK/${M}_${SNR}.log" 2>&1 &
    PIDS+=($!)
  done
done
FAIL=0
for P in "${PIDS[@]}"; do
  wait "$P" || FAIL=1
done
if [ "$FAIL" -ne 0 ]; then
  echo "some workers failed; check $WORK/*.log"
  exit 1
fi
python3 - "$WORK/rows.jsonl" "$OUT" "$@" <<'EOF'
import json, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1])]
methods = sys.argv[3:]
by = defaultdict(dict)
for r in rows:
    by[r["method"]][r["ebn0_db"]] = r
report = []
for m in methods:
    rs = by[m]
    per = [rs[s] for s in sorted(rs)]
    wins = sum(r["strict_win"] for r in per)
    report.append({
        "method": m, "split": per[0]["split"], "frames": per[0]["frames"],
        "doppler_hz": per[0]["doppler_hz"],
        "mean_candidate_ber": sum(r["candidate_ber"] for r in per) / 7,
        "mean_lmmse_ber": sum(r["lmmse_ber"] for r in per) / 7,
        "points_beaten": wins, "target_met": wins == 7,
        "per_snr": per,
    })
open(sys.argv[2], "w").write(json.dumps(report, indent=2) + "\n")
print("wrote", sys.argv[2])
for r in report:
    print(f"[{r['method']}] beaten={r['points_beaten']}/7 "
          f"mean_ber={r['mean_candidate_ber']:.5f} "
          f"(lmmse {r['mean_lmmse_ber']:.5f})")
EOF
