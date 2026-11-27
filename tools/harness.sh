#!/bin/bash
# Run the synthetic harness on the convert_one example: tools/harness.sh [key=value ...]
# Build first: cargo build --release --examples
set -u
# The synthetic scans come from tools/verify/synth_negative.py (our own film model, no photographs).
# Python needs numpy, tifffile, Pillow and scipy: PYTHON=path/to/python picks the interpreter.
cd "$(dirname "$0")/.."
V=${NEGCRAFT_VERIFY:-$PWD/tools/verify}
PY=${PYTHON:-python3}
if ! "$PY" -c 'import numpy, tifffile, PIL, scipy' 2>/dev/null; then
  echo "skipped: $PY lacks numpy, tifffile, Pillow or scipy (set PYTHON=...)"; exit 0
fi
[ -f "$V/synth/c41_normal.tif" ] || "$PY" "$V/synth_negative.py" "$V/synth" >/dev/null || exit 1
OUT=${HARNESS_OUT:-look/harness}
mkdir -p "$OUT"
bad=0
for n in c41_normal c41_under1 c41_over2 c41_coolback bw_normal bw_over1 e6_normal; do
  extra=()
  [[ $n == e6* ]] && extra=(film_type=positive)
  ./target/release/examples/convert_one "$V/synth/$n.tif" "$OUT/$n.tif" ${extra[@]+"${extra[@]}"} "$@" 2>>"$OUT/log.txt" || { echo "$n CONVERT FAILED"; bad=1; continue; }
  "$PY" "$V/score.py" "$V/synth/$n.json" "$OUT/$n.tif" --json > "$OUT/$n.score.json"
  "$PY" - "$n" "$OUT/$n.score.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[2]))
k = ["gray_c_mean","gray_c_max","gray_order","all_order","hue_err_mean","hue_err_max","chroma_ratio_median","clip_frac"]
print(f"{sys.argv[1]:13s} {'PASS' if m.get('pass') else 'FAIL'} " + " ".join(f"{x}={m[x]:.3f}" for x in k if x in m), m.get("fails"))
sys.exit(0 if m.get("pass") else 1)
PY
  [ $? -eq 0 ] || bad=1
done
# a failed conversion or a failed score fails the run
exit $bad
