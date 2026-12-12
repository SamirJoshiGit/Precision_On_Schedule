#!/bin/bash
# Run:  PLAT=${!AWS_PLATFORM} nohup bash scripts/synth_all.sh > build_all.log 2>&1 &
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${PLAT:?set PLAT first}"
EXTRA_FLAGS=""   # paste any extra v++ flags from `make -n` here
mkdir -p "$ROOT/reports"
for v in baseline_8x8 standalone_8x4 modeswitch shared; do
  if [ "$v" = shared ]; then SRC="$ROOT/src"; else SRC="$ROOT/variants/$v"; fi
  mkdir -p "$ROOT/build/$v"; cd "$ROOT/build/$v" || exit 1
  echo "=== $v: $(date)"
  ( time v++ -c -t hw_emu --platform "$PLAT" -k matmul $EXTRA_FLAGS --save-temps -o "$v.xo" "$SRC/matmul.cpp" ) > hls.log 2>&1
  f=$(find . -name matmul_csynth.rpt | head -1)
  if [ -n "$f" ]; then cp "$f" "$ROOT/reports/${v}_csynth.rpt"; echo "report saved"; else echo "NO REPORT for $v, see build/$v/hls.log"; fi
done
echo "done: $(date)"
