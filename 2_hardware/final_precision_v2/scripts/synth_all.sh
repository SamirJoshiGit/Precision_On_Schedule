#!/bin/bash
# HLS synthesis of every design (CPU only, does not use the FPGA).
# Run:  PLAT=/opt/Xilinx/2025.2/Vitis/platforms/xilinx_aws-vu47p-f2_202420_2.xpfm nohup nice -n 19 bash scripts/synth_all.sh > build_all.log 2>&1 &
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${PLAT:?set PLAT first}"
mkdir -p "$ROOT/reports"
for v in baseline_8x8 wide_8x8 standalone_8x4 modeswitch shared shared_mode0 shared_mode1; do
  EXTRA=""
  case "$v" in
    shared)        SRC="$ROOT/src" ;;
    shared_mode0)  SRC="$ROOT/src"; EXTRA="-D MODE_ARG=0" ;;
    shared_mode1)  SRC="$ROOT/src"; EXTRA="-D MODE_ARG=1" ;;
    *)             SRC="$ROOT/variants/$v" ;;
  esac
  mkdir -p "$ROOT/build/$v"; cd "$ROOT/build/$v" || exit 1
  echo "=== $v: $(date)"
  ( time v++ -c -t hw_emu --platform "$PLAT" -k matmul $EXTRA -I"$SRC" --save-temps -o "$v.xo" "$SRC/matmul.cpp" ) > hls.log 2>&1
  f=$(find . -name matmul_csynth.rpt | head -1)
  if [ -n "$f" ]; then
    cp "$f" "$ROOT/reports/${v}_csynth.rpt"
    mkdir -p "$ROOT/reports/$v"; cp "$(dirname "$f")"/*_csynth.rpt "$ROOT/reports/$v/"
    echo "report saved"
  else echo "NO REPORT for $v, see build/$v/hls.log"; fi
done
echo "done: $(date)"
