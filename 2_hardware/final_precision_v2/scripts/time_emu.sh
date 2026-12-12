#!/bin/bash
# Measure kernel device time in hardware emulation for a grid of sizes and both modes.
# One host process per configuration, in its own session (the emulator signals its process group on exit);
# the emulator's summary.csv gives the simulated kernel duration.
# The project folder sits on a small 9.8 GB volume, so the runs happen in a work folder on the root disk
# (each run leaves ~0.4 GB of simulator files, removed straight after).
# Run from the project root:  setsid nohup nice -n 19 bash scripts/time_emu.sh > timing/time_emu.log 2>&1 &
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$HOME/final_precision_v2_timing}
source "$ROOT/scripts/env.sh"
export XCL_EMULATION_MODE=hw_emu
mkdir -p "$WORK" "$ROOT/timing"
cp "$ROOT"/build_dir.hw_emu.*/matmul_app.xclbin "$ROOT/host" "$ROOT/emconfig.json" "$WORK/" || exit 1
OUT="$ROOT/timing/emu_timing.csv"
[ -f "$OUT" ] || echo "rows,K,cols,mode,pass,duration_ms" > "$OUT"
CFGS=${CFGS:-"4,32,4 4,64,4 4,128,4 4,256,4 4,512,4 8,64,8 8,256,8 16,64,16 8,1152,8 8,2304,8 8,3456,8 16,1152,16 32,64,32 32,256,32"}
for cfg in $CFGS; do
  set -- ${cfg//,/ }
  for mode in 0 1; do
    grep -q "^$1,$2,$3,$mode,PASS,0" "$OUT" && continue      # already measured
    free_gb=$(df --output=avail -BG "$WORK" | tail -1 | tr -dc 0-9)
    if [ "$free_gb" -lt 15 ]; then echo "stopping: only ${free_gb} GB free on the work disk"; exit 1; fi
    d="$WORK/run"; rm -rf "$d"; mkdir -p "$d"; cd "$d" || exit 1
    cp "$WORK/emconfig.json" .
    printf "[Debug]\nopencl_trace=true\n" > xrt.ini
    MATMUL_MODE=$mode setsid -w "$WORK/host" "$WORK/matmul_app.xclbin" --one $1 $2 $3 > run.log 2>&1
    res=$(grep -E "^one " run.log | awk '{print $NF}')
    dur=$(grep -A2 "^Top Kernel Execution" summary.csv | tail -1 | cut -d, -f7)
    echo "$1,$2,$3,$mode,$res,$dur" | tee -a "$OUT"
    cd "$WORK"; rm -rf "$d" "$WORK/.run"
  done
done
rm -rf "$WORK"
echo "done: $(date)"
