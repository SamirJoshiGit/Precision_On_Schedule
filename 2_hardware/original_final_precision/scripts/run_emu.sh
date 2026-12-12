#!/bin/bash
cd "$(dirname "$0")/.."
XCLBIN=$(find . -name "*.xclbin" | head -1)
echo "xclbin: $XCLBIN"
for m in 1 0; do
  echo "=== mode $m: $(date)"
  XCL_EMULATION_MODE=hw_emu ./host "$XCLBIN" $m > run_mode$m.log 2>&1
  tail -5 run_mode$m.log
done
echo "done: $(date)"
