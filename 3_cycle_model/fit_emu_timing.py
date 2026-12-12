"""Fit the kernel's cycle costs from hardware-emulation timings (2_hardware/final_precision_v2/timing/emu_timing.csv).

Each row is one kernel call; duration is the emulator's simulated device time. Model:
    cycles = tiles * (passes * c_mode + s) + t0
with c_0, c_1 = cycles per load-and-compute pass in 8-bit / packed 4-bit mode, s = store and per-tile overhead
(shared by both modes), t0 = fixed per-call overhead. The emulator reports time in steps of roughly 2,900 cycles,
so only calls longer than MIN_CYCLES are used for the fit.
"""
import csv, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CLOCK_HZ = 75e6            # kernel clock in the emulation build (matmul.link.xclbin.info)
MIN_CYCLES = 50_000
K_PER_PASS = {0: 4, 1: 8}
rows = list(csv.DictReader(open(os.path.join(HERE, "..", "2_hardware", "final_precision_v2", "timing", "emu_timing.csv"))))
X, y, used = [], [], []
for r in rows:
    R, K, C, mode = int(r["rows"]), int(r["K"]), int(r["cols"]), int(r["mode"])
    cyc = float(r["duration_ms"]) * 1e-3 * CLOCK_HZ
    if cyc < MIN_CYCLES: continue
    tiles = R * C // 16; passes = K // K_PER_PASS[mode]
    X.append([tiles * passes * (mode == 0), tiles * passes * (mode == 1), tiles, 1]); y.append(cyc); used.append((R, K, C, mode))
X, y = np.array(X, float), np.array(y)
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = (X @ coef - y) / y
c0, c1, s, t0 = coef
print(f"calls used: {len(y)} of {len(rows)}")
print(f"cycles per pass: 8-bit mode {c0:.1f} (HLS 102), packed 4-bit mode {c1:.1f} (HLS 118)")
print(f"per-tile overhead {s:.0f} (HLS store 87), per-call overhead {t0:.0f}")
print(f"cycles per k: {c0/4:.2f} vs {c1/8:.2f}  ->  ratio {c0/4/(c1/8):.3f} (HLS {102/4/(118/8):.3f})")
print(f"largest fit error {100*np.abs(resid).max():.2f}%")
for u, yy, rr in zip(used, y, resid): print(f"  {u[0]:3d}x{u[1]:5d}x{u[2]:3d} mode {u[3]}  measured {yy:9.0f}  fit error {100*rr:+.2f}%")
json.dump({"clock_hz": CLOCK_HZ, "cycles_per_pass_8bit": c0, "cycles_per_pass_4bit_packed": c1, "cycles_per_tile_overhead": s,
           "cycles_per_call_overhead": t0, "max_fit_error": float(np.abs(resid).max()), "calls_used": len(y)},
          open(os.path.join(HERE, "emu_timing_fit.json"), "w"), indent=1)
