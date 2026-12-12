"""Track C: full-model cycle count per schedule, and the speedup-vs-FID plot.

For every (layer, bucket) the schedule gives 8 or 4 activation bits. That picks the kernel mode,
and the kernel's HLS cycle counts give the cost of the layer for the 5 denoising steps in the bucket:

    tiles  = ceil(M/4) * ceil(N/4)                       4x4 output tiles
    passes = ceil(K/4) in 8-bit mode, ceil(K/8) in packed 4-bit mode
    cycles = 5 steps * tiles * (passes * cycles_per_pass + store)

Cycle costs come from hardware-emulation timings (fit_emu_timing.py); the Vitis HLS synthesis estimates are kept for comparison.
Any bit-width other than 4 (8, or the 6-bit diagnostic) runs in 8-bit mode.

Run:  python3 cycle_model.py     (from final_project/track_c)
"""
import csv, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "1_software", "results")
SHAPES = json.load(open(os.path.join(HERE, "..", "1_software", "layer_tests", "layer_shapes.json")))
MANIFEST = json.load(open(os.path.join(RES, "schedules_manifest.json")))
FID2K = json.load(open(os.path.join(RES, "fid.json")))
FID5K = json.load(open(os.path.join(RES, "fid_final.json")))
STEPS = MANIFEST["steps_per_bucket"]
CLOCK_NS = 9.727

# (k values per load pass, cycles per pass) for each mode, and store cycles per tile.
_fit = json.load(open(os.path.join(HERE, "emu_timing_fit.json")))     # written by fit_emu_timing.py
KERNELS = {
    # shared dual-mode kernel, cycle costs measured in hardware emulation (fit over 13 kernel calls, error <= 1%)
    "measured":  {8: (4, _fit["cycles_per_pass_8bit"]), 4: (8, _fit["cycles_per_pass_4bit_packed"]), "store": _fit["cycles_per_tile_overhead"]},
    # the same kernel with the HLS synthesis estimates
    "as_built":  {8: (4, 102), 4: (8, 118), "store": 87},
    # control: plain 8-bit kernel that also loads 8 k values per pass (variants/wide_8x8), used for every layer
    "wide_8x8":  {8: (8, 123), 4: (8, 123), "store": 87},
    # projection, not synthesized: same kernel with the ~74-cycle AXI read latency and ~71-cycle write latency hidden
    # (load = 16 or 32 byte-reads at II=1, compute = 8, store = 16)
    "projected": {8: (4, 24), 4: (8, 40), "store": 16},
}

def model_cycles(schedule, kernel):
    total = 0
    for layer, bits_per_bucket in schedule.items():
        s = SHAPES[layer]
        tiles = math.ceil(s["M"] / 4) * math.ceil(s["N"] / 4)
        for bits in bits_per_bucket:
            k_per_pass, c_pass = kernel[4 if bits == 4 else 8]
            total += STEPS * tiles * (math.ceil(s["K"] / k_per_pass) * c_pass + kernel["store"])
    return total

rows = []
for name, info in MANIFEST["schedules"].items():
    sched = json.load(open(os.path.join(RES, info["file"])))
    assert set(sched) == set(SHAPES), name
    rows.append({"schedule": name, "family": info.get("family", name), "frac4_mac": info["frac4_mac"],
                 "fid_2k": FID2K.get(name), "fid_5k": FID5K.get(name),
                 **{k: model_cycles(sched, KERNELS[k]) for k in ("measured", "as_built", "projected")}})

all8 = {l: [8] * MANIFEST["num_buckets"] for l in SHAPES}
base = {k: model_cycles(all8, KERNELS[k]) for k in KERNELS}
for r in rows:
    r["speedup_measured"] = base["measured"] / r["measured"]           # emulation-measured costs, vs the same kernel all 8-bit
    r["speedup_as_built"] = base["as_built"] / r["as_built"]           # HLS estimates, vs the same kernel all 8-bit
    r["speedup_vs_wide_control"] = base["wide_8x8"] / r["as_built"]    # vs the plain 8-bit kernel with the same 8-k load pass
    r["speedup_projected"] = base["projected"] / r["projected"]        # projection with load/store latency hidden
    r["ideal_bit_speedup"] = 8 / (8 - 4 * r["frac4_mac"])              # 8 / mean activation bits, MAC-weighted
    r["seconds_per_image_measured"] = r["measured"] / _fit["clock_hz"]     # at the 75 MHz emulation clock
rows.sort(key=lambda r: r["speedup_measured"])

cols = ["schedule", "family", "frac4_mac", "fid_2k", "fid_5k", "measured", "seconds_per_image_measured",
        "speedup_measured", "speedup_as_built", "speedup_vs_wide_control", "speedup_projected", "ideal_bit_speedup"]
with open(os.path.join(HERE, "cycle_model_results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
json.dump({"baseline_cycles_all_8bit": base, "clock_ns": CLOCK_NS, "kernels": {k: {str(a): b for a, b in v.items()} for k, v in KERNELS.items()},
           "schedules": rows}, open(os.path.join(HERE, "cycle_model_results.json"), "w"), indent=1)

print("all-8-bit cycles per image (50 steps):", {k: f"{v:.3e}" for k, v in base.items()})
print(f"{'schedule':30s} {'4b MACs':>7s} {'FID@2k':>7s} {'measured':>8s} {'HLS est':>8s} {'vs wide':>8s} {'project':>8s} {'ideal':>6s}")
for r in rows:
    print(f"{r['schedule']:30s} {r['frac4_mac']:7.3f} {r['fid_2k']:7.2f} {r['speedup_measured']:8.3f} {r['speedup_as_built']:8.3f} "
          f"{r['speedup_vs_wide_control']:8.3f} {r['speedup_projected']:8.3f} {r['ideal_bit_speedup']:6.3f}")

# ---------------------------------------------------------------- plot
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAM = {"per_layer": ("Per layer", "#257de0", "o"), "per_timestep": ("Per timestep", "#f47230", "s"),
       "layer_timestep": ("Layer × timestep", "#00b894", "^")}
by = {r["schedule"]: r for r in rows}
fig, ax = plt.subplots(figsize=(8.5, 5.6))
key = "speedup_measured"
for fam, (label, color, marker) in FAM.items():
    pts = [by[f"{fam}_K{k}"] for k in (5, 3, 1)]
    ax.plot([p[key] for p in pts], [p["fid_2k"] for p in pts], color=color, lw=2, marker=marker, ms=8,
            mec="white", mew=1.5, label=label, zorder=3)
for k in (5, 3, 1):       # K labels once per column, below the lowest point
    col = [by[f"{fam}_K{k}"] for fam in FAM]
    ax.annotate(f"K{k}", (col[0][key], min(p["fid_2k"] for p in col)), xytext=(0, -16), textcoords="offset points",
                color=INK2, fontsize=9, ha="center")
for name, label, off, ha in (("w8a8", "W8A8 (all 8-bit)", (9, -3), "left"),
                             ("w8a4_protected", "All 4-bit except\nprotected layers", (-9, -10), "right")):
    p = by[name]
    ax.plot(p[key], p["fid_2k"], marker="D", ms=7, color=INK2, mec="white", mew=1.5, ls="none", zorder=3,
            label="Reference configs" if name == "w8a8" else None)
    ax.annotate(label, (p[key], p["fid_2k"]), xytext=off, textcoords="offset points", color=INK2, fontsize=9, ha=ha)
ax.set_xlim(0.97, 1.52); ax.set_ylim(20, 82)
ax.set_xlabel("Estimated full-model speedup vs. the same kernel with every layer 8-bit", color=INK2)
ax.set_ylabel("FID @ 2k samples (lower is better)", color=INK2)
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
ax.tick_params(colors=INK2)
ax.legend(frameon=False, loc="upper left", labelcolor=INK)
fig.suptitle("Speedup vs. image quality, one point per schedule", x=0.02, ha="left", fontsize=14, color=INK, weight="bold")
fig.text(0.02, 0.012, "Per-pass cycle costs measured in hardware emulation; the cycle model sums them over all layers and steps.\nK5 / K3 / K1 = 38% / 54% / 69% of MACs at 4-bit. "
         "All-4-bit W8A4 (1.71x, FID 169) is off the chart.", color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(os.path.join(HERE, "speedup_vs_fid.png"), dpi=200)
print("wrote cycle_model_results.csv, cycle_model_results.json, speedup_vs_fid.png")
