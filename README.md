# Precision on a Schedule

Final project, ML hardware co-design. This repository holds the notebooks, the results, the FPGA kernel
sources and reports, and the cycle model.

## The question

When a diffusion model runs on custom hardware, can it run faster by using 4-bit arithmetic only in the layers and
denoising steps that tolerate it, and 8-bit everywhere else?

## How it works

### The model

A DDPM UNet for CIFAR-10 (`google/ddpm-cifar10-32`), sampled with 50 DDIM steps. Each step runs the
same UNet. 113 of its layers (convolutions and linear layers) do the multiply-accumulate work.

### The knob

Activations (the data going into each layer) are quantized to 8 or 4 bits. Weights are always 8-bit.
Quantization is simulated in PyTorch ("fake quantization"): values are rounded and clipped to the integer grid but
kept as floats.

### The schedule

The 50 steps are grouped into 10 buckets of 5 steps (bucket 0 = the first, noisiest steps). A
schedule is a table with one entry, 8 or 4, for each of the 113 layers in each of the 10 buckets. 16 fragile layers
(23% of the multiplies) are "protected" and stay 8-bit in every schedule.

### Schedule families

Three schedule families are compared at three levels of aggressiveness (K5, K3, K1 = 38%, 54%, 69% of multiplies
at 4-bit):

- `per_layer`: a layer is 4-bit for all steps, or never.
- `per_timestep`: a bucket is 4-bit for all unprotected layers, or not.
- `layer_timestep`: every (layer, bucket) cell is chosen separately.

### The hardware

A matrix-multiply kernel written in C++ for Vitis HLS, targeting the AWS F2 FPGA. It computes
`activations (M×K) × weights (K×N)` in 4×4 output tiles and has a `mode` input:

- mode 0, 8-bit: one activation per byte. Its two nibbles go to two 8×4 multipliers that share one weight, and the
  products are combined with a shift. One load pass covers 4 values of k.
- mode 1, 4-bit: two activations packed in one byte, each multiplied by its own weight on the same multipliers.
  One load pass covers 8 values of k.

The host sets `mode` for each (layer, bucket) from the schedule table. Results are 32-bit sums; the host rescales
them (`sum × s_x × s_w + bias`).

### The cycle model

For each schedule, a Python script adds up the kernel's clock cycles over all 113 layers and
50 steps, using cycle costs measured in hardware emulation. That gives a full-model speedup per schedule, which is
plotted against image quality (FID, lower is better).

## Results

| Config | Multiplies at 4-bit | FID @ 2k | Speedup vs. all 8-bit |
|---|---|---|---|
| Full precision (FP32) | | 28.9 | |
| W8A8 (all 8-bit) | 0% | 26.3 | 1.00× |
| layer_timestep K5 | 38% | 32.9 | 1.19× |
| per_layer K5 | 39% | 35.2 | 1.19× |
| per_timestep K5 | 38% | 35.6 | 1.19× |
| layer_timestep K3 | 54% | 40.0 | 1.29× |
| per_layer K3 | 54% | 43.4 | 1.29× |
| per_timestep K3 | 54% | 47.9 | 1.29× |
| per_layer K1 | 69% | 49.9 | 1.40× |
| layer_timestep K1 | 69% | 51.7 | 1.40× |
| per_timestep K1 | 69% | 63.5 | 1.40× |
| All 4-bit except protected layers | 77% | 76.4 | 1.47× |
| W8A4 (all 4-bit) | 100% | 169.5 | 1.71× |

FID at 5k samples for the final configs: FP32 19.7, W8A8 17.4, layer_timestep K3 31.1, per_layer K3 34.8,
per_timestep K3 38.8.

What the results say:

1. 8-bit activations are safe once the clipping ranges are calibrated (error vs. FP32 fell from MSE 0.165 to 0.016).
   All 4-bit destroys the images.
2. Speedup depends almost only on the share of multiplies at 4-bit, so the three families differ only in FID.
   Choosing per (layer, timestep) cell gives the best FID at K5 and K3. At K1, per-layer is slightly better.
   Per-timestep is worst at every K.
3. The first bucket (noisiest steps) is by far the most sensitive to 4-bit: FID 41.2 with only that bucket at 4-bit,
   against 27 to 34 for any other single bucket.
4. The kernel computes exactly what the model computes: all 113 layers match in both modes (see "Evidence" below).
5. Most of the hardware gain comes from memory loads, not from 4-bit arithmetic. A load pass takes about 100 cycles,
   of which about 74 are memory read latency. 4-bit mode is faster because one pass covers 8 values of k instead
   of 4. A plain 8-bit kernel that also loads 8 per pass (`wide_8x8`, the control) needs 15.4 cycles per k, against
   14.3 for packed 4-bit mode. Compared with that control, the schedules above are 0.72× to 0.85×, i.e. slower.

Kernel numbers:

| Design | k per pass | Cycles per pass | Cycles per k | LUT | FF | DSP |
|---|---|---|---|---|---|---|
| baseline_8x8 | 4 | 101 (HLS) | 25.3 | 5,617 | 5,639 | 22 |
| standalone_8x4 | 4 | 100 (HLS) | 25.0 | 6,991 | 5,980 | 22 |
| modeswitch (two datapaths) | 4 | 102 to 104 (HLS) | about 25.8 | 7,852 | 7,095 | 38 |
| shared, 8-bit mode | 4 | 98.1 measured (HLS 102) | 24.5 | 8,374 | 6,121 | 25 |
| shared, packed 4-bit mode | 8 | 114.3 measured (HLS 118) | 14.3 | same kernel | | |
| wide_8x8 (control) | 8 | 123 (HLS) | 15.4 | 5,352 | 4,833 | 25 |

"Measured" means fitted from hardware-emulation timings of 13 kernel calls (fit error at most 1%), at the 75 MHz
emulation clock. Each output tile costs about 100 more cycles for the store. "HLS" means a Vitis HLS synthesis
estimate (estimated clock 9.73 ns).

## Evidence that the hardware matches the model

| Check | Where | Result |
|---|---|---|
| Integer arithmetic equals the PyTorch fake-quant output, all 113 layers | `1_software/layer_tests_all/layer_int_check.json` | worst relative error 3.3e-6 |
| 452 real layer cases (113 layers × 2 buckets × 2 bit-widths) through the top-level kernel in C | `2_hardware/final_precision_v2/validation/validate_all_layers.log` | 0 mismatches |
| Same, with the mode taken from the K3 schedule table, 226 cells | same log, "Part 2" | all pass |
| Generated circuit in hardware emulation, slices of 3 real layers, mode from the schedule | `2_hardware/final_precision_v2/emu_layers.log` | 6 of 6 exact |
| Kernel timing in hardware emulation | `2_hardware/final_precision_v2/timing/emu_timing.csv` | within 4% of HLS estimates |

## Limits

- No run on the real FPGA card. Timing comes from hardware emulation, where memory is a simulation model.
- The speedups come from a cycle model of one small kernel. At 75 MHz the model puts one image at about 6,200 s
  all-8-bit, so this is a proof of concept, not a practical accelerator.
- The whole network was run through the kernel in C, not in hardware emulation (too slow). Each layer was checked
  on its own real inputs; kernel outputs were not chained from layer to layer.
- The `wide_8x8` control was synthesized but not timed in emulation.
- FID uses 2,000 images (5,000 for five configs). Two FP32 seeds differ by 0.4. W8A8 scores lower than FP32,
  which is within what small-sample FID can do but was not investigated further.
- Known error in the notebook text: a markdown cell and a plot title say the late buckets are the sensitive ones.
  The data in `results/fid_bucket_sweep.json` shows bucket 0 is the most sensitive.
- The optional second-seed 5k FID check (cell "A3" at the end of the part 2 notebook) was not run.

## Folder map

```
1_software/
  notebooks/
    precision_schedule_project_A100_run.ipynb   the full run, executed on a Colab A100, all outputs saved
    precision_schedule_project_part2.ipynb      same code plus two cells at the end: layer-test export and optional A3
  results/                                      everything the A100 run wrote
    schedule_*.json                             bit tables: {layer name: [bits for bucket 0..9]}
    schedules_manifest.json                     one entry per schedule: FID, share of 4-bit multiplies, protected layers
    calib_export.json                           clipping ranges and equalization shifts used by every run
    fid.json, fid_final.json, fid_bucket_sweep.json, sensitivity*.json, layer_macs.json, summary.json, plots, grids/
  layer_tests/                                  12 real test cases (3 layers × 2 buckets × 2 bit-widths)
    cases/<layer>__b<bucket>__a<bits>/          x_q.bin (int8, M×K), w_q.bin (int8, K×N), y_ref.bin (float32, M×N), meta.json
    layer_shapes.json                           M, K, N for all 113 layers (used by the cycle model)
    layer_int_check.json                        integer vs. fake-quant error for all 113 layers
  layer_tests_all/                              export script and integer check for all 113 layers (452 cases, 340 MB;
                                                the cases are not stored here, run the script to regenerate them)
2_hardware/
  final_precision_v2/                           the final kernel project
    src/matmul.cpp, matmul.hpp                  dual-mode kernel (packed 4-bit input, 32-bit output)
    src/host.cpp                                emulation host: sets the mode from a schedule table
    src/layer_io.hpp                            reads test cases and schedules, packs 4-bit activations
    src/matmul_tb.cpp                           C simulation testbench
    variants/                                   baseline_8x8, standalone_8x4, modeswitch, wide_8x8 (control)
    validation/validate_layers.cpp              runs real layers through the kernel in C; logs next to it
    scripts/                                    env.sh, synth_all.sh (HLS for all designs), time_emu.sh (emulation timing)
    reports/                                    HLS synthesis reports for all seven builds
    timing/emu_timing.csv                       emulation timings
  original_final_precision/                     the project before the 32-bit output and packing changes, with its reports and logs
3_cycle_model/
  fit_emu_timing.py                             fits cycle costs from the emulation timings -> emu_timing_fit.json
  cycle_model.py                                full-model cycles per schedule -> cycle_model_results.csv/.json, speedup_vs_fid.png
```

## How to reproduce

### Software results (GPU needed)

Open `1_software/notebooks/precision_schedule_project_part2.ipynb` in Colab,
pick an A100 runtime and run all cells. It writes to `MyDrive/precision_schedule` and caches each step, so a
disconnected run resumes. The full run took about an hour on an A100; a T4 is several times slower.

### Layer test data (CPU is enough)

`1_software/layer_tests_all/export_all_layers_standalone.py` is the notebook's
setup cells plus the export cell. Put `calib_export.json` in a folder and run
`PS_OUT=<that folder> python export_all_layers_standalone.py`.

### Kernel check in C (any machine with a C++ compiler)

```
cd 2_hardware/final_precision_v2
c++ -O2 -std=c++17 -Wno-unknown-pragmas -Isrc validation/validate_layers.cpp src/matmul.cpp -o validate_layers
./validate_layers ../../1_software/layer_tests/cases ../../1_software/results/schedule_layer_timestep_K3.json
```

Use `../../1_software/layer_tests_all/cases` for all 113 layers (about 20 seconds), after generating them with the
export script above.

### Synthesis and emulation

This runs on the FPGA instance with Vitis 2025.2 and platform `xilinx_aws-vu47p-f2_202420_2`.
Copy `final_precision_v2` next to the other Vitis examples, then:

```
source scripts/env.sh
bash scripts/synth_all.sh                                   # HLS for all designs, about 3 minutes
make all TARGET=hw_emu PLATFORM=$PLATFORM                   # emulation build, about 2 minutes
cp _x.hw_emu.*/emconfig.json .
XCL_EMULATION_MODE=hw_emu ./host build_dir.hw_emu.*/matmul_app.xclbin <layer_tests cases dir> <schedule.json> 8 8
bash scripts/time_emu.sh                                    # timing sweep
```

Notes for the instance: the project folder is on a small 9.8 GB disk and each emulation run leaves about 0.4 GB of
simulator files, so `time_emu.sh` runs in a work folder on the main disk and cleans up after each run. Start
emulation runs with `setsid`; the emulator signals its process group when it exits. None of this loads the FPGA
card.

### Cycle model and plot (any machine with numpy and matplotlib)

```
cd 3_cycle_model
python fit_emu_timing.py
python cycle_model.py
```
