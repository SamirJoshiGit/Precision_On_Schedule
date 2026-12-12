// Real UNet layers through the top-level kernel function matmul() in C++ (full layers, both modes).
// This covers the compute block, the tiling, the packed 4-bit activation layout and the 32-bit store.
//
//   Part 1: all test cases. 8-bit cases run in mode 0, 4-bit cases are packed two per byte and run in mode 1.
//   Part 2: the mode is taken from a Track A schedule bit table, one lookup per (layer, bucket).
//
// Checks per run: every 32-bit sum equals the plain integer product, and the rescaled result
// (sum * s_x * s_w + bias) matches the PyTorch fake-quant output.
//
// Build:  g++ -O2 -std=c++17 -Wno-unknown-pragmas -I../src validate_layers.cpp ../src/matmul.cpp -o validate_layers
// Run:    ./validate_layers <layer_tests dir> [schedule.json]
#include "layer_io.hpp"
#include "matmul.hpp"
#include <cmath>
#include <cstdio>
#include <dirent.h>

struct Result { long mism; int32_t max_abs; double rel_err; };

// The kernel needs rows and columns in multiples of 4 and K in multiples of 8 (packed mode). Layers that do not fit
// (time-embedding linears with M = 1, conv_in with K = 27, conv_out with N = 3) are zero-padded, as a host would do.
static Result run_kernel(const LayerCase &c, unsigned int mode) {
    const int Mp = (c.M + 3) / 4 * 4, Np = (c.N + 3) / 4 * 4, Kp = (c.K + 7) / 8 * 8;
    std::vector<int8_t> Ap((size_t)Mp * Kp, 0), Bp((size_t)Kp * Np, 0);
    for (int i = 0; i < c.M; i++) std::copy(&c.A[(size_t)i * c.K], &c.A[(size_t)i * c.K] + c.K, &Ap[(size_t)i * Kp]);
    for (int k = 0; k < c.K; k++) std::copy(&c.B[(size_t)k * c.N], &c.B[(size_t)k * c.N] + c.N, &Bp[(size_t)k * Np]);
    std::vector<int8_t> a_dev = mode ? pack4(Ap) : Ap;
    std::vector<int32_t> outp((size_t)Mp * Np, 0), out((size_t)c.M * c.N);
    matmul(a_dev.data(), Bp.data(), outp.data(), Mp, Kp, Np, mode);
    for (int i = 0; i < c.M; i++) std::copy(&outp[(size_t)i * Np], &outp[(size_t)i * Np] + c.N, &out[(size_t)i * c.N]);
    std::vector<int32_t> ref = int_reference(c.A, c.B, c.M, c.K, c.N);
    Result r{0, 0, 0.0}; double max_diff = 0.0, max_y = 0.0;
    for (int i = 0; i < c.M; i++)
        for (int n = 0; n < c.N; n++) {
            const size_t idx = (size_t)i * c.N + n;
            if (out[idx] != ref[idx]) r.mism++;
            r.max_abs = std::max(r.max_abs, (int32_t)std::abs(out[idx]));
            const double y = (double)out[idx] * c.s_x * c.s_w[n] + (c.has_bias ? c.bias[n] : 0.0);
            max_diff = std::max(max_diff, std::fabs(y - (double)c.Y[idx]));
            max_y = std::max(max_y, std::fabs((double)c.Y[idx]));
        }
    r.rel_err = max_diff / max_y;
    return r;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) { std::cerr << "usage: " << argv[0] << " <layer_tests dir> [schedule.json]" << std::endl; return 2; }
    const std::string root = argv[1];
    std::vector<std::string> cases;
    DIR *d = opendir(argv[1]);
    if (!d) { std::cerr << "cannot open " << argv[1] << std::endl; return 2; }
    while (dirent *e = readdir(d)) if (e->d_name[0] != '.') cases.push_back(e->d_name);
    closedir(d); std::sort(cases.begin(), cases.end());

    bool all = true; long n2_run = 0, n2_pass = 0, n2_mode1 = 0;
    printf("Part 1: every test case through the top-level kernel (full layer)\n");
    printf("%-46s %-12s %16s %10s %10s %10s  %s\n", "case", "mode", "M x K x N", "mismatches", "max |sum|", "vs PyTorch", "result");
    for (const std::string &name : cases) {
        LayerCase c = load_case(root + "/" + name);
        const unsigned int mode = (c.bits == 4);
        Result r = run_kernel(c, mode);
        const bool ok = r.mism == 0 && r.rel_err < 1e-4; all = all && ok;
        char dims[40]; snprintf(dims, sizeof dims, "%dx%dx%d", c.M, c.K, c.N);
        printf("%-46s %-12s %16s %10ld %10d %10.2e  %s\n", name.c_str(), mode ? "8x4 packed" : "8x8", dims, r.mism, r.max_abs, r.rel_err, ok ? "PASS" : "FAIL");
    }

    if (argc == 3) {
        const std::string sched = slurp(argv[2]);
        // every (layer, bucket) present in the test folder
        std::vector<std::string> layers; std::vector<int> buckets;
        for (const std::string &name : cases) {
            const size_t p = name.find("__b"), q = name.find("__a");
            const std::string l = name.substr(0, p); const int b = atoi(name.substr(p + 3, q - p - 3).c_str());
            if (std::find(layers.begin(), layers.end(), l) == layers.end()) layers.push_back(l);
            if (std::find(buckets.begin(), buckets.end(), b) == buckets.end()) buckets.push_back(b);
        }
        printf("\nPart 2: mode driven by the bit table %s\n", argv[2]);
        printf("%-34s %6s %10s %-12s %10s %10s  %s\n", "layer", "bucket", "table bits", "kernel mode", "mismatches", "vs PyTorch", "result");
        for (const std::string &layer : layers)
            for (int b : buckets) {
                const int bits = schedule_bits(sched, layer, b);
                const unsigned int mode = (bits == 4);           // the kernel's mode input for this (layer, bucket)
                LayerCase c = load_case(case_dir(root, layer, b, bits));
                Result r = run_kernel(c, mode);
                const bool ok = r.mism == 0 && r.rel_err < 1e-4; all = all && ok;
                n2_run++; n2_pass += ok; n2_mode1 += mode;
                printf("%-34s %6d %10d %-12s %10ld %10.2e  %s\n", layer.c_str(), b, bits, mode ? "1 (8x4)" : "0 (8x8)", r.mism, r.rel_err, ok ? "PASS" : "FAIL");
            }
    }
    if (argc == 3) printf("\nPart 2 summary: %ld (layer, bucket) cells, %ld in 4-bit mode, %ld pass\n", n2_run, n2_mode1, n2_pass);
    printf("\n%s\n", all ? "ALL PASS" : "FAILURES");
    return all ? 0 : 1;
}
