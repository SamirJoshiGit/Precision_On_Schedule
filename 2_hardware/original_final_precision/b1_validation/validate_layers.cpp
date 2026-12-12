// B1: run real UNet layer data through the kernel's compute block (matmul_block) and check it
// against plain integer arithmetic and against the PyTorch fake-quant output.
//
// Each test case folder (from Track A, layer_tests/<layer>__b<bucket>__a<bits>/) holds:
//   x_q.bin   int8    M x K   quantized activations (4-bit cases: one value per byte, -8..7)
//   w_q.bin   int8    K x N   integer weights
//   y_ref.bin float32 M x N   the layer's fake-quant output in PyTorch (bias included)
//   meta.json                 M, K, N, bits, s_x, s_w[N], bias[N] or null
//
// The tiling below is the same as the top-level matmul(): 4x4 output tiles, k advanced 4 at a time.
// Only the final store differs: the 32-bit accumulators are kept instead of being cut to 8 bits.
//
// Build:  g++ -O2 -std=c++17 -Wno-unknown-pragmas -I../src validate_layers.cpp ../src/matmul.cpp -o validate_layers
// Run:    ./validate_layers <layer_tests dir>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#define BLOCK_SIZE 4
void matmul_block(const int8_t A_tile[BLOCK_SIZE][BLOCK_SIZE], const int8_t B_tile[BLOCK_SIZE][BLOCK_SIZE],
                  int32_t C_tile[BLOCK_SIZE][BLOCK_SIZE], unsigned int mode);

static std::string slurp(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::cerr << "cannot open " << p << std::endl; exit(2); }
    std::stringstream s; s << f.rdbuf(); return s.str();
}
template <typename T> static std::vector<T> read_bin(const std::string &p, size_t n) {
    std::string s = slurp(p);
    if (s.size() != n * sizeof(T)) { std::cerr << p << ": expected " << n * sizeof(T) << " bytes, got " << s.size() << std::endl; exit(2); }
    std::vector<T> v(n); std::copy(s.begin(), s.end(), (char *)v.data()); return v;
}
// Minimal readers for the fixed meta.json layout written by the notebook.
static size_t key_pos(const std::string &j, const std::string &key) {
    size_t p = j.find("\"" + key + "\":");
    if (p == std::string::npos) { std::cerr << "meta.json: missing " << key << std::endl; exit(2); }
    return p + key.size() + 3;
}
static double num(const std::string &j, const std::string &key) { return strtod(j.c_str() + key_pos(j, key), nullptr); }
static bool arr(const std::string &j, const std::string &key, std::vector<double> &out) {
    size_t p = key_pos(j, key);
    while (j[p] == ' ') p++;
    if (j[p] != '[') return false;                       // null
    const char *c = j.c_str() + p + 1;
    while (true) {
        char *e; double v = strtod(c, &e);
        if (e == c) break;
        out.push_back(v); c = e;
        while (*c == ',' || *c == ' ') c++;
        if (*c == ']') break;
    }
    return true;
}

struct Result { long mism; long total; int32_t max_abs; long not_int8; double rel_err; };

static Result run_case(const std::string &dir, unsigned int mode) {
    std::string j = slurp(dir + "/meta.json");
    const int M = (int)num(j, "M"), K = (int)num(j, "K"), N = (int)num(j, "N");
    const double s_x = num(j, "s_x");
    std::vector<double> s_w, bias;
    arr(j, "s_w", s_w); const bool has_bias = arr(j, "bias", bias);
    if (M % BLOCK_SIZE || K % BLOCK_SIZE || N % BLOCK_SIZE || (int)s_w.size() != N) { std::cerr << dir << ": bad shape" << std::endl; exit(2); }
    std::vector<int8_t> A = read_bin<int8_t>(dir + "/x_q.bin", (size_t)M * K);
    std::vector<int8_t> B = read_bin<int8_t>(dir + "/w_q.bin", (size_t)K * N);
    std::vector<float> Y = read_bin<float>(dir + "/y_ref.bin", (size_t)M * N);

    // reference: plain integer matrix product
    std::vector<int32_t> ref((size_t)M * N, 0);
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) {
            const int32_t a = A[(size_t)i * K + k];
            if (!a) continue;
            const int8_t *b = &B[(size_t)k * N]; int32_t *r = &ref[(size_t)i * N];
            for (int n = 0; n < N; n++) r[n] += a * (int32_t)b[n];
        }

    // kernel: same tiling as the top-level matmul(), compute done by matmul_block
    Result res{0, (long)M * N, 0, 0, 0.0};
    double max_diff = 0.0, max_y = 0.0;
    int8_t va[BLOCK_SIZE][BLOCK_SIZE], vb[BLOCK_SIZE][BLOCK_SIZE]; int32_t vc[BLOCK_SIZE][BLOCK_SIZE];
    for (int row = 0; row < M; row += BLOCK_SIZE)
        for (int col = 0; col < N; col += BLOCK_SIZE) {
            for (int i = 0; i < BLOCK_SIZE; i++) for (int jj = 0; jj < BLOCK_SIZE; jj++) vc[i][jj] = 0;
            for (int base = 0; base < K; base += BLOCK_SIZE) {
                for (int i = 0; i < BLOCK_SIZE; i++) for (int jj = 0; jj < BLOCK_SIZE; jj++) {
                    va[i][jj] = A[(size_t)(row + i) * K + (base + jj)];
                    vb[i][jj] = B[(size_t)(base + i) * N + (col + jj)];
                }
                matmul_block(va, vb, vc, mode);
            }
            for (int i = 0; i < BLOCK_SIZE; i++) for (int jj = 0; jj < BLOCK_SIZE; jj++) {
                const size_t idx = (size_t)(row + i) * N + (col + jj);
                const int32_t c = vc[i][jj];
                if (c != ref[idx]) res.mism++;
                res.max_abs = std::max(res.max_abs, (int32_t)std::abs(c));
                if (c < -128 || c > 127) res.not_int8++;
                const double y = (double)c * s_x * s_w[col + jj] + (has_bias ? bias[col + jj] : 0.0);
                max_diff = std::max(max_diff, std::fabs(y - (double)Y[idx]));
                max_y = std::max(max_y, std::fabs((double)Y[idx]));
            }
        }
    res.rel_err = max_diff / max_y;
    return res;
}

int main(int argc, char **argv) {
    if (argc != 2) { std::cerr << "usage: " << argv[0] << " <layer_tests dir>" << std::endl; return 2; }
    std::vector<std::string> cases;
    DIR *d = opendir(argv[1]);
    if (!d) { std::cerr << "cannot open " << argv[1] << std::endl; return 2; }
    while (dirent *e = readdir(d)) if (e->d_name[0] != '.') cases.push_back(e->d_name);
    closedir(d); std::sort(cases.begin(), cases.end());

    printf("%-46s %-5s %10s %12s %11s %10s  %s\n", "case", "mode", "mismatches", "max |sum|", "not in int8", "vs PyTorch", "result");
    bool all = true; int runs = 0;
    for (const std::string &c : cases) {
        const std::string dir = std::string(argv[1]) + "/" + c;
        const int bits = (int)num(slurp(dir + "/meta.json"), "bits");
        // 8-bit data runs in mode 0. 4-bit data runs in mode 1, and also in mode 0, which must give the same sums.
        std::vector<unsigned int> modes = (bits == 4) ? std::vector<unsigned int>{1, 0} : std::vector<unsigned int>{0};
        for (unsigned int mode : modes) {
            Result r = run_case(dir, mode);
            const bool ok = r.mism == 0 && r.rel_err < 1e-4;
            all = all && ok; runs++;
            printf("%-46s %-5s %10ld %12d %10.1f%% %10.2e  %s\n", c.c_str(), mode ? "8x4" : "8x8", r.mism, r.max_abs,
                   100.0 * r.not_int8 / r.total, r.rel_err, ok ? "PASS" : "FAIL");
        }
    }
    printf("\n%d runs over %zu cases: %s\n", runs, cases.size(), all ? "ALL PASS" : "FAILURES");
    return all ? 0 : 1;
}
