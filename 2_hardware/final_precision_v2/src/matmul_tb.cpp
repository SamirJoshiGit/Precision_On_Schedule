// C simulation testbench for the top-level kernel: synthetic data, both modes, 32-bit results.
#include "matmul.hpp"
#include <cstdint>
#include <iostream>
#include <vector>

// Pack 4-bit activations two per byte, the layout the kernel reads in mode 1.
static std::vector<int8_t> pack4(const std::vector<int8_t> &a) {
    std::vector<int8_t> p(a.size() / 2);
    for (size_t b = 0; b < p.size(); b++) p[b] = (int8_t)((a[2 * b] & 0xF) | (a[2 * b + 1] << 4));
    return p;
}

bool run_test(int rows_a, int shared_dim, int cols_b, unsigned int mode) {
    std::vector<int8_t> matrix_a(rows_a * shared_dim);
    std::vector<int8_t> matrix_b(shared_dim * cols_b);
    std::vector<int32_t> hw_results(rows_a * cols_b, 0);

    // Activations cover the whole range of the mode: -128..127 (8-bit) or -8..7 (4-bit). Weights cover -128..127.
    for (int i = 0; i < rows_a; i++)
        for (int k = 0; k < shared_dim; k++) {
            int v = (i * 37 + k * 101 + 11) % 256 - 128;
            matrix_a[i * shared_dim + k] = (int8_t)(mode ? ((v & 15) - 8) : v);
        }
    for (int k = 0; k < shared_dim; k++)
        for (int j = 0; j < cols_b; j++)
            matrix_b[k * cols_b + j] = (int8_t)((k * 53 + j * 29 + 7) % 256 - 128);

    std::vector<int8_t> a_dev = mode ? pack4(matrix_a) : matrix_a;
    matmul(a_dev.data(), matrix_b.data(), hw_results.data(), rows_a, shared_dim, cols_b, mode);

    long errors = 0;
    for (int i = 0; i < rows_a; i++)
        for (int j = 0; j < cols_b; j++) {
            int32_t sum = 0;
            for (int k = 0; k < shared_dim; k++) sum += (int32_t)matrix_a[i * shared_dim + k] * matrix_b[k * cols_b + j];
            if (hw_results[i * cols_b + j] != sum) {
                if (errors < 10) std::cout << "Error at C[" << i << "][" << j << "]: " << hw_results[i * cols_b + j] << " != " << sum << std::endl;
                errors++;
            }
        }
    std::cout << "Mode " << (mode == 0 ? "8x8" : "8x4 packed") << " | A: " << rows_a << " x " << shared_dim
              << ", B: " << shared_dim << " x " << cols_b << " - " << (errors ? "FAILED" : "PASSED") << std::endl;
    if (errors) std::cout << "Total mismatches: " << errors << std::endl;
    return errors == 0;
}

int main() {
    bool match = true;
    match = run_test(64, 32, 64, 0) && match;
    match = run_test(64, 32, 64, 1) && match;
    match = run_test(8, 136, 12, 0) && match;     // non-square, k not a power of two
    match = run_test(8, 136, 12, 1) && match;
    std::cout << "TEST " << (match ? "PASSED" : "FAILED") << std::endl;
    return match ? 0 : 1;
}
