#include "matmul.hpp"
#include <cstdint>
#include <iostream>
#include <vector>

#define BLOCK_SIZE 4

bool run_test(int rows_a, int shared_dim, int cols_b, unsigned int mode) {

    //TODO (1): Make some test data
    std::vector<int8_t> matrix_a(rows_a * shared_dim);
    std::vector<int8_t> matrix_b(shared_dim * cols_b);
    std::vector<int8_t> hw_results(rows_a * cols_b, 0);
    std::vector<int8_t> sw_results(rows_a * cols_b, 0);

    for (int i = 0; i < rows_a; i++) {
        for (int k = 0; k < shared_dim; k++) {
            matrix_a[i * shared_dim + k] = (i + k) % 3 - 1;
        }
    }

    for (int k = 0; k < shared_dim; k++) {
        for (int j = 0; j < cols_b; j++) {
            matrix_b[k * cols_b + j] = (k + 2 * j) % 3 - 1;
        }
    }

    //TODO (2): Run the matrix multiplication accelerator
    matmul(
        matrix_a.data(),
        matrix_b.data(),
        hw_results.data(),
        rows_a,
        shared_dim,
        cols_b,
        mode
    );

    //TODO (3): Calculate the software result
    for (int i = 0; i < rows_a; i++) {
        for (int j = 0; j < cols_b; j++) {

            int32_t sum = 0;

            for (int k = 0; k < shared_dim; k++) {
                sum += (int32_t)matrix_a[i * shared_dim + k] *
                       matrix_b[k * cols_b + j];
            }

            sw_results[i * cols_b + j] = (int8_t)sum;
        }
    }

    //TODO (4): Check the hardware result vs the software result
    bool match = true;
    int errors = 0;

    for (int i = 0; i < rows_a; i++) {
        for (int j = 0; j < cols_b; j++) {

            int index = i * cols_b + j;

            if (hw_results[index] != sw_results[index]) {
                if (errors < 10) {
                    std::cout << "Error at C[" << i << "][" << j << "]: ";
                    std::cout << (int)hw_results[index] << " != "
                              << (int)sw_results[index] << std::endl;
                }

                errors++;
                match = false;
            }
        }
    }

    std::cout << "Mode " << (mode == 0 ? "8x8" : "8x4")
              << " | Matrix A: " << rows_a << " x " << shared_dim
              << ", Matrix B: " << shared_dim << " x " << cols_b
              << " - " << (match ? "PASSED" : "FAILED")
              << std::endl;

    if (!match) {
        std::cout << "Total mismatches: " << errors << std::endl;
    }

    return match;
}

int main() {

    bool match = true;
    match = run_test(256, 32, 256, 0) && match;   // 8x8
    match = run_test(256, 32, 256, 1) && match;   // 8x4
    std::cout << "TEST " << (match ? "PASSED" : "FAILED") << std::endl;

    return match ? 0 : 1;
}
