#ifndef MATMUL_HPP
#define MATMUL_HPP
#include <cstdint>
extern "C" {
void matmul(
    const int8_t *matrix_a,
    const int8_t *matrix_b,
    int32_t *results,
    const unsigned int rows_a,
    const unsigned int shared_dim,
    const unsigned int cols_b,
    const unsigned int mode
);
}
#endif
