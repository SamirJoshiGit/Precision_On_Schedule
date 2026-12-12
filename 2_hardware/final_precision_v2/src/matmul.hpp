#ifndef MATMUL_HPP
#define MATMUL_HPP
#include <cstdint>
extern "C" {
// results = matrix_a (rows_a x shared_dim activations) * matrix_b (shared_dim x cols_b weights), 32-bit sums.
//   mode 0 (8-bit activations): matrix_a holds one activation per byte, rows_a x shared_dim bytes.
//   mode 1 (4-bit activations): matrix_a is packed two per byte, rows_a x (shared_dim/2) bytes;
//                               byte b of a row = (a[2b] & 0xF) | (a[2b+1] << 4), each activation in -8..7.
// rows_a and cols_b must be multiples of 4; shared_dim a multiple of 4 (mode 0) or 8 (mode 1).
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
