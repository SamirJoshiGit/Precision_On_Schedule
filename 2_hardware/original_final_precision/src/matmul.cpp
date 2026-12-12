#include "matmul.hpp"
#ifndef MODE_ARG
#define MODE_ARG mode   /* -D MODE_ARG=0 or 1 pins the mode for per-mode synthesis */
#endif

// Size of each output block: 4 x 4
#define BLOCK_SIZE 4

#define MAX_MATRIX_DIM 256

#define TC_MIN 8
#define TC_MAX (MAX_MATRIX_DIM / BLOCK_SIZE)

// ---------------------------------------------------------------------------
// Shared-multiplier compute block: 32 narrow (8x4) sub-multipliers.
//   mode 0 (8x8): each output's two sub-multipliers combine into one 8x8 product
//                 w*a = w*lo_nibble(a) + (w*hi_nibble(a) << 4)   -> 16 MACs/step, 4 steps
//   mode 1 (8x4): all 32 act as independent 8x4 products (k and k+1) -> 32 MACs/step, 2 steps
// Activations (matrix A) are the narrow operand; weights (matrix B) stay 8-bit.
// ---------------------------------------------------------------------------
static inline int32_t sext4(int8_t x) { return (int8_t)(x << 4) >> 4; } // low nibble, signed   (-8..7)
static inline int32_t zext4(int8_t x) { return x & 0xF; }               // low nibble, unsigned (0..15)
static inline int32_t hi4  (int8_t x) { return x >> 4; }                // high nibble, signed  (-8..7)
static inline int32_t mul8x4(int8_t w, int32_t n) { return (int32_t)w * n; }

void matmul_block(const int8_t A_tile[BLOCK_SIZE][BLOCK_SIZE],
                  const int8_t B_tile[BLOCK_SIZE][BLOCK_SIZE],
                  int32_t C_tile[BLOCK_SIZE][BLOCK_SIZE],
                  unsigned int mode) {
#pragma HLS ARRAY_PARTITION variable=A_tile complete dim=0
#pragma HLS ARRAY_PARTITION variable=B_tile complete dim=0
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0

compute_k:
    for (int k = 0; k < BLOCK_SIZE; k += (mode ? 2 : 1)) {
#pragma HLS LOOP_TRIPCOUNT min=2 max=4
        const int k1 = (k + 1 < BLOCK_SIZE) ? k + 1 : k;  // only matters in mode 1
compute_i:
        for (int i = 0; i < BLOCK_SIZE; i++) {
#pragma HLS UNROLL
compute_j:
            for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS UNROLL
                int8_t  a0 = A_tile[i][k], a1 = A_tile[i][k1];
                int32_t n0 = mode ? sext4(a0) : zext4(a0);
                int32_t n1 = mode ? sext4(a1) : hi4(a0);
                int8_t  w1 = mode ? B_tile[k1][j] : B_tile[k][j];
                int32_t p0 = mul8x4(B_tile[k][j], n0);
                int32_t p1 = mul8x4(w1, n1);
                C_tile[i][j] += mode ? (p0 + p1) : (p0 + (p1 << 4));
            }
        }
    }
}

extern "C" {
    void matmul(
            const int8_t *matrix_a,         // Input A: rows_a x shared_dim (activations)
            const int8_t *matrix_b,         // Input B: shared_dim x cols_b (weights)
            int8_t *results,                // Output: rows_a x cols_b
            const unsigned int rows_a,
            const unsigned int shared_dim,
            const unsigned int cols_b,
            const unsigned int mode         // 0 = 8x8, 1 = 8x4
            ) {

#pragma HLS INTERFACE m_axi port=matrix_a offset=slave depth=65536 bundle=gmem0
#pragma HLS INTERFACE m_axi port=matrix_b offset=slave depth=65536 bundle=gmem1
#pragma HLS INTERFACE m_axi port=results  offset=slave depth=65536 bundle=gmem2

#pragma HLS INTERFACE s_axilite port=matrix_a   bundle=control
#pragma HLS INTERFACE s_axilite port=matrix_b   bundle=control
#pragma HLS INTERFACE s_axilite port=results    bundle=control
#pragma HLS INTERFACE s_axilite port=rows_a     bundle=control
#pragma HLS INTERFACE s_axilite port=shared_dim bundle=control
#pragma HLS INTERFACE s_axilite port=cols_b     bundle=control
#pragma HLS INTERFACE s_axilite port=mode       bundle=control
#pragma HLS INTERFACE s_axilite port=return     bundle=control

        int8_t  va_buffer[BLOCK_SIZE][BLOCK_SIZE];
        int8_t  vb_buffer[BLOCK_SIZE][BLOCK_SIZE];
        int32_t vc_buffer[BLOCK_SIZE][BLOCK_SIZE];

#pragma HLS ARRAY_PARTITION variable=va_buffer complete dim=0
#pragma HLS ARRAY_PARTITION variable=vb_buffer complete dim=0
#pragma HLS ARRAY_PARTITION variable=vc_buffer complete dim=0

row_loop:
        for (unsigned int row = 0; row < rows_a; row += BLOCK_SIZE) {
#pragma HLS LOOP_TRIPCOUNT min=TC_MIN max=TC_MAX avg=TC_MIN
col_loop:
            for (unsigned int col = 0; col < cols_b; col += BLOCK_SIZE) {
#pragma HLS LOOP_TRIPCOUNT min=TC_MIN max=TC_MAX avg=TC_MIN

initialize:
                for (int i = 0; i < BLOCK_SIZE; i++) {
#pragma HLS UNROLL
                    for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS UNROLL
                        vc_buffer[i][j] = 0;
                    }
                }

k_loop:
                for (unsigned int base = 0; base < shared_dim; base += BLOCK_SIZE) {
#pragma HLS LOOP_TRIPCOUNT min=TC_MIN max=TC_MAX avg=TC_MIN
load_i:
                    for (int i = 0; i < BLOCK_SIZE; i++) {
load_j:
                        for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS PIPELINE II=1
                            va_buffer[i][j] = matrix_a[(row + i) * shared_dim + (base + j)];
                            vb_buffer[i][j] = matrix_b[(base + i) * cols_b + (col + j)];
                        }
                    }
                    matmul_block(va_buffer, vb_buffer, vc_buffer, MODE_ARG);
                }

store_i:
                for (int i = 0; i < BLOCK_SIZE; i++) {
store_j:
                    for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS PIPELINE II=1
                        results[(row + i) * cols_b + (col + j)] = (int8_t)vc_buffer[i][j];
                    }
                }
            }
        }
    }
}
