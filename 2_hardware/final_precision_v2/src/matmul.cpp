#include "matmul.hpp"
#ifndef MODE_ARG
#define MODE_ARG mode   /* -D MODE_ARG=0 or 1 pins the mode for per-mode synthesis */
#endif

// Size of each output block: 4 x 4
#define BLOCK_SIZE 4
// Weight rows held per k_loop iteration: 4 are used in 8-bit mode, all 8 in packed 4-bit mode
#define B_ROWS 8

#define MAX_MATRIX_DIM 256

#define TC_MIN 8
#define TC_MAX (MAX_MATRIX_DIM / BLOCK_SIZE)

// ---------------------------------------------------------------------------
// Shared-multiplier compute block: 32 narrow (8x4) sub-multipliers, 4 steps in both modes.
// Step k takes one activation byte per output row, A_tile[i][k].
//   mode 0 (8x8): the byte is one 8-bit activation. Its two nibbles go to the two sub-multipliers
//                 with the same weight:  w*a = w*lo(a) + (w*hi(a) << 4)        -> 16 MACs/step
//   mode 1 (8x4): the byte is two packed 4-bit activations (k = 2*step in the low nibble,
//                 k = 2*step+1 in the high nibble), each with its own weight   -> 32 MACs/step
// So one block call covers 4 values of k in mode 0 and 8 in mode 1, from the same 16 activation bytes.
// Activations (matrix A) are the narrow operand; weights (matrix B) stay 8-bit.
// ---------------------------------------------------------------------------
static inline int32_t sext4(int8_t x) { return (int8_t)(x << 4) >> 4; } // low nibble, signed   (-8..7)
static inline int32_t zext4(int8_t x) { return x & 0xF; }               // low nibble, unsigned (0..15)
static inline int32_t hi4  (int8_t x) { return x >> 4; }                // high nibble, signed  (-8..7)
static inline int32_t mul8x4(int8_t w, int32_t n) { return (int32_t)w * n; }

void matmul_block(const int8_t A_tile[BLOCK_SIZE][BLOCK_SIZE],
                  const int8_t B_tile[B_ROWS][BLOCK_SIZE],
                  int32_t C_tile[BLOCK_SIZE][BLOCK_SIZE],
                  unsigned int mode) {
#pragma HLS ARRAY_PARTITION variable=A_tile complete dim=0
#pragma HLS ARRAY_PARTITION variable=B_tile complete dim=0
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0

compute_k:
    for (int k = 0; k < BLOCK_SIZE; k++) {
compute_i:
        for (int i = 0; i < BLOCK_SIZE; i++) {
#pragma HLS UNROLL
compute_j:
            for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS UNROLL
                int8_t  a  = A_tile[i][k];
                int32_t n0 = mode ? sext4(a) : zext4(a);
                int32_t n1 = hi4(a);
                int8_t  w0 = mode ? B_tile[2 * k][j]     : B_tile[k][j];
                int8_t  w1 = mode ? B_tile[2 * k + 1][j] : B_tile[k][j];
                int32_t p0 = mul8x4(w0, n0);
                int32_t p1 = mul8x4(w1, n1);
                C_tile[i][j] += mode ? (p0 + p1) : (p0 + (p1 << 4));
            }
        }
    }
}

extern "C" {
    void matmul(
            const int8_t *matrix_a,         // Input A: activations, see matmul.hpp for the two layouts
            const int8_t *matrix_b,         // Input B: shared_dim x cols_b (weights)
            int32_t *results,               // Output: rows_a x cols_b, 32-bit sums
            const unsigned int rows_a,
            const unsigned int shared_dim,
            const unsigned int cols_b,
            const unsigned int mode         // 0 = 8-bit activations, 1 = packed 4-bit activations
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
        int8_t  vb_buffer[B_ROWS][BLOCK_SIZE];
        int32_t vc_buffer[BLOCK_SIZE][BLOCK_SIZE];

#pragma HLS ARRAY_PARTITION variable=va_buffer complete dim=0
#pragma HLS ARRAY_PARTITION variable=vb_buffer complete dim=0
#pragma HLS ARRAY_PARTITION variable=vc_buffer complete dim=0

        const unsigned int m        = MODE_ARG;
        const unsigned int a_stride = m ? (shared_dim >> 1) : shared_dim;       // activation bytes per row of A
        const unsigned int k_step   = m ? 2 * BLOCK_SIZE : BLOCK_SIZE;          // values of k per k_loop iteration
        const int          n_load   = m ? B_ROWS * BLOCK_SIZE : BLOCK_SIZE * BLOCK_SIZE;   // weight bytes per iteration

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
                for (unsigned int base = 0; base < shared_dim; base += k_step) {
#pragma HLS LOOP_TRIPCOUNT min=TC_MIN max=TC_MAX avg=TC_MIN
                    const unsigned int a_base = m ? (base >> 1) : base;
                    // One pass loads the 16 activation bytes and the 16 (mode 0) or 32 (mode 1) weight bytes.
                    // In mode 1 the same 16 activation bytes carry 8 values of k, so half as many are read per k.
load:
                    for (int t = 0; t < n_load; t++) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=32
#pragma HLS PIPELINE II=1
                        const int i = t >> 2, j = t & 3;
                        if (t < BLOCK_SIZE * BLOCK_SIZE)
                            va_buffer[i][j] = matrix_a[(row + i) * a_stride + (a_base + j)];
                        vb_buffer[i][j] = matrix_b[(base + i) * cols_b + (col + j)];
                    }
                    matmul_block(va_buffer, vb_buffer, vc_buffer, m);
                }

store_i:
                for (int i = 0; i < BLOCK_SIZE; i++) {
store_j:
                    for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS PIPELINE II=1
                        results[(row + i) * cols_b + (col + j)] = vc_buffer[i][j];
                    }
                }
            }
        }
    }
}
