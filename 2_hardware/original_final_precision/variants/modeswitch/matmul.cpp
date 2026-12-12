#include "matmul.hpp"

// Size of each output block: 4 x 4
#define BLOCK_SIZE 4
#define PARTITION_FACTOR 4

#define MAX_MATRIX_DIM 256

#define TC_MIN 8
#define TC_MAX (MAX_MATRIX_DIM / BLOCK_SIZE)

// Keep the low 4 bits of an activation and sign-extend (range -8..7)
static inline int32_t a4(int8_t x) { return (int8_t)(x << 4) >> 4; }

void matmul_block(const int8_t A_tile[BLOCK_SIZE][BLOCK_SIZE],
                  const int8_t B_tile[BLOCK_SIZE][BLOCK_SIZE],
                  int32_t C_tile[BLOCK_SIZE][BLOCK_SIZE],
                  unsigned int mode) {
#pragma HLS ARRAY_PARTITION variable=A_tile complete dim=0
#pragma HLS ARRAY_PARTITION variable=B_tile complete dim=0
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0

    if (mode == 0) {
        // 8x8 mode: 16 multiplies per k step, 4 steps
compute_k_8x8:
        for (int k = 0; k < BLOCK_SIZE; k++) {
compute_i_8x8:
            for (int i = 0; i < BLOCK_SIZE; i++) {
#pragma HLS UNROLL
compute_j_8x8:
                for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS UNROLL
                    C_tile[i][j] += (int32_t)A_tile[i][k] * B_tile[k][j];
                }
            }
        }
    } else {
        // 8x4 mode: 32 half-width multiplies per step, 2 steps
compute_k_8x4:
        for (int k = 0; k < BLOCK_SIZE; k += 2) {
compute_i_8x4:
            for (int i = 0; i < BLOCK_SIZE; i++) {
#pragma HLS UNROLL
compute_j_8x4:
                for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS UNROLL
                    C_tile[i][j] += a4(A_tile[i][k])     * (int32_t)B_tile[k][j]
                                  + a4(A_tile[i][k + 1]) * (int32_t)B_tile[k + 1][j];
                }
            }
        }
    }
}

extern "C" {
    void matmul(
            const int8_t *matrix_a,         // Input A: rows_a x shared_dim
            const int8_t *matrix_b,         // Input B: shared_dim x cols_b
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
                    matmul_block(va_buffer, vb_buffer, vc_buffer, mode);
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
