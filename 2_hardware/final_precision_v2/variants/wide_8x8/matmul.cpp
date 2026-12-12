#include "matmul.hpp"

// Control design: the 8x8 baseline with 8 values of k per k_loop iteration instead of 4.
// It separates the gain that comes from a deeper k tile (fewer load passes) from the gain of 4-bit packing.
// Size of each output block: 4 x 4
#define BLOCK_SIZE 4
#define K_TILE 8
#define PARTITION_FACTOR 4

 
#define MAX_MATRIX_DIM 256

#define TC_MIN 8
#define TC_MAX (MAX_MATRIX_DIM / BLOCK_SIZE)

void matmul_block(const int8_t A_tile[BLOCK_SIZE][K_TILE],
                  const int8_t B_tile[K_TILE][BLOCK_SIZE],
                  int32_t C_tile[BLOCK_SIZE][BLOCK_SIZE]) {
#pragma HLS ARRAY_PARTITION variable=A_tile complete dim=1
#pragma HLS ARRAY_PARTITION variable=B_tile complete dim=2
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0

compute_k:
    for (int k = 0; k < K_TILE; k++) {
compute_i:
        for (int i = 0; i < BLOCK_SIZE; i++) {
#pragma HLS UNROLL
compute_j:
            for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS UNROLL
                // 4 x 4 = 16 concurrent multiplies per k iteration
                C_tile[i][j] += (int32_t)A_tile[i][k] * B_tile[k][j];
            }
        }
    }
}

extern "C" {
    void matmul(
            const int8_t *matrix_a,         // Input A: rows_a x shared_dim
            const int8_t *matrix_b,         // Input B: shared_dim x cols_b
            int32_t *results,                // Output: rows_a x cols_b
            const unsigned int rows_a,
            const unsigned int shared_dim,
            const unsigned int cols_b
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
#pragma HLS INTERFACE s_axilite port=return     bundle=control

        int8_t  va_buffer[BLOCK_SIZE][K_TILE];
        int8_t  vb_buffer[K_TILE][BLOCK_SIZE];
        int32_t vc_buffer[BLOCK_SIZE][BLOCK_SIZE];

#pragma HLS ARRAY_PARTITION variable=va_buffer cyclic factor=PARTITION_FACTOR dim=1
#pragma HLS ARRAY_PARTITION variable=vb_buffer cyclic factor=PARTITION_FACTOR dim=2
#pragma HLS ARRAY_PARTITION variable=vc_buffer complete dim=0
//andreas I added loop labels so that we can keep track of latency,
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
                for (unsigned int base = 0; base < shared_dim; base += K_TILE) {
#pragma HLS LOOP_TRIPCOUNT min=TC_MIN max=TC_MAX avg=TC_MIN
load:
                    for (int t = 0; t < BLOCK_SIZE * K_TILE; t++) {
#pragma HLS PIPELINE II=1
                        va_buffer[t >> 3][t & 7] = matrix_a[(row + (t >> 3)) * shared_dim + (base + (t & 7))];
                        vb_buffer[t >> 2][t & 3] = matrix_b[(base + (t >> 2)) * cols_b + (col + (t & 3))];
                    }
                    matmul_block(va_buffer, vb_buffer, vc_buffer);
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
