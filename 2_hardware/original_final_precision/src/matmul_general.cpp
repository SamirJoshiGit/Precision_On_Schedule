#include "matmul.hpp"

// Size of each output block: 4 x 4
#define BLOCK_SIZE 4
#define PARTITION_FACTOR 4

// Maximum supported matrix dimension
#define MAX_MATRIX_DIM 256

void matmul_block(const int8_t A_tile[BLOCK_SIZE][BLOCK_SIZE], const int8_t B_tile[BLOCK_SIZE][BLOCK_SIZE], int32_t C_tile[BLOCK_SIZE][BLOCK_SIZE]) {
#pragma HLS ARRAY_PARTITION variable=A_tile complete dim=1
#pragma HLS ARRAY_PARTITION variable=B_tile complete dim=2
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0

compute:
    for (int k = 0; k < BLOCK_SIZE; k++) {
        for (int i = 0; i < BLOCK_SIZE; i++) {
#pragma HLS UNROLL
            for (int j = 0; j < BLOCK_SIZE; j++) {
#pragma HLS UNROLL
                C_tile[i][j] +=
                    (int32_t)A_tile[i][k] * B_tile[k][j];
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
            const unsigned int cols_b
            ) {

        // Memory interfaces: up to 256 x 256 elements per matrix
#pragma HLS INTERFACE m_axi port=matrix_a offset=slave depth=65536 bundle=gmem
#pragma HLS INTERFACE m_axi port=matrix_b offset=slave depth=65536 bundle=gmem
#pragma HLS INTERFACE m_axi port=results offset=slave depth=65536 bundle=gmem

        // Control interfaces
#pragma HLS INTERFACE s_axilite port=matrix_a bundle=control
#pragma HLS INTERFACE s_axilite port=matrix_b bundle=control
#pragma HLS INTERFACE s_axilite port=results bundle=control
#pragma HLS INTERFACE s_axilite port=rows_a bundle=control
#pragma HLS INTERFACE s_axilite port=shared_dim bundle=control
#pragma HLS INTERFACE s_axilite port=cols_b bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control


        int8_t va_buffer[BLOCK_SIZE][BLOCK_SIZE];
        int8_t vb_buffer[BLOCK_SIZE][BLOCK_SIZE];
        int32_t vc_buffer[BLOCK_SIZE][BLOCK_SIZE];

#pragma HLS ARRAY_PARTITION variable=va_buffer cyclic factor=PARTITION_FACTOR dim=1
#pragma HLS ARRAY_PARTITION variable=vb_buffer cyclic factor=PARTITION_FACTOR dim=2
#pragma HLS ARRAY_PARTITION variable=vc_buffer complete dim=0
        for (unsigned int row = 0; row < rows_a; row += BLOCK_SIZE) {
            for (unsigned int col = 0; col < cols_b; col += BLOCK_SIZE) {
initialize:
                for (int i = 0; i < BLOCK_SIZE; i++) {
                    for (int j = 0; j < BLOCK_SIZE; j++) {
                        vc_buffer[i][j] = 0;
                    }
                }
                for (unsigned int base = 0; base < shared_dim; base += BLOCK_SIZE) {
load:
                    for (int i = 0; i < BLOCK_SIZE; i++) {
                        for (int j = 0; j < BLOCK_SIZE; j++) {
                            va_buffer[i][j] = matrix_a[(row + i) * shared_dim + (base + j)];
                            vb_buffer[i][j] = matrix_b[(base + i) * cols_b + (col + j)];
                        }
                    }
                    matmul_block(va_buffer, vb_buffer, vc_buffer);
                }
store:
                for (int i = 0; i < BLOCK_SIZE; i++) {
                    for (int j = 0; j < BLOCK_SIZE; j++) {
                        results[(row + i) * cols_b + (col + j)] = (int8_t)vc_buffer[i][j];
                    }
                }
            }
        }
    }
}
