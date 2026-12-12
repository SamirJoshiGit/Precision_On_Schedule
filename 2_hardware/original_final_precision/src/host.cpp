#include "xcl2.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

// TODO (1): Define the sizes of the matrices
#define ROWS_A 32
#define SHARED_DIM 32
#define COLS_B 32
int main(int argc, char **argv) {

    //Argument processing
    if (argc < 2 || argc > 3) {
        std::cout << "Usage: " << argv[0] << " <XCLBIN File> [mode 0=8x8, 1=8x4]" << std::endl;
        return EXIT_FAILURE;
    }
    std::string binaryFile = argv[1];
    unsigned int mode = (argc == 3) ? (unsigned int)atoi(argv[2]) : 0;

    //Setup our opencl context
    cl_int err;
    cl::Context context;
    cl::CommandQueue q;

    //Create a kernel object
    cl::Kernel krnl_matmul;


    // Allocate Memory in Host Memory
    // We want an aligned allocator for these matrices so that opencl can use them directly

    //TODO (2): Define sizes of the matrices on the SW side
    std::vector<int8_t, aligned_allocator<int8_t>> matrix_a(ROWS_A * SHARED_DIM);
    std::vector<int8_t, aligned_allocator<int8_t>> matrix_b(SHARED_DIM * COLS_B);
    std::vector<int8_t, aligned_allocator<int8_t>> hw_results(ROWS_A * COLS_B);
    std::vector<int8_t, aligned_allocator<int8_t>> sw_results(ROWS_A * COLS_B);

    //TODO (3): Define the sizes of the Transfers to / from the accelerator
    size_t a_to_accel_bytes = sizeof(int8_t) * ROWS_A * SHARED_DIM;
    size_t b_to_accel_bytes = sizeof(int8_t) * SHARED_DIM * COLS_B;
    size_t block_from_accel_bytes = sizeof(int8_t) * ROWS_A * COLS_B;

    //TODO (4): Generate some data to test with
    //Can do random or just asymmetrical
    for (int i = 0; i < ROWS_A; i++) {
        for (int k = 0; k < SHARED_DIM; k++) {
            matrix_a[i * SHARED_DIM + k] = (i + k) % 5 - 2;
        }
    }

    for (int k = 0; k < SHARED_DIM; k++) {
        for (int j = 0; j < COLS_B; j++) {
            matrix_b[k * COLS_B + j] = (k + 2 * j) % 5 - 2;
        }
    }

    //Clear the results
    std::fill(hw_results.begin(), hw_results.end(), 0);
    std::fill(sw_results.begin(), sw_results.end(), 0);

    //TODO (5): Produce golden data
    for (int i = 0; i < ROWS_A; i++) {
        for (int j = 0; j < COLS_B; j++) {
            int32_t sum = 0;

            for (int k = 0; k < SHARED_DIM; k++) {
                sum += (int32_t)matrix_a[i * SHARED_DIM + k] *
                       matrix_b[k * COLS_B + j];
            }

            sw_results[i * COLS_B + j] = (int8_t)sum;
        }
    }



    // OPENCL HOST CODE AREA START
    // get_xil_devices() is a utility API which will find the xilinx
    // platforms and will return list of devices connected to Xilinx platform
    auto devices = xcl::get_xil_devices();

    // read_binary_file() is a utility API which will load the binaryFile
    // and will return the pointer to file buffer.
    auto fileBuf = xcl::read_binary_file(binaryFile);
    cl::Program::Binaries bins{{fileBuf.data(), fileBuf.size()}};

    int valid_device = 0;
    for (unsigned int i = 0; i < devices.size(); i++) {
        auto device = devices[i];

        // Creating Context and Command Queue for selected Device
        OCL_CHECK(err, context = cl::Context(device, NULL, NULL, NULL, &err));
        OCL_CHECK(err,
                  q = cl::CommandQueue(
                      context, {device}, CL_QUEUE_PROFILING_ENABLE, &err));

        std::cout << "Trying to program device[" << i
                  << "]: " << device.getInfo<CL_DEVICE_NAME>() << std::endl;

        OCL_CHECK(err,
                  cl::Program program(context, {device}, bins, NULL, &err));

        if (err != CL_SUCCESS) {
            std::cout << "Failed to program device[" << i
                      << "] with xclbin file!\n";
        } else {
            std::cout << "Device[" << i << "]: program successful!\n";

            //TODO (6): Get the kernel out of the built hardware
            //This magic string needs to match the name of the kernel we wrote
            OCL_CHECK(err, krnl_matmul = cl::Kernel(program, "matmul", &err));

            valid_device++;
            break; // we break because we found a valid device
        }
    }

    if (valid_device == 0) {
        std::cout << "Failed to program any device found, exit!\n";
        exit(EXIT_FAILURE);
    }

    // Allocate Buffer in Global Memory
    // Buffers are allocated using CL_MEM_USE_HOST_PTR for efficient memory and
    // Device-to-host communication
    OCL_CHECK(err,
              cl::Buffer buffer_mat_a(context,
                                     CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY,
                                     a_to_accel_bytes,
                                     matrix_a.data(),
                                     &err));

    OCL_CHECK(err,
              cl::Buffer buffer_mat_b(context,
                                     CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY,
                                     b_to_accel_bytes,
                                     matrix_b.data(),
                                     &err));

    OCL_CHECK(err,
              cl::Buffer buffer_hw_results(context,
                                          CL_MEM_USE_HOST_PTR | CL_MEM_WRITE_ONLY,
                                          block_from_accel_bytes,
                                          hw_results.data(),
                                          &err));


    //TODO (7): Set the arguments
    OCL_CHECK(err, err = krnl_matmul.setArg(0, buffer_mat_a));
    OCL_CHECK(err, err = krnl_matmul.setArg(1, buffer_mat_b));
    OCL_CHECK(err, err = krnl_matmul.setArg(2, buffer_hw_results));
    OCL_CHECK(err, err = krnl_matmul.setArg(3, (unsigned int)ROWS_A));
    OCL_CHECK(err, err = krnl_matmul.setArg(4, (unsigned int)SHARED_DIM));
    OCL_CHECK(err, err = krnl_matmul.setArg(5, (unsigned int)COLS_B));
    OCL_CHECK(err, err = krnl_matmul.setArg(6, mode));

    // Copy input data to device global memory
    OCL_CHECK(err,
              err = q.enqueueMigrateMemObjects({buffer_mat_a, buffer_mat_b},
                                               0 /* 0 means from host*/));

    // Launch the Kernel
    // For HLS kernels global and local size is always (1,1,1). So, it is recommended
    // to always use enqueueTask() for invoking HLS kernel
    OCL_CHECK(err, err = q.enqueueTask(krnl_matmul));

    // Copy Result from Device Global Memory to Host Local Memory
    OCL_CHECK(err,
              err = q.enqueueMigrateMemObjects({buffer_hw_results},
                                               CL_MIGRATE_MEM_OBJECT_HOST));
    q.finish();
    // OPENCL HOST CODE AREA END

    // Compare the results of the Device to the simulation
    bool match = true;

    for (int i = 0; i < ROWS_A; i++) {
        for (int j = 0; j < COLS_B; j++) {
            int index = i * COLS_B + j;

            if (hw_results[index] != sw_results[index]) {
                std::cout << "Error: Result mismatch at C["
                          << i << "][" << j << "]" << std::endl;
                std::cout << (int)hw_results[index]
                          << " != " << (int)sw_results[index] << std::endl;
                match = false;
            }
        }
    }

    std::cout << "Mode: " << (mode == 0 ? "8x8" : "8x4") << std::endl;
    std::cout << "TEST " << (match ? "PASSED" : "FAILED") << std::endl;

    return (match ? EXIT_SUCCESS : EXIT_FAILURE);
}
