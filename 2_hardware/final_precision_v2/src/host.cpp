// Host program for hardware emulation of the dual-mode kernel.
//
//   ./host <xclbin>
//       synthetic 16x32x16 test in both modes
//   ./host <xclbin> <layer_tests dir> <schedule.json> [rows=8] [cols=8]
//       real UNet layer data. For each (layer, bucket) the activation bit-width is looked up in the
//       Track A bit table and sets the kernel's mode input (4 bits -> mode 1, packed; 8 bits -> mode 0).
//       A slice of the layer is run: the first <rows> activation rows, the full shared dimension K,
//       and the first <cols> output channels, so every output is a complete dot product of the real layer.
//       The 32-bit results are compared exactly with the integer reference.
#include "xcl2.hpp"
#include "layer_io.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

typedef std::vector<int8_t, aligned_allocator<int8_t>> ByteVec;
typedef std::vector<int32_t, aligned_allocator<int32_t>> WordVec;

static cl::Context context;
static cl::CommandQueue q;
static cl::Kernel krnl_matmul;

// One kernel call. a_dev is already in the layout the mode expects. Returns the number of mismatches.
static long run_kernel(const ByteVec &a_dev, const ByteVec &b_dev, const std::vector<int32_t> &ref,
                       unsigned int rows, unsigned int K, unsigned int cols, unsigned int mode) {
    cl_int err;
    WordVec hw(rows * cols, 0);
    OCL_CHECK(err, cl::Buffer buf_a(context, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY, a_dev.size(), (void *)a_dev.data(), &err));
    OCL_CHECK(err, cl::Buffer buf_b(context, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY, b_dev.size(), (void *)b_dev.data(), &err));
    OCL_CHECK(err, cl::Buffer buf_c(context, CL_MEM_USE_HOST_PTR | CL_MEM_WRITE_ONLY, hw.size() * sizeof(int32_t), hw.data(), &err));
    OCL_CHECK(err, err = krnl_matmul.setArg(0, buf_a));
    OCL_CHECK(err, err = krnl_matmul.setArg(1, buf_b));
    OCL_CHECK(err, err = krnl_matmul.setArg(2, buf_c));
    OCL_CHECK(err, err = krnl_matmul.setArg(3, rows));
    OCL_CHECK(err, err = krnl_matmul.setArg(4, K));
    OCL_CHECK(err, err = krnl_matmul.setArg(5, cols));
    OCL_CHECK(err, err = krnl_matmul.setArg(6, mode));
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buf_a, buf_b}, 0 /* from host */));
    OCL_CHECK(err, err = q.enqueueTask(krnl_matmul));
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buf_c}, CL_MIGRATE_MEM_OBJECT_HOST));
    q.finish();
    long mism = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (hw[i] != ref[i]) {
            if (mism < 5) std::cout << "  mismatch at " << i << ": " << hw[i] << " != " << ref[i] << std::endl;
            mism++;
        }
    }
    return mism;
}

// Slice (first rows x all K x first cols), pack if mode 1, run, compare.
static long run_slice(const std::vector<int8_t> &A, const std::vector<int8_t> &B, int K, int N,
                      unsigned int rows, unsigned int cols, unsigned int mode) {
    std::vector<int8_t> a(A.begin(), A.begin() + (size_t)rows * K), b((size_t)K * cols);
    for (int k = 0; k < K; k++) for (unsigned int c = 0; c < cols; c++) b[(size_t)k * cols + c] = B[(size_t)k * N + c];
    std::vector<int32_t> ref = int_reference(a, b, rows, K, cols);
    std::vector<int8_t> a_packed = mode ? pack4(a) : a;
    ByteVec a_dev(a_packed.begin(), a_packed.end()), b_dev(b.begin(), b.end());
    return run_kernel(a_dev, b_dev, ref, rows, K, cols, mode);
}

int main(int argc, char **argv) {
    if (argc != 2 && (argc < 4 || argc > 6)) {   // 6 args also covers --one
        std::cout << "Usage: " << argv[0] << " <XCLBIN File> [<layer_tests dir> <schedule.json> [rows] [cols]]" << std::endl;
        return EXIT_FAILURE;
    }
    std::string binaryFile = argv[1];

    cl_int err;
    auto devices = xcl::get_xil_devices();
    auto fileBuf = xcl::read_binary_file(binaryFile);
    cl::Program::Binaries bins{{fileBuf.data(), fileBuf.size()}};
    int valid_device = 0;
    for (unsigned int i = 0; i < devices.size(); i++) {
        auto device = devices[i];
        OCL_CHECK(err, context = cl::Context(device, NULL, NULL, NULL, &err));
        OCL_CHECK(err, q = cl::CommandQueue(context, {device}, CL_QUEUE_PROFILING_ENABLE, &err));
        std::cout << "Trying to program device[" << i << "]: " << device.getInfo<CL_DEVICE_NAME>() << std::endl;
        cl::Program program(context, {device}, bins, NULL, &err);
        if (err != CL_SUCCESS) {
            std::cout << "Failed to program device[" << i << "] with xclbin file!\n";
        } else {
            std::cout << "Device[" << i << "]: program successful!\n";
            OCL_CHECK(err, krnl_matmul = cl::Kernel(program, "matmul", &err));
            valid_device++;
            break;
        }
    }
    if (valid_device == 0) { std::cout << "Failed to program any device found, exit!\n"; exit(EXIT_FAILURE); }

    bool all = true;
    if (argc == 6 && std::string(argv[2]) == "--one") {
        // Timing run: ./host <xclbin> --one <rows> <K> <cols>  with MODE taken from env var MATMUL_MODE (default 0).
        // One kernel call on synthetic data, so the emulator's profile summary gives the device time of exactly this call.
        const int R = atoi(argv[3]), K = atoi(argv[4]), C = atoi(argv[5]);
        const unsigned int mode = getenv("MATMUL_MODE") ? atoi(getenv("MATMUL_MODE")) : 0;
        std::vector<int8_t> A(R * K), B(K * C);
        for (int i = 0; i < R * K; i++) { int v = (i * 37 + 11) % 256 - 128; A[i] = (int8_t)(mode ? ((v & 15) - 8) : v); }
        for (int i = 0; i < K * C; i++) B[i] = (int8_t)((i * 53 + 7) % 256 - 128);
        long mism = run_slice(A, B, K, C, R, C, mode);
        printf("one %dx%dx%d  mode %u  mismatches %ld  %s\n", R, K, C, mode, mism, mism ? "FAIL" : "PASS");
        all = mism == 0;
    } else if (argc == 2) {
        // Synthetic data, both modes
        const int R = 16, K = 32, C = 16;
        for (unsigned int mode = 0; mode < 2; mode++) {
            std::vector<int8_t> A(R * K), B(K * C);
            for (int i = 0; i < R * K; i++) { int v = (i * 37 + 11) % 256 - 128; A[i] = (int8_t)(mode ? ((v & 15) - 8) : v); }
            for (int i = 0; i < K * C; i++) B[i] = (int8_t)((i * 53 + 7) % 256 - 128);
            long mism = run_slice(A, B, K, C, R, C, mode);
            printf("synthetic %dx%dx%d  mode %u (%s)  mismatches %ld  %s\n", R, K, C, mode, mode ? "8x4 packed" : "8x8", mism, mism ? "FAIL" : "PASS");
            all = all && mism == 0;
        }
    } else {
        const std::string root = argv[2], sched = slurp(argv[3]);
        const unsigned int rows = (argc > 4) ? atoi(argv[4]) : 8, cols = (argc > 5) ? atoi(argv[5]) : 8;
        const char *layers[] = {"down_blocks.0.resnets.0.conv1", "up_blocks.3.resnets.0.conv1", "down_blocks.1.attentions.1.to_v"};
        const int buckets[] = {0, 8};
        printf("schedule: %s\n", argv[3]);
        printf("%-34s %6s %10s %-12s %14s %10s  %s\n", "layer", "bucket", "table bits", "kernel mode", "rows x K x cols", "mismatches", "result");
        for (const char *layer : layers)
            for (int b : buckets) {
                const int bits = schedule_bits(sched, layer, b);
                const unsigned int mode = (bits == 4);          // the bit table drives the mode input
                LayerCase c = load_case(case_dir(root, layer, b, bits));
                long mism = run_slice(c.A, c.B, c.K, c.N, rows, cols, mode);
                char dims[40]; snprintf(dims, sizeof dims, "%ux%dx%u", rows, c.K, cols);
                printf("%-34s %6d %10d %-12s %14s %10ld  %s\n", layer, b, bits, mode ? "1 (8x4)" : "0 (8x8)", dims, mism, mism ? "FAIL" : "PASS");
                fflush(stdout);
                all = all && mism == 0;
            }
    }
    std::cout << "TEST " << (all ? "PASSED" : "FAILED") << std::endl;
    return all ? EXIT_SUCCESS : EXIT_FAILURE;
}
