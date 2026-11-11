// gpu_probe.cu - measures FP64 FMA throughput, D2D copy bandwidth, empty-kernel
// launch overhead on the local CUDA device. Used to decide whether a GPU
// scoring kernel is worthwhile for the LVS/val engine (byte-identical double
// arithmetic protocol). Print-only; no side effects.
#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA-ERR %s @%d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

__global__ void fp64_bench(double* out, int iters) {
    double a = threadIdx.x * 1.000000001;
    double b = blockIdx.x * 0.999999999;
    double c = 1.0000000001;
    for (int i = 0; i < iters; ++i) {
        a = __fma_rn(a, c, b);   // never contracted differently; rn like CPU default
        b = __fma_rn(b, c, a);
    }
    if (a + b == 12345.6789) *out = a;  // keep optimizer honest
}

__global__ void empty_kernel() {}

int main() {
    int dev = 0;
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    int clockKHz = 0, memKHz = 0;
    CK(cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, dev));
    CK(cudaDeviceGetAttribute(&memKHz, cudaDevAttrMemoryClockRate, dev));
    printf("name=%s cc=%d.%d SMs=%d clockMHz=%d memClockMHz=%d busWidth=%d\n",
           p.name, p.major, p.minor, p.multiProcessorCount,
           clockKHz / 1000, memKHz / 1000, p.memoryBusWidth);

    double* dummy;
    CK(cudaMalloc(&dummy, sizeof(double)));

    // 1) FP64 FMA throughput: 2048 blocks x 256 threads x 100k iterations x 2 FMA
    int iters = 100000;
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    CK(cudaEventRecord(t0));
    fp64_bench<<<2048, 256>>>(dummy, iters);
    CK(cudaGetLastError());
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, t0, t1));
    double flops = 2.0 * 2048 * 256 * (double)iters * 2.0 / (ms / 1000.0);
    printf("fp64_fma_gflops=%.1f (time_ms=%.1f)\n", flops / 1e9, ms);

    // 2) D2D copy bandwidth (0.5 GiB between two distinct buffers)
    size_t half = 1ull << 29;
    double* src; double* dst;
    CK(cudaMalloc(&src, half)); CK(cudaMalloc(&dst, half));
    CK(cudaEventRecord(t0));
    CK(cudaMemcpy(dst, src, half, cudaMemcpyDeviceToDevice));
    CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
    CK(cudaEventElapsedTime(&ms, t0, t1));
    printf("d2d_copy_gbps=%.1f (0.5GiB read+write in %.2f ms)\n",
           2.0 * half / (ms / 1000.0) / 1e9, ms);
    cudaFree(src); cudaFree(dst);

    // 3) empty kernel launch overhead
    CK(cudaEventRecord(t0));
    for (int i = 0; i < 1000; ++i) empty_kernel<<<1, 32>>>();
    CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
    CK(cudaEventElapsedTime(&ms, t0, t1));
    printf("launch_overhead_us=%.1f per kernel (1000 launches in %.1f ms)\n",
           ms * 1000.0 / 1000.0, ms);

    cudaFree(dummy);
    return 0;
}
