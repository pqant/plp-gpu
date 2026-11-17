// gpu_probe_ff.cu - measures FP32-based exact double emulation (float-float /
// "FF" arithmetic: each double split into a hi/lo float pair, operations built
// from IEEE-correct single-precision intrinsics __fadd_rn/__fmul_rn/__fmaf_rn)
// on the local CUDA device. Motivated by cp-223: native FP64 FMA ceiling on
// GB10 measured at 180 GFLOP/s (below the 20-core Grace aggregate), so a
// byte-identical scoring kernel on native FP64 is dead. FF emulation runs on
// the FP32 pipes instead; it is EXACT (bit-identical to IEEE double) whenever
// every intermediate value fits the 48-bit FF mantissa - true for our integer
// box dimensions and their products/sums below 2^48. Print-only; no side
// effects. Gate semantics: if ff_fma_gflops gives a large margin over the CPU
// aggregate AND exactness passes on integer data, a kernel-design phase is
// justified; otherwise the GPU plan closes.
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA-ERR %s @%d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

struct FF { float hi, lo; };

__device__ __forceinline__ FF ff_norm(float h, float l) {
    // quick-two-sum normalization (valid when |h| >= |l|, guaranteed by TwoProd/TwoSum)
    float s = __fadd_rn(h, l);
    float e = __fsub_rn(l, __fsub_rn(s, h));
    FF r; r.hi = s; r.lo = e;
    return r;
}

__host__ __device__ __forceinline__ FF ff_split(double d) {
    FF r; r.hi = (float)d; r.lo = (float)(d - (double)r.hi); return r;
}

// exact product of two FF values (TwoProd via FMA + lo-term accumulation)
__device__ __forceinline__ FF ff_mul(FF a, FF b) {
    float p = __fmul_rn(a.hi, b.hi);
    float e = __fmaf_rn(a.hi, b.hi, -p);
    e = __fmaf_rn(a.hi, b.lo, e);
    e = __fmaf_rn(a.lo, b.hi, e);
    return ff_norm(p, e);
}

// exact sum of two FF values (Knuth two-sum + lo-term accumulation)
__device__ __forceinline__ FF ff_add(FF a, FF b) {
    float s = __fadd_rn(a.hi, b.hi);
    float v = __fsub_rn(s, a.hi);
    float e = __fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, v)), __fsub_rn(b.hi, v));
    e = __fadd_rn(e, __fadd_rn(a.lo, b.lo));
    return ff_norm(s, e);
}

__host__ __device__ __forceinline__ double ff_to_double(FF a) { return (double)a.hi + (double)a.lo; }

// dependent FF chain mirroring the scoring loop shape: a = a*c + b per iteration
__global__ void ff_bench(FF* out, FF c, FF b, int iters) {
    FF a = ff_split((double)(threadIdx.x % 1000 + 1) * 100003.0 + (double)(blockIdx.x % 97));
    for (int i = 0; i < iters; ++i) {
        a = ff_add(ff_mul(a, c), b);
    }
    if (a.hi == 12345.0f && a.lo == -12345.0f) *out = a;  // keep optimizer honest
}

// exactness gate: N integer pairs, each product < 2^48 so FF is exact; compare
// GPU FF fold against an exact CPU integer (uint64) reference.
__global__ void ff_exact(FF* out, const double* data, int n) {
    FF acc; acc.hi = 0.0f; acc.lo = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        FF v = ff_split(data[i]);
        acc = ff_add(acc, ff_mul(v, v));  // sum of squares, integers < 2^24 -> products < 2^48
    }
    // per-block fold via shared is overkill for a probe: write per-thread pairs
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

int main() {
    int dev = 0;
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    printf("name=%s cc=%d.%d SMs=%d\n", p.name, p.major, p.minor, p.multiProcessorCount);

    // 1) exactness gate: 4M integer squares summed per thread-chain is overkill;
    // use 1M values, one grid, per-thread partials folded on host in uint64.
    const int N = 1 << 20;
    double* hdata = new double[N];
    for (int i = 0; i < N; ++i) hdata[i] = (double)((i * 2654435761u) % 1000000u);  // ints < 2^24
    uint64_t ref = 0;
    for (int i = 0; i < N; ++i) { uint64_t v = (uint64_t)hdata[i]; ref += v * v; }

    double* ddata; FF* dacc;
    CK(cudaMalloc(&ddata, N * sizeof(double)));
    int blocks = 1024, threads = 256;
    CK(cudaMalloc(&dacc, blocks * threads * sizeof(FF)));
    CK(cudaMemcpy(ddata, hdata, N * sizeof(double), cudaMemcpyHostToDevice));
    ff_exact<<<blocks, threads>>>(dacc, ddata, N);
    CK(cudaGetLastError());
    FF* hacc = new FF[blocks * threads];
    CK(cudaMemcpy(hacc, dacc, blocks * threads * sizeof(FF), cudaMemcpyDeviceToHost));
    uint64_t g = 0; bool ints = true;
    for (int i = 0; i < blocks * threads; ++i) {
        double d = ff_to_double(hacc[i]);
        if (d != floor(d)) ints = false;
        g += (uint64_t)d;
    }
    printf("exactness=%s (gpu=%llu cpu=%llu int-valued=%s)\n",
           (ints && g == ref) ? "PASS" : "FAIL",
           (unsigned long long)g, (unsigned long long)ref, ints ? "yes" : "no");

    // 2) FF throughput: 2048 blocks x 256 threads x 100k iterations, each
    // iteration = one FF-mul + one FF-add ~= one double FMA-equivalent (2 flops).
    int iters = 100000;
    FF c = ff_split(1.000000001); FF b = ff_split(0.999999999);
    FF* dout;
    CK(cudaMalloc(&dout, sizeof(FF)));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    CK(cudaEventRecord(t0));
    ff_bench<<<2048, 256>>>(dout, c, b, iters);
    CK(cudaGetLastError());
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, t0, t1));
    double flops = 2.0 * 2048 * 256 * (double)iters * 2.0 / (ms / 1000.0);
    printf("ff_fma_gflops_equiv=%.1f (time_ms=%.1f)\n", flops / 1e9, ms);

    cudaFree(ddata); cudaFree(dacc); cudaFree(dout);
    delete[] hdata; delete[] hacc;
    return 0;
}
