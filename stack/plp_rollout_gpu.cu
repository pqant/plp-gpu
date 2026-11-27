// plp_rollout_gpu.cu - V2 Parca 2+3: GPU evaluation of v2 leaf rollouts.
//
// eval():  one CUDA thread evaluates one leaf with plpcore::core_eval_leaf -
//          the SAME source the CPU build runs for --v2-eval core / core-check
//          (shared header plp_rollout_core.h).
// evalw(): (Parca 3) one WARP evaluates one leaf with plpwarp::w_eval_leaf -
//          the SAME source the CPU build emulates for --v2-eval warp /
//          warp-check (plp_rollout_warp.h). 32 lanes split the support scans
//          and the metric loops; results are bit-identical to eval().
// This file only moves data and launches; it contains no search logic.
//
// Build (Spark, GB10 sm_121):
//   nvcc -O3 -std=c++17 -arch=sm_121 --fmad=false -Xcompiler -ffp-contract=off \
//        -c stack/plp_rollout_gpu.cu -o plp_rollout_gpu.o
//   g++ -O3 -std=c++17 -ffp-contract=off -DPLP_GPU stack/plp_stack_v2.cpp \
//        plp_rollout_gpu.o -L/usr/local/cuda/lib64 -lcudart -o plp_stack_v2_gpu
// NEVER --fmad=true / -use_fast_math: init() runs a device FMA guard and
// refuses to start if device multiply-add contraction is active.
//
// Failure policy: every CUDA error, scratch overflow or per-leaf core error
// returns non-zero with a message; the engine then exits (no CPU fallback).
// Scratch: leaves are evaluated in chunks bounded by PLP_GPU_SCRATCH_MB
// (default 8192); results are bit-identical to a single launch.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <cstdlib>
#include "plp_rollout_core.h"
#include "plp_rollout_warp.h"

using namespace plpcore;

namespace {

__global__ void k_fma_guard(const double* in, double* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = in[0] * in[1] + in[2];                      // contractible if --fmad=true
        out[1] = __dadd_rn(__dmul_rn(in[0], in[1]), in[2]);  // never fused
    }
}

struct Lay {   // per-thread scratch layout (bytes)
    size_t o_fast, o_stk, o_bres, o_out, o_pool, stride;
};
__host__ __device__ inline size_t al16(size_t x) { return (x + 15) & ~(size_t)15; }

__global__ void k_eval(CList L, CCfg C, CRoot R,
                       const uint64_t* __restrict__ keys, const unsigned* __restrict__ off,
                       const int* __restrict__ nops, const COp* __restrict__ ops, int nleaves,
                       char* scratch, Lay lay, int cap_np, int cap_stk, int cap_list,
                       long long* vc, double* rc, int* errv) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nleaves) return;
    char* base = scratch + (size_t)tid * lay.stride;
    CState s;
    s.placed = reinterpret_cast<CPlaced*>(base);
    s.fast = reinterpret_cast<CFast*>(base + lay.o_fast);
    s.np = 0; s.cap_np = cap_np;
    s.stk = reinterpret_cast<CRS*>(base + lay.o_stk);
    s.nstk = 0; s.cap_stk = cap_stk;
    s.bres = reinterpret_cast<int*>(base + lay.o_bres);
    s.v = 0;
    s.out = reinterpret_cast<int*>(base + lay.o_out);
    s.pool = reinterpret_cast<int*>(base + lay.o_pool);
    s.cap_list = cap_list;
    long long v = 0; double r = -1.0;
    const int e = core_eval_leaf(L, C, R, ops + off[tid], nops[tid], keys[tid], s, &v, &r);
    vc[tid] = v; rc[tid] = r; errv[tid] = e;
}

// One warp per leaf (Parca 3). blockDim.x must be a multiple of 32; every
// lane of a warp takes the same leaf, so the early return is warp-uniform.
__global__ void k_evalw(CList L, CCfg C, CRoot R,
                        const uint64_t* __restrict__ keys, const unsigned* __restrict__ off,
                        const int* __restrict__ nops, const COp* __restrict__ ops, int nleaves,
                        char* scratch, Lay lay, int cap_np, int cap_stk, int cap_list,
                        long long* vc, double* rc, int* errv) {
    const long long gt = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int leaf = (int)(gt >> 5);
    if (leaf >= nleaves) return;
    char* base = scratch + (size_t)leaf * lay.stride;
    CState s;
    s.placed = reinterpret_cast<CPlaced*>(base);
    s.fast = reinterpret_cast<CFast*>(base + lay.o_fast);
    s.np = 0; s.cap_np = cap_np;
    s.stk = reinterpret_cast<CRS*>(base + lay.o_stk);
    s.nstk = 0; s.cap_stk = cap_stk;
    s.bres = reinterpret_cast<int*>(base + lay.o_bres);
    s.v = 0;
    s.out = reinterpret_cast<int*>(base + lay.o_out);
    s.pool = reinterpret_cast<int*>(base + lay.o_pool);
    s.cap_list = cap_list;
    long long v = 0; double r = -1.0;
    const int e = plpwarp::w_eval_leaf(L, C, R, ops + off[leaf], nops[leaf], keys[leaf], s, &v, &r);
    if ((threadIdx.x & 31u) == 0) { vc[leaf] = v; rc[leaf] = r; errv[leaf] = e; }
}

struct Buf {
    void* p = nullptr; size_t cap = 0;
};
cudaError_t ensure(Buf& b, size_t bytes) {
    if (bytes == 0) bytes = 16;
    if (bytes <= b.cap) return cudaSuccess;
    if (b.p) { cudaFree(b.p); b.p = nullptr; b.cap = 0; }
    cudaError_t e = cudaMalloc(&b.p, bytes);
    if (e == cudaSuccess) b.cap = bytes;
    return e;
}

// Device scratch budget for one eval call. Leaves are independent and each
// leaf owns its own scratch slot, so evaluating them in chunks is
// bit-identical to one launch; the budget only bounds device memory.
// Override with PLP_GPU_SCRATCH_MB (default 8192, minimum 64).
size_t scratch_budget_bytes() {
    static size_t b = 0;
    if (b == 0) {
        unsigned long long mb = 8192ULL;
        if (const char* s = std::getenv("PLP_GPU_SCRATCH_MB")) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(s, &end, 10);
            if (end != s && v >= 64ULL) mb = v;
        }
        b = (size_t)mb << 20;
    }
    return b;
}

struct GState {
    bool inited = false;
    const void* ident = nullptr; int n = 0;
    Buf mx, my, mz, x2, y2, vol, co, ct, cc, bo, box, spr, smx, smy, smz;
    CList dev;
    Buf rp, rf, rs, rb, keys, offs, nops, ops, vc, rc, err, scratch;
    long long calls = 0, leaves = 0; double ms = 0.0;
    long long wcalls = 0, wleaves = 0; double wms = 0.0;
} g;

void stats_exit() {
    if (g.calls)
        std::fprintf(stderr, "[v2gpu] calls=%lld leaves=%lld gpu_ms=%.1f\n",
                     g.calls, g.leaves, g.ms);
    if (g.wcalls)
        std::fprintf(stderr, "[v2gpu] warp calls=%lld leaves=%lld gpu_ms=%.1f\n",
                     g.wcalls, g.wleaves, g.wms);
}

#define GCK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
    std::snprintf(msg, msglen, "%s @%s:%d (%s)", cudaGetErrorString(_e), __FILE__, __LINE__, #call); \
    return 1; } } while (0)

template <class T>
cudaError_t up(Buf& b, const T* h, size_t count) {
    cudaError_t e = ensure(b, count * sizeof(T));
    if (e != cudaSuccess) return e;
    if (count) e = cudaMemcpy(b.p, h, count * sizeof(T), cudaMemcpyHostToDevice);
    return e;
}

int eval_impl(bool warp, const CCfg& C, const CRoot& R, int cap_np, int cap_stk, int cap_list,
              const uint64_t* keys, const unsigned* off, const int* nops, int nleaves,
              const COp* ops, unsigned nops_total, long long* vc, double* rc,
              char* msg, size_t msglen);

}  // namespace

namespace plpgpu {

int init(char* msg, size_t msglen) {
    if (g.inited) { std::snprintf(msg, msglen, "already initialised"); return 0; }
    cudaError_t fe = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    if (fe != cudaSuccess && fe != cudaErrorSetOnActiveProcess) GCK(fe);
    (void)cudaGetLastError();
    int dev = 0;
    GCK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    GCK(cudaGetDeviceProperties(&prop, dev));
    // Device FMA guard (same constants as the host guard in main()).
    const double hin[3] = {1.0 + 0x1p-30, 1.0 - 0x1p-30, -1.0};
    double hout[2] = {0.0, 0.0};
    double* din = nullptr; double* dout = nullptr;
    GCK(cudaMalloc(&din, sizeof hin));
    GCK(cudaMalloc(&dout, sizeof hout));
    GCK(cudaMemcpy(din, hin, sizeof hin, cudaMemcpyHostToDevice));
    k_fma_guard<<<1, 1>>>(din, dout);
    GCK(cudaGetLastError());
    GCK(cudaDeviceSynchronize());
    GCK(cudaMemcpy(hout, dout, sizeof hout, cudaMemcpyDeviceToHost));
    cudaFree(din); cudaFree(dout);
    if (std::memcmp(&hout[0], &hout[1], sizeof(double)) != 0) {
        std::snprintf(msg, msglen, "device FMA contraction is active (built without --fmad=false)");
        return 1;
    }
    g.inited = true;
    std::atexit(stats_exit);
    std::snprintf(msg, msglen, "device %s cc %d.%d SMs %d fma_guard=ok",
                  prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    return 0;
}

int set_list(const void* ident, const CList& h, unsigned npairs, unsigned nbox,
             char* msg, size_t msglen) {
    if (!g.inited) { std::snprintf(msg, msglen, "set_list before init"); return 1; }
    if (g.ident == ident && g.n == h.n) return 0;
    const size_t n = (size_t)h.n;
    GCK(up(g.mx, h.mx, n)); GCK(up(g.my, h.my, n)); GCK(up(g.mz, h.mz, n));
    GCK(up(g.x2, h.x2, n)); GCK(up(g.y2, h.y2, n)); GCK(up(g.vol, h.vol, n));
    GCK(up(g.co, h.co, n + 1)); GCK(up(g.bo, h.bo, n + 1));
    GCK(up(g.ct, h.ct, (size_t)npairs)); GCK(up(g.cc, h.cc, (size_t)npairs));
    GCK(up(g.box, h.box, (size_t)nbox));
    GCK(up(g.spr, h.spr, n));
    GCK(up(g.smx, h.smx, n + 1)); GCK(up(g.smy, h.smy, n + 1)); GCK(up(g.smz, h.smz, n + 1));
    CList& d = g.dev;
    d.n = h.n; d.vol_sorted = h.vol_sorted;
    d.mx = (const int*)g.mx.p; d.my = (const int*)g.my.p; d.mz = (const int*)g.mz.p;
    d.x2 = (const int*)g.x2.p; d.y2 = (const int*)g.y2.p; d.vol = (const long long*)g.vol.p;
    d.co = (const unsigned*)g.co.p; d.ct = (const int*)g.ct.p; d.cc = (const int*)g.cc.p;
    d.bo = (const unsigned*)g.bo.p; d.box = (const CBox*)g.box.p; d.spr = (const double*)g.spr.p;
    d.smx = (const int*)g.smx.p; d.smy = (const int*)g.smy.p; d.smz = (const int*)g.smz.p;
    g.ident = ident; g.n = h.n;
    return 0;
}

int eval(const CCfg& C, const CRoot& R, int cap_np, int cap_stk, int cap_list,
         const uint64_t* keys, const unsigned* off, const int* nops, int nleaves,
         const COp* ops, unsigned nops_total, long long* vc, double* rc,
         char* msg, size_t msglen) {
    return eval_impl(false, C, R, cap_np, cap_stk, cap_list, keys, off, nops, nleaves,
                     ops, nops_total, vc, rc, msg, msglen);
}

int evalw(const CCfg& C, const CRoot& R, int cap_np, int cap_stk, int cap_list,
          const uint64_t* keys, const unsigned* off, const int* nops, int nleaves,
          const COp* ops, unsigned nops_total, long long* vc, double* rc,
          char* msg, size_t msglen) {
    return eval_impl(true, C, R, cap_np, cap_stk, cap_list, keys, off, nops, nleaves,
                     ops, nops_total, vc, rc, msg, msglen);
}

}  // namespace plpgpu

namespace {

int eval_impl(bool warp, const CCfg& C, const CRoot& R, int cap_np, int cap_stk, int cap_list,
              const uint64_t* keys, const unsigned* off, const int* nops, int nleaves,
              const COp* ops, unsigned nops_total, long long* vc, double* rc,
              char* msg, size_t msglen) {
    if (!g.inited || g.ident == nullptr) { std::snprintf(msg, msglen, "eval before init/set_list"); return 1; }
    if (nleaves <= 0) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    // phase root
    GCK(up(g.rp, R.placed, (size_t)R.np));
    GCK(up(g.rf, R.fast, (size_t)R.np));
    GCK(up(g.rs, R.stk, (size_t)R.nstk));
    GCK(up(g.rb, R.bres, (size_t)C.ntypes));
    CRoot dr;
    dr.placed = (const CPlaced*)g.rp.p; dr.fast = (const CFast*)g.rf.p; dr.np = R.np;
    dr.stk = (const CRS*)g.rs.p; dr.nstk = R.nstk;
    dr.bres = (const int*)g.rb.p; dr.v = R.v;
    // leaves
    const size_t nl = (size_t)nleaves;
    GCK(up(g.keys, keys, nl)); GCK(up(g.offs, off, nl)); GCK(up(g.nops, nops, nl));
    GCK(up(g.ops, ops, (size_t)nops_total));
    GCK(ensure(g.vc, nl * sizeof(long long)));
    GCK(ensure(g.rc, nl * sizeof(double)));
    GCK(ensure(g.err, nl * sizeof(int)));
    // scratch layout
    Lay lay;
    size_t o = (size_t)cap_np * sizeof(CPlaced);
    lay.o_fast = al16(o);  o = lay.o_fast + (size_t)cap_np * sizeof(CFast);
    lay.o_stk = al16(o);   o = lay.o_stk + (size_t)cap_stk * sizeof(CRS);
    lay.o_bres = al16(o);  o = lay.o_bres + (size_t)(C.ntypes + 1) * sizeof(int);
    lay.o_out = al16(o);   o = lay.o_out + (size_t)cap_list * sizeof(int);
    lay.o_pool = al16(o);  o = lay.o_pool + (size_t)cap_list * sizeof(int);
    lay.stride = al16(o);
    // Chunked evaluation: scratch is sized for at most `chunk` leaves instead
    // of all nl leaves (stride * nl grew without bound and ran out of memory).
    // keys/off/nops/outputs are offset per chunk; off[] holds absolute
    // offsets into ops[], so ops is passed unshifted. Same stream => chunks
    // run in order and safely reuse the scratch buffer.
    size_t chunk = scratch_budget_bytes() / lay.stride;
    if (chunk == 0) chunk = 1;
    if (chunk > nl) chunk = nl;
    {
        const cudaError_t se = ensure(g.scratch, lay.stride * chunk);
        if (se != cudaSuccess) {
            std::snprintf(msg, msglen,
                          "%s @%s:%d (scratch %zu B = stride %zu x chunk %zu; nl %zu, budget %zu B)",
                          cudaGetErrorString(se), __FILE__, __LINE__, lay.stride * chunk,
                          lay.stride, chunk, nl, scratch_budget_bytes());
            return 1;
        }
    }
    const int blk = 128;
    for (size_t s0 = 0; s0 < nl; s0 += chunk) {
        const size_t cnt = (nl - s0 < chunk) ? (nl - s0) : chunk;
        const int n = (int)cnt;
        const uint64_t* dk = (const uint64_t*)g.keys.p + s0;
        const unsigned* doff = (const unsigned*)g.offs.p + s0;
        const int* dn = (const int*)g.nops.p + s0;
        long long* dvc = (long long*)g.vc.p + s0;
        double* drc = (double*)g.rc.p + s0;
        int* derr = (int*)g.err.p + s0;
        if (!warp) {
            const int grid = (n + blk - 1) / blk;
            k_eval<<<grid, blk>>>(g.dev, C, dr, dk, doff, dn, (const COp*)g.ops.p, n,
                                  (char*)g.scratch.p, lay, cap_np, cap_stk, cap_list,
                                  dvc, drc, derr);
        } else {
            const long long threads = (long long)n * 32;
            const int grid = (int)((threads + blk - 1) / blk);
            k_evalw<<<grid, blk>>>(g.dev, C, dr, dk, doff, dn, (const COp*)g.ops.p, n,
                                   (char*)g.scratch.p, lay, cap_np, cap_stk, cap_list,
                                   dvc, drc, derr);
        }
        GCK(cudaGetLastError());
    }
    GCK(cudaDeviceSynchronize());
    GCK(cudaMemcpy(vc, g.vc.p, nl * sizeof(long long), cudaMemcpyDeviceToHost));
    GCK(cudaMemcpy(rc, g.rc.p, nl * sizeof(double), cudaMemcpyDeviceToHost));
    static int* herr = nullptr; static size_t herr_cap = 0;
    if (herr_cap < nl) { std::free(herr); herr = (int*)std::malloc(nl * sizeof(int)); herr_cap = herr ? nl : 0; }
    if (!herr) { std::snprintf(msg, msglen, "host alloc failed"); return 1; }
    GCK(cudaMemcpy(herr, g.err.p, nl * sizeof(int), cudaMemcpyDeviceToHost));
    for (size_t li = 0; li < nl; li++) {
        if (herr[li]) {
            std::snprintf(msg, msglen, "core error %d at leaf %zu/%zu", herr[li], li, nl);
            return 1;
        }
    }
    const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (warp) { g.wcalls++; g.wleaves += nleaves; g.wms += dms; }
    else      { g.calls++;  g.leaves += nleaves;  g.ms += dms; }
    return 0;
}

}  // namespace
