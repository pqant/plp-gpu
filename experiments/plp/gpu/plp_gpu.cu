// plp_gpu.cu -- CUDA build of the 3D-PLP decoder (gate 3.3, Spark GB10 sm_121).
//
// Same semantics as plp_gpu.cpp; the ONLY difference is the feasibility
// backend: CudaBackend parallelizes check_feasible_one on the GPU (one thread
// per (candidate, orientation) pair). Everything else (decoder, FSR, JSON,
// PyRng, CLI) is the shared single source plp_common.hpp. The CLI block
// below mirrors plp_gpu.cpp -- keep in sync if it changes.
//
// Parity gate: with --single-pass --eps 0 --no-theta the JSON output must be
// bit-identical to the CPython CPU reference (parity/ref_cpu/*.json),
// time_s excluded (machine-dependent).
//
// Build:  make cuda   (see gpu/Makefile)
//         nvcc -O3 -std=c++17 -arch=sm_121 --fmad=false
//              -Xcompiler -ffp-contract=off
// NEVER add -use_fast_math or any fast-math flag: bit parity requires exact
// IEEE-754 semantics (device FMA off, host contraction off).

#include "plp_common.hpp"

#include <cuda_runtime.h>

namespace {

// Device mirrors of plp::Pt (std::array<int,3>) and plp::FastBox -- identical
// standard-layout memory layout, so host vectors memcpy directly.
struct DPoint { int x, y, z; };
struct DBox   { int x, y, z, x2, y2, z2; };
static_assert(sizeof(DPoint) == 12, "layout must match std::array<int,3>");
static_assert(sizeof(DBox) == 24, "layout must match FastBox");

__device__ inline long long dminll(long long a, long long b) { return a < b ? a : b; }
__device__ inline long long dmaxll(long long a, long long b) { return a < b ? b : a; }

// Line-by-line __device__ copy of plp::check_feasible_one (plp_common.hpp):
// C2 bounds -> C3 support (integer areas, ONE correctly-rounded double
// division) -> C1 overlap. Same int/long-long casts as the host version, so
// results are bit-identical.
__device__ bool check_feasible_one_dev(int x, int y, int z, const DPoint& o,
                                       const DBox* fast, int n_fast,
                                       int L, int W, int H) {
    int w = o.x, d = o.y, h = o.z;
    if (x + w > L || y + d > W || z + h > H) return false;          // C2
    if (z > 0) {
        long long s = 0;
        for (int i = 0; i < n_fast; i++) {
            const DBox& b = fast[i];
            if (b.z2 == z) {
                long long ox = dminll((long long)x + w, (long long)b.x2)
                               - (long long)dmaxll(x, b.x);
                if (ox > 0) {
                    long long oy = dminll((long long)y + d, (long long)b.y2)
                                   - (long long)dmaxll(y, b.y);
                    if (oy > 0) s += ox * oy;
                }
            }
        }
        // Python: s / (w * d) < TAU  (int/int -> one correctly-rounded double)
        if ((double)s / (double)(w * d) < plp::TAU) return false;   // C3
    }
    for (int i = 0; i < n_fast; i++) {
        const DBox& b = fast[i];
        if (x < b.x2 && b.x < x + w && y < b.y2 && b.y < y + d
            && z < b.z2 && b.z < z + h) return false;               // C1
    }
    return true;
}

// Grid-stride: one thread per (candidate, orientation) pair, candidate-major
// x orientation-minor -- the same order as the `feas` list in decode_pass, so
// bits[t] lands at index t = ci * n_ors + oi exactly like the host backend.
// Pairs are independent (each reads only the fast-box array), so any
// thread scheduling yields identical bits.
__global__ void feas_kernel(const DPoint* __restrict__ cand, int n_cand,
                            const DPoint* __restrict__ ors, int n_ors,
                            const DBox* __restrict__ fast, int n_fast,
                            int L, int W, int H,
                            uint8_t* __restrict__ bits) {
    const int total = n_cand * n_ors;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total;
         t += gridDim.x * blockDim.x) {
        int ci = t / n_ors;
        int oi = t - ci * n_ors;
        bits[t] = check_feasible_one_dev(cand[ci].x, cand[ci].y, cand[ci].z,
                                         ors[oi], fast, n_fast, L, W, H)
                      ? 1 : 0;
    }
}

struct CudaBackend : plp::FeasibilityBackend {
    unsigned char* d_stage = nullptr;   // [cand | 24B-pad | fast], one H2D
    int* d_ors = nullptr;
    uint8_t* d_bits = nullptr;
    size_t cap_stage = 0, cap_ors = 0, cap_bits = 0;
    // Host mirror of the last ors table uploaded to d_ors (content cache).
    std::vector<DPoint> ors_cache_host;
    // Host staging mirror: [cand | 24B-pad | fast] for a single H2D per call.
    std::vector<unsigned char> staging_host;

    // Report + abort ONLY on a non-success CUDA return code.
    static void check(const char* what, cudaError_t e) {
        if (e == cudaSuccess) return;
        std::fprintf(stderr, "cuda %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }

    // Grow a device buffer geometrically as the decode progresses.
    // (T**: int** does not implicitly convert to void** in C++.)
    template <typename T>
    static void ensure(T** ptr, size_t* cap, size_t need, const char* what) {
        if (need <= *cap) return;
        size_t nc = *cap ? *cap * 2 : 4096;
        if (nc < need) nc = need;
        if (*ptr) { cudaFree(*ptr); *ptr = nullptr; *cap = 0; }
        check(what, cudaMalloc(reinterpret_cast<void**>(ptr), nc * sizeof(T)));
        *cap = nc;
    }

    std::vector<uint8_t> check_all(const std::vector<plp::Pt>& cand,
                                   const std::vector<plp::Pt>& ors,
                                   const std::vector<plp::FastBox>& fast,
                                   int L, int W, int H) override {
        size_t n_cand = cand.size(), n_ors = ors.size(), n_fast = fast.size();
        size_t n = n_cand * n_ors;
        std::vector<uint8_t> bits(n, 0);
        if (n == 0) return bits;
        ensure(&d_bits, &cap_bits, n, "bits malloc");
        // ors (per-item-type orientations) is constant across all calls that
        // carry the same table: keep a host mirror and re-upload only when
        // the content actually changes. ensure() may reallocate d_ors, but
        // only in the upload branch, which refreshes the content right after
        // -- the skip path never sees a stale buffer.
        bool ors_hit = ors_cache_host.size() == n_ors &&
                       std::memcmp(ors.data(), ors_cache_host.data(),
                                   n_ors * sizeof(DPoint)) == 0;
        if (!ors_hit) {
            ensure(&d_ors, &cap_ors, n_ors, "ors malloc");
            check("h2d ors", cudaMemcpy(d_ors, ors.data(), n_ors * sizeof(DPoint),
                                       cudaMemcpyHostToDevice));
            const DPoint* src = reinterpret_cast<const DPoint*>(ors.data());
            ors_cache_host.assign(src, src + n_ors);
        }
        // cand + fast packed into ONE staging buffer -> one H2D per call.
        // fast starts on a 24B boundary (DBox alignment); pad bytes are never
        // read by the kernel. Values/offsets are identical to the former
        // separate d_cand/d_fast copies, so the kernel sees the same data.
        const size_t cand_bytes = n_cand * sizeof(DPoint);
        const size_t pad = (24 - cand_bytes % 24) % 24;
        const size_t stage_bytes = cand_bytes + pad + n_fast * sizeof(DBox);
        ensure(&d_stage, &cap_stage, stage_bytes, "stage malloc");
        staging_host.resize(stage_bytes);
        std::memcpy(staging_host.data(), cand.data(), cand_bytes);
        if (n_fast)
            std::memcpy(staging_host.data() + cand_bytes + pad, fast.data(),
                        n_fast * sizeof(DBox));
        check("h2d stage", cudaMemcpy(d_stage, staging_host.data(), stage_bytes,
                                      cudaMemcpyHostToDevice));
        const DPoint* cand_dev = reinterpret_cast<const DPoint*>(d_stage);
        const DBox* fast_dev =
            reinterpret_cast<const DBox*>(d_stage + cand_bytes + pad);
        const int block = 256;
        const int grid = (int)std::min<size_t>((n + block - 1) / block, 2048);
        feas_kernel<<<grid, block>>>(cand_dev, (int)n_cand,
                                     reinterpret_cast<const DPoint*>(d_ors),
                                     (int)n_ors,
                                     fast_dev, (int)n_fast, L, W, H, d_bits);
        check("kernel", cudaGetLastError());
        check("sync", cudaDeviceSynchronize());
        check("d2h bits", cudaMemcpy(bits.data(), d_bits, n, cudaMemcpyDeviceToHost));
        return bits;
    }

    ~CudaBackend() override {
        cudaFree(d_stage);
        cudaFree(d_ors);
        cudaFree(d_bits);
    }
};

// --selftest: host-only RNG + float-format cross-check blocks, identical to
// plp_gpu.cpp (kept in sync). Makes the CUDA binary self-verifiable on Spark
// without an instance file; the reference is gpu/make_selftest_ref.py.
void print_hexfloat(double x) {
    uint64_t bits;
    static_assert(sizeof(double) == sizeof(uint64_t));
    std::memcpy(&bits, &x, sizeof bits);
    std::printf("%016llx\n", (unsigned long long)bits);
}

void selftest() {
    for (uint32_t s : {0u, 1u, 7u, 123456789u}) {
        plp::PyRng rng(s);
        std::printf("SEED %u\n", s);
        for (int i = 0; i < 16; i++) print_hexfloat(rng.random());
        for (int i = 0; i < 16; i++) std::printf("%u\n", rng.getrandbits(13));
    }
    const double vals[] = {
        0.0, 1.0, 0.5, 0.1, 2.0 / 3.0, 0.5785123966942148,
        0.6132075471698113, 0.6595744680851063, 1e-05, 1e-04,
        1e15, 1e16, 0.001, 123456789.5, 1.0 / 121.0, 1.0 / 106.0,
    };
    for (double v : vals) std::printf("REPR %s\n", plp::py_repr(v).c_str());
}

void usage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s <instance> [--seed N] [--time S] [--eps F] "
                 "[--theta F | --no-theta]\n"
                 "                 [--order volume|input] [--first-fit] "
                 "[--single-pass] [--json]\n"
                 "       %s --selftest\n",
                 prog, prog);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace plp;
    std::string instance_path, order = "volume";
    int seed = 0;
    double time_s = 300.0, eps = EPS_QUALITY, theta = THETA;
    bool no_theta = false, first_fit = false, single_pass = false, as_json = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--selftest") { selftest(); return 0; }
        else if (a == "--seed") seed = std::atoi(next(a.c_str()).c_str());
        else if (a == "--time") time_s = std::strtod(next(a.c_str()).c_str(), nullptr);
        else if (a == "--eps") eps = std::strtod(next(a.c_str()).c_str(), nullptr);
        else if (a == "--theta") theta = std::strtod(next(a.c_str()).c_str(), nullptr);
        else if (a == "--no-theta") no_theta = true;
        else if (a == "--order") { order = next(a.c_str()); }
        else if (a == "--first-fit") first_fit = true;
        else if (a == "--single-pass") single_pass = true;
        else if (a == "--json") as_json = true;
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else if (!a.empty() && a[0] != '-') {
            if (!instance_path.empty()) { usage(argv[0]); return 2; }
            instance_path = a;
        } else {
            std::fprintf(stderr, "unknown flag: %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }
    if (instance_path.empty()) { usage(argv[0]); return 2; }

    Instance inst;
    try {
        inst = load_instance(instance_path);
    } catch (const InstanceFormatError& e) {
        std::fprintf(stderr, "instance error: %s\n", e.what());
        return 1;
    }
    if (order != "volume" && order != "input") {
        std::fprintf(stderr, "unknown order %s\n", order.c_str());
        return 2;
    }
    CudaBackend be;
    RunResult r = run(inst, seed, time_s, eps, no_theta ? nullptr : &theta,
                      order, first_fit, single_pass, be);
    if (as_json) {
        std::cout << to_json(r) << "\n";
    } else {
        std::printf("n_boxes=%d volume_cm3=%lld stability_score=%.4f fallback=%s "
                    "n_passes=%d time_s=%.3f\n",
                    r.n_boxes, (long long)r.volume, r.score,
                    r.fallback ? "true" : "false", r.n_passes, r.time_s);
    }
    return 0;
}
