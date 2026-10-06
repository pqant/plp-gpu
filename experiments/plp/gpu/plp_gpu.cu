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

// ===========================================================================
// Wave 2a -- population batching (Opsiyon A: independent streams).
//
// K independent rows, row k seeded with PyRng(seed + k), decode the same
// instance in lockstep. Row k's trajectory is bit-identical to a standalone
// run with that seed (verified per row against the CPU oracle; K=1 with seed
// 0 is the frozen reference). Per step (item) all K rows are at the same
// item -> same ors table and L/W/H; only cand/fast differ per row. The whole
// step then costs ONE H2D (all rows packed in one staging buffer) + ONE
// kernel + ONE sync + ONE D2H, instead of K round trips.
//
// The frozen plp_common.hpp is used as-is (PyRng, orientations,
// item_sequence, sort_dedup_pt, stability_score); decode_pass_batch/run_batch
// below are line-by-line mirrors of decode_pass/run restructured for K rows.
// ===========================================================================

constexpr int K_MAX = 16;

// Per-row layout of the batched staging buffer, passed to the kernel by value.
struct BatchRowArgs {
    int K;
    int n_ors, L, W, H;
    int cand_off[K_MAX];    // DPoint offset of row k's cand in the staging
    int fast_off[K_MAX];    // DBox offset of row k's fast in the fast region
    int n_cand[K_MAX];
    int n_fast[K_MAX];
    int pair_start[K_MAX];  // cumulative (row, cand, ors)-pair offset
};

// K-row generalization of feas_kernel: one thread per (row, candidate,
// orientation) triple, row-major; writes bits at the global pair index so the
// host can split per row. Row lookup is a linear scan (K <= 16, negligible
// next to the fast-box loop).
__global__ void feas_batch_kernel(const DPoint* __restrict__ stage,
                                  const DBox* __restrict__ fast_base,
                                  const DPoint* __restrict__ ors,
                                  uint8_t* __restrict__ bits,
                                  BatchRowArgs a) {
    const int n_ors = a.n_ors;
    const int total = a.pair_start[a.K - 1] + a.n_cand[a.K - 1] * n_ors;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total;
         t += gridDim.x * blockDim.x) {
        int k = 0;
        for (int r = 1; r < a.K; r++)
            if (t >= a.pair_start[r]) k = r;
        const int local = t - a.pair_start[k];
        const int ci = local / n_ors;
        const int oi = local - ci * n_ors;
        const DPoint& c = stage[a.cand_off[k] + ci];
        bits[t] = check_feasible_one_dev(c.x, c.y, c.z, ors[oi],
                                         fast_base + a.fast_off[k],
                                         a.n_fast[k], a.L, a.W, a.H)
                      ? 1 : 0;
    }
}

// Batched feasibility backend: K rows in lockstep (same ors/L/W/H per step).
// Staging layout: [cand_0..cand_{K-1} | 24B-pad | fast_0..fast_{K-1}].
struct CudaBatchBackend {
    unsigned char* d_stage = nullptr;
    int* d_ors = nullptr;
    uint8_t* d_bits = nullptr;
    size_t cap_stage = 0, cap_ors = 0, cap_bits = 0;
    // Host mirror of the last ors table uploaded to d_ors (content cache).
    std::vector<DPoint> ors_cache_host;
    // Host staging mirror: [cand rows | 24B-pad | fast rows] for one H2D.
    std::vector<unsigned char> staging_host;

    static void check(const char* what, cudaError_t e) {
        if (e == cudaSuccess) return;
        std::fprintf(stderr, "cuda %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }

    template <typename T>
    static void ensure(T** ptr, size_t* cap, size_t need, const char* what) {
        if (need <= *cap) return;
        size_t nc = *cap ? *cap * 2 : 4096;
        if (nc < need) nc = need;
        if (*ptr) { cudaFree(*ptr); *ptr = nullptr; *cap = 0; }
        check(what, cudaMalloc(reinterpret_cast<void**>(ptr), nc * sizeof(T)));
        *cap = nc;
    }

    std::vector<std::vector<uint8_t>> check_all_batch(
            const std::vector<const std::vector<plp::Pt>*>& cands,
            const std::vector<const std::vector<plp::FastBox>*>& fasts,
            const std::vector<plp::Pt>& ors, int L, int W, int H) {
        const int K = (int)cands.size();
        std::vector<int> cand_off(K), fast_off(K), n_cand(K), n_fast(K);
        std::vector<int> pair_start(K, 0);
        size_t total_cand = 0, total_fast = 0, pairs = 0;
        for (int k = 0; k < K; k++) {
            n_cand[k] = (int)cands[k]->size();
            n_fast[k] = (int)fasts[k]->size();
            cand_off[k] = (int)total_cand;
            fast_off[k] = (int)total_fast;
            pair_start[k] = (int)pairs;
            total_cand += (size_t)n_cand[k];
            total_fast += (size_t)n_fast[k];
            pairs += (size_t)n_cand[k] * ors.size();
        }
        std::vector<std::vector<uint8_t>> out(K);
        for (int k = 0; k < K; k++)
            out[k].assign((size_t)n_cand[k] * ors.size(), 0);
        if (pairs == 0) return out;
        ensure(&d_bits, &cap_bits, pairs, "bits malloc");
        // ors is shared across all rows in a step; content-cached exactly as
        // in CudaBackend (same 8 distinct tables per pass for BR3_050).
        bool ors_hit = ors_cache_host.size() == ors.size() &&
                       std::memcmp(ors.data(), ors_cache_host.data(),
                                   ors.size() * sizeof(DPoint)) == 0;
        if (!ors_hit) {
            ensure(&d_ors, &cap_ors, ors.size(), "ors malloc");
            check("h2d ors", cudaMemcpy(d_ors, ors.data(),
                                       ors.size() * sizeof(DPoint),
                                       cudaMemcpyHostToDevice));
            const DPoint* src = reinterpret_cast<const DPoint*>(ors.data());
            ors_cache_host.assign(src, src + ors.size());
        }
        const size_t cand_bytes = total_cand * sizeof(DPoint);
        const size_t pad = (24 - cand_bytes % 24) % 24;
        const size_t stage_bytes = cand_bytes + pad + total_fast * sizeof(DBox);
        ensure(&d_stage, &cap_stage, stage_bytes, "stage malloc");
        staging_host.resize(stage_bytes);
        unsigned char* base = staging_host.data();
        for (int k = 0; k < K; k++) {
            if (n_cand[k])
                std::memcpy(base + (size_t)cand_off[k] * sizeof(DPoint),
                            cands[k]->data(), (size_t)n_cand[k] * sizeof(DPoint));
            if (n_fast[k])
                std::memcpy(base + cand_bytes + pad + (size_t)fast_off[k] * sizeof(DBox),
                            fasts[k]->data(), (size_t)n_fast[k] * sizeof(DBox));
        }
        check("h2d stage", cudaMemcpy(d_stage, staging_host.data(), stage_bytes,
                                      cudaMemcpyHostToDevice));
        const DPoint* cand_dev = reinterpret_cast<const DPoint*>(d_stage);
        const DBox* fast_dev =
            reinterpret_cast<const DBox*>(d_stage + cand_bytes + pad);
        BatchRowArgs a{};
        a.K = K;
        a.n_ors = (int)ors.size();
        a.L = L; a.W = W; a.H = H;
        for (int k = 0; k < K; k++) {
            a.cand_off[k] = cand_off[k];
            a.fast_off[k] = fast_off[k];
            a.n_cand[k] = n_cand[k];
            a.n_fast[k] = n_fast[k];
            a.pair_start[k] = pair_start[k];
        }
        const int block = 256;
        const int grid = (int)std::min<size_t>((pairs + block - 1) / block, 2048);
        feas_batch_kernel<<<grid, block>>>(cand_dev, fast_dev,
                                           reinterpret_cast<const DPoint*>(d_ors),
                                           d_bits, a);
        check("kernel", cudaGetLastError());
        check("sync", cudaDeviceSynchronize());
        std::vector<uint8_t> bits_host(pairs);
        check("d2h bits", cudaMemcpy(bits_host.data(), d_bits, pairs,
                                     cudaMemcpyDeviceToHost));
        for (int k = 0; k < K; k++)
            out[k].assign(bits_host.begin() + pair_start[k],
                          bits_host.begin() + pair_start[k] +
                                  (size_t)n_cand[k] * ors.size());
        return out;
    }

    ~CudaBatchBackend() {
        cudaFree(d_stage);
        cudaFree(d_ors);
        cudaFree(d_bits);
    }
};

// One batched decode row: per-row PyRng + the per-pass state that decode_pass
// keeps as fresh locals (placed/fast/cand reset every pass in run_batch).
struct BatchRow {
    explicit BatchRow(uint64_t s) : rng(s), cand({{0, 0, 0}}) {}
    plp::PyRng rng;
    std::vector<plp::PlacedBox> placed;
    std::vector<plp::FastBox> fast;
    std::vector<plp::Pt> cand;
};

// Line-by-line mirror of plp::decode_pass for K rows in lockstep: same
// item_sequence, same orients, same per-row decision (feas/pick/cand update);
// only the per-step check_all calls of all K rows collapse into one batched
// backend call. Any per-row behavior that differs from decode_pass breaks the
// per-row bit-exact verification.
void decode_pass_batch(const plp::Instance& inst, const std::string& order,
                       bool first_fit, double eps,
                       std::vector<BatchRow>& rows, CudaBatchBackend& be) {
    int L = inst.L, W = inst.W, H = inst.H;
    std::vector<std::vector<plp::Pt>> orients;
    orients.reserve(inst.items.size());
    for (const auto& it : inst.items) orients.push_back(plp::orientations(it));
    std::vector<const std::vector<plp::Pt>*> cptr(rows.size());
    std::vector<const std::vector<plp::FastBox>*> fptr(rows.size());
    for (size_t k = 0; k < rows.size(); k++) {
        cptr[k] = &rows[k].cand;
        fptr[k] = &rows[k].fast;
    }
    for (auto [ti, copy] : plp::item_sequence(inst, order)) {
        (void)copy;
        const auto& ors = orients[ti];
        if (ors.empty()) continue;
        std::vector<std::vector<uint8_t>> bits_all =
            be.check_all_batch(cptr, fptr, ors, L, W, H);
        for (size_t k = 0; k < rows.size(); k++) {
            BatchRow& row = rows[k];
            const auto& bits = bits_all[k];
            std::vector<std::array<int, 4>> feas;   // (x, y, z, oi) in candidate-major order
            for (size_t ci = 0; ci < row.cand.size(); ci++) {
                int x = row.cand[ci][0], y = row.cand[ci][1], z = row.cand[ci][2];
                for (size_t oi = 0; oi < ors.size(); oi++)
                    if (bits[ci * ors.size() + oi])
                        feas.push_back({x, y, z, (int)oi});
            }
            if (feas.empty()) continue;             // skip this copy; pass continues
            std::array<int, 4> pick;
            if (!(first_fit || eps == 0.0)) {
                if (row.rng.random() >= 1.0 - eps)
                    pick = feas[(size_t)row.rng.randrange((int)feas.size())];
                else
                    pick = feas[0];
            } else {
                pick = feas[0];
            }
            int w = ors[pick[3]][0], d = ors[pick[3]][1], h = ors[pick[3]][2];
            row.placed.push_back({pick[0], pick[1], pick[2], w, d, h, (int)ti});
            row.fast.push_back({pick[0], pick[1], pick[2], pick[0] + w, pick[1] + d, pick[2] + h});
            // extreme-point update: swallow points strictly inside the new box,
            // add its 8 corners (they can never be strictly inside an older box)
            std::vector<plp::Pt> nc;
            nc.reserve(row.cand.size() + 8);
            for (const auto& p : row.cand)
                if (!(pick[0] < p[0] && p[0] < pick[0] + w
                      && pick[1] < p[1] && p[1] < pick[1] + d
                      && pick[2] < p[2] && p[2] < pick[2] + h))
                    nc.push_back(p);
            for (int cx : {pick[0], pick[0] + w})
                for (int cy : {pick[1], pick[1] + d})
                    for (int cz : {pick[2], pick[2] + h})
                    nc.push_back({cx, cy, cz});
            plp::sort_dedup_pt(nc);
            row.cand = std::move(nc);
        }
    }
}

// Mirror of plp::run for K independent rows: row k runs with PyRng(seed + k)
// (Opsiyon A); per-row packings, per-row D4' acceptance/best selection. All
// rows stay in lockstep (same pass count).
std::vector<plp::RunResult> run_batch(const plp::Instance& inst, int seed,
                                      int K, double time_limit_s, double eps,
                                      double* theta, const std::string& order,
                                      bool first_fit, bool single_pass,
                                      CudaBatchBackend& be) {
    std::vector<BatchRow> rows;
    rows.reserve(K);
    for (int k = 0; k < K; k++) rows.emplace_back((uint64_t)seed + (uint64_t)k);
    auto t0 = std::chrono::steady_clock::now();
    struct Pack {
        long long volume;
        int n;
        double score;
        std::vector<plp::PlacedBox> placed;
    };
    std::vector<std::vector<Pack>> packings(K);
    int k = 0;
    for (;;) {
        for (auto& row : rows) {
            row.placed.clear();
            row.fast.clear();
            row.cand = {{0, 0, 0}};
        }
        decode_pass_batch(inst, order, first_fit, eps, rows, be);
        k++;
        for (int r = 0; r < K; r++) {
            long long vol = 0;
            for (const auto& b : rows[r].placed) vol += 1LL * b.w * b.d * b.h;
            packings[r].push_back(Pack{vol, (int)rows[r].placed.size(),
                                       plp::stability_score(rows[r].placed),
                                       std::move(rows[r].placed)});
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (single_pass || el >= time_limit_s) break;
    }
    std::vector<plp::RunResult> results(K);
    for (int r = 0; r < K; r++) {
        const auto& pk = packings[r];
        std::vector<const Pack*> accepted;
        for (const auto& p : pk)
            if (theta == nullptr || p.score >= *theta) accepted.push_back(&p);
        // D4': highest volume among accepted; if none accepted, overall best
        // (fallback). Ties keep the earliest packing (strict > only).
        const Pack* best;
        size_t pool_end;
        if (accepted.empty()) {
            best = &pk.front();
            pool_end = pk.size();
        } else {
            best = accepted.front();
            pool_end = accepted.size();
        }
        for (size_t i = 1; i < pool_end; i++) {
            const Pack* p = accepted.empty() ? &pk[i] : accepted[i];
            if (p->volume > best->volume || (p->volume == best->volume && p->n > best->n))
                best = p;
        }
        plp::RunResult& res = results[r];
        for (const auto& b : best->placed)
            res.placements.push_back({b.item_type, b.x, b.y, b.z, b.w, b.d, b.h});
        res.n_boxes = best->n;
        res.volume = best->volume;
        res.score = best->score;
        res.fallback = accepted.empty();
        res.n_passes = k;
        res.seed = seed + r;
        res.time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return results;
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
                 "[--single-pass] [--batch K] [--json]\n"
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
    int batch = 0;   // 2a: K independent rows (row k = PyRng(seed + k)); 0 = off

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
        else if (a == "--batch") batch = std::atoi(next(a.c_str()).c_str());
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
    if (batch > 0) {
        if (!as_json) {
            std::fprintf(stderr, "--batch requires --json\n");
            return 2;
        }
        if (batch < 1 || batch > K_MAX) {
            std::fprintf(stderr, "--batch K must be in [1, %d]\n", K_MAX);
            return 2;
        }
        CudaBatchBackend be;
        auto results = run_batch(inst, seed, batch, time_s, eps,
                                 no_theta ? nullptr : &theta, order,
                                 first_fit, single_pass, be);
        std::cout << "{\"K\": " << batch << ", \"n_passes\": "
                  << results[0].n_passes << ", \"time_s\": "
                  << py_repr(results[0].time_s) << ", \"rows\": [";
        for (size_t r = 0; r < results.size(); r++) {
            if (r) std::cout << ", ";
            std::cout << to_json(results[r]);
        }
        std::cout << "]}\n";
        return 0;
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
