// plp_rollout_core.h - V2 Parca 2: leaf rollout core shared VERBATIM by the
// CPU build (g++) and the GPU build (nvcc). One function evaluates one leaf:
// copy the phase-root state, replay the leaf's op path, run the greedy
// completion (complete_solution with no_succ = 1) and score the packing.
//
// It is a line-by-line port of plp_stack_v2.cpp's rollout path:
//   gen_rs_blocklist(no_succ = 1, val_eval = 0)  -> core_pick
//   block_supported / admissible                 -> core_adm
//   update_state                                 -> core_place
//   complete_solution                            -> core_eval_leaf (loop)
//   score_reward (m1_std, m2_pct)                -> core_m1 / core_m2 / core_eval_leaf
// Deliberately preserved frozen behaviours (DO NOT "fix"):
//   * the first scan breaks WITHOUT advancing i, so the volume-tie loop
//     re-tests and re-appends the first admissible block (duplicate entry);
//   * the RCL pool starts from the (sorted) tie list and continues from the
//     index where the tie loop stopped, capped at 8*1+64 = 72 entries.
// Floating point: every double operation that reaches an output goes
// through PLP_DMUL/PLP_DADD/PLP_DSUB/PLP_DDIV. On the device these are the
// IEEE round-to-nearest intrinsics (never fused); on the host the file must
// be compiled with -ffp-contract=off (plp_stack_v2.cpp refuses to run
// otherwise). Support areas, volumes and metric counts are exact integers.
#pragma once
#include <stdint.h>
#include <stddef.h>

#if defined(__CUDACC__)
#define PLP_HD __host__ __device__
#else
#define PLP_HD
#endif

#if defined(__CUDA_ARCH__)
#define PLP_DMUL(a, b) __dmul_rn((a), (b))
#define PLP_DADD(a, b) __dadd_rn((a), (b))
#define PLP_DSUB(a, b) __dsub_rn((a), (b))
#define PLP_DDIV(a, b) __ddiv_rn((a), (b))
#else
#define PLP_DMUL(a, b) ((a) * (b))
#define PLP_DADD(a, b) ((a) + (b))
#define PLP_DSUB(a, b) ((a) - (b))
#define PLP_DDIV(a, b) ((a) / (b))
#endif

namespace plpcore {

// ---- RNG (identical to the C-2 card; used by CPU v2 and the core) ---------
PLP_HD inline uint64_t sm_fin(uint64_t z) {
    z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ULL;
    z ^= z >> 27; z *= 0x94D049BB133111EBULL;
    z ^= z >> 31; return z;
}
PLP_HD inline uint64_t mix64(uint64_t a, uint64_t b) {
    return sm_fin(a * 0x9E3779B97F4A7C15ULL + sm_fin(b + 0xD1B54A32D192ED03ULL));
}
template <class T>
PLP_HD inline void v2_shuffle(T* a, size_t n, uint64_t seed) {
    uint64_t st = seed;
    for (size_t i = n; i > 1; i--) {
        st += 0x9E3779B97F4A7C15ULL;
        const uint64_t r = sm_fin(st);
        const size_t j = (size_t)(r % (uint64_t)i);
        T t = a[i - 1]; a[i - 1] = a[j]; a[j] = t;
    }
}

// ---- POD mirrors (layouts asserted equal to the host types) ---------------
struct CBox    { int ti, x, y, z, w, d, h; };      // = stack::BoxInBlock
struct CRS     { int x, y, z, mx, my, mz; };       // = stack::RS
struct CFast   { int x, y, z, x2, y2, z2; };       // = plp::FastBox
struct CPlaced { int x, y, z, w, d, h, item_type; };// = plp::PlacedBox
struct COp     { int kind; int blk; };             // = stack::LeafOp (0 PLACE, 1 BYPASS)

// One stage block list (gen_simple or gen_gp), flattened. Boxes keep the
// ORIGINAL Block::boxes order (update_state appends in that order).
struct CList {
    int n;
    int vol_sorted;                   // 1: vol non-increasing (prefix skip on)
    const int* mx; const int* my; const int* mz;
    const int* x2; const int* y2;
    const long long* vol;
    const unsigned* co;               // n+1: nonzero (type,count) ranges
    const int* ct; const int* cc;
    const unsigned* bo;               // n+1: box ranges
    const CBox* box;
    const double* spr;                // score_pr(b, cfg) precomputed on host
    const int* smx; const int* smy; const int* smz;   // n+1 suffix minima
};

struct CCfg {
    int L, W, ntypes;
    int score_mode;                   // cfg.mode (0 off, 1, 2)
    double w1, w2;
    int rcl_seed;
    double rcl_theta;
};

// Mutable per-leaf state + scratch. Capacities are hard bounds; exceeding
// one sets *err (never silently truncates).
struct CState {
    CPlaced* placed; CFast* fast; int np; int cap_np;
    CRS* stk; int nstk; int cap_stk;
    int* bres;
    long long v;
    int* out; int* pool; int cap_list;
};

enum { CERR_NONE = 0, CERR_PLACED = 1, CERR_STK = 2, CERR_LIST = 3, CERR_OP = 4 };

// admissible(): envelope fits + stock + 100% support (frozen block_supported).
// The support sum of box q receives only placed boxes whose top z2 equals
// q's world z, plus in-block boxes whose top equals q's bottom (exactly the
// boxes block_supported's sorted 'tmp' holds at that point); integer sums,
// so evaluation order is irrelevant.
PLP_HD inline bool core_adm(const CList& L, int k, const CRS& rs, const CState& s) {
    if (L.mx[k] > rs.mx || L.my[k] > rs.my || L.mz[k] > rs.mz) return false;
    for (unsigned p = L.co[k], e = L.co[k + 1]; p < e; p++)
        if (L.cc[p] > s.bres[L.ct[p]]) return false;
    const unsigned b0 = L.bo[k], b1 = L.bo[k + 1];
    for (unsigned b = b0; b < b1; b++) {
        const CBox q = L.box[b];
        const int x = rs.x + q.x, y = rs.y + q.y, z = rs.z + q.z;
        if (z <= 0) continue;
        long long sum = 0;
        for (int f = 0; f < s.np; f++) {
            const CFast fb = s.fast[f];
            if (fb.z2 != z) continue;
            const int xa = x + q.w < fb.x2 ? x + q.w : fb.x2;
            const int xb = x > fb.x ? x : fb.x;
            const long long ox = (long long)(xa - xb);
            if (ox <= 0) continue;
            const int ya = y + q.d < fb.y2 ? y + q.d : fb.y2;
            const int yb = y > fb.y ? y : fb.y;
            const long long oy = (long long)(ya - yb);
            if (oy > 0) sum += ox * oy;
        }
        for (unsigned b2 = b0; b2 < b1; b2++) {
            const CBox q2 = L.box[b2];
            if (q2.z + q2.h != q.z) continue;
            const int ax = rs.x + q2.x, ay = rs.y + q2.y;
            const int xa = x + q.w < ax + q2.w ? x + q.w : ax + q2.w;
            const int xb = x > ax ? x : ax;
            const long long ox = (long long)(xa - xb);
            if (ox <= 0) continue;
            const int ya = y + q.d < ay + q2.d ? y + q.d : ay + q2.d;
            const int yb = y > ay ? y : ay;
            const long long oy = (long long)(ya - yb);
            if (oy > 0) sum += ox * oy;
        }
        if (sum != (long long)q.w * (long long)q.d) return false;
    }
    return true;
}

// gen_rs_blocklist(rs, bres, no_succ = 1, ..., cfg (val_eval == 0), rkey)
// followed by "take cands[0]". Returns the chosen block index or -1.
PLP_HD inline int core_pick(const CList& L, const CCfg& C, const CRS& rs, CState& s,
                            uint64_t rkey, int* err) {
    if (rs.mx <= 0 || rs.my <= 0 || rs.mz <= 0) return -1;
    const int n = L.n;
    int i = 0;
    if (L.vol_sorted) {   // OPT-2 prefix skip
        const long long rv = (long long)rs.mx * rs.my * rs.mz;
        int lo = 0, hi = n;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (L.vol[mid] > rv) lo = mid + 1; else hi = mid;
        }
        i = lo;
    }
    int m = 0;
    for (; i < n; i++) {
        if (rs.mx < L.smx[i] || rs.my < L.smy[i] || rs.mz < L.smz[i]) { i = n; break; }
        if (!core_adm(L, i, rs, s)) continue;
        s.out[m++] = i;
        break;                         // want == 1; i NOT advanced (frozen)
    }
    if (m == 0) return -1;
    if (C.score_mode > 0) {
        const long long tv = L.vol[s.out[0]];
        for (; i < n && L.vol[i] == tv; i++) {
            if (core_adm(L, i, rs, s)) {
                if (m >= s.cap_list) { *err = CERR_LIST; return -1; }
                s.out[m++] = i;
            }
        }
        // std::stable_sort by (vol desc, score_pr desc); all vol == tv here.
        for (int j = 1; j < m; j++) {
            const int key = s.out[j];
            int k = j - 1;
            while (k >= 0 && L.spr[key] > L.spr[s.out[k]]) { s.out[k + 1] = s.out[k]; k--; }
            s.out[k + 1] = key;
        }
        if (C.rcl_seed != 0 && C.rcl_theta > 0.0) {
            const long long tv2 = L.vol[s.out[0]];
            const long long thr = (long long)PLP_DMUL((double)tv2, PLP_DSUB(1.0, C.rcl_theta));
            int pm = 0;
            for (int j = 0; j < m; j++) s.pool[pm++] = s.out[j];
            const int cap = 8 * 1 + 64;
            for (; i < n && L.vol[i] >= thr && pm < cap; i++) {
                if (core_adm(L, i, rs, s)) {
                    if (pm >= s.cap_list) { *err = CERR_LIST; return -1; }
                    s.pool[pm++] = i;
                }
            }
            v2_shuffle(s.pool, (size_t)pm, mix64((uint64_t)(int64_t)C.rcl_seed, rkey));
            return s.pool[0];
        }
    }
    return s.out[0];
}

// update_state(s, rs, Bll[k])
PLP_HD inline void core_place(const CList& L, int ntypes, CState& s, const CRS& rs, int k,
                              int* err) {
    (void)ntypes;
    s.v += L.vol[k];
    for (unsigned p = L.co[k], e = L.co[k + 1]; p < e; p++) s.bres[L.ct[p]] -= L.cc[p];
    for (unsigned b = L.bo[k], e = L.bo[k + 1]; b < e; b++) {
        if (s.np >= s.cap_np) { *err = CERR_PLACED; return; }
        const CBox q = L.box[b];
        const int x = rs.x + q.x, y = rs.y + q.y, z = rs.z + q.z;
        CPlaced pb; pb.x = x; pb.y = y; pb.z = z; pb.w = q.w; pb.d = q.d; pb.h = q.h; pb.item_type = q.ti;
        CFast fb; fb.x = x; fb.y = y; fb.z = z; fb.x2 = x + q.w; fb.y2 = y + q.d; fb.z2 = z + q.h;
        s.placed[s.np] = pb; s.fast[s.np] = fb; s.np++;
    }
    const int bmx = L.mx[k], bmy = L.my[k], bmz = L.mz[k];
    const int rmx = rs.mx - bmx, rmy = rs.my - bmy, rmz = rs.mz - bmz;
    CRS d[3]; int nd = 0;
    if (rmx >= rmy) {
        d[nd++] = CRS{rs.x + bmx, rs.y, rs.z, rmx, rs.my, rs.mz};
        d[nd++] = CRS{rs.x, rs.y + bmy, rs.z, bmx, rmy, rs.mz};
    } else {
        d[nd++] = CRS{rs.x + bmx, rs.y, rs.z, rmx, bmy, rs.mz};
        d[nd++] = CRS{rs.x, rs.y + bmy, rs.z, rs.mx, rmy, rs.mz};
    }
    d[nd++] = CRS{rs.x, rs.y, rs.z + bmz, L.x2[k], L.y2[k], rmz};
    for (int j = 0; j < nd; j++) {
        if (d[j].mx > 0 && d[j].my > 0 && d[j].mz > 0) {
            if (s.nstk >= s.cap_stk) { *err = CERR_STK; return; }
            s.stk[s.nstk++] = d[j];
        }
    }
}

PLP_HD inline bool core_bres_empty(const CState& s, int ntypes) {
    for (int t = 0; t < ntypes; t++) if (s.bres[t] > 0) return false;
    return true;
}

// m1_std: elevated boxes; total = #(b elevated, s with top == b.z, xy overlap > 0)
PLP_HD inline double core_m1(const CPlaced* p, int n) {
    long long elev = 0, total = 0;
    for (int a = 0; a < n; a++) {
        const CPlaced b = p[a];
        if (b.z <= 0) continue;
        elev++;
        for (int c = 0; c < n; c++) {
            const CPlaced q = p[c];
            if ((long long)q.z + q.h != (long long)b.z) continue;
            const int xa = b.x + b.w < q.x + q.w ? b.x + b.w : q.x + q.w;
            const int xb = b.x > q.x ? b.x : q.x;
            const int ox = xa - xb;
            if (ox <= 0) continue;
            const int ya = b.y + b.d < q.y + q.d ? b.y + b.d : q.y + q.d;
            const int yb = b.y > q.y ? b.y : q.y;
            const int oy = ya - yb;
            if (oy > 0) total++;
        }
    }
    if (elev == 0) return 0.0;
    return PLP_DDIV((double)total, (double)elev);
}

PLP_HD inline int core_ov(int a0, int a1, int b0, int b1) {
    const int lo = a0 > b0 ? a0 : b0, hi = a1 < b1 ? a1 : b1;
    const int d = hi - lo;
    return d > 0 ? d : 0;
}

// m2_pct: % of boxes with < 3 of 4 lateral sides in contact (wall or face).
PLP_HD inline double core_m2(const CPlaced* p, int n, int L, int W) {
    if (n == 0) return 0.0;
    long long bad = 0;
    for (int a = 0; a < n; a++) {
        const CPlaced b = p[a];
        int contacts = 0;
        if (b.x <= 0) contacts++;
        if (b.y <= 0) contacts++;
        if ((long long)b.x + b.w >= L) contacts++;
        if ((long long)b.y + b.d >= W) contacts++;
        const long long x1 = (long long)b.x + b.w, y1 = (long long)b.y + b.d;
        // side kinds: 0: o's +x on b's -x ; 1: o's -x on b's +x ; 2: o's +y on b's -y ; 3: o's -y on b's +y
        for (int side = 0; side < 4; side++) {
            if (contacts >= 3) break;
            bool hit = false;
            for (int c = 0; c < n && !hit; c++) {
                const CPlaced o = p[c];
                if (side == 0) {
                    if ((long long)o.x + o.w != (long long)b.x) continue;
                    hit = core_ov(b.y, b.y + b.d, o.y, o.y + o.d) > 0 && core_ov(b.z, b.z + b.h, o.z, o.z + o.h) > 0;
                } else if (side == 1) {
                    if ((long long)o.x != x1) continue;
                    hit = core_ov(b.y, b.y + b.d, o.y, o.y + o.d) > 0 && core_ov(b.z, b.z + b.h, o.z, o.z + o.h) > 0;
                } else if (side == 2) {
                    if ((long long)o.y + o.d != (long long)b.y) continue;
                    hit = core_ov(b.x, b.x + b.w, o.x, o.x + o.w) > 0 && core_ov(b.z, b.z + b.h, o.z, o.z + o.h) > 0;
                } else {
                    if ((long long)o.y != y1) continue;
                    hit = core_ov(b.x, b.x + b.w, o.x, o.x + o.w) > 0 && core_ov(b.z, b.z + b.h, o.z, o.z + o.h) > 0;
                }
            }
            if (hit) contacts++;
        }
        if (contacts < 3) bad++;
    }
    return PLP_DDIV(PLP_DMUL(100.0, (double)bad), (double)n);
}

// Root state (read-only) for one phase.
struct CRoot {
    const CPlaced* placed; const CFast* fast; int np;
    const CRS* stk; int nstk;
    const int* bres;
    long long v;
};

// Evaluate one leaf. s must have capacities >= root sizes + growth bounds.
// Returns error code; on success writes *vc and *rc (rc = -1.0 when the
// scoring mode is off, exactly like v2_run_phase).
PLP_HD inline int core_eval_leaf(const CList& L, const CCfg& C, const CRoot& R,
                                 const COp* ops, int nops, uint64_t key,
                                 CState& s, long long* vc, double* rc) {
    int err = CERR_NONE;
    if (R.np > s.cap_np || R.nstk > s.cap_stk) return CERR_PLACED;
    for (int a = 0; a < R.np; a++) { s.placed[a] = R.placed[a]; s.fast[a] = R.fast[a]; }
    s.np = R.np;
    for (int a = 0; a < R.nstk; a++) s.stk[a] = R.stk[a];
    s.nstk = R.nstk;
    for (int t = 0; t < C.ntypes; t++) s.bres[t] = R.bres[t];
    s.v = R.v;
    // replay the op path from the phase root
    for (int o = 0; o < nops; o++) {
        if (s.nstk <= 0) return CERR_OP;
        if (ops[o].kind == 0) {
            const CRS rs = s.stk[s.nstk - 1];
            s.nstk--;
            core_place(L, C.ntypes, s, rs, ops[o].blk, &err);
            if (err) return err;
        } else {
            s.nstk--;
        }
    }
    // complete_solution(sc, Bll, cfg, key)
    uint64_t t = 0;
    while (s.nstk > 0 && !core_bres_empty(s, C.ntypes)) {
        const CRS rs = s.stk[s.nstk - 1];
        s.nstk--;
        const int k = core_pick(L, C, rs, s, mix64(key, t++), &err);
        if (err) return err;
        if (k >= 0) { core_place(L, C.ntypes, s, rs, k, &err); if (err) return err; }
    }
    *vc = s.v;
    if (C.score_mode > 0) {
        const double m1 = core_m1(s.placed, s.np);
        const double m2 = core_m2(s.placed, s.np, C.L, C.W);
        // score_reward: w1*m1 + w2*(1 - m2/100), each op rounded separately
        *rc = PLP_DADD(PLP_DMUL(C.w1, m1), PLP_DMUL(C.w2, PLP_DSUB(1.0, PLP_DDIV(m2, 100.0))));
    } else {
        *rc = -1.0;
    }
    return CERR_NONE;
}

}  // namespace plpcore
