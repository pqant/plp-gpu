// plp_rollout_warp.h - V2 Parca 3: WARP-COOPERATIVE leaf rollout.
//
// Same result as plpcore::core_eval_leaf (plp_rollout_core.h), bit for bit,
// but one leaf is evaluated by a whole warp (32 lanes) instead of one thread:
//   * the 100%-support test of a candidate block sums its overlaps with the
//     placed boxes lane-parallel (lane l takes boxes l, l+32, ...);
//   * the candidate scans (first admissible, volume ties, RCL pool) test 32
//     consecutive candidates per step: the cheap part (envelope, stock,
//     suffix-minimum stop, loop conditions) lane-parallel with a ballot,
//     then the expensive support test in ascending candidate order, so the
//     sequential semantics (including the frozen quirks) are kept exactly;
//   * m1 / m2 count lane-parallel over the outer box.
// Every reduced quantity is an INTEGER (support areas, counts), so the
// reduction order cannot change any value; the few double operations run
// after the reductions, identically on every lane, through PLP_D* macros.
//
// Execution model: every lane runs the same control flow on the same values
// (all branch conditions are reduced or read from synced scratch). Scratch
// arrays (placed/fast/stk/bres/out/pool) are written by lane 0 only, then
// __syncwarp(). Counters (np, nstk, v, m, pm) live in registers and are
// updated identically on every lane.
//
// Host build (g++/clang, no CUDA): the warp primitives below degrade to a
// serial emulation (ballot = loop over 32 virtual lanes, sum = serial sum,
// lane 0 = the only lane). That build runs the SAME batch decomposition and
// is what --v2-eval warp / warp-check verify on the CPU before any GPU run.
#pragma once
#include "plp_rollout_core.h"

namespace plpwarp {
using namespace plpcore;

// ---- warp primitives ------------------------------------------------------
PLP_HD inline int w_lane() {
#if defined(__CUDA_ARCH__)
    return (int)(threadIdx.x & 31u);
#else
    return 0;
#endif
}
PLP_HD inline void w_sync() {
#if defined(__CUDA_ARCH__)
    __syncwarp();
#endif
}
PLP_HD inline int w_ctz(uint32_t m) {   // m != 0
#if defined(__CUDA_ARCH__)
    return __ffs((int)m) - 1;
#else
    return __builtin_ctz(m);
#endif
}
// Exact integer sum of term(j), j in [0, n), identical on every lane.
template <class F>
PLP_HD inline long long w_sum(int n, F term) {
    long long acc = 0;
#if defined(__CUDA_ARCH__)
    for (int j = (int)(threadIdx.x & 31u); j < n; j += 32) acc += term(j);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
#else
    for (int j = 0; j < n; j++) acc += term(j);
#endif
    return acc;
}
// Bit l set iff pred(l) for virtual lane l in [0, 32); identical on every lane.
template <class F>
PLP_HD inline uint32_t w_ballot(F pred) {
#if defined(__CUDA_ARCH__)
    return __ballot_sync(0xffffffffu, pred((int)(threadIdx.x & 31u)));
#else
    uint32_t m = 0;
    for (int l = 0; l < 32; l++) if (pred(l)) m |= (1u << l);
    return m;
#endif
}

// ---- admissibility, split into cheap part and support part ---------------
// core_adm(L, k, rs, s) == w_cheap(L, k, rs, s) && w_support(L, k, rs, s)
PLP_HD inline bool w_cheap(const CList& L, int k, const CRS& rs, const CState& s) {
    if (L.mx[k] > rs.mx || L.my[k] > rs.my || L.mz[k] > rs.mz) return false;
    for (unsigned p = L.co[k], e = L.co[k + 1]; p < e; p++)
        if (L.cc[p] > s.bres[L.ct[p]]) return false;
    return true;
}
// Warp-cooperative 100%-support test (call with all lanes, uniform k).
PLP_HD inline bool w_support(const CList& L, int k, const CRS& rs, const CState& s) {
    const unsigned b0 = L.bo[k], b1 = L.bo[k + 1];
    for (unsigned b = b0; b < b1; b++) {
        const CBox q = L.box[b];
        const int x = rs.x + q.x, y = rs.y + q.y, z = rs.z + q.z;
        if (z <= 0) continue;
        const CFast* fast = s.fast;
        long long sum = w_sum(s.np, [&](int f) -> long long {
            const CFast fb = fast[f];
            if (fb.z2 != z) return 0;
            const int xa = x + q.w < fb.x2 ? x + q.w : fb.x2;
            const int xb = x > fb.x ? x : fb.x;
            const long long ox = (long long)(xa - xb);
            if (ox <= 0) return 0;
            const int ya = y + q.d < fb.y2 ? y + q.d : fb.y2;
            const int yb = y > fb.y ? y : fb.y;
            const long long oy = (long long)(ya - yb);
            return oy > 0 ? ox * oy : 0;
        });
        // in-block boxes under q (few; serial on every lane, same values)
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

// ---- core_pick, 32 candidates per step ------------------------------------
PLP_HD inline int w_pick(const CList& L, const CCfg& C, const CRS& rs, CState& s,
                         uint64_t rkey, int* err) {
    if (rs.mx <= 0 || rs.my <= 0 || rs.mz <= 0) return -1;
    const int n = L.n;
    int i = 0;
    if (L.vol_sorted) {   // OPT-2 prefix skip (same on every lane)
        const long long rv = (long long)rs.mx * rs.my * rs.mz;
        int lo = 0, hi = n;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (L.vol[mid] > rv) lo = mid + 1; else hi = mid;
        }
        i = lo;
    }
    const bool lead = (w_lane() == 0);
    // Scan 1: first admissible; the suffix-minimum test stops the scan
    // BEFORE the admissibility test of the same index (frozen order).
    int first = -1;
    while (i < n) {
        const int base = i;
        const uint32_t brk = w_ballot([&](int l) -> bool {
            const int k = base + l;
            return k < n && (rs.mx < L.smx[k] || rs.my < L.smy[k] || rs.mz < L.smz[k]);
        });
        const int lim = brk ? w_ctz(brk) : 32;
        uint32_t cand = w_ballot([&](int l) -> bool {
            const int k = base + l;
            return l < lim && k < n && w_cheap(L, k, rs, s);
        });
        while (cand) {
            const int l = w_ctz(cand);
            cand &= cand - 1;
            if (w_support(L, base + l, rs, s)) { first = base + l; break; }
        }
        if (first >= 0) { i = first; break; }   // want == 1; i NOT advanced
        if (brk) { i = n; break; }
        i = base + 32;
    }
    if (first < 0) return -1;
    int m = 0;
    if (lead) s.out[0] = first;
    m = 1;
    w_sync();
    if (C.score_mode > 0) {
        const long long tv = L.vol[first];
        // tie loop: for (; i < n && vol[i] == tv; i++) if (adm) out[m++] = i;
        while (i < n) {
            const int base = i;
            const uint32_t cont = w_ballot([&](int l) -> bool {
                const int k = base + l;
                return k < n && L.vol[k] == tv;
            });
            const uint32_t stop = ~cont;
            const int lim = stop ? w_ctz(stop) : 32;
            uint32_t cand = w_ballot([&](int l) -> bool {
                return l < lim && w_cheap(L, base + l, rs, s);
            });
            while (cand) {
                const int l = w_ctz(cand);
                cand &= cand - 1;
                if (w_support(L, base + l, rs, s)) {
                    if (m >= s.cap_list) { *err = CERR_LIST; return -1; }
                    if (lead) s.out[m] = base + l;
                    m++;
                }
            }
            if (lim < 32) { i = base + lim; break; }
            i = base + 32;
        }
        w_sync();
        // std::stable_sort by score_pr desc (stable insertion sort), lane 0
        if (lead) {
            for (int j = 1; j < m; j++) {
                const int key = s.out[j];
                int k = j - 1;
                while (k >= 0 && L.spr[key] > L.spr[s.out[k]]) { s.out[k + 1] = s.out[k]; k--; }
                s.out[k + 1] = key;
            }
        }
        w_sync();
        if (C.rcl_seed != 0 && C.rcl_theta > 0.0) {
            const long long tv2 = L.vol[s.out[0]];
            const long long thr = (long long)PLP_DMUL((double)tv2, PLP_DSUB(1.0, C.rcl_theta));
            int pm = m;
            if (lead) for (int j = 0; j < m; j++) s.pool[j] = s.out[j];
            w_sync();
            const int cap = 8 * 1 + 64;
            // for (; i < n && vol[i] >= thr && pm < cap; i++) if (adm) pool[pm++] = i;
            while (i < n && pm < cap) {
                const int base = i;
                const uint32_t cont = w_ballot([&](int l) -> bool {
                    const int k = base + l;
                    return k < n && L.vol[k] >= thr;
                });
                const uint32_t stop = ~cont;
                const int lim = stop ? w_ctz(stop) : 32;
                uint32_t cand = w_ballot([&](int l) -> bool {
                    return l < lim && w_cheap(L, base + l, rs, s);
                });
                while (cand && pm < cap) {
                    const int l = w_ctz(cand);
                    cand &= cand - 1;
                    if (w_support(L, base + l, rs, s)) {
                        if (pm >= s.cap_list) { *err = CERR_LIST; return -1; }
                        if (lead) s.pool[pm] = base + l;
                        pm++;
                    }
                }
                if (lim < 32) break;
                i = base + 32;
            }
            w_sync();
            if (lead) v2_shuffle(s.pool, (size_t)pm, mix64((uint64_t)(int64_t)C.rcl_seed, rkey));
            w_sync();
            return s.pool[0];
        }
    }
    return s.out[0];
}

// ---- update_state: every lane updates counters, lane 0 stores -------------
PLP_HD inline void w_place(const CList& L, CState& s, const CRS& rs, int k, int* err) {
    const bool lead = (w_lane() == 0);
    s.v += L.vol[k];
    if (lead)
        for (unsigned p = L.co[k], e = L.co[k + 1]; p < e; p++) s.bres[L.ct[p]] -= L.cc[p];
    for (unsigned b = L.bo[k], e = L.bo[k + 1]; b < e; b++) {
        if (s.np >= s.cap_np) { *err = CERR_PLACED; w_sync(); return; }
        if (lead) {
            const CBox q = L.box[b];
            const int x = rs.x + q.x, y = rs.y + q.y, z = rs.z + q.z;
            CPlaced pb; pb.x = x; pb.y = y; pb.z = z; pb.w = q.w; pb.d = q.d; pb.h = q.h; pb.item_type = q.ti;
            CFast fb; fb.x = x; fb.y = y; fb.z = z; fb.x2 = x + q.w; fb.y2 = y + q.d; fb.z2 = z + q.h;
            s.placed[s.np] = pb; s.fast[s.np] = fb;
        }
        s.np++;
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
            if (s.nstk >= s.cap_stk) { *err = CERR_STK; w_sync(); return; }
            if (lead) s.stk[s.nstk] = d[j];
            s.nstk++;
        }
    }
    w_sync();
}

// ---- metrics ----------------------------------------------------------------
PLP_HD inline double w_m1(const CPlaced* p, int n) {
    const long long elev = w_sum(n, [&](int a) -> long long { return p[a].z > 0 ? 1 : 0; });
    const long long total = w_sum(n, [&](int a) -> long long {
        const CPlaced b = p[a];
        if (b.z <= 0) return 0;
        long long t = 0;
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
            if (oy > 0) t++;
        }
        return t;
    });
    if (elev == 0) return 0.0;
    return PLP_DDIV((double)total, (double)elev);
}

PLP_HD inline double w_m2(const CPlaced* p, int n, int L, int W) {
    if (n == 0) return 0.0;
    const long long bad = w_sum(n, [&](int a) -> long long {
        const CPlaced b = p[a];
        int contacts = 0;
        if (b.x <= 0) contacts++;
        if (b.y <= 0) contacts++;
        if ((long long)b.x + b.w >= L) contacts++;
        if ((long long)b.y + b.d >= W) contacts++;
        const long long x1 = (long long)b.x + b.w, y1 = (long long)b.y + b.d;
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
        return contacts < 3 ? 1 : 0;
    });
    return PLP_DDIV(PLP_DMUL(100.0, (double)bad), (double)n);
}

// ---- one leaf, whole warp ---------------------------------------------------
// Same contract as plpcore::core_eval_leaf. Call with all 32 lanes of a warp
// (uniform arguments); every lane returns the same error code and values.
PLP_HD inline int w_eval_leaf(const CList& L, const CCfg& C, const CRoot& R,
                              const COp* ops, int nops, uint64_t key,
                              CState& s, long long* vc, double* rc) {
    int err = CERR_NONE;
    if (R.np > s.cap_np || R.nstk > s.cap_stk) return CERR_PLACED;
#if defined(__CUDA_ARCH__)
    const int l0 = (int)(threadIdx.x & 31u), st = 32;
#else
    const int l0 = 0, st = 1;
#endif
    for (int a = l0; a < R.np; a += st) { s.placed[a] = R.placed[a]; s.fast[a] = R.fast[a]; }
    for (int a = l0; a < R.nstk; a += st) s.stk[a] = R.stk[a];
    for (int t = l0; t < C.ntypes; t += st) s.bres[t] = R.bres[t];
    s.np = R.np;
    s.nstk = R.nstk;
    s.v = R.v;
    w_sync();
    for (int o = 0; o < nops; o++) {
        if (s.nstk <= 0) return CERR_OP;
        if (ops[o].kind == 0) {
            const CRS rs = s.stk[s.nstk - 1];
            s.nstk--;
            w_place(L, s, rs, ops[o].blk, &err);
            if (err) return err;
        } else {
            s.nstk--;
        }
    }
    uint64_t t = 0;
    for (;;) {
        if (s.nstk <= 0) break;
        // core_bres_empty, lane-parallel (exact boolean)
        const long long left = w_sum(C.ntypes, [&](int ty) -> long long { return s.bres[ty] > 0 ? 1 : 0; });
        if (left == 0) break;
        const CRS rs = s.stk[s.nstk - 1];
        s.nstk--;
        const int k = w_pick(L, C, rs, s, mix64(key, t++), &err);
        if (err) return err;
        if (k >= 0) { w_place(L, s, rs, k, &err); if (err) return err; }
    }
    *vc = s.v;
    if (C.score_mode > 0) {
        const double m1 = w_m1(s.placed, s.np);
        const double m2 = w_m2(s.placed, s.np, C.L, C.W);
        *rc = PLP_DADD(PLP_DMUL(C.w1, m1), PLP_DMUL(C.w2, PLP_DSUB(1.0, PLP_DDIV(m2, 100.0))));
    } else {
        *rc = -1.0;
    }
    return CERR_NONE;
}

}  // namespace plpwarp
