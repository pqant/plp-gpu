// plp_stack_val.cpp - LVS engine (value-guided phased local search).
//
// Lineage: a copy of the frozen plp_stack_lns engine (same CLI, same
// invariants) plus phase B1 of LVS_BRIEF.md: a lookahead block evaluation on
// the greedy funnel. Every block admissible for a residual space is ranked,
// on top of volume, by two residual-space criteria: the LOSS VOLUME (sum of
// the volumes of the daughter spaces no box still in stock can fill; want
// small) and the MAXIMUM EFFECTIVE VOLUME (largest fillable daughter-space
// volume; want large). --val-eval 0 keeps every path byte-identical to the
// plp_stack_lns build; 1 = volume-first (this engine's hard-volume discipline
// preserved, criteria order inside volume ties); 2 = loss-first (the
// registered ranking of the transfer plan).
//
// Inherited invariants (unchanged from the frozen engines): every block
// admission re-checks per box 100% support + flush at placement, and the
// final packing is re-verified through the frozen feasibility predicate set
// before any JSON is emitted (exit 2 on failure). Volume stays the hard
// objective; the stability-reward scoring, band emission, GO3 floor, GO4
// archive, DIV RCL and LNS-PERTURB knobs behave exactly as in the frozen
// plp_stack_lns build (their md5 locks are untouched).
//
// Build (macOS/Linux): g++ -O3 -std=c++17 plp_stack_val.cpp -o plp_stack_val
#include "../gpu/plp_common.hpp"
#include "plp_rollout_core.h"
#include "plp_rollout_warp.h"

// V2 Part 2 GPU API (global namespace; implemented in plp_rollout_gpu.cu).
#ifdef PLP_GPU
namespace plpgpu {   // implemented in plp_rollout_gpu.cu
int init(char* msg, size_t msglen);
int set_list(const void* ident, const plpcore::CList& h, unsigned npairs, unsigned nbox,
             char* msg, size_t msglen);
int eval(const plpcore::CCfg& C, const plpcore::CRoot& R, int cap_np, int cap_stk, int cap_list,
         const uint64_t* keys, const unsigned* off, const int* nops, int nleaves,
         const plpcore::COp* ops, unsigned nops_total, long long* vc, double* rc,
         char* msg, size_t msglen);
// V2 Part 3: same contract as eval(), one WARP per leaf (plpwarp::w_eval_leaf)
int evalw(const plpcore::CCfg& C, const plpcore::CRoot& R, int cap_np, int cap_stk, int cap_list,
          const uint64_t* keys, const unsigned* off, const int* nops, int nleaves,
          const plpcore::COp* ops, unsigned nops_total, long long* vc, double* rc,
          char* msg, size_t msglen);
}
#endif

#include <array>
#include <cassert>
#include <ctime>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <unordered_set>

namespace plp {
namespace stack {

// ---------------------------------------------------------------------------
// Blocks
// ---------------------------------------------------------------------------

struct BoxInBlock {
    int ti;
    int x, y, z;          // relative to the envelope reference corner
    int w, d, h;
};

struct Block {
    int mx, my, mz;       // oriented envelope cuboid
    int x2, y2;           // packing-area rear corner (relative to rc)
    long long vol = 0;    // packed box volume
    std::vector<int> cnt; // boxes per type (stock consumption)
    std::vector<BoxInBlock> boxes;
    // Static scoring proxies (P2, computed once per block; never enter
    // block_key/block_less so the mode-0 order stays byte-identical):
    double m1_intra = 1.0;  // avg distinct in-block supporters of elevated boxes
    double lat = 0.0;       // fraction of boxes with >=3 of 4 lateral sides touching
};

// Frozen stability dose from the L1 lineage (GO2_BRIEF scope lock): the
// decoder selection key weights, reused verbatim as the stack-scoring dose.
struct ScoreCfg {
    int mode = 0;               // 0 off | 1 lex tie-break | 2 decoder-style band key
    double w1 = 160.0, w2 = 200.0;
    double band = 0.015;        // guidance band (frozen decoder dose; P2-SWEEP lock)
    double emit_band = 0.015;   // champion-emission band (P2-SWEEP sweep knob)
    double emit_m1_floor = 0.0; // GO3 constrained emission: emit max-volume
                                // candidate with m1_std >= floor (0 = off;
                                // off keeps the banded path byte-identical)
    int archive_k = 0;          // GO4 (GO4_BRIEF): mode-2 in-run candidate
                                // archive size (0 = off; off keeps every path
                                // byte-identical to the GO3 build)
    int rcl_seed = 0;           // DIV (DIV_BRIEF.md, cp-214): GRASP-style
                                // restricted candidate list RNG seed
                                // (0 = off; off keeps every path
                                // byte-identical to the GO4 build)
    double rcl_theta = 0.0;     // DIV: RCL volume window below the best
                                // admissible (0 = off)
    int lns_rounds = 0;         // LNS (DIV_BRIEF.md second edit, cp-215):
                                // destroy-repair rounds after the outer loop
                                // (0 = off; off keeps every path
                                // byte-identical to the plp_stack_div build)
    int lns_k = 6;              // LNS: champion boxes destroyed per round
    int lns_seed = 0;           // LNS: seeded per-round RNG (deterministic)
    int lns_effort = 8;         // LNS: repair greedy effort (find_best_block)
    int val_eval = 0;           // LVS B1 (LVS_BRIEF.md): lookahead block
                                // evaluation on the greedy funnel (0 = off;
                                // off keeps every path byte-identical to the
                                // plp_stack_lns build)
    int seq_rounds = 0;         // LVS B2 (LVS_BRIEF.md): packing-sequence
                                // tabu rounds after the outer loop (0 = off;
                                // off keeps every path byte-identical to the
                                // B1 engine)
    int seq_tenure = 20;        // LVS B2: circular tabu-list size (whole
                                // sequences, no aspiration)
    int seq_seed = 0;           // LVS B2: seeded neighbor RNG (deterministic)
    int val_phases = 0;         // LVS B3 (LVS_BRIEF.md): number of TSA-SEQ
                                // search phases from the table-registered
                                // phase parameter sets (0 = off; off keeps
                                // every path byte-identical to the B2 build).
                                // When > 0 the sequence block runs each phase
                                // as an independent search: restart at the
                                // initial sequence, empty tabu list, per-phase
                                // nIter / nbhType / arrEvalMode (B3 below).
    int v2 = 0;                 // V2: path-keyed RNG (0 = frozen semantics)
    int v2_eval = 0;            // V2 leaf evaluation: 0 inline (DFS),
                                // 1 batch (enumerate -> evaluate -> reduce),
                                // 2 batch with evaluation in REVERSE order
                                // (order-independence proof; same output)
                                // 3 core / 4 core-check (shared core, CPU)
                                // 5 gpu / 6 gpu-check (thread per leaf)
                                // 7 warp / 8 warp-check (warp core, CPU emu)
                                // 9 gpu-warp / 10 gpu-warp-check (warp per leaf)
    struct ValOrient { int w, d, h; };
    std::vector<std::vector<ValOrient>> val_lib;  // per-type distinct
                                                  // orientations (B1 fits test)
    int L = 0, W = 0;
    long long V = 1;
};
inline bool score_on(const ScoreCfg* c) { return c && c->mode > 0; }
inline double score_pr(const Block& b, const ScoreCfg& c) { return c.w1 * b.m1_intra + c.w2 * b.lat; }
inline double score_reward(const std::vector<plp::PlacedBox>& placed, const ScoreCfg& c) {
    return c.w1 * plp::m1_std(placed) + c.w2 * (1.0 - plp::m2_pct(placed, c.L, c.W) / 100.0);
}

// Mode-2 champion selection (decoder cp-164 hard-band discipline, transplanted
// to cross-iteration use): candidates are ranked by RAW VOLUME outside the
// band (vc < vm - band*V, vm = max volume ever seen) and by the frozen METRIC
// inside it (vc >= vm - band*V) - volume-first is a hard gate, the metric
// never buys more than band*V of volume. The scalar key vc + rc*V/100 from the
// decoder scan is NOT valid across iterations whose vc spans 0..V: with
// rc ~ 160*m1 + 200 the reward term reaches 2-5V and pins the champion to an
// early low-volume high-reward packing (smoke: fill collapsed 94 -> 74.3).
// Comparisons are strict so ties keep the earliest candidate (determinism).
// The band fraction is passed explicitly: guidance selections (extend_solution)
// always use the frozen cfg.band; champion emission (run_stage) may widen via
// cfg.emit_band (P2-SWEEP knob, GO2_BRIEF AMENDMENT-2).
inline bool banded_better(long long vc, double rc, long long cv, double cr,
                          long long vm, const ScoreCfg& c, double band) {
    const double lo = (double)vm - band * (double)c.V;
    const bool cin = (double)vc >= lo;
    const bool cin_champ = (double)cv >= lo;
    if (cin && !cin_champ) return true;
    if (!cin && cin_champ) return false;
    if (cin) return rc > cr || (rc == cr && vc > cv);   // metric rank, vol tie-break
    return vc > cv;                                      // both outside: raw volume
}

// One-time static proxies per generated block (O(n^2) inside one block only).
void block_stats(Block& b) {
    const auto& bs = b.boxes;
    std::map<long long, std::vector<const BoxInBlock*>> by_top;
    std::vector<const BoxInBlock*> elev;
    for (const auto& q : bs) {
        by_top[(long long)q.z + q.h].push_back(&q);
        if (q.z > 0) elev.push_back(&q);
    }
    long long tot = 0;
    for (const auto* q : elev) {
        auto it = by_top.find((long long)q->z);
        if (it == by_top.end()) continue;
        for (const auto* s : it->second) {
            long long ox = std::min(q->x + q->w, s->x + s->w) - std::max(q->x, s->x);
            if (ox <= 0) continue;
            long long oy = std::min(q->y + q->d, s->y + s->d) - std::max(q->y, s->y);
            if (oy > 0) tot++;
        }
    }
    b.m1_intra = elev.empty() ? 1.0 : (double)tot / (double)elev.size();
    long long good = 0;
    auto ovl = [](int a0, int a1, int b0, int b1) { return std::min(a1, b1) > std::max(a0, b0); };
    for (const auto& q : bs) {
        int sides = 0;
        for (const auto& p : bs) {
            if (&p == &q) continue;
            bool xz = ovl(q.x, q.x + q.w, p.x, p.x + p.w) && ovl(q.z, q.z + q.h, p.z, p.z + p.h);
            bool yz = ovl(q.y, q.y + q.d, p.y, p.y + p.d) && ovl(q.z, q.z + q.h, p.z, p.z + p.h);
            if (xz && p.x == q.x + q.w) sides |= 1;   // box on the +x face
            if (xz && q.x == p.x + p.w) sides |= 2;   // box on the -x face
            if (yz && p.y == q.y + q.d) sides |= 4;   // box on the +y face
            if (yz && q.y == p.y + p.d) sides |= 8;   // box on the -y face
        }
        if (__builtin_popcount(sides) >= 3) good++;
    }
    b.lat = bs.empty() ? 0.0 : (double)good / (double)bs.size();
}

// Dedupe key per cp-172 design: (envelope, packing area, type multiset).
// (The published construction dedupes on envelope + box set; the packing area and per-type
// counts pin what our support re-check needs, so they join the key.)
using BlockKey = std::vector<long long>;
BlockKey block_key(const Block& b) {
    BlockKey k = {b.mx, b.my, b.mz, b.x2, b.y2};
    for (int c : b.cnt) k.push_back(c);
    return k;
}

bool block_less(const Block& a, const Block& b) {
    if (a.vol != b.vol) return a.vol > b.vol;
    if (a.mx != b.mx) return a.mx > b.mx;
    if (a.my != b.my) return a.my > b.my;
    if (a.mz != b.mz) return a.mz > b.mz;
    if (a.x2 != b.x2) return a.x2 > b.x2;
    if (a.y2 != b.y2) return a.y2 > b.y2;
    return block_key(a) < block_key(b);   // deterministic total order
}

// P2-SWEEP (cp-176) cap retention: same volume discipline as block_less but
// exact-volume ties break toward the frozen stability proxy, so the max_bl
// truncation keeps bridging variants instead of dropping them behind
// same-volume column blocks. Requires block_stats to have run on both sides.
// Strict; residual ties fall through to block_less (earliest-kept).
inline bool block_less_pr(const Block& a, const Block& b, const ScoreCfg& c) {
    if (a.vol != b.vol) return a.vol > b.vol;
    const double sa = score_pr(a, c), sb = score_pr(b, c);
    if (sa != sb) return sa > sb;
    return block_less(a, b);
}

// (ii.1) stock, (ii.2) container fit, (ii.3) contact surfaces,
// (ii.4) min_fr; packing-area condition (Table 1) + height condition per
// combination direction. dir: 0 = b right of a (x), 1 = b behind a (y),
// 2 = b above a (z).
bool try_combine(const Block& a, const Block& b, int dir, const Instance& inst,
                 double min_fr, Block& out) {
    out.cnt = a.cnt;
    for (size_t t = 0; t < b.cnt.size(); t++) {
        out.cnt[t] += b.cnt[t];
        if (out.cnt[t] > inst.items[t].qty) return false;
    }
    if (dir == 0) {                       // b on the right of a
        if (a.mz != b.mz) return false;                    // height condition
        if (a.x2 != a.mx || b.x2 != b.mx) return false;    // Table 1
        if (a.y2 < b.y2) return false;
        if (1LL * a.my * a.mz < 1LL * b.my * b.mz) return false;  // (ii.3)
        out.mx = a.mx + b.mx;
        out.my = std::max(a.my, b.my);
        out.mz = a.mz;
        out.x2 = out.mx;                                  // new packing area
        out.y2 = b.y2;
        out.boxes = a.boxes;
        for (auto q : b.boxes) { q.x += a.mx; out.boxes.push_back(q); }
    } else if (dir == 1) {                // b behind a
        if (a.mz != b.mz) return false;
        if (a.y2 != a.my || b.y2 != b.my) return false;
        if (a.x2 < b.x2) return false;
        if (1LL * a.mx * a.mz < 1LL * b.mx * b.mz) return false;
        out.mx = std::max(a.mx, b.mx);
        out.my = a.my + b.my;
        out.mz = a.mz;
        out.x2 = b.x2;
        out.y2 = out.my;
        out.boxes = a.boxes;
        for (auto q : b.boxes) { q.y += a.my; out.boxes.push_back(q); }
    } else {                              // b above a
        if (a.x2 < b.mx || a.y2 < b.my) return false;      // Table 1 (z)
        if (1LL * a.mx * a.my < 1LL * b.mx * b.my) return false;
        out.mx = std::max(a.mx, b.mx);
        out.my = std::max(a.my, b.my);
        out.mz = a.mz + b.mz;
        out.x2 = b.x2;
        out.y2 = b.y2;
        out.boxes = a.boxes;
        for (auto q : b.boxes) { q.z += a.mz; out.boxes.push_back(q); }
    }
    if (out.mx > inst.L || out.my > inst.W || out.mz > inst.H) return false;
    out.vol = 0;
    for (const auto& q : out.boxes) out.vol += 1LL * q.w * q.d * q.h;
    long long env = 1LL * out.mx * out.my * out.mz;
    return (double)out.vol / (double)env * 100.0 >= min_fr - 1e-9;
}

// Stage-1 list: simple blocks (nx x ny x nz identical boxes, one
// orientation), packing area = full top.
std::vector<Block> gen_simple(const Instance& inst, size_t max_bl, double min_fr,
                              const ScoreCfg* cfg = nullptr) {
    size_t T = inst.items.size();
    std::vector<Block> all;
    for (size_t ti = 0; ti < T; ti++) {
        const Item& it = inst.items[ti];
        if (it.qty <= 0) continue;
        for (const auto& o : plp::orientations(it)) {
            int w = o[0], d = o[1], h = o[2];
            for (int nx = 1; 1LL * nx * w <= inst.L; nx++)
                for (int ny = 1; 1LL * ny * d <= inst.W && 1LL * nx * ny <= it.qty; ny++) {
                    int nzmax = (int)std::min<long long>(inst.H / h, it.qty / (1LL * nx * ny));
                    for (int nz = 1; nz <= nzmax; nz++) {
                        Block b;
                        b.mx = nx * w; b.my = ny * d; b.mz = nz * h;
                        b.x2 = b.mx; b.y2 = b.my;
                        b.vol = 1LL * nx * ny * nz * w * d * h;
                        if ((double)b.vol / (double)(1LL * b.mx * b.my * b.mz) * 100.0 <
                            min_fr - 1e-9) continue;
                        b.cnt.assign(T, 0);
                        b.cnt[ti] = nx * ny * nz;
                        b.boxes.reserve((size_t)nx * ny * nz);
                        for (int i = 0; i < nx; i++)
                            for (int j = 0; j < ny; j++)
                                for (int k = 0; k < nz; k++)
                                    b.boxes.push_back({(int)ti, i * w, j * d, k * h, w, d, h});
                        all.push_back(std::move(b));
                    }
                }
        }
    }
    if (score_on(cfg)) {
        // P2-SWEEP supply side: the max_bl cap bound 71/100 BR1 instances in
        // P1/P2 and volume-only truncation discarded same-volume bridging
        // variants. Compute the static proxies BEFORE the cap and rank with
        // the pr-biased comparator so the kept set holds the more stable
        // same-volume blocks. Mode 0 keeps the byte-identical path below.
        for (auto& b : all) block_stats(b);
        std::sort(all.begin(), all.end(),
                  [&](const Block& a, const Block& b) { return block_less_pr(a, b, *cfg); });
    } else {
        std::sort(all.begin(), all.end(), block_less);
    }
    if (all.size() > max_bl) all.resize(max_bl);
    for (auto& b : all) block_stats(b);   // idempotent for the scored path
    return all;
}

// Stage-2 list: general packing (GP) blocks. Seeds: single oriented boxes
// (definition (i)) plus the stage-1 simple blocks (every simple block is a
// GP block per Sec. 3.3.1). Recursive bottom-up combinations (ii), dedup,
// max_bl cap (biggest-volume candidates kept), volume-descending sort.
std::vector<Block> gen_gp(const Instance& inst, size_t max_bl, double min_fr,
                          const std::vector<Block>& simple, const ScoreCfg* cfg = nullptr) {
    std::vector<Block> all;
    std::set<BlockKey> seen;
    size_t T = inst.items.size();
    auto add = [&](Block&& b) {
        auto res = seen.insert(block_key(b));
        if (!res.second) return;
        all.push_back(std::move(b));
    };
    for (size_t ti = 0; ti < T; ti++) {
        const Item& it = inst.items[ti];
        if (it.qty <= 0) continue;
        for (const auto& o : plp::orientations(it)) {
            int w = o[0], d = o[1], h = o[2];
            if (w > inst.L || d > inst.W || h > inst.H) continue;
            Block b;
            b.mx = w; b.my = d; b.mz = h; b.x2 = w; b.y2 = d;
            b.vol = 1LL * w * d * h;
            b.cnt.assign(T, 0);
            b.cnt[ti] = 1;
            b.boxes.push_back({(int)ti, 0, 0, 0, w, d, h});
            add(std::move(b));
        }
    }
    for (const auto& sb : simple) add(Block(sb));
    if (score_on(cfg)) {
        for (auto& b : all) block_stats(b);   // seeds + simple, pr-sort-ready
        std::sort(all.begin(), all.end(),
                  [&](const Block& a, const Block& b) { return block_less_pr(a, b, *cfg); });
    } else {
        std::sort(all.begin(), all.end(), block_less);
    }
    std::vector<size_t> frontier(all.size());
    for (size_t i = 0; i < all.size(); i++) frontier[i] = i;

    const size_t cand_cap = 8 * max_bl + 64;   // bound candidate memory
    while (!frontier.empty() && all.size() < max_bl) {
        std::vector<Block> cand;
        std::vector<const Block*> pair_src;     // (a,b) ordered pairs, one parent new
        pair_src.reserve(frontier.size() * 2);
        for (size_t fi : frontier) {
            for (size_t j = 0; j < all.size(); j++) {
                // a=frontier, b=all  and  a=all, b=frontier
                for (int dir = 0; dir < 3; dir++) {
                    Block out;
                    out.cnt.clear();
                    if (try_combine(all[fi], all[j], dir, inst, min_fr, out))
                        cand.push_back(std::move(out));
                    if (j != fi) {
                        Block out2;
                        if (try_combine(all[j], all[fi], dir, inst, min_fr, out2))
                            cand.push_back(std::move(out2));
                    }
                }
                if (cand.size() > cand_cap) {
                    // prune stays VOLUME-ONLY (P2-SWEEP): candidate lists run
                    // to 8x the final cap; block_stats on every pre-prune
                    // candidate would explode gen time. The 8x slack keeps
                    // the volume prune statistically safe.
                    std::nth_element(cand.begin(), cand.begin() + (long long)(cand_cap / 2),
                                     cand.end(), block_less);
                    cand.resize(cand_cap / 2);
                }
            }
        }
        if (score_on(cfg)) {
            // stats on surviving candidates only, then pr-biased ranking so
            // the max_bl break in the add loop keeps stable same-volume
            // blocks (cap retention).
            for (auto& b : cand) block_stats(b);
            std::sort(cand.begin(), cand.end(),
                      [&](const Block& a, const Block& b) { return block_less_pr(a, b, *cfg); });
        } else {
            std::sort(cand.begin(), cand.end(), block_less);
        }
        frontier.clear();
        for (auto& b : cand) {
            if (all.size() >= max_bl) break;
            auto res = seen.insert(block_key(b));
            if (!res.second) continue;
            all.push_back(std::move(b));
            frontier.push_back(all.size() - 1);
        }
    }
    if (score_on(cfg)) {
        std::sort(all.begin(), all.end(),
                  [&](const Block& a, const Block& b) { return block_less_pr(a, b, *cfg); });
    } else {
        std::sort(all.begin(), all.end(), block_less);
    }
    for (auto& b : all) block_stats(b);   // idempotent for the scored path
    return all;
}

// ---------------------------------------------------------------------------
// Search state
// ---------------------------------------------------------------------------

struct RS {
    int x, y, z;          // reference corner (nearest to origin)
    int mx, my, mz;       // dimensions
};

struct State {
    std::vector<RS> stk;                    // Rs_stack, back = top
    std::vector<int> bres;                  // free boxes per type
    std::vector<plp::PlacedBox> placed;
    std::vector<plp::FastBox> fast;
    long long v = 0;
};

bool bres_empty(const State& s) {
    for (int c : s.bres) if (c > 0) return false;
    return true;
}

// Support re-check (deviation, see file header): every box either on the
// floor (z == 0) or 100% + flush on tops of already-placed / lower in-block
// boxes. Boxes are tested bottom-up so in-block stacking validates too.
bool block_supported(const Block& bl, const RS& rs, const std::vector<plp::FastBox>& fast) {
    // cp-222 alloc cleanup (LVS_BRIEF priority plan step 1, CPU-only): the two
    // scratch buffers persist across calls (single-threaded process; the only
    // caller is gen_rs_blocklist's admissible check, never re-entered). Sort
    // comparator and iteration order unchanged: byte-ident.
    static std::vector<BoxInBlock> bs;
    static std::vector<plp::FastBox> tmp;
    bs = bl.boxes;
    std::sort(bs.begin(), bs.end(), [](const BoxInBlock& a, const BoxInBlock& b) {
        if (a.z != b.z) return a.z < b.z;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    tmp.clear();
    for (const auto& q : bs) {
        int x = rs.x + q.x, y = rs.y + q.y, z = rs.z + q.z;
        long long s = 0;
        if (z > 0) {
            auto acc = [&](const plp::FastBox& f) {
                if (f.z2 != z) return;
                long long ox = std::min(x + q.w, f.x2) - std::max(x, f.x);
                if (ox <= 0) return;
                long long oy = std::min(y + q.d, f.y2) - std::max(y, f.y);
                if (oy > 0) s += ox * oy;
            };
            for (const auto& f : fast) acc(f);
            for (const auto& f : tmp) acc(f);
            if (s != 1LL * q.w * q.d) return false;
        }
        tmp.push_back({x, y, z, x + q.w, y + q.d, z + q.h});
    }
    return true;
}

// LVS B1 lookahead helpers (all calls are gated on cfg->val_eval, so the
// default path never touches them). Daughter-space geometry mirrors
// update_state's partitioning variants 1/2 + the reduced-space push.
int daughters_of(const RS& rs, const Block& bl, RS* d) {
    int rmx = rs.mx - bl.mx, rmy = rs.my - bl.my, rmz = rs.mz - bl.mz;
    int n = 0;
    auto push = [&](const RS& x) {
        if (x.mx > 0 && x.my > 0 && x.mz > 0) d[n++] = x;
    };
    if (rmx >= rmy) {
        push({rs.x + bl.mx, rs.y, rs.z, rmx, rs.my, rs.mz});
        push({rs.x, rs.y + bl.my, rs.z, bl.mx, rmy, rs.mz});
    } else {
        push({rs.x + bl.mx, rs.y, rs.z, rmx, bl.my, rs.mz});
        push({rs.x, rs.y + bl.my, rs.z, rs.mx, rmy, rs.mz});
    }
    push({rs.x, rs.y, rs.z + bl.mz, bl.x2, bl.y2, rmz});
    return n;
}

// A residual space is fillable when any orientation of any type still in
// stock fits it axis-aligned (the transfer plan's fillable test at
// subdivision level; 100% support is re-checked separately at placement).
bool val_fits(const RS& sp, const std::vector<int>& bres, const ScoreCfg& c) {
    for (size_t t = 0; t < c.val_lib.size(); t++) {
        if (t >= bres.size() || bres[t] <= 0) continue;
        for (const auto& o : c.val_lib[t])
            if (o.w <= sp.mx && o.d <= sp.my && o.h <= sp.mz) return true;
    }
    return false;
}

// loss = total volume of unfillable daughter spaces (want small);
// eff  = largest fillable daughter-space volume (want large).
void val_keys(const RS& rs, const std::vector<int>& bres, const Block& bl,
              const ScoreCfg& c, long long& loss, long long& eff) {
    RS d[3];
    int n = daughters_of(rs, bl, d);
    loss = 0; eff = 0;
    for (int k = 0; k < n; k++) {
        long long vol = 1LL * d[k].mx * d[k].my * d[k].mz;
        if (!val_fits(d[k], bres, c)) loss += vol;
        else if (vol > eff) eff = vol;
    }
}

// generate_rs_blocklist: scan the volume-descending stage list
// front-to-back, collect up to no_succ admissible blocks for (rs, bres);
// admissible = envelope fits + stock free + support re-check at rc.
// DIV (DIV_BRIEF.md, cp-214): per-outer-iteration nonce consumed by the RCL
// shuffle in gen_rs_blocklist. run_stage bumps it once per outer iteration
// so a saturated repeat of the identical greedy takes a different randomized
// branch; with rcl_seed == 0 every path stays byte-identical to GO4.
uint64_t g_rcl_nonce = 0;

// ---------------------------------------------------------------------------
// V2 (GPU-ready semantics, opt-in via --v2). Path-keyed RNG: every RCL draw
// is keyed by its LOGICAL position (stage, iteration, greedy step,
// composition, phase, DFS path, rollout step) instead of the frozen global
// call counter (rcl_call / g_rcl_nonce), so rollouts are order-independent
// and can be evaluated in parallel. With --v2 off nothing below is used and
// the frozen path is byte-identical.
// ---------------------------------------------------------------------------
// RNG primitives: single definition shared with the GPU build
// (plp_rollout_core.h; code identical to the C-2 card).
using plpcore::sm_fin;
using plpcore::mix64;
using plpcore::v2_shuffle;
const uint64_t TAG_OUTER = 0x4F55544552ULL, TAG_LNS = 0x4C4E53ULL,
               TAG_TSA = 0x545341ULL, TAG_PH = 0x5048ULL, TAG_REP = 0x524550ULL;

// OPT-1 (byte-ident scan index): gen_rs_blocklist's front-to-back scan touched
// the full Block struct (~100 B stride) and looped over the dense per-type
// cnt vector (heap pointer chase) for every one of up to max_bl blocks. The
// index keeps the envelope dims in a 16-byte record and only the NONZERO
// (type,count) pairs. Same blocks, same order, same predicate -> identical
// candidate lists and identical RNG consumption. Built once per stage list
// (gen_simple / gen_gp lists are const and live until main returns).
struct BllRec { int mx, my, mz; unsigned co; };
struct BllIndex {
    const Block* base = nullptr;
    size_t n = 0;
    std::vector<BllRec> rec;          // n + 1 records (rec[n].co = end)
    std::vector<int> ct, cc;          // nonzero (type, count) pairs
    std::vector<long long> vol;       // packed volume (list is vol-descending)
    std::vector<int> smx, smy, smz;   // suffix minima of the envelope dims
    bool vol_sorted = true;           // guard: prefix skip only if non-increasing
};
inline const BllIndex& bll_index(const std::vector<Block>& Bll) {
    static BllIndex slot[2];
    static int victim = 0;
    for (const auto& x : slot)
        if (x.base == Bll.data() && x.n == Bll.size()) return x;
    BllIndex& x = slot[victim];
    victim ^= 1;
    x.base = Bll.data(); x.n = Bll.size();
    x.rec.assign(Bll.size() + 1, BllRec{0, 0, 0, 0});
    x.ct.clear(); x.cc.clear();
    for (size_t k = 0; k < Bll.size(); k++) {
        const Block& b = Bll[k];
        x.rec[k] = BllRec{b.mx, b.my, b.mz, (unsigned)x.ct.size()};
        for (size_t t = 0; t < b.cnt.size(); t++)
            if (b.cnt[t] != 0) { x.ct.push_back((int)t); x.cc.push_back(b.cnt[t]); }
    }
    x.rec[Bll.size()].co = (unsigned)x.ct.size();
    // OPT-2 (byte-ident prefix/suffix cuts). A block's packed volume never
    // exceeds its envelope (boxes are disjoint inside it), and an admissible
    // envelope fits inside rs, so vol > rs.mx*rs.my*rs.mz can never be
    // admissible: on a vol-descending list that is a skippable PREFIX.
    // Suffix minima: if rs is smaller than every later envelope on some
    // axis, no later block passes the dims test: the scan may stop there.
    const size_t n = Bll.size();
    x.vol.resize(n);
    x.vol_sorted = true;
    for (size_t k = 0; k < n; k++) {
        x.vol[k] = Bll[k].vol;
        if (k && x.vol[k] > x.vol[k - 1]) x.vol_sorted = false;
    }
    const int BIG = std::numeric_limits<int>::max();
    x.smx.assign(n + 1, BIG); x.smy.assign(n + 1, BIG); x.smz.assign(n + 1, BIG);
    for (size_t k = n; k-- > 0;) {
        x.smx[k] = std::min(x.smx[k + 1], Bll[k].mx);
        x.smy[k] = std::min(x.smy[k + 1], Bll[k].my);
        x.smz[k] = std::min(x.smz[k + 1], Bll[k].mz);
    }
    return x;
}

size_t gen_rs_blocklist(const RS& rs, const std::vector<int>& bres, size_t no_succ,
                        const std::vector<Block>& Bll,
                        const std::vector<plp::FastBox>& fast,
                        std::vector<const Block*>& out, const ScoreCfg* cfg,
                        uint64_t rkey) {
    out.clear();
    if (rs.mx <= 0 || rs.my <= 0 || rs.mz <= 0) return 0;
    size_t i = 0;
    const BllIndex& X = bll_index(Bll);
    const BllRec* R = X.rec.data();
    const int* CT = X.ct.data();
    const int* CC = X.cc.data();
    const int* BR = bres.data();
    auto admissible = [&](size_t k) {
        const BllRec& r = R[k];
        if (r.mx > rs.mx || r.my > rs.my || r.mz > rs.mz) return false;
        for (unsigned p = r.co, e = R[k + 1].co; p < e; p++)
            if (CC[p] > BR[CT[p]]) return false;
        return block_supported(Bll[k], rs, fast);
    };
    // LVS B1: with val_eval the scan widens to a candidate pool (same cap
    // pattern as the RCL pool) so the lookahead can reach beyond the first
    // no_succ admissible blocks; the off path keeps the exact no_succ break.
    const size_t want = (cfg && cfg->val_eval) ? 8 * no_succ + 64 : no_succ;
    if (X.vol_sorted) {   // OPT-2 prefix skip: first k with vol <= rs volume
        const long long rv = 1LL * rs.mx * rs.my * rs.mz;
        size_t lo = 0, hi = Bll.size();
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (X.vol[mid] > rv) lo = mid + 1; else hi = mid;
        }
        i = lo;
    }
    for (; i < Bll.size(); i++) {
        if (rs.mx < X.smx[i] || rs.my < X.smy[i] || rs.mz < X.smz[i]) {
            i = Bll.size();   // OPT-2 suffix cut: nothing from i on fits
            break;
        }
        const Block& bl = Bll[i];
        if (!admissible(i)) continue;
        out.push_back(&bl);
        if (out.size() >= want) break;
    }
    // P2 scoring: complete the volume-tie group of the first (highest-volume)
    // admissible and order the candidate list by (vol desc, proxy desc).
    // Mode 0 keeps the raw front-to-back generation order (byte-identical).
    if (score_on(cfg) && !out.empty()) {
        long long tv = out.front()->vol;
        for (; i < Bll.size() && Bll[i].vol == tv; i++)
            if (admissible(i)) out.push_back(&Bll[i]);
        std::stable_sort(out.begin(), out.end(), [&](const Block* a, const Block* b) {
            if (a->vol != b->vol) return a->vol > b->vol;
            return score_pr(*a, *cfg) > score_pr(*b, *cfg);
        });
    }
    // LVS B1 (default off): rank the pool by the lookahead key. Mode 1 keeps
    // volume first (this engine's hard-objective discipline) and orders by
    // (loss asc, max effective volume desc) inside volume ties; mode 2
    // applies the registered loss-first ranking. Stable: residual ties keep
    // the funnel order, so the whole step is deterministic.
    if (cfg && cfg->val_eval && out.size() > 1) {
        struct ValCand { const Block* b; long long loss, eff; };
        // cp-222 alloc cleanup: persistent scratch (gen_rs_blocklist is never
        // nested); cleared before each use.
        static std::vector<ValCand> v;
        v.clear();
        v.reserve(out.size());
        for (const Block* b : out) {
            ValCand c; c.b = b; c.loss = 0; c.eff = 0;
            val_keys(rs, bres, *b, *cfg, c.loss, c.eff);
            v.push_back(c);
        }
        if (cfg->val_eval >= 3) {
            // Fidelity revision (measured cp-219): the broad pool lets the
            // lookahead reward small blocks and cost ceiling on every smoke
            // instance. Restrict the competition to the arrangement class it
            // was defined on: blocks built from a single stock type compete
            // under the lookahead key INSIDE their class; cross-class order
            // keeps the funnel order untouched. Mode 3 = loss-first,
            // mode 4 = volume-first with (loss, eff) tie-breaks.
            auto type_of = [](const Block& b) {
                int t = -1, n = 0;
                for (size_t i = 0; i < b.cnt.size(); i++)
                    if (b.cnt[i] > 0) { t = (int)i; n++; }
                return n == 1 ? t : -1;      // mixed-type blocks never group
            };
            // cp-222 alloc cleanup: type-indexed persistent scratch vectors
            // replace the per-call std::map (per-node allocations). The map
            // iterated keys ascending; iterating t ascending is identical.
            static std::vector<std::vector<size_t>> slots;
            const size_t ntypes = bres.size();
            if (slots.size() != ntypes) slots.resize(ntypes);
            for (auto& sl : slots) sl.clear();
            for (size_t k = 0; k < v.size(); k++) {
                int t = type_of(*v[k].b);
                if (t >= 0 && (size_t)t < ntypes) slots[t].push_back(k);
            }
            const bool vf = cfg->val_eval == 4;
            static std::vector<size_t> idx, order;
            static std::vector<const Block*> ptrs;
            for (auto& sl : slots) {
                idx = sl;                               // slot positions
                if (idx.size() < 2) continue;
                order = idx;                            // ranked candidate order
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    const ValCand& x = v[a]; const ValCand& y = v[b];
                    if (vf && x.b->vol != y.b->vol) return x.b->vol > y.b->vol;
                    if (x.loss != y.loss) return x.loss < y.loss;
                    if (x.eff != y.eff) return x.eff > y.eff;
                    if (!vf && x.b->vol != y.b->vol) return x.b->vol > y.b->vol;
                    return false;
                });
                ptrs.clear();
                ptrs.reserve(order.size());
                for (size_t k : order) ptrs.push_back(v[k].b);
                std::sort(idx.begin(), idx.end());
                for (size_t j = 0; j < idx.size(); j++) v[idx[j]].b = ptrs[j];
            }
        } else {
            const bool vol_first = cfg->val_eval == 1;
            std::stable_sort(v.begin(), v.end(), [&](const ValCand& a, const ValCand& b) {
                if (vol_first) {
                    if (a.b->vol != b.b->vol) return a.b->vol > b.b->vol;
                } else {
                    if (a.loss != b.loss) return a.loss < b.loss;
                    if (a.eff != b.eff) return a.eff > b.eff;
                }
                if (a.loss != b.loss) return a.loss < b.loss;
                if (a.eff != b.eff) return a.eff > b.eff;
                if (!vol_first && a.b->vol != b.b->vol) return a.b->vol > b.b->vol;
                return false;
            });
        }
        out.clear();
        for (const auto& c : v) {
            out.push_back(c.b);
            if (out.size() >= no_succ) break;
        }
    }
    // DIV RCL (DIV_BRIEF.md): rebuild the successor list from the admissible
    // pool whose volume sits within theta of the best admissible, sampled
    // without replacement under a seeded RNG keyed to the outer-iteration
    // nonce. Deterministic per (seed, nonce); off path untouched above.
    if (score_on(cfg) && !out.empty() && cfg->rcl_seed != 0 && cfg->rcl_theta > 0.0) {
        static uint64_t rcl_call = 0;
        const long long tv = out.front()->vol;
        const long long thr = (long long)((double)tv * (1.0 - cfg->rcl_theta));
        static std::vector<const Block*> pool;   // cp-222 alloc cleanup
        pool.clear();
        const size_t cap = 8 * no_succ + 64;
        for (const Block* b : out) pool.push_back(b);
        for (; i < Bll.size() && Bll[i].vol >= thr && pool.size() < cap; i++)
            if (admissible(i)) pool.push_back(&Bll[i]);
        if (cfg->v2) {   // V2: path-keyed, explicit Fisher-Yates
            v2_shuffle(pool.data(), pool.size(), mix64((uint64_t)cfg->rcl_seed, rkey));
        } else {
            uint64_t s = (uint64_t)cfg->rcl_seed * 0x9E3779B97F4A7C15ULL +
                         (g_rcl_nonce + ++rcl_call) * 0xBF58476D1CE4E5B9ULL;
            s ^= s >> 30; s *= 0xBF58476D1CE4E5B9ULL;
            s ^= s >> 27; s *= 0x94D049BB133111EBULL; s ^= s >> 31;
            std::mt19937_64 rng(s);
            std::shuffle(pool.begin(), pool.end(), rng);
        }
        out.clear();
        for (const Block* b : pool) {
            out.push_back(b);
            if (out.size() >= no_succ) break;
        }
    }
    return out.size();
}

// update_state + generate_daughter_spaces (packing variant:
// partitioning variants 1/2 only, drs_z = min residual reduced to the block
// packing area). Push order: drs_x, drs_y, drs_z (LIFO -> min/top processed
// first, cp-172 design). Returns the number of daughters pushed.
int update_state(State& s, const RS& rs, const Block& bl) {
    s.v += bl.vol;
    for (size_t t = 0; t < bl.cnt.size(); t++) s.bres[t] -= bl.cnt[t];
    for (const auto& q : bl.boxes) {
        int x = rs.x + q.x, y = rs.y + q.y, z = rs.z + q.z;
        s.placed.push_back({x, y, z, q.w, q.d, q.h, q.ti});
        s.fast.push_back({x, y, z, x + q.w, y + q.d, z + q.h});
    }
    int rmx = rs.mx - bl.mx, rmy = rs.my - bl.my, rmz = rs.mz - bl.mz;
    int pushed = 0;
    auto push = [&](const RS& d) {
        if (d.mx > 0 && d.my > 0 && d.mz > 0) { s.stk.push_back(d); pushed++; }
    };
    if (rmx >= rmy) {           // variant 1: drs_x = max (full y,z)
        push({rs.x + bl.mx, rs.y, rs.z, rmx, rs.my, rs.mz});
        push({rs.x, rs.y + bl.my, rs.z, bl.mx, rmy, rs.mz});
    } else {                    // variant 2: drs_y = max (full x,z)
        push({rs.x + bl.mx, rs.y, rs.z, rmx, bl.my, rs.mz});
        push({rs.x, rs.y + bl.my, rs.z, rs.mx, rmy, rs.mz});
    }
    push({rs.x, rs.y, rs.z + bl.mz, bl.x2, bl.y2, rmz});   // min on top
    return pushed;
}

void restore_state(State& s, const RS& rs, const Block& bl, int pushed) {
    for (int k = 0; k < pushed; k++) s.stk.pop_back();
    for (size_t k = 0; k < bl.boxes.size(); k++) { s.placed.pop_back(); s.fast.pop_back(); }
    for (size_t t = 0; t < bl.cnt.size(); t++) s.bres[t] += bl.cnt[t];
    s.v -= bl.vol;
    s.stk.push_back(rs);
}

// complete_solution: greedy largest-block fill until the stack is
// empty or the stock is exhausted.
void complete_solution(State& s, const std::vector<Block>& Bll, const ScoreCfg* cfg,
                       uint64_t lkey) {
    // cp-222 alloc cleanup: persistent scratch (calls are sequential, never
    // nested; gen_rs_blocklist below never re-enters this function).
    static std::vector<const Block*> cands;
    uint64_t t = 0;   // V2 rollout step (one per gen_rs_blocklist call)
    while (!s.stk.empty() && !bres_empty(s)) {
        RS rs = s.stk.back();
        s.stk.pop_back();
        if (gen_rs_blocklist(rs, s.bres, 1, Bll, s.fast, cands, cfg, mix64(lkey, t++)) > 0)
            update_state(s, rs, *cands[0]);
    }
}

// ---------------------------------------------------------------------------
// Tree search: find_best_block + extend_solution
// ---------------------------------------------------------------------------

long long ipow(long long base, int exp) {   // saturates at > 1e18
    long long r = 1;
    for (int i = 0; i < exp; i++) {
        if (r > (long long)4e18 / std::max(1LL, base)) return (long long)4e18;
        r *= base;
    }
    return r;
}

int total_add_blocks(int effort, int min_ns) {   // Eq. (1) + cp-172 cap 6
    int d = 1;
    while (d < 6 && ipow(min_ns, d + 1) <= effort) d++;
    return std::max(1, std::min(6, d));
}

int successors(int effort, int dj, int min_ns) { // Eq. (2)
    int n = 1;
    while (ipow(n + 1, dj) <= effort) n++;
    return std::max(min_ns, n);
}

// V2 batch mode: a leaf is recorded as the op path from the phase root
// (PLACE = pop rs + update_state with Bll[blk]; BYPASS = pop only), its RCL
// key and its first_bl; evaluation replays the path on a copy of the root.
// Ops live in one flat pool (g_ops); a leaf owns [off, off + nops). No fixed
// path-length cap (Part 2 / item 3).
struct LeafOp { int kind; int blk; };          // kind 0 = PLACE, 1 = BYPASS
struct LeafRec { uint64_t key; const Block* first_bl; unsigned off; int nops; };
struct LeafOut { long long vc; double rc; };
static std::vector<LeafRec>* g_enum = nullptr;  // non-null: enumerate only
static std::vector<LeafOp> g_path;
static std::vector<LeafOp> g_ops;               // flat op pool of the current phase

struct Ctx {
    State stmpbest;
    long long stmpbest_v = -1;
    const Block* stmpbest_first = nullptr;  // (i+1)-th block of stmpbest's path
    long long ptmpbest_v = -1;
    const Block* best_first = nullptr;
    // P2 scoring auxiliaries (mode-gated; untouched when mode == 0):
    long long vmax_seen = 0;
    double stmpbest_r = -1.0, ptmpbest_r = -1.0;
};

// cp-222 alloc cleanup: per-depth candidate buffers (cbuf[no_add]) are owned
// by find_best_block instead of being heap-allocated per recursive call.
// Frames at level d read only cbuf[d] while deeper frames use d+1.., and the
// bypass branch (nbl == 0) re-enters at the same level before its own read,
// so sharing by depth is safe. Depth bound: total_add_blocks cap 6.
void extend_solution(State& stmp, int max_add, int no_add, size_t ns,
                     const std::vector<Block>& Bll, Ctx& ctx,
                     const Block* first_bl, const ScoreCfg* cfg,
                     std::vector<const Block*>* cbuf, uint64_t nkey) {
    if (stmp.stk.empty() || bres_empty(stmp) || no_add == max_add) {
        if (g_enum) {   // V2 batch: record the leaf, evaluate later
            LeafRec r;
            r.key = nkey; r.first_bl = first_bl;
            r.off = (unsigned)g_ops.size(); r.nops = (int)g_path.size();
            g_ops.insert(g_ops.end(), g_path.begin(), g_path.end());
            g_enum->push_back(r);
            return;
        }
        State sc = stmp;
        complete_solution(sc, Bll, cfg, nkey);
        long long vc = sc.v;
        bool better_s, better_p;
        if (!score_on(cfg)) {
            better_s = vc > ctx.stmpbest_v;
            better_p = vc > ctx.ptmpbest_v;
        } else if (cfg->mode == 1) {
            // volume hard-first, stability reward only as a tie-break
            double rc = score_reward(sc.placed, *cfg);
            better_s = vc > ctx.stmpbest_v || (vc == ctx.stmpbest_v && rc > ctx.stmpbest_r);
            better_p = vc > ctx.ptmpbest_v || (vc == ctx.ptmpbest_v && rc > ctx.ptmpbest_r);
        } else {
            // decoder-style band discipline (frozen dose): raw volume outside
            // the band, metric-ranked inside it around the max volume ever
            // seen in this selection (hard volume gate, cp-164 semantics).
            ctx.vmax_seen = std::max(ctx.vmax_seen, vc);
            double rc = score_reward(sc.placed, *cfg);
            better_s = banded_better(vc, rc, ctx.stmpbest_v, ctx.stmpbest_r,
                                     ctx.vmax_seen, *cfg, cfg->band);
            better_p = banded_better(vc, rc, ctx.ptmpbest_v, ctx.ptmpbest_r,
                                     ctx.vmax_seen, *cfg, cfg->band);
        }
        if (better_s) {
            ctx.stmpbest = stmp;
            ctx.stmpbest_v = vc;
            ctx.stmpbest_first = first_bl;
            ctx.stmpbest_r = score_on(cfg) ? score_reward(sc.placed, *cfg) : -1.0;
        }
        if (better_p && first_bl != nullptr) {
            ctx.ptmpbest_v = vc;
            ctx.best_first = first_bl;
            ctx.ptmpbest_r = score_on(cfg) ? score_reward(sc.placed, *cfg) : -1.0;
        }
        return;
    }
    std::vector<const Block*>& cands = cbuf[no_add];
    RS top = stmp.stk.back();
    size_t nbl = gen_rs_blocklist(top, stmp.bres, ns, Bll, stmp.fast, cands, cfg, nkey);
    if (nbl == 0) {                       // bypass unfillable residual space
        stmp.stk.pop_back();
        if (g_enum) g_path.push_back({1, -1});
        extend_solution(stmp, max_add, no_add, ns, Bll, ctx, first_bl, cfg, cbuf,
                        mix64(nkey, 1));
        if (g_enum) g_path.pop_back();
        stmp.stk.push_back(top);
        return;
    }
    for (size_t j = 0; j < cands.size(); j++) {
        const Block* b = cands[j];
        RS rs = stmp.stk.back();
        stmp.stk.pop_back();
        int pushed = update_state(stmp, rs, *b);
        if (g_enum) g_path.push_back({0, (int)(b - Bll.data())});
        // Thread the rstop-filling block: it is set once, at the depth-0
        // expansion of the FIRST phase (first_bl == nullptr). Phase j >= 2
        // starts from stmpbest whose path already carries it.
        extend_solution(stmp, max_add, no_add + 1, ns, Bll, ctx,
                        (no_add == 0 && first_bl == nullptr) ? b : first_bl, cfg, cbuf,
                        mix64(nkey, 2 + (uint64_t)j));
        if (g_enum) g_path.pop_back();
        restore_state(stmp, rs, *b, pushed);
    }
}

// V2 batch phase: enumerate -> evaluate -> reduce. The DFS traversal never
// reads ctx (only leaf evaluation writes it), so enumerating first visits
// exactly the frozen leaf sequence. Reduction walks leaves in DFS order and
// applies the frozen leaf logic verbatim (vmax_seen first, then banded
// comparisons; stmpbest is the leaf's PREFIX state, not the completed one).
static void v2_replay(State& s, const LeafRec& r, const std::vector<Block>& Bll) {
    for (int k = 0; k < r.nops; k++) {
        const LeafOp& op = g_ops[(size_t)r.off + (size_t)k];
        if (op.kind == 0) {
            RS rs = s.stk.back();
            s.stk.pop_back();
            update_state(s, rs, Bll[(size_t)op.blk]);
        } else {
            s.stk.pop_back();
        }
    }
}

// ---------------------------------------------------------------------------
// V2 Part 2: shared rollout core (plp_rollout_core.h) on the host, and the
// GPU path. The core receives flat copies of the stage list; layouts of the
// mirrored PODs are asserted identical to the engine types.
// ---------------------------------------------------------------------------
static_assert(sizeof(plpcore::CBox) == sizeof(BoxInBlock) &&
              offsetof(BoxInBlock, ti) == offsetof(plpcore::CBox, ti) &&
              offsetof(BoxInBlock, x) == offsetof(plpcore::CBox, x) &&
              offsetof(BoxInBlock, h) == offsetof(plpcore::CBox, h), "CBox layout");
static_assert(sizeof(plpcore::CRS) == sizeof(RS) &&
              offsetof(RS, x) == offsetof(plpcore::CRS, x) &&
              offsetof(RS, mz) == offsetof(plpcore::CRS, mz), "CRS layout");
static_assert(sizeof(plpcore::CFast) == sizeof(plp::FastBox) &&
              offsetof(plp::FastBox, x) == offsetof(plpcore::CFast, x) &&
              offsetof(plp::FastBox, z2) == offsetof(plpcore::CFast, z2), "CFast layout");
static_assert(sizeof(plpcore::CPlaced) == sizeof(plp::PlacedBox) &&
              offsetof(plp::PlacedBox, x) == offsetof(plpcore::CPlaced, x) &&
              offsetof(plp::PlacedBox, h) == offsetof(plpcore::CPlaced, h) &&
              offsetof(plp::PlacedBox, item_type) == offsetof(plpcore::CPlaced, item_type),
              "CPlaced layout");
static_assert(sizeof(plpcore::COp) == sizeof(LeafOp) &&
              offsetof(LeafOp, kind) == offsetof(plpcore::COp, kind) &&
              offsetof(LeafOp, blk) == offsetof(plpcore::COp, blk), "COp layout");

struct CoreListHost {
    const Block* base = nullptr; size_t n = 0;
    std::vector<int> mx, my, mz, x2, y2, ct, cc, smx, smy, smz;
    std::vector<long long> vol;
    std::vector<unsigned> co, bo;
    std::vector<plpcore::CBox> box;
    std::vector<double> spr;
    plpcore::CList view;
};
static CoreListHost& core_list(const std::vector<Block>& Bll, const ScoreCfg& cfg) {
    static CoreListHost slot[2];
    static int victim = 0;
    for (auto& x : slot)
        if (x.base == Bll.data() && x.n == Bll.size()) return x;
    CoreListHost& H = slot[victim];
    victim ^= 1;
    const size_t n = Bll.size();
    H.base = Bll.data(); H.n = n;
    H.mx.resize(n); H.my.resize(n); H.mz.resize(n); H.x2.resize(n); H.y2.resize(n);
    H.vol.resize(n); H.spr.resize(n);
    H.co.assign(n + 1, 0); H.bo.assign(n + 1, 0);
    H.ct.clear(); H.cc.clear(); H.box.clear();
    int vol_sorted = 1;
    for (size_t k = 0; k < n; k++) {
        const Block& b = Bll[k];
        H.mx[k] = b.mx; H.my[k] = b.my; H.mz[k] = b.mz; H.x2[k] = b.x2; H.y2[k] = b.y2;
        H.vol[k] = b.vol;
        if (k && H.vol[k] > H.vol[k - 1]) vol_sorted = 0;
        H.spr[k] = score_pr(b, cfg);
        H.co[k] = (unsigned)H.ct.size();
        for (size_t t = 0; t < b.cnt.size(); t++)
            if (b.cnt[t] != 0) { H.ct.push_back((int)t); H.cc.push_back(b.cnt[t]); }
        H.bo[k] = (unsigned)H.box.size();
        for (const auto& q : b.boxes) H.box.push_back(plpcore::CBox{q.ti, q.x, q.y, q.z, q.w, q.d, q.h});
    }
    H.co[n] = (unsigned)H.ct.size();
    H.bo[n] = (unsigned)H.box.size();
    const int BIG = std::numeric_limits<int>::max();
    H.smx.assign(n + 1, BIG); H.smy.assign(n + 1, BIG); H.smz.assign(n + 1, BIG);
    for (size_t k = n; k-- > 0;) {
        H.smx[k] = std::min(H.smx[k + 1], Bll[k].mx);
        H.smy[k] = std::min(H.smy[k + 1], Bll[k].my);
        H.smz[k] = std::min(H.smz[k + 1], Bll[k].mz);
    }
    plpcore::CList& V = H.view;
    V.n = (int)n; V.vol_sorted = vol_sorted;
    V.mx = H.mx.data(); V.my = H.my.data(); V.mz = H.mz.data();
    V.x2 = H.x2.data(); V.y2 = H.y2.data(); V.vol = H.vol.data();
    V.co = H.co.data(); V.ct = H.ct.data(); V.cc = H.cc.data();
    V.bo = H.bo.data(); V.box = H.box.data(); V.spr = H.spr.data();
    V.smx = H.smx.data(); V.smy = H.smy.data(); V.smz = H.smz.data();
    return H;
}
static plpcore::CCfg core_cfg(const ScoreCfg& cfg, size_t ntypes) {
    plpcore::CCfg C;
    C.L = cfg.L; C.W = cfg.W; C.ntypes = (int)ntypes;
    C.score_mode = cfg.mode; C.w1 = cfg.w1; C.w2 = cfg.w2;
    C.rcl_seed = cfg.rcl_seed; C.rcl_theta = cfg.rcl_theta;
    return C;
}
static plpcore::CRoot core_root(const State& s) {
    plpcore::CRoot R;
    R.placed = reinterpret_cast<const plpcore::CPlaced*>(s.placed.data());
    R.fast = reinterpret_cast<const plpcore::CFast*>(s.fast.data());
    R.np = (int)s.placed.size();
    R.stk = reinterpret_cast<const plpcore::CRS*>(s.stk.data());
    R.nstk = (int)s.stk.size();
    R.bres = s.bres.data();
    R.v = s.v;
    return R;
}
// Capacity bounds: every placement consumes >= 1 box of remaining stock and
// changes the stack by at most +2 (pop 1, push <= 3).
static void core_caps(const State& s, size_t nblocks, int& cap_np, int& cap_stk, int& cap_list) {
    long long rem = 0;
    for (int c : s.bres) if (c > 0) rem += c;
    cap_np = (int)(s.placed.size() + rem);
    cap_stk = (int)(s.stk.size() + 3 * rem + 8);
    cap_list = (int)(nblocks + 80);
}
static const char* core_err_name(int e) {
    switch (e) {
        case plpcore::CERR_PLACED: return "placed capacity";
        case plpcore::CERR_STK: return "stack capacity";
        case plpcore::CERR_LIST: return "candidate list capacity";
        case plpcore::CERR_OP: return "op replay on empty stack";
        default: return "unknown";
    }
}
static unsigned long long g_v2chk_leaves = 0;   // leaves compared in *-check modes

// (GPU API declared at global scope next to the includes)
static void v2_run_phase(State& stmp, int dj, size_t ns, const std::vector<Block>& Bll,
                         Ctx& ctx, const Block* part_first, const ScoreCfg* cfg,
                         std::vector<const Block*>* cbuf, uint64_t key) {
    static std::vector<LeafRec> leaves;
    static std::vector<LeafOut> outs, outs2;
    leaves.clear();
    g_path.clear();
    g_ops.clear();
    g_enum = &leaves;
    extend_solution(stmp, dj, 0, ns, Bll, ctx, part_first, cfg, cbuf, key);
    g_enum = nullptr;
    outs.assign(leaves.size(), LeafOut{0, -1.0});
    // CPU reference evaluation (engine functions)
    auto eval_one = [&](size_t li, std::vector<LeafOut>& dst) {
        State sc = stmp;
        v2_replay(sc, leaves[li], Bll);
        complete_solution(sc, Bll, cfg, leaves[li].key);
        dst[li].vc = sc.v;
        dst[li].rc = score_on(cfg) ? score_reward(sc.placed, *cfg) : -1.0;
    };
    // Shared rollout core on the host (exact code that runs on the GPU).
    // warp = true: the warp-cooperative core (plp_rollout_warp.h) in its
    // serial host emulation - same batch decomposition as the GPU warp kernel.
    auto eval_core = [&](std::vector<LeafOut>& dst, bool warp) {
        CoreListHost& H = core_list(Bll, *cfg);
        const plpcore::CCfg C = core_cfg(*cfg, stmp.bres.size());
        const plpcore::CRoot R = core_root(stmp);
        int cap_np, cap_stk, cap_list;
        core_caps(stmp, Bll.size(), cap_np, cap_stk, cap_list);
        static std::vector<plpcore::CPlaced> sp;
        static std::vector<plpcore::CFast> sf;
        static std::vector<plpcore::CRS> ss;
        static std::vector<int> sb, so, sq;
        sp.resize((size_t)cap_np); sf.resize((size_t)cap_np); ss.resize((size_t)cap_stk);
        sb.resize(stmp.bres.size() + 1); so.resize((size_t)cap_list); sq.resize((size_t)cap_list);
        plpcore::CState S;
        S.placed = sp.data(); S.fast = sf.data(); S.np = 0; S.cap_np = cap_np;
        S.stk = ss.data(); S.nstk = 0; S.cap_stk = cap_stk;
        S.bres = sb.data(); S.v = 0;
        S.out = so.data(); S.pool = sq.data(); S.cap_list = cap_list;
        const plpcore::COp* OPS = reinterpret_cast<const plpcore::COp*>(g_ops.data());
        for (size_t li = 0; li < leaves.size(); li++) {
            long long vc = 0; double rc = -1.0;
            const int e = warp
                ? plpwarp::w_eval_leaf(H.view, C, R, OPS + leaves[li].off,
                                       leaves[li].nops, leaves[li].key, S, &vc, &rc)
                : plpcore::core_eval_leaf(H.view, C, R, OPS + leaves[li].off,
                                          leaves[li].nops, leaves[li].key, S, &vc, &rc);
            if (e) {
                std::fprintf(stderr, "FATAL: v2 core rollout error %d (%s) at leaf %zu\n",
                             e, core_err_name(e), li);
                std::exit(5);
            }
            dst[li].vc = vc; dst[li].rc = rc;
        }
    };
#ifdef PLP_GPU
    auto eval_gpu = [&](std::vector<LeafOut>& dst, bool warp) {
        CoreListHost& H = core_list(Bll, *cfg);
        char msg[512] = {0};
        if (plpgpu::set_list(H.base, H.view, (unsigned)H.ct.size(), (unsigned)H.box.size(),
                             msg, sizeof msg)) {
            std::fprintf(stderr, "FATAL: v2 gpu set_list: %s\n", msg);
            std::exit(5);
        }
        const plpcore::CCfg C = core_cfg(*cfg, stmp.bres.size());
        const plpcore::CRoot R = core_root(stmp);
        int cap_np, cap_stk, cap_list;
        core_caps(stmp, Bll.size(), cap_np, cap_stk, cap_list);
        static std::vector<uint64_t> keys;
        static std::vector<unsigned> offs;
        static std::vector<int> nops;
        static std::vector<long long> vcs;
        static std::vector<double> rcs;
        const size_t nl = leaves.size();
        keys.resize(nl); offs.resize(nl); nops.resize(nl); vcs.resize(nl); rcs.resize(nl);
        for (size_t li = 0; li < nl; li++) {
            keys[li] = leaves[li].key; offs[li] = leaves[li].off; nops[li] = leaves[li].nops;
        }
        auto* gev = warp ? &plpgpu::evalw : &plpgpu::eval;
        if (gev(C, R, cap_np, cap_stk, cap_list, keys.data(), offs.data(), nops.data(),
                (int)nl, reinterpret_cast<const plpcore::COp*>(g_ops.data()),
                (unsigned)g_ops.size(), vcs.data(), rcs.data(), msg, sizeof msg)) {
            std::fprintf(stderr, "FATAL: v2 gpu eval: %s\n", msg);
            std::exit(5);
        }
        for (size_t li = 0; li < nl; li++) { dst[li].vc = vcs[li]; dst[li].rc = rcs[li]; }
    };
#endif
    // Bitwise comparison (vc exact, rc all 64 bits); any difference is fatal.
    auto check = [&](const std::vector<LeafOut>& ref, const std::vector<LeafOut>& got,
                     const char* what) {
        for (size_t li = 0; li < leaves.size(); li++) {
            if (ref[li].vc != got[li].vc ||
                std::memcmp(&ref[li].rc, &got[li].rc, sizeof(double)) != 0) {
                std::fprintf(stderr,
                    "FATAL: v2 %s mismatch at leaf %zu/%zu key=%016llx nops=%d "
                    "cpu(vc=%lld rc=%.17g) %s(vc=%lld rc=%.17g)\n",
                    what, li, leaves.size(), (unsigned long long)leaves[li].key,
                    leaves[li].nops, ref[li].vc, ref[li].rc, what, got[li].vc, got[li].rc);
                std::exit(5);
            }
        }
        g_v2chk_leaves += leaves.size();
    };
    switch (cfg->v2_eval) {
        case 2: for (size_t li = leaves.size(); li-- > 0;) eval_one(li, outs); break;
        case 3: eval_core(outs, false); break;
        case 4:
            for (size_t li = 0; li < leaves.size(); li++) eval_one(li, outs);
            outs2.assign(leaves.size(), LeafOut{0, -1.0});
            eval_core(outs2, false);
            check(outs, outs2, "core");
            break;
        case 7: eval_core(outs, true); break;
        case 8:
            for (size_t li = 0; li < leaves.size(); li++) eval_one(li, outs);
            outs2.assign(leaves.size(), LeafOut{0, -1.0});
            eval_core(outs2, true);
            check(outs, outs2, "warp");
            break;
#ifdef PLP_GPU
        case 5: eval_gpu(outs, false); break;
        case 6:
            for (size_t li = 0; li < leaves.size(); li++) eval_one(li, outs);
            outs2.assign(leaves.size(), LeafOut{0, -1.0});
            eval_gpu(outs2, false);
            check(outs, outs2, "gpu");
            break;
        case 9: eval_gpu(outs, true); break;
        case 10:
            for (size_t li = 0; li < leaves.size(); li++) eval_one(li, outs);
            outs2.assign(leaves.size(), LeafOut{0, -1.0});
            eval_gpu(outs2, true);
            check(outs, outs2, "gpu-warp");
            break;
#endif
        default: for (size_t li = 0; li < leaves.size(); li++) eval_one(li, outs); break;
    }
    long long best_li = -1;
    for (size_t li = 0; li < leaves.size(); li++) {
        const long long vc = outs[li].vc;
        const double rc = outs[li].rc;
        bool better_s, better_p;
        if (!score_on(cfg)) {
            better_s = vc > ctx.stmpbest_v;
            better_p = vc > ctx.ptmpbest_v;
        } else if (cfg->mode == 1) {
            better_s = vc > ctx.stmpbest_v || (vc == ctx.stmpbest_v && rc > ctx.stmpbest_r);
            better_p = vc > ctx.ptmpbest_v || (vc == ctx.ptmpbest_v && rc > ctx.ptmpbest_r);
        } else {
            ctx.vmax_seen = std::max(ctx.vmax_seen, vc);
            better_s = banded_better(vc, rc, ctx.stmpbest_v, ctx.stmpbest_r,
                                     ctx.vmax_seen, *cfg, cfg->band);
            better_p = banded_better(vc, rc, ctx.ptmpbest_v, ctx.ptmpbest_r,
                                     ctx.vmax_seen, *cfg, cfg->band);
        }
        const Block* fb = leaves[li].first_bl;
        if (better_s) {
            best_li = (long long)li;
            ctx.stmpbest_v = vc;
            ctx.stmpbest_first = fb;
            ctx.stmpbest_r = score_on(cfg) ? rc : -1.0;
        }
        if (better_p && fb != nullptr) {
            ctx.ptmpbest_v = vc;
            ctx.best_first = fb;
            ctx.ptmpbest_r = score_on(cfg) ? rc : -1.0;
        }
    }
    if (best_li >= 0) {
        State st = stmp;
        v2_replay(st, leaves[(size_t)best_li], Bll);
        ctx.stmpbest = std::move(st);
    }
}

// All ordered partitions (compositions) of ta, coarse-to-fine (l asc,
// numeric within l) - mirrors the registered coarse-to-fine partition order.
const std::vector<std::vector<int>>& compositions(int ta) {
    // cp-222 alloc cleanup: the partition list depends on ta alone
    // (1..6 from total_add_blocks); cached per ta, order unchanged.
    static std::vector<std::vector<std::vector<int>>> cache(7);
    static std::vector<char> done(7, 0);
    if (done[ta]) return cache[ta];
    std::vector<std::vector<int>> res;
    int cuts = ta - 1;
    std::vector<int> masks(1 << std::max(0, cuts));
    for (int m = 0; m < (1 << std::max(0, cuts)); m++) masks[m] = m;
    std::stable_sort(masks.begin(), masks.end(), [](int a, int b) {
        int pa = __builtin_popcount(a), pb = __builtin_popcount(b);
        if (pa != pb) return pa < pb;
        return a < b;
    });
    for (int m : masks) {
        std::vector<int> parts;
        int cur = 1;
        for (int c = 0; c < cuts; c++) {
            if (m & (1 << c)) { parts.push_back(cur); cur = 1; }
            else cur++;
        }
        parts.push_back(cur);
        res.push_back(std::move(parts));
    }
    cache[ta] = std::move(res);
    done[ta] = 1;
    return cache[ta];
}

// find_best_block: returns the best block for the top residual space, or
// nullptr when none fits (nbl = 0 special case). s is pure input (paper).
const Block* find_best_block(const State& s, int effort, int min_ns,
                             const std::vector<Block>& Bll, const ScoreCfg* cfg,
                             uint64_t kfbb) {
    // cp-222 alloc cleanup: persistent scratch + per-depth buffer set handed
    // to extend_solution. Only caller is run_stage's sequential loops, so
    // find_best_block is never nested.
    static std::vector<const Block*> cands;
    static std::vector<const Block*> cbuf[8];
    size_t nbl = gen_rs_blocklist(s.stk.back(), s.bres, 2, Bll, s.fast, cands, cfg,
                                  mix64(kfbb, 0));
    if (nbl == 0) return nullptr;
    if (nbl == 1) return cands[0];

    Ctx ctx;
    ctx.ptmpbest_v = s.v;
    int ta = total_add_blocks(effort, min_ns);
    const auto& comps = compositions(ta);
    for (size_t c = 0; c < comps.size(); c++) {
        const auto& parts = comps[c];
        State stmp = s;
        const Block* part_first = nullptr;   // (i+1)-th block of this partition
        for (size_t p = 0; p < parts.size(); p++) {
            const int dj = parts[p];
            ctx.stmpbest = stmp;
            ctx.stmpbest_v = -1;
            ctx.stmpbest_first = part_first;
            ctx.stmpbest_r = -1.0;
            size_t ns = (size_t)successors(effort, dj, min_ns);
            const uint64_t pkey = mix64(mix64(kfbb, 1 + (uint64_t)c), (uint64_t)p);
            if (cfg && cfg->v2 && cfg->v2_eval > 0)
                v2_run_phase(stmp, dj, ns, Bll, ctx, part_first, cfg, cbuf, pkey);
            else
                extend_solution(stmp, dj, 0, ns, Bll, ctx, part_first, cfg, cbuf, pkey);
            stmp = ctx.stmpbest;
            part_first = ctx.stmpbest_first;
        }
    }
    return ctx.best_first;
}

// ---------------------------------------------------------------------------
// Engine (Fig. 3: two stages, doubling search_effort per iteration)
// ---------------------------------------------------------------------------

struct Best {
    long long v = -1;          // max volume ever seen (band reference)
    long long v_owner = -1;    // volume of the emitted packing
    double r_owner = -1.0;     // reward of the emitted packing (mode-1/2 champion)
    double m1_owner = 0.0;     // m1 of the emitted packing (GO3 floor test; 0 = ineligible)
    std::vector<plp::PlacedBox> placed;
};

double now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// GO4 (GO4_BRIEF): in-run candidate archive. The emission path keeps exactly
// one champion per run; the archive records every DISTINCT iteration packing
// (dedup by full-placement hash) so the post-hoc chooser sees a frontier
// instead of a single point. Pruning keeps the Pareto set on (volume, m1,
// -m2) first and fills the remainder by volume desc; ties resolve
// deterministically (m1 desc, m2 asc, insertion order). Off (K == 0) costs
// nothing: run_stage never touches it.
struct ArchItem {
    long long v = 0;
    double m1 = 0.0, m2 = 0.0, r = 0.0;
    unsigned long long hash = 0;
    long long seq = 0;
    std::vector<plp::PlacedBox> placed;
};

struct Archive {
    int K = 64;
    int prune_at = 512;
    long long seq = 0;
    long long distinct_total = 0;
    std::unordered_set<unsigned long long> seen;  // cp-222: membership only (insert/clear)
    std::vector<ArchItem> items;

    static unsigned long long hash_placed(const std::vector<plp::PlacedBox>& p) {
        unsigned long long h = 1469598103934665603ULL;  // FNV-1a 64
        auto mix = [&h](int x) {
            h ^= (unsigned long long)(unsigned int)x;
            h *= 1099511628211ULL;
        };
        mix((int)p.size());
        for (const auto& b : p) { mix(b.item_type); mix(b.x); mix(b.y); mix(b.z); mix(b.w); mix(b.d); mix(b.h); }
        return h;
    }

    void consider(const std::vector<plp::PlacedBox>& placed, long long v,
                  double m1, double m2, double r) {
        const unsigned long long h = hash_placed(placed);
        if (!seen.insert(h).second) return;
        distinct_total++;
        ArchItem it;
        it.v = v; it.m1 = m1; it.m2 = m2; it.r = r; it.hash = h; it.seq = seq++;
        it.placed = placed;
        items.push_back(std::move(it));
        if ((int)items.size() >= prune_at) prune();
    }

    void prune() {
        std::vector<char> dom(items.size(), 0);
        for (size_t i = 0; i < items.size(); i++) {
            if (dom[i]) continue;
            for (size_t j = 0; j < items.size(); j++) {
                if (i == j) continue;
                const ArchItem& a = items[j]; const ArchItem& b = items[i];
                if (a.v >= b.v && a.m1 >= b.m1 && a.m2 <= b.m2 &&
                    (a.v > b.v || a.m1 > b.m1 || a.m2 < b.m2)) { dom[i] = 1; break; }
            }
        }
        std::vector<size_t> front, rest;
        for (size_t i = 0; i < items.size(); i++) (dom[i] ? rest : front).push_back(i);
        auto byv = [this](size_t a, size_t b) {
            const ArchItem& x = items[a]; const ArchItem& y = items[b];
            if (x.v != y.v) return x.v > y.v;
            if (x.m1 != y.m1) return x.m1 > y.m1;
            if (x.m2 != y.m2) return x.m2 < y.m2;
            return x.seq < y.seq;
        };
        std::sort(front.begin(), front.end(), byv);
        std::sort(rest.begin(), rest.end(), byv);
        std::vector<ArchItem> out;
        out.reserve((size_t)K);
        for (size_t i : front) { if ((int)out.size() >= K) break; out.push_back(std::move(items[i])); }
        for (size_t i : rest)  { if ((int)out.size() >= K) break; out.push_back(std::move(items[i])); }
        seen.clear();
        items = std::move(out);
        for (const auto& it : items) seen.insert(it.hash);
    }
};

void run_stage(const Instance& inst, const std::vector<Block>& Bll,
               double stage_limit, int min_ns, Best& best, long long& iterations,
               const ScoreCfg* cfg, int force_effort,
               Archive* arch, int stage_id, long long iters_cap, bool lns_nocap) {
    double t0 = now_s();
    int effort = force_effort > 0 ? force_effort : 1;
    iterations = 0;
    if (Bll.empty()) return;
    // Mode-2 record+emit shared by the outer loop and the LNS rounds
    // (pure code motion: byte-identical behaviour when lns_rounds == 0).
    auto record_and_emit = [&](State& sc) {
        double rc = score_reward(sc.placed, *cfg);
        if (arch)  // GO4: record every distinct iteration packing (no-op when off)
            arch->consider(sc.placed, sc.v, plp::m1_std(sc.placed),
                           plp::m2_pct(sc.placed, cfg->L, cfg->W), rc);
        if (cfg->emit_m1_floor > 0.0) {
            // GO3 constrained emission (GO3_BRIEF bundle item 2): the
            // champion is the highest-VOLUME floor-eligible packing
            // (m1_std >= emit_m1_floor); volume is the objective among
            // eligibles, reward only breaks exact-volume ties. While NO
            // candidate has reached the floor the registered banded
            // emission applies verbatim (fallback), so an unreachable
            // floor degrades to the P2-SWEEP behaviour, never to a
            // worse packing. Strict comparisons; ties keep the earliest.
            const double m1c = plp::m1_std(sc.placed);
            const bool okc = m1c >= cfg->emit_m1_floor;
            const bool okch = best.m1_owner >= cfg->emit_m1_floor;
            if (okc && (!okch || sc.v > best.v_owner ||
                        (sc.v == best.v_owner && rc > best.r_owner))) {
                best.v_owner = sc.v; best.r_owner = rc; best.placed = sc.placed;
                best.m1_owner = m1c;
            } else if (!okc && !okch &&
                       banded_better(sc.v, rc, best.v_owner, best.r_owner,
                                     best.v, *cfg, cfg->emit_band)) {
                best.v_owner = sc.v; best.r_owner = rc; best.placed = sc.placed;
                best.m1_owner = m1c;
            }
        } else if (banded_better(sc.v, rc, best.v_owner, best.r_owner, best.v, *cfg,
                                 cfg->emit_band)) {
            best.v_owner = sc.v; best.r_owner = rc; best.placed = sc.placed;
        }
    };
    do {
        State s;
        s.bres.reserve(inst.items.size());
        for (const auto& it : inst.items) s.bres.push_back(it.qty);
        s.stk.push_back({0, 0, 0, inst.L, inst.W, inst.H});
        std::vector<const Block*> tmp;
        const uint64_t okey = mix64(mix64(TAG_OUTER, (uint64_t)stage_id), (uint64_t)iterations);
        uint64_t g = 0;   // V2 greedy step within this outer iteration
        while (!s.stk.empty()) {
            const Block* bl = find_best_block(s, effort, min_ns, Bll, cfg, mix64(okey, g++));
            RS rs = s.stk.back();
            s.stk.pop_back();
            if (bl != nullptr) update_state(s, rs, *bl);
        }
        if (s.v > best.v) best.v = s.v;
        if (!score_on(cfg)) {
            if (s.v > best.v_owner) { best.v_owner = s.v; best.placed = s.placed; }
        } else if (cfg->mode == 1) {
            double rc = score_reward(s.placed, *cfg);
            if (s.v > best.v_owner || (s.v == best.v_owner && rc > best.r_owner)) {
                best.v_owner = s.v; best.r_owner = rc; best.placed = s.placed;
            }
        } else {
            // decoder D4' band discipline (cp-164 hard-band transplanted):
            // raw volume outside the band, metric rank inside; the champion
            // is re-tested against the moving band every iteration so a
            // champion displaced by a new max volume can be replaced.
            record_and_emit(s);
        }
        if (force_effort <= 0) effort *= 2;
        iterations++;
        g_rcl_nonce++;  // DIV: each outer iteration draws fresh RCL branches
    } while (force_effort <= 0 &&
             (iters_cap > 0 ? iterations < iters_cap : now_s() - t0 < stage_limit));

    // LNS-PERTURB (DIV_BRIEF.md second edit, cp-215): ADDITIVE destroy-repair
    // rounds after the deterministic outer loop. lns_rounds == 0 keeps every
    // existing path byte-identical to the plp_stack_div build. Each round
    // destroys lns_k champion boxes under a seeded RNG, keeps survivors
    // verbatim, seeds the residual-space stack with the destroyed boxes'
    // footprints (region tops capped at the lowest overhanging ORIGINAL box
    // so the seeded regions are pairwise disjoint - overlap would trip the
    // exit-2 final_validate), then completes with the SAME greedy the outer
    // loop uses (find_best_block/update_state). Results flow through the
    // shared record_and_emit (GO4 archive + GO3 emission), so the archive is
    // a superset of the baseline archive and can never regress it.
    if (cfg && arch && score_on(cfg) && cfg->mode == 2 && cfg->lns_rounds > 0 &&
        !best.placed.empty()) {
        const size_t ntypes = inst.items.size();
        const int kd = std::max(1, cfg->lns_k);
        const int eff = cfg->lns_effort > 0 ? cfg->lns_effort : 8;
        uint64_t lbase = (uint64_t)cfg->lns_seed * 0x9E3779B97F4A7C15ULL;
        for (int r = 0; r < cfg->lns_rounds; r++) {
            if (!lns_nocap && now_s() - t0 > stage_limit * 2.0) break;  // bound total runtime
            uint64_t s0 = lbase + (uint64_t)(r + 1) * 0xBF58476D1CE4E5B9ULL;
            s0 ^= s0 >> 30; s0 *= 0xBF58476D1CE4E5B9ULL;
            s0 ^= s0 >> 27; s0 *= 0x94D049BB133111EBULL; s0 ^= s0 >> 31;
            std::mt19937_64 rng(s0);
            const std::vector<plp::PlacedBox>& champ = best.placed;
            std::vector<size_t> pick(champ.size());
            for (size_t i = 0; i < pick.size(); i++) pick[i] = i;
            size_t nk = std::min<size_t>((size_t)kd, pick.size());
            for (size_t i = 0; i < nk; i++)
                std::swap(pick[i], pick[i + rng() % (pick.size() - i)]);
            std::vector<char> gone(champ.size(), 0);
            for (size_t i = 0; i < nk; i++) gone[pick[i]] = 1;
            // Cascade: a survivor resting (partly) on a destroyed box loses
            // its 100% support and would fail the frozen predicate; destroy
            // it too (repeatedly until stable) and return it to stock.
            for (bool changed = true; changed; ) {
                changed = false;
                for (size_t i = 0; i < champ.size(); i++) {
                    if (gone[i] || champ[i].z == 0) continue;
                    const auto& b = champ[i];
                    long long sup = 0;
                    for (size_t j = 0; j < champ.size(); j++) {
                        if (gone[j] || j == i) continue;
                        const auto& u = champ[j];
                        if (u.z + u.h != b.z) continue;
                        long long ox = std::min(b.x + b.w, u.x + u.w) -
                                       std::max(b.x, u.x);
                        if (ox <= 0) continue;
                        long long oy = std::min(b.y + b.d, u.y + u.d) -
                                       std::max(b.y, u.y);
                        if (oy > 0) sup += ox * oy;
                    }
                    if (sup != 1LL * b.w * b.d) { gone[i] = 1; changed = true; }
                }
            }
            State s;
            s.bres.assign(ntypes, 0);  // only destroyed stock is refillable
            for (size_t i = 0; i < champ.size(); i++) {
                if (gone[i]) continue;
                const auto& b = champ[i];
                s.placed.push_back(b);
                s.fast.push_back({b.x, b.y, b.z, b.x + b.w, b.y + b.d, b.z + b.h});
                s.v += 1LL * b.w * b.d * b.h;
            }
            for (size_t i = 0; i < champ.size(); i++) {
                if (!gone[i]) continue;
                const auto& db = champ[i];
                if (db.item_type >= 0 && db.item_type < (int)ntypes)
                    s.bres[db.item_type] += 1;
                int top = inst.H;
                for (const auto& ob : champ) {      // lowest overhanging box
                    if (ob.z < db.z + db.h) continue;
                    if (ob.x >= db.x + db.w || db.x >= ob.x + ob.w) continue;
                    if (ob.y >= db.y + db.d || db.y >= ob.y + ob.d) continue;
                    if (ob.z < top) top = ob.z;
                }
                if (top > db.z)
                    s.stk.push_back({db.x, db.y, db.z, db.w, db.d, top - db.z});
            }
            const uint64_t lkey = mix64(mix64(TAG_LNS, (uint64_t)stage_id), (uint64_t)r);
            uint64_t g = 0;   // V2 repair step
            while (!s.stk.empty()) {
                const Block* bl = find_best_block(s, eff, min_ns, Bll, cfg, mix64(lkey, g++));
                RS rs = s.stk.back();
                s.stk.pop_back();
                if (bl != nullptr) update_state(s, rs, *bl);
            }
            g_rcl_nonce++;  // LNS: each repair draws fresh RCL branches
            record_and_emit(s);
        }
    }

    // TSA-SEQ (LVS_BRIEF.md phase B2): tabu search on packing sequences.
    // Encoding (registered): Ps[k] is the index chosen from the admissible
    // list (capped at maxarr) of the k-th fillable space in the funnel's
    // stack order; unfilled pops consume no position. Decode replays that
    // sequence (1-arr); the double decode replays again with a wider
    // admissible list wherever the sequence leaves a position at default
    // (1+2-arr analog: deeper ArrList class), and the better volume wins. The tabu list stores whole
    // sequences (hashes) in a circular buffer, no aspiration. Neighborhoods:
    // large = fresh random index at a random position; small = cyclic +/-1 at
    // a fixed position. Round count is a FIXED budget (no wall-clock bound),
    // so the whole block is deterministic under a seed; seq_rounds == 0 and
    // val_phases == 0 keep every path byte-identical (the B1/B2 gates).
    if (cfg && arch && score_on(cfg) && cfg->mode == 2 &&
        (cfg->seq_rounds > 0 || cfg->val_phases > 0) && !best.placed.empty()) {
        const size_t maxarr = 16;        // ArrList cap (registered)
        const size_t widearr = 64;       // 1+2-arr analog list cap
        const int NBR = 12;              // neighbors per round (registered)
        uint64_t sbase = (uint64_t)cfg->seq_seed * 0x9E3779B97F4A7C15ULL +
                         0x2545F4914F6CDD1DULL;
        std::mt19937_64 rng(sbase);
        auto decode = [&](const std::vector<int>& ps, bool redeploy,
                          std::vector<int>* caps_out, uint64_t dkey,
                          const ScoreCfg* ccfg = nullptr) {
            const ScoreCfg* dcfg = ccfg ? ccfg : cfg;   // B3 per-phase override
            State s;
            s.bres.reserve(inst.items.size());
            for (const auto& it : inst.items) s.bres.push_back(it.qty);
            s.stk.push_back({0, 0, 0, inst.L, inst.W, inst.H});
            std::vector<const Block*> cands, wide;
            size_t k = 0;
            uint64_t st = 0;   // V2 decode step (one per loop iteration)
            while (!s.stk.empty()) {
                const uint64_t sk = st++;
                RS rs = s.stk.back();
                size_t n = gen_rs_blocklist(rs, s.bres, maxarr, Bll, s.fast, cands, dcfg,
                                            mix64(dkey, 2 * sk));
                if (n == 0) { s.stk.pop_back(); continue; }
                int ia = (k < ps.size()) ? ps[k] : 0;
                if (ia < 0 || (size_t)ia >= n) ia = 0;
                const Block* bl = cands[ia];
                if (redeploy && ia == 0) {   // 1+2-arr analog: the wider list
                    size_t n2 = gen_rs_blocklist(rs, s.bres, widearr, Bll, s.fast, wide, dcfg,
                                                 mix64(dkey, 2 * sk + 1));
                    if (n2 > 0) bl = wide[0];
                }
                s.stk.pop_back();
                if (caps_out) caps_out->push_back((int)n);
                update_state(s, rs, *bl);
                k++;
            }
            return s;
        };
        auto seq_hash = [](const std::vector<int>& ps) {
            unsigned long long h = 1469598103934665603ULL;  // FNV-1a 64
            auto mix = [&h](int x) {
                h ^= (unsigned long long)(unsigned int)x;
                h *= 1099511628211ULL;
            };
            mix((int)ps.size());
            for (int x : ps) mix(x);
            return h;
        };
        std::vector<int> caps;
        const uint64_t tsa_key = mix64(TAG_TSA, (uint64_t)stage_id);
        State s0 = decode(std::vector<int>(), false, &caps, mix64(tsa_key, 0));
        record_and_emit(s0);
        const size_t len = caps.size();
        if (len > 0 && cfg->val_phases == 0) {
            // Seed at the emitted champion: replay the funnel and take, for
            // each stack-order space, the index of the block whose boxes all
            // sit exactly on the champion's placement (0 when no list entry
            // matches). The TSA then searches AROUND the best packing, as
            // the registered source's TSA decodes good sequences; the seed
            // rotation of the wave provides the diversification.
            std::set<std::array<long long, 7>> champ;
            for (const auto& b : best.placed)
                champ.insert({b.item_type, b.x, b.y, b.z, b.w, b.d, b.h});
            std::vector<int> cur;
            {
                State sw;
                sw.bres.reserve(inst.items.size());
                for (const auto& it : inst.items) sw.bres.push_back(it.qty);
                sw.stk.push_back({0, 0, 0, inst.L, inst.W, inst.H});
                std::vector<const Block*> cands;
                size_t k = 0;
                const uint64_t rep_key = mix64(mix64(TAG_REP, (uint64_t)stage_id), 0);
                uint64_t rst = 0;   // V2 replay step
                while (!sw.stk.empty()) {
                    RS rs = sw.stk.back();
                    size_t n = gen_rs_blocklist(rs, sw.bres, maxarr, Bll, sw.fast, cands, cfg,
                                                mix64(rep_key, rst++));
                    if (n == 0) { sw.stk.pop_back(); continue; }
                    int ia = 0;
                    for (size_t c = 0; c < n; c++) {
                        bool all = true;
                        for (const auto& q : cands[c]->boxes) {
                            if (!champ.count({q.ti, rs.x + q.x, rs.y + q.y, rs.z + q.z,
                                              q.w, q.d, q.h})) { all = false; break; }
                        }
                        if (all && cands[c]->boxes.empty()) { all = false; }
                        if (all) { ia = (int)c; break; }
                    }
                    sw.stk.pop_back();
                    cur.push_back(ia);
                    update_state(sw, rs, *cands[ia]);
                }
            }
            const size_t tsz = (size_t)std::max(1, cfg->seq_tenure);
            std::vector<unsigned long long> tablist(tsz, 0);   // 0 = empty slot
            size_t thead = 0;
            for (int r = 0; r < cfg->seq_rounds; r++) {
                long long bestnv = -1;
                bool found = false;
                std::vector<int> bestseq;
                unsigned long long besth = 0;
                State bestst;
                for (int q = 0; q < NBR; q++) {
                    std::vector<int> nb = cur;
                    size_t p = (size_t)(rng() % len);
                    if (nb.size() <= p) nb.resize(p + 1, 0);
                    const int cap = std::max(1, caps[p]);
                    if ((q & 1) == 0) {                        // small: cyclic
                        const int dir = (q & 2) ? 1 : -1;
                        nb[p] = (int)(((long long)nb[p] + dir + cap) % cap);
                    } else {                                   // large: random
                        nb[p] = (int)(rng() % (unsigned)cap);
                    }
                    const unsigned long long hh = seq_hash(nb);
                    bool is_tabu = false;
                    for (unsigned long long t : tablist)
                        if (t == hh) { is_tabu = true; break; }
                    if (is_tabu) continue;
                    const uint64_t nkey = mix64(tsa_key, 1 + (uint64_t)r);
                    State sa = decode(nb, false, nullptr, mix64(nkey, 2 * (uint64_t)q));     // 1-arr
                    State sb = decode(nb, true, nullptr, mix64(nkey, 2 * (uint64_t)q + 1));  // 1+2-arr
                    bool sb_better = sb.v > sa.v;
                    if (std::max(sa.v, sb.v) > bestnv) {
                        bestnv = std::max(sa.v, sb.v);
                        found = true;
                        bestseq = std::move(nb);
                        besth = hh;
                        bestst = sb_better ? std::move(sb) : std::move(sa);
                    }
                }
                if (!found) break;                 // neighborhood tabu-saturated
                tablist[thead] = besth;
                thead = (thead + 1) % tsz;
                cur = std::move(bestseq);
                record_and_emit(bestst);
            }
        }
        if (len > 0 && cfg->val_phases > 0) {
            // LVS B3 (LVS_BRIEF.md phase B3): phase-reset diversification.
            // Runs the packing-sequence TSA as table-registered independent
            // search phases: every phase restarts from the initial sequence
            // (index 0 at all positions = the phase's basic-heuristic decode)
            // with an empty tabu list, per-phase iteration count (nIter), one
            // neighborhood type (nbhType: 0 large / 1 small) and the
            // arrangement-list evaluation class (arrEvalMode: 0 = funnel
            // order, 1 = the measured same-type competition mode --val-eval
            // 4). Registered deviation notes (no native counterpart in this
            // engine, kept as documented no-ops):
            //   cutEvalMode  - the funnel has one deterministic partitioning
            //                  variant, nothing to evaluate between variants.
            //   maxArr       - table values 100/50 never bind: our ArrList
            //                  cap is 16, so the top-maxArr list is a
            //                  superset of ours.
            //   aboveArr     - stacked placements come from the shared block
            //                  library; no per-phase toggle exists.
            //   phMinSupport - the engine ships a single 100%-support
            //                  feasibility protocol (final_validate);
            //                  per-phase support would change the comparison
            //                  class.
            // nbhDecrease is applied as registered: alternative arrangement
            // indices at the change position stay within na/nbhDecrease of
            // the current index. The B2 seq-rounds budget is superseded by
            // the per-phase table budgets when phases are on. Determinism:
            // fixed budgets, one seeded RNG continues across phases.
            static const int ph_niter[6]   = {100, 20, 100, 100, 20, 100};
            static const int ph_nbhtype[6] = {1, 0, 1, 1, 0, 1};   // 1 small, 0 large
            static const int ph_arreval[6] = {1, 1, 1, 0, 1, 1};   // arrEvalMode
            const int nbh_decrease = 3;                             // all phases
            const int np = std::min(cfg->val_phases, 6);
            const size_t tsz = (size_t)std::max(1, cfg->seq_tenure);
            std::vector<unsigned long long> tablist(tsz, 0);
            size_t thead = 0;
            ScoreCfg pcfg = *cfg;            // B3: per-phase evaluation class
            for (int ph = 0; ph < np; ph++) {
                pcfg.val_eval = ph_arreval[ph] ? 4 : 0;
                std::fill(tablist.begin(), tablist.end(), 0ULL);   // empty tabu
                thead = 0;
                std::vector<int> pcaps;                            // phase ArrList lengths
                const uint64_t ph_key = mix64(mix64(TAG_PH, (uint64_t)stage_id), (uint64_t)ph);
                State init = decode(std::vector<int>(), false, &pcaps, mix64(ph_key, 0), &pcfg);
                record_and_emit(init);
                if (pcaps.empty()) continue;
                std::vector<int> cur(pcaps.size(), 0);             // initial sequence
                for (int r = 0; r < ph_niter[ph]; r++) {
                    long long bestnv = -1;
                    bool found = false;
                    std::vector<int> bestseq;
                    unsigned long long besth = 0;
                    State bestst;
                    const uint64_t rkey_ph = mix64(ph_key, 1 + (uint64_t)r);
                    uint64_t an = 0;   // V2 attempt ordinal (tabu early-returns count too)
                    auto attempt = [&](std::vector<int> nb) {
                        const uint64_t ai = an++;
                        const unsigned long long hh = seq_hash(nb);
                        for (unsigned long long t : tablist)
                            if (t == hh) return;                   // tabu, no aspiration
                        State sa = decode(nb, false, nullptr, mix64(rkey_ph, 2 * ai), &pcfg);      // 1-arr
                        State sb = decode(nb, true, nullptr, mix64(rkey_ph, 2 * ai + 1), &pcfg);   // 1+2-arr
                        if (std::max(sa.v, sb.v) > bestnv) {
                            bestnv = std::max(sa.v, sb.v);
                            found = true;
                            bestseq = std::move(nb);
                            besth = hh;
                            bestst = (sb.v > sa.v) ? std::move(sb) : std::move(sa);
                        }
                    };
                    if (ph_nbhtype[ph] == 1) {
                        // small: fixed change position for this iteration,
                        // cycling 0..npr-1; all allowed indices enumerated.
                        const size_t p = (size_t)(r % (long long)pcaps.size());
                        const int cap = std::max(1, pcaps[p]);
                        const int curi = (p < cur.size()) ? cur[p] : 0;
                        if (cap > 1) {
                            const int half = std::max(1, cap / nbh_decrease);
                            const int lo = std::max(0, curi - half);
                            const int hi = std::min(cap - 1, curi + half);
                            for (int ia = lo; ia <= hi; ia++) {
                                if (ia == curi) continue;
                                std::vector<int> nb = cur;
                                if (nb.size() <= p) nb.resize(p + 1, 0);
                                nb[p] = ia;
                                attempt(std::move(nb));
                            }
                        }
                    } else {
                        // large: change position free; index drawn from the
                        // nbhDecrease window around the current index.
                        for (int q = 0; q < NBR; q++) {
                            const size_t p = (size_t)(rng() % pcaps.size());
                            const int cap = std::max(1, pcaps[p]);
                            if (cap <= 1) continue;
                            const int curi = (p < cur.size()) ? cur[p] : 0;
                            const int half = std::max(1, cap / nbh_decrease);
                            const int lo = std::max(0, curi - half);
                            const int hi = std::min(cap - 1, curi + half);
                            const int span = hi - lo;              // window minus self
                            if (span <= 0) continue;
                            int ia = lo + (int)(rng() % (unsigned)span);
                            if (ia >= curi) ia++;                  // skip current index
                            std::vector<int> nb = cur;
                            if (nb.size() <= p) nb.resize(p + 1, 0);
                            nb[p] = ia;
                            attempt(std::move(nb));
                        }
                    }
                    if (!found) break;                              // tabu-saturated
                    tablist[thead] = besth;
                    thead = (thead + 1) % tsz;
                    cur = std::move(bestseq);
                    record_and_emit(bestst);
                }
            }
        }
    }
}

// Final independent audit before any output (GO2_BRIEF "check_feasible_one is
// NOT bypassed"): C2 + C3(TAU) + C1 through the frozen predicate, plus the
// 100%-support invariant. Any failure aborts with exit 2 - invalid packings
// are never emitted.
bool final_validate(const std::vector<plp::PlacedBox>& placed, int L, int W, int H) {
    std::vector<const plp::PlacedBox*> idx(placed.size());
    for (size_t i = 0; i < placed.size(); i++) idx[i] = &placed[i];
    std::sort(idx.begin(), idx.end(), [](const plp::PlacedBox* a, const plp::PlacedBox* b) {
        if (a->z != b->z) return a->z < b->z;
        if (a->y != b->y) return a->y < b->y;
        if (a->x != b->x) return a->x < b->x;
        if (a->w != b->w) return a->w < b->w;
        if (a->d != b->d) return a->d < b->d;
        return a->h < b->h;
    });
    std::vector<plp::FastBox> fast;
    for (const auto* b : idx) {
        plp::Pt o = {b->w, b->d, b->h};
        if (!plp::check_feasible_one(b->x, b->y, b->z, o, fast, L, W, H)) {
            std::fprintf(stderr, "[validate] C1/C2/C3 fail box ti=%d x=%d y=%d z=%d w=%d d=%d h=%d\n",
                         b->item_type, b->x, b->y, b->z, b->w, b->d, b->h);
            return false;
        }
        if (b->z > 0) {                     // 100%-support invariant
            long long s = 0;
            for (const auto& f : fast) {
                if (f.z2 != b->z) continue;
                long long ox = std::min(b->x + b->w, f.x2) - std::max(b->x, f.x);
                if (ox <= 0) continue;
                long long oy = std::min(b->y + b->d, f.y2) - std::max(b->y, f.y);
                if (oy > 0) s += ox * oy;
            }
            if (s != 1LL * b->w * b->d) {
                std::fprintf(stderr, "[validate] support fail box ti=%d x=%d y=%d z=%d w=%d d=%d h=%d sup=%lld\n",
                             b->item_type, b->x, b->y, b->z, b->w, b->d, b->h, s);
                return false;
            }
        }
        fast.push_back({b->x, b->y, b->z, b->x + b->w, b->y + b->d, b->z + b->h});
    }
    return true;
}

}  // namespace stack
}  // namespace plp

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    using namespace plp;
    {   // FP-CONTRACT GUARD (v2): results must not depend on whether the
        // compiler fuses a*b+c into one FMA (aarch64 GCC defaults to
        // -ffp-contract=fast even with -std=c++17; fusion decisions vary with
        // inlining and compiler version, so the last bit of score_reward /
        // banded_better inputs - and through tie-breaks the search path -
        // would depend on the build). Build with -ffp-contract=off.
        // 1+2^-30 and 1-2^-30: exact product 1-2^-60 rounds to 1.0, so the
        // separately rounded sum is 0 while a fused one is -2^-60.
        volatile double ga = 1.0 + 0x1p-30, gb = 1.0 - 0x1p-30, gc = -1.0;
        volatile double gp = ga * gb;
        const double sep = gp + gc;
        const double maybe_fused = ga * gb + gc;
        if (maybe_fused != sep) {
            std::fprintf(stderr, "FATAL: built with FP contraction (FMA fusion); "
                                 "rebuild with -ffp-contract=off\n");
            return 4;
        }
    }
    if (argc < 2) {
        std::fprintf(stderr,
            "usage: %s <instance> [--tlimit 600] [--min-fr 98] [--max-bl 2000]"
            " [--min-ns 3] [--stage-split 1:2] [--scoring off|fsr|fsr-band]"
            " [--band F] [--emit-band F] [--emit-m1-floor F] [--archive K]"
            " [--rcl-seed N] [--rcl-theta F]"
            " [--lns-rounds N] [--lns-k K] [--lns-seed S] [--lns-effort E]"
            " [--val-eval N] [--seq-rounds N] [--seq-tenure T] [--seq-seed S]"
            " [--val-phases N] [--json]\n",
            argv[0]);
        return 1;
    }
    std::string inst_path = argv[1];
    double tlimit = 600.0, min_fr = 98.0;
    size_t max_bl = 2000;
    int min_ns = 3;
    double split1 = 1.0, split2 = 2.0;
    std::string scoring = "off";
    bool as_json = false;
    int dbg_effort = -1;
    int archive_k = 0;
    int rcl_seed = 0;
    double rcl_theta = 0.0;
    int lns_rounds = 0;
    int lns_k = 6;
    int lns_seed = 0;
    int lns_effort = 8;
    int val_eval_arg = 0;
    int seq_rounds_arg = 0, seq_tenure_arg = -1, seq_seed_arg = 0;
    int val_phases_arg = 0;
    double band_arg = -1.0, emit_band_arg = -1.0, emit_m1_floor_arg = -1.0;
    int v2_arg = 0, v2_eval_arg = 0;            // V2 knobs (default: frozen)
    long long iters1_arg = 0, iters2_arg = 0;   // iteration budget (0 = wall-clock)
    bool lns_nocap_arg = false;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(1); }
            return argv[++i];
        };
        if (a == "--tlimit") tlimit = std::stod(val("--tlimit"));
        else if (a == "--min-fr") min_fr = std::stod(val("--min-fr"));
        else if (a == "--max-bl") max_bl = (size_t)std::stoul(val("--max-bl"));
        else if (a == "--min-ns") min_ns = std::stoi(val("--min-ns"));
        else if (a == "--stage-split") {
            std::string v = val("--stage-split");
            auto c = v.find(':');
            if (c == std::string::npos) { std::fprintf(stderr, "bad split\n"); return 1; }
            split1 = std::stod(v.substr(0, c));
            split2 = std::stod(v.substr(c + 1));
        } else if (a == "--scoring") scoring = val("--scoring");
        else if (a == "--band") band_arg = std::stod(val("--band"));
        else if (a == "--emit-band") emit_band_arg = std::stod(val("--emit-band"));
        else if (a == "--emit-m1-floor") emit_m1_floor_arg = std::stod(val("--emit-m1-floor"));
        else if (a == "--archive") archive_k = std::stoi(val("--archive"));
        else if (a == "--rcl-seed") rcl_seed = std::stoi(val("--rcl-seed"));
        else if (a == "--rcl-theta") rcl_theta = std::stod(val("--rcl-theta"));
        else if (a == "--lns-rounds") lns_rounds = std::stoi(val("--lns-rounds"));
        else if (a == "--lns-k") lns_k = std::stoi(val("--lns-k"));
        else if (a == "--lns-seed") lns_seed = std::stoi(val("--lns-seed"));
        else if (a == "--lns-effort") lns_effort = std::stoi(val("--lns-effort"));
        else if (a == "--val-eval") val_eval_arg = std::stoi(val("--val-eval"));
        else if (a == "--seq-rounds") seq_rounds_arg = std::stoi(val("--seq-rounds"));
        else if (a == "--seq-tenure") seq_tenure_arg = std::stoi(val("--seq-tenure"));
        else if (a == "--seq-seed") seq_seed_arg = std::stoi(val("--seq-seed"));
        else if (a == "--val-phases") val_phases_arg = std::stoi(val("--val-phases"));
        else if (a == "--debug-effort") dbg_effort = std::stoi(val("--debug-effort"));
        else if (a == "--v2") v2_arg = 1;
        else if (a == "--v2-eval") {
            std::string m = val("--v2-eval");
            if (m == "inline") v2_eval_arg = 0;
            else if (m == "batch") v2_eval_arg = 1;
            else if (m == "batch-reverse") v2_eval_arg = 2;
            else if (m == "core") v2_eval_arg = 3;
            else if (m == "core-check") v2_eval_arg = 4;
            else if (m == "gpu") v2_eval_arg = 5;
            else if (m == "gpu-check") v2_eval_arg = 6;
            else if (m == "warp") v2_eval_arg = 7;
            else if (m == "warp-check") v2_eval_arg = 8;
            else if (m == "gpu-warp") v2_eval_arg = 9;
            else if (m == "gpu-warp-check") v2_eval_arg = 10;
            else {
                std::fprintf(stderr, "error: --v2-eval inline|batch|batch-reverse|core|core-check|gpu|gpu-check"
                                     "|warp|warp-check|gpu-warp|gpu-warp-check\n");
                return 3;
            }
#ifndef PLP_GPU
            if (v2_eval_arg == 5 || v2_eval_arg == 6 || v2_eval_arg == 9 || v2_eval_arg == 10) {
                std::fprintf(stderr, "error: --v2-eval %s needs the GPU build (-DPLP_GPU)\n", m.c_str());
                return 3;
            }
#endif
        }
        else if (a == "--iters1") iters1_arg = std::stoll(val("--iters1"));
        else if (a == "--iters2") iters2_arg = std::stoll(val("--iters2"));
        else if (a == "--lns-nocap") lns_nocap_arg = true;
        else if (a == "--json") as_json = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    stack::ScoreCfg cfg;
    if (scoring == "off") cfg.mode = 0;
    else if (scoring == "fsr") cfg.mode = 1;
    else if (scoring == "fsr-band") cfg.mode = 2;
    else {
        std::fprintf(stderr, "error: unknown --scoring %s (off|fsr|fsr-band)\n", scoring.c_str());
        return 3;
    }
    if (band_arg >= 0.0) { cfg.band = band_arg; cfg.emit_band = band_arg; }  // compat knob
    if (emit_band_arg >= 0.0) cfg.emit_band = emit_band_arg;                 // sweep knob
    if (emit_m1_floor_arg >= 0.0) cfg.emit_m1_floor = emit_m1_floor_arg;     // GO3 knob
    if (archive_k > 0) cfg.archive_k = archive_k;                             // GO4 knob
    if (rcl_seed != 0) cfg.rcl_seed = rcl_seed;                                // DIV knob
    if (rcl_theta > 0.0) cfg.rcl_theta = rcl_theta;                            // DIV knob
    if (lns_rounds > 0) {                                                      // LNS knobs
        cfg.lns_rounds = lns_rounds;
        cfg.lns_k = lns_k;
        cfg.lns_seed = lns_seed;
        cfg.lns_effort = lns_effort;
    }
    if (v2_eval_arg != 0 && !v2_arg) {
        std::fprintf(stderr, "error: --v2-eval requires --v2\n");
        return 3;
    }
    cfg.v2 = v2_arg;
    cfg.v2_eval = v2_eval_arg;
    if (v2_eval_arg >= 3 && val_eval_arg != 0) {
        std::fprintf(stderr, "error: --v2-eval core/gpu modes require --val-eval 0\n");
        return 3;
    }
#ifdef PLP_GPU
    if (v2_eval_arg == 5 || v2_eval_arg == 6 || v2_eval_arg == 9 || v2_eval_arg == 10) {
        char msg[512] = {0};
        if (plpgpu::init(msg, sizeof msg)) {
            std::fprintf(stderr, "FATAL: v2 gpu init: %s\n", msg);
            return 4;
        }
        std::fprintf(stderr, "[v2gpu] %s\n", msg);
    }
#endif
    if (iters1_arg < 0 || iters2_arg < 0) {
        std::fprintf(stderr, "error: --iters1/--iters2 expect >= 0\n");
        return 3;
    }
    const bool lns_nocap = lns_nocap_arg || iters1_arg > 0 || iters2_arg > 0;
    if (val_eval_arg != 0) cfg.val_eval = val_eval_arg;                        // LVS B1 knob
    if (cfg.val_eval < 0 || cfg.val_eval > 4) {
        std::fprintf(stderr, "error: --val-eval expects 0..4\n");
        return 3;
    }
    if (seq_rounds_arg > 0) {                                                    // LVS B2 knobs
        cfg.seq_rounds = seq_rounds_arg;
        if (seq_tenure_arg > 0) cfg.seq_tenure = seq_tenure_arg;
        cfg.seq_seed = seq_seed_arg;
    }
    if (val_phases_arg != 0) {                                                   // LVS B3 knob
        if (val_phases_arg < 1 || val_phases_arg > 6) {
            std::fprintf(stderr, "error: --val-phases expects 1..6\n");
            return 3;
        }
        cfg.val_phases = val_phases_arg;
    }

    Instance inst;
    try {
        inst = plp::load_instance(inst_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "instance error: %s\n", e.what());
        return 1;
    }

    cfg.L = inst.L; cfg.W = inst.W; cfg.V = 1LL * inst.L * inst.W * inst.H;
    if (cfg.val_eval > 0 || cfg.val_phases > 0) {   // LVS B1/B3: per-type distinct orientations
        for (size_t t = 0; t < inst.items.size(); t++) {
            std::set<long long> seen;
            std::vector<stack::ScoreCfg::ValOrient> lib;
            for (const auto& o : plp::orientations(inst.items[t])) {
                int w = o[0], d = o[1], h = o[2];
                long long key = ((long long)w << 40) | ((long long)d << 20) | (long long)h;
                if (seen.insert(key).second) lib.push_back({w, d, h});
            }
            cfg.val_lib.push_back(std::move(lib));
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    stack::Best best;
    long long it1 = 0, it2 = 0;
    // GO4: one archive shared by both stages; active only with mode-2
    // scoring (GO4_BRIEF mechanism; the chooser post-processes the dump).
    stack::Archive arch;
    const bool arch_on = cfg.archive_k > 0 && cfg.mode == 2;
    if (arch_on) arch.K = cfg.archive_k;
    else if (cfg.archive_k > 0)
        std::fprintf(stderr, "[go4] --archive ignored with --scoring %s (mode-2 only)\n",
                     scoring.c_str());

    // Stage 1: simple blocks only.
    std::vector<stack::Block> simple = stack::gen_simple(inst, max_bl, min_fr, &cfg);
    {
        double lim = tlimit * split1 / (split1 + split2);
        stack::run_stage(inst, simple, lim, min_ns, best, it1, &cfg, dbg_effort,
                         arch_on ? &arch : nullptr, 1, iters1_arg, lns_nocap);
    }
    // Stage 2: general packing blocks (seeds + simple seeds + combinations).
    std::vector<stack::Block> gp = stack::gen_gp(inst, max_bl, min_fr, simple, &cfg);
    {
        double lim = tlimit * split2 / (split1 + split2);
        stack::run_stage(inst, gp, lim, min_ns, best, it2, &cfg, dbg_effort,
                         arch_on ? &arch : nullptr, 2, iters2_arg, lns_nocap);
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (best.placed.empty()) {
        std::fprintf(stderr, "GO2 stack engine produced an empty packing"
                             " (volume %lld)\n", best.v);
    }
    if (!stack::final_validate(best.placed, inst.L, inst.W, inst.H)) {
        std::fprintf(stderr, "FATAL: final packing failed the frozen feasibility"
                             " re-check - refusing to emit\n");
        return 2;
    }

    RunResult r;
    // Deterministic output order.
    auto placed_cmp = [](const PlacedBox& a, const PlacedBox& b) {
        if (a.z != b.z) return a.z < b.z;
        if (a.y != b.y) return a.y < b.y;
        if (a.x != b.x) return a.x < b.x;
        if (a.item_type != b.item_type) return a.item_type < b.item_type;
        if (a.w != b.w) return a.w < b.w;
        if (a.d != b.d) return a.d < b.d;
        return a.h < b.h;
    };
    std::vector<PlacedBox> placed = best.placed;
    std::sort(placed.begin(), placed.end(), placed_cmp);
    for (const auto& b : placed)
        r.placements.push_back({b.item_type, b.x, b.y, b.z, b.w, b.d, b.h});
    r.n_boxes = (int)placed.size();
    r.volume = best.v_owner < 0 ? 0 : best.v_owner;   // volume of the emitted packing
    r.score = stability_score(placed);
    r.fallback = false;
    r.n_passes = (int)(it1 + it2);
    r.time_s = el;
    r.seed = 0;
    r.stab_on = true;                       // emit m1/m2 for the aggregators
    r.m1 = m1_std(placed);
    r.m2 = m2_pct(placed, inst.L, inst.W);

    double fill = 100.0 * (double)r.volume / (double)((long long)inst.L * inst.W * inst.H);
    std::fprintf(stderr, "[go2] %s boxes=%d fill=%.2f%% m1=%.3f m2=%.2f iters=%lld"
                         " t=%.1fs bl1=%zu bl2=%zu scoring=%s\n",
                 inst_path.c_str(), r.n_boxes, fill, r.m1, r.m2,
                 (long long)r.n_passes, el, simple.size(), gp.size(), scoring.c_str());
    if (cfg.v2_eval == 4 || cfg.v2_eval == 6 || cfg.v2_eval == 8 || cfg.v2_eval == 10)
        std::fprintf(stderr, "[v2check] mode=%s leaves_compared=%llu mismatches=0\n",
                     cfg.v2_eval == 4 ? "core" : cfg.v2_eval == 6 ? "gpu"
                     : cfg.v2_eval == 8 ? "warp" : "gpu-warp", stack::g_v2chk_leaves);
    std::fprintf(stderr, "[v2] %s v2=%d v2_eval=%d it1=%lld it2=%lld iters1=%lld iters2=%lld lns_nocap=%d\n",
                 inst_path.c_str(), cfg.v2, cfg.v2_eval, (long long)it1, (long long)it2,
                 iters1_arg, iters2_arg, (int)lns_nocap);
    if (cfg.val_eval > 0 || cfg.seq_rounds > 0 || cfg.val_phases > 0)
        std::fprintf(stderr, "[lvs] %s val_eval=%d seq_rounds=%d val_phases=%d\n",
                     inst_path.c_str(), cfg.val_eval, cfg.seq_rounds, cfg.val_phases);

    std::string out_js = to_json(r);
    if (arch_on) {
        // GO4 dump: deterministic order, frozen re-check per candidate; an
        // invalid archived packing is dropped and counted (never emitted).
        std::sort(arch.items.begin(), arch.items.end(),
                  [](const stack::ArchItem& x, const stack::ArchItem& y) {
                      if (x.v != y.v) return x.v > y.v;
                      if (x.m1 != y.m1) return x.m1 > y.m1;
                      if (x.m2 != y.m2) return x.m2 < y.m2;
                      return x.seq < y.seq;
                  });
        std::ostringstream c;
        int cands_valid = 0, cands_dropped = 0;
        c << ", \"archive_distinct\": " << arch.distinct_total << ", \"cands\": [";
        for (const auto& it : arch.items) {
            if (!stack::final_validate(it.placed, inst.L, inst.W, inst.H)) {
                cands_dropped++;
                continue;
            }
            std::vector<PlacedBox> sp = it.placed;
            std::sort(sp.begin(), sp.end(), placed_cmp);
            if (cands_valid) c << ", ";
            c << "{\"v\": " << it.v
              << ", \"m1\": " << py_repr(it.m1)
              << ", \"m2\": " << py_repr(it.m2)
              << ", \"reward\": " << py_repr(it.r)
              << ", \"placements\": [";
            for (size_t i = 0; i < sp.size(); i++) {
                const auto& b = sp[i];
                if (i) c << ", ";
                c << "[" << b.item_type << ", " << b.x << ", " << b.y << ", " << b.z
                  << ", " << b.w << ", " << b.d << ", " << b.h << "]";
            }
            c << "]}";
            cands_valid++;
        }
        c << "]";
        out_js.insert(out_js.size() - 1, c.str());  // before the closing brace
        std::fprintf(stderr, "[go4] %s archive distinct=%lld valid=%d dropped=%d\n",
                     inst_path.c_str(), (long long)arch.distinct_total,
                     cands_valid, cands_dropped);
    }
    if (as_json) std::printf("%s\n", out_js.c_str());
    return 0;
}
