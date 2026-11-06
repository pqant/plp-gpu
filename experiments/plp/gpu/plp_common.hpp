// plp_common.hpp -- 3D-PLP decoder core (gate 3.3).
//
// Single source of truth shared by the host build (plp_gpu.cpp) and the CUDA
// build (plp_gpu.cu). Bit-compatible with the Python CPU baseline
// (../plp/solver.py, gate 3.2): with eps = 0 and one pass, placements,
// stability score (bit-equal double), and every deterministic JSON field must
// equal `python -m plp.solver --single-pass --eps 0 --no-theta --json`.
//
// Bit-compatibility rules honored here:
//  * floating-point expressions mirror the Python source 1:1 (same operand
//    order, IEEE-754 double, no FMA contraction -- builds use -ffp-contract=off)
//  * integer arithmetic stays in integers (long long) until the exact spot
//    where Python converts to float
//  * the MT19937 stream mirrors CPython random.Random(int) bit for bit
//    (verified with --selftest against CPython)
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace plp {

// Approved parameters (spec D3/D4'/D6/D7/D8) -- identical to solver.py.
constexpr double MU = 0.2;
constexpr double A_LAT_G = 0.3;   // a_lat = 0.3 g; g cancels in FSR
constexpr double TAU = 0.5;
constexpr double THETA = 0.9;
constexpr double RHO = 50.0;      // kg/m3
constexpr double EPS_QUALITY = 0.3;

// ---------------------------------------------------------------------------
// Instance + parser (thpack "original" format, mirrors ../plp/parser.py)
// ---------------------------------------------------------------------------

struct Item {
    int l, w, h;
    bool lf, wf, hf;
    int qty;
    long long volume() const { return 1LL * l * w * h; }
};

struct Instance {
    int L, W, H;
    std::vector<Item> items;
};

class InstanceFormatError : public std::runtime_error {
public:
    explicit InstanceFormatError(const std::string& m) : std::runtime_error(m) {}
};

std::vector<Instance> parse(const std::string& text) {
    // whitespace-tokenize line by line (like parser.py: non-empty lines only)
    std::vector<std::vector<std::string>> toks;
    {
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            // strip trailing \r
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.find_first_not_of(" \t") == std::string::npos) continue;
            std::istringstream ls(line);
            std::vector<std::string> t;
            std::string w;
            while (ls >> w) t.push_back(w);
            if (!t.empty()) toks.push_back(std::move(t));
        }
    }
    if (toks.empty()) throw InstanceFormatError("empty file");
    auto to_int = [](const std::string& s, const char* what) -> long long {
        char* end = nullptr;
        long long v = std::strtoll(s.c_str(), &end, 10);
        if (end == s.c_str() || *end != '\0')
            throw InstanceFormatError(std::string("not an integer: ") + s + " (" + what + ")");
        return v;
    };
    long long P = to_int(toks[0][0], "instance count");
    if (P <= 0 || toks.size() < 2)
        throw InstanceFormatError("instance count must be >= 1");
    std::vector<Instance> out;
    size_t pos = 1;
    for (long long p = 0; p < P; p++) {
        if (pos >= toks.size() || toks[pos].size() > 2)
            throw InstanceFormatError("malformed problem line");
        pos++;
        if (pos >= toks.size() || toks[pos].size() != 3)
            throw InstanceFormatError("container line must have 3 dimensions");
        long long L = to_int(toks[pos][0], "container dimension");
        long long W = to_int(toks[pos][1], "container dimension");
        long long H = to_int(toks[pos][2], "container dimension");
        if (L <= 0 || W <= 0 || H <= 0)
            throw InstanceFormatError("container dimensions must be positive");
        pos++;
        if (pos >= toks.size() || toks[pos].size() != 1)
            throw InstanceFormatError("type-count line must be a single integer");
        long long n = to_int(toks[pos][0], "type count");
        pos++;
        std::vector<Item> items;
        for (long long k = 1; k <= n; k++) {
            if (pos >= toks.size())
                throw InstanceFormatError("instance truncated");
            const auto& t = toks[pos];
            pos++;
            if (t.size() != 8)
                throw InstanceFormatError("item line must have 8 tokens");
            if (to_int(t[0], "item index") != k)
                throw InstanceFormatError("item index must be sequential");
            long long dl = to_int(t[1], "item dimension");
            long long dw = to_int(t[3], "item dimension");
            long long dh = to_int(t[5], "item dimension");
            if (dl <= 0 || dw <= 0 || dh <= 0)
                throw InstanceFormatError("item dimensions must be positive");
            if ((t[2] != "0" && t[2] != "1") || (t[4] != "0" && t[4] != "1") || (t[6] != "0" && t[6] != "1"))
                throw InstanceFormatError("orientation flags must be 0/1");
            long long qty = to_int(t[7], "item qty");
            if (qty < 0) throw InstanceFormatError("item qty must be >= 0");
            items.push_back({(int)dl, (int)dw, (int)dh, t[2] == "1", t[4] == "1",
                             t[6] == "1", (int)qty});
        }
        out.push_back({(int)L, (int)W, (int)H, std::move(items)});
    }
    if (pos != toks.size())
        throw InstanceFormatError("trailing data after last instance");
    return out;
}

Instance load_instance(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw InstanceFormatError("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    auto v = parse(ss.str());
    if (v.size() != 1) throw InstanceFormatError("expected exactly 1 instance, got " + std::to_string(v.size()));
    return v[0];
}

// ---------------------------------------------------------------------------
// PyRng -- bit-compatible with CPython random.Random(int seed)
//
//   seed:     init_by_64bit (CPython int-seed path: "all bits are used")
//   random(): a = next() >> 5 (27 bits), b = next() >> 19 (15 bits),
//             (a * 2^26 + b) / 2^53                      (MersenneTwister_random)
//   randrange(n): _randbelow_with_getrandbits -- k = n.bit_length(),
//             r = next() >> (32-k), reject while r >= n
// Verified against CPython with --selftest (rng block).
// ---------------------------------------------------------------------------

class PyRng {
public:
    // CPython random.Random(int) [v3.11.15 _randommodule.c]: n = |seed|,
    // key = little-endian 32-bit chunks of n, init_by_array(key) -- pre-seed
    // 19650218U, matsumoto's two passes, mt[0] = 0x80000000U. Verified word
    // for word against random.Random(s).getstate() for 8 seeds.
    explicit PyRng(uint64_t seed) {
        uint64_t n = seed;                 // project seeds are non-negative
        size_t bits = 0;
        for (uint64_t t = n; t; t >>= 1) bits++;
        size_t keyused = (bits == 0) ? 1 : ((bits - 1) / 32 + 1);
        std::vector<uint32_t> key(keyused);
        for (size_t j = 0; j < keyused; j++) key[j] = (uint32_t)(n >> (32 * j));
        init_by_array(key);
    }

    // CPython random_random (genrand_res53): a = g() >> 5 (27 bits),
    // b = g() >> 6 (26 bits), (a*2^26 + b) * 2^-53.
    double random() {
        uint32_t a = genrand32() >> 5;
        uint32_t b = genrand32() >> 6;
        return (a * 67108864.0 + (double)b) * (1.0 / 9007199254740992.0);
    }

    // CPython Random.randrange(n) for 0 < n (int stop form)
    int randrange(int n) {
        int k = 32 - __builtin_clz((unsigned)n);   // bit_length(n), n > 0
        int r = getrandbits(k);
        while (r >= n) r = getrandbits(k);
        return r;
    }

    // Self-test hooks
    uint32_t getrandbits(int k) { return genrand32() >> (32 - k); }  // 1 <= k <= 32
    uint32_t next() { return genrand32(); }

private:
    uint32_t mt_[624];
    int mti_;

    void init_genrand(uint32_t s) {
        mt_[0] = s;
        for (int i = 1; i < 624; i++)
            mt_[i] = 1812433253u * (mt_[i - 1] ^ (mt_[i - 1] >> 30)) + (uint32_t)i;
        mti_ = 624;
    }

    // CPython init_by_array (matsumoto reference, verbatim semantics).
    void init_by_array(const std::vector<uint32_t>& key) {
        size_t keyused = key.size();
        init_genrand(19650218u);
        size_t i = 1, j = 0;
        size_t k = (624 > keyused) ? 624 : keyused;
        for (; k; k--) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525u))
                     + key[j] + (uint32_t)j;
            i++; j++;
            if (i >= 624) { mt_[0] = mt_[623]; i = 1; }
            if (j >= keyused) j = 0;
        }
        for (k = 623; k; k--) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941u))
                     - (uint32_t)i;
            i++;
            if (i >= 624) { mt_[0] = mt_[623]; i = 1; }
        }
        mt_[0] = 0x80000000u;   // MSB set: non-zero initial array
        mti_ = 624;             // CPython: index stays at N after init_by_array
    }

    uint32_t genrand32() {
        if (mti_ >= 624) {
            for (int i = 0; i < 624; i++) {
                uint32_t y = (mt_[i] & 0x80000000u) | (mt_[(i + 1) % 624] & 0x7fffffffu);
                mt_[i] = mt_[(i + 397) % 624] ^ (y >> 1);
                if (y & 1u) mt_[i] ^= 0x9908b0dfu;
            }
            mti_ = 0;
        }
        uint32_t y = mt_[mti_++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= y >> 18;
        return y;
    }
};

// ---------------------------------------------------------------------------
// Core decoder semantics (mirror of ../plp/solver.py)
// ---------------------------------------------------------------------------

struct PlacedBox {
    int x, y, z, w, d, h;
    int item_type;
};

struct FastBox {
    int x, y, z, x2, y2, z2;   // z2 == z + h (top level)
};

using Pt = std::array<int, 3>;   // candidate point (x, y, z)

// D1: parser order, dedup (a cube yields one). Mirrors allowed_orientations +
// the dedup in solver.orientations.
inline std::vector<Pt> orientations(const Item& it) {
    std::vector<Pt> out;
    auto add = [&](int w, int d, int h) {
        for (const auto& p : out)
            if (p[0] == w && p[1] == d && p[2] == h) return;
        out.push_back({w, d, h});
    };
    if (it.lf) { add(it.w, it.h, it.l); add(it.h, it.w, it.l); }
    if (it.wf) { add(it.l, it.h, it.w); add(it.h, it.l, it.w); }
    if (it.hf) { add(it.l, it.w, it.h); add(it.w, it.l, it.h); }
    return out;
}

// candidate list invariant: sorted by (z, y, x), unique. Mirrors
// `sorted(set, key=(z,y,x))`.
inline void sort_dedup_pt(std::vector<Pt>& v) {
    std::sort(v.begin(), v.end(), [](const Pt& a, const Pt& b) {
        if (a[2] != b[2]) return a[2] < b[2];
        if (a[1] != b[1]) return a[1] < b[1];
        return a[0] < b[0];
    });
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

// C1+C2+C3 feasibility of one (candidate, orientation) pair against the
// current placement. Mirrors the per-candidate loop in decode_pass exactly
// (C2 early-exit, then C3, then C1). Order-independent across pairs, so the
// CUDA build parallelizes it one thread per pair.
inline bool check_feasible_one(int x, int y, int z, const Pt& o,
                               const std::vector<FastBox>& fast,
                               int L, int W, int H) {
    int w = o[0], d = o[1], h = o[2];
    if (x + w > L || y + d > W || z + h > H) return false;          // C2
    if (z > 0) {
        long long s = 0;
        for (const auto& b : fast) {
            if (b.z2 == z) {
                long long ox = std::min((long long)x + w, (long long)b.x2) - std::max(x, b.x);
                if (ox > 0) {
                    long long oy = std::min((long long)y + d, (long long)b.y2) - std::max(y, b.y);
                    if (oy > 0) s += ox * oy;
                }
            }
        }
        // Python: s / (w * d) < TAU  (int/int -> one correctly-rounded double)
        if ((double)s / (double)(w * d) < TAU) return false;        // C3
    }
    for (const auto& b : fast) {
        if (x < b.x2 && b.x < x + w && y < b.y2 && b.y < y + d
            && z < b.z2 && b.z < z + h) return false;               // C1
    }
    return true;
}

// Feasibility backend: fills bits[ci * ors.size() + oi]. Host and CUDA builds
// provide different implementations; results must be bit-identical (that IS
// the gate 3.3 parity check, end-to-end).
struct FeasibilityBackend {
    virtual ~FeasibilityBackend() = default;
    virtual std::vector<uint8_t> check_all(const std::vector<Pt>& cand,
                                           const std::vector<Pt>& ors,
                                           const std::vector<FastBox>& fast,
                                           int L, int W, int H) = 0;
};

// D2: (type, copy) sequence. 'volume': (-volume, type, copy); 'input': file order.
inline std::vector<std::pair<int, int>> item_sequence(const Instance& inst, const std::string& order) {
    std::vector<std::pair<int, int>> seq;
    for (size_t ti = 0; ti < inst.items.size(); ti++)
        for (int c = 0; c < inst.items[ti].qty; c++)
            seq.push_back({(int)ti, c});
    if (order == "volume") {
        std::sort(seq.begin(), seq.end(), [&](const auto& a, const auto& b) {
            long long va = inst.items[a.first].volume(), etc = inst.items[b.first].volume();
            if (va != etc) return va > etc;
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
    } else if (order != "input") {
        throw std::invalid_argument("unknown order " + order);
    }
    return seq;
}

// D4'/D5/D6: per-box FSR on a completed packing. Mirrors compute_fsr 1:1,
// including float op order: ((MU/A_LAT_G) * load[i]) / m[i],
// load[j] += (load[k] * a) / total.
inline std::vector<double> compute_fsr(const std::vector<PlacedBox>& placed) {
    int n = (int)placed.size();
    std::vector<double> m(n), load(n);
    for (int i = 0; i < n; i++)
        m[i] = RHO * (double)(1LL * placed[i].w * placed[i].d * placed[i].h) / 1.0e6;
    load = m;
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    // Python: sorted(range(n), key=lambda i: -placed[i].z)  (stable)
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        return placed[a].z > placed[b].z;
    });
    for (int k : idx) {
        const auto& bk = placed[k];
        std::vector<std::pair<int, long long>> areas;
        for (int j = 0; j < n; j++) {
            if (j == k || placed[j].z + placed[j].h != bk.z) continue;
            long long ox = std::min((long long)bk.x + bk.w, (long long)placed[j].x + placed[j].w)
                           - std::max(bk.x, placed[j].x);
            if (ox <= 0) continue;
            long long oy = std::min((long long)bk.y + bk.d, (long long)placed[j].y + placed[j].d)
                           - std::max(bk.y, placed[j].y);
            if (oy > 0) areas.push_back({j, ox * oy});
        }
        long long total = 0;
        for (auto& a : areas) total += a.second;
        if (total > 0)
            for (auto& [j, a] : areas)
                load[j] += load[k] * (double)a / (double)total;
    }
    std::vector<double> fsr(n);
    for (int i = 0; i < n; i++)
        fsr[i] = (MU / A_LAT_G) * load[i] / m[i];
    return fsr;
}

// Fraction of boxes with FSR >= 1 (empty packing -> 0.0), mirrors stability_score.
inline double stability_score(const std::vector<PlacedBox>& placed) {
    if (placed.empty()) return 0.0;
    auto fsr = compute_fsr(placed);
    int c = 0;
    for (double f : fsr) if (f >= 1.0) c++;
    return (double)c / (double)placed.size();
}

// ---------------------------------------------------------------------------
// cp-159: stability reward (published interlocking metrics at selection time).
// The search objective itself is untouched (decode + FSR acceptance); the
// weights only re-rank the accepted pool at D4' best-selection. Units are
// percent-of-container-volume:
//   key = volume + (w1*M1 + w2*(1 - M2/100)) * (L*W*H/100)
// With w1 = w2 = 0 the selection is bit-identical to frozen D4' (the metric
// code below never runs). See fullcampaign/STABILITY_REWARD_BRIEF.md.
// ---------------------------------------------------------------------------

struct StabilityWeights {
    double w1 = 0.0, w2 = 0.0;   // cp-159 selection reward (best-packing key)
    double ls = 0.0, ll = 0.0;   // cp-160 interlock guidance (decoder pick)
    double tau = 1.0;            // cp-162 Arm G roulette weight temperature
                                 // (1.0 = frozen v3b 1+score_q behavior)
    double band = -1.0;          // cp-164 program H: hard metric-eligibility
                                 // band as a FRACTION of container volume
                                 // (--stab-band F; volume >= vmax - F*V);
                                 // -1 = derived (4|w1| + |w2|) percent. Not
                                 // part of on()/lock_on(); host-only.
    int guide_rows = 0;          // cp-166 program I (PATH-A): number of LAST
                                 // device rows guided (--guide-rows N; rows
                                 // [0, K-N) frozen, [K-N, K) guided). 0 = off
                                 // (byte-identical to v5); validated <= K at
                                 // device init. The CPU oracle ACCEPTS but
                                 // does not replicate device guidance. Not
                                 // part of on()/lock_on().
    int guide_all = 0;           // cp-166: --guide-scope all (1) vs eps (0);
                                 // all = every pick (anchor included) takes
                                 // the guided argmax, eps = only the eps
                                 // branch (anchor stays feas[0]).
    bool on() const { return w1 != 0.0 || w2 != 0.0; }
    bool lock_on() const { return ls != 0.0 || ll != 0.0; }
};

// M1 (Bischoff & Ratcliff 1995, standard variant; higher better): average
// number of distinct supporting boxes over elevated boxes (z > 0). s supports
// b when top(s) == bottom(b) and the xy overlap has positive area. Mirrors
// blockproof/m1_metric.py::m1_for_placement(refined=False) 1:1 (integer
// coordinates make the EPS comparisons exact plane/area tests).
inline double m1_std(const std::vector<PlacedBox>& placed) {
    std::unordered_map<long long, std::vector<const PlacedBox*>> by_top;
    std::vector<const PlacedBox*> elevated;
    for (const auto& b : placed) {
        by_top[(long long)b.z + b.h].push_back(&b);
        if (b.z > 0) elevated.push_back(&b);
    }
    if (elevated.empty()) return 0.0;
    long long total = 0;
    for (const auto* b : elevated) {
        auto it = by_top.find((long long)b->z);
        if (it == by_top.end()) continue;
        for (const auto* s : it->second) {
            int ox = std::min(b->x + b->w, s->x + s->w) - std::max(b->x, s->x);
            if (ox <= 0) continue;
            int oy = std::min(b->y + b->d, s->y + s->d) - std::max(b->y, s->y);
            if (oy > 0) total++;
        }
    }
    return (double)total / (double)elevated.size();
}

// M2 (Bischoff & Ratcliff 1995; lower better): % of boxes with fewer than
// 3 of the 4 lateral sides in contact (box face or container wall). Mirrors
// m1_metric.py::m2_for_placement 1:1, including the cp-158 dict-key fix
// (by_x1 keyed at o.x+o.w answers the b's -x side query, etc.).
inline double m2_pct(const std::vector<PlacedBox>& placed, int L, int W) {
    if (placed.empty()) return 0.0;
    std::unordered_map<long long, std::vector<const PlacedBox*>> by_x0, by_x1,
        by_y0, by_y1;
    for (const auto& b : placed) {
        by_x0[b.x].push_back(&b);
        by_x1[(long long)b.x + b.w].push_back(&b);
        by_y0[b.y].push_back(&b);
        by_y1[(long long)b.y + b.d].push_back(&b);
    }
    auto ov = [](int a0, int a1, int b0, int b1) {
        return std::max(0, std::min(a1, b1) - std::max(a0, b0));
    };
    // One lateral side: plane candidates from the matching dict; the contact
    // box o must have the requested face (its + or - face on the plane, as in
    // the python per-side check) and positive contact area on the tangential
    // axes (y/z for x-axis sides, x/z for y-axis sides).
    auto side = [&](const std::vector<const PlacedBox*>& cands, bool x_axis,
                    bool o_plus_face, long long plane, const PlacedBox& b) {
        for (const auto* o : cands) {
            long long lo = x_axis ? o->x : o->y;
            long long hi = x_axis ? (long long)o->x + o->w : (long long)o->y + o->d;
            if ((o_plus_face ? hi : lo) != plane) continue;
            if (x_axis ? (ov(b.y, b.y + b.d, o->y, o->y + o->d) > 0 &&
                          ov(b.z, b.z + b.h, o->z, o->z + o->h) > 0)
                       : (ov(b.x, b.x + b.w, o->x, o->x + o->w) > 0 &&
                          ov(b.z, b.z + b.h, o->z, o->z + o->h) > 0))
                return true;
        }
        return false;
    };
    int bad = 0;
    for (const auto& b : placed) {
        int contacts = 0;
        if (b.x <= 0) contacts++;
        if (b.y <= 0) contacts++;
        if ((long long)b.x + b.w >= L) contacts++;
        if ((long long)b.y + b.d >= W) contacts++;
        long long x1 = (long long)b.x + b.w, y1 = (long long)b.y + b.d;
        auto q = [&](decltype(by_x0)& d, long long key, bool x_axis, bool o_plus) {
            auto it = d.find(key);
            return it != d.end() && side(it->second, x_axis, o_plus, key, b);
        };
        if (contacts < 3 && q(by_x1, b.x, true, true)) contacts++;   // o's +x on b's -x
        if (contacts < 3 && q(by_x0, x1, true, false)) contacts++;   // o's -x on b's +x
        if (contacts < 3 && q(by_y1, b.y, false, true)) contacts++;  // o's +y on b's -y
        if (contacts < 3 && q(by_y0, y1, false, false)) contacts++;  // o's -y on b's +y
        if (contacts < 3) bad++;
    }
    return 100.0 * (double)bad / (double)placed.size();
}

// D4' best-selection over a candidate pool (accepted packings; or the whole
// pool when none was accepted), shared by plp::run / run_batch / run_device.
// w1 = w2 = 0 reproduces the frozen scan EXACTLY (volume >, tie on n,
// earliest kept). With reward on, key = volume + (w1*M1 + w2*(1-M2/100))*V/100
// decides (strict > keeps the earliest); only packings inside the band
// volume >= vmax - (w1*4 + |w2|)*V/100 are metric-evaluated -- outside it a
// packing cannot out-key the max-volume packing for any M1 <= 4 (observed BR
// pool maxima stay below that; HBal reference 2.08). Pack needs {volume, n,
// placed}; ties and pool order keep determinism.
template <class Pack>
const Pack* select_best(const std::vector<const Pack*>& cand, const Instance& inst,
                        const StabilityWeights& sw) {
    const Pack* best = cand.front();
    if (!sw.on()) {
        for (size_t i = 1; i < cand.size(); i++) {
            const Pack* p = cand[i];
            if (p->volume > best->volume ||
                (p->volume == best->volume && p->n > best->n))
                best = p;
        }
        return best;
    }
    long long vmax = best->volume;
    for (const auto* p : cand) vmax = std::max(vmax, p->volume);
    const double V = (double)inst.L * (double)inst.W * (double)inst.H;
    // cp-164: --stab-band overrides the derived band with a hard fraction of
    // V (program H lexicographic selection: volume guard first, then metrics
    // with strong weights inside the band).
    const double band = (sw.band >= 0.0)
        ? sw.band * V
        : (std::fabs(sw.w1) * 4.0 + std::fabs(sw.w2)) * V / 100.0;
    auto key_of = [&](const Pack* p) -> double {
        double key = (double)p->volume;
        if ((double)p->volume >= (double)vmax - band) {
            double reward = 0.0;
            if (sw.w1 != 0.0) reward += sw.w1 * m1_std(p->placed);
            if (sw.w2 != 0.0) reward += sw.w2 * (1.0 - m2_pct(p->placed, inst.L, inst.W) / 100.0);
            key += reward * (V / 100.0);
        }
        return key;
    };
    double best_key = key_of(best);
    for (size_t i = 1; i < cand.size(); i++) {
        double key = key_of(cand[i]);
        if (key > best_key) { best_key = key; best = cand[i]; }
    }
    return best;
}

// D1/D3: one decode pass. eps = 0 (or first_fit) -> lexicographically first
// feasible candidate (deterministic parity regime); eps > 0 -> eps-greedy with
// the shared PyRng (state persists across passes, as in solver.run).
// cp-160 search-side interlocking (INTERLOCK_BRIEF.md). Score of a candidate
// placement against the current fast list, 1:1 with the published metrics
// above: support = distinct boxes whose top face z2 == z with positive xy
// overlap (M1 supporter); lateral = count of the 4 vertical sides in contact
// -- flush wall, or flush box face with positive overlap on the other two
// axes (M2 side predicate, but counted 0..4 without the early stop at 3).
// Quantized to 1/100 units so the host and device kernels compare identical
// integers (weights are user input; device float path must agree bit-exactly).
inline int interlock_score_q(int x, int y, int z, int w, int d, int h,
                             int L, int W, const std::vector<FastBox>& fast,
                             const StabilityWeights& sw) {
    const int x1 = x + w, y1 = y + d, z1 = z + h;
    int support = 0, lateral = 0;
    for (const auto& b : fast)
        if (b.z2 == z && std::min(x1, b.x2) - std::max(x, b.x) > 0
                     && std::min(y1, b.y2) - std::max(y, b.y) > 0)
            support++;
    if (x <= 0) lateral++;
    if (y <= 0) lateral++;
    if (x1 >= L) lateral++;
    if (y1 >= W) lateral++;
    auto hit = [&](bool x_axis, bool minus_side) {
        for (const auto& b : fast) {
            if (x_axis ? (minus_side ? b.x2 == x : b.x == x1)
                       : (minus_side ? b.y2 == y : b.y == y1)) {
                int ta = x_axis ? y : x, tb = x_axis ? y1 : x1;
                int ba = x_axis ? b.y : b.x, bb = x_axis ? b.y2 : b.x2;
                if (std::min(tb, bb) - std::max(ta, ba) > 0 &&
                    std::min(z1, b.z2) - std::max(z, b.z) > 0)
                    return true;
            }
        }
        return false;
    };
    if (hit(true, true)) lateral++;
    if (hit(true, false)) lateral++;
    if (hit(false, true)) lateral++;
    if (hit(false, false)) lateral++;
    return (int)(100.0 * (sw.ls * support + sw.ll * lateral) + 0.5);
}

// cp-160 v2 (after the cp-160 argmax probe collapsed pool diversity --
// always-best picks homogenize the passes and pool-max DROPPED 2.03->1.94
// on BR1_050): guidance lives ONLY in the eps-random branch. The frozen
// (1-eps) feas[0] anchor is untouched, so compactness and cross-pass
// diversity survive; the exploration branch stops being uniform-random and
// becomes score-biased. Weight of a pair = 1 + score_q (score 0 => weight
// 1 => the old uniform distribution); draw u = rng.random() and pick the
// first pair whose running weight sum exceeds floor(u * total).
// cp-162 Arm G (FSR_ADVANTAGE_BRIEF.md): weight = 1 + round(tau * score_q).
// The expression is IDENTICAL in host and device (double mult + truncation);
// tau = 1.0 truncates back to exactly 1 + score_q, so the v3b outputs stay
// byte-identical at the default.
inline int roulette_weight_q(int score_q, double tau) {
    return 1 + (int)(tau * (double)score_q + 0.5);
}

inline std::array<int, 4> roulette_pick(
        const std::vector<std::array<int, 4>>& feas, const std::vector<Pt>& ors,
        int L, int W, const std::vector<FastBox>& fast,
        const StabilityWeights& sw, PyRng& rng) {
    const size_t n = feas.size();
    long long total = 0;
    for (size_t i = 0; i < n; i++) {
        const auto& f = feas[i];
        total += roulette_weight_q(interlock_score_q(f[0], f[1], f[2],
                                       ors[f[3]][0], ors[f[3]][1],
                                       ors[f[3]][2], L, W, fast, sw), sw.tau);
    }
    long long tgt = (long long)(rng.random() * (double)total);
    if (tgt >= total) tgt = total - 1;   // u-rounding edge: mirror the device
                                         // clamp (target = last feasible pair)
    for (size_t i = 0; i < n; i++) {
        const auto& f = feas[i];
        tgt -= roulette_weight_q(interlock_score_q(f[0], f[1], f[2],
                                     ors[f[3]][0], ors[f[3]][1],
                                     ors[f[3]][2], L, W, fast, sw), sw.tau);
        if (tgt < 0) return feas[i];
    }
    return feas.back();   // unreachable: weights >= 1
}

inline std::vector<PlacedBox> decode_pass(const Instance& inst, const std::string& order,
                                          bool first_fit, double eps, PyRng& rng,
                                          FeasibilityBackend& be,
                                          const StabilityWeights& sw = {}) {
    int L = inst.L, W = inst.W, H = inst.H;
    std::vector<std::vector<Pt>> orients;
    orients.reserve(inst.items.size());
    for (const auto& it : inst.items) orients.push_back(orientations(it));
    std::vector<PlacedBox> placed;
    std::vector<FastBox> fast;
    std::vector<Pt> cand = {{0, 0, 0}};
    for (auto [ti, copy] : item_sequence(inst, order)) {
        (void)copy;
        const auto& ors = orients[ti];
        if (ors.empty()) continue;
        std::vector<uint8_t> bits = be.check_all(cand, ors, fast, L, W, H);
        std::vector<std::array<int, 4>> feas;   // (x, y, z, oi) in candidate-major order
        for (size_t ci = 0; ci < cand.size(); ci++) {
            int x = cand[ci][0], y = cand[ci][1], z = cand[ci][2];
            for (size_t oi = 0; oi < ors.size(); oi++)
                if (bits[ci * ors.size() + oi])
                    feas.push_back({x, y, z, (int)oi});
        }
        if (feas.empty()) continue;             // skip this copy; pass continues
        std::array<int, 4> pick;
        if (!(first_fit || eps == 0.0)) {
            if (rng.random() >= 1.0 - eps)
                pick = sw.lock_on()
                    ? roulette_pick(feas, ors, L, W, fast, sw, rng)
                    : feas[(size_t)rng.randrange((int)feas.size())];
            else
                pick = feas[0];
        } else {
            pick = feas[0];
        }
        int w = ors[pick[3]][0], d = ors[pick[3]][1], h = ors[pick[3]][2];
        placed.push_back({pick[0], pick[1], pick[2], w, d, h, ti});
        fast.push_back({pick[0], pick[1], pick[2], pick[0] + w, pick[1] + d, pick[2] + h});
        // extreme-point update: swallow points strictly inside the new box,
        // add its 8 corners (they can never be strictly inside an older box)
        std::vector<Pt> nc;
        nc.reserve(cand.size() + 8);
        for (const auto& p : cand)
            if (!(pick[0] < p[0] && p[0] < pick[0] + w
                  && pick[1] < p[1] && p[1] < pick[1] + d
                  && pick[2] < p[2] && p[2] < pick[2] + h))
                nc.push_back(p);
        for (int cx : {pick[0], pick[0] + w})
            for (int cy : {pick[1], pick[1] + d})
                for (int cz : {pick[2], pick[2] + h})
                    nc.push_back({cx, cy, cz});
        sort_dedup_pt(nc);
        cand = std::move(nc);
    }
    return placed;
}

struct RunResult {
    std::vector<std::array<int, 7>> placements;   // (item_type, x, y, z, w, d, h)
    int n_boxes = 0;
    long long volume = 0;
    double score = 0.0;
    bool fallback = false;
    int n_passes = 0;
    double time_s = 0.0;
    int seed = 0;
    // cp-159 stability-reward diagnostics; filled only when the reward is on
    // (to_json emits them only then, keeping baseline JSON byte-identical).
    double m1 = 0.0, m2 = 0.0, m1_pool_max = 0.0;
    bool stab_on = false, stab_diag = false;
};

// D4' acceptance + best-packing selection; mirrors run()/select_best.
// theta == nullptr (V2) accepts every packing. cp-159: optional stability
// reward re-ranks the pool at selection (defaults keep frozen behavior).
inline RunResult run(const Instance& inst, int seed, double time_limit_s, double eps,
                     double* theta, const std::string& order, bool first_fit,
                     bool single_pass, FeasibilityBackend& be,
                     const StabilityWeights& sw = {}, bool stab_diag = false) {
    PyRng rng((uint64_t)seed);
    auto t0 = std::chrono::steady_clock::now();
    struct Pack {
        long long volume;
        int n;
        double score;
        std::vector<PlacedBox> placed;
    };
    std::vector<Pack> packings;
    int k = 0;
    for (;;) {
        auto placed = decode_pass(inst, order, first_fit, eps, rng, be, sw);
        k++;
        long long vol = 0;
        for (const auto& b : placed) vol += 1LL * b.w * b.d * b.h;
        packings.push_back(Pack{vol, (int)placed.size(), stability_score(placed), std::move(placed)});
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (single_pass || el >= time_limit_s) break;
    }
    std::vector<const Pack*> accepted;
    for (const auto& p : packings)
        if (theta == nullptr || p.score >= *theta) accepted.push_back(&p);
    // D4': highest volume among accepted; if none accepted, overall best
    // (fallback). Ties keep the earliest packing (strict > only). With the
    // reward on, the composite key decides (see select_best).
    std::vector<const Pack*> whole;
    if (accepted.empty()) {
        whole.reserve(packings.size());
        for (const auto& p : packings) whole.push_back(&p);
    }
    const std::vector<const Pack*>& pool = accepted.empty() ? whole : accepted;
    const Pack* best = select_best(pool, inst, sw);
    RunResult r;
    for (const auto& b : best->placed)
        r.placements.push_back({b.item_type, b.x, b.y, b.z, b.w, b.d, b.h});
    r.n_boxes = best->n;
    r.volume = best->volume;
    r.score = best->score;
    r.fallback = accepted.empty();
    r.n_passes = k;
    r.seed = seed;
    if (sw.on()) {
        r.stab_on = true;
        r.m1 = m1_std(best->placed);
        r.m2 = m2_pct(best->placed, inst.L, inst.W);
        if (stab_diag) {
            r.stab_diag = true;
            for (const auto* p : pool)
                r.m1_pool_max = std::max(r.m1_pool_max, m1_std(p->placed));
        }
    }
    r.time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

// ---------------------------------------------------------------------------
// JSON output -- layout mirrors Python json.dumps (same key order, ", " / ": "
// separators); floats formatted like Python float repr (shortest, same rules).
// ---------------------------------------------------------------------------

// Format a double exactly like CPython's repr(): shortest digit string that
// round-trips to the same bits (CPython's own algorithm), then fixed form iff
// -4 < e <= 16 in 0.dmm * 10^e form, else 'd[.dd]e±XX' with 2-digit exponents.
// (float::to_chars is unavailable on Apple libc++, so the trim loop uses
// snprintf %.16e -- 17 significant digits always round-trip a double.)
inline std::string py_repr(double x) {
    if (x == 0.0) return (std::signbit(x) ? "-0.0" : "0.0");
    if (std::isinf(x) || std::isnan(x)) {   // not expected; mirror repr anyway
        if (std::isnan(x)) return "nan";
        return (x < 0 ? "-inf" : "inf");
    }
    bool neg = x < 0;
    double ax = neg ? -x : x;
    char tmp[64];
    // trim to the shortest precision that round-trips (mirrors CPython;
    // 17 significant digits always round-trip, so search down from 16)
    int dec = 16;
    for (int t = 16; t >= 0; t--) {
        std::snprintf(tmp, sizeof tmp, "%.*e", t, ax);
        if (std::strtod(tmp, nullptr) == ax) dec = t;
        else break;
    }
    std::snprintf(tmp, sizeof tmp, "%.*e", dec, ax);
    // tmp = "d[.ddd]e±XX" -> significant digits + exponent
    const char* ep = std::strchr(tmp, 'e');
    int e10 = std::atoi(ep + 1);
    std::string digits;
    for (const char* c = tmp; c < ep; c++)
        if (*c != '.') digits.push_back(*c);
    int E = e10 + 1;                        // ax = 0.digits * 10^E
    // 0.digits * 10^E:
    //   E >= k:  digits + (E-k) zeros + ".0"          (1.0, 1000000.0)
    //   1<=E<k:  digits[0:E] + "." + digits[E:]       (12.34)
    //   E <= 0:  "0." + (-E) zeros + digits           (0.1, 0.001, 0.0001)
    std::string out;
    if (E >= -3 && E <= 16) {
        int k = (int)digits.size();
        if (E >= k) {
            out = digits;
            out.append((size_t)(E - k), '0');
            out += ".0";
        } else if (E <= 0) {
            out = "0.";
            out.append((size_t)(-E), '0');
            out += digits;
        } else {
            out = digits.substr(0, (size_t)E) + "." + digits.substr((size_t)E);
        }
    } else {
        int ex = E - 1;
        out = std::string(1, digits[0]);
        if (digits.size() > 1) out += "." + digits.substr(1);
        out += "e";
        out += (ex < 0 ? "-" : "+");
        int ae = std::abs(ex);
        if (ae < 10) out += "0";
        out += std::to_string(ae);
    }
    if (neg) out = "-" + out;
    return out;
}

inline std::string to_json(const RunResult& r) {
    std::ostringstream o;
    o << "{\"n_boxes\": " << r.n_boxes
      << ", \"volume_cm3\": " << r.volume
      << ", \"stability_score\": " << py_repr(r.score)
      << ", \"fallback\": " << (r.fallback ? "true" : "false")
      << ", \"n_passes\": " << r.n_passes
      << ", \"time_s\": " << py_repr(r.time_s)
      << ", \"seed\": " << r.seed;
    // cp-159: emitted only with the stability reward on (baseline JSON stays
    // byte-identical to the frozen format).
    if (r.stab_on) {
        o << ", \"m1\": " << py_repr(r.m1)
          << ", \"m2\": " << py_repr(r.m2);
        if (r.stab_diag) o << ", \"m1_pool_max\": " << py_repr(r.m1_pool_max);
    }
    o << ", \"placements\": [";
    for (size_t i = 0; i < r.placements.size(); i++) {
        const auto& p = r.placements[i];
        if (i) o << ", ";
        o << "[" << p[0] << ", " << p[1] << ", " << p[2] << ", " << p[3]
          << ", " << p[4] << ", " << p[5] << ", " << p[6] << "]";
    }
    o << "]}";
    return o.str();
}

// Plain CPU feasibility backend (mirror of the frozen check_feasible_one).
// Shared by the host oracle (plp_gpu.cpp) and the cp-170 LNS postpass.
struct CpuBackend : FeasibilityBackend {
    std::vector<uint8_t> check_all(const std::vector<Pt>& cand,
                                   const std::vector<Pt>& ors,
                                   const std::vector<FastBox>& fast,
                                   int L, int W, int H) override {
        std::vector<uint8_t> bits(cand.size() * ors.size(), 0);
        for (size_t ci = 0; ci < cand.size(); ci++) {
            int x = cand[ci][0], y = cand[ci][1], z = cand[ci][2];
            for (size_t oi = 0; oi < ors.size(); oi++)
                bits[ci * ors.size() + oi] =
                    check_feasible_one(x, y, z, ors[oi], fast, L, W, H) ? 1 : 0;
        }
        return bits;
    }
};

// ---------------------------------------------------------------------------
// cp-170 program M Phase 1 (CLIMB_BRIEF.md): LNS postpass over a completed
// packing. Pre-registered mechanics -- per iteration: (1) remove the
// n - (n*4)/5 boxes with the highest z-centers (ties lexicographic by
// (x,y,z,w,d,h,item_type), then by index); (2) pin the rest, rebuild fast/
// candidate sets from them with the frozen decode_pass corner-update rule;
// (3) re-insert the removed boxes through the UNCHANGED decode step (eps
// roulette/random pick / feas[0], C3 enforced by check_feasible_one), in
// item_sequence order; (4) accept the candidate only on strict volume
// improvement. With iters == 0 (default) nothing runs and outputs stay
// byte-identical to the frozen v6. RNG per iteration: PyRng(base_seed + it);
// callers pass base_seed = (uint64_t)seed * 1000003ull + 7919ull * row_index
// (documented in CLIMB_BRIEF; independent of the pass-churn streams).
// m1_pool_max (diagnostic only) is left at its pre-LNS value on purpose.
// ---------------------------------------------------------------------------
inline void lns_postpass(const Instance& inst, const std::string& order,
                         double eps, const StabilityWeights& sw,
                         FeasibilityBackend& be, RunResult& r,
                         int iters, uint64_t base_seed, bool verbose = false) {
    if (iters <= 0 || r.placements.empty()) return;
    std::vector<PlacedBox> cur;
    cur.reserve(r.placements.size());
    for (const auto& p : r.placements)
        cur.push_back({p[1], p[2], p[3], p[4], p[5], p[6], p[0]});
    std::vector<std::vector<Pt>> orients;
    orients.reserve(inst.items.size());
    for (const auto& it : inst.items) orients.push_back(orientations(it));

    auto vol_of = [](const std::vector<PlacedBox>& v) {
        long long vol = 0;
        for (const auto& b : v) vol += 1LL * b.w * b.d * b.h;
        return vol;
    };
    long long cur_vol = vol_of(cur);

    for (int it = 0; it < iters; it++) {
        PyRng rng(base_seed + (uint64_t)it);
        // (1) deterministic destroy: highest 2*z_center first.
        std::vector<int> idx(cur.size());
        for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            const PlacedBox& A = cur[a];
            const PlacedBox& B = cur[b];
            long long ca = 2LL * A.z + A.h, cb = 2LL * B.z + B.h;
            if (ca != cb) return ca > cb;
            if (A.x != B.x) return A.x < B.x;
            if (A.y != B.y) return A.y < B.y;
            if (A.z != B.z) return A.z < B.z;
            if (A.w != B.w) return A.w < B.w;
            if (A.d != B.d) return A.d < B.d;
            if (A.h != B.h) return A.h < B.h;
            if (A.item_type != B.item_type) return A.item_type < B.item_type;
            return a < b;
        });
        size_t nd = cur.size() - (cur.size() * 4) / 5;
        // cp-170 AMENDMENT (pre-launch, CLIMB_BRIEF): repair re-decodes the
        // FULL complement of the pinned set -- copies already pinned (first
        // pinned_count[ti] pairs of each type in item_sequence order; copies
        // of a type are interchangeable) are skipped, every other copy (the
        // destroyed ones AND the never-placed remainders) is attempted
        // through the unchanged decode step. Hole-filling by substitutes is
        // the actual fill-gain mechanism; a destroyed copy that no longer
        // fits may be replaced by any smaller remaining copy.
        std::vector<int> pinned_count(inst.items.size(), 0);
        for (size_t i = 0; i < cur.size(); i++) {
            bool rm = false;
            for (size_t j = 0; j < nd; j++)
                if (idx[j] == (int)i) { rm = true; break; }
            if (!rm) pinned_count[cur[i].item_type]++;
        }

        // (2) rebuild placed/fast/cand from the pinned remainder with the
        // frozen decode_pass corner-update rule (inlined; frozen code).
        std::vector<PlacedBox> placed;
        std::vector<FastBox> fast;
        std::vector<Pt> cand = {{0, 0, 0}};
        for (size_t i = 0; i < cur.size(); i++) {
            bool removed = false;
            for (size_t j = 0; j < nd; j++)
                if (idx[j] == (int)i) { removed = true; break; }
            if (removed) continue;
            const PlacedBox& b = cur[i];
            placed.push_back(b);
            fast.push_back({b.x, b.y, b.z, b.x + b.w, b.y + b.d, b.z + b.h});
            std::vector<Pt> nc;
            nc.reserve(cand.size() + 8);
            for (const auto& p : cand)
                if (!(b.x < p[0] && p[0] < b.x + b.w
                      && b.y < p[1] && p[1] < b.y + b.d
                      && b.z < p[2] && p[2] < b.z + b.h))
                    nc.push_back(p);
            for (int cx : {b.x, b.x + b.w})
                for (int cy : {b.y, b.y + b.d})
                    for (int cz : {b.z, b.z + b.h})
                        nc.push_back({cx, cy, cz});
            sort_dedup_pt(nc);
            cand = std::move(nc);
        }

        // (3) re-insert removed copies through the unchanged decode step, in
        // item_sequence order. Mirrors decode_pass lines 663-705 exactly
        // (feas-empty consumes the copy, matching the frozen decoder).
        for (auto [ti, copy] : item_sequence(inst, order)) {
            (void)copy;
            if (ti < 0 || (size_t)ti >= pinned_count.size()) continue;
            if (pinned_count[ti] > 0) { pinned_count[ti]--; continue; }
            const auto& ors = orients[ti];
            if (ors.empty()) continue;
            std::vector<uint8_t> bits = be.check_all(cand, ors, fast,
                                                     inst.L, inst.W, inst.H);
            std::vector<std::array<int, 4>> feas;
            for (size_t ci = 0; ci < cand.size(); ci++) {
                int x = cand[ci][0], y = cand[ci][1], z = cand[ci][2];
                for (size_t oi = 0; oi < ors.size(); oi++)
                    if (bits[ci * ors.size() + oi])
                        feas.push_back({x, y, z, (int)oi});
            }
            if (feas.empty()) continue;
            std::array<int, 4> pick;
            if (eps != 0.0) {
                if (rng.random() >= 1.0 - eps)
                    pick = sw.lock_on()
                        ? roulette_pick(feas, ors, inst.L, inst.W, fast, sw, rng)
                        : feas[(size_t)rng.randrange((int)feas.size())];
                else
                    pick = feas[0];
            } else {
                pick = feas[0];
            }
            int w = ors[pick[3]][0], d = ors[pick[3]][1], h = ors[pick[3]][2];
            placed.push_back({pick[0], pick[1], pick[2], w, d, h, ti});
            fast.push_back({pick[0], pick[1], pick[2],
                            pick[0] + w, pick[1] + d, pick[2] + h});
            std::vector<Pt> nc;
            nc.reserve(cand.size() + 8);
            for (const auto& p : cand)
                if (!(pick[0] < p[0] && p[0] < pick[0] + w
                      && pick[1] < p[1] && p[1] < pick[1] + d
                      && pick[2] < p[2] && p[2] < pick[2] + h))
                    nc.push_back(p);
            for (int cx : {pick[0], pick[0] + w})
                for (int cy : {pick[1], pick[1] + d})
                    for (int cz : {pick[2], pick[2] + h})
                        nc.push_back({cx, cy, cz});
            sort_dedup_pt(nc);
            cand = std::move(nc);
        }

        // (4) strict-improvement acceptance.
        long long vol = vol_of(placed);
        if (verbose)
            std::fprintf(stderr, "[lns] row_seed=%llu it=%d vol %lld->%lld %s\n",
                         (unsigned long long)base_seed, it, cur_vol, vol,
                         vol > cur_vol ? "ACCEPT" : "keep");
        if (vol > cur_vol) {
            cur = std::move(placed);
            cur_vol = vol;
        }
    }

    r.placements.clear();
    for (const auto& b : cur)
        r.placements.push_back({b.item_type, b.x, b.y, b.z, b.w, b.d, b.h});
    r.n_boxes = (int)cur.size();
    r.volume = cur_vol;
    r.score = stability_score(cur);
    if (sw.on()) {
        r.stab_on = true;
        r.m1 = m1_std(cur);
        r.m2 = m2_pct(cur, inst.L, inst.W);
    }
}

}  // namespace plp
