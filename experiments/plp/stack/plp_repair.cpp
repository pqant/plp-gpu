// plp_repair.cpp -- program GO6 (cp-179): constrained repair pass over a
// completed packing (GO6_BRIEF.md, mechanisms frozen before any output).
//
// Reads a BR1 instance + a plp_stack champion packing JSON and relocates
// one box at a time. The box multiset is PRESERVED (a move repositions a
// box; dims/identities unchanged) so volume_cm3 -- hence fill -- is a hard
// invariant. Every accepted move strictly improves the frozen lexicographic
// key (m1 asc-goal, m2_bad tie) and preserves the engine invariants: 100%
// support of every elevated box (which forces C3 == 0), bounds and no
// box-box overlap. Stops at (m1 >= 2.02 AND m2 <= 8.50), on a no-accept
// pass (local optimum), at the 8-pass cap, or at --tlimit (safety net).
// No RNG: byte-identical output modulo time_s. Metrics come from the
// frozen plp::m1_std / plp::m2_pct (final drift assert vs the incremental
// trackers). The LOCKED GO4 plp_stack binary is untouched by this file.
//
// CLI: plp_repair <instance.txt> --src <result.json> [--tlimit T] [--json]
//                                                           [--verbose]
// Exit: 0 ok | 2 usage/parse | 3 input/output invalid (no JSON emitted).
#include "../gpu/plp_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

using plp::PlacedBox;
using plp::RunResult;

namespace {

constexpr double M1_TARGET = 2.02;   // class-matched HBal BR1 floor
constexpr double M2_TARGET = 8.50;   // class-matched HBal BR1 ceiling
constexpr int MAX_PASSES = 8;
constexpr size_t CAND_CAP = 256;
constexpr double EPS = 1e-9;

using Plane = std::unordered_map<long long, std::vector<int>>;

struct State {
    int L = 0, W = 0, H = 0;
    std::vector<PlacedBox> b;
    Plane by_x0, by_x1, by_y0, by_y1, top_at, bot_at;
    std::vector<int> sup;        // supporter count (elevated boxes)
    std::vector<char> above;     // some box rests on this box's top
    std::vector<int> contacts;   // lateral contacts (frozen m2 predicate)
    long long total = 0;         // sum of supporters over elevated boxes
    long long cnt = 0;           // elevated-box count
    int bad = 0;                 // boxes with contacts < 3 (m2 numerator)

    double m1() const { return cnt ? (double)total / (double)cnt : 0.0; }
};

inline long long ov_ll(long long a0, long long a1, long long b0, long long b1) {
    return std::max(0LL, std::min(a1, b1) - std::max(a0, b0));
}

// ---- dict helpers (order-insensitive scans; swap-remove on erase) ------
void dict_add(Plane& p, long long key, int id) { p[key].push_back(id); }
void dict_del(Plane& p, long long key, int id) {
    auto it = p.find(key);
    if (it == p.end()) return;
    auto& v = it->second;
    for (size_t i = 0; i < v.size(); i++)
        if (v[i] == id) { v[i] = v.back(); v.pop_back(); break; }
}

void box_insert(State& s, int i) {
    const PlacedBox& p = s.b[i];
    dict_add(s.by_x0, p.x, i);
    dict_add(s.by_x1, (long long)p.x + p.w, i);
    dict_add(s.by_y0, p.y, i);
    dict_add(s.by_y1, (long long)p.y + p.d, i);
    dict_add(s.top_at, (long long)p.z + p.h, i);
    dict_add(s.bot_at, p.z, i);
}
void box_erase(State& s, int i) {
    const PlacedBox& p = s.b[i];
    dict_del(s.by_x0, p.x, i);
    dict_del(s.by_x1, (long long)p.x + p.w, i);
    dict_del(s.by_y0, p.y, i);
    dict_del(s.by_y1, (long long)p.y + p.d, i);
    dict_del(s.top_at, (long long)p.z + p.h, i);
    dict_del(s.bot_at, p.z, i);
}

// True if some box (or the virtual 'extra') presents the requested face on
// 'plane' with positive tangential contact area against q -- frozen mirror
// of plp::m2_pct's side() inner test.
bool plane_hit(const State& s, const Plane& d, long long plane, bool x_axis,
               bool o_plus_face, const PlacedBox& q, int skip,
               const PlacedBox* extra) {
    auto ok = [&](const PlacedBox& o) {
        long long lo = x_axis ? o.x : o.y;
        long long hi = x_axis ? (long long)o.x + o.w : (long long)o.y + o.d;
        if ((o_plus_face ? hi : lo) != plane) return false;
        if (x_axis)
            return ov_ll(q.y, q.y + q.d, o.y, o.y + o.d) > 0 &&
                   ov_ll(q.z, q.z + q.h, o.z, o.z + o.h) > 0;
        return ov_ll(q.x, q.x + q.w, o.x, o.x + o.w) > 0 &&
               ov_ll(q.z, q.z + q.h, o.z, o.z + o.h) > 0;
    };
    auto it = d.find(plane);
    if (it != d.end())
        for (int j : it->second)
            if (j != skip && ok(s.b[j])) return true;
    if (extra && ok(*extra)) return true;
    return false;
}

// Clamped lateral-contact count, frozen mirror of the m2_pct per-box body
// (walls first, then the four guarded side queries; >=3 short-circuits).
int contacts_at(const State& s, const PlacedBox& q, int skip,
                const PlacedBox* extra) {
    int c = 0;
    if (q.x <= 0) c++;
    if (q.y <= 0) c++;
    if ((long long)q.x + q.w >= s.L) c++;
    if ((long long)q.y + q.d >= s.W) c++;
    long long x1 = (long long)q.x + q.w, y1 = (long long)q.y + q.d;
    if (c < 3 && plane_hit(s, s.by_x1, q.x, true, true, q, skip, extra)) c++;
    if (c < 3 && plane_hit(s, s.by_x0, x1, true, false, q, skip, extra)) c++;
    if (c < 3 && plane_hit(s, s.by_y1, q.y, false, true, q, skip, extra)) c++;
    if (c < 3 && plane_hit(s, s.by_y0, y1, false, false, q, skip, extra)) c++;
    return c;
}

bool overlap_any(const State& s, int x, int y, int z, int w, int d, int h,
                 int skip) {
    for (size_t j = 0; j < s.b.size(); j++) {
        if ((int)j == skip) continue;
        const PlacedBox& o = s.b[j];
        if (ov_ll(x, x + w, o.x, o.x + o.w) > 0 &&
            ov_ll(y, y + d, o.y, o.y + o.d) > 0 &&
            ov_ll(z, z + h, o.z, o.z + o.h) > 0)
            return true;
    }
    return false;
}

int supporters_count(const State& s, int x, int y, int z, int w, int d,
                     int skip) {
    if (z == 0) return 0;
    int c = 0;
    auto it = s.top_at.find(z);
    if (it == s.top_at.end()) return 0;
    for (int j : it->second) {
        if (j == skip) continue;
        const PlacedBox& o = s.b[j];
        if (ov_ll(x, x + w, o.x, o.x + o.w) > 0 &&
            ov_ll(y, y + d, o.y, o.y + o.d) > 0)
            c++;
    }
    return c;
}

bool full_support(const State& s, int x, int y, int z, int w, int d,
                  int skip) {
    if (z == 0) return true;
    long long area = 0;
    auto it = s.top_at.find(z);
    if (it == s.top_at.end()) return false;
    for (int j : it->second) {
        if (j == skip) continue;
        const PlacedBox& o = s.b[j];
        long long ox = ov_ll(x, x + w, o.x, o.x + o.w);
        if (ox <= 0) continue;
        long long oy = ov_ll(y, y + d, o.y, o.y + o.d);
        if (oy > 0) area += ox * oy;
    }
    return area == (long long)w * d;
}

void above_of(const State& s, const PlacedBox& p, int skip,
              std::vector<int>* out) {
    out->clear();
    auto it = s.bot_at.find((long long)p.z + p.h);
    if (it == s.bot_at.end()) return;
    for (int j : it->second) {
        if (j == skip) continue;
        const PlacedBox& o = s.b[j];
        if (ov_ll(p.x, p.x + p.w, o.x, o.x + o.w) > 0 &&
            ov_ll(p.y, p.y + p.d, o.y, o.y + o.d) > 0)
            out->push_back(j);
    }
}

void init_state(State& s, const std::vector<PlacedBox>& boxes, int L, int W,
                int H) {
    s.L = L; s.W = W; s.H = H;
    s.b = boxes;
    s.sup.assign(boxes.size(), 0);
    s.above.assign(boxes.size(), 0);
    s.contacts.assign(boxes.size(), 0);
    for (size_t i = 0; i < boxes.size(); i++) box_insert(s, (int)i);
    for (size_t i = 0; i < boxes.size(); i++) {
        const PlacedBox& p = s.b[i];
        s.sup[i] = supporters_count(s, p.x, p.y, p.z, p.w, p.d, -1);
        std::vector<int> ab;
        above_of(s, p, -1, &ab);
        s.above[i] = !ab.empty();
        s.contacts[i] = contacts_at(s, p, -1, nullptr);
        if (p.z > 0) { s.total += s.sup[i]; s.cnt++; }
        if (s.contacts[i] < 3) s.bad++;
    }
}

// ---- validation mirrors (plp_stack::final_validate + frozen metrics) ---
bool final_validate(const State& s) {
    std::vector<const PlacedBox*> idx(s.b.size());
    for (size_t i = 0; i < s.b.size(); i++) idx[i] = &s.b[i];
    std::sort(idx.begin(), idx.end(), [](const PlacedBox* a, const PlacedBox* b) {
        if (a->z != b->z) return a->z < b->z;
        if (a->y != b->y) return a->y < b->y;
        if (a->x != b->x) return a->x < b->x;
        if (a->w != b->w) return a->w < b->w;
        if (a->d != b->d) return a->d < b->d;
        return a->h < b->h;
    });
    std::vector<plp::FastBox> fast;
    for (const auto* p : idx) {
        plp::Pt o = {p->w, p->d, p->h};
        if (!plp::check_feasible_one(p->x, p->y, p->z, o, fast, s.L, s.W, s.H))
            return false;
        if (p->z > 0) {
            long long sup_area = 0;
            for (const auto& f : fast) {
                if (f.z2 != p->z) continue;
                long long ox = ov_ll(p->x, p->x + p->w, f.x, f.x2);
                if (ox <= 0) continue;
                long long oy = ov_ll(p->y, p->y + p->d, f.y, f.y2);
                if (oy > 0) sup_area += ox * oy;
            }
            if (sup_area != (long long)p->w * p->d) return false;
        }
        fast.push_back({p->x, p->y, p->z, p->x + p->w, p->y + p->d, p->z + p->h});
    }
    return true;
}

// ---- candidate evaluation (shadow-mutating: predict == accept by design)
struct Touched {
    Plane* dict;
    long long key;
    std::vector<int> saved;
};

bool eval_candidate(State& s, int i, int x, int y, int z,
                    double& m1_pred, int& bad_pred) {
    const PlacedBox p = s.b[i];  // VALUE copy: the shadow mutation below
                                 // must not alias through the caller's slot
    int w = p.w, d = p.d, h = p.h;
    if (x < 0 || y < 0 || z < 0 || x + w > s.L || y + d > s.W || z + h > s.H)
        return false;
    if (overlap_any(s, x, y, z, w, d, h, i)) return false;
    if (!full_support(s, x, y, z, w, d, i)) return false;

    // local m1 delta (exact: movable boxes have no boxes resting on top)
    int sup_new = supporters_count(s, x, y, z, w, d, i);
    std::vector<int> rest;
    {
        auto it = s.bot_at.find((long long)z + h);
        if (it != s.bot_at.end())
            for (int j : it->second) {
                if (j == i) continue;
                const PlacedBox& o = s.b[j];
                if (ov_ll(x, x + w, o.x, o.x + o.w) > 0 &&
                    ov_ll(y, y + d, o.y, o.y + o.d) > 0)
                    rest.push_back(j);
            }
    }
    long long tot = s.total - (p.z > 0 ? s.sup[i] : 0)
                  + (z > 0 ? (long long)sup_new + (long long)rest.size() : 0);
    long long cnt = s.cnt - (p.z > 0 ? 1 : 0) + (z > 0 ? 1 : 0);
    m1_pred = cnt ? (double)tot / (double)cnt : 0.0;

    // exact m2 delta via shadow mutation of the plane dicts (undo after)
    box_erase(s, i);
    std::set<int> affected;
    affected.insert(i);
    // old-side neighbours: boxes presenting a face on the OLD side planes
    for (auto it : {std::make_pair((const Plane*)&s.by_x1, (long long)p.x),
                    std::make_pair((const Plane*)&s.by_x0, (long long)p.x + w),
                    std::make_pair((const Plane*)&s.by_y1, (long long)p.y),
                    std::make_pair((const Plane*)&s.by_y0, (long long)p.y + d)})
        {
        auto pit = it.first->find(it.second);
        if (pit == it.first->end()) continue;
        for (int j : pit->second)
            if (j != i) affected.insert(j);
    }
    PlacedBox np = p; np.x = x; np.y = y; np.z = z;
    s.b[i] = np;
    box_insert(s, i);
    for (auto it : {std::make_pair((const Plane*)&s.by_x1, (long long)x),
                    std::make_pair((const Plane*)&s.by_x0, (long long)x + w),
                    std::make_pair((const Plane*)&s.by_y1, (long long)y),
                    std::make_pair((const Plane*)&s.by_y0, (long long)y + d)}) {
        auto pit = it.first->find(it.second);
        if (pit == it.first->end()) continue;
        for (int j : pit->second)
            if (j != i) affected.insert(j);
    }
    int bad = s.bad;
    for (int j : affected) {
        int before = s.contacts[j] < 3 ? 1 : 0;
        int after = contacts_at(s, s.b[j], -1, nullptr) < 3 ? 1 : 0;
        bad += after - before;
    }
    // undo
    box_erase(s, i);
    s.b[i] = p;
    box_insert(s, i);
    bad_pred = bad;
    return true;
}

bool accept_move(State& s, int i, int x, int y, int z, long long& moves) {
    const PlacedBox p = s.b[i];
    // supporters below the old and new positions (for 'above' refresh)
    std::vector<int> sup_old, sup_new, rest;
    if (p.z > 0) {
        auto it = s.top_at.find(p.z);
        if (it != s.top_at.end())
            for (int j : it->second) {
                if (j == i) continue;
                const PlacedBox& o = s.b[j];
                if (ov_ll(p.x, p.x + p.w, o.x, o.x + o.w) > 0 &&
                    ov_ll(p.y, p.y + p.d, o.y, o.y + o.d) > 0)
                    sup_old.push_back(j);
            }
    }
    box_erase(s, i);
    std::set<int> affected;
    affected.insert(i);
    for (auto it : {std::make_pair((const Plane*)&s.by_x1, (long long)p.x),
                    std::make_pair((const Plane*)&s.by_x0, (long long)p.x + p.w),
                    std::make_pair((const Plane*)&s.by_y1, (long long)p.y),
                    std::make_pair((const Plane*)&s.by_y0, (long long)p.y + p.d)}) {
        auto pit = it.first->find(it.second);
        if (pit == it.first->end()) continue;
        for (int j : pit->second)
            if (j != i) affected.insert(j);
    }
    s.total -= (p.z > 0 ? s.sup[i] : 0);
    s.cnt -= (p.z > 0 ? 1 : 0);
    PlacedBox np = p; np.x = x; np.y = y; np.z = z;
    s.b[i] = np;
    box_insert(s, i);
    for (auto it : {std::make_pair((const Plane*)&s.by_x1, (long long)x),
                    std::make_pair((const Plane*)&s.by_x0, (long long)x + p.w),
                    std::make_pair((const Plane*)&s.by_y1, (long long)y),
                    std::make_pair((const Plane*)&s.by_y0, (long long)y + p.d)}) {
        auto pit = it.first->find(it.second);
        if (pit == it.first->end()) continue;
        for (int j : pit->second)
            if (j != i) affected.insert(j);
    }
    s.sup[i] = supporters_count(s, x, y, z, p.w, p.d, -1);
    if (z > 0) { s.total += s.sup[i]; s.cnt++; }
    {
        auto it = s.bot_at.find((long long)z + p.h);
        if (it != s.bot_at.end())
            for (int j : it->second) {
                if (j == i) continue;
                const PlacedBox& o = s.b[j];
                if (ov_ll(x, x + p.w, o.x, o.x + o.w) > 0 &&
                    ov_ll(y, y + p.d, o.y, o.y + o.d) > 0) {
                    s.sup[j] += 1;
                    s.total += 1;
                    rest.push_back(j);
                }
            }
    }
    s.above[i] = !rest.empty();
    // refresh 'above' for supporters whose resting-box set may have changed
    std::set<int> sup_refresh(sup_old.begin(), sup_old.end());
    {
        auto it = s.top_at.find(z);
        if (z > 0 && it != s.top_at.end())
            for (int j : it->second) {
                if (j == i) continue;
                const PlacedBox& o = s.b[j];
                if (ov_ll(x, x + p.w, o.x, o.x + o.w) > 0 &&
                    ov_ll(y, y + p.d, o.y, o.y + o.d) > 0)
                    sup_refresh.insert(j);
            }
    }
    for (int j : sup_refresh) {
        std::vector<int> ab;
        above_of(s, s.b[j], -1, &ab);
        s.above[j] = !ab.empty();
    }
    for (int j : affected) {
        int before = s.contacts[j] < 3 ? 1 : 0;
        s.contacts[j] = contacts_at(s, s.b[j], -1, nullptr);
        s.bad += (s.contacts[j] < 3 ? 1 : 0) - before;
    }
    moves++;
    return true;
}

// ---- frozen candidate generator: corner planes from box tops + floor,
// corners from every box's xy corners (clipped) + current xy slide-down ---
std::vector<std::array<int, 3>> candidates_for(const State& s, int i) {
    const PlacedBox& p = s.b[i];
    std::set<std::tuple<int, int, int>> cand;
    auto clip = [&](int v, int span, int maxv) {
        return std::max(0, std::min(v, maxv - span));
    };
    auto add = [&](int x, int y, int z) {
        cand.insert({z, clip(x, p.w, s.L), clip(y, p.d, s.W)});
    };
    // floor corners (global + floor boxes' projections)
    add(0, 0, 0); add(s.L, 0, 0); add(0, s.W, 0); add(s.L, s.W, 0);
    for (const PlacedBox& q : s.b) {
        int z = q.z + q.h;
        add(q.x, q.y, z);
        add(q.x + q.w, q.y, z);
        add(q.x, q.y + q.d, z);
        add(q.x + q.w, q.y + q.d, z);
        add(p.x, p.y, z);                     // straight slide / settle
        if (q.z == 0) {                        // floor-level box corners
            add(q.x, q.y, 0);
            add(q.x + q.w, q.y, 0);
            add(q.x, q.y + q.d, 0);
            add(q.x + q.w, q.y + q.d, 0);
        }
    }
    std::vector<std::array<int, 3>> out;
    for (auto& t : cand) {
        int z = std::get<0>(t), x = std::get<1>(t), y = std::get<2>(t);
        if (z == p.z && x == p.x && y == p.y) continue;
        out.push_back({x, y, z});
        if (out.size() == CAND_CAP) break;     // (z,x,y)-ascending: gravity-first
    }
    return out;
}

// ---- minimal reader for our own champion JSON schema ---------------------
bool json_num(const std::string& text, const std::string& key, double* out) {
    std::string pat = "\"" + key + "\"";
    size_t k = text.find(pat);
    if (k == std::string::npos) return false;
    k = text.find(':', k);
    if (k == std::string::npos) return false;
    char* end = nullptr;
    *out = std::strtod(text.c_str() + k + 1, &end);
    return end != text.c_str() + k + 1;
}

bool parse_placements(const std::string& text, std::vector<PlacedBox>* out) {
    size_t k = text.find("\"placements\"");
    if (k == std::string::npos) return false;
    k = text.find('[', k + 12);
    if (k == std::string::npos) return false;
    const char* c = text.c_str() + k + 1;  // past the outer '['
    const char* end = c + text.size() - k;
    while (c < end) {
        while (c < end && (*c == ' ' || *c == ',' || *c == '\n' || *c == '\t' || *c == '\r')) c++;
        if (c >= end) return false;
        if (*c == ']') return true;
        if (*c != '[') return false;
        c++;
        int v[7];
        for (int f = 0; f < 7; f++) {
            while (c < end && (*c == ' ' || *c == ',')) c++;
            char* e = nullptr;
            v[f] = (int)std::strtol(c, &e, 10);
            if (e == c) return false;
            c = e;
        }
        while (c < end && *c != ']') c++;
        if (c >= end) return false;
        c++;  // consume ']'
        out->push_back({v[1], v[2], v[3], v[4], v[5], v[6], v[0]});  // x,y,z,w,d,h,item_type
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <instance.txt> --src <result.json> "
                            "[--tlimit T] [--json] [--verbose]\n", argv[0]);
        return 2;
    }
    std::string inst_path = argv[1], src_path;
    double tlimit = 300.0;
    bool verbose = false;
    for (int a = 2; a < argc; a++) {
        std::string s = argv[a];
        auto val = [&](const char* name) -> const char* {
            if (a + 1 >= argc) { std::fprintf(stderr, "missing %s value\n", name); exit(2); }
            return argv[++a];
        };
        if (s == "--src") src_path = val("--src");
        else if (s == "--tlimit") tlimit = std::stod(val("--tlimit"));
        else if (s == "--json") { /* default output */ }
        else if (s == "--verbose") verbose = true;
        else { std::fprintf(stderr, "unknown arg %s\n", s.c_str()); return 2; }
    }
    if (src_path.empty()) { std::fprintf(stderr, "--src required\n"); return 2; }

    plp::Instance inst;
    try {
        inst = plp::load_instance(inst_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[repair] instance load failed: %s\n", e.what());
        return 2;
    }
    FILE* f = std::fopen(src_path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "[repair] cannot open src %s\n", src_path.c_str()); return 2; }
    std::string text;
    {
        char buf[65536];
        size_t r;
        while ((r = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, r);
        std::fclose(f);
    }
    std::vector<PlacedBox> boxes;
    if (!parse_placements(text, &boxes) || boxes.empty()) {
        std::fprintf(stderr, "[repair] placements parse failed\n");
        return 2;
    }
    double src_m1 = 0, src_m2 = 0, src_vol = 0;
    if (!json_num(text, "m1", &src_m1) || !json_num(text, "m2", &src_m2) ||
        !json_num(text, "volume_cm3", &src_vol)) {
        std::fprintf(stderr, "[repair] metric fields missing\n");
        return 2;
    }

    State s;
    init_state(s, boxes, inst.L, inst.W, inst.H);
    long long vol = 0;
    for (const auto& p : s.b) vol += (long long)p.w * p.d * p.h;
    if (vol != (long long)src_vol) {
        std::fprintf(stderr, "[repair] src volume mismatch %lld vs %g\n", vol, src_vol);
        return 3;
    }
    if (!final_validate(s)) {
        std::fprintf(stderr, "[repair] src packing failed final_validate -- refusing\n");
        return 3;
    }
    {
        double f1 = plp::m1_std(s.b), f2 = plp::m2_pct(s.b, inst.L, inst.W);
        if (std::fabs(f1 - src_m1) > 1e-6 || std::fabs(f2 - src_m2) > 1e-6 ||
            std::fabs(f1 - s.m1()) > 1e-6 || std::fabs(f2 * (double)boxes.size() / 100.0 - s.bad) > 1e-6) {
            std::fprintf(stderr, "[repair] src metric drift f1=%.9f f2=%.9f inc=%.9f -- refusing\n",
                         f1, f2, s.m1());
            return 3;
        }
    }
    const double start_m1 = s.m1();
    const long long n = (long long)boxes.size();

    auto t0 = std::chrono::steady_clock::now();
    auto el = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    long long moves = 0;
    int pass = 0;
    bool target = start_m1 >= M1_TARGET && src_m2 <= M2_TARGET;
    for (; pass < MAX_PASSES && !target; pass++) {
        std::vector<int> order;
        for (size_t i = 0; i < s.b.size(); i++)
            if (s.b[i].z > 0 && s.sup[i] < 3 && !s.above[i]) order.push_back((int)i);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const PlacedBox& A = s.b[a];
            const PlacedBox& B = s.b[b];
            if (A.z != B.z) return A.z > B.z;
            if (A.y != B.y) return A.y < B.y;
            if (A.x != B.x) return A.x < B.x;
            return A.item_type < B.item_type;
        });
        int accepted = 0;
        for (int i : order) {
            if (el() > tlimit) break;                       // safety net
            if (!(s.b[i].z > 0 && s.sup[i] < 3 && !s.above[i])) continue;
            const PlacedBox& p = s.b[i];
            const double m1_cur = s.m1();
            double best_m1 = m1_cur;
            int best_bad = s.bad;
            std::array<int, 3> best_pos = {p.x, p.y, p.z};
            bool found = false;
            for (const auto& c : candidates_for(s, i)) {
                double m1p; int badp;
                if (!eval_candidate(s, i, c[0], c[1], c[2], m1p, badp)) continue;
                bool better = m1p > best_m1 + EPS ||
                              (std::fabs(m1p - best_m1) <= EPS && badp < best_bad);
                if (!better) continue;
                best_m1 = m1p; best_bad = badp;
                best_pos = c; found = true;
            }
            if (!found) continue;
            if (!(best_m1 > m1_cur + EPS ||
                  (std::fabs(best_m1 - m1_cur) <= EPS && best_bad < s.bad)))
                continue;
            accept_move(s, i, best_pos[0], best_pos[1], best_pos[2], moves);
            accepted++;
            double m2_now = 100.0 * (double)s.bad / (double)n;
            if (s.m1() >= M1_TARGET && m2_now <= M2_TARGET) { target = true; break; }
        }
        if (verbose)
            std::fprintf(stderr, "[repair] pass %d accepted=%d m1=%.4f m2=%.2f t=%.1fs\n",
                         pass + 1, accepted, s.m1(), 100.0 * (double)s.bad / (double)n, el());
        if (accepted == 0) break;
    }

    // final gates: frozen-metric recomputation + full re-validation
    std::vector<PlacedBox> placed = s.b;
    std::sort(placed.begin(), placed.end(), [](const PlacedBox& a, const PlacedBox& b) {
        if (a.z != b.z) return a.z < b.z;
        if (a.y != b.y) return a.y < b.y;
        if (a.x != b.x) return a.x < b.x;
        if (a.item_type != b.item_type) return a.item_type < b.item_type;
        if (a.w != b.w) return a.w < b.w;
        if (a.d != b.d) return a.d < b.d;
        return a.h < b.h;
    });
    State fs;
    init_state(fs, placed, inst.L, inst.W, inst.H);
    if (!final_validate(fs)) {
        std::fprintf(stderr, "[repair] repaired packing failed final_validate -- no output\n");
        return 3;
    }
    double f1 = plp::m1_std(placed), f2 = plp::m2_pct(placed, inst.L, inst.W);
    if (std::fabs(f1 - fs.m1()) > 1e-6 ||
        std::fabs(f2 * (double)n / 100.0 - fs.bad) > 1e-6) {
        std::fprintf(stderr, "[repair] incremental metric drift -- no output\n");
        return 3;
    }
    vol = 0;
    for (const auto& p : placed) vol += (long long)p.w * p.d * p.h;
    if (vol != src_vol) {
        std::fprintf(stderr, "[repair] volume not preserved -- no output\n");
        return 3;
    }

    RunResult r;
    for (const auto& p : placed)
        r.placements.push_back({p.item_type, p.x, p.y, p.z, p.w, p.d, p.h});
    r.n_boxes = (int)placed.size();
    r.volume = vol;
    r.score = plp::stability_score(placed);
    r.fallback = false;
    r.n_passes = pass;
    r.time_s = el();
    r.seed = 0;
    r.stab_on = true;
    r.m1 = f1;
    r.m2 = f2;
    std::string out_js = plp::to_json(r);
    // append repair fields before the closing brace
    {
        size_t close = out_js.rfind('}');
        std::string extra = ", \"repair_src_moves\": " + std::to_string(moves) +
                            ", \"repair_passes\": " + std::to_string(pass) +
                            ", \"repair_start_m1\": " + plp::py_repr(start_m1);
        out_js.insert(close, extra);
    }
    std::fputs(out_js.c_str(), stdout);
    std::fflush(stdout);
    std::fprintf(stderr, "[go6] %s boxes=%d fill=%.2f%% m1=%.3f m2=%.2f moves=%lld"
                         " passes=%d start_m1=%.3f t=%.1fs src=%s\n",
                 inst_path.c_str(), r.n_boxes,
                 100.0 * (double)vol / ((double)inst.L * inst.W * inst.H),
                 f1, f2, moves, pass, start_m1, r.time_s, src_path.c_str());
    (void)target;
    return 0;
}
