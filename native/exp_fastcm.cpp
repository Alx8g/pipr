// pipr v2 R&D Track 2 — Dynamic Reversible Subword/Token Pre-Transform + Context Mixing
// 100% general-purpose, zero-prior, self-contained, bit-exact symmetric encode/decode.
// Built for Apple Silicon (ARM64 NEON), portable C++20.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "nctr_codec.hpp"
#include "pipr_qrecord.hpp"
#include "pipr_raster2d.hpp"
#include "pipr_varrec.hpp"

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PIPR_NEON 1
#else
#define PIPR_NEON 0
#endif

namespace pipr_fastcm {

static constexpr uint32_t MAGIC = 0x52504950u; // "PIPR"
static constexpr uint8_t FORMAT_VERSION = 6;
static constexpr uint64_t PIPR_FASTCM_MAX_DECODE_BYTES = 128ull * 1024ull * 1024ull;

// ---------------------------------------------------------------------------
// Fast 64-bit / 32-bit mixing hash
// ---------------------------------------------------------------------------
static inline uint64_t hash64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline uint32_t hash32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline uint64_t fnv1a_bytes(const uint8_t *p, size_t n) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

// Demand-zero sparse storage.  calloc pages remain nonresident until a context
// is actually touched, unlike vector zero-fill of the large hash arenas.
template <typename T>
class ZeroBuf {
public:
    ZeroBuf() = default;
    explicit ZeroBuf(size_t n) : n_(n) {
        if (n) ptr_ = allocate(n);
    }
    ~ZeroBuf() { std::free(ptr_); }
    ZeroBuf(const ZeroBuf &o) : n_(o.n_) {
        if (n_) {
            ptr_ = allocate(n_);
            sparse_copy_from(o);
        }
    }
    ZeroBuf &operator=(const ZeroBuf &o) {
        if (this == &o) return *this;
        T *next = o.n_ ? allocate(o.n_) : nullptr;
        std::free(ptr_);
        ptr_ = next;
        n_ = o.n_;
        if (n_) sparse_copy_from(o);
        return *this;
    }
    ZeroBuf(ZeroBuf &&o) noexcept : ptr_(o.ptr_), n_(o.n_) { o.ptr_ = nullptr; o.n_ = 0; }
    ZeroBuf &operator=(ZeroBuf &&o) noexcept {
        if (this == &o) return *this;
        std::free(ptr_);
        ptr_ = o.ptr_; n_ = o.n_;
        o.ptr_ = nullptr; o.n_ = 0;
        return *this;
    }
    inline T &operator[](size_t i) noexcept { return ptr_[i]; }
    inline const T &operator[](size_t i) const noexcept { return ptr_[i]; }
    inline T *data() noexcept { return ptr_; }
    inline const T *data() const noexcept { return ptr_; }
    inline size_t size() const noexcept { return n_; }
private:
    static T *allocate(size_t n) {
        T *p = static_cast<T *>(std::calloc(n, sizeof(T)));
        if (!p) throw std::bad_alloc();
        return p;
    }

    void sparse_copy_from(const ZeroBuf &o) noexcept {
        if (n_) std::memcpy(ptr_, o.ptr_, n_ * sizeof(T));
    }

    T *ptr_ = nullptr;
    size_t n_ = 0;
};

// ---------------------------------------------------------------------------
// Global probability LUTs: stretch (p -> logit) and squash (logit -> p)
// ---------------------------------------------------------------------------
struct Tables {
    std::array<int16_t, 4096> stretch12;
    std::array<int16_t, 65536> stretch16;
    std::array<uint16_t, 4096> squash16;
    std::array<uint16_t, 1024> dt;

    Tables() {
        for (int i = 0; i < 4096; ++i) {
            double d = (i - 2048) / 256.0;
            double p = 1.0 / (1.0 + std::exp(-d));
            int v = (int)std::llround(p * 65536.0);
            if (v < 1) v = 1;
            if (v > 65535) v = 65535;
            squash16[i] = (uint16_t)v;
        }
        for (int i = 0; i < 4096; ++i) {
            double p = (i + 0.5) / 4096.0;
            double s = std::log(p / (1.0 - p)) * 256.0;
            int v = (int)std::llround(s);
            if (v < -2048) v = -2048;
            if (v > 2047) v = 2047;
            stretch12[i] = (int16_t)v;
        }
        for (int i = 0; i < 65536; ++i) {
            double p = (i + 0.5) / 65536.0;
            double s = std::log(p / (1.0 - p)) * 256.0;
            int v = (int)std::llround(s);
            if (v < -2048) v = -2048;
            if (v > 2047) v = 2047;
            stretch16[i] = (int16_t)v;
        }
        for (int i = 0; i < 1024; ++i) {
            dt[i] = (uint16_t)(16384 / (i + i + 3));
        }
    }

    inline uint16_t squash(int d) const noexcept {
        if (d < -2048) return 1;
        if (d > 2047) return 65535;
        return squash16[d + 2048];
    }
};

static const Tables G_TAB;

// ---------------------------------------------------------------------------
// Deterministic 256-state (n0, n1) bit-history state machine
// ---------------------------------------------------------------------------
struct StateTable {
    uint8_t next[256][2];
    uint16_t init_p12[256];

    StateTable() {
        struct Pair { uint8_t n0, n1; };
        std::vector<Pair> pairs;
        pairs.reserve(256);
        pairs.push_back({0, 0});
        for (int k = 1; k <= 40; ++k) {
            pairs.push_back({(uint8_t)k, 0});
            pairs.push_back({0, (uint8_t)k});
        }
        for (int n0 = 1; n0 <= 8; ++n0) {
            for (int n1 = 1; n1 <= 8; ++n1) {
                pairs.push_back({(uint8_t)n0, (uint8_t)n1});
            }
        }
        for (int k = 9; k <= 28; ++k) {
            pairs.push_back({(uint8_t)k, 1});
            pairs.push_back({1, (uint8_t)k});
        }
        for (int k = 9; k <= 22; ++k) {
            pairs.push_back({(uint8_t)k, 2});
            pairs.push_back({2, (uint8_t)k});
        }
        for (int k = 9; k <= 18; ++k) {
            pairs.push_back({(uint8_t)k, 3});
            pairs.push_back({3, (uint8_t)k});
        }
        const int extras[][2] = {
            {10, 5}, {5, 10}, {12, 4}, {4, 12}, {12, 6}, {6, 12},
            {12, 8}, {8, 12}, {12, 10}, {10, 12}, {12, 12},
            {16, 4}, {4, 16}, {16, 8}, {8, 16}, {16, 12}, {12, 16}, {16, 16},
            {24, 6}, {6, 24}, {24, 12}, {12, 24}, {24, 24},
        };
        for (auto &e : extras) {
            if (pairs.size() < 256) pairs.push_back({(uint8_t)e[0], (uint8_t)e[1]});
        }
        while (pairs.size() < 256) pairs.push_back({24, 24});

        auto find_closest = [&](int t0, int t1) -> uint8_t {
            for (size_t i = 0; i < pairs.size(); ++i) {
                if (pairs[i].n0 == t0 && pairs[i].n1 == t1) return (uint8_t)i;
            }
            double p_target = (t1 + 0.5) / (t0 + t1 + 1.0);
            double tot_target = (double)(t0 + t1);
            int best = 0;
            double best_cost = 1e18;
            for (size_t i = 1; i < pairs.size(); ++i) {
                double p = (pairs[i].n1 + 0.5) / (pairs[i].n0 + pairs[i].n1 + 1.0);
                double tot = (double)(pairs[i].n0 + pairs[i].n1);
                if ((t0 > 0 && pairs[i].n0 == 0) || (t1 > 0 && pairs[i].n1 == 0)) continue;
                double dp = p - p_target;
                double dtot = (tot - tot_target) / (tot_target + 4.0);
                double cost = dp * dp * 200.0 + dtot * dtot;
                if (cost < best_cost) {
                    best_cost = cost;
                    best = (int)i;
                }
            }
            return (uint8_t)best;
        };

        for (int s = 0; s < 256; ++s) {
            int n0 = pairs[s].n0;
            int n1 = pairs[s].n1;
            double p = (n1 + 0.5) / (n0 + n1 + 1.0);
            int p12 = (int)std::llround(p * 4096.0);
            init_p12[s] = (uint16_t)std::clamp(p12, 1, 4095);

            {
                int a0 = n0 + 1, a1 = n1;
                if (a1 > 2) a1 = (a1 >> 1) + 1;
                else if (a1 > 0 && a0 > 28) a0 = (a0 >> 1) + 1;
                if (a0 > 40) a0 = 40;
                next[s][0] = find_closest(a0, a1);
            }
            {
                int a0 = n0, a1 = n1 + 1;
                if (a0 > 2) a0 = (a0 >> 1) + 1;
                else if (a0 > 0 && a1 > 28) a1 = (a1 >> 1) + 1;
                if (a1 > 40) a1 = 40;
                next[s][1] = find_closest(a0, a1);
            }
        }
    }
};

static const StateTable G_ST;

// ---------------------------------------------------------------------------
// Core CM building blocks
// ---------------------------------------------------------------------------
class StateMap {
public:
    explicit StateMap(int n = 256, int limit = 256) : limit_(limit), t_(n) {
        for (int i = 0; i < n; ++i) {
            uint32_t p12 = (n == 256) ? G_ST.init_p12[i] : 2048u;
            t_[i] = (p12 << 20);
        }
    }

    inline int p(int cx) noexcept {
        cxt_ = cx;
        return (int)(t_[cx] >> 20);
    }

    inline void update(int bit) noexcept {
        uint32_t &val = t_[cxt_];
        uint32_t n = val & 1023u;
        uint32_t pr = val >> 10;
        if ((int)n < limit_) ++n;
        int target = bit ? ((1 << 22) - 1) : 0;
        int err = target - (int)pr;
        pr = (uint32_t)((int)pr + (((int64_t)err * G_TAB.dt[n]) >> 14));
        val = (pr << 10) | n;
    }

private:
    int limit_;
    int cxt_ = 0;
    std::vector<uint32_t> t_;
};

class DirectMap {
public:
    explicit DirectMap(int n, int shift = 5) : shift_(shift), t_(n, 1u << 15) {}

    inline int p12(int cx) noexcept {
        cxt_ = cx;
        return std::clamp((int)(t_[cx] >> 4), 1, 4095);
    }

    inline void update(int bit) noexcept {
        uint16_t &pr = t_[cxt_];
        if (bit) {
            pr += (uint16_t)((65535u - pr) >> shift_);
        } else {
            pr -= (uint16_t)(pr >> shift_);
        }
    }

private:
    int shift_;
    int cxt_ = 0;
    std::vector<uint16_t> t_;
};

struct alignas(16) NibbleEntry {
    uint8_t tag;
    uint8_t states[15];
};

struct alignas(32) NibbleBucket {
    NibbleEntry way[2];
};

class NibbleHashModel {
public:
    NibbleHashModel(uint32_t log2_buckets, int sm_limit = 200)
        : mask_((1u << log2_buckets) - 1u),
          table_(1u << log2_buckets),
          sm_(256, sm_limit) {}

    NibbleHashModel(const NibbleHashModel &o)
        : mask_(o.mask_), table_(o.table_), sm_(o.sm_) {}

    inline void reset_transient() noexcept {
        cur_ = nullptr;
        st_ptr_ = nullptr;
    }

    inline void prefetch(uint64_t h) const noexcept {
        __builtin_prefetch(&table_[h & mask_], 1, 1);
    }

    inline void set_nibble_context(uint64_t h) noexcept {
        uint32_t idx = (uint32_t)(h & mask_);
        uint8_t tag = (uint8_t)((h >> 24) ^ (h >> 32));
        if (tag == 0) tag = 1;
        NibbleBucket &b = table_[idx];
        if (b.way[0].tag == tag) {
            cur_ = b.way[0].states;
            return;
        }
        if (b.way[1].tag == tag) {
            NibbleEntry tmp = b.way[1];
            b.way[1] = b.way[0];
            b.way[0] = tmp;
            cur_ = b.way[0].states;
            return;
        }
        b.way[1] = b.way[0];
        b.way[0].tag = tag;
        std::memset(b.way[0].states, 0, 15);
        cur_ = b.way[0].states;
    }

    inline int predict(int nib_ctx) noexcept {
        st_ptr_ = &cur_[nib_ctx - 1];
        return sm_.p(*st_ptr_);
    }

    inline void update(int bit) noexcept {
        sm_.update(bit);
        *st_ptr_ = G_ST.next[*st_ptr_][bit];
    }

private:
    uint32_t mask_;
    ZeroBuf<NibbleBucket> table_;
    StateMap sm_;
    uint8_t *cur_ = nullptr;
    uint8_t *st_ptr_ = nullptr;
};

class MatchModel {
public:
    MatchModel(const uint8_t *buf, uint32_t log2_ht8 = 21, uint32_t log2_ht4 = 19,
               bool allow_len3 = false, bool enhanced_2way = false)
        : buf_(buf),
          mask8_((1u << log2_ht8) - 1u),
          mask4_((1u << log2_ht4) - 1u),
          mask3_((1u << 18) - 1u),
          allow_len3_(allow_len3),
          enhanced_2way_(enhanced_2way),
          ht8_(1u << log2_ht8),
          ht4_(1u << log2_ht4),
          ht3_(allow_len3 ? (1u << 18) : 1u),
          sm_(4 * 64 * 2 * 8, 256) {}

    MatchModel(const MatchModel &o)
        : buf_(o.buf_),
          mask8_(o.mask8_), mask4_(o.mask4_), mask3_(o.mask3_),
          allow_len3_(o.allow_len3_), enhanced_2way_(o.enhanced_2way_),
          sm_(o.sm_), match_pos_(o.match_pos_), match_len_(o.match_len_),
          expected_byte_(o.expected_byte_), dist_bin_(o.dist_bin_),
          best_dist_bin_(o.best_dist_bin_), active_in_byte_(o.active_in_byte_),
          used_sm_(o.used_sm_), clone_index_(o.clone_index_) {
        if (o.clone_index_) {
            ht8_ = o.ht8_;
            ht4_ = o.ht4_;
            ht3_ = o.ht3_;
        } else {
            ht8_ = ZeroBuf<PairPos>(o.ht8_.size());
            ht4_ = ZeroBuf<PairPos>(o.ht4_.size());
            ht3_ = ZeroBuf<PairPos>(o.ht3_.size());
            match_pos_ = 0;
            match_len_ = 0;
            expected_byte_ = 0;
            dist_bin_ = 0;
            best_dist_bin_ = 0;
            active_in_byte_ = false;
            used_sm_ = false;
        }
    }

    void set_clone_index(bool v) noexcept { clone_index_ = v; }
    void rebind_buf(const uint8_t *buf) noexcept { buf_ = buf; }
    void reset_index() noexcept {
        ht8_ = ZeroBuf<PairPos>(ht8_.size());
        ht4_ = ZeroBuf<PairPos>(ht4_.size());
        ht3_ = ZeroBuf<PairPos>(ht3_.size());
        match_pos_ = 0;
        match_len_ = 0;
        expected_byte_ = 0;
        dist_bin_ = 0;
        best_dist_bin_ = 0;
        active_in_byte_ = false;
        used_sm_ = false;
    }

    inline void on_byte(uint32_t pos) noexcept {
        if (pos < 8) {
            match_len_ = 0;
            active_in_byte_ = false;
            return;
        }
        uint64_t w8;
        std::memcpy(&w8, buf_ + pos - 8, 8);
        uint32_t w4 = (uint32_t)(w8 >> 32);
        uint64_t key_hi = enhanced_2way_ ? (w8 >> 16) : w8;
        uint32_t h8 = (uint32_t)hash64(key_hi) & mask8_;
        uint32_t h4 = hash32(w4) & mask4_;
        uint32_t w3 = w4 >> 8;
        uint32_t h3 = allow_len3_ ? (hash32(w3) & mask3_) : 0;

        if (match_len_ > 0) {
            if (buf_[match_pos_] == buf_[pos - 1]) {
                ++match_pos_;
                if (match_len_ < 4096) ++match_len_;
            } else {
                match_len_ = 0;
            }
        }

        if (match_len_ == 0) {
            int best_len = 0;
            uint32_t best_pos = 0;

            auto try_pos = [&](uint32_t cand, int min_len) {
                if (cand < 8 || cand >= pos) return;
                if (min_len == 3) {
                    if (buf_[cand - 1] != buf_[pos - 1] ||
                        buf_[cand - 2] != buf_[pos - 2] ||
                        buf_[cand - 3] != buf_[pos - 3]) return;
                    int len = 3;
                    while (len < 64 && cand > (uint32_t)len &&
                           buf_[cand - 1 - len] == buf_[pos - 1 - len]) {
                        ++len;
                    }
                    if (len > best_len) {
                        best_len = len;
                        best_pos = cand;
                        const uint32_t dd = pos - cand;
                        best_dist_bin_ = (dd < 16) ? 0 : ((dd < 256) ? 1 : ((dd < 4096) ? 2 : 3));
                    }
                    return;
                }
                uint32_t cw4;
                std::memcpy(&cw4, buf_ + cand - 4, 4);
                if (cw4 != w4) return;
                int len = 4;
                if (min_len >= 6) {
                    if (buf_[cand - 5] != buf_[pos - 5] || buf_[cand - 6] != buf_[pos - 6]) return;
                    len = 6;
                    if (min_len >= 8) {
                        uint64_t cw8;
                        std::memcpy(&cw8, buf_ + cand - 8, 8);
                        if (cw8 != w8) return;
                        len = 8;
                    }
                }
                while (len < 64 && cand > (uint32_t)len &&
                       buf_[cand - 1 - len] == buf_[pos - 1 - len]) {
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_pos = cand;
                    const uint32_t dd = pos - cand;
                    best_dist_bin_ = (dd < 16) ? 0 : ((dd < 256) ? 1 : ((dd < 4096) ? 2 : 3));
                }
            };

            if (enhanced_2way_) {
                try_pos(ht8_[h8].p0, 6);
                try_pos(ht8_[h8].p1, 6);
                if (best_len < 6) {
                    try_pos(ht4_[h4].p0, 4);
                    try_pos(ht4_[h4].p1, 4);
                }
                if (allow_len3_ && best_len < 4) {
                    try_pos(ht3_[h3].p0, 3);
                    try_pos(ht3_[h3].p1, 3);
                }
            } else {
                try_pos(ht8_[h8].p0, 8);
                if (best_len == 0) try_pos(ht8_[h8].p1, 8);
                if (best_len == 0) try_pos(ht4_[h4].p0, 4);
                if (allow_len3_ && best_len == 0) try_pos(ht3_[h3].p0, 3);
            }
            match_len_ = best_len;
            match_pos_ = best_pos;
            dist_bin_ = best_dist_bin_;
        }

        ht8_[h8].p1 = ht8_[h8].p0;
        ht8_[h8].p0 = pos;
        ht4_[h4].p1 = ht4_[h4].p0;
        ht4_[h4].p0 = pos;
        if (allow_len3_) {
            ht3_[h3].p1 = ht3_[h3].p0;
            ht3_[h3].p0 = pos;
        }

        expected_byte_ = (match_len_ > 0) ? buf_[match_pos_] : 0;
        active_in_byte_ = (match_len_ > 0);
    }

    inline int predict(int bit_idx) noexcept {
        if (!active_in_byte_ || match_len_ == 0) {
            used_sm_ = false;
            return 2048;
        }
        used_sm_ = true;
        int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
        int len_bin = (match_len_ < 63) ? match_len_ : 63;
        int cx = (((dist_bin_ * 64 + len_bin) << 1) | exp_bit) * 8 + bit_idx;
        return sm_.p(cx);
    }

    // Independent match-confidence/length evidence for the second match lane.
    // It is deliberately unsigned by the byte-history state: the mixer learns
    // when this simple copy-confidence prior is trustworthy.
    inline int predict_conf(int bit_idx) noexcept {
        if (!active_in_byte_ || match_len_ == 0) return 2048;
        const int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
        const int eff_len = enhanced_2way_ ? (match_len_ * 2) : match_len_;
        const int margin = 768 / (eff_len + 2) + 128 / (dist_bin_ + 1);
        return exp_bit ? (4095 - margin) : (1 + margin);
    }

    inline void update(int bit, int bit_idx) noexcept {
        if (used_sm_) {
            sm_.update(bit);
            int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
            if (bit != exp_bit) {
                active_in_byte_ = false;
                match_len_ = 0;
            }
        }
    }

    inline int length() const noexcept { return active_in_byte_ ? match_len_ : 0; }
    inline uint8_t expected() const noexcept { return expected_byte_; }
    inline void kill() noexcept { active_in_byte_ = false; match_len_ = 0; }

private:
    struct PairPos { uint32_t p0, p1; };
    const uint8_t *buf_;
    uint32_t mask8_, mask4_, mask3_;
    bool allow_len3_;
    bool enhanced_2way_;
    ZeroBuf<PairPos> ht8_;
    ZeroBuf<PairPos> ht4_;
    ZeroBuf<PairPos> ht3_;
    StateMap sm_;
    uint32_t match_pos_ = 0;
    int match_len_ = 0;
    uint8_t expected_byte_ = 0;
    int dist_bin_ = 0;
    int best_dist_bin_ = 0;
    bool active_in_byte_ = false;
    bool used_sm_ = false;
    bool clone_index_ = false;
};

class IndirectModel {
public:
    explicit IndirectModel(int size_log2)
        : mask_((1u << size_log2) - 1u),
          hist_(1u << size_log2, 0),
          sm_(256, 256) {}

    inline int predict(uint32_t h) noexcept {
        idx_ = h & mask_;
        return sm_.p(hist_[idx_]);
    }

    inline void update(int bit) noexcept {
        sm_.update(bit);
        hist_[idx_] = G_ST.next[hist_[idx_]][bit];
    }

private:
    uint32_t mask_;
    std::vector<uint8_t> hist_;
    StateMap sm_;
    uint32_t idx_ = 0;
};

// ---------------------------------------------------------------------------
// Packed three-candidate two-stage byte-history lane.  Once per byte the lane
// remembers up to three distinct successor bytes for a context; within the byte
// a collision-free 17-bit (prefix,match-mask,votes,repeat,conflict) state is
// queried through a small StateMap.  This is the compact Wave-4 indirect-bank
// mechanism, without the large record-model machinery around it.
// ---------------------------------------------------------------------------
static inline bool ibm_prefix_match(uint8_t byte, int c0, int bit_idx) noexcept {
    if (bit_idx == 0) return true;
    const int shift = 8 - bit_idx;
    const uint32_t partial = (uint32_t)(c0 - (1 << bit_idx));
    return ((uint32_t)byte >> shift) == partial;
}

class IndirectByteLane {
public:
    explicit IndirectByteLane(int log2_entries, int sm_entries = 131072)
        : mask_((1u << log2_entries) - 1u),
          table_(size_t(1) << log2_entries),
          sm_(sm_entries, 256),
          sm_mask_((uint32_t)sm_entries - 1u) {}

    inline void prepare(uint64_t key, bool valid) noexcept {
        valid_ = valid;
        active_ = false;
        hist_ = 0;
        if (!valid_) return;
        idx_ = (uint32_t)key & mask_;
        hist_ = table_[idx_];
        tag_ = (uint32_t)(((key >> 32) ^ (key >> 17) ^ (key >> 5)) & 7u);
        if (((hist_ >> 26) & 3u) != 0 && ((hist_ >> 28) & 7u) != tag_) hist_ = 0;
    }

    inline int p12(int bit_idx, int c0) noexcept {
        const uint32_t nb = (hist_ >> 26) & 3u;
        if (!valid_ || nb == 0) return 2048;
        active_ = true;
        const uint32_t b0 = hist_ & 255u;
        const uint32_t b1 = (hist_ >> 8) & 255u;
        const uint32_t b2 = (hist_ >> 16) & 255u;
        const int bitpos = 7 - bit_idx;
        const uint32_t votes = ((b0 >> bitpos) & 1u) |
                               (((b1 >> bitpos) & 1u) << 1) |
                               (((b2 >> bitpos) & 1u) << 2);
        const uint32_t m0 = ibm_prefix_match((uint8_t)b0, c0, bit_idx) ? 1u : 0u;
        const uint32_t m1 = (nb >= 2 && ibm_prefix_match((uint8_t)b1, c0, bit_idx)) ? 1u : 0u;
        const uint32_t m2 = (nb >= 3 && ibm_prefix_match((uint8_t)b2, c0, bit_idx)) ? 1u : 0u;
        const uint32_t matchmask = m0 | (m1 << 1) | (m2 << 2);
        const uint32_t masked_votes = votes & matchmask;
        const uint32_t rep = (hist_ >> 24) & 3u;
        const uint32_t key = (uint32_t)c0 | (matchmask << 8) | (masked_votes << 11) | (rep << 14);
        return sm_.p((int)(key & sm_mask_));
    }

    inline void update_bit(int bit) noexcept {
        if (active_) sm_.update(bit);
    }

    inline void finish_byte(uint8_t b) noexcept {
        if (valid_) {
            uint32_t h = hist_;
            if ((h & 0x80000000u) == 0) {
                h = (uint32_t)b | (1u << 26) | 0x80000000u;
            } else {
                const uint32_t ob0 = h & 255u;
                const uint32_t ob1 = (h >> 8) & 255u;
                const uint32_t ob2 = (h >> 16) & 255u;
                uint32_t nb = (h >> 26) & 3u;
                uint32_t rep = (h >> 24) & 3u;
                uint32_t b0 = ob0, b1 = ob1, b2 = ob2;
                if ((uint32_t)b == ob0) {
                    rep = std::min<uint32_t>(3, rep + 1);
                } else if (nb >= 2 && (uint32_t)b == ob1) {
                    b0 = (uint32_t)b; b1 = ob0; b2 = ob2; rep = 1;
                } else if (nb >= 3 && (uint32_t)b == ob2) {
                    b0 = (uint32_t)b; b1 = ob0; b2 = ob1; rep = 1;
                } else {
                    b0 = (uint32_t)b; b1 = ob0; b2 = (nb >= 2) ? ob1 : 0u;
                    nb = std::min<uint32_t>(3, nb + 1);
                    rep = 0;
                }
                h = b0 | (b1 << 8) | (b2 << 16) | (rep << 24) | (nb << 26) | 0x80000000u;
            }
            h &= ~(7u << 28);
            h |= (tag_ & 7u) << 28;
            table_[idx_] = h;
        }
        valid_ = false;
        active_ = false;
    }

private:
    uint32_t mask_;
    ZeroBuf<uint32_t> table_;
    StateMap sm_;
    uint32_t sm_mask_;
    uint32_t idx_ = 0;
    uint32_t hist_ = 0;
    uint32_t tag_ = 0;
    bool valid_ = false;
    bool active_ = false;
};

// ---------------------------------------------------------------------------
// Compact order-0..5 PPMD-style escape-cascade byte lane.  Sparse orders 3/4/5
// feed a 256-leaf bit tree once per byte; dense orders 0/1/2 maintain exact
// binary count trees so every bit query is O(1) rather than a 256-symbol scan.
// ---------------------------------------------------------------------------
struct PpmdTreePaths {
    uint16_t p[256][9];
    constexpr PpmdTreePaths() : p{} {
        for (int s = 0; s < 256; ++s) {
            unsigned node = 256u + (unsigned)s;
            for (int j = 0; j < 9; ++j) {
                p[s][j] = (uint16_t)node;
                node >>= 1;
            }
        }
    }
};
inline constexpr PpmdTreePaths PPMD_PATHS{};

struct PpmdBitTree {
    alignas(64) double t[512] = {};
    double uniform = 1.0 / 256.0;

    inline void clear() noexcept {
        for (int i = 0; i < nactive; ++i) t[256 + active[i]] = 0.0;
        nactive = 0;
    }
    inline void set_leaf(uint8_t sym, double v) noexcept {
        t[256u + sym] = v;
        active[nactive++] = sym;
    }
    inline void build() noexcept {
        for (int width = 128; width >= 1; width >>= 1) {
            for (int i = 0; i < width; ++i) {
                const unsigned node = (unsigned)(width + i);
                t[node] = t[node * 2] + t[node * 2 + 1];
            }
        }
    }
    uint8_t active[256] = {};
    int nactive = 0;
};

struct PpmdWeightAcc {
    alignas(64) double w[256] = {};
    uint8_t seen[256];
    uint8_t list[256];
    int n = 0;
    PpmdWeightAcc() { std::memset(seen, 0xff, sizeof(seen)); }
    inline void add(uint8_t sym, double v) noexcept {
        if (seen[sym] == 0xff) {
            seen[sym] = 1;
            list[n++] = sym;
            w[sym] = v;
        } else {
            w[sym] += v;
        }
    }
    inline void flush(PpmdBitTree &tree) noexcept {
        for (int i = 0; i < n; ++i) {
            const uint8_t sym = list[i];
            tree.set_leaf(sym, w[sym]);
            seen[sym] = 0xff;
        }
        tree.build();
        n = 0;
    }
};

class PpmdSparseTable {
public:
    struct Row {
        uint32_t tag;
        uint16_t total;
        uint8_t distinct;
        uint8_t n;
        uint8_t eb[12];
        uint8_t ec[12];
    };
    static_assert(sizeof(Row) == 32);
    static constexpr int WAYS = 4;
    static constexpr uint8_t COUNT_MAX = 63;

    explicit PpmdSparseTable(uint32_t log2_slots)
        : rows_((size_t(1) << log2_slots) + 8u),
          rowptr_(align_rows(rows_.data())),
          bucket_mask_((size_t(1) << log2_slots) / WAYS - 1u) {}

    PpmdSparseTable(const PpmdSparseTable &o)
        : rows_(o.rows_), rowptr_(align_rows(rows_.data())), bucket_mask_(o.bucket_mask_) {}

    static inline Row *align_rows(Row *p) noexcept {
        return (Row *)(((uintptr_t)p + 63u) & ~(uintptr_t)63u);
    }
    static inline uint64_t mix_key(uint64_t x) noexcept {
        x ^= x >> 29;
        x *= 0x9e3779b97f4a7c15ULL;
        x ^= x >> 32;
        return x;
    }
    static inline uint32_t tag_of(uint64_t h) noexcept {
        const uint32_t tag = (uint32_t)(h >> 32);
        return tag ? tag : 1u;
    }

    struct Probe {
        Row *row = nullptr;
        uint32_t tag = 0;
        bool found = false;
        bool valid = false;
    };

    inline Probe probe(uint64_t key) noexcept {
        const uint64_t h = mix_key(key);
        const size_t base = (size_t(h) & bucket_mask_) * WAYS;
        const uint32_t tag = tag_of(h);
        Row *r = rowptr_ + base;
        Probe out;
        out.tag = tag;
        out.valid = true;
#pragma unroll
        for (int w = 0; w < WAYS; ++w) {
            if (r[w].tag == tag) {
                out.row = r + w;
                out.found = true;
                return out;
            }
        }
        int first_empty = -1;
        int victim = 0;
        uint32_t weakest = UINT32_MAX;
#pragma unroll
        for (int w = 0; w < WAYS; ++w) {
            if (r[w].tag == 0) {
                if (first_empty < 0) first_empty = w;
            } else {
                const uint32_t strength = (uint32_t)r[w].total + r[w].distinct;
                if (strength < weakest) {
                    weakest = strength;
                    victim = w;
                }
            }
        }
        out.row = r + ((first_empty >= 0) ? first_empty : victim);
        return out;
    }

    inline Row *materialize(const Probe &pr) noexcept {
        if (pr.found) return pr.row;
        Row *out = pr.row;
        *out = Row{};
        out->tag = pr.tag;
        return out;
    }

    inline void increment(Row *row, uint8_t byte) noexcept {
        for (int i = 0; i < row->n; ++i) {
            if (row->eb[i] == byte) {
                if (row->ec[i] == COUNT_MAX) {
                    rescale(row);
                    increment(row, byte);
                    return;
                }
                ++row->ec[i];
                ++row->total;
                return;
            }
        }
        if (row->n < 12) {
            const int i = row->n++;
            row->eb[i] = byte;
            row->ec[i] = 1;
            ++row->total;
            ++row->distinct;
        }
    }

    inline void apply(const Row *row, double &mass, PpmdWeightAcc &acc) const noexcept {
        if (!row || row->total == 0) return;
        const double dd = (double)row->distinct;
        const double den = (double)row->total + 4.0 * dd;
        const double scale = mass / den;
        for (int i = 0; i < row->n; ++i) acc.add(row->eb[i], scale * (double)row->ec[i]);
        mass *= 4.0 * dd / den;
    }

private:
    void rescale(Row *row) noexcept {
        uint16_t total = 0;
        uint8_t distinct = 0;
        int write = 0;
        for (int read = 0; read < row->n; ++read) {
            const uint8_t c = (uint8_t)(row->ec[read] >> 1);
            if (c != 0) {
                row->eb[write] = row->eb[read];
                row->ec[write] = c;
                total = (uint16_t)(total + c);
                ++distinct;
                ++write;
            }
        }
        row->n = (uint8_t)write;
        row->total = total;
        row->distinct = distinct;
    }

    ZeroBuf<Row> rows_;
    Row *rowptr_ = nullptr;
    size_t bucket_mask_;
};

class PpmdMini {
public:
    PpmdMini()
        : t3_(14), t4_(15), t5_(15),
          d2_index_(65536), d2_ct_(size_t(1024) * 512u),
          d2_total_(1024), d2_distinct_(1024), d2_owner_(1024) {}

    PpmdMini(const PpmdMini &o)
        : t3_(o.t3_), t4_(o.t4_), t5_(o.t5_),
          d2_index_(o.d2_index_), d2_ct_(o.d2_ct_), d2_total_(o.d2_total_),
          d2_distinct_(o.d2_distinct_), d2_owner_(o.d2_owner_),
          d2_rows_used_(o.d2_rows_used_), d2_next_victim_(o.d2_next_victim_),
          ct1_(o.ct1_), total0_(o.total0_), distinct0_(o.distinct0_), ctx8_(o.ctx8_) {
        std::memcpy(total1_, o.total1_, sizeof(total1_));
        std::memcpy(distinct1_, o.distinct1_, sizeof(distinct1_));
        std::memcpy(ct0_, o.ct0_, sizeof(ct0_));
    }

    inline void reset_transients() noexcept {
        pr3_ = pr4_ = pr5_ = PpmdSparseTable::Probe{};
        q2_ = q1_ = nullptr;
        coef2_ = coef1_ = coef0_ = 0.0;
    }

    inline void prepare(uint32_t pos) noexcept {
        tree_.clear();
        pr3_ = pr4_ = pr5_ = PpmdSparseTable::Probe{};
        coef2_ = coef1_ = coef0_ = 0.0;
        q2_ = q1_ = nullptr;
        double mass = 1.0;
        if (pos >= 5) pr5_ = t5_.probe(key<5>());
        if (pos >= 4) pr4_ = t4_.probe(key<4>());
        if (pos >= 3) pr3_ = t3_.probe(key<3>());
        if (pr5_.valid) t5_.apply(pr5_.found ? pr5_.row : nullptr, mass, acc_);
        if (pr4_.valid) t4_.apply(pr4_.found ? pr4_.row : nullptr, mass, acc_);
        if (pr3_.valid) t3_.apply(pr3_.found ? pr3_.row : nullptr, mass, acc_);
        acc_.flush(tree_);

        if (pos >= 2) {
            const uint32_t ctx = (uint32_t)(ctx8_ & 0xffffu);
            const uint16_t ridp = d2_index_[ctx];
            if (ridp != 0) {
                const uint32_t rid = ridp - 1u;
                q2_ = d2_ct_.data() + (size_t(rid) << 9);
                coef2_ = dense_coef(d2_total_[rid], d2_distinct_[rid], mass);
            }
        }
        if (pos >= 1) {
            const uint32_t c1 = (uint32_t)(ctx8_ & 0xffu);
            q1_ = ct1_.data() + (size_t(c1) << 9);
            coef1_ = dense_coef(total1_[c1], distinct1_[c1], mass);
        }
        coef0_ = dense_coef(total0_, distinct0_, mass);
        tree_.uniform = mass * (1.0 / 256.0);
    }

    inline void update(uint32_t pos, uint8_t byte) noexcept {
        if (pos >= 3 && pr3_.valid) t3_.increment(t3_.materialize(pr3_), byte);
        if (pos >= 4 && pr4_.valid) t4_.increment(t4_.materialize(pr4_), byte);
        if (pos >= 5 && pr5_.valid) t5_.increment(t5_.materialize(pr5_), byte);
        if (pos >= 2) update_dense2((uint32_t)(ctx8_ & 0xffffu), byte);
        if (pos >= 1) {
            const uint32_t c1 = (uint32_t)(ctx8_ & 0xffu);
            update_dense_row(ct1_.data() + (size_t(c1) << 9), total1_[c1], distinct1_[c1], byte);
        }
        update_dense_row(ct0_, total0_, distinct0_, byte);
        ctx8_ = (ctx8_ << 8) | byte;
    }

    inline void shift_only(uint8_t byte) noexcept { ctx8_ = (ctx8_ << 8) | byte; }

    inline int bit_p12(int bit_idx, int c0) const noexcept {
        const unsigned n0 = (unsigned)c0 * 2u;
        const unsigned n1 = n0 + 1u;
        const int child_len = 1 << (7 - bit_idx);
        const double u = tree_.uniform * (double)child_len;
        double z = tree_.t[n0];
        double o = tree_.t[n1];
        if (coef2_ != 0.0) {
            z += coef2_ * (double)q2_[n0];
            o += coef2_ * (double)q2_[n1];
        }
        if (coef1_ != 0.0) {
            z += coef1_ * (double)q1_[n0];
            o += coef1_ * (double)q1_[n1];
        }
        if (coef0_ != 0.0) {
            z += coef0_ * (double)ct0_[n0];
            o += coef0_ * (double)ct0_[n1];
        }
        z += u;
        o += u;
        const double tot = z + o;
        if (tot <= 1e-15) return 2048;
        const int r = (int)(o / tot * 4096.0 + 0.5);
        return std::clamp(r, 1, 4095);
    }

private:
    template <int K>
    inline uint64_t key() const noexcept {
        return ctx8_ & ((uint64_t(1) << (8 * K)) - 1u);
    }
    static inline double dense_coef(uint32_t total, uint32_t distinct, double &mass) noexcept {
        if (total == 0 || distinct == 0) return 0.0;
        const double dd = (double)distinct;
        const double den = (double)total + 4.0 * dd;
        const double coef = mass / den;
        mass *= 4.0 * dd / den;
        return coef;
    }
    static inline void ct_increment(uint16_t *ct, uint8_t byte) noexcept {
        unsigned node = 256u + byte;
        while (true) {
            ++ct[node];
            if (node == 1) break;
            node >>= 1;
        }
    }
    static inline void ct_rescale(uint16_t *ct, uint16_t &total, uint16_t &distinct) noexcept {
        uint16_t sum = 0;
        uint16_t d = 0;
        for (int s = 0; s < 256; ++s) {
            const uint16_t c = (uint16_t)(ct[256 + s] >> 1);
            ct[256 + s] = c;
            sum = (uint16_t)(sum + c);
            if (c != 0) ++d;
        }
        for (int node = 255; node >= 1; --node) ct[node] = (uint16_t)(ct[node * 2] + ct[node * 2 + 1]);
        total = sum;
        distinct = d;
    }
    static inline void update_dense_row(uint16_t *ct, uint16_t &total, uint16_t &distinct, uint8_t byte) noexcept {
        if (ct[256 + byte] == 255) ct_rescale(ct, total, distinct);
        if (ct[256 + byte] == 0) ++distinct;
        ct_increment(ct, byte);
        ++total;
    }
    inline void update_dense2(uint32_t ctx, uint8_t byte) noexcept {
        uint16_t ridp = d2_index_[ctx];
        uint32_t rid;
        if (ridp == 0) {
            if (d2_rows_used_ < 1024) {
                rid = d2_rows_used_++;
            } else {
                rid = d2_next_victim_;
                d2_next_victim_ = (d2_next_victim_ + 1u) & 1023u;
                const uint32_t old_ctx = d2_owner_[rid];
                d2_index_[old_ctx] = 0;
                std::memset(d2_ct_.data() + (size_t(rid) << 9), 0, 512u * sizeof(uint16_t));
                d2_total_[rid] = 0;
                d2_distinct_[rid] = 0;
            }
            d2_owner_[rid] = (uint16_t)ctx;
            d2_index_[ctx] = (uint16_t)(rid + 1u);
        } else {
            rid = ridp - 1u;
        }
        update_dense_row(d2_ct_.data() + (size_t(rid) << 9), d2_total_[rid], d2_distinct_[rid], byte);
    }

    PpmdSparseTable t3_, t4_, t5_;
    ZeroBuf<uint16_t> d2_index_;
    ZeroBuf<uint16_t> d2_ct_;
    ZeroBuf<uint16_t> d2_total_;
    ZeroBuf<uint16_t> d2_distinct_;
    ZeroBuf<uint16_t> d2_owner_;
    uint32_t d2_rows_used_ = 0;
    uint32_t d2_next_victim_ = 0;
    ZeroBuf<uint16_t> ct1_{256 * 512};
    uint16_t total1_[256] = {};
    uint16_t distinct1_[256] = {};
    alignas(64) uint16_t ct0_[512] = {};
    uint16_t total0_ = 0;
    uint16_t distinct0_ = 0;
    PpmdSparseTable::Probe pr3_, pr4_, pr5_;
    PpmdWeightAcc acc_;
    PpmdBitTree tree_;
    const uint16_t *q2_ = nullptr;
    const uint16_t *q1_ = nullptr;
    double coef2_ = 0.0;
    double coef1_ = 0.0;
    double coef0_ = 0.0;
    uint64_t ctx8_ = 0;
};

static constexpr int NUM_MODELS = 13;

class Mixer {
public:
    Mixer(int num_contexts, int lr_shift = 7)
        : lr_shift_(lr_shift), weights_(num_contexts * NUM_MODELS, 128) {}

    inline int predict(int cx, const int16_t *inputs) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * NUM_MODELS];
        int32_t sum = 0;
#if PIPR_NEON
        const int16x8_t x0 = vld1q_s16(inputs);
        const int16x8_t w0 = vld1q_s16(w);
        const int16x4_t x1 = vld1_s16(inputs + 8);
        const int16x4_t w1 = vld1_s16(w + 8);
        int32x4_t acc0 = vmull_s16(vget_low_s16(x0), vget_low_s16(w0));
        int32x4_t acc1 = vmull_s16(vget_high_s16(x0), vget_high_s16(w0));
        acc0 = vmlal_s16(acc0, x1, w1);
        sum = vaddvq_s32(vaddq_s32(acc0, acc1)) + (int32_t)inputs[12] * (int32_t)w[12];
#else
        for (int i = 0; i < NUM_MODELS; ++i) {
            sum += (int32_t)inputs[i] * (int32_t)w[i];
        }
#endif
        int d = sum >> 11;
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    inline void update(int bit, const int16_t *inputs) noexcept {
        int32_t err = ((bit ? 65536 : 0) - (int32_t)last_p16_) >> lr_shift_;
        if (err == 0) return;
        int16_t *w = &weights_[cxt_ * NUM_MODELS];
#if PIPR_NEON
        const int32x4_t verr = vdupq_n_s32(err);
        {
            const int16x8_t xv = vld1q_s16(inputs);
            int16x8_t wv = vld1q_s16(w);
            const int32x4_t lo = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_low_s16(xv)), verr), 10);
            const int32x4_t hi = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_high_s16(xv)), verr), 10);
            const int16x8_t delta = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
            wv = vqaddq_s16(wv, delta);
            vst1q_s16(w, wv);
        }
        {
            const int16x4_t xv = vld1_s16(inputs + 8);
            int16x4_t wv = vld1_s16(w + 8);
            const int32x4_t d32 = vshrq_n_s32(vmulq_s32(vmovl_s16(xv), verr), 10);
            const int16x4_t delta = vqmovn_s32(d32);
            wv = vqadd_s16(wv, delta);
            vst1_s16(w + 8, wv);
        }
        {
            const int32_t delta = ((int32_t)inputs[12] * err) >> 10;
            int32_t nw = (int32_t)w[12] + delta;
            if (nw < -32768) nw = -32768;
            if (nw > 32767) nw = 32767;
            w[12] = (int16_t)nw;
        }
#else
        for (int i = 0; i < NUM_MODELS; ++i) {
            int32_t delta = ((int32_t)inputs[i] * err) >> 10;
            int32_t nw = (int32_t)w[i] + delta;
            if (nw < -32768) nw = -32768;
            if (nw > 32767) nw = 32767;
            w[i] = (int16_t)nw;
        }
#endif
    }

private:
    int lr_shift_;
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
    std::vector<int16_t> weights_;
};

class APM {
public:
    explicit APM(int num_contexts, int rate = 7)
        : rate_(rate), t_(num_contexts * 33) {
        for (int c = 0; c < num_contexts; ++c) {
            for (int j = 0; j < 33; ++j) {
                int d = (j - 16) * 128;
                t_[c * 33 + j] = ((uint32_t)G_TAB.squash(d) << 16) | 8u;
            }
        }
    }

    inline uint16_t p(int d, int cx) noexcept {
        int x = std::clamp(d + 2048, 0, 4095);
        int bin = x >> 7;
        int wt = x & 127;
        idx_ = cx * 33 + bin;
        uint32_t p0 = t_[idx_] >> 16;
        uint32_t p1 = t_[idx_ + 1] >> 16;
        uint32_t pr = (p0 * (128 - wt) + p1 * wt) >> 7;
        return (uint16_t)std::clamp<uint32_t>(pr, 1, 65535);
    }

    inline void update(int bit) noexcept {
        const int target = bit ? ((1 << 24) - 1) : 0;
        auto upd = [&](uint32_t &v) {
            uint32_t n = v & 255u;
            uint32_t pr = v >> 8;
            if (n < 255u) ++n;
            const int sh = (n < 16u) ? 4 : ((n < 48u) ? 5 : ((n < 128u) ? 6 : rate_));
            pr = (uint32_t)((int)pr + ((target - (int)pr) >> sh));
            v = (pr << 8) | n;
        };
        upd(t_[idx_]);
        upd(t_[idx_ + 1]);
    }

private:
    int rate_;
    int idx_ = 0;
    std::vector<uint32_t> t_;
};

class RangeEncoder {
public:
    explicit RangeEncoder(std::vector<uint8_t> &out) : out_(out) {}

    inline void encode(int bit, uint16_t p16) noexcept {
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        if (bit) {
            x2_ = xmid;
        } else {
            x1_ = xmid + 1;
        }
        while (((x1_ ^ x2_) & 0xFF000000u) == 0u) {
            out_.push_back((uint8_t)(x2_ >> 24));
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xFFu;
        }
    }

    void finish() {
        out_.push_back((uint8_t)(x1_ >> 24));
        out_.push_back((uint8_t)(x1_ >> 16));
        out_.push_back((uint8_t)(x1_ >> 8));
        out_.push_back((uint8_t)(x1_));
    }

private:
    std::vector<uint8_t> &out_;
    uint32_t x1_ = 0;
    uint32_t x2_ = 0xFFFFFFFFu;
};

static constexpr size_t CM_RANGE_MAX_OVERREAD = 8;
static constexpr size_t FAST_RANGE_MAX_OVERREAD = 8;

class RangeDecoder {
public:
    RangeDecoder(const uint8_t *data, size_t len) : data_(data), len_(len) {
        for (int i = 0; i < 4; ++i) {
            x_ = (x_ << 8) | read_byte();
        }
    }

    inline int decode(uint16_t p16) noexcept {
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        int bit = (x_ <= xmid) ? 1 : 0;
        if (bit) {
            x2_ = xmid;
        } else {
            x1_ = xmid + 1;
        }
        while (((x1_ ^ x2_) & 0xFF000000u) == 0u) {
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xFFu;
            x_ = (x_ << 8) | read_byte();
        }
        return bit;
    }

    inline bool failed() const noexcept { return failed_; }
    inline size_t overread() const noexcept { return overread_; }
    inline size_t bytes_read() const noexcept { return pos_; }

private:
    inline uint8_t read_byte() noexcept {
        if (pos_ < len_) return data_[pos_++];
        ++overread_;
        if (overread_ > CM_RANGE_MAX_OVERREAD) failed_ = true;
        return 0;
    }

    const uint8_t *data_;
    size_t len_;
    size_t pos_ = 0;
    size_t overread_ = 0;
    bool failed_ = false;
    uint32_t x1_ = 0;
    uint32_t x2_ = 0xFFFFFFFFu;
    uint32_t x_ = 0;
};

// ---------------------------------------------------------------------------
// Dynamic Reversible Dictionary with Adaptive 8-Way Prefix Folding!
// Roles (in transformed byte stream):
//   0: literal byte
//   1: ESC (followed by 1 literal byte)
//   2: 1-byte token (dict1[idx])
//   3..10: 2-byte prefix for modifier m = role - 3 (followed by b2 -> stem id = p*256 + b2):
//     mod 0 (role 3): bare stem:          dict2[id]
//     mod 1 (role 4): space + stem:       ' ' + dict2[id]
//     mod 2 (role 5): Cap(stem):          upper(s[0]) + s[1..]
//     mod 3 (role 6): space + Cap(stem):  ' ' + upper(s[0]) + s[1..]
//     mod 4 (role 7): '_' + stem:         '_' + dict2[id]
//     mod 5 (role 8): '.' + stem:         '.' + dict2[id]
//     mod 6 (role 9): '(' + stem:         '(' + dict2[id]
//     mod 7 (role 10): '.' + Cap(stem):   '.' + upper(s[0]) + s[1..]
// ---------------------------------------------------------------------------
static constexpr int NUM_MODS = 8;

struct DynDict {
    bool active = false;
    bool has_esc = false;
    uint8_t esc_byte = 0;

    std::array<uint8_t, 256> role{};
    std::array<uint8_t, 256> code_idx{};

    std::vector<uint8_t> codes1;
    std::array<std::vector<uint8_t>, NUM_MODS> mod_prefixes; // each size 0 or p2
    std::vector<std::string> dict1;
    std::vector<std::string> dict2;
    size_t p2 = 0;

    struct TokMeta {
        uint8_t first_byte = 0;
        uint8_t last_byte = 0;
        uint8_t last_nl = 0;
        uint8_t nl_col = 0;
        uint8_t len = 0;
        uint32_t stem_hash = 0;
    };
    std::vector<TokMeta> meta1;
    std::vector<TokMeta> meta2;

    void build_tables() {
        role.fill(0);
        code_idx.fill(0);
        p2 = mod_prefixes[0].size();
        if (has_esc) role[esc_byte] = 1;
        for (size_t i = 0; i < codes1.size(); ++i) {
            role[codes1[i]] = 2;
            code_idx[codes1[i]] = (uint8_t)i;
        }
        for (int m = 0; m < NUM_MODS; ++m) {
            for (size_t i = 0; i < mod_prefixes[m].size(); ++i) {
                role[mod_prefixes[m][i]] = (uint8_t)(3 + m);
                code_idx[mod_prefixes[m][i]] = (uint8_t)i;
            }
        }
        auto make_meta = [](const std::string &s) -> TokMeta {
            TokMeta tm;
            if (!s.empty()) {
                tm.first_byte = (uint8_t)s.front();
                tm.last_byte = (uint8_t)s.back();
                tm.len = (uint8_t)std::min<size_t>(s.size(), 255);
                size_t nl = s.rfind('\n');
                if (nl != std::string::npos) {
                    tm.last_nl = 1;
                    tm.nl_col = (uint8_t)std::min<size_t>(s.size() - 1 - nl, 255);
                } else {
                    tm.last_nl = 0;
                    tm.nl_col = tm.len;
                }
                size_t st = 0;
                if (s.size() > 1 && (s[0] == ' ' || s[0] == '_' || s[0] == '.' || s[0] == '(')) st = 1;
                uint64_t h = 0xcbf29ce484222325ULL;
                for (size_t k = st; k < s.size(); ++k) {
                    uint8_t c = (uint8_t)s[k];
                    if (c >= 'A' && c <= 'Z') c += 32;
                    h ^= c;
                    h *= 0x100000001b3ULL;
                }
                tm.stem_hash = (uint32_t)(h ^ (h >> 32));
            }
            return tm;
        };
        meta1.resize(dict1.size());
        for (size_t i = 0; i < dict1.size(); ++i) meta1[i] = make_meta(dict1[i]);
        meta2.resize(dict2.size());
        for (size_t i = 0; i < dict2.size(); ++i) meta2[i] = make_meta(dict2[i]);
    }
};

// ---------------------------------------------------------------------------
// Complete Byte-Level Context-Mixing Predictor (with bitmaskable CM-aware features)
// cm_bits:
//   0        : exact baseline CM (unaware)
//   bit 0 (1): enable token-aware base (t1/t2/t3/tcol + 3B match)
//   bit 1 (2): split o0_ by is_b2
//   bit 2 (4): split o1_/mix0_/apm0_ by after_tok2 (512 bank)
//   bit 3 (8): split mix1_/apm1_ by is_b2
//   bit 4(16): replace o12_ (bh[5]) with reconstructed whole-word (w0_, w1_, sep_)
//   bit 5(32): replace sp24_ (bh[10]) with reconstructed orig prev_line_[col_]
//   bit 6(64): use stem_hash s1_ instead of exact t1_ in bh[6]
//   bit 7(128): enhanced 2-way ht6/ht4/ht3 MatchModel
//   bit 8(256): exact B2 <= max_b2 range clamping on last prefix block
//   bit 9(512): replace o8_ (bh[4]) with Order-2 canonical stem (s1_, s2_, p_salt)
//   bit10(1024): replace t2_ (bh[9]) with canonical stem skip-1 (s2_, p_salt)
//   bit11(2048): replace t1_+t2_+t3_ (bh[8]) with canonical stem Order-3 (s1_, s2_, s3_, p_salt)
//   bit12(4096): replace o6_ (bh[3]) with o5_ (5-byte context)
// ---------------------------------------------------------------------------
static constexpr int TWO_SPEED_LEVEL_FLAG = 16;
static inline constexpr int cm_level(int level) noexcept { return level < 0 ? level : (level & 15); }

class Predictor {
public:
    explicit Predictor(const uint8_t *buf, int level = 1, const DynDict *dict = nullptr,
                       uint16_t cm_bits = 0, int lr_shift = 7, int apm_rate = 7)
        : buf_(buf),
          dict_((cm_bits & 1) && dict && dict->active ? dict : nullptr),
          bits_(dict_ ? cm_bits : 0),
          o0_((bits_ & 2) ? 512 : 256, 5),
          o1_(((bits_ & 4) ? 512 : 256) * 256, 6),
          o2_(cm_level(level) < 0 ? 12 : (14 + cm_level(level)), 200),
          o3_(cm_level(level) < 0 ? 12 : (15 + cm_level(level)), 200),
          o4_(cm_level(level) < 0 ? 12 : (15 + cm_level(level)), 200),
          o6_(cm_level(level) < 0 ? 12 : (15 + cm_level(level)), 200),
          o8_(cm_level(level) < 0 ? 12 : (16 + cm_level(level)), 200),
          o12_(cm_level(level) < 0 ? 12 : (14 + cm_level(level)), 200),
          word0_(cm_level(level) < 0 ? 12 : (14 + cm_level(level)), 200),
          word1_(cm_level(level) < 0 ? 12 : (14 + cm_level(level)), 200),
          sp13_(cm_level(level) < 0 ? 12 : (13 + cm_level(level)), 200),
          match_(buf, cm_level(level) < 0 ? 13 : (16 + cm_level(level)), cm_level(level) < 0 ? 12 : (14 + cm_level(level)), false, (bits_ & 128) != 0),
          ibword_(16), ibo2_(16),
          mix0_(((bits_ & 4) ? 512 : 256) * 8, lr_shift),
          mix1_(((bits_ & 8) ? 16 : 8) * 256, lr_shift),
          mix2_(64 * 16, lr_shift),
          apm0_(((bits_ & 4) ? 512 : 256) * 16, apm_rate),
          apm1_(256 * ((bits_ & 8) ? 16 : 8), apm_rate)
    {
        two_speed_ = level >= 0 && (level & TWO_SPEED_LEVEL_FLAG) != 0;
        for (int i = 0; i < FAST_CTX; ++i) { fast_p_[i] = 58982; fast_n_[i] = 0; }
        prev_line_.fill(0);
        prev_line2_.fill(0);
        cur_line_.fill(0);
        prev_tline_.fill(0);
        cur_tline_.fill(0);
    }

    void set_seed_match_clone(bool warm_match_index) noexcept {
        match_.set_clone_index(warm_match_index);
    }

    void rebind_seeded_buffer(const uint8_t *buf, bool warm_match_index) noexcept {
        buf_ = buf;
        match_.rebind_buf(buf);
        o2_.reset_transient();
        o3_.reset_transient();
        o4_.reset_transient();
        o6_.reset_transient();
        o8_.reset_transient();
        o12_.reset_transient();
        word0_.reset_transient();
        word1_.reset_transient();
        sp13_.reset_transient();
        ppmd_.reset_transients();
        if (!warm_match_index) match_.reset_index();
    }

    inline void start_byte(uint32_t pos) noexcept { begin_byte(pos); prepare_models(); }

    // Cheap per-byte state that must run for every byte (history, token
    // state machine, match finder).  prepare_models() does the hashing and
    // model lookups and is skipped for bytes coded by the two-speed flag.
    inline void begin_byte(uint32_t pos) noexcept {
        pos_ = pos;
        c1_ = (pos >= 1) ? buf_[pos - 1] : 0;
        c2_ = (pos >= 2) ? buf_[pos - 2] : 0;
        c3_ = (pos >= 3) ? buf_[pos - 3] : 0;
        c4_ = (pos >= 4) ? buf_[pos - 4] : 0;
        c5_ = (pos >= 5) ? buf_[pos - 5] : 0;
        c6_ = (pos >= 6) ? buf_[pos - 6] : 0;
        b2_max_ = 255;

        if (!dict_) {
            if (pos >= 1) feed_orig_byte(c1_);
            match_.on_byte(pos);
            c1_ctx_ = c1_;
            c1_class_ = byte_class(c1_);
            is_b2_ = 0;
            after_tok2_ = 0;
        } else {
            bool need_orig = (bits_ & (16 | 32)) != 0;
            after_tok2_ = 0;
            if (pos >= 1) {
                uint8_t ch = c1_;
                if (tok_state_ == 1) {
                    if (need_orig) feed_orig_byte(ch);
                    push_token_event(0x10000u | ch, ch, ch, ch == '\n', ch == '\n' ? 0 : 1);
                    tok_state_ = 0;
                    c1_ctx_ = ch;
                    c1_class_ = byte_class(ch);
                } else if (tok_state_ >= 2) {
                    int mod = tok_state_ - 2; // 0..5
                    uint32_t tid = ((uint32_t)tok_prefix_idx_ << 8) | ch;
                    uint8_t last_b = ch;
                    bool has_nl = false;
                    uint8_t dcol = 1;
                    uint32_t shash = tid;
                    if (tid < dict_->dict2.size()) {
                        if (need_orig) {
                            if (mod == 1 || mod == 3) feed_orig_byte(' ');
                            else if (mod == 4) feed_orig_byte('_');
                            else if (mod == 5 || mod == 7) feed_orig_byte('.');
                            else if (mod == 6) feed_orig_byte('(');
                            const auto &s = dict_->dict2[tid];
                            for (size_t k = 0; k < s.size(); ++k) {
                                uint8_t oc = (uint8_t)s[k];
                                if (k == 0 && (mod == 2 || mod == 3 || mod == 7) && oc >= 'a' && oc <= 'z') oc -= 32;
                                feed_orig_byte(oc);
                            }
                        }
                        const auto &m = dict_->meta2[tid];
                        last_b = m.last_byte;
                        has_nl = (m.last_nl != 0);
                        dcol = m.nl_col;
                        shash = m.stem_hash;
                    }
                    uint32_t full_id = ((uint32_t)(3 + mod) << 16) | tid;
                    push_token_event(full_id, shash, last_b, has_nl, dcol);
                    tok_state_ = 0;
                    after_tok2_ = 1;
                    c1_ctx_ = last_b;
                    c1_class_ = byte_class(last_b);
                } else {
                    uint8_t r = dict_->role[ch];
                    if (r == 0) {
                        if (need_orig) feed_orig_byte(ch);
                        push_token_event(0x10000u | ch, ch, ch, ch == '\n', ch == '\n' ? 0 : 1);
                        tok_state_ = 0;
                        c1_ctx_ = ch;
                        c1_class_ = byte_class(ch);
                    } else if (r == 1) {
                        tok_state_ = 1;
                        c1_ctx_ = ch;
                        c1_class_ = 14;
                    } else if (r == 2) {
                        uint32_t tid = dict_->code_idx[ch];
                        uint8_t last_b = ch;
                        bool has_nl = false;
                        uint8_t dcol = 1;
                        uint32_t shash = tid;
                        if (tid < dict_->dict1.size()) {
                            if (need_orig) {
                                for (uint8_t oc : dict_->dict1[tid]) feed_orig_byte(oc);
                            }
                            const auto &m = dict_->meta1[tid];
                            last_b = m.last_byte;
                            has_nl = (m.last_nl != 0);
                            dcol = m.nl_col;
                            shash = m.stem_hash;
                        }
                        push_token_event(0x20000u | tid, shash, last_b, has_nl, dcol);
                        tok_state_ = 0;
                        c1_ctx_ = ch;
                        c1_class_ = byte_class(last_b);
                    } else {
                        // r in 3..8 -> modifier m = r - 3 -> tok_state_ = 2 + m
                        tok_state_ = (int)(r - 1);
                        tok_prefix_idx_ = dict_->code_idx[ch];
                        tok_prefix_byte_ = ch;
                        c1_ctx_ = ch;
                        c1_class_ = 15;
                    }
                }
            }

            is_b2_ = (tok_state_ >= 2) ? 1 : 0;
            if (is_b2_ && (bits_ & 256)) {
                size_t base = (size_t)tok_prefix_idx_ << 8;
                if (base < dict_->dict2.size()) {
                    size_t rem = dict_->dict2.size() - base;
                    b2_max_ = (rem >= 256) ? 255 : (int)(rem - 1);
                }
            }

            match_.on_byte(pos);
        }
        fast_eval();
    }

    inline void prepare_models() noexcept {
        const uint32_t pos = pos_;
        if (!dict_) {
            uint64_t h2 = (uint64_t)c1_ | ((uint64_t)c2_ << 8);
            uint64_t h3 = h2 | ((uint64_t)c3_ << 16);
            uint64_t h4 = h3 | ((uint64_t)c4_ << 24);
            uint64_t h6 = h4 | ((uint64_t)c5_ << 32) | ((uint64_t)c6_ << 40);
            uint64_t h8 = h6;
            if (pos >= 8) std::memcpy(&h8, buf_ + pos - 8, 8);
            uint64_t h12 = h8;
            if (pos >= 12) {
                uint32_t hi4;
                std::memcpy(&hi4, buf_ + pos - 12, 4);
                h12 = hash64(h8) ^ ((uint64_t)hi4 * 0x9e3779b97f4a7c15ULL);
            }

            uint8_t pl_col = (col_ < 512) ? prev_line_[col_] : 0;
            uint8_t pl_next = (col_ + 1 < 512) ? prev_line_[col_ + 1] : 0;

            bh_[0] = hash64(h2 ^ 0x1111ULL);
            bh_[1] = hash64(h3 ^ 0x2222ULL);
            bh_[2] = hash64(h4 ^ 0x3333ULL);
            bh_[3] = hash64(h6 ^ 0x4444ULL);
            bh_[4] = hash64(h8 ^ 0x5555ULL);
            bh_[5] = hash64(h12 ^ 0x6666ULL);
            bh_[6] = hash64(w0_ ^ ((uint64_t)sep_ << 56) ^ 0x7777ULL);
            bh_[7] = hash64(w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^ 0x8888ULL);
            bh_[8] = hash64(w0_ ^ (w2_ * 0xbf58476d1ce4e5b9ULL) ^ 0x9999ULL);
            bh_[9] = hash64(((uint64_t)c1_ | ((uint64_t)c3_ << 8) | ((uint64_t)c4_ << 16)) ^ 0xaaaaULL);
            bh_[10] = hash64(((uint64_t)c2_ | ((uint64_t)c4_ << 8) | ((uint64_t)c6_ << 16)) ^ 0xbbbbULL);
            bh_[11] = hash64(((uint64_t)pl_col | ((uint64_t)pl_next << 8) | ((uint64_t)c1_ << 16) |
                              ((uint64_t)(col_ & 63) << 24)) ^ 0xccccULL);
        } else {
            uint64_t h2 = (uint64_t)c1_ | ((uint64_t)c2_ << 8);
            uint64_t h3 = h2 | ((uint64_t)c3_ << 16);
            uint64_t h4 = h3 | ((uint64_t)c4_ << 24);
            uint64_t h6 = h4 | ((uint64_t)c5_ << 32) | ((uint64_t)c6_ << 40);
            uint64_t h8 = h6;
            if (pos >= 8) std::memcpy(&h8, buf_ + pos - 8, 8);
            uint64_t h12 = h8;
            if (pos >= 12) {
                uint32_t hi4;
                std::memcpy(&hi4, buf_ + pos - 12, 4);
                h12 = hash64(h8) ^ ((uint64_t)hi4 * 0x9e3779b97f4a7c15ULL);
            }

            uint64_t st_salt = is_b2_ ? ((uint64_t)tok_prefix_byte_ * 0x9e3779b97f4a7c15ULL) : 0ULL;
            uint64_t p_salt = is_b2_ ? ((uint64_t)(tok_prefix_idx_ + 1) * 0xbf58476d1ce4e5b9ULL) : 0ULL;

            uint32_t pt_col = (tcol_ < 256) ? prev_tline_[tcol_] : 0;
            uint32_t pt_next = (tcol_ + 1 < 256) ? prev_tline_[tcol_ + 1] : 0;

            bh_[0] = hash64(h2 ^ 0x1111ULL);
            bh_[1] = hash64(h3 ^ 0x2222ULL);
            bh_[2] = hash64(h4 ^ 0x3333ULL);
            if (bits_ & 4096) {
                uint64_t h5 = h4 | ((uint64_t)c5_ << 32);
                bh_[3] = hash64(h5 ^ 0x4444ULL);
            } else {
                bh_[3] = hash64(h6 ^ 0x4444ULL);
            }
            if (bits_ & 512) {
                bh_[4] = hash64(((uint64_t)s1_ ^ ((uint64_t)s2_ << 32)) ^ p_salt ^ 0x5555ULL);
            } else {
                bh_[4] = hash64(h8 ^ 0x5555ULL);
            }
            if (bits_ & 16) {
                bh_[5] = hash64(w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)sep_ << 56) ^ st_salt ^ 0x6666ULL);
            } else {
                bh_[5] = hash64(h12 ^ 0x6666ULL);
            }
            if (bits_ & 64) {
                bh_[6] = hash64(((uint64_t)s1_ * 0x9e3779b97f4a7c15ULL) ^ p_salt ^ 0x7777ULL);
            } else {
                bh_[6] = hash64(((uint64_t)t1_ * 0x9e3779b97f4a7c15ULL) ^ st_salt ^ 0x7777ULL);
            }
            if (bits_ & 8192) {
                bh_[7] = hash64(((uint64_t)s1_ ^ ((uint64_t)s2_ << 32)) ^ p_salt ^ 0x8888ULL);
            } else {
                bh_[7] = hash64(((uint64_t)t1_ ^ ((uint64_t)t2_ << 20)) ^ st_salt ^ 0x8888ULL);
            }
            if (bits_ & 2048) {
                bh_[8] = hash64(((uint64_t)s1_ ^ ((uint64_t)s2_ << 21) ^ ((uint64_t)s3_ << 42)) ^ p_salt ^ 0x9999ULL);
            } else {
                bh_[8] = hash64(((uint64_t)t1_ ^ ((uint64_t)t2_ << 20) ^ ((uint64_t)t3_ << 40)) ^ st_salt ^ 0x9999ULL);
            }
            if (bits_ & 1024) {
                bh_[9] = hash64(((uint64_t)s2_ * 0xbf58476d1ce4e5b9ULL) ^ p_salt ^ 0xaaaaULL);
            } else {
                bh_[9] = hash64(((uint64_t)t2_ * 0xbf58476d1ce4e5b9ULL) ^ st_salt ^ 0xaaaaULL);
            }
            if (bits_ & 32) {
                uint8_t pl_col = (col_ < 512) ? prev_line_[col_] : 0;
                uint8_t pl_next = (col_ + 1 < 512) ? prev_line_[col_ + 1] : 0;
                bh_[10] = hash64(((uint64_t)pl_col | ((uint64_t)pl_next << 8) | ((uint64_t)last_orig_byte_ << 16) |
                                  ((uint64_t)(col_ & 63) << 24)) ^ st_salt ^ 0xbbbbULL);
            } else if (bits_ & 16384) {
                bh_[10] = hash64(((uint64_t)s1_ ^ ((uint64_t)s3_ << 32)) ^ ((uint64_t)last_orig_byte_ << 24) ^ p_salt ^ 0xbbbbULL);
            } else {
                bh_[10] = hash64(((uint64_t)t1_ ^ ((uint64_t)t3_ << 20)) ^ ((uint64_t)last_orig_byte_ << 48) ^ st_salt ^ 0xbbbbULL);
            }
            bh_[11] = hash64(((uint64_t)pt_col ^ ((uint64_t)pt_next << 20) ^ ((uint64_t)(tcol_ & 63) << 40)) ^
                             ((bits_ & 16384) ? p_salt : st_salt) ^ 0xccccULL);
        }

        const bool iwvalid = ibm_len_ != 0;
        ibword_.prepare(hash64(ibm_hash_ ^ ((uint64_t)std::min<uint32_t>(15, ibm_len_) << 56) ^ 0x4d57aa31c9e31b85ULL), iwvalid);
        ibo2_.prepare((uint32_t)c1_ | ((uint32_t)c2_ << 8), pos >= 2);
        ppmd_.prepare(pos);

        o2_.prefetch(bh_[0]);
        o3_.prefetch(bh_[1]);
        o4_.prefetch(bh_[2]);
        o6_.prefetch(bh_[3]);
        o8_.prefetch(bh_[4]);
        o12_.prefetch(bh_[5]);
        word0_.prefetch(bh_[6]);
        sp13_.prefetch(bh_[9]);

        c0_ = 1;
    }

    inline uint16_t predict_bit(int bit_idx) noexcept {
        int nib_ctx;
        if (bit_idx == 0) {
            o2_.set_nibble_context(bh_[0]);
            o3_.set_nibble_context(bh_[1]);
            o4_.set_nibble_context(bh_[2]);
            o6_.set_nibble_context(bh_[3]);
            o8_.set_nibble_context(bh_[4]);
            o12_.set_nibble_context(bh_[5]);
            word0_.set_nibble_context(bh_[6]);
            sp13_.set_nibble_context(bh_[9]);
            nib_ctx = 1;
        } else if (bit_idx == 4) {
            uint64_t hn = (uint64_t)c0_ * 0x9e3779b97f4a7c15ULL;
            o2_.prefetch(bh_[0] ^ hn);
            o3_.prefetch(bh_[1] ^ hn);
            o4_.prefetch(bh_[2] ^ hn);
            o6_.prefetch(bh_[3] ^ hn);
            o8_.prefetch(bh_[4] ^ hn);
            o12_.prefetch(bh_[5] ^ hn);
            word0_.prefetch(bh_[6] ^ hn);
            sp13_.prefetch(bh_[9] ^ hn);

            o2_.set_nibble_context(bh_[0] ^ hn);
            o3_.set_nibble_context(bh_[1] ^ hn);
            o4_.set_nibble_context(bh_[2] ^ hn);
            o6_.set_nibble_context(bh_[3] ^ hn);
            o8_.set_nibble_context(bh_[4] ^ hn);
            o12_.set_nibble_context(bh_[5] ^ hn);
            word0_.set_nibble_context(bh_[6] ^ hn);
            sp13_.set_nibble_context(bh_[9] ^ hn);
            nib_ctx = 1;
        } else {
            nib_ctx = (bit_idx < 4) ? c0_ : (c0_ - ((c0_ >> (bit_idx - 4)) << (bit_idx - 4)) + (1 << (bit_idx - 4)));
        }

        int o0_cx = (bits_ & 2) ? ((is_b2_ << 8) | c0_) : c0_;
        int c1_bank = (bits_ & 4) ? ((after_tok2_ << 8) | c1_ctx_) : (int)c1_ctx_;

        in_[0]  = G_TAB.stretch12[o0_.p12(o0_cx)];
        in_[1]  = G_TAB.stretch12[o1_.p12((c1_bank << 8) | c0_)];
        in_[2]  = G_TAB.stretch12[o2_.predict(nib_ctx)];
        in_[3]  = G_TAB.stretch12[o3_.predict(nib_ctx)];
        in_[4]  = G_TAB.stretch12[o4_.predict(nib_ctx)];
        in_[5]  = G_TAB.stretch12[o6_.predict(nib_ctx)];
        in_[6]  = G_TAB.stretch12[o8_.predict(nib_ctx)];
        in_[7]  = G_TAB.stretch12[word0_.predict(nib_ctx)];
        const bool raw_stream = (dict_ == nullptr);
        in_[8]  = raw_stream ? G_TAB.stretch12[ibword_.p12(bit_idx, c0_)]
                             : G_TAB.stretch12[ibo2_.p12(bit_idx, c0_)];
        in_[9]  = G_TAB.stretch12[match_.predict(bit_idx)];
        in_[10] = raw_stream ? 0 : G_TAB.stretch12[sp13_.predict(nib_ctx)];
        in_[11] = G_TAB.stretch12[ppmd_.bit_p12(bit_idx, c0_)];
        in_[12] = raw_stream ? 0 : G_TAB.stretch12[o12_.predict(nib_ctx)];

        int ml = match_.length();
        int mb = dict_
            ? ((ml == 0) ? 0 : (ml < 4 ? 1 : (ml < 7 ? 2 : (ml < 12 ? 3 : (ml < 20 ? 4 : (ml < 40 ? 5 : (ml < 80 ? 6 : 7)))))))
            : ((ml == 0) ? 0 : (ml < 6 ? 1 : (ml < 10 ? 2 : (ml < 16 ? 3 : (ml < 32 ? 4 : (ml < 64 ? 5 : (ml < 128 ? 6 : 7)))))));

        int d0 = mix0_.predict((c1_bank << 3) | bit_idx, in_);
        int m1_hi = (bits_ & 8) ? ((is_b2_ << 3) | mb) : mb;
        int d1 = mix1_.predict((m1_hi << 8) | c0_, in_);
        int col_b = dict_ ? ((tcol_ < 64) ? tcol_ : 63) : ((col_ < 64) ? col_ : 63);
        int d2 = mix2_.predict((col_b << 4) | c1_class_, in_);

        int d_mix = (d0 * 2 + d1 * 2 + d2) / 5;
        uint16_t p_mix = G_TAB.squash(d_mix);

        uint16_t p_a0 = apm0_.p(d_mix, (c1_bank << 4) | (nib_ctx & 15));
        int d_a0 = G_TAB.stretch16[p_a0];
        int a1_cx = (bits_ & 8) ? ((c0_ << 4) | (is_b2_ << 3) | mb) : ((c0_ << 3) | mb);
        uint16_t p_a1 = apm1_.p((d_mix + d_a0) >> 1, a1_cx);

        uint32_t p_final = ((uint32_t)p_mix + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 3u) / 6u;

        // Exact B2 upper-bound clamping on last prefix block!
        if (b2_max_ < 255) {
            int rem_bits = 7 - bit_idx;
            int prefix_val = (c0_ - (1 << bit_idx)) << (rem_bits + 1);
            int min_if_1 = prefix_val | (1 << rem_bits);
            if (min_if_1 > b2_max_) return 1; // bit MUST be 0!
        }

        return (uint16_t)std::clamp<uint32_t>(p_final, 1, 65535);
    }

    inline void update_bit(int bit, int bit_idx) noexcept {
        o0_.update(bit);
        o1_.update(bit);
        o2_.update(bit);
        o3_.update(bit);
        o4_.update(bit);
        o6_.update(bit);
        o8_.update(bit);
        if (dict_ != nullptr) o12_.update(bit);
        word0_.update(bit);
        if (dict_ != nullptr) sp13_.update(bit);
        match_.update(bit, bit_idx);
        if (dict_ == nullptr) ibword_.update_bit(bit);
        else ibo2_.update_bit(bit);

        mix0_.update(bit, in_);
        mix1_.update(bit, in_);
        mix2_.update(bit, in_);
        apm0_.update(bit);
        apm1_.update(bit);

        c0_ = (c0_ << 1) | bit;
    }

    inline void finish_byte(uint8_t b) noexcept {
        if (dict_ == nullptr) ibword_.finish_byte(b);
        else ibo2_.finish_byte(b);
        ppmd_.update(pos_, b);
        word_hash_byte(b);
    }

    // ---- two-speed coding (inside long confirmed matches) ----
    // fast_state(): -1 not eligible, 0 eligible but flag not coded (track only),
    // 1 code a single is-match flag.  Everything is decided from already-coded
    // bytes, so encoder and decoder agree.
    inline int fast_state() const noexcept { return fast_state_; }
    inline uint8_t fast_expected() const noexcept { return fast_exp_; }
    inline uint16_t fast_p() const noexcept {
        const uint16_t p = fast_p_[fast_cx_];
        return p > 65511 ? (uint16_t)65511 : p;
    }
    inline void fast_update(bool hit) noexcept {
        uint16_t &p = fast_p_[fast_cx_];
        uint8_t &n = fast_n_[fast_cx_];
        const int sh = n < 1 ? 1 : (n < 3 ? 2 : (n < 7 ? 3 : (n < 15 ? 4 : (n < 31 ? 5 : 6))));
        if (n < 255) ++n;
        if (hit) p = (uint16_t)(p + ((65535u - p) >> sh));
        else p = (uint16_t)(p - (p >> sh));
        fast_miss_ = !hit;
    }
    // A coded miss proves the copy broke: drop the match lane for this byte so
    // the mixer does not pay twice for the expected byte.
    inline void fast_kill() noexcept { if (fast_kill_) match_.kill(); }
    inline void finish_fast(uint8_t b) noexcept {
        ppmd_.shift_only(b);
        word_hash_byte(b);
    }

private:
    inline void word_hash_byte(uint8_t b) noexcept {
        const bool isw = (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') ||
                         (b >= '0' && b <= '9') || b == '_' || b >= 128;
        if (isw) {
            if (ibm_len_ == 0) ibm_hash_ = 0xcbf29ce484222325ULL;
            const uint8_t lc = (b >= 'A' && b <= 'Z') ? (uint8_t)(b + 32) : b;
            ibm_hash_ = ibm_hash_ * 257u + lc;
            ibm_len_ = std::min<uint32_t>(255, ibm_len_ + 1);
        } else {
            ibm_len_ = 0;
        }
    }

    inline void fast_eval() noexcept {
        fast_state_ = -1;
        if (!two_speed_) return;
        const int ml = match_.length();
        if (ml < fast_min_) return;
        fast_exp_ = match_.expected();
        const int lb = ml < 16 ? 0 : (ml < 24 ? 1 : (ml < 32 ? 2 : (ml < 48 ? 3 : (ml < 64 ? 4 : (ml < 128 ? 5 : (ml < 512 ? 6 : 7))))));
        fast_cx_ = (lb << 1) | (fast_miss_ ? 1 : 0);
        fast_state_ = fast_p_[fast_cx_] >= fast_thr_ ? 1 : 0;
    }

    inline void feed_orig_byte(uint8_t ch) noexcept {
        bool is_w = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                    (ch >= '0' && ch <= '9') || ch == '_' || ch >= 128;
        if (is_w) {
            uint8_t lc = (ch >= 'A' && ch <= 'Z') ? (ch + 32) : ch;
            w0_ = w0_ * 0x100000001b3ULL ^ lc;
            if (wlen_ < 31) ++wlen_;
        } else {
            if (wlen_ > 0) {
                w2_ = w1_;
                w1_ = w0_;
                w0_ = 0xcbf29ce484222325ULL;
                wlen_ = 0;
            }
            sep_ = ch;
        }
        if (!dict_ || (bits_ & 32)) {
            if (ch == '\n') {
                prev_line2_ = prev_line_;
                prev_line_ = cur_line_;
                cur_line_.fill(0);
                col_ = 0;
            } else {
                if (col_ < 512) cur_line_[col_] = ch;
                if (col_ < 1023) ++col_;
            }
        }
    }

    inline void push_token_event(uint32_t tok_id, uint32_t stem_hash, uint8_t last_b,
                                 bool has_nl, uint8_t dcol) noexcept {
        t3_ = t2_;
        t2_ = t1_;
        t1_ = tok_id;
        s3_ = s2_;
        s2_ = s1_;
        s1_ = stem_hash;
        last_orig_byte_ = last_b;
        uint32_t line_val = (bits_ & 16384) ? stem_hash : tok_id;
        if (has_nl) {
            prev_tline_ = cur_tline_;
            cur_tline_.fill(0);
            tcol_ = 0;
            if (dcol > 0) {
                cur_tline_[0] = line_val;
                tcol_ = 1;
            }
        } else {
            if (tcol_ < 256) cur_tline_[tcol_] = line_val;
            if (tcol_ < 1023) ++tcol_;
        }
    }

    static inline int byte_class(uint8_t c) noexcept {
        if (c == '\n' || c == '\r') return 0;
        if (c == ' ' || c == '\t') return 1;
        if (c >= 'a' && c <= 'z') return 2;
        if (c >= 'A' && c <= 'Z') return 3;
        if (c >= '0' && c <= '9') return 4;
        if (c == '(' || c == '[' || c == '{') return 5;
        if (c == ')' || c == ']' || c == '}') return 6;
        if (c == '.' || c == ',' || c == ':' || c == ';') return 7;
        if (c == '=' || c == '+' || c == '-' || c == '*' || c == '/') return 8;
        if (c == '\'' || c == '"' || c == '`') return 9;
        if (c == '_') return 10;
        if (c < 32) return 11;
        if (c < 128) return 12;
        if (c < 192) return 13;
        if (c < 224) return 14;
        return 15;
    }

    const uint8_t *buf_;
    const DynDict *dict_;
    uint16_t bits_;
    uint32_t pos_ = 0;
    uint8_t c1_ = 0, c2_ = 0, c3_ = 0, c4_ = 0, c5_ = 0, c6_ = 0;
    uint8_t c1_ctx_ = 0;
    int c0_ = 1;
    int c1_class_ = 0;
    int is_b2_ = 0;
    int after_tok2_ = 0;
    int b2_max_ = 255;

    uint64_t w0_ = 0xcbf29ce484222325ULL;
    uint64_t w1_ = 0;
    uint64_t w2_ = 0;
    int wlen_ = 0;
    uint8_t sep_ = 0;
    std::array<uint8_t, 512> prev_line_;
    std::array<uint8_t, 512> prev_line2_;
    std::array<uint8_t, 512> cur_line_;
    int col_ = 0;

    int tok_state_ = 0; // 0=normal, 1=after ESC, 2..7=after 2B prefix (mod = tok_state_-2)
    uint8_t tok_prefix_idx_ = 0;
    uint8_t tok_prefix_byte_ = 0;
    uint8_t last_orig_byte_ = 0;
    uint32_t t1_ = 0, t2_ = 0, t3_ = 0;
    uint32_t s1_ = 0, s2_ = 0, s3_ = 0;
    std::array<uint32_t, 256> prev_tline_;
    std::array<uint32_t, 256> cur_tline_;
    int tcol_ = 0;

    uint64_t bh_[12];
    alignas(16) int16_t in_[NUM_MODELS];

    DirectMap o0_, o1_;
    NibbleHashModel o2_, o3_, o4_, o6_, o8_, o12_;
    NibbleHashModel word0_, word1_;
    NibbleHashModel sp13_;
    MatchModel match_;
    IndirectByteLane ibword_, ibo2_;
    PpmdMini ppmd_;
    uint64_t ibm_hash_ = 0xcbf29ce484222325ULL;
    uint32_t ibm_len_ = 0;
    Mixer mix0_, mix1_, mix2_;
    APM apm0_, apm1_;

    static constexpr int FAST_CTX = 16;
    bool two_speed_ = false;
    bool fast_miss_ = false;
    bool fast_kill_ = true;
    int fast_state_ = -1;
    int fast_cx_ = 0;
    // Flag only after a 48-byte confirmed match, and only while the adaptive
    // hit rate for that length bucket is at least 62259/65536 (sweep 27 Nov:
    // enwik1m/lean1m/mozilla1m/numeric_table bytes flat-or-better).
    int fast_min_ = 48;
    uint16_t fast_thr_ = 62259;
    uint8_t fast_exp_ = 0;
    uint16_t fast_p_[FAST_CTX];
    uint8_t fast_n_[FAST_CTX];
};

// Byte-level coding with the two-speed flag.  A hit costs a few dozen
// instructions instead of 8 full mixed predictions.
static inline void cm_encode_byte(Predictor &pred, RangeEncoder &enc, uint32_t pos, uint8_t b) noexcept {
    pred.begin_byte(pos);
    const int fs = pred.fast_state();
    if (fs >= 0) {
        const bool hit = b == pred.fast_expected();
        if (fs > 0) {
            enc.encode(hit ? 1 : 0, pred.fast_p());
            pred.fast_update(hit);
            if (hit) { pred.finish_fast(b); return; }
            pred.fast_kill();
        } else {
            pred.fast_update(hit);
        }
    }
    pred.prepare_models();
    for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
        const int bit = (b >> (7 - bit_idx)) & 1;
        const uint16_t p = pred.predict_bit(bit_idx);
        enc.encode(bit, p);
        pred.update_bit(bit, bit_idx);
    }
    pred.finish_byte(b);
}

static inline uint8_t cm_decode_byte(Predictor &pred, RangeDecoder &dec, uint32_t pos) noexcept {
    pred.begin_byte(pos);
    const int fs = pred.fast_state();
    if (fs > 0) {
        const bool hit = dec.decode(pred.fast_p()) != 0;
        pred.fast_update(hit);
        if (hit) {
            const uint8_t b = pred.fast_expected();
            pred.finish_fast(b);
            return b;
        }
        pred.fast_kill();
    }
    pred.prepare_models();
    uint8_t b = 0;
    for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
        const uint16_t p = pred.predict_bit(bit_idx);
        const int bit = dec.decode(p);
        pred.update_bit(bit, bit_idx);
        b = (uint8_t)((b << 1) | bit);
    }
    if (fs == 0) pred.fast_update(b == pred.fast_expected());
    pred.finish_byte(b);
    return b;
}

static inline void write_uleb128_u32(std::vector<uint8_t> &out, uint32_t v) {
    while (v >= 128) { out.push_back((uint8_t)((v & 0x7f) | 0x80)); v >>= 7; }
    out.push_back((uint8_t)v);
}
static inline bool read_uleb128_u32(const uint8_t *&p, const uint8_t *end, uint32_t &v) noexcept {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 5; ++i) {
        if (p >= end) return false;
        const uint8_t x = *p++;
        if (i == 4 && x > 15) return false;
        v |= (uint32_t)(x & 0x7f) << shift;
        if (!(x & 0x80)) return true;
        shift += 7;
    }
    return false;
}

struct FastRangeEnc {
    static constexpr uint32_t TOP = 1u << 24;
    uint64_t low = 0;
    uint32_t range = 0xffffffffu;
    uint8_t cache = 0;
    uint64_t cache_size = 1;
    std::vector<uint8_t> out;
    inline void shift_low() {
        if ((uint32_t)low < 0xff000000u || (uint32_t)(low >> 32) != 0) {
            uint8_t temp = cache;
            const uint8_t carry = (uint8_t)(low >> 32);
            do {
                out.push_back((uint8_t)(temp + carry));
                temp = 0xff;
            } while (--cache_size != 0);
            cache = (uint8_t)(low >> 24);
        }
        ++cache_size;
        low = (uint64_t)((uint32_t)low << 8);
    }
    inline void encode(uint32_t cum, uint32_t freq, uint32_t total) {
        range /= total;
        low += (uint64_t)cum * range;
        range *= freq;
        while (range < TOP) {
            range <<= 8;
            shift_low();
        }
    }
    inline void encode_bit_p(uint32_t p0, unsigned bit) {
        if (bit) encode(p0, 4096 - p0, 4096);
        else encode(0, p0, 4096);
    }
    inline void finish() {
        for (int i = 0; i < 5; ++i) shift_low();
    }
};

struct FastRangeDec {
    static constexpr uint32_t TOP = 1u << 24;
    const uint8_t *p;
    size_t len;
    size_t pos = 0;
    size_t overread_count = 0;
    bool failed_state = false;
    uint32_t range = 0xffffffffu;
    uint32_t code = 0;
    FastRangeDec(const uint8_t *p_, size_t len_) : p(p_), len(len_) {
        if (len) ++pos;
        for (int i = 0; i < 4; ++i) code = (code << 8) | read();
    }
    inline bool failed() const noexcept { return failed_state; }
    inline size_t bytes_read() const noexcept { return pos; }
    inline uint8_t read() {
        if (pos < len) return p[pos++];
        ++overread_count;
        if (overread_count > FAST_RANGE_MAX_OVERREAD) failed_state = true;
        return 0;
    }
    inline uint32_t freq(uint32_t total) const { return code / (range / total); }
    inline void remove(uint32_t cum, uint32_t f, uint32_t total) {
        range /= total;
        code -= cum * range;
        range *= f;
        while (range < TOP) {
            range <<= 8;
            code = (code << 8) | read();
        }
    }
    inline unsigned decode_bit_p(uint32_t p0) {
        const uint32_t f = freq(4096);
        const unsigned bit = f >= p0;
        if (bit) remove(p0, 4096 - p0, 4096);
        else remove(0, p0, 4096);
        return bit;
    }
};

static inline void fast_adapt_bit(uint16_t &p, unsigned bit, int shift) noexcept {
    const int target = (1 - (int)bit) << 12;
    p = (uint16_t)std::max(16, std::min(4080, (int)p + ((target - (int)p) >> shift)));
}

static inline void fast_encode_adaptive_bit(FastRangeEnc &e, uint16_t &p, unsigned bit, int shift) {
    e.encode_bit_p(p, bit);
    fast_adapt_bit(p, bit, shift);
}

static inline unsigned fast_decode_adaptive_bit(FastRangeDec &d, uint16_t &p, int shift) {
    const unsigned bit = d.decode_bit_p(p);
    fast_adapt_bit(p, bit, shift);
    return bit;
}

// ---------------------------------------------------------------------------
// Auto-detected little-endian u16 raster residual lane.  The wake test is the
// integer lag-2 even/odd phase-equality contrast required for 16-bit sample
// data.  Width and row phase are estimated only from integer horizontal and
// vertical sample differences.  The coder uses a CALIC-style GAP predictor,
// sign-folded residuals, and two mixed sparse binary context families for the
// low residual byte.  The high byte is almost implied by the low byte for
// small residuals, so it is coded as a tiny exception stream.
// ---------------------------------------------------------------------------
struct U16DetectResult {
    bool ok = false;
    int high_phase = 0;
    int width = 0;
    int phase = 0;
};

static inline int u16_absdiff_at(const std::vector<uint16_t> &s, size_t i, size_t back) noexcept {
    return std::abs((int)s[i] - (int)s[i - back]);
}

static U16DetectResult detect_u16_raster(const uint8_t *in, uint32_t len) noexcept {
    U16DetectResult r;
    if (len < 32768 || (len & 1)) return r;
    const uint32_t nscan = std::min<uint32_t>(len, 65536);
    uint32_t eq2[2] = {0, 0}, eq1[2] = {0, 0}, tot[2] = {0, 0};
    for (uint32_t i = 2; i < nscan; ++i) {
        const unsigned ph = i & 1;
        eq2[ph] += in[i] == in[i - 2];
        eq1[ph] += in[i] == in[i - 1];
        ++tot[ph];
    }
    int hp = -1;
    for (unsigned p0 = 0; p0 < 2; ++p0) {
        const unsigned lp = p0 ^ 1;
        if (!tot[p0] || !tot[lp]) continue;
        const uint64_t q2h = ((uint64_t)eq2[p0] << 12) / tot[p0];
        const uint64_t q2l = ((uint64_t)eq2[lp] << 12) / tot[lp];
        const uint64_t q1h = ((uint64_t)eq1[p0] << 12) / tot[p0];
        if (q2h >= 1434 && (int64_t)q2h - (int64_t)q2l >= 1024 &&
            (int64_t)q2h - (int64_t)q1h >= 819) {
            hp = (int)p0;
            break;
        }
    }
    if (hp < 0) return r;

    // Convert to sample order.  high_phase=1 is normal little-endian low/high
    // byte order starting at byte zero; high_phase=0 is the phase-shifted case.
    const size_t ns = len / 2;
    std::vector<uint16_t> s(ns);
    for (size_t i = 0; i < ns; ++i) {
        const size_t lo_i = 2 * i + (hp ? 0 : 1);
        const size_t hi_i = 2 * i + (hp ? 1 : 0);
        if (hi_i < len) s[i] = (uint16_t)(in[lo_i] | ((uint16_t)in[hi_i] << 8));
    }
    const size_t nuse = std::min<size_t>(ns, 50000);
    if (nuse < 12000) return r;

    constexpr int WMIN = 256, WMAX = 4096;
    constexpr int COARSE_MAX = (WMAX - WMIN) / 16;
    std::vector<uint64_t> acc(COARSE_MAX + 1, 0);
    std::vector<uint32_t> cnt(COARSE_MAX + 1, 0);
    const size_t start = 4096;
    for (int k = 0; k <= COARSE_MAX; ++k) {
        const int w = WMIN + 16 * k;
        if ((size_t)w >= nuse) break;
        uint64_t a = 0;
        for (size_t i = start; i < nuse; ++i) a += (uint32_t)std::min(u16_absdiff_at(s, i, (size_t)w), 255);
        acc[k] = a;
        cnt[k] = (uint32_t)(nuse - start);
    }
    int best = 0;
    for (int k = 1; k <= COARSE_MAX; ++k) if (cnt[k] && (!cnt[best] || acc[k] * cnt[best] < acc[best] * cnt[k])) best = k;
    if (!cnt[best]) return r;
    const int cw = WMIN + 16 * best;
    uint64_t bestscore = UINT64_MAX;
    int bestw = 0;
    const int rl = std::max(WMIN, cw - 16), rr = std::min((int)std::min<size_t>(WMAX, nuse - 2), cw + 16);
    const size_t rstart = std::min<size_t>(8192, nuse / 3);
    for (int w = rl; w <= rr; ++w) {
        uint64_t a = 0;
        for (size_t i = rstart; i < nuse; ++i) a += (uint32_t)std::min(u16_absdiff_at(s, i, (size_t)w), 255);
        if (a < bestscore) { bestscore = a; bestw = w; }
    }
    if (!bestw) return r;

    // Row phase is the modulo position with a large horizontal-difference peak.
    const int w = bestw;
    const size_t rows = std::min<size_t>(64, ns / w);
    if (rows < 8) return r;
    std::vector<uint64_t> sums(w, 0), cnts(w, 0);
    const size_t lim = rows * (size_t)w;
    for (size_t i = 1; i < lim; ++i) {
        sums[i % (size_t)w] += (uint64_t)std::abs((int)s[i] - (int)s[i - 1]);
        ++cnts[i % (size_t)w];
    }
    int mp = 0;
    for (int i = 1; i < w; ++i) if (sums[i] * cnts[mp] > sums[mp] * cnts[i]) mp = i;
    std::vector<uint64_t> means(w);
    for (int i = 0; i < w; ++i) means[i] = cnts[i] ? sums[i] / cnts[i] : 0;
    std::vector<uint64_t> ord = means;
    std::sort(ord.begin(), ord.end());
    const uint64_t med = ord[w / 2];
    if (!med || means[mp] < med * 4) return r;
    r.ok = true;
    r.high_phase = hp;
    r.width = w;
    r.phase = 0;
    return r;
}

static inline int u16_qgrad(int g) noexcept {
    const int a = std::abs(g);
    const int mag = a == 0 ? 0 : a <= 2 ? 1 : a <= 6 ? 2 : a <= 20 ? 3 : 4;
    return g < 0 ? -mag : mag;
}

static inline std::pair<int, bool> u16_fold365(int q1, int q2, int q3) noexcept {
    const int raw = (q1 + 4) + 9 * (q2 + 4) + 81 * (q3 + 4);
    return {std::min(raw, 728 - raw), raw > 364};
}

struct U16GapState {
    int pred = 0;
    int fold_ctx = 0;
    int act_ctx = 0;
    bool flip = false;
};

static inline U16GapState u16_gap_state(const std::vector<uint16_t> &s, size_t i, int width, int phase) noexcept {
    int col = (int)((i + (size_t)width - (size_t)phase) % (size_t)width);
    const int a = (i && col) ? s[i - 1] : 0;
    const int aa = (i >= 2 && col >= 2) ? s[i - 2] : 0;
    const int t = i >= (size_t)width ? s[i - width] : 0;
    const int nw = (i >= (size_t)width && col) ? s[i - width - 1] : 0;
    const int ne = (i >= (size_t)width && col < width - 1) ? s[i - width + 1] : 0;
    const int nn = i >= (size_t)2 * width ? s[i - 2 * width] : 0;
    const int nne = (i >= (size_t)2 * width && col < width - 1) ? s[i - 2 * width + 1] : 0;
    const int dh = std::abs(a - aa) + std::abs(t - nw) + std::abs(t - ne);
    const int dv = std::abs(a - nw) + std::abs(t - nn) + std::abs(ne - nne);
    const int d = dv - dh;
    const int base = ((a + t) >> 1) + ((ne - nw) >> 2);
    int p;
    if (d > 80) p = a;
    else if (d < -80) p = t;
    else if (d > 32) p = (base + a) >> 1;
    else if (d > 8) p = (3 * base + a) >> 2;
    else if (d < -32) p = (base + t) >> 1;
    else if (d < -8) p = (3 * base + t) >> 2;
    else p = base;
    const int q1 = u16_qgrad(ne - t), q2 = u16_qgrad(t - nw), q3 = u16_qgrad(nw - a);
    const auto f = u16_fold365(q1, q2, q3);
    const int qa = std::min(std::abs(q1) + std::abs(q2) + std::abs(q3), 12);
    int ah = a >> 8;
    if (ah < 32) ah = std::max(ah, 0);
    else ah = 32 + std::min((ah - 32) >> 3, 7);
    ah = std::min(ah, 39);
    return {p, f.first, qa * 40 + ah, f.second};
}

static inline int u16_bit_node(int bitpos, int prefix) noexcept {
    return (1 << bitpos) - 1 + prefix;
}

static inline void u16_encode_mixed_bit(FastRangeEnc &e, uint16_t &pa, uint16_t &pb, unsigned bit, int shift) {
    const uint32_t pm = ((uint32_t)pa + pb) >> 1;
    e.encode_bit_p(pm, bit);
    fast_adapt_bit(pa, bit, shift);
    fast_adapt_bit(pb, bit, shift);
}

static inline unsigned u16_decode_mixed_bit(FastRangeDec &d, uint16_t &pa, uint16_t &pb, int shift) {
    const uint32_t pm = ((uint32_t)pa + pb) >> 1;
    const unsigned bit = d.decode_bit_p(pm);
    fast_adapt_bit(pa, bit, shift);
    fast_adapt_bit(pb, bit, shift);
    return bit;
}

static std::vector<uint8_t> compress_u16raster_block(const uint8_t *in, uint32_t len, const U16DetectResult &det) {
    constexpr int SHIFT = 5;
    const size_t ns = len / 2;
    std::vector<uint16_t> s(ns);
    for (size_t i = 0; i < ns; ++i) {
        const size_t lo_i = 2 * i + (det.high_phase ? 0 : 1);
        const size_t hi_i = 2 * i + (det.high_phase ? 1 : 0);
        s[i] = (uint16_t)(in[lo_i] | ((uint16_t)in[hi_i] << 8));
    }

    std::vector<uint16_t> plow((size_t)520 * 255, 2048);
    std::vector<uint16_t> pexc((size_t)520 * 256, 3900);
    FastRangeEnc enc;
    for (size_t i = 0; i < ns; ++i) {
        const U16GapState gs = u16_gap_state(s, i, det.width, det.phase);
        int r = (int)s[i] - gs.pred;
        if (gs.flip) r = -r;
        const uint16_t rr = (uint16_t)r;
        const unsigned lo = rr & 255;
        const unsigned hi = rr >> 8;
        const size_t base_a = (size_t)gs.act_ctx * 255;
        const size_t base_f = (size_t)gs.fold_ctx * 255;
        int prefix = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const unsigned bit = (lo >> (7 - bp)) & 1u;
            const int node = u16_bit_node(bp, prefix);
            u16_encode_mixed_bit(enc, plow[base_a + node], plow[base_f + node], bit, SHIFT);
            prefix = (prefix << 1) | (int)bit;
        }
        const int expected = lo < 128 ? 0 : 255;
        const unsigned exc = (int)hi != expected;
        fast_encode_adaptive_bit(enc, pexc[(size_t)gs.act_ctx * 256 + lo], exc, SHIFT);
        if (exc) enc.encode(hi, 1, 256);
    }
    enc.finish();

    std::vector<uint8_t> out;
    out.reserve(8 + enc.out.size());
    out.push_back(2); // format revision: one shared range-coded stream
    out.push_back((uint8_t)det.high_phase);
    write_uleb128_u32(out, (uint32_t)det.width);
    write_uleb128_u32(out, (uint32_t)det.phase);
    out.insert(out.end(), enc.out.begin(), enc.out.end());
    return out;
}

static bool decompress_u16raster_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (in_len < 5 || in[0] != 2 || in[1] > 1 || (raw_len & 1)) return false;
    constexpr int SHIFT = 5;
    const uint8_t *p = in + 2;
    const uint8_t *end = in + in_len;
    uint32_t width = 0, phase = 0;
    if (!read_uleb128_u32(p, end, width) || !read_uleb128_u32(p, end, phase)) return false;
    if (!width || width > 4096 || phase >= width) return false;
    const int high_phase = in[1];
    const size_t ns = raw_len / 2;
    FastRangeDec dec(p, (size_t)(end - p));
    std::vector<uint16_t> s(ns);
    std::vector<uint16_t> plow((size_t)520 * 255, 2048);
    std::vector<uint16_t> pexc((size_t)520 * 256, 3900);
    for (size_t i = 0; i < ns; ++i) {
        const U16GapState gs = u16_gap_state(s, i, (int)width, (int)phase);
        const size_t base_a = (size_t)gs.act_ctx * 255;
        const size_t base_f = (size_t)gs.fold_ctx * 255;
        unsigned lo = 0;
        int prefix = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const int node = u16_bit_node(bp, prefix);
            const unsigned bit = u16_decode_mixed_bit(dec, plow[base_a + node], plow[base_f + node], SHIFT);
            lo = (lo << 1) | bit;
            prefix = (prefix << 1) | (int)bit;
        }
        const int expected = lo < 128 ? 0 : 255;
        const unsigned exc = fast_decode_adaptive_bit(dec, pexc[(size_t)gs.act_ctx * 256 + lo], SHIFT);
        unsigned hi = (unsigned)expected;
        if (exc) {
            uint32_t sym = dec.freq(256);
            if (sym > 255) sym = 255;
            dec.remove(sym, 1, 256);
            hi = sym;
        }
        int r = (int)((hi << 8) | lo);
        if (gs.flip) r = -r;
        s[i] = (uint16_t)(gs.pred + r);
        const size_t lo_i = 2 * i + (high_phase ? 0 : 1);
        const size_t hi_i = 2 * i + (high_phase ? 1 : 0);
        out[lo_i] = (uint8_t)s[i];
        out[hi_i] = (uint8_t)(s[i] >> 8);
    }
    return !dec.failed() && dec.bytes_read() == (size_t)(end - p);
}


// ---------------------------------------------------------------------------
// Fast arithmetic-coded LZ plus generalized fixed-record transforms ported
// from the LZP fast tier.  These are used only as exactly validated block
// methods; the lean CM remains the default general-purpose lane.
// ---------------------------------------------------------------------------

struct LzToken {
    uint32_t lit;
    uint32_t len;
    uint32_t dist;
};

static inline uint32_t lz_hash4(const uint8_t *p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return (v * 2654435761u) >> 11; // 21 bits
}

static inline uint32_t lz_match_len(const uint8_t *a, const uint8_t *b, const uint8_t *end) noexcept {
    uint32_t n = 0;
    while (b + n + 8 <= end) {
        uint64_t x, y;
        std::memcpy(&x, a + n, 8);
        std::memcpy(&y, b + n, 8);
        const uint64_t z = x ^ y;
        if (z) return n + (uint32_t)(__builtin_ctzll(z) >> 3);
        n += 8;
    }
    while (b + n < end && a[n] == b[n]) ++n;
    return n;
}

static std::vector<LzToken> lz_parse_block(const uint8_t *in, uint32_t len, int chain_limit = 512) {
    constexpr uint32_t MIN_MATCH = 4;
    const int CHAIN_LIMIT = chain_limit;
    constexpr uint32_t WINDOW = 16u << 20;
    std::vector<LzToken> tokens;
    if (len < MIN_MATCH) return tokens;
    tokens.reserve(len / 48 + 16);

    const uint32_t hsize = 1u << 21;
    std::vector<int32_t> head(hsize, -1);
    std::vector<int32_t> prev(len, -1);
    int inserted_upto = -1;
    uint32_t parse_reps[4] = {0, 0, 0, 0};
    unsigned parse_nreps = 0;

    auto insert_pos = [&](uint32_t p) {
        if (p + MIN_MATCH <= len) {
            const uint32_t h = lz_hash4(in + p);
            prev[p] = head[h];
            head[h] = (int32_t)p;
        }
    };
    auto ensure_inserted = [&](uint32_t upto) {
        while (inserted_upto + 1 < (int)len && (uint32_t)(inserted_upto + 1) <= upto) {
            insert_pos((uint32_t)++inserted_upto);
        }
    };
    auto find_match = [&](uint32_t pos, uint32_t &best_dist) -> uint32_t {
        best_dist = 0;
        if (pos + MIN_MATCH > len) return 0;
        if (pos) ensure_inserted(pos - 1);
        int32_t cand = head[lz_hash4(in + pos)];
        uint32_t best = 0;
        int left = CHAIN_LIMIT;
        while (cand >= 0 && left-- > 0) {
            const uint32_t cp = (uint32_t)cand;
            const uint32_t dist = pos - cp;
            if (dist == 0 || dist > WINDOW) break;
            // The one-byte-ahead rejection test is a cheap exact necessary
            // condition for improving the current best length.
            if (best == 0 || (pos + best < len && in[cp + best] == in[pos + best])) {
                const uint32_t l = lz_match_len(in + cp, in + pos, in + len);
                if (l > best) {
                    best = l;
                    best_dist = dist;
                    if (best >= 256) break;
                }
            }
            cand = prev[cp];
        }
        return best >= MIN_MATCH ? best : 0;
    };

    uint32_t pos = 0;
    uint32_t lit_start = 0;
    while (pos < len) {
        uint32_t dist = 0;
        uint32_t ml = find_match(pos, dist);
        // A repeat-distance match is much cheaper to encode than a new full
        // distance, so prefer it even when it is one byte shorter than the
        // hash-chain match.  This mirrors the profitable part of zstd repcode
        // parsing without making the format executable-specific.
        if (pos >= MIN_MATCH) {
            for (unsigned ri = 0; ri < parse_nreps; ++ri) {
                const uint32_t rd = parse_reps[ri];
                if (!rd || rd > pos) continue;
                const uint32_t rl = lz_match_len(in + pos - rd, in + pos, in + len);
                if (rl >= MIN_MATCH && (int)rl + 1 >= (int)ml) {
                    ml = rl;
                    dist = rd;
                }
            }
        }
        if (ml >= MIN_MATCH) {
            // Two-step lazy evaluation with zero length penalty.  In compressed
            // container data this avoids a substantial number of poor aligned
            // four-byte choices while retaining nearly all coverage.
            int bestk = 0;
            uint32_t bestm = ml;
            uint32_t bestd = dist;
            uint32_t bestscore = ml;
            for (int kk = 1; kk <= 2 && pos + (uint32_t)kk < len; ++kk) {
                uint32_t nd = 0;
                const uint32_t nml = find_match(pos + (uint32_t)kk, nd);
                if (nml >= MIN_MATCH && nml > bestscore) {
                    bestscore = nml;
                    bestk = kk;
                    bestm = nml;
                    bestd = nd;
                }
            }
            if (bestk) {
                for (int kk = 0; kk < bestk; ++kk) ensure_inserted(pos + (uint32_t)kk);
                pos += (uint32_t)bestk;
                ml = bestm;
                dist = bestd;
            }
            tokens.push_back(LzToken{pos - lit_start, ml, dist});
            bool was_rep = false;
            for (int ri = 0; ri < (int)parse_nreps; ++ri) {
                if (parse_reps[ri] == dist) {
                    const int hit = ri;
                    while (ri > 0) {
                        parse_reps[ri] = parse_reps[ri - 1];
                        --ri;
                    }
                    (void)hit;
                    parse_reps[0] = dist;
                    was_rep = true;
                    break;
                }
            }
            if (!was_rep) {
                if (parse_nreps < 4) ++parse_nreps;
                for (int ri = (int)parse_nreps - 1; ri > 0; --ri) parse_reps[ri] = parse_reps[ri - 1];
                parse_reps[0] = dist;
            }
            const uint32_t end = pos + ml;
            if (end) ensure_inserted(end - 1);
            pos = end;
            lit_start = pos;
        } else {
            ensure_inserted(pos);
            ++pos;
        }
    }
    return tokens;
}

// Classic bit-plus-carry arithmetic coder used only for the small LZ sequence
// stream.  (Raw literals are memcpy'ed, so this does not bottleneck the lane.)
struct LzBitWriter {
    std::vector<uint8_t> out;
    uint8_t cur = 0;
    unsigned nbits = 0;
    inline void bit(unsigned b) {
        cur = (uint8_t)((cur << 1) | b);
        if (++nbits == 8) {
            out.push_back(cur);
            cur = 0;
            nbits = 0;
        }
    }
    inline void finish() {
        if (nbits) {
            cur = (uint8_t)(cur << (8 - nbits));
            out.push_back(cur);
            cur = 0;
            nbits = 0;
        }
    }
};

struct LzBitReader {
    const uint8_t *p;
    size_t len;
    size_t pos = 0;
    unsigned left = 0;
    uint8_t cur = 0;
    inline unsigned bit() {
        if (!left) {
            cur = pos < len ? p[pos++] : 0;
            left = 8;
        }
        const unsigned b = cur >> 7;
        cur <<= 1;
        --left;
        return b;
    }
};

struct LzArithEnc {
    uint64_t low = 0;
    uint64_t high = 0xffffffffULL;
    uint64_t pending = 0;
    LzBitWriter w;
    inline void bit_out(unsigned b) {
        w.bit(b);
        while (pending) {
            w.bit(!b);
            --pending;
        }
    }
    inline void encode(uint32_t cum, uint32_t freq, uint32_t total) {
        static constexpr uint64_t HALF = 0x80000000ULL;
        static constexpr uint64_t Q1 = 0x40000000ULL;
        static constexpr uint64_t Q3 = 0xC0000000ULL;
        static constexpr uint64_t MASK = 0xffffffffULL;
        const uint64_t range = high - low + 1;
        high = low + (range * (cum + freq)) / total - 1;
        low = low + (range * cum) / total;
        for (;;) {
            if (high < HALF) {
                bit_out(0);
            } else if (low >= HALF) {
                bit_out(1);
                low -= HALF;
                high -= HALF;
            } else if (low >= Q1 && high < Q3) {
                ++pending;
                low -= Q1;
                high -= Q1;
            } else {
                break;
            }
            low = (low << 1) & MASK;
            high = ((high << 1) | 1) & MASK;
        }
    }
    inline void finish() {
        ++pending;
        bit_out(low < 0x40000000ULL ? 0 : 1);
        w.finish();
    }
};

struct LzArithDec {
    uint64_t low = 0;
    uint64_t high = 0xffffffffULL;
    uint64_t value = 0;
    LzBitReader r;
    explicit LzArithDec(const uint8_t *p, size_t len) {
        r.p = p;
        r.len = len;
        for (int i = 0; i < 32; ++i) value = (value << 1) | r.bit();
    }
    inline uint32_t freq(uint32_t total) const {
        const uint64_t range = high - low + 1;
        return (uint32_t)((((value - low) + 1) * total - 1) / range);
    }
    inline void remove(uint32_t cum, uint32_t f, uint32_t total) {
        static constexpr uint64_t HALF = 0x80000000ULL;
        static constexpr uint64_t Q1 = 0x40000000ULL;
        static constexpr uint64_t Q3 = 0xC0000000ULL;
        static constexpr uint64_t MASK = 0xffffffffULL;
        const uint64_t range = high - low + 1;
        high = low + (range * (cum + f)) / total - 1;
        low = low + (range * cum) / total;
        for (;;) {
            if (high < HALF) {
            } else if (low >= HALF) {
                low -= HALF;
                high -= HALF;
                value -= HALF;
            } else if (low >= Q1 && high < Q3) {
                low -= Q1;
                high -= Q1;
                value -= Q1;
            } else {
                break;
            }
            low = (low << 1) & MASK;
            high = ((high << 1) | 1) & MASK;
            value = ((value << 1) | r.bit()) & MASK;
        }
    }
};

struct LzBitModel {
    static constexpr int SHIFT = 4;
    static constexpr size_t TABLE_BITS = 18;
    static constexpr size_t TABLE_SIZE = size_t(1) << TABLE_BITS;
    static constexpr size_t TABLE_MASK = TABLE_SIZE - 1;
    // The sequence coder performs hundreds of thousands of context lookups per
    // block.  A direct open-addressed table avoids the large allocation and
    // pointer-chasing cost of unordered_map while preserving exact per-key
    // probabilities (and therefore the exact bitstream).
    std::vector<uint64_t> keys;
    std::vector<uint16_t> probs;
    LzBitModel() : keys(TABLE_SIZE, 0), probs(TABLE_SIZE, 0) {}
    static inline uint64_t key4(unsigned domain, unsigned a, unsigned b, uint64_t c) noexcept {
        // Collisions are benign to correctness because encoder and decoder use
        // the same deterministic context state; they merely blend statistics.
        uint64_t x = (uint64_t)domain * 0x9e3779b97f4a7c15ULL;
        x ^= (uint64_t)(a + 0x10001u) * 0xc2b2ae3d27d4eb4fULL;
        x ^= (uint64_t)(b + 0x20003u) * 0x165667b19e3779f9ULL;
        x ^= c * 0xd6e8feb86659fd93ULL;
        return x;
    }
    inline uint16_t &ref(uint64_t key) noexcept {
        const uint64_t stored = key + 1;
        size_t h = (size_t)((key * 0x9e3779b97f4a7c15ULL) >> (64 - TABLE_BITS));
        for (;;) {
            const uint64_t cur = keys[h];
            if (cur == stored) return probs[h];
            if (!cur) {
                keys[h] = stored;
                probs[h] = 0;
                return probs[h];
            }
            h = (h + 1) & TABLE_MASK;
        }
    }
    inline void encode_bit(LzArithEnc &e, uint64_t key, unsigned bit, int shift = SHIFT) {
        uint16_t &pr = ref(key);
        if (!pr) pr = 2048;
        uint32_t p0 = pr;
        if (bit) e.encode(p0, 4096 - p0, 4096);
        else e.encode(0, p0, 4096);
        if (bit) pr = (uint16_t)(pr - (pr >> shift));
        else pr = (uint16_t)(pr + ((4096 - pr) >> shift));
        if (pr < 16) pr = 16;
        if (pr > 4080) pr = 4080;
    }
    inline unsigned decode_bit(LzArithDec &d, uint64_t key, int shift = SHIFT) {
        uint16_t &pr = ref(key);
        if (!pr) pr = 2048;
        const uint32_t p0 = pr;
        const unsigned bit = d.freq(4096) >= p0;
        if (bit) d.remove(p0, 4096 - p0, 4096);
        else d.remove(0, p0, 4096);
        if (bit) pr = (uint16_t)(pr - (pr >> shift));
        else pr = (uint16_t)(pr + ((4096 - pr) >> shift));
        if (pr < 16) pr = 16;
        if (pr > 4080) pr = 4080;
        return bit;
    }
};

static inline unsigned lz_bit_width32(uint32_t v) noexcept {
    return v ? 32u - (unsigned)__builtin_clz(v) : 0u;
}

static inline unsigned lz_qclass(unsigned c) noexcept {
    if (c <= 3) return c;
    return 4u + (c >= 5) + (c >= 7) + (c >= 10) + (c >= 14);
}

enum LzCtxDomain : unsigned {
    LZD_LIT_CLASS = 1, LZD_LIT_LOW = 2,
    LZD_MLEN_CLASS = 3, LZD_MLEN_LOW = 4,
    LZD_DIST_CLASS = 5, LZD_DIST_LOW = 6,
    LZD_REPFLAG = 7, LZD_REPIDX = 8
};

static inline void lz_encode_fixed(LzArithEnc &e, LzBitModel &m, uint32_t v,
                                   unsigned nbits, unsigned domain, unsigned xctx) {
    uint32_t prefix = 1;
    for (int k = (int)nbits - 1; k >= 0; --k) {
        const unsigned bit = (v >> k) & 1u;
        m.encode_bit(e, LzBitModel::key4(domain, xctx, 0, prefix), bit);
        prefix = (prefix << 1) | bit;
    }
}

static inline uint32_t lz_decode_fixed(LzArithDec &d, LzBitModel &m,
                                       unsigned nbits, unsigned domain, unsigned xctx) {
    uint32_t prefix = 1;
    uint32_t v = 0;
    for (unsigned k = 0; k < nbits; ++k) {
        const unsigned bit = m.decode_bit(d, LzBitModel::key4(domain, xctx, 0, prefix));
        v = (v << 1) | bit;
        prefix = (prefix << 1) | bit;
    }
    return v;
}

static inline void lz_encode_logvalue(LzArithEnc &e, LzBitModel &m, uint32_t v,
                                      unsigned class_domain, unsigned low_domain, unsigned xctx) {
    const unsigned cls = lz_bit_width32(v);
    lz_encode_fixed(e, m, cls, 6, class_domain, xctx);
    if (!cls) return;
    const unsigned nlow = cls - 1;
    const uint32_t lowv = v - (1u << nlow);
    uint32_t prefix = 1;
    for (int j = (int)nlow - 1; j >= 0; --j) {
        const unsigned bit = (lowv >> j) & 1u;
        m.encode_bit(e, LzBitModel::key4(low_domain, cls, (unsigned)j, ((uint64_t)xctx << 32) | prefix), bit, 3);
        prefix = (prefix << 1) | bit;
    }
}

static inline uint32_t lz_decode_logvalue(LzArithDec &d, LzBitModel &m,
                                          unsigned class_domain, unsigned low_domain, unsigned xctx) {
    const unsigned cls = lz_decode_fixed(d, m, 6, class_domain, xctx);
    if (!cls) return 0;
    if (cls > 32) return 0xffffffffu;
    const unsigned nlow = cls - 1;
    uint32_t lowv = 0;
    uint32_t prefix = 1;
    for (int j = (int)nlow - 1; j >= 0; --j) {
        const unsigned bit = m.decode_bit(d, LzBitModel::key4(low_domain, cls, (unsigned)j, ((uint64_t)xctx << 32) | prefix), 3);
        lowv = (lowv << 1) | bit;
        prefix = (prefix << 1) | bit;
    }
    return (1u << nlow) + lowv;
}

static inline void lz_update_reps(uint32_t (&reps)[4], unsigned &nreps, uint32_t dist, bool was_rep) {
    if (was_rep) {
        for (unsigned i = 0; i < nreps; ++i) {
            if (reps[i] == dist) {
                while (i) {
                    reps[i] = reps[i - 1];
                    --i;
                }
                reps[0] = dist;
                return;
            }
        }
    }
    if (nreps < 4) ++nreps;
    for (unsigned i = nreps - 1; i; --i) reps[i] = reps[i - 1];
    reps[0] = dist;
}

static void lz_encode_tokens(const std::vector<LzToken> &tokens, std::vector<uint8_t> &out) {
    LzArithEnc enc;
    LzBitModel model;
    uint32_t reps[4] = {0, 0, 0, 0};
    unsigned nreps = 0;
    for (const LzToken &t : tokens) {
        unsigned rep_index = 4;
        for (unsigned i = 0; i < nreps; ++i) {
            if (reps[i] == t.dist) {
                rep_index = i;
                break;
            }
        }
        const bool is_rep = rep_index < 4;
        model.encode_bit(enc, LzBitModel::key4(LZD_REPFLAG, 0, 0, 1), is_rep);
        const uint32_t dv = t.dist - 1;
        const unsigned dcls = lz_bit_width32(dv);
        if (is_rep) {
            lz_encode_fixed(enc, model, rep_index, 2, LZD_REPIDX, 0);
        } else {
            lz_encode_logvalue(enc, model, dv, LZD_DIST_CLASS, LZD_DIST_LOW, 0);
        }

        // Literal-run statistics differ sharply between fresh long-range matches,
        // short repeated structural distances, and repcode matches.  Distance is
        // therefore coded first so both sides can use it as litlen context.
        const unsigned lctx = lz_qclass(dcls) | (is_rep ? 16u : 0u);
        lz_encode_logvalue(enc, model, t.lit, LZD_LIT_CLASS, LZD_LIT_LOW, lctx);
        const unsigned mctx = lz_qclass(dcls) | (is_rep ? 16u : 0u) | (t.lit == 0 ? 32u : 0u);
        lz_encode_logvalue(enc, model, t.len - 4, LZD_MLEN_CLASS, LZD_MLEN_LOW, mctx);
        lz_update_reps(reps, nreps, t.dist, is_rep);
    }
    enc.finish();
    out = std::move(enc.w.out);
}

static bool lz_decode_tokens(const uint8_t *data, size_t len, uint32_t nmatch, std::vector<LzToken> &tokens) {
    tokens.clear();
    if ((uint64_t)nmatch > (uint64_t)len * 8u + 1u) return false;
    tokens.reserve(nmatch);
    LzArithDec dec(data, len);
    LzBitModel model;
    uint32_t reps[4] = {0, 0, 0, 0};
    unsigned nreps = 0;
    for (uint32_t ti = 0; ti < nmatch; ++ti) {
        LzToken t{};
        const bool is_rep = model.decode_bit(dec, LzBitModel::key4(LZD_REPFLAG, 0, 0, 1)) != 0;
        if (is_rep) {
            const uint32_t ri = lz_decode_fixed(dec, model, 2, LZD_REPIDX, 0);
            if (ri >= nreps) return false;
            t.dist = reps[ri];
        } else {
            const uint32_t dv = lz_decode_logvalue(dec, model, LZD_DIST_CLASS, LZD_DIST_LOW, 0);
            if (dv == 0xffffffffu) return false;
            t.dist = dv + 1;
        }
        const uint32_t dv = t.dist - 1;
        const unsigned dcls = lz_bit_width32(dv);
        const unsigned lctx = lz_qclass(dcls) | (is_rep ? 16u : 0u);
        t.lit = lz_decode_logvalue(dec, model, LZD_LIT_CLASS, LZD_LIT_LOW, lctx);
        if (t.lit == 0xffffffffu) return false;
        const unsigned mctx = lz_qclass(dcls) | (is_rep ? 16u : 0u) | (t.lit == 0 ? 32u : 0u);
        const uint32_t mv = lz_decode_logvalue(dec, model, LZD_MLEN_CLASS, LZD_MLEN_LOW, mctx);
        if (mv == 0xffffffffu || mv > (64u << 20)) return false;
        t.len = mv + 4;
        lz_update_reps(reps, nreps, t.dist, is_rep);
        tokens.push_back(t);
    }
    return true;
}

static inline void lz_append_u32(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back((uint8_t)v);
    out.push_back((uint8_t)(v >> 8));
    out.push_back((uint8_t)(v >> 16));
    out.push_back((uint8_t)(v >> 24));
}

static inline uint32_t lz_read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static std::vector<uint8_t> compress_lz_block_chain(const uint8_t *in, uint32_t len, int chain_limit) {
    std::vector<LzToken> tokens = lz_parse_block(in, len, chain_limit);
    std::vector<uint8_t> token_bits;
    lz_encode_tokens(tokens, token_bits);

    std::vector<uint8_t> literals;
    literals.reserve(len / 2 + 16);
    uint32_t pos = 0;
    for (const LzToken &t : tokens) {
        if (t.lit > len - pos || t.len > len - pos - t.lit || t.dist == 0 || t.dist > pos + t.lit) {
            return std::vector<uint8_t>(in, in + len); // impossible for the internal parser; safe fallback
        }
        literals.insert(literals.end(), in + pos, in + pos + t.lit);
        pos += t.lit + t.len;
    }
    literals.insert(literals.end(), in + pos, in + len);

    std::vector<uint8_t> out;
    out.reserve(13 + token_bits.size() + literals.size());
    out.push_back(0); // flags: literals raw
    lz_append_u32(out, (uint32_t)tokens.size());
    lz_append_u32(out, (uint32_t)token_bits.size());
    lz_append_u32(out, (uint32_t)literals.size());
    out.insert(out.end(), token_bits.begin(), token_bits.end());
    out.insert(out.end(), literals.begin(), literals.end());
    return out;
}

static std::vector<uint8_t> compress_lz_block(const uint8_t *in, uint32_t len) {
    return compress_lz_block_chain(in, len, 512);
}

static bool decompress_lz_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (in_len < 13) return false;
    if (in[0] != 0) return false;
    const uint32_t nmatch = lz_read_u32(in + 1);
    const uint32_t token_len = lz_read_u32(in + 5);
    const uint32_t literal_len = lz_read_u32(in + 9);
    if ((uint64_t)token_len + literal_len + 13 != in_len) return false;
    std::vector<LzToken> tokens;
    if (!lz_decode_tokens(in + 13, token_len, nmatch, tokens)) return false;
    const uint8_t *lits = in + 13 + token_len;
    uint32_t op = 0;
    uint32_t lp = 0;
    for (const LzToken &t : tokens) {
        if (t.lit > raw_len - op || t.lit > literal_len - lp) return false;
        std::memcpy(out + op, lits + lp, t.lit);
        op += t.lit;
        lp += t.lit;
        if (t.len > raw_len - op || t.dist == 0 || t.dist > op) return false;
        const uint32_t msrc = op - t.dist;
        for (uint32_t k = 0; k < t.len; ++k) out[op + k] = out[msrc + k];
        op += t.len;
    }
    if (lp > literal_len || literal_len - lp > raw_len - op) return false;
    const uint32_t tail = literal_len - lp;
    std::memcpy(out + op, lits + lp, tail);
    op += tail;
    lp = literal_len;
    return op == raw_len && lp == literal_len;
}



struct ColumnarDetect {
    unsigned stride = 0;
    unsigned base = 0;
    std::vector<uint8_t> modes;
};

static inline double columnar_entropy0(const uint8_t *d, size_t n) {
    uint32_t hist[256] = {};
    for (size_t i = 0; i < n; ++i) ++hist[d[i]];
    double bits = 0.0;
    for (unsigned i = 0; i < 256; ++i) {
        if (!hist[i]) continue;
        bits += (double)hist[i] * std::log2((double)n / (double)hist[i]);
    }
    return bits / (double)n;
}

static inline double columnar_entropy1(const uint8_t *d, size_t n) {
    uint32_t ctx[256][256]{};
    uint32_t tot[256]{};
    for (size_t i = 1; i < n; ++i) {
        ++ctx[d[i - 1]][d[i]];
        ++tot[d[i - 1]];
    }
    double bits = 0.0;
    for (unsigned a = 0; a < 256; ++a) {
        if (!tot[a]) continue;
        for (unsigned b = 0; b < 256; ++b) {
            const uint32_t c = ctx[a][b];
            if (c) bits += (double)c * std::log2((double)tot[a] / (double)c);
        }
    }
    return bits / (double)n;
}

static inline uint8_t columnar_filter_byte(uint8_t v, unsigned mode, uint8_t p0, uint8_t p1) noexcept {
    if (mode == 1) return (uint8_t)(v - p0);
    if (mode == 2) return (uint8_t)(v ^ p0);
    if (mode == 3) return (uint8_t)(v - 2u * p0 + p1);
    return v;
}

static inline uint8_t columnar_unfilter_byte(uint8_t x, unsigned mode, uint8_t p0, uint8_t p1) noexcept {
    if (mode == 1) return (uint8_t)(x + p0);
    if (mode == 2) return (uint8_t)(x ^ p0);
    if (mode == 3) return (uint8_t)(x + 2u * p0 - p1);
    return x;
}

static void columnar_transform(const uint8_t *in, size_t n, unsigned stride, unsigned base,
                               const std::vector<uint8_t> &modes, uint8_t *out) {
    const size_t avail = n > base ? n - base : 0;
    const size_t q = stride ? avail / stride : 0;
    uint8_t *dst = out;
    for (unsigned lane = 0; lane < stride; ++lane) {
        uint8_t p0 = 0, p1 = 0;
        const unsigned mode = lane < modes.size() ? modes[lane] : 0;
        for (size_t r = 0; r < q; ++r) {
            const uint8_t v = in[base + r * stride + lane];
            *dst++ = columnar_filter_byte(v, mode, p0, p1);
            p1 = p0;
            p0 = v;
        }
    }
    if (base) {
        std::memcpy(dst, in, base);
        dst += base;
    }
    const size_t tail = base + q * stride;
    if (tail < n) std::memcpy(dst, in + tail, n - tail);
}

static bool columnar_inverse(const uint8_t *in, size_t n, unsigned stride, unsigned base,
                             const std::vector<uint8_t> &modes, uint8_t *out) {
    if (!stride || base >= stride || base > n) return false;
    const size_t q = (n - base) / stride;
    const size_t matrix = q * stride;
    const size_t tail_len = n - base - matrix;
    if ((uint64_t)matrix + base + tail_len != n) return false;
    const uint8_t *src = in;
    for (unsigned lane = 0; lane < stride; ++lane) {
        uint8_t p0 = 0, p1 = 0;
        const unsigned mode = lane < modes.size() ? modes[lane] : 0;
        for (size_t r = 0; r < q; ++r) {
            const uint8_t v = columnar_unfilter_byte(*src++, mode, p0, p1);
            out[base + r * stride + lane] = v;
            p1 = p0;
            p0 = v;
        }
    }
    if (base) {
        std::memcpy(out, src, base);
        src += base;
    }
    if (tail_len) std::memcpy(out + base + matrix, src, tail_len);
    return true;
}

static unsigned columnar_choose_mode(const uint8_t *in, size_t n, unsigned stride, unsigned base, unsigned lane) {
    const size_t q = (n - base) / stride;
    if (q < 16) return 0;
    std::vector<uint8_t> x(q);
    double best = 1e100;
    unsigned best_mode = 0;
    for (unsigned mode = 0; mode < 4; ++mode) {
        uint8_t p0 = 0, p1 = 0;
        for (size_t r = 0; r < q; ++r) {
            const uint8_t v = in[base + r * stride + lane];
            x[r] = columnar_filter_byte(v, mode, p0, p1);
            p1 = p0;
            p0 = v;
        }
        double e = 0.55 * columnar_entropy0(x.data(), q) + 0.45 * columnar_entropy1(x.data(), q);
        if (mode == 3) e += 0.04;
        if (e < best) {
            best = e;
            best_mode = mode;
        }
    }
    return best_mode;
}

static ColumnarDetect detect_columnar_records(const uint8_t *in, size_t len) {
    ColumnarDetect result;
    const size_t n = std::min<size_t>(len, 65536);
    if (n < 8192) return result;
    struct Cand { unsigned st, hits; };
    Cand top[4] = {{0,0},{0,0},{0,0},{0,0}};
    for (unsigned st = 4; st <= 128; ++st) {
        if (st * 8 >= n) continue;
        unsigned hits = 0;
        for (size_t i = st; i < n; ++i) hits += (in[i] == in[i - st]);
        const unsigned scaled = (unsigned)((uint64_t)hits * 1000000u / (n - st));
        if (scaled < 150000) continue;
        for (unsigned k = 0; k < 4; ++k) {
            if (scaled > top[k].hits) {
                for (unsigned j = 3; j > k; --j) top[j] = top[j - 1];
                top[k] = {st, scaled};
                break;
            }
        }
    }
    if (!top[0].st) return result;
    const double base_entropy = columnar_entropy1(in, n);
    if (!(base_entropy > 0.0)) return result;
    double best_ratio = 1.0;
    ColumnarDetect best;
    std::vector<uint8_t> sample_xfm(n);
    for (const Cand &cand : top) {
        if (!cand.st) continue;
        ColumnarDetect d;
        d.stride = cand.st;
        d.base = 0;
        d.modes.resize(cand.st);
        for (unsigned lane = 0; lane < cand.st; ++lane)
            d.modes[lane] = columnar_choose_mode(in, n, cand.st, 0, lane);
        columnar_transform(in, n, cand.st, 0, d.modes, sample_xfm.data());
        const double ratio = columnar_entropy1(sample_xfm.data(), n) / base_entropy;
        if (ratio < best_ratio) {
            best_ratio = ratio;
            best = std::move(d);
        }
    }
    if (best.stride && best_ratio < 0.58) return best;
    return result;
}

static std::vector<uint8_t> compress_block(const uint8_t *in, uint32_t len, int level,
                                           const DynDict *dict, uint16_t cm_bits,
                                           int lr_shift, int apm_rate);
static bool decompress_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level,
                             const DynDict *dict, uint16_t cm_bits,
                             int lr_shift, int apm_rate);

static std::vector<uint8_t> compress_columnar_block(const uint8_t *in, uint32_t len, const ColumnarDetect &det, int level) {
    if (!det.stride || det.stride > 128 || det.modes.size() != det.stride) return {};
    std::vector<uint8_t> xfm(len);
    columnar_transform(in, len, det.stride, det.base, det.modes, xfm.data());
    std::vector<uint8_t> best = compress_lz_block(xfm.data(), len);
    uint8_t codec = 0;
    std::vector<uint8_t> cm = compress_block(xfm.data(), len, level, nullptr, 0, 7, 7);
    if (!cm.empty() && (best.empty() || cm.size() < best.size())) {
        best = std::move(cm);
        codec = 1;
    }
    if (best.empty()) return {};
    std::vector<uint8_t> out;
    const size_t mode_bytes = (det.stride * 2 + 7) / 8;
    out.reserve(best.size() + mode_bytes + 8);
    write_uleb128_u32(out, det.stride);
    write_uleb128_u32(out, det.base);
    out.push_back(codec);
    for (size_t i = 0; i < mode_bytes; ++i) {
        uint8_t v = 0;
        for (unsigned bit = 0; bit < 4; ++bit) {
            const unsigned lane = (unsigned)(i * 4 + bit);
            if (lane < det.stride) v |= (uint8_t)((det.modes[lane] & 3u) << (bit * 2));
        }
        out.push_back(v);
    }
    out.insert(out.end(), best.begin(), best.end());
    return out;
}

static bool decompress_columnar_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level) {
    const uint8_t *p = in;
    const uint8_t *end = in + in_len;
    uint32_t stride = 0, base = 0;
    if (!read_uleb128_u32(p, end, stride) || !read_uleb128_u32(p, end, base) ||
        stride < 4 || stride > 128 || base >= stride || p >= end) return false;
    const uint8_t codec = *p++;
    if (codec > 1) return false;
    const size_t mode_bytes = (stride * 2 + 7) / 8;
    if ((size_t)(end - p) < mode_bytes) return false;
    std::vector<uint8_t> modes(stride);
    for (size_t i = 0; i < mode_bytes; ++i) {
        const uint8_t v = *p++;
        for (unsigned bit = 0; bit < 4; ++bit) {
            const unsigned lane = (unsigned)(i * 4 + bit);
            if (lane < stride) modes[lane] = (uint8_t)((v >> (bit * 2)) & 3u);
        }
    }
    std::vector<uint8_t> xfm(raw_len);
    bool ok = false;
    if (codec == 0) ok = decompress_lz_block(p, (size_t)(end - p), xfm.data(), raw_len);
    else ok = decompress_block(p, (size_t)(end - p), xfm.data(), raw_len, level, nullptr, 0, 7, 7);
    if (!ok) return false;
    return columnar_inverse(xfm.data(), raw_len, stride, base, modes, out);
}


// ---------------------------------------------------------------------------
// Container-aware hybrid lane.  ZIP/JAR members are already-deflated byte
// slices punctuated by highly repetitive local/central headers.  That is the
// exact regime where raw-literal LZ wins; the lower-entropy bytes before and
// after the container are usually much better in the PPMd lane.  The wire
// format is fixed PPM | LZ | PPM and stores only the two ZIP boundaries and
// the first two compressed lengths as ULEB128, so overhead is typically 13 B.
// The method remains fully general: parsing only selects a representation;
// every segment is independently reversible and bounds-checked.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Block-level encode / decode
// ---------------------------------------------------------------------------
static std::vector<uint8_t> compress_block(const uint8_t *in, uint32_t len, int level,
                                           const DynDict *dict = nullptr, uint16_t cm_bits = 0,
                                           int lr_shift = 7, int apm_rate = 7) {
    std::vector<uint8_t> out;
    out.reserve(len / 4 + 64);
    Predictor pred(in, level, dict, cm_bits, lr_shift, apm_rate);
    RangeEncoder enc(out);
    for (uint32_t pos = 0; pos < len; ++pos) {
        cm_encode_byte(pred, enc, pos, in[pos]);
    }
    enc.finish();
    return out;
}


// ---------------------------------------------------------------------------
// Generalized scientific fixed-record lane.  The reversible transform is the
// shared self-describing pipr_qrecord implementation; the payload is coded by
// a compact adaptive byte-context range coder tuned for sparse zigzag planes.
// ---------------------------------------------------------------------------
static inline unsigned qrecord_byte_class(unsigned b) noexcept {
    if (b < 2) return b;
    if (b < 8) return 2 + (b >> 2);
    if (b < 32) return 4 + (b >> 3);
    if (b < 128) return 8 + (b >> 4);
    return 16 + (b >> 5);
}

static inline int qrecord_bit_node(int bitpos, int prefix) noexcept {
    return (1 << bitpos) - 1 + prefix;
}

static inline void qrecord_mix_encode(FastRangeEnc &enc, uint16_t &full, uint16_t &cls,
                                      unsigned bit) {
    const uint32_t pm = ((uint32_t)full * 2 + (uint32_t)cls * 3) / 5;
    enc.encode_bit_p(pm, bit);
    fast_adapt_bit(full, bit, 4);
    fast_adapt_bit(cls, bit, 4);
}

static inline unsigned qrecord_mix_decode(FastRangeDec &dec, uint16_t &full, uint16_t &cls) {
    const uint32_t pm = ((uint32_t)full * 2 + (uint32_t)cls * 3) / 5;
    const unsigned bit = dec.decode_bit_p(pm);
    fast_adapt_bit(full, bit, 4);
    fast_adapt_bit(cls, bit, 4);
    return bit;
}

static std::vector<uint8_t> compress_qrecord_fastcm(const uint8_t *in, uint32_t len) {
    FastRangeEnc enc;
    std::vector<uint16_t> full_ctx(256 * 255, 2048);
    std::vector<uint16_t> class_ctx(64 * 255, 2048);
    unsigned prev = 0;
    for (uint32_t i = 0; i < len; ++i) {
        const uint8_t b = in[i];
        const unsigned pc = qrecord_byte_class(prev);
        int prefix = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const unsigned bit = (b >> (7 - bp)) & 1u;
            const int node = qrecord_bit_node(bp, prefix);
            qrecord_mix_encode(enc, full_ctx[prev * 255 + node], class_ctx[pc * 255 + node], bit);
            prefix = (prefix << 1) | (int)bit;
        }
        prev = b;
    }
    enc.finish();
    return std::move(enc.out);
}

static bool decompress_qrecord_fastcm(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    FastRangeDec dec(in, in_len);
    std::vector<uint16_t> full_ctx(256 * 255, 2048);
    std::vector<uint16_t> class_ctx(64 * 255, 2048);
    unsigned prev = 0;
    for (uint32_t i = 0; i < raw_len; ++i) {
        const unsigned pc = qrecord_byte_class(prev);
        int prefix = 0;
        unsigned b = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const int node = qrecord_bit_node(bp, prefix);
            const unsigned bit = qrecord_mix_decode(dec, full_ctx[prev * 255 + node], class_ctx[pc * 255 + node]);
            b = (b << 1) | bit;
            prefix = (prefix << 1) | (int)bit;
        }
        if (dec.failed()) return false;
        out[i] = (uint8_t)b;
        prev = b;
    }
    return !dec.failed() && dec.bytes_read() == in_len;
}

static inline double order1_entropy_bits(const uint8_t *in, size_t len) {
    if (!in || len < 2) return 0.0;
    std::array<uint64_t, 256> total{};
    std::array<std::array<uint32_t, 256>, 256> ctx{};
    for (size_t i = 1; i < len; ++i) {
        ++ctx[in[i - 1]][in[i]];
        ++total[in[i - 1]];
    }
    double bits = 0.0;
    for (unsigned a = 0; a < 256; ++a) {
        if (!total[a]) continue;
        for (unsigned b = 0; b < 256; ++b) {
            const uint32_t c = ctx[a][b];
            if (c) bits += (double)c * std::log2((double)total[a] / (double)c);
        }
    }
    return bits;
}

// Cheap periodicity gate.  It intentionally uses only a small prefix sample and
// rejects data with no measurable fixed-stride byte recurrence before the much
// more detailed generalized QRecord field analysis runs.
static bool qrecord_fast_gate(const uint8_t *in, uint32_t len) noexcept {
    if (!in || len < 8192) return false;
    const size_t n = std::min<size_t>(len, 8192);
    size_t starts[3] = {0, len > n ? (len - n) / 2 : 0, len > n ? len - n : 0};
    unsigned hitrate[pipr_fusion::qrecord::MAX_STRIDE + 1] = {};
    for (unsigned st = 2; st <= pipr_fusion::qrecord::MAX_STRIDE; ++st) {
        if ((size_t)st * 8 >= n) continue;
        unsigned worst = 1000000;
        for (size_t base : starts) {
            const uint8_t *c = in + base;
            unsigned hits = 0;
            const size_t count = n - st;
            for (size_t i = st; i < n; ++i) hits += c[i] == c[i - st];
            worst = std::min(worst, (unsigned)((uint64_t)hits * 1000000u / count));
        }
        hitrate[st] = worst;
    }
    for (unsigned st = pipr_fusion::qrecord::MIN_STRIDE; st <= pipr_fusion::qrecord::MAX_STRIDE; ++st) {
        const unsigned rate = hitrate[st];
        if (rate < 100000) continue;
        bool harmonic = false;
        for (unsigned d = 2; d < st; ++d) {
            if (st % d == 0 && hitrate[d] >= rate * 9 / 10) {
                harmonic = true;
                break;
            }
        }
        if (!harmonic) return true;
    }
    return false;
}

static std::vector<uint8_t> compress_qrecord_detected(const uint8_t *in, uint32_t len,
                                                       const pipr_fusion::qrecord::Detected &det) {
    namespace qr = pipr_fusion::qrecord;
    if (!det.stride) return {};
    std::vector<uint8_t> xfm;
    xfm.reserve(len);
    if (!qr::build_transform(in, len, det, xfm) || xfm.empty() || xfm.size() > UINT32_MAX) return {};

    const double raw_h1 = order1_entropy_bits(in, len);
    const double xfm_h1 = order1_entropy_bits(xfm.data(), xfm.size());
    if (!(raw_h1 > 0.0) || xfm_h1 >= raw_h1 * 0.8) return {};

    std::vector<uint8_t> best = compress_qrecord_fastcm(xfm.data(), (uint32_t)xfm.size());
    if (best.empty()) return {};
    uint8_t codec = 1;
    if (best.size() * 4 > xfm.size() * 3) {
        std::vector<uint8_t> lz = compress_lz_block_chain(xfm.data(), (uint32_t)xfm.size(), 16);
        if (!lz.empty() && lz.size() < best.size()) {
            best = std::move(lz);
            codec = 2;
        }
    }

    std::vector<uint8_t> out;
    out.reserve(best.size() + 16 + det.fields.size() * 24);
    out.push_back(codec);
    qr::serialize_header(out, det, (uint32_t)xfm.size());
    out.insert(out.end(), best.begin(), best.end());
    return out;
}

static constexpr size_t QRECORD_DETECT_SAMPLE = 262144;
static std::vector<uint8_t> compress_qrecord_block(const uint8_t *in, uint32_t len) {
    namespace qr = pipr_fusion::qrecord;
    if (!qrecord_fast_gate(in, len)) return {};
    // The phase-general scan discovers the same record lattice through
    // non-row-aligned prefixes and enables the statistically chosen V2 byte-plane
    // representations.  The conservative aligned scan is still competed exactly:
    // detection statistics are only a hypothesis, while the smaller self-describing
    // payload is the objective general-purpose acceptance criterion.
    std::vector<uint8_t> best;
    // Record-lattice detection is a hypothesis test, not part of the bitstream:
    // run it on a leading sample (it was ~80% of encode instructions on large
    // numeric tables) and let the exact transform + size competition below
    // decide on the full block.
    size_t dlen = len;
    {
        const size_t s = QRECORD_DETECT_SAMPLE;
        if (s != 0 && s < dlen) dlen = s;
    }
    const qr::Detected phase = qr::detect_phase(in, dlen);
    if (phase.stride) best = compress_qrecord_detected(in, len, phase);
    const qr::Detected aligned = qr::detect(in, dlen);
    if (aligned.stride) {
        std::vector<uint8_t> alt = compress_qrecord_detected(in, len, aligned);
        if (!alt.empty() && (best.empty() || alt.size() < best.size())) best = std::move(alt);
    }
    return best;
}

static bool decompress_qrecord_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    namespace qr = pipr_fusion::qrecord;
    if (!in || in_len < 4) return false;
    const uint8_t codec = in[0];
    qr::PayloadInfo info;
    if (!qr::parse_header(in + 1, in_len - 1, info)) return false;
    const size_t payload_off = 1 + info.header_len;
    if (payload_off >= in_len || info.base >= raw_len ||
        info.stride < qr::MIN_STRIDE || info.stride > qr::MAX_STRIDE) return false;
    const uint64_t max_xfm = (uint64_t)raw_len * 6 + 4096;
    if (info.xfm_len == 0 || (uint64_t)info.xfm_len > max_xfm) return false;
    std::vector<uint8_t> xfm(info.xfm_len);
    const uint8_t *payload = in + payload_off;
    const size_t payload_len = in_len - payload_off;
    bool ok = false;
    if (codec == 1) ok = decompress_qrecord_fastcm(payload, payload_len, xfm.data(), info.xfm_len);
    else if (codec == 2) ok = decompress_lz_block(payload, payload_len, xfm.data(), info.xfm_len);
    else return false;
    if (!ok) return false;
    return qr::inverse_transform(xfm.data(), xfm.size(), raw_len, info.stride, info.base,
                                 info.fields, out);
}

static bool decompress_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level,
                             const DynDict *dict = nullptr, uint16_t cm_bits = 0,
                             int lr_shift = 7, int apm_rate = 7) {
    if (raw_len != 0 && in_len == 0) return false;
    Predictor pred(out, level, dict, cm_bits, lr_shift, apm_rate);
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        const uint8_t b = cm_decode_byte(pred, dec, pos);
        if (dec.failed()) return false;
        out[pos] = b;
    }
    return !dec.failed() && dec.bytes_read() == in_len;
}

static std::vector<uint8_t> compress_block_capture(const uint8_t *in, uint32_t len, int level,
                                                   const DynDict *dict, uint16_t cm_bits,
                                                   int lr_shift, int apm_rate,
                                                   std::unique_ptr<Predictor> &trained) {
    std::vector<uint8_t> out;
    out.reserve(len / 4 + 64);
    trained = std::make_unique<Predictor>(in, level, dict, cm_bits, lr_shift, apm_rate);
    Predictor &pred = *trained;
    RangeEncoder enc(out);
    for (uint32_t pos = 0; pos < len; ++pos) {
        cm_encode_byte(pred, enc, pos, in[pos]);
    }
    enc.finish();
    return out;
}

static std::vector<uint8_t> compress_block_seeded(const uint8_t *seed, uint32_t seed_len,
                                                  const uint8_t *blk, uint32_t blk_len,
                                                  const Predictor &seed_pred) {
    const size_t total_len = (size_t)seed_len + blk_len;
    std::unique_ptr<uint8_t[]> work_owner(new uint8_t[total_len]);
    uint8_t *work = work_owner.get();
    std::memcpy(work, seed, seed_len);
    std::memcpy(work + seed_len, blk, blk_len);

    Predictor pred(seed_pred);
    pred.rebind_seeded_buffer(work, true);
    std::vector<uint8_t> out;
    out.reserve(blk_len / 4 + 64);
    RangeEncoder enc(out);
    for (uint32_t i = 0; i < blk_len; ++i) {
        const uint32_t pos = seed_len + i;
        cm_encode_byte(pred, enc, pos, blk[i]);
    }
    enc.finish();
    return out;
}

static bool decompress_block_capture(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len,
                                     int level, const DynDict *dict, uint16_t cm_bits,
                                     int lr_shift, int apm_rate,
                                     std::unique_ptr<Predictor> &trained) {
    if (raw_len != 0 && in_len == 0) return false;
    trained = std::make_unique<Predictor>(out, level, dict, cm_bits, lr_shift, apm_rate);
    Predictor &pred = *trained;
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        const uint8_t b = cm_decode_byte(pred, dec, pos);
        if (dec.failed()) return false;
        out[pos] = b;
    }
    return !dec.failed() && dec.bytes_read() == in_len;
}

static bool decompress_block_seeded(const uint8_t *seed, uint32_t seed_len,
                                    const uint8_t *in, size_t in_len,
                                    uint8_t *out, uint32_t blk_len,
                                    const Predictor &seed_pred) {
    if (blk_len != 0 && in_len == 0) return false;
    const size_t total_len = (size_t)seed_len + blk_len;
    std::unique_ptr<uint8_t[]> work_owner(new uint8_t[total_len]);
    uint8_t *work = work_owner.get();
    std::memcpy(work, seed, seed_len);

    Predictor pred(seed_pred);
    pred.rebind_seeded_buffer(work, true);
    RangeDecoder dec(in, in_len);
    for (uint32_t i = 0; i < blk_len; ++i) {
        const uint32_t pos = seed_len + i;
        const uint8_t b = cm_decode_byte(pred, dec, pos);
        if (dec.failed()) return false;
        work[pos] = b;
        out[i] = b;
    }
    return !dec.failed() && dec.bytes_read() == in_len;
}

// ---------------------------------------------------------------------------
// Serialization helpers
// ---------------------------------------------------------------------------
static void write_u16(std::vector<uint8_t> &buf, uint16_t v) {
    buf.push_back((uint8_t)(v & 0xFF));
    buf.push_back((uint8_t)(v >> 8));
}
static void write_u32(std::vector<uint8_t> &buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
[[maybe_unused]] static void write_u64(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
static uint16_t read_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)p[i] << (i * 8);
    return v;
}
static uint64_t read_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (i * 8);
    return v;
}


static void write_uv64(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back((uint8_t)(v | 0x80u));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

static bool read_uv64(const uint8_t *data, size_t size, size_t &pos, uint64_t &v) {
    v = 0;
    unsigned shift = 0;
    while (pos < size && shift <= 63) {
        uint8_t b = data[pos++];
        if (shift == 63 && (b & 0xfeu)) return false;
        v |= (uint64_t)(b & 0x7fu) << shift;
        if ((b & 0x80u) == 0) return true;
        shift += 7;
    }
    return false;
}
static void write_varint(std::vector<uint8_t> &buf, uint32_t v) {
    while (v >= 0x80u) {
        buf.push_back((uint8_t)((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    buf.push_back((uint8_t)v);
}
static bool read_varint(const uint8_t *p, size_t len, size_t &off, uint32_t &out) {
    uint32_t v = 0;
    int shift = 0;
    while (off < len) {
        uint8_t b = p[off++];
        v |= (uint32_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) { out = v; return true; }
        shift += 7;
        if (shift > 28) return false;
    }
    return false;
}

enum : uint8_t { METHOD_CM=0, METHOD_STORE=1, METHOD_RLE=2, METHOD_U16RASTER=3, METHOD_NCTR=4, METHOD_COLUMNAR=5, METHOD_QRECORD=6, METHOD_RASTER2D=8, METHOD_VARREC=9 };

static inline bool method_known(uint8_t method) noexcept {
    return method == METHOD_CM || method == METHOD_STORE || method == METHOD_RLE ||
           method == METHOD_U16RASTER || method == METHOD_NCTR || method == METHOD_COLUMNAR ||
           method == METHOD_QRECORD || method == METHOD_RASTER2D || method == METHOD_VARREC;
}

static inline bool compressed_block_geometry_ok(uint8_t method, uint32_t raw_len, uint32_t comp_len) noexcept {
    if (!method_known(method)) return false;
    if (method == METHOD_STORE) return (uint64_t)comp_len == (uint64_t)raw_len;
    if (method == METHOD_RLE) return comp_len == 1 && raw_len != 0;
    if (raw_len == 0 || comp_len == 0) return false;
    // Arithmetic-coded data cannot expand without bound: each coded byte carries
    // at most eight bits of information, and even pathological adaptive-model
    // worst cases are orders of magnitude below this deliberately loose gate.
    return (uint64_t)raw_len <= (uint64_t)comp_len * 65536u + 65536u;
}
struct EncodedBlock { uint8_t method; std::vector<uint8_t> payload; };

static double sample_entropy(const uint8_t *in, uint32_t len) noexcept {
    uint32_t n = std::min<uint32_t>(len, 65536);
    if (!n) return 0;
    uint32_t hist[256] = {};
    for (uint32_t i=0;i<n;++i) ++hist[in[i]];
    double h=0;
    for (uint32_t c:hist) if (c) { double q=(double)c/n; h-=q*(std::log(q)/std::log(2.0)); }
    return h;
}

enum NctrLaneId : unsigned {
    NCTR_L_CTRL = 0,
    NCTR_L_LITRUN = 1,
    NCTR_L_LIT = 2,
    NCTR_L_LENSYM = 3,
    NCTR_L_LENX = 4,
    NCTR_L_DISTSYM = 5,
    NCTR_L_DISTX = 6,
    NCTR_L_CLSYM = 7,
    NCTR_L_CLX = 8,
    NCTR_L_STORED = 9,
    NCTR_L_PADBITS = 10,
    NCTR_L_RESIDUAL = 11,
    NCTR_L_COUNT = 12
};

struct NctrBitPack {
    std::vector<uint8_t> out;
    uint64_t bitpos = 0;
    inline void write(uint32_t v, unsigned n) {
        for (unsigned i = 0; i < n; ++i) {
            if ((bitpos >> 3) == out.size()) out.push_back(0);
            if ((v >> i) & 1u) out[(size_t)(bitpos >> 3)] |= (uint8_t)(1u << (bitpos & 7u));
            ++bitpos;
        }
    }
    inline void write_bits(const std::vector<uint8_t> &bits) {
        for (uint8_t b : bits) write(b, 1);
    }
};

struct NctrBitUnpack {
    const uint8_t *data = nullptr;
    size_t size = 0;
    uint64_t bitpos = 0;
    void reset(const std::vector<uint8_t> &v) { data = v.data(); size = v.size(); bitpos = 0; }
    inline bool read(unsigned n, uint32_t &v) {
        v = 0;
        uint64_t total = (uint64_t)size * 8u;
        if (bitpos > total || n > total - bitpos) return false;
        for (unsigned i = 0; i < n; ++i) {
            v |= ((uint32_t)((data[bitpos >> 3] >> (bitpos & 7u)) & 1u)) << i;
            ++bitpos;
        }
        return true;
    }
    inline bool read_bit_list(size_t n, std::vector<uint8_t> &bits) {
        bits.clear();
        bits.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t b = 0;
            if (!read(1, b)) return false;
            bits.push_back((uint8_t)b);
        }
        return true;
    }
};

using NctrLaneSet = std::array<std::vector<uint8_t>, NCTR_L_COUNT>;

static void nctr_write_uv(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back((uint8_t)(v | 0x80u));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

static bool nctr_build_split_streams(const std::vector<nctr::ZipMember> &members,
                                     const std::vector<uint8_t> &residual,
                                     NctrLaneSet &lanes) {
    try {
        for (auto &v : lanes) v.clear();
        std::vector<uint8_t> &ctrl = lanes[NCTR_L_CTRL];
        std::vector<uint8_t> &litrun = lanes[NCTR_L_LITRUN];
        std::vector<uint8_t> &lits = lanes[NCTR_L_LIT];
        std::vector<uint8_t> &lensym = lanes[NCTR_L_LENSYM];
        std::vector<uint8_t> &distsym = lanes[NCTR_L_DISTSYM];
        std::vector<uint8_t> &clsym = lanes[NCTR_L_CLSYM];
        std::vector<uint8_t> &stored = lanes[NCTR_L_STORED];
        lanes[NCTR_L_RESIDUAL] = residual;
        NctrBitPack lenx, distx, clx, padbits;

        nctr_write_uv(ctrl, members.size());
        std::vector<size_t> extended_indices;
        for (size_t i = 0; i < members.size(); ++i) {
            std::vector<nctr::DeflateFragment> frags = nctr::effective_fragments(members[i]);
            bool simple_single = members[i].png_row_bytes == 0 && frags.size() == 1 &&
                                 frags[0].outer_offset == members[i].data_start &&
                                 frags[0].size == members[i].compressed_size;
            if (!simple_single) extended_indices.push_back(i);
        }
        nctr_write_uv(ctrl, extended_indices.size());
        for (size_t idx : extended_indices) {
            const nctr::ZipMember &m = members[idx];
            if (!nctr::validate_member_fragments(m)) return false;
            nctr_write_uv(ctrl, idx);
            nctr_write_uv(ctrl, (uint64_t)m.container);
            nctr_write_uv(ctrl, m.png_row_bytes);
            std::vector<nctr::DeflateFragment> frags = nctr::effective_fragments(m);
            nctr_write_uv(ctrl, frags.size());
            size_t previous_fragment_offset = m.data_start;
            for (const nctr::DeflateFragment &f : frags) {
                if (f.outer_offset < previous_fragment_offset) return false;
                nctr_write_uv(ctrl, f.outer_offset - previous_fragment_offset);
                nctr_write_uv(ctrl, f.size);
                previous_fragment_offset = f.outer_offset;
            }
        }

        size_t previous_start = 0;
        for (size_t mi = 0; mi < members.size(); ++mi) {
            const nctr::ZipMember &m = members[mi];
            if (mi == 0) nctr_write_uv(ctrl, m.data_start);
            else {
                if (m.data_start < previous_start) return false;
                nctr_write_uv(ctrl, m.data_start - previous_start);
            }
            previous_start = m.data_start;
            nctr_write_uv(ctrl, m.compressed_size);
            nctr_write_uv(ctrl, m.uncompressed_size);
            nctr_write_uv(ctrl, m.parse.blocks.size());
            nctr_write_uv(ctrl, m.parse.trailing_bits.size());
            padbits.write_bits(m.parse.trailing_bits);

            for (const nctr::Block &b : m.parse.blocks) {
                nctr_write_uv(ctrl, ((uint64_t)b.btype << 1) | b.bfinal);
                if (b.btype == 0) {
                    nctr_write_uv(ctrl, b.stored_pad_bits.size());
                    nctr_write_uv(ctrl, b.stored_len);
                    nctr_write_uv(ctrl, b.stored_nlen);
                    padbits.write_bits(b.stored_pad_bits);
                    stored.insert(stored.end(), b.stored_data.begin(), b.stored_data.end());
                    continue;
                }

                uint32_t nmatch = 0;
                size_t neob = 0;
                for (size_t ti = 0; ti < b.tokens.size(); ++ti) {
                    const nctr::Token &t = b.tokens[ti];
                    if (t.kind == nctr::TokenKind::Match) ++nmatch;
                    if (t.kind == nctr::TokenKind::EndOfBlock) {
                        ++neob;
                        if (ti + 1 != b.tokens.size()) return false;
                    }
                }
                if (neob != 1) return false;
                nctr_write_uv(ctrl, nmatch);

                if (b.btype == 2) {
                    const nctr::DynamicHeader &h = b.dynamic_header;
                    nctr_write_uv(ctrl, h.hlit);
                    nctr_write_uv(ctrl, h.hdist);
                    nctr_write_uv(ctrl, h.hclen);
                    ctrl.insert(ctrl.end(), h.clen_lengths.begin(), h.clen_lengths.end());
                    nctr_write_uv(ctrl, h.ops.size());
                    for (const nctr::DynamicOp &op : h.ops) {
                        clsym.push_back(op.sym);
                        clx.write(op.extra, op.extra_bits());
                    }
                }

                uint32_t run = 0;
                for (const nctr::Token &t : b.tokens) {
                    if (t.kind == nctr::TokenKind::Literal) {
                        ++run;
                        lits.push_back(t.literal);
                    } else if (t.kind == nctr::TokenKind::Match) {
                        if (t.len_sym < 257 || t.len_sym > 285 || t.dist_sym >= 30) return false;
                        nctr_write_uv(litrun, run);
                        run = 0;
                        const unsigned li = t.len_sym - 257;
                        lensym.push_back((uint8_t)li);
                        lenx.write(t.len_extra, nctr::LEN_EXTRA[li]);
                        distsym.push_back(t.dist_sym);
                        distx.write(t.dist_extra, nctr::DIST_EXTRA[t.dist_sym]);
                    }
                }
                nctr_write_uv(litrun, run);
            }
        }
        lanes[NCTR_L_LENX] = std::move(lenx.out);
        lanes[NCTR_L_DISTX] = std::move(distx.out);
        lanes[NCTR_L_CLX] = std::move(clx.out);
        lanes[NCTR_L_PADBITS] = std::move(padbits.out);
        return true;
    } catch (...) { return false; }
}

static bool nctr_rebuild_split_streams(const NctrLaneSet &lanes, std::vector<nctr::ZipMember> &members) {
    try {
        const std::vector<uint8_t> &ctrl = lanes[NCTR_L_CTRL];
        const std::vector<uint8_t> &litrun = lanes[NCTR_L_LITRUN];
        const std::vector<uint8_t> &lits = lanes[NCTR_L_LIT];
        const std::vector<uint8_t> &lensym = lanes[NCTR_L_LENSYM];
        const std::vector<uint8_t> &distsym = lanes[NCTR_L_DISTSYM];
        const std::vector<uint8_t> &clsym = lanes[NCTR_L_CLSYM];
        const std::vector<uint8_t> &stored = lanes[NCTR_L_STORED];
        size_t cp = 0, rp = 0, lp = 0, lsp = 0, dsp = 0, clp = 0, stp = 0;
        auto need_ctrl = [&](size_t n) -> bool { return n <= ctrl.size() - std::min(cp, ctrl.size()); };
        auto uv_ctrl = [&]() -> uint64_t {
            uint64_t v = 0;
            if (!nctr::read_uv(ctrl.data(), ctrl.size(), cp, v)) throw nctr::Error(nctr::ErrorKind::Truncated, "split NCTR ctrl truncated");
            return v;
        };
        auto uv_run = [&]() -> uint64_t {
            uint64_t v = 0;
            if (!nctr::read_uv(litrun.data(), litrun.size(), rp, v)) throw nctr::Error(nctr::ErrorKind::Truncated, "split NCTR literal runs truncated");
            return v;
        };
        NctrBitUnpack lenx, distx, clx, padbits;
        lenx.reset(lanes[NCTR_L_LENX]);
        distx.reset(lanes[NCTR_L_DISTX]);
        clx.reset(lanes[NCTR_L_CLX]);
        padbits.reset(lanes[NCTR_L_PADBITS]);

        uint64_t nmembers = uv_ctrl();
        if (nmembers > 100000) return false;
        members.clear();
        members.resize((size_t)nmembers);
        std::vector<nctr::ContainerKind> extension_kind((size_t)nmembers, nctr::ContainerKind::Zip);
        std::vector<uint32_t> extension_rows((size_t)nmembers, 0);
        std::vector<std::vector<nctr::DeflateFragment>> extension_fragments((size_t)nmembers);
        uint64_t nextended = uv_ctrl();
        if (nextended > nmembers) return false;
        for (uint64_t ei = 0; ei < nextended; ++ei) {
            uint64_t idx = uv_ctrl();
            if (idx >= nmembers) return false;
            uint64_t kind = uv_ctrl();
            if (kind > 3) return false;
            uint64_t row_bytes = uv_ctrl();
            if (row_bytes > 0xffffffffull) return false;
            uint64_t nfrag = uv_ctrl();
            if (nfrag == 0 || nfrag > 1024 * 1024) return false;
            extension_kind[(size_t)idx] = (nctr::ContainerKind)kind;
            extension_rows[(size_t)idx] = (uint32_t)row_bytes;
            for (uint64_t fi = 0; fi < nfrag; ++fi) {
                uint64_t fdelta = uv_ctrl();
                uint64_t fsize = uv_ctrl();
                if (fdelta > std::numeric_limits<size_t>::max() || fsize > std::numeric_limits<size_t>::max()) return false;
                extension_fragments[(size_t)idx].push_back({(size_t)fdelta, (size_t)fsize});
            }
        }

        size_t current_start = 0;
        for (uint64_t mi = 0; mi < nmembers; ++mi) {
            uint64_t delta = uv_ctrl();
            if (mi == 0) current_start = (size_t)delta;
            else {
                if (delta > std::numeric_limits<size_t>::max() - current_start) return false;
                current_start += (size_t)delta;
            }
            nctr::ZipMember m;
            m.data_start = current_start;
            m.compressed_size = (size_t)uv_ctrl();
            m.uncompressed_size = (size_t)uv_ctrl();
            uint64_t nblocks = uv_ctrl();
            if (nblocks > 1024 * 1024) return false;
            uint64_t ntrailing = uv_ctrl();
            if (ntrailing > 7) return false;
            m.container = extension_kind[(size_t)mi];
            m.png_row_bytes = extension_rows[(size_t)mi];
            size_t fragment_offset = m.data_start;
            for (const nctr::DeflateFragment &stored : extension_fragments[(size_t)mi]) {
                if (stored.outer_offset > std::numeric_limits<size_t>::max() - fragment_offset) return false;
                fragment_offset += stored.outer_offset;
                m.fragments.push_back({fragment_offset, stored.size});
            }
            if (!padbits.read_bit_list((size_t)ntrailing, m.parse.trailing_bits)) return false;

            for (uint64_t bi = 0; bi < nblocks; ++bi) {
                nctr::Block b;
                uint64_t typefinal = uv_ctrl();
                b.btype = (uint8_t)(typefinal >> 1);
                b.bfinal = (uint8_t)(typefinal & 1u);
                if (b.btype > 2) return false;
                if (b.btype == 0) {
                    uint64_t npad = uv_ctrl();
                    if (npad > 7) return false;
                    b.stored_len = (uint16_t)uv_ctrl();
                    b.stored_nlen = (uint16_t)uv_ctrl();
                    if (!padbits.read_bit_list((size_t)npad, b.stored_pad_bits)) return false;
                    if (b.stored_len > stored.size() - stp) return false;
                    b.stored_data.assign(stored.begin() + (ptrdiff_t)stp, stored.begin() + (ptrdiff_t)(stp + b.stored_len));
                    stp += b.stored_len;
                    m.parse.blocks.push_back(std::move(b));
                    continue;
                }

                uint64_t nmatch = uv_ctrl();
                if (nmatch > 16 * 1024 * 1024) return false;
                if (b.btype == 2) {
                    nctr::DynamicHeader &h = b.dynamic_header;
                    h.hlit = (uint16_t)uv_ctrl();
                    h.hdist = (uint8_t)uv_ctrl();
                    h.hclen = (uint8_t)uv_ctrl();
                    if (!need_ctrl(19)) return false;
                    std::copy_n(ctrl.begin() + (ptrdiff_t)cp, 19, h.clen_lengths.begin());
                    cp += 19;
                    uint64_t nops = uv_ctrl();
                    if (nops > 4 * 1024 * 1024) return false;
                    h.ops.reserve((size_t)nops);
                    for (uint64_t oi = 0; oi < nops; ++oi) {
                        if (clp >= clsym.size()) return false;
                        nctr::DynamicOp op;
                        op.sym = clsym[clp++];
                        if (op.sym > 18) return false;
                        uint32_t extra = 0;
                        if (!clx.read(op.extra_bits(), extra)) return false;
                        op.extra = (uint8_t)extra;
                        h.ops.push_back(op);
                    }
                    if (h.hlit < 257 || h.hlit > 288 || h.hdist < 1 || h.hdist > 32) return false;
                    std::vector<uint8_t> expanded = nctr::expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
                    h.litlen_lengths.assign(expanded.begin(), expanded.begin() + h.hlit);
                    h.litlen_lengths.resize(288, 0);
                    h.dist_lengths.assign(expanded.begin() + h.hlit, expanded.end());
                    h.dist_lengths.resize(32, 0);
                    nctr::validate_dynamic_tree_policy(h.litlen_lengths, h.dist_lengths);
                    b.has_dynamic = true;
                }

                b.tokens.reserve((size_t)nmatch * 2 + 2);
                for (uint64_t ti = 0; ti < nmatch; ++ti) {
                    uint64_t run = uv_run();
                    if (run > lits.size() - lp) return false;
                    for (uint64_t k = 0; k < run; ++k) {
                        nctr::Token t;
                        t.kind = nctr::TokenKind::Literal;
                        t.literal = lits[lp++];
                        b.tokens.push_back(t);
                    }
                    if (lsp >= lensym.size() || dsp >= distsym.size()) return false;
                    nctr::Token t;
                    t.kind = nctr::TokenKind::Match;
                    const unsigned li = lensym[lsp++];
                    if (li >= 29) return false;
                    t.len_sym = (uint16_t)(257 + li);
                    uint32_t lx = 0, dx = 0;
                    if (!lenx.read(nctr::LEN_EXTRA[li], lx)) return false;
                    t.len_extra = (uint8_t)lx;
                    t.dist_sym = distsym[dsp++];
                    if (t.dist_sym >= 30) return false;
                    if (!distx.read(nctr::DIST_EXTRA[t.dist_sym], dx)) return false;
                    t.dist_extra = (uint16_t)dx;
                    t.length = (uint16_t)(nctr::LEN_BASE[li] + t.len_extra);
                    t.distance = (uint16_t)(nctr::DIST_BASE[t.dist_sym] + t.dist_extra);
                    b.tokens.push_back(t);
                }
                uint64_t final_run = uv_run();
                if (final_run > lits.size() - lp) return false;
                for (uint64_t k = 0; k < final_run; ++k) {
                    nctr::Token t;
                    t.kind = nctr::TokenKind::Literal;
                    t.literal = lits[lp++];
                    b.tokens.push_back(t);
                }
                nctr::Token eob;
                eob.kind = nctr::TokenKind::EndOfBlock;
                b.tokens.push_back(eob);
                m.parse.blocks.push_back(std::move(b));
            }
            members[(size_t)mi] = std::move(m);
        }
        if (cp != ctrl.size() || rp != litrun.size() || lp != lits.size() ||
            lsp != lensym.size() || dsp != distsym.size() || clp != clsym.size() || stp != stored.size()) return false;
        return true;
    } catch (...) { return false; }
}

static bool lz_reconstruct_tokens(const std::vector<LzToken> &tokens, const uint8_t *lits,
                                  uint32_t literal_len, uint8_t *out, uint32_t raw_len) {
    uint32_t op = 0, lp = 0;
    for (const LzToken &t : tokens) {
        if (t.lit > raw_len - op || t.lit > literal_len - lp) return false;
        std::memcpy(out + op, lits + lp, t.lit);
        op += t.lit;
        lp += t.lit;
        if (t.len > raw_len - op || t.dist == 0 || t.dist > op) return false;
        const uint32_t msrc = op - t.dist;
        for (uint32_t k = 0; k < t.len; ++k) out[op + k] = out[msrc + k];
        op += t.len;
    }
    if (lp > literal_len || literal_len - lp > raw_len - op) return false;
    const uint32_t tail = literal_len - lp;
    std::memcpy(out + op, lits + lp, tail);
    op += tail;
    return op == raw_len;
}

// Order-0/order-1 mixed adaptive bitwise byte coder.  This is deliberately
// small and deterministic: each bit tree probability adapts with shift 4 and
// the two context orders are averaged.  It is much faster than PPMd on small
// categorical streams while staying within a percent of their compressed cost.
static void nctr_abit_encode(const uint8_t *in, size_t len, std::vector<uint8_t> &out) {
    constexpr int SHIFT = 4;
    std::vector<uint16_t> p0(256, 2048);
    std::vector<uint16_t> p1((size_t)256 * 256, 2048);
    FastRangeEnc enc;
    enc.out.reserve(len / 2 + 16);
    uint8_t prev = 0;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t x = in[i];
        const size_t base1 = (size_t)prev * 256;
        unsigned node = 1;
        for (int bp = 7; bp >= 0; --bp) {
            const unsigned bit = (x >> bp) & 1u;
            uint16_t &pa = p0[node];
            uint16_t &pb = p1[base1 + node];
            enc.encode_bit_p(((uint32_t)pa + pb) >> 1, bit);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            node = (node << 1) | bit;
        }
        prev = x;
    }
    enc.finish();
    out = std::move(enc.out);
}

static bool nctr_abit_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t raw_len) {
    constexpr int SHIFT = 4;
    FastRangeDec dec(in, in_len);
    std::vector<uint16_t> p0(256, 2048);
    std::vector<uint16_t> p1((size_t)256 * 256, 2048);
    uint8_t prev = 0;
    for (size_t i = 0; i < raw_len; ++i) {
        const size_t base1 = (size_t)prev * 256;
        unsigned node = 1;
        unsigned x = 0;
        for (int bp = 7; bp >= 0; --bp) {
            uint16_t &pa = p0[node];
            uint16_t &pb = p1[base1 + node];
            const unsigned bit = dec.decode_bit_p(((uint32_t)pa + pb) >> 1);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            x |= bit << bp;
            node = (node << 1) | bit;
        }
        out[i] = (uint8_t)x;
        prev = (uint8_t)x;
    }
    return true;
}

// Five-bit categorical symbol coder shared by the DEFLATE length- and
// distance-symbol channels.  The fixed-width byte coder above wastes most of
// three high-bit positions; this version uses a 32-node binary tree and mixes
// global, order-1, and order-2 binary contexts.  Values 29..31 are impossible
// in valid streams but remain representable for format robustness.
static void nctr_sym5_encode(const uint8_t *in, size_t len, std::vector<uint8_t> &out) {
    constexpr int SHIFT = 3;
    std::vector<uint16_t> pg(64, 2048);
    std::vector<uint16_t> p1((size_t)30 * 64, 2048);
    std::vector<uint16_t> p2((size_t)30 * 30 * 64, 2048);
    FastRangeEnc enc;
    enc.out.reserve(len / 2 + 16);
    unsigned prev = 0, prev2 = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned x = in[i];
        unsigned node = 1;
        const size_t b1 = (size_t)prev * 64;
        const size_t b2 = (size_t)(prev * 30 + prev2) * 64;
        for (int bp = 4; bp >= 0; --bp) {
            const unsigned bit = (x >> bp) & 1u;
            uint16_t &pa = pg[node];
            uint16_t &pb = p1[b1 + node];
            uint16_t &pc = p2[b2 + node];
            enc.encode_bit_p(((uint32_t)pa + pb + pc) / 3, bit);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            fast_adapt_bit(pc, bit, SHIFT);
            node = (node << 1) | bit;
        }
        prev2 = prev;
        prev = x;
    }
    enc.finish();
    out = std::move(enc.out);
}

static bool nctr_sym5_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t raw_len) {
    constexpr int SHIFT = 3;
    FastRangeDec dec(in, in_len);
    std::vector<uint16_t> pg(64, 2048);
    std::vector<uint16_t> p1((size_t)30 * 64, 2048);
    std::vector<uint16_t> p2((size_t)30 * 30 * 64, 2048);
    unsigned prev = 0, prev2 = 0;
    for (size_t i = 0; i < raw_len; ++i) {
        unsigned node = 1;
        unsigned x = 0;
        const size_t b1 = (size_t)prev * 64;
        const size_t b2 = (size_t)(prev * 30 + prev2) * 64;
        for (int bp = 4; bp >= 0; --bp) {
            uint16_t &pa = pg[node];
            uint16_t &pb = p1[b1 + node];
            uint16_t &pc = p2[b2 + node];
            const unsigned bit = dec.decode_bit_p(((uint32_t)pa + pb + pc) / 3);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            fast_adapt_bit(pc, bit, SHIFT);
            x |= bit << bp;
            node = (node << 1) | bit;
        }
        out[i] = (uint8_t)x;
        prev2 = prev;
        prev = x;
    }
    return true;
}

// Three-way order-0/order-1/order-2 bitwise byte coder used for the ULEB
// literal-run channel.  The exact order-2 lane is sparse but small enough here
// (32 MiB of uint16 bit probabilities) and materially improves the highly
// repetitive zero/run-length byte patterns over order-1 mixing.
[[maybe_unused]] static void nctr_abit3_encode(const uint8_t *in, size_t len, std::vector<uint8_t> &out) {
    constexpr int SHIFT = 4;
    std::vector<uint16_t> p0(256, 2048);
    std::vector<uint16_t> p1((size_t)256 * 256, 2048);
    std::vector<uint16_t> p2((size_t)256 * 256 * 256, 2048);
    FastRangeEnc enc;
    enc.out.reserve(len / 3 + 16);
    uint8_t a = 0, b = 0;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t x = in[i];
        const size_t b1 = (size_t)a * 256;
        const size_t b2 = ((size_t)a * 256 + b) * 256;
        unsigned node = 1;
        for (int bp = 7; bp >= 0; --bp) {
            const unsigned bit = (x >> bp) & 1u;
            uint16_t &pa = p0[node];
            uint16_t &pb = p1[b1 + node];
            uint16_t &pc = p2[b2 + node];
            enc.encode_bit_p(((uint32_t)pa + pb + pc) / 3, bit);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            fast_adapt_bit(pc, bit, SHIFT);
            node = (node << 1) | bit;
        }
        b = a;
        a = x;
    }
    enc.finish();
    out = std::move(enc.out);
}

[[maybe_unused]] static bool nctr_abit3_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t raw_len) {
    constexpr int SHIFT = 4;
    FastRangeDec dec(in, in_len);
    std::vector<uint16_t> p0(256, 2048);
    std::vector<uint16_t> p1((size_t)256 * 256, 2048);
    std::vector<uint16_t> p2((size_t)256 * 256 * 256, 2048);
    uint8_t a = 0, b = 0;
    for (size_t i = 0; i < raw_len; ++i) {
        const size_t b1 = (size_t)a * 256;
        const size_t b2 = ((size_t)a * 256 + b) * 256;
        unsigned node = 1;
        unsigned x = 0;
        for (int bp = 7; bp >= 0; --bp) {
            uint16_t &pa = p0[node];
            uint16_t &pb = p1[b1 + node];
            uint16_t &pc = p2[b2 + node];
            const unsigned bit = dec.decode_bit_p(((uint32_t)pa + pb + pc) / 3);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            fast_adapt_bit(pc, bit, SHIFT);
            x |= bit << bp;
            node = (node << 1) | bit;
        }
        out[i] = (uint8_t)x;
        b = a;
        a = (uint8_t)x;
    }
    return true;
}

// LZ compression of the DEFLATE literal byte stream with entropy-coded
// residual literals.  The parse catches cross-member repeated text that the
// literal-only byte stream still contains; the residuals are then bit-coded
// instead of stored raw.  This is both smaller and several times faster than
// a whole-stream PPMd pass for this lane.
static std::vector<uint8_t> nctr_lzbit_compress(const std::vector<uint8_t> &raw) {
    if (raw.empty() || raw.size() > 0xffffffffu) return {};
    const uint32_t len = (uint32_t)raw.size();
    std::vector<LzToken> tokens = lz_parse_block(raw.data(), len, 16);
    std::vector<uint8_t> token_bits;
    lz_encode_tokens(tokens, token_bits);

    std::vector<uint8_t> literals;
    literals.reserve(len / 2 + 16);
    uint32_t pos = 0;
    for (const LzToken &t : tokens) {
        if (t.lit > len - pos || t.len > len - pos - t.lit || t.dist == 0 || t.dist > pos + t.lit) return {};
        literals.insert(literals.end(), raw.begin() + pos, raw.begin() + pos + t.lit);
        pos += t.lit + t.len;
    }
    literals.insert(literals.end(), raw.begin() + pos, raw.end());
    std::vector<uint8_t> lit_bits;
    nctr_abit_encode(literals.data(), literals.size(), lit_bits);

    std::vector<uint8_t> out;
    out.reserve(16 + token_bits.size() + lit_bits.size());
    out.push_back(1);
    write_uleb128_u32(out, (uint32_t)tokens.size());
    write_uleb128_u32(out, (uint32_t)token_bits.size());
    write_uleb128_u32(out, (uint32_t)literals.size());
    out.insert(out.end(), token_bits.begin(), token_bits.end());
    out.insert(out.end(), lit_bits.begin(), lit_bits.end());
    return out;
}

static bool nctr_lzbit_decompress(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (in_len < 4 || in[0] != 1) return false;
    const uint8_t *p = in + 1;
    const uint8_t *end = in + in_len;
    uint32_t nmatch = 0, token_len = 0, literal_len = 0;
    if (!read_uleb128_u32(p, end, nmatch) || !read_uleb128_u32(p, end, token_len) ||
        !read_uleb128_u32(p, end, literal_len) || token_len > (size_t)(end - p)) return false;
    std::vector<LzToken> tokens;
    if (!lz_decode_tokens(p, token_len, nmatch, tokens)) return false;
    p += token_len;
    const size_t lit_comp_len = (size_t)(end - p);
    std::vector<uint8_t> literals(literal_len);
    if (!nctr_abit_decode(p, lit_comp_len, literals.data(), literal_len)) return false;
    return lz_reconstruct_tokens(tokens, literals.data(), literal_len, out, raw_len);
}



namespace nctrvirt {
// NCTR causal semantic coder
// ---------------------------------------------------------------------------
//
// The byte-oriented NCTR logical format is intentionally simple, but the
// entropy coder does not treat it as an opaque byte string in Stage B.  Token
// control bytes and literal/output bytes are coded while the predictor's raw
// byte-context window is primed with the causal cross-member uncompressed
// output history.  Those virtual bytes are never serialized; encoder and
// decoder update the same 32 KiB causal ring after every literal/stored byte
// and after each fully decoded match control tuple.

#ifndef NCTR_VIRT_BYTES
#define NCTR_VIRT_BYTES 12
#endif
#ifndef NCTR_VIRT_CONTROL_SALT
#define NCTR_VIRT_CONTROL_SALT 1
#endif
#ifndef NCTR_PNG_ROW_CONTEXT
#define NCTR_PNG_ROW_CONTEXT 1
#endif
#ifndef NCTR_CONTROL_FEATURES
#define NCTR_CONTROL_FEATURES 1
#endif
#ifndef NCTR_CONTROL_VIRT_BYTES
#define NCTR_CONTROL_VIRT_BYTES 4
#endif


[[maybe_unused]] static inline void encode_byte_dispatch(Predictor &pred, RangeEncoder &enc, uint8_t b) {
    for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
        const int bit = (b >> (7 - bit_idx)) & 1;
        const uint16_t p = pred.predict_bit(bit_idx);
        enc.encode(bit, p);
        pred.update_bit(bit, bit_idx);
    }
}

[[maybe_unused]] static inline uint8_t decode_byte_dispatch(Predictor &pred, RangeDecoder &dec) {
    uint8_t b = 0;
    for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
        const uint16_t p = pred.predict_bit(bit_idx);
        const int bit = dec.decode(p);
        pred.update_bit(bit, bit_idx);
        b = (uint8_t)((b << 1) | bit);
    }
    return b;
}

enum class NctrByteClass : uint8_t {
    Residual,
    Metadata,
    TokenControl,
    TypeControl,
    LengthControl,
    DistanceControl,
    LiteralOutput,
    StoredOutput,
    ExtraBits,
    PackedBits,
};

struct NctrVirtualHistory {
    std::array<uint8_t, 32768> ring{};
    uint64_t pos = 0;

    inline void append(uint8_t b) noexcept {
        ring[pos & 32767u] = b;
        ++pos;
    }
    inline void copy_match(uint32_t len, uint32_t dist) {
        if (dist == 0 || dist > pos || dist > 32768) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR virtual match exceeds causal output history");
        }
        for (uint32_t i = 0; i < len; ++i) {
            uint8_t b = ring[(pos - dist) & 32767u];
            append(b);
        }
    }
    inline uint8_t byte_back(uint64_t back) const noexcept {
        return ring[(pos - back) & 32767u];
    }
};

static inline bool nctr_uses_virtual_context(NctrByteClass cls) noexcept {
    return cls == NctrByteClass::TokenControl ||
           cls == NctrByteClass::TypeControl ||
           cls == NctrByteClass::LengthControl ||
           cls == NctrByteClass::DistanceControl ||
           cls == NctrByteClass::LiteralOutput ||
           cls == NctrByteClass::StoredOutput;
}

class NctrEncoderIo {
public:
    NctrEncoderIo(uint8_t *work, size_t work_size, int level, bool use_virtual,
                  std::vector<uint8_t> &compressed)
        : work_(work), work_size_(work_size), use_virtual_(use_virtual),
          pred_(work, level, nullptr, 0, 7, 7), enc_(compressed) {}

    inline uint8_t transfer(uint8_t v, NctrByteClass cls) {
        if (pos_ >= work_size_) throw nctr::Error(nctr::ErrorKind::Resource, "NCTR logical stream position overflow");
        std::array<uint8_t, NCTR_VIRT_BYTES> saved{};
        size_t primed = 0;
        if (use_virtual_ && nctr_uses_virtual_context(cls)) primed = prime_virtual(saved, cls);
        cm_encode_byte(pred_, enc_, (uint32_t)pos_, v);
        work_[pos_] = v;
        if (primed) std::memcpy(work_ + pos_ - primed, saved.data(), primed);
        if (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput) {
            virt_.append(v);
            ++member_rel_pos_;
        }
#if NCTR_CONTROL_FEATURES
        if (cls == NctrByteClass::TypeControl) last_type_control_ = v;
        else if (cls == NctrByteClass::LengthControl) { last_len_control_ = v; current_len_control_ = v; }
        else if (cls == NctrByteClass::DistanceControl) last_dist_control_ = v;
#endif
        ++pos_;
        return v;
    }

    inline void complete_match(uint32_t len, uint32_t dist) {
        if ((uint64_t)len > member_expected_size_ - std::min(member_rel_pos_, member_expected_size_)) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member output exceeds declared size");
        }
        virt_.copy_match(len, dist);
        member_rel_pos_ += len;
    }

    inline void begin_member(uint32_t row_stride, uint64_t expected_size) {
        current_row_stride_ = row_stride;
        member_rel_pos_ = 0;
        member_expected_size_ = expected_size;
    }

    inline void end_member() {
        if (member_rel_pos_ != member_expected_size_) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member output position mismatch");
        }
        current_row_stride_ = 0;
        member_rel_pos_ = 0;
        member_expected_size_ = 0;
    }

    inline void transfer_bits(uint32_t v, unsigned width) {
        for (unsigned i = 0; i < width; ++i) enc_.encode((int)((v >> i) & 1u), 32768);
    }

    void finish() { enc_.finish(); }
    size_t pos() const noexcept { return pos_; }

private:
    inline size_t prime_virtual(std::array<uint8_t, NCTR_VIRT_BYTES> &saved, NctrByteClass cls) noexcept {
        uint64_t virt_limit = (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput)
                              ? (uint64_t)NCTR_VIRT_BYTES : (uint64_t)NCTR_CONTROL_VIRT_BYTES;
        uint64_t n64 = std::min<uint64_t>(virt_limit, std::min<uint64_t>(pos_, virt_.pos));
        size_t n = (size_t)n64;
        bool use_row = NCTR_PNG_ROW_CONTEXT &&
                       (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput) &&
                       current_row_stride_ > 1 && current_row_stride_ <= 32768 &&
                       member_rel_pos_ >= current_row_stride_ && n >= 2;
        for (size_t i = 0; i < n; ++i) saved[i] = work_[pos_ - n + i];
        if (use_row) {
            work_[pos_ - n] = virt_.byte_back(current_row_stride_);
            for (size_t i = 1; i < n; ++i) work_[pos_ - n + i] = virt_.byte_back(n - i);
        } else {
            for (size_t i = 0; i < n; ++i) work_[pos_ - n + i] = virt_.byte_back(n - i);
        }
#if NCTR_CONTROL_FEATURES
        if (n >= 2 && cls == NctrByteClass::TypeControl) {
            work_[pos_ - n] = last_type_control_ == 255 ? 0 : (uint8_t)(last_type_control_ + 1);
        } else if (n >= 2 && cls == NctrByteClass::LengthControl) {
            work_[pos_ - n] = last_len_control_ == 255 ? 0 : (uint8_t)(last_len_control_ + 1);
        } else if (n >= 2 && cls == NctrByteClass::DistanceControl) {
            work_[pos_ - n] = current_len_control_ == 255 ? 0 : (uint8_t)(current_len_control_ + 1);
            if (n >= 3) work_[pos_ - n + 1] = last_dist_control_ == 255 ? 0 : (uint8_t)(last_dist_control_ + 1);
            if (n >= 4) {
                auto bits32 = [](uint64_t x) {
                    unsigned b = 0;
                    while (x) { ++b; x >>= 1; }
                    return b;
                };
                uint64_t md = std::min<uint64_t>(member_rel_pos_, 32768);
                uint64_t rem = std::min<uint64_t>(member_expected_size_, 32768);
                work_[pos_ - n + 2] = (uint8_t)((bits32(md) << 4) | std::min<unsigned>(bits32(rem), 15));
            }
        }
#endif
#if NCTR_VIRT_CONTROL_SALT
        if (n) {
            if (cls == NctrByteClass::TypeControl) work_[pos_ - 1] ^= 0x5a;
            else if (cls == NctrByteClass::LengthControl) work_[pos_ - 1] ^= 0xa5;
            else if (cls == NctrByteClass::DistanceControl) work_[pos_ - 1] ^= 0xc3;
            else if (cls == NctrByteClass::TokenControl) work_[pos_ - 1] ^= 0x5a;
        }
#endif
        return n;
    }

    uint8_t *work_;
    size_t work_size_;
    bool use_virtual_;
    size_t pos_ = 0;
    NctrVirtualHistory virt_;
    uint32_t current_row_stride_ = 0;
    uint64_t member_rel_pos_ = 0;
    uint64_t member_expected_size_ = 0;
    uint8_t last_type_control_ = 255;
    uint8_t last_len_control_ = 255;
    uint8_t last_dist_control_ = 255;
    uint8_t current_len_control_ = 255;
    Predictor pred_;
    RangeEncoder enc_;
};

class NctrDecoderIo {
public:
    NctrDecoderIo(uint8_t *work, size_t work_size, int level, bool use_virtual,
                  const uint8_t *compressed, size_t compressed_size)
        : work_(work), work_size_(work_size), use_virtual_(use_virtual),
          pred_(work, level, nullptr, 0, 7, 7), dec_(compressed, compressed_size) {}

    inline uint8_t transfer(uint8_t, NctrByteClass cls) {
        if (pos_ >= work_size_) throw nctr::Error(nctr::ErrorKind::Resource, "NCTR logical stream position overflow");
        std::array<uint8_t, NCTR_VIRT_BYTES> saved{};
        size_t primed = 0;
        if (use_virtual_ && nctr_uses_virtual_context(cls)) primed = prime_virtual(saved, cls);
        uint8_t b = cm_decode_byte(pred_, dec_, (uint32_t)pos_);
        work_[pos_] = b;
        if (primed) std::memcpy(work_ + pos_ - primed, saved.data(), primed);
        if (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput) {
            virt_.append(b);
            ++member_rel_pos_;
        }
#if NCTR_CONTROL_FEATURES
        if (cls == NctrByteClass::TypeControl) last_type_control_ = b;
        else if (cls == NctrByteClass::LengthControl) { last_len_control_ = b; current_len_control_ = b; }
        else if (cls == NctrByteClass::DistanceControl) last_dist_control_ = b;
#endif
        ++pos_;
        return b;
    }

    inline void complete_match(uint32_t len, uint32_t dist) {
        if ((uint64_t)len > member_expected_size_ - std::min(member_rel_pos_, member_expected_size_)) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member output exceeds declared size");
        }
        virt_.copy_match(len, dist);
        member_rel_pos_ += len;
    }

    inline void begin_member(uint32_t row_stride, uint64_t expected_size) {
        current_row_stride_ = row_stride;
        member_rel_pos_ = 0;
        member_expected_size_ = expected_size;
    }

    inline void end_member() {
        if (member_rel_pos_ != member_expected_size_) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member output position mismatch");
        }
        current_row_stride_ = 0;
        member_rel_pos_ = 0;
        member_expected_size_ = 0;
    }

    inline uint32_t transfer_bits(unsigned width) {
        uint32_t v = 0;
        for (unsigned i = 0; i < width; ++i) v |= (uint32_t)dec_.decode(32768) << i;
        return v;
    }

    size_t pos() const noexcept { return pos_; }

private:
    inline size_t prime_virtual(std::array<uint8_t, NCTR_VIRT_BYTES> &saved, NctrByteClass cls) noexcept {
        uint64_t virt_limit = (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput)
                              ? (uint64_t)NCTR_VIRT_BYTES : (uint64_t)NCTR_CONTROL_VIRT_BYTES;
        uint64_t n64 = std::min<uint64_t>(virt_limit, std::min<uint64_t>(pos_, virt_.pos));
        size_t n = (size_t)n64;
        bool use_row = NCTR_PNG_ROW_CONTEXT &&
                       (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput) &&
                       current_row_stride_ > 1 && current_row_stride_ <= 32768 &&
                       member_rel_pos_ >= current_row_stride_ && n >= 2;
        for (size_t i = 0; i < n; ++i) saved[i] = work_[pos_ - n + i];
        if (use_row) {
            work_[pos_ - n] = virt_.byte_back(current_row_stride_);
            for (size_t i = 1; i < n; ++i) work_[pos_ - n + i] = virt_.byte_back(n - i);
        } else {
            for (size_t i = 0; i < n; ++i) work_[pos_ - n + i] = virt_.byte_back(n - i);
        }
#if NCTR_CONTROL_FEATURES
        if (n >= 2 && cls == NctrByteClass::TypeControl) {
            work_[pos_ - n] = last_type_control_ == 255 ? 0 : (uint8_t)(last_type_control_ + 1);
        } else if (n >= 2 && cls == NctrByteClass::LengthControl) {
            work_[pos_ - n] = last_len_control_ == 255 ? 0 : (uint8_t)(last_len_control_ + 1);
        } else if (n >= 2 && cls == NctrByteClass::DistanceControl) {
            work_[pos_ - n] = current_len_control_ == 255 ? 0 : (uint8_t)(current_len_control_ + 1);
            if (n >= 3) work_[pos_ - n + 1] = last_dist_control_ == 255 ? 0 : (uint8_t)(last_dist_control_ + 1);
            if (n >= 4) {
                auto bits32 = [](uint64_t x) {
                    unsigned b = 0;
                    while (x) { ++b; x >>= 1; }
                    return b;
                };
                uint64_t md = std::min<uint64_t>(member_rel_pos_, 32768);
                uint64_t rem = std::min<uint64_t>(member_expected_size_, 32768);
                work_[pos_ - n + 2] = (uint8_t)((bits32(md) << 4) | std::min<unsigned>(bits32(rem), 15));
            }
        }
#endif
#if NCTR_VIRT_CONTROL_SALT
        if (n) {
            if (cls == NctrByteClass::TypeControl) work_[pos_ - 1] ^= 0x5a;
            else if (cls == NctrByteClass::LengthControl) work_[pos_ - 1] ^= 0xa5;
            else if (cls == NctrByteClass::DistanceControl) work_[pos_ - 1] ^= 0xc3;
            else if (cls == NctrByteClass::TokenControl) work_[pos_ - 1] ^= 0x5a;
        }
#endif
        return n;
    }

    uint8_t *work_;
    size_t work_size_;
    bool use_virtual_;
    size_t pos_ = 0;
    NctrVirtualHistory virt_;
    uint32_t current_row_stride_ = 0;
    uint64_t member_rel_pos_ = 0;
    uint64_t member_expected_size_ = 0;
    uint8_t last_type_control_ = 255;
    uint8_t last_len_control_ = 255;
    uint8_t last_dist_control_ = 255;
    uint8_t current_len_control_ = 255;
    Predictor pred_;
    RangeDecoder dec_;
};

static inline void nctr_emit_byte(NctrEncoderIo &io, uint8_t b, NctrByteClass cls) {
    (void)io.transfer(b, cls);
}

static inline void nctr_emit_uv(NctrEncoderIo &io, uint64_t v, NctrByteClass cls) {
    while (v >= 128) {
        nctr_emit_byte(io, (uint8_t)((v & 0x7f) | 0x80), cls);
        v >>= 7;
    }
    nctr_emit_byte(io, (uint8_t)v, cls);
}

static inline uint8_t nctr_read_byte(NctrDecoderIo &io, NctrByteClass cls) {
    return io.transfer(0, cls);
}

static inline uint64_t nctr_read_uv(NctrDecoderIo &io, NctrByteClass cls) {
    uint64_t v = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 10; ++i) {
        uint8_t b = nctr_read_byte(io, cls);
        if (shift == 63 && (b & 0x7e)) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR varint overflow");
        v |= (uint64_t)(b & 0x7f) << shift;
        if ((b & 0x80) == 0) return v;
        shift += 7;
    }
    throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR varint too long");
}


static inline void nctr_scan_zlib_tree_ops(const std::vector<uint8_t> &lengths, size_t first, size_t count,
                                           std::vector<nctr::DynamicOp> &out) {
    int prevlen = -1;
    int run = 0;
    int max_count = 7;
    int min_count = 4;
    auto at = [&](size_t i) -> int {
        return i < first + count ? (int)lengths[i] : 0xffff;
    };
    int nextlen = at(first);
    if (nextlen == 0) { max_count = 138; min_count = 3; }
    for (size_t n = 0; n < count; ++n) {
        int curlen = nextlen;
        nextlen = at(first + n + 1);
        ++run;
        if (run < max_count && curlen == nextlen) continue;
        if (run < min_count) {
            for (int i = 0; i < run; ++i) out.push_back({(uint8_t)curlen, 0});
        } else if (curlen != 0) {
            if (curlen != prevlen) {
                out.push_back({(uint8_t)curlen, 0});
                --run;
            }
            out.push_back({16, (uint8_t)(run - 3)});
        } else if (run <= 10) {
            out.push_back({17, (uint8_t)(run - 3)});
        } else {
            out.push_back({18, (uint8_t)(run - 11)});
        }
        run = 0;
        prevlen = curlen;
        if (nextlen == 0) { max_count = 138; min_count = 3; }
        else if (curlen == nextlen) { max_count = 6; min_count = 3; }
        else { max_count = 7; min_count = 4; }
    }
}

static inline std::vector<nctr::DynamicOp> nctr_canonical_zlib_ops(const std::vector<uint8_t> &expanded,
                                                                    uint16_t hlit, uint8_t hdist) {
    std::vector<nctr::DynamicOp> out;
    nctr_scan_zlib_tree_ops(expanded, 0, hlit, out);
    nctr_scan_zlib_tree_ops(expanded, hlit, hdist, out);
    return out;
}


static inline void nctr_length_to_symbol(uint16_t length, bool alias284, uint16_t &sym, uint8_t &extra) {
    if (length == 258 && !alias284) {
        sym = 285;
        extra = 0;
        return;
    }
    for (int i = 0; i < 28; ++i) {
        uint32_t base = nctr::LEN_BASE[i];
        uint32_t width = nctr::LEN_EXTRA[i] ? (1u << nctr::LEN_EXTRA[i]) : 1u;
        if ((uint32_t)length >= base && (uint32_t)length < base + width) {
            sym = (uint16_t)(257 + i);
            extra = (uint8_t)((uint32_t)length - base);
            return;
        }
    }
    sym = 285;
    extra = 0;
}

static void nctr_encode_logical_events(NctrEncoderIo &io, const std::vector<nctr::ZipMember> &members, bool direct_extra_bits) {
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'X', '0', '0', '8'};
    for (uint8_t b : magic) nctr_emit_byte(io, b, NctrByteClass::Metadata);
    nctr_emit_uv(io, members.size(), NctrByteClass::Metadata);
    std::vector<size_t> extended_indices;
    for (size_t i = 0; i < members.size(); ++i) {
        std::vector<nctr::DeflateFragment> frags = nctr::effective_fragments(members[i]);
        bool simple_single = members[i].png_row_bytes == 0 && frags.size() == 1 &&
                             frags[0].outer_offset == members[i].data_start &&
                             frags[0].size == members[i].compressed_size;
        if (!simple_single) extended_indices.push_back(i);
    }
    nctr_emit_uv(io, extended_indices.size(), NctrByteClass::Metadata);
    for (size_t idx : extended_indices) {
        const nctr::ZipMember &m = members[idx];
        if (!nctr::validate_member_fragments(m)) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid NCTR member fragment map");
        nctr_emit_uv(io, idx, NctrByteClass::Metadata);
        nctr_emit_uv(io, (uint64_t)m.container, NctrByteClass::Metadata);
        nctr_emit_uv(io, m.png_row_bytes, NctrByteClass::Metadata);
        std::vector<nctr::DeflateFragment> frags = nctr::effective_fragments(m);
        nctr_emit_uv(io, frags.size(), NctrByteClass::Metadata);
        size_t previous_fragment_offset = m.data_start;
        for (const nctr::DeflateFragment &f : frags) {
            if (f.outer_offset < previous_fragment_offset) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR fragments are not in scan order");
            nctr_emit_uv(io, f.outer_offset - previous_fragment_offset, NctrByteClass::Metadata);
            nctr_emit_uv(io, f.size, NctrByteClass::Metadata);
            previous_fragment_offset = f.outer_offset;
        }
    }
    nctr::BitWriter trailing_writer;
    nctr::BitWriter stored_pad_writer;
    size_t previous_start = 0;
    for (size_t mi = 0; mi < members.size(); ++mi) {
        const nctr::ZipMember &m = members[mi];
        if (mi == 0) nctr_emit_uv(io, m.data_start, NctrByteClass::Metadata);
        else {
            if (m.data_start < previous_start) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR members are not in scan order");
            nctr_emit_uv(io, m.data_start - previous_start, NctrByteClass::Metadata);
        }
        previous_start = m.data_start;
        nctr_emit_uv(io, m.compressed_size, NctrByteClass::Metadata);
        nctr_emit_uv(io, m.uncompressed_size, NctrByteClass::Metadata);
        io.begin_member(m.png_row_bytes, m.uncompressed_size);
        nctr_emit_uv(io, m.parse.blocks.size(), NctrByteClass::Metadata);
        nctr_emit_uv(io, m.parse.trailing_bits.size(), NctrByteClass::Metadata);
        trailing_writer.write_bit_list(m.parse.trailing_bits);
        for (const nctr::Block &b : m.parse.blocks) {
            nctr_emit_uv(io, ((uint64_t)b.btype << 1) | b.bfinal, NctrByteClass::Metadata);
            if (b.btype == 0) {
                nctr_emit_uv(io, b.stored_pad_bits.size(), NctrByteClass::Metadata);
                nctr_emit_uv(io, b.stored_len, NctrByteClass::Metadata);
                nctr_emit_uv(io, b.stored_nlen, NctrByteClass::Metadata);
                stored_pad_writer.write_bit_list(b.stored_pad_bits);
                for (uint8_t x : b.stored_data) nctr_emit_byte(io, x, NctrByteClass::StoredOutput);
                continue;
            }
            if (b.btype == 2) {
                const nctr::DynamicHeader &h = b.dynamic_header;
                nctr_emit_uv(io, h.hlit, NctrByteClass::Metadata);
                nctr_emit_uv(io, h.hdist, NctrByteClass::Metadata);
                nctr_emit_uv(io, h.hclen, NctrByteClass::Metadata);
                for (uint8_t x : h.clen_lengths) nctr_emit_byte(io, x, NctrByteClass::Metadata);
                std::vector<uint8_t> expanded = nctr::expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
                std::vector<nctr::DynamicOp> canon = nctr_canonical_zlib_ops(expanded, h.hlit, h.hdist);
                bool is_canon = canon.size() == h.ops.size();
                if (is_canon) {
                    for (size_t ci = 0; ci < canon.size(); ++ci) {
                        if (canon[ci].sym != h.ops[ci].sym || canon[ci].extra != h.ops[ci].extra) is_canon = false;
                    }
                }
                nctr_emit_byte(io, is_canon ? 1 : 0, NctrByteClass::Metadata);
                if (is_canon) {
                    for (uint8_t x : expanded) nctr_emit_byte(io, x, NctrByteClass::Metadata);
                } else {
                    nctr_emit_uv(io, h.ops.size(), NctrByteClass::Metadata);
                    for (const nctr::DynamicOp &op : h.ops) {
                        nctr_emit_byte(io, op.sym, NctrByteClass::Metadata);
                        nctr_emit_byte(io, op.extra, NctrByteClass::Metadata);
                    }
                }
            }
            for (const nctr::Token &t : b.tokens) {
                if (t.kind == nctr::TokenKind::Literal) {
                    nctr_emit_byte(io, 0, NctrByteClass::TypeControl);
                    nctr_emit_byte(io, t.literal, NctrByteClass::LiteralOutput);
                } else if (t.kind == nctr::TokenKind::EndOfBlock) {
                    nctr_emit_byte(io, 2, NctrByteClass::TypeControl);
                } else {
                    nctr_emit_byte(io, 1, NctrByteClass::TypeControl);
                    uint8_t li = (uint8_t)(t.len_sym - 257);
                    bool alias284 = (t.length == 258 && t.len_sym == 284 && t.len_extra == 31);
                    nctr_emit_byte(io, (uint8_t)(t.length - 3), NctrByteClass::LengthControl);
                    if (t.length == 258) nctr_emit_byte(io, alias284 ? 1 : 0, NctrByteClass::ExtraBits);
                    nctr_emit_byte(io, t.dist_sym, NctrByteClass::DistanceControl);
                    if (direct_extra_bits) {
                        io.transfer_bits(t.dist_extra, nctr::DIST_EXTRA[t.dist_sym]);
                    } else {
                        nctr_emit_uv(io, t.dist_extra, NctrByteClass::ExtraBits);
                    }
                    uint32_t len = (uint32_t)nctr::LEN_BASE[li] + t.len_extra;
                    uint32_t dist = (uint32_t)nctr::DIST_BASE[t.dist_sym] + t.dist_extra;
                    io.complete_match(len, dist);
                }
            }
        }
        io.end_member();
    }
    for (uint8_t b : trailing_writer.to_bytes()) nctr_emit_byte(io, b, NctrByteClass::PackedBits);
    for (uint8_t b : stored_pad_writer.to_bytes()) nctr_emit_byte(io, b, NctrByteClass::PackedBits);
}

static std::vector<nctr::ZipMember> nctr_decode_logical_events(NctrDecoderIo &io, bool direct_extra_bits) {
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'X', '0', '0', '8'};
    for (int i = 0; i < 8; ++i) {
        if (nctr_read_byte(io, NctrByteClass::Metadata) != (uint8_t)magic[i]) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "bad NCTR logical magic");
        }
    }
    uint64_t nmembers = nctr_read_uv(io, NctrByteClass::Metadata);
    if (nmembers > 100000) throw nctr::Error(nctr::ErrorKind::Resource, "too many NCTR members");
    std::vector<nctr::ZipMember> members;
    members.reserve((size_t)nmembers);
    std::vector<nctr::ContainerKind> extension_kind((size_t)nmembers, nctr::ContainerKind::Zip);
    std::vector<uint32_t> extension_rows((size_t)nmembers, 0);
    std::vector<std::vector<nctr::DeflateFragment>> extension_fragments((size_t)nmembers);
    uint64_t nextended = nctr_read_uv(io, NctrByteClass::Metadata);
    if (nextended > nmembers) throw nctr::Error(nctr::ErrorKind::Invalid, "too many NCTR member extensions");
    for (uint64_t ei = 0; ei < nextended; ++ei) {
        uint64_t idx = nctr_read_uv(io, NctrByteClass::Metadata);
        if (idx >= nmembers) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member extension index out of range");
        uint64_t kind = nctr_read_uv(io, NctrByteClass::Metadata);
        if (kind > 3) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized container kind");
        uint64_t row_bytes = nctr_read_uv(io, NctrByteClass::Metadata);
        if (row_bytes > 0xffffffffull) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized PNG row stride");
        uint64_t nfrag = nctr_read_uv(io, NctrByteClass::Metadata);
        if (nfrag == 0 || nfrag > 1024 * 1024) throw nctr::Error(nctr::ErrorKind::Resource, "unreasonable NCTR fragment count");
        extension_kind[(size_t)idx] = (nctr::ContainerKind)kind;
        extension_rows[(size_t)idx] = (uint32_t)row_bytes;
        for (uint64_t fi = 0; fi < nfrag; ++fi) {
            uint64_t fdelta = nctr_read_uv(io, NctrByteClass::Metadata);
            uint64_t fsize = nctr_read_uv(io, NctrByteClass::Metadata);
            if (fdelta > std::numeric_limits<size_t>::max() || fsize > std::numeric_limits<size_t>::max()) {
                throw nctr::Error(nctr::ErrorKind::Resource, "NCTR fragment metadata overflow");
            }
            extension_fragments[(size_t)idx].push_back({(size_t)fdelta, (size_t)fsize});
        }
    }
    uint64_t total_trailing_bits = 0;
    uint64_t total_stored_pad_bits = 0;
    size_t current_start = 0;
    for (uint64_t mi = 0; mi < nmembers; ++mi) {
        uint64_t delta = nctr_read_uv(io, NctrByteClass::Metadata);
        if (mi == 0) current_start = (size_t)delta;
        else {
            if (delta > std::numeric_limits<size_t>::max() - current_start) throw nctr::Error(nctr::ErrorKind::Resource, "member offset overflow");
            current_start += (size_t)delta;
        }
        nctr::ZipMember m;
        m.data_start = current_start;
        m.compressed_size = (size_t)nctr_read_uv(io, NctrByteClass::Metadata);
        m.uncompressed_size = (size_t)nctr_read_uv(io, NctrByteClass::Metadata);
        m.container = extension_kind[(size_t)mi];
        m.png_row_bytes = extension_rows[(size_t)mi];
        size_t fragment_offset = m.data_start;
        for (const nctr::DeflateFragment &stored : extension_fragments[(size_t)mi]) {
            if (stored.outer_offset > std::numeric_limits<size_t>::max() - fragment_offset ||
                stored.size > std::numeric_limits<size_t>::max() - fragment_offset) {
                throw nctr::Error(nctr::ErrorKind::Resource, "NCTR fragment offset overflow");
            }
            fragment_offset += stored.outer_offset;
            m.fragments.push_back({fragment_offset, stored.size});
        }
        if (!nctr::validate_member_fragments(m)) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized NCTR fragment map");
        io.begin_member(m.png_row_bytes, m.uncompressed_size);
        uint64_t nblocks = nctr_read_uv(io, NctrByteClass::Metadata);
        uint64_t trailing_count = nctr_read_uv(io, NctrByteClass::Metadata);
        if (nblocks > 1024 * 1024 || trailing_count > 7) throw nctr::Error(nctr::ErrorKind::Resource, "unreasonable NCTR block/trailing count");
        total_trailing_bits += trailing_count;
        for (uint64_t bi = 0; bi < nblocks; ++bi) {
            uint64_t typefinal = nctr_read_uv(io, NctrByteClass::Metadata);
            nctr::Block b;
            b.bfinal = (uint8_t)(typefinal & 1);
            b.btype = (uint8_t)(typefinal >> 1);
            if (b.btype > 2) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized block type");
            if (b.btype == 0) {
                uint64_t padn = nctr_read_uv(io, NctrByteClass::Metadata);
                uint64_t len = nctr_read_uv(io, NctrByteClass::Metadata);
                uint64_t nlen = nctr_read_uv(io, NctrByteClass::Metadata);
                if (padn > 7 || len > 65535 || nlen > 65535) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized stored block");
                b.stored_len = (uint16_t)len;
                b.stored_nlen = (uint16_t)nlen;
                total_stored_pad_bits += padn;
                b.stored_pad_bits.assign((size_t)padn, 0);
                b.stored_data.reserve((size_t)len);
                for (uint64_t i = 0; i < len; ++i) b.stored_data.push_back(nctr_read_byte(io, NctrByteClass::StoredOutput));
            } else {
                if (b.btype == 2) {
                    nctr::DynamicHeader h;
                    h.hlit = (uint16_t)nctr_read_uv(io, NctrByteClass::Metadata);
                    h.hdist = (uint8_t)nctr_read_uv(io, NctrByteClass::Metadata);
                    h.hclen = (uint8_t)nctr_read_uv(io, NctrByteClass::Metadata);
                    if (h.hlit < 257 || h.hlit > 288 || h.hdist < 1 || h.hdist > 32 || h.hclen < 4 || h.hclen > 19) {
                        throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized dynamic header counts");
                    }
                    for (int i = 0; i < 19; ++i) h.clen_lengths[i] = nctr_read_byte(io, NctrByteClass::Metadata);
                    uint8_t is_canon = nctr_read_byte(io, NctrByteClass::Metadata);
                    std::vector<uint8_t> expanded;
                    if (is_canon == 1) {
                        expanded.reserve((size_t)h.hlit + h.hdist);
                        for (size_t ei = 0; ei < (size_t)h.hlit + h.hdist; ++ei) {
                            uint8_t x = nctr_read_byte(io, NctrByteClass::Metadata);
                            if (x > 15) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized expanded code length");
                            expanded.push_back(x);
                        }
                        h.ops = nctr_canonical_zlib_ops(expanded, h.hlit, h.hdist);
                    } else if (is_canon == 0) {
                        uint64_t nops = nctr_read_uv(io, NctrByteClass::Metadata);
                        if (nops > 4 * 1024 * 1024) throw nctr::Error(nctr::ErrorKind::Resource, "too many serialized dynamic ops");
                        for (uint64_t oi = 0; oi < nops; ++oi) {
                            nctr::DynamicOp op;
                            op.sym = nctr_read_byte(io, NctrByteClass::Metadata);
                            op.extra = nctr_read_byte(io, NctrByteClass::Metadata);
                            if (op.sym > 18) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized dynamic op");
                            h.ops.push_back(op);
                        }
                        expanded = nctr::expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
                    } else {
                        throw nctr::Error(nctr::ErrorKind::Invalid, "invalid dynamic canonical flag");
                    }
                    h.litlen_lengths.assign(expanded.begin(), expanded.begin() + h.hlit);
                    h.litlen_lengths.resize(288, 0);
                    h.dist_lengths.assign(expanded.begin() + h.hlit, expanded.end());
                    h.dist_lengths.resize(32, 0);
                    nctr::validate_dynamic_tree_policy(h.litlen_lengths, h.dist_lengths);
                    b.has_dynamic = true;
                    b.dynamic_header = std::move(h);
                }
                bool got_eob = false;
                uint64_t ntok = 0;
                while (!got_eob) {
                    if (++ntok > 32ull * 1024ull * 1024ull) throw nctr::Error(nctr::ErrorKind::Resource, "too many serialized tokens");
                    uint8_t type = nctr_read_byte(io, NctrByteClass::TypeControl);
                    nctr::Token t;
                    if (type == 0) {
                        t.kind = nctr::TokenKind::Literal;
                        t.literal = nctr_read_byte(io, NctrByteClass::LiteralOutput);
                    } else if (type == 2) {
                        t.kind = nctr::TokenKind::EndOfBlock;
                        got_eob = true;
                    } else if (type == 1) {
                        t.kind = nctr::TokenKind::Match;
                        uint8_t lcode = nctr_read_byte(io, NctrByteClass::LengthControl);
                        bool alias284 = false;
                        if (lcode == 255) {
                            uint8_t rep = nctr_read_byte(io, NctrByteClass::ExtraBits);
                            if (rep > 1) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid length-258 representation flag");
                            alias284 = rep != 0;
                        }
                        uint8_t lex = 0;
                        nctr_length_to_symbol((uint16_t)((uint32_t)lcode + 3), alias284, t.len_sym, lex);
                        uint8_t li = (uint8_t)(t.len_sym - 257);
                        uint64_t le = lex;
                        unsigned lw = nctr::LEN_EXTRA[li];
                        (void)lw;
                        uint8_t ds = nctr_read_byte(io, NctrByteClass::DistanceControl);
                        if (ds > 29) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized distance symbol");
                        unsigned dw = nctr::DIST_EXTRA[ds];
                        uint64_t de = direct_extra_bits ? io.transfer_bits(dw) : nctr_read_uv(io, NctrByteClass::ExtraBits);
                        if (le >= (lw ? (1ull << lw) : 1ull) || de >= (dw ? (1ull << dw) : 1ull)) {
                            throw nctr::Error(nctr::ErrorKind::Invalid, "serialized extra value exceeds exact bit width");
                        }
                        t.len_extra = (uint8_t)le;
                        t.dist_sym = ds;
                        t.dist_extra = (uint16_t)de;
                        t.length = (uint16_t)((uint32_t)nctr::LEN_BASE[li] + le);
                        t.distance = (uint16_t)((uint32_t)nctr::DIST_BASE[ds] + de);
                        io.complete_match(t.length, t.distance);
                    } else {
                        throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized token type");
                    }
                    b.tokens.push_back(t);
                }
            }
            m.parse.blocks.push_back(std::move(b));
        }
        io.end_member();
        m.parse.trailing_bits.assign((size_t)trailing_count, 0);
        members.push_back(std::move(m));
    }

    size_t trailing_bytes = (size_t)((total_trailing_bits + 7) / 8);
    size_t stored_bytes = (size_t)((total_stored_pad_bits + 7) / 8);
    std::vector<uint8_t> trailing_packed(trailing_bytes);
    for (uint8_t &b : trailing_packed) b = nctr_read_byte(io, NctrByteClass::PackedBits);
    std::vector<uint8_t> stored_packed(stored_bytes);
    for (uint8_t &b : stored_packed) b = nctr_read_byte(io, NctrByteClass::PackedBits);

    size_t bit_cursor = 0;
    for (nctr::ZipMember &m : members) {
        size_t n = m.parse.trailing_bits.size();
        for (size_t i = 0; i < n; ++i) {
            size_t bit_index = bit_cursor + i;
            m.parse.trailing_bits[i] = (uint8_t)((trailing_packed[bit_index >> 3] >> (bit_index & 7)) & 1);
        }
        bit_cursor += n;
    }
    bit_cursor = 0;
    for (nctr::ZipMember &m : members) {
        for (nctr::Block &b : m.parse.blocks) {
            if (b.btype != 0) continue;
            size_t n = b.stored_pad_bits.size();
            for (size_t i = 0; i < n; ++i) {
                size_t bit_index = bit_cursor + i;
                b.stored_pad_bits[i] = (uint8_t)((stored_packed[bit_index >> 3] >> (bit_index & 7)) & 1);
            }
            bit_cursor += n;
        }
    }
    for (nctr::ZipMember &m : members) {
        nctr::finalize_output_stats(m.parse);
        if (m.parse.output_size != m.uncompressed_size) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member uncompressed size mismatch");
        if (!nctr::validate_member_fragments(m)) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid final NCTR fragment map");
        m.parse.compressed_size = m.compressed_size;
    }
    return members;
}

static std::vector<uint8_t> compress_nctr_semantic(const std::vector<uint8_t> &residual,
                                                   const std::vector<uint8_t> &logical,
                                                   const std::vector<nctr::ZipMember> &members,
                                                   int level, bool use_virtual, bool direct_extra_bits,
                                                   uint64_t &semantic_stream_size) {
    size_t capacity = residual.size() + logical.size() + 1024 * 1024;
    std::vector<uint8_t> work(capacity, 0);
    std::vector<uint8_t> payload;
    payload.reserve(capacity / 3 + 64);
    NctrEncoderIo io(work.data(), work.size(), level, use_virtual, payload);
    for (uint8_t b : residual) nctr_emit_byte(io, b, NctrByteClass::Residual);
    nctr_encode_logical_events(io, members, direct_extra_bits);
    io.finish();
    semantic_stream_size = io.pos();
    return payload;
}

static std::vector<uint8_t> decompress_nctr_semantic(const uint8_t *payload, size_t payload_size,
                                                     uint64_t stream_size, uint64_t residual_len,
                                                     size_t raw_size, int level, bool use_virtual, bool direct_extra_bits) {
    if (residual_len > stream_size || stream_size > UINT32_MAX) {
        throw nctr::Error(nctr::ErrorKind::Invalid, "bad NCTR stream geometry");
    }
    std::vector<uint8_t> work((size_t)stream_size, 0);
    NctrDecoderIo io(work.data(), work.size(), level, use_virtual, payload, payload_size);
    std::vector<uint8_t> residual;
    residual.reserve((size_t)residual_len);
    for (uint64_t i = 0; i < residual_len; ++i) residual.push_back(io.transfer(0, NctrByteClass::Residual));
    std::vector<nctr::ZipMember> members = nctr_decode_logical_events(io, direct_extra_bits);
    if (io.pos() != stream_size) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR semantic decoder length mismatch");
    return nctr::reconstruct_outer_bytes(residual.data(), residual.size(), raw_size, members);
}


} // namespace nctrvirt



// Container glue for the causal semantic NCTR coder ported from the fusion
// implementation.  The payload is self-describing and independently validated;
// if anything is outside the conservative subset the caller falls back to the
// split-lane representation or ordinary CM.
static std::vector<uint8_t> compress_nctr_virtual_block(const uint8_t *in, uint32_t len, int level) {
    try {
        nctr::ParseOptions nctr_opt;
        nctr_opt.enable_gif_pixel_transform = false;
        nctr::ZipScanResult scan = nctr::scan_universal_deflate_members(in, len, nctr_opt);
        if (scan.members.empty() || scan.deflate_bytes < len / 8) return {};
        std::vector<uint8_t> residual = nctr::excise_deflate_residual(in, len, scan.members);
        std::vector<uint8_t> logical = nctr::serialize_nctr_logical(scan.members);
        uint64_t semantic_stream_size = 0;
        constexpr bool use_virtual = true;
        constexpr bool direct_extra_bits = false;
        std::vector<uint8_t> payload = nctrvirt::compress_nctr_semantic(
            residual, logical, scan.members, level, use_virtual, direct_extra_bits,
            semantic_stream_size);
        if (payload.empty()) return {};

        static constexpr char magic[8] = {'N','C','T','R','V','T','0','1'};
        std::vector<uint8_t> out;
        out.reserve(16 + payload.size());
        out.insert(out.end(), magic, magic + 8);
        write_varint(out, semantic_stream_size);
        write_varint(out, (uint32_t)residual.size());
        write_varint(out, 2u); // virtual causal contexts + entropy-coded extra varints
        out.insert(out.end(), payload.begin(), payload.end());

        (void)in;
        (void)len;
        return out;
    } catch (...) { return {}; }
}

static bool decompress_nctr_virtual_block(const uint8_t *in, size_t in_len,
                                          uint8_t *out, uint32_t raw_len, int level) {
    try {
        static constexpr char magic[8] = {'N','C','T','R','V','T','0','1'};
        if (in_len < 12 || std::memcmp(in, magic, 8) != 0) return false;
        size_t off = 8;
        uint64_t stream_size = 0, residual_len = 0, mode = 0;
        if (!read_uv64(in, in_len, off, stream_size) ||
            !read_uv64(in, in_len, off, residual_len) ||
            !read_uv64(in, in_len, off, mode) || mode != 2 || off > in_len) return false;
        std::vector<uint8_t> rec = nctrvirt::decompress_nctr_semantic(
            in + off, in_len - off, stream_size, residual_len,
            raw_len, level, true, false);
        if (rec.size() != raw_len) return false;
        std::memcpy(out, rec.data(), raw_len);
        return true;
    } catch (...) { return false; }
}

static bool nctr_compress_lane(unsigned lane_id, const std::vector<uint8_t> &raw, int level,
                               std::vector<uint8_t> &comp, uint8_t &codec) {
    if (raw.empty()) {
        comp.clear();
        codec = 0;
        return true;
    }
    if (raw.size() > UINT32_MAX) return false;
    comp = raw;
    codec = 0;
    size_t best = raw.size();

    if (raw.size() >= 32) {
        if (lane_id == NCTR_L_LIT) {
            std::vector<uint8_t> x = nctr_lzbit_compress(raw);
            if (!x.empty() && x.size() < best) {
                comp = std::move(x);
                codec = 2;
                best = comp.size();
            }
        }
        if (lane_id == NCTR_L_LENSYM || lane_id == NCTR_L_DISTSYM) {
            std::vector<uint8_t> x;
            nctr_sym5_encode(raw.data(), raw.size(), x);
            if (x.size() < best) {
                comp = std::move(x);
                codec = 3;
                best = comp.size();
            }
        }
        if (lane_id == NCTR_L_CTRL || lane_id == NCTR_L_LITRUN || lane_id == NCTR_L_CLSYM) {
            std::vector<uint8_t> x;
            nctr_abit_encode(raw.data(), raw.size(), x);
            if (x.size() < best) {
                comp = std::move(x);
                codec = 4;
                best = comp.size();
            }
        }
        std::vector<uint8_t> cm = compress_block(raw.data(), (uint32_t)raw.size(), level, nullptr, 0, 7, 7);
        if (cm.size() < best) {
            comp = std::move(cm);
            codec = 1;
        }
    }
    return true;
}

static bool nctr_decompress_lane(const uint8_t *in, size_t in_len, uint8_t codec,
                                 std::vector<uint8_t> &raw, uint32_t raw_len, int level) {
    raw.assign(raw_len, 0);
    if (codec == 0) {
        if (in_len != raw_len) return false;
        if (raw_len) std::memcpy(raw.data(), in, raw_len);
        return true;
    }
    if (codec == 1) {
        return decompress_block(in, in_len, raw.data(), raw_len, level, nullptr, 0, 7, 7);
    }
    if (codec == 2) return nctr_lzbit_decompress(in, in_len, raw.data(), raw_len);
    if (codec == 3) return nctr_sym5_decode(in, in_len, raw.data(), raw_len);
    if (codec == 4) return nctr_abit_decode(in, in_len, raw.data(), raw_len);
    return false;
}

static std::vector<uint8_t> compress_nctr_block(const uint8_t *in, uint32_t len, int level) {
    try {
        nctr::ParseOptions nctr_opt;
        nctr_opt.enable_gif_pixel_transform = false;
        nctr::ZipScanResult scan = nctr::scan_universal_deflate_members(in, len, nctr_opt);
        if (scan.members.empty() || scan.deflate_bytes < len/8) return {};
        std::vector<uint8_t> residual = nctr::excise_deflate_residual(in, len, scan.members);
        NctrLaneSet lanes;
        if (!nctr_build_split_streams(scan.members, residual, lanes)) return {};

        // Validate the causal transform before paying for entropy coding.  This
        // makes fallback behavior deterministic for unusual but valid container
        // members whose representation is outside the conservative split subset.
        std::vector<nctr::ZipMember> check;
        if (!nctr_rebuild_split_streams(lanes, check)) return {};
        std::vector<uint8_t> rec = nctr::reconstruct_outer_bytes(residual.data(), residual.size(), len, check);
        if (rec.size() != len || std::memcmp(rec.data(), in, len) != 0) return {};

        // Prefer the causal semantic representation when it validates.  It is
        // consistently stronger on real DEFLATE streams, and trying it first
        // avoids paying for the older split-lane entropy coders on that common
        // path.  The split representation remains the fallback for unusual
        // members outside the semantic subset.
        std::vector<uint8_t> virt_first = compress_nctr_virtual_block(in, len, level);
        if (!virt_first.empty()) return virt_first;

        std::array<std::vector<uint8_t>, NCTR_L_COUNT> comp;
        std::array<uint8_t, NCTR_L_COUNT> codecs{};
        uint32_t mask = 0;
        size_t total = 8 + 5;
        for (unsigned i = 0; i < NCTR_L_COUNT; ++i) {
            if (lanes[i].empty()) continue;
            mask |= 1u << i;
            if (!nctr_compress_lane(i, lanes[i], level, comp[i], codecs[i])) return {};
            total += 10 + comp[i].size();
        }
        if (total + 4 >= len) return {};

        static constexpr char magic[8] = {'N','C','T','R','S','P','0','1'};
        std::vector<uint8_t> out;
        out.reserve(total);
        out.insert(out.end(), magic, magic + 8);
        write_varint(out, mask);
        for (unsigned i = 0; i < NCTR_L_COUNT; ++i) {
            if (!(mask & (1u << i))) continue;
            write_varint(out, (uint32_t)lanes[i].size());
            write_varint(out, (uint32_t)comp[i].size());
            out.push_back(codecs[i]);
        }
        for (unsigned i = 0; i < NCTR_L_COUNT; ++i) {
            if (!(mask & (1u << i))) continue;
            out.insert(out.end(), comp[i].begin(), comp[i].end());
        }
        return out;
    } catch (...) { return {}; }
}

static bool decompress_nctr_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level) {
    try {
        static constexpr char vmagic[8] = {'N','C','T','R','V','T','0','1'};
        if (in_len >= 12 && std::memcmp(in, vmagic, 8) == 0) {
            return decompress_nctr_virtual_block(in, in_len, out, raw_len, level);
        }
        static constexpr char magic[8] = {'N','C','T','R','S','P','0','1'};
        if (in_len < 12 || std::memcmp(in, magic, 8) != 0) return false;
        size_t off = 8;
        uint32_t mask = 0;
        if (!read_varint(in, in_len, off, mask) || mask >= (1u << NCTR_L_COUNT)) return false;
        std::array<uint32_t, NCTR_L_COUNT> rawlens{};
        std::array<uint32_t, NCTR_L_COUNT> complens{};
        std::array<uint8_t, NCTR_L_COUNT> codecs{};
        size_t payload_bytes = 0;
        for (unsigned i = 0; i < NCTR_L_COUNT; ++i) {
            if (!(mask & (1u << i))) continue;
            if (!read_varint(in, in_len, off, rawlens[i]) ||
                !read_varint(in, in_len, off, complens[i]) || off >= in_len) return false;
            codecs[i] = in[off++];
            if (codecs[i] > 4) return false;
            payload_bytes += complens[i];
        }
        if (payload_bytes != in_len - off) return false;
        NctrLaneSet lanes;
        for (unsigned i = 0; i < NCTR_L_COUNT; ++i) {
            if (!(mask & (1u << i))) continue;
            lanes[i].assign(rawlens[i], 0);
            if (!nctr_decompress_lane(in + off, complens[i], codecs[i], lanes[i], rawlens[i], level)) return false;
            off += complens[i];
        }
        std::vector<nctr::ZipMember> members;
        if (!nctr_rebuild_split_streams(lanes, members)) return false;
        std::vector<uint8_t> rec = nctr::reconstruct_outer_bytes(
            lanes[NCTR_L_RESIDUAL].data(), lanes[NCTR_L_RESIDUAL].size(), raw_len, members);
        if (rec.size() != raw_len) return false;
        std::memcpy(out, rec.data(), raw_len);
        return true;
    } catch (...) { return false; }
}


static std::vector<uint8_t> compress_varrec_block(const uint8_t *in, uint32_t len, int level) {
    namespace vr = pipr_fusion::varrec;
    vr::Detected det = vr::detect(in, len);
    if (det.frames.empty()) return {};
    std::vector<uint8_t> xfm;
    if (!vr::build_transform(in, len, det, xfm) || xfm.empty() || xfm.size() > UINT32_MAX) return {};
    std::vector<uint8_t> cm = compress_block(xfm.data(), (uint32_t)xfm.size(), level, nullptr, 0, 7, 7);
    std::vector<uint8_t> out;
    out.reserve(cm.size() + 64 + det.ops.size() * 32);
    vr::serialize_header(out, det, (uint32_t)xfm.size());
    out.insert(out.end(), cm.begin(), cm.end());
    return out;
}

static bool decompress_varrec_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level) {
    namespace vr = pipr_fusion::varrec;
    vr::PayloadInfo info;
    if (!vr::parse_header(in, in_len, info) || info.header_len >= in_len) return false;
    const uint64_t max_xfm = (uint64_t)raw_len * 8 + 8192;
    if (info.xfm_len == 0 || (uint64_t)info.xfm_len > max_xfm) return false;
    std::vector<uint8_t> xfm(info.xfm_len);
    if (!decompress_block(in + info.header_len, in_len - info.header_len, xfm.data(), info.xfm_len,
                          level, nullptr, 0, 7, 7)) return false;
    return vr::inverse_transform(xfm.data(), xfm.size(), raw_len, info, out);
}

// Conservative structured-domain probe used before committing a serial warm
// seed.  CM seeding helps text-like data, but would needlessly force the seed
// prefix of U16/NCTR/record data through the slow byte mixer.  Detection
// here deliberately mirrors the cheap acceptance structure of the fast paths;
// actual block compression still performs the full size-based acceptance test.
static bool structured_block_probe(const uint8_t *in, uint32_t len) {
    if (len == 0) return true;
    bool same = true;
    for (uint32_t i = 1; i < len; ++i) if (in[i] != in[0]) { same = false; break; }
    if (same) return true;
    if (detect_u16_raster(in, len).ok) return true;
    if (sample_entropy(in, len) > 7.82) return true;
    if (len >= 8192 && (qrecord_fast_gate(in, len) || detect_columnar_records(in, len).stride)) return true;
    try {
        nctr::ParseOptions nctr_opt;
        nctr_opt.enable_gif_pixel_transform = false;
        nctr::ZipScanResult scan = nctr::scan_universal_deflate_members(in, len, nctr_opt);
        if (!scan.members.empty() && scan.deflate_bytes >= len / 8) return true;
    } catch (...) {}
    return false;
}

static EncodedBlock encode_block_auto(const uint8_t *in, uint32_t len, int level,
                                      const DynDict *dict, uint16_t cm_bits,
                                      int lr_shift, int apm_rate, bool raw_domain) {
    if (len==0) return {METHOD_STORE,{}};
    bool same=true;
    for(uint32_t i=1;i<len;++i) if(in[i]!=in[0]) {same=false;break;}
    if(same) return {METHOD_RLE,{in[0]}};
    std::vector<uint8_t> borderline_raster;
    std::vector<uint8_t> strong_raster;
    std::vector<uint8_t> u16_raster;
    std::vector<uint8_t> qr, col, nc, vr;
    uint8_t structured_method = 0;
    size_t structured_size = SIZE_MAX;
    if(raw_domain) {
        const pipr_raster2d::Detection rdet = pipr_raster2d::detect_raster(in, len);
        if (rdet.valid) {
            std::vector<uint8_t> rp;
            if (pipr_raster2d::compress_raster(in, len, rdet, rp) && !rp.empty()) {
                if ((uint64_t)rp.size() * 20u < (uint64_t)len * 13u) strong_raster = std::move(rp);
                else if (rp.size() < len) borderline_raster = std::move(rp);
            }
        }
        U16DetectResult det=detect_u16_raster(in,len);
        if(det.ok) {
            std::vector<uint8_t> r=compress_u16raster_block(in,len,det);
            if(!r.empty() && r.size()<len) u16_raster = std::move(r);
        }
        double h=sample_entropy(in,len);
        if(h>7.82 && strong_raster.empty() && u16_raster.empty()) return {METHOD_STORE,std::vector<uint8_t>(in,in+len)};
        if(len>=8192) {
            qr=compress_qrecord_block(in,len);
            const ColumnarDetect coldet=detect_columnar_records(in,len);
            if(coldet.stride) col=compress_columnar_block(in,len,coldet,level);
            const bool qr_ok=!qr.empty() && qr.size()*2<len;
            const bool col_ok=!col.empty() && col.size()*2<len;
            if(qr_ok && (!col_ok || qr.size()<=col.size())) {
                structured_method = METHOD_QRECORD;
                structured_size = qr.size();
            } else if(col_ok) {
                structured_method = METHOD_COLUMNAR;
                structured_size = col.size();
            }
        }
        nc=compress_nctr_block(in,len,level);
        vr=compress_varrec_block(in,len,level);
    }
    const bool vr_ok = !vr.empty() && vr.size()*2<len;
    const bool strong_u16 = !u16_raster.empty() && (uint64_t)u16_raster.size()*20u < (uint64_t)len*13u;
    const bool has_strong_candidate = !strong_raster.empty() || strong_u16 ||
                                      structured_method != 0 || !nc.empty() || vr_ok;
    std::vector<uint8_t> cm;
    uint8_t best_method = METHOD_CM;
    size_t best_size = SIZE_MAX;
    if (!has_strong_candidate) {
        cm = compress_block(in,len,level,dict,cm_bits,lr_shift,apm_rate);
        best_size = cm.size();
    }
    if(!borderline_raster.empty() && borderline_raster.size()<best_size) {
        best_method = METHOD_RASTER2D;
        best_size = borderline_raster.size();
    }
    if(!strong_raster.empty() && strong_raster.size()<best_size) {
        best_method = METHOD_RASTER2D;
        best_size = strong_raster.size();
    }
    if(!u16_raster.empty() && u16_raster.size()<best_size) {
        best_method = METHOD_U16RASTER;
        best_size = u16_raster.size();
    }
    if(structured_method && structured_size<best_size) {
        best_method = structured_method;
        best_size = structured_size;
    }
    if(!nc.empty() && nc.size()<best_size) {
        best_method = METHOD_NCTR;
        best_size = nc.size();
    }
    if(vr_ok && vr.size()<best_size) {
        best_method = METHOD_VARREC;
        best_size = vr.size();
    }
    if(best_method==METHOD_RASTER2D) {
        if(!strong_raster.empty() && (borderline_raster.empty() || strong_raster.size()<=borderline_raster.size()))
            return {METHOD_RASTER2D,std::move(strong_raster)};
        return {METHOD_RASTER2D,std::move(borderline_raster)};
    }
    if(best_method==METHOD_U16RASTER) return {METHOD_U16RASTER,std::move(u16_raster)};
    if(best_method==METHOD_QRECORD) return {METHOD_QRECORD,std::move(qr)};
    if(best_method==METHOD_COLUMNAR) return {METHOD_COLUMNAR,std::move(col)};
    if(best_method==METHOD_NCTR) return {METHOD_NCTR,std::move(nc)};
    if(best_method==METHOD_VARREC) return {METHOD_VARREC,std::move(vr)};
    return {METHOD_CM,std::move(cm)};
}
static bool decode_block_auto(uint8_t method,const uint8_t *in,size_t in_len,uint8_t *out,uint32_t raw_len,
                              int level,const DynDict *dict,uint16_t cm_bits,int lr_shift,int apm_rate) {
    if(method==METHOD_STORE) { if(in_len!=raw_len) return false; std::memcpy(out,in,raw_len); return true; }
    if(method==METHOD_RLE) { if(in_len!=1) return false; std::memset(out,in[0],raw_len); return true; }
    if(method==METHOD_U16RASTER) return decompress_u16raster_block(in,in_len,out,raw_len);
    if(method==METHOD_NCTR) return decompress_nctr_block(in,in_len,out,raw_len,level);
    if(method==METHOD_COLUMNAR) return decompress_columnar_block(in,in_len,out,raw_len,level);
    if(method==METHOD_QRECORD) return decompress_qrecord_block(in,in_len,out,raw_len);
    if(method==METHOD_RASTER2D) return pipr_raster2d::decompress_raster(in,in_len,out,raw_len);
    if(method==METHOD_VARREC) return decompress_varrec_block(in,in_len,out,raw_len,level);
    if(method!=METHOD_CM) return false;
    return decompress_block(in,in_len,out,raw_len,level,dict,cm_bits,lr_shift,apm_rate);
}


static EncodedBlock encode_block_auto_seeded(const uint8_t *seed, uint32_t seed_len,
                                             const uint8_t *in, uint32_t len, int level,
                                             const DynDict *dict, uint16_t cm_bits,
                                             int lr_shift, int apm_rate, bool raw_domain,
                                             const Predictor &seed_pred) {
    (void)dict; (void)cm_bits; (void)lr_shift; (void)apm_rate;
    if (len==0) return {METHOD_STORE,{}};
    bool same=true;
    for(uint32_t i=1;i<len;++i) if(in[i]!=in[0]) {same=false;break;}
    if(same) return {METHOD_RLE,{in[0]}};
    std::vector<uint8_t> borderline_raster;
    std::vector<uint8_t> strong_raster;
    std::vector<uint8_t> u16_raster;
    std::vector<uint8_t> qr, col, nc, vr;
    uint8_t structured_method = 0;
    size_t structured_size = SIZE_MAX;
    if(raw_domain) {
        const pipr_raster2d::Detection rdet = pipr_raster2d::detect_raster(in, len);
        if (rdet.valid) {
            std::vector<uint8_t> rp;
            if (pipr_raster2d::compress_raster(in, len, rdet, rp) && !rp.empty()) {
                if ((uint64_t)rp.size() * 20u < (uint64_t)len * 13u) strong_raster = std::move(rp);
                else if (rp.size() < len) borderline_raster = std::move(rp);
            }
        }
        U16DetectResult det=detect_u16_raster(in,len);
        if(det.ok) {
            std::vector<uint8_t> r=compress_u16raster_block(in,len,det);
            if(!r.empty() && r.size()<len) u16_raster = std::move(r);
        }
        double h=sample_entropy(in,len);
        if(h>7.82 && strong_raster.empty() && u16_raster.empty()) return {METHOD_STORE,std::vector<uint8_t>(in,in+len)};
        if(len>=8192) {
            qr=compress_qrecord_block(in,len);
            const ColumnarDetect coldet=detect_columnar_records(in,len);
            if(coldet.stride) col=compress_columnar_block(in,len,coldet,level);
            const bool qr_ok=!qr.empty() && qr.size()*2<len;
            const bool col_ok=!col.empty() && col.size()*2<len;
            if(qr_ok && (!col_ok || qr.size()<=col.size())) {
                structured_method = METHOD_QRECORD;
                structured_size = qr.size();
            } else if(col_ok) {
                structured_method = METHOD_COLUMNAR;
                structured_size = col.size();
            }
        }
        nc=compress_nctr_block(in,len,level);
        vr=compress_varrec_block(in,len,level);
    }
    const bool vr_ok = !vr.empty() && vr.size()*2<len;
    const bool strong_u16 = !u16_raster.empty() && (uint64_t)u16_raster.size()*20u < (uint64_t)len*13u;
    const bool has_strong_candidate = !strong_raster.empty() || strong_u16 ||
                                      structured_method != 0 || !nc.empty() || vr_ok;
    std::vector<uint8_t> cm;
    uint8_t best_method = METHOD_CM;
    size_t best_size = SIZE_MAX;
    if (!has_strong_candidate) {
        cm = compress_block_seeded(seed,seed_len,in,len,seed_pred);
        best_size = cm.size();
    }
    if(!borderline_raster.empty() && borderline_raster.size()<best_size) {
        best_method = METHOD_RASTER2D;
        best_size = borderline_raster.size();
    }
    if(!strong_raster.empty() && strong_raster.size()<best_size) {
        best_method = METHOD_RASTER2D;
        best_size = strong_raster.size();
    }
    if(!u16_raster.empty() && u16_raster.size()<best_size) {
        best_method = METHOD_U16RASTER;
        best_size = u16_raster.size();
    }
    if(structured_method && structured_size<best_size) {
        best_method = structured_method;
        best_size = structured_size;
    }
    if(!nc.empty() && nc.size()<best_size) {
        best_method = METHOD_NCTR;
        best_size = nc.size();
    }
    if(vr_ok && vr.size()<best_size) {
        best_method = METHOD_VARREC;
        best_size = vr.size();
    }
    if(best_method==METHOD_RASTER2D) {
        if(!strong_raster.empty() && (borderline_raster.empty() || strong_raster.size()<=borderline_raster.size()))
            return {METHOD_RASTER2D,std::move(strong_raster)};
        return {METHOD_RASTER2D,std::move(borderline_raster)};
    }
    if(best_method==METHOD_U16RASTER) return {METHOD_U16RASTER,std::move(u16_raster)};
    if(best_method==METHOD_QRECORD) return {METHOD_QRECORD,std::move(qr)};
    if(best_method==METHOD_COLUMNAR) return {METHOD_COLUMNAR,std::move(col)};
    if(best_method==METHOD_NCTR) return {METHOD_NCTR,std::move(nc)};
    if(best_method==METHOD_VARREC) return {METHOD_VARREC,std::move(vr)};
    return {METHOD_CM,std::move(cm)};
}

static std::vector<uint8_t> serialize_dict(const DynDict &d) {
    std::vector<uint8_t> buf;
    buf.reserve(4096);
    buf.push_back(d.has_esc ? 1 : 0);
    buf.push_back(d.esc_byte);
    buf.push_back((uint8_t)d.codes1.size());
    buf.push_back((uint8_t)d.p2);
    uint8_t mod_mask = 0;
    for (int m = 0; m < NUM_MODS; ++m) {
        if (!d.mod_prefixes[m].empty()) mod_mask |= (uint8_t)(1u << m);
    }
    buf.push_back(mod_mask);
    for (uint8_t c : d.codes1) buf.push_back(c);
    for (int m = 0; m < NUM_MODS; ++m) {
        for (uint8_t p : d.mod_prefixes[m]) buf.push_back(p);
    }
    write_varint(buf, (uint32_t)d.dict2.size());

    auto write_columnar = [&](const std::vector<std::string> &vec) {
        std::vector<uint8_t> lcps;
        std::vector<uint8_t> slens;
        std::vector<uint8_t> chars;
        lcps.reserve(vec.size());
        slens.reserve(vec.size());
        chars.reserve(vec.size() * 5);
        std::string prev;
        for (const auto &s : vec) {
            size_t lcp = 0;
            size_t m = std::min<size_t>({prev.size(), s.size(), 255});
            while (lcp < m && prev[lcp] == s[lcp]) ++lcp;
            lcps.push_back((uint8_t)lcp);
            write_varint(slens, (uint32_t)(s.size() - lcp));
            chars.insert(chars.end(), s.begin() + lcp, s.end());
            prev = s;
        }
        buf.insert(buf.end(), lcps.begin(), lcps.end());
        buf.insert(buf.end(), slens.begin(), slens.end());
        buf.insert(buf.end(), chars.begin(), chars.end());
    };
    write_columnar(d.dict1);
    write_columnar(d.dict2);
    return buf;
}

static bool deserialize_dict(const uint8_t *p, size_t len, DynDict &d) {
    if (len < 5) return false;
    size_t off = 0;
    d.active = true;
    d.has_esc = (p[off++] != 0);
    d.esc_byte = p[off++];
    uint8_t n1 = p[off++];
    uint8_t p2 = p[off++];
    uint8_t mod_mask = p[off++];
    d.p2 = p2;
    if (off + n1 > len) return false;
    d.codes1.assign(p + off, p + off + n1); off += n1;
    for (int m = 0; m < NUM_MODS; ++m) {
        d.mod_prefixes[m].clear();
        if (mod_mask & (1u << m)) {
            if (off + p2 > len) return false;
            d.mod_prefixes[m].assign(p + off, p + off + p2);
            off += p2;
        }
    }
    uint32_t n2 = 0;
    if (!read_varint(p, len, off, n2)) return false;
    if (n2 > (uint32_t)p2 * 256u) return false;

    auto read_columnar = [&](std::vector<std::string> &vec, size_t count) -> bool {
        vec.clear();
        vec.reserve(count);
        if (off + count > len) return false;
        const uint8_t *lcps = p + off;
        off += count;
        std::vector<uint32_t> slens(count);
        for (size_t i = 0; i < count; ++i) {
            if (!read_varint(p, len, off, slens[i])) return false;
        }
        std::string prev;
        for (size_t i = 0; i < count; ++i) {
            uint8_t lcp = lcps[i];
            uint32_t sl = slens[i];
            if (lcp > prev.size() || off + sl > len) return false;
            std::string s;
            s.reserve(lcp + sl);
            s.append(prev.data(), lcp);
            s.append((const char *)(p + off), sl);
            off += sl;
            vec.push_back(s);
            prev = std::move(s);
        }
        return true;
    };
    if (!read_columnar(d.dict1, n1)) return false;
    if (!read_columnar(d.dict2, n2)) return false;
    if (off != len) return false;
    d.build_tables();
    return true;
}

// ---------------------------------------------------------------------------
// Pre-Transform Config & Tokenizers
// ---------------------------------------------------------------------------
enum class XfmMode { None, Subword, SubwordDual, SubwordFold };
enum class CodeOrder { Freq, Alpha, Suffix, ClassFreq, ClassAlpha };

struct XfmConfig {
    XfmMode mode = XfmMode::SubwordFold;
    CodeOrder order1 = CodeOrder::Alpha;
    CodeOrder order2 = CodeOrder::Alpha;
    int max_mods = 5;        // bare, ' ', Cap, ' '+Cap, '_'
    int max_p2 = 4;          // up to 4 prefix blocks (1024 canonical stems -> up to 5120 folded forms!)
    int max_n2 = 1024;
    int min_freq1 = 6;
    int min_freq2 = 6;
    int min_save_2b = 12;
    int reclaim_mode = 2;    // exact 2-pass zero-escape residual byte reclamation
    bool merge_brackets = false;
    uint16_t cm_bits = 1 | 2 | 4 | 8 | 16 | 64 | 256 | 2048 | 8192; // 10591
    int lr_shift = 8;
    int apm_rate = 7;
};

static inline bool is_lower(uint8_t c) noexcept { return c >= 'a' && c <= 'z'; }
static inline bool is_upper(uint8_t c) noexcept { return c >= 'A' && c <= 'Z'; }
static inline bool is_alpha(uint8_t c) noexcept { return is_lower(c) || is_upper(c); }
static inline bool is_digit(uint8_t c) noexcept { return c >= '0' && c <= '9'; }
static inline bool is_alnum(uint8_t c) noexcept { return is_alpha(c) || is_digit(c); }
static inline bool is_wordc(uint8_t c) noexcept { return is_alnum(c) || c == '_'; }

static inline size_t utf8_len(const uint8_t *data, size_t n, size_t i) noexcept {
    uint8_t c = data[i];
    if (c < 0xC2 || c > 0xF4) return 0;
    size_t k = (c < 0xE0) ? 2 : ((c < 0xF0) ? 3 : 4);
    if (i + k > n) return 0;
    for (size_t j = 1; j < k; ++j) {
        if ((data[i + j] & 0xC0) != 0x80) return 0;
    }
    return k;
}

struct Span { uint32_t off; uint16_t len; };

static void tokenize_subword(const uint8_t *data, size_t n, int fold_mods, bool merge_brackets, std::vector<Span> &out) {
    out.clear();
    out.reserve(n / 3 + 64);
    size_t i = 0;
    while (i < n) {
        size_t start = i;
        uint8_t c = data[i];

        // 1. Newline + indentation spaces/tabs
        if (c == '\n') {
            ++i;
            while (i < n && (data[i] == ' ' || data[i] == '\t') && (i - start) < 32) ++i;
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 2. Spaces: space run >= 2, or single leading space attached to next token
        if (c == ' ') {
            if (i + 1 < n && data[i + 1] == ' ') {
                while (i < n && data[i] == ' ' && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
            if (i + 1 < n && data[i + 1] != '\n' && data[i + 1] != '\r') {
                ++i;
                c = data[i];
            } else {
                ++i;
                out.push_back({(uint32_t)start, 1});
                continue;
            }
        }

        // 3. Multi-byte UTF-8 sequence
        if (c >= 0xC2 && c <= 0xF4) {
            size_t ulen = utf8_len(data, n, i);
            if (ulen > 0) {
                i += ulen;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
        }

        // 4. Optional '.' or '(' attached to following stem (in fold mode, when NOT preceded by space)
        if (fold_mods >= 6 && start == i && i + 1 < n) {
            if (c == '.' && is_lower(data[i + 1])) {
                i += 2;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
            if (fold_mods >= 8 && c == '.' && is_upper(data[i + 1]) && i + 2 < n && is_lower(data[i + 2])) {
                i += 2;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
            if (fold_mods >= 7 && c == '(' && is_lower(data[i + 1])) {
                i += 2;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
        }

        // 5. Subwords (CamelCase & snake_case)
        if (is_alpha(c) || c == '_') {
            if (c == '_') {
                ++i;
                while (i < n && data[i] == '_' && (i - start) < 16) ++i;
                if (i < n && is_alpha(data[i])) {
                    bool up = is_upper(data[i]);
                    ++i;
                    if (up && i < n && is_upper(data[i])) {
                        while (i < n && is_upper(data[i]) && (i - start) < 32) {
                            if (i + 1 < n && is_lower(data[i + 1])) break;
                            ++i;
                        }
                    } else {
                        while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                    }
                }
            } else if (is_upper(c)) {
                ++i;
                if (i < n && is_upper(data[i])) {
                    while (i < n && is_upper(data[i]) && (i - start) < 32) {
                        if (i + 1 < n && is_lower(data[i + 1])) break;
                        ++i;
                    }
                } else {
                    while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                }
            } else {
                ++i;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
            }
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 6. Numbers
        if (is_digit(c)) {
            ++i;
            while (i < n && is_digit(data[i]) && (i - start) < 16) ++i;
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 7. Punctuation / brackets
        if (c >= 33 && c < 127 && !is_wordc(c)) {
            ++i;
            bool is_bracket = (c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}');
            if (is_bracket) {
                if (merge_brackets && (c == ')' || c == '(')) {
                    while (i < n && data[i] == c && (i - start) < 4) ++i;
                }
            } else {
                while (i < n && data[i] >= 33 && data[i] < 127 && !is_wordc(data[i]) &&
                       data[i] != '(' && data[i] != ')' && data[i] != '[' && data[i] != ']' &&
                       data[i] != '{' && data[i] != '}' && (i - start) < 4) {
                    ++i;
                }
            }
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 8. Single byte fallback
        ++i;
        out.push_back({(uint32_t)start, (uint16_t)(i - start)});
    }
}

// Parallel newline-aligned tokenization.  A newline is always the first byte
// of a tokenizer span, so ranges beginning exactly at newlines concatenate to
// the same span stream as the serial scanner.  Inputs without enough usable
// newline alignment conservatively use the serial scanner.
static void tokenize_subword_parallel(const uint8_t *data, size_t n, int fold_mods, bool merge_brackets,
                                      int threads, std::vector<Span> &out) {
    if (threads <= 1 || n < (size_t(1) << 20)) {
        tokenize_subword(data, n, fold_mods, merge_brackets, out);
        return;
    }
    const int nw = std::min<int>(threads, 8);
    std::vector<size_t> bounds;
    bounds.reserve(nw + 1);
    bounds.push_back(0);
    bool ok = true;
    for (int i = 1; i < nw; ++i) {
        const size_t target = (n * (size_t)i) / (size_t)nw;
        const size_t limit = std::min(n, target + (size_t(1) << 20));
        size_t pos = target;
        while (pos < limit && data[pos] != '\n') ++pos;
        if (pos >= n || pos <= bounds.back()) { ok = false; break; }
        bounds.push_back(pos);
    }
    if (!ok || bounds.size() != (size_t)nw) {
        tokenize_subword(data, n, fold_mods, merge_brackets, out);
        return;
    }
    bounds.push_back(n);
    std::vector<std::vector<Span>> parts(nw - 1);
    std::vector<std::thread> workers;
    workers.reserve(nw - 1);
    for (int w = 0; w < nw - 1; ++w) {
        workers.emplace_back([&, w]() {
            tokenize_subword(data + bounds[w + 1], bounds[w + 2] - bounds[w + 1], fold_mods, merge_brackets, parts[w]);
            for (auto &sp : parts[w]) sp.off += (uint32_t)bounds[w + 1];
        });
    }
    tokenize_subword(data, bounds[1], fold_mods, merge_brackets, out);
    for (auto &th : workers) th.join();
    size_t total = out.size();
    for (const auto &v : parts) total += v.size();
    out.reserve(total);
    for (auto &v : parts) {
        out.insert(out.end(), v.begin(), v.end());
        std::vector<Span>().swap(v);
    }
}

struct StrViewHash {
    size_t operator()(std::string_view sv) const noexcept {
        return (size_t)fnv1a_bytes((const uint8_t *)sv.data(), sv.size());
    }
};

static int token_semantic_class(const std::string &s) {
    if (s.empty()) return 11;
    uint8_t c0 = (uint8_t)s[0];
    if (c0 == '\n') return 0;
    if (c0 == ' ') {
        if (s.size() == 1 || s[1] == ' ') return 1;
        uint8_t c1 = (uint8_t)s[1];
        if (c1 >= 'a' && c1 <= 'z') return 2;
        if (c1 >= 'A' && c1 <= 'Z') return 3;
        if (c1 >= 128) return 4;
        return 5;
    }
    if (c0 >= 'a' && c0 <= 'z') return 6;
    if (c0 >= 'A' && c0 <= 'Z') return 7;
    if (c0 >= 128) return 8;
    if (c0 >= '0' && c0 <= '9') return 9;
    if (c0 == '_') return 10;
    return 11;
}

static void order_tokens(std::vector<std::pair<std::string, uint64_t>> &items, CodeOrder order) {
    if (order == CodeOrder::Freq) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
    } else if (order == CodeOrder::Alpha) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
    } else if (order == CodeOrder::Suffix) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            auto ra = a.first.rbegin(), rb = b.first.rbegin();
            while (ra != a.first.rend() && rb != b.first.rend()) {
                if (*ra != *rb) return (uint8_t)*ra < (uint8_t)*rb;
                ++ra; ++rb;
            }
            return a.first.size() < b.first.size();
        });
    } else if (order == CodeOrder::ClassFreq) {
        std::array<uint64_t, 16> cls_freq{};
        for (const auto &it : items) cls_freq[token_semantic_class(it.first)] += it.second;
        std::sort(items.begin(), items.end(), [&](const auto &a, const auto &b) {
            int ca = token_semantic_class(a.first);
            int cb = token_semantic_class(b.first);
            if (ca != cb) {
                if (cls_freq[ca] != cls_freq[cb]) return cls_freq[ca] > cls_freq[cb];
                return ca < cb;
            }
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
    } else {
        std::array<uint64_t, 16> cls_freq{};
        for (const auto &it : items) cls_freq[token_semantic_class(it.first)] += it.second;
        std::sort(items.begin(), items.end(), [&](const auto &a, const auto &b) {
            int ca = token_semantic_class(a.first);
            int cb = token_semantic_class(b.first);
            if (ca != cb) {
                if (cls_freq[ca] != cls_freq[cb]) return cls_freq[ca] > cls_freq[cb];
                return ca < cb;
            }
            return a.first < b.first;
        });
    }
}

// Decompose a span into (modifier 0..5, canonical bare stem) for Fold / Dual modes!
// Returns false if span is not eligible for dict2 folding.
static bool decompose_span(std::string_view sv, XfmMode mode, int &mod, std::string &stem_out) {
    if (sv.size() < 2) return false;
    if (mode == XfmMode::Subword) {
        if (sv.size() < 3) return false;
        mod = 0;
        stem_out.assign(sv.data(), sv.size());
        return true;
    }
    if (mode == XfmMode::SubwordDual) {
        if (sv[0] == ' ' && sv.size() >= 3 && sv[1] != ' ') {
            mod = 1;
            stem_out.assign(sv.data() + 1, sv.size() - 1);
            return true;
        }
        if (sv[0] != ' ' && sv.size() >= 3) {
            mod = 0;
            stem_out.assign(sv.data(), sv.size());
            return true;
        }
        return false;
    }
    // XfmMode::SubwordFold: 6-way universal prefix/case folding!
    auto is_title = [](std::string_view w) -> bool {
        if (w.size() < 2) return false;
        if (!is_upper((uint8_t)w[0])) return false;
        for (size_t i = 1; i < w.size(); ++i) if (!is_lower((uint8_t)w[i])) return false;
        return true;
    };
    auto is_all_lower = [](std::string_view w) -> bool {
        if (w.size() < 2) return false;
        for (size_t i = 0; i < w.size(); ++i) if (!is_lower((uint8_t)w[i])) return false;
        return true;
    };
    if (sv[0] == ' ' && sv.size() >= 3 && sv[1] != ' ') {
        std::string_view w = sv.substr(1);
        if (is_title(w)) {
            mod = 3; // space + Cap
            stem_out.assign(w.data(), w.size());
            stem_out[0] = (char)(stem_out[0] + 32);
            return true;
        }
        mod = 1; // space + bare
        stem_out.assign(w.data(), w.size());
        return true;
    }
    if (sv[0] == '_' && sv.size() >= 3 && is_all_lower(sv.substr(1))) {
        mod = 4; // '_' + lower stem
        stem_out.assign(sv.data() + 1, sv.size() - 1);
        return true;
    }
    if (sv[0] == '.' && sv.size() >= 3) {
        if (is_all_lower(sv.substr(1))) {
            mod = 5; // '.' + lower stem
            stem_out.assign(sv.data() + 1, sv.size() - 1);
            return true;
        }
        if (is_title(sv.substr(1))) {
            mod = 7; // '.' + Cap(stem)
            stem_out.assign(sv.data() + 1, sv.size() - 1);
            stem_out[0] = (char)(stem_out[0] + 32);
            return true;
        }
    }
    if (sv[0] == '(' && sv.size() >= 3 && is_all_lower(sv.substr(1))) {
        mod = 6; // '(' + lower stem
        stem_out.assign(sv.data() + 1, sv.size() - 1);
        return true;
    }
    if (sv[0] != ' ' && sv.size() >= 3) {
        if (is_title(sv)) {
            mod = 2; // Cap
            stem_out.assign(sv.data(), sv.size());
            stem_out[0] = (char)(stem_out[0] + 32);
            return true;
        }
        mod = 0; // bare
        stem_out.assign(sv.data(), sv.size());
        return true;
    }
    return false;
}

static bool build_and_encode_subword(const uint8_t *data, size_t n, const XfmConfig &cfg,
                                     DynDict &dict, std::vector<uint8_t> &xfm_out, int worker_threads) {
    std::array<uint64_t, 256> raw_freq{};
    for (size_t i = 0; i < n; ++i) raw_freq[data[i]]++;

    int rare_cnt = 0;
    uint64_t rare_thr = std::max<uint64_t>(4, n / 2000);
    for (int b = 0; b < 256; ++b) if (raw_freq[b] <= rare_thr) ++rare_cnt;
    if (rare_cnt < 16) return false;

    int max_mods = (cfg.mode == XfmMode::Subword) ? 1 : (cfg.mode == XfmMode::SubwordDual ? 2 : std::clamp(cfg.max_mods, 1, NUM_MODS));
    std::vector<Span> spans;
    tokenize_subword_parallel(data, n, (cfg.mode == XfmMode::SubwordFold) ? max_mods : 0, cfg.merge_brackets,
                              worker_threads, spans);

    std::unordered_map<std::string_view, uint64_t, StrViewHash> exact_cnt;
    exact_cnt.reserve(std::min<size_t>(spans.size() / 2 + 1024, 200000));
    for (const auto &sp : spans) {
        if (sp.len >= 2) {
            exact_cnt[std::string_view((const char *)(data + sp.off), sp.len)]++;
        }
    }

    // Gather pool of available code bytes grouped cleanly by high nibble
    std::vector<uint8_t> zero_raw;
    for (int b = 0; b < 256; ++b) if (raw_freq[b] == 0) zero_raw.push_back((uint8_t)b);

    // Compute residual literal byte frequencies for reclaim_mode 1 or 2!
    // In reclaim_mode 2 (residual-zero ONLY!), we ONLY reclaim bytes that are 100% covered
    // by multi-byte UTF-8 tokens we guarantee to place into dict1/dict2 -> ZERO escapes!
    std::array<uint64_t, 256> res_freq{};
    for (const auto &sp : spans) {
        bool covered = false;
        if (sp.len >= 2) {
            auto it = exact_cnt.find(std::string_view((const char *)(data + sp.off), sp.len));
            if (it != exact_cnt.end()) {
                uint8_t c0 = data[sp.off];
                bool is_u = (c0 >= 128) || (c0 == ' ' && sp.len >= 3 && data[sp.off + 1] >= 128);
                if (cfg.reclaim_mode == 2) {
                    // Only mark >=3-byte UTF-8 tokens (guaranteed to enter dict1/dict2 -> ZERO escapes!)
                    if (is_u && sp.len >= 3 && it->second >= 2) covered = true;
                } else if (cfg.reclaim_mode == 1) {
                    if (it->second >= (uint64_t)(is_u ? 4 : cfg.min_freq2)) covered = true;
                }
            }
        }
        if (!covered) {
            for (size_t k = 0; k < sp.len; ++k) res_freq[data[sp.off + k]]++;
        }
    }

    std::vector<uint8_t> pool;
    dict.has_esc = false;
    dict.esc_byte = 0;

    if (cfg.reclaim_mode == 0) {
        pool = zero_raw;
    } else if (cfg.reclaim_mode == 2) {
        // Reclaim ALL bytes with res_freq == 0 (raw_freq == 0 OR 100% inside multi-byte UTF-8 tokens!)
        // Keep 1 safety escape byte ONLY if needed (checked after encoding!)
        std::vector<uint8_t> zero_res;
        for (int b = 0; b < 256; ++b) if (res_freq[b] == 0) zero_res.push_back((uint8_t)b);
        if (!zero_res.empty()) {
            // Keep 1 zero_raw byte as safety ESC in case a rare UTF-8 token misses dict2 cap
            if (!zero_raw.empty()) {
                std::array<int, 16> nc{};
                for (uint8_t b : zero_res) nc[b >> 4]++;
                int epos = 0;
                for (size_t i = 1; i < zero_raw.size(); ++i) {
                    if (nc[zero_raw[i] >> 4] < nc[zero_raw[epos] >> 4]) epos = (int)i;
                }
                dict.has_esc = true;
                dict.esc_byte = zero_raw[epos];
                for (uint8_t b : zero_res) if (b != dict.esc_byte) pool.push_back(b);
            } else {
                pool = zero_res;
            }
        }
    } else {
        // reclaim_mode == 1: rare bytes <= n / 20000
        uint64_t max_res = std::max<uint64_t>(2, n / 20000);
        if (!zero_raw.empty()) {
            dict.has_esc = true;
            dict.esc_byte = zero_raw.back();
            for (size_t i = 0; i + 1 < zero_raw.size(); ++i) pool.push_back(zero_raw[i]);
            for (int b = 0; b < 256 && pool.size() < 180; ++b) {
                if (raw_freq[b] > 0 && res_freq[b] <= max_res) pool.push_back((uint8_t)b);
            }
        }
    }

    if (pool.size() < 16) {
        // Fallback for dense files with a few ultra-rare bytes
        std::vector<int> by_f(256);
        std::iota(by_f.begin(), by_f.end(), 0);
        std::stable_sort(by_f.begin(), by_f.end(), [&](int a, int b) { return raw_freq[a] < raw_freq[b]; });
        uint64_t max_rare = std::max<uint64_t>(4, n / 5000);
        if (raw_freq[by_f[0]] <= max_rare) {
            pool.clear();
            dict.has_esc = true;
            dict.esc_byte = (uint8_t)by_f[0];
            for (int i = 1; i < 256 && pool.size() < 96; ++i) {
                if (raw_freq[by_f[i]] <= max_rare) pool.push_back((uint8_t)by_f[i]);
                else break;
            }
        }
    }

    // Group pool by high nibble (fullest high-nibble blocks first)
    std::array<std::vector<uint8_t>, 16> by_nib;
    for (uint8_t b : pool) by_nib[b >> 4].push_back(b);
    std::vector<int> nib_order(16);
    std::iota(nib_order.begin(), nib_order.end(), 0);
    std::stable_sort(nib_order.begin(), nib_order.end(), [&](int a, int b) {
        return by_nib[a].size() > by_nib[b].size();
    });
    std::vector<uint8_t> ordered;
    ordered.reserve(pool.size());
    for (int nib : nib_order) {
        for (uint8_t b : by_nib[nib]) ordered.push_back(b);
    }
    int avail = (int)ordered.size();
    if (avail < 8) return false;

    // 1. Score all exact spans for dict1 (1-byte tokens)
    int eff_mf1 = (n < 131072) ? std::max(cfg.min_freq1, 10) : cfg.min_freq1;
    int eff_c1_mult = (n < 131072) ? 6 : 3;
    int eff_c1_bias = (n < 131072) ? 28 : 12;
    struct Cand1 { std::string s; uint64_t freq; int64_t score; };
    std::vector<Cand1> cands1;
    cands1.reserve(exact_cnt.size());
    for (const auto &kv : exact_cnt) {
        int64_t f = (int64_t)kv.second;
        int64_t len = (int64_t)kv.first.size();
        if (f < eff_mf1) continue;
        int64_t sc = f * (len - 1) - (eff_c1_mult * len + eff_c1_bias);
        if (sc > 0) cands1.push_back({std::string(kv.first), kv.second, sc});
    }
    std::sort(cands1.begin(), cands1.end(), [](const Cand1 &a, const Cand1 &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.s < b.s;
    });

    // Determine active modifiers and p2 adaptively!
    int eff_max_p2 = (n < 65536) ? 0 : cfg.max_p2;
    int tent_p2 = (cfg.max_n2 > 0 && eff_max_p2 > 0)
        ? std::min(eff_max_p2, std::max(1, (avail - 64) / std::max(1, max_mods)))
        : 0;
    if (avail < 64 && tent_p2 > 0) tent_p2 = std::min(eff_max_p2, std::max(0, (avail - 16) / max_mods));

    int tent_n1 = std::max(8, avail - tent_p2 * max_mods);
    std::unordered_map<std::string_view, int32_t, StrViewHash> tent_d1;
    tent_d1.reserve((size_t)tent_n1 * 2 + 16);
    for (size_t i = 0; i < cands1.size() && (int)i < tent_n1; ++i) {
        tent_d1.emplace(cands1[i].s, (int32_t)i);
    }

    // Aggregate stems across all modifiers (excluding tokens already in tent_d1)
    struct StemStats { std::array<uint64_t, NUM_MODS> f{}; };
    std::unordered_map<std::string, StemStats> stems;
    stems.reserve(exact_cnt.size() / 2 + 64);
    std::string tmp_stem;
    for (const auto &kv : exact_cnt) {
        if (tent_d1.count(kv.first)) continue;
        int m = 0;
        if (decompose_span(kv.first, cfg.mode, m, tmp_stem) && m < max_mods) {
            stems[tmp_stem].f[m] += kv.second;
        }
    }

    // Decide which modifiers 1..max_mods-1 are worth spending p2 prefix bytes on!
    std::array<bool, NUM_MODS> mod_active{};
    mod_active[0] = (tent_p2 > 0);
    if (tent_p2 > 0 && max_mods > 1) {
        std::array<int64_t, NUM_MODS> mod_sav{};
        for (const auto &kv : stems) {
            int64_t len = (int64_t)kv.first.size();
            for (int m = 1; m < max_mods; ++m) {
                uint64_t f = kv.second.f[m];
                if (f == 0) continue;
                int64_t orig_len = len + ((m != 0 && m != 2) ? 1 : 0);
                if (orig_len >= 3) mod_sav[m] += (int64_t)f * (orig_len - 2);
            }
        }
        int64_t marginal_1b = 0;
        for (int k = 0; k < tent_p2 && (size_t)(tent_n1 + k) < cands1.size(); ++k) {
            marginal_1b += (int64_t)cands1[tent_n1 + k].freq;
        }
        for (int m = 1; m < max_mods; ++m) {
            if (mod_sav[m] > std::max<int64_t>(200, marginal_1b)) {
                mod_active[m] = true;
            }
        }
    }

    int num_active_mods = 0;
    for (int m = 0; m < NUM_MODS; ++m) if (mod_active[m]) ++num_active_mods;

    // Helper to build top2 given exact excluded dict1 set!
    auto build_top2 = [&](const std::unordered_map<std::string_view, int32_t, StrViewHash> &excl_d1,
                          size_t max_n2_cap) -> std::vector<std::pair<std::string, uint64_t>> {
        std::unordered_map<std::string, StemStats> st;
        st.reserve(exact_cnt.size() / 2 + 64);
        for (const auto &kv : exact_cnt) {
            if (excl_d1.count(kv.first)) continue;
            int m = 0;
            if (decompose_span(kv.first, cfg.mode, m, tmp_stem) && m < max_mods && mod_active[m]) {
                st[tmp_stem].f[m] += kv.second;
            }
        }
        struct Cand2 { std::string s; uint64_t uses; int64_t score; bool must_utf8; };
        std::vector<Cand2> c2;
        c2.reserve(st.size());
        for (const auto &kv : st) {
            int64_t len = (int64_t)kv.first.size();
            uint64_t uses = 0;
            int64_t gross = 0;
            for (int m = 0; m < NUM_MODS; ++m) {
                if (!mod_active[m]) continue;
                uint64_t f = kv.second.f[m];
                if (f == 0) continue;
                int64_t orig_len = len + ((m != 0 && m != 2) ? 1 : 0);
                if (orig_len >= 3) {
                    uses += f;
                    gross += (int64_t)f * (orig_len - 2);
                }
            }
            bool is_u = ((uint8_t)kv.first[0] >= 128);
            bool must_u = (cfg.reclaim_mode == 2 && is_u && uses >= 2);
            int64_t sc = gross - (3 * len + cfg.min_save_2b);
            if (must_u || ((int64_t)uses >= cfg.min_freq2 && sc > 0)) {
                c2.push_back({kv.first, uses, sc, must_u});
            }
        }
        std::sort(c2.begin(), c2.end(), [](const Cand2 &a, const Cand2 &b) {
            if (a.must_utf8 != b.must_utf8) return a.must_utf8 > b.must_utf8;
            if (a.score != b.score) return a.score > b.score;
            return a.s < b.s;
        });
        std::vector<std::pair<std::string, uint64_t>> res;
        res.reserve(std::min(c2.size(), max_n2_cap));
        for (size_t i = 0; i < c2.size() && res.size() < max_n2_cap; ++i) {
            res.push_back({std::move(c2[i].s), c2[i].uses});
        }
        return res;
    };

    size_t max_n2 = (tent_p2 > 0) ? std::min<size_t>((size_t)cfg.max_n2, (size_t)tent_p2 * 256u) : 0;
    auto top2 = build_top2(tent_d1, max_n2);

    // Exact p2 needed and exact n1 budget!
    size_t real_p2 = (top2.size() + 255) / 256;
    if (real_p2 == 0) {
        for (int m = 0; m < NUM_MODS; ++m) mod_active[m] = false;
        num_active_mods = 0;
    }
    size_t used_prefix_bytes = real_p2 * (size_t)num_active_mods;
    size_t max_n1 = (avail > (int)used_prefix_bytes) ? (size_t)(avail - used_prefix_bytes) : 0;

    // Recompute top1 up to max_n1 and rebuild top2 excluding final top1 (ZERO dict1/dict2 duplication!)
    std::vector<std::pair<std::string, uint64_t>> top1;
    top1.reserve(std::min(cands1.size(), max_n1));
    std::unordered_map<std::string_view, int32_t, StrViewHash> final_d1;
    final_d1.reserve(max_n1 * 2 + 16);
    for (size_t i = 0; i < cands1.size() && top1.size() < max_n1; ++i) {
        top1.push_back({cands1[i].s, cands1[i].freq});
        final_d1.emplace(cands1[i].s, (int32_t)i);
    }
    if (real_p2 > 0) {
        top2 = build_top2(final_d1, std::min<size_t>((size_t)cfg.max_n2, real_p2 * 256u));
        real_p2 = (top2.size() + 255) / 256;
        if (real_p2 == 0) {
            for (int m = 0; m < NUM_MODS; ++m) mod_active[m] = false;
            num_active_mods = 0;
        }
    }

    // Assign prefix bytes from fullest high-nibble block(s), and codes1 from remaining!
    for (int m = 0; m < NUM_MODS; ++m) dict.mod_prefixes[m].clear();
    size_t cursor = 0;
    for (int m = 0; m < NUM_MODS; ++m) {
        if (mod_active[m]) {
            dict.mod_prefixes[m].assign(ordered.begin() + cursor, ordered.begin() + cursor + real_p2);
            cursor += real_p2;
        }
    }
    dict.codes1.assign(ordered.begin() + cursor, ordered.end());

    // Pass B (Exact Zero-Escape Residual Reclamation!):
    // Check EXACT residual literal frequencies under (top1, top2); any byte b with actual_res[b] == 0
    // not yet in used code bytes can be added to dict.codes1 with ZERO escapes (monotonicity guarantee)!
    if (cfg.reclaim_mode == 2 && top1.size() < cands1.size()) {
        std::array<uint8_t, 256> used_byte{};
        if (dict.has_esc) used_byte[dict.esc_byte] = 1;
        for (int m = 0; m < NUM_MODS; ++m) for (uint8_t b : dict.mod_prefixes[m]) used_byte[b] = 1;
        for (uint8_t b : dict.codes1) used_byte[b] = 1;

        std::unordered_map<std::string_view, int, StrViewHash> t2_set;
        t2_set.reserve(top2.size() * 2 + 16);
        for (const auto &kv : top2) t2_set.emplace(kv.first, 1);

        std::array<uint64_t, 256> exact_res{};
        for (const auto &sp : spans) {
            std::string_view sv((const char *)(data + sp.off), sp.len);
            if (sp.len >= 2 && final_d1.count(sv)) continue;
            if (sp.len >= 3 && real_p2 > 0) {
                int m = 0;
                if (decompose_span(sv, cfg.mode, m, tmp_stem) && m < max_mods && mod_active[m] && t2_set.count(tmp_stem)) {
                    continue;
                }
            }
            for (size_t k = 0; k < sp.len; ++k) exact_res[data[sp.off + k]]++;
        }
        std::vector<uint8_t> extra_free;
        for (int b = 0; b < 256; ++b) {
            if (!used_byte[b] && exact_res[b] == 0) extra_free.push_back((uint8_t)b);
        }
        if (!extra_free.empty()) {
            // Merge extra_free into dict.codes1 and re-group codes1 by high nibble!
            for (uint8_t b : extra_free) dict.codes1.push_back(b);
            std::array<std::vector<uint8_t>, 16> cb;
            for (uint8_t b : dict.codes1) cb[b >> 4].push_back(b);
            std::vector<int> co(16);
            std::iota(co.begin(), co.end(), 0);
            std::stable_sort(co.begin(), co.end(), [&](int a, int b) { return cb[a].size() > cb[b].size(); });
            dict.codes1.clear();
            for (int nib : co) for (uint8_t b : cb[nib]) dict.codes1.push_back(b);
            // Pull additional tokens into top1 (never removing from top2 so exact_res stays 0!)
            for (size_t i = top1.size(); i < cands1.size() && top1.size() < dict.codes1.size(); ++i) {
                if (!final_d1.count(cands1[i].s)) {
                    top1.push_back({cands1[i].s, cands1[i].freq});
                    final_d1.emplace(cands1[i].s, (int32_t)top1.size());
                }
            }
        }
    }

    order_tokens(top1, cfg.order1);
    order_tokens(top2, cfg.order2);

    dict.codes1.resize(top1.size());
    dict.dict1.clear();
    dict.dict1.reserve(top1.size());
    for (auto &kv : top1) dict.dict1.push_back(std::move(kv.first));
    dict.dict2.clear();
    dict.dict2.reserve(top2.size());
    for (auto &kv : top2) dict.dict2.push_back(std::move(kv.first));
    dict.active = true;
    dict.build_tables();

    std::unordered_map<std::string_view, uint8_t, StrViewHash> lut1;
    lut1.reserve(dict.dict1.size() * 2 + 16);
    for (size_t i = 0; i < dict.dict1.size(); ++i) lut1.emplace(dict.dict1[i], dict.codes1[i]);

    std::unordered_map<std::string_view, uint32_t, StrViewHash> lut2;
    lut2.reserve(dict.dict2.size() * 2 + 16);
    for (size_t i = 0; i < dict.dict2.size(); ++i) lut2.emplace(dict.dict2[i], (uint32_t)i);

    xfm_out.clear();
    xfm_out.reserve(n / 2 + 1024);
    uint64_t actual_escapes = 0;

    for (const auto &sp : spans) {
        std::string_view sv((const char *)(data + sp.off), sp.len);
        if (sp.len >= 2) {
            auto it1 = lut1.find(sv);
            if (it1 != lut1.end()) {
                xfm_out.push_back(it1->second);
                continue;
            }
            if (sp.len >= 3 && real_p2 > 0) {
                int m = 0;
                if (decompose_span(sv, cfg.mode, m, tmp_stem) && mod_active[m]) {
                    auto it2 = lut2.find(tmp_stem);
                    if (it2 != lut2.end()) {
                        uint32_t id = it2->second;
                        xfm_out.push_back(dict.mod_prefixes[m][id >> 8]);
                        xfm_out.push_back((uint8_t)(id & 0xFF));
                        continue;
                    }
                }
            }
        }
        for (size_t k = 0; k < sp.len; ++k) {
            uint8_t b = data[sp.off + k];
            if (dict.role[b] != 0) {
                if (!dict.has_esc) return false;
                xfm_out.push_back(dict.esc_byte);
                ++actual_escapes;
            }
            xfm_out.push_back(b);
        }
    }

    if (dict.has_esc && actual_escapes == 0) {
        dict.has_esc = false;
        dict.esc_byte = 0;
        dict.build_tables();
    }

    return true;
}

// ---------------------------------------------------------------------------
// Ultra-fast Inverse Transform (> 500 MB/s!)
// ---------------------------------------------------------------------------
static bool inverse_transform(const uint8_t *xfm, size_t xlen, const DynDict &d,
                              std::vector<uint8_t> &raw_out, uint64_t expected_raw) {
    raw_out.clear();
    raw_out.reserve(expected_raw);
    size_t i = 0;
    while (i < xlen) {
        uint8_t b = xfm[i++];
        uint8_t r = d.role[b];
        if (r == 0) {
            raw_out.push_back(b);
        } else if (r == 1) {
            if (i >= xlen) return false;
            raw_out.push_back(xfm[i++]);
        } else if (r == 2) {
            uint8_t id = d.code_idx[b];
            const std::string &s = d.dict1[id];
            raw_out.insert(raw_out.end(), s.begin(), s.end());
        } else {
            int mod = (int)r - 3;
            if (i >= xlen) return false;
            uint8_t b2 = xfm[i++];
            size_t id2 = ((size_t)d.code_idx[b] << 8) | b2;
            if (id2 >= d.dict2.size()) return false;
            if (mod == 1 || mod == 3) raw_out.push_back(' ');
            else if (mod == 4) raw_out.push_back('_');
            else if (mod == 5 || mod == 7) raw_out.push_back('.');
            else if (mod == 6) raw_out.push_back('(');
            const std::string &s = d.dict2[id2];
            size_t pos_before = raw_out.size();
            raw_out.insert(raw_out.end(), s.begin(), s.end());
            if ((mod == 2 || mod == 3 || mod == 7) && !s.empty() && raw_out[pos_before] >= 'a' && raw_out[pos_before] <= 'z') {
                raw_out[pos_before] = (uint8_t)(raw_out[pos_before] - 32);
            }
        }
    }
    return raw_out.size() == expected_raw;
}

static size_t align_to_token_boundary(const uint8_t *xfm, size_t xlen, size_t target, const DynDict &d) {
    size_t i = 0;
    while (i < target && i < xlen) {
        uint8_t r = d.role[xfm[i]];
        i += (r == 1 || r >= 3) ? 2 : 1;
    }
    return std::min(i, xlen);
}

// ---------------------------------------------------------------------------
// Top-level Compress & Decompress
// ---------------------------------------------------------------------------
struct CompressResult {
    std::vector<uint8_t> data;
    double seconds = 0.0;
};

static bool compress_memory_impl(const std::vector<uint8_t> &data,
                                 int threads, int level, uint64_t block_size,
                                 const XfmConfig &cfg, CompressResult &result,
                                 bool verbose) {
    uint64_t fsize = (uint64_t)data.size();
    if (fsize >= PIPR_FASTCM_MAX_DECODE_BYTES) {
        std::fprintf(stderr, "input exceeds exp_fastcm decode limit\n");
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();

    DynDict dict;
    std::vector<uint8_t> xfm_data;
    std::vector<uint8_t> dict_raw, dict_comp;
    bool use_xfm = false;

    bool raw_same = fsize > 1;
    for (uint64_t i = 1; i < fsize && raw_same; ++i) raw_same = data[i] == data[0];
    const bool raw_randomish = fsize >= 4096 && sample_entropy(data.data(), (uint32_t)std::min<uint64_t>(fsize, 1048576)) > 7.75;
    if (cfg.mode != XfmMode::None && fsize >= 4096 && !raw_same && !raw_randomish) {
        bool ok = build_and_encode_subword(data.data(), fsize, cfg, dict, xfm_data, threads);
        if (ok && !xfm_data.empty()) {
            dict_raw = serialize_dict(dict);
            if (xfm_data.size() * 7 <= fsize * 4) {
                dict_comp = compress_block(dict_raw.data(), (uint32_t)dict_raw.size(), -1, nullptr, 0, 7, 7);
                use_xfm = true;
            } else {
                dict = DynDict{};
                xfm_data.clear();
                dict_raw.clear();
            }
        }
    }

    auto t_xfm = std::chrono::steady_clock::now();
    double dt_xfm = std::chrono::duration<double>(t_xfm - t0).count();

    const uint8_t *stream_ptr = use_xfm ? xfm_data.data() : data.data();
    uint64_t stream_size = use_xfm ? (uint64_t)xfm_data.size() : fsize;

    uint32_t npar = 1;
    if (stream_size > 0) {
        if (block_size > 0) {
            npar = (uint32_t)((stream_size + block_size - 1) / block_size);
        } else {
            uint64_t max_blk = std::max<uint64_t>(1, stream_size / (128 * 1024));
            npar = (uint32_t)std::min<uint64_t>(threads, max_blk);
        }
    }

    // Warm-prefix layout: a compact leading prefix is coded once as a normal
    // CM block, its exact predictor state is cloned, and each following block
    // starts from that state while omitting duplicate seed bytes.  The prefix
    // length is stored explicitly in version-5 archives, so decoding needs no
    // external flags or filename-specific policy.
    uint32_t seed_len = 0;
    uint64_t seed_target = 0;
    bool structured_small = false;
    if (block_size == 0 && !use_xfm && stream_size <= 2ULL * 1024 * 1024) {
        const uint32_t probe_len = (uint32_t)std::min<uint64_t>(stream_size, 256ULL * 1024);
        structured_small = structured_block_probe(stream_ptr, probe_len);
        if (structured_small) npar = 1;
    }
    if (block_size == 0 && threads > 1 && npar > 1 && fsize >= 1024ULL * 1024 && !raw_randomish) {
        seed_target = (fsize >= 8ULL * 1024 * 1024) ? 512ULL * 1024 : 256ULL * 1024;
    }
    if (seed_target > 0 && !use_xfm &&
        structured_block_probe(stream_ptr, (uint32_t)std::min<uint64_t>(seed_target, stream_size))) {
        seed_target = 0;
    }

    struct BlockRange { uint64_t off; uint32_t len; };
    std::vector<BlockRange> ranges;
    if (seed_target > 0 && stream_size > seed_target + 65536ULL) {
        uint64_t sl = seed_target;
        if (use_xfm) sl = align_to_token_boundary(stream_ptr, stream_size, sl, dict);
        if (sl > 0 && sl < stream_size - 65536ULL && sl <= UINT32_MAX) {
            seed_len = (uint32_t)sl;
            ranges.push_back({0, seed_len});
            const uint64_t rem = stream_size - seed_len;
            uint64_t prev_off = seed_len;
            for (uint32_t i = 0; i < npar; ++i) {
                uint64_t target = seed_len + (rem * (i + 1)) / npar;
                uint64_t end = (i + 1 == npar)
                                   ? stream_size
                                   : (use_xfm ? align_to_token_boundary(stream_ptr, stream_size, target, dict) : target);
                if (end > prev_off) {
                    ranges.push_back({prev_off, (uint32_t)(end - prev_off)});
                    prev_off = end;
                }
            }
        }
    }

    if (ranges.empty()) {
        seed_len = 0;
        if (npar <= 1) {
            ranges.push_back({0, (uint32_t)stream_size});
        } else {
            uint64_t prev_off = 0;
            for (uint32_t i = 0; i < npar; ++i) {
                uint64_t target = (stream_size * (i + 1)) / npar;
                uint64_t end = (i + 1 == npar)
                                   ? stream_size
                                   : (use_xfm ? align_to_token_boundary(stream_ptr, stream_size, target, dict) : target);
                if (end > prev_off) {
                    ranges.push_back({prev_off, (uint32_t)(end - prev_off)});
                    prev_off = end;
                }
            }
        }
    }
    uint32_t nblocks = (uint32_t)ranges.size();

    uint16_t eff_bits = use_xfm ? cfg.cm_bits : 0;
    int eff_lr = use_xfm ? cfg.lr_shift : 7;
    int eff_apm = use_xfm ? cfg.apm_rate : 7;

    std::vector<std::vector<uint8_t>> comp_blocks(nblocks);
    std::vector<uint8_t> block_methods(nblocks,0);
    if (seed_len > 0 && nblocks > 1) {
        std::unique_ptr<Predictor> seed_pred;
        comp_blocks[0] = compress_block_capture(
            stream_ptr, seed_len, level, use_xfm ? &dict : nullptr,
            eff_bits, eff_lr, eff_apm, seed_pred);
        block_methods[0] = METHOD_CM;
        seed_pred->set_seed_match_clone(true);

        std::atomic<uint32_t> next_blk{1};
        int nworkers = (int)std::min<uint32_t>(threads, nblocks - 1);
        std::vector<std::thread> workers;
        workers.reserve(nworkers);
        for (int w = 0; w < nworkers; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    uint32_t bi = next_blk.fetch_add(1);
                    if (bi >= nblocks) break;
                    EncodedBlock eb = encode_block_auto_seeded(
                        stream_ptr, seed_len, stream_ptr + ranges[bi].off, ranges[bi].len, level,
                        use_xfm ? &dict : nullptr, eff_bits, eff_lr, eff_apm, !use_xfm, *seed_pred);
                    block_methods[bi]=eb.method; comp_blocks[bi]=std::move(eb.payload);
                }
            });
        }
        for (auto &th : workers) th.join();
    } else {
        std::atomic<uint32_t> next_blk{0};
        int nworkers = (int)std::min<uint32_t>(threads, nblocks);
        std::vector<std::thread> workers;
        workers.reserve(nworkers);
        for (int w = 0; w < nworkers; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    uint32_t bi = next_blk.fetch_add(1);
                    if (bi >= nblocks) break;
                    EncodedBlock eb = encode_block_auto(
                        stream_ptr + ranges[bi].off, ranges[bi].len, level,
                        use_xfm ? &dict : nullptr, eff_bits, eff_lr, eff_apm, !use_xfm);
                    block_methods[bi]=eb.method; comp_blocks[bi]=std::move(eb.payload);
                }
            });
        }
        for (auto &th : workers) th.join();
    }

    // Serialize framed archive.  Version 6 uses compact variable-length sizes;
    // bit 1 of the flag byte explicitly marks warm-seeded layouts.
    std::vector<uint8_t> header;
    write_u32(header, MAGIC);
    header.push_back(FORMAT_VERSION);
    header.push_back((uint8_t)level);
    header.push_back((uint8_t)((use_xfm ? 1u : 0u) | (seed_len > 0 ? 2u : 0u)));
    header.push_back((uint8_t)((eff_lr & 15) | ((eff_apm & 15) << 4)));
    write_uv64(header, fsize);
    if (use_xfm) {
        write_u16(header, eff_bits);
        write_uv64(header, stream_size);
        write_uv64(header, (uint32_t)dict_raw.size());
        write_uv64(header, (uint32_t)dict_comp.size());
    }
    write_uv64(header, nblocks);
    if (seed_len > 0) write_uv64(header, seed_len);
    for (uint32_t i = 0; i < nblocks; ++i) {
        write_uv64(header, ranges[i].len);
        write_uv64(header, (uint32_t)comp_blocks[i].size());
        header.push_back(block_methods[i]);
    }

    uint64_t total_comp = header.size() + (use_xfm ? dict_comp.size() : 0);
    for (uint32_t i = 0; i < nblocks; ++i) total_comp += comp_blocks[i].size();

    result.data.clear();
    result.data.reserve((size_t)total_comp);
    result.data.insert(result.data.end(), header.begin(), header.end());
    if (use_xfm && !dict_comp.empty()) result.data.insert(result.data.end(), dict_comp.begin(), dict_comp.end());
    for (uint32_t i = 0; i < nblocks; ++i) result.data.insert(result.data.end(), comp_blocks[i].begin(), comp_blocks[i].end());
    const uint64_t payload_checksum = fnv1a_bytes(data.data(), data.size());
    for (int i = 0; i < 8; ++i) result.data.push_back((uint8_t)(payload_checksum >> (i * 8)));
    const uint64_t archive_checksum = fnv1a_bytes(result.data.data(), result.data.size());
    for (int i = 0; i < 8; ++i) result.data.push_back((uint8_t)(archive_checksum >> (i * 8)));

    int nmods = 0;
    for (int m = 0; m < NUM_MODS; ++m) if (!dict.mod_prefixes[m].empty()) ++nmods;
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double shrink = stream_size ? (double)fsize / (double)stream_size : 1.0;
    result.seconds = dt;
    if (verbose) {
        std::fprintf(stderr,
            "COMPRESSED raw=%llu xfm=%llu (%.2fx) dict=%zu/%zuB(n1=%zu,n2=%zu,p2=%zu,mods=%d,esc=%d) "
            "comp=%llu (%.4f bpb, %.2f%%) xfm_t=%.3fs tot_t=%.3fs (%.2f MB/s) [active=%d bits=%u]\n",
            (unsigned long long)fsize, (unsigned long long)stream_size, shrink,
            dict_comp.size(), dict_raw.size(), dict.dict1.size(), dict.dict2.size(),
            dict.p2, nmods, (int)dict.has_esc,
            (unsigned long long)total_comp,
            fsize ? 8.0 * total_comp / fsize : 0.0,
            fsize ? 100.0 * total_comp / fsize : 0.0,
            dt_xfm, dt, fsize / std::max(dt, 1e-9) / 1e6,
            (int)use_xfm, (unsigned)eff_bits);
    }
    return true;
}

struct DecompressResult {
    std::vector<uint8_t> data;
    double seconds = 0.0;
};

struct ThreadJoiner {
    std::vector<std::thread> workers;
    ~ThreadJoiner() {
        for (auto &th : workers) if (th.joinable()) th.join();
    }
    void join_all() {
        for (auto &th : workers) if (th.joinable()) th.join();
    }
};

static bool decompress_memory_impl_inner(const std::vector<uint8_t> &comp, int threads,
                                        DecompressResult &result, bool verbose) {
    size_t csize = comp.size();
    if (threads < 1) threads = 1;

    auto t0 = std::chrono::steady_clock::now();
    if (csize < 8 || read_u32(comp.data()) != MAGIC) {
        std::fprintf(stderr, "invalid pipr archive\n");
        return false;
    }
    uint8_t ver = comp[4];
    int level = comp[5];
    bool use_xfm = (comp[6] & 1u) != 0;
    uint8_t rates = comp[7];
    if (ver != 4 && ver != 5 && ver != FORMAT_VERSION) {
        std::fprintf(stderr, "unsupported format version %u\n", ver);
        return false;
    }
    uint64_t expected_checksum = 0;
    const size_t archive_size = csize;
    if (ver >= 6) {
        if (csize < 25) {
            std::fprintf(stderr, "truncated archive checksum\n");
            return false;
        }
        expected_checksum = read_u64(comp.data() + csize - 16);
        const uint64_t expected_archive_checksum = read_u64(comp.data() + csize - 8);
        if (fnv1a_bytes(comp.data(), csize - 8) != expected_archive_checksum) {
            std::fprintf(stderr, "archive checksum mismatch\n");
            return false;
        }
        csize -= 16;
    }
    if ((comp[6] & 0xfcu) != 0 || level < 0 || (level & ~(15 | TWO_SPEED_LEVEL_FLAG)) != 0 || (level & 15) > 2) {
        std::fprintf(stderr, "unsupported archive flags/level\n");
        return false;
    }
    int lr_shift = rates & 15;
    int apm_rate = (rates >> 4) & 15;
    if (lr_shift == 0) lr_shift = 7;
    if (apm_rate == 0) apm_rate = 7;

    size_t off = 8;
    uint64_t raw_size = 0;
    uint64_t stream_size = 0;
    uint16_t cm_bits = 0;
    uint32_t dict_raw_len = 0, dict_comp_len = 0;
    uint32_t nblocks = 0;
    uint32_t seed_len = 0;
    const bool seed_flag = (comp[6] & 2u) != 0;

    if (ver >= 6) {
        uint64_t v = 0;
        if (!read_uv64(comp.data(), csize, off, v)) { std::fprintf(stderr, "truncated size header\n"); return false; }
        raw_size = v;
        stream_size = raw_size;
        if (use_xfm) {
            if (off + 2 > csize) { std::fprintf(stderr, "truncated xfm header\n"); return false; }
            cm_bits = read_u16(comp.data() + off); off += 2;
            if (!read_uv64(comp.data(), csize, off, v)) { std::fprintf(stderr, "truncated xfm header\n"); return false; }
            stream_size = v;
            if (!read_uv64(comp.data(), csize, off, v) || v > UINT32_MAX) { std::fprintf(stderr, "truncated dictionary header\n"); return false; }
            dict_raw_len = (uint32_t)v;
            if (!read_uv64(comp.data(), csize, off, v) || v > UINT32_MAX) { std::fprintf(stderr, "truncated dictionary header\n"); return false; }
            dict_comp_len = (uint32_t)v;
        }
        if (!read_uv64(comp.data(), csize, off, v) || v == 0 || v > 1000000) { std::fprintf(stderr, "truncated block count\n"); return false; }
        nblocks = (uint32_t)v;
        if (seed_flag) {
            if (!read_uv64(comp.data(), csize, off, v) || v > UINT32_MAX) { std::fprintf(stderr, "truncated seed header\n"); return false; }
            seed_len = (uint32_t)v;
        }
    } else {
        if (off + 8 > csize) { std::fprintf(stderr, "truncated size header\n"); return false; }
        raw_size = read_u64(comp.data() + off); off += 8;
        stream_size = raw_size;
        if (use_xfm) {
            if (off + 18 > csize) { std::fprintf(stderr, "truncated xfm header\n"); return false; }
            cm_bits = read_u16(comp.data() + off); off += 2;
            stream_size = read_u64(comp.data() + off); off += 8;
            dict_raw_len = read_u32(comp.data() + off); off += 4;
            dict_comp_len = read_u32(comp.data() + off); off += 4;
        }
        if (off + 4 > csize) { std::fprintf(stderr, "truncated block count\n"); return false; }
        nblocks = read_u32(comp.data() + off); off += 4;
        if (ver >= 5) {
            if (off + 4 > csize) { std::fprintf(stderr, "truncated seed header\n"); return false; }
            seed_len = read_u32(comp.data() + off); off += 4;
        }
    }

    if (nblocks == 0 || raw_size > (uint64_t)SIZE_MAX || stream_size > (uint64_t)SIZE_MAX ||
        raw_size >= PIPR_FASTCM_MAX_DECODE_BYTES || stream_size >= PIPR_FASTCM_MAX_DECODE_BYTES ||
        (uint64_t)dict_raw_len >= PIPR_FASTCM_MAX_DECODE_BYTES) {
        std::fprintf(stderr, "unreasonable archive geometry\n");
        return false;
    }
    const uint64_t min_table_entry = (ver >= 6) ? 3u : 9u;
    if ((uint64_t)nblocks > (uint64_t)csize / min_table_entry + 1u) {
        std::fprintf(stderr, "unreasonable block count\n");
        return false;
    }
    if (use_xfm) {
        if (dict_comp_len == 0 || dict_raw_len == 0 || dict_comp_len > csize ||
            (uint64_t)dict_raw_len > (uint64_t)dict_comp_len * 4096u + 65536u) {
            std::fprintf(stderr, "unreasonable dictionary geometry\n");
            return false;
        }
    } else if (dict_raw_len != 0 || dict_comp_len != 0) {
        std::fprintf(stderr, "corrupt dictionary header\n");
        return false;
    }

    struct BlockMeta { uint64_t raw_off; uint32_t raw_len; size_t comp_off; uint32_t comp_len; uint8_t method; };
    std::vector<BlockMeta> metas(nblocks);
    uint64_t roff = 0;
    size_t payload_off = 0;

    if (ver >= 6) {
        for (uint32_t i = 0; i < nblocks; ++i) {
            uint64_t rl = 0, cl = 0;
            if (!read_uv64(comp.data(), csize, off, rl) || rl > UINT32_MAX ||
                !read_uv64(comp.data(), csize, off, cl) || cl > UINT32_MAX || off >= csize) {
                std::fprintf(stderr, "truncated block table\n");
                return false;
            }
            uint8_t meth = comp[off++];
            if (!compressed_block_geometry_ok(meth, (uint32_t)rl, (uint32_t)cl)) {
                std::fprintf(stderr, "impossible compressed block geometry\n");
                return false;
            }
            metas[i].raw_off = roff;
            metas[i].raw_len = (uint32_t)rl;
            metas[i].comp_len = (uint32_t)cl;
            metas[i].method = meth;
            roff += rl;
        }
        payload_off = off;
    } else {
        if (off + (size_t)nblocks * 9 > csize) { std::fprintf(stderr, "truncated block table\n"); return false; }
        payload_off = off + (size_t)nblocks * 9;
        for (uint32_t i = 0; i < nblocks; ++i) {
            uint32_t rl = read_u32(comp.data() + off + i * 9);
            uint32_t cl = read_u32(comp.data() + off + i * 9 + 4);
            uint8_t meth = comp[off + i * 9 + 8];
            if (!compressed_block_geometry_ok(meth, rl, cl)) {
                std::fprintf(stderr, "impossible compressed block geometry\n");
                return false;
            }
            metas[i] = {roff, rl, 0, cl, meth};
            roff += rl;
        }
    }

    size_t dict_off = payload_off;
    if ((use_xfm && (size_t)dict_comp_len > csize - payload_off) || payload_off > csize) {
        std::fprintf(stderr, "corrupt archive payload geometry\n");
        return false;
    }
    size_t coff = payload_off + (use_xfm ? (size_t)dict_comp_len : 0);
    for (uint32_t i = 0; i < nblocks; ++i) {
        if ((size_t)metas[i].comp_len > csize - std::min(coff, csize)) {
            std::fprintf(stderr, "corrupt archive payload geometry\n");
            return false;
        }
        metas[i].comp_off = coff;
        coff += metas[i].comp_len;
    }
    if (roff != stream_size || coff != csize) {
        std::fprintf(stderr, "corrupt archive block table\n");
        return false;
    }

    DynDict dict;
    if (use_xfm) {
        std::vector<uint8_t> dict_raw(dict_raw_len);
        if (!decompress_block(comp.data() + dict_off, dict_comp_len, dict_raw.data(), dict_raw_len, -1, nullptr, 0, 7, 7)) {
            std::fprintf(stderr, "corrupt dictionary payload\n");
            return false;
        }
        if (!deserialize_dict(dict_raw.data(), dict_raw.size(), dict)) {
            std::fprintf(stderr, "corrupt dictionary\n");
            return false;
        }
    }

    if (seed_len > 0 && (nblocks < 2 || metas[0].raw_len != seed_len || seed_len >= stream_size)) {
        std::fprintf(stderr, "corrupt seed block\n");
        return false;
    }

    std::vector<uint8_t> stream_out(stream_size);
    std::atomic<bool> decode_fail{false};
    std::atomic<bool> worker_memory_error{false};
    int nworkers = 1;
    if (seed_len > 0) {
        if (metas[0].method != METHOD_CM) {
            std::fprintf(stderr, "corrupt seed block method\n");
            return false;
        }
        std::unique_ptr<Predictor> seed_pred;
        if (!decompress_block_capture(comp.data() + metas[0].comp_off, metas[0].comp_len,
                                      stream_out.data(), seed_len, level,
                                      use_xfm ? &dict : nullptr, use_xfm ? cm_bits : 0,
                                      lr_shift, apm_rate, seed_pred)) {
            std::fprintf(stderr, "corrupt seed payload\n");
            return false;
        }
        seed_pred->set_seed_match_clone(true);

        std::atomic<uint32_t> next_blk{1};
        nworkers = (int)std::min<uint32_t>(threads, nblocks - 1);
        auto decode_worker = [&]() {
            try {
                while (!decode_fail.load()) {
                    uint32_t bi = next_blk.fetch_add(1);
                    if (bi >= nblocks) break;
                    const auto &m = metas[bi];
                    bool ok = true;
                    if (m.method == METHOD_CM) {
                        ok = decompress_block_seeded(stream_out.data(), seed_len,
                                                     comp.data() + m.comp_off, m.comp_len,
                                                     stream_out.data() + m.raw_off, m.raw_len,
                                                     *seed_pred);
                    } else {
                        ok = decode_block_auto(m.method, comp.data() + m.comp_off, m.comp_len,
                                               stream_out.data() + m.raw_off, m.raw_len, level,
                                               use_xfm ? &dict : nullptr, use_xfm ? cm_bits : 0,
                                               lr_shift, apm_rate);
                    }
                    if (!ok) decode_fail.store(true);
                }
            } catch (const std::bad_alloc &) {
                worker_memory_error = true;
                decode_fail = true;
            } catch (...) {
                decode_fail = true;
            }
        };
        if (nworkers == 1) {
            decode_worker();
        } else {
            ThreadJoiner workers;
            workers.workers.reserve(nworkers);
            for (int w = 0; w < nworkers; ++w) workers.workers.emplace_back(decode_worker);
            workers.join_all();
        }
    } else {
        std::atomic<uint32_t> next_blk{0};
        nworkers = (int)std::min<uint32_t>(threads, nblocks);
        auto decode_worker = [&]() {
            try {
                while (!decode_fail.load()) {
                    uint32_t bi = next_blk.fetch_add(1);
                    if (bi >= nblocks) break;
                    const auto &m = metas[bi];
                    if (!decode_block_auto(m.method, comp.data() + m.comp_off, m.comp_len,
                                           stream_out.data() + m.raw_off, m.raw_len, level,
                                           use_xfm ? &dict : nullptr, use_xfm ? cm_bits : 0, lr_shift, apm_rate)) decode_fail.store(true);
                }
            } catch (const std::bad_alloc &) {
                worker_memory_error = true;
                decode_fail = true;
            } catch (...) {
                decode_fail = true;
            }
        };
        if (nworkers == 1) {
            decode_worker();
        } else {
            ThreadJoiner workers;
            workers.workers.reserve(nworkers);
            for (int w = 0; w < nworkers; ++w) workers.workers.emplace_back(decode_worker);
            workers.join_all();
        }
    }
    if (decode_fail.load()) {
        std::fprintf(stderr, worker_memory_error.load() ? "decompression memory limit reached\n" : "block decode failed\n");
        return false;
    }

    std::vector<uint8_t> final_out;
    if (use_xfm) {
        if (!inverse_transform(stream_out.data(), stream_out.size(), dict, final_out, raw_size)) {
            std::fprintf(stderr, "inverse transform failed\n");
            return false;
        }
    }

    if (use_xfm) result.data = std::move(final_out);
    else result.data = std::move(stream_out);
    if (ver >= 6 && fnv1a_bytes(result.data.data(), result.data.size()) != expected_checksum) {
        std::fprintf(stderr, "payload checksum mismatch\n");
        result.data.clear();
        return false;
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    result.seconds = dt;
    if (verbose) {
        std::fprintf(stderr,
            "DECOMPRESSED comp=%zu raw=%llu blocks=%u threads=%d time=%.3fs (%.2f MB/s)\n",
            archive_size, (unsigned long long)raw_size, nblocks, nworkers, dt, raw_size / std::max(dt, 1e-9) / 1e6);
    }
    return true;
}

static bool decompress_memory_impl(const std::vector<uint8_t> &comp, int threads,
                                   DecompressResult &result, bool verbose) {
    try {
        return decompress_memory_impl_inner(comp, threads, result, verbose);
    } catch (const std::bad_alloc &) {
        std::fprintf(stderr, "decompression memory limit reached\n");
        return false;
    } catch (...) {
        std::fprintf(stderr, "decompression failed\n");
        return false;
    }
}

inline bool compress_memory(const uint8_t *in, size_t in_len, int threads,
                            CompressResult &out) {
    std::vector<uint8_t> input(in, in + in_len);
    XfmConfig cfg;
    return compress_memory_impl(input, threads, 2 | TWO_SPEED_LEVEL_FLAG, 0, cfg, out, false);
}

inline bool decompress_memory(const uint8_t *in, size_t in_len, int threads,
                              DecompressResult &out) {
    try {
        std::vector<uint8_t> comp(in, in + in_len);
        return decompress_memory_impl(comp, threads, out, false);
    } catch (const std::bad_alloc &) {
        std::fprintf(stderr, "decompression memory limit reached\n");
        return false;
    }
}

#ifndef PIPR_EMBEDDED_LIB
static int run_compress(const std::string &inpath, const std::string &outpath,
                        int threads, int level, uint64_t block_size, uint64_t max_bytes,
                        const XfmConfig &cfg) {
    std::ifstream fin(inpath, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", inpath.c_str()); return 1; }
    uint64_t fsize = (uint64_t)fin.tellg();
    if (max_bytes > 0 && max_bytes < fsize) fsize = max_bytes;
    fin.seekg(0);
    std::vector<uint8_t> data(fsize);
    if (fsize > 0) fin.read((char *)data.data(), (std::streamsize)fsize);
    fin.close();
    CompressResult res;
    if (!compress_memory_impl(data, threads, level, block_size, cfg, res, true)) return 1;
    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (!res.data.empty()) fout.write((const char *)res.data.data(), (std::streamsize)res.data.size());
    return fout ? 0 : 1;
}

static int run_decompress(const std::string &inpath, const std::string &outpath, int threads) {
    std::ifstream fin(inpath, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", inpath.c_str()); return 1; }
    size_t csize = (size_t)fin.tellg();
    fin.seekg(0);
    std::vector<uint8_t> comp(csize);
    if (csize > 0) fin.read((char *)comp.data(), (std::streamsize)csize);
    fin.close();
    DecompressResult res;
    if (!decompress_memory_impl(comp, threads, res, true)) return 1;
    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (!res.data.empty()) fout.write((const char *)res.data.data(), (std::streamsize)res.data.size());
    return fout ? 0 : 1;
}
#endif // PIPR_EMBEDDED_LIB

} // namespace pipr_fastcm

#ifndef PIPR_EMBEDDED_LIB
static pipr_fastcm::CodeOrder parse_order(const std::string &o) {
    if (o == "freq") return pipr_fastcm::CodeOrder::Freq;
    if (o == "alpha") return pipr_fastcm::CodeOrder::Alpha;
    if (o == "suffix") return pipr_fastcm::CodeOrder::Suffix;
    if (o == "class_freq") return pipr_fastcm::CodeOrder::ClassFreq;
    if (o == "class_alpha") return pipr_fastcm::CodeOrder::ClassAlpha;
    std::fprintf(stderr, "unknown order %s\n", o.c_str());
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage: %s c|d <in> <out> [--threads N] [--level 0|1|2] [--block-mb M] [--max-bytes B]\n"
            "          [--xfm none|subword|subword_dual|subword_fold] [--order1 O] [--order2 O]\n"
            "          [--max-p2 P] [--max-n2 N] [--min-freq1 F] [--min-freq2 F] [--min-save S]\n"
            "          [--reclaim 0|1|2] [--brackets 0|1] [--cm-bits M] [--lr-shift L] [--apm-rate R]\n",
            argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::string inpath = argv[2];
    std::string outpath = argv[3];
    int threads = (int)std::thread::hardware_concurrency();
    if (threads < 1) threads = 1;
    int level = 2 | pipr_fastcm::TWO_SPEED_LEVEL_FLAG;
    uint64_t block_size = 0;
    uint64_t max_bytes = 0;
    pipr_fastcm::XfmConfig cfg;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--level" && i + 1 < argc) level = std::atoi(argv[++i]);
        else if (a == "--block-mb" && i + 1 < argc) block_size = (uint64_t)std::atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (a == "--max-bytes" && i + 1 < argc) max_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (a == "--xfm" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "none") cfg.mode = pipr_fastcm::XfmMode::None;
            else if (m == "subword") cfg.mode = pipr_fastcm::XfmMode::Subword;
            else if (m == "subword_dual") cfg.mode = pipr_fastcm::XfmMode::SubwordDual;
            else if (m == "subword_fold") cfg.mode = pipr_fastcm::XfmMode::SubwordFold;
            else { std::fprintf(stderr, "unknown xfm %s\n", m.c_str()); return 1; }
        } else if (a == "--order1" && i + 1 < argc) cfg.order1 = parse_order(argv[++i]);
        else if (a == "--order2" && i + 1 < argc) cfg.order2 = parse_order(argv[++i]);
        else if (a == "--max-mods" && i + 1 < argc) cfg.max_mods = std::atoi(argv[++i]);
        else if (a == "--max-p2" && i + 1 < argc) cfg.max_p2 = std::atoi(argv[++i]);
        else if (a == "--max-n2" && i + 1 < argc) cfg.max_n2 = std::atoi(argv[++i]);
        else if (a == "--min-freq1" && i + 1 < argc) cfg.min_freq1 = std::atoi(argv[++i]);
        else if (a == "--min-freq2" && i + 1 < argc) cfg.min_freq2 = std::atoi(argv[++i]);
        else if (a == "--min-save" && i + 1 < argc) cfg.min_save_2b = std::atoi(argv[++i]);
        else if (a == "--reclaim" && i + 1 < argc) cfg.reclaim_mode = std::atoi(argv[++i]);
        else if (a == "--brackets" && i + 1 < argc) cfg.merge_brackets = (std::atoi(argv[++i]) != 0);
        else if (a == "--cm-bits" && i + 1 < argc) cfg.cm_bits = (uint16_t)std::atoi(argv[++i]);
        else if (a == "--lr-shift" && i + 1 < argc) cfg.lr_shift = std::atoi(argv[++i]);
        else if (a == "--apm-rate" && i + 1 < argc) cfg.apm_rate = std::atoi(argv[++i]);
    }
    if (mode == "c") return pipr_fastcm::run_compress(inpath, outpath, threads, level, block_size, max_bytes, cfg);
    if (mode == "d") return pipr_fastcm::run_decompress(inpath, outpath, threads);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
#endif // PIPR_EMBEDDED_LIB
