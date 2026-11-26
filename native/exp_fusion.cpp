// pipr v2 FUSION — Dynamic Reversible Subword/Token Pre-Transform + CMTurbo-grade Context Mixing
// Combines Track 2's proven byte-for-byte subword transform front-end with Track 3's
// adaptive-learning-rate mixers, meta-mixing, adaptive APM, and cache-conscious CM ideas.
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
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PIPR_NEON 1
#else
#define PIPR_NEON 0
#endif

// Compile-time fusion ablation switches (all ON in the shipping default unless noted).
#ifndef FUS_USE_NEW_STATETABLE
#define FUS_USE_NEW_STATETABLE 1
#endif
#ifndef FUS_USE_COUNT_DIRECT
#define FUS_USE_COUNT_DIRECT 0
#endif
#ifndef FUS_USE_ADAPTIVE_LR
#define FUS_USE_ADAPTIVE_LR 1
#endif
#ifndef FUS_USE_TOP3
#define FUS_USE_TOP3 1
#endif
#ifndef FUS_TOP3_LANES
#define FUS_TOP3_LANES 0xffff
#endif
#ifndef FUS_INPUT_MASK
#define FUS_INPUT_MASK 0xffff
#endif
#ifndef FUS_USE_DSEL
#define FUS_USE_DSEL 0
#endif
#ifndef FUS_DSEL_SHIFT
#define FUS_DSEL_SHIFT 1
#endif
#ifndef FUS_REP3
#define FUS_REP3 0
#endif
#ifndef FUS_REP5
#define FUS_REP5 0
#endif
#ifndef FUS_REP6
#define FUS_REP6 0
#endif
#ifndef FUS_REP10
#define FUS_REP10 0
#endif
#ifndef FUS_REP15
#define FUS_REP15 0
#endif
#ifndef FUS_O0_SHIFT
#define FUS_O0_SHIFT 1
#endif
#ifndef FUS_O1_SHIFT
#define FUS_O1_SHIFT 1
#endif
#ifndef FUS_USE_MSLOW
#define FUS_USE_MSLOW 1
#endif
#ifndef FUS_MS_O0_SHIFT
#define FUS_MS_O0_SHIFT 5
#endif
#ifndef FUS_MS_O1_SHIFT
#define FUS_MS_O1_SHIFT 5
#endif
#ifndef FUS_MS_O1T_SHIFT
#define FUS_MS_O1T_SHIFT 6
#endif
#ifndef FUS_NIB_LIMIT
#define FUS_NIB_LIMIT 200
#endif
#ifndef FUS_USE_O2D
#define FUS_USE_O2D 0
#endif
#ifndef FUS_SM_FIXED_SHIFT
#define FUS_SM_FIXED_SHIFT 0
#endif
#ifndef FUS_USE_EXTRA_MIXERS
#define FUS_USE_EXTRA_MIXERS 1
#endif
#ifndef FUS_USE_METAMIX
#define FUS_USE_METAMIX 1
#endif
#ifndef FUS_USE_ADAPTIVE_APM
#define FUS_USE_ADAPTIVE_APM 1
#endif
#ifndef FUS_USE_APM3
#define FUS_USE_APM3 1
#endif

// Structural text/code lane family switches.  The shipping geometry adds one
// eight-lane experimental block (mixer inputs 32..39); disabling a family
// makes its inputs exactly zero and skips its per-bit update work.
#ifndef FUS_TL_TEXT
#define FUS_TL_TEXT 1
#endif
#ifndef FUS_TL_GAP
#define FUS_TL_GAP 1
#endif
#ifndef FUS_TL_SYNSKEL
#define FUS_TL_SYNSKEL 1
#endif
#ifndef FUS_TL_BALANCE
#define FUS_TL_BALANCE 1
#endif
#ifndef FUS_TL_UTF8
#define FUS_TL_UTF8 1
#endif
#ifndef FUS_TL_DMC
#define FUS_TL_DMC 1
#endif
#ifndef FUS_SYN_NEED
#define FUS_SYN_NEED 3
#endif
#ifndef FUS_DMC_NODE_BITS
#define FUS_DMC_NODE_BITS 18
#endif
#ifndef FUS_DMC_THRESHOLD
#define FUS_DMC_THRESHOLD 128
#endif

// Number of first-stage mixers that see the eight experimental lanes.  The
// remaining mixers keep the proven 32-lane geometry, reducing weight-row cache
// pressure while preserving orthogonal context views of the new evidence.
#ifndef FUS_WIDE_MIXERS
#define FUS_WIDE_MIXERS 6
#endif

// Adaptive subword-transform gate as an exact rational shrinkage test on
// xfm bytes plus half the serialized dictionary (the pre-existing dictionary
// cost estimate).  The canonical 7/4 gate keeps strongly compressible token
// streams such as code/math text, while rejecting weak wiki/XML shrinkage
// where tokenization perturbs the structural byte lanes.
#ifndef FUS_XFM_GATE_NUM
#define FUS_XFM_GATE_NUM 7
#endif
#ifndef FUS_XFM_GATE_DEN
#define FUS_XFM_GATE_DEN 4
#endif

// Adaptive first-stage mixer LR schedule, in CMTurbo's Q15/vqrdmulh units.
// lr=8192 is exactly equivalent to the pre-transform codec's fixed lr_shift=8.
#ifndef FUS_MIX_SCALE
#define FUS_MIX_SCALE 20000.0
#endif
#ifndef FUS_MIX_DECAY
#define FUS_MIX_DECAY 0.05
#endif
#ifndef FUS_MIX_FLOOR
#define FUS_MIX_FLOOR 1000.0
#endif
#ifndef FUS_MIX_MAX
#define FUS_MIX_MAX 22000
#endif

// Second-stage meta-mixer LR schedule. Meta-mixing is intentionally much slower.
#ifndef FUS_MIX_INIT
#define FUS_MIX_INIT 64
#endif
#ifndef FUS_META_SCALE
#define FUS_META_SCALE 4000.0
#endif
#ifndef FUS_META_DECAY
#define FUS_META_DECAY 0.20
#endif
#ifndef FUS_META_FLOOR
#define FUS_META_FLOOR 250.0
#endif
#ifndef FUS_META_MAX
#define FUS_META_MAX 4000
#endif

namespace pipr {

static constexpr uint32_t MAGIC = 0x52504950u; // "PIPR"
static constexpr uint8_t FORMAT_VERSION = 4;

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


// Demand-paged zero-initialized buffer used by the cache-conscious Top3 byte bank.
template <typename T>
class ZeroBuf {
public:
    ZeroBuf() = default;
    explicit ZeroBuf(size_t n) : n_(n) {
        if (n > 0) {
            ptr_ = static_cast<T *>(std::calloc(n, sizeof(T)));
            if (!ptr_) std::abort();
        }
    }
    ~ZeroBuf() { std::free(ptr_); }
    ZeroBuf(const ZeroBuf &) = delete;
    ZeroBuf &operator=(const ZeroBuf &) = delete;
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
    inline size_t bytes() const noexcept { return n_ * sizeof(T); }
private:
    T *ptr_ = nullptr;
    size_t n_ = 0;
};

// ---------------------------------------------------------------------------
// Global probability LUTs: stretch (p -> logit) and squash (logit -> p)
// ---------------------------------------------------------------------------
struct Tables {
    alignas(64) std::array<int16_t, 4096> stretch12;
    alignas(64) std::array<int16_t, 65536> stretch16;
    alignas(64) std::array<int16_t, 32> stretch_lo16;
    alignas(64) std::array<uint16_t, 4096> squash16;
    alignas(64) std::array<uint16_t, 1024> dt;
    alignas(64) std::array<int16_t, 1024> log256;
    alignas(64) std::array<int32_t, 256> mixer_lr;
    alignas(64) std::array<int32_t, 256> meta_lr;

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
        for (int i = 0; i < 32; ++i) {
            double pf = (i + 0.5) / 65536.0;
            double sv = std::log(pf / (1.0 - pf)) * 256.0;
            stretch_lo16[i] = (int16_t)std::clamp((int)std::llround(sv), -2048, 2047);
        }
        for (int i = 0; i < 1024; ++i) {
            dt[i] = (uint16_t)(16384 / (i + i + 3));
            log256[i] = (i == 0) ? 0 : (int16_t)std::llround(std::log((double)i) * 256.0);
        }
        for (int c = 0; c < 256; ++c) {
#if FUS_USE_ADAPTIVE_LR
            double scale = FUS_MIX_SCALE / ((double)c * FUS_MIX_DECAY + 1.0) + FUS_MIX_FLOOR;
            mixer_lr[c] = (int32_t)std::clamp((int)std::llround(scale), (int)FUS_MIX_FLOOR, (int)FUS_MIX_MAX);
            double mscale = FUS_META_SCALE / ((double)c * FUS_META_DECAY + 1.0) + FUS_META_FLOOR;
            meta_lr[c] = (int32_t)std::clamp((int)std::llround(mscale), (int)FUS_META_FLOOR, (int)FUS_META_MAX);
#else
            mixer_lr[c] = 8192; // exact fixed lr_shift=8 equivalent in vqrdmulh units
            meta_lr[c] = 8192;
#endif
        }
    }

    inline uint16_t squash(int d) const noexcept {
        if (d < -2048) return 1;
        if (d > 2047) return 65535;
        return squash16[d + 2048];
    }

    inline int stretch_p16(uint16_t p16) const noexcept {
        if (__builtin_expect(p16 < 32, 0)) return stretch_lo16[p16];
        if (__builtin_expect(p16 > 65503, 0)) return -stretch_lo16[65535 - p16];
        return stretch12[p16 >> 4];
    }
};

static const Tables G_TAB;

// ---------------------------------------------------------------------------
// Deterministic 256-state (n0, n1) bit-history state machine
// ---------------------------------------------------------------------------
struct StateTable {
    uint8_t next[256][2];
    uint16_t init_p12[256];
    uint8_t prio[256];

    StateTable() {
#if FUS_USE_NEW_STATETABLE
        // CMTurbo upgraded state machine: last-bit-aware small mixed counts and
        // aggressive regime-shift minority decay, kept in next[256][2] form.
        struct St { uint8_t n0, n1; int8_t last; };
        std::vector<St> st;
        st.reserve(256);
        st.push_back({0, 0, -1});
        for (int k = 1; k <= 42; ++k) {
            st.push_back({(uint8_t)k, 0, 0});
            st.push_back({0, (uint8_t)k, 1});
        }
        for (int n0 = 1; n0 <= 4; ++n0) {
            for (int n1 = 1; n1 <= 4; ++n1) {
                st.push_back({(uint8_t)n0, (uint8_t)n1, 0});
                st.push_back({(uint8_t)n0, (uint8_t)n1, 1});
            }
        }
        for (int k = 5; k <= 8; ++k) {
            st.push_back({(uint8_t)k, 1, 0});
            st.push_back({(uint8_t)k, 1, 1});
            st.push_back({1, (uint8_t)k, 0});
            st.push_back({1, (uint8_t)k, 1});
        }
        for (int k = 5; k <= 6; ++k) {
            st.push_back({(uint8_t)k, 2, 0});
            st.push_back({(uint8_t)k, 2, 1});
            st.push_back({2, (uint8_t)k, 0});
            st.push_back({2, (uint8_t)k, 1});
        }
        for (int n0 = 1; n0 <= 8; ++n0) {
            for (int n1 = 1; n1 <= 8; ++n1) {
                if (n0 <= 4 && n1 <= 4) continue;
                if ((n0 == 1 && n1 >= 5 && n1 <= 8) || (n1 == 1 && n0 >= 5 && n0 <= 8)) continue;
                if ((n0 == 2 && (n1 == 5 || n1 == 6)) || (n1 == 2 && (n0 == 5 || n0 == 6))) continue;
                st.push_back({(uint8_t)n0, (uint8_t)n1, -1});
            }
        }
        for (int k = 9; k <= 26; ++k) {
            st.push_back({(uint8_t)k, 1, -1});
            st.push_back({1, (uint8_t)k, -1});
        }
        for (int k = 9; k <= 18; ++k) {
            st.push_back({(uint8_t)k, 2, -1});
            st.push_back({2, (uint8_t)k, -1});
        }
        const int extras[][2] = {
            {9, 3}, {3, 9}, {11, 3}, {3, 11}, {14, 3}, {3, 14}, {18, 3}, {3, 18},
            {10, 5}, {5, 10}, {12, 4}, {4, 12}, {12, 8}, {8, 12}, {12, 12},
            {16, 6}, {6, 16}, {16, 12}, {12, 16},
        };
        for (auto &e : extras) if (st.size() < 256) st.push_back({(uint8_t)e[0], (uint8_t)e[1], -1});
        while (st.size() < 256) st.push_back({20, 20, -1});

        auto find_closest = [&](int t0, int t1, int last_bit) -> uint8_t {
            for (size_t i = 0; i < st.size(); ++i) {
                if (st[i].n0 == t0 && st[i].n1 == t1 && st[i].last == last_bit) return (uint8_t)i;
            }
            for (size_t i = 0; i < st.size(); ++i) {
                if (st[i].n0 == t0 && st[i].n1 == t1 && st[i].last == -1) return (uint8_t)i;
            }
            double p_target = (t1 + 0.5) / (t0 + t1 + 1.0);
            double tot_target = (double)(t0 + t1);
            int best = 0;
            double best_cost = 1e18;
            for (size_t i = 1; i < st.size(); ++i) {
                if ((t0 > 0 && st[i].n0 == 0) || (t1 > 0 && st[i].n1 == 0)) continue;
                double p = (st[i].n1 + 0.5) / (st[i].n0 + st[i].n1 + 1.0);
                double tot = (double)(st[i].n0 + st[i].n1);
                double dp = p - p_target;
                double dtot = (tot - tot_target) / (tot_target + 4.0);
                double lpen = (st[i].last != -1 && st[i].last != last_bit) ? 0.5 : 0.0;
                double cost = dp * dp * 200.0 + dtot * dtot + lpen;
                if (cost < best_cost) { best_cost = cost; best = (int)i; }
            }
            return (uint8_t)best;
        };

        for (int s = 0; s < 256; ++s) {
            int n0 = st[s].n0, n1 = st[s].n1;
            double bias = (st[s].last == 1) ? 0.15 : ((st[s].last == 0) ? -0.15 : 0.0);
            double p = (n1 + 0.5 + bias) / (n0 + n1 + 1.0);
            init_p12[s] = (uint16_t)std::clamp((int)std::llround(p * 4096.0), 1, 4095);
            prio[s] = (uint8_t)std::min(255, n0 + n1);
            {
                int a0 = n0 + 1, a1 = n1;
                if (n0 == 0 && n1 >= 4) a1 = 1 + (int)std::sqrt((double)n1 * 1.8);
                else if (a1 > 2) a1 = (a1 >> 1) + 1;
                else if (a1 > 0 && a0 > 26) a0 = (a0 >> 1) + 1;
                if (a0 > 42) a0 = 42;
                next[s][0] = find_closest(a0, a1, 0);
            }
            {
                int a0 = n0, a1 = n1 + 1;
                if (n1 == 0 && n0 >= 4) a0 = 1 + (int)std::sqrt((double)n0 * 1.8);
                else if (a0 > 2) a0 = (a0 >> 1) + 1;
                else if (a0 > 0 && a1 > 26) a1 = (a1 >> 1) + 1;
                if (a1 > 42) a1 = 42;
                next[s][1] = find_closest(a0, a1, 1);
            }
        }
#else
        struct Pair { uint8_t n0, n1; };
        std::vector<Pair> pairs;
        pairs.reserve(256);
        pairs.push_back({0, 0});
        for (int k = 1; k <= 40; ++k) {
            pairs.push_back({(uint8_t)k, 0});
            pairs.push_back({0, (uint8_t)k});
        }
        for (int n0 = 1; n0 <= 8; ++n0) {
            for (int n1 = 1; n1 <= 8; ++n1) pairs.push_back({(uint8_t)n0, (uint8_t)n1});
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
        for (auto &e : extras) if (pairs.size() < 256) pairs.push_back({(uint8_t)e[0], (uint8_t)e[1]});
        while (pairs.size() < 256) pairs.push_back({24, 24});

        auto find_closest = [&](int t0, int t1) -> uint8_t {
            for (size_t i = 0; i < pairs.size(); ++i) if (pairs[i].n0 == t0 && pairs[i].n1 == t1) return (uint8_t)i;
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
                if (cost < best_cost) { best_cost = cost; best = (int)i; }
            }
            return (uint8_t)best;
        };

        for (int s = 0; s < 256; ++s) {
            int n0 = pairs[s].n0, n1 = pairs[s].n1;
            double p = (n1 + 0.5) / (n0 + n1 + 1.0);
            init_p12[s] = (uint16_t)std::clamp((int)std::llround(p * 4096.0), 1, 4095);
            prio[s] = (uint8_t)std::min(255, n0 + n1);
            int a0 = n0 + 1, a1 = n1;
            if (a1 > 2) a1 = (a1 >> 1) + 1;
            else if (a1 > 0 && a0 > 28) a0 = (a0 >> 1) + 1;
            if (a0 > 40) a0 = 40;
            next[s][0] = find_closest(a0, a1);
            a0 = n0; a1 = n1 + 1;
            if (a0 > 2) a0 = (a0 >> 1) + 1;
            else if (a0 > 0 && a1 > 28) a1 = (a1 >> 1) + 1;
            if (a1 > 40) a1 = 40;
            next[s][1] = find_closest(a0, a1);
        }
#endif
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
#if FUS_SM_FIXED_SHIFT
        pr = (uint32_t)((int)pr + (err >> FUS_SM_FIXED_SHIFT));
#else
        pr = (uint32_t)((int)pr + (((int64_t)err * G_TAB.dt[n]) >> 14));
#endif
        val = (pr << 10) | n;
    }

private:
    int limit_;
    int cxt_ = 0;
    std::vector<uint32_t> t_;
};

class DirectMap {
public:
#if FUS_USE_COUNT_DIRECT
    explicit DirectMap(int n, int shift = 5) : limit_(256), t_(n, 2048u << 20) {
        (void)shift;
    }

    inline int p12(int cx) noexcept {
        cxt_ = cx;
        return (int)(t_[cx] >> 20);
    }

    inline void update(int bit) noexcept {
        uint32_t &v = t_[cxt_];
        uint32_t n = v & 1023u;
        uint32_t pr = v >> 10;
        n += (n < (uint32_t)limit_);
        int target = bit ? ((1 << 22) - 1) : 0;
        int err = target - (int)pr;
        pr = (uint32_t)((int)pr + (((err >> 4) * (int)G_TAB.dt[n]) >> 10));
        v = (pr << 10) | n;
    }

private:
    int limit_;
    int cxt_ = 0;
    std::vector<uint32_t> t_;
#else
    explicit DirectMap(int n, int shift = 5) : shift_(shift), t_(n, 1u << 15) {}

    inline int p12(int cx) noexcept {
        cxt_ = cx;
        return std::clamp((int)(t_[cx] >> 4), 1, 4095);
    }

    inline void update(int bit) noexcept {
        uint16_t &pr = t_[cxt_];
        if (bit) pr += (uint16_t)((65535u - pr) >> shift_);
        else pr -= (uint16_t)(pr >> shift_);
    }

private:
    int shift_;
    int cxt_ = 0;
    std::vector<uint16_t> t_;
#endif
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
          sm_(256, sm_limit) {
        std::memset(table_.data(), 0, table_.size() * sizeof(NibbleBucket));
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
    std::vector<NibbleBucket> table_;
    StateMap sm_;
    uint8_t *cur_ = nullptr;
    uint8_t *st_ptr_ = nullptr;
};


// ---------------------------------------------------------------------------
// CMTurbo Top3 byte bank: sixteen orthogonal byte-oriented context models.
// Unlike nibble-state models, each lane keeps the top 3 successor bytes plus
// an escape count and updates the byte statistics only once per byte.
// ---------------------------------------------------------------------------
#if PIPR_NEON
static inline float32x4_t neon_ln256_4(uint32x4_t x) noexcept {
    float32x4_t fx = vcvtq_f32_u32(x);
    int32x4_t bits = vreinterpretq_s32_f32(fx);
    float32x4_t fe = vcvtq_f32_s32(vsubq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(127)));
    float32x4_t fm = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(bits, vdupq_n_s32(0x007FFFFF)), vdupq_n_s32(0x3F800000)));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.09886529f), fm, vdupq_n_f32(0.16404256f));
    p = vfmaq_f32(vdupq_n_f32(3.14829793f), fm, p);
    p = vfmaq_f32(vdupq_n_f32(-2.21347520f), fm, p);
    return vmulq_n_f32(vaddq_f32(fe, p), 177.445678f);
}

static inline int16x8_t neon_logit8(uint16x8_t a1, uint16x8_t a0) noexcept {
    float32x4_t dlo = vsubq_f32(neon_ln256_4(vmovl_u16(vget_low_u16(a1))), neon_ln256_4(vmovl_u16(vget_low_u16(a0))));
    float32x4_t dhi = vsubq_f32(neon_ln256_4(vmovl_u16(vget_high_u16(a1))), neon_ln256_4(vmovl_u16(vget_high_u16(a0))));
    int16x8_t r = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(dlo)), vqmovn_s32(vcvtnq_s32_f32(dhi)));
    return vminq_s16(vmaxq_s16(r, vdupq_n_s16(-2048)), vdupq_n_s16(2047));
}
#endif

struct alignas(32) Top3Bucket4 {
    uint8_t tags[4];
    uint8_t esc[4];
    uint8_t b[4][3];
    uint8_t c[4][3];
};

class Top3Bank16 {
public:
    static constexpr int N = 16;

    void init(const uint32_t (&l2)[N]) {
        for (int m = 0; m < N; ++m) {
            mask_[m] = (1u << l2[m]) - 1u;
            tab_[m] = ZeroBuf<Top3Bucket4>(1u << l2[m]);
        }
    }

    size_t mem_bytes() const noexcept {
        size_t s = 0;
        for (int m = 0; m < N; ++m) s += tab_[m].bytes();
        return s;
    }

    void reset_transient() noexcept {
        for (int m = 0; m < N; ++m) { cur_b_[m] = nullptr; cur_w_[m] = 0; }
        hit_mask_ = 0;
    }

    inline void prefetch(const uint64_t *h) const noexcept {
        for (int m = 0; m < N; ++m) {
            __builtin_prefetch(&tab_[m][h[m] & mask_[m]], 0, 3);
        }
    }

    inline void set_byte(const uint64_t *h) noexcept {
        alignas(16) uint8_t b0[16], b1[16], b2[16];
        alignas(16) uint8_t c0[16], c1[16], c2[16];
        alignas(16) uint16_t ev[16];
        uint32_t hmask = 0;

        for (int m = 0; m < N; ++m) {
            uint64_t hm = h[m];
            uint32_t idx = (uint32_t)(hm & mask_[m]);
            uint8_t tag = (uint8_t)((hm >> 24) ^ (hm >> 32));
            tag += (tag == 0);
            Top3Bucket4 &bk = tab_[m][idx];
            uint32_t t4;
            std::memcpy(&t4, bk.tags, 4);
            uint32_t x = t4 ^ ((uint32_t)tag * 0x01010101u);
            uint32_t hit = (x - 0x01010101u) & ~x & 0x80808080u;
            int w;
            if (__builtin_expect(hit != 0, 1)) {
                w = __builtin_ctz(hit) >> 3;
                b0[m] = bk.b[w][0]; b1[m] = bk.b[w][1]; b2[m] = bk.b[w][2];
                c0[m] = bk.c[w][0]; c1[m] = bk.c[w][1]; c2[m] = bk.c[w][2];
                // Higher order models have lower escape noise; esc scaled cleanly
                ev[m] = (uint16_t)(1u + (bk.esc[w] >> 1));
                hmask |= (1u << m);
            } else {
                w = 0;
                uint32_t bp = bk.tags[0] ? (uint32_t)bk.c[0][0] + bk.c[0][1] + bk.c[0][2] + 1u : 0u;
                for (int k = 1; k < 4; ++k) {
                    uint32_t pk = bk.tags[k] ? (uint32_t)bk.c[k][0] + bk.c[k][1] + bk.c[k][2] + 1u : 0u;
                    if (pk < bp) { bp = pk; w = k; }
                }
                bk.tags[w] = tag;
                bk.esc[w] = 0;
                bk.b[w][0] = bk.b[w][1] = bk.b[w][2] = 0;
                bk.c[w][0] = bk.c[w][1] = bk.c[w][2] = 0;
                b0[m] = b1[m] = b2[m] = 0;
                c0[m] = c1[m] = c2[m] = 0;
                ev[m] = 1;
            }
            cur_b_[m] = &bk;
            cur_w_[m] = (uint8_t)w;
        }
        hit_mask_ = hmask;
#if PIPR_NEON
        vtb0_ = vld1q_u8(b0); vtb1_ = vld1q_u8(b1); vtb2_ = vld1q_u8(b2);
        vac0_ = vld1q_u8(c0); vac1_ = vld1q_u8(c1); vac2_ = vld1q_u8(c2);
        ve_lo_ = vld1q_u16(ev); ve_hi_ = vld1q_u16(ev + 8);
#else
        std::memcpy(sb0_, b0, 16); std::memcpy(sb1_, b1, 16); std::memcpy(sb2_, b2, 16);
        std::memcpy(sc0_, c0, 16); std::memcpy(sc1_, c1, 16); std::memcpy(sc2_, c2, 16);
        std::memcpy(sev_, ev, 32);
#endif
    }

    inline void decay_esc() noexcept {
#if PIPR_NEON
        uint16x8_t v1 = vdupq_n_u16(1);
        ve_lo_ = vmaxq_u16(vshrq_n_u16(ve_lo_, 1), v1);
        ve_hi_ = vmaxq_u16(vshrq_n_u16(ve_hi_, 1), v1);
#else
        for (int m = 0; m < N; ++m) sev_[m] = std::max<uint16_t>(1, sev_[m] >> 1);
#endif
    }

#if PIPR_NEON
    inline void predict_vec(int16x8_t &out_lo, int16x8_t &out_hi) const noexcept {
        uint8x16_t m0 = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(vtb0_), 7));
        uint8x16_t m1 = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(vtb1_), 7));
        uint8x16_t m2 = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(vtb2_), 7));
        uint8x16_t a0 = vandq_u8(vac0_, m0), a1 = vandq_u8(vac1_, m1), a2 = vandq_u8(vac2_, m2);
        uint8x16_t z0 = vbicq_u8(vac0_, m0), z1 = vbicq_u8(vac1_, m1), z2 = vbicq_u8(vac2_, m2);

        uint16x8_t w1_lo = vaddq_u16(vaddw_u8(vaddl_u8(vget_low_u8(a0), vget_low_u8(a1)), vget_low_u8(a2)), ve_lo_);
        uint16x8_t w1_hi = vaddq_u16(vaddw_u8(vaddl_u8(vget_high_u8(a0), vget_high_u8(a1)), vget_high_u8(a2)), ve_hi_);
        uint16x8_t w0_lo = vaddq_u16(vaddw_u8(vaddl_u8(vget_low_u8(z0), vget_low_u8(z1)), vget_low_u8(z2)), ve_lo_);
        uint16x8_t w0_hi = vaddq_u16(vaddw_u8(vaddl_u8(vget_high_u8(z0), vget_high_u8(z1)), vget_high_u8(z2)), ve_hi_);

        out_lo = neon_logit8(w1_lo, w0_lo);
        out_hi = neon_logit8(w1_hi, w0_hi);
    }
#else
    inline void predict_scalar(int16_t *out) const noexcept {
        for (int m = 0; m < N; ++m) {
            uint32_t m0 = (sb0_[m] >> 7), m1 = (sb1_[m] >> 7), m2 = (sb2_[m] >> 7);
            uint32_t w1 = (m0 ? sc0_[m] : 0) + (m1 ? sc1_[m] : 0) + (m2 ? sc2_[m] : 0) + sev_[m];
            uint32_t w0 = (m0 ? 0 : sc0_[m]) + (m1 ? 0 : sc1_[m]) + (m2 ? 0 : sc2_[m]) + sev_[m];
            int d = (int)G_TAB.log256[std::min<uint32_t>(w1, 1023)] - (int)G_TAB.log256[std::min<uint32_t>(w0, 1023)];
            out[m] = (int16_t)std::clamp(d, -2048, 2047);
        }
    }
#endif

    inline void predict_all(int16_t *out) const noexcept {
#if PIPR_NEON
        int16x8_t lo, hi;
        predict_vec(lo, hi);
        vst1q_s16(out, lo);
        vst1q_s16(out + 8, hi);
#else
        predict_scalar(out);
#endif
    }

    inline void update_bit(int bit) noexcept {
#if PIPR_NEON
        uint8x16_t v80 = vdupq_n_u8(0x80u);
        uint8x16_t vbit = vdupq_n_u8(bit ? 0x80u : 0x00u);
        vac0_ = vandq_u8(vac0_, vceqq_u8(vandq_u8(vtb0_, v80), vbit));
        vac1_ = vandq_u8(vac1_, vceqq_u8(vandq_u8(vtb1_, v80), vbit));
        vac2_ = vandq_u8(vac2_, vceqq_u8(vandq_u8(vtb2_, v80), vbit));
        vtb0_ = vshlq_n_u8(vtb0_, 1);
        vtb1_ = vshlq_n_u8(vtb1_, 1);
        vtb2_ = vshlq_n_u8(vtb2_, 1);
#else
        for (int m = 0; m < N; ++m) {
            if (((sb0_[m] >> 7) & 1) != bit) sc0_[m] = 0;
            if (((sb1_[m] >> 7) & 1) != bit) sc1_[m] = 0;
            if (((sb2_[m] >> 7) & 1) != bit) sc2_[m] = 0;
            sb0_[m] <<= 1; sb1_[m] <<= 1; sb2_[m] <<= 1;
        }
#endif
    }

    inline void finish_byte(uint8_t nb) noexcept {
        for (int m = 0; m < N; ++m) {
            Top3Bucket4 &bk = *cur_b_[m];
            int w = cur_w_[m];
            uint8_t *b = bk.b[w];
            uint8_t *c = bk.c[w];
            if (c[0] && b[0] == nb) {
                if (c[0] < 246) c[0] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
            } else if (c[1] && b[1] == nb) {
                if (c[1] < 246) c[1] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[1] > c[0]) { std::swap(b[0], b[1]); std::swap(c[0], c[1]); }
            } else if (c[2] && b[2] == nb) {
                if (c[2] < 246) c[2] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[2] > c[1]) { std::swap(b[1], b[2]); std::swap(c[1], c[2]); }
            } else {
                if (bk.esc[w] < 250) ++bk.esc[w];
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[0] == 0) { b[0] = nb; c[0] = 3; }
                else if (c[1] == 0) { b[1] = nb; c[1] = 3; }
                else if (c[2] == 0) { b[2] = nb; c[2] = 3; }
                else {
                    if (c[2] <= 3) { b[2] = nb; c[2] = 3; }
                    else { c[2] >>= 1; }
                }
            }
        }
    }

    inline uint32_t hit_mask() const noexcept { return hit_mask_; }

private:
    uint32_t mask_[N] = {};
    ZeroBuf<Top3Bucket4> tab_[N];
    Top3Bucket4 *cur_b_[N] = {};
    uint8_t cur_w_[N] = {};
    uint32_t hit_mask_ = 0;
#if PIPR_NEON
    uint8x16_t vtb0_, vtb1_, vtb2_, vac0_, vac1_, vac2_;
    uint16x8_t ve_lo_, ve_hi_;
#else
    uint8_t sb0_[16]={}, sb1_[16]={}, sb2_[16]={};
    uint8_t sc0_[16]={}, sc1_[16]={}, sc2_[16]={};
    uint16_t sev_[16]={};
#endif
};


// Eight-byte-continuation companion bank for structural text/code contexts.
// This is the same top-3-successor discipline as Top3Bank16, narrowed to one
// NEON half-vector and extended with per-lane activity gates.  Inactive lanes
// emit exactly zero logits and do not insert/train contexts, reproducing the
// sleeping-expert discipline of the Rust structural lanes.
class Top3Bank8 {
public:
    static constexpr int N = 8;

    void init(const uint32_t (&l2)[N]) {
        for (int m = 0; m < N; ++m) {
            mask_[m] = (1u << l2[m]) - 1u;
            tab_[m] = ZeroBuf<Top3Bucket4>(1u << l2[m]);
        }
    }

    size_t mem_bytes() const noexcept {
        size_t s = 0;
        for (int m = 0; m < N; ++m) s += tab_[m].bytes();
        return s;
    }

    void reset_transient() noexcept {
        for (int m = 0; m < N; ++m) { cur_b_[m] = nullptr; cur_w_[m] = 0; }
        hit_mask_ = 0;
    }

    inline void prefetch(const uint64_t *h, uint32_t active_mask) const noexcept {
        for (int m = 0; m < N; ++m) {
            if ((active_mask >> m) & 1u) __builtin_prefetch(&tab_[m][h[m] & mask_[m]], 0, 3);
        }
    }

    inline void set_byte(const uint64_t *h, uint32_t active_mask) noexcept {
        alignas(8) uint8_t b0[8], b1[8], b2[8];
        alignas(8) uint8_t c0[8], c1[8], c2[8];
        alignas(16) uint16_t ev[8];
        uint32_t hmask = 0;

        for (int m = 0; m < N; ++m) {
            if (((active_mask >> m) & 1u) == 0) {
                b0[m] = b1[m] = b2[m] = 0;
                c0[m] = c1[m] = c2[m] = 0;
                ev[m] = 0;
                cur_b_[m] = nullptr;
                cur_w_[m] = 0;
                continue;
            }
            uint64_t hm = h[m];
            uint32_t idx = (uint32_t)(hm & mask_[m]);
            uint8_t tag = (uint8_t)((hm >> 24) ^ (hm >> 32));
            tag += (tag == 0);
            Top3Bucket4 &bk = tab_[m][idx];
            uint32_t t4;
            std::memcpy(&t4, bk.tags, 4);
            uint32_t x = t4 ^ ((uint32_t)tag * 0x01010101u);
            uint32_t hit = (x - 0x01010101u) & ~x & 0x80808080u;
            int w;
            if (__builtin_expect(hit != 0, 1)) {
                w = __builtin_ctz(hit) >> 3;
                b0[m] = bk.b[w][0]; b1[m] = bk.b[w][1]; b2[m] = bk.b[w][2];
                c0[m] = bk.c[w][0]; c1[m] = bk.c[w][1]; c2[m] = bk.c[w][2];
                ev[m] = (uint16_t)(1u + (bk.esc[w] >> 1));
                hmask |= (1u << m);
            } else {
                w = 0;
                uint32_t bp = bk.tags[0] ? (uint32_t)bk.c[0][0] + bk.c[0][1] + bk.c[0][2] + 1u : 0u;
                for (int k = 1; k < 4; ++k) {
                    uint32_t pk = bk.tags[k] ? (uint32_t)bk.c[k][0] + bk.c[k][1] + bk.c[k][2] + 1u : 0u;
                    if (pk < bp) { bp = pk; w = k; }
                }
                bk.tags[w] = tag;
                bk.esc[w] = 0;
                bk.b[w][0] = bk.b[w][1] = bk.b[w][2] = 0;
                bk.c[w][0] = bk.c[w][1] = bk.c[w][2] = 0;
                b0[m] = b1[m] = b2[m] = 0;
                c0[m] = c1[m] = c2[m] = 0;
                ev[m] = 1;
            }
            cur_b_[m] = &bk;
            cur_w_[m] = (uint8_t)w;
        }
        hit_mask_ = hmask;
#if PIPR_NEON
        vtb0_ = vld1_u8(b0); vtb1_ = vld1_u8(b1); vtb2_ = vld1_u8(b2);
        vac0_ = vld1_u8(c0); vac1_ = vld1_u8(c1); vac2_ = vld1_u8(c2);
        ve_ = vld1q_u16(ev);
#else
        std::memcpy(sb0_, b0, 8); std::memcpy(sb1_, b1, 8); std::memcpy(sb2_, b2, 8);
        std::memcpy(sc0_, c0, 8); std::memcpy(sc1_, c1, 8); std::memcpy(sc2_, c2, 8);
        std::memcpy(sev_, ev, 16);
#endif
    }

    inline void decay_esc() noexcept {
#if PIPR_NEON
        ve_ = vmaxq_u16(vshrq_n_u16(ve_, 1), vdupq_n_u16(1));
#else
        for (int m = 0; m < N; ++m) sev_[m] = std::max<uint16_t>(1, sev_[m] >> 1);
#endif
    }

#if PIPR_NEON
    inline int16x8_t predict_vec() const noexcept {
        uint8x8_t m0 = vreinterpret_u8_s8(vshr_n_s8(vreinterpret_s8_u8(vtb0_), 7));
        uint8x8_t m1 = vreinterpret_u8_s8(vshr_n_s8(vreinterpret_s8_u8(vtb1_), 7));
        uint8x8_t m2 = vreinterpret_u8_s8(vshr_n_s8(vreinterpret_s8_u8(vtb2_), 7));
        uint8x8_t a0 = vand_u8(vac0_, m0), a1 = vand_u8(vac1_, m1), a2 = vand_u8(vac2_, m2);
        uint8x8_t z0 = vbic_u8(vac0_, m0), z1 = vbic_u8(vac1_, m1), z2 = vbic_u8(vac2_, m2);

        uint16x8_t w1 = vaddq_u16(vaddw_u8(vaddl_u8(a0, a1), a2), ve_);
        uint16x8_t w0 = vaddq_u16(vaddw_u8(vaddl_u8(z0, z1), z2), ve_);
        return neon_logit8(w1, w0);
    }
#else
    inline void predict_scalar(int16_t *out) const noexcept {
        for (int m = 0; m < N; ++m) {
            uint32_t m0 = (sb0_[m] >> 7), m1 = (sb1_[m] >> 7), m2 = (sb2_[m] >> 7);
            uint32_t w1 = (m0 ? sc0_[m] : 0) + (m1 ? sc1_[m] : 0) + (m2 ? sc2_[m] : 0) + sev_[m];
            uint32_t w0 = (m0 ? 0 : sc0_[m]) + (m1 ? 0 : sc1_[m]) + (m2 ? 0 : sc2_[m]) + sev_[m];
            int d = (int)G_TAB.log256[std::min<uint32_t>(w1, 1023)] - (int)G_TAB.log256[std::min<uint32_t>(w0, 1023)];
            out[m] = (int16_t)std::clamp(d, -2048, 2047);
        }
    }
#endif

    inline void predict_all(int16_t *out) const noexcept {
#if PIPR_NEON
        vst1q_s16(out, predict_vec());
#else
        predict_scalar(out);
#endif
    }

    inline void update_bit(int bit) noexcept {
#if PIPR_NEON
        uint8x8_t v80 = vdup_n_u8(0x80u);
        uint8x8_t vbit = vdup_n_u8(bit ? 0x80u : 0x00u);
        vac0_ = vand_u8(vac0_, vceq_u8(vand_u8(vtb0_, v80), vbit));
        vac1_ = vand_u8(vac1_, vceq_u8(vand_u8(vtb1_, v80), vbit));
        vac2_ = vand_u8(vac2_, vceq_u8(vand_u8(vtb2_, v80), vbit));
        vtb0_ = vshl_n_u8(vtb0_, 1);
        vtb1_ = vshl_n_u8(vtb1_, 1);
        vtb2_ = vshl_n_u8(vtb2_, 1);
#else
        for (int m = 0; m < N; ++m) {
            if (((sb0_[m] >> 7) & 1) != bit) sc0_[m] = 0;
            if (((sb1_[m] >> 7) & 1) != bit) sc1_[m] = 0;
            if (((sb2_[m] >> 7) & 1) != bit) sc2_[m] = 0;
            sb0_[m] <<= 1; sb1_[m] <<= 1; sb2_[m] <<= 1;
        }
#endif
    }

    inline void finish_byte(uint8_t nb) noexcept {
        for (int m = 0; m < N; ++m) {
            if (!cur_b_[m]) continue;
            Top3Bucket4 &bk = *cur_b_[m];
            int w = cur_w_[m];
            uint8_t *b = bk.b[w];
            uint8_t *c = bk.c[w];
            if (c[0] && b[0] == nb) {
                if (c[0] < 246) c[0] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
            } else if (c[1] && b[1] == nb) {
                if (c[1] < 246) c[1] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[1] > c[0]) { std::swap(b[0], b[1]); std::swap(c[0], c[1]); }
            } else if (c[2] && b[2] == nb) {
                if (c[2] < 246) c[2] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[2] > c[1]) { std::swap(b[1], b[2]); std::swap(c[1], c[2]); }
            } else {
                if (bk.esc[w] < 250) ++bk.esc[w];
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[0] == 0) { b[0] = nb; c[0] = 3; }
                else if (c[1] == 0) { b[1] = nb; c[1] = 3; }
                else if (c[2] == 0) { b[2] = nb; c[2] = 3; }
                else {
                    if (c[2] <= 3) { b[2] = nb; c[2] = 3; }
                    else { c[2] >>= 1; }
                }
            }
        }
    }

    inline uint32_t hit_mask() const noexcept { return hit_mask_; }

private:
    uint32_t mask_[N] = {};
    ZeroBuf<Top3Bucket4> tab_[N];
    Top3Bucket4 *cur_b_[N] = {};
    uint8_t cur_w_[N] = {};
    uint32_t hit_mask_ = 0;
#if PIPR_NEON
    uint8x8_t vtb0_{}, vtb1_{}, vtb2_{}, vac0_{}, vac1_{}, vac2_{};
    uint16x8_t ve_{};
#else
    uint8_t sb0_[8]={}, sb1_[8]={}, sb2_[8]={};
    uint8_t sc0_[8]={}, sc1_[8]={}, sc2_[8]={};
    uint16_t sev_[8]={};
#endif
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
          ht8_(1u << log2_ht8, {0, 0}),
          ht4_(1u << log2_ht4, {0, 0}),
          ht3_(allow_len3 ? (1u << 18) : 1u, {0, 0}),
          sm_(64 * 2 * 8, 256) {}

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
                    if (len > best_len) { best_len = len; best_pos = cand; }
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
                if (len > best_len) { best_len = len; best_pos = cand; }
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
        int cx = ((len_bin << 1) | exp_bit) * 8 + bit_idx;
        int sm_p = sm_.p(cx);
        int eff_len = enhanced_2way_ ? (match_len_ * 2) : match_len_;
        int conf_p = exp_bit ? (4095 - (1024 / (eff_len + 2)))
                             : (1 + (1024 / (eff_len + 2)));
        return (sm_p * 3 + conf_p) >> 2;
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

private:
    struct PairPos { uint32_t p0, p1; };
    const uint8_t *buf_;
    uint32_t mask8_, mask4_, mask3_;
    bool allow_len3_;
    bool enhanced_2way_;
    std::vector<PairPos> ht8_;
    std::vector<PairPos> ht4_;
    std::vector<PairPos> ht3_;
    StateMap sm_;
    uint32_t match_pos_ = 0;
    int match_len_ = 0;
    uint8_t expected_byte_ = 0;
    bool active_in_byte_ = false;
    bool used_sm_ = false;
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

static constexpr int NUM_MODELS = 40;

class Mixer {
public:
    Mixer(int num_contexts, int lr_shift = 7, int nmodels = NUM_MODELS)
        : lr_shift_(lr_shift), nmodels_(nmodels),
          weights_(num_contexts * nmodels, (FUS_USE_TOP3 ? FUS_MIX_INIT : 128)), cnt_(num_contexts, 0) {}

    inline int predict(int cx, const int16_t *inputs) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * nmodels_];
        int32_t sum = 0;
#if PIPR_NEON
        int32x4_t acc = vdupq_n_s32(0);
        for (int k = 0; k < nmodels_ / 8; ++k) {
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t wv = vld1q_s16(w + k * 8);
            acc = vmlal_s16(acc, vget_low_s16(xv), vget_low_s16(wv));
            acc = vmlal_s16(acc, vget_high_s16(xv), vget_high_s16(wv));
        }
        sum = vaddvq_s32(acc);
#else
        for (int i = 0; i < nmodels_; ++i) sum += (int32_t)inputs[i] * (int32_t)w[i];
#endif
        int d = sum >> 11;
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    // New experimental evidence lanes start exactly neutral in every mixer
    // context.  Useful lanes can grow weights through the ordinary input-driven
    // gradient, but noisy structural evidence does not tax the cold start.
    inline void zero_input_weights_from(int first) noexcept {
        if (first >= NUM_MODELS) return;
        const int rows = (int)weights_.size() / nmodels_;
        for (int c = 0; c < rows; ++c) {
            int16_t *w = &weights_[c * nmodels_];
            for (int i = first; i < nmodels_; ++i) w[i] = 0;
        }
    }

    inline void update(int bit, const int16_t *inputs) noexcept {
#if FUS_USE_ADAPTIVE_LR
        uint8_t &c = cnt_[cxt_];
        int32_t lr = G_TAB.mixer_lr[c];
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)last_p16_) * lr) >> 16;
        if (err32 == 0) return;
        int16_t err16 = (int16_t)std::clamp(err32, -32767, 32767);
        int16_t *w = &weights_[cxt_ * nmodels_];
#if PIPR_NEON
        int16x8_t verr = vdupq_n_s16(err16);
        for (int k = 0; k < nmodels_ / 8; ++k) {
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t wv = vld1q_s16(w + k * 8);
            wv = vqaddq_s16(wv, vqrdmulhq_s16(xv, verr));
            vst1q_s16(w + k * 8, wv);
        }
#else
        for (int i = 0; i < nmodels_; ++i) {
            int32_t delta = ((int32_t)inputs[i] * err16 + 16384) >> 15;
            w[i] = (int16_t)std::clamp<int32_t>((int32_t)w[i] + delta, -32768, 32767);
        }
#endif
#else
        int32_t err = ((bit ? 65536 : 0) - (int32_t)last_p16_) >> lr_shift_;
        if (err == 0) return;
        int16_t *w = &weights_[cxt_ * nmodels_];
#if PIPR_NEON
        int32x4_t verr = vdupq_n_s32(err);
        for (int k = 0; k < nmodels_ / 8; ++k) {
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t wv = vld1q_s16(w + k * 8);
            int32x4_t lo = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_low_s16(xv)), verr), 10);
            int32x4_t hi = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_high_s16(xv)), verr), 10);
            int16x8_t delta = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
            wv = vqaddq_s16(wv, delta);
            vst1q_s16(w + k * 8, wv);
        }
#else
        for (int i = 0; i < nmodels_; ++i) {
            int32_t delta = ((int32_t)inputs[i] * err) >> 10;
            int32_t nw = (int32_t)w[i] + delta;
            if (nw < -32768) nw = -32768;
            if (nw > 32767) nw = 32767;
            w[i] = (int16_t)nw;
        }
#endif
#endif
    }

private:
    int lr_shift_;
    int nmodels_ = NUM_MODELS;
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
    std::vector<int16_t> weights_;
    std::vector<uint8_t> cnt_;
};

// Second-stage learned meta-mixer. Lanes 0..2 blend the three orthogonal
// first-stage mixers, lane 3 is a raw-match residual, and lane 7 is a bias.
class MetaMixer8 {
public:
    explicit MetaMixer8(int num_contexts, bool six_inputs = true)
        : weights_(num_contexts * 8, 0), cnt_(num_contexts, 0) {
        for (int c = 0; c < num_contexts; ++c) {
            int16_t *w = &weights_[c * 8];
            if (six_inputs) {
                // CMTurbo's balanced six-way initialization (sum = 2048 in Q11).
                w[0] = 360; w[1] = 360; w[2] = 340;
                w[3] = 320; w[4] = 340; w[5] = 328;
            } else {
                w[0] = 680;
                w[1] = 680;
                w[2] = 688;
            }
        }
    }

    inline int predict(int cx, const int16_t *in) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * 8];
        int32_t sum = 0;
#if PIPR_NEON
        int16x8_t xv = vld1q_s16(in);
        last_x_ = xv;
        int16x8_t wv = vld1q_s16(w);
        int32x4_t acc = vmull_s16(vget_low_s16(xv), vget_low_s16(wv));
        acc = vmlal_s16(acc, vget_high_s16(xv), vget_high_s16(wv));
        sum = vaddvq_s32(acc);
#else
        std::memcpy(last_x_, in, sizeof(last_x_));
        for (int i = 0; i < 8; ++i) sum += (int32_t)in[i] * (int32_t)w[i];
#endif
        int d = std::clamp(sum >> 11, -2048, 2047);
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    inline void update(int bit) noexcept {
        uint8_t &c = cnt_[cxt_];
        int32_t lr = G_TAB.meta_lr[c];
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)last_p16_) * lr) >> 16;
        if (err32 == 0) return;
        int16_t err16 = (int16_t)std::clamp(err32, -32767, 32767);
        int16_t *w = &weights_[cxt_ * 8];
#if PIPR_NEON
        int16x8_t verr = vdupq_n_s16(err16);
        vst1q_s16(w, vqaddq_s16(vld1q_s16(w), vqrdmulhq_s16(last_x_, verr)));
#else
        for (int i = 0; i < 8; ++i) {
            int32_t delta = ((int32_t)last_x_[i] * err16 + 16384) >> 15;
            w[i] = (int16_t)std::clamp<int32_t>((int32_t)w[i] + delta, -32768, 32767);
        }
#endif
    }

    inline uint16_t last_p16() const noexcept { return last_p16_; }

private:
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
#if PIPR_NEON
    int16x8_t last_x_;
#else
    int16_t last_x_[8] = {};
#endif
    std::vector<int16_t> weights_;
    std::vector<uint8_t> cnt_;
};

class APM {
public:
    explicit APM(int num_contexts, int rate = 7)
        : rate_(rate), t_(num_contexts * 33) {
        for (int c = 0; c < num_contexts; ++c) {
            for (int j = 0; j < 33; ++j) {
                int d = (j - 16) * 128;
#if FUS_USE_ADAPTIVE_APM
                // 24-bit probability in the high bits plus an 8-bit adaptation count.
                t_[c * 33 + j] = ((uint32_t)G_TAB.squash(d) << 16) | 8u;
#else
                t_[c * 33 + j] = (uint32_t)G_TAB.squash(d) << 16;
#endif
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
#if FUS_USE_ADAPTIVE_APM
        int target = bit ? ((1 << 24) - 1) : 0;
        auto upd = [&](uint32_t &v) {
            uint32_t n = v & 255u;
            uint32_t pr = v >> 8;
            if (n < 255u) ++n;
            int sh = (n < 16u) ? 4 : ((n < 48u) ? 5 : ((n < 128u) ? 6 : 7));
            pr = (uint32_t)((int)pr + ((target - (int)pr) >> sh));
            v = (pr << 8) | n;
        };
        upd(t_[idx_]);
        upd(t_[idx_ + 1]);
#else
        uint32_t target = bit ? 0xFFFFFFFFu : 0u;
        uint32_t &a = t_[idx_];
        uint32_t &b = t_[idx_ + 1];
        a += (uint32_t)(((int64_t)target - (int64_t)a) >> rate_);
        b += (uint32_t)(((int64_t)target - (int64_t)b) >> rate_);
#endif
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

private:
    inline uint8_t read_byte() noexcept {
        return (pos_ < len_) ? data_[pos_++] : 0;
    }

    const uint8_t *data_;
    size_t len_;
    size_t pos_ = 0;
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
// General structural text/code state used by the experimental lane block.
// The state is deliberately language-mechanical rather than corpus-specific:
// alphanumeric word/gap identity, punctuation landmarks, exact delimiter and
// quote nesting, and strict byte-fallback UTF-8 sequence state.  It is advanced
// only with already-revealed plaintext bytes, so encoder and decoder replay it
// exactly.  When the subword transform is active these bytes are reconstructed
// plaintext; otherwise they are simply the coded byte stream.
// ---------------------------------------------------------------------------
static inline uint64_t tl_combine2(uint64_t a, uint64_t b, uint64_t ns) noexcept {
    return hash64(hash64(a ^ ns) + b + ((ns << 17) | (ns >> 47)));
}
static inline uint64_t tl_combine3(uint64_t a, uint64_t b, uint64_t c, uint64_t ns) noexcept {
    return hash64(hash64(a ^ ns) + b * 0x9e3779b97f4a7c15ULL +
                  c * 0xc2b2ae3d27d4eb4fULL + ((ns << 23) | (ns >> 41)));
}
static inline uint64_t tl_combine4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t ns) noexcept {
    return hash64(hash64(a ^ ns) + b * 0x9e3779b97f4a7c15ULL +
                  c * 0xc2b2ae3d27d4eb4fULL + d * 0x165667b19e3779f9ULL +
                  ((ns << 29) | (ns >> 35)));
}

struct StructuralState {
    static inline bool word_byte_kind(uint8_t c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c >= 0x80;
    }
    static inline uint8_t lower_byte(uint8_t c) noexcept {
        return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
    }
    static inline uint64_t word_hash_update(uint64_t h, uint8_t c) noexcept {
        return h * (263u * 32u) + c;
    }
    static inline uint64_t lenclass(uint32_t n) noexcept {
        if (n == 0) return 0;
        if (n <= 3) return n;
        if (n <= 5) return 4;
        if (n <= 9) return 5;
        if (n <= 17) return 6;
        return 7;
    }
    static inline bool ascii_punct(uint8_t c) noexcept {
        return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) ||
               (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
    }
    static inline bool ascii_space(uint8_t c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    }
    static inline uint64_t byte_class8(uint8_t c) noexcept {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 1;
        if (c >= '0' && c <= '9') return 2;
        if (c == ' ') return 3;
        if (c == '\n' || c == '\r' || c == '\t') return 4;
        if (c == '<' || c == '>' || c == '/' || c == '=' || c == '"') return 5;
        if (ascii_punct(c)) return 6;
        if (c >= 0x80) return 7;
        return 0;
    }
    static inline uint64_t distclass(uint64_t d) noexcept {
        if (d <= 4) return d;
        if (d <= 8) return 5;
        if (d <= 16) return 6;
        return 7;
    }
    static inline uint64_t open_distclass(uint64_t d) noexcept {
        if (d <= 4) return d;
        if (d <= 7) return 5;
        if (d <= 11) return 6;
        if (d <= 15) return 7;
        if (d <= 23) return 8;
        if (d <= 31) return 9;
        if (d <= 47) return 10;
        if (d <= 63) return 11;
        if (d <= 95) return 12;
        if (d <= 127) return 13;
        if (d <= 191) return 14;
        return 15;
    }
    static inline uint64_t depthclass(size_t d) noexcept {
        if (d <= 4) return d;
        if (d <= 7) return 5;
        if (d <= 11) return 6;
        return 7;
    }
    static inline bool landmark(uint8_t c) noexcept { return ascii_space(c) || ascii_punct(c); }
    static inline bool delimiter_landmark(uint8_t c) noexcept {
        switch (c) {
            case '(': case ')': case '[': case ']': case '{': case '}':
            case '<': case '>': case '/': case '\\': case '|': case '=':
            case ':': case ';': case ',': case '.': case '\n': return true;
            default: return false;
        }
    }

    // Lexical/gap state (cmix/paq-style rolling lowercase word identity).
    uint64_t cur_hash = 0, prev1 = 0, prev2 = 0;
    uint64_t gap0 = 0, gap1 = 0;
    uint32_t cur_len = 0, gap_len = 0;
    bool gap_prev_ws = false;
    uint8_t last_byte = 0;
    bool have_last = false;

    // Sixteen-byte syntax trailing window.
    static constexpr size_t TRAIL_CAP = 16;
    std::array<uint8_t, TRAIL_CAP> trail{};
    size_t trail_len = 0;

    // Exact bounded delimiter stack and mechanical quote/bar state.
    static constexpr size_t MAX_DEPTH = 24;
    static constexpr uint8_t K_PAREN = 1, K_SQUARE = 2, K_BRACE = 3;
    std::array<uint8_t, MAX_DEPTH> kinds{};
    std::array<uint64_t, MAX_DEPTH> open_pos{};
    std::array<uint64_t, MAX_DEPTH> seq_hashes{};
    size_t depth = 0;
    uint8_t quote = 0; // 0 none, 1 single, 2 double
    bool quote_escape = false;
    bool bar_open = false;
    uint64_t struct_pos = 0;

    // Strict byte-fallback UTF-8 state.
    uint8_t open_len = 0, open_consumed = 0, open_lead_class = 0;
    uint32_t open_cp = 0;
    uint8_t cont_min = 0x80, cont_max = 0xbf, constraint_class = 0;
    uint16_t cp_recency = 255, ascii_run = 0;
    uint64_t valid_mb_seen = 0, invalid_events = 0;
    uint32_t cp_events = 0;
    std::array<uint32_t, 64> low6_last_cp{};
    uint8_t last_cp_low6 = 0, last_cp_low_age = 0, last_cp_len = 0;
    uint8_t mb_run_len = 0, mb_run_count = 0;
    uint8_t prev_block = 0, last_block = 0;

    // cmix/paq-style additive punctuation and character-class nesting state.
    int64_t nest_ic = 0, nest_pc = 0, nest_qc = 0;
    uint64_t nest_vc = 0, nest_wc = 0, nest_last_vc = 0;
    uint32_t nest_bc = 0;

    // Minimal XML/wiki tag-name recognizer: only the first alphanumeric run
    // after '<' forms identity, so attributes do not pollute the context.
    bool in_tag = false, tag_reading_name = false, tag_closing = false, last_tag_closing = false;
    uint64_t tag_hash = 0, last_tag_hash = 0;
    uint32_t tag_len = 0, tag_pos = 0;

    // Byte-invariant lane keys/activity, snapshotted before each coded byte.
    uint64_t k_text_cur = 0, k_text_curprev = 0, k_gap_cur = 0, k_gap_joint = 0, k_text_nest = 0;
    uint64_t k_syn = 0, k_syn2 = 0, k_balance = 0, k_balance2 = 0, k_utf8 = 0;
    bool a_text_cur = false, a_text_curprev = false, a_gap_cur = false, a_gap_joint = false, a_text_nest = false;
    bool a_syn = false, a_syn2 = false, a_balance = false, a_balance2 = false, a_utf8 = false;

    static inline uint64_t seq_hash(uint64_t parent, uint8_t kind, size_t depth1) noexcept {
        return hash64(parent ^ (uint64_t)kind * 0x9e3779b97f4a7c15ULL ^
                      (uint64_t)depth1 * 0xc2b2ae3d27d4eb4fULL);
    }
    inline uint8_t top_kind() const noexcept { return depth ? kinds[depth - 1] : 0; }
    void push_kind(uint8_t kind) noexcept {
        if (depth >= MAX_DEPTH) return;
        uint64_t parent = depth ? seq_hashes[depth - 1] : 0;
        kinds[depth] = kind;
        open_pos[depth] = struct_pos;
        seq_hashes[depth] = seq_hash(parent, kind, depth + 1);
        ++depth;
    }
    void close_kind(uint8_t kind) noexcept {
        for (size_t i = depth; i > 0; --i) {
            if (kinds[i - 1] == kind) {
                depth = i - 1;
                return;
            }
        }
    }

    static inline uint8_t lead_len(uint8_t c) noexcept {
        if (c >= 0xc2 && c <= 0xdf) return 2;
        if (c >= 0xe0 && c <= 0xef) return 3;
        if (c >= 0xf0 && c <= 0xf4) return 4;
        return 0;
    }
    static inline uint8_t lead_class(uint8_t c) noexcept {
        if (c >= 0x80 && c <= 0xbf) return 1;
        if (c == 0xc0 || c == 0xc1) return 2;
        if (c >= 0xc2 && c <= 0xdf) return (uint8_t)(8 + c - 0xc2);
        if (c >= 0xe0 && c <= 0xef) return (uint8_t)(40 + c - 0xe0);
        if (c >= 0xf0 && c <= 0xf4) return (uint8_t)(56 + c - 0xf0);
        if (c >= 0xf5) return 3;
        return 0;
    }
    static inline uint8_t unicode_block_class(uint32_t cp) noexcept {
        if (cp <= 0x007f) return 0;
        if (cp <= 0x00ff) return 1;
        if (cp <= 0x024f) return 2;
        if (cp <= 0x02ff) return 3;
        if (cp <= 0x03ff) return 4;
        if (cp <= 0x052f) return 5;
        if (cp <= 0x058f) return 6;
        if (cp <= 0x06ff) return 7;
        if (cp <= 0x0fff) return 8;
        if (cp <= 0x1cff) return 9;
        if (cp <= 0x1fff) return 10;
        if (cp <= 0x206f) return 11;
        if (cp <= 0x22ff) return 12;
        if (cp <= 0x2fff) return 13;
        if (cp <= 0x9fff) return 14;
        if (cp >= 0xac00 && cp <= 0xd7af) return 14;
        if (cp >= 0x1f000 && cp <= 0x1faff) return 15;
        return 9;
    }
    static inline uint8_t ageclass(uint32_t age) noexcept {
        if (age == 0) return 0;
        if (age <= 2) return 1;
        if (age <= 4) return 2;
        if (age <= 8) return 3;
        if (age <= 16) return 4;
        if (age <= 32) return 5;
        if (age <= 64) return 6;
        return 7;
    }
    static inline uint8_t ascii_run_class(uint16_t n) noexcept {
        if (n == 0) return 0;
        if (n <= 3) return 1;
        if (n <= 15) return 2;
        return 3;
    }
    inline bool utf8_awake() const noexcept { return valid_mb_seen != 0 && invalid_events == 0; }

    inline void reset_utf8_open() noexcept {
        open_len = 0; open_consumed = 0; open_cp = 0; open_lead_class = 0;
        cont_min = 0x80; cont_max = 0xbf; constraint_class = 0;
    }
    static inline void utf8_first_constraint(uint8_t c, uint8_t &lo, uint8_t &hi, uint8_t &cc) noexcept {
        if (c == 0xe0) { lo = 0xa0; hi = 0xbf; cc = 1; }
        else if (c == 0xed) { lo = 0x80; hi = 0x9f; cc = 2; }
        else if (c == 0xf0) { lo = 0x90; hi = 0xbf; cc = 3; }
        else if (c == 0xf4) { lo = 0x80; hi = 0x8f; cc = 4; }
        else { lo = 0x80; hi = 0xbf; cc = 0; }
    }
    inline void complete_codepoint(uint32_t cp, uint8_t len) noexcept {
        uint8_t low = (uint8_t)(cp & 63u);
        uint32_t stored = low6_last_cp[low];
        uint32_t age = stored ? (cp_events - (stored - 1)) : 0;
        last_cp_low6 = low;
        last_cp_low_age = (uint8_t)ageclass(age);
        low6_last_cp[low] = cp_events + 1;
        ++cp_events;
        last_cp_len = len;
        uint8_t block = unicode_block_class(cp);
        prev_block = last_block;
        last_block = block;
        if (len > 1) {
            ++valid_mb_seen;
            if (mb_run_len == len) mb_run_count = (uint8_t)std::min<int>(7, mb_run_count + 1);
            else { mb_run_len = len; mb_run_count = 1; }
        } else {
            mb_run_len = 0; mb_run_count = 0;
        }
    }
    inline void invalid_utf8_token() noexcept {
        ++invalid_events;
        mb_run_len = 0; mb_run_count = 0;
        prev_block = last_block;
        last_block = 9;
        last_cp_len = 0;
    }
    inline void start_utf8_byte(uint8_t c) noexcept {
        if (c < 0x80) {
            complete_codepoint(c, 1);
            return;
        }
        uint8_t len = lead_len(c);
        if (!len) { invalid_utf8_token(); return; }
        open_len = len;
        open_consumed = 1;
        open_cp = (len == 2) ? (c & 0x1f) : ((len == 3) ? (c & 0x0f) : (c & 0x07));
        open_lead_class = lead_class(c);
        utf8_first_constraint(c, cont_min, cont_max, constraint_class);
    }
    inline void update_utf8(uint8_t c) noexcept {
        bool completed_mb = false;
        if (open_consumed) {
            bool valid = (c & 0xc0) == 0x80 && c >= cont_min && c <= cont_max;
            if (valid) {
                open_cp = (open_cp << 6) | (c & 0x3f);
                ++open_consumed;
                cont_min = 0x80; cont_max = 0xbf; constraint_class = 0;
                if (open_consumed == open_len) {
                    uint32_t cp = open_cp;
                    uint8_t len = open_len;
                    reset_utf8_open();
                    complete_codepoint(cp, len);
                    completed_mb = true;
                }
            } else {
                invalid_utf8_token();
                reset_utf8_open();
                start_utf8_byte(c);
            }
        } else {
            start_utf8_byte(c);
        }
        if (c < 0x80) ascii_run = (uint16_t)std::min<int>(255, ascii_run + 1);
        else ascii_run = 0;
        if (completed_mb) cp_recency = 0;
        else cp_recency = (uint16_t)std::min<int>(255, cp_recency + 1);
    }

    // Snapshot lane keys while all state describes only bytes before the byte
    // about to be coded.
    inline void prepare() noexcept {
        uint64_t lc = lenclass(cur_len);
        a_text_cur = cur_len >= 2;
        k_text_cur = a_text_cur ? tl_combine2(cur_hash, lc, 0xa57e11d00a57e11ULL) : 0;
        a_text_curprev = cur_len >= 2 && prev1 != 0;
        k_text_curprev = a_text_curprev ? tl_combine3(cur_hash, prev1, lc, 0xd00df00d00d00dULL) : 0;

        uint64_t lastf = have_last ? (uint64_t)last_byte : 0;
        a_gap_cur = cur_len != 0;
        k_gap_cur = a_gap_cur ? tl_combine3(cur_hash, lastf, gap1, 0x6a019a60a0000001ULL) : 0;
        a_gap_joint = cur_len != 0 && prev1 != 0;
        k_gap_joint = a_gap_joint ? tl_combine4(cur_hash, prev1, gap1, lc, 0x6a039a60a0000003ULL) : 0;

        // Additive punctuation/class nesting: complementary to exact delimiter
        // balance because it remains nonzero across markup, pipes, quotes and
        // punctuation that are not strict stack disciplines.
        a_text_nest = have_last;
        if (a_text_nest) {
            uint64_t nf = (nest_vc & 0x3ffffULL) | ((uint64_t)byte_class8(last_byte) << 18) |
                          ((uint64_t)std::min<uint32_t>(nest_bc, 63) << 21);
            k_text_nest = tl_combine4((uint64_t)nest_ic, (uint64_t)nest_pc, (uint64_t)nest_qc, nf,
                                      0xe5e1e5e1e5e1e5ULL);
        } else k_text_nest = 0;

        // Landmark-only syntax frame: exact whitespace/punctuation landmarks
        // plus quantized backward distances and delimiter-ness.  FUS_SYN_NEED
        // selects the compact canonical lane's landmark order (default 3).
        uint64_t lm_byte[TRAIL_CAP], lm_dist[TRAIL_CAP];
        bool lm_delim[TRAIL_CAP];
        size_t nlm = 0;
        for (size_t i = 0; i < trail_len; ++i) {
            uint8_t b = trail[i];
            if (landmark(b)) {
                lm_byte[nlm] = b;
                lm_dist[nlm] = trail_len - i;
                lm_delim[nlm] = delimiter_landmark(b);
                ++nlm;
            }
        }
        auto syn_key_for = [&](size_t need, uint64_t salt, uint64_t &key) -> bool {
            if (nlm < need) { key = 0; return false; }
            uint64_t h = 0x5159000300000000ULL + need + salt;
            for (size_t j = nlm - need; j < nlm; ++j) {
                uint64_t item = lm_byte[j] | (distclass(lm_dist[j]) << 8) | ((uint64_t)lm_delim[j] << 11);
                h = h * 0x100000001b3ULL + item + 0xc2b2ae3d27d4eb4fULL;
            }
            key = hash64(h ^ ((0x5159000300000000ULL + need + salt) << 27));
            return true;
        };
        constexpr size_t need = FUS_SYN_NEED;
        a_syn = syn_key_for(need, 0, k_syn);
        a_syn2 = syn_key_for(2, 0x2000000000ULL, k_syn2);

        // Closure/quote state: innermost opener type, bounded nesting depth,
        // quantized age of that open span, and mechanical quote/bar phase.
        uint8_t top = top_kind();
        uint64_t dc = depthclass(depth);
        uint64_t dist = depth ? open_distclass(struct_pos - open_pos[depth - 1]) : 0;
        uint64_t qstate = (quote == 0) ? 0 : (quote + (quote_escape ? 2 : 0));
        uint64_t nest = dc | ((uint64_t)top << 4) | ((uint64_t)bar_open << 8) |
                        ((uint64_t)byte_class8(last_byte) << 9);
        a_balance = depth != 0 || quote != 0 || bar_open;
        k_balance = a_balance ? tl_combine4(qstate, nest, dist, 0xba1a0000d157e004ULL,
                                            0xba1a0000c105e001ULL) : 0;

        // Bracket-type sequence lane, separate from distance/quote phase.
        a_balance2 = depth != 0;
        if (a_balance2) {
            uint64_t seq = 0x6d2b79f500000000ULL + depth;
            size_t st = (depth > 4) ? (depth - 4) : 0;
            for (size_t j = st; j < depth; ++j) seq = seq * 33u + (uint64_t)kinds[j] + 17u;
            k_balance2 = hash64(seq ^ ((uint64_t)byte_class8(last_byte) << 56) ^ 0xba1a2c3d00000000ULL);
        } else k_balance2 = 0;

    }

    // Reveal one already-coded plaintext byte and advance every causal machine.
    inline void update_byte(uint8_t c) noexcept {
        const uint8_t prior_last = last_byte;
        // Word/gap lexical state.  Newline and carriage return normalize to a
        // space in gap identity, and consecutive whitespace is one gap element.
        bool isw = word_byte_kind(c);
        if (isw) {
            if (cur_len == 0) {
                gap1 = gap0;
                gap0 = 0;
                gap_len = 0;
                gap_prev_ws = false;
            }
            cur_hash = word_hash_update(cur_hash, lower_byte(c));
            cur_len = std::min<uint32_t>(255, cur_len + 1);
        } else {
            if (cur_len != 0) {
                prev2 = prev1;
                prev1 = cur_hash;
                cur_hash = 0;
                cur_len = 0;
            }
            uint8_t norm = (c == '\n' || c == '\r') ? (uint8_t)' ' : c;
            bool ws = norm == ' ' || norm == '\t';
            if (!(ws && gap_prev_ws)) gap0 = word_hash_update(gap0, norm);
            gap_prev_ws = ws;
            gap_len = std::min<uint32_t>(255, gap_len + 1);
        }
        last_byte = c;
        have_last = true;

        uint8_t lc2 = lower_byte(c);
        uint64_t vv;
        if (lc2=='a'||lc2=='e'||lc2=='i'||lc2=='o'||lc2=='u') vv=1;
        else if (lc2>='a'&&lc2<='z') vv=2;
        else if (lc2==' '||lc2=='.'||lc2==','||lc2=='!'||lc2=='?'||lc2=='\n') vv=3;
        else if (lc2>='0'&&lc2<='9') vv=4;
        else if (lc2=='\'') vv=6;
        else if (c & 32) vv=7;
        else vv=0;
        nest_vc=((nest_vc<<3)|vv)&((1ULL<<48)-1);
        if (vv!=nest_last_vc) { nest_wc=((nest_wc<<3)|vv)&((1ULL<<48)-1); nest_last_vc=vv; }
        bool matched=true;
        switch(c) {
            case ' ': nest_qc=0; break;
            case '(': nest_ic+=31; break;
            case ')': nest_ic-=31; break;
            case '[': nest_ic+=11; break;
            case ']': nest_ic-=11; break;
            case '<': nest_ic+=23; nest_qc+=34; break;
            case '>': nest_ic-=23; nest_qc/=5; break;
            case ':': nest_pc=20; break;
            case '{': nest_ic+=17; break;
            case '}': nest_ic-=17; break;
            case '|': nest_pc+=223; break;
            case '"': nest_pc+=0x40; break;
            case '\'': nest_pc+=0x42; break;
            case '\n': nest_pc=0; nest_qc=0; break;
            case '.': case '!': case '?': nest_pc=0; break;
            case '#': nest_pc+=0x08; break;
            case '%': nest_pc+=0x76; break;
            case '$': nest_pc+=0x45; break;
            case '*': nest_pc+=0x35; break;
            case '-': nest_pc+=0x3; break;
            case '@': nest_pc+=0x72; break;
            case '&': nest_qc+=0x12; break;
            case ';': nest_qc/=3; break;
            case '\\': nest_pc+=0x29; break;
            case '/': nest_pc+=0x11; if (prior_last=='<') nest_qc+=74; break;
            case '=': nest_pc+=87; break;
            default: matched=false; break;
        }
        nest_bc = matched ? 0 : std::min<uint32_t>(301, nest_bc+1);
        if (nest_bc>300) { nest_ic=0; nest_pc=0; nest_qc=0; }

        if (trail_len < TRAIL_CAP) trail[trail_len++] = c;
        else {
            std::memmove(trail.data(), trail.data() + 1, TRAIL_CAP - 1);
            trail[TRAIL_CAP - 1] = c;
        }

        // Exact generic delimiter stack.  Mismatched closes repair top-down or
        // are ignored when absent, so malformed/binary input cannot trap state.
        switch (c) {
            case '(': push_kind(K_PAREN); break;
            case '[': push_kind(K_SQUARE); break;
            case '{': push_kind(K_BRACE); break;
            case ')': close_kind(K_PAREN); break;
            case ']': close_kind(K_SQUARE); break;
            case '}': close_kind(K_BRACE); break;
            default: break;
        }
        if (quote) {
            if (quote_escape) quote_escape = false;
            else if (c == '\\') quote_escape = true;
            else if ((quote == 1 && c == '\'') || (quote == 2 && c == '"')) quote = 0;
        } else if (c == '\'') quote = 1;
        else if (c == '"') quote = 2;
        if (c == '|' && quote == 0) bar_open = !bar_open;
        ++struct_pos;

    }
};

// ---------------------------------------------------------------------------
// Lightweight deterministic Dynamic Markov Compression bit-graph lane.
// This is a compact single-model reduction of the paq/pipr DMC forest: fixed
// point decaying counts, order-1 bytewise initial forest, edge-target cloning,
// and deterministic reset when the bounded graph is mature/full.
// ---------------------------------------------------------------------------
struct DmcNodeLite {
    uint32_t nx0 = 0, nx1 = 0;
    uint16_t c0 = 0, c1 = 0;
};
static_assert(sizeof(DmcNodeLite) == 12);

class DmcModelLite {
public:
    explicit DmcModelLite(uint32_t threshold = FUS_DMC_THRESHOLD, int node_bits = FUS_DMC_NODE_BITS)
        : nodes_((size_t)1 << node_bits), threshold_(threshold), initial_threshold_(threshold) {
        initial_count_ = threshold < 1024 ? 2048 : 512;
        reset_graph();
    }

    inline void prepare_byte() noexcept {
        if ((extra_ >> 7) > nodes_.size()) reset_graph();
    }

    inline uint16_t input_q12() const noexcept {
        const DmcNodeLite &n = nodes_[curr_];
        if (n.c0 == n.c1) return 2048;
        uint32_t n0 = n.c0 + 1u;
        uint32_t n1 = n.c1 + 1u;
        return (uint16_t)((n1 << 12) / (n0 + n1));
    }

    inline void update_bit(int bit) noexcept {
        uint32_t curr = curr_;
        DmcNodeLite &cur = nodes_[curr];
        uint32_t old0 = cur.c0, old1 = cur.c1;
        uint32_t n = bit ? old1 : old0;
        cur.c0 = (uint16_t)((((old0 << 6) - old0) >> 6) + ((1 - bit) << 10));
        cur.c1 = (uint16_t)((((old1 << 6) - old1) >> 6) + ((uint32_t)bit << 10));

        if (n > threshold_) {
            uint32_t next = bit ? cur.nx1 : cur.nx0;
            uint32_t target0 = nodes_[next].c0;
            uint32_t target1 = nodes_[next].c1;
            uint32_t nn = target0 + target1;
            if (nn > n + threshold_) {
                if (top_ < nodes_.size()) {
                    uint32_t clone0 = (uint32_t)((uint64_t)target0 * n / nn);
                    uint32_t clone1 = (uint32_t)((uint64_t)target1 * n / nn);
                    nodes_[top_].c0 = (uint16_t)clone0;
                    nodes_[top_].c1 = (uint16_t)clone1;
                    nodes_[top_].nx0 = nodes_[next].nx0;
                    nodes_[top_].nx1 = nodes_[next].nx1;
                    nodes_[next].c0 = (uint16_t)(target0 - clone0);
                    nodes_[next].c1 = (uint16_t)(target1 - clone1);
                    if (bit) cur.nx1 = (uint32_t)top_;
                    else cur.nx0 = (uint32_t)top_;
                    ++top_;
                    if (threshold_ < 8192) {
                        ++threshold_fine_;
                        threshold_ = threshold_fine_ >> 11;
                    }
                } else {
                    extra_ += nn >> 10;
                }
            }
        }
        curr_ = bit ? nodes_[curr].nx1 : nodes_[curr].nx0;
    }

private:
    void reset_graph() noexcept {
        constexpr int TREE_NODES = 255;
        constexpr int INITIAL_TREES = 256;
        top_ = 0;
        curr_ = 0;
        threshold_ = initial_threshold_;
        threshold_fine_ = initial_threshold_ << 11;
        extra_ = 0;
        for (int tree = 0; tree < INITIAL_TREES; ++tree) {
            for (int i = 0; i < TREE_NODES; ++i) {
                size_t idx = top_;
                if (i < 127) {
                    nodes_[idx].nx0 = (uint32_t)(top_ + i + 1);
                    nodes_[idx].nx1 = (uint32_t)(top_ + i + 2);
                } else {
                    int leaf = i - 127;
                    uint32_t linked_root = (uint32_t)(leaf * 2 * TREE_NODES);
                    nodes_[idx].nx0 = linked_root;
                    nodes_[idx].nx1 = linked_root + TREE_NODES;
                }
                nodes_[idx].c0 = initial_count_;
                nodes_[idx].c1 = initial_count_;
                ++top_;
            }
        }
    }

    std::vector<DmcNodeLite> nodes_;
    size_t top_ = 0;
    uint32_t curr_ = 0;
    uint32_t threshold_ = 0, threshold_fine_ = 0, extra_ = 0;
    uint32_t initial_threshold_ = 0;
    uint16_t initial_count_ = 2048;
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
class Predictor {
public:
    explicit Predictor(const uint8_t *buf, int level = 1, const DynDict *dict = nullptr,
                       uint16_t cm_bits = 0, int lr_shift = 7, int apm_rate = 7)
        : buf_(buf),
          dict_((cm_bits & 1) && dict && dict->active ? dict : nullptr),
          bits_(dict_ ? cm_bits : 0),
          o0_((bits_ & 2) ? 512 : 256, FUS_O0_SHIFT),
          o1_(((bits_ & 4) ? 512 : 256) * 256, FUS_O1_SHIFT),
#if FUS_USE_O2D
          o2d_(level < 0 ? (1 << 14) : (1 << 21), FUS_O0_SHIFT),
#endif
#if FUS_USE_MSLOW
          o0s_((bits_ & 2) ? 512 : 256, FUS_MS_O0_SHIFT),
          o1s_(((bits_ & 4) ? 512 : 256) * 256, FUS_MS_O1_SHIFT),
          o1t_(((bits_ & 4) ? 512 : 256) * 256, FUS_MS_O1T_SHIFT),
#endif
#if FUS_USE_DSEL
          dd0_(level < 0 ? (1 << 14) : (1 << 21), FUS_DSEL_SHIFT),
          dd1_(level < 0 ? (1 << 14) : (1 << 21), FUS_DSEL_SHIFT),
          dd2_(level < 0 ? (1 << 14) : (1 << 21), FUS_DSEL_SHIFT),
          dd3_(level < 0 ? (1 << 14) : (1 << 21), FUS_DSEL_SHIFT),
#endif
          o2_(level < 0 ? 12 : (15 + level), FUS_NIB_LIMIT),
          o3_(level < 0 ? 12 : (16 + level), FUS_NIB_LIMIT),
          o4_(level < 0 ? 12 : (17 + level), FUS_NIB_LIMIT),
          o6_(level < 0 ? 12 : (17 + level), FUS_NIB_LIMIT),
          o8_(level < 0 ? 12 : (17 + level), FUS_NIB_LIMIT),
          o12_(level < 0 ? 12 : (16 + level), FUS_NIB_LIMIT),
          word0_(level < 0 ? 12 : (16 + level), FUS_NIB_LIMIT),
          word1_(level < 0 ? 12 : (16 + level), FUS_NIB_LIMIT),
          word2_(level < 0 ? 12 : (15 + level), FUS_NIB_LIMIT),
          sp13_(level < 0 ? 12 : (15 + level), FUS_NIB_LIMIT),
          sp24_(level < 0 ? 12 : (15 + level), FUS_NIB_LIMIT),
          rec0_(level < 0 ? 12 : (15 + level), FUS_NIB_LIMIT),
          synskel_(level < 0 ? 12 : (14 + level), FUS_NIB_LIMIT),
          synskel2_(level < 0 ? 12 : (14 + level), FUS_NIB_LIMIT),
          balance_(level < 0 ? 12 : (14 + level), FUS_NIB_LIMIT),
          balance2_(level < 0 ? 12 : (14 + level), FUS_NIB_LIMIT),
          match_(buf, level < 0 ? 13 : (20 + level), level < 0 ? 12 : (18 + level), (bits_ & 1) != 0, (bits_ & 128) != 0),
          icm_(level < 0 ? 14 : 19),
          mix0_(((bits_ & 4) ? 512 : 256) * 8, lr_shift, (FUS_WIDE_MIXERS >= 1) ? 40 : 32),
          mix1_(((bits_ & 8) ? 16 : 8) * 256, lr_shift, (FUS_WIDE_MIXERS >= 2) ? 40 : 32),
          mix2_(64 * 16, lr_shift, (FUS_WIDE_MIXERS >= 3) ? 40 : 32),
          mix3_(16 * 16 * 8, lr_shift, (FUS_WIDE_MIXERS >= 4) ? 40 : 32),
          mix4_(16 * 16 * 8, lr_shift, (FUS_WIDE_MIXERS >= 5) ? 40 : 32),
          mix5_(8 * 16 * 8, lr_shift, (FUS_WIDE_MIXERS >= 6) ? 40 : 32),
          apm0_(((bits_ & 4) ? 512 : 256) * 16, apm_rate),
          apm1_(256 * ((bits_ & 8) ? 16 : 8), apm_rate),
          meta_(8 * 2 * 4 * 8, FUS_USE_EXTRA_MIXERS != 0),
          apm2_(16 * 16 * 8, apm_rate)
    {
#if FUS_USE_TOP3
        const int tlv = (level < 0) ? -5 : level;
        const uint32_t tl2[16] = {
            (uint32_t)(15 + tlv), // raw order-4
            (uint32_t)(15 + tlv), // raw order-5
            (uint32_t)(15 + tlv), // raw order-6
            (uint32_t)(15 + tlv), // raw order-8
            (uint32_t)(14 + tlv), // raw order-12
            (uint32_t)(14 + tlv), // raw order-16
            (uint32_t)(15 + tlv), // primary word/stem context
            (uint32_t)(15 + tlv), // 2-word/stem context
            (uint32_t)(14 + tlv), // 3-word/stem context
            (uint32_t)(14 + tlv), // long raw/word-pair context
            (uint32_t)(14 + tlv), // sparse/token-sequence context
            (uint32_t)(13 + tlv), // cross/record-support context
            (uint32_t)(14 + tlv), // token-line record context
            (uint32_t)(13 + tlv), // generalized token-role/class context
            (uint32_t)(13 + tlv), // raw order-2 byte fallback
            (uint32_t)(13 + tlv), // raw order-3 byte fallback
        };
        top_.init(tl2);
#endif
        {
            const int xlv = (level < 0) ? -4 : level;
            const uint32_t xl2[8] = {
                (uint32_t)(14 + xlv), // current partial word
                (uint32_t)(14 + xlv), // current x previous word
                (uint32_t)(14 + xlv), // current word x introducing gap
                (uint32_t)(14 + xlv), // current/previous/gap joint
                0, 0, 0, 0            // upper lanes are direct bit experts
            };
            topx_.init(xl2);
        }
        mix0_.zero_input_weights_from(32);
        mix1_.zero_input_weights_from(32);
        mix2_.zero_input_weights_from(32);
        mix3_.zero_input_weights_from(32);
        mix4_.zero_input_weights_from(32);
        mix5_.zero_input_weights_from(32);
#if FUS_USE_O2D
        o2d_mask_ = (level < 0 ? (1 << 14) : (1 << 21)) - 1;
#endif
        level_ = level;
        prev_line_.fill(0);
        prev_line2_.fill(0);
        cur_line_.fill(0);
        prev_tline_.fill(0);
        cur_tline_.fill(0);
    }

    inline void start_byte(uint32_t pos) noexcept {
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

            c1_ctx_ = c1_;
            c1_class_ = byte_class(c1_);
            c2_class_ = byte_class(c2_);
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

            c2_class_ = byte_class(c2_);
            is_b2_ = (tok_state_ >= 2) ? 1 : 0;
            if (is_b2_ && (bits_ & 256)) {
                size_t base = (size_t)tok_prefix_idx_ << 8;
                if (base < dict_->dict2.size()) {
                    size_t rem = dict_->dict2.size() - base;
                    b2_max_ = (rem >= 256) ? 255 : (int)(rem - 1);
                }
            }

            match_.on_byte(pos);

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

        // Snapshot the causal plaintext-structure state after the previous
        // transformed byte has been fully interpreted.  The byte-continuation
        // lanes occupy mixer inputs 32..35; direct bit lanes occupy 36..39.
        sstate_.prepare();
        xh_[0] = sstate_.k_text_cur;
        xh_[1] = sstate_.k_text_curprev;
        xh_[2] = sstate_.k_text_nest;
        xh_[3] = sstate_.k_gap_joint;
        xact_top_ = 0;
        if (FUS_TL_TEXT && sstate_.a_text_cur) xact_top_ |= 1u;
        if (FUS_TL_TEXT && sstate_.a_text_curprev) xact_top_ |= 2u;
        if (FUS_TL_TEXT && sstate_.a_text_nest) xact_top_ |= 4u;
        // Lane 35 is reserved for the complementary syntax-skeleton order.
        // The sparser gap-joint byte lane was dominated by the direct lanes.

#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.prefetch(xh_, xact_top_);
        topx_.set_byte(xh_, xact_top_);
#endif
        xk_syn_ = sstate_.k_syn;
        xk_syn2_ = sstate_.k_syn2;
        xk_balance_ = sstate_.k_balance;
        xk_balance2_ = sstate_.k_balance2;
        syn_act_ = (FUS_TL_SYNSKEL != 0) && sstate_.a_syn;
        syn2_act_ = (FUS_TL_SYNSKEL != 0) && sstate_.a_syn2;
        balance_act_ = (FUS_TL_BALANCE != 0) && sstate_.a_balance;
        balance2_act_ = (FUS_TL_BALANCE != 0) && sstate_.a_balance2;
#if FUS_TL_DMC
        dmc_.prepare_byte();
#endif

#if FUS_USE_TOP3
        // Raw-order hashes are independent of the cm_bits feature switches.  The
        // remaining lanes deliberately reuse the proven transform-aware hashes.
        uint64_t rh2 = (uint64_t)c1_ | ((uint64_t)c2_ << 8);
        uint64_t rh3 = rh2 | ((uint64_t)c3_ << 16);
        uint64_t rh4 = rh3 | ((uint64_t)c4_ << 24);
        uint64_t rh5 = rh4 | ((uint64_t)c5_ << 32);
        uint64_t rh6 = rh5 | ((uint64_t)c6_ << 40);
        uint64_t rh8 = rh6;
        if (pos >= 8) std::memcpy(&rh8, buf_ + pos - 8, 8);
        uint64_t rh12 = rh8;
        if (pos >= 12) {
            uint32_t hi4;
            std::memcpy(&hi4, buf_ + pos - 12, 4);
            rh12 = hash64(rh8) ^ ((uint64_t)hi4 * 0x9e3779b97f4a7c15ULL);
        }
        uint64_t rh16 = rh12;
        if (pos >= 16) {
            uint32_t hi4b;
            std::memcpy(&hi4b, buf_ + pos - 16, 4);
            rh16 = hash64(rh12) ^ ((uint64_t)hi4b * 0xbf58476d1ce4e5b9ULL);
        }
        th_[0]  = hash64(rh4 ^ 0x3333ULL);
        th_[1]  = hash64(rh5 ^ 0x3b3bULL);
        th_[2]  = hash64(rh6 ^ 0x4444ULL);
        th_[3]  = hash64(rh8 ^ 0x5555ULL);
        th_[4]  = hash64(rh12 ^ 0x6666ULL);
        th_[5]  = hash64(rh16 ^ 0x6e6eULL);
        th_[6]  = bh_[6];
        th_[7]  = bh_[7];
        th_[8]  = bh_[8];
        th_[9]  = bh_[5];
        th_[10] = bh_[9];
        th_[11] = bh_[10];
        th_[12] = bh_[11];
        int wbin_top = (wlen_ == 0) ? 0 : (wlen_ < 3 ? 1 : (wlen_ < 5 ? 2 :
                       (wlen_ < 8 ? 3 : (wlen_ < 12 ? 4 : (wlen_ < 16 ? 5 :
                       (wlen_ < 24 ? 6 : 7))))));
        int lbin1 = (l1_ == 0) ? 0 : (l1_ < 3 ? 1 : (l1_ < 5 ? 2 : (l1_ < 8 ? 3 :
                   (l1_ < 12 ? 4 : (l1_ < 20 ? 5 : 6)))));
        int lbin2 = (l2_ == 0) ? 0 : (l2_ < 3 ? 1 : (l2_ < 5 ? 2 : (l2_ < 8 ? 3 :
                   (l2_ < 12 ? 4 : (l2_ < 20 ? 5 : 6)))));
        uint64_t role_key = (uint64_t)c1_class_ | ((uint64_t)c2_class_ << 4) |
                            ((uint64_t)is_b2_ << 8) | ((uint64_t)after_tok2_ << 9) |
                            ((uint64_t)(tok_state_ & 7) << 10) | ((uint64_t)wbin_top << 13) |
                            ((uint64_t)r1_ << 16) | ((uint64_t)r2_ << 20) |
                            ((uint64_t)lbin1 << 24) | ((uint64_t)lbin2 << 28) |
                            ((uint64_t)(tcol_ & 15) << 32);
        th_[13] = hash64(role_key ^ 0xd13dULL);
        th_[14] = hash64(rh2 ^ 0x1111ULL);
        th_[15] = hash64(rh3 ^ 0x2222ULL);
        top_.set_byte(th_);
#endif

#if FUS_USE_DSEL
        uint64_t dh_ps = is_b2_ ? ((uint64_t)(tok_prefix_idx_ + 1) * 0xbf58476d1ce4e5b9ULL) : 0ULL;
        uint64_t dh_ss = is_b2_ ? ((uint64_t)tok_prefix_byte_ * 0x9e3779b97f4a7c15ULL) : 0ULL;
        dh_[0] = hash64(((uint64_t)c1_ | ((uint64_t)c2_ << 8) | ((uint64_t)c3_ << 16)) ^ 0x5151ULL);
        dh_[1] = th_[2];
        dh_[2] = hash64(((uint64_t)s1_ ^ ((uint64_t)s2_ << 32)) ^ dh_ps ^ 0x5252ULL);
        dh_[3] = hash64(((uint64_t)t1_ ^ ((uint64_t)t2_ << 20)) ^ ((uint64_t)last_orig_byte_ << 48) ^ dh_ss ^ 0x5353ULL);
        dmask_ = (uint32_t)((level_ < 0 ? (1 << 14) : (1 << 21)) - 1);
#endif

        o2_.prefetch(bh_[0]);
        o3_.prefetch(bh_[1]);
        o4_.prefetch(bh_[2]);
        o6_.prefetch(bh_[3]);
        o8_.prefetch(bh_[4]);
        o12_.prefetch(bh_[5]);
        word0_.prefetch(bh_[6]);
        word1_.prefetch(bh_[7]);
        word2_.prefetch(bh_[8]);
        sp13_.prefetch(bh_[9]);
        sp24_.prefetch(bh_[10]);
        rec0_.prefetch(bh_[11]);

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
            word1_.set_nibble_context(bh_[7]);
            word2_.set_nibble_context(bh_[8]);
            sp13_.set_nibble_context(bh_[9]);
            sp24_.set_nibble_context(bh_[10]);
            rec0_.set_nibble_context(bh_[11]);
            if (syn_act_) synskel_.set_nibble_context(xk_syn_);
            if (syn2_act_) synskel2_.set_nibble_context(xk_syn2_);
            if (balance_act_) balance_.set_nibble_context(xk_balance_);
            if (balance2_act_) balance2_.set_nibble_context(xk_balance2_);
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
            word1_.prefetch(bh_[7] ^ hn);
            word2_.prefetch(bh_[8] ^ hn);
            sp13_.prefetch(bh_[9] ^ hn);
            sp24_.prefetch(bh_[10] ^ hn);
            rec0_.prefetch(bh_[11] ^ hn);

            o2_.set_nibble_context(bh_[0] ^ hn);
            o3_.set_nibble_context(bh_[1] ^ hn);
            o4_.set_nibble_context(bh_[2] ^ hn);
            o6_.set_nibble_context(bh_[3] ^ hn);
            o8_.set_nibble_context(bh_[4] ^ hn);
            o12_.set_nibble_context(bh_[5] ^ hn);
            word0_.set_nibble_context(bh_[6] ^ hn);
            word1_.set_nibble_context(bh_[7] ^ hn);
            word2_.set_nibble_context(bh_[8] ^ hn);
            sp13_.set_nibble_context(bh_[9] ^ hn);
            sp24_.set_nibble_context(bh_[10] ^ hn);
            rec0_.set_nibble_context(bh_[11] ^ hn);
            if (syn_act_) synskel_.set_nibble_context(xk_syn_ ^ hn);
            if (syn2_act_) synskel2_.set_nibble_context(xk_syn2_ ^ hn);
            if (balance_act_) balance_.set_nibble_context(xk_balance_ ^ hn);
            if (balance2_act_) balance2_.set_nibble_context(xk_balance2_ ^ hn);
            nib_ctx = 1;
        } else {
            nib_ctx = (bit_idx < 4) ? c0_ : (c0_ - ((c0_ >> (bit_idx - 4)) << (bit_idx - 4)) + (1 << (bit_idx - 4)));
        }

        uint32_t icm_h = hash32((uint32_t)c0_ | ((uint32_t)c1_ << 8) | ((uint32_t)c2_ << 16));
        int o0_cx = (bits_ & 2) ? ((is_b2_ << 8) | c0_) : c0_;
        int c1_bank = (bits_ & 4) ? ((after_tok2_ << 8) | c1_ctx_) : (int)c1_ctx_;

        in_[0]  = G_TAB.stretch12[o0_.p12(o0_cx)];
        in_[1]  = G_TAB.stretch12[o1_.p12((c1_bank << 8) | c0_)];
        in_[2]  = G_TAB.stretch12[o2_.predict(nib_ctx)];
#if FUS_REP3
        in_[3]  = G_TAB.stretch12[dd0_.p12((uint32_t)(hash64(dh_[0] ^ (uint64_t)c0_) & dmask_))];
#elif FUS_USE_MSLOW
        in_[3]  = G_TAB.stretch12[o0s_.p12(o0_cx)];
#else
        in_[3]  = G_TAB.stretch12[o3_.predict(nib_ctx)];
#endif
        in_[4]  = G_TAB.stretch12[o4_.predict(nib_ctx)];
#if FUS_REP5
        in_[5]  = G_TAB.stretch12[dd1_.p12((uint32_t)(hash64(dh_[1] ^ (uint64_t)c0_) & dmask_))];
#else
        in_[5]  = G_TAB.stretch12[o6_.predict(nib_ctx)];
#endif
#if FUS_REP6
        in_[6]  = G_TAB.stretch12[dd2_.p12((uint32_t)(hash64(dh_[2] ^ (uint64_t)c0_) & dmask_))];
#else
        in_[6]  = G_TAB.stretch12[o8_.predict(nib_ctx)];
#endif
        in_[7]  = G_TAB.stretch12[o12_.predict(nib_ctx)];
        in_[8]  = G_TAB.stretch12[word0_.predict(nib_ctx)];
        in_[9]  = G_TAB.stretch12[word1_.predict(nib_ctx)];
#if FUS_REP10
        in_[10] = G_TAB.stretch12[dd3_.p12((uint32_t)(hash64(dh_[3] ^ (uint64_t)c0_) & dmask_))];
#elif FUS_USE_MSLOW
        in_[10] = G_TAB.stretch12[o1s_.p12((c1_bank << 8) | c0_)];
#else
        in_[10] = G_TAB.stretch12[word2_.predict(nib_ctx)];
#endif
        in_[11] = G_TAB.stretch12[sp13_.predict(nib_ctx)];
        in_[12] = G_TAB.stretch12[sp24_.predict(nib_ctx)];
        in_[13] = G_TAB.stretch12[rec0_.predict(nib_ctx)];
        in_[14] = G_TAB.stretch12[match_.predict(bit_idx)];
#if FUS_USE_O2D
        uint32_t o2k = (uint32_t)c0_ | ((uint32_t)c1_ctx_ << 8) | ((uint32_t)c2_ << 16) |
                       ((uint32_t)is_b2_ << 24) | ((uint32_t)after_tok2_ << 25);
        in_[15] = G_TAB.stretch12[o2d_.p12(hash32(o2k) & o2d_mask_)];
#elif FUS_REP15
        in_[15] = G_TAB.stretch12[dd2_.p12((uint32_t)(hash64(dh_[2] ^ ((uint64_t)c0_ << 8)) & dmask_))];
#elif FUS_USE_MSLOW
        in_[15] = G_TAB.stretch12[o1t_.p12((c1_bank << 8) | c0_)];
#else
        in_[15] = G_TAB.stretch12[icm_.predict(icm_h)];
#endif
#if FUS_USE_TOP3
        top_.predict_all(in_ + 16);
        for (int i = 0; i < 16; ++i) {
            if ((FUS_TOP3_LANES & (1u << i)) == 0) in_[16 + i] = 0;
        }
#else
        for (int i = 16; i < NUM_MODELS; ++i) in_[i] = 0;
#endif

        for (int i = 0; i < 16; ++i) {
            if ((FUS_INPUT_MASK & (1u << i)) == 0) in_[i] = 0;
        }

#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.predict_all(in_ + 32);
#else
        in_[32] = in_[33] = in_[34] = in_[35] = 0;
#endif
#if FUS_TL_SYNSKEL
        if (syn2_act_) {
            int q = synskel2_.predict(nib_ctx);
            in_[35] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        } else {
            in_[35] = 0;
        }
#else
        in_[35] = 0;
#endif
        in_[36] = 0;
        in_[37] = 0;
        in_[38] = 0;
        in_[39] = 0;
#if FUS_TL_SYNSKEL
        if (syn_act_) {
            int q = synskel_.predict(nib_ctx);
            in_[36] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif
#if FUS_TL_BALANCE
        if (balance_act_) {
            int q = balance_.predict(nib_ctx);
            in_[37] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif
#if FUS_TL_BALANCE
        if (balance2_act_) {
            int q = balance2_.predict(nib_ctx);
            in_[38] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif
#if FUS_TL_DMC
        {
            uint16_t q = dmc_.input_q12();
            in_[39] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif

        int ml = match_.length();
        int mb = dict_
            ? ((ml == 0) ? 0 : (ml < 4 ? 1 : (ml < 7 ? 2 : (ml < 12 ? 3 : (ml < 20 ? 4 : (ml < 40 ? 5 : (ml < 80 ? 6 : 7)))))))
            : ((ml == 0) ? 0 : (ml < 6 ? 1 : (ml < 10 ? 2 : (ml < 16 ? 3 : (ml < 32 ? 4 : (ml < 64 ? 5 : (ml < 128 ? 6 : 7)))))));

        int d0 = mix0_.predict((c1_bank << 3) | bit_idx, in_);
        int m1_hi = (bits_ & 8) ? ((is_b2_ << 3) | mb) : mb;
        int d1 = mix1_.predict((m1_hi << 8) | c0_, in_);
        int col_b = dict_ ? ((tcol_ < 64) ? tcol_ : 63) : ((col_ < 64) ? col_ : 63);
        int d2 = mix2_.predict((col_b << 4) | c1_class_, in_);
        int d3 = 0, d4 = 0, d5 = 0;
#if FUS_USE_EXTRA_MIXERS
        d3 = mix3_.predict((c1_class_ << 7) | (c2_class_ << 3) | bit_idx, in_);
        // Token/match regime signature: unlike CMTurbo's raw-byte hit mask, this
        // uses the transform-specific byte role state that actually exists here.
        int h4 = ((ml > 0) ? 8 : 0) | (is_b2_ ? 4 : 0) | (after_tok2_ ? 2 : 0) |
                 ((tok_state_ != 0) ? 1 : 0);
        d4 = mix4_.predict((h4 << 7) | (c1_class_ << 3) | bit_idx, in_);
        int wbin = (wlen_ == 0) ? 0 : (wlen_ < 3 ? 1 : (wlen_ < 5 ? 2 :
                   (wlen_ < 8 ? 3 : (wlen_ < 12 ? 4 : (wlen_ < 16 ? 5 :
                   (wlen_ < 24 ? 6 : 7))))));
        d5 = mix5_.predict((wbin << 7) | (c1_class_ << 3) | bit_idx, in_);
#endif

#if FUS_USE_METAMIX
        alignas(16) int16_t mv[8] = {
            (int16_t)d0, (int16_t)d1, (int16_t)d2, (int16_t)d3,
            (int16_t)d4, (int16_t)d5, in_[14], 256
        };
        int meta_cx = (((mb << 1) | is_b2_) << 5) | ((c1_class_ & 3) << 3) | bit_idx;
        int d_mix = meta_.predict(meta_cx, mv);
        uint16_t p_mix = meta_.last_p16();
#else
#if FUS_USE_EXTRA_MIXERS
        int d_mix = (d0 * 2 + d1 * 2 + d2 + d3 + d4 + d5) >> 3;
#else
        int d_mix = (d0 * 2 + d1 * 2 + d2) / 5;
#endif
        uint16_t p_mix = G_TAB.squash(d_mix);
#endif

        uint16_t p_a0 = apm0_.p(d_mix, (c1_bank << 4) | (nib_ctx & 15));
        int d_a0 = G_TAB.stretch_p16(p_a0);
        int a1_cx = (bits_ & 8) ? ((c0_ << 4) | (is_b2_ << 3) | mb) : ((c0_ << 3) | mb);
#if FUS_USE_APM3
        int d_1 = (d_mix * 3 + d_a0) >> 2;
        uint16_t p_a1 = apm1_.p(d_1, a1_cx);
        int d_a1 = G_TAB.stretch_p16(p_a1);
        int d_2 = (d_1 + d_a1) >> 1;
        int apm2_cx = (c1_class_ << 7) | (c2_class_ << 3) | bit_idx;
        uint16_t p_a2 = apm2_.p(d_2, apm2_cx);
        uint32_t p_final = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 3u +
                            (uint32_t)p_a1 * 6u + (uint32_t)p_a2 * 5u) >> 4;
#else
        uint16_t p_a1 = apm1_.p((d_mix + d_a0) >> 1, a1_cx);
        uint32_t p_final = ((uint32_t)p_mix + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 3u) / 6u;
#endif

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
#if FUS_USE_MSLOW
        o0s_.update(bit);
        o1s_.update(bit);
        o1t_.update(bit);
#endif
        if (!FUS_REP3 && !FUS_USE_MSLOW) o3_.update(bit);
        o4_.update(bit);
        if (!FUS_REP5) o6_.update(bit);
        if (!FUS_REP6) o8_.update(bit);
        o12_.update(bit);
        word0_.update(bit);
        word1_.update(bit);
        if (!FUS_REP10 && !FUS_USE_MSLOW) word2_.update(bit);
        sp13_.update(bit);
        sp24_.update(bit);
        rec0_.update(bit);
#if FUS_USE_DSEL
        if (FUS_REP3) dd0_.update(bit);
        if (FUS_REP5) dd1_.update(bit);
        if (FUS_REP6 || FUS_REP15) dd2_.update(bit);
        if (FUS_REP10) dd3_.update(bit);
#endif
        match_.update(bit, bit_idx);
#if FUS_USE_O2D
        o2d_.update(bit);
#else
        if (!FUS_USE_MSLOW) icm_.update(bit);
#endif
#if FUS_USE_TOP3
        top_.update_bit(bit);
        if (bit_idx == 1 || bit_idx == 3 || bit_idx == 5) top_.decay_esc();
#endif
#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.update_bit(bit);
        if (bit_idx == 1 || bit_idx == 3 || bit_idx == 5) topx_.decay_esc();
#endif
#if FUS_TL_SYNSKEL
        if (syn_act_) synskel_.update(bit);
        if (syn2_act_) synskel2_.update(bit);
#endif
#if FUS_TL_BALANCE
        if (balance_act_) balance_.update(bit);
        if (balance2_act_) balance2_.update(bit);
#endif
#if FUS_TL_DMC
        dmc_.update_bit(bit);
#endif

        mix0_.update(bit, in_);
        mix1_.update(bit, in_);
        mix2_.update(bit, in_);
#if FUS_USE_EXTRA_MIXERS
        mix3_.update(bit, in_);
        mix4_.update(bit, in_);
        mix5_.update(bit, in_);
#endif
#if FUS_USE_METAMIX
        meta_.update(bit);
#endif
        apm0_.update(bit);
        apm1_.update(bit);
#if FUS_USE_APM3
        apm2_.update(bit);
#endif

        c0_ = (c0_ << 1) | bit;
    }

    inline void finish_byte(uint8_t b) noexcept {
#if FUS_USE_TOP3
        top_.finish_byte(b);
#else
        (void)b;
#endif
#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.finish_byte(b);
#endif
    }

private:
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
        sstate_.update_byte(ch);
    }

    inline void push_token_event(uint32_t tok_id, uint32_t stem_hash, uint8_t last_b,
                                 bool has_nl, uint8_t dcol) noexcept {
        t3_ = t2_;
        t2_ = t1_;
        t1_ = tok_id;
        s3_ = s2_;
        s2_ = s1_;
        s1_ = stem_hash;
        r3_ = r2_;
        r2_ = r1_;
        l3_ = l2_;
        l2_ = l1_;
        uint32_t role = tok_id >> 16;
        uint32_t tid = tok_id & 0xffffu;
        uint32_t tlen = 1;
        if (role == 2 && dict_ && tid < dict_->meta1.size()) {
            tlen = dict_->meta1[tid].len;
        } else if (role >= 3 && dict_ && tid < dict_->meta2.size()) {
            tlen = dict_->meta2[tid].len + ((role != 3 && role != 5) ? 1u : 0u);
        }
        r1_ = (uint8_t)std::min<uint32_t>(role, 15);
        l1_ = (uint8_t)std::min<uint32_t>(tlen, 255);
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
    int level_ = 1;
    uint16_t bits_;
    uint32_t pos_ = 0;
    uint8_t c1_ = 0, c2_ = 0, c3_ = 0, c4_ = 0, c5_ = 0, c6_ = 0;
    uint8_t c1_ctx_ = 0;
    int c0_ = 1;
    int c1_class_ = 0;
    int c2_class_ = 0;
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
    uint8_t r1_ = 0, r2_ = 0, r3_ = 0;
    uint8_t l1_ = 0, l2_ = 0, l3_ = 0;
    std::array<uint32_t, 256> prev_tline_;
    std::array<uint32_t, 256> cur_tline_;
    int tcol_ = 0;

    uint64_t bh_[12];
    uint64_t th_[16] = {};
    alignas(16) int16_t in_[NUM_MODELS];

    DirectMap o0_, o1_;
#if FUS_USE_MSLOW
    DirectMap o0s_, o1s_, o1t_;
#endif
#if FUS_USE_O2D
    DirectMap o2d_;
    uint32_t o2d_mask_ = 0;
#endif
#if FUS_USE_DSEL
    DirectMap dd0_, dd1_, dd2_, dd3_;
    uint64_t dh_[4] = {};
    uint32_t dmask_ = 0;
#endif
    NibbleHashModel o2_, o3_, o4_, o6_, o8_, o12_;
    NibbleHashModel word0_, word1_, word2_;
    NibbleHashModel sp13_, sp24_, rec0_;
    NibbleHashModel synskel_, synskel2_, balance_, balance2_;
    StructuralState sstate_;
    uint64_t xh_[8] = {};
    uint64_t xk_syn_ = 0, xk_syn2_ = 0, xk_balance_ = 0, xk_balance2_ = 0;
    uint32_t xact_top_ = 0;
    bool syn_act_ = false, syn2_act_ = false, balance_act_ = false, balance2_act_ = false;
    Top3Bank8 topx_;
    DmcModelLite dmc_;
    Top3Bank16 top_;
    MatchModel match_;
    IndirectModel icm_;
    Mixer mix0_, mix1_, mix2_, mix3_, mix4_, mix5_;
    APM apm0_, apm1_;
    MetaMixer8 meta_;
    APM apm2_;
};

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
        pred.start_byte(pos);
        uint8_t b = in[pos];
        for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
            int bit = (b >> (7 - bit_idx)) & 1;
            uint16_t p = pred.predict_bit(bit_idx);
            enc.encode(bit, p);
            pred.update_bit(bit, bit_idx);
        }
        pred.finish_byte(b);
    }
    enc.finish();
    return out;
}

static void decompress_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level,
                             const DynDict *dict = nullptr, uint16_t cm_bits = 0,
                             int lr_shift = 7, int apm_rate = 7) {
    Predictor pred(out, level, dict, cm_bits, lr_shift, apm_rate);
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        pred.start_byte(pos);
        uint8_t b = 0;
        for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
            uint16_t p = pred.predict_bit(bit_idx);
            int bit = dec.decode(p);
            pred.update_bit(bit, bit_idx);
            b = (uint8_t)((b << 1) | bit);
        }
        out[pos] = b;
        pred.finish_byte(b);
    }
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
static void write_u64(std::vector<uint8_t> &buf, uint64_t v) {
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
                                     DynDict &dict, std::vector<uint8_t> &xfm_out) {
    std::array<uint64_t, 256> raw_freq{};
    for (size_t i = 0; i < n; ++i) raw_freq[data[i]]++;

    int rare_cnt = 0;
    uint64_t rare_thr = std::max<uint64_t>(4, n / 2000);
    for (int b = 0; b < 256; ++b) if (raw_freq[b] <= rare_thr) ++rare_cnt;
    if (rare_cnt < 16) return false;

    int max_mods = (cfg.mode == XfmMode::Subword) ? 1 : (cfg.mode == XfmMode::SubwordDual ? 2 : std::clamp(cfg.max_mods, 1, NUM_MODS));
    std::vector<Span> spans;
    tokenize_subword(data, n, (cfg.mode == XfmMode::SubwordFold) ? max_mods : 0, cfg.merge_brackets, spans);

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

    auto t0 = std::chrono::steady_clock::now();

    DynDict dict;
    std::vector<uint8_t> xfm_data;
    std::vector<uint8_t> dict_raw, dict_comp;
    bool use_xfm = false;

    if (cfg.mode != XfmMode::None && fsize >= 4096) {
        bool ok = build_and_encode_subword(data.data(), fsize, cfg, dict, xfm_data);
        if (ok && !xfm_data.empty()) {
            dict_raw = serialize_dict(dict);
            const size_t effective_xfm = xfm_data.size() + dict_raw.size() / 2;
            if ((__uint128_t)effective_xfm * FUS_XFM_GATE_NUM <= (__uint128_t)fsize * FUS_XFM_GATE_DEN) {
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

    uint32_t nblocks = 1;
    if (stream_size > 0) {
        if (block_size > 0) {
            nblocks = (uint32_t)((stream_size + block_size - 1) / block_size);
        } else {
            uint64_t max_blk = std::max<uint64_t>(1, stream_size / (128 * 1024));
            nblocks = (uint32_t)std::min<uint64_t>(threads, max_blk);
        }
    }

    struct BlockRange { uint64_t off; uint32_t len; };
    std::vector<BlockRange> ranges;
    if (nblocks <= 1) {
        ranges.push_back({0, (uint32_t)stream_size});
        nblocks = 1;
    } else {
        uint64_t prev_off = 0;
        for (uint32_t i = 0; i < nblocks; ++i) {
            uint64_t target = (stream_size * (i + 1)) / nblocks;
            uint64_t end = (i + 1 == nblocks)
                               ? stream_size
                               : (use_xfm ? align_to_token_boundary(stream_ptr, stream_size, target, dict) : target);
            if (end > prev_off) {
                ranges.push_back({prev_off, (uint32_t)(end - prev_off)});
                prev_off = end;
            }
        }
        nblocks = (uint32_t)ranges.size();
    }

    uint16_t eff_bits = use_xfm ? cfg.cm_bits : 0;
    int eff_lr = use_xfm ? cfg.lr_shift : 7;
    int eff_apm = use_xfm ? cfg.apm_rate : 7;

    std::vector<std::vector<uint8_t>> comp_blocks(nblocks);
    std::atomic<uint32_t> next_blk{0};
    int nworkers = (int)std::min<uint32_t>(threads, nblocks);
    std::vector<std::thread> workers;
    workers.reserve(nworkers);
    for (int w = 0; w < nworkers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                uint32_t bi = next_blk.fetch_add(1);
                if (bi >= nblocks) break;
                comp_blocks[bi] = compress_block(
                    stream_ptr + ranges[bi].off, ranges[bi].len, level,
                    use_xfm ? &dict : nullptr, eff_bits, eff_lr, eff_apm);
            }
        });
    }
    for (auto &th : workers) th.join();

    // Serialize framed archive
    std::vector<uint8_t> header;
    write_u32(header, MAGIC);
    header.push_back(FORMAT_VERSION);
    header.push_back((uint8_t)level);
    header.push_back(use_xfm ? 1u : 0u);
    header.push_back((uint8_t)((eff_lr & 15) | ((eff_apm & 15) << 4)));
    write_u64(header, fsize);
    if (use_xfm) {
        write_u16(header, eff_bits);
        write_u64(header, stream_size);
        write_u32(header, (uint32_t)dict_raw.size());
        write_u32(header, (uint32_t)dict_comp.size());
    }
    write_u32(header, nblocks);
    for (uint32_t i = 0; i < nblocks; ++i) {
        write_u32(header, ranges[i].len);
        write_u32(header, (uint32_t)comp_blocks[i].size());
    }

    uint64_t total_comp = header.size() + (use_xfm ? dict_comp.size() : 0);
    for (uint32_t i = 0; i < nblocks; ++i) total_comp += comp_blocks[i].size();

    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    fout.write((const char *)header.data(), (std::streamsize)header.size());
    if (use_xfm && !dict_comp.empty()) {
        fout.write((const char *)dict_comp.data(), (std::streamsize)dict_comp.size());
    }
    for (uint32_t i = 0; i < nblocks; ++i) {
        fout.write((const char *)comp_blocks[i].data(), (std::streamsize)comp_blocks[i].size());
    }
    fout.close();

    int nmods = 0;
    for (int m = 0; m < NUM_MODS; ++m) if (!dict.mod_prefixes[m].empty()) ++nmods;
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double shrink = stream_size ? (double)fsize / (double)stream_size : 1.0;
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
    return 0;
}

static int run_decompress(const std::string &inpath, const std::string &outpath, int threads) {
    std::ifstream fin(inpath, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", inpath.c_str()); return 1; }
    size_t csize = (size_t)fin.tellg();
    fin.seekg(0);
    std::vector<uint8_t> comp(csize);
    if (csize > 0) fin.read((char *)comp.data(), (std::streamsize)csize);
    fin.close();

    auto t0 = std::chrono::steady_clock::now();
    if (csize < 20 || read_u32(comp.data()) != MAGIC) {
        std::fprintf(stderr, "invalid pipr archive\n");
        return 1;
    }
    uint8_t ver = comp[4];
    int level = comp[5];
    bool use_xfm = (comp[6] & 1u) != 0;
    uint8_t rates = comp[7];
    if (ver != FORMAT_VERSION) {
        std::fprintf(stderr, "unsupported format version %u\n", ver);
        return 1;
    }
    int lr_shift = rates & 15;
    int apm_rate = (rates >> 4) & 15;
    if (lr_shift == 0) lr_shift = 7;
    if (apm_rate == 0) apm_rate = 7;

    size_t off = 8;
    uint64_t raw_size = read_u64(comp.data() + off); off += 8;
    uint64_t stream_size = raw_size;
    uint16_t cm_bits = 0;
    uint32_t dict_raw_len = 0, dict_comp_len = 0;
    if (use_xfm) {
        if (off + 18 > csize) { std::fprintf(stderr, "truncated xfm header\n"); return 1; }
        cm_bits = read_u16(comp.data() + off); off += 2;
        stream_size = read_u64(comp.data() + off); off += 8;
        dict_raw_len = read_u32(comp.data() + off); off += 4;
        dict_comp_len = read_u32(comp.data() + off); off += 4;
    }
    if (off + 4 > csize) { std::fprintf(stderr, "truncated block count\n"); return 1; }
    uint32_t nblocks = read_u32(comp.data() + off); off += 4;

    if (off + (size_t)nblocks * 8 > csize) { std::fprintf(stderr, "truncated block table\n"); return 1; }
    struct BlockMeta { uint64_t raw_off; uint32_t raw_len; size_t comp_off; uint32_t comp_len; };
    std::vector<BlockMeta> metas(nblocks);
    uint64_t roff = 0;
    size_t payload_off = off + (size_t)nblocks * 8;
    size_t dict_off = payload_off;
    size_t coff = payload_off + (use_xfm ? (size_t)dict_comp_len : 0);

    for (uint32_t i = 0; i < nblocks; ++i) {
        uint32_t rl = read_u32(comp.data() + off + i * 8);
        uint32_t cl = read_u32(comp.data() + off + i * 8 + 4);
        metas[i] = {roff, rl, coff, cl};
        roff += rl;
        coff += cl;
    }
    if (roff != stream_size || coff != csize) {
        std::fprintf(stderr, "corrupt archive block table\n");
        return 1;
    }

    DynDict dict;
    if (use_xfm) {
        std::vector<uint8_t> dict_raw(dict_raw_len);
        decompress_block(comp.data() + dict_off, dict_comp_len, dict_raw.data(), dict_raw_len, -1, nullptr, 0, 7, 7);
        if (!deserialize_dict(dict_raw.data(), dict_raw.size(), dict)) {
            std::fprintf(stderr, "corrupt dictionary\n");
            return 1;
        }
    }

    std::vector<uint8_t> stream_out(stream_size);
    std::atomic<uint32_t> next_blk{0};
    int nworkers = (int)std::min<uint32_t>(threads, nblocks);
    std::vector<std::thread> workers;
    workers.reserve(nworkers);
    for (int w = 0; w < nworkers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                uint32_t bi = next_blk.fetch_add(1);
                if (bi >= nblocks) break;
                const auto &m = metas[bi];
                decompress_block(comp.data() + m.comp_off, m.comp_len,
                                 stream_out.data() + m.raw_off, m.raw_len, level,
                                 use_xfm ? &dict : nullptr, use_xfm ? cm_bits : 0, lr_shift, apm_rate);
            }
        });
    }
    for (auto &th : workers) th.join();

    std::vector<uint8_t> final_out;
    const uint8_t *out_ptr = stream_out.data();
    size_t out_len = stream_out.size();
    if (use_xfm) {
        if (!inverse_transform(stream_out.data(), stream_out.size(), dict, final_out, raw_size)) {
            std::fprintf(stderr, "inverse transform failed\n");
            return 1;
        }
        out_ptr = final_out.data();
        out_len = final_out.size();
    }

    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (out_len > 0) fout.write((const char *)out_ptr, (std::streamsize)out_len);
    fout.close();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "DECOMPRESSED comp=%zu raw=%llu blocks=%u threads=%d time=%.3fs (%.2f MB/s)\n",
        csize, (unsigned long long)raw_size, nblocks, nworkers, dt, raw_size / std::max(dt, 1e-9) / 1e6);
    return 0;
}

} // namespace pipr

static pipr::CodeOrder parse_order(const std::string &o) {
    if (o == "freq") return pipr::CodeOrder::Freq;
    if (o == "alpha") return pipr::CodeOrder::Alpha;
    if (o == "suffix") return pipr::CodeOrder::Suffix;
    if (o == "class_freq") return pipr::CodeOrder::ClassFreq;
    if (o == "class_alpha") return pipr::CodeOrder::ClassAlpha;
    std::fprintf(stderr, "unknown order %s\n", o.c_str());
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage: %s c|d <in> <out> [--threads N] [--level 0|1|2|3] [--block-mb M] [--max-bytes B]\n"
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
    int level = 0;
    uint64_t block_size = 0;
    uint64_t max_bytes = 0;
    pipr::XfmConfig cfg;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--level" && i + 1 < argc) level = std::atoi(argv[++i]);
        else if (a == "--block-mb" && i + 1 < argc) block_size = (uint64_t)std::atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (a == "--max-bytes" && i + 1 < argc) max_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (a == "--xfm" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "none") cfg.mode = pipr::XfmMode::None;
            else if (m == "subword") cfg.mode = pipr::XfmMode::Subword;
            else if (m == "subword_dual") cfg.mode = pipr::XfmMode::SubwordDual;
            else if (m == "subword_fold") cfg.mode = pipr::XfmMode::SubwordFold;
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
    if (mode == "c") return pipr::run_compress(inpath, outpath, threads, level, block_size, max_bytes, cfg);
    if (mode == "d") return pipr::run_decompress(inpath, outpath, threads);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
