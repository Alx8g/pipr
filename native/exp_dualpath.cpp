// exp_cmturbo.cpp — CMTurbo: Cache-Optimal High-Speed Context Mixing + Stronger Models + Seed-Warmed Parallelism
// 100% general-purpose, zero corpus hardcoding, zero external priors, bit-exact symmetric encode/decode.
// Built for Apple Silicon (ARM64 NEON), portable C++20.
//
// Compile: clang++ -O3 -mcpu=apple-m1 -std=c++20 -pthread native/exp_cmturbo.cpp -o native/exp_cmturbo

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
#include <string>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define CMT_NEON 1
#else
#define CMT_NEON 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define CMT_INLINE __attribute__((always_inline)) inline
#else
#define CMT_INLINE inline
#endif

// Optional compile-time ablation switches (all ON = 1 by default)
#ifndef CMT_USE_NEW_STATETABLE
#define CMT_USE_NEW_STATETABLE 1
#endif
#ifndef CMT_USE_UPGRADED_MATCH
#define CMT_USE_UPGRADED_MATCH 1
#endif
#ifndef CMT_USE_METAMIX
#define CMT_USE_METAMIX 1
#endif
#ifndef CMT_USE_ADAPTIVE_LR
#define CMT_USE_ADAPTIVE_LR 1
#endif
#ifndef CMT_USE_APM3
#define CMT_USE_APM3 1
#endif
#ifndef CMT_USE_EXTRA_MODELS
#define CMT_USE_EXTRA_MODELS 1
#endif

namespace cmturbo {

static constexpr uint32_t MAGIC = 0x544D4350u; // "PCMT"
static constexpr uint8_t FORMAT_VERSION = 2;

// ---------------------------------------------------------------------------
// Fast 64-bit / 32-bit mixing hashes
// ---------------------------------------------------------------------------
static CMT_INLINE uint64_t hash64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static CMT_INLINE uint32_t hash32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// ---------------------------------------------------------------------------
// Demand-paged zero-initialized buffer (calloc avoids eager zero-fill page faults)
// Supports deep copy for fast seed-warmed predictor cloning!
// ---------------------------------------------------------------------------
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

    ZeroBuf(const ZeroBuf &o) : n_(o.n_) {
        if (n_ > 0) {
            ptr_ = static_cast<T *>(std::malloc(n_ * sizeof(T)));
            if (!ptr_) std::abort();
            std::memcpy(ptr_, o.ptr_, n_ * sizeof(T));
        }
    }
    ZeroBuf &operator=(const ZeroBuf &o) {
        if (this == &o) return *this;
        std::free(ptr_);
        n_ = o.n_;
        if (n_ > 0) {
            ptr_ = static_cast<T *>(std::malloc(n_ * sizeof(T)));
            if (!ptr_) std::abort();
            std::memcpy(ptr_, o.ptr_, n_ * sizeof(T));
        } else {
            ptr_ = nullptr;
        }
        return *this;
    }
    ZeroBuf(ZeroBuf &&o) noexcept : ptr_(o.ptr_), n_(o.n_) {
        o.ptr_ = nullptr;
        o.n_ = 0;
    }
    ZeroBuf &operator=(ZeroBuf &&o) noexcept {
        if (this == &o) return *this;
        std::free(ptr_);
        ptr_ = o.ptr_;
        n_ = o.n_;
        o.ptr_ = nullptr;
        o.n_ = 0;
        return *this;
    }

    CMT_INLINE T &operator[](size_t i) noexcept { return ptr_[i]; }
    CMT_INLINE const T &operator[](size_t i) const noexcept { return ptr_[i]; }
    CMT_INLINE T *data() noexcept { return ptr_; }
    CMT_INLINE const T *data() const noexcept { return ptr_; }
    CMT_INLINE size_t size() const noexcept { return n_; }
    CMT_INLINE size_t bytes() const noexcept { return n_ * sizeof(T); }

private:
    T *ptr_ = nullptr;
    size_t n_ = 0;
};

// ---------------------------------------------------------------------------
// L1-Cache-Friendly Global Probability LUTs (~20 KB total, fits in L1D!)
// ---------------------------------------------------------------------------
struct Tables {
    alignas(64) std::array<int16_t, 4096> stretch12;     // 8 KB: p12 in [0..4095] -> [-2048..2047]
    alignas(64) std::array<int16_t, 32> stretch_lo16;    // 64 B: exact p16 in [0..31]
    alignas(64) std::array<int16_t, 65536> stretch16_full; // exact branchless materialization of stretch_p16
    alignas(64) std::array<uint16_t, 4096> squash16;     // 8 KB: d+2048 in [0..4095] -> p16 in [1..65535]
    alignas(64) std::array<uint16_t, 1024> dt;           // 2 KB: reciprocal table for StateMap updates
    alignas(64) std::array<int16_t, 1024> log256;        // 2 KB: 256 * ln(k) for exact integer fallback
    alignas(64) std::array<int32_t, 256> mixer_lr;       // 1 KB: adaptive per-context mixer LR schedule
    alignas(64) std::array<int32_t, 256> meta_lr;        // 1 KB: adaptive 2nd-stage meta-mixer LR schedule

    Tables() {
        for (int i = 0; i < 4096; ++i) {
            double d = (i - 2048) / 256.0;
            double p = 1.0 / (1.0 + std::exp(-d));
            int v = (int)std::llround(p * 65536.0);
            squash16[i] = (uint16_t)std::clamp(v, 1, 65535);

            double pf = (i + 0.5) / 4096.0;
            double s = std::log(pf / (1.0 - pf)) * 256.0;
            stretch12[i] = (int16_t)std::clamp((int)std::llround(s), -2048, 2047);
        }
        for (int i = 0; i < 32; ++i) {
            double pf = (i + 0.5) / 65536.0;
            double s = std::log(pf / (1.0 - pf)) * 256.0;
            stretch_lo16[i] = (int16_t)std::clamp((int)std::llround(s), -2048, 2047);
        }
        for (int i = 0; i < 1024; ++i) {
            dt[i] = (uint16_t)(16384 / (i + i + 3));
            log256[i] = (i == 0) ? 0 : (int16_t)std::llround(std::log((double)i) * 256.0);
        }
        // Adaptive learning rate schedule for Q15 vqrdmulhq_s16:
        // Fixed baseline lr_shift=7 corresponds to err16 = err65536 >> 2 = (err * 16384) >> 16.
        // Early counts (0..15) adapt ~2.5x faster, decaying smoothly to ~0.75x at high counts!
        for (int c = 0; c < 256; ++c) {
#if CMT_USE_ADAPTIVE_LR
            double scale = 44000.0 / std::sqrt((double)c + 5.0) + 7500.0;
            mixer_lr[c] = (int32_t)std::clamp((int)std::llround(scale), 8000, 32000);
            double mscale = 52000.0 / std::sqrt((double)c + 4.0) + 6000.0;
            meta_lr[c] = (int32_t)std::clamp((int)std::llround(mscale), 6000, 32000);
#else
            mixer_lr[c] = 16384; // exact equivalent of >> 2 (lr_shift = 7)
            meta_lr[c] = 16384;
#endif
        }
        for (int p = 0; p < 65536; ++p) {
            if (p < 32) stretch16_full[p] = stretch_lo16[p];
            else if (p > 65503) stretch16_full[p] = -stretch_lo16[65535 - p];
            else stretch16_full[p] = stretch12[p >> 4];
        }
    }

    CMT_INLINE uint16_t squash(int d) const noexcept {
        if (d < -2048) return 1;
        if (d > 2047) return 65535;
        return squash16[d + 2048];
    }

    CMT_INLINE int stretch_p16(uint16_t p16) const noexcept {
        return stretch16_full[p16];
    }
};

static const Tables G_TAB;

// ---------------------------------------------------------------------------
// Upgraded 256-State Bit-History StateTable
// Distinguishes last_bit on small mixed counts + aggressive regime-shift minority decay!
// Split next0[256] / next1[256] for 1-load branchless transitions.
// ---------------------------------------------------------------------------
struct StateTable {
    alignas(64) uint8_t next0[256];
    alignas(64) uint8_t next1[256];
    alignas(64) uint16_t init_p12[256];
    alignas(64) uint8_t prio[256];

    StateTable() {
#if CMT_USE_NEW_STATETABLE
        struct St { uint8_t n0, n1; int8_t last; }; // last: -1 = don't care / pure, 0 or 1 = last bit seen
        std::vector<St> st;
        st.reserve(256);

        // State 0: unseen (0, 0)
        st.push_back({0, 0, -1});

        // Pure runs: (k, 0) and (0, k) for k = 1..42 -> 84 states (1..84)
        for (int k = 1; k <= 42; ++k) {
            st.push_back({(uint8_t)k, 0, 0});
            st.push_back({0, (uint8_t)k, 1});
        }

        // Last-bit-aware small mixed counts: 1 <= n0 <= 4, 1 <= n1 <= 4, last in {0, 1} -> 32 states (85..116)
        for (int n0 = 1; n0 <= 4; ++n0) {
            for (int n1 = 1; n1 <= 4; ++n1) {
                st.push_back({(uint8_t)n0, (uint8_t)n1, 0});
                st.push_back({(uint8_t)n0, (uint8_t)n1, 1});
            }
        }
        // Last-bit-aware skewed small counts: (5..8, 1) and (1, 5..8), last in {0, 1} -> 16 states (117..132)
        for (int k = 5; k <= 8; ++k) {
            st.push_back({(uint8_t)k, 1, 0});
            st.push_back({(uint8_t)k, 1, 1});
            st.push_back({1, (uint8_t)k, 0});
            st.push_back({1, (uint8_t)k, 1});
        }
        // Last-bit-aware (5..6, 2) and (2, 5..6), last in {0, 1} -> 8 states (133..140)
        for (int k = 5; k <= 6; ++k) {
            st.push_back({(uint8_t)k, 2, 0});
            st.push_back({(uint8_t)k, 2, 1});
            st.push_back({2, (uint8_t)k, 0});
            st.push_back({2, (uint8_t)k, 1});
        }
        // Remaining exact mixed counts up to 8x8 (without last-bit split) -> 40 states (141..180)
        for (int n0 = 1; n0 <= 8; ++n0) {
            for (int n1 = 1; n1 <= 8; ++n1) {
                if (n0 <= 4 && n1 <= 4) continue;
                if ((n0 == 1 && n1 >= 5 && n1 <= 8) || (n1 == 1 && n0 >= 5 && n0 <= 8)) continue;
                if ((n0 == 2 && (n1 == 5 || n1 == 6)) || (n1 == 2 && (n0 == 5 || n0 == 6))) continue;
                st.push_back({(uint8_t)n0, (uint8_t)n1, -1});
            }
        }
        // Skewed high counts: (k, 1), (1, k) for k = 9..26 -> 36 states (181..216)
        for (int k = 9; k <= 26; ++k) {
            st.push_back({(uint8_t)k, 1, -1});
            st.push_back({1, (uint8_t)k, -1});
        }
        // (k, 2), (2, k) for k = 9..18 -> 20 states (217..236)
        for (int k = 9; k <= 18; ++k) {
            st.push_back({(uint8_t)k, 2, -1});
            st.push_back({2, (uint8_t)k, -1});
        }
        // Medium balanced/skewed counts -> 19 states (237..255)
        const int extras[][2] = {
            {9, 3}, {3, 9}, {11, 3}, {3, 11}, {14, 3}, {3, 14}, {18, 3}, {3, 18},
            {10, 5}, {5, 10}, {12, 4}, {4, 12}, {12, 8}, {8, 12}, {12, 12},
            {16, 6}, {6, 16}, {16, 12}, {12, 16},
        };
        for (auto &e : extras) {
            if (st.size() < 256) st.push_back({(uint8_t)e[0], (uint8_t)e[1], -1});
        }
        while (st.size() < 256) st.push_back({20, 20, -1});

        auto find_closest = [&](int t0, int t1, int last_bit) -> uint8_t {
            // Exact match including last_bit first
            for (size_t i = 0; i < st.size(); ++i) {
                if (st[i].n0 == t0 && st[i].n1 == t1 && st[i].last == last_bit) return (uint8_t)i;
            }
            // Exact match ignoring last_bit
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

            // Transition on bit 0
            {
                int a0 = n0 + 1, a1 = n1;
                if (n0 == 0 && n1 >= 4) {
                    // Breaking a pure 1-run: aggressive regime-shift discount!
                    a1 = 1 + (int)std::sqrt((double)n1 * 1.8);
                } else if (a1 > 2) {
                    a1 = (a1 >> 1) + 1;
                } else if (a1 > 0 && a0 > 26) {
                    a0 = (a0 >> 1) + 1;
                }
                if (a0 > 42) a0 = 42;
                next0[s] = find_closest(a0, a1, 0);
            }
            // Transition on bit 1
            {
                int a0 = n0, a1 = n1 + 1;
                if (n1 == 0 && n0 >= 4) {
                    a0 = 1 + (int)std::sqrt((double)n0 * 1.8);
                } else if (a0 > 2) {
                    a0 = (a0 >> 1) + 1;
                } else if (a0 > 0 && a1 > 26) {
                    a1 = (a1 >> 1) + 1;
                }
                if (a1 > 42) a1 = 42;
                next1[s] = find_closest(a0, a1, 1);
            }
        }
#else
        // Legacy baseline StateTable
        struct Pair { uint8_t n0, n1; };
        std::vector<Pair> pairs;
        pairs.push_back({0, 0});
        for (int k = 1; k <= 40; ++k) { pairs.push_back({(uint8_t)k, 0}); pairs.push_back({0, (uint8_t)k}); }
        for (int a = 1; a <= 8; ++a) for (int b = 1; b <= 8; ++b) pairs.push_back({(uint8_t)a, (uint8_t)b});
        for (int k = 9; k <= 28; ++k) { pairs.push_back({(uint8_t)k, 1}); pairs.push_back({1, (uint8_t)k}); }
        for (int k = 9; k <= 22; ++k) { pairs.push_back({(uint8_t)k, 2}); pairs.push_back({2, (uint8_t)k}); }
        for (int k = 9; k <= 18; ++k) { pairs.push_back({(uint8_t)k, 3}); pairs.push_back({3, (uint8_t)k}); }
        const int ex[][2] = {{10,5},{5,10},{12,4},{4,12},{12,6},{6,12},{12,8},{8,12},{12,10},{10,12},{12,12},{16,4},{4,16},{16,8},{8,16},{16,12},{12,16},{16,16},{24,6},{6,24},{24,12},{12,24},{24,24}};
        for (auto &e : ex) if (pairs.size() < 256) pairs.push_back({(uint8_t)e[0], (uint8_t)e[1]});
        while (pairs.size() < 256) pairs.push_back({24, 24});
        auto find_c = [&](int t0, int t1) -> uint8_t {
            for (size_t i = 0; i < pairs.size(); ++i) if (pairs[i].n0 == t0 && pairs[i].n1 == t1) return (uint8_t)i;
            double pt = (t1 + 0.5) / (t0 + t1 + 1.0), tt = t0 + t1, bc = 1e18; int best = 0;
            for (size_t i = 1; i < pairs.size(); ++i) {
                if ((t0 > 0 && pairs[i].n0 == 0) || (t1 > 0 && pairs[i].n1 == 0)) continue;
                double p = (pairs[i].n1 + 0.5) / (pairs[i].n0 + pairs[i].n1 + 1.0), tot = pairs[i].n0 + pairs[i].n1;
                double dp = p - pt, dt = (tot - tt) / (tt + 4.0), c = dp*dp*200.0 + dt*dt;
                if (c < bc) { bc = c; best = (int)i; }
            }
            return (uint8_t)best;
        };
        for (int s = 0; s < 256; ++s) {
            int n0 = pairs[s].n0, n1 = pairs[s].n1;
            init_p12[s] = (uint16_t)std::clamp((int)std::llround((n1 + 0.5) / (n0 + n1 + 1.0) * 4096.0), 1, 4095);
            prio[s] = (uint8_t)std::min(255, n0 + n1);
            int a0 = n0 + 1, a1 = n1; if (a1 > 2) a1 = (a1 >> 1) + 1; else if (a1 > 0 && a0 > 28) a0 = (a0 >> 1) + 1; if (a0 > 40) a0 = 40;
            next0[s] = find_c(a0, a1);
            a0 = n0; a1 = n1 + 1; if (a0 > 2) a0 = (a0 >> 1) + 1; else if (a0 > 0 && a1 > 28) a1 = (a1 >> 1) + 1; if (a1 > 40) a1 = 40;
            next1[s] = find_c(a0, a1);
        }
#endif
    }
};

static const StateTable G_ST;

// ---------------------------------------------------------------------------
// Fast Count-Adaptive DirectMap (StateMap-style updates for o0, o1, match, match_ctx)
// ---------------------------------------------------------------------------
class DirectMap {
public:
    explicit DirectMap(int n = 256, int limit = 256) : limit_(limit), t_(n, 2048u << 20) {}

    void set_init(int idx, uint32_t p12, uint32_t init_n = 0) {
        t_[idx] = (std::clamp<uint32_t>(p12, 1, 4095) << 20) | (init_n & 1023u);
    }

    CMT_INLINE int p12(int cx) noexcept {
        cxt_ = cx;
        last_v_ = t_[cx];
        return (int)(last_v_ >> 20);
    }

    CMT_INLINE void update(int bit) noexcept {
        // Reuse the exact word loaded by p12().  Each DirectMap instance is
        // queried at most once per bit before its update, so the table entry
        // cannot have changed in between; this removes a redundant hot load.
        uint32_t v = last_v_;
        uint32_t n = v & 1023u;
        uint32_t pr = v >> 10;
        n += (n < (uint32_t)limit_);
        int err = ((-bit) & ((1 << 22) - 1)) - (int)pr;
        pr = (uint32_t)((int)pr + (((err >> 4) * (int)G_TAB.dt[n]) >> 10));
        t_[cxt_] = (pr << 10) | n;
    }

    // Fused exact encode-side primitive: return the prediction and perform the
    // same update while the single table word is already in a register.
    CMT_INLINE int p12_update(int cx, int bit) noexcept {
        cxt_ = cx;
        uint32_t v = t_[cx];
        int r = (int)(v >> 20);
        uint32_t n = v & 1023u;
        uint32_t pr = v >> 10;
        n += (n < (uint32_t)limit_);
        int err = ((-bit) & ((1 << 22) - 1)) - (int)pr;
        pr = (uint32_t)((int)pr + (((err >> 4) * (int)G_TAB.dt[n]) >> 10));
        t_[cx] = (pr << 10) | n;
        last_v_ = t_[cx];
        return r;
    }

    CMT_INLINE size_t mem_bytes() const noexcept { return t_.size() * sizeof(uint32_t); }

private:
    int limit_;
    int cxt_ = 0;
    uint32_t last_v_ = 0;
    std::vector<uint32_t> t_;
};

// ---------------------------------------------------------------------------
// Compact L2-Resident 4-way SWAR NibbleBank (for high-fanout low-order models: o2, o3, word0, sp13)
// ---------------------------------------------------------------------------
struct alignas(64) NibbleBucket4 {
    uint8_t tags[4];
    uint8_t states[4][15];
};

template <int N_NIB>
class SmallNibbleBank {
public:
    void init(const uint32_t (&l2)[N_NIB]) {
        for (int m = 0; m < N_NIB; ++m) {
            mask_[m] = (1u << l2[m]) - 1u;
            tab_[m] = ZeroBuf<NibbleBucket4>(1u << l2[m]);
            for (int s = 0; s < 256; ++s) {
                sm_[m][s] = ((uint32_t)G_ST.init_p12[s] << 20);
            }
        }
    }

    size_t mem_bytes() const noexcept {
        size_t s = sizeof(sm_);
        for (int m = 0; m < N_NIB; ++m) s += tab_[m].bytes();
        return s;
    }

    CMT_INLINE void prefetch(const uint64_t *h) const noexcept {
        for (int m = 0; m < N_NIB; ++m) {
            __builtin_prefetch(&tab_[m][h[m] & mask_[m]], 0, 3);
        }
    }

    CMT_INLINE void set_ctx(const uint64_t *h) noexcept {
        for (int m = 0; m < N_NIB; ++m) {
            uint64_t hm = h[m];
            uint32_t idx = (uint32_t)(hm & mask_[m]);
            uint8_t tag = (uint8_t)((hm >> 24) ^ (hm >> 32));
            tag += (tag == 0);
            NibbleBucket4 &b = tab_[m][idx];
            uint32_t t4;
            std::memcpy(&t4, b.tags, 4);
            uint32_t x = t4 ^ ((uint32_t)tag * 0x01010101u);
            uint32_t hit = (x - 0x01010101u) & ~x & 0x80808080u;
            if (__builtin_expect(hit != 0, 1)) {
                cur_[m] = b.states[__builtin_ctz(hit) >> 3] - 1;
            } else {
                int best = 0;
                uint32_t bp = b.tags[0] ? (uint32_t)G_ST.prio[b.states[0][0]] + 1u : 0u;
                for (int k = 1; k < 4; ++k) {
                    uint32_t pk = b.tags[k] ? (uint32_t)G_ST.prio[b.states[k][0]] + 1u : 0u;
                    if (pk < bp) { bp = pk; best = k; }
                }
                b.tags[best] = tag;
                std::memset(b.states[best], 0, 15);
                cur_[m] = b.states[best] - 1;
            }
        }
    }

    CMT_INLINE void predict_all(int nc, int16_t *out) noexcept {
        for (int m = 0; m < N_NIB; ++m) {
            uint8_t s = cur_[m][nc];
            last_s_[m] = s;
            last_v_[m] = sm_[m][s];
            out[m] = G_TAB.stretch12[last_v_[m] >> 20];
        }
    }

    CMT_INLINE void update_all(int bit, int nc) noexcept {
        const uint8_t *nxt = bit ? G_ST.next1 : G_ST.next0;
        const int target = (-bit) & ((1 << 22) - 1);
        for (int m = 0; m < N_NIB; ++m) {
            uint8_t s = last_s_[m];
            uint32_t v = last_v_[m];
            uint32_t n = v & 1023u;
            uint32_t pr = v >> 10;
            n += (n < 200u);
            pr = (uint32_t)((int)pr + ((((target - (int)pr) >> 4) * (int)G_TAB.dt[n]) >> 10));
            sm_[m][s] = (pr << 10) | n;
            cur_[m][nc] = nxt[s];
        }
    }

    // Exact fused encode-side nibble prediction+update.  The recurrence is
    // bit-for-bit the same as predict_all() followed by update_all().
    CMT_INLINE void predict_update_all(int bit, int nc, int16_t *out) noexcept {
        const uint8_t *nxt = bit ? G_ST.next1 : G_ST.next0;
        const int target = (-bit) & ((1 << 22) - 1);
        for (int m = 0; m < N_NIB; ++m) {
            uint8_t s = cur_[m][nc];
            last_s_[m] = s;
            uint32_t v = sm_[m][s];
            out[m] = G_TAB.stretch12[v >> 20];
            uint32_t n = v & 1023u;
            uint32_t pr = v >> 10;
            n += (n < 200u);
            pr = (uint32_t)((int)pr + ((((target - (int)pr) >> 4) * (int)G_TAB.dt[n]) >> 10));
            sm_[m][s] = (pr << 10) | n;
            last_v_[m] = (pr << 10) | n;
            cur_[m][nc] = nxt[s];
        }
    }

    // Rebind internal cur_ pointers safely after copying Predictor for seed warmup
    void reset_transient() noexcept {
        for (int m = 0; m < N_NIB; ++m) { cur_[m] = nullptr; last_s_[m] = 0; }
    }

    CMT_INLINE bool hit_any(int m) const noexcept { return last_s_[m] != 0; }

private:
    uint32_t mask_[N_NIB] = {};
    ZeroBuf<NibbleBucket4> tab_[N_NIB];
    uint8_t *cur_[N_NIB] = {};
    uint8_t last_s_[N_NIB] = {};
    uint32_t last_v_[N_NIB] = {};
    alignas(64) uint32_t sm_[N_NIB][256];
};

// ---------------------------------------------------------------------------
// NEON 16-Wide Branchless PPM-Mix Top3ByteBank!
// - 16 orthogonal high-order/word/sparse/record/structural models in ONE SIMD bank
// - 32-byte 4-way SWAR buckets (4x context density vs NibbleHashModel!)
// - ONLY 1 hash lookup per byte (ZERO bit-4 lookups!), ZERO per-bit memory writes!
// - Computes exact 256*ln((w1+e)/(w0+e)) directly into TWO int16x8_t NEON registers!
// ---------------------------------------------------------------------------
#if CMT_NEON
static CMT_INLINE float32x4_t neon_ln256_4(uint32x4_t x) noexcept {
    float32x4_t fx = vcvtq_f32_u32(x);
    int32x4_t bits = vreinterpretq_s32_f32(fx);
    float32x4_t fe = vcvtq_f32_s32(vsubq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(127)));
    float32x4_t fm = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(bits, vdupq_n_s32(0x007FFFFF)), vdupq_n_s32(0x3F800000)));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.4699568f), fm, vdupq_n_f32(0.3905481f));
    p = vfmaq_f32(vdupq_n_f32(2.8212026f), fm, p);
    p = vfmaq_f32(vdupq_n_f32(-1.7417939f), fm, p);
    return vmulq_n_f32(vaddq_f32(fe, p), 177.445678f);
}

static CMT_INLINE int16x8_t neon_logit8(uint16x8_t a1, uint16x8_t a0) noexcept {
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

    CMT_INLINE void prefetch(const uint64_t *h) const noexcept {
        for (int m = 0; m < N; ++m) {
            __builtin_prefetch(&tab_[m][h[m] & mask_[m]], 0, 3);
        }
    }

    CMT_INLINE void set_byte(const uint64_t *h) noexcept {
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
#if CMT_NEON
        vtb0_ = vld1q_u8(b0); vtb1_ = vld1q_u8(b1); vtb2_ = vld1q_u8(b2);
        vac0_ = vld1q_u8(c0); vac1_ = vld1q_u8(c1); vac2_ = vld1q_u8(c2);
        ve_lo_ = vld1q_u16(ev); ve_hi_ = vld1q_u16(ev + 8);
#else
        std::memcpy(sb0_, b0, 16); std::memcpy(sb1_, b1, 16); std::memcpy(sb2_, b2, 16);
        std::memcpy(sc0_, c0, 16); std::memcpy(sc1_, c1, 16); std::memcpy(sc2_, c2, 16);
        std::memcpy(sev_, ev, 32);
#endif
    }

    CMT_INLINE void decay_esc() noexcept {
#if CMT_NEON
        uint16x8_t v1 = vdupq_n_u16(1);
        ve_lo_ = vmaxq_u16(vshrq_n_u16(ve_lo_, 1), v1);
        ve_hi_ = vmaxq_u16(vshrq_n_u16(ve_hi_, 1), v1);
#else
        for (int m = 0; m < N; ++m) sev_[m] = std::max<uint16_t>(1, sev_[m] >> 1);
#endif
    }

#if CMT_NEON
    CMT_INLINE void predict_vec(int16x8_t &out_lo, int16x8_t &out_hi) const noexcept {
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
    CMT_INLINE void predict_scalar(int16_t *out) const noexcept {
        for (int m = 0; m < N; ++m) {
            uint32_t m0 = (sb0_[m] >> 7), m1 = (sb1_[m] >> 7), m2 = (sb2_[m] >> 7);
            uint32_t w1 = (m0 ? sc0_[m] : 0) + (m1 ? sc1_[m] : 0) + (m2 ? sc2_[m] : 0) + sev_[m];
            uint32_t w0 = (m0 ? 0 : sc0_[m]) + (m1 ? 0 : sc1_[m]) + (m2 ? 0 : sc2_[m]) + sev_[m];
            int d = (int)G_TAB.log256[std::min<uint32_t>(w1, 1023)] - (int)G_TAB.log256[std::min<uint32_t>(w0, 1023)];
            out[m] = (int16_t)std::clamp(d, -2048, 2047);
        }
    }
#endif

    CMT_INLINE void update_bit(int bit) noexcept {
#if CMT_NEON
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

    CMT_INLINE void finish_byte(uint8_t nb) noexcept {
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

    CMT_INLINE uint32_t hit_mask() const noexcept { return hit_mask_; }

private:
    uint32_t mask_[N] = {};
    ZeroBuf<Top3Bucket4> tab_[N];
    Top3Bucket4 *cur_b_[N] = {};
    uint8_t cur_w_[N] = {};
    uint32_t hit_mask_ = 0;
#if CMT_NEON
    uint8x16_t vtb0_, vtb1_, vtb2_, vac0_, vac1_, vac2_;
    uint16x8_t ve_lo_, ve_hi_;
#else
    uint8_t sb0_[16]={}, sb1_[16]={}, sb2_[16]={};
    uint8_t sc0_[16]={}, sc1_[16]={}, sc2_[16]={};
    uint16_t sev_[16]={};
#endif
};

// ---------------------------------------------------------------------------
// Upgraded Multi-Match Model:
// - 4-way associative ht8 + 2-way ht5 + 1-way ht3 fallback
// - Picks LONGEST match among candidates + upgrades short active matches!
// - 1-byte near-match recovery (survives single-byte edits inside long matches!)
// - Distance-aware confidence (4 log-distance buckets) + proper analytical StateMap init!
// - Exposes start_expected_byte() for the Match-Context Direct Model even after mid-byte mismatch!
// ---------------------------------------------------------------------------
class MatchModel {
public:
    MatchModel(const uint8_t *buf, uint32_t log2_ht8 = 18, uint32_t log2_ht5 = 16, uint32_t log2_ht3 = 15)
        : buf_(buf),
          mask8_((1u << log2_ht8) - 1u),
          mask5_((1u << log2_ht5) - 1u),
          mask3_((1u << log2_ht3) - 1u),
          ht8_(1u << log2_ht8),
          ht5_(1u << log2_ht5),
          ht3_(1u << log2_ht3),
          sm_(32 * 4 * 2 * 8, 256)
    {
        // Properly initialize length & distance-aware match StateMap priors!
        for (int lb = 0; lb < 32; ++lb) {
            int eff_len = (lb < 16) ? lb : (16 + (lb - 16) * 4);
            for (int db = 0; db < 4; ++db) {
                double dist_pen = 1.0 + db * 0.35;
                double err_p = dist_pen / (eff_len * 2.2 + 3.0);
                err_p = std::clamp(err_p, 0.002, 0.45);
                uint32_t p1 = (uint32_t)std::llround((1.0 - err_p) * 4096.0);
                uint32_t p0 = 4096u - p1;
                for (int bidx = 0; bidx < 8; ++bidx) {
                    int base = ((lb << 2) | db) * 16;
                    sm_.set_init(base + bidx, p0, 2);
                    sm_.set_init(base + 8 + bidx, p1, 2);
                }
            }
        }
        for (int l = 0; l < 64; ++l) {
            conf_lut_[l] = (uint16_t)(1024 / (l + 2));
        }
    }

    void rebind_buf(const uint8_t *buf) noexcept {
        buf_ = buf;
        match_len_ = 0;
        match_pos_ = 0;
        rec_len_ = 0;
        rec_pos_ = 0;
        active_in_byte_ = false;
        had_match_at_start_ = false;
        start_expected_byte_ = 0;
    }

    CMT_INLINE void on_byte(uint32_t pos) noexcept {
        if (pos < 8) {
            match_len_ = 0;
            active_in_byte_ = false;
            had_match_at_start_ = false;
            start_expected_byte_ = 0;
            return;
        }
        uint64_t w8;
        std::memcpy(&w8, buf_ + pos - 8, 8);
        uint64_t w5 = w8 >> 24; // last 5 bytes
        uint32_t w4 = (uint32_t)(w8 >> 32);
        uint32_t w3 = (uint32_t)(w8 >> 40); // last 3 bytes
        uint32_t h8 = (uint32_t)hash64(w8) & mask8_;
        uint32_t h5 = (uint32_t)hash64(w5) & mask5_;
        uint32_t h3 = hash32(w3) & mask3_;

        // 1. Extend active match if it agrees with buf_[pos - 1]
        if (match_len_ > 0) {
            if (match_pos_ + 1 < pos && buf_[match_pos_] == buf_[pos - 1]) {
                ++match_pos_;
                if (match_len_ < 4096) ++match_len_;
                rec_len_ = 0;
            } else {
                // Save 1-byte recovery candidate if we had a solid match!
                if (match_len_ >= 8 && match_pos_ + 2 < pos) {
                    rec_pos_ = match_pos_ + 1;
                    rec_len_ = match_len_;
                    rec_age_ = 1;
                }
                match_len_ = 0;
            }
        } else if (rec_len_ > 0) {
            // Check 1-byte edit recovery! (strictly rec_pos_ + 1 < pos so match_pos_ < pos always!)
            if (rec_pos_ + 1 < pos && buf_[rec_pos_] == buf_[pos - 1]) {
                match_pos_ = rec_pos_ + 1;
                match_len_ = std::min(rec_len_, 24);
                rec_len_ = 0;
            } else if (++rec_age_ > 2 || rec_pos_ + 2 >= pos) {
                rec_len_ = 0;
            } else {
                ++rec_pos_;
            }
        }

#if CMT_USE_UPGRADED_MATCH
        // 2. Search for a new match (or upgrade a short match < 8!)
        if (match_len_ < 8) {
            int best_len = match_len_;
            uint32_t best_pos = match_pos_;

            auto check_cand = [&](uint32_t cand, int min_req) {
                if (cand < 8 || cand >= pos) return;
                if (min_req >= 8) {
                    uint64_t cw8;
                    std::memcpy(&cw8, buf_ + cand - 8, 8);
                    if (cw8 != w8) return;
                    int len = 8;
                    while (len < 64 && cand > (uint32_t)len &&
                           buf_[cand - 1 - len] == buf_[pos - 1 - len]) {
                        ++len;
                    }
                    if (len > best_len) { best_len = len; best_pos = cand; }
                } else if (min_req >= 5) {
                    if (best_len >= 7) return;
                    uint64_t cw8;
                    std::memcpy(&cw8, buf_ + cand - 8, 8);
                    if ((cw8 >> 24) != w5) return;
                    int len = 5;
                    while (len < 16 && cand > (uint32_t)len &&
                           buf_[cand - 1 - len] == buf_[pos - 1 - len]) {
                        ++len;
                    }
                    if (len > best_len) { best_len = len; best_pos = cand; }
                } else {
                    if (best_len >= 4) return;
                    uint32_t cw4;
                    std::memcpy(&cw4, buf_ + cand - 4, 4);
                    if ((cw4 >> 8) != w3) return;
                    int len = (cw4 == w4) ? 4 : 3;
                    if (len > best_len) { best_len = len; best_pos = cand; }
                }
            };

            const QuadPos &q8 = ht8_[h8];
            check_cand(q8.p[0], 8);
            check_cand(q8.p[1], 8);
            check_cand(q8.p[2], 8);
            check_cand(q8.p[3], 8);
            if (best_len < 8) {
                const PairPos &q5 = ht5_[h5];
                check_cand(q5.p0, 5);
                check_cand(q5.p1, 5);
                if (best_len < 5) {
                    check_cand(ht3_[h3], 3);
                }
            }
            if (best_len > match_len_) {
                match_len_ = best_len;
                match_pos_ = best_pos;
            }
        }

        // 3. Insert current pos into 4-way ht8, 2-way ht5, 1-way ht3
        QuadPos &q8 = ht8_[h8];
        q8.p[3] = q8.p[2]; q8.p[2] = q8.p[1]; q8.p[1] = q8.p[0]; q8.p[0] = pos;
        ht5_[h5].p1 = ht5_[h5].p0; ht5_[h5].p0 = pos;
        ht3_[h3] = pos;
#else
        if (match_len_ == 0) {
            auto try_p = [&](uint32_t cand, int ml) -> bool {
                if (cand < 8 || cand >= pos) return false;
                uint32_t cw4; std::memcpy(&cw4, buf_ + cand - 4, 4);
                if (cw4 != w4) return false;
                int len = 4;
                if (ml >= 8) {
                    uint64_t cw8; std::memcpy(&cw8, buf_ + cand - 8, 8);
                    if (cw8 != w8) return false;
                    len = 8;
                    while (len < 64 && cand > (uint32_t)len && buf_[cand - 1 - len] == buf_[pos - 1 - len]) ++len;
                }
                match_pos_ = cand; match_len_ = len; return true;
            };
            if (!try_p(ht8_[h8].p[0], 8)) if (!try_p(ht8_[h8].p[1], 8)) try_p(ht3_[h3], 4);
        }
        ht8_[h8].p[1] = ht8_[h8].p[0]; ht8_[h8].p[0] = pos;
        ht3_[h3] = pos;
#endif

        if (match_len_ > 0) {
            expected_byte_ = buf_[match_pos_];
            start_expected_byte_ = expected_byte_;
            active_in_byte_ = true;
            had_match_at_start_ = true;
            uint32_t dist = pos - match_pos_;
            dist_bin_ = (dist < 256) ? 0 : (dist < 4096 ? 1 : (dist < 65536 ? 2 : 3));
        } else {
            expected_byte_ = 0;
            start_expected_byte_ = 0;
            active_in_byte_ = false;
            had_match_at_start_ = false;
            dist_bin_ = 3;
        }
    }

    CMT_INLINE int predict(int bit_idx) noexcept {
        if (!active_in_byte_ || match_len_ == 0) {
            used_sm_ = false;
            return 2048;
        }
        used_sm_ = true;
        int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
        int lb = (match_len_ < 16) ? match_len_ : std::min(31, 16 + ((match_len_ - 16) >> 2));
        int cx = (((lb << 2) | dist_bin_) << 4) | (exp_bit << 3) | bit_idx;
        int sm_p = sm_.p12(cx);
        int delta = conf_lut_[std::min(match_len_, 63)];
        int conf_p = exp_bit ? (4095 - delta) : (1 + delta);
        return (sm_p * 3 + conf_p) >> 2;
    }

    CMT_INLINE void update(int bit, int bit_idx) noexcept {
        if (used_sm_) {
            sm_.update(bit);
            int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
            if (bit != exp_bit) {
                // Save 1-byte recovery candidate on mid-byte mismatch too!
                if (match_len_ >= 8) {
                    rec_pos_ = match_pos_ + 1;
                    rec_len_ = match_len_;
                    rec_age_ = 0;
                }
                active_in_byte_ = false;
                match_len_ = 0;
            }
        }
    }

    CMT_INLINE int length() const noexcept { return active_in_byte_ ? match_len_ : 0; }
    CMT_INLINE bool had_match_at_start() const noexcept { return had_match_at_start_; }
    CMT_INLINE uint8_t start_expected_byte() const noexcept { return start_expected_byte_; }
    CMT_INLINE size_t mem_bytes() const noexcept {
        return ht8_.bytes() + ht5_.bytes() + ht3_.bytes() + sm_.mem_bytes();
    }

private:
    struct QuadPos { uint32_t p[4]; };
    struct PairPos { uint32_t p0, p1; };
    const uint8_t *buf_;
    uint32_t mask8_, mask5_, mask3_;
    ZeroBuf<QuadPos> ht8_;
    ZeroBuf<PairPos> ht5_;
    ZeroBuf<uint32_t> ht3_;
    DirectMap sm_;
    uint16_t conf_lut_[64];
    uint32_t match_pos_ = 0;
    int match_len_ = 0;
    uint32_t rec_pos_ = 0;
    int rec_len_ = 0;
    int rec_age_ = 0;
    int dist_bin_ = 3;
    uint8_t expected_byte_ = 0;
    uint8_t start_expected_byte_ = 0;
    bool active_in_byte_ = false;
    bool had_match_at_start_ = false;
    bool used_sm_ = false;
};

// ---------------------------------------------------------------------------
// Ultra-Fast Register-Passing NEON Mixer (24 inputs = 3 int16x8_t vectors!)
// With per-context adaptive learning rate!
// ---------------------------------------------------------------------------
static constexpr int NUM_MODELS = 24;

class Mixer24 {
public:
    explicit Mixer24(int num_contexts, int init_w = 85)
        : num_cxt_(num_contexts), weights_(num_contexts * NUM_MODELS, (int16_t)init_w), cnt_(num_contexts, 0) {}

#if CMT_NEON
    CMT_INLINE int predict(int cx, int16x8_t x0, int16x8_t x1, int16x8_t x2) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * NUM_MODELS];
        int16x8_t w0 = vld1q_s16(w);
        int16x8_t w1 = vld1q_s16(w + 8);
        int16x8_t w2 = vld1q_s16(w + 16);
        int32x4_t acc = vmull_s16(vget_low_s16(x0), vget_low_s16(w0));
        acc = vmlal_s16(acc, vget_high_s16(x0), vget_high_s16(w0));
        acc = vmlal_s16(acc, vget_low_s16(x1), vget_low_s16(w1));
        acc = vmlal_s16(acc, vget_high_s16(x1), vget_high_s16(w1));
        acc = vmlal_s16(acc, vget_low_s16(x2), vget_low_s16(w2));
        acc = vmlal_s16(acc, vget_high_s16(x2), vget_high_s16(w2));
        int d = vaddvq_s32(acc) >> 11;
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    CMT_INLINE void update(int bit, int16x8_t x0, int16x8_t x1, int16x8_t x2) noexcept {
        uint8_t &c = cnt_[cxt_];
        int32_t lr = G_TAB.mixer_lr[c];
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)last_p16_) * lr) >> 16;
        if (err32 == 0) return;
        int16x8_t verr = vdupq_n_s16((int16_t)std::clamp(err32, -32767, 32767));
        int16_t *w = &weights_[cxt_ * NUM_MODELS];
        vst1q_s16(w,      vqaddq_s16(vld1q_s16(w),      vqrdmulhq_s16(x0, verr)));
        vst1q_s16(w + 8,  vqaddq_s16(vld1q_s16(w + 8),  vqrdmulhq_s16(x1, verr)));
        vst1q_s16(w + 16, vqaddq_s16(vld1q_s16(w + 16), vqrdmulhq_s16(x2, verr)));
    }
    // Fused exact encode-side predict+update.  This performs precisely the
    // same arithmetic as predict() followed by update(), but uses the three
    // already-loaded weight vectors instead of loading them a second time.
    CMT_INLINE int predict_update(int cx, int16x8_t x0, int16x8_t x1, int16x8_t x2, int bit) noexcept {
        int16_t *wp = &weights_[cx * NUM_MODELS];
        int16x8_t w0 = vld1q_s16(wp);
        int16x8_t w1 = vld1q_s16(wp + 8);
        int16x8_t w2 = vld1q_s16(wp + 16);
        int32x4_t acc = vmull_s16(vget_low_s16(x0), vget_low_s16(w0));
        acc = vmlal_s16(acc, vget_high_s16(x0), vget_high_s16(w0));
        acc = vmlal_s16(acc, vget_low_s16(x1), vget_low_s16(w1));
        acc = vmlal_s16(acc, vget_high_s16(x1), vget_high_s16(w1));
        acc = vmlal_s16(acc, vget_low_s16(x2), vget_low_s16(w2));
        acc = vmlal_s16(acc, vget_high_s16(x2), vget_high_s16(w2));
        int d = vaddvq_s32(acc) >> 11;
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        uint16_t p16 = G_TAB.squash(d);

        uint8_t &c = cnt_[cx];
        int32_t lr = G_TAB.mixer_lr[c];
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)p16) * lr) >> 16;
        if (err32 != 0) {
            int16x8_t verr = vdupq_n_s16((int16_t)std::clamp(err32, -32767, 32767));
            vst1q_s16(wp,      vqaddq_s16(w0, vqrdmulhq_s16(x0, verr)));
            vst1q_s16(wp + 8,  vqaddq_s16(w1, vqrdmulhq_s16(x1, verr)));
            vst1q_s16(wp + 16, vqaddq_s16(w2, vqrdmulhq_s16(x2, verr)));
        }
        return d;
    }

#else
    CMT_INLINE int predict(int cx, const int16_t *in) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * NUM_MODELS];
        int32_t sum = 0;
        for (int i = 0; i < NUM_MODELS; ++i) sum += (int32_t)in[i] * (int32_t)w[i];
        int d = std::clamp(sum >> 11, -2048, 2047);
        last_p16_ = G_TAB.squash(d);
        return d;
    }
    CMT_INLINE void update(int bit, const int16_t *in) noexcept {
        uint8_t &c = cnt_[cxt_];
        int32_t lr = G_TAB.mixer_lr[c];
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)last_p16_) * lr) >> 16;
        if (err32 == 0) return;
        int16_t err16 = (int16_t)std::clamp(err32, -32767, 32767);
        int16_t *w = &weights_[cxt_ * NUM_MODELS];
        for (int i = 0; i < NUM_MODELS; ++i) {
            int32_t delta = ((int32_t)in[i] * err16 + 16384) >> 15;
            w[i] = (int16_t)std::clamp<int32_t>((int32_t)w[i] + delta, -32768, 32767);
        }
    }
#endif

    CMT_INLINE size_t mem_bytes() const noexcept {
        return weights_.size() * sizeof(int16_t) + cnt_.size();
    }

private:
    int num_cxt_;
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
    std::vector<int16_t> weights_;
    std::vector<uint8_t> cnt_;
};

// ---------------------------------------------------------------------------
// 2nd-Stage Learned Meta-Mixer (8 inputs = 1 single NEON vector!)
// Blends 6 orthogonal 1st-stage mixers + raw Match logit + bias!
// ---------------------------------------------------------------------------
class MetaMixer8 {
public:
    explicit MetaMixer8(int num_contexts)
        : num_cxt_(num_contexts), weights_(num_contexts * 8, 0), cnt_(num_contexts, 0) {
        // Balanced positive init across the 6 1st-stage mixers (sum ~ 2048 in Q11!)
        for (int c = 0; c < num_contexts; ++c) {
            int16_t *w = &weights_[c * 8];
            w[0] = 360; w[1] = 360; w[2] = 340; w[3] = 320; w[4] = 340; w[5] = 328;
            w[6] = 0;   // raw match residual
            w[7] = 0;   // bias
        }
    }

#if CMT_NEON
    CMT_INLINE int predict(int cx, int16x8_t xv) noexcept {
        cxt_ = cx;
        last_x_ = xv;
        int16x8_t wv = vld1q_s16(&weights_[cx * 8]);
        int32x4_t acc = vmull_s16(vget_low_s16(xv), vget_low_s16(wv));
        acc = vmlal_s16(acc, vget_high_s16(xv), vget_high_s16(wv));
        int d = std::clamp(vaddvq_s32(acc) >> 11, -2048, 2047);
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    CMT_INLINE void update(int bit) noexcept {
        uint8_t &c = cnt_[cxt_];
        int32_t lr = G_TAB.meta_lr[c];
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)last_p16_) * lr) >> 16;
        if (err32 == 0) return;
        int16x8_t verr = vdupq_n_s16((int16_t)std::clamp(err32, -32767, 32767));
        int16_t *w = &weights_[cxt_ * 8];
        vst1q_s16(w, vqaddq_s16(vld1q_s16(w), vqrdmulhq_s16(last_x_, verr)));
    }
    // Fused exact encode-side meta-mixer predict+update.
    CMT_INLINE int predict_update(int cx, int16x8_t xv, int bit, uint16_t *p16_out = nullptr) noexcept {
        int16_t *wp = &weights_[cx * 8];
        int16x8_t wv = vld1q_s16(wp);
        int32x4_t acc = vmull_s16(vget_low_s16(xv), vget_low_s16(wv));
        acc = vmlal_s16(acc, vget_high_s16(xv), vget_high_s16(wv));
        int d = std::clamp(vaddvq_s32(acc) >> 11, -2048, 2047);
        uint16_t p16 = G_TAB.squash(d);
        if (p16_out) *p16_out = p16;

        uint8_t &c = cnt_[cx];
        int32_t lr = G_TAB.meta_lr[c];
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)p16) * lr) >> 16;
        if (err32 != 0) {
            int16x8_t verr = vdupq_n_s16((int16_t)std::clamp(err32, -32767, 32767));
            vst1q_s16(wp, vqaddq_s16(wv, vqrdmulhq_s16(xv, verr)));
        }
        return d;
    }

#else
    CMT_INLINE int predict(int cx, const int16_t *in) noexcept {
        cxt_ = cx;
        std::memcpy(last_x_, in, 16);
        const int16_t *w = &weights_[cx * 8];
        int32_t sum = 0;
        for (int i = 0; i < 8; ++i) sum += (int32_t)in[i] * (int32_t)w[i];
        int d = std::clamp(sum >> 11, -2048, 2047);
        last_p16_ = G_TAB.squash(d);
        return d;
    }
    CMT_INLINE void update(int bit) noexcept {
        uint8_t &c = cnt_[cxt_];
        int32_t lr = G_TAB.meta_lr[c];
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)last_p16_) * lr) >> 16;
        if (err32 == 0) return;
        int16_t err16 = (int16_t)std::clamp(err32, -32767, 32767);
        int16_t *w = &weights_[cxt_ * 8];
        for (int i = 0; i < 8; ++i) {
            int32_t delta = ((int32_t)last_x_[i] * err16 + 16384) >> 15;
            w[i] = (int16_t)std::clamp<int32_t>((int32_t)w[i] + delta, -32768, 32767);
        }
    }
#endif

    CMT_INLINE uint16_t last_p16() const noexcept { return last_p16_; }
    CMT_INLINE size_t mem_bytes() const noexcept { return weights_.size() * 2 + cnt_.size(); }

private:
    int num_cxt_;
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
#if CMT_NEON
    int16x8_t last_x_;
#else
    int16_t last_x_[8] = {};
#endif
    std::vector<int16_t> weights_;
    std::vector<uint8_t> cnt_;
};

// ---------------------------------------------------------------------------
// Adaptive Probability Map (APM / SSE) with tuned rate & L2-friendly footprint
// ---------------------------------------------------------------------------
class APM {
public:
    explicit APM(int num_contexts, int rate = 7)
        : num_cxt_(num_contexts), rate_(rate), t_(num_contexts * 33) {
        for (int c = 0; c < num_contexts; ++c) {
            for (int j = 0; j < 33; ++j) {
                int d = (j - 16) * 128;
                t_[c * 33 + j] = (uint32_t)G_TAB.squash(d) << 16;
            }
        }
    }

    CMT_INLINE uint16_t p(int d, int cx) noexcept {
        int x = std::clamp(d + 2048, 0, 4095);
        int bin = x >> 7;
        int wt = x & 127;
        idx_ = cx * 33 + bin;
        last_a_ = t_[idx_];
        last_b_ = t_[idx_ + 1];
        uint32_t p0 = last_a_ >> 16;
        uint32_t p1 = last_b_ >> 16;
        uint32_t pr = (p0 * (128 - wt) + p1 * wt) >> 7;
        return (uint16_t)std::clamp<uint32_t>(pr, 1, 65535);
    }

    CMT_INLINE void update(int bit) noexcept {
        uint32_t target = bit ? 0xFFFFFFFFu : 0u;
        // The endpoint pair cannot change between p() and update() for any
        // APM instance in this predictor; reuse the exact loaded pair.
        uint32_t a = last_a_;
        uint32_t b = last_b_;
        a += (uint32_t)(((int64_t)target - (int64_t)a) >> rate_);
        b += (uint32_t)(((int64_t)target - (int64_t)b) >> rate_);
        t_[idx_] = a;
        t_[idx_ + 1] = b;
    }

    // Exact fused encode-side interpolate+update using one load and one store
    // of the endpoint pair.
    CMT_INLINE uint16_t p_update(int d, int cx, int bit) noexcept {
        int x = std::clamp(d + 2048, 0, 4095);
        int bin = x >> 7;
        int wt = x & 127;
        int idx = cx * 33 + bin;
        uint32_t a = t_[idx];
        uint32_t b = t_[idx + 1];
        uint32_t p0 = a >> 16;
        uint32_t p1 = b >> 16;
        // Algebraically identical interpolation with one multiply:
        // p0*(128-wt)+p1*wt == (p0<<7)+wt*(p1-p0).  The interpolated value is
        // provably non-negative and below 2^23, so the arithmetic shift is exact.
        uint32_t pr = (uint32_t)(((int32_t)p0 << 7) + wt * ((int32_t)p1 - (int32_t)p0)) >> 7;
        uint32_t target = bit ? 0xFFFFFFFFu : 0u;
#if CMT_NEON
        // Update the two adjacent endpoints as one 2x64-bit NEON operation.
        // The lane values are zero-extended before subtraction and narrowed
        // only after exactly the same arithmetic shift/add recurrence as the
        // scalar code, so the low 32 bits are bit-identical.
        uint32x2_t abv = vld1_u32(&t_[idx]);
        uint64x2_t wide = vmovl_u32(abv);
        int64x2_t diff = vsubq_s64(vreinterpretq_s64_u64(vdupq_n_u64(target)), vreinterpretq_s64_u64(wide));
        int64x2_t delta = vshrq_n_s64(diff, 7); // all CMTurbo APM instances use rate 7
        uint64x2_t upd = vaddq_u64(wide, vreinterpretq_u64_s64(delta));
        vst1_u32(&t_[idx], vmovn_u64(upd));
#else
        a += (uint32_t)(((int64_t)target - (int64_t)a) >> rate_);
        b += (uint32_t)(((int64_t)target - (int64_t)b) >> rate_);
        t_[idx] = a;
        t_[idx + 1] = b;
#endif
        return (uint16_t)std::clamp<uint32_t>(pr, 1, 65535);
    }

    CMT_INLINE size_t mem_bytes() const noexcept { return t_.size() * sizeof(uint32_t); }

private:
    int num_cxt_;
    int rate_;
    int idx_ = 0;
    uint32_t last_a_ = 0, last_b_ = 0;
    std::vector<uint32_t> t_;
};

// ---------------------------------------------------------------------------
// 32-bit Bit-Exact Range Coder (16-bit probability)
// ---------------------------------------------------------------------------
class RangeEncoder {
public:
    explicit RangeEncoder(std::vector<uint8_t> &out) : out_(out) {}

    CMT_INLINE void encode(int bit, uint16_t p16) noexcept {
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
        for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | read_byte();
    }

    CMT_INLINE int decode(uint16_t p16) noexcept {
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
    CMT_INLINE uint8_t read_byte() noexcept { return (pos_ < len_) ? data_[pos_++] : 0; }
    const uint8_t *data_;
    size_t len_;
    size_t pos_ = 0;
    uint32_t x1_ = 0;
    uint32_t x2_ = 0xFFFFFFFFu;
    uint32_t x_ = 0;
};

// ---------------------------------------------------------------------------
// Complete CMTurbo v2 Predictor:
//   - 24 orthogonal models:
//       x0 [0..7]:  o0, o1, o2(nib), o3(nib), word0(nib), sp13(nib), Match(upgraded), MatchCtx/IndirectO2
//       x1 [8..15]: Top3-NEON: o4, o5, o6, o8, o12, o16, cword0, word01
//       x2 [16..23]:Top3-NEON: cword01, word02, sp23, sp14, rec0, rec1(2-line), delim+indent, rle/mctx3
//   - 6 orthogonal 1st-stage NEON Mixers with adaptive LR + 2nd-stage Learned Meta-Mixer
//   - 3-stage APM/SSE
//   - Full support for seed-warmed parallel block cloning!
// ---------------------------------------------------------------------------
class Predictor {
public:
    explicit Predictor(const uint8_t *buf, int level = 1)
        : buf_(buf),
          o0_(256, 256),
          o1_(256 * 256, 256),
          match_(buf, 17 + level, 15 + level, 14 + level),
          match_ctx_(256 * 256, 128),
          last_o2_(65536),
          mix0_(256 * 8),       // (c1, bit_idx)
          mix1_(8 * 256),       // (match_bucket, c0)
          mix2_(16 * 16 * 8),   // (c1_class, c2_class, bit_idx)
          mix3_(64 * 16),       // (col_bucket, c1_class)
          mix4_(16 * 16 * 8),   // (order_hit_mask_4b, c1_class, bit_idx)
          mix5_(8 * 16 * 8),    // (wlen_bin, c1_class, bit_idx)
          meta_(8 * 4 * 8),     // (match_bucket, c1_class&3, bit_idx)
          apm0_(256 * 16, 7),   // (c1, nib_ctx)
          apm1_(256 * 8, 7),    // (c0, match_bucket)
          apm2_(16 * 16 * 8, 7) // (c1_class, c2_class, bit_idx)
    {
        // Compact L2-resident SmallNibbleBank<4>: ~8 MB at level=1 (~4 MB at level=0)
        const uint32_t nl2[4] = {
            (uint32_t)(13 + level), // o2    : 1 MB @ lvl=1 (65K 4-way slots)
            (uint32_t)(14 + level), // o3    : 2 MB @ lvl=1 (131K 4-way slots)
            (uint32_t)(13 + level), // word0 : 1 MB @ lvl=1
            (uint32_t)(13 + level), // sp13  : 1 MB @ lvl=1
        };
        nib_.init(nl2);

        // 16-model NEON Top3Bank16 (32B 4-way buckets): ~16 MB total at level=1!
        const uint32_t tl2[16] = {
            (uint32_t)(15 + level), // t0:  o4         2 MB (262K 4-way slots)
            (uint32_t)(15 + level), // t1:  o5         2 MB
            (uint32_t)(15 + level), // t2:  o6         2 MB
            (uint32_t)(15 + level), // t3:  o8         2 MB
            (uint32_t)(14 + level), // t4:  o12        1 MB
            (uint32_t)(14 + level), // t5:  o16        1 MB
            (uint32_t)(14 + level), // t6:  cword0     1 MB
            (uint32_t)(14 + level), // t7:  word01     1 MB
            (uint32_t)(14 + level), // t8:  cword01    1 MB
            (uint32_t)(13 + level), // t9:  word02     0.5 MB
            (uint32_t)(13 + level), // t10: sp23       0.5 MB
            (uint32_t)(13 + level), // t11: sp14       0.5 MB
            (uint32_t)(14 + level), // t12: rec0       1 MB
            (uint32_t)(13 + level), // t13: rec1       0.5 MB
            (uint32_t)(13 + level), // t14: delim+ind  0.5 MB
            (uint32_t)(13 + level), // t15: rle/mctx3  0.5 MB
        };
        top_.init(tl2);

        reset_stream_boundary(buf);
    }

    // Resets ONLY local stream-boundary cursors while preserving ALL learned hash tables,
    // StateMaps, MatchModel hash tables, Mixer weights, and APM tables!
    // Used when starting a parallel block from a cloned seed-warmed Predictor!
    void reset_stream_boundary(const uint8_t *new_buf) noexcept {
        buf_ = new_buf;
        match_.rebind_buf(new_buf);
        nib_.reset_transient();
        top_.reset_transient();
        c1_ = c2_ = c3_ = c4_ = c5_ = c6_ = 0;
        c1_class_ = c2_class_ = 0;
        c0_ = 1;
        w0_ = 0xcbf29ce484222325ULL; w1_ = 0; w2_ = 0;
        cw0_ = 0xcbf29ce484222325ULL; cw1_ = 0;
        wlen_ = 0; sep_ = 0;
        for (int i = 0; i < 3; ++i) { lines_[i].fill(0); line_len_[i] = 0; }
        cur_l_ = 0; col_ = 0;
        cur_indent_ = 0; prev_indent_ = 0; in_indent_ = true;
        bdepth_p_ = bdepth_b_ = bdepth_c_ = 0;
        last_bracket_ = 0; quote_mask_ = 0;
        run_len_ = 0; prev_diff_ = 0;
    }

    size_t mem_bytes() const noexcept {
        return o0_.mem_bytes() + o1_.mem_bytes() + nib_.mem_bytes() + top_.mem_bytes() +
               match_.mem_bytes() + match_ctx_.mem_bytes() + last_o2_.bytes() +
               mix0_.mem_bytes() + mix1_.mem_bytes() + mix2_.mem_bytes() +
               mix3_.mem_bytes() + mix4_.mem_bytes() + mix5_.mem_bytes() +
               meta_.mem_bytes() + apm0_.mem_bytes() + apm1_.mem_bytes() + apm2_.mem_bytes();
    }

    // Prepare hashes and issue L1 prefetches for byte `pos` (using new_c1 = byte at pos-1).
    // Safe to call at bit 7 of byte `pos-1` BEFORE out[pos-1] is stored!
    CMT_INLINE void prepare_and_prefetch_byte(uint32_t pos, uint32_t local_idx, uint8_t new_c1) noexcept {
        if (local_idx >= 1) {
            // Update indirect o2 byte-history table before shifting c2, c1!
            last_o2_[((uint32_t)c2_ << 8) | c1_] = new_c1;

            // Update run-length tracker
            if (new_c1 == c1_) {
                if (run_len_ < 255) ++run_len_;
            } else {
                prev_diff_ = c1_;
                run_len_ = 1;
            }
        }

        c6_ = c5_; c5_ = c4_; c4_ = c3_; c3_ = c2_; c2_ = c1_; c1_ = new_c1;
        c2_class_ = c1_class_;
        c1_class_ = byte_class(c1_);

        if (local_idx >= 1) {
            uint8_t ch = c1_;
            bool is_w = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '_' || ch >= 128;
            if (is_w) {
                uint8_t lc = (ch >= 'A' && ch <= 'Z') ? (ch + 32) : ch;
                w0_ = w0_ * 0x100000001b3ULL ^ lc;
                cw0_ = cw0_ * 0x100000001b3ULL ^ ch;
                if (wlen_ < 31) ++wlen_;
            } else {
                if (wlen_ > 0) {
                    w2_ = w1_; w1_ = w0_; w0_ = 0xcbf29ce484222325ULL;
                    cw1_ = cw0_; cw0_ = 0xcbf29ce484222325ULL;
                    wlen_ = 0;
                }
                sep_ = ch;
            }

            // General-purpose structural tracker: brackets, quotes, indentation, 3-line rolling buffer
            if (ch == '\n') {
                line_len_[cur_l_] = col_;
                cur_l_ = (cur_l_ + 1) % 3;
                col_ = 0;
                prev_indent_ = cur_indent_;
                cur_indent_ = 0;
                in_indent_ = true;
            } else {
                if (in_indent_) {
                    if (ch == ' ') { if (cur_indent_ < 63) ++cur_indent_; }
                    else if (ch == '\t') { cur_indent_ = std::min(63, cur_indent_ + 4); }
                    else in_indent_ = false;
                }
                if (col_ < 512) lines_[cur_l_][col_] = ch;
                if (col_ < 1023) ++col_;
            }
            if (ch == '(') { if (bdepth_p_ < 15) ++bdepth_p_; last_bracket_ = 1; }
            else if (ch == ')') { if (bdepth_p_ > 0) --bdepth_p_; last_bracket_ = 2; }
            else if (ch == '[') { if (bdepth_b_ < 15) ++bdepth_b_; last_bracket_ = 3; }
            else if (ch == ']') { if (bdepth_b_ > 0) --bdepth_b_; last_bracket_ = 4; }
            else if (ch == '{') { if (bdepth_c_ < 15) ++bdepth_c_; last_bracket_ = 5; }
            else if (ch == '}') { if (bdepth_c_ > 0) --bdepth_c_; last_bracket_ = 6; }
            else if (ch == '"') { quote_mask_ ^= 1; }
            else if (ch == '\'') { quote_mask_ ^= 2; }
        }

        uint64_t h2 = (uint64_t)c1_ | ((uint64_t)c2_ << 8);
        uint64_t h3 = h2 | ((uint64_t)c3_ << 16);
        uint64_t h4 = h3 | ((uint64_t)c4_ << 24);
        uint64_t h5 = h4 | ((uint64_t)c5_ << 32);
        uint64_t h6 = h5 | ((uint64_t)c6_ << 40);
        uint64_t h8 = h6;
        if (local_idx >= 8) {
            uint64_t prev7;
            std::memcpy(&prev7, buf_ + pos - 8, 8);
            h8 = (prev7 & 0x00FFFFFFFFFFFFFFULL) | ((uint64_t)c1_ << 56);
        }
        uint64_t h12 = h8;
        if (local_idx >= 12) {
            uint32_t hi4;
            std::memcpy(&hi4, buf_ + pos - 12, 4);
            h12 = hash64(h8) ^ ((uint64_t)hi4 * 0x9e3779b97f4a7c15ULL);
        }
        uint64_t h16 = h12;
        if (local_idx >= 16) {
            uint32_t hi4b;
            std::memcpy(&hi4b, buf_ + pos - 16, 4);
            h16 = hash64(h12) ^ ((uint64_t)hi4b * 0xbf58476d1ce4e5b9ULL);
        }

        int pl1 = (cur_l_ + 2) % 3;
        int pl2 = (cur_l_ + 1) % 3;
        int plen1 = line_len_[pl1];
        int plen2 = line_len_[pl2];
        uint8_t p1_c  = (col_ < plen1 && col_ < 512) ? lines_[pl1][col_] : 0;
        uint8_t p1_n  = (col_ + 1 < plen1 && col_ + 1 < 512) ? lines_[pl1][col_ + 1] : 0;
        uint8_t p1_p  = (col_ > 0 && col_ - 1 < plen1 && col_ - 1 < 512) ? lines_[pl1][col_ - 1] : 0;
        uint8_t p2_c  = (col_ < plen2 && col_ < 512) ? lines_[pl2][col_] : 0;

        // 4 SmallNibbleBank hashes
        next_nh_[0] = hash64(h2 ^ 0x1111ULL);                                      // o2
        next_nh_[1] = hash64(h3 ^ 0x2222ULL);                                      // o3
        next_nh_[2] = hash64(w0_ ^ ((uint64_t)sep_ << 56) ^ 0x7777ULL);            // word0
        next_nh_[3] = hash64(((uint64_t)c1_ | ((uint64_t)c3_ << 8)) ^ 0xaaaaULL);  // sp13 (gap-1!)

        // 16 Top3Bank16 hashes
        next_th_[0]  = hash64(h4 ^ 0x3333ULL);                                     // o4
        next_th_[1]  = hash64(h5 ^ 0x3b3bULL);                                     // o5
        next_th_[2]  = hash64(h6 ^ 0x4444ULL);                                     // o6
        next_th_[3]  = hash64(h8 ^ 0x5555ULL);                                     // o8
        next_th_[4]  = hash64(h12 ^ 0x6666ULL);                                    // o12
#if CMT_USE_EXTRA_MODELS
        next_th_[5]  = hash64(h16 ^ 0x6e6eULL);                                    // o16
        next_th_[6]  = hash64(cw0_ ^ ((uint64_t)wlen_ << 48) ^ ((uint64_t)sep_ << 56) ^ 0x7171ULL); // case-sens word0 + wlen
        next_th_[7]  = hash64(w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^ 0x8888ULL);    // word01
        next_th_[8]  = hash64(cw0_ ^ (cw1_ * 0x9e3779b97f4a7c15ULL) ^ 0x8c8cULL);  // case-sens word01
        next_th_[9]  = hash64(w0_ ^ (w2_ * 0xbf58476d1ce4e5b9ULL) ^ 0x9999ULL);    // word02
        next_th_[10] = hash64(((uint64_t)c2_ | ((uint64_t)c3_ << 8) | ((uint64_t)c1_class_ << 16)) ^ 0xa5a5ULL); // sp23
        next_th_[11] = hash64(((uint64_t)c1_ | ((uint64_t)c4_ << 8) | ((uint64_t)c2_class_ << 16)) ^ 0xbbbbULL); // sp14
        next_th_[12] = hash64(((uint64_t)p1_c | ((uint64_t)p1_n << 8) | ((uint64_t)c1_ << 16) | ((uint64_t)(col_ & 63) << 24)) ^ 0xccccULL); // rec0
        next_th_[13] = hash64(((uint64_t)p1_c | ((uint64_t)p2_c << 8) | ((uint64_t)p1_p << 16) | ((uint64_t)(col_ & 63) << 24)) ^ 0xd4d4ULL); // rec1 (2-line!)
        uint64_t struct_key = (uint64_t)c1_ | ((uint64_t)c2_ << 8) |
                              ((uint64_t)((cur_indent_ >> 1) & 15) << 16) |
                              ((uint64_t)((prev_indent_ >> 1) & 15) << 20) |
                              ((uint64_t)(bdepth_p_ & 7) << 24) |
                              ((uint64_t)(bdepth_b_ & 7) << 27) |
                              ((uint64_t)(bdepth_c_ & 7) << 30) |
                              ((uint64_t)last_bracket_ << 33) |
                              ((uint64_t)quote_mask_ << 36);
        next_th_[14] = hash64(struct_key ^ 0xe1e1ULL);                             // delim + bracket depth + indent
        uint32_t rbin = (run_len_ < 4) ? run_len_ : (run_len_ < 8 ? 4 : (run_len_ < 16 ? 5 : (run_len_ < 32 ? 6 : 7)));
        next_th_[15] = hash64(((uint64_t)c1_ | ((uint64_t)prev_diff_ << 8) | ((uint64_t)rbin << 16) | ((uint64_t)c2_ << 24)) ^ 0xf2f2ULL); // RLE/repeat
#else
        // Ablation: duplicate baseline hashes when extra models disabled
        next_th_[5]  = next_th_[4];
        next_th_[6]  = next_nh_[2];
        next_th_[7]  = hash64(w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^ 0x8888ULL);
        next_th_[8]  = next_th_[7];
        next_th_[9]  = hash64(w0_ ^ (w2_ * 0xbf58476d1ce4e5b9ULL) ^ 0x9999ULL);
        next_th_[10] = hash64(((uint64_t)c1_ | ((uint64_t)c3_ << 8) | ((uint64_t)c4_ << 16)) ^ 0xaaaaULL);
        next_th_[11] = hash64(((uint64_t)c2_ | ((uint64_t)c4_ << 8) | ((uint64_t)c6_ << 16)) ^ 0xbbbbULL);
        next_th_[12] = hash64(((uint64_t)p1_c | ((uint64_t)p1_n << 8) | ((uint64_t)c1_ << 16) | ((uint64_t)(col_ & 63) << 24)) ^ 0xccccULL);
        next_th_[13] = next_th_[12];
        next_th_[14] = next_th_[0];
        next_th_[15] = next_th_[2];
#endif

        nib_.prefetch(next_nh_);
        top_.prefetch(next_th_);
    }

    // Fused full-byte encode (pos = position in buf_, local_idx = 0..block_len-1)
    CMT_INLINE void encode_byte(uint32_t pos, uint32_t local_idx, uint8_t b, bool has_next, RangeEncoder &enc) noexcept {
        if (local_idx == 0) prepare_and_prefetch_byte(pos, 0, 0);
        commit_byte_start(pos, local_idx);
        // Exact-work rescheduling: on the encoder the full byte is already known,
        // so derive/prefetch the next byte's hash buckets at byte start rather
        // than at bit 7.  commit_byte_start() latches the previous-byte values
        // used by this byte's bit predictions into bit_c1_/bit_c1_class_; the
        // rolling byte-context state may therefore be advanced early without
        // changing any prediction, state update, or output bit.  The large L2
        // tables get almost a full byte of prefetch lead time.
        if (has_next) prepare_and_prefetch_byte(pos + 1, local_idx + 1, b);

        int nc = 1;
        for (int bi = 0; bi < 4; ++bi) {
            int bit = (b >> (7 - bi)) & 1;
#if CMT_NEON
            uint16_t p = predict_update_bit_core_encode(bi, nc, bit);
#else
            uint16_t p = predict_bit_core(bi, nc);
            update_bit_core(bit, bi, nc);
#endif
            enc.encode(bit, p);
            int next_c0 = (c0_ << 1) | bit;
            if (bi == 3) {
                uint64_t hn = (uint64_t)next_c0 * 0x9e3779b97f4a7c15ULL;
                uint64_t lh[4] = { nh_[0] ^ hn, nh_[1] ^ hn, nh_[2] ^ hn, nh_[3] ^ hn };
                nib_.prefetch(lh);
            }
            if (bi == 1) top_.decay_esc();
            c0_ = next_c0;
            nc = (nc << 1) | bit;
        }
        {
            uint64_t hn = (uint64_t)c0_ * 0x9e3779b97f4a7c15ULL;
            uint64_t lh[4] = { nh_[0] ^ hn, nh_[1] ^ hn, nh_[2] ^ hn, nh_[3] ^ hn };
            nib_.set_ctx(lh);
            top_.decay_esc();
        }
        nc = 1;
        for (int bi = 4; bi < 8; ++bi) {
            int bit = (b >> (7 - bi)) & 1;
#if CMT_NEON
            uint16_t p = predict_update_bit_core_encode(bi, nc, bit);
#else
            uint16_t p = predict_bit_core(bi, nc);
            update_bit_core(bit, bi, nc);
#endif
            enc.encode(bit, p);
            int next_c0 = (c0_ << 1) | bit;
            if (bi == 5) top_.decay_esc();
            c0_ = next_c0;
            nc = (nc << 1) | bit;
        }
        top_.finish_byte(b);
    }

#if CMT_NEON
private:
    struct EncodeBitSnap {
        int16x8_t x0, x1, x2;
        int16_t a6;
        uint8_t c0, nc, mb, bit;
    };

    // First half of encode-side bit processing: all raw model predictions and
    // their exact per-bit updates.  Mixer/APM state cannot influence any of
    // these raw inputs, so the ungated algorithm permits hoisting this phase
    // to byte granularity when the input byte is already known.
    CMT_INLINE void raw_bit_encode(int bi, int nc, int bit, EncodeBitSnap &sn) noexcept {
        int16_t a0 = G_TAB.stretch12[o0_.p12_update(c0_, bit)];
        int16_t a1 = G_TAB.stretch12[o1_.p12_update(((uint32_t)bit_c1_ << 8) | c0_, bit)];
        int16_t nb_out[4];
        nib_.predict_update_all(bit, nc, nb_out);
        int16_t a6 = G_TAB.stretch12[match_.predict(bi)];
        int16_t a7 = G_TAB.stretch12[match_ctx_.p12_update(mctx_base_ | c0_, bit)];

        int ml = match_.length();
        int mb = (ml == 0) ? 0 : (ml < 5 ? 1 : (ml < 8 ? 2 : (ml < 14 ? 3 : (ml < 24 ? 4 : (ml < 48 ? 5 : (ml < 96 ? 6 : 7))))));

        uint64_t lo0 = (uint16_t)a0 | ((uint64_t)(uint16_t)a1 << 16) | ((uint64_t)(uint16_t)nb_out[0] << 32) | ((uint64_t)(uint16_t)nb_out[1] << 48);
        uint64_t hi0 = (uint16_t)nb_out[2] | ((uint64_t)(uint16_t)nb_out[3] << 16) | ((uint64_t)(uint16_t)a6 << 32) | ((uint64_t)(uint16_t)a7 << 48);
        sn.x0 = vreinterpretq_s16_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(hi0)));
        top_.predict_vec(sn.x1, sn.x2);
        sn.a6 = a6;
        sn.c0 = (uint8_t)c0_;
        sn.nc = (uint8_t)nc;
        sn.mb = (uint8_t)mb;
        sn.bit = (uint8_t)bit;

        top_.update_bit(bit);
        match_.update(bit, bi);
    }

    // Second half: exact first-stage mixers, meta-mixer, APM chain, and their
    // state updates for one already-materialized raw-input snapshot.
    CMT_INLINE uint16_t mix_bit_encode(int bi, const EncodeBitSnap &sn) noexcept {
        int bit = sn.bit;
        int mb = sn.mb;
        int d0 = mix0_.predict_update(((uint32_t)bit_c1_ << 3) | bi, sn.x0, sn.x1, sn.x2, bit);
        int d1 = mix1_.predict_update((mb << 8) | sn.c0, sn.x0, sn.x1, sn.x2, bit);
        int d2 = mix2_.predict_update(mix2_base_ | bi, sn.x0, sn.x1, sn.x2, bit);
        int d3 = mix3_.predict_update(mix3_cx_, sn.x0, sn.x1, sn.x2, bit);
        int d4 = mix4_.predict_update(mix4_base_ | bi, sn.x0, sn.x1, sn.x2, bit);
        int d5 = mix5_.predict_update(mix5_base_ | bi, sn.x0, sn.x1, sn.x2, bit);

#if CMT_USE_METAMIX
        uint64_t mlo = (uint16_t)(int16_t)d0 | ((uint64_t)(uint16_t)(int16_t)d1 << 16) |
                       ((uint64_t)(uint16_t)(int16_t)d2 << 32) | ((uint64_t)(uint16_t)(int16_t)d3 << 48);
        uint64_t mhi = (uint16_t)(int16_t)d4 | ((uint64_t)(uint16_t)(int16_t)d5 << 16) |
                       ((uint64_t)(uint16_t)sn.a6 << 32) | ((uint64_t)(uint16_t)256 << 48);
        int16x8_t mv = vreinterpretq_s16_u64(vcombine_u64(vcreate_u64(mlo), vcreate_u64(mhi)));
        int meta_cx = (mb << 5) | ((bit_c1_class_ & 3) << 3) | bi;
        uint16_t p_mix = 0;
        int d_mix = meta_.predict_update(meta_cx, mv, bit, &p_mix);
#else
        int d_mix = (d0 * 2 + d1 * 2 + d2 + d3 + d4 + d5) >> 3;
        uint16_t p_mix = G_TAB.squash(d_mix);
#endif

        uint16_t p_a0 = apm0_.p_update(d_mix, ((uint32_t)bit_c1_ << 4) | (sn.nc & 15), bit);
        int d_a0 = G_TAB.stretch_p16(p_a0);
        int d_1 = (d_mix * 3 + d_a0) >> 2;
        uint16_t p_a1 = apm1_.p_update(d_1, (sn.c0 << 3) | mb, bit);
#if CMT_USE_APM3
        int d_a1 = G_TAB.stretch_p16(p_a1);
        int d_2 = (d_1 + d_a1) >> 1;
        uint16_t p_a2 = apm2_.p_update(d_2, mix2_base_ | bi, bit);
        uint32_t p_final = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 3u + (uint32_t)p_a1 * 6u + (uint32_t)p_a2 * 5u) >> 4;
#else
        uint32_t p_final = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 4u) >> 3;
#endif
        return (uint16_t)std::clamp<uint32_t>(p_final, 1, 65535);
    }

public:
    // Byte-phased exact encoder: materialize the eight raw model snapshots
    // first, then run the mixer/APM/range-coder chain in bit order.  This is
    // not a model or bitstream change; it relies only on the proof that raw
    // model inputs are independent of mixer, APM, and range-coder state.
    CMT_INLINE void encode_byte_split(uint32_t pos, uint32_t local_idx, uint8_t b, bool has_next, RangeEncoder &enc) noexcept {
        if (local_idx == 0) prepare_and_prefetch_byte(pos, 0, 0);
        commit_byte_start(pos, local_idx);
        // Encode-only exact rescheduling: the persistent Top3 byte update does
        // not affect this byte's already-copied transient bit registers, so
        // perform it while the bucket cache lines are still hot from set_byte.
        top_.finish_byte(b);
        if (has_next) prepare_and_prefetch_byte(pos + 1, local_idx + 1, b);

        alignas(16) EncodeBitSnap sn[8];
        int nc = 1;
        for (int bi = 0; bi < 4; ++bi) {
            int bit = (b >> (7 - bi)) & 1;
            raw_bit_encode(bi, nc, bit, sn[bi]);
            int next_c0 = (c0_ << 1) | bit;
            if (bi == 3) {
                uint64_t hn = (uint64_t)next_c0 * 0x9e3779b97f4a7c15ULL;
                uint64_t lh[4] = { nh_[0] ^ hn, nh_[1] ^ hn, nh_[2] ^ hn, nh_[3] ^ hn };
                nib_.prefetch(lh);
            }
            if (bi == 1) top_.decay_esc();
            c0_ = next_c0;
            nc = (nc << 1) | bit;
        }
        {
            uint64_t hn = (uint64_t)c0_ * 0x9e3779b97f4a7c15ULL;
            uint64_t lh[4] = { nh_[0] ^ hn, nh_[1] ^ hn, nh_[2] ^ hn, nh_[3] ^ hn };
            nib_.set_ctx(lh);
            top_.decay_esc();
        }
        nc = 1;
        for (int bi = 4; bi < 8; ++bi) {
            int bit = (b >> (7 - bi)) & 1;
            raw_bit_encode(bi, nc, bit, sn[bi]);
            int next_c0 = (c0_ << 1) | bit;
            if (bi == 5) top_.decay_esc();
            c0_ = next_c0;
            nc = (nc << 1) | bit;
        }
        for (int bi = 0; bi < 8; ++bi) {
            uint16_t p = mix_bit_encode(bi, sn[bi]);
            enc.encode(sn[bi].bit, p);
        }
    }
#endif

    // Fused full-byte decode (bit-exact mirror of encode_byte!)
    CMT_INLINE uint8_t decode_byte(uint32_t pos, uint32_t local_idx, bool has_next, RangeDecoder &dec) noexcept {
        if (local_idx == 0) prepare_and_prefetch_byte(pos, 0, 0);
        commit_byte_start(pos, local_idx);

        uint8_t b = 0;
        int nc = 1;
        for (int bi = 0; bi < 4; ++bi) {
            uint16_t p = predict_bit_core(bi, nc);
            int bit = dec.decode(p);
            int next_c0 = (c0_ << 1) | bit;
            if (bi == 3) {
                uint64_t hn = (uint64_t)next_c0 * 0x9e3779b97f4a7c15ULL;
                uint64_t lh[4] = { nh_[0] ^ hn, nh_[1] ^ hn, nh_[2] ^ hn, nh_[3] ^ hn };
                nib_.prefetch(lh);
            }
            update_bit_core(bit, bi, nc);
            if (bi == 1) top_.decay_esc();
            c0_ = next_c0;
            nc = (nc << 1) | bit;
            b = (uint8_t)((b << 1) | bit);
        }
        {
            uint64_t hn = (uint64_t)c0_ * 0x9e3779b97f4a7c15ULL;
            uint64_t lh[4] = { nh_[0] ^ hn, nh_[1] ^ hn, nh_[2] ^ hn, nh_[3] ^ hn };
            nib_.set_ctx(lh);
            top_.decay_esc();
        }
        nc = 1;
        for (int bi = 4; bi < 8; ++bi) {
            uint16_t p = predict_bit_core(bi, nc);
            int bit = dec.decode(p);
            int next_c0 = (c0_ << 1) | bit;
            b = (uint8_t)((b << 1) | bit);
            if (bi == 7 && has_next) {
                prepare_and_prefetch_byte(pos + 1, local_idx + 1, b);
            }
            update_bit_core(bit, bi, nc);
            if (bi == 5) top_.decay_esc();
            c0_ = next_c0;
            nc = (nc << 1) | bit;
        }
        top_.finish_byte(b);
        return b;
    }

private:
    CMT_INLINE void commit_byte_start(uint32_t pos, uint32_t local_idx) noexcept {
        std::memcpy(nh_, next_nh_, sizeof(nh_));
        std::memcpy(th_, next_th_, sizeof(th_));
        match_.on_byte(pos);
        // When match is active, feed (start_expected_byte, c1, c2) into t15 if desired?
        // Note: th_[15] is already prefetched as RLE; Match-Context DirectMap handles (start_expected_byte, c0)!
        nib_.set_ctx(nh_);
        top_.set_byte(th_);

        c0_ = 1;
        // Latch the previous-byte values for all bit predictions in this byte.
        // The rolling c1_/c1_class_ state is allowed to advance early on the
        // encoder purely for next-byte prefetching; predictions must continue
        // to use these latched values.
        bit_c1_ = c1_;
        bit_c1_class_ = c1_class_;
        // Precompute byte-constant mixer contexts
        mix2_base_ = (c1_class_ << 7) | (c2_class_ << 3);
        mix3_cx_ = (((col_ < 64) ? col_ : 63) << 4) | c1_class_;
        int wbin = (wlen_ == 0) ? 0 : (wlen_ < 3 ? 1 : (wlen_ < 5 ? 2 : (wlen_ < 8 ? 3 : (wlen_ < 12 ? 4 : (wlen_ < 16 ? 5 : (wlen_ < 24 ? 6 : 7))))));
        mix5_base_ = (wbin << 7) | (c1_class_ << 3);

        uint32_t hm = top_.hit_mask();
        // 4-bit high-order hit signature: bit3=match_start, bit2=(o8|o12|o16), bit1=(o4|o5|o6), bit0=(word01|cword01|rec0)
        int h4 = ((match_.had_match_at_start() ? 8 : 0) |
                  ((hm & ((1u << 3) | (1u << 4) | (1u << 5))) ? 4 : 0) |
                  ((hm & ((1u << 0) | (1u << 1) | (1u << 2))) ? 2 : 0) |
                  ((hm & ((1u << 7) | (1u << 8) | (1u << 12))) ? 1 : 0));
        mix4_base_ = (h4 << 7) | (c1_class_ << 3);

        // Match-context base byte: expected_byte when match active at start, else indirect last byte after (c2, c1)!
        uint8_t mctx_key = (CMT_USE_UPGRADED_MATCH && match_.had_match_at_start())
                               ? match_.start_expected_byte()
                               : (local_idx >= 2 ? last_o2_[((uint32_t)c2_ << 8) | c1_] : c1_);
        mctx_base_ = (uint32_t)mctx_key << 8;
    }

    CMT_INLINE uint16_t predict_bit_core(int bi, int nc) noexcept {
        int16_t a0 = G_TAB.stretch12[o0_.p12(c0_)];
        int16_t a1 = G_TAB.stretch12[o1_.p12(((uint32_t)bit_c1_ << 8) | c0_)];
        int16_t nb_out[4];
        nib_.predict_all(nc, nb_out);
        int16_t a6 = G_TAB.stretch12[match_.predict(bi)];
        int16_t a7 = G_TAB.stretch12[match_ctx_.p12(mctx_base_ | c0_)];

        int ml = match_.length();
        int mb = (ml == 0) ? 0 : (ml < 5 ? 1 : (ml < 8 ? 2 : (ml < 14 ? 3 : (ml < 24 ? 4 : (ml < 48 ? 5 : (ml < 96 ? 6 : 7))))));

#if CMT_NEON
        uint64_t lo0 = (uint16_t)a0 | ((uint64_t)(uint16_t)a1 << 16) | ((uint64_t)(uint16_t)nb_out[0] << 32) | ((uint64_t)(uint16_t)nb_out[1] << 48);
        uint64_t hi0 = (uint16_t)nb_out[2] | ((uint64_t)(uint16_t)nb_out[3] << 16) | ((uint64_t)(uint16_t)a6 << 32) | ((uint64_t)(uint16_t)a7 << 48);
        int16x8_t x0 = vreinterpretq_s16_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(hi0)));
        int16x8_t x1, x2;
        top_.predict_vec(x1, x2);
        last_x0_ = x0; last_x1_ = x1; last_x2_ = x2;

        int d0 = mix0_.predict(((uint32_t)bit_c1_ << 3) | bi, x0, x1, x2);
        int d1 = mix1_.predict((mb << 8) | c0_, x0, x1, x2);
        int d2 = mix2_.predict(mix2_base_ | bi, x0, x1, x2);
        int d3 = mix3_.predict(mix3_cx_, x0, x1, x2);
        int d4 = mix4_.predict(mix4_base_ | bi, x0, x1, x2);
        int d5 = mix5_.predict(mix5_base_ | bi, x0, x1, x2);

#if CMT_USE_METAMIX
        uint64_t mlo = (uint16_t)(int16_t)d0 | ((uint64_t)(uint16_t)(int16_t)d1 << 16) |
                       ((uint64_t)(uint16_t)(int16_t)d2 << 32) | ((uint64_t)(uint16_t)(int16_t)d3 << 48);
        uint64_t mhi = (uint16_t)(int16_t)d4 | ((uint64_t)(uint16_t)(int16_t)d5 << 16) |
                       ((uint64_t)(uint16_t)a6 << 32) | ((uint64_t)(uint16_t)256 << 48);
        int16x8_t mv = vreinterpretq_s16_u64(vcombine_u64(vcreate_u64(mlo), vcreate_u64(mhi)));
        int meta_cx = (mb << 5) | ((bit_c1_class_ & 3) << 3) | bi;
        int d_mix = meta_.predict(meta_cx, mv);
        uint16_t p_mix = meta_.last_p16();
#else
        int d_mix = (d0 * 2 + d1 * 2 + d2 + d3 + d4 + d5) >> 3;
        uint16_t p_mix = G_TAB.squash(d_mix);
#endif
#else
        last_in_[0] = a0; last_in_[1] = a1;
        last_in_[2] = nb_out[0]; last_in_[3] = nb_out[1];
        last_in_[4] = nb_out[2]; last_in_[5] = nb_out[3];
        last_in_[6] = a6; last_in_[7] = a7;
        top_.predict_scalar(last_in_ + 8);
        int d0 = mix0_.predict(((uint32_t)bit_c1_ << 3) | bi, last_in_);
        int d1 = mix1_.predict((mb << 8) | c0_, last_in_);
        int d2 = mix2_.predict(mix2_base_ | bi, last_in_);
        int d3 = mix3_.predict(mix3_cx_, last_in_);
        int d4 = mix4_.predict(mix4_base_ | bi, last_in_);
        int d5 = mix5_.predict(mix5_base_ | bi, last_in_);
#if CMT_USE_METAMIX
        int16_t mv[8] = {(int16_t)d0, (int16_t)d1, (int16_t)d2, (int16_t)d3, (int16_t)d4, (int16_t)d5, a6, 256};
        int d_mix = meta_.predict((mb << 5) | ((bit_c1_class_ & 3) << 3) | bi, mv);
        uint16_t p_mix = meta_.last_p16();
#else
        int d_mix = (d0 * 2 + d1 * 2 + d2 + d3 + d4 + d5) >> 3;
        uint16_t p_mix = G_TAB.squash(d_mix);
#endif
#endif

        // 3-stage APM / SSE calibration (ZERO divisions!)
        uint16_t p_a0 = apm0_.p(d_mix, ((uint32_t)bit_c1_ << 4) | (nc & 15));
        int d_a0 = G_TAB.stretch_p16(p_a0);
        int d_1 = (d_mix * 3 + d_a0) >> 2;
        uint16_t p_a1 = apm1_.p(d_1, (c0_ << 3) | mb);
#if CMT_USE_APM3
        int d_a1 = G_TAB.stretch_p16(p_a1);
        int d_2 = (d_1 + d_a1) >> 1;
        uint16_t p_a2 = apm2_.p(d_2, mix2_base_ | bi);
        uint32_t p_final = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 3u + (uint32_t)p_a1 * 6u + (uint32_t)p_a2 * 5u) >> 4;
#else
        uint32_t p_final = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 4u) >> 3;
#endif
        return (uint16_t)std::clamp<uint32_t>(p_final, 1, 65535);
    }

#if CMT_NEON
    // Encode-only fully fused bit step.  It computes exactly the same
    // prediction as predict_bit_core() and performs exactly the same model
    // updates as update_bit_core(), but reorders independent updates within
    // the bit so each adaptive table entry is loaded once.  This is safe
    // because (a) all bit predictions in the ungated algorithm conceptually
    // happen before any updates for that bit, (b) the six mixers, meta-mixer,
    // APMs, DirectMaps, nibble bank, match StateMap, and Top3 register state
    // are separate independent state objects within a bit, and (c) the range
    // coder never feeds back into the model.  No arithmetic or state value is
    // changed; only redundant memory traffic is removed.
    CMT_INLINE uint16_t predict_update_bit_core_encode(int bi, int nc, int bit) noexcept {
        int16_t a0 = G_TAB.stretch12[o0_.p12_update(c0_, bit)];
        int16_t a1 = G_TAB.stretch12[o1_.p12_update(((uint32_t)bit_c1_ << 8) | c0_, bit)];
        int16_t nb_out[4];
        nib_.predict_update_all(bit, nc, nb_out);
        int16_t a6 = G_TAB.stretch12[match_.predict(bi)];
        int16_t a7 = G_TAB.stretch12[match_ctx_.p12_update(mctx_base_ | c0_, bit)];

        int ml = match_.length();
        int mb = (ml == 0) ? 0 : (ml < 5 ? 1 : (ml < 8 ? 2 : (ml < 14 ? 3 : (ml < 24 ? 4 : (ml < 48 ? 5 : (ml < 96 ? 6 : 7))))));

        uint64_t lo0 = (uint16_t)a0 | ((uint64_t)(uint16_t)a1 << 16) | ((uint64_t)(uint16_t)nb_out[0] << 32) | ((uint64_t)(uint16_t)nb_out[1] << 48);
        uint64_t hi0 = (uint16_t)nb_out[2] | ((uint64_t)(uint16_t)nb_out[3] << 16) | ((uint64_t)(uint16_t)a6 << 32) | ((uint64_t)(uint16_t)a7 << 48);
        int16x8_t x0 = vreinterpretq_s16_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(hi0)));
        int16x8_t x1, x2;
        top_.predict_vec(x1, x2);

        // Raw-model bit updates.  Their updated state is only visible to later
        // bits, exactly as in the unfused ordering; x0/x1/x2 and mb above are
        // the complete current-bit prediction snapshot.
        top_.update_bit(bit);
        match_.update(bit, bi);

        int d0 = mix0_.predict_update(((uint32_t)bit_c1_ << 3) | bi, x0, x1, x2, bit);
        int d1 = mix1_.predict_update((mb << 8) | c0_, x0, x1, x2, bit);
        int d2 = mix2_.predict_update(mix2_base_ | bi, x0, x1, x2, bit);
        int d3 = mix3_.predict_update(mix3_cx_, x0, x1, x2, bit);
        int d4 = mix4_.predict_update(mix4_base_ | bi, x0, x1, x2, bit);
        int d5 = mix5_.predict_update(mix5_base_ | bi, x0, x1, x2, bit);

#if CMT_USE_METAMIX
        uint64_t mlo = (uint16_t)(int16_t)d0 | ((uint64_t)(uint16_t)(int16_t)d1 << 16) |
                       ((uint64_t)(uint16_t)(int16_t)d2 << 32) | ((uint64_t)(uint16_t)(int16_t)d3 << 48);
        uint64_t mhi = (uint16_t)(int16_t)d4 | ((uint64_t)(uint16_t)(int16_t)d5 << 16) |
                       ((uint64_t)(uint16_t)a6 << 32) | ((uint64_t)(uint16_t)256 << 48);
        int16x8_t mv = vreinterpretq_s16_u64(vcombine_u64(vcreate_u64(mlo), vcreate_u64(mhi)));
        int meta_cx = (mb << 5) | ((bit_c1_class_ & 3) << 3) | bi;
        uint16_t p_mix = 0;
        int d_mix = meta_.predict_update(meta_cx, mv, bit, &p_mix);
#else
        int d_mix = (d0 * 2 + d1 * 2 + d2 + d3 + d4 + d5) >> 3;
        uint16_t p_mix = G_TAB.squash(d_mix);
#endif

        // The three APM stages have the same serial data dependence for
        // prediction as the base algorithm.  Each object's update is independent
        // of the other two objects and can therefore be fused with its lookup.
        uint16_t p_a0 = apm0_.p_update(d_mix, ((uint32_t)bit_c1_ << 4) | (nc & 15), bit);
        int d_a0 = G_TAB.stretch_p16(p_a0);
        int d_1 = (d_mix * 3 + d_a0) >> 2;
        uint16_t p_a1 = apm1_.p_update(d_1, (c0_ << 3) | mb, bit);
#if CMT_USE_APM3
        int d_a1 = G_TAB.stretch_p16(p_a1);
        int d_2 = (d_1 + d_a1) >> 1;
        uint16_t p_a2 = apm2_.p_update(d_2, mix2_base_ | bi, bit);
        uint32_t p_final = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 3u + (uint32_t)p_a1 * 6u + (uint32_t)p_a2 * 5u) >> 4;
#else
        uint32_t p_final = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 4u) >> 3;
#endif
        return (uint16_t)std::clamp<uint32_t>(p_final, 1, 65535);
    }
#endif

    CMT_INLINE void update_bit_core(int bit, int bi, int nc) noexcept {
        o0_.update(bit);
        o1_.update(bit);
        nib_.update_all(bit, nc);
        top_.update_bit(bit);
        match_.update(bit, bi);
        match_ctx_.update(bit);

#if CMT_NEON
        mix0_.update(bit, last_x0_, last_x1_, last_x2_);
        mix1_.update(bit, last_x0_, last_x1_, last_x2_);
        mix2_.update(bit, last_x0_, last_x1_, last_x2_);
        mix3_.update(bit, last_x0_, last_x1_, last_x2_);
        mix4_.update(bit, last_x0_, last_x1_, last_x2_);
        mix5_.update(bit, last_x0_, last_x1_, last_x2_);
#else
        mix0_.update(bit, last_in_);
        mix1_.update(bit, last_in_);
        mix2_.update(bit, last_in_);
        mix3_.update(bit, last_in_);
        mix4_.update(bit, last_in_);
        mix5_.update(bit, last_in_);
#endif
#if CMT_USE_METAMIX
        meta_.update(bit);
#endif
        apm0_.update(bit);
        apm1_.update(bit);
#if CMT_USE_APM3
        apm2_.update(bit);
#endif
    }

    static CMT_INLINE int byte_class(uint8_t c) noexcept {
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
    uint8_t c1_ = 0, c2_ = 0, c3_ = 0, c4_ = 0, c5_ = 0, c6_ = 0;
    int c1_class_ = 0, c2_class_ = 0;
    uint8_t bit_c1_ = 0;
    int bit_c1_class_ = 0;
    int c0_ = 1;
    uint32_t mctx_base_ = 0;
    int mix2_base_ = 0, mix3_cx_ = 0, mix4_base_ = 0, mix5_base_ = 0;

    uint64_t w0_ = 0xcbf29ce484222325ULL, w1_ = 0, w2_ = 0;
    uint64_t cw0_ = 0xcbf29ce484222325ULL, cw1_ = 0;
    int wlen_ = 0;
    uint8_t sep_ = 0;

    std::array<uint8_t, 512> lines_[3];
    int line_len_[3] = {0, 0, 0};
    int cur_l_ = 0, col_ = 0;
    int cur_indent_ = 0, prev_indent_ = 0;
    bool in_indent_ = true;
    int bdepth_p_ = 0, bdepth_b_ = 0, bdepth_c_ = 0;
    uint8_t last_bracket_ = 0, quote_mask_ = 0;
    uint8_t run_len_ = 0, prev_diff_ = 0;

    uint64_t nh_[4], next_nh_[4];
    uint64_t th_[16], next_th_[16];
#if CMT_NEON
    int16x8_t last_x0_, last_x1_, last_x2_;
#else
    int16_t last_in_[NUM_MODELS] = {};
#endif

    DirectMap o0_, o1_;
    SmallNibbleBank<4> nib_;
    Top3Bank16 top_;
    MatchModel match_;
    DirectMap match_ctx_;
    ZeroBuf<uint8_t> last_o2_;
    Mixer24 mix0_, mix1_, mix2_, mix3_, mix4_, mix5_;
    MetaMixer8 meta_;
    APM apm0_, apm1_, apm2_;
};

// ---------------------------------------------------------------------------
// Block-level encode / decode (supports both cold blocks and seed-warmed blocks!)
// ---------------------------------------------------------------------------
static std::vector<uint8_t> compress_block_fresh(const uint8_t *in, uint32_t len, int level,
                                                 Predictor *save_state = nullptr, size_t *out_mem = nullptr) {
    std::vector<uint8_t> out;
    out.reserve(len / 4 + 64);
    Predictor pred(in, level);
    if (out_mem) *out_mem = pred.mem_bytes();
    RangeEncoder enc(out);
    for (uint32_t pos = 0; pos < len; ++pos) {
#if CMT_NEON
        pred.encode_byte_split(pos, pos, in[pos], pos + 1 < len, enc);
#else
        pred.encode_byte(pos, pos, in[pos], pos + 1 < len, enc);
#endif
    }
    enc.finish();
    if (save_state) *save_state = std::move(pred);
    return out;
}

static void decompress_block_fresh(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level,
                                   Predictor *save_state = nullptr) {
    Predictor pred(out, level);
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        out[pos] = pred.decode_byte(pos, pos, pos + 1 < raw_len, dec);
    }
    if (save_state) *save_state = std::move(pred);
}

// Seed-warmed block encode: clones Block 0's warmed Predictor snapshot, places [seed | block]
// in a contiguous local buffer so MatchModel pointers < seed_len hit seed bytes seamlessly!
static std::vector<uint8_t> compress_block_seeded(const uint8_t *seed, uint32_t seed_len,
                                                  const uint8_t *blk, uint32_t blk_len,
                                                  const Predictor &seed_pred) {
    std::vector<uint8_t> work(seed_len + blk_len);
    std::memcpy(work.data(), seed, seed_len);
    std::memcpy(work.data() + seed_len, blk, blk_len);

    Predictor pred(seed_pred); // fast memcpy clone of warmed tables & weights (~0.4 ms!)
    pred.reset_stream_boundary(work.data());

    std::vector<uint8_t> out;
    out.reserve(blk_len / 4 + 64);
    RangeEncoder enc(out);
    for (uint32_t i = 0; i < blk_len; ++i) {
#if CMT_NEON
        pred.encode_byte_split(seed_len + i, i, blk[i], i + 1 < blk_len, enc);
#else
        pred.encode_byte(seed_len + i, i, blk[i], i + 1 < blk_len, enc);
#endif
    }
    enc.finish();
    return out;
}

static void decompress_block_seeded(const uint8_t *seed, uint32_t seed_len,
                                    const uint8_t *in, size_t in_len,
                                    uint8_t *out, uint32_t blk_len,
                                    const Predictor &seed_pred) {
    std::vector<uint8_t> work(seed_len + blk_len);
    std::memcpy(work.data(), seed, seed_len);

    Predictor pred(seed_pred);
    pred.reset_stream_boundary(work.data());

    RangeDecoder dec(in, in_len);
    for (uint32_t i = 0; i < blk_len; ++i) {
        uint8_t b = pred.decode_byte(seed_len + i, i, i + 1 < blk_len, dec);
        work[seed_len + i] = b;
        out[i] = b;
    }
}

// ---------------------------------------------------------------------------
// File framing (v2 adds seed_len (4B) right after num_blocks):
//   magic (4B) | version (1B) | level (1B) | flags (2B) |
//   raw_size (8B) | num_blocks (4B) | seed_len (4B) |
//   per-block: raw_len (4B) | comp_len (4B) |
//   block payloads concatenated
// When seed_len > 0 and num_blocks > 1:
//   Block 0 is [0 .. seed_len-1], decoded first to produce seed_pred;
//   Blocks 1..num_blocks-1 decode 100% in parallel using seed_pred + seed bytes!
// ---------------------------------------------------------------------------
static void write_u32(std::vector<uint8_t> &buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
static void write_u64(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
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

static int run_compress(const std::string &inpath, const std::string &outpath,
                        int threads, int level, uint64_t block_size, uint32_t force_blocks,
                        uint32_t seed_kb, uint64_t max_bytes) {
    std::ifstream fin(inpath, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", inpath.c_str()); return 1; }
    uint64_t fsize = (uint64_t)fin.tellg();
    if (max_bytes > 0 && max_bytes < fsize) fsize = max_bytes;
    fin.seekg(0);
    std::vector<uint8_t> data(fsize);
    if (fsize > 0) fin.read((char *)data.data(), (std::streamsize)fsize);
    fin.close();

    auto t0 = std::chrono::steady_clock::now();

    uint32_t nblocks = 1;
    if (fsize > 0) {
        if (force_blocks > 0) {
            nblocks = force_blocks;
        } else if (block_size > 0) {
            nblocks = (uint32_t)((fsize + block_size - 1) / block_size);
        } else {
            uint64_t max_blk = std::max<uint64_t>(1, fsize / (256 * 1024));
            nblocks = (uint32_t)std::min<uint64_t>(threads, max_blk);
        }
    }

    uint32_t seed_len = 0;
    struct BlockRange { uint64_t off; uint32_t len; };
    std::vector<BlockRange> ranges;

    if (seed_kb > 0 && nblocks > 1 && fsize > (uint64_t)seed_kb * 1024ULL + 65536ULL) {
        seed_len = seed_kb * 1024u;
        uint64_t rem = fsize - seed_len;
        // Block 0 = seed prefix; Blocks 1..nblocks = parallel payload blocks (nblocks total parallel blocks, +1 seed block)
        // If user asked for --blocks K --seed-kb N, split total into 1 seed block + K parallel blocks!
        uint32_t n_par = nblocks;
        ranges.reserve(1 + n_par);
        ranges.push_back({0, seed_len});
        for (uint32_t i = 0; i < n_par; ++i) {
            uint64_t s = seed_len + (rem * i) / n_par;
            uint64_t e = seed_len + (rem * (i + 1)) / n_par;
            ranges.push_back({s, (uint32_t)(e - s)});
        }
        nblocks = (uint32_t)ranges.size();
    } else {
        seed_len = 0;
        ranges.resize(nblocks);
        for (uint32_t i = 0; i < nblocks; ++i) {
            uint64_t s = (fsize * i) / nblocks;
            uint64_t e = (fsize * (i + 1)) / nblocks;
            ranges[i] = {s, (uint32_t)(e - s)};
        }
    }

    std::vector<std::vector<uint8_t>> comp_blocks(nblocks);
    std::atomic<size_t> mem_per_thread{0};

    if (seed_len > 0) {
        // Step 1: Compress Block 0 (seed prefix) and capture warmed Predictor snapshot
        std::unique_ptr<Predictor> seed_pred = std::make_unique<Predictor>(data.data(), level);
        size_t m = 0;
        comp_blocks[0] = compress_block_fresh(data.data(), seed_len, level, seed_pred.get(), &m);
        mem_per_thread.store(m, std::memory_order_relaxed);

        // Step 2: Compress Blocks 1..nblocks-1 in parallel, each starting from cloned seed_pred!
        std::atomic<uint32_t> next_blk{1};
        int nworkers = (int)std::min<uint32_t>(threads, nblocks - 1);
        std::vector<std::thread> workers;
        workers.reserve(nworkers);
        for (int w = 0; w < nworkers; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    uint32_t bi = next_blk.fetch_add(1);
                    if (bi >= nblocks) break;
                    comp_blocks[bi] = compress_block_seeded(
                        data.data(), seed_len,
                        data.data() + ranges[bi].off, ranges[bi].len,
                        *seed_pred);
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
                    size_t m = 0;
                    comp_blocks[bi] = compress_block_fresh(data.data() + ranges[bi].off, ranges[bi].len, level, nullptr, &m);
                    mem_per_thread.store(m, std::memory_order_relaxed);
                }
            });
        }
        for (auto &th : workers) th.join();
    }

    std::vector<uint8_t> header;
    write_u32(header, MAGIC);
    header.push_back(FORMAT_VERSION);
    header.push_back((uint8_t)level);
    header.push_back(0);
    header.push_back(0);
    write_u64(header, fsize);
    write_u32(header, nblocks);
    write_u32(header, seed_len);
    uint64_t total_comp = header.size() + (uint64_t)nblocks * 8;
    for (uint32_t i = 0; i < nblocks; ++i) {
        write_u32(header, ranges[i].len);
        write_u32(header, (uint32_t)comp_blocks[i].size());
        total_comp += comp_blocks[i].size();
    }

    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    fout.write((const char *)header.data(), (std::streamsize)header.size());
    for (uint32_t i = 0; i < nblocks; ++i) {
        fout.write((const char *)comp_blocks[i].data(), (std::streamsize)comp_blocks[i].size());
    }
    fout.close();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "COMPRESSED raw=%llu comp=%llu (%.4f bpb, %.2f%%) blocks=%u seed=%uKB threads=%d level=%d mem=%.1fMB/th time=%.3fs (%.2f MB/s)\n",
        (unsigned long long)fsize, (unsigned long long)total_comp,
        fsize ? 8.0 * total_comp / fsize : 0.0,
        fsize ? 100.0 * total_comp / fsize : 0.0,
        nblocks, seed_len / 1024u, threads, level, mem_per_thread.load() / (1024.0 * 1024.0),
        dt, fsize / std::max(dt, 1e-9) / 1e6);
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
    if (csize < 24 || read_u32(comp.data()) != MAGIC) {
        std::fprintf(stderr, "invalid archive\n");
        return 1;
    }
    uint8_t ver = comp[4];
    int level = comp[5];
    if (ver != FORMAT_VERSION) {
        std::fprintf(stderr, "unsupported format version %u\n", ver);
        return 1;
    }
    uint64_t raw_size = read_u64(comp.data() + 8);
    uint32_t nblocks = read_u32(comp.data() + 16);
    uint32_t seed_len = read_u32(comp.data() + 20);

    size_t hdr_end = 24 + (size_t)nblocks * 8;
    if (csize < hdr_end) { std::fprintf(stderr, "truncated archive header\n"); return 1; }

    struct BlockMeta { uint64_t raw_off; uint32_t raw_len; size_t comp_off; uint32_t comp_len; };
    std::vector<BlockMeta> metas(nblocks);
    uint64_t roff = 0;
    size_t coff = hdr_end;
    for (uint32_t i = 0; i < nblocks; ++i) {
        uint32_t rl = read_u32(comp.data() + 24 + i * 8);
        uint32_t cl = read_u32(comp.data() + 28 + i * 8);
        metas[i] = {roff, rl, coff, cl};
        roff += rl;
        coff += cl;
    }
    if (roff != raw_size || coff != csize) {
        std::fprintf(stderr, "corrupt archive block table\n");
        return 1;
    }

    std::vector<uint8_t> out(raw_size);

    if (seed_len > 0 && nblocks > 1) {
        // Step 1: Decompress Block 0 (seed prefix) and capture warmed Predictor snapshot
        if (metas[0].raw_len != seed_len) { std::fprintf(stderr, "corrupt seed block\n"); return 1; }
        std::unique_ptr<Predictor> seed_pred = std::make_unique<Predictor>(out.data(), level);
        decompress_block_fresh(comp.data() + metas[0].comp_off, metas[0].comp_len,
                               out.data(), seed_len, level, seed_pred.get());

        // Step 2: Decompress Blocks 1..nblocks-1 in parallel using cloned seed_pred!
        std::atomic<uint32_t> next_blk{1};
        int nworkers = (int)std::min<uint32_t>(threads, nblocks - 1);
        std::vector<std::thread> workers;
        workers.reserve(nworkers);
        for (int w = 0; w < nworkers; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    uint32_t bi = next_blk.fetch_add(1);
                    if (bi >= nblocks) break;
                    const auto &m = metas[bi];
                    decompress_block_seeded(out.data(), seed_len,
                                            comp.data() + m.comp_off, m.comp_len,
                                            out.data() + m.raw_off, m.raw_len,
                                            *seed_pred);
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
                    const auto &m = metas[bi];
                    decompress_block_fresh(comp.data() + m.comp_off, m.comp_len,
                                           out.data() + m.raw_off, m.raw_len, level);
                }
            });
        }
        for (auto &th : workers) th.join();
    }

    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (raw_size > 0) fout.write((const char *)out.data(), (std::streamsize)raw_size);
    fout.close();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "DECOMPRESSED comp=%zu raw=%llu blocks=%u seed=%uKB threads=%d time=%.3fs (%.2f MB/s)\n",
        csize, (unsigned long long)raw_size, nblocks, seed_len / 1024u, threads,
        dt, raw_size / std::max(dt, 1e-9) / 1e6);
    return 0;
}

} // namespace cmturbo

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s c|d <in> <out> [--threads N] [--level 0|1|2] [--block-mb M] [--blocks K] [--seed-kb S] [--max-bytes B]\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::string inpath = argv[2];
    std::string outpath = argv[3];
    int threads = (int)std::thread::hardware_concurrency();
    if (threads < 1) threads = 1;
    int level = 1;
    uint64_t block_size = 0;
    uint32_t force_blocks = 0;
    uint32_t seed_kb = 0;
    uint64_t max_bytes = 0;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--level" && i + 1 < argc) level = std::atoi(argv[++i]);
        else if (a == "--block-mb" && i + 1 < argc) block_size = (uint64_t)std::atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (a == "--blocks" && i + 1 < argc) force_blocks = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--seed-kb" && i + 1 < argc) seed_kb = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--max-bytes" && i + 1 < argc) max_bytes = (uint64_t)std::atoll(argv[++i]);
    }
    if (mode == "c") return cmturbo::run_compress(inpath, outpath, threads, level, block_size, force_blocks, seed_kb, max_bytes);
    if (mode == "d") return cmturbo::run_decompress(inpath, outpath, threads);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
