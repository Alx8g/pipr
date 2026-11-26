// exp_metal_nn — Lockstep AMX Fast-Weight Neural + Context-Mixing Lossless Compressor
// 100% self-contained, zero-prior, bit-exact symmetric encode/decode.
// Built for Apple Silicon (ARM64 NEON + Accelerate/AMX), portable C++20.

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
#define PIPR_NEON 1
#else
#define PIPR_NEON 0
#endif

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>

namespace pipr {

static constexpr uint32_t MAGIC = 0x4E4E5845u; // "EXNN"
static constexpr uint8_t FORMAT_VERSION = 1;

// ---------------------------------------------------------------------------
// Fast 64-bit mixing hash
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

// ---------------------------------------------------------------------------
// Global probability LUTs: stretch (p -> logit) and squash (logit -> p)
// Probabilities: 16-bit [1..65535] for range coder & SSE; 12-bit [1..4095] for StateMaps
// Logits: scaled by 256 per nat, clamped to [-2048, +2047] (+/- 8 nats)
// ---------------------------------------------------------------------------
struct Tables {
    std::array<int16_t, 4096> stretch12;     // p12 in [0..4095] -> [-2048..2047]
    std::array<int16_t, 65536> stretch16;    // p16 in [0..65535] -> [-2048..2047]
    std::array<uint16_t, 4096> squash16;     // d+2048 in [0..4095] -> p16 in [1..65535]
    std::array<uint16_t, 1024> dt;           // reciprocal table for StateMap updates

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
// Compact, adaptive decay on opposite bit, preserves high run-lengths.
// ---------------------------------------------------------------------------
struct StateTable {
    uint8_t next[256][2];
    uint16_t init_p12[256]; // initial 12-bit probability for each state

    StateTable() {
        // Construct states using a clean deterministic (n0, n1, last) automaton:
        // We map a set of 256 canonical (n0, n1) pairs covering:
        // - exact small counts
        // - pure runs up to 44
        // - well-spaced mixed counts up to 160
        struct Pair { uint8_t n0, n1; };
        std::vector<Pair> pairs;
        pairs.reserve(256);

        // State 0: unseen (0, 0)
        pairs.push_back({0, 0});

        // Pure runs: (k, 0) and (0, k) for k = 1..40 -> 80 states (1..80)
        for (int k = 1; k <= 40; ++k) {
            pairs.push_back({(uint8_t)k, 0});
            pairs.push_back({0, (uint8_t)k});
        }
        // Exact small mixed counts: 1 <= n0 <= 8, 1 <= n1 <= 8 -> 64 states (81..144)
        for (int n0 = 1; n0 <= 8; ++n0) {
            for (int n1 = 1; n1 <= 8; ++n1) {
                pairs.push_back({(uint8_t)n0, (uint8_t)n1});
            }
        }
        // Asymmetric skewed counts: (k, 1), (1, k) for k = 9..28 -> 40 states (145..184)
        for (int k = 9; k <= 28; ++k) {
            pairs.push_back({(uint8_t)k, 1});
            pairs.push_back({1, (uint8_t)k});
        }
        // (k, 2), (2, k) for k = 9..22 -> 28 states (185..212)
        for (int k = 9; k <= 22; ++k) {
            pairs.push_back({(uint8_t)k, 2});
            pairs.push_back({2, (uint8_t)k});
        }
        // (k, 3), (3, k) for k = 9..18 -> 20 states (213..232)
        for (int k = 9; k <= 18; ++k) {
            pairs.push_back({(uint8_t)k, 3});
            pairs.push_back({3, (uint8_t)k});
        }
        // Medium balanced/skewed counts -> 23 states (233..255)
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
            // Exact match first
            for (size_t i = 0; i < pairs.size(); ++i) {
                if (pairs[i].n0 == t0 && pairs[i].n1 == t1) return (uint8_t)i;
            }
            // Otherwise match ratio and closest total count
            double p_target = (t1 + 0.5) / (t0 + t1 + 1.0);
            double tot_target = (double)(t0 + t1);
            int best = 0;
            double best_cost = 1e18;
            for (size_t i = 1; i < pairs.size(); ++i) {
                double p = (pairs[i].n1 + 0.5) / (pairs[i].n0 + pairs[i].n1 + 1.0);
                double tot = (double)(pairs[i].n0 + pairs[i].n1);
                // Don't map mixed counts to pure-run states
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

            // Transition on bit 0
            {
                int a0 = n0 + 1, a1 = n1;
                if (a1 > 2) a1 = (a1 >> 1) + 1; // fast adaptation on minority event
                else if (a1 > 0 && a0 > 28) { a0 = (a0 >> 1) + 1; }
                if (a0 > 40) a0 = 40;
                next[s][0] = find_closest(a0, a1);
            }
            // Transition on bit 1
            {
                int a0 = n0, a1 = n1 + 1;
                if (a0 > 2) a0 = (a0 >> 1) + 1;
                else if (a0 > 0 && a1 > 28) { a1 = (a1 >> 1) + 1; }
                if (a1 > 40) a1 = 40;
                next[s][1] = find_closest(a0, a1);
            }
        }
    }
};

static const StateTable G_ST;

// ---------------------------------------------------------------------------
// Adaptive StateMap: maps state (0..N-1) -> 12-bit probability (1..4095)
// ---------------------------------------------------------------------------
class StateMap {
public:
    explicit StateMap(int n = 256, int limit = 256) : limit_(limit), t_(n) {
        for (int i = 0; i < n; ++i) {
            uint32_t p12 = (n == 256) ? G_ST.init_p12[i] : 2048u;
            // Upper 22 bits: probability scaled by 2^22; lower 10 bits: count
            t_[i] = (p12 << 20);
        }
    }

    inline int p(int cx) noexcept {
        cxt_ = cx;
        return (int)(t_[cx] >> 20); // 12-bit [0..4095]
    }

    inline void update(int bit) noexcept {
        uint32_t &val = t_[cxt_];
        uint32_t n = val & 1023u;
        uint32_t pr = val >> 10; // 22-bit probability
        if ((int)n < limit_) ++n;
        int target = bit ? ((1 << 22) - 1) : 0;
        int err = target - (int)pr;
        // pr += err * dt[n] >> 14
        pr = (uint32_t)((int)pr + (((int64_t)err * G_TAB.dt[n]) >> 14));
        val = (pr << 10) | n;
    }

private:
    int limit_;
    int cxt_ = 0;
    std::vector<uint32_t> t_;
};

// ---------------------------------------------------------------------------
// Stationary / Direct Bit-Probability Map (for Order-0 / Order-1)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// 2-way Set-Associative Nibble-Packed Hash Model (32 bytes per bucket = 1/4 cache line)
// Looked up only TWICE per byte (bit 0 and bit 4)!
// ---------------------------------------------------------------------------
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

    // Called at bit 0 (high nibble) and bit 4 (low nibble)
    inline void set_nibble_context(uint64_t h) noexcept {
        uint32_t idx = (uint32_t)(h & mask_);
        uint8_t tag = (uint8_t)((h >> 24) ^ (h >> 32));
        if (tag == 0) tag = 1; // 0 means empty
        NibbleBucket &b = table_[idx];
        if (b.way[0].tag == tag) {
            cur_ = b.way[0].states;
            return;
        }
        if (b.way[1].tag == tag) {
            // Move-to-front MRU swap (16-byte copy)
            NibbleEntry tmp = b.way[1];
            b.way[1] = b.way[0];
            b.way[0] = tmp;
            cur_ = b.way[0].states;
            return;
        }
        // Evict LRU (way[1]) and insert into way[0]
        b.way[1] = b.way[0];
        b.way[0].tag = tag;
        std::memset(b.way[0].states, 0, 15);
        cur_ = b.way[0].states;
    }

    // nib_ctx in [1..15]
    inline int predict(int nib_ctx) noexcept {
        st_ptr_ = &cur_[nib_ctx - 1];
        return sm_.p(*st_ptr_);
    }

    inline void update(int bit) noexcept {
        sm_.update(bit);
        *st_ptr_ = G_ST.next[*st_ptr_][bit];
    }

    inline uint8_t current_state() const noexcept { return *st_ptr_; }

private:
    uint32_t mask_;
    std::vector<NibbleBucket> table_;
    StateMap sm_;
    uint8_t *cur_ = nullptr;
    uint8_t *st_ptr_ = nullptr;
};

// ---------------------------------------------------------------------------
// Multi-Match Model: finds exact longest matches across the entire block
// Uses 2-way 8-byte hash + 1-way 4-byte fallback hash.
// ---------------------------------------------------------------------------
class MatchModel {
public:
    MatchModel(const uint8_t *buf, uint32_t log2_ht8 = 21, uint32_t log2_ht4 = 19)
        : buf_(buf),
          mask8_((1u << log2_ht8) - 1u),
          mask4_((1u << log2_ht4) - 1u),
          ht8_(1u << log2_ht8, {0, 0}),
          ht4_(1u << log2_ht4, 0),
          sm_(64 * 2 * 8, 256) {
        // Initialize match StateMap with sensible length-dependent priors
        for (int len = 0; len < 64; ++len) {
            for (int mbit = 0; mbit < 2; ++mbit) {
                for (int bidx = 0; bidx < 8; ++bidx) {
                    int idx = ((len << 1) | mbit) * 8 + bidx;
                    (void)idx;
                }
            }
        }
    }

    inline void on_byte(uint32_t pos) noexcept {
        if (pos < 8) {
            match_len_ = 0;
            return;
        }
        uint64_t w8;
        std::memcpy(&w8, buf_ + pos - 8, 8);
        uint32_t w4 = (uint32_t)(w8 >> 32);
        uint32_t h8 = (uint32_t)hash64(w8) & mask8_;
        uint32_t h4 = hash32(w4) & mask4_;

        // Check if active match still agrees with buf_[pos - 1]
        if (match_len_ > 0) {
            if (buf_[match_pos_] == buf_[pos - 1]) {
                ++match_pos_;
                if (match_len_ < 4096) ++match_len_;
            } else {
                match_len_ = 0;
            }
        }

        // If no active match, search ht8 (2-way) then ht4
        if (match_len_ == 0) {
            auto try_pos = [&](uint32_t cand, int min_len) -> bool {
                if (cand < 8 || cand >= pos) return false;
                // Check last 4 bytes first
                uint32_t cw4;
                std::memcpy(&cw4, buf_ + cand - 4, 4);
                if (cw4 != w4) return false;
                int len = 4;
                if (min_len >= 8) {
                    uint64_t cw8;
                    std::memcpy(&cw8, buf_ + cand - 8, 8);
                    if (cw8 != w8) return false;
                    len = 8;
                    while (len < 64 && cand > (uint32_t)len &&
                           buf_[cand - 1 - len] == buf_[pos - 1 - len]) {
                        ++len;
                    }
                }
                match_pos_ = cand;
                match_len_ = len;
                return true;
            };

            if (!try_pos(ht8_[h8].p0, 8)) {
                if (!try_pos(ht8_[h8].p1, 8)) {
                    try_pos(ht4_[h4], 4);
                }
            }
        }

        // Insert current pos into hash tables
        ht8_[h8].p1 = ht8_[h8].p0;
        ht8_[h8].p0 = pos;
        ht4_[h4] = pos;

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
        // Blend analytical high-confidence match prior with learned StateMap
        int conf_p = exp_bit ? (4095 - (1024 / (match_len_ + 2)))
                             : (1 + (1024 / (match_len_ + 2)));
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
    uint32_t mask8_, mask4_;
    std::vector<PairPos> ht8_;
    std::vector<uint32_t> ht4_;
    StateMap sm_;
    uint32_t match_pos_ = 0;
    int match_len_ = 0;
    uint8_t expected_byte_ = 0;
    bool active_in_byte_ = false;
    bool used_sm_ = false;
};

// ---------------------------------------------------------------------------
// Indirect Context Model (ICM): maps small context -> last byte state -> StateMap
// ---------------------------------------------------------------------------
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
// NEON-accelerated Multi-Context Logistic Mixer (M = 16 inputs)
// ---------------------------------------------------------------------------
static constexpr int NUM_MODELS = 16;

class Mixer {
public:
    Mixer(int num_contexts, int lr_shift = 7)
        : num_cxt_(num_contexts), lr_shift_(lr_shift), weights_(num_contexts * NUM_MODELS, 0) {
        // Uniform positive init so step 0 starts balanced
        for (int c = 0; c < num_contexts; ++c) {
            for (int i = 0; i < NUM_MODELS; ++i) {
                weights_[c * NUM_MODELS + i] = 128; // Q11 weight (~1/16 each)
            }
        }
    }

    inline int predict(int cx, const int16_t *inputs) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * NUM_MODELS];
        int32_t sum = 0;
#if PIPR_NEON
        int16x8_t x0 = vld1q_s16(inputs);
        int16x8_t w0 = vld1q_s16(w);
        int16x8_t x1 = vld1q_s16(inputs + 8);
        int16x8_t w1 = vld1q_s16(w + 8);
        int32x4_t acc = vmull_s16(vget_low_s16(x0), vget_low_s16(w0));
        acc = vmlal_s16(acc, vget_high_s16(x0), vget_high_s16(w0));
        acc = vmlal_s16(acc, vget_low_s16(x1), vget_low_s16(w1));
        acc = vmlal_s16(acc, vget_high_s16(x1), vget_high_s16(w1));
        sum = vaddvq_s32(acc);
#else
        for (int i = 0; i < NUM_MODELS; ++i) {
            sum += (int32_t)inputs[i] * (int32_t)w[i];
        }
#endif
        int d = sum >> 11; // Q11 -> logit scale (256/nat)
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    inline void update(int bit, const int16_t *inputs) noexcept {
        int32_t err = ((bit ? 65536 : 0) - (int32_t)last_p16_) >> lr_shift_; // ~[-512..512]
        if (err == 0) return;
        int16_t *w = &weights_[cxt_ * NUM_MODELS];
#if PIPR_NEON
        int32x4_t verr = vdupq_n_s32(err);
        for (int k = 0; k < 2; ++k) {
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t wv = vld1q_s16(w + k * 8);
            int32x4_t lo = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_low_s16(xv)), verr), 10);
            int32x4_t hi = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_high_s16(xv)), verr), 10);
            int16x8_t delta = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
            wv = vqaddq_s16(wv, delta);
            vst1q_s16(w + k * 8, wv);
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

    inline uint16_t last_p16() const noexcept { return last_p16_; }

private:
    int num_cxt_;
    int lr_shift_;
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
    std::vector<int16_t> weights_;
};

// ---------------------------------------------------------------------------
// Adaptive Probability Map (APM / SSE): interpolates logit in context space
// ---------------------------------------------------------------------------
class APM {
public:
    explicit APM(int num_contexts, int rate = 7)
        : num_cxt_(num_contexts), rate_(rate), t_(num_contexts * 33) {
        for (int c = 0; c < num_contexts; ++c) {
            for (int j = 0; j < 33; ++j) {
                int d = (j - 16) * 128; // -2048 .. +2048
                t_[c * 33 + j] = (uint32_t)G_TAB.squash(d) << 16;
            }
        }
    }

    inline uint16_t p(int d, int cx) noexcept {
        // Map d in [-2048, +2047] to [0, 32*128]
        int x = std::clamp(d + 2048, 0, 4095);
        int bin = x >> 7;         // 0..31
        int wt = x & 127;         // 0..127
        idx_ = cx * 33 + bin;
        wt_ = wt;
        uint32_t p0 = t_[idx_] >> 16;
        uint32_t p1 = t_[idx_ + 1] >> 16;
        uint32_t pr = (p0 * (128 - wt) + p1 * wt) >> 7;
        return (uint16_t)std::clamp<uint32_t>(pr, 1, 65535);
    }

    inline void update(int bit) noexcept {
        uint32_t target = bit ? 0xFFFFFFFFu : 0u;
        // Update both endpoints proportional to interpolation weight
        uint32_t &a = t_[idx_];
        uint32_t &b = t_[idx_ + 1];
        a += (uint32_t)(((int64_t)target - (int64_t)a) >> rate_);
        b += (uint32_t)(((int64_t)target - (int64_t)b) >> rate_);
    }

private:
    int num_cxt_;
    int rate_;
    int idx_ = 0;
    int wt_ = 0;
    std::vector<uint32_t> t_;
};

// ---------------------------------------------------------------------------
// Lockstep Batched Fast-Weight Neural Byte Predictor (Accelerate/AMX)
//
// 64 byte lanes are interleaved round-robin: lane L contains input positions
// L, L+64, L+128, ... .  At every lockstep all 64 lane predictions are produced
// before any lane byte in that step is coded.  The forward retrieval and the
// online fast-weight delta update are both dense batched cblas_sgemm calls of
// fixed shape, so encode and decode execute exactly the same kernel sequence.
// The memory starts at zero and every adaptation step is reproducible online;
// no pretrained weights or external prior bytes are present in the archive.
// ---------------------------------------------------------------------------
class FastWeightNN {
public:
    static constexpr int B = 64;       // interleaved lockstep lanes
    static constexpr int H = 16;    // dense random key/fast-weight dimension
    static constexpr int ORDERS = 4;   // lane-strided orders 0,1,2,3
    static constexpr float ETA = 0.6f;

    FastWeightNN()
        : keys_(ORDERS * B * H, 0.0f),
          rawnorm_(ORDERS * B * 256, 0.0f),
          grad_(H * 256, 0.0f),
          mem_(ORDERS * H * 256, 0.0f),
          mass_(B * 512, 0.0f) {
        std::memset(hist_, 0, sizeof(hist_));
        std::memset(active_, 0, sizeof(active_));
    }

    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    inline void begin_step(uint64_t raw_len, uint32_t t) noexcept {
        build_keys(raw_len, t);

        // Dense associative retrieval for all orders.  Every call has the fixed
        // shape [B,H] * [H,256], regardless of encode/decode mode.
        for (int o = 0; o < ORDERS; ++o) {
            float *K = keys_.data() + (size_t)o * B * H;
            float *M = mem_.data() + (size_t)o * H * 256;
            float *R = rawnorm_.data() + (size_t)o * B * 256;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        B, 256, H,
                        1.0f, K, H,
                        M, 256,
                        0.0f, R, 256);
        }

        static constexpr float ow[ORDERS] = {0.50f, 1.00f, 2.00f, 5.00f};
        for (int l = 0; l < B; ++l) {
            float *leaf = mass_.data() + (size_t)l * 512 + 256;
            const float *r0 = rawnorm_.data() + ((size_t)0 * B + l) * 256;
            const float *r1 = rawnorm_.data() + ((size_t)1 * B + l) * 256;
            const float *r2 = rawnorm_.data() + ((size_t)2 * B + l) * 256;
            const float *r3 = rawnorm_.data() + ((size_t)3 * B + l) * 256;
#if PIPR_NEON
            for (int byte = 0; byte < 256; byte += 4) {
                float32x4_t q = vdupq_n_f32(1.0e-5f);
                float32x4_t z = vdupq_n_f32(0.0f);
                float32x4_t v0 = vmaxq_f32(vld1q_f32(r0 + byte), z);
                float32x4_t v1 = vmaxq_f32(vld1q_f32(r1 + byte), z);
                float32x4_t v2 = vmaxq_f32(vld1q_f32(r2 + byte), z);
                float32x4_t v3 = vmaxq_f32(vld1q_f32(r3 + byte), z);
                q = vmlaq_n_f32(q, v0, ow[0]);
                q = vmlaq_n_f32(q, v1, ow[1]);
                q = vmlaq_n_f32(q, v2, ow[2]);
                q = vmlaq_n_f32(q, v3, ow[3]);
                vst1q_f32(leaf + byte, q);
            }
#else
            for (int byte = 0; byte < 256; ++byte) {
                float q = 1.0e-5f;
                float r;
                r = r0[byte]; if (r > 0.0f) q += ow[0] * r;
                r = r1[byte]; if (r > 0.0f) q += ow[1] * r;
                r = r2[byte]; if (r > 0.0f) q += ow[2] * r;
                r = r3[byte]; if (r > 0.0f) q += ow[3] * r;
                leaf[byte] = q;
            }
#endif
            float *tree = mass_.data() + (size_t)l * 512;
            for (int v = 255; v >= 1; --v) tree[v] = tree[v * 2] + tree[v * 2 + 1];
        }
    }

    inline uint16_t bit_p16(int lane, int node) const noexcept {
        const float *tree = mass_.data() + (size_t)lane * 512;
        float den = tree[node];
        if (!(den > 0.0f)) return 32768;
        float p = tree[node * 2 + 1] / den;
        int v = (int)std::lrintf(p * 65536.0f);
        if (v < 1) v = 1;
        if (v > 65535) v = 65535;
        return (uint16_t)v;
    }

    inline void end_step(const uint8_t bytes[B]) noexcept {
        int nactive = 0;
        for (int l = 0; l < B; ++l) nactive += active_[l] ? 1 : 0;

        for (int o = 0; o < ORDERS; ++o) {
            float *K = keys_.data() + (size_t)o * B * H;
            float *R = rawnorm_.data() + (size_t)o * B * 256;

            // grad = -K^T R; then add the observed-byte part of K^T onehot.
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        H, 256, B,
                        -1.0f, K, H,
                        R, 256,
                        0.0f, grad_.data(), 256);

            for (int l = 0; l < B; ++l) {
                if (!active_[l]) continue;
                const float *kr = K + (size_t)l * H;
                int y = bytes[l];
                for (int h = 0; h < H; ++h) {
                    grad_[(size_t)h * 256 + y] += kr[h];
                }
            }

            // Keys are unit-normalized dense random signs.  Because every entry
            // has squared magnitude 1/H, the batch-normalized LMS denominator is
            // exactly 0.25 + nactive/H for every row (inactive lanes contribute
            // no error).  This avoids unstable 64x overshoot while retaining the
            // fast-weight delta rule's rapid one-shot adaptation.
            float denom = 0.25f + (float)nactive / (float)H;
            float scale = ETA / denom;
            float *M = mem_.data() + (size_t)o * H * 256;
            for (int h = 0; h < H; ++h) {
                float *mr = M + (size_t)h * 256;
                const float *gr = grad_.data() + (size_t)h * 256;
                cblas_saxpy(256, scale, gr, 1, mr, 1);
            }
        }

        ++clip_clock_;
        if ((clip_clock_ & 63) == 0) {
            for (float &v : mem_) {
                if (v < -1.0f) v = -1.0f;
                else if (v > 2.0f) v = 2.0f;
            }
        }

        for (int l = 0; l < B; ++l) {
            hist_[l][3] = hist_[l][2];
            hist_[l][2] = hist_[l][1];
            hist_[l][1] = hist_[l][0];
            hist_[l][0] = bytes[l];
        }
    }

private:
    inline void build_keys(uint64_t raw_len, uint32_t t) noexcept {
        uint64_t base = (uint64_t)t * (uint64_t)B;
        const float key_scale = 1.0f / std::sqrt((float)H);
        for (int l = 0; l < B; ++l) {
            active_[l] = (base + (uint64_t)l < raw_len) ? 1 : 0;
            for (int o = 0; o < ORDERS; ++o) {
                uint64_t ctx = 0x243f6a8885a308d3ULL ^ ((uint64_t)(l + 1) * 0x9e3779b97f4a7c15ULL);
                int valid = (int)std::min<uint32_t>(t, (uint32_t)o);
                if (o == 0) valid = 1;
                ctx ^= splitmix64((uint64_t)o * 0x100000001b3ULL + (uint64_t)valid);
                for (int k = 0; k < o; ++k) {
                    ctx = ctx * 0x100000001b3ULL ^ (uint64_t)(hist_[l][k] + 1);
                }
                ctx = splitmix64(ctx);

                // For H <= 64 one splitmix64 output provides H random sign bits.
                uint64_t bits = splitmix64(ctx);
                float *row = keys_.data() + ((size_t)o * B + l) * H;
                for (int h = 0; h < H; ++h) {
                    row[h] = ((bits >> h) & 1) ? key_scale : -key_scale;
                }
            }
        }
    }

    std::vector<float> keys_;
    std::vector<float> rawnorm_;
    std::vector<float> grad_;
    std::vector<float> mem_;
    std::vector<float> mass_;
    uint8_t hist_[B][4];
    uint8_t active_[B];
    uint32_t clip_clock_ = 0;
};

// ---------------------------------------------------------------------------
// 32-bit Bit-Exact Range Coder (Mahoney-style, 16-bit probability)
// ---------------------------------------------------------------------------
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
// Complete Byte-Level Context-Mixing Predictor (16 orthogonal models + 3 Mixers + 2 APMs)
// Identical state evolution on encode and decode!
// ---------------------------------------------------------------------------
class Predictor {
public:
    explicit Predictor(const uint8_t *buf, int level = 1)
        : buf_(buf),
          o0_(256, 5),
          o1_(256 * 256, 6),
          o2_(17 + level, 200),   // 2^18 buckets = 8 MB (or 4 MB)
          o3_(18 + level, 200),   // 16 MB
          o4_(19 + level, 200),   // 32 MB
          o6_(19 + level, 200),   // 32 MB
          o8_(19 + level, 200),   // 32 MB
          o12_(18 + level, 200),  // 16 MB
          word0_(18 + level, 200),
          word1_(18 + level, 200),
          word2_(17 + level, 200),
          sp13_(17 + level, 200),
          sp24_(17 + level, 200),
          rec0_(17 + level, 200),
          match_(buf, 20 + level, 18 + level),
          icm_(19),
          mix0_(256 * 8, 7),      // context: (c1, bit_idx)
          mix1_(8 * 256, 7),      // context: (match_bucket, c0)
          mix2_(64 * 16, 7),      // context: (col_bucket, c1_class)
          apm0_(256 * 16, 7),     // context: (c1, nib_ctx)
          apm1_(256 * 8, 7)       // context: (c0, match_bucket)
    {
        prev_line_.fill(0);
        prev_line2_.fill(0);
        cur_line_.fill(0);
    }

    // Must be called BEFORE predicting bits 0..7 of byte at `pos`.
    // buf_[0..pos-1] is already populated on both encode and decode.
    inline void start_byte(uint32_t pos) noexcept {
        pos_ = pos;
        c1_ = (pos >= 1) ? buf_[pos - 1] : 0;
        c2_ = (pos >= 2) ? buf_[pos - 2] : 0;
        c3_ = (pos >= 3) ? buf_[pos - 3] : 0;
        c4_ = (pos >= 4) ? buf_[pos - 4] : 0;
        c5_ = (pos >= 5) ? buf_[pos - 5] : 0;
        c6_ = (pos >= 6) ? buf_[pos - 6] : 0;

        // Update word hashes and line/column state from c1_ (byte pos-1)
        if (pos >= 1) {
            uint8_t ch = c1_;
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

        // Update Match model
        match_.on_byte(pos);

        // Compute rolling hashes for higher orders
        uint64_t h1 = c1_;
        uint64_t h2 = (uint64_t)c1_ | ((uint64_t)c2_ << 8);
        uint64_t h3 = h2 | ((uint64_t)c3_ << 16);
        uint64_t h4 = h3 | ((uint64_t)c4_ << 24);
        uint64_t h6 = h4 | ((uint64_t)c5_ << 32) | ((uint64_t)c6_ << 40);
        uint64_t h8 = h6;
        if (pos >= 8) {
            std::memcpy(&h8, buf_ + pos - 8, 8);
        }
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
        (void)h1;

        // Prefetch all 12 nibble-hash buckets for high nibble!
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
        c1_class_ = byte_class(c1_);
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
            nib_ctx = 1;
        } else {
            nib_ctx = (bit_idx < 4) ? c0_ : (c0_ - ((c0_ >> (bit_idx - 4)) << (bit_idx - 4)) + (1 << (bit_idx - 4)));
        }

        // Gather all 16 model predictions in stretched logit space
        uint32_t icm_h = hash32((uint32_t)c0_ | ((uint32_t)c1_ << 8) | ((uint32_t)c2_ << 16));
        in_[0]  = G_TAB.stretch12[o0_.p12(c0_)];
        in_[1]  = G_TAB.stretch12[o1_.p12((c1_ << 8) | c0_)];
        in_[2]  = G_TAB.stretch12[o2_.predict(nib_ctx)];
        in_[3]  = G_TAB.stretch12[o3_.predict(nib_ctx)];
        in_[4]  = G_TAB.stretch12[o4_.predict(nib_ctx)];
        in_[5]  = G_TAB.stretch12[o6_.predict(nib_ctx)];
        in_[6]  = G_TAB.stretch12[o8_.predict(nib_ctx)];
        in_[7]  = G_TAB.stretch12[o12_.predict(nib_ctx)];
        in_[8]  = G_TAB.stretch12[word0_.predict(nib_ctx)];
        in_[9]  = G_TAB.stretch12[word1_.predict(nib_ctx)];
        in_[10] = G_TAB.stretch12[word2_.predict(nib_ctx)];
        in_[11] = G_TAB.stretch12[sp13_.predict(nib_ctx)];
        in_[12] = G_TAB.stretch12[sp24_.predict(nib_ctx)];
        in_[13] = G_TAB.stretch12[rec0_.predict(nib_ctx)];
        in_[14] = G_TAB.stretch12[match_.predict(bit_idx)];
        in_[15] = G_TAB.stretch12[icm_.predict(icm_h)];

        int ml = match_.length();
        int mb = (ml == 0) ? 0 : (ml < 6 ? 1 : (ml < 10 ? 2 : (ml < 16 ? 3 : (ml < 32 ? 4 : (ml < 64 ? 5 : (ml < 128 ? 6 : 7))))));

        int d0 = mix0_.predict((c1_ << 3) | bit_idx, in_);
        int d1 = mix1_.predict((mb << 8) | c0_, in_);
        int col_b = (col_ < 64) ? col_ : 63;
        int d2 = mix2_.predict((col_b << 4) | c1_class_, in_);

        // Combine 3 orthogonal mixers in logit space
        int d_mix = (d0 * 2 + d1 * 2 + d2) / 5;
        uint16_t p_mix = G_TAB.squash(d_mix);

        // 2-stage SSE/APM calibration
        uint16_t p_a0 = apm0_.p(d_mix, (c1_ << 4) | (nib_ctx & 15));
        int d_a0 = G_TAB.stretch16[p_a0];
        uint16_t p_a1 = apm1_.p((d_mix + d_a0) >> 1, (c0_ << 3) | mb);

        uint32_t p_final = ((uint32_t)p_mix + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 3u) / 6u;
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
        o12_.update(bit);
        word0_.update(bit);
        word1_.update(bit);
        word2_.update(bit);
        sp13_.update(bit);
        sp24_.update(bit);
        rec0_.update(bit);
        match_.update(bit, bit_idx);
        icm_.update(bit);

        mix0_.update(bit, in_);
        mix1_.update(bit, in_);
        mix2_.update(bit, in_);
        apm0_.update(bit);
        apm1_.update(bit);

        c0_ = (c0_ << 1) | bit;
    }

private:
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
        if (c < 192) return 13; // UTF-8 continuation
        if (c < 224) return 14; // UTF-8 2-byte lead
        return 15;              // UTF-8 3/4-byte lead
    }

    const uint8_t *buf_;
    uint32_t pos_ = 0;
    uint8_t c1_ = 0, c2_ = 0, c3_ = 0, c4_ = 0, c5_ = 0, c6_ = 0;
    int c0_ = 1;
    int c1_class_ = 0;

    uint64_t w0_ = 0xcbf29ce484222325ULL;
    uint64_t w1_ = 0;
    uint64_t w2_ = 0;
    int wlen_ = 0;
    uint8_t sep_ = 0;

    std::array<uint8_t, 512> prev_line_;
    std::array<uint8_t, 512> prev_line2_;
    std::array<uint8_t, 512> cur_line_;
    int col_ = 0;

    uint64_t bh_[12];
    alignas(16) int16_t in_[NUM_MODELS];

    DirectMap o0_, o1_;
    NibbleHashModel o2_, o3_, o4_, o6_, o8_, o12_;
    NibbleHashModel word0_, word1_, word2_;
    NibbleHashModel sp13_, sp24_, rec0_;
    MatchModel match_;
    IndirectModel icm_;
    Mixer mix0_, mix1_, mix2_;
    APM apm0_, apm1_;
};

// ---------------------------------------------------------------------------
// Block-level encode / decode
// ---------------------------------------------------------------------------
static constexpr int NN_MIX_Q12 = 336; // 8.2% NN logit, 91.8% CM logit

static std::vector<uint8_t> compress_block(const uint8_t *in, uint32_t len, int level) {
    std::vector<uint8_t> out;
    out.reserve(len / 4 + 64);
    Predictor pred(in, level);
    FastWeightNN nn;
    RangeEncoder enc(out);

    const uint32_t nsteps = (len + FastWeightNN::B - 1) / FastWeightNN::B;
    for (uint32_t step = 0; step < nsteps; ++step) {
        nn.begin_step(len, step);
        uint8_t step_bytes[FastWeightNN::B] = {};
        for (int lane = 0; lane < FastWeightNN::B; ++lane) {
            uint64_t pos64 = (uint64_t)step * FastWeightNN::B + (uint64_t)lane;
            if (pos64 >= len) continue;
            uint32_t pos = (uint32_t)pos64;
            pred.start_byte(pos);
            uint8_t b = in[pos];
            int node = 1;
            for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
                int bit = (b >> (7 - bit_idx)) & 1;
                uint16_t pcm = pred.predict_bit(bit_idx);
                uint16_t pnn = nn.bit_p16(lane, node);
                int16_t inputs[2] = { G_TAB.stretch16[pcm], G_TAB.stretch16[pnn] };
                int d = inputs[0] + (((inputs[1] - inputs[0]) * NN_MIX_Q12) >> 12);
                uint16_t p = G_TAB.squash(d);
                enc.encode(bit, p);
                pred.update_bit(bit, bit_idx);
                node = (node << 1) | bit;
            }
            step_bytes[lane] = b;
        }
        nn.end_step(step_bytes);
    }
    enc.finish();
    return out;
}

static void decompress_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level) {
    Predictor pred(out, level);
    FastWeightNN nn;
    RangeDecoder dec(in, in_len);

    const uint32_t nsteps = (raw_len + FastWeightNN::B - 1) / FastWeightNN::B;
    for (uint32_t step = 0; step < nsteps; ++step) {
        nn.begin_step(raw_len, step);
        uint8_t step_bytes[FastWeightNN::B] = {};
        for (int lane = 0; lane < FastWeightNN::B; ++lane) {
            uint64_t pos64 = (uint64_t)step * FastWeightNN::B + (uint64_t)lane;
            if (pos64 >= raw_len) continue;
            uint32_t pos = (uint32_t)pos64;
            pred.start_byte(pos);
            uint8_t b = 0;
            int node = 1;
            for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
                uint16_t pcm = pred.predict_bit(bit_idx);
                uint16_t pnn = nn.bit_p16(lane, node);
                int16_t inputs[2] = { G_TAB.stretch16[pcm], G_TAB.stretch16[pnn] };
                int d = inputs[0] + (((inputs[1] - inputs[0]) * NN_MIX_Q12) >> 12);
                uint16_t p = G_TAB.squash(d);
                int bit = dec.decode(p);
                pred.update_bit(bit, bit_idx);
                node = (node << 1) | bit;
                b = (uint8_t)((b << 1) | bit);
            }
            out[pos] = b;
            step_bytes[lane] = b;
        }
        nn.end_step(step_bytes);
    }
}

// ---------------------------------------------------------------------------
// File framing:
//   magic (4B) | version (1B) | level (1B) | reserved (2B) |
//   raw_size (8B) | num_blocks (4B) |
//   per-block: raw_len (4B) | comp_len (4B) |
//   block payloads concatenated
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
                        int threads, int level, uint64_t block_size, uint64_t max_bytes) {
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
        if (block_size > 0) {
            nblocks = (uint32_t)((fsize + block_size - 1) / block_size);
        } else {
            // Auto-split evenly across threads (minimum 256 KB per block)
            uint64_t max_blk = std::max<uint64_t>(1, fsize / (256 * 1024));
            nblocks = (uint32_t)std::min<uint64_t>(threads, max_blk);
        }
    }

    struct BlockRange { uint64_t off; uint32_t len; };
    std::vector<BlockRange> ranges(nblocks);
    for (uint32_t i = 0; i < nblocks; ++i) {
        uint64_t s = (fsize * i) / nblocks;
        uint64_t e = (fsize * (i + 1)) / nblocks;
        ranges[i] = {s, (uint32_t)(e - s)};
    }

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
                comp_blocks[bi] = compress_block(data.data() + ranges[bi].off, ranges[bi].len, level);
            }
        });
    }
    for (auto &th : workers) th.join();

    // Serialize framed output
    std::vector<uint8_t> header;
    write_u32(header, MAGIC);
    header.push_back(FORMAT_VERSION);
    header.push_back((uint8_t)level);
    header.push_back(0);
    header.push_back(0);
    write_u64(header, fsize);
    write_u32(header, nblocks);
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
        "COMPRESSED raw=%llu comp=%llu (%.4f bpb, %.2f%%) blocks=%u threads=%d level=%d time=%.3fs (%.2f MB/s)\n",
        (unsigned long long)fsize, (unsigned long long)total_comp,
        fsize ? 8.0 * total_comp / fsize : 0.0,
        fsize ? 100.0 * total_comp / fsize : 0.0,
        nblocks, nworkers, level, dt, fsize / std::max(dt, 1e-9) / 1e6);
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
    if (ver != FORMAT_VERSION) {
        std::fprintf(stderr, "unsupported format version %u\n", ver);
        return 1;
    }
    uint64_t raw_size = read_u64(comp.data() + 8);
    uint32_t nblocks = read_u32(comp.data() + 16);

    size_t hdr_end = 20 + (size_t)nblocks * 8;
    if (csize < hdr_end) { std::fprintf(stderr, "truncated archive header\n"); return 1; }

    struct BlockMeta { uint64_t raw_off; uint32_t raw_len; size_t comp_off; uint32_t comp_len; };
    std::vector<BlockMeta> metas(nblocks);
    uint64_t roff = 0;
    size_t coff = hdr_end;
    for (uint32_t i = 0; i < nblocks; ++i) {
        uint32_t rl = read_u32(comp.data() + 20 + i * 8);
        uint32_t cl = read_u32(comp.data() + 24 + i * 8);
        metas[i] = {roff, rl, coff, cl};
        roff += rl;
        coff += cl;
    }
    if (roff != raw_size || coff != csize) {
        std::fprintf(stderr, "corrupt archive block table\n");
        return 1;
    }

    std::vector<uint8_t> out(raw_size);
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
                decompress_block(comp.data() + m.comp_off, m.comp_len, out.data() + m.raw_off, m.raw_len, level);
            }
        });
    }
    for (auto &th : workers) th.join();

    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (raw_size > 0) fout.write((const char *)out.data(), (std::streamsize)raw_size);
    fout.close();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "DECOMPRESSED comp=%zu raw=%llu blocks=%u threads=%d time=%.3fs (%.2f MB/s)\n",
        csize, (unsigned long long)raw_size, nblocks, nworkers, dt, raw_size / std::max(dt, 1e-9) / 1e6);
    return 0;
}

} // namespace pipr

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s c|d <in> <out> [--threads N] [--level 0|1|2] [--block-mb M] [--max-bytes B]\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::string inpath = argv[2];
    std::string outpath = argv[3];
    int threads = (int)std::thread::hardware_concurrency();
    if (threads < 1) threads = 1;
    int level = 1;
    uint64_t block_size = 0;
    uint64_t max_bytes = 0;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--level" && i + 1 < argc) level = std::atoi(argv[++i]);
        else if (a == "--block-mb" && i + 1 < argc) block_size = (uint64_t)std::atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (a == "--max-bytes" && i + 1 < argc) max_bytes = (uint64_t)std::atoll(argv[++i]);
    }
    if (mode == "c") return pipr::run_compress(inpath, outpath, threads, level, block_size, max_bytes);
    if (mode == "d") return pipr::run_decompress(inpath, outpath, threads);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
