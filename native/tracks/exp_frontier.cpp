// pipr v2 Frontier R&D Track 7:
//   1. Confidence-Gated Dual-Path Conditional Compute (100% deterministic & bit-exact)
//   2. Online Delta-Rule Fast-Weight Associative Memory (Linear-Time TTT inside CM)
// 100% self-contained, general-purpose, zero external priors, bit-exact symmetric encode/decode.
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
#include <string>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PIPR_NEON 1
#else
#define PIPR_NEON 0
#endif

namespace pipr {

static constexpr uint32_t MAGIC = 0x46504950u; // "PIPF"
static constexpr uint8_t FORMAT_VERSION = 3;

struct Config {
    int level = 1;
    int fast_thresh = 0;          // 0 = off, else match_len >= fast_thresh eligible for Fast Path
    int fw_mode = 0;              // 0 = off, 1 = Linear Delta-Rule (D=64), 2 = 2L Latent Delta-Rule (H=32), 3 = Dual-Timescale Latent Delta-Rule
    int meta_mixer = 0;           // 0 = baseline (2*d0+2*d1+d2)/5, 1 = learned Stage-2 Meta-Mixer
    int gate_mode = 1;            // 0 = pure length gate (ml >= T), 1 = Confidence-Gated Tier-0 Scout (ht8 2-way + L1 Scout4 + online P_cont)
    float conf_thresh = 0.90f;    // Confidence gate threshold for gate_mode=1 (in [0, 1))
    float surprise_thresh = 0.0f; // nats; skip Delta-Rule update if -log(p(y)) <= surprise_thresh
    float fw_lr = 0.0f;           // 0 = mode default
    float fw_decay = 0.0f;        // 0 = mode default
};

struct BlockStats {
    uint64_t total_bytes = 0;
    uint64_t fast_start_bytes = 0;
    uint64_t fast_full_bytes = 0;
    uint64_t fast_bits = 0;
    uint64_t total_bits = 0;
    uint64_t fw_fwd = 0;
    uint64_t fw_upd = 0;
    double fw_loss_bits = 0.0;
};

// ---------------------------------------------------------------------------
// Fast 64-bit / 32-bit mixing hashes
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
// Global probability LUTs + log1p LUT
// ---------------------------------------------------------------------------
struct Tables {
    std::array<int16_t, 4096> stretch12;
    std::array<int16_t, 65536> stretch16;
    std::array<uint16_t, 4096> squash16;
    std::array<uint16_t, 1024> dt;
    std::array<float, 1024> log1p_lut;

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
            log1p_lut[i] = std::log1pf((float)i);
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
                else if (a1 > 0 && a0 > 28) { a0 = (a0 >> 1) + 1; }
                if (a0 > 40) a0 = 40;
                next[s][0] = find_closest(a0, a1);
            }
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
// Adaptive StateMap
// ---------------------------------------------------------------------------
class StateMap {
public:
    explicit StateMap(int n = 256, int limit = 256) : limit_(limit), t_(n) {
        for (int i = 0; i < n; ++i) {
            uint32_t p12 = (n == 256) ? G_ST.init_p12[i] : 2048u;
            t_[i] = (p12 << 20);
        }
    }

    inline void set_init(int cx, uint32_t p12) noexcept {
        t_[cx] = (std::clamp<uint32_t>(p12, 1, 4095) << 20);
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

// ---------------------------------------------------------------------------
// Stationary / Direct Bit-Probability Map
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
// 2-way Set-Associative Nibble-Packed Hash Model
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
// Multi-Match Model + Zero-Overhead 2-Way Branch Conflict Detection
// ---------------------------------------------------------------------------
class MatchModel {
public:
    MatchModel(const uint8_t *buf, uint32_t log2_ht8 = 21, uint32_t log2_ht4 = 19)
        : buf_(buf),
          mask8_((1u << log2_ht8) - 1u),
          mask4_((1u << log2_ht4) - 1u),
          ht8_(1u << log2_ht8, {0, 0}),
          ht4_(1u << log2_ht4, 0),
          sm_(64 * 2 * 8, 256) {}

    inline void on_byte(uint32_t pos) noexcept {
        ht8_state_ = 0; // 0 = no 2nd 8B match, 1 = 2nd 8B match CONFLICTS, 2 = 2nd 8B match CONFIRMS
        if (pos < 8) {
            match_len_ = 0;
            active_in_byte_ = false;
            return;
        }
        uint64_t w8;
        std::memcpy(&w8, buf_ + pos - 8, 8);
        uint32_t w4 = (uint32_t)(w8 >> 32);
        uint32_t h8 = (uint32_t)hash64(w8) & mask8_;
        uint32_t h4 = hash32(w4) & mask4_;

        PairPos prev_ht8 = ht8_[h8];

        if (match_len_ > 0) {
            if (buf_[match_pos_] == buf_[pos - 1]) {
                ++match_pos_;
                if (match_len_ < 4096) ++match_len_;
            } else {
                match_len_ = 0;
            }
        }

        if (match_len_ == 0) {
            auto try_pos = [&](uint32_t cand, int min_len) -> bool {
                if (cand < 8 || cand >= pos) return false;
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

            if (!try_pos(prev_ht8.p0, 8)) {
                if (!try_pos(prev_ht8.p1, 8)) {
                    try_pos(ht4_[h4], 4);
                }
            }
        }

        ht8_[h8].p1 = prev_ht8.p0;
        ht8_[h8].p0 = pos;
        ht4_[h4] = pos;

        expected_byte_ = (match_len_ > 0) ? buf_[match_pos_] : 0;
        active_in_byte_ = (match_len_ > 0);

        // Zero-extra-hash 2-way conflict / confirmation check using already-loaded prev_ht8!
        if (match_len_ >= 4) {
            uint32_t alt = (prev_ht8.p0 != match_pos_) ? prev_ht8.p0 : prev_ht8.p1;
            if (alt >= 8 && alt < pos && alt != match_pos_) {
                uint64_t cw8;
                std::memcpy(&cw8, buf_ + alt - 8, 8);
                if (cw8 == w8) {
                    ht8_state_ = (buf_[alt] == expected_byte_) ? 2 : 1;
                }
            }
        }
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
    inline bool active() const noexcept { return active_in_byte_ && match_len_ > 0; }
    inline uint8_t expected_byte() const noexcept { return expected_byte_; }
    inline int ht8_state() const noexcept { return ht8_state_; }

private:
    struct PairPos { uint32_t p0, p1; };
    const uint8_t *buf_;
    uint32_t mask8_, mask4_;
    std::vector<PairPos> ht8_;
    std::vector<uint32_t> ht4_;
    StateMap sm_;
    uint32_t match_pos_ = 0;
    int match_len_ = 0;
    int ht8_state_ = 0;
    uint8_t expected_byte_ = 0;
    bool active_in_byte_ = false;
    bool used_sm_ = false;
};

// ---------------------------------------------------------------------------
// 64 KB L1-Resident Tier-0 Order-4 Deterministic Byte Scout + Online P_cont Gate
// ---------------------------------------------------------------------------
class Tier0Scout {
public:
    static constexpr uint32_t MASK4 = 32767u; // 32K * 2B = 64 KB L1D!

    Tier0Scout() : t4_(MASK4 + 1, {0, 0}) {
        // Initialize online match-continuation probability table (128 contexts = 256B L1!)
        // Index: (ml_bin(8) << 4) | (scout_state(4) << 2) | ht8_state(3)
        const double ml_mid[8] = {2.0, 4.5, 6.5, 9.5, 13.5, 19.5, 35.0, 80.0};
        for (int mlb = 0; mlb < 8; ++mlb) {
            for (int sc = 0; sc < 4; ++sc) {
                for (int h8 = 0; h8 < 4; ++h8) {
                    double p = 1.0 - 1.0 / (ml_mid[mlb] + 1.5);
                    if (sc == 3) p = std::min(0.995, p + 0.05);
                    else if (sc == 2) p = std::min(0.99, p + 0.02);
                    else if (sc == 0) p = std::max(0.50, p - 0.12);
                    else if (sc == 1) p = std::max(0.55, p - 0.08);
                    if (h8 == 1) p = std::max(0.40, p - 0.25); // 8B branch conflict!
                    else if (h8 == 2) p = std::min(0.998, p + 0.06); // 8B confirmed!
                    cont_prob_[(mlb << 4) | (sc << 2) | h8] = (uint16_t)std::clamp<int>((int)(p * 65535.0), 1, 65535);
                }
            }
        }
    }

    // Query at start_byte in ~3 ns (1 L1 read)
    inline void query(uint32_t w4, int ml, uint8_t exp_byte, int ht8_state) noexcept {
        idx4_ = hash32(w4) & MASK4;
        const Entry &e = t4_[idx4_];
        int sc = 0;
        if (e.flags != 0 && e.last_byte == exp_byte) {
            bool conflicted = (e.flags & 0x80) != 0;
            int streak = e.flags & 0x7F;
            if (!conflicted) sc = (streak >= 2) ? 3 : 2;
            else sc = 1;
        }
        scout_state_ = sc;
        int mlb = (ml < 4) ? 0 : (ml < 6 ? 1 : (ml < 8 ? 2 : (ml < 12 ? 3 : (ml < 16 ? 4 : (ml < 24 ? 5 : (ml < 48 ? 6 : 7))))));
        ml_bin_ = mlb;
        gate_cx_ = (mlb << 4) | (sc << 2) | (ht8_state & 3);
        had_match_ = (ml >= 4);
        exp_byte_ = exp_byte;
    }

    inline float p_continue() const noexcept {
        return cont_prob_[gate_cx_] * (1.0f / 65535.0f);
    }
    inline int scout_state() const noexcept { return scout_state_; }
    inline int ml_bin() const noexcept { return ml_bin_; }
    inline int gate_cx() const noexcept { return gate_cx_; }

    // Update at end_byte in ~2 ns (1 L1 write)
    inline void update(uint8_t y) noexcept {
        Entry &e = t4_[idx4_];
        if (e.flags == 0) {
            e.last_byte = y;
            e.flags = 1;
        } else if (e.last_byte == y) {
            if ((e.flags & 0x7F) < 127) ++e.flags;
        } else {
            e.last_byte = y;
            e.flags = 0x81; // conflicted + streak 1
        }

        if (had_match_) {
            uint16_t &pr = cont_prob_[gate_cx_];
            if (y == exp_byte_) {
                pr += (uint16_t)((65535u - pr) >> 5);
            } else {
                pr -= (uint16_t)(pr >> 5);
            }
        }
    }

private:
    struct Entry { uint8_t last_byte; uint8_t flags; };
    std::vector<Entry> t4_;
    uint16_t cont_prob_[128];
    uint32_t idx4_ = 0;
    int scout_state_ = 0;
    int ml_bin_ = 0;
    int gate_cx_ = 0;
    bool had_match_ = false;
    uint8_t exp_byte_ = 0;
};

// ---------------------------------------------------------------------------
// Indirect Context Model (ICM)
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
// NEON-accelerated Multi-Context Logistic Mixer (templated M = 8, 16, 24)
// ---------------------------------------------------------------------------
template <int M>
class MixerN {
public:
    MixerN(int num_contexts, int lr_shift = 7, int init_w = 128)
        : num_cxt_(num_contexts), lr_shift_(lr_shift), weights_(num_contexts * M, (int16_t)init_w) {}

    inline void init_pattern(const int16_t *pat) {
        for (int c = 0; c < num_cxt_; ++c) {
            std::memcpy(&weights_[c * M], pat, M * sizeof(int16_t));
        }
    }

    inline int predict(int cx, const int16_t *inputs) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * M];
        int32_t sum = 0;
#if PIPR_NEON
        int32x4_t acc = vdupq_n_s32(0);
        for (int k = 0; k < M; k += 8) {
            int16x8_t xv = vld1q_s16(inputs + k);
            int16x8_t wv = vld1q_s16(w + k);
            acc = vmlal_s16(acc, vget_low_s16(xv), vget_low_s16(wv));
            acc = vmlal_s16(acc, vget_high_s16(xv), vget_high_s16(wv));
        }
        sum = vaddvq_s32(acc);
#else
        for (int i = 0; i < M; ++i) {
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
        int16_t *w = &weights_[cxt_ * M];
#if PIPR_NEON
        int32x4_t verr = vdupq_n_s32(err);
        for (int k = 0; k < M; k += 8) {
            int16x8_t xv = vld1q_s16(inputs + k);
            int16x8_t wv = vld1q_s16(w + k);
            int32x4_t lo = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_low_s16(xv)), verr), 10);
            int32x4_t hi = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_high_s16(xv)), verr), 10);
            int16x8_t delta = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
            wv = vqaddq_s16(wv, delta);
            vst1q_s16(w + k, wv);
        }
#else
        for (int i = 0; i < M; ++i) {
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

// Tiny L1-resident 4-input Fast-Path Mixer (128 contexts = 1 KB!)
class FastMixer4 {
public:
    FastMixer4(int num_contexts, int lr_shift = 7)
        : lr_shift_(lr_shift), weights_(num_contexts * 4) {
        for (int c = 0; c < num_contexts; ++c) {
            weights_[c * 4 + 0] = 1400; // Scout-calibrated Match SM
            weights_[c * 4 + 1] = 512;  // Base Match
            weights_[c * 4 + 2] = 128;  // Order-1
            weights_[c * 4 + 3] = 128;  // Fast Order-2
        }
    }

    inline int predict(int cx, const int16_t *in) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * 4];
        int32_t sum = (int32_t)in[0] * w[0] + (int32_t)in[1] * w[1]
                    + (int32_t)in[2] * w[2] + (int32_t)in[3] * w[3];
        int d = sum >> 11;
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    inline void update(int bit, const int16_t *in) noexcept {
        int32_t err = ((bit ? 65536 : 0) - (int32_t)last_p16_) >> lr_shift_;
        if (err == 0) return;
        int16_t *w = &weights_[cxt_ * 4];
        for (int i = 0; i < 4; ++i) {
            int32_t delta = ((int32_t)in[i] * err) >> 10;
            int32_t nw = (int32_t)w[i] + delta;
            if (nw < -32768) nw = -32768;
            if (nw > 32767) nw = 32767;
            w[i] = (int16_t)nw;
        }
    }

    inline uint16_t last_p16() const noexcept { return last_p16_; }

private:
    int lr_shift_;
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
    std::vector<int16_t> weights_;
};

// ---------------------------------------------------------------------------
// Adaptive Probability Map (APM / SSE)
// ---------------------------------------------------------------------------
class APM {
public:
    explicit APM(int num_contexts, int rate = 7)
        : rate_(rate), t_(num_contexts * 33) {
        for (int c = 0; c < num_contexts; ++c) {
            for (int j = 0; j < 33; ++j) {
                int d = (j - 16) * 128;
                t_[c * 33 + j] = (uint32_t)G_TAB.squash(d) << 16;
            }
        }
    }

    inline uint16_t p(int d, int cx) noexcept {
        int x = std::clamp(d + 2048, 0, 4095);
        int bin = x >> 7;
        int wt = x & 127;
        idx_ = cx * 33 + bin;
        wt_ = wt;
        uint32_t p0 = t_[idx_] >> 16;
        uint32_t p1 = t_[idx_ + 1] >> 16;
        uint32_t pr = (p0 * (128 - wt) + p1 * wt) >> 7;
        return (uint16_t)std::clamp<uint32_t>(pr, 1, 65535);
    }

    inline void update(int bit) noexcept {
        uint32_t target = bit ? 0xFFFFFFFFu : 0u;
        uint32_t &a = t_[idx_];
        uint32_t &b = t_[idx_ + 1];
        a += (uint32_t)(((int64_t)target - (int64_t)a) >> rate_);
        b += (uint32_t)(((int64_t)target - (int64_t)b) >> rate_);
    }

private:
    int rate_;
    int idx_ = 0;
    int wt_ = 0;
    std::vector<uint32_t> t_;
};

// ---------------------------------------------------------------------------
// Deterministic Fast NEON FP32 exp(x) + Exact 255-Node Prefix-Sum Tree
// ---------------------------------------------------------------------------
#if PIPR_NEON
static inline float32x4_t fast_exp_neg_f32x4(float32x4_t x) noexcept {
    x = vmaxq_f32(x, vdupq_n_f32(-20.0f));
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2   = vdupq_n_f32(0.69314718055994531f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r  = vmlsq_f32(x, fx, ln2);

    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);

    int32x4_t ni = vcvtq_s32_f32(fx);
    int32x4_t pow2i = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2i));
}
#endif

static inline void softmax256_and_tree(const float *logits, float *probs, float *tree) noexcept {
#if PIPR_NEON
    float32x4_t vmax = vld1q_f32(logits);
    for (int i = 4; i < 256; i += 4) {
        vmax = vmaxq_f32(vmax, vld1q_f32(logits + i));
    }
    float mx = vmaxvq_f32(vmax);
    float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int i = 0; i < 256; i += 4) {
        float32x4_t z = vsubq_f32(vld1q_f32(logits + i), vmx);
        float32x4_t e = fast_exp_neg_f32x4(z);
        vst1q_f32(probs + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    float sum = vaddvq_f32(vsum);
    float inv = 1.0f / std::max(sum, 1e-30f);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < 256; i += 4) {
        float32x4_t p = vmulq_f32(vld1q_f32(probs + i), vinv);
        vst1q_f32(probs + i, p);
        vst1q_f32(tree + 256 + i, p);
    }
#else
    float mx = logits[0];
    for (int i = 1; i < 256; ++i) mx = std::max(mx, logits[i]);
    float sum = 0.0f;
    for (int i = 0; i < 256; ++i) {
        float e = std::exp(std::max(logits[i] - mx, -20.0f));
        probs[i] = e;
        sum += e;
    }
    float inv = 1.0f / std::max(sum, 1e-30f);
    for (int i = 0; i < 256; ++i) {
        probs[i] *= inv;
        tree[256 + i] = probs[i];
    }
#endif
    for (int i = 255; i >= 1; --i) {
        tree[i] = tree[2 * i] + tree[2 * i + 1];
    }
}

static inline int16_t tree_bit_logit(const float *tree, int c0) noexcept {
    float p0 = tree[2 * c0];
    float p1 = tree[2 * c0 + 1];
    float denom = p0 + p1;
    float p = (denom > 1e-30f) ? (p1 / denom) : 0.5f;
    int p16 = (int)(p * 65536.0f);
    if (p16 < 1) p16 = 1;
    if (p16 > 65535) p16 = 65535;
    return G_TAB.stretch16[p16];
}

// ---------------------------------------------------------------------------
// Deterministic Zero-Prior Random Projection Bank (L1-resident)
// ---------------------------------------------------------------------------
struct RandomBasis {
    alignas(16) float byte_e1[256][16];
    alignas(16) float byte_e2[256][16];
    alignas(16) float byte_bits[256][8];
    alignas(16) float word_e[256][16];

    RandomBasis() {
        uint64_t s = 0x243f6a8885a308d3ULL;
        auto next_f = [&]() -> float {
            s += 0x9e3779b97f4a7c15ULL;
            uint64_t z = hash64(s);
            return ((int32_t)(z >> 40) / 8388608.0f) - 1.0f;
        };
        auto fill_unit = [&](float arr[256][16]) {
            for (int b = 0; b < 256; ++b) {
                float ss = 0.0f;
                for (int d = 0; d < 16; ++d) {
                    float v = next_f();
                    arr[b][d] = v;
                    ss += v * v;
                }
                float inv = 1.0f / std::sqrt(ss + 1e-12f);
                for (int d = 0; d < 16; ++d) arr[b][d] *= inv;
            }
        };
        fill_unit(byte_e1);
        fill_unit(byte_e2);
        fill_unit(word_e);
        for (int b = 0; b < 256; ++b) {
            for (int k = 0; k < 8; ++k) {
                byte_bits[b][k] = ((b >> k) & 1) ? 0.353553f : -0.353553f; // unit norm in R^8
            }
        }
    }
};

static const RandomBasis G_RB;

// ---------------------------------------------------------------------------
// Fast Transposed-Layout NEON Matvec + Fused Delta-Rule Update Helpers
// W_T is stored as [D][256] (each feature row is 1 KB contiguous -> ZERO horizontal stalls!)
// ---------------------------------------------------------------------------
static inline void matvec_T_add_bias(const float *W_T, const float *b, float bs,
                                     const float *h_scaled, int D, float *logits) noexcept {
#if PIPR_NEON
    float32x4_t vbs = vdupq_n_f32(bs);
    for (int r = 0; r < 256; r += 4) {
        vst1q_f32(logits + r, vmulq_f32(vld1q_f32(b + r), vbs));
    }
    // Process 4 feature rows at a time across contiguous 256-float output vector
    for (int d = 0; d < D; d += 4) {
        const float *w0 = W_T + (d + 0) * 256;
        const float *w1 = W_T + (d + 1) * 256;
        const float *w2 = W_T + (d + 2) * 256;
        const float *w3 = W_T + (d + 3) * 256;
        float32x4_t h0 = vdupq_n_f32(h_scaled[d + 0]);
        float32x4_t h1 = vdupq_n_f32(h_scaled[d + 1]);
        float32x4_t h2 = vdupq_n_f32(h_scaled[d + 2]);
        float32x4_t h3 = vdupq_n_f32(h_scaled[d + 3]);
        for (int r = 0; r < 256; r += 16) {
            float32x4_t y0 = vld1q_f32(logits + r + 0);
            float32x4_t y1 = vld1q_f32(logits + r + 4);
            float32x4_t y2 = vld1q_f32(logits + r + 8);
            float32x4_t y3 = vld1q_f32(logits + r + 12);

            y0 = vfmaq_f32(y0, vld1q_f32(w0 + r + 0),  h0);
            y1 = vfmaq_f32(y1, vld1q_f32(w0 + r + 4),  h0);
            y2 = vfmaq_f32(y2, vld1q_f32(w0 + r + 8),  h0);
            y3 = vfmaq_f32(y3, vld1q_f32(w0 + r + 12), h0);

            y0 = vfmaq_f32(y0, vld1q_f32(w1 + r + 0),  h1);
            y1 = vfmaq_f32(y1, vld1q_f32(w1 + r + 4),  h1);
            y2 = vfmaq_f32(y2, vld1q_f32(w1 + r + 8),  h1);
            y3 = vfmaq_f32(y3, vld1q_f32(w1 + r + 12), h1);

            y0 = vfmaq_f32(y0, vld1q_f32(w2 + r + 0),  h2);
            y1 = vfmaq_f32(y1, vld1q_f32(w2 + r + 4),  h2);
            y2 = vfmaq_f32(y2, vld1q_f32(w2 + r + 8),  h2);
            y3 = vfmaq_f32(y3, vld1q_f32(w2 + r + 12), h2);

            y0 = vfmaq_f32(y0, vld1q_f32(w3 + r + 0),  h3);
            y1 = vfmaq_f32(y1, vld1q_f32(w3 + r + 4),  h3);
            y2 = vfmaq_f32(y2, vld1q_f32(w3 + r + 8),  h3);
            y3 = vfmaq_f32(y3, vld1q_f32(w3 + r + 12), h3);

            vst1q_f32(logits + r + 0,  y0);
            vst1q_f32(logits + r + 4,  y1);
            vst1q_f32(logits + r + 8,  y2);
            vst1q_f32(logits + r + 12, y3);
        }
    }
#else
    for (int r = 0; r < 256; ++r) logits[r] = b[r] * bs;
    for (int d = 0; d < D; ++d) {
        const float *wd = W_T + d * 256;
        float hd = h_scaled[d];
        for (int r = 0; r < 256; ++r) logits[r] += wd[r] * hd;
    }
#endif
}

static inline void matvec_T_accum(const float *W_T, const float *h_scaled, int D, float *logits) noexcept {
#if PIPR_NEON
    for (int d = 0; d < D; d += 4) {
        const float *w0 = W_T + (d + 0) * 256;
        const float *w1 = W_T + (d + 1) * 256;
        const float *w2 = W_T + (d + 2) * 256;
        const float *w3 = W_T + (d + 3) * 256;
        float32x4_t h0 = vdupq_n_f32(h_scaled[d + 0]);
        float32x4_t h1 = vdupq_n_f32(h_scaled[d + 1]);
        float32x4_t h2 = vdupq_n_f32(h_scaled[d + 2]);
        float32x4_t h3 = vdupq_n_f32(h_scaled[d + 3]);
        for (int r = 0; r < 256; r += 16) {
            float32x4_t y0 = vld1q_f32(logits + r + 0);
            float32x4_t y1 = vld1q_f32(logits + r + 4);
            float32x4_t y2 = vld1q_f32(logits + r + 8);
            float32x4_t y3 = vld1q_f32(logits + r + 12);

            y0 = vfmaq_f32(y0, vld1q_f32(w0 + r + 0),  h0);
            y1 = vfmaq_f32(y1, vld1q_f32(w0 + r + 4),  h0);
            y2 = vfmaq_f32(y2, vld1q_f32(w0 + r + 8),  h0);
            y3 = vfmaq_f32(y3, vld1q_f32(w0 + r + 12), h0);

            y0 = vfmaq_f32(y0, vld1q_f32(w1 + r + 0),  h1);
            y1 = vfmaq_f32(y1, vld1q_f32(w1 + r + 4),  h1);
            y2 = vfmaq_f32(y2, vld1q_f32(w1 + r + 8),  h1);
            y3 = vfmaq_f32(y3, vld1q_f32(w1 + r + 12), h1);

            y0 = vfmaq_f32(y0, vld1q_f32(w2 + r + 0),  h2);
            y1 = vfmaq_f32(y1, vld1q_f32(w2 + r + 4),  h2);
            y2 = vfmaq_f32(y2, vld1q_f32(w2 + r + 8),  h2);
            y3 = vfmaq_f32(y3, vld1q_f32(w2 + r + 12), h2);

            y0 = vfmaq_f32(y0, vld1q_f32(w3 + r + 0),  h3);
            y1 = vfmaq_f32(y1, vld1q_f32(w3 + r + 4),  h3);
            y2 = vfmaq_f32(y2, vld1q_f32(w3 + r + 8),  h3);
            y3 = vfmaq_f32(y3, vld1q_f32(w3 + r + 12), h3);

            vst1q_f32(logits + r + 0,  y0);
            vst1q_f32(logits + r + 4,  y1);
            vst1q_f32(logits + r + 8,  y2);
            vst1q_f32(logits + r + 12, y3);
        }
    }
#else
    for (int d = 0; d < D; ++d) {
        const float *wd = W_T + d * 256;
        float hd = h_scaled[d];
        for (int r = 0; r < 256; ++r) logits[r] += wd[r] * hd;
    }
#endif
}

// ---------------------------------------------------------------------------
// Online Delta-Rule Fast-Weight Associative Memory (Linear-Time TTT inside CM)
//   mode 1: Pure Linear Delta-Rule Fast-Weight W_T (64 x 256 = 64 KB)
//   mode 2: 2-Layer Online Latent Network (E[256][16] + EMA -> H=32 -> Delta-Rule W_T[32][256])
//   mode 3: Dual-Timescale Latent Delta-Rule (shared H=32 -> W_slow + fast-decay episodic W_fast)
// ---------------------------------------------------------------------------
class DeltaFastWeightMemory {
public:
    static constexpr int D_LIN = 64;
    static constexpr int D_EMB = 16;
    static constexpr int D_IN2 = 128; // 5*16 learned emb (c1..c4, pl_col) + 3*16 EMA/struct
    static constexpr int H_LAT = 32;

    explicit DeltaFastWeightMemory(const Config &cfg)
        : mode_(cfg.fw_mode),
          surprise_p_thresh_(cfg.surprise_thresh > 0.0f ? std::exp(-cfg.surprise_thresh) : 2.0f) {
        lin_lr_    = (cfg.fw_lr > 0.0f) ? cfg.fw_lr : 0.45f;
        lin_decay_ = (cfg.fw_decay > 0.0f) ? cfg.fw_decay : 0.9996f;
        lat_lr_w_  = (cfg.fw_lr > 0.0f) ? cfg.fw_lr : (mode_ == 3 ? 0.16f : 0.28f);
        lat_decay_ = (cfg.fw_decay > 0.0f) ? cfg.fw_decay : (mode_ == 3 ? 0.99985f : 0.99965f);
        fast_lr_w_ = 0.42f;
        fast_decay_= 0.994f;
        lat_lr_u_  = 0.06f;
        lat_lr_e_  = 0.06f;

        reset_states();
    }

    void reset_states() {
        std::memset(s_fast_, 0, sizeof(s_fast_));
        std::memset(s_med_, 0, sizeof(s_med_));
        std::memset(s_slow_, 0, sizeof(s_slow_));
        std::memset(s_topic_, 0, sizeof(s_topic_));

        if (mode_ == 1) {
            W_lin_T_.assign(D_LIN * 256, 0.0f);
            b_lin_.assign(256, 0.0f);
            lin_scale_ = 1.0f;
            lin_b_scale_ = 1.0f;
        }
        if (mode_ == 2 || mode_ == 3) {
            W_lat_T_.assign(H_LAT * 256, 0.0f);
            b_lat_.assign(256, 0.0f);
            lat_scale_ = 1.0f;
            lat_b_scale_ = 1.0f;
            if (mode_ == 3) {
                W_fast_T_.assign(H_LAT * 256, 0.0f);
                fast_scale_ = 1.0f;
            }
            U_.assign(H_LAT * D_IN2, 0.0f);
            b_h_.assign(H_LAT, 0.0f);
            E_.assign(256 * D_EMB, 0.0f);

            uint64_t rng = 0x9e3779b97f4a7c15ULL;
            auto rf = [&]() -> float {
                rng += 0xbf58476d1ce4e5b9ULL;
                uint64_t z = hash64(rng);
                return (((int32_t)(z >> 40) / 8388608.0f) - 1.0f);
            };
            float u_scale = 1.0f / std::sqrt((float)D_IN2);
            for (float &v : U_) v = rf() * u_scale;
            for (int b = 0; b < 256; ++b) {
                for (int d = 0; d < D_EMB; ++d) {
                    E_[b * D_EMB + d] = G_RB.byte_e1[b][d] * 0.5f;
                }
            }
        }
    }

    // Ultra-cheap (<5 ns) multi-scale EMA trace update called on EVERY byte
    inline void observe_byte_ema(uint8_t c1) noexcept {
        const float *e = G_RB.byte_e1[c1];
#if PIPR_NEON
        const float32x4_t df = vdupq_n_f32(0.50f);
        const float32x4_t dm = vdupq_n_f32(0.85f);
        const float32x4_t ds = vdupq_n_f32(0.96f);
        const float32x4_t dt = vdupq_n_f32(0.992f);
        for (int i = 0; i < 16; i += 4) {
            float32x4_t ev = vld1q_f32(e + i);
            vst1q_f32(s_fast_  + i, vfmaq_f32(ev, vld1q_f32(s_fast_  + i), df));
            vst1q_f32(s_med_   + i, vfmaq_f32(ev, vld1q_f32(s_med_   + i), dm));
            vst1q_f32(s_slow_  + i, vfmaq_f32(ev, vld1q_f32(s_slow_  + i), ds));
            vst1q_f32(s_topic_ + i, vfmaq_f32(ev, vld1q_f32(s_topic_ + i), dt));
        }
#else
        for (int i = 0; i < 16; ++i) {
            s_fast_[i]  = 0.50f  * s_fast_[i]  + e[i];
            s_med_[i]   = 0.85f  * s_med_[i]   + e[i];
            s_slow_[i]  = 0.96f  * s_slow_[i]  + e[i];
            s_topic_[i] = 0.992f * s_topic_[i] + e[i];
        }
#endif
    }

    // Heavy-Path forward pass (called at most ONCE per byte, never on pure Fast-Path bytes!)
    void predict_byte(uint8_t c1, uint8_t c2, uint8_t c3, uint8_t c4,
                      uint64_t w0, uint64_t w1, int wlen, int col,
                      uint8_t pl_col, uint8_t pl_prev) noexcept {
        last_c1_ = c1; last_c2_ = c2; last_c3_ = c3; last_c4_ = c4; last_pl_ = pl_col;

        alignas(16) float nf[16], nm[16], ns[16], nt[16];
        normalize16(s_fast_, nf);
        normalize16(s_med_, nm);
        normalize16(s_slow_, ns);
        normalize16(s_topic_, nt);

        float st[8];
        st[0] = (c1 & 0x80) ? 0.5f : -0.5f;
        st[1] = (c1 & 0x40) ? 0.5f : -0.5f;
        st[2] = (c1 & 0x20) ? 0.5f : -0.5f;
        st[3] = G_TAB.log1p_lut[wlen & 1023] * 0.25f;
        st[4] = G_TAB.log1p_lut[col & 1023] * 0.15f;
        st[5] = (c1 == c2) ? 0.5f : -0.5f;
        st[6] = (c1 == pl_prev) ? 0.5f : -0.5f;
        st[7] = G_RB.word_e[(uint8_t)(hash64(w0) >> 56)][0];

        if (mode_ == 1) {
            build_linear_key(c1, c2, c3, w0, w1, pl_col, nf, nm, ns, nt, st);
            alignas(16) float ks[D_LIN];
#if PIPR_NEON
            float32x4_t vsc = vdupq_n_f32(lin_scale_);
            for (int i = 0; i < D_LIN; i += 4) vst1q_f32(ks + i, vmulq_f32(vld1q_f32(k_lin_ + i), vsc));
#else
            for (int i = 0; i < D_LIN; ++i) ks[i] = k_lin_[i] * lin_scale_;
#endif
            matvec_T_add_bias(W_lin_T_.data(), b_lin_.data(), lin_b_scale_, ks, D_LIN, logits_);
            softmax256_and_tree(logits_, probs_, tree_);
            return;
        }

        // Mode 2 or Mode 3: 2-Layer Online Latent Network + Delta-Rule Fast-Weight Readout
        std::memcpy(x_lat_ + 0,  &E_[c1 * D_EMB],     D_EMB * sizeof(float));
        std::memcpy(x_lat_ + 16, &E_[c2 * D_EMB],     D_EMB * sizeof(float));
        std::memcpy(x_lat_ + 32, &E_[c3 * D_EMB],     D_EMB * sizeof(float));
        std::memcpy(x_lat_ + 48, &E_[c4 * D_EMB],     D_EMB * sizeof(float));
        std::memcpy(x_lat_ + 64, &E_[pl_col * D_EMB], D_EMB * sizeof(float));
        std::memcpy(x_lat_ + 80, nm,                  16 * sizeof(float));
        std::memcpy(x_lat_ + 96, ns,                  16 * sizeof(float));
        for (int i = 0; i < 8; ++i) x_lat_[112 + i] = nt[i];
        for (int i = 0; i < 8; ++i) x_lat_[120 + i] = st[i];

        forward_hidden();

        alignas(16) float hs[H_LAT];
#if PIPR_NEON
        float32x4_t vsc = vdupq_n_f32(lat_scale_);
        for (int i = 0; i < H_LAT; i += 4) vst1q_f32(hs + i, vmulq_f32(vld1q_f32(h_lat_ + i), vsc));
#else
        for (int i = 0; i < H_LAT; ++i) hs[i] = h_lat_[i] * lat_scale_;
#endif
        matvec_T_add_bias(W_lat_T_.data(), b_lat_.data(), lat_b_scale_, hs, H_LAT, logits_);

        if (mode_ == 3) {
            alignas(16) float hsf[H_LAT];
#if PIPR_NEON
            float32x4_t vfsc = vdupq_n_f32(fast_scale_);
            for (int i = 0; i < H_LAT; i += 4) vst1q_f32(hsf + i, vmulq_f32(vld1q_f32(h_lat_ + i), vfsc));
#else
            for (int i = 0; i < H_LAT; ++i) hsf[i] = h_lat_[i] * fast_scale_;
#endif
            matvec_T_accum(W_fast_T_.data(), hsf, H_LAT, logits_);
        }
        softmax256_and_tree(logits_, probs_, tree_);
    }

    inline int16_t bit_logit(int c0) const noexcept {
        return tree_bit_logit(tree_, c0);
    }

    inline float prob(uint8_t y) const noexcept {
        return probs_[y];
    }

    // Online Delta-Rule Update (returns true if executed, false if surprise-gated)
    bool update_byte(uint8_t y) noexcept {
        if (probs_[y] >= surprise_p_thresh_) return false;
        if (mode_ == 1) {
            update_linear_delta(y);
            return true;
        }
        update_latent_delta(y);
        return true;
    }

private:
    static inline void normalize16(const float *src, float *dst) noexcept {
#if PIPR_NEON
        float32x4_t ss = vdupq_n_f32(0.0f);
        for (int i = 0; i < 16; i += 4) {
            float32x4_t v = vld1q_f32(src + i);
            ss = vfmaq_f32(ss, v, v);
        }
        float inv = 1.0f / std::sqrt(vaddvq_f32(ss) + 1e-6f);
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int i = 0; i < 16; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i), vinv));
        }
#else
        float norm2 = 0.0f;
        for (int i = 0; i < 16; ++i) norm2 += src[i] * src[i];
        float inv = 1.0f / std::sqrt(norm2 + 1e-6f);
        for (int i = 0; i < 16; ++i) dst[i] = src[i] * inv;
#endif
    }

    void build_linear_key(uint8_t c1, uint8_t c2, uint8_t c3,
                          uint64_t w0, uint64_t w1, uint8_t pl_col,
                          const float *nf, const float *nm, const float *ns, const float *nt,
                          const float *st) noexcept {
        const float *e1  = G_RB.byte_e1[c1];
        const float *e2  = G_RB.byte_e2[c2];
        const float *e3  = G_RB.byte_e1[c3];
        const float *b1  = G_RB.byte_bits[c1];
        const float *b2  = G_RB.byte_bits[c2];
        const float *ew0 = G_RB.word_e[(uint8_t)(hash64(w0) >> 56)];
        const float *ew1 = G_RB.word_e[(uint8_t)(hash64(w1) >> 56)];
        const float *epl = G_RB.byte_e2[pl_col];

        // Block 0 (0..15): Exact bit signs of c1 & c2 (high-SNR separation of ASCII/binary!)
        for (int i = 0; i < 8; ++i) k_lin_[i]      = b1[i] * 1.4f + 0.5f * e1[i];
        for (int i = 0; i < 8; ++i) k_lin_[8 + i]  = b2[i] * 0.9f + 0.6f * e1[8 + i];
        // Block 1 (16..31): Multiplicative conjunctive binding (c1 x c2, c1 x s_med, c2 x c3)
        for (int i = 0; i < 16; ++i) {
            k_lin_[16 + i] = 2.4f * (e1[i] * e2[i]) + 1.6f * (e1[i] * nm[i])
                           + 1.0f * (e2[i] * e3[i]) + 0.45f * ew0[i];
        }
        // Block 2 (32..47): Multi-scale continuous EMA + c1-modulated slow regime
        for (int i = 0; i < 16; ++i) {
            k_lin_[32 + i] = 0.6f * nf[i] + 0.65f * nm[i] + 0.65f * ns[i]
                           + 1.4f * (e1[i] * ns[i]) + 0.35f * ew1[i];
        }
        // Block 3 (48..63): Topic EMA + columnar + structural
        for (int i = 0; i < 8; ++i) k_lin_[48 + i] = nt[i] + 0.45f * epl[i];
        for (int i = 0; i < 8; ++i) k_lin_[56 + i] = st[i] * 0.5f;

        // L2-normalize k_lin_
        float ss = 0.0f;
#if PIPR_NEON
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int i = 0; i < D_LIN; i += 4) {
            float32x4_t v = vld1q_f32(k_lin_ + i);
            acc = vfmaq_f32(acc, v, v);
        }
        ss = vaddvq_f32(acc);
        float inv = 1.0f / std::sqrt(ss + 1e-6f);
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int i = 0; i < D_LIN; i += 4) {
            vst1q_f32(k_lin_ + i, vmulq_f32(vld1q_f32(k_lin_ + i), vinv));
        }
#else
        for (int i = 0; i < D_LIN; ++i) ss += k_lin_[i] * k_lin_[i];
        float inv = 1.0f / std::sqrt(ss + 1e-6f);
        for (int i = 0; i < D_LIN; ++i) k_lin_[i] *= inv;
#endif
    }

    void update_linear_delta(uint8_t y) noexcept {
        lin_scale_ *= lin_decay_;
        lin_b_scale_ *= 0.9997f;
        if (lin_scale_ < 0.25f) {
#if PIPR_NEON
            float32x4_t vsc = vdupq_n_f32(lin_scale_);
            float *W = W_lin_T_.data();
            for (int i = 0; i < D_LIN * 256; i += 4) vst1q_f32(W + i, vmulq_f32(vld1q_f32(W + i), vsc));
#else
            for (float &v : W_lin_T_) v *= lin_scale_;
#endif
            lin_scale_ = 1.0f;
        }
        if (lin_b_scale_ < 0.25f) {
            for (float &v : b_lin_) v *= lin_b_scale_;
            lin_b_scale_ = 1.0f;
        }

        const float eff_lr = lin_lr_ / lin_scale_;
        const float eff_b_lr = (lin_lr_ * 0.25f) / lin_b_scale_;

        alignas(16) float err[256];
#if PIPR_NEON
        float32x4_t vblr = vdupq_n_f32(eff_b_lr);
        for (int r = 0; r < 256; r += 4) {
            float32x4_t e = vnegq_f32(vld1q_f32(probs_ + r));
            vst1q_f32(err + r, e);
        }
        err[y] += 1.0f;
        for (int r = 0; r < 256; r += 4) {
            vst1q_f32(b_lin_.data() + r, vfmaq_f32(vld1q_f32(b_lin_.data() + r), vld1q_f32(err + r), vblr));
        }
        float *W = W_lin_T_.data();
        for (int d = 0; d < D_LIN; ++d) {
            float sc = eff_lr * k_lin_[d];
            if (std::fabs(sc) < 1e-6f) continue;
            float32x4_t vsc = vdupq_n_f32(sc);
            float *wd = W + d * 256;
            for (int r = 0; r < 256; r += 16) {
                vst1q_f32(wd + r + 0,  vfmaq_f32(vld1q_f32(wd + r + 0),  vld1q_f32(err + r + 0),  vsc));
                vst1q_f32(wd + r + 4,  vfmaq_f32(vld1q_f32(wd + r + 4),  vld1q_f32(err + r + 4),  vsc));
                vst1q_f32(wd + r + 8,  vfmaq_f32(vld1q_f32(wd + r + 8),  vld1q_f32(err + r + 8),  vsc));
                vst1q_f32(wd + r + 12, vfmaq_f32(vld1q_f32(wd + r + 12), vld1q_f32(err + r + 12), vsc));
            }
        }
#else
        for (int r = 0; r < 256; ++r) {
            err[r] = ((r == (int)y) ? 1.0f : 0.0f) - probs_[r];
            b_lin_[r] += eff_b_lr * err[r];
        }
        for (int d = 0; d < D_LIN; ++d) {
            float sc = eff_lr * k_lin_[d];
            float *wd = &W_lin_T_[d * 256];
            for (int r = 0; r < 256; ++r) wd[r] += sc * err[r];
        }
#endif
    }

    void forward_hidden() noexcept {
        const float *U = U_.data();
#if PIPR_NEON
        for (int h = 0; h < H_LAT; h += 4) {
            const float *u0 = U + (h + 0) * D_IN2;
            const float *u1 = U + (h + 1) * D_IN2;
            const float *u2 = U + (h + 2) * D_IN2;
            const float *u3 = U + (h + 3) * D_IN2;
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            for (int c = 0; c < D_IN2; c += 4) {
                float32x4_t xv = vld1q_f32(x_lat_ + c);
                a0 = vfmaq_f32(a0, vld1q_f32(u0 + c), xv);
                a1 = vfmaq_f32(a1, vld1q_f32(u1 + c), xv);
                a2 = vfmaq_f32(a2, vld1q_f32(u2 + c), xv);
                a3 = vfmaq_f32(a3, vld1q_f32(u3 + c), xv);
            }
            // Fast pairwise 4-row reduction (avoids 4 serial vaddvq stalls)
            float32x4_t t01 = vpaddq_f32(a0, a1);
            float32x4_t t23 = vpaddq_f32(a2, a3);
            float32x4_t sum4 = vpaddq_f32(t01, t23);
            float32x4_t zv = vaddq_f32(sum4, vld1q_f32(b_h_.data() + h));
            vst1q_f32(z_h_ + h, zv);
            float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), vabsq_f32(zv));
            vst1q_f32(h_lat_ + h, vdivq_f32(zv, denom));
        }
#else
        for (int h = 0; h < H_LAT; ++h) {
            const float *uh = U + h * D_IN2;
            float sum = b_h_[h];
            for (int c = 0; c < D_IN2; ++c) sum += uh[c] * x_lat_[c];
            z_h_[h] = sum;
            h_lat_[h] = sum / (1.0f + std::fabs(sum));
        }
#endif
    }

    void update_latent_delta(uint8_t y) noexcept {
        const float old_lat_scale = lat_scale_;
        lat_scale_ *= lat_decay_;
        lat_b_scale_ *= 0.9998f;
        const float eff_lr = lat_lr_w_ / lat_scale_;
        const float eff_b_lr = (lat_lr_w_ * 0.25f) / lat_b_scale_;

        alignas(16) float err[256];
        alignas(16) float dh[H_LAT];

#if PIPR_NEON
        for (int r = 0; r < 256; r += 4) {
            vst1q_f32(err + r, vnegq_f32(vld1q_f32(probs_ + r)));
        }
        err[y] += 1.0f;
        float32x4_t vblr = vdupq_n_f32(eff_b_lr);
        for (int r = 0; r < 256; r += 4) {
            vst1q_f32(b_lat_.data() + r, vfmaq_f32(vld1q_f32(b_lat_.data() + r), vld1q_f32(err + r), vblr));
        }

        // Fused sequential pass over W_lat_T[H_LAT][256]: compute dh[h] AND apply Delta-Rule update!
        float *W = W_lat_T_.data();
        for (int h = 0; h < H_LAT; ++h) {
            float *wh = W + h * 256;
            float32x4_t vsc = vdupq_n_f32(eff_lr * h_lat_[h]);
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            for (int r = 0; r < 256; r += 16) {
                float32x4_t e0 = vld1q_f32(err + r + 0);
                float32x4_t e1 = vld1q_f32(err + r + 4);
                float32x4_t e2 = vld1q_f32(err + r + 8);
                float32x4_t e3 = vld1q_f32(err + r + 12);
                float32x4_t w0 = vld1q_f32(wh + r + 0);
                float32x4_t w1 = vld1q_f32(wh + r + 4);
                float32x4_t w2 = vld1q_f32(wh + r + 8);
                float32x4_t w3 = vld1q_f32(wh + r + 12);
                a0 = vfmaq_f32(a0, w0, e0);
                a1 = vfmaq_f32(a1, w1, e1);
                a2 = vfmaq_f32(a2, w2, e2);
                a3 = vfmaq_f32(a3, w3, e3);
                vst1q_f32(wh + r + 0,  vfmaq_f32(w0, e0, vsc));
                vst1q_f32(wh + r + 4,  vfmaq_f32(w1, e1, vsc));
                vst1q_f32(wh + r + 8,  vfmaq_f32(w2, e2, vsc));
                vst1q_f32(wh + r + 12, vfmaq_f32(w3, e3, vsc));
            }
            float32x4_t tot = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
            dh[h] = vaddvq_f32(tot) * old_lat_scale;
        }

        if (mode_ == 3) {
            const float old_fast_scale = fast_scale_;
            fast_scale_ *= fast_decay_;
            const float eff_flr = fast_lr_w_ / fast_scale_;
            float *Wf = W_fast_T_.data();
            for (int h = 0; h < H_LAT; ++h) {
                float *wh = Wf + h * 256;
                float32x4_t vsc = vdupq_n_f32(eff_flr * h_lat_[h]);
                float32x4_t a0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f);
                for (int r = 0; r < 256; r += 8) {
                    float32x4_t e0 = vld1q_f32(err + r + 0);
                    float32x4_t e1 = vld1q_f32(err + r + 4);
                    float32x4_t w0 = vld1q_f32(wh + r + 0);
                    float32x4_t w1 = vld1q_f32(wh + r + 4);
                    a0 = vfmaq_f32(a0, w0, e0);
                    a1 = vfmaq_f32(a1, w1, e1);
                    vst1q_f32(wh + r + 0, vfmaq_f32(w0, e0, vsc));
                    vst1q_f32(wh + r + 4, vfmaq_f32(w1, e1, vsc));
                }
                dh[h] += vaddvq_f32(vaddq_f32(a0, a1)) * old_fast_scale;
            }
            if (fast_scale_ < 0.25f) {
                float32x4_t vrs = vdupq_n_f32(fast_scale_);
                for (int i = 0; i < H_LAT * 256; i += 4) vst1q_f32(Wf + i, vmulq_f32(vld1q_f32(Wf + i), vrs));
                fast_scale_ = 1.0f;
            }
        }

        if (lat_scale_ < 0.25f) {
            float32x4_t vrs = vdupq_n_f32(lat_scale_);
            for (int i = 0; i < H_LAT * 256; i += 4) vst1q_f32(W + i, vmulq_f32(vld1q_f32(W + i), vrs));
            lat_scale_ = 1.0f;
        }
#else
        for (int r = 0; r < 256; ++r) {
            err[r] = ((r == (int)y) ? 1.0f : 0.0f) - probs_[r];
            b_lat_[r] += eff_b_lr * err[r];
        }
        for (int h = 0; h < H_LAT; ++h) {
            float *wh = &W_lat_T_[h * 256];
            float dot = 0.0f;
            float sc = eff_lr * h_lat_[h];
            for (int r = 0; r < 256; ++r) {
                dot += wh[r] * err[r];
                wh[r] += sc * err[r];
            }
            dh[h] = dot * old_lat_scale;
        }
        if (mode_ == 3) {
            const float old_fast_scale = fast_scale_;
            fast_scale_ *= fast_decay_;
            const float eff_flr = fast_lr_w_ / fast_scale_;
            for (int h = 0; h < H_LAT; ++h) {
                float *wh = &W_fast_T_[h * 256];
                float dot = 0.0f;
                float sc = eff_flr * h_lat_[h];
                for (int r = 0; r < 256; ++r) {
                    dot += wh[r] * err[r];
                    wh[r] += sc * err[r];
                }
                dh[h] += dot * old_fast_scale;
            }
            if (fast_scale_ < 0.25f) {
                for (float &v : W_fast_T_) v *= fast_scale_;
                fast_scale_ = 1.0f;
            }
        }
        if (lat_scale_ < 0.25f) {
            for (float &v : W_lat_T_) v *= lat_scale_;
            lat_scale_ = 1.0f;
        }
#endif
        if (lat_b_scale_ < 0.25f) {
            for (float &v : b_lat_) v *= lat_b_scale_;
            lat_b_scale_ = 1.0f;
        }

        // Backprop through softsign(z_h): deriv = 1 / (1 + |z_h|)^2
        alignas(16) float dz[H_LAT];
        for (int h = 0; h < H_LAT; ++h) {
            float d = 1.0f / (1.0f + std::fabs(z_h_[h]));
            float g = std::clamp(dh[h] * (d * d), -2.0f, 2.0f);
            dz[h] = g;
            b_h_[h] = b_h_[h] * 0.99998f + lat_lr_u_ * g;
        }

        // Backprop to E[c1..c4, pl_col] (first 80 dims) + gentle persistent update of U
        alignas(16) float dx[80];
        std::memset(dx, 0, sizeof(dx));
        float *U = U_.data();
#if PIPR_NEON
        const float32x4_t u_dec = vdupq_n_f32(0.99998f);
        for (int h = 0; h < H_LAT; ++h) {
            float g = dz[h];
            float glr = lat_lr_u_ * g;
            float *uh = U + h * D_IN2;
            float32x4_t vg = vdupq_n_f32(g);
            float32x4_t vglr = vdupq_n_f32(glr);
            for (int c = 0; c < 80; c += 4) {
                float32x4_t uv = vld1q_f32(uh + c);
                vst1q_f32(dx + c, vfmaq_f32(vld1q_f32(dx + c), uv, vg));
                vst1q_f32(uh + c, vfmaq_f32(vmulq_f32(uv, u_dec), vld1q_f32(x_lat_ + c), vglr));
            }
            for (int c = 80; c < D_IN2; c += 4) {
                float32x4_t uv = vld1q_f32(uh + c);
                vst1q_f32(uh + c, vfmaq_f32(vmulq_f32(uv, u_dec), vld1q_f32(x_lat_ + c), vglr));
            }
        }
#else
        for (int h = 0; h < H_LAT; ++h) {
            float g = dz[h];
            float glr = lat_lr_u_ * g;
            float *uh = U + h * D_IN2;
            for (int c = 0; c < 80; ++c) {
                dx[c] += uh[c] * g;
                uh[c] = uh[c] * 0.99998f + glr * x_lat_[c];
            }
            for (int c = 80; c < D_IN2; ++c) {
                uh[c] = uh[c] * 0.99998f + glr * x_lat_[c];
            }
        }
#endif

        auto upd_emb = [&](uint8_t ch, const float *gx) {
            float *eb = &E_[ch * D_EMB];
            for (int d = 0; d < D_EMB; ++d) {
                float v = eb[d] * 0.99996f + lat_lr_e_ * std::clamp(gx[d], -1.0f, 1.0f);
                eb[d] = std::clamp(v, -2.5f, 2.5f);
            }
        };
        upd_emb(last_c1_, dx + 0);
        upd_emb(last_c2_, dx + 16);
        upd_emb(last_c3_, dx + 32);
        upd_emb(last_c4_, dx + 48);
        upd_emb(last_pl_, dx + 64);
    }

    int mode_;
    float surprise_p_thresh_;
    float lin_lr_, lin_decay_;
    float lat_lr_w_, lat_decay_, fast_lr_w_, fast_decay_, lat_lr_u_, lat_lr_e_;

    alignas(16) float s_fast_[16];
    alignas(16) float s_med_[16];
    alignas(16) float s_slow_[16];
    alignas(16) float s_topic_[16];

    // Mode 1: Transposed W_lin_T [D_LIN x 256]
    std::vector<float> W_lin_T_;
    std::vector<float> b_lin_;
    float lin_scale_ = 1.0f;
    float lin_b_scale_ = 1.0f;
    alignas(16) float k_lin_[D_LIN];

    // Mode 2 / 3: 2-Layer Latent + Transposed Delta-Rule Readouts [H_LAT x 256]
    std::vector<float> W_lat_T_;
    std::vector<float> W_fast_T_;
    std::vector<float> b_lat_;
    float lat_scale_ = 1.0f;
    float lat_b_scale_ = 1.0f;
    float fast_scale_ = 1.0f;
    std::vector<float> U_;
    std::vector<float> b_h_;
    std::vector<float> E_;
    alignas(16) float x_lat_[D_IN2];
    alignas(16) float z_h_[H_LAT];
    alignas(16) float h_lat_[H_LAT];

    // Shared output distribution + exact 255-node binary prefix-sum tree
    alignas(16) float logits_[256];
    alignas(16) float probs_[256];
    alignas(16) float tree_[512];

    uint8_t last_c1_ = 0, last_c2_ = 0, last_c3_ = 0, last_c4_ = 0, last_pl_ = 0;
};

// ---------------------------------------------------------------------------
// 32-bit Bit-Exact Range Coder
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
// Complete Dual-Path + Fast-Weight Neural Context-Mixing Predictor
// ---------------------------------------------------------------------------
static constexpr int HEAVY_MODELS = 24;

class Predictor {
public:
    Predictor(const uint8_t *buf, const Config &cfg)
        : buf_(buf),
          cfg_(cfg),
          o0_(256, 5),
          o1_(256 * 256, 6),
          fast_o2_(1024 * 256, 6), // 512 KB L2-resident hashed Order-2 DirectMap
          o2_(17 + cfg.level, 200),
          o3_(18 + cfg.level, 200),
          o4_(19 + cfg.level, 200),
          o6_(19 + cfg.level, 200),
          o8_(19 + cfg.level, 200),
          o12_(18 + cfg.level, 200),
          word0_(18 + cfg.level, 200),
          word1_(18 + cfg.level, 200),
          word2_(17 + cfg.level, 200),
          sp13_(17 + cfg.level, 200),
          sp24_(17 + cfg.level, 200),
          rec0_(17 + cfg.level, 200),
          match_(buf, 20 + cfg.level, 18 + cfg.level),
          icm_(19),
          mix0_(256 * 8, 7, 128),
          mix1_(8 * 256, 7, 128),
          mix2_(64 * 16, 7, 128),
          meta_mix_(8 * 8, 9, 0),      // Stage-2 Meta-Mixer: 64 contexts, smooth lr_shift=9
          apm0_(256 * 16, 7),
          apm1_(256 * 8, 7),
          fast_match_sm_(8 * 4 * 2 * 8, 256), // 2 KB L1 Scout-calibrated Match StateMap
          fast_mix_(8 * 2 * 8, 7),            // 1 KB L1 Fast-Path 4-input Mixer
          fast_apm_(8 * 2 * 8, 5),            // 16.9 KB L1 Fast-Path APM
          fw_(cfg)
    {
        prev_line_.fill(0);
        prev_line2_.fill(0);
        cur_line_.fill(0);
        std::memset(in_, 0, sizeof(in_));
        std::memset(meta_in_, 0, sizeof(meta_in_));

        // Initialize Scout-calibrated FastMatch StateMap with accurate length/scout priors
        const double ml_mid[8] = {2.0, 4.5, 6.5, 9.5, 13.5, 19.5, 35.0, 80.0};
        for (int mlb = 0; mlb < 8; ++mlb) {
            for (int sc = 0; sc < 4; ++sc) {
                for (int eb = 0; eb < 2; ++eb) {
                    for (int bidx = 0; bidx < 8; ++bidx) {
                        double p_match = 1.0 - 0.35 / (ml_mid[mlb] + 1.0 + bidx * 1.5);
                        if (sc == 3) p_match = 1.0 - (1.0 - p_match) * 0.45;
                        else if (sc == 2) p_match = 1.0 - (1.0 - p_match) * 0.70;
                        double p1 = eb ? p_match : (1.0 - p_match);
                        int cx = (((mlb << 2) | sc) << 4) | (eb << 3) | bidx;
                        fast_match_sm_.set_init(cx, (uint32_t)std::clamp<int>((int)(p1 * 4096.0), 1, 4095));
                    }
                }
            }
        }

        if (cfg_.meta_mixer) {
            int16_t pat[8] = {819, 819, 410, 0, 0, 0, 0, 0};
            meta_mix_.init_pattern(pat);
        }
    }

    inline void start_byte(uint32_t pos) noexcept {
        pos_ = pos;
        ++stats_.total_bytes;

        c1_ = (pos >= 1) ? buf_[pos - 1] : 0;
        c2_ = (pos >= 2) ? buf_[pos - 2] : 0;
        c3_ = (pos >= 3) ? buf_[pos - 3] : 0;
        c4_ = (pos >= 4) ? buf_[pos - 4] : 0;
        c5_ = (pos >= 5) ? buf_[pos - 5] : 0;
        c6_ = (pos >= 6) ? buf_[pos - 6] : 0;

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

            if (cfg_.fw_mode > 0) {
                fw_.observe_byte_ema(ch);
            }
        }

        match_.on_byte(pos);

        c0_ = 1;
        c1_class_ = byte_class(c1_);
        c1_is_sep_ = (c1_class_ != 2 && c1_class_ != 3 && c1_class_ != 4 && c1_class_ != 10) ? 1 : 0;
        fast_o2_base_ = (hash32((uint32_t)c1_ | ((uint32_t)c2_ << 8)) & 1023u) << 8;

        int ml = match_.length();
        if (cfg_.fast_thresh > 0) {
            uint32_t w4 = (uint32_t)c1_ | ((uint32_t)c2_ << 8) | ((uint32_t)c3_ << 16) | ((uint32_t)c4_ << 24);
            scout_.query(w4, ml, match_.expected_byte(), match_.ht8_state());
        }

        heavy_nibble_ready_ = 0;
        bh_computed_ = false;
        fw_ran_this_byte_ = false;

        if (cfg_.fast_thresh > 0 && ml >= cfg_.fast_thresh) {
            if (cfg_.gate_mode == 0) {
                started_fast_ = true;
            } else {
                // Confidence-Gated Dual-Path Decision (100% deterministic & zero-prior):
                // Divert known 8B branch conflicts (ht8_state == 1) unless match is very long,
                // and require empirical online continuation probability >= conf_thresh!
                bool conflict = (match_.ht8_state() == 1 && ml < 32);
                started_fast_ = (!conflict && scout_.p_continue() >= cfg_.conf_thresh);
            }
        } else {
            started_fast_ = false;
        }
        in_fast_path_ = started_fast_;

        if (in_fast_path_) {
            ++stats_.fast_start_bytes;
        } else {
            prepare_heavy_hashes_and_prefetch();
            if (cfg_.fw_mode > 0) {
                run_fw_forward();
            }
        }
    }

    inline uint16_t predict_bit(int bit_idx) noexcept {
        ++stats_.total_bits;
        if (in_fast_path_) {
            ++stats_.fast_bits;
            int ml = match_.length();
            int mb = match_bucket(ml);
            int eb = (match_.expected_byte() >> (7 - bit_idx)) & 1;
            int sm_cx = (((scout_.ml_bin() << 2) | scout_.scout_state()) << 4) | (eb << 3) | bit_idx;

            fm_in_[0] = G_TAB.stretch12[fast_match_sm_.p(sm_cx)];
            fm_in_[1] = G_TAB.stretch12[match_.predict(bit_idx)];
            fm_in_[2] = G_TAB.stretch12[o1_.p12((c1_ << 8) | c0_)];
            fm_in_[3] = G_TAB.stretch12[fast_o2_.p12(fast_o2_base_ | c0_)];
            (void)o0_.p12(c0_);

            int fmix_cx = (mb << 4) | (c1_is_sep_ << 3) | bit_idx;
            int d_fm = fast_mix_.predict(fmix_cx, fm_in_);
            uint16_t p_fm = fast_mix_.last_p16();
            uint16_t p_fa = fast_apm_.p(d_fm, fmix_cx);
            uint32_t p_final = ((uint32_t)p_fm + (uint32_t)p_fa * 3u) >> 2;
            return (uint16_t)std::clamp<uint32_t>(p_final, 1, 65535);
        }

        // HEAVY PATH
        int nib_ctx;
        if (bit_idx < 4) {
            if (heavy_nibble_ready_ < 1) {
                set_high_nibble_contexts();
                heavy_nibble_ready_ = 1;
            }
            nib_ctx = c0_;
        } else {
            if (heavy_nibble_ready_ < 2) {
                int hi_c0 = c0_ >> (bit_idx - 4);
                set_low_nibble_contexts(hi_c0);
                heavy_nibble_ready_ = 2;
            }
            nib_ctx = (bit_idx == 4)
                ? 1
                : (c0_ - ((c0_ >> (bit_idx - 4)) << (bit_idx - 4)) + (1 << (bit_idx - 4)));
        }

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

        if (cfg_.fast_thresh > 0) {
            (void)fast_o2_.p12(fast_o2_base_ | c0_);
        }

        in_[16] = fw_ran_this_byte_ ? fw_.bit_logit(c0_) : 0;

        int ml = match_.length();
        int mb = match_bucket(ml);

        int d0 = mix0_.predict((c1_ << 3) | bit_idx, in_);
        int d1 = mix1_.predict((mb << 8) | c0_, in_);
        int col_b = (col_ < 64) ? col_ : 63;
        int d2 = mix2_.predict((col_b << 4) | c1_class_, in_);

        int d_mix;
        if (cfg_.meta_mixer) {
            meta_in_[0] = (int16_t)d0;
            meta_in_[1] = (int16_t)d1;
            meta_in_[2] = (int16_t)d2;
            meta_in_[3] = in_[16];
            meta_in_[4] = in_[14];
            meta_in_[5] = in_[1];
            meta_in_[6] = (int16_t)((d0 - d1) >> 1);
            meta_in_[7] = 128;
            d_mix = meta_mix_.predict((mb << 3) | bit_idx, meta_in_);
        } else {
            d_mix = (d0 * 2 + d1 * 2 + d2) / 5;
        }
        uint16_t p_mix = G_TAB.squash(d_mix);

        uint16_t p_a0 = apm0_.p(d_mix, (c1_ << 4) | (nib_ctx & 15));
        int d_a0 = G_TAB.stretch16[p_a0];
        uint16_t p_a1 = apm1_.p((d_mix + d_a0) >> 1, (c0_ << 3) | mb);

        uint32_t p_final = ((uint32_t)p_mix + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 3u) / 6u;
        return (uint16_t)std::clamp<uint32_t>(p_final, 1, 65535);
    }

    inline void update_bit(int bit, int bit_idx) noexcept {
        if (in_fast_path_) {
            fast_match_sm_.update(bit);
            o0_.update(bit);
            o1_.update(bit);
            fast_o2_.update(bit);
            match_.update(bit, bit_idx);
            fast_mix_.update(bit, fm_in_);
            fast_apm_.update(bit);
            c0_ = (c0_ << 1) | bit;

            if (!match_.active()) {
                in_fast_path_ = false;
                if (bit_idx < 7) {
                    prepare_heavy_hashes_and_prefetch();
                    if (cfg_.fw_mode > 0 && !fw_ran_this_byte_) {
                        run_fw_forward();
                    }
                }
            }
            return;
        }

        // HEAVY PATH UPDATE
        o0_.update(bit);
        o1_.update(bit);
        if (cfg_.fast_thresh > 0) fast_o2_.update(bit);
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
        if (cfg_.meta_mixer) meta_mix_.update(bit, meta_in_);
        apm0_.update(bit);
        apm1_.update(bit);

        c0_ = (c0_ << 1) | bit;
    }

    inline void end_byte(uint8_t y, bool track_loss = false) noexcept {
        if (started_fast_ && in_fast_path_) {
            ++stats_.fast_full_bytes;
        }
        if (cfg_.fast_thresh > 0) {
            scout_.update(y);
        }
        if (fw_ran_this_byte_) {
            if (track_loss) {
                float py = std::max(fw_.prob(y), 1e-9f);
                stats_.fw_loss_bits += -std::log2((double)py);
            }
            if (fw_.update_byte(y)) {
                ++stats_.fw_upd;
            }
        }
    }

    const BlockStats &stats() const noexcept { return stats_; }

private:
    static inline int match_bucket(int ml) noexcept {
        return (ml == 0) ? 0
             : (ml < 6 ? 1 : (ml < 10 ? 2 : (ml < 16 ? 3 : (ml < 32 ? 4 : (ml < 64 ? 5 : (ml < 128 ? 6 : 7))))));
    }

    inline void prepare_heavy_hashes_and_prefetch() noexcept {
        if (bh_computed_) return;
        bh_computed_ = true;

        uint64_t h2 = (uint64_t)c1_ | ((uint64_t)c2_ << 8);
        uint64_t h3 = h2 | ((uint64_t)c3_ << 16);
        uint64_t h4 = h3 | ((uint64_t)c4_ << 24);
        uint64_t h6 = h4 | ((uint64_t)c5_ << 32) | ((uint64_t)c6_ << 40);
        uint64_t h8 = h6;
        if (pos_ >= 8) {
            std::memcpy(&h8, buf_ + pos_ - 8, 8);
        }
        uint64_t h12 = h8;
        if (pos_ >= 12) {
            uint32_t hi4;
            std::memcpy(&hi4, buf_ + pos_ - 12, 4);
            h12 = hash64(h8) ^ ((uint64_t)hi4 * 0x9e3779b97f4a7c15ULL);
        }

        uint8_t pl_col = (col_ < 512) ? prev_line_[col_] : 0;
        uint8_t pl_next = (col_ + 1 < 512) ? prev_line_[col_ + 1] : 0;

        bh_[0]  = hash64(h2 ^ 0x1111ULL);
        bh_[1]  = hash64(h3 ^ 0x2222ULL);
        bh_[2]  = hash64(h4 ^ 0x3333ULL);
        bh_[3]  = hash64(h6 ^ 0x4444ULL);
        bh_[4]  = hash64(h8 ^ 0x5555ULL);
        bh_[5]  = hash64(h12 ^ 0x6666ULL);
        bh_[6]  = hash64(w0_ ^ ((uint64_t)sep_ << 56) ^ 0x7777ULL);
        bh_[7]  = hash64(w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^ 0x8888ULL);
        bh_[8]  = hash64(w0_ ^ (w2_ * 0xbf58476d1ce4e5b9ULL) ^ 0x9999ULL);
        bh_[9]  = hash64(((uint64_t)c1_ | ((uint64_t)c3_ << 8) | ((uint64_t)c4_ << 16)) ^ 0xaaaaULL);
        bh_[10] = hash64(((uint64_t)c2_ | ((uint64_t)c4_ << 8) | ((uint64_t)c6_ << 16)) ^ 0xbbbbULL);
        bh_[11] = hash64(((uint64_t)pl_col | ((uint64_t)pl_next << 8) | ((uint64_t)c1_ << 16) |
                          ((uint64_t)(col_ & 63) << 24)) ^ 0xccccULL);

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
    }

    inline void set_high_nibble_contexts() noexcept {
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
    }

    inline void set_low_nibble_contexts(int hi_c0) noexcept {
        uint64_t hn = (uint64_t)hi_c0 * 0x9e3779b97f4a7c15ULL;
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
    }

    inline void run_fw_forward() noexcept {
        fw_ran_this_byte_ = true;
        ++stats_.fw_fwd;
        uint8_t pl_col = (col_ < 512) ? prev_line_[col_] : 0;
        uint8_t pl_prev = (col_ >= 1 && col_ - 1 < 512) ? prev_line_[col_ - 1] : 0;
        fw_.predict_byte(c1_, c2_, c3_, c4_, w0_, w1_, wlen_, col_, pl_col, pl_prev);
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
    Config cfg_;
    uint32_t pos_ = 0;
    uint8_t c1_ = 0, c2_ = 0, c3_ = 0, c4_ = 0, c5_ = 0, c6_ = 0;
    int c0_ = 1;
    int c1_class_ = 0;
    int c1_is_sep_ = 1;
    uint32_t fast_o2_base_ = 0;

    bool started_fast_ = false;
    bool in_fast_path_ = false;
    bool bh_computed_ = false;
    bool fw_ran_this_byte_ = false;
    int heavy_nibble_ready_ = 0;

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
    alignas(16) int16_t in_[HEAVY_MODELS];
    alignas(16) int16_t meta_in_[8];
    alignas(16) int16_t fm_in_[4];

    DirectMap o0_, o1_, fast_o2_;
    NibbleHashModel o2_, o3_, o4_, o6_, o8_, o12_;
    NibbleHashModel word0_, word1_, word2_;
    NibbleHashModel sp13_, sp24_, rec0_;
    MatchModel match_;
    Tier0Scout scout_;
    IndirectModel icm_;
    MixerN<HEAVY_MODELS> mix0_, mix1_, mix2_;
    MixerN<8> meta_mix_;
    APM apm0_, apm1_;
    StateMap fast_match_sm_;
    FastMixer4 fast_mix_;
    APM fast_apm_;
    DeltaFastWeightMemory fw_;
    BlockStats stats_;
};

// ---------------------------------------------------------------------------
// Block-level encode / decode
// ---------------------------------------------------------------------------
static std::vector<uint8_t> compress_block(const uint8_t *in, uint32_t len, const Config &cfg, BlockStats &out_stats) {
    std::vector<uint8_t> out;
    out.reserve(len / 4 + 64);
    Predictor pred(in, cfg);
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
        pred.end_byte(b, true);
    }
    enc.finish();
    out_stats = pred.stats();
    return out;
}

static void decompress_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, const Config &cfg) {
    Predictor pred(out, cfg);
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
        pred.end_byte(b, false);
    }
}

// ---------------------------------------------------------------------------
// File framing
// ---------------------------------------------------------------------------
static void write_u32(std::vector<uint8_t> &buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
static void write_u64(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
static void write_f32(std::vector<uint8_t> &buf, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    write_u32(buf, u);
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
static float read_f32(const uint8_t *p) {
    uint32_t u = read_u32(p);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static constexpr size_t HEADER_FIXED_SIZE = 40;

static int run_compress(const std::string &inpath, const std::string &outpath,
                        int threads, const Config &cfg, uint64_t block_size, uint64_t max_bytes) {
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
    std::vector<BlockStats> blk_stats(nblocks);
    std::atomic<uint32_t> next_blk{0};
    int nworkers = (int)std::min<uint32_t>(threads, nblocks);
    std::vector<std::thread> workers;
    workers.reserve(nworkers);
    for (int w = 0; w < nworkers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                uint32_t bi = next_blk.fetch_add(1);
                if (bi >= nblocks) break;
                comp_blocks[bi] = compress_block(data.data() + ranges[bi].off, ranges[bi].len, cfg, blk_stats[bi]);
            }
        });
    }
    for (auto &th : workers) th.join();

    BlockStats agg{};
    for (const auto &s : blk_stats) {
        agg.total_bytes += s.total_bytes;
        agg.fast_start_bytes += s.fast_start_bytes;
        agg.fast_full_bytes += s.fast_full_bytes;
        agg.fast_bits += s.fast_bits;
        agg.total_bits += s.total_bits;
        agg.fw_fwd += s.fw_fwd;
        agg.fw_upd += s.fw_upd;
        agg.fw_loss_bits += s.fw_loss_bits;
    }

    std::vector<uint8_t> header;
    header.reserve(HEADER_FIXED_SIZE + nblocks * 8);
    write_u32(header, MAGIC);                      // 0..3
    header.push_back(FORMAT_VERSION);              // 4
    header.push_back((uint8_t)cfg.level);          // 5
    header.push_back((uint8_t)cfg.fast_thresh);    // 6
    header.push_back((uint8_t)cfg.fw_mode);        // 7
    header.push_back((uint8_t)cfg.meta_mixer);     // 8
    header.push_back((uint8_t)cfg.gate_mode);      // 9
    header.push_back(0);                           // 10
    header.push_back(0);                           // 11
    write_f32(header, cfg.conf_thresh);            // 12..15
    write_f32(header, cfg.surprise_thresh);        // 16..19
    write_f32(header, cfg.fw_lr);                  // 20..23
    write_f32(header, cfg.fw_decay);               // 24..27
    write_u64(header, fsize);                      // 28..35
    write_u32(header, nblocks);                    // 36..39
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
    double fast_start_pct = agg.total_bytes ? 100.0 * agg.fast_start_bytes / agg.total_bytes : 0.0;
    double fast_full_pct  = agg.total_bytes ? 100.0 * agg.fast_full_bytes / agg.total_bytes : 0.0;
    double fast_bit_pct   = agg.total_bits  ? 100.0 * agg.fast_bits / agg.total_bits : 0.0;
    double fw_bpb         = agg.fw_fwd      ? agg.fw_loss_bits / agg.fw_fwd : 0.0;
    double fw_upd_pct     = agg.fw_fwd      ? 100.0 * agg.fw_upd / agg.fw_fwd : 0.0;

    std::fprintf(stderr,
        "COMPRESSED raw=%llu comp=%llu (%.4f bpb, %.2f%%) T=%d g=%d c=%.2f fw=%d meta=%d surp=%.2f "
        "fast=%.1f%%(full=%.1f%%,bits=%.1f%%) fw_fwd=%llu(upd=%.1f%%,fw_bpb=%.3f) time=%.3fs (%.2f MB/s)\n",
        (unsigned long long)fsize, (unsigned long long)total_comp,
        fsize ? 8.0 * total_comp / fsize : 0.0,
        fsize ? 100.0 * total_comp / fsize : 0.0,
        cfg.fast_thresh, cfg.gate_mode, cfg.conf_thresh, cfg.fw_mode, cfg.meta_mixer, cfg.surprise_thresh,
        fast_start_pct, fast_full_pct, fast_bit_pct,
        (unsigned long long)agg.fw_fwd, fw_upd_pct, fw_bpb,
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
    if (csize < HEADER_FIXED_SIZE || read_u32(comp.data()) != MAGIC) {
        std::fprintf(stderr, "invalid exp_frontier archive\n");
        return 1;
    }
    if (comp[4] != FORMAT_VERSION) {
        std::fprintf(stderr, "unsupported format version %u\n", comp[4]);
        return 1;
    }
    Config cfg;
    cfg.level           = comp[5];
    cfg.fast_thresh     = comp[6];
    cfg.fw_mode         = comp[7];
    cfg.meta_mixer      = comp[8];
    cfg.gate_mode       = comp[9];
    cfg.conf_thresh     = read_f32(comp.data() + 12);
    cfg.surprise_thresh = read_f32(comp.data() + 16);
    cfg.fw_lr           = read_f32(comp.data() + 20);
    cfg.fw_decay        = read_f32(comp.data() + 24);
    uint64_t raw_size   = read_u64(comp.data() + 28);
    uint32_t nblocks    = read_u32(comp.data() + 36);

    size_t hdr_end = HEADER_FIXED_SIZE + (size_t)nblocks * 8;
    if (csize < hdr_end) { std::fprintf(stderr, "truncated archive header\n"); return 1; }

    struct BlockMeta { uint64_t raw_off; uint32_t raw_len; size_t comp_off; uint32_t comp_len; };
    std::vector<BlockMeta> metas(nblocks);
    uint64_t roff = 0;
    size_t coff = hdr_end;
    for (uint32_t i = 0; i < nblocks; ++i) {
        uint32_t rl = read_u32(comp.data() + HEADER_FIXED_SIZE + i * 8);
        uint32_t cl = read_u32(comp.data() + HEADER_FIXED_SIZE + 4 + i * 8);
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
                decompress_block(comp.data() + m.comp_off, m.comp_len, out.data() + m.raw_off, m.raw_len, cfg);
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
        "DECOMPRESSED comp=%zu raw=%llu T=%d g=%d c=%.2f fw=%d meta=%d time=%.3fs (%.2f MB/s)\n",
        csize, (unsigned long long)raw_size, cfg.fast_thresh, cfg.gate_mode, cfg.conf_thresh,
        cfg.fw_mode, cfg.meta_mixer, dt, raw_size / std::max(dt, 1e-9) / 1e6);
    return 0;
}

} // namespace pipr

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage: %s c|d <in> <out> [--threads N] [--level 0|1|2] [--block-mb M] [--max-bytes B]\n"
            "       [--fast-thresh T] [--gate 0|1] [--conf C] [--fw 0|1|2|3] [--meta 0|1]\n"
            "       [--surprise S] [--fw-lr L] [--fw-decay D]\n",
            argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::string inpath = argv[2];
    std::string outpath = argv[3];
    int threads = (int)std::thread::hardware_concurrency();
    if (threads < 1) threads = 1;
    pipr::Config cfg;
    uint64_t block_size = 0;
    uint64_t max_bytes = 0;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--level" && i + 1 < argc) cfg.level = std::atoi(argv[++i]);
        else if (a == "--block-mb" && i + 1 < argc) block_size = (uint64_t)std::atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (a == "--max-bytes" && i + 1 < argc) max_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (a == "--fast-thresh" && i + 1 < argc) cfg.fast_thresh = std::atoi(argv[++i]);
        else if (a == "--gate" && i + 1 < argc) cfg.gate_mode = std::atoi(argv[++i]);
        else if (a == "--conf" && i + 1 < argc) cfg.conf_thresh = (float)std::atof(argv[++i]);
        else if (a == "--fw" && i + 1 < argc) cfg.fw_mode = std::atoi(argv[++i]);
        else if (a == "--meta" && i + 1 < argc) cfg.meta_mixer = std::atoi(argv[++i]);
        else if (a == "--surprise" && i + 1 < argc) cfg.surprise_thresh = (float)std::atof(argv[++i]);
        else if (a == "--fw-lr" && i + 1 < argc) cfg.fw_lr = (float)std::atof(argv[++i]);
        else if (a == "--fw-decay" && i + 1 < argc) cfg.fw_decay = (float)std::atof(argv[++i]);
    }
    if (mode == "c") return pipr::run_compress(inpath, outpath, threads, cfg, block_size, max_bytes);
    if (mode == "d") return pipr::run_decompress(inpath, outpath, threads);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
