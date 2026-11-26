// pipr v2 R&D Track 4 — Blazing-Fast Self-Contained BWT + QLFC + Context-Mixing Codec (v3)
// 100% general-purpose, zero external libraries, bit-exact symmetric encode/decode.
// Architecture:
//   - Optional fast Order-4 LZP pre-filter (--lzp)
//   - Linear-time O(n) SA-IS suffix array construction -> Sentinel BWT
//   - 8-way MLP cache-friendly parallel-cursor Inverse BWT (packed 32-bit LF table)
//   - Multi-Scale Local-Window QLFC (4/8/16/64-run fast stationary trackers +
//     Multi-scale local symbol frequency + F-bucket Order-1 + BWT Order-1 + Run-Match)
//     + Optional Masked Byte-Level BWT-CM for cold ranks (--hot-k 0|1|2|4|8|16|255)
//   - Unbiased Rounding NEON 16-input Logistic Mixer + dense APM + 32-bit Range Coder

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
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define BWT_NEON 1
#else
#define BWT_NEON 0
#endif

namespace exp_bwt {

static constexpr uint32_t MAGIC = 0x54574250u; // "PBWT"
static constexpr uint8_t FORMAT_VERSION = 3;

static constexpr uint8_t FLAG_STORED     = 1 << 0;
static constexpr uint8_t FLAG_LZP        = 1 << 1;
static constexpr uint8_t FLAG_REVERSED   = 1 << 2;
static constexpr uint8_t FLAG_CHECKPOINT = 1 << 3;
static constexpr uint8_t FLAG_COUNTS     = 1 << 4;

struct Config {
    int threads = 1;
    uint64_t block_size = 0;
    uint64_t max_bytes = 0;
    bool use_lzp = false;
    int lzp_min_len = 64;
    int lzp_ht_bits = 18;
    bool reverse_bwt = false;
    bool use_counts = true;
    int rank_mode = 0;  // 0 = MTF, 1 = sticky MTF-1, 2 = fast WFC
    int hot_k = 255;    // 255 = pure QLFC, 0..16 = hybrid QLFC + Masked Byte-CM
    bool diag = false;
};

struct DiagStats {
    uint64_t runs = 0;
    uint64_t r0_cnt = 0, r1_cnt = 0, r2_7_cnt = 0, r8p_cnt = 0;
    uint64_t l1_cnt = 0, l2p_cnt = 0;
    double bits_re0 = 0, bits_re1 = 0, bits_re2p = 0, bits_rm = 0, bits_cold = 0;
    double bits_le0 = 0, bits_le1p = 0, bits_lm = 0;
    size_t hdr_bytes = 0;

    static inline double bit_cost(int bit, uint16_t p16) noexcept {
        double p = bit ? (p16 / 65536.0) : ((65536.0 - p16) / 65536.0);
        return -std::log2(std::max(p, 1e-9));
    }
};

static inline uint32_t hash32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline int ilog2_u32(uint32_t x) noexcept {
    return 31 - __builtin_clz(x);
}

struct Tables {
    std::array<int16_t, 4096> stretch12;
    std::array<int16_t, 65536> stretch16;
    std::array<uint16_t, 4096> squash16;
    std::array<uint16_t, 256> dt;
    std::array<uint16_t, 2048> rec_wt;

    Tables() {
        for (int i = 0; i < 4096; ++i) {
            double d = (i - 2048) / 256.0;
            double p = 1.0 / (1.0 + std::exp(-d));
            squash16[i] = (uint16_t)std::clamp((int)std::llround(p * 65536.0), 1, 65535);
        }
        for (int i = 0; i < 4096; ++i) {
            double p = (i + 0.5) / 4096.0;
            stretch12[i] = (int16_t)std::clamp((int)std::llround(std::log(p / (1.0 - p)) * 256.0), -2048, 2047);
        }
        for (int i = 0; i < 65536; ++i) {
            double p = (i + 0.5) / 65536.0;
            stretch16[i] = (int16_t)std::clamp((int)std::llround(std::log(p / (1.0 - p)) * 256.0), -2048, 2047);
        }
        for (int i = 0; i < 256; ++i) {
            dt[i] = (uint16_t)(16384 / (i + i + 3));
        }
        for (int i = 0; i < 2048; ++i) {
            rec_wt[i] = (uint16_t)std::max(1, (int)std::llround(4096.0 / std::pow(i + 1.0, 1.15)));
        }
    }

    inline uint16_t squash(int d) const noexcept {
        if (d < -2048) return 1;
        if (d > 2047) return 65535;
        return squash16[d + 2048];
    }

    inline int16_t ratio_to_logit(uint64_t num, uint64_t den) const noexcept {
        if (den == 0) return 0;
        uint32_t p12 = (uint32_t)((num * 4096ULL) / den);
        if (p12 > 4095) p12 = 4095;
        return stretch12[p12];
    }
};

static const Tables G_TAB;

// ---------------------------------------------------------------------------
// 32-bit Bit-Exact Range Coder (Mahoney-style, 16-bit probability)
// ---------------------------------------------------------------------------
class RangeEncoder {
public:
    explicit RangeEncoder(std::vector<uint8_t> &out) : out_(out) {}

    inline void encode(int bit, uint16_t p16) noexcept {
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        if (bit) x2_ = xmid;
        else     x1_ = xmid + 1;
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

    inline int decode(uint16_t p16) noexcept {
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        int bit = (x_ <= xmid) ? 1 : 0;
        if (bit) x2_ = xmid;
        else     x1_ = xmid + 1;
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
    uint32_t x1_ = 0, x2_ = 0xFFFFFFFFu, x_ = 0;
};

// ---------------------------------------------------------------------------
// Ultra-Fast Stationary Exponential Counter Map (16-bit, rate 2..7 -> 4..128 window)
// ---------------------------------------------------------------------------
class FastMap {
public:
    explicit FastMap(size_t n = 0, int rate = 3) : rate_(rate), t_(n, 32768u) {}

    inline int16_t logit(size_t cx) noexcept {
        cxt_ = cx;
        return G_TAB.stretch16[t_[cx]];
    }

    inline void update(int bit) noexcept {
        uint16_t &p = t_[cxt_];
        if (bit) p += (uint16_t)((65535u - p) >> rate_);
        else     p -= (uint16_t)(p >> rate_);
    }

private:
    int rate_;
    size_t cxt_ = 0;
    std::vector<uint16_t> t_;
};

// ---------------------------------------------------------------------------
// Adaptive Bit Map (Fast Laplace start + responsive capped EMA)
// ---------------------------------------------------------------------------
class AdaptiveBitMap {
public:
    explicit AdaptiveBitMap(size_t n = 0, int limit = 24, uint16_t init_p12 = 2048)
        : limit_(limit), t_(n, ((uint32_t)init_p12 << 20)) {}

    inline int16_t logit(size_t cx) noexcept {
        cxt_ = cx;
        return G_TAB.stretch12[t_[cx] >> 20];
    }

    inline void update(int bit) noexcept {
        uint32_t &val = t_[cxt_];
        uint32_t n = val & 255u;
        uint32_t pr = val >> 8;
        if ((int)n < limit_) ++n;
        int32_t target = bit ? ((1 << 24) - 1) : 0;
        int32_t err = target - (int32_t)pr;
        pr = (uint32_t)((int32_t)pr + (((int64_t)err * G_TAB.dt[n]) >> 14));
        val = (pr << 8) | n;
    }

private:
    int limit_;
    size_t cxt_ = 0;
    std::vector<uint32_t> t_;
};

// ---------------------------------------------------------------------------
// Stable Unbiased Rounding NEON 16-Input Logistic Mixer (+ learnable bias)
// ---------------------------------------------------------------------------
static constexpr int MIX_M = 16;

class Mixer16 {
public:
    explicit Mixer16(int num_contexts)
        : weights_(num_contexts * MIX_M, 128), bias_(num_contexts, 0) {}

    inline int predict(int cx, const int16_t *inputs) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * MIX_M];
        int32_t sum = (int32_t)bias_[cx] << 8; // bias scaled to match inputs (256/nat)
#if BWT_NEON
        int16x8_t x0 = vld1q_s16(inputs);
        int16x8_t w0 = vld1q_s16(w);
        int16x8_t x1 = vld1q_s16(inputs + 8);
        int16x8_t w1 = vld1q_s16(w + 8);
        int32x4_t acc = vmull_s16(vget_low_s16(x0), vget_low_s16(w0));
        acc = vmlal_s16(acc, vget_high_s16(x0), vget_high_s16(w0));
        acc = vmlal_s16(acc, vget_low_s16(x1), vget_low_s16(w1));
        acc = vmlal_s16(acc, vget_high_s16(x1), vget_high_s16(w1));
        sum += vaddvq_s32(acc);
#else
        for (int i = 0; i < MIX_M; ++i) sum += (int32_t)inputs[i] * (int32_t)w[i];
#endif
        int d = sum >> 11;
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    inline void update(int bit, const int16_t *inputs) noexcept {
        // Stable, unbiased rounding SGD: err in [-1024..1024], delta = round(x * err / 8192)
        int32_t err = ((bit ? 65536 : 0) - (int32_t)last_p16_) >> 6;
        if (err == 0) return;
        int16_t *w = &weights_[cxt_ * MIX_M];
        // Update bias
        int32_t bdelta = (err + (err > 0 ? 16 : -16)) >> 5;
        bias_[cxt_] = (int16_t)std::clamp((int32_t)bias_[cxt_] + bdelta, -16384, 16384);
#if BWT_NEON
        int32x4_t verr = vdupq_n_s32(err);
        for (int k = 0; k < 2; ++k) {
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t wv = vld1q_s16(w + k * 8);
            int32x4_t lo = vrshrq_n_s32(vmulq_s32(vmovl_s16(vget_low_s16(xv)), verr), 13);
            int32x4_t hi = vrshrq_n_s32(vmulq_s32(vmovl_s16(vget_high_s16(xv)), verr), 13);
            int16x8_t delta = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
            wv = vqaddq_s16(wv, delta);
            vst1q_s16(w + k * 8, wv);
        }
#else
        for (int i = 0; i < MIX_M; ++i) {
            int32_t prod = (int32_t)inputs[i] * err;
            int32_t delta = (prod + (1 << 12)) >> 13;
            w[i] = (int16_t)std::clamp((int32_t)w[i] + delta, -32768, 32767);
        }
#endif
    }

private:
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
    std::vector<int16_t> weights_;
    std::vector<int16_t> bias_;
};

// ---------------------------------------------------------------------------
// Dense Adaptive Probability Map (APM / SSE)
// ---------------------------------------------------------------------------
class APM {
public:
    explicit APM(int num_contexts, int rate = 5)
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
    std::vector<uint32_t> t_;
};

// ---------------------------------------------------------------------------
// Stage 1: Linear-Time O(n) SA-IS Suffix Array Construction
// ---------------------------------------------------------------------------
struct BitVec {
    std::vector<uint8_t> d;
    explicit BitVec(int32_t n) : d((n + 7) >> 3, 0) {}
    inline bool get(int32_t i) const noexcept { return (d[i >> 3] >> (i & 7)) & 1; }
    inline void set1(int32_t i) noexcept { d[i >> 3] |= (uint8_t)(1u << (i & 7)); }
};

template <typename CharT>
static inline void sais_get_buckets(const int32_t *cnt, int32_t *bkt, int32_t K, bool end) noexcept {
    int32_t sum = 0;
    if (end) {
        for (int32_t i = 0; i < K; ++i) { sum += cnt[i]; bkt[i] = sum; }
    } else {
        for (int32_t i = 0; i < K; ++i) { bkt[i] = sum; sum += cnt[i]; }
    }
}

template <typename CharT>
static void sais_induce(const CharT *s, int32_t *SA, int32_t n, int32_t K,
                        const BitVec &is_s, const int32_t *cnt, int32_t *bkt) {
    sais_get_buckets<CharT>(cnt, bkt, K, false);
    SA[bkt[s[n - 1]]++] = n - 1;
    for (int32_t i = 0; i < n; ++i) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && !is_s.get(j)) SA[bkt[s[j]]++] = j;
    }
    sais_get_buckets<CharT>(cnt, bkt, K, true);
    for (int32_t i = n - 1; i >= 0; --i) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && is_s.get(j)) SA[--bkt[s[j]]] = j;
    }
}

template <typename CharT>
static void sais_core(const CharT *s, int32_t *SA, int32_t n, int32_t K) {
    if (n <= 0) return;
    if (n == 1) { SA[0] = 0; return; }
    if (n == 2) {
        if (s[0] < s[1]) { SA[0] = 0; SA[1] = 1; }
        else { SA[0] = 1; SA[1] = 0; }
        return;
    }

    BitVec is_s(n);
    for (int32_t i = n - 2; i >= 0; --i) {
        if (s[i] < s[i + 1] || (s[i] == s[i + 1] && is_s.get(i + 1))) {
            is_s.set1(i);
        }
    }
    auto is_lms = [&](int32_t i) noexcept -> bool {
        return i > 0 && is_s.get(i) && !is_s.get(i - 1);
    };

    std::vector<int32_t> cnt(K, 0), bkt(K, 0);
    for (int32_t i = 0; i < n; ++i) ++cnt[s[i]];

    std::fill(SA, SA + n, -1);
    sais_get_buckets<CharT>(cnt.data(), bkt.data(), K, true);
    int32_t lms_count = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (is_lms(i)) { SA[--bkt[s[i]]] = i; ++lms_count; }
    }

    sais_induce<CharT>(s, SA, n, K, is_s, cnt.data(), bkt.data());
    if (lms_count == 0) return;

    int32_t m = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (is_lms(SA[i])) SA[m++] = SA[i];
    }

    std::fill(SA + m, SA + n, -1);
    int32_t name = 0, prev_p = -1;
    for (int32_t i = 0; i < m; ++i) {
        int32_t p = SA[i];
        if (prev_p != -1) {
            bool diff = false;
            for (int32_t d = 0; ; ++d) {
                int32_t a = p + d, b = prev_p + d;
                if (a == n || b == n) { diff = true; break; }
                if (s[a] != s[b] || is_s.get(a) != is_s.get(b)) { diff = true; break; }
                if (d > 0 && (is_lms(a) || is_lms(b))) break;
            }
            if (diff) ++name;
        }
        SA[m + (p >> 1)] = name;
        prev_p = p;
    }

    int32_t *s1 = SA + n - m;
    int32_t j = n - 1;
    for (int32_t i = n - 1; i >= m; --i) {
        if (SA[i] >= 0) SA[j--] = SA[i];
    }

    int32_t num_names = name + 1;
    if (num_names < m) {
        sais_core<int32_t>(s1, SA, m, num_names);
    } else {
        for (int32_t i = 0; i < m; ++i) SA[s1[i]] = i;
    }

    j = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (is_lms(i)) s1[j++] = i;
    }
    for (int32_t i = 0; i < m; ++i) SA[i] = s1[SA[i]];

    std::fill(SA + m, SA + n, -1);
    sais_get_buckets<CharT>(cnt.data(), bkt.data(), K, true);
    for (int32_t i = m - 1; i >= 0; --i) {
        int32_t p = SA[i];
        SA[i] = -1;
        SA[--bkt[s[p]]] = p;
    }
    sais_induce<CharT>(s, SA, n, K, is_s, cnt.data(), bkt.data());
}

// ---------------------------------------------------------------------------
// Forward & 8-Way Parallel-Cursor Inverse Sentinel BWT
// ---------------------------------------------------------------------------
struct BWTResult {
    std::vector<uint8_t> L;
    uint32_t primary_index = 0;
    bool has_checkpoints = false;
    std::array<uint32_t, 7> cp_idx{};
};

static BWTResult bwt_forward(const uint8_t *in, uint32_t n) {
    BWTResult res;
    res.L.resize(n);
    if (n == 0) return res;
    if (n == 1) { res.L[0] = in[0]; res.primary_index = 1; return res; }

    std::vector<int32_t> SA(n);
    sais_core<uint8_t>(in, SA.data(), (int32_t)n, 256);

    uint32_t chunk_shift = 0, chunk_mask = 0;
    if (n >= 4096) {
        res.has_checkpoints = true;
        chunk_shift = (uint32_t)ilog2_u32(n >> 3);
        chunk_mask = (1u << chunk_shift) - 1u;
    }

    res.L[0] = in[n - 1];
    uint32_t out_i = 1;
    if (res.has_checkpoints) {
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t s = (uint32_t)SA[i];
            if ((s & chunk_mask) == 0u) {
                if (s == 0u) { res.primary_index = i + 1; continue; }
                uint32_t k = (s >> chunk_shift) - 1u;
                if (k < 7u) res.cp_idx[k] = i + 1;
            }
            res.L[out_i++] = in[s - 1];
        }
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t s = (uint32_t)SA[i];
            if (s == 0u) { res.primary_index = i + 1; continue; }
            res.L[out_i++] = in[s - 1];
        }
    }
    return res;
}

static void bwt_inverse(const uint8_t *L, uint32_t n, uint32_t primary_index,
                        bool has_checkpoints, const std::array<uint32_t, 7> &cp_idx,
                        uint8_t *out) {
    if (n == 0) return;
    if (n == 1) { out[0] = L[0]; return; }

    uint32_t cnt[256] = {0};
    for (uint32_t i = 0; i < n; ++i) ++cnt[L[i]];

    uint32_t bkt[256];
    uint32_t sum = 1;
    for (int c = 0; c < 256; ++c) { bkt[c] = sum; sum += cnt[c]; }

    if (n < (1u << 24)) {
        std::vector<uint32_t> T(n + 1);
        for (uint32_t i = 0; i < primary_index; ++i) {
            uint8_t c = L[i];
            T[i] = (bkt[c]++ << 8) | c;
        }
        T[primary_index] = 0;
        for (uint32_t i = primary_index; i < n; ++i) {
            uint8_t c = L[i];
            T[i + 1] = (bkt[c]++ << 8) | c;
        }

        if (has_checkpoints && n >= 4096) {
            uint32_t chunk_shift = (uint32_t)ilog2_u32(n >> 3);
            uint32_t chunk = 1u << chunk_shift;
            uint32_t idx[8];
            uint8_t *dst[8];
            for (int j = 0; j < 7; ++j) {
                idx[j] = cp_idx[j];
                dst[j] = out + (uint32_t)(j + 1) * chunk;
            }
            idx[7] = 0;
            dst[7] = out + n;

            for (uint32_t s = 0; s < chunk; ++s) {
                uint32_t v0 = T[idx[0]]; *--dst[0] = (uint8_t)v0; idx[0] = v0 >> 8;
                uint32_t v1 = T[idx[1]]; *--dst[1] = (uint8_t)v1; idx[1] = v1 >> 8;
                uint32_t v2 = T[idx[2]]; *--dst[2] = (uint8_t)v2; idx[2] = v2 >> 8;
                uint32_t v3 = T[idx[3]]; *--dst[3] = (uint8_t)v3; idx[3] = v3 >> 8;
                uint32_t v4 = T[idx[4]]; *--dst[4] = (uint8_t)v4; idx[4] = v4 >> 8;
                uint32_t v5 = T[idx[5]]; *--dst[5] = (uint8_t)v5; idx[5] = v5 >> 8;
                uint32_t v6 = T[idx[6]]; *--dst[6] = (uint8_t)v6; idx[6] = v6 >> 8;
                uint32_t v7 = T[idx[7]]; *--dst[7] = (uint8_t)v7; idx[7] = v7 >> 8;
            }
            uint32_t rem = n - 8u * chunk;
            uint32_t i7 = idx[7];
            uint8_t *d7 = dst[7];
            for (uint32_t s = 0; s < rem; ++s) {
                uint32_t v = T[i7];
                *--d7 = (uint8_t)v;
                i7 = v >> 8;
            }
        } else {
            uint32_t idx = 0;
            for (uint32_t k = n; k > 0; --k) {
                uint32_t v = T[idx];
                out[k - 1] = (uint8_t)v;
                idx = v >> 8;
            }
        }
    } else {
        std::vector<uint32_t> LF(n + 1);
        std::vector<uint8_t> ch(n + 1);
        for (uint32_t i = 0; i < primary_index; ++i) {
            uint8_t c = L[i];
            LF[i] = bkt[c]++;
            ch[i] = c;
        }
        LF[primary_index] = 0;
        ch[primary_index] = 0;
        for (uint32_t i = primary_index; i < n; ++i) {
            uint8_t c = L[i];
            LF[i + 1] = bkt[c]++;
            ch[i + 1] = c;
        }
        if (has_checkpoints && n >= 4096) {
            uint32_t chunk_shift = (uint32_t)ilog2_u32(n >> 3);
            uint32_t chunk = 1u << chunk_shift;
            uint32_t idx[8];
            uint8_t *dst[8];
            for (int j = 0; j < 7; ++j) {
                idx[j] = cp_idx[j];
                dst[j] = out + (uint32_t)(j + 1) * chunk;
            }
            idx[7] = 0;
            dst[7] = out + n;
            for (uint32_t s = 0; s < chunk; ++s) {
                for (int j = 0; j < 8; ++j) {
                    uint32_t p = idx[j];
                    *--dst[j] = ch[p];
                    idx[j] = LF[p];
                }
            }
            uint32_t rem = n - 8u * chunk;
            uint32_t i7 = idx[7];
            uint8_t *d7 = dst[7];
            for (uint32_t s = 0; s < rem; ++s) {
                *--d7 = ch[i7];
                i7 = LF[i7];
            }
        } else {
            uint32_t idx = 0;
            for (uint32_t k = n; k > 0; --k) {
                out[k - 1] = ch[idx];
                idx = LF[idx];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Optional Stage 0: Fast Symmetric LZP Pre-Filter (Order-4 Hash)
// ---------------------------------------------------------------------------
struct LZPResult {
    bool applied = false;
    uint8_t esc = 0, min_len = 64, ht_bits = 18;
    std::vector<uint8_t> data;
};

static LZPResult lzp_encode(const uint8_t *in, uint32_t n, int min_len, int ht_bits) {
    LZPResult res;
    if (n < 1024) return res;
    min_len = std::clamp(min_len, 8, 255);
    ht_bits = std::clamp(ht_bits, 12, 22);

    uint32_t freq[256] = {0};
    for (uint32_t i = 0; i < n; ++i) ++freq[in[i]];
    uint8_t esc = 0;
    for (int c = 1; c < 256; ++c) if (freq[c] < freq[esc]) esc = (uint8_t)c;

    uint32_t mask = (1u << ht_bits) - 1u;
    std::vector<uint32_t> ht(1u << ht_bits, 0);
    std::vector<uint8_t> out;
    out.reserve(n);
    for (uint32_t i = 0; i < 4; ++i) out.push_back(in[i]);

    uint32_t pos = 4;
    while (pos < n) {
        uint32_t w4;
        std::memcpy(&w4, in + pos - 4, 4);
        uint32_t h = hash32(w4) & mask;
        uint32_t ref = ht[h];
        ht[h] = pos;

        bool matched = false;
        if (ref >= 4 && ref < pos) {
            uint32_t rw4;
            std::memcpy(&rw4, in + ref - 4, 4);
            if (rw4 == w4 && pos + (uint32_t)min_len <= n) {
                uint64_t a8, b8;
                std::memcpy(&a8, in + pos, 8);
                std::memcpy(&b8, in + ref, 8);
                if (a8 == b8) {
                    uint32_t ml = 8, max_ml = n - pos;
                    while (ml + 8 <= max_ml) {
                        std::memcpy(&a8, in + pos + ml, 8);
                        std::memcpy(&b8, in + ref + ml, 8);
                        if (a8 != b8) break;
                        ml += 8;
                    }
                    while (ml < max_ml && in[pos + ml] == in[ref + ml]) ++ml;
                    if (ml >= (uint32_t)min_len) {
                        out.push_back(esc);
                        uint32_t rem = ml - (uint32_t)min_len;
                        while (rem >= 254) { out.push_back(255); rem -= 254; }
                        out.push_back((uint8_t)(rem + 1));
                        pos += ml;
                        matched = true;
                    }
                }
            }
        }
        if (!matched) {
            uint8_t b = in[pos++];
            out.push_back(b);
            if (b == esc) out.push_back(0);
        }
        if (out.size() >= n - 64) return res;
    }

    if (out.size() < n - (n >> 6)) {
        res.applied = true;
        res.esc = esc;
        res.min_len = (uint8_t)min_len;
        res.ht_bits = (uint8_t)ht_bits;
        res.data = std::move(out);
    }
    return res;
}

static bool lzp_decode(const uint8_t *in, uint32_t in_len, uint8_t esc,
                       uint8_t min_len, uint8_t ht_bits, uint8_t *out, uint32_t raw_len) {
    if (in_len < 4 || raw_len < 4) return false;
    uint32_t mask = (1u << ht_bits) - 1u;
    std::vector<uint32_t> ht(1u << ht_bits, 0);

    for (uint32_t i = 0; i < 4; ++i) out[i] = in[i];
    uint32_t ip = 4, pos = 4;
    while (pos < raw_len) {
        if (ip >= in_len) return false;
        uint32_t w4;
        std::memcpy(&w4, out + pos - 4, 4);
        uint32_t h = hash32(w4) & mask;
        uint32_t ref = ht[h];
        ht[h] = pos;

        uint8_t b = in[ip++];
        if (b != esc) {
            out[pos++] = b;
        } else {
            if (ip >= in_len) return false;
            uint8_t c = in[ip++];
            if (c == 0) {
                out[pos++] = esc;
            } else {
                uint32_t ml = min_len;
                while (c == 255) {
                    ml += 254;
                    if (ip >= in_len) return false;
                    c = in[ip++];
                }
                ml += (uint32_t)(c - 1);
                if (ref < 4 || ref >= pos || pos + ml > raw_len) return false;
                for (uint32_t k = 0; k < ml; ++k) out[pos + k] = out[ref + k];
                pos += ml;
            }
        }
    }
    return ip == in_len;
}

// ---------------------------------------------------------------------------
// Stage 2: Multi-Scale Local-Window QLFC + Hybrid Masked Byte-CM (v3)
// ---------------------------------------------------------------------------
static inline uint8_t byte_class16(uint8_t c) noexcept {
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
    if (c == 0) return 11;
    if (c < 32) return 12;
    if (c < 128) return 13;
    if (c < 192) return 14;
    return 15;
}

struct BitSet256 {
    uint64_t w[4] = {0, 0, 0, 0};
    inline void set(uint8_t c) noexcept { w[c >> 6] |= (1ULL << (c & 63)); }
    inline void clear(uint8_t c) noexcept { w[c >> 6] &= ~(1ULL << (c & 63)); }
    inline bool test(uint8_t c) const noexcept { return (w[c >> 6] >> (c & 63)) & 1ULL; }
};

class QLFCCoder {
public:
    QLFCCoder(const std::array<uint8_t, 256> &alphabet, int alpha_size,
              uint32_t n, uint32_t primary_index,
              bool has_counts, const std::array<uint32_t, 256> &counts,
              int rank_mode, int hot_k, DiagStats *diag = nullptr)
        : alpha_size_(alpha_size),
          active_len_(alpha_size),
          n_(n),
          primary_index_(primary_index),
          has_counts_(has_counts),
          rem_(counts),
          rank_mode_(rank_mode),
          hot_k_(hot_k),
          diag_(diag),
          // Rank exponent models (e in 0..9: exact 0,1,2,3 then 4..7, 8..15, ..., 128..254)
          re_o0_vf_(10, 2),                // 4-run local window!
          re_o0_f_(10, 3),                 // 8-run local window!
          re_o0_m_(10, 4),                 // 16-run local window!
          re_o0_s_(10, 6),                 // 64-run local window!
          re_dfast_(10 * 4 * 4, 3),        // 160 dense fast!
          re_ema_f_(10 * 8 * 4, 4),        // 320 dense fast!
          re_hist_(10 * 8 * 4 * 4, 24),    // 1280
          re_len_(10 * 8 * 8 * 4, 24),     // 2560
          re_psym_(256 * 10, 20),          // 2560
          re_fsym_(256 * 10, 20),          // 2560
          re_pair_(256 * 256, 18),         // 65536 (for e<=3 exact cand_[e]!)
          rmix0_(10 * 8 * 4),              // 320
          rmix1_(10 * 2 * 4 * 4),          // 320
          rapm_(10 * 8, 5),                // 80 dense!
          // Rank mantissa models (ec in 0..5 for buckets 4..7 .. 128..254)
          rm_o0_vf_(6 * 8, 2),
          rm_o0_f_(6 * 8, 3),
          rm_o0_m_(6 * 8, 4),
          rm_o0_s_(6 * 8, 6),
          rm_tree_(6 * 128, 24),
          rm_ema_(6 * 8 * 8, 4),           // fast!
          rm_prank_(6 * 8 * 8, 24),
          rm_psym_(64 * 6 * 8, 24),
          rm_mix_(6 * 8),
          rm_apm_(6 * 4, 5),
          // Cold symbol Masked Byte-CM (allocated only when hot_k < 255)
          bc_o0_vf_(hot_k < 255 ? 256 : 0, 2),
          bc_o0_f_(hot_k < 255 ? 256 : 0, 3),
          bc_o0_m_(hot_k < 255 ? 256 : 0, 4),
          bc_o0_s_(hot_k < 255 ? 256 : 0, 6),
          bc_o1_(hot_k < 255 ? 65536 : 0, 20),
          bc_f1_(hot_k < 255 ? 65536 : 0, 20),
          bc_o2_(hot_k < 255 ? 65536 : 0, 16),
          bc_fo1_(hot_k < 255 ? 65536 : 0, 16),
          bc_mix0_(hot_k < 255 ? 8 * 8 : 1),
          bc_mix1_(hot_k < 255 ? 64 : 1),
          bc_apm_(hot_k < 255 ? 64 : 1, 5),
          // Run-length exponent models (e=0:1, e=1:2, e=2:3, e=3:4..7, e=4:8..15, ..., ec in 0..15)
          le_o0_vf_(16, 2),                // 4-run local window!
          le_o0_f_(16, 3),                 // 8-run local window!
          le_o0_m_(16, 4),                 // 16-run local window!
          le_o0_s_(16, 6),                 // 64-run local window!
          le_symf_(256 * 16, 3),           // FAST per-symbol!
          le_syms_(256 * 16, 36),          // SLOW per-symbol!
          le_rankf_(8 * 16, 3),            // FAST per-rank!
          le_ranks_(16 * 16, 32),          // SLOW per-rank!
          le_ema_(16 * 8 * 16, 20),        // 2048
          le_symlen_(8 * 8 * 16, 20),      // 1024
          le_hist_(8 * 4 * 4 * 16, 20),    // 2048
          le_fsym_(256 * 16, 20),          // 4096
          le_hfsym_(32768, 16),            // 32768
          le_hpsym_(32768, 16),            // 32768
          le_dist_(8 * 8 * 16, 20),        // 1024
          le_bprf_(16 * 16, 20),           // 256
          lmix0_(16 * 8),                  // 128
          lmix1_(16 * 8),                  // 128
          lapm_(8 * 8, 5),                 // 64 dense!
          // Run-length mantissa models (for len >= 4: exp_m = e - 3 in 0..15)
          lm_o0_vf_(8 * 4, 2),
          lm_o0_f_(8 * 4, 3),
          lm_o0_m_(8 * 4, 4),
          lm_o0_s_(8 * 4, 6),
          lm_tree_(16 * 32, 28),
          lm_sym_(256 * 4 * 4, 22),
          lm_fsym_(256 * 4 * 4, 22),
          lm_rank_(8 * 8 * 4 * 8, 22),
          lm_ema_(8 * 8 * 4, 4),           // fast!
          lm_plen_(8 * 8 * 4, 22),
          lm_slen_(8 * 8 * 4, 22),
          lm_bprf_(16 * 8 * 4, 22),
          lm_dist_(8 * 8 * 4, 22),
          lm_frem_(8 * 8 * 4, 22),
          lm_mix_(8 * 4),
          lm_apm_(8 * 4, 5),
          trans_(256 * 256, 0),
          rm_ht_(65536, 0)
    {
        for (int i = 0; i < alpha_size; ++i) {
            cand_[i] = alphabet[i];
            avail_.set(alphabet[i]);
        }
        freq_vfast_.fill(0);
        freq_fast_.fill(0);
        freq_med_.fill(0);
        freq_in_F_.fill(0);
        bytes_in_F_.fill(0);
        run_cnt_.fill(0);
        trans_sum_.fill(0);
        last_run_id_.fill(0);
        last_end_pos_.fill(0);
        last_len_exp_sym_.fill(0);
        ema_len_sym_.fill(0);
        run_syms_.reserve(std::min<uint32_t>(n / 3 + 64, 2000000));
        run_lens_.reserve(std::min<uint32_t>(n / 3 + 64, 2000000));

        if (has_counts_) {
            uint32_t sum = 1;
            for (int c = 0; c < 256; ++c) {
                f_end_[c] = sum + counts[c];
                sum += counts[c];
            }
            cur_f_sym_ = 0;
            while (cur_f_sym_ < 255 && f_end_[cur_f_sym_] <= 1) ++cur_f_sym_;
            sum_rem_ = n;
        }
    }

    template <bool ENCODE, typename Coder>
    void process_block(uint8_t *L, Coder &coder) {
        if (n_ == 0 || alpha_size_ <= 1) {
            if constexpr (!ENCODE) {
                if (n_ > 0 && alpha_size_ == 1) std::memset(L, cand_[0], n_);
            }
            return;
        }

        uint32_t pos = 0;

        // First run
        uint8_t s0 = 0;
        int idx0 = 0;
        if constexpr (ENCODE) {
            s0 = L[0];
            for (int i = 0; i < alpha_size_; ++i) {
                if (cand_[i] == s0) { idx0 = i; break; }
            }
            code_uniform<true>(coder, idx0, alpha_size_);
        } else {
            idx0 = code_uniform<false>(coder, 0, alpha_size_);
            s0 = cand_[idx0];
        }
        for (int i = idx0; i + 1 < active_len_; ++i) cand_[i] = cand_[i + 1];
        --active_len_;
        avail_.clear(s0);

        uint32_t max_len0 = has_counts_ ? rem_[s0] : n_;
        uint32_t len0 = 1;
        if constexpr (ENCODE) {
            while (pos + len0 < n_ && L[pos + len0] == s0) ++len0;
            code_run_length<true>(coder, s0, 0, len0, max_len0, pos);
        } else {
            len0 = code_run_length<false>(coder, s0, 0, 0, max_len0, pos);
            std::memset(L + pos, s0, len0);
        }
        pos += len0;
        if (has_counts_) { rem_[s0] -= len0; sum_rem_ -= len0; }
        update_after_first_run(s0, len0, pos);

        while (pos < n_) {
            update_f_sym(pos);

            if (active_len_ == 1 && has_counts_ && rem_[prev_sym_] == 0) {
                uint8_t sk = cand_[0];
                if constexpr (!ENCODE) std::memset(L + pos, sk, n_ - pos);
                pos = n_;
                break;
            }

            int rank = 0;
            uint8_t sk = 0;
            if constexpr (ENCODE) {
                sk = L[pos];
                for (int i = 0; i < active_len_; ++i) {
                    if (cand_[i] == sk) { rank = i; break; }
                }
                code_symbol<true>(coder, sk, rank);
            } else {
                sk = code_symbol<false>(coder, 0, 0);
                for (int i = 0; i < active_len_; ++i) {
                    if (cand_[i] == sk) { rank = i; break; }
                }
            }

            uint32_t max_len = has_counts_ ? rem_[sk] : (n_ - pos);
            uint32_t len = 1;
            if constexpr (ENCODE) {
                while (pos + len < n_ && L[pos + len] == sk) ++len;
                code_run_length<true>(coder, sk, rank, len, max_len, pos);
            } else {
                len = code_run_length<false>(coder, sk, rank, 0, max_len, pos);
                std::memset(L + pos, sk, len);
            }

            pos += len;
            if (has_counts_) { rem_[sk] -= len; sum_rem_ -= len; }
            update_after_run(sk, rank, len, pos);
        }
    }

private:
    inline void update_f_sym(uint32_t pos) noexcept {
        if (!has_counts_) { f_changed_ = false; f_rem_ = 0; return; }
        uint32_t full_pos = (pos < primary_index_) ? pos : (pos + 1);
        if (full_pos == 0) { f_changed_ = false; f_rem_ = 1; return; }
        uint8_t old_f = cur_f_sym_;
        while (cur_f_sym_ < 255 && full_pos >= f_end_[cur_f_sym_]) ++cur_f_sym_;
        f_changed_ = (cur_f_sym_ != old_f);
        if (f_changed_) {
            freq_in_F_.fill(0);
            bytes_in_F_.fill(0);
            sum_in_F_ = 0;
        }
        f_rem_ = (f_end_[cur_f_sym_] > full_pos) ? (f_end_[cur_f_sym_] - full_pos) : 1;
    }

    template <bool ENCODE, typename Coder>
    int code_uniform(Coder &coder, int val, int limit) noexcept {
        int lo = 0, hi = limit - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            int bit;
            if constexpr (ENCODE) { bit = (val > mid) ? 1 : 0; coder.encode(bit, 32768); }
            else { bit = coder.decode(32768); }
            if (bit) lo = mid + 1; else hi = mid;
        }
        return lo;
    }

    // Exact unary for 0, 1, 2, 3, then power-of-2 buckets:
    // e=0: {0}, e=1: {1}, e=2: {2}, e=3: {3}, e=4: {4..7}, e=5: {8..15}, ..., e=9: {128..254}
    static inline int rank_to_exp(int r) noexcept {
        if (r < 4) return r;
        return 2 + ilog2_u32((uint32_t)r); // 4..7->4, 8..15->5, ..., 128..254->9
    }

    static inline void rank_exp_bounds(int e, int max_rank, int &lo, int &hi) noexcept {
        if (e < 4) { lo = e; hi = e; }
        else { lo = 1 << (e - 2); hi = std::min((1 << (e - 1)) - 1, max_rank); }
    }

    // Exact unary for len=1, 2, 3, then power-of-2 buckets:
    // e=0: {1}, e=1: {2}, e=2: {3}, e=3: {4..7}, e=4: {8..15}, ...
    static inline int len_to_exp(uint32_t len) noexcept {
        if (len <= 3) return (int)(len - 1);
        return 1 + ilog2_u32(len); // 4..7->3, 8..15->4, ...
    }

    static inline int rank_q8(int r) noexcept {
        if (r == 0) return 0;
        if (r == 1) return 1;
        if (r <= 3) return 2;
        if (r <= 7) return 3;
        if (r <= 15) return 4;
        if (r <= 31) return 5;
        if (r <= 63) return 6;
        return 7;
    }

    static inline int rank_q16(int r) noexcept {
        if (r < 8) return r;
        if (r < 12) return 8;
        if (r < 16) return 9;
        if (r < 24) return 10;
        if (r < 32) return 11;
        if (r < 48) return 12;
        if (r < 64) return 13;
        if (r < 128) return 14;
        return 15;
    }

    inline uint16_t recency_weight(uint8_t sym) const noexcept {
        uint32_t last = last_run_id_[sym];
        if (last == 0) return 1;
        uint32_t dist = run_id_ - last;
        return (dist < 2048) ? G_TAB.rec_wt[dist] : 1;
    }

    inline int16_t run_match_logit(bool in_left, bool in_right) const noexcept {
        if (rm_len_ < 2 || in_left == in_right) return 0;
        int mag = std::min(1600, 350 + rm_len_ * 140);
        return (int16_t)(in_right ? mag : -mag);
    }

    // --- Symbol Coding: Multi-Scale Local-Window QLFC + Optional Cold Byte-CM ---
    template <bool ENCODE, typename Coder>
    uint8_t code_symbol(Coder &coder, uint8_t true_sym, int true_rank) noexcept {
        int max_rank = active_len_ - 1;
        if (max_rank <= 0) return cand_[0];

        int eff_hot_k = (hot_k_ >= 255) ? active_len_ : std::min(hot_k_, active_len_);
        if (eff_hot_k == 0) return code_cold_byte<ENCODE>(coder, true_sym, 0);

        bool has_cold = (eff_hot_k < active_len_);
        // If has_cold, test exponents covering [0 .. eff_hot_k - 1]
        int max_hot_exp = has_cold ? rank_to_exp(eff_hot_k) : rank_to_exp(max_rank);

        uint64_t rem_vf = sum_vfast_ - freq_vfast_[prev_sym_];
        uint64_t rem_f  = sum_fast_  - freq_fast_[prev_sym_];
        uint64_t rem_F  = has_counts_ ? (sum_in_F_ - freq_in_F_[prev_sym_]) : 0;
        const uint16_t *trow = &trans_[(size_t)prev_sym_ << 8];
        uint64_t rem_T  = trans_sum_[prev_sym_] - trow[prev_sym_];
        uint64_t rem_G  = has_counts_ ? (sum_rem_ - rem_[prev_sym_]) : 0;

        int ema_rf_q8 = std::clamp(ema_rank_fast_ >> 6, 0, 7);
        int ema_lf_q4 = std::clamp(ema_len_fast_ >> 7, 0, 3);
        int pr0_q8 = rank_q8(prev_rank_);
        int pr0_q4 = std::min(pr0_q8, 3);
        int pr1_q4 = std::min(rank_q8(prev_rank2_), 3);
        int pr2_q4 = std::min(rank_q8(prev_rank3_), 3);
        int srs = std::min(same_rank_streak_, 3);
        int pl_q8 = std::min(prev_len_exp_, 7);
        int pl_q4 = std::min(prev_len_exp_, 3);
        int l1s = std::min(l1_streak_, 3);
        bool rm_active = (rm_len_ >= 2 && avail_.test(rm_exp_sym_));

        int exp = 0;
        for (int e = 0; e < max_hot_exp; ++e) {
            int lo, hi;
            rank_exp_bounds(e, max_rank, lo, hi);
            if (has_cold && hi >= eff_hot_k) hi = eff_hot_k - 1;

            uint64_t sL_vf = 0, sL_f = 0, sL_F = 0, sL_T = 0, sL_G = 0, sL_rec = 0;
            bool rm_in_L = false;
            for (int i = lo; i <= hi; ++i) {
                uint8_t c = cand_[i];
                sL_vf  += freq_vfast_[c];
                sL_f   += freq_fast_[c];
                sL_F   += freq_in_F_[c];
                sL_T   += trow[c];
                sL_G   += rem_[c];
                sL_rec += recency_weight(c);
                if (rm_active && c == rm_exp_sym_) rm_in_L = true;
            }
            uint64_t sR_vf = (rem_vf > sL_vf) ? (rem_vf - sL_vf) : 0;
            uint64_t sR_f  = (rem_f  > sL_f)  ? (rem_f  - sL_f)  : 0;
            uint64_t sR_F  = (rem_F  > sL_F)  ? (rem_F  - sL_F)  : 0;
            uint64_t sR_T  = (rem_T  > sL_T)  ? (rem_T  - sL_T)  : 0;
            uint64_t sR_G  = (rem_G  > sL_G)  ? (rem_G  - sL_G)  : 0;

            int cntL = hi - lo + 1;
            int cntR = max_rank - hi;
            int ec = std::min(e, 9);

            int cx_df   = (ec * 16) + ((pr0_q4 << 2) | srs);
            int cx_emaf = (ec * 32) + ((ema_rf_q8 << 2) | ema_lf_q4);
            int cx_hist = (ec * 128) + ((pr0_q8 << 4) | (pr1_q4 << 2) | pr2_q4);
            int cx_len  = (ec * 256) + ((pl_q8 << 5) | (pr0_q8 << 2) | l1s);
            int cx_psym = (int)prev_sym_ * 10 + ec;
            int cx_fsym = (int)cur_f_sym_ * 10 + ec;
            int cx_pair = ((int)prev_sym_ << 8) | cand_[lo];

            int16_t rec_logit = 0;
            if (e > 3) {
                uint64_t sR_rec = 0;
                int r_end = std::min(hi + 24, max_rank);
                for (int i = hi + 1; i <= r_end; ++i) sR_rec += recency_weight(cand_[i]);
                if (max_rank > r_end) sR_rec += (uint64_t)(max_rank - r_end);
                rec_logit = G_TAB.ratio_to_logit(sR_rec + 4ULL * cntR, sL_rec + sR_rec + 4ULL * (cntL + cntR));
            }

            alignas(16) int16_t in[16] = {};
            in[0]  = re_o0_vf_.logit(ec);
            in[1]  = re_o0_f_.logit(ec);
            in[2]  = re_o0_m_.logit(ec);
            in[3]  = re_o0_s_.logit(ec);
            in[4]  = G_TAB.ratio_to_logit(sR_vf + 8ULL * cntR, sL_vf + sR_vf + 8ULL * (cntL + cntR));
            in[5]  = G_TAB.ratio_to_logit(sR_f  + 4ULL * cntR, sL_f  + sR_f  + 4ULL * (cntL + cntR));
            in[6]  = has_counts_ ? G_TAB.ratio_to_logit(sR_F * 16ULL + cntR, (sL_F + sR_F) * 16ULL + (cntL + cntR)) : 0;
            in[7]  = G_TAB.ratio_to_logit(sR_T * 2ULL + cntR, (sL_T + sR_T) * 2ULL + (cntL + cntR));
            in[8]  = re_dfast_.logit(cx_df);
            in[9]  = re_ema_f_.logit(cx_emaf);
            in[10] = re_hist_.logit(cx_hist);
            in[11] = re_len_.logit(cx_len);
            in[12] = re_psym_.logit(cx_psym);
            in[13] = has_counts_ ? re_fsym_.logit(cx_fsym) : in[9];
            in[14] = (e <= 3) ? re_pair_.logit(cx_pair) : rec_logit;
            in[15] = rm_active ? run_match_logit(rm_in_L, !rm_in_L)
                               : (has_counts_ ? G_TAB.ratio_to_logit(sR_G, sL_G + sR_G) : 0);

            int mcx0 = ec * 32 + ((ema_rf_q8 << 2) | pr0_q4);
            int mcx1 = ec * 32 + (((f_changed_ ? 1 : 0) << 4) | (srs << 2) | pl_q4);
            int acx  = ec * 8 + ema_rf_q8;

            int d0 = rmix0_.predict(mcx0, in);
            int d1 = rmix1_.predict(mcx1, in);
            int d_mix = (d0 * 3 + d1 * 2) / 5;
            uint16_t p_mix = G_TAB.squash(d_mix);
            uint16_t p_apm = rapm_.p(d_mix, acx);
            uint16_t p_final = (uint16_t)std::clamp<uint32_t>(((uint32_t)p_mix + (uint32_t)p_apm * 2u) / 3u, 1, 65535);

            int bit;
            if constexpr (ENCODE) {
                bit = (true_rank > hi) ? 1 : 0;
                coder.encode(bit, p_final);
                if (diag_) {
                    double bc = DiagStats::bit_cost(bit, p_final);
                    if (e == 0) diag_->bits_re0 += bc;
                    else if (e == 1) diag_->bits_re1 += bc;
                    else diag_->bits_re2p += bc;
                }
            } else {
                bit = coder.decode(p_final);
            }

            re_o0_vf_.update(bit);
            re_o0_f_.update(bit);
            re_o0_m_.update(bit);
            re_o0_s_.update(bit);
            re_dfast_.update(bit);
            re_ema_f_.update(bit);
            re_hist_.update(bit);
            re_len_.update(bit);
            re_psym_.update(bit);
            if (has_counts_) re_fsym_.update(bit);
            if (e <= 3) re_pair_.update(bit);
            rmix0_.update(bit, in);
            rmix1_.update(bit, in);
            rapm_.update(bit);

            rem_vf = sR_vf; rem_f = sR_f; rem_F = sR_F; rem_T = sR_T; rem_G = sR_G;
            if (rm_in_L) rm_active = false;

            if (bit == 0) { exp = e; goto done_hot_exp; }
        }
        if (has_cold) return code_cold_byte<ENCODE>(coder, true_sym, eff_hot_k);
        exp = max_hot_exp;

    done_hot_exp:
        if (exp < 4) return cand_[exp];

        // Mantissa bits for rank in [lo .. hi] (e >= 4 -> 4..7, 8..15, ..., 128..254)
        int lo, hi;
        rank_exp_bounds(exp, max_rank, lo, hi);
        if (has_cold && hi >= eff_hot_k) hi = eff_hot_k - 1;

        int ec = std::min(exp - 4, 5); // 0..5
        int nbits = exp - 2;           // e=4 -> 2 bits (4..7), ..., e=9 -> 7 bits (128..254)
        int sub_ctx = 1;

        for (int mb = nbits - 1; mb >= 0; --mb) {
            int mid = lo + (1 << mb) - 1;
            if (mid >= hi) { sub_ctx <<= 1; continue; }

            uint64_t lVF = 0, rVF = 0, lF = 0, rF = 0, lM = 0, rM = 0;
            uint64_t lInF = 0, rInF = 0, lT = 0, rT = 0, lG = 0, rG = 0;
            uint64_t lRec = 0, rRec = 0;
            bool rmL = false, rmR = false;

            for (int i = lo; i <= mid; ++i) {
                uint8_t c = cand_[i];
                lVF  += freq_vfast_[c]; lF += freq_fast_[c]; lM += freq_med_[c];
                lInF += freq_in_F_[c];  lT += trow[c];       lG += rem_[c];
                lRec += recency_weight(c);
                if (rm_active && c == rm_exp_sym_) rmL = true;
            }
            for (int i = mid + 1; i <= hi; ++i) {
                uint8_t c = cand_[i];
                rVF  += freq_vfast_[c]; rF += freq_fast_[c]; rM += freq_med_[c];
                rInF += freq_in_F_[c];  rT += trow[c];       rG += rem_[c];
                rRec += recency_weight(c);
                if (rm_active && c == rm_exp_sym_) rmR = true;
            }

            int cntL = mid - lo + 1, cntR = hi - mid;
            int msb_idx = (nbits - 1) - mb;
            int mb_c = std::min(msb_idx, 7);
            int mb_c4 = std::min(msb_idx, 3);
            int o0_cx = ec * 8 + mb_c;
            int tree_sub = (msb_idx < 4) ? sub_ctx : (16 + msb_idx);

            alignas(16) int16_t in[16] = {};
            in[0]  = rm_o0_vf_.logit(o0_cx);
            in[1]  = rm_o0_f_.logit(o0_cx);
            in[2]  = rm_o0_m_.logit(o0_cx);
            in[3]  = rm_o0_s_.logit(o0_cx);
            in[4]  = G_TAB.ratio_to_logit(rVF + 8ULL * cntR, lVF + rVF + 8ULL * (cntL + cntR));
            in[5]  = G_TAB.ratio_to_logit(rF  + 4ULL * cntR, lF  + rF  + 4ULL * (cntL + cntR));
            in[6]  = G_TAB.ratio_to_logit(rM  + 2ULL * cntR, lM  + rM  + 2ULL * (cntL + cntR));
            in[7]  = has_counts_ ? G_TAB.ratio_to_logit(rInF * 16ULL + cntR, (lInF + rInF) * 16ULL + (cntL + cntR)) : 0;
            in[8]  = G_TAB.ratio_to_logit(rT * 2ULL + cntR, (lT + rT) * 2ULL + (cntL + cntR));
            in[9]  = has_counts_ ? G_TAB.ratio_to_logit(rG, lG + rG) : 0;
            in[10] = G_TAB.ratio_to_logit(rRec + 4ULL * cntR, lRec + rRec + 4ULL * (cntL + cntR));
            in[11] = run_match_logit(rmL, rmR);
            in[12] = rm_tree_.logit((ec << 7) | (tree_sub & 127));
            in[13] = rm_ema_.logit((ec * 64) + ((ema_rf_q8 << 3) | mb_c));
            in[14] = rm_prank_.logit((ec * 64) + ((pr0_q8 << 3) | mb_c));
            in[15] = rm_psym_.logit((((prev_sym_ >> 2) * 48) + o0_cx));

            int mcx = o0_cx;
            int acx = ec * 4 + mb_c4;
            int d_mix = rm_mix_.predict(mcx, in);
            uint16_t p_mix = G_TAB.squash(d_mix);
            uint16_t p_apm = rm_apm_.p(d_mix, acx);
            uint16_t p_final = (uint16_t)std::clamp<uint32_t>(((uint32_t)p_mix + (uint32_t)p_apm * 2u) / 3u, 1, 65535);

            int bit;
            if constexpr (ENCODE) {
                bit = (true_rank > mid) ? 1 : 0;
                coder.encode(bit, p_final);
                if (diag_) diag_->bits_rm += DiagStats::bit_cost(bit, p_final);
            } else {
                bit = coder.decode(p_final);
            }

            rm_o0_vf_.update(bit); rm_o0_f_.update(bit); rm_o0_m_.update(bit); rm_o0_s_.update(bit);
            rm_tree_.update(bit); rm_ema_.update(bit); rm_prank_.update(bit); rm_psym_.update(bit);
            rm_mix_.update(bit, in); rm_apm_.update(bit);

            sub_ctx = (sub_ctx << 1) | bit;
            if (bit) lo = mid + 1; else hi = mid;
        }
        return cand_[lo];
    }

    // --- Cold Symbol Masked Byte-Level BWT-CM ---
    template <bool ENCODE, typename Coder>
    uint8_t code_cold_byte(Coder &coder, uint8_t true_sym, int excl_k) noexcept {
        BitSet256 mask = avail_;
        for (int i = 0; i < excl_k; ++i) mask.clear(cand_[i]);

        const uint16_t *trow = &trans_[(size_t)prev_sym_ << 8];
        int fcls = byte_class16(cur_f_sym_) >> 1;
        bool rm_active = (rm_len_ >= 2 && mask.test(rm_exp_sym_));

        int c0 = 1;
        uint32_t base = 0;

        for (int bidx = 0; bidx < 8; ++bidx) {
            uint32_t half = 128u >> bidx;
            bool hasL = false, hasR = false;
            if (half == 128u) {
                hasL = (mask.w[0] | mask.w[1]) != 0;
                hasR = (mask.w[2] | mask.w[3]) != 0;
            } else if (half == 64u) {
                hasL = mask.w[base >> 6] != 0;
                hasR = mask.w[(base >> 6) + 1] != 0;
            } else {
                uint64_t w = mask.w[base >> 6];
                uint64_t lmask = ((1ULL << half) - 1ULL) << (base & 63);
                uint64_t rmask = lmask << half;
                hasL = (w & lmask) != 0;
                hasR = (w & rmask) != 0;
            }

            if (!hasL) { c0 = (c0 << 1) | 1; base += half; continue; }
            if (!hasR) { c0 = (c0 << 1); continue; }

            uint64_t lVF = 0, rVF = 0, lF = 0, rF = 0, lInF = 0, rInF = 0;
            uint64_t lT = 0, rT = 0, lG = 0, rG = 0, lRec = 0, rRec = 0, lRC = 0, rRC = 0;
            int cntL = 0, cntR = 0;

            auto accum_word = [&](uint64_t bits, uint32_t wbase,
                                  uint64_t &vf, uint64_t &f, uint64_t &inf,
                                  uint64_t &t, uint64_t &g, uint64_t &rec,
                                  uint64_t &rc, int &cnt) {
                while (bits) {
                    int b = __builtin_ctzll(bits);
                    uint8_t c = (uint8_t)(wbase | b);
                    vf  += freq_vfast_[c]; f += freq_fast_[c]; inf += freq_in_F_[c];
                    t   += trow[c]; g += rem_[c]; rec += recency_weight(c); rc += run_cnt_[c];
                    ++cnt;
                    bits &= bits - 1;
                }
            };

            if (half == 128u) {
                accum_word(mask.w[0], 0,   lVF, lF, lInF, lT, lG, lRec, lRC, cntL);
                accum_word(mask.w[1], 64,  lVF, lF, lInF, lT, lG, lRec, lRC, cntL);
                accum_word(mask.w[2], 128, rVF, rF, rInF, rT, rG, rRec, rRC, cntR);
                accum_word(mask.w[3], 192, rVF, rF, rInF, rT, rG, rRec, rRC, cntR);
            } else if (half == 64u) {
                uint32_t wi = base >> 6;
                accum_word(mask.w[wi],     wi << 6,       lVF, lF, lInF, lT, lG, lRec, lRC, cntL);
                accum_word(mask.w[wi + 1], (wi + 1) << 6, rVF, rF, rInF, rT, rG, rRec, rRC, cntR);
            } else {
                uint32_t wi = base >> 6;
                uint64_t w = mask.w[wi];
                uint64_t lmask = ((1ULL << half) - 1ULL) << (base & 63);
                uint64_t rmask = lmask << half;
                accum_word(w & lmask, wi << 6, lVF, lF, lInF, lT, lG, lRec, lRC, cntL);
                accum_word(w & rmask, wi << 6, rVF, rF, rInF, rT, rG, rRec, rRC, cntR);
            }

            bool rmL = false, rmR = false;
            if (rm_active) {
                if (rm_exp_sym_ >= base && rm_exp_sym_ < base + half) rmL = true;
                else if (rm_exp_sym_ >= base + half && rm_exp_sym_ < base + 2 * half) rmR = true;
            }

            uint32_t cx_o2  = hash32((uint32_t)c0 | ((uint32_t)prev_sym_ << 8) | ((uint32_t)prev_sym2_ << 16)) & 65535u;
            uint32_t cx_fo1 = hash32((uint32_t)c0 | ((uint32_t)prev_sym_ << 8) | ((uint32_t)cur_f_sym_ << 16)) & 65535u;

            alignas(16) int16_t in[16] = {};
            in[0]  = bc_o0_vf_.logit(c0);
            in[1]  = bc_o0_f_.logit(c0);
            in[2]  = bc_o0_m_.logit(c0);
            in[3]  = bc_o0_s_.logit(c0);
            in[4]  = G_TAB.ratio_to_logit(rVF + 8ULL * cntR, lVF + rVF + 8ULL * (cntL + cntR));
            in[5]  = G_TAB.ratio_to_logit(rF  + 4ULL * cntR, lF  + rF  + 4ULL * (cntL + cntR));
            in[6]  = has_counts_ ? G_TAB.ratio_to_logit(rInF * 16ULL + cntR, (lInF + rInF) * 16ULL + (cntL + cntR)) : 0;
            in[7]  = G_TAB.ratio_to_logit(rT * 2ULL + cntR, (lT + rT) * 2ULL + (cntL + cntR));
            in[8]  = has_counts_ ? G_TAB.ratio_to_logit(rG, lG + rG) : 0;
            in[9]  = G_TAB.ratio_to_logit(rRec + 4ULL * cntR, lRec + rRec + 4ULL * (cntL + cntR));
            in[10] = G_TAB.ratio_to_logit(rRC * 4ULL + cntR, (lRC + rRC) * 4ULL + (cntL + cntR));
            in[11] = run_match_logit(rmL, rmR);
            in[12] = bc_o1_.logit(((int)prev_sym_ << 8) | c0);
            in[13] = has_counts_ ? bc_f1_.logit(((int)cur_f_sym_ << 8) | c0) : in[2];
            in[14] = bc_o2_.logit(cx_o2);
            in[15] = has_counts_ ? bc_fo1_.logit(cx_fo1) : in[12];

            int mcx0 = (bidx << 3) | fcls;
            int mcx1 = c0 >> 2;
            int acx  = (bidx << 3) | (c0 & 7);

            int d0 = bc_mix0_.predict(mcx0, in);
            int d1 = bc_mix1_.predict(mcx1, in);
            int d_mix = (d0 + d1) >> 1;
            uint16_t p_mix = G_TAB.squash(d_mix);
            uint16_t p_apm = bc_apm_.p(d_mix, acx);
            uint16_t p_final = (uint16_t)std::clamp<uint32_t>(((uint32_t)p_mix + (uint32_t)p_apm * 2u) / 3u, 1, 65535);

            int bit;
            if constexpr (ENCODE) {
                bit = (true_sym >> (7 - bidx)) & 1;
                coder.encode(bit, p_final);
                if (diag_) diag_->bits_cold += DiagStats::bit_cost(bit, p_final);
            } else {
                bit = coder.decode(p_final);
            }

            bc_o0_vf_.update(bit); bc_o0_f_.update(bit); bc_o0_m_.update(bit); bc_o0_s_.update(bit);
            bc_o1_.update(bit); bc_o2_.update(bit);
            if (has_counts_) { bc_f1_.update(bit); bc_fo1_.update(bit); }
            bc_mix0_.update(bit, in); bc_mix1_.update(bit, in); bc_apm_.update(bit);

            c0 = (c0 << 1) | bit;
            if (bit) base += half;
        }
        return (uint8_t)base;
    }

    // --- Run-Length Coding (Exact 1, 2, 3 + Power-of-2 Buckets, Local-Window CM) ---
    template <bool ENCODE, typename Coder>
    uint32_t code_run_length(Coder &coder, uint8_t sym, int rank,
                             uint32_t true_len, uint32_t max_len, uint32_t pos) noexcept {
        if (max_len <= 1) return 1;
        int max_exp = len_to_exp(max_len);
        int true_exp = ENCODE ? len_to_exp(true_len) : 0;

        int rq16 = rank_q16(rank);
        int rq8  = rank_q8(rank);
        int ema_lf_q16 = std::clamp(ema_len_fast_ >> 5, 0, 15);
        int ema_lf_q8  = ema_lf_q16 >> 1;
        int ema_rf_q8  = std::clamp(ema_rank_fast_ >> 6, 0, 7);
        int slast = std::min((int)last_len_exp_sym_[sym], 7);
        int sema  = std::clamp((int)(ema_len_sym_[sym] >> 5), 0, 7);
        int pl0 = std::min(prev_len_exp_, 7);
        int pl1 = std::min(prev_len_exp2_, 3);
        int l1s = std::min(l1_streak_, 3);

        uint32_t dbytes = (last_run_id_[sym] > 0 && pos >= last_end_pos_[sym]) ? (pos - last_end_pos_[sym]) : 65535u;
        int db_q8 = (dbytes == 0) ? 0 : std::min(7, ilog2_u32(dbytes) >> 1);

        int bprf_q = 0;
        if (has_counts_ && freq_in_F_[sym] > 0) {
            uint32_t r = (bytes_in_F_[sym] * 4u) / freq_in_F_[sym];
            bprf_q = (r == 0) ? 0 : std::min(15, ilog2_u32(r));
        }
        int frem_q8 = has_counts_ ? std::min(7, ilog2_u32(std::max<uint32_t>(f_rem_, 1u)) >> 1) : 0;

        bool rm_hit = (rm_len_ >= 2 && sym == rm_exp_sym_ && rm_exp_len_ > 0);
        int rm_lexp = rm_hit ? len_to_exp(rm_exp_len_) : -1;

        int exp = 0;
        for (int e = 0; e < max_exp; ++e) {
            int ec = std::min(e, 15);
            int ec8 = std::min(e, 7);

            int cx_sym    = ((int)sym << 4) | ec;
            int cx_rf     = (rq8 << 4) | ec;
            int cx_rs     = (rq16 << 4) | ec;
            int cx_ema    = (((ema_lf_q16 << 3) | ema_rf_q8) << 4) | ec;
            int cx_symlen = (((slast << 3) | sema) << 4) | ec;
            int cx_hist   = ((((pl0 << 2) | pl1) << 2) | l1s) << 4 | ec;
            int cx_fsym   = ((int)cur_f_sym_ << 4) | ec;
            uint32_t cx_hfs = hash32((uint32_t)sym | ((uint32_t)cur_f_sym_ << 8) | ((uint32_t)ec << 16)) & 32767u;
            uint32_t cx_hps = hash32((uint32_t)sym | ((uint32_t)prev_sym_ << 8) | ((uint32_t)ec << 16)) & 32767u;
            int cx_dist   = (((db_q8 << 3) | slast) << 4) | ec;
            int cx_bprf   = (bprf_q << 4) | ec;

            alignas(16) int16_t in[16] = {};
            in[0]  = le_o0_vf_.logit(ec);
            in[1]  = le_o0_f_.logit(ec);
            in[2]  = le_o0_m_.logit(ec);
            in[3]  = le_o0_s_.logit(ec);
            in[4]  = le_symf_.logit(cx_sym);
            in[5]  = le_syms_.logit(cx_sym);
            in[6]  = le_rankf_.logit(cx_rf);
            in[7]  = le_ranks_.logit(cx_rs);
            in[8]  = le_ema_.logit(cx_ema);
            in[9]  = le_symlen_.logit(cx_symlen);
            in[10] = le_hist_.logit(cx_hist);
            in[11] = has_counts_ ? le_fsym_.logit(cx_fsym) : in[8];
            in[12] = has_counts_ ? le_hfsym_.logit(cx_hfs) : in[4];
            in[13] = le_hpsym_.logit(cx_hps);
            in[14] = le_dist_.logit(cx_dist);
            in[15] = rm_hit ? (int16_t)((rm_lexp > e ? 1 : -1) * std::min(1200, 250 + rm_len_ * 100))
                            : (has_counts_ ? le_bprf_.logit(cx_bprf) : in[9]);

            int mcx0 = (ec << 3) | rq8;
            int mcx1 = (ec << 3) | ema_lf_q8;
            int acx  = (ec8 << 3) | rq8;

            int d0 = lmix0_.predict(mcx0, in);
            int d1 = lmix1_.predict(mcx1, in);
            int d_mix = (d0 * 3 + d1 * 2) / 5;
            uint16_t p_mix = G_TAB.squash(d_mix);
            uint16_t p_apm = lapm_.p(d_mix, acx);
            uint16_t p_final = (uint16_t)std::clamp<uint32_t>(((uint32_t)p_mix + (uint32_t)p_apm * 2u) / 3u, 1, 65535);

            int bit;
            if constexpr (ENCODE) {
                bit = (true_exp > e) ? 1 : 0;
                coder.encode(bit, p_final);
                if (diag_) {
                    double bc = DiagStats::bit_cost(bit, p_final);
                    if (e == 0) diag_->bits_le0 += bc;
                    else diag_->bits_le1p += bc;
                }
            } else {
                bit = coder.decode(p_final);
            }

            le_o0_vf_.update(bit); le_o0_f_.update(bit); le_o0_m_.update(bit); le_o0_s_.update(bit);
            le_symf_.update(bit); le_syms_.update(bit); le_rankf_.update(bit); le_ranks_.update(bit);
            le_ema_.update(bit); le_symlen_.update(bit); le_hist_.update(bit);
            if (has_counts_) {
                le_fsym_.update(bit);
                le_hfsym_.update(bit);
                if (!rm_hit) le_bprf_.update(bit);
            }
            le_hpsym_.update(bit);
            le_dist_.update(bit);
            lmix0_.update(bit, in);
            lmix1_.update(bit, in);
            lapm_.update(bit);

            if (bit == 0) { exp = e; goto done_lexp; }
        }
        exp = max_exp;

    done_lexp:
        if (exp <= 2) return (uint32_t)(exp + 1); // exact 1, 2, 3!

        // e >= 3 -> bucket [2^(e-1) .. 2^e - 1] (e=3: 4..7, e=4: 8..15, ...)
        int nbits = exp - 1;
        uint32_t lo = 1u << nbits;
        uint32_t hi = std::min((1u << (nbits + 1)) - 1u, max_len);
        int ec16 = std::min(exp - 3, 15);
        int ec8  = std::min(exp - 3, 7);
        int ec4  = std::min(exp - 3, 3);
        int m_ctx = 1;

        for (int mb = nbits - 1; mb >= 0; --mb) {
            uint32_t mid = lo + (1u << mb) - 1u;
            if (mid >= hi) { m_ctx <<= 1; continue; }

            int msb_idx = (nbits - 1) - mb;
            int mc4 = std::min(msb_idx, 3);
            int o0_cx = (ec8 << 2) | mc4;
            int tsub = (msb_idx < 4) ? m_ctx : (16 + std::min(msb_idx, 15));

            alignas(16) int16_t in[16] = {};
            in[0]  = lm_o0_vf_.logit(o0_cx);
            in[1]  = lm_o0_f_.logit(o0_cx);
            in[2]  = lm_o0_m_.logit(o0_cx);
            in[3]  = lm_o0_s_.logit(o0_cx);
            in[4]  = lm_tree_.logit((ec16 << 5) | (tsub & 31));
            in[5]  = lm_sym_.logit(((int)sym << 4) | (ec4 << 2) | mc4);
            in[6]  = has_counts_ ? lm_fsym_.logit(((int)cur_f_sym_ << 4) | (ec4 << 2) | mc4) : in[4];
            in[7]  = lm_rank_.logit((((rq8 << 5) | o0_cx) << 3) | (m_ctx & 7));
            in[8]  = lm_ema_.logit((ema_lf_q8 << 5) | o0_cx);
            in[9]  = lm_plen_.logit((pl0 << 5) | o0_cx);
            in[10] = lm_slen_.logit((slast << 5) | o0_cx);
            in[11] = has_counts_ ? lm_bprf_.logit((bprf_q << 5) | o0_cx) : in[8];
            in[12] = lm_dist_.logit((db_q8 << 5) | o0_cx);
            in[13] = has_counts_ ? lm_frem_.logit((frem_q8 << 5) | o0_cx) : in[9];
            in[14] = (int16_t)(-80 >> mc4);
            in[15] = (rm_hit && rm_lexp == exp) ? (int16_t)(((rm_exp_len_ > mid) ? 1 : -1) * 400) : 0;

            int mcx = o0_cx;
            int d_mix = lm_mix_.predict(mcx, in);
            uint16_t p_mix = G_TAB.squash(d_mix);
            uint16_t p_apm = lm_apm_.p(d_mix, mcx);
            uint16_t p_final = (uint16_t)std::clamp<uint32_t>(((uint32_t)p_mix + (uint32_t)p_apm * 2u) / 3u, 1, 65535);

            int bit;
            if constexpr (ENCODE) {
                bit = (true_len > mid) ? 1 : 0;
                coder.encode(bit, p_final);
                if (diag_) diag_->bits_lm += DiagStats::bit_cost(bit, p_final);
            } else {
                bit = coder.decode(p_final);
            }

            lm_o0_vf_.update(bit); lm_o0_f_.update(bit); lm_o0_m_.update(bit); lm_o0_s_.update(bit);
            lm_tree_.update(bit); lm_sym_.update(bit);
            if (has_counts_) { lm_fsym_.update(bit); lm_bprf_.update(bit); lm_frem_.update(bit); }
            lm_rank_.update(bit); lm_ema_.update(bit); lm_plen_.update(bit);
            lm_slen_.update(bit); lm_dist_.update(bit);
            lm_mix_.update(bit, in); lm_apm_.update(bit);

            m_ctx = (m_ctx << 1) | bit;
            if (bit) lo = mid + 1; else hi = mid;
        }
        return lo;
    }

    inline void add_freq(uint8_t sym, uint32_t len) noexcept {
        freq_vfast_[sym] += 1024; sum_vfast_ += 1024;
        freq_fast_[sym]  += 1024; sum_fast_  += 1024;
        freq_med_[sym]   += 1024; sum_med_   += 1024;
        ++run_cnt_[sym];
        if (has_counts_) {
            ++freq_in_F_[sym];
            ++sum_in_F_;
            bytes_in_F_[sym] += len;
        }
    }

    inline void maybe_decay_freqs() noexcept {
        if ((run_id_ & 1u) == 0u) {
            uint64_t svf = 0;
            for (int i = 0; i < 256; ++i) {
                uint32_t v = freq_vfast_[i];
                v -= (v + 3u) >> 2;
                freq_vfast_[i] = v;
                svf += v;
            }
            sum_vfast_ = svf;
        }
        if ((run_id_ & 3u) == 0u) {
            uint64_t sf = 0;
            for (int i = 0; i < 256; ++i) {
                uint32_t v = freq_fast_[i];
                v -= (v + 7u) >> 3;
                freq_fast_[i] = v;
                sf += v;
            }
            sum_fast_ = sf;
        }
        if ((run_id_ & 7u) == 0u) {
            uint64_t sm = 0;
            for (int i = 0; i < 256; ++i) {
                uint32_t vm = freq_med_[i];
                vm -= vm >> 4;
                freq_med_[i] = vm;
                sm += vm;
            }
            sum_med_ = sm;
        }
    }

    inline void update_run_match(uint8_t sk, uint32_t len) noexcept {
        uint32_t idx = (uint32_t)run_syms_.size();
        run_syms_.push_back(sk);
        run_lens_.push_back((uint16_t)std::min<uint32_t>(len, 65535u));

        if (rm_len_ > 0) {
            if (rm_pos_ < idx && run_syms_[rm_pos_] == sk) {
                ++rm_pos_;
                if (rm_len_ < 64) ++rm_len_;
            } else {
                rm_len_ = 0;
            }
        }
        if (idx >= 4) {
            uint32_t w4 = (uint32_t)run_syms_[idx] |
                          ((uint32_t)run_syms_[idx - 1] << 8) |
                          ((uint32_t)run_syms_[idx - 2] << 16) |
                          ((uint32_t)run_syms_[idx - 3] << 24);
            uint32_t h = hash32(w4) & 65535u;
            uint32_t ref = rm_ht_[h];
            rm_ht_[h] = idx + 1;
            if (rm_len_ == 0 && ref >= 4 && ref < idx) {
                if (run_syms_[ref - 1] == run_syms_[idx] &&
                    run_syms_[ref - 2] == run_syms_[idx - 1] &&
                    run_syms_[ref - 3] == run_syms_[idx - 2] &&
                    run_syms_[ref - 4] == run_syms_[idx - 3]) {
                    rm_pos_ = ref;
                    rm_len_ = 4;
                }
            }
        }
        if (rm_len_ > 0 && rm_pos_ < run_syms_.size()) {
            rm_exp_sym_ = run_syms_[rm_pos_];
            rm_exp_len_ = run_lens_[rm_pos_];
        } else {
            rm_len_ = 0;
        }
    }

    inline void update_after_first_run(uint8_t s0, uint32_t len0, uint32_t pos) noexcept {
        ++run_id_;
        prev_sym_ = s0;
        prev_len_exp_ = ilog2_u32(len0);
        last_run_id_[s0] = run_id_;
        last_end_pos_[s0] = pos;
        last_len_exp_sym_[s0] = (uint8_t)std::min(prev_len_exp_, 15);
        ema_len_sym_[s0] = (uint16_t)(prev_len_exp_ << 5);
        ema_len_fast_ = prev_len_exp_ << 6;
        add_freq(s0, len0);
        update_run_match(s0, len0);
    }

    inline void update_after_run(uint8_t sk, int rank, uint32_t len, uint32_t pos) noexcept {
        ++run_id_;
        if (diag_) {
            ++diag_->runs;
            if (rank == 0) ++diag_->r0_cnt;
            else if (rank == 1) ++diag_->r1_cnt;
            else if (rank < 8) ++diag_->r2_7_cnt;
            else ++diag_->r8p_cnt;
            if (len == 1) ++diag_->l1_cnt;
            else ++diag_->l2p_cnt;
        }

        {
            uint16_t *trow = &trans_[(size_t)prev_sym_ << 8];
            trow[sk] += 16;
            trans_sum_[prev_sym_] += 16;
            if (trans_sum_[prev_sym_] >= 4096) {
                uint32_t ns = 0;
                for (int i = 0; i < 256; ++i) { trow[i] >>= 1; ns += trow[i]; }
                trans_sum_[prev_sym_] = ns;
            }
        }

        avail_.clear(sk);
        bool keep_prev = !has_counts_ || (rem_[prev_sym_] > 0);
        if (!keep_prev) {
            sum_vfast_ -= freq_vfast_[prev_sym_]; freq_vfast_[prev_sym_] = 0;
            sum_fast_  -= freq_fast_[prev_sym_];  freq_fast_[prev_sym_]  = 0;
            sum_med_   -= freq_med_[prev_sym_];   freq_med_[prev_sym_]   = 0;
            sum_in_F_  -= freq_in_F_[prev_sym_];  freq_in_F_[prev_sym_]  = 0;
            for (int i = rank; i + 1 < active_len_; ++i) cand_[i] = cand_[i + 1];
            --active_len_;
        } else {
            avail_.set(prev_sym_);
            int ins = 0;
            if (rank_mode_ == 0) {
                ins = 0;
            } else if (rank_mode_ == 1) {
                ins = (prev_rank_ == 0 || prev_len_exp_ >= 1) ? 0 : std::min(1, active_len_ - 1);
            } else {
                uint32_t fp = freq_vfast_[prev_sym_];
                int pos_after_remove = 0;
                for (int i = 0; i < active_len_; ++i) {
                    if (i == rank) continue;
                    if (freq_vfast_[cand_[i]] <= fp) break;
                    ++pos_after_remove;
                }
                ins = pos_after_remove;
            }
            if (ins < rank) {
                for (int k = rank; k > ins; --k) cand_[k] = cand_[k - 1];
                cand_[ins] = prev_sym_;
            } else if (ins > rank) {
                for (int k = rank; k < ins; ++k) cand_[k] = cand_[k + 1];
                cand_[ins] = prev_sym_;
            } else {
                cand_[ins] = prev_sym_;
            }
        }

        int rexp = rank_q8(rank);
        int lexp = ilog2_u32(len);

        if (rank == prev_rank_) { if (same_rank_streak_ < 255) ++same_rank_streak_; }
        else same_rank_streak_ = 0;

        if (len == 1) { if (l1_streak_ < 255) ++l1_streak_; }
        else l1_streak_ = 0;

        ema_rank_fast_ += ((rexp << 8) - ema_rank_fast_) >> 3;
        ema_len_fast_  += ((lexp << 8) - ema_len_fast_) >> 3;

        ema_len_sym_[sk] = (uint16_t)(ema_len_sym_[sk] + (((int)(std::min(lexp, 7) << 5) - (int)ema_len_sym_[sk]) >> 2));
        last_len_exp_sym_[sk] = (uint8_t)std::min(lexp, 15);
        last_run_id_[sk] = run_id_;
        last_end_pos_[sk] = pos;

        prev_rank3_ = prev_rank2_;
        prev_rank2_ = prev_rank_;
        prev_rank_  = rank;
        prev_len_exp2_ = prev_len_exp_;
        prev_len_exp_  = lexp;
        prev_sym2_ = prev_sym_;
        prev_sym_  = sk;

        add_freq(sk, len);
        maybe_decay_freqs();
        update_run_match(sk, len);
    }

    int alpha_size_, active_len_;
    uint32_t n_, primary_index_;
    bool has_counts_;
    std::array<uint32_t, 256> rem_;
    uint64_t sum_rem_ = 0;
    int rank_mode_, hot_k_;
    DiagStats *diag_ = nullptr;

    std::array<uint8_t, 256> cand_{};
    BitSet256 avail_;

    std::array<uint32_t, 256> freq_vfast_{}, freq_fast_{}, freq_med_{};
    std::array<uint32_t, 256> freq_in_F_{}, bytes_in_F_{}, run_cnt_{};
    uint64_t sum_vfast_ = 0, sum_fast_ = 0, sum_med_ = 0, sum_in_F_ = 0;

    std::array<uint32_t, 256> last_run_id_{}, last_end_pos_{};
    std::array<uint8_t, 256> last_len_exp_sym_{};
    std::array<uint16_t, 256> ema_len_sym_{};

    std::array<uint32_t, 256> f_end_{};
    uint8_t cur_f_sym_ = 0;
    bool f_changed_ = false;
    uint32_t f_rem_ = 0;

    uint32_t run_id_ = 0;
    uint8_t prev_sym_ = 0, prev_sym2_ = 0;
    int prev_rank_ = 0, prev_rank2_ = 0, prev_rank3_ = 0;
    int prev_len_exp_ = 0, prev_len_exp2_ = 0;
    int same_rank_streak_ = 0, l1_streak_ = 0;
    int ema_rank_fast_ = 0, ema_len_fast_ = 0;

    // Rank exponent
    FastMap re_o0_vf_, re_o0_f_, re_o0_m_, re_o0_s_, re_dfast_, re_ema_f_;
    AdaptiveBitMap re_hist_, re_len_, re_psym_, re_fsym_, re_pair_;
    Mixer16 rmix0_, rmix1_;
    APM rapm_;

    // Rank mantissa
    FastMap rm_o0_vf_, rm_o0_f_, rm_o0_m_, rm_o0_s_;
    AdaptiveBitMap rm_tree_;
    FastMap rm_ema_;
    AdaptiveBitMap rm_prank_, rm_psym_;
    Mixer16 rm_mix_;
    APM rm_apm_;

    // Cold byte-CM
    FastMap bc_o0_vf_, bc_o0_f_, bc_o0_m_, bc_o0_s_;
    AdaptiveBitMap bc_o1_, bc_f1_, bc_o2_, bc_fo1_;
    Mixer16 bc_mix0_, bc_mix1_;
    APM bc_apm_;

    // Run-length exponent
    FastMap le_o0_vf_, le_o0_f_, le_o0_m_, le_o0_s_, le_symf_;
    AdaptiveBitMap le_syms_;
    FastMap le_rankf_;
    AdaptiveBitMap le_ranks_, le_ema_, le_symlen_, le_hist_, le_fsym_;
    AdaptiveBitMap le_hfsym_, le_hpsym_, le_dist_, le_bprf_;
    Mixer16 lmix0_, lmix1_;
    APM lapm_;

    // Run-length mantissa
    FastMap lm_o0_vf_, lm_o0_f_, lm_o0_m_, lm_o0_s_;
    AdaptiveBitMap lm_tree_, lm_sym_, lm_fsym_, lm_rank_;
    FastMap lm_ema_;
    AdaptiveBitMap lm_plen_, lm_slen_, lm_bprf_, lm_dist_, lm_frem_;
    Mixer16 lm_mix_;
    APM lm_apm_;

    std::vector<uint16_t> trans_;
    std::array<uint32_t, 256> trans_sum_{};
    std::vector<uint8_t> run_syms_;
    std::vector<uint16_t> run_lens_;
    std::vector<uint32_t> rm_ht_;
    uint32_t rm_pos_ = 0;
    int rm_len_ = 0;
    uint8_t rm_exp_sym_ = 0;
    uint32_t rm_exp_len_ = 0;
};

// ---------------------------------------------------------------------------
// Serialization helpers
// ---------------------------------------------------------------------------
static inline void write_u32(std::vector<uint8_t> &buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
static inline void write_u64(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
static inline uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)p[i] << (i * 8);
    return v;
}
static inline uint64_t read_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (i * 8);
    return v;
}
static inline void write_varint(std::vector<uint8_t> &buf, uint32_t v) {
    while (v >= 0x80u) { buf.push_back((uint8_t)((v & 0x7Fu) | 0x80u)); v >>= 7; }
    buf.push_back((uint8_t)v);
}
static inline bool read_varint(const uint8_t *p, size_t len, size_t &off, uint32_t &out) {
    uint32_t v = 0;
    int shift = 0;
    while (off < len && shift < 35) {
        uint8_t b = p[off++];
        v |= (uint32_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) { out = v; return true; }
        shift += 7;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Block-Level Encode & Decode
// ---------------------------------------------------------------------------
struct BlockStats {
    double lzp_s = 0, bwt_s = 0, cm_s = 0, ibwt_s = 0;
};

static std::vector<uint8_t> compress_block(const uint8_t *in, uint32_t raw_len,
                                           const Config &cfg, BlockStats &st) {
    std::vector<uint8_t> out;
    if (raw_len == 0) return out;
    if (raw_len < 32) {
        out.reserve(raw_len + 1);
        out.push_back(FLAG_STORED);
        out.insert(out.end(), in, in + raw_len);
        return out;
    }

    auto t0 = std::chrono::steady_clock::now();

    LZPResult lzp;
    const uint8_t *stage_ptr = in;
    uint32_t stage_len = raw_len;
    if (cfg.use_lzp) {
        lzp = lzp_encode(in, raw_len, cfg.lzp_min_len, cfg.lzp_ht_bits);
        if (lzp.applied) {
            stage_ptr = lzp.data.data();
            stage_len = (uint32_t)lzp.data.size();
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    st.lzp_s += std::chrono::duration<double>(t1 - t0).count();

    std::vector<uint8_t> rev_buf;
    if (cfg.reverse_bwt) {
        rev_buf.resize(stage_len);
        for (uint32_t i = 0; i < stage_len; ++i) rev_buf[i] = stage_ptr[stage_len - 1 - i];
        stage_ptr = rev_buf.data();
    }

    BWTResult bwt = bwt_forward(stage_ptr, stage_len);
    auto t2 = std::chrono::steady_clock::now();
    st.bwt_s += std::chrono::duration<double>(t2 - t1).count();

    std::array<uint32_t, 256> counts{};
    for (uint32_t i = 0; i < stage_len; ++i) ++counts[bwt.L[i]];
    std::array<uint8_t, 256> alphabet{};
    uint8_t bitmap[32] = {0};
    int alpha_size = 0;
    for (int c = 0; c < 256; ++c) {
        if (counts[c] > 0) {
            alphabet[alpha_size++] = (uint8_t)c;
            bitmap[c >> 3] |= (uint8_t)(1u << (c & 7));
        }
    }

    bool store_counts = cfg.use_counts && stage_len >= 4096 && alpha_size > 1;
    uint8_t flags = 0;
    if (lzp.applied) flags |= FLAG_LZP;
    if (cfg.reverse_bwt) flags |= FLAG_REVERSED;
    if (bwt.has_checkpoints) flags |= FLAG_CHECKPOINT;
    if (store_counts) flags |= FLAG_COUNTS;

    uint8_t hot_k_u8 = (uint8_t)std::clamp(cfg.hot_k, 0, 255);

    out.reserve(stage_len / 4 + 512);
    out.push_back(flags);
    out.push_back((uint8_t)cfg.rank_mode);
    out.push_back(hot_k_u8);
    if (lzp.applied) {
        out.push_back(lzp.esc);
        out.push_back(lzp.min_len);
        out.push_back(lzp.ht_bits);
        write_u32(out, stage_len);
    }
    write_u32(out, bwt.primary_index);
    if (bwt.has_checkpoints) {
        for (int j = 0; j < 7; ++j) write_u32(out, bwt.cp_idx[j]);
    }
    out.insert(out.end(), bitmap, bitmap + 32);
    if (store_counts) {
        for (int i = 0; i < alpha_size - 1; ++i) write_varint(out, counts[alphabet[i]]);
    }

    DiagStats diag;
    diag.hdr_bytes = out.size();
    if (alpha_size > 1) {
        RangeEncoder enc(out);
        QLFCCoder qlfc(alphabet, alpha_size, stage_len, bwt.primary_index,
                       store_counts, counts, cfg.rank_mode, hot_k_u8,
                       cfg.diag ? &diag : nullptr);
        qlfc.process_block<true>(bwt.L.data(), enc);
        enc.finish();
    }
    if (cfg.diag) {
        std::fprintf(stderr,
            "  DIAG runs=%llu (avg_len=%.2f) r0=%llu r1=%llu r2_7=%llu r8p=%llu | l1=%llu l2p=%llu\n"
            "  BYTES hdr=%zu | re0=%.0f re1=%.0f re2p=%.0f rm=%.0f cold=%.0f (sym_tot=%.0f) | le0=%.0f le1p=%.0f lm=%.0f (len_tot=%.0f)\n",
            (unsigned long long)diag.runs, diag.runs ? (double)stage_len / diag.runs : 0.0,
            (unsigned long long)diag.r0_cnt, (unsigned long long)diag.r1_cnt,
            (unsigned long long)diag.r2_7_cnt, (unsigned long long)diag.r8p_cnt,
            (unsigned long long)diag.l1_cnt, (unsigned long long)diag.l2p_cnt,
            diag.hdr_bytes,
            diag.bits_re0 / 8.0, diag.bits_re1 / 8.0, diag.bits_re2p / 8.0,
            diag.bits_rm / 8.0, diag.bits_cold / 8.0,
            (diag.bits_re0 + diag.bits_re1 + diag.bits_re2p + diag.bits_rm + diag.bits_cold) / 8.0,
            diag.bits_le0 / 8.0, diag.bits_le1p / 8.0, diag.bits_lm / 8.0,
            (diag.bits_le0 + diag.bits_le1p + diag.bits_lm) / 8.0);
    }

    auto t3 = std::chrono::steady_clock::now();
    st.cm_s += std::chrono::duration<double>(t3 - t2).count();

    if (out.size() >= raw_len + 1) {
        out.clear();
        out.push_back(FLAG_STORED);
        out.insert(out.end(), in, in + raw_len);
    }
    return out;
}

static bool decompress_block(const uint8_t *in, size_t in_len,
                             uint8_t *out, uint32_t raw_len, BlockStats &st) {
    if (raw_len == 0) return true;
    if (in_len < 1) return false;

    uint8_t flags = in[0];
    if (flags & FLAG_STORED) {
        if (in_len != raw_len + 1) return false;
        std::memcpy(out, in + 1, raw_len);
        return true;
    }

    auto t0 = std::chrono::steady_clock::now();
    size_t off = 1;
    if (off + 2 > in_len) return false;
    int rank_mode = in[off++];
    int hot_k = in[off++];

    bool is_lzp = (flags & FLAG_LZP) != 0;
    bool is_rev = (flags & FLAG_REVERSED) != 0;
    bool has_cp = (flags & FLAG_CHECKPOINT) != 0;
    bool has_counts = (flags & FLAG_COUNTS) != 0;

    uint8_t lzp_esc = 0, lzp_min = 64, lzp_ht = 18;
    uint32_t stage_len = raw_len;
    if (is_lzp) {
        if (off + 7 > in_len) return false;
        lzp_esc = in[off++];
        lzp_min = in[off++];
        lzp_ht  = in[off++];
        stage_len = read_u32(in + off); off += 4;
    }

    if (off + 4 > in_len) return false;
    uint32_t primary_index = read_u32(in + off); off += 4;

    std::array<uint32_t, 7> cp_idx{};
    if (has_cp) {
        if (off + 28 > in_len) return false;
        for (int j = 0; j < 7; ++j) { cp_idx[j] = read_u32(in + off); off += 4; }
    }

    if (off + 32 > in_len) return false;
    std::array<uint8_t, 256> alphabet{};
    int alpha_size = 0;
    for (int c = 0; c < 256; ++c) {
        if ((in[off + (c >> 3)] >> (c & 7)) & 1) alphabet[alpha_size++] = (uint8_t)c;
    }
    off += 32;

    std::array<uint32_t, 256> counts{};
    if (has_counts && alpha_size > 1) {
        uint32_t sum = 0;
        for (int i = 0; i < alpha_size - 1; ++i) {
            uint32_t v = 0;
            if (!read_varint(in, in_len, off, v)) return false;
            counts[alphabet[i]] = v;
            sum += v;
        }
        if (sum > stage_len) return false;
        counts[alphabet[alpha_size - 1]] = stage_len - sum;
    }

    std::vector<uint8_t> L(stage_len);
    if (alpha_size == 1) {
        std::memset(L.data(), alphabet[0], stage_len);
    } else if (alpha_size > 1) {
        RangeDecoder dec(in + off, in_len - off);
        QLFCCoder qlfc(alphabet, alpha_size, stage_len, primary_index,
                       has_counts, counts, rank_mode, hot_k);
        qlfc.process_block<false>(L.data(), dec);
    }
    auto t1 = std::chrono::steady_clock::now();
    st.cm_s += std::chrono::duration<double>(t1 - t0).count();

    std::vector<uint8_t> tmp;
    uint8_t *bwt_dst = (!is_lzp && !is_rev) ? out : (tmp.resize(stage_len), tmp.data());
    bwt_inverse(L.data(), stage_len, primary_index, has_cp, cp_idx, bwt_dst);

    if (is_rev) {
        if (!is_lzp) {
            for (uint32_t i = 0; i < stage_len; ++i) out[i] = bwt_dst[stage_len - 1 - i];
        } else {
            std::reverse(bwt_dst, bwt_dst + stage_len);
        }
    }
    auto t2 = std::chrono::steady_clock::now();
    st.ibwt_s += std::chrono::duration<double>(t2 - t1).count();

    if (is_lzp) {
        if (!lzp_decode(bwt_dst, stage_len, lzp_esc, lzp_min, lzp_ht, out, raw_len)) return false;
    }
    auto t3 = std::chrono::steady_clock::now();
    st.lzp_s += std::chrono::duration<double>(t3 - t2).count();
    return true;
}

static int run_compress(const std::string &inpath, const std::string &outpath, const Config &cfg) {
    std::ifstream fin(inpath, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", inpath.c_str()); return 1; }
    uint64_t fsize = (uint64_t)fin.tellg();
    if (cfg.max_bytes > 0 && cfg.max_bytes < fsize) fsize = cfg.max_bytes;
    fin.seekg(0);
    std::vector<uint8_t> data(fsize);
    if (fsize > 0) fin.read((char *)data.data(), (std::streamsize)fsize);
    fin.close();

    auto t0 = std::chrono::steady_clock::now();

    uint32_t nblocks = 1;
    if (fsize > 0) {
        if (cfg.block_size > 0) {
            nblocks = (uint32_t)((fsize + cfg.block_size - 1) / cfg.block_size);
        } else {
            uint64_t max_blk = std::max<uint64_t>(1, fsize / (256 * 1024));
            nblocks = (uint32_t)std::min<uint64_t>(cfg.threads, max_blk);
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
    std::vector<BlockStats> bstats(nblocks);
    std::atomic<uint32_t> next_blk{0};
    int nworkers = (int)std::min<uint32_t>(cfg.threads, nblocks);
    std::vector<std::thread> workers;
    workers.reserve(nworkers);
    for (int w = 0; w < nworkers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                uint32_t bi = next_blk.fetch_add(1);
                if (bi >= nblocks) break;
                comp_blocks[bi] = compress_block(data.data() + ranges[bi].off,
                                                 ranges[bi].len, cfg, bstats[bi]);
            }
        });
    }
    for (auto &th : workers) th.join();

    std::vector<uint8_t> header;
    write_u32(header, MAGIC);
    header.push_back(FORMAT_VERSION);
    header.push_back(0);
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
    double lzp_s = 0, bwt_s = 0, cm_s = 0;
    for (auto &s : bstats) { lzp_s += s.lzp_s; bwt_s += s.bwt_s; cm_s += s.cm_s; }

    std::fprintf(stderr,
        "COMPRESSED raw=%llu comp=%llu (%.4f bpb, %.2f%%) blocks=%u threads=%d "
        "time=%.3fs (%.2f MB/s) [lzp=%.3fs bwt=%.3fs qlfc_cm=%.3fs]\n",
        (unsigned long long)fsize, (unsigned long long)total_comp,
        fsize ? 8.0 * total_comp / fsize : 0.0,
        fsize ? 100.0 * total_comp / fsize : 0.0,
        nblocks, nworkers, dt, fsize / std::max(dt, 1e-9) / 1e6,
        lzp_s, bwt_s, cm_s);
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
        std::fprintf(stderr, "invalid exp_bwt archive\n");
        return 1;
    }
    if (comp[4] != FORMAT_VERSION) {
        std::fprintf(stderr, "unsupported version %u\n", comp[4]);
        return 1;
    }
    uint64_t raw_size = read_u64(comp.data() + 8);
    uint32_t nblocks = read_u32(comp.data() + 16);
    size_t hdr_end = 20 + (size_t)nblocks * 8;
    if (csize < hdr_end) { std::fprintf(stderr, "truncated header\n"); return 1; }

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
    if (roff != raw_size || coff != csize) { std::fprintf(stderr, "corrupt block table\n"); return 1; }

    std::vector<uint8_t> out(raw_size);
    std::vector<BlockStats> bstats(nblocks);
    std::atomic<uint32_t> next_blk{0};
    std::atomic<bool> ok{true};
    int nworkers = (int)std::min<uint32_t>(threads, nblocks);
    std::vector<std::thread> workers;
    workers.reserve(nworkers);
    for (int w = 0; w < nworkers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                uint32_t bi = next_blk.fetch_add(1);
                if (bi >= nblocks) break;
                const auto &m = metas[bi];
                if (!decompress_block(comp.data() + m.comp_off, m.comp_len,
                                      out.data() + m.raw_off, m.raw_len, bstats[bi])) {
                    ok.store(false);
                }
            }
        });
    }
    for (auto &th : workers) th.join();
    if (!ok.load()) { std::fprintf(stderr, "DECOMPRESSION ERROR\n"); return 1; }

    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (raw_size > 0) fout.write((const char *)out.data(), (std::streamsize)raw_size);
    fout.close();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double cm_s = 0, ibwt_s = 0, lzp_s = 0;
    for (auto &s : bstats) { cm_s += s.cm_s; ibwt_s += s.ibwt_s; lzp_s += s.lzp_s; }

    std::fprintf(stderr,
        "DECOMPRESSED comp=%zu raw=%llu blocks=%u threads=%d time=%.3fs (%.2f MB/s) "
        "[qlfc_cm=%.3fs ibwt=%.3fs ilzp=%.3fs]\n",
        csize, (unsigned long long)raw_size, nblocks, nworkers, dt,
        raw_size / std::max(dt, 1e-9) / 1e6, cm_s, ibwt_s, lzp_s);
    return 0;
}

static int run_self_test() {
    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };

    std::vector<std::vector<uint8_t>> edge_files;
    edge_files.push_back({});
    edge_files.push_back({42});
    edge_files.push_back({0, 255});
    edge_files.push_back(std::vector<uint8_t>(100000, 'A'));
    edge_files.push_back(std::vector<uint8_t>(10000, 0));
    {
        std::vector<uint8_t> ramp(8192);
        for (int i = 0; i < 8192; ++i) ramp[i] = (uint8_t)(i & 255);
        edge_files.push_back(std::move(ramp));
    }
    {
        std::vector<uint8_t> alt(20000);
        for (int i = 0; i < 20000; ++i) alt[i] = (uint8_t)((i & 1) ? 'b' : 'a');
        edge_files.push_back(std::move(alt));
    }
    {
        std::vector<uint8_t> rnd(16384);
        for (int i = 0; i < 16384; ++i) rnd[i] = (uint8_t)(next_u32() & 255);
        edge_files.push_back(std::move(rnd));
    }
    {
        std::vector<uint8_t> rep;
        const char *phrase = "The quick brown fox jumps over the lazy dog. 0123456789!\n";
        for (int i = 0; i < 400; ++i) {
            rep.insert(rep.end(), phrase, phrase + std::strlen(phrase));
            if (i % 7 == 0) rep.push_back((uint8_t)('A' + (i % 26)));
        }
        edge_files.push_back(std::move(rep));
    }

    const int hot_ks[] = {0, 1, 2, 4, 8, 255};
    for (int hk : hot_ks) {
        for (int mode = 0; mode < 3; ++mode) {
            Config cfg;
            cfg.hot_k = hk;
            cfg.rank_mode = mode;
            cfg.use_lzp = (mode == 2);
            cfg.use_counts = (mode != 1);
            for (size_t fi = 0; fi < edge_files.size(); ++fi) {
                const auto &f = edge_files[fi];
                BlockStats s1, s2;
                auto comp = compress_block(f.data(), (uint32_t)f.size(), cfg, s1);
                std::vector<uint8_t> dec(f.size());
                bool ok = decompress_block(comp.data(), comp.size(), dec.data(), (uint32_t)f.size(), s2);
                if (!ok || dec != f) {
                    std::fprintf(stderr, "ROUNDTRIP FAIL hot_k=%d mode=%d file=%zu len=%zu\n",
                                 hk, mode, fi, f.size());
                    return 1;
                }
            }
        }
    }
    std::fprintf(stderr, "SELF-TEST PASSED: %zu edge files x 6 hot_k x 3 modes OK!\n", edge_files.size());
    return 0;
}

} // namespace exp_bwt

int main(int argc, char **argv) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        return exp_bwt::run_self_test();
    }
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage: %s c|d <in> <out> [--threads N] [--block-mb M] [--max-bytes B] "
            "[--lzp 0|1] [--lzp-min N] [--rev 0|1] [--counts 0|1] [--rank-mode 0|1|2] [--hot-k K] [--diag]\n"
            "       %s --self-test\n", argv[0], argv[0]);
        return 1;
    }

    std::string mode = argv[1];
    std::string inpath = argv[2];
    std::string outpath = argv[3];
    exp_bwt::Config cfg;
    cfg.threads = 1;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) cfg.threads = std::atoi(argv[++i]);
        else if (a == "--block-mb" && i + 1 < argc) cfg.block_size = (uint64_t)std::atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (a == "--max-bytes" && i + 1 < argc) cfg.max_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (a == "--lzp" && i + 1 < argc) cfg.use_lzp = std::atoi(argv[++i]) != 0;
        else if (a == "--lzp-min" && i + 1 < argc) cfg.lzp_min_len = std::atoi(argv[++i]);
        else if (a == "--rev" && i + 1 < argc) cfg.reverse_bwt = std::atoi(argv[++i]) != 0;
        else if (a == "--counts" && i + 1 < argc) cfg.use_counts = std::atoi(argv[++i]) != 0;
        else if (a == "--rank-mode" && i + 1 < argc) cfg.rank_mode = std::atoi(argv[++i]);
        else if (a == "--hot-k" && i + 1 < argc) cfg.hot_k = std::atoi(argv[++i]);
        else if (a == "--diag") cfg.diag = true;
    }

    if (mode == "c") return exp_bwt::run_compress(inpath, outpath, cfg);
    if (mode == "d") return exp_bwt::run_decompress(inpath, outpath, cfg.threads);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
