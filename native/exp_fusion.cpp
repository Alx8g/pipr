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
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nctr_codec.hpp"
#include "pipr_qrecord.hpp"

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
#define FUS_USE_METAMIX 0
#endif
#ifndef FUS_USE_ADAPTIVE_APM
#define FUS_USE_ADAPTIVE_APM 1
#endif
#ifndef FUS_USE_APM3
#define FUS_USE_APM3 1
#endif

// Rust-pipr-style per-lane RMSProp input preconditioning.  This is kept
// compile-time switchable so the mixer architecture can be ablated exactly.
#ifndef FUS_USE_RMSPROP
#define FUS_USE_RMSPROP 1
#endif
#ifndef FUS_RMSPROP_STRIDE
#define FUS_RMSPROP_STRIDE 8
#endif
// Reference magnitude for normalized inputs.  Rust uses 256 in Q8; larger
// values preserve more of fusion's historically tuned raw-input step size.
#ifndef FUS_RMSPROP_REF_Q8
#define FUS_RMSPROP_REF_Q8 256
#endif
// Use fusion's cheaper rounding-double-multiply trainer after normalization.
// 0 preserves the exact paq/Rust integer rounding chain.
#ifndef FUS_RMSPROP_FAST_TRAIN
#define FUS_RMSPROP_FAST_TRAIN 1
#endif
// Bitmask selecting the original six fusion first-stage mixers to precondition
// (mix0 is bit0 ... mix5 is bit5).
#ifndef FUS_RMSPROP_MIXER_MASK
#define FUS_RMSPROP_MIXER_MASK 17
#endif
// fusion's original vqrdmulh trainer is twice the paq/Rust train_delta rate;
// halve only preconditioned mixers when using that same cheap trainer.
#ifndef FUS_RMSPROP_LR_PERCENT
#define FUS_RMSPROP_LR_PERCENT 50
#endif
// Optimizer rule ablation: 0=RMSProp EMA input power (Rust canonical),
// 1=AdaGrad-style cumulative input power.
#ifndef FUS_PRECOND_ADAGRAD
#define FUS_PRECOND_ADAGRAD 0
#endif
#define FUS_RMS_MIXER_ENABLED(bit) (FUS_USE_RMSPROP && (FUS_RMSPROP_MIXER_MASK & (1u << (bit))))
#define FUS_RMS_MIXER_LR(bit) (FUS_RMS_MIXER_ENABLED(bit) ? FUS_RMSPROP_LR_PERCENT : 100)

// Fixed six-way layer-0 blend used when the learned meta mixer is disabled.
// The weights are Q3 fractions and sum to 8, so the historical >>3 scale is exact.
#ifndef FUS_FIXED_W0
#define FUS_FIXED_W0 2
#endif
#ifndef FUS_FIXED_W1
#define FUS_FIXED_W1 2
#endif
#ifndef FUS_FIXED_W2
#define FUS_FIXED_W2 1
#endif
#ifndef FUS_FIXED_W3
#define FUS_FIXED_W3 1
#endif
#ifndef FUS_FIXED_W4
#define FUS_FIXED_W4 1
#endif
#ifndef FUS_FIXED_W5
#define FUS_FIXED_W5 1
#endif

// PPMD escape-cascade lane configuration.  The lane replaces the redundant
// raw order-3 Top3 byte lane (mixer input 31); inputs 32..39 remain the
// structural text/code block, and inputs 40..55 remain the sleeping domains.
#ifndef FUS_PPMD_ENABLE
#define FUS_PPMD_ENABLE 1
#endif
#ifndef FUS_PPMD_REPLACE
#define FUS_PPMD_REPLACE 31
#endif
#ifndef FUS_PPMD_ROWS2
#define FUS_PPMD_ROWS2 2048
#endif
#ifndef FUS_PPMD_O3_SLOTS
#define FUS_PPMD_O3_SLOTS 16
#endif
#ifndef FUS_PPMD_O4_SLOTS
#define FUS_PPMD_O4_SLOTS 17
#endif
#ifndef FUS_PPMD_O5_SLOTS
#define FUS_PPMD_O5_SLOTS 16
#endif
#ifndef FUS_PPMD_O6_SLOTS
#define FUS_PPMD_O6_SLOTS 17
#endif
#ifndef FUS_PPMD_O7_SLOTS
#define FUS_PPMD_O7_SLOTS 17
#endif
#ifndef FUS_PPMD_O8_SLOTS
#define FUS_PPMD_O8_SLOTS 19
#endif
#ifndef FUS_PPMD_O10_SLOTS
#define FUS_PPMD_O10_SLOTS 19
#endif
#ifndef FUS_PPMD_O12_SLOTS
#define FUS_PPMD_O12_SLOTS 19
#endif
#ifndef FUS_PPMD_ORDER_MASK
#define FUS_PPMD_ORDER_MASK 0xf8  // orders 3..7 (best speed/memory/ratio point in the ablation)
#endif
#ifndef FUS_PPMD_FASTHASH
#define FUS_PPMD_FASTHASH 1
#endif
#ifndef FUS_PPMD_WAYS
#define FUS_PPMD_WAYS 4
#endif
#ifndef FUS_PPMD_MATCH_GATE
#define FUS_PPMD_MATCH_GATE 0  // 0=off; otherwise skip PPMD work in match interiors len>=N
#endif
#ifndef FUS_PPMD_FULLTREE
#define FUS_PPMD_FULLTREE 1  // vectorizable once-per-byte 255-node tree build
#endif
// Domain interaction ablation: once the byte-invariant U16/XRAY domain has
// latched, 1 makes the PPMD lane sleep (zero input and no update work), while
// 0 keeps it active as a complementary byte-distribution lane.
#ifndef FUS_PPMD_U16_SLEEP
#define FUS_PPMD_U16_SLEEP 1
#endif
// Same byte-invariant sleep experiment for the strict ZIP-container domain.
#ifndef FUS_PPMD_ZIP_SLEEP
#define FUS_PPMD_ZIP_SLEEP 0
#endif

// Compile-disabled sparse orders retain only tiny placeholder arenas.  This
// matters because FUS_PPMD_ORDER_MASK is fixed before compilation: there is no
// reason to reserve tens of megabytes for cascade levels the bitstream can
// never use.
#if !(FUS_PPMD_ORDER_MASK & (1u << 3))
#undef FUS_PPMD_O3_SLOTS
#define FUS_PPMD_O3_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 4))
#undef FUS_PPMD_O4_SLOTS
#define FUS_PPMD_O4_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 5))
#undef FUS_PPMD_O5_SLOTS
#define FUS_PPMD_O5_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 6))
#undef FUS_PPMD_O6_SLOTS
#define FUS_PPMD_O6_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 7))
#undef FUS_PPMD_O7_SLOTS
#define FUS_PPMD_O7_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 8))
#undef FUS_PPMD_O8_SLOTS
#define FUS_PPMD_O8_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 10))
#undef FUS_PPMD_O10_SLOTS
#define FUS_PPMD_O10_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 12))
#undef FUS_PPMD_O12_SLOTS
#define FUS_PPMD_O12_SLOTS 2
#endif
#ifndef FUS_USE_SSE_CASCADE
#define FUS_USE_SSE_CASCADE 1
#endif
#ifndef FUS_SSE_MODE
#define FUS_SSE_MODE 6
#endif
#ifndef FUS_SSE_STAGE0
#define FUS_SSE_STAGE0 1
#endif
#ifndef FUS_SSE_W1
#define FUS_SSE_W1 15
#endif
#ifndef FUS_SSE_W2
#define FUS_SSE_W2 15
#endif
#ifndef FUS_SSE_W3
#define FUS_SSE_W3 15
#endif
#ifndef FUS_SSE_CTX_MODE
#define FUS_SSE_CTX_MODE 5
#endif
#ifndef FUS_SSE_FOURTH
#define FUS_SSE_FOURTH 2
#endif
#ifndef FUS_SSE_FOURTH_W
#define FUS_SSE_FOURTH_W 1
#endif
#ifndef FUS_SSE_WORD_KEY_MODE
#define FUS_SSE_WORD_KEY_MODE 2
#endif
#ifndef FUS_SSE_PIN_MODE
#define FUS_SSE_PIN_MODE 0
#endif
#ifndef FUS_SSE_OUT_MODE
#define FUS_SSE_OUT_MODE 0
#endif
#ifndef FUS_SSE_BLEND_W
#define FUS_SSE_BLEND_W 10
#endif
#ifndef FUS_SSE_BLEND_W_RAW
#define FUS_SSE_BLEND_W_RAW 8
#endif
#ifndef FUS_SSE_BLEND_W_DOMAIN
#define FUS_SSE_BLEND_W_DOMAIN 10
#endif
// ZIP-awake raw streams are domain bytes rather than general raw streams.  The
// default remains the canonical raw weight; ablations can select a softer
// causal blend without affecting plaintext/enwik or U16/XRAY bytes.
#ifndef FUS_SSE_BLEND_W_ZIP
#define FUS_SSE_BLEND_W_ZIP 8
#endif
// Causal ZIP evidence strength multiplier in Q8.  256 is the exact domain-branch
// lane magnitude; larger values compensate for the fixed (rather than learned)
// second-stage blend without changing the evidence probabilities themselves.
#ifndef FUS_ZIP_INPUT_SCALE
#define FUS_ZIP_INPUT_SCALE 512
#endif
#ifndef FUS_USE_RLESTORE
#define FUS_USE_RLESTORE 1
#endif
#ifndef FUS_USE_U16RES
#define FUS_USE_U16RES 1
#endif
#ifndef FUS_USE_ZIPSTRUCT
#define FUS_USE_ZIPSTRUCT 1
#endif
#ifndef FUS_USE_XRAY2D
#define FUS_USE_XRAY2D 1
#endif
#ifndef FUS_DOMAIN_INIT
#define FUS_DOMAIN_INIT 0
#endif
#ifndef FUS_U16_RESIDUAL_SCALE
#define FUS_U16_RESIDUAL_SCALE 512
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

namespace pipr_fusion {

static constexpr uint32_t MAGIC = 0x52504950u; // "PIPR"
static constexpr uint8_t FORMAT_VERSION = 6;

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
    ZeroBuf(const ZeroBuf &o) : n_(o.n_) {
        if (n_ > 0) {
            ptr_ = static_cast<T *>(std::calloc(n_, sizeof(T)));
            if (!ptr_) std::abort();
            sparse_copy_from(o);
        }
    }
    ZeroBuf &operator=(const ZeroBuf &o) {
        if (this == &o) return *this;
        std::free(ptr_);
        n_ = o.n_;
        if (n_ > 0) {
            ptr_ = static_cast<T *>(std::calloc(n_, sizeof(T)));
            if (!ptr_) std::abort();
            sparse_copy_from(o);
        } else {
            ptr_ = nullptr;
        }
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
    inline size_t bytes() const noexcept { return n_ * sizeof(T); }
private:
    static inline bool nonzero_entry(const T &v) noexcept {
        const unsigned char *p = reinterpret_cast<const unsigned char *>(&v);
        size_t i = 0;
        for (; i + 8 <= sizeof(T); i += 8) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            if (w != 0) return true;
        }
        for (; i < sizeof(T); ++i) if (p[i] != 0) return true;
        return false;
    }

    void sparse_copy_from(const ZeroBuf &o) noexcept {
        for (size_t i = 0; i < n_; ++i) {
            if (nonzero_entry(o.ptr_[i])) ptr_[i] = o.ptr_[i];
        }
    }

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

#if FUS_USE_RMSPROP
// ---------------------------------------------------------------------------
// Deterministic fixed-point RMSProp preconditioning, ported from Rust pipr's
// precond.rs/simd.rs.  Inputs are Q8 logits, power is their Q16 mean-square,
// and inverse denominators are `(256/sqrt(power + 128^2))` in Q15.
// ---------------------------------------------------------------------------
namespace rmsprop {
static_assert(FUS_RMSPROP_REF_Q8 >= 256 && FUS_RMSPROP_REF_Q8 <= 1024 &&
              (FUS_RMSPROP_REF_Q8 % 256) == 0,
              "RMSProp reference currently supports integer multiples of 256 up to 1024");
constexpr int REF_SCALE = FUS_RMSPROP_REF_Q8 / 256;
constexpr size_t RSQRT_LUT_BASE = 256;
constexpr size_t RSQRT_LUT_LEN = 768;

consteval uint64_t isqrt_u64_const(uint64_t x) {
    uint64_t lo = 0, hi = uint64_t(1) << 25;
    while (lo + 1 < hi) {
        uint64_t mid = (lo + hi) / 2;
        if (mid * mid <= x) lo = mid; else hi = mid;
    }
    return lo;
}

consteval std::array<uint32_t, RSQRT_LUT_LEN> make_rsqrt_lut() {
    std::array<uint32_t, RSQRT_LUT_LEN> out{};
    for (size_t i = 0; i < RSQRT_LUT_LEN; ++i) {
        uint64_t n = uint64_t(RSQRT_LUT_BASE + i);
        uint64_t root_scaled = isqrt_u64_const(n << 40);
        out[i] = uint32_t(((uint64_t(1) << 40) + root_scaled / 2) / root_scaled);
    }
    return out;
}

constexpr auto RSQRT_LUT = make_rsqrt_lut();

inline uint32_t inverse_denominator(uint32_t power) noexcept {
    uint64_t v = uint64_t(power) + 128u * 128u;
    int floor_log2 = 63 - __builtin_clzll(v);
    int even_exp = floor_log2 & ~1;
    size_t norm = size_t(v >> (even_exp - 8));
    uint32_t base = RSQRT_LUT[norm - RSQRT_LUT_BASE];
    int right = even_exp / 2 - 7;
    uint32_t rounding = (uint32_t(1) << right) >> 1;
    return (base + rounding) >> right;
}

inline int32_t normalized_input(int32_t t, uint32_t inv) noexcept {
    int32_t product = t * int32_t(inv);
    int32_t magnitude = product < 0 ? -product : product;
    int32_t collapsed = ((magnitude + 16512) >> 15) * REF_SCALE;
    return product < 0 ? -collapsed : collapsed;
}

inline int32_t train_delta(int32_t t, int32_t err) noexcept {
    return (((t * err * 2) >> 16) + 1) >> 1;
}

inline void train_scalar(int16_t &w, int32_t effective, int32_t err) noexcept {
#if FUS_RMSPROP_FAST_TRAIN
    int32_t delta = (effective * err + 16384) >> 15;
#else
    int32_t delta = train_delta(effective, err);
#endif
    int32_t nw = int32_t(w) + delta;
    w = int16_t(std::clamp(nw, -32768, 32767));
}

#if PIPR_NEON
inline uint32x4_t power_next4(uint32x4_t power, int32x4_t t) noexcept {
    int32x4_t tsq = vmulq_s32(t, t);
#if FUS_PRECOND_ADAGRAD
    return vqaddq_u32(power, vreinterpretq_u32_s32(tsq));
#else
    int32x4_t diff = vsubq_s32(tsq, vreinterpretq_s32_u32(power));
    int32x4_t inc = vmulq_s32(diff, vdupq_n_s32(33));
    int32x4_t delta = vshrq_n_s32(vaddq_s32(inc, vdupq_n_s32(16384)), 15);
    return vaddq_u32(power, vreinterpretq_u32_s32(delta));
#endif
}

inline uint32x4_t rsqrt_inv4(uint32x4_t power) noexcept {
    uint32x4_t v = vaddq_u32(power, vdupq_n_u32(128u * 128u));
    uint32x4_t clz = vclzq_u32(v);
    uint32x4_t floor_log2 = vsubq_u32(vdupq_n_u32(31), clz);
    uint32x4_t even_exp = vandq_u32(floor_log2, vdupq_n_u32(~1u));
    int32x4_t norm_shift = vsubq_s32(vdupq_n_s32(8), vreinterpretq_s32_u32(even_exp));
    uint32x4_t norm = vshlq_u32(v, norm_shift);
    uint32x4_t idxv = vsubq_u32(norm, vdupq_n_u32(uint32_t(RSQRT_LUT_BASE)));
    alignas(16) uint32_t idx[4];
    vst1q_u32(idx, idxv);
    alignas(16) uint32_t gathered[4] = {
        RSQRT_LUT[idx[0]], RSQRT_LUT[idx[1]], RSQRT_LUT[idx[2]], RSQRT_LUT[idx[3]]
    };
    uint32x4_t base = vld1q_u32(gathered);
    uint32x4_t half_exp = vshrq_n_u32(even_exp, 1);
    int32x4_t right = vsubq_s32(vreinterpretq_s32_u32(half_exp), vdupq_n_s32(7));
    uint32x4_t one_shifted = vshlq_u32(vdupq_n_u32(1), right);
    uint32x4_t round = vshrq_n_u32(one_shifted, 1);
    int32x4_t neg_right = vsubq_s32(vdupq_n_s32(0), right);
    return vshlq_u32(vaddq_u32(base, round), neg_right);
}

inline int32x4_t effective4(int32x4_t t, uint32x4_t inv) noexcept {
    int32x4_t prod = vmulq_s32(t, vreinterpretq_s32_u32(inv));
    int32x4_t sign = vshrq_n_s32(prod, 31);
    int32x4_t absv = vsubq_s32(veorq_s32(prod, sign), sign);
    uint32x4_t mag = vshrq_n_u32(vaddq_u32(vreinterpretq_u32_s32(absv), vdupq_n_u32(16512)), 15);
    int32x4_t mag_signed = vreinterpretq_s32_u32(mag);
    int32x4_t eff = vsubq_s32(veorq_s32(mag_signed, sign), sign);
    if constexpr (REF_SCALE != 1) eff = vmulq_n_s32(eff, REF_SCALE);
    return eff;
}

inline int16x8_t train_effective8(int16x8_t w, int32x4_t efflo, int32x4_t effhi, int32x4_t err2) noexcept {
    int32x4_t one = vdupq_n_s32(1);
    int32x4_t dlo = vshrq_n_s32(vaddq_s32(vshrq_n_s32(vmulq_s32(efflo, err2), 16), one), 1);
    int32x4_t dhi = vshrq_n_s32(vaddq_s32(vshrq_n_s32(vmulq_s32(effhi, err2), 16), one), 1);
    int32x4_t wlo = vmovl_s16(vget_low_s16(w));
    int32x4_t whi = vmovl_s16(vget_high_s16(w));
    int32x4_t minv = vdupq_n_s32(-32768);
    int32x4_t maxv = vdupq_n_s32(32767);
    int32x4_t clo = vminq_s32(vmaxq_s32(vaddq_s32(wlo, dlo), minv), maxv);
    int32x4_t chi = vminq_s32(vmaxq_s32(vaddq_s32(whi, dhi), minv), maxv);
    return vcombine_s16(vmovn_s32(clo), vmovn_s32(chi));
}
#endif

// Exact stride-N refresh rule for one fusion mixer row.  On refresh
// visits power and inverse denominators advance even for zero inputs (unless
// the whole chunk is in the proven zero-input fixed-point range).  Between
// refreshes only cached inverse denominators are used.
template <int NMODELS>
inline void train_update(int16_t *weights, uint32_t *power, uint32_t *inv_cache,
                         const int16_t *inputs, int32_t err, bool refresh) noexcept {
    static_assert(NMODELS > 0 && (NMODELS % 8) == 0, "RMSProp rows must be whole NEON octets");
#if PIPR_NEON
#if !FUS_RMSPROP_FAST_TRAIN
    int32x4_t err2 = vdupq_n_s32(err * 2);
#endif
    for (int i = 0; i < NMODELS; i += 8) {
        int16x8_t t8 = vld1q_s16(inputs + i);
        bool has_input = vmaxvq_s16(t8) != 0 || vminvq_s16(t8) != 0;
        if (!refresh && !has_input) continue;
        int32x4_t tlo = vmovl_s16(vget_low_s16(t8));
        int32x4_t thi = vmovl_s16(vget_high_s16(t8));
        uint32x4_t invlo, invhi;
        if (refresh) {
            uint32_t *pp = power + i;
            uint32x4_t plo = vld1q_u32(pp);
            uint32x4_t phi = vld1q_u32(pp + 4);
            if (!has_input) {
                uint32_t pmax = vmaxvq_u32(vmaxq_u32(plo, phi));
                if (pmax <= 496) continue;
            }
            uint32x4_t nplo = power_next4(plo, tlo);
            uint32x4_t nphi = power_next4(phi, thi);
            vst1q_u32(pp, nplo);
            vst1q_u32(pp + 4, nphi);
            invlo = rsqrt_inv4(nplo);
            invhi = rsqrt_inv4(nphi);
            uint32_t *cp = inv_cache + i;
            vst1q_u32(cp, invlo);
            vst1q_u32(cp + 4, invhi);
            if (!has_input) continue;
        } else {
            const uint32_t *cp = inv_cache + i;
            invlo = vld1q_u32(cp);
            invhi = vld1q_u32(cp + 4);
        }
        int32x4_t efflo = effective4(tlo, invlo);
        int32x4_t effhi = effective4(thi, invhi);
        int16_t *wp = weights + i;
        int16x8_t w = vld1q_s16(wp);
#if FUS_RMSPROP_FAST_TRAIN
        int16x8_t eff8 = vcombine_s16(vmovn_s32(efflo), vmovn_s32(effhi));
        int16x8_t verr = vdupq_n_s16((int16_t)err);
        vst1q_s16(wp, vqaddq_s16(w, vqrdmulhq_s16(eff8, verr)));
#else
        vst1q_s16(wp, train_effective8(w, efflo, effhi, err2));
#endif
    }
#else
    for (int i = 0; i < NMODELS; ++i) {
        int32_t t = inputs[i];
        uint32_t inv;
        if (refresh) {
            if (t != 0 || power[i] != 0) {
                int64_t inc = int64_t(t) * t;
#if FUS_PRECOND_ADAGRAD
                power[i] = uint32_t(std::min<int64_t>(int64_t(power[i]) + inc, UINT32_MAX));
#else
                int64_t correction = (33 * (inc - int64_t(power[i])) + 16384) >> 15;
                power[i] = uint32_t(int64_t(power[i]) + correction);
#endif
            }
            inv = inverse_denominator(power[i]);
            inv_cache[i] = inv;
        } else {
            if (t == 0) continue;
            inv = inv_cache[i];
        }
        if (t != 0) train_scalar(weights[i], normalized_input(t, inv), err);
    }
#endif
}
} // namespace rmsprop
#endif // FUS_USE_RMSPROP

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
          sm_(256, sm_limit) {}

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

    void reset_transient() noexcept {
        cur_ = nullptr;
        st_ptr_ = nullptr;
    }

private:
    uint32_t mask_;
    ZeroBuf<NibbleBucket> table_;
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
          ht8_(1u << log2_ht8),
          ht4_(1u << log2_ht4),
          ht3_(allow_len3 ? (1u << 18) : 1u),
          sm_(64 * 2 * 8, 256) {}

    MatchModel(const MatchModel &o)
        : buf_(o.buf_),
          mask8_(o.mask8_), mask4_(o.mask4_), mask3_(o.mask3_),
          allow_len3_(o.allow_len3_),
          enhanced_2way_(o.enhanced_2way_),
          sm_(o.sm_),
          match_pos_(o.match_pos_),
          match_len_(o.match_len_),
          expected_byte_(o.expected_byte_),
          active_in_byte_(o.active_in_byte_),
          used_sm_(o.used_sm_),
          clone_index_(o.clone_index_) {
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
            active_in_byte_ = false;
            used_sm_ = false;
        }
    }

    void set_clone_index(bool v) noexcept { clone_index_ = v; }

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
        PairPos &q8 = ht8_[h8];
        PairPos &q4 = ht4_[h4];
        PairPos &q3 = ht3_[h3];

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
                try_pos(q8.p0, 6);
                try_pos(q8.p1, 6);
                if (best_len < 6) {
                    try_pos(q4.p0, 4);
                    try_pos(q4.p1, 4);
                }
                if (allow_len3_ && best_len < 4) {
                    try_pos(q3.p0, 3);
                    try_pos(q3.p1, 3);
                }
            } else {
                try_pos(q8.p0, 8);
                if (best_len == 0) try_pos(q8.p1, 8);
                if (best_len == 0) try_pos(q4.p0, 4);
                if (allow_len3_ && best_len == 0) try_pos(q3.p0, 3);
            }
            match_len_ = best_len;
            match_pos_ = best_pos;
        }

        q8.p1 = q8.p0;
        q8.p0 = pos;
        q4.p1 = q4.p0;
        q4.p0 = pos;
        if (allow_len3_) {
            q3.p1 = q3.p0;
            q3.p0 = pos;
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

    void rebind_buf(const uint8_t *buf) noexcept { buf_ = buf; }

    void reset_index() noexcept {
        ht8_ = ZeroBuf<PairPos>(ht8_.size());
        ht4_ = ZeroBuf<PairPos>(ht4_.size());
        ht3_ = ZeroBuf<PairPos>(ht3_.size());
        match_pos_ = 0;
        match_len_ = 0;
        expected_byte_ = 0;
        active_in_byte_ = false;
        used_sm_ = false;
    }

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
    bool active_in_byte_ = false;
    bool used_sm_ = false;
    bool clone_index_ = true;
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
// Auto-sleeping little-endian u16 sample residual experts and XRAY2D raster
// geometry lanes.  This is a deterministic integer port of the proven Rust v15
// domain mechanism.  The stride/phase detector uses only already revealed bytes;
// while asleep the mixer is invoked with exactly the original base-text input
// width, so sleeping costs no mixer multiplications and cannot perturb text.
// ---------------------------------------------------------------------------
static constexpr int U16_RING_BITS = 4;
static constexpr int U16_RING = 1 << U16_RING_BITS;
static constexpr int U16_RES_RADIUS = 512;
static constexpr int U16_RES_BINS = 1025; // exact signed residuals -512..=511
static constexpr int U16_LOW_BINS = 256;
static constexpr int U16_LOW_HCLASS = 40;
static constexpr int U16_LOW_QD = 16;
static constexpr int U16_LOW_CONTEXTS = U16_LOW_QD * U16_LOW_HCLASS;
static constexpr int U16_HIGH_CONTEXTS = U16_LOW_QD;
static constexpr uint32_t U16_SCALE_TOTAL = 4096;
static constexpr int U16_RESIDUAL_SCALE = FUS_U16_RESIDUAL_SCALE;

static constexpr uint8_t XRAY2D_GAP_LOW_ACT = 1;
static constexpr uint8_t XRAY2D_GAP_HIGH_ACT = 2;
static constexpr uint8_t XRAY2D_GAP_LOW_FOLD365 = 4;
static constexpr uint8_t XRAY2D_GAP_HIGH_FOLD365 = 8;
static constexpr uint8_t XRAY2D_CANONICAL_MASK =
    XRAY2D_GAP_LOW_ACT | XRAY2D_GAP_HIGH_ACT | XRAY2D_GAP_LOW_FOLD365 | XRAY2D_GAP_HIGH_FOLD365;
static constexpr uint8_t XRAY2D_OFF = 0;

static constexpr int RASTER_WMAX = 4096;
static constexpr int RASTER_SAMPLE_RING = 8192;
static constexpr int RASTER_COARSE_WIDTHS = 241; // 256 + 16*k, k=0..=240
static constexpr int RASTER_COARSE_SAMPLES = 20480;
static constexpr int RASTER_REFINE_SAMPLES = 4096;
static constexpr int RASTER_MAX_CANDIDATES = 66;
static constexpr int RASTER_PHASE_ROWS = 64;
static constexpr int RASTER_PHASE_RING = RASTER_PHASE_ROWS * RASTER_WMAX;
static constexpr int RASTER_ACTIVITY = 13;
static constexpr int RASTER_FOLD_CONTEXTS = 365;
static constexpr int RASTER_LOW_ACT_CONTEXTS = RASTER_ACTIVITY * U16_LOW_HCLASS;

static inline int u16_quantized_delta(int delta) noexcept {
    uint32_t ad = (uint32_t)std::abs(delta);
    int mag;
    if (ad == 0) mag = 0;
    else if (ad == 1) mag = 1;
    else if (ad < 4) mag = 2;
    else if (ad < 8) mag = 3;
    else if (ad < 16) mag = 4;
    else if (ad < 32) mag = 5;
    else if (ad < 64) mag = 6;
    else mag = 7;
    return ((delta < 0) ? 8 : 0) | mag;
}

static inline int u16_high_class(int h) noexcept {
    int v;
    if (h < 32) v = std::max(h, 0);
    else v = 32 + std::min((h - 32) >> 3, 7);
    return std::min(v, U16_LOW_HCLASS - 1);
}

static inline int u16_quantized_gradient(int g) noexcept {
    int a = std::abs(g);
    int mag;
    if (a == 0) mag = 0;
    else if (a <= 2) mag = 1;
    else if (a <= 6) mag = 2;
    else if (a <= 20) mag = 3;
    else mag = 4;
    return (g < 0) ? -mag : mag;
}

// Exact dense-rank sign fold for the three 9-valued quantized gradients.
static inline std::pair<int, bool> u16_folded_gradient_context(int q1, int q2, int q3) noexcept {
    int u1 = q1 + 4;
    int u2 = q2 + 4;
    int u3 = q3 + 4;
    int raw = u1 + 9 * u2 + 81 * u3;
    return {std::min(raw, 728 - raw), raw > 364};
}

static inline int u16_residual_bin(int r) noexcept {
    return (r >= -U16_RES_RADIUS && r < U16_RES_RADIUS) ? (r + U16_RES_RADIUS) : -1;
}

// paq ResidualMap-style evidence pair for two next-bit masses.  This uses the
// same integer division/Laplace scaling as the Rust implementation and the
// same 4096-entry stretch table already used by this codec's mixer inputs.
static inline std::pair<int16_t, int16_t> u16_evidence_pair(
    uint64_t n0, uint64_t n1, const std::array<int16_t, 4096> &stretch) noexcept {
    uint64_t raw_sum = n0 + n1;
    unsigned bits = raw_sum ? (64u - (unsigned)__builtin_clzll(raw_sum)) : 0u;
    unsigned shift = (bits > 10) ? (bits - 10) : 0;
    uint64_t sum_small = raw_sum >> shift;
    uint64_t n1s = (n1 >> shift) + 1;
    uint64_t dt = (1ull << 30) / (sum_small + 2);
    uint64_t p1 = ((n1s << 12) * dt) >> 30;
    int p1c = (int)std::min<uint64_t>(p1, 4095);
    int stretched = stretch[p1c];
    int a = (stretched * U16_RESIDUAL_SCALE) >> 8;
    int b = ((p1c - 2048) * U16_RESIDUAL_SCALE) >> 9;
    return {(int16_t)a, (int16_t)b};
}

// Extract MSB-first bit-tree window masses from a complete byte-value CDF.
static inline std::pair<uint64_t, uint64_t> u16_bit_window_masses(
    const std::array<uint32_t, 257> &cum, int bitpos, uint8_t partial) noexcept {
    int range = 1 << (7 - bitpos);
    int base = (bitpos == 0) ? 0 : (((int)partial << (8 - bitpos)) & 0xff);
    uint64_t n0 = (uint64_t)(cum[base + range] - cum[base]);
    uint64_t n1 = (uint64_t)(cum[base + 2 * range] - cum[base + range]);
    return {n0, n1};
}

enum class U16ByteRole { Low, High };

struct U16PredictorState {
    int prediction = 0;
    int low_context = 0;
    int high_context = 0;
    std::array<uint32_t, 257> low_cum{};
    std::array<uint32_t, 257> high_cum{};
};

struct U16ResidualPredictor {
    std::vector<uint16_t> low_counts;
    std::vector<uint32_t> low_totals;
    std::vector<uint16_t> high_counts;
    std::vector<uint32_t> high_totals;

    void ensure_init() {
        if (low_counts.empty()) {
            low_counts.assign(U16_LOW_CONTEXTS * U16_LOW_BINS, 0);
            low_totals.assign(U16_LOW_CONTEXTS, 0);
            high_counts.assign(U16_HIGH_CONTEXTS * U16_RES_BINS, 0);
            high_totals.assign(U16_HIGH_CONTEXTS, 0);
        }
    }

    inline const uint16_t *low_row(int context) const noexcept {
        return low_counts.data() + (size_t)context * U16_LOW_BINS;
    }

    inline const uint16_t *high_row(int context) const noexcept {
        return high_counts.data() + (size_t)context * U16_RES_BINS;
    }

    void update(int low_context, int high_context, int prediction, uint16_t actual) {
        int actual_i = (int)actual;
        int low_res = (actual_i - prediction) & 255;
        size_t lbase = (size_t)low_context * U16_LOW_BINS;
        ++low_counts[lbase + low_res];
        ++low_totals[low_context];
        if (low_totals[low_context] >= U16_SCALE_TOTAL) {
            for (size_t i = lbase; i < lbase + U16_LOW_BINS; ++i) low_counts[i] >>= 1;
            low_totals[low_context] >>= 1;
        }

        int r = actual_i - prediction;
        int bin = u16_residual_bin(r);
        size_t hbase = (size_t)high_context * U16_RES_BINS;
        if (bin >= 0) ++high_counts[hbase + bin];
        ++high_totals[high_context];
        if (high_totals[high_context] >= U16_SCALE_TOTAL) {
            for (size_t i = hbase; i < hbase + U16_RES_BINS; ++i) high_counts[i] >>= 1;
            high_totals[high_context] >>= 1;
        }
    }
};

struct RasterPrepState {
    bool active = false;
    U16ByteRole role = U16ByteRole::Low;
    int prediction = 0;
    int low_act_context = 0;
    int high_act_context = 0;
    int low_fold_context = 0;
    int high_fold_context = 0;
    bool fold_signflip = false;
    std::array<uint32_t, 257> low_act_cum{};
    std::array<uint32_t, 257> high_act_cum{};
    std::array<uint32_t, 257> low_fold_cum{};
    std::array<uint32_t, 257> high_fold_cum{};
};

static inline std::pair<int16_t, int16_t> raster_pair_from_cum(
    bool active, const std::array<uint32_t, 257> &cum, int bitpos, uint8_t partial,
    const std::array<int16_t, 4096> &stretch) noexcept {
    if (!active) return {0, 0};
    auto masses = u16_bit_window_masses(cum, bitpos, partial);
    return u16_evidence_pair(masses.first, masses.second, stretch);
}

struct RasterTables {
    std::vector<uint16_t> low_act_counts;
    std::vector<uint32_t> low_act_totals;
    std::vector<uint16_t> high_act_counts;
    std::vector<uint32_t> high_act_totals;
    std::vector<uint16_t> low_fold_counts;
    std::vector<uint32_t> low_fold_totals;
    std::vector<uint16_t> high_fold_counts;
    std::vector<uint32_t> high_fold_totals;

    explicit RasterTables(uint8_t mask) {
        if (mask & XRAY2D_GAP_LOW_ACT) {
            low_act_counts.assign(RASTER_LOW_ACT_CONTEXTS * U16_LOW_BINS, 0);
            low_act_totals.assign(RASTER_LOW_ACT_CONTEXTS, 0);
        }
        if (mask & XRAY2D_GAP_HIGH_ACT) {
            high_act_counts.assign(RASTER_ACTIVITY * U16_RES_BINS, 0);
            high_act_totals.assign(RASTER_ACTIVITY, 0);
        }
        if (mask & XRAY2D_GAP_LOW_FOLD365) {
            low_fold_counts.assign(RASTER_FOLD_CONTEXTS * U16_LOW_BINS, 0);
            low_fold_totals.assign(RASTER_FOLD_CONTEXTS, 0);
        }
        if (mask & XRAY2D_GAP_HIGH_FOLD365) {
            high_fold_counts.assign(RASTER_FOLD_CONTEXTS * U16_RES_BINS, 0);
            high_fold_totals.assign(RASTER_FOLD_CONTEXTS, 0);
        }
    }

    static inline void insert(std::vector<uint16_t> &counts, std::vector<uint32_t> &totals,
                              int context, int bins, int bin) {
        size_t base = (size_t)context * (size_t)bins;
        ++counts[base + bin];
        ++totals[context];
        if (totals[context] >= U16_SCALE_TOTAL) {
            for (size_t i = base; i < base + (size_t)bins; ++i) counts[i] >>= 1;
            totals[context] >>= 1;
        }
    }

    void update(const RasterPrepState &prep, uint16_t actual) {
        int actual_i = (int)actual;
        int low_res = (actual_i - prep.prediction) & 255;
        if (!low_act_counts.empty()) {
            insert(low_act_counts, low_act_totals, prep.low_act_context, U16_LOW_BINS, low_res);
        }
        if (!low_fold_counts.empty()) {
            insert(low_fold_counts, low_fold_totals, prep.low_fold_context, U16_LOW_BINS, low_res);
        }

        int r = actual_i - prep.prediction;
        if (!high_act_counts.empty()) {
            ++high_act_totals[prep.high_act_context];
            int bin = u16_residual_bin(r);
            if (bin >= 0) {
                size_t base = (size_t)prep.high_act_context * U16_RES_BINS;
                ++high_act_counts[base + bin];
            }
            int context = prep.high_act_context;
            if (high_act_totals[context] >= U16_SCALE_TOTAL) {
                size_t base = (size_t)context * U16_RES_BINS;
                for (size_t i = base; i < base + U16_RES_BINS; ++i) high_act_counts[i] >>= 1;
                high_act_totals[context] >>= 1;
            }
        }
        if (!high_fold_counts.empty()) {
            int rf = prep.fold_signflip ? -r : r;
            ++high_fold_totals[prep.high_fold_context];
            int bin = u16_residual_bin(rf);
            if (bin >= 0) {
                size_t base = (size_t)prep.high_fold_context * U16_RES_BINS;
                ++high_fold_counts[base + bin];
            }
            int context = prep.high_fold_context;
            if (high_fold_totals[context] >= U16_SCALE_TOTAL) {
                size_t base = (size_t)context * U16_RES_BINS;
                for (size_t i = base; i < base + U16_RES_BINS; ++i) high_fold_counts[i] >>= 1;
                high_fold_totals[context] >>= 1;
            }
        }
    }
};

// Causal raster-width/row-phase detector plus CALIC-style GAP residuals.
class Raster2D {
public:
    explicit Raster2D(uint8_t mask)
        : mask_(mask),
          sample_ring_(RASTER_SAMPLE_RING, 0),
          hdiff_ring_(RASTER_PHASE_RING, 0),
          tables_(mask) {}

    static constexpr int coarse_end() noexcept { return RASTER_WMAX + RASTER_COARSE_SAMPLES; }
    static constexpr int refine_end() noexcept { return coarse_end() + RASTER_REFINE_SAMPLES; }

    void complete_sample(uint16_t actual) {
        if (prep_.active) tables_.update(prep_, actual);

        int n = samples_;
        if (!coarse_done_ && !rejected_ && n >= RASTER_WMAX && n < coarse_end() &&
            ((n - RASTER_WMAX) & 3) == 0) {
            for (int k = 0; k < RASTER_COARSE_WIDTHS; ++k) {
                int w = 256 + 16 * k;
                uint64_t d = (uint64_t)std::min(std::abs((int)actual - sample_back(n, w)), 255);
                coarse_acc_[k] += d;
                ++coarse_cnt_[k];
            }
        }
        if (refine_active_ && !rejected_ && n >= coarse_end() && n < refine_end()) {
            for (int i = 0; i < refine_len_; ++i) {
                int w = refine_widths_[i];
                uint64_t d = (uint64_t)std::min(std::abs((int)actual - sample_back(n, w)), 255);
                refine_acc_[i] += d;
                ++refine_cnt_[i];
            }
        }

        uint16_t hdiff = 0;
        if (n != 0) {
            int prev = sample_ring_[(n - 1) & (RASTER_SAMPLE_RING - 1)];
            hdiff = (uint16_t)std::abs((int)actual - prev);
        }
        hdiff_ring_[n & (RASTER_PHASE_RING - 1)] = hdiff;
        sample_ring_[n & (RASTER_SAMPLE_RING - 1)] = actual;
        ++samples_;

        if (!coarse_done_ && !rejected_ && samples_ == coarse_end()) evaluate_coarse();
        if (refine_active_ && !rejected_ && samples_ == refine_end()) evaluate_refine();
        if (refine_done_ && !phase_evaluated_ && !rejected_ && width_ != 0 &&
            samples_ >= RASTER_PHASE_ROWS * width_) {
            evaluate_phase();
        }
    }

    void prepare(U16ByteRole role, uint8_t current_low) {
        prep_.active = false;
        if (!latched_ || rejected_ || mask_ == XRAY2D_OFF) return;
        int n = samples_;
        int width = width_;
        if (width == 0 || n < 2 * width + 1) {
            ++stat_boundary_suppressed_;
            return;
        }
        int col = (n + width - phase_) % width;
        if (col < 2 || col >= width - 1) {
            ++stat_boundary_suppressed_;
            return;
        }

        int a = sample_back(n, 1);
        int aa = sample_back(n, 2);
        int t = sample_back(n, width);
        int nw = sample_back(n, width + 1);
        int ne = sample_back(n, width - 1);
        int nn = sample_back(n, 2 * width);
        int nne = sample_back(n, 2 * width - 1);

        int dh = std::abs(a - aa) + std::abs(t - nw) + std::abs(t - ne);
        int dv = std::abs(a - nw) + std::abs(t - nn) + std::abs(ne - nne);
        int d = dv - dh;
        int base = ((a + t) >> 1) + ((ne - nw) >> 2);
        int prediction;
        if (d > 80) prediction = a;
        else if (d < -80) prediction = t;
        else if (d > 32) prediction = (base + a) >> 1;
        else if (d > 8) prediction = (3 * base + a) >> 2;
        else if (d < -32) prediction = (base + t) >> 1;
        else if (d < -8) prediction = (3 * base + t) >> 2;
        else prediction = base;

        int q1 = u16_quantized_gradient(ne - t);
        int q2 = u16_quantized_gradient(t - nw);
        int q3 = u16_quantized_gradient(nw - a);
        int qa = std::min(std::abs(q1) + std::abs(q2) + std::abs(q3), 12);
        auto folded = u16_folded_gradient_context(q1, q2, q3);

        prep_.active = true;
        prep_.role = role;
        prep_.prediction = prediction;
        prep_.low_act_context = qa * U16_LOW_HCLASS + u16_high_class(a >> 8);
        prep_.high_act_context = qa;
        prep_.low_fold_context = folded.first;
        prep_.high_fold_context = folded.first;
        prep_.fold_signflip = folded.second;

        if (role == U16ByteRole::Low) {
            if (mask_ & XRAY2D_GAP_LOW_ACT) {
                const uint16_t *counts = low_row(tables_.low_act_counts, prep_.low_act_context, U16_LOW_BINS);
                fill_low_cum(counts, prediction, prep_.low_act_cum);
            }
            if (mask_ & XRAY2D_GAP_LOW_FOLD365) {
                const uint16_t *counts = low_row(tables_.low_fold_counts, prep_.low_fold_context, U16_LOW_BINS);
                fill_low_cum(counts, prediction, prep_.low_fold_cum);
            }
        } else {
            if (mask_ & XRAY2D_GAP_HIGH_ACT) {
                const uint16_t *counts = low_row(tables_.high_act_counts, prep_.high_act_context, U16_RES_BINS);
                fill_high_cum(counts, prediction, current_low, false, prep_.high_act_cum);
            }
            if (mask_ & XRAY2D_GAP_HIGH_FOLD365) {
                const uint16_t *counts = low_row(tables_.high_fold_counts, prep_.high_fold_context, U16_RES_BINS);
                fill_high_cum(counts, prediction, current_low, folded.second, prep_.high_fold_cum);
            }
        }
        ++stat_prepared_samples_;
    }

    std::array<std::pair<int16_t, int16_t>, 4> input_pairs(
        int bitpos, uint8_t partial, const std::array<int16_t, 4096> &stretch) const {
        if (!prep_.active) {
            return {{{0, 0}, {0, 0}, {0, 0}, {0, 0}}};
        }
        bool low = prep_.role == U16ByteRole::Low;
        bool high = prep_.role == U16ByteRole::High;
        return {{
            raster_pair_from_cum(low && (mask_ & XRAY2D_GAP_LOW_ACT), prep_.low_act_cum, bitpos, partial, stretch),
            raster_pair_from_cum(high && (mask_ & XRAY2D_GAP_HIGH_ACT), prep_.high_act_cum, bitpos, partial, stretch),
            raster_pair_from_cum(low && (mask_ & XRAY2D_GAP_LOW_FOLD365), prep_.low_fold_cum, bitpos, partial, stretch),
            raster_pair_from_cum(high && (mask_ & XRAY2D_GAP_HIGH_FOLD365), prep_.high_fold_cum, bitpos, partial, stretch),
        }};
    }

    bool latched() const noexcept { return latched_; }
    int width() const noexcept { return width_; }
    int phase() const noexcept { return phase_; }
    int samples() const noexcept { return samples_; }
    uint64_t prepared() const noexcept { return stat_prepared_samples_; }

private:
    inline int sample_back(int n, int back) const noexcept {
        return (int)sample_ring_[(n - back) & (RASTER_SAMPLE_RING - 1)];
    }

    static inline const uint16_t *low_row(const std::vector<uint16_t> &counts, int context, int bins) noexcept {
        return counts.data() + (size_t)context * (size_t)bins;
    }

    static inline void fill_low_cum(const uint16_t *counts, int prediction,
                                    std::array<uint32_t, 257> &out) noexcept {
        uint32_t acc = 0;
        int pred_low = prediction & 255;
        for (int v = 0; v < 256; ++v) {
            out[v] = acc;
            acc += counts[(uint8_t)(v - pred_low)];
        }
        out[256] = acc;
    }

    static inline void fill_high_cum(const uint16_t *counts, int prediction, uint8_t low,
                                     bool signflip, std::array<uint32_t, 257> &out) noexcept {
        uint32_t acc = 0;
        int lo = (int)low;
        for (int v = 0; v < 256; ++v) {
            out[v] = acc;
            int r = (v << 8) + lo - prediction;
            if (signflip) r = -r;
            int bin = u16_residual_bin(r);
            if (bin >= 0) acc += counts[bin];
        }
        out[256] = acc;
    }

    void push_refine_width(int width) {
        if (width < 256 || width > RASTER_WMAX) return;
        for (int i = 0; i < refine_len_; ++i) {
            if (refine_widths_[i] == width) return;
        }
        if (refine_len_ < RASTER_MAX_CANDIDATES) refine_widths_[refine_len_++] = (uint16_t)width;
    }

    void evaluate_coarse() {
        coarse_done_ = true;
        int best = 0;
        for (int i = 1; i < RASTER_COARSE_WIDTHS; ++i) {
            if (coarse_acc_[i] < coarse_acc_[best]) best = i;
        }
        int best_width = 256 + 16 * best;
        uint64_t best_acc = coarse_acc_[best];
        int harmonic = 2 * best_width;
        uint64_t second = UINT64_MAX;
        for (int i = 0; i < RASTER_COARSE_WIDTHS; ++i) {
            if (i == best) continue;
            int w = 256 + 16 * i;
            if (std::abs(w - harmonic) <= 32) continue;
            second = std::min(second, coarse_acc_[i]);
        }
        if (second == UINT64_MAX || !(best_acc * 5 <= second * 4)) {
            rejected_ = true;
            return;
        }

        coarse_width_ = best_width;
        refine_len_ = 0;
        refine_primary_lo_ = std::max(best_width - 16, 256);
        refine_primary_hi_ = std::min(best_width + 16, RASTER_WMAX);
        for (int w = refine_primary_lo_; w <= refine_primary_hi_; ++w) push_refine_width(w);
        int hlo = std::max(harmonic - 16, 256);
        int hhi = std::min(harmonic + 16, RASTER_WMAX);
        for (int w = hlo; w <= hhi; ++w) push_refine_width(w);
        refine_active_ = true;
    }

    int refine_score(int width) const noexcept {
        for (int i = 0; i < refine_len_; ++i) {
            if ((int)refine_widths_[i] == width) return (int)std::min<uint64_t>(refine_acc_[i], (uint64_t)INT32_MAX);
        }
        return -1;
    }

    static inline bool margin_90(uint64_t best, uint64_t competitor) noexcept {
        return best * 10 <= competitor * 9;
    }

    void evaluate_refine() {
        refine_active_ = false;
        refine_done_ = true;
        int best = 0;
        for (int i = 1; i < refine_len_; ++i) {
            if (refine_acc_[i] < refine_acc_[best]) best = i;
        }
        int width = refine_widths_[best];
        uint64_t best_acc = refine_acc_[best];
        bool pass = width > refine_primary_lo_ && width < refine_primary_hi_ &&
                    width >= 257 && width < RASTER_WMAX;
        if (pass) {
            int left = refine_score(width - 1);
            int right = refine_score(width + 1);
            if (left < 0 || right < 0) pass = false;
            else {
                pass = pass && margin_90(best_acc, (uint64_t)left);
                pass = pass && margin_90(best_acc, (uint64_t)right);
            }
            int harmonic = 2 * width;
            if (harmonic <= RASTER_WMAX) {
                int h = refine_score(harmonic);
                if (h < 0) pass = false;
                else pass = pass && margin_90(best_acc, (uint64_t)h);
            }
        }
        if (!pass) {
            rejected_ = true;
            return;
        }
        width_ = width;
    }

    void evaluate_phase() {
        phase_evaluated_ = true;
        int width = width_;
        if (width == 0 || rejected_) return;
        int total = RASTER_PHASE_ROWS * width;
        std::vector<uint64_t> sums(width, 0);
        for (int i = 0; i < total; ++i) {
            sums[i % width] += hdiff_ring_[i & (RASTER_PHASE_RING - 1)];
        }
        int max_phase = 0;
        for (int i = 1; i < width; ++i) {
            if (sums[i] > sums[max_phase]) max_phase = i;
        }
        std::vector<uint64_t> ordered = sums;
        std::sort(ordered.begin(), ordered.end());
        uint64_t median = (width & 1) ? ordered[width / 2]
                                      : (ordered[width / 2 - 1] + ordered[width / 2]) / 2;
        uint64_t maxv = sums[max_phase];
        bool pass = (median == 0) ? (maxv > 0) : (maxv >= 4 * median);
        if (pass) {
            phase_ = max_phase;
            latched_ = true;
        } else {
            rejected_ = true;
        }
    }

    uint8_t mask_;
    int samples_ = 0;
    std::vector<uint16_t> sample_ring_;
    std::vector<uint16_t> hdiff_ring_;
    std::array<uint64_t, RASTER_COARSE_WIDTHS> coarse_acc_{};
    std::array<uint32_t, RASTER_COARSE_WIDTHS> coarse_cnt_{};
    bool coarse_done_ = false;
    int coarse_width_ = 0;
    std::array<uint16_t, RASTER_MAX_CANDIDATES> refine_widths_{};
    int refine_len_ = 0;
    int refine_primary_lo_ = 0;
    int refine_primary_hi_ = 0;
    std::array<uint64_t, RASTER_MAX_CANDIDATES> refine_acc_{};
    std::array<uint32_t, RASTER_MAX_CANDIDATES> refine_cnt_{};
    bool refine_active_ = false;
    bool refine_done_ = false;
    int width_ = 0;
    bool phase_evaluated_ = false;
    bool latched_ = false;
    bool rejected_ = false;
    int phase_ = 0;
    RasterTables tables_;
    RasterPrepState prep_;
    uint64_t stat_prepared_samples_ = 0;
    uint64_t stat_boundary_suppressed_ = 0;
};

// Sleeping u16 sample-domain residual expert collection.
class U16ResExperts {
public:
    U16ResExperts()
        : raster_mask_((FUS_USE_XRAY2D != 0) ? XRAY2D_CANONICAL_MASK : XRAY2D_OFF) {}

    inline uint8_t byte_at(size_t pos, size_t back) const noexcept {
        if (back == 0 || back > pos || back > U16_RING) return 0;
        return ring_[(pos - back) & (U16_RING - 1)];
    }

    inline std::pair<int, int> previous_samples(size_t pos, U16ByteRole role) const noexcept {
        uint8_t l1, h1, l2, h2;
        if (role == U16ByteRole::Low) {
            l1 = byte_at(pos, 2); h1 = byte_at(pos, 1);
            l2 = byte_at(pos, 4); h2 = byte_at(pos, 3);
        } else {
            l1 = byte_at(pos, 3); h1 = byte_at(pos, 2);
            l2 = byte_at(pos, 5); h2 = byte_at(pos, 4);
        }
        return {(int)l1 | ((int)h1 << 8), (int)l2 | ((int)h2 << 8)};
    }

    static void prepare_predictor(const U16ResidualPredictor &pred, U16PredictorState &state,
                                  int s1, int s2, bool linear, U16ByteRole role,
                                  uint8_t current_low) {
        int prediction = linear ? (2 * s1 - s2) : s1;
        int delta = s1 - s2;
        int qd = u16_quantized_delta(delta);
        int h1 = s1 >> 8;
        state.prediction = prediction;
        state.low_context = qd * U16_LOW_HCLASS + u16_high_class(h1);
        state.high_context = qd;

        if (role == U16ByteRole::Low) {
            uint32_t acc = 0;
            const uint16_t *counts = pred.low_row(state.low_context);
            int pred_low = prediction & 255;
            for (int v = 0; v < 256; ++v) {
                state.low_cum[v] = acc;
                acc += counts[(uint8_t)(v - pred_low)];
            }
            state.low_cum[256] = acc;
        } else {
            uint32_t acc = 0;
            const uint16_t *counts = pred.high_row(state.high_context);
            int low = (int)current_low;
            for (int v = 0; v < 256; ++v) {
                state.high_cum[v] = acc;
                int r = (v << 8) + low - prediction;
                int bin = u16_residual_bin(r);
                if (bin >= 0) acc += counts[bin];
            }
            state.high_cum[256] = acc;
        }
    }

    // Byte-boundary preparation for absolute byte position pos.  No future byte
    // is read: the ring contains only positions < pos at this point.
    inline void prepare(size_t pos) {
        role_active_ = false;
        if (!awake_) return;
        int low_phase = high_phase_ ^ 1;
        U16ByteRole role = (((int)(pos & 1)) == low_phase) ? U16ByteRole::Low : U16ByteRole::High;
        size_t needed = (role == U16ByteRole::Low) ? 4 : 5;
        if (pos < needed) return;
        role_ = role;
        role_active_ = true;
        ++stat_awake_bytes_;
        if (role == U16ByteRole::Low) ++stat_low_bytes_; else ++stat_high_bytes_;
        auto samples = previous_samples(pos, role);
        prepare_predictor(lin_, lin_state_, samples.first, samples.second, true, role, pending_low_);
        prepare_predictor(rep_, rep_state_, samples.first, samples.second, false, role, pending_low_);
        if (raster_) raster_->prepare(role, pending_low_);
    }

    static inline std::pair<int16_t, int16_t> pair_from_cum(
        bool active, const std::array<uint32_t, 257> &cum, int bitpos, uint8_t partial,
        const std::array<int16_t, 4096> &stretch) noexcept {
        if (!active) return {0, 0};
        auto masses = u16_bit_window_masses(cum, bitpos, partial);
        return u16_evidence_pair(masses.first, masses.second, stretch);
    }

    // Four evidence pairs in lane order: LIN low, LIN high, REP low, REP high.
    inline std::array<std::pair<int16_t, int16_t>, 4> input_pairs(
        int bitpos, uint8_t partial, const std::array<int16_t, 4096> &stretch) const {
        bool low = role_active_ && role_ == U16ByteRole::Low;
        bool high = role_active_ && role_ == U16ByteRole::High;
        return {{
            pair_from_cum(low, lin_state_.low_cum, bitpos, partial, stretch),
            pair_from_cum(high, lin_state_.high_cum, bitpos, partial, stretch),
            pair_from_cum(low, rep_state_.low_cum, bitpos, partial, stretch),
            pair_from_cum(high, rep_state_.high_cum, bitpos, partial, stretch),
        }};
    }

    inline std::array<std::pair<int16_t, int16_t>, 4> raster_input_pairs(
        int bitpos, uint8_t partial, const std::array<int16_t, 4096> &stretch) const {
        if (!raster_) return {{{0, 0}, {0, 0}, {0, 0}, {0, 0}}};
        return raster_->input_pairs(bitpos, partial, stretch);
    }

    // Reveal one complete byte at absolute position pos.  Ordering is fixed and
    // identical on encode and decode.
    inline void update_byte(uint8_t byte, size_t pos) {
        if (pos >= 2) {
            int phase = (int)(pos & 1);
            uint32_t e2 = (byte == byte_at(pos, 2)) ? 1u : 0u;
            uint32_t e1 = (byte == byte_at(pos, 1)) ? 1u : 0u;
            eq2_hits_[phase] += e2;
            eq1_hits_[phase] += e1;
            ++totals_[phase];
            if (!awake_ && std::min(totals_[0], totals_[1]) >= 256) {
                // Division-free necessary precondition for the exact q12 test
                // below.  Sleeping text almost never passes it, avoiding three
                // 64-bit divisions per input byte without changing wake timing.
                bool maybe_phase = false;
                for (int hp = 0; hp < 2; ++hp) {
                    maybe_phase |= ((uint64_t)eq2_hits_[hp] << 12) >= 1434ULL * totals_[hp];
                }
                int best_phase = -1;
                int best_margin = 0;
                if (maybe_phase) {
                    for (int hp = 0; hp < 2; ++hp) {
                        int lp = hp ^ 1;
                        uint64_t q2h = ((uint64_t)eq2_hits_[hp] << 12) / totals_[hp];
                        uint64_t q2l = ((uint64_t)eq2_hits_[lp] << 12) / totals_[lp];
                        uint64_t q1h = ((uint64_t)eq1_hits_[hp] << 12) / totals_[hp];
                        bool pass = q2h >= 1434 &&
                                    (int64_t)q2h - (int64_t)q2l >= 1024 &&
                                    (int64_t)q2h - (int64_t)q1h >= 819;
                        if (pass) {
                            int margin = (int)((int64_t)q2h - (int64_t)q2l);
                            if (margin > best_margin) {
                                best_margin = margin;
                                best_phase = hp;
                            }
                        }
                    }
                }
                if (best_phase >= 0) {
                    awake_ = true;
                    high_phase_ = best_phase;
                    lin_.ensure_init();
                    rep_.ensure_init();
                    if (raster_mask_ != XRAY2D_OFF && !raster_) {
                        raster_.emplace(raster_mask_);
                    }
                }
            }
        }

        // Train a complete sample at its high byte using state fixed before the
        // first high-bit was revealed.
        if (role_active_ && role_ == U16ByteRole::High) {
            uint16_t actual = (uint16_t)(((uint16_t)byte << 8) | pending_low_);
            lin_.update(lin_state_.low_context, lin_state_.high_context, lin_state_.prediction, actual);
            rep_.update(rep_state_.low_context, rep_state_.high_context, rep_state_.prediction, actual);
            ++stat_samples_trained_;
        }

        if (awake_ && (int)(pos & 1) == (high_phase_ ^ 1)) {
            pending_low_ = byte;
            raster_have_low_ = true;
        }

        if (awake_ && (int)(pos & 1) == high_phase_ && raster_have_low_) {
            uint16_t actual = (uint16_t)(((uint16_t)byte << 8) | pending_low_);
            if (raster_) raster_->complete_sample(actual);
            raster_have_low_ = false;
        }

        ring_[pos & (U16_RING - 1)] = byte;
        ++stat_bytes_;
    }

    bool awake() const noexcept { return awake_; }
    int high_phase() const noexcept { return high_phase_; }
    uint64_t trained() const noexcept { return stat_samples_trained_; }
    bool raster_latched() const noexcept { return raster_ && raster_->latched(); }
    int raster_width() const noexcept { return raster_ ? raster_->width() : 0; }
    int raster_samples() const noexcept { return raster_ ? raster_->samples() : 0; }

private:
    std::array<uint8_t, U16_RING> ring_{};
    std::array<uint32_t, 2> eq2_hits_{};
    std::array<uint32_t, 2> eq1_hits_{};
    std::array<uint32_t, 2> totals_{};
    bool awake_ = false;
    int high_phase_ = 0;
    uint8_t pending_low_ = 0;
    U16ByteRole role_ = U16ByteRole::Low;
    bool role_active_ = false;
    U16ResidualPredictor lin_;
    U16ResidualPredictor rep_;
    U16PredictorState lin_state_;
    U16PredictorState rep_state_;
    uint8_t raster_mask_;
    std::optional<Raster2D> raster_;
    bool raster_have_low_ = false;
    uint64_t stat_bytes_ = 0;
    uint64_t stat_awake_bytes_ = 0;
    uint64_t stat_low_bytes_ = 0;
    uint64_t stat_high_bytes_ = 0;
    uint64_t stat_samples_trained_ = 0;
};


// ---------------------------------------------------------------------------
// Auto-sleeping ZIP/JAR local-container structural experts.  This follows the
// Rust v15 causal parser: one isolated local signature is only a candidate;
// the family wakes only after a second plausible local header is encountered
// at the exact payload boundary.  Scanning, invalid, central-directory, and
// bulk-payload phases contribute exact zero mixer input.
// ---------------------------------------------------------------------------
static inline uint64_t zip_mix64(uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

class ZipBinaryContextTable {
public:
    ZipBinaryContextTable(int slots, int ways)
        : ways_(ways), slots_(slots), mask_(slots - 1) {}

    inline void mark_inactive() noexcept {
        active_context_ = false;
        participating_ = false;
        q12_ = 0;
        update_index_ = 0;
    }

    inline void prepare(uint64_t context, bool active, uint8_t bitctx) noexcept {
        active_context_ = active;
        participating_ = false;
        q12_ = 0;
        update_index_ = 0;
        if (!active) return;
        ensure_allocated();
        uint64_t key = zip_mix64(context ^ ((uint64_t)bitctx * 0xD1342543DE82EF95ULL)) | 1ULL;
        size_t home = (size_t)zip_mix64(key) & mask_;
        size_t first_empty = SIZE_MAX;
        size_t found = SIZE_MAX;
        for (int w = 0; w < ways_; ++w) {
            size_t idx = home * ways_ + w;
            uint64_t resident = entries_[idx].key;
            if (resident == key) {
                found = idx;
                break;
            }
            if (resident == 0 && first_empty == SIZE_MAX) first_empty = idx;
        }
        if (found != SIZE_MAX) {
            uint32_t z = entries_[found].n0;
            uint32_t o = entries_[found].n1;
            if (z + o != 0) {
                q12_ = (uint16_t)(((o + 1) * 4095u) / (z + o + 2u));
                participating_ = true;
            }
            update_index_ = found;
        } else if (first_empty != SIZE_MAX) {
            update_index_ = first_empty;
        } else {
            size_t victim_way = (size_t)(key >> 63) & 1u;
            update_index_ = home * ways_ + victim_way;
        }
        pending_key_ = key;
    }

    inline void update(uint8_t bit) noexcept {
        if (!active_context_) return;
        ensure_allocated();
        Entry &e = entries_[update_index_];
        if (e.key != pending_key_) {
            e.key = pending_key_;
            e.n0 = 0;
            e.n1 = 0;
        }
        uint32_t n0 = e.n0;
        uint32_t n1 = e.n1;
        if (n0 + n1 >= 31) {
            n0 >>= 1;
            n1 >>= 1;
        }
        if (bit == 0) ++n0; else ++n1;
        e.n0 = (uint8_t)std::min<uint32_t>(n0, 255);
        e.n1 = (uint8_t)std::min<uint32_t>(n1, 255);
    }

    inline bool prediction_q12(uint16_t &out) const noexcept {
        if (!participating_) return false;
        out = q12_;
        return true;
    }

private:
    inline void ensure_allocated() noexcept {
        if (entries_.empty()) entries_.resize((size_t)slots_ * ways_);
    }

    struct Entry {
        uint64_t key = 0;
        uint8_t n0 = 0;
        uint8_t n1 = 0;
        uint8_t pad[6] = {};
    };
    int ways_;
    int slots_;
    size_t mask_;
    std::vector<Entry> entries_;
    bool active_context_ = false;
    bool participating_ = false;
    size_t update_index_ = 0;
    uint16_t q12_ = 0;
    uint64_t pending_key_ = 0;
};

static constexpr uint8_t ZIPSTRUCT_FIXED = 1;
static constexpr uint8_t ZIPSTRUCT_NAME_HORIZ = 2;
static constexpr uint8_t ZIPSTRUCT_NAME_VERT = 4;
static constexpr uint8_t ZIPSTRUCT_EXTRA_PAYLOAD = 8;
static constexpr uint8_t ZIPSTRUCT_ALL =
    ZIPSTRUCT_FIXED | ZIPSTRUCT_NAME_HORIZ | ZIPSTRUCT_NAME_VERT | ZIPSTRUCT_EXTRA_PAYLOAD;
static constexpr int ZIP_MAX_NAME = 96;
static constexpr uint32_t ZIP_VERT_MIN_TOTAL = 8;

enum class ZipPhase { Scanning, Fixed, Name, Extra, Payload, ExpectSig };

static inline int zip_bit_of(uint8_t byte, int bitpos) noexcept {
    return (byte >> (7 - bitpos)) & 1;
}

static inline bool zip_prefix_matches(uint8_t prediction, int bitpos, uint8_t partial) noexcept {
    return bitpos == 0 || partial == (uint8_t)(prediction >> (8 - bitpos));
}

static inline uint64_t zip_pos_class(int pos) noexcept {
    if (pos < 16) return (uint64_t)pos;
    if (pos < 24) return 16;
    if (pos < 32) return 17;
    if (pos < 48) return 18;
    return 19;
}

static inline uint64_t zip_remaining_class(int remaining) noexcept {
    if (remaining <= 8) return (uint64_t)remaining;
    if (remaining <= 16) return 9;
    if (remaining <= 32) return 10;
    return 11;
}

static inline uint64_t zip_fixed_key(uint64_t ns, int off) noexcept {
    return (ns << 56) | (uint64_t)off;
}

class ZipStructExperts {
public:
    explicit ZipStructExperts(uint8_t mask)
        : mask_(mask),
          sig_table_(1 << 13, 2),
          meta_table_(1 << 13, 2),
          size_table_(1 << 13, 2),
          len_table_(1 << 13, 2),
          name_table_(1 << 14, 2),
          vert_table_(1 << 14, 2),
          extra_table_(1 << 13, 2) {}

    void prepare(size_t) {
        vertical_active_ = false;
        if (!awake_) return;
        switch (phase_) {
            case ZipPhase::Fixed:
            case ZipPhase::ExpectSig:
                break;
            case ZipPhase::Name:
                if (current_vertical_prefix_ && name_pos_ < prev_name_len_) {
                    int i = std::min(name_pos_, ZIP_MAX_NAME - 1);
                    uint32_t total = vert_total_[i];
                    uint32_t hits = vert_hits_[i];
                    if (total >= ZIP_VERT_MIN_TOTAL && hits * 5 >= total * 3) {
                        vertical_active_ = true;
                        vertical_prediction_ = prev_name_[i];
                        vertical_hits_ = hits;
                        vertical_total_ = total;
                    }
                }
                break;
            case ZipPhase::Extra:
            case ZipPhase::Payload:
            case ZipPhase::Scanning:
                break;
        }
    }

    inline int fixed_offset() const noexcept {
        if (!awake_) return -1;
        if (phase_ == ZipPhase::ExpectSig) return expect_index_;
        if (phase_ == ZipPhase::Fixed) return field_pos_;
        return -1;
    }

    static inline bool fixed_input(ZipBinaryContextTable &table, bool active,
                                   uint64_t ns, int off, uint8_t bitctx, uint16_t &out) noexcept {
        if (!active) {
            table.mark_inactive();
            return false;
        }
        table.prepare(zip_fixed_key(ns, off), true, bitctx);
        return table.prediction_q12(out);
    }

    inline bool sig_input(uint8_t bitctx, uint16_t &out) noexcept {
        int off0 = fixed_offset();
        bool active = (mask_ & ZIPSTRUCT_FIXED) && off0 >= 0 && off0 < 4;
        return fixed_input(sig_table_, active, 1, std::max(off0, 0), bitctx, out);
    }

    inline bool meta_input(uint8_t bitctx, uint16_t &out) noexcept {
        int off0 = fixed_offset();
        bool active = (mask_ & ZIPSTRUCT_FIXED) && off0 >= 0 &&
                      ((off0 >= 4 && off0 <= 9) || (off0 >= 11 && off0 <= 13));
        return fixed_input(meta_table_, active, 2, std::max(off0, 0), bitctx, out);
    }

    inline bool size_input(uint8_t bitctx, uint16_t &out) noexcept {
        int off0 = fixed_offset();
        bool active = (mask_ & ZIPSTRUCT_FIXED) && off0 >= 0 &&
                      ((off0 >= 19 && off0 <= 21) || (off0 >= 23 && off0 <= 25));
        return fixed_input(size_table_, active, 3, std::max(off0, 0), bitctx, out);
    }

    inline bool len_input(uint8_t bitctx, uint16_t &out) noexcept {
        int off0 = fixed_offset();
        bool active = (mask_ & ZIPSTRUCT_FIXED) && off0 >= 0 && off0 >= 26 && off0 <= 29;
        return fixed_input(len_table_, active, 4, std::max(off0, 0), bitctx, out);
    }

    inline bool name_input(uint8_t bitctx, uint16_t &out) noexcept {
        bool active = (mask_ & ZIPSTRUCT_NAME_HORIZ) && awake_ && phase_ == ZipPhase::Name;
        if (!active) {
            name_table_.mark_inactive();
            return false;
        }
        int rem = name_len_ - name_pos_;
        if (rem < 0) rem = 0;
        uint64_t key = (5ULL << 56) |
                       (zip_pos_class(name_pos_) << 44) |
                       (zip_remaining_class(rem) << 36) |
                       ((uint64_t)last_byte_ << 8);
        name_table_.prepare(key, true, bitctx);
        return name_table_.prediction_q12(out);
    }

    inline bool vert_input(int bitpos, uint8_t partial, uint8_t bitctx, uint16_t &out) noexcept {
        bool active = (mask_ & ZIPSTRUCT_NAME_VERT) && vertical_active_ && current_vertical_prefix_;
        if (!active) {
            vert_table_.mark_inactive();
            return false;
        }
        uint32_t total = std::max<uint32_t>(vertical_total_, 1);
        uint64_t rate8 = std::min<uint32_t>((vertical_hits_ * 8) / total, 8);
        uint64_t mature = (vertical_total_ >= ZIP_VERT_MIN_TOTAL) ? 1 : 0;
        uint64_t vb = (uint64_t)zip_bit_of(vertical_prediction_, bitpos);
        uint64_t pm = zip_prefix_matches(vertical_prediction_, bitpos, partial) ? 1 : 0;
        int rem = name_len_ - name_pos_;
        if (rem < 0) rem = 0;
        uint64_t key = (6ULL << 56) |
                       (zip_pos_class(name_pos_) << 48) |
                       (zip_remaining_class(rem) << 44) |
                       (mature << 40) | (rate8 << 32) | (vb << 8) | pm;
        vert_table_.prepare(key, true, bitctx);
        return vert_table_.prediction_q12(out);
    }

    inline int16_t vert_direct_input(int bitpos, uint8_t partial,
                                     const std::array<int16_t, 4096> &stretch) const noexcept {
        if ((mask_ & ZIPSTRUCT_NAME_VERT) == 0 || !vertical_active_ || !current_vertical_prefix_ ||
            !zip_prefix_matches(vertical_prediction_, bitpos, partial)) {
            return 0;
        }
        uint64_t total = vertical_total_;
        uint64_t hits = vertical_hits_;
        if (total < ZIP_VERT_MIN_TOTAL || hits * 2 <= total) return 0;
        uint64_t excess = hits * 2 - total;
        uint64_t lift = std::min<uint64_t>((2047ULL * excess) / (total + 8), 2047);
        if (lift == 0) return 0;
        int q = (int)std::min<uint64_t>(2048 + lift, 4095);
        int mag = stretch[q];
        if (mag == 0) return 0;
        return zip_bit_of(vertical_prediction_, bitpos) ? (int16_t)mag : (int16_t)(-mag);
    }

    inline bool extra_payload_input(uint8_t bitctx, uint16_t &out) noexcept {
        if ((mask_ & ZIPSTRUCT_EXTRA_PAYLOAD) == 0 || !awake_) {
            extra_table_.mark_inactive();
            return false;
        }
        uint64_t phase = 0;
        uint64_t off = 0;
        if (phase_ == ZipPhase::Extra) {
            phase = 1;
            off = (uint64_t)extra_pos_;
        } else if (phase_ == ZipPhase::Payload && payload_pos_ < 8) {
            phase = 2;
            off = (uint64_t)payload_pos_ | ((uint64_t)(method_ & 0xff) << 8);
        } else {
            extra_table_.mark_inactive();
            return false;
        }
        uint64_t key = (7ULL << 56) | (phase << 48) | off;
        extra_table_.prepare(key, true, bitctx);
        return extra_table_.prediction_q12(out);
    }

    inline void update_bit(uint8_t bit) noexcept {
        sig_table_.update(bit);
        meta_table_.update(bit);
        size_table_.update(bit);
        len_table_.update(bit);
        name_table_.update(bit);
        vert_table_.update(bit);
        extra_table_.update(bit);
    }

    void update_byte(uint8_t byte, size_t pos) {
        sig_shift_ = (sig_shift_ << 8) | byte;
        sig_bytes_ = std::min<uint32_t>(sig_bytes_ + 1, 0xffffffffu);

        switch (phase_) {
            case ZipPhase::Scanning:
                scanning_update();
                break;
            case ZipPhase::Fixed:
                consume_fixed(byte);
                break;
            case ZipPhase::Name: {
                if (name_pos_ < ZIP_MAX_NAME) current_name_[name_pos_] = byte;
                if (current_vertical_prefix_ && name_pos_ < prev_name_len_) {
                    int i = std::min(name_pos_, ZIP_MAX_NAME - 1);
                    if (byte != prev_name_[i]) current_vertical_prefix_ = false;
                }
                ++name_pos_;
                ++current_name_len_;
                if (name_pos_ >= name_len_) {
                    finish_name();
                    if (extra_len_ > 0) {
                        phase_ = ZipPhase::Extra;
                        extra_pos_ = 0;
                    } else {
                        phase_ = ZipPhase::Payload;
                        payload_pos_ = 0;
                        payload_remaining_ = compressed_size_;
                        if (payload_remaining_ == 0) finish_entry();
                    }
                }
                break;
            }
            case ZipPhase::Extra:
                ++extra_pos_;
                if (extra_pos_ >= extra_len_) {
                    phase_ = ZipPhase::Payload;
                    payload_pos_ = 0;
                    payload_remaining_ = compressed_size_;
                    if (payload_remaining_ == 0) finish_entry();
                }
                break;
            case ZipPhase::Payload:
                ++payload_pos_;
                if (payload_remaining_ > 0) --payload_remaining_;
                if (payload_remaining_ == 0) finish_entry();
                break;
            case ZipPhase::ExpectSig: {
                static constexpr uint8_t LOCAL_SIG[4] = {0x50, 0x4b, 0x03, 0x04};
                int idx = expect_index_;
                if (byte != LOCAL_SIG[idx]) {
                    invalidate_to_scanning();
                    scanning_update();
                } else {
                    ++expect_index_;
                    if (expect_index_ == 4) {
                        bool was_awake = awake_;
                        start_entry(true);
                        if (!was_awake && awake_) wake_pos_ = pos;
                    }
                }
                break;
            }
        }
        last_byte_ = byte;
    }

    bool awake() const noexcept { return awake_; }

private:
    static constexpr uint32_t LOCAL_SIG_U32 = 0x504b0304u; // big-endian rolling signature bytes

    void reset_entry_fields() {
        field_pos_ = 4;
        version_ = 0;
        flags_ = 0;
        method_ = 0;
        compressed_size_ = 0;
        uncompressed_size_ = 0;
        name_len_ = 0;
        extra_len_ = 0;
        name_pos_ = 0;
        extra_pos_ = 0;
        payload_pos_ = 0;
        payload_remaining_ = 0;
        current_name_len_ = 0;
        current_vertical_prefix_ = have_prev_name_;
        vertical_active_ = false;
    }

    void start_entry(bool chained) {
        chain_len_ = chained ? chain_len_ + 1 : 1;
        ++entries_seen_;
        reset_entry_fields();
        phase_ = ZipPhase::Fixed;
        if (!awake_ && chain_len_ >= 2) awake_ = true;
    }

    bool plausible_header() const noexcept {
        return version_ >= 10 && version_ <= 63 &&
               (flags_ & 0x0008) == 0 &&
               (method_ == 0 || method_ == 8) &&
               name_len_ > 0 && name_len_ <= 255 &&
               extra_len_ <= 256 &&
               compressed_size_ < (1u << 31) &&
               uncompressed_size_ < (1u << 31);
    }

    void finish_name() {
        if (have_prev_name_) {
            int n = std::min(std::min(current_name_len_, prev_name_len_), ZIP_MAX_NAME);
            bool prefix = true;
            for (int i = 0; i < n; ++i) {
                if (!prefix) break;
                ++vert_total_[i];
                if (current_name_[i] == prev_name_[i]) ++vert_hits_[i];
                else prefix = false;
            }
        }
        prev_name_ = current_name_;
        prev_name_len_ = std::min(current_name_len_, ZIP_MAX_NAME);
        have_prev_name_ = true;
    }

    void scanning_update() {
        if (sig_bytes_ >= 4 && sig_shift_ == LOCAL_SIG_U32) start_entry(false);
    }

    void invalidate_to_scanning() {
        phase_ = ZipPhase::Scanning;
        chain_len_ = 0;
    }

    void finish_entry() {
        phase_ = ZipPhase::ExpectSig;
        expect_index_ = 0;
    }

    void consume_fixed(uint8_t byte) {
        int pos = field_pos_;
        uint32_t b = byte;
        switch (pos) {
            case 4: version_ = (uint16_t)((version_ & 0xff00) | byte); break;
            case 5: version_ = (uint16_t)((version_ & 0x00ff) | ((uint16_t)byte << 8)); break;
            case 6: flags_ = (uint16_t)((flags_ & 0xff00) | byte); break;
            case 7: flags_ = (uint16_t)((flags_ & 0x00ff) | ((uint16_t)byte << 8)); break;
            case 8: method_ = (uint16_t)((method_ & 0xff00) | byte); break;
            case 9: method_ = (uint16_t)((method_ & 0x00ff) | ((uint16_t)byte << 8)); break;
            case 18: case 19: case 20: case 21:
                compressed_size_ |= b << ((pos - 18) * 8);
                break;
            case 22: case 23: case 24: case 25:
                uncompressed_size_ |= b << ((pos - 22) * 8);
                break;
            case 26: name_len_ = (name_len_ & 0xff00) | byte; break;
            case 27: name_len_ = (name_len_ & 0x00ff) | ((int)byte << 8); break;
            case 28: extra_len_ = (extra_len_ & 0xff00) | byte; break;
            case 29: extra_len_ = (extra_len_ & 0x00ff) | ((int)byte << 8); break;
            default: break;
        }
        if (pos < 29) {
            field_pos_ = pos + 1;
            return;
        }
        if (!plausible_header()) {
            invalidate_to_scanning();
        } else if (name_len_ > 0) {
            phase_ = ZipPhase::Name;
            name_pos_ = 0;
            current_name_len_ = 0;
        } else if (extra_len_ > 0) {
            phase_ = ZipPhase::Extra;
            extra_pos_ = 0;
        } else {
            phase_ = ZipPhase::Payload;
            payload_pos_ = 0;
            payload_remaining_ = compressed_size_;
            if (payload_remaining_ == 0) finish_entry();
        }
    }

    ZipPhase phase_ = ZipPhase::Scanning;
    uint8_t mask_;
    bool awake_ = false;
    size_t wake_pos_ = 0;
    uint32_t chain_len_ = 0;
    uint64_t entries_seen_ = 0;
    uint32_t sig_shift_ = 0;
    uint32_t sig_bytes_ = 0;
    int expect_index_ = 0;
    uint8_t last_byte_ = 0;

    int field_pos_ = 0;
    uint16_t version_ = 0;
    uint16_t flags_ = 0;
    uint16_t method_ = 0;
    uint32_t compressed_size_ = 0;
    uint32_t uncompressed_size_ = 0;
    int name_len_ = 0;
    int extra_len_ = 0;
    int name_pos_ = 0;
    int extra_pos_ = 0;
    int payload_pos_ = 0;
    uint32_t payload_remaining_ = 0;

    std::array<uint8_t, ZIP_MAX_NAME> current_name_{};
    int current_name_len_ = 0;
    std::array<uint8_t, ZIP_MAX_NAME> prev_name_{};
    int prev_name_len_ = 0;
    bool have_prev_name_ = false;
    bool current_vertical_prefix_ = false;
    std::array<uint32_t, ZIP_MAX_NAME> vert_total_{};
    std::array<uint32_t, ZIP_MAX_NAME> vert_hits_{};

    bool vertical_active_ = false;
    uint8_t vertical_prediction_ = 0;
    uint32_t vertical_hits_ = 0;
    uint32_t vertical_total_ = 0;

    ZipBinaryContextTable sig_table_;
    ZipBinaryContextTable meta_table_;
    ZipBinaryContextTable size_table_;
    ZipBinaryContextTable len_table_;
    ZipBinaryContextTable name_table_;
    ZipBinaryContextTable vert_table_;
    ZipBinaryContextTable extra_table_;
};

static constexpr int BASE_MODELS = 40;
// The fused domain geometry deliberately uses only the stronger first member
// of each U16/XRAY evidence pair.  Measurements on the verified domain branch
// showed the redundant second members cost just 26 B on xray; packing the
// experts this way keeps the complete domain block exactly in inputs 40..55.
static constexpr int DOMAIN_MODELS = 16;
static constexpr int NUM_MODELS = BASE_MODELS + DOMAIN_MODELS;
static constexpr int U16_DOMAIN_END = BASE_MODELS + 8;

class Mixer {
public:
    Mixer(int num_contexts, int lr_shift = 7, int lr_percent = 100, bool use_rmsprop = true)
        : lr_shift_(lr_shift), lr_percent_(lr_percent), use_rmsprop_(use_rmsprop),
          weights_(num_contexts * NUM_MODELS, (FUS_USE_TOP3 ? FUS_MIX_INIT : 128)), cnt_(num_contexts, 0)
#if FUS_USE_RMSPROP
          , power_(use_rmsprop ? num_contexts * NUM_MODELS : 0, 0),
          inv_cache_(use_rmsprop ? num_contexts * NUM_MODELS : 0, rmsprop::inverse_denominator(0)),
          precond_ticks_(use_rmsprop ? num_contexts : 0, 0)
#endif
    {
        // Domain lanes are zero-initialized exactly as in the Rust integration.
        // They are not read while asleep; once awake, useful evidence can grow
        // without taxing the vulnerable cold-start region.
        for (int c = 0; c < num_contexts; ++c) {
            for (int i = 32; i < NUM_MODELS; ++i) weights_[(size_t)c * NUM_MODELS + i] = FUS_DOMAIN_INIT;
        }
    }

    inline void zero_input_weights_from(int first) noexcept {
        if (first >= NUM_MODELS) return;
        const int rows = (int)weights_.size() / NUM_MODELS;
        for (int c = 0; c < rows; ++c) {
            int16_t *w = &weights_[(size_t)c * NUM_MODELS];
            for (int i = first; i < NUM_MODELS; ++i) w[i] = 0;
        }
    }

#if PIPR_NEON
    template <int CHUNKS>
    static inline int32_t dot_neon_fixed(const int16_t *inputs, const int16_t *w) noexcept {
        int32x4_t acc = vdupq_n_s32(0);
        for (int k = 0; k < CHUNKS; ++k) {
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t wv = vld1q_s16(w + k * 8);
            acc = vmlal_s16(acc, vget_low_s16(xv), vget_low_s16(wv));
            acc = vmlal_s16(acc, vget_high_s16(xv), vget_high_s16(wv));
        }
        return vaddvq_s32(acc);
    }

    template <int CHUNKS>
    static inline void train_neon_fixed(int16_t *w, const int16_t *inputs, int16_t err16) noexcept {
        int16x8_t verr = vdupq_n_s16(err16);
        for (int k = 0; k < CHUNKS; ++k) {
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t wv = vld1q_s16(w + k * 8);
            wv = vqaddq_s16(wv, vqrdmulhq_s16(xv, verr));
            vst1q_s16(w + k * 8, wv);
        }
    }
#endif

    template <int ACTIVE_MODELS>
    inline int predict(int cx, const int16_t *inputs) noexcept {
        static_assert(ACTIVE_MODELS > 0 && ACTIVE_MODELS <= NUM_MODELS && (ACTIVE_MODELS % 8) == 0);
        cxt_ = cx;
        const int16_t *w = &weights_[(size_t)cx * NUM_MODELS];
        int32_t sum = 0;
#if PIPR_NEON
        sum = dot_neon_fixed<ACTIVE_MODELS / 8>(inputs, w);
#else
        for (int i = 0; i < ACTIVE_MODELS; ++i) sum += (int32_t)inputs[i] * (int32_t)w[i];
#endif
        int d = sum >> 11;
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    template <int ACTIVE_MODELS>
    inline void update(int bit, const int16_t *inputs) noexcept {
        static_assert(ACTIVE_MODELS > 0 && ACTIVE_MODELS <= NUM_MODELS && (ACTIVE_MODELS % 8) == 0);
#if FUS_USE_ADAPTIVE_LR
        uint8_t &c = cnt_[cxt_];
        int32_t lr = (G_TAB.mixer_lr[c] * lr_percent_) / 100;
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)last_p16_) * lr) >> 16;
        if (err32 == 0) return;
        int16_t err16 = (int16_t)std::clamp(err32, -32767, 32767);
        int16_t *w = &weights_[(size_t)cxt_ * NUM_MODELS];
#if FUS_USE_RMSPROP
        if (use_rmsprop_) {
            const int base = cxt_ * NUM_MODELS;
            bool refresh = true;
            if constexpr (FUS_RMSPROP_STRIDE != 1) {
                uint8_t tick = precond_ticks_[cxt_];
                precond_ticks_[cxt_] = uint8_t(tick + 1);
                refresh = (tick % FUS_RMSPROP_STRIDE) == 0;
            }
            rmsprop::train_update<ACTIVE_MODELS>(w, &power_[base], &inv_cache_[base], inputs, err16, refresh);
            return;
        }
#endif
#if PIPR_NEON
        train_neon_fixed<ACTIVE_MODELS / 8>(w, inputs, err16);
#else
        for (int i = 0; i < ACTIVE_MODELS; ++i) {
            int32_t delta = ((int32_t)inputs[i] * err16 + 16384) >> 15;
            w[i] = (int16_t)std::clamp<int32_t>((int32_t)w[i] + delta, -32768, 32767);
        }
#endif
#else
        int32_t err = ((bit ? 65536 : 0) - (int32_t)last_p16_) >> lr_shift_;
        if (err == 0) return;
        int16_t *w = &weights_[(size_t)cxt_ * NUM_MODELS];
#if FUS_USE_RMSPROP
        if (use_rmsprop_) {
            const int base = cxt_ * NUM_MODELS;
            bool refresh = true;
            if constexpr (FUS_RMSPROP_STRIDE != 1) {
                uint8_t tick = precond_ticks_[cxt_];
                precond_ticks_[cxt_] = uint8_t(tick + 1);
                refresh = (tick % FUS_RMSPROP_STRIDE) == 0;
            }
            rmsprop::train_update<ACTIVE_MODELS>(w, &power_[base], &inv_cache_[base], inputs, err, refresh);
            return;
        }
#endif
#if PIPR_NEON
        int32x4_t verr = vdupq_n_s32(err);
        for (int k = 0; k < ACTIVE_MODELS / 8; ++k) {
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t wv = vld1q_s16(w + k * 8);
            int32x4_t lo = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_low_s16(xv)), verr), 10);
            int32x4_t hi = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_high_s16(xv)), verr), 10);
            int16x8_t delta = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
            wv = vqaddq_s16(wv, delta);
            vst1q_s16(w + k * 8, wv);
        }
#else
        for (int i = 0; i < ACTIVE_MODELS; ++i) {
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
    [[maybe_unused]] int lr_shift_;
    int lr_percent_ = 100;
    bool use_rmsprop_ = true;
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
    std::vector<int16_t> weights_;
    std::vector<uint8_t> cnt_;
#if FUS_USE_RMSPROP
    std::vector<uint32_t> power_;
    std::vector<uint32_t> inv_cache_;
    std::vector<uint8_t> precond_ticks_;
#endif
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
    [[maybe_unused]] int rate_;
    int idx_ = 0;
    std::vector<uint32_t> t_;
};

inline constexpr std::array<int32_t, 33> SSE_SQUASH_BASE = {
    1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047,
    2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085,
    4089, 4092, 4093, 4094,
};

constexpr int sse_squash12(int d) noexcept {
    if (d > 2047) return 4095;
    if (d < -2047) return 0;
    int w = d & 127;
    int i = (d >> 7) + 16;
    return (SSE_SQUASH_BASE[i] * (128 - w) + SSE_SQUASH_BASE[i + 1] * w + 64) >> 7;
}

constexpr std::array<int16_t, 4096> make_sse_stretch12() {
    std::array<int16_t, 4096> t{};
    int pi = 0;
    for (int x = -2047; x <= 2047; ++x) {
        int i = sse_squash12(x);
        while (pi <= i) {
            t[pi] = (int16_t)x;
            ++pi;
        }
    }
    t[4095] = 2047;
    return t;
}

inline constexpr std::array<int16_t, 4096> SSE_STRETCH12 = make_sse_stretch12();

constexpr std::array<uint32_t, 1024> make_sse_apm_dt() {
    std::array<uint32_t, 1024> out{};
    for (int i = 0; i < 1024; ++i) out[i] = 16384u / (uint32_t)(i + i + 3);
    return out;
}

inline constexpr std::array<uint32_t, 1024> SSE_APM_DT = make_sse_apm_dt();

static_assert(sse_squash12(-2047) == 1);
static_assert(sse_squash12(-256) == 1101);
static_assert(sse_squash12(0) == 2047);
static_assert(sse_squash12(256) == 2994);
static_assert(sse_squash12(2048) == 4095);

static inline uint32_t paq_hash2(uint8_t aa, uint8_t bb) noexcept {
    uint32_t a = aa, b = bb;
    uint32_t h = a * 200002979u + b * 30005491u +
                 0xffffffffu * 50004239u +
                 0xffffffffu * 70004807u +
                 0xffffffffu * 110002499u;
    return h ^ (h >> 9) ^ (a >> 2) ^ (b >> 3) ^
           (0xffffffffu >> 4) ^ (0xffffffffu >> 5) ^ (0xffffffffu >> 6);
}

static inline uint32_t paq_hash3(uint8_t aa, uint8_t bb, uint8_t cc) noexcept {
    uint32_t a = aa, b = bb, c = cc;
    uint32_t h = a * 200002979u + b * 30005491u + c * 50004239u +
                 0xffffffffu * 70004807u +
                 0xffffffffu * 110002499u;
    return h ^ (h >> 9) ^ (a >> 2) ^ (b >> 3) ^ (c >> 4) ^
           (0xffffffffu >> 5) ^ (0xffffffffu >> 6);
}

class BitApmPaq {
public:
    BitApmPaq(int contexts, int nodes, bool paq_q4, int limit)
        : nodes_(nodes), paq_q4_(paq_q4), limit_((uint32_t)limit),
          table_((size_t)contexts * (size_t)nodes) {
        for (int c = 0; c < contexts; ++c) {
            for (int j = 0; j < nodes; ++j) {
                int x;
                if (paq_q4) {
                    x = -2048 + 256 * j;
                } else {
                    x = ((j * 2 + 1) * 4096) / (2 * nodes) - 2048;
                }
                table_[(size_t)c * (size_t)nodes + (size_t)j] =
                    ((uint32_t)sse_squash12(x) << 20) + 6u;
            }
        }
    }

    inline int predict(int x, int cxt) noexcept {
        int scaled = (x + 2048) * (paq_q4_ ? 16 : (nodes_ - 1));
        uint32_t wt = (uint32_t)(scaled & 4095);
        int slot = scaled >> 12;
        if (slot > nodes_ - 2) slot = nodes_ - 2;
        size_t base = (size_t)cxt * (size_t)nodes_ + (size_t)slot;
        uint64_t a = table_[base] >> 13;
        uint64_t b = table_[base + 1] >> 13;
        int out = (int)((a * (uint64_t)(4096u - wt) + b * (uint64_t)wt) >> 19);
        last_ = base + (size_t)(wt >> 11);
        active_ = true;
        return out;
    }

    inline void update(int bit) noexcept {
        if (!active_) return;
        size_t idx = last_;
        uint32_t p0 = table_[idx];
        uint32_t n = p0 & 1023u;
        uint32_t pr = p0 >> 10;
        if (n < limit_) {
            p0 += 1u;
        } else {
            p0 = (p0 & 0xfffffc00u) | limit_;
        }
        uint32_t target = bit ? (1u << 22) : 0u;
        uint32_t dt = SSE_APM_DT[n];
        int32_t diff = (int32_t)(target - pr);
        diff >>= 3;
        uint32_t delta = (uint32_t)diff * dt;
        p0 += delta & 0xfffffc00u;
        table_[idx] = p0;
        active_ = false;
    }

    inline void prefetch_row(int cxt) const noexcept {
        const uint32_t *row = table_.data() + (size_t)cxt * (size_t)nodes_;
        __builtin_prefetch(row, 0, 3);
        __builtin_prefetch((const char *)row + 64, 0, 3);
    }

    size_t memory_bytes() const noexcept { return table_.size() * sizeof(uint32_t); }

private:
    int nodes_;
    bool paq_q4_;
    uint32_t limit_;
    size_t last_ = 0;
    bool active_ = false;
    std::vector<uint32_t> table_;
};

class BitSseCascade {
public:
    BitSseCascade() {
#if FUS_SSE_STAGE0
        apms_.emplace_back(256, 18, false, 1023);
        apms_.emplace_back(256, 20, false, 1023);
        apms_.emplace_back(256, 24, false, 1023);
#endif
        static_assert(FUS_SSE_W1 >= 6 && FUS_SSE_W1 <= 16);
        static_assert(FUS_SSE_W2 >= 6 && FUS_SSE_W2 <= 16);
        static_assert(FUS_SSE_W3 >= 6 && FUS_SSE_W3 <= 16);
        cascade_apms_.emplace_back(1 << FUS_SSE_W1, 17, true, 1023);
        cascade_apms_.emplace_back(1 << FUS_SSE_W2, 17, true, 1023);
        cascade_apms_.emplace_back(1 << FUS_SSE_W3, 17, true, 1023);
#if FUS_SSE_FOURTH
        cascade_apms_.emplace_back(1 << 15, 17, true, 1023);
#endif
    }

    inline int predict(int pr, int node, uint32_t prev1_hi, uint32_t hash2, uint32_t hash3,
                       uint32_t key4, uint32_t bankbit, int match_bucket) noexcept {
        int pin = std::clamp(pr, 1, 4094);
        int pcur = pin;
#if FUS_SSE_STAGE0
        static constexpr int weights[3] = {1, 2, 1};
        int x = SSE_STRETCH12[pin];
        int acc = 0;
        for (int i = 0; i < 3; ++i) acc += apms_[i].predict(x, node) * weights[i];
        int pavg = (acc + 2) / 4;
        pcur = (pavg * 15 + pin + 8) / 16;
#endif

        int xcur = SSE_STRETCH12[std::clamp(pcur, 1, 4094)];
        uint32_t nnode = (uint32_t)node;
        constexpr uint32_t mask1 = (1u << FUS_SSE_W1) - 1u;
        constexpr uint32_t mask2 = (1u << FUS_SSE_W2) - 1u;
        constexpr uint32_t mask3 = (1u << FUS_SSE_W3) - 1u;
        uint32_t bank1 = bankbit;
        uint32_t bank2 = bankbit;
        uint32_t bank3 = bankbit;
        uint32_t bank4 = bankbit;
#if FUS_SSE_CTX_MODE == 6
        bank2 = bank3 = bank4 = 0;
#elif FUS_SSE_CTX_MODE == 7
        bank1 = 0;
#elif FUS_SSE_CTX_MODE == 8
        bank1 = bank2 = bank3 = 0;
#elif FUS_SSE_CTX_MODE == 9
        bank2 = bank3 = 0;
#endif
        uint32_t c1 = ((nnode | prev1_hi) ^ bank1) & mask1;
        int p1 = cascade_apms_[0].predict(xcur, (int)c1);
        uint32_t c2 = ((nnode ^ hash2) ^ bank2) & mask2;
        int p2 = cascade_apms_[1].predict(xcur, (int)c2);
        uint32_t c3 = ((nnode ^ hash3) ^ bank3) & mask3;
        int p3 = cascade_apms_[2].predict(xcur, (int)c3);
#if FUS_SSE_FOURTH
        constexpr uint32_t mask4 = (1u << 15) - 1u;
#if FUS_SSE_FOURTH == 1
        uint32_t key = hash2 ^ ((uint32_t)(match_bucket + 1) * 0x9e3779u);
#elif FUS_SSE_FOURTH == 2
        uint32_t key = key4;
        (void)match_bucket;
#else
        uint32_t key = (uint32_t)match_bucket ^ key4;
#endif
        uint32_t c4 = ((nnode ^ key) ^ bank4) & mask4;
        int p4 = cascade_apms_[3].predict(xcur, (int)c4);
        static_assert(FUS_SSE_FOURTH_W >= 1 && FUS_SSE_FOURTH_W <= 4);
        constexpr int fw = FUS_SSE_FOURTH_W;
        constexpr int fsum = 4 + fw;
        pcur = (p1 + 2 * p2 + p3 + fw * p4 + fsum / 2) / fsum;
#else
        (void)key4;
        (void)match_bucket;
        pcur = (p1 + 2 * p2 + p3 + 2) / 4;
#endif
        return pcur;
    }

    inline void prefetch_rows(int node, uint32_t prev1_hi, uint32_t hash2, uint32_t hash3,
                              uint32_t key4, uint32_t bankbit, int match_bucket) const noexcept {
        uint32_t nnode = (uint32_t)node;
        constexpr uint32_t mask1 = (1u << FUS_SSE_W1) - 1u;
        constexpr uint32_t mask2 = (1u << FUS_SSE_W2) - 1u;
        constexpr uint32_t mask3 = (1u << FUS_SSE_W3) - 1u;
        uint32_t bank1 = bankbit;
        uint32_t bank2 = bankbit;
        uint32_t bank3 = bankbit;
        uint32_t bank4 = bankbit;
#if FUS_SSE_CTX_MODE == 6
        bank2 = bank3 = bank4 = 0;
#elif FUS_SSE_CTX_MODE == 7
        bank1 = 0;
#elif FUS_SSE_CTX_MODE == 8
        bank1 = bank2 = bank3 = 0;
#elif FUS_SSE_CTX_MODE == 9
        bank2 = bank3 = 0;
#endif
        cascade_apms_[0].prefetch_row((int)(((nnode | prev1_hi) ^ bank1) & mask1));
        cascade_apms_[1].prefetch_row((int)(((nnode ^ hash2) ^ bank2) & mask2));
        cascade_apms_[2].prefetch_row((int)(((nnode ^ hash3) ^ bank3) & mask3));
#if FUS_SSE_FOURTH
        constexpr uint32_t mask4 = (1u << 15) - 1u;
#if FUS_SSE_FOURTH == 1
        uint32_t key = hash2 ^ ((uint32_t)(match_bucket + 1) * 0x9e3779u);
#elif FUS_SSE_FOURTH == 2
        uint32_t key = key4;
        (void)match_bucket;
#else
        uint32_t key = (uint32_t)match_bucket ^ key4;
#endif
        cascade_apms_[3].prefetch_row((int)(((nnode ^ key) ^ bank4) & mask4));
#else
        (void)key4;
        (void)match_bucket;
#endif
    }

    inline void update(int bit) noexcept {
        for (auto &apm : apms_) apm.update(bit);
        for (auto &apm : cascade_apms_) apm.update(bit);
    }

    size_t memory_bytes() const noexcept {
        size_t out = 0;
        for (const auto &apm : apms_) out += apm.memory_bytes();
        for (const auto &apm : cascade_apms_) out += apm.memory_bytes();
        return out;
    }

private:
    std::vector<BitApmPaq> apms_;
    std::vector<BitApmPaq> cascade_apms_;
};

static inline int sse_pin_from_p16(uint32_t p16) noexcept {
#if FUS_SSE_PIN_MODE == 1
    int q = (int)((p16 + 8u) >> 4);
#elif FUS_SSE_PIN_MODE == 2
    int q = (int)(((uint64_t)p16 * 4095u + 32767u) / 65535u);
#else
    int q = (int)(p16 >> 4);
#endif
    return std::clamp(q, 1, 4094);
}

static inline uint16_t sse_q12_to_p16(int q12) noexcept {
#if FUS_SSE_OUT_MODE == 1
    return (uint16_t)std::clamp((q12 << 4) + 8, 1, 65535);
#elif FUS_SSE_OUT_MODE == 2
    return (uint16_t)std::clamp((int)(((uint32_t)q12 * 65535u + 2047u) / 4095u), 1, 65535);
#else
    return (uint16_t)std::clamp(q12 << 4, 1, 65535);
#endif
}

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


#if FUS_PPMD_ENABLE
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
#if FUS_PPMD_FULLTREE
        // Full-tree construction overwrites every internal node.  Only leaves
        // occupied during the preceding byte need zeroing.
        for (int i = 0; i < nactive; ++i) t[256 + active[i]] = 0.0;
        nactive = 0;
#else
        // Only nodes touched by the preceding byte need clearing.  Positive
        // cascade mass can never cancel back to an exact zero, so zero is a
        // sound first-touch marker and the full 4KiB sweep is avoided.
        for (int i = 0; i < ntouched; ++i) t[touched[i]] = 0.0;
        ntouched = 0;
#endif
    }

    inline void set_leaf(uint8_t sym, double v) noexcept {
        t[256u + sym] = v;
        active[nactive++] = sym;
    }

    // Rebuild all internal nodes once per byte.  Each level is a contiguous
    // vectorizable loop; across the seven levels this is the classic 255-add
    // binary byte tree rather than eight repeated 256-bin scans.
    inline void build() noexcept {
        for (int width = 128; width >= 1; width >>= 1) {
            for (int i = 0; i < width; ++i) {
                const unsigned node = (unsigned)(width + i);
                t[node] = t[node * 2] + t[node * 2 + 1];
            }
        }
    }

    inline void add(uint8_t sym, double v) noexcept {
        const uint16_t *path = PPMD_PATHS.p[sym];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const unsigned node = path[j];
            if (v != 0.0 && t[node] == 0.0) touched[ntouched++] = (uint16_t)node;
            t[node] += v;
        }
    }

    uint16_t touched[512] = {};
    int ntouched = 0;
    uint8_t active[256] = {};
    int nactive = 0;

    inline int bit_p12(int bit_idx, int c0) const noexcept {
        const int child_len = 1 << (7 - bit_idx);
        const double u = uniform * (double)child_len;
        const double z = t[(unsigned)c0 * 2u] + u;
        const double o = t[(unsigned)c0 * 2u + 1u] + u;
        const double tot = z + o;
        if (tot <= 1e-15) return 2048;
        const int r = (int)(o / tot * 4096.0 + 0.5);
        return std::clamp(r, 1, 4095);
    }
};

// Symbol-wise aggregation of the sparse cascade levels.  High-order suffixes
// very often predict the same continuation byte; coalescing those weights once
// cuts the number of leaf-to-root tree walks while staying exactly causal.
struct PpmdWeightAcc {
    alignas(64) double w[256] = {};
    uint8_t seen[256];
    uint8_t list[256];
    int n = 0;

    PpmdWeightAcc() {
        std::memset(seen, 0xff, sizeof(seen));
    }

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
#if FUS_PPMD_FULLTREE
        for (int i = 0; i < n; ++i) {
            const uint8_t sym = list[i];
            tree.set_leaf(sym, w[sym]);
            seen[sym] = 0xff;
        }
        tree.build();
#else
        for (int i = 0; i < n; ++i) {
            const uint8_t sym = list[i];
            tree.add(sym, w[sym]);
            seen[sym] = 0xff;
        }
#endif
        n = 0;
    }
};

class PpmdSparseTable {
public:
    // Flat 32-byte row: twelve inline continuations, no linked
    // overflow chain.  This bounds every probe/update scan and keeps the
    // deterministic arena compact at the cost of a larger fixed row.
    struct Row {
        uint32_t tag;
        uint16_t total;
        uint8_t distinct;
        uint8_t n;
        uint8_t eb[12];
        uint8_t ec[12];
    };
    static_assert(sizeof(Row) == 32);
    static constexpr uint8_t COUNT_MAX = 63;

    explicit PpmdSparseTable(uint32_t log2_slots)
        : rows_((size_t(1) << log2_slots) + 8u),
          rowptr_(align_rows(rows_.data())),
          bucket_mask_((size_t(1) << log2_slots) / (size_t)FUS_PPMD_WAYS - 1u) {}

    // Predictor seed cloning copies large sparse arenas through ZeroBuf.  The
    // row pointer must be rebound to the copy rather than inherited from the
    // source arena; probes into rows are byte-transient and reset separately.
    PpmdSparseTable(const PpmdSparseTable &o)
        : rows_(o.rows_), rowptr_(align_rows(rows_.data())), bucket_mask_(o.bucket_mask_) {}
    PpmdSparseTable &operator=(const PpmdSparseTable &o) {
        if (this == &o) return *this;
        rows_ = o.rows_;
        rowptr_ = align_rows(rows_.data());
        bucket_mask_ = o.bucket_mask_;
        return *this;
    }
    PpmdSparseTable(PpmdSparseTable &&o) noexcept
        : rows_(std::move(o.rows_)), rowptr_(align_rows(rows_.data())), bucket_mask_(o.bucket_mask_) {}
    PpmdSparseTable &operator=(PpmdSparseTable &&o) noexcept {
        if (this == &o) return *this;
        rows_ = std::move(o.rows_);
        rowptr_ = align_rows(rows_.data());
        bucket_mask_ = o.bucket_mask_;
        return *this;
    }

    static inline uint64_t mix_key(uint64_t x) noexcept {
#if FUS_PPMD_FASTHASH
        x ^= x >> 29;
        x *= 0x9e3779b97f4a7c15ULL;
        x ^= x >> 32;
        return x;
#else
        return hash64(x);
#endif
    }

    static inline Row *align_rows(Row *p) noexcept {
        return (Row *)(((uintptr_t)p + 63u) & ~(uintptr_t)63u);
    }

    struct Probe {
        Row *row = nullptr;
        uint32_t tag = 0;
        bool found = false;
        bool valid = false;
    };

    inline Probe probe(uint64_t key) noexcept {
        const uint64_t h = mix_key(key);
        const size_t base = (size_t(h) & bucket_mask_) * (size_t)FUS_PPMD_WAYS;
        const uint32_t tag = tag_of(h);
        Row *r = rowptr_ + base;
        Probe out;
        out.tag = tag;
        out.valid = true;
#pragma unroll
        for (int w = 0; w < FUS_PPMD_WAYS; ++w) {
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
        for (int w = 0; w < FUS_PPMD_WAYS; ++w) {
            if (r[w].tag == 0) {
                if (first_empty < 0) first_empty = w;
            } else {
                const uint32_t strength = (uint32_t)r[w].total + (uint32_t)r[w].distinct;
                if (strength < weakest) {
                    weakest = strength;
                    victim = w;
                }
            }
        }
        if (first_empty >= 0) victim = first_empty;
        out.row = r + victim;
        return out;
    }

    inline const Row *find(uint64_t key) noexcept {
        const Probe pr = probe(key);
        return pr.found ? pr.row : nullptr;
    }

    inline Row *materialize(const Probe &pr) noexcept {
        if (pr.found) return pr.row;
        Row *out = pr.row;
        *out = Row{};
        out->tag = pr.tag;
        return out;
    }

    inline Row *find_or_insert(uint64_t key) noexcept {
        return materialize(probe(key));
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
        for (int i = 0; i < row->n; ++i) {
            acc.add(row->eb[i], scale * (double)row->ec[i]);
        }
        mass *= 4.0 * dd / den;
    }

private:
    static inline uint32_t tag_of(uint64_t h) noexcept {
        const uint32_t tag = (uint32_t)(h >> 32);
        return tag ? tag : 1u;
    }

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

class PpmdFastLane {
public:
    PpmdFastLane()
        : t3_(FUS_PPMD_O3_SLOTS), t4_(FUS_PPMD_O4_SLOTS),
          t5_(FUS_PPMD_O5_SLOTS), t6_(FUS_PPMD_O6_SLOTS),
          t7_(FUS_PPMD_O7_SLOTS), t8_(FUS_PPMD_O8_SLOTS),
          t10_(FUS_PPMD_O10_SLOTS), t12_(FUS_PPMD_O12_SLOTS),
          d2_index_(65536),
          d2_ct_(size_t(FUS_PPMD_ROWS2) * 512u),
          d2_total_(FUS_PPMD_ROWS2),
          d2_distinct_(FUS_PPMD_ROWS2),
          d2_owner_(FUS_PPMD_ROWS2) {
    }

    inline void prepare(uint32_t pos) noexcept {
        tree_.clear();
        pr3_ = pr4_ = pr5_ = pr6_ = pr7_ = pr8_ = pr10_ = pr12_ = PpmdSparseTable::Probe{};
        coef2_ = coef1_ = coef0_ = 0.0;
        q2_ = q1_ = nullptr;
        double mass = 1.0;

        // Probe all independent sparse orders before applying the cascade.
        // This exposes their random table accesses to memory-level parallelism;
        // the cascade itself is then a short dependent scalar recurrence.
        if ((FUS_PPMD_ORDER_MASK & (1u << 12)) && pos >= 12) pr12_ = t12_.probe(h12_);
        if ((FUS_PPMD_ORDER_MASK & (1u << 10)) && pos >= 10) pr10_ = t10_.probe(h10_);
        if ((FUS_PPMD_ORDER_MASK & (1u << 8)) && pos >= 8) pr8_ = t8_.probe(key<8>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 7)) && pos >= 7) pr7_ = t7_.probe(key<7>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 6)) && pos >= 6) pr6_ = t6_.probe(key<6>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 5)) && pos >= 5) pr5_ = t5_.probe(key<5>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 4)) && pos >= 4) pr4_ = t4_.probe(key<4>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 3)) && pos >= 3) pr3_ = t3_.probe(key<3>());

        if (pr12_.valid) apply_probe(t12_, pr12_, mass);
        if (pr10_.valid) apply_probe(t10_, pr10_, mass);
        if (pr8_.valid) apply_probe(t8_, pr8_, mass);
        if (pr7_.valid) apply_probe(t7_, pr7_, mass);
        if (pr6_.valid) apply_probe(t6_, pr6_, mass);
        if (pr5_.valid) apply_probe(t5_, pr5_, mass);
        if (pr4_.valid) apply_probe(t4_, pr4_, mass);
        high_order_mass_ = 1.0 - mass;
        if (pr3_.valid) apply_probe(t3_, pr3_, mass);
        acc_.flush(tree_);

        // Dense levels are not expanded symbol-by-symbol.  Their exact binary
        // count trees are maintained incrementally, so a bit query adds the
        // count mass of the two aligned child intervals in O(1) per level.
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
        if ((FUS_PPMD_ORDER_MASK & (1u << 3)) && pos >= 3) add_sparse(t3_, pr3_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 4)) && pos >= 4) add_sparse(t4_, pr4_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 5)) && pos >= 5) add_sparse(t5_, pr5_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 6)) && pos >= 6) add_sparse(t6_, pr6_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 7)) && pos >= 7) add_sparse(t7_, pr7_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 8)) && pos >= 8) add_sparse(t8_, pr8_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 10)) && pos >= 10) add_sparse(t10_, pr10_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 12)) && pos >= 12) add_sparse(t12_, pr12_, byte);

        if (pos >= 2) update_dense2((uint32_t)(ctx8_ & 0xffffu), byte);
        if (pos >= 1) {
            const uint32_t c1 = (uint32_t)(ctx8_ & 0xffu);
            update_dense_row(ct1_.data() + (size_t(c1) << 9), total1_[c1], distinct1_[c1], byte);
        }
        update_dense_row(ct0_, total0_, distinct0_, byte);

        roll_only(pos, byte);
    }

    // Advance causal byte-window state without touching count tables.  Used
    // when the deterministic match-interior gate suppresses PPMD work.
    inline void roll_only(uint32_t pos, uint8_t byte) noexcept {
        ctx8_ = (ctx8_ << 8) | byte;
        const uint8_t out10 = (pos >= 10) ? hist_[(pos - 10) & 31] : 0;
        const uint8_t out12 = (pos >= 12) ? hist_[(pos - 12) & 31] : 0;
        h10_ = (h10_ - (uint64_t)out10 * powbase(10)) * ROLL_BASE + byte;
        h12_ = (h12_ - (uint64_t)out12 * powbase(12)) * ROLL_BASE + byte;
        hist_[pos & 31] = byte;
    }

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

    inline double high_order_mass() const noexcept { return high_order_mass_; }

    // Sparse-table probes and dense row pointers are valid only within the
    // byte that prepared them.  Seeded workers clone at a byte boundary and
    // then rebind to private concatenated storage, so clear those transients
    // explicitly rather than carrying pointers into the seed predictor.
    inline void reset_transients() noexcept {
        pr3_ = pr4_ = pr5_ = pr6_ = pr7_ = pr8_ = pr10_ = pr12_ = PpmdSparseTable::Probe{};
        q2_ = q1_ = nullptr;
        coef2_ = coef1_ = coef0_ = 0.0;
    }

private:
    static constexpr uint64_t ROLL_BASE = 1099511628211ULL;

    static constexpr uint64_t powbase(int order) noexcept {
        uint64_t p = 1;
        for (int i = 1; i < order; ++i) p *= ROLL_BASE;
        return p;
    }

    template <int K>
    inline uint64_t key() const noexcept {
        if constexpr (K == 8) return ctx8_;
        else return ctx8_ & ((uint64_t(1) << (8 * K)) - 1u);
    }

    inline void apply_probe(const PpmdSparseTable &tab, const PpmdSparseTable::Probe &pr,
                            double &mass) noexcept {
        tab.apply(pr.found ? pr.row : nullptr, mass, acc_);
    }

    inline void add_sparse(PpmdSparseTable &tab, PpmdSparseTable::Probe &pr, uint8_t byte) noexcept {
        if (!pr.valid) return;
        tab.increment(tab.materialize(pr), byte);
    }

    static inline double dense_coef(uint32_t total, uint32_t distinct, double &mass) noexcept {
        if (total == 0 || distinct == 0) return 0.0;
        const double dd = (double)distinct;
        const double den = (double)total + 4.0 * dd;
        const double coef = mass / den;
        mass *= 4.0 * dd / den;
        return coef;
    }

    // Increment one leaf and all ancestors in a 256-leaf binary count tree.
    // Internal node layout is identical to the bit-tree node indexing used by
    // the arithmetic bit queries, making every aligned interval query O(1).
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
        for (int node = 255; node >= 1; --node) {
            ct[node] = (uint16_t)(ct[node * 2] + ct[node * 2 + 1]);
        }
        total = sum;
        distinct = d;
    }

    static inline void update_dense_row(uint16_t *ct, uint16_t &total,
                                        uint16_t &distinct, uint8_t byte) noexcept {
        if (ct[256 + byte] == 255) ct_rescale(ct, total, distinct);
        if (ct[256 + byte] == 0) ++distinct;
        ct_increment(ct, byte);
        ++total;
    }

    inline void update_dense2(uint32_t ctx, uint8_t byte) noexcept {
        uint16_t ridp = d2_index_[ctx];
        uint32_t rid;
        if (ridp == 0) {
            if (d2_rows_used_ < (uint32_t)FUS_PPMD_ROWS2) {
                rid = d2_rows_used_++;
            } else {
                rid = d2_next_victim_;
                d2_next_victim_ = (d2_next_victim_ + 1u) % (uint32_t)FUS_PPMD_ROWS2;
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
        update_dense_row(d2_ct_.data() + (size_t(rid) << 9),
                         d2_total_[rid], d2_distinct_[rid], byte);
    }

    PpmdSparseTable t3_, t4_, t5_, t6_, t7_, t8_, t10_, t12_;

    // Bounded lazy order-2 rows, each a complete binary count tree.  The tree
    // costs more memory than a flat 256-byte row but turns every dense-level
    // bit contribution into two direct loads instead of hundreds of leaf adds.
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

    PpmdSparseTable::Probe pr3_, pr4_, pr5_, pr6_, pr7_, pr8_, pr10_, pr12_;
    PpmdWeightAcc acc_;
    PpmdBitTree tree_;
    const uint16_t *q2_ = nullptr;
    const uint16_t *q1_ = nullptr;
    double coef2_ = 0.0;
    double coef1_ = 0.0;
    double coef0_ = 0.0;
    uint64_t ctx8_ = 0;
    uint64_t h10_ = 0;
    uint64_t h12_ = 0;
    uint8_t hist_[32] = {};
    double high_order_mass_ = 0.0;
};
#endif // FUS_PPMD_ENABLE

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
          mix0_(((bits_ & 4) ? 512 : 256) * 8, lr_shift, FUS_RMS_MIXER_LR(0), FUS_RMS_MIXER_ENABLED(0)),
          mix1_(((bits_ & 8) ? 16 : 8) * 256, lr_shift, FUS_RMS_MIXER_LR(1), FUS_RMS_MIXER_ENABLED(1)),
          mix2_(64 * 16, lr_shift, FUS_RMS_MIXER_LR(2), FUS_RMS_MIXER_ENABLED(2)),
          mix3_(16 * 16 * 8, lr_shift, FUS_RMS_MIXER_LR(3), FUS_RMS_MIXER_ENABLED(3)),
          mix4_(16 * 16 * 8, lr_shift, FUS_RMS_MIXER_LR(4), FUS_RMS_MIXER_ENABLED(4)),
          mix5_(8 * 16 * 8, lr_shift, FUS_RMS_MIXER_LR(5), FUS_RMS_MIXER_ENABLED(5)),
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
        word2_.reset_transient();
        sp13_.reset_transient();
        sp24_.reset_transient();
        rec0_.reset_transient();
        synskel_.reset_transient();
        synskel2_.reset_transient();
        balance_.reset_transient();
        balance2_.reset_transient();
        top_.reset_transient();
        topx_.reset_transient();
#if FUS_PPMD_ENABLE
        ppmd_.reset_transients();
#endif
        if (!warm_match_index) match_.reset_index();
    }

    inline void start_byte(uint32_t pos) noexcept {
        pos_ = pos;
        active_models_ = BASE_MODELS;
        if (FUS_USE_U16RES) {
            u16_.prepare(pos);
            if (u16_.awake()) active_models_ = U16_DOMAIN_END;
        }
        if (FUS_USE_ZIPSTRUCT) {
            zip_.prepare(pos);
            if (zip_.awake()) active_models_ = NUM_MODELS;
        }
#if FUS_PPMD_ENABLE
#if FUS_PPMD_MATCH_GATE
        ppmd_skip_ = (match_.length() >= FUS_PPMD_MATCH_GATE);
#else
        ppmd_skip_ = false;
#endif
        if (FUS_PPMD_U16_SLEEP && u16_.awake()) ppmd_skip_ = true;
        if (FUS_PPMD_ZIP_SLEEP && zip_.awake()) ppmd_skip_ = true;
        if (!ppmd_skip_) ppmd_.prepare(pos);
#endif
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

#if FUS_USE_SSE_CASCADE
        uint8_t sse_b1 = c1_;
        uint8_t sse_b2 = c2_;
        uint8_t sse_b3 = c3_;
#if FUS_SSE_CTX_MODE == 1 || FUS_SSE_CTX_MODE == 3
        sse_b1 = c1_ctx_;
#elif FUS_SSE_CTX_MODE >= 4
        sse_b1 = oc1_;
        sse_b2 = oc2_;
        sse_b3 = oc3_;
#endif
        sse_prev1_hi_ = (uint32_t)sse_b1 << 8;
        sse_hash2_ = paq_hash2(sse_b1, sse_b2);
        sse_hash3_ = paq_hash3(sse_b1, sse_b2, sse_b3);
#if FUS_SSE_WORD_KEY_MODE == 1
        uint32_t word_key = (uint32_t)hash64(w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^
                                             ((uint64_t)sep_ << 56) ^ (uint64_t)(wlen_ & 63));
#elif FUS_SSE_WORD_KEY_MODE == 2
        uint32_t word_key = (uint32_t)w0_ ^ ((uint32_t)(wlen_ & 63) << 24) ^
                            ((uint32_t)sep_ << 16);
#else
        uint32_t word_key = hash32((uint32_t)w0_ ^ ((uint32_t)(wlen_ & 63) << 24) ^
                                   ((uint32_t)sep_ << 16));
#endif
        sse_key4_ = word_key ^ ((uint32_t)sse_b1 << 8);
        sse_bankbit_ = 0;
#if FUS_SSE_CTX_MODE == 2 || FUS_SSE_CTX_MODE == 3 || FUS_SSE_CTX_MODE >= 5
        sse_bankbit_ = is_b2_ ? (1u << 14) : 0u;
#endif
#endif

        c0_ = 1;
    }

    template <int ACTIVE_MODELS>
    inline uint16_t predict_bit_impl(int bit_idx) noexcept {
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

        [[maybe_unused]] uint32_t icm_h = hash32((uint32_t)c0_ | ((uint32_t)c1_ << 8) | ((uint32_t)c2_ << 16));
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

#if FUS_PPMD_ENABLE
        static_assert(FUS_PPMD_REPLACE >= 16 && FUS_PPMD_REPLACE < 32);
        const int ppmd_p = ppmd_skip_ ? 2048 : ppmd_.bit_p12(bit_idx, c0_);
        in_[FUS_PPMD_REPLACE] = G_TAB.stretch12[ppmd_p];
#endif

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

        // Text-structure lanes are valuable on plaintext but are pure noise once
        // the validated binary residual domain is active.  Gate them for exactly
        // those bytes; the decision is byte-invariant and identical in decode.
        if (u16_.awake()) {
            for (int i = 32; i < 40; ++i) in_[i] = 0;
        }

        if constexpr (ACTIVE_MODELS >= U16_DOMAIN_END) {
            if (u16_.awake()) {
                uint8_t partial = (uint8_t)(c0_ - (1 << bit_idx));
                auto up = u16_.input_pairs(bit_idx, partial, G_TAB.stretch12);
                in_[40] = up[0].first;
                in_[41] = up[1].first;
                in_[42] = up[2].first;
                in_[43] = up[3].first;
                auto rp = u16_.raster_input_pairs(bit_idx, partial, G_TAB.stretch12);
                in_[44] = rp[0].first;
                in_[45] = rp[1].first;
                in_[46] = rp[2].first;
                in_[47] = rp[3].first;
            } else {
                for (int i = BASE_MODELS; i < U16_DOMAIN_END; ++i) in_[i] = 0;
            }
        }
        if constexpr (ACTIVE_MODELS == NUM_MODELS) {
            uint8_t partial = (uint8_t)(c0_ - (1 << bit_idx));
            uint8_t bitctx = (uint8_t)c0_;
            auto zscale = [](int16_t v) noexcept {
                if constexpr (FUS_ZIP_INPUT_SCALE == 256) return v;
                else return (int16_t)std::clamp((int)v * FUS_ZIP_INPUT_SCALE / 256, -32768, 32767);
            };
            uint16_t q = 0;
            bool live = zip_.sig_input(bitctx, q);
            in_[48] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.meta_input(bitctx, q);
            in_[49] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.size_input(bitctx, q);
            in_[50] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.len_input(bitctx, q);
            in_[51] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.name_input(bitctx, q);
            in_[52] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.vert_input(bit_idx, partial, bitctx, q);
            in_[53] = live ? zscale(G_TAB.stretch12[q]) : 0;
            in_[54] = zscale(zip_.vert_direct_input(bit_idx, partial, G_TAB.stretch12));
            live = zip_.extra_payload_input(bitctx, q);
            in_[55] = live ? zscale(G_TAB.stretch12[q]) : 0;
        }

        int ml = match_.length();
        int mb = dict_
            ? ((ml == 0) ? 0 : (ml < 4 ? 1 : (ml < 7 ? 2 : (ml < 12 ? 3 : (ml < 20 ? 4 : (ml < 40 ? 5 : (ml < 80 ? 6 : 7)))))))
            : ((ml == 0) ? 0 : (ml < 6 ? 1 : (ml < 10 ? 2 : (ml < 16 ? 3 : (ml < 32 ? 4 : (ml < 64 ? 5 : (ml < 128 ? 6 : 7)))))));

#if FUS_USE_SSE_CASCADE
        sse_.prefetch_rows(c0_, sse_prev1_hi_, sse_hash2_, sse_hash3_,
                           sse_key4_, sse_bankbit_, mb);
#endif
        int d0 = mix0_.predict<ACTIVE_MODELS>((c1_bank << 3) | bit_idx, in_);
        int m1_hi = (bits_ & 8) ? ((is_b2_ << 3) | mb) : mb;
        int d1 = mix1_.predict<ACTIVE_MODELS>((m1_hi << 8) | c0_, in_);
        int col_b = dict_ ? ((tcol_ < 64) ? tcol_ : 63) : ((col_ < 64) ? col_ : 63);
        int d2 = mix2_.predict<ACTIVE_MODELS>((col_b << 4) | c1_class_, in_);
        int d3 = 0, d4 = 0, d5 = 0;
#if FUS_USE_EXTRA_MIXERS
        d3 = mix3_.predict<ACTIVE_MODELS>((c1_class_ << 7) | (c2_class_ << 3) | bit_idx, in_);
        // Token/match regime signature: unlike CMTurbo's raw-byte hit mask, this
        // uses the transform-specific byte role state that actually exists here.
        int h4 = ((ml > 0) ? 8 : 0) | (is_b2_ ? 4 : 0) | (after_tok2_ ? 2 : 0) |
                 ((tok_state_ != 0) ? 1 : 0);
        d4 = mix4_.predict<ACTIVE_MODELS>((h4 << 7) | (c1_class_ << 3) | bit_idx, in_);
        int wbin = (wlen_ == 0) ? 0 : (wlen_ < 3 ? 1 : (wlen_ < 5 ? 2 :
                   (wlen_ < 8 ? 3 : (wlen_ < 12 ? 4 : (wlen_ < 16 ? 5 :
                   (wlen_ < 24 ? 6 : 7))))));
        d5 = mix5_.predict<ACTIVE_MODELS>((wbin << 7) | (c1_class_ << 3) | bit_idx, in_);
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
        int d_mix = (d0 * FUS_FIXED_W0 + d1 * FUS_FIXED_W1 + d2 * FUS_FIXED_W2 +
                     d3 * FUS_FIXED_W3 + d4 * FUS_FIXED_W4 + d5 * FUS_FIXED_W5) >> 3;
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
        uint32_t p_legacy = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 3u +
                             (uint32_t)p_a1 * 6u + (uint32_t)p_a2 * 5u) >> 4;
        uint32_t p_final = p_legacy;
#if FUS_USE_SSE_CASCADE
#if FUS_SSE_MODE == 2 || FUS_SSE_MODE == 3 || FUS_SSE_MODE == 5 || FUS_SSE_MODE == 6
        uint32_t sse_src16 = p_mix;
#else
        uint32_t sse_src16 = p_legacy;
#endif
        int sse_q12 = sse_.predict(sse_pin_from_p16(sse_src16), c0_, sse_prev1_hi_,
                                   sse_hash2_, sse_hash3_, sse_key4_, sse_bankbit_, mb);
        uint32_t p_sse16 = sse_q12_to_p16(sse_q12);
#if FUS_SSE_MODE == 5 || FUS_SSE_MODE == 6
        static_assert(FUS_SSE_BLEND_W >= 1 && FUS_SSE_BLEND_W <= 15);
        static_assert(FUS_SSE_BLEND_W_RAW >= 1 && FUS_SSE_BLEND_W_RAW <= 15);
        static_assert(FUS_SSE_BLEND_W_DOMAIN >= 1 && FUS_SSE_BLEND_W_DOMAIN <= 15);
        static_assert(FUS_SSE_BLEND_W_ZIP >= 0 && FUS_SSE_BLEND_W_ZIP <= 15);
        uint32_t blend_w = (uint32_t)(u16_.awake() ? FUS_SSE_BLEND_W_DOMAIN
                                                   : (zip_.awake() ? FUS_SSE_BLEND_W_ZIP
                                                                   : (dict_ ? FUS_SSE_BLEND_W : FUS_SSE_BLEND_W_RAW)));
        if (FUS_SSE_MODE == 5 || dict_) {
            int d_legacy = G_TAB.stretch_p16((uint16_t)p_legacy);
            int d_sse = G_TAB.stretch_p16((uint16_t)p_sse16);
            int d_blend = (d_legacy * (16 - (int)blend_w) + d_sse * (int)blend_w + 8) >> 4;
            p_final = G_TAB.squash(d_blend);
        } else {
            p_final = (p_legacy * (16u - blend_w) + p_sse16 * blend_w + 8u) >> 4;
        }
#else
        p_final = p_sse16;
#endif
#endif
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

    template <int ACTIVE_MODELS>
    inline void update_bit_impl(int bit, int bit_idx) noexcept {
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
        if constexpr (ACTIVE_MODELS == NUM_MODELS) {
            if (FUS_USE_ZIPSTRUCT) zip_.update_bit((uint8_t)bit);
        }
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
#if FUS_USE_SSE_CASCADE
        sse_.update(bit);
#endif

        mix0_.update<ACTIVE_MODELS>(bit, in_);
        mix1_.update<ACTIVE_MODELS>(bit, in_);
        mix2_.update<ACTIVE_MODELS>(bit, in_);
#if FUS_USE_EXTRA_MIXERS
        mix3_.update<ACTIVE_MODELS>(bit, in_);
        mix4_.update<ACTIVE_MODELS>(bit, in_);
        mix5_.update<ACTIVE_MODELS>(bit, in_);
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

    inline uint16_t predict_bit(int bit_idx) noexcept {
        if (active_models_ == BASE_MODELS) return predict_bit_impl<BASE_MODELS>(bit_idx);
        if (active_models_ == U16_DOMAIN_END) return predict_bit_impl<U16_DOMAIN_END>(bit_idx);
        return predict_bit_impl<NUM_MODELS>(bit_idx);
    }

    inline void update_bit(int bit, int bit_idx) noexcept {
        if (active_models_ == BASE_MODELS) {
            update_bit_impl<BASE_MODELS>(bit, bit_idx);
        } else if (active_models_ == U16_DOMAIN_END) {
            update_bit_impl<U16_DOMAIN_END>(bit, bit_idx);
        } else {
            update_bit_impl<NUM_MODELS>(bit, bit_idx);
        }
    }

    inline void finish_byte(uint8_t b) noexcept {
#if FUS_USE_TOP3
        top_.finish_byte(b);
#else
        (void)b;
#endif
#if FUS_PPMD_ENABLE
        if (ppmd_skip_) ppmd_.roll_only(pos_, b);
        else ppmd_.update(pos_, b);
#endif
#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.finish_byte(b);
#endif
        if (FUS_USE_U16RES) u16_.update_byte(b, pos_);
        if (FUS_USE_ZIPSTRUCT) zip_.update_byte(b, pos_);
    }

    inline int active_models() const noexcept { return active_models_; }
    inline int domain_awake() const noexcept { return u16_.awake() ? 1 : 0; }
    inline int domain_raster_width() const noexcept { return u16_.raster_width(); }
    inline uint64_t domain_trained() const noexcept { return u16_.trained(); }

private:
    inline void feed_orig_byte(uint8_t ch) noexcept {
        oc3_ = oc2_;
        oc2_ = oc1_;
        oc1_ = ch;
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
    uint8_t oc1_ = 0, oc2_ = 0, oc3_ = 0;
    uint32_t t1_ = 0, t2_ = 0, t3_ = 0;
    uint32_t s1_ = 0, s2_ = 0, s3_ = 0;
    uint8_t r1_ = 0, r2_ = 0, r3_ = 0;
    uint8_t l1_ = 0, l2_ = 0, l3_ = 0;
    std::array<uint32_t, 256> prev_tline_;
    std::array<uint32_t, 256> cur_tline_;
    int tcol_ = 0;

    uint64_t bh_[12];
    bool ppmd_skip_ = false;
    uint64_t th_[16] = {};
    int active_models_ = BASE_MODELS;
    U16ResExperts u16_;
    ZipStructExperts zip_{(FUS_USE_ZIPSTRUCT != 0) ? ZIPSTRUCT_ALL : (uint8_t)0};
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
#if FUS_PPMD_ENABLE
    PpmdFastLane ppmd_;
#endif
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
#if FUS_USE_SSE_CASCADE
    uint32_t sse_prev1_hi_ = 0;
    uint32_t sse_hash2_ = 0;
    uint32_t sse_hash3_ = 0;
    uint32_t sse_key4_ = 0;
    uint32_t sse_bankbit_ = 0;
    BitSseCascade sse_;
#endif
};

// ---------------------------------------------------------------------------
// Block-level encode / decode
// ---------------------------------------------------------------------------

enum class SeedMode : uint8_t { Stats = 1, Full = 2 };

static constexpr uint8_t METHOD_CM = 0;
static constexpr uint8_t METHOD_STORE = 1;
static constexpr uint8_t METHOD_RLE = 2;
static constexpr uint8_t METHOD_QRECORD = 3;

struct CompressedBlock {
    uint8_t method = METHOD_CM;
    std::vector<uint8_t> payload;
};

static inline unsigned uleb128_size_u32(uint32_t v) noexcept {
    unsigned n = 1;
    while (v >= 128) {
        v >>= 7;
        ++n;
    }
    return n;
}

static inline void write_uleb128_u32(std::vector<uint8_t> &out, uint32_t v) {
    while (v >= 128) {
        out.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

static inline uint32_t count_same_forward(const uint8_t *in, uint32_t len,
                                          uint32_t pos, uint8_t b) noexcept {
    size_t j = pos;
    const size_t n = len;
#if PIPR_NEON
    const uint8x16_t vb = vdupq_n_u8(b);
    while (j + 16 <= n) {
        const uint8x16_t eq = vceqq_u8(vld1q_u8(in + j), vb);
        if (vminvq_u8(eq) != 0xff) break;
        j += 16;
    }
#endif
    while (j < n && in[j] == b) ++j;
    return (uint32_t)j;
}

template <typename RunFn>
static inline void scan_byte_runs(const uint8_t *in, uint32_t len, RunFn &&fn) {
    size_t i = 0;
    const size_t n = len;
    while (i + 4 <= n) {
        bool found = false;
#if PIPR_NEON
        while (i + 19 <= n) {
            const uint8x16_t a0 = vld1q_u8(in + i);
            const uint8x16_t a1 = vld1q_u8(in + i + 1);
            const uint8x16_t a2 = vld1q_u8(in + i + 2);
            const uint8x16_t a3 = vld1q_u8(in + i + 3);
            const uint8x16_t e01 = vceqq_u8(a0, a1);
            const uint8x16_t e12 = vceqq_u8(a1, a2);
            const uint8x16_t e23 = vceqq_u8(a2, a3);
            const uint8x16_t eq = vandq_u8(vandq_u8(e01, e12), e23);
            if (vmaxvq_u8(eq) == 0) {
                i += 16;
                continue;
            }
            uint8_t lanes[16];
            vst1q_u8(lanes, eq);
            unsigned lane = 0;
            while (lane < 16 && lanes[lane] == 0) ++lane;
            if (lane == 16) {
                i += 16;
                continue;
            }
            i += lane;
            found = true;
            break;
        }
#endif
        if (!found) {
            while (i + 4 <= n) {
                if (in[i] == in[i + 1] && in[i] == in[i + 2] && in[i] == in[i + 3]) {
                    found = true;
                    break;
                }
                ++i;
            }
        }
        if (!found) break;

        const uint8_t b = in[i];
        const uint32_t end = count_same_forward(in, len, (uint32_t)i + 4, b);
        const uint32_t start = (uint32_t)i;
        fn(start, end - start);
        i = end;
    }
}

static size_t rle_encoded_size(const uint8_t *in, uint32_t len) noexcept {
    size_t total = 0;
    uint32_t literal_begin = 0;
    scan_byte_runs(in, len, [&](uint32_t start, uint32_t run) {
        const size_t literals = (size_t)(start - literal_begin);
        total += literals + (literals + 127) / 128;
        total += (run <= 130) ? 2 : (2 + uleb128_size_u32(run));
        literal_begin = start + run;
    });
    const size_t literals = (size_t)(len - literal_begin);
    total += literals + (literals + 127) / 128;
    return total;
}

static inline void rle_emit_literals(std::vector<uint8_t> &out, const uint8_t *in,
                                     uint32_t begin, uint32_t end) {
    while (begin < end) {
        const uint32_t n = std::min<uint32_t>(end - begin, 128);
        out.push_back((uint8_t)(n - 1));
        out.insert(out.end(), in + begin, in + begin + n);
        begin += n;
    }
}

static std::vector<uint8_t> rle_encode(const uint8_t *in, uint32_t len) {
    std::vector<uint8_t> out;
    out.reserve(rle_encoded_size(in, len));
    uint32_t literal_begin = 0;
    scan_byte_runs(in, len, [&](uint32_t start, uint32_t run) {
        rle_emit_literals(out, in, literal_begin, start);
        const uint8_t b = in[start];
        if (run <= 130) {
            out.push_back((uint8_t)(124 + run)); // 128..254 => run length 4..130
            out.push_back(b);
        } else {
            out.push_back(255);
            write_uleb128_u32(out, run);
            out.push_back(b);
        }
        literal_begin = start + run;
    });
    rle_emit_literals(out, in, literal_begin, len);
    return out;
}

static bool rle_decode(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    size_t ip = 0;
    size_t op = 0;
    while (op < raw_len) {
        if (ip >= in_len) return false;
        const uint8_t ctl = in[ip++];
        if (ctl < 128) {
            const size_t n = (size_t)ctl + 1;
            if (n > raw_len - op || n > in_len - ip) return false;
            std::memcpy(out + op, in + ip, n);
            ip += n;
            op += n;
        } else if (ctl < 255) {
            const size_t n = (size_t)ctl - 124;
            if (ip >= in_len || n > raw_len - op) return false;
            std::memset(out + op, in[ip++], n);
            op += n;
        } else {
            uint32_t n = 0;
            unsigned shift = 0;
            for (unsigned byte_index = 0;; ++byte_index) {
                if (ip >= in_len || byte_index == 5) return false;
                const uint8_t x = in[ip++];
                if (byte_index == 4 && x > 0x0f) return false;
                n |= (uint32_t)(x & 0x7f) << shift;
                if ((x & 0x80) == 0) break;
                shift += 7;
            }
            if (ip >= in_len || n == 0 || n > raw_len - op) return false;
            std::memset(out + op, in[ip++], n);
            op += n;
        }
    }
    return op == raw_len && ip == in_len;
}

// Strict white-noise test.  It deliberately does not try to recognize merely
// hard-to-compress data: nearly uniform byte frequencies (chi-square close to
// the uniform expectation), very high order-0 entropy, and high conditional
// order-1 entropy must all hold.  This protects compressible uniform-looking
// binary structure and compressed-container payloads whose byte histogram is
// not actually white.
static bool looks_white_incompressible(const uint8_t *in, uint32_t len) noexcept {
    if (len < 4096) return false;
    std::array<uint32_t, 256> freq{};
    for (uint32_t i = 0; i < len; ++i) ++freq[in[i]];
    int distinct = 0;
    double h0 = 0.0;
    const double inv_n = 1.0 / (double)len;
    for (uint32_t c : freq) {
        if (!c) continue;
        ++distinct;
        double p = (double)c * inv_n;
        h0 -= p * std::log2(p);
    }
    if (distinct < 240 || h0 <= 7.95) return false;

    const double expected = (double)len / 256.0;
    double chi = 0.0;
    for (uint32_t c : freq) {
        double d = (double)c - expected;
        chi += d * d / expected;
    }
    if (chi >= 500.0) return false;

    std::vector<uint32_t> pair_counts(256 * 256, 0);
    for (uint32_t i = 1; i < len; ++i) {
        ++pair_counts[((unsigned)in[i - 1] << 8) | in[i]];
    }
    double h1 = 0.0;
    for (int a = 0; a < 256; ++a) {
        uint32_t total = freq[a] - (in[len - 1] == a ? 1u : 0u); // occurrences with a successor
        if (!total) continue;
        double hc = 0.0;
        for (int b = 0; b < 256; ++b) {
            uint32_t c = pair_counts[(a << 8) | b];
            if (!c) continue;
            double p = (double)c / (double)total;
            hc -= p * std::log2(p);
        }
        h1 += ((double)total / (double)(len - 1)) * hc;
    }
    return h1 > 7.00;
}

template <int ACTIVE_MODELS>
static inline void encode_byte_bits(Predictor &pred, RangeEncoder &enc, uint8_t b) {
    for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
        int bit = (b >> (7 - bit_idx)) & 1;
        uint16_t p = pred.predict_bit_impl<ACTIVE_MODELS>(bit_idx);
        enc.encode(bit, p);
        pred.update_bit_impl<ACTIVE_MODELS>(bit, bit_idx);
    }
}

static inline void encode_byte_dispatch(Predictor &pred, RangeEncoder &enc, uint8_t b) {
    if (pred.active_models() == BASE_MODELS) {
        encode_byte_bits<BASE_MODELS>(pred, enc, b);
    } else if (pred.active_models() == U16_DOMAIN_END) {
        encode_byte_bits<U16_DOMAIN_END>(pred, enc, b);
    } else {
        encode_byte_bits<NUM_MODELS>(pred, enc, b);
    }
}

template <int ACTIVE_MODELS>
static inline uint8_t decode_byte_bits(Predictor &pred, RangeDecoder &dec) {
    uint8_t b = 0;
    for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
        uint16_t p = pred.predict_bit_impl<ACTIVE_MODELS>(bit_idx);
        int bit = dec.decode(p);
        pred.update_bit_impl<ACTIVE_MODELS>(bit, bit_idx);
        b = (uint8_t)((b << 1) | bit);
    }
    return b;
}

static inline uint8_t decode_byte_dispatch(Predictor &pred, RangeDecoder &dec) {
    if (pred.active_models() == BASE_MODELS) return decode_byte_bits<BASE_MODELS>(pred, dec);
    if (pred.active_models() == U16_DOMAIN_END) return decode_byte_bits<U16_DOMAIN_END>(pred, dec);
    return decode_byte_bits<NUM_MODELS>(pred, dec);
}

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
        encode_byte_dispatch(pred, enc, b);
        pred.finish_byte(b);
    }
    enc.finish();
    return out;
}

static std::vector<uint8_t> compress_qrecord_candidate(const uint8_t *in, uint32_t len, int level,
                                                        const DynDict *dict, uint16_t cm_bits,
                                                        int lr_shift, int apm_rate) {
    const qrecord::Detected det = qrecord::detect(in, len);
    if (!det.stride) return {};
    std::vector<uint8_t> xfm;
    if (!qrecord::build_transform(in, len, det, xfm) || xfm.empty() || xfm.size() > UINT32_MAX) return {};
    std::vector<uint8_t> cm = compress_block(xfm.data(), (uint32_t)xfm.size(), level, dict, cm_bits, lr_shift, apm_rate);
    std::vector<uint8_t> out;
    out.reserve(cm.size() + 16 + det.fields.size() * 24);
    qrecord::serialize_header(out, det, (uint32_t)xfm.size());
    out.insert(out.end(), cm.begin(), cm.end());
    return out;
}

static CompressedBlock compress_block_auto(const uint8_t *in, uint32_t len, int level,
                                           const DynDict *dict = nullptr, uint16_t cm_bits = 0,
                                           int lr_shift = 7, int apm_rate = 7) {
#if FUS_USE_RLESTORE
    const size_t rle_size = rle_encoded_size(in, len);

    // Dominant-run fast path.  The factor is deliberately strict: it recognizes
    // blocks whose exact run coding is tiny, while mixed literal/run data still
    // receives the full CM candidate and exact three-way comparison below.
    if (len >= 128 && rle_size * 16 + 32 < (size_t)len) {
        return CompressedBlock{METHOD_RLE, rle_encode(in, len)};
    }

    // White-noise fast path: exact storage cannot lose compression because the
    // strict entropy/uniformity test only latches when no exploitable byte or
    // first-order structure is measurable at all.
    if (looks_white_incompressible(in, len)) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(in, in + len)};
    }

    std::vector<uint8_t> cm = compress_block(in, len, level, dict, cm_bits, lr_shift, apm_rate);
    size_t best_size = cm.size();
    uint8_t best_method = METHOD_CM;
    if ((size_t)len < best_size) {
        best_size = len;
        best_method = METHOD_STORE;
    }
    if (rle_size < best_size) {
        std::vector<uint8_t> rle = rle_encode(in, len);
        if (rle.size() < best_size) {
            return CompressedBlock{METHOD_RLE, std::move(rle)};
        }
    }
    std::vector<uint8_t> qr = compress_qrecord_candidate(in, len, level, dict, cm_bits, lr_shift, apm_rate);
    if (!qr.empty() && qr.size() < best_size) {
        return CompressedBlock{METHOD_QRECORD, std::move(qr)};
    }
    if (best_method == METHOD_STORE) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(in, in + len)};
    }
    return CompressedBlock{METHOD_CM, std::move(cm)};
#else
    return CompressedBlock{METHOD_CM, compress_block(in, len, level, dict, cm_bits, lr_shift, apm_rate)};
#endif
}

static void decompress_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level,
                             const DynDict *dict = nullptr, uint16_t cm_bits = 0,
                             int lr_shift = 7, int apm_rate = 7) {
    Predictor pred(out, level, dict, cm_bits, lr_shift, apm_rate);
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        pred.start_byte(pos);
        uint8_t b = decode_byte_dispatch(pred, dec);
        out[pos] = b;
        pred.finish_byte(b);
    }
}

static bool decompress_qrecord_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len,
                                     int level, const DynDict *dict, uint16_t cm_bits,
                                     int lr_shift, int apm_rate) {
    qrecord::PayloadInfo info;
    if (!qrecord::parse_header(in, in_len, info) || info.header_len >= in_len) return false;
    if (info.base >= raw_len || info.stride < qrecord::MIN_STRIDE || info.stride > qrecord::MAX_STRIDE) return false;
    const uint64_t max_xfm = (uint64_t)raw_len * 6 + 4096;
    if (info.xfm_len == 0 || (uint64_t)info.xfm_len > max_xfm) return false;
    std::vector<uint8_t> xfm(info.xfm_len);
    decompress_block(in + info.header_len, in_len - info.header_len, xfm.data(), info.xfm_len,
                     level, dict, cm_bits, lr_shift, apm_rate);
    return qrecord::inverse_transform(xfm.data(), xfm.size(), raw_len, info.stride, info.base,
                                      info.fields, out);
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
        pred.start_byte(pos);
        encode_byte_dispatch(pred, enc, in[pos]);
        pred.finish_byte(in[pos]);
    }
    enc.finish();
    return out;
}

static std::vector<uint8_t> compress_block_seeded(const uint8_t *seed, uint32_t seed_len,
                                                  const uint8_t *blk, uint32_t blk_len,
                                                  const Predictor &seed_pred, SeedMode mode) {
    size_t total_len = (size_t)seed_len + blk_len;
    std::unique_ptr<uint8_t[]> work_owner(new uint8_t[total_len]);
    uint8_t *work = work_owner.get();
    std::memcpy(work, seed, seed_len);
    std::memcpy(work + seed_len, blk, blk_len);

    Predictor pred(seed_pred);
    pred.rebind_seeded_buffer(work, mode == SeedMode::Full);

    std::vector<uint8_t> out;
    out.reserve(blk_len / 4 + 64);
    RangeEncoder enc(out);
    for (uint32_t i = 0; i < blk_len; ++i) {
        uint32_t pos = seed_len + i;
        pred.start_byte(pos);
        encode_byte_dispatch(pred, enc, blk[i]);
        pred.finish_byte(blk[i]);
    }
    enc.finish();
    return out;
}

static CompressedBlock compress_block_seeded_auto(const uint8_t *seed, uint32_t seed_len,
                                                  const uint8_t *blk, uint32_t blk_len,
                                                  const Predictor &seed_pred, SeedMode mode) {
#if FUS_USE_RLESTORE
    const size_t rle_size = rle_encoded_size(blk, blk_len);
    if (blk_len >= 128 && rle_size * 16 + 32 < (size_t)blk_len) {
        return CompressedBlock{METHOD_RLE, rle_encode(blk, blk_len)};
    }
    if (looks_white_incompressible(blk, blk_len)) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(blk, blk + blk_len)};
    }

    std::vector<uint8_t> cm = compress_block_seeded(seed, seed_len, blk, blk_len, seed_pred, mode);
    size_t best_size = cm.size();
    uint8_t best_method = METHOD_CM;
    if ((size_t)blk_len < best_size) {
        best_size = blk_len;
        best_method = METHOD_STORE;
    }
    if (rle_size < best_size) {
        std::vector<uint8_t> rle = rle_encode(blk, blk_len);
        if (rle.size() < best_size) {
            return CompressedBlock{METHOD_RLE, std::move(rle)};
        }
    }
    std::vector<uint8_t> qr = compress_qrecord_candidate(blk, blk_len, 0, nullptr, 0, 7, 7);
    if (!qr.empty() && qr.size() < best_size) {
        return CompressedBlock{METHOD_QRECORD, std::move(qr)};
    }
    if (best_method == METHOD_STORE) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(blk, blk + blk_len)};
    }
    return CompressedBlock{METHOD_CM, std::move(cm)};
#else
    return CompressedBlock{METHOD_CM, compress_block_seeded(seed, seed_len, blk, blk_len, seed_pred, mode)};
#endif
}

static void decompress_block_capture(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len,
                                     int level, const DynDict *dict, uint16_t cm_bits,
                                     int lr_shift, int apm_rate,
                                     std::unique_ptr<Predictor> &trained) {
    trained = std::make_unique<Predictor>(out, level, dict, cm_bits, lr_shift, apm_rate);
    Predictor &pred = *trained;
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        pred.start_byte(pos);
        uint8_t b = decode_byte_dispatch(pred, dec);
        out[pos] = b;
        pred.finish_byte(b);
    }
}

static void decompress_block_seeded(const uint8_t *seed, uint32_t seed_len,
                                    const uint8_t *in, size_t in_len,
                                    uint8_t *out, uint32_t blk_len,
                                    const Predictor &seed_pred, SeedMode mode) {
    size_t total_len = (size_t)seed_len + blk_len;
    std::unique_ptr<uint8_t[]> work_owner(new uint8_t[total_len]);
    uint8_t *work = work_owner.get();
    std::memcpy(work, seed, seed_len);

    Predictor pred(seed_pred);
    pred.rebind_seeded_buffer(work, mode == SeedMode::Full);

    RangeDecoder dec(in, in_len);
    for (uint32_t i = 0; i < blk_len; ++i) {
        uint32_t pos = seed_len + i;
        pred.start_byte(pos);
        uint8_t b = decode_byte_dispatch(pred, dec);
        work[pos] = b;
        out[i] = b;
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


// ---------------------------------------------------------------------------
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
        pred_.start_byte((uint32_t)pos_);
        encode_byte_dispatch(pred_, enc_, v);
        work_[pos_] = v;
        pred_.finish_byte(v);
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
        pred_.start_byte((uint32_t)pos_);
        uint8_t b = decode_byte_dispatch(pred_, dec_);
        work_[pos_] = b;
        pred_.finish_byte(b);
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

static void nctr_encode_logical_events(NctrEncoderIo &io, const std::vector<nctr::ZipMember> &members, bool direct_extra_bits) {
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'X', '0', '0', '2'};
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
                nctr_emit_uv(io, h.ops.size(), NctrByteClass::Metadata);
                for (const nctr::DynamicOp &op : h.ops) {
                    nctr_emit_byte(io, op.sym, NctrByteClass::Metadata);
                    nctr_emit_byte(io, op.extra, NctrByteClass::Metadata);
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
                    nctr_emit_byte(io, li, NctrByteClass::LengthControl);
                    if (direct_extra_bits) {
                        io.transfer_bits(t.len_extra, nctr::LEN_EXTRA[li]);
                    } else {
                        nctr_emit_uv(io, t.len_extra, NctrByteClass::ExtraBits);
                    }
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
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'X', '0', '0', '2'};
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
                    uint64_t nops = nctr_read_uv(io, NctrByteClass::Metadata);
                    if (nops > 4 * 1024 * 1024) throw nctr::Error(nctr::ErrorKind::Resource, "too many serialized dynamic ops");
                    for (uint64_t oi = 0; oi < nops; ++oi) {
                        nctr::DynamicOp op;
                        op.sym = nctr_read_byte(io, NctrByteClass::Metadata);
                        op.extra = nctr_read_byte(io, NctrByteClass::Metadata);
                        if (op.sym > 18) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized dynamic op");
                        h.ops.push_back(op);
                    }
                    std::vector<uint8_t> expanded = nctr::expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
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
                        uint8_t li = nctr_read_byte(io, NctrByteClass::LengthControl);
                        if (li > 28) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized length symbol");
                        t.len_sym = (uint16_t)257 + li;
                        unsigned lw = nctr::LEN_EXTRA[li];
                        uint64_t le = direct_extra_bits ? io.transfer_bits(lw) : nctr_read_uv(io, NctrByteClass::ExtraBits);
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
    size_t capacity = residual.size() + logical.size();
    std::vector<uint8_t> work(capacity, 0);
    std::vector<uint8_t> payload;
    payload.reserve(capacity / 3 + 64);
    NctrEncoderIo io(work.data(), work.size(), level, use_virtual, payload);
    for (uint8_t b : residual) nctr_emit_byte(io, b, NctrByteClass::Residual);
    nctr_encode_logical_events(io, members, direct_extra_bits);
    if (!direct_extra_bits && io.pos() != capacity) {
        throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR semantic encoder length mismatch");
    }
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
struct CompressResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> archive;
    uint64_t raw_size = 0;
    uint64_t stream_size = 0;
    uint64_t compressed_size = 0;
    uint32_t blocks = 0;
    uint32_t seed_len = 0;
    uint32_t seed_mode = 0;
    double xfm_seconds = 0.0;
    double total_seconds = 0.0;
    size_t dict_comp_size = 0;
    size_t dict_raw_size = 0;
    size_t dict_n1 = 0;
    size_t dict_n2 = 0;
    size_t dict_p2 = 0;
    int dict_mods = 0;
    bool dict_has_esc = false;
    bool use_xfm = false;
    uint16_t cm_bits = 0;
    bool use_nctr = false;
    int nctr_mode = 0;
    size_t nctr_members = 0;
};

inline CompressResult compress_buffer(const uint8_t *input_data, size_t input_size,
                                      int threads, int level, uint64_t block_size,
                                      const XfmConfig &cfg, int seed_kb, SeedMode seed_mode,
                                      int nctr_mode) {
    CompressResult result;
    if (!input_data && input_size != 0) {
        result.error = "null input buffer";
        return result;
    }
    const uint64_t fsize = (uint64_t)input_size;
    result.raw_size = fsize;
    auto t0 = std::chrono::steady_clock::now();

    DynDict dict;
    std::vector<uint8_t> xfm_data;
    std::vector<uint8_t> dict_raw, dict_comp;
    bool use_xfm = false;

    // Parse-preserving DEFLATE recompression is attempted before the text
    // subword transform.  The scanner is purely container/validation driven:
    // every accepted member has already been bit-exactly parsed, re-encoded,
    // size-checked, and CRC-checked, while all non-members remain opaque bytes.
    bool use_nctr = false;
    nctr::ZipScanResult nctr_scan;
    std::vector<uint8_t> nctr_residual;
    std::vector<uint8_t> nctr_logical;
    std::vector<uint8_t> nctr_stream;
    if (fsize >= 7) {
        try {
            nctr_scan = nctr::scan_universal_deflate_members(input_data, input_size);
            if (!nctr_scan.members.empty()) {
                nctr_residual = nctr::excise_deflate_residual(input_data, input_size, nctr_scan.members);
                nctr_logical = nctr::serialize_nctr_logical(nctr_scan.members);
                nctr_stream.reserve(nctr_residual.size() + nctr_logical.size());
                nctr_stream.insert(nctr_stream.end(), nctr_residual.begin(), nctr_residual.end());
                nctr_stream.insert(nctr_stream.end(), nctr_logical.begin(), nctr_logical.end());
                use_nctr = true;
            }
        } catch (const std::exception &) {
            use_nctr = false;
            nctr_residual.clear();
            nctr_logical.clear();
            nctr_stream.clear();
        }
    }

    if (!use_nctr && cfg.mode != XfmMode::None && fsize >= 4096) {
        bool ok = build_and_encode_subword(input_data, fsize, cfg, dict, xfm_data);
        if (ok && !xfm_data.empty()) {
            dict_raw = serialize_dict(dict);
            if ((__uint128_t)(xfm_data.size() + dict_raw.size() / 2) * FUS_XFM_GATE_NUM <= (__uint128_t)fsize * FUS_XFM_GATE_DEN) {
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

    const uint8_t *stream_ptr = use_nctr ? nctr_stream.data() : (use_xfm ? xfm_data.data() : input_data);
    uint64_t stream_size = use_nctr ? (uint64_t)nctr_stream.size() : (use_xfm ? (uint64_t)xfm_data.size() : fsize);

    if (use_nctr && nctr_mode != 1) {
        try {
            bool use_virtual = (nctr_mode == 2 || nctr_mode == 4);
            bool direct_extra_bits = (nctr_mode >= 4);
            uint64_t semantic_stream_size = 0;
            std::vector<uint8_t> payload = compress_nctr_semantic(
                nctr_residual, nctr_logical, nctr_scan.members, level, use_virtual,
                direct_extra_bits, semantic_stream_size);
            stream_size = semantic_stream_size;
            std::vector<uint8_t> header;
            write_u32(header, MAGIC);
            header.push_back(8);
            header.push_back((uint8_t)level);
            header.push_back(2); // NCTR transform, semantic-coder container
            header.push_back((uint8_t)((7 & 15) | ((7 & 15) << 4)));
            write_u64(header, fsize);
            write_u64(header, stream_size);
            write_u64(header, (uint64_t)nctr_residual.size());
            write_u32(header, (uint32_t)nctr_mode);
            uint64_t total_comp = (uint64_t)header.size() + payload.size();
            result.archive = std::move(header);
            result.archive.insert(result.archive.end(), payload.begin(), payload.end());
            result.ok = true;
            result.stream_size = stream_size;
            result.compressed_size = total_comp;
            result.blocks = 1;
            result.seed_len = 0;
            result.seed_mode = (uint32_t)seed_mode;
            result.xfm_seconds = dt_xfm;
            result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            result.use_xfm = false;
            result.cm_bits = 0;
            result.use_nctr = true;
            result.nctr_mode = nctr_mode;
            result.nctr_members = nctr_scan.members.size();
            return result;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "NCTR semantic coder fallback: %s\n", e.what());
        }
    }

    uint32_t npar = 1;
    if (stream_size > 0) {
        if (block_size > 0) {
            npar = (uint32_t)((stream_size + block_size - 1) / block_size);
        } else {
            uint64_t max_blk = std::max<uint64_t>(1, stream_size / (128 * 1024));
            npar = (uint32_t)std::min<uint64_t>(threads, max_blk);
        }
    }

    uint32_t seed_len = 0;
    uint64_t seed_target = 0;
    if (seed_kb < 0) {
        if (threads > 1 && npar > 1 && fsize >= 2ULL * 1024 * 1024) {
            seed_target = (fsize >= 8ULL * 1024 * 1024) ? 512ULL * 1024 : 256ULL * 1024;
        }
    } else if (seed_kb > 0) {
        seed_target = (uint64_t)(uint32_t)seed_kb * 1024ULL;
    }

    struct BlockRange { uint64_t off; uint32_t len; };
    std::vector<BlockRange> ranges;
    if (seed_target > 0 && npar > 1 && stream_size > seed_target + 65536ULL) {
        uint64_t sl = seed_target;
        if (use_xfm) sl = align_to_token_boundary(stream_ptr, stream_size, sl, dict);
        if (sl > 0 && sl < stream_size - 65536ULL && sl <= UINT32_MAX) {
            seed_len = (uint32_t)sl;
            uint64_t rem = stream_size - seed_len;
            ranges.push_back({0, seed_len});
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

    std::vector<CompressedBlock> comp_blocks(nblocks);
    if (seed_len > 0 && nblocks > 1) {
        std::unique_ptr<Predictor> seed_pred;
        comp_blocks[0].payload = compress_block_capture(
            stream_ptr, seed_len, level, use_xfm ? &dict : nullptr,
            eff_bits, eff_lr, eff_apm, seed_pred);
        seed_pred->set_seed_match_clone(seed_mode == SeedMode::Full);

        std::atomic<uint32_t> next_blk{1};
        int nworkers = (int)std::min<uint32_t>(threads, nblocks - 1);
        std::vector<std::thread> workers;
        workers.reserve(nworkers);
        for (int w = 0; w < nworkers; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    uint32_t bi = next_blk.fetch_add(1);
                    if (bi >= nblocks) break;
                    comp_blocks[bi] = compress_block_seeded_auto(
                        stream_ptr, seed_len,
                        stream_ptr + ranges[bi].off, ranges[bi].len,
                        *seed_pred, seed_mode);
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
                    comp_blocks[bi] = compress_block_auto(
                        stream_ptr + ranges[bi].off, ranges[bi].len, level,
                        use_xfm ? &dict : nullptr, eff_bits, eff_lr, eff_apm);
                }
            });
        }
        for (auto &th : workers) th.join();
    }

    // Serialize framed archive
    std::vector<uint8_t> header;
    write_u32(header, MAGIC);
    uint8_t archive_version = use_nctr ? 7 : ((seed_len > 0) ? 6 : 5);
    header.push_back(archive_version);
    header.push_back((uint8_t)level);
    header.push_back((uint8_t)((use_xfm ? 1u : 0u) | (use_nctr ? 2u : 0u)));
    header.push_back((uint8_t)((eff_lr & 15) | ((eff_apm & 15) << 4)));
    write_u64(header, fsize);
    if (use_xfm) {
        write_u16(header, eff_bits);
        write_u64(header, stream_size);
        write_u32(header, (uint32_t)dict_raw.size());
        write_u32(header, (uint32_t)dict_comp.size());
    } else if (use_nctr) {
        write_u64(header, stream_size);
        write_u64(header, (uint64_t)nctr_residual.size());
    }
    write_u32(header, nblocks);
    if (seed_len > 0 || archive_version >= 7) {
        write_u32(header, seed_len);
        write_u32(header, (uint32_t)seed_mode);
    }
    for (uint32_t i = 0; i < nblocks; ++i) {
        write_u32(header, ranges[i].len);
        write_u32(header, (uint32_t)comp_blocks[i].payload.size());
        header.push_back(comp_blocks[i].method);
    }

    uint64_t total_comp = header.size() + (use_xfm ? dict_comp.size() : 0);
    for (uint32_t i = 0; i < nblocks; ++i) total_comp += comp_blocks[i].payload.size();

    result.archive = std::move(header);
    if (use_xfm && !dict_comp.empty()) {
        result.archive.insert(result.archive.end(), dict_comp.begin(), dict_comp.end());
    }
    for (uint32_t i = 0; i < nblocks; ++i) {
        result.archive.insert(result.archive.end(), comp_blocks[i].payload.begin(), comp_blocks[i].payload.end());
    }

    int nmods = 0;
    for (int m = 0; m < NUM_MODS; ++m) if (!dict.mod_prefixes[m].empty()) ++nmods;
    result.ok = true;
    result.stream_size = stream_size;
    result.compressed_size = total_comp;
    result.blocks = nblocks;
    result.seed_len = seed_len;
    result.seed_mode = (uint32_t)seed_mode;
    result.xfm_seconds = dt_xfm;
    result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    result.dict_comp_size = dict_comp.size();
    result.dict_raw_size = dict_raw.size();
    result.dict_n1 = dict.dict1.size();
    result.dict_n2 = dict.dict2.size();
    result.dict_p2 = dict.p2;
    result.dict_mods = nmods;
    result.dict_has_esc = dict.has_esc;
    result.use_xfm = use_xfm;
    result.cm_bits = eff_bits;
    result.use_nctr = use_nctr;
    result.nctr_mode = use_nctr ? 1 : 0;
    result.nctr_members = nctr_scan.members.size();
    return result;
}

#ifndef PIPR_EMBEDDED_LIB
static int run_compress(const std::string &inpath, const std::string &outpath,
                        int threads, int level, uint64_t block_size, uint64_t max_bytes,
                        const XfmConfig &cfg, int seed_kb, SeedMode seed_mode, int nctr_mode) {
    std::ifstream fin(inpath, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", inpath.c_str()); return 1; }
    uint64_t fsize = (uint64_t)fin.tellg();
    if (max_bytes > 0 && max_bytes < fsize) fsize = max_bytes;
    fin.seekg(0);
    std::vector<uint8_t> data((size_t)fsize);
    if (fsize > 0) fin.read((char *)data.data(), (std::streamsize)fsize);
    fin.close();

    CompressResult result = compress_buffer(data.data(), data.size(), threads, level, block_size,
                                            cfg, seed_kb, seed_mode, nctr_mode);
    if (!result.ok) {
        std::fprintf(stderr, "compression failed: %s\n", result.error.c_str());
        return 1;
    }
    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (!result.archive.empty()) {
        fout.write((const char *)result.archive.data(), (std::streamsize)result.archive.size());
    }
    fout.close();

    const double shrink = result.stream_size ? (double)result.raw_size / (double)result.stream_size : 1.0;
    const uint64_t total_comp = result.compressed_size;
    std::fprintf(stderr,
        "COMPRESSED raw=%llu xfm=%llu (%.2fx) dict=%zu/%zuB(n1=%zu,n2=%zu,p2=%zu,mods=%d,esc=%d) "
        "comp=%llu (%.4f bpb, %.2f%%) blocks=%u seed=%uKB mode=%u xfm_t=%.3fs tot_t=%.3fs (%.2f MB/s) [active=%d bits=%u nctr=%d members=%zu]\n",
        (unsigned long long)result.raw_size, (unsigned long long)result.stream_size, shrink,
        result.dict_comp_size, result.dict_raw_size, result.dict_n1, result.dict_n2,
        result.dict_p2, result.dict_mods, (int)result.dict_has_esc,
        (unsigned long long)total_comp,
        result.raw_size ? 8.0 * total_comp / result.raw_size : 0.0,
        result.raw_size ? 100.0 * total_comp / result.raw_size : 0.0,
        result.blocks, result.seed_len / 1024u, result.seed_mode,
        result.xfm_seconds, result.total_seconds,
        result.raw_size / std::max(result.total_seconds, 1e-9) / 1e6,
        (int)result.use_xfm, (unsigned)result.cm_bits, result.nctr_mode, result.nctr_members);
    return 0;
}
#endif // PIPR_EMBEDDED_LIB

struct DecompressResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> data;
    uint64_t raw_size = 0;
    uint32_t blocks = 0;
    uint32_t seed_len = 0;
    uint32_t seed_mode = 0;
    int workers = 1;
    double total_seconds = 0.0;
};

inline DecompressResult decompress_buffer(const uint8_t *comp, size_t csize, int threads) {
    DecompressResult result;
    if (!comp && csize != 0) {
        result.error = "null compressed buffer";
        return result;
    }
    auto t0 = std::chrono::steady_clock::now();
    if (csize < 20 || read_u32(comp) != MAGIC) {
        std::fprintf(stderr, "invalid pipr archive\n");
        return result;
    }
    uint8_t ver = comp[4];
    int level = comp[5];
    bool use_xfm = (comp[6] & 1u) != 0;
    bool use_nctr = (comp[6] & 2u) != 0;
    uint8_t rates = comp[7];
    if (ver != 4 && ver != 5 && ver != FORMAT_VERSION && ver != 7 && ver != 8) {
        std::fprintf(stderr, "unsupported format version %u\n", ver);
        return result;
    }
    if ((use_xfm && use_nctr) || (use_nctr && ver != 7 && ver != 8) || (!use_nctr && (ver == 7 || ver == 8))) {
        std::fprintf(stderr, "inconsistent archive transform flags\n");
        return result;
    }
    int lr_shift = rates & 15;
    int apm_rate = (rates >> 4) & 15;
    if (lr_shift == 0) lr_shift = 7;
    if (apm_rate == 0) apm_rate = 7;

    size_t off = 8;
    uint64_t raw_size = read_u64(comp + off); off += 8;
    if (ver == 8) {
        if (!use_nctr || use_xfm) {
            std::fprintf(stderr, "inconsistent semantic NCTR archive flags\n");
            return result;
        }
        if (off + 20 > csize) { std::fprintf(stderr, "truncated semantic NCTR header\n"); return result; }
        uint64_t stream_size_v8 = read_u64(comp + off); off += 8;
        uint64_t residual_len_v8 = read_u64(comp + off); off += 8;
        uint32_t nctr_mode_archive = read_u32(comp + off); off += 4;
        if (nctr_mode_archive < 2 || nctr_mode_archive > 5) {
            std::fprintf(stderr, "unsupported semantic NCTR mode %u\n", nctr_mode_archive);
            return result;
        }
        try {
            result.data = decompress_nctr_semantic(
                comp + off, csize - off, stream_size_v8, residual_len_v8,
                (size_t)raw_size, level, nctr_mode_archive == 2 || nctr_mode_archive == 4, nctr_mode_archive >= 4);
            result.ok = true;
            result.raw_size = raw_size;
            result.blocks = 1;
            result.seed_len = 0;
            result.seed_mode = nctr_mode_archive;
            result.workers = 1;
            result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return result;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "semantic NCTR decode failed: %s\n", e.what());
            return result;
        }
    }
    uint64_t stream_size = raw_size;
    uint16_t cm_bits = 0;
    uint32_t dict_raw_len = 0, dict_comp_len = 0;
    uint64_t nctr_residual_len = 0;
    if (use_xfm) {
        if (off + 18 > csize) { std::fprintf(stderr, "truncated xfm header\n"); return result; }
        cm_bits = read_u16(comp + off); off += 2;
        stream_size = read_u64(comp + off); off += 8;
        dict_raw_len = read_u32(comp + off); off += 4;
        dict_comp_len = read_u32(comp + off); off += 4;
    } else if (use_nctr) {
        if (off + 16 > csize) { std::fprintf(stderr, "truncated NCTR header\n"); return result; }
        stream_size = read_u64(comp + off); off += 8;
        nctr_residual_len = read_u64(comp + off); off += 8;
        if (nctr_residual_len > stream_size) { std::fprintf(stderr, "corrupt NCTR residual length\n"); return result; }
    }
    if (off + 4 > csize) { std::fprintf(stderr, "truncated block count\n"); return result; }
    uint32_t nblocks = read_u32(comp + off); off += 4;
    uint32_t seed_len = 0;
    SeedMode seed_mode = SeedMode::Full;
    if (ver >= 6) {
        if (off + 8 > csize) { std::fprintf(stderr, "truncated seed header\n"); return result; }
        seed_len = read_u32(comp + off); off += 4;
        uint32_t sm = read_u32(comp + off); off += 4;
        if (sm != (uint32_t)SeedMode::Stats && sm != (uint32_t)SeedMode::Full) {
            std::fprintf(stderr, "unsupported seed mode %u\n", sm);
            return result;
        }
        seed_mode = (SeedMode)sm;
    }

    const size_t ent_size = (ver == 4) ? 8u : 9u;
    if (off + (size_t)nblocks * ent_size > csize) { std::fprintf(stderr, "truncated block table\n"); return result; }
    struct BlockMeta { uint64_t raw_off; uint32_t raw_len; size_t comp_off; uint32_t comp_len; uint8_t method; };
    std::vector<BlockMeta> metas(nblocks);
    uint64_t roff = 0;
    size_t payload_off = off + (size_t)nblocks * ent_size;
    size_t dict_off = payload_off;
    size_t coff = payload_off + (use_xfm ? (size_t)dict_comp_len : 0);

    for (uint32_t i = 0; i < nblocks; ++i) {
        uint32_t rl = read_u32(comp + off + i * ent_size);
        uint32_t cl = read_u32(comp + off + i * ent_size + 4);
        uint8_t method = (ver == 4) ? METHOD_CM : comp[off + i * ent_size + 8];
        if (method > METHOD_QRECORD) {
            std::fprintf(stderr, "corrupt archive block method\n");
            return result;
        }
        metas[i] = {roff, rl, coff, cl, method};
        roff += rl;
        coff += cl;
    }
    if (roff != stream_size || coff != csize) {
        std::fprintf(stderr, "corrupt archive block table\n");
        return result;
    }

    DynDict dict;
    if (use_xfm) {
        std::vector<uint8_t> dict_raw(dict_raw_len);
        decompress_block(comp + dict_off, dict_comp_len, dict_raw.data(), dict_raw_len, -1, nullptr, 0, 7, 7);
        if (!deserialize_dict(dict_raw.data(), dict_raw.size(), dict)) {
            std::fprintf(stderr, "corrupt dictionary\n");
            return result;
        }
    }

    if (seed_len > 0 && (nblocks < 2 || metas[0].raw_len != seed_len || seed_len >= stream_size)) {
        std::fprintf(stderr, "corrupt seed block\n");
        return result;
    }

    std::vector<uint8_t> stream_out(stream_size);
    std::atomic<bool> blocks_ok{true};
    int dec_workers = seed_len > 0
        ? (int)std::min<uint32_t>(threads, nblocks - 1)
        : (int)std::min<uint32_t>(threads, nblocks);
    if (seed_len > 0) {
        if (metas[0].method != METHOD_CM) {
            std::fprintf(stderr, "corrupt seed block method\n");
            return result;
        }
        std::unique_ptr<Predictor> seed_pred;
        decompress_block_capture(comp + metas[0].comp_off, metas[0].comp_len,
                                 stream_out.data(), seed_len, level,
                                 use_xfm ? &dict : nullptr, use_xfm ? cm_bits : 0,
                                 lr_shift, apm_rate, seed_pred);
        seed_pred->set_seed_match_clone(seed_mode == SeedMode::Full);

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
                    if (m.method == METHOD_STORE) {
                        if ((uint64_t)m.comp_len != (uint64_t)m.raw_len) {
                            blocks_ok = false;
                            break;
                        }
                        if (m.comp_len > 0) {
                            std::memcpy(stream_out.data() + m.raw_off, comp + m.comp_off, m.comp_len);
                        }
                    } else if (m.method == METHOD_RLE) {
                        if (!rle_decode(comp + m.comp_off, m.comp_len,
                                        stream_out.data() + m.raw_off, m.raw_len)) {
                            blocks_ok = false;
                            break;
                        }
                    } else if (m.method == METHOD_QRECORD) {
                        if (!decompress_qrecord_block(comp + m.comp_off, m.comp_len,
                                                      stream_out.data() + m.raw_off, m.raw_len,
                                                      0, nullptr, 0, 7, 7)) {
                            blocks_ok = false;
                            break;
                        }
                    } else {
                        decompress_block_seeded(stream_out.data(), seed_len,
                                                comp + m.comp_off, m.comp_len,
                                                stream_out.data() + m.raw_off, m.raw_len,
                                                *seed_pred, seed_mode);
                    }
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
                    if (m.method == METHOD_STORE) {
                        if ((uint64_t)m.comp_len != (uint64_t)m.raw_len) {
                            blocks_ok = false;
                            break;
                        }
                        if (m.comp_len > 0) {
                            std::memcpy(stream_out.data() + m.raw_off, comp + m.comp_off, m.comp_len);
                        }
                    } else if (m.method == METHOD_RLE) {
                        if (!rle_decode(comp + m.comp_off, m.comp_len,
                                        stream_out.data() + m.raw_off, m.raw_len)) {
                            blocks_ok = false;
                            break;
                        }
                    } else if (m.method == METHOD_QRECORD) {
                        if (!decompress_qrecord_block(comp + m.comp_off, m.comp_len,
                                                      stream_out.data() + m.raw_off, m.raw_len,
                                                      level, use_xfm ? &dict : nullptr,
                                                      use_xfm ? cm_bits : 0, lr_shift, apm_rate)) {
                            blocks_ok = false;
                            break;
                        }
                    } else {
                        decompress_block(comp + m.comp_off, m.comp_len,
                                         stream_out.data() + m.raw_off, m.raw_len, level,
                                         use_xfm ? &dict : nullptr, use_xfm ? cm_bits : 0, lr_shift, apm_rate);
                    }
                }
            });
        }
        for (auto &th : workers) th.join();
    }
    if (!blocks_ok) {
        std::fprintf(stderr, "corrupt compressed payload\n");
        return result;
    }

    std::vector<uint8_t> final_out;
    const uint8_t *out_ptr = stream_out.data();
    size_t out_len = stream_out.size();
    if (use_xfm) {
        if (!inverse_transform(stream_out.data(), stream_out.size(), dict, final_out, raw_size)) {
            std::fprintf(stderr, "inverse transform failed\n");
            return result;
        }
        out_ptr = final_out.data();
        out_len = final_out.size();
    } else if (use_nctr) {
        try {
            if (nctr_residual_len > stream_out.size()) throw nctr::Error(nctr::ErrorKind::Invalid, "bad NCTR residual split");
            const uint8_t *logical = stream_out.data() + nctr_residual_len;
            size_t logical_len = stream_out.size() - (size_t)nctr_residual_len;
            std::vector<nctr::ZipMember> members = nctr::deserialize_nctr_logical(logical, logical_len);
            final_out = nctr::reconstruct_outer_bytes(stream_out.data(), (size_t)nctr_residual_len,
                                                      (size_t)raw_size, members);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "NCTR inverse transform failed: %s\n", e.what());
            return result;
        }
        out_ptr = final_out.data();
        out_len = final_out.size();
    }

    if (out_len > 0) result.data.assign(out_ptr, out_ptr + out_len);
    result.ok = true;
    result.raw_size = raw_size;
    result.blocks = nblocks;
    result.seed_len = seed_len;
    result.seed_mode = (uint32_t)seed_mode;
    result.workers = dec_workers;
    result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return result;
}

#ifndef PIPR_EMBEDDED_LIB
static int run_decompress(const std::string &inpath, const std::string &outpath, int threads) {
    std::ifstream fin(inpath, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", inpath.c_str()); return 1; }
    size_t csize = (size_t)fin.tellg();
    fin.seekg(0);
    std::vector<uint8_t> comp(csize);
    if (csize > 0) fin.read((char *)comp.data(), (std::streamsize)csize);
    fin.close();

    DecompressResult result = decompress_buffer(comp.data(), comp.size(), threads);
    if (!result.ok) return 1;
    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (!result.data.empty()) fout.write((const char *)result.data.data(), (std::streamsize)result.data.size());
    fout.close();

    std::fprintf(stderr,
        "DECOMPRESSED comp=%zu raw=%llu blocks=%u seed=%uKB mode=%u threads=%d time=%.3fs (%.2f MB/s)\n",
        csize, (unsigned long long)result.raw_size, result.blocks, result.seed_len / 1024u,
        result.seed_mode, result.workers, result.total_seconds,
        result.raw_size / std::max(result.total_seconds, 1e-9) / 1e6);
    return 0;
}
#endif // PIPR_EMBEDDED_LIB

} // namespace pipr_fusion

#ifndef PIPR_EMBEDDED_LIB
static pipr_fusion::CodeOrder parse_order(const std::string &o) {
    if (o == "freq") return pipr_fusion::CodeOrder::Freq;
    if (o == "alpha") return pipr_fusion::CodeOrder::Alpha;
    if (o == "suffix") return pipr_fusion::CodeOrder::Suffix;
    if (o == "class_freq") return pipr_fusion::CodeOrder::ClassFreq;
    if (o == "class_alpha") return pipr_fusion::CodeOrder::ClassAlpha;
    std::fprintf(stderr, "unknown order %s\n", o.c_str());
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage: %s c|d <in> <out> [--threads N] [--level 0|1|2|3] [--block-mb M] [--max-bytes B]\n"
            "          [--seed-kb N] [--seed-mode stats|full] [--nctr-mode 1|2|3]\n"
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
    int seed_kb = -1;
    pipr_fusion::SeedMode seed_mode = pipr_fusion::SeedMode::Full;
    int nctr_mode = 2;
    pipr_fusion::XfmConfig cfg;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--level" && i + 1 < argc) level = std::atoi(argv[++i]);
        else if (a == "--block-mb" && i + 1 < argc) block_size = (uint64_t)std::atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (a == "--max-bytes" && i + 1 < argc) max_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (a == "--seed-kb" && i + 1 < argc) seed_kb = std::atoi(argv[++i]);
        else if (a == "--nctr-mode" && i + 1 < argc) nctr_mode = std::atoi(argv[++i]);
        else if (a == "--seed-mode" && i + 1 < argc) {
            std::string sm = argv[++i];
            if (sm == "stats") seed_mode = pipr_fusion::SeedMode::Stats;
            else if (sm == "full") seed_mode = pipr_fusion::SeedMode::Full;
            else { std::fprintf(stderr, "unknown seed mode %s\n", sm.c_str()); return 1; }
        }
        else if (a == "--xfm" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "none") cfg.mode = pipr_fusion::XfmMode::None;
            else if (m == "subword") cfg.mode = pipr_fusion::XfmMode::Subword;
            else if (m == "subword_dual") cfg.mode = pipr_fusion::XfmMode::SubwordDual;
            else if (m == "subword_fold") cfg.mode = pipr_fusion::XfmMode::SubwordFold;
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
    if (mode == "c") {
        if (nctr_mode < 1 || nctr_mode > 5) {
            std::fprintf(stderr, "unsupported NCTR mode %d (expected 1..5)\n", nctr_mode);
            return 1;
        }
        return pipr_fusion::run_compress(inpath, outpath, threads, level, block_size, max_bytes, cfg, seed_kb, seed_mode, nctr_mode);
    }
    if (mode == "d") return pipr_fusion::run_decompress(inpath, outpath, threads);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
#endif // PIPR_EMBEDDED_LIB
