// pipr v2 — R&D Track 1: High-Speed Online Neural Predictor + 2-Stage FP32 Meta-Mixer
// 100% self-contained, zero-prior, 100% online-trained, bit-exact symmetric encode/decode.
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

static constexpr uint32_t MAGIC = 0x4E504950u; // "PIPN"
static constexpr uint8_t FORMAT_VERSION = 5;

// ---------------------------------------------------------------------------
// Runtime Neural Configuration (stored in archive header so decode is automatic)
// ---------------------------------------------------------------------------
enum NeuralArch : uint8_t {
    ARCH_NONE       = 0, // Stage 1 (+ optional 2-stage FP32 meta-mixer)
    ARCH_LSTM_NIB   = 1, // Dense Coupled-Gate LSTM + 16x16 Nibble Softmax
    ARCH_LSTM_256   = 2, // Dense Coupled-Gate LSTM + 256-way Softmax
    ARCH_DPLR_LSTM  = 3, // Diagonal-Plus-Low-Rank Coupled-LSTM + 16x16 Nibble Softmax
    ARCH_DPLR_MGU   = 4, // Diagonal-Plus-Low-Rank Minimal Gated Unit (2-gate) + 16x16 Nibble Softmax
};

struct NeuralConfig {
    uint8_t arch = ARCH_DPLR_MGU;
    uint8_t hidden = 64;          // H (multiple of 8: 32, 48, 64, 96, 128)
    uint8_t rank = 16;            // Bottleneck rank R (multiple of 8: 8, 16, 24, 32)
    uint8_t bptt_k = 16;          // Chunked BPTT length (4, 8, 16, 32)
    uint8_t surp_thresh_q4 = 6;   // Surprise threshold in bits * 4 (e.g. 6 = 1.50 bits)
    uint8_t flags = 0x2F;         // bit0:meta, bit1:cache, bit2:multi_emb, bit3:ngram_emb, bit4:row_rms, bit5:s1_decay, bit6:s1_fast16, bit7:disagreement_apm
    uint8_t lr_x1000 = 25;        // Learning rate * 1000
    uint8_t reserved = 0;

    bool use_meta_mixer() const noexcept { return (flags & 0x01) != 0; }
    bool use_cache()      const noexcept { return (flags & 0x02) != 0; }
    bool use_multi_emb()  const noexcept { return (flags & 0x04) != 0; }
    bool use_ngram_emb()  const noexcept { return (flags & 0x08) != 0; }
    bool use_row_rms()    const noexcept { return (flags & 0x10) != 0; }
    bool use_s1_decay()   const noexcept { return (flags & 0x20) != 0; }
    bool use_s1_fast16()  const noexcept { return (flags & 0x40) != 0; }
    bool use_disagreement_apm() const noexcept { return (flags & 0x80) != 0; }
};

struct ProfileTimers {
    bool enabled = false;
    uint64_t ns_ctx_start = 0;
    uint64_t ns_nn_fwd = 0;
    uint64_t ns_cache_q = 0;
    uint64_t ns_nn_lo = 0;
    uint64_t ns_bit_ctx = 0;
    uint64_t ns_bit_mix = 0;
    uint64_t ns_nn_bwd = 0;
};

static inline uint64_t now_ns() noexcept {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Fast 64-bit / 32-bit mixing hashes & deterministic PRNG
// ---------------------------------------------------------------------------
static inline uint64_t hash64(uint64_t x) noexcept {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33; return x;
}

static inline uint32_t hash32(uint32_t x) noexcept {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16; return x;
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed = 0x9e3779b97f4a7c15ULL) : state(seed) {}
    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline float uniform(float lo, float hi) noexcept {
        float u = (float)(next_u64() >> 40) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

// Demand-paged zero-initialized storage for the large hash tables.  std::vector
// value-initialization (followed in the old code by a second memset) touched
// every page in the constructor; calloc leaves untouched pages zero-filled by
// the kernel until the model actually uses them.
template <typename T>
class ZeroBuf {
public:
    ZeroBuf() = default;
    explicit ZeroBuf(size_t n) : n_(n) {
        if (n) {
            ptr_ = static_cast<T *>(std::calloc(n, sizeof(T)));
            if (!ptr_) std::abort();
        }
    }
    ~ZeroBuf() { std::free(ptr_); }
    ZeroBuf(const ZeroBuf &) = delete;
    ZeroBuf &operator=(const ZeroBuf &) = delete;
    ZeroBuf(ZeroBuf &&o) noexcept : ptr_(o.ptr_), n_(o.n_) { o.ptr_ = nullptr; o.n_ = 0; }
    ZeroBuf &operator=(ZeroBuf &&o) noexcept {
        if (this != &o) { std::free(ptr_); ptr_ = o.ptr_; n_ = o.n_; o.ptr_ = nullptr; o.n_ = 0; }
        return *this;
    }
    inline T &operator[](size_t i) noexcept { return ptr_[i]; }
    inline const T &operator[](size_t i) const noexcept { return ptr_[i]; }
    inline T *data() noexcept { return ptr_; }
    inline const T *data() const noexcept { return ptr_; }
    inline size_t size() const noexcept { return n_; }
private:
    T *ptr_ = nullptr;
    size_t n_ = 0;
};

static inline float fast_log2f(float x) noexcept {
    uint32_t u; std::memcpy(&u, &x, 4);
    float e = (float)((int32_t)(u >> 23) - 127);
    uint32_t mu = (u & 0x007FFFFFu) | 0x3F800000u;
    float m; std::memcpy(&m, &mu, 4);
    return e + ((-0.344845f * m + 2.024666f) * m - 1.674878f);
}

// ---------------------------------------------------------------------------
// Fast, 100% Deterministic NEON Linear Algebra & Optimizer Kernels
// ---------------------------------------------------------------------------
#if PIPR_NEON
static inline float32x4_t fast_rcp_v4(float32x4_t x) noexcept {
    float32x4_t r = vrecpeq_f32(x);
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    return r;
}

static inline float32x4_t fast_rsqrt_v4(float32x4_t x) noexcept {
    float32x4_t est = vrsqrteq_f32(x);
    est = vmulq_f32(est, vrsqrtsq_f32(vmulq_f32(x, est), est));
    return est;
}

static inline float32x4_t fast_exp_v4(float32x4_t x) noexcept {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(20.0f)), vdupq_n_f32(-20.0f));
    float32x4_t fx = vmlaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.4426950408889634f));
    int32x4_t ni = vcvtmq_s32_f32(fx);
    float32x4_t r = vmlsq_f32(x, vcvtq_f32_s32(ni), vdupq_n_f32(0.6931471805599453f));

    float32x4_t p = vdupq_n_f32(0.0083333333f);
    p = vmlaq_f32(vdupq_n_f32(0.0416666667f), p, r);
    p = vmlaq_f32(vdupq_n_f32(0.1666666667f), p, r);
    p = vmlaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);

    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline float32x4_t fast_sigmoid_v4(float32x4_t x) noexcept {
    float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), fast_exp_v4(vnegq_f32(x)));
    return fast_rcp_v4(denom);
}

// Fast rational Padé [3/2] tanh: x*(27 + x^2)/(27 + 9*x^2), max err < 0.004, ZERO exp, ZERO fdiv!
static inline float32x4_t fast_tanh_v4(float32x4_t x) noexcept {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(3.0f)), vdupq_n_f32(-3.0f));
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t num = vmulq_f32(x, vaddq_f32(vdupq_n_f32(27.0f), x2));
    float32x4_t den = vfmaq_f32(vdupq_n_f32(27.0f), vdupq_n_f32(9.0f), x2);
    return vmulq_f32(num, fast_rcp_v4(den));
}

static inline float dot_f32(const float *a, const float *b, int n) noexcept {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    s0 = vaddq_f32(s0, s1);
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    return vaddvq_f32(s0);
}

// fp16 storage with fp32 accumulation.  FMLAL keeps the same low/high lane
// reduction structure as the fp32 kernels, while halving weight/input traffic.
static inline void f32_to_f16(float16_t * __restrict__ dst, const float * __restrict__ src, int n) noexcept {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16(dst + i, vcombine_f16(lo, hi));
    }
    for (; i < n; ++i) dst[i] = (float16_t)src[i];
}

static inline float32x4_t load8_f16_as_f32_lo(const float16_t *p) noexcept {
    return vcvt_f32_f16(vld1_f16(p));
}
static inline float32x4_t load8_f16_as_f32_hi(const float16_t *p) noexcept {
    return vcvt_f32_f16(vld1_f16(p + 4));
}

static inline void matvec_add_f16mix(const float16_t * __restrict__ W, const float16_t * __restrict__ x,
                                     const float * __restrict__ bias, float * __restrict__ y,
                                     int rows, int cols) noexcept {
    for (int r = 0; r < rows; r += 4) {
        const float16_t *w0 = W + (size_t)(r + 0) * cols;
        const float16_t *w1 = W + (size_t)(r + 1) * cols;
        const float16_t *w2 = W + (size_t)(r + 2) * cols;
        const float16_t *w3 = W + (size_t)(r + 3) * cols;
        float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols; c += 8) {
            float16x8_t xv = vld1q_f16(x + c);
            float16x8_t wv0 = vld1q_f16(w0 + c);
            float16x8_t wv1 = vld1q_f16(w1 + c);
            float16x8_t wv2 = vld1q_f16(w2 + c);
            float16x8_t wv3 = vld1q_f16(w3 + c);
            a0 = vfmlalq_low_f16(a0, wv0, xv); b0 = vfmlalq_high_f16(b0, wv0, xv);
            a1 = vfmlalq_low_f16(a1, wv1, xv); b1 = vfmlalq_high_f16(b1, wv1, xv);
            a2 = vfmlalq_low_f16(a2, wv2, xv); b2 = vfmlalq_high_f16(b2, wv2, xv);
            a3 = vfmlalq_low_f16(a3, wv3, xv); b3 = vfmlalq_high_f16(b3, wv3, xv);
        }
        float32x4_t res = vpaddq_f32(vpaddq_f32(vaddq_f32(a0, b0), vaddq_f32(a1, b1)),
                                     vpaddq_f32(vaddq_f32(a2, b2), vaddq_f32(a3, b3)));
        if (bias) res = vaddq_f32(res, vld1q_f32(bias + r));
        vst1q_f32(y + r, res);
    }
}

static inline void matvec_add_c16_f32(const float * __restrict__ W, const float * __restrict__ x,
                                      const float * __restrict__ bias, float * __restrict__ y,
                                      int rows) noexcept {
    float32x4_t x0 = vld1q_f32(x + 0), x1 = vld1q_f32(x + 4);
    float32x4_t x2 = vld1q_f32(x + 8), x3 = vld1q_f32(x + 12);
    for (int r = 0; r < rows; r += 4) {
        const float *w0 = W + (size_t)(r + 0) * 16;
        const float *w1 = W + (size_t)(r + 1) * 16;
        const float *w2 = W + (size_t)(r + 2) * 16;
        const float *w3 = W + (size_t)(r + 3) * 16;
        float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(w0), x0), vld1q_f32(w0 + 4), x1);
        s0 = vfmaq_f32(s0, vld1q_f32(w0 + 8), x2); s0 = vfmaq_f32(s0, vld1q_f32(w0 + 12), x3);
        float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(w1), x0), vld1q_f32(w1 + 4), x1);
        s1 = vfmaq_f32(s1, vld1q_f32(w1 + 8), x2); s1 = vfmaq_f32(s1, vld1q_f32(w1 + 12), x3);
        float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(w2), x0), vld1q_f32(w2 + 4), x1);
        s2 = vfmaq_f32(s2, vld1q_f32(w2 + 8), x2); s2 = vfmaq_f32(s2, vld1q_f32(w2 + 12), x3);
        float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(w3), x0), vld1q_f32(w3 + 4), x1);
        s3 = vfmaq_f32(s3, vld1q_f32(w3 + 8), x2); s3 = vfmaq_f32(s3, vld1q_f32(w3 + 12), x3);
        float32x4_t res = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
        if (bias) res = vaddq_f32(res, vld1q_f32(bias + r));
        vst1q_f32(y + r, res);
    }
}

static inline void matvec_add_c8_f32(const float * __restrict__ W, const float * __restrict__ x,
                                     const float * __restrict__ bias, float * __restrict__ y,
                                     int rows) noexcept {
    float32x4_t x0 = vld1q_f32(x + 0), x1 = vld1q_f32(x + 4);
    for (int r = 0; r < rows; r += 4) {
        const float *w0 = W + (size_t)(r + 0) * 8;
        const float *w1 = W + (size_t)(r + 1) * 8;
        const float *w2 = W + (size_t)(r + 2) * 8;
        const float *w3 = W + (size_t)(r + 3) * 8;
        float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(w0), x0), vld1q_f32(w0 + 4), x1);
        float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(w1), x0), vld1q_f32(w1 + 4), x1);
        float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(w2), x0), vld1q_f32(w2 + 4), x1);
        float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(w3), x0), vld1q_f32(w3 + 4), x1);
        float32x4_t res = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
        if (bias) res = vaddq_f32(res, vld1q_f32(bias + r));
        vst1q_f32(y + r, res);
    }
}

static inline void matvec_add_f32(const float * __restrict__ W, const float * __restrict__ x,
                                  const float * __restrict__ bias, float * __restrict__ y,
                                  int rows, int cols) noexcept {
    if (cols == 16) { matvec_add_c16_f32(W, x, bias, y, rows); return; }
    if (cols == 8)  { matvec_add_c8_f32(W, x, bias, y, rows); return; }
    for (int r = 0; r < rows; r += 4) {
        const float *w0 = W + (size_t)(r + 0) * cols;
        const float *w1 = W + (size_t)(r + 1) * cols;
        const float *w2 = W + (size_t)(r + 2) * cols;
        const float *w3 = W + (size_t)(r + 3) * cols;
        float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols; c += 8) {
            float32x4_t xv0 = vld1q_f32(x + c);
            float32x4_t xv1 = vld1q_f32(x + c + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + c), xv0); b0 = vfmaq_f32(b0, vld1q_f32(w0 + c + 4), xv1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + c), xv0); b1 = vfmaq_f32(b1, vld1q_f32(w1 + c + 4), xv1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + c), xv0); b2 = vfmaq_f32(b2, vld1q_f32(w2 + c + 4), xv1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + c), xv0); b3 = vfmaq_f32(b3, vld1q_f32(w3 + c + 4), xv1);
        }
        float32x4_t res = vpaddq_f32(vpaddq_f32(vaddq_f32(a0, b0), vaddq_f32(a1, b1)),
                                     vpaddq_f32(vaddq_f32(a2, b2), vaddq_f32(a3, b3)));
        if (bias) res = vaddq_f32(res, vld1q_f32(bias + r));
        vst1q_f32(y + r, res);
    }
}

static inline void matvec_t_acc_f32(const float * __restrict__ W, const float * __restrict__ g,
                                    float * __restrict__ y, int rows, int cols) noexcept {
    int c = 0;
    for (; c + 32 <= cols; c += 32) {
        float32x4_t y0 = vld1q_f32(y + c + 0),  y1 = vld1q_f32(y + c + 4);
        float32x4_t y2 = vld1q_f32(y + c + 8),  y3 = vld1q_f32(y + c + 12);
        float32x4_t y4 = vld1q_f32(y + c + 16), y5 = vld1q_f32(y + c + 20);
        float32x4_t y6 = vld1q_f32(y + c + 24), y7 = vld1q_f32(y + c + 28);
        const float *wr = W + c;
        for (int r = 0; r < rows; ++r, wr += cols) {
            float32x4_t gv = vdupq_n_f32(g[r]);
            y0 = vfmaq_f32(y0, vld1q_f32(wr + 0), gv);  y1 = vfmaq_f32(y1, vld1q_f32(wr + 4), gv);
            y2 = vfmaq_f32(y2, vld1q_f32(wr + 8), gv);  y3 = vfmaq_f32(y3, vld1q_f32(wr + 12), gv);
            y4 = vfmaq_f32(y4, vld1q_f32(wr + 16), gv); y5 = vfmaq_f32(y5, vld1q_f32(wr + 20), gv);
            y6 = vfmaq_f32(y6, vld1q_f32(wr + 24), gv); y7 = vfmaq_f32(y7, vld1q_f32(wr + 28), gv);
        }
        vst1q_f32(y + c + 0, y0);  vst1q_f32(y + c + 4, y1);
        vst1q_f32(y + c + 8, y2);  vst1q_f32(y + c + 12, y3);
        vst1q_f32(y + c + 16, y4); vst1q_f32(y + c + 20, y5);
        vst1q_f32(y + c + 24, y6); vst1q_f32(y + c + 28, y7);
    }
    for (; c + 16 <= cols; c += 16) {
        float32x4_t y0 = vld1q_f32(y + c + 0), y1 = vld1q_f32(y + c + 4);
        float32x4_t y2 = vld1q_f32(y + c + 8), y3 = vld1q_f32(y + c + 12);
        const float *wr = W + c;
        for (int r = 0; r < rows; ++r, wr += cols) {
            float32x4_t gv = vdupq_n_f32(g[r]);
            y0 = vfmaq_f32(y0, vld1q_f32(wr + 0), gv); y1 = vfmaq_f32(y1, vld1q_f32(wr + 4), gv);
            y2 = vfmaq_f32(y2, vld1q_f32(wr + 8), gv); y3 = vfmaq_f32(y3, vld1q_f32(wr + 12), gv);
        }
        vst1q_f32(y + c + 0, y0); vst1q_f32(y + c + 4, y1);
        vst1q_f32(y + c + 8, y2); vst1q_f32(y + c + 12, y3);
    }
    for (; c + 8 <= cols; c += 8) {
        float32x4_t y0 = vld1q_f32(y + c + 0), y1 = vld1q_f32(y + c + 4);
        const float *wr = W + c;
        for (int r = 0; r < rows; ++r, wr += cols) {
            float32x4_t gv = vdupq_n_f32(g[r]);
            y0 = vfmaq_f32(y0, vld1q_f32(wr + 0), gv); y1 = vfmaq_f32(y1, vld1q_f32(wr + 4), gv);
        }
        vst1q_f32(y + c + 0, y0); vst1q_f32(y + c + 4, y1);
    }
}

static inline void fused_sgemm_rmsprop_f32(
    float * __restrict__ W, float * __restrict__ V,
    const float * __restrict__ G_seq, const float * __restrict__ X_seq,
    int rows, int cols, int K,
    float lr, float beta2, float eps, float decay) noexcept {
    const float32x4_t v_lr = vdupq_n_f32(lr), v_b2 = vdupq_n_f32(beta2);
    const float32x4_t v_1mb2 = vdupq_n_f32(1.0f - beta2), v_eps = vdupq_n_f32(eps);
    const float32x4_t v_dec = vdupq_n_f32(decay);
    const float32x4_t v_gmin = vdupq_n_f32(-1.5f), v_gmax = vdupq_n_f32(1.5f);

    for (int r = 0; r < rows; r += 4) {
        float *w0 = W + (size_t)(r + 0) * cols, *v0 = V + (size_t)(r + 0) * cols;
        float *w1 = W + (size_t)(r + 1) * cols, *v1 = V + (size_t)(r + 1) * cols;
        float *w2 = W + (size_t)(r + 2) * cols, *v2 = V + (size_t)(r + 2) * cols;
        float *w3 = W + (size_t)(r + 3) * cols, *v3 = V + (size_t)(r + 3) * cols;
        for (int c = 0; c < cols; c += 8) {
            float32x4_t g00 = vdupq_n_f32(0.0f), g01 = vdupq_n_f32(0.0f);
            float32x4_t g10 = vdupq_n_f32(0.0f), g11 = vdupq_n_f32(0.0f);
            float32x4_t g20 = vdupq_n_f32(0.0f), g21 = vdupq_n_f32(0.0f);
            float32x4_t g30 = vdupq_n_f32(0.0f), g31 = vdupq_n_f32(0.0f);
            const float *gt = G_seq + r, *xt = X_seq + c;
            for (int t = 0; t < K; ++t, gt += rows, xt += cols) {
                float32x4_t xv0 = vld1q_f32(xt), xv1 = vld1q_f32(xt + 4);
                float32x4_t a0 = vdupq_n_f32(gt[0]), a1 = vdupq_n_f32(gt[1]);
                float32x4_t a2 = vdupq_n_f32(gt[2]), a3 = vdupq_n_f32(gt[3]);
                g00 = vfmaq_f32(g00, a0, xv0); g01 = vfmaq_f32(g01, a0, xv1);
                g10 = vfmaq_f32(g10, a1, xv0); g11 = vfmaq_f32(g11, a1, xv1);
                g20 = vfmaq_f32(g20, a2, xv0); g21 = vfmaq_f32(g21, a2, xv1);
                g30 = vfmaq_f32(g30, a3, xv0); g31 = vfmaq_f32(g31, a3, xv1);
            }
            #define DO_RMS(wp, vp, gv) do { \
                float32x4_t _g = vmaxq_f32(vminq_f32((gv), v_gmax), v_gmin); \
                float32x4_t _v = vfmaq_f32(vmulq_f32(vld1q_f32(vp), v_b2), v_1mb2, vmulq_f32(_g, _g)); \
                vst1q_f32((vp), _v); \
                float32x4_t _inv = fast_rsqrt_v4(vaddq_f32(_v, v_eps)); \
                vst1q_f32((wp), vmlsq_f32(vmulq_f32(vld1q_f32(wp), v_dec), vmulq_f32(v_lr, _g), _inv)); \
            } while (0)
            DO_RMS(w0 + c, v0 + c, g00); DO_RMS(w0 + c + 4, v0 + c + 4, g01);
            DO_RMS(w1 + c, v1 + c, g10); DO_RMS(w1 + c + 4, v1 + c + 4, g11);
            DO_RMS(w2 + c, v2 + c, g20); DO_RMS(w2 + c + 4, v2 + c + 4, g21);
            DO_RMS(w3 + c, v3 + c, g30); DO_RMS(w3 + c + 4, v3 + c + 4, g31);
            #undef DO_RMS
        }
    }
}

static inline void fused_sparse_rmsprop_f32(
    float * __restrict__ W, float * __restrict__ V,
    const float * __restrict__ G_seq, const float * __restrict__ X_seq,
    const int *idx_list, int count, int rows, int cols,
    float lr, float beta2, float eps, float decay) noexcept {
    const float32x4_t v_lr = vdupq_n_f32(lr), v_b2 = vdupq_n_f32(beta2);
    const float32x4_t v_1mb2 = vdupq_n_f32(1.0f - beta2), v_eps = vdupq_n_f32(eps);
    const float32x4_t v_dec = vdupq_n_f32(decay);
    const float32x4_t v_gmin = vdupq_n_f32(-1.5f), v_gmax = vdupq_n_f32(1.5f);

    for (int r = 0; r < rows; r += 4) {
        float *w0 = W + (size_t)(r + 0) * cols, *v0 = V + (size_t)(r + 0) * cols;
        float *w1 = W + (size_t)(r + 1) * cols, *v1 = V + (size_t)(r + 1) * cols;
        float *w2 = W + (size_t)(r + 2) * cols, *v2 = V + (size_t)(r + 2) * cols;
        float *w3 = W + (size_t)(r + 3) * cols, *v3 = V + (size_t)(r + 3) * cols;
        for (int c = 0; c < cols; c += 8) {
            float32x4_t g00 = vdupq_n_f32(0.0f), g01 = vdupq_n_f32(0.0f);
            float32x4_t g10 = vdupq_n_f32(0.0f), g11 = vdupq_n_f32(0.0f);
            float32x4_t g20 = vdupq_n_f32(0.0f), g21 = vdupq_n_f32(0.0f);
            float32x4_t g30 = vdupq_n_f32(0.0f), g31 = vdupq_n_f32(0.0f);
            for (int m = 0; m < count; ++m) {
                int t = idx_list[m];
                const float *gt = G_seq + (size_t)t * rows + r;
                const float *xt = X_seq + (size_t)t * cols + c;
                float32x4_t xv0 = vld1q_f32(xt), xv1 = vld1q_f32(xt + 4);
                float32x4_t a0 = vdupq_n_f32(gt[0]), a1 = vdupq_n_f32(gt[1]);
                float32x4_t a2 = vdupq_n_f32(gt[2]), a3 = vdupq_n_f32(gt[3]);
                g00 = vfmaq_f32(g00, a0, xv0); g01 = vfmaq_f32(g01, a0, xv1);
                g10 = vfmaq_f32(g10, a1, xv0); g11 = vfmaq_f32(g11, a1, xv1);
                g20 = vfmaq_f32(g20, a2, xv0); g21 = vfmaq_f32(g21, a2, xv1);
                g30 = vfmaq_f32(g30, a3, xv0); g31 = vfmaq_f32(g31, a3, xv1);
            }
            #define DO_RMS(wp, vp, gv) do { \
                float32x4_t _g = vmaxq_f32(vminq_f32((gv), v_gmax), v_gmin); \
                float32x4_t _v = vfmaq_f32(vmulq_f32(vld1q_f32(vp), v_b2), v_1mb2, vmulq_f32(_g, _g)); \
                vst1q_f32((vp), _v); \
                float32x4_t _inv = fast_rsqrt_v4(vaddq_f32(_v, v_eps)); \
                vst1q_f32((wp), vmlsq_f32(vmulq_f32(vld1q_f32(wp), v_dec), vmulq_f32(v_lr, _g), _inv)); \
            } while (0)
            DO_RMS(w0 + c, v0 + c, g00); DO_RMS(w0 + c + 4, v0 + c + 4, g01);
            DO_RMS(w1 + c, v1 + c, g10); DO_RMS(w1 + c + 4, v1 + c + 4, g11);
            DO_RMS(w2 + c, v2 + c, g20); DO_RMS(w2 + c + 4, v2 + c + 4, g21);
            DO_RMS(w3 + c, v3 + c, g30); DO_RMS(w3 + c + 4, v3 + c + 4, g31);
            #undef DO_RMS
        }
    }
}

static inline void row_rms_step_f32(float * __restrict__ w, float &v_scalar,
                                    const float * __restrict__ g, int n,
                                    float lr, float beta2, float eps) noexcept {
    float32x4_t sq = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t gv = vld1q_f32(g + i);
        sq = vfmaq_f32(sq, gv, gv);
    }
    float ms = vaddvq_f32(sq) / (float)n;
    v_scalar = beta2 * v_scalar + (1.0f - beta2) * ms;
    float32x4_t step = vdupq_n_f32(lr / std::sqrt(v_scalar + eps));
    for (int i = 0; i < n; i += 4)
        vst1q_f32(w + i, vmlsq_f32(vld1q_f32(w + i), step, vld1q_f32(g + i)));
}

static inline void rmsprop_vec_f32(float * __restrict__ w, float * __restrict__ v,
                                   float * __restrict__ g, int n,
                                   float lr, float beta2, float eps, float decay) noexcept {
    const float32x4_t v_lr = vdupq_n_f32(lr), v_b2 = vdupq_n_f32(beta2);
    const float32x4_t v_1mb2 = vdupq_n_f32(1.0f - beta2), v_eps = vdupq_n_f32(eps);
    const float32x4_t v_dec = vdupq_n_f32(decay);
    const float32x4_t v_gmin = vdupq_n_f32(-1.5f), v_gmax = vdupq_n_f32(1.5f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t gv = vmaxq_f32(vminq_f32(vld1q_f32(g + i), v_gmax), v_gmin);
        float32x4_t vv = vfmaq_f32(vmulq_f32(vld1q_f32(v + i), v_b2), v_1mb2, vmulq_f32(gv, gv));
        vst1q_f32(v + i, vv);
        float32x4_t inv = fast_rsqrt_v4(vaddq_f32(vv, v_eps));
        vst1q_f32(w + i, vmlsq_f32(vmulq_f32(vld1q_f32(w + i), v_dec), vmulq_f32(v_lr, gv), inv));
        vst1q_f32(g + i, v_zero);
    }
}

static inline void rmsprop_row_step_f32(float * __restrict__ w, float * __restrict__ v,
                                        const float * __restrict__ g, int n,
                                        float lr, float beta2, float eps) noexcept {
    const float32x4_t v_lr = vdupq_n_f32(lr), v_b2 = vdupq_n_f32(beta2);
    const float32x4_t v_1mb2 = vdupq_n_f32(1.0f - beta2), v_eps = vdupq_n_f32(eps);
    const float32x4_t v_gmin = vdupq_n_f32(-1.5f), v_gmax = vdupq_n_f32(1.5f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t gv = vmaxq_f32(vminq_f32(vld1q_f32(g + i), v_gmax), v_gmin);
        float32x4_t vv = vfmaq_f32(vmulq_f32(vld1q_f32(v + i), v_b2), v_1mb2, vmulq_f32(gv, gv));
        vst1q_f32(v + i, vv);
        float32x4_t inv = fast_rsqrt_v4(vaddq_f32(vv, v_eps));
        vst1q_f32(w + i, vmlsq_f32(vld1q_f32(w + i), vmulq_f32(v_lr, gv), inv));
    }
}

static inline void softmax_f32(const float *logits, float *probs, int n) noexcept {
    float32x4_t vmx = vld1q_f32(logits);
    for (int i = 4; i < n; i += 4) vmx = vmaxq_f32(vmx, vld1q_f32(logits + i));
    float mx = vmaxvq_f32(vmx);
    vmx = vdupq_n_f32(mx);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t e = fast_exp_v4(vsubq_f32(vld1q_f32(logits + i), vmx));
        vst1q_f32(probs + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    float inv = 1.0f / (vaddvq_f32(vsum) + 1e-12f);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < n; i += 4)
        vst1q_f32(probs + i, vmulq_f32(vld1q_f32(probs + i), vinv));
}
#else
static inline float dot_f32(const float *a, const float *b, int n) noexcept {
    float s = 0.0f; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s;
}
static inline void matvec_add_f32(const float *W, const float *x, const float *bias,
                                  float *y, int rows, int cols) noexcept {
    for (int r = 0; r < rows; ++r) {
        float s = bias ? bias[r] : 0.0f;
        const float *wr = W + (size_t)r * cols;
        for (int c = 0; c < cols; ++c) s += wr[c] * x[c];
        y[r] = s;
    }
}
static inline void matvec_t_acc_f32(const float *W, const float *g, float *y, int rows, int cols) noexcept {
    for (int r = 0; r < rows; ++r) {
        const float *wr = W + (size_t)r * cols;
        for (int c = 0; c < cols; ++c) y[c] += wr[c] * g[r];
    }
}
static inline void fused_sgemm_rmsprop_f32(float *W, float *V, const float *G_seq, const float *X_seq,
                                           int rows, int cols, int K, float lr, float b2, float eps, float dec) noexcept {
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            float g = 0.0f;
            for (int t = 0; t < K; ++t) g += G_seq[(size_t)t * rows + r] * X_seq[(size_t)t * cols + c];
            g = std::clamp(g, -1.5f, 1.5f);
            size_t idx = (size_t)r * cols + c;
            V[idx] = b2 * V[idx] + (1.0f - b2) * g * g;
            W[idx] = W[idx] * dec - lr * g / std::sqrt(V[idx] + eps);
        }
}
static inline void fused_sparse_rmsprop_f32(float *W, float *V, const float *G_seq, const float *X_seq,
                                            const int *idx_list, int count, int rows, int cols,
                                            float lr, float b2, float eps, float dec) noexcept {
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            float g = 0.0f;
            for (int m = 0; m < count; ++m) g += G_seq[(size_t)idx_list[m] * rows + r] * X_seq[(size_t)idx_list[m] * cols + c];
            g = std::clamp(g, -1.5f, 1.5f);
            size_t idx = (size_t)r * cols + c;
            V[idx] = b2 * V[idx] + (1.0f - b2) * g * g;
            W[idx] = W[idx] * dec - lr * g / std::sqrt(V[idx] + eps);
        }
}
static inline void row_rms_step_f32(float *w, float &v_scalar, const float *g, int n, float lr, float b2, float eps) noexcept {
    float sq = 0.0f; for (int i = 0; i < n; ++i) sq += g[i] * g[i];
    v_scalar = b2 * v_scalar + (1.0f - b2) * (sq / n);
    float step = lr / std::sqrt(v_scalar + eps);
    for (int i = 0; i < n; ++i) w[i] -= step * g[i];
}
static inline void rmsprop_vec_f32(float *w, float *v, float *g, int n, float lr, float b2, float eps, float dec) noexcept {
    for (int i = 0; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
        w[i] = w[i] * dec - lr * gi / std::sqrt(v[i] + eps);
        g[i] = 0.0f;
    }
}
static inline void rmsprop_row_step_f32(float *w, float *v, const float *g, int n, float lr, float b2, float eps) noexcept {
    for (int i = 0; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
        w[i] -= lr * gi / std::sqrt(v[i] + eps);
    }
}
static inline void softmax_f32(const float *logits, float *probs, int n) noexcept {
    float mx = logits[0]; for (int i = 1; i < n; ++i) if (logits[i] > mx) mx = logits[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) { probs[i] = std::exp(std::clamp(logits[i] - mx, -20.0f, 20.0f)); sum += probs[i]; }
    float inv = 1.0f / (sum + 1e-12f);
    for (int i = 0; i < n; ++i) probs[i] *= inv;
}
#endif

// ---------------------------------------------------------------------------
// Global probability LUTs
// ---------------------------------------------------------------------------
struct Tables {
    std::array<int16_t, 4096> stretch12;
    std::array<uint16_t, 4096> squash16;
    std::array<uint16_t, 1024> dt;
    std::array<float, 2048> meta_lr;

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
        for (int i = 0; i < 1024; ++i) dt[i] = (uint16_t)(16384 / (i + i + 3));
        for (int i = 0; i < 2048; ++i) {
            float lr = 0.016f / std::sqrt(1.0f + (float)i * 0.015f);
            meta_lr[i] = std::max(lr, 0.0022f);
        }
    }

    inline uint16_t squash(int d) const noexcept {
        if (d < -2048) return 1;
        if (d > 2047) return 65535;
        return squash16[d + 2048];
    }

    // Compact L1-resident stretch approximation.  The original 128 KiB
    // stretch16 LUT caused several random L1-thrashing lookups per bit.  Its
    // output changes slowly with p, so interpolation between adjacent 12-bit
    // logit bins is within about one output quantum while staying in 8 KiB.
    inline int16_t stretch16(uint16_t p16) const noexcept {
        return stretch12[(int)p16 >> 4];
    }

    inline int16_t stretch_prob(float p) const noexcept {
        int idx = (int)(p * 65535.0f);
        if (idx < 1) idx = 1;
        if (idx > 65534) idx = 65534;
        return stretch16((uint16_t)idx);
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
        for (int k = 1; k <= 40; ++k) { pairs.push_back({(uint8_t)k, 0}); pairs.push_back({0, (uint8_t)k}); }
        for (int n0 = 1; n0 <= 8; ++n0)
            for (int n1 = 1; n1 <= 8; ++n1)
                pairs.push_back({(uint8_t)n0, (uint8_t)n1});
        for (int k = 9; k <= 28; ++k) { pairs.push_back({(uint8_t)k, 1}); pairs.push_back({1, (uint8_t)k}); }
        for (int k = 9; k <= 22; ++k) { pairs.push_back({(uint8_t)k, 2}); pairs.push_back({2, (uint8_t)k}); }
        for (int k = 9; k <= 18; ++k) { pairs.push_back({(uint8_t)k, 3}); pairs.push_back({3, (uint8_t)k}); }
        const int extras[][2] = {
            {10, 5}, {5, 10}, {12, 4}, {4, 12}, {12, 6}, {6, 12},
            {12, 8}, {8, 12}, {12, 10}, {10, 12}, {12, 12},
            {16, 4}, {4, 16}, {16, 8}, {8, 16}, {16, 12}, {12, 16}, {16, 16},
            {24, 6}, {6, 24}, {24, 12}, {12, 24}, {24, 24},
        };
        for (auto &e : extras) if (pairs.size() < 256) pairs.push_back({(uint8_t)e[0], (uint8_t)e[1]});
        while (pairs.size() < 256) pairs.push_back({24, 24});

        auto find_closest = [&](int t0, int t1) -> uint8_t {
            for (size_t i = 0; i < pairs.size(); ++i)
                if (pairs[i].n0 == t0 && pairs[i].n1 == t1) return (uint8_t)i;
            double p_target = (t1 + 0.5) / (t0 + t1 + 1.0);
            double tot_target = (double)(t0 + t1);
            int best = 0; double best_cost = 1e18;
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
// Stage-1 Context Models (identical to pipr.cpp)
// ---------------------------------------------------------------------------
class StateMap {
public:
    explicit StateMap(int n = 256, int limit = 256) : limit_(limit), t_(n) {
        for (int i = 0; i < n; ++i) {
            uint32_t p12 = (n == 256) ? G_ST.init_p12[i] : 2048u;
            t_[i] = (p12 << 20);
        }
    }
    inline int p(int cx) noexcept { cxt_ = cx; return (int)(t_[cx] >> 20); }
    inline void update(int bit) noexcept {
        uint32_t &val = t_[cxt_];
        uint32_t n = val & 1023u;
        uint32_t pr = val >> 10;
        if ((int)n < limit_) ++n;
        int target = bit ? ((1 << 22) - 1) : 0;
        int err = target - (int)pr;
        // Exact (err * dt) >> 14 without a 64-bit multiply: err is split at
        // bit 15 so the high part shifts exactly by one and the low part fits int32.
        int dtn = (int)G_TAB.dt[n];
        int ehi = err >> 15;
        int elo = err - (ehi << 15);
        pr = (uint32_t)((int)pr + ((ehi * dtn) * 2 + ((elo * dtn) >> 14)));
        val = (pr << 10) | n;
    }
private:
    int limit_, cxt_ = 0;
    std::vector<uint32_t> t_;
};

class DirectMap {
public:
    explicit DirectMap(int n, int shift = 5) : shift_(shift), t_(n, 1u << 15) {}
    inline int p12(int cx) noexcept { cxt_ = cx; return std::clamp((int)(t_[cx] >> 4), 1, 4095); }
    inline void update(int bit) noexcept {
        uint16_t &pr = t_[cxt_];
        if (bit) pr += (uint16_t)((65535u - pr) >> shift_);
        else     pr -= (uint16_t)(pr >> shift_);
    }
private:
    int shift_, cxt_ = 0;
    std::vector<uint16_t> t_;
};

struct alignas(16) NibbleEntry { uint8_t tag; uint8_t states[15]; };
struct alignas(32) NibbleBucket { NibbleEntry way[2]; };

class NibbleHashModel {
public:
    NibbleHashModel(uint32_t log2_buckets, int sm_limit = 200)
        : mask_((1u << log2_buckets) - 1u), table_(1u << log2_buckets), sm_(256, sm_limit) {}
    inline void prefetch(uint64_t h) const noexcept { __builtin_prefetch(&table_[h & mask_], 1, 1); }
    inline void set_nibble_context(uint64_t h) noexcept {
        uint32_t idx = (uint32_t)(h & mask_);
        uint8_t tag = (uint8_t)((h >> 24) ^ (h >> 32));
        if (tag == 0) tag = 1;
        NibbleBucket &b = table_[idx];
        if (b.way[0].tag == tag) { cur_ = b.way[0].states; return; }
        if (b.way[1].tag == tag) {
            NibbleEntry tmp = b.way[1]; b.way[1] = b.way[0]; b.way[0] = tmp;
            cur_ = b.way[0].states; return;
        }
        b.way[1] = b.way[0]; b.way[0].tag = tag;
        std::memset(b.way[0].states, 0, 15);
        cur_ = b.way[0].states;
    }
    inline int predict(int nib_ctx) noexcept { st_ptr_ = &cur_[nib_ctx - 1]; return G_ST.init_p12[*st_ptr_]; }
    inline void update(int bit) noexcept { *st_ptr_ = G_ST.next[*st_ptr_][bit]; }
private:
    uint32_t mask_;
    ZeroBuf<NibbleBucket> table_;
    StateMap sm_;
    uint8_t *cur_ = nullptr, *st_ptr_ = nullptr;
};

class MatchModel {
public:
    MatchModel(const uint8_t *buf, uint32_t log2_ht8 = 21, uint32_t log2_ht4 = 19)
        : buf_(buf), mask8_((1u << log2_ht8) - 1u), mask4_((1u << log2_ht4) - 1u),
          ht8_(1u << log2_ht8), ht4_(1u << log2_ht4), sm_(64 * 2 * 8, 256) {}

    inline void on_byte(uint32_t pos) noexcept {
        if (pos < 8) { match_len_ = 0; return; }
        uint64_t w8; std::memcpy(&w8, buf_ + pos - 8, 8);
        uint32_t w4 = (uint32_t)(w8 >> 32);
        uint32_t h8 = (uint32_t)hash64(w8) & mask8_;
        uint32_t h4 = hash32(w4) & mask4_;
        if (match_len_ > 0) {
            if (buf_[match_pos_] == buf_[pos - 1]) {
                ++match_pos_;
                if (match_len_ < 4096) ++match_len_;
            } else match_len_ = 0;
        }
        if (match_len_ == 0) {
            auto try_pos = [&](uint32_t cand, int min_len) -> bool {
                if (cand < 8 || cand >= pos) return false;
                uint32_t cw4; std::memcpy(&cw4, buf_ + cand - 4, 4);
                if (cw4 != w4) return false;
                int len = 4;
                if (min_len >= 8) {
                    uint64_t cw8; std::memcpy(&cw8, buf_ + cand - 8, 8);
                    if (cw8 != w8) return false;
                    len = 8;
                    while (len < 64 && cand > (uint32_t)len &&
                           buf_[cand - 1 - len] == buf_[pos - 1 - len]) ++len;
                }
                match_pos_ = cand; match_len_ = len;
                return true;
            };
            if (!try_pos(ht8_[h8].p0, 8))
                if (!try_pos(ht8_[h8].p1, 8))
                    try_pos(ht4_[h4], 4);
        }
        ht8_[h8].p1 = ht8_[h8].p0; ht8_[h8].p0 = pos; ht4_[h4] = pos;
        expected_byte_ = (match_len_ > 0) ? buf_[match_pos_] : 0;
        active_in_byte_ = (match_len_ > 0);
    }

    inline int predict(int bit_idx) noexcept {
        if (!active_in_byte_ || match_len_ == 0) { used_sm_ = false; return 2048; }
        used_sm_ = true;
        int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
        int len_bin = (match_len_ < 63) ? match_len_ : 63;
        int cx = ((len_bin << 1) | exp_bit) * 8 + bit_idx;
        int sm_p = sm_.p(cx);
        int conf_p = exp_bit ? (4095 - (1024 / (match_len_ + 2))) : (1 + (1024 / (match_len_ + 2)));
        return (sm_p * 3 + conf_p) >> 2;
    }

    inline void update(int bit, int bit_idx) noexcept {
        if (used_sm_) {
            sm_.update(bit);
            int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
            if (bit != exp_bit) { active_in_byte_ = false; match_len_ = 0; }
        }
    }
    inline int length() const noexcept { return active_in_byte_ ? match_len_ : 0; }
private:
    struct PairPos { uint32_t p0, p1; };
    const uint8_t *buf_;
    uint32_t mask8_, mask4_;
    ZeroBuf<PairPos> ht8_;
    ZeroBuf<uint32_t> ht4_;
    StateMap sm_;
    uint32_t match_pos_ = 0;
    int match_len_ = 0;
    uint8_t expected_byte_ = 0;
    bool active_in_byte_ = false, used_sm_ = false;
};

class IndirectModel {
public:
    explicit IndirectModel(int size_log2)
        : mask_((1u << size_log2) - 1u), hist_(1u << size_log2), sm_(256, 256) {}
    inline int predict(uint32_t h) noexcept { idx_ = h & mask_; return sm_.p(hist_[idx_]); }
    inline void update(int bit) noexcept { sm_.update(bit); hist_[idx_] = G_ST.next[hist_[idx_]][bit]; }
private:
    uint32_t mask_;
    ZeroBuf<uint8_t> hist_;
    StateMap sm_;
    uint32_t idx_ = 0;
};

// ---------------------------------------------------------------------------
// ZERO-BRANCH Fast-Tree Per-c1 Semantic Neural Cache!
// Uses compact 16-dim key (the bottleneck vector or first 16 dims of h_t!)
// Builds 15-node binary prefix-sum tree once per nibble -> ZERO per-bit while-loops!
// ---------------------------------------------------------------------------
class FastTreeCache {
public:
    explicit FastTreeCache(int key_dim = 16) : D_(key_dim) {
        c1_keys_.assign((size_t)256 * SLOTS * D_, 0.0f);
        c1_vals_.assign(256 * SLOTS, 0);
        c1_count_.fill(0);
        c1_head_.fill(0);
        hn_.assign(D_, 0.0f);
    }

    inline void prefetch(uint8_t c1) const noexcept {
        __builtin_prefetch(&c1_keys_[(size_t)c1 * SLOTS * D_], 0, 1);
    }

    inline void query(uint8_t c1, const float *key) noexcept {
        float norm2 = dot_f32(key, key, D_);
        float inv_n = 1.0f / std::sqrt(norm2 + 1e-6f);
        float scale = 9.0f * inv_n;
        float qvec[32];
        for (int i = 0; i < D_; ++i) {
            hn_[i] = key[i] * inv_n;
            qvec[i] = key[i] * scale;
        }

        cur_n_ = std::min<int>(c1_count_[c1], SLOTS);
        if (cur_n_ == 0) {
            has_data_ = false;
            return;
        }
        has_data_ = true;
        if (cur_n_ == SLOTS) {
            float sc[SLOTS];
            matvec_add_f32(&c1_keys_[(size_t)c1 * SLOTS * D_], qvec, nullptr, sc, SLOTS, D_);
            softmax_f32(sc, w_, SLOTS);
            std::memcpy(cur_vals_, &c1_vals_[c1 * SLOTS], SLOTS);
        } else {
            float sc[SLOTS];
            const float *base = &c1_keys_[(size_t)c1 * SLOTS * D_];
            for (int i = 0; i < cur_n_; ++i) {
                sc[i] = dot_f32(qvec, base + (size_t)i * D_, D_);
                cur_vals_[i] = c1_vals_[c1 * SLOTS + i];
            }
            for (int i = cur_n_; i < SLOTS; ++i) sc[i] = -30.0f;
            softmax_f32(sc, w_, SLOTS);
        }

        // Build 15-node high-nibble prefix-sum tree ONCE at bit 0!
        for (int i = 0; i < 16; ++i) tree_[16 + i] = 0.008f; // smooth uniform prior
        for (int i = 0; i < cur_n_; ++i) tree_[16 + (cur_vals_[i] >> 4)] += w_[i];
        for (int node = 15; node >= 1; --node) tree_[node] = tree_[node << 1] + tree_[(node << 1) | 1];
        node_ = 1;
    }

    inline void start_low_nibble(int hi) noexcept {
        if (!has_data_) return;
        float tot = 0.0f;
        for (int i = 0; i < 16; ++i) tree_[16 + i] = 0.004f;
        for (int i = 0; i < cur_n_; ++i) {
            if ((cur_vals_[i] >> 4) == hi) {
                tree_[16 + (cur_vals_[i] & 15)] += w_[i];
                tot += w_[i];
            }
        }
        has_lo_ = (tot > 0.001f);
        if (has_lo_) {
            for (int node = 15; node >= 1; --node) tree_[node] = tree_[node << 1] + tree_[(node << 1) | 1];
        }
        node_ = 1;
    }

    inline int16_t predict_bit(int bit_idx) const noexcept {
        if (!has_data_ || (bit_idx >= 4 && !has_lo_)) return 0;
        float p1 = tree_[(node_ << 1) | 1] / tree_[node_];
        return G_TAB.stretch_prob(p1);
    }

    inline void advance_bit(int bit) noexcept {
        node_ = (node_ << 1) | bit;
    }

    inline void record_byte(uint8_t c1, uint8_t actual_byte) noexcept {
        int slot = c1_head_[c1];
        std::memcpy(&c1_keys_[((size_t)c1 * SLOTS + slot) * D_], hn_.data(), D_ * sizeof(float));
        c1_vals_[c1 * SLOTS + slot] = actual_byte;
        c1_head_[c1] = (uint8_t)((slot + 1) & (SLOTS - 1));
        if (c1_count_[c1] < SLOTS) ++c1_count_[c1];
    }

private:
    static constexpr int SLOTS = 16;
    int D_;
    std::vector<float> hn_, c1_keys_;
    std::vector<uint8_t> c1_vals_;
    std::array<uint8_t, 256> c1_count_, c1_head_;
    int cur_n_ = 0, node_ = 1;
    bool has_data_ = false, has_lo_ = false;
    uint8_t cur_vals_[SLOTS];
    float w_[SLOTS];
    float tree_[32];
};

// ---------------------------------------------------------------------------
// High-Speed NEON Online Neural Predictor
// Supports DPLR-MGU (2-gate, blazing fast!), DPLR-LSTM (3-gate), Dense LSTM
// ---------------------------------------------------------------------------
class OnlineNeuralModel {
public:
    explicit OnlineNeuralModel(const NeuralConfig &cfg)
        : cfg_(cfg), H_(cfg.hidden), R_(cfg.rank), K_(std::max<int>(1, cfg.bptt_k)),
          surp_thresh_(cfg.surp_thresh_q4 * 0.25f),
          base_lr_(cfg.lr_x1000 * 0.001f),
          cache_(16) {
        if (cfg_.arch == ARCH_NONE) return;
        Rng rng(0x123456789abcdef0ULL ^ ((uint64_t)H_ << 16) ^ ((uint64_t)R_ << 8) ^ cfg_.arch);
        float scale_h = 1.0f / std::sqrt((float)H_);
        const float v_init = 0.002f;
        bool is_mgu = (cfg_.arch == ARCH_DPLR_MGU);
        int gates = is_mgu ? 2 : 3;
        int HG = gates * H_;

        h_.assign(H_, 0.0f);
        c_.assign(H_, 0.0f);
        out_feat_.assign(H_, 0.0f);

        b_h_.assign(HG, 0.0f); vb_h_.assign(HG, v_init); gb_h_.assign(HG, 0.0f);
        for (int j = 0; j < H_; ++j) {
            float frac = (float)j / (float)std::max(1, H_ - 1);
            float T = 1.5f * std::pow(48.0f, frac);
            b_h_[j] = std::log(T - 1.0f);
        }

        E1_.resize((size_t)256 * HG);
        for (float &x : E1_) x = rng.uniform(-0.12f, 0.12f);
        vE1_.assign((size_t)256 * HG, v_init);

        if (cfg_.use_multi_emb()) {
            for (int e = 0; e < 3; ++e) {
                Em_[e].resize((size_t)256 * H_);
                for (float &x : Em_[e]) x = rng.uniform(-0.08f, 0.08f);
                vEm_[e].assign((size_t)256 * H_, v_init);
            }
        }

        if (cfg_.use_ngram_emb()) {
            Ebg_.resize((size_t)BG_SIZE * H_);
            for (float &x : Ebg_) x = rng.uniform(-0.06f, 0.06f);
            vEbg_s_.assign(BG_SIZE, v_init);

            Etg_.resize((size_t)TG_SIZE * H_);
            for (float &x : Etg_) x = rng.uniform(-0.05f, 0.05f);
            vEtg_s_.assign(TG_SIZE, v_init);
        }

        if (cfg_.arch == ARCH_DPLR_LSTM || cfg_.arch == ARCH_DPLR_MGU) {
            float scale_p = 1.0f / std::sqrt((float)H_);
            float scale_q = 1.0f / std::sqrt((float)R_);
            P_.resize((size_t)R_ * H_); vP_.assign((size_t)R_ * H_, v_init);
            for (float &x : P_) x = rng.uniform(-scale_p, scale_p);
            Q_.resize((size_t)HG * R_); vQ_.assign((size_t)HG * R_, v_init);
            for (float &x : Q_) x = rng.uniform(-scale_q, scale_q);
            diag_u_.assign(HG, 0.0f); vdiag_u_.assign(HG, v_init); gdiag_u_.assign(HG, 0.0f);
            for (float &x : diag_u_) x = rng.uniform(-0.15f, 0.15f);
            hist_p_.assign((size_t)K_ * R_, 0.0f);
            chunk_dp_.assign((size_t)K_ * R_, 0.0f);
        } else {
            W_hh_.resize((size_t)HG * H_); vW_hh_.assign((size_t)HG * H_, v_init);
            for (float &x : W_hh_) x = rng.uniform(-scale_h, scale_h);
        }

        hist_h_prev_.assign((size_t)K_ * H_, 0.0f);
        hist_c_prev_.assign((size_t)K_ * H_, 0.0f);
        hist_f_.assign((size_t)K_ * H_, 0.0f);
        hist_g_.assign((size_t)K_ * H_, 0.0f);
        hist_o_.assign((size_t)K_ * H_, 0.0f);
        hist_s_.assign((size_t)K_ * H_, 0.0f);
        hist_h_.assign((size_t)K_ * H_, 0.0f);
        chunk_dgates_.assign((size_t)K_ * HG, 0.0f);

        float scale_out = 0.06f / std::sqrt((float)H_);
        if (cfg_.arch == ARCH_LSTM_256) {
            W_out_.resize((size_t)256 * H_); vW_out_.assign((size_t)256 * H_, v_init);
            for (float &x : W_out_) x = rng.uniform(-scale_out, scale_out);
            b_out_.assign(256, 0.0f); vb_out_.assign(256, v_init); gb_out_.assign(256, 0.0f);
            hist_p256_.assign((size_t)K_ * 256, 0.0f);
            chunk_d256_.assign((size_t)K_ * 256, 0.0f);
        } else {
            W_hi_.resize((size_t)16 * H_); vW_hi_.assign((size_t)16 * H_, v_init);
            for (float &x : W_hi_) x = rng.uniform(-scale_out, scale_out);
            b_hi_.assign(16, 0.0f); vb_hi_.assign(16, v_init); gb_hi_.assign(16, 0.0f);

            W_lo_.resize((size_t)16 * 16 * H_); vW_lo_.assign((size_t)16 * 16 * H_, v_init);
            for (float &x : W_lo_) x = rng.uniform(-scale_out, scale_out);
            b_lo_.assign(16 * 16, 0.0f); vb_lo_.assign(16 * 16, v_init); gb_lo_.assign(16 * 16, 0.0f);

            hist_phi_.assign((size_t)K_ * 16, 0.0f);
            hist_plo_.assign((size_t)K_ * 16, 0.0f);
            chunk_dhi_.assign((size_t)K_ * 16, 0.0f);
            chunk_dlo_.assign((size_t)K_ * 16, 0.0f);
        }

        hist_c1_.assign(K_, 0); hist_c2_.assign(K_, 0);
        hist_c3_.assign(K_, 0); hist_c4_.assign(K_, 0);
        hist_bg_.assign(K_, 0); hist_tg_.assign(K_, 0);
        hist_target_.assign(K_, 0);
        pre_.assign(HG, 0.0f);
        dh_next_.assign(H_, 0.0f);
        dc_next_.assign(H_, 0.0f);
        dh_cur_.assign(H_, 0.0f);

#if PIPR_NEON
        if (cfg_.arch == ARCH_DPLR_MGU) {
            P16_.resize(P_.size()); f32_to_f16(P16_.data(), P_.data(), (int)P_.size());
            Q16_.resize(Q_.size()); f32_to_f16(Q16_.data(), Q_.data(), (int)Q_.size());
            diag16_.resize(diag_u_.size()); f32_to_f16(diag16_.data(), diag_u_.data(), (int)diag_u_.size());
            E1h_.resize(E1_.size()); f32_to_f16(E1h_.data(), E1_.data(), (int)E1_.size());
            if (cfg_.use_multi_emb()) {
                for (int e = 0; e < 3; ++e) {
                    Emh_[e].resize(Em_[e].size());
                    f32_to_f16(Emh_[e].data(), Em_[e].data(), (int)Em_[e].size());
                }
            }
            if (cfg_.use_ngram_emb()) {
                Ebgh_.resize(Ebg_.size()); f32_to_f16(Ebgh_.data(), Ebg_.data(), (int)Ebg_.size());
                Etgh_.resize(Etg_.size()); f32_to_f16(Etgh_.data(), Etg_.data(), (int)Etg_.size());
            }
            W_hi16_.resize(W_hi_.size()); f32_to_f16(W_hi16_.data(), W_hi_.data(), (int)W_hi_.size());
            W_lo16_.resize(W_lo_.size()); f32_to_f16(W_lo16_.data(), W_lo_.data(), (int)W_lo_.size());
        }
#endif
    }

    inline bool enabled() const noexcept { return cfg_.arch != ARCH_NONE; }

    inline void prefetch_inputs(uint8_t c1, uint8_t c2, uint8_t c3, uint8_t c4) const noexcept {
        if (cfg_.arch == ARCH_NONE) return;
        int gates = (cfg_.arch == ARCH_DPLR_MGU) ? 2 : 3;
        __builtin_prefetch(&E1_[(size_t)c1 * gates * H_], 0, 1);
        if (cfg_.use_multi_emb()) {
            __builtin_prefetch(&Em_[0][(size_t)c2 * H_], 0, 1);
            __builtin_prefetch(&Em_[1][(size_t)c3 * H_], 0, 1);
            __builtin_prefetch(&Em_[2][(size_t)c4 * H_], 0, 1);
        }
        if (cfg_.use_ngram_emb()) {
            uint16_t bg_idx = (uint16_t)(hash32((uint32_t)c1 | ((uint32_t)c2 << 8)) & (BG_SIZE - 1));
            uint16_t tg_idx = (uint16_t)(hash32((uint32_t)c1 | ((uint32_t)c2 << 8) | ((uint32_t)c3 << 16)) & (TG_SIZE - 1));
            __builtin_prefetch(&Ebg_[(size_t)bg_idx * H_], 0, 1);
            __builtin_prefetch(&Etg_[(size_t)tg_idx * H_], 0, 1);
        }
        if (cfg_.use_cache()) cache_.prefetch(c1);
    }

    inline void start_byte(uint8_t c1, uint8_t c2, uint8_t c3, uint8_t c4, ProfileTimers *prof = nullptr) noexcept {
        if (cfg_.arch == ARCH_NONE) return;
        uint64_t t0 = (prof && prof->enabled) ? now_ns() : 0;
        cur_c1_ = c1;
        int k = step_k_;
        hist_c1_[k] = c1; hist_c2_[k] = c2; hist_c3_[k] = c3; hist_c4_[k] = c4;
        uint16_t bg_idx = (uint16_t)(hash32((uint32_t)c1 | ((uint32_t)c2 << 8)) & (BG_SIZE - 1));
        uint16_t tg_idx = (uint16_t)(hash32((uint32_t)c1 | ((uint32_t)c2 << 8) | ((uint32_t)c3 << 16)) & (TG_SIZE - 1));
        hist_bg_[k] = bg_idx; hist_tg_[k] = tg_idx;

        if (cfg_.arch == ARCH_DPLR_MGU)
            forward_mgu(k, c1, c2, c3, c4, bg_idx, tg_idx);
        else
            forward_lstm(k, c1, c2, c3, c4, bg_idx, tg_idx);

        if (cfg_.arch == ARCH_LSTM_256) {
            float logits[256];
            matvec_add_f32(W_out_.data(), out_feat_.data(), b_out_.data(), logits, 256, H_);
            softmax_f32(logits, p256_, 256);
            std::memcpy(&hist_p256_[(size_t)k * 256], p256_, 256 * sizeof(float));
            for (int i = 0; i < 256; ++i) tree256_[256 + i] = p256_[i] + 1e-6f;
            for (int node = 255; node >= 1; --node)
                tree256_[node] = tree256_[node << 1] + tree256_[(node << 1) | 1];
            tree_node_ = 1;
            float mxp = 0.0f;
            for (int i = 0; i < 256; ++i) if (p256_[i] > mxp) mxp = p256_[i];
            conf_bucket_ = (mxp > 0.75f) ? 3 : ((mxp > 0.45f) ? 2 : ((mxp > 0.20f) ? 1 : 0));
        } else {
            float logits[16];
#if PIPR_NEON
            if (cfg_.arch == ARCH_DPLR_MGU)
                matvec_add_f16mix(W_hi16_.data(), xo16_, b_hi_.data(), logits, 16, H_);
            else
#endif
                matvec_add_f32(W_hi_.data(), out_feat_.data(), b_hi_.data(), logits, 16, H_);
            softmax_f32(logits, phi_, 16);
            std::memcpy(&hist_phi_[(size_t)k * 16], phi_, 16 * sizeof(float));
            for (int i = 0; i < 16; ++i) tree16_[16 + i] = phi_[i] + 1e-6f;
            for (int node = 15; node >= 1; --node)
                tree16_[node] = tree16_[node << 1] + tree16_[(node << 1) | 1];
            tree_node_ = 1;
            float mxp = 0.0f;
            for (int i = 0; i < 16; ++i) if (phi_[i] > mxp) mxp = phi_[i];
            conf_bucket_ = (mxp > 0.80f) ? 3 : ((mxp > 0.50f) ? 2 : ((mxp > 0.25f) ? 1 : 0));
        }

        uint64_t t1 = (prof && prof->enabled) ? now_ns() : 0;
        if (prof && prof->enabled) prof->ns_nn_fwd += (t1 - t0);

        if (cfg_.use_cache()) {
            // Use the compact 16-dim semantic key (bottleneck projection or first 16 dims of out_feat_)
            const float *key = (cfg_.arch == ARCH_DPLR_MGU || cfg_.arch == ARCH_DPLR_LSTM) && R_ == 16
                ? &hist_p_[(size_t)k * R_]
                : out_feat_.data();
            cache_.query(c1, key);
            if (prof && prof->enabled) prof->ns_cache_q += (now_ns() - t1);
        }
    }

    inline void start_low_nibble(int hi, ProfileTimers *prof = nullptr) noexcept {
        if (cfg_.arch == ARCH_NONE) return;
        uint64_t t0 = (prof && prof->enabled) ? now_ns() : 0;
        if (cfg_.use_cache()) cache_.start_low_nibble(hi);
        if (cfg_.arch != ARCH_LSTM_256) {
            int k = step_k_;
            float logits[16];
#if PIPR_NEON
            if (cfg_.arch == ARCH_DPLR_MGU)
                matvec_add_f16mix(&W_lo16_[(size_t)hi * 16 * H_], xo16_, &b_lo_[(size_t)hi * 16], logits, 16, H_);
            else
#endif
                matvec_add_f32(&W_lo_[(size_t)hi * 16 * H_], out_feat_.data(), &b_lo_[(size_t)hi * 16], logits, 16, H_);
            softmax_f32(logits, plo_, 16);
            std::memcpy(&hist_plo_[(size_t)k * 16], plo_, 16 * sizeof(float));
            for (int i = 0; i < 16; ++i) tree16_[16 + i] = plo_[i] + 1e-6f;
            for (int node = 15; node >= 1; --node)
                tree16_[node] = tree16_[node << 1] + tree16_[(node << 1) | 1];
            tree_node_ = 1;
        }
        if (prof && prof->enabled) prof->ns_nn_lo += (now_ns() - t0);
    }

    inline void predict_bit(int bit_idx, int16_t &d_nn, int16_t &d_cache_c1) const noexcept {
        if (cfg_.arch == ARCH_NONE) { d_nn = 0; d_cache_c1 = 0; return; }
        float p1 = (cfg_.arch == ARCH_LSTM_256)
            ? (tree256_[(tree_node_ << 1) | 1] / tree256_[tree_node_])
            : (tree16_[(tree_node_ << 1) | 1] / tree16_[tree_node_]);
        d_nn = G_TAB.stretch_prob(p1);
        d_cache_c1 = cfg_.use_cache() ? cache_.predict_bit(bit_idx) : 0;
    }

    inline void update_bit(int bit) noexcept {
        if (cfg_.arch == ARCH_NONE) return;
        tree_node_ = (tree_node_ << 1) | bit;
        if (cfg_.use_cache()) cache_.advance_bit(bit);
    }

    inline void end_byte(uint8_t actual_byte, ProfileTimers *prof = nullptr) noexcept {
        if (cfg_.arch == ARCH_NONE) return;
        if (cfg_.use_cache()) cache_.record_byte(cur_c1_, actual_byte);

        int k = step_k_;
        hist_target_[k] = actual_byte;

        float p_byte = (cfg_.arch == ARCH_LSTM_256)
            ? std::max(p256_[actual_byte], 1e-6f)
            : std::max(phi_[actual_byte >> 4] * plo_[actual_byte & 15], 1e-6f);
        float surp_bits = -fast_log2f(p_byte);
        chunk_surp_sum_ += surp_bits;
        total_surp_bits_ += surp_bits;
        ++total_bytes_;

        ++step_k_;
        if (step_k_ == K_) {
            float avg_surp = chunk_surp_sum_ / (float)K_;
            if (surp_thresh_ <= 0.0f || total_bytes_ < 16384 || avg_surp >= surp_thresh_) {
                uint64_t t0 = (prof && prof->enabled) ? now_ns() : 0;
                if (cfg_.arch == ARCH_DPLR_MGU) backward_mgu_chunk();
                else                            backward_lstm_chunk();
                if (prof && prof->enabled) prof->ns_nn_bwd += (now_ns() - t0);
                ++updates_run_;
            } else {
                ++updates_skipped_;
            }
            step_k_ = 0;
            chunk_surp_sum_ = 0.0f;
        }
    }

    inline int conf_bucket() const noexcept { return conf_bucket_; }
    double mean_nn_bpb() const noexcept { return total_bytes_ ? (total_surp_bits_ / total_bytes_) : 0.0; }
    uint64_t updates_run() const noexcept { return updates_run_; }
    uint64_t updates_skipped() const noexcept { return updates_skipped_; }

private:
    static constexpr int BG_SIZE = 1024;
    static constexpr int TG_SIZE = 2048;

    inline float current_lr() const noexcept {
        float s = 1.0f / std::sqrt(1.0f + (float)total_bytes_ * 3.0e-6f);
        return base_lr_ * std::max(s, 0.30f);
    }

#if PIPR_NEON
    // Re-materialize the fp16 inference copies after one fp32-master BPTT
    // optimizer step.  Only embedding rows/context heads touched by this chunk
    // are converted; the large untrained rows remain untouched.
    inline void sync_mgu_fp16_after_bwd(const int lo_cnt[16]) noexcept {
        if (P16_.empty()) return;
        f32_to_f16(P16_.data(), P_.data(), (int)P_.size());
        f32_to_f16(Q16_.data(), Q_.data(), (int)Q_.size());
        f32_to_f16(diag16_.data(), diag_u_.data(), (int)diag_u_.size());
        f32_to_f16(W_hi16_.data(), W_hi_.data(), (int)W_hi_.size());
        int H2 = 2 * H_;
        for (int hi = 0; hi < 16; ++hi) {
            if (!lo_cnt[hi]) continue;
            size_t off = (size_t)hi * 16 * H_;
            f32_to_f16(&W_lo16_[off], &W_lo_[off], 16 * H_);
        }
        for (int t = 0; t < K_; ++t) {
            size_t off1 = (size_t)hist_c1_[t] * H2;
            f32_to_f16(&E1h_[off1], &E1_[off1], H2);
            if (cfg_.use_multi_emb()) {
                size_t o2 = (size_t)hist_c2_[t] * H_;
                size_t o3 = (size_t)hist_c3_[t] * H_;
                size_t o4 = (size_t)hist_c4_[t] * H_;
                f32_to_f16(&Emh_[0][o2], &Em_[0][o2], H_);
                f32_to_f16(&Emh_[1][o3], &Em_[1][o3], H_);
                f32_to_f16(&Emh_[2][o4], &Em_[2][o4], H_);
            }
            if (cfg_.use_ngram_emb()) {
                size_t ob = (size_t)hist_bg_[t] * H_;
                size_t ot = (size_t)hist_tg_[t] * H_;
                f32_to_f16(&Ebgh_[ob], &Ebg_[ob], H_);
                f32_to_f16(&Etgh_[ot], &Etg_[ot], H_);
            }
        }
    }
#endif

    // -----------------------------------------------------------------------
    // ARCH_DPLR_MGU: 2-Gate Minimal Gated Unit (33% fewer FMAs, 2x fewer acts!)
    // -----------------------------------------------------------------------
    inline void forward_mgu(int k, uint8_t c1, uint8_t c2, uint8_t c3, uint8_t c4,
                            uint16_t bg_idx, uint16_t tg_idx) noexcept {
        int H2 = 2 * H_;
        std::memcpy(&hist_h_prev_[(size_t)k * H_], h_.data(), H_ * sizeof(float));

        float *pk = &hist_p_[(size_t)k * R_];
#if PIPR_NEON
        f32_to_f16(xh16_, h_.data(), H_);
        matvec_add_f16mix(P16_.data(), xh16_, nullptr, pk, R_, H_);
        f32_to_f16(xp16_, pk, R_);
        matvec_add_f16mix(Q16_.data(), xp16_, b_h_.data(), pre_.data(), H2, R_);
#else
        matvec_add_f32(P_.data(), h_.data(), nullptr, pk, R_, H_);
        matvec_add_f32(Q_.data(), pk, b_h_.data(), pre_.data(), H2, R_);
#endif

        const float *e1 = &E1_[(size_t)c1 * H2];
#if PIPR_NEON
        const float16_t *e1h = &E1h_[(size_t)c1 * H2];
        for (int g = 0; g < 2; ++g) {
            float *pg = pre_.data() + g * H_;
            const float16_t *ug = diag16_.data() + g * H_;
            const float16_t *eg = e1h + g * H_;
            for (int i = 0; i < H_; i += 4) {
                float32x4_t ev = vcvt_f32_f16(vld1_f16(eg + i));
                float32x4_t uv = vcvt_f32_f16(vld1_f16(ug + i));
                float32x4_t v = vaddq_f32(vld1q_f32(pg + i), ev);
                v = vfmaq_f32(v, uv, vld1q_f32(h_.data() + i));
                vst1q_f32(pg + i, v);
            }
        }
        if (cfg_.use_multi_emb()) {
            const float16_t *e2 = &Emh_[0][(size_t)c2 * H_];
            const float16_t *e3 = &Emh_[1][(size_t)c3 * H_];
            const float16_t *e4 = &Emh_[2][(size_t)c4 * H_];
            float *pg = pre_.data() + H_;
            for (int i = 0; i < H_; i += 4) {
                float32x4_t e2v = vcvt_f32_f16(vld1_f16(e2 + i));
                float32x4_t e3v = vcvt_f32_f16(vld1_f16(e3 + i));
                float32x4_t e4v = vcvt_f32_f16(vld1_f16(e4 + i));
                float32x4_t v = vaddq_f32(vld1q_f32(pg + i), e2v);
                v = vaddq_f32(v, vaddq_f32(e3v, e4v));
                vst1q_f32(pg + i, v);
            }
        }
        if (cfg_.use_ngram_emb()) {
            const float16_t *eb = &Ebgh_[(size_t)bg_idx * H_];
            const float16_t *et = &Etgh_[(size_t)tg_idx * H_];
            float *pg = pre_.data() + H_;
            for (int i = 0; i < H_; i += 4) {
                float32x4_t ebv = vcvt_f32_f16(vld1_f16(eb + i));
                float32x4_t etv = vcvt_f32_f16(vld1_f16(et + i));
                vst1q_f32(pg + i, vaddq_f32(vld1q_f32(pg + i), vaddq_f32(ebv, etv)));
            }
        }
        float *fk = &hist_f_[(size_t)k * H_];
        float *gk = &hist_g_[(size_t)k * H_];
        float *hk = &hist_h_[(size_t)k * H_];
        const float32x4_t ones = vdupq_n_f32(1.0f);
        for (int i = 0; i < H_; i += 4) {
            float32x4_t f = fast_sigmoid_v4(vld1q_f32(pre_.data() + i));
            float32x4_t g = fast_tanh_v4(vld1q_f32(pre_.data() + H_ + i));
            float32x4_t hnew = vfmaq_f32(vmulq_f32(f, vld1q_f32(h_.data() + i)), vsubq_f32(ones, f), g);
            vst1q_f32(fk + i, f); vst1q_f32(gk + i, g);
            vst1q_f32(h_.data() + i, hnew);
            vst1q_f32(hk + i, hnew);
            vst1q_f32(out_feat_.data() + i, hnew);
        }
        f32_to_f16(xo16_, out_feat_.data(), H_);
#else
        for (int g = 0; g < 2; ++g)
            for (int i = 0; i < H_; ++i)
                pre_[g * H_ + i] += e1[g * H_ + i] + diag_u_[g * H_ + i] * h_[i];
        if (cfg_.use_multi_emb())
            for (int i = 0; i < H_; ++i)
                pre_[H_ + i] += Em_[0][c2 * H_ + i] + Em_[1][c3 * H_ + i] + Em_[2][c4 * H_ + i];
        if (cfg_.use_ngram_emb())
            for (int i = 0; i < H_; ++i)
                pre_[H_ + i] += Ebg_[bg_idx * H_ + i] + Etg_[tg_idx * H_ + i];
        float *fk = &hist_f_[(size_t)k * H_], *gk = &hist_g_[(size_t)k * H_], *hk = &hist_h_[(size_t)k * H_];
        for (int i = 0; i < H_; ++i) {
            float f = 1.0f / (1.0f + std::exp(-std::clamp(pre_[i], -20.0f, 20.0f)));
            float g = std::tanh(std::clamp(pre_[H_ + i], -20.0f, 20.0f));
            float hnew = f * h_[i] + (1.0f - f) * g;
            fk[i] = f; gk[i] = g; h_[i] = hnew; hk[i] = hnew; out_feat_[i] = hnew;
        }
#endif
    }

    inline void backward_mgu_chunk() noexcept {
        float lr = current_lr();
        float inv_k = 1.0f / std::sqrt((float)K_);
        int H2 = 2 * H_;
        std::fill(dh_next_.begin(), dh_next_.end(), 0.0f);
        int lo_idx[16][64];
        int lo_cnt[16] = {};

        for (int t = K_ - 1; t >= 0; --t) {
            uint8_t y = hist_target_[t];
            int hi = y >> 4, lo = y & 15;
            lo_idx[hi][lo_cnt[hi]++] = t;
            std::memcpy(dh_cur_.data(), dh_next_.data(), H_ * sizeof(float));

            float *dhi = &chunk_dhi_[(size_t)t * 16];
            float *dlo = &chunk_dlo_[(size_t)t * 16];
            const float *phi = &hist_phi_[(size_t)t * 16];
            const float *plo = &hist_plo_[(size_t)t * 16];
            for (int c = 0; c < 16; ++c) {
                dhi[c] = (phi[c] - (c == hi ? 1.0f : 0.0f)) * inv_k;
                gb_hi_[c] += dhi[c];
                dlo[c] = (plo[c] - (c == lo ? 1.0f : 0.0f)) * inv_k;
                gb_lo_[hi * 16 + c] += dlo[c];
            }
            matvec_t_acc_f32(W_hi_.data(), dhi, dh_cur_.data(), 16, H_);
            matvec_t_acc_f32(&W_lo_[(size_t)hi * 16 * H_], dlo, dh_cur_.data(), 16, H_);

            const float *f = &hist_f_[(size_t)t * H_];
            const float *g = &hist_g_[(size_t)t * H_];
            const float *hp = &hist_h_prev_[(size_t)t * H_];
            float *dg_t = &chunk_dgates_[(size_t)t * H2];
            float *daf = dg_t, *dag = dg_t + H_;

#if PIPR_NEON
            const float32x4_t ones = vdupq_n_f32(1.0f);
            for (int i = 0; i < H_; i += 4) {
                float32x4_t dh = vld1q_f32(dh_cur_.data() + i);
                float32x4_t fv = vld1q_f32(f + i);
                float32x4_t gv = vld1q_f32(g + i);
                float32x4_t hpv = vld1q_f32(hp + i);
                float32x4_t df_pre = vmulq_f32(vmulq_f32(dh, vsubq_f32(hpv, gv)), vmulq_f32(fv, vsubq_f32(ones, fv)));
                float32x4_t dg_pre = vmulq_f32(vmulq_f32(dh, vsubq_f32(ones, fv)), vsubq_f32(ones, vmulq_f32(gv, gv)));
                vst1q_f32(daf + i, df_pre);
                vst1q_f32(dag + i, dg_pre);
                vst1q_f32(gb_h_.data() + i, vaddq_f32(vld1q_f32(gb_h_.data() + i), df_pre));
                vst1q_f32(gb_h_.data() + H_ + i, vaddq_f32(vld1q_f32(gb_h_.data() + H_ + i), dg_pre));
                vst1q_f32(gdiag_u_.data() + i, vfmaq_f32(vld1q_f32(gdiag_u_.data() + i), df_pre, hpv));
                vst1q_f32(gdiag_u_.data() + H_ + i, vfmaq_f32(vld1q_f32(gdiag_u_.data() + H_ + i), dg_pre, hpv));
                if (t > 0) {
                    float32x4_t dhn = vmulq_f32(dh, fv);
                    dhn = vfmaq_f32(dhn, vld1q_f32(diag_u_.data() + i), df_pre);
                    dhn = vfmaq_f32(dhn, vld1q_f32(diag_u_.data() + H_ + i), dg_pre);
                    vst1q_f32(dh_next_.data() + i, dhn);
                }
            }
#else
            for (int i = 0; i < H_; ++i) {
                float dh = dh_cur_[i];
                daf[i] = dh * (hp[i] - g[i]) * f[i] * (1.0f - f[i]);
                dag[i] = dh * (1.0f - f[i]) * (1.0f - g[i] * g[i]);
                gb_h_[i] += daf[i]; gb_h_[H_ + i] += dag[i];
                gdiag_u_[i] += daf[i] * hp[i]; gdiag_u_[H_ + i] += dag[i] * hp[i];
                if (t > 0) dh_next_[i] = dh * f[i] + diag_u_[i] * daf[i] + diag_u_[H_ + i] * dag[i];
            }
#endif
            float emb_lr = lr * 0.85f;
            uint8_t c1 = hist_c1_[t];
            rmsprop_row_step_f32(&E1_[(size_t)c1 * H2], &vE1_[(size_t)c1 * H2], dg_t, H2, emb_lr, 0.99f, 1e-4f);
            if (cfg_.use_multi_emb()) {
                rmsprop_row_step_f32(&Em_[0][(size_t)hist_c2_[t] * H_], &vEm_[0][(size_t)hist_c2_[t] * H_], dag, H_, emb_lr, 0.99f, 1e-4f);
                rmsprop_row_step_f32(&Em_[1][(size_t)hist_c3_[t] * H_], &vEm_[1][(size_t)hist_c3_[t] * H_], dag, H_, emb_lr, 0.99f, 1e-4f);
                rmsprop_row_step_f32(&Em_[2][(size_t)hist_c4_[t] * H_], &vEm_[2][(size_t)hist_c4_[t] * H_], dag, H_, emb_lr, 0.99f, 1e-4f);
            }
            if (cfg_.use_ngram_emb()) {
                uint16_t bgi = hist_bg_[t], tgi = hist_tg_[t];
                row_rms_step_f32(&Ebg_[(size_t)bgi * H_], vEbg_s_[bgi], dag, H_, emb_lr * 1.1f, 0.99f, 1e-4f);
                row_rms_step_f32(&Etg_[(size_t)tgi * H_], vEtg_s_[tgi], dag, H_, emb_lr * 1.1f, 0.99f, 1e-4f);
            }

            float *dp_t = &chunk_dp_[(size_t)t * R_];
            std::memset(dp_t, 0, R_ * sizeof(float));
            matvec_t_acc_f32(Q_.data(), dg_t, dp_t, H2, R_);
            if (t > 0) {
                matvec_t_acc_f32(P_.data(), dp_t, dh_next_.data(), R_, H_);
                // Clamp the recurrent downstream gradient at every chunked
                // recurrence step.  Without this the low-rank path can
                // geometrically amplify noise across the 16-step chunk.
#if PIPR_NEON
                const float32x4_t gmin = vdupq_n_f32(-2.0f), gmax = vdupq_n_f32(2.0f);
                for (int i = 0; i < H_; i += 4)
                    vst1q_f32(dh_next_.data() + i, vmaxq_f32(vminq_f32(vld1q_f32(dh_next_.data() + i), gmax), gmin));
#else
                for (int i = 0; i < H_; ++i) dh_next_[i] = std::clamp(dh_next_[i], -2.0f, 2.0f);
#endif
            }
        }

        const float b2 = 0.99f, eps = 1e-4f, dec = 0.99992f;
        fused_sgemm_rmsprop_f32(Q_.data(), vQ_.data(), chunk_dgates_.data(), hist_p_.data(), H2, R_, K_, lr, b2, eps, dec);
        fused_sgemm_rmsprop_f32(P_.data(), vP_.data(), chunk_dp_.data(), hist_h_prev_.data(), R_, H_, K_, lr, b2, eps, dec);
        rmsprop_vec_f32(diag_u_.data(), vdiag_u_.data(), gdiag_u_.data(), H2, lr, b2, eps, dec);
        rmsprop_vec_f32(b_h_.data(), vb_h_.data(), gb_h_.data(), H2, lr, b2, eps, 1.0f);

        float out_lr = lr * 1.4f;
        fused_sgemm_rmsprop_f32(W_hi_.data(), vW_hi_.data(), chunk_dhi_.data(), hist_h_.data(), 16, H_, K_, out_lr, b2, eps, dec);
        rmsprop_vec_f32(b_hi_.data(), vb_hi_.data(), gb_hi_.data(), 16, out_lr, b2, eps, 1.0f);
        for (int hi = 0; hi < 16; ++hi) {
            if (lo_cnt[hi] == 0) continue;
            fused_sparse_rmsprop_f32(&W_lo_[(size_t)hi * 16 * H_], &vW_lo_[(size_t)hi * 16 * H_],
                                     chunk_dlo_.data(), hist_h_.data(), lo_idx[hi], lo_cnt[hi],
                                     16, H_, out_lr, b2, eps, dec);
            rmsprop_vec_f32(&b_lo_[(size_t)hi * 16], &vb_lo_[(size_t)hi * 16],
                            &gb_lo_[(size_t)hi * 16], 16, out_lr, b2, eps, 1.0f);
        }
#if PIPR_NEON
        sync_mgu_fp16_after_bwd(lo_cnt);
#endif
    }

    // -----------------------------------------------------------------------
    // 3-Gate Coupled-LSTM (Dense or DPLR)
    // -----------------------------------------------------------------------
    inline void forward_lstm(int k, uint8_t c1, uint8_t c2, uint8_t c3, uint8_t c4,
                             uint16_t bg_idx, uint16_t tg_idx) noexcept {
        int H3 = 3 * H_;
        std::memcpy(&hist_h_prev_[(size_t)k * H_], h_.data(), H_ * sizeof(float));
        std::memcpy(&hist_c_prev_[(size_t)k * H_], c_.data(), H_ * sizeof(float));

        if (cfg_.arch == ARCH_DPLR_LSTM) {
            float *pk = &hist_p_[(size_t)k * R_];
            matvec_add_f32(P_.data(), h_.data(), nullptr, pk, R_, H_);
            matvec_add_f32(Q_.data(), pk, b_h_.data(), pre_.data(), H3, R_);
#if PIPR_NEON
            for (int g = 0; g < 3; ++g) {
                float *pg = pre_.data() + g * H_;
                const float *ug = diag_u_.data() + g * H_;
                for (int i = 0; i < H_; i += 4)
                    vst1q_f32(pg + i, vfmaq_f32(vld1q_f32(pg + i), vld1q_f32(ug + i), vld1q_f32(h_.data() + i)));
            }
#else
            for (int g = 0; g < 3; ++g)
                for (int i = 0; i < H_; ++i) pre_[g * H_ + i] += diag_u_[g * H_ + i] * h_[i];
#endif
        } else {
            matvec_add_f32(W_hh_.data(), h_.data(), b_h_.data(), pre_.data(), H3, H_);
        }

        const float *e1 = &E1_[(size_t)c1 * H3];
#if PIPR_NEON
        for (int i = 0; i < H3; i += 4)
            vst1q_f32(pre_.data() + i, vaddq_f32(vld1q_f32(pre_.data() + i), vld1q_f32(e1 + i)));
        if (cfg_.use_multi_emb()) {
            const float *e2 = &Em_[0][(size_t)c2 * H_];
            const float *e3 = &Em_[1][(size_t)c3 * H_];
            const float *e4 = &Em_[2][(size_t)c4 * H_];
            float *pg = pre_.data() + H_;
            for (int i = 0; i < H_; i += 4) {
                float32x4_t v = vaddq_f32(vld1q_f32(pg + i), vld1q_f32(e2 + i));
                v = vaddq_f32(v, vaddq_f32(vld1q_f32(e3 + i), vld1q_f32(e4 + i)));
                vst1q_f32(pg + i, v);
            }
        }
        if (cfg_.use_ngram_emb()) {
            const float *eb = &Ebg_[(size_t)bg_idx * H_];
            const float *et = &Etg_[(size_t)tg_idx * H_];
            float *pg = pre_.data() + H_;
            for (int i = 0; i < H_; i += 4)
                vst1q_f32(pg + i, vaddq_f32(vld1q_f32(pg + i), vaddq_f32(vld1q_f32(eb + i), vld1q_f32(et + i))));
        }
        float *fk = &hist_f_[(size_t)k * H_], *gk = &hist_g_[(size_t)k * H_];
        float *ok = &hist_o_[(size_t)k * H_], *sk = &hist_s_[(size_t)k * H_], *hk = &hist_h_[(size_t)k * H_];
        const float32x4_t ones = vdupq_n_f32(1.0f);
        for (int i = 0; i < H_; i += 4) {
            float32x4_t f = fast_sigmoid_v4(vld1q_f32(pre_.data() + i));
            float32x4_t g = fast_tanh_v4(vld1q_f32(pre_.data() + H_ + i));
            float32x4_t o = fast_sigmoid_v4(vld1q_f32(pre_.data() + 2 * H_ + i));
            float32x4_t cnew = vfmaq_f32(vmulq_f32(f, vld1q_f32(c_.data() + i)), vsubq_f32(ones, f), g);
            float32x4_t s = fast_tanh_v4(cnew);
            float32x4_t hnew = vmulq_f32(o, s);
            vst1q_f32(fk + i, f); vst1q_f32(gk + i, g); vst1q_f32(ok + i, o); vst1q_f32(sk + i, s);
            vst1q_f32(c_.data() + i, cnew); vst1q_f32(h_.data() + i, hnew);
            vst1q_f32(hk + i, hnew); vst1q_f32(out_feat_.data() + i, hnew);
        }
#else
        for (int i = 0; i < H3; ++i) pre_[i] += e1[i];
        if (cfg_.use_multi_emb())
            for (int i = 0; i < H_; ++i) pre_[H_ + i] += Em_[0][c2 * H_ + i] + Em_[1][c3 * H_ + i] + Em_[2][c4 * H_ + i];
        if (cfg_.use_ngram_emb())
            for (int i = 0; i < H_; ++i) pre_[H_ + i] += Ebg_[bg_idx * H_ + i] + Etg_[tg_idx * H_ + i];
        float *fk = &hist_f_[(size_t)k * H_], *gk = &hist_g_[(size_t)k * H_];
        float *ok = &hist_o_[(size_t)k * H_], *sk = &hist_s_[(size_t)k * H_], *hk = &hist_h_[(size_t)k * H_];
        for (int i = 0; i < H_; ++i) {
            float f = 1.0f / (1.0f + std::exp(-std::clamp(pre_[i], -20.0f, 20.0f)));
            float g = std::tanh(std::clamp(pre_[H_ + i], -20.0f, 20.0f));
            float o = 1.0f / (1.0f + std::exp(-std::clamp(pre_[2 * H_ + i], -20.0f, 20.0f)));
            float cnew = f * c_[i] + (1.0f - f) * g;
            float s = std::tanh(cnew);
            float hnew = o * s;
            fk[i] = f; gk[i] = g; ok[i] = o; sk[i] = s;
            c_[i] = cnew; h_[i] = hnew; hk[i] = hnew; out_feat_[i] = hnew;
        }
#endif
    }

    inline void backward_lstm_chunk() noexcept {
        float lr = current_lr();
        float inv_k = 1.0f / std::sqrt((float)K_);
        int H3 = 3 * H_;
        std::fill(dh_next_.begin(), dh_next_.end(), 0.0f);
        std::fill(dc_next_.begin(), dc_next_.end(), 0.0f);
        int lo_idx[16][64];
        int lo_cnt[16] = {};

        for (int t = K_ - 1; t >= 0; --t) {
            uint8_t y = hist_target_[t];
            std::memcpy(dh_cur_.data(), dh_next_.data(), H_ * sizeof(float));

            if (cfg_.arch == ARCH_LSTM_256) {
                float *dlog = &chunk_d256_[(size_t)t * 256];
                const float *pt = &hist_p256_[(size_t)t * 256];
                for (int c = 0; c < 256; ++c) {
                    float g = (pt[c] - (c == y ? 1.0f : 0.0f)) * inv_k;
                    dlog[c] = g; gb_out_[c] += g;
                }
                matvec_t_acc_f32(W_out_.data(), dlog, dh_cur_.data(), 256, H_);
            } else {
                int hi = y >> 4, lo = y & 15;
                lo_idx[hi][lo_cnt[hi]++] = t;
                float *dhi = &chunk_dhi_[(size_t)t * 16];
                float *dlo = &chunk_dlo_[(size_t)t * 16];
                const float *phi = &hist_phi_[(size_t)t * 16];
                const float *plo = &hist_plo_[(size_t)t * 16];
                for (int c = 0; c < 16; ++c) {
                    dhi[c] = (phi[c] - (c == hi ? 1.0f : 0.0f)) * inv_k;
                    gb_hi_[c] += dhi[c];
                    dlo[c] = (plo[c] - (c == lo ? 1.0f : 0.0f)) * inv_k;
                    gb_lo_[hi * 16 + c] += dlo[c];
                }
                matvec_t_acc_f32(W_hi_.data(), dhi, dh_cur_.data(), 16, H_);
                matvec_t_acc_f32(&W_lo_[(size_t)hi * 16 * H_], dlo, dh_cur_.data(), 16, H_);
            }

            const float *f = &hist_f_[(size_t)t * H_], *g = &hist_g_[(size_t)t * H_];
            const float *o = &hist_o_[(size_t)t * H_], *s = &hist_s_[(size_t)t * H_];
            const float *cp = &hist_c_prev_[(size_t)t * H_], *hp = &hist_h_prev_[(size_t)t * H_];
            float *dg_t = &chunk_dgates_[(size_t)t * H3];
            float *daf = dg_t, *dag = dg_t + H_, *dao = dg_t + 2 * H_;

#if PIPR_NEON
            const float32x4_t ones = vdupq_n_f32(1.0f);
            for (int i = 0; i < H_; i += 4) {
                float32x4_t dh = vld1q_f32(dh_cur_.data() + i);
                float32x4_t fv = vld1q_f32(f + i), gv = vld1q_f32(g + i);
                float32x4_t ov = vld1q_f32(o + i), sv = vld1q_f32(s + i), cpv = vld1q_f32(cp + i);
                float32x4_t do_pre = vmulq_f32(vmulq_f32(dh, sv), vmulq_f32(ov, vsubq_f32(ones, ov)));
                float32x4_t dc = vaddq_f32(vld1q_f32(dc_next_.data() + i),
                                           vmulq_f32(vmulq_f32(dh, ov), vsubq_f32(ones, vmulq_f32(sv, sv))));
                float32x4_t df_pre = vmulq_f32(vmulq_f32(dc, vsubq_f32(cpv, gv)), vmulq_f32(fv, vsubq_f32(ones, fv)));
                float32x4_t dg_pre = vmulq_f32(vmulq_f32(dc, vsubq_f32(ones, fv)), vsubq_f32(ones, vmulq_f32(gv, gv)));
                vst1q_f32(daf + i, df_pre); vst1q_f32(dag + i, dg_pre); vst1q_f32(dao + i, do_pre);
                vst1q_f32(dc_next_.data() + i, vmulq_f32(dc, fv));
                vst1q_f32(gb_h_.data() + i, vaddq_f32(vld1q_f32(gb_h_.data() + i), df_pre));
                vst1q_f32(gb_h_.data() + H_ + i, vaddq_f32(vld1q_f32(gb_h_.data() + H_ + i), dg_pre));
                vst1q_f32(gb_h_.data() + 2 * H_ + i, vaddq_f32(vld1q_f32(gb_h_.data() + 2 * H_ + i), do_pre));
            }
#else
            for (int i = 0; i < H_; ++i) {
                float dh = dh_cur_[i];
                float do_pre = dh * s[i] * o[i] * (1.0f - o[i]);
                float dc = dc_next_[i] + dh * o[i] * (1.0f - s[i] * s[i]);
                daf[i] = dc * (cp[i] - g[i]) * f[i] * (1.0f - f[i]);
                dag[i] = dc * (1.0f - f[i]) * (1.0f - g[i] * g[i]);
                dao[i] = do_pre; dc_next_[i] = dc * f[i];
                gb_h_[i] += daf[i]; gb_h_[H_ + i] += dag[i]; gb_h_[2 * H_ + i] += dao[i];
            }
#endif
            float emb_lr = lr * 0.85f;
            uint8_t c1 = hist_c1_[t];
            rmsprop_row_step_f32(&E1_[(size_t)c1 * H3], &vE1_[(size_t)c1 * H3], dg_t, H3, emb_lr, 0.99f, 1e-4f);
            if (cfg_.use_multi_emb()) {
                rmsprop_row_step_f32(&Em_[0][(size_t)hist_c2_[t] * H_], &vEm_[0][(size_t)hist_c2_[t] * H_], dag, H_, emb_lr, 0.99f, 1e-4f);
                rmsprop_row_step_f32(&Em_[1][(size_t)hist_c3_[t] * H_], &vEm_[1][(size_t)hist_c3_[t] * H_], dag, H_, emb_lr, 0.99f, 1e-4f);
                rmsprop_row_step_f32(&Em_[2][(size_t)hist_c4_[t] * H_], &vEm_[2][(size_t)hist_c4_[t] * H_], dag, H_, emb_lr, 0.99f, 1e-4f);
            }
            if (cfg_.use_ngram_emb()) {
                uint16_t bgi = hist_bg_[t], tgi = hist_tg_[t];
                row_rms_step_f32(&Ebg_[(size_t)bgi * H_], vEbg_s_[bgi], dag, H_, emb_lr * 1.1f, 0.99f, 1e-4f);
                row_rms_step_f32(&Etg_[(size_t)tgi * H_], vEtg_s_[tgi], dag, H_, emb_lr * 1.1f, 0.99f, 1e-4f);
            }

            if (cfg_.arch == ARCH_DPLR_LSTM) {
                for (int gg = 0; gg < 3; ++gg)
                    for (int i = 0; i < H_; ++i) gdiag_u_[gg * H_ + i] += dg_t[gg * H_ + i] * hp[i];
                float *dp_t = &chunk_dp_[(size_t)t * R_];
                std::memset(dp_t, 0, R_ * sizeof(float));
                matvec_t_acc_f32(Q_.data(), dg_t, dp_t, H3, R_);
                if (t > 0) {
                    for (int i = 0; i < H_; ++i)
                        dh_next_[i] = diag_u_[i] * daf[i] + diag_u_[H_ + i] * dag[i] + diag_u_[2 * H_ + i] * dao[i];
                    matvec_t_acc_f32(P_.data(), dp_t, dh_next_.data(), R_, H_);
                }
            } else if (t > 0) {
                std::fill(dh_next_.begin(), dh_next_.end(), 0.0f);
                matvec_t_acc_f32(W_hh_.data(), dg_t, dh_next_.data(), H3, H_);
            }
        }

        const float b2 = 0.99f, eps = 1e-4f, dec = 0.99992f;
        if (cfg_.arch == ARCH_DPLR_LSTM) {
            fused_sgemm_rmsprop_f32(Q_.data(), vQ_.data(), chunk_dgates_.data(), hist_p_.data(), H3, R_, K_, lr, b2, eps, dec);
            fused_sgemm_rmsprop_f32(P_.data(), vP_.data(), chunk_dp_.data(), hist_h_prev_.data(), R_, H_, K_, lr, b2, eps, dec);
            rmsprop_vec_f32(diag_u_.data(), vdiag_u_.data(), gdiag_u_.data(), H3, lr, b2, eps, dec);
        } else {
            fused_sgemm_rmsprop_f32(W_hh_.data(), vW_hh_.data(), chunk_dgates_.data(), hist_h_prev_.data(), H3, H_, K_, lr, b2, eps, dec);
        }
        rmsprop_vec_f32(b_h_.data(), vb_h_.data(), gb_h_.data(), H3, lr, b2, eps, 1.0f);

        float out_lr = lr * 1.4f;
        if (cfg_.arch == ARCH_LSTM_256) {
            fused_sgemm_rmsprop_f32(W_out_.data(), vW_out_.data(), chunk_d256_.data(), hist_h_.data(), 256, H_, K_, out_lr, b2, eps, dec);
            rmsprop_vec_f32(b_out_.data(), vb_out_.data(), gb_out_.data(), 256, out_lr, b2, eps, 1.0f);
        } else {
            fused_sgemm_rmsprop_f32(W_hi_.data(), vW_hi_.data(), chunk_dhi_.data(), hist_h_.data(), 16, H_, K_, out_lr, b2, eps, dec);
            rmsprop_vec_f32(b_hi_.data(), vb_hi_.data(), gb_hi_.data(), 16, out_lr, b2, eps, 1.0f);
            for (int hi = 0; hi < 16; ++hi) {
                if (lo_cnt[hi] == 0) continue;
                fused_sparse_rmsprop_f32(&W_lo_[(size_t)hi * 16 * H_], &vW_lo_[(size_t)hi * 16 * H_],
                                         chunk_dlo_.data(), hist_h_.data(), lo_idx[hi], lo_cnt[hi],
                                         16, H_, out_lr, b2, eps, dec);
                rmsprop_vec_f32(&b_lo_[(size_t)hi * 16], &vb_lo_[(size_t)hi * 16],
                                &gb_lo_[(size_t)hi * 16], 16, out_lr, b2, eps, 1.0f);
            }
        }
    }

    NeuralConfig cfg_;
    int H_, R_, K_;
    float surp_thresh_, base_lr_;
    FastTreeCache cache_;

    std::vector<float> h_, c_, out_feat_;
    uint8_t cur_c1_ = 0;
    int step_k_ = 0, conf_bucket_ = 0;
    float chunk_surp_sum_ = 0.0f;
    double total_surp_bits_ = 0.0;
    uint64_t total_bytes_ = 0, updates_run_ = 0, updates_skipped_ = 0;

    std::vector<float> W_hh_, vW_hh_, b_h_, vb_h_, gb_h_;
    std::vector<float> P_, vP_, Q_, vQ_, diag_u_, vdiag_u_, gdiag_u_;
    std::vector<float> E1_, vE1_, Em_[3], vEm_[3];
    std::vector<float> Ebg_, vEbg_s_, Etg_, vEtg_s_;
#if PIPR_NEON
    std::vector<float16_t> P16_, Q16_, diag16_, E1h_, Emh_[3], Ebgh_, Etgh_;
    std::vector<float16_t> W_hi16_, W_lo16_;
    float16_t xh16_[128], xp16_[32], xo16_[128];
#endif

    std::vector<float> W_out_, vW_out_, b_out_, vb_out_, gb_out_;
    std::vector<float> W_hi_, vW_hi_, b_hi_, vb_hi_, gb_hi_;
    std::vector<float> W_lo_, vW_lo_, b_lo_, vb_lo_, gb_lo_;

    std::vector<float> hist_h_prev_, hist_c_prev_, hist_f_, hist_g_, hist_o_, hist_s_, hist_h_, hist_p_;
    std::vector<float> hist_p256_, hist_phi_, hist_plo_;
    std::vector<float> chunk_dgates_, chunk_dp_, chunk_d256_, chunk_dhi_, chunk_dlo_;
    std::vector<uint8_t> hist_c1_, hist_c2_, hist_c3_, hist_c4_, hist_target_;
    std::vector<uint16_t> hist_bg_, hist_tg_;

    float p256_[256], tree256_[512];
    float phi_[16], plo_[16], tree16_[32];
    int tree_node_ = 1;
    std::vector<float> pre_, dh_next_, dc_next_, dh_cur_;
};

// ---------------------------------------------------------------------------
// NEON Stage-1 Logistic Mixer (Templated on M = 16 or 24)
// ---------------------------------------------------------------------------
template <int M>
class MixerN {
public:
    MixerN(int num_contexts, int lr_shift = 7, int init_w = 128)
        : lr_shift_(lr_shift), weights_(num_contexts * M, (int16_t)init_w) {}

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
        for (int i = 0; i < M; ++i) sum += (int32_t)inputs[i] * (int32_t)w[i];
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
            vst1q_s16(w + k, vqaddq_s16(wv, vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi))));
        }
#else
        for (int i = 0; i < M; ++i) {
            int32_t delta = ((int32_t)inputs[i] * err) >> 10;
            w[i] = (int16_t)std::clamp<int32_t>((int32_t)w[i] + delta, -32768, 32767);
        }
#endif
    }

    inline void set_init_weights(const int16_t *w_init) {
        size_t n = weights_.size() / M;
        for (size_t c = 0; c < n; ++c)
            std::memcpy(&weights_[c * M], w_init, M * sizeof(int16_t));
    }

private:
    int lr_shift_, cxt_ = 0;
    uint16_t last_p16_ = 32768;
    std::vector<int16_t> weights_;
};

// ---------------------------------------------------------------------------
// Exact FP32 NEON Stage-2 Meta-Mixer (LUT-based per-context adaptive LR)
// ---------------------------------------------------------------------------
class MetaMixerF32 {
public:
    MetaMixerF32(int num_contexts, const float init_w[8])
        : w_(num_contexts * 8), cnt_(num_contexts, 0) {
        for (int c = 0; c < num_contexts; ++c)
            std::memcpy(&w_[c * 8], init_w, 8 * sizeof(float));
    }

    inline int predict(int cx, const float x[8]) noexcept {
        cxt_ = cx;
        const float *wc = &w_[cx * 8];
#if PIPR_NEON
        float32x4_t s0 = vmulq_f32(vld1q_f32(wc), vld1q_f32(x));
        float32x4_t s1 = vmulq_f32(vld1q_f32(wc + 4), vld1q_f32(x + 4));
        float d_nat = vaddvq_f32(vaddq_f32(s0, s1));
#else
        float d_nat = 0.0f;
        for (int i = 0; i < 8; ++i) d_nat += wc[i] * x[i];
#endif
        int d = (int)(d_nat * 256.0f + (d_nat >= 0.0f ? 0.5f : -0.5f));
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        last_p_ = (float)G_TAB.squash(d) * (1.0f / 65536.0f);
        return d;
    }

    inline void update(int bit, const float x[8]) noexcept {
        uint16_t c = cnt_[cxt_];
        if (c < 2047) cnt_[cxt_] = c + 1;
        float step = ((float)bit - last_p_) * G_TAB.meta_lr[c];
        float *wc = &w_[cxt_ * 8];
#if PIPR_NEON
        float32x4_t vs = vdupq_n_f32(step);
        float32x4_t lo = vdupq_n_f32(-4.0f), hi = vdupq_n_f32(4.0f);
        float32x4_t w0 = vfmaq_f32(vld1q_f32(wc), vs, vld1q_f32(x));
        float32x4_t w1 = vfmaq_f32(vld1q_f32(wc + 4), vs, vld1q_f32(x + 4));
        vst1q_f32(wc, vmaxq_f32(vminq_f32(w0, hi), lo));
        vst1q_f32(wc + 4, vmaxq_f32(vminq_f32(w1, hi), lo));
#else
        for (int i = 0; i < 8; ++i) wc[i] = std::clamp(wc[i] + step * x[i], -4.0f, 4.0f);
#endif
    }

private:
    float last_p_ = 0.5f;
    int cxt_ = 0;
    std::vector<float> w_;
    std::vector<uint16_t> cnt_;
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
        int bin = x >> 7, wt = x & 127;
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
    int rate_, idx_ = 0;
    std::vector<uint32_t> t_;
};

// ---------------------------------------------------------------------------
// 32-bit Bit-Exact Range Coder
// ---------------------------------------------------------------------------
class RangeEncoder {
public:
    explicit RangeEncoder(std::vector<uint8_t> &out) : out_(out) {}
    inline void encode(int bit, uint16_t p16) noexcept {
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        if (bit) x2_ = xmid; else x1_ = xmid + 1;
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
    uint32_t x1_ = 0, x2_ = 0xFFFFFFFFu;
};

class RangeDecoder {
public:
    RangeDecoder(const uint8_t *data, size_t len) : data_(data), len_(len) {
        for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | read_byte();
    }
    inline int decode(uint16_t p16) noexcept {
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        int bit = (x_ <= xmid) ? 1 : 0;
        if (bit) x2_ = xmid; else x1_ = xmid + 1;
        while (((x1_ ^ x2_) & 0xFF000000u) == 0u) {
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xFFu;
            x_ = (x_ << 8) | read_byte();
        }
        return bit;
    }
private:
    inline uint8_t read_byte() noexcept { return (pos_ < len_) ? data_[pos_++] : 0; }
    const uint8_t *data_;
    size_t len_, pos_ = 0;
    uint32_t x1_ = 0, x2_ = 0xFFFFFFFFu, x_ = 0;
};

// ---------------------------------------------------------------------------
// Complete Context-Mixing + Online Neural + 2-Stage FP32 Meta-Mixer Predictor
// ---------------------------------------------------------------------------
static constexpr int NUM_STAGE1 = 24;
static constexpr float META_INIT_W[8] = {0.32f, 0.32f, 0.18f, 0.18f, 0.0f, 0.0f, 0.0f, 0.0f};

class Predictor {
public:
    Predictor(const uint8_t *buf, int level, const NeuralConfig &ncfg, ProfileTimers *prof = nullptr)
        : buf_(buf), ncfg_(ncfg), prof_(prof),
          o0_(256, 5), o1_(256 * 256, 6),
          o2_(17 + level, 200), o3_(18 + level, 200),
          o4_(19 + level, 200), o6_(19 + level, 200),
          o8_(19 + level, 200), o12_(18 + level, 200),
          word0_(18 + level, 200), word1_(18 + level, 200), word2_(17 + level, 200),
          sp13_(17 + level, 200), sp24_(17 + level, 200), rec0_(17 + level, 200),
          match_(buf, 20 + level, 18 + level),
          icm_(19),
          nn_(ncfg),
          apm_nn_(16 * 8, 6),
          apm_dis_(16 * 8, 6),
          mix0_(256 * 8, 7, 128),
          mix1_(8 * 256, 7, 128),
          mix2_(64 * 16, 7, 128),
          mix3_(16 * 16 * 8, 7, 128),
          mix0_16_(256 * 8, 7, 128),
          mix1_16_(8 * 256, 7, 128),
          mix2_16_(64 * 16, 7, 128),
          meta0_(8 * 4 * 8, META_INIT_W),
          meta1_(16 * 8, META_INIT_W),
          meta2_(256, META_INIT_W),
          apm0_(256 * 16, 7),
          apm1_(256 * 8, 7)
    {
        prev_line_.fill(0); prev_line2_.fill(0); cur_line_.fill(0);

        int16_t w1_init[NUM_STAGE1];
        for (int i = 0; i < 16; ++i) w1_init[i] = 128;
        for (int i = 16; i < NUM_STAGE1; ++i) w1_init[i] = 0;
        mix0_.set_init_weights(w1_init);
        mix1_.set_init_weights(w1_init);
        mix2_.set_init_weights(w1_init);
        mix3_.set_init_weights(w1_init);
    }

    inline void start_byte(uint32_t pos) noexcept {
        uint64_t t0 = (prof_ && prof_->enabled) ? now_ns() : 0;
        pos_ = pos;
        c1_ = (pos >= 1) ? buf_[pos - 1] : 0;
        c2_ = (pos >= 2) ? buf_[pos - 2] : 0;
        c3_ = (pos >= 3) ? buf_[pos - 3] : 0;
        c4_ = (pos >= 4) ? buf_[pos - 4] : 0;
        c5_ = (pos >= 5) ? buf_[pos - 5] : 0;
        c6_ = (pos >= 6) ? buf_[pos - 6] : 0;

        // Prefetch neural embeddings immediately!
        nn_.prefetch_inputs(c1_, c2_, c3_, c4_);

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
                    w2_ = w1_; w1_ = w0_;
                    w0_ = 0xcbf29ce484222325ULL;
                    wlen_ = 0;
                }
                sep_ = ch;
            }
            if (ch == '\n') {
                prev_line2_ = prev_line_; prev_line_ = cur_line_;
                cur_line_.fill(0); col_ = 0;
            } else {
                if (col_ < 512) cur_line_[col_] = ch;
                if (col_ < 1023) ++col_;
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
            uint32_t hi4; std::memcpy(&hi4, buf_ + pos - 12, 4);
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

        o2_.prefetch(bh_[0]); o3_.prefetch(bh_[1]); o4_.prefetch(bh_[2]);
        o6_.prefetch(bh_[3]); o8_.prefetch(bh_[4]); o12_.prefetch(bh_[5]);
        word0_.prefetch(bh_[6]); word1_.prefetch(bh_[7]); word2_.prefetch(bh_[8]);
        sp13_.prefetch(bh_[9]); sp24_.prefetch(bh_[10]); rec0_.prefetch(bh_[11]);

        if (prof_ && prof_->enabled) prof_->ns_ctx_start += (now_ns() - t0);

        nn_.start_byte(c1_, c2_, c3_, c4_, prof_);

        c0_ = 1;
        c1_class_ = byte_class(c1_);
        c2_class_ = byte_class(c2_);
    }

    __attribute__((always_inline)) inline uint16_t predict_bit(int bit_idx) noexcept {
        uint64_t t0 = (prof_ && prof_->enabled) ? now_ns() : 0;
        int nib_ctx;
        if (bit_idx == 0) {
            o2_.set_nibble_context(bh_[0]); o3_.set_nibble_context(bh_[1]);
            o4_.set_nibble_context(bh_[2]); o6_.set_nibble_context(bh_[3]);
            o8_.set_nibble_context(bh_[4]); o12_.set_nibble_context(bh_[5]);
            word0_.set_nibble_context(bh_[6]); word1_.set_nibble_context(bh_[7]);
            word2_.set_nibble_context(bh_[8]); sp13_.set_nibble_context(bh_[9]);
            sp24_.set_nibble_context(bh_[10]); rec0_.set_nibble_context(bh_[11]);
            nib_ctx = 1;
        } else if (bit_idx == 4) {
            uint64_t hn = (uint64_t)c0_ * 0x9e3779b97f4a7c15ULL;
            o2_.prefetch(bh_[0] ^ hn); o3_.prefetch(bh_[1] ^ hn); o4_.prefetch(bh_[2] ^ hn);
            o6_.prefetch(bh_[3] ^ hn); o8_.prefetch(bh_[4] ^ hn); o12_.prefetch(bh_[5] ^ hn);
            word0_.prefetch(bh_[6] ^ hn); word1_.prefetch(bh_[7] ^ hn); word2_.prefetch(bh_[8] ^ hn);
            sp13_.prefetch(bh_[9] ^ hn); sp24_.prefetch(bh_[10] ^ hn); rec0_.prefetch(bh_[11] ^ hn);

            nn_.start_low_nibble(c0_ & 15, prof_);

            o2_.set_nibble_context(bh_[0] ^ hn); o3_.set_nibble_context(bh_[1] ^ hn);
            o4_.set_nibble_context(bh_[2] ^ hn); o6_.set_nibble_context(bh_[3] ^ hn);
            o8_.set_nibble_context(bh_[4] ^ hn); o12_.set_nibble_context(bh_[5] ^ hn);
            word0_.set_nibble_context(bh_[6] ^ hn); word1_.set_nibble_context(bh_[7] ^ hn);
            word2_.set_nibble_context(bh_[8] ^ hn); sp13_.set_nibble_context(bh_[9] ^ hn);
            sp24_.set_nibble_context(bh_[10] ^ hn); rec0_.set_nibble_context(bh_[11] ^ hn);
            nib_ctx = 1;
        } else {
            nib_ctx = (bit_idx < 4) ? c0_ : (c0_ - ((c0_ >> (bit_idx - 4)) << (bit_idx - 4)) + (1 << (bit_idx - 4)));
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

        uint64_t t1 = (prof_ && prof_->enabled) ? now_ns() : 0;
        if (prof_ && prof_->enabled) prof_->ns_bit_ctx += (t1 - t0);

        int16_t d_nn = 0, d_nn_cal = 0, d_cache_c1 = 0;
        if (nn_.enabled()) {
            nn_.predict_bit(bit_idx, d_nn, d_cache_c1);
            uint16_t p_nn_cal = apm_nn_.p(d_nn, (c1_class_ << 3) | bit_idx);
            d_nn_cal = G_TAB.stretch16(p_nn_cal);
        }

        int ml = match_.length();
        int mb = (ml == 0) ? 0 : (ml < 6 ? 1 : (ml < 10 ? 2 : (ml < 16 ? 3 : (ml < 32 ? 4 : (ml < 64 ? 5 : (ml < 128 ? 6 : 7))))));

        in_[16] = d_nn_cal;
        in_[17] = d_nn;
        in_[18] = d_cache_c1;
        in_[19] = (ml == 0) ? d_nn_cal : 0;
        in_[20] = (ml == 0) ? d_cache_c1 : 0;
        in_[21] = 0; in_[22] = 0; in_[23] = 0;

        int col_b = (col_ < 64) ? col_ : 63;
        int d0, d1, d2;
        if (ncfg_.use_s1_fast16()) {
            d0 = mix0_16_.predict((c1_ << 3) | bit_idx, in_);
            d1 = mix1_16_.predict((mb << 8) | c0_, in_);
            d2 = mix2_16_.predict((col_b << 4) | c1_class_, in_);
        } else {
            d0 = mix0_.predict((c1_ << 3) | bit_idx, in_);
            d1 = mix1_.predict((mb << 8) | c0_, in_);
            d2 = mix2_.predict((col_b << 4) | c1_class_, in_);
        }

        int d_mix;
        if (ncfg_.use_meta_mixer()) {
            int d3 = mix3_.predict((c2_class_ << 7) | (c1_class_ << 3) | bit_idx, in_);
            constexpr float INV256 = 1.0f / 256.0f;
            meta_in_[0] = (float)d0 * INV256;
            meta_in_[1] = (float)d1 * INV256;
            meta_in_[2] = (float)d2 * INV256;
            meta_in_[3] = (float)d3 * INV256;
            meta_in_[4] = (float)d_nn_cal * INV256;
            meta_in_[5] = (float)d_nn * INV256;
            meta_in_[6] = (float)d_cache_c1 * INV256;
            meta_in_[7] = 1.0f;

            int dm0 = meta0_.predict((mb << 5) | (nn_.conf_bucket() << 3) | bit_idx, meta_in_);
            int dm1 = meta1_.predict((c1_class_ << 3) | bit_idx, meta_in_);
            int dm2 = meta2_.predict(c0_ & 255, meta_in_);
            d_mix = (dm0 * 3 + dm1 * 2 + dm2 * 2) / 7;
        } else {
            d_mix = (d0 * 2 + d1 * 2 + d2) / 5;
        }

        uint16_t p_mix = G_TAB.squash(d_mix);
        uint16_t p_a0 = apm0_.p(d_mix, (c1_ << 4) | (nib_ctx & 15));
        int d_a0 = G_TAB.stretch16(p_a0);
        uint16_t p_a1 = apm1_.p((d_mix + d_a0) >> 1, (c0_ << 3) | mb);

        uint32_t p_final;
        if (ncfg_.use_disagreement_apm()) {
            // Calibrate by pure-CM versus neural disagreement, not just by the
            // already-mixed logit.  This is deliberately a small optional APM:
            // the experiment is cheap to evaluate and fully deterministic.
            int d_cm = (d0 * 2 + d1 * 2 + d2) / 5;
            int ddif = (int)d_nn - d_cm;
            int adif = ddif < 0 ? -ddif : ddif;
            int mag = (adif < 128) ? 0 : (adif < 256 ? 1 : (adif < 512 ? 2 : (adif < 1024 ? 3 : 4)));
            int sgnconf = ((d_nn >= 0) != (d_cm >= 0)) ? 1 : 0;
            dis_cx_ = ((((sgnconf << 3) | mag) << 3) | bit_idx) & 127;
            uint16_t p_dis = apm_dis_.p(d_mix, dis_cx_);
            p_final = ((uint32_t)p_mix + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 2u + (uint32_t)p_dis * 2u) / 7u;
        } else {
            p_final = ((uint32_t)p_mix + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 3u) / 6u;
        }
        if (prof_ && prof_->enabled) prof_->ns_bit_mix += (now_ns() - t1);
        return (uint16_t)std::clamp<uint32_t>(p_final, 1, 65535);
    }

    __attribute__((always_inline)) inline void update_bit(int bit, int bit_idx) noexcept {
        uint64_t t0 = (prof_ && prof_->enabled) ? now_ns() : 0;
        o0_.update(bit); o1_.update(bit);
        o2_.update(bit); o3_.update(bit); o4_.update(bit);
        o6_.update(bit); o8_.update(bit); o12_.update(bit);
        word0_.update(bit); word1_.update(bit); word2_.update(bit);
        sp13_.update(bit); sp24_.update(bit); rec0_.update(bit);
        match_.update(bit, bit_idx);
        icm_.update(bit);
        uint64_t t1 = (prof_ && prof_->enabled) ? now_ns() : 0;
        if (prof_ && prof_->enabled) prof_->ns_bit_ctx += (t1 - t0);

        if (nn_.enabled()) {
            nn_.update_bit(bit);
            apm_nn_.update(bit);
        }

        if (ncfg_.use_s1_fast16()) {
            mix0_16_.update(bit, in_);
            mix1_16_.update(bit, in_);
            mix2_16_.update(bit, in_);
        } else {
            mix0_.update(bit, in_);
            mix1_.update(bit, in_);
            mix2_.update(bit, in_);
        }
        if (ncfg_.use_meta_mixer()) {
            mix3_.update(bit, in_);
            meta0_.update(bit, meta_in_);
            meta1_.update(bit, meta_in_);
            meta2_.update(bit, meta_in_);
        }
        apm0_.update(bit);
        apm1_.update(bit);
        if (ncfg_.use_disagreement_apm()) apm_dis_.update(bit);
        if (prof_ && prof_->enabled) prof_->ns_bit_mix += (now_ns() - t1);

        c0_ = (c0_ << 1) | bit;
    }

    inline void end_byte(uint8_t actual_byte) noexcept {
        nn_.end_byte(actual_byte, prof_);
    }

    const OnlineNeuralModel &nn() const noexcept { return nn_; }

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
        if (c < 192) return 13;
        if (c < 224) return 14;
        return 15;
    }

    const uint8_t *buf_;
    NeuralConfig ncfg_;
    ProfileTimers *prof_;
    uint32_t pos_ = 0;
    uint8_t c1_ = 0, c2_ = 0, c3_ = 0, c4_ = 0, c5_ = 0, c6_ = 0;
    int c0_ = 1, c1_class_ = 0, c2_class_ = 0;
    int dis_cx_ = 0;

    uint64_t w0_ = 0xcbf29ce484222325ULL, w1_ = 0, w2_ = 0;
    int wlen_ = 0;
    uint8_t sep_ = 0;

    std::array<uint8_t, 512> prev_line_, prev_line2_, cur_line_;
    int col_ = 0;
    uint64_t bh_[12];

    alignas(16) int16_t in_[NUM_STAGE1];
    alignas(16) float meta_in_[8];

    DirectMap o0_, o1_;
    NibbleHashModel o2_, o3_, o4_, o6_, o8_, o12_;
    NibbleHashModel word0_, word1_, word2_;
    NibbleHashModel sp13_, sp24_, rec0_;
    MatchModel match_;
    IndirectModel icm_;
    OnlineNeuralModel nn_;
    APM apm_nn_;
    APM apm_dis_;

    MixerN<NUM_STAGE1> mix0_, mix1_, mix2_, mix3_;
    MixerN<16> mix0_16_, mix1_16_, mix2_16_;
    MetaMixerF32 meta0_, meta1_, meta2_;
    APM apm0_, apm1_;
};

// ---------------------------------------------------------------------------
// Block-level encode / decode
// ---------------------------------------------------------------------------
struct BlockStats {
    double nn_bpb = 0.0;
    uint64_t upd_run = 0;
    uint64_t upd_skip = 0;
    ProfileTimers prof;
};

static std::vector<uint8_t> compress_block(const uint8_t *in, uint32_t len, int level,
                                           const NeuralConfig &ncfg, bool do_profile, BlockStats *stats = nullptr) {
    std::vector<uint8_t> out;
    out.reserve(len / 4 + 64);
    ProfileTimers prof;
    prof.enabled = do_profile;
    Predictor pred(in, level, ncfg, do_profile ? &prof : nullptr);
    RangeEncoder enc(out);
    for (uint32_t pos = 0; pos < len; ++pos) {
        pred.start_byte(pos);
        uint8_t b = in[pos];
        #pragma clang loop unroll_count(8)
        for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
            int bit = (b >> (7 - bit_idx)) & 1;
            uint16_t p = pred.predict_bit(bit_idx);
            enc.encode(bit, p);
            pred.update_bit(bit, bit_idx);
        }
        pred.end_byte(b);
    }
    enc.finish();
    if (stats) {
        stats->nn_bpb = pred.nn().mean_nn_bpb();
        stats->upd_run = pred.nn().updates_run();
        stats->upd_skip = pred.nn().updates_skipped();
        stats->prof = prof;
    }
    return out;
}

static void decompress_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len,
                             int level, const NeuralConfig &ncfg) {
    Predictor pred(out, level, ncfg, nullptr);
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        pred.start_byte(pos);
        uint8_t b = 0;
        #pragma clang loop unroll_count(8)
        for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
            uint16_t p = pred.predict_bit(bit_idx);
            int bit = dec.decode(p);
            pred.update_bit(bit, bit_idx);
            b = (uint8_t)((b << 1) | bit);
        }
        out[pos] = b;
        pred.end_byte(b);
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
static uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= (uint32_t)p[i] << (i * 8); return v;
}
static uint64_t read_u64(const uint8_t *p) {
    uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (i * 8); return v;
}

static int run_compress(const std::string &inpath, const std::string &outpath,
                        int threads, int level, uint64_t block_size, uint64_t max_bytes,
                        const NeuralConfig &ncfg, bool do_profile) {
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
        if (block_size > 0) nblocks = (uint32_t)((fsize + block_size - 1) / block_size);
        else {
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
    std::vector<BlockStats> bstats(nblocks);
    std::atomic<uint32_t> next_blk{0};
    int nworkers = (int)std::min<uint32_t>(threads, nblocks);
    std::vector<std::thread> workers;
    workers.reserve(nworkers);
    for (int w = 0; w < nworkers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                uint32_t bi = next_blk.fetch_add(1);
                if (bi >= nblocks) break;
                comp_blocks[bi] = compress_block(data.data() + ranges[bi].off, ranges[bi].len, level, ncfg, do_profile && bi == 0, &bstats[bi]);
            }
        });
    }
    for (auto &th : workers) th.join();

    std::vector<uint8_t> header;
    write_u32(header, MAGIC);
    header.push_back(FORMAT_VERSION);
    header.push_back((uint8_t)level);
    header.push_back(ncfg.arch);
    header.push_back(ncfg.hidden);
    header.push_back(ncfg.rank);
    header.push_back(ncfg.bptt_k);
    header.push_back(ncfg.surp_thresh_q4);
    header.push_back(ncfg.flags);
    header.push_back(ncfg.lr_x1000);
    header.push_back(ncfg.reserved);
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
    for (uint32_t i = 0; i < nblocks; ++i)
        fout.write((const char *)comp_blocks[i].data(), (std::streamsize)comp_blocks[i].size());
    fout.close();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "COMPRESSED raw=%llu comp=%llu (%.4f bpb, %.2f%%) arch=%u H=%u R=%u K=%u thr=%.2f flags=0x%x lr=%.3f nn_bpb=%.3f upd=%llu/%llu time=%.3fs (%.2f MB/s)\n",
        (unsigned long long)fsize, (unsigned long long)total_comp,
        fsize ? 8.0 * total_comp / fsize : 0.0,
        fsize ? 100.0 * total_comp / fsize : 0.0,
        ncfg.arch, ncfg.hidden, ncfg.rank, ncfg.bptt_k, ncfg.surp_thresh_q4 * 0.25f, ncfg.flags, ncfg.lr_x1000 * 0.001f,
        bstats[0].nn_bpb, (unsigned long long)bstats[0].upd_run,
        (unsigned long long)(bstats[0].upd_run + bstats[0].upd_skip),
        dt, fsize / std::max(dt, 1e-9) / 1e6);
    if (do_profile) {
        const auto &p = bstats[0].prof;
        std::fprintf(stderr,
            "PROFILE(ms): ctx_start=%.1f nn_fwd=%.1f cache_q=%.1f nn_lo=%.1f bit_ctx=%.1f bit_mix=%.1f nn_bwd=%.1f\n",
            p.ns_ctx_start * 1e-6, p.ns_nn_fwd * 1e-6, p.ns_cache_q * 1e-6, p.ns_nn_lo * 1e-6,
            p.ns_bit_ctx * 1e-6, p.ns_bit_mix * 1e-6, p.ns_nn_bwd * 1e-6);
    }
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
    if (csize < 28 || read_u32(comp.data()) != MAGIC) {
        std::fprintf(stderr, "invalid exp_neural archive\n");
        return 1;
    }
    uint8_t ver = comp[4];
    int level = comp[5];
    if (ver != FORMAT_VERSION) { std::fprintf(stderr, "unsupported format version %u\n", ver); return 1; }
    NeuralConfig ncfg;
    ncfg.arch = comp[6]; ncfg.hidden = comp[7]; ncfg.rank = comp[8];
    ncfg.bptt_k = comp[9]; ncfg.surp_thresh_q4 = comp[10]; ncfg.flags = comp[11];
    ncfg.lr_x1000 = comp[12]; ncfg.reserved = comp[13];

    uint64_t raw_size = read_u64(comp.data() + 16);
    uint32_t nblocks = read_u32(comp.data() + 24);
    size_t hdr_end = 28 + (size_t)nblocks * 8;
    if (csize < hdr_end) { std::fprintf(stderr, "truncated archive header\n"); return 1; }

    struct BlockMeta { uint64_t raw_off; uint32_t raw_len; size_t comp_off; uint32_t comp_len; };
    std::vector<BlockMeta> metas(nblocks);
    uint64_t roff = 0; size_t coff = hdr_end;
    for (uint32_t i = 0; i < nblocks; ++i) {
        uint32_t rl = read_u32(comp.data() + 28 + i * 8);
        uint32_t cl = read_u32(comp.data() + 32 + i * 8);
        metas[i] = {roff, rl, coff, cl};
        roff += rl; coff += cl;
    }
    if (roff != raw_size || coff != csize) { std::fprintf(stderr, "corrupt archive block table\n"); return 1; }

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
                decompress_block(comp.data() + m.comp_off, m.comp_len, out.data() + m.raw_off, m.raw_len, level, ncfg);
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
        std::fprintf(stderr,
            "Usage: %s c|d <in> <out> [--threads N] [--level 0|1|2] [--block-mb M] [--max-bytes B]\n"
            "          [--arch none|lstm-nib|lstm-256|dplr|mgu] [--hidden H] [--rank R] [--bptt K] [--surp T] [--lr F] [--flags HEX] [--profile]\n",
            argv[0]);
        return 1;
    }
    std::string mode = argv[1], inpath = argv[2], outpath = argv[3];
    int threads = (int)std::thread::hardware_concurrency();
    if (threads < 1) threads = 1;
    int level = 1;
    uint64_t block_size = 0, max_bytes = 0;
    bool do_profile = false;
    pipr::NeuralConfig ncfg;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--level" && i + 1 < argc) level = std::atoi(argv[++i]);
        else if (a == "--block-mb" && i + 1 < argc) block_size = (uint64_t)std::atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (a == "--max-bytes" && i + 1 < argc) max_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (a == "--profile") do_profile = true;
        else if (a == "--arch" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "none") ncfg.arch = pipr::ARCH_NONE;
            else if (v == "lstm-nib") ncfg.arch = pipr::ARCH_LSTM_NIB;
            else if (v == "lstm-256") ncfg.arch = pipr::ARCH_LSTM_256;
            else if (v == "dplr") ncfg.arch = pipr::ARCH_DPLR_LSTM;
            else if (v == "mgu") ncfg.arch = pipr::ARCH_DPLR_MGU;
        }
        else if (a == "--hidden" && i + 1 < argc) ncfg.hidden = (uint8_t)std::atoi(argv[++i]);
        else if (a == "--rank" && i + 1 < argc) ncfg.rank = (uint8_t)std::atoi(argv[++i]);
        else if (a == "--bptt" && i + 1 < argc) ncfg.bptt_k = (uint8_t)std::atoi(argv[++i]);
        else if (a == "--surp" && i + 1 < argc) ncfg.surp_thresh_q4 = (uint8_t)std::llround(std::atof(argv[++i]) * 4.0);
        else if (a == "--lr" && i + 1 < argc) ncfg.lr_x1000 = (uint8_t)std::clamp((int)std::llround(std::atof(argv[++i]) * 1000.0), 1, 255);
        else if (a == "--flags" && i + 1 < argc) ncfg.flags = (uint8_t)std::strtol(argv[++i], nullptr, 0);
    }

    if (mode == "c") return pipr::run_compress(inpath, outpath, threads, level, block_size, max_bytes, ncfg, do_profile);
    if (mode == "d") return pipr::run_decompress(inpath, outpath, threads);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
