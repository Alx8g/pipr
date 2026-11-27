// pipr online neural byte lanes — extracted from the W9 fixed neural engine.
// Self-contained deterministic C++20/NEON implementation; Apple Accelerate is optional.
#ifndef PIPR_NEURAL_HPP
#define PIPR_NEURAL_HPP

#ifndef PIPR_USE_ACCELERATE
#define PIPR_USE_ACCELERATE 0
#endif
#ifndef PIPR_GEMM_ACCELERATE
#define PIPR_GEMM_ACCELERATE PIPR_USE_ACCELERATE
#endif
#ifndef PIPR_GEMM_KVEC
#define PIPR_GEMM_KVEC 0
#endif
#ifndef PIPR_GEMM_BATCH
#define PIPR_GEMM_BATCH 1
#endif
#ifndef PIPR_NEURAL_WIDE56
#define PIPR_NEURAL_WIDE56 1
#endif
#ifndef PIPR_NEURAL_MATCH_COPY
#define PIPR_NEURAL_MATCH_COPY 1
#endif
#ifndef PIPR_NEURAL_BIT_COPY
#define PIPR_NEURAL_BIT_COPY 1
#endif
#ifndef PIPR_NEURAL_WORD_ROWS
#define PIPR_NEURAL_WORD_ROWS 16384
#endif
#ifndef PIPR_NEURAL_DEEP_INITW
#define PIPR_NEURAL_DEEP_INITW 64
#endif
#ifndef PIPR_NEURAL_AUX_INITW
#define PIPR_NEURAL_AUX_INITW 64
#endif
#ifndef PIPR_NEURAL_ENSEMBLE_INITW
#define PIPR_NEURAL_ENSEMBLE_INITW 64
#endif
#if PIPR_GEMM_ACCELERATE && defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#elif PIPR_GEMM_ACCELERATE
#undef PIPR_GEMM_ACCELERATE
#define PIPR_GEMM_ACCELERATE 0
#endif

// Local hash/strength tables keep this header independent of fusion internals.
static inline uint64_t neural_hash64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline uint32_t neural_hash32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

struct NeuralStretchTables {
    alignas(64) std::array<int16_t, 4096> stretch12{};
    NeuralStretchTables() {
        for (int i = 0; i < 4096; ++i) {
            double p = (i + 0.5) / 4096.0;
            double s = std::log(p / (1.0 - p)) * 256.0;
            int v = (int)std::llround(s);
            if (v < -2048) v = -2048;
            if (v > 2047) v = 2047;
            stretch12[i] = (int16_t)v;
        }
    }
};
static const NeuralStretchTables G_NEURAL_STRETCH;

// Runtime neural-lane configuration.  The lane is optional and is serialized
// in the archive header whenever enabled, so decode needs no command-line state.
// mode is a bitmask: bit0 = byte-MGU, bit1 = delta-rule fast-weight layer.
// ---------------------------------------------------------------------------
struct NeuralLaneConfig {
    uint8_t mode = 0;       // 0=off, 1=mgu, 2=delta, 3=both
    uint8_t hidden = 48;    // MGU hidden width (multiple of 4)
    uint8_t dim = 16;       // MGU low-rank width R (or delta feature width)
    uint8_t bptt = 8;       // selective truncated-BPTT chunk length
    uint8_t surp_q4 = 10;   // surprise gate in quarter bits (10 = 2.50 bits)
    uint8_t lr_x1000 = 12;  // base learning rate * 1000
    uint8_t flags = 0x07;   // bit0 warmup, bit1 adaptive lr decay, bit2 train byte embeddings
    uint8_t reserved = 0;
    uint8_t hidden2 = 64;   // deep lane second-layer hidden width
    uint8_t dim2 = 16;      // deep lane second-layer low-rank width
    uint8_t deep_core = 0;  // bit0: 0=DPLR-MGU/1=LSTM, bit1 output embeddings, bits2-3 output-embedding LR, bit4 disable aux
    uint8_t deep_head = 1;  // 0=autoregressive factored head, 1=full 256-way softmax
    uint8_t deep_embdim = 12;
    uint8_t deep_flags = 7; // bit0 word/stem embeddings, bit1 RMSNorm, bit2 residual skip
    uint8_t deep_lr1 = 92;  // layer-1/input learning-rate percent
    uint8_t deep_lr2 = 108; // layer-2 learning-rate percent

    bool use_mgu() const noexcept { return (mode & 1) != 0; }
    bool use_delta() const noexcept { return (mode & 2) != 0; }
    bool enabled() const noexcept { return mode != 0; }
    bool use_warmup() const noexcept { return (flags & 1) != 0; }
    bool use_adaptive_lr() const noexcept { return (flags & 2) != 0; }
    bool train_embeddings() const noexcept { return (flags & 4) != 0; }
    bool disable_recurrent_training() const noexcept { return (flags & 8) != 0; }
    bool disable_input_training() const noexcept { return (flags & 16) != 0; }
    bool use_match_focus() const noexcept { return (flags & 32) != 0; }
    bool use_factored_output() const noexcept { return (flags & 64) != 0; }
    bool use_multi_embeddings() const noexcept { return (flags & 128) != 0; }
    bool use_ngram_embeddings() const noexcept { return (mode & 4) != 0; }
    bool use_deep() const noexcept { return (mode & 8) != 0; }
};

struct NeuralLaneStats {
    uint64_t bytes = 0;
    uint64_t gated_bytes = 0;
    uint64_t update_chunks = 0;
    uint64_t skipped_chunks = 0;
    double surprise_bits = 0.0;

    inline void add(const NeuralLaneStats &o) noexcept {
        bytes += o.bytes;
        gated_bytes += o.gated_bytes;
        update_chunks += o.update_chunks;
        skipped_chunks += o.skipped_chunks;
        surprise_bits += o.surprise_bits;
    }
};

static inline void write_neural_config(std::vector<uint8_t> &out, const NeuralLaneConfig &c) {
    const uint8_t fp_backend = PIPR_GEMM_ACCELERATE ? 1 : 0;
    out.push_back(c.mode); out.push_back(c.hidden); out.push_back(c.dim); out.push_back(c.bptt);
    out.push_back(c.surp_q4); out.push_back(c.lr_x1000); out.push_back(c.flags);
    out.push_back((uint8_t)((c.reserved & 0xfe) | fp_backend));
    if (c.use_deep()) {
        out.push_back(c.hidden2); out.push_back(c.dim2); out.push_back(c.deep_core); out.push_back(c.deep_head);
        out.push_back(c.deep_embdim); out.push_back(c.deep_flags); out.push_back(c.deep_lr1); out.push_back(c.deep_lr2);
    }
}

static inline bool read_neural_config(const uint8_t *p, size_t n, size_t &off, NeuralLaneConfig &c) {
    if (off + 8 > n) return false;
    c.mode=p[off]; c.hidden=p[off+1]; c.dim=p[off+2]; c.bptt=p[off+3];
    c.surp_q4=p[off+4]; c.lr_x1000=p[off+5]; c.flags=p[off+6]; c.reserved=p[off+7];
    off += 8;
    if (c.use_deep()) {
        if (off + 8 > n) return false;
        c.hidden2=p[off]; c.dim2=p[off+1]; c.deep_core=p[off+2]; c.deep_head=p[off+3];
        c.deep_embdim=p[off+4]; c.deep_flags=p[off+5]; c.deep_lr1=p[off+6]; c.deep_lr2=p[off+7];
        off += 8;
    }
    return true;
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

static inline float fast_log2f(float x) noexcept {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    float e = (float)((int32_t)(u >> 23) - 127);
    uint32_t mu = (u & 0x007FFFFFu) | 0x3F800000u;
    float m;
    std::memcpy(&m, &mu, 4);
    return e + ((-0.344845f * m + 2.024666f) * m - 1.674878f);
}

// ---------------------------------------------------------------------------
// Deterministic NEON floating-point kernels used by the online neural lanes.
// Vector reductions/fusions use fixed lane order so encode and decode execute
// bit-identically on the same target.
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
    return fast_rcp_v4(vaddq_f32(vdupq_n_f32(1.0f), fast_exp_v4(vnegq_f32(x))));
}

// Rational Pade [3/2] tanh, clamped exactly like the fastneural experiment.
static inline float32x4_t fast_tanh_v4(float32x4_t x) noexcept {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(3.0f)), vdupq_n_f32(-3.0f));
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t num = vmulq_f32(x, vaddq_f32(vdupq_n_f32(27.0f), x2));
    float32x4_t den = vfmaq_f32(vdupq_n_f32(27.0f), vdupq_n_f32(9.0f), x2);
    return vmulq_f32(num, fast_rcp_v4(den));
}
#endif

[[maybe_unused]] static inline void matvec_add_f32(const float * __restrict__ W, const float * __restrict__ x,
                                  const float * __restrict__ bias, float * __restrict__ y,
                                  int rows, int cols) noexcept {
    for (int r = 0; r < rows; ++r) {
        const float *wr = W + (size_t)r * cols;
#if PIPR_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(wr + c), vld1q_f32(x + c));
            acc1 = vfmaq_f32(acc1, vld1q_f32(wr + c + 4), vld1q_f32(x + c + 4));
        }
        acc0 = vaddq_f32(acc0, acc1);
        for (; c + 4 <= cols; c += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(wr + c), vld1q_f32(x + c));
        float s = vaddvq_f32(acc0);
        for (; c < cols; ++c) s += wr[c] * x[c];
#else
        float s = 0.0f;
        for (int c = 0; c < cols; ++c) s += wr[c] * x[c];
#endif
        y[r] = (bias ? bias[r] : 0.0f) + s;
    }
}

[[maybe_unused]] static inline void matvec_acc_f32(const float * __restrict__ W, const float * __restrict__ x,
                                  float * __restrict__ y, int rows, int cols) noexcept {
    for (int r = 0; r < rows; ++r) {
        const float *wr = W + (size_t)r * cols;
#if PIPR_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(wr + c), vld1q_f32(x + c));
            acc1 = vfmaq_f32(acc1, vld1q_f32(wr + c + 4), vld1q_f32(x + c + 4));
        }
        acc0 = vaddq_f32(acc0, acc1);
        for (; c + 4 <= cols; c += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(wr + c), vld1q_f32(x + c));
        float s = vaddvq_f32(acc0);
        for (; c < cols; ++c) s += wr[c] * x[c];
#else
        float s = 0.0f;
        for (int c = 0; c < cols; ++c) s += wr[c] * x[c];
#endif
        y[r] += s;
    }
}

// Matrix stored transposed as input_dim x output_rows.  This is the hot
// 256-way byte-output layout: sixteen output logits are accumulated at once,
// avoiding 256 horizontal reductions per byte and reading weight rows as long
// contiguous NEON streams.
static inline void matvec_tinput_add_f32(const float * __restrict__ Wt, const float * __restrict__ x,
                                         const float * __restrict__ bias, float * __restrict__ y,
                                         int rows, int cols) noexcept {
    int r0 = 0;
#if PIPR_NEON
    for (; r0 + 16 <= rows; r0 += 16) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols; ++c) {
            const float *wr = Wt + (size_t)c * rows + r0;
            float32x4_t xv = vdupq_n_f32(x[c]);
            a0 = vfmaq_f32(a0, vld1q_f32(wr), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(wr + 4), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(wr + 8), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(wr + 12), xv);
        }
        if (bias) {
            a0 = vaddq_f32(a0, vld1q_f32(bias + r0));
            a1 = vaddq_f32(a1, vld1q_f32(bias + r0 + 4));
            a2 = vaddq_f32(a2, vld1q_f32(bias + r0 + 8));
            a3 = vaddq_f32(a3, vld1q_f32(bias + r0 + 12));
        }
        vst1q_f32(y + r0, a0);
        vst1q_f32(y + r0 + 4, a1);
        vst1q_f32(y + r0 + 8, a2);
        vst1q_f32(y + r0 + 12, a3);
    }
#endif
    for (; r0 < rows; ++r0) {
        float sum = bias ? bias[r0] : 0.0f;
        for (int c = 0; c < cols; ++c) sum += Wt[(size_t)c * rows + r0] * x[c];
        y[r0] = sum;
    }
}

// Accumulating form of matvec_tinput_add_f32 (y already contains bias/input).
[[maybe_unused]] static inline void matvec_tinput_acc_f32(const float * __restrict__ Wt, const float * __restrict__ x,
                                         float * __restrict__ y, int rows, int cols) noexcept {
    int r0 = 0;
#if PIPR_NEON
    for (; r0 + 16 <= rows; r0 += 16) {
        float32x4_t a0 = vld1q_f32(y + r0), a1 = vld1q_f32(y + r0 + 4);
        float32x4_t a2 = vld1q_f32(y + r0 + 8), a3 = vld1q_f32(y + r0 + 12);
        for (int c = 0; c < cols; ++c) {
            const float *wr = Wt + (size_t)c * rows + r0;
            float32x4_t xv = vdupq_n_f32(x[c]);
            a0 = vfmaq_f32(a0, vld1q_f32(wr), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(wr + 4), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(wr + 8), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(wr + 12), xv);
        }
        vst1q_f32(y + r0, a0);
        vst1q_f32(y + r0 + 4, a1);
        vst1q_f32(y + r0 + 8, a2);
        vst1q_f32(y + r0 + 12, a3);
    }
#endif
    for (; r0 < rows; ++r0) {
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) sum += Wt[(size_t)c * rows + r0] * x[c];
        y[r0] += sum;
    }
}

// dh[c] += dot(Wt[c,:], g) for the same input_dim x output_rows layout.
static inline void matvec_tinput_transpose_acc_f32(const float * __restrict__ Wt,
                                                   const float * __restrict__ g,
                                                   float * __restrict__ dh,
                                                   int rows, int cols) noexcept {
    for (int c = 0; c < cols; ++c) {
        const float *wr = Wt + (size_t)c * rows;
#if PIPR_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        int r = 0;
        for (; r + 8 <= rows; r += 8) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(wr + r), vld1q_f32(g + r));
            acc1 = vfmaq_f32(acc1, vld1q_f32(wr + r + 4), vld1q_f32(g + r + 4));
        }
        acc0 = vaddq_f32(acc0, acc1);
        for (; r + 4 <= rows; r += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(wr + r), vld1q_f32(g + r));
        float s = vaddvq_f32(acc0);
        for (; r < rows; ++r) s += wr[r] * g[r];
#else
        float s = 0.0f;
        for (int r = 0; r < rows; ++r) s += wr[r] * g[r];
#endif
        dh[c] += s;
    }
}

// Gt[c,r] += a[c] * b[r], with Gt in input_dim x output_rows layout.
static inline void outer_tinput_acc_f32(float * __restrict__ Gt, const float * __restrict__ a,
                                        const float * __restrict__ b, int rows, int cols) noexcept {
    for (int c = 0; c < cols; ++c) {
        float av = a[c];
        if (av == 0.0f) continue;
        float *gr = Gt + (size_t)c * rows;
#if PIPR_NEON
        float32x4_t va = vdupq_n_f32(av);
        int r = 0;
        for (; r + 4 <= rows; r += 4)
            vst1q_f32(gr + r, vfmaq_f32(vld1q_f32(gr + r), vld1q_f32(b + r), va));
        for (; r < rows; ++r) gr[r] += av * b[r];
#else
        for (int r = 0; r < rows; ++r) gr[r] += av * b[r];
#endif
    }
}

// Batched chunk outer-product accumulation for truncated backpropagation.
// G is stored in the same input_dim x output_rows layout as outer_tinput_acc_f32:
//     G[i*outputs + o] += sum_t A[t*lda + i] * B[t*ldb + o].
// The time loop deliberately runs in reverse chronological order and each NEON
// accumulator is initialized from G.  For every individual weight this is the
// same ordered FMA chain as the 24 separate outer-product calls, so replacing
// those calls does not change the fp32 training bit pattern on the NEON target.
// The win is memory locality: each gradient matrix is read/written once per
// chunk instead of once per byte in the chunk, while A/B stay L1-resident.
static inline void gemm_chunk_outer_acc_f32(float * __restrict__ G,
                                            const float * __restrict__ A,
                                            const float * __restrict__ B,
                                            int inputs, int outputs, int K,
                                            int lda, int ldb) noexcept {
    if (K <= 0) return;
#if PIPR_NEON
    int i0 = 0;
    for (; i0 + 8 <= inputs; i0 += 8) {
        int o0 = 0;
        for (; o0 + 4 <= outputs; o0 += 4) {
            float *g0 = G + (size_t)(i0 + 0) * outputs + o0;
            float *g1 = G + (size_t)(i0 + 1) * outputs + o0;
            float *g2 = G + (size_t)(i0 + 2) * outputs + o0;
            float *g3 = G + (size_t)(i0 + 3) * outputs + o0;
            float *g4 = G + (size_t)(i0 + 4) * outputs + o0;
            float *g5 = G + (size_t)(i0 + 5) * outputs + o0;
            float *g6 = G + (size_t)(i0 + 6) * outputs + o0;
            float *g7 = G + (size_t)(i0 + 7) * outputs + o0;
            float32x4_t acc0 = vld1q_f32(g0), acc1 = vld1q_f32(g1);
            float32x4_t acc2 = vld1q_f32(g2), acc3 = vld1q_f32(g3);
            float32x4_t acc4 = vld1q_f32(g4), acc5 = vld1q_f32(g5);
            float32x4_t acc6 = vld1q_f32(g6), acc7 = vld1q_f32(g7);
            for (int t = K - 1; t >= 0; --t) {
                const float *av = A + (size_t)t * lda + i0;
                const float32x4_t bv = vld1q_f32(B + (size_t)t * ldb + o0);
                acc0 = vfmaq_f32(acc0, bv, vdupq_n_f32(av[0]));
                acc1 = vfmaq_f32(acc1, bv, vdupq_n_f32(av[1]));
                acc2 = vfmaq_f32(acc2, bv, vdupq_n_f32(av[2]));
                acc3 = vfmaq_f32(acc3, bv, vdupq_n_f32(av[3]));
                acc4 = vfmaq_f32(acc4, bv, vdupq_n_f32(av[4]));
                acc5 = vfmaq_f32(acc5, bv, vdupq_n_f32(av[5]));
                acc6 = vfmaq_f32(acc6, bv, vdupq_n_f32(av[6]));
                acc7 = vfmaq_f32(acc7, bv, vdupq_n_f32(av[7]));
            }
            vst1q_f32(g0, acc0); vst1q_f32(g1, acc1);
            vst1q_f32(g2, acc2); vst1q_f32(g3, acc3);
            vst1q_f32(g4, acc4); vst1q_f32(g5, acc5);
            vst1q_f32(g6, acc6); vst1q_f32(g7, acc7);
        }
        for (; o0 < outputs; ++o0) {
            for (int ii = 0; ii < 8; ++ii) {
                float acc = G[(size_t)(i0 + ii) * outputs + o0];
                for (int t = K - 1; t >= 0; --t)
                    acc += A[(size_t)t * lda + i0 + ii] * B[(size_t)t * ldb + o0];
                G[(size_t)(i0 + ii) * outputs + o0] = acc;
            }
        }
    }
    for (; i0 < inputs; ++i0) {
        for (int o = 0; o < outputs; ++o) {
            float acc = G[(size_t)i0 * outputs + o];
            for (int t = K - 1; t >= 0; --t)
                acc += A[(size_t)t * lda + i0] * B[(size_t)t * ldb + o];
            G[(size_t)i0 * outputs + o] = acc;
        }
    }
#else
    for (int i = 0; i < inputs; ++i) {
        for (int o = 0; o < outputs; ++o) {
            float acc = G[(size_t)i * outputs + o];
            for (int t = K - 1; t >= 0; --t)
                acc += A[(size_t)t * lda + i] * B[(size_t)t * ldb + o];
            G[(size_t)i * outputs + o] = acc;
        }
    }
#endif
}

// Time-vectorized small GEMM variant.  Unlike the ordered 8x4 outer-product
// kernel above, this kernel transposes the tiny chunk matrices into padded
// input-major/output-major rows and vectorizes across the K dimension.  It is
// deterministic on a given target and eliminates the repeated input broadcasts
// that dominate the 8x4 kernel for wide output matrices.
[[maybe_unused]] static inline void gemm_chunk_outer_kvec_f32(float * __restrict__ G,
                                             const float * __restrict__ A,
                                             const float * __restrict__ B,
                                             int inputs, int outputs, int K,
                                             int lda, int ldb) noexcept {
    if (K <= 0) return;
    constexpr int KT = 32;
    constexpr int MAXIO = 256;
    alignas(64) float at[MAXIO * KT];
    alignas(64) float bt[MAXIO * KT];
    if (inputs > MAXIO || outputs > MAXIO || K > KT) {
        gemm_chunk_outer_acc_f32(G, A, B, inputs, outputs, K, lda, ldb);
        return;
    }
    for (int i = 0; i < inputs; ++i) {
        float *dst = at + i * KT;
        for (int t = 0; t < K; ++t) dst[t] = A[(size_t)t * lda + i];
    }
    for (int o = 0; o < outputs; ++o) {
        float *dst = bt + o * KT;
        for (int t = 0; t < K; ++t) dst[t] = B[(size_t)t * ldb + o];
    }
#if PIPR_NEON
    for (int i = 0; i < inputs; ++i) {
        const float *ar = at + i * KT;
        int o0 = 0;
        for (; o0 + 4 <= outputs; o0 += 4) {
            const float *b0 = bt + (o0 + 0) * KT;
            const float *b1 = bt + (o0 + 1) * KT;
            const float *b2 = bt + (o0 + 2) * KT;
            const float *b3 = bt + (o0 + 3) * KT;
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t av = vld1q_f32(ar + k);
                acc0 = vfmaq_f32(acc0, av, vld1q_f32(b0 + k));
                acc1 = vfmaq_f32(acc1, av, vld1q_f32(b1 + k));
                acc2 = vfmaq_f32(acc2, av, vld1q_f32(b2 + k));
                acc3 = vfmaq_f32(acc3, av, vld1q_f32(b3 + k));
            }
            float s0 = vaddvq_f32(acc0), s1 = vaddvq_f32(acc1);
            float s2 = vaddvq_f32(acc2), s3 = vaddvq_f32(acc3);
            for (; k < K; ++k) {
                s0 += ar[k] * b0[k]; s1 += ar[k] * b1[k];
                s2 += ar[k] * b2[k]; s3 += ar[k] * b3[k];
            }
            float *gp = G + (size_t)i * outputs + o0;
            gp[0] += s0; gp[1] += s1; gp[2] += s2; gp[3] += s3;
        }
        for (; o0 < outputs; ++o0) {
            const float *br = bt + o0 * KT;
            float32x4_t acc = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4)
                acc = vfmaq_f32(acc, vld1q_f32(ar + k), vld1q_f32(br + k));
            float sum = vaddvq_f32(acc);
            for (; k < K; ++k) sum += ar[k] * br[k];
            G[(size_t)i * outputs + o0] += sum;
        }
    }
#else
    for (int i = 0; i < inputs; ++i) {
        for (int o = 0; o < outputs; ++o) {
            const float *ar = at + i * KT;
            const float *br = bt + o * KT;
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += ar[k] * br[k];
            G[(size_t)i * outputs + o] += sum;
        }
    }
#endif
}

[[maybe_unused]] static inline void outer_chunk_reverse_f32(float *G, const float *A, const float *B,
                                           int inputs, int outputs, int K,
                                           int lda, int ldb) noexcept {
    for (int t = K - 1; t >= 0; --t)
        outer_tinput_acc_f32(G, A + (size_t)t * lda, B + (size_t)t * ldb, outputs, inputs);
}

static inline void gemm_chunk_outer_auto_f32(float *G, const float *A, const float *B,
                                             int inputs, int outputs, int K,
                                             int lda, int ldb) noexcept {
#if PIPR_GEMM_ACCELERATE
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                inputs, outputs, K, 1.0f,
                A, lda, B, ldb, 1.0f, G, outputs);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#elif PIPR_GEMM_KVEC
    gemm_chunk_outer_kvec_f32(G, A, B, inputs, outputs, K, lda, ldb);
#else
    gemm_chunk_outer_acc_f32(G, A, B, inputs, outputs, K, lda, ldb);
#endif
}

static inline void gemm_chunk_outer_selected_f32(float *G, const float *A, const float *B,
                                                 int inputs, int outputs, int K,
                                                 int lda, int ldb) noexcept {
#if PIPR_GEMM_BATCH
    gemm_chunk_outer_auto_f32(G, A, B, inputs, outputs, K, lda, ldb);
#else
    outer_chunk_reverse_f32(G, A, B, inputs, outputs, K, lda, ldb);
#endif
}

// y[c] += sum_r W[r,c] * g[r].  Row-major W is still read contiguously; the
// short output vector is kept in memory and updated with NEON FMAs.
[[maybe_unused]] static inline void matvec_t_acc_f32(const float * __restrict__ W, const float * __restrict__ g,
                                    float * __restrict__ y, int rows, int cols) noexcept {
    for (int r = 0; r < rows; ++r) {
        const float gr = g[r];
        if (gr == 0.0f) continue;
        const float *wr = W + (size_t)r * cols;
#if PIPR_NEON
        float32x4_t vg = vdupq_n_f32(gr);
        int c = 0;
        for (; c + 4 <= cols; c += 4)
            vst1q_f32(y + c, vfmaq_f32(vld1q_f32(y + c), vld1q_f32(wr + c), vg));
        for (; c < cols; ++c) y[c] += wr[c] * gr;
#else
        for (int c = 0; c < cols; ++c) y[c] += wr[c] * gr;
#endif
    }
}

// G[r,c] += a[r] * b[c]
[[maybe_unused]] static inline void outer_acc_f32(float * __restrict__ G, const float * __restrict__ a,
                                 const float * __restrict__ b, int rows, int cols) noexcept {
    for (int r = 0; r < rows; ++r) {
        const float ar = a[r];
        if (ar == 0.0f) continue;
        float *gr = G + (size_t)r * cols;
#if PIPR_NEON
        float32x4_t va = vdupq_n_f32(ar);
        int c = 0;
        for (; c + 4 <= cols; c += 4)
            vst1q_f32(gr + c, vfmaq_f32(vld1q_f32(gr + c), vld1q_f32(b + c), va));
        for (; c < cols; ++c) gr[c] += ar * b[c];
#else
        for (int c = 0; c < cols; ++c) gr[c] += ar * b[c];
#endif
    }
}

static inline void rmsprop_vec_f32(float * __restrict__ w, float * __restrict__ v,
                                   float * __restrict__ g, int n, float lr,
                                   float beta2, float eps, float decay) noexcept {
#if PIPR_NEON
    const float32x4_t vb2 = vdupq_n_f32(beta2), v1mb2 = vdupq_n_f32(1.0f - beta2);
    const float32x4_t veps = vdupq_n_f32(eps), vlr = vdupq_n_f32(lr), vdec = vdupq_n_f32(decay);
    const float32x4_t gmin = vdupq_n_f32(-1.5f), gmax = vdupq_n_f32(1.5f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t gv = vmaxq_f32(vminq_f32(vld1q_f32(g + i), gmax), gmin);
        float32x4_t vv = vfmaq_f32(vmulq_f32(vld1q_f32(v + i), vb2), v1mb2, vmulq_f32(gv, gv));
        vst1q_f32(v + i, vv);
        float32x4_t step = vmulq_f32(vmulq_f32(vlr, gv), fast_rsqrt_v4(vaddq_f32(vv, veps)));
        vst1q_f32(w + i, vsubq_f32(vmulq_f32(vld1q_f32(w + i), vdec), step));
        vst1q_f32(g + i, vdupq_n_f32(0.0f));
    }
    for (; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        w[i] = w[i] * decay - lr * gi / std::sqrt(v[i] + eps);
        g[i] = 0.0f;
    }
#else
    for (int i = 0; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        w[i] = w[i] * decay - lr * gi / std::sqrt(v[i] + eps);
        g[i] = 0.0f;
    }
#endif
}

[[maybe_unused]] static inline void adamw_vec_f32(float * __restrict__ w, float * __restrict__ v,
                                 float * __restrict__ m, float * __restrict__ g, int n,
                                 float lr, float beta1, float beta2, float eps,
                                 float decay, float inv_bc1, float inv_bc2) noexcept {
#if PIPR_NEON
    const float32x4_t vb1 = vdupq_n_f32(beta1), v1mb1 = vdupq_n_f32(1.0f - beta1);
    const float32x4_t vb2 = vdupq_n_f32(beta2), v1mb2 = vdupq_n_f32(1.0f - beta2);
    const float32x4_t veps = vdupq_n_f32(eps), vlr = vdupq_n_f32(lr * inv_bc1);
    const float32x4_t vbc2 = vdupq_n_f32(inv_bc2), vdec = vdupq_n_f32(decay);
    const float32x4_t gmin = vdupq_n_f32(-1.5f), gmax = vdupq_n_f32(1.5f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t gv = vmaxq_f32(vminq_f32(vld1q_f32(g + i), gmax), gmin);
        float32x4_t mv = vfmaq_f32(vmulq_f32(vld1q_f32(m + i), vb1), v1mb1, gv);
        float32x4_t vv = vfmaq_f32(vmulq_f32(vld1q_f32(v + i), vb2), v1mb2, vmulq_f32(gv, gv));
        vst1q_f32(m + i, mv);
        vst1q_f32(v + i, vv);
        float32x4_t vhat = vmulq_f32(vv, vbc2);
        float32x4_t step = vmulq_f32(vmulq_f32(vlr, mv), fast_rsqrt_v4(vaddq_f32(vhat, veps)));
        vst1q_f32(w + i, vsubq_f32(vmulq_f32(vld1q_f32(w + i), vdec), step));
        vst1q_f32(g + i, vdupq_n_f32(0.0f));
    }
    for (; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        m[i] = beta1 * m[i] + (1.0f - beta1) * gi;
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        w[i] = w[i] * decay - (lr * inv_bc1) * m[i] / std::sqrt(v[i] * inv_bc2 + eps);
        g[i] = 0.0f;
    }
#else
    for (int i = 0; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        m[i] = beta1 * m[i] + (1.0f - beta1) * gi;
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        w[i] = w[i] * decay - (lr * inv_bc1) * m[i] / std::sqrt(v[i] * inv_bc2 + eps);
        g[i] = 0.0f;
    }
#endif
}

static inline void rmsprop_row_step_f32(float * __restrict__ w, float * __restrict__ v,
                                        const float * __restrict__ g, int n,
                                        float lr, float beta2, float eps) noexcept {
#if PIPR_NEON
    float32x4_t lr4 = vdupq_n_f32(lr), b24 = vdupq_n_f32(beta2), omb = vdupq_n_f32(1.0f - beta2);
    float32x4_t eps4 = vdupq_n_f32(eps), gcmax = vdupq_n_f32(1.5f), gcmin = vdupq_n_f32(-1.5f);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t gg = vmaxq_f32(vminq_f32(vld1q_f32(g + i), gcmax), gcmin);
        float32x4_t vv = vfmaq_f32(vmulq_f32(vld1q_f32(v + i), b24), vmulq_f32(gg, gg), omb);
        float32x4_t sc = fast_rsqrt_v4(vaddq_f32(vv, eps4));
        vst1q_f32(v + i, vv);
        vst1q_f32(w + i, vsubq_f32(vld1q_f32(w + i), vmulq_f32(vmulq_f32(gg, lr4), sc)));
    }
    for (; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        w[i] -= lr * gi / std::sqrt(v[i] + eps);
    }
#else
    for (int i = 0; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        w[i] -= lr * gi / std::sqrt(v[i] + eps);
    }
#endif
}

template<int NR>
static inline void rmsprop_rowset_step_f32(float * const * __restrict__ wr,
                                           float * const * __restrict__ vr,
                                           const float * __restrict__ g, int n,
                                           float lr, float beta2, float eps) noexcept {
#if PIPR_NEON
    const float32x4_t lr4 = vdupq_n_f32(lr), b24 = vdupq_n_f32(beta2), omb = vdupq_n_f32(1.0f - beta2);
    const float32x4_t eps4 = vdupq_n_f32(eps), gcmax = vdupq_n_f32(1.5f), gcmin = vdupq_n_f32(-1.5f);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        const float32x4_t gg = vmaxq_f32(vminq_f32(vld1q_f32(g + i), gcmax), gcmin);
        const float32x4_t gg2 = vmulq_f32(gg, gg);
        for (int r = 0; r < NR; ++r) {
            float32x4_t vv = vfmaq_f32(vmulq_f32(vld1q_f32(vr[r] + i), b24), gg2, omb);
            float32x4_t sc = fast_rsqrt_v4(vaddq_f32(vv, eps4));
            vst1q_f32(vr[r] + i, vv);
            vst1q_f32(wr[r] + i, vsubq_f32(vld1q_f32(wr[r] + i), vmulq_f32(vmulq_f32(gg, lr4), sc)));
        }
    }
    for (; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        for (int r = 0; r < NR; ++r) {
            vr[r][i] = beta2 * vr[r][i] + (1.0f - beta2) * gi * gi;
            wr[r][i] -= lr * gi / std::sqrt(vr[r][i] + eps);
        }
    }
#else
    for (int i = 0; i < n; ++i) {
        float gi = std::clamp(g[i], -1.5f, 1.5f);
        for (int r = 0; r < NR; ++r) {
            vr[r][i] = beta2 * vr[r][i] + (1.0f - beta2) * gi * gi;
            wr[r][i] -= lr * gi / std::sqrt(vr[r][i] + eps);
        }
    }
#endif
}

[[maybe_unused]] static inline void rmsprop_rows_f32(float * __restrict__ w, float * __restrict__ v,
                                    float * __restrict__ g, const uint8_t *rows, int nrows,
                                    int width, float lr, float beta2, float eps) noexcept {
    for (int ri = 0; ri < nrows; ++ri) {
        size_t off = (size_t)rows[ri] * width;
        rmsprop_vec_f32(w + off, v + off, g + off, width, lr, beta2, eps, 1.0f);
    }
}

[[maybe_unused]] static inline void rmsprop_rows_u16_f32(float * __restrict__ w, float * __restrict__ v,
                                        float * __restrict__ g, const uint16_t *rows, int nrows,
                                        int width, float lr, float beta2, float eps) noexcept {
    for (int ri = 0; ri < nrows; ++ri) {
        size_t off = (size_t)rows[ri] * width;
        rmsprop_vec_f32(w + off, v + off, g + off, width, lr, beta2, eps, 1.0f);
    }
}

static inline void softmax_f32(const float *logits, float *probs, int n) noexcept {
#if PIPR_NEON
    float32x4_t vmx = vdupq_n_f32(logits[0]);
    int i = 0;
    for (; i + 4 <= n; i += 4) vmx = vmaxq_f32(vmx, vld1q_f32(logits + i));
    float mx = vmaxvq_f32(vmx);
    for (; i < n; ++i) if (logits[i] > mx) mx = logits[i];
    vmx = vdupq_n_f32(mx);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (i = 0; i + 4 <= n; i += 4) {
        float32x4_t e = fast_exp_v4(vsubq_f32(vld1q_f32(logits + i), vmx));
        vst1q_f32(probs + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    float sum = vaddvq_f32(vsum);
    for (; i < n; ++i) {
        float e = std::exp(std::clamp(logits[i] - mx, -20.0f, 20.0f));
        probs[i] = e;
        sum += e;
    }
    float inv = 1.0f / (sum + 1e-12f);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (i = 0; i + 4 <= n; i += 4)
        vst1q_f32(probs + i, vmulq_f32(vld1q_f32(probs + i), vinv));
    for (; i < n; ++i) probs[i] *= inv;
#else
    float mx = logits[0];
    for (int i = 1; i < n; ++i) if (logits[i] > mx) mx = logits[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        probs[i] = std::exp(std::clamp(logits[i] - mx, -20.0f, 20.0f));
        sum += probs[i];
    }
    float inv = 1.0f / (sum + 1e-12f);
    for (int i = 0; i < n; ++i) probs[i] *= inv;
#endif
}



// Surprise-gated online neural byte lanes.
//
// Both lanes emit a complete next-byte distribution once per byte.  The
// distribution is converted to bit probabilities through the exact binary
// prefix-sum tree below: 255 internal nodes are built once per byte, and each
// of the eight bit predictions is then one ratio of two already-computed node
// masses.  No 256-way neural/softmax work is repeated per bit.
// ---------------------------------------------------------------------------
struct ByteProbTree {
    alignas(64) std::array<float, 256> prob{};
    alignas(64) std::array<float, 512> tree{};
    int node = 1;

    inline void build(const float *p) noexcept {
        std::memcpy(prob.data(), p, 256 * sizeof(float));
        for (int i = 0; i < 256; ++i) tree[256 + i] = p[i] + 1e-7f;
        for (int n = 255; n >= 1; --n)
            tree[n] = tree[n << 1] + tree[(n << 1) | 1];
        node = 1;
    }

    inline void reset_node() noexcept { node = 1; }

    inline float p1() const noexcept {
        return tree[(node << 1) | 1] / tree[node];
    }

    inline void update(int bit) noexcept {
        node = (node << 1) | bit;
    }
};

static inline int16_t neural_stretch_prob(float p) noexcept {
    p = std::clamp(p, 1.0f / 4096.0f, 4095.0f / 4096.0f);
    int q = std::clamp((int)(p * 4096.0f), 1, 4095);
    return G_NEURAL_STRETCH.stretch12[q];
}

#ifndef PIPR_CACHE_SLOTS
#define PIPR_CACHE_SLOTS 48
#endif
#ifndef PIPR_CACHE_SCALE
#define PIPR_CACHE_SCALE 12.0f
#endif
#ifndef PIPR_CACHE_RECENCY
#define PIPR_CACHE_RECENCY 4.0f
#endif
// 0 = previous-byte partitions; 1 = hashed order-2 byte partitions (experimental).
#ifndef PIPR_CACHE_PARTITION
#define PIPR_CACHE_PARTITION 0
#endif
#ifndef PIPR_CACHE2_MODE
#define PIPR_CACHE2_MODE 1  // 0=off, 1=order-N partition, 2=wide-scale c1, 3=narrow-scale c1
#endif
#ifndef PIPR_CACHE2_PARTS
#define PIPR_CACHE2_PARTS 4096
#endif
#ifndef PIPR_CACHE2_ORDER
#define PIPR_CACHE2_ORDER 2
#endif
#ifndef PIPR_MGU_INITW
#define PIPR_MGU_INITW FUS_MIX_INIT
#endif
#ifndef PIPR_CACHE_INITW
#define PIPR_CACHE_INITW FUS_MIX_INIT
#endif
#ifndef PIPR_CACHE2_INITW
#define PIPR_CACHE2_INITW 0
#endif
#ifndef PIPR_NEURAL_COPY_INITW
#define PIPR_NEURAL_COPY_INITW 0
#endif
#ifndef PIPR_NEURAL_AUX_MAX_HIDDEN
#define PIPR_NEURAL_AUX_MAX_HIDDEN 252
#endif
// Optional confidence pruning for the expensive per-timestep embedding-row
// optimizer updates.  The recurrent chain still propagates gradients exactly;
// only the seven row-wise RMSProp embedding updates are suppressed at bytes
// whose own neural byte probability was already at least this Q8 threshold.
#ifndef PIPR_NEURAL_EMB_SKIP_Q8
#define PIPR_NEURAL_EMB_SKIP_Q8 0
#endif
// Direct context-to-factored-head residual logits.  Mode 1 uses previous-byte
// tables; mode 2 additionally uses the existing hashed order-3 context.  The
// residual rows are tiny (16 wide) and trained only for output-trained bytes,
// leaving the recurrent state free to model non-local structure.
#ifndef PIPR_NEURAL_RESIDUAL
#define PIPR_NEURAL_RESIDUAL 0
#endif
#ifndef PIPR_NEURAL_RESIDUAL_LR
#define PIPR_NEURAL_RESIDUAL_LR 1.20f
#endif
// Dense recurrent/output optimizer: 0 is the W3 clipped RMSProp rule, 1 is
// AdamW with decoupled decay, gradient clipping, and deterministic FP32 state.
#ifndef PIPR_NEURAL_OPT
#define PIPR_NEURAL_OPT 0
#endif
#ifndef PIPR_NEURAL_ADAM_B1
#define PIPR_NEURAL_ADAM_B1 0.90f
#endif
#ifndef PIPR_MGU_EMB_SCALE
#define PIPR_MGU_EMB_SCALE 1.0f
#endif
#ifndef PIPR_MGU_REC_SCALE
#define PIPR_MGU_REC_SCALE 1.0f
#endif
#ifndef PIPR_MGU_OUT_SCALE
#define PIPR_MGU_OUT_SCALE 1.0f
#endif
#ifndef PIPR_NEURAL_OUT_LRMUL
#define PIPR_NEURAL_OUT_LRMUL 1.35f
#endif
#ifndef PIPR_NEURAL_EMB_LRMUL
#define PIPR_NEURAL_EMB_LRMUL 1.2f
#endif
// Chrono-style initial forget-bias range for multi-timescale memory ablations.
#ifndef PIPR_MGU_BF_LO
#define PIPR_MGU_BF_LO -0.5f
#endif
#ifndef PIPR_MGU_BF_HI
#define PIPR_MGU_BF_HI 2.5f
#endif
// Structural side-input width.  The upper eight optional dimensions are
// binary low-order position phases plus c5/c6, giving the recurrent lane a
// cheap explicit representation of aligned binary record structure.
#ifndef PIPR_NEURAL_SDIM
#define PIPR_NEURAL_SDIM 24
#endif
// Wave-4 episodic memory ablations.  Cache3 is a sparse long-range partition
// keyed either by order-3 bytes or by the current word hash; the attention
// cache is a single global ring over recent low-rank recurrent keys.  Both use
// the same deterministic attention-over-byte-values machinery as the W3 caches.
#ifndef PIPR_CACHE3_MODE
#define PIPR_CACHE3_MODE 1
#endif
#ifndef PIPR_CACHE3_CTX
#define PIPR_CACHE3_CTX 2  // 0=order3 bytes, 1=word hash, 2=stem semantic
#endif
#ifndef PIPR_CACHE3_PARTS
#define PIPR_CACHE3_PARTS 4096
#endif
#ifndef PIPR_CACHE3_SLOTS
#define PIPR_CACHE3_SLOTS 16
#endif
#ifndef PIPR_CACHE3_RECENCY
#define PIPR_CACHE3_RECENCY 2.0f
#endif
#ifndef PIPR_CACHE3_SCALE
#define PIPR_CACHE3_SCALE 2.0f
#endif
#ifndef PIPR_ATTN_MODE
#define PIPR_ATTN_MODE 1
#endif
#ifndef PIPR_ATTN_SLOTS
#define PIPR_ATTN_SLOTS 64
#endif
#ifndef PIPR_ATTN_SCALE
#define PIPR_ATTN_SCALE 6.0f
#endif
#ifndef PIPR_ATTN_RECENCY
#define PIPR_ATTN_RECENCY 0.0f
#endif
#ifndef PIPR_ATTN_GATE
#define PIPR_ATTN_GATE 0  // 0=all, 1=no-match only, 2=match only, 3=high bits, 4=low bits
#endif
#ifndef PIPR_CACHE3_GATE
#define PIPR_CACHE3_GATE 0  // same gating as the attention evidence lane
#endif
// Episodic hidden-state readout: bit0 uses cache3, bit1 uses the local
// attention ring.  Retrieved states are stop-gradient residuals added only to
// the output-head input; the causal recurrent state itself is not overwritten.
#ifndef PIPR_STATE_MEM
#define PIPR_STATE_MEM 0
#endif
#ifndef PIPR_STATE_BETA
#define PIPR_STATE_BETA 0.50f
#endif
#ifndef PIPR_STATE_MINW
#define PIPR_STATE_MINW 0.20f
#endif

static inline float dot16_f32(const float *a, const float *b) noexcept {
#if PIPR_NEON
    // Lane-wise accumulation is exactly the scalar four-accumulator order below:
    // lane j accumulates elements j, j+4, j+8, j+12 in sequence.
    float32x4_t acc = vdupq_n_f32(0.0f);
    acc = vfmaq_f32(acc, vld1q_f32(a + 0), vld1q_f32(b + 0));
    acc = vfmaq_f32(acc, vld1q_f32(a + 4), vld1q_f32(b + 4));
    acc = vfmaq_f32(acc, vld1q_f32(a + 8), vld1q_f32(b + 8));
    acc = vfmaq_f32(acc, vld1q_f32(a + 12), vld1q_f32(b + 12));
    const float l0 = vgetq_lane_f32(acc, 0), l1 = vgetq_lane_f32(acc, 1);
    const float l2 = vgetq_lane_f32(acc, 2), l3 = vgetq_lane_f32(acc, 3);
    return (l0 + l1) + (l2 + l3);
#else
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = 0; i < 16; i += 4) {
        acc0 += a[i] * b[i]; acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2]; acc3 += a[i + 3] * b[i + 3];
    }
    return (acc0 + acc1) + (acc2 + acc3);
#endif
}

template<int SLOTS>
class FastTreeCache {
public:
    explicit FastTreeCache(float scale = (float)PIPR_CACHE_SCALE, int parts = 256,
                           float recency = (float)PIPR_CACHE_RECENCY)
        : scale_(scale), parts_(parts), recency_(recency) {
        static_assert(SLOTS % 4 == 0, "NEON cache slots must be a multiple of four");
        keys_.assign((size_t)parts_ * D_ * SLOTS, 0.0f);
        vals_.assign((size_t)parts_ * SLOTS, 0);
        count_.assign((size_t)parts_, 0);
        head_.assign((size_t)parts_, 0);
    }
    inline void query(uint32_t c1, const float *key) noexcept {
        const float inv_n = 1.0f / std::sqrt(dot16_f32(key, key) + 1e-6f);
        query_prenormalized(c1, key, inv_n);
    }
    inline void query_prenormalized(uint32_t c1, const float *key, float inv_n) noexcept {
        float scale = scale_ * inv_n;
        alignas(16) float qv[D_];
        for (int i = 0; i < D_; ++i) { hn_[i] = key[i] * inv_n; qv[i] = key[i] * scale; }
        cur_n_ = std::min<int>(count_[c1], SLOTS); has_data_ = cur_n_ > 0; has_lo_ = false;
        if (!has_data_) return;
        float sc[SLOTS];
        // Keys are dimension-major inside every partition.  That layout lets
        // NEON evaluate four independent slot dot-products at once while each
        // lane still performs exactly the same ordered FMA chain as the old
        // scalar four-accumulator dot product (dimensions 0/4/8/12, 1/5/9/13,
        // 2/6/10/14, 3/7/11/15, then pairwise lane sums).
        const float *base = &keys_[(size_t)c1 * D_ * SLOTS];
#if PIPR_NEON
        const int ngroups = (cur_n_ + 3) >> 2;
        for (int g = 0; g < ngroups; ++g) {
            const int slot0 = g * 4;
            const float *kb = base + slot0;
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
#define PIPR_CACHE_DOT_DIM(d, acc) \
            acc = vfmaq_f32(acc, vld1q_f32(kb + (size_t)(d) * SLOTS), vdupq_n_f32(qv[d]))
            PIPR_CACHE_DOT_DIM(0, acc0);  PIPR_CACHE_DOT_DIM(1, acc1);
            PIPR_CACHE_DOT_DIM(2, acc2);  PIPR_CACHE_DOT_DIM(3, acc3);
            PIPR_CACHE_DOT_DIM(4, acc0);  PIPR_CACHE_DOT_DIM(5, acc1);
            PIPR_CACHE_DOT_DIM(6, acc2);  PIPR_CACHE_DOT_DIM(7, acc3);
            PIPR_CACHE_DOT_DIM(8, acc0);  PIPR_CACHE_DOT_DIM(9, acc1);
            PIPR_CACHE_DOT_DIM(10, acc2); PIPR_CACHE_DOT_DIM(11, acc3);
            PIPR_CACHE_DOT_DIM(12, acc0); PIPR_CACHE_DOT_DIM(13, acc1);
            PIPR_CACHE_DOT_DIM(14, acc2); PIPR_CACHE_DOT_DIM(15, acc3);
#undef PIPR_CACHE_DOT_DIM
            alignas(16) float dots4[4];
            vst1q_f32(dots4, vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
            const int lim = std::min(4, cur_n_ - slot0);
            for (int j = 0; j < lim; ++j) {
                const int i = slot0 + j;
                sc[i] = dots4[j];
                if (recency_ != 0.0f) {
                    int age;
                    if constexpr ((SLOTS & (SLOTS - 1)) == 0) age = ((int)head_[c1] - 1 - i) & (SLOTS - 1);
                    else { age = (int)head_[c1] - 1 - i; if (age < 0) age += SLOTS; }
                    float rec = 1.0f - (float)age / (float)std::max(1, SLOTS - 1);
                    sc[i] += recency_ * rec;
                }
                cur_vals_[i] = vals_[c1 * SLOTS + i];
            }
        }
#else
        for (int i = 0; i < cur_n_; ++i) {
            sc[i] = 0.0f;
            for (int d = 0; d < D_; ++d)
                sc[i] += qv[d] * base[(size_t)d * SLOTS + i];
            if (recency_ != 0.0f) {
                int age;
                if constexpr ((SLOTS & (SLOTS - 1)) == 0) age = ((int)head_[c1] - 1 - i) & (SLOTS - 1);
                else { age = (int)head_[c1] - 1 - i; if (age < 0) age += SLOTS; }
                float rec = 1.0f - (float)age / (float)std::max(1, SLOTS - 1);
                sc[i] += recency_ * rec;
            }
            cur_vals_[i] = vals_[c1 * SLOTS + i];
        }
#endif
        for (int i = cur_n_; i < SLOTS; ++i) sc[i] = -30.0f;
        softmax_f32(sc, w_, SLOTS);
        best_slot_ = 0;
        best_w_ = w_[0];
        for (int i = 1; i < cur_n_; ++i) {
            if (w_[i] > best_w_) { best_w_ = w_[i]; best_slot_ = i; }
        }
        cur_part_ = (int)c1;
        for (int i = 0; i < 16; ++i) tree_[16 + i] = 0.008f;
        for (int i = 0; i < cur_n_; ++i) tree_[16 + (cur_vals_[i] >> 4)] += w_[i];
        for (int n = 15; n >= 1; --n) tree_[n] = tree_[n << 1] + tree_[(n << 1) | 1];
        node_ = 1;
    }
    inline void clear() noexcept { has_data_ = false; has_lo_ = false; cur_n_ = 0; best_slot_ = -1; best_w_ = 0.0f; }
    inline void start_low_nibble(int hi) noexcept {
        if (!has_data_) return;
        float tot = 0.0f;
        for (int i = 0; i < 16; ++i) tree_[16 + i] = 0.004f;
        for (int i = 0; i < cur_n_; ++i) if ((cur_vals_[i] >> 4) == hi) { tree_[16 + (cur_vals_[i] & 15)] += w_[i]; tot += w_[i]; }
        has_lo_ = tot > 0.001f;
        if (has_lo_) for (int n = 15; n >= 1; --n) tree_[n] = tree_[n << 1] + tree_[(n << 1) | 1];
        node_ = 1;
    }
    inline int16_t predict_bit(int bit_idx) const noexcept {
        if (!has_data_ || (bit_idx >= 4 && !has_lo_)) return 0;
        return neural_stretch_prob(tree_[(node_ << 1) | 1] / tree_[node_]);
    }
    inline void update_bit(int bit) noexcept { node_ = (node_ << 1) | bit; }
    inline int record_byte(uint32_t c1, uint8_t actual) noexcept {
        int slot = head_[c1];
        float *kb = &keys_[(size_t)c1 * D_ * SLOTS + slot];
        for (int d = 0; d < D_; ++d) kb[(size_t)d * SLOTS] = hn_[d];
        vals_[c1 * SLOTS + slot] = actual;
        if constexpr ((SLOTS & (SLOTS - 1)) == 0) head_[c1] = (uint8_t)((slot + 1) & (SLOTS - 1));
        else head_[c1] = (uint8_t)(slot + 1 == SLOTS ? 0 : slot + 1);
        if (count_[c1] < SLOTS) ++count_[c1];
        return slot;
    }
    inline int best_slot() const noexcept { return has_data_ ? best_slot_ : -1; }
    inline float best_weight() const noexcept { return best_w_; }
    inline int cur_part() const noexcept { return cur_part_; }
private:
    static constexpr int D_ = 16;
    float scale_ = (float)PIPR_CACHE_SCALE;
    int parts_ = 256;
    float recency_ = (float)PIPR_CACHE_RECENCY;
    std::vector<float> keys_; std::vector<uint8_t> vals_; std::vector<uint8_t> count_, head_;
    std::array<float, D_> hn_{}; uint8_t cur_vals_[SLOTS]{}; float w_[SLOTS]{}, tree_[32]{};
    int cur_n_ = 0, node_ = 1, best_slot_ = -1, cur_part_ = 0;
    float best_w_ = 0.0f;
    bool has_data_ = false, has_lo_ = false;
};

struct NeuralContext {
    uint32_t pos = 0;
    uint8_t c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0;
    uint64_t w0 = 0, w1 = 0, w2 = 0;
    uint32_t stem = 0, stem2 = 0, tokid = 0;
    uint8_t sep = 0;
    int wlen = 0;
    int col = 0, tcol = 0;
    int c1_class = 0, c2_class = 0;
    int is_b2 = 0, after_tok2 = 0, tok_state = 0;
    int match_len = 0;
    int match_state = 0;
    int uncertainty_q8 = 0;
};

// Fixed deterministic random byte/word projections.  They are generated from a
// fixed splitmix stream once per process; no input-dependent randomness exists.
struct NeuralProjectionTable {
    alignas(64) std::array<float, 256 * 64> pa;
    alignas(64) std::array<float, 256 * 64> pb;
    alignas(64) std::array<float, 256 * 64> pc;
    alignas(64) std::array<float, 256 * 64> pw;

    NeuralProjectionTable() {
        Rng rng(0x4e657572616c4c21ULL);
        for (float &x : pa) x = rng.uniform(-1.0f, 1.0f);
        for (float &x : pb) x = rng.uniform(-1.0f, 1.0f);
        for (float &x : pc) x = rng.uniform(-1.0f, 1.0f);
        for (float &x : pw) x = rng.uniform(-1.0f, 1.0f);
    }
};

static const NeuralProjectionTable G_NPROJ;

static inline void neural_struct16(const NeuralContext &nc, float *out) noexcept {
    float ml = (float)std::min(nc.match_len, 128) / 128.0f;
    float wl = (float)std::min(nc.wlen, 31) / 31.0f;
    float col64 = (float)(nc.col & 63) / 63.0f;
    float col16 = (float)(nc.col & 15) / 15.0f;
    float tcol32 = (float)(nc.tcol & 31) / 31.0f;
    out[0]  = ((float)nc.c1 / 127.5f) - 1.0f;
    out[1]  = ((float)nc.c2 / 127.5f) - 1.0f;
    out[2]  = ((float)nc.c1_class / 7.5f) - 1.0f;
    out[3]  = ((float)nc.c2_class / 7.5f) - 1.0f;
    out[4]  = ml * 2.0f - 1.0f;
    out[5]  = col64 * 2.0f - 1.0f;
    out[6]  = col16 * 2.0f - 1.0f;
    out[7]  = wl * 2.0f - 1.0f;
    out[8]  = ((float)nc.sep / 127.5f) - 1.0f;
    out[9]  = nc.is_b2 ? 1.0f : -1.0f;
    out[10] = nc.after_tok2 ? 1.0f : -1.0f;
    out[11] = ((float)std::min(nc.tok_state, 7) / 3.5f) - 1.0f;
    out[12] = tcol32 * 2.0f - 1.0f;
    out[13] = ((float)std::min(nc.pos & 1023u, 1023u) / 511.5f) - 1.0f;
    out[14] = ((float)nc.c3 / 127.5f) - 1.0f;
    out[15] = ((float)nc.c4 / 127.5f) - 1.0f;
    if constexpr (PIPR_NEURAL_SDIM > 16) {
        // Dual-stream byte/word evidence: exact copy regime, copy-break recency,
        // adaptive-CM uncertainty, and a short positional phase.  These are all
        // causal scalar cues; token/word identity itself enters through the
        // online embedding stream below.
        out[16] = nc.match_len > 0 ? 1.0f : -1.0f;
        out[17] = nc.match_state >= 3 ? 1.0f : -1.0f;
        out[18] = ((float)std::min(nc.uncertainty_q8, 4096) / 2048.0f) - 1.0f;
        out[19] = (nc.pos & 1u) ? 1.0f : -1.0f;
        out[20] = (nc.pos & 2u) ? 1.0f : -1.0f;
        out[21] = (nc.pos & 4u) ? 1.0f : -1.0f;
        if constexpr (PIPR_NEURAL_SDIM > 22) {
            out[22] = ((float)nc.c5 / 127.5f) - 1.0f;
            out[23] = ((float)nc.c6 / 127.5f) - 1.0f;
        }
    }
}

// Continuous multi-scale random-feature map.  Elementwise products are cheap
// hyperdimensional bindings for order-2/order-3 byte context; word hashes and
// numeric structural state are mixed into the same D-dimensional vector.
static inline void neural_delta_features(const NeuralContext &nc, float *out, int D) noexcept {
    const float *a1 = &G_NPROJ.pa[(size_t)nc.c1 * 64];
    const float *b2 = &G_NPROJ.pb[(size_t)nc.c2 * 64];
    const float *c3 = &G_NPROJ.pc[(size_t)nc.c3 * 64];
    const float *a4 = &G_NPROJ.pa[(size_t)nc.c4 * 64];
    const float *b5 = &G_NPROJ.pb[(size_t)nc.c5 * 64];
    uint32_t wi = (uint32_t)(neural_hash64(nc.w0 ^ 0x77d19b21f00dULL) & 255u);
    uint32_t wj = (uint32_t)(neural_hash64(nc.w0 ^ (nc.w1 * 0x9e3779b97f4a7c15ULL) ^ 0x51f15eedULL) & 255u);
    const float *w0v = &G_NPROJ.pw[(size_t)wi * 64];
    const float *w1v = &G_NPROJ.pw[(size_t)wj * 64];

    float sv[8];
    sv[0] = ((float)nc.c1_class / 7.5f) - 1.0f;
    sv[1] = ((float)std::min(nc.match_len, 128) / 64.0f) - 1.0f;
    sv[2] = ((float)(nc.col & 63) / 31.5f) - 1.0f;
    sv[3] = ((float)std::min(nc.wlen, 31) / 15.5f) - 1.0f;
    sv[4] = nc.is_b2 ? 1.0f : -1.0f;
    sv[5] = nc.after_tok2 ? 1.0f : -1.0f;
    sv[6] = ((float)std::min(nc.tok_state, 7) / 3.5f) - 1.0f;
    sv[7] = ((float)nc.sep / 127.5f) - 1.0f;

    for (int j = 0; j < D; ++j) {
        float a = a1[j], b = b2[j], c = c3[j];
        float v = 0.22f * a + 0.15f * b + 0.10f * c
                + 0.95f * a * b + 0.72f * b * c + 1.10f * a * b * c
                + 0.48f * c3[j] * a4[j] + 0.30f * a4[j] * b5[j]
                + 0.28f * w0v[j] + 0.14f * w1v[j] + 0.42f * w0v[j] * w1v[j];
        float sign = (j & 8) ? -1.0f : 1.0f;
        v += sign * (0.12f + 0.015f * (float)(j & 3)) * sv[j & 7];
        // Keep ||k|| roughly O(1); the unnormalized hypervector otherwise has
        // norm ~sqrt(D), which makes the delta rule effectively lr*D and clips.
        out[j] = std::clamp(0.115f * v, -1.0f, 1.0f);
    }
}

static inline uint32_t cache2_part(uint8_t c1, uint8_t c2, uint8_t c3) noexcept {
#if PIPR_CACHE2_ORDER >= 3
    const uint32_t x = (uint32_t)c1 | ((uint32_t)c2 << 8) | ((uint32_t)c3 << 16);
    return neural_hash32(x) & (uint32_t)(PIPR_CACHE2_PARTS - 1);
#else
    (void)c3;
#if PIPR_CACHE2_PARTS == 256
    return (uint8_t)((unsigned)c1 * 31u + (unsigned)c2 * 17u);
#else
    const uint32_t x = (uint32_t)c1 | ((uint32_t)c2 << 8);
    return neural_hash32(x) & (uint32_t)(PIPR_CACHE2_PARTS - 1);
#endif
#endif
}


[[maybe_unused]] static inline uint32_t cache3_part(const NeuralContext &nc) noexcept {
#if PIPR_CACHE3_CTX == 1
    const uint64_t x = nc.w0 ^ ((uint64_t)nc.sep << 56) ^
                       ((uint64_t)(nc.wlen & 31) << 48) ^ 0x9f4a7c15d33bULL;
    return (uint32_t)(neural_hash64(x) & (uint64_t)(PIPR_CACHE3_PARTS - 1));
#elif PIPR_CACHE3_CTX == 2
    const uint64_t x = ((uint64_t)nc.stem * 0x9e3779b97f4a7c15ULL) ^
                       ((uint64_t)nc.c1 << 32) ^ 0x57eaa51c9f3dULL;
    return (uint32_t)(neural_hash64(x) & (uint64_t)(PIPR_CACHE3_PARTS - 1));
#elif PIPR_CACHE3_CTX == 3
    const uint64_t x = ((uint64_t)nc.stem * 0x9e3779b97f4a7c15ULL) ^
                       ((uint64_t)nc.stem2 * 0xbf58476d1ce4e5b9ULL) ^
                       ((uint64_t)nc.c1 << 32) ^ 0x51f15eeda7c3ULL;
    return (uint32_t)(neural_hash64(x) & (uint64_t)(PIPR_CACHE3_PARTS - 1));
#elif PIPR_CACHE3_CTX == 4 || PIPR_CACHE3_CTX == 5
    // Hybrid long-range memory: word/identifier stems use one half of the
    // table, while all other bytes use a high-order raw-byte context in the
    // other half.  This keeps the semantic cache active on binary inputs where
    // there is no portable word-stem structure to exploit.
    constexpr uint32_t half = (uint32_t)PIPR_CACHE3_PARTS >> 1;
    if (nc.stem != 0) {
        const uint64_t x = ((uint64_t)nc.stem * 0x9e3779b97f4a7c15ULL) ^
                           ((uint64_t)nc.c1 << 32) ^ 0x57eaa51c9f3dULL;
        return (uint32_t)(neural_hash64(x) & (uint64_t)(half - 1));
    }
    if constexpr (PIPR_CACHE3_CTX == 5) {
        const uint32_t x = (uint32_t)nc.c1 | ((uint32_t)nc.c2 << 8) |
                           ((uint32_t)nc.c3 << 16) | ((uint32_t)nc.c4 << 24);
        return half + (neural_hash32(x) & (half - 1));
    }
    const uint32_t x = (uint32_t)nc.c1 | ((uint32_t)nc.c2 << 8) | ((uint32_t)nc.c3 << 16);
    return half + (neural_hash32(x ^ 0x9e3779b9u) & (half - 1));
#else
    const uint32_t x = (uint32_t)nc.c1 | ((uint32_t)nc.c2 << 8) | ((uint32_t)nc.c3 << 16);
    return neural_hash32(x) & (uint32_t)(PIPR_CACHE3_PARTS - 1);
#endif
}

static inline bool cache3_context_active(const NeuralContext &nc) noexcept {
    if constexpr (PIPR_CACHE3_CTX == 4 || PIPR_CACHE3_CTX == 5) return true;
    else if constexpr (PIPR_CACHE3_CTX >= 2) return nc.stem != 0;
    else return true;
}

// Compact online byte-MGU with trainable previous-byte embeddings, direct
// gate embeddings, a diagonal-plus-low-rank recurrent path, and selective
// truncated-BPTT chunks.  Only bytes whose byte-level neural cross-entropy
// exceeds the surprise gate contribute direct output gradients; chunks
// containing no such bytes skip all backward work.
class OnlineByteMgu {
public:
    explicit OnlineByteMgu(const NeuralLaneConfig &cfg)
        : H_(std::clamp<int>((int)cfg.hidden & ~3, 16, 96)),
          K_(std::clamp<int>((int)cfg.bptt, 2, 48)),
          R_(std::clamp<int>((int)cfg.dim & ~3, 8, 32)),
          OR_(R_),
          cfg_(cfg), surp_thresh_(cfg.surp_q4 * 0.25f), base_lr_(cfg.lr_x1000 * 0.001f) {
        Rng rng(0x4d47555f4f4e4c49ULL ^ ((uint64_t)H_ << 24) ^ ((uint64_t)R_ << 8) ^ K_);
        const float v_init = 0.002f;
        auto init_rand = [&](std::vector<float> &a, size_t n, float scale) {
            a.resize(n);
            for (float &x : a) x = rng.uniform(-scale, scale);
        };

        // Direct per-byte gate embeddings: no dense byte-embedding input matrix.
        // This is both the fastneural proven input form and a 3x reduction of
        // input-mixing work compared with dense D-wide input matrices.
        init_rand(Ef_, (size_t)256 * H_, 0.10f * (float)PIPR_MGU_EMB_SCALE);
        init_rand(Eg_, (size_t)256 * H_, 0.10f * (float)PIPR_MGU_EMB_SCALE);
        vEf_.assign(Ef_.size(), v_init); vEg_.assign(Eg_.size(), v_init);
        gEf_.assign(Ef_.size(), 0.0f);   gEg_.assign(Eg_.size(), 0.0f);
        if (cfg_.use_multi_embeddings()) {
            for (int e = 0; e < 3; ++e) {
                init_rand(Emg_[e], (size_t)256 * H_, 0.08f * (float)PIPR_MGU_EMB_SCALE);
                vEmg_[e].assign(Emg_[e].size(), v_init);
                gEmg_[e].assign(Emg_[e].size(), 0.0f);
            }
        }
        if (cfg_.use_ngram_embeddings()) {
            init_rand(Ebg_, (size_t)1024 * H_, 0.06f * (float)PIPR_MGU_EMB_SCALE);
            init_rand(Etg_, (size_t)2048 * H_, 0.05f * (float)PIPR_MGU_EMB_SCALE);
            vEbg_.assign(Ebg_.size(), v_init); vEtg_.assign(Etg_.size(), v_init);
            gEbg_.assign(Ebg_.size(), 0.0f);   gEtg_.assign(Etg_.size(), 0.0f);
        }

        // Continuous structural side information (16 dimensions only).
        float ss = 0.35f / 4.0f;
        init_rand(Wsf_, (size_t)PIPR_NEURAL_SDIM * H_, ss);
        init_rand(Wsg_, (size_t)PIPR_NEURAL_SDIM * H_, ss);
        vWsf_.assign(Wsf_.size(), v_init); vWsg_.assign(Wsg_.size(), v_init);
        gWsf_.assign(Wsf_.size(), 0.0f);   gWsg_.assign(Wsg_.size(), 0.0f);

        // Diagonal-plus-rank-R recurrent operator shared by both gates.
        float sp = (0.40f * (float)PIPR_MGU_REC_SCALE) / std::sqrt((float)H_);
        float sq = (0.40f * (float)PIPR_MGU_REC_SCALE) / std::sqrt((float)R_);
        init_rand(P_, (size_t)H_ * R_, sp);
        init_rand(Q_, (size_t)R_ * 2 * H_, sq);
        vP_.assign(P_.size(), v_init); vQ_.assign(Q_.size(), v_init);
        gP_.assign(P_.size(), 0.0f);   gQ_.assign(Q_.size(), 0.0f);
        init_rand(dfdiag_, (size_t)H_, 0.10f * (float)PIPR_MGU_REC_SCALE);
        init_rand(dgdiag_, (size_t)H_, 0.10f * (float)PIPR_MGU_REC_SCALE);
        vdfdiag_.assign(H_, v_init); vdgdiag_.assign(H_, v_init);
        gdfdiag_.assign(H_, 0.0f);   gdgdiag_.assign(H_, 0.0f);

        bf_.assign(H_, 0.0f); bg_.assign(H_, 0.0f);
        vbf_.assign(H_, v_init); vbg_.assign(H_, v_init);
        gbf_.assign(H_, 0.0f); gbg_.assign(H_, 0.0f);
        for (int i = 0; i < H_; ++i)
            bf_[i] = (float)PIPR_MGU_BF_LO +
                     ((float)PIPR_MGU_BF_HI - (float)PIPR_MGU_BF_LO) *
                     (float)i / (float)std::max(1, H_ - 1);

        // Rank-16 factorized byte-output head: h -> z(16) -> logits(256).
        float so1 = 0.18f / std::sqrt((float)H_);
        float so2 = 0.18f / std::sqrt((float)OR_);
        init_rand(Uo_, (size_t)H_ * OR_, so1);
        init_rand(Vo_, (size_t)OR_ * 256, so2);
        vUo_.assign(Uo_.size(), v_init); vVo_.assign(Vo_.size(), v_init);
        gUo_.assign(Uo_.size(), 0.0f);   gVo_.assign(Vo_.size(), 0.0f);
        bz_.assign(OR_, 0.0f); vbz_.assign(OR_, v_init); gbz_.assign(OR_, 0.0f);
        bo_.assign(256, 0.0f); vbo_.assign(256, v_init); gbo_.assign(256, 0.0f);

        // Autoregressive 16x16 factored byte head.  Only the actual high
        // nibble's low-head slice is evaluated once the first four bits are
        // causally known; this preserves exact arithmetic coding semantics
        // while avoiding the 256-way softmax/tree entirely.
        if (cfg_.use_factored_output()) {
            float soh = (0.22f * (float)PIPR_MGU_OUT_SCALE) / std::sqrt((float)H_);
            init_rand(Whi_, (size_t)H_ * 16, soh);
            init_rand(Wlo_, (size_t)16 * H_ * 16, soh);
            vWhi_.assign(Whi_.size(), v_init); vWlo_.assign(Wlo_.size(), v_init);
            gWhi_.assign(Whi_.size(), 0.0f);   gWlo_.assign(Wlo_.size(), 0.0f);
            bhi_.assign(16, 0.0f); vbhi_.assign(16, v_init); gbhi_.assign(16, 0.0f);
            blo_.assign(256, 0.0f); vblo_.assign(256, v_init); gblo_.assign(256, 0.0f);
        }
        if (PIPR_NEURAL_RESIDUAL && cfg_.use_factored_output()) {
            Rhi_.assign((size_t)256 * 16, 0.0f);
            Rlo_.assign((size_t)256 * 256, 0.0f);
            vRhi_.assign(Rhi_.size(), v_init);
            vRlo_.assign(Rlo_.size(), v_init);
            if constexpr (PIPR_NEURAL_RESIDUAL >= 2) {
                Rthi_.assign((size_t)2048 * 16, 0.0f);
                Rtlo_.assign((size_t)2048 * 256, 0.0f);
                vRthi_.assign(Rthi_.size(), v_init);
                vRtlo_.assign(Rtlo_.size(), v_init);
            }
        }

        if constexpr (PIPR_NEURAL_OPT == 1) {
            mWsf_.assign(Wsf_.size(), 0.0f); mWsg_.assign(Wsg_.size(), 0.0f);
            mP_.assign(P_.size(), 0.0f);       mQ_.assign(Q_.size(), 0.0f);
            mdfdiag_.assign(H_, 0.0f);         mdgdiag_.assign(H_, 0.0f);
            mbf_.assign(H_, 0.0f);             mbg_.assign(H_, 0.0f);
            mUo_.assign(Uo_.size(), 0.0f);     mVo_.assign(Vo_.size(), 0.0f);
            mbz_.assign(OR_, 0.0f);            mbo_.assign(256, 0.0f);
            if (cfg_.use_factored_output()) {
                mWhi_.assign(Whi_.size(), 0.0f); mWlo_.assign(Wlo_.size(), 0.0f);
                mbhi_.assign(16, 0.0f);          mblo_.assign(256, 0.0f);
            }
        }

        h_.assign(H_, 0.0f);
        hout_.assign(H_, 0.0f);
        if constexpr (PIPR_STATE_MEM != 0) {
            if constexpr ((PIPR_STATE_MEM & 1) != 0 && PIPR_CACHE3_MODE != 0)
                c3state_.assign((size_t)PIPR_CACHE3_PARTS * PIPR_CACHE3_SLOTS * H_, 0.0f);
            if constexpr ((PIPR_STATE_MEM & 2) != 0 && PIPR_ATTN_MODE != 0)
                attnstate_.assign((size_t)PIPR_ATTN_SLOTS * H_, 0.0f);
        }
        s16_.assign(PIPR_NEURAL_SDIM, 0.0f);
        pref_.assign(H_, 0.0f); preg_.assign(H_, 0.0f);
        zlow_.assign(R_, 0.0f); qlow_.assign(2 * H_, 0.0f);
        logits_.assign(256, 0.0f); probs_.assign(256, 0.0f);
        zout_.assign(OR_, 0.0f); dzout_.assign(OR_, 0.0f);
        dlog_.assign(256, 0.0f);
        df_.assign(H_, 0.0f); dg_.assign(H_, 0.0f);
        dqlow_.assign(2 * H_, 0.0f); dzlow_.assign(R_, 0.0f);
        dhcur_.assign(H_, 0.0f); dhnext_.assign(H_, 0.0f);

        hist_s_.assign((size_t)K_ * PIPR_NEURAL_SDIM, 0.0f);
        hist_hp_.assign((size_t)K_ * H_, 0.0f);
        hist_zlow_.assign((size_t)K_ * R_, 0.0f);
        hist_f_.assign((size_t)K_ * H_, 0.0f);
        hist_g_.assign((size_t)K_ * H_, 0.0f);
        hist_h_.assign((size_t)K_ * H_, 0.0f);
        hist_p_.assign((size_t)K_ * 256, 0.0f);
        hist_zout_.assign((size_t)K_ * OR_, 0.0f);
        if (cfg_.use_factored_output()) {
            hist_phi_.assign((size_t)K_ * 16, 0.0f);
            hist_plo_.assign((size_t)K_ * 16, 0.0f);
            hist_dhi_.assign((size_t)K_ * 16, 0.0f);
            hist_dlo_.assign((size_t)K_ * 16, 0.0f);
        }
        hist_dq_.assign((size_t)K_ * 2 * H_, 0.0f);
        hist_dzlow_.assign((size_t)K_ * R_, 0.0f);
        packH_.assign((size_t)K_ * H_, 0.0f);
        packD_.assign((size_t)K_ * 16, 0.0f);
        hist_target_.assign(K_, 0);
        hist_c1_.assign(K_, 0);
        hist_c2_.assign(K_, 0);
        hist_c3_.assign(K_, 0);
        hist_c4_.assign(K_, 0);
        hist_bg_.assign(K_, 0);
        hist_tg_.assign(K_, 0);
        hist_train_.assign(K_, 0);
        hist_conf_.assign(K_, 0);
    }

    inline void start_byte(const NeuralContext &nc) noexcept {
        output_active_ = true;
        if (cfg_.use_match_focus() && nc.match_len >= 6) {
            output_active_ = false;
            return;
        }
        int k = step_k_;
        hist_c1_[k] = nc.c1;
        hist_c2_[k] = nc.c2;
        hist_c3_[k] = nc.c3;
        hist_c4_[k] = nc.c4;
        uint16_t bg_idx = (uint16_t)(neural_hash32((uint32_t)nc.c1 | ((uint32_t)nc.c2 << 8)) & 1023u);
        uint16_t tg_idx = (uint16_t)(neural_hash32((uint32_t)nc.c1 | ((uint32_t)nc.c2 << 8) | ((uint32_t)nc.c3 << 16)) & 2047u);
        hist_bg_[k] = bg_idx;
        hist_tg_[k] = tg_idx;
        neural_struct16(nc, s16_.data());
        std::memcpy(&hist_s_[(size_t)k * PIPR_NEURAL_SDIM], s16_.data(), PIPR_NEURAL_SDIM * sizeof(float));
        float *hp = &hist_hp_[(size_t)k * H_];
        std::memcpy(hp, h_.data(), (size_t)H_ * sizeof(float));

        // Low-rank recurrent path: z=P h, [q_f;q_g]=Q z.
        matvec_tinput_add_f32(P_.data(), h_.data(), nullptr, zlow_.data(), R_, H_);
        std::memcpy(&hist_zlow_[(size_t)k * R_], zlow_.data(), (size_t)R_ * sizeof(float));
        cur_c1_ = nc.c1;
        cur_c2_ = nc.c2;
        cur_c3_ = nc.c3;
        cur_w0_ = nc.w0;
        cur_sep_ = nc.sep;
        cur_wlen_ = nc.wlen;
        cur_stem_ = nc.stem;
        cur_stem2_ = nc.stem2;
        cur_tokid_ = nc.tokid;
#if PIPR_CACHE_PARTITION == 1
        cur_cache_part_ = (uint8_t)((unsigned)nc.c1 * 31u + (unsigned)nc.c2 * 17u);
#else
        cur_cache_part_ = nc.c1;
#endif
        if (R_ >= 16) {
            const float zinv = 1.0f / std::sqrt(dot16_f32(zlow_.data(), zlow_.data()) + 1e-6f);
            cache_.query_prenormalized(cur_cache_part_, zlow_.data(), zinv);
#if PIPR_CACHE2_MODE == 1
            cache2_.query_prenormalized(cache2_part(nc.c1, nc.c2, nc.c3), zlow_.data(), zinv);
#elif PIPR_CACHE2_MODE == 2
            cache2_.query_prenormalized(nc.c1, zlow_.data(), zinv);
#elif PIPR_CACHE2_MODE == 3
            cache2_.query_prenormalized(nc.c1, zlow_.data(), zinv);
#endif
            if constexpr (PIPR_CACHE3_MODE != 0) {
                if (cache3_context_active(nc)) cache3_.query_prenormalized(cache3_part(nc), zlow_.data(), zinv);
                else cache3_.clear();
            }
            if constexpr (PIPR_ATTN_MODE != 0) {
                attn_.query_prenormalized(0, zlow_.data(), zinv);
            }
        }
        matvec_tinput_add_f32(Q_.data(), zlow_.data(), nullptr, qlow_.data(), 2 * H_, R_);

        // Structural input matrices include the static gate biases.  The direct
        // byte embeddings and diagonal recurrent terms are fused into the
        // activation loop below, avoiding two more H-wide memory passes.
        matvec_tinput_add_f32(Wsf_.data(), s16_.data(), bf_.data(), pref_.data(), H_, PIPR_NEURAL_SDIM);
        matvec_tinput_add_f32(Wsg_.data(), s16_.data(), bg_.data(), preg_.data(), H_, PIPR_NEURAL_SDIM);

        const float *ef = (nc.pos == 0) ? nullptr : &Ef_[(size_t)nc.c1 * H_];
        const float *eg = (nc.pos == 0) ? nullptr : &Eg_[(size_t)nc.c1 * H_];
        const float *e2 = cfg_.use_multi_embeddings() ? &Emg_[0][(size_t)nc.c2 * H_] : nullptr;
        const float *e3 = cfg_.use_multi_embeddings() ? &Emg_[1][(size_t)nc.c3 * H_] : nullptr;
        const float *e4 = cfg_.use_multi_embeddings() ? &Emg_[2][(size_t)nc.c4 * H_] : nullptr;
        const float *ebg = cfg_.use_ngram_embeddings() ? &Ebg_[(size_t)bg_idx * H_] : nullptr;
        const float *etg = cfg_.use_ngram_embeddings() ? &Etg_[(size_t)tg_idx * H_] : nullptr;
        float *hf = &hist_f_[(size_t)k * H_];
        float *hg = &hist_g_[(size_t)k * H_];
        float *hh = &hist_h_[(size_t)k * H_];
#if PIPR_NEON
        const float32x4_t ones = vdupq_n_f32(1.0f);
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int i = 0; i < H_; i += 4) {
            float32x4_t hv = vld1q_f32(h_.data() + i);
            float32x4_t efv = ef ? vld1q_f32(ef + i) : zero;
            float32x4_t egv = eg ? vld1q_f32(eg + i) : zero;
            if (e2) {
                egv = vaddq_f32(egv, vld1q_f32(e2 + i));
                egv = vaddq_f32(egv, vaddq_f32(vld1q_f32(e3 + i), vld1q_f32(e4 + i)));
            }
            if (ebg) egv = vaddq_f32(egv, vaddq_f32(vld1q_f32(ebg + i), vld1q_f32(etg + i)));
            float32x4_t pf = vaddq_f32(vld1q_f32(pref_.data() + i), vld1q_f32(qlow_.data() + i));
            float32x4_t pg = vaddq_f32(vld1q_f32(preg_.data() + i), vld1q_f32(qlow_.data() + H_ + i));
            pf = vaddq_f32(pf, efv);
            pg = vaddq_f32(pg, egv);
            pf = vfmaq_f32(pf, vld1q_f32(dfdiag_.data() + i), hv);
            pg = vfmaq_f32(pg, vld1q_f32(dgdiag_.data() + i), hv);
            float32x4_t f = fast_sigmoid_v4(pf);
            float32x4_t g = fast_tanh_v4(pg);
            float32x4_t hn = vfmaq_f32(vmulq_f32(f, hv), vsubq_f32(ones, f), g);
            vst1q_f32(hf + i, f);
            vst1q_f32(hg + i, g);
            vst1q_f32(h_.data() + i, hn);
            vst1q_f32(hh + i, hn);
        }
#else
        for (int i = 0; i < H_; ++i) {
            float pf = pref_[i] + qlow_[i] + (ef ? ef[i] : 0.0f) + dfdiag_[i] * h_[i];
            float pg = preg_[i] + qlow_[H_ + i] + (eg ? eg[i] : 0.0f) + dgdiag_[i] * h_[i];
            if (e2) pg += e2[i] + e3[i] + e4[i];
            if (ebg) pg += ebg[i] + etg[i];
            float f = 1.0f / (1.0f + std::exp(-std::clamp(pf, -20.0f, 20.0f)));
            float g = std::tanh(std::clamp(pg, -20.0f, 20.0f));
            float hn = f * h_[i] + (1.0f - f) * g;
            hf[i] = f; hg[i] = g; h_[i] = hn; hh[i] = hn;
        }
#endif

        std::memcpy(hout_.data(), h_.data(), (size_t)H_ * sizeof(float));
        if constexpr (PIPR_STATE_MEM != 0) {
            constexpr float beta = (float)PIPR_STATE_BETA;
            constexpr float minw = (float)PIPR_STATE_MINW;
            if constexpr ((PIPR_STATE_MEM & 1) != 0 && PIPR_CACHE3_MODE != 0) {
                const int bs = cache3_.best_slot();
                if (bs >= 0 && cache3_.best_weight() >= minw && !c3state_.empty()) {
                    const size_t off = ((size_t)cache3_.cur_part() * PIPR_CACHE3_SLOTS + (size_t)bs) * (size_t)H_;
                    const float *ms = &c3state_[off];
                    const float scale = beta * cache3_.best_weight();
                    for (int i = 0; i < H_; ++i) hout_[i] += scale * ms[i];
                }
            }
            if constexpr ((PIPR_STATE_MEM & 2) != 0 && PIPR_ATTN_MODE != 0) {
                const int bs = attn_.best_slot();
                if (bs >= 0 && attn_.best_weight() >= minw && !attnstate_.empty()) {
                    const float *ms = &attnstate_[(size_t)bs * (size_t)H_];
                    const float scale = beta * attn_.best_weight();
                    for (int i = 0; i < H_; ++i) hout_[i] += scale * ms[i];
                }
            }
            std::memcpy(&hist_h_[(size_t)k * H_], hout_.data(), (size_t)H_ * sizeof(float));
        }

        // In match-focus mode the recurrent state still advances causally on
        // every byte, but the expensive byte head/softmax/tree and all training
        // are reserved for no-match or early-match positions.  Long-copy
        // interiors are exactly where the CM copy lane is already nearly free.
        if (cfg_.use_factored_output()) {
            matvec_tinput_add_f32(Whi_.data(), hout_.data(), bhi_.data(), logits_.data(), 16, H_);
            if (PIPR_NEURAL_RESIDUAL) {
                const float *rh = &Rhi_[(size_t)nc.c1 * 16];
                for (int c = 0; c < 16; ++c) logits_[c] += rh[c];
                if constexpr (PIPR_NEURAL_RESIDUAL >= 2) {
                    const float *rt = &Rthi_[(size_t)tg_idx * 16];
                    for (int c = 0; c < 16; ++c) logits_[c] += rt[c];
                }
            }
            softmax_f32(logits_.data(), phi_.data(), 16);
            std::memcpy(&hist_phi_[(size_t)k * 16], phi_.data(), 16 * sizeof(float));
            build16(phi_.data());
            low_ready_ = false;
        } else {
            matvec_tinput_add_f32(Uo_.data(), hout_.data(), bz_.data(), zout_.data(), OR_, H_);
            std::memcpy(&hist_zout_[(size_t)k * OR_], zout_.data(), (size_t)OR_ * sizeof(float));
            matvec_tinput_add_f32(Vo_.data(), zout_.data(), bo_.data(), logits_.data(), 256, OR_);
            softmax_f32(logits_.data(), probs_.data(), 256);
            std::memcpy(&hist_p_[(size_t)k * 256], probs_.data(), 256 * sizeof(float));
            tree_.build(probs_.data());
        }
    }

    inline void start_low_nibble(int hi) noexcept {
        cache_.start_low_nibble(hi);
#if PIPR_CACHE2_MODE
        cache2_.start_low_nibble(hi);
#endif
        if constexpr (PIPR_CACHE3_MODE != 0) cache3_.start_low_nibble(hi);
        if constexpr (PIPR_ATTN_MODE != 0) attn_.start_low_nibble(hi);
        if (!output_active_ || !cfg_.use_factored_output() || low_ready_) return;
        int k = step_k_;
        const float *wr = &Wlo_[(size_t)hi * H_ * 16];
        const float *br = &blo_[(size_t)hi * 16];
        matvec_tinput_add_f32(wr, hout_.data(), br, logits_.data(), 16, H_);
        if (PIPR_NEURAL_RESIDUAL) {
            const float *rl = &Rlo_[((size_t)cur_c1_ * 16 + (size_t)hi) * 16];
            for (int c = 0; c < 16; ++c) logits_[c] += rl[c];
            if constexpr (PIPR_NEURAL_RESIDUAL >= 2) {
                const float *rt = &Rtlo_[((size_t)hist_tg_[k] * 16 + (size_t)hi) * 16];
                for (int c = 0; c < 16; ++c) logits_[c] += rt[c];
            }
        }
        softmax_f32(logits_.data(), plo_.data(), 16);
        std::memcpy(&hist_plo_[(size_t)k * 16], plo_.data(), 16 * sizeof(float));
        build16(plo_.data());
        low_ready_ = true;
    }

    inline int16_t predict_bit(int bit_idx, int hi) noexcept {
        if (!output_active_) return 0;
        if (cfg_.use_factored_output()) {
            if (bit_idx == 4) start_low_nibble(hi);
            return neural_stretch_prob(tree16_[(tree16_node_ << 1) | 1] / tree16_[tree16_node_]);
        }
        return neural_stretch_prob(tree_.p1());
    }

    inline void update_bit(int bit) noexcept {
        if (!output_active_) return;
        cache_.update_bit(bit);
#if PIPR_CACHE2_MODE
        cache2_.update_bit(bit);
#endif
        if constexpr (PIPR_CACHE3_MODE != 0) cache3_.update_bit(bit);
        if constexpr (PIPR_ATTN_MODE != 0) attn_.update_bit(bit);
        if (cfg_.use_factored_output()) tree16_node_ = (tree16_node_ << 1) | bit;
        else tree_.update(bit);
    }

    inline int16_t cache_predict_bit(int bit_idx) const noexcept { return cache_.predict_bit(bit_idx); }
    inline int16_t cache2_predict_bit(int bit_idx) const noexcept {
#if PIPR_CACHE2_MODE
        return cache2_.predict_bit(bit_idx);
#else
        (void)bit_idx;
        return 0;
#endif
    }


    inline int16_t cache3_predict_bit(int bit_idx) const noexcept {
        if constexpr (PIPR_CACHE3_MODE != 0) return cache3_.predict_bit(bit_idx);
        (void)bit_idx;
        return 0;
    }

    inline int16_t attn_predict_bit(int bit_idx) const noexcept {
        if constexpr (PIPR_ATTN_MODE != 0) return attn_.predict_bit(bit_idx);
        (void)bit_idx;
        return 0;
    }

    inline void end_byte(uint8_t actual) noexcept {
        if (!output_active_) return;
        int k = step_k_;
        hist_target_[k] = actual;
        cache_.record_byte(cur_cache_part_, actual);
#if PIPR_CACHE2_MODE == 1
        cache2_.record_byte(cache2_part(cur_c1_, cur_c2_, cur_c3_), actual);
#elif PIPR_CACHE2_MODE == 2 || PIPR_CACHE2_MODE == 3
        cache2_.record_byte(cur_c1_, actual);
#endif
        if constexpr (PIPR_CACHE3_MODE != 0) {
            NeuralContext nc3{};
            nc3.c1 = cur_c1_; nc3.c2 = cur_c2_; nc3.c3 = cur_c3_;
            nc3.w0 = cur_w0_; nc3.sep = cur_sep_;
            nc3.wlen = cur_wlen_;
            nc3.stem = cur_stem_; nc3.stem2 = cur_stem2_; nc3.tokid = cur_tokid_;
            if constexpr (PIPR_CACHE3_CTX >= 2) {
                if (cache3_context_active(nc3)) {
                    const int slot = cache3_.record_byte(cache3_part(nc3), actual);
                    if constexpr ((PIPR_STATE_MEM & 1) != 0) {
                        if (!c3state_.empty()) {
                            const size_t off = ((size_t)cache3_part(nc3) * PIPR_CACHE3_SLOTS + (size_t)slot) * (size_t)H_;
                            std::memcpy(&c3state_[off], h_.data(), (size_t)H_ * sizeof(float));
                        }
                    }
                }
            } else {
                const int slot = cache3_.record_byte(cache3_part(nc3), actual);
                if constexpr ((PIPR_STATE_MEM & 1) != 0) {
                    if (!c3state_.empty()) {
                        const size_t off = ((size_t)cache3_part(nc3) * PIPR_CACHE3_SLOTS + (size_t)slot) * (size_t)H_;
                        std::memcpy(&c3state_[off], h_.data(), (size_t)H_ * sizeof(float));
                    }
                }
            }
        }
        if constexpr (PIPR_ATTN_MODE != 0) {
            const int slot = attn_.record_byte(0, actual);
            if constexpr ((PIPR_STATE_MEM & 2) != 0) {
                if (!attnstate_.empty())
                    std::memcpy(&attnstate_[(size_t)slot * (size_t)H_], h_.data(), (size_t)H_ * sizeof(float));
            }
        }
        float pb = cfg_.use_factored_output()
            ? std::max(phi_[actual >> 4] * plo_[actual & 15], 1e-7f)
            : std::max(probs_[actual], 1e-7f);
        float surp = -fast_log2f(pb);
        stats_.surprise_bits += surp;
        ++stats_.bytes;
        ++total_bytes_;
        bool high = surp > surp_thresh_;
        if (high) {
            ++stats_.gated_bytes;
            ++high_events_;
        }
        bool warm = cfg_.use_warmup() && total_bytes_ <= 1024;
        int stride = std::max<int>(1, (int)cfg_.reserved);
        bool stride_ok = (stride <= 1) || warm || ((high_events_ + stride - 1) % stride == 0);
        hist_train_[k] = ((high && stride_ok) || warm) ? 1 : 0;
        hist_conf_[k] = (PIPR_NEURAL_EMB_SKIP_Q8 > 0 &&
                         pb * 256.0f >= (float)PIPR_NEURAL_EMB_SKIP_Q8) ? 1 : 0;

        ++step_k_;
        if (step_k_ == K_) {
            int cnt = 0;
            for (int t = 0; t < K_; ++t) cnt += hist_train_[t];
            if (cnt > 0) {
                backward_chunk(cnt);
                ++stats_.update_chunks;
            } else {
                ++stats_.skipped_chunks;
            }
            step_k_ = 0;
        }
    }

    inline const NeuralLaneStats &stats() const noexcept { return stats_; }

private:
    inline void build16(const float *p) noexcept {
        for (int i = 0; i < 16; ++i) tree16_[16 + i] = p[i] + 1e-7f;
        for (int n = 15; n >= 1; --n)
            tree16_[n] = tree16_[n << 1] + tree16_[(n << 1) | 1];
        tree16_node_ = 1;
    }

    inline float current_lr() const noexcept {
        if (!cfg_.use_adaptive_lr()) return base_lr_;
        float s = 1.0f / std::sqrt(1.0f + (float)total_bytes_ * 2.5e-6f);
        return base_lr_ * std::max(s, 0.30f);
    }

    inline void backward_chunk(int train_count) noexcept {
        (void)train_count;
        const float scale = 1.0f / std::sqrt((float)K_);
        std::fill(dhnext_.begin(), dhnext_.end(), 0.0f);
        std::fill(hist_dq_.begin(), hist_dq_.end(), 0.0f);
        std::fill(hist_dzlow_.begin(), hist_dzlow_.end(), 0.0f);
        const float chunk_lr = current_lr();
        const float emb_lr085 = chunk_lr * (0.85f * (float)PIPR_NEURAL_EMB_LRMUL);
        const float emb_lr099 = chunk_lr * (0.99f * (float)PIPR_NEURAL_EMB_LRMUL);
        if (cfg_.use_factored_output()) {
            std::fill(hist_dhi_.begin(), hist_dhi_.end(), 0.0f);
            std::fill(hist_dlo_.begin(), hist_dlo_.end(), 0.0f);
        }
        for (int t = K_ - 1; t >= 0; --t) {
            const float *hp = &hist_hp_[(size_t)t * H_];
            const float *f = &hist_f_[(size_t)t * H_];
            const float *g = &hist_g_[(size_t)t * H_];
            const float *hh = &hist_h_[(size_t)t * H_];
            std::memcpy(dhcur_.data(), dhnext_.data(), (size_t)H_ * sizeof(float));

            if (hist_train_[t]) {
                uint8_t y = hist_target_[t];
                if (cfg_.use_factored_output()) {
                    const int hi = y >> 4;
                    const int lo = y & 15;
                    const float *ph = &hist_phi_[(size_t)t * 16];
                    const float *pl = &hist_plo_[(size_t)t * 16];
                    float *dhiv = &hist_dhi_[(size_t)t * 16];
                    float *dlov = &hist_dlo_[(size_t)t * 16];
                    for (int c = 0; c < 16; ++c) {
                        dhiv[c] = (ph[c] - (c == hi ? 1.0f : 0.0f)) * scale;
                        dlov[c] = (pl[c] - (c == lo ? 1.0f : 0.0f)) * scale;
                        gbhi_[c] += dhiv[c];
                        gblo_[hi * 16 + c] += dlov[c];
                    }
                    if (PIPR_NEURAL_RESIDUAL) {
                        const float res_lr = chunk_lr * (float)PIPR_NEURAL_RESIDUAL_LR;
                        const size_t c1h = (size_t)hist_c1_[t] * 16;
                        rmsprop_row_step_f32(&Rhi_[c1h], &vRhi_[c1h], dhiv, 16,
                                             res_lr, 0.99f, 1e-4f);
                        const size_t lrow = ((size_t)hist_c1_[t] * 16 + (size_t)hi) * 16;
                        rmsprop_row_step_f32(&Rlo_[lrow], &vRlo_[lrow], dlov, 16,
                                             res_lr, 0.99f, 1e-4f);
                        if constexpr (PIPR_NEURAL_RESIDUAL >= 2) {
                            const size_t ti = (size_t)hist_tg_[t];
                            rmsprop_row_step_f32(&Rthi_[ti * 16], &vRthi_[ti * 16], dhiv, 16,
                                                 res_lr, 0.99f, 1e-4f);
                            const size_t tlrow = (ti * 16 + (size_t)hi) * 16;
                            rmsprop_row_step_f32(&Rtlo_[tlrow], &vRtlo_[tlrow], dlov, 16,
                                                 res_lr, 0.99f, 1e-4f);
                        }
                    }
                    matvec_tinput_transpose_acc_f32(Whi_.data(), dhiv, dhcur_.data(), 16, H_);
                    matvec_tinput_transpose_acc_f32(&Wlo_[(size_t)hi * H_ * 16], dlov, dhcur_.data(), 16, H_);
                } else {
                    const float *pp = &hist_p_[(size_t)t * 256];
                    for (int c = 0; c < 256; ++c)
                        dlog_[c] = (pp[c] - (c == y ? 1.0f : 0.0f)) * scale;
                    const float *zz = &hist_zout_[(size_t)t * OR_];
                    std::memset(dzout_.data(), 0, (size_t)OR_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Vo_.data(), dlog_.data(), dzout_.data(), 256, OR_);
                    matvec_tinput_transpose_acc_f32(Uo_.data(), dzout_.data(), dhcur_.data(), OR_, H_);
                    outer_tinput_acc_f32(gVo_.data(), zz, dlog_.data(), 256, OR_);
                    outer_tinput_acc_f32(gUo_.data(), hh, dzout_.data(), OR_, H_);
                    for (int c = 0; c < 256; ++c) gbo_[c] += dlog_[c];
                    for (int c = 0; c < OR_; ++c) gbz_[c] += dzout_[c];
                }
            }

            bool nonzero = false;
            for (int i = 0; i < H_; ++i) nonzero |= (dhcur_[i] != 0.0f);
            if (!nonzero) continue;

#if PIPR_NEON
            const float32x4_t ones = vdupq_n_f32(1.0f);
            for (int i = 0; i < H_; i += 4) {
                float32x4_t dh = vld1q_f32(dhcur_.data() + i);
                float32x4_t fv = vld1q_f32(f + i);
                float32x4_t gv = vld1q_f32(g + i);
                float32x4_t hpv = vld1q_f32(hp + i);
                float32x4_t df = vmulq_f32(vmulq_f32(dh, vsubq_f32(hpv, gv)), vmulq_f32(fv, vsubq_f32(ones, fv)));
                float32x4_t dg = vmulq_f32(vmulq_f32(dh, vsubq_f32(ones, fv)), vsubq_f32(ones, vmulq_f32(gv, gv)));
                vst1q_f32(df_.data() + i, df);
                vst1q_f32(dg_.data() + i, dg);
                vst1q_f32(gbf_.data() + i, vaddq_f32(vld1q_f32(gbf_.data() + i), df));
                vst1q_f32(gbg_.data() + i, vaddq_f32(vld1q_f32(gbg_.data() + i), dg));
                vst1q_f32(gdfdiag_.data() + i, vfmaq_f32(vld1q_f32(gdfdiag_.data() + i), df, hpv));
                vst1q_f32(gdgdiag_.data() + i, vfmaq_f32(vld1q_f32(gdgdiag_.data() + i), dg, hpv));
            }
#else
            for (int i = 0; i < H_; ++i) {
                float dh = dhcur_[i];
                df_[i] = dh * (hp[i] - g[i]) * f[i] * (1.0f - f[i]);
                dg_[i] = dh * (1.0f - f[i]) * (1.0f - g[i] * g[i]);
                gbf_[i] += df_[i];
                gbg_[i] += dg_[i];
                gdfdiag_[i] += df_[i] * hp[i];
                gdgdiag_[i] += dg_[i] * hp[i];
            }
#endif

            // Direct byte-embedding and structural-input gradients.
            const bool prune_emb = (PIPR_NEURAL_EMB_SKIP_Q8 > 0) && hist_conf_[t] && !hist_train_[t];
            if (!prune_emb && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                uint8_t eb = hist_c1_[t];
                const float emb_lr = emb_lr085;
                rmsprop_row_step_f32(&Ef_[(size_t)eb * H_], &vEf_[(size_t)eb * H_], df_.data(), H_, emb_lr, 0.99f, 1e-4f);
                rmsprop_row_step_f32(&Eg_[(size_t)eb * H_], &vEg_[(size_t)eb * H_], dg_.data(), H_, emb_lr, 0.99f, 1e-4f);
            }
            if (!prune_emb && cfg_.use_multi_embeddings() && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                uint8_t b2v = hist_c2_[t], b3v = hist_c3_[t], b4v = hist_c4_[t];
                const float emb_lr = emb_lr085;
                float *wr[3] = {&Emg_[0][(size_t)b2v * H_], &Emg_[1][(size_t)b3v * H_], &Emg_[2][(size_t)b4v * H_]};
                float *vr[3] = {&vEmg_[0][(size_t)b2v * H_], &vEmg_[1][(size_t)b3v * H_], &vEmg_[2][(size_t)b4v * H_]};
                rmsprop_rowset_step_f32<3>(wr, vr, dg_.data(), H_, emb_lr, 0.99f, 1e-4f);
            }
            if (!prune_emb && cfg_.use_ngram_embeddings() && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                uint16_t bi = hist_bg_[t], ti = hist_tg_[t];
                const float emb_lr = emb_lr099;
                float *wr[2] = {&Ebg_[(size_t)bi * H_], &Etg_[(size_t)ti * H_]};
                float *vr[2] = {&vEbg_[(size_t)bi * H_], &vEtg_[(size_t)ti * H_]};
                rmsprop_rowset_step_f32<2>(wr, vr, dg_.data(), H_, emb_lr, 0.99f, 1e-4f);
            }
            float *dqhist = &hist_dq_[(size_t)t * 2 * H_];
            std::memcpy(dqhist, df_.data(), (size_t)H_ * sizeof(float));
            std::memcpy(dqhist + H_, dg_.data(), (size_t)H_ * sizeof(float));

            if (!cfg_.disable_recurrent_training()) {
                // Low-rank recurrent backward path.  q=[f;g], so dq is just the
                // concatenation of the two gate pre-activation gradients.
                std::memcpy(dqlow_.data(), df_.data(), (size_t)H_ * sizeof(float));
                std::memcpy(dqlow_.data() + H_, dg_.data(), (size_t)H_ * sizeof(float));
                std::memset(dzlow_.data(), 0, (size_t)R_ * sizeof(float));
                matvec_tinput_transpose_acc_f32(Q_.data(), dqlow_.data(), dzlow_.data(), 2 * H_, R_);
                std::memcpy(&hist_dzlow_[(size_t)t * R_], dzlow_.data(), (size_t)R_ * sizeof(float));

                std::memset(dhnext_.data(), 0, (size_t)H_ * sizeof(float));
                matvec_tinput_transpose_acc_f32(P_.data(), dzlow_.data(), dhnext_.data(), R_, H_);

#if PIPR_NEON
                for (int i = 0; i < H_; i += 4) {
                    float32x4_t dn = vfmaq_f32(vld1q_f32(dhnext_.data() + i), vld1q_f32(dhcur_.data() + i), vld1q_f32(f + i));
                    dn = vfmaq_f32(dn, vld1q_f32(dfdiag_.data() + i), vld1q_f32(df_.data() + i));
                    dn = vfmaq_f32(dn, vld1q_f32(dgdiag_.data() + i), vld1q_f32(dg_.data() + i));
                    dn = vmaxq_f32(vminq_f32(dn, vdupq_n_f32(2.0f)), vdupq_n_f32(-2.0f));
                    vst1q_f32(dhnext_.data() + i, dn);
                }
#else
                for (int i = 0; i < H_; ++i) {
                    float dn = dhnext_[i] + dhcur_[i] * f[i] + dfdiag_[i] * df_[i] + dgdiag_[i] * dg_[i];
                    dhnext_[i] = std::clamp(dn, -2.0f, 2.0f);
                }
#endif
            } else {
                std::memset(dhnext_.data(), 0, (size_t)H_ * sizeof(float));
            }
        }

        // All large weight-gradient outer products are accumulated here as
        // small L1-resident chunk GEMMs.  Rows are packed in forward order and
        // the GEMM walks them backwards, preserving the exact reverse-time FMA
        // sequence of the original per-byte outer products for every weight.
        if (cfg_.use_factored_output()) {
            int nt = 0;
            for (int t = 0; t < K_; ++t) if (hist_train_[t]) {
                std::memcpy(&packH_[(size_t)nt * H_], &hist_h_[(size_t)t * H_], (size_t)H_ * sizeof(float));
                std::memcpy(&packD_[(size_t)nt * 16], &hist_dhi_[(size_t)t * 16], 16 * sizeof(float));
                ++nt;
            }
            gemm_chunk_outer_selected_f32(gWhi_.data(), packH_.data(), packD_.data(), H_, 16, nt, H_, 16);
            for (int hi = 0; hi < 16; ++hi) {
                nt = 0;
                for (int t = 0; t < K_; ++t) if (hist_train_[t] && (hist_target_[t] >> 4) == hi) {
                    std::memcpy(&packH_[(size_t)nt * H_], &hist_h_[(size_t)t * H_], (size_t)H_ * sizeof(float));
                    std::memcpy(&packD_[(size_t)nt * 16], &hist_dlo_[(size_t)t * 16], 16 * sizeof(float));
                    ++nt;
                }
                gemm_chunk_outer_selected_f32(&gWlo_[(size_t)hi * H_ * 16], packH_.data(), packD_.data(), H_, 16, nt, H_, 16);
            }
        }
        if (!cfg_.disable_input_training()) {
            gemm_chunk_outer_selected_f32(gWsf_.data(), hist_s_.data(), hist_dq_.data(), PIPR_NEURAL_SDIM, H_, K_, PIPR_NEURAL_SDIM, 2 * H_);
            gemm_chunk_outer_selected_f32(gWsg_.data(), hist_s_.data(), hist_dq_.data() + H_, PIPR_NEURAL_SDIM, H_, K_, PIPR_NEURAL_SDIM, 2 * H_);
        }
        if (!cfg_.disable_recurrent_training()) {
            gemm_chunk_outer_selected_f32(gQ_.data(), hist_zlow_.data(), hist_dq_.data(), R_, 2 * H_, K_, R_, 2 * H_);
            gemm_chunk_outer_selected_f32(gP_.data(), hist_hp_.data(), hist_dzlow_.data(), H_, R_, K_, H_, R_);
        }

        const float lr = current_lr();
        const float b2 = 0.99f, eps = 1e-4f, decay = 0.99995f;
        float adam_inv_bc1 = 1.0f, adam_inv_bc2 = 1.0f;
        if constexpr (PIPR_NEURAL_OPT == 1) {
            ++adam_step_;
            adam_b1pow_ *= (float)PIPR_NEURAL_ADAM_B1;
            adam_b2pow_ *= b2;
            adam_inv_bc1 = 1.0f / (1.0f - adam_b1pow_);
            adam_inv_bc2 = 1.0f / (1.0f - adam_b2pow_);
        }
        auto opt_vec = [&](float *w, float *v, float *m, float *g, int n,
                           float use_lr, float use_decay) noexcept {
            if constexpr (PIPR_NEURAL_OPT == 1)
                adamw_vec_f32(w, v, m, g, n, use_lr, (float)PIPR_NEURAL_ADAM_B1, b2, eps,
                              use_decay, adam_inv_bc1, adam_inv_bc2);
            else
                rmsprop_vec_f32(w, v, g, n, use_lr, b2, eps, use_decay);
        };
        if (!cfg_.disable_input_training()) {
            opt_vec(Wsf_.data(), vWsf_.data(), mWsf_.data(), gWsf_.data(), (int)Wsf_.size(), lr, decay);
            opt_vec(Wsg_.data(), vWsg_.data(), mWsg_.data(), gWsg_.data(), (int)Wsg_.size(), lr, decay);
        }
        if (!cfg_.disable_recurrent_training()) {
            opt_vec(P_.data(), vP_.data(), mP_.data(), gP_.data(), (int)P_.size(), lr, decay);
            opt_vec(Q_.data(), vQ_.data(), mQ_.data(), gQ_.data(), (int)Q_.size(), lr, decay);
            opt_vec(dfdiag_.data(), vdfdiag_.data(), mdfdiag_.data(), gdfdiag_.data(), H_, lr, decay);
            opt_vec(dgdiag_.data(), vdgdiag_.data(), mdgdiag_.data(), gdgdiag_.data(), H_, lr, decay);
        }
        opt_vec(bf_.data(), vbf_.data(), mbf_.data(), gbf_.data(), H_, lr, 1.0f);
        opt_vec(bg_.data(), vbg_.data(), mbg_.data(), gbg_.data(), H_, lr, 1.0f);
        if (cfg_.use_factored_output()) {
            opt_vec(Whi_.data(), vWhi_.data(), mWhi_.data(), gWhi_.data(), (int)Whi_.size(), lr * (float)PIPR_NEURAL_OUT_LRMUL, decay);
            opt_vec(Wlo_.data(), vWlo_.data(), mWlo_.data(), gWlo_.data(), (int)Wlo_.size(), lr * (float)PIPR_NEURAL_OUT_LRMUL, decay);
            opt_vec(bhi_.data(), vbhi_.data(), mbhi_.data(), gbhi_.data(), 16, lr * (float)PIPR_NEURAL_OUT_LRMUL, 1.0f);
            opt_vec(blo_.data(), vblo_.data(), mblo_.data(), gblo_.data(), 256, lr * (float)PIPR_NEURAL_OUT_LRMUL, 1.0f);
        } else {
            opt_vec(Uo_.data(), vUo_.data(), mUo_.data(), gUo_.data(), (int)Uo_.size(), lr * (float)PIPR_NEURAL_OUT_LRMUL, decay);
            opt_vec(Vo_.data(), vVo_.data(), mVo_.data(), gVo_.data(), (int)Vo_.size(), lr * (float)PIPR_NEURAL_OUT_LRMUL, decay);
            opt_vec(bz_.data(), vbz_.data(), mbz_.data(), gbz_.data(), OR_, lr * (float)PIPR_NEURAL_OUT_LRMUL, 1.0f);
            opt_vec(bo_.data(), vbo_.data(), mbo_.data(), gbo_.data(), 256, lr * (float)PIPR_NEURAL_OUT_LRMUL, 1.0f);
        }

    }

    int H_, K_, R_, OR_;
    NeuralLaneConfig cfg_;
    float surp_thresh_, base_lr_;
    uint64_t total_bytes_ = 0;
    uint64_t high_events_ = 0;
    int step_k_ = 0;
    uint32_t adam_step_ = 0;
    float adam_b1pow_ = 1.0f;
    float adam_b2pow_ = 1.0f;
    bool output_active_ = true;
    NeuralLaneStats stats_;
    ByteProbTree tree_;

    std::vector<float> Ef_, vEf_, gEf_, Eg_, vEg_, gEg_;
    std::vector<float> Emg_[3], vEmg_[3], gEmg_[3];
    std::vector<float> Ebg_, vEbg_, gEbg_, Etg_, vEtg_, gEtg_;
    std::vector<float> Wsf_, vWsf_, gWsf_, Wsg_, vWsg_, gWsg_;
    std::vector<float> P_, vP_, gP_, Q_, vQ_, gQ_;
    std::vector<float> dfdiag_, vdfdiag_, gdfdiag_, dgdiag_, vdgdiag_, gdgdiag_;
    std::vector<float> bf_, vbf_, gbf_, bg_, vbg_, gbg_;
    std::vector<float> Uo_, vUo_, gUo_, Vo_, vVo_, gVo_;
    std::vector<float> bz_, vbz_, gbz_, bo_, vbo_, gbo_;
    std::vector<float> Whi_, vWhi_, gWhi_, Wlo_, vWlo_, gWlo_;
    std::vector<float> mWsf_, mWsg_, mP_, mQ_, mdfdiag_, mdgdiag_, mbf_, mbg_;
    std::vector<float> mUo_, mVo_, mbz_, mbo_, mWhi_, mWlo_, mbhi_, mblo_;
    std::vector<float> Rhi_, vRhi_, Rlo_, vRlo_, Rthi_, vRthi_, Rtlo_, vRtlo_;
    std::vector<float> bhi_, vbhi_, gbhi_, blo_, vblo_, gblo_;
    std::vector<float> h_, hout_, s16_, pref_, preg_, zlow_, qlow_, zout_, dzout_, logits_, probs_, dlog_;
    std::vector<float> c3state_, attnstate_;
    std::vector<float> df_, dg_, dqlow_, dzlow_, dhcur_, dhnext_;
    std::array<float, 16> phi_{}, plo_{};
    std::array<float, 32> tree16_{};
    int tree16_node_ = 1;
    bool low_ready_ = false;
    std::vector<float> hist_s_, hist_hp_, hist_zlow_, hist_f_, hist_g_, hist_h_, hist_p_, hist_zout_;
    std::vector<float> hist_phi_, hist_plo_;
    std::vector<float> hist_dq_, hist_dzlow_, hist_dhi_, hist_dlo_, packH_, packD_;
    std::vector<uint8_t> hist_target_, hist_c1_, hist_c2_, hist_c3_, hist_c4_, hist_train_, hist_conf_;
    std::vector<uint16_t> hist_bg_, hist_tg_;
    FastTreeCache<PIPR_CACHE_SLOTS> cache_;
#if PIPR_CACHE2_MODE == 2
    FastTreeCache<PIPR_CACHE_SLOTS> cache2_{6.0f};
#elif PIPR_CACHE2_MODE == 3
    FastTreeCache<PIPR_CACHE_SLOTS> cache2_{20.0f};
#elif PIPR_CACHE2_MODE
    FastTreeCache<PIPR_CACHE_SLOTS> cache2_{(float)PIPR_CACHE_SCALE, PIPR_CACHE2_PARTS};
#endif
    FastTreeCache<PIPR_CACHE3_SLOTS> cache3_{(float)PIPR_CACHE3_SCALE,
                                             PIPR_CACHE3_MODE ? PIPR_CACHE3_PARTS : 1,
                                             (float)PIPR_CACHE3_RECENCY};
    FastTreeCache<PIPR_ATTN_SLOTS> attn_{(float)PIPR_ATTN_SCALE, 1,
                                         (float)PIPR_ATTN_RECENCY};
    uint8_t cur_c1_ = 0, cur_c2_ = 0, cur_c3_ = 0, cur_cache_part_ = 0, cur_sep_ = 0;
    uint64_t cur_w0_ = 0;
    uint32_t cur_stem_ = 0, cur_stem2_ = 0, cur_tokid_ = 0;
    int cur_wlen_ = 0;
};

class OnlineByteDeep {
public:
    explicit OnlineByteDeep(const NeuralLaneConfig &cfg)
        : H1_(std::clamp<int>((int)cfg.hidden & ~3, 16, 252)),
          H2_(std::clamp<int>((int)cfg.hidden2 & ~3, 16, 252)),
          K_(std::clamp<int>((int)cfg.bptt, 2, 48)),
          R1_(std::clamp<int>((int)cfg.dim & ~3, 16, 32)),
          R2_(std::clamp<int>((int)cfg.dim2 & ~3, 16, 32)),
          ED_(std::clamp<int>((int)cfg.deep_embdim & ~3, 4, 32)),
          EIN_(4 * ED_), HD_(H1_ + H2_), OD_(H1_ + H2_ + (((cfg.deep_core & 2) != 0) ? 4 * ED_ : 0)), RS_(std::min(H1_, H2_)),
          cfg_(cfg), surp_thresh_(cfg.surp_q4 * 0.25f), base_lr_(cfg.lr_x1000 * 0.001f),
          use_word_emb_((cfg.deep_flags & 1) != 0), use_rms_((cfg.deep_flags & 2) != 0),
          use_skip_((cfg.deep_flags & 4) != 0), full_head_(cfg.deep_head != 0),
          head_temp_(1.0f + 0.25f * (float)((cfg.deep_flags >> 5) & 7)),
          lstm_core_((cfg.deep_core & 1) != 0),
          out_emb_((cfg.deep_core & 2) != 0) {
        Rng rng(0x444545504c5354ULL ^ ((uint64_t)H1_ << 32) ^ ((uint64_t)H2_ << 24) ^
                ((uint64_t)R1_ << 12) ^ ((uint64_t)R2_ << 4) ^ (uint64_t)K_);
        const float v_init = 0.002f;
        auto init_rand = [&](std::vector<float> &a, size_t n, float scale) {
            a.resize(n);
            for (float &x : a) x = rng.uniform(-scale, scale);
        };
        auto init_state = [&](std::vector<float> &w, std::vector<float> &v, std::vector<float> &g,
                              size_t n, float scale) {
            init_rand(w, n, scale);
            v.assign(n, v_init);
            g.assign(n, 0.0f);
        };
        auto init_zero = [&](std::vector<float> &w, std::vector<float> &v, std::vector<float> &g,
                             size_t n) {
            w.assign(n, 0.0f);
            v.assign(n, v_init);
            g.assign(n, 0.0f);
        };

        const float es = 0.10f * (float)PIPR_MGU_EMB_SCALE;
        init_state(Ef_, vEf_, gEf_, (size_t)256 * H1_, es);
        init_state(Eg_, vEg_, gEg_, (size_t)256 * H1_, es);
        if (lstm_core_) init_state(Eo_, vEo_, gEo_, (size_t)256 * H1_, es);
        if (cfg_.use_multi_embeddings()) {
            for (int e = 0; e < 3; ++e)
                init_state(Emg_[e], vEmg_[e], gEmg_[e], (size_t)256 * H1_, 0.08f * (float)PIPR_MGU_EMB_SCALE);
        }
        if (cfg_.use_ngram_embeddings()) {
            init_state(Ebg_, vEbg_, gEbg_, (size_t)1024 * H1_, 0.06f * (float)PIPR_MGU_EMB_SCALE);
            init_state(Etg_, vEtg_, gEtg_, (size_t)2048 * H1_, 0.05f * (float)PIPR_MGU_EMB_SCALE);
        }
        if (use_word_emb_) {
            for (int e = 0; e < 4; ++e)
                init_state(Ew_[e], vEw_[e], gEw_[e], (size_t)PIPR_NEURAL_WORD_ROWS * ED_, 0.11f);
            const float ws = 0.28f / std::sqrt((float)EIN_);
            init_state(Wef_, vWef_, gWef_, (size_t)EIN_ * H1_, ws);
            init_state(Weg_, vWeg_, gWeg_, (size_t)EIN_ * H1_, ws);
            if (lstm_core_) init_state(Weo_, vWeo_, gWeo_, (size_t)EIN_ * H1_, ws);
        }

        const float ss = 0.35f / 4.0f;
        init_state(Wsf_, vWsf_, gWsf_, (size_t)PIPR_NEURAL_SDIM * H1_, ss);
        init_state(Wsg_, vWsg_, gWsg_, (size_t)PIPR_NEURAL_SDIM * H1_, ss);
        init_state(Ws2f_, vWs2f_, gWs2f_, (size_t)PIPR_NEURAL_SDIM * H2_, ss);
        init_state(Ws2g_, vWs2g_, gWs2g_, (size_t)PIPR_NEURAL_SDIM * H2_, ss);
        if (lstm_core_) {
            init_state(Wso_, vWso_, gWso_, (size_t)PIPR_NEURAL_SDIM * H1_, ss);
            init_state(Ws2o_, vWs2o_, gWs2o_, (size_t)PIPR_NEURAL_SDIM * H2_, ss);
        }

        const float xi = 0.30f / std::sqrt((float)H1_);
        init_state(W12f_, vW12f_, gW12f_, (size_t)H1_ * H2_, xi);
        init_state(W12g_, vW12g_, gW12g_, (size_t)H1_ * H2_, xi);
        if (lstm_core_) init_state(W12o_, vW12o_, gW12o_, (size_t)H1_ * H2_, xi);

        const float sp1 = (0.40f * (float)PIPR_MGU_REC_SCALE) / std::sqrt((float)H1_);
        const float sq1 = (0.40f * (float)PIPR_MGU_REC_SCALE) / std::sqrt((float)R1_);
        const float sp2 = (0.40f * (float)PIPR_MGU_REC_SCALE) / std::sqrt((float)H2_);
        const float sq2 = (0.40f * (float)PIPR_MGU_REC_SCALE) / std::sqrt((float)R2_);
        init_state(P1_, vP1_, gP1_, (size_t)H1_ * R1_, sp1);
        init_state(Q1_, vQ1_, gQ1_, (size_t)R1_ * (lstm_core_ ? 3 : 2) * H1_, sq1);
        init_state(P2_, vP2_, gP2_, (size_t)H2_ * R2_, sp2);
        init_state(Q2_, vQ2_, gQ2_, (size_t)R2_ * (lstm_core_ ? 3 : 2) * H2_, sq2);
        init_state(df1diag_, vdf1diag_, gdf1diag_, (size_t)H1_, 0.10f * (float)PIPR_MGU_REC_SCALE);
        init_state(dg1diag_, vdg1diag_, gdg1diag_, (size_t)H1_, 0.10f * (float)PIPR_MGU_REC_SCALE);
        init_state(df2diag_, vdf2diag_, gdf2diag_, (size_t)H2_, 0.10f * (float)PIPR_MGU_REC_SCALE);
        init_state(dg2diag_, vdg2diag_, gdg2diag_, (size_t)H2_, 0.10f * (float)PIPR_MGU_REC_SCALE);
        if (lstm_core_) {
            init_state(do1diag_, vdo1diag_, gdo1diag_, (size_t)H1_, 0.10f * (float)PIPR_MGU_REC_SCALE);
            init_state(do2diag_, vdo2diag_, gdo2diag_, (size_t)H2_, 0.10f * (float)PIPR_MGU_REC_SCALE);
        }

        init_zero(bf1_, vbf1_, gbf1_, (size_t)H1_);
        init_zero(bg1_, vbg1_, gbg1_, (size_t)H1_);
        init_zero(bf2_, vbf2_, gbf2_, (size_t)H2_);
        init_zero(bg2_, vbg2_, gbg2_, (size_t)H2_);
        if (lstm_core_) {
            init_zero(bo1_, vbo1_, gbo1_, (size_t)H1_);
            init_zero(bo2_, vbo2_, gbo2_, (size_t)H2_);
        }
        for (int i = 0; i < H1_; ++i)
            bf1_[i] = -1.0f + 2.5f * (float)i / (float)std::max(1, H1_ - 1);
        for (int i = 0; i < H2_; ++i)
            bf2_[i] = 0.5f + 2.5f * (float)i / (float)std::max(1, H2_ - 1);

        if (full_head_) {
            const float so = 0.18f * (float)PIPR_MGU_OUT_SCALE / std::sqrt((float)OD_);
            init_state(Wout_, vWout_, gWout_, (size_t)OD_ * 256, so);
            init_zero(bout_, vbout_, gbout_, 256);
        } else {
            const float soh = 0.22f * (float)PIPR_MGU_OUT_SCALE / std::sqrt((float)OD_);
            init_state(Whi_, vWhi_, gWhi_, (size_t)OD_ * 16, soh);
            init_state(Wlo_, vWlo_, gWlo_, (size_t)16 * OD_ * 16, soh);
            init_zero(bhi_, vbhi_, gbhi_, 16);
            init_zero(blo_, vblo_, gblo_, 256);
        }

        h1_.assign(H1_, 0.0f); h2_.assign(H2_, 0.0f);
        c1_.assign(H1_, 0.0f); c2_.assign(H2_, 0.0f);
        s16_.assign(PIPR_NEURAL_SDIM, 0.0f);
        embv_.assign(EIN_, 0.0f);
        x2_.assign(H1_, 0.0f); outcat_.assign(OD_, 0.0f);
        pre1f_.assign(H1_, 0.0f); pre1g_.assign(H1_, 0.0f); pre1o_.assign(H1_, 0.0f);
        pre2f_.assign(H2_, 0.0f); pre2g_.assign(H2_, 0.0f); pre2o_.assign(H2_, 0.0f);
        z1low_.assign(R1_, 0.0f); q1low_.assign((lstm_core_ ? 3 : 2) * H1_, 0.0f);
        z2low_.assign(R2_, 0.0f); q2low_.assign((lstm_core_ ? 3 : 2) * H2_, 0.0f);
        logits_.assign(256, 0.0f); probs_.assign(256, 0.0f);
        dlog_.assign(256, 0.0f); dout_.assign(OD_, 0.0f);
        df1_.assign(H1_, 0.0f); dg1_.assign(H1_, 0.0f); do1_.assign(H1_, 0.0f);
        df2_.assign(H2_, 0.0f); dg2_.assign(H2_, 0.0f); do2_.assign(H2_, 0.0f);
        dc1tot_.assign(H1_, 0.0f); dc2tot_.assign(H2_, 0.0f);
        dc1next_.assign(H1_, 0.0f); dc2next_.assign(H2_, 0.0f);
        dq1low_.assign((lstm_core_ ? 3 : 2) * H1_, 0.0f); dz1low_.assign(R1_, 0.0f);
        dq2low_.assign((lstm_core_ ? 3 : 2) * H2_, 0.0f); dz2low_.assign(R2_, 0.0f);
        dx2_.assign(H1_, 0.0f); demb_.assign(EIN_, 0.0f);
        dh1cur_.assign(H1_, 0.0f); dh1next_.assign(H1_, 0.0f);
        dh2cur_.assign(H2_, 0.0f); dh2next_.assign(H2_, 0.0f);

        hist_s_.assign((size_t)K_ * PIPR_NEURAL_SDIM, 0.0f);
        hist_emb_.assign((size_t)K_ * EIN_, 0.0f);
        hist_hp1_.assign((size_t)K_ * H1_, 0.0f);
        hist_hp2_.assign((size_t)K_ * H2_, 0.0f);
        hist_z1_.assign((size_t)K_ * R1_, 0.0f);
        hist_z2_.assign((size_t)K_ * R2_, 0.0f);
        hist_f1_.assign((size_t)K_ * H1_, 0.0f);
        hist_g1_.assign((size_t)K_ * H1_, 0.0f);
        hist_h1_.assign((size_t)K_ * H1_, 0.0f);
        hist_f2_.assign((size_t)K_ * H2_, 0.0f);
        hist_g2_.assign((size_t)K_ * H2_, 0.0f);
        hist_x2_.assign((size_t)K_ * H1_, 0.0f);
        hist_inv1_.assign((size_t)K_, 0.0f);
        hist_hcat_.assign((size_t)K_ * OD_, 0.0f);
        hist_p_.assign((size_t)K_ * 256, 0.0f);
        hist_dlog_.assign((size_t)K_ * 256, 0.0f);
        hist_phi_.assign((size_t)K_ * 16, 0.0f);
        hist_plo_.assign((size_t)K_ * 16, 0.0f);
        hist_dhi_.assign((size_t)K_ * 16, 0.0f);
        hist_dlo_.assign((size_t)K_ * 16, 0.0f);
        hist_dq1_.assign((size_t)K_ * (lstm_core_ ? 3 : 2) * H1_, 0.0f);
        hist_dq2_.assign((size_t)K_ * (lstm_core_ ? 3 : 2) * H2_, 0.0f);
        if (lstm_core_) {
            hist_o1_.assign((size_t)K_ * H1_, 0.0f);
            hist_o2_.assign((size_t)K_ * H2_, 0.0f);
            hist_cell1_.assign((size_t)K_ * H1_, 0.0f);
            hist_cell2_.assign((size_t)K_ * H2_, 0.0f);
            hist_cp1_.assign((size_t)K_ * H1_, 0.0f);
            hist_cp2_.assign((size_t)K_ * H2_, 0.0f);
        }
        hist_dz1_.assign((size_t)K_ * R1_, 0.0f);
        hist_dz2_.assign((size_t)K_ * R2_, 0.0f);
        packH_.assign((size_t)K_ * OD_, 0.0f);
        packD_.assign((size_t)K_ * 256, 0.0f);
        hist_target_.assign(K_, 0);
        hist_c1_.assign(K_, 0); hist_c2_.assign(K_, 0);
        hist_c3_.assign(K_, 0); hist_c4_.assign(K_, 0);
        hist_train_.assign(K_, 0); hist_conf_.assign(K_, 0);
        hist_bg_.assign(K_, 0); hist_tg_.assign(K_, 0);
        for (int e = 0; e < 4; ++e) hist_widx_[e].assign(K_, 0);
    }

    inline void start_byte(const NeuralContext &nc) noexcept {
        output_active_ = true;
        if (cfg_.use_match_focus() && nc.match_len >= 6) {
            output_active_ = false;
            return;
        }
        const int k = step_k_;
        hist_c1_[k] = nc.c1; hist_c2_[k] = nc.c2;
        hist_c3_[k] = nc.c3; hist_c4_[k] = nc.c4;
        const uint16_t bg_idx = (uint16_t)(neural_hash32((uint32_t)nc.c1 | ((uint32_t)nc.c2 << 8)) & 1023u);
        const uint16_t tg_idx = (uint16_t)(neural_hash32((uint32_t)nc.c1 | ((uint32_t)nc.c2 << 8) |
                                                  ((uint32_t)nc.c3 << 16)) & 2047u);
        hist_bg_[k] = bg_idx; hist_tg_[k] = tg_idx;
        hist_widx_[0][k] = (uint16_t)(neural_hash64(nc.w0 ^ 0x57e30a91d51dULL) & (uint32_t)(PIPR_NEURAL_WORD_ROWS - 1));
        hist_widx_[1][k] = (uint16_t)(neural_hash64(nc.w1 ^ 0xa53a9d13b7c9ULL) & (uint32_t)(PIPR_NEURAL_WORD_ROWS - 1));
        hist_widx_[2][k] = (uint16_t)(neural_hash64(nc.w2 ^ 0x31f5b19e27d3ULL) & (uint32_t)(PIPR_NEURAL_WORD_ROWS - 1));
        uint64_t tok = (nc.stem != 0)
            ? ((uint64_t)nc.stem * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)nc.tokid << 21) ^ 0x63f27c51a9d5ULL
            : (uint64_t)neural_hash32((uint32_t)nc.c1 | ((uint32_t)nc.c2 << 8) | ((uint32_t)nc.c3 << 16));
        hist_widx_[3][k] = (uint16_t)(neural_hash64(tok) & (uint32_t)(PIPR_NEURAL_WORD_ROWS - 1));

        neural_struct16(nc, s16_.data());
        std::memcpy(&hist_s_[(size_t)k * PIPR_NEURAL_SDIM], s16_.data(), PIPR_NEURAL_SDIM * sizeof(float));
        std::memcpy(&hist_hp1_[(size_t)k * H1_], h1_.data(), (size_t)H1_ * sizeof(float));
        std::memcpy(&hist_hp2_[(size_t)k * H2_], h2_.data(), (size_t)H2_ * sizeof(float));

        matvec_tinput_add_f32(P1_.data(), h1_.data(), nullptr, z1low_.data(), R1_, H1_);
        matvec_tinput_add_f32(P2_.data(), h2_.data(), nullptr, z2low_.data(), R2_, H2_);
        std::memcpy(&hist_z1_[(size_t)k * R1_], z1low_.data(), (size_t)R1_ * sizeof(float));
        std::memcpy(&hist_z2_[(size_t)k * R2_], z2low_.data(), (size_t)R2_ * sizeof(float));
        matvec_tinput_add_f32(Q1_.data(), z1low_.data(), nullptr, q1low_.data(), (lstm_core_ ? 3 : 2) * H1_, R1_);
        matvec_tinput_add_f32(Q2_.data(), z2low_.data(), nullptr, q2low_.data(), (lstm_core_ ? 3 : 2) * H2_, R2_);

        cur_c1_ = nc.c1; cur_c2_ = nc.c2; cur_c3_ = nc.c3;
        cur_w0_ = nc.w0; cur_sep_ = nc.sep; cur_wlen_ = nc.wlen;
        cur_stem_ = nc.stem; cur_stem2_ = nc.stem2; cur_tokid_ = nc.tokid;
#if PIPR_CACHE_PARTITION == 1
        cur_cache_part_ = (uint8_t)((unsigned)nc.c1 * 31u + (unsigned)nc.c2 * 17u);
#else
        cur_cache_part_ = nc.c1;
#endif
        const float z1inv = 1.0f / std::sqrt(dot16_f32(z1low_.data(), z1low_.data()) + 1e-6f);
        const float z2inv = 1.0f / std::sqrt(dot16_f32(z2low_.data(), z2low_.data()) + 1e-6f);
        cache_.query_prenormalized(cur_cache_part_, z1low_.data(), z1inv);
#if PIPR_CACHE2_MODE == 1
        cache2_.query_prenormalized(cache2_part(nc.c1, nc.c2, nc.c3), z1low_.data(), z1inv);
#elif PIPR_CACHE2_MODE == 2 || PIPR_CACHE2_MODE == 3
        cache2_.query_prenormalized(nc.c1, z1low_.data(), z1inv);
#endif
        const bool c3_z2 = (cfg_.deep_flags & 16) != 0;
        const bool attn_z2 = (cfg_.deep_flags & 8) != 0;
        if constexpr (PIPR_CACHE3_MODE != 0) {
            if (cache3_context_active(nc)) {
                if (c3_z2) cache3_.query_prenormalized(cache3_part(nc), z2low_.data(), z2inv);
                else cache3_.query_prenormalized(cache3_part(nc), z1low_.data(), z1inv);
            } else cache3_.clear();
        }
        if constexpr (PIPR_ATTN_MODE != 0) {
            if (attn_z2) attn_.query_prenormalized(0, z2low_.data(), z2inv);
            else attn_.query_prenormalized(0, z1low_.data(), z1inv);
        }

        matvec_tinput_add_f32(Wsf_.data(), s16_.data(), bf1_.data(), pre1f_.data(), H1_, PIPR_NEURAL_SDIM);
        matvec_tinput_add_f32(Wsg_.data(), s16_.data(), bg1_.data(), pre1g_.data(), H1_, PIPR_NEURAL_SDIM);
        if (lstm_core_) matvec_tinput_add_f32(Wso_.data(), s16_.data(), bo1_.data(), pre1o_.data(), H1_, PIPR_NEURAL_SDIM);
        if (use_word_emb_) {
            for (int e = 0; e < 4; ++e)
                std::memcpy(embv_.data() + (size_t)e * ED_,
                            &Ew_[e][(size_t)hist_widx_[e][k] * ED_], (size_t)ED_ * sizeof(float));
            std::memcpy(&hist_emb_[(size_t)k * EIN_], embv_.data(), (size_t)EIN_ * sizeof(float));
            matvec_tinput_acc_f32(Wef_.data(), embv_.data(), pre1f_.data(), H1_, EIN_);
            matvec_tinput_acc_f32(Weg_.data(), embv_.data(), pre1g_.data(), H1_, EIN_);
            if (lstm_core_) matvec_tinput_acc_f32(Weo_.data(), embv_.data(), pre1o_.data(), H1_, EIN_);
        } else {
            std::memset(&hist_emb_[(size_t)k * EIN_], 0, (size_t)EIN_ * sizeof(float));
        }

        const float *ef = (nc.pos == 0) ? nullptr : &Ef_[(size_t)nc.c1 * H1_];
        const float *eg = (nc.pos == 0) ? nullptr : &Eg_[(size_t)nc.c1 * H1_];
        const float *e2 = cfg_.use_multi_embeddings() ? &Emg_[0][(size_t)nc.c2 * H1_] : nullptr;
        const float *e3 = cfg_.use_multi_embeddings() ? &Emg_[1][(size_t)nc.c3 * H1_] : nullptr;
        const float *e4 = cfg_.use_multi_embeddings() ? &Emg_[2][(size_t)nc.c4 * H1_] : nullptr;
        const float *ebg = cfg_.use_ngram_embeddings() ? &Ebg_[(size_t)bg_idx * H1_] : nullptr;
        const float *etg = cfg_.use_ngram_embeddings() ? &Etg_[(size_t)tg_idx * H1_] : nullptr;
        float *hf1 = &hist_f1_[(size_t)k * H1_];
        float *hg1 = &hist_g1_[(size_t)k * H1_];
        float *hh1 = &hist_h1_[(size_t)k * H1_];
        if (lstm_core_) {
            float *ho1 = &hist_o1_[(size_t)k * H1_];
            float *hc1 = &hist_cell1_[(size_t)k * H1_];
            float *hcp1 = &hist_cp1_[(size_t)k * H1_];
            const float *eo = (nc.pos == 0) ? nullptr : &Eo_[(size_t)nc.c1 * H1_];
            std::memcpy(hcp1, c1_.data(), (size_t)H1_ * sizeof(float));
            for (int i = 0; i < H1_; ++i) {
                const float hp = h1_[i];
                const float pf = pre1f_[i] + q1low_[i] + (ef ? ef[i] : 0.0f) + df1diag_[i] * hp;
                const float po = pre1o_[i] + q1low_[H1_ + i] + (eo ? eo[i] : 0.0f) + do1diag_[i] * hp;
                float pg = pre1g_[i] + q1low_[2 * H1_ + i] + (eg ? eg[i] : 0.0f) + dg1diag_[i] * hp;
                if (e2) pg += e2[i] + e3[i] + e4[i];
                if (ebg) pg += ebg[i] + etg[i];
                const float f = 1.0f / (1.0f + std::exp(-std::clamp(pf, -20.0f, 20.0f)));
                const float o = 1.0f / (1.0f + std::exp(-std::clamp(po, -20.0f, 20.0f)));
                const float g = std::tanh(std::clamp(pg, -20.0f, 20.0f));
                const float cv = f * c1_[i] + (1.0f - f) * g;
                const float hv = o * std::tanh(cv);
                hf1[i] = f; ho1[i] = o; hg1[i] = g;
                hc1[i] = cv; c1_[i] = cv; h1_[i] = hv; hh1[i] = hv;
            }
        } else {
#if PIPR_NEON
        const float32x4_t ones = vdupq_n_f32(1.0f);
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int i = 0; i < H1_; i += 4) {
            float32x4_t hv = vld1q_f32(h1_.data() + i);
            float32x4_t efv = ef ? vld1q_f32(ef + i) : zero;
            float32x4_t egv = eg ? vld1q_f32(eg + i) : zero;
            if (e2) egv = vaddq_f32(egv, vaddq_f32(vld1q_f32(e2 + i), vaddq_f32(vld1q_f32(e3 + i), vld1q_f32(e4 + i))));
            if (ebg) egv = vaddq_f32(egv, vaddq_f32(vld1q_f32(ebg + i), vld1q_f32(etg + i)));
            float32x4_t pf = vaddq_f32(vaddq_f32(vld1q_f32(pre1f_.data() + i), vld1q_f32(q1low_.data() + i)), efv);
            float32x4_t pg = vaddq_f32(vaddq_f32(vld1q_f32(pre1g_.data() + i), vld1q_f32(q1low_.data() + H1_ + i)), egv);
            pf = vfmaq_f32(pf, vld1q_f32(df1diag_.data() + i), hv);
            pg = vfmaq_f32(pg, vld1q_f32(dg1diag_.data() + i), hv);
            float32x4_t f = fast_sigmoid_v4(pf);
            float32x4_t g = fast_tanh_v4(pg);
            float32x4_t hn = vfmaq_f32(vmulq_f32(f, hv), vsubq_f32(ones, f), g);
            vst1q_f32(hf1 + i, f); vst1q_f32(hg1 + i, g);
            vst1q_f32(h1_.data() + i, hn); vst1q_f32(hh1 + i, hn);
        }
#else
        for (int i = 0; i < H1_; ++i) {
            float pf = pre1f_[i] + q1low_[i] + (ef ? ef[i] : 0.0f) + df1diag_[i] * h1_[i];
            float pg = pre1g_[i] + q1low_[H1_ + i] + (eg ? eg[i] : 0.0f) + dg1diag_[i] * h1_[i];
            if (e2) pg += e2[i] + e3[i] + e4[i];
            if (ebg) pg += ebg[i] + etg[i];
            float f = 1.0f / (1.0f + std::exp(-std::clamp(pf, -20.0f, 20.0f)));
            float g = std::tanh(std::clamp(pg, -20.0f, 20.0f));
            float hn = f * h1_[i] + (1.0f - f) * g;
            hf1[i] = f; hg1[i] = g; h1_[i] = hn; hh1[i] = hn;
        }
#endif
        }

        float ssq = 0.0f;
#if PIPR_NEON
        float32x4_t vs = vdupq_n_f32(0.0f);
        for (int i = 0; i < H1_; i += 4) {
            float32x4_t x = vld1q_f32(h1_.data() + i);
            vs = vfmaq_f32(vs, x, x);
        }
        ssq = vaddvq_f32(vs);
#else
        for (int i = 0; i < H1_; ++i) ssq += h1_[i] * h1_[i];
#endif
        const float invrms = use_rms_ ? (1.0f / std::sqrt(ssq / (float)H1_ + 1e-5f)) : 1.0f;
        hist_inv1_[k] = invrms;
        float *hx2 = &hist_x2_[(size_t)k * H1_];
#if PIPR_NEON
        float32x4_t vin = vdupq_n_f32(invrms);
        for (int i = 0; i < H1_; i += 4) {
            float32x4_t x = vmulq_f32(vld1q_f32(h1_.data() + i), vin);
            vst1q_f32(x2_.data() + i, x);
            vst1q_f32(hx2 + i, x);
        }
#else
        for (int i = 0; i < H1_; ++i) {
            x2_[i] = h1_[i] * invrms;
            hx2[i] = x2_[i];
        }
#endif

        matvec_tinput_add_f32(W12f_.data(), x2_.data(), bf2_.data(), pre2f_.data(), H2_, H1_);
        matvec_tinput_add_f32(W12g_.data(), x2_.data(), bg2_.data(), pre2g_.data(), H2_, H1_);
        if (lstm_core_) matvec_tinput_add_f32(W12o_.data(), x2_.data(), bo2_.data(), pre2o_.data(), H2_, H1_);
        matvec_tinput_acc_f32(Ws2f_.data(), s16_.data(), pre2f_.data(), H2_, PIPR_NEURAL_SDIM);
        matvec_tinput_acc_f32(Ws2g_.data(), s16_.data(), pre2g_.data(), H2_, PIPR_NEURAL_SDIM);
        if (lstm_core_) {
            matvec_tinput_acc_f32(Ws2o_.data(), s16_.data(), pre2o_.data(), H2_, PIPR_NEURAL_SDIM);
        }
        float *hf2 = &hist_f2_[(size_t)k * H2_];
        float *hg2 = &hist_g2_[(size_t)k * H2_];
        if (lstm_core_) {
            float *ho2 = &hist_o2_[(size_t)k * H2_];
            float *hc2 = &hist_cell2_[(size_t)k * H2_];
            float *hcp2 = &hist_cp2_[(size_t)k * H2_];
            std::memcpy(hcp2, c2_.data(), (size_t)H2_ * sizeof(float));
            for (int i = 0; i < H2_; ++i) {
                const float hp = h2_[i];
                const float pf = pre2f_[i] + q2low_[i] + df2diag_[i] * hp;
                const float po = pre2o_[i] + q2low_[H2_ + i] + do2diag_[i] * hp;
                const float pg = pre2g_[i] + q2low_[2 * H2_ + i] + dg2diag_[i] * hp;
                const float f = 1.0f / (1.0f + std::exp(-std::clamp(pf, -20.0f, 20.0f)));
                const float o = 1.0f / (1.0f + std::exp(-std::clamp(po, -20.0f, 20.0f)));
                const float g = std::tanh(std::clamp(pg, -20.0f, 20.0f));
                const float cv = f * c2_[i] + (1.0f - f) * g;
                const float hv = o * std::tanh(cv);
                hf2[i] = f; ho2[i] = o; hg2[i] = g;
                hc2[i] = cv; c2_[i] = cv; h2_[i] = hv;
            }
        } else {
#if PIPR_NEON
        for (int i = 0; i < H2_; i += 4) {
            float32x4_t hv = vld1q_f32(h2_.data() + i);
            float32x4_t pf = vaddq_f32(vld1q_f32(pre2f_.data() + i), vld1q_f32(q2low_.data() + i));
            float32x4_t pg = vaddq_f32(vld1q_f32(pre2g_.data() + i), vld1q_f32(q2low_.data() + H2_ + i));
            pf = vfmaq_f32(pf, vld1q_f32(df2diag_.data() + i), hv);
            pg = vfmaq_f32(pg, vld1q_f32(dg2diag_.data() + i), hv);
            float32x4_t f = fast_sigmoid_v4(pf);
            float32x4_t g = fast_tanh_v4(pg);
            float32x4_t hn = vfmaq_f32(vmulq_f32(f, hv), vsubq_f32(vdupq_n_f32(1.0f), f), g);
            vst1q_f32(hf2 + i, f); vst1q_f32(hg2 + i, g); vst1q_f32(h2_.data() + i, hn);
        }
#else
        for (int i = 0; i < H2_; ++i) {
            float pf = pre2f_[i] + q2low_[i] + df2diag_[i] * h2_[i];
            float pg = pre2g_[i] + q2low_[H2_ + i] + dg2diag_[i] * h2_[i];
            float f = 1.0f / (1.0f + std::exp(-std::clamp(pf, -20.0f, 20.0f)));
            float g = std::tanh(std::clamp(pg, -20.0f, 20.0f));
            h2_[i] = f * h2_[i] + (1.0f - f) * g;
            hf2[i] = f; hg2[i] = g;
        }
#endif
        }

        float *hc = &hist_hcat_[(size_t)k * OD_];
        std::memcpy(hc, h1_.data(), (size_t)H1_ * sizeof(float));
        for (int j = 0; j < H2_; ++j) {
            float v = h2_[j];
            if (use_skip_ && j < RS_) v += 0.5f * h1_[j];
            hc[H1_ + j] = v;
        }
        if (out_emb_) std::memcpy(hc + HD_, embv_.data(), (size_t)EIN_ * sizeof(float));
        std::memcpy(outcat_.data(), hc, (size_t)OD_ * sizeof(float));

        if (full_head_) {
            matvec_tinput_add_f32(Wout_.data(), outcat_.data(), bout_.data(), logits_.data(), 256, OD_);
            if (head_temp_ != 1.0f) for (float &x : logits_) x *= (1.0f / head_temp_);
            softmax_f32(logits_.data(), probs_.data(), 256);
            std::memcpy(&hist_p_[(size_t)k * 256], probs_.data(), 256 * sizeof(float));
            tree_.build(probs_.data());
        } else {
            matvec_tinput_add_f32(Whi_.data(), outcat_.data(), bhi_.data(), logits_.data(), 16, OD_);
            if (head_temp_ != 1.0f) for (int c = 0; c < 16; ++c) logits_[c] *= (1.0f / head_temp_);
            softmax_f32(logits_.data(), phi_.data(), 16);
            std::memcpy(&hist_phi_[(size_t)k * 16], phi_.data(), 16 * sizeof(float));
            build16(phi_.data());
            low_ready_ = false;
        }
    }

    inline void start_low_nibble(int hi) noexcept {
        cache_.start_low_nibble(hi);
#if PIPR_CACHE2_MODE
        cache2_.start_low_nibble(hi);
#endif
        if constexpr (PIPR_CACHE3_MODE != 0) cache3_.start_low_nibble(hi);
        if constexpr (PIPR_ATTN_MODE != 0) attn_.start_low_nibble(hi);
        if (!output_active_ || full_head_ || low_ready_) return;
        const int k = step_k_;
        const float *wr = &Wlo_[(size_t)hi * OD_ * 16];
        const float *br = &blo_[(size_t)hi * 16];
        matvec_tinput_add_f32(wr, outcat_.data(), br, logits_.data(), 16, OD_);
        if (head_temp_ != 1.0f) for (int c = 0; c < 16; ++c) logits_[c] *= (1.0f / head_temp_);
        softmax_f32(logits_.data(), plo_.data(), 16);
        std::memcpy(&hist_plo_[(size_t)k * 16], plo_.data(), 16 * sizeof(float));
        build16(plo_.data());
        low_ready_ = true;
    }

    inline int16_t predict_bit(int bit_idx, int hi) noexcept {
        if (!output_active_) return 0;
        if (!full_head_) {
            if (bit_idx == 4) start_low_nibble(hi);
            return neural_stretch_prob(tree16_[(tree16_node_ << 1) | 1] / tree16_[tree16_node_]);
        }
        return neural_stretch_prob(tree_.p1());
    }

    inline void update_bit(int bit) noexcept {
        if (!output_active_) return;
        cache_.update_bit(bit);
#if PIPR_CACHE2_MODE
        cache2_.update_bit(bit);
#endif
        if constexpr (PIPR_CACHE3_MODE != 0) cache3_.update_bit(bit);
        if constexpr (PIPR_ATTN_MODE != 0) attn_.update_bit(bit);
        if (!full_head_) tree16_node_ = (tree16_node_ << 1) | bit;
        else tree_.update(bit);
    }

    inline int16_t cache_predict_bit(int bit_idx) const noexcept { return cache_.predict_bit(bit_idx); }
    inline int16_t cache2_predict_bit(int bit_idx) const noexcept {
#if PIPR_CACHE2_MODE
        return cache2_.predict_bit(bit_idx);
#else
        (void)bit_idx;
        return 0;
#endif
    }
    inline int16_t cache3_predict_bit(int bit_idx) const noexcept {
        if constexpr (PIPR_CACHE3_MODE != 0) return cache3_.predict_bit(bit_idx);
        (void)bit_idx;
        return 0;
    }
    inline int16_t attn_predict_bit(int bit_idx) const noexcept {
        if constexpr (PIPR_ATTN_MODE != 0) return attn_.predict_bit(bit_idx);
        (void)bit_idx;
        return 0;
    }

    inline void end_byte(uint8_t actual) noexcept {
        if (!output_active_) return;
        const int k = step_k_;
        hist_target_[k] = actual;
        cache_.record_byte(cur_cache_part_, actual);
#if PIPR_CACHE2_MODE == 1
        cache2_.record_byte(cache2_part(cur_c1_, cur_c2_, cur_c3_), actual);
#elif PIPR_CACHE2_MODE == 2 || PIPR_CACHE2_MODE == 3
        cache2_.record_byte(cur_c1_, actual);
#endif
        if constexpr (PIPR_CACHE3_MODE != 0) {
            NeuralContext nc3{};
            nc3.c1 = cur_c1_; nc3.c2 = cur_c2_; nc3.c3 = cur_c3_;
            nc3.w0 = cur_w0_; nc3.sep = cur_sep_; nc3.wlen = cur_wlen_;
            nc3.stem = cur_stem_; nc3.stem2 = cur_stem2_; nc3.tokid = cur_tokid_;
            if (cache3_context_active(nc3)) cache3_.record_byte(cache3_part(nc3), actual);
        }
        if constexpr (PIPR_ATTN_MODE != 0) attn_.record_byte(0, actual);

        const float pb = full_head_ ? std::max(probs_[actual], 1e-7f)
            : std::max(phi_[actual >> 4] * plo_[actual & 15], 1e-7f);
        const float surp = -fast_log2f(pb);
        stats_.surprise_bits += surp;
        ++stats_.bytes;
        ++total_bytes_;
        const bool high = surp > surp_thresh_;
        if (high) { ++stats_.gated_bytes; ++high_events_; }
        const bool warm = cfg_.use_warmup() && total_bytes_ <= 1024;
        const int stride = std::max<int>(1, (int)cfg_.reserved);
        const bool stride_ok = (stride <= 1) || warm || ((high_events_ + stride - 1) % stride == 0);
        hist_train_[k] = ((high && stride_ok) || warm) ? 1 : 0;
        hist_conf_[k] = (PIPR_NEURAL_EMB_SKIP_Q8 > 0 &&
                         pb * 256.0f >= (float)PIPR_NEURAL_EMB_SKIP_Q8) ? 1 : 0;
        ++step_k_;
        if (step_k_ == K_) {
            int cnt = 0;
            for (int t = 0; t < K_; ++t) cnt += hist_train_[t];
            if (cnt > 0) {
                if (lstm_core_) backward_chunk_lstm(cnt);
                else backward_chunk(cnt);
                ++stats_.update_chunks;
            } else {
                ++stats_.skipped_chunks;
            }
            step_k_ = 0;
        }
    }

    inline const NeuralLaneStats &stats() const noexcept { return stats_; }

private:
    inline void build16(const float *p) noexcept {
        for (int i = 0; i < 16; ++i) tree16_[16 + i] = p[i] + 1e-7f;
        for (int n = 15; n >= 1; --n)
            tree16_[n] = tree16_[n << 1] + tree16_[(n << 1) | 1];
        tree16_node_ = 1;
    }

    inline float current_lr() const noexcept {
        if (!cfg_.use_adaptive_lr()) return base_lr_;
        const float s = 1.0f / std::sqrt(1.0f + (float)total_bytes_ * 2.5e-6f);
        return base_lr_ * std::max(s, 0.30f);
    }

    inline float outemb_lr(float base) const noexcept {
        static constexpr float mult[4] = {1.0f, 1.5f, 2.0f, 0.5f};
        return base * mult[(cfg_.deep_core >> 2) & 3];
    }

    inline void backward_chunk_lstm(int train_count) noexcept {
        (void)train_count;
        const float scale = 1.0f / (std::sqrt((float)K_) * head_temp_);
        std::fill(dh1next_.begin(), dh1next_.end(), 0.0f);
        std::fill(dh2next_.begin(), dh2next_.end(), 0.0f);
        std::fill(dc1next_.begin(), dc1next_.end(), 0.0f);
        std::fill(dc2next_.begin(), dc2next_.end(), 0.0f);
        std::fill(hist_dq1_.begin(), hist_dq1_.end(), 0.0f);
        std::fill(hist_dq2_.begin(), hist_dq2_.end(), 0.0f);
        std::fill(hist_dz1_.begin(), hist_dz1_.end(), 0.0f);
        std::fill(hist_dz2_.begin(), hist_dz2_.end(), 0.0f);
        if (full_head_) std::fill(hist_dlog_.begin(), hist_dlog_.end(), 0.0f);
        else {
            std::fill(hist_dhi_.begin(), hist_dhi_.end(), 0.0f);
            std::fill(hist_dlo_.begin(), hist_dlo_.end(), 0.0f);
        }
        const float chunk_lr = current_lr();
        const float emb_lr085 = chunk_lr * (0.85f * (float)PIPR_NEURAL_EMB_LRMUL);
        const float emb_lr099 = chunk_lr * (0.99f * (float)PIPR_NEURAL_EMB_LRMUL);
        const float word_lr = chunk_lr * (0.75f * (float)PIPR_NEURAL_EMB_LRMUL);

        for (int t = K_ - 1; t >= 0; --t) {
            std::memcpy(dh1cur_.data(), dh1next_.data(), (size_t)H1_ * sizeof(float));
            std::memcpy(dh2cur_.data(), dh2next_.data(), (size_t)H2_ * sizeof(float));
            std::memcpy(dc1tot_.data(), dc1next_.data(), (size_t)H1_ * sizeof(float));
            std::memcpy(dc2tot_.data(), dc2next_.data(), (size_t)H2_ * sizeof(float));
            if (hist_train_[t]) {
                const uint8_t y = hist_target_[t];
                if (full_head_) {
                    const float *pp = &hist_p_[(size_t)t * 256];
                    float *dl = &hist_dlog_[(size_t)t * 256];
                    for (int c = 0; c < 256; ++c) {
                        dl[c] = (pp[c] - (c == y ? 1.0f : 0.0f)) * scale;
                        gbout_[c] += dl[c];
                    }
                    std::memset(dout_.data(), 0, (size_t)OD_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Wout_.data(), dl, dout_.data(), 256, OD_);
                } else {
                    const int hi = y >> 4;
                    const int lo = y & 15;
                    const float *ph = &hist_phi_[(size_t)t * 16];
                    const float *pl = &hist_plo_[(size_t)t * 16];
                    float *dhiv = &hist_dhi_[(size_t)t * 16];
                    float *dlov = &hist_dlo_[(size_t)t * 16];
                    for (int c = 0; c < 16; ++c) {
                        dhiv[c] = (ph[c] - (c == hi ? 1.0f : 0.0f)) * scale;
                        dlov[c] = (pl[c] - (c == lo ? 1.0f : 0.0f)) * scale;
                        gbhi_[c] += dhiv[c];
                        gblo_[hi * 16 + c] += dlov[c];
                    }
                    std::memset(dout_.data(), 0, (size_t)OD_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Whi_.data(), dhiv, dout_.data(), 16, OD_);
                    matvec_tinput_transpose_acc_f32(&Wlo_[(size_t)hi * OD_ * 16], dlov, dout_.data(), 16, OD_);
                }
                for (int i = 0; i < H1_; ++i) dh1cur_[i] += dout_[i];
                for (int j = 0; j < H2_; ++j) {
                    const float d = dout_[H1_ + j];
                    dh2cur_[j] += d;
                    if (use_skip_ && j < RS_) dh1cur_[j] += 0.5f * d;
                }
                if (out_emb_ && use_word_emb_ && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    for (int e = 0; e < 4; ++e) {
                        float *wr = &Ew_[e][(size_t)hist_widx_[e][t] * ED_];
                        float *vr = &vEw_[e][(size_t)hist_widx_[e][t] * ED_];
                        rmsprop_row_step_f32(wr, vr, dout_.data() + HD_ + (size_t)e * ED_, ED_, outemb_lr(word_lr), 0.99f, 1e-4f);
                    }
                }
            }

            bool nz2 = false;
            for (int i = 0; i < H2_; ++i) nz2 |= (dh2cur_[i] != 0.0f || dc2tot_[i] != 0.0f);
            if (nz2) {
                const float *hp = &hist_hp2_[(size_t)t * H2_];
                const float *f = &hist_f2_[(size_t)t * H2_];
                const float *o = &hist_o2_[(size_t)t * H2_];
                const float *g = &hist_g2_[(size_t)t * H2_];
                const float *cv = &hist_cell2_[(size_t)t * H2_];
                const float *cp = &hist_cp2_[(size_t)t * H2_];
                for (int i = 0; i < H2_; ++i) {
                    const float dh = dh2cur_[i];
                    const float tv = std::tanh(cv[i]);
                    const float dov = dh * tv * o[i] * (1.0f - o[i]);
                    const float dc = dc2tot_[i] + dh * o[i] * (1.0f - tv * tv);
                    const float df = dc * (cp[i] - g[i]) * f[i] * (1.0f - f[i]);
                    const float dg = dc * (1.0f - f[i]) * (1.0f - g[i] * g[i]);
                    do2_[i] = dov; dc2tot_[i] = dc; df2_[i] = df; dg2_[i] = dg;
                    gbo2_[i] += dov; gbf2_[i] += df; gbg2_[i] += dg;
                    gdo2diag_[i] += dov * hp[i];
                    gdf2diag_[i] += df * hp[i];
                    gdg2diag_[i] += dg * hp[i];
                }
                float *dqhist = &hist_dq2_[(size_t)t * 3 * H2_];
                std::memcpy(dqhist, df2_.data(), (size_t)H2_ * sizeof(float));
                std::memcpy(dqhist + H2_, do2_.data(), (size_t)H2_ * sizeof(float));
                std::memcpy(dqhist + 2 * H2_, dg2_.data(), (size_t)H2_ * sizeof(float));

                std::memset(dx2_.data(), 0, (size_t)H1_ * sizeof(float));
                matvec_tinput_transpose_acc_f32(W12f_.data(), df2_.data(), dx2_.data(), H2_, H1_);
                matvec_tinput_transpose_acc_f32(W12o_.data(), do2_.data(), dx2_.data(), H2_, H1_);
                matvec_tinput_transpose_acc_f32(W12g_.data(), dg2_.data(), dx2_.data(), H2_, H1_);
                const float *x = &hist_h1_[(size_t)t * H1_];
                if (use_rms_) {
                    const float r = hist_inv1_[t];
                    float dot = 0.0f;
                    for (int i = 0; i < H1_; ++i) dot += dx2_[i] * x[i];
                    const float coef = (r * r * r) * dot / (float)H1_;
                    for (int i = 0; i < H1_; ++i) dh1cur_[i] += r * dx2_[i] - coef * x[i];
                } else {
                    for (int i = 0; i < H1_; ++i) dh1cur_[i] += dx2_[i];
                }

                if (!cfg_.disable_recurrent_training()) {
                    std::memcpy(dq2low_.data(), df2_.data(), (size_t)H2_ * sizeof(float));
                    std::memcpy(dq2low_.data() + H2_, do2_.data(), (size_t)H2_ * sizeof(float));
                    std::memcpy(dq2low_.data() + 2 * H2_, dg2_.data(), (size_t)H2_ * sizeof(float));
                    std::memset(dz2low_.data(), 0, (size_t)R2_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Q2_.data(), dq2low_.data(), dz2low_.data(), 3 * H2_, R2_);
                    std::memcpy(&hist_dz2_[(size_t)t * R2_], dz2low_.data(), (size_t)R2_ * sizeof(float));
                    std::memset(dh2next_.data(), 0, (size_t)H2_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(P2_.data(), dz2low_.data(), dh2next_.data(), R2_, H2_);
                    for (int i = 0; i < H2_; ++i) {
                        const float dn = dh2next_[i] + df2diag_[i] * df2_[i] +
                                         do2diag_[i] * do2_[i] + dg2diag_[i] * dg2_[i];
                        dh2next_[i] = std::clamp(dn, -2.0f, 2.0f);
                        dc2next_[i] = std::clamp(dc2tot_[i] * f[i], -2.0f, 2.0f);
                    }
                } else {
                    std::memset(dh2next_.data(), 0, (size_t)H2_ * sizeof(float));
                    std::memset(dc2next_.data(), 0, (size_t)H2_ * sizeof(float));
                }
            } else {
                std::memset(dh2next_.data(), 0, (size_t)H2_ * sizeof(float));
                std::memset(dc2next_.data(), 0, (size_t)H2_ * sizeof(float));
            }

            bool nz1 = false;
            for (int i = 0; i < H1_; ++i) nz1 |= (dh1cur_[i] != 0.0f || dc1tot_[i] != 0.0f);
            if (nz1) {
                const float *hp = &hist_hp1_[(size_t)t * H1_];
                const float *f = &hist_f1_[(size_t)t * H1_];
                const float *o = &hist_o1_[(size_t)t * H1_];
                const float *g = &hist_g1_[(size_t)t * H1_];
                const float *cv = &hist_cell1_[(size_t)t * H1_];
                const float *cp = &hist_cp1_[(size_t)t * H1_];
                for (int i = 0; i < H1_; ++i) {
                    const float dh = dh1cur_[i];
                    const float tv = std::tanh(cv[i]);
                    const float dov = dh * tv * o[i] * (1.0f - o[i]);
                    const float dc = dc1tot_[i] + dh * o[i] * (1.0f - tv * tv);
                    const float df = dc * (cp[i] - g[i]) * f[i] * (1.0f - f[i]);
                    const float dg = dc * (1.0f - f[i]) * (1.0f - g[i] * g[i]);
                    do1_[i] = dov; dc1tot_[i] = dc; df1_[i] = df; dg1_[i] = dg;
                    gbo1_[i] += dov; gbf1_[i] += df; gbg1_[i] += dg;
                    gdo1diag_[i] += dov * hp[i];
                    gdf1diag_[i] += df * hp[i];
                    gdg1diag_[i] += dg * hp[i];
                }
                const bool prune_emb = (PIPR_NEURAL_EMB_SKIP_Q8 > 0) && hist_conf_[t] && !hist_train_[t];
                if (!prune_emb && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    const uint8_t eb = hist_c1_[t];
                    rmsprop_row_step_f32(&Ef_[(size_t)eb * H1_], &vEf_[(size_t)eb * H1_], df1_.data(), H1_, emb_lr085, 0.99f, 1e-4f);
                    rmsprop_row_step_f32(&Eo_[(size_t)eb * H1_], &vEo_[(size_t)eb * H1_], do1_.data(), H1_, emb_lr085, 0.99f, 1e-4f);
                    rmsprop_row_step_f32(&Eg_[(size_t)eb * H1_], &vEg_[(size_t)eb * H1_], dg1_.data(), H1_, emb_lr085, 0.99f, 1e-4f);
                }
                if (!prune_emb && cfg_.use_multi_embeddings() && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    const uint8_t b2v = hist_c2_[t], b3v = hist_c3_[t], b4v = hist_c4_[t];
                    float *wr[3] = {&Emg_[0][(size_t)b2v * H1_], &Emg_[1][(size_t)b3v * H1_], &Emg_[2][(size_t)b4v * H1_]};
                    float *vr[3] = {&vEmg_[0][(size_t)b2v * H1_], &vEmg_[1][(size_t)b3v * H1_], &vEmg_[2][(size_t)b4v * H1_]};
                    rmsprop_rowset_step_f32<3>(wr, vr, dg1_.data(), H1_, emb_lr085, 0.99f, 1e-4f);
                }
                if (!prune_emb && cfg_.use_ngram_embeddings() && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    const uint16_t bi = hist_bg_[t], ti = hist_tg_[t];
                    float *wr[2] = {&Ebg_[(size_t)bi * H1_], &Etg_[(size_t)ti * H1_]};
                    float *vr[2] = {&vEbg_[(size_t)bi * H1_], &vEtg_[(size_t)ti * H1_]};
                    rmsprop_rowset_step_f32<2>(wr, vr, dg1_.data(), H1_, emb_lr099, 0.99f, 1e-4f);
                }
                if (!prune_emb && use_word_emb_ && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    std::memset(demb_.data(), 0, (size_t)EIN_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Wef_.data(), df1_.data(), demb_.data(), H1_, EIN_);
                    matvec_tinput_transpose_acc_f32(Weo_.data(), do1_.data(), demb_.data(), H1_, EIN_);
                    matvec_tinput_transpose_acc_f32(Weg_.data(), dg1_.data(), demb_.data(), H1_, EIN_);
                    for (int e = 0; e < 4; ++e) {
                        float *wr = &Ew_[e][(size_t)hist_widx_[e][t] * ED_];
                        float *vr = &vEw_[e][(size_t)hist_widx_[e][t] * ED_];
                        rmsprop_row_step_f32(wr, vr, demb_.data() + (size_t)e * ED_, ED_, word_lr, 0.99f, 1e-4f);
                    }
                }
                float *dqhist = &hist_dq1_[(size_t)t * 3 * H1_];
                std::memcpy(dqhist, df1_.data(), (size_t)H1_ * sizeof(float));
                std::memcpy(dqhist + H1_, do1_.data(), (size_t)H1_ * sizeof(float));
                std::memcpy(dqhist + 2 * H1_, dg1_.data(), (size_t)H1_ * sizeof(float));

                if (!cfg_.disable_recurrent_training()) {
                    std::memcpy(dq1low_.data(), df1_.data(), (size_t)H1_ * sizeof(float));
                    std::memcpy(dq1low_.data() + H1_, do1_.data(), (size_t)H1_ * sizeof(float));
                    std::memcpy(dq1low_.data() + 2 * H1_, dg1_.data(), (size_t)H1_ * sizeof(float));
                    std::memset(dz1low_.data(), 0, (size_t)R1_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Q1_.data(), dq1low_.data(), dz1low_.data(), 3 * H1_, R1_);
                    std::memcpy(&hist_dz1_[(size_t)t * R1_], dz1low_.data(), (size_t)R1_ * sizeof(float));
                    std::memset(dh1next_.data(), 0, (size_t)H1_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(P1_.data(), dz1low_.data(), dh1next_.data(), R1_, H1_);
                    for (int i = 0; i < H1_; ++i) {
                        const float dn = dh1next_[i] + df1diag_[i] * df1_[i] +
                                         do1diag_[i] * do1_[i] + dg1diag_[i] * dg1_[i];
                        dh1next_[i] = std::clamp(dn, -2.0f, 2.0f);
                        dc1next_[i] = std::clamp(dc1tot_[i] * f[i], -2.0f, 2.0f);
                    }
                } else {
                    std::memset(dh1next_.data(), 0, (size_t)H1_ * sizeof(float));
                    std::memset(dc1next_.data(), 0, (size_t)H1_ * sizeof(float));
                }
            } else {
                std::memset(dh1next_.data(), 0, (size_t)H1_ * sizeof(float));
                std::memset(dc1next_.data(), 0, (size_t)H1_ * sizeof(float));
            }
        }

        if (full_head_) {
            int nt = 0;
            for (int t = 0; t < K_; ++t) if (hist_train_[t]) {
                std::memcpy(&packH_[(size_t)nt * OD_], &hist_hcat_[(size_t)t * OD_], (size_t)OD_ * sizeof(float));
                std::memcpy(&packD_[(size_t)nt * 256], &hist_dlog_[(size_t)t * 256], 256 * sizeof(float));
                ++nt;
            }
            gemm_chunk_outer_selected_f32(gWout_.data(), packH_.data(), packD_.data(), OD_, 256, nt, OD_, 256);
        } else {
            int nt = 0;
            for (int t = 0; t < K_; ++t) if (hist_train_[t]) {
                std::memcpy(&packH_[(size_t)nt * OD_], &hist_hcat_[(size_t)t * OD_], (size_t)OD_ * sizeof(float));
                std::memcpy(&packD_[(size_t)nt * 16], &hist_dhi_[(size_t)t * 16], 16 * sizeof(float));
                ++nt;
            }
            gemm_chunk_outer_selected_f32(gWhi_.data(), packH_.data(), packD_.data(), OD_, 16, nt, OD_, 16);
            for (int hi = 0; hi < 16; ++hi) {
                nt = 0;
                for (int t = 0; t < K_; ++t) if (hist_train_[t] && (hist_target_[t] >> 4) == hi) {
                    std::memcpy(&packH_[(size_t)nt * OD_], &hist_hcat_[(size_t)t * OD_], (size_t)OD_ * sizeof(float));
                    std::memcpy(&packD_[(size_t)nt * 16], &hist_dlo_[(size_t)t * 16], 16 * sizeof(float));
                    ++nt;
                }
                gemm_chunk_outer_selected_f32(&gWlo_[(size_t)hi * OD_ * 16], packH_.data(), packD_.data(), OD_, 16, nt, OD_, 16);
            }
        }
        if (!cfg_.disable_input_training()) {
            gemm_chunk_outer_selected_f32(gWsf_.data(), hist_s_.data(), hist_dq1_.data(), PIPR_NEURAL_SDIM, H1_, K_, PIPR_NEURAL_SDIM, 3 * H1_);
            gemm_chunk_outer_selected_f32(gWso_.data(), hist_s_.data(), hist_dq1_.data() + H1_, PIPR_NEURAL_SDIM, H1_, K_, PIPR_NEURAL_SDIM, 3 * H1_);
            gemm_chunk_outer_selected_f32(gWsg_.data(), hist_s_.data(), hist_dq1_.data() + 2 * H1_, PIPR_NEURAL_SDIM, H1_, K_, PIPR_NEURAL_SDIM, 3 * H1_);
            gemm_chunk_outer_selected_f32(gWs2f_.data(), hist_s_.data(), hist_dq2_.data(), PIPR_NEURAL_SDIM, H2_, K_, PIPR_NEURAL_SDIM, 3 * H2_);
            gemm_chunk_outer_selected_f32(gWs2o_.data(), hist_s_.data(), hist_dq2_.data() + H2_, PIPR_NEURAL_SDIM, H2_, K_, PIPR_NEURAL_SDIM, 3 * H2_);
            gemm_chunk_outer_selected_f32(gWs2g_.data(), hist_s_.data(), hist_dq2_.data() + 2 * H2_, PIPR_NEURAL_SDIM, H2_, K_, PIPR_NEURAL_SDIM, 3 * H2_);
            gemm_chunk_outer_selected_f32(gW12f_.data(), hist_x2_.data(), hist_dq2_.data(), H1_, H2_, K_, H1_, 3 * H2_);
            gemm_chunk_outer_selected_f32(gW12o_.data(), hist_x2_.data(), hist_dq2_.data() + H2_, H1_, H2_, K_, H1_, 3 * H2_);
            gemm_chunk_outer_selected_f32(gW12g_.data(), hist_x2_.data(), hist_dq2_.data() + 2 * H2_, H1_, H2_, K_, H1_, 3 * H2_);
            if (use_word_emb_) {
                gemm_chunk_outer_selected_f32(gWef_.data(), hist_emb_.data(), hist_dq1_.data(), EIN_, H1_, K_, EIN_, 3 * H1_);
                gemm_chunk_outer_selected_f32(gWeo_.data(), hist_emb_.data(), hist_dq1_.data() + H1_, EIN_, H1_, K_, EIN_, 3 * H1_);
                gemm_chunk_outer_selected_f32(gWeg_.data(), hist_emb_.data(), hist_dq1_.data() + 2 * H1_, EIN_, H1_, K_, EIN_, 3 * H1_);
            }
        }
        if (!cfg_.disable_recurrent_training()) {
            gemm_chunk_outer_selected_f32(gQ1_.data(), hist_z1_.data(), hist_dq1_.data(), R1_, 3 * H1_, K_, R1_, 3 * H1_);
            gemm_chunk_outer_selected_f32(gP1_.data(), hist_hp1_.data(), hist_dz1_.data(), H1_, R1_, K_, H1_, R1_);
            gemm_chunk_outer_selected_f32(gQ2_.data(), hist_z2_.data(), hist_dq2_.data(), R2_, 3 * H2_, K_, R2_, 3 * H2_);
            gemm_chunk_outer_selected_f32(gP2_.data(), hist_hp2_.data(), hist_dz2_.data(), H2_, R2_, K_, H2_, R2_);
        }

        const float lr = current_lr();
        const float lr1 = lr * std::max<int>(1, (int)cfg_.deep_lr1) * 0.01f;
        const float lr2 = lr * std::max<int>(1, (int)cfg_.deep_lr2) * 0.01f;
        const float outlr = lr * (float)PIPR_NEURAL_OUT_LRMUL;
        const float b2 = 0.99f, eps = 1e-4f, decay = 0.99995f;
        auto opt_vec = [&](float *w, float *v, float *g, int n, float use_lr, float use_decay) noexcept {
            if (!w || n <= 0) return;
            rmsprop_vec_f32(w, v, g, n, use_lr, b2, eps, use_decay);
        };
        if (!cfg_.disable_input_training()) {
            opt_vec(Wsf_.data(), vWsf_.data(), gWsf_.data(), (int)Wsf_.size(), lr1, decay);
            opt_vec(Wso_.data(), vWso_.data(), gWso_.data(), (int)Wso_.size(), lr1, decay);
            opt_vec(Wsg_.data(), vWsg_.data(), gWsg_.data(), (int)Wsg_.size(), lr1, decay);
            opt_vec(Ws2f_.data(), vWs2f_.data(), gWs2f_.data(), (int)Ws2f_.size(), lr2, decay);
            opt_vec(Ws2o_.data(), vWs2o_.data(), gWs2o_.data(), (int)Ws2o_.size(), lr2, decay);
            opt_vec(Ws2g_.data(), vWs2g_.data(), gWs2g_.data(), (int)Ws2g_.size(), lr2, decay);
            opt_vec(W12f_.data(), vW12f_.data(), gW12f_.data(), (int)W12f_.size(), lr2, decay);
            opt_vec(W12o_.data(), vW12o_.data(), gW12o_.data(), (int)W12o_.size(), lr2, decay);
            opt_vec(W12g_.data(), vW12g_.data(), gW12g_.data(), (int)W12g_.size(), lr2, decay);
            if (use_word_emb_) {
                opt_vec(Wef_.data(), vWef_.data(), gWef_.data(), (int)Wef_.size(), lr1, decay);
                opt_vec(Weo_.data(), vWeo_.data(), gWeo_.data(), (int)Weo_.size(), lr1, decay);
                opt_vec(Weg_.data(), vWeg_.data(), gWeg_.data(), (int)Weg_.size(), lr1, decay);
            }
        }
        if (!cfg_.disable_recurrent_training()) {
            opt_vec(P1_.data(), vP1_.data(), gP1_.data(), (int)P1_.size(), lr1, decay);
            opt_vec(Q1_.data(), vQ1_.data(), gQ1_.data(), (int)Q1_.size(), lr1, decay);
            opt_vec(df1diag_.data(), vdf1diag_.data(), gdf1diag_.data(), H1_, lr1, decay);
            opt_vec(do1diag_.data(), vdo1diag_.data(), gdo1diag_.data(), H1_, lr1, decay);
            opt_vec(dg1diag_.data(), vdg1diag_.data(), gdg1diag_.data(), H1_, lr1, decay);
            opt_vec(P2_.data(), vP2_.data(), gP2_.data(), (int)P2_.size(), lr2, decay);
            opt_vec(Q2_.data(), vQ2_.data(), gQ2_.data(), (int)Q2_.size(), lr2, decay);
            opt_vec(df2diag_.data(), vdf2diag_.data(), gdf2diag_.data(), H2_, lr2, decay);
            opt_vec(do2diag_.data(), vdo2diag_.data(), gdo2diag_.data(), H2_, lr2, decay);
            opt_vec(dg2diag_.data(), vdg2diag_.data(), gdg2diag_.data(), H2_, lr2, decay);
        }
        opt_vec(bf1_.data(), vbf1_.data(), gbf1_.data(), H1_, lr1, 1.0f);
        opt_vec(bo1_.data(), vbo1_.data(), gbo1_.data(), H1_, lr1, 1.0f);
        opt_vec(bg1_.data(), vbg1_.data(), gbg1_.data(), H1_, lr1, 1.0f);
        opt_vec(bf2_.data(), vbf2_.data(), gbf2_.data(), H2_, lr2, 1.0f);
        opt_vec(bo2_.data(), vbo2_.data(), gbo2_.data(), H2_, lr2, 1.0f);
        opt_vec(bg2_.data(), vbg2_.data(), gbg2_.data(), H2_, lr2, 1.0f);
        if (full_head_) {
            opt_vec(Wout_.data(), vWout_.data(), gWout_.data(), (int)Wout_.size(), outlr, decay);
            opt_vec(bout_.data(), vbout_.data(), gbout_.data(), 256, outlr, 1.0f);
        } else {
            opt_vec(Whi_.data(), vWhi_.data(), gWhi_.data(), (int)Whi_.size(), outlr, decay);
            opt_vec(Wlo_.data(), vWlo_.data(), gWlo_.data(), (int)Wlo_.size(), outlr, decay);
            opt_vec(bhi_.data(), vbhi_.data(), gbhi_.data(), 16, outlr, 1.0f);
            opt_vec(blo_.data(), vblo_.data(), gblo_.data(), 256, outlr, 1.0f);
        }
    }

    inline void backward_chunk(int train_count) noexcept {
        (void)train_count;
        const float scale = 1.0f / (std::sqrt((float)K_) * head_temp_);
        std::fill(dh1next_.begin(), dh1next_.end(), 0.0f);
        std::fill(dh2next_.begin(), dh2next_.end(), 0.0f);
        std::fill(hist_dq1_.begin(), hist_dq1_.end(), 0.0f);
        std::fill(hist_dq2_.begin(), hist_dq2_.end(), 0.0f);
        std::fill(hist_dz1_.begin(), hist_dz1_.end(), 0.0f);
        std::fill(hist_dz2_.begin(), hist_dz2_.end(), 0.0f);
        if (full_head_) std::fill(hist_dlog_.begin(), hist_dlog_.end(), 0.0f);
        else {
            std::fill(hist_dhi_.begin(), hist_dhi_.end(), 0.0f);
            std::fill(hist_dlo_.begin(), hist_dlo_.end(), 0.0f);
        }
        const float chunk_lr = current_lr();
        const float emb_lr085 = chunk_lr * (0.85f * (float)PIPR_NEURAL_EMB_LRMUL);
        const float emb_lr099 = chunk_lr * (0.99f * (float)PIPR_NEURAL_EMB_LRMUL);
        const float word_lr = chunk_lr * (0.75f * (float)PIPR_NEURAL_EMB_LRMUL);

        for (int t = K_ - 1; t >= 0; --t) {
            std::memcpy(dh1cur_.data(), dh1next_.data(), (size_t)H1_ * sizeof(float));
            std::memcpy(dh2cur_.data(), dh2next_.data(), (size_t)H2_ * sizeof(float));
            const float *hc = &hist_hcat_[(size_t)t * OD_];
            if (hist_train_[t]) {
                const uint8_t y = hist_target_[t];
                if (full_head_) {
                    const float *pp = &hist_p_[(size_t)t * 256];
                    float *dl = &hist_dlog_[(size_t)t * 256];
                    for (int c = 0; c < 256; ++c) {
                        dl[c] = (pp[c] - (c == y ? 1.0f : 0.0f)) * scale;
                        gbout_[c] += dl[c];
                    }
                    std::memset(dout_.data(), 0, (size_t)OD_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Wout_.data(), dl, dout_.data(), 256, OD_);
                } else {
                    const int hi = y >> 4;
                    const int lo = y & 15;
                    const float *ph = &hist_phi_[(size_t)t * 16];
                    const float *pl = &hist_plo_[(size_t)t * 16];
                    float *dhiv = &hist_dhi_[(size_t)t * 16];
                    float *dlov = &hist_dlo_[(size_t)t * 16];
                    for (int c = 0; c < 16; ++c) {
                        dhiv[c] = (ph[c] - (c == hi ? 1.0f : 0.0f)) * scale;
                        dlov[c] = (pl[c] - (c == lo ? 1.0f : 0.0f)) * scale;
                        gbhi_[c] += dhiv[c];
                        gblo_[hi * 16 + c] += dlov[c];
                    }
                    std::memset(dout_.data(), 0, (size_t)OD_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Whi_.data(), dhiv, dout_.data(), 16, OD_);
                    matvec_tinput_transpose_acc_f32(&Wlo_[(size_t)hi * OD_ * 16], dlov, dout_.data(), 16, OD_);
                }
                for (int i = 0; i < H1_; ++i) dh1cur_[i] += dout_[i];
                for (int j = 0; j < H2_; ++j) {
                    const float d = dout_[H1_ + j];
                    dh2cur_[j] += d;
                    if (use_skip_ && j < RS_) dh1cur_[j] += 0.5f * d;
                }
                if (out_emb_ && use_word_emb_ && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    for (int e = 0; e < 4; ++e) {
                        float *wr = &Ew_[e][(size_t)hist_widx_[e][t] * ED_];
                        float *vr = &vEw_[e][(size_t)hist_widx_[e][t] * ED_];
                        rmsprop_row_step_f32(wr, vr, dout_.data() + HD_ + (size_t)e * ED_, ED_, outemb_lr(word_lr), 0.99f, 1e-4f);
                    }
                }
            }
            (void)hc;

            bool nz2 = false;
            for (int i = 0; i < H2_; ++i) nz2 |= (dh2cur_[i] != 0.0f);
            if (nz2) {
                const float *hp = &hist_hp2_[(size_t)t * H2_];
                const float *f = &hist_f2_[(size_t)t * H2_];
                const float *g = &hist_g2_[(size_t)t * H2_];
#if PIPR_NEON
                const float32x4_t ones = vdupq_n_f32(1.0f);
                for (int i = 0; i < H2_; i += 4) {
                    float32x4_t dh = vld1q_f32(dh2cur_.data() + i);
                    float32x4_t fv = vld1q_f32(f + i);
                    float32x4_t gv = vld1q_f32(g + i);
                    float32x4_t hpv = vld1q_f32(hp + i);
                    float32x4_t df = vmulq_f32(vmulq_f32(dh, vsubq_f32(hpv, gv)), vmulq_f32(fv, vsubq_f32(ones, fv)));
                    float32x4_t dg = vmulq_f32(vmulq_f32(dh, vsubq_f32(ones, fv)), vsubq_f32(ones, vmulq_f32(gv, gv)));
                    vst1q_f32(df2_.data() + i, df); vst1q_f32(dg2_.data() + i, dg);
                    vst1q_f32(gbf2_.data() + i, vaddq_f32(vld1q_f32(gbf2_.data() + i), df));
                    vst1q_f32(gbg2_.data() + i, vaddq_f32(vld1q_f32(gbg2_.data() + i), dg));
                    vst1q_f32(gdf2diag_.data() + i, vfmaq_f32(vld1q_f32(gdf2diag_.data() + i), df, hpv));
                    vst1q_f32(gdg2diag_.data() + i, vfmaq_f32(vld1q_f32(gdg2diag_.data() + i), dg, hpv));
                }
#else
                for (int i = 0; i < H2_; ++i) {
                    const float dh = dh2cur_[i];
                    df2_[i] = dh * (hp[i] - g[i]) * f[i] * (1.0f - f[i]);
                    dg2_[i] = dh * (1.0f - f[i]) * (1.0f - g[i] * g[i]);
                    gbf2_[i] += df2_[i]; gbg2_[i] += dg2_[i];
                    gdf2diag_[i] += df2_[i] * hp[i];
                    gdg2diag_[i] += dg2_[i] * hp[i];
                }
#endif
                float *dqhist = &hist_dq2_[(size_t)t * 2 * H2_];
                std::memcpy(dqhist, df2_.data(), (size_t)H2_ * sizeof(float));
                std::memcpy(dqhist + H2_, dg2_.data(), (size_t)H2_ * sizeof(float));

                std::memset(dx2_.data(), 0, (size_t)H1_ * sizeof(float));
                matvec_tinput_transpose_acc_f32(W12f_.data(), df2_.data(), dx2_.data(), H2_, H1_);
                matvec_tinput_transpose_acc_f32(W12g_.data(), dg2_.data(), dx2_.data(), H2_, H1_);
                const float *x = &hist_h1_[(size_t)t * H1_];
                if (use_rms_) {
                    const float r = hist_inv1_[t];
                    float dot = 0.0f;
                    for (int i = 0; i < H1_; ++i) dot += dx2_[i] * x[i];
                    const float coef = (r * r * r) * dot / (float)H1_;
                    for (int i = 0; i < H1_; ++i) dh1cur_[i] += r * dx2_[i] - coef * x[i];
                } else {
                    for (int i = 0; i < H1_; ++i) dh1cur_[i] += dx2_[i];
                }

                if (!cfg_.disable_recurrent_training()) {
                    std::memcpy(dq2low_.data(), df2_.data(), (size_t)H2_ * sizeof(float));
                    std::memcpy(dq2low_.data() + H2_, dg2_.data(), (size_t)H2_ * sizeof(float));
                    std::memset(dz2low_.data(), 0, (size_t)R2_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Q2_.data(), dq2low_.data(), dz2low_.data(), 2 * H2_, R2_);
                    std::memcpy(&hist_dz2_[(size_t)t * R2_], dz2low_.data(), (size_t)R2_ * sizeof(float));
                    std::memset(dh2next_.data(), 0, (size_t)H2_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(P2_.data(), dz2low_.data(), dh2next_.data(), R2_, H2_);
                    for (int i = 0; i < H2_; ++i) {
                        const float dn = dh2next_[i] + dh2cur_[i] * f[i] +
                                         df2diag_[i] * df2_[i] + dg2diag_[i] * dg2_[i];
                        dh2next_[i] = std::clamp(dn, -2.0f, 2.0f);
                    }
                } else {
                    std::memset(dh2next_.data(), 0, (size_t)H2_ * sizeof(float));
                }
            } else {
                std::memset(dh2next_.data(), 0, (size_t)H2_ * sizeof(float));
            }

            bool nz1 = false;
            for (int i = 0; i < H1_; ++i) nz1 |= (dh1cur_[i] != 0.0f);
            if (nz1) {
                const float *hp = &hist_hp1_[(size_t)t * H1_];
                const float *f = &hist_f1_[(size_t)t * H1_];
                const float *g = &hist_g1_[(size_t)t * H1_];
#if PIPR_NEON
                const float32x4_t ones = vdupq_n_f32(1.0f);
                for (int i = 0; i < H1_; i += 4) {
                    float32x4_t dh = vld1q_f32(dh1cur_.data() + i);
                    float32x4_t fv = vld1q_f32(f + i);
                    float32x4_t gv = vld1q_f32(g + i);
                    float32x4_t hpv = vld1q_f32(hp + i);
                    float32x4_t df = vmulq_f32(vmulq_f32(dh, vsubq_f32(hpv, gv)), vmulq_f32(fv, vsubq_f32(ones, fv)));
                    float32x4_t dg = vmulq_f32(vmulq_f32(dh, vsubq_f32(ones, fv)), vsubq_f32(ones, vmulq_f32(gv, gv)));
                    vst1q_f32(df1_.data() + i, df); vst1q_f32(dg1_.data() + i, dg);
                    vst1q_f32(gbf1_.data() + i, vaddq_f32(vld1q_f32(gbf1_.data() + i), df));
                    vst1q_f32(gbg1_.data() + i, vaddq_f32(vld1q_f32(gbg1_.data() + i), dg));
                    vst1q_f32(gdf1diag_.data() + i, vfmaq_f32(vld1q_f32(gdf1diag_.data() + i), df, hpv));
                    vst1q_f32(gdg1diag_.data() + i, vfmaq_f32(vld1q_f32(gdg1diag_.data() + i), dg, hpv));
                }
#else
                for (int i = 0; i < H1_; ++i) {
                    const float dh = dh1cur_[i];
                    df1_[i] = dh * (hp[i] - g[i]) * f[i] * (1.0f - f[i]);
                    dg1_[i] = dh * (1.0f - f[i]) * (1.0f - g[i] * g[i]);
                    gbf1_[i] += df1_[i]; gbg1_[i] += dg1_[i];
                    gdf1diag_[i] += df1_[i] * hp[i];
                    gdg1diag_[i] += dg1_[i] * hp[i];
                }
#endif
                const bool prune_emb = (PIPR_NEURAL_EMB_SKIP_Q8 > 0) && hist_conf_[t] && !hist_train_[t];
                if (!prune_emb && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    const uint8_t eb = hist_c1_[t];
                    rmsprop_row_step_f32(&Ef_[(size_t)eb * H1_], &vEf_[(size_t)eb * H1_], df1_.data(), H1_, emb_lr085, 0.99f, 1e-4f);
                    rmsprop_row_step_f32(&Eg_[(size_t)eb * H1_], &vEg_[(size_t)eb * H1_], dg1_.data(), H1_, emb_lr085, 0.99f, 1e-4f);
                }
                if (!prune_emb && cfg_.use_multi_embeddings() && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    const uint8_t b2v = hist_c2_[t], b3v = hist_c3_[t], b4v = hist_c4_[t];
                    float *wr[3] = {&Emg_[0][(size_t)b2v * H1_], &Emg_[1][(size_t)b3v * H1_], &Emg_[2][(size_t)b4v * H1_]};
                    float *vr[3] = {&vEmg_[0][(size_t)b2v * H1_], &vEmg_[1][(size_t)b3v * H1_], &vEmg_[2][(size_t)b4v * H1_]};
                    rmsprop_rowset_step_f32<3>(wr, vr, dg1_.data(), H1_, emb_lr085, 0.99f, 1e-4f);
                }
                if (!prune_emb && cfg_.use_ngram_embeddings() && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    const uint16_t bi = hist_bg_[t], ti = hist_tg_[t];
                    float *wr[2] = {&Ebg_[(size_t)bi * H1_], &Etg_[(size_t)ti * H1_]};
                    float *vr[2] = {&vEbg_[(size_t)bi * H1_], &vEtg_[(size_t)ti * H1_]};
                    rmsprop_rowset_step_f32<2>(wr, vr, dg1_.data(), H1_, emb_lr099, 0.99f, 1e-4f);
                }
                if (!prune_emb && use_word_emb_ && cfg_.train_embeddings() && !cfg_.disable_input_training()) {
                    std::memset(demb_.data(), 0, (size_t)EIN_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Wef_.data(), df1_.data(), demb_.data(), H1_, EIN_);
                    matvec_tinput_transpose_acc_f32(Weg_.data(), dg1_.data(), demb_.data(), H1_, EIN_);
                    float *wr[4], *vr[4];
                    for (int e = 0; e < 4; ++e) {
                        wr[e] = &Ew_[e][(size_t)hist_widx_[e][t] * ED_];
                        vr[e] = &vEw_[e][(size_t)hist_widx_[e][t] * ED_];
                    }
                    for (int e = 0; e < 4; ++e)
                        rmsprop_row_step_f32(wr[e], vr[e], demb_.data() + (size_t)e * ED_, ED_, word_lr, 0.99f, 1e-4f);
                }
                float *dqhist = &hist_dq1_[(size_t)t * 2 * H1_];
                std::memcpy(dqhist, df1_.data(), (size_t)H1_ * sizeof(float));
                std::memcpy(dqhist + H1_, dg1_.data(), (size_t)H1_ * sizeof(float));

                if (!cfg_.disable_recurrent_training()) {
                    std::memcpy(dq1low_.data(), df1_.data(), (size_t)H1_ * sizeof(float));
                    std::memcpy(dq1low_.data() + H1_, dg1_.data(), (size_t)H1_ * sizeof(float));
                    std::memset(dz1low_.data(), 0, (size_t)R1_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(Q1_.data(), dq1low_.data(), dz1low_.data(), 2 * H1_, R1_);
                    std::memcpy(&hist_dz1_[(size_t)t * R1_], dz1low_.data(), (size_t)R1_ * sizeof(float));
                    std::memset(dh1next_.data(), 0, (size_t)H1_ * sizeof(float));
                    matvec_tinput_transpose_acc_f32(P1_.data(), dz1low_.data(), dh1next_.data(), R1_, H1_);
                    for (int i = 0; i < H1_; ++i) {
                        const float dn = dh1next_[i] + dh1cur_[i] * f[i] +
                                         df1diag_[i] * df1_[i] + dg1diag_[i] * dg1_[i];
                        dh1next_[i] = std::clamp(dn, -2.0f, 2.0f);
                    }
                } else {
                    std::memset(dh1next_.data(), 0, (size_t)H1_ * sizeof(float));
                }
            } else {
                std::memset(dh1next_.data(), 0, (size_t)H1_ * sizeof(float));
            }
        }

        if (full_head_) {
            int nt = 0;
            for (int t = 0; t < K_; ++t) if (hist_train_[t]) {
                std::memcpy(&packH_[(size_t)nt * OD_], &hist_hcat_[(size_t)t * OD_], (size_t)OD_ * sizeof(float));
                std::memcpy(&packD_[(size_t)nt * 256], &hist_dlog_[(size_t)t * 256], 256 * sizeof(float));
                ++nt;
            }
            gemm_chunk_outer_selected_f32(gWout_.data(), packH_.data(), packD_.data(), OD_, 256, nt, OD_, 256);
        } else {
            int nt = 0;
            for (int t = 0; t < K_; ++t) if (hist_train_[t]) {
                std::memcpy(&packH_[(size_t)nt * OD_], &hist_hcat_[(size_t)t * OD_], (size_t)OD_ * sizeof(float));
                std::memcpy(&packD_[(size_t)nt * 16], &hist_dhi_[(size_t)t * 16], 16 * sizeof(float));
                ++nt;
            }
            gemm_chunk_outer_selected_f32(gWhi_.data(), packH_.data(), packD_.data(), OD_, 16, nt, OD_, 16);
            for (int hi = 0; hi < 16; ++hi) {
                nt = 0;
                for (int t = 0; t < K_; ++t) if (hist_train_[t] && (hist_target_[t] >> 4) == hi) {
                    std::memcpy(&packH_[(size_t)nt * OD_], &hist_hcat_[(size_t)t * OD_], (size_t)OD_ * sizeof(float));
                    std::memcpy(&packD_[(size_t)nt * 16], &hist_dlo_[(size_t)t * 16], 16 * sizeof(float));
                    ++nt;
                }
                gemm_chunk_outer_selected_f32(&gWlo_[(size_t)hi * OD_ * 16], packH_.data(), packD_.data(), OD_, 16, nt, OD_, 16);
            }
        }
        if (!cfg_.disable_input_training()) {
            gemm_chunk_outer_selected_f32(gWsf_.data(), hist_s_.data(), hist_dq1_.data(), PIPR_NEURAL_SDIM, H1_, K_, PIPR_NEURAL_SDIM, 2 * H1_);
            gemm_chunk_outer_selected_f32(gWsg_.data(), hist_s_.data(), hist_dq1_.data() + H1_, PIPR_NEURAL_SDIM, H1_, K_, PIPR_NEURAL_SDIM, 2 * H1_);
            gemm_chunk_outer_selected_f32(gWs2f_.data(), hist_s_.data(), hist_dq2_.data(), PIPR_NEURAL_SDIM, H2_, K_, PIPR_NEURAL_SDIM, 2 * H2_);
            gemm_chunk_outer_selected_f32(gWs2g_.data(), hist_s_.data(), hist_dq2_.data() + H2_, PIPR_NEURAL_SDIM, H2_, K_, PIPR_NEURAL_SDIM, 2 * H2_);
            gemm_chunk_outer_selected_f32(gW12f_.data(), hist_x2_.data(), hist_dq2_.data(), H1_, H2_, K_, H1_, 2 * H2_);
            gemm_chunk_outer_selected_f32(gW12g_.data(), hist_x2_.data(), hist_dq2_.data() + H2_, H1_, H2_, K_, H1_, 2 * H2_);
            if (use_word_emb_) {
                gemm_chunk_outer_selected_f32(gWef_.data(), hist_emb_.data(), hist_dq1_.data(), EIN_, H1_, K_, EIN_, 2 * H1_);
                gemm_chunk_outer_selected_f32(gWeg_.data(), hist_emb_.data(), hist_dq1_.data() + H1_, EIN_, H1_, K_, EIN_, 2 * H1_);
            }
        }
        if (!cfg_.disable_recurrent_training()) {
            gemm_chunk_outer_selected_f32(gQ1_.data(), hist_z1_.data(), hist_dq1_.data(), R1_, 2 * H1_, K_, R1_, 2 * H1_);
            gemm_chunk_outer_selected_f32(gP1_.data(), hist_hp1_.data(), hist_dz1_.data(), H1_, R1_, K_, H1_, R1_);
            gemm_chunk_outer_selected_f32(gQ2_.data(), hist_z2_.data(), hist_dq2_.data(), R2_, 2 * H2_, K_, R2_, 2 * H2_);
            gemm_chunk_outer_selected_f32(gP2_.data(), hist_hp2_.data(), hist_dz2_.data(), H2_, R2_, K_, H2_, R2_);
        }

        const float lr = current_lr();
        const float lr1 = lr * std::max<int>(1, (int)cfg_.deep_lr1) * 0.01f;
        const float lr2 = lr * std::max<int>(1, (int)cfg_.deep_lr2) * 0.01f;
        const float outlr = lr * (float)PIPR_NEURAL_OUT_LRMUL;
        const float b2 = 0.99f, eps = 1e-4f, decay = 0.99995f;
        auto opt_vec = [&](float *w, float *v, float *g, int n, float use_lr, float use_decay) noexcept {
            if (!w || n <= 0) return;
            rmsprop_vec_f32(w, v, g, n, use_lr, b2, eps, use_decay);
        };
        if (!cfg_.disable_input_training()) {
            opt_vec(Wsf_.data(), vWsf_.data(), gWsf_.data(), (int)Wsf_.size(), lr1, decay);
            opt_vec(Wsg_.data(), vWsg_.data(), gWsg_.data(), (int)Wsg_.size(), lr1, decay);
            opt_vec(Ws2f_.data(), vWs2f_.data(), gWs2f_.data(), (int)Ws2f_.size(), lr2, decay);
            opt_vec(Ws2g_.data(), vWs2g_.data(), gWs2g_.data(), (int)Ws2g_.size(), lr2, decay);
            opt_vec(W12f_.data(), vW12f_.data(), gW12f_.data(), (int)W12f_.size(), lr2, decay);
            opt_vec(W12g_.data(), vW12g_.data(), gW12g_.data(), (int)W12g_.size(), lr2, decay);
            if (use_word_emb_) {
                opt_vec(Wef_.data(), vWef_.data(), gWef_.data(), (int)Wef_.size(), lr1, decay);
                opt_vec(Weg_.data(), vWeg_.data(), gWeg_.data(), (int)Weg_.size(), lr1, decay);
            }
        }
        if (!cfg_.disable_recurrent_training()) {
            opt_vec(P1_.data(), vP1_.data(), gP1_.data(), (int)P1_.size(), lr1, decay);
            opt_vec(Q1_.data(), vQ1_.data(), gQ1_.data(), (int)Q1_.size(), lr1, decay);
            opt_vec(df1diag_.data(), vdf1diag_.data(), gdf1diag_.data(), H1_, lr1, decay);
            opt_vec(dg1diag_.data(), vdg1diag_.data(), gdg1diag_.data(), H1_, lr1, decay);
            opt_vec(P2_.data(), vP2_.data(), gP2_.data(), (int)P2_.size(), lr2, decay);
            opt_vec(Q2_.data(), vQ2_.data(), gQ2_.data(), (int)Q2_.size(), lr2, decay);
            opt_vec(df2diag_.data(), vdf2diag_.data(), gdf2diag_.data(), H2_, lr2, decay);
            opt_vec(dg2diag_.data(), vdg2diag_.data(), gdg2diag_.data(), H2_, lr2, decay);
        }
        opt_vec(bf1_.data(), vbf1_.data(), gbf1_.data(), H1_, lr1, 1.0f);
        opt_vec(bg1_.data(), vbg1_.data(), gbg1_.data(), H1_, lr1, 1.0f);
        opt_vec(bf2_.data(), vbf2_.data(), gbf2_.data(), H2_, lr2, 1.0f);
        opt_vec(bg2_.data(), vbg2_.data(), gbg2_.data(), H2_, lr2, 1.0f);
        if (full_head_) {
            opt_vec(Wout_.data(), vWout_.data(), gWout_.data(), (int)Wout_.size(), outlr, decay);
            opt_vec(bout_.data(), vbout_.data(), gbout_.data(), 256, outlr, 1.0f);
        } else {
            opt_vec(Whi_.data(), vWhi_.data(), gWhi_.data(), (int)Whi_.size(), outlr, decay);
            opt_vec(Wlo_.data(), vWlo_.data(), gWlo_.data(), (int)Wlo_.size(), outlr, decay);
            opt_vec(bhi_.data(), vbhi_.data(), gbhi_.data(), 16, outlr, 1.0f);
            opt_vec(blo_.data(), vblo_.data(), gblo_.data(), 256, outlr, 1.0f);
        }
    }

    int H1_, H2_, K_, R1_, R2_, ED_, EIN_, HD_, OD_, RS_;
    NeuralLaneConfig cfg_;
    float surp_thresh_, base_lr_;
    uint64_t total_bytes_ = 0, high_events_ = 0;
    int step_k_ = 0;
    bool output_active_ = true;
    bool use_word_emb_ = true, use_rms_ = true, use_skip_ = true, full_head_ = true;
    float head_temp_ = 1.0f;
    bool lstm_core_ = false, out_emb_ = false;
    NeuralLaneStats stats_;
    ByteProbTree tree_;

    std::vector<float> Ef_, vEf_, gEf_, Eg_, vEg_, gEg_, Eo_, vEo_, gEo_;
    std::vector<float> Emg_[3], vEmg_[3], gEmg_[3];
    std::vector<float> Ebg_, vEbg_, gEbg_, Etg_, vEtg_, gEtg_;
    std::vector<float> Ew_[4], vEw_[4], gEw_[4];
    std::vector<float> Wef_, vWef_, gWef_, Weg_, vWeg_, gWeg_, Weo_, vWeo_, gWeo_;
    std::vector<float> Wsf_, vWsf_, gWsf_, Wsg_, vWsg_, gWsg_, Wso_, vWso_, gWso_;
    std::vector<float> Ws2f_, vWs2f_, gWs2f_, Ws2g_, vWs2g_, gWs2g_, Ws2o_, vWs2o_, gWs2o_;
    std::vector<float> W12f_, vW12f_, gW12f_, W12g_, vW12g_, gW12g_, W12o_, vW12o_, gW12o_;
    std::vector<float> P1_, vP1_, gP1_, Q1_, vQ1_, gQ1_;
    std::vector<float> P2_, vP2_, gP2_, Q2_, vQ2_, gQ2_;
    std::vector<float> df1diag_, vdf1diag_, gdf1diag_, dg1diag_, vdg1diag_, gdg1diag_;
    std::vector<float> df2diag_, vdf2diag_, gdf2diag_, dg2diag_, vdg2diag_, gdg2diag_;
    std::vector<float> do1diag_, vdo1diag_, gdo1diag_, do2diag_, vdo2diag_, gdo2diag_;
    std::vector<float> bf1_, vbf1_, gbf1_, bg1_, vbg1_, gbg1_, bo1_, vbo1_, gbo1_;
    std::vector<float> bf2_, vbf2_, gbf2_, bg2_, vbg2_, gbg2_, bo2_, vbo2_, gbo2_;
    std::vector<float> Wout_, vWout_, gWout_, bout_, vbout_, gbout_;
    std::vector<float> Whi_, vWhi_, gWhi_, Wlo_, vWlo_, gWlo_;
    std::vector<float> bhi_, vbhi_, gbhi_, blo_, vblo_, gblo_;
    std::vector<float> h1_, h2_, c1_, c2_, s16_, embv_, x2_, outcat_;
    std::vector<float> pre1f_, pre1g_, pre1o_, pre2f_, pre2g_, pre2o_;
    std::vector<float> z1low_, q1low_, z2low_, q2low_, logits_, probs_, dlog_, dout_;
    std::vector<float> df1_, dg1_, do1_, df2_, dg2_, do2_, dc1tot_, dc2tot_, dc1next_, dc2next_;
    std::vector<float> dq1low_, dz1low_, dq2low_, dz2low_;
    std::vector<float> dx2_, demb_, dh1cur_, dh1next_, dh2cur_, dh2next_;
    std::array<float, 16> phi_{}, plo_{};
    std::array<float, 32> tree16_{};
    int tree16_node_ = 1;
    bool low_ready_ = false;
    std::vector<float> hist_s_, hist_emb_, hist_hp1_, hist_hp2_, hist_z1_, hist_z2_;
    std::vector<float> hist_f1_, hist_g1_, hist_h1_, hist_f2_, hist_g2_, hist_x2_, hist_inv1_;
    std::vector<float> hist_o1_, hist_o2_, hist_cell1_, hist_cell2_, hist_cp1_, hist_cp2_;
    std::vector<float> hist_hcat_, hist_p_, hist_dlog_, hist_phi_, hist_plo_;
    std::vector<float> hist_dhi_, hist_dlo_, hist_dq1_, hist_dq2_, hist_dz1_, hist_dz2_;
    std::vector<float> packH_, packD_;
    std::vector<uint8_t> hist_target_, hist_c1_, hist_c2_, hist_c3_, hist_c4_, hist_train_, hist_conf_;
    std::vector<uint16_t> hist_bg_, hist_tg_;
    std::vector<uint16_t> hist_widx_[4];
    FastTreeCache<PIPR_CACHE_SLOTS> cache_;
#if PIPR_CACHE2_MODE == 2
    FastTreeCache<PIPR_CACHE_SLOTS> cache2_{6.0f};
#elif PIPR_CACHE2_MODE == 3
    FastTreeCache<PIPR_CACHE_SLOTS> cache2_{20.0f};
#elif PIPR_CACHE2_MODE
    FastTreeCache<PIPR_CACHE_SLOTS> cache2_{(float)PIPR_CACHE_SCALE, PIPR_CACHE2_PARTS};
#endif
    FastTreeCache<PIPR_CACHE3_SLOTS> cache3_{(float)PIPR_CACHE3_SCALE,
                                             PIPR_CACHE3_MODE ? PIPR_CACHE3_PARTS : 1,
                                             (float)PIPR_CACHE3_RECENCY};
    FastTreeCache<PIPR_ATTN_SLOTS> attn_{(float)PIPR_ATTN_SCALE, 1,
                                         (float)PIPR_ATTN_RECENCY};
    uint8_t cur_c1_ = 0, cur_c2_ = 0, cur_c3_ = 0, cur_cache_part_ = 0, cur_sep_ = 0;
    uint64_t cur_w0_ = 0;
    uint32_t cur_stem_ = 0, cur_stem2_ = 0, cur_tokid_ = 0;
    int cur_wlen_ = 0;
};


// Online delta-rule associative fast-weight layer.  W is a 256 x D matrix
// mapping the continuous context key k to byte logits.  High-surprise bytes
// apply the exact delta rule W <- decay*W + lr(onehot(y)-p)k^T.
class OnlineDeltaFastWeights {
public:
    explicit OnlineDeltaFastWeights(const NeuralLaneConfig &cfg)
        : D_(std::clamp<int>((int)cfg.dim & ~3, 32, 64)), cfg_(cfg),
          surp_thresh_(cfg.surp_q4 * 0.25f), base_lr_(cfg.lr_x1000 * 0.001f) {
        W_.assign((size_t)256 * D_, 0.0f);
        b_.assign(256, 0.0f);
        k_.assign(D_, 0.0f);
        logits_.assign(256, 0.0f);
        probs_.assign(256, 0.0f);
    }

    inline void start_byte(const NeuralContext &nc) noexcept {
        neural_delta_features(nc, k_.data(), D_);
        matvec_tinput_add_f32(W_.data(), k_.data(), b_.data(), logits_.data(), 256, D_);
        softmax_f32(logits_.data(), probs_.data(), 256);
        tree_.build(probs_.data());
    }

    inline int16_t predict_bit(int bit_idx) const noexcept {
        (void)bit_idx;
        return neural_stretch_prob(tree_.p1());
    }

    inline void update_bit(int bit) noexcept {
        tree_.update(bit);
    }

    inline void end_byte(uint8_t actual) noexcept {
        float pb = std::max(probs_[actual], 1e-7f);
        float surp = -fast_log2f(pb);
        stats_.surprise_bits += surp;
        ++stats_.bytes;
        ++total_bytes_;
        bool high = surp > surp_thresh_;
        if (high) {
            ++stats_.gated_bytes;
            ++high_events_;
        }
        bool warm = cfg_.use_warmup() && total_bytes_ <= 1024;
        int stride = std::max<int>(1, (int)cfg_.reserved);
        bool stride_ok = (stride <= 1) || warm || ((high_events_ + stride - 1) % stride == 0);
        if (!((high && stride_ok) || warm)) {
            ++stats_.skipped_chunks;
            return;
        }

        float lr = base_lr_;
        if (cfg_.use_adaptive_lr()) {
            float s = 1.0f / std::sqrt(1.0f + (float)total_bytes_ * 1.5e-6f);
            lr *= std::max(s, 0.35f);
        }
        const float decay = 0.99965f;
#if PIPR_NEON
        const float32x4_t vdec = vdupq_n_f32(decay);
        const float32x4_t vminw = vdupq_n_f32(-5.0f), vmaxw = vdupq_n_f32(5.0f);
#endif
        alignas(64) float errv[256];
        for (int y = 0; y < 256; ++y)
            errv[y] = lr * (((y == actual) ? 1.0f : 0.0f) - probs_[y]);
        for (int j = 0; j < D_; ++j) {
            float a = k_[j];
            float *wr = &W_[(size_t)j * 256];
#if PIPR_NEON
            float32x4_t va = vdupq_n_f32(a);
            for (int y = 0; y < 256; y += 4) {
                float32x4_t wv = vmulq_f32(vld1q_f32(wr + y), vdec);
                wv = vfmaq_f32(wv, vld1q_f32(errv + y), va);
                wv = vmaxq_f32(vminq_f32(wv, vmaxw), vminw);
                vst1q_f32(wr + y, wv);
            }
#else
            for (int y = 0; y < 256; ++y)
                wr[y] = std::clamp(wr[y] * decay + a * errv[y], -5.0f, 5.0f);
#endif
        }
        for (int y = 0; y < 256; ++y)
            b_[y] = std::clamp(b_[y] * decay + errv[y], -8.0f, 8.0f);
        ++stats_.update_chunks;
    }

    inline const NeuralLaneStats &stats() const noexcept { return stats_; }

private:
    int D_;
    NeuralLaneConfig cfg_;
    float surp_thresh_, base_lr_;
    uint64_t total_bytes_ = 0;
    uint64_t high_events_ = 0;
    NeuralLaneStats stats_;
    ByteProbTree tree_;
    std::vector<float> W_, b_, k_, logits_, probs_;
};


// ---------------------------------------------------------------------------
// W10-6 sparse/Delta-rule associative memory + online LSTM hybrid.
//
// This namespace is a production adaptation of the zero-prior HybridSparseLstmX
// prototype.  Unlike the research driver, prediction and target training are
// split at the byte boundary: begin_byte() publishes three exact 256-way causal
// distributions (sparse-only, dense-LSTM-only, and their additive-logit hybrid),
// while train_byte() applies the online sparse update and records the BPTT
// loss/gradient after the arithmetic coder has revealed the target byte.
// ---------------------------------------------------------------------------
namespace neural_hybridv2 {

static inline uint64_t hx_splitmix64(uint64_t &x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float hx_frand(uint64_t &s, float lo, float hi) noexcept {
    const float u = (float)(hx_splitmix64(s) >> 40) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

static inline float hx_sigmoid(float x) noexcept {
    const float y = std::clamp(-x, -20.0f, 20.0f);
    const float fx = y * 1.4426950408889634f + 0.5f;
    const int ni = (int)std::floor(fx);
    const float r = y - (float)ni * 0.6931471805599453f;
    float p = 0.0083333333f;
    p = p * r + 0.0416666667f;
    p = p * r + 0.1666666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const uint32_t bits = (uint32_t)(ni + 127) << 23;
    float pw;
    std::memcpy(&pw, &bits, 4);
    return 1.0f / (1.0f + p * pw);
}

static inline float hx_sigmoid_prime(float x) noexcept {
    const float y0 = -x;
    const float y = std::clamp(y0, -20.0f, 20.0f);
    if (y != y0) return 0.0f;
    const float fx = y * 1.4426950408889634f + 0.5f;
    const int ni = (int)std::floor(fx);
    const float r = y - (float)ni * 0.6931471805599453f;
    float p = 0.0083333333f;
    p = p * r + 0.0416666667f;
    p = p * r + 0.1666666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    float pp = 0.0416666667f;
    pp = pp * r + 0.1666666667f;
    pp = pp * r + 0.5f;
    pp = pp * r + 1.0f;
    pp = pp * r + 1.0f;
    const uint32_t bits = (uint32_t)(ni + 127) << 23;
    float pw;
    std::memcpy(&pw, &bits, 4);
    const float en = p * pw;
    const float enp = pp * pw;
    const float den = 1.0f + en;
    return enp / (den * den);
}

static inline float hx_tanh(float x) noexcept {
    x = std::clamp(x, -3.0f, 3.0f);
    const float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

static inline float hx_tanh_prime(float x) noexcept {
    if (x <= -3.0f || x >= 3.0f) return 0.0f;
    const float x2 = x * x;
    const float n = x * (27.0f + x2);
    const float d = 27.0f + 9.0f * x2;
    const float np = 27.0f + 3.0f * x2;
    const float dp = 18.0f * x;
    return (np * d - n * dp) / (d * d);
}

static inline float hx_exp(float x) noexcept {
    return std::exp(std::clamp(x, -80.0f, 80.0f));
}

// y[j] += sum_i x[i] * W[i*cols+j]; input-major row-major W.
static inline void hx_matvec_add(const float * __restrict__ W, const float * __restrict__ x,
                                 float * __restrict__ y, int rows, int cols) noexcept {
    for (int i = 0; i < rows; ++i) {
        const float xv = x[i];
        if (xv == 0.0f) continue;
        const float *wr = W + (size_t)i * cols;
#if PIPR_NEON
        const float32x4_t xvv = vdupq_n_f32(xv);
        int j = 0;
        for (; j + 8 <= cols; j += 8) {
            float32x4_t a0 = vld1q_f32(y + j);
            float32x4_t a1 = vld1q_f32(y + j + 4);
            a0 = vfmaq_f32(a0, xvv, vld1q_f32(wr + j));
            a1 = vfmaq_f32(a1, xvv, vld1q_f32(wr + j + 4));
            vst1q_f32(y + j, a0);
            vst1q_f32(y + j + 4, a1);
        }
        for (; j + 4 <= cols; j += 4) {
            float32x4_t a0 = vld1q_f32(y + j);
            a0 = vfmaq_f32(a0, xvv, vld1q_f32(wr + j));
            vst1q_f32(y + j, a0);
        }
        for (; j < cols; ++j) y[j] += xv * wr[j];
#else
        for (int j = 0; j < cols; ++j) y[j] += xv * wr[j];
#endif
    }
}

static inline void hx_matvec(const float *W, const float *x, const float *bias,
                             float *y, int rows, int cols) noexcept {
    if (bias) std::memcpy(y, bias, (size_t)cols * sizeof(float));
    else std::memset(y, 0, (size_t)cols * sizeof(float));
    hx_matvec_add(W, x, y, rows, cols);
}

// dx[i] = sum_j W[i*cols+j] * dy[j].
static inline void hx_matvec_transpose(const float * __restrict__ W, const float * __restrict__ dy,
                                       float * __restrict__ dx, int rows, int cols) noexcept {
    for (int i = 0; i < rows; ++i) {
        const float *wr = W + (size_t)i * cols;
#if PIPR_NEON
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 8 <= cols; j += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(wr + j), vld1q_f32(dy + j));
            a1 = vfmaq_f32(a1, vld1q_f32(wr + j + 4), vld1q_f32(dy + j + 4));
        }
        a0 = vaddq_f32(a0, a1);
        for (; j + 4 <= cols; j += 4) a0 = vfmaq_f32(a0, vld1q_f32(wr + j), vld1q_f32(dy + j));
        float s = vaddvq_f32(a0);
        for (; j < cols; ++j) s += wr[j] * dy[j];
        dx[i] = s;
#else
        float s = 0.0f;
        for (int j = 0; j < cols; ++j) s += wr[j] * dy[j];
        dx[i] = s;
#endif
    }
}

static inline void hx_outer_acc(float *g, const float *x, const float *dy, int rows, int cols) noexcept {
    for (int i = 0; i < rows; ++i) {
        const float xv = x[i];
        if (xv == 0.0f) continue;
        float *gr = g + (size_t)i * cols;
#if PIPR_NEON
        const float32x4_t xvv = vdupq_n_f32(xv);
        int j = 0;
        for (; j + 8 <= cols; j += 8) {
            vst1q_f32(gr + j, vfmaq_f32(vld1q_f32(gr + j), xvv, vld1q_f32(dy + j)));
            vst1q_f32(gr + j + 4, vfmaq_f32(vld1q_f32(gr + j + 4), xvv, vld1q_f32(dy + j + 4)));
        }
        for (; j + 4 <= cols; j += 4)
            vst1q_f32(gr + j, vfmaq_f32(vld1q_f32(gr + j), xvv, vld1q_f32(dy + j)));
        for (; j < cols; ++j) gr[j] += xv * dy[j];
#else
        for (int j = 0; j < cols; ++j) gr[j] += xv * dy[j];
#endif
    }
}

static inline void hx_softmax256(const float *in, float *out) noexcept {
    float mx = in[0];
    for (int i = 1; i < 256; ++i) mx = std::max(mx, in[i]);
    float sum = 0.0f;
    for (int i = 0; i < 256; ++i) {
        out[i] = hx_exp(in[i] - mx);
        sum += out[i];
    }
    const float inv = 1.0f / std::max(sum, 1e-30f);
    for (int i = 0; i < 256; ++i) out[i] *= inv;
}

#if PIPR_GEMM_ACCELERATE
static inline void hx_cblas_gemm_tn(int rows, int cols, int nk,
                                    const float *a, int lda,
                                    const float *b, int ldb,
                                    float *g, int ldg) noexcept {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, rows, cols, nk, 1.0f,
                a, lda, b, ldb, 1.0f, g, ldg);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
}
#endif

static inline void hx_rmsprop_update(std::vector<float> &w, std::vector<float> &v, std::vector<float> &g,
                                     float lr, float decay = 0.99995f, float beta = 0.99f,
                                     float eps = 1e-4f) noexcept {
    for (size_t i = 0; i < w.size(); ++i) {
        v[i] = beta * v[i] + (1.0f - beta) * g[i] * g[i];
        w[i] = decay * w[i] - lr * g[i] / (std::sqrt(v[i]) + eps);
        g[i] = 0.0f;
    }
}

static inline bool hx_wordch(uint8_t c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static inline uint32_t hx_mix32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline uint64_t hx_mix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

#ifndef PIPR_HYBRID_SPARSE_ORDER_BITS
#define PIPR_HYBRID_SPARSE_ORDER_BITS 14
#endif
#ifndef PIPR_HYBRID_SPARSE_WORD_BITS
#define PIPR_HYBRID_SPARSE_WORD_BITS 14
#endif

// Sparse neural context-output memory: hashed suffix/word contexts own direct
// 256-way softmax logits.  Each active row is updated immediately after its
// target byte, making this a multi-scale associative fast-weight memory.
struct HxSparseContextOutput {
    struct Tab {
        int rows = 0;
        std::vector<float> w;
    };

    std::vector<Tab> tabs;
    std::vector<float> bias;
    int orders = 8;
    int obits = PIPR_HYBRID_SPARSE_ORDER_BITS;
    int wbits = PIPR_HYBRID_SPARSE_WORD_BITS;

    // Causal extractor state: h[0] is the most recent byte.
    uint8_t h[8] = {0};
    uint64_t wh = 0, pw = 0, stem = 0;
    int wl = 0;

    std::array<float *, 11> rows{};
    std::array<uint32_t, 11> ids{};
    std::array<int, 11> rowtab{};
    int na = 0;

    explicit HxSparseContextOutput(int orders_ = 8) : orders(orders_) {
        auto add = [&](int r) {
            Tab t;
            t.rows = r;
            t.w.assign((size_t)r * 256, 0.0f);
            tabs.push_back(std::move(t));
        };
        add(256);
        add(65536);
        for (int o = 3; o <= 8; ++o) add(1 << obits);
        add(1 << wbits);
        add(1 << wbits);
        add(1 << wbits);
        bias.assign(256, 0.0f);
    }

    HxSparseContextOutput(const HxSparseContextOutput &o)
        : tabs(o.tabs), bias(o.bias), orders(o.orders), obits(o.obits), wbits(o.wbits),
          wh(o.wh), pw(o.pw), stem(o.stem), wl(o.wl), ids(o.ids), rowtab(o.rowtab), na(0) {
        std::memcpy(h, o.h, sizeof(h));
        rows.fill(nullptr);
        if (o.na > 0) {
            prepare();
        }
    }

    HxSparseContextOutput &operator=(const HxSparseContextOutput &o) {
        if (this == &o) return *this;
        tabs = o.tabs;
        bias = o.bias;
        orders = o.orders;
        obits = o.obits;
        wbits = o.wbits;
        std::memcpy(h, o.h, sizeof(h));
        wh = o.wh;
        pw = o.pw;
        stem = o.stem;
        wl = o.wl;
        ids = o.ids;
        rowtab = o.rowtab;
        rows.fill(nullptr);
        na = 0;
        if (o.na > 0) prepare();
        return *this;
    }

    void reset_state() noexcept {
        std::memset(h, 0, sizeof(h));
        wh = 0;
        pw = 0;
        stem = 0;
        wl = 0;
        na = 0;
        rows.fill(nullptr);
        ids.fill(0);
    }

    inline void prepare() noexcept {
        int nf = 0;
        ids[nf] = (uint32_t)h[0];
        rowtab[nf] = 0;
        rows[nf] = tabs[0].w.data() + ((size_t)ids[nf] << 8);
        ++nf;
        const uint32_t packed2 = ((uint32_t)h[1] << 8) | h[0];
        ids[nf] = packed2;
        rowtab[nf] = 1;
        rows[nf] = tabs[1].w.data() + ((size_t)ids[nf] << 8);
        ++nf;
        const uint32_t packed3 = ((uint32_t)h[2] << 16) | packed2;
        const uint32_t packed4 = ((uint32_t)h[3] << 24) | packed3;
        const uint64_t packed5 = ((uint64_t)h[4] << 32) | packed4;
        const uint64_t packed6 = ((uint64_t)h[5] << 40) | packed5;
        const uint64_t packed7 = ((uint64_t)h[6] << 48) | packed6;
        const uint64_t packed8 = ((uint64_t)h[7] << 56) | packed7;
        const uint32_t om = (1u << obits) - 1u;
        if (orders >= 3) {
            ids[nf] = hx_mix32(packed3 ^ 0x33000000u) & om;
            rowtab[nf] = 2;
            rows[nf] = tabs[2].w.data() + ((size_t)ids[nf] << 8);
            ++nf;
        }
        if (orders >= 4) {
            ids[nf] = hx_mix32(packed4 ^ 0x44000000u) & om;
            rowtab[nf] = 3;
            rows[nf] = tabs[3].w.data() + ((size_t)ids[nf] << 8);
            ++nf;
        }
        if (orders >= 5) {
            ids[nf] = (uint32_t)hx_mix64(packed5 ^ 0x5500000000000000ULL) & om;
            rowtab[nf] = 4;
            rows[nf] = tabs[4].w.data() + ((size_t)ids[nf] << 8);
            ++nf;
        }
        if (orders >= 6) {
            ids[nf] = (uint32_t)hx_mix64(packed6 ^ 0x6600000000000000ULL) & om;
            rowtab[nf] = 5;
            rows[nf] = tabs[5].w.data() + ((size_t)ids[nf] << 8);
            ++nf;
        }
        if (orders >= 7) {
            ids[nf] = (uint32_t)hx_mix64(packed7 ^ 0x7700000000000000ULL) & om;
            rowtab[nf] = 6;
            rows[nf] = tabs[6].w.data() + ((size_t)ids[nf] << 8);
            ++nf;
        }
        if (orders >= 8) {
            ids[nf] = (uint32_t)hx_mix64(packed8 ^ 0x8800000000000000ULL) & om;
            rowtab[nf] = 7;
            rows[nf] = tabs[7].w.data() + ((size_t)ids[nf] << 8);
            ++nf;
        }
        const uint32_t wm = (1u << wbits) - 1u;
        const uint64_t lenmix = (uint64_t)(wl < 16 ? wl : 16);
        ids[nf] = (uint32_t)hx_mix64(wh ^ lenmix * 0x9e3779b97f4a7c15ULL ^ 0x77aa55ccdd001122ULL) & wm;
        rowtab[nf] = 8;
        rows[nf] = tabs[8].w.data() + ((size_t)ids[nf] << 8);
        ++nf;
        ids[nf] = (uint32_t)hx_mix64(pw ^ lenmix * 0x517cc1b727220a95ULL ^ 0x123456789abcdef0ULL) & wm;
        rowtab[nf] = 9;
        rows[nf] = tabs[9].w.data() + ((size_t)ids[nf] << 8);
        ++nf;
        ids[nf] = (uint32_t)hx_mix64(stem ^ lenmix * 0x27d4eb2f165667c5ULL ^ 0x8877665544332211ULL) & wm;
        rowtab[nf] = 10;
        rows[nf] = tabs[10].w.data() + ((size_t)ids[nf] << 8);
        ++nf;
        na = nf;
    }

    inline void add_logits(float *z, float rowscale = 1.0f) const noexcept {
#if PIPR_NEON
        for (int j = 0; j < 256; j += 4) vst1q_f32(z + j, vld1q_f32(bias.data() + j));
#else
        for (int j = 0; j < 256; ++j) z[j] = bias[j];
#endif
        for (int f = 0; f < na; ++f) {
            const float *r = rows[f];
#if PIPR_NEON
            for (int j = 0; j < 256; j += 4)
                vst1q_f32(z + j, vfmaq_n_f32(vld1q_f32(z + j), vld1q_f32(r + j), rowscale));
#else
            for (int j = 0; j < 256; ++j) z[j] += rowscale * r[j];
#endif
        }
    }

    // dnats is softmax-onehot in natural-log units.  The immediate sparse SGD
    // step is intentionally inside end-of-byte training; prediction is pure.
    inline void update_rows(const float *dnats, float lr, bool apply, float rowscale = 1.0f) noexcept {
        if (!apply) return;
        const float lrb = lr;
        const float lrf = lr / std::sqrt((float)na);
#if PIPR_NEON
        for (int j = 0; j < 256; j += 4) {
            const float32x4_t pp = vld1q_f32(dnats + j);
            const float32x4_t bb = vld1q_f32(bias.data() + j);
            vst1q_f32(bias.data() + j, vmlsq_n_f32(bb, pp, lrb));
        }
#else
        for (int j = 0; j < 256; ++j) bias[j] -= lrb * dnats[j];
#endif
        for (int f = 0; f < na; ++f) {
            float *r = rows[f];
#if PIPR_NEON
            for (int j = 0; j < 256; j += 4) {
                const float32x4_t pp = vld1q_f32(dnats + j);
                const float32x4_t rr = vld1q_f32(r + j);
                vst1q_f32(r + j, vmlsq_n_f32(rr, pp, lrf * rowscale));
            }
#else
            for (int j = 0; j < 256; ++j) r[j] -= lrf * rowscale * dnats[j];
#endif
        }
    }

    inline void update_state(uint8_t y) noexcept {
        std::memmove(h + 1, h, 7);
        h[0] = y;
        if (hx_wordch(y)) {
            wh = wh * 1315423911u + y + 0x9e3779b97f4a7c15ULL;
            ++wl;
            if (wl < 5) stem = stem * 1315423911u + y + 0x9e3779b97f4a7c15ULL;
            if (wl == 1) stem = (uint64_t)y + 0x9e3779b97f4a7c15ULL;
        } else {
            if (wl > 0) pw = wh;
            wh = 0;
            stem = 0;
            wl = 0;
        }
    }
};

// Dense h-to-256 logits head used by the hybrid recurrent/sparse model.
struct HxFullHead {
    int H = 0;
    std::vector<float> W, vW, gW, dxs;

    void init(int H_, uint64_t seed) {
        H = H_;
        uint64_t rng = seed ^ ((uint64_t)H << 17);
        const float scale = 0.15f / std::sqrt((float)H);
        W.resize((size_t)H * 256);
        for (float &x : W) x = hx_frand(rng, -scale, scale);
        vW.assign(W.size(), 0.002f);
        gW.assign(W.size(), 0.0f);
        dxs.assign(H, 0.0f);
    }

    inline void add_logits(const float *h, float *z) const noexcept {
        hx_matvec_add(W.data(), h, z, H, 256);
    }

    inline void direct_grad(const float *dy, float *dh) const noexcept {
        hx_matvec_transpose(W.data(), dy, dh, H, 256);
    }

    void update(float lr) noexcept {
        hx_rmsprop_update(W, vW, gW, lr * 1.35f);
    }
};

// Generic full-matrix LSTM layer with arbitrary dense input vector.  The
// reverse-mode implementation exposes exact input gradients so byte/ngram/word
// embeddings can be trained online at chunk boundaries.
struct HxGenericLstm {
    int H, D, K;
    float lr;
    bool use_blas = false;
    std::vector<float> W[4], vW[4], gW[4], U[4], vU[4], gU[4], b[4], vb[4], gb[4];
    std::vector<float> h, c, dhnext, dcnext, tmp[4];
    std::vector<float> hx, hhp, hcc, hpre, hcn, hh, hdx, dgates;
    int step = 0;

    HxGenericLstm(int H_ = 64, int D_ = 16, int K_ = 32, float lr_ = 0.006f,
                  uint64_t seed = 0x474c53544dULL, bool blas = false)
        : H(H_), D(D_), K(K_), lr(lr_), use_blas(blas) {
        uint64_t rng = seed ^ ((uint64_t)H << 20) ^ ((uint64_t)D << 8) ^ (uint64_t)K;
        auto initv = [&](size_t n, float sc) {
            std::vector<float> a(n);
            for (float &x : a) x = hx_frand(rng, -sc, sc);
            return a;
        };
        for (int g = 0; g < 4; ++g) {
            W[g] = initv((size_t)D * H, 0.28f / std::sqrt((float)D));
            U[g] = initv((size_t)H * H, 0.32f / std::sqrt((float)H));
            b[g].assign(H, 0.0f);
            vW[g].assign(W[g].size(), 0.002f);
            gW[g].assign(W[g].size(), 0.0f);
            vU[g].assign(U[g].size(), 0.002f);
            gU[g].assign(U[g].size(), 0.0f);
            vb[g].assign(H, 0.002f);
            gb[g].assign(H, 0.0f);
        }
        for (int i = 0; i < H; ++i) b[1][i] = 1.0f;
        h.assign(H, 0.0f);
        c.assign(H, 0.0f);
        dhnext.assign(H, 0.0f);
        dcnext.assign(H, 0.0f);
        for (int z = 0; z < 4; ++z) tmp[z].assign(H, 0.0f);
        hx.assign((size_t)K * D, 0.0f);
        hhp.assign((size_t)K * H, 0.0f);
        hcc.assign((size_t)K * H, 0.0f);
        hpre.assign((size_t)K * 4 * H, 0.0f);
        hcn.assign((size_t)K * H, 0.0f);
        hh.assign((size_t)K * H, 0.0f);
        hdx.assign((size_t)K * D, 0.0f);
        dgates.assign((size_t)K * 4 * H, 0.0f);
    }

    void reset_state() noexcept {
        std::fill(h.begin(), h.end(), 0.0f);
        std::fill(c.begin(), c.end(), 0.0f);
        std::fill(dhnext.begin(), dhnext.end(), 0.0f);
        std::fill(dcnext.begin(), dcnext.end(), 0.0f);
        step = 0;
    }

    inline void forward_input(const float *x) noexcept {
        const int k = step;
        std::memcpy(hx.data() + (size_t)k * D, x, (size_t)D * sizeof(float));
        std::memcpy(hhp.data() + (size_t)k * H, h.data(), (size_t)H * sizeof(float));
        std::memcpy(hcc.data() + (size_t)k * H, c.data(), (size_t)H * sizeof(float));
        float *pre = hpre.data() + (size_t)k * 4 * H;
        for (int g = 0; g < 4; ++g) {
            hx_matvec(W[g].data(), x, b[g].data(), tmp[g].data(), D, H);
            hx_matvec_add(U[g].data(), h.data(), tmp[g].data(), H, H);
            std::memcpy(pre + (size_t)g * H, tmp[g].data(), (size_t)H * sizeof(float));
        }
        float *cnout = hcn.data() + (size_t)k * H;
        float *hout = hh.data() + (size_t)k * H;
        for (int i = 0; i < H; ++i) {
            const float ii = hx_sigmoid(pre[i]);
            const float ff = hx_sigmoid(pre[H + i]);
            const float oo = hx_sigmoid(pre[2 * H + i]);
            const float gg = hx_tanh(pre[3 * H + i]);
            const float cn = ff * c[i] + ii * gg;
            const float hn = oo * hx_tanh(cn);
            c[i] = cn;
            h[i] = hn;
            cnout[i] = cn;
            hout[i] = hn;
        }
        ++step;
    }

    bool backward_lstm(const float *extra_direct, bool apply_update) noexcept {
        const int nk = step;
        if (!nk) return false;
        std::fill(dhnext.begin(), dhnext.end(), 0.0f);
        std::fill(dcnext.begin(), dcnext.end(), 0.0f);
        std::fill(dgates.begin(), dgates.end(), 0.0f);
        std::fill(hdx.begin(), hdx.end(), 0.0f);
        std::vector<float> pass(H), dx(D), dhp(H), tx(D), thv(H);
        for (int t = nk - 1; t >= 0; --t) {
            const float *pre = hpre.data() + (size_t)t * 4 * H;
            const float *cp = hcc.data() + (size_t)t * H;
            const float *cn = hcn.data() + (size_t)t * H;
            float *dg = dgates.data() + (size_t)t * 4 * H;
            for (int i = 0; i < H; ++i) {
                const float direct = extra_direct ? extra_direct[(size_t)t * H + i] : 0.0f;
                pass[i] = dhnext[i] + direct;
            }
            std::fill(dx.begin(), dx.end(), 0.0f);
            std::fill(dhp.begin(), dhp.end(), 0.0f);
            for (int i = 0; i < H; ++i) {
                const float ii = hx_sigmoid(pre[i]);
                const float ff = hx_sigmoid(pre[H + i]);
                const float oo = hx_sigmoid(pre[2 * H + i]);
                const float gg = hx_tanh(pre[3 * H + i]);
                const float th = hx_tanh(cn[i]);
                const float dhv = pass[i];
                const float dpre_o = dhv * th * hx_sigmoid_prime(pre[2 * H + i]);
                const float dc = dhv * oo * hx_tanh_prime(cn[i]) + dcnext[i];
                const float dpre_f = dc * cp[i] * hx_sigmoid_prime(pre[H + i]);
                const float dpre_i = dc * gg * hx_sigmoid_prime(pre[i]);
                const float dpre_g = dc * ii * hx_tanh_prime(pre[3 * H + i]);
                dg[i] = dpre_i;
                dg[H + i] = dpre_f;
                dg[2 * H + i] = dpre_o;
                dg[3 * H + i] = dpre_g;
                gb[0][i] += dpre_i;
                gb[1][i] += dpre_f;
                gb[2][i] += dpre_o;
                gb[3][i] += dpre_g;
                dcnext[i] = std::clamp(dc * ff, -3.0f, 3.0f);
            }
            const float *inp = hx.data() + (size_t)t * D;
            const float *hp = hhp.data() + (size_t)t * H;
            for (int g = 0; g < 4; ++g) {
                const float *ds = dg + (size_t)g * H;
                if (!use_blas) {
                    hx_outer_acc(gW[g].data(), inp, ds, D, H);
                    hx_outer_acc(gU[g].data(), hp, ds, H, H);
                }
                hx_matvec_transpose(W[g].data(), ds, tx.data(), D, H);
                hx_matvec_transpose(U[g].data(), ds, thv.data(), H, H);
                for (int i = 0; i < D; ++i) dx[i] += tx[i];
                for (int i = 0; i < H; ++i) dhp[i] += thv[i];
            }
            std::memcpy(hdx.data() + (size_t)t * D, dx.data(), (size_t)D * sizeof(float));
            for (int i = 0; i < H; ++i) dhnext[i] = std::clamp(dhp[i], -3.0f, 3.0f);
        }
#if PIPR_GEMM_ACCELERATE
        if (use_blas) {
            for (int g = 0; g < 4; ++g) {
                const float *dgt = dgates.data() + (size_t)g * H;
                hx_cblas_gemm_tn(D, H, nk, hx.data(), D, dgt, 4 * H, gW[g].data(), H);
                hx_cblas_gemm_tn(H, H, nk, hhp.data(), H, dgt, 4 * H, gU[g].data(), H);
            }
        }
#endif
        if (apply_update) update(lr);
        return true;
    }

    void update(float lrv) noexcept {
        for (int g = 0; g < 4; ++g) {
            hx_rmsprop_update(W[g], vW[g], gW[g], lrv);
            hx_rmsprop_update(U[g], vU[g], gU[g], lrv);
            hx_rmsprop_update(b[g], vb[g], gb[g], lrv, 1.0f);
        }
    }
};

// Sparse-updated trainable embedding table.  Only rows activated in the
// current chunk receive RMSProp updates.
struct HxSparseEmbedding {
    int rows = 0, D = 0;
    std::vector<float> w, v, g;
    std::vector<uint8_t> inflight;
    std::vector<int> touched;

    HxSparseEmbedding() = default;
    HxSparseEmbedding(int rows_, int D_, uint64_t seed, float scale) : rows(rows_), D(D_) {
        w.resize((size_t)rows * D);
        uint64_t rng = seed;
        for (float &x : w) x = hx_frand(rng, -scale, scale);
        v.assign(w.size(), 0.002f);
        g.assign(w.size(), 0.0f);
        inflight.assign(rows, 0);
    }

    inline const float *row(int id) const noexcept {
        return w.data() + (size_t)id * D;
    }

    inline void mark(int id) noexcept {
        if (!inflight[id]) {
            inflight[id] = 1;
            touched.push_back(id);
        }
    }

    inline void add_grad(int id, const float *dx) noexcept {
        float *gr = g.data() + (size_t)id * D;
        for (int i = 0; i < D; ++i) gr[i] += dx[i];
    }

    void update(float lr) noexcept {
        for (int id : touched) {
            const size_t off = (size_t)id * D;
            for (int i = 0; i < D; ++i) {
                const size_t q = off + (size_t)i;
                v[q] = 0.99f * v[q] + 0.01f * g[q] * g[q];
                w[q] = 0.99995f * w[q] - lr * g[q] / (std::sqrt(v[q]) + 1e-4f);
                g[q] = 0.0f;
            }
            inflight[id] = 0;
        }
        touched.clear();
    }
};

// Input feature embedding bundle: previous byte + exact bigram + hashed
// trigram + current-word state.
struct HxInputEmbBundle {
    int D = 0;
    HxSparseEmbedding eb, e2, e3, ew;
    std::vector<float> x;
    std::vector<int> hb, h2, h3, hw;

    explicit HxInputEmbBundle(int K = 32)
        : eb(256, 16, 0x494556001ULL, 0.20f / 4.0f),
          e2(65536, 8, 0x494556002ULL, 0.10f),
          e3(16384, 8, 0x494556003ULL, 0.09f),
          ew(16384, 8, 0x494556004ULL, 0.09f) {
        D = 40;
        x.assign(D, 0.0f);
        hb.assign(K, 0);
        h2.assign(K, 0);
        h3.assign(K, 0);
        hw.assign(K, 0);
    }

    inline void prepare(int k, uint8_t prev, const HxSparseContextOutput &sp) noexcept {
        const float *rb = eb.row(prev);
        std::memcpy(x.data(), rb, 16 * sizeof(float));
        const uint32_t p2 = ((uint32_t)sp.h[1] << 8) | sp.h[0];
        const uint32_t p3 = ((uint32_t)sp.h[2] << 16) | p2;
        const int id2 = (int)p2;
        const int id3 = (int)(hx_mix32(p3 ^ 0x63000000u) & 16383u);
        const uint64_t lenmix = (uint64_t)(sp.wl < 16 ? sp.wl : 16);
        const int idw = (int)(hx_mix64(sp.wh ^ lenmix * 0x9e3779b97f4a7c15ULL ^
                                       0x5151515151515151ULL) & 16383u);
        std::memcpy(x.data() + 16, e2.row(id2), 8 * sizeof(float));
        std::memcpy(x.data() + 24, e3.row(id3), 8 * sizeof(float));
        std::memcpy(x.data() + 32, ew.row(idw), 8 * sizeof(float));
        hb[k] = prev;
        h2[k] = id2;
        h3[k] = id3;
        hw[k] = idw;
        eb.mark(prev);
        e2.mark(id2);
        e3.mark(id3);
        ew.mark(idw);
    }

    void distribute_and_update(const HxGenericLstm &core, int nk, float lr) noexcept {
        for (int t = 0; t < nk; ++t) {
            const float *dx = core.hdx.data() + (size_t)t * D;
            eb.add_grad(hb[t], dx);
            e2.add_grad(h2[t], dx + 16);
            e3.add_grad(h3[t], dx + 24);
            ew.add_grad(hw[t], dx + 32);
        }
        eb.update(lr * 0.85f);
        e2.update(lr * 0.85f);
        e3.update(lr * 0.85f);
        ew.update(lr * 0.85f);
    }
};

// Additive-logit hybrid of sparse fast-memory output and a BPTT LSTM residual.
struct HxHybridSparseLstm {
    HxGenericLstm core;
    HxFullHead fhead;
    HxSparseContextOutput sparse;
    HxInputEmbBundle ein;
    float sparse_lr, rowscale;
    std::vector<float> z_sparse, z_dense, z_combined, p_sparse, p_dense, p_combined, dnats, hist_dlog, direct, dh;
    bool have_prediction = false;
    int pred_k = 0;

    HxHybridSparseLstm(int H = 64, int K = 32, float lr = 0.008f, float slr = 0.45f,
                       bool blas = false, int orders = 8, float rowscale_ = 1.0f)
        : core(H, 40, K, lr, 0x584c53544dULL, blas), sparse(orders), ein(K),
          sparse_lr(slr), rowscale(rowscale_) {
        const uint64_t rng = 0x5846554c4c484541ULL ^ ((uint64_t)H << 20) ^ (uint64_t)K;
        fhead.init(H, rng);
        z_sparse.assign(256, 0.0f);
        z_dense.assign(256, 0.0f);
        z_combined.assign(256, 0.0f);
        p_sparse.assign(256, 0.0f);
        p_dense.assign(256, 0.0f);
        p_combined.assign(256, 0.0f);
        dnats.assign(256, 0.0f);
        hist_dlog.assign((size_t)K * 256, 0.0f);
        dh.assign(H, 0.0f);
    }

    void reset_state() noexcept {
        core.reset_state();
        sparse.reset_state();
        have_prediction = false;
        pred_k = 0;
    }

    // Causal prediction for the next byte.  prev is the preceding plaintext
    // byte (zero at position zero); no target-dependent state is consumed here.
    inline void begin_byte(uint8_t prev) noexcept {
        const int k = core.step;
        sparse.prepare();
        ein.prepare(k, prev, sparse);
        core.forward_input(ein.x.data());
        const float *hv = core.hh.data() + (size_t)k * core.H;
        sparse.add_logits(z_sparse.data(), rowscale);
        std::memcpy(z_combined.data(), z_sparse.data(), 256 * sizeof(float));
        fhead.add_logits(hv, z_combined.data());
        std::memset(z_dense.data(), 0, 256 * sizeof(float));
        fhead.add_logits(hv, z_dense.data());
        hx_softmax256(z_sparse.data(), p_sparse.data());
        hx_softmax256(z_dense.data(), p_dense.data());
        hx_softmax256(z_combined.data(), p_combined.data());
        have_prediction = true;
        pred_k = k;
    }

    // Train exactly the distribution published by begin_byte().  The sparse
    // state advances only after the target has been scored, preserving causality.
    inline void train_byte(uint8_t target) noexcept {
        if (!have_prediction) return;
        const int k = pred_k;
        for (int j = 0; j < 256; ++j) dnats[j] = p_combined[j];
        dnats[target] -= 1.0f;
        sparse.update_rows(dnats.data(), sparse_lr, true, rowscale);
        float *hd = hist_dlog.data() + (size_t)k * 256;
        for (int j = 0; j < 256; ++j) hd[j] = dnats[j] * 1.4426950408889634f;
        sparse.update_state(target);
        have_prediction = false;
        if (core.step == core.K) {
            backward(true);
            core.step = 0;
        }
    }

    void backward(bool apply) noexcept {
        const int nk = core.step;
        if (!nk) return;
        direct.assign((size_t)nk * core.H, 0.0f);
        for (int t = nk - 1; t >= 0; --t) {
            const float *dy = hist_dlog.data() + (size_t)t * 256;
            fhead.direct_grad(dy, dh.data());
            std::memcpy(direct.data() + (size_t)t * core.H, dh.data(), (size_t)core.H * sizeof(float));
            if (!core.use_blas) {
                const float *hv = core.hh.data() + (size_t)t * core.H;
                hx_outer_acc(fhead.gW.data(), hv, dy, core.H, 256);
            }
        }
#if PIPR_GEMM_ACCELERATE
        if (core.use_blas) {
            hx_cblas_gemm_tn(core.H, 256, nk, core.hh.data(), core.H,
                             hist_dlog.data(), 256, fhead.gW.data(), 256);
        }
#endif
        core.backward_lstm(direct.data(), apply);
        if (apply) ein.distribute_and_update(core, nk, core.lr);
        if (apply) fhead.update(core.lr);
    }
};

// Byte-boundary adapter used by NeuralLane.  It owns three exact binary prefix
// trees so bit conditional probabilities are simple tree-mass ratios.
class HxByteExpert {
public:
    explicit HxByteExpert(const NeuralLaneConfig &cfg)
        : model_(std::clamp<int>((int)cfg.hidden2 & ~3, 32, 64),
                 std::clamp<int>((int)cfg.bptt, 16, 32), 0.008f, 0.45f,
                 PIPR_GEMM_ACCELERATE != 0, 8, 1.0f) {}

    inline void start_byte(const NeuralContext &nc) noexcept {
        model_.begin_byte(nc.c1);
        tree_combined_.build(model_.p_combined.data());
        tree_sparse_.build(model_.p_sparse.data());
        tree_dense_.build(model_.p_dense.data());
    }

    inline int16_t combined_predict_bit() const noexcept {
        return neural_stretch_prob(tree_combined_.p1());
    }

    inline int16_t sparse_predict_bit() const noexcept {
        return neural_stretch_prob(tree_sparse_.p1());
    }

    inline int16_t dense_predict_bit() const noexcept {
        return neural_stretch_prob(tree_dense_.p1());
    }

    inline void update_bit(int bit) noexcept {
        tree_combined_.update(bit);
        tree_sparse_.update(bit);
        tree_dense_.update(bit);
    }

    inline void end_byte(uint8_t actual) noexcept {
        model_.train_byte(actual);
    }

private:
    HxHybridSparseLstm model_;
    ByteProbTree tree_combined_, tree_sparse_, tree_dense_;
};

} // namespace neural_hybridv2


#ifndef PIPR_NEURAL_HYBRID_REPLACE_DEEP
#define PIPR_NEURAL_HYBRID_REPLACE_DEEP 0
#endif
#ifndef PIPR_NEURAL_HYBRID_MAP
#define PIPR_NEURAL_HYBRID_MAP 0
#endif

// Unified optional lane wrapper.  Mode bit0 and bit1 can be ablated separately
// or enabled together; MGU evidence lands in post-structural mixer slots 40+.
class NeuralLane {
public:
    explicit NeuralLane(const NeuralLaneConfig &cfg) : cfg_(cfg) {
        if (cfg_.use_deep()) {
            if (use_hybrid_max()) {
                hybrid_ = std::make_unique<neural_hybridv2::HxByteExpert>(cfg_);
#if !PIPR_NEURAL_HYBRID_REPLACE_DEEP
                deep_ = std::make_unique<OnlineByteDeep>(cfg_);
#endif
            } else {
                deep_ = std::make_unique<OnlineByteDeep>(cfg_);
            }
            if (!hybrid_ && (cfg_.deep_core & 16) == 0) {
                // The auxiliary expert is the proven W5 MGU for the lighter deep
                // modes.  Hybrid max uses aux slots 11/12 for its dense/sparse
                // experts instead, avoiding a second large recurrent copy.
                NeuralLaneConfig acfg = cfg_;
                if (acfg.hidden > PIPR_NEURAL_AUX_MAX_HIDDEN) acfg.hidden = PIPR_NEURAL_AUX_MAX_HIDDEN;
                aux_mgu_ = std::make_unique<OnlineByteMgu>(acfg);
            }
        } else if (cfg_.use_mgu()) mgu_ = std::make_unique<OnlineByteMgu>(cfg_);
        if (cfg_.use_delta()) delta_ = std::make_unique<OnlineDeltaFastWeights>(cfg_);
    }

    NeuralLane(const NeuralLane &o) : cfg_(o.cfg_) {
        if (o.deep_) deep_ = std::make_unique<OnlineByteDeep>(*o.deep_);
        if (o.hybrid_) hybrid_ = std::make_unique<neural_hybridv2::HxByteExpert>(*o.hybrid_);
        if (o.aux_mgu_) aux_mgu_ = std::make_unique<OnlineByteMgu>(*o.aux_mgu_);
        if (o.mgu_) mgu_ = std::make_unique<OnlineByteMgu>(*o.mgu_);
        if (o.delta_) delta_ = std::make_unique<OnlineDeltaFastWeights>(*o.delta_);
    }

    NeuralLane &operator=(const NeuralLane &o) {
        if (this == &o) return *this;
        cfg_ = o.cfg_;
        deep_.reset(); hybrid_.reset(); aux_mgu_.reset(); mgu_.reset(); delta_.reset();
        if (o.deep_) deep_ = std::make_unique<OnlineByteDeep>(*o.deep_);
        if (o.hybrid_) hybrid_ = std::make_unique<neural_hybridv2::HxByteExpert>(*o.hybrid_);
        if (o.aux_mgu_) aux_mgu_ = std::make_unique<OnlineByteMgu>(*o.aux_mgu_);
        if (o.mgu_) mgu_ = std::make_unique<OnlineByteMgu>(*o.mgu_);
        if (o.delta_) delta_ = std::make_unique<OnlineDeltaFastWeights>(*o.delta_);
        return *this;
    }

    inline bool enabled() const noexcept { return cfg_.enabled(); }

    inline void start_byte(const NeuralContext &nc) noexcept {
        if (deep_) deep_->start_byte(nc);
        if (hybrid_) hybrid_->start_byte(nc);
        if (aux_mgu_) aux_mgu_->start_byte(nc);
        if (mgu_) mgu_->start_byte(nc);
        if (delta_) delta_->start_byte(nc);
    }

    inline void predict_bit(int bit_idx, int hi, int16_t &d_mgu, int16_t &d_delta, int16_t &d_cache,
                            int16_t &d_cache3, int16_t &d_attn, int16_t &a_mgu, int16_t &a_cache2,
                            int16_t &a_cache, int16_t &a_cache3, int16_t &a_attn) noexcept {
        const bool augmenting_deep = deep_ && hybrid_;
        d_mgu = deep_ ? deep_->predict_bit(bit_idx, hi)
                      : (hybrid_ ? hybrid_->combined_predict_bit()
                                 : (mgu_ ? mgu_->predict_bit(bit_idx, hi) : 0));
        d_delta = delta_ ? delta_->predict_bit(bit_idx) : 0;
#if PIPR_CACHE2_MODE
        if (!delta_ && hybrid_ && !augmenting_deep) d_delta = hybrid_->dense_predict_bit();
        else if (!delta_ && deep_) d_delta = deep_->cache2_predict_bit(bit_idx);
        else if (!delta_ && mgu_) d_delta = mgu_->cache2_predict_bit(bit_idx);
#endif
        d_cache = deep_ ? deep_->cache_predict_bit(bit_idx)
                        : (hybrid_ ? hybrid_->sparse_predict_bit()
                                   : (mgu_ ? mgu_->cache_predict_bit(bit_idx) : 0));
        d_cache3 = deep_ ? deep_->cache3_predict_bit(bit_idx) : (mgu_ ? mgu_->cache3_predict_bit(bit_idx) : 0);
        d_attn = deep_ ? deep_->attn_predict_bit(bit_idx) : (mgu_ ? mgu_->attn_predict_bit(bit_idx) : 0);
        if (augmenting_deep) {
            a_cache2 = hybrid_->dense_predict_bit();
            a_cache = hybrid_->sparse_predict_bit();
        } else {
            a_cache2 = aux_mgu_ ? aux_mgu_->cache2_predict_bit(bit_idx) : 0;
            a_cache = aux_mgu_ ? aux_mgu_->cache_predict_bit(bit_idx) : 0;
        }
        a_mgu = augmenting_deep ? hybrid_->combined_predict_bit()
                                : (aux_mgu_ ? aux_mgu_->predict_bit(bit_idx, hi) : 0);
        a_cache3 = aux_mgu_ ? aux_mgu_->cache3_predict_bit(bit_idx) : 0;
        a_attn = aux_mgu_ ? aux_mgu_->attn_predict_bit(bit_idx) : 0;
    }

    inline void update_bit(int bit) noexcept {
        if (deep_) deep_->update_bit(bit);
        if (hybrid_) hybrid_->update_bit(bit);
        if (aux_mgu_) aux_mgu_->update_bit(bit);
        if (mgu_) mgu_->update_bit(bit);
        if (delta_) delta_->update_bit(bit);
    }

    inline void end_byte(uint8_t actual) noexcept {
        if (deep_) deep_->end_byte(actual);
        if (hybrid_) hybrid_->end_byte(actual);
        if (aux_mgu_) aux_mgu_->end_byte(actual);
        if (mgu_) mgu_->end_byte(actual);
        if (delta_) delta_->end_byte(actual);
    }

    inline NeuralLaneStats mgu_stats() const noexcept {
        if (deep_) return deep_->stats();
        return mgu_ ? mgu_->stats() : NeuralLaneStats{};
    }
    inline NeuralLaneStats delta_stats() const noexcept { return delta_ ? delta_->stats() : NeuralLaneStats{}; }

private:
    inline bool use_hybrid_max() const noexcept {
        return cfg_.use_deep() && cfg_.hidden >= 128;
    }

    NeuralLaneConfig cfg_;
    std::unique_ptr<OnlineByteMgu> mgu_;
    std::unique_ptr<OnlineByteMgu> aux_mgu_;
    std::unique_ptr<OnlineByteDeep> deep_;
    std::unique_ptr<neural_hybridv2::HxByteExpert> hybrid_;
    std::unique_ptr<OnlineDeltaFastWeights> delta_;
};

#endif // PIPR_NEURAL_HPP
