// Self-contained causal 2D raster residual codec used by METHOD_RASTER2D.
// No image-format or filename knowledge is used: geometry is detected from
// lag correlation and every model is trained only on already-coded pixels.
#pragma once

#ifndef PIPR_R2D_USE_BIAS
#define PIPR_R2D_USE_BIAS 0
#endif
#ifndef PIPR_R2D_PHASECTX
#define PIPR_R2D_PHASECTX 0
#endif
#ifndef PIPR_R2D_IBITS
#define PIPR_R2D_IBITS 4
#endif
#ifndef PIPR_R2D_ENERGY2
#define PIPR_R2D_ENERGY2 0
#endif
#ifndef PIPR_R2D_HORIZON
#define PIPR_R2D_HORIZON 1024
#endif
#ifndef PIPR_R2D_MANTBITS
#define PIPR_R2D_MANTBITS 3
#endif
#ifndef PIPR_R2D_MANTTREE
#define PIPR_R2D_MANTTREE 0
#endif
#ifndef PIPR_R2D_SIGN_IB
#define PIPR_R2D_SIGN_IB 1
#endif
#ifndef PIPR_R2D_ERRFEAT
#define PIPR_R2D_ERRFEAT 0
#endif
#ifndef PIPR_R2D_ERRN_INIT1000
#define PIPR_R2D_ERRN_INIT1000 0
#endif
#ifndef PIPR_R2D_ERRNN_INIT1000
#define PIPR_R2D_ERRNN_INIT1000 0
#endif
#ifndef PIPR_R2D_INTERCEPT
#define PIPR_R2D_INTERCEPT 0
#endif
#ifndef PIPR_R2D_BIAS_SHIFT
#define PIPR_R2D_BIAS_SHIFT 0
#endif
#ifndef PIPR_R2D_BIAS_GAIN
#define PIPR_R2D_BIAS_GAIN 100
#endif
#ifndef PIPR_R2D_BIAS_IB
#define PIPR_R2D_BIAS_IB 0
#endif
#ifndef PIPR_R2D_COLBIAS_SHIFT
#define PIPR_R2D_COLBIAS_SHIFT 0
#endif
#ifndef PIPR_R2D_COLBIAS_GAIN
#define PIPR_R2D_COLBIAS_GAIN 100
#endif
#ifndef PIPR_R2D_NLMS_MU1000
#define PIPR_R2D_NLMS_MU1000 20
#endif
#ifndef PIPR_R2D_NLMS_EPS
#define PIPR_R2D_NLMS_EPS 1024
#endif
#ifndef PIPR_R2D_NLMS_UPDATEK
#define PIPR_R2D_NLMS_UPDATEK 1
#endif
#ifndef PIPR_R2D_CLAMP_NB
#define PIPR_R2D_CLAMP_NB 4
#endif
#ifndef PIPR_R2D_EDGEPRED
#define PIPR_R2D_EDGEPRED 0
#endif
#ifndef PIPR_R2D_EDGE_ACT_MIN
#define PIPR_R2D_EDGE_ACT_MIN 3
#endif
#ifndef PIPR_R2D_EDGE_BLEND1000
#define PIPR_R2D_EDGE_BLEND1000 500
#endif
#ifndef PIPR_R2D_RESN_FEED1000
#define PIPR_R2D_RESN_FEED1000 0
#endif
#ifndef PIPR_R2D_RESNN_FEED1000
#define PIPR_R2D_RESNN_FEED1000 0
#endif
#ifndef PIPR_R2D_RESW_FEED1000
#define PIPR_R2D_RESW_FEED1000 0
#endif
#ifndef PIPR_R2D_PRED_OFFSET1000
#define PIPR_R2D_PRED_OFFSET1000 0
#endif
#ifndef PIPR_R2D_TEST_MAXVAL
#define PIPR_R2D_TEST_MAXVAL 0
#endif
#ifndef PIPR_R2D_JXLPRED
#define PIPR_R2D_JXLPRED 1
#endif
#ifndef PIPR_R2D_JXL_BLEND1000
#define PIPR_R2D_JXL_BLEND1000 350
#endif
#ifndef PIPR_R2D_JXL_MODE
#define PIPR_R2D_JXL_MODE 1
#endif
#ifndef PIPR_R2D_JXL_ADAPT
#define PIPR_R2D_JXL_ADAPT 0
#endif
#ifndef PIPR_R2D_JXL_ADAPT_SHIFT
#define PIPR_R2D_JXL_ADAPT_SHIFT 5
#endif
#ifndef PIPR_R2D_JXL_ADAPT_POWER
#define PIPR_R2D_JXL_ADAPT_POWER 1
#endif
#ifndef PIPR_R2D_BACKOFF
#define PIPR_R2D_BACKOFF 1
#endif
#ifndef PIPR_R2D_BACKOFF_THRESH
#define PIPR_R2D_BACKOFF_THRESH 32
#endif
#ifndef PIPR_R2D_RLS
#define PIPR_R2D_RLS 0
#endif
#ifndef PIPR_R2D_RLS_N
#define PIPR_R2D_RLS_N 10
#endif
#ifndef PIPR_R2D_RLS_CTX
#define PIPR_R2D_RLS_CTX 0
#endif
#ifndef PIPR_R2D_RLS_UPDATEK
#define PIPR_R2D_RLS_UPDATEK 2
#endif
#ifndef PIPR_R2D_RLS_LAMBDA10000
#define PIPR_R2D_RLS_LAMBDA10000 9990
#endif
#ifndef PIPR_R2D_RLS_P0
#define PIPR_R2D_RLS_P0 32.0
#endif
#ifndef PIPR_R2D_RLS_NOISE
#define PIPR_R2D_RLS_NOISE 256.0
#endif
#ifndef PIPR_R2D_RLS_CLIP
#define PIPR_R2D_RLS_CLIP 0
#endif
#ifndef PIPR_R2D_RC_FILTER
#define PIPR_R2D_RC_FILTER 1
#endif
#ifndef PIPR_R2D_FILTER_IBITS
#define PIPR_R2D_FILTER_IBITS 0
#endif
#ifndef PIPR_R2D_QUAD
#define PIPR_R2D_QUAD 0
#endif
#ifndef PIPR_R2D_RC_IBITS
#define PIPR_R2D_RC_IBITS 5
#endif
#ifndef PIPR_R2D_RC_ACTCTX
#define PIPR_R2D_RC_ACTCTX 0
#endif
#ifndef PIPR_R2D_RC_MU1000
#define PIPR_R2D_RC_MU1000 10
#endif
#ifndef PIPR_R2D_RC_EPS
#define PIPR_R2D_RC_EPS 1024
#endif
#ifndef PIPR_R2D_RC_CLAMP
#define PIPR_R2D_RC_CLAMP 2.0
#endif
#ifndef PIPR_R2D_RC_RLS
#define PIPR_R2D_RC_RLS 0
#endif
#ifndef PIPR_R2D_RC_RLS_P0
#define PIPR_R2D_RC_RLS_P0 4.0
#endif
#ifndef PIPR_R2D_RC_RLS_LAMBDA100000
#define PIPR_R2D_RC_RLS_LAMBDA100000 100000
#endif
#ifndef PIPR_R2D_RC_RLS_NOISE
#define PIPR_R2D_RC_RLS_NOISE 1.0
#endif
#ifndef PIPR_R2D_RC_RLS_UPDATEK
#define PIPR_R2D_RC_RLS_UPDATEK 1
#endif
#ifndef PIPR_R2D_RC_UCLIP
#define PIPR_R2D_RC_UCLIP 64
#endif
#ifndef PIPR_R2D_RC_UPDATEK
#define PIPR_R2D_RC_UPDATEK 1
#endif
#ifndef PIPR_R2D_SCAN_MAXVAL
#define PIPR_R2D_SCAN_MAXVAL 1
#endif
#ifndef PIPR_R2D_TEST_MINVAL
#define PIPR_R2D_TEST_MINVAL 0
#endif
#ifndef PIPR_R2D_POSTCOL
#define PIPR_R2D_POSTCOL 1
#endif
#ifndef PIPR_R2D_BACKOFF_ALPHA
#define PIPR_R2D_BACKOFF_ALPHA 32
#endif
#ifndef PIPR_R2D_POSTCOL_SHIFT
#define PIPR_R2D_POSTCOL_SHIFT 4
#endif
#ifndef PIPR_R2D_POSTCOL_GAIN1000
#define PIPR_R2D_POSTCOL_GAIN1000 1000
#endif
#ifndef PIPR_R2D_POSTCOL_IBITS
#define PIPR_R2D_POSTCOL_IBITS 0
#endif
#ifndef PIPR_R2D_POSTCOL_ADAPT
#define PIPR_R2D_POSTCOL_ADAPT 1
#endif
#ifndef PIPR_R2D_POSTCOL_ADAPT_MU1000
#define PIPR_R2D_POSTCOL_ADAPT_MU1000 50
#endif
#ifndef PIPR_R2D_POSTCOL_ADAPT_EPS
#define PIPR_R2D_POSTCOL_ADAPT_EPS 256
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PIPR_R2D_HAVE_NEON 1
#else
#define PIPR_R2D_HAVE_NEON 0
#endif

namespace pipr_raster2d {

struct Detection {
    bool valid = false;
    uint8_t bpp = 0;        // bytes per channel sample: 1 or 2
    bool big_endian = false;
    uint8_t byte_phase = 0; // byte alignment of the detector sample lattice
    uint8_t channels = 1;   // interleaved channels per pixel (1, 3 or 4)
    uint8_t channel_phase = 0;
    uint32_t base = 0;      // byte offset of the first row-aligned pixel
    uint32_t width = 0;     // pixels per row
    double score = 1.0;
};

namespace detail {

static inline void write_uleb(std::vector<uint8_t> &out, uint32_t v) {
    while (v >= 128) {
        out.push_back((uint8_t)((v & 127u) | 128u));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

static inline bool read_uleb(const uint8_t *in, size_t len, size_t &pos, uint32_t &v) {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 5; ++i) {
        if (pos >= len) return false;
        uint8_t b = in[pos++];
        if (i == 4 && b > 15) return false;
        v |= (uint32_t)(b & 127u) << shift;
        if ((b & 128u) == 0) return true;
        shift += 7;
    }
    return false;
}

static inline uint32_t uleb_size(uint32_t v) {
    uint32_t n = 1;
    while (v >= 128) { v >>= 7; ++n; }
    return n;
}

class RangeEncoder {
public:
    explicit RangeEncoder(std::vector<uint8_t> &out) : out_(out) {}
    inline void encode(int bit, uint16_t p16) {
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        if (bit) x2_ = xmid;
        else x1_ = xmid + 1;
        while (((x1_ ^ x2_) & 0xff000000u) == 0) {
            out_.push_back((uint8_t)(x2_ >> 24));
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xffu;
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
    uint32_t x2_ = 0xffffffffu;
};

class RangeDecoder {
public:
    RangeDecoder(const uint8_t *data, size_t len) : data_(data), len_(len) {
        for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | read_byte();
    }
    inline int decode(uint16_t p16) {
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        int bit = (x_ <= xmid) ? 1 : 0;
        if (bit) x2_ = xmid;
        else x1_ = xmid + 1;
        while (((x1_ ^ x2_) & 0xff000000u) == 0) {
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xffu;
            x_ = (x_ << 8) | read_byte();
        }
        return bit;
    }
    inline bool failed() const noexcept { return failed_; }
    inline size_t bytes_read() const noexcept { return pos_; }
private:
    inline uint8_t read_byte() {
        if (pos_ < len_) return data_[pos_++];
        failed_ = true;
        return 0;
    }
    const uint8_t *data_;
    size_t len_;
    size_t pos_ = 0;
    uint32_t x1_ = 0;
    uint32_t x2_ = 0xffffffffu;
    uint32_t x_ = 0;
    bool failed_ = false;
};

struct BinModel {
    uint16_t n0 = 0;
    uint16_t n1 = 0;
    BinModel(uint16_t horizon = 512) : horizon_(horizon) {}
    inline uint16_t p16() const {
        uint32_t den = (uint32_t)n0 + n1 + 2;
        uint32_t p = (uint32_t)(((uint64_t)(n1 + 1) << 16) / den);
        return (uint16_t)std::clamp(p, 1u, 65535u);
    }
    inline void update(int bit) {
        if (bit) ++n1; else ++n0;
        if ((uint32_t)n0 + n1 >= horizon_) {
            n0 = (uint16_t)((n0 + 1) >> 1);
            n1 = (uint16_t)((n1 + 1) >> 1);
        }
    }
    inline uint32_t count() const { return (uint32_t)n0 + n1; }
    uint16_t horizon_;
};

struct ByteTreeCoder {
    std::array<BinModel, 256> nodes{};
    ByteTreeCoder() {
        for (auto &m : nodes) m = BinModel(384);
    }
    inline void encode(RangeEncoder &enc, uint8_t b) {
        int ctx = 1;
        for (int k = 7; k >= 0; --k) {
            int bit = (b >> k) & 1;
            BinModel &m = nodes[(size_t)ctx];
            enc.encode(bit, m.p16());
            m.update(bit);
            ctx = (ctx << 1) | bit;
        }
    }
    inline uint8_t decode(RangeDecoder &dec) {
        int ctx = 1;
        uint8_t b = 0;
        for (int k = 7; k >= 0; --k) {
            BinModel &m = nodes[(size_t)ctx];
            int bit = dec.decode(m.p16());
            m.update(bit);
            ctx = (ctx << 1) | bit;
            b = (uint8_t)((b << 1) | bit);
        }
        return b;
    }
};

static inline int median3(int a, int b, int c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

static inline int cat_of(int mag) {
    int c = 0;
    while ((2 << c) <= mag) ++c;
    return c;
}

static inline int qcat4(int mag) {
    return mag ? std::min(cat_of(mag), 3) : 0;
}

static inline int energy_bin32(int v) {
#if PIPR_R2D_ENERGY2
    double x = std::log2((double)std::max(v, 0) + 1.0) * 2.0;
    return std::min((int)x, 31);
#else
    int q = 0;
    uint32_t x = (uint32_t)std::max(v, 0) + 1;
    while (x) { x >>= 1; ++q; }
    return std::min(q * 2, 31);
#endif
}

struct CalicBias {
    int32_t b = 0;
    int32_t n = 1;
    int16_t c = 0;
    inline void update(int err) {
        b += err;
        if (b <= -n) {
            b += n;
            if (c > -8) --c;
        } else if (b > 0) {
            b -= n;
            if (c < 8) ++c;
        }
        ++n;
        if (n >= 96) {
            b >>= 1;
            n >>= 1;
            if (!n) n = 1;
        }
    }
};

static inline int quant_gradient(int v) {
    int a = std::abs(v);
    int q = a < 3 ? 0 : a < 7 ? 1 : a < 15 ? 2 : a < 32 ? 3 : a < 64 ? 4 : a < 128 ? 5 : 6;
    return v < 0 ? -q : q;
}

constexpr int kBaseFeatures = 20;
constexpr int kErrFeatures = PIPR_R2D_ERRFEAT ? 5 : 0;
constexpr int kQuadFeatures = PIPR_R2D_QUAD ? 8 : 0;
constexpr int kInterceptFeatures = PIPR_R2D_INTERCEPT ? 1 : 0;
constexpr int kNumFeatures = kBaseFeatures + kErrFeatures + kQuadFeatures + kInterceptFeatures;

class RasterModel {
public:
    RasterModel(uint32_t width, uint32_t pixels, uint32_t maxval)
        : width_(width), count_(pixels), rows_(width ? (pixels / width + (pixels % width != 0)) : 0), maxval_(maxval),
          pix_(pixels, 0), err_(pixels, 0), colbias_(width, 0.0), colpost_((size_t)width << PIPR_R2D_POSTCOL_IBITS, 0.0) {
#if PIPR_R2D_JXLPRED
        size_t rowbuf = (size_t)width + 2;
        jxl_error_.assign(rowbuf * 2, 0);
        for (auto &v : jxl_pred_errors_) v.assign(rowbuf * 2, 0);
        for (auto &pair : blend_err_) { pair[0] = 8.0; pair[1] = 8.0; }
#endif
        for (auto &f : filters_) {
            f.w[0] = 1.0;
#if PIPR_R2D_ERRFEAT
            f.w[21] = (double)PIPR_R2D_ERRN_INIT1000 / 1000.0;
            f.w[24] = (double)PIPR_R2D_ERRNN_INIT1000 / 1000.0;
#endif
        }
        for (auto &rc : rc_filters_) {
            for (int i = 0; i < 10; ++i) rc.p[(size_t)i * 10 + (size_t)i] = PIPR_R2D_RC_RLS_P0;
        }
#if PIPR_R2D_RLS
        for (auto &st : rls_) {
            st.w.fill(0.0);
            st.w[0] = 1.0;
            for (auto &row : st.p) row.fill(0.0);
            for (int i = 0; i < PIPR_R2D_RLS_N; ++i) st.p[(size_t)i][(size_t)i] = PIPR_R2D_RLS_P0;
        }
#endif
    }

    inline uint32_t width() const { return width_; }

    void reset_position() {
        pos_ = 0;
    }

    inline int pixel_at_index(int64_t idx, int cur) const {
        if (idx < 0 || idx >= (int64_t)count_ || idx >= cur) return cur > 0 ? pix_[(size_t)cur - 1] : 0;
        return pix_[(size_t)idx];
    }

    inline int neighbor(int x, int y, int dx, int dy, int cur) const {
        int nx = x + dx;
        int ny = y + dy;
        if (nx < 0) nx = 0;
        if (nx >= (int)width_) nx = (int)width_ - 1;
        if (ny < 0) ny = 0;
        if (ny >= (int)rows_) ny = (int)rows_ - 1;
        int64_t idx = (int64_t)ny * width_ + nx;
        return pixel_at_index(idx, cur);
    }

    struct Prep {
        int x = 0;
        int y = 0;
        int W = 0;
        int N = 0;
        int NW = 0;
        int NE = 0;
        int WW = 0;
        int NN = 0;
        int actq = 0;
        int ori = 0;
        int med_pred = 0;
        int gap_pred = 0;
        int calic_pred = 0;
        int plane_pred = 0;
        int context = 0;
        int bias_context = 0;
        bool bias_flip = false;
        int prediction = 0;
        int base_prediction = 0;
        int bias = 0;
        int adaptive_bias_index = 0;
        int rc_context = 0;
        int intensity_bin = 0;
        int intensity_value = 0;
        int filter_index = 0;
        double raw_prediction = 0.0;
        double corrected_prediction = 0.0;
        double nlms_prediction = 0.0;
        double jxl_prediction_value = 0.0;
        double jxl_alpha = 0.0;
        double rc_correction = 0.0;
        double postcol_correction = 0.0;
        double postcol_base = 0.0;
        double postcol_gain = 1.0;
        double postcol_feature = 0.0;
        std::array<int, kNumFeatures> f{};
        std::array<int, 10> rcf{};
        std::array<double, PIPR_R2D_RLS ? PIPR_R2D_RLS_N : 1> rf{};
    };

    inline Prep prepare(uint32_t pos) {
        return prepare_xy(pos, (int)(pos % width_), (int)(pos / width_));
    }

    inline Prep prepare_xy(uint32_t pos, int x, int y) {
        Prep p;
        pos_ = pos;
        int cur = (int)pos;
        p.x = x;
        p.y = y;
        int W, N, NW, NE, WW, NN, NWW, NNE, NNW, NNE2, NNN, WWW, NW2;
        int f4w, f4n, f3ne, f3nw;
        int errw, errn, errnw, errne, errnn, errnnn, errn4, errww, errnne;
        const bool interior = x >= 4 && x + 3 < (int)width_ && y >= 4;
        if (interior) {
            const int64_t base = (int64_t)pos;
            const int64_t row = (int64_t)width_;
            auto px = [&](int dx, int dy) -> int {
                return pix_[(size_t)(base + (int64_t)dy * row + dx)];
            };
            W = px(-1, 0); N = px(0, -1); NW = px(-1, -1); NE = px(1, -1);
            WW = px(-2, 0); NN = px(0, -2); NWW = px(-2, -1); NNE = px(2, -1);
            NNW = px(-1, -2); NNE2 = px(1, -2); NNN = px(0, -3); WWW = px(-3, 0);
            NW2 = px(-2, -2);
            f4w = px(-4, 0); f4n = px(0, -4); f3ne = px(3, -1); f3nw = px(-3, -1);
            errw = err_[(size_t)(base - 1)];
            errn = err_[(size_t)(base - row)];
            errnw = err_[(size_t)(base - row - 1)];
            errne = err_[(size_t)(base - row + 1)];
            errnn = err_[(size_t)(base - 2 * row)];
            errnnn = err_[(size_t)(base - 3 * row)];
            errn4 = err_[(size_t)(base - 4 * row)];
            errww = err_[(size_t)(base - 2)];
            errnne = err_[(size_t)(base - row + 2)];
        } else {
            auto nb = [&](int dx, int dy) { return neighbor(x, y, dx, dy, cur); };
            W = nb(-1, 0); N = nb(0, -1); NW = nb(-1, -1); NE = nb(1, -1);
            WW = nb(-2, 0); NN = nb(0, -2); NWW = nb(-2, -1); NNE = nb(2, -1);
            NNW = nb(-1, -2); NNE2 = nb(1, -2); NNN = nb(0, -3); WWW = nb(-3, 0);
            NW2 = nb(-2, -2);
            f4w = nb(-4, 0); f4n = nb(0, -4); f3ne = nb(3, -1); f3nw = nb(-3, -1);
            errw = error_at(x - 1, y, (uint32_t)cur);
            errn = error_at(x, y - 1, (uint32_t)cur);
            errnw = error_at(x - 1, y - 1, (uint32_t)cur);
            errne = error_at(x + 1, y - 1, (uint32_t)cur);
            errnn = error_at(x, y - 2, (uint32_t)cur);
            errnnn = error_at(x, y - 3, (uint32_t)cur);
            errn4 = error_at(x, y - 4, (uint32_t)cur);
            errww = error_at(x - 2, y, (uint32_t)cur);
            errnne = error_at(x + 2, y - 1, (uint32_t)cur);
        }
        p.W = W;
        p.N = N;
        p.NW = NW;
        p.NE = NE;
        p.WW = WW;
        p.NN = NN;
        int med = median3(W, N, NW);
        int gap = W + N - NW;
        int calic = ((W + N) / 2) + ((NE - NW) / 4);
        int plane = (2 * W + 2 * N - WW - NN) / 2;
        p.med_pred = med;
        p.gap_pred = gap;
        p.calic_pred = calic;
        p.plane_pred = plane;
        p.f.fill(0);
        p.f[0] = N - W;
        p.f[1] = NW - W;
        p.f[2] = NE - W;
        p.f[3] = WW - W;
        p.f[4] = NN - W;
        p.f[5] = NWW - W;
        p.f[6] = NNE - W;
        p.f[7] = NNW - W;
        p.f[8] = NNE2 - W;
        p.f[9] = NNN - W;
        p.f[10] = WWW - W;
        p.f[11] = NW2 - W;
        p.f[12] = med - W;
        p.f[13] = gap - W;
        p.f[14] = calic - W;
        p.f[15] = plane - W;
        p.f[16] = f4w - W;
        p.f[17] = f4n - W;
        p.f[18] = f3ne - W;
        p.f[19] = f3nw - W;
#if PIPR_R2D_ERRFEAT
        p.f[20] = errw;
        p.f[21] = errn;
        p.f[22] = errnw;
        p.f[23] = errne;
        p.f[24] = errnn;
#endif
#if PIPR_R2D_QUAD
        {
            const int mean2 = (W + N + 1) >> 1;
            const int qn = (int)(((int64_t)mean2 * 64) / (int64_t)(maxval_ + 1)) - 32;
            constexpr int qi = kBaseFeatures + kErrFeatures;
            p.f[qi + 0] = (qn * (N - W)) >> 5;
            p.f[qi + 1] = (qn * (NW - W)) >> 5;
            p.f[qi + 2] = (qn * (NE - W)) >> 5;
            p.f[qi + 3] = (qn * (NN - W)) >> 5;
            p.f[qi + 4] = (qn * (med - W)) >> 5;
            p.f[qi + 5] = (qn * (gap - W)) >> 5;
            p.f[qi + 6] = qn * 2;
            p.f[qi + 7] = (qn * qn) >> 2;
        }
#endif
#if PIPR_R2D_INTERCEPT
        p.f[kBaseFeatures + kErrFeatures + kQuadFeatures] = 64;
#endif

        int NNEAR = NNE;
        int dh = std::abs(W - WW) + std::abs(N - NW) + std::abs(N - NE);
        int dv = std::abs(W - NW) + std::abs(N - NN) + std::abs(NE - NNEAR);
        int d = dv - dh;
        int act = dh + dv;
        int actq = act < 24 ? 0 : act < 64 ? 1 : act < 160 ? 2 : 3;
        int ori;
        if (d > 80) ori = 0;
        else if (d > 8) ori = 1;
        else if (d < -80) ori = 2;
        else if (d < -8) ori = 3;
        else ori = 4;
        p.actq = actq;
        p.ori = ori;
        p.context = ori * 4 + actq;
#if PIPR_R2D_PHASECTX
        p.context += 20 * (y & 3);
#endif

        int q1 = quant_gradient(NE - N);
        int q2 = quant_gradient(N - NW);
        int q3 = quant_gradient(NW - W);
        bool flip = (q1 < 0) || (q1 == 0 && q2 < 0) || (q1 == 0 && q2 == 0 && q3 < 0);
        if (flip) { q1 = -q1; q2 = -q2; q3 = -q3; }
        p.bias_flip = flip;
        p.bias_context = ((q1 * 7 + q2) * 7 + q3);
        if (p.bias_context < 0) p.bias_context = 0;
        if (p.bias_context >= (int)bias_.size()) p.bias_context = 0;
#if PIPR_R2D_RC_FILTER
        {
            const int intensity = (W + N + NE + NN + WW + 2) / 5;
            p.intensity_value = intensity;
            constexpr int ibins = 1 << PIPR_R2D_RC_IBITS;
            const uint32_t scale = maxval_ + 1;
            int ib = (int)std::min<uint64_t>((uint64_t)ibins - 1,
                ((uint64_t)(uint32_t)std::max(intensity, 0) * (uint64_t)ibins) / scale);
#if PIPR_R2D_RC_ACTCTX
            p.intensity_bin = ib;
            p.rc_context = ib * 4 + actq;
#else
            p.intensity_bin = ib;
            p.rc_context = ib;
#endif
            p.rcf = {errw, errn, errnw, errne, errnn, errnnn, errn4, errww, errnne, 16};
        }
#endif
#if PIPR_R2D_RLS
        p.rf.fill(0.0);
        constexpr double rs = 1.0 / 64.0;
        if constexpr (PIPR_R2D_RLS_N > 0) p.rf[0] = (N - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 1) p.rf[1] = (NW - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 2) p.rf[2] = (NE - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 3) p.rf[3] = (WW - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 4) p.rf[4] = (NN - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 5) p.rf[5] = (NWW - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 6) p.rf[6] = (NNE - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 7) p.rf[7] = (NNW - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 8) p.rf[8] = (med - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 9) p.rf[9] = (gap - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 10) p.rf[10] = (calic - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 11) p.rf[11] = (plane - W) * rs;
        if constexpr (PIPR_R2D_RLS_N > 12) p.rf[12] = error_at(x, y - 1, (uint32_t)cur) * rs;
        if constexpr (PIPR_R2D_RLS_N > 13) p.rf[13] = error_at(x - 1, y, (uint32_t)cur) * rs;
        if constexpr (PIPR_R2D_RLS_N > 14) p.rf[14] = error_at(x, y - 2, (uint32_t)cur) * rs;
        if constexpr (PIPR_R2D_RLS_N > 15) p.rf[15] = 0.25;
#endif
        return p;
    }

    inline int predict(Prep &p) {
#if PIPR_R2D_FILTER_IBITS
        {
            constexpr int fibins = 1 << PIPR_R2D_FILTER_IBITS;
            const uint32_t scale = maxval_ + 1;
            const int fib = (int)std::min<uint64_t>((uint64_t)fibins - 1,
                ((uint64_t)(uint32_t)std::max(p.intensity_value, 0) * (uint64_t)fibins) / scale);
            p.filter_index = p.context * fibins + fib;
        }
#else
        p.filter_index = p.context;
#endif
        Filter &f = filters_[(size_t)p.filter_index];
        double v = (double)p.W;
#if PIPR_R2D_RLS
        RlsState &rst = rls_[(size_t)(PIPR_R2D_RLS_CTX ? p.context : 0)];
        for (int i = 0; i < PIPR_R2D_RLS_N; ++i) v += rst.w[(size_t)i] * p.rf[(size_t)i];
#else
        for (size_t i = 0; i < p.f.size(); ++i) v += f.w[i] * p.f[i];
#endif
        p.raw_prediction = v;
        double corrected = v;
#if PIPR_R2D_BIAS_SHIFT
        int ib0 = 0;
#if PIPR_R2D_BIAS_IB
        {
            long long iv = std::clamp<long long>((long long)std::lrint(v), 0, (long long)maxval_);
            uint32_t scale = max_seen_ + 1;
            ib0 = (int)std::min<uint32_t>((1u << PIPR_R2D_IBITS) - 1, ((uint32_t)iv << PIPR_R2D_IBITS) / scale);
        }
#endif
        int bc = p.context * (PIPR_R2D_BIAS_IB ? (1 << PIPR_R2D_IBITS) : 1) + ib0;
        p.adaptive_bias_index = bc;
        corrected += bias_ema_[(size_t)bc] * ((double)PIPR_R2D_BIAS_GAIN / 100.0);
#endif
#if PIPR_R2D_COLBIAS_SHIFT
        corrected += colbias_[(size_t)p.x] * ((double)PIPR_R2D_COLBIAS_GAIN / 100.0);
#endif
#if PIPR_R2D_PRED_OFFSET1000
        corrected += (double)PIPR_R2D_PRED_OFFSET1000 / 1000.0;
#endif
#if PIPR_R2D_RESN_FEED1000 || PIPR_R2D_RESNN_FEED1000 || PIPR_R2D_RESW_FEED1000
        corrected += ((double)PIPR_R2D_RESN_FEED1000 / 1000.0) * error_at(p.x, p.y - 1, pos_);
        corrected += ((double)PIPR_R2D_RESNN_FEED1000 / 1000.0) * error_at(p.x, p.y - 2, pos_);
        corrected += ((double)PIPR_R2D_RESW_FEED1000 / 1000.0) * error_at(p.x - 1, p.y, pos_);
#endif
#if PIPR_R2D_EDGEPRED
        if (p.actq >= PIPR_R2D_EDGE_ACT_MIN) {
            double ep = corrected;
#if PIPR_R2D_EDGEPRED == 1
            ep = p.med_pred;
#elif PIPR_R2D_EDGEPRED == 2
            ep = p.gap_pred;
#elif PIPR_R2D_EDGEPRED == 3
            ep = p.calic_pred;
#elif PIPR_R2D_EDGEPRED == 4
            ep = p.plane_pred;
#elif PIPR_R2D_EDGEPRED == 5
            ep = 0.5 * p.med_pred + 0.5 * p.gap_pred;
#elif PIPR_R2D_EDGEPRED == 6
            ep = ((double)p.med_pred + p.gap_pred + p.calic_pred) / 3.0;
#endif
            double alpha = (double)PIPR_R2D_EDGE_BLEND1000 / 1000.0;
            corrected = alpha * ep + (1.0 - alpha) * corrected;
        }
#endif
        p.corrected_prediction = corrected;
#if PIPR_R2D_CLAMP_NB
        int nlo = std::min({p.W, p.N, p.NW, p.NE, p.WW, p.NN});
        int nhi = std::max({p.W, p.N, p.NW, p.NE, p.WW, p.NN});
        corrected = std::clamp(corrected, (double)nlo - PIPR_R2D_CLAMP_NB, (double)nhi + PIPR_R2D_CLAMP_NB);
#endif
#if PIPR_R2D_JXLPRED
        {
            int jp = jxl_predict(p.x, p.y);
            double alpha = (double)PIPR_R2D_JXL_BLEND1000 / 1000.0;
#if PIPR_R2D_JXL_ADAPT
            double &ea = blend_err_[(size_t)p.context][0];
            double &eb = blend_err_[(size_t)p.context][1];
            double aa = std::max(ea, 1.0);
            double bb = std::max(eb, 1.0);
#if PIPR_R2D_JXL_ADAPT_POWER == 2
            aa *= aa;
            bb *= bb;
#endif
            alpha = aa / (aa + bb);
            alpha = std::clamp(alpha, 0.0, 1.0);
#endif
            p.jxl_alpha = alpha;
            p.nlms_prediction = corrected;
            p.jxl_prediction_value = jp;
            corrected = alpha * jp + (1.0 - alpha) * corrected;
        }
#endif
#if PIPR_R2D_RC_FILTER
        {
            const RcFilter &rc = rc_filters_[(size_t)p.rc_context];
            double delta = 0.0;
#if PIPR_R2D_RC_RLS
            constexpr double rc_scale = 1.0 / 64.0;
#else
            constexpr double rc_scale = 1.0;
#endif
            for (size_t i = 0; i < p.rcf.size(); ++i) delta += rc.w[i] * ((double)p.rcf[i] * rc_scale);
            p.rc_correction = delta;
            corrected += delta;
        }
#endif
#if PIPR_R2D_POSTCOL
#if PIPR_R2D_POSTCOL_IBITS
        const size_t pci = ((size_t)p.x << PIPR_R2D_POSTCOL_IBITS) + (size_t)std::min(p.intensity_bin, (1 << PIPR_R2D_POSTCOL_IBITS) - 1);
#else
        const size_t pci = (size_t)p.x;
#endif
        p.postcol_base = corrected;
#if PIPR_R2D_POSTCOL_ADAPT
        p.postcol_gain = colpost_gain_[(size_t)std::min(p.intensity_bin, (int)colpost_gain_.size() - 1)];
#else
        p.postcol_gain = (double)PIPR_R2D_POSTCOL_GAIN1000 / 1000.0;
#endif
        p.postcol_feature = colpost_[pci];
        p.postcol_correction = p.postcol_feature * p.postcol_gain;
        corrected += p.postcol_correction;
#endif
        int base = (int)std::lrint(corrected);
        p.base_prediction = base;
#if PIPR_R2D_USE_BIAS
        int bias = bias_[(size_t)p.bias_context].c;
        if (p.bias_flip) bias = -bias;
#else
        int bias = 0;
#endif
        p.bias = bias;
        long long clipped = (long long)base + bias;
        p.prediction = (int)std::clamp<long long>(clipped, (long long)PIPR_R2D_TEST_MINVAL, maxval_);
        return p.prediction;
    }

    inline void update(const Prep &p, int actual, int err) {
#if PIPR_R2D_POSTCOL
        {
            double target = (double)err + p.postcol_correction;
#if PIPR_R2D_POSTCOL_IBITS
            const size_t pci = ((size_t)p.x << PIPR_R2D_POSTCOL_IBITS) + (size_t)std::min(p.intensity_bin, (1 << PIPR_R2D_POSTCOL_IBITS) - 1);
#else
            const size_t pci = (size_t)p.x;
#endif
            double &b = colpost_[pci];
            b += (target - b) / (double)(1 << PIPR_R2D_POSTCOL_SHIFT);
            b = std::clamp(b, -256.0, 256.0);
#if PIPR_R2D_POSTCOL_ADAPT
            double &g = colpost_gain_[(size_t)std::min(p.intensity_bin, (int)colpost_gain_.size() - 1)];
            const double f = p.postcol_feature;
            const double den = (double)PIPR_R2D_POSTCOL_ADAPT_EPS + f * f;
            g += ((double)PIPR_R2D_POSTCOL_ADAPT_MU1000 / 1000.0) * (double)err * f / den;
            g = std::clamp(g, -2.0, 2.0);
#endif
        }
#endif
#if PIPR_R2D_BIAS_SHIFT
        {
            double target = (double)actual - p.raw_prediction;
            double &b = bias_ema_[(size_t)p.adaptive_bias_index];
            b += (target - b) / (double)(1 << PIPR_R2D_BIAS_SHIFT);
            b = std::clamp(b, -128.0, 128.0);
        }
#endif
#if PIPR_R2D_COLBIAS_SHIFT
        {
            double target = (double)actual - p.raw_prediction;
            double &b = colbias_[(size_t)p.x];
            b += (target - b) / (double)(1 << PIPR_R2D_COLBIAS_SHIFT);
            b = std::clamp(b, -96.0, 96.0);
        }
#endif
#if PIPR_R2D_JXLPRED
#if PIPR_R2D_JXL_ADAPT
        {
            double e0 = std::abs((double)actual - p.nlms_prediction);
            double e1 = std::abs((double)actual - p.jxl_prediction_value);
            double shiftscale = 1.0 / (double)(1 << PIPR_R2D_JXL_ADAPT_SHIFT);
            double &ea = blend_err_[(size_t)p.context][0];
            double &eb = blend_err_[(size_t)p.context][1];
            ea += (e0 - ea) * shiftscale;
            eb += (e1 - eb) * shiftscale;
        }
#endif
        jxl_update(p.x, p.y, actual);
#endif
#if PIPR_R2D_RC_FILTER
#if PIPR_R2D_RC_UPDATEK <= 1
        constexpr bool do_rc_update = true;
#else
        const bool do_rc_update = (pos_ % (uint32_t)PIPR_R2D_RC_UPDATEK) == 0;
#endif
        if (do_rc_update) {
            RcFilter &rc = rc_filters_[(size_t)p.rc_context];
            uint64_t sumsq = 0;
            for (int v : p.rcf) sumsq += (uint64_t)((int64_t)v * v);
#if PIPR_R2D_RC_RLS
            (void)sumsq;
            if ((pos_ % (uint32_t)PIPR_R2D_RC_RLS_UPDATEK) == 0) {
                constexpr double lambda = (double)PIPR_R2D_RC_RLS_LAMBDA100000 / 100000.0;
                constexpr double noise = PIPR_R2D_RC_RLS_NOISE;
                std::array<double, 10> x{};
                std::array<double, 10> z{};
                double phiz = 0.0;
                for (size_t i = 0; i < x.size(); ++i) x[i] = (double)p.rcf[i] * (1.0 / 64.0);
                for (size_t i = 0; i < x.size(); ++i) {
                    double acc = 0.0;
                    for (size_t j = 0; j < x.size(); ++j) acc += rc.p[i * x.size() + j] * x[j];
                    z[i] = acc;
                    phiz += x[i] * acc;
                }
                const double den = lambda * noise + phiz;
                if (den > 1e-12) {
                    std::array<double, 10> gain{};
                    for (size_t i = 0; i < x.size(); ++i) gain[i] = z[i] / den;
                    for (size_t i = 0; i < x.size(); ++i) {
                        rc.w[i] = std::clamp(rc.w[i] + gain[i] * (double)err,
                                             -64.0 * (double)PIPR_R2D_RC_CLAMP, 64.0 * (double)PIPR_R2D_RC_CLAMP);
                    }
                    for (size_t i = 0; i < x.size(); ++i) {
                        for (size_t j = 0; j < x.size(); ++j) {
                            rc.p[i * x.size() + j] = (rc.p[i * x.size() + j] - gain[i] * z[j]) / lambda;
                        }
                    }
                }
            }
#else
            const double den = (double)PIPR_R2D_RC_EPS + (double)sumsq;
            constexpr double mu = (double)PIPR_R2D_RC_MU1000 / 1000.0;
#if PIPR_R2D_RC_UCLIP
            const double muerr = mu * (double)std::clamp(err, -PIPR_R2D_RC_UCLIP, PIPR_R2D_RC_UCLIP);
#else
            const double muerr = mu * (double)err;
#endif
            const double step = muerr / den;
            for (size_t i = 0; i < p.rcf.size(); ++i) {
                rc.w[i] = std::clamp(rc.w[i] + step * (double)p.rcf[i],
                                     -(double)PIPR_R2D_RC_CLAMP, (double)PIPR_R2D_RC_CLAMP);
            }
#endif
        }
#endif
#if PIPR_R2D_RLS
        if ((pos_ % (uint32_t)PIPR_R2D_RLS_UPDATEK) == 0) {
            RlsState &st = rls_[(size_t)(PIPR_R2D_RLS_CTX ? p.context : 0)];
            constexpr int n = PIPR_R2D_RLS_N;
            constexpr double lambda = (double)PIPR_R2D_RLS_LAMBDA10000 / 10000.0;
            std::array<double, n> z{};
            double phiz = 0.0;
            for (int i = 0; i < n; ++i) {
                double acc = 0.0;
                for (int j = 0; j < n; ++j) acc += st.p[(size_t)i][(size_t)j] * p.rf[(size_t)j];
                z[(size_t)i] = acc;
                phiz += p.rf[(size_t)i] * acc;
            }
            double den = lambda * PIPR_R2D_RLS_NOISE + phiz;
            if (den > 1e-12) {
                std::array<double, n> gain{};
                for (int i = 0; i < n; ++i) gain[(size_t)i] = z[(size_t)i] / den;
                double uerr = (double)err;
#if PIPR_R2D_RLS_CLIP
                uerr = std::clamp(uerr, -(double)PIPR_R2D_RLS_CLIP, (double)PIPR_R2D_RLS_CLIP);
#endif
                for (int i = 0; i < n; ++i) st.w[(size_t)i] = std::clamp(st.w[(size_t)i] + gain[(size_t)i] * uerr, -8.0, 8.0);
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        st.p[(size_t)i][(size_t)j] = (st.p[(size_t)i][(size_t)j] - gain[(size_t)i] * z[(size_t)j]) / lambda;
                    }
                }
            }
        }
#else
#if PIPR_R2D_NLMS_UPDATEK <= 1
        constexpr bool do_nlms_update = true;
#else
        const bool do_nlms_update = (pos_ % (uint32_t)PIPR_R2D_NLMS_UPDATEK) == 0;
#endif
        if (do_nlms_update) {
            Filter &f = filters_[(size_t)p.filter_index];
            // Feature magnitudes are bounded 16-bit lattice differences/residuals,
            // so every integer square and their sum are exactly representable in
            // double.  Accumulating in integers is therefore bit-identical to the
            // original ordered double sum while avoiding repeated conversions.
            uint64_t sumsq = 0;
            for (int v : p.f) sumsq += (uint64_t)((int64_t)v * v);
            const double den = (double)PIPR_R2D_NLMS_EPS + (double)sumsq;
            constexpr double mu = (double)PIPR_R2D_NLMS_MU1000 / 1000.0;
            const double muerr = mu * (double)err;
#if PIPR_R2D_HAVE_NEON
            const float64x2_t muerrv = vdupq_n_f64(muerr);
            const float64x2_t denv = vdupq_n_f64(1.0 / den);
            const float64x2_t minv = vdupq_n_f64(-8.0);
            const float64x2_t maxv = vdupq_n_f64(8.0);
            size_t i = 0;
            for (; i + 1 < p.f.size(); i += 2) {
                const int32x2_t fi32 = vld1_s32(p.f.data() + i);
                const int64x2_t fi64 = vshll_n_s32(fi32, 0);
                const float64x2_t fv = vcvtq_f64_s64(fi64);
                float64x2_t delta = vmulq_f64(muerrv, fv);
                delta = vmulq_f64(delta, denv);
                float64x2_t wv = vaddq_f64(vld1q_f64(f.w.data() + i), delta);
                wv = vminq_f64(vmaxq_f64(wv, minv), maxv);
                vst1q_f64(f.w.data() + i, wv);
            }
            for (; i < p.f.size(); ++i) {
                f.w[i] = std::clamp(f.w[i] + (muerr / den) * (double)p.f[i], -8.0, 8.0);
            }
#else
            for (size_t i = 0; i < p.f.size(); ++i) {
                f.w[i] = std::clamp(f.w[i] + (mu * err / den) * (double)p.f[i], -8.0, 8.0);
            }
#endif
        }
#endif
#if PIPR_R2D_USE_BIAS
        int berr = actual - p.base_prediction;
        if (p.bias_flip) berr = -berr;
        bias_[(size_t)p.bias_context].update(berr);
#else
        (void)actual;
#endif
    }

#if PIPR_R2D_JXLPRED
    static inline int32_t jxl_addbits(int32_t v) { return v << 3; }
    inline uint32_t jxl_error_weight(uint32_t x, uint32_t maxweight) const {
        static constexpr uint32_t divlookup[64] = {
            16777216, 8388608, 5592405, 4194304, 3355443, 2796202, 2396745, 2097152,
            1864135, 1677721, 1525201, 1398101, 1290555, 1198372, 1118481, 1048576,
            986895, 932067, 883011, 838860, 798915, 762600, 729444, 699050,
            671088, 645277, 621378, 599186, 578524, 559240, 541200, 524288,
            508400, 493447, 479349, 466033, 453438, 441505, 430185, 419430,
            409200, 399457, 390167, 381300, 372827, 364722, 356962, 349525,
            342392, 335544, 328965, 322638, 316551, 310689, 305040, 299593,
            294337, 289262, 284359, 279620, 275036, 270600, 266305, 262144};
        uint32_t xp = x + 1;
        int fl = 31 - __builtin_clz(xp);
        int shift = fl - 5;
        if (shift < 0) shift = 0;
        return 4 + ((maxweight * divlookup[x >> shift]) >> shift);
    }
    inline int32_t jxl_predict(int x, int y) {
        size_t rowbuf = (size_t)width_ + 2;
        size_t cur_row = (y & 1) ? 0 : rowbuf;
        size_t prev_row = (y & 1) ? rowbuf : 0;
        size_t pos_n = prev_row + (size_t)x;
        size_t pos_ne = x + 1 < (int)width_ ? pos_n + 1 : pos_n;
        size_t pos_nw = x > 0 ? pos_n - 1 : pos_n;
        static constexpr uint32_t divlookup[64] = {
            16777216, 8388608, 5592405, 4194304, 3355443, 2796202, 2396745, 2097152,
            1864135, 1677721, 1525201, 1398101, 1290555, 1198372, 1118481, 1048576,
            986895, 932067, 883011, 838860, 798915, 762600, 729444, 699050,
            671088, 645277, 621378, 599186, 578524, 559240, 541200, 524288,
            508400, 493447, 479349, 466033, 453438, 441505, 430185, 419430,
            409200, 399457, 390167, 381300, 372827, 364722, 356962, 349525,
            342392, 335544, 328965, 322638, 316551, 310689, 305040, 299593,
            294337, 289262, 284359, 279620, 275036, 270600, 266305, 262144};
        int p1C=16,p2C=10,p3Ca=7,p3Cb=7,p3Cc=7,p3Cd=0,p3Ce=0;
        uint32_t mw[4]={13,12,12,12};
#if PIPR_R2D_JXL_MODE == 1
        p1C=8;p2C=8;p3Ca=4;p3Cb=0;p3Cc=3;p3Cd=23;p3Ce=2;mw[3]=11;
#elif PIPR_R2D_JXL_MODE == 2
        p1C=10;p2C=9;p3Ca=7;p3Cb=0;p3Cc=0;p3Cd=16;p3Ce=9;mw[1]=12;mw[2]=13;
#elif PIPR_R2D_JXL_MODE == 3
        p1C=16;p2C=8;p3Ca=0;p3Cb=16;p3Cc=0;p3Cd=23;p3Ce=0;mw[1]=13;
#elif PIPR_R2D_JXL_MODE == 4
        p1C=10;p2C=10;p3Ca=5;p3Cb=5;p3Cc=5;p3Cd=12;p3Ce=4;
#endif
        std::array<uint32_t,4> weights{};
        for (int i = 0; i < 4; ++i) {
            uint32_t sum = jxl_pred_errors_[(size_t)i][pos_n] + jxl_pred_errors_[(size_t)i][pos_ne] + jxl_pred_errors_[(size_t)i][pos_nw];
            weights[(size_t)i] = jxl_error_weight(sum, mw[i]);
        }
        int cur = (int)pos_;
        int N = neighbor(x, y, 0, -1, cur), W = neighbor(x, y, -1, 0, cur);
        int NE = neighbor(x, y, 1, -1, cur), NW = neighbor(x, y, -1, -1, cur), NN = neighbor(x, y, 0, -2, cur);
        int32_t teW = x == 0 ? 0 : jxl_error_[cur_row + (size_t)x - 1];
        int32_t teN = jxl_error_[pos_n];
        int32_t teNW = jxl_error_[pos_nw];
        int32_t teNE = jxl_error_[pos_ne];
        int32_t sumWN = teN + teW;
        int64_t nq = (int64_t)N << 3, wq = (int64_t)W << 3, neq = (int64_t)NE << 3, nwq = (int64_t)NW << 3, nnq = (int64_t)NN << 3;
        jxl_prediction_[0] = wq + neq - nq;
        jxl_prediction_[1] = nq - ((((int64_t)sumWN + teNE) * p1C) >> 5);
        jxl_prediction_[2] = wq - ((((int64_t)sumWN + teNW) * p2C) >> 5);
        jxl_prediction_[3] = nq - (((int64_t)teNW * p3Ca + (int64_t)teN * p3Cb + (int64_t)teNE * p3Cc + (nnq - nq) * p3Cd + (nwq - wq) * p3Ce) >> 5);
        uint32_t weight_sum = 0;
        for (uint32_t wt : weights) weight_sum += wt;
        uint32_t log_weight = weight_sum ? 31 - __builtin_clz(weight_sum) : 0;
        std::array<uint32_t,4> sw = weights;
        weight_sum = 0;
        for (int i = 0; i < 4; ++i) {
            sw[(size_t)i] >>= log_weight > 4 ? log_weight - 4 : 0;
            weight_sum += sw[(size_t)i];
        }
        if (!weight_sum) weight_sum = 1;
        int64_t sum = ((int64_t)weight_sum >> 1) - 1;
        for (int i = 0; i < 4; ++i) sum += jxl_prediction_[(size_t)i] * sw[(size_t)i];
        int64_t pred = (sum * divlookup[weight_sum - 1]) >> 24;
        if (((teN ^ teW) | (teN ^ teNW)) <= 0) {
            int64_t mx = std::max(wq, std::max(neq, nq));
            int64_t mn = std::min(wq, std::min(neq, nq));
            pred = std::clamp(pred, mn, mx);
        }
        jxl_pred_q3_ = pred;
        return (int)((pred + 3) >> 3);
    }
    inline void jxl_update(int x, int y, int actual) {
        size_t rowbuf = (size_t)width_ + 2;
        size_t cur_row = (y & 1) ? 0 : rowbuf;
        size_t prev_row = (y & 1) ? rowbuf : 0;
        int64_t val = (int64_t)actual << 3;
        jxl_error_[cur_row + (size_t)x] = (int32_t)(jxl_pred_q3_ - val);
        for (int i = 0; i < 4; ++i) {
            int64_t d = jxl_prediction_[(size_t)i] - val;
            uint32_t ae = (uint32_t)((std::abs(d) + 3) >> 3);
            jxl_pred_errors_[(size_t)i][cur_row + (size_t)x] = ae;
            size_t idx = prev_row + (size_t)x + 1;
            if (idx < jxl_pred_errors_[(size_t)i].size()) jxl_pred_errors_[(size_t)i][idx] += ae;
        }
    }
#endif

    inline void finish_pixel(uint32_t pos, int value, int err) {
        if ((uint32_t)value > max_seen_) max_seen_ = (uint32_t)value;
        pix_[pos] = value;
        err_[pos] = (int16_t)std::clamp(err, -32768, 32767);
    }

    inline uint32_t max_seen() const { return max_seen_; }
    inline uint32_t max_value() const { return maxval_; }
    inline double rc_weight(size_t ctx, size_t idx) const {
        return ctx < rc_filters_.size() && idx < 10 ? rc_filters_[ctx].w[idx] : 0.0;
    }
    inline const std::vector<int16_t> &errors() const { return err_; }

    inline int error_at(int x, int y, uint32_t cur) const {
        if (x < 0 || y < 0 || x >= (int)width_) return 0;
        int64_t idx = (int64_t)y * width_ + x;
        if (idx < 0 || idx >= (int64_t)cur) return 0;
        return err_[(size_t)idx];
    }

private:
    struct Filter {
        std::array<double, kNumFeatures> w{};
    };
    struct RcFilter {
        std::array<double, 10> w{};
        std::array<double, 100> p{};
    };
    struct RlsState {
        std::array<double, PIPR_R2D_RLS ? PIPR_R2D_RLS_N : 1> w{};
        std::array<std::array<double, PIPR_R2D_RLS ? PIPR_R2D_RLS_N : 1>, PIPR_R2D_RLS ? PIPR_R2D_RLS_N : 1> p{};
    };
    uint32_t width_;
    uint32_t count_;
    uint32_t rows_;
    uint32_t maxval_;
    uint32_t pos_ = 0;
    uint32_t max_seen_ = 0;
    std::vector<int32_t> pix_;
    std::vector<int16_t> err_;
#if PIPR_R2D_PHASECTX
    std::array<Filter, (size_t)80 * (PIPR_R2D_FILTER_IBITS ? (size_t)(1 << PIPR_R2D_FILTER_IBITS) : 1)> filters_{};
#else
    std::array<Filter, (size_t)20 * (PIPR_R2D_FILTER_IBITS ? (size_t)(1 << PIPR_R2D_FILTER_IBITS) : 1)> filters_{};
#endif
    static constexpr size_t kRcFilterCount = PIPR_R2D_RC_FILTER
        ? (size_t)(1 << PIPR_R2D_RC_IBITS) * (PIPR_R2D_RC_ACTCTX ? 4u : 1u)
        : 1u;
    std::array<RcFilter, kRcFilterCount> rc_filters_{};
    std::array<CalicBias, 343> bias_{};
    std::array<std::array<double,2>,20> blend_err_{};
    std::array<int64_t,4> jxl_prediction_{};
    int64_t jxl_pred_q3_ = 0;
    std::vector<int32_t> jxl_error_;
    std::array<std::vector<uint32_t>,4> jxl_pred_errors_{};
    std::array<RlsState, PIPR_R2D_RLS ? (PIPR_R2D_RLS_CTX ? 20 : 1) : 1> rls_{};
    static constexpr size_t kBiasEmaCount = (size_t)20 * (PIPR_R2D_BIAS_IB ? (size_t)(1 << PIPR_R2D_IBITS) : 1);
#if PIPR_R2D_BIAS_SHIFT
    std::array<double, kBiasEmaCount> bias_ema_{};
#endif
    std::vector<double> colbias_;
    std::vector<double> colpost_;
    std::array<double, 32> colpost_gain_{};
};

class ResidualCoder {
public:
    explicit ResidualCoder(int maxcat) : maxcat_(maxcat) {
        zero_.assign(32 * 4 * 4, BinModel(PIPR_R2D_HORIZON));
#if PIPR_R2D_SIGN_IB
        sign_.assign(32 * 4 * 4 * (1 << PIPR_R2D_IBITS), BinModel(PIPR_R2D_HORIZON));
#else
        sign_.assign(32 * 4 * 4, BinModel(PIPR_R2D_HORIZON));
#endif
        cat_.assign(32 * (1 << PIPR_R2D_IBITS) * 16, BinModel(PIPR_R2D_HORIZON));
#if PIPR_R2D_MANTTREE
        mant_.assign(32 * (1 << PIPR_R2D_IBITS) * 16 * ((1 << PIPR_R2D_MANTBITS) - 1), BinModel(PIPR_R2D_HORIZON));
#else
        mant_.assign(32 * (1 << PIPR_R2D_IBITS) * 16 * PIPR_R2D_MANTBITS, BinModel(PIPR_R2D_HORIZON));
#endif
#if PIPR_R2D_BACKOFF
        sign_coarse_.assign(32 * 4 * 4, BinModel(PIPR_R2D_HORIZON));
        cat_coarse_.assign(32 * 16, BinModel(PIPR_R2D_HORIZON));
        mant_coarse_.assign(16 * PIPR_R2D_MANTBITS, BinModel(PIPR_R2D_HORIZON));
#endif
    }

#if PIPR_R2D_BACKOFF
    inline uint16_t pair_p16(BinModel &fine, BinModel &coarse) {
#if PIPR_R2D_BACKOFF_ALPHA
        const uint32_t n = fine.count();
        const uint32_t alpha = (uint32_t)PIPR_R2D_BACKOFF_ALPHA;
        const uint64_t num = (uint64_t)n * fine.p16() + (uint64_t)alpha * coarse.p16();
        const uint32_t p = (uint32_t)(num / (uint64_t)(n + alpha));
        return (uint16_t)std::clamp(p, 1u, 65535u);
#else
        BinModel &m = fine.count() >= PIPR_R2D_BACKOFF_THRESH ? fine : coarse;
        return m.p16();
#endif
    }
    inline void encode_pair(RangeEncoder &enc, BinModel &fine, BinModel &coarse, int bit) {
        enc.encode(bit, pair_p16(fine, coarse));
        fine.update(bit);
        coarse.update(bit);
    }
    inline int decode_pair(RangeDecoder &dec, BinModel &fine, BinModel &coarse) {
        int bit = dec.decode(pair_p16(fine, coarse));
        fine.update(bit);
        coarse.update(bit);
        return bit;
    }
#endif
    inline void encode(RangeEncoder &enc, int err, int eb, int ib, int cw, int cn, int sw, int sn) {
        int zctx = (eb * 4 + cw) * 4 + cn;
        bool zero = err == 0;
        BinModel &zm = zero_[(size_t)zctx];
        enc.encode(zero, zm.p16());
        zm.update(zero);
        if (zero) return;

        int sbit = err < 0;
#if PIPR_R2D_SIGN_IB
        int sctx = (((eb * 4 + (sw + 1)) * 4 + (sn + 1)) * (1 << PIPR_R2D_IBITS) + ib);
#else
        int sctx = ((eb * 4 + (sw + 1)) * 4 + (sn + 1));
#endif
        BinModel &sm = sign_[(size_t)sctx];
#if PIPR_R2D_BACKOFF
        int sctxc = ((eb * 4 + (sw + 1)) * 4 + (sn + 1));
        encode_pair(enc, sm, sign_coarse_[(size_t)sctxc], sbit);
#else
        enc.encode(sbit, sm.p16());
        sm.update(sbit);
#endif

        int mag = sbit ? -err : err;
        int cat = cat_of(mag);
        for (int k = 0; k < cat && k < maxcat_; ++k) {
            int ctx = (eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + k;
            BinModel &m = cat_[(size_t)ctx];
#if PIPR_R2D_BACKOFF
            encode_pair(enc, m, cat_coarse_[(size_t)(eb * 16 + k)], 0);
#else
            enc.encode(0, m.p16());
            m.update(0);
#endif
        }
        if (cat < maxcat_) {
            int ctx = (eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + cat;
            BinModel &m = cat_[(size_t)ctx];
#if PIPR_R2D_BACKOFF
            encode_pair(enc, m, cat_coarse_[(size_t)(eb * 16 + cat)], 1);
#else
            enc.encode(1, m.p16());
            m.update(1);
#endif
        }

        int prefix = 0;
        for (int pos = 0; pos < PIPR_R2D_MANTBITS && pos < cat; ++pos) {
            int j = cat - 1 - pos;
            int bit = (mag >> j) & 1;
#if PIPR_R2D_MANTTREE
            int node = ((1 << pos) - 1) + prefix;
            int mctx = ((eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + cat) * ((1 << PIPR_R2D_MANTBITS) - 1) + node;
#else
            int mctx = ((eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + cat) * PIPR_R2D_MANTBITS + pos;
#endif
            BinModel &m = mant_[(size_t)mctx];
#if PIPR_R2D_BACKOFF
            encode_pair(enc, m, mant_coarse_[(size_t)(cat * PIPR_R2D_MANTBITS + pos)], bit);
#else
            enc.encode(bit, m.p16());
            m.update(bit);
#endif
            prefix = (prefix << 1) | bit;
        }
        for (int j = cat - PIPR_R2D_MANTBITS - 1; j >= 0; --j) enc.encode((mag >> j) & 1, 32768);
    }

    inline int decode(RangeDecoder &dec, int eb, int ib, int cw, int cn, int sw, int sn) {
        int zctx = (eb * 4 + cw) * 4 + cn;
        BinModel &zm = zero_[(size_t)zctx];
        int zero = dec.decode(zm.p16());
        zm.update(zero);
        if (zero) return 0;

#if PIPR_R2D_SIGN_IB
        int sctx = (((eb * 4 + (sw + 1)) * 4 + (sn + 1)) * (1 << PIPR_R2D_IBITS) + ib);
#else
        int sctx = ((eb * 4 + (sw + 1)) * 4 + (sn + 1));
#endif
        BinModel &sm = sign_[(size_t)sctx];
#if PIPR_R2D_BACKOFF
        int sctxc = ((eb * 4 + (sw + 1)) * 4 + (sn + 1));
        int sbit = decode_pair(dec, sm, sign_coarse_[(size_t)sctxc]);
#else
        int sbit = dec.decode(sm.p16());
        sm.update(sbit);
#endif

        int cat = maxcat_;
        for (int k = 0; k < maxcat_; ++k) {
            int ctx = (eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + k;
            BinModel &m = cat_[(size_t)ctx];
#if PIPR_R2D_BACKOFF
            int term = decode_pair(dec, m, cat_coarse_[(size_t)(eb * 16 + k)]);
#else
            int term = dec.decode(m.p16());
            m.update(term);
#endif
            if (term) { cat = k; break; }
        }
        int mag = 1 << cat;
        int prefix = 0;
        for (int pos = 0; pos < PIPR_R2D_MANTBITS && pos < cat; ++pos) {
            int j = cat - 1 - pos;
#if PIPR_R2D_MANTTREE
            int node = ((1 << pos) - 1) + prefix;
            int mctx = ((eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + cat) * ((1 << PIPR_R2D_MANTBITS) - 1) + node;
#else
            int mctx = ((eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + cat) * PIPR_R2D_MANTBITS + pos;
#endif
            BinModel &m = mant_[(size_t)mctx];
#if PIPR_R2D_BACKOFF
            int bit = decode_pair(dec, m, mant_coarse_[(size_t)(cat * PIPR_R2D_MANTBITS + pos)]);
#else
            int bit = dec.decode(m.p16());
            m.update(bit);
#endif
            prefix = (prefix << 1) | bit;
            if (bit) mag |= 1 << j;
        }
        for (int j = cat - PIPR_R2D_MANTBITS - 1; j >= 0; --j) {
            if (dec.decode(32768)) mag |= 1 << j;
        }
        return sbit ? -mag : mag;
    }

private:
    int maxcat_;
    std::vector<BinModel> zero_;
    std::vector<BinModel> sign_;
    std::vector<BinModel> cat_;
    std::vector<BinModel> mant_;
#if PIPR_R2D_BACKOFF
    std::vector<BinModel> sign_coarse_;
    std::vector<BinModel> cat_coarse_;
    std::vector<BinModel> mant_coarse_;
#endif
};

struct ContextInfo {
    int eb = 0;
    int ib = 0;
    int cw = 0;
    int cn = 0;
    int sw = 0;
    int sn = 0;
};

static inline ContextInfo context_info(const RasterModel &model, int x, int y, uint32_t cur, int pred) {
    int ew, en, enw, ene, eww, enn;
    if (x >= 2 && x + 1 < (int)model.width() && y >= 2) {
        const std::vector<int16_t> &errs = model.errors();
        const uint32_t w = model.width();
        ew = errs[(size_t)cur - 1];
        en = errs[(size_t)cur - w];
        enw = errs[(size_t)cur - w - 1];
        ene = errs[(size_t)cur - w + 1];
        eww = errs[(size_t)cur - 2];
        enn = errs[(size_t)cur - 2 * w];
    } else {
        ew = model.error_at(x - 1, y, cur);
        en = model.error_at(x, y - 1, cur);
        enw = model.error_at(x - 1, y - 1, cur);
        ene = model.error_at(x + 1, y - 1, cur);
        eww = model.error_at(x - 2, y, cur);
        enn = model.error_at(x, y - 2, cur);
    }
    int energy = (2 * std::abs(ew) + 2 * std::abs(en) + std::abs(enw) +
                  std::abs(ene) + std::abs(eww) + std::abs(enn) + 3) / 7;
    ContextInfo ci;
    ci.eb = energy_bin32(energy);
    ci.cw = qcat4(std::abs(ew));
    ci.cn = qcat4(std::abs(en));
    ci.sw = (ew > 0) - (ew < 0);
    ci.sn = (en > 0) - (en < 0);
    uint32_t scale = model.max_value() + 1;
    ci.ib = (int)std::min<uint32_t>((1u << PIPR_R2D_IBITS) - 1, ((uint32_t)std::max(pred, 0) << PIPR_R2D_IBITS) / scale);
    return ci;
}

struct GeometryScore {
    uint32_t width = 0;
    double score = 1.0;
    double mean = 0.0;
    double combined_score = 1.0;
};

template <typename Get>
static GeometryScore scan_widths(Get get, size_t n, uint32_t minw, uint32_t maxw) {
    GeometryScore best;
    if (n < (size_t)maxw * 4 + 16) return best;
    size_t start = (size_t)maxw * 3;
    size_t avail = n > start + 4096 ? n - start - 8 : 0;
    size_t step = std::max<size_t>(17, avail / 1536);
    for (uint32_t w = minw; w <= maxw; ++w) {
        double d0 = 0, dm = 0, dp = 0;
        uint32_t cnt = 0;
        for (size_t i = start + w; i + 2 < n; i += step) {
            int v = get(i);
            d0 += std::abs(v - get(i - w));
            dm += std::abs(v - get(i - w + 1));
            dp += std::abs(v - get(i - w - 1));
            ++cnt;
        }
        if (cnt < 32) continue;
        d0 /= cnt; dm /= cnt; dp /= cnt;
        double score = d0 / ((dm + dp) * 0.5 + 1.0);
        if (score < best.score) {
            best.score = score;
            best.width = w;
            best.mean = d0;
        }
    }
    return best;
}

template <typename GetValue, typename GetHigh>
static GeometryScore scan_widths16_combined(GetValue getv, GetHigh geth, size_t n, uint32_t minw, uint32_t maxw) {
    GeometryScore best;
    if (n < (size_t)maxw * 4 + 16) return best;
    size_t start = (size_t)maxw * 3;
    size_t avail = n > start + 4096 ? n - start - 8 : 0;
    size_t step = std::max<size_t>(17, avail / 1536);
    for (uint32_t w = minw; w <= maxw; ++w) {
        double d0 = 0, dm = 0, dp = 0;
        double h0 = 0, hm = 0, hp = 0;
        uint32_t cnt = 0;
        for (size_t i = start + w; i + 2 < n; i += step) {
            int v = getv(i);
            int hv = geth(i);
            d0 += std::abs(v - getv(i - w));
            dm += std::abs(v - getv(i - w + 1));
            dp += std::abs(v - getv(i - w - 1));
            h0 += std::abs(hv - geth(i - w));
            hm += std::abs(hv - geth(i - w + 1));
            hp += std::abs(hv - geth(i - w - 1));
            ++cnt;
        }
        if (cnt < 32) continue;
        d0 /= cnt; dm /= cnt; dp /= cnt;
        h0 /= cnt; hm /= cnt; hp /= cnt;
        double vscore = d0 / ((dm + dp) * 0.5 + 1.0);
        double hscore = h0 / ((hm + hp) * 0.5 + 1.0);
        double combined = vscore * hscore;
        if (combined < best.combined_score) {
            best.score = vscore;
            best.combined_score = combined;
            best.width = w;
            best.mean = d0;
        }
    }
    return best;
}

template <typename GetValue, typename GetHigh>
static double width16_combined_score(GetValue getv, GetHigh geth, size_t n, uint32_t w, uint32_t maxw) {
    if (!w || n < (size_t)maxw * 4 + 16) return 1.0;
    size_t start = (size_t)maxw * 3;
    size_t avail = n > start + 4096 ? n - start - 8 : 0;
    size_t step = std::max<size_t>(17, avail / 1536);
    double d0 = 0, dm = 0, dp = 0;
    double h0 = 0, hm = 0, hp = 0;
    uint32_t cnt = 0;
    for (size_t i = start + w; i + 2 < n; i += step) {
        int v = getv(i);
        int hv = geth(i);
        d0 += std::abs(v - getv(i - w));
        dm += std::abs(v - getv(i - w + 1));
        dp += std::abs(v - getv(i - w - 1));
        h0 += std::abs(hv - geth(i - w));
        hm += std::abs(hv - geth(i - w + 1));
        hp += std::abs(hv - geth(i - w - 1));
        ++cnt;
    }
    if (cnt < 32) return 1.0;
    d0 /= cnt; dm /= cnt; dp /= cnt;
    h0 /= cnt; hm /= cnt; hp /= cnt;
    double vscore = d0 / ((dm + dp) * 0.5 + 1.0);
    double hscore = h0 / ((hm + hp) * 0.5 + 1.0);
    return vscore * hscore;
}

static inline void byte_parity_stats(const uint8_t *in, uint32_t len, uint32_t phase,
                                     double &even_diff, double &odd_diff) {
    even_diff = 0.0;
    odd_diff = 0.0;
    if (len < 8192) return;
    size_t begin = std::min<size_t>(1024 + phase, len / 8);
    size_t end = std::min<size_t>(len, begin + 131072);
    uint32_t ne = 0, no = 0;
    for (size_t off = begin + 3; off + 1 < end; off += 4) {
        even_diff += std::abs((int)in[off - 1] - (int)in[off + 1]);
        odd_diff += std::abs((int)in[off] - (int)in[off + 2]);
        ++ne;
        ++no;
    }
    if (ne) even_diff /= ne;
    if (no) odd_diff /= no;
}

template <typename Get>
static uint32_t detect_row_phase(Get get, size_t n, uint32_t width) {
    if (!width || n < width * 4) return 0;
    std::vector<double> sums(width, 0.0);
    std::vector<uint32_t> cnt(width, 0);
    size_t begin = std::min(n / 8, (size_t)width * 3 + 128);
    size_t end = std::min(n, (size_t)width * 96 + 32768);
    for (size_t i = begin + 1; i < end; ++i) {
        uint32_t phase = (uint32_t)(i % width);
        sums[phase] += std::abs(get(i) - get(i - 1));
        ++cnt[phase];
    }
    uint32_t best = 0;
    double best_mean = 0;
    std::vector<double> means;
    means.reserve(width);
    for (uint32_t i = 0; i < width; ++i) {
        double m = cnt[i] ? sums[i] / cnt[i] : 0.0;
        means.push_back(m);
        if (m > best_mean) { best_mean = m; best = i; }
    }
    std::vector<double> sorted = means;
    std::sort(sorted.begin(), sorted.end());
    double median = sorted[width / 2];
    if (best_mean < median * 2.2 && best_mean < 24.0) return 0;
    return best;
}


static inline double vertical_byte_mean(const uint8_t *in, uint32_t len, uint32_t width) {
    if (!width || len < (size_t)width * 6 + 16) return 1e100;
    size_t start = std::min<size_t>(len / 8, (size_t)width * 3 + 128);
    size_t end = std::min<size_t>(len, (size_t)width * 80 + 32768);
    if (end <= start + width + 256) return 1e100;
    double sum = 0.0;
    uint32_t cnt = 0;
    size_t step = std::max<size_t>(13, (end - start) / 8192);
    for (size_t i = start + width; i < end; i += step) {
        sum += std::abs((int)in[i] - (int)in[i - width]);
        ++cnt;
    }
    return cnt ? sum / cnt : 1e100;
}

static inline double interleaved_phase_minmax(const uint8_t *in, uint32_t len, uint32_t channels) {
    if (channels < 2 || len < 32768) return 1.0;
    size_t begin = std::min<size_t>(4096, len / 8);
    size_t end = std::min<size_t>(len - 1, begin + 131072);
    std::array<double, 4> sums{};
    std::array<uint32_t, 4> cnt{};
    for (size_t i = begin + 1; i < end; ++i) {
        uint32_t ph = (uint32_t)((i - 1) % channels);
        sums[ph] += std::abs((int)in[i] - (int)in[i - 1]);
        ++cnt[ph];
    }
    double lo = 1e100, hi = 0.0;
    for (uint32_t c = 0; c < channels; ++c) {
        if (!cnt[c]) return 1.0;
        double m = sums[c] / cnt[c];
        lo = std::min(lo, m);
        hi = std::max(hi, m);
    }
    return (lo + 1.0) / (hi + 1.0);
}

static inline double interleaved_row_edge_strength(const uint8_t *in, uint32_t len, uint32_t width,
                                                    uint32_t stride) {
    if (!width || !stride || len < (size_t)width * stride * 8) return 1.0;
    std::vector<double> sums(width, 0.0);
    std::vector<uint32_t> cnt(width, 0);
    size_t rowbytes = (size_t)width * stride;
    size_t begin = rowbytes * 4 + stride;
    size_t end = std::min<size_t>(len > stride ? len - stride : 0, rowbytes * 48 + 32768);
    if (end <= begin + 1024) return 1.0;
    for (size_t i = begin; i < end; ++i) {
        uint32_t phase = (uint32_t)((i / stride) % width);
        sums[phase] += std::abs((int)in[i] - (int)in[i - stride]);
        ++cnt[phase];
    }
    std::vector<double> means(width, 0.0);
    double best = 0.0;
    for (uint32_t i = 0; i < width; ++i) {
        means[i] = cnt[i] ? sums[i] / cnt[i] : 0.0;
        best = std::max(best, means[i]);
    }
    std::sort(means.begin(), means.end());
    return best / (means[width / 2] + 1e-9);
}

static inline uint32_t detect_row_phase_interleaved(const uint8_t *in, uint32_t len, uint32_t width,
                                                    uint32_t stride) {
    if (!width || !stride || len < (size_t)width * stride * 8) return 0;
    std::vector<double> sums(width, 0.0);
    std::vector<uint32_t> cnt(width, 0);
    size_t rowbytes = (size_t)width * stride;
    size_t begin = rowbytes * 4 + stride;
    size_t end = std::min<size_t>(len > stride ? len - stride : 0, rowbytes * 48 + 32768);
    if (end <= begin + 1024) return 0;
    for (size_t i = begin; i < end; ++i) {
        uint32_t phase = (uint32_t)((i / stride) % width);
        sums[phase] += std::abs((int)in[i] - (int)in[i - stride]);
        ++cnt[phase];
    }
    uint32_t best = 0;
    double best_mean = 0.0;
    std::vector<double> means(width, 0.0);
    for (uint32_t i = 0; i < width; ++i) {
        means[i] = cnt[i] ? sums[i] / cnt[i] : 0.0;
        if (means[i] > best_mean) {
            best_mean = means[i];
            best = i;
        }
    }
    std::vector<double> sorted = means;
    std::sort(sorted.begin(), sorted.end());
    double median = sorted[width / 2];
    if (best_mean < median * 2.2 && best_mean < 24.0) return 0;
    return best;
}

static inline double interleaved_same_channel_ratio(const uint8_t *in, uint32_t len, uint32_t width_bytes,
                                                    uint32_t channels, uint32_t base) {
    if (!channels || width_bytes < channels * 64 || len < (size_t)width_bytes * 12) return 1.0;
    size_t begin = (size_t)base + (size_t)width_bytes * 4 + channels;
    size_t end = std::min<size_t>(len - 2, (size_t)base + (size_t)width_bytes * 48 + 32768);
    if (end <= begin + 1024) return 1.0;
    double same = 0.0, cross = 0.0;
    uint32_t ns = 0, nc = 0;
    size_t step = std::max<size_t>(channels, (end - begin) / 8192);
    step -= step % channels;
    if (!step) step = channels;
    for (size_t i = begin; i + channels < end; i += step) {
        same += std::abs((int)in[i] - (int)in[i - channels]);
        ++ns;
        for (uint32_t k = 1; k < channels; ++k) {
            cross += std::abs((int)in[i] - (int)in[i + k]);
            ++nc;
        }
    }
    if (!ns || !nc) return 1.0;
    same /= ns;
    cross /= nc;
    return (same + 1.0) / (cross + 1.0);
}

} // namespace detail

inline Detection detect_raster(const uint8_t *in, uint32_t len, uint32_t width_hint = 0) {
    Detection out;
    if (!in || len < 24576) return out;

    // 16-bit first: scan both byte phases and endiannesses.  Horizontal
    // smoothness alone is not a reliable pairing test (a byte-swapped lattice
    // can make a nearly constant high byte dominate horizontal differences);
    // vertical nearest-neighbor magnitude at the detected row lag is much
    // more discriminative while remaining completely causal and format-free.
    struct Cand {
        uint8_t phase;
        bool be;
    };
    Cand cc{0, false};
    detail::GeometryScore gs16;
    double best_vertical = 1e100;
    size_t n16 = 0;
    for (int phase = 0; phase < 2; ++phase) {
        for (int be = 0; be < 2; ++be) {
            auto get = [&](size_t i) -> int {
                size_t off = (size_t)phase + 2 * i;
                if (off + 1 >= len) return 0;
                if (be) return ((int)in[off] << 8) | in[off + 1];
                return (int)in[off] | ((int)in[off + 1] << 8);
            };
            size_t n = (len - phase) / 2;
            uint32_t maxw = (uint32_t)std::min<size_t>(4096, n / 8);
            if (maxw < 32) continue;
            uint32_t minw = 32;
            if (width_hint >= 32) {
                minw = width_hint > 24 ? width_hint - 24 : 32;
                maxw = std::min(maxw, width_hint + 24);
                if (maxw < minw) continue;
            }
            detail::GeometryScore gs = detail::scan_widths(get, n, minw, maxw);
            if (gs.width && gs.score < 0.985 && gs.mean < best_vertical) {
                best_vertical = gs.mean;
                gs16 = gs;
                cc = {(uint8_t)phase, be != 0};
                n16 = n;
            }
        }
    }
    auto get16 = [&](size_t i) -> int {
        size_t off = (size_t)cc.phase + 2 * i;
        if (off + 1 >= len) return 0;
        if (cc.be) return ((int)in[off] << 8) | in[off + 1];
        return (int)in[off] | ((int)in[off + 1] << 8);
    };

    auto get8 = [&](size_t i) -> int {
        return i < len ? in[i] : 0;
    };
    uint32_t maxw8 = (uint32_t)std::min<size_t>(4096, len / 8);
    detail::GeometryScore gs8;
    if (maxw8 >= 32) gs8 = detail::scan_widths(get8, len, 32, maxw8);

    // True 16-bit rasters have alternating low/high byte planes with very
    // different horizontal difference magnitudes.  An 8-bit image paired into
    // spurious 16-bit samples has statistically identical even/odd byte lanes.
    // This parity test is therefore much more reliable than using the width
    // score alone to decide whether a byte-oriented harmonic is real.
    double even0 = 0.0, odd0 = 0.0, even1 = 0.0, odd1 = 0.0;
    detail::byte_parity_stats(in, len, 0, even0, odd0);
    detail::byte_parity_stats(in, len, 1, even1, odd1);
    double ratio0 = (std::max(even0, odd0) + 1.0) / (std::min(even0, odd0) + 1.0);
    double ratio1 = (std::max(even1, odd1) + 1.0) / (std::min(even1, odd1) + 1.0);
    bool strong16 = std::max(ratio0, ratio1) > 8.0;

    if (strong16 && gs16.width) {
        auto gethigh = [&](size_t i) -> int {
            size_t off = (size_t)cc.phase + 2 * i + (cc.be ? 0u : 1u);
            return off < len ? in[off] : 0;
        };
        uint32_t maxw16 = (uint32_t)std::min<size_t>(4096, n16 / 8);
        uint32_t minw16 = 32;
        if (width_hint >= 32) {
            minw16 = width_hint > 24 ? width_hint - 24 : 32;
            maxw16 = std::min(maxw16, width_hint + 24);
        }
        detail::GeometryScore refined = minw16 <= maxw16
            ? detail::scan_widths16_combined(get16, gethigh, n16, minw16, maxw16)
            : detail::GeometryScore{};
        if (refined.width) {
            // Noiseless or very smooth high-byte planes often make exact row
            // harmonics (2w/3w/...) marginally better than the fundamental
            // width under pointwise normalized scores.  Prefer a divisor when
            // it is nearly as good; the causal predictor benefits from the
            // smaller vertical reach and the compression difference is real.
            for (uint32_t div = 4; div >= 2; --div) {
                if (refined.width % div) continue;
                uint32_t cand = refined.width / div;
                if (cand < 32) continue;
                double cs = detail::width16_combined_score(get16, gethigh, n16, cand, maxw16);
                if (cs <= refined.combined_score * 1.15) {
                    refined.width = cand;
                    refined.combined_score = cs;
                    break;
                }
            }
            gs16 = refined;
        }
    }

    bool harmonic16 = gs16.width && gs8.width && gs8.width + 4 >= 2 * gs16.width && gs8.width <= 2 * gs16.width + 4 && gs16.score < 0.96;
    bool use16 = strong16 && gs16.width && (harmonic16 || gs16.score < 0.985);
    if (!use16 && !(gs8.width && gs8.score < 0.90)) return out;

    if (use16) {
        out.bpp = 2;
        out.big_endian = cc.be;
        out.byte_phase = cc.phase;
        out.width = gs16.width;
        out.score = gs16.score;
        uint32_t phase = detail::detect_row_phase(get16, n16, out.width);
        uint32_t maxq = std::min<uint32_t>(256, (uint32_t)n16 / 4);
        uint32_t q = phase;
        if (q > maxq) q = phase % out.width;
        if (q > maxq) q = 0;
        out.base = (uint32_t)cc.phase + 2 * q;
        if (out.base > 512) out.base = cc.phase;
    } else {
        out.bpp = 1;
        out.big_endian = false;
        out.byte_phase = 0;
        out.width = gs8.width;
        out.score = gs8.score;
        uint32_t phase = detail::detect_row_phase(get8, len, out.width);
        uint32_t maxq = std::min<uint32_t>(512, len / 4);
        uint32_t q = phase;
        if (q > maxq) q = 0;
        out.base = q;
    }
    if (out.bpp == 1) {
        uint32_t best_channels = 1;
        uint32_t best_rowbytes = out.width;
        double best_ratio = 1.0;
        double best_mean = 1e100;
        for (uint32_t channels = 3; channels <= 4; ++channels) {
            uint32_t rowbytes = 0;
            double mean = 1e100;
            double edge_strength = 0.0;
            for (int delta = -8; delta <= 8; ++delta) {
                int candi = (int)out.width + delta;
                if (candi < (int)channels * 32 || (uint32_t)candi % channels) continue;
                double strength = detail::interleaved_row_edge_strength(in, len, (uint32_t)candi / channels, channels);
                if (strength > edge_strength) {
                    edge_strength = strength;
                    rowbytes = (uint32_t)candi;
                    mean = detail::vertical_byte_mean(in, len, (uint32_t)candi);
                }
            }
            if (!rowbytes) continue;
            for (uint32_t div = 4; div >= 2; --div) {
                if (rowbytes % div) continue;
                uint32_t cand = rowbytes / div;
                if (cand < channels * 32 || cand % channels) continue;
                double cm = detail::vertical_byte_mean(in, len, cand);
                double cs = detail::interleaved_row_edge_strength(in, len, cand / channels, channels);
                if (cm <= mean * 1.15 && cs >= edge_strength * 0.90) {
                    rowbytes = cand;
                    mean = cm;
                    break;
                }
            }
            double ratio = detail::interleaved_phase_minmax(in, len, channels);
            if (ratio < best_ratio || (ratio == best_ratio && mean < best_mean)) {
                best_ratio = ratio;
                best_channels = channels;
                best_rowbytes = rowbytes;
                best_mean = mean;
            }
        }
        if (best_channels > 1 && best_ratio < 0.86) {
            out.channels = (uint8_t)best_channels;
            out.channel_phase = 0;
            out.width = best_rowbytes / best_channels;
            uint32_t q = detail::detect_row_phase_interleaved(in, len, out.width, best_channels);
            uint64_t cand_base = (uint64_t)q * best_channels;
            out.base = cand_base <= 1024 ? (uint32_t)cand_base : 0;
        }
    }
    uint64_t pixel_stride = (uint64_t)out.bpp * out.channels;
    uint64_t bytes_per_row = (uint64_t)out.width * pixel_stride;
    if (!out.width || out.base >= len || bytes_per_row == 0 || (uint64_t)(len - out.base) < bytes_per_row * 5) {
        out.valid = false;
        return out;
    }
    out.valid = true;
    return out;
}

inline size_t encoded_size_upper_bound(const Detection &det, uint32_t len) {
    if (!det.valid) return 0;
    return (size_t)len + 64 + detail::uleb_size(det.width) + detail::uleb_size(det.base);
}

namespace detail {

static inline int floor_div4(int v) {
    return v >= 0 ? (v >> 2) : -(((-v) + 3) >> 2);
}

static inline int maxcat_for_range(uint32_t maxval) {
    int bits = 0;
    while ((1u << bits) <= maxval && bits < 30) ++bits;
    return std::max(1, bits - 1);
}

} // namespace detail

inline bool compress_raster_multi(const uint8_t *in, uint32_t len, const Detection &det,
                                  std::vector<uint8_t> &payload) {
    if (!det.valid || det.base > len || (det.bpp != 1 && det.bpp != 2) ||
        (det.channels != 3 && det.channels != 4)) return false;
    const uint32_t channels = det.channels;
    const uint32_t sample_bytes = det.bpp;
    const uint32_t stride = channels * sample_bytes;
    uint32_t avail = len - det.base;
    uint32_t pixels = avail / stride;
    uint32_t trailing = avail % stride;
    if (!det.width || det.width > pixels / 4) return false;

    auto raw_sample = [&](uint32_t pix, uint32_t ch) -> int {
        uint32_t sch = (ch + det.channel_phase) % channels;
        size_t off = (size_t)det.base + (size_t)pix * stride + (size_t)sch * sample_bytes;
        if (sample_bytes == 1) return in[off];
        if (det.big_endian) return ((int)in[off] << 8) | in[off + 1];
        return (int)in[off] | ((int)in[off + 1] << 8);
    };

    std::vector<int> planes((size_t)channels * pixels, 0);
    const int bias = det.bpp == 2 ? 65535 : 255;
    for (uint32_t i = 0; i < pixels; ++i) {
        int a = raw_sample(i, 0);
        int b = raw_sample(i, 1);
        int c = raw_sample(i, 2);
        int y = (a + 2 * b + c) >> 2;
        int u = c - b + bias;
        int v = a - b + bias;
        planes[(size_t)i] = y;
        planes[(size_t)pixels + i] = u;
        planes[(size_t)2 * pixels + i] = v;
        if (channels == 4) planes[(size_t)3 * pixels + i] = raw_sample(i, 3);
    }
    uint32_t maxval = 1;
    for (int v : planes) if ((uint32_t)v > maxval) maxval = (uint32_t)v;

    payload.clear();
    payload.reserve(len / 2 + 32);
    payload.push_back(3); // raster2d multi-channel stream version
    payload.push_back(det.bpp);
    payload.push_back(det.big_endian ? 1 : 0);
    payload.push_back(det.channels);
    payload.push_back(det.channel_phase);
    detail::write_uleb(payload, det.width);
    detail::write_uleb(payload, det.base);
    detail::write_uleb(payload, maxval);

    detail::RangeEncoder enc(payload);
    detail::ByteTreeCoder bytes;
    for (uint32_t i = 0; i < det.base; ++i) bytes.encode(enc, in[i]);

    const int maxcat = detail::maxcat_for_range(maxval);
    for (uint32_t ch = 0; ch < channels; ++ch) {
        auto model_owner = std::make_unique<detail::RasterModel>(det.width, pixels, maxval);
        detail::RasterModel &model = *model_owner;
        detail::ResidualCoder coder(maxcat);
        const int *plane = planes.data() + (size_t)ch * pixels;
        int xpos = 0;
        int ypos = 0;
        for (uint32_t pos = 0; pos < pixels; ++pos) {
            auto prep = model.prepare_xy(pos, xpos, ypos);
            int pred = model.predict(prep);
            int actual = plane[pos];
            int err = actual - pred;
            detail::ContextInfo ci = detail::context_info(model, xpos, ypos, pos, pred);
            coder.encode(enc, err, ci.eb, ci.ib, ci.cw, ci.cn, ci.sw, ci.sn);
            model.update(prep, actual, err);
            model.finish_pixel(pos, actual, err);
            if (++xpos == (int)det.width) {
                xpos = 0;
                ++ypos;
            }
        }
    }
    for (uint32_t i = 0; i < trailing; ++i) bytes.encode(enc, in[len - trailing + i]);
    enc.finish();
    return true;
}

inline bool decompress_raster_multi(const uint8_t *in, size_t in_len, size_t &pos,
                                    uint8_t *out, uint32_t raw_len) {
    if (pos + 4 > in_len) return false;
    uint8_t bpp = in[pos++];
    bool big_endian = in[pos++] != 0;
    uint8_t channels = in[pos++];
    uint8_t channel_phase = in[pos++];
    uint32_t width = 0, base = 0, maxval = 0;
    if (!detail::read_uleb(in, in_len, pos, width)) return false;
    if (!detail::read_uleb(in, in_len, pos, base)) return false;
    if (!detail::read_uleb(in, in_len, pos, maxval)) return false;
    if ((bpp != 1 && bpp != 2) || (channels != 3 && channels != 4) ||
        channel_phase >= channels || !width || base > raw_len) return false;
    const uint32_t stride = (uint32_t)channels * bpp;
    uint32_t avail = raw_len - base;
    uint32_t pixels = avail / stride;
    uint32_t trailing = avail % stride;
    if (width > pixels / 4) return false;
    const uint32_t format_limit = bpp == 2 ? 131070u : 510u;
    if (!maxval || maxval > format_limit) return false;

    detail::RangeDecoder dec(in + pos, in_len - pos);
    detail::ByteTreeCoder bytes;
    for (uint32_t i = 0; i < base; ++i) out[i] = bytes.decode(dec);

    std::vector<int> planes((size_t)channels * pixels, 0);
    const int maxcat = detail::maxcat_for_range(maxval);
    for (uint32_t ch = 0; ch < channels; ++ch) {
        auto model_owner = std::make_unique<detail::RasterModel>(width, pixels, maxval);
        detail::RasterModel &model = *model_owner;
        detail::ResidualCoder coder(maxcat);
        int *plane = planes.data() + (size_t)ch * pixels;
        int xpos = 0;
        int ypos = 0;
        for (uint32_t pi = 0; pi < pixels; ++pi) {
            auto prep = model.prepare_xy(pi, xpos, ypos);
            int pred = model.predict(prep);
            detail::ContextInfo ci = detail::context_info(model, xpos, ypos, pi, pred);
            int err = coder.decode(dec, ci.eb, ci.ib, ci.cw, ci.cn, ci.sw, ci.sn);
            int actual = std::clamp(pred + err, 0, (int)maxval);
            model.update(prep, actual, err);
            model.finish_pixel(pi, actual, err);
            plane[pi] = actual;
            if (++xpos == (int)width) {
                xpos = 0;
                ++ypos;
            }
        }
    }
    for (uint32_t i = 0; i < trailing; ++i) out[raw_len - trailing + i] = bytes.decode(dec);
    if (dec.failed()) return false;

    const int bias = bpp == 2 ? 65535 : 255;
    for (uint32_t i = 0; i < pixels; ++i) {
        int y = planes[(size_t)i];
        int ub = planes[(size_t)pixels + i] - bias;
        int vb = planes[(size_t)2 * pixels + i] - bias;
        int g = y - detail::floor_div4(ub + vb);
        int a = vb + g;
        int c = ub + g;
        int vals[4] = {a, g, c, channels == 4 ? planes[(size_t)3 * pixels + i] : 0};
        for (uint32_t ch = 0; ch < channels; ++ch) {
            int v = vals[ch];
            uint32_t sch = ((uint32_t)ch + channel_phase) % channels;
            size_t off = (size_t)base + (size_t)i * stride + (size_t)sch * bpp;
            uint32_t format_max = bpp == 2 ? 65535u : 255u;
            if (v < 0 || (uint32_t)v > format_max) return false;
            if (bpp == 1) {
                out[off] = (uint8_t)v;
            } else if (big_endian) {
                out[off] = (uint8_t)(v >> 8);
                out[off + 1] = (uint8_t)v;
            } else {
                out[off] = (uint8_t)v;
                out[off + 1] = (uint8_t)(v >> 8);
            }
        }
    }
    return dec.bytes_read() == in_len - pos;
}

inline bool compress_raster(const uint8_t *in, uint32_t len, const Detection &det,
                            std::vector<uint8_t> &payload) {
    if (det.valid && det.channels > 1) return compress_raster_multi(in, len, det, payload);
    if (!det.valid || det.base > len || (det.bpp != 1 && det.bpp != 2)) return false;
    uint32_t avail = len - det.base;
    uint32_t pixels = avail / det.bpp;
    uint32_t trailing = avail % det.bpp;
    if (!det.width || det.width > pixels / 4) return false;
    uint32_t maxval = det.bpp == 2 ? 65535u : 255u;
#if PIPR_R2D_SCAN_MAXVAL
    uint32_t observed_max = 0;
    for (uint32_t i = 0; i < pixels; ++i) {
        size_t off = (size_t)det.base + (size_t)i * det.bpp;
        uint32_t v = det.bpp == 1 ? in[off]
            : det.big_endian ? ((uint32_t)in[off] << 8) | in[off + 1]
            : (uint32_t)in[off] | ((uint32_t)in[off + 1] << 8);
        if (v > observed_max) observed_max = v;
    }
    maxval = std::max(1u, observed_max);
#endif
#if PIPR_R2D_TEST_MAXVAL
    maxval = PIPR_R2D_TEST_MAXVAL;
#endif

    payload.clear();
    payload.reserve(len / 2 + 32);
    payload.push_back(2); // raster2d stream version
    payload.push_back(det.bpp);
    payload.push_back(det.big_endian ? 1 : 0);
    detail::write_uleb(payload, det.width);
    detail::write_uleb(payload, det.base);
    detail::write_uleb(payload, maxval);

    detail::RangeEncoder enc(payload);
    detail::ByteTreeCoder bytes;
    for (uint32_t i = 0; i < det.base; ++i) bytes.encode(enc, in[i]);

    auto model_owner = std::make_unique<detail::RasterModel>(det.width, pixels, maxval);
    detail::RasterModel &model = *model_owner;
    detail::ResidualCoder coder(det.bpp == 2 ? 15 : 7);
    auto sample = [&](uint32_t i) -> int {
        size_t off = (size_t)det.base + (size_t)i * det.bpp;
        if (det.bpp == 1) return in[off];
        if (det.big_endian) return ((int)in[off] << 8) | in[off + 1];
        return (int)in[off] | ((int)in[off + 1] << 8);
    };

    int xpos = 0;
    int ypos = 0;
    for (uint32_t pos = 0; pos < pixels; ++pos) {
        auto prep = model.prepare_xy(pos, xpos, ypos);
        int pred = model.predict(prep);
        int actual = sample(pos);
        int err = actual - pred;
        detail::ContextInfo ci = detail::context_info(model, xpos, ypos, pos, pred);
        coder.encode(enc, err, ci.eb, ci.ib, ci.cw, ci.cn, ci.sw, ci.sn);
        model.update(prep, actual, err);
        model.finish_pixel(pos, actual, err);
        if (++xpos == (int)det.width) {
            xpos = 0;
            ++ypos;
        }
    }
    for (uint32_t i = 0; i < trailing; ++i) bytes.encode(enc, in[len - trailing + i]);
    enc.finish();
    return true;
}

inline bool decompress_raster(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (!in || !out || in_len < 8) return false;
    size_t pos = 0;
    const uint8_t version = in[pos++];
    if (version != 2 && version != 3) return false;
    if (version == 3) return decompress_raster_multi(in, in_len, pos, out, raw_len);
    if (pos + 2 > in_len) return false;
    uint8_t bpp = in[pos++];
    bool big_endian = in[pos++] != 0;
    uint32_t width = 0, base = 0, stored_maxval = 0;
    if (!detail::read_uleb(in, in_len, pos, width)) return false;
    if (!detail::read_uleb(in, in_len, pos, base)) return false;
    if (!detail::read_uleb(in, in_len, pos, stored_maxval)) return false;
    if ((bpp != 1 && bpp != 2) || !width || base > raw_len) return false;
    uint32_t avail = raw_len - base;
    uint32_t pixels = avail / bpp;
    uint32_t trailing = avail % bpp;
    if (width > pixels / 4) return false;
    const uint32_t format_maxval = bpp == 2 ? 65535u : 255u;
    if (!stored_maxval || stored_maxval > format_maxval) return false;
    uint32_t maxval = stored_maxval;
#if PIPR_R2D_TEST_MAXVAL
    maxval = PIPR_R2D_TEST_MAXVAL;
#endif

    detail::RangeDecoder dec(in + pos, in_len - pos);
    detail::ByteTreeCoder bytes;
    for (uint32_t i = 0; i < base; ++i) out[i] = bytes.decode(dec);

    auto model_owner = std::make_unique<detail::RasterModel>(width, pixels, maxval);
    detail::RasterModel &model = *model_owner;
    detail::ResidualCoder coder(bpp == 2 ? 15 : 7);
    int xpos = 0;
    int ypos = 0;
    for (uint32_t pi = 0; pi < pixels; ++pi) {
        auto prep = model.prepare_xy(pi, xpos, ypos);
        int pred = model.predict(prep);
        detail::ContextInfo ci = detail::context_info(model, xpos, ypos, pi, pred);
        int err = coder.decode(dec, ci.eb, ci.ib, ci.cw, ci.cn, ci.sw, ci.sn);
        int actual = std::clamp(pred + err, 0, (int)maxval);
        model.update(prep, actual, err);
        model.finish_pixel(pi, actual, err);
        if (++xpos == (int)width) {
            xpos = 0;
            ++ypos;
        }
        size_t off = (size_t)base + (size_t)pi * bpp;
        if (bpp == 1) {
            out[off] = (uint8_t)actual;
        } else if (big_endian) {
            out[off] = (uint8_t)(actual >> 8);
            out[off + 1] = (uint8_t)actual;
        } else {
            out[off] = (uint8_t)actual;
            out[off + 1] = (uint8_t)(actual >> 8);
        }
    }
    for (uint32_t i = 0; i < trailing; ++i) out[raw_len - trailing + i] = bytes.decode(dec);
    return !dec.failed() && dec.bytes_read() == in_len - pos;
}

} // namespace pipr_raster2d
