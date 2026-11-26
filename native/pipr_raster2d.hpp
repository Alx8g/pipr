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
#define PIPR_R2D_HORIZON 512
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pipr_raster2d {

struct Detection {
    bool valid = false;
    uint8_t bpp = 0;       // bytes per pixel: 1 or 2
    bool big_endian = false;
    uint8_t byte_phase = 0; // byte alignment of the detector sample lattice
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
public:
    inline bool failed() const noexcept { return failed_; }
    inline size_t bytes_read() const noexcept { return pos_; }

private:
    inline uint8_t read_byte() {
        if (pos_ < len_) return data_[pos_++];
        ++overread_;
        if (overread_ > 8) failed_ = true;
        return 0;
    }
    const uint8_t *data_;
    size_t len_;
    size_t pos_ = 0;
    size_t overread_ = 0;
    bool failed_ = false;
    uint32_t x1_ = 0;
    uint32_t x2_ = 0xffffffffu;
    uint32_t x_ = 0;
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

class RasterModel {
public:
    RasterModel(uint32_t width, uint32_t pixels, uint32_t maxval)
        : width_(width), count_(pixels), rows_((pixels + width - 1) / width), maxval_(maxval),
          pix_(pixels, 0), err_(pixels, 0) {
        for (auto &f : filters_) f.w[0] = 1.0;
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
        int context = 0;
        int bias_context = 0;
        bool bias_flip = false;
        int prediction = 0;
        int base_prediction = 0;
        int bias = 0;
        std::array<int, 20> f{};
    };

    inline Prep prepare(uint32_t pos) {
        Prep p;
        pos_ = pos;
        int x = (int)(pos % width_);
        int y = (int)(pos / width_);
        int cur = (int)pos;
        p.x = x;
        p.y = y;
        auto nb = [&](int dx, int dy) { return neighbor(x, y, dx, dy, cur); };
        int W = nb(-1, 0), N = nb(0, -1), NW = nb(-1, -1), NE = nb(1, -1);
        int WW = nb(-2, 0), NN = nb(0, -2), NWW = nb(-2, -1), NNE = nb(2, -1);
        int NNW = nb(-1, -2), NNE2 = nb(1, -2), NNN = nb(0, -3), WWW = nb(-3, 0);
        int NW2 = nb(-2, -2);
        p.W = W;
        int med = median3(W, N, NW);
        int gap = W + N - NW;
        int calic = ((W + N) / 2) + ((NE - NW) / 4);
        int plane = (2 * W + 2 * N - WW - NN) / 2;
        p.f = {
            N - W, NW - W, NE - W, WW - W, NN - W, NWW - W,
            NNE - W, NNW - W, NNE2 - W, NNN - W, WWW - W, NW2 - W,
            med - W, gap - W, calic - W, plane - W,
            nb(-4, 0) - W, nb(0, -4) - W, nb(3, -1) - W, nb(-3, -1) - W
        };

        int NNEAR = nb(2, -1);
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
        return p;
    }

    inline int predict(Prep &p) {
        Filter &f = filters_[(size_t)p.context];
        double v = (double)p.W;
        for (size_t i = 0; i < p.f.size(); ++i) v += f.w[i] * p.f[i];
        int base = (int)std::lrint(v);
        p.base_prediction = base;
#if PIPR_R2D_USE_BIAS
        int bias = bias_[(size_t)p.bias_context].c;
        if (p.bias_flip) bias = -bias;
#else
        int bias = 0;
#endif
        p.bias = bias;
        long long clipped = (long long)base + bias;
        p.prediction = (int)std::clamp<long long>(clipped, 0, maxval_);
        return p.prediction;
    }

    inline void update(const Prep &p, int actual, int err) {
        Filter &f = filters_[(size_t)p.context];
        double den = 1024.0;
        for (int v : p.f) den += (double)v * v;
        constexpr double mu = 0.03;
        for (size_t i = 0; i < p.f.size(); ++i) {
            f.w[i] = std::clamp(f.w[i] + mu * err * p.f[i] / den, -8.0, 8.0);
        }
#if PIPR_R2D_USE_BIAS
        int berr = actual - p.base_prediction;
        if (p.bias_flip) berr = -berr;
        bias_[(size_t)p.bias_context].update(berr);
#else
        (void)actual;
#endif
    }

    inline void finish_pixel(uint32_t pos, int value, int err) {
        if ((uint32_t)value > max_seen_) max_seen_ = (uint32_t)value;
        pix_[pos] = value;
        err_[pos] = (int16_t)std::clamp(err, -32768, 32767);
    }

    inline uint32_t max_seen() const { return max_seen_; }

    inline int error_at(int x, int y, uint32_t cur) const {
        if (x < 0 || y < 0 || x >= (int)width_) return 0;
        int64_t idx = (int64_t)y * width_ + x;
        if (idx < 0 || idx >= (int64_t)cur) return 0;
        return err_[(size_t)idx];
    }

private:
    struct Filter {
        std::array<double, 20> w{};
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
    std::array<Filter, 80> filters_{};
#else
    std::array<Filter, 20> filters_{};
#endif
    std::array<CalicBias, 343> bias_{};
};

class ResidualCoder {
public:
    explicit ResidualCoder(int maxcat) : maxcat_(maxcat) {
        zero_.assign(32 * 4 * 4, BinModel(PIPR_R2D_HORIZON));
        sign_.assign(32 * 4 * 4, BinModel(PIPR_R2D_HORIZON));
        cat_.assign(32 * (1 << PIPR_R2D_IBITS) * 16, BinModel(PIPR_R2D_HORIZON));
        mant_.assign(32 * (1 << PIPR_R2D_IBITS) * 16 * 3, BinModel(PIPR_R2D_HORIZON));
    }

    inline void encode(RangeEncoder &enc, int err, int eb, int ib, int cw, int cn, int sw, int sn) {
        int zctx = (eb * 4 + cw) * 4 + cn;
        bool zero = err == 0;
        BinModel &zm = zero_[(size_t)zctx];
        enc.encode(zero, zm.p16());
        zm.update(zero);
        if (zero) return;

        int sbit = err < 0;
        int sctx = ((eb * 4 + (sw + 1)) * 4 + (sn + 1));
        BinModel &sm = sign_[(size_t)sctx];
        enc.encode(sbit, sm.p16());
        sm.update(sbit);

        int mag = sbit ? -err : err;
        int cat = cat_of(mag);
        for (int k = 0; k < cat && k < maxcat_; ++k) {
            int ctx = (eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + k;
            BinModel &m = cat_[(size_t)ctx];
            enc.encode(0, m.p16());
            m.update(0);
        }
        if (cat < maxcat_) {
            int ctx = (eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + cat;
            BinModel &m = cat_[(size_t)ctx];
            enc.encode(1, m.p16());
            m.update(1);
        }

        for (int pos = 0; pos < 3 && pos < cat; ++pos) {
            int j = cat - 1 - pos;
            int bit = (mag >> j) & 1;
            int mctx = ((eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + cat) * 3 + pos;
            BinModel &m = mant_[(size_t)mctx];
            enc.encode(bit, m.p16());
            m.update(bit);
        }
        for (int j = cat - 4; j >= 0; --j) enc.encode((mag >> j) & 1, 32768);
    }

    inline int decode(RangeDecoder &dec, int eb, int ib, int cw, int cn, int sw, int sn) {
        int zctx = (eb * 4 + cw) * 4 + cn;
        BinModel &zm = zero_[(size_t)zctx];
        int zero = dec.decode(zm.p16());
        zm.update(zero);
        if (zero) return 0;

        int sctx = ((eb * 4 + (sw + 1)) * 4 + (sn + 1));
        BinModel &sm = sign_[(size_t)sctx];
        int sbit = dec.decode(sm.p16());
        sm.update(sbit);

        int cat = maxcat_;
        for (int k = 0; k < maxcat_; ++k) {
            int ctx = (eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + k;
            BinModel &m = cat_[(size_t)ctx];
            int term = dec.decode(m.p16());
            m.update(term);
            if (term) { cat = k; break; }
        }
        int mag = 1 << cat;
        for (int pos = 0; pos < 3 && pos < cat; ++pos) {
            int j = cat - 1 - pos;
            int mctx = ((eb * (1 << PIPR_R2D_IBITS) + ib) * 16 + cat) * 3 + pos;
            BinModel &m = mant_[(size_t)mctx];
            int bit = dec.decode(m.p16());
            m.update(bit);
            if (bit) mag |= 1 << j;
        }
        for (int j = cat - 4; j >= 0; --j) {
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
    int ew = model.error_at(x - 1, y, cur);
    int en = model.error_at(x, y - 1, cur);
    int enw = model.error_at(x - 1, y - 1, cur);
    int ene = model.error_at(x + 1, y - 1, cur);
    int eww = model.error_at(x - 2, y, cur);
    int enn = model.error_at(x, y - 2, cur);
    int energy = (2 * std::abs(ew) + 2 * std::abs(en) + std::abs(enw) +
                  std::abs(ene) + std::abs(eww) + std::abs(enn) + 3) / 7;
    ContextInfo ci;
    ci.eb = energy_bin32(energy);
    ci.cw = qcat4(std::abs(ew));
    ci.cn = qcat4(std::abs(en));
    ci.sw = (ew > 0) - (ew < 0);
    ci.sn = (en > 0) - (en < 0);
    uint32_t scale = model.max_seen() + 1;
    ci.ib = (int)std::min<uint32_t>((1u << PIPR_R2D_IBITS) - 1, ((uint32_t)std::max(pred, 0) << PIPR_R2D_IBITS) / scale);
    return ci;
}

struct GeometryScore {
    uint32_t width = 0;
    double score = 1.0;
    double mean = 0.0;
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

} // namespace detail

inline Detection detect_raster(const uint8_t *in, uint32_t len) {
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
            detail::GeometryScore gs = detail::scan_widths(get, n, 32, maxw);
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

    bool harmonic16 = gs16.width && gs8.width && gs8.width + 4 >= 2 * gs16.width && gs8.width <= 2 * gs16.width + 4 && gs16.score < 0.96;
    bool use16 = gs16.width && gs16.score < 0.94 && (harmonic16 || gs16.score <= gs8.score + 0.015);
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
    uint64_t bytes_per_row = (uint64_t)out.width * out.bpp;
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

inline bool compress_raster(const uint8_t *in, uint32_t len, const Detection &det,
                            std::vector<uint8_t> &payload) {
    if (!det.valid || det.base > len || (det.bpp != 1 && det.bpp != 2)) return false;
    uint32_t avail = len - det.base;
    uint32_t pixels = avail / det.bpp;
    uint32_t trailing = avail % det.bpp;
    if (!det.width || pixels < det.width * 4) return false;
    uint32_t maxval = det.bpp == 2 ? 65535u : 255u;

    payload.clear();
    payload.reserve(len / 2 + 32);
    payload.push_back(1); // raster2d stream version
    payload.push_back(det.bpp);
    payload.push_back(det.big_endian ? 1 : 0);
    detail::write_uleb(payload, det.width);
    detail::write_uleb(payload, det.base);

    detail::RangeEncoder enc(payload);
    detail::ByteTreeCoder bytes;
    for (uint32_t i = 0; i < det.base; ++i) bytes.encode(enc, in[i]);

    detail::RasterModel model(det.width, pixels, maxval);
    detail::ResidualCoder coder(det.bpp == 2 ? 15 : 7);
    auto sample = [&](uint32_t i) -> int {
        size_t off = (size_t)det.base + (size_t)i * det.bpp;
        if (det.bpp == 1) return in[off];
        if (det.big_endian) return ((int)in[off] << 8) | in[off + 1];
        return (int)in[off] | ((int)in[off + 1] << 8);
    };

    for (uint32_t pos = 0; pos < pixels; ++pos) {
        auto prep = model.prepare(pos);
        int pred = model.predict(prep);
        int actual = sample(pos);
        int err = actual - pred;
        int x = (int)(pos % det.width);
        int y = (int)(pos / det.width);
        detail::ContextInfo ci = detail::context_info(model, x, y, pos, pred);
        coder.encode(enc, err, ci.eb, ci.ib, ci.cw, ci.cn, ci.sw, ci.sn);
        model.update(prep, actual, err);
        model.finish_pixel(pos, actual, err);
    }
    for (uint32_t i = 0; i < trailing; ++i) bytes.encode(enc, in[len - trailing + i]);
    enc.finish();
    return true;
}

inline bool decompress_raster(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (!in || !out || in_len < 8) return false;
    size_t pos = 0;
    if (in[pos++] != 1) return false;
    if (pos + 2 > in_len) return false;
    uint8_t bpp = in[pos++];
    bool big_endian = in[pos++] != 0;
    uint32_t width = 0, base = 0;
    if (!detail::read_uleb(in, in_len, pos, width)) return false;
    if (!detail::read_uleb(in, in_len, pos, base)) return false;
    if ((bpp != 1 && bpp != 2) || !width || base > raw_len) return false;
    uint32_t avail = raw_len - base;
    uint32_t pixels = avail / bpp;
    uint32_t trailing = avail % bpp;
    if (pixels < width * 4) return false;
    uint32_t maxval = bpp == 2 ? 65535u : 255u;

    detail::RangeDecoder dec(in + pos, in_len - pos);
    detail::ByteTreeCoder bytes;
    for (uint32_t i = 0; i < base; ++i) out[i] = bytes.decode(dec);

    detail::RasterModel model(width, pixels, maxval);
    detail::ResidualCoder coder(bpp == 2 ? 15 : 7);
    for (uint32_t pi = 0; pi < pixels; ++pi) {
        auto prep = model.prepare(pi);
        int pred = model.predict(prep);
        int x = (int)(pi % width);
        int y = (int)(pi / width);
        detail::ContextInfo ci = detail::context_info(model, x, y, pi, pred);
        int err = coder.decode(dec, ci.eb, ci.ib, ci.cw, ci.cn, ci.sw, ci.sn);
        int actual = std::clamp(pred + err, 0, (int)maxval);
        model.update(prep, actual, err);
        model.finish_pixel(pi, actual, err);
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
