// Generalized scientific fixed-record reversible transform.
//
// This header is deliberately independent of the fusion CM implementation.  It
// performs statistical record/field discovery, emits a compact transformed byte
// stream, parses/writes a self-describing transform header, and exactly inverts
// the transform without knowing anything about file names or corpus-specific
// layouts.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace pipr_fusion::qrecord {

static constexpr unsigned MIN_STRIDE = 8;
static constexpr unsigned MAX_STRIDE = 128;
static constexpr unsigned MAX_FIELDS = 12;
static constexpr size_t MIN_ROWS = 192;
static constexpr size_t SAMPLE_ROWS = 8192;
static constexpr uint8_t PAYLOAD_TAG0 = 'Q';
static constexpr uint8_t PAYLOAD_TAG1 = 'R';
static constexpr uint8_t PAYLOAD_VERSION = 1;

enum class FieldType : uint8_t {
    F64LE = 0,
    F64BE = 1,
    F32LE = 2,
    F32BE = 3,
    I32LE = 4,
    I32BE = 5,
    I16LE = 6,
    I16BE = 7,
    U8 = 8,
};

enum class ValueCoding : uint8_t {
    Direct = 0,
    Delta = 1,
    Delta2 = 2,
};

struct FieldDesc {
    uint32_t col = 0;
    FieldType type = FieldType::U8;
    ValueCoding coding = ValueCoding::Direct;
    uint8_t pred_mode = 0;
    double unit = 0.0;
    double origin = 0.0;
};

struct Detected {
    uint32_t stride = 0;
    uint32_t base = 0;
    double score = 0.0;
    std::vector<FieldDesc> fields;
};

struct PayloadInfo {
    uint32_t stride = 0;
    uint32_t base = 0;
    uint32_t xfm_len = 0;
    std::vector<FieldDesc> fields;
    size_t header_len = 0;
};

inline unsigned field_width(FieldType t) noexcept {
    switch (t) {
        case FieldType::F64LE:
        case FieldType::F64BE: return 8;
        case FieldType::F32LE:
        case FieldType::F32BE:
        case FieldType::I32LE:
        case FieldType::I32BE: return 4;
        case FieldType::I16LE:
        case FieldType::I16BE: return 2;
        case FieldType::U8: return 1;
    }
    return 0;
}

inline bool is_float_type(FieldType t) noexcept {
    return t == FieldType::F64LE || t == FieldType::F64BE ||
           t == FieldType::F32LE || t == FieldType::F32BE;
}

inline bool is_be_type(FieldType t) noexcept {
    return t == FieldType::F64BE || t == FieldType::F32BE ||
           t == FieldType::I32BE || t == FieldType::I16BE;
}

inline uint64_t load_uint(const uint8_t *p, unsigned width, bool be) noexcept {
    uint64_t v = 0;
    if (be) {
        for (unsigned i = 0; i < width; ++i) v = (v << 8) | p[i];
    } else {
        for (unsigned i = 0; i < width; ++i) v |= (uint64_t)p[i] << (8 * i);
    }
    return v;
}

inline void store_uint(uint8_t *p, uint64_t v, unsigned width, bool be) noexcept {
    if (be) {
        for (unsigned i = 0; i < width; ++i) {
            const unsigned shift = 8 * (width - 1 - i);
            p[i] = (uint8_t)(v >> shift);
        }
    } else {
        for (unsigned i = 0; i < width; ++i) p[i] = (uint8_t)(v >> (8 * i));
    }
}

inline double bits_to_double(uint64_t bits) noexcept {
    return std::bit_cast<double>(bits);
}

inline uint64_t double_to_bits(double x) noexcept {
    return std::bit_cast<uint64_t>(x);
}

inline float bits_to_float(uint32_t bits) noexcept {
    return std::bit_cast<float>(bits);
}

inline uint32_t float_to_bits(float x) noexcept {
    return std::bit_cast<uint32_t>(x);
}

inline double field_to_double(uint64_t bits, FieldType t) noexcept {
    if (field_width(t) == 8) return bits_to_double(bits);
    return (double)bits_to_float((uint32_t)bits);
}

inline uint64_t double_to_field_bits(double x, FieldType t) noexcept {
    if (field_width(t) == 8) return double_to_bits(x);
    return (uint64_t)float_to_bits((float)x);
}

inline uint64_t ordered_float_key(uint64_t bits, unsigned width) noexcept {
    if (width == 8) {
        const uint64_t sign = 1ULL << 63;
        return (bits & sign) ? ~bits : (bits | sign);
    }
    const uint32_t b = (uint32_t)bits;
    const uint32_t sign = 1u << 31;
    return (b & sign) ? (uint64_t)(~b) : (uint64_t)(b | sign);
}

inline uint64_t ordered_float_bits(uint64_t key, unsigned width) noexcept {
    if (width == 8) {
        const uint64_t sign = 1ULL << 63;
        return (key & sign) ? (key & ~sign) : ~key;
    }
    const uint32_t k = (uint32_t)key;
    const uint32_t sign = 1u << 31;
    return (uint64_t)((k & sign) ? (k & ~sign) : ~k);
}

inline uint64_t int_bits_to_u64(uint64_t bits, FieldType t) noexcept {
    const unsigned width = field_width(t);
    if (width == 1) return bits & 0xffu;
    if (width == 2) {
        uint16_t v = (uint16_t)bits;
        return std::bit_cast<uint64_t>((int64_t)(int16_t)v);
    }
    if (width == 4 && !is_float_type(t)) {
        uint32_t v = (uint32_t)bits;
        return std::bit_cast<uint64_t>((int64_t)(int32_t)v);
    }
    return bits;
}

inline void write_uv(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 128) {
        out.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

inline bool read_uv(const uint8_t *&p, const uint8_t *end, uint64_t &v) noexcept {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0;; ++i) {
        if (p >= end || i == 10) return false;
        const uint8_t x = *p++;
        if (i == 9 && x > 1) return false;
        v |= (uint64_t)(x & 0x7f) << shift;
        if ((x & 0x80) == 0) return true;
        shift += 7;
    }
}

inline void write_zz(std::vector<uint8_t> &out, int64_t x) {
    const uint64_t ux = std::bit_cast<uint64_t>(x);
    write_uv(out, (ux << 1) ^ (0ULL - (ux >> 63)));
}

inline bool read_zz(const uint8_t *&p, const uint8_t *end, int64_t &x) noexcept {
    uint64_t z = 0;
    if (!read_uv(p, end, z)) return false;
    const uint64_t ux = (z >> 1) ^ (0ULL - (z & 1));
    x = std::bit_cast<int64_t>(ux);
    return true;
}

inline unsigned zz_size(int64_t x) noexcept {
    const uint64_t ux = std::bit_cast<uint64_t>(x);
    uint64_t v = (ux << 1) ^ (0ULL - (ux >> 63));
    unsigned n = 1;
    while (v >= 128) {
        v >>= 7;
        ++n;
    }
    return n;
}

inline void append_u64le(std::vector<uint8_t> &out, uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) out.push_back((uint8_t)(v >> (8 * i)));
}

inline bool read_u64le(const uint8_t *&p, const uint8_t *end, uint64_t &v) noexcept {
    if ((size_t)(end - p) < 8) return false;
    v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= (uint64_t)*p++ << (8 * i);
    return true;
}

inline double predict_quantized(int64_t idx, double unit, double origin,
                                FieldType type, uint8_t pred_mode) noexcept {
    if (field_width(type) == 8) return origin + (double)idx * unit;
    if (pred_mode == 1) {
        const float fi = (float)idx;
        const float fu = (float)unit;
        const float fo = (float)origin;
        const float prod = fi * fu;
        return (double)(fo + prod);
    }
    if (pred_mode == 2) {
        const double fi = (double)(float)idx;
        const double fu = (double)(float)unit;
        const double fo = (double)(float)origin;
        return (double)(float)(fo + fi * fu);
    }
    return (double)(float)(origin + (double)idx * unit);
}

inline bool quantized_index(double x, double unit, double origin, int64_t &idx) noexcept {
    if (!(unit > 0.0) || !std::isfinite(unit) || !std::isfinite(x)) return false;
    const double z = (x - origin) / unit;
    if (!std::isfinite(z) || z > 4.503599627370496e15 || z < -4.503599627370496e15) return false;
    const double r = std::floor(z + 0.5);
    if (r > 4.503599627370496e15 || r < -4.503599627370496e15) return false;
    idx = (int64_t)r;
    return true;
}

struct SeriesChoice {
    ValueCoding coding = ValueCoding::Direct;
    uint64_t cost = 0;
    uint64_t direct_cost = 0;
    uint64_t delta_cost = 0;
    uint64_t delta2_cost = 0;
};

inline uint64_t coded_series_value(const std::vector<uint64_t> &v, size_t i, ValueCoding coding) noexcept {
    if (coding == ValueCoding::Direct || i == 0) return v[i];
    if (coding == ValueCoding::Delta || i == 1) return v[i] - v[i - 1];
    return v[i] - 2 * v[i - 1] + v[i - 2];
}

inline SeriesChoice choose_series_coding(const std::vector<uint64_t> &v) {
    SeriesChoice c;
    if (v.empty()) return c;
    uint64_t monotone = 0;
    for (size_t i = 1; i < v.size(); ++i) monotone += v[i] >= v[i - 1];
    const bool mostly_monotone = monotone * 20 >= (v.size() - 1) * 17;
    for (size_t i = 0; i < v.size(); ++i) {
        c.direct_cost += zz_size(std::bit_cast<int64_t>(coded_series_value(v, i, ValueCoding::Direct)));
        c.delta_cost += zz_size(std::bit_cast<int64_t>(coded_series_value(v, i, ValueCoding::Delta)));
        c.delta2_cost += zz_size(std::bit_cast<int64_t>(coded_series_value(v, i, ValueCoding::Delta2)));
    }
    c.coding = ValueCoding::Direct;
    c.cost = c.direct_cost;
    const bool use_delta = c.delta_cost * 5 < c.direct_cost * 4 ||
                           (mostly_monotone && c.delta_cost * 20 < c.direct_cost * 19);
    if (use_delta) {
        c.coding = ValueCoding::Delta;
        c.cost = c.delta_cost;
    }
    if (c.delta2_cost * 5 < c.cost * 4) {
        c.coding = ValueCoding::Delta2;
        c.cost = c.delta2_cost;
    }
    return c;
}

inline size_t skip_limit(unsigned stride, size_t rows) noexcept {
    if (rows <= MIN_ROWS) return 0;
    const size_t header_rows = 512 / stride + 2;
    return std::min(header_rows, rows - MIN_ROWS);
}

struct Candidate {
    FieldDesc desc;
    uint32_t base = 0;
    double benefit = 0.0;
    uint64_t est_cost = 0;
};

static bool analyze_quantized_at(const uint8_t *in, size_t len, unsigned stride,
                                 unsigned base, unsigned col, FieldType type,
                                 Candidate &out, size_t sample_rows = SAMPLE_ROWS) {
    const unsigned width = field_width(type);
    const bool be = is_be_type(type);
    if (base >= len || col + width > stride) return false;
    const size_t rows_all = (len - base) / stride;
    if (rows_all < MIN_ROWS) return false;
    const size_t rows = std::min(rows_all, sample_rows);
    const size_t pre_rows = std::min<size_t>(rows, 8);
    size_t pre_valid = 0;
    for (size_t r = 0; r < pre_rows; ++r) {
        const uint8_t *p = in + base + r * stride + col;
        const double x = field_to_double(load_uint(p, width, be), type);
        pre_valid += std::isfinite(x) && std::isnormal(x) && x != 0.0;
    }
    if (pre_valid * 2 < pre_rows) return false;
    const double first_x = field_to_double(load_uint(in + base + col, width, be), type);
    if (!std::isfinite(first_x) || !std::isnormal(first_x) || first_x == 0.0) return false;
    std::vector<double> vals;
    std::vector<uint64_t> bits;
    vals.reserve(rows);
    bits.reserve(rows);
    size_t finite_count = 0;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *p = in + base + r * stride + col;
        const uint64_t b = load_uint(p, width, be);
        const double x = field_to_double(b, type);
        bits.push_back(b);
        vals.push_back(x);
        finite_count += std::isfinite(x);
    }
    if (finite_count * 20 < rows * 19 || finite_count < 128) return false;

    std::vector<double> finite_vals;
    finite_vals.reserve(finite_count);
    for (double x : vals) if (std::isfinite(x)) finite_vals.push_back(x);
    std::vector<double> uv = finite_vals;
    std::sort(uv.begin(), uv.end());
    uv.erase(std::unique(uv.begin(), uv.end()), uv.end());
    if (uv.size() < 32) return false;

    double unit = 0.0;
    double origin = 0.0;
    bool constant = uv.size() < 8;
    if (constant) {
        unit = std::fabs(uv.back());
        if (!(unit > 0.0) || !std::isfinite(unit)) unit = 1.0;
    } else {
        std::vector<double> diffs;
        diffs.reserve(uv.size());
        for (size_t i = 1; i < uv.size(); ++i) {
            const double d = uv[i] - uv[i - 1];
            if (d > 0.0 && std::isfinite(d)) diffs.push_back(d);
        }
        if (diffs.size() < 24) return false;
        const double mn = *std::min_element(diffs.begin(), diffs.end());
        if (!(mn > 0.0) || !std::isfinite(mn)) return false;
        const double rel_tol = width == 8 ? 3e-5 : 3e-3;
        const size_t quorum = (diffs.size() * 49 + 49) / 50; // 98% inlier quorum

        // The shortest observed spacing can be a multiple of the true grid when
        // adjacent grid points are absent from a finite sample.  Test small
        // divisors and keep the largest grid unit (the first divisor) that
        // explains 98% of spacings as integers.  This is a data-driven gcd
        // approximation, not a corpus-specific step constant.
        double unit0 = 0.0;
        long double best_dsum = 0.0;
        long double best_ksum = 0.0;
        for (unsigned divisor = 1; divisor <= 64; ++divisor) {
            const double trial = mn / (double)divisor;
            size_t valid = 0;
            long double dsum = 0.0;
            long double ksum = 0.0;
            for (double d : diffs) {
                const double ratio = d / trial;
                const double kd = std::floor(ratio + 0.5);
                if (kd < 1.0 || kd > 1000000000.0) continue;
                const double err = kd != 0.0 ? std::fabs(ratio / kd - 1.0) : 1.0;
                if (err <= rel_tol) {
                    ++valid;
                    dsum += d;
                    ksum += kd;
                }
            }
            if (valid >= quorum && ksum > 0.0) {
                unit0 = (double)(dsum / ksum);
                best_dsum = dsum;
                best_ksum = ksum;
                break;
            }
        }
        (void)best_dsum;
        (void)best_ksum;
        if (!(unit0 > 0.0) || !std::isfinite(unit0)) return false;
        unit = unit0;

        // Estimate a constant grid phase from the median wrapped fractional
        // index.  Quantization noise is symmetric for a zero-origin grid, so a
        // tiny phase is deliberately snapped to zero instead of being allowed
        // to shift every prediction by several mantissa ulps.
        std::vector<double> fracs;
        fracs.reserve(finite_vals.size());
        for (double x : finite_vals) {
            int64_t k = 0;
            if (!quantized_index(x, unit, 0.0, k)) continue;
            const double z = x / unit;
            double frac = z - std::floor(z + 0.5);
            if (frac <= -0.5) frac += 1.0;
            else if (frac > 0.5) frac -= 1.0;
            fracs.push_back(frac);
        }
        if (!fracs.empty()) {
            std::sort(fracs.begin(), fracs.end());
            const double med = fracs[fracs.size() / 2];
            const double snap = width == 8 ? 2e-5 : 5e-4;
            origin = std::fabs(med) >= snap ? med * unit : 0.0;
        }
    }

    const double qtol = width == 8 ? 4e-5 : 3e-3;
    std::vector<uint64_t> indexes;
    indexes.reserve(rows);
    size_t qvalid = 0;
    for (size_t r = 0; r < rows; ++r) {
        int64_t idx = 0;
        const bool ok = quantized_index(vals[r], unit, origin, idx);
        if (ok) {
            const double z = (vals[r] - origin) / unit;
            if (std::fabs(z - std::floor(z + 0.5)) <= qtol) ++qvalid;
        }
        indexes.push_back(std::bit_cast<uint64_t>(idx));
    }
    if (qvalid * 20 < rows * 19) return false;

    const SeriesChoice sc = choose_series_coding(indexes);
    uint64_t best_residual_cost = UINT64_MAX;
    uint64_t best_residual_bits = UINT64_MAX;
    uint8_t best_pred = 0;
    const unsigned pred_modes = width == 4 ? 3 : 1;
    for (uint8_t mode = 0; mode < pred_modes; ++mode) {
        uint64_t rcost = 0;
        uint64_t rbits = 0;
        for (size_t r = 0; r < rows; ++r) {
            const int64_t idx = std::bit_cast<int64_t>(indexes[r]);
            const double pred = predict_quantized(idx, unit, origin, type, mode);
            const uint64_t pred_bits = double_to_field_bits(pred, type);
            const uint64_t mask = width == 8 ? UINT64_MAX : ((1ULL << (width * 8)) - 1);
            uint64_t diff = (bits[r] - pred_bits) & mask;
            if (width < 8 && (diff & (1ULL << (width * 8 - 1)))) diff |= ~mask;
            const int64_t sdiff = std::bit_cast<int64_t>(diff);
            rcost += zz_size(sdiff);
            const uint64_t ux = std::bit_cast<uint64_t>(sdiff);
            const uint64_t zz = (ux << 1) ^ (0ULL - (ux >> 63));
            rbits += 64 - (unsigned)std::countl_zero(zz);
        }
        if (rcost < best_residual_cost ||
            (rcost == best_residual_cost && rbits < best_residual_bits)) {
            best_residual_cost = rcost;
            best_residual_bits = rbits;
            best_pred = mode;
        }
    }

    const uint64_t raw_cost = (uint64_t)width * rows;
    const uint64_t xfm_cost = sc.cost + best_residual_cost;
    if (xfm_cost * 8 >= raw_cost * 7) return false;
    out.desc.col = col;
    out.desc.type = type;
    out.desc.coding = sc.coding;
    out.desc.pred_mode = best_pred;
    out.desc.unit = unit;
    out.desc.origin = origin;
    out.base = base;
    out.benefit = (double)(raw_cost - xfm_cost) / (double)rows;
    out.est_cost = xfm_cost;
    return true;
}

static bool analyze_quantized(const uint8_t *in, size_t len, unsigned stride,
                              unsigned col, FieldType type, Candidate &out) {
    if (col + field_width(type) > stride) return false;
    const size_t rows0 = len / stride;
    const size_t lim = skip_limit(stride, rows0);
    for (size_t skip = 0; skip <= lim; ++skip) {
        const size_t base = skip * stride;
        if (base >= len) break;
        Candidate quick;
        if (analyze_quantized_at(in, len, stride, (unsigned)base, col, type, quick, 512)) {
            if (analyze_quantized_at(in, len, stride, (unsigned)base, col, type, out, SAMPLE_ROWS)) return true;
            out = quick;
            return true;
        }
    }
    return false;
}

static bool analyze_series_at(const uint8_t *in, size_t len, unsigned stride,
                              unsigned base, unsigned col, FieldType type,
                              bool ordered_float, Candidate &out,
                              size_t sample_rows = SAMPLE_ROWS) {
    const unsigned width = field_width(type);
    const bool be = is_be_type(type);
    if (base >= len || col + width > stride) return false;
    const size_t rows_all = (len - base) / stride;
    if (rows_all < MIN_ROWS) return false;
    const size_t rows = std::min(rows_all, sample_rows);
    std::vector<uint64_t> vals;
    vals.reserve(rows);
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *p = in + base + r * stride + col;
        const uint64_t b = load_uint(p, width, be);
        if (ordered_float) vals.push_back(ordered_float_key(b, width));
        else vals.push_back(int_bits_to_u64(b, type));
    }
    const SeriesChoice sc = choose_series_coding(vals);
    const uint64_t raw_cost = (uint64_t)width * rows;
    if (sc.cost * 8 >= raw_cost * 7) return false;
    const double saved_per_row = (double)(raw_cost - sc.cost) / (double)rows;
    const double min_saved = width == 1 ? 0.20 : (width == 2 ? 0.75 : (width == 4 ? 0.90 : 1.25));
    if (saved_per_row < min_saved) return false;
    out.desc.col = col;
    out.desc.type = type;
    out.desc.coding = sc.coding;
    out.desc.pred_mode = 0;
    out.desc.unit = 0.0;
    out.desc.origin = 0.0;
    out.base = base;
    out.benefit = (double)(raw_cost - sc.cost) / (double)rows;
    out.est_cost = sc.cost;
    return true;
}

static bool analyze_series(const uint8_t *in, size_t len, unsigned stride,
                           unsigned col, FieldType type, bool ordered_float,
                           Candidate &out) {
    if (col + field_width(type) > stride) return false;
    const size_t rows0 = len / stride;
    const size_t lim = skip_limit(stride, rows0);
    bool found = false;
    Candidate best;
    for (size_t skip = 0; skip <= lim; ++skip) {
        const size_t base = skip * stride;
        if (base >= len) break;
        Candidate cur;
        if (analyze_series_at(in, len, stride, (unsigned)base, col, type, ordered_float, cur, 1024) &&
            (!found || cur.benefit > best.benefit)) {
            best = cur;
            found = true;
        }
    }
    if (found) out = best;
    return found;
}

static std::vector<Candidate> analyze_stride(const uint8_t *in, size_t len, unsigned stride,
                                             uint32_t &base_out) {
    std::vector<Candidate> quant;
    for (unsigned col = 0; col + 8 <= stride; ++col) {
        Candidate c;
        if (analyze_quantized(in, len, stride, col, FieldType::F64LE, c)) quant.push_back(c);
        if (analyze_quantized(in, len, stride, col, FieldType::F64BE, c)) quant.push_back(c);
    }
    for (unsigned col = 0; col + 4 <= stride; ++col) {
        Candidate c;
        if (analyze_quantized(in, len, stride, col, FieldType::F32LE, c)) quant.push_back(c);
        if (analyze_quantized(in, len, stride, col, FieldType::F32BE, c)) quant.push_back(c);
    }

    bool consumed[MAX_STRIDE] = {};
    std::vector<Candidate> all;
    uint32_t base = 0;
    if (!quant.empty()) {
        double best_base_score = -1.0;
        for (const Candidate &c : quant) {
            double score = 0.0;
            unsigned coverage = 0;
            for (const Candidate &d : quant) {
                if (d.base == c.base) {
                    score += d.benefit;
                    coverage += field_width(d.desc.type);
                }
            }
            score += 0.03125 * (double)coverage;
            if (score > best_base_score) {
                best_base_score = score;
                base = c.base;
            }
        }
        std::vector<Candidate> aligned;
        for (const Candidate &c : quant) if (c.base == base) aligned.push_back(c);
        std::sort(aligned.begin(), aligned.end(), [](const Candidate &a, const Candidate &b) {
            if (a.benefit != b.benefit) return a.benefit > b.benefit;
            return a.desc.col < b.desc.col;
        });
        for (const Candidate &c : aligned) {
            const unsigned width = field_width(c.desc.type);
            bool overlap = false;
            for (unsigned i = 0; i < width; ++i) overlap = overlap || consumed[c.desc.col + i];
            if (overlap) continue;
            for (unsigned i = 0; i < width; ++i) consumed[c.desc.col + i] = true;
            all.push_back(c);
        }
    }

    auto overlaps_consumed = [&](unsigned col, unsigned width) {
        if (col + width > stride) return true;
        for (unsigned i = 0; i < width; ++i) if (consumed[col + i]) return true;
        return false;
    };
    auto add_series_at_base = [&](unsigned col, FieldType type, bool ordered) {
        const unsigned width = field_width(type);
        if (overlaps_consumed(col, width)) return;
        Candidate c;
        if (analyze_series_at(in, len, stride, base, col, type, ordered, c, 1024)) all.push_back(c);
    };

    if (!all.empty()) {
        // Complete only still-unassigned bytes around the quantized fields.  In
        // addition to being much faster than scanning every overlapping numeric
        // interpretation, this avoids weak integer false positives inside an
        // already validated floating-point field.
        for (unsigned col = 0; col + 8 <= stride; ++col) {
            add_series_at_base(col, FieldType::F64LE, true);
            add_series_at_base(col, FieldType::F64BE, true);
        }
        for (unsigned col = 0; col + 4 <= stride; ++col) {
            add_series_at_base(col, FieldType::F32LE, true);
            add_series_at_base(col, FieldType::F32BE, true);
            add_series_at_base(col, FieldType::I32LE, false);
            add_series_at_base(col, FieldType::I32BE, false);
        }
        for (unsigned col = 0; col + 2 <= stride; ++col) {
            add_series_at_base(col, FieldType::I16LE, false);
            add_series_at_base(col, FieldType::I16BE, false);
        }
        base_out = base;
        return all;
    }

    // Pure integer/smooth-float record tables have no quantized-anchor field.
    // Fall back to the fully general skip-scanning series detector in that
    // case, then use the dominant base vote as before.
    std::vector<Candidate> series;
    for (unsigned col = 0; col + 8 <= stride; ++col) {
        Candidate c;
        if (analyze_series(in, len, stride, col, FieldType::F64LE, true, c)) series.push_back(c);
        if (analyze_series(in, len, stride, col, FieldType::F64BE, true, c)) series.push_back(c);
    }
    for (unsigned col = 0; col + 4 <= stride; ++col) {
        Candidate c;
        if (analyze_series(in, len, stride, col, FieldType::F32LE, true, c)) series.push_back(c);
        if (analyze_series(in, len, stride, col, FieldType::F32BE, true, c)) series.push_back(c);
        if (analyze_series(in, len, stride, col, FieldType::I32LE, false, c)) series.push_back(c);
        if (analyze_series(in, len, stride, col, FieldType::I32BE, false, c)) series.push_back(c);
    }
    for (unsigned col = 0; col + 2 <= stride; ++col) {
        Candidate c;
        if (analyze_series(in, len, stride, col, FieldType::I16LE, false, c)) series.push_back(c);
        if (analyze_series(in, len, stride, col, FieldType::I16BE, false, c)) series.push_back(c);
    }
    double best_base_score = -1.0;
    for (const Candidate &c : series) {
        double score = 0.0;
        for (const Candidate &d : series) if (d.base == c.base) score += d.benefit;
        if (score > best_base_score) {
            best_base_score = score;
            base = c.base;
        }
    }
    base_out = base;
    for (const Candidate &c : series) if (c.base == base) all.push_back(c);
    return all;
}

inline Detected detect(const uint8_t *in, size_t len) {
    Detected result;
    if (!in || len < MIN_STRIDE * MIN_ROWS) return result;
    const size_t n = std::min<size_t>(len, 65536);
    if (n < MIN_STRIDE * 8) return result;
    uint32_t hitrate[MAX_STRIDE + 1] = {};
    for (unsigned st = MIN_STRIDE; st <= MAX_STRIDE; ++st) {
        if ((size_t)st * 8 >= n) continue;
        uint64_t hits = 0;
        for (size_t i = st; i < n; ++i) hits += in[i] == in[i - st];
        hitrate[st] = (uint32_t)(hits * 1000000ULL / (n - st));
    }
    struct StrideCand { unsigned st = 0, hits = 0; };
    StrideCand top[4];
    for (unsigned st = MIN_STRIDE; st <= MAX_STRIDE; ++st) {
        const unsigned scaled = hitrate[st];
        if (scaled < 120000) continue;
        bool harmonic = false;
        for (unsigned d = MIN_STRIDE; d < st; ++d) {
            if (st % d == 0 && hitrate[d] >= scaled * 9 / 10) {
                harmonic = true;
                break;
            }
        }
        if (harmonic) continue;
        for (unsigned k = 0; k < 4; ++k) {
            if (scaled > top[k].hits) {
                for (unsigned j = 3; j > k; --j) top[j] = top[j - 1];
                top[k] = {st, scaled};
                break;
            }
        }
    }

    double best_score = 0.0;
    for (const StrideCand &sc : top) {
        if (!sc.st) continue;
        uint32_t base = 0;
        std::vector<Candidate> candidates = analyze_stride(in, len, sc.st, base);
        if (candidates.empty()) continue;
        std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
            if (a.benefit != b.benefit) return a.benefit > b.benefit;
            if (field_width(a.desc.type) != field_width(b.desc.type)) return field_width(a.desc.type) > field_width(b.desc.type);
            return a.desc.col < b.desc.col;
        });
        bool used[MAX_STRIDE] = {};
        std::vector<FieldDesc> selected;
        double score = 0.0;
        for (const Candidate &c : candidates) {
            const unsigned width = field_width(c.desc.type);
            bool overlap = false;
            for (unsigned i = 0; i < width; ++i) overlap = overlap || used[c.desc.col + i];
            if (overlap) continue;
            for (unsigned i = 0; i < width; ++i) used[c.desc.col + i] = true;
            selected.push_back(c.desc);
            score += c.benefit;
            if (selected.size() == MAX_FIELDS) break;
        }
        if (!selected.empty() && score > best_score) {
            std::sort(selected.begin(), selected.end(), [](const FieldDesc &a, const FieldDesc &b) {
                return a.col < b.col;
            });
            best_score = score;
            result.stride = sc.st;
            result.base = base;
            result.score = score;
            result.fields = std::move(selected);
        }
    }
    return result;
}


// ---------------------------------------------------------------------------
// Phase-general record detection used by the fast tier.
//
// The original detector above searches row-aligned prefix lengths.  That is
// intentionally conservative for the balanced CM tier, but fixed-record data
// often has a prefix whose length is not an integral number of records.  The
// routines below instead analyze absolute byte positions modulo the record
// stride.  After the statistical field scan, a compatible row phase is chosen
// by interval voting and the small prefix is refined row-by-row.  No file
// names, magic constants, or corpus-specific layouts are involved.
// ---------------------------------------------------------------------------

struct AbsCandidate {
    FieldDesc desc;
    uint32_t pos = 0;   // absolute field-start position modulo stride
    double benefit = 0.0;
    uint64_t est_cost = 0;
};

inline size_t abs_rows_available(size_t len, unsigned stride, uint32_t pos, unsigned width) noexcept {
    if ((size_t)pos + width > len) return 0;
    return (len - width - pos) / stride + 1;
}

inline size_t sample_row_start(unsigned stride, size_t rows_all, size_t sample_rows) noexcept {
    if (rows_all <= sample_rows) return 0;
    return std::min(skip_limit(stride, rows_all), rows_all - sample_rows);
}

static bool analyze_quantized_abs(const uint8_t *in, size_t len, unsigned stride,
                                  uint32_t pos, FieldType type, AbsCandidate &out,
                                  size_t sample_rows = SAMPLE_ROWS) {
    const unsigned width = field_width(type);
    const bool be = is_be_type(type);
    const size_t rows_all = abs_rows_available(len, stride, pos, width);
    if (rows_all < MIN_ROWS) return false;
    const size_t row0 = sample_row_start(stride, rows_all, sample_rows);
    const size_t rows = std::min(rows_all - row0, sample_rows);
    const size_t pre_rows = std::min<size_t>(rows, 8);
    auto load_row = [&](size_t r) noexcept {
        return load_uint(in + pos + (row0 + r) * stride, width, be);
    };
    size_t pre_valid = 0;
    for (size_t r = 0; r < pre_rows; ++r) {
        const double x = field_to_double(load_row(r), type);
        pre_valid += std::isfinite(x) && std::isnormal(x) && x != 0.0;
    }
    if (pre_valid * 2 < pre_rows) return false;

    // Random integer bytes nearly always decode as finite normal floats, so a
    // finite-only test is not selective.  Quantized physical measurements are
    // usually concentrated in a few neighboring IEEE exponent bins; reject
    // diffuse exponent histograms before paying for grid inference.
    const size_t exp_rows = std::min<size_t>(rows, 64);
    unsigned exp_value[64] = {};
    unsigned exp_count[64] = {};
    size_t exp_kinds = 0;
    size_t exp_valid = 0;
    for (size_t r = 0; r < exp_rows; ++r) {
        const uint64_t b = load_row(r);
        const double x = field_to_double(b, type);
        if (!std::isfinite(x) || !std::isnormal(x) || x == 0.0) continue;
        const unsigned e = width == 8 ? (unsigned)((b >> 52) & 0x7ff) : (unsigned)((b >> 23) & 0xff);
        size_t k = 0;
        while (k < exp_kinds && exp_value[k] != e) ++k;
        if (k == exp_kinds) {
            exp_value[exp_kinds] = e;
            exp_count[exp_kinds] = 0;
            ++exp_kinds;
        }
        ++exp_count[k];
        ++exp_valid;
    }
    if (exp_valid * 2 < exp_rows) return false;
    unsigned top1 = 0, top2 = 0, top3 = 0, top4th = 0;
    for (size_t k = 0; k < exp_kinds; ++k) {
        const unsigned c = exp_count[k];
        if (c > top1) {
            top4th = top3; top3 = top2; top2 = top1; top1 = c;
        } else if (c > top2) {
            top4th = top3; top3 = top2; top2 = c;
        } else if (c > top3) {
            top4th = top3; top3 = c;
        } else if (c > top4th) {
            top4th = c;
        }
    }
    if ((top1 + top2 + top3 + top4th) * 20 < exp_valid * 9) return false;

    const double first_x = field_to_double(load_row(0), type);
    if (!std::isfinite(first_x) || !std::isnormal(first_x) || first_x == 0.0) return false;
    std::vector<double> vals;
    std::vector<uint64_t> bits;
    vals.reserve(rows);
    bits.reserve(rows);
    size_t finite_count = 0;
    for (size_t r = 0; r < rows; ++r) {
        const uint64_t b = load_row(r);
        const double x = field_to_double(b, type);
        bits.push_back(b);
        vals.push_back(x);
        finite_count += std::isfinite(x);
    }
    if (finite_count * 20 < rows * 19 || finite_count < 128) return false;

    std::vector<double> finite_vals;
    finite_vals.reserve(finite_count);
    for (double x : vals) if (std::isfinite(x)) finite_vals.push_back(x);
    std::vector<double> uv = finite_vals;
    std::sort(uv.begin(), uv.end());
    uv.erase(std::unique(uv.begin(), uv.end()), uv.end());
    if (uv.size() < 32) return false;

    double unit = 0.0;
    double origin = 0.0;
    bool constant = uv.size() < 8;
    if (constant) {
        unit = std::fabs(uv.back());
        if (!(unit > 0.0) || !std::isfinite(unit)) unit = 1.0;
    } else {
        std::vector<double> diffs;
        diffs.reserve(uv.size());
        for (size_t i = 1; i < uv.size(); ++i) {
            const double d = uv[i] - uv[i - 1];
            if (d > 0.0 && std::isfinite(d)) diffs.push_back(d);
        }
        if (diffs.size() < 24) return false;
        const double mn = *std::min_element(diffs.begin(), diffs.end());
        if (!(mn > 0.0) || !std::isfinite(mn)) return false;
        const double rel_tol = width == 8 ? 3e-5 : 3e-3;
        const size_t quorum = (diffs.size() * 49 + 49) / 50;
        double unit0 = 0.0;
        for (unsigned divisor = 1; divisor <= 64; ++divisor) {
            const double trial = mn / (double)divisor;
            size_t valid = 0;
            long double dsum = 0.0;
            long double ksum = 0.0;
            for (double d : diffs) {
                const double ratio = d / trial;
                const double kd = std::floor(ratio + 0.5);
                if (kd < 1.0 || kd > 1000000000.0) continue;
                const double err = kd != 0.0 ? std::fabs(ratio / kd - 1.0) : 1.0;
                if (err <= rel_tol) {
                    ++valid;
                    dsum += d;
                    ksum += kd;
                }
            }
            if (valid >= quorum && ksum > 0.0) {
                unit0 = (double)(dsum / ksum);
                break;
            }
        }
        if (!(unit0 > 0.0) || !std::isfinite(unit0)) return false;
        unit = unit0;

        std::vector<double> fracs;
        fracs.reserve(finite_vals.size());
        for (double x : finite_vals) {
            int64_t k = 0;
            if (!quantized_index(x, unit, 0.0, k)) continue;
            const double z = x / unit;
            double frac = z - std::floor(z + 0.5);
            if (frac <= -0.5) frac += 1.0;
            else if (frac > 0.5) frac -= 1.0;
            fracs.push_back(frac);
        }
        if (!fracs.empty()) {
            std::sort(fracs.begin(), fracs.end());
            const double med = fracs[fracs.size() / 2];
            const double snap = width == 8 ? 2e-5 : 5e-4;
            origin = std::fabs(med) >= snap ? med * unit : 0.0;
        }
    }

    // A grid quantum in the denormal range is not a meaningful measurement
    // quantum for normal float lanes; it is almost always an integer plane or
    // a byte-shifted false positive being overfit as a float.  Reject it so
    // the integer-series lane can compete on its own statistics.
    const double min_normal = width == 8 ? 2.2250738585072014e-308 : 1.1754943508222875e-38;
    if (unit > 0.0 && std::fabs(unit) < min_normal) return false;

    const double qtol = width == 8 ? 4e-5 : 3e-3;
    std::vector<uint64_t> indexes;
    indexes.reserve(rows);
    size_t qvalid = 0;
    for (size_t r = 0; r < rows; ++r) {
        int64_t idx = 0;
        const bool ok = quantized_index(vals[r], unit, origin, idx);
        if (ok) {
            const double z = (vals[r] - origin) / unit;
            if (std::fabs(z - std::floor(z + 0.5)) <= qtol) ++qvalid;
        }
        indexes.push_back(std::bit_cast<uint64_t>(idx));
    }
    if (qvalid * 20 < rows * 19) return false;

    const SeriesChoice sc = choose_series_coding(indexes);
    uint64_t best_residual_cost = UINT64_MAX;
    uint64_t best_residual_bits = UINT64_MAX;
    uint8_t best_pred = 0;
    const unsigned pred_modes = width == 4 ? 3 : 1;
    for (uint8_t mode = 0; mode < pred_modes; ++mode) {
        uint64_t rcost = 0;
        uint64_t rbits = 0;
        for (size_t r = 0; r < rows; ++r) {
            const int64_t idx = std::bit_cast<int64_t>(indexes[r]);
            const double pred = predict_quantized(idx, unit, origin, type, mode);
            const uint64_t pred_bits = double_to_field_bits(pred, type);
            const uint64_t mask = width == 8 ? UINT64_MAX : ((1ULL << (width * 8)) - 1);
            uint64_t diff = (bits[r] - pred_bits) & mask;
            if (width < 8 && (diff & (1ULL << (width * 8 - 1)))) diff |= ~mask;
            const int64_t sdiff = std::bit_cast<int64_t>(diff);
            rcost += zz_size(sdiff);
            const uint64_t ux = std::bit_cast<uint64_t>(sdiff);
            const uint64_t zz = (ux << 1) ^ (0ULL - (ux >> 63));
            rbits += 64 - (unsigned)std::countl_zero(zz);
        }
        if (rcost < best_residual_cost ||
            (rcost == best_residual_cost && rbits < best_residual_bits)) {
            best_residual_cost = rcost;
            best_residual_bits = rbits;
            best_pred = mode;
        }
    }

    const uint64_t raw_cost = (uint64_t)width * rows;
    const uint64_t xfm_cost = sc.cost + best_residual_cost;
    if (xfm_cost * 8 >= raw_cost * 7) return false;
    out.pos = pos;
    out.desc.col = pos;
    out.desc.type = type;
    out.desc.coding = sc.coding;
    out.desc.pred_mode = best_pred;
    out.desc.unit = unit;
    out.desc.origin = origin;
    out.benefit = (double)(raw_cost - xfm_cost) / (double)rows;
    out.est_cost = xfm_cost;
    return true;
}

static bool analyze_series_abs(const uint8_t *in, size_t len, unsigned stride,
                               uint32_t pos, FieldType type, bool ordered_float,
                               AbsCandidate &out, size_t sample_rows = SAMPLE_ROWS) {
    const unsigned width = field_width(type);
    const bool be = is_be_type(type);
    const size_t rows_all = abs_rows_available(len, stride, pos, width);
    if (rows_all < MIN_ROWS) return false;
    const size_t row0 = sample_row_start(stride, rows_all, sample_rows);
    const size_t rows = std::min(rows_all - row0, sample_rows);
    std::vector<uint64_t> vals;
    vals.reserve(rows);
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *p = in + pos + (row0 + r) * stride;
        const uint64_t b = load_uint(p, width, be);
        if (ordered_float) vals.push_back(ordered_float_key(b, width));
        else vals.push_back(int_bits_to_u64(b, type));
    }
    const SeriesChoice sc = choose_series_coding(vals);
    const uint64_t raw_cost = (uint64_t)width * rows;
    if (sc.cost * 8 >= raw_cost * 7) return false;
    const double saved_per_row = (double)(raw_cost - sc.cost) / (double)rows;
    const double min_saved = width == 1 ? 0.20 : (width == 2 ? 0.75 : (width == 4 ? 0.90 : 1.25));
    if (saved_per_row < min_saved) return false;
    out.pos = pos;
    out.desc.col = pos;
    out.desc.type = type;
    out.desc.coding = sc.coding;
    out.desc.pred_mode = 0;
    out.desc.unit = 0.0;
    out.desc.origin = 0.0;
    out.benefit = saved_per_row;
    out.est_cost = sc.cost;
    return true;
}

inline bool abs_candidate_col(const AbsCandidate &c, unsigned stride, unsigned phase,
                              uint32_t &col) noexcept {
    col = (c.pos + stride - phase) % stride;
    return col + field_width(c.desc.type) <= stride;
}

static std::vector<AbsCandidate> select_abs_candidates(const std::vector<AbsCandidate> &candidates,
                                                       unsigned stride, uint32_t &phase_out) {
    // Exact weighted interval scheduling.  Greedy benefit order is locally
    // fooled by one-byte-shifted floating-point interpretations: individually
    // they can look fractionally stronger, but together they prevent the true
    // aligned lattice from being represented.  The record stride is at most
    // 128 bytes, so an exact O(n log n) non-overlap optimization is cheap.
    double best_score = -1.0;
    unsigned best_phase = 0;
    std::vector<AbsCandidate> best;
    for (unsigned phase = 0; phase < stride; ++phase) {
        struct Item {
            unsigned start = 0, end = 0;
            double weight = 0.0;
            const AbsCandidate *cand = nullptr;
        };
        std::vector<Item> items;
        items.reserve(candidates.size());
        for (const AbsCandidate &c : candidates) {
            uint32_t col = 0;
            const unsigned width = field_width(c.desc.type);
            if (!abs_candidate_col(c, stride, phase, col)) continue;
            double weight = c.benefit + 0.03125 * (double)width;
            if (col % width == 0) weight += 0.125;
            items.push_back({col, col + width, weight, &c});
        }
        if (items.empty()) continue;
        std::sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
            if (a.end != b.end) return a.end < b.end;
            if (a.start != b.start) return a.start < b.start;
            return a.weight > b.weight;
        });
        const size_t n = items.size();
        std::vector<size_t> prev(n, 0);
        for (size_t i = 0; i < n; ++i) {
            size_t lo = 0, hi = i;
            while (lo < hi) {
                const size_t mid = (lo + hi) / 2;
                if (items[mid].end <= items[i].start) lo = mid + 1;
                else hi = mid;
            }
            prev[i] = lo;
        }
        std::vector<double> dp(n + 1, 0.0);
        std::vector<uint8_t> take(n + 1, 0);
        for (size_t i = 1; i <= n; ++i) {
            const double with = items[i - 1].weight + dp[prev[i - 1]];
            const double without = dp[i - 1];
            if (with > without) {
                dp[i] = with;
                take[i] = 1;
            } else {
                dp[i] = without;
            }
        }
        std::vector<AbsCandidate> cur;
        size_t at = n;
        while (at) {
            if (take[at] && items[at - 1].weight + dp[prev[at - 1]] > dp[at - 1]) {
                cur.push_back(*items[at - 1].cand);
                at = prev[at - 1];
            } else {
                --at;
            }
        }
        if (cur.size() > MAX_FIELDS) {
            // Width-one integer lanes can in principle exceed the container's
            // field-count cap.  That case is rare in quantized float tables;
            // retain the strongest non-overlapping prefix exactly as the old
            // greedy representation did.
            std::sort(cur.begin(), cur.end(), [](const AbsCandidate &a, const AbsCandidate &b) {
                if (a.benefit != b.benefit) return a.benefit > b.benefit;
                return a.pos < b.pos;
            });
            bool used[MAX_STRIDE] = {};
            std::vector<AbsCandidate> capped;
            double capped_score = 0.0;
            for (const AbsCandidate &c : cur) {
                uint32_t col = 0;
                const unsigned width = field_width(c.desc.type);
                if (!abs_candidate_col(c, stride, phase, col)) continue;
                bool overlap = false;
                for (unsigned i = 0; i < width; ++i) overlap = overlap || used[col + i];
                if (overlap) continue;
                for (unsigned i = 0; i < width; ++i) used[col + i] = true;
                double weight = c.benefit + 0.03125 * (double)width;
                if (col % width == 0) weight += 0.125;
                capped_score += weight;
                capped.push_back(c);
                if (capped.size() == MAX_FIELDS) break;
            }
            cur = std::move(capped);
            dp[n] = capped_score;
        }
        if (!cur.empty() && dp[n] > best_score) {
            best_score = dp[n];
            best_phase = phase;
            best = std::move(cur);
        }
    }
    phase_out = best_phase;
    return best;
}

static uint32_t refine_record_base(const uint8_t *in, size_t len, unsigned stride,
                                   uint32_t phase, const std::vector<AbsCandidate> &selected) {
    const size_t rows0 = len / stride;
    const size_t lim = skip_limit(stride, rows0);
    int64_t best_score = -1;
    uint32_t best_base = phase;
    for (size_t skip = 0; skip <= lim; ++skip) {
        const size_t base64 = (size_t)phase + skip * stride;
        if (base64 >= len || base64 > UINT32_MAX) break;
        const uint32_t base = (uint32_t)base64;
        const size_t rows = (len - base) / stride;
        if (rows < MIN_ROWS) break;
        int64_t score = 0;
        for (const AbsCandidate &c : selected) {
            if (!is_float_type(c.desc.type)) continue;
            uint32_t col = 0;
            if (!abs_candidate_col(c, stride, phase, col)) continue;
            const unsigned width = field_width(c.desc.type);
            const bool be = is_be_type(c.desc.type);
            const size_t n = std::min<size_t>(rows, 16);
            for (size_t r = 0; r < n; ++r) {
                const uint64_t bits = load_uint(in + base + r * stride + col, width, be);
                const double x = field_to_double(bits, c.desc.type);
                bool ok = std::isfinite(x);
                if (ok && c.desc.unit != 0.0) {
                    int64_t idx = 0;
                    ok = quantized_index(x, c.desc.unit, c.desc.origin, idx);
                    if (ok) {
                        const double z = (x - c.desc.origin) / c.desc.unit;
                        const double qtol = width == 8 ? 4e-5 : 3e-3;
                        ok = std::fabs(z - std::floor(z + 0.5)) <= qtol;
                    }
                }
                score += ok;
            }
        }
        if (score > best_score) {
            best_score = score;
            best_base = base;
        }
    }
    return best_base;
}

inline Detected detect_phase(const uint8_t *in, size_t len) {
    Detected result;
    if (!in || len < MIN_STRIDE * MIN_ROWS) return result;
    const size_t n = std::min<size_t>(len, 65536);
    if (n < MIN_STRIDE * 8) return result;
    uint32_t hitrate[MAX_STRIDE + 1] = {};
    for (unsigned st = MIN_STRIDE; st <= MAX_STRIDE; ++st) {
        if ((size_t)st * 8 >= n) continue;
        uint64_t hits = 0;
        for (size_t i = st; i < n; ++i) hits += in[i] == in[i - st];
        hitrate[st] = (uint32_t)(hits * 1000000ULL / (n - st));
    }
    struct StrideCand { unsigned st = 0, hits = 0; };
    StrideCand top[4];
    for (unsigned st = MIN_STRIDE; st <= MAX_STRIDE; ++st) {
        const unsigned scaled = hitrate[st];
        if (scaled < 120000) continue;
        bool harmonic = false;
        for (unsigned d = MIN_STRIDE; d < st; ++d) {
            if (st % d == 0 && hitrate[d] >= scaled * 9 / 10) {
                harmonic = true;
                break;
            }
        }
        if (harmonic) continue;
        for (unsigned k = 0; k < 4; ++k) {
            if (scaled > top[k].hits) {
                for (unsigned j = 3; j > k; --j) top[j] = top[j - 1];
                top[k] = {st, scaled};
                break;
            }
        }
    }

    auto scan_quantized = [&](unsigned stride) {
        std::vector<AbsCandidate> out;
        for (uint32_t pos = 0; pos < stride; ++pos) {
            AbsCandidate c;
            if (analyze_quantized_abs(in, len, stride, pos, FieldType::F64LE, c, 384)) out.push_back(c);
            if (analyze_quantized_abs(in, len, stride, pos, FieldType::F64BE, c, 384)) out.push_back(c);
            if (analyze_quantized_abs(in, len, stride, pos, FieldType::F32LE, c, 384)) out.push_back(c);
            if (analyze_quantized_abs(in, len, stride, pos, FieldType::F32BE, c, 384)) out.push_back(c);
        }
        return out;
    };
    auto scan_series = [&](unsigned stride) {
        std::vector<AbsCandidate> out;
        for (uint32_t pos = 0; pos < stride; ++pos) {
            AbsCandidate c;
            if (analyze_series_abs(in, len, stride, pos, FieldType::F64LE, true, c, 384)) out.push_back(c);
            if (analyze_series_abs(in, len, stride, pos, FieldType::F64BE, true, c, 384)) out.push_back(c);
            if (analyze_series_abs(in, len, stride, pos, FieldType::F32LE, true, c, 384)) out.push_back(c);
            if (analyze_series_abs(in, len, stride, pos, FieldType::F32BE, true, c, 384)) out.push_back(c);
            if (analyze_series_abs(in, len, stride, pos, FieldType::I32LE, false, c, 384)) out.push_back(c);
            if (analyze_series_abs(in, len, stride, pos, FieldType::I32BE, false, c, 384)) out.push_back(c);
            if (analyze_series_abs(in, len, stride, pos, FieldType::I16LE, false, c, 384)) out.push_back(c);
            if (analyze_series_abs(in, len, stride, pos, FieldType::I16BE, false, c, 384)) out.push_back(c);
        }
        return out;
    };

    double best_score = 0.0;
    for (const StrideCand &sc : top) {
        if (!sc.st) continue;
        const unsigned stride = sc.st;
        uint32_t phase = 0;
        std::vector<AbsCandidate> quant = scan_quantized(stride);
        std::vector<AbsCandidate> selected;
        bool quant_anchor = false;
        if (!quant.empty()) {
            selected = select_abs_candidates(quant, stride, phase);
            quant_anchor = !selected.empty();
        }
        if (!quant_anchor) {
            std::vector<AbsCandidate> series = scan_series(stride);
            if (series.empty()) continue;
            selected = select_abs_candidates(series, stride, phase);
            if (selected.empty()) continue;
        }

        const uint32_t base = refine_record_base(in, len, stride, phase, selected);
        const unsigned base_phase = base % stride;
        bool used[MAX_STRIDE] = {};
        std::vector<FieldDesc> fields;
        double score = 0.0;
        auto add_selected = [&](const std::vector<AbsCandidate> &from, bool protected_fields) {
            std::vector<const AbsCandidate *> sorted;
            sorted.reserve(from.size());
            for (const AbsCandidate &c : from) sorted.push_back(&c);
            std::sort(sorted.begin(), sorted.end(), [](const AbsCandidate *a, const AbsCandidate *b) {
                if (a->benefit != b->benefit) return a->benefit > b->benefit;
                if (field_width(a->desc.type) != field_width(b->desc.type)) return field_width(a->desc.type) > field_width(b->desc.type);
                return a->pos < b->pos;
            });
            for (const AbsCandidate *cp : sorted) {
                uint32_t col = 0;
                const unsigned width = field_width(cp->desc.type);
                if (!abs_candidate_col(*cp, stride, base_phase, col)) continue;
                bool overlap = false;
                for (unsigned i = 0; i < width; ++i) overlap = overlap || used[col + i];
                if (overlap) continue;
                for (unsigned i = 0; i < width; ++i) used[col + i] = true;
                FieldDesc f = cp->desc;
                f.col = col;
                fields.push_back(f);
                score += cp->benefit;
                (void)protected_fields;
                if (fields.size() == MAX_FIELDS) break;
            }
        };
        add_selected(selected, true);

        if (quant_anchor && fields.size() < MAX_FIELDS) {
            std::vector<AbsCandidate> series = scan_series(stride);
            std::vector<AbsCandidate> compatible;
            for (const AbsCandidate &c : series) {
                uint32_t col = 0;
                const unsigned width = field_width(c.desc.type);
                if (!abs_candidate_col(c, stride, base_phase, col)) continue;
                bool overlap = false;
                for (unsigned i = 0; i < width; ++i) {
                    if (used[col + i]) {
                        overlap = true;
                        break;
                    }
                }
                if (!overlap) compatible.push_back(c);
            }
            add_selected(compatible, false);
        }

        if (!fields.empty() && score > best_score) {
            std::sort(fields.begin(), fields.end(), [](const FieldDesc &a, const FieldDesc &b) {
                return a.col < b.col;
            });
            best_score = score;
            result.stride = stride;
            result.base = base;
            result.score = score;
            result.fields = std::move(fields);
        }
    }
    return result;
}

// Fast statistical entropy estimates used to reject false-positive record
// transforms before an expensive backend pass.  They are exact functions of
// the input bytes only; no corpus or filename knowledge is involved.
inline double order1_entropy_bytes(const uint8_t *in, size_t len) noexcept {
    if (!in || len < 2) return 0.0;
    uint32_t freq[256] = {};
    std::vector<uint32_t> pair_counts(256 * 256, 0);
    for (size_t i = 0; i < len; ++i) ++freq[in[i]];
    for (size_t i = 1; i < len; ++i) ++pair_counts[((unsigned)in[i - 1] << 8) | in[i]];
    double bits = 0.0;
    for (unsigned a = 0; a < 256; ++a) {
        const uint32_t total = freq[a] - (in[len - 1] == a ? 1u : 0u);
        if (!total) continue;
        double hc = 0.0;
        for (unsigned b = 0; b < 256; ++b) {
            const uint32_t c = pair_counts[(a << 8) | b];
            if (!c) continue;
            const double p = (double)c / (double)total;
            hc -= p * std::log2(p);
        }
        bits += hc * (double)total;
    }
    return bits / 8.0;
}

inline bool transform_entropy_gate(const uint8_t *raw, size_t raw_len,
                                   const uint8_t *xfm, size_t xfm_len) noexcept {
    if (!raw || !xfm || raw_len < 1024 || xfm_len < 1024) return true;
    const double raw_h1 = order1_entropy_bytes(raw, raw_len);
    const double xfm_h1 = order1_entropy_bytes(xfm, xfm_len);
    if (!(raw_h1 > 0.0) || !(xfm_h1 >= 0.0)) return false;
    // Require a large, safe entropy margin.  Structured scientific tables are
    // typically below half of the raw order-1 estimate, while two-dimensional
    // 16-bit raster noise only shuffles the same bytes into a slightly lower
    // estimate and is rejected here rather than consuming a full CM pass.
    return xfm_h1 * 5.0 < raw_h1 * 4.0;
}

inline bool validate_detected(const Detected &det, size_t len) noexcept {
    if (det.stride < MIN_STRIDE || det.stride > MAX_STRIDE || det.base >= len ||
        det.fields.empty() || det.fields.size() > MAX_FIELDS) return false;
    bool used[MAX_STRIDE] = {};
    for (const FieldDesc &f : det.fields) {
        const unsigned width = field_width(f.type);
        if (!width || f.col + width > det.stride) return false;
        for (unsigned i = 0; i < width; ++i) {
            if (used[f.col + i]) return false;
            used[f.col + i] = true;
        }
    }
    return (len - det.base) / det.stride != 0;
}

inline bool build_transform(const uint8_t *in, size_t len, const Detected &det,
                            std::vector<uint8_t> &xfm) {
    if (!validate_detected(det, len)) return false;
    const size_t rows = (len - det.base) / det.stride;
    bool consumed[MAX_STRIDE] = {};
    for (const FieldDesc &f : det.fields) {
        const unsigned width = field_width(f.type);
        for (unsigned i = 0; i < width; ++i) consumed[f.col + i] = true;
    }

    xfm.clear();
    xfm.reserve(len);
    for (const FieldDesc &f : det.fields) {
        const unsigned width = field_width(f.type);
        const bool be = is_be_type(f.type);
        const bool quant = is_float_type(f.type) && f.unit != 0.0;
        std::vector<uint64_t> series(rows);
        std::vector<int64_t> residuals;
        if (quant) residuals.resize(rows);
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t *p = in + det.base + r * det.stride + f.col;
            const uint64_t actual = load_uint(p, width, be);
            if (quant) {
                const double x = field_to_double(actual, f.type);
                int64_t idx = 0;
                if (!quantized_index(x, f.unit, f.origin, idx)) idx = 0;
                const double pred = predict_quantized(idx, f.unit, f.origin, f.type, f.pred_mode);
                const uint64_t pred_bits = double_to_field_bits(pred, f.type);
                const uint64_t mask = width == 8 ? UINT64_MAX : ((1ULL << (width * 8)) - 1);
                uint64_t diff = (actual - pred_bits) & mask;
                if (width < 8 && (diff & (1ULL << (width * 8 - 1)))) diff |= ~mask;
                residuals[r] = std::bit_cast<int64_t>(diff);
                series[r] = std::bit_cast<uint64_t>(idx);
            } else if (is_float_type(f.type)) {
                series[r] = ordered_float_key(actual, width);
            } else {
                series[r] = int_bits_to_u64(actual, f.type);
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            const uint64_t z = coded_series_value(series, r, f.coding);
            write_zz(xfm, std::bit_cast<int64_t>(z));
        }
        if (quant) {
            for (int64_t residual : residuals) write_zz(xfm, residual);
        }
    }

    for (size_t r = 0; r < rows; ++r) {
        for (unsigned c = 0; c < det.stride; ++c) {
            if (!consumed[c]) xfm.push_back(in[det.base + r * det.stride + c]);
        }
    }
    if (det.base) xfm.insert(xfm.end(), in, in + det.base);
    const size_t tail = det.base + rows * det.stride;
    if (tail < len) xfm.insert(xfm.end(), in + tail, in + len);
    return true;
}

inline bool inverse_transform(const uint8_t *xfm, size_t xfm_len, size_t raw_len,
                              uint32_t stride, uint32_t base,
                              const std::vector<FieldDesc> &fields, uint8_t *out) {
    if (!xfm || !out || stride < MIN_STRIDE || stride > MAX_STRIDE || base >= raw_len || fields.empty()) return false;
    const size_t rows = (raw_len - base) / stride;
    const uint8_t *p = xfm;
    const uint8_t *end = xfm + xfm_len;
    bool consumed[MAX_STRIDE] = {};
    for (const FieldDesc &f : fields) {
        const unsigned width = field_width(f.type);
        if (!width || f.col + width > stride) return false;
        for (unsigned i = 0; i < width; ++i) {
            if (consumed[f.col + i]) return false;
            consumed[f.col + i] = true;
        }
    }

    for (const FieldDesc &f : fields) {
        const unsigned width = field_width(f.type);
        const bool be = is_be_type(f.type);
        const bool quant = is_float_type(f.type) && f.unit != 0.0;
        std::vector<uint64_t> series(rows);
        for (size_t r = 0; r < rows; ++r) {
            int64_t z = 0;
            if (!read_zz(p, end, z)) return false;
            const uint64_t uz = std::bit_cast<uint64_t>(z);
            if (f.coding == ValueCoding::Direct || r == 0) series[r] = uz;
            else if (f.coding == ValueCoding::Delta || r == 1) series[r] = series[r - 1] + uz;
            else series[r] = uz + 2 * series[r - 1] - series[r - 2];
        }
        std::vector<int64_t> residuals;
        if (quant) {
            residuals.resize(rows);
            for (size_t r = 0; r < rows; ++r) {
                if (!read_zz(p, end, residuals[r])) return false;
            }
        }
        const uint64_t mask = width == 8 ? UINT64_MAX : ((1ULL << (width * 8)) - 1);
        for (size_t r = 0; r < rows; ++r) {
            uint64_t actual = 0;
            if (quant) {
                const int64_t idx = std::bit_cast<int64_t>(series[r]);
                const double pred = predict_quantized(idx, f.unit, f.origin, f.type, f.pred_mode);
                const uint64_t pred_bits = double_to_field_bits(pred, f.type);
                actual = (pred_bits + std::bit_cast<uint64_t>(residuals[r])) & mask;
            } else if (is_float_type(f.type)) {
                actual = ordered_float_bits(series[r], width) & mask;
            } else {
                actual = series[r] & mask;
            }
            store_uint(out + base + r * stride + f.col, actual, width, be);
        }
    }

    for (size_t r = 0; r < rows; ++r) {
        for (unsigned c = 0; c < stride; ++c) {
            if (consumed[c]) continue;
            if (p >= end) return false;
            out[base + r * stride + c] = *p++;
        }
    }
    const size_t tail_len = raw_len - base - rows * stride;
    if ((size_t)(end - p) != (size_t)base + tail_len) return false;
    if (base) {
        std::memcpy(out, p, base);
        p += base;
    }
    if (tail_len) {
        std::memcpy(out + base + rows * stride, p, tail_len);
        p += tail_len;
    }
    return p == end;
}

inline void serialize_header(std::vector<uint8_t> &out, const Detected &det, uint32_t xfm_len) {
    out.push_back(PAYLOAD_TAG0);
    out.push_back(PAYLOAD_TAG1);
    out.push_back(PAYLOAD_VERSION);
    write_uv(out, det.stride);
    write_uv(out, det.base);
    write_uv(out, (uint64_t)det.fields.size());
    write_uv(out, xfm_len);
    for (const FieldDesc &f : det.fields) {
        write_uv(out, f.col);
        write_uv(out, (uint64_t)f.type);
        write_uv(out, (uint64_t)f.coding);
        write_uv(out, f.pred_mode);
        append_u64le(out, double_to_bits(f.unit));
        append_u64le(out, double_to_bits(f.origin));
    }
}

inline bool parse_header(const uint8_t *in, size_t in_len, PayloadInfo &info) noexcept {
    if (!in || in_len < 3 || in[0] != PAYLOAD_TAG0 || in[1] != PAYLOAD_TAG1 || in[2] != PAYLOAD_VERSION) return false;
    const uint8_t *p = in + 3;
    const uint8_t *end = in + in_len;
    uint64_t stride = 0, base = 0, nfields = 0, xfm_len = 0;
    if (!read_uv(p, end, stride) || !read_uv(p, end, base) ||
        !read_uv(p, end, nfields) || !read_uv(p, end, xfm_len) ||
        stride < MIN_STRIDE || stride > MAX_STRIDE || base > UINT32_MAX ||
        !nfields || nfields > MAX_FIELDS || xfm_len > UINT32_MAX) return false;
    info.stride = (uint32_t)stride;
    info.base = (uint32_t)base;
    info.xfm_len = (uint32_t)xfm_len;
    info.fields.clear();
    info.fields.reserve((size_t)nfields);
    for (uint64_t i = 0; i < nfields; ++i) {
        uint64_t col = 0, type = 0, coding = 0, pred = 0, unit_bits = 0, origin_bits = 0;
        if (!read_uv(p, end, col) || !read_uv(p, end, type) || !read_uv(p, end, coding) ||
            !read_uv(p, end, pred) || !read_u64le(p, end, unit_bits) || !read_u64le(p, end, origin_bits) ||
            col > MAX_STRIDE || type > (uint64_t)FieldType::U8 || coding > (uint64_t)ValueCoding::Delta2 || pred > 2) {
            return false;
        }
        FieldDesc f;
        f.col = (uint32_t)col;
        f.type = (FieldType)type;
        f.coding = (ValueCoding)coding;
        f.pred_mode = (uint8_t)pred;
        f.unit = bits_to_double(unit_bits);
        f.origin = bits_to_double(origin_bits);
        if (is_float_type(f.type) && f.unit != 0.0 &&
            (!(f.unit > 0.0) || !std::isfinite(f.unit) || !std::isfinite(f.origin))) return false;
        info.fields.push_back(f);
    }
    info.header_len = (size_t)(p - in);
    return true;
}

} // namespace pipr_fusion::qrecord
