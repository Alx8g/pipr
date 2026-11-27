// General variable-length binary record reversible transform.
//
// The transform discovers compact length-prefixed or delimiter-framed record
// streams, infers an intra-row fixed/variable field grammar from row bytes,
// and serializes semantically aligned planes.  Every grammar decision is
// derived from the input sample and serialized in the archive header; rows
// which do not satisfy the inferred grammar are preserved verbatim through an
// exception bitmap, making the transform exactly reversible for any input.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pipr_fusion::varrec {

static constexpr size_t MIN_FRAMES = 32;
static constexpr size_t SAMPLE_BYTES = 65536;
static constexpr size_t SAMPLE_ROWS = 192;
static constexpr uint32_t MIN_FRAME_PAYLOAD = 4;
static constexpr uint32_t MAX_FRAME_PAYLOAD = 4096;
static constexpr unsigned MAX_SCHEMA_OPS = 12;
static constexpr unsigned MAX_FIXED_WIDTH = 512;
static constexpr unsigned MAX_FIELDS_PER_FIXED_RUN = 12;
static constexpr uint8_t PAYLOAD_TAG0 = 'V';
static constexpr uint8_t PAYLOAD_TAG1 = 'R';
static constexpr uint8_t PAYLOAD_VERSION = 1;

static constexpr uint8_t FRAME_LENPREF = 0;
static constexpr uint8_t FRAME_DELIMITED = 1;

static constexpr uint8_t LEN_U8 = 0;
static constexpr uint8_t LEN_U16LE = 1;
static constexpr uint8_t LEN_U16BE = 2;
static constexpr uint8_t LEN_U32LE = 3;
static constexpr uint8_t LEN_U32BE = 4;
static constexpr uint8_t LEN_ULEB = 5;

static constexpr uint8_t OP_FIXED = 0;
static constexpr uint8_t OP_LENFIELD = 1;

static constexpr uint8_t PLANE_ROWMAJOR = 0;
static constexpr uint8_t PLANE_TRANSPOSE = 1;
static constexpr uint8_t PLANE_DICT = 2;

static constexpr uint8_t PIECE_RAW = 0;
static constexpr uint8_t PIECE_UINT = 1;
static constexpr uint8_t PIECE_DICT = 2;
static constexpr uint8_t PIECE_BYTE_DICT = 3;

static constexpr uint8_t UINT_DIRECT = 0;
static constexpr uint8_t UINT_DELTA = 1;

struct TagLayout {
    uint8_t tag = 0;
    bool has_pad = false;
};

struct FrameGrammar {
    uint8_t kind = FRAME_LENPREF;
    bool tagged = false;
    uint8_t len_width = LEN_U16BE;
    bool untagged_pad = false;
    std::vector<TagLayout> layouts;
    uint8_t delimiter = 0;
};

struct FrameRef {
    uint32_t payload_off = 0;
    uint32_t payload_len = 0;
    uint8_t tag = 0;
    uint8_t padctl = 0;
    bool has_padctl = false;
};

struct FixedPiece {
    uint8_t type = PIECE_RAW;
    uint32_t col = 0;
    uint32_t width = 1;
    bool be = false;
    uint8_t coding = 0;
    uint8_t plane_mode = PLANE_TRANSPOSE;
    uint32_t dict_count = 0;
};

struct SchemaOp {
    uint8_t type = OP_FIXED;
    uint32_t fixed_width = 0;
    uint32_t len_width = 1;
    uint32_t optional_raw_len = 0;
    uint8_t content_mode = PLANE_ROWMAJOR;
    uint32_t dict_count = 0;
    std::vector<FixedPiece> pieces;
};

struct Detected {
    FrameGrammar grammar;
    std::vector<FrameRef> frames;
    uint32_t trailing_len = 0;
    std::vector<SchemaOp> ops;
    uint32_t valid_rows = 0;
    double score = 0.0;
};

struct PayloadInfo {
    FrameGrammar grammar;
    uint32_t row_count = 0;
    uint32_t valid_rows = 0;
    uint32_t trailing_len = 0;
    std::vector<SchemaOp> ops;
    uint32_t xfm_len = 0;
    size_t header_len = 0;
};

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

inline unsigned uv_size(uint64_t v) noexcept {
    unsigned n = 1;
    while (v >= 128) {
        v >>= 7;
        ++n;
    }
    return n;
}

inline void write_zz(std::vector<uint8_t> &out, int64_t x) {
    const uint64_t ux = (uint64_t)x;
    write_uv(out, (ux << 1) ^ (0ULL - (ux >> 63)));
}

inline bool read_zz(const uint8_t *&p, const uint8_t *end, int64_t &x) noexcept {
    uint64_t z = 0;
    if (!read_uv(p, end, z)) return false;
    x = (int64_t)((z >> 1) ^ (0ULL - (z & 1)));
    return true;
}

inline unsigned zz_size(int64_t x) noexcept {
    const uint64_t ux = (uint64_t)x;
    uint64_t z = (ux << 1) ^ (0ULL - (ux >> 63));
    return uv_size(z);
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
        for (unsigned i = 0; i < width; ++i) p[i] = (uint8_t)(v >> (8 * (width - 1 - i)));
    } else {
        for (unsigned i = 0; i < width; ++i) p[i] = (uint8_t)(v >> (8 * i));
    }
}

inline uint64_t width_mask(unsigned width) noexcept {
    return width >= 8 ? UINT64_MAX : ((1ULL << (width * 8)) - 1);
}

inline int64_t sign_extend_width(uint64_t v, unsigned width) noexcept {
    if (width >= 8) return (int64_t)v;
    const uint64_t sign = 1ULL << (width * 8 - 1);
    const uint64_t mask = width_mask(width);
    v &= mask;
    return (int64_t)(v ^ sign) - (int64_t)sign;
}

inline bool printable_byte(uint8_t b) noexcept {
    return b >= 32 && b <= 126;
}

inline bool quick_input_gate(const uint8_t *in, size_t len) noexcept {
    if (!in || len < 12288) return false;
    if (len >= 4 && in[0] == 'P' && in[1] == 'K') return false;
    if (len >= 4 && in[0] == 0x1f && in[1] == 0x8b) return false;
    if (len >= 8 && in[0] == 0x89 && in[1] == 'P' && in[2] == 'N' && in[3] == 'G') return false;
    const size_t n = std::min<size_t>(len, 4096);
    size_t printable = 0;
    size_t zero = 0;
    uint64_t hist[256] = {};
    for (size_t i = 0; i < n; ++i) {
        const uint8_t b = in[i];
        printable += (b >= 32 && b != 127) || b == '\n' || b == '\r' || b == '\t';
        zero += b == 0;
        ++hist[b];
    }
    if (printable * 100 >= n * 93) return false;
    if (zero * 100 >= n * 96) return false;
    double h = 0.0;
    for (uint64_t c : hist) {
        if (!c) continue;
        const double p = (double)c / (double)n;
        h -= p * std::log2(p);
    }
    // Dense uniform noise cannot yield a consistent low-entropy framing grammar.
    // The threshold is deliberately high so binary database rows with random
    // integer/string payloads still reach the structural scanners.
    if (h > 7.91) return false;
    return true;
}

inline bool read_lenpref_value(const uint8_t *in, size_t len, size_t pos, uint8_t code,
                               uint32_t &value, uint32_t &width) noexcept {
    value = 0;
    width = 0;
    if (pos >= len) return false;
    switch (code) {
        case LEN_U8:
            value = in[pos];
            width = 1;
            return true;
        case LEN_U16LE:
        case LEN_U16BE: {
            if (pos + 2 > len) return false;
            value = code == LEN_U16BE ? ((uint32_t)in[pos] << 8) | in[pos + 1]
                                      : (uint32_t)in[pos] | ((uint32_t)in[pos + 1] << 8);
            width = 2;
            return true;
        }
        case LEN_U32LE:
        case LEN_U32BE: {
            if (pos + 4 > len) return false;
            if (code == LEN_U32BE) {
                value = ((uint32_t)in[pos] << 24) | ((uint32_t)in[pos + 1] << 16) |
                        ((uint32_t)in[pos + 2] << 8) | in[pos + 3];
            } else {
                value = (uint32_t)in[pos] | ((uint32_t)in[pos + 1] << 8) |
                        ((uint32_t)in[pos + 2] << 16) | ((uint32_t)in[pos + 3] << 24);
            }
            width = 4;
            return true;
        }
        case LEN_ULEB: {
            unsigned shift = 0;
            for (unsigned i = 0; i < 5; ++i) {
                if (pos + i >= len) return false;
                const uint8_t x = in[pos + i];
                if (i == 4 && x > 0x0f) return false;
                value |= (uint32_t)(x & 0x7f) << shift;
                ++width;
                if ((x & 0x80) == 0) return true;
                shift += 7;
            }
            return false;
        }
    }
    return false;
}

inline void write_lenpref_value(std::vector<uint8_t> &out, uint8_t code, uint32_t value) {
    switch (code) {
        case LEN_U8:
            out.push_back((uint8_t)value);
            break;
        case LEN_U16LE:
            out.push_back((uint8_t)value);
            out.push_back((uint8_t)(value >> 8));
            break;
        case LEN_U16BE:
            out.push_back((uint8_t)(value >> 8));
            out.push_back((uint8_t)value);
            break;
        case LEN_U32LE:
            for (unsigned i = 0; i < 4; ++i) out.push_back((uint8_t)(value >> (8 * i)));
            break;
        case LEN_U32BE:
            for (unsigned i = 0; i < 4; ++i) out.push_back((uint8_t)(value >> (8 * (3 - i))));
            break;
        case LEN_ULEB:
            write_uv(out, value);
            break;
    }
}

inline bool frame_len_ok(uint32_t n) noexcept {
    return n >= MIN_FRAME_PAYLOAD && n <= MAX_FRAME_PAYLOAD;
}

struct ScanEval {
    bool ok = false;
    double score = -1e100;
    double coverage = 0.0;
    double cv = 1e9;
    uint32_t tail = 0;
};

inline ScanEval eval_frame_sequence(const std::vector<FrameRef> &frames, size_t input_len,
                                    size_t covered) noexcept {
    ScanEval ev;
    if (frames.size() < MIN_FRAMES) return ev;
    uint64_t sum = 0, sq = 0;
    uint32_t mn = UINT32_MAX, mx = 0;
    for (const FrameRef &f : frames) {
        sum += f.payload_len;
        sq += (uint64_t)f.payload_len * f.payload_len;
        mn = std::min(mn, f.payload_len);
        mx = std::max(mx, f.payload_len);
    }
    const double mean = (double)sum / (double)frames.size();
    if (!(mean >= 8.0) || mx > mean * 5.0 + 64.0) return ev;
    const double var = std::max(0.0, (double)sq / (double)frames.size() - mean * mean);
    const double cv = std::sqrt(var) / mean;
    if (cv > 0.92) return ev;
    const double cov = input_len ? (double)covered / (double)input_len : 0.0;
    const size_t sample_cover = std::min<size_t>(covered, SAMPLE_BYTES);
    const double sample_cov = (double)sample_cover / (double)std::min<size_t>(input_len, SAMPLE_BYTES);
    if (sample_cov < 0.85 && covered < input_len * 85 / 100) return ev;
    ev.ok = true;
    ev.coverage = cov;
    ev.cv = cv;
    ev.tail = input_len > covered ? (uint32_t)std::min<uint64_t>(input_len - covered, UINT32_MAX) : 0;
    ev.score = cov * 20.0 + sample_cov * 8.0 - cv * 2.5 + std::min<double>(frames.size(), 512) * 0.002;
    (void)mn;
    return ev;
}

inline ScanEval scan_untagged_lenpref(const uint8_t *in, size_t len, uint8_t code, bool has_pad,
                                      std::vector<FrameRef> &frames, size_t &covered) {
    frames.clear();
    covered = 0;
    size_t pos = 0;
    while (pos < len) {
        uint32_t n = 0, w = 0;
        if (!read_lenpref_value(in, len, pos, code, n, w) || !frame_len_ok(n)) break;
        size_t hdr = w;
        uint8_t pad = 0;
        if (has_pad) {
            if (pos + hdr >= len) break;
            pad = in[pos + hdr];
            if (pad > 15) break;
            ++hdr;
        }
        if (pos + hdr + n + pad > len) break;
        FrameRef f;
        f.payload_off = (uint32_t)(pos + hdr);
        f.payload_len = n;
        f.padctl = pad;
        f.has_padctl = has_pad;
        frames.push_back(f);
        pos += hdr + n + pad;
        covered = pos;
        if (frames.size() > (1u << 22)) break;
    }
    return eval_frame_sequence(frames, len, covered);
}

inline ScanEval scan_delimited(const uint8_t *in, size_t len, uint8_t delim,
                               std::vector<FrameRef> &frames, size_t &covered) {
    frames.clear();
    covered = 0;
    size_t start = 0;
    for (size_t i = 0; i < len; ++i) {
        if (in[i] != delim) continue;
        const size_t n = i - start;
        if (!frame_len_ok((uint32_t)n)) {
            if (frames.empty()) {
                start = i + 1;
                continue;
            }
            break;
        }
        FrameRef f;
        f.payload_off = (uint32_t)start;
        f.payload_len = (uint32_t)n;
        frames.push_back(f);
        start = i + 1;
        covered = start;
        if (frames.size() > (1u << 22)) break;
    }
    return eval_frame_sequence(frames, len, covered);
}

using Bits256 = std::array<uint64_t, 4>;

inline bool bits_test(const Bits256 &b, unsigned x) noexcept {
    return (b[x >> 6] >> (x & 63)) & 1ULL;
}

inline void bits_set(Bits256 &b, unsigned x) noexcept {
    b[x >> 6] |= 1ULL << (x & 63);
}

struct TagScanState {
    uint32_t pos = 0;
    Bits256 known{};
    Bits256 padmode{};
    uint8_t ntags = 0;
    uint32_t frames = 0;
    uint64_t sum = 0;
    uint64_t sq = 0;
    double quality = 0.0;
};

inline double tag_state_quality(const TagScanState &s) noexcept {
    if (!s.frames) return -1e100;
    const double mean = (double)s.sum / (double)s.frames;
    const double var = std::max(0.0, (double)s.sq / (double)s.frames - mean * mean);
    const double cv = mean > 0.0 ? std::sqrt(var) / mean : 10.0;
    return (double)s.pos - 600.0 * cv - 180.0 * (double)std::max(0, (int)s.ntags - 1);
}

inline std::vector<TagScanState> tagged_beam_scan(const uint8_t *in, size_t len, bool be) {
    TagScanState start;
    std::vector<TagScanState> cur(1, start);
    std::vector<TagScanState> finals;
    const unsigned target_frames = 80;
    for (unsigned step = 0; step < target_frames; ++step) {
        std::vector<TagScanState> next;
        for (const TagScanState &s : cur) {
            if ((size_t)s.pos + 3 > len) {
                finals.push_back(s);
                continue;
            }
            const uint8_t tag = in[s.pos];
            const uint32_t n = be ? ((uint32_t)in[s.pos + 1] << 8) | in[s.pos + 2]
                                  : (uint32_t)in[s.pos + 1] | ((uint32_t)in[s.pos + 2] << 8);
            if (!frame_len_ok(n)) continue;
            const bool known = bits_test(s.known, tag);
            const unsigned existing = bits_test(s.padmode, tag) ? 1u : 0u;
            for (unsigned mode = 0; mode < 2; ++mode) {
                if (known && mode != existing) continue;
                if (!known && s.ntags >= 4) continue;
                const size_t hdr = mode ? 4 : 3;
                if ((size_t)s.pos + hdr > len) continue;
                uint8_t pad = 0;
                if (mode) {
                    pad = in[s.pos + 3];
                    if (pad > 15) continue;
                }
                const size_t end = (size_t)s.pos + hdr + n + pad;
                if (end > len) continue;
                TagScanState t = s;
                if (!known) {
                    bits_set(t.known, tag);
                    if (mode) bits_set(t.padmode, tag);
                    ++t.ntags;
                }
                t.pos = (uint32_t)end;
                ++t.frames;
                t.sum += n;
                t.sq += (uint64_t)n * n;
                t.quality = tag_state_quality(t);
                next.push_back(t);
            }
        }
        if (next.empty()) break;
        std::sort(next.begin(), next.end(), [](const TagScanState &a, const TagScanState &b) {
            if (a.quality != b.quality) return a.quality > b.quality;
            if (a.pos != b.pos) return a.pos > b.pos;
            return a.ntags < b.ntags;
        });
        next.erase(std::unique(next.begin(), next.end(), [](const TagScanState &a, const TagScanState &b) {
            return a.pos == b.pos && a.known == b.known && a.padmode == b.padmode;
        }), next.end());
        if (next.size() > 96) next.resize(96);
        cur = std::move(next);
    }
    finals.insert(finals.end(), cur.begin(), cur.end());
    std::sort(finals.begin(), finals.end(), [](const TagScanState &a, const TagScanState &b) {
        return a.quality > b.quality;
    });
    if (finals.size() > 16) finals.resize(16);
    return finals;
}

inline ScanEval parse_tagged_full(const uint8_t *in, size_t len, bool be, const TagScanState &s,
                                  FrameGrammar &grammar, std::vector<FrameRef> &frames,
                                  size_t &covered) {
    frames.clear();
    covered = 0;
    grammar = FrameGrammar{};
    grammar.kind = FRAME_LENPREF;
    grammar.tagged = true;
    grammar.len_width = be ? LEN_U16BE : LEN_U16LE;
    for (unsigned tag = 0; tag < 256; ++tag) {
        if (!bits_test(s.known, tag)) continue;
        TagLayout tl;
        tl.tag = (uint8_t)tag;
        tl.has_pad = bits_test(s.padmode, tag);
        grammar.layouts.push_back(tl);
    }
    size_t pos = 0;
    while (pos < len) {
        if (pos + 3 > len) break;
        const uint8_t tag = in[pos];
        const TagLayout *layout = nullptr;
        for (const TagLayout &tl : grammar.layouts) {
            if (tl.tag == tag) {
                layout = &tl;
                break;
            }
        }
        if (!layout) break;
        const uint32_t n = be ? ((uint32_t)in[pos + 1] << 8) | in[pos + 2]
                              : (uint32_t)in[pos + 1] | ((uint32_t)in[pos + 2] << 8);
        if (!frame_len_ok(n)) break;
        size_t hdr = 3;
        uint8_t pad = 0;
        if (layout->has_pad) {
            if (pos + hdr >= len) break;
            pad = in[pos + hdr];
            if (pad > 15) break;
            ++hdr;
        }
        if (pos + hdr + n + pad > len) break;
        FrameRef f;
        f.payload_off = (uint32_t)(pos + hdr);
        f.payload_len = n;
        f.tag = tag;
        f.padctl = pad;
        f.has_padctl = layout->has_pad;
        frames.push_back(f);
        pos += hdr + n + pad;
        covered = pos;
    }
    ScanEval ev = eval_frame_sequence(frames, len, covered);
    if (ev.ok) {
        ev.score -= 0.12 * (double)grammar.layouts.size();
    }
    return ev;
}

struct RowRef {
    const uint8_t *ptr = nullptr;
    uint32_t len = 0;
};

inline double entropy_bytes(const std::vector<uint8_t> &v) noexcept {
    if (v.empty()) return 0.0;
    uint32_t cnt[256] = {};
    for (uint8_t b : v) ++cnt[b];
    double bits = 0.0;
    const double n = (double)v.size();
    for (uint32_t c : cnt) {
        if (!c) continue;
        const double p = (double)c / n;
        bits += -(double)c * std::log2(p);
    }
    return bits / 8.0;
}

inline double seq_order2_cost(const std::vector<std::pair<const uint8_t *, uint32_t>> &parts) {
    std::unordered_map<uint32_t, std::array<uint32_t, 256>> ctx;
    std::unordered_map<uint32_t, uint32_t> totals;
    for (const auto &part : parts) {
        uint32_t c = 0;
        unsigned have = 0;
        for (uint32_t i = 0; i < part.second; ++i) {
            const uint8_t b = part.first[i];
            if (have == 2) {
                ++ctx[c][b];
                ++totals[c];
            } else {
                ++have;
            }
            c = ((c << 8) | b) & 0xffffu;
        }
    }
    double bytes = 0.0;
    for (const auto &kv : totals) {
        const auto it = ctx.find(kv.first);
        if (it == ctx.end()) continue;
        const double n = (double)kv.second;
        double bits = 0.0;
        for (uint32_t x : it->second) {
            if (!x) continue;
            const double p = (double)x / n;
            bits += -(double)x * std::log2(p);
        }
        bytes += bits / 8.0;
    }
    return bytes;
}

struct SchemaInfer {
    const std::vector<RowRef> &rows;
    std::vector<uint32_t> sample;
    unsigned nodes = 0;
    static constexpr unsigned NODE_LIMIT = 420;

    explicit SchemaInfer(const std::vector<RowRef> &r) : rows(r) {
        const size_t n = std::min(rows.size(), SAMPLE_ROWS);
        sample.reserve(n);
        for (size_t i = 0; i < n; ++i) sample.push_back((uint32_t)i);
    }

    struct Cand {
        uint32_t gap = 0;
        double score = 0.0;
        double valid_ratio = 0.0;
        double end_ratio = 0.0;
        double printable_ratio = 0.0;
        std::vector<uint32_t> next_pos;
        std::vector<uint32_t> next_rows;
    };

    inline void eval_terminal(const std::vector<uint32_t> &ids, const std::vector<uint32_t> &pos,
                              uint32_t &complete, uint32_t &fixedw) const {
        complete = 0;
        fixedw = 0;
        uint32_t zero = 0;
        std::unordered_map<uint32_t, uint32_t> remhist;
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint32_t rem = rows[ids[i]].len - pos[i];
            zero += rem == 0;
            if (rem > 0 && rem <= MAX_FIXED_WIDTH) ++remhist[rem];
        }
        complete = zero;
        for (const auto &kv : remhist) {
            if (kv.second > complete) {
                complete = kv.second;
                fixedw = kv.first;
            }
        }
    }

    inline bool candidate_len(const std::vector<uint32_t> &ids, const std::vector<uint32_t> &pos,
                              uint32_t gap, Cand &cand) const {
        cand = Cand{};
        cand.gap = gap;
        uint32_t considered = 0;
        uint32_t valid = 0;
        uint32_t exact = 0;
        uint32_t printable = 0;
        uint32_t content_count = 0;
        uint64_t lensum = 0;
        uint32_t hist[256] = {};
        for (size_t i = 0; i < ids.size(); ++i) {
            const RowRef &r = rows[ids[i]];
            const uint32_t p = pos[i] + gap;
            if (p >= r.len) continue;
            ++considered;
            const uint32_t L = r.ptr[p];
            if (p + 1 + L > r.len) continue;
            ++valid;
            lensum += L;
            ++hist[L & 255];
            exact += p + 1 + L == r.len;
            const uint32_t inspect = std::min<uint32_t>(L, 16);
            for (uint32_t k = 0; k < inspect; ++k) {
                printable += printable_byte(r.ptr[p + 1 + k]);
                ++content_count;
            }
            cand.next_rows.push_back(ids[i]);
            cand.next_pos.push_back(p + 1 + L);
        }
        if (!valid || considered * 55 > (uint32_t)ids.size() * 100 || valid * 100 < considered * 55) return false;
        double h = 0.0;
        for (uint32_t c : hist) {
            if (!c) continue;
            const double p = (double)c / (double)valid;
            h -= p * std::log2(p);
        }
        cand.valid_ratio = (double)valid / (double)ids.size();
        cand.end_ratio = (double)exact / (double)valid;
        cand.printable_ratio = content_count ? (double)printable / (double)content_count : 0.0;
        const double mean = (double)lensum / (double)valid;
        cand.score = 4.0 * cand.valid_ratio + 1.5 * cand.printable_ratio + 0.8 * cand.end_ratio +
                     0.35 / (1.0 + h / 4.0) + 0.15 / (1.0 + mean / 64.0);
        return cand.printable_ratio >= 0.45 || cand.end_ratio >= 0.5;
    }

    std::pair<double, std::vector<SchemaOp>> rec(const std::vector<uint32_t> &ids,
                                                 const std::vector<uint32_t> &pos,
                                                 unsigned depth) {
        if (++nodes > NODE_LIMIT || ids.empty() || depth > MAX_SCHEMA_OPS) return {-1e100, {}};
        uint32_t term_complete = 0, term_fixed = 0;
        eval_terminal(ids, pos, term_complete, term_fixed);
        double best = (double)term_complete / (double)rows.size() +
                      0.002 * (double)ids.size() / (double)rows.size() - 0.002 * depth;
        std::vector<SchemaOp> bestops;
        if (term_fixed) {
            SchemaOp f;
            f.type = OP_FIXED;
            f.fixed_width = term_fixed;
            bestops.push_back(f);
        }

        std::vector<Cand> cands;
        for (uint32_t gap = 0; gap <= 64; ++gap) {
            Cand c;
            if (candidate_len(ids, pos, gap, c)) cands.push_back(std::move(c));
        }
        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
            return a.score > b.score;
        });
        const size_t keep = std::min<size_t>(cands.size(), 4);
        for (size_t ci = 0; ci < keep; ++ci) {
            const Cand &c = cands[ci];
            std::vector<SchemaOp> prefix;
            if (c.gap) {
                SchemaOp f;
                f.type = OP_FIXED;
                f.fixed_width = c.gap;
                prefix.push_back(f);
            }
            SchemaOp v;
            v.type = OP_LENFIELD;
            v.len_width = 1;
            prefix.push_back(v);
            auto sub = rec(c.next_rows, c.next_pos, depth + 1);
            if (sub.first <= -1e90) continue;
            const double score = sub.first + 0.010 * c.valid_ratio + 0.004 * c.end_ratio +
                                 0.002 * c.printable_ratio;
            if (score > best) {
                best = score;
                bestops = std::move(prefix);
                bestops.insert(bestops.end(), sub.second.begin(), sub.second.end());
            }
        }
        return {best, std::move(bestops)};
    }

    std::vector<SchemaOp> infer(double &score) {
        std::vector<uint32_t> pos(sample.size(), 0);
        auto r = rec(sample, pos, 0);
        score = r.first;
        std::vector<SchemaOp> ops = std::move(r.second);
        std::vector<SchemaOp> merged;
        bool have_len = false;
        for (const SchemaOp &op : ops) {
            if (op.type == OP_FIXED && op.fixed_width == 0) continue;
            if (op.type == OP_LENFIELD) have_len = true;
            if (!merged.empty() && op.type == OP_FIXED && merged.back().type == OP_FIXED) {
                merged.back().fixed_width += op.fixed_width;
            } else {
                merged.push_back(op);
            }
        }
        if (!have_len || merged.size() > MAX_SCHEMA_OPS) {
            score = -1e100;
            return {};
        }
        return merged;
    }
};

struct RowParse {
    bool valid = false;
    std::vector<uint32_t> fixed_off;
    std::vector<uint32_t> len_pos;
    std::vector<uint32_t> content_off;
    std::vector<uint32_t> content_len;
    std::vector<uint8_t> raw_mode;
};

inline bool parse_row_standard(const RowRef &r, const std::vector<SchemaOp> &ops, RowParse &out) {
    out = RowParse{};
    const size_t nops = ops.size();
    out.fixed_off.assign(nops, 0);
    out.len_pos.assign(nops, 0);
    out.content_off.assign(nops, 0);
    out.content_len.assign(nops, 0);
    out.raw_mode.assign(nops, 0);
    uint32_t pos = 0;
    for (size_t oi = 0; oi < nops; ++oi) {
        const SchemaOp &op = ops[oi];
        if (op.type == OP_FIXED) {
            if (op.fixed_width > r.len - pos) return false;
            out.fixed_off[oi] = pos;
            pos += op.fixed_width;
        } else {
            if (op.len_width != 1 || pos >= r.len) return false;
            out.len_pos[oi] = pos;
            const uint32_t L = r.ptr[pos];
            if (L > r.len - pos - 1) return false;
            out.content_off[oi] = pos + 1;
            out.content_len[oi] = L;
            pos += 1 + L;
        }
    }
    out.valid = pos == r.len;
    return out.valid;
}

inline bool reaches_final_len_boundary(const RowRef &r, const std::vector<SchemaOp> &ops,
                                       size_t final_op, uint32_t &pos) {
    pos = 0;
    for (size_t oi = 0; oi < final_op; ++oi) {
        const SchemaOp &op = ops[oi];
        if (op.type == OP_FIXED) {
            if (op.fixed_width > r.len - pos) return false;
            pos += op.fixed_width;
        } else {
            if (pos >= r.len) return false;
            const uint32_t L = r.ptr[pos];
            if (L > r.len - pos - 1) return false;
            pos += 1 + L;
        }
    }
    return pos <= r.len;
}

inline void infer_optional_raw_tail(const std::vector<RowRef> &rows, std::vector<SchemaOp> &ops) {
    if (ops.empty() || ops.back().type != OP_LENFIELD) return;
    const size_t final_op = ops.size() - 1;
    std::unordered_map<uint32_t, uint32_t> remhist;
    uint32_t invalid_at_final = 0;
    const size_t n = std::min(rows.size(), (size_t)2048);
    for (size_t i = 0; i < n; ++i) {
        RowParse rp;
        if (parse_row_standard(rows[i], ops, rp)) continue;
        uint32_t pos = 0;
        if (!reaches_final_len_boundary(rows[i], ops, final_op, pos)) continue;
        const uint32_t rem = rows[i].len - pos;
        if (!rem || rem > 255) continue;
        bool standard_exact = false;
        if (pos < rows[i].len) {
            const uint32_t L = rows[i].ptr[pos];
            standard_exact = 1 + L == rem;
        }
        if (!standard_exact) {
            ++invalid_at_final;
            ++remhist[rem];
        }
    }
    uint32_t bestrem = 0, bestn = 0;
    for (const auto &kv : remhist) {
        if (kv.second > bestn) {
            bestn = kv.second;
            bestrem = kv.first;
        }
    }
    if (bestrem && bestn >= 4 && bestn * 2 >= invalid_at_final) {
        ops.back().optional_raw_len = bestrem;
    }
}

inline bool parse_row(const RowRef &r, const std::vector<SchemaOp> &ops, RowParse &out) {
    out = RowParse{};
    const size_t nops = ops.size();
    out.fixed_off.assign(nops, 0);
    out.len_pos.assign(nops, 0);
    out.content_off.assign(nops, 0);
    out.content_len.assign(nops, 0);
    out.raw_mode.assign(nops, 0);
    uint32_t pos = 0;
    for (size_t oi = 0; oi < nops; ++oi) {
        const SchemaOp &op = ops[oi];
        if (op.type == OP_FIXED) {
            if (op.fixed_width > r.len - pos) return false;
            out.fixed_off[oi] = pos;
            pos += op.fixed_width;
        } else {
            if (op.len_width != 1 || pos >= r.len) return false;
            out.len_pos[oi] = pos;
            const uint32_t rem = r.len - pos;
            const uint32_t L = r.ptr[pos];
            const bool standard_fits = L <= rem - 1;
            const bool standard_exact_end = standard_fits && 1 + L == rem;
            const bool raw_possible = op.optional_raw_len != 0 && rem == op.optional_raw_len;
            bool raw = false;
            if (raw_possible && oi + 1 == nops && !standard_exact_end) raw = true;
            if (!raw && !standard_fits) return false;
            if (raw) {
                out.raw_mode[oi] = 1;
                out.content_off[oi] = pos;
                out.content_len[oi] = rem;
                pos = r.len;
            } else {
                out.content_off[oi] = pos + 1;
                out.content_len[oi] = L;
                pos += 1 + L;
            }
        }
    }
    out.valid = pos == r.len;
    return out.valid;
}

inline double positional_cost(const std::vector<std::pair<const uint8_t *, uint32_t>> &parts) {
    uint32_t maxlen = 0;
    for (const auto &p : parts) maxlen = std::max(maxlen, p.second);
    double cost = 0.0;
    std::vector<uint8_t> col;
    for (uint32_t j = 0; j < maxlen; ++j) {
        col.clear();
        for (const auto &p : parts) {
            if (j < p.second) col.push_back(p.first[j]);
        }
        cost += entropy_bytes(col);
    }
    return cost;
}

inline uint8_t choose_content_mode(const std::vector<std::pair<const uint8_t *, uint32_t>> &parts) {
    if (parts.empty()) return PLANE_ROWMAJOR;
    const double rowcost = seq_order2_cost(parts);
    const double poscost = positional_cost(parts);
    return rowcost * 1.08 < poscost ? PLANE_ROWMAJOR : PLANE_TRANSPOSE;
}

struct NumCand {
    bool ok = false;
    uint8_t type = PIECE_UINT;
    uint32_t col = 0;
    uint32_t width = 0;
    bool be = false;
    uint8_t coding = UINT_DIRECT;
    uint32_t dict_count = 0;
    double benefit = 0.0;
    double density = 0.0;
};

inline void analyze_num_candidate(const std::vector<std::pair<const uint8_t *, uint32_t>> &segs,
                                  uint32_t col, uint32_t width, bool be, NumCand &out) {
    if (width != 2 && width != 4 && width != 8) return;
    std::vector<uint64_t> vals;
    vals.reserve(segs.size());
    for (const auto &s : segs) {
        if (col + width > s.second) return;
        vals.push_back(load_uint(s.first + col, width, be));
    }
    const uint64_t rawcost = (uint64_t)width * vals.size();
    uint64_t direct = 0;
    for (uint64_t v : vals) direct += uv_size(v);
    uint64_t delta = vals.empty() ? 0 : zz_size(sign_extend_width(vals[0], width));
    for (size_t i = 1; i < vals.size(); ++i) {
        const uint64_t d = (vals[i] - vals[i - 1]) & width_mask(width);
        delta += zz_size(sign_extend_width(d, width));
    }
    uint64_t numcost = direct;
    uint8_t coding = UINT_DIRECT;
    if (delta * 5 < direct * 4) {
        numcost = delta;
        coding = UINT_DELTA;
    }

    std::vector<uint64_t> uniq = vals;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    uint64_t idxcost = 0;
    if (!uniq.empty()) {
        std::unordered_map<uint64_t, uint32_t> index;
        index.reserve(uniq.size() * 2);
        for (uint32_t i = 0; i < uniq.size(); ++i) index[uniq[i]] = i;
        for (uint64_t v : vals) idxcost += uv_size(index[v]);
    }
    const uint64_t dictcost = (uint64_t)uniq.size() * width + idxcost + uv_size(uniq.size());
    uint8_t type = PIECE_UINT;
    uint64_t bestcost = numcost;
    uint32_t dictn = 0;
    if (!uniq.empty() && dictcost < bestcost) {
        type = PIECE_DICT;
        bestcost = dictcost;
        dictn = (uint32_t)uniq.size();
    }
    const uint64_t priced = bestcost + 12;
    if (priced * 4 >= rawcost * 3) return;
    out.ok = true;
    out.type = type;
    out.col = col;
    out.width = width;
    out.be = be;
    out.coding = coding;
    out.dict_count = dictn;
    out.benefit = (double)rawcost - (double)priced;
    out.density = out.benefit / (double)width;
}

struct LenCodingChoice {
    uint8_t mode = PLANE_ROWMAJOR;
    uint32_t dict_count = 0;
};

inline LenCodingChoice choose_len_coding(const std::vector<std::pair<const uint8_t *, uint32_t>> &parts) {
    LenCodingChoice choice;
    if (parts.empty()) return choice;
    std::unordered_map<std::string, uint32_t> ids;
    ids.reserve(parts.size() * 2);
    uint64_t rawcost = 0;
    for (const auto &part : parts) {
        rawcost += part.second;
        std::string key((const char *)part.first, part.second);
        ids.try_emplace(std::move(key), (uint32_t)ids.size());
    }
    std::vector<std::string> uniq(ids.size());
    for (const auto &kv : ids) uniq[kv.second] = kv.first;
    uint64_t idxcost = 0;
    uint64_t storecost = 0;
    for (const auto &part : parts) {
        std::string key((const char *)part.first, part.second);
        idxcost += uv_size(ids[key]);
    }
    for (const std::string &x : uniq) storecost += uv_size(x.size()) + x.size();
    const uint64_t dictcost = storecost + idxcost + 16;
    if (!uniq.empty() && uniq.size() <= (1u << 24) && dictcost * 5 < rawcost * 4) {
        choice.mode = PLANE_DICT;
        choice.dict_count = (uint32_t)uniq.size();
        return choice;
    }
    choice.mode = choose_content_mode(parts);
    return choice;
}

inline void analyze_fixed_pieces(const std::vector<std::pair<const uint8_t *, uint32_t>> &segs,
                                 SchemaOp &op) {
    op.pieces.clear();
    if (op.fixed_width == 0 || op.fixed_width > MAX_FIXED_WIDTH || segs.size() < 32) {
        FixedPiece p;
        p.col = 0;
        p.width = op.fixed_width;
        op.pieces.push_back(p);
        return;
    }
    if (op.fixed_width >= 4) {
        std::unordered_map<std::string, uint32_t> ids;
        ids.reserve(segs.size() * 2);
        for (const auto &seg : segs) {
            std::string key((const char *)seg.first, op.fixed_width);
            ids.try_emplace(std::move(key), (uint32_t)ids.size());
        }
        uint64_t idxcost = 0;
        for (const auto &seg : segs) {
            std::string key((const char *)seg.first, op.fixed_width);
            idxcost += uv_size(ids[key]);
        }
        const uint64_t rawcost = (uint64_t)op.fixed_width * segs.size();
        const uint64_t dictcost = (uint64_t)ids.size() * op.fixed_width + idxcost + 16;
        if (!ids.empty() && ids.size() <= (1u << 24) && dictcost * 5 < rawcost * 2) {
            FixedPiece p;
            p.type = PIECE_BYTE_DICT;
            p.col = 0;
            p.width = op.fixed_width;
            p.dict_count = (uint32_t)ids.size();
            op.pieces.push_back(p);
            return;
        }
    }
    std::vector<NumCand> cands;
    for (uint32_t width : {2u, 4u, 8u}) {
        if (width > op.fixed_width) continue;
        for (uint32_t col = 0; col + width <= op.fixed_width; ++col) {
            for (bool be : {false, true}) {
                NumCand c;
                analyze_num_candidate(segs, col, width, be, c);
                if (c.ok) cands.push_back(c);
            }
        }
    }
    std::sort(cands.begin(), cands.end(), [](const NumCand &a, const NumCand &b) {
        if (a.density != b.density) return a.density > b.density;
        if (a.width != b.width) return a.width > b.width;
        return a.col < b.col;
    });
    std::vector<uint8_t> used(op.fixed_width, 0);
    std::vector<NumCand> selected;
    for (const NumCand &c : cands) {
        bool overlap = false;
        for (uint32_t i = 0; i < c.width; ++i) overlap = overlap || used[c.col + i] != 0;
        if (overlap) continue;
        for (uint32_t i = 0; i < c.width; ++i) used[c.col + i] = 1;
        selected.push_back(c);
        if (selected.size() >= MAX_FIELDS_PER_FIXED_RUN) break;
    }
    std::sort(selected.begin(), selected.end(), [](const NumCand &a, const NumCand &b) {
        return a.col < b.col;
    });
    uint32_t pos = 0;
    auto add_raw = [&](uint32_t col, uint32_t width) {
        if (!width) return;
        std::vector<std::pair<const uint8_t *, uint32_t>> rawparts;
        rawparts.reserve(segs.size());
        uint32_t printable = 0, total = 0;
        for (const auto &s : segs) {
            rawparts.push_back({s.first + col, width});
            for (uint32_t i = 0; i < width; ++i) {
                printable += printable_byte(s.first[col + i]);
                ++total;
            }
        }
        FixedPiece p;
        p.type = PIECE_RAW;
        p.col = col;
        p.width = width;
        const double pr = total ? (double)printable / (double)total : 0.0;
        p.plane_mode = pr > 0.82 ? PLANE_ROWMAJOR : PLANE_TRANSPOSE;
        op.pieces.push_back(p);
    };
    for (const NumCand &c : selected) {
        add_raw(pos, c.col - pos);
        FixedPiece p;
        p.type = c.type;
        p.col = c.col;
        p.width = c.width;
        p.be = c.be;
        p.coding = c.coding;
        p.dict_count = c.dict_count;
        op.pieces.push_back(p);
        pos = c.col + c.width;
    }
    add_raw(pos, op.fixed_width - pos);
    if (op.pieces.empty()) {
        FixedPiece p;
        p.width = op.fixed_width;
        op.pieces.push_back(p);
    }
}

inline bool tag_layout_for(const FrameGrammar &g, uint8_t tag, bool &has_pad) noexcept {
    for (const TagLayout &tl : g.layouts) {
        if (tl.tag == tag) {
            has_pad = tl.has_pad;
            return true;
        }
    }
    return false;
}

inline Detected detect(const uint8_t *in, size_t len) {
    Detected result;
    if (!quick_input_gate(in, len)) return result;

    struct Best {
        ScanEval ev;
        FrameGrammar grammar;
        std::vector<FrameRef> frames;
        size_t covered = 0;
    } best;

    auto consider = [&](const ScanEval &ev, const FrameGrammar &g,
                        const std::vector<FrameRef> &frames, size_t covered) {
        if (!ev.ok) return;
        if (!best.ev.ok || ev.score > best.ev.score) {
            best.ev = ev;
            best.grammar = g;
            best.frames = frames;
            best.covered = covered;
        }
    };

    for (uint8_t code : {LEN_U8, LEN_U16LE, LEN_U16BE, LEN_U32LE, LEN_U32BE, LEN_ULEB}) {
        for (bool pad : {false, true}) {
            if (code == LEN_ULEB && pad) continue;
            std::vector<FrameRef> frames;
            size_t covered = 0;
            ScanEval ev = scan_untagged_lenpref(in, len, code, pad, frames, covered);
            FrameGrammar g;
            g.kind = FRAME_LENPREF;
            g.tagged = false;
            g.len_width = code;
            g.untagged_pad = pad;
            consider(ev, g, frames, covered);
        }
    }

    for (bool be : {true, false}) {
        std::vector<TagScanState> states = tagged_beam_scan(in, std::min(len, SAMPLE_BYTES), be);
        for (const TagScanState &s : states) {
            FrameGrammar g;
            std::vector<FrameRef> frames;
            size_t covered = 0;
            ScanEval ev = parse_tagged_full(in, len, be, s, g, frames, covered);
            consider(ev, g, frames, covered);
        }
    }

    if (len >= SAMPLE_BYTES / 2) {
        const size_t n = std::min(len, SAMPLE_BYTES);
        uint32_t freq[256] = {};
        for (size_t i = 0; i < n; ++i) ++freq[in[i]];
        std::vector<uint8_t> dels;
        for (unsigned b = 0; b < 256; ++b) {
            if (freq[b] >= MIN_FRAMES) dels.push_back((uint8_t)b);
        }
        std::sort(dels.begin(), dels.end(), [&](uint8_t a, uint8_t z) {
            return freq[a] > freq[z];
        });
        if (dels.size() > 6) dels.resize(6);
        for (uint8_t d : dels) {
            std::vector<FrameRef> frames;
            size_t covered = 0;
            ScanEval ev = scan_delimited(in, len, d, frames, covered);
            ev.score -= 0.35;
            FrameGrammar g;
            g.kind = FRAME_DELIMITED;
            g.delimiter = d;
            consider(ev, g, frames, covered);
        }
    }

    if (!best.ev.ok || best.frames.size() < MIN_FRAMES || best.covered > UINT32_MAX) return result;

    std::vector<RowRef> rows;
    rows.reserve(best.frames.size());
    for (const FrameRef &f : best.frames) rows.push_back({in + f.payload_off, f.payload_len});
    SchemaInfer infer(rows);
    double schema_score = 0.0;
    std::vector<SchemaOp> ops = infer.infer(schema_score);
    if (ops.empty() || schema_score <= -1e90) return result;
    infer_optional_raw_tail(rows, ops);

    uint32_t valid = 0;
    for (const RowRef &r : rows) {
        RowParse rp;
        valid += parse_row(r, ops, rp) ? 1u : 0u;
    }
    if (valid * 100 < rows.size() * 82) return result;

    result.grammar = std::move(best.grammar);
    result.frames = std::move(best.frames);
    result.trailing_len = len > best.covered ? (uint32_t)(len - best.covered) : 0;
    result.ops = std::move(ops);
    result.valid_rows = valid;
    result.score = best.ev.score + schema_score;
    return result;
}

inline bool validate_detected(const Detected &det) noexcept {
    if (det.frames.size() < MIN_FRAMES || det.frames.size() > UINT32_MAX) return false;
    if (det.ops.empty() || det.ops.size() > MAX_SCHEMA_OPS) return false;
    bool lenop = false;
    for (const SchemaOp &op : det.ops) {
        if (op.type == OP_FIXED) {
            if (!op.fixed_width || op.fixed_width > MAX_FIXED_WIDTH ||
                op.pieces.size() > MAX_FIELDS_PER_FIXED_RUN * 2 + 1) return false;
        } else {
            lenop = true;
            if (op.len_width != 1 || op.optional_raw_len > 255) return false;
        }
    }
    return lenop;
}

inline void serialize_header(std::vector<uint8_t> &out, const Detected &det, uint32_t xfm_len) {
    out.push_back(PAYLOAD_TAG0);
    out.push_back(PAYLOAD_TAG1);
    out.push_back(PAYLOAD_VERSION);
    write_uv(out, det.grammar.kind);
    write_uv(out, det.grammar.tagged ? 1 : 0);
    write_uv(out, det.grammar.len_width);
    write_uv(out, det.grammar.untagged_pad ? 1 : 0);
    write_uv(out, det.grammar.delimiter);
    write_uv(out, det.grammar.layouts.size());
    for (const TagLayout &tl : det.grammar.layouts) {
        write_uv(out, tl.tag);
        write_uv(out, tl.has_pad ? 1 : 0);
    }
    write_uv(out, det.frames.size());
    write_uv(out, det.valid_rows);
    write_uv(out, det.trailing_len);
    write_uv(out, det.ops.size());
    for (const SchemaOp &op : det.ops) {
        write_uv(out, op.type);
        write_uv(out, op.fixed_width);
        write_uv(out, op.len_width);
        write_uv(out, op.optional_raw_len);
        write_uv(out, op.content_mode);
        write_uv(out, op.dict_count);
        write_uv(out, op.pieces.size());
        for (const FixedPiece &p : op.pieces) {
            write_uv(out, p.type);
            write_uv(out, p.col);
            write_uv(out, p.width);
            write_uv(out, p.be ? 1 : 0);
            write_uv(out, p.coding);
            write_uv(out, p.plane_mode);
            write_uv(out, p.dict_count);
        }
    }
    write_uv(out, xfm_len);
}

inline bool parse_header(const uint8_t *in, size_t in_len, PayloadInfo &info) noexcept {
    if (!in || in_len < 3 || in[0] != PAYLOAD_TAG0 || in[1] != PAYLOAD_TAG1 || in[2] != PAYLOAD_VERSION) return false;
    const uint8_t *p = in + 3;
    const uint8_t *end = in + in_len;
    uint64_t x = 0;
    info = PayloadInfo{};
    if (!read_uv(p, end, x) || x > FRAME_DELIMITED) return false;
    info.grammar.kind = (uint8_t)x;
    if (!read_uv(p, end, x) || x > 1) return false;
    info.grammar.tagged = x != 0;
    if (!read_uv(p, end, x) || x > LEN_ULEB) return false;
    info.grammar.len_width = (uint8_t)x;
    if (!read_uv(p, end, x) || x > 1) return false;
    info.grammar.untagged_pad = x != 0;
    if (!read_uv(p, end, x) || x > 255) return false;
    info.grammar.delimiter = (uint8_t)x;
    uint64_t nlayout = 0;
    if (!read_uv(p, end, nlayout) || nlayout > 16) return false;
    for (uint64_t i = 0; i < nlayout; ++i) {
        uint64_t tag = 0, pad = 0;
        if (!read_uv(p, end, tag) || tag > 255 || !read_uv(p, end, pad) || pad > 1) return false;
        info.grammar.layouts.push_back({(uint8_t)tag, pad != 0});
    }
    uint64_t rows = 0, valid = 0, trailing = 0, nops = 0;
    if (!read_uv(p, end, rows) || rows < MIN_FRAMES || rows > (1ULL << 28)) return false;
    if (!read_uv(p, end, valid) || valid > rows) return false;
    if (!read_uv(p, end, trailing) || trailing > UINT32_MAX) return false;
    if (!read_uv(p, end, nops) || !nops || nops > MAX_SCHEMA_OPS) return false;
    info.row_count = (uint32_t)rows;
    info.valid_rows = (uint32_t)valid;
    info.trailing_len = (uint32_t)trailing;
    bool have_lenop = false;
    for (uint64_t oi = 0; oi < nops; ++oi) {
        uint64_t type = 0, fixed_width = 0, len_width = 0, optional = 0, cmode = 0, dictn = 0, npieces = 0;
        if (!read_uv(p, end, type) || type > OP_LENFIELD) return false;
        if (!read_uv(p, end, fixed_width) || fixed_width > MAX_FIXED_WIDTH) return false;
        if (!read_uv(p, end, len_width) || len_width != 1) return false;
        if (!read_uv(p, end, optional) || optional > 255) return false;
        if (!read_uv(p, end, cmode) || cmode > PLANE_DICT) return false;
        if (!read_uv(p, end, dictn) || dictn > (1ULL << 24)) return false;
        if (!read_uv(p, end, npieces) || npieces > MAX_FIELDS_PER_FIXED_RUN * 2 + 1) return false;
        SchemaOp op;
        op.type = (uint8_t)type;
        op.fixed_width = (uint32_t)fixed_width;
        op.len_width = (uint32_t)len_width;
        op.optional_raw_len = (uint32_t)optional;
        op.content_mode = (uint8_t)cmode;
        op.dict_count = (uint32_t)dictn;
        if (op.type == OP_LENFIELD) have_lenop = true;
        if (op.type == OP_FIXED && op.dict_count != 0) return false;
        if (op.content_mode == PLANE_DICT && (op.type != OP_LENFIELD || !op.dict_count)) return false;
        if (op.type == OP_FIXED && (!op.fixed_width || !npieces)) return false;
        for (uint64_t pi = 0; pi < npieces; ++pi) {
            uint64_t pt = 0, col = 0, width = 0, be = 0, coding = 0, pmode = 0, dn = 0;
            if (!read_uv(p, end, pt) || pt > PIECE_BYTE_DICT) return false;
            if (!read_uv(p, end, col) || col > MAX_FIXED_WIDTH) return false;
            if (!read_uv(p, end, width) || !width || width > MAX_FIXED_WIDTH) return false;
            if (!read_uv(p, end, be) || be > 1) return false;
            if (!read_uv(p, end, coding) || coding > UINT_DELTA) return false;
            if (!read_uv(p, end, pmode) || pmode > PLANE_TRANSPOSE) return false;
            if (!read_uv(p, end, dn) || dn > (1ULL << 24)) return false;
            FixedPiece fp;
            fp.type = (uint8_t)pt;
            fp.col = (uint32_t)col;
            fp.width = (uint32_t)width;
            fp.be = be != 0;
            fp.coding = (uint8_t)coding;
            fp.plane_mode = (uint8_t)pmode;
            fp.dict_count = (uint32_t)dn;
            if (fp.col + fp.width > op.fixed_width) return false;
            if ((fp.type == PIECE_UINT || fp.type == PIECE_DICT) && fp.width != 2 && fp.width != 4 && fp.width != 8) return false;
            if ((fp.type == PIECE_DICT || fp.type == PIECE_BYTE_DICT) && !fp.dict_count) return false;
            op.pieces.push_back(fp);
        }
        info.ops.push_back(std::move(op));
    }
    if (!have_lenop) return false;
    uint64_t xfm = 0;
    if (!read_uv(p, end, xfm) || xfm == 0 || xfm > UINT32_MAX) return false;
    info.xfm_len = (uint32_t)xfm;
    info.header_len = (size_t)(p - in);
    return true;
}

inline void emit_uint_values(std::vector<uint8_t> &out, const std::vector<uint64_t> &vals,
                             unsigned width, uint8_t coding) {
    if (coding == UINT_DELTA) {
        int64_t prev = 0;
        for (size_t i = 0; i < vals.size(); ++i) {
            if (i == 0) {
                write_zz(out, sign_extend_width(vals[i], width));
            } else {
                const uint64_t d = (vals[i] - (uint64_t)prev) & width_mask(width);
                write_zz(out, sign_extend_width(d, width));
            }
            prev = (int64_t)vals[i];
        }
    } else {
        for (uint64_t v : vals) write_uv(out, v);
    }
}

inline bool read_uint_values(const uint8_t *&p, const uint8_t *end, size_t count,
                             unsigned width, uint8_t coding, std::vector<uint64_t> &vals) {
    vals.clear();
    vals.reserve(count);
    uint64_t prev = 0;
    for (size_t i = 0; i < count; ++i) {
        if (coding == UINT_DELTA) {
            int64_t z = 0;
            if (!read_zz(p, end, z)) return false;
            const uint64_t dz = (uint64_t)z & width_mask(width);
            const uint64_t v = i == 0 ? dz : ((prev + dz) & width_mask(width));
            vals.push_back(v);
            prev = v;
        } else {
            uint64_t v = 0;
            if (!read_uv(p, end, v) || v > width_mask(width)) return false;
            vals.push_back(v);
        }
    }
    return true;
}


// Dictionary index planes often repeat exactly across independently typed
// columns (for example an integer key and its decimal string rendering).  A
// sentinel index equal to dict_count, followed by a prior stream number,
// represents such a repeated plane in a few bytes.  Ordinary indexes remain
// strict dictionary members, so malformed references are bounded and rejected
// without any schema-specific knowledge.
inline void write_dict_index_stream(std::vector<uint8_t> &out, const std::vector<uint32_t> &indexes,
                                    uint32_t dict_count,
                                    std::vector<std::vector<uint32_t>> &streams) {
    uint32_t ref = UINT32_MAX;
    for (uint32_t i = 0; i < streams.size(); ++i) {
        if (streams[i] == indexes) {
            ref = i;
            break;
        }
    }
    if (ref != UINT32_MAX) {
        write_uv(out, dict_count);
        write_uv(out, ref);
    } else {
        for (uint32_t idx : indexes) write_uv(out, idx);
    }
    streams.push_back(indexes);
}

inline bool read_dict_index_stream(const uint8_t *&p, const uint8_t *end, size_t count,
                                   uint32_t dict_count,
                                   std::vector<std::vector<uint32_t>> &streams,
                                   std::vector<uint32_t> &out) {
    out.clear();
    out.reserve(count);
    if (!count) {
        streams.push_back(out);
        return true;
    }
    uint64_t first = 0;
    if (!read_uv(p, end, first)) return false;
    if (first == dict_count) {
        uint64_t ref = 0;
        if (!read_uv(p, end, ref) || ref >= streams.size() || streams[(size_t)ref].size() != count) return false;
        out = streams[(size_t)ref];
    } else {
        if (first >= dict_count) return false;
        out.push_back((uint32_t)first);
        for (size_t k = 1; k < count; ++k) {
            uint64_t idx = 0;
            if (!read_uv(p, end, idx) || idx >= dict_count) return false;
            out.push_back((uint32_t)idx);
        }
    }
    streams.push_back(out);
    return true;
}

inline bool build_transform(const uint8_t *in, size_t len, Detected &det,
                            std::vector<uint8_t> &xfm) {
    if (!in || !validate_detected(det)) return false;
    const size_t nrows = det.frames.size();
    std::vector<RowRef> rows;
    rows.reserve(nrows);
    uint64_t payload_sum = 0;
    for (const FrameRef &f : det.frames) {
        if ((uint64_t)f.payload_off + f.payload_len > len) return false;
        rows.push_back({in + f.payload_off, f.payload_len});
        payload_sum += f.payload_len;
    }

    std::vector<RowParse> parses(nrows);
    std::vector<uint32_t> valid_ids;
    valid_ids.reserve(nrows);
    for (size_t i = 0; i < nrows; ++i) {
        if (parse_row(rows[i], det.ops, parses[i])) {
            valid_ids.push_back((uint32_t)i);
        } else {
        }
    }
    if (valid_ids.size() != det.valid_rows || valid_ids.size() * 100 < nrows * 82) return false;

    // Infer adaptive byte-plane and integer/dictionary codings after the row
    // grammar is known.  The coding choice is part of the serialized schema.
    for (size_t oi = 0; oi < det.ops.size(); ++oi) {
        SchemaOp &op = det.ops[oi];
        if (op.type == OP_FIXED) {
            std::vector<std::pair<const uint8_t *, uint32_t>> segs;
            const size_t ns = std::min<size_t>(valid_ids.size(), 384);
            segs.reserve(ns);
            for (size_t k = 0; k < ns; ++k) {
                const uint32_t rowid = valid_ids[k];
                segs.push_back({rows[rowid].ptr + parses[rowid].fixed_off[oi], op.fixed_width});
            }
            analyze_fixed_pieces(segs, op);
        } else {
            std::vector<std::pair<const uint8_t *, uint32_t>> parts;
            const size_t ns = std::min<size_t>(valid_ids.size(), 384);
            parts.reserve(ns);
            for (size_t k = 0; k < ns; ++k) {
                const uint32_t rowid = valid_ids[k];
                parts.push_back({rows[rowid].ptr + parses[rowid].content_off[oi],
                                 parses[rowid].content_len[oi]});
            }
            const LenCodingChoice lc = choose_len_coding(parts);
            op.content_mode = lc.mode;
            op.dict_count = lc.dict_count;
        }
    }

    xfm.clear();
    xfm.reserve(payload_sum + nrows * 4 + 1024);

    if (det.grammar.kind == FRAME_LENPREF && det.grammar.tagged) {
        for (const FrameRef &f : det.frames) xfm.push_back(f.tag);
    }
    if (det.grammar.kind == FRAME_LENPREF) {
        for (const FrameRef &f : det.frames) if (f.has_padctl) xfm.push_back(f.padctl);
        for (const FrameRef &f : det.frames) {
            if (!f.has_padctl || !f.padctl) continue;
            const size_t pos = (size_t)f.payload_off + f.payload_len;
            if (pos + f.padctl > len) return false;
            xfm.insert(xfm.end(), in + pos, in + pos + f.padctl);
        }
    }

    const size_t exc_bits_len = (nrows + 7) / 8;
    const size_t exc_bits_pos = xfm.size();
    xfm.resize(xfm.size() + exc_bits_len, 0);
    for (size_t i = 0; i < nrows; ++i) {
        if (!parses[i].valid) {
            xfm[exc_bits_pos + i / 8] |= (uint8_t)(1u << (i & 7));
            write_uv(xfm, rows[i].len);
        }
    }

    std::vector<size_t> lenops;
    for (size_t oi = 0; oi < det.ops.size(); ++oi) {
        if (det.ops[oi].type == OP_LENFIELD) lenops.push_back(oi);
    }
    for (size_t oi : lenops) {
        if (!det.ops[oi].optional_raw_len) continue;
        const size_t bitpos = xfm.size();
        xfm.resize(xfm.size() + (valid_ids.size() + 7) / 8, 0);
        for (size_t k = 0; k < valid_ids.size(); ++k) {
            const uint32_t rowid = valid_ids[k];
            if (parses[rowid].raw_mode[oi]) xfm[bitpos + k / 8] |= (uint8_t)(1u << (k & 7));
        }
    }
    std::vector<std::vector<uint32_t>> dict_index_streams;
    for (size_t oi : lenops) {
        SchemaOp &op = det.ops[oi];
        if (op.content_mode == PLANE_DICT) {
            std::unordered_map<std::string, uint32_t> ids;
            ids.reserve(valid_ids.size() * 2);
            for (uint32_t rowid : valid_ids) {
                const uint8_t *base = rows[rowid].ptr + parses[rowid].content_off[oi];
                std::string key((const char *)base, parses[rowid].content_len[oi]);
                ids.try_emplace(std::move(key), (uint32_t)ids.size());
            }
            std::vector<std::string> uniq(ids.size());
            for (const auto &kv : ids) uniq[kv.second] = kv.first;
            op.dict_count = (uint32_t)uniq.size();
            for (const std::string &x : uniq) {
                write_uv(xfm, x.size());
                xfm.insert(xfm.end(), x.begin(), x.end());
            }
            std::vector<uint32_t> indexes;
            indexes.reserve(valid_ids.size());
            for (uint32_t rowid : valid_ids) {
                const uint8_t *base = rows[rowid].ptr + parses[rowid].content_off[oi];
                std::string key((const char *)base, parses[rowid].content_len[oi]);
                indexes.push_back(ids[key]);
            }
            write_dict_index_stream(xfm, indexes, op.dict_count, dict_index_streams);
        } else {
            for (uint32_t rowid : valid_ids) {
                if (!parses[rowid].raw_mode[oi]) {
                    xfm.push_back(rows[rowid].ptr[parses[rowid].len_pos[oi]]);
                }
            }
        }
    }

    for (size_t oi = 0; oi < det.ops.size(); ++oi) {
        SchemaOp &op = det.ops[oi];
        if (op.type == OP_FIXED) {
            for (FixedPiece &piece : op.pieces) {
                if (piece.type == PIECE_BYTE_DICT) {
                    std::unordered_map<std::string, uint32_t> ids;
                    ids.reserve(valid_ids.size() * 2);
                    for (uint32_t rowid : valid_ids) {
                        const uint8_t *base = rows[rowid].ptr + parses[rowid].fixed_off[oi] + piece.col;
                        std::string key((const char *)base, piece.width);
                        ids.try_emplace(std::move(key), (uint32_t)ids.size());
                    }
                    std::vector<std::string> uniq(ids.size());
                    for (const auto &kv : ids) uniq[kv.second] = kv.first;
                    if (uniq.empty() || uniq.size() > UINT32_MAX) return false;
                    piece.dict_count = (uint32_t)uniq.size();
                    for (const std::string &x : uniq) xfm.insert(xfm.end(), x.begin(), x.end());
                    std::vector<uint32_t> indexes;
                    indexes.reserve(valid_ids.size());
                    for (uint32_t rowid : valid_ids) {
                        const uint8_t *base = rows[rowid].ptr + parses[rowid].fixed_off[oi] + piece.col;
                        std::string key((const char *)base, piece.width);
                        indexes.push_back(ids[key]);
                    }
                    write_dict_index_stream(xfm, indexes, piece.dict_count, dict_index_streams);
                } else if (piece.type == PIECE_RAW) {
                    if (piece.plane_mode == PLANE_ROWMAJOR) {
                        for (uint32_t rowid : valid_ids) {
                            const uint8_t *base = rows[rowid].ptr + parses[rowid].fixed_off[oi] + piece.col;
                            xfm.insert(xfm.end(), base, base + piece.width);
                        }
                    } else {
                        for (uint32_t j = 0; j < piece.width; ++j) {
                            for (uint32_t rowid : valid_ids) {
                                xfm.push_back(rows[rowid].ptr[parses[rowid].fixed_off[oi] + piece.col + j]);
                            }
                        }
                    }
                } else {
                    std::vector<uint64_t> vals;
                    vals.reserve(valid_ids.size());
                    for (uint32_t rowid : valid_ids) {
                        const uint8_t *base = rows[rowid].ptr + parses[rowid].fixed_off[oi] + piece.col;
                        vals.push_back(load_uint(base, piece.width, piece.be));
                    }
                    if (piece.type == PIECE_DICT) {
                        std::vector<uint64_t> uniq;
                        std::unordered_map<uint64_t, uint32_t> index;
                        uniq.reserve(vals.size());
                        index.reserve(vals.size() * 2);
                        std::vector<uint32_t> indexes;
                        indexes.reserve(vals.size());
                        for (uint64_t v : vals) {
                            auto r = index.try_emplace(v, (uint32_t)uniq.size());
                            if (r.second) uniq.push_back(v);
                            indexes.push_back(r.first->second);
                        }
                        if (uniq.empty() || uniq.size() > UINT32_MAX) return false;
                        piece.dict_count = (uint32_t)uniq.size();
                        for (uint64_t v : uniq) {
                            uint8_t tmp[8];
                            store_uint(tmp, v, piece.width, piece.be);
                            xfm.insert(xfm.end(), tmp, tmp + piece.width);
                        }
                        write_dict_index_stream(xfm, indexes, piece.dict_count, dict_index_streams);
                    } else {
                        emit_uint_values(xfm, vals, piece.width, piece.coding);
                    }
                }
            }
        } else {
            uint32_t maxlen = 0;
            for (uint32_t rowid : valid_ids) maxlen = std::max(maxlen, parses[rowid].content_len[oi]);
            if (op.content_mode == PLANE_DICT) {
                // The dictionary entries and row indexes were serialized with the length planes.
            } else if (op.content_mode == PLANE_ROWMAJOR) {
                for (uint32_t rowid : valid_ids) {
                    const uint8_t *base = rows[rowid].ptr + parses[rowid].content_off[oi];
                    xfm.insert(xfm.end(), base, base + parses[rowid].content_len[oi]);
                }
            } else {
                for (uint32_t j = 0; j < maxlen; ++j) {
                    for (uint32_t rowid : valid_ids) {
                        if (j < parses[rowid].content_len[oi]) {
                            xfm.push_back(rows[rowid].ptr[parses[rowid].content_off[oi] + j]);
                        }
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < nrows; ++i) {
        if (!parses[i].valid) xfm.insert(xfm.end(), rows[i].ptr, rows[i].ptr + rows[i].len);
    }
    if (det.trailing_len) {
        if (det.trailing_len > len) return false;
        xfm.insert(xfm.end(), in + len - det.trailing_len, in + len);
    }
    return !xfm.empty() && xfm.size() <= UINT32_MAX;
}

inline bool inverse_transform(const uint8_t *xfm, size_t xfm_len, size_t raw_len,
                              const PayloadInfo &info, uint8_t *out) {
    if (!xfm || !out || info.row_count < MIN_FRAMES) return false;
    if ((uint64_t)info.row_count > (uint64_t)raw_len + 1) return false;
    const uint8_t *p = xfm;
    const uint8_t *end = xfm + xfm_len;
    const size_t nrows = info.row_count;

    std::vector<uint8_t> tags(nrows, 0);
    if (info.grammar.kind == FRAME_LENPREF && info.grammar.tagged) {
        if ((size_t)(end - p) < nrows) return false;
        std::memcpy(tags.data(), p, nrows);
        p += nrows;
    }
    std::vector<uint8_t> padctl;
    std::vector<uint8_t> padbytes;
    if (info.grammar.kind == FRAME_LENPREF) {
        std::vector<bool> haspad(nrows, false);
        size_t nctl = 0;
        for (size_t i = 0; i < nrows; ++i) {
            bool hp = false;
            if (info.grammar.tagged) {
                if (!tag_layout_for(info.grammar, tags[i], hp)) return false;
            } else {
                hp = info.grammar.untagged_pad;
            }
            haspad[i] = hp;
            nctl += hp;
        }
        if ((size_t)(end - p) < nctl) return false;
        padctl.assign(p, p + nctl);
        p += nctl;
        uint64_t npad = 0;
        for (uint8_t x : padctl) npad += x;
        if ((uint64_t)(end - p) < npad) return false;
        padbytes.assign(p, p + npad);
        p += npad;
    }

    const size_t excbits_len = (nrows + 7) / 8;
    if ((size_t)(end - p) < excbits_len) return false;
    const uint8_t *excbits = p;
    p += excbits_len;
    std::vector<uint8_t> is_exception(nrows, 0);
    std::vector<uint32_t> exception_len;
    size_t valid_count = 0;
    for (size_t i = 0; i < nrows; ++i) {
        is_exception[i] = (excbits[i / 8] >> (i & 7)) & 1;
        if (is_exception[i]) {
            uint64_t n = 0;
            if (!read_uv(p, end, n) || n > MAX_FRAME_PAYLOAD) return false;
            exception_len.push_back((uint32_t)n);
        } else {
            ++valid_count;
        }
    }
    if (valid_count != info.valid_rows) return false;

    std::vector<size_t> lenops;
    for (size_t oi = 0; oi < info.ops.size(); ++oi) {
        if (info.ops[oi].type == OP_LENFIELD) lenops.push_back(oi);
    }
    std::vector<std::vector<uint8_t>> rawmode(info.ops.size());
    for (size_t oi : lenops) {
        rawmode[oi].assign(valid_count, 0);
        if (!info.ops[oi].optional_raw_len) continue;
        const size_t nb = (valid_count + 7) / 8;
        if ((size_t)(end - p) < nb) return false;
        for (size_t k = 0; k < valid_count; ++k) {
            rawmode[oi][k] = (p[k / 8] >> (k & 7)) & 1;
        }
        p += nb;
    }
    std::vector<std::vector<uint32_t>> dict_index_streams;
    std::vector<std::vector<uint32_t>> content_len(info.ops.size());
    std::vector<std::vector<std::vector<uint8_t>>> len_dicts(info.ops.size());
    std::vector<std::vector<uint32_t>> len_dict_index(info.ops.size());
    for (size_t oi : lenops) {
        content_len[oi].reserve(valid_count);
        if (info.ops[oi].content_mode == PLANE_DICT) {
            auto &dict = len_dicts[oi];
            auto &indexes = len_dict_index[oi];
            dict.reserve(info.ops[oi].dict_count);
            indexes.reserve(valid_count);
            for (uint32_t z = 0; z < info.ops[oi].dict_count; ++z) {
                uint64_t n = 0;
                if (!read_uv(p, end, n) || n > 255 || (uint64_t)(end - p) < n) return false;
                dict.emplace_back(p, p + n);
                p += n;
            }
            if (!read_dict_index_stream(p, end, valid_count, (uint32_t)dict.size(), dict_index_streams, indexes)) return false;
            for (uint32_t idx : indexes) {
                content_len[oi].push_back((uint32_t)dict[(size_t)idx].size());
            }
        } else {
            for (size_t k = 0; k < valid_count; ++k) {
                if (rawmode[oi][k]) {
                    content_len[oi].push_back(info.ops[oi].optional_raw_len);
                } else {
                    if (p >= end) return false;
                    content_len[oi].push_back(*p++);
                }
            }
        }
    }

    std::vector<uint32_t> valid_ids;
    valid_ids.reserve(valid_count);
    std::vector<uint32_t> rowlen(nrows, 0);
    size_t exidx = 0;
    for (size_t i = 0; i < nrows; ++i) {
        if (is_exception[i]) {
            rowlen[i] = exception_len[exidx++];
            continue;
        }
        const uint32_t k = (uint32_t)valid_ids.size();
        valid_ids.push_back((uint32_t)i);
        uint64_t n = 0;
        for (size_t oi = 0; oi < info.ops.size(); ++oi) {
            const SchemaOp &op = info.ops[oi];
            if (op.type == OP_FIXED) n += op.fixed_width;
            else n += (rawmode[oi][k] ? 0 : 1) + content_len[oi][k];
        }
        if (!n || n > MAX_FRAME_PAYLOAD) return false;
        rowlen[i] = (uint32_t)n;
    }

    std::vector<std::vector<uint8_t>> rows(nrows);
    for (size_t i = 0; i < nrows; ++i) rows[i].resize(rowlen[i]);
    std::vector<std::vector<uint32_t>> positions(nrows, std::vector<uint32_t>(info.ops.size(), 0));
    for (size_t vi = 0; vi < valid_ids.size(); ++vi) {
        const uint32_t rowid = valid_ids[vi];
        uint32_t pos = 0;
        for (size_t oi = 0; oi < info.ops.size(); ++oi) {
            positions[rowid][oi] = pos;
            const SchemaOp &op = info.ops[oi];
            if (op.type == OP_FIXED) pos += op.fixed_width;
            else pos += (rawmode[oi][vi] ? 0 : 1) + content_len[oi][vi];
        }
        if (pos != rowlen[rowid]) return false;
    }

    for (size_t oi = 0; oi < info.ops.size(); ++oi) {
        const SchemaOp &op = info.ops[oi];
        if (op.type == OP_FIXED) {
            uint32_t covered = 0;
            for (const FixedPiece &piece : op.pieces) covered += piece.width;
            if (covered != op.fixed_width) return false;
            for (const FixedPiece &piece : op.pieces) {
                if (piece.type == PIECE_BYTE_DICT) {
                    const uint64_t dictbytes = (uint64_t)piece.dict_count * piece.width;
                    if ((uint64_t)(end - p) < dictbytes) return false;
                    std::vector<std::vector<uint8_t>> dict(piece.dict_count);
                    for (uint32_t z = 0; z < piece.dict_count; ++z) {
                        dict[z].assign(p, p + piece.width);
                        p += piece.width;
                    }
                    std::vector<uint32_t> indexes;
                    if (!read_dict_index_stream(p, end, valid_ids.size(), (uint32_t)dict.size(),
                                                dict_index_streams, indexes)) return false;
                    for (size_t vi = 0; vi < valid_ids.size(); ++vi) {
                        const uint32_t rowid = valid_ids[vi];
                        uint8_t *dst = rows[rowid].data() + positions[rowid][oi] + piece.col;
                        std::memcpy(dst, dict[(size_t)indexes[vi]].data(), piece.width);
                    }
                } else if (piece.type == PIECE_RAW) {
                    if (piece.plane_mode == PLANE_ROWMAJOR) {
                        for (size_t vi = 0; vi < valid_ids.size(); ++vi) {
                            if ((size_t)(end - p) < piece.width) return false;
                            const uint32_t rowid = valid_ids[vi];
                            uint8_t *dst = rows[rowid].data() + positions[rowid][oi] + piece.col;
                            std::memcpy(dst, p, piece.width);
                            p += piece.width;
                        }
                    } else {
                        for (uint32_t j = 0; j < piece.width; ++j) {
                            for (size_t vi = 0; vi < valid_ids.size(); ++vi) {
                                if (p >= end) return false;
                                const uint32_t rowid = valid_ids[vi];
                                rows[rowid][positions[rowid][oi] + piece.col + j] = *p++;
                            }
                        }
                    }
                } else {
                    std::vector<uint64_t> vals;
                    if (piece.type == PIECE_DICT) {
                        const uint64_t dictbytes = (uint64_t)piece.dict_count * piece.width;
                        if ((uint64_t)(end - p) < dictbytes) return false;
                        std::vector<uint64_t> dict(piece.dict_count);
                        for (uint32_t z = 0; z < piece.dict_count; ++z) {
                            dict[z] = load_uint(p, piece.width, piece.be);
                            p += piece.width;
                        }
                        std::vector<uint32_t> indexes;
                        if (!read_dict_index_stream(p, end, valid_ids.size(), (uint32_t)dict.size(),
                                                    dict_index_streams, indexes)) return false;
                        vals.reserve(valid_ids.size());
                        for (uint32_t idx : indexes) vals.push_back(dict[(size_t)idx]);
                    } else {
                        if (!read_uint_values(p, end, valid_ids.size(), piece.width, piece.coding, vals)) return false;
                    }
                    for (size_t vi = 0; vi < valid_ids.size(); ++vi) {
                        const uint32_t rowid = valid_ids[vi];
                        store_uint(rows[rowid].data() + positions[rowid][oi] + piece.col,
                                   vals[vi], piece.width, piece.be);
                    }
                }
            }
        } else {
            uint32_t maxlen = 0;
            for (uint32_t n : content_len[oi]) maxlen = std::max(maxlen, n);
            if (op.content_mode == PLANE_DICT) {
                for (size_t vi = 0; vi < valid_ids.size(); ++vi) {
                    const uint32_t rowid = valid_ids[vi];
                    const auto &entry = len_dicts[oi][len_dict_index[oi][vi]];
                    uint8_t *dst = rows[rowid].data() + positions[rowid][oi] + (rawmode[oi][vi] ? 0 : 1);
                    if (entry.size() != content_len[oi][vi]) return false;
                    std::memcpy(dst, entry.data(), entry.size());
                }
            } else if (op.content_mode == PLANE_ROWMAJOR) {
                for (size_t vi = 0; vi < valid_ids.size(); ++vi) {
                    const uint32_t n = content_len[oi][vi];
                    if ((size_t)(end - p) < n) return false;
                    const uint32_t rowid = valid_ids[vi];
                    uint8_t *dst = rows[rowid].data() + positions[rowid][oi] + (rawmode[oi][vi] ? 0 : 1);
                    std::memcpy(dst, p, n);
                    p += n;
                }
            } else {
                for (uint32_t j = 0; j < maxlen; ++j) {
                    for (size_t vi = 0; vi < valid_ids.size(); ++vi) {
                        if (j >= content_len[oi][vi]) continue;
                        if (p >= end) return false;
                        const uint32_t rowid = valid_ids[vi];
                        rows[rowid][positions[rowid][oi] + (rawmode[oi][vi] ? 0 : 1) + j] = *p++;
                    }
                }
            }
            for (size_t vi = 0; vi < valid_ids.size(); ++vi) {
                if (!rawmode[oi][vi]) {
                    const uint32_t rowid = valid_ids[vi];
                    rows[rowid][positions[rowid][oi]] = (uint8_t)content_len[oi][vi];
                }
            }
        }
    }

    exidx = 0;
    for (size_t i = 0; i < nrows; ++i) {
        if (!is_exception[i]) continue;
        const uint32_t n = exception_len[exidx++];
        if ((size_t)(end - p) < n) return false;
        std::memcpy(rows[i].data(), p, n);
        p += n;
    }
    if ((size_t)(end - p) != info.trailing_len) return false;
    const uint8_t *trailing = p;
    p += info.trailing_len;

    size_t opos = 0;
    size_t padctl_index = 0;
    size_t padbyte_index = 0;
    for (size_t i = 0; i < nrows; ++i) {
        if (opos + rows[i].size() + 16 > raw_len + 32) return false;
        if (info.grammar.kind == FRAME_LENPREF) {
            bool hp = false;
            if (info.grammar.tagged) {
                if (opos >= raw_len) return false;
                out[opos++] = tags[i];
                if (!tag_layout_for(info.grammar, tags[i], hp)) return false;
            } else {
                hp = info.grammar.untagged_pad;
            }
            std::vector<uint8_t> lb;
            write_lenpref_value(lb, info.grammar.len_width, (uint32_t)rows[i].size());
            if (opos + lb.size() + rows[i].size() > raw_len + 32) return false;
            std::memcpy(out + opos, lb.data(), lb.size());
            opos += lb.size();
            uint8_t ctl = 0;
            if (hp) {
                if (padctl_index >= padctl.size()) return false;
                ctl = padctl[padctl_index++];
                if (opos >= raw_len) return false;
                out[opos++] = ctl;
            }
            if (opos + rows[i].size() + ctl > raw_len) return false;
            std::memcpy(out + opos, rows[i].data(), rows[i].size());
            opos += rows[i].size();
            if (ctl) {
                if (padbyte_index + ctl > padbytes.size()) return false;
                std::memcpy(out + opos, padbytes.data() + padbyte_index, ctl);
                padbyte_index += ctl;
                opos += ctl;
            }
        } else {
            if (opos + rows[i].size() + 1 > raw_len) return false;
            std::memcpy(out + opos, rows[i].data(), rows[i].size());
            opos += rows[i].size();
            out[opos++] = info.grammar.delimiter;
        }
    }
    if (padctl_index != padctl.size() || padbyte_index != padbytes.size()) return false;
    if (opos + info.trailing_len != raw_len) return false;
    if (info.trailing_len) std::memcpy(out + opos, trailing, info.trailing_len);
    opos += info.trailing_len;
    return opos == raw_len && p == end;
}

} // namespace pipr_fusion::varrec
