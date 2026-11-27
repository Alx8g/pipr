#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pipr_jpeg.hpp"
#include "pipr_pdf_flate.hpp"
#include "pipr_gif.hpp"

namespace pipr_filters {

#ifndef PIPR_FILTERS_ARM_ADRP_DEFAULT
#define PIPR_FILTERS_ARM_ADRP_DEFAULT 0
#endif

struct Options {
    bool enable_base64 = true;
    bool enable_executable = true;
    bool enable_media = true;
    bool enable_json = true;
    bool enable_hex = true;
    bool arm64_adrp = PIPR_FILTERS_ARM_ADRP_DEFAULT != 0;
    bool self_verify = true;
    size_t min_base64_chars = 256;
};

struct Stats {
    size_t base64_spans = 0;
    size_t base64_encoded_bytes = 0;
    size_t base64_decoded_bytes = 0;
    size_t executable_ranges = 0;
    size_t executable_bytes = 0;
    size_t x86_branch_conversions = 0;
    size_t arm_branch_conversions = 0;
    size_t adrp_conversions = 0;
    size_t media_items = 0;
    size_t media_bytes = 0;
    size_t jpeg_items = 0;
    size_t jpeg_bytes = 0;
    size_t embedded_jpeg_items = 0;
    size_t embedded_jpeg_bytes = 0;
    size_t raw_image_items = 0;
    size_t raw_image_bytes = 0;
    size_t csv_rows = 0;
    size_t csv_columns = 0;
    size_t wav2_blocks = 0;
    size_t wav2_lpc12_blocks = 0;
    size_t audio3_rice_blocks = 0;
    size_t hex_spans = 0;
    size_t hex_encoded_bytes = 0;
    size_t hex_decoded_bytes = 0;
    size_t raw_image2_items = 0;
    size_t raw_image2_bytes = 0;
    size_t pdf_flate_streams_excluded = 0;
    size_t gif_items = 0;
    size_t gif_bytes = 0;
    size_t gif_images = 0;
    size_t gif_pixels = 0;
    size_t json_items = 0;
    size_t json_regular_items = 0;
    size_t json_value_columns = 0;
};

struct ApplyResult {
    std::vector<uint8_t> data;
    std::vector<uint8_t> metadata;
    Stats stats;
    bool active() const noexcept { return !metadata.empty(); }
};

namespace detail {

static constexpr uint32_t META_MAGIC = 0x5046494cu;
static constexpr uint64_t META_VERSION = 1;
static constexpr uint64_t OP_BASE64 = 1;
static constexpr uint64_t OP_EXEC = 2;
static constexpr uint64_t OP_WAV = 3;
static constexpr uint64_t OP_RGB = 4;
static constexpr uint64_t OP_CSV = 5;
static constexpr uint64_t OP_JPEG = 6;
static constexpr uint64_t OP_JSON = 7;
static constexpr uint64_t OP_B64V2 = 8;
static constexpr uint64_t OP_WAV2 = 9;
static constexpr uint64_t OP_RAW_IMAGE = 10;
static constexpr uint64_t OP_EMBED_JPEG = 11;
static constexpr uint64_t OP_AUDIO_V3 = 12;
static constexpr uint64_t OP_HEX = 13;
static constexpr uint64_t OP_RAW_IMAGE2 = 14;
static constexpr uint64_t OP_EMBED_FLATE = 15;
static constexpr uint64_t OP_GIF = 16;
static constexpr uint32_t ARCH_X86 = 1;
static constexpr uint32_t ARCH_ARM64 = 2;

inline void put_uvar(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

inline bool get_uvar(const uint8_t *&p, const uint8_t *end, uint64_t &v) {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0;; ++i) {
        if (p >= end || i == 10) return false;
        const uint8_t x = *p++;
        if (i == 9 && x > 1) return false;
        v |= (uint64_t)(x & 0x7f) << shift;
        if (!(x & 0x80)) return true;
        shift += 7;
    }
}

inline bool add_leq(uint64_t a, uint64_t b, uint64_t limit) {
    return a <= limit && b <= limit - a;
}

inline bool bounded3(uint64_t base, uint64_t off, uint64_t len, uint64_t limit) {
    return base <= limit && off <= limit - base && len <= limit - base - off;
}

inline uint16_t le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
inline uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
inline uint64_t le64(const uint8_t *p) {
    return (uint64_t)le32(p) | ((uint64_t)le32(p + 4) << 32);
}
inline uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
inline uint16_t rd16(const uint8_t *p, bool little) {
    return little ? le16(p) : (uint16_t)((uint16_t)p[1] | ((uint16_t)p[0] << 8));
}
inline uint32_t rd32(const uint8_t *p, bool little) {
    return little ? le32(p) : be32(p);
}
inline uint64_t rd64(const uint8_t *p, bool little) {
    return little ? le64(p) : (((uint64_t)be32(p) << 32) | be32(p + 4));
}

inline int b64_value(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

inline constexpr std::array<uint8_t, 256> B64_CORE_TABLE = [] {
    std::array<uint8_t, 256> t{};
    for (unsigned c = 'A'; c <= 'Z'; ++c) t[c] = 1;
    for (unsigned c = 'a'; c <= 'z'; ++c) t[c] = 1;
    for (unsigned c = '0'; c <= '9'; ++c) t[c] = 1;
    t[(unsigned)'+'] = 1;
    t[(unsigned)'/'] = 1;
    return t;
}();

inline bool b64_core_char(uint8_t c) { return B64_CORE_TABLE[c] != 0; }

inline uint64_t b64_encoded_len(uint64_t decoded_len, uint64_t width, uint64_t newline_style) {
    const uint64_t q = decoded_len / 3;
    const uint64_t rem = decoded_len - q * 3;
    if (q > (std::numeric_limits<uint64_t>::max() - 4) / 4) return 0;
    const uint64_t chars = q * 4 + (rem ? 4 : 0);
    if (width == 0 || chars == 0) return chars;
    if (newline_style != 1 && newline_style != 2) return 0;
    const uint64_t lines = chars / width + (chars % width != 0);
    if ((lines - 1) > (std::numeric_limits<uint64_t>::max() - chars) / newline_style) return 0;
    return chars + (lines - 1) * newline_style;
}

inline void append_b64_encoded(std::vector<uint8_t> &out, const uint8_t *data, size_t len,
                               uint64_t width, uint64_t newline_style) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t col = 0;
    auto newline = [&]() {
        if (newline_style == 1) out.push_back('\n');
        else if (newline_style == 2) {
            out.push_back('\r');
            out.push_back('\n');
        }
        col = 0;
    };
    auto putch = [&](char c) {
        if (width && col == (size_t)width) newline();
        out.push_back((uint8_t)c);
        ++col;
    };
    size_t i = 0;
    while (i + 3 <= len) {
        const uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8) | data[i + 2];
        putch(alphabet[(v >> 18) & 63]);
        putch(alphabet[(v >> 12) & 63]);
        putch(alphabet[(v >> 6) & 63]);
        putch(alphabet[v & 63]);
        i += 3;
    }
    if (i < len) {
        uint32_t v = (uint32_t)data[i] << 16;
        const bool two = i + 1 < len;
        if (two) v |= (uint32_t)data[i + 1] << 8;
        putch(alphabet[(v >> 18) & 63]);
        putch(alphabet[(v >> 12) & 63]);
        if (two) putch(alphabet[(v >> 6) & 63]);
        else putch('=');
        putch('=');
    }
}

inline std::vector<uint8_t> b64_encode(const uint8_t *data, size_t len,
                                       uint64_t width, uint64_t newline_style) {
    std::vector<uint8_t> out;
    out.reserve((size_t)b64_encoded_len(len, width, newline_style));
    append_b64_encoded(out, data, len, width, newline_style);
    return out;
}

inline bool b64_decode_strict(const uint8_t *chars, size_t n, std::vector<uint8_t> &out) {
    if (n == 0 || (n & 3) != 0) return false;
    out.clear();
    out.reserve(n / 4 * 3);
    for (size_t i = 0; i < n; i += 4) {
        int v[4];
        unsigned pad = 0;
        for (unsigned j = 0; j < 4; ++j) {
            const uint8_t c = chars[i + j];
            if (c == '=') {
                v[j] = 0;
                ++pad;
            } else {
                if (pad) return false;
                v[j] = b64_value(c);
                if (v[j] < 0) return false;
            }
        }
        if (pad > 2 || (pad && i + 4 != n)) return false;
        const uint32_t x = ((uint32_t)v[0] << 18) | ((uint32_t)v[1] << 12) |
                           ((uint32_t)v[2] << 6) | (uint32_t)v[3];
        out.push_back((uint8_t)(x >> 16));
        if (pad < 2) out.push_back((uint8_t)(x >> 8));
        if (pad < 1) out.push_back((uint8_t)x);
    }
    return true;
}

struct B64SpanRec {
    uint64_t start = 0;
    uint64_t encoded_len = 0;
    uint64_t decoded_len = 0;
    uint64_t width = 0;
    uint64_t newline_style = 0;
};

struct B64Line {
    size_t start = 0;
    size_t end = 0;
    uint8_t newline = 0;
    bool core = false;
    bool terminal = false;
};

inline bool b64_terminal_shape(const uint8_t *d, size_t start, size_t end) {
    const size_t n = end - start;
    if (!n || (n & 3) != 0) return false;
    size_t pad = 0;
    while (pad < n && end - 1 - pad >= start && d[end - 1 - pad] == '=') ++pad;
    if (pad > 2) return false;
    for (size_t i = start; i < end - pad; ++i) {
        if (!b64_core_char(d[i])) return false;
    }
    return true;
}

inline std::vector<B64Line> scan_lines(const uint8_t *d, size_t n) {
    std::vector<B64Line> lines;
    size_t pos = 0;
    while (pos < n) {
        const size_t start = pos;
        while (pos < n && d[pos] != '\n' && !(d[pos] == '\r' && pos + 1 < n && d[pos + 1] == '\n')) ++pos;
        const size_t end = pos;
        uint8_t nl = 0;
        if (pos < n) {
            if (d[pos] == '\r') {
                nl = 2;
                pos += 2;
            } else {
                nl = 1;
                ++pos;
            }
        }
        B64Line line{start, end, nl, true, false};
        for (size_t i = start; i < end; ++i) {
            if (!b64_core_char(d[i])) {
                line.core = false;
                break;
            }
        }
        if (end == start) line.core = false;
        line.terminal = b64_terminal_shape(d, start, end);
        lines.push_back(line);
    }
    return lines;
}

inline bool validate_b64_span(const uint8_t *d, size_t start, size_t end,
                              uint64_t width, uint64_t newline_style,
                              B64SpanRec &rec) {
    std::vector<uint8_t> chars;
    chars.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
        if (d[i] != '\n' && d[i] != '\r') chars.push_back(d[i]);
    }
    std::vector<uint8_t> decoded;
    if (!b64_decode_strict(chars.data(), chars.size(), decoded)) return false;
    std::vector<uint8_t> canonical = b64_encode(decoded.data(), decoded.size(), 0, 0);
    if (canonical != chars) return false;
    if (b64_encoded_len(decoded.size(), width, newline_style) != end - start) return false;
    std::vector<uint8_t> respanned = b64_encode(decoded.data(), decoded.size(), width, newline_style);
    if (respanned.size() != end - start || std::memcmp(respanned.data(), d + start, end - start) != 0) return false;
    rec.start = start;
    rec.encoded_len = end - start;
    rec.decoded_len = decoded.size();
    rec.width = width;
    rec.newline_style = newline_style;
    return true;
}

inline std::vector<B64SpanRec> find_base64_spans(const uint8_t *d, size_t n, size_t min_chars) {
    struct Candidate {
        B64SpanRec rec;
        uint64_t savings = 0;
    };
    std::vector<Candidate> candidates;
    const std::vector<B64Line> lines = scan_lines(d, n);
    for (size_t i = 0; i < n;) {
        if (!b64_core_char(d[i])) {
            ++i;
            continue;
        }
        const size_t start = i;
        while (i < n && b64_core_char(d[i])) ++i;
        size_t end = i;
        unsigned pad = 0;
        while (end < n && d[end] == '=' && pad < 2) {
            ++end;
            ++pad;
        }
        if (end - start >= min_chars) {
            B64SpanRec rec;
            if (validate_b64_span(d, start, end, 0, 0, rec) && rec.encoded_len > rec.decoded_len) {
                candidates.push_back({rec, rec.encoded_len - rec.decoded_len});
            }
        }
    }
    static constexpr size_t widths[2] = {76, 64};
    for (size_t width : widths) {
        for (size_t i = 0; i < lines.size(); ++i) {
            const B64Line &first = lines[i];
            const size_t flen = first.end - first.start;
            if (flen != width || !first.core || (first.newline != 1 && first.newline != 2)) continue;
            const uint8_t nl = first.newline;
            if (i > 0) {
                const B64Line &prev = lines[i - 1];
                if ((size_t)(prev.end - prev.start) == width && prev.core && prev.newline == nl) continue;
            }
            size_t j = i;
            uint64_t total_chars = 0;
            size_t span_end = 0;
            bool ok = false;
            while (j < lines.size()) {
                const B64Line &cur = lines[j];
                const size_t len = cur.end - cur.start;
                if (len == width && cur.core) {
                    bool can_continue = cur.newline == nl && j + 1 < lines.size() &&
                                        (size_t)(lines[j + 1].end - lines[j + 1].start) == width &&
                                        lines[j + 1].core;
                    if (can_continue) {
                        total_chars += len;
                        ++j;
                        continue;
                    }
                    if (cur.newline == nl && j + 1 < lines.size()) {
                        const B64Line &fin = lines[j + 1];
                        const size_t finlen = fin.end - fin.start;
                        if (finlen > 0 && finlen <= width && fin.terminal) {
                            total_chars += len + finlen;
                            span_end = fin.end;
                            ok = true;
                            break;
                        }
                    }
                    total_chars += len;
                    span_end = cur.end;
                    ok = true;
                    break;
                }
                if (len > 0 && len <= width && cur.terminal && total_chars > 0) {
                    total_chars += len;
                    span_end = cur.end;
                    ok = true;
                }
                break;
            }
            if (!ok || total_chars < min_chars) continue;
            B64SpanRec rec;
            if (validate_b64_span(d, first.start, span_end, width, nl, rec) && rec.encoded_len > rec.decoded_len) {
                candidates.push_back({rec, rec.encoded_len - rec.decoded_len});
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
        if (a.savings != b.savings) return a.savings > b.savings;
        return a.rec.start < b.rec.start;
    });
    std::vector<B64SpanRec> selected;
    for (const Candidate &c : candidates) {
        const uint64_t cs = c.rec.start;
        const uint64_t ce = c.rec.start + c.rec.encoded_len;
        bool overlap = false;
        for (const B64SpanRec &s : selected) {
            const uint64_t ss = s.start;
            const uint64_t se = s.start + s.encoded_len;
            if (cs < se && ss < ce) {
                overlap = true;
                break;
            }
        }
        if (!overlap) selected.push_back(c.rec);
    }
    std::sort(selected.begin(), selected.end(), [](const B64SpanRec &a, const B64SpanRec &b) {
        return a.start < b.start;
    });
    return selected;
}

inline bool transform_base64_forward(std::vector<uint8_t> &cur, std::vector<B64SpanRec> &spans,
                                     size_t min_chars) {
    spans = find_base64_spans(cur.data(), cur.size(), min_chars);
    if (spans.empty()) return false;
    std::vector<uint8_t> out;
    out.reserve(cur.size());
    size_t src = 0;
    for (const B64SpanRec &s : spans) {
        if (s.start < src || s.start + s.encoded_len > cur.size()) return false;
        out.insert(out.end(), cur.begin() + (ptrdiff_t)src, cur.begin() + (ptrdiff_t)s.start);
        std::vector<uint8_t> chars;
        const size_t end = (size_t)s.start + (size_t)s.encoded_len;
        for (size_t i = (size_t)s.start; i < end; ++i) {
            if (cur[i] != '\n' && cur[i] != '\r') chars.push_back(cur[i]);
        }
        std::vector<uint8_t> decoded;
        if (!b64_decode_strict(chars.data(), chars.size(), decoded) || decoded.size() != s.decoded_len) return false;
        out.insert(out.end(), decoded.begin(), decoded.end());
        src = end;
    }
    out.insert(out.end(), cur.begin() + (ptrdiff_t)src, cur.end());
    cur.swap(out);
    return true;
}

inline bool expand_base64_inverse(const std::vector<uint8_t> &cur, const uint8_t *payload,
                                  size_t payload_len, uint64_t original_size,
                                  std::vector<uint8_t> &out) {
    const uint8_t *p = payload;
    const uint8_t *end = payload + payload_len;
    uint64_t count = 0;
    if (!get_uvar(p, end, count) || count > 1000000) return false;
    std::vector<B64SpanRec> spans(count);
    uint64_t prev_end = 0;
    uint64_t delta_sum = 0;
    uint64_t decoded_sum = 0;
    for (uint64_t i = 0; i < count; ++i) {
        B64SpanRec &s = spans[(size_t)i];
        if (!get_uvar(p, end, s.start) || !get_uvar(p, end, s.encoded_len) ||
            !get_uvar(p, end, s.decoded_len) || !get_uvar(p, end, s.width) ||
            !get_uvar(p, end, s.newline_style)) return false;
        if ((s.width != 0 && s.width != 64 && s.width != 76) ||
            (s.width == 0 && s.newline_style != 0) ||
            (s.width != 0 && s.newline_style != 1 && s.newline_style != 2)) return false;
        if (s.decoded_len == 0 || s.decoded_len >= s.encoded_len) return false;
        if (b64_encoded_len(s.decoded_len, s.width, s.newline_style) != s.encoded_len) return false;
        if (s.start < prev_end || !add_leq(s.start, s.encoded_len, original_size)) return false;
        if (s.encoded_len - s.decoded_len > original_size) return false;
        const uint64_t delta = s.encoded_len - s.decoded_len;
        if (delta > original_size - delta_sum) return false;
        delta_sum += delta;
        if (s.decoded_len > (uint64_t)cur.size() - decoded_sum) return false;
        decoded_sum += s.decoded_len;
        prev_end = s.start + s.encoded_len;
    }
    if (p != end) return false;
    if (count && original_size - delta_sum != cur.size()) return false;
    if (!count && original_size != cur.size()) return false;
    if (original_size > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    out.clear();
    out.resize((size_t)original_size);
    size_t ip = 0;
    uint64_t op = 0;
    for (const B64SpanRec &s : spans) {
        if (s.start < op || s.start - op > cur.size() - ip) return false;
        const size_t gap = (size_t)(s.start - op);
        std::memcpy(out.data() + op, cur.data() + ip, gap);
        ip += gap;
        op += gap;
        if (s.decoded_len > cur.size() - ip) return false;
        std::vector<uint8_t> enc = b64_encode(cur.data() + ip, (size_t)s.decoded_len, s.width, s.newline_style);
        if (enc.size() != s.encoded_len || s.encoded_len > original_size - op) return false;
        std::memcpy(out.data() + op, enc.data(), enc.size());
        ip += (size_t)s.decoded_len;
        op += s.encoded_len;
    }
    if ((uint64_t)(cur.size() - ip) != original_size - op) return false;
    std::memcpy(out.data() + op, cur.data() + ip, cur.size() - ip);
    return true;
}

struct B64V2SpanRec {
    uint64_t start = 0;
    uint64_t encoded_len = 0;
    uint64_t decoded_len = 0;
    uint64_t width = 0;
    uint64_t newline_style = 0;
    uint8_t alphabet = 0; // 0=standard +/, 1=URL-safe -_
    uint8_t padded = 0;
};

inline int b64_value_v2(uint8_t c, bool urlsafe) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (!urlsafe && c == '+') return 62;
    if (!urlsafe && c == '/') return 63;
    if (urlsafe && c == '-') return 62;
    if (urlsafe && c == '_') return 63;
    return -1;
}

inline bool b64_any_core_char(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '+' || c == '/' || c == '-' || c == '_';
}

inline uint64_t b64_core_len_v2(uint64_t decoded_len, bool padded) {
    const uint64_t q = decoded_len / 3;
    const uint64_t rem = decoded_len - q * 3;
    if (q > (std::numeric_limits<uint64_t>::max() - 4) / 4) return 0;
    return q * 4 + (rem ? (padded ? 4 : rem + 1) : 0);
}

inline uint64_t b64_encoded_len_v2(uint64_t decoded_len, uint64_t width,
                                   uint64_t newline_style, bool padded) {
    const uint64_t chars = b64_core_len_v2(decoded_len, padded);
    if (!chars) return 0;
    if (!width) return newline_style == 0 ? chars : 0;
    if (newline_style != 1 && newline_style != 2) return 0;
    const uint64_t lines = chars / width + (chars % width != 0);
    if ((lines - 1) > (std::numeric_limits<uint64_t>::max() - chars) / newline_style) return 0;
    return chars + (lines - 1) * newline_style;
}

inline void append_b64_encoded_v2(std::vector<uint8_t> &out, const uint8_t *data, size_t len,
                                  uint64_t width, uint64_t newline_style,
                                  bool urlsafe, bool padded) {
    const char *alphabet = urlsafe ? "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
                                   : "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t col = 0;
    auto newline = [&]() {
        if (newline_style == 1) out.push_back('\n');
        else if (newline_style == 2) {
            out.push_back('\r');
            out.push_back('\n');
        }
        col = 0;
    };
    auto putch = [&](char c) {
        if (width && col == (size_t)width) newline();
        out.push_back((uint8_t)c);
        ++col;
    };
    size_t i = 0;
    while (i + 3 <= len) {
        const uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8) | data[i + 2];
        putch(alphabet[(v >> 18) & 63]);
        putch(alphabet[(v >> 12) & 63]);
        putch(alphabet[(v >> 6) & 63]);
        putch(alphabet[v & 63]);
        i += 3;
    }
    if (i < len) {
        uint32_t v = (uint32_t)data[i] << 16;
        const bool two = i + 1 < len;
        if (two) v |= (uint32_t)data[i + 1] << 8;
        putch(alphabet[(v >> 18) & 63]);
        putch(alphabet[(v >> 12) & 63]);
        if (two) {
            putch(alphabet[(v >> 6) & 63]);
            if (padded) putch('=');
        } else {
            if (padded) {
                putch('=');
                putch('=');
            }
        }
    }
}

inline std::vector<uint8_t> b64_encode_v2(const uint8_t *data, size_t len,
                                          uint64_t width, uint64_t newline_style,
                                          bool urlsafe, bool padded) {
    std::vector<uint8_t> out;
    out.reserve((size_t)b64_encoded_len_v2(len, width, newline_style, padded));
    append_b64_encoded_v2(out, data, len, width, newline_style, urlsafe, padded);
    return out;
}

inline bool b64_decode_v2(const uint8_t *chars, size_t n, bool urlsafe,
                          std::vector<uint8_t> &out, bool &padded) {
    if (!n) return false;
    size_t pad = 0;
    while (pad < n && pad < 3 && chars[n - 1 - pad] == '=') ++pad;
    if (pad > 2) return false;
    padded = pad != 0;
    out.clear();
    if (padded) {
        if ((n & 3) != 0) return false;
        for (size_t i = 0; i + pad < n; ++i) {
            if (chars[i] == '=') return false;
        }
    } else if ((n & 3) == 1) {
        return false;
    }
    out.reserve(n / 4 * 3 + 3);
    const size_t full = padded ? n / 4 : n / 4;
    for (size_t g = 0; g < full; ++g) {
        const size_t i = g * 4;
        const bool last = padded && g + 1 == full;
        const unsigned this_pad = last ? (unsigned)pad : 0;
        int v[4] = {0, 0, 0, 0};
        for (unsigned j = 0; j < 4; ++j) {
            if (this_pad && j >= 4 - this_pad) continue;
            v[j] = b64_value_v2(chars[i + j], urlsafe);
            if (v[j] < 0) return false;
        }
        const uint32_t x = ((uint32_t)v[0] << 18) | ((uint32_t)v[1] << 12) |
                           ((uint32_t)v[2] << 6) | (uint32_t)v[3];
        out.push_back((uint8_t)(x >> 16));
        if (this_pad < 2) out.push_back((uint8_t)(x >> 8));
        if (this_pad < 1) out.push_back((uint8_t)x);
    }
    if (!padded) {
        const size_t rem = n & 3;
        if (rem) {
            const size_t i = n - rem;
            int v0 = b64_value_v2(chars[i], urlsafe);
            int v1 = b64_value_v2(chars[i + 1], urlsafe);
            if (v0 < 0 || v1 < 0) return false;
            uint32_t x = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12);
            if (rem == 3) {
                const int v2 = b64_value_v2(chars[i + 2], urlsafe);
                if (v2 < 0) return false;
                x |= (uint32_t)v2 << 6;
                out.push_back((uint8_t)(x >> 16));
                out.push_back((uint8_t)(x >> 8));
            } else {
                out.push_back((uint8_t)(x >> 16));
            }
        }
    }
    return true;
}

inline bool validate_b64_span_v2(const uint8_t *d, size_t start, size_t end,
                                 uint64_t width, uint64_t newline_style,
                                 size_t min_chars, B64V2SpanRec &rec) {
    if (end <= start || width > 4096 || (width == 0 && newline_style != 0) ||
        (width != 0 && newline_style != 1 && newline_style != 2)) return false;
    bool has_std = false;
    bool has_url = false;
    std::vector<uint8_t> chars;
    chars.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
        const uint8_t c = d[i];
        if (c == '\n' || c == '\r') continue;
        if (c == '+' || c == '/') has_std = true;
        if (c == '-' || c == '_') has_url = true;
        chars.push_back(c);
    }
    if (chars.size() < min_chars || (has_std && has_url)) return false;
    const bool urlsafe = has_url;
    std::vector<uint8_t> decoded;
    bool padded = false;
    if (!b64_decode_v2(chars.data(), chars.size(), urlsafe, decoded, padded)) return false;
    if (b64_encoded_len_v2(decoded.size(), width, newline_style, padded) != end - start) return false;
    std::vector<uint8_t> respanned = b64_encode_v2(decoded.data(), decoded.size(), width,
                                                   newline_style, urlsafe, padded);
    if (respanned.size() != end - start || std::memcmp(respanned.data(), d + start, end - start) != 0) return false;
    rec.start = start;
    rec.encoded_len = end - start;
    rec.decoded_len = decoded.size();
    rec.width = width;
    rec.newline_style = newline_style;
    rec.alphabet = urlsafe ? 1 : 0;
    rec.padded = padded ? 1 : 0;
    return true;
}

struct B64V2Line {
    size_t start = 0;
    size_t end = 0;
    uint8_t newline = 0;
    bool fullcore = false;
    bool terminal = false;
};

inline bool b64_terminal_shape_v2(const uint8_t *d, size_t start, size_t end) {
    const size_t n = end - start;
    if (!n) return false;
    size_t pad = 0;
    while (pad < n && pad < 3 && d[end - 1 - pad] == '=') ++pad;
    if (pad > 2) return false;
    for (size_t i = start; i + pad < end; ++i) {
        if (!b64_any_core_char(d[i]) || d[i] == '=') return false;
    }
    return true;
}

inline std::vector<B64V2Line> scan_lines_v2(const uint8_t *d, size_t n) {
    std::vector<B64V2Line> lines;
    size_t pos = 0;
    while (pos < n) {
        const size_t start = pos;
        while (pos < n && d[pos] != '\n' && !(d[pos] == '\r' && pos + 1 < n && d[pos + 1] == '\n')) ++pos;
        const size_t end = pos;
        uint8_t nl = 0;
        if (pos < n) {
            if (d[pos] == '\r') {
                nl = 2;
                pos += 2;
            } else {
                nl = 1;
                ++pos;
            }
        }
        B64V2Line line{start, end, nl, true, false};
        for (size_t i = start; i < end; ++i) {
            if (!b64_any_core_char(d[i])) {
                line.fullcore = false;
                break;
            }
        }
        if (end == start) line.fullcore = false;
        line.terminal = b64_terminal_shape_v2(d, start, end);
        lines.push_back(line);
    }
    return lines;
}

inline std::vector<B64V2SpanRec> find_base64_spans_v2(const uint8_t *d, size_t n, size_t min_chars) {
    struct Candidate {
        B64V2SpanRec rec;
        uint64_t savings = 0;
    };
    std::vector<Candidate> candidates;

    for (size_t i = 0; i < n;) {
        if (!b64_any_core_char(d[i])) {
            ++i;
            continue;
        }
        const size_t start = i;
        while (i < n && b64_any_core_char(d[i])) ++i;
        size_t end = i;
        unsigned pad = 0;
        while (end < n && d[end] == '=' && pad < 2) {
            ++end;
            ++pad;
        }
        if (end - start >= min_chars) {
            B64V2SpanRec rec;
            if (validate_b64_span_v2(d, start, end, 0, 0, min_chars, rec) &&
                rec.encoded_len > rec.decoded_len) {
                candidates.push_back({rec, rec.encoded_len - rec.decoded_len});
            }
        }
    }

    const std::vector<B64V2Line> lines = scan_lines_v2(d, n);
    size_t li = 0;
    while (li < lines.size()) {
        const size_t first_len = lines[li].end - lines[li].start;
        if (!lines[li].fullcore || first_len < 4 || first_len > 4096) {
            ++li;
            continue;
        }
        const size_t width = first_len;
        size_t run_end = li;
        while (run_end < lines.size() && lines[run_end].fullcore &&
               (size_t)(lines[run_end].end - lines[run_end].start) == width) {
            ++run_end;
        }
        const size_t full_lines = run_end - li;
        bool has_final = false;
        size_t final_len = 0;
        if (run_end < lines.size() && lines[run_end].terminal) {
            final_len = lines[run_end].end - lines[run_end].start;
            has_final = final_len > 0 && final_len <= width;
        }
        const size_t max_start = std::min<size_t>(4, full_lines);
        for (size_t so = 0; so < max_start; ++so) {
            const size_t si = li + so;
            for (size_t trim = 0; trim < 3 && trim < full_lines - so; ++trim) {
                const size_t end_full_exclusive = run_end - trim;
                if (end_full_exclusive <= si) continue;
                const size_t line_count_full = end_full_exclusive - si;
                const uint64_t chars_full = (uint64_t)line_count_full * width;
                if (chars_full >= min_chars) {
                    const uint8_t nl = lines[si].newline;
                    if (nl == 1 || nl == 2) {
                        B64V2SpanRec rec;
                        const size_t span_end = lines[end_full_exclusive - 1].end;
                        if (validate_b64_span_v2(d, lines[si].start, span_end, width, nl,
                                                 min_chars, rec) && rec.encoded_len > rec.decoded_len) {
                            candidates.push_back({rec, rec.encoded_len - rec.decoded_len});
                        }
                    }
                }
                if (trim == 0 && has_final && run_end >= si) {
                    const uint64_t chars_total = (uint64_t)(run_end - si) * width + final_len;
                    if (chars_total >= min_chars) {
                        const uint8_t nl = lines[si].newline;
                        if (nl == 1 || nl == 2) {
                            B64V2SpanRec rec;
                            const size_t span_end = lines[run_end].end;
                            if (validate_b64_span_v2(d, lines[si].start, span_end, width, nl,
                                                     min_chars, rec) && rec.encoded_len > rec.decoded_len) {
                                candidates.push_back({rec, rec.encoded_len - rec.decoded_len});
                            }
                        }
                    }
                }
            }
        }
        li = run_end > li ? run_end : li + 1;
    }

    std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
        if (a.savings != b.savings) return a.savings > b.savings;
        return a.rec.start < b.rec.start;
    });
    std::vector<B64V2SpanRec> selected;
    for (const Candidate &c : candidates) {
        const uint64_t cs = c.rec.start;
        const uint64_t ce = c.rec.start + c.rec.encoded_len;
        bool overlap = false;
        for (const B64V2SpanRec &s : selected) {
            const uint64_t ss = s.start;
            const uint64_t se = s.start + s.encoded_len;
            if (cs < se && ss < ce) {
                overlap = true;
                break;
            }
        }
        if (!overlap) selected.push_back(c.rec);
    }
    std::sort(selected.begin(), selected.end(), [](const B64V2SpanRec &a, const B64V2SpanRec &b) {
        return a.start < b.start;
    });
    return selected;
}

inline bool transform_base64_forward_v2(std::vector<uint8_t> &cur, std::vector<B64V2SpanRec> &spans,
                                        size_t min_chars) {
    spans = find_base64_spans_v2(cur.data(), cur.size(), min_chars);
    if (spans.empty()) return false;
    std::vector<uint8_t> out;
    out.reserve(cur.size());
    size_t src = 0;
    for (const B64V2SpanRec &s : spans) {
        if (s.start < src || s.start + s.encoded_len > cur.size()) return false;
        out.insert(out.end(), cur.begin() + (ptrdiff_t)src, cur.begin() + (ptrdiff_t)s.start);
        std::vector<uint8_t> chars;
        const size_t end = (size_t)s.start + (size_t)s.encoded_len;
        for (size_t i = (size_t)s.start; i < end; ++i) {
            if (cur[i] != '\n' && cur[i] != '\r') chars.push_back(cur[i]);
        }
        std::vector<uint8_t> decoded;
        bool padded = false;
        if (!b64_decode_v2(chars.data(), chars.size(), s.alphabet != 0, decoded, padded) ||
            padded != (s.padded != 0) || decoded.size() != s.decoded_len) return false;
        out.insert(out.end(), decoded.begin(), decoded.end());
        src = end;
    }
    out.insert(out.end(), cur.begin() + (ptrdiff_t)src, cur.end());
    cur.swap(out);
    return true;
}

inline bool expand_base64_inverse_v2(const std::vector<uint8_t> &cur, const uint8_t *payload,
                                     size_t payload_len, std::vector<uint8_t> &out) {
    const uint8_t *p = payload;
    const uint8_t *end = payload + payload_len;
    uint64_t pre_size = 0;
    uint64_t count = 0;
    if (!get_uvar(p, end, pre_size) || !get_uvar(p, end, count) || count > 1000000 ||
        pre_size > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    std::vector<B64V2SpanRec> spans((size_t)count);
    uint64_t prev_end = 0;
    uint64_t delta_sum = 0;
    uint64_t decoded_sum = 0;
    for (uint64_t i = 0; i < count; ++i) {
        B64V2SpanRec &s = spans[(size_t)i];
        uint64_t alphabet, padded;
        if (!get_uvar(p, end, s.start) || !get_uvar(p, end, s.encoded_len) ||
            !get_uvar(p, end, s.decoded_len) || !get_uvar(p, end, s.width) ||
            !get_uvar(p, end, s.newline_style) || !get_uvar(p, end, alphabet) ||
            !get_uvar(p, end, padded)) return false;
        if (alphabet > 1 || padded > 1 || s.width > 4096 ||
            (s.width == 0 && s.newline_style != 0) ||
            (s.width != 0 && s.newline_style != 1 && s.newline_style != 2)) return false;
        s.alphabet = (uint8_t)alphabet;
        s.padded = (uint8_t)padded;
        if (s.decoded_len == 0 || s.decoded_len >= s.encoded_len) return false;
        if (b64_encoded_len_v2(s.decoded_len, s.width, s.newline_style, s.padded != 0) != s.encoded_len) return false;
        if (s.start < prev_end || !add_leq(s.start, s.encoded_len, pre_size)) return false;
        const uint64_t delta = s.encoded_len - s.decoded_len;
        if (delta > pre_size - delta_sum) return false;
        delta_sum += delta;
        if (s.decoded_len > (uint64_t)cur.size() - decoded_sum) return false;
        decoded_sum += s.decoded_len;
        prev_end = s.start + s.encoded_len;
    }
    if (p != end) return false;
    if (pre_size < delta_sum || pre_size - delta_sum != cur.size()) return false;
    out.clear();
    out.resize((size_t)pre_size);
    size_t ip = 0;
    uint64_t op = 0;
    for (const B64V2SpanRec &s : spans) {
        if (s.start < op || s.start - op > cur.size() - ip) return false;
        const size_t gap = (size_t)(s.start - op);
        std::memcpy(out.data() + op, cur.data() + ip, gap);
        ip += gap;
        op += gap;
        if (s.decoded_len > cur.size() - ip) return false;
        std::vector<uint8_t> enc = b64_encode_v2(cur.data() + ip, (size_t)s.decoded_len,
                                                 s.width, s.newline_style,
                                                 s.alphabet != 0, s.padded != 0);
        if (enc.size() != s.encoded_len || s.encoded_len > pre_size - op) return false;
        std::memcpy(out.data() + op, enc.data(), enc.size());
        ip += (size_t)s.decoded_len;
        op += s.encoded_len;
    }
    if ((uint64_t)(cur.size() - ip) != pre_size - op) return false;
    std::memcpy(out.data() + op, cur.data() + ip, cur.size() - ip);
    return true;
}


struct HexSpanRec {
    uint64_t start = 0;
    uint64_t encoded_len = 0;
    uint64_t decoded_len = 0;
    uint64_t mask_len = 0;
};

inline int hex_nibble_value(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline bool hex_shape_valid(uint64_t encoded_len, uint64_t min_chars) {
    return encoded_len >= min_chars && !(encoded_len & 1) && encoded_len <= (uint64_t)std::numeric_limits<size_t>::max();
}

inline std::vector<HexSpanRec> find_hex_spans(const uint8_t *d, size_t n, size_t min_chars) {
    std::vector<HexSpanRec> spans;
    if (!d || n < min_chars) return spans;
    size_t i = 0;
    while (i < n) {
        if (hex_nibble_value(d[i]) < 0) {
            ++i;
            continue;
        }
        const size_t start = i;
        while (i < n && hex_nibble_value(d[i]) >= 0) ++i;
        const size_t len = i - start;
        if (!hex_shape_valid(len, min_chars)) continue;
        const uint64_t encoded = len;
        const uint64_t decoded = encoded / 2;
        const uint64_t mask = (encoded + 7) / 8;
        if (decoded + mask + 16 >= encoded) continue;
        HexSpanRec r;
        r.start = start;
        r.encoded_len = encoded;
        r.decoded_len = decoded;
        r.mask_len = mask;
        spans.push_back(r);
    }
    return spans;
}

inline bool hex_mask_bit(const uint8_t *mask, uint64_t bit) {
    return (mask[bit >> 3] >> (bit & 7)) & 1u;
}

inline void hex_rle_encode_mask(const uint8_t *raw, size_t len, std::vector<uint8_t> &out) {
    size_t i = 0;
    while (i < len) {
        const uint8_t b = raw[i];
        if (b == 0 || b == 0xff) {
            size_t run = 1;
            while (i + run < len && raw[i + run] == b && run < 255) ++run;
            out.push_back(b);
            out.push_back((uint8_t)run);
            i += run;
        } else {
            out.push_back(b);
            ++i;
        }
    }
}

inline bool hex_rle_decode_mask(const uint8_t *enc, size_t enc_len, size_t expected_len,
                                std::vector<uint8_t> &out) {
    if (!enc && enc_len) return false;
    out.assign(expected_len, 0);
    size_t ip = 0, op = 0;
    while (ip < enc_len) {
        const uint8_t b = enc[ip++];
        if (b == 0 || b == 0xff) {
            if (ip >= enc_len) return false;
            const unsigned run = enc[ip++];
            if (!run || run > expected_len - op) return false;
            if (b == 0xff) std::memset(out.data() + op, 0xff, run);
            op += run;
        } else {
            if (op >= expected_len) return false;
            out[op++] = b;
        }
    }
    return ip == enc_len && op == expected_len;
}

inline bool hex_encode_exact_into(const uint8_t *raw, size_t decoded_len, const uint8_t *mask,
                                  size_t mask_len, size_t encoded_len, uint8_t *dst) {
    if (!raw || (!mask && mask_len) || !dst || encoded_len != decoded_len * 2) return false;
    static constexpr char lower[] = "0123456789abcdef";
    static constexpr char upper[] = "0123456789ABCDEF";
    size_t alpha_count = 0;
    for (size_t i = 0; i < decoded_len; ++i) {
        alpha_count += (raw[i] >> 4) >= 10;
        alpha_count += (raw[i] & 15u) >= 10;
    }
    if (mask_len != (alpha_count + 7) / 8) return false;
    size_t case_index = 0;
    for (size_t i = 0; i < decoded_len; ++i) {
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned nib = half ? (raw[i] & 15u) : (raw[i] >> 4);
            bool up = false;
            if (nib >= 10) up = hex_mask_bit(mask, case_index++) != 0;
            dst[i * 2 + half] = (uint8_t)(up ? upper[nib] : lower[nib]);
        }
    }
    for (size_t bit = alpha_count; bit < mask_len * 8; ++bit) {
        if (hex_mask_bit(mask, bit)) return false;
    }
    return case_index == alpha_count;
}

inline bool transform_hex_forward(std::vector<uint8_t> &cur, std::vector<HexSpanRec> &spans,
                                  std::vector<uint8_t> &case_masks, size_t min_chars) {
    spans = find_hex_spans(cur.data(), cur.size(), min_chars);
    case_masks.clear();
    if (spans.empty()) return false;
    std::vector<uint8_t> out;
    out.reserve(cur.size());
    size_t src = 0;
    for (HexSpanRec &s : spans) {
        if (s.start < src || s.start + s.encoded_len > cur.size()) return false;
        const size_t start = (size_t)s.start;
        const size_t elen = (size_t)s.encoded_len;
        const size_t dlen = (size_t)s.decoded_len;
        out.insert(out.end(), cur.begin() + (ptrdiff_t)src, cur.begin() + (ptrdiff_t)start);
        std::vector<uint8_t> local_mask((elen + 7) / 8, 0);
        size_t alpha_count = 0;
        for (size_t j = 0; j < elen; ++j) {
            const uint8_t c = cur[start + j];
            const int nib = hex_nibble_value(c);
            if (nib < 0) return false;
            if (nib >= 10) {
                if (c >= 'A' && c <= 'F') local_mask[alpha_count >> 3] |= (uint8_t)(1u << (alpha_count & 7));
                ++alpha_count;
            }
        }
        const size_t packed_mask_len = (alpha_count + 7) / 8;
        const size_t mask_pos = case_masks.size();
        hex_rle_encode_mask(local_mask.data(), packed_mask_len, case_masks);
        s.mask_len = case_masks.size() - mask_pos;
        uint8_t *mask = local_mask.data();
        for (size_t j = 0; j < elen; j += 2) {
            const int hi = hex_nibble_value(cur[start + j]);
            const int lo = hex_nibble_value(cur[start + j + 1]);
            if (hi < 0 || lo < 0) return false;
            out.push_back((uint8_t)((hi << 4) | lo));
        }
        std::vector<uint8_t> verify(elen, 0);
        if (out.size() < dlen ||
            !hex_encode_exact_into(out.data() + out.size() - dlen, dlen, mask, packed_mask_len, elen, verify.data()) ||
            std::memcmp(verify.data(), cur.data() + start, elen) != 0) return false;
        src = start + elen;
    }
    out.insert(out.end(), cur.begin() + (ptrdiff_t)src, cur.end());
    cur.swap(out);
    return true;
}

inline bool expand_hex_inverse(const std::vector<uint8_t> &cur, const uint8_t *payload,
                               size_t payload_len, std::vector<uint8_t> &out) {
    if (!payload || !payload_len) return false;
    const uint8_t *p = payload;
    const uint8_t *end = payload + payload_len;
    uint64_t pre_size = 0, count = 0;
    if (!get_uvar(p, end, pre_size) || !get_uvar(p, end, count) || !count || count > 100000 ||
        pre_size > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    std::vector<HexSpanRec> spans((size_t)count);
    uint64_t prev_end = 0;
    uint64_t decoded_sum = 0;
    uint64_t mask_sum = 0;
    for (uint64_t i = 0; i < count; ++i) {
        HexSpanRec &s = spans[(size_t)i];
        if (!get_uvar(p, end, s.start) || !get_uvar(p, end, s.encoded_len) ||
            !get_uvar(p, end, s.decoded_len) || !get_uvar(p, end, s.mask_len)) return false;
        if (!hex_shape_valid(s.encoded_len, 256) || s.decoded_len != s.encoded_len / 2 ||
            s.mask_len > (s.encoded_len + 7) / 4 + 8 ||
            s.decoded_len + s.mask_len + 16 >= s.encoded_len) return false;
        if (s.start < prev_end || !add_leq(s.start, s.encoded_len, pre_size)) return false;
        if (s.decoded_len > (uint64_t)cur.size() - decoded_sum) return false;
        if (s.mask_len > std::numeric_limits<uint64_t>::max() - mask_sum) return false;
        decoded_sum += s.decoded_len;
        mask_sum += s.mask_len;
        prev_end = s.start + s.encoded_len;
    }
    if ((uint64_t)(end - p) != mask_sum) return false;
    if (pre_size < decoded_sum || pre_size - decoded_sum != cur.size()) return false;
    out.clear();
    out.resize((size_t)pre_size);
    size_t ip = 0;
    uint64_t op = 0;
    const uint8_t *masks = p;
    for (const HexSpanRec &s : spans) {
        if (s.start < op || s.start - op > cur.size() - ip) return false;
        const size_t gap = (size_t)(s.start - op);
        std::memcpy(out.data() + op, cur.data() + ip, gap);
        ip += gap;
        op += gap;
        if (s.decoded_len > cur.size() - ip || s.encoded_len > pre_size - op) return false;
        size_t alpha_count = 0;
        for (size_t z = 0; z < (size_t)s.decoded_len; ++z) {
            alpha_count += (cur[ip + z] >> 4) >= 10;
            alpha_count += (cur[ip + z] & 15u) >= 10;
        }
        std::vector<uint8_t> packed_mask;
        if (!hex_rle_decode_mask(masks, (size_t)s.mask_len, (alpha_count + 7) / 8, packed_mask)) return false;
        if (!hex_encode_exact_into(cur.data() + ip, (size_t)s.decoded_len, packed_mask.data(),
                                   packed_mask.size(), (size_t)s.encoded_len, out.data() + op)) return false;
        ip += (size_t)s.decoded_len;
        op += s.encoded_len;
        masks += s.mask_len;
    }
    if ((uint64_t)(cur.size() - ip) != pre_size - op) return false;
    std::memcpy(out.data() + op, cur.data() + ip, cur.size() - ip);
    return masks == end;
}

struct X86BcjlCounts {
    size_t converted = 0;
};

inline X86BcjlCounts x86_bcjl(uint8_t *buffer, size_t size, uint32_t base_pos, bool inverse) noexcept {
    static constexpr bool allowed[8] = {true, true, true, false, true, false, false, false};
    static constexpr uint32_t bitno[8] = {0, 1, 2, 2, 3, 3, 3, 3};
    X86BcjlCounts counts;
    if (size < 5) return counts;
    uint32_t prev_mask = 0;
    uint32_t prev_pos = base_pos - 5u;
    const size_t limit = size - 5;
    size_t pos = 0;
    while (pos <= limit) {
        uint8_t b = buffer[pos];
        if (b != 0xe8 && b != 0xe9) {
            ++pos;
            continue;
        }
        const uint32_t now = base_pos + (uint32_t)pos;
        const uint32_t offset = now - prev_pos;
        prev_pos = now;
        if (offset > 5) {
            prev_mask = 0;
        } else {
            for (uint32_t i = 0; i < offset; ++i) {
                prev_mask &= 0x77;
                prev_mask <<= 1;
            }
        }
        b = buffer[pos + 4];
        const bool ms = b == 0 || b == 0xff;
        if (ms && allowed[(prev_mask >> 1) & 7] && (prev_mask >> 1) < 0x10) {
            uint32_t src = ((uint32_t)b << 24) | ((uint32_t)buffer[pos + 3] << 16) |
                           ((uint32_t)buffer[pos + 2] << 8) | buffer[pos + 1];
            uint32_t dest;
            for (;;) {
                dest = inverse ? (src - (now + 5u)) : (src + (now + 5u));
                if (prev_mask == 0) break;
                const uint32_t i = bitno[prev_mask >> 1];
                const uint8_t tb = (uint8_t)(dest >> (24 - i * 8));
                if (!(tb == 0 || tb == 0xff)) break;
                src = dest ^ ((1u << (32 - i * 8)) - 1u);
            }
            buffer[pos + 4] = (uint8_t)(~(((dest >> 24) & 1u) - 1u));
            buffer[pos + 3] = (uint8_t)(dest >> 16);
            buffer[pos + 2] = (uint8_t)(dest >> 8);
            buffer[pos + 1] = (uint8_t)dest;
            pos += 5;
            prev_mask = 0;
            ++counts.converted;
        } else {
            ++pos;
            prev_mask |= 1;
            if (ms) prev_mask |= 0x10;
        }
    }
    return counts;
}

struct ArmCounts {
    size_t branches = 0;
    size_t adrp = 0;
};

inline ArmCounts arm64_branch_filter(uint8_t *p, size_t len, uint64_t base, bool inverse, bool with_adrp) noexcept {
    ArmCounts counts;
    for (size_t off = 0; off + 4 <= len; off += 4) {
        uint32_t inst = le32(p + off);
        const uint64_t pc = base + off;
        if ((inst & 0xfc000000u) == 0x94000000u || (inst & 0xfc000000u) == 0x14000000u) {
            const uint32_t mask = 0x03ffffffu;
            uint32_t imm = inst & mask;
            const uint32_t delta = (uint32_t)(pc >> 2) & mask;
            imm = inverse ? ((imm - delta) & mask) : ((imm + delta) & mask);
            inst = (inst & ~mask) | imm;
            p[off] = (uint8_t)inst;
            p[off + 1] = (uint8_t)(inst >> 8);
            p[off + 2] = (uint8_t)(inst >> 16);
            p[off + 3] = (uint8_t)(inst >> 24);
            ++counts.branches;
        } else if (with_adrp && (inst & 0x9f000000u) == 0x90000000u) {
            const uint32_t mask = 0x001fffffu;
            const uint32_t immlo = (inst >> 29) & 3u;
            const uint32_t immhi = (inst >> 5) & 0x7ffffu;
            uint32_t imm = (immhi << 2) | immlo;
            const uint32_t delta = (uint32_t)(pc >> 12) & mask;
            imm = inverse ? ((imm - delta) & mask) : ((imm + delta) & mask);
            inst = (inst & ~(3u << 29)) | ((imm & 3u) << 29);
            inst = (inst & ~(0x7ffffu << 5)) | (((imm >> 2) & 0x7ffffu) << 5);
            p[off] = (uint8_t)inst;
            p[off + 1] = (uint8_t)(inst >> 8);
            p[off + 2] = (uint8_t)(inst >> 16);
            p[off + 3] = (uint8_t)(inst >> 24);
            ++counts.adrp;
        }
    }
    return counts;
}

struct ExecRangeRec {
    uint64_t start = 0;
    uint64_t len = 0;
    uint64_t arch = 0;
    uint64_t flags = 0;
};

inline bool fixed_name_is(const uint8_t *p, const char *name) {
    const size_t n = std::strlen(name);
    if (n > 16) return false;
    for (size_t i = 0; i < 16; ++i) {
        const uint8_t want = i < n ? (uint8_t)name[i] : 0;
        if (p[i] != want) return false;
    }
    return true;
}

inline bool parse_macho_at(const uint8_t *d, size_t total, uint64_t base, uint64_t limit,
                           std::vector<ExecRangeRec> &out) {
    if (base > limit || limit > total || limit - base < 32) return false;
    const uint8_t *h = d + base;
    bool little = false;
    if (h[0] == 0xcf && h[1] == 0xfa && h[2] == 0xed && h[3] == 0xfe) little = true;
    else if (h[0] == 0xfe && h[1] == 0xed && h[2] == 0xfa && h[3] == 0xcf) little = false;
    else return false;
    const uint32_t cputype = rd32(h + 4, little);
    const uint32_t filetype = rd32(h + 12, little);
    const uint32_t ncmds = rd32(h + 16, little);
    const uint32_t sizeofcmds = rd32(h + 20, little);
    uint32_t arch = 0;
    if (cputype == 0x01000007u) arch = ARCH_X86;
    else if (cputype == 0x0100000cu) arch = ARCH_ARM64;
    else return false;
    if (filetype < 1 || filetype > 12 || ncmds == 0 || ncmds > 4096 || sizeofcmds > (16u << 20)) return false;
    if (!add_leq(base + 32, sizeofcmds, limit)) return false;
    const uint64_t cmds_end = base + 32 + sizeofcmds;
    uint64_t pos = base + 32;
    size_t ranges_before = out.size();
    bool saw_text_segment = false;
    for (uint32_t ci = 0; ci < ncmds; ++ci) {
        if (pos + 8 > cmds_end) return false;
        const uint32_t cmd = rd32(d + pos, little);
        const uint32_t cmdsize = rd32(d + pos + 4, little);
        if (cmdsize < 8 || (cmdsize & 7) != 0 || pos + cmdsize > cmds_end) return false;
        if (cmd == 0x19u) {
            if (cmdsize < 72) return false;
            const uint32_t nsects = rd32(d + pos + 64, little);
            if (nsects > 4096 || 72ull + (uint64_t)nsects * 80ull > cmdsize) return false;
            const uint64_t fileoff = rd64(d + pos + 40, little);
            const uint64_t filesize = rd64(d + pos + 48, little);
            if (!add_leq(fileoff, filesize, limit - base)) return false;
            if (fixed_name_is(d + pos + 8, "__TEXT")) saw_text_segment = true;
            for (uint32_t si = 0; si < nsects; ++si) {
                const uint64_t sp = pos + 72 + (uint64_t)si * 80;
                const uint64_t secsize = rd64(d + sp + 40, little);
                const uint32_t secoff = rd32(d + sp + 48, little);
                const uint32_t secflags = rd32(d + sp + 64, little);
                const uint32_t sectype = secflags & 0xffu;
                if (!fixed_name_is(d + sp + 16, "__TEXT")) continue;
                if (!fixed_name_is(d + sp, "__text") && !fixed_name_is(d + sp, "__stubs")) continue;
                if (sectype == 1 || sectype == 12 || secsize == 0) continue;
                if ((uint64_t)secoff < fileoff || secsize > fileoff + filesize - secoff) return false;
                if (!add_leq(base + secoff, secsize, limit)) return false;
                if (arch == ARCH_ARM64 && ((base + secoff) & 3) != 0) continue;
                out.push_back({base + secoff, secsize, arch, 0});
            }
        }
        pos += cmdsize;
    }
    if (pos != cmds_end) return false;
    if (!saw_text_segment || out.size() == ranges_before) {
        out.resize(ranges_before);
        return false;
    }
    return true;
}

inline bool parse_fat_macho_at(const uint8_t *d, size_t total, uint64_t base, uint64_t limit,
                               std::vector<ExecRangeRec> &out) {
    if (base > limit || limit > total || limit - base < 8) return false;
    const uint8_t *h = d + base;
    bool be = false;
    if (h[0] == 0xca && h[1] == 0xfe && h[2] == 0xba && h[3] == 0xbe) be = true;
    else if (h[0] == 0xbe && h[1] == 0xba && h[2] == 0xfe && h[3] == 0xca) be = false;
    else return false;
    const uint32_t nfat = be ? be32(h + 4) : le32(h + 4);
    if (nfat == 0 || nfat > 64 || !add_leq(base + 8, (uint64_t)nfat * 20, limit)) return false;
    std::vector<std::pair<uint64_t, uint64_t>> slices;
    for (uint32_t i = 0; i < nfat; ++i) {
        const uint8_t *a = d + base + 8 + (uint64_t)i * 20;
        const uint32_t off = be ? be32(a + 8) : le32(a + 8);
        const uint32_t size = be ? be32(a + 12) : le32(a + 12);
        if (size < 32 || !add_leq(base + off, size, limit)) return false;
        slices.push_back({base + off, size});
    }
    std::sort(slices.begin(), slices.end());
    for (size_t i = 1; i < slices.size(); ++i) {
        if (slices[i].first < slices[i - 1].first + slices[i - 1].second) return false;
    }
    bool any = false;
    for (const auto &s : slices) {
        any = parse_macho_at(d, total, s.first, s.first + s.second, out) || any;
    }
    return any;
}

struct ElfSection {
    uint64_t off = 0;
    uint64_t size = 0;
    uint64_t addr = 0;
    uint32_t type = 0;
    uint32_t flags = 0;
    uint64_t align = 0;
    std::string name;
};

inline bool elf_name_is_code(const std::string &s) {
    if (s == ".text" || s == ".init" || s == ".fini" || s == ".plt") return true;
    return s.rfind(".text.", 0) == 0 || s.rfind(".plt.", 0) == 0;
}

inline bool parse_elf_at(const uint8_t *d, size_t total, uint64_t base, uint64_t limit,
                         std::vector<ExecRangeRec> &out) {
    if (base > limit || limit > total || limit - base < 16) return false;
    const uint8_t *e = d + base;
    if (!(e[0] == 0x7f && e[1] == 'E' && e[2] == 'L' && e[3] == 'F')) return false;
    const uint8_t cls = e[4];
    const uint8_t enc = e[5];
    if ((cls != 1 && cls != 2) || (enc != 1 && enc != 2) || e[6] != 1) return false;
    const bool is64 = cls == 2;
    const bool little = enc == 1;
    const uint64_t ehsize_need = is64 ? 64 : 52;
    if (limit - base < ehsize_need) return false;
    const uint16_t type = rd16(e + 16, little);
    const uint16_t machine = rd16(e + 18, little);
    if (rd32(e + 20, little) != 1 || (type != 1 && type != 2 && type != 3)) return false;
    uint32_t arch = 0;
    if (machine == 62 || machine == 3) arch = ARCH_X86;
    else if (machine == 183) arch = ARCH_ARM64;
    else return false;
    const uint64_t entry = is64 ? rd64(e + 24, little) : rd32(e + 24, little);
    const uint64_t phoff = is64 ? rd64(e + 32, little) : rd32(e + 28, little);
    const uint64_t shoff = is64 ? rd64(e + 40, little) : rd32(e + 32, little);
    const uint16_t ehsize = rd16(e + (is64 ? 52 : 40), little);
    const uint16_t phentsize = rd16(e + (is64 ? 54 : 42), little);
    const uint16_t phnum = rd16(e + (is64 ? 56 : 44), little);
    const uint16_t shentsize = rd16(e + (is64 ? 58 : 46), little);
    const uint16_t shnum = rd16(e + (is64 ? 60 : 48), little);
    const uint16_t shstrndx = rd16(e + (is64 ? 62 : 50), little);
    if (ehsize < ehsize_need || phnum == 0xffff || shstrndx == 0xffff || phnum > 512 || shnum > 4096) return false;
    if (phnum && (phentsize < (is64 ? 56 : 32) || !bounded3(base, phoff, (uint64_t)phentsize * phnum, limit))) return false;
    if (shnum && (shentsize < (is64 ? 64 : 40) || !bounded3(base, shoff, (uint64_t)shentsize * shnum, limit))) return false;

    std::vector<ElfSection> sections;
    bool section_layout_valid = false;
    if (shnum && shoff) {
        section_layout_valid = true;
        sections.resize(shnum);
        for (uint32_t i = 0; i < shnum; ++i) {
            const uint8_t *s = d + base + shoff + (uint64_t)i * shentsize;
            ElfSection sec;
            sec.type = rd32(s + 4, little);
            if (is64) {
                sec.flags = rd32(s + 8, little);
                sec.addr = rd64(s + 16, little);
                sec.off = rd64(s + 24, little);
                sec.size = rd64(s + 32, little);
                sec.align = rd64(s + 48, little);
            } else {
                sec.flags = rd32(s + 8, little);
                sec.addr = rd32(s + 12, little);
                sec.off = rd32(s + 16, little);
                sec.size = rd32(s + 20, little);
                sec.align = rd32(s + 32, little);
            }
            if (sec.type != 8 && !bounded3(base, sec.off, sec.size, limit)) section_layout_valid = false;
            if (sec.align && (sec.align & (sec.align - 1)) != 0) section_layout_valid = false;
            sections[i] = sec;
        }
        if (shstrndx >= shnum) section_layout_valid = false;
        if (section_layout_valid && shstrndx) {
            const ElfSection &str = sections[shstrndx];
            if (str.type == 3 && bounded3(base, str.off, str.size, limit)) {
                for (uint32_t i = 0; i < shnum; ++i) {
                    const uint8_t *s = d + base + shoff + (uint64_t)i * shentsize;
                    const uint32_t noff = rd32(s, little);
                    if (noff >= str.size) {
                        section_layout_valid = false;
                        break;
                    }
                    const char *name = (const char *)(d + base + str.off + noff);
                    const size_t avail = (size_t)(str.size - noff);
                    size_t l = 0;
                    while (l < avail && name[l]) ++l;
                    if (l == avail) {
                        section_layout_valid = false;
                        break;
                    }
                    sections[i].name.assign(name, l);
                }
            }
        }
    }

    size_t before = out.size();
    bool entry_covered = entry == 0;
    if (section_layout_valid) {
        for (const ElfSection &sec : sections) {
            if ((sec.flags & 4u) && sec.type != 8 && sec.size >= 4 && elf_name_is_code(sec.name)) {
                if (entry >= sec.addr && entry < sec.addr + sec.size) entry_covered = true;
                if (arch == ARCH_ARM64 && ((base + sec.off) & 3) != 0) continue;
                out.push_back({base + sec.off, sec.size, arch, 0});
            }
        }
    }
    if (out.size() != before && entry_covered) return true;
    out.resize(before);
    if (!phnum) return false;

    bool saw_exec = false;
    for (uint32_t i = 0; i < phnum; ++i) {
        const uint8_t *p = d + base + phoff + (uint64_t)i * phentsize;
        uint32_t ptype, flags;
        uint64_t off, vaddr, filesz, memsz;
        if (is64) {
            ptype = rd32(p, little);
            flags = rd32(p + 4, little);
            off = rd64(p + 8, little);
            vaddr = rd64(p + 16, little);
            filesz = rd64(p + 32, little);
            memsz = rd64(p + 40, little);
        } else {
            ptype = rd32(p, little);
            off = rd32(p + 4, little);
            vaddr = rd32(p + 8, little);
            filesz = rd32(p + 16, little);
            memsz = rd32(p + 20, little);
            flags = rd32(p + 24, little);
        }
        if (!bounded3(base, off, filesz, limit) || filesz > memsz) return false;
        if (ptype == 1 && (flags & 1u) && filesz >= 4) {
            saw_exec = true;
            if (entry >= vaddr && entry < vaddr + memsz) entry_covered = true;
            if (!(arch == ARCH_ARM64 && ((base + off) & 3) != 0)) {
                out.push_back({base + off, filesz, arch, 0});
            }
        }
    }
    if (!saw_exec || !entry_covered || out.size() == before) {
        out.resize(before);
        return false;
    }
    return true;
}

inline bool parse_pe_at(const uint8_t *d, size_t total, uint64_t base, uint64_t limit,
                        std::vector<ExecRangeRec> &out) {
    if (base > limit || limit > total || limit - base < 64) return false;
    const uint8_t *mz = d + base;
    if (mz[0] != 'M' || mz[1] != 'Z') return false;
    const uint32_t lfanew = le32(mz + 0x3c);
    if (lfanew < 64 || lfanew > (16u << 20) || !add_leq(base + lfanew, 24, limit)) return false;
    const uint8_t *pe = d + base + lfanew;
    if (!(pe[0] == 'P' && pe[1] == 'E' && pe[2] == 0 && pe[3] == 0)) return false;
    const uint16_t machine = le16(pe + 4);
    uint32_t arch = 0;
    if (machine == 0x8664 || machine == 0x014c) arch = ARCH_X86;
    else if (machine == 0xaa64) arch = ARCH_ARM64;
    else return false;
    const uint16_t nsects = le16(pe + 6);
    const uint16_t sizeopt = le16(pe + 20);
    if (nsects == 0 || nsects > 96 || sizeopt < 96 || sizeopt > 1024) return false;
    const uint64_t opt = base + lfanew + 24;
    if (!add_leq(opt, sizeopt + (uint64_t)nsects * 40, limit)) return false;
    const uint16_t magic = le16(d + opt);
    if (magic != 0x10b && magic != 0x20b) return false;
    const uint32_t entry = le32(d + opt + 16);
    const uint64_t table = opt + sizeopt;
    bool entry_covered = entry == 0;
    size_t before = out.size();
    for (uint32_t i = 0; i < nsects; ++i) {
        const uint8_t *s = d + table + (uint64_t)i * 40;
        const uint32_t vsize = le32(s + 8);
        const uint32_t vaddr = le32(s + 12);
        const uint32_t rawsize = le32(s + 16);
        const uint32_t rawptr = le32(s + 20);
        const uint32_t chars = le32(s + 36);
        if (!add_leq(base + rawptr, rawsize, limit)) return false;
        if ((chars & 0x20u) && rawsize >= 5) {
            const uint64_t vend = (uint64_t)vaddr + std::max(vsize, rawsize);
            if (entry >= vaddr && entry < vend) entry_covered = true;
            if (!(arch == ARCH_ARM64 && ((base + rawptr) & 3) != 0)) {
                out.push_back({base + rawptr, rawsize, arch, 0});
            }
        }
    }
    if (!entry_covered || out.size() == before) {
        out.resize(before);
        return false;
    }
    return true;
}

inline std::vector<ExecRangeRec> scan_executable_ranges(const uint8_t *d, size_t n) {
    std::vector<ExecRangeRec> ranges;
    parse_macho_at(d, n, 0, n, ranges);
    if (ranges.empty()) parse_fat_macho_at(d, n, 0, n, ranges);
    if (ranges.empty()) parse_elf_at(d, n, 0, n, ranges);
    if (ranges.empty()) parse_pe_at(d, n, 0, n, ranges);
    for (size_t off = 4; off + 16 <= n; off += 4) {
        const uint8_t *p = d + off;
        if (p[0] == 0x7f && p[1] == 'E' && p[2] == 'L' && p[3] == 'F') {
            parse_elf_at(d, n, off, n, ranges);
        } else if ((p[0] == 0xcf && p[1] == 0xfa && p[2] == 0xed && p[3] == 0xfe) ||
                   (p[0] == 0xfe && p[1] == 0xed && p[2] == 0xfa && p[3] == 0xcf)) {
            parse_macho_at(d, n, off, n, ranges);
        } else if ((p[0] == 0xca && p[1] == 0xfe && p[2] == 0xba && p[3] == 0xbe) ||
                   (p[0] == 0xbe && p[1] == 0xba && p[2] == 0xfe && p[3] == 0xca)) {
            parse_fat_macho_at(d, n, off, n, ranges);
        }
    }
    std::sort(ranges.begin(), ranges.end(), [](const ExecRangeRec &a, const ExecRangeRec &b) {
        if (a.start != b.start) return a.start < b.start;
        return a.len < b.len;
    });
    std::vector<ExecRangeRec> clean;
    for (const ExecRangeRec &r : ranges) {
        if (!r.len || !add_leq(r.start, r.len, n)) continue;
        bool dup = false;
        bool overlap = false;
        for (const ExecRangeRec &q : clean) {
            if (q.start == r.start && q.len == r.len && q.arch == r.arch) dup = true;
            if (r.start < q.start + q.len && q.start < r.start + r.len) overlap = true;
        }
        if (!dup && !overlap) clean.push_back(r);
    }
    return clean;
}

struct WavRec {
    uint64_t start = 0;
    uint64_t len = 0;
    uint64_t channels = 0;
    uint64_t bits = 0;
    uint64_t mode = 0;
};

inline int32_t sign_extend_bits(uint32_t x, unsigned bits) {
    const uint32_t m = 1u << (bits - 1);
    return (int32_t)((int64_t)(x ^ m) - (int64_t)m);
}

inline uint32_t wav_zigzag_encode(int32_t x) {
    return ((uint32_t)x << 1) ^ (uint32_t)(x >> 31);
}

inline int32_t wav_zigzag_decode(uint32_t x) {
    return (int32_t)(x >> 1) ^ -(int32_t)(x & 1u);
}

inline bool wav_orders_from_mode(unsigned mode, unsigned channels, unsigned &order0, unsigned &order1) {
    if (mode & (1u << 10)) {
        order0 = (mode >> 4) & 7u;
        order1 = (mode >> 7) & 7u;
    } else {
        order0 = (mode >> 4) & 3u;
        order1 = order0;
    }
    if (order0 > 4 || order1 > 4) return false;
    if (channels == 1 && order1 > 4) return false;
    return true;
}

inline uint32_t wav_fixed_predict(unsigned order, const uint32_t *hist, size_t frame,
                                  unsigned bits, uint32_t mask) {
    if (!frame || !order) return 0;
    const unsigned effective = std::min<unsigned>(order, (unsigned)frame);
    const int64_t x1 = sign_extend_bits(hist[0], bits);
    const int64_t x2 = sign_extend_bits(hist[1], bits);
    const int64_t x3 = sign_extend_bits(hist[2], bits);
    const int64_t x4 = sign_extend_bits(hist[3], bits);
    int64_t pred = 0;
    if (effective == 1) pred = x1;
    else if (effective == 2) pred = 2 * x1 - x2;
    else if (effective == 3) pred = 3 * x1 - 3 * x2 + x3;
    else pred = 4 * x1 - 6 * x2 + 4 * x3 - x4;
    return (uint32_t)pred & mask;
}

inline bool wav_load_samples(const uint8_t *src, size_t len, unsigned channels, unsigned bits,
                             std::vector<uint32_t> &v, size_t &frames) {
    if ((channels != 1 && channels != 2) || (bits != 16 && bits != 24)) return false;
    const unsigned bytes = bits / 8;
    const size_t frame_bytes = (size_t)channels * bytes;
    if (!frame_bytes || len % frame_bytes != 0) return false;
    frames = len / frame_bytes;
    if (!frames) return false;
    v.resize(frames * channels);
    for (size_t f = 0; f < frames; ++f) {
        for (unsigned c = 0; c < channels; ++c) {
            const uint8_t *p = src + f * frame_bytes + c * bytes;
            uint32_t x = p[0] | ((uint32_t)p[1] << 8);
            if (bytes == 3) x |= (uint32_t)p[2] << 16;
            v[f * channels + c] = x;
        }
    }
    return true;
}

inline void wav_ms_forward(std::vector<uint32_t> &v, size_t frames, unsigned bits) {
    const uint32_t mask = bits == 16 ? 0xffffu : 0xffffffu;
    for (size_t f = 0; f < frames; ++f) {
        const uint32_t l = v[f * 2];
        const uint32_t r = v[f * 2 + 1];
        const uint32_t d = (l - r) & mask;
        const int32_t ds = sign_extend_bits(d, bits);
        const uint32_t m = (r + (uint32_t)(ds >> 1)) & mask;
        v[f * 2] = m;
        v[f * 2 + 1] = d;
    }
}

inline unsigned wav_choose_mode(const uint8_t *src, size_t len, unsigned channels, unsigned bits) {
    std::vector<uint32_t> v;
    size_t frames = 0;
    if (!wav_load_samples(src, len, channels, bits, v, frames)) return 3u | (2u << 4);
    if (channels == 2) wav_ms_forward(v, frames, bits);
    const uint32_t mask = bits == 16 ? 0xffffu : 0xffffffu;
    const unsigned bytes_per_sample = bits / 8;
    unsigned best[2] = {2, 2};
    const size_t sample_frames = std::min<size_t>(frames, 4096);
    for (unsigned c = 0; c < channels; ++c) {
        double best_cost = std::numeric_limits<double>::max();
        for (unsigned order = 1; order <= 4; ++order) {
            std::array<std::array<uint32_t, 256>, 3> counts{};
            uint32_t hist[4] = {0, 0, 0, 0};
            for (size_t f = 0; f < sample_frames; ++f) {
                const uint32_t cur = v[f * channels + c];
                const uint32_t pred = wav_fixed_predict(order, hist, f, bits, mask);
                const uint32_t raw_res = (cur - pred) & mask;
                const uint32_t res = wav_zigzag_encode(sign_extend_bits(raw_res, bits));
                for (unsigned b = 0; b < bytes_per_sample; ++b) {
                    ++counts[b][(res >> (8 * b)) & 0xffu];
                }
                hist[3] = hist[2];
                hist[2] = hist[1];
                hist[1] = hist[0];
                hist[0] = cur;
            }
            double cost = 0.0;
            for (unsigned b = 0; b < bytes_per_sample; ++b) {
                for (uint32_t n : counts[b]) {
                    if (n) cost += (double)n * std::log2((double)sample_frames / (double)n);
                }
            }
            if (cost < best_cost) {
                best_cost = cost;
                best[c] = order;
            }
        }
    }
    unsigned mode = 7u | (1u << 10) | (best[0] << 4);
    if (channels == 2) mode |= best[1] << 7;
    return mode;
}

inline bool wav_forward_core(const uint8_t *src, size_t len, unsigned channels, unsigned bits,
                             unsigned mode, std::vector<uint8_t> &out) {
    if ((channels != 1 && channels != 2) || (bits != 16 && bits != 24)) return false;
    const unsigned bytes = bits / 8;
    size_t frames = 0;
    std::vector<uint32_t> v;
    if (!wav_load_samples(src, len, channels, bits, v, frames)) return false;
    const uint32_t mask = bits == 16 ? 0xffffu : 0xffffffu;
    if (channels == 2 && (mode & 1)) wav_ms_forward(v, frames, bits);
    unsigned order0 = 0, order1 = 0;
    if (!wav_orders_from_mode(mode, channels, order0, order1)) return false;
    for (unsigned c = 0; c < channels; ++c) {
        const unsigned order = c ? order1 : order0;
        if (!order) continue;
        uint32_t hist[4] = {0, 0, 0, 0};
        for (size_t f = 0; f < frames; ++f) {
            const size_t idx = f * channels + c;
            const uint32_t cur = v[idx];
            const uint32_t pred = wav_fixed_predict(order, hist, f, bits, mask);
            uint32_t res = (cur - pred) & mask;
            if (mode & 4) res = wav_zigzag_encode(sign_extend_bits(res, bits));
            hist[3] = hist[2];
            hist[2] = hist[1];
            hist[1] = hist[0];
            hist[0] = cur;
            v[idx] = res;
        }
    }
    out.assign(len, 0);
    size_t q = 0;
    if (mode & 2) {
        for (unsigned c = 0; c < channels; ++c) {
            for (unsigned b = 0; b < bytes; ++b) {
                for (size_t f = 0; f < frames; ++f) {
                    out[q++] = (uint8_t)(v[f * channels + c] >> (8 * b));
                }
            }
        }
    } else {
        for (size_t f = 0; f < frames; ++f) {
            for (unsigned c = 0; c < channels; ++c) {
                for (unsigned b = 0; b < bytes; ++b) out[q++] = (uint8_t)(v[f * channels + c] >> (8 * b));
            }
        }
    }
    return q == len;
}

inline bool wav_inverse_core(const uint8_t *src, size_t len, unsigned channels, unsigned bits,
                             unsigned mode, std::vector<uint8_t> &out) {
    if ((channels != 1 && channels != 2) || (bits != 16 && bits != 24)) return false;
    const unsigned bytes = bits / 8;
    const size_t frame_bytes = (size_t)channels * bytes;
    if (!frame_bytes || len % frame_bytes != 0) return false;
    const size_t frames = len / frame_bytes;
    if (!frames) return false;
    const uint32_t mask = bits == 16 ? 0xffffu : 0xffffffu;
    std::vector<uint32_t> v(frames * channels, 0);
    size_t q = 0;
    if (mode & 2) {
        for (unsigned c = 0; c < channels; ++c) {
            for (unsigned b = 0; b < bytes; ++b) {
                for (size_t f = 0; f < frames; ++f) {
                    if (q >= len) return false;
                    v[f * channels + c] |= (uint32_t)src[q++] << (8 * b);
                }
            }
        }
    } else {
        for (size_t f = 0; f < frames; ++f) {
            for (unsigned c = 0; c < channels; ++c) {
                for (unsigned b = 0; b < bytes; ++b) {
                    if (q >= len) return false;
                    v[f * channels + c] |= (uint32_t)src[q++] << (8 * b);
                }
            }
        }
    }
    unsigned order0 = 0, order1 = 0;
    if (!wav_orders_from_mode(mode, channels, order0, order1)) return false;
    for (unsigned c = 0; c < channels; ++c) {
        const unsigned order = c ? order1 : order0;
        if (!order) continue;
        uint32_t hist[4] = {0, 0, 0, 0};
        for (size_t f = 0; f < frames; ++f) {
            const size_t idx = f * channels + c;
            uint32_t res = v[idx];
            if (mode & 4) res = (uint32_t)wav_zigzag_decode(res) & mask;
            const uint32_t pred = wav_fixed_predict(order, hist, f, bits, mask);
            const uint32_t cur = (res + pred) & mask;
            hist[3] = hist[2];
            hist[2] = hist[1];
            hist[1] = hist[0];
            hist[0] = cur;
            v[idx] = cur;
        }
    }
    if (channels == 2 && (mode & 1)) {
        for (size_t f = 0; f < frames; ++f) {
            const uint32_t m = v[f * 2];
            const uint32_t d = v[f * 2 + 1];
            const int32_t ds = sign_extend_bits(d, bits);
            const uint32_t r = (m - (uint32_t)(ds >> 1)) & mask;
            const uint32_t l = (d + r) & mask;
            v[f * 2] = l;
            v[f * 2 + 1] = r;
        }
    }
    out.assign(len, 0);
    for (size_t f = 0; f < frames; ++f) {
        for (unsigned c = 0; c < channels; ++c) {
            uint8_t *p = out.data() + f * frame_bytes + c * bytes;
            const uint32_t x = v[f * channels + c];
            p[0] = (uint8_t)x;
            p[1] = (uint8_t)(x >> 8);
            if (bytes == 3) p[2] = (uint8_t)(x >> 16);
        }
    }
    return true;
}

inline bool parse_wav_at(const uint8_t *d, size_t n, size_t pos, WavRec &rec) {
    if (pos + 12 > n || std::memcmp(d + pos, "RIFF", 4) != 0 || std::memcmp(d + pos + 8, "WAVE", 4) != 0) return false;
    const uint32_t riff_size = le32(d + pos + 4);
    if (riff_size < 4 || !add_leq(pos + 8, riff_size, n)) return false;
    const uint64_t end = pos + 8 + riff_size;
    uint64_t cp = pos + 12;
    bool have_fmt = false;
    bool have_data = false;
    uint16_t format = 0, channels = 0, bits = 0, block_align = 0;
    uint32_t rate = 0, byte_rate = 0;
    uint64_t data_start = 0, data_len = 0;
    while (cp + 8 <= end) {
        const uint32_t csz = le32(d + cp + 4);
        const uint64_t payload = cp + 8;
        if (csz > end - payload) return false;
        if (std::memcmp(d + cp, "fmt ", 4) == 0) {
            if (have_fmt || csz < 16) return false;
            format = le16(d + payload);
            channels = le16(d + payload + 2);
            rate = le32(d + payload + 4);
            byte_rate = le32(d + payload + 8);
            block_align = le16(d + payload + 12);
            bits = le16(d + payload + 14);
            have_fmt = true;
        } else if (std::memcmp(d + cp, "data", 4) == 0) {
            if (have_data) return false;
            data_start = payload;
            data_len = csz;
            have_data = true;
        }
        cp = payload + csz + (csz & 1u);
    }
    if (cp != end || !have_fmt || !have_data || format != 1 || (channels != 1 && channels != 2)) return false;
    if ((bits != 16 && bits != 24) || rate == 0 || rate > 768000) return false;
    const unsigned bytes = bits / 8;
    if (block_align != channels * bytes || byte_rate != rate * block_align) return false;
    if (!data_len || data_len % block_align != 0 || data_len / block_align < 8) return false;
    rec.start = data_start;
    rec.len = data_len;
    rec.channels = channels;
    rec.bits = bits;
    rec.mode = 3u | (2u << 4);
    return true;
}

static constexpr size_t WAV2_BLOCK_FRAMES = 4096;

struct Wav2ChannelParams {
    uint8_t order = 0;
    uint8_t shift = 0;
    std::array<int16_t, 12> coef{};
};

struct Wav2BlockParams {
    uint8_t stereo_mode = 0; // 0=L/R, 1=Mid/Side, 2=Left/Side, 3=Right/Side
    std::array<Wav2ChannelParams, 2> ch{};
};

struct Wav2Rec {
    uint64_t start = 0;
    uint64_t len = 0;
    uint64_t channels = 0;
    uint64_t bits = 0;
    std::vector<Wav2BlockParams> blocks;
};

struct Wav2Choice {
    uint64_t cost_bits = std::numeric_limits<uint64_t>::max();
    Wav2ChannelParams params;
};

inline bool wav2_valid_order(unsigned order) {
    switch (order) {
        case 0: case 1: case 2: case 4: case 6: case 8: case 10: case 12: return true;
        default: return false;
    }
}

inline int64_t wav2_floor_shift(int64_t x, unsigned shift) {
    if (!shift || x >= 0) return x >> shift;
    const int64_t step = int64_t(1) << shift;
    return -((-x + step - 1) >> shift);
}

inline int32_t wav2_wrap_u32(uint32_t x, unsigned bits) {
    const uint32_t mask = bits == 16 ? 0xffffu : 0xffffffu;
    return sign_extend_bits(x & mask, bits);
}

inline int32_t wav2_wrap_add(int32_t a, int64_t b, unsigned bits) {
    const uint32_t mask = bits == 16 ? 0xffffu : 0xffffffu;
    return sign_extend_bits(((uint32_t)a + (uint32_t)b) & mask, bits);
}

inline int32_t wav2_wrap_sub(int32_t a, int64_t b, unsigned bits) {
    const uint32_t mask = bits == 16 ? 0xffffu : 0xffffffu;
    return sign_extend_bits(((uint32_t)a - (uint32_t)b) & mask, bits);
}

inline int32_t wav2_floor_div2(int32_t x) {
    return x >= 0 ? x / 2 : -(int32_t)(((int64_t)-x + 1) / 2);
}

inline unsigned wav2_zigzag_bits(int32_t x) {
    uint32_t z = wav_zigzag_encode(x);
    unsigned n = 1;
    while (z >>= 1) ++n;
    return n;
}

inline int64_t wav2_predict(const int32_t *x, size_t i, const Wav2ChannelParams &p) {
    int64_t acc = 0;
    for (unsigned j = 0; j < p.order; ++j) acc += (int64_t)p.coef[j] * x[i - j - 1];
    return wav2_floor_shift(acc, p.shift);
}

inline uint64_t wav2_evaluate_lpc(const int32_t *x, size_t n, unsigned bits,
                                  const Wav2ChannelParams &p) {
    uint64_t cost = p.order ? 40ull + 13ull * p.order : 8ull;
    for (size_t i = 0; i < n; ++i) {
        int32_t residual;
        if (i < p.order) {
            residual = x[i];
        } else {
            residual = wav2_wrap_sub(x[i], wav2_predict(x, i, p), bits);
        }
        cost += wav2_zigzag_bits(residual);
    }
    return cost;
}

inline void wav2_levinson(const std::array<double, 13> &r,
                          std::array<std::array<double, 12>, 13> &lpc) {
    for (auto &row : lpc) row.fill(0.0);
    if (!(r[0] > 0.0) || !std::isfinite(r[0])) return;
    lpc[1][0] = r[1] / r[0];
    double err = r[0] - r[1] * lpc[1][0];
    for (unsigned m = 1; m < 12; ++m) {
        if (!(err > r[0] * 1e-14) || !std::isfinite(err)) break;
        double num = r[m + 1];
        for (unsigned j = 0; j < m; ++j) num -= lpc[m][j] * r[m - j];
        const double alpha = num / err;
        if (!std::isfinite(alpha) || std::fabs(alpha) >= 1.0) break;
        lpc[m + 1][m] = alpha;
        for (unsigned j = 0; j < m; ++j) {
            lpc[m + 1][j] = lpc[m][j] - alpha * lpc[m][m - 1 - j];
        }
        err *= 1.0 - alpha * alpha;
    }
}

inline bool wav2_quantize_order(const std::array<std::array<double, 12>, 13> &lpc,
                                unsigned order, Wav2ChannelParams &p) {
    if (!wav2_valid_order(order) || order > 12) return false;
    p.order = (uint8_t)order;
    p.shift = 0;
    p.coef.fill(0);
    if (!order) return true;
    double maxabs = 0.0;
    for (unsigned j = 0; j < order; ++j) maxabs = std::max(maxabs, std::fabs(lpc[order][j]));
    if (!(maxabs > 0.0) || !std::isfinite(maxabs)) {
        p.order = 0;
        return true;
    }
    unsigned shift = 0;
    while (shift < 15 && maxabs * std::ldexp(1.0, (int)shift + 1) <= 2047.0) ++shift;
    bool nonzero = false;
    for (unsigned j = 0; j < order; ++j) {
        const double scaled = std::ldexp(lpc[order][j], (int)shift);
        int64_t q = (int64_t)std::llround(scaled);
        q = std::max<int64_t>(-2048, std::min<int64_t>(2047, q));
        p.coef[j] = (int16_t)q;
        nonzero |= q != 0;
    }
    if (!nonzero) {
        p.order = 0;
        p.shift = 0;
        p.coef.fill(0);
    } else {
        p.shift = (uint8_t)shift;
    }
    return true;
}

inline Wav2Choice wav2_analyze_channel(const int32_t *x, size_t n, unsigned bits) {
    Wav2Choice best;
    Wav2ChannelParams raw;
    best.params = raw;
    best.cost_bits = wav2_evaluate_lpc(x, n, bits, raw);
    if (n < 8 || n > WAV2_BLOCK_FRAMES) return best;

    std::array<double, WAV2_BLOCK_FRAMES> windowed{};
    const double pi2 = 6.283185307179586476925287;
    const double denom = n > 1 ? (double)(n - 1) : 1.0;
    for (size_t i = 0; i < n; ++i) {
        const double w = 0.5 - 0.5 * std::cos(pi2 * (double)i / denom);
        windowed[i] = (double)x[i] * w;
    }
    std::array<double, 13> r{};
    for (unsigned lag = 0; lag <= 12; ++lag) {
        double sum = 0.0;
        for (size_t i = lag; i < n; ++i) sum += windowed[i] * windowed[i - lag];
        r[lag] = sum;
    }
    std::array<std::array<double, 12>, 13> lpc;
    wav2_levinson(r, lpc);
    static constexpr unsigned orders[7] = {1, 2, 4, 6, 8, 10, 12};
    for (unsigned order : orders) {
        if (order >= n) continue;
        Wav2ChannelParams p;
        if (!wav2_quantize_order(lpc, order, p)) continue;
        const uint64_t cost = wav2_evaluate_lpc(x, n, bits, p);
        if (cost < best.cost_bits) {
            best.cost_bits = cost;
            best.params = p;
        }
    }
    return best;
}

inline void wav2_stereo_forward_pair(unsigned mode, int32_t l, int32_t r, unsigned bits,
                                     int32_t &a, int32_t &b) {
    const int32_t side = wav2_wrap_sub(l, r, bits);
    switch (mode) {
        case 1: {
            const int32_t mid = wav2_wrap_add(r, wav2_floor_div2(side), bits);
            a = mid;
            b = side;
            break;
        }
        case 2:
            a = l;
            b = side;
            break;
        case 3:
            a = side;
            b = r;
            break;
        default:
            a = l;
            b = r;
            break;
    }
}

inline void wav2_stereo_inverse_pair(unsigned mode, int32_t a, int32_t b, unsigned bits,
                                     int32_t &l, int32_t &r) {
    switch (mode) {
        case 1: {
            r = wav2_wrap_sub(a, wav2_floor_div2(b), bits);
            l = wav2_wrap_add(b, r, bits);
            break;
        }
        case 2:
            l = a;
            r = wav2_wrap_sub(a, b, bits);
            break;
        case 3:
            r = b;
            l = wav2_wrap_add(a, r, bits);
            break;
        default:
            l = a;
            r = b;
            break;
    }
}

inline bool wav2_forward_core(const uint8_t *src, size_t len, unsigned channels, unsigned bits,
                              std::vector<Wav2BlockParams> &blocks, std::vector<uint8_t> &out) {
    if ((channels != 1 && channels != 2) || (bits != 16 && bits != 24)) return false;
    const unsigned bytes = bits / 8;
    size_t frames = 0;
    std::vector<uint32_t> v;
    if (!wav_load_samples(src, len, channels, bits, v, frames)) return false;
    const size_t block_count = (frames + WAV2_BLOCK_FRAMES - 1) / WAV2_BLOCK_FRAMES;
    blocks.clear();
    blocks.reserve(block_count);
    out.assign(len, 0);

    for (size_t bi = 0; bi < block_count; ++bi) {
        const size_t begin = bi * WAV2_BLOCK_FRAMES;
        const size_t n = std::min(WAV2_BLOCK_FRAMES, frames - begin);
        std::array<int32_t, WAV2_BLOCK_FRAMES> left{};
        std::array<int32_t, WAV2_BLOCK_FRAMES> right{};
        std::array<int32_t, WAV2_BLOCK_FRAMES> mid{};
        std::array<int32_t, WAV2_BLOCK_FRAMES> side{};
        for (size_t i = 0; i < n; ++i) {
            left[i] = sign_extend_bits(v[(begin + i) * channels], bits);
            if (channels == 2) {
                right[i] = sign_extend_bits(v[(begin + i) * channels + 1], bits);
                wav2_stereo_forward_pair(1, left[i], right[i], bits, mid[i], side[i]);
            }
        }

        Wav2Choice cl = wav2_analyze_channel(left.data(), n, bits);
        Wav2Choice cr, cm, cs;
        if (channels == 2) {
            cr = wav2_analyze_channel(right.data(), n, bits);
            cm = wav2_analyze_channel(mid.data(), n, bits);
            cs = wav2_analyze_channel(side.data(), n, bits);
        }

        Wav2BlockParams bp;
        if (channels == 1) {
            bp.stereo_mode = 0;
            bp.ch[0] = cl.params;
        } else {
            const uint64_t costs[4] = {
                cl.cost_bits + cr.cost_bits,
                cm.cost_bits + cs.cost_bits,
                cl.cost_bits + cs.cost_bits,
                cr.cost_bits + cs.cost_bits
            };
            unsigned best_mode = 0;
            for (unsigned mode = 1; mode < 4; ++mode) {
                if (costs[mode] < costs[best_mode]) best_mode = mode;
            }
            bp.stereo_mode = (uint8_t)best_mode;
            switch (best_mode) {
                case 1:
                    bp.ch[0] = cm.params;
                    bp.ch[1] = cs.params;
                    break;
                case 2:
                    bp.ch[0] = cl.params;
                    bp.ch[1] = cs.params;
                    break;
                case 3:
                    bp.ch[0] = cs.params;
                    bp.ch[1] = cr.params;
                    break;
                default:
                    bp.ch[0] = cl.params;
                    bp.ch[1] = cr.params;
                    break;
            }
        }
        blocks.push_back(bp);

        std::array<int32_t, WAV2_BLOCK_FRAMES> ta{};
        std::array<int32_t, WAV2_BLOCK_FRAMES> tb{};
        for (size_t i = 0; i < n; ++i) {
            if (channels == 2) wav2_stereo_forward_pair(bp.stereo_mode, left[i], right[i], bits, ta[i], tb[i]);
            else ta[i] = left[i];
        }
        for (unsigned c = 0; c < channels; ++c) {
            const Wav2ChannelParams &p = bp.ch[c];
            const int32_t *x = c ? tb.data() : ta.data();
            for (size_t i = 0; i < n; ++i) {
                int32_t residual;
                if (i < p.order) residual = x[i];
                else residual = wav2_wrap_sub(x[i], wav2_predict(x, i, p), bits);
                const uint32_t z = wav_zigzag_encode(residual);
                const size_t frame = begin + i;
                for (unsigned b = 0; b < bytes; ++b) {
                    out[((size_t)c * bytes + b) * frames + frame] = (uint8_t)(z >> (8 * b));
                }
            }
        }
    }
    return true;
}

inline bool wav2_inverse_core(const uint8_t *src, size_t len, unsigned channels, unsigned bits,
                              const std::vector<Wav2BlockParams> &blocks, std::vector<uint8_t> &out) {
    if ((channels != 1 && channels != 2) || (bits != 16 && bits != 24)) return false;
    const unsigned bytes = bits / 8;
    const size_t frame_bytes = (size_t)channels * bytes;
    if (!frame_bytes || len % frame_bytes != 0) return false;
    const size_t frames = len / frame_bytes;
    if (!frames) return false;
    const size_t block_count = (frames + WAV2_BLOCK_FRAMES - 1) / WAV2_BLOCK_FRAMES;
    if (blocks.size() != block_count) return false;
    out.assign(len, 0);

    for (size_t bi = 0; bi < block_count; ++bi) {
        const size_t begin = bi * WAV2_BLOCK_FRAMES;
        const size_t n = std::min(WAV2_BLOCK_FRAMES, frames - begin);
        const Wav2BlockParams &bp = blocks[bi];
        if (channels == 1 && bp.stereo_mode != 0) return false;
        if (bp.stereo_mode > 3) return false;
        std::array<int32_t, WAV2_BLOCK_FRAMES> ta{};
        std::array<int32_t, WAV2_BLOCK_FRAMES> tb{};
        for (unsigned c = 0; c < channels; ++c) {
            const Wav2ChannelParams &p = bp.ch[c];
            if (!wav2_valid_order(p.order) || p.shift > 15) return false;
            int32_t *x = c ? tb.data() : ta.data();
            for (size_t i = 0; i < n; ++i) {
                uint32_t z = 0;
                const size_t frame = begin + i;
                for (unsigned b = 0; b < bytes; ++b) {
                    z |= (uint32_t)src[((size_t)c * bytes + b) * frames + frame] << (8 * b);
                }
                const int32_t residual = wav_zigzag_decode(z);
                if (i < p.order) x[i] = wav2_wrap_u32((uint32_t)residual, bits);
                else x[i] = wav2_wrap_add(residual, wav2_predict(x, i, p), bits);
            }
        }
        for (size_t i = 0; i < n; ++i) {
            int32_t vals[2] = {ta[i], 0};
            if (channels == 2) {
                int32_t l = 0, r = 0;
                wav2_stereo_inverse_pair(bp.stereo_mode, ta[i], tb[i], bits, l, r);
                vals[0] = l;
                vals[1] = r;
            }
            for (unsigned c = 0; c < channels; ++c) {
                uint8_t *dst = out.data() + (begin + i) * frame_bytes + c * bytes;
                const uint32_t x = (uint32_t)vals[c];
                dst[0] = (uint8_t)x;
                dst[1] = (uint8_t)(x >> 8);
                if (bytes == 3) dst[2] = (uint8_t)(x >> 16);
            }
        }
    }
    return true;
}

inline void wav2_append_record(std::vector<uint8_t> &payload, const Wav2Rec &r) {
    put_uvar(payload, r.start);
    put_uvar(payload, r.len);
    put_uvar(payload, r.channels);
    put_uvar(payload, r.bits);
    put_uvar(payload, r.blocks.size());
    for (const Wav2BlockParams &b : r.blocks) {
        put_uvar(payload, b.stereo_mode);
        for (unsigned c = 0; c < r.channels; ++c) {
            const Wav2ChannelParams &p = b.ch[c];
            put_uvar(payload, p.order);
            put_uvar(payload, p.shift);
            for (unsigned j = 0; j < p.order; ++j) {
                put_uvar(payload, wav_zigzag_encode((int32_t)p.coef[j]));
            }
        }
    }
}

inline bool wav2_parse_record(const uint8_t *&p, const uint8_t *end, Wav2Rec &r) {
    uint64_t block_count;
    if (!get_uvar(p, end, r.start) || !get_uvar(p, end, r.len) ||
        !get_uvar(p, end, r.channels) || !get_uvar(p, end, r.bits) ||
        !get_uvar(p, end, block_count)) return false;
    if ((r.channels != 1 && r.channels != 2) || (r.bits != 16 && r.bits != 24) ||
        !r.len || r.len > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    const uint64_t frame_bytes = r.channels * (r.bits / 8);
    if (!frame_bytes || r.len % frame_bytes != 0) return false;
    const uint64_t frames = r.len / frame_bytes;
    if (!frames) return false;
    const uint64_t expected_blocks = (frames + WAV2_BLOCK_FRAMES - 1) / WAV2_BLOCK_FRAMES;
    if (block_count != expected_blocks || block_count > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    r.blocks.clear();
    r.blocks.resize((size_t)block_count);
    for (Wav2BlockParams &b : r.blocks) {
        uint64_t stereo;
        if (!get_uvar(p, end, stereo) || stereo > 3 || (r.channels == 1 && stereo != 0)) return false;
        b.stereo_mode = (uint8_t)stereo;
        for (unsigned c = 0; c < r.channels; ++c) {
            uint64_t order, shift;
            if (!get_uvar(p, end, order) || !get_uvar(p, end, shift) ||
                !wav2_valid_order((unsigned)order) || shift > 15) return false;
            b.ch[c].order = (uint8_t)order;
            b.ch[c].shift = (uint8_t)shift;
            b.ch[c].coef.fill(0);
            for (unsigned j = 0; j < order; ++j) {
                uint64_t z;
                if (!get_uvar(p, end, z) || z > 8192) return false;
                const int32_t coef = wav_zigzag_decode((uint32_t)z);
                if (coef < -2048 || coef > 2047) return false;
                b.ch[c].coef[j] = (int16_t)coef;
            }
        }
    }
    return true;
}


static constexpr size_t AUDIO_V3_MAX_BLOCK_FRAMES = 8192;
static constexpr size_t AUDIO_V3_PROBE_FRAMES = 512;

struct AudioV3ChannelParams {
    uint8_t order = 0;
    uint8_t shift = 0;
    uint8_t rice = 0;
    std::array<int16_t, 16> coef{};
};

struct AudioV3BlockParams {
    uint32_t frames = 0;
    uint8_t stereo_mode = 0;
    uint8_t coding_mode = 0;
    std::array<AudioV3ChannelParams, 2> ch{};
};

struct AudioV3Rec {
    uint64_t start = 0;
    uint64_t len = 0;
    uint64_t channels = 0;
    uint64_t bits = 0;
    uint64_t endian = 0;
    std::vector<AudioV3BlockParams> blocks;
};

struct AudioV3Choice {
    uint64_t cost_bits = std::numeric_limits<uint64_t>::max();
    uint64_t payload_bits = 0;
    uint64_t packed_bytes = 0;
    AudioV3ChannelParams params;
};

inline bool audio_v3_shape_valid(unsigned channels, unsigned bits, unsigned endian) {
    return (channels == 1 || channels == 2) && (bits == 16 || bits == 24) && endian <= 1;
}

inline bool audio_v3_load_samples(const uint8_t *src, size_t len, unsigned channels, unsigned bits,
                                  unsigned endian, std::vector<int32_t> &v, size_t &frames) {
    if (!src || !audio_v3_shape_valid(channels, bits, endian)) return false;
    const unsigned bytes = bits / 8;
    const size_t frame_bytes = (size_t)channels * bytes;
    if (!frame_bytes || len % frame_bytes != 0) return false;
    frames = len / frame_bytes;
    if (!frames || frames > std::numeric_limits<size_t>::max() / channels) return false;
    v.resize(frames * channels);
    for (size_t f = 0; f < frames; ++f) {
        for (unsigned c = 0; c < channels; ++c) {
            const uint8_t *p = src + f * frame_bytes + c * bytes;
            uint32_t x = 0;
            if (!endian) {
                for (unsigned b = 0; b < bytes; ++b) x |= (uint32_t)p[b] << (8 * b);
            } else {
                for (unsigned b = 0; b < bytes; ++b) x = (x << 8) | p[b];
            }
            v[f * channels + c] = sign_extend_bits(x, bits);
        }
    }
    return true;
}

inline void audio_v3_store_sample(uint8_t *dst, int32_t x, unsigned bits, unsigned endian) {
    const unsigned bytes = bits / 8;
    const uint32_t u = (uint32_t)x;
    if (!endian) {
        for (unsigned b = 0; b < bytes; ++b) dst[b] = (uint8_t)(u >> (8 * b));
    } else {
        for (unsigned b = 0; b < bytes; ++b) dst[b] = (uint8_t)(u >> (8 * (bytes - 1 - b)));
    }
}

inline void audio_v3_choose_partition(const std::vector<int32_t> &samples, size_t frames,
                                      unsigned channels, std::vector<size_t> &partition) {
    partition.clear();
    if (!frames) return;
    const size_t units = (frames + AUDIO_V3_PROBE_FRAMES - 1) / AUDIO_V3_PROBE_FRAMES;
    std::vector<double> energy(units, 0.0), rho(units, 0.0), flux(units, 0.0);
    for (size_t u = 0; u < units; ++u) {
        const size_t begin = u * AUDIO_V3_PROBE_FRAMES;
        const size_t end = std::min(frames, begin + AUDIO_V3_PROBE_FRAMES);
        double ss = 0.0, sp = 0.0;
        size_t count = 0;
        for (size_t f = begin; f < end; ++f) {
            for (unsigned c = 0; c < channels; ++c) {
                const double x = (double)samples[f * channels + c];
                ss += x * x;
                if (f != begin) sp += x * (double)samples[(f - 1) * channels + c];
                ++count;
            }
        }
        energy[u] = ss / (double)std::max<size_t>(count, 1) + 1.0;
        rho[u] = ss > 0.0 ? sp / ss : 0.0;
    }
    for (size_t i = 1; i < units; ++i) {
        flux[i] = std::fabs(std::log(energy[i] / energy[i - 1])) + 1.5 * std::fabs(rho[i] - rho[i - 1]);
    }

    size_t pos = 0;
    while (pos < frames) {
        const size_t remaining = frames - pos;
        if (remaining < 1536) {
            partition.push_back(remaining);
            break;
        }
        size_t maxcand = std::min<size_t>(AUDIO_V3_MAX_BLOCK_FRAMES, remaining);
        size_t pow = 1024;
        while (pow * 2 <= maxcand) pow *= 2;
        size_t chosen = 1024;
        for (size_t cand = pow;; cand >>= 1) {
            if (cand <= 1024) {
                chosen = std::min<size_t>(1024, remaining);
                break;
            }
            const size_t first_unit = pos / AUDIO_V3_PROBE_FRAMES;
            const size_t internal = cand / AUDIO_V3_PROBE_FRAMES;
            double sum = 0.0, peak = 0.0;
            size_t terms = 0;
            for (size_t j = 1; j + 1 < internal; ++j) {
                const size_t fi = first_unit + j;
                if (fi < units) {
                    sum += flux[fi];
                    peak = std::max(peak, flux[fi]);
                    ++terms;
                }
            }
            const double avg = terms ? sum / (double)terms : 0.0;
            const double scale = std::log2((double)cand / 1024.0);
            const double limit = 0.42 + 0.09 * scale;
            if (avg <= limit && peak <= limit * 2.2) {
                chosen = cand;
                break;
            }
            if (cand == 1024) break;
        }
        if (!chosen || chosen > remaining) chosen = remaining;
        partition.push_back(chosen);
        pos += chosen;
    }
}

inline void audio_v3_levinson(const std::array<double, 17> &r,
                              std::array<std::array<double, 16>, 17> &lpc) {
    for (auto &row : lpc) row.fill(0.0);
    if (!(r[0] > 0.0) || !std::isfinite(r[0])) return;
    lpc[1][0] = r[1] / r[0];
    double err = r[0] - r[1] * lpc[1][0];
    for (unsigned m = 1; m < 16; ++m) {
        if (!(err > r[0] * 1e-14) || !std::isfinite(err)) break;
        double num = r[m + 1];
        for (unsigned j = 0; j < m; ++j) num -= lpc[m][j] * r[m - j];
        const double alpha = num / err;
        if (!std::isfinite(alpha) || std::fabs(alpha) >= 1.0) break;
        lpc[m + 1][m] = alpha;
        for (unsigned j = 0; j < m; ++j) lpc[m + 1][j] = lpc[m][j] - alpha * lpc[m][m - 1 - j];
        err *= 1.0 - alpha * alpha;
    }
}

inline bool audio_v3_quantize_order(const std::array<std::array<double, 16>, 17> &lpc,
                                    unsigned order, AudioV3ChannelParams &p) {
    if (order > 16) return false;
    p.order = (uint8_t)order;
    p.shift = 0;
    p.rice = 0;
    p.coef.fill(0);
    if (!order) return true;
    double maxabs = 0.0;
    for (unsigned j = 0; j < order; ++j) maxabs = std::max(maxabs, std::fabs(lpc[order][j]));
    if (!(maxabs > 0.0) || !std::isfinite(maxabs)) {
        p.order = 0;
        return true;
    }
    unsigned shift = 0;
    while (shift < 15 && maxabs * std::ldexp(1.0, (int)shift + 1) <= 8191.0) ++shift;
    bool nonzero = false;
    for (unsigned j = 0; j < order; ++j) {
        const double scaled = std::ldexp(lpc[order][j], (int)shift);
        int64_t q = (int64_t)std::llround(scaled);
        q = std::max<int64_t>(-8191, std::min<int64_t>(8191, q));
        p.coef[j] = (int16_t)q;
        nonzero |= q != 0;
    }
    if (!nonzero) {
        p.order = 0;
        p.shift = 0;
        p.coef.fill(0);
    } else {
        p.shift = (uint8_t)shift;
    }
    return true;
}

inline int64_t audio_v3_predict(const int32_t *x, size_t i, const AudioV3ChannelParams &p) {
    int64_t acc = 0;
    for (unsigned j = 0; j < p.order; ++j) acc += (int64_t)p.coef[j] * x[i - j - 1];
    return wav2_floor_shift(acc, p.shift);
}

template<unsigned ORDER>
inline AudioV3Choice audio_v3_evaluate_order_impl(const int32_t *x, size_t n, unsigned bits,
                                                  AudioV3ChannelParams p) {
    AudioV3Choice choice;
    choice.params = p;
    if (ORDER >= n && ORDER != 0) return choice;
    std::array<uint32_t, AUDIO_V3_MAX_BLOCK_FRAMES> zvals{};
    std::array<uint64_t, 25> qsum{};
    const size_t m = n - ORDER;
    const uint64_t warm_bits = (uint64_t)ORDER * bits;
    for (size_t i = ORDER; i < n; ++i) {
        int64_t acc = 0;
        for (unsigned j = 0; j < ORDER; ++j) acc += (int64_t)p.coef[j] * x[i - j - 1];
        const int64_t pred = wav2_floor_shift(acc, p.shift);
        const int32_t residual = wav2_wrap_sub(x[i], pred, bits);
        const uint32_t z = wav_zigzag_encode(residual);
        zvals[i - ORDER] = z;
        uint32_t q = z;
        for (unsigned k = 0; k <= bits && q; ++k) {
            qsum[k] += q;
            q >>= 1;
        }
    }
    uint64_t best_payload = std::numeric_limits<uint64_t>::max();
    unsigned best_rice = 0;
    for (unsigned k = 0; k <= bits; ++k) {
        const uint64_t cost = warm_bits + qsum[k] + (uint64_t)m * (1u + k);
        if (cost < best_payload) {
            best_payload = cost;
            best_rice = k;
        }
    }
    choice.params.rice = (uint8_t)best_rice;
    choice.payload_bits = best_payload;
    choice.packed_bytes = (best_payload + 7) / 8;
    choice.cost_bits = best_payload + 56 + (ORDER ? 20 + 15ull * ORDER : 0);
    return choice;
}

inline AudioV3Choice audio_v3_evaluate_order(const int32_t *x, size_t n, unsigned bits,
                                             AudioV3ChannelParams p) {
    switch (p.order) {
        case 0: return audio_v3_evaluate_order_impl<0>(x, n, bits, p);
        case 1: return audio_v3_evaluate_order_impl<1>(x, n, bits, p);
        case 2: return audio_v3_evaluate_order_impl<2>(x, n, bits, p);
        case 3: return audio_v3_evaluate_order_impl<3>(x, n, bits, p);
        case 4: return audio_v3_evaluate_order_impl<4>(x, n, bits, p);
        case 5: return audio_v3_evaluate_order_impl<5>(x, n, bits, p);
        case 6: return audio_v3_evaluate_order_impl<6>(x, n, bits, p);
        case 7: return audio_v3_evaluate_order_impl<7>(x, n, bits, p);
        case 8: return audio_v3_evaluate_order_impl<8>(x, n, bits, p);
        case 9: return audio_v3_evaluate_order_impl<9>(x, n, bits, p);
        case 10: return audio_v3_evaluate_order_impl<10>(x, n, bits, p);
        case 11: return audio_v3_evaluate_order_impl<11>(x, n, bits, p);
        case 12: return audio_v3_evaluate_order_impl<12>(x, n, bits, p);
        case 13: return audio_v3_evaluate_order_impl<13>(x, n, bits, p);
        case 14: return audio_v3_evaluate_order_impl<14>(x, n, bits, p);
        case 15: return audio_v3_evaluate_order_impl<15>(x, n, bits, p);
        default: return audio_v3_evaluate_order_impl<16>(x, n, bits, p);
    }
}

inline AudioV3Choice audio_v3_analyze_channel(const int32_t *x, size_t n, unsigned bits) {
    AudioV3ChannelParams raw;
    AudioV3Choice best = audio_v3_evaluate_order(x, n, bits, raw);
    if (n < 8 || n > AUDIO_V3_MAX_BLOCK_FRAMES) return best;

    std::array<double, AUDIO_V3_MAX_BLOCK_FRAMES> windowed{};
    const double pi2 = 6.283185307179586476925287;
    const double denom = n > 1 ? (double)(n - 1) : 1.0;
    for (size_t i = 0; i < n; ++i) {
        const double w = 0.5 - 0.5 * std::cos(pi2 * (double)i / denom);
        windowed[i] = (double)x[i] * w;
    }
    std::array<double, 17> r{};
    for (unsigned lag = 0; lag <= 16; ++lag) {
        double sum = 0.0;
        for (size_t i = lag; i < n; ++i) sum += windowed[i] * windowed[i - lag];
        r[lag] = sum;
    }
    std::array<std::array<double, 16>, 17> lpc;
    audio_v3_levinson(r, lpc);
    const unsigned maxorder = (unsigned)std::min<size_t>(16, n - 1);
    for (unsigned order = 1; order <= maxorder; ++order) {
        AudioV3ChannelParams p;
        if (!audio_v3_quantize_order(lpc, order, p)) continue;
        AudioV3Choice candidate = audio_v3_evaluate_order(x, n, bits, p);
        if (candidate.cost_bits < best.cost_bits) best = candidate;
    }
    return best;
}

struct AudioV3BitWriter {
    uint8_t *dst = nullptr;
    size_t cap_bits = 0;
    size_t bitpos = 0;

    inline bool write_bit(unsigned bit) {
        if (bitpos >= cap_bits) return false;
        if (bit) dst[bitpos >> 3] |= (uint8_t)(1u << (bitpos & 7));
        ++bitpos;
        return true;
    }
    inline bool write_bits(uint32_t v, unsigned count) {
        if (count > 32) return false;
        for (unsigned i = 0; i < count; ++i) {
            if (!write_bit((v >> i) & 1u)) return false;
        }
        return true;
    }
    inline bool write_rice(uint32_t z, unsigned rice) {
        const uint32_t q = z >> rice;
        for (uint32_t i = 0; i < q; ++i) {
            if (!write_bit(0)) return false;
        }
        return write_bit(1) && write_bits(z & ((uint32_t(1) << rice) - 1u), rice);
    }
    inline bool align_zero() {
        while (bitpos & 7) {
            if (!write_bit(0)) return false;
        }
        return true;
    }
};

struct AudioV3BitReader {
    const uint8_t *src = nullptr;
    size_t cap_bits = 0;
    size_t bitpos = 0;

    inline bool read_bit(unsigned &bit) {
        if (bitpos >= cap_bits) return false;
        bit = (src[bitpos >> 3] >> (bitpos & 7)) & 1u;
        ++bitpos;
        return true;
    }
    inline bool read_bits(unsigned count, uint32_t &v) {
        if (count > 32) return false;
        v = 0;
        for (unsigned i = 0; i < count; ++i) {
            unsigned bit = 0;
            if (!read_bit(bit)) return false;
            v |= (uint32_t)bit << i;
        }
        return true;
    }
    inline bool read_rice(unsigned rice, uint32_t mask, uint32_t &z) {
        uint32_t q = 0;
        const uint32_t maxq = mask >> rice;
        for (;;) {
            unsigned bit = 0;
            if (!read_bit(bit)) return false;
            if (bit) break;
            if (q >= maxq) return false;
            ++q;
        }
        uint32_t low = 0;
        if (!read_bits(rice, low)) return false;
        const uint64_t v = ((uint64_t)q << rice) | low;
        if (v > mask) return false;
        z = (uint32_t)v;
        return true;
    }
    inline bool align_zero() {
        while (bitpos & 7) {
            unsigned bit = 0;
            if (!read_bit(bit) || bit) return false;
        }
        return true;
    }
};

inline bool audio_v3_forward_core(const uint8_t *src, size_t len, unsigned channels, unsigned bits,
                                  unsigned endian, std::vector<AudioV3BlockParams> &blocks,
                                  std::vector<uint8_t> &out) {
    if (!audio_v3_shape_valid(channels, bits, endian)) return false;
    const unsigned bytes = bits / 8;
    const size_t frame_bytes = (size_t)channels * bytes;
    size_t frames = 0;
    std::vector<int32_t> samples;
    if (!audio_v3_load_samples(src, len, channels, bits, endian, samples, frames)) return false;
    std::vector<size_t> partition;
    audio_v3_choose_partition(samples, frames, channels, partition);
    if (partition.empty()) return false;
    blocks.clear();
    blocks.reserve(partition.size());
    out.assign(len, 0);

    size_t begin = 0;
    for (size_t n : partition) {
        if (!n || n > AUDIO_V3_MAX_BLOCK_FRAMES || n > frames - begin) return false;
        std::array<int32_t, AUDIO_V3_MAX_BLOCK_FRAMES> left{};
        std::array<int32_t, AUDIO_V3_MAX_BLOCK_FRAMES> right{};
        std::array<int32_t, AUDIO_V3_MAX_BLOCK_FRAMES> mid{};
        std::array<int32_t, AUDIO_V3_MAX_BLOCK_FRAMES> side{};
        for (size_t i = 0; i < n; ++i) {
            left[i] = samples[(begin + i) * channels];
            if (channels == 2) {
                right[i] = samples[(begin + i) * channels + 1];
                wav2_stereo_forward_pair(1, left[i], right[i], bits, mid[i], side[i]);
            }
        }
        AudioV3Choice cl = audio_v3_analyze_channel(left.data(), n, bits);
        AudioV3Choice cr, cm, cs;
        if (channels == 2) {
            cr = audio_v3_analyze_channel(right.data(), n, bits);
            cm = audio_v3_analyze_channel(mid.data(), n, bits);
            cs = audio_v3_analyze_channel(side.data(), n, bits);
        }

        AudioV3BlockParams bp;
        bp.frames = (uint32_t)n;
        uint64_t packed_total = cl.packed_bytes;
        if (channels == 1) {
            bp.stereo_mode = 0;
            bp.ch[0] = cl.params;
        } else {
            const uint64_t costs[4] = {
                cl.cost_bits + cr.cost_bits,
                cm.cost_bits + cs.cost_bits,
                cl.cost_bits + cs.cost_bits,
                cr.cost_bits + cs.cost_bits
            };
            unsigned best_mode = 0;
            for (unsigned mode = 1; mode < 4; ++mode) {
                if (costs[mode] < costs[best_mode]) best_mode = mode;
            }
            bp.stereo_mode = (uint8_t)best_mode;
            switch (best_mode) {
                case 1:
                    bp.ch[0] = cm.params;
                    bp.ch[1] = cs.params;
                    packed_total = cm.packed_bytes + cs.packed_bytes;
                    break;
                case 2:
                    bp.ch[0] = cl.params;
                    bp.ch[1] = cs.params;
                    packed_total = cl.packed_bytes + cs.packed_bytes;
                    break;
                case 3:
                    bp.ch[0] = cs.params;
                    bp.ch[1] = cr.params;
                    packed_total = cs.packed_bytes + cr.packed_bytes;
                    break;
                default:
                    bp.ch[0] = cl.params;
                    bp.ch[1] = cr.params;
                    packed_total = cl.packed_bytes + cr.packed_bytes;
                    break;
            }
        }
        const size_t region_len = n * frame_bytes;
        bp.coding_mode = packed_total + 16 < region_len ? 1 : 0;
        blocks.push_back(bp);

        std::array<int32_t, AUDIO_V3_MAX_BLOCK_FRAMES> ta{};
        std::array<int32_t, AUDIO_V3_MAX_BLOCK_FRAMES> tb{};
        for (size_t i = 0; i < n; ++i) {
            if (channels == 2) wav2_stereo_forward_pair(bp.stereo_mode, left[i], right[i], bits, ta[i], tb[i]);
            else ta[i] = left[i];
        }
        uint8_t *region = out.data() + begin * frame_bytes;
        if (bp.coding_mode) {
            AudioV3BitWriter bw{region, region_len * 8, 0};
            for (unsigned c = 0; c < channels; ++c) {
                const AudioV3ChannelParams &p = bp.ch[c];
                const int32_t *x = c ? tb.data() : ta.data();
                for (size_t i = 0; i < n; ++i) {
                    if (i < p.order) {
                        const uint32_t raw = (uint32_t)x[i] & (bits == 16 ? 0xffffu : 0xffffffu);
                        if (!bw.write_bits(raw, bits)) return false;
                    } else {
                        const int32_t residual = wav2_wrap_sub(x[i], audio_v3_predict(x, i, p), bits);
                        if (!bw.write_rice(wav_zigzag_encode(residual), p.rice)) return false;
                    }
                }
                if (!bw.align_zero()) return false;
            }
        } else {
            for (unsigned c = 0; c < channels; ++c) {
                const AudioV3ChannelParams &p = bp.ch[c];
                const int32_t *x = c ? tb.data() : ta.data();
                for (size_t i = 0; i < n; ++i) {
                    int32_t residual;
                    if (i < p.order) residual = x[i];
                    else residual = wav2_wrap_sub(x[i], audio_v3_predict(x, i, p), bits);
                    const uint32_t z = wav_zigzag_encode(residual);
                    for (unsigned b = 0; b < bytes; ++b) {
                        region[((size_t)c * bytes + b) * n + i] = (uint8_t)(z >> (8 * b));
                    }
                }
            }
        }
        begin += n;
    }
    if (begin != frames) return false;
    return true;
}

inline bool audio_v3_inverse_core(const uint8_t *src, size_t len, unsigned channels, unsigned bits,
                                  unsigned endian, const std::vector<AudioV3BlockParams> &blocks,
                                  std::vector<uint8_t> &out) {
    if (!src || !audio_v3_shape_valid(channels, bits, endian)) return false;
    const unsigned bytes = bits / 8;
    const size_t frame_bytes = (size_t)channels * bytes;
    if (!frame_bytes || len % frame_bytes != 0) return false;
    const size_t frames = len / frame_bytes;
    if (!frames) return false;
    uint64_t total_frames = 0;
    for (const AudioV3BlockParams &b : blocks) {
        if (!b.frames || b.frames > AUDIO_V3_MAX_BLOCK_FRAMES || b.stereo_mode > 3 ||
            b.coding_mode > 1 || (channels == 1 && b.stereo_mode != 0)) return false;
        total_frames += b.frames;
        if (total_frames > frames) return false;
        for (unsigned c = 0; c < channels; ++c) {
            if (b.ch[c].order > 16 || b.ch[c].shift > 15 || b.ch[c].rice > bits) return false;
        }
    }
    if (total_frames != frames) return false;
    out.assign(len, 0);

    size_t begin = 0;
    for (const AudioV3BlockParams &bp : blocks) {
        const size_t n = bp.frames;
        const uint8_t *region = src + begin * frame_bytes;
        const size_t region_len = n * frame_bytes;
        std::array<int32_t, AUDIO_V3_MAX_BLOCK_FRAMES> ta{};
        std::array<int32_t, AUDIO_V3_MAX_BLOCK_FRAMES> tb{};
        if (bp.coding_mode) {
            AudioV3BitReader br{region, region_len * 8, 0};
            for (unsigned c = 0; c < channels; ++c) {
                const AudioV3ChannelParams &p = bp.ch[c];
                int32_t *x = c ? tb.data() : ta.data();
                const uint32_t mask = bits == 16 ? 0xffffu : 0xffffffu;
                for (size_t i = 0; i < n; ++i) {
                    if (i < p.order) {
                        uint32_t raw = 0;
                        if (!br.read_bits(bits, raw)) return false;
                        x[i] = sign_extend_bits(raw, bits);
                    } else {
                        uint32_t z = 0;
                        if (!br.read_rice(p.rice, mask, z)) return false;
                        const int32_t residual = wav_zigzag_decode(z);
                        x[i] = wav2_wrap_add(residual, audio_v3_predict(x, i, p), bits);
                    }
                }
                if (!br.align_zero()) return false;
            }
            if ((br.bitpos & 7) != 0) return false;
            const size_t used = br.bitpos / 8;
            for (size_t i = used; i < region_len; ++i) {
                if (region[i]) return false;
            }
        } else {
            for (unsigned c = 0; c < channels; ++c) {
                const AudioV3ChannelParams &p = bp.ch[c];
                int32_t *x = c ? tb.data() : ta.data();
                for (size_t i = 0; i < n; ++i) {
                    uint32_t z = 0;
                    for (unsigned b = 0; b < bytes; ++b) {
                        z |= (uint32_t)region[((size_t)c * bytes + b) * n + i] << (8 * b);
                    }
                    const int32_t residual = wav_zigzag_decode(z);
                    if (i < p.order) x[i] = wav2_wrap_u32((uint32_t)residual, bits);
                    else x[i] = wav2_wrap_add(residual, audio_v3_predict(x, i, p), bits);
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            int32_t vals[2] = {ta[i], 0};
            if (channels == 2) {
                int32_t l = 0, r = 0;
                wav2_stereo_inverse_pair(bp.stereo_mode, ta[i], tb[i], bits, l, r);
                vals[0] = l;
                vals[1] = r;
            }
            for (unsigned c = 0; c < channels; ++c) {
                audio_v3_store_sample(out.data() + (begin + i) * frame_bytes + c * bytes, vals[c], bits, endian);
            }
        }
        begin += n;
    }
    return begin == frames;
}

inline bool audio_v3_forward_core_verified(const uint8_t *src, size_t len, unsigned channels,
                                           unsigned bits, unsigned endian,
                                           std::vector<AudioV3BlockParams> &blocks,
                                           std::vector<uint8_t> &out) {
    if (!audio_v3_forward_core(src, len, channels, bits, endian, blocks, out)) return false;
    std::vector<uint8_t> verify;
    if (!audio_v3_inverse_core(out.data(), out.size(), channels, bits, endian, blocks, verify) ||
        verify.size() != len || (len && std::memcmp(verify.data(), src, len) != 0)) return false;
    return true;
}

inline bool parse_audio_v3_wav_at(const uint8_t *d, size_t n, size_t pos, AudioV3Rec &rec) {
    WavRec w;
    if (!parse_wav_at(d, n, pos, w)) return false;
    rec.start = w.start;
    rec.len = w.len;
    rec.channels = w.channels;
    rec.bits = w.bits;
    rec.endian = 0;
    rec.blocks.clear();
    return true;
}

inline bool parse_audio_v3_aiff_at(const uint8_t *d, size_t n, size_t pos, AudioV3Rec &rec) {
    if (pos > n || n - pos < 12 || std::memcmp(d + pos, "FORM", 4) != 0) return false;
    const bool aifc = std::memcmp(d + pos + 8, "AIFC", 4) == 0;
    if (!aifc && std::memcmp(d + pos + 8, "AIFF", 4) != 0) return false;
    const uint32_t form_size = be32(d + pos + 4);
    if (form_size < 4 || !add_leq((uint64_t)pos + 8, form_size, n)) return false;
    const uint64_t end = (uint64_t)pos + 8 + form_size;
    uint64_t cp = (uint64_t)pos + 12;
    bool have_comm = false, have_ssnd = false;
    uint64_t channels = 0, bits = 0, frames = 0;
    uint64_t data_start = 0, data_len = 0;
    while (cp + 8 <= end) {
        const uint32_t csz = be32(d + cp + 4);
        const uint64_t payload = cp + 8;
        if (csz > end - payload) return false;
        if (std::memcmp(d + cp, "COMM", 4) == 0) {
            if (have_comm || csz < 18 || (aifc && csz < 22)) return false;
            channels = rd16(d + payload, false);
            frames = rd32(d + payload + 2, false);
            bits = rd16(d + payload + 6, false);
            bool nonzero_rate = false;
            for (unsigned i = 0; i < 10; ++i) nonzero_rate |= d[payload + 8 + i] != 0;
            if (!nonzero_rate) return false;
            if (aifc && std::memcmp(d + payload + 18, "NONE", 4) != 0 &&
                std::memcmp(d + payload + 18, "twos", 4) != 0) return false;
            have_comm = true;
        } else if (std::memcmp(d + cp, "SSND", 4) == 0) {
            if (have_ssnd || csz < 8) return false;
            const uint32_t offset = be32(d + payload);
            const uint32_t blocksize = be32(d + payload + 4);
            if (blocksize != 0 || offset > csz - 8) return false;
            data_start = payload + 8 + offset;
            data_len = csz - 8 - offset;
            have_ssnd = true;
        }
        cp = payload + csz + (csz & 1u);
    }
    if (cp != end || !have_comm || !have_ssnd || (channels != 1 && channels != 2) ||
        (bits != 16 && bits != 24) || !frames) return false;
    const uint64_t bytes = bits / 8;
    const uint64_t align = channels * bytes;
    if (!align || frames > std::numeric_limits<uint64_t>::max() / align) return false;
    const uint64_t expected = frames * align;
    if (expected < 8 * align || expected != data_len) return false;
    rec.start = data_start;
    rec.len = data_len;
    rec.channels = channels;
    rec.bits = bits;
    rec.endian = 1;
    rec.blocks.clear();
    return true;
}

inline void audio_v3_append_record(std::vector<uint8_t> &payload, const AudioV3Rec &r) {
    put_uvar(payload, r.start);
    put_uvar(payload, r.len);
    put_uvar(payload, r.channels);
    put_uvar(payload, r.bits);
    put_uvar(payload, r.endian);
    put_uvar(payload, r.blocks.size());
    for (const AudioV3BlockParams &b : r.blocks) {
        put_uvar(payload, b.frames);
        put_uvar(payload, b.stereo_mode);
        put_uvar(payload, b.coding_mode);
        for (unsigned c = 0; c < r.channels; ++c) {
            const AudioV3ChannelParams &p = b.ch[c];
            put_uvar(payload, p.order);
            put_uvar(payload, p.shift);
            put_uvar(payload, p.rice);
            for (unsigned j = 0; j < p.order; ++j) {
                put_uvar(payload, wav_zigzag_encode((int32_t)p.coef[j]));
            }
        }
    }
}

inline bool audio_v3_parse_record(const uint8_t *&p, const uint8_t *end, AudioV3Rec &r, uint64_t max_len) {
    uint64_t block_count = 0;
    if (!get_uvar(p, end, r.start) || !get_uvar(p, end, r.len) ||
        !get_uvar(p, end, r.channels) || !get_uvar(p, end, r.bits) ||
        !get_uvar(p, end, r.endian) || !get_uvar(p, end, block_count)) return false;
    if ((r.channels != 1 && r.channels != 2) || (r.bits != 16 && r.bits != 24) || r.endian > 1 ||
        !r.len || r.len > max_len || r.len > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    const uint64_t frame_bytes = r.channels * (r.bits / 8);
    if (!frame_bytes || r.len % frame_bytes != 0) return false;
    const uint64_t frames_total = r.len / frame_bytes;
    if (!frames_total || !block_count || block_count > frames_total ||
        block_count > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    r.blocks.clear();
    r.blocks.resize((size_t)block_count);
    uint64_t total = 0;
    for (AudioV3BlockParams &b : r.blocks) {
        uint64_t frames, stereo, mode;
        if (!get_uvar(p, end, frames) || !get_uvar(p, end, stereo) || !get_uvar(p, end, mode) ||
            !frames || frames > AUDIO_V3_MAX_BLOCK_FRAMES || stereo > 3 || mode > 1 ||
            (r.channels == 1 && stereo != 0) || frames > frames_total - total) return false;
        b.frames = (uint32_t)frames;
        b.stereo_mode = (uint8_t)stereo;
        b.coding_mode = (uint8_t)mode;
        total += frames;
        for (unsigned c = 0; c < r.channels; ++c) {
            uint64_t order, shift, rice;
            if (!get_uvar(p, end, order) || !get_uvar(p, end, shift) || !get_uvar(p, end, rice) ||
                order > 16 || shift > 15 || rice > r.bits) return false;
            b.ch[c].order = (uint8_t)order;
            b.ch[c].shift = (uint8_t)shift;
            b.ch[c].rice = (uint8_t)rice;
            b.ch[c].coef.fill(0);
            for (unsigned j = 0; j < order; ++j) {
                uint64_t z;
                if (!get_uvar(p, end, z) || z > 16382) return false;
                const int32_t coef = wav_zigzag_decode((uint32_t)z);
                if (coef < -8191 || coef > 8191) return false;
                b.ch[c].coef[j] = (int16_t)coef;
            }
        }
    }
    return total == frames_total;
}


// Standalone GIF87a/GIF89a super-filter.  The byte-exact LZW splitter in
// pipr_gif.hpp exposes raster palette indices; this filter then applies a
// deterministic luminance-order palette bijection and a causal 2D residual
// transform.  The output intentionally has a simple whole-file layout:
//   [exact GIF skeleton][transformed pixel planes]
// while the op metadata stores sizes, per-image spatial modes, and a CRC-32 of
// the original GIF.  The skeleton still contains every non-LZW byte and the
// exact greedy-encoder parameters, so pipr_gif::rebuild is a strict inverse.
static constexpr uint64_t GIF_FILTER_MAX_INPUT = 256ull * 1024ull * 1024ull;

inline uint32_t gif_crc32(const uint8_t *d, size_t n) {
    static constexpr std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (unsigned k = 0; k < 8; ++k) c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ d[i]) & 0xffu] ^ (crc >> 8);
    return crc ^ 0xffffffffu;
}

struct GifPaletteOrder {
    std::array<uint8_t, 256> rank{};
    std::array<uint8_t, 256> back{};

    inline void build(const uint8_t *pal, uint32_t pal_n) {
        std::array<std::pair<uint32_t, uint32_t>, 256> key{};
        for (uint32_t i = 0; i < 256; ++i) {
            const uint32_t lum = (pal && i < pal_n)
                ? 77u * pal[3 * i] + 150u * pal[3 * i + 1] + 29u * pal[3 * i + 2]
                : (1u << 20) + i;
            key[i] = {lum, i};
        }
        std::stable_sort(key.begin(), key.end());
        for (uint32_t r = 0; r < 256; ++r) {
            rank[key[r].second] = (uint8_t)r;
            back[r] = (uint8_t)key[r].second;
        }
    }
};

inline bool gif_palette_bounds(const std::vector<uint8_t> &skeleton, const pipr_gif::ImageInfo &im) {
    if (!im.pal_n) return true;
    if (im.pal_off > skeleton.size()) return false;
    const size_t need = (size_t)im.pal_n * 3;
    return need / 3 == im.pal_n && need <= skeleton.size() - im.pal_off;
}

inline uint8_t gif_med8(uint8_t a, uint8_t b, uint8_t c) {
    const uint8_t mn = std::min(a, b);
    const uint8_t mx = std::max(a, b);
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return (uint8_t)((unsigned)a + (unsigned)b - (unsigned)c);
}

inline bool gif_spatial_forward(const uint8_t *plane, uint32_t w, uint32_t h, unsigned mode,
                                std::vector<uint8_t> &out) {
    if (!plane || mode > 3 || !w || !h || (uint64_t)w * h > pipr_gif::MAX_PIXELS_PER_IMAGE) return false;
    const size_t n = (size_t)w * h;
    out.resize(n);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = (size_t)y * w + x;
            uint8_t pred = 0;
            if (mode == 1) {
                pred = x ? plane[i - 1] : 0;
            } else if (mode == 2) {
                pred = y ? plane[i - w] : 0;
            } else if (mode == 3) {
                if (x && y) pred = gif_med8(plane[i - 1], plane[i - w], plane[i - w - 1]);
                else if (x) pred = plane[i - 1];
                else if (y) pred = plane[i - w];
            }
            out[i] = (uint8_t)(plane[i] - pred);
        }
    }
    return true;
}

inline bool gif_spatial_inverse(const uint8_t *residual, uint32_t w, uint32_t h, unsigned mode,
                                std::vector<uint8_t> &out) {
    if (!residual || mode > 3 || !w || !h || (uint64_t)w * h > pipr_gif::MAX_PIXELS_PER_IMAGE) return false;
    const size_t n = (size_t)w * h;
    out.assign(n, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = (size_t)y * w + x;
            uint8_t pred = 0;
            if (mode == 1) {
                pred = x ? out[i - 1] : 0;
            } else if (mode == 2) {
                pred = y ? out[i - w] : 0;
            } else if (mode == 3) {
                if (x && y) pred = gif_med8(out[i - 1], out[i - w], out[i - w - 1]);
                else if (x) pred = out[i - 1];
                else if (y) pred = out[i - w];
            }
            out[i] = (uint8_t)(residual[i] + pred);
        }
    }
    return true;
}

inline double gif_entropy_estimate(const std::vector<uint8_t> &v) {
    if (v.empty()) return 0.0;
    std::array<uint32_t, 256> zero{};
    std::vector<uint32_t> pair(256u * 256u, 0);
    unsigned prev = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        const unsigned b = v[i];
        ++zero[b];
        ++pair[prev * 256u + b];
        prev = b;
    }
    double zero_bits = 0.0;
    const double n = (double)v.size();
    for (uint32_t c : zero) {
        if (c) zero_bits += (double)c * std::log2(n / (double)c);
    }
    double order1_bits = 0.0;
    for (unsigned ctx = 0; ctx < 256; ++ctx) {
        uint32_t total = 0;
        for (unsigned b = 0; b < 256; ++b) total += pair[ctx * 256u + b];
        if (!total) continue;
        for (unsigned b = 0; b < 256; ++b) {
            const uint32_t c = pair[ctx * 256u + b];
            if (c) order1_bits += (double)c * std::log2((double)total / (double)c);
        }
    }
    // A predominantly first-order estimate approximates the LZ/context backends;
    // the zero-order component keeps residual magnitude dispersion honest.
    return order1_bits + 0.20 * zero_bits;
}

inline bool gif_filter_inverse_core(const uint8_t *data, size_t size,
                                    const uint8_t *payload, size_t payload_len,
                                    std::vector<uint8_t> &out) {
    if (!data || !payload) return false;
    const uint8_t *p = payload;
    const uint8_t *end = payload + payload_len;
    uint64_t version = 0, original_size = 0, skeleton_size = 0, pixel_size = 0, image_count = 0, crc = 0;
    if (!get_uvar(p, end, version) || !get_uvar(p, end, original_size) ||
        !get_uvar(p, end, skeleton_size) || !get_uvar(p, end, pixel_size) ||
        !get_uvar(p, end, image_count) || !get_uvar(p, end, crc) ||
        version != 1 || !original_size || original_size > GIF_FILTER_MAX_INPUT ||
        original_size > (uint64_t)std::numeric_limits<size_t>::max() ||
        skeleton_size > size || pixel_size != size - (size_t)skeleton_size ||
        !image_count || image_count > pixel_size || image_count > 4096 ||
        crc > 0xffffffffu) return false;
    std::vector<unsigned> modes((size_t)image_count, 0);
    for (unsigned &mode : modes) {
        uint64_t v = 0;
        if (!get_uvar(p, end, v) || v > 3) return false;
        mode = (unsigned)v;
    }
    if (p != end) return false;

    const uint8_t *skeleton = data;
    const size_t skeleton_len = (size_t)skeleton_size;
    std::vector<pipr_gif::ImageInfo> images;
    if (!pipr_gif::skeleton_images(skeleton, skeleton_len, images) || images.size() != image_count) return false;
    uint64_t total_pixels = 0;
    for (size_t i = 0; i < images.size(); ++i) {
        const uint64_t np = (uint64_t)images[i].w * images[i].h;
        if (!np || images[i].pix_off != total_pixels || np > pipr_gif::MAX_PIXELS_PER_IMAGE ||
            total_pixels > pixel_size || np > pixel_size - total_pixels) return false;
        total_pixels += np;
    }
    if (total_pixels != pixel_size || pixel_size > pipr_gif::MAX_PIXELS_TOTAL) return false;

    // palette bounds need the skeleton as a vector only for the tiny helper above;
    // perform the strict range check directly here without copying the skeleton.
    for (const pipr_gif::ImageInfo &im : images) {
        if (!im.pal_n) continue;
        const uint64_t need = (uint64_t)im.pal_n * 3;
        if (im.pal_off > skeleton_len || need / 3 != im.pal_n || need > skeleton_len - im.pal_off) return false;
    }

    std::vector<uint8_t> pixels((size_t)pixel_size);
    for (size_t ii = 0; ii < images.size(); ++ii) {
        const pipr_gif::ImageInfo &im = images[ii];
        const size_t np = (size_t)im.w * im.h;
        const uint8_t *src = data + skeleton_len + im.pix_off;
        std::vector<uint8_t> ranked;
        if (!gif_spatial_inverse(src, im.w, im.h, modes[ii], ranked) || ranked.size() != np) return false;
        GifPaletteOrder order;
        const uint8_t *pal = im.pal_n ? skeleton + im.pal_off : nullptr;
        order.build(pal, im.pal_n);
        for (size_t i = 0; i < np; ++i) pixels[im.pix_off + i] = order.back[ranked[i]];
    }
    if (!pipr_gif::rebuild(skeleton, skeleton_len, pixels.data(), pixels.size(), out)) return false;
    if (out.size() != original_size || gif_crc32(out.data(), out.size()) != (uint32_t)crc) return false;
    return true;
}

inline bool gif_filter_forward_core(const uint8_t *data, size_t size,
                                    std::vector<uint8_t> &out, std::vector<uint8_t> &payload) {
    out.clear();
    payload.clear();
    if (!data || size < 14 || size > GIF_FILTER_MAX_INPUT) return false;
    pipr_gif::Split split;
    if (!pipr_gif::split(data, size, split) || split.images.empty() ||
        split.skeleton.size() > size || split.pixels.size() > pipr_gif::MAX_PIXELS_TOTAL) return false;
    uint64_t expect_off = 0;
    for (const pipr_gif::ImageInfo &im : split.images) {
        const uint64_t np = (uint64_t)im.w * im.h;
        if (!np || im.pix_off != expect_off || np > pipr_gif::MAX_PIXELS_PER_IMAGE ||
            expect_off > split.pixels.size() || np > split.pixels.size() - expect_off) return false;
        if (im.pal_n) {
            const uint64_t need = (uint64_t)im.pal_n * 3;
            if (im.pal_off > split.skeleton.size() || need / 3 != im.pal_n ||
                need > split.skeleton.size() - im.pal_off) return false;
        }
        expect_off += np;
    }
    if (expect_off != split.pixels.size()) return false;

    std::vector<unsigned> modes;
    std::vector<std::vector<uint8_t>> planes;
    modes.reserve(split.images.size());
    planes.reserve(split.images.size());
    for (const pipr_gif::ImageInfo &im : split.images) {
        const size_t np = (size_t)im.w * im.h;
        GifPaletteOrder order;
        const uint8_t *pal = im.pal_n ? split.skeleton.data() + im.pal_off : nullptr;
        order.build(pal, im.pal_n);
        std::vector<uint8_t> ranked(np);
        for (size_t i = 0; i < np; ++i) ranked[i] = order.rank[split.pixels[im.pix_off + i]];
        unsigned best_mode = 0;
        double best_cost = std::numeric_limits<double>::max();
        std::vector<uint8_t> best_plane;
        for (unsigned mode = 0; mode < 4; ++mode) {
            std::vector<uint8_t> residual;
            if (!gif_spatial_forward(ranked.data(), im.w, im.h, mode, residual) || residual.size() != np) return false;
            const double cost = gif_entropy_estimate(residual);
            if (cost + 0.5 < best_cost) {
                best_cost = cost;
                best_mode = mode;
                best_plane = std::move(residual);
            }
        }
        modes.push_back(best_mode);
        planes.push_back(std::move(best_plane));
    }

    out = split.skeleton;
    out.reserve(split.skeleton.size() + split.pixels.size());
    for (const std::vector<uint8_t> &plane : planes) out.insert(out.end(), plane.begin(), plane.end());
    if (out.size() != split.skeleton.size() + split.pixels.size()) return false;

    put_uvar(payload, 1);
    put_uvar(payload, size);
    put_uvar(payload, split.skeleton.size());
    put_uvar(payload, split.pixels.size());
    put_uvar(payload, split.images.size());
    put_uvar(payload, gif_crc32(data, size));
    for (unsigned mode : modes) put_uvar(payload, mode);
    return true;
}

inline bool gif_filter_forward_verified(const uint8_t *data, size_t size,
                                        std::vector<uint8_t> &out, std::vector<uint8_t> &payload) {
    if (!gif_filter_forward_core(data, size, out, payload)) return false;
    std::vector<uint8_t> verify;
    if (!gif_filter_inverse_core(out.data(), out.size(), payload.data(), payload.size(), verify) ||
        verify.size() != size || (size && std::memcmp(verify.data(), data, size) != 0)) return false;
    return true;
}

struct RgbRec {
    uint64_t start = 0;
    uint64_t len = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    uint64_t stride = 0;
    uint64_t mode = 0;
};

inline uint8_t paeth8(uint8_t a, uint8_t b, uint8_t c) {
    const int p = (int)a + (int)b - (int)c;
    const int pa = std::abs(p - (int)a);
    const int pb = std::abs(p - (int)b);
    const int pc = std::abs(p - (int)c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

inline bool rgb_forward_core(const uint8_t *src, size_t len, size_t width, size_t height,
                             size_t stride, unsigned mode, std::vector<uint8_t> &out) {
    if (!width || !height || width > std::numeric_limits<size_t>::max() / 3) return false;
    const size_t row_bytes = width * 3;
    if (stride < row_bytes || height > std::numeric_limits<size_t>::max() / stride ||
        width > std::numeric_limits<size_t>::max() / height) return false;
    if (len != stride * height) return false;
    const size_t pixels = width * height;
    const size_t plane_len = pixels * 3;
    std::array<std::vector<uint8_t>, 3> planes;
    for (auto &p : planes) p.resize(pixels);
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            const uint8_t *px = src + y * stride + x * 3;
            const uint8_t r = px[0], g = px[1], b = px[2];
            const uint8_t co8 = (uint8_t)(r - b);
            const int sco = co8 < 128 ? (int)co8 : (int)co8 - 256;
            const uint8_t t = (uint8_t)(b + (sco >> 1));
            const uint8_t cg8 = (uint8_t)(g - t);
            const int scg = cg8 < 128 ? (int)cg8 : (int)cg8 - 256;
            const uint8_t yy = (uint8_t)(t + (scg >> 1));
            const size_t idx = y * width + x;
            planes[0][idx] = yy;
            planes[1][idx] = co8;
            planes[2][idx] = cg8;
        }
    }
    out.assign(len, 0);
    const unsigned predmode = mode & 15;
    for (unsigned c = 0; c < 3; ++c) {
        uint8_t *dst = out.data() + c * pixels;
        const std::vector<uint8_t> &p = planes[c];
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                const size_t idx = y * width + x;
                uint8_t pred = 0;
                if (predmode == 1) {
                    pred = x ? p[idx - 1] : 0;
                } else if (predmode == 2) {
                    const uint8_t a = x ? p[idx - 1] : 0;
                    const uint8_t b = y ? p[idx - width] : 0;
                    const uint8_t cc = (x && y) ? p[idx - width - 1] : 0;
                    pred = paeth8(a, b, cc);
                }
                dst[idx] = (uint8_t)(p[idx] - pred);
            }
        }
    }
    size_t padout = plane_len;
    for (size_t y = 0; y < height; ++y) {
        const size_t pad = stride - width * 3;
        if (pad) {
            std::memcpy(out.data() + padout, src + y * stride + width * 3, pad);
            padout += pad;
        }
    }
    return padout == len;
}

inline bool rgb_inverse_core(const uint8_t *src, size_t len, size_t width, size_t height,
                             size_t stride, unsigned mode, std::vector<uint8_t> &out) {
    if (!width || !height || width > std::numeric_limits<size_t>::max() / 3) return false;
    const size_t row_bytes = width * 3;
    if (stride < row_bytes || height > std::numeric_limits<size_t>::max() / stride ||
        width > std::numeric_limits<size_t>::max() / height) return false;
    if (len != stride * height) return false;
    const size_t pixels = width * height;
    const size_t plane_len = pixels * 3;
    std::array<std::vector<uint8_t>, 3> planes;
    for (auto &p : planes) p.resize(pixels);
    const unsigned predmode = mode & 15;
    for (unsigned c = 0; c < 3; ++c) {
        const uint8_t *res = src + c * pixels;
        std::vector<uint8_t> &p = planes[c];
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                const size_t idx = y * width + x;
                uint8_t pred = 0;
                if (predmode == 1) {
                    pred = x ? p[idx - 1] : 0;
                } else if (predmode == 2) {
                    const uint8_t a = x ? p[idx - 1] : 0;
                    const uint8_t b = y ? p[idx - width] : 0;
                    const uint8_t cc = (x && y) ? p[idx - width - 1] : 0;
                    pred = paeth8(a, b, cc);
                }
                p[idx] = (uint8_t)(res[idx] + pred);
            }
        }
    }
    out.assign(len, 0);
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            const size_t idx = y * width + x;
            const uint8_t yy = planes[0][idx];
            const uint8_t co8 = planes[1][idx];
            const uint8_t cg8 = planes[2][idx];
            const int sco = co8 < 128 ? (int)co8 : (int)co8 - 256;
            const int scg = cg8 < 128 ? (int)cg8 : (int)cg8 - 256;
            const uint8_t t = (uint8_t)(yy - (scg >> 1));
            const uint8_t g = (uint8_t)(cg8 + t);
            const uint8_t b = (uint8_t)(t - (sco >> 1));
            const uint8_t r = (uint8_t)(co8 + b);
            uint8_t *px = out.data() + y * stride + x * 3;
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
    }
    size_t padin = plane_len;
    for (size_t y = 0; y < height; ++y) {
        const size_t pad = stride - width * 3;
        if (pad) {
            if (padin + pad > len) return false;
            std::memcpy(out.data() + y * stride + width * 3, src + padin, pad);
            padin += pad;
        }
    }
    return padin == len;
}

inline bool parse_bmp_at(const uint8_t *d, size_t n, size_t pos, RgbRec &rec) {
    if (pos + 54 > n || d[pos] != 'B' || d[pos + 1] != 'M') return false;
    const uint32_t filesize = le32(d + pos + 2);
    const uint32_t pixoff = le32(d + pos + 10);
    const uint32_t dibsize = le32(d + pos + 14);
    if (filesize < 54 || !add_leq(pos, filesize, n) || dibsize < 40 || pixoff < 14 + dibsize || pixoff > filesize) return false;
    const int32_t swidth = (int32_t)le32(d + pos + 18);
    const int32_t sheight = (int32_t)le32(d + pos + 22);
    const uint16_t planes = le16(d + pos + 26);
    const uint16_t bpp = le16(d + pos + 28);
    const uint32_t compression = le32(d + pos + 30);
    if (swidth <= 0 || sheight == 0 || planes != 1 || bpp != 24 || compression != 0) return false;
    const uint64_t width = (uint32_t)swidth;
    const uint64_t height = sheight < 0 ? (uint64_t)(-(int64_t)sheight) : (uint32_t)sheight;
    if (width > 100000 || height > 100000 || width * height > (256ull << 20)) return false;
    const uint64_t stride = ((width * 3 + 3) / 4) * 4;
    const uint64_t len = stride * height;
    if (!add_leq(pos + pixoff, len, pos + filesize)) return false;
    const uint32_t imagesize = le32(d + pos + 34);
    if (imagesize && imagesize < len) return false;
    rec.start = pos + pixoff;
    rec.len = len;
    rec.width = width;
    rec.height = height;
    rec.stride = stride;
    rec.mode = 2;
    return true;
}

inline bool parse_ppm_at(const uint8_t *d, size_t n, size_t pos, RgbRec &rec) {
    if (pos + 3 > n || d[pos] != 'P' || d[pos + 1] != '6') return false;
    size_t p = pos + 2;
    auto token = [&](uint64_t &v) {
        for (;;) {
            while (p < n && (d[p] == ' ' || d[p] == '\t' || d[p] == '\r' || d[p] == '\n')) ++p;
            if (p < n && d[p] == '#') {
                while (p < n && d[p] != '\n') ++p;
                continue;
            }
            break;
        }
        if (p >= n || d[p] < '0' || d[p] > '9') return false;
        v = 0;
        while (p < n && d[p] >= '0' && d[p] <= '9') {
            v = v * 10 + (d[p] - '0');
            if (v > 1000000) return false;
            ++p;
        }
        return true;
    };
    uint64_t width, height, maxval;
    if (!token(width) || !token(height) || !token(maxval)) return false;
    if (!width || !height || width > 100000 || height > 100000 || width * height > (256ull << 20) || maxval != 255) return false;
    if (p >= n || !(d[p] == ' ' || d[p] == '\t' || d[p] == '\r' || d[p] == '\n')) return false;
    ++p;
    const uint64_t len = width * height * 3;
    if (!add_leq(p, len, n)) return false;
    rec.start = p;
    rec.len = len;
    rec.width = width;
    rec.height = height;
    rec.stride = width * 3;
    rec.mode = 2;
    return true;
}

inline bool parse_tga_at(const uint8_t *d, size_t n, size_t pos, RgbRec &rec) {
    if (pos + 18 > n) return false;
    const uint8_t *h = d + pos;
    const uint8_t idlen = h[0];
    const uint8_t cmaptype = h[1];
    const uint8_t type = h[2];
    const uint16_t width = le16(h + 12);
    const uint16_t height = le16(h + 14);
    const uint8_t bpp = h[16];
    if (cmaptype != 0 || type != 2 || !width || !height || bpp != 24) return false;
    const uint64_t start = pos + 18 + idlen;
    const uint64_t len = (uint64_t)width * height * 3;
    if (start < pos || !add_leq(start, len, n)) return false;
    const uint64_t total_end = start + len;
    if (total_end != n) return false;
    rec.start = start;
    rec.len = len;
    rec.width = width;
    rec.height = height;
    rec.stride = (uint64_t)width * 3;
    rec.mode = 2;
    return true;
}


struct RawImageRec {
    uint64_t start = 0;
    uint64_t len = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    uint64_t channels = 0;
    uint64_t bits = 0;
    uint64_t format = 0;
    uint64_t mode = 0;
};

static constexpr uint64_t RAW_FORMAT_PPM = 1;
static constexpr uint64_t RAW_FORMAT_PGM = 2;
static constexpr uint64_t RAW_FORMAT_TGA = 3;
static constexpr uint64_t RAW_FORMAT_BMP = 10;
static constexpr uint64_t RAW_FORMAT_TIFF = 11;
static constexpr uint64_t RAW_PRED_MED = 4;
static constexpr uint64_t RAW_COLOR_SUBGREEN = 0;
static constexpr uint64_t RAW_COLOR_RGB = 1;
static constexpr uint64_t RAW_COLOR_YCOCG_R = 2;

inline bool raw_mode_valid(uint64_t mode) {
    return (mode & 15u) == RAW_PRED_MED && (mode >> 4) <= 2 && (mode >> 6) == 0;
}

inline uint64_t raw_color_from_mode(uint64_t mode) {
    return mode >> 4;
}

inline uint64_t raw_make_mode(uint64_t color) {
    return RAW_PRED_MED | (color << 4);
}

inline bool raw_ascii_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

inline bool raw_dimensions_valid(uint64_t width, uint64_t height, uint64_t channels, uint64_t bits) {
    if (!width || !height || width > 32768 || height > 32768) return false;
    if (width > 16777216ull / height) return false;
    if ((bits != 8 && bits != 16) || !channels || channels > 4) return false;
    return true;
}

inline bool raw_image_len_exact(uint64_t width, uint64_t height, uint64_t channels, uint64_t bits, uint64_t len) {
    if (!raw_dimensions_valid(width, height, channels, bits)) return false;
    const uint64_t pixels = width * height;
    const uint64_t bytes_per_sample = bits / 8;
    if (pixels > std::numeric_limits<uint64_t>::max() / channels / bytes_per_sample) return false;
    return len == pixels * channels * bytes_per_sample;
}

inline bool parse_netpbm_raw_at(const uint8_t *d, size_t n, size_t pos, RawImageRec &rec) {
    if (pos + 3 > n || d[pos] != 'P' || (d[pos + 1] != '5' && d[pos + 1] != '6')) return false;
    const uint64_t format = d[pos + 1] == '6' ? RAW_FORMAT_PPM : RAW_FORMAT_PGM;
    size_t p = pos + 2;
    auto skip_separators = [&]() {
        for (;;) {
            while (p < n && raw_ascii_ws(d[p])) ++p;
            if (p < n && d[p] == '#') {
                while (p < n && d[p] != '\n') ++p;
                continue;
            }
            return;
        }
    };
    auto token = [&](uint64_t &v) {
        skip_separators();
        if (p >= n || d[p] < '0' || d[p] > '9') return false;
        v = 0;
        while (p < n && d[p] >= '0' && d[p] <= '9') {
            const unsigned digit = (unsigned)(d[p] - '0');
            if (v > 100000 || (v == 100000 && digit)) return false;
            v = v * 10 + digit;
            ++p;
        }
        return true;
    };
    uint64_t width = 0, height = 0, maxval = 0;
    if (!token(width) || !token(height) || !token(maxval)) return false;
    if (!maxval || maxval > 65535) return false;
    const uint64_t bits = maxval < 256 ? 8 : 16;
    const uint64_t channels = format == RAW_FORMAT_PPM ? 3 : 1;
    if (format == RAW_FORMAT_PPM && bits != 8) return false;
    if (!raw_dimensions_valid(width, height, channels, bits)) return false;
    if (p >= n || !raw_ascii_ws(d[p])) return false;
    ++p;
    const uint64_t pixels = width * height;
    const uint64_t len = pixels * channels * (bits / 8);
    if (len != n - p) return false;
    rec.start = p;
    rec.len = len;
    rec.width = width;
    rec.height = height;
    rec.channels = channels;
    rec.bits = bits;
    rec.format = format;
    rec.mode = RAW_PRED_MED;
    return true;
}

inline bool parse_tga_raw_at(const uint8_t *d, size_t n, size_t pos, RawImageRec &rec) {
    if (pos + 18 > n) return false;
    const uint8_t *h = d + pos;
    const uint8_t idlen = h[0];
    const uint8_t cmaptype = h[1];
    const uint8_t type = h[2];
    const uint16_t width = le16(h + 12);
    const uint16_t height = le16(h + 14);
    const uint8_t bpp = h[16];
    const uint8_t desc = h[17];
    if (cmaptype > 1 || (type != 2 && type != 3) || (desc & 0xc0) != 0) return false;
    uint64_t colormap_bytes = 0;
    if (!cmaptype) {
        if (h[3] || h[4] || h[5] || h[6] || h[7]) return false;
    } else {
        const uint16_t cmap_len = le16(h + 5);
        const uint8_t entry_bits = h[7];
        if (!cmap_len || (entry_bits != 15 && entry_bits != 16 && entry_bits != 24 && entry_bits != 32)) return false;
        const uint64_t entry_bytes = ((uint64_t)entry_bits + 7) / 8;
        colormap_bytes = (uint64_t)cmap_len * entry_bytes;
    }
    uint64_t channels = 0;
    if (type == 2) {
        if (bpp == 24) channels = 3;
        else if (bpp == 32) channels = 4;
        else return false;
    } else {
        if (bpp != 8) return false;
        channels = 1;
    }
    if (!raw_dimensions_valid(width, height, channels, 8)) return false;
    const uint64_t start = (uint64_t)pos + 18 + idlen + colormap_bytes;
    if (start > n) return false;
    const uint64_t len = (uint64_t)width * height * channels;
    if (len > n - (size_t)start) return false;
    const size_t trailing = n - (size_t)start - (size_t)len;
    if (trailing) {
        static constexpr char footer_sig[] = "TRUEVISION-XFILE.";
        if (trailing < 26 || n < 18) return false;
        const uint8_t *sig = d + n - 18;
        if (std::memcmp(sig, footer_sig, 17) != 0 || sig[17] != 0) return false;
    }
    rec.start = start;
    rec.len = len;
    rec.width = width;
    rec.height = height;
    rec.channels = channels;
    rec.bits = 8;
    rec.format = RAW_FORMAT_TGA;
    rec.mode = RAW_PRED_MED;
    return true;
}

inline bool detect_raw_image(const uint8_t *d, size_t n, RawImageRec &rec) {
    if (!d || n < 4) return false;
    return parse_netpbm_raw_at(d, n, 0, rec) || parse_tga_raw_at(d, n, 0, rec);
}

inline uint8_t med8(uint8_t a, uint8_t b, uint8_t c) {
    const uint8_t mn = std::min(a, b);
    const uint8_t mx = std::max(a, b);
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return (uint8_t)((unsigned)a + (unsigned)b - (unsigned)c);
}

inline uint16_t med16(uint16_t a, uint16_t b, uint16_t c) {
    const uint16_t mn = std::min(a, b);
    const uint16_t mx = std::max(a, b);
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return (uint16_t)((uint32_t)a + (uint32_t)b - (uint32_t)c);
}


inline int32_t raw_signed_center8(uint8_t x) {
    return x < 128 ? (int32_t)x : (int32_t)x - 256;
}

inline void raw_color_forward_px(uint8_t r, uint8_t g, uint8_t b, uint64_t color,
                                 uint8_t &c0, uint8_t &c1, uint8_t &c2) {
    if (color == RAW_COLOR_RGB) {
        c0 = r;
        c1 = g;
        c2 = b;
    } else if (color == RAW_COLOR_YCOCG_R) {
        const uint8_t co = (uint8_t)(r - b);
        const int32_t sco = raw_signed_center8(co);
        const uint8_t t = (uint8_t)(b + wav2_floor_div2(sco));
        const uint8_t cg = (uint8_t)(g - t);
        const int32_t scg = raw_signed_center8(cg);
        const uint8_t y = (uint8_t)(t + wav2_floor_div2(scg));
        c0 = y;
        c1 = co;
        c2 = cg;
    } else {
        c0 = g;
        c1 = (uint8_t)(r - g);
        c2 = (uint8_t)(b - g);
    }
}

inline void raw_color_inverse_px(uint8_t c0, uint8_t c1, uint8_t c2, uint64_t color,
                                 uint8_t &r, uint8_t &g, uint8_t &b) {
    if (color == RAW_COLOR_RGB) {
        r = c0;
        g = c1;
        b = c2;
    } else if (color == RAW_COLOR_YCOCG_R) {
        const uint8_t y = c0, co = c1, cg = c2;
        const int32_t sco = raw_signed_center8(co);
        const int32_t scg = raw_signed_center8(cg);
        const uint8_t t = (uint8_t)(y - wav2_floor_div2(scg));
        g = (uint8_t)(cg + t);
        b = (uint8_t)(t - wav2_floor_div2(sco));
        r = (uint8_t)(co + b);
    } else {
        g = c0;
        r = (uint8_t)(c1 + g);
        b = (uint8_t)(c2 + g);
    }
}

inline void raw_decode_rgb_px(const uint8_t *px, uint64_t format, uint8_t &r, uint8_t &g, uint8_t &b) {
    if (format == RAW_FORMAT_PPM || format == RAW_FORMAT_TIFF) {
        r = px[0];
        g = px[1];
        b = px[2];
    } else {
        b = px[0];
        g = px[1];
        r = px[2];
    }
}

inline uint64_t raw_color_spatial_cost(const uint8_t *src, size_t len, size_t width, size_t height,
                                       size_t channels, uint64_t format, size_t stride, uint64_t color) {
    const size_t rowbytes = width * channels;
    if (!src || channels < 3 || !width || !height || stride < rowbytes ||
        height > len / stride) return std::numeric_limits<uint64_t>::max();
    std::vector<std::array<uint8_t, 3>> prev(width), cur(width);
    uint64_t cost = 0;
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            const uint8_t *px = src + y * stride + x * channels;
            uint8_t r = 0, g = 0, b = 0;
            raw_decode_rgb_px(px, format, r, g, b);
            uint8_t c0 = 0, c1 = 0, c2 = 0;
            raw_color_forward_px(r, g, b, color, c0, c1, c2);
            cur[x] = {c0, c1, c2};
            for (unsigned c = 0; c < 3; ++c) {
                uint8_t pred = 0;
                if (x && y) pred = med8(cur[x - 1][c], prev[x][c], prev[x - 1][c]);
                else if (x) pred = cur[x - 1][c];
                else if (y) pred = prev[x][c];
                const uint8_t res = (uint8_t)(cur[x][c] - pred);
                cost += wav2_zigzag_bits(raw_signed_center8(res));
            }
        }
        prev.swap(cur);
    }
    return cost;
}

inline uint64_t raw_choose_color_mode(const uint8_t *src, size_t len, size_t width, size_t height,
                                      size_t channels, uint64_t format, size_t stride) {
    if (channels < 3) return raw_make_mode(RAW_COLOR_SUBGREEN);
    static constexpr uint64_t colors[3] = {RAW_COLOR_SUBGREEN, RAW_COLOR_YCOCG_R, RAW_COLOR_RGB};
    uint64_t best_color = colors[0];
    uint64_t best_cost = std::numeric_limits<uint64_t>::max();
    for (uint64_t color : colors) {
        const uint64_t cost = raw_color_spatial_cost(src, len, width, height, channels, format, stride, color);
        if (cost < best_cost) {
            best_cost = cost;
            best_color = color;
        }
    }
    return raw_make_mode(best_color);
}

inline bool raw_image_geometry_valid_ex(uint64_t width, uint64_t height, uint64_t channels,
                                        uint64_t bits, uint64_t format, uint64_t len, bool allow_v2) {
    if (!raw_image_len_exact(width, height, channels, bits, len)) return false;
    if (format == RAW_FORMAT_PPM) return channels == 3 && bits == 8;
    if (format == RAW_FORMAT_PGM) return channels == 1 && (bits == 8 || bits == 16);
    if (format == RAW_FORMAT_TGA) return bits == 8 && (channels == 1 || channels == 3 || channels == 4);
    if (allow_v2 && (format == RAW_FORMAT_BMP || format == RAW_FORMAT_TIFF)) {
        return bits == 8 && (channels == 1 || channels == 3 || channels == 4);
    }
    return false;
}

inline bool raw_image_geometry_valid(uint64_t width, uint64_t height, uint64_t channels,
                                     uint64_t bits, uint64_t format, uint64_t len) {
    return raw_image_geometry_valid_ex(width, height, channels, bits, format, len, false);
}

inline bool raw_image_forward_core_ex(const uint8_t *src, size_t len, size_t width, size_t height,
                                      size_t channels, unsigned bits, uint64_t format, uint64_t mode,
                                      std::vector<uint8_t> &out, bool allow_v2) {
    if (!src || !raw_mode_valid(mode) || !raw_image_geometry_valid_ex(width, height, channels, bits, format, len, allow_v2)) return false;
    const size_t pixels = width * height;
    out.assign(len, 0);
    if (bits == 16) {
        if (channels != 1 || format != RAW_FORMAT_PGM || len != pixels * 2) return false;
        std::vector<uint16_t> plane(pixels);
        for (size_t i = 0; i < pixels; ++i) plane[i] = (uint16_t)(((uint16_t)src[i * 2] << 8) | src[i * 2 + 1]);
        uint8_t *hi = out.data();
        uint8_t *lo = out.data() + pixels;
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                const size_t idx = y * width + x;
                uint16_t pred = 0;
                if (x && y) pred = med16(plane[idx - 1], plane[idx - width], plane[idx - width - 1]);
                else if (x) pred = plane[idx - 1];
                else if (y) pred = plane[idx - width];
                const uint16_t residual = (uint16_t)(plane[idx] - pred);
                hi[idx] = (uint8_t)(residual >> 8);
                lo[idx] = (uint8_t)residual;
            }
        }
        return true;
    }
    if (bits != 8 || len != pixels * channels) return false;
    std::vector<uint8_t> planes(pixels * channels);
    if (channels >= 3) {
        for (size_t i = 0; i < pixels; ++i) {
            const uint8_t *px = src + i * channels;
            uint8_t r = 0, g = 0, b = 0, a = 0;
            if (format == RAW_FORMAT_PPM || format == RAW_FORMAT_TIFF) {
                r = px[0];
                g = px[1];
                b = px[2];
            } else {
                b = px[0];
                g = px[1];
                r = px[2];
            }
            if (channels == 4) a = px[3];
            uint8_t c0 = 0, c1 = 0, c2 = 0;
            raw_color_forward_px(r, g, b, raw_color_from_mode(mode), c0, c1, c2);
            planes[i] = c0;
            planes[pixels + i] = c1;
            planes[pixels * 2 + i] = c2;
            if (channels == 4) planes[pixels * 3 + i] = a;
        }
    } else {
        std::memcpy(planes.data(), src, pixels);
    }
    for (size_t c = 0; c < channels; ++c) {
        const uint8_t *plane = planes.data() + c * pixels;
        uint8_t *dst = out.data() + c * pixels;
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                const size_t idx = y * width + x;
                uint8_t pred = 0;
                if (x && y) pred = med8(plane[idx - 1], plane[idx - width], plane[idx - width - 1]);
                else if (x) pred = plane[idx - 1];
                else if (y) pred = plane[idx - width];
                dst[idx] = (uint8_t)(plane[idx] - pred);
            }
        }
    }
    return true;
}

inline bool raw_image_forward_core(const uint8_t *src, size_t len, size_t width, size_t height,
                                   size_t channels, unsigned bits, uint64_t format, uint64_t mode,
                                   std::vector<uint8_t> &out) {
    return raw_image_forward_core_ex(src, len, width, height, channels, bits, format, mode, out, false);
}

inline bool raw_image_inverse_core_ex(const uint8_t *src, size_t len, size_t width, size_t height,
                                      size_t channels, unsigned bits, uint64_t format, uint64_t mode,
                                      std::vector<uint8_t> &out, bool allow_v2) {
    if (!src || !raw_mode_valid(mode) || !raw_image_geometry_valid_ex(width, height, channels, bits, format, len, allow_v2)) return false;
    const size_t pixels = width * height;
    out.assign(len, 0);
    if (bits == 16) {
        if (channels != 1 || format != RAW_FORMAT_PGM || len != pixels * 2) return false;
        std::vector<uint16_t> plane(pixels);
        const uint8_t *hi = src;
        const uint8_t *lo = src + pixels;
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                const size_t idx = y * width + x;
                uint16_t pred = 0;
                if (x && y) pred = med16(plane[idx - 1], plane[idx - width], plane[idx - width - 1]);
                else if (x) pred = plane[idx - 1];
                else if (y) pred = plane[idx - width];
                const uint16_t residual = (uint16_t)(((uint16_t)hi[idx] << 8) | lo[idx]);
                plane[idx] = (uint16_t)(residual + pred);
            }
        }
        for (size_t i = 0; i < pixels; ++i) {
            out[i * 2] = (uint8_t)(plane[i] >> 8);
            out[i * 2 + 1] = (uint8_t)plane[i];
        }
        return true;
    }
    if (bits != 8 || len != pixels * channels) return false;
    std::vector<uint8_t> planes(pixels * channels);
    for (size_t c = 0; c < channels; ++c) {
        const uint8_t *residual = src + c * pixels;
        uint8_t *plane = planes.data() + c * pixels;
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                const size_t idx = y * width + x;
                uint8_t pred = 0;
                if (x && y) pred = med8(plane[idx - 1], plane[idx - width], plane[idx - width - 1]);
                else if (x) pred = plane[idx - 1];
                else if (y) pred = plane[idx - width];
                plane[idx] = (uint8_t)(residual[idx] + pred);
            }
        }
    }
    if (channels >= 3) {
        for (size_t i = 0; i < pixels; ++i) {
            uint8_t r = 0, g = 0, b = 0;
            raw_color_inverse_px(planes[i], planes[pixels + i], planes[pixels * 2 + i],
                                 raw_color_from_mode(mode), r, g, b);
            uint8_t *px = out.data() + i * channels;
            if (format == RAW_FORMAT_PPM || format == RAW_FORMAT_TIFF) {
                px[0] = r;
                px[1] = g;
                px[2] = b;
            } else {
                px[0] = b;
                px[1] = g;
                px[2] = r;
            }
            if (channels == 4) px[3] = planes[pixels * 3 + i];
        }
    } else {
        std::memcpy(out.data(), planes.data(), pixels);
    }
    return true;
}

inline bool raw_image_inverse_core(const uint8_t *src, size_t len, size_t width, size_t height,
                                   size_t channels, unsigned bits, uint64_t format, uint64_t mode,
                                   std::vector<uint8_t> &out) {
    return raw_image_inverse_core_ex(src, len, width, height, channels, bits, format, mode, out, false);
}

inline bool raw_image_forward_file(std::vector<uint8_t> &data, RawImageRec &rec) {
    if (!detect_raw_image(data.data(), data.size(), rec)) return false;
    if (!add_leq(rec.start, rec.len, data.size()) || rec.len > std::numeric_limits<size_t>::max()) return false;
    rec.mode = raw_choose_color_mode(data.data() + rec.start, (size_t)rec.len, (size_t)rec.width,
                                     (size_t)rec.height, (size_t)rec.channels, rec.format,
                                     (size_t)rec.width * (size_t)rec.channels);
    std::vector<uint8_t> transformed;
    if (!raw_image_forward_core(data.data() + rec.start, (size_t)rec.len, (size_t)rec.width,
                                (size_t)rec.height, (size_t)rec.channels, (unsigned)rec.bits,
                                rec.format, rec.mode, transformed) || transformed.size() != rec.len) return false;
    std::vector<uint8_t> verify;
    if (!raw_image_inverse_core(transformed.data(), transformed.size(), (size_t)rec.width,
                                (size_t)rec.height, (size_t)rec.channels, (unsigned)rec.bits,
                                rec.format, rec.mode, verify) || verify.size() != rec.len ||
        std::memcmp(verify.data(), data.data() + rec.start, (size_t)rec.len) != 0) return false;
    std::memcpy(data.data() + rec.start, transformed.data(), transformed.size());
    return true;
}


struct RawImage2Rec {
    uint64_t start = 0;
    uint64_t len = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    uint64_t channels = 0;
    uint64_t bits = 0;
    uint64_t format = 0;
    uint64_t mode = 0;
    uint64_t stride = 0;
    uint64_t flags = 0;
};

inline bool raw_image2_layout_valid(uint64_t width, uint64_t height, uint64_t channels,
                                    uint64_t bits, uint64_t format, uint64_t mode,
                                    uint64_t stride, uint64_t len) {
    if (!raw_mode_valid(mode) || bits != 8 ||
        (format != RAW_FORMAT_BMP && format != RAW_FORMAT_TIFF) ||
        (channels != 1 && channels != 3 && channels != 4) ||
        !raw_dimensions_valid(width, height, channels, bits)) return false;
    const uint64_t rowbytes = width * channels;
    if (!rowbytes || stride < rowbytes) return false;
    const uint64_t padding = stride - rowbytes;
    if (format == RAW_FORMAT_BMP) {
        if (padding > 3) return false;
    } else if (padding != 0) {
        return false;
    }
    if (height != 0 && stride > std::numeric_limits<uint64_t>::max() / height) return false;
    if (len != stride * height) return false;
    const uint64_t canonical = rowbytes * height;
    return canonical <= len && raw_image_len_exact(width, height, channels, bits, canonical);
}

inline bool raw_image2_forward_core(const uint8_t *src, size_t len, const RawImage2Rec &r,
                                    std::vector<uint8_t> &out) {
    if (!src || !raw_image2_layout_valid(r.width, r.height, r.channels, r.bits, r.format,
                                         r.mode, r.stride, len) || r.len != len) return false;
    const size_t width = (size_t)r.width;
    const size_t height = (size_t)r.height;
    const size_t channels = (size_t)r.channels;
    const size_t stride = (size_t)r.stride;
    const size_t rowbytes = width * channels;
    const size_t pxlen = rowbytes * height;
    std::vector<uint8_t> canonical(pxlen);
    for (size_t y = 0; y < height; ++y) {
        std::memcpy(canonical.data() + y * rowbytes, src + y * stride, rowbytes);
    }
    std::vector<uint8_t> transformed;
    if (!raw_image_forward_core_ex(canonical.data(), canonical.size(), width, height, channels,
                                   (unsigned)r.bits, r.format, r.mode, transformed, true) ||
        transformed.size() != pxlen) return false;
    out.assign(len, 0);
    std::memcpy(out.data(), transformed.data(), pxlen);
    size_t padout = pxlen;
    for (size_t y = 0; y < height; ++y) {
        const size_t pad = stride - rowbytes;
        if (pad) {
            std::memcpy(out.data() + padout, src + y * stride + rowbytes, pad);
            padout += pad;
        }
    }
    return padout == len;
}

inline bool raw_image2_inverse_core(const uint8_t *src, size_t len, const RawImage2Rec &r,
                                    std::vector<uint8_t> &out) {
    if (!src || !raw_image2_layout_valid(r.width, r.height, r.channels, r.bits, r.format,
                                         r.mode, r.stride, len) || r.len != len) return false;
    const size_t width = (size_t)r.width;
    const size_t height = (size_t)r.height;
    const size_t channels = (size_t)r.channels;
    const size_t stride = (size_t)r.stride;
    const size_t rowbytes = width * channels;
    const size_t pxlen = rowbytes * height;
    std::vector<uint8_t> canonical;
    if (!raw_image_inverse_core_ex(src, pxlen, width, height, channels, (unsigned)r.bits,
                                   r.format, r.mode, canonical, true) || canonical.size() != pxlen) return false;
    out.assign(len, 0);
    for (size_t y = 0; y < height; ++y) {
        std::memcpy(out.data() + y * stride, canonical.data() + y * rowbytes, rowbytes);
    }
    size_t padin = pxlen;
    for (size_t y = 0; y < height; ++y) {
        const size_t pad = stride - rowbytes;
        if (pad) {
            if (padin + pad > len) return false;
            std::memcpy(out.data() + y * stride + rowbytes, src + padin, pad);
            padin += pad;
        }
    }
    return padin == len;
}

inline bool raw_image2_forward_verified(const uint8_t *src, size_t len, const RawImage2Rec &r,
                                        std::vector<uint8_t> &out) {
    if (!raw_image2_forward_core(src, len, r, out)) return false;
    std::vector<uint8_t> verify;
    if (!raw_image2_inverse_core(out.data(), out.size(), r, verify) ||
        verify.size() != len || (len && std::memcmp(verify.data(), src, len) != 0)) return false;
    return true;
}

inline bool parse_bmp_image2_at(const uint8_t *d, size_t n, size_t pos, RawImage2Rec &rec) {
    if (pos > n || n - pos < 54 || d[pos] != 'B' || d[pos + 1] != 'M') return false;
    const uint32_t filesize = le32(d + pos + 2);
    const uint32_t pixoff = le32(d + pos + 10);
    const uint32_t dibsize = le32(d + pos + 14);
    if (filesize < 54 || dibsize < 40 || !add_leq((uint64_t)pos, filesize, n) ||
        pixoff < 14u + dibsize || pixoff > filesize) return false;
    const int32_t swidth = (int32_t)le32(d + pos + 18);
    const int32_t sheight = (int32_t)le32(d + pos + 22);
    const uint16_t planes = le16(d + pos + 26);
    const uint16_t bpp = le16(d + pos + 28);
    const uint32_t compression = le32(d + pos + 30);
    if (swidth <= 0 || sheight == 0 || sheight == std::numeric_limits<int32_t>::min() ||
        planes != 1 || compression != 0 || (bpp != 8 && bpp != 24 && bpp != 32)) return false;
    const uint64_t channels = bpp == 8 ? 1 : (bpp == 24 ? 3 : 4);
    const uint64_t width = (uint32_t)swidth;
    const uint64_t height = sheight < 0 ? (uint64_t)(-(int64_t)sheight) : (uint32_t)sheight;
    if (!raw_dimensions_valid(width, height, channels, 8)) return false;
    const uint64_t stride = ((width * bpp + 31) / 32) * 4;
    const uint64_t len = stride * height;
    if (!add_leq((uint64_t)pos + pixoff, len, (uint64_t)pos + filesize)) return false;
    const uint32_t imagesize = le32(d + pos + 34);
    if (imagesize && imagesize < len) return false;

    if (bpp == 8) {
        const uint32_t colorsused = le32(d + pos + 46);
        if (colorsused > 256) return false;
        const uint64_t colors = colorsused ? colorsused : 256;
        const uint64_t palette = (uint64_t)pos + 14 + dibsize;
        if (palette > (uint64_t)pos + pixoff || colors * 4 > (uint64_t)pos + pixoff - palette) return false;
        uint8_t maxidx = 0;
        const uint64_t rowbytes = width;
        const uint64_t base = (uint64_t)pos + pixoff;
        for (uint64_t y = 0; y < height; ++y) {
            for (uint64_t x = 0; x < rowbytes; ++x) maxidx = std::max(maxidx, d[base + y * stride + x]);
        }
        if ((uint64_t)maxidx >= colors) return false;
        for (uint64_t i = 0; i <= maxidx; ++i) {
            const uint8_t *pal = d + palette + i * 4;
            if (!(pal[0] == pal[1] && pal[1] == pal[2])) return false;
        }
    }

    rec.start = (uint64_t)pos + pixoff;
    rec.len = len;
    rec.width = width;
    rec.height = height;
    rec.channels = channels;
    rec.bits = 8;
    rec.format = RAW_FORMAT_BMP;
    rec.mode = RAW_PRED_MED;
    rec.stride = stride;
    rec.flags = sheight < 0 ? 1 : 0;
    return raw_image2_layout_valid(rec.width, rec.height, rec.channels, rec.bits, rec.format,
                                   rec.mode, rec.stride, rec.len);
}

struct TiffIfdEntry {
    uint16_t tag = 0;
    uint16_t type = 0;
    uint32_t count = 0;
    const uint8_t *ptr = nullptr;
};

inline const TiffIfdEntry *tiff_find_entry(const std::vector<TiffIfdEntry> &entries, uint16_t tag) {
    for (const TiffIfdEntry &e : entries) {
        if (e.tag == tag) return &e;
    }
    return nullptr;
}

inline bool tiff_entry_values(const uint8_t *d, size_t n, uint64_t base, bool little,
                              const TiffIfdEntry &e, std::vector<uint64_t> &values) {
    values.clear();
    if (!e.ptr || (e.type != 3 && e.type != 4) || !e.count || e.count > 4096) return false;
    const uint64_t type_size = e.type == 3 ? 2 : 4;
    const uint64_t total = type_size * e.count;
    const uint8_t *field = nullptr;
    if (total <= 4) {
        field = e.ptr + 8;
    } else {
        const uint32_t off = rd32(e.ptr + 8, little);
        if (!add_leq(base + off, total, n)) return false;
        field = d + base + off;
    }
    values.reserve(e.count);
    for (uint32_t i = 0; i < e.count; ++i) {
        values.push_back(e.type == 3 ? rd16(field + i * 2, little) : rd32(field + i * 4, little));
    }
    return true;
}

inline bool parse_tiff_image2_at(const uint8_t *d, size_t n, size_t pos, RawImage2Rec &rec) {
    if (pos > n || n - pos < 8) return false;
    bool little = false;
    if (std::memcmp(d + pos, "II*\0", 4) == 0) little = true;
    else if (std::memcmp(d + pos, "MM\0*", 4) == 0) little = false;
    else return false;
    const uint64_t base = pos;
    const uint32_t ifd_off = rd32(d + pos + 4, little);
    if (ifd_off < 8 || !add_leq(base + ifd_off, 2, n)) return false;
    const uint8_t *ifp = d + base + ifd_off;
    const uint16_t count = rd16(ifp, little);
    if (!count || count > 256) return false;
    const uint64_t ifd_bytes = 2ull + (uint64_t)count * 12 + 4;
    if (!add_leq(base + ifd_off, ifd_bytes, n)) return false;
    if (rd32(ifp + 2 + (size_t)count * 12, little) != 0) return false;

    std::vector<TiffIfdEntry> entries;
    entries.reserve(count);
    for (uint16_t i = 0; i < count; ++i) {
        const uint8_t *ep = ifp + 2 + (size_t)i * 12;
        TiffIfdEntry e;
        e.tag = rd16(ep, little);
        e.type = rd16(ep + 2, little);
        e.count = rd32(ep + 4, little);
        e.ptr = ep;
        for (const TiffIfdEntry &old : entries) {
            if (old.tag == e.tag) return false;
        }
        entries.push_back(e);
    }

    auto values_for = [&](uint16_t tag, std::vector<uint64_t> &values) {
        const TiffIfdEntry *e = tiff_find_entry(entries, tag);
        return e && tiff_entry_values(d, n, base, little, *e, values);
    };
    auto single = [&](uint16_t tag, uint64_t &v) {
        std::vector<uint64_t> values;
        if (!values_for(tag, values) || values.size() != 1) return false;
        v = values[0];
        return true;
    };

    uint64_t width = 0, height = 0, compression = 0, photometric = 0, samples = 0, rowsperstrip = 0;
    if (!single(256, width) || !single(257, height) || !single(259, compression) ||
        !single(262, photometric) || !single(277, samples) || !single(278, rowsperstrip)) return false;
    if (compression != 1 || !rowsperstrip) return false;
    if ((samples == 1 && photometric > 1) || ((samples == 3 || samples == 4) && photometric != 2) ||
        (samples != 1 && samples != 3 && samples != 4)) return false;
    if (!raw_dimensions_valid(width, height, samples, 8)) return false;

    std::vector<uint64_t> bits;
    if (!values_for(258, bits) || (bits.size() != 1 && bits.size() != samples)) return false;
    for (uint64_t b : bits) {
        if (b != 8) return false;
    }
    uint64_t planar = 1;
    if (tiff_find_entry(entries, 284) && (!single(284, planar) || planar != 1)) return false;

    const uint64_t strips = (height + rowsperstrip - 1) / rowsperstrip;
    if (!strips || strips > 4096) return false;
    std::vector<uint64_t> offsets, bytecounts;
    if (!values_for(273, offsets) || !values_for(279, bytecounts) ||
        offsets.size() != strips || bytecounts.size() != strips) return false;
    const uint64_t rowbytes = width * samples;
    const uint64_t total = rowbytes * height;
    uint64_t rows_done = 0;
    uint64_t contiguous_end = offsets[0];
    for (uint64_t i = 0; i < strips; ++i) {
        const uint64_t rows = std::min(rowsperstrip, height - rows_done);
        const uint64_t want = rows * rowbytes;
        if (!rows || offsets[(size_t)i] != contiguous_end || bytecounts[(size_t)i] != want) return false;
        contiguous_end += want;
        rows_done += rows;
    }
    if (rows_done != height || contiguous_end - offsets[0] != total ||
        !add_leq(base + offsets[0], total, n)) return false;

    rec.start = base + offsets[0];
    rec.len = total;
    rec.width = width;
    rec.height = height;
    rec.channels = samples;
    rec.bits = 8;
    rec.format = RAW_FORMAT_TIFF;
    rec.mode = RAW_PRED_MED;
    rec.stride = rowbytes;
    rec.flags = little ? 0 : 2;
    return raw_image2_layout_valid(rec.width, rec.height, rec.channels, rec.bits, rec.format,
                                   rec.mode, rec.stride, rec.len);
}

struct CsvRowInfo {
    uint32_t start = 0;
    uint32_t content_end = 0;
    uint32_t end = 0;
    uint8_t newline_len = 0;
};

struct CsvDetect {
    uint8_t delimiter = 0;
    uint8_t newline_len = 0;
    uint32_t columns = 0;
    uint32_t regular_rows = 0;
    uint32_t irregular_rows = 0;
    bool final_regular_has_newline = true;
};

inline bool csv_parse_rows(const uint8_t *d, size_t n, std::vector<CsvRowInfo> &rows) {
    if (!d || n < 256 || n > (uint64_t)std::numeric_limits<uint32_t>::max()) return false;
    rows.clear();
    size_t pos = 0;
    while (pos < n) {
        const size_t start = pos;
        while (pos < n && d[pos] != '\n') ++pos;
        size_t content_end = pos;
        uint8_t nl = 0;
        if (pos < n) {
            nl = 1;
            if (content_end > start && d[content_end - 1] == '\r') {
                --content_end;
                nl = 2;
            }
            ++pos;
        }
        if (rows.size() >= (1u << 22)) return false;
        rows.push_back({(uint32_t)start, (uint32_t)content_end, (uint32_t)pos, nl});
    }
    return rows.size() >= 8;
}

inline bool csv_detect_layout(const uint8_t *d, size_t, const std::vector<CsvRowInfo> &rows,
                              CsvDetect &det) {
    bool found = false;
    for (uint8_t candidate : {(uint8_t)',', (uint8_t)'\t'}) {
        uint32_t best_delims = 0;
        uint32_t best_count = 0;
        std::array<uint32_t, 65> histogram{};
        uint32_t overflow = 0;
        for (const CsvRowInfo &row : rows) {
            uint32_t nd = 0;
            for (uint32_t p = row.start; p < row.content_end; ++p) nd += d[p] == candidate;
            if (nd < 64) ++histogram[nd + 1];
            else ++overflow;
        }
        for (unsigned cols = 2; cols <= 64; ++cols) {
            if (histogram[cols] > best_count) {
                best_count = histogram[cols];
                best_delims = cols - 1;
            }
        }
        if (!best_count || overflow) continue;
        const uint32_t regular = best_count;
        const uint32_t irregular = (uint32_t)rows.size() - regular;
        if (regular < 6 || regular * 10 < (uint32_t)rows.size() * 9) continue;
        uint8_t newline_len = 0;
        bool mixed = false;
        for (const CsvRowInfo &row : rows) {
            uint32_t nd = 0;
            for (uint32_t p = row.start; p < row.content_end; ++p) nd += d[p] == candidate;
            if (nd != best_delims) continue;
            if (!row.newline_len) continue;
            const uint8_t nl = row.newline_len;
            if (!newline_len) newline_len = nl;
            else if (newline_len != nl) mixed = true;
        }
        if (!newline_len || mixed) continue;
        if (!found || regular > det.regular_rows ||
            (regular == det.regular_rows && best_delims + 1 > det.columns)) {
            det.delimiter = candidate;
            det.newline_len = newline_len;
            det.columns = best_delims + 1;
            det.regular_rows = regular;
            det.irregular_rows = irregular;
            found = true;
        }
    }
    if (!found) return false;
    const CsvRowInfo &last = rows.back();
    uint32_t nd = 0;
    for (uint32_t p = last.start; p < last.content_end; ++p) nd += d[p] == det.delimiter;
    det.final_regular_has_newline = !(nd + 1 == det.columns && !last.newline_len);
    return det.columns >= 2;
}

inline void csv_split_row_offsets(const uint8_t *d, const CsvRowInfo &row, uint8_t delim,
                                  uint32_t columns, uint32_t *offsets) {
    offsets[0] = row.start;
    uint32_t col = 1;
    for (uint32_t p = row.start; p < row.content_end; ++p) {
        if (d[p] == delim && col < columns) offsets[col++] = p + 1;
    }
    while (col < columns) offsets[col++] = row.content_end;
    offsets[columns] = row.content_end;
}

inline bool csv_forward(const uint8_t *d, size_t n, std::vector<uint8_t> &out) {
    std::vector<CsvRowInfo> rows;
    CsvDetect det;
    if (!csv_parse_rows(d, n, rows) || !csv_detect_layout(d, n, rows, det)) return false;
    const uint32_t row_count = (uint32_t)rows.size();
    if ((uint64_t)det.regular_rows * det.columns > (20u << 20)) return false;

    std::vector<uint32_t> regular_index(row_count, 0xffffffffu);
    std::vector<uint32_t> irregular_index(row_count, 0xffffffffu);
    std::vector<uint32_t> irregular_rows;
    uint32_t ri = 0, ii = 0;
    for (uint32_t rowi = 0; rowi < row_count; ++rowi) {
        uint32_t nd = 0;
        for (uint32_t p = rows[rowi].start; p < rows[rowi].content_end; ++p) nd += d[p] == det.delimiter;
        if (nd + 1 == det.columns) regular_index[rowi] = ri++;
        else {
            irregular_index[rowi] = ii++;
            irregular_rows.push_back(rowi);
        }
    }
    if (ri != det.regular_rows || ii != det.irregular_rows) return false;

    std::vector<uint32_t> offsets((size_t)det.regular_rows * (det.columns + 1));
    std::vector<uint32_t> rowoff(65);
    for (uint32_t rowi = 0; rowi < row_count; ++rowi) {
        const uint32_t r = regular_index[rowi];
        if (r == 0xffffffffu) continue;
        csv_split_row_offsets(d, rows[rowi], det.delimiter, det.columns, rowoff.data());
        for (uint32_t c = 0; c <= det.columns; ++c) offsets[(size_t)r * (det.columns + 1) + c] = rowoff[c];
    }

    out.clear();
    out.reserve(n + 64 + (size_t)det.irregular_rows * 8);
    out.insert(out.end(), {'P', 'C', 'S', '1'});
    put_uvar(out, n);
    put_uvar(out, row_count);
    put_uvar(out, det.columns);
    put_uvar(out, det.regular_rows);
    put_uvar(out, det.irregular_rows);
    out.push_back(det.delimiter);
    out.push_back(det.newline_len);
    out.push_back(det.final_regular_has_newline ? 1 : 0);
    uint32_t prev_irregular = 0;
    for (uint32_t rowi : irregular_rows) {
        put_uvar(out, rowi - prev_irregular);
        prev_irregular = rowi;
    }
    for (uint32_t rowi : irregular_rows) {
        const CsvRowInfo &row = rows[rowi];
        put_uvar(out, row.end - row.start);
        out.insert(out.end(), d + row.start, d + row.end);
    }

    const uint8_t nl0 = det.newline_len == 2 ? (uint8_t)'\r' : (uint8_t)'\n';
    for (uint32_t c = 0; c < det.columns; ++c) {
        for (uint32_t r = 0; r < det.regular_rows; ++r) {
            const size_t base = (size_t)r * (det.columns + 1);
            const uint32_t fs = offsets[base + c];
            const uint32_t fe = offsets[base + c + 1] - (c + 1 == det.columns ? 0 : 1);
            if (fe < fs || fe > n) return false;
            out.insert(out.end(), d + fs, d + fe);
            if (c + 1 < det.columns) {
                out.push_back(det.delimiter);
            } else {
                const bool is_last_regular = r + 1 == det.regular_rows;
                if (!is_last_regular || det.final_regular_has_newline) {
                    if (det.newline_len == 2) out.push_back(nl0);
                    out.push_back('\n');
                }
            }
        }
    }

    return true;
}

struct CsvFieldRef {
    uint32_t off = 0;
    uint32_t len = 0;
};

inline bool csv_inverse(const uint8_t *d, size_t n, std::vector<uint8_t> &out) {
    if (!d || n < 12 || std::memcmp(d, "PCS1", 4) != 0) return false;
    const uint8_t *p = d + 4;
    const uint8_t *end = d + n;
    uint64_t original_len, row_count, columns, regular_count, irregular_count;
    if (!get_uvar(p, end, original_len) || !get_uvar(p, end, row_count) ||
        !get_uvar(p, end, columns) || !get_uvar(p, end, regular_count) ||
        !get_uvar(p, end, irregular_count)) return false;
    if (original_len > (uint64_t)std::numeric_limits<size_t>::max() || row_count > (1u << 22) ||
        !columns || columns > 64 || !regular_count || regular_count > row_count ||
        irregular_count > row_count || regular_count + irregular_count != row_count) return false;
    if ((uint64_t)regular_count * columns > (20u << 20)) return false;
    if (end - p < 3) return false;
    const uint8_t delim = *p++;
    const uint8_t newline_len = *p++;
    const uint8_t final_has_nl = *p++;
    if ((delim != ',' && delim != '\t') || (newline_len != 1 && newline_len != 2) || final_has_nl > 1) return false;

    std::vector<uint32_t> irregular_rows;
    irregular_rows.reserve((size_t)irregular_count);
    uint32_t currow = 0;
    for (uint64_t i = 0; i < irregular_count; ++i) {
        uint64_t delta;
        if (!get_uvar(p, end, delta) || delta > row_count || currow + delta >= row_count) return false;
        currow += (uint32_t)delta;
        if (!irregular_rows.empty() && currow <= irregular_rows.back()) return false;
        irregular_rows.push_back(currow);
    }
    std::vector<CsvFieldRef> irregular((size_t)irregular_count);
    for (uint64_t i = 0; i < irregular_count; ++i) {
        uint64_t len;
        if (!get_uvar(p, end, len) || len > (uint64_t)(end - p) || len > (uint64_t)std::numeric_limits<uint32_t>::max()) return false;
        irregular[(size_t)i] = {(uint32_t)(p - d), (uint32_t)len};
        p += len;
    }

    std::vector<CsvFieldRef> fields((size_t)regular_count * columns);
    const uint8_t *base = d;
    for (uint32_t c = 0; c < columns; ++c) {
        for (uint32_t r = 0; r < regular_count; ++r) {
            const uint32_t off = (uint32_t)(p - base);
            const bool final_missing = c + 1 == columns && r + 1 == regular_count && !final_has_nl;
            if (final_missing) {
                fields[(size_t)r * columns + c] = {off, (uint32_t)(end - p)};
                p = end;
                continue;
            }
            const uint8_t *q;
            if (c + 1 < columns) {
                q = (const uint8_t *)std::memchr(p, delim, (size_t)(end - p));
                if (!q) return false;
                fields[(size_t)r * columns + c] = {off, (uint32_t)(q - p)};
                p = q + 1;
            } else {
                if (newline_len == 1) {
                    q = (const uint8_t *)std::memchr(p, '\n', (size_t)(end - p));
                    if (!q) return false;
                    fields[(size_t)r * columns + c] = {off, (uint32_t)(q - p)};
                    p = q + 1;
                } else {
                    q = nullptr;
                    for (const uint8_t *x = p; x + 1 < end; ++x) {
                        if (x[0] == '\r' && x[1] == '\n') {
                            q = x;
                            break;
                        }
                    }
                    if (!q) return false;
                    fields[(size_t)r * columns + c] = {off, (uint32_t)(q - p)};
                    p = q + 2;
                }
            }
        }
    }
    if (p != end) return false;

    std::vector<int32_t> regular_index((size_t)row_count, -1);
    std::vector<int32_t> irregular_index((size_t)row_count, -1);
    uint32_t rnext = 0;
    for (uint32_t i = 0; i < irregular_count; ++i) irregular_index[irregular_rows[i]] = (int32_t)i;
    for (uint32_t row = 0; row < row_count; ++row) {
        if (irregular_index[row] < 0) regular_index[row] = (int32_t)rnext++;
    }
    if (rnext != regular_count) return false;

    out.clear();
    out.reserve((size_t)original_len);
    for (uint32_t row = 0; row < row_count; ++row) {
        if (irregular_index[row] >= 0) {
            const CsvFieldRef &raw = irregular[(size_t)irregular_index[row]];
            if ((uint64_t)raw.off + raw.len > n) return false;
            out.insert(out.end(), d + raw.off, d + raw.off + raw.len);
            continue;
        }
        const uint32_t r = (uint32_t)regular_index[row];
        for (uint32_t c = 0; c < columns; ++c) {
            const CsvFieldRef &f = fields[(size_t)r * columns + c];
            if ((uint64_t)f.off + f.len > n) return false;
            out.insert(out.end(), d + f.off, d + f.off + f.len);
            if (c + 1 < columns) out.push_back(delim);
        }
        const bool missing_nl = r + 1 == regular_count && !final_has_nl;
        if (!missing_nl) {
            if (newline_len == 2) out.push_back('\r');
            out.push_back('\n');
        }
    }
    return out.size() == original_len;
}

struct JsonScalarRef {
    size_t off = 0;
    size_t len = 0;
};

struct JsonShapeParse {
    bool ok = false;
    size_t end = 0;
    std::vector<JsonScalarRef> values;
    std::vector<uint8_t> skeleton;
};

inline bool json_is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool json_hex(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline bool json_scan_string(const uint8_t *d, size_t end, size_t pos, size_t &after) {
    if (pos >= end || d[pos] != '"') return false;
    ++pos;
    while (pos < end) {
        const uint8_t c = d[pos++];
        if (c == '"') {
            after = pos;
            return true;
        }
        if (c < 0x20) return false;
        if (c == '\\') {
            if (pos >= end) return false;
            const uint8_t e = d[pos++];
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') continue;
            if (e != 'u' || pos + 4 > end) return false;
            for (unsigned k = 0; k < 4; ++k) {
                if (!json_hex(d[pos + k])) return false;
            }
            pos += 4;
        }
    }
    return false;
}

inline bool json_scan_number(const uint8_t *d, size_t end, size_t pos, size_t &after) {
    size_t p = pos;
    if (p < end && d[p] == '-') ++p;
    if (p >= end) return false;
    if (d[p] == '0') {
        ++p;
    } else if (d[p] >= '1' && d[p] <= '9') {
        while (p < end && d[p] >= '0' && d[p] <= '9') ++p;
    } else {
        return false;
    }
    if (p < end && d[p] == '.') {
        ++p;
        if (p >= end || d[p] < '0' || d[p] > '9') return false;
        while (p < end && d[p] >= '0' && d[p] <= '9') ++p;
    }
    if (p < end && (d[p] == 'e' || d[p] == 'E')) {
        ++p;
        if (p < end && (d[p] == '+' || d[p] == '-')) ++p;
        if (p >= end || d[p] < '0' || d[p] > '9') return false;
        while (p < end && d[p] >= '0' && d[p] <= '9') ++p;
    }
    after = p;
    return true;
}

inline void json_shape_append(JsonShapeParse &r, const uint8_t *d, size_t a, size_t b) {
    if (b > a) r.skeleton.insert(r.skeleton.end(), d + a, d + b);
}

inline void json_shape_ws(const uint8_t *d, size_t end, size_t &p, JsonShapeParse &r) {
    const size_t start = p;
    while (p < end && json_is_ws(d[p])) ++p;
    r.values.push_back({start, p - start});
    r.skeleton.push_back(0);
}

inline bool json_parse_value_shape(const uint8_t *d, size_t end, size_t &p,
                                   JsonShapeParse &r, unsigned depth);

inline bool json_parse_object_shape(const uint8_t *d, size_t end, size_t &p,
                                    JsonShapeParse &r, unsigned depth) {
    if (depth > 128 || p >= end || d[p] != '{') return false;
    r.skeleton.push_back('{');
    ++p;
    json_shape_ws(d, end, p, r);
    if (p < end && d[p] == '}') {
        r.skeleton.push_back('}');
        ++p;
        return true;
    }
    while (true) {
        size_t key_end = 0;
        const size_t key_start = p;
        if (!json_scan_string(d, end, p, key_end)) return false;
        json_shape_append(r, d, key_start, key_end);
        p = key_end;
        json_shape_ws(d, end, p, r);
        if (p >= end || d[p] != ':') return false;
        r.skeleton.push_back(':');
        ++p;
        json_shape_ws(d, end, p, r);
        if (!json_parse_value_shape(d, end, p, r, depth + 1)) return false;
        json_shape_ws(d, end, p, r);
        if (p < end && d[p] == ',') {
            r.skeleton.push_back(',');
            ++p;
            json_shape_ws(d, end, p, r);
            continue;
        }
        if (p < end && d[p] == '}') {
            r.skeleton.push_back('}');
            ++p;
            return true;
        }
        return false;
    }
}

inline bool json_parse_array_shape(const uint8_t *d, size_t end, size_t &p,
                                   JsonShapeParse &r, unsigned depth) {
    if (depth > 128 || p >= end || d[p] != '[') return false;
    r.skeleton.push_back('[');
    ++p;
    json_shape_ws(d, end, p, r);
    if (p < end && d[p] == ']') {
        r.skeleton.push_back(']');
        ++p;
        return true;
    }
    while (true) {
        if (!json_parse_value_shape(d, end, p, r, depth + 1)) return false;
        json_shape_ws(d, end, p, r);
        if (p < end && d[p] == ',') {
            r.skeleton.push_back(',');
            ++p;
            json_shape_ws(d, end, p, r);
            continue;
        }
        if (p < end && d[p] == ']') {
            r.skeleton.push_back(']');
            ++p;
            return true;
        }
        return false;
    }
}

inline bool json_parse_value_shape(const uint8_t *d, size_t end, size_t &p,
                                   JsonShapeParse &r, unsigned depth) {
    if (p >= end) return false;
    if (d[p] == '{') return json_parse_object_shape(d, end, p, r, depth + 1);
    if (d[p] == '[') return json_parse_array_shape(d, end, p, r, depth + 1);
    const size_t start = p;
    size_t after = 0;
    bool scalar = false;
    if (d[p] == '"') {
        scalar = json_scan_string(d, end, p, after);
    } else if (d[p] == '-' || (d[p] >= '0' && d[p] <= '9')) {
        scalar = json_scan_number(d, end, p, after);
    } else if (p + 4 <= end && std::memcmp(d + p, "true", 4) == 0) {
        after = p + 4;
        scalar = true;
    } else if (p + 5 <= end && std::memcmp(d + p, "false", 5) == 0) {
        after = p + 5;
        scalar = true;
    } else if (p + 4 <= end && std::memcmp(d + p, "null", 4) == 0) {
        after = p + 4;
        scalar = true;
    }
    if (!scalar) return false;
    r.values.push_back({start, after - start});
    r.skeleton.push_back(0);
    p = after;
    return true;
}

inline bool json_parse_object_exact(const uint8_t *d, size_t end, size_t pos,
                                    JsonShapeParse &r) {
    r = JsonShapeParse();
    size_t p = pos;
    if (!json_parse_object_shape(d, end, p, r, 0)) return false;
    r.end = p;
    r.ok = true;
    return true;
}

struct JsonItemInfo {
    size_t start = 0;
    size_t end = 0;
    bool valid_object = false;
    bool regular = false;
    std::vector<JsonScalarRef> values;
};

struct JsonByteSpan {
    size_t off = 0;
    size_t len = 0;
};

struct JsonCandidate {
    unsigned kind = 0; // 1=array of objects, 2=NDJSON
    std::vector<JsonItemInfo> items;
    std::vector<uint32_t> regular_indices;
    std::vector<uint32_t> irregular_indices;
    std::vector<uint8_t> skeleton;
    size_t slots = 0;
    JsonByteSpan leading;
    JsonByteSpan after_open;
    JsonByteSpan close_ws;
    JsonByteSpan trailing;
    std::vector<JsonByteSpan> separators;
    std::vector<JsonByteSpan> terminators;
};

inline JsonByteSpan json_span(size_t a, size_t b) {
    return {a, b >= a ? b - a : 0};
}

inline void json_note_shape(JsonCandidate &c, JsonItemInfo &item, JsonShapeParse &shape,
                            bool &have_reference) {
    item.valid_object = true;
    item.values = std::move(shape.values);
    if (!have_reference) {
        c.skeleton = std::move(shape.skeleton);
        c.slots = item.values.size();
        item.regular = true;
        have_reference = true;
        return;
    }
    item.regular = shape.skeleton == c.skeleton && item.values.size() == c.slots;
    if (!item.regular) item.values.clear();
}

inline bool json_detect_array(const uint8_t *d, size_t n, JsonCandidate &c) {
    c = JsonCandidate();
    c.kind = 1;
    size_t p = 0;
    while (p < n && json_is_ws(d[p])) ++p;
    c.leading = json_span(0, p);
    if (p >= n || d[p] != '[') return false;
    ++p;
    const size_t after_open_start = p;
    while (p < n && json_is_ws(d[p])) ++p;
    c.after_open = json_span(after_open_start, p);
    if (p >= n || d[p] != '{') return false;
    bool have_reference = false;
    bool closed = false;
    while (p < n) {
        if (c.items.size() >= 1000000) return false;
        JsonItemInfo item;
        item.start = p;
        JsonShapeParse shape;
        if (!json_parse_object_exact(d, n, p, shape)) return false;
        item.end = shape.end;
        json_note_shape(c, item, shape, have_reference);
        c.items.push_back(std::move(item));
        p = shape.end;
        const size_t sep_start = p;
        while (p < n && json_is_ws(d[p])) ++p;
        if (p < n && d[p] == ',') {
            ++p;
            while (p < n && json_is_ws(d[p])) ++p;
            c.separators.push_back(json_span(sep_start, p));
            if (p >= n || d[p] != '{') return false;
            continue;
        }
        if (p < n && d[p] == ']') {
            c.close_ws = json_span(sep_start, p);
            ++p;
            closed = true;
            break;
        }
        return false;
    }
    if (!closed) return false;
    const size_t trailing_start = p;
    while (p < n && json_is_ws(d[p])) ++p;
    if (p != n) return false;
    c.trailing = json_span(trailing_start, n);
    if (c.items.size() != c.separators.size() + 1) return false;
    for (uint32_t i = 0; i < c.items.size(); ++i) {
        if (c.items[i].regular) c.regular_indices.push_back(i);
        else c.irregular_indices.push_back(i);
    }
    return have_reference;
}

inline bool json_detect_ndjson(const uint8_t *d, size_t n, JsonCandidate &c) {
    c = JsonCandidate();
    c.kind = 2;
    size_t pos = 0;
    bool have_reference = false;
    while (pos < n) {
        if (c.items.size() >= 1000000) return false;
        const size_t start = pos;
        while (pos < n && d[pos] != '\n') ++pos;
        size_t content_end = pos;
        size_t term_end = pos;
        if (pos < n) {
            ++pos;
            term_end = pos;
            if (content_end > start && d[content_end - 1] == '\r') --content_end;
        }
        JsonItemInfo item;
        item.start = start;
        item.end = content_end;
        JsonShapeParse shape;
        if (content_end > start && d[start] == '{' && json_parse_object_exact(d, content_end, start, shape) &&
            shape.end == content_end) {
            json_note_shape(c, item, shape, have_reference);
        }
        c.items.push_back(std::move(item));
        c.terminators.push_back(json_span(content_end, term_end));
    }
    if (!have_reference || c.items.empty()) return false;
    for (uint32_t i = 0; i < c.items.size(); ++i) {
        if (c.items[i].regular) c.regular_indices.push_back(i);
        else c.irregular_indices.push_back(i);
    }
    return true;
}

inline bool json_decode_b64_string(const uint8_t *raw, size_t len, size_t min_chars,
                                   std::vector<uint8_t> &decoded, uint8_t &type) {
    type = 0;
    if (len < 2 || raw[0] != '"' || raw[len - 1] != '"' || len - 2 < min_chars) return false;
    const uint8_t *s = raw + 1;
    const size_t n = len - 2;
    bool has_std = false;
    bool has_url = false;
    for (size_t i = 0; i < n; ++i) {
        if (s[i] == '+' || s[i] == '/') has_std = true;
        if (s[i] == '-' || s[i] == '_') has_url = true;
    }
    if (has_std && has_url) return false;
    const bool urlsafe = has_url;
    bool padded = false;
    if (!b64_decode_v2(s, n, urlsafe, decoded, padded)) return false;
    std::vector<uint8_t> canonical = b64_encode_v2(decoded.data(), decoded.size(), 0, 0, urlsafe, padded);
    if (canonical.size() != n || std::memcmp(canonical.data(), s, n) != 0) return false;
    type = urlsafe ? (padded ? 4 : 3) : (padded ? 1 : 2);
    return true;
}

inline void json_append_span_bytes(std::vector<uint8_t> &out, const uint8_t *d, JsonByteSpan s) {
    put_uvar(out, s.len);
    if (s.len) out.insert(out.end(), d + s.off, d + s.off + s.len);
}

inline bool json_serialize_candidate(const uint8_t *d, size_t n, const JsonCandidate &c,
                                     size_t min_b64, std::vector<uint8_t> &out) {
    if (!c.slots || c.slots > 16384 || c.regular_indices.size() < 32 ||
        c.regular_indices.size() + c.irregular_indices.size() != c.items.size()) return false;
    if ((uint64_t)c.regular_indices.size() * c.slots > 4000000) return false;
    size_t nul_count = 0;
    for (uint8_t x : c.skeleton) nul_count += x == 0;
    if (nul_count != c.slots) return false;

    out.clear();
    out.insert(out.end(), {'P', 'J', 'S', '1'});
    put_uvar(out, n);
    put_uvar(out, c.kind);
    put_uvar(out, c.items.size());
    put_uvar(out, c.regular_indices.size());
    put_uvar(out, c.irregular_indices.size());
    put_uvar(out, c.slots);
    put_uvar(out, c.skeleton.size());
    out.insert(out.end(), c.skeleton.begin(), c.skeleton.end());

    if (c.kind == 1) {
        json_append_span_bytes(out, d, c.leading);
        json_append_span_bytes(out, d, c.after_open);
        json_append_span_bytes(out, d, c.close_ws);
        json_append_span_bytes(out, d, c.trailing);
        bool uniform = true;
        for (size_t i = 1; i < c.separators.size(); ++i) {
            const JsonByteSpan a = c.separators[i];
            const JsonByteSpan b = c.separators[0];
            if (a.len != b.len || (a.len && std::memcmp(d + a.off, d + b.off, a.len) != 0)) {
                uniform = false;
                break;
            }
        }
        put_uvar(out, uniform ? 1 : 0);
        if (uniform) {
            if (!c.separators.empty()) json_append_span_bytes(out, d, c.separators[0]);
        } else {
            for (JsonByteSpan s : c.separators) json_append_span_bytes(out, d, s);
        }
    } else {
        bool uniform = true;
        for (size_t i = 1; i < c.terminators.size(); ++i) {
            const JsonByteSpan a = c.terminators[i];
            const JsonByteSpan b = c.terminators[0];
            if (a.len != b.len || (a.len && std::memcmp(d + a.off, d + b.off, a.len) != 0)) {
                uniform = false;
                break;
            }
        }
        put_uvar(out, uniform ? 1 : 0);
        if (uniform) {
            if (!c.terminators.empty()) json_append_span_bytes(out, d, c.terminators[0]);
        } else {
            for (JsonByteSpan s : c.terminators) json_append_span_bytes(out, d, s);
        }
    }

    uint32_t prev_irregular = 0;
    for (uint32_t idx : c.irregular_indices) {
        put_uvar(out, idx - prev_irregular);
        prev_irregular = idx;
    }

    for (size_t slot = 0; slot < c.slots; ++slot) {
        std::vector<uint8_t> types;
        std::vector<uint8_t> bytes;
        std::vector<uint32_t> lengths;
        types.reserve(c.regular_indices.size());
        lengths.reserve(c.regular_indices.size());
        for (uint32_t item_index : c.regular_indices) {
            const JsonItemInfo &item = c.items[item_index];
            if (!item.regular || slot >= item.values.size()) return false;
            const JsonScalarRef ref = item.values[slot];
            if (ref.off > n || ref.len > n - ref.off || ref.len > std::numeric_limits<uint32_t>::max()) return false;
            const uint8_t *raw = d + ref.off;
            std::vector<uint8_t> decoded;
            uint8_t type = 0;
            if (json_decode_b64_string(raw, ref.len, min_b64, decoded, type)) {
                if (decoded.size() > std::numeric_limits<uint32_t>::max()) return false;
                lengths.push_back((uint32_t)decoded.size());
                bytes.insert(bytes.end(), decoded.begin(), decoded.end());
            } else {
                type = 0;
                lengths.push_back((uint32_t)ref.len);
                bytes.insert(bytes.end(), raw, raw + ref.len);
            }
            types.push_back(type);
        }
        bool all_type_zero = true;
        bool all_type_same = true;
        for (size_t i = 0; i < types.size(); ++i) {
            all_type_zero &= types[i] == 0;
            all_type_same &= types[i] == types[0];
        }
        unsigned type_mode = all_type_zero ? 0 : (all_type_same ? 1 : 2);
        bool uniform_len = true;
        for (uint32_t len : lengths) uniform_len &= len == lengths[0];
        bool constant_content = uniform_len && type_mode != 2;
        if (constant_content && lengths[0]) {
            size_t pos = 0;
            for (size_t i = 0; i < lengths.size(); ++i) {
                if (pos + lengths[i] > bytes.size() ||
                    std::memcmp(bytes.data(), bytes.data() + pos, lengths[i]) != 0) {
                    constant_content = false;
                    break;
                }
                pos += lengths[i];
            }
        }
        const unsigned len_mode = constant_content ? 2 : (uniform_len ? 1 : 0);
        put_uvar(out, type_mode);
        put_uvar(out, len_mode);
        if (type_mode == 1) out.push_back(types[0]);
        else if (type_mode == 2) out.insert(out.end(), types.begin(), types.end());
        if (len_mode == 0) {
            for (uint32_t len : lengths) put_uvar(out, len);
            put_uvar(out, bytes.size());
            out.insert(out.end(), bytes.begin(), bytes.end());
        } else {
            put_uvar(out, lengths[0]);
            if (len_mode == 1) {
                put_uvar(out, bytes.size());
                out.insert(out.end(), bytes.begin(), bytes.end());
            } else {
                put_uvar(out, lengths[0]);
                out.insert(out.end(), bytes.begin(), bytes.begin() + (ptrdiff_t)lengths[0]);
            }
        }
    }

    for (uint32_t idx : c.irregular_indices) {
        const JsonItemInfo &item = c.items[idx];
        if (item.end < item.start) return false;
        put_uvar(out, item.end - item.start);
        out.insert(out.end(), d + item.start, d + item.end);
    }
    return true;
}

inline bool json_forward(const uint8_t *d, size_t n, std::vector<uint8_t> &out,
                         size_t min_b64, Stats *stats) {
    if (!d || n < 512 || n > (256ull << 20)) return false;
    size_t p = 0;
    while (p < n && json_is_ws(d[p])) ++p;
    JsonCandidate c;
    bool detected = false;
    if (p < n && d[p] == '[') {
        detected = json_detect_array(d, n, c);
    } else {
        detected = json_detect_ndjson(d, n, c);
    }
    if (!detected || c.regular_indices.size() < 32 || !c.slots) return false;
    std::vector<uint8_t> candidate;
    if (!json_serialize_candidate(d, n, c, min_b64, candidate)) return false;
    const size_t saving = n > candidate.size() ? n - candidate.size() : 0;
    if (saving < std::max<size_t>(128, n / 100)) return false;
    if (stats) {
        stats->json_items = c.items.size();
        stats->json_regular_items = c.regular_indices.size();
        stats->json_value_columns = c.slots;
    }
    out.swap(candidate);
    return true;
}

struct JsonInvSpan {
    size_t off = 0;
    size_t len = 0;
};

inline bool json_read_span(const uint8_t *&p, const uint8_t *end, JsonInvSpan &s) {
    uint64_t len;
    if (!get_uvar(p, end, len) || len > (uint64_t)(end - p)) return false;
    s.off = 0;
    s.len = (size_t)len;
    return true;
}

inline bool json_inverse(const uint8_t *d, size_t n, std::vector<uint8_t> &out) {
    if (!d || n < 16 || n > (256ull << 20) || std::memcmp(d, "PJS1", 4) != 0) return false;
    const uint8_t *p = d + 4;
    const uint8_t *end = d + n;
    uint64_t original_len, kind, item_count, regular_count, irregular_count, slots, skeleton_len;
    if (!get_uvar(p, end, original_len) || !get_uvar(p, end, kind) ||
        !get_uvar(p, end, item_count) || !get_uvar(p, end, regular_count) ||
        !get_uvar(p, end, irregular_count) || !get_uvar(p, end, slots) ||
        !get_uvar(p, end, skeleton_len)) return false;
    const uint64_t expansion_limit = (uint64_t)n > ((uint64_t)std::numeric_limits<size_t>::max() - 1024) / 64
        ? (uint64_t)std::numeric_limits<size_t>::max()
        : (uint64_t)n * 64 + 1024;
    if (original_len == 0 || original_len > (256ull << 20) || original_len > expansion_limit ||
        original_len > (uint64_t)std::numeric_limits<size_t>::max() ||
        (kind != 1 && kind != 2) || !item_count || item_count > 1000000 ||
        regular_count < 32 || regular_count > item_count || irregular_count > item_count ||
        regular_count + irregular_count != item_count || !slots || slots > 16384 ||
        skeleton_len > (uint64_t)(end - p)) return false;
    if ((uint64_t)regular_count * slots > 4000000) return false;
    const uint8_t *skeleton = p;
    p += (size_t)skeleton_len;
    size_t nul_count = 0;
    for (size_t i = 0; i < skeleton_len; ++i) nul_count += skeleton[i] == 0;
    if (nul_count != slots) return false;

    auto read_bytespan = [&](JsonInvSpan &s) -> bool {
        uint64_t len;
        if (!get_uvar(p, end, len) || len > (uint64_t)(end - p)) return false;
        s.off = (size_t)(p - d);
        s.len = (size_t)len;
        p += (size_t)len;
        return true;
    };

    JsonInvSpan leading{0, 0}, after_open{0, 0}, close_ws{0, 0}, trailing{0, 0};
    std::vector<JsonInvSpan> separators;
    std::vector<JsonInvSpan> terminators;
    if (kind == 1) {
        if (!read_bytespan(leading) || !read_bytespan(after_open) ||
            !read_bytespan(close_ws) || !read_bytespan(trailing)) return false;
        uint64_t uniform;
        if (!get_uvar(p, end, uniform) || uniform > 1) return false;
        separators.resize((size_t)item_count - 1);
        if (uniform) {
            JsonInvSpan proto{0, 0};
            if (!read_bytespan(proto)) return false;
            for (JsonInvSpan &s : separators) s = proto;
        } else {
            for (JsonInvSpan &s : separators) {
                if (!read_bytespan(s)) return false;
            }
        }
    } else {
        uint64_t uniform;
        if (!get_uvar(p, end, uniform) || uniform > 1) return false;
        terminators.resize((size_t)item_count);
        if (uniform) {
            JsonInvSpan proto{0, 0};
            if (!read_bytespan(proto)) return false;
            for (JsonInvSpan &s : terminators) s = proto;
        } else {
            for (JsonInvSpan &s : terminators) {
                if (!read_bytespan(s)) return false;
            }
        }
    }

    std::vector<uint32_t> irregular_indices((size_t)irregular_count);
    uint32_t currow = 0;
    for (uint64_t i = 0; i < irregular_count; ++i) {
        uint64_t delta;
        if (!get_uvar(p, end, delta) || delta > item_count || currow + delta >= item_count) return false;
        currow += (uint32_t)delta;
        if (i && currow <= irregular_indices[(size_t)i - 1]) return false;
        irregular_indices[(size_t)i] = currow;
    }

    struct Column {
        const uint8_t *types = nullptr;
        uint8_t constant_type = 0;
        std::vector<uint32_t> lengths;
        std::vector<uint32_t> offsets;
        const uint8_t *bytes = nullptr;
        size_t bytes_len = 0;
    };
    std::vector<Column> columns((size_t)slots);
    for (size_t slot = 0; slot < slots; ++slot) {
        uint64_t type_mode, len_mode;
        if (!get_uvar(p, end, type_mode) || !get_uvar(p, end, len_mode) ||
            type_mode > 2 || len_mode > 2) return false;
        if (len_mode == 2 && type_mode == 2) return false;
        Column &col = columns[slot];
        if (type_mode == 1) {
            if (p >= end || *p == 0 || *p > 4) return false;
            col.constant_type = *p++;
        } else if (type_mode == 2) {
            if ((uint64_t)regular_count > (uint64_t)(end - p)) return false;
            col.types = p;
            for (size_t i = 0; i < regular_count; ++i) {
                if (p[i] > 4) return false;
            }
            p += (size_t)regular_count;
        }
        col.lengths.resize((size_t)regular_count);
        col.offsets.resize((size_t)regular_count);
        uint64_t expected = 0;
        if (len_mode == 0) {
            uint64_t sum = 0;
            for (size_t i = 0; i < regular_count; ++i) {
                uint64_t len;
                if (!get_uvar(p, end, len) || len > n) return false;
                if (len > std::numeric_limits<uint32_t>::max() || sum > std::numeric_limits<uint32_t>::max()) return false;
                col.offsets[i] = (uint32_t)sum;
                col.lengths[i] = (uint32_t)len;
                sum += len;
                if (sum > (uint64_t)(end - p)) return false;
            }
            expected = sum;
        } else {
            uint64_t len;
            if (!get_uvar(p, end, len) || len > n || len > std::numeric_limits<uint32_t>::max()) return false;
            expected = len_mode == 1 ? len * regular_count : len;
            if (expected > (uint64_t)std::numeric_limits<uint32_t>::max() || expected > (uint64_t)(end - p)) return false;
            for (size_t i = 0; i < regular_count; ++i) {
                col.lengths[i] = (uint32_t)len;
                col.offsets[i] = len_mode == 1 ? (uint32_t)(len * i) : 0;
            }
        }
        uint64_t bytes_len;
        if (!get_uvar(p, end, bytes_len) || bytes_len != expected || bytes_len > (uint64_t)(end - p)) return false;
        col.bytes = p;
        col.bytes_len = (size_t)bytes_len;
        p += (size_t)bytes_len;
    }

    std::vector<JsonInvSpan> irregular((size_t)irregular_count);
    for (size_t i = 0; i < irregular_count; ++i) {
        if (!read_bytespan(irregular[i])) return false;
    }
    if (p != end) return false;

    std::vector<int32_t> regular_map((size_t)item_count, -1);
    std::vector<int32_t> irregular_map((size_t)item_count, -1);
    for (size_t i = 0; i < irregular_count; ++i) irregular_map[irregular_indices[i]] = (int32_t)i;
    uint32_t next_regular = 0;
    for (size_t i = 0; i < item_count; ++i) {
        if (irregular_map[i] < 0) regular_map[i] = (int32_t)next_regular++;
    }
    if (next_regular != regular_count) return false;

    std::vector<std::vector<uint8_t>> regular_objects((size_t)regular_count);
    for (size_t r = 0; r < regular_count; ++r) {
        std::vector<uint8_t> obj;
        obj.reserve((size_t)skeleton_len + 64);
        size_t slot = 0;
        for (size_t i = 0; i < skeleton_len; ++i) {
            if (skeleton[i] != 0) {
                obj.push_back(skeleton[i]);
                continue;
            }
            if (slot >= slots) return false;
            const Column &col = columns[slot++];
            const uint32_t stored_len = col.lengths[r];
            const uint32_t before = col.offsets[r];
            if ((uint64_t)before + stored_len > col.bytes_len) return false;
            const uint8_t *bytes = col.bytes + before;
            const uint8_t type = col.types ? col.types[r] : col.constant_type;
            if (!type) {
                obj.insert(obj.end(), bytes, bytes + stored_len);
            } else {
                const bool urlsafe = type >= 3;
                const bool padded = (type == 1 || type == 4);
                std::vector<uint8_t> enc = b64_encode_v2(bytes, stored_len, 0, 0, urlsafe, padded);
                obj.push_back('"');
                obj.insert(obj.end(), enc.begin(), enc.end());
                obj.push_back('"');
            }
        }
        if (slot != slots) return false;
        regular_objects[r] = std::move(obj);
    }

    out.clear();
    out.reserve((size_t)original_len);
    auto append_invspan = [&](const JsonInvSpan &s) -> bool {
        if (s.off > n || s.len > n - s.off) return false;
        out.insert(out.end(), d + s.off, d + s.off + s.len);
        return true;
    };
    if (kind == 1) {
        if (!append_invspan(leading)) return false;
        out.push_back('[');
        if (!append_invspan(after_open)) return false;
        for (size_t i = 0; i < item_count; ++i) {
            if (irregular_map[i] >= 0) {
                if (!append_invspan(irregular[(size_t)irregular_map[i]])) return false;
            } else {
                const std::vector<uint8_t> &obj = regular_objects[(size_t)regular_map[i]];
                out.insert(out.end(), obj.begin(), obj.end());
            }
            if (i + 1 < item_count && !append_invspan(separators[i])) return false;
        }
        if (!append_invspan(close_ws)) return false;
        out.push_back(']');
        if (!append_invspan(trailing)) return false;
    } else {
        for (size_t i = 0; i < item_count; ++i) {
            if (irregular_map[i] >= 0) {
                if (!append_invspan(irregular[(size_t)irregular_map[i]])) return false;
            } else {
                const std::vector<uint8_t> &obj = regular_objects[(size_t)regular_map[i]];
                out.insert(out.end(), obj.begin(), obj.end());
            }
            if (!append_invspan(terminators[i])) return false;
        }
    }
    return out.size() == original_len;
}

struct MediaItem {
    uint64_t kind = 0;
    WavRec wav;
    RgbRec rgb;
    AudioV3Rec audio;
    RawImage2Rec raw2;
};

inline void media_item_range(const MediaItem &it, uint64_t &start, uint64_t &len) {
    if (it.kind == 1) {
        start = it.audio.start;
        len = it.audio.len;
    } else if (it.kind == 2) {
        start = it.raw2.start;
        len = it.raw2.len;
    } else if (it.kind == 3) {
        start = it.wav.start;
        len = it.wav.len;
    } else {
        start = it.rgb.start;
        len = it.rgb.len;
    }
}

inline std::vector<MediaItem> scan_media_items(const uint8_t *d, size_t n) {
    std::vector<MediaItem> items;
    for (size_t pos = 0; pos + 12 <= n; ++pos) {
        if (d[pos] == 'R' && d[pos + 1] == 'I' && d[pos + 2] == 'F' && d[pos + 3] == 'F') {
            AudioV3Rec a;
            if (parse_audio_v3_wav_at(d, n, pos, a)) {
                MediaItem it;
                it.kind = 1;
                it.audio = a;
                items.push_back(it);
            }
        }
        if (d[pos] == 'F' && d[pos + 1] == 'O' && d[pos + 2] == 'R' && d[pos + 3] == 'M') {
            AudioV3Rec a;
            if (parse_audio_v3_aiff_at(d, n, pos, a)) {
                MediaItem it;
                it.kind = 1;
                it.audio = a;
                items.push_back(it);
            }
        }
        if (d[pos] == 'B' && d[pos + 1] == 'M') {
            RawImage2Rec r;
            if (parse_bmp_image2_at(d, n, pos, r)) {
                MediaItem it;
                it.kind = 2;
                it.raw2 = r;
                items.push_back(it);
            }
        }
        if ((d[pos] == 'I' && d[pos + 1] == 'I' && d[pos + 2] == 42 && d[pos + 3] == 0) ||
            (d[pos] == 'M' && d[pos + 1] == 'M' && d[pos + 2] == 0 && d[pos + 3] == 42)) {
            RawImage2Rec r;
            if (parse_tiff_image2_at(d, n, pos, r)) {
                MediaItem it;
                it.kind = 2;
                it.raw2 = r;
                items.push_back(it);
            }
        }
    }
    std::sort(items.begin(), items.end(), [](const MediaItem &a, const MediaItem &b) {
        uint64_t as = 0, al = 0, bs = 0, bl = 0;
        media_item_range(a, as, al);
        media_item_range(b, bs, bl);
        (void)al;
        (void)bl;
        return as < bs;
    });
    std::vector<MediaItem> clean;
    uint64_t end = 0;
    for (const MediaItem &it : items) {
        uint64_t s = 0, l = 0;
        media_item_range(it, s, l);
        if (s >= end && add_leq(s, l, n)) {
            clean.push_back(it);
            end = s + l;
        }
    }
    return clean;
}


struct ContainerByteRange {
    uint64_t start = 0;
    uint64_t len = 0;
};

inline bool valid_pdf_container(const uint8_t *d, size_t n) {
    if (!d || n < 4096 || std::memcmp(d, "%PDF-", 5) != 0) return false;
    if (n < 10 || d[5] < '0' || d[5] > '9' || d[6] != '.' || d[7] < '0' || d[7] > '9') return false;
    const size_t tail = n > 2048 ? n - 2048 : 0;
    for (size_t i = tail; i + 5 <= n; ++i) {
        if (std::memcmp(d + i, "%%EOF", 5) == 0) return true;
    }
    return false;
}


inline bool pdf_word_byte(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
}

inline bool pdf_range_has_token(const uint8_t *d, size_t begin, size_t end, const char *token, size_t token_len) {
    if (begin > end || end - begin < token_len) return false;
    for (size_t i = begin; i + token_len <= end; ++i) {
        if (std::memcmp(d + i, token, token_len) == 0) return true;
    }
    return false;
}

inline bool pdf_parse_direct_length(const uint8_t *d, size_t begin, size_t end, uint64_t &length) {
    static constexpr char token[] = "/Length";
    const size_t token_len = 7;
    if (end - begin < token_len) return false;
    size_t pos = end;
    for (size_t i = begin; i + token_len <= end; ++i) {
        if (std::memcmp(d + i, token, token_len) == 0 &&
            (i + token_len == end || !pdf_word_byte(d[i + token_len]))) {
            pos = i + token_len;
            break;
        }
    }
    if (pos == end) return false;
    while (pos < end && (d[pos] == ' ' || d[pos] == '\t' || d[pos] == '\r' || d[pos] == '\n' || d[pos] == '\f' || d[pos] == 0)) ++pos;
    if (pos >= end || d[pos] < '0' || d[pos] > '9') return false;
    uint64_t v = 0;
    while (pos < end && d[pos] >= '0' && d[pos] <= '9') {
        const unsigned digit = (unsigned)(d[pos] - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - digit) / 10) return false;
        v = v * 10 + digit;
        ++pos;
    }
    length = v;
    return true;
}

inline bool pdf_collect_embed_scan_regions(const uint8_t *d, size_t n,
                                           std::vector<ContainerByteRange> &regions,
                                           size_t &flate_excluded) {
    regions.clear();
    flate_excluded = 0;
    size_t pos = 0;
    size_t candidates = 0;
    static constexpr char stream_token[] = "stream";
    while (pos + 6 <= n) {
        size_t sp = n;
        for (size_t i = pos; i + 6 <= n; ++i) {
            if (std::memcmp(d + i, stream_token, 6) == 0 &&
                (i == 0 || !pdf_word_byte(d[i - 1]))) {
                sp = i;
                break;
            }
        }
        if (sp == n) break;
        pos = sp + 6;
        if (++candidates > 1024) {
            regions.clear();
            return false;
        }
        size_t data_start = pos;
        if (data_start < n && d[data_start] == '\r') {
            ++data_start;
            if (data_start < n && d[data_start] == '\n') ++data_start;
        } else if (data_start < n && d[data_start] == '\n') {
            ++data_start;
        } else {
            continue;
        }

        size_t objpos = sp;
        bool have_obj = false;
        const size_t back = sp > 8192 ? sp - 8192 : 0;
        for (size_t i = sp; i-- > back;) {
            if (i + 3 <= sp && std::memcmp(d + i, "obj", 3) == 0 &&
                (i == 0 || !pdf_word_byte(d[i - 1])) &&
                (i + 3 >= n || !pdf_word_byte(d[i + 3]))) {
                objpos = i + 3;
                have_obj = true;
                break;
            }
        }
        if (!have_obj) continue;
        uint64_t stream_len = 0;
        if (!pdf_parse_direct_length(d, objpos, sp, stream_len) ||
            stream_len > (uint64_t)(n - data_start)) continue;
        size_t after = data_start + (size_t)stream_len;
        size_t endpos = after;
        if (endpos + 9 <= n && std::memcmp(d + endpos, "endstream", 9) == 0) {
        } else {
            if (endpos < n && d[endpos] == '\r') {
                ++endpos;
                if (endpos < n && d[endpos] == '\n') ++endpos;
            } else if (endpos < n && d[endpos] == '\n') {
                ++endpos;
            }
            if (endpos + 9 > n || std::memcmp(d + endpos, "endstream", 9) != 0) continue;
        }
        const bool flate = pdf_range_has_token(d, objpos, sp, "/FlateDecode", 12);
        if (flate) {
            ++flate_excluded;
        } else if (stream_len) {
            regions.push_back({(uint64_t)data_start, stream_len});
            if (regions.size() > 1024) {
                regions.clear();
                return false;
            }
        }
        pos = endpos + 9;
    }
    return true;
}

inline bool tar_octal_field(const uint8_t *p, size_t len, uint64_t &v) {
    size_t i = 0;
    while (i < len && p[i] == ' ') ++i;
    v = 0;
    size_t digits = 0;
    for (; i < len; ++i) {
        const uint8_t c = p[i];
        if (c >= '0' && c <= '7') {
            if (v > (std::numeric_limits<uint64_t>::max() - 7) / 8) return false;
            v = v * 8 + (unsigned)(c - '0');
            ++digits;
        } else if (c == 0 || c == ' ') {
            break;
        } else {
            return false;
        }
    }
    if (!digits) return false;
    for (; i < len; ++i) {
        if (p[i] != 0 && p[i] != ' ') return false;
    }
    return true;
}

inline bool tar_block_zero(const uint8_t *p) {
    for (size_t i = 0; i < 512; ++i) {
        if (p[i]) return false;
    }
    return true;
}

inline bool valid_tar_container(const uint8_t *d, size_t n, std::vector<ContainerByteRange> &file_regions) {
    file_regions.clear();
    if (!d || n < 1024 || (n & 511) != 0) return false;
    size_t pos = 0;
    size_t entries = 0;
    bool end_seen = false;
    while (pos + 512 <= n) {
        const uint8_t *h = d + pos;
        if (tar_block_zero(h)) {
            size_t zero_blocks = 0;
            size_t z = pos;
            while (z + 512 <= n && tar_block_zero(d + z)) {
                ++zero_blocks;
                z += 512;
            }
            if (z != n || zero_blocks < 2) return false;
            end_seen = true;
            break;
        }
        if (++entries > 4096) return false;
        if (std::memcmp(h + 257, "ustar\0", 6) != 0 && std::memcmp(h + 257, "ustar  ", 8) != 0) return false;
        uint64_t stored_sum = 0, size = 0;
        if (!tar_octal_field(h + 148, 8, stored_sum) || !tar_octal_field(h + 124, 12, size)) return false;
        uint64_t actual_sum = 0;
        for (size_t i = 0; i < 512; ++i) actual_sum += (i >= 148 && i < 156) ? (uint64_t)' ' : (uint64_t)h[i];
        if (stored_sum != actual_sum || h[0] == 0) return false;
        if (size > (uint64_t)std::numeric_limits<size_t>::max()) return false;
        const size_t file_size = (size_t)size;
        if (file_size > n - pos - 512) return false;
        const size_t data_start = pos + 512;
        const size_t rounded = (file_size + 511) & ~(size_t)511;
        if (rounded > n - data_start) return false;
        const uint8_t type = h[156];
        if ((type == 0 || type == '0' || type == '7') && file_size) {
            file_regions.push_back({(uint64_t)data_start, (uint64_t)file_size});
            if (file_regions.size() > 4096) return false;
        }
        pos = data_start + rounded;
    }
    return end_seen && entries != 0;
}

inline bool validated_embed_container(const uint8_t *d, size_t n, uint8_t &kind,
                                      std::vector<ContainerByteRange> &regions) {
    regions.clear();
    if (valid_pdf_container(d, n)) {
        kind = 1;
        size_t flate_excluded = 0;
        if (!pdf_collect_embed_scan_regions(d, n, regions, flate_excluded)) regions.clear();
        return true;
    }
    if (valid_tar_container(d, n, regions)) {
        kind = 2;
        return true;
    }
    kind = 0;
    return false;
}

struct EmbedJpegRec {
    uint64_t start = 0;
    uint64_t len = 0;
    uint64_t outlen = 0;
};

inline bool jpeg_decompress_expected(const uint8_t *data, size_t size, uint64_t expected_len,
                                     std::vector<uint8_t> &out) {
    if (!data || size < 16 || expected_len > std::numeric_limits<size_t>::max()) return false;
    if (std::memcmp(data, "PJG1", 4) != 0 && std::memcmp(data, "PJG2", 4) != 0) return false;
    const uint8_t *p = data + 8;
    const uint8_t *end = data + size;
    uint64_t original_len = 0;
    if (!get_uvar(p, end, original_len) || original_len != expected_len) return false;
    return pipr_jpeg::decompress(data, size, out);
}

inline bool embedded_jpeg_forward(std::vector<uint8_t> &data, std::vector<uint8_t> &payload, Stats *stats) {
    payload.clear();
    uint8_t container_kind = 0;
    std::vector<ContainerByteRange> regions;
    if (!validated_embed_container(data.data(), data.size(), container_kind, regions)) return false;

    struct AcceptedSpan {
        EmbedJpegRec rec;
        std::vector<uint8_t> packed;
    };
    std::vector<AcceptedSpan> accepted;
    size_t candidates = 0;
    bool stop = false;
    for (const ContainerByteRange &zone : regions) {
        if (stop || accepted.size() >= 256) break;
        if (!add_leq(zone.start, zone.len, data.size())) return false;
        size_t pos = (size_t)zone.start;
        const size_t end = (size_t)(zone.start + zone.len);
        while (pos + 4 <= end && accepted.size() < 256) {
            if (data[pos] == 0xff && data[pos + 1] == 0xd8 && data[pos + 2] == 0xff) {
                if (++candidates > 1024) {
                    stop = true;
                    break;
                }
                std::vector<uint8_t> packed;
                size_t consumed = 0;
                if (pipr_jpeg::compress(data.data() + pos, end - pos, packed, consumed) &&
                    consumed >= 4096 && consumed <= end - pos) {
                    if (!packed.empty() && packed.size() + 24 < consumed &&
                        (uint64_t)consumed <= (uint64_t)packed.size() * 16) {
                        std::vector<uint8_t> verify;
                        if (jpeg_decompress_expected(packed.data(), packed.size(), consumed, verify) &&
                            verify.size() == consumed &&
                            std::memcmp(verify.data(), data.data() + pos, consumed) == 0) {
                            AcceptedSpan a;
                            a.rec = {(uint64_t)pos, (uint64_t)consumed, (uint64_t)packed.size()};
                            a.packed = std::move(packed);
                            accepted.push_back(std::move(a));
                        }
                    }
                    pos += consumed;
                    continue;
                }
            }
            ++pos;
        }
    }
    if (accepted.empty()) return false;

    uint64_t sum_original = 0;
    uint64_t sum_packed = 0;
    uint64_t prev_end = 0;
    for (const AcceptedSpan &a : accepted) {
        if (a.rec.start < prev_end || !add_leq(a.rec.start, a.rec.len, data.size()) ||
            sum_original > data.size() - a.rec.len ||
            sum_packed > std::numeric_limits<uint64_t>::max() - a.rec.outlen) return false;
        prev_end = a.rec.start + a.rec.len;
        sum_original += a.rec.len;
        sum_packed += a.rec.outlen;
    }

    put_uvar(payload, accepted.size());
    put_uvar(payload, data.size());
    put_uvar(payload, container_kind);
    for (const AcceptedSpan &a : accepted) {
        put_uvar(payload, a.rec.start);
        put_uvar(payload, a.rec.len);
        put_uvar(payload, a.rec.outlen);
    }
    for (const AcceptedSpan &a : accepted) payload.insert(payload.end(), a.packed.begin(), a.packed.end());

    std::vector<uint8_t> stripped;
    stripped.reserve(data.size() - (size_t)sum_original);
    size_t cursor = 0;
    for (const AcceptedSpan &a : accepted) {
        if (a.rec.start < cursor) return false;
        stripped.insert(stripped.end(), data.begin() + (ptrdiff_t)cursor, data.begin() + (ptrdiff_t)a.rec.start);
        cursor = (size_t)(a.rec.start + a.rec.len);
        if (stats) {
            ++stats->embedded_jpeg_items;
            stats->embedded_jpeg_bytes += (size_t)a.rec.len;
        }
    }
    stripped.insert(stripped.end(), data.begin() + (ptrdiff_t)cursor, data.end());
    data = std::move(stripped);
    return true;
}

inline bool expand_embedded_jpeg_inverse(const std::vector<uint8_t> &cur, const uint8_t *payload,
                                         size_t payload_len, std::vector<uint8_t> &out) {
    if (!payload || !payload_len) return false;
    const uint8_t *p = payload;
    const uint8_t *end = payload + payload_len;
    uint64_t count = 0, pre_size = 0, container_kind = 0;
    if (!get_uvar(p, end, count) || !get_uvar(p, end, pre_size) || !get_uvar(p, end, container_kind) ||
        !count || count > 256 || (container_kind != 1 && container_kind != 2) ||
        pre_size > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    std::vector<EmbedJpegRec> recs((size_t)count);
    uint64_t prev_end = 0;
    uint64_t sum_original = 0;
    uint64_t sum_packed = 0;
    for (uint64_t i = 0; i < count; ++i) {
        EmbedJpegRec &r = recs[(size_t)i];
        if (!get_uvar(p, end, r.start) || !get_uvar(p, end, r.len) || !get_uvar(p, end, r.outlen) ||
            r.len < 4096 || !r.outlen || r.outlen >= r.len - 24 ||
            r.outlen > std::numeric_limits<uint64_t>::max() / 16 || r.len > r.outlen * 16 ||
            r.start < prev_end || !add_leq(r.start, r.len, pre_size)) return false;
        prev_end = r.start + r.len;
        if (sum_original > pre_size - r.len || sum_packed > std::numeric_limits<uint64_t>::max() - r.outlen) return false;
        sum_original += r.len;
        sum_packed += r.outlen;
    }
    if (sum_original > pre_size || pre_size - sum_original != cur.size() ||
        sum_packed != (uint64_t)(end - p)) return false;

    out.clear();
    out.reserve((size_t)pre_size);
    size_t gap_pos = 0;
    size_t packed_pos = (size_t)(p - payload);
    uint64_t logical = 0;
    for (const EmbedJpegRec &r : recs) {
        if (r.start < logical) return false;
        const uint64_t gap64 = r.start - logical;
        if (gap64 > cur.size() - gap_pos) return false;
        const size_t gap = (size_t)gap64;
        out.insert(out.end(), cur.begin() + (ptrdiff_t)gap_pos, cur.begin() + (ptrdiff_t)(gap_pos + gap));
        gap_pos += gap;
        if (r.outlen > payload_len - packed_pos) return false;
        std::vector<uint8_t> jpeg;
        if (!jpeg_decompress_expected(payload + packed_pos, (size_t)r.outlen, r.len, jpeg) ||
            jpeg.size() != r.len) return false;
        out.insert(out.end(), jpeg.begin(), jpeg.end());
        packed_pos += (size_t)r.outlen;
        logical = r.start + r.len;
    }
    if (logical > pre_size) return false;
    const uint64_t tail64 = pre_size - logical;
    if (tail64 != cur.size() - gap_pos) return false;
    out.insert(out.end(), cur.begin() + (ptrdiff_t)gap_pos, cur.end());
    return packed_pos == payload_len && out.size() == pre_size;
}

struct JpegRec {
    uint64_t start = 0;
    uint64_t len = 0;
    uint64_t outlen = 0;
};

inline bool expand_jpeg_inverse(const std::vector<uint8_t> &cur, const uint8_t *payload,
                                size_t payload_len, std::vector<uint8_t> &out) {
    const uint8_t *p = payload;
    const uint8_t *end = payload + payload_len;
    uint64_t count = 0, pre_size = 0;
    if (!get_uvar(p, end, count) || !get_uvar(p, end, pre_size) || !count || count > 100000 ||
        pre_size > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    std::vector<JpegRec> recs((size_t)count);
    uint64_t prev_end = 0;
    for (uint64_t i = 0; i < count; ++i) {
        JpegRec &r = recs[(size_t)i];
        if (!get_uvar(p, end, r.start) || !get_uvar(p, end, r.len) || !get_uvar(p, end, r.outlen) ||
            !r.len || !r.outlen || r.start < prev_end || !add_leq(r.start, r.len, pre_size)) return false;
        prev_end = r.start + r.len;
    }
    if (p != end) return false;
    out.clear();
    out.reserve((size_t)pre_size);
    size_t ip = 0;
    uint64_t logical = 0;
    for (const JpegRec &r : recs) {
        if (r.start < logical || r.start - logical > cur.size() - ip) return false;
        const size_t gap = (size_t)(r.start - logical);
        out.insert(out.end(), cur.begin() + (ptrdiff_t)ip, cur.begin() + (ptrdiff_t)(ip + gap));
        ip += gap;
        if (r.outlen > cur.size() - ip) return false;
        std::vector<uint8_t> jpeg;
        if (!pipr_jpeg::decompress(cur.data() + ip, (size_t)r.outlen, jpeg) || jpeg.size() != r.len) return false;
        out.insert(out.end(), jpeg.begin(), jpeg.end());
        ip += (size_t)r.outlen;
        logical = r.start + r.len;
    }
    if (logical > pre_size || pre_size - logical != cur.size() - ip) return false;
    out.insert(out.end(), cur.begin() + (ptrdiff_t)ip, cur.end());
    return out.size() == pre_size;
}

inline std::vector<uint8_t> make_envelope(uint64_t original_size,
                                          const std::vector<std::pair<uint64_t, std::vector<uint8_t>>> &ops) {
    std::vector<uint8_t> meta;
    meta.push_back('P');
    meta.push_back('F');
    meta.push_back('I');
    meta.push_back('L');
    put_uvar(meta, META_VERSION);
    put_uvar(meta, original_size);
    put_uvar(meta, ops.size());
    for (const auto &op : ops) {
        put_uvar(meta, op.first);
        put_uvar(meta, op.second.size());
        meta.insert(meta.end(), op.second.begin(), op.second.end());
    }
    return meta;
}

inline bool invert(const uint8_t *data, size_t size, const uint8_t *meta, size_t meta_size,
                   std::vector<uint8_t> &out) {
    if (!data && size) return false;
    if (!meta || meta_size == 0) {
        out.clear();
        if (size) out.assign(data, data + size);
        return true;
    }
    if (meta_size < 7 || meta[0] != 'P' || meta[1] != 'F' || meta[2] != 'I' || meta[3] != 'L') return false;
    const uint8_t *p = meta + 4;
    const uint8_t *end = meta + meta_size;
    uint64_t version, original_size, opcount;
    if (!get_uvar(p, end, version) || version != META_VERSION || !get_uvar(p, end, original_size) ||
        !get_uvar(p, end, opcount) || opcount > 1024) return false;
    struct OpRef {
        uint64_t type;
        const uint8_t *payload;
        size_t len;
    };
    std::vector<OpRef> ops;
    for (uint64_t i = 0; i < opcount; ++i) {
        uint64_t type, len;
        if (!get_uvar(p, end, type) || !get_uvar(p, end, len) || len > (uint64_t)(end - p)) return false;
        ops.push_back({type, p, (size_t)len});
        p += len;
    }
    if (p != end) return false;
    std::vector<uint8_t> cur;
    if (size) cur.assign(data, data + size);
    for (size_t oi = ops.size(); oi-- > 0;) {
        const OpRef &op = ops[oi];
        const uint8_t *q = op.payload;
        const uint8_t *qe = op.payload + op.len;
        if (op.type == OP_EXEC) {
            uint64_t count;
            if (!get_uvar(q, qe, count) || count > 100000) return false;
            for (uint64_t i = 0; i < count; ++i) {
                ExecRangeRec r;
                if (!get_uvar(q, qe, r.start) || !get_uvar(q, qe, r.len) ||
                    !get_uvar(q, qe, r.arch) || !get_uvar(q, qe, r.flags)) return false;
                if (!add_leq(r.start, r.len, cur.size())) return false;
                uint8_t *base = cur.data() + r.start;
                if (r.arch == ARCH_X86) {
                    x86_bcjl(base, (size_t)r.len, (uint32_t)r.start, true);
                } else if (r.arch == ARCH_ARM64) {
                    arm64_branch_filter(base, (size_t)r.len, r.start, true, (r.flags & 1) != 0);
                } else return false;
            }
            if (q != qe) return false;
        } else if (op.type == OP_WAV) {
            uint64_t count;
            if (!get_uvar(q, qe, count) || count > 100000) return false;
            for (uint64_t i = 0; i < count; ++i) {
                WavRec r;
                if (!get_uvar(q, qe, r.start) || !get_uvar(q, qe, r.len) ||
                    !get_uvar(q, qe, r.channels) || !get_uvar(q, qe, r.bits) ||
                    !get_uvar(q, qe, r.mode)) return false;
                if (!add_leq(r.start, r.len, cur.size())) return false;
                std::vector<uint8_t> tmp;
                if (!wav_inverse_core(cur.data() + r.start, (size_t)r.len, (unsigned)r.channels,
                                      (unsigned)r.bits, (unsigned)r.mode, tmp) || tmp.size() != r.len) return false;
                std::memcpy(cur.data() + r.start, tmp.data(), tmp.size());
            }
            if (q != qe) return false;
        } else if (op.type == OP_WAV2) {
            uint64_t count;
            if (!get_uvar(q, qe, count) || count > 100000) return false;
            for (uint64_t i = 0; i < count; ++i) {
                Wav2Rec r;
                if (!wav2_parse_record(q, qe, r)) return false;
                if (!add_leq(r.start, r.len, cur.size())) return false;
                std::vector<uint8_t> tmp;
                if (!wav2_inverse_core(cur.data() + r.start, (size_t)r.len, (unsigned)r.channels,
                                       (unsigned)r.bits, r.blocks, tmp) || tmp.size() != r.len) return false;
                std::memcpy(cur.data() + r.start, tmp.data(), tmp.size());
            }
            if (q != qe) return false;
        } else if (op.type == OP_AUDIO_V3) {
            uint64_t count;
            if (!get_uvar(q, qe, count) || !count || count > 4096) return false;
            std::vector<AudioV3Rec> recs((size_t)count);
            uint64_t prev_end = 0;
            for (uint64_t i = 0; i < count; ++i) {
                AudioV3Rec &r = recs[(size_t)i];
                if (!audio_v3_parse_record(q, qe, r, cur.size()) ||
                    r.start < prev_end || !add_leq(r.start, r.len, cur.size())) return false;
                prev_end = r.start + r.len;
            }
            if (q != qe) return false;
            for (const AudioV3Rec &r : recs) {
                std::vector<uint8_t> tmp;
                if (!audio_v3_inverse_core(cur.data() + r.start, (size_t)r.len, (unsigned)r.channels,
                                           (unsigned)r.bits, (unsigned)r.endian, r.blocks, tmp) ||
                    tmp.size() != r.len) return false;
                std::memcpy(cur.data() + r.start, tmp.data(), tmp.size());
            }
        } else if (op.type == OP_RGB) {
            uint64_t count;
            if (!get_uvar(q, qe, count) || count > 100000) return false;
            for (uint64_t i = 0; i < count; ++i) {
                RgbRec r;
                if (!get_uvar(q, qe, r.start) || !get_uvar(q, qe, r.len) ||
                    !get_uvar(q, qe, r.width) || !get_uvar(q, qe, r.height) ||
                    !get_uvar(q, qe, r.stride) || !get_uvar(q, qe, r.mode)) return false;
                if (!add_leq(r.start, r.len, cur.size())) return false;
                std::vector<uint8_t> tmp;
                if (!rgb_inverse_core(cur.data() + r.start, (size_t)r.len, (size_t)r.width,
                                      (size_t)r.height, (size_t)r.stride, (unsigned)r.mode, tmp) ||
                    tmp.size() != r.len) return false;
                std::memcpy(cur.data() + r.start, tmp.data(), tmp.size());
            }
            if (q != qe) return false;
        } else if (op.type == OP_JSON) {
            if (op.len != 0) return false;
            std::vector<uint8_t> expanded;
            if (!json_inverse(cur.data(), cur.size(), expanded)) return false;
            cur.swap(expanded);
        } else if (op.type == OP_CSV) {
            if (op.len != 0) return false;
            std::vector<uint8_t> expanded;
            if (!csv_inverse(cur.data(), cur.size(), expanded)) return false;
            cur.swap(expanded);
        } else if (op.type == OP_JPEG) {
            std::vector<uint8_t> expanded;
            if (!expand_jpeg_inverse(cur, op.payload, op.len, expanded)) return false;
            cur.swap(expanded);
        } else if (op.type == OP_EMBED_JPEG) {
            std::vector<uint8_t> expanded;
            if (!expand_embedded_jpeg_inverse(cur, op.payload, op.len, expanded)) return false;
            cur.swap(expanded);
        } else if (op.type == OP_EMBED_FLATE) {
            if (op.len != 0) return false;
            pipr_pdf_flate::RewrapResult rw = pipr_pdf_flate::rewrap_pdf(cur);
            if (!rw.ok) return false;
            cur.swap(rw.data);
        } else if (op.type == OP_RAW_IMAGE) {
            uint64_t count;
            if (!get_uvar(q, qe, count) || !count || count > 16) return false;
            std::vector<RawImageRec> recs((size_t)count);
            uint64_t prev_end = 0;
            for (uint64_t i = 0; i < count; ++i) {
                RawImageRec &r = recs[(size_t)i];
                if (!get_uvar(q, qe, r.start) || !get_uvar(q, qe, r.len) ||
                    !get_uvar(q, qe, r.width) || !get_uvar(q, qe, r.height) ||
                    !get_uvar(q, qe, r.channels) || !get_uvar(q, qe, r.bits) ||
                    !get_uvar(q, qe, r.format) || !get_uvar(q, qe, r.mode) ||
                    r.width > std::numeric_limits<size_t>::max() || r.height > std::numeric_limits<size_t>::max() ||
                    r.channels > std::numeric_limits<size_t>::max() || r.bits > std::numeric_limits<unsigned>::max() ||
                    !raw_image_geometry_valid(r.width, r.height, r.channels, r.bits, r.format, r.len) ||
                    r.start < prev_end || !add_leq(r.start, r.len, cur.size())) return false;
                prev_end = r.start + r.len;
            }
            if (q != qe) return false;
            for (const RawImageRec &r : recs) {
                std::vector<uint8_t> tmp;
                if (!raw_image_inverse_core(cur.data() + r.start, (size_t)r.len, (size_t)r.width,
                                            (size_t)r.height, (size_t)r.channels, (unsigned)r.bits,
                                            r.format, r.mode, tmp) || tmp.size() != r.len) return false;
                std::memcpy(cur.data() + r.start, tmp.data(), tmp.size());
            }
        } else if (op.type == OP_RAW_IMAGE2) {
            uint64_t count;
            if (!get_uvar(q, qe, count) || !count || count > 256) return false;
            std::vector<RawImage2Rec> recs((size_t)count);
            uint64_t prev_end = 0;
            for (uint64_t i = 0; i < count; ++i) {
                RawImage2Rec &r = recs[(size_t)i];
                if (!get_uvar(q, qe, r.start) || !get_uvar(q, qe, r.len) ||
                    !get_uvar(q, qe, r.width) || !get_uvar(q, qe, r.height) ||
                    !get_uvar(q, qe, r.channels) || !get_uvar(q, qe, r.bits) ||
                    !get_uvar(q, qe, r.format) || !get_uvar(q, qe, r.mode) ||
                    !get_uvar(q, qe, r.stride) || !get_uvar(q, qe, r.flags) || r.flags > 3 ||
                    !raw_image2_layout_valid(r.width, r.height, r.channels, r.bits, r.format,
                                             r.mode, r.stride, r.len) ||
                    r.start < prev_end || !add_leq(r.start, r.len, cur.size())) return false;
                prev_end = r.start + r.len;
            }
            if (q != qe) return false;
            for (const RawImage2Rec &r : recs) {
                std::vector<uint8_t> tmp;
                if (!raw_image2_inverse_core(cur.data() + r.start, (size_t)r.len, r, tmp) ||
                    tmp.size() != r.len) return false;
                std::memcpy(cur.data() + r.start, tmp.data(), tmp.size());
            }
        } else if (op.type == OP_GIF) {
            std::vector<uint8_t> expanded;
            if (!gif_filter_inverse_core(cur.data(), cur.size(), op.payload, op.len, expanded)) return false;
            cur.swap(expanded);
        } else if (op.type == OP_HEX) {
            std::vector<uint8_t> expanded;
            if (!expand_hex_inverse(cur, op.payload, op.len, expanded)) return false;
            cur.swap(expanded);
        } else if (op.type == OP_B64V2) {
            std::vector<uint8_t> expanded;
            if (!expand_base64_inverse_v2(cur, op.payload, op.len, expanded)) return false;
            cur.swap(expanded);
        } else if (op.type == OP_BASE64) {
            std::vector<uint8_t> expanded;
            if (!expand_base64_inverse(cur, op.payload, op.len, original_size, expanded)) return false;
            cur.swap(expanded);
        } else return false;
    }
    if (cur.size() != original_size) return false;
    out.swap(cur);
    return true;
}

inline ApplyResult apply(const uint8_t *data, size_t size, const Options &options = Options()) {
    ApplyResult result;
    if (!data && size) return result;
    if (size) result.data.assign(data, data + size);
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> ops;
    bool skip_generic_jpeg_container = false;
    bool gif_whole_file = false;

    if (options.enable_media && result.data.size() >= 14 && pipr_gif::is_gif(result.data.data(), result.data.size())) {
        std::vector<uint8_t> transformed;
        std::vector<uint8_t> payload;
        if (gif_filter_forward_verified(result.data.data(), result.data.size(), transformed, payload)) {
            uint64_t version = 0, original_size = 0, skeleton_size = 0, pixel_size = 0, image_count = 0, crc = 0;
            const uint8_t *qp = payload.data();
            const uint8_t *qe = payload.data() + payload.size();
            if (get_uvar(qp, qe, version) && get_uvar(qp, qe, original_size) &&
                get_uvar(qp, qe, skeleton_size) && get_uvar(qp, qe, pixel_size) &&
                get_uvar(qp, qe, image_count) && get_uvar(qp, qe, crc) && version == 1) {
                result.stats.gif_items = 1;
                result.stats.gif_bytes = size;
                result.stats.gif_images = (size_t)image_count;
                result.stats.gif_pixels = (size_t)pixel_size;
                result.stats.media_items += 1;
                result.stats.media_bytes += size;
            }
            result.data = std::move(transformed);
            ops.push_back({OP_GIF, std::move(payload)});
            gif_whole_file = true;
        }
    }

    if (ops.empty() && options.enable_media && result.data.size() >= 4096) {
        std::vector<uint8_t> payload;
        if (embedded_jpeg_forward(result.data, payload, &result.stats)) {
            ops.push_back({OP_EMBED_JPEG, std::move(payload)});
        } else {
            uint8_t container_kind = 0;
            std::vector<ContainerByteRange> regions;
            skip_generic_jpeg_container = validated_embed_container(result.data.data(), result.data.size(),
                                                                    container_kind, regions);
        }
    }

    if (ops.empty() && options.enable_media && result.data.size() >= 64 &&
        result.data[0] == '%' && result.data[1] == 'P' && result.data[2] == 'D' &&
        result.data[3] == 'F' && result.data[4] == '-') {
        pipr_pdf_flate::UnwrapResult uw = pipr_pdf_flate::unwrap_pdf(result.data);
        if (uw.ok && uw.stats.stream_count > 0) {
            result.data.swap(uw.data);
            ops.push_back({OP_EMBED_FLATE, {}});
        }
    }

    if (ops.empty() && options.enable_media && result.data.size() >= 32) {
        RawImageRec raw;
        if (raw_image_forward_file(result.data, raw)) {
            std::vector<uint8_t> payload;
            put_uvar(payload, 1);
            put_uvar(payload, raw.start);
            put_uvar(payload, raw.len);
            put_uvar(payload, raw.width);
            put_uvar(payload, raw.height);
            put_uvar(payload, raw.channels);
            put_uvar(payload, raw.bits);
            put_uvar(payload, raw.format);
            put_uvar(payload, raw.mode);
            ++result.stats.raw_image_items;
            result.stats.raw_image_bytes += (size_t)raw.len;
            ops.push_back({OP_RAW_IMAGE, std::move(payload)});
        }
    }

    if (ops.empty() && options.enable_json && size >= 512) {
        std::vector<uint8_t> json;
        if (json_forward(result.data.data(), result.data.size(), json,
                         options.min_base64_chars, &result.stats)) {
            result.data = std::move(json);
            ops.push_back({OP_JSON, {}});
        }
    }

    if (ops.empty() && options.enable_media && size >= 256) {
        std::vector<uint8_t> csv;
        if (csv_forward(result.data.data(), result.data.size(), csv)) {
            result.data = std::move(csv);
            std::vector<CsvRowInfo> rows;
            CsvDetect det;
            if (csv_parse_rows(data, size, rows) && csv_detect_layout(data, size, rows, det)) {
                result.stats.csv_rows = rows.size();
                result.stats.csv_columns = det.columns;
            }
            ops.push_back({OP_CSV, {}});
        }
    }

    if (!gif_whole_file && options.enable_hex && result.data.size() >= 256) {
        std::vector<HexSpanRec> spans;
        std::vector<uint8_t> masks;
        const uint64_t pre_size = result.data.size();
        if (transform_hex_forward(result.data, spans, masks, 256)) {
            std::vector<uint8_t> payload;
            put_uvar(payload, pre_size);
            put_uvar(payload, spans.size());
            uint64_t mask_sum = 0;
            for (const HexSpanRec &sp : spans) {
                put_uvar(payload, sp.start);
                put_uvar(payload, sp.encoded_len);
                put_uvar(payload, sp.decoded_len);
                put_uvar(payload, sp.mask_len);
                mask_sum += sp.mask_len;
                ++result.stats.hex_spans;
                result.stats.hex_encoded_bytes += sp.encoded_len;
                result.stats.hex_decoded_bytes += sp.decoded_len;
            }
            (void)mask_sum;
            payload.insert(payload.end(), masks.begin(), masks.end());
            ops.push_back({OP_HEX, std::move(payload)});
        }
    }

    if (!gif_whole_file && options.enable_base64 && result.data.size() >= options.min_base64_chars) {
        std::vector<B64V2SpanRec> spans;
        const uint64_t pre_size = result.data.size();
        if (transform_base64_forward_v2(result.data, spans, options.min_base64_chars)) {
            std::vector<uint8_t> payload;
            put_uvar(payload, pre_size);
            put_uvar(payload, spans.size());
            for (const B64V2SpanRec &s : spans) {
                put_uvar(payload, s.start);
                put_uvar(payload, s.encoded_len);
                put_uvar(payload, s.decoded_len);
                put_uvar(payload, s.width);
                put_uvar(payload, s.newline_style);
                put_uvar(payload, s.alphabet);
                put_uvar(payload, s.padded);
                ++result.stats.base64_spans;
                result.stats.base64_encoded_bytes += s.encoded_len;
                result.stats.base64_decoded_bytes += s.decoded_len;
            }
            ops.push_back({OP_B64V2, std::move(payload)});
        }
    }

    if (!gif_whole_file && options.enable_executable && result.data.size() >= 16) {
        const std::vector<ExecRangeRec> ranges = scan_executable_ranges(result.data.data(), result.data.size());
        std::vector<ExecRangeRec> used;
        for (ExecRangeRec r : ranges) {
            if (!add_leq(r.start, r.len, result.data.size())) continue;
            uint8_t *base = result.data.data() + r.start;
            size_t conversions = 0;
            if (r.arch == ARCH_X86) {
                conversions = x86_bcjl(base, (size_t)r.len, (uint32_t)r.start, false).converted;
                result.stats.x86_branch_conversions += conversions;
            } else if (r.arch == ARCH_ARM64) {
                const bool adrp = options.arm64_adrp;
                ArmCounts ac = arm64_branch_filter(base, (size_t)r.len, r.start, false, adrp);
                conversions = ac.branches + ac.adrp;
                result.stats.arm_branch_conversions += ac.branches;
                result.stats.adrp_conversions += ac.adrp;
                r.flags = adrp ? 1 : 0;
            } else continue;
            if (conversions >= 4) {
                used.push_back(r);
            } else {
                if (r.arch == ARCH_X86) x86_bcjl(base, (size_t)r.len, (uint32_t)r.start, true);
                else arm64_branch_filter(base, (size_t)r.len, r.start, true, (r.flags & 1) != 0);
            }
        }
        if (!used.empty()) {
            std::vector<uint8_t> payload;
            put_uvar(payload, used.size());
            for (const ExecRangeRec &r : used) {
                put_uvar(payload, r.start);
                put_uvar(payload, r.len);
                put_uvar(payload, r.arch);
                put_uvar(payload, r.flags);
                ++result.stats.executable_ranges;
                result.stats.executable_bytes += r.len;
            }
            ops.push_back({OP_EXEC, std::move(payload)});
        }
    }

    if (!gif_whole_file && options.enable_media && result.data.size() >= 32) {
        const std::vector<MediaItem> items = scan_media_items(result.data.data(), result.data.size());
        std::vector<AudioV3Rec> audios;
        std::vector<RawImage2Rec> raw2s;
        for (const MediaItem &it : items) {
            if (it.kind == 1) {
                AudioV3Rec r = it.audio;
                std::vector<uint8_t> tmp;
                if (audio_v3_forward_core_verified(result.data.data() + r.start, (size_t)r.len,
                                                   (unsigned)r.channels, (unsigned)r.bits,
                                                   (unsigned)r.endian, r.blocks, tmp) && tmp.size() == r.len) {
                    std::memcpy(result.data.data() + r.start, tmp.data(), tmp.size());
                    result.stats.wav2_blocks += r.blocks.size();
                    for (const AudioV3BlockParams &b : r.blocks) {
                        if (b.coding_mode) ++result.stats.audio3_rice_blocks;
                        if (b.ch[0].order >= 12 || b.ch[1].order >= 12) ++result.stats.wav2_lpc12_blocks;
                    }
                    audios.push_back(std::move(r));
                    ++result.stats.media_items;
                    result.stats.media_bytes += it.audio.len;
                }
            } else if (it.kind == 2) {
                RawImage2Rec r = it.raw2;
                r.mode = raw_choose_color_mode(result.data.data() + r.start, (size_t)r.len,
                                               (size_t)r.width, (size_t)r.height, (size_t)r.channels,
                                               r.format, (size_t)r.stride);
                std::vector<uint8_t> tmp;
                if (raw_image2_forward_verified(result.data.data() + r.start, (size_t)r.len, r, tmp) &&
                    tmp.size() == r.len) {
                    std::memcpy(result.data.data() + r.start, tmp.data(), tmp.size());
                    raw2s.push_back(r);
                    ++result.stats.media_items;
                    result.stats.media_bytes += r.len;
                    ++result.stats.raw_image_items;
                    result.stats.raw_image_bytes += (size_t)r.len;
                    ++result.stats.raw_image2_items;
                    result.stats.raw_image2_bytes += (size_t)r.len;
                }
            }
        }
        if (!audios.empty()) {
            std::vector<uint8_t> payload;
            put_uvar(payload, audios.size());
            for (const AudioV3Rec &r : audios) audio_v3_append_record(payload, r);
            ops.push_back({OP_AUDIO_V3, std::move(payload)});
        }
        if (!raw2s.empty()) {
            std::vector<uint8_t> payload;
            put_uvar(payload, raw2s.size());
            for (const RawImage2Rec &r : raw2s) {
                put_uvar(payload, r.start);
                put_uvar(payload, r.len);
                put_uvar(payload, r.width);
                put_uvar(payload, r.height);
                put_uvar(payload, r.channels);
                put_uvar(payload, r.bits);
                put_uvar(payload, r.format);
                put_uvar(payload, r.mode);
                put_uvar(payload, r.stride);
                put_uvar(payload, r.flags);
            }
            ops.push_back({OP_RAW_IMAGE2, std::move(payload)});
        }
    }

    if (options.enable_media && ops.empty() && !skip_generic_jpeg_container && result.data.size() >= 32) {
        const std::vector<uint8_t> &src = result.data;
        std::vector<uint8_t> replaced;
        std::vector<JpegRec> recs;
        size_t cursor = 0;
        size_t pos = 0;
        while (pos + 4 <= src.size()) {
            if (src[pos] == 0xff && src[pos + 1] == 0xd8 && src[pos + 2] == 0xff &&
                ((src[pos + 3] >= 0xe0 && src[pos + 3] <= 0xef) || src[pos + 3] == 0xdb ||
                 src[pos + 3] == 0xc4 || src[pos + 3] == 0xc0 || src[pos + 3] == 0xdd ||
                 src[pos + 3] == 0xfe)) {
                std::vector<uint8_t> packed;
                size_t consumed = 0;
                pipr_jpeg::Stats jst;
                if (pipr_jpeg::compress(src.data() + pos, src.size() - pos, packed, consumed, &jst) &&
                    consumed >= 256 && consumed < src.size() - pos + 1 && packed.size() + 32 < consumed) {
                    if (replaced.empty()) replaced.reserve(src.size());
                    replaced.insert(replaced.end(), src.begin() + (ptrdiff_t)cursor, src.begin() + (ptrdiff_t)pos);
                    replaced.insert(replaced.end(), packed.begin(), packed.end());
                    recs.push_back({pos, consumed, packed.size()});
                    result.stats.jpeg_items += 1;
                    result.stats.jpeg_bytes += consumed;
                    cursor = pos + consumed;
                    pos = cursor;
                    continue;
                }
            }
            ++pos;
        }
        if (!recs.empty()) {
            replaced.insert(replaced.end(), src.begin() + (ptrdiff_t)cursor, src.end());
            const uint64_t pre_size = result.data.size();
            result.data = std::move(replaced);
            std::vector<uint8_t> payload;
            put_uvar(payload, recs.size());
            put_uvar(payload, pre_size);
            for (const JpegRec &r : recs) {
                put_uvar(payload, r.start);
                put_uvar(payload, r.len);
                put_uvar(payload, r.outlen);
            }
            ops.push_back({OP_JPEG, std::move(payload)});
        }
    }

    if (ops.empty()) return result;
    result.metadata = make_envelope(size, ops);
    if (options.self_verify) {
        std::vector<uint8_t> roundtrip;
        if (!invert(result.data.data(), result.data.size(), result.metadata.data(), result.metadata.size(), roundtrip) ||
            roundtrip.size() != size || (size && std::memcmp(roundtrip.data(), data, size) != 0)) {
            result.data.clear();
            if (size) result.data.assign(data, data + size);
            result.metadata.clear();
            result.stats = Stats();
        }
    }
    return result;
}

inline ApplyResult apply(const std::vector<uint8_t> &input, const Options &options = Options()) {
    return apply(input.data(), input.size(), options);
}

inline bool invert(const std::vector<uint8_t> &data, const std::vector<uint8_t> &metadata,
                   std::vector<uint8_t> &out) {
    return invert(data.data(), data.size(), metadata.data(), metadata.size(), out);
}

} // namespace detail

using detail::apply;
using detail::invert;

} // namespace pipr_filters
