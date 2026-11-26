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

namespace pipr_filters {

#ifndef PIPR_FILTERS_ARM_ADRP_DEFAULT
#define PIPR_FILTERS_ARM_ADRP_DEFAULT 0
#endif

struct Options {
    bool enable_base64 = true;
    bool enable_executable = true;
    bool enable_media = true;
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
    size_t csv_rows = 0;
    size_t csv_columns = 0;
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

struct MediaItem {
    uint64_t kind = 0;
    WavRec wav;
    RgbRec rgb;
};

inline std::vector<MediaItem> scan_media_items(const uint8_t *d, size_t n) {
    std::vector<MediaItem> items;
    for (size_t pos = 0; pos + 12 <= n; ++pos) {
        if (d[pos] == 'R' && d[pos + 1] == 'I' && d[pos + 2] == 'F' && d[pos + 3] == 'F') {
            WavRec w;
            if (parse_wav_at(d, n, pos, w)) {
                MediaItem it;
                it.kind = 1;
                it.wav = w;
                items.push_back(it);
            }
        }
        if (d[pos] == 'B' && d[pos + 1] == 'M') {
            RgbRec r;
            if (parse_bmp_at(d, n, pos, r)) {
                MediaItem it;
                it.kind = 2;
                it.rgb = r;
                items.push_back(it);
            }
        }
    }
    RgbRec r;
    if (parse_ppm_at(d, n, 0, r)) {
        MediaItem it;
        it.kind = 2;
        it.rgb = r;
        items.push_back(it);
    }
    if (parse_tga_at(d, n, 0, r)) {
        MediaItem it;
        it.kind = 2;
        it.rgb = r;
        items.push_back(it);
    }
    std::sort(items.begin(), items.end(), [](const MediaItem &a, const MediaItem &b) {
        const uint64_t as = a.kind == 1 ? a.wav.start : a.rgb.start;
        const uint64_t bs = b.kind == 1 ? b.wav.start : b.rgb.start;
        return as < bs;
    });
    std::vector<MediaItem> clean;
    uint64_t end = 0;
    for (const MediaItem &it : items) {
        const uint64_t s = it.kind == 1 ? it.wav.start : it.rgb.start;
        const uint64_t l = it.kind == 1 ? it.wav.len : it.rgb.len;
        if (s >= end && add_leq(s, l, n)) {
            clean.push_back(it);
            end = s + l;
        }
    }
    return clean;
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
        } else if (op.type == OP_CSV) {
            if (op.len != 0) return false;
            std::vector<uint8_t> expanded;
            if (!csv_inverse(cur.data(), cur.size(), expanded)) return false;
            cur.swap(expanded);
        } else if (op.type == OP_JPEG) {
            std::vector<uint8_t> expanded;
            if (!expand_jpeg_inverse(cur, op.payload, op.len, expanded)) return false;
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

    if (options.enable_media && size >= 256) {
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

    if (options.enable_base64 && size >= options.min_base64_chars) {
        std::vector<B64SpanRec> spans;
        if (transform_base64_forward(result.data, spans, options.min_base64_chars)) {
            std::vector<uint8_t> payload;
            put_uvar(payload, spans.size());
            for (const B64SpanRec &s : spans) {
                put_uvar(payload, s.start);
                put_uvar(payload, s.encoded_len);
                put_uvar(payload, s.decoded_len);
                put_uvar(payload, s.width);
                put_uvar(payload, s.newline_style);
                ++result.stats.base64_spans;
                result.stats.base64_encoded_bytes += s.encoded_len;
                result.stats.base64_decoded_bytes += s.decoded_len;
            }
            ops.push_back({OP_BASE64, std::move(payload)});
        }
    }

    if (options.enable_executable && result.data.size() >= 16) {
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

    if (options.enable_media && result.data.size() >= 32) {
        const std::vector<MediaItem> items = scan_media_items(result.data.data(), result.data.size());
        std::vector<WavRec> wavs;
        std::vector<RgbRec> rgbs;
        for (const MediaItem &it : items) {
            if (it.kind == 1) {
                WavRec r = it.wav;
                r.mode = wav_choose_mode(result.data.data() + r.start, (size_t)r.len,
                                         (unsigned)r.channels, (unsigned)r.bits);
                std::vector<uint8_t> tmp;
                if (wav_forward_core(result.data.data() + r.start, (size_t)r.len, (unsigned)r.channels,
                                     (unsigned)r.bits, (unsigned)r.mode, tmp) && tmp.size() == r.len) {
                    std::memcpy(result.data.data() + r.start, tmp.data(), tmp.size());
                    wavs.push_back(r);
                    ++result.stats.media_items;
                    result.stats.media_bytes += r.len;
                }
            } else if (it.kind == 2) {
                const RgbRec &r = it.rgb;
                std::vector<uint8_t> tmp;
                if (rgb_forward_core(result.data.data() + r.start, (size_t)r.len, (size_t)r.width,
                                     (size_t)r.height, (size_t)r.stride, (unsigned)r.mode, tmp) &&
                    tmp.size() == r.len) {
                    std::memcpy(result.data.data() + r.start, tmp.data(), tmp.size());
                    rgbs.push_back(r);
                    ++result.stats.media_items;
                    result.stats.media_bytes += r.len;
                }
            }
        }
        if (!wavs.empty()) {
            std::vector<uint8_t> payload;
            put_uvar(payload, wavs.size());
            for (const WavRec &r : wavs) {
                put_uvar(payload, r.start);
                put_uvar(payload, r.len);
                put_uvar(payload, r.channels);
                put_uvar(payload, r.bits);
                put_uvar(payload, r.mode);
            }
            ops.push_back({OP_WAV, std::move(payload)});
        }
        if (!rgbs.empty()) {
            std::vector<uint8_t> payload;
            put_uvar(payload, rgbs.size());
            for (const RgbRec &r : rgbs) {
                put_uvar(payload, r.start);
                put_uvar(payload, r.len);
                put_uvar(payload, r.width);
                put_uvar(payload, r.height);
                put_uvar(payload, r.stride);
                put_uvar(payload, r.mode);
            }
            ops.push_back({OP_RGB, std::move(payload)});
        }
    }

    if (options.enable_media && ops.empty() && result.data.size() >= 32) {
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
