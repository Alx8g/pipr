// pipr_pdf_flate.hpp -- zero-dependency bit-exact PDF FlateDecode unwrapping.
//
// The forward transform validates a PDF-shaped document, finds stream objects
// whose effective filter chain is exactly FlateDecode, validates each stream as
// an exact zlib container with the parse-preserving nctr DEFLATE codec, and
// emits a compact PDFU representation.  PDFU keeps all non-stream bytes in a
// contiguous skeleton, keeps exact DEFLATE coding decisions as metadata, and
// places all uncompressed stream payloads in one contiguous trailing buffer.
// The inverse transform re-encodes the exact DEFLATE bitstreams, validates
// their lengths/CRCs/Adler-32 checksums, and reconstructs the original PDF
// byte-for-byte.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "nctr_codec.hpp"

namespace pipr_pdf_flate {

struct Options {
    uint64_t max_input_size = 512ull * 1024ull * 1024ull;
    uint64_t max_original_size = 512ull * 1024ull * 1024ull;
    uint64_t max_payload_size = 256ull * 1024ull * 1024ull;
    uint64_t expansion_ratio = 16;
    uint64_t max_streams = 4096;
    uint64_t max_tokens_per_stream = 2ull * 1024ull * 1024ull;
    uint64_t max_blocks_per_stream = 65536;
    uint64_t max_metadata_size = 64ull * 1024ull * 1024ull;
    uint64_t max_canonical_payload_size = 8ull * 1024ull * 1024ull;
};

struct Stats {
    uint64_t original_size = 0;
    uint64_t transformed_size = 0;
    uint64_t stream_count = 0;
    uint64_t candidate_count = 0;
    uint64_t rejected_candidates = 0;
    uint64_t compressed_stream_bytes = 0;
    uint64_t uncompressed_stream_bytes = 0;
    uint64_t metadata_bytes = 0;
    uint64_t skeleton_bytes = 0;
    uint64_t payload_bytes = 0;
};

struct UnwrapResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> data;
    Stats stats;
};

struct RewrapResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> data;
    Stats stats;
};

namespace detail {

inline bool add_leq(uint64_t a, uint64_t b, uint64_t limit) noexcept {
    return a <= limit && b <= limit - a;
}

inline bool is_pdf_space(uint8_t c) noexcept {
    return c == 0 || c == '\t' || c == '\n' || c == '\f' || c == '\r' || c == ' ';
}

inline bool is_pdf_delimiter(uint8_t c) noexcept {
    switch (c) {
        case '(': case ')': case '<': case '>': case '[': case ']':
        case '{': case '}': case '/': case '%':
            return true;
        default:
            return false;
    }
}

inline bool valid_pdf_document(const uint8_t *d, size_t n) {
    if (!d || n < 32) return false;
    if (std::memcmp(d, "%PDF-", 5) != 0) return false;
    if (d[5] < '0' || d[5] > '9' || d[6] != '.' || d[7] < '0' || d[7] > '9') return false;
    const size_t tail = n > 1024 ? n - 1024 : 0;
    for (size_t i = tail; i + 5 <= n; ++i) {
        if (std::memcmp(d + i, "%%EOF", 5) == 0) return true;
    }
    return false;
}

struct PdfObject {
    uint64_t number = 0;
    uint64_t generation = 0;
    size_t header_start = 0;
    size_t body_start = 0;
    size_t body_end = 0;
    size_t object_end = 0;
};

inline bool parse_decimal_u64(const uint8_t *d, size_t n, size_t &pos, uint64_t &v) noexcept {
    if (pos >= n || d[pos] < '0' || d[pos] > '9') return false;
    v = 0;
    while (pos < n && d[pos] >= '0' && d[pos] <= '9') {
        const unsigned digit = (unsigned)(d[pos] - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - digit) / 10u) return false;
        v = v * 10u + digit;
        ++pos;
    }
    return true;
}

inline bool keyword_at(const uint8_t *d, size_t n, size_t pos, const char *word, size_t len) {
    if (pos > n || len > n - pos || std::memcmp(d + pos, word, len) != 0) return false;
    const bool left = pos == 0 || is_pdf_space(d[pos - 1]) || is_pdf_delimiter(d[pos - 1]);
    const bool right = pos + len == n || is_pdf_space(d[pos + len]) || is_pdf_delimiter(d[pos + len]);
    return left && right;
}

inline size_t find_keyword(const uint8_t *d, size_t begin, size_t end,
                           const char *word, size_t len) {
    if (!d || begin > end || len > end - begin) return std::string::npos;
    for (size_t pos = begin; pos + len <= end; ++pos) {
        if (keyword_at(d, end, pos, word, len)) return pos;
    }
    return std::string::npos;
}

inline std::vector<PdfObject> scan_pdf_objects(const uint8_t *d, size_t n) {
    std::vector<PdfObject> objects;
    for (size_t line = 0; line < n; ++line) {
        if (line != 0 && d[line - 1] != '\n' && d[line - 1] != '\r') continue;
        size_t pos = line;
        while (pos < n && (d[pos] == ' ' || d[pos] == '\t')) ++pos;
        uint64_t number = 0, generation = 0;
        if (!parse_decimal_u64(d, n, pos, number)) continue;
        if (pos >= n || !is_pdf_space(d[pos])) continue;
        while (pos < n && is_pdf_space(d[pos])) ++pos;
        if (!parse_decimal_u64(d, n, pos, generation)) continue;
        if (pos >= n || !is_pdf_space(d[pos])) continue;
        while (pos < n && is_pdf_space(d[pos])) ++pos;
        if (pos + 3 > n || std::memcmp(d + pos, "obj", 3) != 0) continue;
        if (pos + 3 < n && !is_pdf_space(d[pos + 3]) && !is_pdf_delimiter(d[pos + 3])) continue;
        PdfObject obj;
        obj.number = number;
        obj.generation = generation;
        obj.header_start = line;
        obj.body_start = pos + 3;
        objects.push_back(obj);
        if (objects.size() > 65536) {
            objects.clear();
            return objects;
        }
    }
    if (objects.empty()) return objects;

    std::vector<PdfObject> complete;
    for (size_t i = 0; i < objects.size(); ++i) {
        const size_t limit = i + 1 < objects.size() ? objects[i + 1].header_start : n;
        if (objects[i].body_start > limit) continue;
        const size_t endobj = find_keyword(d, objects[i].body_start, limit, "endobj", 6);
        if (endobj == std::string::npos) continue;
        objects[i].body_end = endobj;
        objects[i].object_end = endobj + 6;
        complete.push_back(objects[i]);
    }
    return complete;
}

enum class TokenKind : uint8_t {
    Other,
    Number,
    Name,
    Word,
    DictOpen,
    DictClose,
    ArrayOpen,
    ArrayClose
};

struct Token {
    TokenKind kind = TokenKind::Other;
    std::string text;
};

inline std::vector<Token> tokenize_pdf_region(const uint8_t *d, size_t begin, size_t end) {
    std::vector<Token> out;
    size_t pos = begin;
    while (pos < end) {
        const uint8_t c = d[pos];
        if (is_pdf_space(c)) {
            ++pos;
            continue;
        }
        if (c == '%') {
            while (pos < end && d[pos] != '\n' && d[pos] != '\r') ++pos;
            continue;
        }
        if (c == '<' && pos + 1 < end && d[pos + 1] == '<') {
            out.push_back({TokenKind::DictOpen, "<<"});
            pos += 2;
            continue;
        }
        if (c == '>' && pos + 1 < end && d[pos + 1] == '>') {
            out.push_back({TokenKind::DictClose, ">>"});
            pos += 2;
            continue;
        }
        if (c == '[') {
            out.push_back({TokenKind::ArrayOpen, "["});
            ++pos;
            continue;
        }
        if (c == ']') {
            out.push_back({TokenKind::ArrayClose, "]"});
            ++pos;
            continue;
        }
        if (c == '/') {
            const size_t start = ++pos;
            while (pos < end && !is_pdf_space(d[pos]) && !is_pdf_delimiter(d[pos])) ++pos;
            out.push_back({TokenKind::Name, std::string((const char *)d + start, pos - start)});
            continue;
        }
        if (c == '(') {
            size_t depth = 1;
            ++pos;
            while (pos < end && depth) {
                if (d[pos] == '\\') {
                    pos += pos + 1 < end ? 2 : 1;
                } else if (d[pos] == '(') {
                    ++depth;
                    ++pos;
                } else if (d[pos] == ')') {
                    --depth;
                    ++pos;
                } else {
                    ++pos;
                }
            }
            out.push_back({TokenKind::Other, {}});
            continue;
        }
        if (c == '<') {
            ++pos;
            while (pos < end && d[pos] != '>') ++pos;
            if (pos < end) ++pos;
            out.push_back({TokenKind::Other, {}});
            continue;
        }
        if ((c >= '0' && c <= '9') || c == '+' || c == '-') {
            const size_t start = pos;
            if (c == '+' || c == '-') ++pos;
            while (pos < end && d[pos] >= '0' && d[pos] <= '9') ++pos;
            if (pos == start + 1 && (d[start] == '+' || d[start] == '-')) {
                out.push_back({TokenKind::Other, std::string((const char *)d + start, 1)});
            } else {
                out.push_back({TokenKind::Number, std::string((const char *)d + start, pos - start)});
            }
            continue;
        }
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
            const size_t start = pos;
            while (pos < end && !is_pdf_space(d[pos]) && !is_pdf_delimiter(d[pos])) ++pos;
            out.push_back({TokenKind::Word, std::string((const char *)d + start, pos - start)});
            continue;
        }
        out.push_back({TokenKind::Other, std::string((const char *)d + pos, 1)});
        ++pos;
    }
    return out;
}

inline bool parse_token_u64(const Token &tok, uint64_t &v) {
    if (tok.kind != TokenKind::Number || tok.text.empty() || tok.text[0] == '-') return false;
    size_t pos = tok.text[0] == '+' ? 1 : 0;
    if (pos == tok.text.size()) return false;
    v = 0;
    for (; pos < tok.text.size(); ++pos) {
        const char c = tok.text[pos];
        if (c < '0' || c > '9') return false;
        const unsigned digit = (unsigned)(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - digit) / 10u) return false;
        v = v * 10u + digit;
    }
    return true;
}

struct StreamCandidate {
    size_t data_start = 0;
    size_t data_end = 0;
    size_t endstream_pos = 0;
    uint64_t object_number = 0;
    uint64_t generation = 0;
};

using ObjectKey = std::pair<uint64_t, uint64_t>;

inline bool parse_indirect_length(const uint8_t *d, size_t n, const PdfObject &obj,
                                  uint64_t &length) {
    const std::vector<Token> tokens = tokenize_pdf_region(d, obj.body_start, obj.body_end);
    if (tokens.empty()) return false;
    return parse_token_u64(tokens[0], length) && length <= n;
}

inline bool examine_stream_object(const uint8_t *d, size_t n,
                                  const std::vector<PdfObject> &objects,
                                  size_t object_index,
                                  const std::map<ObjectKey, size_t> &object_map,
                                  StreamCandidate &candidate) {
    const PdfObject &obj = objects[object_index];
    size_t stream_pos = std::string::npos;
    for (size_t pos = obj.body_start; pos + 6 <= obj.body_end; ++pos) {
        if (std::memcmp(d + pos, "stream", 6) != 0) continue;
        const bool left = pos == 0 || is_pdf_space(d[pos - 1]) || is_pdf_delimiter(d[pos - 1]);
        if (!left) continue;
        stream_pos = pos;
        break;
    }
    if (stream_pos == std::string::npos) return false;

    size_t data_start = stream_pos + 6;
    if (data_start + 2 <= n && d[data_start] == '\r' && d[data_start + 1] == '\n') {
        data_start += 2;
    } else if (data_start < n && d[data_start] == '\n') {
        data_start += 1;
    } else {
        return false;
    }

    const std::vector<Token> tokens = tokenize_pdf_region(d, obj.body_start, stream_pos);
    bool have_direct_length = false;
    bool have_indirect_length = false;
    uint64_t direct_length = 0;
    ObjectKey indirect_key{0, 0};
    bool flate_only = false;
    int dict_depth = 0;

    for (size_t i = 0; i < tokens.size(); ++i) {
        const Token &tok = tokens[i];
        if (tok.kind == TokenKind::DictOpen) {
            ++dict_depth;
            continue;
        }
        if (tok.kind == TokenKind::DictClose) {
            if (dict_depth > 0) --dict_depth;
            continue;
        }
        if (tok.kind != TokenKind::Name || dict_depth != 1) continue;

        if (tok.text == "Length" && i + 1 < tokens.size()) {
            uint64_t v = 0;
            if (parse_token_u64(tokens[i + 1], v)) {
                if (i + 3 < tokens.size()) {
                    uint64_t generation = 0;
                    if (parse_token_u64(tokens[i + 2], generation) &&
                        tokens[i + 3].kind == TokenKind::Word && tokens[i + 3].text == "R") {
                        have_indirect_length = true;
                        indirect_key = {v, generation};
                    }
                }
                if (!have_indirect_length) {
                    have_direct_length = true;
                    direct_length = v;
                }
            }
        } else if (tok.text == "Filter" && i + 1 < tokens.size()) {
            auto is_flate_name = [](const Token &t) {
                return t.kind == TokenKind::Name && (t.text == "FlateDecode" || t.text == "Fl");
            };
            if (is_flate_name(tokens[i + 1])) {
                flate_only = true;
            } else if (tokens[i + 1].kind == TokenKind::ArrayOpen) {
                size_t names = 0;
                bool only_one_flate = true;
                size_t j = i + 2;
                for (; j < tokens.size() && tokens[j].kind != TokenKind::ArrayClose; ++j) {
                    if (tokens[j].kind != TokenKind::Name) {
                        only_one_flate = false;
                        continue;
                    }
                    ++names;
                    if (!is_flate_name(tokens[j])) only_one_flate = false;
                }
                flate_only = only_one_flate && names == 1 && j < tokens.size();
            }
        }
    }

    if (!flate_only) return false;
    uint64_t length = 0;
    if (have_direct_length) {
        length = direct_length;
    } else if (have_indirect_length) {
        const auto it = object_map.find(indirect_key);
        if (it == object_map.end() || it->second >= objects.size()) return false;
        if (!parse_indirect_length(d, n, objects[it->second], length)) return false;
    } else {
        return false;
    }
    if (length > n || (size_t)length > n - data_start) return false;
    const size_t data_end = data_start + (size_t)length;

    size_t endstream_pos = data_end;
    if (endstream_pos + 2 <= n && d[endstream_pos] == '\r' && d[endstream_pos + 1] == '\n') {
        endstream_pos += 2;
    } else if (endstream_pos < n && (d[endstream_pos] == '\n' || d[endstream_pos] == '\r')) {
        endstream_pos += 1;
    }
    if (endstream_pos + 9 > obj.body_end ||
        std::memcmp(d + endstream_pos, "endstream", 9) != 0) {
        return false;
    }
    const bool right = endstream_pos + 9 == n || is_pdf_space(d[endstream_pos + 9]) ||
                       is_pdf_delimiter(d[endstream_pos + 9]);
    if (!right) return false;

    candidate.data_start = data_start;
    candidate.data_end = data_end;
    candidate.endstream_pos = endstream_pos;
    candidate.object_number = obj.number;
    candidate.generation = obj.generation;
    return true;
}

inline void append_uvar(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back((uint8_t)(v | 0x80u));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

inline void append_u16le(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back((uint8_t)v);
    out.push_back((uint8_t)(v >> 8));
}

inline void append_u32le(std::vector<uint8_t> &out, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) out.push_back((uint8_t)(v >> (i * 8)));
}

inline void append_u32be(std::vector<uint8_t> &out, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) out.push_back((uint8_t)(v >> (24 - i * 8)));
}

inline void append_packed_bits(std::vector<uint8_t> &out, const std::vector<uint8_t> &bits) {
    append_uvar(out, bits.size());
    for (size_t base = 0; base < bits.size(); base += 8) {
        uint8_t packed = 0;
        const size_t count = std::min<size_t>(8, bits.size() - base);
        for (size_t i = 0; i < count; ++i) {
            if (bits[base + i]) packed |= (uint8_t)(1u << i);
        }
        out.push_back(packed);
    }
}

class MetaWriter {
public:
    static bool extra_fits(uint32_t extra, unsigned bits) noexcept {
        return bits ? extra < (1u << bits) : extra == 0;
    }
};

inline bool canonical_length_fields(uint16_t length, uint16_t &sym, uint8_t &extra) noexcept {
    if (length < 3 || length > 258) return false;
    if (length == 258) {
        sym = 285;
        extra = 0;
        return true;
    }
    for (unsigned i = 0; i < 28; ++i) { // symbols 257..284; 285 is the canonical 258 form
        const uint32_t base = nctr::LEN_BASE[i];
        const unsigned eb = nctr::LEN_EXTRA[i];
        const uint32_t span = eb ? (1u << eb) : 1u;
        if ((uint32_t)length >= base && (uint32_t)length < base + span) {
            sym = (uint16_t)(257u + i);
            extra = (uint8_t)((uint32_t)length - base);
            return true;
        }
    }
    return false;
}

inline bool canonical_distance_fields(uint16_t distance, uint8_t &sym, uint16_t &extra) noexcept {
    if (distance == 0 || distance > 32768) return false;
    for (unsigned i = 0; i < 30; ++i) {
        const uint32_t base = nctr::DIST_BASE[i];
        const unsigned eb = nctr::DIST_EXTRA[i];
        const uint32_t span = eb ? (1u << eb) : 1u;
        if ((uint32_t)distance >= base && (uint32_t)distance < base + span) {
            sym = (uint8_t)i;
            extra = (uint16_t)((uint32_t)distance - base);
            return true;
        }
    }
    return false;
}

struct CanonicalPresetParams {
    int level = 6;
    int mem_level = 8;
    uint32_t token_limit = 0;
};

inline bool canonical_preset_params(uint8_t preset, CanonicalPresetParams &params) noexcept {
    if (preset < 18) {
        params.level = (int)(preset / 2u) + 1;
        params.mem_level = 8 + (int)(preset & 1u);
        params.token_limit = 0;
        return true;
    }
    if (preset == 18 || preset == 19) {
        params.level = 6;
        params.mem_level = 8;
        params.token_limit = preset == 18 ? 4096u : 32768u;
        return true;
    }
    return false;
}

inline uint8_t canonical_preset_id(int level, int mem_level, uint32_t token_limit) noexcept {
    if (token_limit == 0 && level >= 1 && level <= 9 && (mem_level == 8 || mem_level == 9)) {
        return (uint8_t)((level - 1) * 2 + (mem_level - 8));
    }
    if (level == 6 && mem_level == 8 && token_limit == 4096u) return 18;
    if (level == 6 && mem_level == 8 && token_limit == 32768u) return 19;
    return 0xff;
}

inline bool canonical_level_matches_flevel(int level, unsigned flevel) noexcept {
    if (level <= 1) return flevel == 0;
    if (level <= 5) return flevel == 1;
    if (level == 6) return flevel == 2;
    return flevel == 3;
}

inline void append_canonical_candidate(std::vector<uint8_t> &candidates,
                                       int level, int mem_level, uint32_t token_limit,
                                       unsigned flevel) {
    if (!canonical_level_matches_flevel(level, flevel)) return;
    const uint8_t id = canonical_preset_id(level, mem_level, token_limit);
    if (id == 0xff) return;
    if (std::find(candidates.begin(), candidates.end(), id) == candidates.end()) {
        candidates.push_back(id);
    }
}

inline std::vector<uint8_t> canonical_candidate_presets(uint8_t cmf, uint8_t flg) {
    std::vector<uint8_t> candidates;
    if (cmf != 0x78) return candidates;
    const unsigned flevel = (unsigned)(flg >> 6);
    auto add_level = [&](int level) {
        append_canonical_candidate(candidates, level, 8, 0, flevel);
        append_canonical_candidate(candidates, level, 9, 0, flevel);
    };
    if (flevel == 3) {
        add_level(9);
        add_level(8);
        add_level(7);
    } else if (flevel == 2) {
        add_level(6);
        append_canonical_candidate(candidates, 6, 8, 4096u, flevel);
        append_canonical_candidate(candidates, 6, 8, 32768u, flevel);
    } else if (flevel == 1) {
        add_level(5);
        add_level(4);
        add_level(3);
        add_level(2);
    } else {
        add_level(1);
    }
    return candidates;
}

inline bool serialize_canonical_deflate_metadata(const uint8_t *deflate_data,
                                                 size_t deflate_size,
                                                 const std::vector<uint8_t> &uncompressed,
                                                 uint8_t cmf, uint8_t flg,
                                                 std::vector<uint8_t> &out,
                                                 const Options &options) {
    out.clear();
    if (!deflate_data || deflate_size == 0 ||
        (uint64_t)uncompressed.size() > std::min(options.max_payload_size,
                                                 options.max_canonical_payload_size)) {
        return false;
    }
    const std::vector<uint8_t> candidates = canonical_candidate_presets(cmf, flg);
    for (uint8_t preset : candidates) {
        CanonicalPresetParams params;
        if (!canonical_preset_params(preset, params)) continue;
        const std::vector<uint8_t> encoded = nctr::zdeflate::deflate_exact(
            uncompressed.data(), uncompressed.size(), params.level, params.mem_level,
            params.token_limit);
        if (encoded.size() == deflate_size &&
            (deflate_size == 0 || std::memcmp(encoded.data(), deflate_data, deflate_size) == 0)) {
            out.push_back(0);
            out.push_back(preset);
            return true;
        }
    }
    return false;
}

inline bool metadata_is_canonical_preset(const std::vector<uint8_t> &metadata) noexcept {
    return metadata.size() == 2 && metadata[0] == 0;
}

inline bool serialize_deflate_metadata(const nctr::ParseResult &parsed,
                                       std::vector<uint8_t> &out,
                                       const Options &options) {
    out.clear();
    if (parsed.blocks.empty() || parsed.blocks.size() > options.max_blocks_per_stream ||
        parsed.trailing_bits.size() > 7) {
        return false;
    }
    append_uvar(out, parsed.blocks.size());
    for (size_t bi = 0; bi < parsed.blocks.size(); ++bi) {
        const nctr::Block &block = parsed.blocks[bi];
        if (block.bfinal > 1 || block.btype > 2) return false;
        if ((bi + 1 == parsed.blocks.size()) != (block.bfinal != 0)) return false;
        out.push_back((uint8_t)(block.bfinal | (block.btype << 1)));
        if (block.btype == 0) {
            if (block.stored_pad_bits.size() > 7 ||
                (uint16_t)(block.stored_len ^ block.stored_nlen) != 0xffffu ||
                block.stored_data.size() != block.stored_len) {
                return false;
            }
            append_packed_bits(out, block.stored_pad_bits);
            append_u16le(out, block.stored_len);
            append_u16le(out, block.stored_nlen);
            continue;
        }

        if (block.btype == 2) {
            if (!block.has_dynamic) return false;
            const nctr::DynamicHeader &dh = block.dynamic_header;
            if (dh.hlit < 257 || dh.hlit > 288 || dh.hdist < 1 || dh.hdist > 32 ||
                dh.hclen < 4 || dh.hclen > 19 || dh.ops.empty() ||
                dh.ops.size() > (size_t)dh.hlit + dh.hdist) {
                return false;
            }
            append_u16le(out, dh.hlit);
            out.push_back(dh.hdist);
            out.push_back(dh.hclen);
            out.insert(out.end(), dh.clen_lengths.begin(), dh.clen_lengths.end());
            append_uvar(out, dh.ops.size());
            for (const nctr::DynamicOp &op : dh.ops) {
                const unsigned eb = op.extra_bits();
                if (op.sym > 18 || !MetaWriter::extra_fits(op.extra, eb)) return false;
                out.push_back(op.sym);
                if (eb) out.push_back(op.extra);
            }
        }

        if (block.tokens.empty() || block.tokens.back().kind != nctr::TokenKind::EndOfBlock ||
            block.tokens.size() - 1 > options.max_tokens_per_stream) {
            return false;
        }
        const size_t token_count = block.tokens.size() - 1;
        append_uvar(out, token_count);
        std::vector<uint8_t> match_bits((token_count + 7u) / 8u, 0);
        size_t match_count = 0;
        for (size_t i = 0; i < token_count; ++i) {
            const nctr::Token &tok = block.tokens[i];
            if (tok.kind == nctr::TokenKind::Match) {
                match_bits[i >> 3] |= (uint8_t)(1u << (i & 7u));
                ++match_count;
            } else if (tok.kind != nctr::TokenKind::Literal) {
                return false;
            }
        }
        out.insert(out.end(), match_bits.begin(), match_bits.end());
        std::vector<uint8_t> alias_bits((match_count + 7u) / 8u, 0);
        size_t match_index = 0;
        for (size_t i = 0; i < token_count; ++i) {
            const nctr::Token &tok = block.tokens[i];
            if (tok.kind != nctr::TokenKind::Match) continue;
            if (tok.len_sym < 257 || tok.len_sym > 285 || tok.dist_sym > 29) return false;
            const unsigned li = (unsigned)tok.len_sym - 257u;
            const unsigned leb = nctr::LEN_EXTRA[li];
            const unsigned deb = nctr::DIST_EXTRA[tok.dist_sym];
            if (!MetaWriter::extra_fits(tok.len_extra, leb) ||
                !MetaWriter::extra_fits(tok.dist_extra, deb) ||
                (uint32_t)nctr::LEN_BASE[li] + tok.len_extra != tok.length ||
                (uint32_t)nctr::DIST_BASE[tok.dist_sym] + tok.dist_extra != tok.distance) {
                return false;
            }
            if (tok.length == 258 && tok.len_sym == 284) {
                alias_bits[match_index >> 3] |= (uint8_t)(1u << (match_index & 7u));
            } else {
                uint16_t canonical_sym = 0;
                uint8_t canonical_extra = 0;
                if (!canonical_length_fields(tok.length, canonical_sym, canonical_extra) ||
                    canonical_sym != tok.len_sym || canonical_extra != tok.len_extra) {
                    return false;
                }
            }
            uint8_t canonical_dist_sym = 0;
            uint16_t canonical_dist_extra = 0;
            if (!canonical_distance_fields(tok.distance, canonical_dist_sym, canonical_dist_extra) ||
                canonical_dist_sym != tok.dist_sym || canonical_dist_extra != tok.dist_extra) {
                return false;
            }
            ++match_index;
        }
        out.insert(out.end(), alias_bits.begin(), alias_bits.end());
        for (size_t i = 0; i < token_count; ++i) {
            const nctr::Token &tok = block.tokens[i];
            if (tok.kind != nctr::TokenKind::Match) continue;
            append_uvar(out, (uint64_t)tok.length - 3u);
            append_uvar(out, (uint64_t)tok.distance - 1u);
        }
        if (match_count > token_count || match_index != match_count) return false;
    }
    append_packed_bits(out, parsed.trailing_bits);
    return out.size() <= options.max_metadata_size;
}

struct MetaReader {
    const uint8_t *p = nullptr;
    const uint8_t *end = nullptr;

    explicit MetaReader(const std::vector<uint8_t> &data) {
        p = data.data();
        end = data.data() + data.size();
    }

    size_t remaining() const noexcept { return (size_t)(end - p); }
    bool read_u8(uint8_t &v) noexcept {
        if (p >= end) return false;
        v = *p++;
        return true;
    }
    bool read_u16le(uint16_t &v) noexcept {
        if (remaining() < 2) return false;
        v = (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
        p += 2;
        return true;
    }
    bool read_uvar(uint64_t &v) noexcept {
        v = 0;
        unsigned shift = 0;
        for (unsigned i = 0; i < 10; ++i) {
            if (p >= end) return false;
            const uint8_t b = *p++;
            if (i == 9 && b > 1) return false;
            v |= (uint64_t)(b & 0x7fu) << shift;
            if (!(b & 0x80u)) return true;
            shift += 7;
        }
        return false;
    }
    bool read_bytes(size_t n, std::vector<uint8_t> &out) {
        if (n > remaining()) return false;
        out.assign(p, p + n);
        p += n;
        return true;
    }
};

inline bool read_packed_bits(MetaReader &reader, size_t max_bits, std::vector<uint8_t> &bits) {
    uint64_t count = 0;
    if (!reader.read_uvar(count) || count > max_bits) return false;
    const size_t byte_count = ((size_t)count + 7u) / 8u;
    if (byte_count > reader.remaining()) return false;
    bits.clear();
    bits.reserve((size_t)count);
    for (size_t base = 0; base < (size_t)count; base += 8) {
        const uint8_t packed = *reader.p++;
        const size_t nbits = std::min<size_t>(8, (size_t)count - base);
        if (nbits < 8 && (packed & (uint8_t)(0xffu << nbits)) != 0) return false;
        for (size_t i = 0; i < nbits; ++i) bits.push_back((uint8_t)((packed >> i) & 1u));
    }
    return true;
}

inline bool deserialize_deflate_metadata(const std::vector<uint8_t> &metadata,
                                         const std::vector<uint8_t> &payload,
                                         nctr::ParseResult &parsed,
                                         const Options &options,
                                         std::string &error) {
    MetaReader reader(metadata);
    parsed = nctr::ParseResult{};
    uint64_t block_count = 0;
    if (!reader.read_uvar(block_count) || block_count == 0 ||
        block_count > options.max_blocks_per_stream) {
        error = "invalid DEFLATE metadata block count";
        return false;
    }
    size_t payload_cursor = 0;
    uint64_t produced = 0;

    try {
        for (uint64_t bi = 0; bi < block_count; ++bi) {
            uint8_t header = 0;
            if (!reader.read_u8(header)) {
                error = "truncated DEFLATE block metadata";
                return false;
            }
            nctr::Block block;
            block.bfinal = (uint8_t)(header & 1u);
            block.btype = (uint8_t)((header >> 1) & 3u);
            if ((header & 0xf8u) != 0 || block.btype > 2) {
                error = "invalid DEFLATE block metadata header";
                return false;
            }
            if ((bi + 1 == block_count) != (block.bfinal != 0)) {
                error = "DEFLATE metadata final-block sequence mismatch";
                return false;
            }

            if (block.btype == 0) {
                if (!read_packed_bits(reader, 7, block.stored_pad_bits) ||
                    !reader.read_u16le(block.stored_len) || !reader.read_u16le(block.stored_nlen) ||
                    (uint16_t)(block.stored_len ^ block.stored_nlen) != 0xffffu) {
                    error = "invalid stored-block metadata";
                    return false;
                }
                if ((size_t)block.stored_len > payload.size() - payload_cursor) {
                    error = "stored-block output exceeds payload bounds";
                    return false;
                }
                block.stored_data.assign(payload.begin() + (ptrdiff_t)payload_cursor,
                                         payload.begin() + (ptrdiff_t)payload_cursor + block.stored_len);
                payload_cursor += block.stored_len;
                produced += block.stored_len;
            } else {
                if (block.btype == 2) {
                    nctr::DynamicHeader dh;
                    if (!reader.read_u16le(dh.hlit) || !reader.read_u8(dh.hdist) ||
                        !reader.read_u8(dh.hclen) || dh.hlit < 257 || dh.hlit > 288 ||
                        dh.hdist < 1 || dh.hdist > 32 || dh.hclen < 4 || dh.hclen > 19 ||
                        reader.remaining() < 19) {
                        error = "invalid dynamic-Huffman header metadata";
                        return false;
                    }
                    std::copy(reader.p, reader.p + 19, dh.clen_lengths.begin());
                    reader.p += 19;
                    uint64_t op_count = 0;
                    if (!reader.read_uvar(op_count) || op_count == 0 ||
                        op_count > (uint64_t)dh.hlit + dh.hdist ||
                        op_count > reader.remaining()) {
                        error = "invalid dynamic-Huffman operation count";
                        return false;
                    }
                    dh.ops.reserve((size_t)op_count);
                    for (uint64_t i = 0; i < op_count; ++i) {
                        nctr::DynamicOp op;
                        if (!reader.read_u8(op.sym) || op.sym > 18) {
                            error = "truncated dynamic-Huffman operation";
                            return false;
                        }
                        const unsigned eb = op.extra_bits();
                        op.extra = 0;
                        if (eb && !reader.read_u8(op.extra)) {
                            error = "truncated dynamic-Huffman operation extra";
                            return false;
                        }
                        if (!MetaWriter::extra_fits(op.extra, eb)) {
                            error = "dynamic-Huffman operation extra bits out of range";
                            return false;
                        }
                        dh.ops.push_back(op);
                    }
                    const std::vector<uint8_t> expanded = nctr::expand_dynamic_ops(
                        dh.ops, (size_t)dh.hlit + dh.hdist);
                    dh.litlen_lengths.assign(expanded.begin(), expanded.begin() + dh.hlit);
                    dh.litlen_lengths.resize(288, 0);
                    dh.dist_lengths.assign(expanded.begin() + dh.hlit, expanded.end());
                    dh.dist_lengths.resize(32, 0);
                    nctr::validate_dynamic_tree_policy(dh.litlen_lengths, dh.dist_lengths);
                    block.has_dynamic = true;
                    block.dynamic_header = std::move(dh);
                }

                uint64_t token_count = 0;
                if (!reader.read_uvar(token_count) || token_count > options.max_tokens_per_stream ||
                    token_count > payload.size()) {
                    error = "invalid DEFLATE token count";
                    return false;
                }
                const size_t bit_bytes = ((size_t)token_count + 7u) / 8u;
                if (bit_bytes > reader.remaining()) {
                    error = "truncated DEFLATE token bitmap";
                    return false;
                }
                const uint8_t *token_bits = reader.p;
                reader.p += bit_bytes;
                if (bit_bytes && (token_count & 7u) != 0 &&
                    (token_bits[bit_bytes - 1] & (uint8_t)(0xffu << (token_count & 7u))) != 0) {
                    error = "non-zero padding in DEFLATE token bitmap";
                    return false;
                }
                uint64_t match_count = 0;
                for (uint64_t ti = 0; ti < token_count; ++ti) {
                    if ((token_bits[ti >> 3] >> (ti & 7u)) & 1u) ++match_count;
                }
                const size_t alias_bytes = ((size_t)match_count + 7u) / 8u;
                if (alias_bytes > reader.remaining()) {
                    error = "truncated DEFLATE length-alias bitmap";
                    return false;
                }
                const uint8_t *alias_bits = reader.p;
                reader.p += alias_bytes;
                if (alias_bytes && (match_count & 7u) != 0 &&
                    (alias_bits[alias_bytes - 1] & (uint8_t)(0xffu << (match_count & 7u))) != 0) {
                    error = "non-zero padding in DEFLATE length-alias bitmap";
                    return false;
                }
                block.tokens.reserve((size_t)token_count + 1u);
                uint64_t match_index = 0;
                for (uint64_t ti = 0; ti < token_count; ++ti) {
                    const bool is_match = (token_bits[ti >> 3] >> (ti & 7u)) & 1u;
                    nctr::Token tok;
                    if (!is_match) {
                        if (payload_cursor >= payload.size()) {
                            error = "literal output exceeds payload bounds";
                            return false;
                        }
                        tok.kind = nctr::TokenKind::Literal;
                        tok.literal = payload[payload_cursor++];
                        ++produced;
                        block.tokens.push_back(tok);
                        continue;
                    }

                    uint64_t length_minus3 = 0, distance_minus1 = 0;
                    if (!reader.read_uvar(length_minus3) || !reader.read_uvar(distance_minus1) ||
                        length_minus3 > 255 || distance_minus1 > 32767) {
                        error = "truncated DEFLATE match length/distance metadata";
                        return false;
                    }
                    const uint16_t length = (uint16_t)(length_minus3 + 3u);
                    const uint16_t distance = (uint16_t)(distance_minus1 + 1u);
                    const bool alias258 = match_index < match_count &&
                        ((alias_bits[match_index >> 3] >> (match_index & 7u)) & 1u);
                    if (!canonical_distance_fields(distance, tok.dist_sym, tok.dist_extra)) {
                        error = "DEFLATE match distance cannot be canonically represented";
                        return false;
                    }
                    if (alias258) {
                        if (length != 258) {
                            error = "DEFLATE length-alias bit on non-258 match";
                            return false;
                        }
                        tok.len_sym = 284;
                        tok.len_extra = 31;
                    } else if (!canonical_length_fields(length, tok.len_sym, tok.len_extra)) {
                        error = "DEFLATE match length cannot be canonically represented";
                        return false;
                    }
                    if (distance > produced || length > payload.size() - payload_cursor) {
                        error = "DEFLATE match violates output/window bounds";
                        return false;
                    }
                    tok.kind = nctr::TokenKind::Match;
                    tok.length = length;
                    tok.distance = distance;
                    payload_cursor += length;
                    produced += length;
                    block.tokens.push_back(tok);
                    ++match_index;
                }
                if (match_index != match_count) {
                    error = "DEFLATE match bitmap/count mismatch";
                    return false;
                }
                nctr::Token eob;
                eob.kind = nctr::TokenKind::EndOfBlock;
                block.tokens.push_back(eob);
            }
            parsed.blocks.push_back(std::move(block));
        }
    } catch (const nctr::Error &) {
        error = "invalid exact dynamic-Huffman metadata";
        return false;
    } catch (const std::exception &) {
        error = "DEFLATE metadata resource failure";
        return false;
    }

    if (!read_packed_bits(reader, 7, parsed.trailing_bits)) {
        error = "invalid DEFLATE trailing-bit metadata";
        return false;
    }
    if (reader.remaining() != 0) {
        error = "trailing bytes in DEFLATE metadata";
        return false;
    }
    if (payload_cursor != payload.size()) {
        error = "DEFLATE metadata does not consume exact payload";
        return false;
    }
    parsed.output_size = payload.size();
    parsed.crc32 = nctr::Crc32::compute(payload.data(), payload.size());
    parsed.adler32 = nctr::adler32(payload.data(), payload.size());
    return true;
}

inline bool valid_zlib_header(uint8_t cmf, uint8_t flg) noexcept {
    return (cmf & 0x0fu) == 8 && (cmf >> 4) <= 7 &&
           ((unsigned)cmf * 256u + flg) % 31u == 0 && (flg & 0x20u) == 0;
}

inline bool rebuild_zlib_stream(const std::vector<uint8_t> &metadata,
                                const std::vector<uint8_t> &payload,
                                uint8_t cmf, uint8_t flg,
                                uint64_t expected_zlib_size,
                                uint32_t expected_zlib_crc32,
                                const Options &options,
                                std::vector<uint8_t> &zlib_out,
                                std::string &error) {
    if (!valid_zlib_header(cmf, flg) || expected_zlib_size < 7 ||
        expected_zlib_size > options.max_input_size) {
        error = "invalid zlib wrapper metadata";
        return false;
    }
    nctr::ParseResult parsed;
    std::vector<uint8_t> deflate;
    uint32_t payload_adler32 = 0;
    if (metadata_is_canonical_preset(metadata)) {
        CanonicalPresetParams params;
        if (!canonical_preset_params(metadata[1], params)) {
            error = "invalid canonical DEFLATE preset metadata";
            return false;
        }
        if (cmf != 0x78 || !canonical_level_matches_flevel(params.level, (unsigned)(flg >> 6))) {
            error = "canonical DEFLATE preset inconsistent with zlib header";
            return false;
        }
        if ((uint64_t)payload.size() > std::min(options.max_payload_size,
                                                options.max_canonical_payload_size)) {
            error = "canonical DEFLATE payload exceeds configured bound";
            return false;
        }
        try {
            deflate = nctr::zdeflate::deflate_exact(payload.data(), payload.size(),
                                                    params.level, params.mem_level,
                                                    params.token_limit);
            payload_adler32 = nctr::adler32(payload.data(), payload.size());
        } catch (const std::exception &) {
            error = "canonical DEFLATE re-encode resource failure";
            return false;
        }
    } else {
        if (!deserialize_deflate_metadata(metadata, payload, parsed, options, error)) return false;
        try {
            deflate = nctr::encode_deflate(parsed);
            payload_adler32 = parsed.adler32;
        } catch (const nctr::Error &) {
            error = "cannot re-encode exact DEFLATE metadata";
            return false;
        } catch (const std::exception &) {
            error = "DEFLATE re-encode resource failure";
            return false;
        }
    }
    if ((uint64_t)deflate.size() + 6u != expected_zlib_size) {
        error = "re-encoded DEFLATE size mismatch";
        return false;
    }
    zlib_out.clear();
    zlib_out.reserve((size_t)expected_zlib_size);
    zlib_out.push_back(cmf);
    zlib_out.push_back(flg);
    zlib_out.insert(zlib_out.end(), deflate.begin(), deflate.end());
    append_u32be(zlib_out, payload_adler32);
    if (nctr::Crc32::compute(zlib_out.data(), zlib_out.size()) != expected_zlib_crc32) {
        error = "re-encoded zlib stream CRC mismatch";
        return false;
    }
    nctr::ParseResult check;
    size_t check_deflate_size = 0;
    nctr::ParseOptions parse_options;
    parse_options.max_output_size = options.max_payload_size;
    parse_options.max_tokens = options.max_tokens_per_stream;
    parse_options.max_blocks = options.max_blocks_per_stream;
    parse_options.max_inflation_ratio = options.expansion_ratio;
    if (!nctr::validate_zlib_stream_exact(zlib_out.data(), zlib_out.size(), check,
                                          check_deflate_size, parse_options)) {
        error = "re-encoded zlib stream failed exact validation";
        return false;
    }
    return true;
}

struct StreamRecord {
    uint64_t original_offset = 0;
    uint64_t compressed_size = 0;
    uint64_t uncompressed_size = 0;
    uint32_t compressed_crc32 = 0;
    uint8_t cmf = 0;
    uint8_t flg = 0;
    std::vector<uint8_t> metadata;
};

} // namespace detail

inline UnwrapResult unwrap_pdf(const uint8_t *data, size_t size,
                               const Options &options = Options()) {
    UnwrapResult result;
    result.stats.original_size = size;
    if (!data && size) {
        result.error = "null PDF input buffer";
        return result;
    }
    if ((uint64_t)size > options.max_input_size) {
        result.error = "PDF input exceeds configured size bound";
        return result;
    }
    if (!detail::valid_pdf_document(data, size)) {
        result.error = "input is not a validated %PDF-x.y ... %%EOF document";
        return result;
    }

    try {
        const std::vector<detail::PdfObject> objects = detail::scan_pdf_objects(data, size);
        if (objects.empty()) {
            result.error = "PDF contains no parseable indirect objects";
            return result;
        }
        std::map<detail::ObjectKey, size_t> object_map;
        for (size_t i = 0; i < objects.size(); ++i) {
            object_map[{objects[i].number, objects[i].generation}] = i;
        }

        struct Accepted {
            detail::StreamRecord record;
            std::vector<uint8_t> uncompressed;
        };
        std::vector<Accepted> accepted;
        uint64_t total_payload = 0;
        uint64_t expansion_limit = options.max_payload_size;
        if (options.expansion_ratio && size <= std::numeric_limits<uint64_t>::max() / options.expansion_ratio) {
            expansion_limit = std::min(expansion_limit, (uint64_t)size * options.expansion_ratio);
        }

        for (size_t oi = 0; oi < objects.size(); ++oi) {
            detail::StreamCandidate candidate;
            if (!detail::examine_stream_object(data, size, objects, oi, object_map, candidate)) continue;
            ++result.stats.candidate_count;
            const size_t compressed_size = candidate.data_end - candidate.data_start;
            if (compressed_size < 7) {
                ++result.stats.rejected_candidates;
                continue;
            }
            nctr::ParseOptions parse_options;
            parse_options.max_output_size = options.max_payload_size;
            parse_options.max_tokens = options.max_tokens_per_stream;
            parse_options.max_blocks = options.max_blocks_per_stream;
            parse_options.max_inflation_ratio = options.expansion_ratio;
            nctr::ParseResult parsed;
            size_t deflate_size = 0;
            if (!nctr::validate_zlib_stream_exact(data + candidate.data_start, compressed_size,
                                                  parsed, deflate_size, parse_options)) {
                ++result.stats.rejected_candidates;
                continue;
            }
            if (!detail::valid_zlib_header(data[candidate.data_start], data[candidate.data_start + 1]) ||
                parsed.output_size > expansion_limit ||
                total_payload + parsed.output_size < total_payload ||
                total_payload + parsed.output_size > expansion_limit ||
                accepted.size() >= options.max_streams) {
                ++result.stats.rejected_candidates;
                continue;
            }
            std::vector<uint8_t> uncompressed;
            try {
                uncompressed = nctr::reconstruct_output(parsed, options.max_payload_size);
            } catch (const nctr::Error &) {
                ++result.stats.rejected_candidates;
                continue;
            }
            if ((uint64_t)uncompressed.size() != parsed.output_size) {
                ++result.stats.rejected_candidates;
                continue;
            }
            std::vector<uint8_t> metadata;
            if (!detail::serialize_canonical_deflate_metadata(data + candidate.data_start + 2,
                                                              deflate_size, uncompressed,
                                                              data[candidate.data_start],
                                                              data[candidate.data_start + 1],
                                                              metadata, options) &&
                !detail::serialize_deflate_metadata(parsed, metadata, options)) {
                ++result.stats.rejected_candidates;
                continue;
            }

            Accepted a;
            a.record.original_offset = candidate.data_start;
            a.record.compressed_size = compressed_size;
            a.record.uncompressed_size = uncompressed.size();
            a.record.compressed_crc32 = nctr::Crc32::compute(data + candidate.data_start, compressed_size);
            a.record.cmf = data[candidate.data_start];
            a.record.flg = data[candidate.data_start + 1];
            a.record.metadata = std::move(metadata);
            a.uncompressed = std::move(uncompressed);
            total_payload += a.record.uncompressed_size;
            accepted.push_back(std::move(a));
        }

        std::sort(accepted.begin(), accepted.end(), [](const Accepted &a, const Accepted &b) {
            return a.record.original_offset < b.record.original_offset;
        });
        std::vector<Accepted> clean;
        uint64_t previous_end = 0;
        for (Accepted &a : accepted) {
            if (!clean.empty() && a.record.original_offset < previous_end) {
                ++result.stats.rejected_candidates;
                continue;
            }
            previous_end = a.record.original_offset + a.record.compressed_size;
            clean.push_back(std::move(a));
        }
        if (clean.empty()) {
            result.error = "no valid exact FlateDecode zlib streams found";
            return result;
        }

        uint64_t compressed_total = 0;
        uint64_t metadata_total = 0;
        uint64_t payload_total = 0;
        for (const Accepted &a : clean) {
            compressed_total += a.record.compressed_size;
            metadata_total += a.record.metadata.size();
            payload_total += a.record.uncompressed_size;
        }
        if (compressed_total > size || payload_total != total_payload) {
            result.error = "internal stream accounting overflow";
            return result;
        }
        const uint64_t skeleton_size64 = (uint64_t)size - compressed_total;
        if (skeleton_size64 > std::numeric_limits<size_t>::max() ||
            payload_total > std::numeric_limits<size_t>::max()) {
            result.error = "PDF transform size exceeds host size_t";
            return result;
        }

        std::vector<uint8_t> skeleton;
        skeleton.reserve((size_t)skeleton_size64);
        std::vector<uint8_t> payload;
        payload.reserve((size_t)payload_total);
        size_t cursor = 0;
        for (const Accepted &a : clean) {
            const size_t start = (size_t)a.record.original_offset;
            const size_t end = start + (size_t)a.record.compressed_size;
            if (start < cursor || end > size) {
                result.error = "overlapping FlateDecode stream extents";
                return result;
            }
            skeleton.insert(skeleton.end(), data + cursor, data + start);
            payload.insert(payload.end(), a.uncompressed.begin(), a.uncompressed.end());
            cursor = end;
        }
        skeleton.insert(skeleton.end(), data + cursor, data + size);
        if (skeleton.size() != (size_t)skeleton_size64 || payload.size() != (size_t)payload_total) {
            result.error = "internal PDF skeleton/payload size mismatch";
            return result;
        }

        std::vector<uint8_t> out;
        out.insert(out.end(), {'P', 'D', 'F', 'U'});
        out.push_back(1);
        out.push_back(0);
        out.push_back(0);
        out.push_back(0);
        detail::append_uvar(out, size);
        detail::append_uvar(out, clean.size());
        detail::append_uvar(out, skeleton.size());
        detail::append_uvar(out, payload.size());
        for (const Accepted &a : clean) {
            detail::append_uvar(out, a.record.original_offset);
            detail::append_uvar(out, a.record.compressed_size);
            detail::append_uvar(out, a.record.uncompressed_size);
            detail::append_u32le(out, a.record.compressed_crc32);
            out.push_back(a.record.cmf);
            out.push_back(a.record.flg);
            detail::append_uvar(out, a.record.metadata.size());
            out.insert(out.end(), a.record.metadata.begin(), a.record.metadata.end());
        }
        out.insert(out.end(), skeleton.begin(), skeleton.end());
        out.insert(out.end(), payload.begin(), payload.end());

        result.stats.transformed_size = out.size();
        result.stats.stream_count = clean.size();
        result.stats.compressed_stream_bytes = compressed_total;
        result.stats.uncompressed_stream_bytes = payload_total;
        result.stats.metadata_bytes = metadata_total;
        result.stats.skeleton_bytes = skeleton.size();
        result.stats.payload_bytes = payload.size();
        result.data = std::move(out);
        result.ok = true;
        return result;
    } catch (const std::bad_alloc &) {
        result.error = "PDF Flate unwrap allocation failure";
        return result;
    } catch (const std::exception &ex) {
        result.error = std::string("PDF Flate unwrap failed: ") + ex.what();
        return result;
    }
}

class ContainerReader {
public:
    ContainerReader(const uint8_t *data, size_t size) : p_(data), end_(data + size) {}
    size_t remaining() const noexcept { return (size_t)(end_ - p_); }
    size_t offset(const uint8_t *base) const noexcept { return (size_t)(p_ - base); }
    bool read_u8(uint8_t &v) noexcept {
        if (p_ >= end_) return false;
        v = *p_++;
        return true;
    }
    bool read_u32le(uint32_t &v) noexcept {
        if (remaining() < 4) return false;
        v = 0;
        for (unsigned i = 0; i < 4; ++i) v |= (uint32_t)p_[i] << (i * 8);
        p_ += 4;
        return true;
    }
    bool read_uvar(uint64_t &v) noexcept {
        v = 0;
        unsigned shift = 0;
        for (unsigned i = 0; i < 10; ++i) {
            if (p_ >= end_) return false;
            const uint8_t b = *p_++;
            if (i == 9 && b > 1) return false;
            v |= (uint64_t)(b & 0x7fu) << shift;
            if (!(b & 0x80u)) return true;
            shift += 7;
        }
        return false;
    }
    bool read_bytes(size_t n, std::vector<uint8_t> &out) {
        if (n > remaining()) return false;
        out.assign(p_, p_ + n);
        p_ += n;
        return true;
    }
    const uint8_t *ptr() const noexcept { return p_; }
private:
    const uint8_t *p_ = nullptr;
    const uint8_t *end_ = nullptr;
};

inline RewrapResult rewrap_pdf(const uint8_t *data, size_t size,
                               const Options &options = Options()) {
    RewrapResult result;
    if (!data && size) {
        result.error = "null PDFU input buffer";
        return result;
    }
    if ((uint64_t)size > options.max_input_size + options.max_payload_size) {
        result.error = "PDFU input exceeds configured size bound";
        return result;
    }
    if (size < 8 || std::memcmp(data, "PDFU", 4) != 0 ||
        data[4] != 1 || data[5] != 0 || data[6] != 0 || data[7] != 0) {
        result.error = "invalid PDFU magic/version/flags";
        return result;
    }

    try {
        ContainerReader reader(data, size);
        uint8_t ignored = 0;
        for (unsigned i = 0; i < 8; ++i) reader.read_u8(ignored);
        uint64_t original_size = 0, stream_count = 0, skeleton_size = 0, payload_size = 0;
        if (!reader.read_uvar(original_size) || !reader.read_uvar(stream_count) ||
            !reader.read_uvar(skeleton_size) || !reader.read_uvar(payload_size) ||
            original_size > options.max_original_size || stream_count == 0 ||
            stream_count > options.max_streams ||
            skeleton_size > original_size || payload_size > options.max_payload_size) {
            result.error = "invalid PDFU container header bounds";
            return result;
        }
        uint64_t expansion_limit = options.max_payload_size;
        if (options.expansion_ratio && original_size <= std::numeric_limits<uint64_t>::max() / options.expansion_ratio) {
            expansion_limit = std::min(expansion_limit, original_size * options.expansion_ratio);
        }
        if (payload_size > expansion_limit) {
            result.error = "PDFU payload violates 16x expansion guard";
            return result;
        }

        std::vector<detail::StreamRecord> records;
        records.reserve((size_t)stream_count);
        uint64_t compressed_total = 0;
        uint64_t uncompressed_total = 0;
        uint64_t previous_end = 0;
        for (uint64_t i = 0; i < stream_count; ++i) {
            detail::StreamRecord rec;
            uint64_t metadata_size = 0;
            if (!reader.read_uvar(rec.original_offset) ||
                !reader.read_uvar(rec.compressed_size) ||
                !reader.read_uvar(rec.uncompressed_size) ||
                !reader.read_u32le(rec.compressed_crc32) ||
                !reader.read_u8(rec.cmf) || !reader.read_u8(rec.flg) ||
                !reader.read_uvar(metadata_size) ||
                metadata_size > options.max_metadata_size || metadata_size > reader.remaining() ||
                !detail::valid_zlib_header(rec.cmf, rec.flg) ||
                rec.compressed_size < 7 || rec.compressed_size > original_size ||
                rec.original_offset > original_size ||
                rec.compressed_size > original_size - rec.original_offset ||
                (!records.empty() && rec.original_offset < previous_end) ||
                rec.uncompressed_size > payload_size) {
                result.error = "invalid PDFU stream record";
                return result;
            }
            if (!reader.read_bytes((size_t)metadata_size, rec.metadata)) {
                result.error = "truncated PDFU stream metadata";
                return result;
            }
            previous_end = rec.original_offset + rec.compressed_size;
            compressed_total += rec.compressed_size;
            if (compressed_total < rec.compressed_size || compressed_total > original_size) {
                result.error = "PDFU compressed-size overflow";
                return result;
            }
            uncompressed_total += rec.uncompressed_size;
            if (uncompressed_total < rec.uncompressed_size || uncompressed_total > payload_size) {
                result.error = "PDFU uncompressed-size overflow";
                return result;
            }
            records.push_back(std::move(rec));
        }
        if (uncompressed_total != payload_size || compressed_total > original_size ||
            original_size - compressed_total != skeleton_size) {
            result.error = "PDFU stream/skeleton accounting mismatch";
            return result;
        }
        if (reader.remaining() != skeleton_size + payload_size) {
            result.error = "PDFU trailing skeleton/payload size mismatch";
            return result;
        }
        if (skeleton_size > std::numeric_limits<size_t>::max() ||
            payload_size > std::numeric_limits<size_t>::max() ||
            original_size > std::numeric_limits<size_t>::max()) {
            result.error = "PDFU size exceeds host size_t";
            return result;
        }
        const uint8_t *skeleton = reader.ptr();
        const uint8_t *payload = skeleton + (size_t)skeleton_size;

        std::vector<uint8_t> out;
        out.reserve((size_t)original_size);
        size_t skeleton_cursor = 0;
        size_t payload_cursor = 0;
        uint64_t original_cursor = 0;
        uint64_t metadata_bytes = 0;
        for (const detail::StreamRecord &rec : records) {
            if (rec.original_offset < original_cursor) {
                result.error = "overlapping PDFU stream extents";
                return result;
            }
            const uint64_t gap64 = rec.original_offset - original_cursor;
            if (gap64 > skeleton_size - skeleton_cursor) {
                result.error = "PDFU skeleton cursor underrun";
                return result;
            }
            const size_t gap = (size_t)gap64;
            out.insert(out.end(), skeleton + skeleton_cursor, skeleton + skeleton_cursor + gap);
            skeleton_cursor += gap;

            if ((size_t)rec.uncompressed_size > (size_t)payload_size - payload_cursor) {
                result.error = "PDFU payload cursor underrun";
                return result;
            }
            std::vector<uint8_t> stream_payload(
                payload + payload_cursor,
                payload + payload_cursor + (size_t)rec.uncompressed_size);
            std::vector<uint8_t> zlib_stream;
            std::string rebuild_error;
            if (!detail::rebuild_zlib_stream(rec.metadata, stream_payload, rec.cmf, rec.flg,
                                             rec.compressed_size, rec.compressed_crc32,
                                             options, zlib_stream, rebuild_error)) {
                result.error = rebuild_error;
                return result;
            }
            out.insert(out.end(), zlib_stream.begin(), zlib_stream.end());
            payload_cursor += (size_t)rec.uncompressed_size;
            original_cursor = rec.original_offset + rec.compressed_size;
            metadata_bytes += rec.metadata.size();
        }
        if ((uint64_t)skeleton_cursor > skeleton_size) {
            result.error = "PDFU skeleton overflow";
            return result;
        }
        const size_t tail = (size_t)skeleton_size - skeleton_cursor;
        out.insert(out.end(), skeleton + skeleton_cursor, skeleton + skeleton_cursor + tail);
        if ((size_t)payload_cursor != (size_t)payload_size || out.size() != (size_t)original_size) {
            result.error = "PDFU reconstruction accounting mismatch";
            return result;
        }
        if (!detail::valid_pdf_document(out.data(), out.size())) {
            result.error = "reconstructed bytes are not a validated PDF document";
            return result;
        }

        result.stats.original_size = original_size;
        result.stats.transformed_size = size;
        result.stats.stream_count = stream_count;
        result.stats.compressed_stream_bytes = compressed_total;
        result.stats.uncompressed_stream_bytes = payload_size;
        result.stats.metadata_bytes = metadata_bytes;
        result.stats.skeleton_bytes = skeleton_size;
        result.stats.payload_bytes = payload_size;
        result.data = std::move(out);
        result.ok = true;
        return result;
    } catch (const std::bad_alloc &) {
        result.error = "PDFU rewrap allocation failure";
        return result;
    } catch (const std::exception &ex) {
        result.error = std::string("PDFU rewrap failed: ") + ex.what();
        return result;
    }
}

inline UnwrapResult unwrap_pdf(const std::vector<uint8_t> &data,
                               const Options &options = Options()) {
    return unwrap_pdf(data.data(), data.size(), options);
}

inline RewrapResult rewrap_pdf(const std::vector<uint8_t> &data,
                               const Options &options = Options()) {
    return rewrap_pdf(data.data(), data.size(), options);
}

} // namespace pipr_pdf_flate

