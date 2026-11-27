// Zero-dependency parse-preserving RFC-1951 DEFLATE codec.
// Implements exact bit ordering, canonical Huffman coding, dynamic-header RLE
// operation preservation, overlapping LZ77 copy validation, CRC-32, and exact
// stored/trailing padding bits.  No zlib or external compression library is used.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nctr {

inline constexpr std::array<int, 19> CLEN_ORDER = {
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
};

inline constexpr std::array<uint16_t, 29> LEN_BASE = {
    3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258
};
inline constexpr std::array<uint8_t, 29> LEN_EXTRA = {
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4,
    5, 5, 5, 5, 0
};
inline constexpr std::array<uint16_t, 30> DIST_BASE = {
    1, 2, 3, 4, 5, 7, 9, 13,
    17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073,
    4097, 6145, 8193, 12289, 16385, 24577
};
inline constexpr std::array<uint8_t, 30> DIST_EXTRA = {
    0, 0, 0, 0, 1, 1, 2, 2,
    3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10,
    11, 11, 12, 12, 13, 13
};

enum class ErrorKind { Invalid, Truncated, Resource };

class Error : public std::runtime_error {
public:
    Error(ErrorKind kind, const std::string &msg, size_t bitpos = 0)
        : std::runtime_error(msg), kind_(kind), bitpos_(bitpos) {}
    ErrorKind kind() const noexcept { return kind_; }
    size_t bitpos() const noexcept { return bitpos_; }
private:
    ErrorKind kind_;
    size_t bitpos_;
};

class BitReader {
public:
    explicit BitReader(const uint8_t *data, size_t size) : data_(data), nbits_(size * 8) {}

    size_t bitpos() const noexcept { return bitpos_; }
    size_t remaining_bits() const noexcept { return nbits_ - bitpos_; }
    bool byte_aligned() const noexcept { return (bitpos_ & 7) == 0; }

    int read_bit() {
        if (bitpos_ >= nbits_) {
            throw Error(ErrorKind::Truncated, "bitstream exhausted at bit " + std::to_string(bitpos_), bitpos_);
        }
        int b = (data_[bitpos_ >> 3] >> (bitpos_ & 7)) & 1;
        ++bitpos_;
        return b;
    }

    uint32_t read_bits(unsigned n) {
        if (n > 32) throw Error(ErrorKind::Invalid, "integer field wider than 32 bits", bitpos_);
        uint32_t v = 0;
        for (unsigned i = 0; i < n; ++i) v |= (uint32_t)read_bit() << i;
        return v;
    }

    std::vector<uint8_t> read_bit_list(size_t n) {
        if (n > remaining_bits()) {
            bitpos_ = nbits_;
            throw Error(ErrorKind::Truncated, "bitstream exhausted while reading bit list", bitpos_);
        }
        std::vector<uint8_t> out;
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) out.push_back((uint8_t)read_bit());
        return out;
    }

    std::vector<uint8_t> align_to_byte() {
        return read_bit_list((8 - (bitpos_ & 7)) & 7);
    }

    std::vector<uint8_t> read_aligned_bytes(size_t n) {
        if (!byte_aligned()) throw Error(ErrorKind::Invalid, "byte read while not byte-aligned", bitpos_);
        if (n > (nbits_ - bitpos_) / 8) {
            bitpos_ = nbits_;
            throw Error(ErrorKind::Truncated, "byte stream exhausted while reading aligned bytes", bitpos_);
        }
        size_t off = bitpos_ >> 3;
        bitpos_ += n * 8;
        return std::vector<uint8_t>(data_ + off, data_ + off + n);
    }

private:
    const uint8_t *data_;
    size_t nbits_;
    size_t bitpos_ = 0;
};

class BitWriter {
public:
    size_t bitpos() const noexcept { return bitpos_; }
    bool byte_aligned() const noexcept { return (bitpos_ & 7) == 0; }
    const std::vector<uint8_t> &bytes() const noexcept { return out_; }

    void write_bit(int bit) {
        if ((bitpos_ & 7) == 0) out_.push_back(0);
        if (bit & 1) out_.back() |= (uint8_t)(1u << (bitpos_ & 7));
        ++bitpos_;
    }

    void write_bits(uint32_t value, unsigned n) {
        if (n < 32 && value >= (1u << n)) {
            throw Error(ErrorKind::Invalid, "integer value does not fit requested bit width", bitpos_);
        }
        for (unsigned i = 0; i < n; ++i) write_bit((int)((value >> i) & 1u));
    }

    void write_bit_list(const std::vector<uint8_t> &bits) {
        for (uint8_t b : bits) write_bit((int)(b & 1));
    }

    void write_huffman(uint32_t code, unsigned length) {
        for (int i = (int)length - 1; i >= 0; --i) write_bit((int)((code >> i) & 1u));
    }

    void write_aligned_bytes(const uint8_t *data, size_t n) {
        if (!byte_aligned()) throw Error(ErrorKind::Invalid, "byte write while not byte-aligned", bitpos_);
        out_.insert(out_.end(), data, data + n);
        bitpos_ += n * 8;
    }

    void write_aligned_bytes(const std::vector<uint8_t> &data) {
        write_aligned_bytes(data.data(), data.size());
    }

    std::vector<uint8_t> to_bytes() const { return out_; }

private:
    std::vector<uint8_t> out_;
    size_t bitpos_ = 0;
};

struct LengthAnalysis {
    std::array<int, 16> count{};
    int nonzero = 0;
    int maxbits = 0;
    bool overcomplete = false;
    bool incomplete = false;
};

inline LengthAnalysis analyze_lengths(const std::vector<uint8_t> &lengths) {
    LengthAnalysis a;
    for (uint8_t x : lengths) {
        if (x > 15) throw Error(ErrorKind::Invalid, "invalid Huffman code length " + std::to_string(x));
        if (x) {
            ++a.count[x];
            ++a.nonzero;
            if (x > a.maxbits) a.maxbits = x;
        }
    }
    int left = 1;
    for (int bits = 1; bits <= 15; ++bits) {
        left <<= 1;
        left -= a.count[bits];
        if (left < 0) {
            a.overcomplete = true;
            break;
        }
    }
    a.incomplete = (a.nonzero != 0) && !a.overcomplete && left > 0;
    return a;
}

class HuffmanTable {
public:
    HuffmanTable() = default;
    explicit HuffmanTable(const std::vector<uint8_t> &lengths, std::string name = "huffman")
        : lengths_(lengths), name_(std::move(name)) {
        analysis_ = analyze_lengths(lengths_);
        if (analysis_.overcomplete) {
            throw Error(ErrorKind::Invalid, name_ + ": over-subscribed Huffman code");
        }
        maxbits_ = analysis_.maxbits;
        if (!analysis_.nonzero) return;
        std::array<int, 16> next_code{};
        int code = 0;
        for (int bits = 1; bits <= 15; ++bits) {
            code = (code + analysis_.count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        decode_map_.reserve(lengths_.size() * 2 + 1);
        encode_.resize(lengths_.size());
        for (size_t sym = 0; sym < lengths_.size(); ++sym) {
            int len = lengths_[sym];
            if (!len) continue;
            uint32_t c = (uint32_t)next_code[len]++;
            encode_[sym] = {c, (uint8_t)len};
            decode_map_[((uint32_t)len << 16) | c] = (int)sym;
        }
    }

    int decode(BitReader &br) const {
        if (maxbits_ == 0) {
            throw Error(ErrorKind::Invalid, name_ + ": attempted decode with empty Huffman table", br.bitpos());
        }
        uint32_t code = 0;
        for (int len = 1; len <= maxbits_; ++len) {
            code = (code << 1) | (uint32_t)br.read_bit();
            auto it = decode_map_.find(((uint32_t)len << 16) | code);
            if (it != decode_map_.end()) return it->second;
        }
        throw Error(ErrorKind::Invalid, name_ + ": unassigned Huffman code", br.bitpos());
    }

    void encode(BitWriter &bw, int sym) const {
        if (sym < 0 || (size_t)sym >= encode_.size() || encode_[sym].second == 0) {
            throw Error(ErrorKind::Invalid, name_ + ": symbol has no Huffman code", bw.bitpos());
        }
        bw.write_huffman(encode_[sym].first, encode_[sym].second);
    }

    const LengthAnalysis &analysis() const noexcept { return analysis_; }
    const std::vector<uint8_t> &lengths() const noexcept { return lengths_; }

private:
    std::vector<uint8_t> lengths_;
    std::string name_;
    LengthAnalysis analysis_;
    int maxbits_ = 0;
    std::vector<std::pair<uint32_t, uint8_t>> encode_;
    std::unordered_map<uint32_t, int> decode_map_;
};

inline std::vector<uint8_t> fixed_litlen_lengths() {
    std::vector<uint8_t> x(288, 0);
    for (int i = 0; i <= 143; ++i) x[i] = 8;
    for (int i = 144; i <= 255; ++i) x[i] = 9;
    for (int i = 256; i <= 279; ++i) x[i] = 7;
    for (int i = 280; i <= 287; ++i) x[i] = 8;
    return x;
}

inline const HuffmanTable &fixed_litlen_table() {
    static const HuffmanTable t(fixed_litlen_lengths(), "fixed literal/length");
    return t;
}

inline const HuffmanTable &fixed_dist_table() {
    static const HuffmanTable t(std::vector<uint8_t>(32, 5), "fixed distance");
    return t;
}

struct DynamicOp {
    uint8_t sym = 0;
    uint8_t extra = 0;
    unsigned extra_bits() const noexcept {
        return sym == 16 ? 2u : sym == 17 ? 3u : sym == 18 ? 7u : 0u;
    }
};

struct DynamicHeader {
    uint16_t hlit = 0;
    uint8_t hdist = 0;
    uint8_t hclen = 0;
    std::array<uint8_t, 19> clen_lengths{};
    std::vector<DynamicOp> ops;
    std::vector<uint8_t> litlen_lengths;
    std::vector<uint8_t> dist_lengths;
};

enum class TokenKind : uint8_t { Literal, Match, EndOfBlock };

struct Token {
    TokenKind kind = TokenKind::EndOfBlock;
    uint8_t literal = 0;
    uint16_t length = 0;
    uint16_t distance = 0;
    uint16_t len_sym = 0;
    uint8_t len_extra = 0;
    uint8_t dist_sym = 0;
    uint16_t dist_extra = 0;
};

struct Block {
    uint8_t bfinal = 0;
    uint8_t btype = 0;
    size_t start_bit = 0;
    size_t end_bit = 0;
    std::vector<uint8_t> stored_pad_bits;
    uint16_t stored_len = 0;
    uint16_t stored_nlen = 0;
    std::vector<uint8_t> stored_data;
    bool has_dynamic = false;
    DynamicHeader dynamic_header;
    std::vector<Token> tokens;
};

struct ParseResult {
    std::vector<Block> blocks;
    std::vector<uint8_t> trailing_bits;
    uint64_t output_size = 0;
    uint32_t crc32 = 0;
    uint32_t adler32 = 0;
    size_t compressed_size = 0;
    size_t final_end_bit = 0;
};

struct ParseOptions {
    uint64_t max_output_size = 512ull * 1024ull * 1024ull;
    uint64_t max_tokens = 32ull * 1024ull * 1024ull;
    uint64_t max_blocks = 1024ull * 1024ull;
    uint64_t max_dynamic_ops = 4ull * 1024ull * 1024ull;
    // RFC-1951's maximum useful expansion is about 1032x; 4096x is a
    // deliberately generous zip-bomb tripwire rather than a format restriction.
    uint64_t max_inflation_ratio = 4096;
    bool enable_gif_pixel_transform = true;
};

class Crc32 {
public:
    void add(uint8_t b) noexcept {
        crc_ = table()[(crc_ ^ b) & 0xff] ^ (crc_ >> 8);
    }
    void add(const uint8_t *p, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) add(p[i]);
    }
    uint32_t finish() const noexcept { return crc_ ^ 0xffffffffu; }
    static uint32_t compute(const uint8_t *p, size_t n) noexcept {
        Crc32 c;
        c.add(p, n);
        return c.finish();
    }
private:
    static const std::array<uint32_t, 256> &table() noexcept {
        static const std::array<uint32_t, 256> t = [] {
            std::array<uint32_t, 256> x{};
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
                x[i] = c;
            }
            return x;
        }();
        return t;
    }
    uint32_t crc_ = 0xffffffffu;
};

inline uint32_t adler32(const uint8_t *p, size_t n) noexcept {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n; ++i) {
        a = (a + p[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

inline std::vector<uint8_t> expand_dynamic_ops(const std::vector<DynamicOp> &ops, size_t total) {
    std::vector<uint8_t> out;
    out.reserve(total);
    uint8_t prev = 0;
    for (const DynamicOp &op : ops) {
        if (op.sym <= 15) {
            out.push_back(op.sym);
            prev = op.sym;
        } else if (op.sym == 16) {
            if (out.empty()) throw Error(ErrorKind::Invalid, "repeat-previous op before any code length");
            size_t rep = (size_t)op.extra + 3;
            out.insert(out.end(), rep, prev);
        } else if (op.sym == 17) {
            size_t rep = (size_t)op.extra + 3;
            out.insert(out.end(), rep, 0);
            prev = 0;
        } else if (op.sym == 18) {
            size_t rep = (size_t)op.extra + 11;
            out.insert(out.end(), rep, 0);
            prev = 0;
        } else {
            throw Error(ErrorKind::Invalid, "invalid code-length symbol " + std::to_string(op.sym));
        }
        if (out.size() > total) throw Error(ErrorKind::Invalid, "dynamic code-length repeat overruns HLIT+HDIST");
    }
    if (out.size() != total) throw Error(ErrorKind::Invalid, "dynamic code-length sequence length mismatch");
    return out;
}

inline void validate_dynamic_tree_policy(const std::vector<uint8_t> &litlen_lengths,
                                         const std::vector<uint8_t> &dist_lengths) {
    LengthAnalysis la = analyze_lengths(litlen_lengths);
    LengthAnalysis da = analyze_lengths(dist_lengths);
    if (!la.nonzero || litlen_lengths.size() <= 256 || litlen_lengths[256] == 0) {
        throw Error(ErrorKind::Invalid, "literal/length tree lacks end-of-block code");
    }
    if (la.incomplete && la.maxbits != 1) {
        throw Error(ErrorKind::Invalid, "incomplete literal/length tree beyond degenerate one-bit case");
    }
    if (da.nonzero && da.incomplete && da.maxbits != 1) {
        throw Error(ErrorKind::Invalid, "incomplete distance tree beyond degenerate one-bit case");
    }
}

inline ParseResult parse_deflate_impl(const uint8_t *data, size_t size, bool prefix_mode,
                                      const ParseOptions &opt = {}) {
    BitReader br(data, size);
    ParseResult result;
    result.compressed_size = size;
    std::array<uint8_t, 32768> window{};
    uint64_t outpos = 0;
    uint64_t token_count = 0;
    Crc32 crc;
    uint32_t adler_a = 1;
    uint32_t adler_b = 0;
    bool final_seen = false;

    uint64_t inflation_limit = UINT64_MAX;
    if (opt.max_inflation_ratio != 0 && size <= UINT64_MAX / opt.max_inflation_ratio) {
        inflation_limit = (uint64_t)size * opt.max_inflation_ratio;
    }
    uint64_t output_limit = std::min(opt.max_output_size, inflation_limit);
    auto append_byte = [&](uint8_t b) {
        if (outpos >= output_limit) {
            throw Error(ErrorKind::Resource, "deflate output exceeds resource/inflation limit", br.bitpos());
        }
        crc.add(b);
        adler_a += b;
        if (adler_a >= 65521u) adler_a -= 65521u;
        adler_b += adler_a;
        if (adler_b >= 65521u) adler_b -= 65521u;
        window[outpos & 32767u] = b;
        ++outpos;
    };

    try {
        while (!final_seen) {
            if (result.blocks.size() >= opt.max_blocks) {
                throw Error(ErrorKind::Resource, "deflate block count exceeds resource limit", br.bitpos());
            }
            size_t start = br.bitpos();
            int bfinal = (int)br.read_bits(1);
            int btype = (int)br.read_bits(2);
            if (btype == 3) throw Error(ErrorKind::Invalid, "reserved BTYPE=3", start);
            Block block;
            block.bfinal = (uint8_t)bfinal;
            block.btype = (uint8_t)btype;
            block.start_bit = start;

            if (btype == 0) {
                block.stored_pad_bits = br.align_to_byte();
                std::vector<uint8_t> len_bytes = br.read_aligned_bytes(2);
                std::vector<uint8_t> nlen_bytes = br.read_aligned_bytes(2);
                uint16_t len = (uint16_t)(len_bytes[0] | ((uint16_t)len_bytes[1] << 8));
                uint16_t nlen = (uint16_t)(nlen_bytes[0] | ((uint16_t)nlen_bytes[1] << 8));
                if ((uint16_t)(len ^ nlen) != 0xffffu) {
                    throw Error(ErrorKind::Invalid, "stored LEN/NLEN mismatch", start);
                }
                block.stored_len = len;
                block.stored_nlen = nlen;
                block.stored_data = br.read_aligned_bytes(len);
                for (uint8_t b : block.stored_data) append_byte(b);
            } else {
                const HuffmanTable *lit_table = nullptr;
                const HuffmanTable *dist_table = nullptr;
                HuffmanTable dyn_lit, dyn_dist;
                if (btype == 1) {
                    lit_table = &fixed_litlen_table();
                    dist_table = &fixed_dist_table();
                } else {
                    uint16_t hlit = (uint16_t)br.read_bits(5) + 257;
                    uint8_t hdist = (uint8_t)br.read_bits(5) + 1;
                    uint8_t hclen = (uint8_t)br.read_bits(4) + 4;
                    if (hlit > 288) throw Error(ErrorKind::Invalid, "HLIT exceeds RFC field limit 288", start);
                    if (hdist > 32) throw Error(ErrorKind::Invalid, "HDIST exceeds RFC field limit 32", start);
                    DynamicHeader dh;
                    dh.hlit = hlit;
                    dh.hdist = hdist;
                    dh.hclen = hclen;
                    for (unsigned i = 0; i < hclen; ++i) {
                        dh.clen_lengths[CLEN_ORDER[i]] = (uint8_t)br.read_bits(3);
                    }
                    HuffmanTable clen_table(std::vector<uint8_t>(dh.clen_lengths.begin(), dh.clen_lengths.end()), "code-length");
                    size_t total = (size_t)hlit + hdist;
                    std::vector<uint8_t> expanded;
                    expanded.reserve(total);
                    uint8_t prev = 0;
                    while (expanded.size() < total) {
                        if (dh.ops.size() >= opt.max_dynamic_ops) {
                            throw Error(ErrorKind::Resource, "dynamic operation count exceeds resource limit", br.bitpos());
                        }
                        int sym = clen_table.decode(br);
                        if (sym > 18) throw Error(ErrorKind::Invalid, "bad code-length symbol", br.bitpos());
                        DynamicOp op{(uint8_t)sym, 0};
                        if (sym == 16) {
                            op.extra = (uint8_t)br.read_bits(2);
                            if (expanded.empty()) throw Error(ErrorKind::Invalid, "repeat-previous op before any code length", br.bitpos());
                            expanded.insert(expanded.end(), (size_t)op.extra + 3, prev);
                        } else if (sym == 17) {
                            op.extra = (uint8_t)br.read_bits(3);
                            expanded.insert(expanded.end(), (size_t)op.extra + 3, 0);
                            prev = 0;
                        } else if (sym == 18) {
                            op.extra = (uint8_t)br.read_bits(7);
                            expanded.insert(expanded.end(), (size_t)op.extra + 11, 0);
                            prev = 0;
                        } else {
                            expanded.push_back((uint8_t)sym);
                            prev = (uint8_t)sym;
                        }
                        dh.ops.push_back(op);
                        if (expanded.size() > total) {
                            throw Error(ErrorKind::Invalid, "dynamic code-length repeat overruns HLIT+HDIST", br.bitpos());
                        }
                    }
                    dh.litlen_lengths.assign(expanded.begin(), expanded.begin() + hlit);
                    dh.litlen_lengths.resize(288, 0);
                    dh.dist_lengths.assign(expanded.begin() + hlit, expanded.end());
                    dh.dist_lengths.resize(32, 0);
                    validate_dynamic_tree_policy(dh.litlen_lengths, dh.dist_lengths);
                    dyn_lit = HuffmanTable(dh.litlen_lengths, "dynamic literal/length");
                    dyn_dist = HuffmanTable(dh.dist_lengths, "dynamic distance");
                    lit_table = &dyn_lit;
                    dist_table = &dyn_dist;
                    block.has_dynamic = true;
                    block.dynamic_header = std::move(dh);
                }

                while (true) {
                    if (++token_count > opt.max_tokens) {
                        throw Error(ErrorKind::Resource, "deflate token count exceeds resource limit", br.bitpos());
                    }
                    int sym = lit_table->decode(br);
                    if (sym < 256) {
                        Token t;
                        t.kind = TokenKind::Literal;
                        t.literal = (uint8_t)sym;
                        block.tokens.push_back(t);
                        append_byte((uint8_t)sym);
                    } else if (sym == 256) {
                        Token t;
                        t.kind = TokenKind::EndOfBlock;
                        block.tokens.push_back(t);
                        break;
                    } else if (sym <= 285) {
                        int li = sym - 257;
                        unsigned lw = LEN_EXTRA[li];
                        uint32_t lextra = lw ? br.read_bits(lw) : 0;
                        uint32_t length = (uint32_t)LEN_BASE[li] + lextra;
                        int dsym = dist_table->decode(br);
                        if (dsym > 29) throw Error(ErrorKind::Invalid, "invalid distance symbol " + std::to_string(dsym), br.bitpos());
                        unsigned dw = DIST_EXTRA[dsym];
                        uint32_t dextra = dw ? br.read_bits(dw) : 0;
                        uint32_t dist = (uint32_t)DIST_BASE[dsym] + dextra;
                        if (dist > outpos) {
                            throw Error(ErrorKind::Invalid, "match distance exceeds output history", br.bitpos());
                        }
                        Token t;
                        t.kind = TokenKind::Match;
                        t.length = (uint16_t)length;
                        t.distance = (uint16_t)dist;
                        t.len_sym = (uint16_t)sym;
                        t.len_extra = (uint8_t)lextra;
                        t.dist_sym = (uint8_t)dsym;
                        t.dist_extra = (uint16_t)dextra;
                        block.tokens.push_back(t);
                        for (uint32_t i = 0; i < length; ++i) {
                            uint8_t b = window[(outpos - dist) & 32767u];
                            append_byte(b);
                        }
                    } else {
                        throw Error(ErrorKind::Invalid, "invalid literal/length symbol " + std::to_string(sym), br.bitpos());
                    }
                }
            }
            block.end_bit = br.bitpos();
            result.blocks.push_back(std::move(block));
            final_seen = bfinal != 0;
        }
    } catch (const Error &) {
        throw;
    }

    if (prefix_mode) {
        result.final_end_bit = br.bitpos();
        result.trailing_bits = br.align_to_byte();
        result.compressed_size = br.bitpos() >> 3;
    } else {
        result.trailing_bits = br.read_bit_list(br.remaining_bits());
        result.final_end_bit = br.bitpos() - result.trailing_bits.size();
    }
    result.output_size = outpos;
    result.crc32 = crc.finish();
    result.adler32 = (adler_b << 16) | adler_a;
    return result;
}

inline ParseResult parse_deflate(const uint8_t *data, size_t size, const ParseOptions &opt = {}) {
    return parse_deflate_impl(data, size, false, opt);
}

inline ParseResult parse_deflate_prefix(const uint8_t *data, size_t size, const ParseOptions &opt = {}) {
    ParseResult r = parse_deflate_impl(data, size, true, opt);
    if (r.trailing_bits.size() >= 8) throw Error(ErrorKind::Invalid, "prefix deflate padding exceeds one byte");
    return r;
}

inline ParseResult parse_deflate(const std::vector<uint8_t> &data, const ParseOptions &opt = {}) {
    return parse_deflate(data.data(), data.size(), opt);
}

inline void encode_tokens(BitWriter &bw, const Block &block,
                          const HuffmanTable &lit_table, const HuffmanTable &dist_table) {
    for (const Token &tok : block.tokens) {
        if (tok.kind == TokenKind::Literal) {
            lit_table.encode(bw, tok.literal);
        } else if (tok.kind == TokenKind::EndOfBlock) {
            lit_table.encode(bw, 256);
        } else {
            if (tok.len_sym < 257 || tok.len_sym > 285 || tok.dist_sym > 29) {
                throw Error(ErrorKind::Invalid, "invalid exact match symbols in token", bw.bitpos());
            }
            lit_table.encode(bw, tok.len_sym);
            unsigned lw = LEN_EXTRA[tok.len_sym - 257];
            if (lw) bw.write_bits(tok.len_extra, lw);
            else if (tok.len_extra != 0) throw Error(ErrorKind::Invalid, "zero-width length extra is nonzero", bw.bitpos());
            dist_table.encode(bw, tok.dist_sym);
            unsigned dw = DIST_EXTRA[tok.dist_sym];
            if (dw) bw.write_bits(tok.dist_extra, dw);
            else if (tok.dist_extra != 0) throw Error(ErrorKind::Invalid, "zero-width distance extra is nonzero", bw.bitpos());
        }
    }
}

inline void encode_dynamic_header(BitWriter &bw, const DynamicHeader &h,
                                  HuffmanTable &lit_table, HuffmanTable &dist_table) {
    if (h.hlit < 257 || h.hlit > 288 || h.hdist < 1 || h.hdist > 32 || h.hclen < 4 || h.hclen > 19) {
        throw Error(ErrorKind::Invalid, "dynamic header fields outside RFC field widths", bw.bitpos());
    }
    bw.write_bits(h.hlit - 257, 5);
    bw.write_bits(h.hdist - 1, 5);
    bw.write_bits(h.hclen - 4, 4);
    for (unsigned i = 0; i < h.hclen; ++i) {
        if (h.clen_lengths[CLEN_ORDER[i]] > 7) throw Error(ErrorKind::Invalid, "code-length length exceeds 3 bits", bw.bitpos());
        bw.write_bits(h.clen_lengths[CLEN_ORDER[i]], 3);
    }
    HuffmanTable clen_table(std::vector<uint8_t>(h.clen_lengths.begin(), h.clen_lengths.end()), "code-length");
    for (const DynamicOp &op : h.ops) {
        unsigned eb = op.extra_bits();
        if (op.sym > 18) throw Error(ErrorKind::Invalid, "invalid dynamic operation symbol", bw.bitpos());
        if (eb == 0 && op.extra != 0) throw Error(ErrorKind::Invalid, "zero-width dynamic op extra is nonzero", bw.bitpos());
        if (eb && op.extra >= (1u << eb)) throw Error(ErrorKind::Invalid, "dynamic op extra does not fit", bw.bitpos());
        clen_table.encode(bw, op.sym);
        if (eb) bw.write_bits(op.extra, eb);
    }
    (void)expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
    lit_table = HuffmanTable(h.litlen_lengths, "dynamic literal/length");
    dist_table = HuffmanTable(h.dist_lengths, "dynamic distance");
}

inline bool is_predictive_deflate_parse(const ParseResult &parsed);
inline std::vector<uint8_t> encode_predictive_deflate(const ParseResult &parsed);

inline std::vector<uint8_t> encode_deflate(const ParseResult &parsed) {
    if (is_predictive_deflate_parse(parsed)) return encode_predictive_deflate(parsed);
    BitWriter bw;
    for (const Block &block : parsed.blocks) {
        bw.write_bits(block.bfinal, 1);
        bw.write_bits(block.btype, 2);
        if (block.btype == 0) {
            bw.write_bit_list(block.stored_pad_bits);
            if (!bw.byte_aligned()) throw Error(ErrorKind::Invalid, "stored padding does not byte-align", bw.bitpos());
            if ((uint16_t)(block.stored_len ^ block.stored_nlen) != 0xffffu) {
                throw Error(ErrorKind::Invalid, "stored LEN/NLEN mismatch in encode", bw.bitpos());
            }
            uint8_t lenb[2] = {(uint8_t)block.stored_len, (uint8_t)(block.stored_len >> 8)};
            uint8_t nlenb[2] = {(uint8_t)block.stored_nlen, (uint8_t)(block.stored_nlen >> 8)};
            bw.write_aligned_bytes(lenb, 2);
            bw.write_aligned_bytes(nlenb, 2);
            bw.write_aligned_bytes(block.stored_data);
        } else if (block.btype == 1) {
            encode_tokens(bw, block, fixed_litlen_table(), fixed_dist_table());
        } else if (block.btype == 2) {
            if (!block.has_dynamic) throw Error(ErrorKind::Invalid, "dynamic block missing exact header", bw.bitpos());
            HuffmanTable lit_table, dist_table;
            encode_dynamic_header(bw, block.dynamic_header, lit_table, dist_table);
            encode_tokens(bw, block, lit_table, dist_table);
        } else {
            throw Error(ErrorKind::Invalid, "cannot encode reserved block type", bw.bitpos());
        }
    }
    bw.write_bit_list(parsed.trailing_bits);
    return bw.to_bytes();
}

inline bool parse_roundtrip_exact(const uint8_t *data, size_t size, ParseResult *parsed = nullptr) {
    ParseResult p = parse_deflate(data, size);
    std::vector<uint8_t> enc = encode_deflate(p);
    if (enc.size() != size || std::memcmp(enc.data(), data, size) != 0) return false;
    if (parsed) *parsed = std::move(p);
    return true;
}

// Reconstruct uncompressed output.  This is a validation/convenience path; the
// streaming parser itself uses only a 32 KiB history ring and never buffers it.
inline std::vector<uint8_t> reconstruct_output(const ParseResult &parsed, uint64_t max_output = 512ull * 1024ull * 1024ull) {
    if (parsed.output_size > max_output) throw Error(ErrorKind::Resource, "reconstructed output exceeds resource limit");
    std::vector<uint8_t> out;
    out.reserve((size_t)parsed.output_size);
    for (const Block &block : parsed.blocks) {
        if (block.btype == 0) {
            out.insert(out.end(), block.stored_data.begin(), block.stored_data.end());
            continue;
        }
        for (const Token &tok : block.tokens) {
            if (tok.kind == TokenKind::Literal) {
                out.push_back(tok.literal);
            } else if (tok.kind == TokenKind::Match) {
                if (tok.distance == 0 || tok.distance > out.size()) throw Error(ErrorKind::Invalid, "invalid match while reconstructing output");
                for (uint32_t i = 0; i < tok.length; ++i) out.push_back(out[out.size() - tok.distance]);
            }
        }
    }
    if (out.size() != parsed.output_size) throw Error(ErrorKind::Invalid, "reconstructed output size mismatch");
    if (Crc32::compute(out.data(), out.size()) != parsed.crc32) throw Error(ErrorKind::Invalid, "reconstructed output CRC mismatch");
    return out;
}


// ---------------------------------------------------------------------------
// Deterministic canonical DEFLATE encoder presets (zlib-compatible)
// ---------------------------------------------------------------------------
namespace zdeflate {


struct ZBitWriter {
    std::vector<uint8_t> out;
    uint32_t buf = 0;
    int valid = 0;
    void put_byte(uint8_t b) { out.push_back(b); }
    void put_short(uint16_t w) { put_byte((uint8_t)w); put_byte((uint8_t)(w >> 8)); }
    void send_bits(uint32_t value, int length) {
        if (valid > 16 - length) {
            buf |= value << valid;
            put_short((uint16_t)buf);
            buf = (uint16_t)(value >> (16 - valid));
            valid += length - 16;
        } else {
            buf |= value << valid;
            valid += length;
        }
    }
    void windup() {
        if (valid > 8) put_short((uint16_t)buf);
        else if (valid > 0) put_byte((uint8_t)buf);
        buf = 0; valid = 0;
    }
};

struct ZCT {
    uint16_t freq = 0;
    uint16_t code = 0;
    uint16_t dad = 0;
    uint16_t len = 0;
};

class ZlibExact {
public:
    static constexpr int MIN_MATCH = 3;
    static constexpr int MAX_MATCH = 258;
    static constexpr int MIN_LOOKAHEAD = MAX_MATCH + MIN_MATCH + 1;
    static constexpr int L_CODES = 286;
    static constexpr int D_CODES = 30;
    static constexpr int BL_CODES = 19;
    static constexpr int HEAP_SIZE = 2 * L_CODES + 1;
    static constexpr int MAX_BITS = 15;
    static constexpr int MAX_BL_BITS = 7;
    static constexpr int END_BLOCK = 256;
    static constexpr int TOO_FAR = 4096;

    static constexpr std::array<int, 29> extra_lbits = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr std::array<int, 30> extra_dbits = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static constexpr std::array<int, 19> extra_blbits = {
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,3,7
    };
    static constexpr std::array<int, 19> bl_order = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    explicit ZlibExact(int level = 6, int mem_level = 8, uint32_t token_limit = 0) : token_limit_(token_limit) {
        static constexpr uint16_t good[10] = {0,4,4,4,4,8,8,8,32,32};
        static constexpr uint16_t lazy[10] = {0,4,5,6,4,16,16,32,128,258};
        static constexpr uint16_t nice[10] = {0,8,16,32,16,32,128,128,258,258};
        static constexpr uint16_t chain[10] = {0,4,8,32,16,32,128,256,1024,4096};
        good_match_ = good[level];
        max_lazy_ = lazy[level];
        nice_match_ = nice[level];
        max_chain_ = chain[level];
        w_bits_ = 15;
        w_size_ = 1u << w_bits_;
        w_mask_ = w_size_ - 1;
        max_dist_ = w_size_ - MIN_LOOKAHEAD;
        hash_bits_ = (unsigned)mem_level + 7;
        hash_size_ = 1u << hash_bits_;
        hash_mask_ = hash_size_ - 1;
        hash_shift_ = (hash_bits_ + MIN_MATCH - 1) / MIN_MATCH;
        lit_bufsize_ = 1u << (mem_level + 6);
        sym_end_ = (lit_bufsize_ - 1) * 3;
        head_.assign(hash_size_, 0);
        prev_.assign(w_size_, 0);
        length_code_.fill(0);
        dist_code_.fill(0);
        int length = 0;
        for (int code = 0; code < 28; ++code) {
            base_length_[code] = length;
            for (int n = 0; n < (1 << extra_lbits[code]); ++n) length_code_[length++] = (uint8_t)code;
        }
        length_code_[255] = 28;
        base_length_[28] = 258;
        int dist = 0;
        for (int code = 0; code < 16; ++code) {
            base_dist_[code] = dist;
            for (int n = 0; n < (1 << extra_dbits[code]); ++n) dist_code_[dist++] = (uint8_t)code;
        }
        dist >>= 7;
        for (int code = 16; code < 30; ++code) {
            base_dist_[code] = dist << 7;
            for (int n = 0; n < (1 << (extra_dbits[code] - 7)); ++n) dist_code_[256 + dist++] = (uint8_t)code;
        }
        static_l_len_.fill(0);
        for (int i = 0; i <= 143; ++i) static_l_len_[i] = 8;
        for (int i = 144; i <= 255; ++i) static_l_len_[i] = 9;
        for (int i = 256; i <= 279; ++i) static_l_len_[i] = 7;
        for (int i = 280; i <= 287; ++i) static_l_len_[i] = 8;
        static_l_code_.fill(0);
        std::array<uint16_t, 16> blcount{};
        for (int i = 0; i <= 287; ++i) ++blcount[static_l_len_[i]];
        std::array<uint16_t, 16> next{};
        uint32_t code = 0;
        for (int bits = 1; bits <= 15; ++bits) {
            code = (code + blcount[bits - 1]) << 1;
            next[bits] = (uint16_t)code;
        }
        for (int i = 0; i <= 287; ++i) {
            int len = static_l_len_[i];
            static_l_code_[i] = reverse(next[len]++, len);
        }
        for (int i = 0; i < 30; ++i) {
            static_d_len_[i] = 5;
            static_d_code_[i] = reverse((uint32_t)i, 5);
        }
    }

    std::vector<uint8_t> compress(const uint8_t *data, size_t size) {
        in_ = data;
        in_size_ = size;
        bw_.out.clear(); bw_.buf = 0; bw_.valid = 0;
        std::fill(head_.begin(), head_.end(), 0);
        strstart_ = 0;
        block_start_ = 0;
        match_length_ = prev_length_ = MIN_MATCH - 1;
        match_start_ = prev_match_ = 0;
        match_available_ = false;
        ins_h_ = 0;
        if (size >= 2) {
            ins_h_ = in_[0];
            update_hash(in_[1]);
        }
        init_block();
        slow_finish();
        return bw_.out;
    }

private:
    unsigned good_match_ = 0, max_lazy_ = 0, nice_match_ = 0, max_chain_ = 0;
    unsigned w_bits_ = 15, w_size_ = 32768, w_mask_ = 32767, max_dist_ = 32506;
    unsigned hash_bits_ = 15, hash_size_ = 32768, hash_mask_ = 32767, hash_shift_ = 5;
    unsigned lit_bufsize_ = 16384, sym_end_ = 49149;
    uint32_t token_limit_ = 0;
    const uint8_t *in_ = nullptr;
    size_t in_size_ = 0;
    uint32_t strstart_ = 0;
    int64_t block_start_ = 0;
    uint32_t match_length_ = 2, prev_length_ = 2;
    uint32_t match_start_ = 0, prev_match_ = 0;
    bool match_available_ = false;
    uint32_t ins_h_ = 0;
    std::vector<uint32_t> head_, prev_;
    std::array<uint8_t, 256> length_code_{};
    std::array<uint8_t, 512> dist_code_{};
    std::array<int, 29> base_length_{};
    std::array<int, 30> base_dist_{};
    std::array<uint8_t, 288> static_l_len_{};
    std::array<uint16_t, 288> static_l_code_{};
    std::array<uint8_t, 30> static_d_len_{};
    std::array<uint16_t, 30> static_d_code_{};

    ZBitWriter bw_;
    std::array<ZCT, HEAP_SIZE> dyn_ltree_{};
    std::array<ZCT, 2 * D_CODES + 1> dyn_dtree_{};
    std::array<ZCT, 2 * BL_CODES + 1> bl_tree_{};
    std::array<uint16_t, MAX_BITS + 1> bl_count_{};
    std::array<int, HEAP_SIZE> heap_{};
    int heap_len_ = 0;
    int heap_max_ = HEAP_SIZE;
    std::array<uint8_t, HEAP_SIZE> depth_{};
    int l_max_code_ = 0, d_max_code_ = 0, bl_max_code_ = 0;
    uint64_t opt_len_ = 0, static_len_ = 0;
    struct Sym { uint16_t dist; uint8_t lc; };
    std::vector<Sym> syms_;

    static uint32_t reverse(uint32_t code, int len) {
        uint32_t res = 0;
        do {
            res |= code & 1;
            code >>= 1;
            res <<= 1;
        } while (--len > 0);
        return res >> 1;
    }
    uint32_t lookahead() const { return (uint32_t)((uint64_t)in_size_ - std::min<uint64_t>(strstart_, in_size_)); }
    void update_hash(uint8_t c) { ins_h_ = ((ins_h_ << hash_shift_) ^ c) & hash_mask_; }
    uint32_t insert_string(uint32_t str) {
        update_hash(in_[str + MIN_MATCH - 1]);
        uint32_t h = head_[ins_h_];
        prev_[str & w_mask_] = h;
        head_[ins_h_] = str;
        return h;
    }
    uint8_t d_code(uint32_t dist) const {
        return dist < 256 ? dist_code_[dist] : dist_code_[256 + (dist >> 7)];
    }
    void init_block() {
        for (int n = 0; n < L_CODES; ++n) dyn_ltree_[n].freq = 0;
        for (int n = 0; n < D_CODES; ++n) dyn_dtree_[n].freq = 0;
        for (int n = 0; n < BL_CODES; ++n) bl_tree_[n].freq = 0;
        dyn_ltree_[END_BLOCK].freq = 1;
        opt_len_ = static_len_ = 0;
        syms_.clear();
    }
    bool tally(uint32_t dist, uint32_t lc) {
        syms_.push_back({(uint16_t)dist, (uint8_t)lc});
        if (dist == 0) {
            ++dyn_ltree_[lc].freq;
        } else {
            --dist;
            ++dyn_ltree_[length_code_[lc] + 257].freq;
            ++dyn_dtree_[d_code(dist)].freq;
        }
        return syms_.size() == (token_limit_ ? token_limit_ : lit_bufsize_ - 1);
    }

    void pqdownheap(const ZCT *tree, int k) {
        int v = heap_[k];
        int j = k << 1;
        auto smaller = [&](int n, int m) {
            return tree[n].freq < tree[m].freq ||
                   (tree[n].freq == tree[m].freq && depth_[n] <= depth_[m]);
        };
        while (j <= heap_len_) {
            if (j < heap_len_ && smaller(heap_[j + 1], heap_[j])) ++j;
            if (smaller(v, heap_[j])) break;
            heap_[k] = heap_[j];
            k = j;
            j <<= 1;
        }
        heap_[k] = v;
    }

    template<size_t N>
    void gen_bitlen(std::array<ZCT, N> &tree, int max_code, const uint8_t *static_lens,
                    const int *extra, int base, int max_length, int elems) {
        (void)elems;
        bl_count_.fill(0);
        tree[heap_[heap_max_]].len = 0;
        int overflow = 0;
        for (int h = heap_max_ + 1; h < HEAP_SIZE; ++h) {
            int n = heap_[h];
            int bits = tree[tree[n].dad].len + 1;
            if (bits > max_length) { bits = max_length; ++overflow; }
            tree[n].len = (uint16_t)bits;
            if (n > max_code) continue;
            ++bl_count_[bits];
            int xbits = 0;
            if (n >= base) xbits = extra[n - base];
            uint32_t f = tree[n].freq;
            opt_len_ += (uint64_t)f * (uint32_t)(bits + xbits);
            if (static_lens) static_len_ += (uint64_t)f * (uint32_t)(static_lens[n] + xbits);
        }
        if (overflow == 0) return;
        int bits;
        do {
            bits = max_length - 1;
            while (bl_count_[bits] == 0) --bits;
            --bl_count_[bits];
            bl_count_[bits + 1] += 2;
            --bl_count_[max_length];
            overflow -= 2;
        } while (overflow > 0);
        int h = HEAP_SIZE;
        for (bits = max_length; bits != 0; --bits) {
            int n = bl_count_[bits];
            while (n != 0) {
                int m = heap_[--h];
                if (m > max_code) continue;
                if ((int)tree[m].len != bits) {
                    opt_len_ += (uint64_t)(bits - (int)tree[m].len) * tree[m].freq;
                    tree[m].len = (uint16_t)bits;
                }
                --n;
            }
        }
    }

    template<size_t N>
    void gen_codes(std::array<ZCT, N> &tree, int max_code) {
        std::array<uint16_t, MAX_BITS + 1> next{};
        uint32_t code = 0;
        for (int bits = 1; bits <= MAX_BITS; ++bits) {
            code = (code + bl_count_[bits - 1]) << 1;
            next[bits] = (uint16_t)code;
        }
        for (int n = 0; n <= max_code; ++n) {
            int len = tree[n].len;
            if (len == 0) continue;
            tree[n].code = (uint16_t)reverse(next[len]++, len);
        }
    }

    template<size_t N>
    void build_tree(std::array<ZCT, N> &tree, int elems, int &max_code_out,
                    const uint8_t *static_lens,
                    const int *extra, int base, int max_length) {
        int max_code = -1;
        heap_len_ = 0;
        heap_max_ = HEAP_SIZE;
        for (int n = 0; n < elems; ++n) {
            if (tree[n].freq != 0) {
                heap_[++heap_len_] = n;
                max_code = n;
                depth_[n] = 0;
            } else {
                tree[n].len = 0;
            }
        }
        while (heap_len_ < 2) {
            int node = (max_code < 2 ? ++max_code : 0);
            heap_[++heap_len_] = node;
            tree[node].freq = 1;
            depth_[node] = 0;
            --opt_len_;
            if (static_lens) static_len_ -= static_lens[node];
        }
        max_code_out = max_code;
        for (int n = heap_len_ / 2; n >= 1; --n) pqdownheap(tree.data(), n);
        int node = elems;
        do {
            int n = heap_[1];
            heap_[1] = heap_[heap_len_--];
            pqdownheap(tree.data(), 1);
            int m = heap_[1];
            heap_[--heap_max_] = n;
            heap_[--heap_max_] = m;
            tree[node].freq = (uint16_t)(tree[n].freq + tree[m].freq);
            depth_[node] = (uint8_t)(std::max(depth_[n], depth_[m]) + 1);
            tree[n].dad = tree[m].dad = (uint16_t)node;
            heap_[1] = node++;
            pqdownheap(tree.data(), 1);
        } while (heap_len_ >= 2);
        heap_[--heap_max_] = heap_[1];
        gen_bitlen(tree, max_code, static_lens, extra, base, max_length, elems);
        gen_codes(tree, max_code);
    }

    template<size_t N>
    void scan_tree(std::array<ZCT, N> &tree, int max_code) {
        int prevlen = -1;
        int curlen;
        int nextlen = tree[0].len;
        int count = 0;
        int max_count = 7;
        int min_count = 4;
        if (nextlen == 0) { max_count = 138; min_count = 3; }
        tree[max_code + 1].len = 0xffff;
        for (int n = 0; n <= max_code; ++n) {
            curlen = nextlen;
            nextlen = tree[n + 1].len;
            ++count;
            if (count < max_count && curlen == nextlen) continue;
            if (count < min_count) {
                bl_tree_[curlen].freq = (uint16_t)(bl_tree_[curlen].freq + count);
            } else if (curlen != 0) {
                if (curlen != prevlen) ++bl_tree_[curlen].freq;
                ++bl_tree_[16].freq;
            } else if (count <= 10) {
                ++bl_tree_[17].freq;
            } else {
                ++bl_tree_[18].freq;
            }
            count = 0;
            prevlen = curlen;
            if (nextlen == 0) { max_count = 138; min_count = 3; }
            else if (curlen == nextlen) { max_count = 6; min_count = 3; }
            else { max_count = 7; min_count = 4; }
        }
    }

    template<size_t N>
    void send_tree(std::array<ZCT, N> &tree, int max_code) {
        int prevlen = -1;
        int curlen;
        int nextlen = tree[0].len;
        int count = 0;
        int max_count = 7;
        int min_count = 4;
        if (nextlen == 0) { max_count = 138; min_count = 3; }
        for (int n = 0; n <= max_code; ++n) {
            curlen = nextlen;
            nextlen = tree[n + 1].len;
            ++count;
            if (count < max_count && curlen == nextlen) continue;
            if (count < min_count) {
                do { send_code(curlen, bl_tree_); } while (--count != 0);
            } else if (curlen != 0) {
                if (curlen != prevlen) { send_code(curlen, bl_tree_); --count; }
                send_code(16, bl_tree_);
                bw_.send_bits((uint32_t)(count - 3), 2);
            } else if (count <= 10) {
                send_code(17, bl_tree_);
                bw_.send_bits((uint32_t)(count - 3), 3);
            } else {
                send_code(18, bl_tree_);
                bw_.send_bits((uint32_t)(count - 11), 7);
            }
            count = 0;
            prevlen = curlen;
            if (nextlen == 0) { max_count = 138; min_count = 3; }
            else if (curlen == nextlen) { max_count = 6; min_count = 3; }
            else { max_count = 7; min_count = 4; }
        }
    }

    template<size_t N>
    void send_code(int c, const std::array<ZCT, N> &tree) {
        bw_.send_bits(tree[c].code, tree[c].len);
    }

    int build_bl_tree() {
        scan_tree(dyn_ltree_, l_max_code_);
        scan_tree(dyn_dtree_, d_max_code_);
        build_tree(bl_tree_, BL_CODES, bl_max_code_, nullptr, extra_blbits.data(), 0, MAX_BL_BITS);
        int max_blindex;
        for (max_blindex = BL_CODES - 1; max_blindex >= 3; --max_blindex) {
            if (bl_tree_[bl_order[max_blindex]].len != 0) break;
        }
        opt_len_ += 3ull * (uint64_t)(max_blindex + 1) + 5 + 5 + 4;
        return max_blindex;
    }

    void send_all_trees(int lcodes, int dcodes, int blcodes) {
        bw_.send_bits((uint32_t)(lcodes - 257), 5);
        bw_.send_bits((uint32_t)(dcodes - 1), 5);
        bw_.send_bits((uint32_t)(blcodes - 4), 4);
        for (int rank = 0; rank < blcodes; ++rank) {
            bw_.send_bits(bl_tree_[bl_order[rank]].len, 3);
        }
        send_tree(dyn_ltree_, lcodes - 1);
        send_tree(dyn_dtree_, dcodes - 1);
    }

    void compress_block_dynamic() {
        for (const Sym &s : syms_) {
            if (s.dist == 0) {
                bw_.send_bits(dyn_ltree_[s.lc].code, dyn_ltree_[s.lc].len);
            } else {
                int lc = s.lc;
                int code = length_code_[lc];
                bw_.send_bits(dyn_ltree_[code + 257].code, dyn_ltree_[code + 257].len);
                int extra = extra_lbits[code];
                if (extra) bw_.send_bits((uint32_t)(lc - base_length_[code]), extra);
                uint32_t dist = (uint32_t)s.dist - 1;
                code = d_code(dist);
                bw_.send_bits(dyn_dtree_[code].code, dyn_dtree_[code].len);
                extra = extra_dbits[code];
                if (extra) bw_.send_bits(dist - (uint32_t)base_dist_[code], extra);
            }
        }
        bw_.send_bits(dyn_ltree_[END_BLOCK].code, dyn_ltree_[END_BLOCK].len);
    }
    void compress_block_static() {
        for (const Sym &s : syms_) {
            if (s.dist == 0) {
                bw_.send_bits(static_l_code_[s.lc], static_l_len_[s.lc]);
            } else {
                int lc = s.lc;
                int code = length_code_[lc];
                bw_.send_bits(static_l_code_[code + 257], static_l_len_[code + 257]);
                int extra = extra_lbits[code];
                if (extra) bw_.send_bits((uint32_t)(lc - base_length_[code]), extra);
                uint32_t dist = (uint32_t)s.dist - 1;
                code = d_code(dist);
                bw_.send_bits(static_d_code_[code], static_d_len_[code]);
                extra = extra_dbits[code];
                if (extra) bw_.send_bits(dist - (uint32_t)base_dist_[code], extra);
            }
        }
        bw_.send_bits(static_l_code_[END_BLOCK], static_l_len_[END_BLOCK]);
    }

    void stored_block(const uint8_t *buf, size_t len, bool last) {
        bw_.send_bits(last ? 1 : 0, 3);
        bw_.windup();
        bw_.put_short((uint16_t)len);
        bw_.put_short((uint16_t)~len);
        if (len) {
            bw_.out.insert(bw_.out.end(), buf, buf + len);
        }
    }

    void flush_block(bool last) {
        uint64_t stored_len = (uint64_t)strstart_ - (uint64_t)block_start_;
        int max_blindex = 0;
        build_tree(dyn_ltree_, L_CODES, l_max_code_, static_l_len_.data(), extra_lbits.data(), 257, MAX_BITS);
        build_tree(dyn_dtree_, D_CODES, d_max_code_, static_d_len_.data(), extra_dbits.data(), 0, MAX_BITS);
        max_blindex = build_bl_tree();
        uint64_t opt_lenb = (opt_len_ + 3 + 7) >> 3;
        uint64_t static_lenb = (static_len_ + 3 + 7) >> 3;
        if (static_lenb <= opt_lenb) opt_lenb = static_lenb;
        const uint8_t *buf = block_start_ >= 0 && (uint64_t)block_start_ < in_size_ ? in_ + block_start_ : nullptr;
        if (stored_len + 4 <= opt_lenb && buf != nullptr) {
            bw_.send_bits(last ? 1 : 0, 3);
            bw_.windup();
            bw_.put_short((uint16_t)stored_len);
            bw_.put_short((uint16_t)~stored_len);
            if (stored_len) bw_.out.insert(bw_.out.end(), buf, buf + stored_len);
        } else if (static_lenb == opt_lenb) {
            bw_.send_bits((1u << 1) + (last ? 1 : 0), 3);
            compress_block_static();
        } else {
            bw_.send_bits((2u << 1) + (last ? 1 : 0), 3);
            send_all_trees(l_max_code_ + 1, d_max_code_ + 1, max_blindex + 1);
            compress_block_dynamic();
        }
        init_block();
        block_start_ = strstart_;
        if (last) bw_.windup();
    }

    uint32_t longest_match(uint32_t cur_match) {
        unsigned chain_length = max_chain_;
        int best_len = (int)prev_length_;
        int nice = (int)nice_match_;
        uint32_t limit = strstart_ > max_dist_ ? strstart_ - max_dist_ : 0;
        if (prev_length_ >= good_match_) chain_length >>= 2;
        uint32_t look = lookahead();
        if ((uint32_t)nice > look) nice = (int)look;
        do {
            uint32_t scan = strstart_;
            uint32_t match = cur_match;
            int len = 0;
            while (len < MAX_MATCH && scan + len < in_size_ && in_[scan + len] == in_[match + len]) ++len;
            if ((uint32_t)len > look) len = (int)look;
            if (len > best_len) {
                match_start_ = cur_match;
                best_len = len;
                if (len >= nice) break;
            }
            cur_match = prev_[cur_match & w_mask_];
        } while (cur_match > limit && --chain_length != 0);
        return (uint32_t)best_len <= look ? (uint32_t)best_len : look;
    }

    void slow_finish() {
        bool bflush = false;
        for (;;) {
            if (lookahead() == 0) break;
            uint32_t hash_head = 0;
            if (lookahead() >= MIN_MATCH) hash_head = insert_string(strstart_);
            prev_length_ = match_length_;
            prev_match_ = match_start_;
            match_length_ = MIN_MATCH - 1;
            if (hash_head != 0 && prev_length_ < max_lazy_ && strstart_ - hash_head <= max_dist_) {
                match_length_ = longest_match(hash_head);
                if (match_length_ == MIN_MATCH && strstart_ - match_start_ > TOO_FAR) {
                    match_length_ = MIN_MATCH - 1;
                }
            }
            if (prev_length_ >= MIN_MATCH && match_length_ <= prev_length_) {
                uint32_t max_insert = strstart_ + lookahead() - MIN_MATCH;
                bflush = tally(strstart_ - 1 - prev_match_, prev_length_ - MIN_MATCH);
                lookahead();
                uint32_t reduce = prev_length_ - 1;
                // Account for input consumed through just before the end of the previous match.
                // lookahead is derived, so no explicit mutation is needed here; strstart advances below.
                prev_length_ -= 2;
                do {
                    if (++strstart_ <= max_insert) {
                        volatile uint32_t dummy = insert_string(strstart_);
                        (void)dummy;
                    }
                } while (--prev_length_ != 0);
                (void)reduce;
                match_available_ = false;
                match_length_ = MIN_MATCH - 1;
                ++strstart_;
                if (bflush) flush_block(false);
            } else if (match_available_) {
                bflush = tally(0, in_[strstart_ - 1]);
                ++strstart_;
                if (bflush) flush_block(false);
            } else {
                match_available_ = true;
                ++strstart_;
            }
        }
        if (match_available_) {
            bflush = tally(0, in_[strstart_ - 1]);
            match_available_ = false;
        }
        flush_block(true);
    }
};

inline std::vector<uint8_t> deflate_exact(const uint8_t *data, size_t size, int level = 6, int mem_level = 8, uint32_t token_limit = 0) {
    ZlibExact z(level, mem_level, token_limit);
    return z.compress(data, size);
}


} // namespace zdeflate

inline bool is_gif_pixel_transform(const uint8_t *data, size_t size);
inline bool inverse_gif_pixel_transform(const uint8_t *data, size_t size, std::vector<uint8_t> &out);

inline bool is_predictive_deflate_parse(const ParseResult &parsed) {
    if (parsed.blocks.empty()) return false;
    for (const Block &b : parsed.blocks) {
        if (b.btype != 0 || b.stored_len != b.stored_nlen ||
            b.stored_data.size() != b.stored_len || b.stored_pad_bits.size() > 7) return false;
    }
    return true;
}

inline std::vector<uint8_t> predictive_output_bytes(const ParseResult &parsed) {
    std::vector<uint8_t> out;
    for (const Block &b : parsed.blocks) out.insert(out.end(), b.stored_data.begin(), b.stored_data.end());
    return out;
}

inline bool predictive_preset_params(uint8_t preset, int &level, int &mem_level, uint32_t &token_limit) {
    static constexpr int8_t table[8][2] = {
        {6,8}, {6,9}, {6,8}, {6,8}, {9,8}, {9,9}, {5,8}, {4,8}
    };
    static constexpr uint32_t limits[8] = {
        0, 0, 4096, 32768, 0, 0, 0, 0
    };
    if (preset >= 8) return false;
    level = table[preset][0];
    mem_level = table[preset][1];
    token_limit = limits[preset];
    return true;
}

inline std::vector<uint8_t> encode_predictive_deflate(const ParseResult &parsed) {
    if (!is_predictive_deflate_parse(parsed)) throw Error(ErrorKind::Invalid, "invalid predictive deflate representation");
    uint8_t preset = (uint8_t)parsed.blocks[0].stored_pad_bits.size();
    int level = 6, mem_level = 8;
    uint32_t token_limit = 0;
    if (!predictive_preset_params(preset, level, mem_level, token_limit)) throw Error(ErrorKind::Invalid, "invalid predictive deflate preset");
    std::vector<uint8_t> input = predictive_output_bytes(parsed);
    if (is_gif_pixel_transform(input.data(), input.size())) {
        std::vector<uint8_t> original;
        if (!inverse_gif_pixel_transform(input.data(), input.size(), original)) {
            throw Error(ErrorKind::Invalid, "invalid GIF pixel transform representation");
        }
        input = std::move(original);
    }
    return zdeflate::deflate_exact(input.data(), input.size(), level, mem_level, token_limit);
}

inline ParseResult make_predictive_parse(const ParseResult &original, const std::vector<uint8_t> &output, uint8_t preset) {
    ParseResult p;
    p.output_size = original.output_size;
    p.crc32 = original.crc32;
    p.adler32 = original.adler32;
    p.compressed_size = original.compressed_size;
    p.final_end_bit = original.final_end_bit;
    size_t pos = 0;
    do {
        size_t n = std::min<size_t>(65535, output.size() - pos);
        Block b;
        b.btype = 0;
        b.bfinal = pos + n == output.size() ? 1 : 0;
        b.stored_len = (uint16_t)n;
        b.stored_nlen = (uint16_t)n;
        b.stored_pad_bits.assign(pos == 0 ? preset : 0, 0);
        b.stored_data.assign(output.begin() + (ptrdiff_t)pos, output.begin() + (ptrdiff_t)(pos + n));
        p.blocks.push_back(std::move(b));
        pos += n;
    } while (pos < output.size());
    return p;
}

// ---------------------------------------------------------------------------
// ZIP container validation and parse-preserving logical event serialization
// ---------------------------------------------------------------------------

inline uint16_t read_le16(const uint8_t *p) noexcept {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

inline uint32_t read_le32(const uint8_t *p) noexcept {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline uint64_t read_le64(const uint8_t *p) noexcept {
    return (uint64_t)read_le32(p) | ((uint64_t)read_le32(p + 4) << 32);
}

inline uint32_t read_be32(const uint8_t *p) noexcept {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

enum class ContainerKind : uint8_t { Zip = 0, Gzip = 1, Zlib = 2, Png = 3 };

struct DeflateFragment {
    size_t outer_offset = 0;
    size_t size = 0;
};

struct ZipMember {
    size_t local_offset = 0;
    size_t data_start = 0;
    size_t compressed_size = 0;
    size_t uncompressed_size = 0;
    uint32_t crc32 = 0;
    uint32_t adler32 = 0;
    ContainerKind container = ContainerKind::Zip;
    uint32_t png_row_bytes = 0;
    bool central_backed = false;
    std::vector<uint8_t> name;
    std::vector<DeflateFragment> fragments;
    ParseResult parse;
};

inline std::vector<DeflateFragment> effective_fragments(const ZipMember &m) {
    if (!m.fragments.empty()) return m.fragments;
    return {{m.data_start, m.compressed_size}};
}

inline bool validate_member_fragments(const ZipMember &m) {
    std::vector<DeflateFragment> f = effective_fragments(m);
    if (f.empty()) return false;
    if (m.fragments.empty() && f[0].outer_offset != m.data_start) return false;
    size_t total = 0;
    size_t previous_end = 0;
    for (size_t i = 0; i < f.size(); ++i) {
        if (f[i].size == 0 || f[i].size > std::numeric_limits<size_t>::max() - total) return false;
        if (i && f[i].outer_offset < previous_end) return false;
        if (f[i].outer_offset > std::numeric_limits<size_t>::max() - f[i].size) return false;
        total += f[i].size;
        previous_end = f[i].outer_offset + f[i].size;
    }
    return total == m.compressed_size;
}

inline std::vector<uint8_t> member_deflate_bytes(const uint8_t *data, size_t size, const ZipMember &m) {
    std::vector<uint8_t> out;
    if (!validate_member_fragments(m)) return out;
    size_t total = 0;
    for (const DeflateFragment &f : effective_fragments(m)) {
        if (f.size > std::numeric_limits<size_t>::max() - total) return {};
        total += f.size;
    }
    out.reserve(total);
    for (const DeflateFragment &f : effective_fragments(m)) {
        if (f.outer_offset > size || f.size > size - f.outer_offset) return {};
        out.insert(out.end(), data + f.outer_offset, data + f.outer_offset + f.size);
    }
    return out;
}

inline bool try_predictive_member(const uint8_t *data, size_t size, ZipMember &m) {
    if (m.uncompressed_size > 8ull * 1024ull * 1024ull) return false;
    std::vector<uint8_t> payload = member_deflate_bytes(data, size, m);
    if (payload.size() != m.compressed_size) return false;
    std::vector<uint8_t> output;
    try {
        output = reconstruct_output(m.parse, 8ull * 1024ull * 1024ull);
    } catch (const std::exception &) {
        return false;
    }
    if (output.size() != m.uncompressed_size) return false;
    uint8_t preset_count = output.size() <= 1024ull * 1024ull ? 8 : 1;
    for (uint8_t preset = 0; preset < preset_count; ++preset) {
        int level = 6, mem_level = 8;
        uint32_t token_limit = 0;
        if (!predictive_preset_params(preset, level, mem_level, token_limit)) continue;
        std::vector<uint8_t> enc = zdeflate::deflate_exact(output.data(), output.size(), level, mem_level, token_limit);
        if (enc == payload) {
            m.parse = make_predictive_parse(m.parse, output, preset);
            return true;
        }
    }
    return false;
}


struct ZipScanResult {
    std::vector<ZipMember> members;
    uint64_t deflate_bytes = 0;
    size_t local_candidates = 0;
    size_t central_records = 0;
    size_t rejected_method8 = 0;
    size_t truncated = 0;
    size_t gzip_members = 0;
    size_t zlib_members = 0;
    size_t png_members = 0;
};

inline void finalize_output_stats(ParseResult &parsed, uint64_t max_output = 512ull * 1024ull * 1024ull) {
    std::array<uint8_t, 32768> window{};
    uint64_t outpos = 0;
    Crc32 crc;
    uint32_t adler_a = 1;
    uint32_t adler_b = 0;
    auto append = [&](uint8_t b) {
        if (outpos >= max_output) throw Error(ErrorKind::Resource, "output exceeds resource limit while finalizing parse");
        crc.add(b);
        adler_a += b;
        if (adler_a >= 65521u) adler_a -= 65521u;
        adler_b += adler_a;
        if (adler_b >= 65521u) adler_b -= 65521u;
        window[outpos & 32767u] = b;
        ++outpos;
    };
    for (const Block &block : parsed.blocks) {
        if (block.btype == 0) {
            for (uint8_t b : block.stored_data) append(b);
        } else {
            for (const Token &tok : block.tokens) {
                if (tok.kind == TokenKind::Literal) {
                    append(tok.literal);
                } else if (tok.kind == TokenKind::Match) {
                    if (tok.distance == 0 || tok.distance > outpos) {
                        throw Error(ErrorKind::Invalid, "invalid match distance while finalizing parse");
                    }
                    for (uint32_t i = 0; i < tok.length; ++i) {
                        uint8_t b = window[(outpos - tok.distance) & 32767u];
                        append(b);
                    }
                }
            }
        }
    }
    parsed.output_size = outpos;
    parsed.crc32 = crc.finish();
    parsed.adler32 = (adler_b << 16) | adler_a;
}

inline bool validate_zip_data_descriptor(const uint8_t *data, size_t size, size_t start,
                                         uint32_t crc, uint64_t csize, uint64_t usize) {
    if (start > size) return false;
    for (unsigned use_sig = 0; use_sig <= 1; ++use_sig) {
        size_t pos = start + (use_sig ? 4 : 0);
        if (use_sig) {
            if (start + 4 > size || std::memcmp(data + start, "PK\x07\x08", 4) != 0) continue;
        }
        if (pos + 4 > size) continue;
        if (read_le32(data + pos) != crc) continue;
        pos += 4;
        for (unsigned width : {4u, 8u}) {
            size_t need = pos + (size_t)width * 2;
            if (need > size) continue;
            uint64_t dc = width == 4 ? (uint64_t)read_le32(data + pos) : read_le64(data + pos);
            uint64_t du = width == 4 ? (uint64_t)read_le32(data + pos + width) : read_le64(data + pos + width);
            if (dc == csize && du == usize) return true;
        }
    }
    return false;
}

inline ZipScanResult scan_zip_deflate_members(const uint8_t *data, size_t size,
                                              const ParseOptions &parse_opt = {},
                                              size_t max_members = 100000) {
    struct LocalRec {
        bool header_ok = false;
        size_t offset = 0;
        uint16_t flags = 0;
        uint16_t method = 0;
        uint32_t crc = 0;
        uint32_t csize = 0;
        uint32_t usize = 0;
        size_t data_start = 0;
        std::vector<uint8_t> name;
    };
    struct CentralRec {
        uint16_t flags = 0;
        uint16_t method = 0;
        uint32_t crc = 0;
        uint32_t csize32 = 0;
        uint32_t usize32 = 0;
        uint32_t local_offset32 = 0;
        uint64_t csize = 0;
        uint64_t usize = 0;
        uint64_t local_offset = 0;
        bool zip64 = false;
        std::vector<uint8_t> name;
    };

    std::vector<LocalRec> locals;
    for (size_t pos = 0; pos + 4 <= size;) {
        const uint8_t *q = (const uint8_t *)std::memchr(data + pos, 'P', size - pos);
        if (!q) break;
        size_t at = (size_t)(q - data);
        if (at + 4 > size) break;
        if (std::memcmp(data + at, "PK\x03\x04", 4) != 0) {
            pos = at + 1;
            continue;
        }
        LocalRec r;
        r.offset = at;
        if (at + 30 <= size) {
            r.flags = read_le16(data + at + 6);
            r.method = read_le16(data + at + 8);
            r.crc = read_le32(data + at + 14);
            r.csize = read_le32(data + at + 18);
            r.usize = read_le32(data + at + 22);
            uint16_t nlen = read_le16(data + at + 26);
            uint16_t elen = read_le16(data + at + 28);
            size_t hdr_end = at + 30 + (size_t)nlen + elen;
            if (hdr_end <= size) {
                r.header_ok = true;
                r.data_start = hdr_end;
                r.name.assign(data + at + 30, data + at + 30 + nlen);
            }
        }
        locals.push_back(std::move(r));
        pos = at + 1;
    }

    std::vector<CentralRec> centrals;
    for (size_t pos = 0; pos + 4 <= size;) {
        const uint8_t *q = (const uint8_t *)std::memchr(data + pos, 'P', size - pos);
        if (!q) break;
        size_t at = (size_t)(q - data);
        if (at + 4 > size) break;
        if (std::memcmp(data + at, "PK\x01\x02", 4) != 0) {
            pos = at + 1;
            continue;
        }
        if (at + 46 <= size) {
            CentralRec c;
            c.flags = read_le16(data + at + 8);
            c.method = read_le16(data + at + 10);
            c.crc = read_le32(data + at + 16);
            c.csize32 = read_le32(data + at + 20);
            c.usize32 = read_le32(data + at + 24);
            c.csize = c.csize32;
            c.usize = c.usize32;
            uint16_t nlen = read_le16(data + at + 28);
            uint16_t elen = read_le16(data + at + 30);
            uint16_t clen = read_le16(data + at + 32);
            c.local_offset32 = read_le32(data + at + 42);
            c.local_offset = c.local_offset32;
            size_t fixed_end = at + 46;
            size_t end = fixed_end + (size_t)nlen + elen + clen;
            if (end <= size && fixed_end + (size_t)nlen + elen <= size) {
                c.name.assign(data + fixed_end, data + fixed_end + nlen);

                const uint8_t *extra = data + fixed_end + nlen;
                size_t ep = 0;
                bool need_u = c.usize32 == 0xffffffffu;
                bool need_c = c.csize32 == 0xffffffffu;
                bool need_o = c.local_offset32 == 0xffffffffu;
                while (ep + 4 <= (size_t)elen) {
                    uint16_t tag = read_le16(extra + ep);
                    uint16_t xlen = read_le16(extra + ep + 2);
                    ep += 4;
                    if ((size_t)xlen > (size_t)elen - ep) break;
                    if (tag == 0x0001) {
                        size_t q = ep;
                        auto take64 = [&](uint64_t &v) -> bool {
                            if ((size_t)elen - q < 8 || q + 8 > ep + (size_t)xlen) return false;
                            v = read_le64(extra + q);
                            q += 8;
                            return true;
                        };
                        bool ok = true;
                        if (need_u) ok = ok && take64(c.usize);
                        if (need_c) ok = ok && take64(c.csize);
                        if (need_o) ok = ok && take64(c.local_offset);
                        if (ok && (need_u || need_c || need_o)) c.zip64 = true;
                        break;
                    }
                    ep += xlen;
                }
                centrals.push_back(std::move(c));
            }
        }
        pos = at + 1;
    }

    // Embedded ZIP central offsets are archive-base relative.  Vote for the
    std::unordered_map<int64_t, int> votes;
    for (const CentralRec &c : centrals) {
        for (const LocalRec &r : locals) {
            if (!r.header_ok) continue;
            if (r.method == c.method && r.flags == c.flags && r.name == c.name) {
                int64_t base = (int64_t)r.offset - (int64_t)c.local_offset;
                ++votes[base];
            }
        }
    }
    int64_t zip_base = 0;
    int best_votes = 0;
    for (const auto &kv : votes) {
        if (kv.second > best_votes || (kv.second == best_votes && kv.first == 0)) {
            zip_base = kv.first;
            best_votes = kv.second;
        }
    }
    std::unordered_map<uint64_t, size_t> central_by_local;
    for (size_t i = 0; i < centrals.size(); ++i) {
        if (!central_by_local.count(centrals[i].local_offset)) central_by_local[centrals[i].local_offset] = i;
    }

    ZipScanResult result;
    result.local_candidates = locals.size();
    result.central_records = centrals.size();
    size_t previous_full_end = 0;
    for (const LocalRec &r : locals) {
        if (!r.header_ok) continue;
        if (r.method != 8) continue;
        bool reject = false;
        bool central_backed = false;
        const CentralRec *central = nullptr;
        int64_t rel64 = (int64_t)r.offset - zip_base;
        if (rel64 >= 0) {
            auto it = central_by_local.find((uint64_t)rel64);
            if (it != central_by_local.end()) {
                central = &centrals[it->second];
                central_backed = true;
            }
        }

        if ((r.flags & 1u) != 0 || (central && (central->flags & 1u) != 0)) reject = true;
        if (central && (central->method != r.method || central->flags != r.flags || central->name != r.name)) reject = true;

        uint64_t csize64 = 0;
        uint64_t usize64 = 0;
        uint32_t expected_crc = r.crc;
        bool has_bit3 = (r.flags & 8u) != 0;
        if (!reject) {
            if (has_bit3) {
                if (!central) {
                    reject = true;
                } else {
                    csize64 = central->csize;
                    usize64 = central->usize;
                    expected_crc = central->crc;
                }
            } else {
                csize64 = r.csize;
                usize64 = r.usize;
                if ((r.csize == 0xffffffffu || r.usize == 0xffffffffu)) {
                    if (central && central->zip64) {
                        csize64 = central->csize;
                        usize64 = central->usize;
                    } else {
                        reject = true;
                    }
                }
                if (!reject && central) {
                    if (central->crc != r.crc || central->csize != csize64 || central->usize != usize64) reject = true;
                }
            }
        }
        if (!reject && has_bit3 && central) {
            if (central->csize32 == 0xffffffffu || central->usize32 == 0xffffffffu) {
                if (!central->zip64) reject = true;
            }
        }
        if (!reject && (csize64 > (uint64_t)std::numeric_limits<size_t>::max() ||
                        usize64 > (uint64_t)std::numeric_limits<size_t>::max())) {
            reject = true;
        }
        size_t csize = (size_t)csize64;
        size_t usize = (size_t)usize64;
        if (!reject && (r.data_start > size || csize > size - r.data_start)) {
            ++result.truncated;
            continue;
        }
        if (!reject && r.offset < previous_full_end) reject = true;
        if (!reject && result.members.size() >= max_members) reject = true;
        if (!reject && has_bit3 &&
            !validate_zip_data_descriptor(data, size, r.data_start + csize, expected_crc, csize64, usize64)) {
            reject = true;
        }
        if (reject) {
            ++result.rejected_method8;
            continue;
        }

        ZipMember m;
        m.container = ContainerKind::Zip;
        m.local_offset = r.offset;
        m.data_start = r.data_start;
        m.compressed_size = csize;
        m.uncompressed_size = usize;
        m.crc32 = expected_crc;
        m.central_backed = central_backed;
        m.name = r.name;
        m.fragments.push_back({r.data_start, csize});
        try {
            const uint8_t *payload = data + r.data_start;
            m.parse = parse_deflate(payload, csize, parse_opt);
            std::vector<uint8_t> enc = encode_deflate(m.parse);
            if (enc.size() != csize || std::memcmp(enc.data(), payload, csize) != 0) {
                ++result.rejected_method8;
                continue;
            }
            // Full trailing bytes are container garbage rather than ordinary final-byte
            // padding.  They are valid input to the bitexact codec but are conservative
            // fallback in the ZIP transform policy.
            if (m.parse.trailing_bits.size() >= 8 || m.parse.output_size != usize || m.parse.crc32 != expected_crc) {
                ++result.rejected_method8;
                continue;
            }
            m.adler32 = m.parse.adler32;
        } catch (const Error &) {
            ++result.rejected_method8;
            continue;
        } catch (const std::exception &) {
            ++result.rejected_method8;
            continue;
        }
        previous_full_end = std::max(previous_full_end, r.data_start + csize);
        result.deflate_bytes += csize;
        result.members.push_back(std::move(m));
    }
    return result;
}

inline ZipScanResult scan_gzip_members(const uint8_t *data, size_t size,
                                       const ParseOptions &parse_opt = {},
                                       size_t max_members = 100000) {
    ZipScanResult result;
    size_t pos = 0;
    while (pos + 10 <= size && result.members.size() < max_members &&
           data[pos] == 0x1f && data[pos + 1] == 0x8b && data[pos + 2] == 8) {
        size_t member_start = pos;
        uint8_t flg = data[pos + 3];
        bool bad = (flg & 0xe0u) != 0;
        size_t hp = pos + 10;
        if (!bad && (flg & 0x04u)) { // FEXTRA
            if (hp + 2 > size) bad = true;
            else {
                uint16_t xlen = read_le16(data + hp);
                hp += 2;
                if ((size_t)xlen > size - hp) bad = true;
                else hp += xlen;
            }
        }
        if (!bad && (flg & 0x08u)) { // FNAME
            const uint8_t *z = (const uint8_t *)std::memchr(data + hp, 0, size - hp);
            if (!z) bad = true;
            else hp = (size_t)(z - data) + 1;
        }
        if (!bad && (flg & 0x10u)) { // FCOMMENT
            const uint8_t *z = (const uint8_t *)std::memchr(data + hp, 0, size - hp);
            if (!z) bad = true;
            else hp = (size_t)(z - data) + 1;
        }
        if (!bad && (flg & 0x02u)) { // FHCRC: low 16 bits of CRC-32(header)
            if (hp + 2 > size) bad = true;
            else {
                uint16_t expected = read_le16(data + hp);
                uint16_t actual = (uint16_t)(Crc32::compute(data + member_start, hp - member_start) & 0xffffu);
                if (expected != actual) bad = true;
                hp += 2;
            }
        }
        ++result.local_candidates;
        if (bad) {
            ++result.rejected_method8;
            break;
        }

        size_t payload_start = hp;
        try {
            ParseResult parsed = parse_deflate_prefix(data + payload_start, size - payload_start, parse_opt);
            size_t csize = parsed.compressed_size;
            if (csize == 0 || payload_start + csize + 8 > size) {
                ++result.truncated;
                break;
            }
            const uint8_t *payload = data + payload_start;
            std::vector<uint8_t> enc = encode_deflate(parsed);
            size_t trailer = payload_start + csize;
            uint32_t expected_crc = read_le32(data + trailer);
            uint32_t expected_isize = read_le32(data + trailer + 4);
            if (enc.size() != csize || std::memcmp(enc.data(), payload, csize) != 0 ||
                parsed.crc32 != expected_crc ||
                (uint32_t)(parsed.output_size & 0xffffffffu) != expected_isize) {
                ++result.rejected_method8;
                break;
            }
            ZipMember m;
            m.container = ContainerKind::Gzip;
            m.local_offset = member_start;
            m.data_start = payload_start;
            m.compressed_size = csize;
            m.uncompressed_size = (size_t)parsed.output_size;
            m.crc32 = expected_crc;
            m.adler32 = parsed.adler32;
            m.fragments.push_back({payload_start, csize});
            m.parse = std::move(parsed);
            result.deflate_bytes += csize;
            result.members.push_back(std::move(m));
            ++result.gzip_members;
            pos = trailer + 8;
        } catch (const Error &) {
            ++result.rejected_method8;
            break;
        } catch (const std::exception &) {
            ++result.rejected_method8;
            break;
        }
    }
    return result;
}

inline bool validate_zlib_stream_exact(const uint8_t *zstream, size_t size,
                                       ParseResult &parsed, size_t &deflate_size,
                                       const ParseOptions &parse_opt = {}) {
    if (size < 7) return false;
    uint8_t cmf = zstream[0];
    uint8_t flg = zstream[1];
    if ((cmf & 0x0f) != 8) return false;
    if ((cmf >> 4) > 7) return false;
    if (((unsigned)cmf * 256u + flg) % 31u != 0) return false;
    if ((flg & 0x20u) != 0) return false; // preset dictionaries intentionally fall back
    try {
        parsed = parse_deflate_prefix(zstream + 2, size - 2, parse_opt);
        deflate_size = parsed.compressed_size;
        if (deflate_size == 0 || deflate_size > size - 6) return false;
        if (2 + deflate_size + 4 != size) return false;
        std::vector<uint8_t> enc = encode_deflate(parsed);
        if (enc.size() != deflate_size || std::memcmp(enc.data(), zstream + 2, deflate_size) != 0) return false;
        uint32_t expected_adler = read_be32(zstream + 2 + deflate_size);
        return parsed.adler32 == expected_adler;
    } catch (const Error &) {
        return false;
    } catch (const std::exception &) {
        return false;
    }
}

inline ZipScanResult scan_zlib_stream(const uint8_t *data, size_t size,
                                      const ParseOptions &parse_opt = {}) {
    ZipScanResult result;
    result.local_candidates = 1;
    if (size < 7) return result;
    uint8_t cmf = data[0];
    uint8_t flg = data[1];
    if ((cmf & 0x0f) != 8 || (cmf >> 4) > 7 || ((unsigned)cmf * 256u + flg) % 31u != 0 || (flg & 0x20u)) {
        return result;
    }
    ParseResult parsed;
    size_t csize = 0;
    if (!validate_zlib_stream_exact(data, size, parsed, csize, parse_opt)) {
        ++result.rejected_method8;
        return result;
    }
    ZipMember m;
    m.container = ContainerKind::Zlib;
    m.local_offset = 0;
    m.data_start = 2;
    m.compressed_size = csize;
    m.uncompressed_size = (size_t)parsed.output_size;
    m.crc32 = parsed.crc32;
    m.adler32 = parsed.adler32;
    m.fragments.push_back({2, csize});
    m.parse = std::move(parsed);
    result.deflate_bytes = csize;
    result.zlib_members = 1;
    result.members.push_back(std::move(m));
    return result;
}

inline ZipScanResult scan_png_idat(const uint8_t *data, size_t size,
                                   const ParseOptions &parse_opt = {}) {
    static constexpr uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    ZipScanResult result;
    if (size < 8 || std::memcmp(data, sig, 8) != 0) return result;
    result.local_candidates = 1;

    struct IdatPart {
        size_t payload_offset = 0;
        size_t size = 0;
    };
    std::vector<IdatPart> parts;
    bool valid = true;
    bool first_chunk = true;
    bool in_idat_run = false;
    bool ended_idat_run = false;
    bool saw_iend = false;
    uint32_t width = 0;
    uint32_t height = 0;
    unsigned bit_depth = 0;
    unsigned color_type = 0;
    unsigned interlace = 0;

    size_t pos = 8;
    while (valid && !saw_iend) {
        if (pos + 12 > size) {
            valid = false;
            break;
        }
        uint32_t len32 = read_be32(data + pos);
        size_t len = (size_t)len32;
        if ((uint64_t)pos + 12ull + len32 > (uint64_t)size) {
            valid = false;
            break;
        }
        const uint8_t *type = data + pos + 4;
        const uint8_t *payload = data + pos + 8;
        uint32_t expected_crc = read_be32(data + pos + 8 + len);
        Crc32 chunk_crc;
        chunk_crc.add(type, 4);
        chunk_crc.add(payload, len);
        if (chunk_crc.finish() != expected_crc) {
            valid = false;
            break;
        }

        bool is_ihdr = std::memcmp(type, "IHDR", 4) == 0;
        bool is_idat = std::memcmp(type, "IDAT", 4) == 0;
        bool is_iend = std::memcmp(type, "IEND", 4) == 0;
        if (first_chunk) {
            if (!is_ihdr || len != 13) {
                valid = false;
                break;
            }
            width = read_be32(payload);
            height = read_be32(payload + 4);
            bit_depth = payload[8];
            color_type = payload[9];
            unsigned compression = payload[10];
            unsigned filter = payload[11];
            interlace = payload[12];
            if (width == 0 || height == 0 || compression != 0 || filter != 0 || interlace > 1) valid = false;
            unsigned channels = 0;
            bool depth_ok = false;
            switch (color_type) {
                case 0: channels = 1; depth_ok = bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8 || bit_depth == 16; break;
                case 2: channels = 3; depth_ok = bit_depth == 8 || bit_depth == 16; break;
                case 3: channels = 1; depth_ok = bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8; break;
                case 4: channels = 2; depth_ok = bit_depth == 8 || bit_depth == 16; break;
                case 6: channels = 4; depth_ok = bit_depth == 8 || bit_depth == 16; break;
                default: break;
            }
            if (!depth_ok) valid = false;
            (void)channels;
        } else if (is_ihdr) {
            valid = false;
        }
        if (is_idat) {
            if (ended_idat_run) valid = false;
            in_idat_run = true;
            if (len) parts.push_back({pos + 8, len});
        } else if (in_idat_run) {
            ended_idat_run = true;
        }
        if (is_iend) {
            if (len != 0) valid = false;
            saw_iend = true;
        }
        first_chunk = false;
        pos += 12 + len;
    }
    if (!valid || !saw_iend || parts.empty()) {
        ++result.rejected_method8;
        return result;
    }

    size_t zlen = 0;
    for (const IdatPart &part : parts) {
        if (part.size > std::numeric_limits<size_t>::max() - zlen) {
            ++result.rejected_method8;
            return result;
        }
        zlen += part.size;
    }
    std::vector<uint8_t> zstream;
    zstream.reserve(zlen);
    for (const IdatPart &part : parts) {
        zstream.insert(zstream.end(), data + part.payload_offset, data + part.payload_offset + part.size);
    }

    ParseResult parsed;
    size_t csize = 0;
    if (!validate_zlib_stream_exact(zstream.data(), zstream.size(), parsed, csize, parse_opt)) {
        ++result.rejected_method8;
        return result;
    }

    size_t logical_pos = 0;
    size_t deflate_begin = 2;
    size_t deflate_end = 2 + csize;
    std::vector<DeflateFragment> fragments;
    for (const IdatPart &part : parts) {
        size_t part_end = logical_pos + part.size;
        size_t a = std::max(logical_pos, deflate_begin);
        size_t b = std::min(part_end, deflate_end);
        if (a < b) {
            fragments.push_back({part.payload_offset + (a - logical_pos), b - a});
        }
        logical_pos = part_end;
    }
    size_t fragment_total = 0;
    for (const DeflateFragment &f : fragments) fragment_total += f.size;
    if (fragment_total != csize || fragments.empty()) {
        ++result.rejected_method8;
        return result;
    }

    unsigned channels = 0;
    switch (color_type) {
        case 0: case 3: channels = 1; break;
        case 2: channels = 3; break;
        case 4: channels = 2; break;
        case 6: channels = 4; break;
    }
    uint64_t row_bytes64 = 0;
    if (interlace == 0) {
        row_bytes64 = 1 + ((uint64_t)width * channels * bit_depth + 7) / 8;
    }

    if (interlace == 0 && row_bytes64 != 0 &&
        (uint64_t)parsed.output_size != row_bytes64 * (uint64_t)height) {
        ++result.rejected_method8;
        return result;
    }

    ZipMember m;
    m.container = ContainerKind::Png;
    m.local_offset = 0;
    m.data_start = fragments.front().outer_offset;
    m.compressed_size = csize;
    m.uncompressed_size = (size_t)parsed.output_size;
    m.crc32 = parsed.crc32;
    m.adler32 = parsed.adler32;
    m.png_row_bytes = row_bytes64 <= 0xffffffffull ? (uint32_t)row_bytes64 : 0;
    m.fragments = std::move(fragments);
    m.parse = std::move(parsed);
    result.deflate_bytes = csize;
    result.png_members = 1;
    result.members.push_back(std::move(m));
    return result;
}

// ---------------------------------------------------------------------------
// Conservative single-image GIF LZW analysis and parse-preserving pixel
// representation.  The transform is accepted only when re-encoding the decoded
// pixels reproduces the original compressed sub-block bytes exactly; all other
// GIFs keep the ordinary predictive-DEFLATE byte representation.
// ---------------------------------------------------------------------------

inline void gif_write_uv(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 128) {
        out.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

inline bool gif_read_uv(const uint8_t *data, size_t size, size_t &pos, uint64_t &v) noexcept {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 10; ++i) {
        if (pos >= size) return false;
        uint8_t b = data[pos++];
        if (shift == 63 && (b & 0x7e)) return false;
        v |= (uint64_t)(b & 0x7f) << shift;
        if ((b & 0x80) == 0) return true;
        shift += 7;
    }
    return false;
}

struct GifSubblockSpan {
    size_t data_pos = 0;
    size_t size = 0;
};

struct GifImageParse {
    size_t first_length_pos = 0;
    size_t end_pos = 0;
    size_t payload_size = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    uint8_t packed = 0;
    uint8_t lzw_min_code_size = 0;
    bool interlace = false;
    std::vector<uint8_t> compressed;
    std::vector<GifSubblockSpan> spans;
};

struct GifFileParse {
    bool ok = false;
    std::vector<GifImageParse> images;
};

inline bool gif_skip_subblocks(const uint8_t *data, size_t size, size_t &pos) {
    while (true) {
        if (pos >= size) return false;
        uint8_t n = data[pos++];
        if (n == 0) return true;
        if ((size_t)n > size - pos) return false;
        pos += n;
    }
}

inline GifFileParse parse_gif_file_structure(const uint8_t *data, size_t size) {
    GifFileParse out;
    if (size < 13) return out;
    if (std::memcmp(data, "GIF87a", 6) != 0 && std::memcmp(data, "GIF89a", 6) != 0) return out;
    size_t pos = 6;
    uint8_t packed = data[pos + 4];
    pos += 7;
    if ((packed & 0x80u) != 0) {
        size_t n = 3u * (1u << ((packed & 7u) + 1u));
        if (n > size - pos) return out;
        pos += n;
    }
    bool trailer = false;
    while (pos < size) {
        uint8_t introducer = data[pos++];
        if (introducer == 0x3b) {
            trailer = true;
            break;
        }
        if (introducer == 0x21) {
            if (pos >= size) return out;
            ++pos; // extension label
            if (!gif_skip_subblocks(data, size, pos)) return out;
            continue;
        }
        if (introducer != 0x2c) return out;
        if (pos + 9 > size) return out;
        GifImageParse img;
        img.width = read_le16(data + pos + 4);
        img.height = read_le16(data + pos + 6);
        img.packed = data[pos + 8];
        img.interlace = (img.packed & 0x40u) != 0;
        pos += 9;
        if ((img.packed & 0x80u) != 0) {
            size_t n = 3u * (1u << ((img.packed & 7u) + 1u));
            if (n > size - pos) return out;
            pos += n;
        }
        if (pos >= size) return out;
        img.lzw_min_code_size = data[pos++];
        img.first_length_pos = pos;
        while (true) {
            if (pos >= size) return out;
            uint8_t n = data[pos++];
            if (n == 0) break;
            if ((size_t)n > size - pos) return out;
            img.spans.push_back({pos, (size_t)n});
            img.compressed.insert(img.compressed.end(), data + pos, data + pos + n);
            img.payload_size += n;
            pos += n;
        }
        img.end_pos = pos;
        out.images.push_back(std::move(img));
    }
    out.ok = trailer && !out.images.empty();
    return out;
}

class GifBitReader {
public:
    GifBitReader(const uint8_t *data, size_t size) : data_(data), bits_(size * 8) {}
    size_t bitpos() const noexcept { return pos_; }
    int read(unsigned n) {
        if (n > 12 || n > bits_ - pos_) return -1;
        int v = 0;
        for (unsigned i = 0; i < n; ++i) {
            v |= (int)((data_[pos_ >> 3] >> (pos_ & 7)) & 1u) << i;
            ++pos_;
        }
        return v;
    }
    bool remaining_bits_zero() const {
        for (size_t i = pos_; i < bits_; ++i) {
            if ((data_[i >> 3] >> (i & 7)) & 1u) return false;
        }
        return true;
    }
private:
    const uint8_t *data_;
    size_t bits_;
    size_t pos_ = 0;
};

class GifBitWriter {
public:
    void write(uint32_t v, unsigned n) {
        for (unsigned i = 0; i < n; ++i) {
            if ((pos_ & 7u) == 0) out_.push_back(0);
            if ((v >> i) & 1u) out_.back() |= (uint8_t)(1u << (pos_ & 7u));
            ++pos_;
        }
    }
    const std::vector<uint8_t> &bytes() const noexcept { return out_; }
    size_t bitpos() const noexcept { return pos_; }
private:
    std::vector<uint8_t> out_;
    size_t pos_ = 0;
};

struct GifLzwDecodeResult {
    bool ok = false;
    size_t end_bitpos = 0;
    std::vector<uint8_t> pixels;
    std::vector<uint64_t> clear_ordinals;
};

inline GifLzwDecodeResult gif_lzw_decode(const uint8_t *data, size_t size, unsigned min_code_size,
                                         size_t expected_pixels, size_t max_output = 64ull * 1024ull * 1024ull) {
    GifLzwDecodeResult result;
    if (min_code_size < 2 || min_code_size > 8 || expected_pixels > max_output) return result;
    const uint16_t clear = (uint16_t)(1u << min_code_size);
    const uint16_t end = (uint16_t)(clear + 1u);
    std::array<uint16_t, 4096> prefix{};
    std::array<uint16_t, 4096> length{};
    std::array<uint8_t, 4096> suffix{};
    auto reset_tables = [&](uint16_t &next, unsigned &code_size) {
        for (uint16_t i = 0; i < clear; ++i) {
            prefix[i] = 0;
            length[i] = 1;
            suffix[i] = (uint8_t)i;
        }
        next = (uint16_t)(end + 1u);
        code_size = min_code_size + 1;
    };
    uint16_t next = 0;
    unsigned code_size = 0;
    reset_tables(next, code_size);
    GifBitReader reader(data, size);
    result.pixels.reserve(expected_pixels);
    bool have_old = false;
    uint16_t old_code = 0;
    uint64_t ordinal = 0;

    auto materialize = [&](uint16_t code, std::vector<uint8_t> &out) -> bool {
        if (code >= next || length[code] == 0 || length[code] > 4096) return false;
        size_t n = length[code];
        if (n > max_output - out.size()) return false;
        size_t base = out.size();
        out.resize(base + n);
        uint16_t walk = code;
        for (size_t steps = 0; steps < 4096 && n != 0; ++steps) {
            out[base + --n] = suffix[walk];
            if (n == 0) break;
            if (walk < clear) return false;
            walk = prefix[walk];
        }
        return n == 0;
    };
    auto first_char = [&](uint16_t code, uint8_t &c) -> bool {
        uint16_t walk = code;
        for (size_t steps = 0; steps < 4096; ++steps) {
            if (walk < clear) {
                c = suffix[walk];
                return true;
            }
            if (walk >= next || walk == prefix[walk]) return false;
            walk = prefix[walk];
        }
        return false;
    };

    while (true) {
        int c = reader.read(code_size);
        if (c < 0) return result;
        uint16_t code = (uint16_t)c;
        if (code == clear) {
            result.clear_ordinals.push_back(ordinal);
            reset_tables(next, code_size);
            have_old = false;
        } else if (code == end) {
            result.end_bitpos = reader.bitpos();
            if (!reader.remaining_bits_zero()) return result;
            break;
        } else {
            std::vector<uint8_t> entry;
            uint8_t first = 0;
            if (!have_old) {
                if (code >= clear || !materialize(code, result.pixels)) return result;
                if (!first_char(code, first)) return result;
            } else {
                bool kw = false;
                if (code < next) {
                    if (!materialize(code, result.pixels)) return result;
                } else if (code == next) {
                    if (!materialize(old_code, result.pixels)) return result;
                    uint8_t old_first = 0;
                    if (!first_char(old_code, old_first)) return result;
                    if (result.pixels.size() >= max_output) return result;
                    result.pixels.push_back(old_first);
                    kw = true;
                } else {
                    return result;
                }
                size_t entry_start = result.pixels.size();
                (void)entry_start;
                if (!first_char(code == next && kw ? old_code : code, first)) return result;
                if (next < 4096) {
                    prefix[next] = old_code;
                    suffix[next] = first;
                    length[next] = (uint16_t)std::min<uint32_t>(4096, (uint32_t)length[old_code] + 1u);
                    ++next;
                    if (next == (1u << code_size) && code_size < 12) ++code_size;
                }
            }
            old_code = code;
            have_old = true;
        }
        ++ordinal;
        if (result.pixels.size() > expected_pixels) return result;
    }
    result.ok = result.pixels.size() == expected_pixels;
    return result;
}

inline std::vector<uint8_t> gif_interlace_to_raster(const std::vector<uint8_t> &storage,
                                                    uint16_t width, uint16_t height) {
    std::vector<uint8_t> out(storage.size());
    size_t pos = 0;
    static constexpr unsigned starts[4] = {0, 4, 2, 1};
    static constexpr unsigned steps[4] = {8, 8, 4, 2};
    for (unsigned pass = 0; pass < 4; ++pass) {
        for (uint32_t y = starts[pass]; y < height; y += steps[pass]) {
            size_t row = (size_t)y * width;
            if (pos + width > storage.size() || row + width > out.size()) return {};
            std::memcpy(out.data() + row, storage.data() + pos, width);
            pos += width;
        }
    }
    if (pos != storage.size()) return {};
    return out;
}

inline std::vector<uint8_t> gif_raster_to_interlace(const uint8_t *raster,
                                                    uint16_t width, uint16_t height) {
    size_t total = (size_t)width * height;
    std::vector<uint8_t> out;
    out.reserve(total);
    static constexpr unsigned starts[4] = {0, 4, 2, 1};
    static constexpr unsigned steps[4] = {8, 8, 4, 2};
    for (unsigned pass = 0; pass < 4; ++pass) {
        for (uint32_t y = starts[pass]; y < height; y += steps[pass]) {
            size_t row = (size_t)y * width;
            if (row + width > total) return {};
            out.insert(out.end(), raster + row, raster + row + width);
        }
    }
    return out;
}

inline std::vector<uint8_t> gif_lzw_encode_greedy(const uint8_t *pixels, size_t pixel_count,
                                                  unsigned min_code_size,
                                                  const std::vector<uint64_t> &forced_clears) {
    if (min_code_size < 2 || min_code_size > 8 || pixel_count == 0) return {};
    const uint16_t clear = (uint16_t)(1u << min_code_size);
    const uint16_t end = (uint16_t)(clear + 1u);
    GifBitWriter writer;
    std::unordered_map<uint32_t, uint16_t> table;
    table.reserve(4096);
    uint16_t next = 0;
    unsigned code_size = 0;
    auto reset_tables = [&]() {
        table.clear();
        next = (uint16_t)(end + 1u);
        code_size = min_code_size + 1;
    };
    reset_tables();
    uint64_t ordinal = 0;
    size_t force_index = 0;
    auto write_code = [&](uint16_t code) {
        writer.write(code, code_size);
        ++ordinal;
    };
    auto write_clear = [&]() {
        write_code(clear);
        reset_tables();
    };
    write_clear();
    ordinal = 1; // initial clear occupies ordinal zero; the next emitted code is ordinal one
    uint16_t prefix_code = pixels[0];
    for (size_t i = 1; i < pixel_count; ++i) {
        uint8_t k = pixels[i];
        uint32_t key = ((uint32_t)prefix_code << 8) | k;
        auto it = table.find(key);
        if (it != table.end()) {
            prefix_code = it->second;
            continue;
        }
        write_code(prefix_code);
        if (next < 4096) {
            table[key] = next;
            ++next;
            if (next > (1u << code_size) && code_size < 12) ++code_size;
        }
        if (force_index < forced_clears.size() && ordinal == forced_clears[force_index]) {
            ++force_index;
            write_clear();
        }
        prefix_code = k;
    }
    write_code(prefix_code);
    write_code(end);
    if (force_index != forced_clears.size()) return {};
    return writer.bytes();
}

inline void gif_append_le32(std::vector<uint8_t> &out, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) out.push_back((uint8_t)(v >> (8 * i)));
}

struct GifTransform {
    bool ok = false;
    uint16_t row_stride = 0;
    std::vector<uint8_t> bytes;
};

inline GifTransform build_gif_pixel_transform(const uint8_t *data, size_t size) {
    GifTransform result;
    GifFileParse parsed = parse_gif_file_structure(data, size);
    if (!parsed.ok || parsed.images.size() != 1) return result;
    const GifImageParse &img = parsed.images[0];
    if (img.width == 0 || img.height == 0 || img.lzw_min_code_size < 2 || img.lzw_min_code_size > 8) return result;
    size_t pixel_count = (size_t)img.width * img.height;
    if (pixel_count == 0 || pixel_count > 64ull * 1024ull * 1024ull) return result;
    GifLzwDecodeResult dec = gif_lzw_decode(img.compressed.data(), img.compressed.size(),
                                          img.lzw_min_code_size, pixel_count);
    if (!dec.ok || dec.clear_ordinals.empty() || dec.clear_ordinals[0] != 0) return result;
    std::vector<uint64_t> forced(dec.clear_ordinals.begin() + 1, dec.clear_ordinals.end());
    std::vector<uint8_t> core = gif_lzw_encode_greedy(dec.pixels.data(), dec.pixels.size(),
                                                      img.lzw_min_code_size, forced);
    if (core.empty() || core.size() > img.compressed.size()) return result;
    size_t core_bytes = (dec.end_bitpos + 7) / 8;
    if (core.size() != core_bytes || img.compressed.size() < core.size()) return result;
    if (!std::equal(core.begin(), core.end(), img.compressed.begin())) return result;
    size_t trailing_zero = img.compressed.size() - core.size();
    for (size_t i = core.size(); i < img.compressed.size(); ++i) {
        if (img.compressed[i] != 0) return result;
    }

    std::vector<uint8_t> raster;
    if (img.interlace) {
        raster = gif_interlace_to_raster(dec.pixels, img.width, img.height);
    } else {
        raster = dec.pixels;
    }
    if (raster.size() != pixel_count) return result;

    std::vector<uint8_t> skeleton;
    skeleton.reserve(size - img.payload_size);
    size_t pos = 0;
    size_t skeleton_first_length = 0;
    size_t removed_before_first = 0;
    for (const GifSubblockSpan &span : img.spans) {
        if (span.data_pos < pos) return result;
        skeleton.insert(skeleton.end(), data + pos, data + span.data_pos);
        pos = span.data_pos + span.size;
    }
    for (const GifSubblockSpan &span : img.spans) {
        if (span.data_pos <= img.first_length_pos) removed_before_first += span.size;
    }
    skeleton_first_length = img.first_length_pos - removed_before_first;
    skeleton.insert(skeleton.end(), data + pos, data + size);
    if (skeleton.size() != size - img.payload_size) return result;

    static constexpr uint8_t magic[8] = {'N', 'C', 'G', 'I', 'F', '0', '1', 'A'};
    result.bytes.insert(result.bytes.end(), magic, magic + 8);
    gif_write_uv(result.bytes, size);
    gif_append_le32(result.bytes, Crc32::compute(data, size));
    gif_write_uv(result.bytes, 1); // one image stream
    gif_write_uv(result.bytes, skeleton.size());
    gif_write_uv(result.bytes, skeleton_first_length);
    gif_write_uv(result.bytes, img.width);
    gif_write_uv(result.bytes, img.height);
    gif_write_uv(result.bytes, img.lzw_min_code_size);
    gif_write_uv(result.bytes, img.interlace ? 1 : 0);
    gif_write_uv(result.bytes, pixel_count);
    gif_write_uv(result.bytes, trailing_zero);
    gif_write_uv(result.bytes, forced.size());
    uint64_t previous_clear = 0;
    for (uint64_t x : forced) {
        if (x <= previous_clear) return result;
        gif_write_uv(result.bytes, x - previous_clear);
        previous_clear = x;
    }
    result.bytes.insert(result.bytes.end(), skeleton.begin(), skeleton.end());
    result.bytes.insert(result.bytes.end(), raster.begin(), raster.end());
    result.row_stride = img.width;
    result.ok = true;
    return result;
}

inline bool inverse_gif_pixel_transform(const uint8_t *data, size_t size, std::vector<uint8_t> &out) {
    static constexpr uint8_t magic[8] = {'N', 'C', 'G', 'I', 'F', '0', '1', 'A'};
    if (size < 8 || std::memcmp(data, magic, 8) != 0) return false;
    size_t pos = 8;
    auto uv = [&]() -> uint64_t {
        uint64_t v = 0;
        if (!gif_read_uv(data, size, pos, v)) throw Error(ErrorKind::Invalid, "truncated GIF transform metadata");
        return v;
    };
    uint64_t original_size = uv();
    if (original_size > 64ull * 1024ull * 1024ull) throw Error(ErrorKind::Resource, "GIF transform output too large");
    if (pos + 4 > size) throw Error(ErrorKind::Truncated, "truncated GIF transform CRC");
    uint32_t expected_crc = read_le32(data + pos);
    pos += 4;
    uint64_t image_count = uv();
    uint64_t skeleton_size = uv();
    uint64_t first_length = uv();
    uint64_t width = uv();
    uint64_t height = uv();
    uint64_t min_code_size = uv();
    uint64_t flags = uv();
    uint64_t pixel_count = uv();
    uint64_t trailing_zero = uv();
    uint64_t clear_count = uv();
    if (image_count != 1 || width == 0 || width > 65535 || height == 0 || height > 65535 ||
        min_code_size < 2 || min_code_size > 8 || (flags & ~1ull) != 0 ||
        pixel_count != width * height || pixel_count == 0 || pixel_count > 64ull * 1024ull * 1024ull ||
        clear_count > 4096 || skeleton_size > size) {
        throw Error(ErrorKind::Invalid, "invalid GIF transform metadata");
    }
    std::vector<uint64_t> forced;
    forced.reserve((size_t)clear_count);
    uint64_t previous_clear = 0;
    for (uint64_t i = 0; i < clear_count; ++i) {
        uint64_t delta = uv();
        if (delta == 0 || delta > (1ull << 32) || previous_clear + delta <= previous_clear) {
            throw Error(ErrorKind::Invalid, "invalid GIF clear ordinal delta");
        }
        previous_clear += delta;
        forced.push_back(previous_clear);
    }
    if (skeleton_size > size - pos || pixel_count > size - pos - (size_t)skeleton_size) {
        throw Error(ErrorKind::Truncated, "truncated GIF transform payload");
    }
    const uint8_t *skeleton = data + pos;
    pos += (size_t)skeleton_size;
    const uint8_t *raster = data + pos;
    pos += (size_t)pixel_count;
    if (pos != size) throw Error(ErrorKind::Invalid, "GIF transform has trailing garbage");
    if (first_length >= skeleton_size) throw Error(ErrorKind::Invalid, "GIF image offset out of range");

    std::vector<uint8_t> storage;
    if ((flags & 1u) != 0) {
        storage = gif_raster_to_interlace(raster, (uint16_t)width, (uint16_t)height);
    } else {
        storage.assign(raster, raster + (size_t)pixel_count);
    }
    if (storage.size() != pixel_count) throw Error(ErrorKind::Invalid, "GIF raster conversion failed");
    std::vector<uint8_t> core = gif_lzw_encode_greedy(storage.data(), storage.size(),
                                                      (unsigned)min_code_size, forced);
    if (core.empty()) throw Error(ErrorKind::Invalid, "GIF LZW re-encode failed");
    if ((uint64_t)core.size() + trailing_zero < core.size()) throw Error(ErrorKind::Resource, "GIF compressed size overflow");
    std::vector<uint8_t> payload = core;
    payload.insert(payload.end(), (size_t)trailing_zero, 0);

    out.clear();
    out.reserve((size_t)original_size);
    size_t spos = 0;
    auto copy_skeleton = [&](size_t end) {
        if (end < spos || end > skeleton_size) throw Error(ErrorKind::Invalid, "GIF skeleton span out of order");
        out.insert(out.end(), skeleton + spos, skeleton + end);
        spos = end;
    };
    copy_skeleton((size_t)first_length);
    size_t payload_pos = 0;
    bool terminator = false;
    while (spos < skeleton_size) {
        uint8_t n = skeleton[spos++];
        out.push_back(n);
        if (n == 0) {
            terminator = true;
            break;
        }
        if ((size_t)n > payload.size() - payload_pos) throw Error(ErrorKind::Invalid, "GIF subblock exceeds re-encoded payload");
        out.insert(out.end(), payload.begin() + (ptrdiff_t)payload_pos,
                   payload.begin() + (ptrdiff_t)(payload_pos + n));
        payload_pos += n;
    }
    if (!terminator || payload_pos != payload.size()) throw Error(ErrorKind::Invalid, "GIF payload/subblock size mismatch");
    copy_skeleton((size_t)skeleton_size);
    if (out.size() != original_size) throw Error(ErrorKind::Invalid, "GIF inverse output size mismatch");
    if (Crc32::compute(out.data(), out.size()) != expected_crc) throw Error(ErrorKind::Invalid, "GIF inverse output CRC mismatch");
    return true;
}

inline bool is_gif_pixel_transform(const uint8_t *data, size_t size) {
    static constexpr uint8_t magic[8] = {'N', 'C', 'G', 'I', 'F', '0', '1', 'A'};
    return size >= 8 && std::memcmp(data, magic, 8) == 0;
}

inline bool try_gif_pixel_transform_member(ZipMember &m) {
    if (!is_predictive_deflate_parse(m.parse) || m.png_row_bytes != 0) return false;
    std::vector<uint8_t> input = predictive_output_bytes(m.parse);
    if (input.size() < 13) return false;
    GifTransform xf = build_gif_pixel_transform(input.data(), input.size());
    if (!xf.ok) return false;
    std::vector<uint8_t> inverse_check;
    if (!inverse_gif_pixel_transform(xf.bytes.data(), xf.bytes.size(), inverse_check) || inverse_check != input) return false;
    uint8_t preset = 0;
    if (!m.parse.blocks.empty()) preset = (uint8_t)m.parse.blocks[0].stored_pad_bits.size();
    ParseResult replacement = make_predictive_parse(m.parse, xf.bytes, preset);
    replacement.output_size = xf.bytes.size();
    replacement.crc32 = Crc32::compute(xf.bytes.data(), xf.bytes.size());
    uint32_t a = 1, b = 0;
    for (uint8_t x : xf.bytes) {
        a += x;
        if (a >= 65521u) a -= 65521u;
        b += a;
        if (b >= 65521u) b -= 65521u;
    }
    replacement.adler32 = (b << 16) | a;
    m.parse = std::move(replacement);
    m.uncompressed_size = xf.bytes.size();
    m.png_row_bytes = xf.row_stride;
    return true;
}

inline std::string member_extension_key(const std::vector<uint8_t> &name) {
    if (name.empty()) return {};
    size_t slash = std::numeric_limits<size_t>::max();
    size_t dot = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < name.size(); ++i) {
        if (name[i] == '/' || name[i] == '\\') slash = i;
        if (name[i] == '.') dot = i;
    }
    size_t base = slash == std::numeric_limits<size_t>::max() ? 0 : slash + 1;
    if (dot == std::numeric_limits<size_t>::max() || dot < base || dot + 1 >= name.size()) return {};
    size_t n = std::min<size_t>(32, name.size() - dot - 1);
    std::string out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = name[dot + 1 + i];
        if (c >= 'A' && c <= 'Z') c = (uint8_t)(c + ('a' - 'A'));
        if (c < 32 || c == 127) return {};
        out.push_back((char)c);
    }
    return out;
}

inline std::vector<uint8_t> parse_output_sample(const ParseResult &parsed, size_t max_bytes) {
    std::vector<uint8_t> out;
    out.reserve(std::min<size_t>(max_bytes, 4096));
    std::array<uint8_t, 32768> window{};
    uint64_t outpos = 0;
    auto append = [&](uint8_t b) {
        if (out.size() < max_bytes) out.push_back(b);
        window[outpos & 32767u] = b;
        ++outpos;
    };
    for (const Block &block : parsed.blocks) {
        if (block.btype == 0) {
            for (uint8_t b : block.stored_data) append(b);
        } else {
            for (const Token &tok : block.tokens) {
                if (tok.kind == TokenKind::Literal) {
                    append(tok.literal);
                } else if (tok.kind == TokenKind::Match) {
                    if (tok.distance == 0 || tok.distance > outpos) return out;
                    for (uint32_t i = 0; i < tok.length; ++i) {
                        uint8_t b = window[(outpos - tok.distance) & 32767u];
                        append(b);
                    }
                }
                if (outpos >= max_bytes) return out;
            }
        }
        if (outpos >= max_bytes) return out;
    }
    return out;
}

inline bool member_output_looks_binary(const ZipMember &m) {
    std::vector<uint8_t> sample = parse_output_sample(m.parse, 8192);
    if (sample.empty()) return false;
    size_t control = 0;
    for (uint8_t c : sample) {
        if (c == 0) return true;
        if ((c < 32 && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\b') || c == 127) ++control;
    }
    return control * 32 > sample.size();
}

inline void regroup_zip_members_by_type(std::vector<ZipMember> &members) {
    if (members.size() < 4) return;
    for (const ZipMember &m : members) {
        if (m.container != ContainerKind::Zip || m.fragments.empty() || !validate_member_fragments(m)) return;
    }
    struct Keyed {
        size_t index = 0;
        bool binary = false;
        std::string extension;
    };
    std::vector<Keyed> keys;
    keys.reserve(members.size());
    size_t distinct = 0;
    std::vector<std::pair<bool, std::string>> seen;
    for (size_t i = 0; i < members.size(); ++i) {
        Keyed k;
        k.index = i;
        k.binary = member_output_looks_binary(members[i]);
        k.extension = member_extension_key(members[i].name);
        std::pair<bool, std::string> id{k.binary, k.extension};
        if (std::find(seen.begin(), seen.end(), id) == seen.end()) {
            seen.push_back(id);
            ++distinct;
        }
        keys.push_back(std::move(k));
    }
    if (distinct < 2) return;
    std::vector<size_t> order;
    order.reserve(keys.size());
    for (const Keyed &k : keys) order.push_back(k.index);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const Keyed &ka = keys[a];
        const Keyed &kb = keys[b];
        if (ka.binary != kb.binary) return !ka.binary;
        if (ka.binary && ka.extension != kb.extension) return ka.extension < kb.extension;
        return a < b;
    });
    bool identity = true;
    for (size_t i = 0; i < order.size(); ++i) identity = identity && order[i] == i;
    if (identity) return;

    std::vector<ZipMember> grouped;
    grouped.reserve(members.size());
    for (size_t idx : order) grouped.push_back(std::move(members[idx]));

    std::vector<size_t> physical(grouped.size());
    std::vector<size_t> logical(grouped.size());
    for (size_t i = 0; i < grouped.size(); ++i) physical[i] = grouped[i].fragments.front().outer_offset;
    logical.back() = physical.back();
    for (size_t i = grouped.size() - 1; i-- > 0;) logical[i] = std::min(physical[i], logical[i + 1]);
    for (size_t i = 0; i < grouped.size(); ++i) grouped[i].data_start = logical[i];
    members = std::move(grouped);
}

inline bool member_ranges_overlap(const ZipMember &a, const ZipMember &b) {
    std::vector<DeflateFragment> fa = effective_fragments(a);
    std::vector<DeflateFragment> fb = effective_fragments(b);
    for (const DeflateFragment &x : fa) {
        for (const DeflateFragment &y : fb) {
            if (x.outer_offset < y.outer_offset + y.size && y.outer_offset < x.outer_offset + x.size) return true;
        }
    }
    return false;
}

inline ZipScanResult scan_universal_deflate_members(const uint8_t *data, size_t size,
                                                    const ParseOptions &parse_opt = {},
                                                    size_t max_members = 100000) {
    ZipScanResult zip = scan_zip_deflate_members(data, size, parse_opt, max_members);
    ZipScanResult gz = scan_gzip_members(data, size, parse_opt, max_members);
    ZipScanResult png = scan_png_idat(data, size, parse_opt);
    ZipScanResult zl = scan_zlib_stream(data, size, parse_opt);

    ZipScanResult out;
    out.local_candidates = zip.local_candidates + gz.local_candidates + png.local_candidates + zl.local_candidates;
    out.central_records = zip.central_records;
    out.rejected_method8 = zip.rejected_method8 + gz.rejected_method8 + png.rejected_method8 + zl.rejected_method8;
    out.truncated = zip.truncated + gz.truncated + png.truncated + zl.truncated;
    out.gzip_members = gz.gzip_members;
    out.zlib_members = zl.zlib_members;
    out.png_members = png.png_members;

    std::vector<ZipMember> candidates;
    candidates.reserve(zip.members.size() + gz.members.size() + png.members.size() + zl.members.size());
    for (ZipMember &m : zip.members) candidates.push_back(std::move(m));
    for (ZipMember &m : gz.members) candidates.push_back(std::move(m));
    for (ZipMember &m : png.members) candidates.push_back(std::move(m));
    for (ZipMember &m : zl.members) candidates.push_back(std::move(m));
    std::sort(candidates.begin(), candidates.end(), [](const ZipMember &a, const ZipMember &b) {
        if (a.data_start != b.data_start) return a.data_start < b.data_start;
        return a.compressed_size > b.compressed_size;
    });

    for (ZipMember &candidate : candidates) {
        if (out.members.size() >= max_members) break;
        int overlap_index = -1;
        int overlap_count = 0;
        for (size_t i = 0; i < out.members.size(); ++i) {
            if (member_ranges_overlap(candidate, out.members[i])) {
                overlap_index = (int)i;
                ++overlap_count;
            }
        }
        if (overlap_count == 0) {
            out.members.push_back(std::move(candidate));
        } else if (overlap_count == 1 &&
                   candidate.compressed_size > out.members[(size_t)overlap_index].compressed_size) {
            ZipMember replacement = std::move(candidate);
            bool other_overlap = false;
            for (size_t i = 0; i < out.members.size(); ++i) {
                if ((int)i != overlap_index && member_ranges_overlap(replacement, out.members[i])) {
                    other_overlap = true;
                    break;
                }
            }
            if (!other_overlap) out.members[(size_t)overlap_index] = std::move(replacement);
        }
    }
    std::sort(out.members.begin(), out.members.end(), [](const ZipMember &a, const ZipMember &b) {
        return a.data_start < b.data_start;
    });
    out.deflate_bytes = 0;
    for (ZipMember &m : out.members) {
        if (try_predictive_member(data, size, m) && parse_opt.enable_gif_pixel_transform) {
            (void)try_gif_pixel_transform_member(m);
        }
        out.deflate_bytes += m.compressed_size;
    }
    regroup_zip_members_by_type(out.members);
    return out;
}

inline bool validate_members_disjoint_layout(const std::vector<ZipMember> &members) {
    struct Span { size_t off = 0; size_t size = 0; };
    std::vector<Span> spans;
    for (const ZipMember &m : members) {
        if (!validate_member_fragments(m)) return false;
        for (const DeflateFragment &f : effective_fragments(m)) spans.push_back({f.outer_offset, f.size});
    }
    std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) {
        if (a.off != b.off) return a.off < b.off;
        return a.size < b.size;
    });
    size_t end = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        if (i && spans[i].off < end) return false;
        if (spans[i].off > std::numeric_limits<size_t>::max() - spans[i].size) return false;
        end = spans[i].off + spans[i].size;
    }
    return true;
}

inline void write_uv(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 128) {
        out.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

inline bool read_uv(const uint8_t *data, size_t size, size_t &pos, uint64_t &v) noexcept {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 10; ++i) {
        if (pos >= size) return false;
        uint8_t b = data[pos++];
        if (shift == 63 && (b & 0x7e)) return false;
        v |= (uint64_t)(b & 0x7f) << shift;
        if ((b & 0x80) == 0) return true;
        shift += 7;
    }
    return false;
}

// Byte-oriented causal event serialization used as the Stage-A logical stream.
// It deliberately preserves exact dynamic RLE ops and exact token symbol/extra
// values.  Trailing/stored alignment bits are bit-packed at the end; all counts
// needed to unpack them are already present in the causal metadata.
inline std::vector<uint8_t> serialize_nctr_logical(const std::vector<ZipMember> &members) {
    std::vector<uint8_t> out;
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'X', '0', '0', '2'};
    out.insert(out.end(), magic, magic + 8);
    write_uv(out, members.size());
    std::vector<size_t> extended_indices;
    for (size_t i = 0; i < members.size(); ++i) {
        std::vector<DeflateFragment> frags = effective_fragments(members[i]);
        bool simple_single = members[i].png_row_bytes == 0 && frags.size() == 1 &&
                             frags[0].outer_offset == members[i].data_start &&
                             frags[0].size == members[i].compressed_size;
        if (!simple_single) extended_indices.push_back(i);
    }
    write_uv(out, extended_indices.size());
    for (size_t idx : extended_indices) {
        const ZipMember &m = members[idx];
        if (!validate_member_fragments(m)) throw Error(ErrorKind::Invalid, "invalid NCTR member fragment map");
        write_uv(out, idx);
        write_uv(out, (uint64_t)m.container);
        write_uv(out, m.png_row_bytes);
        std::vector<DeflateFragment> frags = effective_fragments(m);
        write_uv(out, frags.size());
        size_t previous_fragment_offset = m.data_start;
        for (const DeflateFragment &f : frags) {
            if (f.outer_offset < previous_fragment_offset) throw Error(ErrorKind::Invalid, "NCTR fragments are not in scan order");
            write_uv(out, f.outer_offset - previous_fragment_offset);
            write_uv(out, f.size);
            previous_fragment_offset = f.outer_offset;
        }
    }
    BitWriter trailing_writer;
    BitWriter stored_pad_writer;
    size_t previous_start = 0;
    for (size_t mi = 0; mi < members.size(); ++mi) {
        const ZipMember &m = members[mi];
        if (mi == 0) write_uv(out, m.data_start);
        else {
            if (m.data_start < previous_start) throw Error(ErrorKind::Invalid, "NCTR members are not in scan order");
            write_uv(out, m.data_start - previous_start);
        }
        previous_start = m.data_start;
        write_uv(out, m.compressed_size);
        write_uv(out, m.uncompressed_size);
        write_uv(out, m.parse.blocks.size());
        write_uv(out, m.parse.trailing_bits.size());
        trailing_writer.write_bit_list(m.parse.trailing_bits);
        for (const Block &b : m.parse.blocks) {
            write_uv(out, ((uint64_t)b.btype << 1) | b.bfinal);
            if (b.btype == 0) {
                write_uv(out, b.stored_pad_bits.size());
                write_uv(out, b.stored_len);
                write_uv(out, b.stored_nlen);
                stored_pad_writer.write_bit_list(b.stored_pad_bits);
                out.insert(out.end(), b.stored_data.begin(), b.stored_data.end());
                continue;
            }
            if (b.btype == 2) {
                const DynamicHeader &h = b.dynamic_header;
                write_uv(out, h.hlit);
                write_uv(out, h.hdist);
                write_uv(out, h.hclen);
                out.insert(out.end(), h.clen_lengths.begin(), h.clen_lengths.end());
                write_uv(out, h.ops.size());
                for (const DynamicOp &op : h.ops) {
                    out.push_back(op.sym);
                    out.push_back(op.extra);
                }
            }
            for (const Token &t : b.tokens) {
                if (t.kind == TokenKind::Literal) {
                    out.push_back(0);
                    out.push_back(t.literal);
                } else if (t.kind == TokenKind::EndOfBlock) {
                    out.push_back(2);
                } else {
                    out.push_back(1);
                    out.push_back((uint8_t)(t.len_sym - 257));
                    write_uv(out, t.len_extra);
                    out.push_back(t.dist_sym);
                    write_uv(out, t.dist_extra);
                }
            }
        }
    }
    std::vector<uint8_t> tb = trailing_writer.to_bytes();
    std::vector<uint8_t> sb = stored_pad_writer.to_bytes();
    out.insert(out.end(), tb.begin(), tb.end());
    out.insert(out.end(), sb.begin(), sb.end());
    return out;
}

inline std::vector<ZipMember> deserialize_nctr_logical(const uint8_t *data, size_t size) {
    size_t pos = 0;
    auto need = [&](size_t n) {
        if (n > size - std::min(pos, size)) throw Error(ErrorKind::Truncated, "NCTR logical stream truncated");
    };
    auto read_byte = [&]() -> uint8_t {
        need(1);
        return data[pos++];
    };
    auto uv = [&]() -> uint64_t {
        uint64_t v = 0;
        if (!read_uv(data, size, pos, v)) throw Error(ErrorKind::Truncated, "NCTR logical varint truncated");
        return v;
    };
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'X', '0', '0', '2'};
    need(8);
    if (std::memcmp(data, magic, 8) != 0) throw Error(ErrorKind::Invalid, "bad NCTR logical magic");
    pos = 8;
    uint64_t nmembers = uv();
    if (nmembers > 100000) throw Error(ErrorKind::Resource, "too many NCTR members");
    std::vector<ZipMember> members;
    members.reserve((size_t)nmembers);
    std::vector<ContainerKind> extension_kind((size_t)nmembers, ContainerKind::Zip);
    std::vector<uint32_t> extension_rows((size_t)nmembers, 0);
    std::vector<std::vector<DeflateFragment>> extension_fragments((size_t)nmembers);
    std::vector<uint8_t> extension_seen((size_t)nmembers, 0);
    uint64_t nextended = uv();
    if (nextended > nmembers) throw Error(ErrorKind::Invalid, "too many NCTR member extensions");
    for (uint64_t ei = 0; ei < nextended; ++ei) {
        uint64_t idx = uv();
        if (idx >= nmembers) throw Error(ErrorKind::Invalid, "NCTR member extension index out of range");
        if (extension_seen[(size_t)idx]) throw Error(ErrorKind::Invalid, "duplicate NCTR member extension index");
        extension_seen[(size_t)idx] = 1;
        uint64_t kind = uv();
        if (kind > 3) throw Error(ErrorKind::Invalid, "invalid serialized container kind");
        uint64_t row_bytes = uv();
        if (row_bytes > 0xffffffffull) throw Error(ErrorKind::Invalid, "invalid serialized PNG row stride");
        uint64_t nfrag = uv();
        if (nfrag == 0 || nfrag > 1024 * 1024) throw Error(ErrorKind::Resource, "unreasonable NCTR fragment count");
        extension_kind[(size_t)idx] = (ContainerKind)kind;
        extension_rows[(size_t)idx] = (uint32_t)row_bytes;
        for (uint64_t fi = 0; fi < nfrag; ++fi) {
            uint64_t fdelta = uv();
            uint64_t fsize = uv();
            if (fdelta > std::numeric_limits<size_t>::max() || fsize > std::numeric_limits<size_t>::max()) {
                throw Error(ErrorKind::Resource, "NCTR fragment metadata overflow");
            }
            extension_fragments[(size_t)idx].push_back({(size_t)fdelta, (size_t)fsize});
        }
    }
    uint64_t total_trailing_bits = 0;
    uint64_t total_stored_pad_bits = 0;
    size_t current_start = 0;
    for (uint64_t mi = 0; mi < nmembers; ++mi) {
        uint64_t delta = uv();
        if (mi == 0) current_start = (size_t)delta;
        else {
            if (delta > std::numeric_limits<size_t>::max() - current_start) throw Error(ErrorKind::Resource, "member offset overflow");
            current_start += (size_t)delta;
        }
        ZipMember m;
        m.data_start = current_start;
        m.compressed_size = (size_t)uv();
        m.uncompressed_size = (size_t)uv();
        m.container = extension_kind[(size_t)mi];
        m.png_row_bytes = extension_rows[(size_t)mi];
        size_t fragment_offset = m.data_start;
        for (const DeflateFragment &stored : extension_fragments[(size_t)mi]) {
            if (stored.outer_offset > std::numeric_limits<size_t>::max() - fragment_offset ||
                stored.size > std::numeric_limits<size_t>::max() - fragment_offset) {
                throw Error(ErrorKind::Resource, "NCTR fragment offset overflow");
            }
            fragment_offset += stored.outer_offset;
            m.fragments.push_back({fragment_offset, stored.size});
        }
        if (!validate_member_fragments(m)) throw Error(ErrorKind::Invalid, "invalid serialized NCTR fragment map");
        uint64_t nblocks = uv();
        uint64_t trailing_count = uv();
        if (nblocks > 1024 * 1024 || trailing_count > 7) throw Error(ErrorKind::Resource, "unreasonable NCTR block/trailing count");
        total_trailing_bits += trailing_count;
        std::vector<size_t> block_trailing_counts;
        (void)block_trailing_counts;
        for (uint64_t bi = 0; bi < nblocks; ++bi) {
            uint64_t typefinal = uv();
            Block b;
            b.bfinal = (uint8_t)(typefinal & 1);
            b.btype = (uint8_t)(typefinal >> 1);
            if (b.btype > 2) throw Error(ErrorKind::Invalid, "invalid serialized block type");
            if (b.btype == 0) {
                uint64_t padn = uv();
                uint64_t len = uv();
                uint64_t nlen = uv();
                if (padn > 7 || len > 65535 || nlen > 65535) throw Error(ErrorKind::Invalid, "invalid serialized stored block");
                b.stored_len = (uint16_t)len;
                b.stored_nlen = (uint16_t)nlen;
                total_stored_pad_bits += padn;
                // Payload bytes are inline; exact pad bits are unpacked at the end.
                need((size_t)len);
                b.stored_data.assign(data + pos, data + pos + (size_t)len);
                pos += (size_t)len;
                // Reserve a placeholder length; bits are filled after the packed tail is read.
                b.stored_pad_bits.assign((size_t)padn, 0);
            } else {
                if (b.btype == 2) {
                    DynamicHeader h;
                    h.hlit = (uint16_t)uv();
                    h.hdist = (uint8_t)uv();
                    h.hclen = (uint8_t)uv();
                    if (h.hlit < 257 || h.hlit > 288 || h.hdist < 1 || h.hdist > 32 || h.hclen < 4 || h.hclen > 19) {
                        throw Error(ErrorKind::Invalid, "invalid serialized dynamic header counts");
                    }
                    need(19);
                    for (int i = 0; i < 19; ++i) h.clen_lengths[i] = read_byte();
                    uint64_t nops = uv();
                    if (nops > 4 * 1024 * 1024) throw Error(ErrorKind::Resource, "too many serialized dynamic ops");
                    for (uint64_t oi = 0; oi < nops; ++oi) {
                        DynamicOp op;
                        op.sym = read_byte();
                        op.extra = read_byte();
                        if (op.sym > 18) throw Error(ErrorKind::Invalid, "invalid serialized dynamic op");
                        h.ops.push_back(op);
                    }
                    std::vector<uint8_t> expanded = expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
                    h.litlen_lengths.assign(expanded.begin(), expanded.begin() + h.hlit);
                    h.litlen_lengths.resize(288, 0);
                    h.dist_lengths.assign(expanded.begin() + h.hlit, expanded.end());
                    h.dist_lengths.resize(32, 0);
                    validate_dynamic_tree_policy(h.litlen_lengths, h.dist_lengths);
                    b.has_dynamic = true;
                    b.dynamic_header = std::move(h);
                }
                bool got_eob = false;
                uint64_t ntok = 0;
                while (!got_eob) {
                    if (++ntok > 32ull * 1024ull * 1024ull) throw Error(ErrorKind::Resource, "too many serialized tokens");
                    uint8_t type = read_byte();
                    Token t;
                    if (type == 0) {
                        t.kind = TokenKind::Literal;
                        t.literal = read_byte();
                    } else if (type == 2) {
                        t.kind = TokenKind::EndOfBlock;
                        got_eob = true;
                    } else if (type == 1) {
                        t.kind = TokenKind::Match;
                        uint8_t li = read_byte();
                        if (li > 28) throw Error(ErrorKind::Invalid, "invalid serialized length symbol");
                        t.len_sym = (uint16_t)257 + li;
                        uint64_t le = uv();
                        uint8_t ds = read_byte();
                        if (ds > 29) throw Error(ErrorKind::Invalid, "invalid serialized distance symbol");
                        uint64_t de = uv();
                        unsigned lw = LEN_EXTRA[li];
                        unsigned dw = DIST_EXTRA[ds];
                        if (le >= (lw ? (1ull << lw) : 1ull) || de >= (dw ? (1ull << dw) : 1ull)) {
                            throw Error(ErrorKind::Invalid, "serialized extra value exceeds exact bit width");
                        }
                        t.len_extra = (uint8_t)le;
                        t.dist_sym = ds;
                        t.dist_extra = (uint16_t)de;
                        t.length = (uint16_t)((uint32_t)LEN_BASE[li] + le);
                        t.distance = (uint16_t)((uint32_t)DIST_BASE[ds] + de);
                    } else {
                        throw Error(ErrorKind::Invalid, "invalid serialized token type");
                    }
                    b.tokens.push_back(t);
                }
            }
            m.parse.blocks.push_back(std::move(b));
        }
        // Placeholder exact bit lists; populated after the packed tail is consumed.
        m.parse.trailing_bits.assign((size_t)trailing_count, 0);
        members.push_back(std::move(m));
    }

    size_t trailing_bytes = (size_t)((total_trailing_bits + 7) / 8);
    size_t stored_bytes = (size_t)((total_stored_pad_bits + 7) / 8);
    need(trailing_bytes + stored_bytes);
    auto unpack_bits = [&](size_t bit_count, size_t byte_pos, std::vector<uint8_t> &out, size_t out_pos) {
        for (size_t i = 0; i < bit_count; ++i) {
            size_t bit_index = out_pos + i;
            out[i] = (uint8_t)((data[byte_pos + (bit_index >> 3)] >> (bit_index & 7)) & 1);
        }
    };
    size_t bit_cursor = 0;
    for (ZipMember &m : members) {
        size_t n = m.parse.trailing_bits.size();
        for (size_t i = 0; i < n; ++i) {
            size_t bit_index = bit_cursor + i;
            m.parse.trailing_bits[i] = (uint8_t)((data[pos + (bit_index >> 3)] >> (bit_index & 7)) & 1);
        }
        bit_cursor += n;
    }
    pos += trailing_bytes;
    bit_cursor = 0;
    for (ZipMember &m : members) {
        for (Block &b : m.parse.blocks) {
            if (b.btype != 0) continue;
            size_t n = b.stored_pad_bits.size();
            for (size_t i = 0; i < n; ++i) {
                size_t bit_index = bit_cursor + i;
                b.stored_pad_bits[i] = (uint8_t)((data[pos + (bit_index >> 3)] >> (bit_index & 7)) & 1);
            }
            bit_cursor += n;
        }
    }
    pos += stored_bytes;
    if (pos != size) throw Error(ErrorKind::Invalid, "NCTR logical stream has trailing garbage");
    (void)unpack_bits;

    for (ZipMember &m : members) {
        finalize_output_stats(m.parse);
        if (m.parse.output_size != m.uncompressed_size) throw Error(ErrorKind::Invalid, "NCTR member uncompressed size mismatch");
        if (!validate_member_fragments(m)) throw Error(ErrorKind::Invalid, "invalid final NCTR fragment map");
        m.parse.compressed_size = m.compressed_size;
    }
    if (!validate_members_disjoint_layout(members)) throw Error(ErrorKind::Invalid, "NCTR member fragments overlap or are invalid");
    return members;
}

inline std::vector<uint8_t> excise_deflate_residual(const uint8_t *data, size_t size,
                                                    const std::vector<ZipMember> &members) {
    struct FragmentRef {
        size_t outer_offset = 0;
        size_t size = 0;
    };
    std::vector<FragmentRef> fragments;
    for (const ZipMember &m : members) {
        if (!validate_member_fragments(m)) throw Error(ErrorKind::Invalid, "invalid NCTR member fragment map");
        for (const DeflateFragment &f : effective_fragments(m)) fragments.push_back({f.outer_offset, f.size});
    }
    std::sort(fragments.begin(), fragments.end(), [](const FragmentRef &a, const FragmentRef &b) {
        if (a.outer_offset != b.outer_offset) return a.outer_offset < b.outer_offset;
        return a.size < b.size;
    });
    std::vector<uint8_t> residual;
    residual.reserve(size);
    size_t pos = 0;
    for (const FragmentRef &f : fragments) {
        if (f.outer_offset < pos || f.outer_offset > size || f.size > size - f.outer_offset) {
            throw Error(ErrorKind::Invalid, "overlapping or out-of-range NCTR fragment span");
        }
        residual.insert(residual.end(), data + pos, data + f.outer_offset);
        pos = f.outer_offset + f.size;
    }
    residual.insert(residual.end(), data + pos, data + size);
    return residual;
}

inline std::vector<uint8_t> reconstruct_outer_bytes(const uint8_t *residual, size_t residual_size,
                                                    size_t raw_size,
                                                    const std::vector<ZipMember> &members) {
    struct Segment {
        size_t outer_offset = 0;
        size_t size = 0;
        size_t member_index = 0;
        size_t encoded_offset = 0;
    };
    std::vector<std::vector<uint8_t>> encoded_members;
    encoded_members.reserve(members.size());
    std::vector<Segment> segments;
    for (size_t mi = 0; mi < members.size(); ++mi) {
        const ZipMember &m = members[mi];
        if (!validate_member_fragments(m)) throw Error(ErrorKind::Invalid, "invalid NCTR member fragment map");
        std::vector<uint8_t> enc = encode_deflate(m.parse);
        if (enc.size() != m.compressed_size) throw Error(ErrorKind::Invalid, "re-encoded deflate size mismatch");
        size_t encoded_pos = 0;
        for (const DeflateFragment &f : effective_fragments(m)) {
            if (f.size > enc.size() - encoded_pos) throw Error(ErrorKind::Invalid, "NCTR fragment exceeds re-encoded stream");
            segments.push_back({f.outer_offset, f.size, mi, encoded_pos});
            encoded_pos += f.size;
        }
        if (encoded_pos != enc.size()) throw Error(ErrorKind::Invalid, "NCTR fragment total/re-encoded size mismatch");
        encoded_members.push_back(std::move(enc));
    }
    std::sort(segments.begin(), segments.end(), [](const Segment &a, const Segment &b) {
        if (a.outer_offset != b.outer_offset) return a.outer_offset < b.outer_offset;
        if (a.size != b.size) return a.size < b.size;
        return a.member_index < b.member_index;
    });

    std::vector<uint8_t> out;
    out.reserve(raw_size);
    size_t pos = 0;
    size_t rpos = 0;
    auto copy_residual_gap = [&](size_t end) {
        if (end < pos || end > raw_size) throw Error(ErrorKind::Invalid, "invalid NCTR fragment ordering");
        size_t n = end - pos;
        if (n > residual_size - rpos) throw Error(ErrorKind::Truncated, "NCTR residual truncated");
        out.insert(out.end(), residual + rpos, residual + rpos + n);
        rpos += n;
    };

    for (const Segment &s : segments) {
        if (s.outer_offset < pos || s.outer_offset > raw_size || s.size > raw_size - s.outer_offset) {
            throw Error(ErrorKind::Invalid, "invalid NCTR fragment span while reconstructing outer bytes");
        }
        copy_residual_gap(s.outer_offset);
        const std::vector<uint8_t> &enc = encoded_members[s.member_index];
        out.insert(out.end(), enc.begin() + (ptrdiff_t)s.encoded_offset,
                   enc.begin() + (ptrdiff_t)(s.encoded_offset + s.size));
        pos = s.outer_offset + s.size;
    }
    copy_residual_gap(raw_size);
    if (rpos != residual_size) throw Error(ErrorKind::Invalid, "NCTR residual/raw size mismatch");
    if (out.size() != raw_size) throw Error(ErrorKind::Invalid, "reconstructed outer size mismatch");
    return out;
}

} // namespace nctr
