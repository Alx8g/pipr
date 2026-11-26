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

inline ParseResult parse_deflate(const uint8_t *data, size_t size, const ParseOptions &opt = {}) {
    BitReader br(data, size);
    ParseResult result;
    result.compressed_size = size;
    std::array<uint8_t, 32768> window{};
    uint64_t outpos = 0;
    uint64_t token_count = 0;
    Crc32 crc;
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

    result.trailing_bits = br.read_bit_list(br.remaining_bits());
    result.output_size = outpos;
    result.crc32 = crc.finish();
    result.final_end_bit = br.bitpos() - result.trailing_bits.size();
    return result;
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

inline std::vector<uint8_t> encode_deflate(const ParseResult &parsed) {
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
// ZIP container validation and parse-preserving logical event serialization
// ---------------------------------------------------------------------------

inline uint16_t read_le16(const uint8_t *p) noexcept {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

inline uint32_t read_le32(const uint8_t *p) noexcept {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

struct ZipMember {
    size_t local_offset = 0;
    size_t data_start = 0;
    size_t compressed_size = 0;
    size_t uncompressed_size = 0;
    uint32_t crc32 = 0;
    bool central_backed = false;
    ParseResult parse;
};

struct ZipScanResult {
    std::vector<ZipMember> members;
    uint64_t deflate_bytes = 0;
    size_t local_candidates = 0;
    size_t central_records = 0;
    size_t rejected_method8 = 0;
    size_t truncated = 0;
};

inline void finalize_output_stats(ParseResult &parsed, uint64_t max_output = 512ull * 1024ull * 1024ull) {
    std::array<uint8_t, 32768> window{};
    uint64_t outpos = 0;
    Crc32 crc;
    auto append = [&](uint8_t b) {
        if (outpos >= max_output) throw Error(ErrorKind::Resource, "output exceeds resource limit while finalizing parse");
        crc.add(b);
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
        uint32_t csize = 0;
        uint32_t usize = 0;
        uint32_t local_offset = 0;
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
            c.csize = read_le32(data + at + 20);
            c.usize = read_le32(data + at + 24);
            uint16_t nlen = read_le16(data + at + 28);
            uint16_t elen = read_le16(data + at + 30);
            uint16_t clen = read_le16(data + at + 32);
            c.local_offset = read_le32(data + at + 42);
            size_t end = at + 46 + (size_t)nlen + elen + clen;
            if (end <= size) {
                c.name.assign(data + at + 46, data + at + 46 + nlen);
                centrals.push_back(std::move(c));
            }
        }
        pos = at + 1;
    }

    // Embedded ZIP central offsets are archive-base relative.  Vote for the
    // displacement maximizing exact method/size/name agreement, rather than
    // assuming the outer input itself is the ZIP base.
    std::unordered_map<int64_t, int> votes;
    for (const CentralRec &c : centrals) {
        for (const LocalRec &r : locals) {
            if (!r.header_ok) continue;
            if (r.method == c.method && r.csize == c.csize && r.usize == c.usize && r.name == c.name) {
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
    std::unordered_map<uint32_t, size_t> central_by_local;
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
        if ((r.flags & 1u) != 0 || (r.flags & 8u) != 0) reject = true; // encrypted or data-descriptor ambiguous
        if (r.csize == 0xffffffffu || r.usize == 0xffffffffu) reject = true; // ZIP64 shape intentionally falls back
        if ((uint64_t)r.data_start + r.csize > size) {
            ++result.truncated;
            continue;
        }
        if (r.offset < previous_full_end) reject = true;
        if (result.members.size() >= max_members) reject = true;

        bool central_backed = false;
        int64_t rel64 = (int64_t)r.offset - zip_base;
        if (!reject && rel64 >= 0 && rel64 <= 0xffffffffll) {
            auto it = central_by_local.find((uint32_t)rel64);
            if (it != central_by_local.end()) {
                const CentralRec &c = centrals[it->second];
                central_backed = true;
                if (c.method != r.method || c.flags != r.flags || c.crc != r.crc ||
                    c.csize != r.csize || c.usize != r.usize || c.name != r.name) {
                    reject = true;
                }
            }
        }
        if (reject) {
            ++result.rejected_method8;
            continue;
        }

        ZipMember m;
        m.local_offset = r.offset;
        m.data_start = r.data_start;
        m.compressed_size = r.csize;
        m.uncompressed_size = r.usize;
        m.crc32 = r.crc;
        m.central_backed = central_backed;
        try {
            const uint8_t *payload = data + r.data_start;
            m.parse = parse_deflate(payload, r.csize, parse_opt);
            std::vector<uint8_t> enc = encode_deflate(m.parse);
            if (enc.size() != r.csize || std::memcmp(enc.data(), payload, r.csize) != 0) {
                ++result.rejected_method8;
                continue;
            }
            // Full trailing bytes are container garbage rather than ordinary final-byte
            // padding.  They are valid input to the bitexact codec but are conservative
            // fallback in the ZIP transform policy.
            if (m.parse.trailing_bits.size() >= 8 || m.parse.output_size != r.usize || m.parse.crc32 != r.crc) {
                ++result.rejected_method8;
                continue;
            }
        } catch (const Error &) {
            ++result.rejected_method8;
            continue;
        } catch (const std::exception &) {
            ++result.rejected_method8;
            continue;
        }
        previous_full_end = std::max(previous_full_end, r.data_start + (size_t)r.csize);
        result.deflate_bytes += r.csize;
        result.members.push_back(std::move(m));
    }
    return result;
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
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'H', 'Y', 'B', '2'};
    out.insert(out.end(), magic, magic + 8);
    write_uv(out, members.size());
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
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'H', 'Y', 'B', '2'};
    need(8);
    if (std::memcmp(data, magic, 8) != 0) throw Error(ErrorKind::Invalid, "bad NCTR logical magic");
    pos = 8;
    uint64_t nmembers = uv();
    if (nmembers > 100000) throw Error(ErrorKind::Resource, "too many NCTR members");
    std::vector<ZipMember> members;
    members.reserve((size_t)nmembers);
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
        m.parse.compressed_size = m.compressed_size;
    }
    return members;
}

inline std::vector<uint8_t> excise_deflate_residual(const uint8_t *data, size_t size,
                                                    const std::vector<ZipMember> &members) {
    std::vector<uint8_t> residual;
    residual.reserve(size);
    size_t pos = 0;
    for (const ZipMember &m : members) {
        if (m.data_start < pos || m.data_start + m.compressed_size > size) {
            throw Error(ErrorKind::Invalid, "overlapping or out-of-range NCTR member span");
        }
        residual.insert(residual.end(), data + pos, data + m.data_start);
        pos = m.data_start + m.compressed_size;
    }
    residual.insert(residual.end(), data + pos, data + size);
    return residual;
}

inline std::vector<uint8_t> reconstruct_outer_bytes(const uint8_t *residual, size_t residual_size,
                                                    size_t raw_size,
                                                    const std::vector<ZipMember> &members) {
    std::vector<uint8_t> out;
    out.reserve(raw_size);
    size_t pos = 0;
    size_t rpos = 0;
    for (const ZipMember &m : members) {
        if (m.data_start < pos || m.data_start > raw_size || m.compressed_size > raw_size - m.data_start) {
            throw Error(ErrorKind::Invalid, "invalid NCTR member span while reconstructing outer bytes");
        }
        size_t prefix = m.data_start - pos;
        if (prefix > residual_size - rpos) throw Error(ErrorKind::Truncated, "NCTR residual truncated");
        out.insert(out.end(), residual + rpos, residual + rpos + prefix);
        rpos += prefix;
        std::vector<uint8_t> enc = encode_deflate(m.parse);
        if (enc.size() != m.compressed_size) throw Error(ErrorKind::Invalid, "re-encoded deflate size mismatch");
        out.insert(out.end(), enc.begin(), enc.end());
        pos = m.data_start + m.compressed_size;
    }
    if (raw_size < pos || raw_size - pos != residual_size - rpos) {
        throw Error(ErrorKind::Invalid, "NCTR residual/raw size mismatch");
    }
    out.insert(out.end(), residual + rpos, residual + residual_size);
    if (out.size() != raw_size) throw Error(ErrorKind::Invalid, "reconstructed outer size mismatch");
    return out;
}

} // namespace nctr
