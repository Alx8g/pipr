// nctr_deflate.hpp -- self-contained parse-preserving RFC 1951 DEFLATE codec.
//
// This header deliberately does not compress or decompress using zlib.  It
// parses the exact bit-level syntax of a raw DEFLATE stream and can re-emit
// the same stream bit-for-bit, including dynamic-table RLE choices, stored-
// block alignment bits, non-zero ignored padding, and final-byte padding.
// The representation is semantic (literal/match tokens) but parse-preserving:
// exact Huffman symbols and exact extra-bit values are retained rather than
// canonicalizing lengths or distances.

#ifndef NCTR_DEFLATE_HPP
#define NCTR_DEFLATE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nctrdef {

static constexpr unsigned NCTR_MAX_LITLEN_SYMBOLS = 288;
static constexpr unsigned NCTR_MAX_DIST_SYMBOLS = 32;
static constexpr unsigned NCTR_MAX_HUFF_BITS = 15;
static constexpr unsigned NCTR_CL_SYMBOLS = 19;
static constexpr unsigned NCTR_MAX_CL_BITS = 7;

struct NctrCodeLengthToken {
    uint8_t sym = 0;   // 0..18
    uint8_t extra = 0; // exact extra-bit value for symbols 16/17/18
};

struct NctrDeflateToken {
    uint8_t kind = 0;       // 0 literal, 1 match
    uint8_t literal = 0;
    uint16_t len_sym = 0;   // exact literal/length alphabet symbol, 257..285
    uint8_t len_extra = 0;  // exact length extra-bit value
    uint8_t dist_sym = 0;   // exact distance alphabet symbol, 0..29
    uint16_t dist_extra = 0;// exact distance extra-bit value
    uint16_t length = 0;    // decoded match length, 3..258
    uint16_t distance = 0;  // decoded distance, 1..32768
};

struct NctrDeflateBlock {
    bool final = false;
    uint8_t type = 0; // 0 stored, 1 fixed Huffman, 2 dynamic Huffman

    // Stored blocks.  RFC 1951 ignores bits used to reach byte alignment, but
    // parse-preserving recompression must retain their exact values.
    uint8_t stored_pad_count = 0;
    uint8_t stored_pad_bits = 0; // first ignored bit is bit 0
    uint16_t stored_len = 0;
    std::vector<uint8_t> stored_payload;

    // Dynamic block headers.  HLIT/HDIST/HCLEN are decoded counts (not the
    // biased wire values), and cl_code_lengths entries beyond HCLEN are zero.
    uint16_t hlit = 0;
    uint8_t hdist = 0;
    uint8_t hclen = 0;
    std::array<uint8_t, NCTR_CL_SYMBOLS> cl_code_lengths{};
    std::vector<NctrCodeLengthToken> cl_tokens;
    std::array<uint8_t, NCTR_MAX_LITLEN_SYMBOLS> litlen_lengths{};
    std::array<uint8_t, NCTR_MAX_DIST_SYMBOLS> dist_lengths{};

    // Literal and match tokens.  End-of-block is implicit and therefore not
    // duplicated in this vector.
    std::vector<NctrDeflateToken> tokens;
};

struct NctrParsedDeflate {
    std::vector<NctrDeflateBlock> blocks;
    uint8_t trailing_pad_count = 0;
    uint8_t trailing_pad_bits = 0; // first trailing bit is bit 0
    uint64_t uncompressed_size = 0;
    uint64_t compressed_size = 0;
};

using ParsedDeflate = NctrParsedDeflate;

namespace detail {

static constexpr std::array<uint8_t, 19> CL_ORDER = {
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
};

static constexpr std::array<uint16_t, 29> LENGTH_BASE = {
    3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 15, 17,
    19, 23, 27, 31,
    35, 43, 51, 59,
    67, 83, 99, 115,
    131, 163, 195, 227,
    258
};
static constexpr std::array<uint8_t, 29> LENGTH_EXTRA_BITS = {
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
    4, 4, 4, 4,
    5, 5, 5, 5,
    0
};
static constexpr std::array<uint16_t, 30> DIST_BASE = {
    1, 2, 3, 4,
    5, 7,
    9, 13,
    17, 25,
    33, 49,
    65, 97,
    129, 193,
    257, 385,
    513, 769,
    1025, 1537,
    2049, 3073,
    4097, 6145,
    8193, 12289,
    16385, 24577
};
static constexpr std::array<uint8_t, 30> DIST_EXTRA_BITS = {
    0, 0, 0, 0,
    1, 1,
    2, 2,
    3, 3,
    4, 4,
    5, 5,
    6, 6,
    7, 7,
    8, 8,
    9, 9,
    10, 10,
    11, 11,
    12, 12,
    13, 13
};

struct BitReader {
    const uint8_t *data = nullptr;
    uint64_t size = 0;
    uint64_t bitpos = 0;

    BitReader(const uint8_t *p, size_t n) : data(p), size(n) {}

    inline bool read_bit(unsigned &bit) noexcept {
        if ((bitpos >> 3) >= size) return false;
        bit = (data[bitpos >> 3] >> (bitpos & 7u)) & 1u;
        ++bitpos;
        return true;
    }

    inline bool read_bits(unsigned n, uint32_t &v) noexcept {
        v = 0;
        for (unsigned i = 0; i < n; ++i) {
            unsigned b = 0;
            if (!read_bit(b)) return false;
            v |= (uint32_t)b << i;
        }
        return true;
    }

    inline bool byte_aligned() const noexcept { return (bitpos & 7u) == 0; }
    inline uint64_t byte_pos() const noexcept { return bitpos >> 3; }
};

struct BitWriter {
    std::vector<uint8_t> *out = nullptr;
    uint64_t bitpos = 0;

    explicit BitWriter(std::vector<uint8_t> &v) : out(&v) {}

    inline bool write_bit(unsigned bit) noexcept {
        const uint64_t byte = bitpos >> 3;
        if (byte >= out->size()) out->push_back(0);
        if (bit) (*out)[(size_t)byte] |= (uint8_t)(1u << (bitpos & 7u));
        ++bitpos;
        return true;
    }

    inline void write_bits(uint32_t v, unsigned n) noexcept {
        for (unsigned i = 0; i < n; ++i) write_bit((v >> i) & 1u);
    }

    // Huffman codes are emitted most-significant code bit first, unlike the
    // integer fields above, which RFC 1951 stores least-significant bit first.
    inline void write_code(uint32_t code, unsigned n) noexcept {
        for (unsigned i = n; i-- > 0;) write_bit((code >> i) & 1u);
    }

    inline void write_aligned_bytes(const uint8_t *p, size_t n) {
        if ((bitpos & 7u) == 0 && n) {
            out->insert(out->end(), p, p + n);
            bitpos += (uint64_t)n * 8u;
        }
    }

    inline bool byte_aligned() const noexcept { return (bitpos & 7u) == 0; }
};

struct HuffmanTable {
    std::array<uint16_t, NCTR_MAX_HUFF_BITS + 1> count{};
    std::array<uint32_t, NCTR_MAX_HUFF_BITS + 1> first{};
    std::array<uint16_t, NCTR_MAX_HUFF_BITS + 1> offs{};
    std::array<uint16_t, NCTR_MAX_LITLEN_SYMBOLS> symbols{};
    std::array<uint16_t, NCTR_MAX_LITLEN_SYMBOLS> codes{};
    std::array<uint8_t, NCTR_MAX_LITLEN_SYMBOLS> lens{};
    unsigned max_bits = NCTR_MAX_HUFF_BITS;
    unsigned num_symbols = 0;

    bool build(const uint8_t *lengths, unsigned n, unsigned maxbits) {
        if (n > NCTR_MAX_LITLEN_SYMBOLS || maxbits > NCTR_MAX_HUFF_BITS) return false;
        count.fill(0);
        first.fill(0);
        offs.fill(0);
        symbols.fill(0);
        codes.fill(0);
        lens.fill(0);
        max_bits = maxbits;
        num_symbols = n;
        for (unsigned i = 0; i < n; ++i) {
            const unsigned l = lengths[i];
            if (l > maxbits) return false;
            lens[i] = (uint8_t)l;
            if (l) ++count[l];
        }

        // Reject over-subscribed code sets.  Incomplete code sets are accepted:
        // they occur in valid corner-case DEFLATE streams and any actually used
        // prefix can still be decoded exactly.
        int left = 1;
        for (unsigned l = 1; l <= maxbits; ++l) {
            left <<= 1;
            left -= (int)count[l];
            if (left < 0) return false;
        }

        uint32_t code = 0;
        for (unsigned l = 1; l <= maxbits; ++l) {
            code = (code + count[l - 1]) << 1;
            first[l] = code;
        }
        offs[1] = 0;
        for (unsigned l = 2; l <= maxbits; ++l) offs[l] = (uint16_t)(offs[l - 1] + count[l - 1]);
        std::array<uint16_t, NCTR_MAX_HUFF_BITS + 1> fill = offs;
        for (unsigned sym = 0; sym < n; ++sym) {
            const unsigned l = lens[sym];
            if (l) symbols[fill[l]++] = (uint16_t)sym;
        }
        for (unsigned l = 1; l <= maxbits; ++l) {
            for (unsigned j = 0; j < count[l]; ++j) {
                const unsigned idx = offs[l] + j;
                const unsigned sym = symbols[idx];
                codes[sym] = (uint16_t)(first[l] + j);
            }
        }
        return true;
    }

    inline bool decode(BitReader &br, uint32_t &sym_out) const noexcept {
        uint32_t code = 0;
        for (unsigned l = 1; l <= max_bits; ++l) {
            unsigned bit = 0;
            if (!br.read_bit(bit)) return false;
            code = (code << 1) | bit;
            const uint32_t f = first[l];
            const uint32_t c = count[l];
            if (c && code >= f && code < f + c) {
                const unsigned idx = offs[l] + (unsigned)(code - f);
                if (idx >= num_symbols) return false;
                sym_out = symbols[idx];
                return true;
            }
        }
        return false;
    }

    inline bool encode_symbol(BitWriter &bw, uint32_t sym) const noexcept {
        if (sym >= num_symbols || !lens[sym]) return false;
        bw.write_code(codes[sym], lens[sym]);
        return true;
    }
};

inline void fixed_litlen_lengths(std::array<uint8_t, NCTR_MAX_LITLEN_SYMBOLS> &lens) noexcept {
    for (unsigned i = 0; i < 288; ++i) {
        if (i <= 143) lens[i] = 8;
        else if (i <= 255) lens[i] = 9;
        else if (i <= 279) lens[i] = 7;
        else lens[i] = 8;
    }
}

inline void fixed_dist_lengths(std::array<uint8_t, NCTR_MAX_DIST_SYMBOLS> &lens) noexcept {
    lens.fill(5);
}

inline bool length_code_fields(uint32_t sym, uint16_t &base, unsigned &extra_bits) noexcept {
    if (sym < 257 || sym > 285) return false;
    const unsigned x = sym - 257;
    base = LENGTH_BASE[x];
    extra_bits = LENGTH_EXTRA_BITS[x];
    return true;
}

inline bool dist_code_fields(uint32_t sym, uint16_t &base, unsigned &extra_bits) noexcept {
    if (sym >= 30) return false;
    base = DIST_BASE[sym];
    extra_bits = DIST_EXTRA_BITS[sym];
    return true;
}

inline unsigned cl_extra_bits(uint8_t sym) noexcept {
    if (sym == 16) return 2;
    if (sym == 17) return 3;
    if (sym == 18) return 7;
    return 0;
}

} // namespace detail

inline bool parse_deflate_impl(const uint8_t *in, size_t len, ParsedDeflate &out, bool prefix_mode, uint64_t initial_history = 0) {
    using namespace detail;
    out = ParsedDeflate{};
    if (!in || !len || len > (size_t)0xffffffffu) return false;
    BitReader br(in, len);
    uint64_t output_pos = 0;

    for (;;) {
        uint32_t final_bit = 0, type = 0;
        if (!br.read_bits(1, final_bit) || !br.read_bits(2, type)) return false;
        if (type > 2) return false;
        NctrDeflateBlock blk;
        blk.final = final_bit != 0;
        blk.type = (uint8_t)type;

        if (type == 0) {
            const unsigned pad = (unsigned)((8u - (unsigned)(br.bitpos & 7u)) & 7u);
            uint32_t pad_bits = 0;
            if (!br.read_bits(pad, pad_bits)) return false;
            blk.stored_pad_count = (uint8_t)pad;
            blk.stored_pad_bits = (uint8_t)pad_bits;
            if (!br.byte_aligned() || br.byte_pos() + 4 > len) return false;
            const uint64_t bp = br.byte_pos();
            const uint32_t slen = (uint32_t)in[bp] | ((uint32_t)in[bp + 1] << 8);
            const uint32_t nlen = (uint32_t)in[bp + 2] | ((uint32_t)in[bp + 3] << 8);
            if ((slen ^ 0xffffu) != nlen) return false;
            br.bitpos += 32;
            if ((uint64_t)slen > len - br.byte_pos()) return false;
            blk.stored_len = (uint16_t)slen;
            blk.stored_payload.assign(in + br.byte_pos(), in + br.byte_pos() + slen);
            br.bitpos += (uint64_t)slen * 8u;
            output_pos += slen;
        } else {
            std::array<uint8_t, NCTR_MAX_LITLEN_SYMBOLS> litlen_lens{};
            std::array<uint8_t, NCTR_MAX_DIST_SYMBOLS> dist_lens{};
            unsigned litlen_count = NCTR_MAX_LITLEN_SYMBOLS;
            unsigned dist_count = NCTR_MAX_DIST_SYMBOLS;

            if (type == 1) {
                fixed_litlen_lengths(litlen_lens);
                fixed_dist_lengths(dist_lens);
            } else {
                uint32_t hlit_w = 0, hdist_w = 0, hclen_w = 0;
                if (!br.read_bits(5, hlit_w) || !br.read_bits(5, hdist_w) || !br.read_bits(4, hclen_w)) return false;
                blk.hlit = (uint16_t)(hlit_w + 257);
                blk.hdist = (uint8_t)(hdist_w + 1);
                blk.hclen = (uint8_t)(hclen_w + 4);
                if (blk.hlit > NCTR_MAX_LITLEN_SYMBOLS || blk.hdist > NCTR_MAX_DIST_SYMBOLS) return false;

                for (unsigned i = 0; i < blk.hclen; ++i) {
                    uint32_t x = 0;
                    if (!br.read_bits(3, x)) return false;
                    blk.cl_code_lengths[CL_ORDER[i]] = (uint8_t)x;
                }
                HuffmanTable cltab;
                if (!cltab.build(blk.cl_code_lengths.data(), NCTR_CL_SYMBOLS, NCTR_MAX_CL_BITS)) return false;

                std::vector<uint8_t> all_lens;
                all_lens.reserve((size_t)blk.hlit + blk.hdist);
                const unsigned total = (unsigned)blk.hlit + blk.hdist;
                while (all_lens.size() < total) {
                    uint32_t sym = 0;
                    if (!cltab.decode(br, sym) || sym > 18) return false;
                    NctrCodeLengthToken ct;
                    ct.sym = (uint8_t)sym;
                    if (sym <= 15) {
                        all_lens.push_back((uint8_t)sym);
                    } else {
                        const unsigned eb = cl_extra_bits((uint8_t)sym);
                        uint32_t extra = 0;
                        if (!br.read_bits(eb, extra)) return false;
                        ct.extra = (uint8_t)extra;
                        unsigned rep = 0;
                        uint8_t val = 0;
                        if (sym == 16) {
                            if (all_lens.empty()) return false;
                            rep = 3 + extra;
                            val = all_lens.back();
                        } else if (sym == 17) {
                            rep = 3 + extra;
                            val = 0;
                        } else {
                            rep = 11 + extra;
                            val = 0;
                        }
                        if (rep > total - all_lens.size()) return false;
                        for (unsigned r = 0; r < rep; ++r) all_lens.push_back(val);
                    }
                    blk.cl_tokens.push_back(ct);
                }
                for (unsigned i = 0; i < blk.hlit; ++i) litlen_lens[i] = all_lens[i];
                for (unsigned i = 0; i < blk.hdist; ++i) dist_lens[i] = all_lens[(size_t)blk.hlit + i];
                litlen_count = blk.hlit;
                dist_count = blk.hdist;
                if (!litlen_lens[256]) return false;
            }

            HuffmanTable littab, disttab;
            if (!littab.build(litlen_lens.data(), litlen_count, NCTR_MAX_HUFF_BITS) ||
                !disttab.build(dist_lens.data(), dist_count, NCTR_MAX_HUFF_BITS)) return false;
            if (type == 2) {
                blk.litlen_lengths = litlen_lens;
                blk.dist_lengths = dist_lens;
            }

            blk.tokens.reserve(256);
            for (;;) {
                uint32_t sym = 0;
                if (!littab.decode(br, sym)) return false;
                if (sym < 256) {
                    NctrDeflateToken t;
                    t.kind = 0;
                    t.literal = (uint8_t)sym;
                    blk.tokens.push_back(t);
                    ++output_pos;
                } else if (sym == 256) {
                    break;
                } else {
                    if (sym > 285) return false;
                    uint16_t lbase = 0, dbase = 0;
                    unsigned leb = 0, deb = 0;
                    if (!length_code_fields(sym, lbase, leb)) return false;
                    uint32_t lextra = 0;
                    if (!br.read_bits(leb, lextra)) return false;
                    uint32_t dsym = 0;
                    if (!disttab.decode(br, dsym)) return false;
                    if (!dist_code_fields(dsym, dbase, deb)) return false;
                    uint32_t dextra = 0;
                    if (!br.read_bits(deb, dextra)) return false;
                    const uint32_t mlen = (uint32_t)lbase + lextra;
                    const uint32_t mdist = (uint32_t)dbase + dextra;
                    if (!mdist || mdist > output_pos + initial_history || mlen > 258 || mdist > 32768) return false;
                    NctrDeflateToken t;
                    t.kind = 1;
                    t.len_sym = (uint16_t)sym;
                    t.len_extra = (uint8_t)lextra;
                    t.dist_sym = (uint8_t)dsym;
                    t.dist_extra = (uint16_t)dextra;
                    t.length = (uint16_t)mlen;
                    t.distance = (uint16_t)mdist;
                    blk.tokens.push_back(t);
                    output_pos += mlen;
                }
                if (blk.tokens.size() > (size_t)64u * 1024 * 1024) return false;
            }
        }

        const bool was_final = blk.final;
        out.blocks.push_back(std::move(blk));
        if (was_final) break;
        if (out.blocks.size() > (size_t)1u * 1024 * 1024) return false;
    }

    const uint64_t rounded_bits = ((br.bitpos + 7u) & ~(uint64_t)7u);
    const unsigned trailing = (unsigned)(rounded_bits - br.bitpos);
    uint32_t trailing_bits = 0;
    if (!br.read_bits(trailing, trailing_bits)) return false;
    if (prefix_mode) {
        if (br.bitpos > (uint64_t)len * 8u) return false;
    } else if (br.bitpos != (uint64_t)len * 8u) return false;
    out.trailing_pad_count = (uint8_t)trailing;
    out.trailing_pad_bits = (uint8_t)trailing_bits;
    out.uncompressed_size = output_pos;
    out.compressed_size = br.byte_pos();
    return true;
}

inline bool parse_deflate(const uint8_t *in, size_t len, ParsedDeflate &out) {
    return parse_deflate_impl(in, len, out, false);
}

// Parse one byte-aligned DEFLATE prefix from a longer buffer.  The result's
// compressed_size is the exact number of bytes occupied by that DEFLATE stream,
// including its final partial-byte padding but excluding any container trailer.
inline bool parse_deflate_prefix(const uint8_t *in, size_t len, ParsedDeflate &out) {
    return parse_deflate_impl(in, len, out, true);
}

// Prefix parse used only for zlib FDICT streams.  The dictionary bytes are not
// present in the container, so checksum reconstruction is impossible; exact
// bitstream parse/re-encode validation remains fully deterministic.
inline bool parse_deflate_prefix_with_dict(const uint8_t *in, size_t len, ParsedDeflate &out) {
    return parse_deflate_impl(in, len, out, true, 32768);
}

inline bool reencode_deflate(const ParsedDeflate &p, std::vector<uint8_t> &out) {
    using namespace detail;
    out.clear();
    if (p.blocks.empty()) return false;
    out.reserve((size_t)p.compressed_size ? (size_t)p.compressed_size : 1024);
    BitWriter bw(out);
    bool saw_final = false;

    std::array<uint8_t, NCTR_MAX_LITLEN_SYMBOLS> fixed_lit{};
    std::array<uint8_t, NCTR_MAX_DIST_SYMBOLS> fixed_dist{};
    fixed_litlen_lengths(fixed_lit);
    fixed_dist_lengths(fixed_dist);

    for (const NctrDeflateBlock &blk : p.blocks) {
        if (saw_final) return false;
        if (blk.type > 2) return false;
        bw.write_bits(blk.final ? 1u : 0u, 1);
        bw.write_bits(blk.type, 2);

        if (blk.type == 0) {
            if (!blk.final && blk.stored_pad_count > 7) return false;
            for (unsigned i = 0; i < blk.stored_pad_count; ++i)
                bw.write_bit((blk.stored_pad_bits >> i) & 1u);
            if (!bw.byte_aligned()) return false;
            if (blk.stored_payload.size() != blk.stored_len) return false;
            const uint32_t slen = blk.stored_len;
            bw.write_bits(slen, 16);
            bw.write_bits(slen ^ 0xffffu, 16);
            bw.write_aligned_bytes(blk.stored_payload.data(), blk.stored_payload.size());
        } else {
            const std::array<uint8_t, NCTR_MAX_LITLEN_SYMBOLS> *litlens = &fixed_lit;
            const std::array<uint8_t, NCTR_MAX_DIST_SYMBOLS> *distlens = &fixed_dist;
            unsigned litcount = NCTR_MAX_LITLEN_SYMBOLS;
            unsigned distcount = NCTR_MAX_DIST_SYMBOLS;
            HuffmanTable cltab;
            if (blk.type == 2) {
                if (blk.hlit < 257 || blk.hlit > NCTR_MAX_LITLEN_SYMBOLS ||
                    blk.hdist < 1 || blk.hdist > NCTR_MAX_DIST_SYMBOLS ||
                    blk.hclen < 4 || blk.hclen > NCTR_CL_SYMBOLS) return false;
                bw.write_bits((uint32_t)blk.hlit - 257u, 5);
                bw.write_bits((uint32_t)blk.hdist - 1u, 5);
                bw.write_bits((uint32_t)blk.hclen - 4u, 4);
                for (unsigned i = 0; i < blk.hclen; ++i)
                    bw.write_bits(blk.cl_code_lengths[CL_ORDER[i]], 3);
                if (!cltab.build(blk.cl_code_lengths.data(), NCTR_CL_SYMBOLS, NCTR_MAX_CL_BITS)) return false;

                unsigned produced = 0;
                const unsigned total = (unsigned)blk.hlit + blk.hdist;
                std::vector<uint8_t> check_lens;
                check_lens.reserve(total);
                for (const NctrCodeLengthToken &ct : blk.cl_tokens) {
                    if (ct.sym > 18 || !cltab.encode_symbol(bw, ct.sym)) return false;
                    const unsigned eb = cl_extra_bits(ct.sym);
                    if (eb) bw.write_bits(ct.extra, eb);
                    if (ct.sym <= 15) {
                        check_lens.push_back(ct.sym);
                    } else {
                        unsigned rep = 0;
                        uint8_t val = 0;
                        if (ct.sym == 16) {
                            if (check_lens.empty()) return false;
                            rep = 3 + ct.extra;
                            val = check_lens.back();
                        } else if (ct.sym == 17) {
                            rep = 3 + ct.extra;
                        } else {
                            rep = 11 + ct.extra;
                        }
                        if (rep > total - check_lens.size()) return false;
                        for (unsigned r = 0; r < rep; ++r) check_lens.push_back(val);
                    }
                    produced = (unsigned)check_lens.size();
                    if (produced > total) return false;
                }
                if (produced != total) return false;
                for (unsigned i = 0; i < blk.hlit; ++i) {
                    if (check_lens[i] != blk.litlen_lengths[i]) return false;
                }
                for (unsigned i = 0; i < blk.hdist; ++i) {
                    if (check_lens[(size_t)blk.hlit + i] != blk.dist_lengths[i]) return false;
                }
                litlens = &blk.litlen_lengths;
                distlens = &blk.dist_lengths;
                litcount = blk.hlit;
                distcount = blk.hdist;
            }

            HuffmanTable littab, disttab;
            if (!littab.build(litlens->data(), litcount, NCTR_MAX_HUFF_BITS) ||
                !disttab.build(distlens->data(), distcount, NCTR_MAX_HUFF_BITS)) return false;
            for (const NctrDeflateToken &t : blk.tokens) {
                if (t.kind == 0) {
                    if (!littab.encode_symbol(bw, t.literal)) return false;
                } else if (t.kind == 1) {
                    uint16_t lbase = 0, dbase = 0;
                    unsigned leb = 0, deb = 0;
                    if (!length_code_fields(t.len_sym, lbase, leb) ||
                        !dist_code_fields(t.dist_sym, dbase, deb)) return false;
                    if ((uint32_t)lbase + t.len_extra != t.length ||
                        (uint32_t)dbase + t.dist_extra != t.distance) return false;
                    if (!littab.encode_symbol(bw, t.len_sym)) return false;
                    if (leb) bw.write_bits(t.len_extra, leb);
                    if (!disttab.encode_symbol(bw, t.dist_sym)) return false;
                    if (deb) bw.write_bits(t.dist_extra, deb);
                } else {
                    return false;
                }
            }
            if (!littab.encode_symbol(bw, 256)) return false;
        }
        if (blk.final) saw_final = true;
    }
    if (!saw_final) return false;
    for (unsigned i = 0; i < p.trailing_pad_count; ++i)
        bw.write_bit((p.trailing_pad_bits >> i) & 1u);
    if (!bw.byte_aligned()) return false;
    return true;
}

// Convenience inflater for the parsed representation.  It is independent of
// RFC stream parsing and is used by container transforms that want the exact
// uncompressed member bytes without re-walking the compressed bitstream.
inline uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len) noexcept {
    static constexpr auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (unsigned k = 0; k < 8; ++k) c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    crc ^= 0xffffffffu;
    for (size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
    return crc ^ 0xffffffffu;
}

inline uint32_t crc32_compute(const uint8_t *data, size_t len) noexcept {
    return crc32_update(0, data, len);
}

// Streaming output statistics for container checksum validation.  This uses
// only the normal 32 KiB LZ77 window and does not materialize the output.
inline bool parsed_output_stats(const ParsedDeflate &p, uint32_t &crc_out, uint32_t &adler_out) {
    if (p.uncompressed_size > (uint64_t)0xffffffffu) return false;
    std::array<uint8_t, 32768> window{};
    uint64_t outpos = 0;
    uint32_t crc = 0;
    uint32_t a = 1, b = 0;
    auto append = [&](uint8_t x) {
        crc = crc32_update(crc, &x, 1);
        a += x;
        if (a >= 65521u) a -= 65521u;
        b += a;
        if (b >= 65521u) b -= 65521u;
        window[outpos & 32767u] = x;
        ++outpos;
    };
    for (const NctrDeflateBlock &blk : p.blocks) {
        if (blk.type == 0) {
            for (uint8_t x : blk.stored_payload) append(x);
        } else {
            for (const NctrDeflateToken &t : blk.tokens) {
                if (t.kind == 0) {
                    append(t.literal);
                } else {
                    if (!t.distance || t.distance > outpos) return false;
                    for (uint32_t k = 0; k < t.length; ++k) append(window[(outpos - t.distance) & 32767u]);
                }
            }
        }
    }
    if (outpos != p.uncompressed_size) return false;
    crc_out = crc;
    adler_out = (b << 16) | a;
    return true;
}

inline bool inflate_parsed_deflate(const ParsedDeflate &p, std::vector<uint8_t> &out) {
    if (p.uncompressed_size > (uint64_t)0xffffffffu) return false;
    out.clear();
    out.reserve((size_t)p.uncompressed_size);
    for (const NctrDeflateBlock &blk : p.blocks) {
        if (blk.type == 0) {
            out.insert(out.end(), blk.stored_payload.begin(), blk.stored_payload.end());
        } else {
            for (const NctrDeflateToken &t : blk.tokens) {
                if (t.kind == 0) {
                    out.push_back(t.literal);
                } else {
                    if (!t.distance || t.distance > out.size()) return false;
                    const size_t src = out.size() - t.distance;
                    for (unsigned k = 0; k < t.length; ++k) out.push_back(out[src + k]);
                }
            }
        }
    }
    return out.size() == p.uncompressed_size;
}

} // namespace nctrdef

#endif // NCTR_DEFLATE_HPP
