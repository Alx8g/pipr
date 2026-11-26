#pragma once

// pipr_jpeg.hpp -- pure-C++20, zero-dependency, bit-exact baseline JPEG
// entropy recompressor.  The codec never relies on libjpeg, platform decoders,
// or pixel reconstruction: it parses the JPEG container, decodes the quantized
// DCT coefficients directly from the baseline Huffman stream, verifies that the
// symbols re-encode to the exact original entropy bytes, and then represents
// those coefficients with a causal context-adaptive arithmetic coder.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace pipr_jpeg {

struct Stats {
    size_t input_bytes = 0;
    size_t output_bytes = 0;
    size_t entropy_bytes = 0;
    size_t skeleton_bytes = 0;
    size_t coefficient_bytes = 0;
    size_t scans = 0;
    size_t blocks = 0;
};

namespace detail {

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

inline uint16_t be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

inline void put32le(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back((uint8_t)v);
    out.push_back((uint8_t)(v >> 8));
    out.push_back((uint8_t)(v >> 16));
    out.push_back((uint8_t)(v >> 24));
}

inline uint32_t get32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline constexpr std::array<uint32_t, 256> CRC_TABLE = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        t[i] = c;
    }
    return t;
}();

inline uint32_t crc32_bytes(const uint8_t *p, size_t n) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) c = CRC_TABLE[(c ^ p[i]) & 255] ^ (c >> 8);
    return c ^ 0xffffffffu;
}

inline unsigned bit_length32(uint32_t x) {
    unsigned n = 0;
    while (x) {
        ++n;
        x >>= 1;
    }
    return n;
}

struct HuffTable {
    std::array<uint8_t, 17> counts{};
    std::array<uint8_t, 256> symbols{};
    std::array<uint32_t, 17> firstcode{};
    std::array<uint32_t, 17> valptr{};
    std::array<uint16_t, 256> enc_code{};
    std::array<uint8_t, 256> enc_len{};
    std::array<uint8_t, 256> fast_len{};
    std::array<uint8_t, 256> fast_sym{};
    bool valid = false;

    bool build(const uint8_t *cnt, const uint8_t *sym, size_t total) {
        counts.fill(0);
        symbols.fill(0);
        firstcode.fill(0);
        valptr.fill(0);
        enc_code.fill(0);
        enc_len.fill(0);
        fast_len.fill(0);
        fast_sym.fill(0);
        if (total > 256) return false;
        uint32_t kraft = 0;
        size_t sum = 0;
        for (unsigned l = 1; l <= 16; ++l) {
            counts[l] = cnt[l - 1];
            sum += counts[l];
            kraft += (uint32_t)counts[l] << (16 - l);
        }
        if (sum != total || kraft > 65536u) return false;
        for (size_t i = 0; i < total; ++i) symbols[i] = sym[i];
        std::array<uint8_t, 256> seen{};
        uint32_t code = 0;
        size_t k = 0;
        for (unsigned l = 1; l <= 16; ++l) {
            firstcode[l] = code;
            valptr[l] = (uint32_t)k;
            const unsigned n = counts[l];
            if (n && code + n > (1u << l)) return false;
            for (unsigned i = 0; i < n; ++i) {
                const uint8_t s = symbols[k++];
                if (seen[s]) return false;
                seen[s] = 1;
                enc_code[s] = (uint16_t)code;
                enc_len[s] = (uint8_t)l;
                ++code;
            }
            code <<= 1;
        }
        for (size_t i = 0; i < total; ++i) {
            const uint8_t sym = symbols[i];
            const unsigned len = enc_len[sym];
            if (!len || len > 8) continue;
            const unsigned code = enc_code[sym];
            const unsigned start = code << (8 - len);
            const unsigned replicas = 1u << (8 - len);
            for (unsigned r = 0; r < replicas; ++r) {
                fast_len[start + r] = (uint8_t)len;
                fast_sym[start + r] = sym;
            }
        }
        valid = true;
        return true;
    }
};

struct ComponentInfo {
    int id = 0;
    int h = 1;
    int v = 1;
    int tq = 0;
};

struct ScanComp {
    int comp = 0;
    int td = 0;
    int ta = 0;
};

struct BlockRef {
    uint16_t comp = 0;
    uint16_t bx = 0;
    uint16_t by = 0;
};

using CoeffBlock = std::array<int16_t, 64>;

struct Scan {
    size_t entropy_start = 0;
    size_t entropy_end = 0;
    size_t skeleton_pos = 0;
    uint32_t restart_interval = 0;
    uint64_t mcus = 0;
    uint32_t blocks_per_mcu = 0;
    uint64_t intervals = 1;
    uint8_t ss = 0;
    uint8_t se = 63;
    uint8_t ah = 0;
    uint8_t al = 0;
    bool progressive = false;
    std::vector<ScanComp> comps;
    std::array<int, 4> td_of{-1, -1, -1, -1};
    std::array<int, 4> ta_of{-1, -1, -1, -1};
    std::vector<BlockRef> refs;
    std::vector<CoeffBlock> blocks;
    std::vector<uint8_t> pad_width;
    std::vector<uint8_t> pad_bits;
    std::array<HuffTable, 4> dc_tables;
    std::array<HuffTable, 4> ac_tables;
};

struct ParsedJpeg {
    int width = 0;
    int height = 0;
    std::vector<ComponentInfo> components;
    std::vector<Scan> scans;
    size_t consumed = 0;
    size_t entropy_bytes = 0;
};

inline uint64_t block_key(unsigned comp, unsigned bx, unsigned by) {
    return ((uint64_t)comp << 40) | ((uint64_t)by << 20) | (uint64_t)bx;
}

inline size_t entropy_bytes_before_marker(const uint8_t *d, size_t n, size_t pos) {
    size_t p = pos;
    while (p < n) {
        if (d[p] != 0xff) {
            ++p;
            continue;
        }
        if (p + 1 >= n) break;
        const uint8_t next = d[p + 1];
        if (next == 0x00) {
            p += 2;
            continue;
        }
        if (next >= 0xd0 && next <= 0xd7) {
            p += 2;
            continue;
        }
        if (next == 0xff) {
            ++p;
            continue;
        }
        break;
    }
    return p - pos;
}

inline uint64_t compressed_input_block_budget(size_t input_len) {
    return std::min<uint64_t>(4ULL << 20, std::max<uint64_t>(4096, (uint64_t)input_len * 16));
}

template <typename Frame>
inline bool configure_scan(Scan &scan, const Frame &jpeg, uint32_t restart_interval, uint64_t max_refs) {
    if (scan.comps.empty() || scan.comps.size() > 4 || jpeg.width <= 0 || jpeg.height <= 0) return false;
    int maxh = 0, maxv = 0;
    for (const ComponentInfo &c : jpeg.components) {
        maxh = std::max(maxh, c.h);
        maxv = std::max(maxv, c.v);
    }
    scan.restart_interval = restart_interval;
    scan.td_of.fill(-1);
    scan.ta_of.fill(-1);
    scan.refs.clear();
    scan.blocks_per_mcu = 0;

    if (scan.comps.size() == 1) {
        const ScanComp &sc = scan.comps[0];
        const ComponentInfo &c = jpeg.components[(size_t)sc.comp];
        const uint64_t cw = ((uint64_t)jpeg.width * (uint64_t)c.h + (uint64_t)maxh - 1) / (uint64_t)maxh;
        const uint64_t ch = ((uint64_t)jpeg.height * (uint64_t)c.v + (uint64_t)maxv - 1) / (uint64_t)maxv;
        const uint64_t bw = (cw + 7) / 8;
        const uint64_t bh = (ch + 7) / 8;
        if (!bw || !bh || bw >= (1u << 20) || bh >= (1u << 20) || bw * bh > (4u << 20)) return false;
        scan.mcus = bw * bh;
        scan.blocks_per_mcu = 1;
        if (scan.mcus > max_refs) return false;
        scan.refs.reserve((size_t)scan.mcus);
        for (uint32_t by = 0; by < (uint32_t)bh; ++by) {
            for (uint32_t bx = 0; bx < (uint32_t)bw; ++bx) {
                scan.refs.push_back({(uint16_t)sc.comp, (uint16_t)bx, (uint16_t)by});
            }
        }
    } else {
        const uint64_t mcuw = (uint64_t)maxh * 8;
        const uint64_t mcuh = (uint64_t)maxv * 8;
        const uint64_t mx = ((uint64_t)jpeg.width + mcuw - 1) / mcuw;
        const uint64_t my = ((uint64_t)jpeg.height + mcuh - 1) / mcuh;
        if (!mx || !my || mx * my > (4u << 20)) return false;
        scan.mcus = mx * my;
        uint32_t blocks_per_mcu = 0;
        for (const ScanComp &sc : scan.comps) {
            const ComponentInfo &c = jpeg.components[(size_t)sc.comp];
            blocks_per_mcu += (uint32_t)(c.h * c.v);
        }
        if (!blocks_per_mcu || blocks_per_mcu > 10) return false;
        scan.blocks_per_mcu = blocks_per_mcu;
        if ((uint64_t)scan.mcus * blocks_per_mcu > max_refs) return false;
        scan.refs.reserve((size_t)(scan.mcus * blocks_per_mcu));
        for (uint32_t yy = 0; yy < (uint32_t)my; ++yy) {
            for (uint32_t xx = 0; xx < (uint32_t)mx; ++xx) {
                for (const ScanComp &sc : scan.comps) {
                    const ComponentInfo &c = jpeg.components[(size_t)sc.comp];
                    for (int vy = 0; vy < c.v; ++vy) {
                        for (int hx = 0; hx < c.h; ++hx) {
                            const uint32_t bx = xx * (uint32_t)c.h + (uint32_t)hx;
                            const uint32_t by = yy * (uint32_t)c.v + (uint32_t)vy;
                            if (bx >= (1u << 20) || by >= (1u << 20)) return false;
                            scan.refs.push_back({(uint16_t)sc.comp, (uint16_t)bx, (uint16_t)by});
                        }
                    }
                }
            }
        }
    }
    for (const ScanComp &sc : scan.comps) {
        if (sc.comp < 0 || sc.comp >= 4) return false;
        scan.td_of[(size_t)sc.comp] = sc.td;
        scan.ta_of[(size_t)sc.comp] = sc.ta;
    }
    scan.intervals = scan.restart_interval ? ((scan.mcus + scan.restart_interval - 1) / scan.restart_interval) : 1;
    if (!scan.intervals || scan.intervals > scan.mcus || scan.intervals > (1u << 24)) return false;
    scan.pad_width.assign((size_t)scan.intervals, 0);
    scan.pad_bits.assign((size_t)scan.intervals, 0);
    scan.blocks.assign((size_t)scan.refs.size(), CoeffBlock{});
    return scan.blocks.size() == scan.refs.size();
}

struct EntropyReader {
    const uint8_t *d = nullptr;
    size_t n = 0;
    size_t pos = 0;
    uint64_t bitbuf = 0;
    unsigned nbits = 0;

    bool fill_byte() {
        if (pos >= n) return false;
        uint8_t b;
        if (d[pos] != 0xff) {
            b = d[pos++];
        } else if (pos + 1 < n && d[pos + 1] == 0x00) {
            b = 0xff;
            pos += 2;
        } else {
            return false;
        }
        bitbuf = (bitbuf << 8) | b;
        nbits += 8;
        return true;
    }

    void fill_up_to(unsigned want) {
        while (nbits < want && fill_byte()) {
        }
    }

    int bit() {
        if (!nbits && !fill_byte()) return -1;
        const int b = (int)((bitbuf >> (nbits - 1)) & 1u);
        --nbits;
        bitbuf &= nbits >= 64 ? ~0ull : ((1ull << nbits) - 1ull);
        return b;
    }

    uint32_t peek(unsigned count) const {
        return (uint32_t)((bitbuf >> (nbits - count)) & ((1u << count) - 1u));
    }

    void consume(unsigned count) {
        nbits -= count;
        bitbuf &= nbits >= 64 ? ~0ull : ((1ull << nbits) - 1ull);
    }

    bool bits(unsigned count, uint32_t &v) {
        while (nbits < count) {
            if (!fill_byte()) return false;
        }
        v = count ? peek(count) : 0;
        consume(count);
        return true;
    }

    uint8_t capture_pad(uint8_t &bits_out) {
        const uint8_t width = (uint8_t)nbits;
        bits_out = (uint8_t)(bitbuf & 0xffu);
        bitbuf = 0;
        nbits = 0;
        return width;
    }

    bool consume_restart(unsigned idx) {
        if (nbits) return false;
        const uint8_t want = (uint8_t)(0xd0 + (idx & 7));
        if (pos + 1 >= n || d[pos] != 0xff || d[pos + 1] != want) return false;
        pos += 2;
        return true;
    }
};

struct EntropyWriter {
    std::vector<uint8_t> out;
    uint64_t bitbuf = 0;
    unsigned nbits = 0;

    void emit_byte(uint8_t b) {
        out.push_back(b);
        if (b == 0xff) out.push_back(0x00);
    }

    void flush_full_bytes() {
        while (nbits >= 8) {
            const uint8_t b = (uint8_t)(bitbuf >> (nbits - 8));
            emit_byte(b);
            nbits -= 8;
            bitbuf &= nbits >= 64 ? ~0ull : ((1ull << nbits) - 1ull);
        }
    }

    void bit(bool b) {
        bitbuf = (bitbuf << 1) | (b ? 1u : 0u);
        ++nbits;
        flush_full_bytes();
    }

    void bits(uint32_t v, unsigned n) {
        if (!n) return;
        bitbuf = (bitbuf << n) | (v & ((n == 32) ? 0xffffffffu : ((1u << n) - 1u)));
        nbits += n;
        flush_full_bytes();
    }

    void pad(unsigned width, unsigned bits) {
        if (width) this->bits(bits, width);
    }

    bool marker(uint8_t m) {
        if (nbits != 0) return false;
        out.push_back(0xff);
        out.push_back(m);
        return true;
    }
};

inline int huff_decode(EntropyReader &br, const HuffTable &t) {
    br.fill_up_to(16);
    if (!br.nbits) return -1;
    if (br.nbits >= 8) {
        const unsigned idx = br.peek(8);
        const unsigned flen = t.fast_len[idx];
        if (flen && flen <= br.nbits) {
            const unsigned sym = t.fast_sym[idx];
            br.consume(flen);
            return (int)sym;
        }
    }
    const unsigned limit = std::min<unsigned>(16, br.nbits);
    for (unsigned len = 1; len <= limit; ++len) {
        const uint32_t code = br.peek(len);
        const uint32_t count = t.counts[len];
        const uint32_t first = t.firstcode[len];
        if (count && code >= first && code < first + count) {
            const int sym = t.symbols[t.valptr[len] + code - first];
            br.consume(len);
            return sym;
        }
    }
    return -1;
}

inline bool receive_extend(EntropyReader &br, unsigned s, int32_t &v) {
    if (!s) {
        v = 0;
        return true;
    }
    if (s > 16) return false;
    uint32_t x = 0;
    if (!br.bits(s, x)) return false;
    if (x < (1u << (s - 1))) v = (int32_t)x + 1 - (int32_t)(1u << s);
    else v = (int32_t)x;
    return true;
}

inline bool decode_coeff_block(EntropyReader &br, const HuffTable &dc, const HuffTable &ac,
                               int32_t &dc_pred, CoeffBlock &zz) {
    zz.fill(0);
    const int ss = huff_decode(br, dc);
    if (ss < 0 || ss > 11) return false;
    int32_t diff = 0;
    if (!receive_extend(br, (unsigned)ss, diff)) return false;
    dc_pred += diff;
    if (dc_pred < -32768 || dc_pred > 32767) return false;
    zz[0] = (int16_t)dc_pred;

    unsigned k = 1;
    while (k < 64) {
        const int rsx = huff_decode(br, ac);
        if (rsx < 0) return false;
        const unsigned run = (unsigned)rsx >> 4;
        const unsigned size = (unsigned)rsx & 15;
        if (!size) {
            if (run == 0) break;
            if (run != 15) return false;
            k += 16;
            if (k > 64) return false;
            continue;
        }
        if (size > 10) return false;
        k += run;
        if (k >= 64) return false;
        int32_t val = 0;
        if (!receive_extend(br, size, val) || val < -32768 || val > 32767) return false;
        zz[k] = (int16_t)val;
        ++k;
    }
    return true;
}

inline unsigned magnitude_category(int32_t v) {
    return bit_length32(v < 0 ? (uint32_t)(-(int64_t)v) : (uint32_t)v);
}

inline void huff_encode_bits(EntropyWriter &w, const HuffTable &t, unsigned symbol, bool &ok) {
    const uint8_t len = t.enc_len[symbol & 255];
    if (!len) {
        ok = false;
        return;
    }
    w.bits(t.enc_code[symbol & 255], len);
}

inline bool encode_coeff_block(EntropyWriter &w, const HuffTable &dc, const HuffTable &ac,
                               int32_t &dc_pred, const CoeffBlock &zz) {
    bool ok = true;
    const int32_t curdc = zz[0];
    const int32_t diff = curdc - dc_pred;
    dc_pred = curdc;
    const unsigned dcat = magnitude_category(diff);
    if (dcat > 11) return false;
    huff_encode_bits(w, dc, dcat, ok);
    if (dcat) {
        const uint32_t mag = diff < 0 ? (uint32_t)(diff + ((1u << dcat) - 1u)) : (uint32_t)diff;
        w.bits(mag, dcat);
    }

    unsigned last = 0;
    for (unsigned i = 1; i < 64; ++i) if (zz[i]) last = i;
    unsigned run = 0;
    for (unsigned k = 1; k <= last; ++k) {
        const int32_t val = zz[k];
        if (!val) {
            ++run;
            continue;
        }
        while (run >= 16) {
            huff_encode_bits(w, ac, 0xf0, ok);
            run -= 16;
        }
        const unsigned cat = magnitude_category(val);
        if (cat > 10) return false;
        huff_encode_bits(w, ac, (run << 4) | cat, ok);
        const uint32_t mag = val < 0 ? (uint32_t)(val + ((1u << cat) - 1u)) : (uint32_t)val;
        w.bits(mag, cat);
        run = 0;
    }
    if (last < 63) huff_encode_bits(w, ac, 0x00, ok);
    return ok;
}

inline bool encode_scan_entropy(const Scan &scan, std::vector<uint8_t> &out) {
    if (!scan.mcus || !scan.blocks_per_mcu || scan.blocks.size() != scan.refs.size()) return false;
    EntropyWriter w;
    w.out.reserve((size_t)std::min<uint64_t>(scan.refs.size() * 16u, (uint64_t)SIZE_MAX));
    std::array<int32_t, 4> dc_pred{};
    size_t bi = 0;
    uint64_t done_mcus = 0;
    for (uint64_t interval = 0; interval < scan.intervals; ++interval) {
        dc_pred.fill(0);
        const uint64_t left = scan.mcus - done_mcus;
        const uint64_t amount = scan.restart_interval ? std::min<uint64_t>(scan.restart_interval, left) : left;
        for (uint64_t m = 0; m < amount; ++m) {
            for (uint32_t j = 0; j < scan.blocks_per_mcu; ++j) {
                if (bi >= scan.blocks.size()) return false;
                const BlockRef &ref = scan.refs[bi];
                const int td = scan.td_of[ref.comp];
                const int ta = scan.ta_of[ref.comp];
                if (td < 0 || ta < 0) return false;
                if (!encode_coeff_block(w, scan.dc_tables[(size_t)td], scan.ac_tables[(size_t)ta],
                                        dc_pred[ref.comp], scan.blocks[bi])) return false;
                ++bi;
            }
            ++done_mcus;
        }
        if (interval >= scan.pad_width.size() || interval >= scan.pad_bits.size()) return false;
        w.pad(scan.pad_width[(size_t)interval], scan.pad_bits[(size_t)interval]);
        if (w.nbits != 0) return false;
        if (interval + 1 < scan.intervals && !w.marker((uint8_t)(0xd0 + (interval & 7)))) return false;
    }
    if (done_mcus != scan.mcus || bi != scan.blocks.size()) return false;
    out = std::move(w.out);
    return true;
}

inline bool decode_scan_entropy(const uint8_t *d, size_t n, size_t &pos, Scan &scan) {
    EntropyReader br;
    br.d = d;
    br.n = n;
    br.pos = pos;
    std::array<int32_t, 4> dc_pred{};
    size_t bi = 0;
    uint64_t done_mcus = 0;
    for (uint64_t interval = 0; interval < scan.intervals; ++interval) {
        dc_pred.fill(0);
        const uint64_t left = scan.mcus - done_mcus;
        const uint64_t amount = scan.restart_interval ? std::min<uint64_t>(scan.restart_interval, left) : left;
        for (uint64_t m = 0; m < amount; ++m) {
            for (uint32_t j = 0; j < scan.blocks_per_mcu; ++j) {
                if (bi >= scan.blocks.size()) return false;
                const BlockRef &ref = scan.refs[bi];
                const int td = scan.td_of[ref.comp];
                const int ta = scan.ta_of[ref.comp];
                if (td < 0 || ta < 0) return false;
                if (!decode_coeff_block(br, scan.dc_tables[(size_t)td], scan.ac_tables[(size_t)ta],
                                        dc_pred[ref.comp], scan.blocks[bi])) return false;
                ++bi;
            }
            ++done_mcus;
        }
        uint8_t bits = 0;
        const uint8_t width = br.capture_pad(bits);
        if (interval >= scan.pad_width.size()) return false;
        scan.pad_width[(size_t)interval] = width;
        scan.pad_bits[(size_t)interval] = bits;
        if (interval + 1 < scan.intervals && !br.consume_restart((unsigned)interval)) return false;
    }
    if (done_mcus != scan.mcus || bi != scan.blocks.size()) return false;
    pos = br.pos;
    scan.entropy_end = br.pos;
    return true;
}

inline bool next_marker(const uint8_t *d, size_t n, size_t &pos, uint8_t &marker) {
    if (pos + 1 >= n || d[pos] != 0xff) return false;
    while (pos + 1 < n && d[pos + 1] == 0xff) ++pos;
    if (pos + 1 >= n || d[pos + 1] == 0x00) return false;
    marker = d[pos + 1];
    pos += 2;
    return true;
}

inline bool parse_dht(const uint8_t *p, const uint8_t *end,
                      std::array<HuffTable, 4> (&tables)[2]) {
    while (p < end) {
        if (end - p < 17) return false;
        const uint8_t tc_th = *p++;
        const unsigned tc = tc_th >> 4;
        const unsigned th = tc_th & 15;
        if (tc > 1 || th > 3) return false;
        uint8_t counts[16];
        std::memcpy(counts, p, 16);
        p += 16;
        size_t total = 0;
        for (unsigned i = 0; i < 16; ++i) total += counts[i];
        if (total > 256 || (size_t)(end - p) < total) return false;
        HuffTable t;
        if (!t.build(counts, p, total)) return false;
        p += total;
        tables[tc][th] = t;
    }
    return p == end;
}

inline bool parse_sof0(const uint8_t *p, const uint8_t *end, ParsedJpeg &jpeg) {
    if (end - p < 6) return false;
    if (p[0] != 8) return false;
    const int height = be16(p + 1);
    const int width = be16(p + 3);
    const unsigned count = p[5];
    if (!width || !height || !count || count > 4 || end - p != 6 + (ptrdiff_t)(3 * count)) return false;
    jpeg.width = width;
    jpeg.height = height;
    jpeg.components.clear();
    std::array<uint8_t, 256> ids{};
    for (unsigned i = 0; i < count; ++i) {
        const uint8_t *q = p + 6 + i * 3;
        const int id = q[0];
        const int h = q[1] >> 4;
        const int v = q[1] & 15;
        const int tq = q[2];
        if (!h || !v || h > 4 || v > 4 || h * v > 10 || tq > 3 || ids[(uint8_t)id]) return false;
        ids[(uint8_t)id] = 1;
        jpeg.components.push_back({id, h, v, tq});
    }
    return true;
}

inline bool parse_sos_header(const uint8_t *p, const uint8_t *end, ParsedJpeg &jpeg,
                             Scan &scan, uint32_t restart_interval, uint64_t max_refs) {
    if (jpeg.components.empty() || end - p < 1) return false;
    const unsigned ns = p[0];
    if (!ns || ns > 4 || end - p != 1 + (ptrdiff_t)(2 * ns) + 3) return false;
    scan.comps.clear();
    for (unsigned i = 0; i < ns; ++i) {
        const uint8_t id = p[1 + 2 * i];
        const uint8_t tt = p[2 + 2 * i];
        int comp = -1;
        for (size_t j = 0; j < jpeg.components.size(); ++j) {
            if (jpeg.components[j].id == id) {
                comp = (int)j;
                break;
            }
        }
        if (comp < 0 || (tt >> 4) > 3 || (tt & 15) > 3) return false;
        scan.comps.push_back({comp, tt >> 4, tt & 15});
    }
    const uint8_t ss = p[1 + 2 * ns];
    const uint8_t se = p[2 + 2 * ns];
    const uint8_t ahal = p[3 + 2 * ns];
    if (ss != 0 || se != 63 || ahal != 0) return false;
    return configure_scan(scan, jpeg, restart_interval, max_refs);
}

inline bool parse_original(const uint8_t *d, size_t n, ParsedJpeg &jpeg) {
    if (n < 4 || d[0] != 0xff || d[1] != 0xd8) return false;
    size_t pos = 2;
    std::array<HuffTable, 4> tables[2];
    uint32_t restart_interval = 0;
    bool have_sof = false;
    bool have_eoi = false;
    std::unordered_set<uint64_t> coded_blocks;
    size_t total_coeff_blocks = 0;

    while (pos < n) {
        uint8_t marker = 0;
        if (!next_marker(d, n, pos, marker)) return false;
        if (marker == 0xd9) {
            jpeg.consumed = pos;
            have_eoi = true;
            break;
        }
        if (marker == 0xd8) return false;
        if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (pos + 2 > n) return false;
        const uint32_t seglen = be16(d + pos);
        if (seglen < 2 || pos + seglen > n) return false;
        const uint8_t *sp = d + pos + 2;
        const uint8_t *se = d + pos + seglen;
        if (marker == 0xc0) {
            if (have_sof || !parse_sof0(sp, se, jpeg)) return false;
            have_sof = true;
        } else if ((marker >= 0xc1 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc)) {
            return false;
        } else if (marker == 0xc4) {
            if (!parse_dht(sp, se, tables)) return false;
        } else if (marker == 0xdd) {
            if (seglen != 4) return false;
            restart_interval = be16(sp);
        } else if (marker == 0xda) {
            if (!have_sof) return false;
            Scan scan;
            const size_t entropy_start = pos + seglen;
            const uint64_t entropy_budget = (uint64_t)entropy_bytes_before_marker(d, n, entropy_start);
            if (entropy_budget > UINT64_MAX / 4) return false;
            if (!parse_sos_header(sp, se, jpeg, scan, restart_interval, entropy_budget * 4)) return false;
            scan.dc_tables = tables[0];
            scan.ac_tables = tables[1];
            for (const ScanComp &sc : scan.comps) {
                if (!scan.dc_tables[(size_t)sc.td].valid || !scan.ac_tables[(size_t)sc.ta].valid) return false;
            }
            for (const BlockRef &r : scan.refs) {
                const uint64_t key = block_key(r.comp, r.bx, r.by);
                if (!coded_blocks.insert(key).second) return false;
            }
            total_coeff_blocks += scan.refs.size();
            if (total_coeff_blocks > (4u << 20)) return false;
            size_t ep = pos + seglen;
            scan.entropy_start = ep;
            if (!decode_scan_entropy(d, n, ep, scan)) return false;
            jpeg.entropy_bytes += scan.entropy_end - scan.entropy_start;
            std::vector<uint8_t> verification;
            if (!encode_scan_entropy(scan, verification)) return false;
            const size_t elen = scan.entropy_end - scan.entropy_start;
            if (verification.size() != elen ||
                (elen && std::memcmp(verification.data(), d + scan.entropy_start, elen) != 0)) return false;
            jpeg.scans.push_back(std::move(scan));
            pos = ep;
            continue;
        }
        pos += seglen;
    }
    if (!have_eoi || jpeg.scans.empty()) return false;
    return true;
}

inline bool parse_skeleton(const uint8_t *d, size_t n, const std::vector<size_t> &insert_positions,
                           ParsedJpeg &jpeg, uint64_t max_refs) {
    if (n < 4 || d[0] != 0xff || d[1] != 0xd8 || insert_positions.empty()) return false;
    size_t pos = 2;
    size_t scan_index = 0;
    std::array<HuffTable, 4> tables[2];
    uint32_t restart_interval = 0;
    bool have_sof = false;
    bool have_eoi = false;
    std::unordered_set<uint64_t> coded_blocks;
    size_t total_coeff_blocks = 0;

    while (pos < n) {
        uint8_t marker = 0;
        if (!next_marker(d, n, pos, marker)) return false;
        if (marker == 0xd9) {
            have_eoi = true;
            if (pos != n) return false;
            break;
        }
        if (marker == 0xd8) return false;
        if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (pos + 2 > n) return false;
        const uint32_t seglen = be16(d + pos);
        if (seglen < 2 || pos + seglen > n) return false;
        const uint8_t *sp = d + pos + 2;
        const uint8_t *se = d + pos + seglen;
        if (marker == 0xc0) {
            if (have_sof || !parse_sof0(sp, se, jpeg)) return false;
            have_sof = true;
        } else if ((marker >= 0xc1 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc)) {
            return false;
        } else if (marker == 0xc4) {
            if (!parse_dht(sp, se, tables)) return false;
        } else if (marker == 0xdd) {
            if (seglen != 4) return false;
            restart_interval = be16(sp);
        } else if (marker == 0xda) {
            if (!have_sof || scan_index >= insert_positions.size()) return false;
            Scan scan;
            if (!parse_sos_header(sp, se, jpeg, scan, restart_interval, max_refs)) return false;
            if (pos + seglen != insert_positions[scan_index]) return false;
            scan.skeleton_pos = insert_positions[scan_index];
            scan.dc_tables = tables[0];
            scan.ac_tables = tables[1];
            for (const ScanComp &sc : scan.comps) {
                if (!scan.dc_tables[(size_t)sc.td].valid || !scan.ac_tables[(size_t)sc.ta].valid) return false;
            }
            for (const BlockRef &r : scan.refs) {
                const uint64_t key = block_key(r.comp, r.bx, r.by);
                if (!coded_blocks.insert(key).second) return false;
            }
            total_coeff_blocks += scan.refs.size();
            if (total_coeff_blocks > (4u << 20)) return false;
            jpeg.scans.push_back(std::move(scan));
            ++scan_index;
        }
        pos += seglen;
    }
    return have_eoi && scan_index == insert_positions.size() && !jpeg.scans.empty();
}

// ---------------------------------------------------------------------------
// Progressive DCT (SOF2) entropy coding.
//
// Progressive scans are decoded into one exact quantized-DCT coefficient
// grid.  The scan headers themselves remain in the skeleton, so the PJG2
// payload only needs the final coefficient grid plus the exact per-restart
// pad bits.  Re-encoding is deliberately strict: libjpeg-compatible EOBRUN
// packing (including its 1000-bit correction-bit buffer rule) is reproduced
// and every scan is compared byte-for-byte with the input before a file is
// accepted.  Streams using a different legal EOBRUN splitting policy simply
// fail verification and are passed through unchanged by the caller.

struct ProgressiveJpeg {
    int width = 0;
    int height = 0;
    std::vector<ComponentInfo> components;
    std::vector<Scan> scans;
    size_t consumed = 0;
    size_t entropy_bytes = 0;
    std::array<uint32_t, 4> block_width{};
    std::array<uint32_t, 4> block_height{};
    std::array<size_t, 4> grid_offset{};
    std::vector<CoeffBlock> grid;
    std::vector<uint8_t> covered;
    size_t grid_cells = 0;
};

inline bool initialize_progressive_grid(ProgressiveJpeg &jpeg, uint64_t max_grid_blocks) {
    if (jpeg.width <= 0 || jpeg.height <= 0 || jpeg.components.empty() || jpeg.components.size() > 4) return false;
    int maxh = 0, maxv = 0;
    for (const ComponentInfo &c : jpeg.components) {
        maxh = std::max(maxh, c.h);
        maxv = std::max(maxv, c.v);
    }
    if (!maxh || !maxv) return false;
    const uint64_t mx = ((uint64_t)jpeg.width + (uint64_t)maxh * 8 - 1) / ((uint64_t)maxh * 8);
    const uint64_t my = ((uint64_t)jpeg.height + (uint64_t)maxv * 8 - 1) / ((uint64_t)maxv * 8);
    if (!mx || !my || mx >= (1u << 20) || my >= (1u << 20)) return false;
    jpeg.block_width.fill(0);
    jpeg.block_height.fill(0);
    jpeg.grid_offset.fill(0);
    size_t total = 0;
    for (size_t i = 0; i < jpeg.components.size(); ++i) {
        const ComponentInfo &c = jpeg.components[i];
        const uint64_t bw = mx * (uint64_t)c.h;
        const uint64_t bh = my * (uint64_t)c.v;
        const uint64_t cells = bw * bh;
        if (!bw || !bh || bw >= (1u << 20) || bh >= (1u << 20) ||
            cells > (4u << 20) || cells > max_grid_blocks ||
            total > (size_t)std::min<uint64_t>((4u << 20), max_grid_blocks) - (size_t)cells) return false;
        jpeg.block_width[i] = (uint32_t)bw;
        jpeg.block_height[i] = (uint32_t)bh;
        jpeg.grid_offset[i] = total;
        total += (size_t)cells;
    }
    jpeg.grid_cells = total;
    jpeg.grid.assign(total, CoeffBlock{});
    jpeg.covered.assign(total, 0);
    return true;
}

inline size_t progressive_index(const ProgressiveJpeg &jpeg, unsigned comp, unsigned bx, unsigned by) {
    return jpeg.grid_offset[comp] + (size_t)by * jpeg.block_width[comp] + bx;
}

inline CoeffBlock *progressive_block(ProgressiveJpeg &jpeg, unsigned comp, unsigned bx, unsigned by) {
    if (comp >= 4 || bx >= jpeg.block_width[comp] || by >= jpeg.block_height[comp]) return nullptr;
    const size_t idx = progressive_index(jpeg, comp, bx, by);
    if (idx >= jpeg.grid.size()) return nullptr;
    return &jpeg.grid[idx];
}

inline const CoeffBlock *progressive_block(const ProgressiveJpeg &jpeg, unsigned comp, unsigned bx, unsigned by) {
    if (comp >= 4 || bx >= jpeg.block_width[comp] || by >= jpeg.block_height[comp]) return nullptr;
    const size_t idx = progressive_index(jpeg, comp, bx, by);
    if (idx >= jpeg.grid.size()) return nullptr;
    return &jpeg.grid[idx];
}

inline bool mark_progressive_coverage(ProgressiveJpeg &jpeg, const Scan &scan) {
    for (const BlockRef &r : scan.refs) {
        if (r.comp >= 4 || r.bx >= jpeg.block_width[r.comp] || r.by >= jpeg.block_height[r.comp]) return false;
        jpeg.covered[progressive_index(jpeg, r.comp, r.bx, r.by)] = 1;
    }
    return true;
}

inline bool validate_progression_scan(const Scan &scan,
                                      std::array<std::array<int8_t, 64>, 4> &coef_bits) {
    for (const ScanComp &sc : scan.comps) {
        if (sc.comp < 0 || sc.comp >= 4) return false;
        for (unsigned coef = scan.ss; coef <= scan.se; ++coef) {
            int8_t &bits = coef_bits[(size_t)sc.comp][coef];
            const int expected = bits < 0 ? 0 : (int)bits;
            if ((int)scan.ah != expected) return false;
            bits = (int8_t)scan.al;
        }
    }
    return true;
}

inline bool parse_sof2(const uint8_t *p, const uint8_t *end, ProgressiveJpeg &jpeg, uint64_t max_grid_blocks) {
    if (end - p < 6) return false;
    if (p[0] != 8) return false;
    const int height = be16(p + 1);
    const int width = be16(p + 3);
    const unsigned count = p[5];
    if (!width || !height || !count || count > 4 || end - p != 6 + (ptrdiff_t)(3 * count)) return false;
    jpeg.width = width;
    jpeg.height = height;
    jpeg.components.clear();
    std::array<uint8_t, 256> ids{};
    for (unsigned i = 0; i < count; ++i) {
        const uint8_t *q = p + 6 + i * 3;
        const int id = q[0];
        const int h = q[1] >> 4;
        const int v = q[1] & 15;
        const int tq = q[2];
        if (!h || !v || h > 4 || v > 4 || h * v > 10 || tq > 3 || ids[(uint8_t)id]) return false;
        ids[(uint8_t)id] = 1;
        jpeg.components.push_back({id, h, v, tq});
    }
    return initialize_progressive_grid(jpeg, max_grid_blocks);
}

inline bool parse_sos_progressive_header(const uint8_t *p, const uint8_t *end, ProgressiveJpeg &jpeg,
                                         Scan &scan, uint32_t restart_interval,
                                         uint64_t entropy_bytes, uint64_t max_refs) {
    if (jpeg.components.empty() || end - p < 1) return false;
    const unsigned ns = p[0];
    if (!ns || ns > 4 || end - p != 1 + (ptrdiff_t)(2 * ns) + 3) return false;
    scan.comps.clear();
    std::array<uint8_t, 4> seen{};
    for (unsigned i = 0; i < ns; ++i) {
        const uint8_t id = p[1 + 2 * i];
        const uint8_t tt = p[2 + 2 * i];
        int comp = -1;
        for (size_t j = 0; j < jpeg.components.size(); ++j) {
            if (jpeg.components[j].id == id) {
                comp = (int)j;
                break;
            }
        }
        if (comp < 0 || seen[(size_t)comp] || (tt >> 4) > 3 || (tt & 15) > 3) return false;
        seen[(size_t)comp] = 1;
        scan.comps.push_back({comp, tt >> 4, tt & 15});
    }
    scan.ss = p[1 + 2 * ns];
    scan.se = p[2 + 2 * ns];
    const uint8_t ahal = p[3 + 2 * ns];
    scan.ah = (uint8_t)(ahal >> 4);
    scan.al = (uint8_t)(ahal & 15);
    scan.progressive = true;
    scan.blocks.clear();
    if (scan.ss == 0) {
        if (scan.se != 0) return false;
    } else {
        if (scan.ss > scan.se || scan.se > 63 || ns != 1) return false;
    }
    if (scan.ah != 0 && scan.al != scan.ah - 1) return false;
    if (scan.al > 13) return false;
    uint64_t scan_max_refs = max_refs;
    if (scan.ss == 0) scan_max_refs = std::min<uint64_t>(scan_max_refs, entropy_bytes * 8);
    return configure_scan(scan, jpeg, restart_interval, scan_max_refs);
}

inline bool progressive_scan_shape_valid(const Scan &scan) {
    if (!scan.progressive || scan.blocks_per_mcu == 0 || scan.refs.empty()) return false;
    if (scan.ss != 0 && scan.blocks_per_mcu != 1) return false;
    return true;
}

inline bool apply_ac_refinement_bit(EntropyReader &br, int16_t &coef, unsigned al) {
    const int bit = br.bit();
    if (bit < 0) return false;
    if (!bit) return true;
    const uint16_t p1 = (uint16_t)(1u << al);
    const uint16_t bits = (uint16_t)coef;
    if ((bits & p1) != 0) return true;
    const int32_t delta = (int32_t)p1;
    const int32_t next = coef >= 0 ? (int32_t)coef + delta : (int32_t)coef - delta;
    if (next < -32768 || next > 32767) return false;
    coef = (int16_t)next;
    return true;
}

inline bool decode_prog_dc_first_block(EntropyReader &br, const HuffTable &dc,
                                       int32_t &dc_pred, unsigned al, CoeffBlock &z) {
    const int ss = huff_decode(br, dc);
    if (ss < 0 || ss > 11) return false;
    int32_t diff = 0;
    if (!receive_extend(br, (unsigned)ss, diff)) return false;
    dc_pred += diff;
    const int64_t scaled = (int64_t)dc_pred << al;
    if (scaled < -32768 || scaled > 32767) return false;
    z[0] = (int16_t)scaled;
    return true;
}

inline bool decode_prog_dc_refine_block(EntropyReader &br, unsigned al, CoeffBlock &z) {
    const int bit = br.bit();
    if (bit < 0) return false;
    if (bit) {
        uint16_t u = (uint16_t)z[0];
        u = (uint16_t)(u | (uint16_t)(1u << al));
        z[0] = (int16_t)u;
    }
    return true;
}

inline bool decode_prog_ac_first_block(EntropyReader &br, const HuffTable &ac, const Scan &scan,
                                       uint32_t &eobrun, CoeffBlock &z) {
    if (eobrun) {
        --eobrun;
        return true;
    }
    unsigned k = scan.ss;
    bool last_action_value = false;
    while (k <= scan.se) {
        const int rsx = huff_decode(br, ac);
        if (rsx < 0) return false;
        const unsigned run = (unsigned)rsx >> 4;
        const unsigned size = (unsigned)rsx & 15;
        if (size) {
            if (size > 10) return false;
            k += run;
            if (k > scan.se) return false;
            int32_t val = 0;
            if (!receive_extend(br, size, val)) return false;
            const int64_t scaled = (int64_t)val << scan.al;
            if (scaled < -32768 || scaled > 32767) return false;
            z[k] = (int16_t)scaled;
            ++k;
            last_action_value = true;
        } else if (run == 15) {
            k += 16;
            last_action_value = false;
        } else {
            eobrun = 1u << run;
            if (run) {
                uint32_t extra = 0;
                if (!br.bits(run, extra)) return false;
                eobrun += extra;
            }
            --eobrun;
            return true;
        }
    }
    return last_action_value;
}

inline bool decode_prog_ac_refine_block(EntropyReader &br, const HuffTable &ac, const Scan &scan,
                                        uint32_t &eobrun, CoeffBlock &z) {
    unsigned k = scan.ss;
    const int32_t p1 = 1 << scan.al;
    if (!eobrun) {
        while (k <= scan.se) {
            const int rsx = huff_decode(br, ac);
            if (rsx < 0) return false;
            int run = rsx >> 4;
            const unsigned size = (unsigned)rsx & 15;
            int32_t new_value = 0;
            if (size) {
                if (size != 1) return false;
                const int bit = br.bit();
                if (bit < 0) return false;
                new_value = bit ? p1 : -p1;
            } else if (run != 15) {
                eobrun = 1u << (unsigned)run;
                if (run) {
                    uint32_t extra = 0;
                    if (!br.bits((unsigned)run, extra)) return false;
                    eobrun += extra;
                }
                break;
            }

            bool found_target = false;
            while (k <= scan.se) {
                if (z[k] != 0) {
                    if (!apply_ac_refinement_bit(br, z[k], scan.al)) return false;
                } else {
                    --run;
                    if (run < 0) {
                        found_target = true;
                        break;
                    }
                }
                ++k;
            }
            if (!found_target) return false;
            if (size) {
                if (z[k] != 0) return false;
                z[k] = (int16_t)new_value;
            }
            ++k;
        }
    }
    if (eobrun) {
        for (; k <= scan.se; ++k) {
            if (z[k] != 0 && !apply_ac_refinement_bit(br, z[k], scan.al)) return false;
        }
        --eobrun;
    }
    return true;
}

inline bool decode_progressive_scan_entropy(const uint8_t *d, size_t n, size_t &pos,
                                            Scan &scan, ProgressiveJpeg &jpeg) {
    if (!progressive_scan_shape_valid(scan)) return false;
    EntropyReader br;
    br.d = d;
    br.n = n;
    br.pos = pos;
    size_t bi = 0;
    uint64_t done_mcus = 0;
    for (uint64_t interval = 0; interval < scan.intervals; ++interval) {
        std::array<int32_t, 4> dc_pred{};
        uint32_t eobrun = 0;
        const uint64_t left = scan.mcus - done_mcus;
        const uint64_t amount = scan.restart_interval ? std::min<uint64_t>(scan.restart_interval, left) : left;
        for (uint64_t m = 0; m < amount; ++m) {
            for (uint32_t j = 0; j < scan.blocks_per_mcu; ++j) {
                if (bi >= scan.refs.size()) return false;
                const BlockRef &ref = scan.refs[bi++];
                CoeffBlock *z = progressive_block(jpeg, ref.comp, ref.bx, ref.by);
                if (!z) return false;
                if (scan.ss == 0) {
                    if (scan.ah == 0) {
                        const int td = scan.td_of[ref.comp];
                        if (td < 0 || !decode_prog_dc_first_block(br, scan.dc_tables[(size_t)td],
                                                                  dc_pred[ref.comp], scan.al, *z)) return false;
                    } else {
                        if (!decode_prog_dc_refine_block(br, scan.al, *z)) return false;
                    }
                } else {
                    const int ta = scan.ta_of[ref.comp];
                    if (ta < 0) return false;
                    if (scan.ah == 0) {
                        if (!decode_prog_ac_first_block(br, scan.ac_tables[(size_t)ta], scan, eobrun, *z)) return false;
                    } else {
                        if (!decode_prog_ac_refine_block(br, scan.ac_tables[(size_t)ta], scan, eobrun, *z)) return false;
                    }
                }
            }
            ++done_mcus;
        }
        uint8_t bits = 0;
        const uint8_t width = br.capture_pad(bits);
        if (interval >= scan.pad_width.size() || interval >= scan.pad_bits.size()) return false;
        scan.pad_width[(size_t)interval] = width;
        scan.pad_bits[(size_t)interval] = bits;
        if (interval + 1 < scan.intervals && !br.consume_restart((unsigned)interval)) return false;
    }
    if (done_mcus != scan.mcus || bi != scan.refs.size()) return false;
    pos = br.pos;
    scan.entropy_end = br.pos;
    return true;
}

inline bool emit_progressive_eobrun(EntropyWriter &w, const HuffTable &ac, uint32_t &eobrun,
                                    std::vector<uint8_t> &correction_bits) {
    if (!eobrun) return true;
    if (eobrun > 0x7fff) return false;
    const unsigned nbits = bit_length32(eobrun) - 1;
    if (nbits > 14) return false;
    bool ok = true;
    huff_encode_bits(w, ac, nbits << 4, ok);
    if (!ok) return false;
    if (nbits) w.bits(eobrun, nbits);
    eobrun = 0;
    for (uint8_t bit : correction_bits) w.bit(bit != 0);
    correction_bits.clear();
    return true;
}

inline bool encode_prog_dc_first_block(EntropyWriter &w, const HuffTable &dc, int32_t &dc_pred,
                                       unsigned al, const CoeffBlock &z) {
    const int32_t scaled = z[0] >> al;
    const int32_t diff = scaled - dc_pred;
    dc_pred = scaled;
    const unsigned cat = magnitude_category(diff);
    if (cat > 11) return false;
    bool ok = true;
    huff_encode_bits(w, dc, cat, ok);
    if (!ok) return false;
    if (cat) {
        const uint32_t mag = diff < 0 ? (uint32_t)(diff + ((1u << cat) - 1u)) : (uint32_t)diff;
        w.bits(mag, cat);
    }
    return true;
}

inline bool encode_prog_ac_first_block(EntropyWriter &w, const HuffTable &ac, const Scan &scan,
                                       uint32_t &eobrun, std::vector<uint8_t> &correction_bits,
                                       const CoeffBlock &z) {
    std::array<int32_t, 64> transformed{};
    int last_nonzero = -1;
    for (unsigned k = scan.ss; k <= scan.se; ++k) {
        const int32_t coef = z[k];
        const uint32_t mag = ((uint32_t)std::abs(coef)) >> scan.al;
        if (mag) {
            transformed[k] = coef < 0 ? -(int32_t)mag : (int32_t)mag;
            last_nonzero = (int)k;
        }
    }
    if (last_nonzero >= 0 && !emit_progressive_eobrun(w, ac, eobrun, correction_bits)) return false;
    unsigned run = 0;
    for (unsigned k = scan.ss; k <= scan.se; ++k) {
        const int32_t val = transformed[k];
        if (!val) {
            ++run;
            continue;
        }
        bool ok = true;
        while (run >= 16) {
            huff_encode_bits(w, ac, 0xf0, ok);
            if (!ok) return false;
            run -= 16;
        }
        const uint32_t mag = (uint32_t)std::abs(val);
        const unsigned cat = bit_length32(mag);
        if (!cat || cat > 10) return false;
        huff_encode_bits(w, ac, (run << 4) | cat, ok);
        if (!ok) return false;
        const uint32_t encoded = val < 0 ? (uint32_t)(val + ((1 << cat) - 1)) : (uint32_t)val;
        w.bits(encoded, cat);
        run = 0;
    }
    if (last_nonzero < (int)scan.se) {
        ++eobrun;
        if (eobrun == 0x7fff && !emit_progressive_eobrun(w, ac, eobrun, correction_bits)) return false;
    }
    return true;
}

inline void emit_pending_correction_bits(EntropyWriter &w, std::vector<uint8_t> &correction_bits) {
    for (uint8_t bit : correction_bits) w.bit(bit != 0);
    correction_bits.clear();
}

inline bool encode_prog_ac_refine_block(EntropyWriter &w, const HuffTable &ac, const Scan &scan,
                                        uint32_t &eobrun, std::vector<uint8_t> &eob_correction_bits,
                                        const CoeffBlock &z) {
    // Direct port of libjpeg's jcphuff.c AC-refinement packing order.  The
    // compacted magnitude/sign arrays matter because ZRL suppression and the
    // correction-bit buffer are defined in terms of the last newly-nonzero
    // coefficient, not in terms of the final coefficient in the band.
    const unsigned sl = scan.se - scan.ss + 1;
    uint32_t mags[64]{};
    uint8_t nonzero[64]{};
    unsigned eob_pos = 0;
    for (unsigned i = 0; i < sl; ++i) {
        const int32_t coef = z[scan.ss + i];
        const uint32_t mag = ((uint32_t)std::abs(coef)) >> scan.al;
        mags[i] = mag;
        nonzero[i] = mag != 0;
        if (mag == 1) eob_pos = i;
    }

    unsigned run = 0;
    unsigned pos = 0;
    std::vector<uint8_t> current_corrections;
    current_corrections.reserve(64);
    while (pos < sl) {
        unsigned zeros = 0;
        while (pos < sl && !nonzero[pos]) {
            ++zeros;
            ++pos;
        }
        if (pos >= sl) {
            pos -= zeros; // cabsvalue remains after the last nonzero coefficient
            break;
        }
        run += zeros;
        const unsigned coef_pos = pos;
        while (run > 15 && coef_pos <= eob_pos) {
            if (!emit_progressive_eobrun(w, ac, eobrun, eob_correction_bits)) return false;
            bool ok = true;
            huff_encode_bits(w, ac, 0xf0, ok);
            if (!ok) return false;
            emit_pending_correction_bits(w, current_corrections);
            run -= 16;
        }

        const uint32_t mag = mags[pos++];
        if (mag > 1) {
            current_corrections.push_back((uint8_t)(mag & 1u));
            continue;
        }

        if (!emit_progressive_eobrun(w, ac, eobrun, eob_correction_bits)) return false;
        bool ok = true;
        huff_encode_bits(w, ac, (run << 4) | 1u, ok);
        if (!ok) return false;
        w.bit(z[scan.ss + coef_pos] >= 0);
        emit_pending_correction_bits(w, current_corrections);
        run = 0;
    }

    // libjpeg uses a bitwise OR here.  In reachable non-overlapping cases it
    // is the same as addition, but keeping the exact operation also preserves
    // its behavior for unusual handcrafted coefficient grids.
    run |= (sl - pos);
    if (run || !current_corrections.empty()) {
        ++eobrun;
        eob_correction_bits.insert(eob_correction_bits.end(),
                                   current_corrections.begin(), current_corrections.end());
        if ((eobrun == 0x7fff || eob_correction_bits.size() > 937) &&
            !emit_progressive_eobrun(w, ac, eobrun, eob_correction_bits)) return false;
    }
    return true;
}

inline bool encode_progressive_scan_entropy(const Scan &scan, const ProgressiveJpeg &jpeg,
                                            std::vector<uint8_t> &out) {
    if (!progressive_scan_shape_valid(scan)) return false;
    EntropyWriter w;
    w.out.reserve((size_t)std::min<uint64_t>(scan.refs.size() * 8u + 64u, (uint64_t)SIZE_MAX));
    size_t bi = 0;
    uint64_t done_mcus = 0;
    for (uint64_t interval = 0; interval < scan.intervals; ++interval) {
        std::array<int32_t, 4> dc_pred{};
        uint32_t eobrun = 0;
        std::vector<uint8_t> correction_bits;
        correction_bits.reserve(1024);
        const uint64_t left = scan.mcus - done_mcus;
        const uint64_t amount = scan.restart_interval ? std::min<uint64_t>(scan.restart_interval, left) : left;
        for (uint64_t m = 0; m < amount; ++m) {
            for (uint32_t j = 0; j < scan.blocks_per_mcu; ++j) {
                if (bi >= scan.refs.size()) return false;
                const BlockRef &ref = scan.refs[bi++];
                const CoeffBlock *z = progressive_block(jpeg, ref.comp, ref.bx, ref.by);
                if (!z) return false;
                if (scan.ss == 0) {
                    if (scan.ah == 0) {
                        const int td = scan.td_of[ref.comp];
                        if (td < 0 || !encode_prog_dc_first_block(w, scan.dc_tables[(size_t)td],
                                                                  dc_pred[ref.comp], scan.al, *z)) return false;
                    } else {
                        const uint16_t bit = (uint16_t)((uint16_t)(*z)[0] >> scan.al) & 1u;
                        w.bit(bit != 0);
                    }
                } else {
                    const int ta = scan.ta_of[ref.comp];
                    if (ta < 0) return false;
                    if (scan.ah == 0) {
                        if (!encode_prog_ac_first_block(w, scan.ac_tables[(size_t)ta], scan,
                                                        eobrun, correction_bits, *z)) return false;
                    } else {
                        if (!encode_prog_ac_refine_block(w, scan.ac_tables[(size_t)ta], scan,
                                                         eobrun, correction_bits, *z)) return false;
                    }
                }
            }
            ++done_mcus;
        }
        if (scan.ss != 0 && !emit_progressive_eobrun(w, scan.ac_tables[(size_t)scan.comps[0].ta],
                                                     eobrun, correction_bits)) return false;
        if (scan.ss != 0 && (!correction_bits.empty() || eobrun != 0)) return false;
        if (interval >= scan.pad_width.size() || interval >= scan.pad_bits.size()) return false;
        w.pad(scan.pad_width[(size_t)interval], scan.pad_bits[(size_t)interval]);
        if (w.nbits != 0) return false;
        if (interval + 1 < scan.intervals && !w.marker((uint8_t)(0xd0 + (interval & 7)))) return false;
    }
    if (done_mcus != scan.mcus || bi != scan.refs.size()) return false;
    out = std::move(w.out);
    return true;
}

inline bool parse_progressive_original(const uint8_t *d, size_t n, ProgressiveJpeg &jpeg) {
    if (n < 4 || d[0] != 0xff || d[1] != 0xd8) return false;
    size_t pos = 2;
    std::array<HuffTable, 4> tables[2];
    uint32_t restart_interval = 0;
    bool have_sof = false;
    bool have_eoi = false;
    std::array<std::array<int8_t, 64>, 4> coef_bits{};
    for (auto &component_bits : coef_bits) component_bits.fill(-1);

    while (pos < n) {
        uint8_t marker = 0;
        if (!next_marker(d, n, pos, marker)) return false;
        if (marker == 0xd9) {
            jpeg.consumed = pos;
            have_eoi = true;
            break;
        }
        if (marker == 0xd8) return false;
        if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (pos + 2 > n) return false;
        const uint32_t seglen = be16(d + pos);
        if (seglen < 2 || pos + seglen > n) return false;
        const uint8_t *sp = d + pos + 2;
        const uint8_t *se = d + pos + seglen;
        if (marker == 0xc2) {
            if (have_sof || !parse_sof2(sp, se, jpeg, compressed_input_block_budget(n))) return false;
            have_sof = true;
        } else if ((marker >= 0xc1 && marker <= 0xcf && marker != 0xc2 && marker != 0xc4 &&
                    marker != 0xc8 && marker != 0xcc)) {
            return false;
        } else if (marker == 0xc4) {
            if (!parse_dht(sp, se, tables)) return false;
        } else if (marker == 0xdd) {
            if (seglen != 4) return false;
            restart_interval = be16(sp);
        } else if (marker == 0xda) {
            if (!have_sof) return false;
            Scan scan;
            const size_t entropy_start = pos + seglen;
            const uint64_t entropy_budget = (uint64_t)entropy_bytes_before_marker(d, n, entropy_start);
            if (!parse_sos_progressive_header(sp, se, jpeg, scan, restart_interval,
                                               entropy_budget, compressed_input_block_budget(n))) return false;
            if (!validate_progression_scan(scan, coef_bits)) return false;
            scan.dc_tables = tables[0];
            scan.ac_tables = tables[1];
            for (const ScanComp &sc : scan.comps) {
                if (scan.ss == 0) {
                    if (scan.ah == 0 && !scan.dc_tables[(size_t)sc.td].valid) return false;
                } else if (!scan.ac_tables[(size_t)sc.ta].valid) return false;
            }
            if (!mark_progressive_coverage(jpeg, scan)) return false;
            size_t ep = pos + seglen;
            scan.entropy_start = ep;
            if (!decode_progressive_scan_entropy(d, n, ep, scan, jpeg)) return false;
            jpeg.entropy_bytes += scan.entropy_end - scan.entropy_start;
            jpeg.scans.push_back(std::move(scan));
            pos = ep;
            continue;
        }
        pos += seglen;
    }
    if (!have_eoi || jpeg.scans.empty()) return false;

    // The final coefficient grid fully determines a conforming encoder's
    // scan bytes.  Reject any stream whose legal but implementation-specific
    // EOBRUN packing cannot be reproduced exactly.
    for (const Scan &scan : jpeg.scans) {
        std::vector<uint8_t> verification;
        if (!encode_progressive_scan_entropy(scan, jpeg, verification)) return false;
        const size_t elen = scan.entropy_end - scan.entropy_start;
        if (verification.size() != elen ||
            (elen && std::memcmp(verification.data(), d + scan.entropy_start, elen) != 0)) return false;
    }
    return true;
}

inline bool parse_progressive_skeleton(const uint8_t *d, size_t n, const std::vector<size_t> &insert_positions,
                                       ProgressiveJpeg &jpeg, uint64_t max_grid_blocks) {
    if (n < 4 || d[0] != 0xff || d[1] != 0xd8 || insert_positions.empty()) return false;
    size_t pos = 2;
    size_t scan_index = 0;
    std::array<HuffTable, 4> tables[2];
    uint32_t restart_interval = 0;
    bool have_sof = false;
    bool have_eoi = false;
    std::array<std::array<int8_t, 64>, 4> coef_bits{};
    for (auto &component_bits : coef_bits) component_bits.fill(-1);

    while (pos < n) {
        uint8_t marker = 0;
        if (!next_marker(d, n, pos, marker)) return false;
        if (marker == 0xd9) {
            have_eoi = true;
            if (pos != n) return false;
            break;
        }
        if (marker == 0xd8) return false;
        if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (pos + 2 > n) return false;
        const uint32_t seglen = be16(d + pos);
        if (seglen < 2 || pos + seglen > n) return false;
        const uint8_t *sp = d + pos + 2;
        const uint8_t *se = d + pos + seglen;
        if (marker == 0xc2) {
            if (have_sof || !parse_sof2(sp, se, jpeg, max_grid_blocks)) return false;
            have_sof = true;
        } else if ((marker >= 0xc1 && marker <= 0xcf && marker != 0xc2 && marker != 0xc4 &&
                    marker != 0xc8 && marker != 0xcc)) {
            return false;
        } else if (marker == 0xc4) {
            if (!parse_dht(sp, se, tables)) return false;
        } else if (marker == 0xdd) {
            if (seglen != 4) return false;
            restart_interval = be16(sp);
        } else if (marker == 0xda) {
            if (!have_sof || scan_index >= insert_positions.size()) return false;
            Scan scan;
            if (!parse_sos_progressive_header(sp, se, jpeg, scan, restart_interval, max_grid_blocks, max_grid_blocks)) return false;
            if (!validate_progression_scan(scan, coef_bits)) return false;
            if (pos + seglen != insert_positions[scan_index]) return false;
            scan.skeleton_pos = insert_positions[scan_index];
            scan.dc_tables = tables[0];
            scan.ac_tables = tables[1];
            for (const ScanComp &sc : scan.comps) {
                if (scan.ss == 0) {
                    if (scan.ah == 0 && !scan.dc_tables[(size_t)sc.td].valid) return false;
                } else if (!scan.ac_tables[(size_t)sc.ta].valid) return false;
            }
            if (!mark_progressive_coverage(jpeg, scan)) return false;
            jpeg.scans.push_back(std::move(scan));
            ++scan_index;
        }
        pos += seglen;
    }
    return have_eoi && scan_index == insert_positions.size() && !jpeg.scans.empty();
}

// ---------------------------------------------------------------------------
// Adaptive binary arithmetic coder (Witten-Neal-Cleary integer form).

class ArithEncoder {
public:
    std::vector<uint8_t> out;

    void encode_bit(uint16_t prob1, bool bit) {
        uint32_t split = (uint32_t)(((uint64_t)range_ * (uint64_t)(65536u - prob1)) >> 16);
        if (!split) split = 1;
        if (split >= range_) split = range_ - 1;
        if (bit) {
            low_ += split;
            range_ -= split;
        } else {
            range_ = split;
        }
        while (range_ < (1u << 24)) {
            range_ <<= 8;
            shift_low();
        }
    }

    void finish() {
        for (unsigned i = 0; i < 5; ++i) shift_low();
    }

private:
    static constexpr uint32_t TOP = 1u << 24;
    uint64_t low_ = 0;
    uint32_t range_ = 0xffffffffu;
    uint8_t cache_ = 0;
    uint64_t cache_size_ = 1;

    void shift_low() {
        if ((uint32_t)low_ < 0xff000000u || (uint32_t)(low_ >> 32) != 0) {
            uint8_t temp = cache_;
            do {
                out.push_back((uint8_t)(temp + (uint8_t)(low_ >> 32)));
                temp = 0xff;
            } while (--cache_size_ != 0);
            cache_ = (uint8_t)(low_ >> 24);
        }
        ++cache_size_;
        low_ = (uint64_t)((uint32_t)low_ << 8);
    }
};

class ArithDecoder {
public:
    ArithDecoder(const uint8_t *data, size_t size) : data_(data), size_(size) {
        for (unsigned i = 0; i < 5; ++i) code_ = (code_ << 8) | input_byte();
    }

    bool eof_error() const { return eof_error_; }
    size_t pos() const { return pos_; }

    bool decode_bit(uint16_t prob1) {
        uint32_t split = (uint32_t)(((uint64_t)range_ * (uint64_t)(65536u - prob1)) >> 16);
        if (!split) split = 1;
        if (split >= range_) split = range_ - 1;
        bool bit;
        if (code_ < split) {
            bit = false;
            range_ = split;
        } else {
            bit = true;
            code_ -= split;
            range_ -= split;
        }
        while (range_ < (1u << 24)) {
            range_ <<= 8;
            code_ = (code_ << 8) | input_byte();
        }
        return bit;
    }

private:
    const uint8_t *data_ = nullptr;
    size_t size_ = 0;
    size_t pos_ = 0;
    bool eof_error_ = false;
    uint32_t range_ = 0xffffffffu;
    uint32_t code_ = 0;

    uint8_t input_byte() {
        if (pos_ >= size_) {
            eof_error_ = true;
            return 0;
        }
        return data_[pos_++];
    }
};

inline void adapt_prob(uint16_t &p, bool bit, unsigned shift) {
    if (bit) p = (uint16_t)(p + ((65535u - p) >> shift));
    else p = (uint16_t)(p - (p >> shift));
    if (p < 1) p = 1;
    if (p > 65534) p = 65534;
}

class BypassEncoder {
public:
    std::vector<uint8_t> out;

    void bit(bool b) {
        cur_ = (uint8_t)((cur_ << 1) | (b ? 1 : 0));
        if (++nbits_ == 8) {
            out.push_back(cur_);
            cur_ = 0;
            nbits_ = 0;
        }
    }

    void finish() {
        if (nbits_) {
            cur_ <<= (8 - nbits_);
            out.push_back(cur_);
            cur_ = 0;
            nbits_ = 0;
        }
    }

private:
    uint8_t cur_ = 0;
    unsigned nbits_ = 0;
};

class BypassDecoder {
public:
    BypassDecoder(const uint8_t *data, size_t size) : data_(data), size_(size) {}

    bool bit() {
        if (bitpos_ >= size_ * 8) {
            eof_error_ = true;
            return false;
        }
        const bool b = ((data_[bitpos_ >> 3] >> (7 - (bitpos_ & 7))) & 1) != 0;
        ++bitpos_;
        return b;
    }

    bool eof_error() const { return eof_error_; }

private:
    bool eof_error_ = false;
    const uint8_t *data_ = nullptr;
    size_t size_ = 0;
    size_t bitpos_ = 0;
};

struct EncodeIo {
    static constexpr bool encoding = true;
    ArithEncoder &a;
    BypassEncoder &b;
    EncodeIo(ArithEncoder &enc, BypassEncoder &bits) : a(enc), b(bits) {}
    void bit(uint16_t &p, bool v, unsigned shift) {
        a.encode_bit(p, v);
        adapt_prob(p, v, shift);
    }
    void bypass(bool v) { b.bit(v); }
};

struct DecodeIo {
    static constexpr bool encoding = false;
    ArithDecoder &a;
    BypassDecoder &b;
    DecodeIo(ArithDecoder &dec, BypassDecoder &bits) : a(dec), b(bits) {}
    bool bit(uint16_t &p, unsigned shift) {
        const bool v = a.decode_bit(p);
        adapt_prob(p, v, shift);
        return v;
    }
    bool bypass() { return b.bit(); }
};

template <typename IO>
inline void io_bit(IO &io, uint16_t &ctx, bool &bit, unsigned shift) {
    if constexpr (IO::encoding) io.bit(ctx, bit, shift);
    else bit = io.bit(ctx, shift);
}

template <typename IO>
inline void io_bypass(IO &io, bool &bit) {
    if constexpr (IO::encoding) io.bypass(bit);
    else bit = io.bypass();
}

template <typename IO>
inline void io_fixed_model_bits(IO &io, uint16_t *contexts, unsigned nbits, uint32_t &value, unsigned shift) {
    uint32_t decoded = 0;
    for (unsigned pos = nbits; pos-- > 0;) {
        bool bit = IO::encoding && ((value >> pos) & 1u) != 0;
        io_bit(io, contexts[pos], bit, shift);
        if constexpr (!IO::encoding) {
            if (bit) decoded |= 1u << pos;
        }
    }
    if constexpr (!IO::encoding) value = decoded;
}

template <typename IO>
inline void io_bypass_bits(IO &io, unsigned nbits, uint32_t &value) {
    uint32_t decoded = 0;
    for (unsigned pos = nbits; pos-- > 0;) {
        bool bit = IO::encoding && ((value >> pos) & 1u) != 0;
        io_bypass(io, bit);
        if constexpr (!IO::encoding) {
            if (bit) decoded |= 1u << pos;
        }
    }
    if constexpr (!IO::encoding) value = decoded;
}

struct CoefficientModel {
    std::array<uint16_t, 3> pad_width;
    std::array<uint16_t, 8> pad_bit;
    std::array<uint16_t, 4 * 8 * 4> dc_zero;
    std::array<uint16_t, 4 * 8> dc_sign;
    std::array<uint16_t, 4 * 8 * 5> dc_cat;
    std::array<uint16_t, 4 * 4 * 8 * 6> eob;
    std::array<uint16_t, 4 * 64 * 2 * 2 * 2 * 4> nz;
    std::array<uint16_t, 4 * 4 * 4 * 4> ac_cat;
    std::array<uint16_t, 4 * 4 * 2 * 2> ac_sign;

    CoefficientModel() {
        pad_width.fill(32768);
        pad_bit.fill(32768);
        dc_zero.fill(32768);
        dc_sign.fill(32768);
        dc_cat.fill(32768);
        eob.fill(32768);
        nz.fill(32768);
        ac_cat.fill(32768);
        ac_sign.fill(32768);
    }
};

inline unsigned gradient_bin(uint32_t x) {
    if (x == 0) return 0;
    if (x == 1) return 1;
    if (x <= 3) return 2;
    if (x <= 7) return 3;
    if (x <= 15) return 4;
    if (x <= 31) return 5;
    if (x <= 63) return 6;
    return 7;
}

inline unsigned small_bin(uint32_t x) {
    if (x == 0) return 0;
    if (x == 1) return 1;
    if (x <= 3) return 2;
    return 3;
}

inline unsigned ac_band(unsigned k) {
    if (k <= 5) return 0;
    if (k <= 15) return 1;
    if (k <= 31) return 2;
    return 3;
}

inline unsigned block_eob(const CoeffBlock &b) {
    unsigned e = 0;
    for (unsigned i = 1; i < 64; ++i) if (b[i]) e = i;
    return e;
}

inline size_t dc_zero_index(unsigned comp, unsigned gb, unsigned avail) {
    return ((size_t)comp * 8 + gb) * 4 + avail;
}
inline size_t dc_sign_index(unsigned comp, unsigned gb) { return (size_t)comp * 8 + gb; }
inline size_t dc_cat_index(unsigned comp, unsigned gb, unsigned bit) {
    return ((size_t)comp * 8 + gb) * 5 + bit;
}
inline size_t eob_index(unsigned comp, unsigned avail, unsigned eb, unsigned bit) {
    return (((size_t)comp * 4 + avail) * 8 + eb) * 6 + bit;
}
inline size_t nz_index(unsigned comp, unsigned k, bool left, bool above, bool prev, unsigned nb) {
    return ((((((size_t)comp * 64 + k) * 2 + (left ? 1u : 0u)) * 2 + (above ? 1u : 0u)) * 2 +
             (prev ? 1u : 0u)) * 4 + nb);
}
inline size_t ac_cat_index(unsigned comp, unsigned band, unsigned nb, unsigned bit) {
    return (((size_t)comp * 4 + band) * 4 + nb) * 4 + bit;
}
inline size_t ac_sign_index(unsigned comp, unsigned band, bool haspred, bool psign) {
    return (((size_t)comp * 4 + band) * 2 + (haspred ? 1u : 0u)) * 2 + (psign ? 1u : 0u);
}

// Zigzag index to coefficient row/column, used only for causal sign contexts.
static constexpr std::array<uint8_t, 64> ZZ_ROW = {
    0, 0, 1, 2, 1, 0, 0, 1, 2, 3, 4, 3, 2, 1, 0, 0,
    1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3,
    4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4, 5, 6,
    7, 7, 6, 5, 4, 3, 4, 5, 6, 7, 7, 6, 5, 6, 7, 7
};
static constexpr std::array<uint8_t, 64> ZZ_COL = {
    0, 1, 0, 0, 1, 2, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5,
    4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4,
    3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3,
    2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 5, 6, 7, 7, 6, 7
};

struct Neighbors {
    const CoeffBlock *left = nullptr;
    const CoeffBlock *above = nullptr;
    const CoeffBlock *diag = nullptr;
};

inline int32_t dc_prediction(const Neighbors &nb) {
    const bool l = nb.left != nullptr;
    const bool a = nb.above != nullptr;
    if (l && a && nb.diag) return (int32_t)(*nb.left)[0] + (int32_t)(*nb.above)[0] - (int32_t)(*nb.diag)[0];
    if (l) return (*nb.left)[0];
    if (a) return (*nb.above)[0];
    return 0;
}

template <typename IO>
inline bool code_block(IO &io, CoefficientModel &model, const BlockRef &ref, CoeffBlock &z,
                       const Neighbors &nb) {
    if constexpr (!IO::encoding) z.fill(0);
    const unsigned comp = ref.comp;
    if (comp >= 4) return false;
    const bool has_left = nb.left != nullptr;
    const bool has_above = nb.above != nullptr;
    const unsigned avail = (has_left ? 1u : 0u) | (has_above ? 2u : 0u);
    uint32_t grad = 0;
    if (has_left && has_above) {
        grad = (uint32_t)std::abs((int32_t)(*nb.left)[0] - (int32_t)(*nb.above)[0]);
    } else if (has_left && nb.diag) {
        grad = (uint32_t)std::abs((int32_t)(*nb.left)[0] - (int32_t)(*nb.diag)[0]);
    } else if (has_above && nb.diag) {
        grad = (uint32_t)std::abs((int32_t)(*nb.above)[0] - (int32_t)(*nb.diag)[0]);
    }
    const unsigned gb = gradient_bin(grad);
    const int32_t pred = dc_prediction(nb);

    int32_t diff = 0;
    if constexpr (IO::encoding) diff = (int32_t)z[0] - pred;
    bool dc_is_zero = IO::encoding ? diff == 0 : false;
    io_bit(io, model.dc_zero[dc_zero_index(comp, gb, avail)], dc_is_zero, 5);
    if (!dc_is_zero) {
        bool neg = false;
        uint32_t mag = 0;
        if constexpr (IO::encoding) {
            neg = diff < 0;
            mag = neg ? (uint32_t)(-(int64_t)diff) : (uint32_t)diff;
        }
        const unsigned cat = IO::encoding ? bit_length32(mag) : 0;
        if constexpr (IO::encoding) {
            if (!cat || cat > 24) return false;
        }
        uint32_t catm1 = IO::encoding ? cat - 1 : 0;
        // Contexts for a fixed component/gradient are laid out at five-bit strides.
        io_fixed_model_bits(io, &model.dc_cat[dc_cat_index(comp, gb, 0)], 5, catm1, 5);
        const unsigned catd = catm1 + 1;
        uint32_t low = IO::encoding ? (mag - (1u << (catd - 1))) : 0;
        if (catd > 1) io_bypass_bits(io, catd - 1, low);
        if constexpr (!IO::encoding) mag = (1u << (catd - 1)) + low;
        io_bit(io, model.dc_sign[dc_sign_index(comp, gb)], neg, 5);
        if constexpr (!IO::encoding) diff = neg ? -(int32_t)mag : (int32_t)mag;
    }
    if constexpr (!IO::encoding) {
        const int32_t dc = pred + diff;
        if (dc < -32768 || dc > 32767) return false;
        z[0] = (int16_t)dc;
    }

    unsigned left_eob = has_left ? block_eob(*nb.left) : 0;
    unsigned above_eob = has_above ? block_eob(*nb.above) : 0;
    const unsigned neob = std::max(left_eob, above_eob);
    const unsigned eb = gradient_bin(neob);
    unsigned eob = IO::encoding ? block_eob(z) : 0;
    uint32_t eobv = eob;
    io_fixed_model_bits(io, &model.eob[eob_index(comp, avail, eb, 0)], 6, eobv, 5);
    if constexpr (!IO::encoding) {
        if (eobv > 63) return false;
        eob = eobv;
    } else {
        if (eobv != eob) return false;
    }

    unsigned nz_so_far = 0;
    bool prev_nz = false;
    for (unsigned k = 1; k <= eob; ++k) {
        bool nz = true;
        if (k < eob) {
            nz = IO::encoding ? z[k] != 0 : false;
            const bool ln = has_left && (*nb.left)[k] != 0;
            const bool an = has_above && (*nb.above)[k] != 0;
            const unsigned nbin = small_bin(nz_so_far);
            io_bit(io, model.nz[nz_index(comp, k, ln, an, prev_nz, nbin)], nz, 5);
        }
        if constexpr (IO::encoding) {
            if (k == eob && !z[k]) return false;
            if (!nz && z[k]) return false;
        }
        if (nz) {
            int32_t value = IO::encoding ? z[k] : 0;
            uint32_t leftmag = 0, abovemag = 0;
            if (has_left) leftmag = (uint32_t)std::abs((int32_t)(*nb.left)[k]);
            if (has_above) abovemag = (uint32_t)std::abs((int32_t)(*nb.above)[k]);
            const unsigned nmagbin = small_bin(std::max(leftmag, abovemag));

            bool negative = false;
            uint32_t mag = 0;
            if constexpr (IO::encoding) {
                negative = value < 0;
                mag = negative ? (uint32_t)(-(int64_t)value) : (uint32_t)value;
                if (!mag || mag > 32768) return false;
            }
            const unsigned cat = IO::encoding ? bit_length32(mag) : 0;
            uint32_t catm1 = IO::encoding ? cat - 1 : 0;
            if constexpr (IO::encoding) {
                if (!cat || cat > 16) return false;
            }
            const unsigned band = ac_band(k);
            io_fixed_model_bits(io, &model.ac_cat[ac_cat_index(comp, band, nmagbin, 0)], 4, catm1, 5);
            const unsigned catv = catm1 + 1;
            uint32_t low = IO::encoding ? (mag - (1u << (catv - 1))) : 0;
            if (catv > 1) io_bypass_bits(io, catv - 1, low);
            if constexpr (!IO::encoding) mag = (1u << (catv - 1)) + low;

            const CoeffBlock *primary = nullptr;
            const CoeffBlock *secondary = nullptr;
            if (ZZ_COL[k] >= ZZ_ROW[k]) {
                primary = nb.left;
                secondary = nb.above;
            } else {
                primary = nb.above;
                secondary = nb.left;
            }
            bool haspred = false;
            bool predsign = false;
            if (primary && (*primary)[k]) {
                haspred = true;
                predsign = (*primary)[k] < 0;
            } else if (secondary && (*secondary)[k]) {
                haspred = true;
                predsign = (*secondary)[k] < 0;
            }
            bool xsign = IO::encoding ? (negative != predsign) : false;
            io_bit(io, model.ac_sign[ac_sign_index(comp, band, haspred, predsign)], xsign, 5);
            if constexpr (!IO::encoding) {
                negative = xsign != predsign;
                value = negative ? -(int32_t)mag : (int32_t)mag;
                if (value < -32768 || value > 32767) return false;
                z[k] = (int16_t)value;
            }
            prev_nz = true;
            ++nz_so_far;
        } else {
            if constexpr (!IO::encoding) z[k] = 0;
            prev_nz = false;
        }
    }
    return true;
}

template <typename IO>
inline bool code_pads(IO &io, CoefficientModel &model, Scan &scan) {
    for (size_t i = 0; i < scan.pad_width.size(); ++i) {
        uint32_t width = scan.pad_width[i];
        io_fixed_model_bits(io, model.pad_width.data(), 3, width, 5);
        if (width > 7) return false;
        uint32_t bits = scan.pad_bits[i];
        uint32_t decoded = 0;
        for (unsigned pos = width; pos-- > 0;) {
            bool bit = IO::encoding && ((bits >> pos) & 1u) != 0;
            io_bit(io, model.pad_bit[pos], bit, 6);
            if constexpr (!IO::encoding) {
                if (bit) decoded |= 1u << pos;
            }
        }
        if constexpr (!IO::encoding) {
            scan.pad_width[i] = (uint8_t)width;
            scan.pad_bits[i] = (uint8_t)decoded;
        }
    }
    return true;
}

template <typename IO>
inline bool code_image(IO &io, ParsedJpeg &jpeg) {
    CoefficientModel model;
    std::array<uint32_t, 4> width{};
    std::array<uint32_t, 4> height{};
    for (const Scan &scan : jpeg.scans) {
        for (const BlockRef &ref : scan.refs) {
            if (ref.comp >= 4) return false;
            width[ref.comp] = std::max<uint32_t>(width[ref.comp], (uint32_t)ref.bx + 1);
            height[ref.comp] = std::max<uint32_t>(height[ref.comp], (uint32_t)ref.by + 1);
        }
    }
    std::array<size_t, 4> offset{};
    size_t total_cells = 0;
    for (unsigned c = 0; c < 4; ++c) {
        offset[c] = total_cells;
        const uint64_t cells = (uint64_t)width[c] * height[c];
        if (cells > (4u << 20) || total_cells > (size_t)(4u << 20) - (size_t)cells) return false;
        total_cells += (size_t)cells;
    }
    std::vector<CoeffBlock *> causal(total_cells, nullptr);
    auto cell_index = [&](unsigned comp, unsigned bx, unsigned by) -> size_t {
        return offset[comp] + (size_t)by * width[comp] + bx;
    };
    for (Scan &scan : jpeg.scans) {
        if (!code_pads(io, model, scan)) return false;
        if (scan.blocks.size() != scan.refs.size()) return false;
        for (size_t i = 0; i < scan.blocks.size(); ++i) {
            const BlockRef &ref = scan.refs[i];
            if (ref.comp >= 4 || ref.bx >= width[ref.comp] || ref.by >= height[ref.comp]) return false;
            Neighbors nb;
            if (ref.bx) nb.left = causal[cell_index(ref.comp, ref.bx - 1, ref.by)];
            if (ref.by) nb.above = causal[cell_index(ref.comp, ref.bx, ref.by - 1)];
            if (ref.bx && ref.by) nb.diag = causal[cell_index(ref.comp, ref.bx - 1, ref.by - 1)];
            if (!code_block(io, model, ref, scan.blocks[i], nb)) return false;
            const size_t idx = cell_index(ref.comp, ref.bx, ref.by);
            if (causal[idx]) return false;
            causal[idx] = &scan.blocks[i];
        }
    }
    return true;
}

template <typename IO>
inline bool code_progressive_image(IO &io, ProgressiveJpeg &jpeg) {
    CoefficientModel model;
    for (Scan &scan : jpeg.scans) {
        if (!code_pads(io, model, scan)) return false;
    }
    for (size_t ci = 0; ci < jpeg.components.size(); ++ci) {
        const unsigned comp = (unsigned)ci;
        const uint32_t bw = jpeg.block_width[comp];
        const uint32_t bh = jpeg.block_height[comp];
        for (uint32_t by = 0; by < bh; ++by) {
            for (uint32_t bx = 0; bx < bw; ++bx) {
                const size_t idx = progressive_index(jpeg, comp, bx, by);
                if (idx >= jpeg.grid.size() || !jpeg.covered[idx]) continue;
                Neighbors nb;
                if (bx) {
                    const size_t left = progressive_index(jpeg, comp, bx - 1, by);
                    if (left < jpeg.grid.size() && jpeg.covered[left]) nb.left = &jpeg.grid[left];
                }
                if (by) {
                    const size_t above = progressive_index(jpeg, comp, bx, by - 1);
                    if (above < jpeg.grid.size() && jpeg.covered[above]) nb.above = &jpeg.grid[above];
                }
                if (bx && by) {
                    const size_t diag = progressive_index(jpeg, comp, bx - 1, by - 1);
                    if (diag < jpeg.grid.size() && jpeg.covered[diag]) nb.diag = &jpeg.grid[diag];
                }
                BlockRef ref{(uint16_t)comp, (uint16_t)bx, (uint16_t)by};
                if (!code_block(io, model, ref, jpeg.grid[idx], nb)) return false;
            }
        }
    }
    return true;
}

inline bool make_skeleton(const uint8_t *d, size_t n, ParsedJpeg &jpeg, std::vector<uint8_t> &skeleton) {
    skeleton.clear();
    skeleton.reserve(n);
    size_t cursor = 0;
    for (Scan &scan : jpeg.scans) {
        if (scan.entropy_start < cursor || scan.entropy_end < scan.entropy_start || scan.entropy_end > n) return false;
        skeleton.insert(skeleton.end(), d + cursor, d + scan.entropy_start);
        scan.skeleton_pos = skeleton.size();
        cursor = scan.entropy_end;
    }
    skeleton.insert(skeleton.end(), d + cursor, d + n);
    return true;
}

inline bool rebuild_jpeg(ParsedJpeg &jpeg, const std::vector<uint8_t> &skeleton,
                         size_t original_len, std::vector<uint8_t> &out) {
    out.clear();
    out.reserve(original_len);
    size_t cursor = 0;
    for (Scan &scan : jpeg.scans) {
        if (scan.skeleton_pos < cursor || scan.skeleton_pos > skeleton.size()) return false;
        out.insert(out.end(), skeleton.begin() + (ptrdiff_t)cursor, skeleton.begin() + (ptrdiff_t)scan.skeleton_pos);
        std::vector<uint8_t> entropy;
        if (!encode_scan_entropy(scan, entropy)) return false;
        out.insert(out.end(), entropy.begin(), entropy.end());
        cursor = scan.skeleton_pos;
    }
    out.insert(out.end(), skeleton.begin() + (ptrdiff_t)cursor, skeleton.end());
    return out.size() == original_len;
}

inline bool make_progressive_skeleton(const uint8_t *d, size_t n, ProgressiveJpeg &jpeg,
                                      std::vector<uint8_t> &skeleton) {
    skeleton.clear();
    skeleton.reserve(n);
    size_t cursor = 0;
    for (Scan &scan : jpeg.scans) {
        if (scan.entropy_start < cursor || scan.entropy_end < scan.entropy_start || scan.entropy_end > n) return false;
        skeleton.insert(skeleton.end(), d + cursor, d + scan.entropy_start);
        scan.skeleton_pos = skeleton.size();
        cursor = scan.entropy_end;
    }
    skeleton.insert(skeleton.end(), d + cursor, d + n);
    return true;
}

inline bool rebuild_progressive_jpeg(ProgressiveJpeg &jpeg, const std::vector<uint8_t> &skeleton,
                                     size_t original_len, std::vector<uint8_t> &out) {
    out.clear();
    out.reserve(original_len);
    size_t cursor = 0;
    for (Scan &scan : jpeg.scans) {
        if (scan.skeleton_pos < cursor || scan.skeleton_pos > skeleton.size()) return false;
        out.insert(out.end(), skeleton.begin() + (ptrdiff_t)cursor, skeleton.begin() + (ptrdiff_t)scan.skeleton_pos);
        std::vector<uint8_t> entropy;
        if (!encode_progressive_scan_entropy(scan, jpeg, entropy)) return false;
        out.insert(out.end(), entropy.begin(), entropy.end());
        cursor = scan.skeleton_pos;
    }
    out.insert(out.end(), skeleton.begin() + (ptrdiff_t)cursor, skeleton.end());
    return out.size() == original_len;
}

} // namespace detail

inline bool compress(const uint8_t *data, size_t size, std::vector<uint8_t> &out,
                     size_t &consumed, Stats *stats = nullptr) {
    out.clear();
    consumed = 0;
    if (!data || size < 8) return false;

    detail::ParsedJpeg jpeg;
    if (detail::parse_original(data, size, jpeg)) {
        if (!jpeg.consumed || jpeg.consumed > size) return false;

        std::vector<uint8_t> payload;
        payload.reserve(jpeg.consumed / 2 + 64);
        detail::ArithEncoder enc;
        detail::BypassEncoder bypass;
        enc.out.reserve(jpeg.consumed / 3 + 64);
        bypass.out.reserve(jpeg.consumed / 6 + 64);
        detail::EncodeIo io(enc, bypass);
        if (!detail::code_image(io, jpeg)) return false;
        enc.finish();
        bypass.finish();
        detail::put_uvar(payload, enc.out.size());
        payload.insert(payload.end(), enc.out.begin(), enc.out.end());
        payload.insert(payload.end(), bypass.out.begin(), bypass.out.end());

        std::vector<uint8_t> skeleton;
        const size_t jpeg_len = jpeg.consumed;
        if (!detail::make_skeleton(data, jpeg_len, jpeg, skeleton)) return false;

        out.clear();
        out.reserve(skeleton.size() + payload.size() + 64);
        out.insert(out.end(), {'P', 'J', 'G', '1'});
        detail::put32le(out, detail::crc32_bytes(data, jpeg_len));
        detail::put_uvar(out, jpeg_len);
        detail::put_uvar(out, skeleton.size());
        detail::put_uvar(out, jpeg.scans.size());
        size_t prev = 0;
        for (const detail::Scan &scan : jpeg.scans) {
            if (scan.skeleton_pos < prev) return false;
            detail::put_uvar(out, scan.skeleton_pos - prev);
            prev = scan.skeleton_pos;
        }
        out.insert(out.end(), skeleton.begin(), skeleton.end());
        out.insert(out.end(), payload.begin(), payload.end());

        consumed = jpeg_len;
        if (stats) {
            stats->input_bytes = jpeg_len;
            stats->output_bytes = out.size();
            stats->entropy_bytes = jpeg.entropy_bytes;
            stats->skeleton_bytes = skeleton.size();
            stats->coefficient_bytes = payload.size();
            stats->scans = jpeg.scans.size();
            size_t blocks = 0;
            for (const detail::Scan &scan : jpeg.scans) blocks += scan.blocks.size();
            stats->blocks = blocks;
        }
        return true;
    }

    detail::ProgressiveJpeg progressive;
    if (!detail::parse_progressive_original(data, size, progressive)) return false;
    if (!progressive.consumed || progressive.consumed > size) return false;

    std::vector<uint8_t> payload;
    payload.reserve(progressive.consumed / 2 + 64);
    detail::ArithEncoder enc;
    detail::BypassEncoder bypass;
    enc.out.reserve(progressive.consumed / 3 + 64);
    bypass.out.reserve(progressive.consumed / 6 + 64);
    detail::EncodeIo io(enc, bypass);
    if (!detail::code_progressive_image(io, progressive)) return false;
    enc.finish();
    bypass.finish();
    detail::put_uvar(payload, enc.out.size());
    payload.insert(payload.end(), enc.out.begin(), enc.out.end());
    payload.insert(payload.end(), bypass.out.begin(), bypass.out.end());

    std::vector<uint8_t> skeleton;
    const size_t jpeg_len = progressive.consumed;
    if (!detail::make_progressive_skeleton(data, jpeg_len, progressive, skeleton)) return false;

    out.clear();
    out.reserve(skeleton.size() + payload.size() + 64);
    out.insert(out.end(), {'P', 'J', 'G', '2'});
    detail::put32le(out, detail::crc32_bytes(data, jpeg_len));
    detail::put_uvar(out, jpeg_len);
    detail::put_uvar(out, skeleton.size());
    detail::put_uvar(out, progressive.scans.size());
    size_t prev = 0;
    for (const detail::Scan &scan : progressive.scans) {
        if (scan.skeleton_pos < prev) return false;
        detail::put_uvar(out, scan.skeleton_pos - prev);
        prev = scan.skeleton_pos;
    }
    out.insert(out.end(), skeleton.begin(), skeleton.end());
    out.insert(out.end(), payload.begin(), payload.end());

    consumed = jpeg_len;
    if (stats) {
        stats->input_bytes = jpeg_len;
        stats->output_bytes = out.size();
        stats->entropy_bytes = progressive.entropy_bytes;
        stats->skeleton_bytes = skeleton.size();
        stats->coefficient_bytes = payload.size();
        stats->scans = progressive.scans.size();
        size_t blocks = 0;
        for (uint8_t covered : progressive.covered) blocks += covered != 0;
        stats->blocks = blocks;
    }
    return true;
}

inline bool compress(const std::vector<uint8_t> &input, std::vector<uint8_t> &out,
                     size_t &consumed, Stats *stats = nullptr) {
    return compress(input.data(), input.size(), out, consumed, stats);
}

inline bool decompress(const uint8_t *data, size_t size, std::vector<uint8_t> &out) {
    out.clear();
    if (!data || size < 16) return false;
    const bool baseline_record = std::memcmp(data, "PJG1", 4) == 0;
    const bool progressive_record = std::memcmp(data, "PJG2", 4) == 0;
    if (!baseline_record && !progressive_record) return false;
    const uint32_t want_crc = detail::get32le(data + 4);
    const uint8_t *p = data + 8;
    const uint8_t *end = data + size;
    uint64_t original_len, skeleton_len, scan_count;
    if (!detail::get_uvar(p, end, original_len) || !detail::get_uvar(p, end, skeleton_len) ||
        !detail::get_uvar(p, end, scan_count) || !scan_count || scan_count > 1024) return false;
    if (original_len > (uint64_t)std::numeric_limits<size_t>::max() ||
        skeleton_len > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    std::vector<size_t> positions;
    positions.reserve((size_t)scan_count);
    size_t cur = 0;
    for (uint64_t i = 0; i < scan_count; ++i) {
        uint64_t delta;
        if (!detail::get_uvar(p, end, delta) || delta > skeleton_len || cur > skeleton_len - delta) return false;
        cur += (size_t)delta;
        positions.push_back(cur);
    }
    if ((uint64_t)(end - p) < skeleton_len) return false;
    const uint8_t *skel = p;
    p += skeleton_len;
    const uint8_t *payload = p;
    const size_t payload_len = (size_t)(end - p);
    const uint8_t *pp = payload;
    const uint8_t *pe = payload + payload_len;
    uint64_t arith_len = 0;
    if (!detail::get_uvar(pp, pe, arith_len) || arith_len > (uint64_t)(pe - pp)) return false;
    const uint8_t *arith = pp;
    pp += arith_len;
    std::vector<uint8_t> rebuilt;
    std::vector<uint8_t> skeleton_vec(skel, skel + skeleton_len);

    if (baseline_record) {
        detail::ParsedJpeg jpeg;
        if (!detail::parse_skeleton(skel, (size_t)skeleton_len, positions, jpeg,
                                    detail::compressed_input_block_budget(size))) return false;
        detail::ArithDecoder dec(arith, (size_t)arith_len);
        detail::BypassDecoder bypass(pp, (size_t)(pe - pp));
        detail::DecodeIo io(dec, bypass);
        if (!detail::code_image(io, jpeg) || dec.eof_error() || bypass.eof_error()) return false;
        if (!detail::rebuild_jpeg(jpeg, skeleton_vec, (size_t)original_len, rebuilt)) return false;
    } else {
        detail::ProgressiveJpeg jpeg;
        if (!detail::parse_progressive_skeleton(skel, (size_t)skeleton_len, positions, jpeg,
                                                detail::compressed_input_block_budget(size))) return false;
        detail::ArithDecoder dec(arith, (size_t)arith_len);
        detail::BypassDecoder bypass(pp, (size_t)(pe - pp));
        detail::DecodeIo io(dec, bypass);
        if (!detail::code_progressive_image(io, jpeg) || dec.eof_error() || bypass.eof_error()) return false;
        if (!detail::rebuild_progressive_jpeg(jpeg, skeleton_vec, (size_t)original_len, rebuilt)) return false;
    }
    if (detail::crc32_bytes(rebuilt.data(), rebuilt.size()) != want_crc) return false;
    out = std::move(rebuilt);
    return true;
}

inline bool decompress(const std::vector<uint8_t> &input, std::vector<uint8_t> &out) {
    return decompress(input.data(), input.size(), out);
}

} // namespace pipr_jpeg
