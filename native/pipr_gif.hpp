// pipr_gif.hpp - exact GIF LZW re-encoding (lossless GIF -> skeleton + pixels).
//
// A GIF is split into a "skeleton" (every byte of the file except the LZW
// sub-block chains, with each chain replaced by a small parameter record) and
// the decoded palette-index planes (de-interlaced to true raster order).  The
// transform is accepted only when the deterministic greedy LZW encoder below,
// driven by the recorded parameters, reproduces the original file bit-exactly.
// Parameters per image: initial clear code present, the decoder-side dictionary
// size at which the encoder emits clear codes (0 = never), the data sub-block
// size, and the count of extra zero bytes flushed after the minimal bit length.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pipr_gif {

struct ImageInfo {
    uint32_t w = 0, h = 0;
    bool interlace = false;
    size_t pix_off = 0;  // offset into the pixel plane vector
    size_t pal_off = 0;  // colour table offset in the skeleton (pal_n == 0: none)
    uint32_t pal_n = 0;
};

struct Split {
    std::vector<uint8_t> skeleton;
    std::vector<uint8_t> pixels;
    std::vector<ImageInfo> images;
};

static constexpr uint64_t MAX_PIXELS_PER_IMAGE = 16ull * 1024 * 1024;
static constexpr uint64_t MAX_PIXELS_TOTAL = 64ull * 1024 * 1024;

inline bool is_gif(const uint8_t *d, size_t n) noexcept {
    return n >= 14 && d[0] == 'G' && d[1] == 'I' && d[2] == 'F' && d[3] == '8' &&
           (d[4] == '7' || d[4] == '9') && d[5] == 'a';
}

// Interlaced row order -> raster row index for row k of the stream.
inline void interlace_rows(uint32_t h, std::vector<uint32_t> &order) {
    order.clear();
    order.reserve(h);
    static constexpr uint32_t start[4] = {0, 4, 2, 1};
    static constexpr uint32_t step[4] = {8, 8, 4, 2};
    for (int p = 0; p < 4; ++p)
        for (uint32_t r = start[p]; r < h; r += step[p]) order.push_back(r);
}

// ---------------------------------------------------------------- LZW decode
// Decodes a code stream; records parameters.  Returns false when the stream is
// not something the canonical encoder can be asked to reproduce.
struct LzwParams {
    bool first_clear = false;
    uint16_t clear_at = 0;  // decoder dictionary size that triggers a clear (0 = never)
    uint32_t bits_used = 0;
};

inline bool lzw_decode(const uint8_t *data, size_t n, int mcs, uint64_t max_out,
                       std::vector<uint8_t> &out, LzwParams &prm) {
    if (mcs < 1 || mcs > 8) return false;
    const uint32_t clear = 1u << mcs, eoi = clear + 1;
    static thread_local std::vector<uint16_t> prefix(4096), suffix_first(4096);
    static thread_local std::vector<uint8_t> suffix(4096);
    static thread_local std::vector<uint16_t> lenof(4096);
    for (uint32_t i = 0; i < clear; ++i) { prefix[i] = 0xffff; suffix[i] = (uint8_t)i; lenof[i] = 1; suffix_first[i] = (uint16_t)i; }
    uint32_t D = eoi + 1, width = (uint32_t)mcs + 1;
    uint64_t bitpos = 0, nbits = (uint64_t)n * 8;
    int32_t prev = -1;
    bool first_code = true;
    bool seen_clear_param = false;
    size_t start_out = out.size();
    uint8_t tmp[4096];
    while (bitpos + width <= nbits) {
        uint32_t v = 0;
        for (uint32_t i = 0; i < width; ++i) {
            uint64_t b = bitpos + i;
            v |= (uint32_t)((data[b >> 3] >> (b & 7)) & 1u) << i;
        }
        bitpos += width;
        if (v == clear) {
            if (first_code && out.size() == start_out && prev < 0) {
                prm.first_clear = true;
            } else {
                // non-initial clear: D must be consistent across all clears
                if (!seen_clear_param) {
                    prm.clear_at = (uint16_t)D;
                    seen_clear_param = true;
                } else if (prm.clear_at != D) {
                    return false;
                }
            }
            D = eoi + 1;
            width = (uint32_t)mcs + 1;
            prev = -1;
            first_code = false;
            continue;
        }
        first_code = false;
        if (v == eoi) {
            prm.bits_used = (uint32_t)bitpos;
            // the encoder must have reached clear_at exactly whenever it was set;
            // a dictionary that reached clear_at without a clear is rejected below
            return true;
        }
        uint32_t code = v;
        uint8_t firstc;
        if (prev < 0) {
            if (code >= clear) return false;
            out.push_back((uint8_t)code);
            if (out.size() - start_out > max_out) return false;
            prev = (int32_t)code;
            continue;
        }
        if (code < D && code != clear && code != eoi) {
            firstc = (uint8_t)suffix_first[code];
        } else if (code == D && D < 4096) {
            firstc = (uint8_t)suffix_first[prev];
        } else {
            return false;
        }
        if (D < 4096) {
            prefix[D] = (uint16_t)prev;
            suffix[D] = firstc;
            lenof[D] = (uint16_t)std::min<uint32_t>(4095u, (uint32_t)lenof[prev] + 1);
            suffix_first[D] = suffix_first[prev];
            if ((uint32_t)lenof[prev] + 1 > 4095u) return false;
            ++D;
            if (D == (1u << width) && width < 12) ++width;
            if (seen_clear_param && prm.clear_at != 0 && D > prm.clear_at) return false;
        }
        // emit string of code
        uint32_t len = lenof[code];
        uint32_t c = code;
        for (uint32_t i = len; i-- > 0;) {
            tmp[i] = suffix[c];
            c = prefix[c];
        }
        out.insert(out.end(), tmp, tmp + len);
        if (out.size() - start_out > max_out) return false;
        prev = (int32_t)code;
    }
    return false;  // no EOI
}

// --------------------------------------------------------------- LZW encode
class BitSink {
public:
    explicit BitSink(std::vector<uint8_t> &o) : o_(o) {}
    inline void put(uint32_t v, uint32_t w) {
        acc_ |= (uint64_t)v << nacc_;
        nacc_ += w;
        while (nacc_ >= 8) { o_.push_back((uint8_t)acc_); acc_ >>= 8; nacc_ -= 8; }
    }
    inline void flush() { if (nacc_) { o_.push_back((uint8_t)acc_); acc_ = 0; nacc_ = 0; } }
private:
    std::vector<uint8_t> &o_;
    uint64_t acc_ = 0;
    uint32_t nacc_ = 0;
};

// Greedy encoder whose clear/width schedule mirrors the decoder state.
inline void lzw_encode(const uint8_t *pix, size_t n, int mcs, bool first_clear, uint16_t clear_at,
                       std::vector<uint8_t> &out) {
    const uint32_t clear = 1u << mcs, eoi = clear + 1;
    BitSink bs(out);
    uint32_t D = eoi + 1, width = (uint32_t)mcs + 1;
    bool first = true;
    // encoder dictionary: open-addressed hash (prefix code, byte) -> code
    static thread_local std::vector<uint32_t> hkey(1u << 14);
    static thread_local std::vector<uint16_t> hval(1u << 14);
    static thread_local std::vector<uint32_t> hstamp(1u << 14);
    static thread_local uint32_t stamp = 0;
    auto reset_dict = [&]() {
        ++stamp;
        if (stamp == 0) { std::fill(hstamp.begin(), hstamp.end(), 0u); stamp = 1; }
    };
    reset_dict();
    uint32_t nxt = eoi + 1;
    auto lookup = [&](uint32_t pc, uint8_t b, uint32_t &slot) -> int32_t {
        uint32_t key = (pc << 8) | b;
        uint32_t h = (key * 0x9E3779B1u) >> 18;
        while (true) {
            if (hstamp[h] != stamp) { slot = h; return -1; }
            if (hkey[h] == key) return hval[h];
            h = (h + 1) & ((1u << 14) - 1);
        }
    };
    auto emit = [&](uint32_t c) {
        bs.put(c, width);
        if (c == clear) { D = eoi + 1; width = (uint32_t)mcs + 1; first = true; return; }
        if (first) { first = false; return; }
        if (D < 4096) {
            ++D;
            if (D == (1u << width) && width < 12) ++width;
        }
    };
    if (first_clear) emit(clear);
    size_t i = 0;
    while (i < n) {
        uint32_t code = pix[i];
        size_t j = i + 1;
        uint32_t slot = 0;
        int32_t found = -1;
        while (j < n) {
            found = lookup(code, pix[j], slot);
            if (found < 0) break;
            code = (uint32_t)found;
            ++j;
        }
        emit(code);
        if (j < n) {
            if (clear_at != 0 && D == clear_at) {
                emit(clear);
                reset_dict();
                nxt = eoi + 1;
            } else if (nxt < 4096) {
                hkey[slot] = (code << 8) | pix[j];
                hval[slot] = (uint16_t)nxt;
                hstamp[slot] = stamp;
                ++nxt;
            }
        }
        i = j;
    }
    emit(eoi);
    bs.flush();
}

// ------------------------------------------------------------ skeleton I/O
inline void put_uv(std::vector<uint8_t> &o, uint64_t v) {
    while (v >= 128) { o.push_back((uint8_t)(v | 128)); v >>= 7; }
    o.push_back((uint8_t)v);
}
inline bool get_uv(const uint8_t *d, size_t n, size_t &p, uint64_t &v) {
    v = 0;
    for (int s = 0; s < 64; s += 7) {
        if (p >= n) return false;
        uint8_t b = d[p++];
        v |= (uint64_t)(b & 127) << s;
        if (!(b & 128)) return true;
    }
    return false;
}

// Walk a skeleton (or a GIF when `raw` is true) collecting image geometry.
// For a skeleton, each image's parameter record is consumed; for a GIF, the
// data sub-blocks are skipped.  Returns false on malformed input.
struct WalkImage {
    uint32_t w, h;
    bool interlace;
    int mcs;
    size_t data_begin, data_end;  // raw: sub-block chain span; skeleton: record span
    bool first_clear;
    uint16_t clear_at;
    uint8_t block;
    uint8_t extra_pad;
    size_t pal_off;   // colour table used by this image (0 = none)
    uint32_t pal_n;
};

inline bool walk(const uint8_t *d, size_t n, bool raw, std::vector<WalkImage> &ims, size_t &trailer_end) {
    if (!is_gif(d, n)) return false;
    size_t p = 13;
    uint8_t pk = d[10];
    if (pk & 0x80) p += 3u * (1u << ((pk & 7) + 1));
    while (true) {
        if (p >= n) return false;
        uint8_t b = d[p];
        if (b == 0x21) {
            p += 2;
            while (true) {
                if (p >= n) return false;
                uint8_t l = d[p];
                p += 1 + (size_t)l;
                if (l == 0) break;
            }
        } else if (b == 0x2C) {
            if (p + 10 > n) return false;
            WalkImage im{};
            im.w = (uint32_t)d[p + 5] | ((uint32_t)d[p + 6] << 8);
            im.h = (uint32_t)d[p + 7] | ((uint32_t)d[p + 8] << 8);
            uint8_t ipk = d[p + 9];
            im.interlace = (ipk & 0x40) != 0;
            p += 10;
            if (pk & 0x80) { im.pal_off = 13; im.pal_n = 1u << ((pk & 7) + 1); }
            if (ipk & 0x80) {
                im.pal_off = p;
                im.pal_n = 1u << ((ipk & 7) + 1);
                p += 3u * im.pal_n;
            }
            if (p >= n || im.pal_off + 3 * (size_t)im.pal_n > n) return false;
            im.mcs = d[p++];
            im.data_begin = p;
            if (raw) {
                while (true) {
                    if (p >= n) return false;
                    uint8_t l = d[p];
                    p += 1 + (size_t)l;
                    if (l == 0) break;
                }
                if (p > n) return false;
            } else {
                if (p + 5 > n) return false;
                uint8_t fl = d[p];
                if (fl & ~1u) return false;
                im.first_clear = (fl & 1) != 0;
                im.clear_at = (uint16_t)(d[p + 1] | (d[p + 2] << 8));
                im.block = d[p + 3];
                im.extra_pad = d[p + 4];
                p += 5;
                if (im.block == 0) return false;
            }
            im.data_end = p;
            ims.push_back(im);
        } else if (b == 0x3B) {
            trailer_end = p + 1;
            return trailer_end <= n;
        } else {
            return false;
        }
        if (p > n) return false;
    }
}

inline bool rebuild(const uint8_t *skel, size_t sn, const uint8_t *pix, size_t pn, std::vector<uint8_t> &out);
inline bool skeleton_images(const uint8_t *skel, size_t sn, std::vector<ImageInfo> &out);

// GIF -> Split.  Accepts only when rebuild(split) == input byte-for-byte.
inline bool split(const uint8_t *d, size_t n, Split &s) {
    s = Split{};
    std::vector<WalkImage> ims;
    size_t tend = 0;
    if (!walk(d, n, true, ims, tend) || ims.empty()) return false;
    uint64_t total = 0;
    size_t cursor = 0;
    std::vector<uint8_t> data, plane;
    std::vector<uint32_t> order;
    for (const WalkImage &im : ims) {
        uint64_t np = (uint64_t)im.w * im.h;
        if (np == 0 || np > MAX_PIXELS_PER_IMAGE || (total += np) > MAX_PIXELS_TOTAL) return false;
        // gather sub-blocks
        data.clear();
        size_t p = im.data_begin;
        uint8_t block = d[p];
        if (block == 0) return false;
        size_t nblk = 0;
        uint8_t lastlen = 0;
        while (d[p]) {
            uint8_t l = d[p];
            if (nblk && lastlen != block) return false;  // only the last block may be short
            if (l > block) return false;
            data.insert(data.end(), d + p + 1, d + p + 1 + l);
            lastlen = l;
            ++nblk;
            p += 1 + (size_t)l;
        }
        LzwParams prm;
        plane.clear();
        if (!lzw_decode(data.data(), data.size(), im.mcs, np, plane, prm)) return false;
        if (plane.size() != np) return false;
        uint64_t minbytes = ((uint64_t)prm.bits_used + 7) / 8;
        if (minbytes > data.size() || data.size() - minbytes > 255) return false;
        uint8_t extra = (uint8_t)(data.size() - minbytes);
        // skeleton: bytes up to and including min code size, then the record
        s.skeleton.insert(s.skeleton.end(), d + cursor, d + im.data_begin);
        s.skeleton.push_back(prm.first_clear ? 1 : 0);
        s.skeleton.push_back((uint8_t)prm.clear_at);
        s.skeleton.push_back((uint8_t)(prm.clear_at >> 8));
        s.skeleton.push_back(block);
        s.skeleton.push_back(extra);
        cursor = im.data_end;
        ImageInfo info;
        info.w = im.w; info.h = im.h; info.interlace = im.interlace; info.pix_off = s.pixels.size();
        if (im.interlace && im.h > 1) {
            interlace_rows(im.h, order);
            size_t base = s.pixels.size();
            s.pixels.resize(base + plane.size());
            for (uint32_t k = 0; k < im.h; ++k)
                std::memcpy(&s.pixels[base + (size_t)order[k] * im.w], &plane[(size_t)k * im.w], im.w);
        } else {
            s.pixels.insert(s.pixels.end(), plane.begin(), plane.end());
        }
        s.images.push_back(info);
    }
    s.skeleton.insert(s.skeleton.end(), d + cursor, d + n);
    std::vector<uint8_t> check;
    if (!rebuild(s.skeleton.data(), s.skeleton.size(), s.pixels.data(), s.pixels.size(), check)) return false;
    if (check.size() != n || std::memcmp(check.data(), d, n) != 0) return false;
    // image geometry and colour tables exactly as the decoder will see them
    std::vector<ImageInfo> from_skel;
    if (!skeleton_images(s.skeleton.data(), s.skeleton.size(), from_skel) || from_skel.size() != s.images.size()) return false;
    s.images = std::move(from_skel);
    return true;
}

// Geometry of a skeleton: image sizes in coding order (for the pixel coder).
inline bool skeleton_images(const uint8_t *skel, size_t sn, std::vector<ImageInfo> &out) {
    out.clear();
    std::vector<WalkImage> ims;
    size_t tend = 0;
    if (!walk(skel, sn, false, ims, tend)) return false;
    uint64_t total = 0;
    for (const WalkImage &im : ims) {
        uint64_t np = (uint64_t)im.w * im.h;
        if (np == 0 || np > MAX_PIXELS_PER_IMAGE || (total += np) > MAX_PIXELS_TOTAL) return false;
        if (im.mcs < 1 || im.mcs > 8) return false;
        ImageInfo info;
        info.w = im.w; info.h = im.h; info.interlace = im.interlace; info.pix_off = (size_t)(total - np);
        info.pal_off = im.pal_off; info.pal_n = im.pal_n;
        out.push_back(info);
    }
    return true;
}

inline bool rebuild(const uint8_t *skel, size_t sn, const uint8_t *pix, size_t pn, std::vector<uint8_t> &out) {
    out.clear();
    std::vector<WalkImage> ims;
    size_t tend = 0;
    if (!walk(skel, sn, false, ims, tend)) return false;
    size_t cursor = 0, poff = 0;
    std::vector<uint8_t> plane, data;
    std::vector<uint32_t> order;
    for (const WalkImage &im : ims) {
        uint64_t np = (uint64_t)im.w * im.h;
        if (np == 0 || np > MAX_PIXELS_PER_IMAGE || np > pn - poff) return false;
        out.insert(out.end(), skel + cursor, skel + im.data_begin);
        const uint8_t *src = pix + poff;
        if (im.interlace && im.h > 1) {
            interlace_rows(im.h, order);
            plane.resize((size_t)np);
            for (uint32_t k = 0; k < im.h; ++k)
                std::memcpy(&plane[(size_t)k * im.w], src + (size_t)order[k] * im.w, im.w);
            src = plane.data();
        }
        const uint32_t clear = 1u << im.mcs;
        for (size_t i = 0; i < np; ++i) if (src[i] >= clear) return false;
        data.clear();
        lzw_encode(src, (size_t)np, im.mcs, im.first_clear, im.clear_at, data);
        data.insert(data.end(), im.extra_pad, 0);
        for (size_t q = 0; q < data.size(); q += im.block) {
            size_t l = std::min<size_t>(im.block, data.size() - q);
            out.push_back((uint8_t)l);
            out.insert(out.end(), data.begin() + (ptrdiff_t)q, data.begin() + (ptrdiff_t)(q + l));
        }
        out.push_back(0);
        poff += (size_t)np;
        cursor = im.data_end;
    }
    if (poff != pn) return false;
    out.insert(out.end(), skel + cursor, skel + sn);
    return true;
}

}  // namespace pipr_gif
