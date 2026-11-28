// pipr_hutter.hpp -- "hutter" mode engine: parallel-lane lean context mixing.
//
// Goal: the best ratio reachable on large text inputs (enwik9) at a wall-clock
// budget of about 50 s for 1 GB on an 8-core machine, i.e. ~2.5 MB/s per core.
//
// Layout of a lane model (one per contiguous input segment, one thread each):
//   - bit-history states in nibble-grouped slots: order 0/1/2 direct tables,
//     orders 3/4/6 + word + word-bigram in a shared 4-way hashed table
//     (16-byte elements, 64-byte lines, one line per context per nibble)
//   - a match model over the lane history
//   - two mixers (selected by partial byte / by match state + bit position)
//   - two APM/SSE stages
// Everything is integer arithmetic, so archives are portable and the decoder
// reproduces the encoder bit for bit regardless of thread scheduling.
//
// Container "H50A" (little endian):
//   0  4  magic "H50A"
//   4  1  version (1)
//   5  1  flags (bit0: word transform)
//   6  1  lanes L (0 = stored)
//   7  1  hashed-table log2 lines per lane
//   8  8  raw size
//   16 ... [word transform dictionary block if flag bit0]
//   then per lane: u64 coded-input size, u64 stream size; then the streams.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define H50_HAVE_NEON 1
#else
#define H50_HAVE_NEON 0
#endif

#include "pipr_bwt.hpp"
#include "pipr_hutter_wrt.hpp"

namespace pipr_hutter {

#ifndef H50_MIX_LR
#define H50_MIX_LR 3
#endif
#ifndef H50_SM_LIM
#define H50_SM_LIM 1023
#endif
#ifndef H50_DISC
#define H50_DISC 1
#endif
#ifndef H50_APM_RATE
#define H50_APM_RATE 6
#endif
#ifndef H50_SELB
#define H50_SELB 1
#endif
#ifndef H50_EXTRA
#define H50_EXTRA 0
#endif
#ifndef H50_APM3
#define H50_APM3 1
#endif
#ifndef H50_A1SMALL
#define H50_A1SMALL 0
#endif
// 1: one 64-byte bucket per hashed context per byte (first-nibble nodes + 3 tagged
// second-nibble slots), 2-way over adjacent lines: one DRAM round trip per byte.
#ifndef H50_A2BITS
#define H50_A2BITS 16
#endif
#ifndef H50_LIN
#define H50_LIN 0
#endif
#ifndef H50_SPECPF
#define H50_SPECPF 0
#endif
#ifndef H50_BUCKET
#define H50_BUCKET 0
#endif
#ifndef H50_FINAL
#define H50_FINAL 0
#endif
// 1: lean hot path (int16 SIMD mixers, 32-bit state-map arithmetic, forced inlining)
#ifndef H50_FAST
#define H50_FAST 1
#endif
#define H50_INLINE inline __attribute__((always_inline))

// ------------------------------------------------------------------ tables
struct Tables {
    int16_t st[4096];       // stretch(p12)
    int16_t sq[4096];       // squash(d) for d in [-2048, 2047] (index d + 2048)
    uint8_t nex[256][2];    // bit-history transitions
    uint8_t prio[256];      // n0 + n1 of a state (replacement priority)
    uint16_t initp[256];    // initial 12-bit probability of a state
    int nstates = 0;
    uint32_t dt[1024];      // reciprocal for adaptive state maps

    static int squash_calc(int d) {
        static const int t[33] = {1,    2,    3,    6,    10,   16,   27,   45,   73,   120,  194,
                                  310,  488,  747,  1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785,
                                  3901, 3975, 4024, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
        if (d > 2047) return 4095;
        if (d < -2047) return 1;
        const int w = d & 127;
        const int i = (d >> 7) + 16;
        return (t[i] * (128 - w) + t[i + 1] * w + 64) >> 7;
    }

    Tables() {
        for (int d = -2048; d < 2048; ++d) sq[d + 2048] = (int16_t)squash_calc(d);
        int pi = 0;
        for (int x = -2047; x <= 2047; ++x) {
            const int v = squash_calc(x);
            for (int j = pi; j <= v; ++j) st[j] = (int16_t)x;
            pi = v + 1;
        }
        for (int j = pi; j < 4096; ++j) st[j] = 2047;
        for (int i = 0; i < 1024; ++i) dt[i] = 16384u / (uint32_t)(i + i + 3);
        build_states();
    }

    // Bit-history state machine over bounded (n0, n1) counts.  When a bit is
    // seen its count grows and the opposite count is discounted; pairs outside
    // the allowed region forget the minority count first.
    static bool allowed(int a, int b) {
        const int lo = std::min(a, b), hi = std::max(a, b);
        static const int lim[6] = {40, 18, 10, 7, 5, 5};
        if (lo > 5) return false;
        return hi <= lim[lo];
    }
    static int discount(int n) {
#if H50_DISC == 0
        return n <= 2 ? n : (n <= 4 ? 2 : (n + 3) / 3);
#elif H50_DISC == 1
        return n <= 1 ? n : (n <= 3 ? 1 + (n > 2) : 2 + (n > 6));
#else
        return n <= 2 ? n : (n + 2) / 2;
#endif
    }

    void build_states() {
        std::vector<std::pair<int, int>> s;
        s.push_back({0, 0});
        auto find_or_add = [&](int a, int b) {
            for (size_t i = 0; i < s.size(); ++i)
                if (s[i].first == a && s[i].second == b) return (int)i;
            s.push_back({a, b});
            return (int)s.size() - 1;
        };
        for (size_t i = 0; i < s.size(); ++i) {
            for (int y = 0; y < 2; ++y) {
                int a = s[i].first, b = s[i].second;
                if (y) { ++b; a = discount(a); } else { ++a; b = discount(b); }
                // forget the minority count until allowed
                while (!allowed(a, b)) {
                    if (y) { if (a > 0) --a; else --b; }
                    else   { if (b > 0) --b; else --a; }
                }
                const int j = find_or_add(a, b);
                nex[i][y] = (uint8_t)j;
            }
        }
        nstates = (int)s.size();
        for (int i = 0; i < 256; ++i) {
            if (i < nstates) {
                const int a = s[i].first, b = s[i].second;
                prio[i] = (uint8_t)std::min(255, a + b);
                initp[i] = (uint16_t)(((2 * b + 1) * 4096) / (2 * (a + b) + 2));
            } else {
                prio[i] = 0;
                initp[i] = 2048;
                nex[i][0] = nex[i][1] = 0;
            }
        }
    }
};
inline const Tables &T() {
    static const Tables t;
    return t;
}
inline int squash(int d) {
    if (d > 2047) d = 2047;
    if (d < -2048) d = -2048;
    return T().sq[d + 2048];
}
inline int stretch(int p) { return T().st[p]; }

inline uint32_t mix32(uint32_t h) {
    h ^= h >> 16; h *= 0x7feb352dU; h ^= h >> 15; h *= 0x846ca68bU; h ^= h >> 16;
    return h;
}
inline uint32_t hc(uint32_t a, uint32_t b) { return mix32(a * 0x9E3779B1u + b + 0x632BE5ABu); }

// ------------------------------------------------------------ range coder
struct Encoder {
    uint32_t x1 = 0, x2 = 0xffffffffu;
    std::vector<uint8_t> out;
    inline void code(int y, int p12) {
        const uint32_t xm = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint32_t)p12) >> 12);
        if (y) x2 = xm; else x1 = xm + 1;
        while (((x1 ^ x2) & 0xff000000u) == 0) {
            out.push_back((uint8_t)(x2 >> 24));
            x1 <<= 8;
            x2 = (x2 << 8) | 255;
        }
    }
    void flush() {
        for (int i = 0; i < 4; ++i) { out.push_back((uint8_t)(x1 >> 24)); x1 <<= 8; }
    }
};
struct Decoder {
    uint32_t x1 = 0, x2 = 0xffffffffu, x = 0;
    const uint8_t *p = nullptr, *e = nullptr;
    void init(const uint8_t *b, size_t n) {
        p = b; e = b + n;
        for (int i = 0; i < 4; ++i) x = (x << 8) | (p < e ? *p++ : 0);
    }
    inline int code(int p12) {
        const uint32_t xm = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint32_t)p12) >> 12);
        int y;
        if (x <= xm) { y = 1; x2 = xm; } else { y = 0; x1 = xm + 1; }
        while (((x1 ^ x2) & 0xff000000u) == 0) {
            x1 <<= 8;
            x2 = (x2 << 8) | 255;
            x = (x << 8) | (p < e ? *p++ : 0);
        }
        return y;
    }
};

// ------------------------------------------------------------------ model
struct Params {
    int ht_bits = 21;      // log2 of 64-byte lines in the hashed table
    int mm_bits = 22;      // log2 of match-model hash entries
    uint8_t wordch[256];   // bytes that continue a "word" for the word contexts
    // byte classes in a word-transformed lane: 0 other, 1 word char, 2 flag (starts a
    // word unit), 3/4/5 lead byte of a 1/2/3-byte code, 6 escape
    uint8_t btype[256];
    Params() {
        for (int c = 0; c < 256; ++c) {
            wordch[c] = (uint8_t)(((unsigned)(c - 'a') < 26u) || ((unsigned)(c - 'A') < 26u) || c >= 128);
            btype[c] = wordch[c] ? 1 : 0;
        }
    }
};

// state contexts: o0 o1 o2 o3 o4 o6 word bigram [o5] [sparse]
static constexpr int NCTX = 8 + H50_EXTRA;
static constexpr int XM = NCTX;      // match input slot
static constexpr int XB = NCTX + 1;  // bias input slot
static constexpr int XL = NCTX + 2;  // linear-domain inputs (H50_LIN)
static constexpr int NI = ((H50_LIN ? XL + NCTX : XB + 1) + 3) & ~3;  // mixer inputs (padded)

struct APM {
    std::vector<uint16_t> t;
    int idx = 0;
    explicit APM(int n) : t((size_t)n * 33) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 33; ++j) t[(size_t)i * 33 + j] = (uint16_t)(squash((j - 16) * 128) * 16);
    }
    inline int pp(int pr, int cx) {
        const int s = stretch(pr) + 2048;
        const int lo = s >> 7, w = s & 127;
        idx = cx * 33 + lo + (w >> 6);
        const int p = (t[(size_t)cx * 33 + lo] * (128 - w) + t[(size_t)cx * 33 + lo + 1] * w) >> 11;
        return std::min(4095, std::max(1, p));
    }
    inline void update(int y, int rate) {
        const int g = (y << 16) + (y << rate) - y - y;
        t[idx] = (uint16_t)(t[idx] + ((g - (int)t[idx]) >> rate));
    }
};

struct Model {
    Params prm;
    // hashed state table
    std::vector<uint8_t> ht_store;
    uint8_t *ht = nullptr;
    uint32_t ht_mask = 0;
    // direct state tables (17 nibble groups of 16 bytes per context)
    std::vector<uint8_t> o2t, o1t, o0t;
    // state maps (12-bit prob in top bits, count in low 10 bits)
    uint32_t sm[NCTX][256];
    uint32_t msm[64 * 2];
    // mixers
    std::vector<int32_t> wA, wB;
    int x[NI];
    int dA = 0, dB = 0, pA = 2048, pB = 2048;
    int selA = 0, selB = 0, selF = 0;
    std::vector<int32_t> wF;
    int pF = 2048;
    int hit = 0;
    uint32_t ha2 = 0;
    APM a1, a2;
#if H50_APM3
    APM a3{64 * 256};
#endif
    int pr = 2048, pmix = 2048;

    // history / match
    const uint8_t *buf = nullptr;  // lane history (encoder: input; decoder: output)
    uint32_t pos = 0;
    std::vector<uint32_t> mht;
    uint32_t mptr = 0, mlen = 0;
    int mbyte = 0;
    int mctx = 0;

    // context state
    uint32_t c0 = 1, c4 = 0, c8 = 0, bitpos = 0, nib = 1;
    uint32_t w0 = 0, w1 = 0;
    int crem = 0;        // continuation bytes left in the current code
    int after_flag = 0;  // last byte was a flag: the code that follows is the same word
    int esc_pending = 0; // last byte was the escape: this byte is a literal
    uint32_t h[NCTX];
    uint8_t *cp[NCTX];
    int sidx[NCTX];
    const Tables *tp = &T();
#if H50_FAST
    alignas(16) int16_t xs[16];
    std::vector<int16_t> vA, vB;  // int16 mixer weights, 1.0 = 8192, 16 per set
#endif

    explicit Model(const Params &p) : prm(p), a1(H50_A1SMALL ? 256 * 4 : 65536), a2(1 << H50_A2BITS) {
        ht_store.assign(((size_t)64 << prm.ht_bits) + 64, 0);
        ht = ht_store.data() + ((64 - ((uintptr_t)ht_store.data() & 63)) & 63);
        ht_mask = (1u << prm.ht_bits) - 1;
        o2t.assign((size_t)65536 * 17 * 16, 0);
        o1t.assign((size_t)256 * 17 * 16, 0);
        o0t.assign((size_t)17 * 16, 0);
        for (int k = 0; k < NCTX; ++k)
            for (int s = 0; s < 256; ++s) sm[k][s] = ((uint32_t)T().initp[s] << 20);
        for (int i = 0; i < 128; ++i) msm[i] = 2048u << 20;
        wA.assign((size_t)256 * NI, 0);
        wB.assign((size_t)256 * NI, 0);
        wF.assign((size_t)64 * 4, 0);
        for (size_t i = 0; i < wF.size(); i += 4) { wF[i] = 1 << 15; wF[i + 1] = 1 << 15; }
        for (size_t i = 0; i < wA.size(); ++i) wA[i] = (int)(i % NI) <= XB ? (1 << 14) : 0;
        for (size_t i = 0; i < wB.size(); ++i) wB[i] = (int)(i % NI) <= XB ? (1 << 14) : 0;
        mht.assign((size_t)1 << prm.mm_bits, 0);
        for (int i = 0; i < NI; ++i) x[i] = 0;
#if H50_FAST
        static_assert(XB < 16, "fast path holds at most 16 mixer inputs");
        for (int i = 0; i < 16; ++i) xs[i] = 0;
        vA.assign((size_t)256 * 16, 0);
        vB.assign((size_t)256 * 16, 0);
        for (size_t i = 0; i < vA.size(); ++i) vA[i] = (int)(i % 16) <= XB ? 2048 : 0;
        for (size_t i = 0; i < vB.size(); ++i) vB[i] = (int)(i % 16) <= XB ? 2048 : 0;
#endif
        for (int k = 0; k < NCTX; ++k) { h[k] = 0; cp[k] = o0t.data(); sidx[k] = 0; }
        byte_update_contexts();
        set_nibble_ptrs(0);
    }

    inline uint8_t *find(uint32_t key) {
        const uint8_t chk = (uint8_t)key;
        uint8_t *line = ht + (size_t)((key >> 8) & ht_mask) * 64;
        if (line[0] == chk) return line;
        if (line[16] == chk) return line + 16;
        if (line[32] == chk) return line + 32;
        if (line[48] == chk) return line + 48;
        const uint8_t *pr_ = T().prio;
        int best = 0, bp = pr_[line[1]];
        int q = pr_[line[17]]; if (q < bp) { bp = q; best = 1; }
        q = pr_[line[33]]; if (q < bp) { bp = q; best = 2; }
        q = pr_[line[49]]; if (q < bp) { best = 3; }
        uint8_t *e = line + best * 16;
        std::memset(e, 0, 16);
        e[0] = chk;
        return e;
    }

#if H50_BUCKET
    uint8_t *line_[NCTX];
    inline uint8_t *find_line(uint32_t key) {
        const uint8_t chk = (uint8_t)(key >> 24) | 1;  // never 0, so an empty line never matches
        uint8_t *a = ht + (size_t)(key & ht_mask & ~1u) * 64;
        uint8_t *b = a + 64;
        if (a[0] == chk) return a;
        if (b[0] == chk) return b;
        const uint8_t *pr_ = T().prio;
        uint8_t *e = pr_[a[1]] <= pr_[b[1]] ? a : b;
        std::memset(e, 0, 64);
        e[0] = chk;
        return e;
    }
    inline uint8_t *find_slot(uint8_t *line, uint32_t hi) {
        const uint8_t tag = (uint8_t)(hi + 1);
        if (line[16] == tag) return line + 16;
        if (line[32] == tag) return line + 32;
        if (line[48] == tag) return line + 48;
        const uint8_t *pr_ = T().prio;
        int j = 1;
        int bp = line[16] ? pr_[line[17]] : -1;
        if (bp >= 0) {
            const int q2 = line[32] ? pr_[line[33]] : -1;
            if (q2 < bp) { bp = q2; j = 2; }
            if (bp >= 0) {
                const int q3 = line[48] ? pr_[line[49]] : -1;
                if (q3 < bp) { j = 3; }
            }
        }
        uint8_t *e = line + 16 * j;
        std::memset(e, 0, 16);
        e[0] = tag;
        return e;
    }
#endif

    // called at start of each nibble; grp = 0 for first nibble, 1+hi for second
    inline void set_nibble_ptrs(uint32_t grp) {
        cp[0] = o0t.data() + grp * 16;
        cp[1] = o1t.data() + ((size_t)(c4 & 0xff) * 17 + grp) * 16;
        cp[2] = o2t.data() + ((size_t)(c4 & 0xffff) * 17 + grp) * 16;
#if H50_BUCKET
        if (grp == 0) {
            for (int k = 3; k < NCTX; ++k) {
                const uint32_t key = h[k];
                __builtin_prefetch(ht + (size_t)(key & ht_mask & ~1u) * 64);
                __builtin_prefetch(ht + (size_t)(key & ht_mask & ~1u) * 64 + 64);
            }
            for (int k = 3; k < NCTX; ++k) { line_[k] = find_line(h[k]); cp[k] = line_[k]; }
        } else {
            for (int k = 3; k < NCTX; ++k) cp[k] = find_slot(line_[k], grp - 1);
        }
        hit = (line_[3][1] != 0) + (line_[4][1] != 0) + (line_[5][1] != 0);
        return;
#endif
        uint32_t keys[NCTX];
        for (int k = 3; k < NCTX; ++k) {
            keys[k] = hc(h[k], grp);
            __builtin_prefetch(ht + (size_t)((keys[k] >> 8) & ht_mask) * 64);
        }
        for (int k = 3; k < NCTX; ++k) cp[k] = find(keys[k]);
        hit = (cp[3][1] != 0) + (cp[4][1] != 0) + (cp[5][1] != 0);
    }

    static inline bool is_letter(uint32_t c) {
        return (c - 'a' < 26u) || (c - 'A' < 26u) || c >= 128;
    }

    inline void byte_update_contexts() {
        const uint32_t c1 = c4 & 0xff;
        if (crem > 0) {
            --crem;
            w0 = (w0 + c1 + 1) * 0x2c9277b5u;
        } else {
            const int bt = esc_pending ? 0 : prm.btype[c1];
            esc_pending = (bt == 6);
            if (bt == 1) {
                const uint32_t lc = (c1 - 'A' < 26u) ? c1 + 32 : c1;
                w0 = (w0 + lc + 1) * 0x2c9277b5u;
                after_flag = 0;
            } else if (bt >= 2 && bt <= 5) {
                if (!after_flag && w0) { w1 = w0; w0 = 0; }
                w0 = (w0 + c1 + 1) * 0x2c9277b5u;
                after_flag = (bt == 2);
                crem = bt >= 3 ? bt - 3 : 0;
            } else {
                if (w0) { w1 = w0; w0 = 0; }
                after_flag = 0;
            }
        }
        h[3] = hc(3, c4 & 0xffffff);
        h[4] = hc(4, c4);
        h[5] = hc(hc(5, c4), c8 & 0xffff);
        h[6] = hc(6, w0 ? w0 : c1 + 0x10000);
        h[7] = hc(hc(7, w0), w1);
#if H50_EXTRA >= 1
        h[8] = hc(hc(8, c4), c8 & 0xff);
#endif
#if H50_EXTRA >= 2
        h[9] = hc(9, c4 & 0xffffff00u);
#endif
        ha2 = hc(c4 & 0xffffff, 0x5ad);
    }

    inline void match_update_byte() {
        // pos = number of bytes already in history; buf[pos-1] is the last byte
        if (mlen > 0 && mptr < pos && buf[mptr] == buf[pos - 1]) {
            if (mlen < 65535) ++mlen;
            ++mptr;
        } else {
            mlen = 0;
        }
        if (pos >= 6) {
            uint32_t hh = 0;
            for (int i = 1; i <= 6; ++i) hh = (hh * 0x2f0f3a5bu) + buf[pos - i] + 1;
            hh = mix32(hh) >> (32 - prm.mm_bits);
            if (mlen == 0) {
                const uint32_t cand = mht[hh];
                if (cand > 0) {
                    uint32_t l = 0;
                    while (l < 32 && l < cand && buf[cand - 1 - l] == buf[pos - 1 - l]) ++l;
                    if (l >= 6) { mlen = l; mptr = cand; }
                }
            }
            mht[hh] = pos;
        }
        mbyte = (mlen > 0) ? buf[mptr] : 0;
    }

#if H50_FAST
    static H50_INLINE int dot16(const int16_t *x, const int16_t *w) {
#if H50_HAVE_NEON
        const int16x8_t x0 = vld1q_s16(x), x1 = vld1q_s16(x + 8);
        const int16x8_t w0 = vld1q_s16(w), w1 = vld1q_s16(w + 8);
        int32x4_t acc = vmull_s16(vget_low_s16(x0), vget_low_s16(w0));
        acc = vmlal_high_s16(acc, x0, w0);
        acc = vmlal_s16(acc, vget_low_s16(x1), vget_low_s16(w1));
        acc = vmlal_high_s16(acc, x1, w1);
        return vaddvq_s32(acc);
#else
        int sum = 0;
        for (int i = 0; i < 16; ++i) sum += x[i] * w[i];
        return sum;
#endif
    }
    static H50_INLINE void train16(const int16_t *x, int16_t *w, int err) {
#if H50_HAVE_NEON
        const int16x8_t e = vdupq_n_s16((int16_t)err);
        const int16x8_t x0 = vld1q_s16(x), x1 = vld1q_s16(x + 8);
        vst1q_s16(w, vqaddq_s16(vld1q_s16(w), vqrdmulhq_s16(x0, e)));
        vst1q_s16(w + 8, vqaddq_s16(vld1q_s16(w + 8), vqrdmulhq_s16(x1, e)));
#else
        for (int i = 0; i < 16; ++i) {
            const int d = (2 * x[i] * err + 32768) >> 16;
            w[i] = (int16_t)std::max(-32768, std::min(32767, w[i] + d));
        }
#endif
    }

    H50_INLINE int predict() {
        const Tables &t = *tp;
        for (int k = 0; k < NCTX; ++k) {
            const int s = cp[k][nib];
            sidx[k] = s;
            xs[k] = t.st[sm[k][s] >> 20];
        }
        int ms = 0;
        if (mlen > 0 && (((uint32_t)mbyte + 256) >> (8 - bitpos)) == c0) {
            const int eb = (mbyte >> (7 - bitpos)) & 1;
            const int lb = mlen < 16 ? (int)mlen : (mlen < 32 ? 16 + (int)(mlen - 16) / 4 : (mlen < 64 ? 20 + (int)(mlen - 32) / 8 : std::min(31, 24 + (int)(mlen - 64) / 64)));
            mctx = lb * 2 + eb;
            ms = 1 + (mlen >= 16) + (mlen >= 32);
            xs[XM] = t.st[msm[mctx] >> 20];
        } else {
            mctx = 0;
            xs[XM] = 0;
        }
        xs[XB] = 256;
        selA = (int)c0;
        selB = hit * 32 + ms * 8 + (int)bitpos;
        dA = dot16(xs, &vA[(size_t)selA * 16]) >> 13;
        dB = dot16(xs, &vB[(size_t)selB * 16]) >> 13;
        dA = std::max(-2047, std::min(2047, dA));
        dB = std::max(-2047, std::min(2047, dB));
        pA = t.sq[dA + 2048];
        pB = t.sq[dB + 2048];
        pmix = t.sq[((dA + dB) >> 1) + 2048];
        const int c1 = (int)(c4 & 0xff);
#if H50_A1SMALL
        const int p1 = a1.pp(pmix, (int)c0 | (std::min(3, (int)hit) << 8));
        (void)c1;
#else
        const int p1 = a1.pp(pmix, (int)c0 | (c1 << 8));
#endif
        const int p2 = a2.pp(pmix, (int)((c0 ^ ha2) & ((1u << H50_A2BITS) - 1)));
#if H50_APM3
        const int p3 = a3.pp(pmix, mctx * 256 + (int)c0);
        int p = (pmix + p1 + p2 + p3 + 2) >> 2;
#else
        int p = (pmix * 2 + p1 + p2 * 1 + 2) >> 2;
        p = (p * 3 + p2 + 2) >> 2;
#endif
        pr = std::max(1, std::min(4095, p));
        return pr;
    }

    H50_INLINE void update(int y) {
        const Tables &t = *tp;
        for (int k = 0; k < NCTX; ++k) {
            const int s = sidx[k];
            uint32_t &e = sm[k][s];
            const uint32_t n = e & 1023;
            const int32_t diff = (int32_t)((uint32_t)y << 22) - (int32_t)(e >> 10);
            const uint32_t d = (uint32_t)(diff >> 6) * t.dt[n];
            e += ((d << 3) & ~1023u) + (n < H50_SM_LIM);
            cp[k][nib] = t.nex[s][y];
        }
        if (mctx) {
            uint32_t &e = msm[mctx];
            const uint32_t n = e & 1023;
            const int32_t diff = (int32_t)((uint32_t)y << 22) - (int32_t)(e >> 10);
            const uint32_t d = (uint32_t)(diff >> 6) * t.dt[n];
            e += ((d << 3) & ~1023u) + (n < 255);
        }
        train16(xs, &vA[(size_t)selA * 16], ((y << 12) - pA) * H50_MIX_LR);
        train16(xs, &vB[(size_t)selB * 16], ((y << 12) - pB) * H50_MIX_LR);
        a1.update(y, H50_APM_RATE);
        a2.update(y, H50_APM_RATE);
#if H50_APM3
        a3.update(y, H50_APM_RATE);
#endif
        advance(y);
    }
#else
    inline int predict() {
        const Tables &t = T();
        for (int k = 0; k < NCTX; ++k) {
            const int s = cp[k][nib];
            sidx[k] = s;
            const int pk = (int)(sm[k][s] >> 20);
            x[k] = t.st[pk];
#if H50_LIN
            x[XL + k] = (pk - 2048) >> 2;
#endif
        }
        // match input
        int ms = 0;
        if (mlen > 0 && (((uint32_t)mbyte + 256) >> (8 - bitpos)) == c0) {
            const int eb = (mbyte >> (7 - bitpos)) & 1;
            const int lb = mlen < 16 ? (int)mlen : (mlen < 32 ? 16 + (int)(mlen - 16) / 4 : (mlen < 64 ? 20 + (int)(mlen - 32) / 8 : std::min(31, 24 + (int)(mlen - 64) / 64)));
            mctx = lb * 2 + eb;
            ms = 1 + (mlen >= 16) + (mlen >= 32);
            x[XM] = t.st[msm[mctx] >> 20];
        } else {
            mctx = 0;
            x[XM] = 0;
        }
        x[XB] = 256;
        for (int i = (H50_LIN ? XL + NCTX : XB + 1); i < NI; ++i) x[i] = 0;
        selA = (int)c0;
#if H50_SELB == 1
        selB = hit * 32 + ms * 8 + (int)bitpos;
#else
        selB = ms * 8 + (int)bitpos + 32 * (int)((c4 & 0xff) >= 'a' ? 1 : 0);
#endif
        selF = ms * 8 + (int)bitpos;
        const int32_t *wa = &wA[(size_t)selA * NI];
        const int32_t *wb = &wB[(size_t)selB * NI];
        int32_t sa = 0, sb = 0;
        for (int i = 0; i < NI; ++i) { sa += (x[i] * wa[i]) >> 8; sb += (x[i] * wb[i]) >> 8; }
        dA = sa >> 8; dB = sb >> 8;
        dA = std::max(-2047, std::min(2047, dA));
        dB = std::max(-2047, std::min(2047, dB));
        pA = squash(dA); pB = squash(dB);
#if H50_FINAL == 1
        {
            const int32_t *wf = &wF[(size_t)selF * 4];
            int64_t sf = (int64_t)dA * wf[0] + (int64_t)dB * wf[1] + (int64_t)256 * wf[2];
            int dF = (int)(sf >> 16);
            dF = std::max(-2047, std::min(2047, dF));
            pF = squash(dF);
            pmix = pF;
        }
#else
        pmix = squash((dA + dB) >> 1);
#endif
        const int c1 = (int)(c4 & 0xff);
#if H50_A1SMALL
        const int p1 = a1.pp(pmix, (int)c0 | (std::min(3, (int)hit) << 8));
        (void)c1;
#else
        const int p1 = a1.pp(pmix, (int)c0 | (c1 << 8));
#endif
        const int p2 = a2.pp(pmix, (int)((c0 ^ ha2) & ((1u << H50_A2BITS) - 1)));
#if H50_APM3
        const int p3 = a3.pp(pmix, mctx * 256 + (int)c0);
        int p = (pmix + p1 + p2 + p3 + 2) >> 2;
#else
        int p = (pmix * 2 + p1 + p2 * 1 + 2) >> 2;
        p = (p * 3 + p2 + 2) >> 2;
#endif
        pr = std::max(1, std::min(4095, p));
        return pr;
    }

    inline void update(int y) {
        const Tables &t = T();
        // state maps + states
        for (int k = 0; k < NCTX; ++k) {
            const int s = sidx[k];
            uint32_t &e = sm[k][s];
            const uint32_t n = e & 1023;
            const int p0 = (int)(e >> 10);
            if (n < H50_SM_LIM) ++e;
            e += (uint32_t)(((int64_t)(((y << 22) - p0) >> 3) * (int64_t)t.dt[n]) & ~(int64_t)1023);
            cp[k][nib] = t.nex[s][y];
        }
        if (mctx) {
            uint32_t &e = msm[mctx];
            const uint32_t n = e & 1023;
            const int p0 = (int)(e >> 10);
            if (n < 255) ++e;
            e += (uint32_t)(((int64_t)(((y << 22) - p0) >> 3) * (int64_t)t.dt[n]) & ~(int64_t)1023);
        }
        // mixers
        {
            const int errA = ((y << 12) - pA) * H50_MIX_LR;
            const int errB = ((y << 12) - pB) * H50_MIX_LR;
            int32_t *wa = &wA[(size_t)selA * NI];
            int32_t *wb = &wB[(size_t)selB * NI];
            for (int i = 0; i < NI; ++i) {
                wa[i] = std::max(-(1 << 20), std::min(1 << 20, wa[i] + ((x[i] * errA + 2048) >> 12)));
                wb[i] = std::max(-(1 << 20), std::min(1 << 20, wb[i] + ((x[i] * errB + 2048) >> 12)));
            }
#if H50_FINAL == 1
            const int errF = ((y << 12) - pF) * 2;
            int32_t *wf = &wF[(size_t)selF * 4];
            wf[0] += (dA * errF + 2048) >> 12;
            wf[1] += (dB * errF + 2048) >> 12;
            wf[2] += (256 * errF + 2048) >> 12;
#endif
        }
        a1.update(y, H50_APM_RATE);
        a2.update(y, H50_APM_RATE);
#if H50_APM3
        a3.update(y, H50_APM_RATE);
#endif
        advance(y);
    }
#endif

    H50_INLINE void advance(int y) {
        // advance bit state
        c0 = (c0 << 1) | (uint32_t)y;
        nib = (nib << 1) | (uint32_t)y;
        ++bitpos;
        if (bitpos == 8) {
            const uint32_t c = c0 & 0xff;
            c8 = (c8 << 8) | (c4 >> 24);
            c4 = (c4 << 8) | c;
            c0 = 1;
            bitpos = 0;
            nib = 1;
            ++pos;
            {
                const uint8_t *r2 = o2t.data() + (size_t)(c4 & 0xffff) * 17 * 16;
                for (int q = 0; q < 272; q += 64) __builtin_prefetch(r2 + q);
            }
            match_update_byte();
            byte_update_contexts();
            set_nibble_ptrs(0);
        } else if (bitpos == 4) {
            nib = 1;
            set_nibble_ptrs(1 + (c0 & 15));
        }
#if H50_SPECPF && H50_BUCKET
        else if (bitpos == 7) {
            // one bit left: prefetch the order-n buckets of both possible next bytes
            for (uint32_t b = 0; b < 2; ++b) {
                const uint32_t nc = ((c0 << 1) | b) & 0xff;
                const uint32_t n4 = (c4 << 8) | nc, n8 = (c8 << 8) | (c4 >> 24);
                const uint32_t k3 = hc(3, n4 & 0xffffff), k4 = hc(4, n4), k5 = hc(hc(5, n4), n8 & 0xffff);
                __builtin_prefetch(ht + (size_t)(k3 & ht_mask & ~1u) * 64);
                __builtin_prefetch(ht + (size_t)(k3 & ht_mask & ~1u) * 64 + 64);
                __builtin_prefetch(ht + (size_t)(k4 & ht_mask & ~1u) * 64);
                __builtin_prefetch(ht + (size_t)(k4 & ht_mask & ~1u) * 64 + 64);
                __builtin_prefetch(ht + (size_t)(k5 & ht_mask & ~1u) * 64);
                __builtin_prefetch(ht + (size_t)(k5 & ht_mask & ~1u) * 64 + 64);
                __builtin_prefetch(o2t.data() + (size_t)(n4 & 0xffff) * 17 * 16);
            }
        }
#endif
    }
};

// ------------------------------------------------------------ lane coding
inline void encode_lane(const uint8_t *in, size_t n, const Params &prm, std::vector<uint8_t> &out) {
    auto m = std::make_unique<Model>(prm);
    m->buf = in;
    Encoder enc;
    enc.out.reserve(n / 3 + 64);
    for (size_t i = 0; i < n; ++i) {
        const int c = in[i];
        for (int j = 7; j >= 0; --j) {
            const int y = (c >> j) & 1;
            enc.code(y, m->predict());
            m->update(y);
        }
    }
    enc.flush();
    out.swap(enc.out);
}

inline void decode_lane(const uint8_t *src, size_t srcn, size_t n, const Params &prm, uint8_t *outp) {
    auto m = std::make_unique<Model>(prm);
    m->buf = outp;
    Decoder dec;
    dec.init(src, srcn);
    for (size_t i = 0; i < n; ++i) {
        int c = 0;
        for (int j = 0; j < 8; ++j) {
            const int y = dec.code(m->predict());
            c = (c << 1) | y;
            if (j == 7) outp[i] = (uint8_t)c;  // must be visible before the byte update
            m->update(y);
        }
    }
}

// ------------------------------------------------------------ container
inline void put64(std::vector<uint8_t> &o, uint64_t v) {
    for (int i = 0; i < 8; ++i) o.push_back((uint8_t)(v >> (8 * i)));
}
inline uint64_t get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (8 * i);
    return v;
}

struct Options {
    int lanes = 8;
    int threads = 8;
    int ht_bits = 0;  // 0 = auto by lane size
    int wrt = 1;      // word transform: 0 off, 1 words, 2 words absorbing a leading space
    int backend = 1;  // 0: parallel context-mixing lanes, 1: one big BWT block + parallel QLFC segments,
                      // 2: one big BWT block + parallel context-mixing segments
    int lzp = 1;          // backend 1: LZP pre-pass before the BWT
    int lzp_min = 64;     // backend 1: LZP minimum match length
    int qsegs = 8;        // backend 1: number of parallel QLFC segments
    int dict_order = 0;   // word transform tier order: 0 by suffix, 1 by prefix, 2 by frequency
    int bwt_blocks = 1;   // backends 1/2: independent BWT blocks built in parallel (1 = whole input)
};

inline int auto_ht_bits(size_t lane_bytes) {
    // about 2 bytes of hashed table per input byte, 16 MB .. 256 MB
    int b = 18;
    while (b < 22 && ((size_t)64 << b) < lane_bytes * 2) ++b;
    return b;
}
inline int mm_bits_for(int ht_bits) { return std::min(22, std::max(16, ht_bits + 1)); }

template <class F>
inline void run_parallel(int jobs, int threads, F &&fn) {
    threads = std::max(1, std::min(threads, jobs));
    std::atomic<int> next{0};
    auto worker = [&]() {
        for (;;) {
            const int j = next.fetch_add(1);
            if (j >= jobs) break;
            fn(j);
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < threads; ++i) th.emplace_back(worker);
    worker();
    for (auto &t : th) t.join();
}

// ------------------------------------------------------------ BWT-output coder
// Context mixing over a BWT output segment: order-0/1/2 probability counters
// (order 1 at two adaptation rates), a run model that predicts a repeat of the
// previous byte with a strength learned per run length, two int16 SIMD mixers
// (selected by run length x bit position and by the partial byte) and two APMs.
#ifndef H50_BCM_R1F
#define H50_BCM_R1F 4
#endif
#ifndef H50_BCM_R1S
#define H50_BCM_R1S 7
#endif
#ifndef H50_BCM_R2
#define H50_BCM_R2 5
#endif
#ifndef H50_BCM_LR
#define H50_BCM_LR 4
#endif
#ifndef H50_BCM_T3
#define H50_BCM_T3 1
#endif

struct BcmModel {
    const Tables *tp = &T();
    std::vector<uint16_t> t1;  // [c1][c0][fast, slow]
    std::vector<uint16_t> t2;  // [hash(c2, c1) & 0xffff][c0]
    uint16_t t0[256];
    uint16_t trun[8][8];
    std::vector<uint16_t> t3;  // [c1][run bucket][c0]
    uint16_t *r3 = nullptr;
    std::vector<int16_t> wA, wB;
    alignas(16) int16_t xs[8];
    APM a1{8 * 256}, a2{65536};
    uint32_t c0 = 1, c1 = 0, c2 = 0, bitpos = 0, rl = 0, rlb = 0;
    int eb = -1;
    int selA = 0, selB = 0, pA = 2048, pB = 2048, pr = 2048;
    uint16_t *r1 = nullptr, *r2 = nullptr;

    BcmModel() {
        t1.assign((size_t)256 * 256 * 2, 32768);
        t2.assign((size_t)65536 * 256, 32768);
        t3.assign((size_t)256 * 8 * 256, 32768);
        for (auto &v : t0) v = 32768;
        for (auto &r : trun) for (auto &v : r) v = 49152;
        wA.assign((size_t)64 * 8, 0);
        wB.assign((size_t)256 * 8, 0);
        for (size_t i = 0; i < wA.size(); ++i) wA[i] = (i % 8) < 7 ? 2400 : 0;
        for (size_t i = 0; i < wB.size(); ++i) wB[i] = (i % 8) < 7 ? 2400 : 0;
        for (auto &v : xs) v = 0;
        set_rows();
    }
    static H50_INLINE int dot8(const int16_t *x, const int16_t *w) {
#if H50_HAVE_NEON
        const int16x8_t x0 = vld1q_s16(x), w0 = vld1q_s16(w);
        int32x4_t acc = vmull_s16(vget_low_s16(x0), vget_low_s16(w0));
        acc = vmlal_high_s16(acc, x0, w0);
        return vaddvq_s32(acc);
#else
        int s = 0;
        for (int i = 0; i < 8; ++i) s += x[i] * w[i];
        return s;
#endif
    }
    static H50_INLINE void train8(const int16_t *x, int16_t *w, int err) {
#if H50_HAVE_NEON
        vst1q_s16(w, vqaddq_s16(vld1q_s16(w), vqrdmulhq_s16(vld1q_s16(x), vdupq_n_s16((int16_t)err))));
#else
        for (int i = 0; i < 8; ++i) {
            const int d = (2 * x[i] * err + 32768) >> 16;
            w[i] = (int16_t)std::max(-32768, std::min(32767, w[i] + d));
        }
#endif
    }
    H50_INLINE void set_rows() {
        r1 = &t1[(size_t)c1 * 512];
        r3 = &t3[((size_t)c1 * 8 + rlb) * 256];
        r2 = &t2[(size_t)((hc(c2, c1) >> 16) & 0xffff) * 256];
        __builtin_prefetch(r2);
        __builtin_prefetch(r2 + 32);
        __builtin_prefetch(r2 + 64);
        __builtin_prefetch(r2 + 96);
        __builtin_prefetch(r2 + 128);
        __builtin_prefetch(r2 + 160);
        __builtin_prefetch(r2 + 192);
        __builtin_prefetch(r2 + 224);
    }
    H50_INLINE int predict() {
        const Tables &t = *tp;
        xs[0] = t.st[r1[c0 * 2] >> 4];
        xs[1] = t.st[r1[c0 * 2 + 1] >> 4];
        xs[2] = t.st[r2[c0] >> 4];
        xs[3] = t.st[t0[c0] >> 4];
        if (rl > 0 && ((c1 | 256) >> (8 - bitpos)) == c0) {
            eb = (int)((c1 >> (7 - bitpos)) & 1);
            const int s = t.st[trun[rlb][bitpos] >> 4];
            xs[4] = (int16_t)(eb ? s : -s);
        } else {
            eb = -1;
            xs[4] = 0;
        }
        xs[5] = 256;
#if H50_BCM_T3
        xs[6] = t.st[r3[c0] >> 4];
#endif
        selA = (int)(rlb * 8 + bitpos);
        selB = (int)c0;
        int dA = dot8(xs, &wA[(size_t)selA * 8]) >> 13;
        int dB = dot8(xs, &wB[(size_t)selB * 8]) >> 13;
        dA = std::max(-2047, std::min(2047, dA));
        dB = std::max(-2047, std::min(2047, dB));
        pA = t.sq[dA + 2048];
        pB = t.sq[dB + 2048];
        const int pm = t.sq[((dA + dB) >> 1) + 2048];
        const int p1 = a1.pp(pm, (int)(rlb * 256 + c0));
        const int p2 = a2.pp(pm, (int)(c1 * 256 + c0));
        const int p = (2 * pm + p1 + p2 + 2) >> 2;
        pr = std::max(1, std::min(4095, p));
        return pr;
    }
    H50_INLINE void update(int y) {
        uint16_t &f = r1[c0 * 2], &sl = r1[c0 * 2 + 1], &u2 = r2[c0], &u0 = t0[c0];
        const int tg = y ? 65535 : 0;
        f = (uint16_t)(f + ((tg - (int)f) >> H50_BCM_R1F));
        sl = (uint16_t)(sl + ((tg - (int)sl) >> H50_BCM_R1S));
        u2 = (uint16_t)(u2 + ((tg - (int)u2) >> H50_BCM_R2));
        u0 = (uint16_t)(u0 + ((tg - (int)u0) >> 6));
#if H50_BCM_T3
        r3[c0] = (uint16_t)(r3[c0] + ((tg - (int)r3[c0]) >> 5));
#endif
        if (eb >= 0) {
            uint16_t &r = trun[rlb][bitpos];
            r = (uint16_t)(r + (((y == eb) ? 65535 : 0) - (int)r) / 32);
        }
        train8(xs, &wA[(size_t)selA * 8], ((y << 12) - pA) * H50_BCM_LR);
        train8(xs, &wB[(size_t)selB * 8], ((y << 12) - pB) * H50_BCM_LR);
        a1.update(y, 6);
        a2.update(y, 6);
        c0 = (c0 << 1) | (uint32_t)y;
        if (++bitpos == 8) {
            const uint32_t c = c0 & 0xff;
            rl = (c == c1 && rl > 0) ? std::min<uint32_t>(rl + 1, 65535) : 1;
            rlb = rl <= 3 ? rl - 1 : (rl <= 5 ? 3 : (rl <= 8 ? 4 : (rl <= 15 ? 5 : (rl <= 31 ? 6 : 7))));
            c2 = c1;
            c1 = c;
            c0 = 1;
            bitpos = 0;
            set_rows();
        }
    }
};

inline void bcm_encode(const uint8_t *in, size_t n, std::vector<uint8_t> &out) {
    auto m = std::make_unique<BcmModel>();
    Encoder enc;
    enc.out.reserve(n / 3 + 64);
    for (size_t i = 0; i < n; ++i) {
        const int c = in[i];
        for (int j = 7; j >= 0; --j) {
            const int y = (c >> j) & 1;
            enc.code(y, m->predict());
            m->update(y);
        }
    }
    enc.flush();
    out.swap(enc.out);
}

inline void bcm_decode(const uint8_t *src, size_t srcn, uint8_t *out, size_t n) {
    auto m = std::make_unique<BcmModel>();
    Decoder dec;
    dec.init(src, srcn);
    for (size_t i = 0; i < n; ++i) {
        int c = 0;
        for (int j = 0; j < 8; ++j) {
            const int y = dec.code(m->predict());
            c = (c << 1) | y;
            m->update(y);
        }
        out[i] = (uint8_t)c;
    }
}

// One BWT block over `work`, its output coded in S parallel segments.
// Wire: u32 rate, u32 aux count, aux indexes, u32 S, S x u64 comp sizes, payloads.
static constexpr int kBcmSegments = 8;

inline bool bwt_bcm_encode(const uint8_t *work, size_t n, int threads, std::vector<uint8_t> &out) {
    using namespace pipr_bwt_detail;
    ForwardBwt fwd;
    if (!forward_bwt_parallel(work, n, threads, fwd)) return false;
    const int S = (int)std::max<size_t>(1, std::min<size_t>(kBcmSegments, n / ((size_t)1 << 16)));
    std::vector<std::vector<uint8_t>> seg((size_t)S);
    const size_t sl = n / (size_t)S;
    run_parallel(S, threads, [&](int s) {
        const size_t a = sl * (size_t)s, b = (s == S - 1) ? n : sl * (size_t)(s + 1);
        bcm_encode(fwd.L.data() + a, b - a, seg[(size_t)s]);
    });
    auto put32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) out.push_back((uint8_t)(v >> (8 * i))); };
    put32(fwd.rate);
    put32((uint32_t)fwd.aux.size());
    for (uint32_t v : fwd.aux) put32(v);
    put32((uint32_t)S);
    for (auto &v : seg) put64(out, v.size());
    for (auto &v : seg) out.insert(out.end(), v.begin(), v.end());
    return true;
}

inline bool bwt_bcm_decode(const uint8_t *a, size_t an, size_t n, int threads, std::vector<uint8_t> &out) {
    using namespace pipr_bwt_detail;
    auto get32 = [&](size_t q) { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= (uint32_t)a[q + i] << (8 * i); return v; };
    size_t p = 0;
    if (an < 8) return false;
    const uint32_t rate = get32(0);
    const uint32_t naux = get32(4);
    p = 8;
    if (naux > (an - p) / 4) return false;
    std::vector<uint32_t> aux((size_t)naux);
    for (size_t i = 0; i < aux.size(); ++i) aux[i] = get32(p + 4 * i);
    p += 4 * (size_t)naux;
    if (an < p + 4) return false;
    const int S = (int)get32(p);
    p += 4;
    if (S < 1 || S > 4096 || an < p + 8 * (size_t)S) return false;
    std::vector<size_t> sz((size_t)S), so((size_t)S);
    size_t tot = 0;
    for (int s = 0; s < S; ++s) { sz[(size_t)s] = (size_t)get64(a + p + 8 * (size_t)s); so[(size_t)s] = tot; tot += sz[(size_t)s]; }
    p += 8 * (size_t)S;
    if (tot > an - p) return false;
    std::vector<uint8_t> L(n);
    const size_t sl = n / (size_t)S;
    run_parallel(S, threads, [&](int s) {
        const size_t lo = sl * (size_t)s, hi = (s == S - 1) ? n : sl * (size_t)(s + 1);
        bcm_decode(a + p + so[(size_t)s], sz[(size_t)s], L.data() + lo, hi - lo);
    });
    out.assign(n, 0);
    return inverse_bwt_parallel(L.data(), n, rate, aux, out.data(), threads);
}

struct Stats {
    size_t coded_bytes = 0;   // total bytes after the word transform
    size_t dict_bytes = 0;    // compressed dictionary
    int lanes = 0;
    bool wrt = false;
};

// In a transformed lane the code and flag bytes are part of words; the escape is not.
inline void set_word_mask(Params &prm, const pipr_hwrt::Dict &d) {
    for (int c = 0; c < 256; ++c) {
        const bool letter = ((unsigned)(c - 'a') < 26u) || ((unsigned)(c - 'A') < 26u);
        prm.btype[c] = letter ? 1 : 0;
    }
    for (int i = 0; i < d.K; ++i) prm.btype[d.sym[i]] = (uint8_t)(i < d.A ? 3 : (i < d.A + d.B ? 4 : 5));
    prm.btype[d.CF] = 2;
    prm.btype[d.UF] = 2;
    prm.btype[d.NS] = 2;
    prm.btype[d.E] = 6;
    for (int c = 0; c < 256; ++c) prm.wordch[c] = (uint8_t)(prm.btype[c] >= 1 && prm.btype[c] <= 5);
}

inline bool compress(const uint8_t *in, size_t n, const Options &opt, std::vector<uint8_t> &out, Stats *stats = nullptr) {
    out.clear();
    out.insert(out.end(), {'H', '5', '0', 'A', 1, 0, 0, 0});
    put64(out, n);
    int L = std::max(1, std::min(opt.lanes, 64));
    const size_t min_lane = (size_t)1 << 20;
    while (L > 1 && n / (size_t)L < min_lane) --L;
    if (n == 0) { out[6] = 0; return true; }
    const size_t lane_sz = n / (size_t)L;
    Params prm;
    prm.ht_bits = opt.ht_bits ? opt.ht_bits : auto_ht_bits(lane_sz);
    prm.mm_bits = mm_bits_for(prm.ht_bits);
    out[6] = (uint8_t)L;
    out[7] = (uint8_t)prm.ht_bits;

    pipr_hwrt::Dict dict;
    bool use_wrt = false;
    if (opt.wrt && n >= ((size_t)64 << 10)) use_wrt = pipr_hwrt::build(in, n, dict, nullptr, (size_t)256 << 20, opt.threads, opt.wrt >= 2 ? 1 : 0, opt.dict_order);
    if (use_wrt) set_word_mask(prm, dict);
    if (use_wrt) {
        out[5] |= 1;
        const std::vector<uint8_t> ser = dict.serialize();
        Params dp;
        dp.ht_bits = 16;
        dp.mm_bits = 16;
        std::vector<uint8_t> ds;
        encode_lane(ser.data(), ser.size(), dp, ds);
        put64(out, ser.size());
        put64(out, ds.size());
        out.insert(out.end(), ds.begin(), ds.end());
        if (stats) stats->dict_bytes = ds.size() + 16;
    }

    if ((opt.backend == 1 || opt.backend == 2) && n < ((size_t)1 << 31) - ((size_t)1 << 20)) {
        // Word transform in L independent segments, concatenated, then one BWT block over
        // the whole transformed stream with parallel QLFC entropy segments.
        out[5] |= 2;
        out[7] = 0;
        std::vector<size_t> off((size_t)L + 1), coded((size_t)L);
        for (int l = 0; l < L; ++l) off[(size_t)l] = lane_sz * (size_t)l;
        off[(size_t)L] = n;
        std::vector<uint8_t> t;
        const uint8_t *work = in;
        size_t work_n = n;
        if (use_wrt) {
            std::vector<std::vector<uint8_t>> ts((size_t)L);
            run_parallel(L, opt.threads, [&](int l) {
                pipr_hwrt::encode(dict, in + off[(size_t)l], off[(size_t)l + 1] - off[(size_t)l], ts[(size_t)l]);
            });
            size_t tn = 0;
            for (int l = 0; l < L; ++l) { coded[(size_t)l] = ts[(size_t)l].size(); tn += coded[(size_t)l]; }
            t.reserve(tn);
            for (auto &v : ts) { t.insert(t.end(), v.begin(), v.end()); std::vector<uint8_t>().swap(v); }
            work = t.data();
            work_n = t.size();
        } else {
            for (int l = 0; l < L; ++l) coded[(size_t)l] = off[(size_t)l + 1] - off[(size_t)l];
        }
        // BWT blocks are groups of whole transform segments
        const int NB = std::max(1, std::min(opt.bwt_blocks, L));
        std::vector<size_t> boff((size_t)NB + 1, 0);
        for (int b = 0; b <= NB; ++b) {
            const int seg_end = (int)((int64_t)L * b / NB);
            size_t s0 = 0;
            for (int l = 0; l < seg_end; ++l) s0 += coded[(size_t)l];
            boff[(size_t)b] = s0;
        }
        if (opt.backend == 2) out[5] |= 4;
        std::vector<std::vector<uint8_t>> pay((size_t)NB);
        std::atomic<int> bad{0};
        const int inner = std::max(1, opt.threads / NB);
        run_parallel(NB, NB, [&](int b) {
            const uint8_t *bw = work + boff[(size_t)b];
            const size_t bn = boff[(size_t)b + 1] - boff[(size_t)b];
            if (opt.backend == 2) {
                if (!bwt_bcm_encode(bw, bn, inner, pay[(size_t)b])) bad = 1;
            } else {
                pipr_bwt::Options bo;
                bo.threads = inner;
                const int qs = std::max(1, opt.qsegs / NB);
                bo.entropy_segment = std::max<size_t>((size_t)4 << 20, (bn + (size_t)qs - 1) / (size_t)qs);
                bo.use_lzp = opt.lzp != 0;
                bo.lzp_min_len = opt.lzp_min;
                bo.allow_store_fallback = true;
                if (!pipr_bwt::compress(bw, bn, pay[(size_t)b], bo)) bad = 1;
            }
        });
        if (bad) return false;
        for (int l = 0; l < L; ++l) {
            put64(out, off[(size_t)l + 1] - off[(size_t)l]);
            put64(out, coded[(size_t)l]);
        }
        put64(out, (uint64_t)NB);
        for (auto &v : pay) put64(out, v.size());
        for (auto &v : pay) out.insert(out.end(), v.begin(), v.end());
        if (stats) { stats->coded_bytes = work_n; stats->lanes = L; stats->wrt = use_wrt; }
        return true;
    }

    std::vector<std::vector<uint8_t>> st((size_t)L);
    std::vector<size_t> off((size_t)L + 1), coded((size_t)L);
    for (int l = 0; l < L; ++l) off[(size_t)l] = lane_sz * (size_t)l;
    off[(size_t)L] = n;
    run_parallel(L, opt.threads, [&](int l) {
        const uint8_t *src = in + off[(size_t)l];
        const size_t sn = off[(size_t)l + 1] - off[(size_t)l];
        if (use_wrt) {
            std::vector<uint8_t> t;
            pipr_hwrt::encode(dict, src, sn, t);
            coded[(size_t)l] = t.size();
            encode_lane(t.data(), t.size(), prm, st[(size_t)l]);
        } else {
            coded[(size_t)l] = sn;
            encode_lane(src, sn, prm, st[(size_t)l]);
        }
    });
    size_t total = 0, ctot = 0;
    for (auto &s : st) total += s.size();
    for (auto c : coded) ctot += c;
    if (stats) { stats->coded_bytes = ctot; stats->lanes = L; stats->wrt = use_wrt; }
    if (out.size() + total + 24 * (size_t)L >= n) {  // incompressible: store
        out.resize(16);
        out[5] = 0;
        out[6] = 0;
        out.insert(out.end(), in, in + n);
        return true;
    }
    for (int l = 0; l < L; ++l) {
        put64(out, off[(size_t)l + 1] - off[(size_t)l]);
        put64(out, coded[(size_t)l]);
        put64(out, st[(size_t)l].size());
    }
    for (auto &s : st) out.insert(out.end(), s.begin(), s.end());
    return true;
}

// Decoder resource policy.  The BWT/BCM backend can encode very long constant
// runs in almost constant space (measured above 1.3 million:1 at 512 MiB), so
// its ratio ceiling is necessarily high; CM lanes are much tighter.  The
// absolute ceiling matches the encoder's BWT input limit instead of the old
// attacker-controlled 1 TiB upper bound.
#ifndef H50_DECODE_EXPANSION_BWT
#define H50_DECODE_EXPANSION_BWT (1u << 22)
#endif
#ifndef H50_DECODE_EXPANSION_CM
#define H50_DECODE_EXPANSION_CM 16384u
#endif
#ifndef H50_DECODE_OUTPUT_FLOOR
#define H50_DECODE_OUTPUT_FLOOR (1ull << 20)
#endif
#ifndef H50_DECODE_MAX_OUTPUT
#define H50_DECODE_MAX_OUTPUT (((uint64_t)1 << 31) - ((uint64_t)1 << 20))
#endif
#ifndef H50_DECODE_LANE_MEMORY_CAP
#define H50_DECODE_LANE_MEMORY_CAP (1ull << 28)
#endif

inline bool h50_output_plausible(uint64_t n, size_t compressed_len, bool bwt_backend) {
    const uint64_t ratio = bwt_backend ? H50_DECODE_EXPANSION_BWT : H50_DECODE_EXPANSION_CM;
    const uint64_t scaled = compressed_len > std::numeric_limits<uint64_t>::max() / ratio
        ? std::numeric_limits<uint64_t>::max() : (uint64_t)compressed_len * ratio;
    return n <= std::max<uint64_t>(H50_DECODE_OUTPUT_FLOOR, scaled) &&
           n <= H50_DECODE_MAX_OUTPUT && n <= (uint64_t)std::numeric_limits<size_t>::max();
}

inline int h50_decode_threads(int threads, int ht_bits) {
    const int mm = mm_bits_for(ht_bits);
    uint64_t per = (64ull << ht_bits) + (4ull << mm) + (32ull << 20);
    uint64_t width = per ? H50_DECODE_LANE_MEMORY_CAP / per : 1;
    if (!width) width = 1;
    const int64_t want = std::max(1, threads);
    const int64_t cap = (int64_t)std::min<uint64_t>(width, 64);
    return (int)std::max<int64_t>(1, std::min<int64_t>(want, cap));
}

inline bool decompress(const uint8_t *a, size_t an, int threads, std::vector<uint8_t> &out, std::string &err) {
    if (an < 16 || std::memcmp(a, "H50A", 4) != 0 || a[4] != 1) { err = "not an H50A stream"; return false; }
    const int flags = a[5];
    const int L = a[6];
    const uint64_t n = get64(a + 8);
    const bool bwt_backend = (flags & 2) != 0;
    if ((flags & ~7) || ((flags & 4) && !(flags & 2)) || L > 64 ||
        !h50_output_plausible(n, an, bwt_backend)) { err = "bad header"; return false; }
    if (L > 1 && n / (uint64_t)L < ((uint64_t)1 << 20)) { err = "implausible lane count"; return false; }
    if (L == 0) {
        if (n > (uint64_t)an - 16) { err = "truncated stored stream"; return false; }
        try { out.assign(a + 16, a + 16 + (size_t)n); } catch (const std::bad_alloc &) { err = "output allocation failed"; return false; }
        return true;
    }

    Params prm;
    prm.ht_bits = a[7];
    // Encoder-generated streams use 18..22 by size (callers may explicitly use
    // up to 24); 24 is therefore the hard decoder table bound rather than 26.
    if (!bwt_backend && (prm.ht_bits < 10 || prm.ht_bits > 24)) { err = "bad table size"; return false; }
    prm.mm_bits = mm_bits_for(prm.ht_bits);
    size_t p = 16;
    pipr_hwrt::Dict dict;
    const bool use_wrt = flags & 1;
    if (use_wrt) {
        if (an - p < 16) { err = "truncated dictionary"; return false; }
        const uint64_t dn = get64(a + p), dsz = get64(a + p + 8);
        p += 16;
        const uint64_t dscaled = dsz > UINT64_MAX / H50_DECODE_EXPANSION_CM
            ? UINT64_MAX : dsz * H50_DECODE_EXPANSION_CM;
        const uint64_t dcap = std::max<uint64_t>(H50_DECODE_OUTPUT_FLOOR, dscaled);
        if (dn > ((uint64_t)64 << 20) || dn > dcap || dsz > (uint64_t)an - p) { err = "bad dictionary block"; return false; }
        std::vector<uint8_t> ser;
        try { ser.resize((size_t)dn); } catch (const std::bad_alloc &) { err = "dictionary allocation failed"; return false; }
        Params dp;
        dp.ht_bits = 16;
        dp.mm_bits = 16;
        decode_lane(a + p, (size_t)dsz, (size_t)dn, dp, ser.data());
        p += (size_t)dsz;
        if (!dict.deserialize(ser.data(), ser.size())) { err = "corrupt dictionary"; return false; }
        set_word_mask(prm, dict);
    }

    if (bwt_backend) {
        if ((uint64_t)(an - p) < 16ull * (uint64_t)L + 8) { err = "truncated segment table"; return false; }
        std::vector<uint64_t> rn((size_t)L), cn((size_t)L), ro((size_t)L), co((size_t)L);
        uint64_t rsum = 0, csum = 0;
        for (int l = 0; l < L; ++l) {
            rn[(size_t)l] = get64(a + p); cn[(size_t)l] = get64(a + p + 8); p += 16;
            ro[(size_t)l] = rsum; co[(size_t)l] = csum;
            if (rn[(size_t)l] > n - rsum || cn[(size_t)l] > 2 * rn[(size_t)l] + 16 ||
                csum > UINT64_MAX - cn[(size_t)l]) { err = "corrupt segment table"; return false; }
            rsum += rn[(size_t)l]; csum += cn[(size_t)l];
        }
        if (rsum != n || an - p < 8 || (!use_wrt && csum != n)) { err = "corrupt segment table"; return false; }
        const uint64_t NB = get64(a + p);
        p += 8;
        if (NB < 1 || NB > (uint64_t)L || (uint64_t)(an - p) < 8 * NB) { err = "corrupt block table"; return false; }
        std::vector<uint64_t> bsz((size_t)NB), bpo((size_t)NB);
        uint64_t bt = 0;
        for (size_t b = 0; b < NB; ++b) {
            bsz[b] = get64(a + p + 8 * b);
            bpo[b] = bt;
            if (bsz[b] > UINT64_MAX - bt) { err = "corrupt block table"; return false; }
            bt += bsz[b];
        }
        p += 8 * (size_t)NB;
        if (bt > (uint64_t)(an - p)) { err = "corrupt block table"; return false; }
        try { out.assign((size_t)n, 0); } catch (const std::bad_alloc &) { err = "output allocation failed"; return false; }
        std::vector<std::vector<uint8_t>> tb((size_t)NB);
        std::atomic<int> bad{0};
        const int inner = std::max(1, threads / (int)NB);
        run_parallel((int)NB, threads, [&](int b) {
            try {
                const int s0 = (int)((int64_t)L * b / (int64_t)NB), s1 = (int)((int64_t)L * (b + 1) / (int64_t)NB);
                uint64_t want = 0;
                for (int l = s0; l < s1; ++l) {
                    if (want > csum - cn[(size_t)l]) { bad = 1; return; }
                    want += cn[(size_t)l];
                }
                std::vector<uint8_t> &t = tb[(size_t)b];
                if (flags & 4) {
                    if (!bwt_bcm_decode(a + p + bpo[(size_t)b], (size_t)bsz[(size_t)b], (size_t)want, inner, t)) { bad = 1; return; }
                } else {
                    std::string berr;
                    if (!pipr_bwt::decompress(a + p + bpo[(size_t)b], (size_t)bsz[(size_t)b], t, inner, &berr, std::max<uint64_t>(want, 1))) { bad = 1; return; }
                }
                if (t.size() != want) { bad = 1; return; }
                if (!use_wrt) { std::memcpy(out.data() + ro[(size_t)s0], t.data(), t.size()); return; }
                size_t q = 0;
                for (int l = s0; l < s1; ++l) {
                    const size_t li = (size_t)l;
                    if (!pipr_hwrt::decode(dict, t.data() + q, (size_t)cn[li], out.data() + ro[li], (size_t)rn[li])) bad = 1;
                    q += (size_t)cn[li];
                }
                std::vector<uint8_t>().swap(t);
            } catch (...) {
                bad = 2;
            }
        });
        if (bad) { err = bad == 2 ? "bwt block allocation failed" : "bwt block or word transform decode failed"; out.clear(); return false; }
        return true;
    }

    if ((uint64_t)(an - p) < 24ull * (uint64_t)L) { err = "truncated lane table"; return false; }
    std::vector<uint64_t> rn((size_t)L), cn((size_t)L), sn((size_t)L), so((size_t)L), ro((size_t)L);
    uint64_t rsum = 0, ssum = 0;
    for (int l = 0; l < L; ++l) {
        rn[(size_t)l] = get64(a + p); cn[(size_t)l] = get64(a + p + 8); sn[(size_t)l] = get64(a + p + 16); p += 24;
        ro[(size_t)l] = rsum;
        if (rn[(size_t)l] > n - rsum || cn[(size_t)l] > 2 * rn[(size_t)l] + 16) { err = "corrupt lane table"; return false; }
        rsum += rn[(size_t)l];
    }
    for (int l = 0; l < L; ++l) {
        so[(size_t)l] = p + ssum;
        if (sn[(size_t)l] > UINT64_MAX - ssum) { err = "corrupt lane table"; return false; }
        ssum += sn[(size_t)l];
    }
    if (rsum != n || ssum > (uint64_t)(an - p)) { err = "corrupt lane table"; return false; }
    try { out.assign((size_t)n, 0); } catch (const std::bad_alloc &) { err = "output allocation failed"; return false; }
    std::atomic<int> bad{0};
    const int lane_threads = h50_decode_threads(threads, prm.ht_bits);
    run_parallel(L, lane_threads, [&](int l) {
        try {
            const size_t li = (size_t)l;
            if (use_wrt) {
                std::vector<uint8_t> t((size_t)cn[li]);
                decode_lane(a + so[li], (size_t)sn[li], (size_t)cn[li], prm, t.data());
                if (!pipr_hwrt::decode(dict, t.data(), t.size(), out.data() + ro[li], (size_t)rn[li])) bad = 1;
            } else {
                decode_lane(a + so[li], (size_t)sn[li], (size_t)rn[li], prm, out.data() + ro[li]);
            }
        } catch (...) {
            bad = 2;
        }
    });
    if (bad) { err = bad == 2 ? "lane allocation failed" : "word transform decode failed"; out.clear(); return false; }
    return true;
}

}  // namespace pipr_hutter
