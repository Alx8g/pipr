// pipr_lcm.hpp -- Lockstep Context Mixing (LCM).
//
// A context-mixing compressor whose input is split into L contiguous lanes
// that are coded concurrently, one thread per lane, while all lanes share ONE
// set of hashed context tables and ONE match index.  Sharing stays
// deterministic because the shared state is read-only while lanes code:
//
//   repeat until every lane is done:
//     code phase   : every lane codes up to S bytes of its own segment, reading
//                    the shared tables as frozen at the last barrier and
//                    recording which buckets it would have updated.
//     barrier
//     commit phase : shared model m is owned by exactly one thread, which
//                    replays the recorded updates of lane 0, then lane 1, ...
//                    in byte order.  The match indexes are replayed the same way.
//     barrier
//
// The decoder runs the identical schedule, so every lane sees bit-identical
// model state.  Each lane learns from what every other lane coded up to the
// previous barrier, so the lanes behave like one model trained on the whole
// input instead of L cold models.  Small private state (order-0, mixers,
// APMs, match state maps, private recency tables) adapts immediately inside
// the lane; mixers and APMs are re-synced deterministically at every commit.
// All arithmetic is integer, so archives are portable across machines and
// thread timing.
//
// Container "LCM1" (little-endian):
//   0  4  magic "LCM1"
//   4  1  version (7)
//   5  1  lanes L (1..64; 0 = stored, raw bytes follow the header)
//   6  2  step S bytes per lane per round
//   8  8  coded length N (the WRT stream length when flag 0 is set)
//   16 1  table log2 in bits 0..5; bit 6 flags record ordering, bit 7 flags a pipr_wrt payload
//   17 64  packed WRT code lengths, 2 bits per byte (only with the WRT flag)
//   then 8*L stream lengths, then the L range-coder streams, then an
//   8-byte integrity hash of the original uncompressed bytes.

#pragma once

#include "pipr_wrt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif
#if defined(_WIN32)
#include <malloc.h>
#endif
#if defined(__ARM_NEON) && !defined(LCM_NO_NEON)
#define LCM_NEON 1  // -DLCM_NO_NEON builds the scalar reference paths
#include <arm_neon.h>
#endif

namespace pipr_lcm {

// ---------------------------------------------------------------- utilities
static inline uint32_t mix32(uint32_t h) {
    h ^= h >> 16; h *= 0x7feb352dU; h ^= h >> 15; h *= 0x846ca68bU; h ^= h >> 16;
    return h;
}
static inline uint32_t hcomb(uint32_t a, uint32_t b) { return mix32(a * 0x9E3779B1u + b + 0x7F4A7C15u); }

#ifndef LCM_RATE_K
#define LCM_RATE_K 1.0
#endif
#ifndef LCM_RATE_B
#define LCM_RATE_B 1.2
#endif
#ifndef LCM_PRATE_K   // counter rate of the private per-lane tables
#define LCM_PRATE_K 0.35
#endif
#ifndef LCM_PRATE_B
#define LCM_PRATE_B 1.1
#endif

struct Tabs {
    // Hot tables first: the code addresses them as base + index without offsets.
    uint16_t upd[2][65536];   // upd[bit][slot] = upd_slot_calc(slot, bit, rate)
    uint16_t pupd[2][65536];  // the same with the private-table rate prate
    int16_t sts[4096];        // sts[slot >> 4] = st[slot_p(slot)]
    int16_t st[4096];     // stretch(p12) in [-2047,2047]
    int16_t sq[4096];     // squash(d+2048) -> p12
    uint16_t rate[16];    // counter adaptation, Q16
    uint16_t prate[16];   // private-table counter adaptation, Q16
    Tabs() {
        for (int i = 0; i < 4096; ++i) {
            double d = (i - 2048) / 256.0;
            int v = (int)(4096.0 / (1.0 + std::exp(-d)));
            sq[i] = (int16_t)std::min(4095, std::max(1, v));
        }
        int pi = 0;
        for (int x = -2047; x <= 2047; ++x) {
            int v = sq[x + 2048];
            for (int j = pi; j <= v && j < 4096; ++j) st[j] = (int16_t)x;
            pi = std::max(pi, v + 1);
        }
        for (int j = pi; j < 4096; ++j) st[j] = 2047;
        for (int n = 0; n < 16; ++n) rate[n] = (uint16_t)std::min(65535.0, 65536.0 / (LCM_RATE_B + n * LCM_RATE_K));
        for (int n = 0; n < 16; ++n) prate[n] = (uint16_t)std::min(65535.0, 65536.0 / (LCM_PRATE_B + n * LCM_PRATE_K));
        for (int q = 0; q < 4096; ++q) sts[q] = st[q ^ 0x800];
        for (int bit = 0; bit < 2; ++bit)
            for (int s = 0; s < 65536; ++s) {
                upd[bit][s] = upd_slot_calc((uint16_t)s, bit, rate);
                pupd[bit][s] = upd_slot_calc((uint16_t)s, bit, prate);
            }
    }
    // Slot encoding: (p12 ^ 0x800) << 4 | n4, so an all-zero slot means p=0.5,
    // n=0.  That lets the big tables come from calloc (lazily zeroed pages).
    static uint16_t upd_slot_calc(uint16_t s, int bit, const uint16_t *rt) {
        int p = (s >> 4) ^ 0x800, n = s & 15;
        const int target = bit ? 4095 : 0;
        p += ((target - p) * (int)rt[n]) >> 16;
        if (p < 1) p = 1;
        if (p > 4095) p = 4095;
        if (n < 15) ++n;
        return (uint16_t)(((p ^ 0x800) << 4) | n);
    }
};
static const Tabs g_tabs;
static inline const Tabs &tabs() { return g_tabs; }
static inline int squash(int d) {
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    return tabs().sq[d + 2048];
}

#ifndef LCM_APMSYNC
#define LCM_APMSYNC 1
#endif
#ifndef LCM_DIRECT1
#define LCM_DIRECT1 1
#endif
#ifndef LCM_PW0
#define LCM_PW0 (1 << 13)
#endif
#ifndef LCM_MIX_LR
#define LCM_MIX_LR 10
#endif
#ifndef LCM_LRS       // mixer learning-rate boost early in the lane, L = 1
#define LCM_LRS 10
#endif
#ifndef LCM_LRSN      // the same boost when L > 1 (the synced mixers already learn L-fold)
#define LCM_LRSN 0
#endif
#ifndef LCM_APM_RATE
#define LCM_APM_RATE 5
#endif
#ifndef LCM_APM2U     // APM updates both interpolation buckets
#define LCM_APM2U 1
#endif
#ifndef LCM_A1M       // a1 keyed by the match-expected byte while the match agrees
#define LCM_A1M 1
#endif
#ifndef LCM_A2BITS    // a2 APM context bits
#define LCM_A2BITS 16
#endif
#ifndef LCM_BLEND     // 0: (pr+p1+2p2)/4, 2: (p1+3p2)/4
#define LCM_BLEND 2
#endif
#ifndef LCM_MIX3      // third mixer keyed by highest hit order x match bucket x bit position
#define LCM_MIX3 1
#endif
#ifndef LCM_FMIX      // learned final mixer over the mixer outputs, keyed by c0
#define LCM_FMIX 1
#endif
#ifndef LCM_FLR
#define LCM_FLR 4
#endif
#ifndef LCM_MM2       // second (long) match model minimum length, 0 = off
#define LCM_MM2 0   // second long-match model off (flag sweep: +0.02% bytes for -2.7% instructions)
#endif
#ifndef LCM_MINLEN
#define LCM_MINLEN 5
#endif
#ifndef LCM_HI        // extra high orders: 0 none, 3 = {12,16,24}
#define LCM_HI 3
#endif
#ifndef LCM_XCTX      // extra contexts bitmask: 1 sparse, 2 column, 16 word skip-bigram
#define LCM_XCTX 87
#endif
#ifndef LCM_SMSYNC    // replay-sync order-0 and match state maps across lanes
#define LCM_SMSYNC 0
#endif
#ifndef LCM_YOUNG     // young-counter duplicate input: counters seen <= this many times
#define LCM_YOUNG 8
#endif
#ifndef LCM_IND       // indirect contexts (bitmask): 1 order-1 history, 2 order-2 history
#define LCM_IND 3
#endif
#ifndef LCM_MIX4      // fourth mixer keyed by the byte before last x bit position
#define LCM_MIX4 1
#endif
#ifndef LCM_FMIX2     // second final mixer keyed by hit order x match bucket x bit position
#define LCM_FMIX2 1
#endif
#ifndef LCM_FASTMATCH // one is-match bit inside confirmed long matches
#define LCM_FASTMATCH 0
#endif
#ifndef LCM_FASTMIN
#define LCM_FASTMIN 32
#endif
#ifndef LCM_FASTTHR   // Q16 adaptive hit-rate threshold (62259 = 95%)
#define LCM_FASTTHR 62259
#endif

// ------------------------------------------------------------ range coder
// Carry-less binary arithmetic coder, 32-bit state, 16-bit probabilities.
// code_byte keeps the hot coder state in a local Reg (registers) for a byte.
struct Encoder {
    static constexpr bool kKnowsInput = true;   // the coded byte is known up front
    uint32_t x1 = 0, x2 = 0xffffffffu;
    std::vector<uint8_t> out;
    struct Reg { uint32_t x1, x2; };
    Reg load() const { return {x1, x2}; }
    void store(const Reg &r) { x1 = r.x1; x2 = r.x2; }
    inline int code(Reg &r, int bit, uint32_t p16) {  // p16 = P(bit==1) in [1,65535]
        const uint32_t xm = r.x1 + (uint32_t)(((uint64_t)(r.x2 - r.x1) * p16) >> 16);
        const uint32_t lo = bit ? r.x1 : xm + 1, hi = bit ? xm : r.x2;  // select, no branch
        r.x1 = lo; r.x2 = hi;
        while (((r.x1 ^ r.x2) & 0xff000000u) == 0) {
            out.push_back((uint8_t)(r.x2 >> 24));
            r.x1 <<= 8; r.x2 = (r.x2 << 8) | 255;
        }
        return bit;
    }
    void flush() { for (int i = 0; i < 4; ++i) { out.push_back((uint8_t)(x1 >> 24)); x1 <<= 8; } }
};
struct Decoder {
    static constexpr bool kKnowsInput = false;
    uint32_t x1 = 0, x2 = 0xffffffffu, x = 0;
    const uint8_t *p = nullptr, *e = nullptr;
    void init(const uint8_t *b, size_t n) {
        p = b; e = b + n;
        for (int i = 0; i < 4; ++i) x = (x << 8) | next();
    }
    inline uint32_t next() { return p < e ? *p++ : 0; }
    struct Reg { uint32_t x1, x2, x; const uint8_t *p; };
    Reg load() const { return {x1, x2, x, p}; }
    void store(const Reg &r) { x1 = r.x1; x2 = r.x2; x = r.x; p = r.p; }
    inline int code(Reg &r, int, uint32_t p16) {
        const uint32_t xm = r.x1 + (uint32_t)(((uint64_t)(r.x2 - r.x1) * p16) >> 16);
        const int bit = r.x <= xm;
        const uint32_t lo = bit ? r.x1 : xm + 1, hi = bit ? xm : r.x2;  // select, no branch
        r.x1 = lo; r.x2 = hi;
        while (((r.x1 ^ r.x2) & 0xff000000u) == 0) {
            r.x1 <<= 8; r.x2 = (r.x2 << 8) | 255; r.x = (r.x << 8) | (r.p < e ? *r.p++ : 0);
        }
        return bit;
    }
};

// ------------------------------------------------------------ model config
static constexpr int NHI = LCM_HI == 0 ? 0 : 3;
static constexpr int NXC = ((LCM_XCTX & 1) ? 1 : 0) + ((LCM_XCTX & 2) ? 1 : 0) + ((LCM_XCTX & 4) ? 1 : 0) +
                            ((LCM_XCTX & 8) ? 1 : 0) + ((LCM_XCTX & 16) ? 1 : 0) + ((LCM_XCTX & 32) ? 1 : 0) +
                            ((LCM_XCTX & 64) ? 1 : 0);
static constexpr int NIND = ((LCM_IND & 1) ? 1 : 0) + ((LCM_IND & 2) ? 1 : 0);
static constexpr int NM = 8 + NHI + NXC + NIND;  // shared hashed context models
static constexpr int NMP = (NM + 7) & ~7;  // NM padded to whole 8-lane vectors (key arrays)
// Model order: 0..5 orders 1,2,3,4,6,8; 6 word; 7 word bigram; then orders
// 12,16,24 (LCM_HI); then sparse, column, word skip-bigram (LCM_XCTX).
#ifndef LCM_PRIV_MASK
#define LCM_PRIV_MASK 0x00ff            // which contexts also get a private per-lane table
#endif
#ifndef LCM_PRIV_BITS
#define LCM_PRIV_BITS 12                // log2 buckets of each private table (small = recency cache)
#endif
#ifndef LCM_YMASK
#define LCM_YMASK 0x38ff                // which shared contexts get a young-counter duplicate input
#endif
static constexpr int NP = __builtin_popcount((LCM_PRIV_MASK) & ((1u << NM) - 1));
static constexpr int NY = LCM_YOUNG ? __builtin_popcount((LCM_YMASK) & ((1u << NM) - 1)) : 0;
static constexpr int XP = NM + 3;     // first private input
static constexpr int XY = XP + NP;    // first young-duplicate input
#ifndef LCM_PYOUNG    // young-counter duplicate inputs for the private tables too
#define LCM_PYOUNG 1
#endif
static constexpr int NPY = (LCM_PYOUNG != 0 && LCM_YOUNG != 0) ? NP : 0;
static constexpr int XPY = XY + NY;   // first private young-duplicate input
static constexpr int XM2 = XPY + NPY; // second match model input
static constexpr int NUSED = XM2 + (LCM_MM2 ? 1 : 0);
static constexpr int NIN = (NUSED + 3) & ~3;  // mixer inputs (padded)
static constexpr int MINLEN = LCM_MINLEN;     // match model minimum length
static constexpr int mask_pick(uint32_t mask, int k) {
    int c = 0;
    for (int m = 0; m < NM; ++m) if ((mask >> m) & 1) { if (c == k) return m; ++c; }
    return 0;
}
static constexpr int pm_of(int k) { return mask_pick(LCM_PRIV_MASK, k); }
static constexpr int ym_of(int k) { return mask_pick(LCM_YMASK, k); }
// Positions of optional extra contexts in model order (sparse, column,
// bracket-stack, tag, independent-delimiter-depth, word skip, word trigram).
static constexpr int XC_BASE = 8 + NHI;
static constexpr int XC_BRK = XC_BASE + ((LCM_XCTX & 1) ? 1 : 0) + ((LCM_XCTX & 2) ? 1 : 0);
static constexpr int XC_TAG = XC_BRK + ((LCM_XCTX & 4) ? 1 : 0);
static constexpr int XC_DEP = XC_TAG + ((LCM_XCTX & 8) ? 1 : 0);
#ifndef LCM_TAB_CAP_HIGH
#define LCM_TAB_CAP_HIGH 25
#endif
#ifndef LCM_TAB_CAP_BRK
#define LCM_TAB_CAP_BRK 20
#endif
#ifndef LCM_TAB_CAP_DEP
#define LCM_TAB_CAP_DEP 20
#endif
#ifndef LCM_TAB25_MASK
#define LCM_TAB25_MASK 2032u
#endif
static constexpr int tab_cap(int m) {
    if (m == 0) return 13;
    if (m == 1) return 17;
    if ((LCM_XCTX & 4) && m == XC_BRK) return LCM_TAB_CAP_BRK;
    if ((LCM_XCTX & 64) && m == XC_DEP) return LCM_TAB_CAP_DEP;
    if (LCM_TAB_CAP_HIGH > 24 && !((LCM_TAB25_MASK >> m) & 1u)) return 24;
    return LCM_TAB_CAP_HIGH;
}
// order level of model m for the order-hit mixer selector (0 = not an order model)
static constexpr int ord_level(int m) {
    return m < 6 ? m + 1 : (m < 8 ? 0 : (m < 8 + NHI ? 7 + (m - 8) : 0));
}
static constexpr int NORD = 8 + NHI;  // ord values 0..7+NHI

// Mixer weight rows, contiguous so one sync covers all of them.
static constexpr int R_W1 = 0;                   // keyed by c0
static constexpr int R_W2 = 256;                 // keyed by match bucket x c1
static constexpr int NW3 = LCM_MIX3 ? NORD * 4 * 8 : 0;
static constexpr int R_W3 = R_W2 + 1024;         // keyed by hit order x match bucket x bp
static constexpr int R_W4 = R_W3 + NW3;          // keyed by c2 x bp (LCM_MIX4)
static constexpr int NW4 = LCM_MIX4 ? 2048 : 0;
static constexpr int R_WF = R_W4 + NW4;          // final mixer, keyed by c0 (FW used columns)
static constexpr int R_WF2 = R_WF + (LCM_FMIX ? 256 : 0);  // second final mixer (LCM_FMIX2)
static constexpr int NR = R_WF2 + ((LCM_FMIX && LCM_FMIX2) ? NORD * 4 * 8 : 0);
static constexpr int FW = 4 + (LCM_MIX4 ? 1 : 0);
static constexpr int NMX = 2 + (LCM_MIX3 ? 1 : 0) + (LCM_MIX4 ? 1 : 0);  // mixers feeding the final mixer

// Slot encoding: see Tabs::upd_slot_calc.
static inline int slot_p(uint16_t s) { return (s >> 4) ^ 0x800; }
static inline int slot_n(uint16_t s) { return s & 15; }
static inline uint16_t upd_slot(uint16_t s, int bit) { return g_tabs.upd[bit][s]; }
static inline uint16_t upd_pslot(uint16_t s, int bit) { return g_tabs.pupd[bit][s]; }

// A bucket holds the 15-node binary tree of one nibble under one context.
// s[0] = 16-bit tag (0 = empty); s[1..15] = slots.
struct alignas(32) Bucket { uint16_t s[16]; };
static const Bucket kEmpty{};

struct Table {
    Bucket *b = nullptr;
    void *raw = nullptr;   // calloc block; b is it rounded up to 64 bytes
    uint32_t shift = 32;   // index = h >> shift
    void init(int bits) {
        // calloc keeps lazily zeroed pages, but glibc only guarantees 16-byte
        // alignment and Bucket is alignas(32) (vector loads), so align by hand.
        raw = std::calloc(((size_t)1 << bits) * sizeof(Bucket) + 64, 1);
        if (!raw) throw std::bad_alloc();
        b = (Bucket *)(((uintptr_t)raw + 63) & ~(uintptr_t)63);
        shift = 32 - bits;
    }
    ~Table() { std::free(raw); }
    static inline uint16_t tag_of(uint32_t h) { return (uint16_t)(((h * 0x2545F491u) >> 16) | 1u); }
    inline uint32_t index(uint32_t h) const { return (h >> shift) & ~1u; }
    // ix = index(h), tag = tag_of(h); computed once per lookup by make_keys.
    inline const Bucket *find(uint32_t ix, uint16_t tag) const {
        const Bucket *p = b + ix;
        if (p[0].s[0] == tag) return &p[0];
        if (p[1].s[0] == tag) return &p[1];
        return &kEmpty;
    }
    inline Bucket *find_ins(uint32_t ix, uint16_t tag) {
        Bucket *p = b + ix;
        const uint16_t t0 = p[0].s[0], t1 = p[1].s[0];
        if ((t0 == tag) | (t1 == tag)) return t0 == tag ? &p[0] : &p[1];  // one branch
        Bucket *v = (slot_n(p[0].s[1]) <= slot_n(p[1].s[1])) ? &p[0] : &p[1];
        std::memset(v, 0, sizeof(Bucket));
        v->s[0] = tag;
        return v;
    }
};

struct Shared {
    bool nest = false;
    Table t[NM];
    alignas(16) int32_t nshift[NMP] = {};  // -t[m].shift, for vector shifts (0 in the padding)
    uint32_t *midx = nullptr;   // match index: hash(last MINLEN bytes) -> pos
    uint32_t *midx2 = nullptr;  // long match index: hash(last LCM_MM2 bytes) -> pos
    uint32_t mmask = 0;
    void init(int bits, int mbits) {
        for (int m = 0; m < NM; ++m) t[m].init(std::min(bits, tab_cap(m)));
        for (int m = 0; m < NM; ++m) nshift[m] = -(int32_t)t[m].shift;
        midx = (uint32_t *)std::calloc((size_t)1 << mbits, sizeof(uint32_t));
        if (!midx) throw std::bad_alloc();
        if (LCM_MM2) {
            midx2 = (uint32_t *)std::calloc((size_t)1 << mbits, sizeof(uint32_t));
            if (!midx2) throw std::bad_alloc();
        }
        mmask = (1u << mbits) - 1;
    }
    ~Shared() { std::free(midx); std::free(midx2); }
};

// Mixer kernels (exact integer; NEON path computes the same values as scalar).
#if defined(__aarch64__)
#include <arm_neon.h>
static inline int64_t dot_nin(const int *x, const int32_t *w) {
    int64x2_t a0 = vdupq_n_s64(0), a1 = vdupq_n_s64(0);
    for (int i = 0; i < NIN; i += 4) {
        const int32x4_t xv = vld1q_s32(x + i), wv = vld1q_s32(w + i);
        a0 = vmlal_s32(a0, vget_low_s32(xv), vget_low_s32(wv));
        a1 = vmlal_high_s32(a1, xv, wv);
    }
    return vaddvq_s64(vaddq_s64(a0, a1));
}
static inline void train_nin(const int *x, int32_t *w, int e) {
    const int32x4_t ev = vdupq_n_s32(e), rv = vdupq_n_s32(0x8000);
    for (int i = 0; i < NIN; i += 4) {
        const int32x4_t xv = vld1q_s32(x + i), wv = vld1q_s32(w + i);
        vst1q_s32(w + i, vaddq_s32(wv, vshrq_n_s32(vmlaq_s32(rv, xv, ev), 16)));
    }
}
// Three dot products over one pass of x (exact int64 sums: integer addition is
// associative, so the result equals three separate scalar loops).
static inline void dot3_nin(const int *x, const int32_t *wa, const int32_t *wb, const int32_t *wc,
                            int64_t &da, int64_t &db, int64_t &dc) {
    int64x2_t a0 = vdupq_n_s64(0), a1 = vdupq_n_s64(0), b0 = vdupq_n_s64(0), b1 = vdupq_n_s64(0);
    int64x2_t c0 = vdupq_n_s64(0), c1 = vdupq_n_s64(0);
#pragma clang loop unroll(full)
    for (int i = 0; i < NIN; i += 4) {
        const int32x4_t xv = vld1q_s32(x + i);
        const int32x4_t av = vld1q_s32(wa + i), bv = vld1q_s32(wb + i), cv = vld1q_s32(wc + i);
        a0 = vmlal_s32(a0, vget_low_s32(xv), vget_low_s32(av)); a1 = vmlal_high_s32(a1, xv, av);
        b0 = vmlal_s32(b0, vget_low_s32(xv), vget_low_s32(bv)); b1 = vmlal_high_s32(b1, xv, bv);
        c0 = vmlal_s32(c0, vget_low_s32(xv), vget_low_s32(cv)); c1 = vmlal_high_s32(c1, xv, cv);
    }
    da = vaddvq_s64(vaddq_s64(a0, a1));
    db = vaddvq_s64(vaddq_s64(b0, b1));
    dc = vaddvq_s64(vaddq_s64(c0, c1));
}
// w += (x*e + 0x8000) >> 16 for three rows: one rounding shift-right-accumulate
// (SRSRA) per vector.  |x| <= 2047 and |e| <= 4095*LR, so x*e fits int32 and
// the rounding equals the scalar code's.
static inline void train3_nin(const int *x, int32_t *wa, int ea, int32_t *wb, int eb, int32_t *wc, int ec) {
#pragma clang loop unroll(full)
    for (int i = 0; i < NIN; i += 4) {
        const int32x4_t xv = vld1q_s32(x + i);
        vst1q_s32(wa + i, vrsraq_n_s32(vld1q_s32(wa + i), vmulq_n_s32(xv, ea), 16));
        vst1q_s32(wb + i, vrsraq_n_s32(vld1q_s32(wb + i), vmulq_n_s32(xv, eb), 16));
        vst1q_s32(wc + i, vrsraq_n_s32(vld1q_s32(wc + i), vmulq_n_s32(xv, ec), 16));
    }
}
// Four dot products over one pass of x (the fourth mixer fused in).
__attribute__((always_inline)) static inline void dot4_nin(const int *x, const int32_t *wa, const int32_t *wb, const int32_t *wc, const int32_t *wd,
                            int64_t &da, int64_t &db, int64_t &dc, int64_t &dd) {
    // two accumulator sets (even / odd vectors) halve the dependent SMLAL chains;
    // int64 addition is associative, so the sums are unchanged.
    int64x2_t a[4], b[4], c[4], d[4];
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) a[q] = b[q] = c[q] = d[q] = vdupq_n_s64(0);
#pragma clang loop unroll(full)
    for (int i = 0; i < NIN; i += 4) {
        const int o = ((i >> 2) & 1) * 2;
        const int32x4_t xv = vld1q_s32(x + i);
        const int32x4_t av = vld1q_s32(wa + i), bv = vld1q_s32(wb + i), cv = vld1q_s32(wc + i), dv = vld1q_s32(wd + i);
        a[o] = vmlal_s32(a[o], vget_low_s32(xv), vget_low_s32(av)); a[o + 1] = vmlal_high_s32(a[o + 1], xv, av);
        b[o] = vmlal_s32(b[o], vget_low_s32(xv), vget_low_s32(bv)); b[o + 1] = vmlal_high_s32(b[o + 1], xv, bv);
        c[o] = vmlal_s32(c[o], vget_low_s32(xv), vget_low_s32(cv)); c[o + 1] = vmlal_high_s32(c[o + 1], xv, cv);
        d[o] = vmlal_s32(d[o], vget_low_s32(xv), vget_low_s32(dv)); d[o + 1] = vmlal_high_s32(d[o + 1], xv, dv);
    }
    da = vaddvq_s64(vaddq_s64(vaddq_s64(a[0], a[1]), vaddq_s64(a[2], a[3])));
    db = vaddvq_s64(vaddq_s64(vaddq_s64(b[0], b[1]), vaddq_s64(b[2], b[3])));
    dc = vaddvq_s64(vaddq_s64(vaddq_s64(c[0], c[1]), vaddq_s64(c[2], c[3])));
    dd = vaddvq_s64(vaddq_s64(vaddq_s64(d[0], d[1]), vaddq_s64(d[2], d[3])));
}
__attribute__((always_inline)) static inline void train4_nin(const int *x, int32_t *wa, int ea, int32_t *wb, int eb, int32_t *wc, int ec,
                              int32_t *wd, int ed) {
#pragma clang loop unroll(full)
    for (int i = 0; i < NIN; i += 4) {
        const int32x4_t xv = vld1q_s32(x + i);
        vst1q_s32(wa + i, vrsraq_n_s32(vld1q_s32(wa + i), vmulq_n_s32(xv, ea), 16));
        vst1q_s32(wb + i, vrsraq_n_s32(vld1q_s32(wb + i), vmulq_n_s32(xv, eb), 16));
        vst1q_s32(wc + i, vrsraq_n_s32(vld1q_s32(wc + i), vmulq_n_s32(xv, ec), 16));
        vst1q_s32(wd + i, vrsraq_n_s32(vld1q_s32(wd + i), vmulq_n_s32(xv, ed), 16));
    }
}
#define LCM_HAVE4 1
#else
static inline void dot3_nin(const int *x, const int32_t *wa, const int32_t *wb, const int32_t *wc,
                            int64_t &da, int64_t &db, int64_t &dc) {
    da = db = dc = 0;
    for (int i = 0; i < NIN; ++i) { da += (int64_t)x[i] * wa[i]; db += (int64_t)x[i] * wb[i]; dc += (int64_t)x[i] * wc[i]; }
}
static inline void train3_nin(const int *x, int32_t *wa, int ea, int32_t *wb, int eb, int32_t *wc, int ec) {
    for (int i = 0; i < NIN; ++i) {
        wa[i] += (x[i] * ea + 0x8000) >> 16;
        wb[i] += (x[i] * eb + 0x8000) >> 16;
        wc[i] += (x[i] * ec + 0x8000) >> 16;
    }
}
static inline int64_t dot_nin(const int *x, const int32_t *w) {
    int64_t d = 0;
    for (int i = 0; i < NIN; ++i) d += (int64_t)x[i] * w[i];
    return d;
}
static inline void train_nin(const int *x, int32_t *w, int e) {
    for (int i = 0; i < NIN; ++i) w[i] += (x[i] * e + 0x8000) >> 16;
}
#endif

// APM / SSE stage (interpolating, 33 buckets per context).  An update index
// packs base (23 bits) and, with LCM_APM2U, the interpolation weight (7 bits);
// both touched entries lie in the same 33-entry row.
struct APM {
    std::vector<uint16_t> t;
    explicit APM(int n) {
        uint16_t row[33];
        for (int j = 0; j < 33; ++j) row[j] = (uint16_t)(squash((j - 16) * 128) * 16);
        t.resize((size_t)n * 33);
        for (int i = 0; i < n; ++i) std::memcpy(&t[(size_t)i * 33], row, sizeof(row));
    }
    inline int pp(int pr, uint32_t cx, uint32_t &idx) {
        const int s = tabs().st[pr] + 2048;
        const int lo = s >> 7, w = s & 127;
        const uint32_t base = cx * 33 + (uint32_t)lo;
#if LCM_APM2U
        idx = base | ((uint32_t)w << 23);
#else
        idx = base + (uint32_t)(w >> 6);
#endif
        return (t[base] * (128 - w) + t[base + 1] * w) >> 11;
    }
    inline void update(int bit, uint32_t idx) {
#if LCM_APM2U
        const uint32_t base = idx & 0x7fffffu;
        const int w = (int)((idx >> 23) & 127);
        const int g2 = bit ? 65535 : 0;
        t[base] = (uint16_t)std::clamp((int)t[base] + (((g2 - (int)t[base]) * (128 - w)) >> (LCM_APM_RATE + 7)), 0, 65535);
        t[base + 1] = (uint16_t)std::clamp((int)t[base + 1] + (((g2 - (int)t[base + 1]) * w) >> (LCM_APM_RATE + 7)), 0, 65535);
#else
        const int g = (bit << 16) + (bit << LCM_APM_RATE) - bit - bit;
        t[idx] = (uint16_t)(t[idx] + ((g - (int)t[idx]) >> LCM_APM_RATE));
#endif
    }
    static inline uint32_t base_of(uint32_t idx) { return LCM_APM2U ? (idx & 0x7fffffu) : idx; }
};
static constexpr int A1N = LCM_A1M ? 131072 : 65536;
static constexpr int A2N = 1 << LCM_A2BITS;
// APM sync works on AQ fixed row slices (slice of row cx = cx >> AQS_n), so a
// lane files each update under its slice and a commit task reads only its own.
static constexpr int AQ = 32;
static constexpr int ilog2c(int v) { return v <= 1 ? 0 : 1 + ilog2c(v >> 1); }
static_assert((A1N & (A1N - 1)) == 0 && (A2N & (A2N - 1)) == 0 && A1N >= AQ && A2N >= AQ, "APM rows");
static constexpr int AQS1 = ilog2c(A1N) - ilog2c(AQ), AQS2 = ilog2c(A2N) - ilog2c(AQ);

static constexpr size_t NWM = (size_t)NR * NIN;
static inline void init_w(int32_t *w) {
    for (int r = 0; r < NR; ++r)
        for (int i = 0; i < NIN; ++i) {
            int32_t v;
            if (r >= R_WF) v = i < NMX ? 65536 / NMX : 0;
            else v = (i < NM + 2) ? (1 << 14) : (i >= XP && i < XP + NP) ? LCM_PW0 : 0;
            w[(size_t)r * NIN + i] = v;
        }
}

// Shared-table bucket address of every model for one nibble: pair index and tag.
struct alignas(16) Keys {
    uint32_t ix[NMP];
    uint16_t tg[NMP];
};
// Everything one nibble's lookups need: shared keys, the bucket hash (overlay
// key), the pair index in each model's private table (same tag) and the
// overlay start slot (before masking).
struct alignas(16) NKeys {
    Keys k;
    uint32_t hb[NMP];
    uint32_t pix[NMP];
    uint32_t os[NMP];
};
#if defined(LCM_NEON)
// Lane-wise mix32 and hcomb (same uint32 arithmetic as the scalar versions).
static inline uint32x4_t mix32v(uint32x4_t h) {
    h = veorq_u32(h, vshrq_n_u32(h, 16)); h = vmulq_n_u32(h, 0x7feb352dU);
    h = veorq_u32(h, vshrq_n_u32(h, 15)); h = vmulq_n_u32(h, 0x846ca68bU);
    return veorq_u32(h, vshrq_n_u32(h, 16));
}
static inline uint32x4_t hcombv(uint32x4_t a, uint32x4_t b) {
    return mix32v(vaddq_u32(vmlaq_n_u32(b, a, 0x9E3779B1u), vdupq_n_u32(0x7F4A7C15u)));
}
#endif
// Keys of hb = hcomb(h[m], v) for every model (v == 0: hb = h[m] itself).
// pns[m] = -shift of model m's private table (0 when it has none).
static inline void make_keys(const Shared &sh, const int32_t *pns, const uint32_t *h, uint32_t v, NKeys &k) {
#if defined(LCM_NEON)
    // Padding lanes (m >= NM) compute unused values from h[m] (kept zero).
    const uint32x4_t even = vdupq_n_u32(~1u), one = vdupq_n_u32(1);
    uint16x4_t tg[NMP / 4];
#pragma clang loop unroll(full)
    for (int g = 0; g < NMP / 4; ++g) {
        uint32x4_t hv = vld1q_u32(h + 4 * g);
        if (v) hv = hcombv(hv, vdupq_n_u32(v));
        vst1q_u32(k.hb + 4 * g, hv);
        vst1q_u32(k.k.ix + 4 * g, vandq_u32(vshlq_u32(hv, vld1q_s32(sh.nshift + 4 * g)), even));
        vst1q_u32(k.pix + 4 * g, vandq_u32(vshlq_u32(hv, vld1q_s32(pns + 4 * g)), even));
        tg[g] = vmovn_u32(vorrq_u32(vshrq_n_u32(vmulq_n_u32(hv, 0x2545F491u), 16), one));
        const uint32x4_t om = {(uint32_t)(4 * g) * 0x9E3779B1u, (uint32_t)(4 * g + 1) * 0x9E3779B1u,
                               (uint32_t)(4 * g + 2) * 0x9E3779B1u, (uint32_t)(4 * g + 3) * 0x9E3779B1u};
        vst1q_u32(k.os + 4 * g, vshrq_n_u32(vmulq_n_u32(veorq_u32(hv, om), 0x2C1B3C6Du), 7));
    }
#pragma clang loop unroll(full)
    for (int g = 0; g < NMP / 4; g += 2) vst1q_u16(k.k.tg + 4 * g, vcombine_u16(tg[g], tg[g + 1]));
    static_assert(NMP % 8 == 0, "tags are stored 8 at a time");
#else
    for (int m = 0; m < NM; ++m) {
        const uint32_t hb = v ? hcomb(h[m], v) : h[m];
        k.hb[m] = hb;
        k.k.ix[m] = sh.t[m].index(hb);
        k.pix[m] = (hb >> (uint32_t)(-pns[m])) & ~1u;
        k.k.tg[m] = Table::tag_of(hb);
        k.os[m] = ((hb ^ ((uint32_t)m * 0x9E3779B1u)) * 0x2C1B3C6Du) >> 7;
    }
#endif
}

// One record per coded byte: the bucket keys the commit must replay.
struct Rec {
    uint32_t h[NMP] = {};  // pre-byte model hashes; nibble keys are rebuilt in the commit
    uint8_t byte = 0;
    uint8_t skip = 0;      // confirmed-match hit: no hashed-model updates were coded
};

// ------------------------------------------------------------------- lane
// General bracket nesting state for round/square/curly delimiters.  Angle
// brackets are intentionally left to the byte/tag contexts: in markup they do
// not nest one-per-byte in the same way.  The stack is only a small depth-capped
// summary, but it is exactly reproducible in encoder and decoder.
struct Brk {
    uint32_t depth = 0, top = 0, bad = 0, over = 0;
    uint64_t stack = 0;
    uint8_t idepth[4] = {};
    static inline int open_type(uint8_t c) { return c == '(' ? 1 : c == '[' ? 2 : c == '{' ? 3 : 0; }
    static inline int close_type(uint8_t c) { return c == ')' ? 1 : c == ']' ? 2 : c == '}' ? 3 : 0; }
    inline void update(uint8_t c) {
        if (const int t = open_type(c)) {
            if (idepth[t] < 15) ++idepth[t];
            if (depth < 15) {
                stack |= (uint64_t)t << (4u * depth);
                ++depth;
                top = (uint32_t)t;
            } else over = 1;
        } else if (const int t = close_type(c)) {
            if (idepth[t]) --idepth[t];
            if (depth && top == (uint32_t)t) {
                --depth;
                stack &= depth ? (~0ull >> (64u - 4u * depth)) : 0ull;
                top = depth ? (uint32_t)((stack >> (4u * (depth - 1u))) & 15u) : 0u;
            } else if (bad < 3) ++bad;
        }
    }
    inline uint32_t key() const { return depth | (top << 4) | (bad << 8) | (over << 10); }
    inline uint32_t ikey() const { return (uint32_t)idepth[1] | ((uint32_t)idepth[2] << 4) | ((uint32_t)idepth[3] << 8); }
};

// Compact general angle-markup nesting state.  Tag names are learned purely
// from the byte stream: alnum/underscore/colon/hyphen bytes after '<' form a
// name, whitespace or '>' ends it, '/' before the name marks a close and '/'
// before '>' marks an empty element.  Only a 16-bit hash of each open name is
// kept; collisions simply become hash collisions in the downstream context.
// Append-only uint32 buffer for the per-step APM records: push is one compare
// and one store (std::vector::push_back set up its slow path on every call).
inline thread_local bool u32buf_alloc_failed = false;
struct U32Buf {
    uint32_t *d = nullptr;
    uint32_t n = 0, cap = 0;
    U32Buf() = default;
    U32Buf(const U32Buf &) = delete;
    U32Buf &operator=(const U32Buf &) = delete;
    ~U32Buf() { std::free(d); }
    inline void clear() { n = 0; }
    inline void push_back(uint32_t v) {
        if (__builtin_expect(n == cap, 0)) grow();
        if (__builtin_expect(u32buf_alloc_failed, 0)) return;  // caller aborts at the next lockstep barrier
        d[n++] = v;
    }
    __attribute__((noinline)) void grow() {
        const uint32_t nc = cap ? cap * 2 : 256;
        void *nd = std::realloc(d, (size_t)nc * sizeof(uint32_t));
        if (!nd) { u32buf_alloc_failed = true; return; }
        d = (uint32_t *)nd;
        cap = nc;
    }
    const uint32_t *begin() const { return d; }
    const uint32_t *end() const { return d + n; }
};
struct Lane {
    // segment
    uint32_t start = 0, end = 0, pos = 0, step_begin = 0;
    uint8_t *buf = nullptr;  // whole-input buffer (encoder: input; decoder: output)
    const Shared *sh = nullptr;
    // L == 1: nobody else reads the shared tables, so the lane updates them in
    // place (no overlay, no commit replay of the hashed models).
    Shared *shw = nullptr;
    bool direct = false;
    const uint32_t *frontier = nullptr;  // committed end of every lane
    uint32_t seglen = 1, nlanes = 1;
    uint8_t wlen[256] = {};             // WRT code token length by lead byte
    uint8_t wtok_left = 0;              // continuation bytes left in the current WRT token

    // byte contexts
    uint32_t c4 = 0, c8 = 0, c12 = 0, c16 = 0, c20 = 0, c24 = 0, word = 0, word1 = 0, word2 = 0;
    uint32_t ls = 0, pls = 0;  // current / previous line start (own lane)
    Brk brk;
    alignas(16) uint32_t h[NMP] = {};
    NKeys nk;                      // nibble-0 keys of the next byte (from compute_contexts)
    alignas(16) uint32_t hn[NMP] = {};  // encoder: hashes and keys of the next byte, made a byte early
    NKeys nkn;
#ifndef LCM_OVERLAY
#define LCM_OVERLAY 1
#endif
#ifndef LCM_OV_MUL
#define LCM_OV_MUL 4
#endif
#if LCM_OVERLAY
    Bucket *bk[NM] = {};
#else
    const Bucket *bk[NM] = {};
#endif

    // private models
    // order-0 (0..255), match state map (256..383), long-match state map
    // (384..511); replay-synced across lanes at every commit (LCM_SMSYNC)
    uint16_t smx[512] = {};
    std::vector<uint16_t> srec;   // this step's updates: idx | bit << 15
    uint32_t mptr = 0, mlen = 0, fwlen = 0, mptr2 = 0, mlen2 = 0;
    uint16_t fast_p[16];
    uint8_t fast_n[16] = {};
    bool fast_miss = false;
    uint32_t ncoded = 0;          // bytes coded by this lane
    std::vector<uint32_t> lidx;   // own-segment match index, updated immediately
    std::vector<uint32_t> lidx2;  // own-segment long match index
    uint32_t lmask = 0;
    int32_t wm[NR][NIN];          // all mixer rows (contiguous for sync)
    uint32_t wcnt[NR] = {};       // mixer row updates since the last sync
    APM a1{A1N}, a2{A2N};
    U32Buf arec[2][AQ];   // this step's APM updates by row slice: idx | bit << 30
#if LCM_IND
    uint32_t it1[256] = {};       // bytes that followed each byte (lane-local)
    uint16_t it2[65536] = {};     // bytes that followed each order-2 context
#endif
    // private per-lane tables (immediate update): local statistics
    Table pt[NP > 0 ? NP : 1];
    Bucket *pbk[NP > 0 ? NP : 1] = {};
    alignas(16) int32_t pnshift[NMP] = {};  // -pt[k].shift at the model of k, 0 elsewhere
    void priv_init(uint32_t seg) {
        int b = 12;
        while (b < LCM_PRIV_BITS && ((uint64_t)1 << b) < (uint64_t)seg) ++b;
        for (int k = 0; k < NP; ++k) pt[k].init(std::min(b, tab_cap(pm_of(k))));
        for (int k = 0; k < NP; ++k) pnshift[pm_of(k)] = -(int32_t)pt[k].shift;
    }

    std::vector<Rec> rec;   // S records, filled in place each step (not kept when direct)
    uint32_t nrec = 0;

    // Own-pending overlay: the lane's own updates of the current step, keyed
    // by (model, bucket hash).  Built only from the frozen shared tables and
    // the lane's own bytes, so encoder and decoder build identical overlays.
    // Cleared (by generation stamp) at every step start.
    struct OKey { uint32_t hb; uint32_t gm; };
    std::vector<OKey> okey;
    Bucket *obk = nullptr;
    uint32_t omask = 0, ocount = 0, olimit = 0, ogen = 1;
    Bucket scratch[NM];
    void ov_init(int S) {
        uint32_t cap = 1024;
        while (cap < (uint32_t)S * (uint32_t)LCM_OV_MUL * (uint32_t)NM && cap < (1u << 18)) cap <<= 1;
        okey.assign(cap, OKey{0, 0});
#if defined(_WIN32)
        obk = (Bucket *)::_aligned_malloc((size_t)cap * sizeof(Bucket), 32);
#else
        obk = (Bucket *)std::aligned_alloc(32, (size_t)cap * sizeof(Bucket));
#endif
        if (!obk) throw std::bad_alloc();
        omask = cap - 1;
        olimit = cap - cap / 4;
    }
    void ov_clear() { ++ogen; ocount = 0; }
    // Start slot of (m, hb) = ((hb ^ (m * 0x9E3779B1)) * 0x2C1B3C6D) >> 7, masked;
    // make_keys computes the unmasked value as NKeys::os.
    inline Bucket *ov_get(int m, uint32_t hb, uint32_t ix, uint16_t tg, uint32_t os) {
        const uint32_t gm = (ogen << 4) | (uint32_t)m;
        uint32_t i = os & omask;
        const OKey *ok = okey.data();
        while (ok[i].gm >> 4 == ogen) {  // live slot of this step
            if (ok[i].gm == gm && ok[i].hb == hb) return &obk[i];
            i = (i + 1) & omask;
        }
        const Bucket *src = sh->t[m].find(ix, tg);
        if (ocount >= olimit) {
            scratch[m] = *src;
            return &scratch[m];
        }
        ++ocount;
        okey[i] = OKey{hb, gm};
        obk[i] = *src;
        return &obk[i];
    }

    ~Lane() {
#if defined(_WIN32)
        ::_aligned_free(obk);
#else
        std::free(obk);
#endif
    }
    Lane() {
        init_w(&wm[0][0]);
        for (int i = 0; i < 16; ++i) fast_p[i] = 58982;
    }

    inline bool readable(uint32_t q) const {
        if (q >= start && q < pos) return true;
        const uint32_t s = q / seglen;
        return s < nlanes && q < frontier[s];
    }

    // Context hashes of the byte coded at pos after state (c4..c24, words, line starts).
    static inline void hashes(uint32_t c4, uint32_t c8, uint32_t c12, uint32_t c16, uint32_t c20, uint32_t c24,
                              uint32_t word, uint32_t word1, uint32_t word2, uint32_t pos, uint32_t ls,
                              uint32_t pls, uint32_t brkey, uint32_t brikey, uint32_t tagkey, const uint8_t *buf, uint32_t i1v, uint32_t i2v, uint32_t *h) {
        (void)i1v; (void)i2v;
        (void)c12; (void)c16; (void)c20; (void)c24; (void)word2; (void)pos; (void)ls; (void)pls; (void)brkey; (void)brikey; (void)tagkey; (void)buf;
        const uint32_t c1 = c4 & 0xff;
        h[0] = hcomb(0x1001, c1);
        h[1] = hcomb(0x2002, c4 & 0xffff);
        h[2] = hcomb(0x3003, c4 & 0xffffff);
        h[3] = hcomb(0x4004, c4);
        h[4] = hcomb(hcomb(0x6006, c4), c8 & 0xffff);
        h[5] = hcomb(hcomb(0x8008, c4), c8);
        h[6] = hcomb(0x9009, word ^ (c1 << 24));
        h[7] = hcomb(hcomb(0xA00A, word), word1);
        int m = 8;
#if LCM_HI
        {
            const uint32_t h12 = hcomb(h[5], c12);
            h[m++] = hcomb(0xC00C, h12);
            h[m++] = hcomb(hcomb(0xD00D, h12), c16);
            h[m++] = hcomb(hcomb(hcomb(hcomb(0xF00F, h12), c16), c20), c24);
        }
#endif
#if LCM_XCTX & 1
        h[m++] = hcomb(0x5115, (c4 >> 8) & 0xffff);
#endif
#if LCM_XCTX & 2
        {
            const uint32_t col = pos - ls;
            const uint32_t q = pls + col;
            const uint32_t above = (pls < ls && q < ls) ? buf[q] : 0;
            h[m++] = hcomb(0x6116, above | (c1 << 8) | (std::min<uint32_t>(col, 31) << 16));
        }
#endif
#if LCM_XCTX & 4
        h[m++] = hcomb(hcomb(0x4114, brkey), c1);
#endif
#if LCM_XCTX & 8
        h[m++] = hcomb(hcomb(0x4224, tagkey >> 16), c1);
#endif
#if LCM_XCTX & 64
        h[m++] = hcomb(hcomb(0x4334, brikey), c1);
#endif
#if LCM_XCTX & 16
        h[m++] = hcomb(hcomb(0xC11C, word), word2);
#endif
#if LCM_XCTX & 32
        h[m++] = hcomb(hcomb(hcomb(0xC21D, word), word1), word2);
#endif
#if LCM_IND & 1
        h[m++] = hcomb(0x7117, c1 | ((i1v & 0xffffu) << 8));
#endif
#if LCM_IND & 2
        h[m++] = hcomb(0x7227, (c4 & 0xffff) | ((uint32_t)(i2v & 0xffffu) << 16));
#endif
        (void)m;
    }
    inline void finish_word(uint32_t &word, uint32_t &word1, uint32_t &word2) const {
        if (word) {
            word2 = word1;
            word1 = word;
            word = 0;
        }
    }
    // WRT code bytes are atomic dictionary tokens, not punctuation and not a
    // word continued across the next token.  The length table lets the word
    // hash close at the end of every 1/2/3-byte code even when space_join
    // removed the literal space that used to mark the boundary.
    inline void update_word(uint8_t c, uint32_t &word, uint32_t &word1, uint32_t &word2, uint8_t &tok_left) const {
        const uint8_t tl = wlen[c];
        const bool in_tok = tok_left != 0;
        const bool alnum = in_tok || tl || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                           (c >= '0' && c <= '9') || c >= 128;
        if (alnum) {
            const uint32_t lc = (c >= 'A' && c <= 'Z') ? c + 32u : c;
            word = (word + lc + 1) * 0x3D4D51CBu;
        } else if (word) {
            finish_word(word, word1, word2);
        }
        if (in_tok) {
            if (--tok_left == 0) finish_word(word, word1, word2);
        } else if (tl) {
            if (tl == 1) finish_word(word, word1, word2);
            else tok_left = (uint8_t)(tl - 1);
        }
    }
    inline void prefetch_keys(const NKeys &k) const {
        for (int m = 0; m < NM; ++m) __builtin_prefetch(sh->t[m].b + k.k.ix[m]);
#if LCM_OVERLAY
        if (!direct)
            for (int m = 0; m < NM; ++m) {
                __builtin_prefetch(okey.data() + (k.os[m] & omask));
                __builtin_prefetch(obk + (k.os[m] & omask));
            }
#endif
        for (int q = 0; q < NP; ++q) __builtin_prefetch(pt[q].b + k.pix[pm_of(q)]);
    }
    inline uint32_t ind1() const {
#if LCM_IND
        return it1[c4 & 0xff];
#else
        return 0;
#endif
    }
    inline uint32_t ind2() const {
#if LCM_IND
        return it2[c4 & 0xffff];
#else
        return 0;
#endif
    }
    void compute_contexts() {
        hashes(c4, c8, c12, c16, c20, c24, word, word1, word2, pos, ls, pls, sh->nest ? brk.key() : 0, sh->nest ? brk.ikey() : 0, 0, buf, ind1(), ind2(), h);
        make_keys(*sh, pnshift, h, 0, nk);
        prefetch_keys(nk);
    }
    // Buckets of one nibble: shared (overlay, or in place when direct) and private.
    inline void fetch(const NKeys &k) {
#if LCM_OVERLAY
        if (direct) {
            for (int m = 0; m < NM; ++m) bk[m] = shw->t[m].find_ins(k.k.ix[m], k.k.tg[m]);
        } else {
            for (int m = 0; m < NM; ++m) bk[m] = ov_get(m, k.hb[m], k.k.ix[m], k.k.tg[m], k.os[m]);
        }
#else
        for (int m = 0; m < NM; ++m) bk[m] = sh->t[m].find(k.k.ix[m], k.k.tg[m]);
#endif
        for (int q = 0; q < NP; ++q) {
            const int m = pm_of(q);
            pbk[q] = pt[q].find_ins(k.pix[m], k.k.tg[m]);
        }
    }

    void begin() {
        if (LCM_MM2) lidx2.assign((size_t)lmask + 1, 0u);
        pos = start;
        ls = pls = start;
        compute_contexts();
    }

    static inline uint32_t mhash(const uint8_t *p) {
        uint32_t hh = 0;
        for (int k = 0; k < MINLEN; ++k) hh = (hh + p[k] + 1) * 0x2F0B3A49u;
        return mix32(hh);
    }
    static inline uint32_t mhash2(const uint8_t *p) {
        uint32_t hh = 0;
        for (int k = 0; k < LCM_MM2; ++k) hh = (hh + p[k] + 1) * 0x2F0B3A49u;
        return mix32(hh ^ 0x5bd1e995u);
    }

    // Number of equal bytes going backwards from cand-1 and pos-1, at most kmax
    // (8 bytes per step; all reads stay inside the bytes the byte loop reads).
    inline uint32_t back_match(uint32_t cand, uint32_t kmax) const {
        uint32_t k = 0;
        while (k + 8 <= kmax) {
            uint64_t a, b;
            std::memcpy(&a, buf + cand - 8 - k, 8);
            std::memcpy(&b, buf + pos - 8 - k, 8);
            if (a != b) return k + ((uint32_t)__builtin_clzll(a ^ b) >> 3);  // little-endian
            k += 8;
        }
        while (k < kmax && buf[cand - 1 - k] == buf[pos - 1 - k]) ++k;
        return k;
    }

    // Byte-level match model maintenance after coding the byte at pos-1.
    void match_update(uint8_t c) {
        if (mlen) {
            if (buf[mptr] == c) { if (mlen < 65535) ++mlen; ++mptr; if (fwlen < 65535) ++fwlen; }
            else { mlen = 0; fwlen = 0; }
        }
        if (pos >= start + MINLEN) {
            const uint32_t hh = mhash(buf + pos - MINLEN);
            if (!mlen) {
                const uint32_t own = lidx[hh & lmask];
                const uint32_t cands[2] = {own, sh->midx[hh & sh->mmask]};
                for (int ci = 0; ci < 2 && !mlen; ++ci) {
                    const uint32_t cand = cands[ci];
                    if (!cand || cand == pos || !readable(cand)) continue;
                    const uint32_t cs = (cand / seglen) * seglen;
                    const uint32_t k = back_match(cand, std::min({32u, cand - cs, pos - start}));
                    if (k >= (uint32_t)MINLEN) { mlen = k; mptr = cand; fwlen = 0; }
                }
            }
            lidx[hh & lmask] = pos;
        }
        if (mlen && !readable(mptr)) { mlen = 0; fwlen = 0; }
    }
#if LCM_MM2
    void match2_update(uint8_t c) {
        if (mlen2) {
            if (buf[mptr2] == c) { if (mlen2 < 65535) ++mlen2; ++mptr2; }
            else mlen2 = 0;
        }
        if (pos >= start + LCM_MM2) {
            const uint32_t hh = mhash2(buf + pos - LCM_MM2);
            if (!mlen2) {
                const uint32_t cands[2] = {lidx2[hh & lmask], sh->midx2[hh & sh->mmask]};
                for (int ci = 0; ci < 2 && !mlen2; ++ci) {
                    const uint32_t cand = cands[ci];
                    if (!cand || cand == pos || !readable(cand)) continue;
                    const uint32_t cs = (cand / seglen) * seglen;
                    const uint32_t k = back_match(cand, std::min({64u, cand - cs, pos - start}));
                    if (k >= (uint32_t)LCM_MM2) { mlen2 = k; mptr2 = cand; }
                }
            }
            lidx2[hh & lmask] = pos;
        }
        if (mlen2 && !readable(mptr2)) mlen2 = 0;
    }
#endif

    // Adaptive confirmed-match gate.  The probability is lane-private state,
    // updated only when a match is long enough to be eligible, so encoder and
    // decoder make the same decision without any cross-lane synchronization.
    inline void fast_update_cx(int cx, bool hit) {
        uint16_t &p = fast_p[cx];
        uint8_t &n = fast_n[cx];
        const int sh = n < 1 ? 1 : (n < 3 ? 2 : (n < 7 ? 3 : (n < 15 ? 4 : (n < 31 ? 5 : 6))));
        if (n < 255) ++n;
        if (hit) p = (uint16_t)(p + ((65535u - p) >> sh));
        else p = (uint16_t)(p - (p >> sh));
        fast_miss = !hit;
    }
    inline int fast_context() const {
        const int lb = mlen < 16 ? 0 : (mlen < 24 ? 1 : (mlen < 32 ? 2 : (mlen < 48 ? 3 :
                       (mlen < 64 ? 4 : (mlen < 128 ? 5 : (mlen < 512 ? 6 : 7))))));
        return (lb << 1) | (fast_miss ? 1 : 0);
    }

    template <class Coder>
    inline void code_byte(Coder &cd, int in_byte) {
        const Tabs &T = tabs();
        typename Coder::Reg cr = cd.load();
        bool fast_hit = false, fast_track = false;
        int fast_cx = 0;
        uint8_t fast_exp = 0;
#if LCM_FASTMATCH
        if (fwlen >= (uint32_t)LCM_FASTMIN) {
            fast_exp = buf[mptr];
            fast_cx = fast_context();
            if (fast_p[fast_cx] >= (uint32_t)LCM_FASTTHR) {
                bool hit;
                const uint32_t fp = std::min<uint32_t>(fast_p[fast_cx], 65511);
                if constexpr (Coder::kKnowsInput) {
                    hit = (uint8_t)in_byte == fast_exp;
                    cd.code(cr, hit ? 1 : 0, fp);
                } else {
                    hit = cd.code(cr, 0, fp) != 0;
                }
                fast_update_cx(fast_cx, hit);
                if (hit) fast_hit = true;
                else { mlen = 0; fwlen = 0; }  // a coded miss proves the copy broke before this byte
            } else {
                fast_track = true;
            }
        }
#endif
        const uint32_t c1 = c4 & 0xff;
        const int mb = mlen == 0 ? 0 : (mlen < 16 ? 1 : (mlen < 32 ? 2 : 3));
        const int mexp = mlen ? (int)buf[mptr] : -1;
        const uint32_t mcap = std::min<uint32_t>(mlen, 63) << 1;
#if LCM_MM2
        const int mexp2 = mlen2 ? (int)buf[mptr2] : -1;
        const uint32_t mcap2 = std::min<uint32_t>(mlen2 >> 1, 63) << 1;
#endif
        const uint32_t r2 = R_W2 + (((uint32_t)mb << 8) | c1);
        int32_t *wb = wm[r2];
        const bool nl1 = nlanes > 1;  // row counts only feed the L > 1 mixer sync
        if (nl1) wcnt[r2] += 8;
        const uint32_t a2base = hcomb(c4 & 0xffff, 0x51);
        const int lrs = nlanes == 1 ? LCM_LRS : LCM_LRSN;
        const int lr = LCM_MIX_LR + (ncoded < (1u << 14) ? 3 * lrs : ncoded < (1u << 16) ? 2 * lrs : ncoded < (1u << 18) ? lrs : 0);
        uint32_t c0 = 1;
        alignas(16) int x[NIN] = {};  // inputs NUSED.. stay 0
        alignas(16) uint16_t sv[NMP] = {};  // this bit's shared slots (padding stays 0)
        alignas(16) uint16_t pv[NMP] = {};  // this bit's private slots
        // Codes bit bp with the current buckets bk[], pbk[] at node j of their nibble tree.
        auto code_bit = [&](int bp, int j) __attribute__((always_inline)) {
            int ord = 0;
#if defined(LCM_NEON)
            constexpr bool kVecYoung = NY == NM && NPY >= NMP - NM && XY + NMP <= NIN && XPY == XY + NY &&
                                       (LCM_YMASK & ((1u << NM) - 1)) == (1u << NM) - 1;
#else
            constexpr bool kVecYoung = false;
#endif
            if constexpr (kVecYoung) {
#if defined(LCM_NEON)
                for (int m = 0; m < NM; ++m) {
                    const uint16_t s = bk[m]->s[j];
                    sv[m] = s;
                    x[m] = T.sts[s >> 4];  // = st[slot_p(s)]; n==0 only for s==0, and st[2048]==0
                }
                // ord = max ord_level(m) over models with n > 0; young duplicates
                // x[XY + m] = n <= LCM_YOUNG ? x[m] : 0.  Padding lanes write
                // x[XY + NM ..] = the first private-young inputs, set below.
                static constexpr auto lvl = [] {
                    std::array<uint32_t, NMP> a{};
                    for (int m = 0; m < NM; ++m) a[m] = LCM_MIX3 ? (uint32_t)ord_level(m) : 0u;
                    return a;
                }();
                uint32x4_t omax = vdupq_n_u32(0);
#pragma clang loop unroll(full)
                for (int g = 0; g < NMP / 4; ++g) {
                    const uint32x4_t n = vandq_u32(vmovl_u16(vld1_u16(sv + 4 * g)), vdupq_n_u32(15));
                    omax = vmaxq_u32(omax, vandq_u32(vld1q_u32(lvl.data() + 4 * g), vtstq_u32(n, n)));
                    const uint32x4_t yg = vcleq_u32(n, vdupq_n_u32(LCM_YOUNG));
                    vst1q_s32(x + XY + 4 * g, vandq_s32(vld1q_s32(x + 4 * g), vreinterpretq_s32_u32(yg)));
                }
                ord = (int)vmaxvq_u32(omax);
#endif
            } else {
                for (int m = 0; m < NM; ++m) {
                    const uint16_t s = bk[m]->s[j];
                    x[m] = T.sts[s >> 4];  // = st[slot_p(s)]; n==0 only for s==0, and st[2048]==0
                    if (LCM_MIX3 && ord_level(m) && slot_n(s) && ord_level(m) > ord) ord = ord_level(m);
                }
                for (int k = 0; k < NY; ++k) {
                    const int m = ym_of(k);
                    x[XY + k] = slot_n(bk[m]->s[j]) <= LCM_YOUNG ? x[m] : 0;
                }
            }
            (void)sv;
            if (!sh->nest) {
                if constexpr ((LCM_XCTX & 4) != 0) x[XC_BRK] = 0;
                if constexpr ((LCM_XCTX & 64) != 0) x[XC_DEP] = 0;
            }
            x[NM] = T.sts[smx[c0] >> 4];
            int mctx = -1;
            if (mexp >= 0 && (((uint32_t)mexp + 256) >> (8 - bp)) == c0) {
                mctx = (int)(mcap | ((mexp >> (7 - bp)) & 1));
                x[NM + 1] = T.sts[smx[256 + mctx] >> 4];
            } else {
                x[NM + 1] = 0;
            }
            x[NM + 2] = 256;
#if defined(LCM_NEON)
            if constexpr (NPY == NP && NP >= 4) {
                // private young duplicates: whole vectors, then the scalar tail
                for (int k = 0; k < NP; ++k) {
                    const uint16_t s = pbk[k]->s[j];
                    pv[k] = s;
                    x[XP + k] = T.sts[s >> 4];
                }
                constexpr int NPV = NP / 4;
#pragma clang loop unroll(full)
                for (int g = 0; g < NPV; ++g) {
                    const uint32x4_t n = vandq_u32(vmovl_u16(vld1_u16(pv + 4 * g)), vdupq_n_u32(15));
                    const uint32x4_t yg = vcleq_u32(n, vdupq_n_u32(LCM_YOUNG));
                    vst1q_s32(x + XPY + 4 * g, vandq_s32(vld1q_s32(x + XP + 4 * g), vreinterpretq_s32_u32(yg)));
                }
                for (int k = 4 * NPV; k < NP; ++k) x[XPY + k] = slot_n(pv[k]) <= LCM_YOUNG ? x[XP + k] : 0;
            } else
#endif
            {
                for (int k = 0; k < NP; ++k) {
                    const uint16_t s = pbk[k]->s[j];
                    x[XP + k] = T.sts[s >> 4];
                    if (NPY) x[XPY + (NPY ? k : 0)] = slot_n(s) <= LCM_YOUNG ? x[XP + k] : 0;
                }
            }
            (void)pv;
#if LCM_MM2
            int mctx2 = -1;
            if (mexp2 >= 0 && (((uint32_t)mexp2 + 256) >> (8 - bp)) == c0) {
                mctx2 = (int)(mcap2 | ((mexp2 >> (7 - bp)) & 1));
                x[XM2] = T.sts[smx[384 + mctx2] >> 4];
            } else {
                x[XM2] = 0;
            }
#endif
            int32_t *wa = wm[R_W1 + c0];
            if (nl1) ++wcnt[R_W1 + c0];
#if LCM_MIX3
            const uint32_t r3 = R_W3 + (uint32_t)((ord * 4 + mb) * 8 + bp);
            int32_t *wc = wm[r3];
            if (nl1) ++wcnt[r3];
            int64_t da, db, dc;
#if LCM_FMIX && LCM_MIX4 && defined(LCM_HAVE4)
            const uint32_t r4 = R_W4 + (((c4 >> 5) & 0x7f8u) | (uint32_t)bp);
            int32_t *wd = wm[r4];
            if (nl1) ++wcnt[r4];
            int64_t ddd;
            dot4_nin(x, wa, wb, wc, wd, da, db, dc, ddd);
#else
            dot3_nin(x, wa, wb, wc, da, db, dc);
#endif
#else
            const int64_t da = dot_nin(x, wa), db = dot_nin(x, wb);
#endif
            const int sa = std::clamp((int)(da >> 16), -2047, 2047), sb = std::clamp((int)(db >> 16), -2047, 2047);
            const int pa = squash(sa), pb = squash(sb);
#if LCM_MIX3
            const int sc = std::clamp((int)(dc >> 16), -2047, 2047);
            const int pc = squash(sc);
#else
            const int sc = 0;
            (void)sc;
#endif
#if LCM_FMIX
#if LCM_MIX4
#if LCM_MIX3 && defined(LCM_HAVE4)
            const int sd = std::clamp((int)(ddd >> 16), -2047, 2047);
#else
            const uint32_t r4 = R_W4 + (((c4 >> 5) & 0x7f8u) | (uint32_t)bp);
            int32_t *wd = wm[r4];
            if (nl1) ++wcnt[r4];
            const int sd = std::clamp((int)(dot_nin(x, wd) >> 16), -2047, 2047);
#endif
            const int pd = squash(sd);
            const int xf[FW] = {sa, sb, sc, sd, 256};
#else
            const int xf[FW] = {sa, sb, sc, 256};
#endif
            int32_t *wfp = wm[R_WF + c0];
            if (nl1) ++wcnt[R_WF + c0];
#if defined(LCM_HAVE4) && LCM_MIX4 && LCM_FMIX2
            // FW = 5: four vector lanes plus the constant-256 column
            const int32x4_t xf4 = vld1q_s32(xf);
            const uint32_t rf2 = R_WF2 + (uint32_t)((ord * 4 + mb) * 8 + bp);
            int32_t *wfq = wm[rf2];
            if (nl1) ++wcnt[rf2];
            int64_t dfm, dfm2;
            {
                const int32x4_t wp4 = vld1q_s32(wfp), wq4 = vld1q_s32(wfq);
                int64x2_t f = vmull_s32(vget_low_s32(xf4), vget_low_s32(wp4));
                int64x2_t g = vmull_s32(vget_low_s32(xf4), vget_low_s32(wq4));
                f = vmlal_high_s32(f, xf4, wp4);
                g = vmlal_high_s32(g, xf4, wq4);
                dfm = vaddvq_s64(f) + (int64_t)256 * wfp[4];
                dfm2 = vaddvq_s64(g) + (int64_t)256 * wfq[4];
            }
#else
            int64_t dfm = 0;
            for (int i = 0; i < FW; ++i) dfm += (int64_t)xf[i] * wfp[i];
#endif
#if LCM_FMIX2
#if !(defined(LCM_HAVE4) && LCM_MIX4)
            const uint32_t rf2 = R_WF2 + (uint32_t)((ord * 4 + mb) * 8 + bp);
            int32_t *wfq = wm[rf2];
            if (nl1) ++wcnt[rf2];
            int64_t dfm2 = 0;
            for (int i = 0; i < FW; ++i) dfm2 += (int64_t)xf[i] * wfq[i];
#endif
            const int sf1 = std::clamp((int)(dfm >> 16), -2047, 2047), sf2 = std::clamp((int)(dfm2 >> 16), -2047, 2047);
            const int pf1 = squash(sf1), pf2 = squash(sf2);
            const int pr = squash((sf1 + sf2) >> 1);
#else
            const int pr = squash((int)(dfm >> 16));
#endif
#elif LCM_MIX3
            const int pr = squash(((sa + sb + sc) * 21845) >> 16);
#else
            const int pr = squash((sa + sb) >> 1);
#endif
            uint32_t i1, i2;
            const uint32_t cx1 = (LCM_A1M && mctx >= 0) ? (65536u | c0 | ((uint32_t)mexp << 8)) : (c0 | (c1 << 8));
            const uint32_t cx2 = (a2base + c0 * 0x9E3779B1u) >> (32 - LCM_A2BITS);
            const int p1 = a1.pp(pr, cx1, i1);
            const int p2 = a2.pp(pr, cx2, i2);
#if LCM_BLEND == 2
            const int p = (p1 + 3 * p2 + 2) >> 2;
#else
            const int p = (pr + p1 + 2 * p2 + 2) >> 2;
#endif
            uint32_t p16 = (uint32_t)p * 16 + 8;
            if (p16 < 32) p16 = 32;
            if (p16 > 65536 - 32) p16 = 65536 - 32;
            const int bit = cd.code(cr, (in_byte >> (7 - bp)) & 1, p16);  // decoder: ignored
            // train private state
            const int ea = ((bit << 12) - pa) * lr, eb = ((bit << 12) - pb) * lr;
#if LCM_MIX3 && LCM_FMIX && LCM_MIX4 && defined(LCM_HAVE4)
            train4_nin(x, wa, ea, wb, eb, wc, ((bit << 12) - pc) * lr, wd, ((bit << 12) - pd) * lr);
#else
#if LCM_MIX3
            train3_nin(x, wa, ea, wb, eb, wc, ((bit << 12) - pc) * lr);
#else
            train_nin(x, wa, ea);
            train_nin(x, wb, eb);
#endif
#if LCM_MIX4
            train_nin(x, wd, ((bit << 12) - pd) * lr);
#endif
#endif
#if LCM_FMIX
            {
#if LCM_FMIX2 && defined(LCM_HAVE4) && LCM_MIX4
                const int ef = ((bit << 12) - pf1) * LCM_FLR, ef2 = ((bit << 12) - pf2) * LCM_FLR;
                vst1q_s32(wfq, vrsraq_n_s32(vld1q_s32(wfq), vmulq_n_s32(xf4, ef2), 16));
                vst1q_s32(wfp, vrsraq_n_s32(vld1q_s32(wfp), vmulq_n_s32(xf4, ef), 16));
                wfq[4] += (256 * ef2 + 0x8000) >> 16;
                wfp[4] += (256 * ef + 0x8000) >> 16;
            }
            if (false) {
                const int ef = 0;
#elif LCM_FMIX2
                const int ef = ((bit << 12) - pf1) * LCM_FLR, ef2 = ((bit << 12) - pf2) * LCM_FLR;
                for (int i = 0; i < FW; ++i) wfq[i] += (xf[i] * ef2 + 0x8000) >> 16;
#else
                const int ef = ((bit << 12) - pr) * LCM_FLR;
#endif
                for (int i = 0; i < FW; ++i) wfp[i] += (xf[i] * ef + 0x8000) >> 16;
            }
#endif
            a1.update(bit, i1);
            a2.update(bit, i2);
#if LCM_APMSYNC
            if (!direct) {
                arec[0][cx1 >> AQS1].push_back(i1 | (uint32_t)bit << 30);
                arec[1][cx2 >> AQS2].push_back(i2 | (uint32_t)bit << 30);
            }
#endif
            smx[c0] = upd_slot(smx[c0], bit);
#if LCM_SMSYNC
            if (!direct) srec.push_back((uint16_t)(c0 | (uint32_t)bit << 15));
#endif
#if defined(LCM_NEON)
            constexpr bool kHaveSv = kVecYoung, kHavePv = (NPY == NP && NP >= 4);
#else
            constexpr bool kHaveSv = false, kHavePv = false;
#endif
            // sv[] / pv[] hold this bit's slots (every bucket pointer is distinct)
            {
                const uint16_t *U = T.upd[bit];
                const uint16_t *PU = T.pupd[bit];
#if LCM_OVERLAY
                if constexpr (kHaveSv) {
                    for (int m = 0; m < NM; ++m) bk[m]->s[j] = U[sv[m]];
                } else {
                    for (int m = 0; m < NM; ++m) bk[m]->s[j] = upd_slot(bk[m]->s[j], bit);
                }
#endif
                if constexpr (kHavePv) {
                    for (int k = 0; k < NP; ++k) pbk[k]->s[j] = PU[pv[k]];
                } else {
                    for (int k = 0; k < NP; ++k) pbk[k]->s[j] = upd_pslot(pbk[k]->s[j], bit);
                }
                (void)U; (void)PU;
            }
            if (mctx >= 0) {
                smx[256 + mctx] = upd_slot(smx[256 + mctx], bit);
#if LCM_SMSYNC
                if (!direct) srec.push_back((uint16_t)((256 + mctx) | bit << 15));
#endif
            }
#if LCM_MM2
            if (mctx2 >= 0) {
                smx[384 + mctx2] = upd_slot(smx[384 + mctx2], bit);
#if LCM_SMSYNC
                if (!direct) srec.push_back((uint16_t)((384 + mctx2) | bit << 15));
#endif
            }
#endif
            c0 = (c0 << 1) | (uint32_t)bit;
            return bit;
        };
        NKeys k1;  // low-nibble keys
        // Decoder direct-mode next-byte candidates (filled at bit 7 of a full byte).
        alignas(16) uint32_t hq2[2][NMP] = {};
        NKeys kq2[2];
        auto finish_byte = [&](uint8_t c, bool skipped) {
            if (fast_track) fast_update_cx(fast_cx, c == fast_exp);
            cd.store(cr);
            ++ncoded;
            if (!direct) {
                Rec &r = rec[nrec++];
                if (!skipped) std::memcpy(r.h, h, sizeof(r.h));
                r.byte = c;
                r.skip = (uint8_t)skipped;
            }
            buf[pos] = c;
            ++pos;
            c24 = (c24 << 8) | (c20 >> 24);
            c20 = (c20 << 8) | (c16 >> 24);
            c16 = (c16 << 8) | (c12 >> 24);
            c12 = (c12 << 8) | (c8 >> 24);
            c8 = (c8 << 8) | (c4 >> 24);
            c4 = (c4 << 8) | c;
#if LCM_IND
            it1[(c4 >> 8) & 0xff] = (it1[(c4 >> 8) & 0xff] << 8) | c;
            it2[(c4 >> 8) & 0xffff] = (uint16_t)((it2[(c4 >> 8) & 0xffff] << 8) | c);
#endif
            if (c == '\n') { pls = ls; ls = pos; }
            update_word(c, word, word1, word2, wtok_left);
            brk.update(c);
            match_update(c);
#if LCM_MM2
            match2_update(c);
#endif
            if (pos < end) {
                if constexpr (Coder::kKnowsInput) {
                    std::memcpy(h, hn, sizeof(h));
                    nk = nkn;
                } else {
                    if (direct && !skipped) {
                        // the candidate made at bit 7 equals compute_contexts() (already prefetched)
                        std::memcpy(h, hq2[c & 1], sizeof(h));
                        nk = kq2[c & 1];
                    } else {
                        compute_contexts();
                    }
                }
            }
        };
        if constexpr (Coder::kKnowsInput) {
            // The encoder knows this byte, so it fetches the buckets of its low
            // nibble and of the next byte's high nibble a whole byte ahead.
            const uint8_t c = (uint8_t)in_byte;
            make_keys(*sh, pnshift, h, 16u + (c >> 4), k1);
            const uint32_t np = pos + 1;
            const uint32_t nls = c == '\n' ? np : ls, npls = c == '\n' ? ls : pls;
            uint32_t w = word, w1 = word1, w2 = word2;
            uint8_t wl = wtok_left;
            update_word(c, w, w1, w2, wl);
            Brk nb = brk;
            nb.update(c);
            uint32_t ni1 = 0, ni2 = 0;
#if LCM_IND
            {
                // after this byte: it1[c1] and it2[c2c1] get c appended; the next
                // contexts read it1[c] and it2[c1c], which are the same entries
                // only when the byte repeats.
                const uint32_t c1o = c4 & 0xff, o2 = c4 & 0xffff, n2 = ((c4 << 8) | c) & 0xffff;
                ni1 = (c1o == c) ? ((it1[c1o] << 8) | c) : it1[c];
                ni2 = (o2 == n2) ? (uint16_t)((it2[o2] << 8) | c) : it2[n2];
            }
#endif
            hashes((c4 << 8) | c, (c8 << 8) | (c4 >> 24), (c12 << 8) | (c8 >> 24), (c16 << 8) | (c12 >> 24),
                   (c20 << 8) | (c16 >> 24), (c24 << 8) | (c20 >> 24), w, w1, w2, np, nls, npls, sh->nest ? nb.key() : 0, sh->nest ? nb.ikey() : 0, 0, buf, ni1, ni2, hn);
            make_keys(*sh, pnshift, hn, 0, nkn);
            prefetch_keys(k1);
            prefetch_keys(nkn);
        }
        if (fast_hit) {
            finish_byte(fast_exp, true);
            return;
        }
        fetch(nk);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (int bp = 0, j = 1; bp < 4; ++bp) {
            j = (j << 1) | code_bit(bp, j);
            if constexpr (!Coder::kKnowsInput) {
                if (bp == 2 && direct) {
                    // decoder (L == 1 only: measured slower at L = 8): c0 = 1abc, so the low nibble is abc0 or abc1;
                    // prefetch both candidates' buckets one bit ahead
                    NKeys kq;
                    make_keys(*sh, pnshift, h, 16u + ((c0 & 7) << 1), kq);
                    prefetch_keys(kq);
                    make_keys(*sh, pnshift, h, 16u + ((c0 & 7) << 1) + 1, kq);
                    prefetch_keys(kq);
                }
            }
        }
        if constexpr (!Coder::kKnowsInput) make_keys(*sh, pnshift, h, 16u + (c0 & 15), k1);
        fetch(k1);
        // decoder: hashes and keys of both next-byte candidates (made at bit 7)
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (int bp = 4, j = 1; bp < 8; ++bp) {
            j = (j << 1) | code_bit(bp, j);
            if constexpr (!Coder::kKnowsInput) {
                if (bp == 6 && direct && pos + 1 < end) {  // L == 1 only
                    // decoder: seven bits known, so the next byte's nibble-0 keys
                    // are one of two; prefetch both (prefetch only, no state change)
                    for (uint32_t cb = 0; cb < 2; ++cb) {
                        const uint8_t c = (uint8_t)((c0 << 1) | cb);
                        const uint32_t np = pos + 1;
                        const uint32_t nls = c == 10 ? np : ls, npls = c == 10 ? ls : pls;
                        uint32_t w = word, w1 = word1, w2 = word2;
                        uint8_t wl = wtok_left;
                        update_word(c, w, w1, w2, wl);
                        Brk nb = brk;
                        nb.update(c);
                        uint32_t ni1 = 0, ni2 = 0;
#if LCM_IND
                        {
                            const uint32_t c1o = c4 & 0xff, o2 = c4 & 0xffff, n2 = ((c4 << 8) | c) & 0xffff;
                            ni1 = (c1o == c) ? ((it1[c1o] << 8) | c) : it1[c];
                            ni2 = (o2 == n2) ? (uint16_t)((it2[o2] << 8) | c) : it2[n2];
                        }
#endif
                        // buf[pos] = candidate, so the column context reads what
                        // compute_contexts would after the byte is stored
                        buf[pos] = c;
                        hashes((c4 << 8) | c, (c8 << 8) | (c4 >> 24), (c12 << 8) | (c8 >> 24), (c16 << 8) | (c12 >> 24),
                               (c20 << 8) | (c16 >> 24), (c24 << 8) | (c20 >> 24), w, w1, w2, np, nls, npls, sh->nest ? nb.key() : 0, sh->nest ? nb.ikey() : 0, 0, buf, ni1, ni2, hq2[cb]);
                        make_keys(*sh, pnshift, hq2[cb], 0, kq2[cb]);
                        prefetch_keys(kq2[cb]);
                    }
                }
            }
        }
        finish_byte((uint8_t)c0, false);
    }
};

// Commit task m (< NM): replay shared hashed model m for all lanes in order.
#ifndef LCM_COMMIT_PF
#define LCM_COMMIT_PF 8
#endif
static void commit_model(Shared &sh, int m, Lane *const *lanes, int L) {
    Table &tb = sh.t[m];
    for (int l = 0; l < L; ++l) {
        const Rec *rec = lanes[l]->rec.data();
        const uint32_t nrec = lanes[l]->nrec;
        for (uint32_t i = 0; i < nrec; ++i) {
            const Rec &r = rec[i];
            // The buckets were last read on other cores: fetch them a few
            // records ahead (for writing).
            if (i + LCM_COMMIT_PF < nrec && !rec[i + LCM_COMMIT_PF].skip) {
                const uint32_t hp = rec[i + LCM_COMMIT_PF].h[m];
                __builtin_prefetch(tb.b + tb.index(hp), 1);
                __builtin_prefetch(tb.b + tb.index(hcomb(hp, 16u + (rec[i + LCM_COMMIT_PF].byte >> 4))), 1);
            }
            if (r.skip) continue;
            for (int nb = 0; nb < 2; ++nb) {
                const uint32_t hb = nb == 0 ? r.h[m] : hcomb(r.h[m], 16u + (r.byte >> 4));
                Bucket *b = tb.find_ins(tb.index(hb), Table::tag_of(hb));
                const int nv = nb == 0 ? (r.byte >> 4) : (r.byte & 15);
                int j = 1;
                for (int k = 3; k >= 0; --k) {
                    const int bit = (nv >> k) & 1;
                    b->s[j] = upd_slot(b->s[j], bit);
                    j = (j << 1) | bit;
                }
            }
        }
    }
}
// Commit task NM: replay both shared match indexes for all lanes in order.
static void commit_match(Shared &sh, Lane *const *lanes, int L) {
    for (int l = 0; l < L; ++l) {
        const Lane *ln = lanes[l];
        for (uint32_t p = std::max(ln->step_begin, ln->start + MINLEN); p < ln->pos; ++p)
            sh.midx[Lane::mhash(ln->buf + p - MINLEN) & sh.mmask] = p;
#if LCM_MM2
        for (uint32_t p = std::max(ln->step_begin, ln->start + LCM_MM2); p < ln->pos; ++p)
            sh.midx2[Lane::mhash2(ln->buf + p - LCM_MM2) & sh.mmask] = p;
#endif
    }
}

#ifndef LCM_MIXSYNC
#define LCM_MIXSYNC 1
#endif
#ifndef LCM_MIXSYNC_K
#define LCM_MIXSYNC_K 8
#endif
#ifndef LCM_MIXSYNC_N0
#define LCM_MIXSYNC_N0 16
#endif
static inline uint32_t isqrt32(uint32_t v) {
    uint32_t r = 0, b = 1u << 30;
    while (b > v) b >>= 2;
    while (b) { if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1; b >>= 2; }
    return r;
}
// Deterministic delta-sum of the lanes' private mixer weights at a commit:
// master += f * sum_l (w_l - master), then every lane restarts from master.
// f = 1 (Hogwild-like) for rows the lanes touched rarely in this step, falling
// as sqrt(N0/n) towards 1/L (plain averaging) for rows every lane hammered,
// where independent lane moves would otherwise overshoot L-fold.  Thread t
// owns a disjoint row slice, so the result depends only on lane states.
// Covers all mixer rows: w1, w2, w3 and the final mixer (4 used columns).
#ifndef LCM_FSYNC     // also sync the final mixer rows
#define LCM_FSYNC 1
#endif
static void sync_mixers(int32_t *master, Lane *const *lanes, int L, int t, int T) {
    constexpr uint32_t NRS = LCM_FSYNC ? NR : R_WF;
    const uint32_t a = NRS * (uint32_t)t / (uint32_t)T, b = NRS * (uint32_t)(t + 1) / (uint32_t)T;
    const uint32_t fmin = (256u * LCM_MIXSYNC_K / 8u + (uint32_t)L - 1) / (uint32_t)L;
    for (uint32_t r = a; r < b; ++r) {
        uint32_t n = 0;
        for (int l = 0; l < L; ++l) { n += lanes[l]->wcnt[r]; lanes[l]->wcnt[r] = 0; }
        if (!n) continue;
        n = (n + (uint32_t)L - 1) / (uint32_t)L;  // mean updates per lane
        uint32_t f = 256u * LCM_MIXSYNC_K / 8u;
        if (n > (uint32_t)LCM_MIXSYNC_N0) f = std::max(fmin, std::min(f, isqrt32((uint32_t)LCM_MIXSYNC_N0 * 65536u / n)));
        int32_t *mr = master + (size_t)r * NIN;
#if defined(LCM_NEON)
        // final-mixer rows use FW columns; the padding columns are never trained
        // and stay zero in every lane, so syncing them changes nothing.
        const int ncol = r >= (uint32_t)R_WF ? ((FW + 3) & ~3) : NIN;
        static_assert(NIN % 4 == 0 && ((FW + 3) & ~3) <= NIN, "mixer rows are whole vectors");
        // d = sum_l (w_l - m) in exact int64 lanes; (d * f) >> 8 in scalar int64.
        for (int v = 0; v < ncol; v += 4) {
            const int32x4_t m = vld1q_s32(mr + v);
            int64x2_t dlo = vdupq_n_s64(0), dhi = vdupq_n_s64(0);
            for (int l = 0; l < L; ++l) {
                const int32x4_t w = vld1q_s32(lanes[l]->wm[r] + v);
                dlo = vaddq_s64(dlo, vsubl_s32(vget_low_s32(w), vget_low_s32(m)));
                dhi = vaddq_s64(dhi, vsubl_high_s32(w, m));
            }
            alignas(16) int64_t d[4];
            vst1q_s64(d, dlo); vst1q_s64(d + 2, dhi);
            alignas(16) int32_t nv[4];
            for (int e = 0; e < 4; ++e) nv[e] = mr[v + e] + (int32_t)((d[e] * (int64_t)f) >> 8);
            const int32x4_t vv = vld1q_s32(nv);
            vst1q_s32(mr + v, vv);
            for (int l = 0; l < L; ++l) vst1q_s32(lanes[l]->wm[r] + v, vv);
        }
#else
        const int ncol = r >= (uint32_t)R_WF ? FW : NIN;
        for (int i = 0; i < ncol; ++i) {
            const int32_t m = mr[i];
            int64_t d = 0;
            for (int l = 0; l < L; ++l) d += (int64_t)lanes[l]->wm[r][i] - m;
            const int32_t v = m + (int32_t)((d * (int64_t)f) >> 8);
            mr[i] = v;
            for (int l = 0; l < L; ++l) lanes[l]->wm[r][i] = v;
        }
#endif
    }
}

// APM sync at a commit: thread t owns the APM rows (33 entries each) in its
// slice, replays every lane's recorded updates of those rows onto the master
// in lane order (an exact sequential APM over all lanes, lagging one step),
// then copies the new master values of every touched entry into every lane.
// Slice q covers a contiguous range of whole rows; slices are disjoint, so which
// thread runs a slice never changes the result.
static void sync_apm(APM &M, std::vector<uint32_t> &stamp, uint32_t gen, int which,
                     Lane *const *lanes, int L, int q) {
    for (int l = 0; l < L; ++l)
        for (uint32_t r : lanes[l]->arec[which][q]) M.update((int)(r >> 30), r & 0x3fffffffu);
    for (int l = 0; l < L; ++l)
        for (uint32_t r : lanes[l]->arec[which][q]) {
            const uint32_t base = APM::base_of(r & 0x3fffffffu);
            for (uint32_t e = base; e < base + (LCM_APM2U ? 2u : 1u); ++e) {
                if (stamp[e] == gen) continue;
                stamp[e] = gen;
                const uint16_t v = M.t[e];
                for (int k = 0; k < L; ++k) (which ? lanes[k]->a2 : lanes[k]->a1).t[e] = v;
            }
        }
}

#if LCM_SMSYNC
// Order-0 / match-state-map sync at a commit (one thread): replay every
// lane's recorded slot updates onto the master in lane order, then give every
// lane the master copy.  Off by default: lane-local maps measured better.
static void sync_slots(uint16_t *master, Lane *const *lanes, int L) {
    for (int l = 0; l < L; ++l)
        for (uint16_t r : lanes[l]->srec) master[r & 511] = upd_slot(master[r & 511], r >> 15);
    for (int l = 0; l < L; ++l) std::memcpy(lanes[l]->smx, master, sizeof(lanes[l]->smx));
}
#endif

// --------------------------------------------------------------- barrier
// Spin briefly (a round is tens of microseconds), then sleep on the generation
// word so a waiting thread hands its core to a thread that still has work.
#ifndef LCM_SPIN
#define LCM_SPIN 1000
#endif
static inline void cpu_relax() {
#if defined(__aarch64__)
    __asm__ __volatile__("isb" ::: "memory");  // ~tens of cycles, unlike yield
#endif
}
struct Barrier {
    std::atomic<uint32_t> count{0};
    std::atomic<uint32_t> gen{0};
    std::atomic<uint32_t> sleepers{0};
    uint32_t n = 1;
    void wait() {
        if (n == 1) return;
        const uint32_t g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
            count.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_seq_cst);
            // seq_cst pairs with the sleeper's increment then re-check of gen
            if (sleepers.load(std::memory_order_seq_cst)) gen.notify_all();
            return;
        }
        for (int i = 0; i < LCM_SPIN; ++i) {
            if (gen.load(std::memory_order_acquire) != g) return;
            cpu_relax();
        }
        sleepers.fetch_add(1, std::memory_order_seq_cst);
        while (gen.load(std::memory_order_seq_cst) == g) gen.wait(g, std::memory_order_seq_cst);
        sleepers.fetch_sub(1, std::memory_order_relaxed);
    }
};

#ifndef LCM_WRT_SPACE_JOIN
#define LCM_WRT_SPACE_JOIN 0
#endif
#ifndef LCM_WRT_KINDS
#define LCM_WRT_KINDS 0x2
#endif
#ifndef LCM_WRT_ORDER
#define LCM_WRT_ORDER 1
#endif
#ifndef LCM_WRT_ORDER_GROUPS
#define LCM_WRT_ORDER_GROUPS 6
#endif
#ifndef LCM_WRT_CASE
#define LCM_WRT_CASE 1
#endif
#ifndef LCM_WRT_MAXDICT
#define LCM_WRT_MAXDICT (1u << 16)
#endif
#ifndef LCM_WRT_SAMPLE_BYTES
#define LCM_WRT_SAMPLE_BYTES (size_t(16) << 20)
#endif
#ifndef LCM_WRT_FORCE_K
#define LCM_WRT_FORCE_K 0
#endif
#ifndef LCM_WRT_FORCE_K_LARGE
#define LCM_WRT_FORCE_K_LARGE 140
#endif
#ifndef LCM_WRT_MAX_N1
#define LCM_WRT_MAX_N1 255
#endif
#ifndef LCM_WRT_MIN_COUNT
#define LCM_WRT_MIN_COUNT 3
#endif
#ifndef LCM_TB_BIG
#define LCM_TB_BIG 25
#endif
#ifndef LCM_TB_HUGE
#define LCM_TB_HUGE 25
#endif
#ifndef LCM_TB_MAX
#define LCM_TB_MAX 25
#endif
#ifndef LCM_MIDX_BITS
#define LCM_MIDX_BITS 25  // shared byte-match index size
#endif


struct Params {
    int lanes = 8;
    int threads = 0;  // 0 = one per lane (capped by hardware); does not change the output
    int step = 0;  // bytes per lane per round; 0 = automatic (256 below 4 MiB, else 1024)
    int wrt = 1;   // 1 = auto learned-dictionary text transform, 0 = raw bytes
};

static int table_bits_for(uint64_t n) {
    int b = 16;
    while (b < 22 && ((uint64_t)1 << b) < n) ++b;
    // Measured on enwik8 (one lane): 2^24 buckets gave -1.2% vs 2^22.
    if (n >= (64ull << 20)) b = LCM_TB_BIG;
    if (n >= (256ull << 20)) b = LCM_TB_HUGE;
    return b;
}

struct RunStats { double seconds = 0; };

// Runs the lockstep schedule. Coder is Encoder or Decoder per lane.
template <class Coder>
static void run_lanes(uint8_t *buf, uint64_t n, int L, int S, int tbits,
                      const uint8_t *wlenpack, std::vector<Coder> &coders, bool encoding, int T, bool nestok) {
    T = std::max(1, std::min(T, L));
    Shared sh;
    sh.nest = nestok;
    sh.init(tbits, LCM_MIDX_BITS ? std::max(16, LCM_MIDX_BITS) : std::max(16, std::min(24, tbits + 2)));
    std::vector<int32_t> wmaster(NWM);
    init_w(wmaster.data());
#if LCM_SMSYNC
    uint16_t smaster[512] = {};
#endif
#if LCM_APMSYNC
    std::unique_ptr<APM> ma1, ma2;
    if (L > 1) { ma1 = std::make_unique<APM>(A1N); ma2 = std::make_unique<APM>(A2N); }
    std::vector<uint32_t> ast1(L > 1 ? (size_t)A1N * 33 : 0, 0u), ast2(L > 1 ? (size_t)A2N * 33 : 0, 0u);
#endif
    const uint32_t seglen = (uint32_t)((n + L - 1) / L);
    std::vector<uint32_t> frontier(L, 0);
    std::vector<std::unique_ptr<Lane>> lanes(L);
    std::vector<Lane *> lp(L, nullptr);
    for (int i = 0; i < L; ++i) frontier[i] = (uint32_t)std::min<uint64_t>(n, (uint64_t)i * seglen);
    // Commit tasks, biggest tables first; threads take them dynamically.  Each
    // task owns disjoint state, so who runs it never changes the archive.
    static constexpr auto order = [] {
        std::array<int, NM + 1> o{};
        int q = 0;
        for (int m = 0; m < NM; ++m) if (tab_cap(m) >= 22) o[q++] = m;
        for (int m = NM - 1; m >= 0; --m) if (tab_cap(m) < 22) o[q++] = m;
        o[q] = NM;
        return o;
    }();
    const bool direct = LCM_OVERLAY && LCM_DIRECT1 && L == 1;
    // L == 1 (direct): the lane updated the shared models in place, so only the
    // match index is replayed.
    const int ntasks = NM + 1;
    const int task0 = direct ? NM : 0;
    std::atomic<int> next_task{task0};
    Barrier bar;
    bar.n = (uint32_t)T;
    std::atomic<int> alloc_bad{0};
    auto worker = [&](int t) {
#if defined(__APPLE__) && !defined(LCM_NO_QOS)
        // Lanes run in lockstep, so one lane on an E-core or preempted stalls all.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        u32buf_alloc_failed = false;
        std::vector<Lane *> mine;
        std::vector<Coder *> mcd;
        std::vector<uint32_t> stops;
        try {
            // thread t owns lanes t, t+T, t+2T, ...; it codes them interleaved byte
            // by byte (lanes are independent within a step).
            for (int li = t; li < L; li += T) {
                auto ln = std::make_unique<Lane>();
                ln->buf = buf;
                ln->sh = &sh;
#if LCM_OVERLAY && LCM_DIRECT1
                ln->shw = &sh;
                ln->direct = direct;
#endif
                ln->frontier = frontier.data();
                ln->seglen = seglen;
                ln->nlanes = (uint32_t)L;
                if (wlenpack) {
                    for (int c = 0; c < 256; ++c) ln->wlen[c] = (uint8_t)((wlenpack[c >> 2] >> ((c & 3) * 2)) & 3);
                }
                ln->start = (uint32_t)std::min<uint64_t>(n, (uint64_t)li * seglen);
                ln->end = (uint32_t)std::min<uint64_t>(n, (uint64_t)(li + 1) * seglen);
                if (!ln->direct) ln->rec.resize((size_t)S);
#if LCM_SMSYNC
                ln->srec.reserve((size_t)S * 24 + 24);
#endif
#if LCM_OVERLAY
                ln->ov_init(S);
#endif
                ln->priv_init(ln->end - ln->start);
                {
                    int lb = 12;
                    while (lb < 22 && ((uint64_t)1 << lb) < (uint64_t)(ln->end - ln->start)) ++lb;
                    ln->lidx.assign((size_t)1 << lb, 0u);
                    ln->lmask = (1u << lb) - 1;
                }
                if (ln->start < ln->end) ln->begin(); else ln->pos = ln->start;
                lp[li] = ln.get();
                lanes[li] = std::move(ln);
            }
            for (int li = t; li < L; li += T) { mine.push_back(lp[li]); mcd.push_back(&coders[li]); }
            stops.resize(mine.size());
        } catch (...) {
            alloc_bad.store(1, std::memory_order_release);
        }
        bar.wait();
        if (alloc_bad.load(std::memory_order_acquire)) return;
        const size_t K = mine.size();
        uint32_t ncommit = 0;
        for (;;) {
            for (size_t q = 0; q < K; ++q) {
                Lane *me = mine[q];
                me->step_begin = me->pos;
                me->nrec = 0;
#if LCM_APMSYNC
                for (int q = 0; q < AQ; ++q) { me->arec[0][q].clear(); me->arec[1][q].clear(); }
#endif
#if LCM_SMSYNC
                me->srec.clear();
#endif
#if LCM_OVERLAY
                me->ov_clear();
#endif
                stops[q] = (uint32_t)std::min<uint64_t>(me->end, (uint64_t)me->pos + S);
            }
            if (K == 1) {
                Lane *me = mine[0];
                Coder &cd = *mcd[0];
                const uint32_t stop = stops[0];
                if (encoding) {
                    while (me->pos < stop) me->code_byte(cd, (int)buf[me->pos]);
                } else {
                    while (me->pos < stop) me->code_byte(cd, -1);
                }
            } else {
                for (bool any = true; any;) {
                    any = false;
                    for (size_t q = 0; q < K; ++q) {
                        Lane *me = mine[q];
                        if (me->pos >= stops[q]) continue;
                        any = true;
                        if (encoding) me->code_byte(*mcd[q], (int)buf[me->pos]);
                        else me->code_byte(*mcd[q], -1);
                    }
                }
            }
            if (u32buf_alloc_failed) alloc_bad.store(1, std::memory_order_release);
            bar.wait();
            if (alloc_bad.load(std::memory_order_acquire)) return;
            // commit phase: nobody reads shared state or frontiers here
            for (size_t q = 0; q < K; ++q) frontier[t + (int)q * T] = mine[q]->pos;
            for (int k; (k = next_task.fetch_add(1, std::memory_order_relaxed)) < ntasks;) {
                if (order[k] < NM) commit_model(sh, order[k], lp.data(), L);
                else commit_match(sh, lp.data(), L);
            }
#if LCM_MIXSYNC
            if (L > 1) sync_mixers(wmaster.data(), lp.data(), L, t, T);
#endif
#if LCM_SMSYNC
            if (L > 1 && t == T - 1) sync_slots(smaster, lp.data(), L);
#endif
#if LCM_APMSYNC
            ++ncommit;
            if (L > 1) {
                for (int q = t; q < AQ; q += T) {
                    sync_apm(*ma1, ast1, ncommit, 0, lp.data(), L, q);
                    sync_apm(*ma2, ast2, ncommit, 1, lp.data(), L, q);
                }
            }
#endif
            bar.wait();
            if (t == 0) next_task.store(task0, std::memory_order_relaxed);  // nobody takes tasks until the next barrier
            bool all = true;
            for (int i = 0; i < L; ++i) if (lp[i]->pos < lp[i]->end) { all = false; break; }
            if (all) break;
        }
        (void)ncommit;
    };
    if (T == 1) {
        worker(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(T - 1);
        for (int t = 1; t < T; ++t) th.emplace_back(worker, t);
        worker(0);
        for (auto &x : th) x.join();
    }
    if (alloc_bad.load(std::memory_order_acquire)) throw std::bad_alloc();
}

static inline void put_u64(std::vector<uint8_t> &o, uint64_t v) { for (int i = 0; i < 8; ++i) o.push_back((uint8_t)(v >> (8 * i))); }
static inline uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (8 * i); return v; }
static inline void put_u32(std::vector<uint8_t> &o, uint32_t v) { for (int i = 0; i < 4; ++i) o.push_back((uint8_t)(v >> (8 * i))); }
static inline uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= (uint32_t)p[i] << (8 * i); return v; }

// Fast 64-bit whole-file integrity hash.  It is not cryptographic; it exists
// so structural or payload corruption is rejected instead of silently decoding
// to the wrong bytes.  The word-wise loop hashes eight bytes per multiply.
static inline uint64_t integrity_hash(const uint8_t *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    while (n >= 8) {
        uint64_t x;
        if constexpr (std::endian::native == std::endian::little) {
            std::memcpy(&x, p, 8);
        } else {
            x = 0;
            for (int i = 0; i < 8; ++i) x |= (uint64_t)p[i] << (8 * i);
        }
        h = (h ^ x) * 1099511628211ull;
        p += 8;
        n -= 8;
    }
    while (n--) h = (h ^ *p++) * 1099511628211ull;
    h ^= h >> 32;
    h *= 0xd6e8feb86659fd93ull;
    h ^= h >> 32;
    return h;
}

// Version 6 places a reversible input-learned WRT token stream in front of the
// lockstep model when scale and a text-density sample say it can pay.  The WRT
// code alphabet is stored as a 32-byte mask in the archive; those otherwise
// punctuation/control-valued code bytes are treated as word bytes by the word
// contexts.  Everything is learned from the input itself and the transform is
// independent of the number of worker threads.
static constexpr uint8_t kVersion = 7;
static constexpr uint8_t kFlagWrt = 0x80;
static constexpr uint8_t kFlagRec = 0x40;
static constexpr uint8_t kFlagNest = 0x20;
static constexpr uint8_t kTbBits = 0x1f;

// Stored form (lanes = 0): used when modelling would expand the input.
inline std::vector<uint8_t> store(const uint8_t *in, size_t n) {
    std::vector<uint8_t> out = {'L', 'C', 'M', '1', kVersion, 0, 0, 0};
    put_u64(out, n);
    out.push_back(16);
    out.insert(out.end(), in, in + n);
    put_u64(out, integrity_hash(in, n));
    return out;
}

static inline int default_threads(int L, int threads) {
    return threads > 0 ? threads : std::min<int>(L, (int)std::max(1u, std::thread::hardware_concurrency()));
}

// Extract the WRT code lengths from a mode-1 stream and pack them as two bits
// per byte value.  Single-byte WRT codes are whole lexical atoms; multi-byte
// codes need their continuations so the word model can close the token at the
// right boundary even when space_join removed the following literal space.
static inline bool wrt_lengths(const uint8_t *in, size_t n, uint8_t *packed) {
    if (n < 22 || std::memcmp(in, "WRT1", 4) != 0 || in[4] != 1) return false;
    const unsigned K = in[13], n1 = in[14], n2 = in[15];
    if (!K || n1 + n2 + unsigned(in[16]) != K) return false;
    const size_t at = 21 + ((in[20] & 2) ? 1 : 0);
    if (at + K > n) return false;
    std::memset(packed, 0, 64);
    for (size_t i = 0; i < K; ++i) {
        const unsigned len = i < n1 ? 1 : (i < n1 + n2 ? 2 : 3);
        const uint8_t c = in[at + i];
        packed[c >> 2] |= (uint8_t)(len << ((c & 3) * 2));
    }
    return true;
}

#ifndef LCM_RECSIM
#define LCM_RECSIM 1
#endif
// Contiguous-sample nesting quality gate for the optional delimiter-stack
// contexts.  It uses only punctuation balance, not any file-format tokens.
static inline bool nesting_wellformed(const uint8_t *in, size_t n) {
    const size_t z = std::min<size_t>(n, 65536);
    if (z < 1024) return true;
    uint32_t st[256], sp = 0, ev = 0, bad = 0;
    for (size_t i = 0; i < z; ++i) {
        const uint8_t c = in[i];
        int t = 0, close = 0;
        if (c == '(') t = 1; else if (c == '[') t = 2; else if (c == '{') t = 3; else if (c == '<') t = 4;
        else if (c == ')') { t = 1; close = 1; } else if (c == ']') { t = 2; close = 1; }
        else if (c == '}') { t = 3; close = 1; } else if (c == '>') { t = 4; close = 1; }
        if (!t) continue;
        ++ev;
        if (!close) { if (sp < 256) st[sp++] = (uint32_t)t; }
        else {
            if (!sp || st[sp - 1] != (uint32_t)t) ++bad;
            else --sp;
        }
    }
    return ev >= 100 && bad * 10 < ev;
}


// Automatic reversible record-similarity ordering.  Nothing in the delimiter,
// key line, or trailing signature is fixed: the delimiter is the highest-
// coverage repeated line prefix found in the input, the header key is the
// first highly variable line inside those records, and the trailing signature
// prefix is the most common bracketed ``prefix:value`` prefix found in record
// tails.  The transform is omitted unless the full input really is covered by
// hundreds of moderate-sized records.
struct RecCand {
    std::string key;
    uint32_t count = 0;
    size_t first = 0, last = 0;
    double score = 0;
};

static inline std::string rec_norm(const uint8_t *p, size_t n, size_t maxn) {
    std::string r;
    bool ws = true;  // trim leading whitespace and collapse runs
    for (size_t i = 0; i < n && r.size() < maxn; ++i) {
        uint8_t c = p[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (!ws) { r.push_back(' '); ws = true; }
        } else {
            if (c >= 'A' && c <= 'Z') c = (uint8_t)(c + 32);
            r.push_back((char)c);
            ws = false;
        }
    }
    while (!r.empty() && r.back() == ' ') r.pop_back();
    return r;
}

static inline bool rec_closing_line(const std::string &k) {
    size_t i = 0;
    while (i < k.size() && (k[i] == ' ' || k[i] == '\t')) ++i;
    while (i < k.size() && !(k[i] >= 'a' && k[i] <= 'z') && !(k[i] >= 'A' && k[i] <= 'Z') && !(k[i] >= '0' && k[i] <= '9')) {
        if (k[i] == '/') return true;
        ++i;
    }
    return false;
}

static inline void rec_line_matches(const uint8_t *in, size_t n, const std::string &key, std::vector<uint32_t> &pos) {
    pos.clear();
    const size_t k = key.size();
    if (!k || k > n) return;
    if (!std::memcmp(in, key.data(), k)) pos.push_back(0);
    for (size_t i = 0; i + 1 + k <= n; ++i) {
        if (in[i] == '\n' && !std::memcmp(in + i + 1, key.data(), k)) pos.push_back((uint32_t)(i + 1));
    }
}

// Find record starts.  Returns false for inputs whose bytes are not at least
// 85% covered by 500..500000 records with 200 B..200 KB median size.
static inline bool recsim_detect(const uint8_t *in, size_t n, std::vector<uint32_t> &pos, size_t &prefix, std::string &delim) {
    if (!LCM_RECSIM || n < (size_t(4) << 20) || n > 0xfffffffeull) return false;
    const size_t sn = std::min<size_t>(n, size_t(4) << 20);
    struct Ent { uint32_t count = 0, full = 0; size_t first = 0, last = 0; };
    std::map<std::string, Ent> mp;
    static constexpr size_t plen[6] = {4, 8, 12, 16, 24, 32};
    size_t ls = 0;
    while (ls < sn) {
        size_t le = ls;
        while (le < sn && in[le] != '\n') ++le;
        const size_t llen = le - ls;
        size_t have = 0;
        for (size_t q = 0; q < 6; ++q) {
            const size_t z = std::min(llen, plen[q]);
            if (z >= 4 && z != have) {
                have = z;
                std::string k((const char *)in + ls, z);
                Ent &e = mp[k];
                if (!e.count) e.first = ls;
                e.last = ls;
                ++e.count;
                e.full += z == llen;
            }
        }
        ls = le + (le < sn);
    }
    std::vector<RecCand> cs;
    for (const auto &kv : mp) {
        const std::string &k = kv.first;
        const Ent &e = kv.second;
        if (e.count < 24 || e.count < 2) continue;
        bool syntax = false;
        for (char ch : k) {
            const bool an = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9');
            syntax |= !an && ch != ' ' && ch != '\t';
        }
        if (!syntax) continue;
        size_t ind = 0;
        while (ind < k.size() && (k[ind] == ' ' || k[ind] == '\t')) ++ind;
        if (ind < k.size() && ((k[ind] >= 'a' && k[ind] <= 'z') || (k[ind] >= 'A' && k[ind] <= 'Z') || (k[ind] >= '0' && k[ind] <= '9'))) continue;
        bool hasword = false;
        for (char ch : k) hasword |= (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
        if (!hasword && k.size() > 2) continue;
        const double mean = (double)(e.last - e.first + 1) / (double)e.count;
        if (mean < 100.0 || mean > 300000.0) continue;
        const double fullf = (double)e.full / (double)e.count;
        if (fullf < 0.35 && k.size() > 2) continue;  // otherwise it is merely a common content-line prefix
        double score = (double)e.count * (1.0 + std::min<size_t>(k.size(), 24) / 24.0) / (1.0 + ind);
        score *= 0.1 + fullf;
        bool inner_ws = false;
        for (size_t z = ind + 1; z < k.size(); ++z) inner_ws |= k[z] == ' ' || k[z] == '\t';
        if (inner_ws) score *= 0.2;
        if (rec_closing_line(k)) score *= 0.2;
        cs.push_back({k, e.count, e.first, e.last, score});
    }
    std::sort(cs.begin(), cs.end(), [](const RecCand &a, const RecCand &b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.count != b.count) return a.count > b.count;
        return a.key < b.key;
    });
    if (cs.size() > 64) cs.resize(64);
    std::vector<uint32_t> lens, spos;
    for (const RecCand &c : cs) {
        // Cheaply reject ordinary repeated content lines before paying for a
        // whole-file scan: a record delimiter's sample gaps must already have
        // a moderate median and extrapolate to hundreds of full-input records.
        rec_line_matches(in, sn, c.key, spos);
        if (spos.size() < 24) continue;
        const double estrec = (double)spos.size() * (double)n / (double)sn;
        if (estrec < 450.0 || estrec > 550000.0) continue;
        std::vector<uint32_t> sg;
        for (size_t i = 1; i < spos.size(); ++i) sg.push_back(spos[i] - spos[i - 1]);
        std::nth_element(sg.begin(), sg.begin() + sg.size() / 2, sg.end());
        const uint32_t smed = sg[sg.size() / 2];
        if (smed < 180 || smed > 240000) continue;
        rec_line_matches(in, n, c.key, pos);
        if (!pos.empty()) {
            for (uint32_t &q : pos) if (q) --q;  // the newline belongs with the following record
        }
        const size_t R = pos.size();
        if (R < 500 || R > 500000 || !R || pos[0] >= n) continue;
        const size_t cov = n - pos[0];
        if (cov * 20 < n * 17) continue;
        lens.clear();
        lens.reserve(R);
        for (size_t i = 0; i < R; ++i) {
            const size_t e = i + 1 < R ? pos[i + 1] : n;
            if (e <= pos[i]) { lens.clear(); break; }
            lens.push_back((uint32_t)(e - pos[i]));
        }
        if (lens.size() != R) continue;
        std::vector<uint32_t> med = lens;
        std::nth_element(med.begin(), med.begin() + med.size() / 2, med.end());
        const uint32_t m = med[med.size() / 2];
        if (m < 200 || m > 200000) continue;
        prefix = pos[0];
        delim = c.key;
        return true;
    }
    pos.clear();
    return false;
}

static inline int rec_header_line(const uint8_t *in, const std::vector<uint32_t> &pos, size_t n) {
    std::map<std::string, uint32_t> seen[6];
    uint32_t present[6] = {};
    const size_t R = std::min<size_t>(pos.size(), 160);
    for (size_t r = 0; r < R; ++r) {
        size_t p = pos[r], e = r + 1 < pos.size() ? pos[r + 1] : n;
        int li = 0;
        while (li < 6 && p < e) {
            size_t z = p;
            while (z < e && in[z] != '\n') ++z;
            std::string v = rec_norm(in + p, z - p, 128);
            if (!v.empty()) { ++present[li]; ++seen[li][v]; }
            ++li;
            p = z + (z < e);
        }
    }
    for (int i = 0; i < 6; ++i)
        if (present[i] >= R / 2 && seen[i].size() * 2 >= present[i]) return i;
    return 0;
}

static inline std::string rec_line_key(const uint8_t *in, size_t a, size_t b, int want) {
    size_t p = a;
    for (int li = 0; li <= want && p < b; ++li) {
        size_t z = p;
        while (z < b && in[z] != '\n') ++z;
        if (li == want) return rec_norm(in + p, z - p, 96);
        p = z + (z < b);
    }
    return rec_norm(in + a, b - a, 96);
}

// Discover the most frequent normalized prefix before ':' inside doubled
// square-bracket fields in record tails.  The delimiter is punctuation-level
// syntax; the semantic prefix itself is entirely learned.
static inline std::string rec_tail_prefix(const uint8_t *in, const std::vector<uint32_t> &pos, size_t n) {
    std::map<std::string, uint32_t> cnt;
    const size_t R = std::min<size_t>(pos.size(), 384);
    for (size_t r = 0; r < R; ++r) {
        const size_t a = pos[r], b = r + 1 < pos.size() ? pos[r + 1] : n;
        const size_t tw = std::min<size_t>(b - a, 4096);
        const size_t t0 = b - tw;
        for (size_t i = t0; i + 4 < b; ++i) {
            if (in[i] != '[' || in[i + 1] != '[') continue;
            size_t z = i + 2;
            while (z + 1 < b && z < i + 162 && !(in[z] == ']' && in[z + 1] == ']')) ++z;
            if (z + 1 >= b) continue;
            const uint8_t *q = in + i + 2;
            size_t qn = z - (i + 2), colon = qn;
            for (size_t k = 0; k < qn; ++k) if (q[k] == ':') { colon = k; break; }
            if (!colon || colon >= qn || colon > 40) continue;
            std::string pre = rec_norm(q, colon, 40);
            bool alpha = false;
            for (char c : pre) alpha |= (c >= 'a' && c <= 'z');
            if (alpha && pre.size() >= 2) ++cnt[pre];
            i = z + 1;
        }
    }
    std::string best;
    uint32_t bc = 0;
    for (const auto &kv : cnt)
        if (kv.second > bc || (kv.second == bc && kv.first < best)) { bc = kv.second; best = kv.first; }
    return bc >= 16 ? best : std::string();
}

static inline std::string rec_tail_key(const uint8_t *in, size_t a, size_t b, const std::string &want) {
    if (want.empty()) return std::string();
    std::vector<std::string> vals;
    const size_t tw = std::min<size_t>(b - a, 8192);
    const size_t t0 = b - tw;
    for (size_t i = t0; i + 4 < b && vals.size() < 8; ++i) {
        if (in[i] != '[' || in[i + 1] != '[') continue;
        size_t z = i + 2;
        while (z + 1 < b && z < i + 180 && !(in[z] == ']' && in[z + 1] == ']')) ++z;
        if (z + 1 >= b) continue;
        const uint8_t *q = in + i + 2;
        const size_t qn = z - (i + 2);
        size_t colon = qn;
        for (size_t k = 0; k < qn; ++k) if (q[k] == ':') { colon = k; break; }
        if (!colon || colon >= qn) { i = z + 1; continue; }
        if (rec_norm(q, colon, 40) != want) { i = z + 1; continue; }
        size_t vn = qn - colon - 1;
        for (size_t k = 0; k < vn; ++k) if (q[colon + 1 + k] == '|') { vn = k; break; }
        std::string v = rec_norm(q + colon + 1, vn, 96);
        if (!v.empty() && std::find(vals.begin(), vals.end(), v) == vals.end()) vals.push_back(v);
        i = z + 1;
    }
    std::sort(vals.begin(), vals.end());
    if (vals.size() > 4) vals.resize(4);
    std::string r;
    for (const std::string &v : vals) {
        if (!r.empty()) r.push_back(1);
        r += v;
    }
    return r;
}

static inline void recsim_write_meta(std::vector<uint8_t> &meta, const std::vector<uint32_t> &order, uint64_t prefix, const std::string &delim) {
    const uint32_t R = (uint32_t)order.size();
    uint32_t bits = 1;
    while ((uint64_t(1) << bits) < R) ++bits;
    const size_t nb = ((size_t)R * bits + 7) / 8;
    const size_t dl = std::min<size_t>(delim.size(), 255);
    meta.assign(19 + dl + nb + 8, 0);
    std::memcpy(meta.data(), "RCR1", 4);
    for (int i = 0; i < 4; ++i) meta[4 + i] = (uint8_t)(R >> (8 * i));
    for (int i = 0; i < 8; ++i) meta[8 + i] = (uint8_t)(prefix >> (8 * i));
    meta[16] = (uint8_t)bits;
    meta[17] = (uint8_t)dl;
    meta[18] = 0;
    std::memcpy(meta.data() + 19, delim.data(), dl);
    size_t at = 19 + dl;
    for (uint32_t j = 0; j < R; ++j) {
        const uint32_t v = order[j];
        for (uint32_t k = 0; k < bits; ++k) {
            if ((v >> k) & 1u) meta[at + ((size_t)j * bits + k) / 8] |= (uint8_t)(1u << (((size_t)j * bits + k) & 7));
        }
    }
    const uint32_t total = (uint32_t)meta.size();
    for (int i = 0; i < 4; ++i) meta[meta.size() - 8 + i] = (uint8_t)(total >> (8 * i));
    std::memcpy(meta.data() + meta.size() - 4, "RCR1", 4);
    (void)at;
}

// Produce reordered input plus a separately compressed compact permutation.
static inline bool recsim_forward(const uint8_t *in, size_t n, std::vector<uint8_t> &out, std::vector<uint8_t> &meta) {
    std::vector<uint32_t> pos;
    size_t prefix = 0;
    std::string delim;
    if (!recsim_detect(in, n, pos, prefix, delim)) return false;
    const size_t R = pos.size();
    const int hline = rec_header_line(in, pos, n);
    const std::string tpre = rec_tail_prefix(in, pos, n);
    struct Ent { uint32_t id, a, b; std::string key; };
    std::vector<Ent> es(R);
    for (size_t i = 0; i < R; ++i) {
        const size_t a = pos[i], b = i + 1 < R ? pos[i + 1] : n;
        std::string tk = rec_tail_key(in, a, b, tpre);
        std::string hk = rec_line_key(in, a, b, hline);
        std::string key;
        key.reserve(tk.size() + hk.size() + 3);
        key.push_back(tk.empty() ? 2 : 1);
        key += tk;
        key.push_back(2);
        key += hk;
        es[i] = {(uint32_t)i, (uint32_t)a, (uint32_t)b, std::move(key)};
    }
    std::vector<uint32_t> idx(R);
    for (uint32_t i = 0; i < R; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](uint32_t x, uint32_t y) {
        if (es[x].key != es[y].key) return es[x].key < es[y].key;
        return x < y;
    });
    out.clear();
    out.reserve(n);
    out.insert(out.end(), in, in + prefix);
    for (uint32_t id : idx) out.insert(out.end(), in + es[id].a, in + es[id].b);
    recsim_write_meta(meta, idx, prefix, delim);
    return out.size() == n;
}

static inline bool recsim_parse_meta(const std::vector<uint8_t> &meta, uint32_t &R, uint64_t &prefix, std::vector<uint32_t> &order, std::string &delim) {
    if (meta.size() < 27 || std::memcmp(meta.data(), "RCR1", 4) || std::memcmp(meta.data() + meta.size() - 4, "RCR1", 4)) return false;
    if (get_u32(meta.data() + meta.size() - 8) != meta.size()) return false;
    R = get_u32(meta.data() + 4);
    prefix = get_u64(meta.data() + 8);
    const uint32_t bits = meta[16];
    const size_t dl = meta[17];
    if (!R || R > 500000 || !bits || bits > 32 || !dl) return false;
    const size_t nb = ((size_t)R * bits + 7) / 8;
    if (meta.size() != 19 + dl + nb + 8) return false;
    delim.assign((const char *)meta.data() + 19, dl);
    order.assign(R, 0);
    std::vector<uint8_t> seen(R, 0);
    for (uint32_t j = 0; j < R; ++j) {
        uint32_t v = 0;
        for (uint32_t k = 0; k < bits; ++k)
            if (meta[19 + dl + ((size_t)j * bits + k) / 8] & (uint8_t)(1u << (((size_t)j * bits + k) & 7))) v |= 1u << k;
        if (v >= R || seen[v]) return false;
        seen[v] = 1;
        order[j] = v;
    }
    return true;
}

static inline bool recsim_inverse(const std::vector<uint8_t> &sorted, const std::vector<uint8_t> &meta, std::vector<uint8_t> &out) {
    uint32_t R = 0;
    uint64_t prefix = 0;
    std::vector<uint32_t> order;
    std::string delim;
    if (!recsim_parse_meta(meta, R, prefix, order, delim) || prefix > sorted.size()) return false;
    // Record lengths do not need to occupy metadata: every record still starts
    // with the learned line delimiter, so the sorted boundaries are recovered
    // by one byte scan and then validated exactly.
    std::vector<uint32_t> pos;
    rec_line_matches(sorted.data(), sorted.size(), delim, pos);
    for (uint32_t &q : pos) if (q && sorted[q - 1] == '\n') --q;
    if (pos.size() != R || pos.empty() || pos[0] != prefix) return false;
    std::vector<uint64_t> len(R, 0), off(R, 0);
    for (uint32_t j = 0; j < R; ++j) {
        const uint64_t a = pos[j];
        const uint64_t b = j + 1 < R ? pos[j + 1] : (uint64_t)sorted.size();
        if (b <= a) return false;
        len[order[j]] = b - a;
    }
    uint64_t p = prefix;
    for (uint32_t id = 0; id < R; ++id) {
        off[id] = p;
        p += len[id];
        if (p > sorted.size()) return false;
    }
    if (p != sorted.size()) return false;
    out.assign(sorted.begin(), sorted.begin() + (size_t)prefix);
    out.resize(sorted.size());
    for (uint32_t j = 0; j < R; ++j) {
        const uint32_t id = order[j];
        const uint64_t z = len[id];
        if ((uint64_t)pos[j] + z > sorted.size() || off[id] + z > out.size()) return false;
        std::memmove(out.data() + off[id], sorted.data() + pos[j], (size_t)z);
    }
    return true;
}
// Cheap scale-independent text test over up to 64 KiB of evenly spaced input.
// It is only a transform gate: WRT itself still has to learn a dictionary and
// prove that it shrinks this particular input.
static inline bool text_rich(const uint8_t *in, size_t n) {
    const size_t want = std::min<size_t>(n, 65536);
    if (!want) return false;
    const size_t stride = std::max<size_t>(1, n / want);
    size_t cnt = 0, good = 0, letters = 0;
    for (size_t pos = 0; pos < n && cnt < want; pos += stride, ++cnt) {
        const uint8_t c = in[pos];
        const bool g = (c >= 32 && c <= 126) || c == '\n' || c == '\r' || c == '\t' || c >= 128;
        good += g;
        letters += (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }
    return good * 5 >= cnt * 4 && letters * 8 >= cnt;
}

inline std::vector<uint8_t> compress(const uint8_t *in, size_t n, const Params &prm) {
    std::vector<uint8_t> rbuf, rmeta;
    bool use_rec = LCM_RECSIM && recsim_forward(in, n, rbuf, rmeta);
    const uint8_t *xin = use_rec ? rbuf.data() : in;
    std::vector<uint8_t> wbuf;
    uint8_t wlenpack[64] = {};
    bool use_wrt = false;
    // Small inputs cannot amortise a learned dictionary through this byte-wise
    // model; below 4 MiB the raw engine is both smaller and faster.  Above it,
    // WRT still has to shrink the input by at least 5% after paying its own
    // dictionary and chunk table.
    if (prm.wrt && n >= (size_t(4) << 20) && text_rich(xin, n)) {
        pipr_wrt::Options wopt = pipr_wrt::backend_options(true);
        wopt.space_join = LCM_WRT_SPACE_JOIN != 0;
        wopt.kinds = LCM_WRT_KINDS;
        wopt.order = LCM_WRT_ORDER;
        wopt.order_groups = LCM_WRT_ORDER_GROUPS;
        wopt.case_xform = LCM_WRT_CASE != 0;
        wopt.max_dict = LCM_WRT_MAXDICT;
        wopt.sample_bytes = LCM_WRT_SAMPLE_BYTES;
        wopt.force_k = n >= (64ull << 20) && LCM_WRT_FORCE_K_LARGE ? LCM_WRT_FORCE_K_LARGE : LCM_WRT_FORCE_K;
        wopt.max_n1 = LCM_WRT_MAX_N1;
        wopt.min_count = LCM_WRT_MIN_COUNT;
        wopt.threads = std::max(1, prm.threads ? prm.threads : (int)std::max(1u, std::thread::hardware_concurrency()));
        pipr_wrt::Stats wst;
        pipr_wrt::forward(xin, n, wbuf, wopt, &wst);
        if (!wst.bypass && pipr_wrt::is_wrt(wbuf.data(), wbuf.size()) && wbuf.size() * 20 < n * 19 &&
            wrt_lengths(wbuf.data(), wbuf.size(), wlenpack)) {
            use_wrt = true;
        }
    }

    std::vector<uint8_t> work;
    if (use_wrt) work = std::move(wbuf);
    else work.assign(xin, xin + n);
    if (use_rec) work.insert(work.end(), rmeta.begin(), rmeta.end());
    const size_t cn = work.size();
    int L = std::max(1, std::min(64, prm.lanes));
    if (cn < (size_t)L * 16384) L = std::max<int>(1, (int)(cn / 16384));
    const int S = prm.step > 0 ? std::min(65535, prm.step) : (cn < (4u << 20) ? 256 : 4096);
    const int tb = table_bits_for(use_wrt ? n : cn);
    std::vector<Encoder> enc(L);
    const bool use_nest = nesting_wellformed(in, n);
    if (cn) run_lanes(work.data(), cn, L, S, tb, use_wrt ? wlenpack : nullptr, enc, true, default_threads(L, prm.threads), use_nest);
    for (auto &e : enc) e.flush();
    std::vector<uint8_t> out = {'L', 'C', 'M', '1', kVersion, (uint8_t)L, (uint8_t)(S & 255), (uint8_t)(S >> 8)};
    put_u64(out, cn);
    out.push_back((uint8_t)((use_wrt ? kFlagWrt : 0) | (use_rec ? kFlagRec : 0) | (use_nest ? kFlagNest : 0) | tb));
    if (use_wrt) out.insert(out.end(), wlenpack, wlenpack + 64);
    for (auto &e : enc) put_u64(out, e.out.size());
    for (auto &e : enc) out.insert(out.end(), e.out.begin(), e.out.end());
    put_u64(out, integrity_hash(in, n));
    if (out.size() > n + 25) return store(in, n);
    return out;
}

// Decoder resource policy.  Constant-data LCM streams measure below about
// 1500:1; 4096:1 leaves compatibility headroom while coupling the attacker-
// declared model input size to bytes actually supplied.  The structurally
// inherited absolute bound is the format's existing uint32-position range.
#ifndef LCM_DECODE_EXPANSION
#define LCM_DECODE_EXPANSION 4096u
#endif
#ifndef LCM_DECODE_OUTPUT_FLOOR
#define LCM_DECODE_OUTPUT_FLOOR (1ull << 20)
#endif

inline bool lcm_output_plausible(uint64_t n, size_t compressed_len) {
    const uint64_t scaled = compressed_len > std::numeric_limits<uint64_t>::max() / LCM_DECODE_EXPANSION
        ? std::numeric_limits<uint64_t>::max() : (uint64_t)compressed_len * LCM_DECODE_EXPANSION;
    return n <= std::max<uint64_t>(LCM_DECODE_OUTPUT_FLOOR, scaled) &&
           n <= (uint64_t)std::numeric_limits<size_t>::max();
}

inline bool decompress(const uint8_t *in, size_t len, std::vector<uint8_t> &out, std::string &err, int threads = 0) {
    if (len < 25 || std::memcmp(in, "LCM1", 4) != 0 || in[4] != kVersion) { err = "not an LCM1 v7 stream"; return false; }
    const uint64_t want_hash = get_u64(in + len - 8);
    const size_t data_end = len - 8;
    const int L = in[5];
    const int S = in[6] | (in[7] << 8);
    const uint64_t n = get_u64(in + 8);
    const bool use_wrt = (in[16] & kFlagWrt) != 0;
    const bool use_rec = (in[16] & kFlagRec) != 0;
    const bool use_nest = (in[16] & kFlagNest) != 0;
    const int tb = in[16] & kTbBits;
    uint8_t wlenpack[64] = {};
    size_t off = 17;
    if (use_wrt) {
        if (len < off + 64) { err = "truncated LCM1 WRT token table"; return false; }
        std::memcpy(wlenpack, in + off, 64);
        off += 64;
    }
    if (L == 0) {
        if (n != data_end - off) { err = "bad LCM1 stored length"; return false; }
        out.assign(in + off, in + data_end);
        if (use_wrt) {
            std::vector<uint8_t> raw;
            if (!pipr_wrt::inverse(out, raw, std::max(1, threads))) { err = "WRT inversion failed"; return false; }
            out = std::move(raw);
        }
        if (integrity_hash(out.data(), out.size()) != want_hash) { err = "LCM1 integrity hash mismatch"; out.clear(); return false; }
        return true;
    }
    if (L > 64 || S < 1 || tb < 16 || tb > LCM_TB_MAX || n > 0xffffffffull - 1 ||
        !lcm_output_plausible(n, len)) { err = "bad LCM1 header"; return false; }
    // Encoder-derived structural bounds: small inputs never use more than one
    // lane per 16 KiB, and table bits are selected from the modelled size.
    // WRT can reduce text by at most 41:1 for encoder-written <=40-byte tokens,
    // so six bits of slack preserves that valid worst case while still denying
    // tiny streams immediate access to the largest tables.
    const uint64_t lane_floor = std::max<uint64_t>(1, n / 16384);
    const int natural_tb = table_bits_for(n);
    const int tb_slack = use_wrt ? 6 : 1;
    const uint64_t big_table_floor = use_wrt ? ((64ull << 20) / 41) : (60ull << 20);
    if ((uint64_t)L > lane_floor || tb > natural_tb + tb_slack || (tb >= 23 && n < big_table_floor)) {
        err = "implausible LCM1 lane/table parameters";
        return false;
    }
    if (data_end < off + 8ull * L) { err = "truncated LCM1 header"; return false; }
    std::vector<Decoder> dec(L);
    size_t stream_off = off + 8ull * L;
    size_t pos = stream_off;
    for (int i = 0; i < L; ++i) {
        const uint64_t sz = get_u64(in + off + 8ull * i);
        if (sz > data_end - pos) { err = "truncated LCM1 stream"; return false; }
        dec[i].init(in + pos, (size_t)sz);
        pos += (size_t)sz;
    }
    if (pos != data_end) { err = "trailing bytes in LCM1 stream"; return false; }
    out.assign((size_t)n, 0);
    if (n) run_lanes(out.data(), n, L, S, tb, use_wrt ? wlenpack : nullptr, dec, false, default_threads(L, threads), use_nest);
    std::vector<uint8_t> rmeta;
    if (use_rec) {
        if (out.size() < 27 || std::memcmp(out.data() + out.size() - 4, "RCR1", 4)) { err = "missing LCM1 record metadata"; out.clear(); return false; }
        const uint32_t msz = get_u32(out.data() + out.size() - 8);
        if (!msz || msz > out.size()) { err = "bad LCM1 record metadata"; out.clear(); return false; }
        const size_t m0 = out.size() - msz;
        rmeta.assign(out.begin() + m0, out.end());
        out.resize(m0);
    }
    if (use_wrt) {
        std::vector<uint8_t> raw;
        if (!pipr_wrt::inverse(out, raw, std::max(1, default_threads(L, threads)))) { err = "WRT inversion failed"; return false; }
        out = std::move(raw);
    }
    if (use_rec) {
        std::vector<uint8_t> raw;
        if (!recsim_inverse(out, rmeta, raw)) { err = "record ordering inversion failed"; out.clear(); return false; }
        out = std::move(raw);
    }
    if (integrity_hash(out.data(), out.size()) != want_hash) { err = "LCM1 integrity hash mismatch"; out.clear(); return false; }
    return true;
}

}  // namespace pipr_lcm
