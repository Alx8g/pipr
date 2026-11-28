// pipr_pcm.hpp -- PCM: parallel lean context mixing back end.
//
// The input is cut into L contiguous lanes; each lane is coded by its own
// lean bit-history context mixer on its own thread (encode and decode are
// symmetric, so decode is just as parallel).  Per lane model:
//   order 1 and 2 (direct nibble trees), orders 3, 4, 6 and a word context
//   (hashed, nibble-addressed 16-byte buckets, three-way associative inside
//   one 64-byte line, prefetched a nibble ahead), a match model, bit-history
//   states mapped by adaptive StateMaps, two NEON mixers (selected by partial
//   byte x match state and by match state x which orders were seen) averaged
//   in the logistic domain, one order-1 APM, and a 32-bit binary arithmetic
//   coder.  The wide variant (default) adds order 0, 5, 8 and a word-bigram
//   context; the lean variant is about 1.4x faster.
//
// Every lane starts from a copy of one model that was trained (while coding)
// on a short serial warm-up head, so lanes do not start cold; the decoder
// decodes the head, clones the model and runs the lanes in parallel the same
// way, so decode is as parallel as encode.  All arithmetic is integer: the
// bitstream is identical on NEON and scalar builds.
//
// Container "PCM1" (little-endian):
//   0  4  magic "PCM1"
//   4  1  version (2)
//   5  1  lanes L (0 = stored: N raw bytes follow at offset 24)
//   6  1  hash table log2 (buckets of 16 bytes)
//   7  1  match index log2
//   8  8  raw length N
//   16 8  warm-up head length H (coded serially first)
//   24 8*(L+1) stream lengths (head, lane 0..L-1), then the streams.
// Lane i covers bytes [H + i*(N-H)/L, H + (i+1)*(N-H)/L).

#pragma once

#include "pipr_wrt.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifndef PCM_MIXSETS
#define PCM_MIXSETS 1280
#endif
#ifndef PCM_MIX2
#define PCM_MIX2 1
#endif
#ifndef PCM_APMS
#define PCM_APMS 1
#endif
#ifndef PCM_LR
#define PCM_LR 3
#endif

namespace pipr_pcm {

using U8 = uint8_t;
using U16 = uint16_t;
using U32 = uint32_t;
using U64 = uint64_t;

static inline U32 mix32(U32 h) {
    h ^= h >> 16; h *= 0x7feb352dU; h ^= h >> 15; h *= 0x846ca68bU; h ^= h >> 16;
    return h;
}
static inline U32 hc(U32 a, U32 b) { return mix32(a * 0x9E3779B1u + b * 0x85EBCA77u + 0x7F4A7C15u); }

// ------------------------------------------------------------------ tables
#ifndef PCM_RATE_K
#define PCM_RATE_K 0.75
#endif
#ifndef PCM_RATE_B
#define PCM_RATE_B 1.1
#endif

struct Tabs {
    int16_t st[4096];   // stretch(p12)
    int16_t sq[4096];   // squash(d+2048)
    U8 nex[256][2];     // bit-history state transitions
    U8 pri[256];        // n0+n1 (replacement priority)
    U32 init[256];      // StateMap initial value (22-bit prob << 10)
    int dt[1024];       // 1/(n+1.5) learning rates
    // Version-3 counter slots: (p12 ^ 0x800) << 4 | n4.  Slot zero is
    // therefore a neutral, unused counter, so large context tables can be
    // zero-filled lazily.  upd is a complete exact integer transition table.
    U16 upd[2][65536];
    int16_t sts[4096];  // sts[slot >> 4] = stretch(slot probability)
    U16 rate[16];
    int nstates = 0;
    static U16 upd_slot_calc(U16 s, int bit, const U16 *rt) {
        int p = (s >> 4) ^ 0x800, n = s & 15;
        const int target = bit ? 4095 : 0;
        p += ((target - p) * (int)rt[n]) >> 16;
        if (p < 1) p = 1;
        if (p > 4095) p = 4095;
        if (n < 15) ++n;
        return (U16)(((p ^ 0x800) << 4) | n);
    }
    Tabs() {
        for (int i = 0; i < 4096; ++i) {
            double d = (i - 2048) / 256.0;
            int v = (int)std::lround(4096.0 / (1.0 + std::exp(-d)));
            sq[i] = (int16_t)std::min(4095, std::max(1, v));
        }
        int pi = 0;
        for (int x = -2047; x <= 2047; ++x) {
            int v = sq[x + 2048];
            for (int i = pi; i <= v; ++i) st[i] = (int16_t)x;
            pi = v + 1;
        }
        for (int i = pi; i < 4096; ++i) st[i] = 2047;
        for (int i = 0; i < 1024; ++i) dt[i] = 16384 / (i + i + 3);
        for (int n = 0; n < 16; ++n)
            rate[n] = (U16)std::min(65535.0, 65536.0 / (PCM_RATE_B + n * PCM_RATE_K));
        for (int q = 0; q < 4096; ++q) sts[q] = st[q ^ 0x800];
        for (int bit = 0; bit < 2; ++bit)
            for (int s = 0; s < 65536; ++s) upd[bit][s] = upd_slot_calc((U16)s, bit, rate);
        build_states();
    }
    static bool allowed(int a, int b) {
        static const int lim[6] = {48, 24, 14, 9, 7, 6};
        int mn = std::min(a, b), mx = std::max(a, b);
        return mn <= 5 && mx <= lim[mn];
    }
    void build_states() {
        int id[64][64];
        int n0s[256], n1s[256];
        for (auto &r : id) for (int &v : r) v = -1;
        int n = 0;
        // state 0 must be (0,0)
        for (int tot = 0; tot < 100; ++tot)
            for (int a = 0; a <= tot; ++a) {
                int b = tot - a;
                if (a >= 64 || b >= 64) continue;
                if (!allowed(a, b)) continue;
                id[a][b] = n; n0s[n] = a; n1s[n] = b; ++n;
            }
        nstates = n;
        for (int s = 0; s < 256; ++s) { nex[s][0] = nex[s][1] = 0; pri[s] = 0; init[s] = 1u << 31; }
        for (int s = 0; s < n; ++s) {
            int a = n0s[s], b = n1s[s];
            for (int y = 0; y < 2; ++y) {
                int na = a, nb = b;
                if (y) { ++nb; if (na > 2) na = 2 + (na - 2) / 2; }
                else { ++na; if (nb > 2) nb = 2 + (nb - 2) / 2; }
                while (!allowed(na, nb)) {
                    if (y) { if (na > 0) --na; else --nb; }
                    else { if (nb > 0) --nb; else --na; }
                }
                nex[s][y] = (U8)id[na][nb];
            }
            pri[s] = (U8)std::min(255, a + b);
            double p = (b + 0.4) / (a + b + 0.8);
            init[s] = ((U32)(p * (1 << 22)) << 10);
        }
    }
};
inline const Tabs &tabs() { static const Tabs t; return t; }

// --------------------------------------------------------------- StateMap
template <int N>
struct StateMap {
    U32 t[N];
    int cx = 0;
    void init_states() { const Tabs &T = tabs(); for (int i = 0; i < N; ++i) t[i] = T.init[i & 255]; }
    void init_half() { for (int i = 0; i < N; ++i) t[i] = 1u << 31; }
    inline int p(int c) { cx = c; return (int)(t[c] >> 20); }
    inline void update(int y, int limit, const int *dt) {
        U32 v = t[cx];
        int n = (int)(v & 1023);
        int64_t p = (int64_t)(v >> 10);
        if (n < limit) ++v; else v = (v & 0xfffffc00u) | (U32)limit;
        int64_t d = ((((int64_t)y << 22) - p) >> 3) * dt[n];
        v += (U32)(d & ~(int64_t)1023);
        t[cx] = v;
    }
};

// -------------------------------------------------------------------- APM
struct APM {
    std::vector<U16> t;
    int idx = 0;
    explicit APM(int n) : t((size_t)n * 33) {
        const Tabs &T = tabs();
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 33; ++j) {
                int d = (j - 16) * 128;
                d = std::max(-2047, std::min(2047, d));
                t[(size_t)i * 33 + j] = (U16)(T.sq[d + 2048] * 16);
            }
    }
    inline int pp([[maybe_unused]] int pr, int cx, int st) {
        int s = st + 2048;  // 1..4095
        int lo = s >> 7, w = s & 127;
        size_t b = (size_t)cx * 33 + lo;
        idx = (int)(b + (w >> 6));
        return (int)(((U32)t[b] * (128 - w) + (U32)t[b + 1] * w) >> 11);
    }
    inline void update(int y, int rate) {
        int g = (y << 16) + (y << rate) - y - y;
        t[idx] = (U16)(t[idx] + ((g - (int)t[idx]) >> rate));
    }
};

// ------------------------------------------------------------------ model
struct Params {
    int hbits = 22;    // log2 buckets in the shared hashed table (16 B each in v2, 32 B each in v3)
    int mbits = 22;    // log2 match index entries
    bool has_mask = false;  // extra word-context characters (e.g. WRT code bytes)
    bool has_wlen = false;  // WRT token lengths, packed two bits per byte value
    U8 wmask[32] = {0};
    U8 wlenpack[64] = {0};
};

// Mixer kernels over NI inputs (multiple of 4): x int32 (stretch units),
// w int32 (1.0 = 65536).
template <int NI>
static inline int dotn(const int *x, const int *w) {
#if defined(__ARM_NEON)
    int64x2_t a = vdupq_n_s64(0);
    for (int i = 0; i < NI; i += 4) {
        int32x4_t xv = vld1q_s32(x + i), wv = vld1q_s32(w + i);
        a = vmlal_s32(a, vget_low_s32(xv), vget_low_s32(wv));
        a = vmlal_high_s32(a, xv, wv);
    }
    return (int)(vaddvq_s64(a) >> 16);
#else
    int64_t s = 0;
    for (int i = 0; i < NI; ++i) s += (int64_t)x[i] * w[i];
    return (int)(s >> 16);
#endif
}
template <int NI>
static inline void trainn(const int *x, int *w, int err) {
#if defined(__ARM_NEON)
    for (int i = 0; i < NI; i += 4) {
        int32x4_t xv = vld1q_s32(x + i), wv = vld1q_s32(w + i);
        vst1q_s32(w + i, vaddq_s32(wv, vrshrq_n_s32(vmulq_n_s32(xv, err), 14)));
    }
#else
    for (int i = 0; i < NI; ++i) w[i] += (x[i] * err + (1 << 13)) >> 14;
#endif
}


// Version-3 mixer kernels: int16 inputs in stretch units and int16 Q13
// weights.  NEON vqrdmulhq_s16 is exactly mirrored by the scalar rounding/
// saturation expression, so accelerated and portable builds emit the same
// integer decisions and therefore bit-identical streams.
static inline int16_t sat16(int v) { return (int16_t)std::max(-32768, std::min(32767, v)); }
template <int NI>
static inline int dot16(const int16_t *x, const int16_t *w) {
#if defined(__ARM_NEON)
    int32x4_t a = vdupq_n_s32(0);
    for (int i = 0; i < NI; i += 8) {
        int16x8_t xv = vld1q_s16(x + i), wv = vld1q_s16(w + i);
        a = vmlal_s16(a, vget_low_s16(xv), vget_low_s16(wv));
        a = vmlal_high_s16(a, xv, wv);
    }
    return vaddvq_s32(a) >> 13;
#else
    int s = 0;
    for (int i = 0; i < NI; ++i) s += (int)x[i] * w[i];
    return s >> 13;
#endif
}
template <int NI>
static inline void train16(const int16_t *x, int16_t *w, int err) {
#if defined(__ARM_NEON)
    const int16x8_t ev = vdupq_n_s16((int16_t)err);
    for (int i = 0; i < NI; i += 8) {
        int16x8_t xv = vld1q_s16(x + i), wv = vld1q_s16(w + i);
        vst1q_s16(w + i, vqaddq_s16(wv, vqrdmulhq_s16(xv, ev)));
    }
#else
    for (int i = 0; i < NI; ++i) {
        int d = ((int)x[i] * err * 2 + 0x8000) >> 16;
        w[i] = sat16((int)w[i] + d);
    }
#endif
}

// W = false: lean set (o1 o2 | o3 o4 o6 word), 8 mixer inputs.
// W = true : wide set (o0 o1 o2 | o3 o4 o5 o6 o8 word word-bigram), 12 inputs.
struct ABuf {
    U8 *p = nullptr;
    size_t n = 0;
    size_t rsz;
    bool mapped;
    static constexpr size_t kHuge = (size_t)2 << 20;
    static size_t al(size_t sz) { return sz >= 2 * kHuge ? kHuge : 64; }
    static U8 *alloc(size_t sz, size_t &rsz, bool &mapped) {
        size_t a = al(sz);
        size_t rs = (sz + a - 1) / a * a;
        rsz = rs;
#if defined(__linux__) || defined(__APPLE__)
        if (rs >= kHuge) {
            void *q = mmap(nullptr, rs, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (q != MAP_FAILED) {
                mapped = true;
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(PCM_NO_THP)
                madvise(q, rs, MADV_HUGEPAGE);
#endif
                return (U8 *)q;  // anonymous pages are zero-filled lazily by the OS
            }
        }
#endif
        mapped = false;
        U8 *q = (U8 *)::operator new(rs, std::align_val_t(a));
        std::memset(q, 0, rs);
        return q;
    }
    explicit ABuf(size_t sz) : p(alloc(sz, rsz, mapped)), n(sz) {}
    ABuf(const ABuf &o) : p(alloc(o.n, rsz, mapped)), n(o.n) {
        size_t i = 0;
        for (; i + 64 <= n; i += 64) {
            const U64 *q = (const U64 *)(o.p + i);
            if (q[0] | q[1] | q[2] | q[3] | q[4] | q[5] | q[6] | q[7]) std::memcpy(p + i, o.p + i, 64);
        }
        if (i < n) std::memcpy(p + i, o.p + i, n - i);
    }
    ABuf &operator=(const ABuf &) = delete;
    ~ABuf() {
#if defined(__linux__) || defined(__APPLE__)
        if (mapped) { munmap(p, rsz); return; }
#endif
        ::operator delete(p, std::align_val_t(al(n)));
    }
};

template <bool W>
class Model {
public:
    static constexpr int ND = W ? 3 : 2;   // direct nibble-tree contexts
    static constexpr int NH = W ? 7 : 4;   // hashed contexts
    static constexpr int NI = W ? 12 : 8;  // NC + match + bias (+pad), multiple of 4
    static constexpr int NC = ND + NH;     // bit-history contexts
    explicit Model(U8 *buf, const Params &prm)
        : T_(&tabs()), buf_(buf), hbits_(prm.hbits), mbits_(prm.mbits),
          ht_(((size_t)16 << prm.hbits) + 64), t2_((size_t)65536 * 17 * 16 + 64),
          t1_((size_t)256 * 17 * 16 + 64), t0_((size_t)17 * 16), mht_((size_t)1 << prm.mbits, 0),
          w_((size_t)PCM_MIXSETS * NI), w2_((size_t)64 * NI), a1_(256), a2_(65536) {
        for (int c = 0; c < 256; ++c) {
            bool w = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 128;
            if (prm.has_mask && ((prm.wmask[c >> 3] >> (c & 7)) & 1)) w = true;
            wl_[c] = w ? (U16)(0x100 | ((c >= 'A' && c <= 'Z') ? c + 32 : c)) : 0;
        }
        htb_ = ht_.p;
        t2b_ = t2_.p;
        t1b_ = t1_.p;
        t0b_ = t0_.p;
        for (int i = 0; i < NC; ++i)
            for (int s = 0; s < 256; ++s) smt_[i][s] = T_->init[s];
        for (int i = 0; i < 64; ++i) smm_[i] = 1u << 31;
        for (size_t c = 0; c < (size_t)PCM_MIXSETS; ++c)
            for (int i = 0; i < NI; ++i) w_[c * NI + i] = i <= NC ? (1 << 16) * 2 / (NC + 1) : 0;
        for (size_t c = 0; c < 64; ++c)
            for (int i = 0; i < NI; ++i) w2_[c * NI + i] = i <= NC ? (1 << 16) * 2 / (NC + 1) : 0;
        byte_update_contexts();
        set_slots_nibble0();
        predict();
    }

    // Clone at a byte boundary onto a new history buffer (which must already
    // hold the same first pos_ bytes).
    Model(const Model &o, U8 *buf) : Model(o) {
        buf_ = buf;
        htb_ = ht_.p; t2b_ = t2_.p; t1b_ = t1_.p; t0b_ = t0_.p;
        auto in = [](const U8 *p, const U8 *b, size_t n) { return (uintptr_t)p >= (uintptr_t)b && (uintptr_t)p < (uintptr_t)b + n; };
        auto rb = [&](const U8 *p) -> U8 * {
            if (in(p, o.htb_, o.ht_.n)) return htb_ + (p - o.htb_);
            if (in(p, o.t2b_, o.t2_.n)) return t2b_ + (p - o.t2b_);
            if (in(p, o.t1b_, o.t1_.n)) return t1b_ + (p - o.t1b_);
            return t0b_ + (p - o.t0b_);
        };
        b1_ = rb(o.b1_);
        b2_ = rb(o.b2_);
        for (int i = 0; i < NC; ++i) { slot_[i] = rb(o.slot_[i]); cp_[i] = rb(o.cp_[i]); }
    }

    inline int p() const { return pr_; }

    inline void update(int y) {
        const Tabs *T = T_;
        U8 ns[NC];
        for (int i = 0; i < NC; ++i) {
            int s = st_[i];
            ns[i] = T->nex[s][y];
            U32 v = smt_[i][s];
            int n = (int)(v & 1023);
            int p = (int)(v >> 10);
            v += (U32)(n < 1023);
            int64_t d = ((int64_t)((y << 22) - p) >> 3) * T->dt[n];
            smt_[i][s] = v + ((U32)d & ~1023u);
        }
        if (mlen_ > 0) {
            U32 v = smm_[mcx_];
            int n = (int)(v & 1023);
            int p = (int)(v >> 10);
            v += (U32)(n < 1023);
            int64_t d = ((int64_t)((y << 22) - p) >> 3) * T->dt[n];
            smm_[mcx_] = v + ((U32)d & ~1023u);
        }
        trainn<NI>(x_, &w_[(size_t)ctx_ * NI], ((y << 12) - pa_) * PCM_LR);
#if PCM_MIX2
        trainn<NI>(x_, &w2_[(size_t)ctx2_ * NI], ((y << 12) - pb_) * PCM_LR);
#endif
#if PCM_APMS > 1
        a1_.update(y, 7);
#endif
        a2_.update(y, 7);
        U8 *lp[NC];
        for (int i = 0; i < NC; ++i) lp[i] = cp_[i];
        for (int i = 0; i < NC; ++i) *lp[i] = ns[i];

        U32 c0 = (c0_ << 1) | (U32)y;
        c0_ = c0;
        int bp = ++bitpos_;
        if (mlen_ > 0) {
            if ((int)((mexp_ >> (8 - bp)) & 1) != y) mlen_ = 0;
        }
        if (bp == 8) {
            U8 c = (U8)c0;
            buf_[pos_++] = c;
            c8_ = (c8_ << 8) | (c4_ >> 24);
            c4_ = (c4_ << 8) | c;
            c0_ = 1; bitpos_ = 0;
            byte_update_ahead(y);
            set_slots_nibble0();
        } else if (bp == 4) {
            set_slots_nibble1(y);
        } else {
            int k = bp & 3;
            U32 node = (bp < 4) ? c0 : ((1u << k) | (c0 & ((1u << k) - 1)));
            for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + node;
            if (bp == 3) ahead_nib(c0);
            else if (bp == 7) ahead_byte(c0);
        }
        predict();
    }

private:

    inline U8 *find(U32 h) {
        U32 idx = h >> (32 - hbits_);
        U8 chk = (U8)(h & 255);
        U8 *b0 = htb_ + (size_t)idx * 16;
        if (b0[0] == chk) return b0;
        U8 *b1 = htb_ + (size_t)(idx ^ 1) * 16;
        if (b1[0] == chk) return b1;
        U8 *b2 = htb_ + (size_t)(idx ^ 2) * 16;
        if (b2[0] == chk) return b2;
        U8 *r = b0;
        int pr = T_->pri[b0[1]];
        int p1 = T_->pri[b1[1]], p2 = T_->pri[b2[1]];
        if (p1 < pr) { r = b1; pr = p1; }
        if (p2 < pr) { r = b2; }
        std::memset(r, 0, 16);
        r[0] = chk;
        return r;
    }

    inline void prefetch_h(U32 h) {
        U32 idx = h >> (32 - hbits_);
        __builtin_prefetch(htb_ + (size_t)(idx & ~3u) * 16);
    }

    inline void word_step(U32 c, U32 &w0, U32 &w1) const {
        if (U32 t = wl_[c]) {
            w0 = hc(w0 + (t & 255), 0x1234567u);
        } else if (w0) {
            w1 = w0; w0 = 0;
        }
    }
    static inline void calc_h(U32 c4, U32 c8, U32 w0, U32 w1, U32 *h) {
        U32 c = c4 & 255;
        if constexpr (W) {
            h[0] = hc(c4 & 0xffffff, 3);
            h[1] = hc(c4, 4);
            h[2] = hc(c4, (c8 & 0xff) | 0x500);
            h[3] = hc(c4, (c8 & 0xffff) | 0x60000);
            h[4] = hc(hc(c4, c8), 8);
            h[5] = hc(w0, w0 ? 9 : (0x100 | c));
            h[6] = hc(w0 ^ hc(w1, 11), w0 ? 10 : (0x200 | c));
        } else {
            h[0] = hc(c4 & 0xffffff, 3);
            h[1] = hc(c4, 4);
            h[2] = hc(c4, (c8 & 0xffff) | 0x60000);
            h[3] = hc(w0, w0 ? 9 : (0x100 | c));
        }
    }
    // bit 7 known: hash both possible next bytes and start their misses now.
    inline void ahead_byte(U32 c0) {
        for (U32 b = 0; b < 2; ++b) {
            U32 c = ((c0 << 1) | b) & 255;
            U32 c4 = (c4_ << 8) | c, c8 = (c8_ << 8) | (c4_ >> 24);
            U32 w0 = w0_, w1 = w1_;
            word_step(c, w0, w1);
            wn_[b][0] = w0; wn_[b][1] = w1;
            calc_h(c4, c8, w0, w1, hn_[b]);
            for (int i = 0; i < NH; ++i) prefetch_h(hn_[b][i]);
            __builtin_prefetch(t2b_ + (size_t)(c4 & 0xffff) * (17 * 16));
            __builtin_prefetch(mht_.data() + (hc(c4, c8 & 0xffff) >> (32 - mbits_)));
        }
    }
    // bit 3 known: hash both possible high nibbles.
    inline void ahead_nib(U32 c0) {
        for (U32 b = 0; b < 2; ++b) {
            U32 nib = ((c0 << 1) | b) & 15;
            for (int i = 0; i < NH; ++i) { hn1_[b][i] = hc(h_[i], nib + 16); prefetch_h(hn1_[b][i]); }
        }
    }
    void byte_update_contexts() {
        word_step(c4_ & 255, w0_, w1_);
        calc_h(c4_, c8_, w0_, w1_, h_);
        for (int i = 0; i < NH; ++i) prefetch_h(h_[i]);
        byte_update_rest();
    }
    void byte_update_ahead(int y) {
        w0_ = wn_[y][0]; w1_ = wn_[y][1];
        for (int i = 0; i < NH; ++i) h_[i] = hn_[y][i];
        byte_update_rest();
    }
    void byte_update_rest() {
        U32 c = c4_ & 255;
        b1_ = t1b_ + (size_t)c * (17 * 16);
        b2_ = t2b_ + (size_t)(c4_ & 0xffff) * (17 * 16);
        if (mlen_ > 0) {
            ++mptr_;
            if (mlen_ < 65535) ++mlen_;
        }
        if (pos_ >= 6) {
            U32 hm = hc(c4_, c8_ & 0xffff) >> (32 - mbits_);
            if (mlen_ == 0) {
                U32 cand = mht_[hm];
                if (cand > 0) {
                    U32 l = 0;
                    while (l < 32 && l < cand && buf_[cand - 1 - l] == buf_[pos_ - 1 - l]) ++l;
                    if (l >= 6) { mlen_ = l; mptr_ = cand; }
                }
            }
            mht_[hm] = pos_;
        }
        mexp_ = mlen_ > 0 ? (U32)buf_[mptr_] | 0x100 : 0;
    }

    void set_slots_nibble0() {
        if constexpr (W) { slot_[0] = t0b_; slot_[1] = b1_; slot_[2] = b2_; }
        else { slot_[0] = b1_; slot_[1] = b2_; }
        for (int i = 0; i < NH; ++i) slot_[ND + i] = find(h_[i]);
        for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + 1;
    }
    void set_slots_nibble1(int y) {
        U32 nib = c0_ & 15;
        const U32 *hh = hn1_[y];
        if constexpr (W) { slot_[0] = t0b_ + 16 * (1 + nib); slot_[1] = b1_ + 16 * (1 + nib); slot_[2] = b2_ + 16 * (1 + nib); }
        else { slot_[0] = b1_ + 16 * (1 + nib); slot_[1] = b2_ + 16 * (1 + nib); }
        for (int i = 0; i < NH; ++i) slot_[ND + i] = find(hh[i]);
        for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + 1;
    }

    inline void predict() {
        const Tabs *T = T_;
        for (int i = 0; i < NC; ++i) {
            int s = *cp_[i];
            st_[i] = s;
            x_[i] = T->st[smt_[i][s] >> 20];
        }
        int mq = 0;
        if (mlen_ > 0) {
            int eb = (mexp_ >> (7 - bitpos_)) & 1;
            int q = mlen_ < 16 ? (int)mlen_ : 16 + std::min(15, (int)(mlen_ - 16) >> 2);
            mcx_ = q * 2 + eb;
            x_[NC] = T->st[smm_[mcx_] >> 20];
            mq = 1 + (mlen_ >= 16) + eb * 2;
        } else {
            x_[NC] = 0;
        }
        x_[NC + 1] = 256;
#if PCM_MIXSETS > 256
        ctx_ = (int)c0_ + 256 * mq;
#else
        ctx_ = (int)c0_;
        (void)mq;
#endif
        int sa = dotn<NI>(x_, &w_[(size_t)ctx_ * NI]);
        sa = std::max(-2047, std::min(2047, sa));
        pa_ = T->sq[sa + 2048];
#if PCM_MIX2
        int seen = (st_[ND] != 0) + (st_[ND + 1] != 0) * 2 + (st_[ND + 2] != 0) * 4;
        ctx2_ = (mlen_ > 0 ? 1 + (mlen_ >= 16) * 2 + ((mexp_ >> (7 - bitpos_)) & 1) : 0) * 8 + seen;
        int sb = dotn<NI>(x_, &w2_[(size_t)ctx2_ * NI]);
        sb = std::max(-2047, std::min(2047, sb));
        pb_ = T->sq[sb + 2048];
        int s = (sa + sb) >> 1;
#else
        int s = sa;
#endif
        pm_ = T->sq[s + 2048];
        U32 c1 = c4_ & 255;
        int p2 = a2_.pp(pm_, (int)((c0_ | (c1 << 8)) & 0xffff), s);
#if PCM_APMS > 1
        int p1 = a1_.pp(pm_, (int)c0_, s);
        int pr = (pm_ * 2 + p1 * 3 + p2 * 3 + 4) >> 3;
#else
        int pr = (pm_ + p2 * 3 + 2) >> 2;
#endif
        pr_ = std::max(1, std::min(4095, pr));
    }

    const Tabs *T_;
    U8 *buf_;
    U32 pos_ = 0;
    int hbits_, mbits_;
    ABuf ht_, t2_, t1_, t0_;
    std::vector<U32> mht_;
    U8 *htb_, *t2b_, *t1b_, *t0b_;
    U8 *b1_ = nullptr, *b2_ = nullptr;
    U8 *slot_[NC];
    U8 *cp_[NC];
    int st_[NC];
    U32 h_[NH];
    U16 wl_[256];
    U32 hn_[2][NH], hn1_[2][NH], wn_[2][2];
    U32 smt_[NC][256];
    U32 smm_[64];
    int mcx_ = 0;
    std::vector<int> w_, w2_;
    APM a1_, a2_;
    int ctx2_ = 0, pa_ = 2048, pb_ = 2048;
    alignas(16) int x_[NI];
    int ctx_ = 0, pm_ = 2048, pr_ = 2048;
    U32 c0_ = 1, c4_ = 0, c8_ = 0, w0_ = 0, w1_ = 0;
    int bitpos_ = 0;
    U32 mlen_ = 0, mptr_ = 0, mexp_ = 0;
};

// ---------------------------------------------------------- arithmetic coder
struct Encoder {
    U32 x1 = 0, x2 = 0xffffffffu;
    std::vector<U8> &out;
    explicit Encoder(std::vector<U8> &o) : out(o) {}
    inline void code(int y, int p12) {
        U32 xmid = x1 + (U32)(((U64)(x2 - x1) * (U32)p12) >> 12);
        if (y) x2 = xmid; else x1 = xmid + 1;
        while (((x1 ^ x2) & 0xff000000u) == 0) {
            out.push_back((U8)(x2 >> 24));
            x1 <<= 8; x2 = (x2 << 8) | 255;
        }
    }
    void flush() { for (int i = 0; i < 4; ++i) { out.push_back((U8)(x1 >> 24)); x1 <<= 8; } }
};
struct Decoder {
    U32 x1 = 0, x2 = 0xffffffffu, x = 0;
    const U8 *p, *end;
    Decoder(const U8 *b, const U8 *e) : p(b), end(e) {
        for (int i = 0; i < 4; ++i) x = (x << 8) | next();
    }
    inline U32 next() { return p < end ? *p++ : 0; }
    inline int code(int p12) {
        U32 xmid = x1 + (U32)(((U64)(x2 - x1) * (U32)p12) >> 12);
        int y = x <= xmid;
        if (y) x2 = xmid; else x1 = xmid + 1;
        while (((x1 ^ x2) & 0xff000000u) == 0) {
            x1 <<= 8; x2 = (x2 << 8) | 255; x = (x << 8) | next();
        }
        return y;
    }
};

template <class M>
inline void encode_span(M &m, const U8 *in, size_t n, std::vector<U8> &out) {
    Encoder enc(out);
    for (size_t i = 0; i < n; ++i) {
        U32 c = in[i];
        for (int j = 7; j >= 0; --j) {
            int y = (c >> j) & 1;
            enc.code(y, m.p());
            m.update(y);
        }
    }
    enc.flush();
}
// Decodes n bytes; the model writes them into its own history buffer.
template <class M>
inline void decode_span(M &m, const U8 *src, size_t slen, size_t n) {
    Decoder dec(src, src + slen);
    for (size_t i = 0; i < n; ++i)
        for (int j = 0; j < 8; ++j) m.update(dec.code(m.p()));
}


#ifndef PCM3_HI
#define PCM3_HI 0
#endif
#ifndef PCM3_SPARSE
#define PCM3_SPARSE 0
#endif
#ifndef PCM3_WSKIP
#define PCM3_WSKIP 0
#endif
#ifndef PCM3_IND
#define PCM3_IND 0
#endif
#ifndef PCM3_USE_V2MODEL
#define PCM3_USE_V2MODEL 1
#endif
#ifndef PCM3_YOUNG
#define PCM3_YOUNG 0
#endif

// ----------------------------------------------------------- version 3 model
// The v3 predictor replaces the v2 two-step bit-state/adaptive-StateMap chain
// with one directly adapting 16-bit probability counter per nibble-tree node.
// This is both a stronger stationary/nonstationary counter and substantially
// less work per bit: prediction is one table lookup and adaptation is one
// transition-table lookup.  Hash entries are 32-byte nibble trees paired in
// exactly one 64-byte cache line (two ways), rather than v2's unaligned
// three-slot probe sequence.
template <bool W>
class Model3 {
public:
    static constexpr int ND = W ? 3 : 2;
    static constexpr int NHI = PCM3_HI == 0 ? 0 : 3;
    static constexpr int NXC = (PCM3_SPARSE ? 1 : 0) + (PCM3_WSKIP ? 1 : 0);
    static constexpr int NIND = ((PCM3_IND & 1) ? 1 : 0) + ((PCM3_IND & 2) ? 1 : 0);
    static constexpr int NH = (W ? 7 : 4) + NHI + NXC + NIND;
    static constexpr int NC = ND + NH;
    static constexpr int NY = PCM3_YOUNG ? NC : 0;
    static constexpr int NX = NC + NY;
    static constexpr int NI = (NX + 2 + 3) & ~3;
    struct alignas(32) HBucket { U16 s[16]; };  // s[0]=tag, s[1..15]=tree nodes

    explicit Model3(U8 *buf, const Params &prm)
        : T_(&tabs()), buf_(buf), hbits_(prm.hbits), mbits_(prm.mbits),
          ht_(((size_t)32 << prm.hbits) + 64),
          t2_((size_t)65536 * 17 * 16 * sizeof(U16) + 64),
          t1_((size_t)256 * 17 * 16 * sizeof(U16) + 64),
          t0_((size_t)17 * 16 * sizeof(U16)),
          mht_((size_t)1 << prm.mbits, 0),
          w_((size_t)PCM_MIXSETS * NI), mw2_((size_t)64 * NI), a1_(256), a2_(65536) {
        for (int c = 0; c < 256; ++c) {
            bool w = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                     (c >= '0' && c <= '9') || c >= 128;
            const bool mb = prm.has_mask && ((prm.wmask[c >> 3] >> (c & 7)) & 1);
            if (mb) w = true;
            wl_[c] = w ? (U16)(0x100 | ((c >= 'A' && c <= 'Z') ? c + 32 : c)) : 0;
            U8 len = 0;
            if (prm.has_wlen) len = (U8)((prm.wlenpack[c >> 2] >> ((c & 3) * 2)) & 3);
            else if (mb) len = 1;
            wlen_[c] = len;
        }
        htb_ = (U16 *)ht_.p;
        t2b_ = (U16 *)t2_.p;
        t1b_ = (U16 *)t1_.p;
        t0b_ = (U16 *)t0_.p;
        for (size_t c = 0; c < (size_t)PCM_MIXSETS; ++c)
            for (int i = 0; i < NI; ++i) w_[c * NI + i] = i <= NX ? (1 << 16) * 2 / (NX + 1) : 0;
        for (size_t c = 0; c < 64; ++c)
            for (int i = 0; i < NI; ++i) mw2_[c * NI + i] = i <= NX ? (1 << 16) * 2 / (NX + 1) : 0;
        byte_update_contexts();
        set_slots_nibble0();
        predict();
    }

    Model3(const Model3 &o, U8 *buf) : Model3(o) {
        buf_ = buf;
        htb_ = (U16 *)ht_.p; t2b_ = (U16 *)t2_.p; t1b_ = (U16 *)t1_.p; t0b_ = (U16 *)t0_.p;
        auto in = [](const U16 *p, const U16 *b, size_t nb) {
            return (uintptr_t)p >= (uintptr_t)b && (uintptr_t)p < (uintptr_t)b + nb;
        };
        auto rb = [&](const U16 *p) -> U16 * {
            if (in(p, (const U16 *)o.htb_, o.ht_.n)) return (U16 *)((U8 *)htb_ + ((const U8 *)p - (const U8 *)o.htb_));
            if (in(p, (const U16 *)o.t2b_, o.t2_.n)) return (U16 *)((U8 *)t2b_ + ((const U8 *)p - (const U8 *)o.t2b_));
            if (in(p, (const U16 *)o.t1b_, o.t1_.n)) return (U16 *)((U8 *)t1b_ + ((const U8 *)p - (const U8 *)o.t1b_));
            return (U16 *)((U8 *)t0b_ + ((const U8 *)p - (const U8 *)o.t0b_));
        };
        b1_ = rb(o.b1_);
        b2_ = rb(o.b2_);
        for (int i = 0; i < NC; ++i) { slot_[i] = rb(o.slot_[i]); cp_[i] = rb(o.cp_[i]); }
    }

    inline int p() const { return pr_; }

    inline void update(int y) {
        const Tabs *T = T_;
        for (int i = 0; i < NC; ++i) *cp_[i] = T->upd[y][st_[i]];
        if (mlen_ > 0) smm_[mcx_] = T->upd[y][smm_[mcx_]];
        trainn<NI>(x_, &w_[(size_t)ctx_ * NI], ((y << 12) - pa_) * PCM_LR);
#if PCM_MIX2
        trainn<NI>(x_, &mw2_[(size_t)ctx2_ * NI], ((y << 12) - pb_) * PCM_LR);
#endif
#if PCM_APMS > 1
        a1_.update(y, 7);
#endif
        a2_.update(y, 7);

        U32 c0 = (c0_ << 1) | (U32)y;
        c0_ = c0;
        int bp = ++bitpos_;
        if (mlen_ > 0) {
            if ((int)((mexp_ >> (8 - bp)) & 1) != y) mlen_ = 0;
        }
        if (bp == 8) {
            U8 c = (U8)c0;
            buf_[pos_++] = c;
            c24_ = (c24_ << 8) | (c20_ >> 24);
            c20_ = (c20_ << 8) | (c16_ >> 24);
            c16_ = (c16_ << 8) | (c12_ >> 24);
            c12_ = (c12_ << 8) | (c8_ >> 24);
            c8_ = (c8_ << 8) | (c4_ >> 24);
            c4_ = (c4_ << 8) | c;
            if constexpr ((PCM3_IND & 1) != 0) {
                const U32 k1 = (c4_ >> 8) & 0xff;
                it1_[k1] = (it1_[k1] << 8) | c;
            }
            if constexpr ((PCM3_IND & 2) != 0) {
                const U32 k2 = (c4_ >> 8) & 0xffff;
                it2_[k2] = (U16)((it2_[k2] << 8) | c);
            }
            c0_ = 1; bitpos_ = 0;
            byte_update_ahead(y);
            set_slots_nibble0();
        } else if (bp == 4) {
            set_slots_nibble1(y);
        } else {
            int k = bp & 3;
            U32 node = (bp < 4) ? c0 : ((1u << k) | (c0 & ((1u << k) - 1)));
            for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + node;
            if (bp == 3) ahead_nib(c0);
            else if (bp == 7) ahead_byte(c0);
        }
        predict();
    }

private:
    static inline U16 tag_of(U32 h) { return (U16)(((h * 0x2545F491u) >> 16) | 1u); }
    inline U32 hindex(U32 h) const { return (h >> (32 - hbits_)) & ~1u; }

    inline U16 *find(U32 h) {
        HBucket *p = (HBucket *)htb_ + hindex(h);
        const U16 tag = tag_of(h);
        if ((p[0].s[0] == tag) | (p[1].s[0] == tag)) return p[0].s[0] == tag ? p[0].s : p[1].s;
        HBucket *v = (p[0].s[1] & 15) <= (p[1].s[1] & 15) ? &p[0] : &p[1];
        std::memset(v, 0, sizeof(HBucket));
        v->s[0] = tag;
        return v->s;
    }

    inline void prefetch_h(U32 h) {
        __builtin_prefetch((HBucket *)htb_ + hindex(h));
        __builtin_prefetch((U8 *)((HBucket *)htb_ + hindex(h)) + 32);
    }

    inline void finish_word(U32 &w0, U32 &w1, U32 &w2) const {
        if (w0) { w2 = w1; w1 = w0; w0 = 0; }
    }

    // WRT code bytes are atomic input-learned dictionary tokens.  wlen_ gives
    // the length of a token when its byte is a lead byte; tok_left tracks its
    // continuations, so adjacent one/two/three-byte codes do not concatenate
    // into one meaningless pseudo-word.  Ordinary letters/digits still form
    // normal online word contexts, making the mechanism fully general.
    inline void word_step(U32 c, U32 &w0, U32 &w1, U32 &w2, U8 &left) const {
        const U8 tl = wlen_[c & 255];
        const bool in_tok = left != 0;
        const bool alnum = in_tok || tl || wl_[c & 255];
        if (alnum) {
            const U32 lc = wl_[c & 255] ? (U32)(wl_[c & 255] & 255) : c;
            w0 = (w0 + lc + 1) * 0x3D4D51CBu;
        } else if (w0) {
            finish_word(w0, w1, w2);
        }
        if (in_tok) {
            if (--left == 0) finish_word(w0, w1, w2);
        } else if (tl) {
            if (tl == 1) finish_word(w0, w1, w2);
            else left = (U8)(tl - 1);
        }
    }

    static inline void calc_h(U32 c4, U32 c8, U32 c12, U32 c16, U32 c20, U32 c24,
                              U32 w0, U32 w1, U32 w2, U32 i1v, U32 i2v, U32 *h) {
        U32 c = c4 & 255;
        int m;
        if constexpr (W) {
            h[0] = hc(c4 & 0xffffff, 3);
            h[1] = hc(c4, 4);
            h[2] = hc(c4, (c8 & 0xff) | 0x500);
            h[3] = hc(c4, (c8 & 0xffff) | 0x60000);
            h[4] = hc(hc(c4, c8), 8);
            h[5] = hc(w0, w0 ? 9 : (0x100 | c));
            h[6] = hc(w0 ^ hc(w1, 11), w0 ? 10 : (0x200 | c));
            m = 7;
        } else {
            h[0] = hc(c4 & 0xffffff, 3);
            h[1] = hc(c4, 4);
            h[2] = hc(c4, (c8 & 0xffff) | 0x60000);
            h[3] = hc(w0, w0 ? 9 : (0x100 | c));
            m = 4;
        }
        if constexpr (NHI) {
            const U32 h12 = hc(h[W ? 4 : 2], c12);
            h[m++] = hc(h12, 12);
            const U32 h16 = hc(h12, c16);
            h[m++] = hc(h16, 16);
            h[m++] = hc(hc(hc(h16, c20), c24), 24);
        }
        if constexpr (PCM3_SPARSE) h[m++] = hc(((c4 >> 8) & 0xffff) | ((U32)c << 16), 0x5115);
        if constexpr (PCM3_WSKIP) h[m++] = hc(hc(w0, 0xc11c), w2);
        if constexpr ((PCM3_IND & 1) != 0) h[m++] = hc((c4 & 0xff) | ((i1v & 0xffffu) << 8), 0x7117);
        if constexpr ((PCM3_IND & 2) != 0) h[m++] = hc((c4 & 0xffff) | ((U32)(i2v & 0xffffu) << 16), 0x7227);
        (void)m;
    }

    inline void ahead_byte(U32 c0) {
        for (U32 b = 0; b < 2; ++b) {
            U32 c = ((c0 << 1) | b) & 255;
            U32 c4 = (c4_ << 8) | c, c8 = (c8_ << 8) | (c4_ >> 24);
            U32 c12 = (c12_ << 8) | (c8_ >> 24), c16 = (c16_ << 8) | (c12_ >> 24);
            U32 c20 = (c20_ << 8) | (c16_ >> 24), c24 = (c24_ << 8) | (c20_ >> 24);
            U32 w0 = w0_, w1 = w1_, w2 = w2_;
            U8 left = tok_left_;
            word_step(c, w0, w1, w2, left);
            wn_[b][0] = w0; wn_[b][1] = w1; wn_[b][2] = w2; wtl_[b] = left;
            U32 ni1 = 0, ni2 = 0;
            if constexpr ((PCM3_IND & 1) != 0) {
                const U32 c1o = c4_ & 0xff;
                ni1 = (c1o == c) ? ((it1_[c1o] << 8) | c) : it1_[c];
            }
            if constexpr ((PCM3_IND & 2) != 0) {
                const U32 o2 = c4_ & 0xffff, n2 = ((c4_ << 8) | c) & 0xffff;
                ni2 = (o2 == n2) ? (U16)((it2_[o2] << 8) | c) : it2_[n2];
            }
            ihn_[b][0] = ni1; ihn_[b][1] = ni2;
            calc_h(c4, c8, c12, c16, c20, c24, w0, w1, w2, ni1, ni2, hn_[b]);
            for (int i = 0; i < NH; ++i) prefetch_h(hn_[b][i]);
            __builtin_prefetch(t2b_ + (size_t)(c4 & 0xffff) * (17 * 16));
            __builtin_prefetch(mht_.data() + (hc(c4, c8 & 0xffff) >> (32 - mbits_)));
        }
    }

    inline void ahead_nib(U32 c0) {
        for (U32 b = 0; b < 2; ++b) {
            U32 nib = ((c0 << 1) | b) & 15;
            for (int i = 0; i < NH; ++i) { hn1_[b][i] = hc(h_[i], nib + 16); prefetch_h(hn1_[b][i]); }
        }
    }

    inline U32 ind1() const { return (PCM3_IND & 1) ? i1v_ : 0; }
    inline U32 ind2() const { return (PCM3_IND & 2) ? i2v_ : 0; }

    void byte_update_contexts() {
        word_step(c4_ & 255, w0_, w1_, w2_, tok_left_);
        calc_h(c4_, c8_, c12_, c16_, c20_, c24_, w0_, w1_, w2_, ind1(), ind2(), h_);
        for (int i = 0; i < NH; ++i) prefetch_h(h_[i]);
        byte_update_rest();
    }

    void byte_update_ahead(int y) {
        w0_ = wn_[y][0]; w1_ = wn_[y][1]; w2_ = wn_[y][2]; tok_left_ = wtl_[y];
        for (int i = 0; i < NH; ++i) h_[i] = hn_[y][i];
        i1v_ = ihn_[y][0]; i2v_ = ihn_[y][1];
        byte_update_rest();
    }

    void byte_update_rest() {
        U32 c = c4_ & 255;
        b1_ = t1b_ + (size_t)c * (17 * 16);
        b2_ = t2b_ + (size_t)(c4_ & 0xffff) * (17 * 16);
        if (mlen_ > 0) {
            ++mptr_;
            if (mlen_ < 65535) ++mlen_;
        }
        if (pos_ >= 6) {
            U32 hm = hc(c4_, c8_ & 0xffff) >> (32 - mbits_);
            if (mlen_ == 0) {
                U32 cand = mht_[hm];
                if (cand > 0) {
                    U32 l = 0;
                    while (l < 32 && l < cand && buf_[cand - 1 - l] == buf_[pos_ - 1 - l]) ++l;
                    if (l >= 6) { mlen_ = l; mptr_ = cand; }
                }
            }
            mht_[hm] = pos_;
        }
        mexp_ = mlen_ > 0 ? (U32)buf_[mptr_] | 0x100 : 0;
    }

    void set_slots_nibble0() {
        if constexpr (W) { slot_[0] = t0b_; slot_[1] = b1_; slot_[2] = b2_; }
        else { slot_[0] = b1_; slot_[1] = b2_; }
        for (int i = 0; i < NH; ++i) slot_[ND + i] = find(h_[i]);
        for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + 1;
    }

    void set_slots_nibble1(int y) {
        U32 nib = c0_ & 15;
        const U32 *hh = hn1_[y];
        if constexpr (W) {
            slot_[0] = t0b_ + 16 * (1 + nib);
            slot_[1] = b1_ + 16 * (1 + nib);
            slot_[2] = b2_ + 16 * (1 + nib);
        } else {
            slot_[0] = b1_ + 16 * (1 + nib);
            slot_[1] = b2_ + 16 * (1 + nib);
        }
        for (int i = 0; i < NH; ++i) slot_[ND + i] = find(hh[i]);
        for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + 1;
    }

    inline void predict() {
        const Tabs *T = T_;
        for (int i = 0; i < NC; ++i) {
            int s = *cp_[i];
            st_[i] = s;
            x_[i] = T->sts[s >> 4];
        }
        if constexpr (NY) {
            for (int i = 0; i < NC; ++i) x_[NC + i] = (st_[i] & 15) <= PCM3_YOUNG ? x_[i] : 0;
        }
        int mq = 0;
        if (mlen_ > 0) {
            int eb = (mexp_ >> (7 - bitpos_)) & 1;
            int q = mlen_ < 16 ? (int)mlen_ : 16 + std::min(15, (int)(mlen_ - 16) >> 2);
            mcx_ = q * 2 + eb;
            x_[NX] = T->sts[smm_[mcx_] >> 4];
            mq = 1 + (mlen_ >= 16) + eb * 2;
        } else {
            x_[NX] = 0;
        }
        x_[NX + 1] = 256;
#if PCM_MIXSETS > 256
        ctx_ = (int)c0_ + 256 * mq;
#else
        ctx_ = (int)c0_;
        (void)mq;
#endif
        int sa = dotn<NI>(x_, &w_[(size_t)ctx_ * NI]);
        sa = std::max(-2047, std::min(2047, sa));
        pa_ = T->sq[sa + 2048];
#if PCM_MIX2
        int seen = (st_[ND] != 0) + (st_[ND + 1] != 0) * 2 + (st_[ND + 2] != 0) * 4;
        ctx2_ = (mlen_ > 0 ? 1 + (mlen_ >= 16) * 2 + ((mexp_ >> (7 - bitpos_)) & 1) : 0) * 8 + seen;
        int sb = dotn<NI>(x_, &mw2_[(size_t)ctx2_ * NI]);
        sb = std::max(-2047, std::min(2047, sb));
        pb_ = T->sq[sb + 2048];
        int s = (sa + sb) >> 1;
#else
        int s = sa;
#endif
        pm_ = T->sq[s + 2048];
        U32 c1 = c4_ & 255;
        int p2 = a2_.pp(pm_, (int)((c0_ | (c1 << 8)) & 0xffff), s);
#if PCM_APMS > 1
        int p1 = a1_.pp(pm_, (int)c0_, s);
        int pr = (pm_ * 2 + p1 * 3 + p2 * 3 + 4) >> 3;
#else
        int pr = (pm_ + p2 * 3 + 2) >> 2;
#endif
        pr_ = std::max(1, std::min(4095, pr));
    }

    const Tabs *T_;
    U8 *buf_;
    U32 pos_ = 0;
    int hbits_, mbits_;
    ABuf ht_, t2_, t1_, t0_;
    std::vector<U32> mht_;
    U16 *htb_, *t2b_, *t1b_, *t0b_;
    U16 *b1_ = nullptr, *b2_ = nullptr;
    U16 *slot_[NC];
    U16 *cp_[NC];
    int st_[NC];
    U32 h_[NH];
    U16 wl_[256];
    U8 wlen_[256] = {0};
    U8 tok_left_ = 0;
    U32 hn_[2][NH], hn1_[2][NH], wn_[2][3];
    U32 ihn_[2][2] = {};
    U8 wtl_[2] = {0, 0};
    U16 smm_[64] = {0};
    int mcx_ = 0;
    std::vector<int> w_, mw2_;
    APM a1_, a2_;
    int ctx2_ = 0, pa_ = 2048, pb_ = 2048;
    alignas(16) int x_[NI] = {};
    int ctx_ = 0, pm_ = 2048, pr_ = 2048;
    U32 c0_ = 1, c4_ = 0, c8_ = 0, c12_ = 0, c16_ = 0, c20_ = 0, c24_ = 0, w0_ = 0, w1_ = 0, w2_ = 0;
    U32 it1_[256] = {}, i1v_ = 0, i2v_ = 0;
    U16 it2_[65536] = {};
    int bitpos_ = 0;
    U32 mlen_ = 0, mptr_ = 0, mexp_ = 0;
};

static inline void put64(std::vector<U8> &o, U64 v) { for (int i = 0; i < 8; ++i) o.push_back((U8)(v >> (8 * i))); }
static inline U64 get64(const U8 *p) { U64 v = 0; for (int i = 0; i < 8; ++i) v |= (U64)p[i] << (8 * i); return v; }

inline int auto_hbits(size_t lane_bytes) {
    int b = 18;
    while (b < 24 && ((size_t)1 << b) < lane_bytes / 2) ++b;
    if (lane_bytes >= (size_t)256 * 1024 && b < 24) b = 24;
    return b;
}

#ifndef PCM_HEAD
#define PCM_HEAD (1u << 20)
#endif
#ifndef PCM_HEAD_WIDE
#define PCM_HEAD_WIDE (2u << 20)
#endif
#ifndef PCM_DEFAULT_WIDE
#define PCM_DEFAULT_WIDE true
#endif

// Lane layout shared by encoder and decoder.
struct Layout {
    int lanes = 0;
    U64 n = 0, head = 0;
    U64 lane_begin(int i) const { return head + (n - head) * (U64)i / (U64)lanes; }
    U64 lane_end(int i) const { return head + (n - head) * (U64)(i + 1) / (U64)lanes; }
};

// Runs fn(i) for every lane on its own thread, lane 0 on the calling thread.
// Thread creation and lane-0 exceptions join already-started workers instead of
// leaving joinable threads (whose destruction would terminate the process).
template <class F>
inline void run_lanes(int lanes, F &&fn) {
#if defined(PIPR_WASM_SINGLE_THREAD)
    for (int i = 0; i < lanes; ++i) fn(i);
    return;
#else
    std::vector<std::thread> th;
    try {
        for (int i = 1; i < lanes; ++i) th.emplace_back([&fn, i] { fn(i); });
    } catch (...) {
        for (auto &t : th) if (t.joinable()) t.join();
        throw;
    }
    try {
        fn(0);
    } catch (...) {
        for (auto &t : th) if (t.joinable()) t.join();
        throw;
    }
    for (auto &t : th) t.join();
#endif
}

// Decoder resource policy.  The arithmetic format has no information-theoretic
// worst-case expansion ratio, so these are deliberately generous policy limits:
// normal PCM output observed for constant data is below 3000:1.  The memory cap
// bounds concurrent lane-model replication; oversized but structurally valid
// streams are decoded in smaller independent waves rather than rejected.
#ifndef PCM_DECODE_EXPANSION
#define PCM_DECODE_EXPANSION 4096u
#endif
#ifndef PCM_DECODE_OUTPUT_FLOOR
#define PCM_DECODE_OUTPUT_FLOOR (1ull << 20)
#endif
#ifndef PCM_DECODE_MAX_OUTPUT
#define PCM_DECODE_MAX_OUTPUT (0xfffffffeull)
#endif
#ifndef PCM_DECODE_LANE_MEMORY_CAP
#define PCM_DECODE_LANE_MEMORY_CAP (1ull << 28)
#endif

inline bool add_overflow_u64(U64 a, U64 b, U64 &out) {
    out = a + b;
    return out < a;
}

inline void validate_declared_output(U64 n, size_t slen) {
    const U64 scaled = slen > std::numeric_limits<U64>::max() / PCM_DECODE_EXPANSION
        ? std::numeric_limits<U64>::max() : U64(slen) * PCM_DECODE_EXPANSION;
    const U64 limit = std::max<U64>(PCM_DECODE_OUTPUT_FLOOR, scaled);
    if (n > limit || n > PCM_DECODE_MAX_OUTPUT || n > (U64)std::numeric_limits<size_t>::max())
        throw std::runtime_error("pcm: implausible decoded size");
}

inline U64 model_memory_estimate(int hbits, int mbits, bool v3model) {
    // Conservative virtual-memory estimate of one model: hashed states, match
    // index, fixed order-1/2 nibble tables, mixer rows and APMs.  Version-3's
    // 16-bit tables are roughly twice the fixed size of the v2 model.
    const U64 hash = (v3model ? 32ull : 16ull) << hbits;
    const U64 match = 4ull << mbits;
    const U64 fixed = v3model ? (44ull << 20) : (24ull << 20);
    U64 a = 0, b = 0;
    if (add_overflow_u64(hash, match, a) || add_overflow_u64(a, fixed, b)) return ~0ull;
    return b;
}

inline void validate_table_layout(const Layout &L, int hbits, int mbits) {
    if (hbits < 10 || hbits > 24 || mbits < 10 || mbits > 23)
        throw std::runtime_error("pcm: bad params");
    if (L.head > L.n) throw std::runtime_error("pcm: bad head");
    if (L.lanes < 0 || L.lanes > 64) throw std::runtime_error("pcm: bad lane count");
    if (L.lanes > 1 && U64(L.lanes) > L.n / 65536 + 1) throw std::runtime_error("pcm: implausible lane count");
    if ((L.n - L.head) > (~0ull) / (U64)std::max(1, L.lanes)) throw std::runtime_error("pcm: lane overflow");
}

// threads: number of lanes (one thread each).  head_bytes: serial warm-up span
// whose trained model seeds every lane.
template <bool W>
inline std::vector<U8> compress_t(const U8 *in, size_t n, int lanes, int hbits, size_t head_bytes, const U8 *wmask) {
    using Model = pipr_pcm::Model<W>;
    std::vector<U8> out;
    out.insert(out.end(), {'P', 'C', 'M', '1', 2});
    if (lanes < 1) lanes = 1;
    if (lanes > 64) lanes = 64;
    if ((size_t)lanes > n / 65536 + 1) lanes = (int)(n / 65536 + 1);
    if (n == 0) lanes = 0;
    Layout L;
    L.lanes = lanes; L.n = n;
    L.head = lanes > 1 ? std::min<U64>(head_bytes, n / 4) : 0;
    Params prm;
    if (hbits <= 0) hbits = auto_hbits(lanes ? (size_t)(L.head + (n - L.head) / std::max(1, lanes)) : 0);
    prm.hbits = hbits;
    prm.mbits = std::min(23, std::max(16, hbits - 1));
    out.push_back((U8)lanes);
    out.push_back((U8)prm.hbits);
    if (lanes > 0 && wmask) { prm.has_mask = true; std::memcpy(prm.wmask, wmask, 32); }
    out.push_back((U8)(prm.mbits | (W ? 0x80 : 0) | (prm.has_mask ? 0x40 : 0)));
    put64(out, n);
    put64(out, L.head);
    if (lanes == 0) return out;
    if (prm.has_mask) out.insert(out.end(), prm.wmask, prm.wmask + 32);
    const size_t H = (size_t)L.head;
    std::vector<std::vector<U8>> bufs(lanes);
    for (int i = 0; i < lanes; ++i) bufs[i].resize(H + (size_t)(L.lane_end(i) - L.lane_begin(i)) + 8);
    std::vector<std::unique_ptr<Model>> ms(lanes);
    ms[0] = std::make_unique<Model>(bufs[0].data(), prm);
    std::vector<U8> hs;
    if (H) encode_span(*ms[0], in, H, hs);
    std::vector<std::vector<U8>> parts(lanes);
    std::atomic<int> cloned{0};
    run_lanes(lanes, [&](int i) {
        if (i > 0) {
            std::memcpy(bufs[i].data(), in, H);
            ms[i] = std::make_unique<Model>(*ms[0], bufs[i].data());
            cloned.fetch_add(1);
        } else {
            while (cloned.load() < lanes - 1) std::this_thread::yield();
        }
        size_t a = (size_t)L.lane_begin(i), b = (size_t)L.lane_end(i);
        parts[i].reserve((b - a) / 3 + 64);
        encode_span(*ms[i], in + a, b - a, parts[i]);
        ms[i].reset();
    });
    put64(out, hs.size());
    for (int i = 0; i < lanes; ++i) put64(out, parts[i].size());
    out.insert(out.end(), hs.begin(), hs.end());
    for (int i = 0; i < lanes; ++i) out.insert(out.end(), parts[i].begin(), parts[i].end());
    return out;
}

// If the input is a pipr_wrt stream (mode 1), its code bytes become word-context
// characters (the mask is stored in the pcm header, so decode does not depend on it).
inline bool wrt_mask(const U8 *in, size_t n, U8 *mask) {
    if (n < 22 || std::memcmp(in, "WRT1", 4) != 0 || in[4] != 1) return false;
    size_t K = in[13], at = 21 + ((in[20] & 2) ? 1 : 0);
    if (at + K > n) return false;
    std::memset(mask, 0, 32);
    for (size_t i = 0; i < K; ++i) mask[in[at + i] >> 3] |= (U8)(1u << (in[at + i] & 7));
    return true;
}


// Extract both the WRT code alphabet and each code byte's token length when
// used as a lead byte.  The packed length table (two bits per byte value) is
// stored in v3 streams because the decoder only sees the compressed PCM payload.
inline bool wrt_info(const U8 *in, size_t n, U8 *mask, U8 *packed) {
    if (n < 22 || std::memcmp(in, "WRT1", 4) != 0 || in[4] != 1) return false;
    const unsigned K = in[13], n1 = in[14], n2 = in[15], n3 = in[16];
    if (!K || n1 + n2 + n3 != K) return false;
    const size_t at = 21 + ((in[20] & 2) ? 1 : 0);
    if (at + K > n) return false;
    std::memset(mask, 0, 32);
    std::memset(packed, 0, 64);
    for (size_t i = 0; i < K; ++i) {
        const U8 c = in[at + i];
        const unsigned len = i < n1 ? 1 : (i < n1 + n2 ? 2 : 3);
        mask[c >> 3] |= (U8)(1u << (c & 7));
        packed[c >> 2] |= (U8)(len << ((c & 3) * 2));
    }
    return true;
}

template <bool W>
inline std::vector<U8> compress3_t(const U8 *in, size_t n, int lanes, int hbits, size_t head_bytes, const Params &meta) {
    #if PCM3_USE_V2MODEL
    using Model = pipr_pcm::Model<W>;
#else
    using Model = pipr_pcm::Model3<W>;
#endif
    std::vector<U8> out;
    out.insert(out.end(), {'P', 'C', 'M', '1', 3});
    if (lanes < 1) lanes = 1;
    if (lanes > 64) lanes = 64;
    if ((size_t)lanes > n / 65536 + 1) lanes = (int)(n / 65536 + 1);
    if (n == 0) lanes = 0;
    Layout L;
    L.lanes = lanes; L.n = n;
    L.head = lanes > 1 ? std::min<U64>(head_bytes, n / 4) : 0;
    Params prm = meta;
    if (lanes == 0) { prm.has_mask = false; prm.has_wlen = false; }
    if (hbits <= 0) hbits = auto_hbits(lanes ? (size_t)(L.head + (n - L.head) / std::max(1, lanes)) : 0);
    prm.hbits = hbits;
    prm.mbits = std::min(23, std::max(16, hbits - 1));
    out.push_back((U8)lanes);
    out.push_back((U8)prm.hbits);
    out.push_back((U8)(prm.mbits | (W ? 0x80 : 0) | (prm.has_mask ? 0x40 : 0) | (prm.has_wlen ? 0x20 : 0)));
    put64(out, n);
    put64(out, L.head);
    if (lanes == 0) return out;
    if (prm.has_mask) out.insert(out.end(), prm.wmask, prm.wmask + 32);
    if (prm.has_wlen) out.insert(out.end(), prm.wlenpack, prm.wlenpack + 64);
    const size_t H = (size_t)L.head;
    std::vector<std::vector<U8>> bufs(lanes);
    for (int i = 0; i < lanes; ++i) bufs[i].resize(H + (size_t)(L.lane_end(i) - L.lane_begin(i)) + 8);
    std::vector<std::unique_ptr<Model>> ms(lanes);
    ms[0] = std::make_unique<Model>(bufs[0].data(), prm);
    std::vector<U8> hs;
    if (H) encode_span(*ms[0], in, H, hs);
    std::vector<std::vector<U8>> parts(lanes);
    std::atomic<int> cloned{0};
    run_lanes(lanes, [&](int i) {
        if (i > 0) {
            std::memcpy(bufs[i].data(), in, H);
            ms[i] = std::make_unique<Model>(*ms[0], bufs[i].data());
            cloned.fetch_add(1);
        } else {
            while (cloned.load() < lanes - 1) std::this_thread::yield();
        }
        size_t a = (size_t)L.lane_begin(i), b = (size_t)L.lane_end(i);
        parts[i].reserve((b - a) / 3 + 64);
        encode_span(*ms[i], in + a, b - a, parts[i]);
        ms[i].reset();
    });
    put64(out, hs.size());
    for (int i = 0; i < lanes; ++i) put64(out, parts[i].size());
    out.insert(out.end(), hs.begin(), hs.end());
    for (int i = 0; i < lanes; ++i) out.insert(out.end(), parts[i].begin(), parts[i].end());
    return out;
}

// Cheap scale-independent text test used only to decide whether the reversible
// input-learned WRT pass is worth attempting inside PCM for inputs that the
// outer pipeline did not already transform.  WRT itself still has to prove a
// real byte saving on this input.
inline bool pcm_text_rich(const U8 *in, size_t n) {
    const size_t want = std::min<size_t>(n, 65536);
    if (!want) return false;
    const size_t stride = std::max<size_t>(1, n / want);
    size_t cnt = 0, good = 0, letters = 0;
    for (size_t pos = 0; pos < n && cnt < want; pos += stride, ++cnt) {
        const U8 c = in[pos];
        good += ((c >= 32 && c <= 126) || c == '\n' || c == '\r' || c == '\t' || c >= 128);
        letters += (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }
    return good * 5 >= cnt * 4 && letters * 8 >= cnt;
}

// wide: 12-input context set (best bytes); lean: 8 inputs (about 1.4x faster).
inline std::vector<U8> compress(const U8 *in, size_t n, int lanes, bool wide = PCM_DEFAULT_WIDE, int hbits = 0,
                                size_t head_bytes = 0, const U8 *wmask = nullptr) {
    if (head_bytes == 0) head_bytes = wide ? PCM_HEAD_WIDE : PCM_HEAD;
    const bool already_wrt = n >= 5 && std::memcmp(in, "WRT1", 4) == 0;
    std::vector<U8> iwbuf;
    const U8 *cin = in;
    size_t cn = n;
    bool internal_wrt = false;
    if (!already_wrt && n >= (size_t(4) << 20) && pcm_text_rich(in, n)) {
        pipr_wrt::Options wo = pipr_wrt::backend_options(true);
        wo.threads = std::max(1, lanes);
        wo.order = 1;
        pipr_wrt::Stats ws;
        pipr_wrt::forward(in, n, iwbuf, wo, &ws);
        if (!ws.bypass && iwbuf.size() >= 22 && iwbuf[4] == 1 && iwbuf.size() * 20 < n * 19) {
            cin = iwbuf.data();
            cn = iwbuf.size();
            internal_wrt = true;
        }
    }
    Params meta;
    U8 m[32], wp[64];
    if (wrt_info(cin, cn, m, wp)) {
        meta.has_mask = true;
#ifdef PCM_NO_WLEN
        meta.has_wlen = false;
#else
        meta.has_wlen = true;
#endif
        std::memcpy(meta.wmask, m, 32);
        std::memcpy(meta.wlenpack, wp, 64);
    } else if (wmask) {
        meta.has_mask = true;
        std::memcpy(meta.wmask, wmask, 32);
    }
    std::vector<U8> out = wide ? compress3_t<true>(cin, cn, lanes, hbits, head_bytes, meta)
                               : compress3_t<false>(cin, cn, lanes, hbits, head_bytes, meta);
    if (internal_wrt && out.size() > 8 && out[4] == 3) out[5] |= 0x80;
    return out;
}

inline bool is_pcm(const U8 *src, size_t slen) {
    return slen >= 24 && std::memcmp(src, "PCM1", 4) == 0 && (src[4] == 2 || src[4] == 3);
}

// Stored container (lanes = 0): the raw bytes follow the header.
inline std::vector<U8> compress_stored(const U8 *in, size_t n) {
    std::vector<U8> out;
    out.insert(out.end(), {'P', 'C', 'M', '1', 2, 0, 18, 18});
    put64(out, n);
    put64(out, 0);
    out.insert(out.end(), in, in + n);
    return out;
}

// Decode the lane streams after their header/table has been validated.  The
// normal path is the original clone-per-lane parallel decoder.  If the
// attacker-controlled lane count/table sizes would replicate that model past
// PCM_DECODE_LANE_MEMORY_CAP, lanes instead run in bounded-width waves and each
// lane re-decodes the warm-up head into a fresh model.  Redecoding the head is
// exactly the encoder/clone state transition, so the archive format and bytes
// are unchanged while peak replication stays bounded.
template <class Model>
inline void decode_lane_set(const U8 *src, const Layout &L, const Params &prm,
                            const std::vector<U64> &len, const std::vector<U64> &off,
                            std::vector<U8> &out, bool v3model) {
    const int lanes = L.lanes;
    const size_t H = (size_t)L.head;
    size_t max_span = H + 8;
    for (int i = 0; i < lanes; ++i) {
        const size_t need = H + (size_t)(L.lane_end(i) - L.lane_begin(i)) + 8;
        max_span = std::max(max_span, need);
    }
    const U64 model_bytes = model_memory_estimate(prm.hbits, prm.mbits, v3model);
    U64 per_lane = 0, all_fast = 0;
    if (add_overflow_u64(model_bytes, (U64)max_span, per_lane) ||
        per_lane > ~0ull / (U64)lanes)
        throw std::runtime_error("pcm: lane memory overflow");
    all_fast = per_lane * (U64)lanes;

    if (all_fast <= PCM_DECODE_LANE_MEMORY_CAP) {
        std::vector<std::vector<U8>> bufs(lanes);
        for (int i = 0; i < lanes; ++i) bufs[i].resize(H + (size_t)(L.lane_end(i) - L.lane_begin(i)) + 8);
        std::vector<std::unique_ptr<Model>> ms(lanes);
        ms[0] = std::make_unique<Model>(bufs[0].data(), prm);
        if (H) decode_span(*ms[0], src + off[0], (size_t)len[0], H);
        std::memcpy(out.data(), bufs[0].data(), H);
#if defined(PIPR_WASM_SINGLE_THREAD)
        for (int i = 1; i < lanes; ++i) {
            std::memcpy(bufs[i].data(), bufs[0].data(), H);
            ms[i] = std::make_unique<Model>(*ms[0], bufs[i].data());
        }
#endif
        std::atomic<int> cloned{0};
        std::atomic<int> bad{0};
        run_lanes(lanes, [&](int i) {
            bool counted = false;
            try {
                if (bad.load(std::memory_order_acquire)) return;
                if (i > 0) {
#if !defined(PIPR_WASM_SINGLE_THREAD)
                    std::memcpy(bufs[i].data(), bufs[0].data(), H);
                    ms[i] = std::make_unique<Model>(*ms[0], bufs[i].data());
#endif
                    cloned.fetch_add(1, std::memory_order_release);
                    counted = true;
                } else {
#if !defined(PIPR_WASM_SINGLE_THREAD)
                    while (cloned.load(std::memory_order_acquire) < lanes - 1 &&
                           !bad.load(std::memory_order_acquire)) std::this_thread::yield();
                    if (bad.load(std::memory_order_acquire)) return;
#endif
                }
                if (bad.load(std::memory_order_acquire)) return;
                size_t a = (size_t)L.lane_begin(i), b = (size_t)L.lane_end(i);
                decode_span(*ms[i], src + off[i + 1], (size_t)len[i + 1], b - a);
                std::memcpy(out.data() + a, bufs[i].data() + H, b - a);
                ms[i].reset();
            } catch (...) {
                bad.store(1, std::memory_order_release);
                if (i > 0 && !counted) cloned.fetch_add(1, std::memory_order_release);
            }
        });
        if (bad.load(std::memory_order_acquire)) throw std::runtime_error("pcm: lane allocation or decode failed");
        return;
    }

    const U64 width64 = std::max<U64>(1, std::min<U64>((U64)lanes, PCM_DECODE_LANE_MEMORY_CAP / std::max<U64>(1, per_lane)));
    const int width = (int)width64;
    for (int base_lane = 0; base_lane < lanes; base_lane += width) {
        const int wc = std::min(width, lanes - base_lane);
        std::vector<std::vector<U8>> bufs(wc);
        for (int wi = 0; wi < wc; ++wi) {
            const int lane = base_lane + wi;
            bufs[wi].resize(H + (size_t)(L.lane_end(lane) - L.lane_begin(lane)) + 8);
        }
        std::vector<std::unique_ptr<Model>> ms(wc);
        std::atomic<int> bad{0};
        run_lanes(wc, [&](int wi) {
            try {
                const int lane = base_lane + wi;
                ms[wi] = std::make_unique<Model>(bufs[wi].data(), prm);
                if (H) decode_span(*ms[wi], src + off[0], (size_t)len[0], H);
                if (lane == 0 && H) std::memcpy(out.data(), bufs[wi].data(), H);
                const size_t a = (size_t)L.lane_begin(lane), b = (size_t)L.lane_end(lane);
                decode_span(*ms[wi], src + off[lane + 1], (size_t)len[lane + 1], b - a);
                std::memcpy(out.data() + a, bufs[wi].data() + H, b - a);
                ms[wi].reset();
            } catch (...) {
                bad.store(1, std::memory_order_release);
            }
        });
        if (bad.load(std::memory_order_acquire)) throw std::runtime_error("pcm: lane allocation or decode failed");
    }
}

template <bool W>
inline std::vector<U8> decompress_t(const U8 *src, size_t slen) {
    using Model = pipr_pcm::Model<W>;
    Layout L;
    L.lanes = src[5];
    Params prm;
    prm.hbits = src[6];
    prm.mbits = src[7] & 0x3f;
    prm.has_mask = (src[7] & 0x40) != 0;
    L.n = get64(src + 8);
    L.head = get64(src + 16);
    validate_table_layout(L, prm.hbits, prm.mbits);
    if (L.lanes == 0) {
        if (L.n > slen - 24 || L.n > (U64)std::numeric_limits<size_t>::max()) throw std::runtime_error("pcm: truncated stored block");
        return std::vector<U8>(src + 24, src + 24 + (size_t)L.n);
    }
    validate_declared_output(L.n, slen);
    const int lanes = L.lanes;
    const size_t base = 24 + (prm.has_mask ? 32 : 0);
    size_t hdr = base + 8 * (size_t)(lanes + 1);
    if (slen < hdr) throw std::runtime_error("pcm: truncated");
    if (prm.has_mask) std::memcpy(prm.wmask, src + 24, 32);
    std::vector<U64> len(lanes + 1), off(lanes + 1);
    U64 o = hdr;
    for (int i = 0; i <= lanes; ++i) {
        len[i] = get64(src + base + 8 * i);
        if (len[i] > (U64)slen - o) throw std::runtime_error("pcm: truncated");
        off[i] = o;
        o += len[i];
    }
    if (o != slen) throw std::runtime_error("pcm: trailing bytes");
    std::vector<U8> out((size_t)L.n);
    decode_lane_set<Model>(src, L, prm, len, off, out, false);
    return out;
}


template <bool W>
inline std::vector<U8> decompress3_t(const U8 *src, size_t slen) {
    #if PCM3_USE_V2MODEL
    using Model = pipr_pcm::Model<W>;
#else
    using Model = pipr_pcm::Model3<W>;
#endif
    Layout L;
    const bool internal_wrt = (src[5] & 0x80) != 0;
    L.lanes = src[5] & 0x7f;
    Params prm;
    prm.hbits = src[6];
    prm.mbits = src[7] & 0x1f;
    prm.has_mask = (src[7] & 0x40) != 0;
    prm.has_wlen = (src[7] & 0x20) != 0;
    L.n = get64(src + 8);
    L.head = get64(src + 16);
    validate_table_layout(L, prm.hbits, prm.mbits);
    if (L.lanes == 0) {
        if (L.n > slen - 24 || L.n > (U64)std::numeric_limits<size_t>::max()) throw std::runtime_error("pcm: truncated stored block");
        return std::vector<U8>(src + 24, src + 24 + (size_t)L.n);
    }
    validate_declared_output(L.n, slen);
    const int lanes = L.lanes;
    const size_t base = 24 + (prm.has_mask ? 32 : 0) + (prm.has_wlen ? 64 : 0);
    size_t hdr = base + 8 * (size_t)(lanes + 1);
    if (slen < hdr) throw std::runtime_error("pcm: truncated");
    size_t meta_at = 24;
    if (prm.has_mask) { std::memcpy(prm.wmask, src + meta_at, 32); meta_at += 32; }
    if (prm.has_wlen) std::memcpy(prm.wlenpack, src + meta_at, 64);
    std::vector<U64> len(lanes + 1), off(lanes + 1);
    U64 o = hdr;
    for (int i = 0; i <= lanes; ++i) {
        len[i] = get64(src + base + 8 * i);
        if (len[i] > (U64)slen - o) throw std::runtime_error("pcm: truncated");
        off[i] = o;
        o += len[i];
    }
    if (o != slen) throw std::runtime_error("pcm: trailing bytes");
    std::vector<U8> out((size_t)L.n);
    decode_lane_set<Model>(src, L, prm, len, off, out, PCM3_USE_V2MODEL ? false : true);
    if (internal_wrt) {
        std::vector<U8> raw;
        if (!pipr_wrt::inverse(out, raw, std::max(1, lanes))) throw std::runtime_error("pcm: WRT inversion failed");
        return raw;
    }
    return out;
}
inline std::vector<U8> decompress(const U8 *src, size_t slen) {
    if (!is_pcm(src, slen)) throw std::runtime_error("pcm: bad header");
    if (src[4] == 2) return (src[7] & 0x80) ? decompress_t<true>(src, slen) : decompress_t<false>(src, slen);
    return (src[7] & 0x80) ? decompress3_t<true>(src, slen) : decompress3_t<false>(src, slen);
}

}  // namespace pipr_pcm
