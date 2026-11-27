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
//   4  1  version (3)
//   5  1  lanes L (0 = stored: N raw bytes follow at offset 24)
//   6  1  hash table log2 (buckets of 16 bytes)
//   7  1  match index log2
//   8  8  raw length N
//   16 8  warm-up head length H (coded serially first)
//   24 128 code lengths of the 8-bit-limited canonical Huffman binarization
//          (two 4-bit lengths per byte, 0 = byte absent)
//   152 8*(L+1) stream lengths (head, lane 0..L-1), then the streams.
// Lane i covers bytes [H + i*(N-H)/L, H + (i+1)*(N-H)/L).

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifndef PCM_MIXSETS
#define PCM_MIXSETS 2560
#endif
#ifndef PCM_MIX2
#define PCM_MIX2 1
#endif
#ifndef PCM_APMS
#define PCM_APMS 1
#endif
#ifndef PCM_PF
#define PCM_PF 1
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
struct Tabs {
    int16_t st[4096];   // stretch(p12)
    int16_t sq[4096];   // squash(d+2048)
    U8 nex[256][2];     // bit-history state transitions
    U8 pri[256];        // n0+n1 (replacement priority)
    U32 init[256];      // StateMap initial value (22-bit prob << 10)
    int dt[1024];       // 1/(n+1.5) learning rates
    int nstates = 0;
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
// Per-file binarization: canonical Huffman code limited to 8 bits.  A byte is
// coded as the bits of its code (MSB first); the partial-code path
// c0 = 1 << depth | bits addresses the same nibble trees as a partial byte.
struct Code {
    U8 len[256];
    U16 bits[256];
    int16_t sym[512];  // path -> byte, -1 for internal or unused paths
    void identity() { for (int b = 0; b < 256; ++b) len[b] = 8; finish(); }
    // Canonical codes from lengths (0 = unused).
    void finish() {
        for (int i = 0; i < 512; ++i) sym[i] = -1;
        U32 code = 0;
        int prev = 0;
        for (int l = 1; l <= 8; ++l) {
            for (int b = 0; b < 256; ++b) {
                if (len[b] != l) continue;
                code <<= (l - prev);
                prev = l;
                bits[b] = (U16)code;
                sym[(1u << l) | code] = (int16_t)b;
                ++code;
            }
        }
        for (int b = 0; b < 256; ++b) if (len[b] == 0) bits[b] = 0;
    }
    void build(const U64 *freq) {
        int used = 0, last = 0;
        for (int b = 0; b < 256; ++b) if (freq[b]) { ++used; last = b; }
        for (int b = 0; b < 256; ++b) len[b] = 0;
        if (used == 0) { identity(); return; }
        if (used == 1) { len[last] = 1; finish(); return; }
        // Huffman lengths (O(n^2) merge over <= 256 leaves).
        std::vector<U64> w;
        std::vector<int> parent, leaf;
        std::vector<int> act;
        for (int b = 0; b < 256; ++b)
            if (freq[b]) { leaf.push_back(b); w.push_back(freq[b]); parent.push_back(-1); act.push_back((int)w.size() - 1); }
        while (act.size() > 1) {
            int i1 = -1, i2 = -1;
            for (int k = 0; k < (int)act.size(); ++k) {
                int a = act[k];
                if (i1 < 0 || w[a] < w[act[i1]]) { i2 = i1; i1 = k; }
                else if (i2 < 0 || w[a] < w[act[i2]]) i2 = k;
            }
            int a = act[i1], bnode = act[i2];
            w.push_back(w[a] + w[bnode]);
            parent.push_back(-1);
            int nn = (int)w.size() - 1;
            parent[a] = nn; parent[bnode] = nn;
            if (i1 > i2) std::swap(i1, i2);
            act.erase(act.begin() + i2);
            act.erase(act.begin() + i1);
            act.push_back(nn);
        }
        for (int k = 0; k < (int)leaf.size(); ++k) {
            int d = 0;
            for (int x = k; parent[x] >= 0; x = parent[x]) ++d;
            len[leaf[k]] = (U8)std::min(8, std::max(1, d));
        }
        // Enforce Kraft (in units of 2^-8): lengthen the least frequent short codes.
        auto kraft = [&] { U32 k = 0; for (int b = 0; b < 256; ++b) if (len[b]) k += 1u << (8 - len[b]); return k; };
        U32 K = kraft();
        while (K > 256) {
            int best = -1;
            for (int b = 0; b < 256; ++b) {
                if (!len[b] || len[b] >= 8) continue;
                if (best < 0 || len[b] > len[best] || (len[b] == len[best] && freq[b] < freq[best])) best = b;
            }
            K -= 1u << (7 - len[best]);
            ++len[best];
        }
        finish();
    }
};

struct Params {
    int hbits = 22;    // log2 buckets in the shared hashed table (16 B each)
    int mbits = 22;    // log2 match index entries
    const Code *code = nullptr;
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

// W = false: lean set (o1 o2 | o3 o4 o6 word), 8 mixer inputs.
// W = true : wide set (o0 o1 o2 | o3 o4 o5 o6 o8 word word-bigram), 12 inputs.
struct ABuf {
    U8 *p = nullptr;
    size_t n = 0;
    explicit ABuf(size_t sz) : p((U8 *)::operator new(sz, std::align_val_t(64))), n(sz) { std::memset(p, 0, sz); }
    ABuf(const ABuf &o) : p((U8 *)::operator new(o.n, std::align_val_t(64))), n(o.n) { std::memcpy(p, o.p, n); }
    ABuf &operator=(const ABuf &) = delete;
    ~ABuf() { ::operator delete(p, std::align_val_t(64)); }
};

template <bool W>
class Model {
public:
    static constexpr int ND = W ? 3 : 2;   // direct nibble-tree contexts
    static constexpr int NH = W ? 7 : 4;   // hashed contexts
    static constexpr int NI = W ? 12 : 8;  // NC + match + bias (+pad), multiple of 4
    static constexpr int NC = ND + NH;     // bit-history contexts
    explicit Model(U8 *buf, const Params &prm)
        : T_(&tabs()), code_(prm.code), buf_(buf), hbits_(prm.hbits), mbits_(prm.mbits),
          ht_(((size_t)16 << prm.hbits) + 64), t2_((size_t)65536 * 17 * 16 + 64),
          t1_((size_t)256 * 17 * 16 + 64), t0_((size_t)17 * 16), mht_((size_t)1 << prm.mbits, 0),
          w_((size_t)PCM_MIXSETS * NI), w2_((size_t)64 * NI), a1_(512), a2_(131072) {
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
    inline size_t pos() const { return pos_; }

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
        if (mlen_ > 0 && (mexp_ >> (mlenc_ - bp)) != c0) mlen_ = 0;
        int sym = code_->sym[c0 & 511];
        if (sym < 0 && bp >= 8) sym = 0;  // only reachable on a corrupt stream
        if (sym >= 0) {
            U8 c = (U8)sym;
            buf_[pos_++] = c;
            c8_ = (c8_ << 8) | (c4_ >> 24);
            c4_ = (c4_ << 8) | c;
            c0_ = 1; bitpos_ = 0;
            byte_update_contexts();
            set_slots_nibble0();
        } else if (bp == 4) {
            set_slots_nibble1();
        } else {
            int k = bp & 3;
            U32 node = (bp < 4) ? c0 : ((1u << k) | (c0 & ((1u << k) - 1)));
            for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + node;
#if PCM_PF
            if (bp == 3) prefetch_nibble1(c0);
#endif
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

    void byte_update_contexts() {
        U32 c = c4_ & 255;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 128) {
            U32 lc = (c >= 'A' && c <= 'Z') ? c + 32 : c;
            w0_ = hc(w0_ + lc, 0x1234567u);
        } else if (w0_) {
            w1_ = w0_; w0_ = 0;
        }
        if constexpr (W) {
            h_[0] = hc(c4_ & 0xffffff, 3);
            h_[1] = hc(c4_, 4);
            h_[2] = hc(c4_, (c8_ & 0xff) | 0x500);
            h_[3] = hc(c4_, (c8_ & 0xffff) | 0x60000);
            h_[4] = hc(hc(c4_, c8_), 8);
            h_[5] = hc(w0_, w0_ ? 9 : (0x100 | c));
            h_[6] = hc(w0_ ^ hc(w1_, 11), w0_ ? 10 : (0x200 | c));
        } else {
            h_[0] = hc(c4_ & 0xffffff, 3);
            h_[1] = hc(c4_, 4);
            h_[2] = hc(c4_, (c8_ & 0xffff) | 0x60000);
            h_[3] = hc(w0_, w0_ ? 9 : (0x100 | c));
        }
        for (int i = 0; i < NH; ++i) prefetch_h(h_[i]);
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
        if (mlen_ > 0) {
            U32 eb = buf_[mptr_];
            mlenc_ = code_->len[eb];
            mexp_ = (1u << mlenc_) | code_->bits[eb];
        } else {
            mexp_ = 0; mlenc_ = 0;
        }
    }

    void prefetch_nibble1(U32 c0) {
        U32 n0 = (c0 << 1) & 15, n1 = n0 | 1;
        for (int i = 0; i < NH; ++i) {
            prefetch_h(hc(h_[i], n0 + 16));
            prefetch_h(hc(h_[i], n1 + 16));
        }
    }
    void prefetch_next_byte(U32 c0) {
        U32 c8n = (c8_ << 8) | (c4_ >> 24);
        for (U32 b = 0; b < 2; ++b) {
            U32 c4n = (c4_ << 8) | (((c0 << 1) | b) & 255);
            prefetch_h(hc(c4n & 0xffffff, 3));
            prefetch_h(hc(c4n, 4));
            if constexpr (W) {
                prefetch_h(hc(c4n, (c8n & 0xff) | 0x500));
                prefetch_h(hc(c4n, (c8n & 0xffff) | 0x60000));
                prefetch_h(hc(hc(c4n, c8n), 8));
            } else {
                prefetch_h(hc(c4n, (c8n & 0xffff) | 0x60000));
            }
        }
    }

    void set_slots_nibble0() {
        if constexpr (W) { slot_[0] = t0b_; slot_[1] = b1_; slot_[2] = b2_; }
        else { slot_[0] = b1_; slot_[1] = b2_; }
        for (int i = 0; i < NH; ++i) slot_[ND + i] = find(h_[i]);
        for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + 1;
    }
    void set_slots_nibble1() {
        U32 nib = c0_ & 15;
        U32 hh[NH];
        for (int i = 0; i < NH; ++i) { hh[i] = hc(h_[i], nib + 16); prefetch_h(hh[i]); }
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
            int eb = (int)((mexp_ >> (mlenc_ - 1 - bitpos_)) & 1);
            int q = mlen_ < 16 ? (int)mlen_ : 16 + std::min(15, (int)(mlen_ - 16) >> 2);
            mcx_ = q * 2 + eb;
            x_[NC] = T->st[smm_[mcx_] >> 20];
            mq = 1 + (mlen_ >= 16) + eb * 2;
        } else {
            x_[NC] = 0;
        }
        x_[NC + 1] = 256;
#if PCM_MIXSETS > 256
        ctx_ = (int)c0_ + 512 * mq;
#else
        ctx_ = (int)c0_;
        (void)mq;
#endif
        int sa = dotn<NI>(x_, &w_[(size_t)ctx_ * NI]);
        sa = std::max(-2047, std::min(2047, sa));
        pa_ = T->sq[sa + 2048];
#if PCM_MIX2
        int seen = (st_[ND] != 0) + (st_[ND + 1] != 0) * 2 + (st_[ND + 2] != 0) * 4;
        ctx2_ = (mlen_ > 0 ? 1 + (mlen_ >= 16) * 2 + (int)((mexp_ >> (mlenc_ - 1 - bitpos_)) & 1) : 0) * 8 + seen;
        int sb = dotn<NI>(x_, &w2_[(size_t)ctx2_ * NI]);
        sb = std::max(-2047, std::min(2047, sb));
        pb_ = T->sq[sb + 2048];
        int s = (sa + sb) >> 1;
#else
        int s = sa;
#endif
        pm_ = T->sq[s + 2048];
        U32 c1 = c4_ & 255;
        int p2 = a2_.pp(pm_, (int)((c0_ | (c1 << 9)) & 0x1ffff), s);
#if PCM_APMS > 1
        int p1 = a1_.pp(pm_, (int)c0_, s);
        int pr = (pm_ * 2 + p1 * 3 + p2 * 3 + 4) >> 3;
#else
        int pr = (pm_ + p2 * 3 + 2) >> 2;
#endif
        pr_ = std::max(1, std::min(4095, pr));
    }

    const Tabs *T_;
    const Code *code_;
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
    U32 mlen_ = 0, mptr_ = 0, mexp_ = 0, mlenc_ = 0;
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
inline void encode_span(M &m, const Code &cd, const U8 *in, size_t n, std::vector<U8> &out) {
    Encoder enc(out);
    for (size_t i = 0; i < n; ++i) {
        U32 c = in[i], bits = cd.bits[c];
        for (int j = cd.len[c] - 1; j >= 0; --j) {
            int y = (bits >> j) & 1;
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
    for (size_t i = 0; i < n; ++i) {
        size_t p0 = m.pos();
        while (m.pos() == p0) m.update(dec.code(m.p()));
    }
}

static inline void put64(std::vector<U8> &o, U64 v) { for (int i = 0; i < 8; ++i) o.push_back((U8)(v >> (8 * i))); }
static inline U64 get64(const U8 *p) { U64 v = 0; for (int i = 0; i < 8; ++i) v |= (U64)p[i] << (8 * i); return v; }

inline int auto_hbits(size_t lane_bytes) {
    int b = 18;
    while (b < 23 && ((size_t)1 << b) < lane_bytes / 2) ++b;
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
template <class F>
inline void run_lanes(int lanes, F &&fn) {
    std::vector<std::thread> th;
    for (int i = 1; i < lanes; ++i) th.emplace_back([&fn, i] { fn(i); });
    fn(0);
    for (auto &t : th) t.join();
}

// threads: number of lanes (one thread each).  head_bytes: serial warm-up span
// whose trained model seeds every lane.
template <bool W>
inline std::vector<U8> compress_t(const U8 *in, size_t n, int lanes, int hbits, size_t head_bytes) {
    using Model = pipr_pcm::Model<W>;
    std::vector<U8> out;
    out.insert(out.end(), {'P', 'C', 'M', '1', 3});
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
    prm.mbits = std::min(22, std::max(16, hbits));
    out.push_back((U8)lanes);
    out.push_back((U8)prm.hbits);
    out.push_back((U8)(prm.mbits | (W ? 0x80 : 0)));
    put64(out, n);
    put64(out, L.head);
    if (lanes == 0) return out;
    Code code;
    {
        U64 freq[256] = {0};
        for (size_t i = 0; i < n; ++i) ++freq[in[i]];
        code.build(freq);
    }
    for (int b = 0; b < 256; b += 2) out.push_back((U8)(code.len[b] | (code.len[b + 1] << 4)));
    prm.code = &code;
    const size_t H = (size_t)L.head;
    std::vector<std::vector<U8>> bufs(lanes);
    for (int i = 0; i < lanes; ++i) bufs[i].resize(H + (size_t)(L.lane_end(i) - L.lane_begin(i)) + 8);
    std::vector<std::unique_ptr<Model>> ms(lanes);
    ms[0] = std::make_unique<Model>(bufs[0].data(), prm);
    std::vector<U8> hs;
    if (H) encode_span(*ms[0], code, in, H, hs);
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
        encode_span(*ms[i], code, in + a, b - a, parts[i]);
        ms[i].reset();
    });
    put64(out, hs.size());
    for (int i = 0; i < lanes; ++i) put64(out, parts[i].size());
    out.insert(out.end(), hs.begin(), hs.end());
    for (int i = 0; i < lanes; ++i) out.insert(out.end(), parts[i].begin(), parts[i].end());
    return out;
}

// wide: 12-input context set (best bytes); lean: 8 inputs (about 1.4x faster).
inline std::vector<U8> compress(const U8 *in, size_t n, int lanes, bool wide = PCM_DEFAULT_WIDE, int hbits = 0,
                                size_t head_bytes = 0) {
    if (head_bytes == 0) head_bytes = wide ? PCM_HEAD_WIDE : PCM_HEAD;
    return wide ? compress_t<true>(in, n, lanes, hbits, head_bytes) : compress_t<false>(in, n, lanes, hbits, head_bytes);
}

inline bool is_pcm(const U8 *src, size_t slen) {
    return slen >= 24 && std::memcmp(src, "PCM1", 4) == 0 && src[4] == 3;
}

// Stored container (lanes = 0): the raw bytes follow the header.
inline std::vector<U8> compress_stored(const U8 *in, size_t n) {
    std::vector<U8> out;
    out.insert(out.end(), {'P', 'C', 'M', '1', 3, 0, 18, 18});
    put64(out, n);
    put64(out, 0);
    out.insert(out.end(), in, in + n);
    return out;
}

template <bool W>
inline std::vector<U8> decompress_t(const U8 *src, size_t slen) {
    using Model = pipr_pcm::Model<W>;
    Layout L;
    L.lanes = src[5];
    Params prm;
    prm.hbits = src[6];
    prm.mbits = src[7] & 0x7f;
    if (prm.hbits < 10 || prm.hbits > 28 || prm.mbits < 10 || prm.mbits > 28) throw std::runtime_error("pcm: bad params");
    L.n = get64(src + 8);
    L.head = get64(src + 16);
    if (L.lanes == 0) {
        if (L.n > slen - 24) throw std::runtime_error("pcm: truncated stored block");
        return std::vector<U8>(src + 24, src + 24 + (size_t)L.n);
    }
    std::vector<U8> out((size_t)L.n);
    if (L.head > L.n) throw std::runtime_error("pcm: bad head");
    const int lanes = L.lanes;
    size_t hdr = 24 + 128 + 8 * (size_t)(lanes + 1);
    if (slen < hdr) throw std::runtime_error("pcm: truncated");
    Code code;
    U32 kraft = 0;
    for (int b = 0; b < 256; b += 2) {
        code.len[b] = src[24 + b / 2] & 15;
        code.len[b + 1] = src[24 + b / 2] >> 4;
    }
    for (int b = 0; b < 256; ++b) {
        if (code.len[b] > 8) throw std::runtime_error("pcm: bad code");
        if (code.len[b]) kraft += 1u << (8 - code.len[b]);
    }
    if (kraft == 0 || kraft > 256) throw std::runtime_error("pcm: bad code");
    code.finish();
    prm.code = &code;
    std::vector<U64> len(lanes + 1), off(lanes + 1);
    U64 o = hdr;
    for (int i = 0; i <= lanes; ++i) { len[i] = get64(src + 24 + 128 + 8 * i); off[i] = o; o += len[i]; }
    if (o > slen) throw std::runtime_error("pcm: truncated");
    const size_t H = (size_t)L.head;
    std::vector<std::vector<U8>> bufs(lanes);
    for (int i = 0; i < lanes; ++i) bufs[i].resize(H + (size_t)(L.lane_end(i) - L.lane_begin(i)) + 8);
    std::vector<std::unique_ptr<Model>> ms(lanes);
    ms[0] = std::make_unique<Model>(bufs[0].data(), prm);
    if (H) decode_span(*ms[0], src + off[0], (size_t)len[0], H);
    std::memcpy(out.data(), bufs[0].data(), H);
    std::atomic<int> cloned{0};
    run_lanes(lanes, [&](int i) {
        if (i > 0) {
            std::memcpy(bufs[i].data(), bufs[0].data(), H);
            ms[i] = std::make_unique<Model>(*ms[0], bufs[i].data());
            cloned.fetch_add(1);
        } else {
            while (cloned.load() < lanes - 1) std::this_thread::yield();
        }
        size_t a = (size_t)L.lane_begin(i), b = (size_t)L.lane_end(i);
        decode_span(*ms[i], src + off[i + 1], (size_t)len[i + 1], b - a);
        std::memcpy(out.data() + a, bufs[i].data() + H, b - a);
        ms[i].reset();
    });
    return out;
}

inline std::vector<U8> decompress(const U8 *src, size_t slen) {
    if (!is_pcm(src, slen)) throw std::runtime_error("pcm: bad header");
    return (src[7] & 0x80) ? decompress_t<true>(src, slen) : decompress_t<false>(src, slen);
}

}  // namespace pipr_pcm
