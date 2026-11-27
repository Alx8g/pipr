// pipr_pcm.hpp -- PCM: parallel lean context mixing back end.
//
// The input is cut into L contiguous lanes; each lane is coded by its own
// lean bit-history context mixer on its own thread (encode and decode are
// symmetric, so decode is just as parallel).  Per lane model:
//   order 0 (direct), order 1 and 2 (direct nibble trees), orders 3,4,5,6,8
//   and two word contexts (hashed, nibble-addressed 16-byte buckets, three
//   way associative inside one 64-byte line), a match model, bit-history
//   states mapped by adaptive StateMaps, two mixers (selected by partial byte
//   and by match/order state) averaged in the logistic domain, two APM stages,
//   and a 32-bit binary arithmetic coder.
//
// Container "PCM1" (little-endian):
//   0  4  magic "PCM1"
//   4  1  version (1)
//   5  1  lanes L (0 = stored)
//   6  1  hash table log2 (buckets of 16 bytes)
//   7  1  reserved
//   8  8  raw length N
//   16 8*L compressed lane lengths, then the lane streams.
// Lane i covers bytes [i*N/L, (i+1)*N/L).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifndef PCM_MIXSETS
#define PCM_MIXSETS 1280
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
    inline int pp(int pr, int cx, int st) {
        int s = st + 2048;  // 1..4095
        int lo = s >> 7, w = s & 127;
        size_t b = (size_t)cx * 33 + lo;
        idx = (int)(b + (w >> 6));
        return (int)(((U32)t[b] * (128 - w) + (U32)t[b + 1] * w) >> 11);
        (void)pr;
    }
    inline void update(int y, int rate) {
        int g = (y << 16) + (y << rate) - y - y;
        t[idx] = (U16)(t[idx] + ((g - (int)t[idx]) >> rate));
    }
};

// ------------------------------------------------------------------ model
struct Params {
    int hbits = 22;    // log2 buckets in the shared hashed table (16 B each)
    int mbits = 22;    // log2 match index entries
};

// 8-wide mixer kernels: x int32 (stretch units), w int32 (1.0 = 65536).
static inline int dot8(const int *x, const int *w) {
#if defined(__ARM_NEON)
    int32x4_t x0 = vld1q_s32(x), x1 = vld1q_s32(x + 4);
    int32x4_t w0 = vld1q_s32(w), w1 = vld1q_s32(w + 4);
    int64x2_t a = vmull_s32(vget_low_s32(x0), vget_low_s32(w0));
    a = vmlal_high_s32(a, x0, w0);
    a = vmlal_s32(a, vget_low_s32(x1), vget_low_s32(w1));
    a = vmlal_high_s32(a, x1, w1);
    return (int)(vaddvq_s64(a) >> 16);
#else
    int64_t s = 0;
    for (int i = 0; i < 8; ++i) s += (int64_t)x[i] * w[i];
    return (int)(s >> 16);
#endif
}
static inline void train8(const int *x, int *w, int err) {
#if defined(__ARM_NEON)
    int32x4_t x0 = vld1q_s32(x), x1 = vld1q_s32(x + 4);
    int32x4_t w0 = vld1q_s32(w), w1 = vld1q_s32(w + 4);
    w0 = vaddq_s32(w0, vrshrq_n_s32(vmulq_n_s32(x0, err), 14));
    w1 = vaddq_s32(w1, vrshrq_n_s32(vmulq_n_s32(x1, err), 14));
    vst1q_s32(w, w0); vst1q_s32(w + 4, w1);
#else
    for (int i = 0; i < 8; ++i) w[i] += (x[i] * err + (1 << 13)) >> 14;
#endif
}

class Model {
public:
    enum { NH = 4 };              // hashed contexts: o3 o4 o6 word
    enum { NC = 2 + NH };         // bit-history contexts: o1 o2 + hashed
    enum { NI = 8 };              // NC + match + bias
    explicit Model(U8 *buf, const Params &prm)
        : buf_(buf), hbits_(prm.hbits), mbits_(prm.mbits),
          ht_(((size_t)16 << prm.hbits) + 64), t2_((size_t)65536 * 17 * 16 + 64),
          t1_((size_t)256 * 17 * 16 + 64), mht_((size_t)1 << prm.mbits, 0),
          w_((size_t)PCM_MIXSETS * NI), a1_(256), a2_(65536) {
        const Tabs &T = tabs();
        dt_ = T.dt;
        htb_ = align64(ht_.data());
        t2b_ = align64(t2_.data());
        t1b_ = align64(t1_.data());
        for (int i = 0; i < NC; ++i) sm_[i].init_states();
        smm_.init_half();
        for (size_t c = 0; c < (size_t)PCM_MIXSETS; ++c)
            for (int i = 0; i < NI; ++i) w_[c * NI + i] = i < NI - 1 ? (1 << 16) / 3 : 0;
        byte_update_contexts();
        set_slots_nibble0();
        predict();
    }

    inline int p() const { return pr_; }

    inline void update(int y) {
        const Tabs &T = tabs();
        for (int i = 0; i < NC; ++i) {
            *cp_[i] = T.nex[*cp_[i]][y];
            sm_[i].update(y, 1023, dt_);
        }
        if (mlen_ > 0) smm_.update(y, 1023, dt_);
        train8(x_, &w_[(size_t)ctx_ * NI], ((y << 12) - pm_) * PCM_LR);
        a1_.update(y, 7);
        a2_.update(y, 7);

        c0_ = (c0_ << 1) | (U32)y;
        ++bitpos_;
        if (mlen_ > 0) {
            if ((int)((mexp_ >> (8 - bitpos_)) & 1) != y) mlen_ = 0;
        }
        if (bitpos_ == 8) {
            U8 c = (U8)c0_;
            buf_[pos_++] = c;
            c8_ = (c8_ << 8) | (c4_ >> 24);
            c4_ = (c4_ << 8) | c;
            c0_ = 1; bitpos_ = 0;
            byte_update_contexts();
            set_slots_nibble0();
        } else if (bitpos_ == 4) {
            set_slots_nibble1();
        } else {
            int k = bitpos_ & 3;
            U32 node = (bitpos_ < 4) ? c0_ : ((1u << k) | (c0_ & ((1u << k) - 1)));
            for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + node;
        }
        predict();
    }

private:
    static U8 *align64(U8 *p) { return (U8 *)(((uintptr_t)p + 63) & ~(uintptr_t)63); }

    inline U8 *find(U32 h) {
        const Tabs &T = tabs();
        U32 idx = h >> (32 - hbits_);
        U8 chk = (U8)(h & 255);
        U8 *b0 = htb_ + (size_t)idx * 16;
        if (b0[0] == chk) return b0;
        U8 *b1 = htb_ + (size_t)(idx ^ 1) * 16;
        if (b1[0] == chk) return b1;
        U8 *b2 = htb_ + (size_t)(idx ^ 2) * 16;
        if (b2[0] == chk) return b2;
        U8 *r = b0;
        int pr = T.pri[b0[1]];
        int p1 = T.pri[b1[1]], p2 = T.pri[b2[1]];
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
        h_[0] = hc(c4_ & 0xffffff, 3);
        h_[1] = hc(c4_, 4);
        h_[2] = hc(c4_, (c8_ & 0xffff) | 0x60000);
        h_[3] = hc(w0_, w0_ ? 9 : (0x100 | c));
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
        mexp_ = mlen_ > 0 ? (U32)buf_[mptr_] | 0x100 : 0;
    }

    void set_slots_nibble0() {
        slot_[0] = b1_; slot_[1] = b2_;
        for (int i = 0; i < NH; ++i) slot_[2 + i] = find(h_[i]);
        for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + 1;
    }
    void set_slots_nibble1() {
        U32 nib = c0_ & 15;
        U32 hh[NH];
        for (int i = 0; i < NH; ++i) { hh[i] = hc(h_[i], nib + 16); prefetch_h(hh[i]); }
        slot_[0] = b1_ + 16 * (1 + nib); slot_[1] = b2_ + 16 * (1 + nib);
        for (int i = 0; i < NH; ++i) slot_[2 + i] = find(hh[i]);
        for (int i = 0; i < NC; ++i) cp_[i] = slot_[i] + 1;
    }

    inline void predict() {
        const Tabs &T = tabs();
        for (int i = 0; i < NC; ++i) x_[i] = T.st[sm_[i].p(*cp_[i])];
        int mq = 0;
        if (mlen_ > 0) {
            int eb = (mexp_ >> (7 - bitpos_)) & 1;
            int q = mlen_ < 16 ? (int)mlen_ : 16 + std::min(15, (int)(mlen_ - 16) >> 2);
            x_[NC] = T.st[smm_.p(q * 2 + eb)];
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
        int s = dot8(x_, &w_[(size_t)ctx_ * NI]);
        s = std::max(-2047, std::min(2047, s));
        pm_ = T.sq[s + 2048];
        U32 c1 = c4_ & 255;
        int p1 = a1_.pp(pm_, (int)c0_, s);
        int p2 = a2_.pp(pm_, (int)((c0_ | (c1 << 8)) & 0xffff), s);
        int pr = (pm_ * 2 + p1 * 3 + p2 * 3 + 4) >> 3;
        pr_ = std::max(1, std::min(4095, pr));
    }

    U8 *buf_;
    U32 pos_ = 0;
    int hbits_, mbits_;
    std::vector<U8> ht_, t2_, t1_;
    std::vector<U32> mht_;
    U8 *htb_, *t2b_, *t1b_;
    U8 *b1_ = nullptr, *b2_ = nullptr;
    U8 *slot_[NC];
    U8 *cp_[NC];
    U32 h_[NH];
    StateMap<256> sm_[NC];
    StateMap<64> smm_;
    std::vector<int> w_;
    APM a1_, a2_;
    const int *dt_;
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

inline void compress_lane(const U8 *in, size_t n, std::vector<U8> &out, const Params &prm) {
    std::vector<U8> hist(n + 8);
    auto m = std::make_unique<Model>(hist.data(), prm);
    Encoder enc(out);
    for (size_t i = 0; i < n; ++i) {
        U32 c = in[i];
        for (int j = 7; j >= 0; --j) {
            int y = (c >> j) & 1;
            enc.code(y, m->p());
            m->update(y);
        }
    }
    enc.flush();
}

inline void decompress_lane(const U8 *src, size_t slen, U8 *out, size_t n, const Params &prm) {
    std::vector<U8> hist(n + 8);
    auto m = std::make_unique<Model>(hist.data(), prm);
    Decoder dec(src, src + slen);
    for (size_t i = 0; i < n; ++i) {
        for (int j = 0; j < 8; ++j) m->update(dec.code(m->p()));
        out[i] = hist[i];
    }
}

static inline void put64(std::vector<U8> &o, U64 v) { for (int i = 0; i < 8; ++i) o.push_back((U8)(v >> (8 * i))); }
static inline U64 get64(const U8 *p) { U64 v = 0; for (int i = 0; i < 8; ++i) v |= (U64)p[i] << (8 * i); return v; }

inline int auto_hbits(size_t lane_bytes) {
    int b = 18;
    while (b < 24 && ((size_t)1 << b) < lane_bytes / 2) ++b;
    return b;
}

inline std::vector<U8> compress(const U8 *in, size_t n, int lanes, int hbits = 0) {
    std::vector<U8> out;
    out.insert(out.end(), {'P', 'C', 'M', '1', 1});
    if (lanes < 1) lanes = 1;
    if (lanes > 64) lanes = 64;
    if ((size_t)lanes > n / 65536 + 1) lanes = (int)(n / 65536 + 1);
    if (n == 0) lanes = 0;
    Params prm;
    if (hbits <= 0) hbits = auto_hbits(lanes ? n / lanes : 0);
    prm.hbits = hbits;
    prm.mbits = std::min(22, std::max(16, hbits));
    out.push_back((U8)lanes);
    out.push_back((U8)prm.hbits);
    out.push_back((U8)prm.mbits);
    put64(out, n);
    if (lanes == 0) return out;
    std::vector<std::vector<U8>> parts(lanes);
    std::vector<std::thread> th;
    for (int i = 0; i < lanes; ++i) {
        size_t a = n * i / lanes, b = n * (i + 1) / lanes;
        parts[i].reserve((b - a) / 3 + 64);
        th.emplace_back([&, i, a, b] { compress_lane(in + a, b - a, parts[i], prm); });
    }
    for (auto &t : th) t.join();
    for (int i = 0; i < lanes; ++i) put64(out, parts[i].size());
    for (int i = 0; i < lanes; ++i) out.insert(out.end(), parts[i].begin(), parts[i].end());
    return out;
}

inline std::vector<U8> decompress(const U8 *src, size_t slen) {
    if (slen < 16 || std::memcmp(src, "PCM1", 4) != 0 || src[4] != 1) throw std::runtime_error("pcm: bad header");
    int lanes = src[5];
    Params prm;
    prm.hbits = src[6];
    prm.mbits = src[7];
    U64 n = get64(src + 8);
    std::vector<U8> out(n);
    if (lanes == 0) return out;
    if (slen < 16 + 8 * (size_t)lanes) throw std::runtime_error("pcm: truncated");
    std::vector<U64> len(lanes), off(lanes);
    U64 o = 16 + 8 * (U64)lanes;
    for (int i = 0; i < lanes; ++i) { len[i] = get64(src + 16 + 8 * i); off[i] = o; o += len[i]; }
    if (o > slen) throw std::runtime_error("pcm: truncated");
    std::vector<std::thread> th;
    for (int i = 0; i < lanes; ++i) {
        size_t a = n * i / lanes, b = n * (i + 1) / lanes;
        th.emplace_back([&, i, a, b] { decompress_lane(src + off[i], len[i], out.data() + a, b - a, prm); });
    }
    for (auto &t : th) t.join();
    return out;
}

}  // namespace pipr_pcm
