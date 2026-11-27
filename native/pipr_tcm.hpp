// pipr TCM: record-class context-mixing text model for --mode max.
// Self-contained, zero-prior, deterministic integer model. Learns only from the input.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#ifndef PPMD_TRIE_INITIAL_BUDGET_MB
#define PPMD_TRIE_INITIAL_BUDGET_MB 256
#endif
#ifndef PPMD_TRIE_ENABLE_HIGH
#define PPMD_TRIE_ENABLE_HIGH 0
#endif
#include "ppmd_trie.hpp"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define TCM_NEON 1
#else
#define TCM_NEON 0
#endif

#ifndef PIPR_USE_ACCELERATE
#define PIPR_USE_ACCELERATE 0
#endif
#ifndef TCM_FAST_MATH
#define TCM_FAST_MATH 0
#endif
#if PIPR_USE_ACCELERATE && defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define TCM_ACCELERATE 1
#else
#define TCM_ACCELERATE 0
#endif

namespace pipr_tcm {

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------
struct Tabs {
    int16_t stretch[4096];     // p12 -> logit * 256, clamped to +-2047
    uint16_t squash12[4096];   // (d + 2048) -> p12 in [1, 4095]
    uint16_t squash16[65536];  // (dd + 32768), dd = logit * 2048 -> p16 in [1, 65535]
    uint32_t recip[1024];      // 65536 / (n + 1.5)
    Tabs() {
        for (int i = 0; i < 4096; ++i) {
            double d = (i - 2048) / 256.0;
            int v = (int)std::lround(4096.0 / (1.0 + std::exp(-d)));
            squash12[i] = (uint16_t)std::clamp(v, 1, 4095);
        }
        for (int i = 0; i < 4096; ++i) {
            double p = (i + 0.5) / 4096.0;
            int v = (int)std::lround(std::log(p / (1.0 - p)) * 256.0);
            stretch[i] = (int16_t)std::clamp(v, -2047, 2047);
        }
        for (int i = 0; i < 65536; ++i) {
            double d = (i - 32768) / 2048.0;
            int v = (int)std::lround(65536.0 / (1.0 + std::exp(-d)));
            squash16[i] = (uint16_t)std::clamp(v, 1, 65535);
        }
        for (int i = 0; i < 1024; ++i) recip[i] = (uint32_t)(65536.0 / (i + 1.5));
    }
};
inline const Tabs &T() {
    static const Tabs t;
    return t;
}
inline int squash(int d) {
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    return T().squash12[d + 2048];
}
inline int stretch(int p) { return T().stretch[p]; }

static inline uint64_t hmix(uint64_t x) {
    x ^= x >> 31;
    x *= 0x7fb5d329728ea185ULL;
    x ^= x >> 27;
    x *= 0x81dadef4bc2dd44dULL;
    x ^= x >> 33;
    return x;
}
static inline uint64_t hcomb(uint64_t a, uint64_t b) { return hmix(a * 0x9E3779B97F4A7C15ULL + b + 0x632BE59BD9B4E019ULL); }
static inline uint64_t H(uint64_t tag, uint64_t a) { return hcomb(tag, a); }
static inline uint64_t H(uint64_t tag, uint64_t a, uint64_t b) { return hcomb(hcomb(tag, a), b); }
static inline uint64_t H(uint64_t tag, uint64_t a, uint64_t b, uint64_t c) { return hcomb(hcomb(hcomb(tag, a), b), c); }
static inline uint64_t H(uint64_t tag, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    return hcomb(hcomb(hcomb(hcomb(tag, a), b), c), d);
}

// ---------------------------------------------------------------------------
// Bit-history state machine (same algorithmic generator family as the fusion
// engine; extended with the (n0, n1) counts of every state).
// ---------------------------------------------------------------------------
struct StateTable {
    uint8_t next[256][2];
    uint8_t n0[256], n1[256];
    uint16_t init_p12[256];
    uint8_t prio[256];
    StateTable() { build({42, 41, 13, 6, 5}, 6); }
    void build(const std::array<int, 5> &bounds, int discount_div) {
        constexpr int N = 96;
        static uint8_t t[N][N][2];
        std::memset(t, 0, sizeof(t));
        int ilogt[N] = {};
        uint32_t lx = 14155776;
        ilogt[1] = (int)(lx >> 24);
        for (int i = 2; i < N; ++i) {
            lx += 774541002u / (uint32_t)(i * 2 - 1);
            ilogt[i] = (int)(lx >> 24);
        }
        auto num_states = [&](int x, int y, auto &&self) -> int {
            if (x < y) return self(y, x, self);
            if (x < 0 || y < 0 || x >= N || y >= (int)bounds.size() || x >= bounds[y]) return 0;
            if (x + y <= 4) {
                int r = 1;
                for (int i = x + 1; i <= x + y; ++i) r *= i;
                for (int i = 2; i <= y; ++i) r /= i;
                return r;
            }
            return 1 + ((y > 0 && x + y < 16) ? 1 : 0);
        };
        auto discount = [&](int x) -> int {
            if (x <= 2) return x;
            int q = ilogt[std::min(x, N - 1)] / std::max(1, discount_div) - 1;
            return std::max(1, q);
        };
        int state = 0;
        for (int i = 0; i < 256; ++i)
            for (int y = 0; y <= i; ++y) {
                int x = i - y;
                int n = num_states(x, y, num_states);
                if (n) {
                    t[x][y][0] = (uint8_t)state;
                    t[x][y][1] = (uint8_t)n;
                    state += n;
                }
            }
        auto next_counts = [&](int x, int y, int bit, auto &&self) -> std::pair<int, int> {
            if (x < y) {
                auto r = self(y, x, 1 - bit, self);
                return {r.second, r.first};
            }
            if (bit) {
                ++y;
                x = discount(x);
            } else {
                ++x;
                y = discount(y);
            }
            while (x >= 0 && y >= 0 && x < N && y < N && !t[x][y][1]) {
                if (y < 2) --x;
                else {
                    x = (x * (y - 1) + (y / 2)) / y;
                    --y;
                }
            }
            if (x < 0 || y < 0 || x >= N || y >= N || !t[x][y][1]) return {0, 0};
            return {x, y};
        };
        state = 0;
        for (int i = 0; i < N && state < 256; ++i)
            for (int y = 0; y <= i && state < 256; ++y) {
                int x = i - y;
                for (int k = 0; k < t[x][y][1] && state < 256; ++k) {
                    int ns0 = 0, ns1 = 0;
                    if (state < 15) {
                        ns0 = t[x + 1][y][0] + state - t[x][y][0];
                        ns1 = t[x][y + 1][0] + state - t[x][y][0];
                        if (x > 0) ns1 += t[x - 1][y + 1][1];
                    } else if (t[x][y][1]) {
                        auto c0 = next_counts(x, y, 0, next_counts);
                        auto c1 = next_counts(x, y, 1, next_counts);
                        ns0 = t[c0.first][c0.second][0];
                        ns1 = t[c1.first][c1.second][0] + (t[c1.first][c1.second][1] > 1 ? 1 : 0);
                    }
                    next[state][0] = (uint8_t)ns0;
                    next[state][1] = (uint8_t)ns1;
                    n0[state] = (uint8_t)x;
                    n1[state] = (uint8_t)y;
                    double p = (y + 0.5) / (x + y + 1.0);
                    init_p12[state] = (uint16_t)std::clamp((int)std::lround(p * 4096.0), 1, 4095);
                    prio[state] = (uint8_t)std::min(255, x + y);
                    ++state;
                }
            }
        for (; state < 256; ++state) {
            next[state][0] = next[state][1] = (uint8_t)state;
            n0[state] = n1[state] = 0;
            init_p12[state] = 2048;
            prio[state] = 0;
        }
        // state 0 is the empty history
        n0[0] = n1[0] = 0;
    }
};
inline const StateTable &ST() {
    static const StateTable s;
    return s;
}

// ---------------------------------------------------------------------------
// Adaptive probability maps
// ---------------------------------------------------------------------------
// 22-bit probability + 10-bit count, rate 1/(n+1.5) until `limit`.
class StateMap {
public:
    StateMap() = default;
    void init(size_t n, int limit, bool from_states) {
        t_.assign(n, 0);
        limit_ = limit;
        for (size_t i = 0; i < n; ++i) {
            uint32_t p12 = from_states ? ST().init_p12[i & 255] : 2048u;
            t_[i] = p12 << 20;
        }
    }
    inline int p(size_t cx) {
        idx_ = cx;
        return (int)(t_[cx] >> 20);
    }
    inline void update(int y) {
        uint32_t v = t_[idx_];
        uint32_t n = v & 1023u;
        int64_t pr = v >> 10;
        if ((int)n < limit_) ++n;
        int64_t target = y ? ((1 << 22) - 1) : 0;
        pr += ((target - pr) * (int64_t)T().recip[n]) >> 16;
        t_[idx_] = ((uint32_t)pr << 10) | n;
    }
private:
    std::vector<uint32_t> t_;
    size_t idx_ = 0;
    int limit_ = 255;
};

// Two-rate direct probability (16-bit) used for small dense contexts.
struct DualRate {
    std::vector<uint32_t> t;  // hi 16: slow, lo 16: fast
    size_t idx = 0;
    int rs = 7, rf = 4;
    void init(size_t n, int slow, int fast) {
        t.assign(n, (32768u << 16) | 32768u);
        rs = slow;
        rf = fast;
    }
    inline void p(size_t cx, int &ps, int &pf) {
        idx = cx;
        uint32_t v = t[cx];
        ps = (int)(v >> 20);
        pf = (int)((v & 0xffff) >> 4);
        if (ps < 1) ps = 1;
        if (pf < 1) pf = 1;
    }
    inline void update(int y) {
        uint32_t v = t[idx];
        int s = (int)(v >> 16), f = (int)(v & 0xffff);
        int tg = y ? 65535 : 0;
        s += (tg - s) >> rs;
        f += (tg - f) >> rf;
        t[idx] = ((uint32_t)s << 16) | (uint32_t)f;
    }
};

// Interpolating APM / SSE stage over stretch(p) buckets (33 per context).
class APM {
public:
    void init(size_t n, int rate) {
        t_.resize(n * 33);
        rate_ = rate;
        for (size_t i = 0; i < n; ++i)
            for (int j = 0; j < 33; ++j) {
                int v = squash((j - 16) * 128) * 16;
                t_[i * 33 + j] = (uint16_t)std::clamp(v, 16, 65535 - 16);
            }
    }
    // pr: 12-bit input probability; returns 16-bit refined probability.
    inline int p(int st, size_t cx) {
        // st in [-2047, 2047]
        int s = st + 2048;  // 1..4095
        int lo = s >> 7;    // 0..31
        int w = s & 127;
        idx_ = cx * 33 + lo;
        w_ = w;
        return ((int)t_[idx_] * (128 - w) + (int)t_[idx_ + 1] * w) >> 7;
    }
    inline void update(int y) {
        int g = (y << 16) + (y << rate_) - y - y;
        t_[idx_] = (uint16_t)(t_[idx_] + ((g - (int)t_[idx_]) >> rate_) * (128 - w_) / 128);
        t_[idx_ + 1] = (uint16_t)(t_[idx_ + 1] + ((g - (int)t_[idx_ + 1]) >> rate_) * w_ / 128);
    }
private:
    std::vector<uint16_t> t_;
    size_t idx_ = 0;
    int w_ = 0;
    int rate_ = 7;
};


// Count-adaptive interpolating APM: 22-bit probability + 10-bit count per
// bucket, rate 1/(n+1.5) until `limit`.  Input is a fine logit (1/256 units).
class APM2 {
public:
    void init(size_t n, int limit) {
        t_.resize(n * 33);
        limit_ = limit;
        for (size_t i = 0; i < n; ++i)
            for (int j = 0; j < 33; ++j) {
                const double d = (j - 16) * 128 / 256.0;
                const uint32_t p22 = (uint32_t)std::clamp(4194304.0 / (1.0 + std::exp(-d)), 64.0, 4194240.0);
                t_[i * 33 + j] = p22 << 10;
            }
    }
    inline int p(int st, size_t cx) {
        st = std::clamp(st, -2047, 2047);
        const int s = st + 2048;
        const int lo = s >> 7;
        w_ = s & 127;
        idx_ = cx * 33 + lo;
        const int64_t a = t_[idx_] >> 10, b = t_[idx_ + 1] >> 10;
        return (int)((a * (128 - w_) + b * w_) >> 13);  // 16-bit
    }
    inline void update(int y) {
        upd(idx_, y, 128 - w_);
        upd(idx_ + 1, y, w_);
    }
private:
    inline void upd(size_t i, int y, int wt) {
        uint32_t v = t_[i];
        uint32_t n = v & 1023u;
        int64_t pr = v >> 10;
        const int64_t target = y ? ((1 << 22) - 1) : 0;
        pr += (((target - pr) * (int64_t)T().recip[n]) >> 16) * wt >> 7;
        if ((int)n < limit_ && wt >= 64) ++n;
        t_[i] = ((uint32_t)pr << 10) | n;
    }
    std::vector<uint32_t> t_;
    size_t idx_ = 0;
    int w_ = 0;
    int limit_ = 1023;
};

// High-precision count calibrator (final stage): 4096 cells per context keyed
// by the input probability; each cell starts with `prior` virtual observations
// agreeing with its input and then counts real outcomes.
class CountCal {
public:
    void init(size_t nctx, uint32_t prior) {
        n_.resize(nctx * 4096);
        n1_.resize(nctx * 4096);
        for (size_t c = 0; c < nctx; ++c)
            for (int i = 0; i < 4096; ++i) {
                n_[c * 4096 + i] = prior;
                n1_[c * 4096 + i] = (uint32_t)(((uint64_t)prior * (2 * i + 1)) / 8192);
            }
    }
    inline int p(int p16, size_t cx) {
        idx_ = cx * 4096 + (size_t)(std::clamp(p16, 0, 65535) >> 4);
        const uint64_t n = n_[idx_], n1 = n1_[idx_];
        int r = (int)((n1 * 65536 + n / 2) / n);
        return std::clamp(r, 1, 65535);
    }
    inline void update(int y) {
        n_[idx_] += 1;
        n1_[idx_] += (uint32_t)y;
        if (n_[idx_] >= (1u << 30)) {
            n_[idx_] >>= 1;
            n1_[idx_] >>= 1;
        }
    }
private:
    std::vector<uint32_t> n_, n1_;
    size_t idx_ = 0;
};
// ---------------------------------------------------------------------------
// Hashed context map with bit histories, run statistics and a 3-byte history.
// 64-byte buckets of seven 7-byte slots + 16-bit checksums.  Lookups happen at
// bit 0 (slot0: bits 0-1 + byte history), bit 2 (bits 2-4) and bit 5 (5-7).
// ---------------------------------------------------------------------------
struct alignas(64) CMBucket {
    uint16_t chk[7];
    uint8_t slot[7][7];
    uint8_t pad;
};
static_assert(sizeof(CMBucket) == 64, "bucket must be one cache line");

class ContextMap {
public:
    static constexpr int INPUTS = 6;
    void init(int log2_buckets, int nctx, int sm_lim = 1023, int run_lim = 1023, int bh_lim = 1023, int ishift = 0) {
        ishift_ = ishift;
        nb_ = (size_t)1 << log2_buckets;
        mask_ = nb_ - 1;
        tab_.reset(new CMBucket[nb_]);
        std::memset(tab_.get(), 0, nb_ * sizeof(CMBucket));
        n_ = nctx;
        ctx_.assign(nctx, Ctx{});
        sm_.init((size_t)nctx * 256, sm_lim, true);
        run_.init((size_t)nctx * 4096, run_lim, false);
        bh_.init((size_t)nctx * 2048, bh_lim, false);
        bh2_.init((size_t)nctx * 4096, bh_lim, false);
        smi_.assign(nctx, 0);
        runi_.assign(nctx, -1);
        bhi_.assign(nctx, -1);
        bh2i_.assign(nctx, -1);
        sms_.resize(nctx);
        for (auto &s : sms_) s = &sm_;
    }
    // Set the byte context of slot i (call at bit 0 for all i).
    inline void set(int i, uint64_t h) {
        Ctx &c = ctx_[i];
        c.active = true;
        c.bidx = (uint32_t)(h >> 20) & (uint32_t)mask_;
        c.chk = (uint16_t)((h >> 4) & 0xffff) | 1;
        __builtin_prefetch(&tab_[c.bidx]);
    }
    inline void skip(int i) { ctx_[i].active = false; }
    // after all set(): resolve slot0 lookups
    inline void begin_byte() {
        for (int i = 0; i < n_; ++i) {
            Ctx &c = ctx_[i];
            if (!c.active) continue;
            c.s0 = find(tab_[c.bidx], c.chk);
            c.cur = c.s0;
        }
    }
    inline void prefetch_slot(int bpos, int c0) {
        (void)bpos;
        for (int i = 0; i < n_; ++i) {
            Ctx &c = ctx_[i];
            if (!c.active) continue;
            __builtin_prefetch(&tab_[(c.bidx + (uint32_t)c0) & mask_]);
        }
    }
    // add mixer inputs for current bit
    template <class Mx>
    inline void mix(Mx &m, int bpos, int c0, int &order_out) {
        int order = 0;
        const StateTable &st = ST();
        for (int i = 0; i < n_; ++i) {
            Ctx &c = ctx_[i];
            if (!c.active) {
                for (int k = 0; k < INPUTS; ++k) m.add((0) >> ishift_);
                smi_[i] = -1;
                runi_[i] = -1;
                bhi_[i] = -1;
                bh2i_[i] = -1;
                continue;
            }
            uint8_t *sp = c.cur + state_loc(bpos, c0);
            c.sp = sp;
            const int s = *sp;
            const uint8_t *s0 = c.s0;
            const int run = s0[3];
            // run / last-byte prediction
            int runin = 0;
            runi_[i] = -1;
            if (run) {
                const int b1 = s0[4];
                if (((b1 + 256) >> (8 - bpos)) == c0) {
                    const int bit = (b1 >> (7 - bpos)) & 1;
                    const int unc = s0[5] != b1;
                    const int bp = bpos == 0 ? 0 : (bpos == 1 ? 1 : (bpos < 5 ? 2 : 3));
                    const size_t ri = (size_t)i * 4096 + ((size_t)std::min(run, 255) << 4 | bp << 2 | unc << 1 | bit);
                    runi_[i] = (int64_t)ri;
                    int pr = run_.p(ri);
                    runin = stretch(pr) >> (1 + unc);
                } else if (s0[5] != b1 && ((s0[5] + 256) >> (8 - bpos)) == c0) {
                    const int b2 = s0[5];
                    const int bit = (b2 >> (7 - bpos)) & 1;
                    const size_t ri = (size_t)i * 4096 + 4000 + (size_t)(bit | (s ? 2 : 0));
                    runi_[i] = (int64_t)ri;
                    int pr = run_.p(ri);
                    runin = stretch(pr) >> 2;
                }
            }
            m.add((runin) >> ishift_);
            if (s == 0) {
                m.add((0) >> ishift_);
                m.add((0) >> ishift_);
                m.add((0) >> ishift_);
                m.add((0) >> ishift_);
                smi_[i] = -1;
            } else {
                const size_t si = (size_t)i * 256 + s;
                smi_[i] = (int64_t)si;
                const int p1 = sm_.p(si);
                const int stv = stretch(p1);
                const int n0 = st.n0[s], n1 = st.n1[s];
                const int young = (n0 + n1) <= 1;
                m.add((stv >> young) >> ishift_);
                m.add(((p1 - 2048) >> 2) >> ishift_);
                m.add(((n0 == 0 || n1 == 0) ? stv : 0) >> ishift_);
                const int p0 = 4096 - p1;
                m.add((((n0 == 0 ? p1 : 0) - (n1 == 0 ? p0 : 0)) >> 3) >> ishift_);
                ++order;
            }
            // byte history (last 3 distinct bytes) predicted-bit pattern
            {
                int bhs = 0;
                if (run) {
                    const int b1 = s0[4], b2 = s0[5], b3 = s0[6];
                    const int m1 = ((b1 + 256) >> (8 - bpos)) == c0;
                    const int m2 = ((b2 + 256) >> (8 - bpos)) == c0;
                    const int m3 = ((b3 + 256) >> (8 - bpos)) == c0;
                    const int e1 = (b1 >> (7 - bpos)) & 1, e2 = (b2 >> (7 - bpos)) & 1, e3 = (b3 >> (7 - bpos)) & 1;
                    bhs = 1 | (m1 << 1) | (e1 << 2) | (m2 << 3) | (e2 << 4) | (m3 << 5) | (e3 << 6);
                }
                const size_t bi = (size_t)i * 2048 + ((size_t)bhs << 3 | bpos);
                bhi_[i] = (int64_t)bi;
                m.add((stretch(bh_.p(bi)) >> 2) >> ishift_);
                const int grp = std::min<int>(st.n0[s], 3) * 4 + std::min<int>(st.n1[s], 3);
                (void)grp;
            }
        }
        order_out = order;
    }
    inline void update(int y, int bpos_next, int c0_next) {
        // bpos_next / c0_next: bit position and partial byte after this bit.
        const StateTable &st = ST();
        for (int i = 0; i < n_; ++i) {
            Ctx &c = ctx_[i];
            if (!c.active) continue;
            if (smi_[i] >= 0) {
                sm_.p((size_t)smi_[i]);
                sm_.update(y);
            }
            if (runi_[i] >= 0) {
                run_.p((size_t)runi_[i]);
                run_.update(y);
            }
            if (bhi_[i] >= 0) {
                bh_.p((size_t)bhi_[i]);
                bh_.update(y);
            }
            *c.sp = st.next[*c.sp][y];
            if (bpos_next == 2 || bpos_next == 5) {
                c.cur = find(tab_[(c.bidx + (uint32_t)c0_next) & mask_], c.chk);
            }
        }
    }
    // byte finished: update byte history
    inline void end_byte(int byte) {
        for (int i = 0; i < n_; ++i) {
            Ctx &c = ctx_[i];
            if (!c.active) continue;
            uint8_t *s0 = c.s0;
            if (s0[3] == 0) {
                s0[3] = 1;
                s0[4] = s0[5] = s0[6] = (uint8_t)byte;
            } else if (s0[4] == byte) {
                if (s0[3] < 255) ++s0[3];
            } else {
                s0[6] = s0[5];
                s0[5] = s0[4];
                s0[4] = (uint8_t)byte;
                s0[3] = 1;
            }
        }
    }
    int n() const { return n_; }

private:
    struct Ctx {
        bool active = false;
        uint32_t bidx = 0;
        uint16_t chk = 0;
        uint8_t *s0 = nullptr;
        uint8_t *cur = nullptr;
        uint8_t *sp = nullptr;
    };
    static inline int state_loc(int bpos, int c0) {
        switch (bpos) {
            case 0: return 0;
            case 1: return 1 + (c0 & 1);
            case 2: return 0;
            case 3: return 1 + (c0 & 1);
            case 4: return 3 + (c0 & 3);
            case 5: return 0;
            case 6: return 1 + (c0 & 1);
            default: return 3 + (c0 & 3);
        }
    }
    inline uint8_t *find(CMBucket &b, uint16_t chk) {
        for (int i = 0; i < 7; ++i)
            if (b.chk[i] == chk) return b.slot[i];
        int vi = 0, vp = 1 << 20;
        for (int i = 0; i < 7; ++i) {
            if (b.chk[i] == 0) {
                vi = i;
                break;
            }
            int pr = ST().prio[b.slot[i][0]];
            if (pr < vp) {
                vp = pr;
                vi = i;
            }
        }
        b.chk[vi] = chk;
        std::memset(b.slot[vi], 0, 7);
        return b.slot[vi];
    }
    size_t nb_ = 0, mask_ = 0;
    std::unique_ptr<CMBucket[]> tab_;
    int n_ = 0;
    std::vector<Ctx> ctx_;
    StateMap sm_, run_, bh_, bh2_;
    std::vector<int64_t> smi_, runi_, bhi_, bh2i_;
    std::vector<StateMap *> sms_;
    int ishift_ = 0;
};

// ---------------------------------------------------------------------------
// Two-layer gated linear mixer.  Layer 1: S weight sets, each selected by its
// own small context.  Layer 2 mixes the S outputs with one selected row.
// Integer: inputs int16 (stretch units), weights int32 with 16 fraction bits.
// ---------------------------------------------------------------------------
class Mixer {
public:
    void init(int ninputs, const std::vector<int> &set_sizes, int l2_rows, int lr1, int lr2) {
        n_ = ninputs;
        np_ = (ninputs + 7) & ~7;
        x_.assign(np_, 0);
        S_ = (int)set_sizes.size();
        sp_ = (S_ + 1 + 7) & ~7;
        base_.resize(S_);
        size_t tot = 0;
        for (int s = 0; s < S_; ++s) {
            base_[s] = tot;
            tot += (size_t)set_sizes[s] * np_;
        }
        w_.assign(tot, 0);
        const int w0 = (int)(65536 * 0.3);
        for (int s = 0; s < S_; ++s)
            for (int r = 0; r < set_sizes[s]; ++r)
                for (int i = 0; i < n_; ++i) w_[base_[s] + (size_t)r * np_ + i] = w0 / 4;
        sel_.assign(S_, 0);
        out_.assign(sp_, 0);
        pr1_.assign(S_, 2048);
        l2rows_ = l2_rows;
        w2_.assign((size_t)l2_rows * sp_, 0);
        for (int r = 0; r < l2_rows; ++r)
            for (int s = 0; s < S_; ++s) w2_[(size_t)r * sp_ + s] = 65536 / S_;
        lr1_ = lr1;
        lr2_ = lr2;
        nadd_ = 0;
        nsel_ = 0;
    }
    inline void add(int v) { x_[nadd_++] = (int16_t)v; }
    inline void sel(int ctx) { sel_[nsel_++] = (uint32_t)ctx; }
    inline void sel2(int ctx) { sel2_ = (uint32_t)ctx; }
    int ninputs_added() const { return nadd_; }
    // returns dd = logit * 4096 (for squash16) and 12-bit p
    inline int p(int &p12) {
        for (int i = nadd_; i < np_; ++i) x_[i] = 0;
        for (int s = 0; s < S_; ++s) {
            const int32_t *w = &w_[base_[s] + (size_t)sel_[s] * np_];
            int64_t dot = dot_(x_.data(), w, np_);
            int o = (int)(dot >> 16);
            o = std::clamp(o, -2047, 2047);
            out_[s] = (int16_t)o;
            pr1_[s] = squash(o);
        }
        out_[S_] = 256;  // bias input for layer 2
        for (int s = S_ + 1; s < sp_; ++s) out_[s] = 0;
        const int32_t *w2 = &w2_[(size_t)sel2_ * sp_];
        int64_t d2 = 0;
        for (int s = 0; s <= S_; ++s) d2 += (int64_t)out_[s] * w2[s];
        // d2 >> 16 is logit*256; keep 3 extra bits (logit*2048)
        int64_t dd = d2 >> 13;
        dd = std::clamp<int64_t>(dd, -32767, 32767);
        dd_ = (int)dd;
        p2_ = T().squash16[dd_ + 32768] >> 4;
        if (p2_ < 1) p2_ = 1;
        if (p2_ > 4095) p2_ = 4095;
        p12 = p2_;
        return dd_;
    }
    inline void update(int y) {
        // layer 2
        {
            int err = ((y << 12) - p2_) * lr2_;
            int32_t *w2 = &w2_[(size_t)sel2_ * sp_];
            for (int s = 0; s <= S_; ++s) {
                int64_t nw = (int64_t)w2[s] + (((int64_t)out_[s] * err + 8192) >> 14);
                w2[s] = (int32_t)std::clamp<int64_t>(nw, -(1 << 22), (1 << 22));
            }
        }
        for (int s = 0; s < S_; ++s) {
            int err = ((y << 12) - pr1_[s]) * lr1_;
            int32_t *w = &w_[base_[s] + (size_t)sel_[s] * np_];
            train_(x_.data(), w, np_, err);
        }
        nadd_ = 0;
        nsel_ = 0;
    }
private:
    static inline int64_t dot_(const int16_t *x, const int32_t *w, int n) {
#if TCM_NEON
        int64x2_t acc0 = vdupq_n_s64(0), acc1 = vdupq_n_s64(0);
        for (int i = 0; i < n; i += 8) {
            int16x8_t xv = vld1q_s16(x + i);
            int32x4_t xl = vmovl_s16(vget_low_s16(xv));
            int32x4_t xh = vmovl_s16(vget_high_s16(xv));
            int32x4_t w0 = vld1q_s32(w + i), w1 = vld1q_s32(w + i + 4);
            acc0 = vmlal_s32(acc0, vget_low_s32(xl), vget_low_s32(w0));
            acc1 = vmlal_s32(acc1, vget_high_s32(xl), vget_high_s32(w0));
            acc0 = vmlal_s32(acc0, vget_low_s32(xh), vget_low_s32(w1));
            acc1 = vmlal_s32(acc1, vget_high_s32(xh), vget_high_s32(w1));
        }
        int64x2_t a = vaddq_s64(acc0, acc1);
        return vgetq_lane_s64(a, 0) + vgetq_lane_s64(a, 1);
#else
        int64_t s = 0;
        for (int i = 0; i < n; ++i) s += (int64_t)x[i] * w[i];
        return s;
#endif
    }
    static inline void train_(const int16_t *x, int32_t *w, int n, int err) {
#if TCM_NEON
        const int32x4_t ev = vdupq_n_s32(err);
        const int32x4_t lim = vdupq_n_s32(1 << 22), nlim = vdupq_n_s32(-(1 << 22));
        for (int i = 0; i < n; i += 8) {
            int16x8_t xv = vld1q_s16(x + i);
            int32x4_t xl = vmovl_s16(vget_low_s16(xv));
            int32x4_t xh = vmovl_s16(vget_high_s16(xv));
            int32x4_t d0 = vrshrq_n_s32(vmulq_s32(xl, ev), 14);
            int32x4_t d1 = vrshrq_n_s32(vmulq_s32(xh, ev), 14);
            int32x4_t w0 = vaddq_s32(vld1q_s32(w + i), d0);
            int32x4_t w1 = vaddq_s32(vld1q_s32(w + i + 4), d1);
            w0 = vminq_s32(vmaxq_s32(w0, nlim), lim);
            w1 = vminq_s32(vmaxq_s32(w1, nlim), lim);
            vst1q_s32(w + i, w0);
            vst1q_s32(w + i + 4, w1);
        }
#else
        for (int i = 0; i < n; ++i) {
            int32_t d = (int32_t)(((int64_t)x[i] * err + 8192) >> 14);
            int64_t nw = (int64_t)w[i] + d;
            w[i] = (int32_t)std::clamp<int64_t>(nw, -(1 << 22), 1 << 22);
        }
#endif
    }
    int n_ = 0, np_ = 0, S_ = 0, sp_ = 0, l2rows_ = 0;
    std::vector<int16_t> x_;
    std::vector<size_t> base_;
    std::vector<int32_t> w_, w2_;
    std::vector<uint32_t> sel_;
    uint32_t sel2_ = 0;
    std::vector<int16_t> out_;
    std::vector<int> pr1_;
    int p2_ = 2048, dd_ = 0;
    int lr1_ = 6, lr2_ = 2;
    int nadd_ = 0, nsel_ = 0;
};

// ---------------------------------------------------------------------------
// Three-layer gated mixer.
//   L1: S weight sets over the n model inputs, each row picked by its own
//       selector context -> S outputs o_s.
//   L2: for every set s a second row (same selector) over [o_0..o_{S-1},
//       promoted inputs, bias] -> m_s.
//   L3: one row (picked by a small final context) over [m_s, o_s - m_s,
//       promoted, bias] -> final logit with 4 extra fraction bits.
// Learning rates decay linearly from `hi` to `lo` over the first `decay_bits`.
// ---------------------------------------------------------------------------
class Mixer3 {
public:
    struct Cfg {
        int lr1_hi = 24, lr1_lo = 10;
        int lr2_hi = 12, lr2_lo = 4;
        int lr3_hi = 8, lr3_lo = 2;
        int decay_bits = 1 << 20;
        int npromote = 0;
        int l3_rows = 1;
        int err_skip = 0;    // skip L1 training when |err16| < err_skip
        int nlms_k = 0;      // >0: L1 step normalised by input energy
        int nlms_d = 1 << 20;
    };
    void init(int ninputs, const std::vector<int> &set_sizes, const Cfg &cfg) {
        cfg_ = cfg;
        n_ = ninputs;
        np_ = (ninputs + 7) & ~7;
        x_.assign(np_, 0);
        S_ = (int)set_sizes.size();
        P_ = cfg.npromote;
        n2_ = S_ + P_ + 1;
        n2p_ = (n2_ + 7) & ~7;
        n3_ = 2 * S_ + P_ + 1;
        n3p_ = (n3_ + 7) & ~7;
        base_.resize(S_);
        size_t tot = 0;
        for (int s = 0; s < S_; ++s) {
            base_[s] = tot;
            tot += (size_t)set_sizes[s];
        }
        rows_ = tot;
        w1_.assign(rows_ * np_, 0);
        for (size_t r = 0; r < rows_; ++r)
            for (int i = 0; i < n_; ++i) w1_[r * np_ + i] = 256;
        w2_.assign(rows_ * n2p_, 0);
        for (size_t r = 0; r < rows_; ++r)
            for (int i = 0; i < S_; ++i) w2_[r * n2p_ + i] = 65536 / S_;
        w3_.assign((size_t)cfg.l3_rows * n3p_, 0);
        for (int r = 0; r < cfg.l3_rows; ++r)
            for (int i = 0; i < S_; ++i) w3_[(size_t)r * n3p_ + i] = 65536 / S_;
        sel_.assign(S_, 0);
        o_.assign(S_, 0);
        po_.assign(S_, 2048);
        m_.assign(S_, 0);
        pm_.assign(S_, 2048);
        x2_.assign(n2p_, 0);
        x3_.assign(n3p_, 0);
        prom_.assign(std::max(1, P_), 0);
        nadd_ = nsel_ = nprom_ = 0;
        bits_ = 0;
    }
    inline void add(int v) { x_[nadd_++] = (int16_t)v; }
    inline void sel(int ctx) {
        sel_[nsel_] = base_[nsel_] + (uint32_t)ctx;
        ++nsel_;
    }
    inline void promote(int v) { prom_[nprom_++] = (int16_t)v; }
    inline void sel2(int ctx) { sel3_ = (uint32_t)ctx; }
    inline int p(int &p12) {
        for (int i = nadd_; i < np_; ++i) x_[i] = 0;
        if (cfg_.nlms_k) {
            int64_t e = 0;
            for (int i = 0; i < nadd_; ++i) e += (int64_t)x_[i] * x_[i];
            energy_ = e;
        }
        for (int s = 0; s < S_; ++s) {
            const int32_t *w = &w1_[(size_t)sel_[s] * np_];
            int o = (int)(dot_(x_.data(), w, np_) >> 16);
            o = std::clamp(o, -4095, 4095);
            o_[s] = o;
            po_[s] = T().squash16[o * 8 + 32768];
        }
        for (int s = 0; s < S_; ++s) x2_[s] = (int16_t)o_[s];
        for (int k = 0; k < P_; ++k) x2_[S_ + k] = prom_[k];
        x2_[S_ + P_] = 256;
        for (int i = n2_; i < n2p_; ++i) x2_[i] = 0;
        for (int s = 0; s < S_; ++s) {
            const int32_t *w = &w2_[(size_t)sel_[s] * n2p_];
            int m = (int)(dot_(x2_.data(), w, n2p_) >> 16);
            m = std::clamp(m, -4095, 4095);
            m_[s] = m;
            pm_[s] = T().squash16[m * 8 + 32768];
        }
        for (int s = 0; s < S_; ++s) {
            x3_[s] = (int16_t)m_[s];
            x3_[S_ + s] = (int16_t)std::clamp(o_[s] - m_[s], -8190, 8190);
        }
        for (int k = 0; k < P_; ++k) x3_[2 * S_ + k] = prom_[k];
        x3_[2 * S_ + P_] = 256;
        for (int i = n3_; i < n3p_; ++i) x3_[i] = 0;
        const int32_t *w3 = &w3_[(size_t)sel3_ * n3p_];
        int64_t dd = dot_(x3_.data(), w3, n3p_) >> 13;
        dd = std::clamp<int64_t>(dd, -32767, 32767);
        dd_ = (int)dd;
        p3_ = T().squash16[dd_ + 32768];
        p12 = std::clamp(p3_ >> 4, 1, 4095);
        return dd_;
    }
    inline void update(int y) {
        const int t = y << 16;
        const int r1 = rate(cfg_.lr1_hi, cfg_.lr1_lo);
        const int r2 = rate(cfg_.lr2_hi, cfg_.lr2_lo);
        const int r3 = rate(cfg_.lr3_hi, cfg_.lr3_lo);
        {
            int32_t *w = &w3_[(size_t)sel3_ * n3p_];
            train_(x3_.data(), w, n3p_, ((t - p3_) * r3) >> 4);
        }
        for (int s = 0; s < S_; ++s) {
            int32_t *w = &w2_[(size_t)sel_[s] * n2p_];
            train_(x2_.data(), w, n2p_, ((t - pm_[s]) * r2) >> 4);
        }
        int rr1 = r1;
        if (cfg_.nlms_k) {
            const int64_t q = ((int64_t)cfg_.nlms_k << 24) / (energy_ + cfg_.nlms_d);
            rr1 = (int)std::clamp<int64_t>(q, 1, 4 * r1 + 64);
        }
        for (int s = 0; s < S_; ++s) {
            const int err = t - po_[s];
            if (err > -cfg_.err_skip && err < cfg_.err_skip) continue;
            int32_t *w = &w1_[(size_t)sel_[s] * np_];
            train_(x_.data(), w, np_, (err * rr1) >> 4);
        }
        if (bits_ < cfg_.decay_bits) ++bits_;
        nadd_ = nsel_ = nprom_ = 0;
    }
    int ninputs_added() const { return nadd_; }

private:
    inline int rate(int hi, int lo) const {
        return lo + (int)(((int64_t)(hi - lo) * (cfg_.decay_bits - bits_)) / cfg_.decay_bits);
    }
    static inline int64_t dot_(const int16_t *x, const int32_t *w, int n) {
#if TCM_NEON
        int64x2_t acc0 = vdupq_n_s64(0), acc1 = vdupq_n_s64(0);
        for (int i = 0; i < n; i += 8) {
            int16x8_t xv = vld1q_s16(x + i);
            int32x4_t xl = vmovl_s16(vget_low_s16(xv));
            int32x4_t xh = vmovl_s16(vget_high_s16(xv));
            int32x4_t w0 = vld1q_s32(w + i), w1 = vld1q_s32(w + i + 4);
            acc0 = vmlal_s32(acc0, vget_low_s32(xl), vget_low_s32(w0));
            acc1 = vmlal_s32(acc1, vget_high_s32(xl), vget_high_s32(w0));
            acc0 = vmlal_s32(acc0, vget_low_s32(xh), vget_low_s32(w1));
            acc1 = vmlal_s32(acc1, vget_high_s32(xh), vget_high_s32(w1));
        }
        int64x2_t a = vaddq_s64(acc0, acc1);
        return vgetq_lane_s64(a, 0) + vgetq_lane_s64(a, 1);
#else
        int64_t s = 0;
        for (int i = 0; i < n; ++i) s += (int64_t)x[i] * w[i];
        return s;
#endif
    }
    static inline void train_(const int16_t *x, int32_t *w, int n, int err) {
        err = std::clamp(err, -262000, 262000);
#if TCM_NEON
        const int32x4_t ev = vdupq_n_s32(err);
        const int32x4_t lim = vdupq_n_s32(1 << 22), nlim = vdupq_n_s32(-(1 << 22));
        for (int i = 0; i < n; i += 8) {
            int16x8_t xv = vld1q_s16(x + i);
            int32x4_t xl = vmovl_s16(vget_low_s16(xv));
            int32x4_t xh = vmovl_s16(vget_high_s16(xv));
            int32x4_t d0 = vrshrq_n_s32(vmulq_s32(xl, ev), 16);
            int32x4_t d1 = vrshrq_n_s32(vmulq_s32(xh, ev), 16);
            int32x4_t w0 = vaddq_s32(vld1q_s32(w + i), d0);
            int32x4_t w1 = vaddq_s32(vld1q_s32(w + i + 4), d1);
            vst1q_s32(w + i, vminq_s32(vmaxq_s32(w0, nlim), lim));
            vst1q_s32(w + i + 4, vminq_s32(vmaxq_s32(w1, nlim), lim));
        }
#else
        for (int i = 0; i < n; ++i) {
            int32_t d = (int32_t)(((int64_t)x[i] * err + 32768) >> 16);
            w[i] = (int32_t)std::clamp<int64_t>((int64_t)w[i] + d, -(1 << 22), 1 << 22);
        }
#endif
    }
    Cfg cfg_;
    int n_ = 0, np_ = 0, S_ = 0, P_ = 0, n2_ = 0, n2p_ = 0, n3_ = 0, n3p_ = 0;
    size_t rows_ = 0;
    std::vector<int16_t> x_, x2_, x3_, prom_;
    std::vector<int32_t> w1_, w2_, w3_;
    std::vector<uint32_t> base_, sel_;
    std::vector<int> o_, po_, m_, pm_;  // pm_/po_: 16-bit probabilities
    uint32_t sel3_ = 0;
    int p3_ = 32768, dd_ = 0;
    int nadd_ = 0, nsel_ = 0, nprom_ = 0;
    int bits_ = 0;
    int64_t energy_ = 0;
};

// ---------------------------------------------------------------------------
// Match model: longest recent repeat of the last MINLEN bytes.
// ---------------------------------------------------------------------------
class MatchModel {
public:
    static constexpr int INPUTS = 3;
    void init(const uint8_t *buf, int log2_tab) {
        buf_ = buf;
        const size_t n = (size_t)1 << log2_tab;
        tab5_.assign(n, 0);
        tab7_.assign(n, 0);
        tab9_.assign(n, 0);
        tab12_.assign(n, 0);
        mask_ = ((uint32_t)1 << log2_tab) - 1;
        sm_.init(64 * 2 * 4, 1023, false);
        len_ = 0;
        ptr_ = 0;
    }
    // called after the byte at pos-1 is known; pos = number of known bytes
    inline void end_byte(uint32_t pos) {
        if (len_ > 0) {
            if (!miss_ && buf_[ptr_] == buf_[pos - 1]) {
                ++len_;
                ++ptr_;
                if (len_ > 65535) len_ = 65535;
            } else {
                len_ = 0;
            }
        }
        if (pos >= 12) {
            uint32_t h5 = hash_end(pos, 5), h7 = hash_end(pos, 7);
            uint32_t h9 = hash_end(pos, 9), h12 = hash_end(pos, 12);
            if (len_ == 0) {
                uint32_t bestl = 0, bestcand = 0;
                bestl = try_cand(tab12_[h12], pos, bestl, bestcand);
                bestl = try_cand(tab9_[h9], pos, bestl, bestcand);
                bestl = try_cand(tab7_[h7], pos, bestl, bestcand);
                bestl = try_cand(tab5_[h5], pos, bestl, bestcand);
                if (bestl >= MINLEN) {
                    len_ = bestl;
                    ptr_ = bestcand;
                }
            }
            tab5_[h5] = pos;
            tab7_[h7] = pos;
            tab9_[h9] = pos;
            tab12_[h12] = pos;
        }
        miss_ = false;
    }
    inline int lenq() const {
        if (len_ == 0 || miss_) return 0;
        if (len_ < 16) return 1 + (int)(len_ >> 1);  // 1..8
        if (len_ < 32) return 9;
        if (len_ < 64) return 10;
        if (len_ < 128) return 11;
        if (len_ < 256) return 12;
        return 13;
    }
    inline int expected_bit() const { return ebit_; }
    inline int expected_byte() const { return (len_ > 0 && !miss_) ? buf_[ptr_] : -1; }
    template <class Mx>
    inline void mix(Mx &m, int bpos, int c0) {
        ebit_ = 0;
        if (len_ > 0 && !miss_) {
            const int pb = buf_[ptr_];
            if (((pb + 256) >> (8 - bpos)) != c0) miss_ = true;
        }
        if (len_ == 0 || miss_) {
            smi_ = -1;
            m.add(0);
            m.add(0);
            m.add(0);
            return;
        }
        const int pb = buf_[ptr_];
        ebit_ = (pb >> (7 - bpos)) & 1;
        const int lq = lenq();
        smi_ = (lq * 2 + ebit_) * 4 + (bpos == 0 ? 0 : bpos < 4 ? 1 : 2);
        const int p = sm_.p((size_t)smi_);
        const int st = stretch(p);
        m.add(st);
        const int conf = std::min<int>((int)len_, 32) * 32;
        m.add(ebit_ ? conf : -conf);
        m.add(lq >= 9 ? st : 0);
    }
    inline void update(int y) {
        if (smi_ >= 0) {
            sm_.p((size_t)smi_);
            sm_.update(y);
        }
    }
    uint32_t length() const { return len_; }

private:
    static constexpr int MINLEN = 5;
    const uint8_t *buf_ = nullptr;
    std::vector<uint32_t> tab5_, tab7_, tab9_, tab12_;
    uint32_t mask_ = 0;
    StateMap sm_;
    uint32_t len_ = 0, ptr_ = 0;
    bool miss_ = false;
    int ebit_ = 0;
    int smi_ = -1;

    inline uint32_t hash_end(uint32_t pos, int n) const {
        uint64_t h = 0;
        for (int i = 1; i <= n; ++i) h = h * 0x100000001B3ULL + buf_[pos - i] + 1;
        return (uint32_t)(hmix(h) >> 32) & mask_;
    }
    inline uint32_t try_cand(uint32_t cand, uint32_t pos, uint32_t bestl, uint32_t &bestcand) const {
        if (cand == 0 || cand >= pos) return bestl;
        uint32_t l = 0;
        while (l < 400 && l < cand && buf_[cand - 1 - l] == buf_[pos - 1 - l]) ++l;
        if (l > bestl) {
            bestcand = cand;
            return l;
        }
        return bestl;
    }
};

// ---------------------------------------------------------------------------
// Online sparse associative byte memory.  A small set of hashed causal suffix,
// word, structural and match contexts each owns a direct 256-way logit row.
// The rows are summed into one byte distribution at the byte boundary, then
// trained once the target byte is known.  No pretrained or lexical state exists.
// ---------------------------------------------------------------------------
class SparseByteExpert {
public:
    static constexpr int INPUTS = 4;
    static constexpr int FEATURES = 16;

    void init(int obits, int wbits, float lr) {
        lr_ = lr;
        const int om = 1 << obits;
        const int wm = 1 << wbits;
        rows_ = {256, 65536, om, om, om, om, om, om, om, wm, wm, wm, wm, wm, wm, wm};
        tabs_.resize(rows_.size());
        for (size_t i = 0; i < rows_.size(); ++i) tabs_[i].assign((size_t)rows_[i] * 256, 0.0f);
        bias_.assign(256, 0.0f);
        rowp_.fill(nullptr);
        rowtab_.fill(0);
        ids_.fill(0);
        probs_.assign(256, 1.0f / 256.0f);
        tree_.assign(512, 0.0f);
        build_tree();
    }
    inline void prepare(const uint32_t *ids, int n) {
        na_ = std::min<int>(n, FEATURES);
        float z[256];
        for (int i = 0; i < 256; ++i) z[i] = bias_[i];
        for (int f = 0; f < na_; ++f) {
            ids_[f] = ids[f] % (uint32_t)rows_[f];
            rowtab_[f] = f;
            float *r = tabs_[f].data() + (size_t)ids_[f] * 256;
            rowp_[f] = r;
#if TCM_NEON
            int j = 0;
            for (; j + 16 <= 256; j += 16) {
                vst1q_f32(z + j, vaddq_f32(vld1q_f32(z + j), vld1q_f32(r + j)));
                vst1q_f32(z + j + 4, vaddq_f32(vld1q_f32(z + j + 4), vld1q_f32(r + j + 4)));
                vst1q_f32(z + j + 8, vaddq_f32(vld1q_f32(z + j + 8), vld1q_f32(r + j + 8)));
                vst1q_f32(z + j + 12, vaddq_f32(vld1q_f32(z + j + 12), vld1q_f32(r + j + 12)));
            }
#else
            for (int j = 0; j < 256; ++j) z[j] += r[j];
#endif
        }
        float mx = z[0];
        for (int i = 1; i < 256; ++i) mx = std::max(mx, z[i]);
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            probs_[i] = std::exp(z[i] - mx);
            sum += probs_[i];
        }
        const float inv = 1.0f / std::max(sum, 1e-30f);
        best_ = 0;
        float bp = -1.0f;
        for (int i = 0; i < 256; ++i) {
            probs_[i] *= inv;
            if (probs_[i] > bp) {
                bp = probs_[i];
                best_ = i;
            }
        }
        build_tree();
    }
    inline int p12(int c0) const {
        const float tot = tree_[c0];
        const float one = tree_[c0 * 2 + 1];
        const float p = tot > 1e-30f ? one / tot : 0.5f;
        const int v = (int)(p * 4096.0f + 0.5f);
        return std::clamp(v, 1, 4095);
    }
    inline uint32_t max_leaf_q12() const {
        return (uint32_t)std::clamp((int)(probs_[best_] * 4096.0f + 0.5f), 1, 4096);
    }
    inline void update(int target) {
        if (na_ <= 0) return;
        float err[256];
        for (int i = 0; i < 256; ++i) err[i] = probs_[i];
        err[target] -= 1.0f;
        const float rb = lr_;
        const float rf = lr_ / std::sqrt((float)na_);
#if TCM_NEON
        for (int j = 0; j < 256; j += 4) {
            const float32x4_t e = vld1q_f32(err + j);
            vst1q_f32(bias_.data() + j, vmlsq_n_f32(vld1q_f32(bias_.data() + j), e, rb));
        }
#else
        for (int j = 0; j < 256; ++j) bias_[j] -= rb * err[j];
#endif
        for (int f = 0; f < na_; ++f) {
            float *r = rowp_[f];
#if TCM_NEON
            for (int j = 0; j < 256; j += 4) {
                const float32x4_t e = vld1q_f32(err + j);
                vst1q_f32(r + j, vmlsq_n_f32(vld1q_f32(r + j), e, rf));
            }
#else
            for (int j = 0; j < 256; ++j) r[j] -= rf * err[j];
#endif
        }
    }

private:
    inline void build_tree() {
        for (int i = 0; i < 256; ++i) tree_[256 + i] = probs_[i];
        for (int n = 255; n >= 1; --n) tree_[n] = tree_[2 * n] + tree_[2 * n + 1];
    }
    std::vector<int> rows_;
    std::vector<std::vector<float>> tabs_;
    std::vector<float> bias_, probs_, tree_;
    std::array<float *, FEATURES> rowp_{};
    std::array<int, FEATURES> rowtab_{};
    std::array<uint32_t, FEATURES> ids_{};
    int na_ = 0;
    int best_ = 0;
    float lr_ = 0.12f;
};

// ---------------------------------------------------------------------------
// Byte classes used by text contexts
// ---------------------------------------------------------------------------
static inline int bclass(int c) {
    if (c == '\n') return 0;
    if (c == ' ' || c == '\t') return 1;
    if (c >= 'a' && c <= 'z') return 2;
    if (c >= 'A' && c <= 'Z') return 3;
    if (c >= '0' && c <= '9') return 4;
    if (c >= 0xC0) return 5;
    if (c >= 0x80) return 6;
    return 7;
}
static inline bool is_wordch(int c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c >= 0x80;
}

// ---------------------------------------------------------------------------
// Online byte-level LSTM (float32, deterministic single code path).
// Stacked layers, softmax over 256 bytes, truncated BPTT every `T` bytes,
// Adam optimiser with slow learning-rate decay.  The byte distribution is
// turned into bit predictions through a 255-node prefix-sum tree.
// ---------------------------------------------------------------------------
namespace lstm_detail {
static inline float dotf(const float *a, const float *b, int n) {
#if TCM_NEON
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    float r = vaddvq_f32(s);
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
#else
    float r = 0;
    for (int i = 0; i < n; ++i) r += a[i] * b[i];
    return r;
#endif
}
// y += a * x
static inline void axpyf(float *y, float a, const float *x, int n) {
#if TCM_NEON
    int i = 0;
    const float32x4_t av = vdupq_n_f32(a);
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), av, vld1q_f32(x + i)));
    for (; i < n; ++i) y[i] += a * x[i];
#else
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
#endif
}
static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static inline void gemm_outer_acc(float *G, const float *A, const float *B,
                                  int inputs, int outputs, int K, int lda, int ldb, bool reverse_time);

static inline void matvec_rows(float *y, const float *W, const float *x, int rows, int cols) {
#if TCM_ACCELERATE
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f, W, cols, x, 1, 0.0f, y, 1);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#else
    for (int r = 0; r < rows; ++r) y[r] = dotf(W + (size_t)r * cols, x, cols);
#endif
}
static inline void matvec_trans_acc(float *y, const float *W, const float *x, int rows, int cols, int lda, bool accum) {
#if TCM_ACCELERATE
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    cblas_sgemv(CblasRowMajor, CblasTrans, rows, cols, 1.0f, W, lda, x, 1, accum ? 1.0f : 0.0f, y, 1);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#else
    if (!accum) std::fill(y, y + cols, 0.0f);
    for (int r = 0; r < rows; ++r) axpyf(y, x[r], W + (size_t)r * lda, cols);
#endif
}
static inline void gemm_tn_acc(float *G, const float *A, const float *B, int rows, int cols, int K, int lda, int ldb, int ldg) {
#if TCM_ACCELERATE
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, rows, cols, K, 1.0f, A, lda, B, ldb, 1.0f, G, ldg);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#else
    (void)ldg;
    gemm_outer_acc(G, A, B, rows, cols, K, lda, ldb, true);
#endif
}
static inline void gemm_nn(float *C, const float *A, const float *B, int rows, int cols, int K, int lda, int ldb, int ldc) {
#if TCM_ACCELERATE
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#else
    for (int t = 0; t < rows; ++t) {
        float *cr = C + (size_t)t * ldc;
        for (int j = 0; j < cols; ++j) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += A[(size_t)t * lda + k] * B[(size_t)k * ldb + j];
            cr[j] = s;
        }
    }
#endif
}

static inline float expf_fast(float x) {
#if !TCM_FAST_MATH
    return std::exp(x);
#endif
    x = std::clamp(x, -87.0f, 88.0f);
    const float fx = x * 1.4426950408889634f + 0.5f;
    const int ni = (int)std::floor(fx);
    const float nf = (float)ni;
    float r = x - nf * 0.693359375f;
    r -= nf * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.0f;
    const uint32_t bits = (uint32_t)(ni + 127) << 23;
    float pw;
    std::memcpy(&pw, &bits, 4);
    return p * pw;
}
static inline float sigm_fast(float x) { return 1.0f / (1.0f + expf_fast(-x)); }
static inline float tanh_fast(float x) {
#if TCM_FAST_MATH
    const float ax = std::fabs(x);
    if (ax < 0.625f) {
        const float x2 = x * x;
        float p = 0.00359212803657f;
        p = p * x2 - 0.0088636255296f;
        p = p * x2 + 0.0218694885362f;
        p = p * x2 - 0.0539682539683f;
        p = p * x2 + 0.1333333333333f;
        p = p * x2 - 0.3333333333333f;
        return x * (p * x2 + 1.0f);
    }
    return 2.0f * sigm_fast(2.0f * x) - 1.0f;
#else
    return std::tanh(x);
#endif
}

#if TCM_NEON
static inline float32x4_t expv4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-87.0f));
    const float32x4_t fx = vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.4426950408889634f));
    const int32x4_t ni = vcvtmq_s32_f32(fx);
    const float32x4_t nf = vcvtq_f32_s32(ni);
    float32x4_t r = vfmsq_f32(x, nf, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, nf, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), p, vmulq_f32(r, r));
    const int32x4_t bits = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(bits));
}
static inline float32x4_t sigmoidv4(float32x4_t x) {
    return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), expv4(vnegq_f32(x))));
}
static inline float32x4_t tanhv4(float32x4_t x) {
    const float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t p = vdupq_n_f32(0.00359212803657f);
    p = vfmaq_f32(vdupq_n_f32(-0.0088636255296f), p, x2);
    p = vfmaq_f32(vdupq_n_f32(0.0218694885362f), p, x2);
    p = vfmaq_f32(vdupq_n_f32(-0.0539682539683f), p, x2);
    p = vfmaq_f32(vdupq_n_f32(0.1333333333333f), p, x2);
    p = vfmaq_f32(vdupq_n_f32(-0.3333333333333f), p, x2);
    const float32x4_t small = vmulq_f32(x, vfmaq_f32(vdupq_n_f32(1.0f), p, x2));
    const float32x4_t large = vfmsq_f32(vdupq_n_f32(-1.0f), vdupq_n_f32(2.0f), sigmoidv4(vmulq_f32(x, vdupq_n_f32(2.0f))));
    const uint32x4_t use_small = vcltq_f32(vabsq_f32(x), vdupq_n_f32(0.625f));
    return vbslq_f32(use_small, small, large);
}
static inline void scalev(float *x, float a, int n) {
    const float32x4_t av = vdupq_n_f32(a);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), av));
    for (; i < n; ++i) x[i] *= a;
}
static inline void affine_actv(float *out, const float *z, const float *gam, const float *bet, int n, bool use_tanh) {
    int i = 0;
#if TCM_FAST_MATH
    for (; i + 4 <= n; i += 4) {
        const float32x4_t q = vfmaq_f32(vld1q_f32(bet + i), vld1q_f32(gam + i), vld1q_f32(z + i));
        vst1q_f32(out + i, use_tanh ? tanhv4(q) : sigmoidv4(q));
    }
#endif
    for (; i < n; ++i) {
        const float q = gam[i] * z[i] + bet[i];
        out[i] = use_tanh ? tanh_fast(q) : sigm_fast(q);
    }
}
#else
static inline void scalev(float *x, float a, int n) {
    for (int i = 0; i < n; ++i) x[i] *= a;
}
static inline void affine_actv(float *out, const float *z, const float *gam, const float *bet, int n, bool use_tanh) {
    for (int i = 0; i < n; ++i) {
        const float q = gam[i] * z[i] + bet[i];
        out[i] = use_tanh ? tanh_fast(q) : sigm_fast(q);
    }
}
#endif

static inline void gemm_outer_acc(float * __restrict__ G, const float * __restrict__ A, const float * __restrict__ B,
                                  int inputs, int outputs, int K, int lda, int ldb, bool reverse_time) {
    if (K <= 0) return;
#if TCM_NEON
    int i0 = 0;
    for (; i0 + 8 <= inputs; i0 += 8) {
        int o0 = 0;
        for (; o0 + 4 <= outputs; o0 += 4) {
            float *g0 = G + (size_t)(i0 + 0) * outputs + o0;
            float *g1 = G + (size_t)(i0 + 1) * outputs + o0;
            float *g2 = G + (size_t)(i0 + 2) * outputs + o0;
            float *g3 = G + (size_t)(i0 + 3) * outputs + o0;
            float *g4 = G + (size_t)(i0 + 4) * outputs + o0;
            float *g5 = G + (size_t)(i0 + 5) * outputs + o0;
            float *g6 = G + (size_t)(i0 + 6) * outputs + o0;
            float *g7 = G + (size_t)(i0 + 7) * outputs + o0;
            float32x4_t acc0 = vld1q_f32(g0), acc1 = vld1q_f32(g1);
            float32x4_t acc2 = vld1q_f32(g2), acc3 = vld1q_f32(g3);
            float32x4_t acc4 = vld1q_f32(g4), acc5 = vld1q_f32(g5);
            float32x4_t acc6 = vld1q_f32(g6), acc7 = vld1q_f32(g7);
            for (int step = 0; step < K; ++step) {
                const int t = reverse_time ? K - 1 - step : step;
                const float *av = A + (size_t)t * lda + i0;
                const float32x4_t bv = vld1q_f32(B + (size_t)t * ldb + o0);
                acc0 = vfmaq_f32(acc0, bv, vdupq_n_f32(av[0]));
                acc1 = vfmaq_f32(acc1, bv, vdupq_n_f32(av[1]));
                acc2 = vfmaq_f32(acc2, bv, vdupq_n_f32(av[2]));
                acc3 = vfmaq_f32(acc3, bv, vdupq_n_f32(av[3]));
                acc4 = vfmaq_f32(acc4, bv, vdupq_n_f32(av[4]));
                acc5 = vfmaq_f32(acc5, bv, vdupq_n_f32(av[5]));
                acc6 = vfmaq_f32(acc6, bv, vdupq_n_f32(av[6]));
                acc7 = vfmaq_f32(acc7, bv, vdupq_n_f32(av[7]));
            }
            vst1q_f32(g0, acc0); vst1q_f32(g1, acc1);
            vst1q_f32(g2, acc2); vst1q_f32(g3, acc3);
            vst1q_f32(g4, acc4); vst1q_f32(g5, acc5);
            vst1q_f32(g6, acc6); vst1q_f32(g7, acc7);
        }
        for (; o0 < outputs; ++o0) {
            for (int ii = 0; ii < 8; ++ii) {
                float acc = G[(size_t)(i0 + ii) * outputs + o0];
                for (int step = 0; step < K; ++step) {
                    const int t = reverse_time ? K - 1 - step : step;
                    acc += A[(size_t)t * lda + i0 + ii] * B[(size_t)t * ldb + o0];
                }
                G[(size_t)(i0 + ii) * outputs + o0] = acc;
            }
        }
    }
    for (; i0 < inputs; ++i0) {
        for (int o = 0; o < outputs; ++o) {
            float acc = G[(size_t)i0 * outputs + o];
            for (int step = 0; step < K; ++step) {
                const int t = reverse_time ? K - 1 - step : step;
                acc += A[(size_t)t * lda + i0] * B[(size_t)t * ldb + o];
            }
            G[(size_t)i0 * outputs + o] = acc;
        }
    }
#else
    for (int i = 0; i < inputs; ++i) {
        for (int o = 0; o < outputs; ++o) {
            float acc = G[(size_t)i * outputs + o];
            for (int step = 0; step < K; ++step) {
                const int t = reverse_time ? K - 1 - step : step;
                acc += A[(size_t)t * lda + i] * B[(size_t)t * ldb + o];
            }
            G[(size_t)i * outputs + o] = acc;
        }
    }
#endif
}
}  // namespace lstm_detail

class Lstm {
public:
    struct Cfg {
        int layers = 1;
        int hidden = 128;
        int horizon = 24;
        float lr = 0.002f;
        float lr_decay = 0.0f;   // lr_t = lr / (1 + decay * t)
        float clip = 2.0f;
    };
    void init(const Cfg &c) {
        cfg_ = c;
        H_ = c.hidden;
        L_ = c.layers;
        T_ = c.horizon;
        // layer l input: [h_{t-1}^l (H), h_t^{l-1} (H, l>0), bias(1)]  + embedding column of x_t
        layer_.resize(L_);
        uint64_t seed = 0x1234567ULL;
        auto rnd = [&seed]() {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            return ((float)(uint32_t)(seed >> 40) / 16777216.0f) * 2.0f - 1.0f;
        };
        for (int l = 0; l < L_; ++l) {
            Layer &ly = layer_[l];
            ly.nin = H_ + (l > 0 ? H_ : 0) + 1;
            ly.W.assign((size_t)4 * H_ * ly.nin, 0.f);
            ly.E.assign((size_t)256 * 4 * H_, 0.f);
            const float sc = 1.0f / std::sqrt((float)ly.nin);
            for (auto &w : ly.W) w = rnd() * sc;
            for (auto &w : ly.E) w = rnd() * 0.1f;
            // forget-gate bias = 1
            for (int j = 0; j < H_; ++j) ly.W[(size_t)(0 * H_ + j) * ly.nin + ly.nin - 1] = 1.0f;
            ly.mW.assign(ly.W.size(), 0.f);
            ly.vW.assign(ly.W.size(), 0.f);
            ly.gW.assign(ly.W.size(), 0.f);
            ly.mE.assign(ly.E.size(), 0.f);
            ly.vE.assign(ly.E.size(), 0.f);
            ly.gE.assign(ly.E.size(), 0.f);
            ly.h.assign((size_t)(T_ + 1) * H_, 0.f);
            ly.c.assign((size_t)(T_ + 1) * H_, 0.f);
            ly.gate.assign((size_t)(T_ + 1) * 4 * H_, 0.f);
            ly.inp.assign((size_t)(T_ + 1) * ly.nin, 0.f);
            ly.tc.assign((size_t)(T_ + 1) * H_, 0.f);
        }
        no_ = L_ * H_ + 1;
        V_.assign((size_t)256 * no_, 0.f);
        for (auto &w : V_) w = rnd() * 0.05f;
        mV_.assign(V_.size(), 0.f);
        vV_.assign(V_.size(), 0.f);
        gV_.assign(V_.size(), 0.f);
        xs_.assign(T_ + 1, 0);
        ys_.assign(T_ + 1, 0);
        probs_.assign((size_t)(T_ + 1) * 256, 1.0f / 256);
        tree_.assign(512, 0.f);
        t_ = 0;
        step_ = 0;
        build_tree();
    }
    // Feed the byte that was just coded: trains when the window is full, then
    // advances the recurrence.  Slot t (1..T) holds state after input xs_[t]
    // and the prediction probs_[t] for target ys_[t]; slot 0 is carried state.
    void end_byte(int byte) {
        ys_[t_] = byte;
        if (t_ == T_) {
            train();
            for (int l = 0; l < L_; ++l) {
                Layer &ly = layer_[l];
                std::memcpy(&ly.h[0], &ly.h[(size_t)T_ * H_], sizeof(float) * H_);
                std::memcpy(&ly.c[0], &ly.c[(size_t)T_ * H_], sizeof(float) * H_);
            }
            t_ = 0;
        }
        ++t_;
        forward(t_, byte);
        build_tree();
    }
    // P(bit = 1 | prefix c0) as a 12-bit probability
    inline int p12(int c0) const {
        const float tot = tree_[c0];
        const float one = tree_[c0 * 2 + 1];
        float p = tot > 1e-30f ? one / tot : 0.5f;
        int v = (int)(p * 4096.0f);
        return std::clamp(v, 1, 4095);
    }
    inline float pbyte(int b) const { return probs_[(size_t)t_ * 256 + b]; }

private:
    struct Layer {
        int nin = 0;
        std::vector<float> W, E, mW, vW, gW, mE, vE, gE;
        std::vector<float> h, c, gate, inp, tc;
    };
    // compute state at slot t (1..T) given input byte x (the previous byte)
    void forward(int t, int x) {
        using namespace lstm_detail;
        xs_[t] = x;
        const int tp = t - 1;
        for (int l = 0; l < L_; ++l) {
            Layer &ly = layer_[l];
            float *in = &ly.inp[(size_t)t * ly.nin];
            const float *hprev = &ly.h[(size_t)tp * H_];
            std::memcpy(in, hprev, sizeof(float) * H_);
            if (l > 0) std::memcpy(in + H_, &layer_[l - 1].h[(size_t)t * H_], sizeof(float) * H_);
            in[ly.nin - 1] = 1.0f;
            float *g = &ly.gate[(size_t)t * 4 * H_];
            const float *e = &ly.E[(size_t)x * 4 * H_];
            for (int r = 0; r < 4 * H_; ++r) g[r] = dotf(&ly.W[(size_t)r * ly.nin], in, ly.nin) + e[r];
            const float *cprev = &ly.c[(size_t)tp * H_];
            float *cc = &ly.c[(size_t)t * H_];
            float *hh = &ly.h[(size_t)t * H_];
            float *tc = &ly.tc[(size_t)t * H_];
            for (int j = 0; j < H_; ++j) {
                const float f = sigm(g[j]);
                const float i = sigm(g[H_ + j]);
                const float o = sigm(g[2 * H_ + j]);
                const float gg = std::tanh(g[3 * H_ + j]);
                g[j] = f;
                g[H_ + j] = i;
                g[2 * H_ + j] = o;
                g[3 * H_ + j] = gg;
                cc[j] = f * cprev[j] + i * gg;
                tc[j] = std::tanh(cc[j]);
                hh[j] = o * tc[j];
            }
        }
        // output softmax
        float hv[1024];
        for (int l = 0; l < L_; ++l) std::memcpy(hv + l * H_, &layer_[l].h[(size_t)t * H_], sizeof(float) * H_);
        hv[no_ - 1] = 1.0f;
        float *pr = &probs_[(size_t)t * 256];
        float mx = -1e30f;
        for (int b = 0; b < 256; ++b) {
            pr[b] = dotf(&V_[(size_t)b * no_], hv, no_);
            mx = std::max(mx, pr[b]);
        }
        float s = 0;
        for (int b = 0; b < 256; ++b) {
            pr[b] = std::exp(pr[b] - mx);
            s += pr[b];
        }
        const float inv = 1.0f / s;
        for (int b = 0; b < 256; ++b) pr[b] *= inv;
    }
    void build_tree() {
        const float *pr = &probs_[(size_t)t_ * 256];
        for (int b = 0; b < 256; ++b) tree_[256 + b] = pr[b];
        for (int n = 255; n >= 1; --n) tree_[n] = tree_[2 * n] + tree_[2 * n + 1];
    }
    void adam(std::vector<float> &w, std::vector<float> &m, std::vector<float> &v, std::vector<float> &g, float lr) {
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-6f;
        const size_t n = w.size();
        for (size_t i = 0; i < n; ++i) {
            float gi = g[i];
            if (gi > cfg_.clip) gi = cfg_.clip;
            if (gi < -cfg_.clip) gi = -cfg_.clip;
            m[i] = b1 * m[i] + (1 - b1) * gi;
            v[i] = b2 * v[i] + (1 - b2) * gi * gi;
            w[i] -= lr * m[i] / (std::sqrt(v[i]) + eps);
            g[i] = 0;
        }
    }
    void train() {
        using namespace lstm_detail;
        std::vector<float> dh_next((size_t)L_ * H_, 0.f), dc_next((size_t)L_ * H_, 0.f);
        std::vector<float> dhv(no_), dgate(4 * H_), dh(H_), dlow((size_t)H_);
        float hv[1024];
        for (int t = T_; t >= 1; --t) {
            // output layer gradient
            for (int l = 0; l < L_; ++l) std::memcpy(hv + l * H_, &layer_[l].h[(size_t)t * H_], sizeof(float) * H_);
            hv[no_ - 1] = 1.0f;
            const float *pr = &probs_[(size_t)t * 256];
            std::fill(dhv.begin(), dhv.end(), 0.f);
            for (int b = 0; b < 256; ++b) {
                const float d = pr[b] - (b == ys_[t] ? 1.0f : 0.0f);
                if (d > -1e-6f && d < 1e-6f) continue;
                axpyf(&gV_[(size_t)b * no_], d, hv, no_);
                axpyf(dhv.data(), d, &V_[(size_t)b * no_], no_);
            }
            std::vector<float> dfromabove(H_, 0.f);
            for (int l = L_ - 1; l >= 0; --l) {
                Layer &ly = layer_[l];
                for (int j = 0; j < H_; ++j) dh[j] = dhv[(size_t)l * H_ + j] + dh_next[(size_t)l * H_ + j] + (l < L_ - 1 ? dfromabove[j] : 0.f);
                const float *g = &ly.gate[(size_t)t * 4 * H_];
                const float *tc = &ly.tc[(size_t)t * H_];
                for (int j = 0; j < H_; ++j) {
                    const float f = g[j], i = g[H_ + j], o = g[2 * H_ + j], gg = g[3 * H_ + j];
                    const float dc = dc_next[(size_t)l * H_ + j] + dh[j] * o * (1 - tc[j] * tc[j]);
                    const float cp = ly.c[(size_t)(t - 1) * H_ + j];
                    dgate[j] = dc * cp * f * (1 - f);
                    dgate[H_ + j] = dc * gg * i * (1 - i);
                    dgate[2 * H_ + j] = dh[j] * tc[j] * o * (1 - o);
                    dgate[3 * H_ + j] = dc * i * (1 - gg * gg);
                    dc_next[(size_t)l * H_ + j] = dc * f;
                }
                // weight gradients
                const float *in = &ly.inp[(size_t)t * ly.nin];
                float *ge = &ly.gE[(size_t)xs_[t] * 4 * H_];
                for (int r = 0; r < 4 * H_; ++r) {
                    axpyf(&ly.gW[(size_t)r * ly.nin], dgate[r], in, ly.nin);
                    ge[r] += dgate[r];
                }
                // input gradients: dh_prev (recurrent) and below layer
                std::fill(dh_next.begin() + (size_t)l * H_, dh_next.begin() + (size_t)(l + 1) * H_, 0.f);
                std::fill(dfromabove.begin(), dfromabove.end(), 0.f);
                for (int r = 0; r < 4 * H_; ++r) {
                    const float d = dgate[r];
                    const float *wr = &ly.W[(size_t)r * ly.nin];
                    axpyf(&dh_next[(size_t)l * H_], d, wr, H_);
                    if (l > 0) axpyf(dfromabove.data(), d, wr + H_, H_);
                }
            }
        }
        ++step_;
        const float lr = cfg_.lr / (1.0f + cfg_.lr_decay * (float)step_);
        for (int l = 0; l < L_; ++l) {
            Layer &ly = layer_[l];
            adam(ly.W, ly.mW, ly.vW, ly.gW, lr);
            adam(ly.E, ly.mE, ly.vE, ly.gE, lr);
        }
        adam(V_, mV_, vV_, gV_, lr);
    }

    Cfg cfg_;
    int H_ = 0, L_ = 0, T_ = 0, no_ = 0;
    std::vector<Layer> layer_;
    std::vector<float> V_, mV_, vV_, gV_;
    std::vector<int> xs_, ys_;
    std::vector<float> probs_, tree_;
    int t_ = 0;
    uint64_t step_ = 0;
};

// ---------------------------------------------------------------------------
// Online byte LSTM, version 2.
//   * coupled input/forget gate (i = 1 - f), three components f, c~, o
//   * every component: z = W u + E[sym] + b, RMS-normalised, then
//     act(gamma * z / rms(z) + beta)
//   * stacked layers; layer l>0 also sees layer l-1's output at the same step
//   * softmax over 256 bytes from the concatenated hidden states
//   * truncated BPTT over non-overlapping windows whose length grows from 4 to
//     `horizon`; gradients are summed over the window, then one RMSprop step
//     per parameter group (group learning rate * global sqrt-decay schedule,
//     second-moment decay ramping towards 1 - 1/2048)
// All arithmetic is float32 in one fixed code path, so encoder and decoder
// compute identical values.
// ---------------------------------------------------------------------------
class Lstm2 {
public:
    struct Cfg {
        int layers = 1;
        int hidden = 96;
        int horizon = 40;
        float lr_scale = 1.0f;    // multiplies every group learning rate
        float lr_final = 0.30f;   // floor of the global schedule
        float lr_decay = 0.0004f;
    };
    void init(const Cfg &c) {
        cfg_ = c;
        H_ = c.hidden;
        L_ = c.layers;
        T_ = c.horizon;
        uint64_t seed = 0x9E3779B97F4A7C15ULL;
        auto rnd = [&seed](float range) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            return (((float)(uint32_t)(seed >> 40) / 16777216.0f) - 0.5f) * range;
        };
        layer_.resize(L_);
        for (int l = 0; l < L_; ++l) {
            Layer &ly = layer_[l];
            ly.D = (l == 0) ? H_ : 2 * H_;
            for (int k = 0; k < 3; ++k) {
                Comp &cp = ly.comp[k];
                cp.W.assign((size_t)H_ * ly.D, 0.f);
                cp.E.assign((size_t)H_ * 256, 0.f);
                cp.b.assign(H_, k == 0 ? 1.0f : 0.0f);
                cp.gam.assign(H_, 1.0f);
                cp.bet.assign(H_, 0.0f);
                const float er = 2.0f * std::sqrt(6.0f / (1.0f + (float)H_));
                for (auto &w : cp.E) w = rnd(er);
                cp.gW.assign(cp.W.size(), 0.f);
                cp.gE.assign(cp.E.size(), 0.f);
                cp.gb.assign(H_, 0.f);
                cp.ggam.assign(H_, 0.f);
                cp.gbet.assign(H_, 0.f);
                cp.vW.assign(cp.W.size(), 0.f);
                cp.vE.assign(cp.E.size(), 0.f);
                cp.vb.assign(H_, 0.f);
                cp.vgam.assign(H_, 0.f);
                cp.vbet.assign(H_, 0.f);
                cp.n.assign((size_t)T_ * H_, 0.f);
                cp.a.assign((size_t)T_ * H_, 0.f);
                cp.rinv.assign(T_, 1.f);
                cp.dq.assign(H_, 0.f);
                cp.dqall.assign((size_t)T_ * H_, 0.f);
                // group learning rates (embeddings, bias, recurrent, gamma, beta)
                static const float lr_tab[2][3][5] = {
                    {{0.0175f, 0.005f, 0.050f, 0.001f, 0.011f},
                     {0.003f, 0.002f, 0.00175f, 0.002f, 0.002f},
                     {0.0225f, 0.013f, 0.0125f, 0.012f, 0.012f}},
                    {{0.0175f, 0.007f, 0.014f, 0.012f, 0.011f},
                     {0.007f, 0.002f, 0.00175f, 0.002f, 0.002f},
                     {0.0125f, 0.013f, 0.007f, 0.013f, 0.013f}}};
                for (int g = 0; g < 5; ++g) cp.lr[g] = lr_tab[l == 0 ? 0 : 1][k][g];
            }
            ly.in.assign((size_t)T_ * ly.D, 0.f);
            ly.h.assign(H_, 0.f);
            ly.c.assign(H_, 0.f);
            ly.cprev.assign((size_t)T_ * H_, 0.f);
            ly.tc.assign((size_t)T_ * H_, 0.f);
            ly.hs.assign((size_t)T_ * H_, 0.f);
            ly.dh_next.assign(H_, 0.f);
            ly.dc_next.assign(H_, 0.f);
            ly.dh_acc.assign(H_, 0.f);
            ly.wall.assign((size_t)3 * H_ * ly.D, 0.f);
        }
        NO_ = L_ * H_;
        V_.assign((size_t)256 * NO_, 0.f);
        const float xr = 2.0f * std::sqrt(6.0f / (float)(NO_ + 256));
        for (auto &w : V_) w = rnd(xr);
        vb_.assign(256, 0.f);
        gV_.assign(V_.size(), 0.f);
        gvb_.assign(256, 0.f);
        sV_.assign(V_.size(), 0.f);
        svb_.assign(256, 0.f);
        probs_.assign((size_t)T_ * 256, 1.0f / 256);
        cat_.assign(NO_, 0.f);
        hcat_.assign((size_t)T_ * NO_, 0.f);
        dhout_.assign((size_t)T_ * NO_, 0.f);
        sym_.assign(T_ + 1, 0);
        seq_len_ = 4;
        step_target_ = 12;
        step_counter_ = 0;
        spos_ = 0;
        iters_ = 1;
        tree_.assign(512, 0.f);
        cur_ = &probs_[0];
        for (int b = 0; b < 256; ++b) probs_[b] = 1.0f / 256;
        build_tree();
        have_pred_ = false;
    }
    // byte `c` has just been coded.  Train on it (if a prediction was made),
    // then predict the next byte.
    void end_byte(int c) {
        if (have_pred_) perceive(c);
        predict(c);
        have_pred_ = true;
        build_tree();
    }
    inline int p12(int c0) const {
        const float tot = tree_[c0], one = tree_[c0 * 2 + 1];
        float p = tot > 1e-30f ? one / tot : 0.5f;
        const int v = (int)(p * 4096.0f + 0.5f);
        return std::clamp(v, 1, 4095);
    }
    inline int expected_byte() const { return ebyte_; }

private:
    struct Comp {
        std::vector<float> W, E, b, gam, bet;
        std::vector<float> gW, gE, gb, ggam, gbet;
        std::vector<float> vW, vE, vb, vgam, vbet;
        std::vector<float> n, a, rinv, dq, dqall;
        float lr[5];
    };
    struct Layer {
        int D = 0;
        Comp comp[3];
        std::vector<float> in, h, c, cprev, tc, hs, dh_next, dc_next, dh_acc, wall;
    };
    static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }

    void predict(int sym) {
        using namespace lstm_detail;
        const int t = spos_;
        sym_[t] = sym;
        for (int l = 0; l < L_; ++l) {
            Layer &ly = layer_[l];
            float *u = &ly.in[(size_t)t * ly.D];
            std::memcpy(u, ly.h.data(), sizeof(float) * H_);
            if (l > 0) std::memcpy(u + H_, layer_[l - 1].h.data(), sizeof(float) * H_);
            std::memcpy(&ly.cprev[(size_t)t * H_], ly.c.data(), sizeof(float) * H_);
            for (int k = 0; k < 3; ++k) {
                Comp &cp = ly.comp[k];
                float *z = &cp.n[(size_t)t * H_];
                matvec_rows(z, cp.W.data(), u, H_, ly.D);
                for (int i = 0; i < H_; ++i) {
                    z[i] += cp.E[(size_t)i * 256 + sym];
                    z[i] += cp.b[i];
                }
                float ss = 0;
                for (int i = 0; i < H_; ++i) ss += z[i] * z[i];
                const float r = std::sqrt((float)H_ / (ss + 1e-12f));
                cp.rinv[t] = r;
                float *a = &cp.a[(size_t)t * H_];
                scalev(z, r, H_);
                affine_actv(a, z, cp.gam.data(), cp.bet.data(), H_, k == 1);
            }
            const float *f = &ly.comp[0].a[(size_t)t * H_];
            const float *g = &ly.comp[1].a[(size_t)t * H_];
            const float *o = &ly.comp[2].a[(size_t)t * H_];
            float *tc = &ly.tc[(size_t)t * H_];
            float *hs = &ly.hs[(size_t)t * H_];
            int i = 0;
#if TCM_NEON && TCM_FAST_MATH
            for (; i + 4 <= H_; i += 4) {
                const float32x4_t fv = vld1q_f32(f + i);
                const float32x4_t gv = vld1q_f32(g + i);
                const float32x4_t ov = vld1q_f32(o + i);
                const float32x4_t cv = vld1q_f32(ly.c.data() + i);
                const float32x4_t cn = vfmaq_f32(vmulq_f32(cv, fv), gv, vsubq_f32(vdupq_n_f32(1.0f), fv));
                const float32x4_t tv = tanhv4(cn);
                vst1q_f32(ly.c.data() + i, cn);
                vst1q_f32(tc + i, tv);
                const float32x4_t hv = vmulq_f32(ov, tv);
                vst1q_f32(ly.h.data() + i, hv);
                vst1q_f32(hs + i, hv);
            }
#endif
            for (; i < H_; ++i) {
                ly.c[i] = ly.c[i] * f[i] + g[i] * (1.0f - f[i]);
                tc[i] = tanh_fast(ly.c[i]);
                ly.h[i] = o[i] * tc[i];
                hs[i] = ly.h[i];
            }
        }
        for (int l = 0; l < L_; ++l) std::memcpy(&cat_[(size_t)l * H_], layer_[l].h.data(), sizeof(float) * H_);
        std::memcpy(&hcat_[(size_t)t * NO_], cat_.data(), sizeof(float) * NO_);
        float *pr = &probs_[(size_t)t * 256];
        float mx = -1e30f;
        matvec_rows(pr, V_.data(), cat_.data(), 256, NO_);
        for (int b = 0; b < 256; ++b) {
            pr[b] += vb_[b];
            mx = std::max(mx, pr[b]);
        }
        float s = 0;
        int best = 0;
        int b = 0;
#if TCM_NEON && TCM_FAST_MATH
        for (; b + 4 <= 256; b += 4) {
            const float32x4_t x = vsubq_f32(vld1q_f32(pr + b), vdupq_n_f32(mx));
            vst1q_f32(pr + b, expv4(x));
        }
#endif
        for (; b < 256; ++b) pr[b] = expf_fast(pr[b] - mx);
        for (b = 0; b < 256; ++b) s += pr[b];
        const float inv = 1.0f / s;
        float bp = -1;
        b = 0;
#if TCM_NEON
        const float32x4_t invv = vdupq_n_f32(inv);
        for (; b + 4 <= 256; b += 4) vst1q_f32(pr + b, vmulq_f32(vld1q_f32(pr + b), invv));
#endif
        for (; b < 256; ++b) pr[b] *= inv;
        for (b = 0; b < 256; ++b) {
            if (pr[b] > bp) {
                bp = pr[b];
                best = b;
            }
        }
        ebyte_ = best;
        cur_ = pr;
    }
    void build_tree() {
        for (int b = 0; b < 256; ++b) tree_[256 + b] = cur_[b];
        for (int nidx = 255; nidx >= 1; --nidx) tree_[nidx] = tree_[2 * nidx] + tree_[2 * nidx + 1];
    }
    void perceive(int target) {
        using namespace lstm_detail;
        const int t = spos_;
        sym_[t + 1] = target;
        // output error at step t: p - onehot
        float *err = &probs_[(size_t)t * 256];
        err[target] -= 1.0f;
        // output error at step t is complete here; its parameter gradients are batched later.
        if (t == seq_len_ - 1) {
            backward();
            optimise();
            ++step_counter_;
            if (step_counter_ >= step_target_) {
                step_counter_ = 0;
                if (seq_len_ < T_) {
                    const float scale = (float)(seq_len_ + 1) / (float)seq_len_;
                    ++seq_len_;
                    step_target_ = 12 + (seq_len_ - 1);
                    rescale(scale);
                }
            }
            ++iters_;
            spos_ = 0;
        } else {
            ++spos_;
        }
    }
    void backward() {
        using namespace lstm_detail;
        for (int l = 0; l < L_; ++l) {
            std::fill(layer_[l].dh_next.begin(), layer_[l].dh_next.end(), 0.f);
            std::fill(layer_[l].dc_next.begin(), layer_[l].dc_next.end(), 0.f);
        }
        std::vector<float> dh(H_), dlow(H_), dqcat((size_t)3 * H_), din((size_t)2 * H_);
#if TCM_ACCELERATE
        gemm_nn(dhout_.data(), probs_.data(), V_.data(), seq_len_, NO_, 256, 256, NO_, NO_);
#endif
        for (int t = seq_len_ - 1; t >= 0; --t) {
#if TCM_ACCELERATE
            for (int l = 0; l < L_; ++l)
                std::memcpy(layer_[l].dh_acc.data(), &dhout_[(size_t)t * NO_ + (size_t)l * H_], sizeof(float) * H_);
#else
            const float *err = &probs_[(size_t)t * 256];
            // gradient into concatenated hidden from the output layer
            for (int l = 0; l < L_; ++l) std::fill(layer_[l].dh_acc.begin(), layer_[l].dh_acc.end(), 0.f);
            for (int b = 0; b < 256; ++b) {
                const float e = err[b];
                if (e == 0.0f) continue;
                const float *vr = &V_[(size_t)b * NO_];
                for (int l = 0; l < L_; ++l) axpyf(layer_[l].dh_acc.data(), e, vr + l * H_, H_);
            }
#endif
            std::fill(dlow.begin(), dlow.end(), 0.f);
            for (int l = L_ - 1; l >= 0; --l) {
                Layer &ly = layer_[l];
                for (int i = 0; i < H_; ++i) dh[i] = ly.dh_acc[i] + ly.dh_next[i] + (l < L_ - 1 ? dlow[i] : 0.f);
                const float *f = &ly.comp[0].a[(size_t)t * H_];
                const float *g = &ly.comp[1].a[(size_t)t * H_];
                const float *o = &ly.comp[2].a[(size_t)t * H_];
                const float *tc = &ly.tc[(size_t)t * H_];
                const float *cp = &ly.cprev[(size_t)t * H_];
                float *dqf = &ly.comp[0].dqall[(size_t)t * H_];
                float *dqg = &ly.comp[1].dqall[(size_t)t * H_];
                float *dqo = &ly.comp[2].dqall[(size_t)t * H_];
                for (int i = 0; i < H_; ++i) {
                    const float dc = ly.dc_next[i] + dh[i] * o[i] * (1.0f - tc[i] * tc[i]);
                    const float df = dc * (cp[i] - g[i]);
                    const float dg = dc * (1.0f - f[i]);
                    const float dov = dh[i] * tc[i];
                    dqf[i] = df * f[i] * (1.0f - f[i]);
                    dqg[i] = dg * (1.0f - g[i] * g[i]);
                    dqo[i] = dov * o[i] * (1.0f - o[i]);
                    ly.dc_next[i] = dc * f[i];
                }
                std::fill(ly.dh_next.begin(), ly.dh_next.end(), 0.f);
                if (l > 0) std::fill(dlow.begin(), dlow.end(), 0.f);
                const int sym = sym_[t];
                for (int k = 0; k < 3; ++k) {
                    Comp &cpn = ly.comp[k];
                    float *dq = &cpn.dqall[(size_t)t * H_];
                    const float *nrm = &cpn.n[(size_t)t * H_];
                    // RMSNorm + affine backward
                    float dot = 0;
                    for (int i = 0; i < H_; ++i) {
                        cpn.gbet[i] += dq[i];
                        cpn.ggam[i] += dq[i] * nrm[i];
                        dq[i] *= cpn.gam[i] * cpn.rinv[t];
                        dot += dq[i] * nrm[i];
                    }
                    dot /= (float)H_;
                    for (int i = 0; i < H_; ++i) dq[i] -= dot * nrm[i];
                    for (int i = 0; i < H_; ++i) {
                        const float d = dq[i];
                        cpn.gb[i] += d;
                        cpn.gE[(size_t)i * 256 + sym] += d;
                    }
#if !TCM_ACCELERATE
                    for (int i = 0; i < H_; ++i) {
                        const float d = dq[i];
                        const float *wr = &cpn.W[(size_t)i * ly.D];
                        if (t > 0) axpyf(ly.dh_next.data(), d, wr, H_);
                        if (l > 0) axpyf(dlow.data(), d, wr + H_, H_);
                    }
#endif
                }
#if TCM_ACCELERATE
                for (int k = 0; k < 3; ++k)
                    std::memcpy(&dqcat[(size_t)k * H_], &ly.comp[k].dqall[(size_t)t * H_], sizeof(float) * H_);
                matvec_trans_acc(din.data(), ly.wall.data(), dqcat.data(), 3 * H_, ly.D, ly.D, false);
                if (t > 0) std::memcpy(ly.dh_next.data(), din.data(), sizeof(float) * H_);
                if (l > 0) std::memcpy(dlow.data(), din.data() + H_, sizeof(float) * H_);
#endif
            }
        }
        gemm_tn_acc(gV_.data(), probs_.data(), hcat_.data(), 256, NO_, seq_len_, 256, NO_, NO_);
        for (int t = 0; t < seq_len_; ++t) {
            const float *err = &probs_[(size_t)t * 256];
            for (int b = 0; b < 256; ++b) gvb_[b] += err[b];
        }
        for (int l = 0; l < L_; ++l) {
            Layer &ly = layer_[l];
            for (int k = 0; k < 3; ++k) {
                Comp &cpn = ly.comp[k];
                gemm_tn_acc(cpn.gW.data(), cpn.dqall.data(), ly.in.data(), H_, ly.D, seq_len_, H_, ly.D, ly.D);
            }
        }
    }
    static inline void rmsprop(std::vector<float> &w, std::vector<float> &g, std::vector<float> &v, float lr, float beta2) {
        const float eps = 1e-6f;
        const size_t n = w.size();
        size_t i = 0;
#if TCM_NEON
        const float32x4_t beta = vdupq_n_f32(beta2);
        const float32x4_t one_minus = vdupq_n_f32(1.0f - beta2);
        const float32x4_t lrv = vdupq_n_f32(lr);
        const float32x4_t epsv = vdupq_n_f32(eps);
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (; i + 8 <= n; i += 8) {
            float32x4_t g0 = vld1q_f32(g.data() + i);
            float32x4_t g1 = vld1q_f32(g.data() + i + 4);
            const float32x4_t v0 = vld1q_f32(v.data() + i);
            const float32x4_t v1 = vld1q_f32(v.data() + i + 4);
            const float32x4_t vn0 = vfmaq_f32(vmulq_f32(v0, beta), vmulq_f32(g0, g0), one_minus);
            const float32x4_t vn1 = vfmaq_f32(vmulq_f32(v1, beta), vmulq_f32(g1, g1), one_minus);
            vst1q_f32(v.data() + i, vn0);
            vst1q_f32(v.data() + i + 4, vn1);
            const float32x4_t upd0 = vdivq_f32(vmulq_f32(lrv, g0), vaddq_f32(vsqrtq_f32(vn0), epsv));
            const float32x4_t upd1 = vdivq_f32(vmulq_f32(lrv, g1), vaddq_f32(vsqrtq_f32(vn1), epsv));
            vst1q_f32(w.data() + i, vsubq_f32(vld1q_f32(w.data() + i), upd0));
            vst1q_f32(w.data() + i + 4, vsubq_f32(vld1q_f32(w.data() + i + 4), upd1));
            vst1q_f32(g.data() + i, zero);
            vst1q_f32(g.data() + i + 4, zero);
        }
#endif
        for (; i < n; ++i) {
            const float gv = g[i];
            const float vn = v[i] * beta2 + (1.0f - beta2) * gv * gv;
            v[i] = vn;
            w[i] -= lr * gv / (std::sqrt(vn) + eps);
            g[i] = 0.0f;
        }
    }
    void optimise() {
        float beta2;
        if (iters_ >= 4095) beta2 = 1.0f - 1.0f / 2048.0f;
        else {
            const float nn = ((float)(iters_ - 1) / 2.0f) + 1.0f;
            beta2 = 1.0f - 1.0f / nn;
        }
        float lrs = 1.0f / std::sqrt(cfg_.lr_decay * (float)iters_ + 1.0f);
        lrs = std::max(lrs, cfg_.lr_final) * cfg_.lr_scale;
        for (int l = 0; l < L_; ++l) {
            Layer &ly = layer_[l];
            for (int k = 0; k < 3; ++k) {
                Comp &cp = ly.comp[k];
                rmsprop(cp.E, cp.gE, cp.vE, cp.lr[0] * lrs, beta2);
                rmsprop(cp.b, cp.gb, cp.vb, cp.lr[1] * lrs, beta2);
                rmsprop(cp.W, cp.gW, cp.vW, cp.lr[2] * lrs, beta2);
                rmsprop(cp.gam, cp.ggam, cp.vgam, cp.lr[3] * lrs, beta2);
                rmsprop(cp.bet, cp.gbet, cp.vbet, cp.lr[4] * lrs, beta2);
                std::memcpy(&ly.wall[(size_t)k * H_ * ly.D], cp.W.data(), sizeof(float) * cp.W.size());
            }
        }
        rmsprop(V_, gV_, sV_, 0.018f * lrs, beta2);
        rmsprop(vb_, gvb_, svb_, 0.018f * lrs, beta2);
    }
    void rescale(float s) {
        for (int l = 0; l < L_; ++l)
            for (int k = 0; k < 3; ++k) {
                Comp &cp = layer_[l].comp[k];
                for (auto &x : cp.vW) x *= s;
                for (auto &x : cp.vE) x *= s;
                for (auto &x : cp.vb) x *= s;
                for (auto &x : cp.vgam) x *= s;
                for (auto &x : cp.vbet) x *= s;
            }
        for (auto &x : sV_) x *= s;
        for (auto &x : svb_) x *= s;
    }

    Cfg cfg_;
    int H_ = 0, L_ = 0, T_ = 0, NO_ = 0;
    std::vector<Layer> layer_;
    std::vector<float> V_, vb_, gV_, gvb_, sV_, svb_;
    std::vector<float> probs_, cat_, hcat_, dhout_, tree_;
    std::vector<int> sym_;
    const float *cur_ = nullptr;
    int seq_len_ = 4, step_target_ = 12, step_counter_ = 0, spos_ = 0;
    uint64_t iters_ = 1;
    int ebyte_ = 0;
    bool have_pred_ = false;
};

// ---------------------------------------------------------------------------
// Dynamic Markov coding bit-graph expert.
// ---------------------------------------------------------------------------
struct DmcNode {
    uint32_t nx0 = 0, nx1 = 0;
    uint16_t c0 = 0, c1 = 0;
};
static_assert(sizeof(DmcNode) == 12);

class DmcModel {
public:
    explicit DmcModel(int node_bits = 20) : nodes_((size_t)1 << node_bits) { reset_graph(); }
    inline void prepare_byte() {
        if ((extra_ >> 7) > nodes_.size()) reset_graph();
    }
    inline int p12() const {
        const DmcNode &n = nodes_[curr_];
        if (n.c0 == n.c1) return 2048;
        const uint32_t n0 = n.c0 + 1u;
        const uint32_t n1 = n.c1 + 1u;
        return (int)((n1 << 12) / (n0 + n1));
    }
    inline void update_bit(int bit) {
        const uint32_t curr = curr_;
        DmcNode &cur = nodes_[curr];
        const uint32_t old0 = cur.c0, old1 = cur.c1;
        const uint32_t n = bit ? old1 : old0;
        cur.c0 = (uint16_t)((((old0 << 6) - old0) >> 6) + ((1 - bit) << 10));
        cur.c1 = (uint16_t)((((old1 << 6) - old1) >> 6) + ((uint32_t)bit << 10));
        constexpr uint32_t clone_t0 = 3 * 1024u;
        constexpr uint32_t clone_t1 = 3 * 1024u;
        if (n > clone_t0) {
            const uint32_t next = bit ? cur.nx1 : cur.nx0;
            const uint32_t target0 = nodes_[next].c0;
            const uint32_t target1 = nodes_[next].c1;
            const uint32_t nn = target0 + target1;
            if (nn > n + clone_t1) {
                if (top_ < nodes_.size()) {
                    const uint32_t clone0 = (uint32_t)((uint64_t)target0 * n / nn);
                    const uint32_t clone1 = (uint32_t)((uint64_t)target1 * n / nn);
                    nodes_[top_].c0 = (uint16_t)clone0;
                    nodes_[top_].c1 = (uint16_t)clone1;
                    nodes_[top_].nx0 = nodes_[next].nx0;
                    nodes_[top_].nx1 = nodes_[next].nx1;
                    nodes_[next].c0 = (uint16_t)(target0 - clone0);
                    nodes_[next].c1 = (uint16_t)(target1 - clone1);
                    if (bit) cur.nx1 = (uint32_t)top_;
                    else cur.nx0 = (uint32_t)top_;
                    ++top_;
                    if (threshold_ < 8192) {
                        ++threshold_fine_;
                        threshold_ = threshold_fine_ >> 11;
                    }
                } else {
                    reset_graph();
                    update_bit(bit);
                    return;
                }
            }
        }
        curr_ = bit ? nodes_[curr].nx1 : nodes_[curr].nx0;
    }

private:
    void reset_graph() {
        constexpr int TREE_NODES = 255;
        constexpr int INITIAL_TREES = 256;
        top_ = 0;
        curr_ = 0;
        threshold_ = 128;
        threshold_fine_ = threshold_ << 11;
        extra_ = 0;
        for (int tree = 0; tree < INITIAL_TREES; ++tree) {
            for (int i = 0; i < TREE_NODES; ++i) {
                const size_t idx = top_;
                if (i < 127) {
                    nodes_[idx].nx0 = (uint32_t)(top_ + i + 1);
                    nodes_[idx].nx1 = (uint32_t)(top_ + i + 2);
                } else {
                    const int leaf = i - 127;
                    const uint32_t linked_root = (uint32_t)(leaf * 2 * TREE_NODES);
                    nodes_[idx].nx0 = linked_root;
                    nodes_[idx].nx1 = linked_root + TREE_NODES;
                }
                nodes_[idx].c0 = 2048;
                nodes_[idx].c1 = 2048;
                ++top_;
            }
        }
    }
    std::vector<DmcNode> nodes_;
    size_t top_ = 0;
    uint32_t curr_ = 0;
    uint32_t threshold_ = 0, threshold_fine_ = 0, extra_ = 0;
};

// ---------------------------------------------------------------------------
// Predictor
// ---------------------------------------------------------------------------
enum : uint32_t {
    F_WORDX = 1u << 0,   // extended word / expression / keyword contexts
    F_IND = 1u << 1,     // indirect byte- and word-history contexts
    F_SPARSE = 1u << 2,  // skip-gram contexts
    F_NEST = 1u << 3,    // bracket / markup nesting contexts
    F_LINE = 1u << 4,    // line / column / indentation contexts
    F_MMX = 1u << 5,     // match expected-byte contexts
    F_SSE2 = 1u << 6,    // two-branch SSE chain
    F_MIXX = 1u << 7,    // extra mixer selectors
    F_LSTM = 1u << 8,    // online byte LSTM lane
    F_MIX3 = 1u << 9,    // three-layer mixer
    F_TEXTX = 1u << 10,  // text-structure contexts + fine hashed mixer selectors
    F_SSE3 = 1u << 11,   // count-adaptive APM chain + count calibrators
    F_GROUP = 1u << 12,  // collapsed character-group sequences + chart contexts
    F_WORD2 = 1u << 13,  // token-history, opener, group and paragraph/line contexts
    F_MIXY = 1u << 14,   // further mixer weight-set selectors
    F_PPM = 1u << 15,    // exact suffix-context PPMd-style byte expert
    F_SPARSEX = 1u << 16, // sparse associative byte-logit memory expert
    F_DMC = 1u << 17,     // dynamic Markov bit-graph expert
};

struct Params {
    int cm_log2 = 22;
    int cmw_log2 = 22;
    int cmx_log2 = 22;
    int lr1 = 14, lr2 = 6;
    uint32_t feat = 0xffu;
    int lstm_layers = 1, lstm_hidden = 96, lstm_horizon = 20, lstm_ver = 2;
    float lstm_lr = 0.002f, lstm_decay = 0.0f;
    int final_mode = 0;
    int sm_lim = 1023, run_lim = 1023, bh_lim = 1023, ishift = 0;
    int nlms_k = 0, nlms_d = 1 << 20;
    int err_skip = 0;
    int sse_fast = 127;
    uint32_t cal_prior = 1024;
    int m3_lr1hi = 24, m3_lr1lo = 8, m3_lr2hi = 8, m3_lr2lo = 4, m3_lr3hi = 4, m3_lr3lo = 4;
    int sparse_obits = 13, sparse_wbits = 13;
    float sparse_lr = 0.12f;
};

// Unicode-aware word-character test for the byte stream: ASCII alnum, '_' and
// any UTF-8 byte belonging to a letter-like code point.  Lead bytes of
// arrows/math-operator blocks (U+2190..U+23FF, U+27C0..U+2BFF) are treated as
// punctuation so that operators such as "→" separate identifiers.
static inline bool utf8_lead_is_symbol(int lead, int second) {
    if (lead == 0xE2) {
        // U+2190..U+23FF -> E2 86 90 .. E2 8F BF ; U+27C0..U+2BFF -> E2 9F 80 .. E2 AF BF
        if (second >= 0x86 && second <= 0x8F) return true;
        if (second >= 0x9F && second <= 0xAF) return true;
        if (second >= 0x94 && second <= 0x9E) return true;  // box drawing, shapes, misc symbols
        if (second == 0x80) return true;                     // general punctuation (U+2000..U+203F)
    }
    return false;
}

// Order-12 exact suffix-context PPMd expert used as a mixer lane.  Template
// arguments are explicit so this model is identical in the standalone tool and
// in the combined product binary regardless of unrelated fusion defaults.
using TcmPpmd = ppmdtrie::PpmdTrie<12, size_t(256) * 1024u * 1024u, 1, 0, 1, 1, 1>;

class Predictor {
public:
    explicit Predictor(const uint8_t *buf, uint32_t len, const Params &prm = Params())
        : buf_(buf), len_(len), prm_(prm), f_(prm.feat) {
        static const int orders[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24};
        norders_ = (int)(sizeof(orders) / sizeof(orders[0]));
        for (int i = 0; i < norders_; ++i) orders_[i] = orders[i];
        nW_ = 12 + ((f_ & F_WORDX) ? 16 : 0) + ((f_ & F_LINE) ? 8 : 0);
        nX_ = ((f_ & F_IND) ? 8 : 0) + ((f_ & F_SPARSE) ? 8 : 0) + ((f_ & F_NEST) ? 6 : 0) + ((f_ & F_MMX) ? 3 : 0) +
              ((f_ & F_TEXTX) ? 10 : 0) + ((f_ & F_GROUP) ? 25 : 0) + ((f_ & F_WORD2) ? 24 : 0);
        tokhist_.assign(1 << 18, 0);
        wpos_.assign(1 << 18, 0);
        cmN_.init(prm.cm_log2, norders_, prm.sm_lim, prm.run_lim, prm.bh_lim, prm.ishift);
        cmW_.init(prm.cmw_log2, nW_, prm.sm_lim, prm.run_lim, prm.bh_lim, prm.ishift);
        if (nX_) cmX_.init(prm.cmx_log2, nX_, prm.sm_lim, prm.run_lim, prm.bh_lim, prm.ishift);
        o0_.init(256, 7, 4);
        o1_.init(65536, 7, 4);
        mm_.init(buf, 22);
        ind1_.assign(256, 0);
        ind2_.assign(65536, 0);
        ind3_.assign(1 << 20, 0);
        windx_.assign(1 << 18, 0);
        if (f_ & F_PPM) ppmd_.reset(new TcmPpmd(buf));
        if (f_ & F_SPARSEX) sparsex_.init(prm.sparse_obits, prm.sparse_wbits, prm.sparse_lr);
        if (f_ & F_DMC) dmc_.reset(new DmcModel());
        if (f_ & F_LSTM) {
            Lstm::Cfg lc;
            lc.layers = prm.lstm_layers;
            lc.hidden = prm.lstm_hidden;
            lc.horizon = prm.lstm_horizon;
            lc.lr = prm.lstm_lr;
            lc.lr_decay = prm.lstm_decay;
            if (prm.lstm_ver == 2) {
                Lstm2::Cfg c2;
                c2.layers = prm.lstm_layers;
                c2.hidden = prm.lstm_hidden;
                c2.horizon = prm.lstm_horizon;
                c2.lr_scale = prm.lstm_lr;
                lstm2_.init(c2);
            } else {
                lstm_.init(lc);
            }
        }
        const int nin = 1 + (norders_ + nW_ + nX_) * ContextMap::INPUTS + 8 + MatchModel::INPUTS +
                        ((f_ & F_LSTM) ? 4 : 0) + ((f_ & F_PPM) ? 4 : 0) + ((f_ & F_SPARSEX) ? SparseByteExpert::INPUTS : 0) +
                        ((f_ & F_DMC) ? 1 : 0);
        if (f_ & F_LSTM) {
            lapm1_.init(65536, 255);
            lapm2_.init(4096, 1023);
        }
        std::vector<int> sets = {256, 64 * 4, 16 * 8, 256, 64 * 8, 64 * 8};
        if (f_ & F_MIXX) {
            sets.push_back(256);           // c2
            sets.push_back(32 * 8);        // word-map order x bpos
            sets.push_back(64 * 8);        // nest state x bpos
        }
        if (f_ & F_TEXTX) {
            for (int q = 0; q < 5; ++q) sets.push_back(4096);  // hashed (text-state, c0) selectors
        }
        if (f_ & F_LSTM) sets.push_back(2048);
        if (f_ & F_MIXY) {
            sets.push_back(1024);
            sets.push_back(256);
            sets.push_back(256);
            sets.push_back(1536);
            sets.push_back(32 * 8);
            sets.push_back(32 * 8);
        }
        nsets_ = (int)sets.size();
        if (f_ & F_MIX3) {
            Mixer3::Cfg mc;
            mc.npromote = 1 + ((f_ & F_LSTM) ? 1 : 0) + ((f_ & F_PPM) ? 1 : 0) + ((f_ & F_SPARSEX) ? 1 : 0) + ((f_ & F_DMC) ? 1 : 0);
            mc.l3_rows = 32;
            mc.lr1_hi = prm.m3_lr1hi;
            mc.lr1_lo = prm.m3_lr1lo;
            mc.lr2_hi = prm.m3_lr2hi;
            mc.lr2_lo = prm.m3_lr2lo;
            mc.lr3_hi = prm.m3_lr3hi;
            mc.lr3_lo = prm.m3_lr3lo;
            mc.nlms_k = prm.nlms_k;
            mc.err_skip = prm.err_skip;
            mc.nlms_d = prm.nlms_d;
            mx3_.init(nin, sets, mc);
        } else {
            mx_.init(nin, sets, 32, prm.lr1, prm.lr2);
        }
        a0_.init((f_ & F_SSE2) ? 256 * 64 : 256, 7);
        a1_.init(65536, 7);
        a2_.init(65536, 7);
        a3_.init(64 * 256, 7);
        if (f_ & F_SSE3) {
            s0_.init(256 * 64, 1023);
            s1_.init(65536, 1023);
            s2_.init(65536, 1023);
            s3_.init(65536, 1023);
            s4_.init(65536, prm.sse_fast);
            s5_.init(65536, prm.sse_fast);
            s6_.init(65536, prm.sse_fast);
            cA_.init(8, prm.cal_prior);
            cB_.init(8, prm.cal_prior);
        }
        if (f_ & F_SSE2) {
            b0_.init(1 << 16, 7);
            b1_.init(1 << 16, 6);
            b2_.init(1 << 16, 6);
            b3_.init(256 * 64, 6);
        }
        begin_byte();
    }
    // probability (16-bit) that the next bit is 1
    inline int p() { return (f_ & F_MIX3) ? p_impl(mx3_) : p_impl(mx_); }
    template <class MX>
    inline int p_impl(MX &m) {
        m.add(256);
        int ordN = 0, ordW = 0, ordX = 0;
        cmN_.mix(m, bpos_, c0_, ordN);
        cmW_.mix(m, bpos_, c0_, ordW);
        if (nX_) cmX_.mix(m, bpos_, c0_, ordX);
        int ps, pf;
        o0_.p((size_t)c0_, ps, pf);
        m.add(stretch(ps) >> 1);
        m.add(stretch(pf) >> 1);
        m.add((ps - 2048) >> 2);
        m.add((pf - 2048) >> 2);
        o1_.p((size_t)(c0_ | (c1_ << 8)), ps, pf);
        m.add(stretch(ps) >> 1);
        m.add(stretch(pf) >> 1);
        m.add((ps - 2048) >> 2);
        m.add((pf - 2048) >> 2);
        mm_.mix(m, bpos_, c0_);
        int ppm_st = 0;
        if (f_ & F_PPM) {
            const int pp = ppmd_->bit_p12(bpos_, c0_);
            ppm_st = stretch(pp);
            const uint32_t conf = ppmd_->max_leaf_q12();
            const int depth = (int)std::min<uint32_t>(ppmd_->last_max_depth(), 12);
            const int scaled = (int)(((int64_t)ppm_st * (int)conf) / 2048);
            m.add(ppm_st);
            m.add((pp - 2048) >> 2);
            m.add(std::clamp(scaled, -4095, 4095));
            m.add((depth - 4) * 256);
        }
        int sparse_st = 0;
        if (f_ & F_SPARSEX) {
            const int sp = sparsex_.p12(c0_);
            sparse_st = stretch(sp);
            const uint32_t conf = sparsex_.max_leaf_q12();
            const int scaled = (int)(((int64_t)sparse_st * (int)conf) / 2048);
            m.add(sparse_st);
            m.add((sp - 2048) >> 2);
            m.add(std::clamp(scaled, -4095, 4095));
            m.add((int)conf - 2048);
        }
        if (f_ & F_DMC) {
            const int dp = dmc_->p12();
            m.add(dp == 2048 ? 0 : stretch(dp));
        }
        int lstm_st = 0;
        if (f_ & F_LSTM) {
            const int lp = prm_.lstm_ver == 2 ? lstm2_.p12(c0_) : lstm_.p12(c0_);
            lstm_st = stretch(lp);
            m.add(lstm_st);
            m.add((lp - 2048) >> 2);
            const int leb = prm_.lstm_ver == 2 ? lstm2_.expected_byte() : 0;
            const int certain = (lp <= 1 || lp >= 4095) ? 1 : 0;
            const int q1 = lapm1_.p(lstm_st, (size_t)((c0_ << 8) | (lmiss_ & 0xff)));
            const int q2 = lapm2_.p(lstm_st, (size_t)((leb << 4) | (certain << 3) | bpos_));
            m.add(stretch(std::clamp(q1 >> 4, 1, 4095)) >> 1);
            m.add(stretch(std::clamp(q2 >> 4, 1, 4095)) >> 1);
            lsel_ = (bpos_ << 8) | leb;
        }
        if constexpr (std::is_same_v<MX, Mixer3>) {
            m.promote(mm_.lenq() ? (mm_.expected_bit() ? 1 : -1) * std::min(mm_.lenq() * 128, 2047) : 0);
            if (f_ & F_LSTM) m.promote(lstm_st);
            if (f_ & F_PPM) m.promote(ppm_st);
            if (f_ & F_SPARSEX) m.promote(sparse_st);
        }
        const int lq = mm_.lenq();
        const int eb = lq ? mm_.expected_bit() : 0;
        const int bq = bpos_ == 0 ? 0 : bpos_ < 4 ? 1 : bpos_ < 7 ? 2 : 3;
        m.sel(c0_);
        m.sel(((lq * 2 + eb) << 2) | bq);
        m.sel(std::min(ordN, 15) * 8 + bpos_);
        m.sel(c1_);
        m.sel((bclass(c1_) * 8 + bclass(c2_)) * 8 + bpos_);
        m.sel((std::min(wlen_, 7) * 8 + bclass(c1_)) * 8 + bpos_);
        if (f_ & F_MIXX) {
            m.sel(c2_);
            m.sel(std::min(ordW + ordX, 31) * 8 + bpos_);
            m.sel((std::min(depth_, 7) * 8 + top_open_cls_) * 8 + bpos_);
        }
        if (f_ & F_TEXTX) {
            const uint64_t c0v = (uint64_t)c0_;
            m.sel((int)(H(901, std::min(wlen_, 7), cmask_ & 0x3f, c0v) & 4095));
            m.sel((int)(H(902, cmask_ & 0xfff, c0v) & 4095));
            m.sel((int)(H(903, wfirst_, std::min(wlen_, 5), c0v) & 4095));
            m.sel((int)(H(904, spaces_ & 0x1ff, bclass(c1_), c0v) & 4095));
            m.sel((int)(H(905, nest_hash_ & 0x3ff, bclass(c1_), c0v) & 4095));
        }
        if (f_ & F_LSTM) m.sel(lsel_);
        if (f_ & F_MIXY) {
            const int lowbits = c0_ & ((1 << bpos_) - 1);
            const int edge = (lowbits == 0) || (lowbits == (1 << bpos_) - 1);
            m.sel(c1_ | ((bpos_ > 5) << 8) | (edge << 9));
            m.sel((std::min(ordN, 7) | ((c1_ >> 6) << 3) | ((bpos_ == 0) << 5) | ((c1_ == c2_) << 6) | ((lq > 0) << 7)) & 255);
            m.sel(c3_);
            int cc;
            if (bpos_) {
                int c = c0_ << (8 - bpos_);
                if (bpos_ == 1) c |= c3_ >> 1;
                cc = (std::min(bpos_, 5) << 8) | (c1_ >> 5) | ((c2_ >> 5) << 3) | (c & 192);
            } else {
                cc = (c3_ >> 7) | ((int)(c4_ >> 31) << 1) | ((c2_ >> 6) << 2) | (c1_ & 240);
            }
            m.sel(cc);
            m.sel(std::min(ordW, 31) * 8 + bpos_);
            m.sel(std::min(ordX, 31) * 8 + bpos_);
        }
        m.sel2((lq ? 8 : 0) + bpos_ + (lq >= 9 ? 16 : 0));
        int p12;
        const int dd = m.p(p12);
        const int st = stretch(p12);
        const int pm = T().squash16[dd + 32768];
        if (prm_.final_mode == 1) return std::clamp(pm, 1, 65535);
        if (prm_.final_mode == 9) return std::clamp((prm_.lstm_ver == 2 ? lstm2_.p12(c0_) : lstm_.p12(c0_)) * 16, 16, 65520);
        if (f_ & F_SSE3) {
            const int sth = std::clamp(dd >> 3, -2047, 2047);
            const int ebyte = mm_.expected_byte();
            const int q0 = s0_.p(sth, (size_t)((c0_ << 6) | (miss3_ << 3) | std::min(lq, 7)));
            const int q1 = s1_.p(sth, (size_t)(c0_ | (c1_ << 8)));
            const int q2 = s2_.p(sth, (size_t)(hmix((uint64_t)c0_ | ((uint64_t)c1_ << 8) | ((uint64_t)c2_ << 16) | (1ULL << 40)) & 0xffff));
            const int q3 = s3_.p(sth, (size_t)(hmix((uint64_t)c0_ | ((uint64_t)(ebyte + 1) << 8) | ((uint64_t)std::min(lq, 15) << 20) | (2ULL << 40)) & 0xffff));
            const int prA = (pm + q1 + q2 + q3 + 2) >> 2;
            const int stA = stretch(std::clamp(prA >> 4, 1, 4095));
            const int q4 = s4_.p(stA, (size_t)(hmix((uint64_t)c0_ | ((uint64_t)(c4_ & 0xffffff) << 8) | (3ULL << 40)) & 0xffff));
            const int q5 = s5_.p(stretch(std::clamp(q0 >> 4, 1, 4095)), (size_t)(hmix((uint64_t)c0_ ^ (w0_ * 0x9E3779B97F4A7C15ULL) ^ (4ULL << 56)) & 0xffff));
            const int q6 = s6_.p(stA, (size_t)(hmix((uint64_t)c0_ | ((uint64_t)c4_ << 8) | (5ULL << 44)) & 0xffff));
            const int prB = (q0 + q4 + q5 + q6 + 2) >> 2;
            const int fa = cA_.p(prA, (size_t)bpos_);
            const int fb = cB_.p(prB, (size_t)bpos_);
            return std::clamp((fa + fb + 1) >> 1, 1, 65535);
        }
        if (!(f_ & F_SSE2)) {
            const int pa0 = a0_.p(st, (size_t)c0_);
            const int pa1 = a1_.p(st, (size_t)(c0_ | (c1_ << 8)));
            const int pa2 = a2_.p(st, (size_t)((c0_ ^ (uint32_t)(hmix((uint64_t)(c1_ | (c2_ << 8) | 0x10000)) & 0xff00)) & 0xffff));
            const int pa3 = a3_.p(st, (size_t)(((std::min(lq, 15) * 4 + (eb << 1) + (lq > 0)) * 256 + c0_) & (64 * 256 - 1)));
            int pfin = (pm * 4 + pa0 + pa1 * 3 + pa2 * 3 + pa3 * 5) >> 4;
            return std::clamp(pfin, 1, 65535);
        }
        // two-branch SSE: A = slow-ish APMs on the mixer output; B = chained APMs
        const int pa0 = a0_.p(st, (size_t)((c0_ << 6) | (miss3_ << 3) | std::min(lq, 7)));
        const int pa1 = a1_.p(st, (size_t)(c0_ | (c1_ << 8)));
        const int pa2 = a2_.p(st, (size_t)(hmix((uint64_t)c0_ | ((uint64_t)c1_ << 8) | ((uint64_t)c2_ << 16) | (1ULL << 40)) & 0xffff));
        const int ebyte = mm_.expected_byte();
        const int pa3 = a3_.p(st, (size_t)(((std::min(lq, 15) * 4 + (eb << 1) + (lq > 0)) * 256 + c0_) & (64 * 256 - 1)));
        const int prA = (pm * 2 + pa0 + pa1 + pa2 + pa3 * 2 + 3) / 7;
        const int stA = stretch(std::clamp(prA >> 4, 1, 4095));
        const int pb0 = b0_.p(stA, (size_t)(hmix((uint64_t)c0_ | ((uint64_t)(ebyte + 1) << 8) | ((uint64_t)std::min(lq, 15) << 20) | (2ULL << 40)) & 0xffff));
        const int pb1 = b1_.p(stA, (size_t)(hmix((uint64_t)c0_ | ((uint64_t)(c4_ & 0xffffff) << 8) | (3ULL << 40)) & 0xffff));
        const int pb2 = b2_.p(stA, (size_t)(hmix((uint64_t)c0_ ^ (w0_ * 0x9E3779B97F4A7C15ULL) ^ (4ULL << 56)) & 0xffff));
        const int pb3 = b3_.p(st, (size_t)((std::min(ordN, 15) * 4 + std::min(lq, 3)) * 256 + c0_) & (256 * 64 - 1));
        const int prB = (pb0 + pb1 + pb2 + pb3) >> 2;
        int pfin = (prA + prB + 1) >> 1;
        if (prm_.final_mode == 2) pfin = (pm + prA) >> 1;
        if (prm_.final_mode == 3) pfin = (pm * 2 + prA + prB) >> 2;
        if (prm_.final_mode == 4) pfin = prA;
        return std::clamp(pfin, 1, 65535);
    }
    // decoder: bytes are written to `out` as soon as they are complete, before
    // any byte-level model reads them back through buf_.
    void set_output(uint8_t *out) { wout_ = out; }
    inline void update(int y) {
        if (f_ & F_MIX3) mx3_.update(y);
        else mx_.update(y);
        if (f_ & F_LSTM) {
            lapm1_.update(y);
            lapm2_.update(y);
        }
        a0_.update(y);
        a1_.update(y);
        a2_.update(y);
        a3_.update(y);
        if (f_ & F_SSE3) {
            s0_.update(y); s1_.update(y); s2_.update(y); s3_.update(y);
            s4_.update(y); s5_.update(y); s6_.update(y);
            cA_.update(y); cB_.update(y);
        }
        if (f_ & F_SSE2) {
            b0_.update(y);
            b1_.update(y);
            b2_.update(y);
            b3_.update(y);
        }
        o0_.update(y);
        o1_.update(y);
        if (f_ & F_DMC) dmc_->update_bit(y);
        // misprediction history for SSE
        mm_.update(y);
        const int c0n = (c0_ << 1) | y;
        const int bn = bpos_ + 1;
        if (bn == 8) {
            cmN_.update(y, 8, c0n);
            cmW_.update(y, 8, c0n);
            if (nX_) cmX_.update(y, 8, c0n);
            const int byte = c0n & 255;
            if (wout_) wout_[pos_] = (uint8_t)byte;
            if (f_ & F_LSTM) {
                lmiss_ = (lmiss_ << 1) | (uint32_t)((prm_.lstm_ver == 2 ? lstm2_.expected_byte() : 0) != byte);
                if (prm_.lstm_ver == 2) lstm2_.end_byte(byte);
                else lstm_.end_byte(byte);
            }
            cmN_.end_byte(byte);
            cmW_.end_byte(byte);
            if (nX_) cmX_.end_byte(byte);
            ++pos_;
            end_byte(byte);
            begin_byte();
        } else {
            cmN_.update(y, bn, c0n);
            cmW_.update(y, bn, c0n);
            if (nX_) cmX_.update(y, bn, c0n);
            c0_ = c0n;
            bpos_ = bn;
        }
    }

private:
    inline void end_byte(int c) {
        // byte-level misprediction history (was the byte predicted by the match model?)
        if (f_ & F_PPM) ppmd_->update(pos_ - 1, (uint8_t)c);
        if (f_ & F_SPARSEX) sparsex_.update(c);
        c4_ = (c4_ << 8) | (uint32_t)c;
        c8_ = (c8_ << 8) | (uint64_t)c;
        c3_ = c2_;
        c2_ = c1_;
        c1_ = c;
        mm_.end_byte(pos_);
        miss3_ = ((miss3_ << 1) | (mm_.length() == 0 ? 1 : 0)) & 7;
        // indirect histories (byte that followed context)
        if (pos_ >= 2) {
            const int p1 = c2_;
            ind1_[p1] = (ind1_[p1] << 8) | (uint32_t)c;
        }
        if (pos_ >= 3) {
            const uint32_t k2 = (uint32_t)((c4_ >> 8) & 0xffff);
            ind2_[k2] = (ind2_[k2] << 8) | (uint32_t)c;
        }
        if (pos_ >= 4) {
            const uint32_t k3 = (uint32_t)(hmix((c4_ >> 8) & 0xffffff) >> 44);
            ind3_[k3] = (ind3_[k3] << 8) | (uint32_t)c;
        }
        // word state
        const int lc = (c >= 'A' && c <= 'Z') ? c + 32 : c;
        bool wc = is_wordch(c) || (c == 39 && wlen_ > 0);
        if (c >= 0x80) {
            if (c >= 0xC0) {
                pend_lead_ = c;
                wc = false;  // decide on the continuation byte
                lead_held_ = true;
            } else if (lead_held_) {
                lead_held_ = false;
                wc = !utf8_lead_is_symbol(pend_lead_, c);
                if (wc) {
                    // fold the lead byte into the word first
                    if (wlen_ == 0) begin_word();
                    w0_ = hcomb(w0_ + 0x51, (uint64_t)pend_lead_);
                    ++wlen_;
                } else {
                    sym_ = hcomb(pend_lead_, c);
                }
            } else {
                wc = wlen_ > 0;  // continuation of a word char
            }
        } else {
            lead_held_ = false;
        }
        if (wc) {
            if (wlen_ == 0) begin_word();
            w0_ = hcomb(w0_ + 0x51, (uint64_t)lc);
            ++wlen_;
            text0_ = ((text0_ << 8) | (uint64_t)lc) & 0xffffffffffULL;
            if (c < 0x80) mask2_ = (mask2_ << 2) | (uint32_t)((lc >= '0' && lc <= '9') ? 1 : (lc == 'a' || lc == 'e' || lc == 'i' || lc == 'o' || lc == 'u') ? 2 : 3);
            if (wlen_ == 1) wfirst_ = (uint8_t)lc;
        } else if (!(c >= 0xC0)) {
            if (wlen_ > 0) end_word(c);
            gap0_ = hcomb(gap0_ + 0x77, (uint64_t)c);
            mask2_ = (mask2_ << 2);
            // expressions: words separated by single spaces
            if (c == ' ' && prev_was_word_) {
                // keep expression running
            } else if (c != ' ') {
                ex0_ = ex1_ = ex2_ = 0;
            }
        }
        prev_was_word_ = wc;
        // character groups (runs of the same letter/digit group collapsed)
        if (f_ & F_GROUP) {
            int g = c;
            if (g >= '0' && g <= '9') g = '0';
            else if (g >= 'A' && g <= 'Z') g = 'A';
            else if (g >= 'a' && g <= 'z') g = 'a';
            else if (g >= 128) g = 128;
            const bool collapse = (g == '0' || g == 'A' || g == 'a') && g == (int)(g1_ & 0xff);
            g_collapsed_ = collapse;
            if (!collapse) {
                g3_ = (g3_ << 8) | (g2_ >> 24);
                g2_ = (g2_ << 8) | (g1_ >> 24);
                g1_ = (g1_ << 8) | (uint32_t)g;
            }
            int cg;
            if (c >= 'a' && c <= 'z') cg = 0;
            else if (c >= 'A' && c <= 'Z') cg = 1;
            else if (c >= '0' && c <= '9') cg = 2;
            else if (c == 0 || c == ' ') cg = 3;
            else if (c <= 31) cg = 4;
            else if (c <= 63) cg = 5;
            else if (c <= 127) cg = 6;
            else cg = 7;
            cgrp_ = (cgrp_ << 8) | (uint32_t)cg;
            chart_[(cgrp_ >> 8) & 7] = c4_ & 0xffffff;
            ind_g2_[c2_] = (uint8_t)c;
            ind_g3_[((c4_ >> 8) & 0xffff)] = (uint8_t)c;
        }
        if (f_ & F_WORD2) {
            // token history: the two bytes that followed the current token last time
            const uint32_t ti = (uint32_t)(prev_tok_ >> 46);
            tokhist_[ti] = ((tokhist_[ti] << 8) | (uint32_t)c) & 0xffff;
            int g = c;
            if (g >= 128) g = (g >= 0xF0) ? 1 : (g >= 0xE0) ? 2 : (g >= 0xC0) ? 3 : 4;
            else if (g >= '0' && g <= '9') g = '0';
            else if (g >= 'a' && g <= 'z') g = 'a';
            else if (g >= 'A' && g <= 'Z') g = 'A';
            else if (g < 32 && g != 10) g = 6;
            grp8_ = (grp8_ << 8) | (uint64_t)g;
            f4_ = (f4_ << 4) | (uint32_t)(c == ' ' ? 0 : (c >> 4));
            if (c == '"' || c == '(' || c == '[' || c == '{' || c == '<') opened_ = c;
            else if (c == ')' || c == ']' || c == '}' || c == '>') opened_ = 0;
            if (wc) wordgap_ = 0;
            else ++wordgap_;
            if (pos_ - last_nl_ == 1) first_char_ = (uint8_t)g;
            if (c == 10) prev_line_hash_ = line_hash_;
        }
        // text-structure state
        {
            const int cl = bclass(c);
            cmask_ = (cmask_ << 3) | (uint32_t)cl;
            spaces_ = (spaces_ << 1) | (uint32_t)(c == ' ');
            if (c == '.' || c == ',' || c == ';' || c == ':' || c == '!' || c == '?') last_punct_ = pos_;
            if (c >= 'A' && c <= 'Z') last_upper_ = pos_;
            if (c >= '0' && c <= '9') {
                num_hash_ = hcomb(num_hash_ + 0x33, (uint64_t)c);
                ++num_len_;
            } else if (c != '.' || num_len_ == 0) {
                num_hash_ = 0;
                num_len_ = 0;
            }
            if (c == '.' || c == '!' || c == '?' || c == 10) sent_pending_ = true;
            if (wc && sent_pending_ && wlen_ == 1) sent_pending_ = false;
            if (!wc && wlen_ == 0 && sent_pending_) sent_first_ = 0;
        }
        // nesting
        if (f_ & F_NEST) nest_byte(c);
        prev_tok_ = cur_tok_;
        cur_tok_ = wlen_ > 0 ? w0_ : gap0_ ^ 0x5bd1e995ULL;
        // lines
        if (c == '\n') {
            prev_nl2_ = prev_nl_;
            prev_nl_ = last_nl_;
            last_nl_ = pos_;
            prev_indent_ = indent_;
            indent_ = 0;
            in_indent_ = true;
            line_hash_ = 0;
            line_first_word_ = 0;
            line_words_ = 0;
        } else {
            if (in_indent_) {
                if (c == ' ') ++indent_;
                else in_indent_ = false;
            }
            line_hash_ = hcomb(line_hash_ + 0x99, (uint64_t)c);
        }
    }
    inline void begin_word() {
        gap1_ = gap0_;
        gap0_ = 0;
    }
    inline void end_word(int c) {
        // record the word that just ended
        if (f_ & F_IND) {
            const uint32_t k = (uint32_t)(w1_ >> 46);
            windx_[k] = (uint32_t)(w0_ >> 32);
        }
        if (c == ':' || c == '=') keyword_ = w0_;
        wpos_[(uint32_t)(w0_ >> 46)] = pos_;
        if (sent_first_ == 0) sent_first_ = w0_;
        if (line_words_ == 0) line_first_word_ = w0_;
        ++line_words_;
        ex2_ = ex1_;
        ex1_ = ex0_;
        ex0_ = w0_;
        w4_ = w3_;
        w3_ = w2_;
        w2_ = w1_;
        w1_ = w0_;
        w0_ = 0;
        wlen0_last_ = wlen_;
        wlen_ = 0;
    }
    inline void nest_byte(int c) {
        // Generic markup state: remember a small stack of tag-name hashes and
        // the most recent attribute-like key.  It is deliberately syntax-only
        // and has no fixed tag or vocabulary table.
        if (in_tag_) {
            if (tag_reading_) {
                if (c == '/' && tag_len_ == 0) tag_closing_ = true;
                else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == ':' || c >= 128) {
                    int lc = (c >= 'A' && c <= 'Z') ? c + 32 : c;
                    tag_token_ = hcomb(tag_token_ + 0x43, (uint64_t)lc);
                    if (tag_len_ < 63) ++tag_len_;
                } else tag_reading_ = false;
            } else {
                if (c == ' ' || c == '\t' || c == '\n') {
                    attr_token_ = 0;
                    attr_len_ = 0;
                    attr_reading_ = true;
                } else if (attr_reading_ && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '-')) {
                    int lc = (c >= 'A' && c <= 'Z') ? c + 32 : c;
                    attr_token_ = hcomb(attr_token_ + 0x45, (uint64_t)lc);
                    if (attr_len_ < 31) ++attr_len_;
                } else if (c == '=' && attr_len_ > 0) {
                    attr_hash_ = attr_token_;
                    attr_reading_ = false;
                } else if (c == '"' || c == 39) attr_reading_ = false;
                if (c == '/') tag_selfclose_ = true;
            }
            if (c == '>') {
                if (tag_closing_) {
                    if (tag_depth_ > 0) --tag_depth_;
                } else if (!tag_selfclose_ && tag_len_ > 0 && tag_depth_ < 31) {
                    tag_stack_[tag_depth_++] = tag_token_;
                }
                cur_tag_ = tag_depth_ > 0 ? tag_stack_[tag_depth_ - 1] : 0;
                parent_tag_ = tag_depth_ > 1 ? tag_stack_[tag_depth_ - 2] : 0;
                in_tag_ = false;
            }
        }
        int cls = 0;
        switch (c) {
            case '(': cls = 1; break;
            case '[': cls = 2; break;
            case '{': cls = 3; break;
            case '<': cls = 4; break;
            default: break;
        }
        if (c == 0x9F && c2_ == 0xE2) cls = 0;  // handled via UTF-8 below
        if (c == 0xA8 && c2_ == 0x9F && c3_ == 0xE2) cls = 5;  // U+27E8 '⟨'
        if (c == '<' && !in_tag_) {
            in_tag_ = true;
            tag_reading_ = true;
            tag_closing_ = false;
            tag_selfclose_ = false;
            tag_token_ = 0;
            tag_len_ = 0;
            attr_token_ = 0;
            attr_len_ = 0;
            attr_reading_ = false;
        }
        if (cls) {
            if (depth_ < 31) {
                stack_[depth_] = (uint8_t)cls;
                stack_pos_[depth_] = pos_;
            }
            ++depth_;
        } else {
            int close = 0;
            switch (c) {
                case ')': close = 1; break;
                case ']': close = 2; break;
                case '}': close = 3; break;
                case '>': close = 4; break;
                default: break;
            }
            if (c == 0xA9 && c2_ == 0x9F && c3_ == 0xE2) close = 5;  // U+27E9 '⟩'
            if (close && depth_ > 0) --depth_;
        }
        top_open_cls_ = depth_ > 0 && depth_ <= 31 ? stack_[depth_ - 1] : 0;
        {
            uint64_t nh = (uint64_t)depth_;
            const int lim = std::min(depth_, 31);
            for (int q = std::max(0, lim - 4); q < lim; ++q) nh = nh * 8 + stack_[q];
            nest_hash_ = (uint32_t)(hmix(nh) >> 40);
        }
        if (c == '"') in_quote_ ^= 1;
    }
    inline void begin_byte() {
        c0_ = 1;
        bpos_ = 0;
        if (f_ & F_DMC) dmc_->prepare_byte();
        const uint32_t pos = pos_;
        for (int i = 0; i < norders_; ++i) {
            const int k = orders_[i];
            const uint64_t mk = (k >= 8) ? ~0ULL : ((1ULL << (8 * k)) - 1);
            uint64_t h;
            if (k <= 8 || (uint32_t)k > pos) {
                h = H(0x100 + k, c8_ & mk, (uint32_t)k > pos ? pos : 0);
            } else {
                uint64_t e = 0;
                for (int j = 9; j <= k; ++j) e = e * 0x100000001B3ULL + buf_[pos - j];
                h = H(0x100 + k, c8_, e);
            }
            cmN_.set(i, h);
        }
        const uint32_t col = pos - last_nl_;
        const uint32_t plen = last_nl_ - prev_nl_;
        const int above = (last_nl_ > 0 && col < plen) ? buf_[prev_nl_ + col] : 0;
        const int above1 = (last_nl_ > 0 && col + 1 < plen) ? buf_[prev_nl_ + col + 1] : 0;
        int j = 0;
        cmW_.set(j++, H(1, w0_));
        cmW_.set(j++, H(2, w0_, w1_));
        cmW_.set(j++, H(3, w0_, w1_, w2_));
        cmW_.set(j++, H(4, w0_, gap0_));
        cmW_.set(j++, H(5, text0_));
        cmW_.set(j++, H(6, w0_, w2_));
        cmW_.set(j++, H(7, col, c1_));
        cmW_.set(j++, H(8, above, c1_));
        cmW_.set(j++, H(9, above, col, c4_ & 0xffff));
        cmW_.set(j++, H(10, w1_, gap0_, w0_ == 0 ? 0 : 1));
        cmW_.set(j++, H(11, gap0_, w1_, w2_));
        cmW_.set(j++, H(12, indent_, w0_, in_indent_));
        if (f_ & F_WORDX) {
            const uint64_t wl = (uint64_t)std::min(wlen_, 7);
            cmW_.set(j++, H(20, w0_, c1_, w3_));
            cmW_.set(j++, H(21, w0_, c1_, w1_, w3_));
            cmW_.set(j++, H(22, w0_, gap1_, w1_, gap0_));
            cmW_.set(j++, H(23, c1_, gap0_, w1_, gap1_));
            cmW_.set(j++, H(24, ex0_, ex1_, ex2_, w0_));
            cmW_.set(j++, H(25, ex0_, w0_));
            cmW_.set(j++, H(26, keyword_, w0_, c1_));
            cmW_.set(j++, H(27, keyword_, gap0_));
            cmW_.set(j++, H(28, wl, mask2_ & 0xff, c1_));
            cmW_.set(j++, H(29, wl, mask2_ & 0xffff));
            cmW_.set(j++, H(30, pos >> 10, w0_));
            cmW_.set(j++, H(31, w0_, w1_, c1_, c2_));
            cmW_.set(j++, H(32, sym_, w0_, c1_));
            cmW_.set(j++, H(33, wfirst_, wl, w1_));
            cmW_.set(j++, H(34, w0_, w4_));
            cmW_.set(j++, H(35, gap0_, w2_, w1_ == 0));
        }
        if (f_ & F_LINE) {
            cmW_.set(j++, H(40, line_hash_));
            cmW_.set(j++, H(41, above, above1, c1_));
            cmW_.set(j++, H(42, col, plen, above));
            cmW_.set(j++, H(43, line_first_word_, col < 64 ? col : 64, c1_));
            cmW_.set(j++, H(44, indent_, prev_indent_, in_indent_ ? col : 1000 + std::min<uint32_t>(line_words_, 7)));
            cmW_.set(j++, H(45, line_first_word_, w0_, line_words_ < 8 ? line_words_ : 8));
            cmW_.set(j++, H(46, prev_indent_, w0_, w1_));
            const int above2 = (prev_nl_ > 0 && col < prev_nl_ - prev_nl2_) ? buf_[prev_nl2_ + col] : 0;
            cmW_.set(j++, H(47, above, above2, col));
        }
        int k = 0;
        if (f_ & F_IND) {
            const uint32_t i1 = ind1_[c1_];
            const uint32_t i2 = ind2_[c4_ & 0xffff];
            const uint32_t i3 = ind3_[(uint32_t)(hmix(c4_ & 0xffffff) >> 44)];
            cmX_.set(k++, H(50, c1_, i1 & 0xffff));
            cmX_.set(k++, H(51, c1_, i1 & 0xffffff));
            cmX_.set(k++, H(52, c4_ & 0xffff, i2 & 0xff));
            cmX_.set(k++, H(53, c4_ & 0xffff, i2 & 0xffff));
            cmX_.set(k++, H(54, c4_ & 0xffffff, i3 & 0xffff));
            cmX_.set(k++, H(55, c1_, i2 & 0xff, i1 & 0xff));
            const uint32_t wi = windx_[(uint32_t)(w1_ >> 46)];
            cmX_.set(k++, H(56, wi, w0_));
            cmX_.set(k++, H(57, wi, c1_, i1 & 0xff));
        }
        if (f_ & F_SPARSE) {
            cmX_.set(k++, H(60, c4_ & 0xff00));
            cmX_.set(k++, H(61, c4_ & 0xff0000));
            cmX_.set(k++, H(62, c4_ & 0xff000000));
            cmX_.set(k++, H(63, c4_ & 0xffff00));
            cmX_.set(k++, H(64, c4_ & 0xff00ff));
            cmX_.set(k++, H(65, c4_ & 0xffff0000));
            cmX_.set(k++, H(66, (c8_ >> 32) & 0xffffffff));
            cmX_.set(k++, H(67, c4_ & 0xdfdfdfdf));
        }
        if (f_ & F_NEST) {
            const uint32_t sp = depth_ > 0 && depth_ <= 31 ? stack_pos_[depth_ - 1] : 0;
            const int after_open = depth_ > 0 && depth_ <= 31 ? (int)std::min<uint32_t>(pos - sp, 15) : 0;
            cmX_.set(k++, H(70, depth_, top_open_cls_, c1_));
            cmX_.set(k++, H(71, depth_, top_open_cls_, w0_));
            cmX_.set(k++, H(72, top_open_cls_, after_open, c4_ & 0xffff));
            cmX_.set(k++, H(73, depth_ > 0 && depth_ <= 31 ? buf_[sp > 0 ? sp - 1 : 0] : 0, top_open_cls_, w0_, c1_));
            cmX_.set(k++, H(74, in_quote_, depth_, gap0_));
            cmX_.set(k++, H(75, depth_, indent_, w0_ == 0 ? c1_ : 256));
        }
        if (f_ & F_TEXTX) {
            const uint32_t wd = (wpos_[(uint32_t)(w0_ >> 46)] == 0 || w0_ == 0) ? 0 : (uint32_t)ilog2u(pos - wpos_[(uint32_t)(w0_ >> 46)]);
            cmX_.set(k++, H(90, cmask_ & 0xffffff));
            cmX_.set(k++, H(91, cmask_ & 0xfff, c1_));
            cmX_.set(k++, H(92, spaces_ & 0xffff, col_bucket(pos - last_nl_)));
            cmX_.set(k++, H(93, nest_hash_, c1_));
            cmX_.set(k++, H(94, nest_hash_, w0_));
            cmX_.set(k++, H(95, w0_, c1_, wd));
            cmX_.set(k++, H(96, num_hash_, num_len_, c1_));
            cmX_.set(k++, H(97, std::min<uint32_t>(pos - last_punct_, 15), std::min<uint32_t>(pos - last_upper_, 15), c1_, wlen_ ? 1 : 0));
            cmX_.set(k++, H(98, sent_first_, w0_, c1_));
            cmX_.set(k++, H(99, cmask_ & 0x3ffff, w0_ == 0 ? 0 : wfirst_));
        }
        if (f_ & F_GROUP) {
            const uint64_t c4m = c4_;
            cmX_.set(k++, H(110, g3_, g2_, g1_));
            cmX_.set(k++, H(111, g2_, g1_));
            cmX_.set(k++, H(112, g2_ & 0xffff, g1_));
            cmX_.set(k++, H(113, g1_));
            cmX_.set(k++, H(114, g1_ & 0xffff, g_collapsed_));
            cmX_.set(k++, H(115, g2_ & 0xffffff, g1_, c4m & 0xffff));
            cmX_.set(k++, H(116, g2_ & 0xff, g1_, c4m & 0xffffff));
            // chart: last 3 bytes seen when each char group occupied the previous position
            const uint32_t e = cgrp_;
            for (int q = 0; q < 8; ++q) {
                const uint32_t kk = chart_[q];
                cmX_.set(k++, H(120 + q, kk));
                cmX_.set(k++, H(130 + q, e & 0xffffff, kk & 0xffff));
            }
            cmX_.set(k++, H(140, (c4m << 8) & 0xff000000, ind_g2_[c1_]));
            cmX_.set(k++, H(141, (c4m << 8) & 0xff000000, ind_g3_[c4m & 0xffff]));
        }
        if (f_ & F_WORD2) {
            const uint64_t wl = (uint64_t)std::min(wlen_, 6);
            const uint32_t ht = tokhist_[(uint32_t)(cur_tok_ >> 46)];
            const uint32_t col = pos - last_nl_;
            const uint32_t plen = last_nl_ - prev_nl_;
            cmX_.set(k++, H(150, opened_, wl, grp8_ & 0xff));
            cmX_.set(k++, H(151, opened_, c1_, w0_ != 0));
            cmX_.set(k++, H(152, opened_, w0_));
            cmX_.set(k++, H(153, grp8_));
            cmX_.set(k++, H(154, grp8_, c1_));
            cmX_.set(k++, H(155, grp8_, c4_ & 0xffff));
            cmX_.set(k++, H(156, f4_ & 0xfff));
            cmX_.set(k++, H(157, f4_));
            cmX_.set(k++, H(158, wl, ht & 0xffff));
            cmX_.set(k++, H(159, wl, ht & 0xff, c1_));
            cmX_.set(k++, H(160, wl, ht & 0xff, c4_ & 0xffff));
            cmX_.set(k++, H(161, ht & 0xff, grp8_));
            cmX_.set(k++, H(162, ht & 0xffff, (uint32_t)grp8_));
            cmX_.set(k++, H(163, w0_, c1_, std::min<uint32_t>(wordgap_, 15), cmask_ & 0x1ff));
            cmX_.set(k++, H(164, col << 1 | (c1_ == ' ')));
            cmX_.set(k++, H(165, col, cmask_ & 0x1ff));
            cmX_.set(k++, H(166, col, plen));
            cmX_.set(k++, H(167, col, first_char_, grp8_ & 0xff));
            cmX_.set(k++, H(168, last_nl_));
            cmX_.set(k++, H(169, last_nl_, c1_));
            cmX_.set(k++, H(170, first_char_, c1_));
            cmX_.set(k++, H(171, line_first_word_, c1_));
            cmX_.set(k++, H(172, prev_line_hash_, col, grp8_ & 0xff));
            cmX_.set(k++, H(173, prev_line_hash_, line_hash_));
        }
        if (f_ & F_MMX) {
            const int eb = mm_.expected_byte();
            const int lq = std::min(mm_.lenq(), 3);
            cmX_.set(k++, H(80, eb, lq));
            cmX_.set(k++, H(81, eb, c1_, lq));
            cmX_.set(k++, H(82, eb, c4_ & 0xffff));
        }
        if (f_ & F_SPARSEX) {
            uint64_t cf = 0;
            for (int i = 0; i < 6; ++i) {
                uint32_t b = (uint32_t)((c8_ >> (8 * i)) & 255u);
                if (b >= 'A' && b <= 'Z') b += 32;
                cf |= (uint64_t)b << (8 * i);
            }
            const uint32_t om = (1u << prm_.sparse_obits) - 1u;
            const uint32_t wm = (1u << prm_.sparse_wbits) - 1u;
            uint32_t sid[SparseByteExpert::FEATURES];
            sid[0] = (uint32_t)c1_;
            sid[1] = (uint32_t)(c1_ | (c2_ << 8));
            sid[2] = (uint32_t)hmix((c8_ & 0xffffffu) ^ 0x6a09e667u) & om;
            sid[3] = (uint32_t)hmix((c8_ & 0xffffffffu) ^ 0xbb67ae85u) & om;
            sid[4] = (uint32_t)hmix((c8_ & 0xffffffffffULL) ^ 0x3c6ef372u) & om;
            sid[5] = (uint32_t)hmix((c8_ & 0xffffffffffffULL) ^ 0xa54ff53au) & om;
            sid[6] = (uint32_t)hmix(c8_ ^ 0x510e527fULL) & om;
            sid[7] = (uint32_t)hmix((cf & 0xffffffffu) ^ 0x1f83d9abu) & om;
            sid[8] = (uint32_t)hmix((cf & 0xffffffffffffULL) ^ 0x5be0cd19u) & om;
            sid[9] = (uint32_t)H(601, w0_, (uint64_t)std::min(wlen_, 15)) & wm;
            sid[10] = (uint32_t)H(602, w1_, (uint64_t)(w0_ == 0 ? 1 : 0)) & wm;
            sid[11] = (uint32_t)H(603, w0_, w1_) & wm;
            sid[12] = (uint32_t)H(604, w0_, w2_) & wm;
            sid[13] = (uint32_t)H(605, nest_hash_, (uint64_t)depth_, (uint64_t)top_open_cls_, (uint64_t)in_quote_) & wm;
            sid[14] = (uint32_t)H(606, line_first_word_, (uint64_t)col_bucket(pos - last_nl_), (uint64_t)std::min(indent_, 31), cmask_ & 0x1ff) & wm;
            sid[15] = (uint32_t)H(607, (uint64_t)(mm_.expected_byte() + 1), (uint64_t)std::min(mm_.lenq(), 15), (uint64_t)c1_) & wm;
            sparsex_.prepare(sid, SparseByteExpert::FEATURES);
        }
        if (f_ & F_PPM) ppmd_->prepare(pos);
        cmN_.begin_byte();
        cmW_.begin_byte();
        if (nX_) cmX_.begin_byte();
    }

    const uint8_t *buf_;
    uint8_t *wout_ = nullptr;
    [[maybe_unused]] uint32_t len_;
    Params prm_;
    uint32_t f_;
    uint32_t pos_ = 0;
    int bpos_ = 0, c0_ = 1;
    int c1_ = 0, c2_ = 0, c3_ = 0;
    uint32_t c4_ = 0;
    uint64_t c8_ = 0;
    int orders_[32];
    int norders_ = 0, nW_ = 0, nX_ = 0, nsets_ = 0;
    ContextMap cmN_, cmW_, cmX_;
    DualRate o0_, o1_;
    MatchModel mm_;
    std::unique_ptr<TcmPpmd> ppmd_;
    std::unique_ptr<DmcModel> dmc_;
    SparseByteExpert sparsex_;
    Lstm lstm_;
    Lstm2 lstm2_;
    APM2 lapm1_, lapm2_;
    uint32_t lmiss_ = 0;
    int lsel_ = 0;
    Mixer mx_;
    Mixer3 mx3_;
    APM a0_, a1_, a2_, a3_, b0_, b1_, b2_, b3_;
    APM2 s0_, s1_, s2_, s3_, s4_, s5_, s6_;
    CountCal cA_, cB_;
    std::vector<uint32_t> ind1_, ind2_, ind3_, windx_;
    uint64_t w0_ = 0, w1_ = 0, w2_ = 0, w3_ = 0, w4_ = 0, gap0_ = 0, gap1_ = 0, text0_ = 0;
    uint64_t ex0_ = 0, ex1_ = 0, ex2_ = 0, keyword_ = 0, sym_ = 0;
    uint64_t line_hash_ = 0, line_first_word_ = 0;
    uint32_t line_words_ = 0;
    uint32_t mask2_ = 0;
    uint8_t wfirst_ = 0;
    int wlen_ = 0, wlen0_last_ = 0;
    bool prev_was_word_ = false, lead_held_ = false;
    int pend_lead_ = 0;
    uint32_t last_nl_ = 0, prev_nl_ = 0, prev_nl2_ = 0;
    int indent_ = 0, prev_indent_ = 0;
    bool in_indent_ = true;
    int depth_ = 0, top_open_cls_ = 0, in_quote_ = 0;
    bool in_tag_ = false, tag_reading_ = false, tag_closing_ = false, tag_selfclose_ = false, attr_reading_ = false;
    int tag_len_ = 0, attr_len_ = 0, tag_depth_ = 0;
    uint64_t tag_token_ = 0, attr_token_ = 0, attr_hash_ = 0, cur_tag_ = 0, parent_tag_ = 0;
    uint64_t tag_stack_[31]{};
    uint8_t stack_[32] = {};
    uint32_t stack_pos_[32] = {};
    int miss3_ = 0;
    // text-structure state
    uint32_t cmask_ = 0, spaces_ = 0, nest_hash_ = 0;
    uint32_t last_punct_ = 0, last_upper_ = 0;
    uint64_t num_hash_ = 0, sent_first_ = 0;
    int num_len_ = 0;
    bool sent_pending_ = true;
    std::vector<uint32_t> wpos_;
    std::vector<uint32_t> tokhist_;
    uint64_t cur_tok_ = 0, prev_tok_ = 0, grp8_ = 0, prev_line_hash_ = 0;
    uint32_t f4_ = 0, wordgap_ = 0;
    int opened_ = 0;
    uint8_t first_char_ = 0;
    uint32_t g1_ = 0, g2_ = 0, g3_ = 0, cgrp_ = 0;
    bool g_collapsed_ = false;
    uint32_t chart_[8] = {};
    uint8_t ind_g2_[256] = {};
    std::vector<uint8_t> ind_g3_ = std::vector<uint8_t>(65536, 0);
    static inline int ilog2u(uint32_t v) { return v ? 31 - __builtin_clz(v) : 0; }
    static inline uint32_t col_bucket(uint32_t c) { return c < 16 ? c : 16 + std::min<uint32_t>(ilog2u(c), 15); }
};

// ---------------------------------------------------------------------------
// Binary arithmetic coder (32-bit, 16-bit probabilities; p = P(bit==1)).
// ---------------------------------------------------------------------------
class Encoder {
public:
    explicit Encoder(std::vector<uint8_t> &out) : out_(out) {}
    inline void encode(int bit, uint32_t p16) {
        const uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        if (bit) x2_ = xmid;
        else x1_ = xmid + 1;
        while (((x1_ ^ x2_) & 0xFF000000u) == 0u) {
            out_.push_back((uint8_t)(x2_ >> 24));
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xFFu;
        }
    }
    void finish() {
        for (int i = 0; i < 4; ++i) {
            out_.push_back((uint8_t)(x1_ >> 24));
            x1_ <<= 8;
        }
    }

private:
    std::vector<uint8_t> &out_;
    uint32_t x1_ = 0, x2_ = 0xFFFFFFFFu;
};

class Decoder {
public:
    Decoder(const uint8_t *d, size_t n) : d_(d), n_(n) {
        for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | rd();
    }
    inline int decode(uint32_t p16) {
        const uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        const int bit = x_ <= xmid;
        if (bit) x2_ = xmid;
        else x1_ = xmid + 1;
        while (((x1_ ^ x2_) & 0xFF000000u) == 0u) {
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xFFu;
            x_ = (x_ << 8) | rd();
        }
        return bit;
    }

private:
    inline uint32_t rd() { return i_ < n_ ? d_[i_++] : 0; }
    const uint8_t *d_;
    size_t n_, i_ = 0;
    uint32_t x1_ = 0, x2_ = 0xFFFFFFFFu, x_ = 0;
};

inline std::vector<uint8_t> compress(const uint8_t *in, uint32_t n, const Params &prm = Params(),
                                     std::vector<float> *costs = nullptr) {
    std::vector<uint8_t> out;
    out.reserve(n / 3 + 16);
    auto pr = std::make_unique<Predictor>(in, n, prm);
    Encoder enc(out);
    if (costs) costs->assign(n, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        const int c = in[i];
        double cb = 0;
        for (int b = 7; b >= 0; --b) {
            const int y = (c >> b) & 1;
            const int p = pr->p();
            if (costs) cb -= std::log2((y ? p : 65536 - p) / 65536.0);
            enc.encode(y, (uint32_t)p);
            pr->update(y);
        }
        if (costs) (*costs)[i] = (float)cb;
    }
    enc.finish();
    return out;
}

inline bool decompress(const uint8_t *cmp, size_t cn, uint8_t *out, uint32_t n, const Params &prm = Params()) {
    auto pr = std::make_unique<Predictor>(out, n, prm);
    pr->set_output(out);
    Decoder dec(cmp, cn);
    for (uint32_t i = 0; i < n; ++i) {
        int c = 0;
        for (int b = 0; b < 8; ++b) {
            const int y = dec.decode((uint32_t)pr->p());
            pr->update(y);
            c = (c << 1) | y;
        }
        (void)c;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Container used by pipr --mode max: "PTCM" | ver | lstm L | lstm H (u16) |
// lstm T (u16) | raw size (u64) | arithmetic-coded payload.
// ---------------------------------------------------------------------------
static constexpr uint8_t CONTAINER_VERSION = 2;

inline Params max_profile(uint64_t raw_size, int lstm_layers, int lstm_hidden, int lstm_horizon) {
    Params p;
    p.feat = F_WORDX | F_IND | F_SPARSE | F_NEST | F_LINE | F_MMX | F_MIXX | F_LSTM | F_MIX3 | F_TEXTX |
             F_GROUP | F_WORD2 | F_MIXY | F_PPM;
    int hb = 16;
    while (hb < 22 && ((uint64_t)1 << hb) < raw_size * 4) ++hb;
    p.cm_log2 = hb;
    p.cmw_log2 = hb;
    p.cmx_log2 = hb;
    p.sm_lim = p.run_lim = p.bh_lim = 1023;
    p.ishift = 2;
    p.m3_lr1hi = 160;
    p.m3_lr1lo = 40;
    p.m3_lr2hi = 8;
    p.m3_lr2lo = 3;
    p.m3_lr3hi = 4;
    p.m3_lr3lo = 2;
    p.final_mode = 1;
    p.lstm_ver = 2;
    p.lstm_layers = lstm_layers;
    p.lstm_hidden = lstm_hidden;
    p.lstm_horizon = lstm_horizon;
    p.lstm_lr = 1.0f;
    if (lstm_layers == 0) p.feat &= ~F_LSTM;
    return p;
}

// Heuristic gate: plain text / source code (ASCII + valid UTF-8, no NULs).
inline bool text_like(const uint8_t *d, size_t n) {
    if (n < 4096) return false;
    size_t good = 0, bad = 0;
    for (size_t i = 0; i < n;) {
        const uint8_t c = d[i];
        if (c == 0) return false;
        if (c == 9 || c == 10 || c == 13 || (c >= 32 && c < 127)) {
            ++good;
            ++i;
            continue;
        }
        int k = c >= 0xF0 && c <= 0xF4 ? 4 : c >= 0xE0 ? 3 : c >= 0xC2 && c < 0xE0 ? 2 : 0;
        if (k == 0 || i + k > n) {
            ++bad;
            ++i;
            continue;
        }
        bool ok = true;
        for (int j = 1; j < k; ++j) ok = ok && (d[i + j] & 0xC0) == 0x80;
        if (ok) {
            good += k;
            i += k;
        } else {
            ++bad;
            ++i;
        }
    }
    return bad * 200 <= n && good * 100 >= n * 97;
}

inline std::vector<uint8_t> container_compress(const uint8_t *in, size_t n, int lstm_layers = 2,
                                               int lstm_hidden = 160, int lstm_horizon = 64) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'P', 'T', 'C', 'M', CONTAINER_VERSION, (uint8_t)lstm_layers});
    out.push_back((uint8_t)(lstm_hidden & 255));
    out.push_back((uint8_t)(lstm_hidden >> 8));
    out.push_back((uint8_t)(lstm_horizon & 255));
    out.push_back((uint8_t)(lstm_horizon >> 8));
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t)((uint64_t)n >> (8 * i)));
    const Params prm = max_profile(n, lstm_layers, lstm_hidden, lstm_horizon);
    std::vector<uint8_t> body = compress(in, (uint32_t)n, prm);
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

inline bool is_container(const uint8_t *d, size_t n) {
    return n >= 18 && d[0] == 'P' && d[1] == 'T' && d[2] == 'C' && d[3] == 'M';
}

inline bool container_decompress(const uint8_t *d, size_t n, std::vector<uint8_t> &out, std::string &err) {
    if (!is_container(d, n)) {
        err = "not a PTCM stream";
        return false;
    }
    if (d[4] != CONTAINER_VERSION) {
        err = "unsupported PTCM version";
        return false;
    }
    const int L = d[5];
    const int H = d[6] | (d[7] << 8);
    const int Tz = d[8] | (d[9] << 8);
    uint64_t raw = 0;
    for (int i = 0; i < 8; ++i) raw |= (uint64_t)d[10 + i] << (8 * i);
    if (L > 2 || H > 512 || (H & 3) != 0 || Tz > 1000 || (L > 0 && (H < 8 || Tz < 4)) || raw > (1ULL << 32) - 1) {
        err = "invalid PTCM header";
        return false;
    }
    out.assign((size_t)raw, 0);
    const Params prm = max_profile(raw, L, H, Tz);
    return decompress(d + 18, n - 18, out.data(), (uint32_t)raw, prm);
}

}  // namespace pipr_tcm
