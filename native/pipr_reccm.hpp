// pipr_reccm.hpp - column-aware context mixing for fixed-length binary records.
//
// For data that is a table of R-byte records (database dumps, telemetry,
// binary logs) the dominant costs are (a) the probability floor on bytes that
// are fully determined by the previous record (counters, constants, copies of
// other fields) and (b) mixing noise on genuinely random fields.  This model
// predicts each byte with contexts keyed by its column: order-0 per column, the
// byte above (same column, previous record), the bytes above-left/right (for
// carries in multi-byte integers), the record-internal source columns that best
// explain this column (inferred by the encoder and transmitted), and the
// previous bytes of the record.  Probabilities are kept at 32-bit precision and
// mixed in a wide (+-12 logit) domain so deterministic columns cost almost
// nothing; mixer weights are selected by column.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifndef PIPR_RCM_LIMIT
#define PIPR_RCM_LIMIT 1023
#endif
#ifndef PIPR_RCM_LR
#define PIPR_RCM_LR 7
#endif
#ifndef PIPR_RCM_APMW
#define PIPR_RCM_APMW 2
#endif
#ifndef PIPR_RCM_O0A
#define PIPR_RCM_O0A 64
#endif
#ifndef PIPR_RCM_EXPW
#define PIPR_RCM_EXPW 8
#endif
#ifndef PIPR_RCM_WSEL
#define PIPR_RCM_WSEL 1
#endif
#ifndef PIPR_RCM_WARM
#define PIPR_RCM_WARM 1
#endif
#ifndef PIPR_RCM_EPRIOR
#define PIPR_RCM_EPRIOR 1
#endif

namespace pipr_reccm {

static constexpr int LMAX = 3071;  // logit domain: units of 1/256 nat, +-12 nats

struct Tables {
    std::vector<uint16_t> squash;  // index L + LMAX -> p16 in [1, 65535]
    std::vector<int16_t> stretch;  // p16 -> L
    std::array<uint32_t, 1025> recip{};
    Tables() : squash(2 * LMAX + 1), stretch(65536) {
        for (int L = -LMAX; L <= LMAX; ++L) {
            double p = 1.0 / (1.0 + std::exp(-L / 256.0));
            int v = (int)std::lround(p * 65536.0);
            squash[(size_t)(L + LMAX)] = (uint16_t)std::min(65535, std::max(1, v));
        }
        for (int p = 0; p < 65536; ++p) {
            double q = std::min(65535.5, std::max(0.5, (double)p)) / 65536.0;
            double L = std::log(q / (1.0 - q)) * 256.0;
            int v = (int)std::lround(L);
            stretch[(size_t)p] = (int16_t)std::min(LMAX, std::max(-LMAX, v));
        }
        for (int n = 0; n <= 1024; ++n) recip[(size_t)n] = (uint32_t)(4294967296.0 / (n + 1.5) / 2.0);
    }
};
inline const Tables &tables() {
    static const Tables T;
    return T;
}
inline int squash16(int L) noexcept {
    if (L > LMAX) L = LMAX;
    if (L < -LMAX) L = -LMAX;
    return tables().squash[(size_t)(L + LMAX)];
}

inline uint32_t mix32(uint32_t a, uint32_t b) noexcept {
    uint32_t h = (a ^ 0x9E3779B9u) * 0x85EBCA6Bu;
    h ^= b + 0x7F4A7C15u + (h << 6) + (h >> 2);
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h;
}

// A little-endian integer field that advances by a constant step per record,
// modulo `mod` (0 = natural 2^(8w) wrap): counters, ids, sequence numbers.
struct Field {
    uint16_t off = 0;
    uint8_t w = 0;       // 2 or 4 bytes
    uint32_t step = 0;
    uint32_t mod = 0;
};

struct Schema {
    uint32_t R = 0;
    std::vector<uint16_t> src1, src2;  // per column: in-record source column (0xffff = none)
    std::vector<Field> fields;
};

inline uint32_t field_value(const uint8_t *p, uint32_t w) noexcept {
    uint32_t v = 0;
    for (uint32_t k = w; k-- > 0;) v = (v << 8) | p[k];
    return v;
}

inline uint32_t field_next(const Field &f, uint32_t prev) noexcept {
    const uint64_t lim = f.mod ? (uint64_t)f.mod : (f.w == 4 ? (1ull << 32) : (1ull << (8 * f.w)));
    return (uint32_t)(((uint64_t)prev + f.step) % lim);
}

// Encoder-side search for arithmetic-progression fields (greedy, non-overlapping).
inline void infer_fields(const uint8_t *d, size_t n, Schema &s) {
    const uint32_t R = s.R;
    s.fields.clear();
    if (R < 2 || R > 64) return;
    const size_t rows = std::min<size_t>(n / R, 8192);
    if (rows < 32) return;
    std::vector<uint8_t> used(R, 0);
    for (uint32_t w : {4u, 2u}) {
        for (uint32_t off = 0; off + w <= R; ++off) {
            bool clash = false;
            for (uint32_t k = 0; k < w; ++k) clash = clash || used[off + k];
            if (clash) continue;
            // most frequent step and largest value
            std::vector<std::pair<uint32_t, uint32_t>> steps;  // (step, count) small table
            uint32_t vmax = 0;
            uint32_t prev = field_value(d + off, w);
            const uint64_t nat = w == 4 ? (1ull << 32) : (1ull << (8 * w));
            for (size_t r = 1; r < rows; ++r) {
                const uint32_t v = field_value(d + r * R + off, w);
                vmax = std::max(vmax, v);
                const uint32_t st = (uint32_t)(((uint64_t)v + nat - prev) % nat);
                bool found = false;
                for (auto &e : steps) if (e.first == st) { ++e.second; found = true; break; }
                if (!found && steps.size() < 16) steps.push_back({st, 1});
                prev = v;
            }
            uint32_t best = 0, bc = 0;
            for (auto &e : steps) if (e.second > bc) { bc = e.second; best = e.first; }
            // the least significant byte must move: otherwise the field is
            // misaligned (a constant prefix glued to the real counter)
            if (best == 0 || (best & 0xffu) == 0 || bc * 10 < (rows - 1) * 9) continue;
            Field cand;
            cand.off = (uint16_t)off;
            cand.w = (uint8_t)w;
            cand.step = best;
            uint32_t hits_nat = 0, hits_mod = 0;
            Field fm = cand;
            fm.mod = (uint64_t)vmax + 1 < nat ? vmax + 1 : 0;
            prev = field_value(d + off, w);
            for (size_t r = 1; r < rows; ++r) {
                const uint32_t v = field_value(d + r * R + off, w);
                hits_nat += field_next(cand, prev) == v;
                hits_mod += field_next(fm, prev) == v;
                prev = v;
            }
            const Field &pick = hits_mod > hits_nat ? fm : cand;
            if (std::max(hits_mod, hits_nat) * 100 < (rows - 1) * 98) continue;
            s.fields.push_back(pick);
            for (uint32_t k = 0; k < w; ++k) used[off + k] = 1;
            if (s.fields.size() >= 16) return;
        }
    }
}

// Exact integer log2 in Q16 for 1..65536 (no floating point: the decoder
// re-derives the schema from decoded data, so this must be bit-identical on
// every platform).
struct ILog {
    std::vector<uint32_t> t;
    ILog() : t(65537, 0) {
        for (uint32_t v = 1; v <= 65536; ++v) {
            const uint32_t e = 31u - (uint32_t)__builtin_clz(v);
            unsigned __int128 x = ((unsigned __int128)v << 32) >> e;  // Q32 in [1, 2)
            uint32_t frac = 0;
            for (int i = 0; i < 16; ++i) {
                x = (x * x) >> 32;
                frac <<= 1;
                if (x >= ((unsigned __int128)2 << 32)) { x >>= 1; frac |= 1; }
            }
            t[v] = (e << 16) | frac;
        }
    }
};
inline const ILog &ilog() {
    static const ILog L;
    return L;
}

// Inference of the in-record source columns (minimum conditional entropy) and
// of progression fields from the first rows of `d`.  Pure integer arithmetic.
inline Schema infer_schema(const uint8_t *d, size_t n, uint32_t R, size_t min_rows = 64) {
    Schema s;
    s.R = R;
    s.src1.assign(R, 0xffff);
    s.src2.assign(R, 0xffff);
    if (R < 2 || R > 64) return s;
    const size_t rows = std::min<size_t>(n / R, 4096);
    if (rows < min_rows) return s;
    const std::vector<uint32_t> &L = ilog().t;
    std::vector<uint32_t> cnt(65536, 0);
    std::vector<uint16_t> touched;
    touched.reserve(rows);
    std::array<uint32_t, 256> margin{};
    for (uint32_t j = 1; j < R; ++j) {
        int64_t best = INT64_MAX, second = INT64_MAX;
        uint16_t b1 = 0xffff, b2 = 0xffff;
        for (uint32_t c = 0; c < j; ++c) {
            // conditional entropy H(col j | col c) * rows, Q16 bits; ties
            // (common with few rows, where any all-distinct column "explains"
            // everything) are broken towards exact copies
            margin.fill(0);
            touched.clear();
            uint32_t copies = 0;
            for (size_t r = 0; r < rows; ++r) {
                const uint8_t x = d[r * R + c], y = d[r * R + j];
                const uint16_t key = (uint16_t)((uint32_t)x << 8 | y);
                if (cnt[key]++ == 0) touched.push_back(key);
                ++margin[x];
                copies += x == y;
            }
            int64_t h = (int64_t)(rows - copies);
            for (uint32_t x = 0; x < 256; ++x) if (margin[x]) h += (int64_t)margin[x] * L[margin[x]];
            for (uint16_t key : touched) {
                const uint32_t k = cnt[key];
                h -= (int64_t)k * L[k];
                cnt[key] = 0;
            }
            if (h < best) { second = best; b2 = b1; best = h; b1 = (uint16_t)c; }
            else if (h < second) { second = h; b2 = (uint16_t)c; }
        }
        s.src1[j] = b1;
        s.src2[j] = b2;
    }
    infer_fields(d, n, s);
    return s;
}

class RecModel {
public:
    static constexpr int NCTX = 11;
    static constexpr int NEXP = 8;
    static constexpr int NIN = NCTX + NEXP + 1;
    static constexpr int TBITS = 22;
    static constexpr int IBITS = 20;

    explicit RecModel(const Schema &s) : sc_(s), tab_(1u << TBITS), w_((size_t)s.R * 8 * NIN, 0) {
        for (auto &e : tab_) e = Slot{1u << 31, 0, 0};
        succ_.assign(1u << IBITS, 0);
        evalid_.fill(true);
        colfield_.assign(s.R, -1);
        for (size_t f = 0; f < s.fields.size(); ++f)
            for (uint32_t k = 0; k < s.fields[f].w; ++k)
                if (s.fields[f].off + k < s.R && colfield_[s.fields[f].off + k] < 0) colfield_[s.fields[f].off + k] = (int)f;
        esm_.assign((size_t)s.R * NEXP * 8 * 2, Slot{1u << 31, 0, 0});
        if (PIPR_RCM_EPRIOR) {
            // experts start mildly trusted: as if 3 of 3 earlier predictions held
            for (size_t i = 0; i < esm_.size(); ++i) esm_[i] = Slot{(i & 1) ? 0xF0000000u : 0x10000000u, 3, 0};
        }
        o0_.assign((size_t)s.R * 256, O0{});
        for (size_t i = 0; i < w_.size(); ++i) { const size_t k = i % NIN; w_[i] = k == 0 ? 0 : (k > (size_t)NCTX ? (1 << 16) * PIPR_RCM_EXPW / 16 : (1 << 16) / 8); }
        apm2_.assign((size_t)s.R * 8 * 27 * 33, 0);
        for (size_t c = 0; c < (size_t)s.R * 8 * 27; ++c)
            for (int j = 0; j < 33; ++j) apm2_[c * 33 + (size_t)j] = (uint32_t)squash16((j - 16) * (LMAX / 16)) << 16;
        apm_.assign((size_t)s.R * 256 * 33, 0);
        for (size_t c = 0; c < (size_t)s.R * 256; ++c)
            for (int j = 0; j < 33; ++j) apm_[c * 33 + (size_t)j] = (uint32_t)squash16((j - 16) * (LMAX / 16)) << 16;
    }

    // Causal mode: no side information.  The schema (source columns, fields)
    // is re-inferred from already-coded records at checkpoints, and the
    // per-(column, bit) candidate is the one with the lowest cost so far.
    static Schema empty_schema(uint32_t R) {
        Schema s;
        s.R = R;
        s.src1.assign(R, 0xffff);
        s.src2.assign(R, 0xffff);
        return s;
    }
    explicit RecModel(uint32_t R) : RecModel(empty_schema(R)) {
        causal_ = true;
        choice_own_.assign((size_t)R * 8, 1);
        cost_.assign((size_t)R * 8 * NCAND, 0);
    }

    inline void refresh_schema(const uint8_t *buf, size_t n) {
        Schema s = infer_schema(buf, n, sc_.R, 16);
        sc_.src1 = std::move(s.src1);
        sc_.src2 = std::move(s.src2);
        sc_.fields = std::move(s.fields);
        std::fill(colfield_.begin(), colfield_.end(), -1);
        for (size_t f = 0; f < sc_.fields.size(); ++f)
            for (uint32_t k = 0; k < sc_.fields[f].w; ++k)
                if (sc_.fields[f].off + k < sc_.R && colfield_[sc_.fields[f].off + k] < 0) colfield_[sc_.fields[f].off + k] = (int)f;
    }

    inline void refresh_choices() noexcept {
        for (size_t i = 0; i < choice_own_.size(); ++i) {
            uint8_t best = 0;
            for (int k = 1; k < NCAND; ++k)
                if (cost_[i * NCAND + (size_t)k] < cost_[i * NCAND + best]) best = (uint8_t)k;
            choice_own_[i] = best;
        }
    }

    // Must be called before each byte with the whole buffer and position.
    inline void begin_byte(const uint8_t *buf, size_t pos) noexcept {
        const uint32_t R = sc_.R;
        const uint32_t col = (uint32_t)(pos % R);
        col_ = col;
        if (causal_ && col == 0 && pos > 0) {
            const size_t r = pos / R;
            if (r == 16 || r == 64 || r == 256 || r == 1024 || r == 4096) refresh_schema(buf, pos);
            if ((r >= 64 && (r & (r - 1)) == 0) || (r % 4096) == 0) refresh_choices();
        }
        auto at = [&](size_t back) -> uint32_t { return back <= pos ? buf[pos - back] : 0u; };
        const uint32_t N = at(R), NN = at(2 * R), NL = (col > 0) ? at(R + 1) : 0, NR = (col + 1 < R) ? at(R - 1) : 0;
        const uint32_t c1 = col > 0 ? at(1) : 0, c2 = col > 1 ? at(2) : 0;
        const uint32_t s1 = sc_.src1[col] != 0xffff ? at(col - sc_.src1[col]) : 0;
        const uint32_t s2 = sc_.src2[col] != 0xffff ? at(col - sc_.src2[col]) : 0;
        const uint32_t base = col * 0x01000193u;
        uint32_t k = 0;
        auto H = [&](uint32_t v) { return mix32(base + (++k) * 0x9E3779B1u, v); };
        hb_[0] = H(0);
        hb_[1] = H(N);
        hb_[2] = H(N | NN << 8);
        hb_[3] = H(N | NL << 8 | c1 << 16);
        hb_[4] = H(c1);
        hb_[5] = H(c1 | c2 << 8);
        hb_[6] = H(s1);
        hb_[7] = H(s1 | s2 << 8);
        hb_[8] = H(N | c1 << 8);
        hb_[9] = H(N | NR << 8);
        hb_[10] = H(N | s1 << 8 | (c1 < NL ? 1u << 16 : 0u));
        // value-independent predicted-byte experts
        exp_[0] = N;
        exp_[1] = (2 * N - NN) & 0xffu;
        exp_[2] = (N + (col > 0 && c1 < NL ? 1u : 0u)) & 0xffu;
        exp_[3] = s1;
        exp_[4] = c1;
        // indirect experts: what this column held the last time the same
        // neighbourhood was seen (learns wraps and other value transitions)
        ik_[0] = mix32(base ^ 0x51ED270Bu, N | NR << 8 | NL << 16) & ((1u << IBITS) - 1);
        ik_[1] = mix32(base ^ 0xA3B195D7u, N | c1 << 8 | s1 << 16) & ((1u << IBITS) - 1);
        for (int e = 0; e < 2; ++e) {
            const uint16_t v = succ_[ik_[e]];
            exp_[5 + e] = v ? (uint32_t)(v - 1) : 0;
            evalid_[5 + e] = v != 0;
        }
        // arithmetic-progression field expert (transmitted step/modulus)
        evalid_[7] = false;
        exp_[7] = 0;
        if (colfield_[col] >= 0) {
            const Field &f = sc_.fields[(size_t)colfield_[col]];
            const uint32_t kb = col - f.off;
            if (pos >= (size_t)R + kb) {
                const uint32_t prev = field_value(buf + (pos - R - kb), f.w);
                exp_[7] = (field_next(f, prev) >> (8 * kb)) & 0xffu;
                evalid_[7] = true;
            }
        }
        c0_ = 1;
        bits_ = 0;
    }

    inline uint16_t predict() noexcept {
        const Tables &T = tables();
        int64_t acc = 0;
        const int32_t *w = &w_[wsel() * NIN];
        in_[0] = 256;
        acc += (int64_t)256 * w[0];
        for (int i = 0; i < NCTX; ++i) {
            uint32_t h = hb_[i] ^ (c0_ * 0x2C1B3C6Du);
            h ^= h >> 15;
            h *= 0x297A2D39u;
            h ^= h >> 13;
            const uint32_t idx = h & ((1u << TBITS) - 1);
            const uint16_t chk = (uint16_t)(h >> 16);
            Slot &s = tab_[idx];
            if (s.chk != chk) s = Slot{1u << 31, 0, chk};
            slot_[i] = idx;
            const int L = s.n ? T.stretch[s.p >> 16] : 0;
            in_[i + 1] = L;
            acc += (int64_t)L * w[i + 1];
        }
        const uint32_t done = c0_ & ((1u << bits_) - 1u);
        for (int e = 0; e < NEXP; ++e) {
            int L = 0;
            eidx_[e] = -1;
            if (evalid_[(size_t)e] && (exp_[e] >> (8 - bits_)) == done) {
                const uint32_t eb = (exp_[e] >> (7 - bits_)) & 1u;
                eidx_[e] = (int)((((size_t)col_ * NEXP + (size_t)e) * 8 + (size_t)bits_) * 2 + eb);
                const Slot &s = esm_[(size_t)eidx_[e]];
                L = s.n ? T.stretch[s.p >> 16] : 0;
            }
            in_[NCTX + 1 + e] = L;
            acc += (int64_t)L * w[NCTX + 1 + e];
        }
        int L = (int)(acc >> 16);
        if (L > LMAX) L = LMAX;
        if (L < -LMAX) L = -LMAX;
        lmix_ = L;
        pmix_ = squash16(L);
        // 32-bit APM on (column, partial byte)
        const int s = L + LMAX;  // 0..6142
        const int step = (2 * LMAX + 1 + 31) / 32;
        const int lo = s / step, wgt = s % step;
        aidx_ = ((size_t)col_ * 256 + c0_) * 33 + (size_t)lo;
        awt_ = (wgt * 256) / step;
        const uint64_t pa32 = ((uint64_t)apm_[aidx_] * (uint64_t)(256 - awt_) + (uint64_t)apm_[aidx_ + 1] * (uint64_t)awt_) >> 8;
        const int pa = (int)(pa32 >> 16);
        int p = (pmix_ * (4 - PIPR_RCM_APMW) + pa * PIPR_RCM_APMW) >> 2;
        if (p < 1) p = 1;
        if (p > 65535) p = 65535;
        // strong-prior order-0 alternative
        const O0 &o = o0_[(size_t)col_ * 256 + c0_];
        uint32_t q = (uint32_t)(((uint64_t)(o.n1 + PIPR_RCM_O0A) << 16) / (o.n0 + o.n1 + 2 * PIPR_RCM_O0A));
        if (q < 1) q = 1;
        if (q > 65535) q = 65535;
        // APM keyed by the agreement pattern of the linear and indirect experts
        // (resolves wraps where confident experts disagree)
        uint32_t pat = 0;
        for (int e : {1, 5, 6}) {
            uint32_t st = 0;
            if (evalid_[(size_t)e] && (exp_[e] >> (8 - bits_)) == done) st = 1 + ((exp_[e] >> (7 - bits_)) & 1u);
            pat = pat * 3 + st;
        }
        bidx_ = (((size_t)col_ * 8 + (size_t)bits_) * 27 + pat) * 33 + (size_t)lo;
        const uint64_t pb32 = ((uint64_t)apm2_[bidx_] * (uint64_t)(256 - awt_) + (uint64_t)apm2_[bidx_ + 1] * (uint64_t)awt_) >> 8;
        int pb = ((int)(pb32 >> 16) + pmix_) >> 1;
        if (pb < 1) pb = 1;
        if (pb > 65535) pb = 65535;
        cand_[0] = (uint16_t)std::min(65535, std::max(1, pmix_));
        cand_[1] = (uint16_t)p;
        cand_[2] = (uint16_t)q;
        cand_[3] = 32768;  // incompressible field bits
        cand_[4] = (uint16_t)pb;
        cand_[5] = (uint16_t)std::min<uint64_t>(65535, std::max<uint64_t>(1, pb32 >> 16));
        const size_t ci = (size_t)col_ * 8 + (size_t)bits_;
        if (causal_) return cand_[choice_own_[ci]];
        // explicit mode: the encoder chose one candidate per (column, bit)
        return cand_[choice_ ? choice_[ci] : 1];
    }

    static constexpr int NCAND = 6;
    inline size_t wsel() const noexcept {
        return PIPR_RCM_WSEL == 1 ? (size_t)col_ * 8 : ((size_t)col_ * 8 + (size_t)bits_);
    }
    inline uint16_t cand(int k) const noexcept { return cand_[k]; }
    inline void set_choices(const uint8_t *c) noexcept { choice_ = c; }

    inline void update(int bit) noexcept {
        const Tables &T = tables();
        const uint64_t target = bit ? 0xFFFFFFFFull : 0ull;
        if (causal_) {
            const std::vector<uint32_t> &LG = ilog().t;
            const size_t ci = ((size_t)col_ * 8 + (size_t)bits_) * NCAND;
            for (int k = 0; k < NCAND; ++k) {
                const uint32_t q = bit ? cand_[(size_t)k] : 65536u - cand_[(size_t)k];
                cost_[ci + (size_t)k] += (16u << 16) - LG[q];
            }
        }
        for (int i = 0; i < NCTX; ++i) {
            Slot &s = tab_[slot_[i]];
            const int64_t diff = (int64_t)target - (int64_t)s.p;
            s.p = (uint32_t)((int64_t)s.p + ((diff * (int64_t)T.recip[s.n]) >> 31));
            if (s.n < PIPR_RCM_LIMIT) ++s.n;
        }
        for (int e = 0; e < NEXP; ++e) {
            if (eidx_[e] < 0) continue;
            Slot &s = esm_[(size_t)eidx_[e]];
            const int64_t diff = (int64_t)target - (int64_t)s.p;
            s.p = (uint32_t)((int64_t)s.p + ((diff * (int64_t)T.recip[s.n]) >> 31));
            if (s.n < PIPR_RCM_LIMIT) ++s.n;
        }
        const int warm = PIPR_RCM_WARM && nbytes_ < (uint64_t)sc_.R * 256 ? (nbytes_ < (uint64_t)sc_.R * 64 ? 4 : 2) : 1;
        const int err = (((bit << 16) - pmix_) >> 4) * warm;  // 12-bit error
        int32_t *w = &w_[wsel() * NIN];
        for (int i = 0; i < NIN; ++i) w[i] += (in_[i] * err) >> (10 + PIPR_RCM_LR - 6);
        O0 &o = o0_[(size_t)col_ * 256 + c0_];
        if (bit) ++o.n1; else ++o.n0;
        const int64_t g = bit ? 0xFFFFFFFFll : 0ll;
        uint32_t &a = apm_[awt_ < 128 ? aidx_ : aidx_ + 1];
        a = (uint32_t)((int64_t)a + ((g - (int64_t)a) >> 6));
        uint32_t &b2 = apm2_[awt_ < 128 ? bidx_ : bidx_ + 1];
        b2 = (uint32_t)((int64_t)b2 + ((g - (int64_t)b2) >> 5));
        c0_ = (c0_ << 1) | (uint32_t)bit;
        ++bits_;
        if (bits_ == 8) {
            ++nbytes_;
            const uint16_t v = (uint16_t)((c0_ & 255u) + 1);
            succ_[ik_[0]] = v;
            succ_[ik_[1]] = v;
        }
    }

private:
    struct Slot { uint32_t p; uint16_t n; uint16_t chk; };
    struct O0 { uint32_t n0 = 0, n1 = 0; };
    std::vector<O0> o0_ = std::vector<O0>(0);
    const uint8_t *choice_ = nullptr;
    bool causal_ = false;
    std::vector<uint8_t> choice_own_;
    std::vector<uint64_t> cost_;
    std::array<uint16_t, 6> cand_{};
    std::vector<uint32_t> apm2_;
    size_t bidx_ = 0;
    uint64_t nbytes_ = 0;
    std::vector<uint16_t> succ_;
    std::array<uint32_t, 2> ik_{};
    std::array<bool, 8> evalid_{};
    std::vector<int> colfield_;
    Schema sc_;
    std::vector<Slot> tab_;
    std::vector<int32_t> w_;
    std::vector<uint32_t> apm_;
    std::vector<Slot> esm_;
    std::array<uint32_t, NEXP> exp_{};
    std::array<int, NEXP> eidx_{};
    std::array<uint32_t, NCTX> hb_{};
    std::array<uint32_t, NCTX> slot_{};
    std::array<int, NIN> in_{};
    uint32_t col_ = 0, c0_ = 1;
    int bits_ = 0;
    int lmix_ = 0, pmix_ = 32768;
    size_t aidx_ = 0;
    int awt_ = 0;
};

// Adaptive binary-tree coder for the side information (schema source columns
// and the per-bit candidate choices), so the parameters cost a few bits each.
class SideModel {
public:
    SideModel() { p_.fill(32768); }
    template <class Enc>
    void put(Enc &enc, int tree, uint32_t v, int nbits) {
        uint32_t node = 1;
        for (int i = nbits - 1; i >= 0; --i) {
            const int bit = (int)((v >> i) & 1u);
            uint16_t &p = p_[(size_t)tree * 256 + node];
            enc.encode(bit, p);
            update(p, bit);
            node = node * 2 + (uint32_t)bit;
        }
    }
    template <class Dec>
    uint32_t get(Dec &dec, int tree, int nbits) {
        uint32_t node = 1;
        for (int i = 0; i < nbits; ++i) {
            uint16_t &p = p_[(size_t)tree * 256 + node];
            const int bit = dec.decode(p);
            update(p, bit);
            node = node * 2 + (uint32_t)bit;
        }
        return node - (1u << nbits);
    }
private:
    static void update(uint16_t &p, int bit) noexcept {
        int v = (int)p + (((bit ? 65535 : 0) - (int)p) >> 3);
        p = (uint16_t)std::min(65472, std::max(64, v));
    }
    std::array<uint16_t, 16 * 256> p_{};
};

// Record length detection: the smallest period with near-maximal byte agreement.
inline uint32_t detect_record_length(const uint8_t *d, size_t n, uint32_t maxR = 1024) {
    if (n < 4096) return 0;
    const size_t lim = std::min<size_t>(n, 1u << 16);
    std::vector<uint32_t> score(maxR + 1, 0);
    for (uint32_t R = 2; R <= maxR && R * 32 < lim; ++R) {
        uint32_t m = 0;
        for (size_t i = R; i < lim; ++i) m += d[i] == d[i - R];
        score[R] = m;
    }
    uint32_t best = 0;
    for (uint32_t R = 2; R <= maxR; ++R) if (score[R] > score[best]) best = R;
    if (!best || score[best] * 2 < lim) return 0;
    // prefer the smallest divisor with nearly the same agreement
    for (uint32_t R = 2; R < best; ++R)
        if (best % R == 0 && (uint64_t)score[R] * 100 >= (uint64_t)score[best] * 97) return R;
    return best;
}

}  // namespace pipr_reccm
