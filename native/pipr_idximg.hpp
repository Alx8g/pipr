// pipr_idximg.hpp - context-mixing model for palette-index (8-bit indexed) rasters.
//
// Used for GIF pixel planes recovered by pipr_gif.hpp.  Pure integer arithmetic
// (bit-exact across platforms).  Contexts are hashed tuples of the causal 2D
// neighbourhood (W, N, NW, NE, WW, NN, NNE, NWW, NEE) with checksummed
// dual-rate slots, plus two 2D-neighbourhood match models over the whole pixel
// history (repeated glyphs/icons across images).  Two gated mixers are blended
// by a final mixer and refined by two APM stages.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#ifndef PIPR_IDX_LIMIT
#define PIPR_IDX_LIMIT 30
#endif
#ifndef PIPR_IDX_MIXLR
#define PIPR_IDX_MIXLR 20
#endif
#ifndef PIPR_IDX_FAST
#define PIPR_IDX_FAST 3
#endif
#ifndef PIPR_IDX_LUMA
#define PIPR_IDX_LUMA 1
#endif

namespace pipr_idximg {

struct Lut {
    std::array<int16_t, 4096> stretch{};
    std::array<int16_t, 4096> squash{};  // index = d + 2048, d in [-2048, 2047]
    std::array<uint32_t, 1024> recip{};
    Lut() {
        for (int i = 0; i < 4096; ++i) {
            double x = (i - 2048) / 256.0;
            int v = (int)std::lround(4096.0 / (1.0 + std::exp(-x)));
            squash[i] = (int16_t)std::min(4095, std::max(1, v));
        }
        int pi = 0;
        for (int x = -2047; x <= 2047; ++x) {
            int v = squash[x + 2048];
            for (int j = pi; j <= v; ++j) stretch[j] = (int16_t)x;
            pi = v + 1;
        }
        for (int j = pi; j < 4096; ++j) stretch[j] = 2047;
        for (int n = 0; n < 1024; ++n) recip[n] = (uint32_t)(65536.0 / (n + 1.6));
    }
};
inline const Lut &lut() {
    static const Lut L;
    return L;
}
inline int squash(int d) noexcept {
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    return lut().squash[d + 2048];
}
inline int stretch(int p12) noexcept { return lut().stretch[p12]; }

inline uint32_t hmix(uint32_t a, uint32_t b) noexcept {
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u + (a << 6) + (a >> 2));
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return h;
}

class Apm {
public:
    explicit Apm(size_t n) : t_(n * 33) {
        for (size_t i = 0; i < n; ++i)
            for (int j = 0; j < 33; ++j) t_[i * 33 + j] = (uint16_t)(squash((j - 16) * 128) * 16);
    }
    inline int pp(int pr12, size_t cx) noexcept {
        int s = stretch(pr12) + 2048;  // 0..4095
        int lo = s >> 7, w = s & 127;
        idx_ = cx * 33 + (size_t)lo;
        w_ = w;
        return (int)(((uint32_t)t_[idx_] * (128 - w) + (uint32_t)t_[idx_ + 1] * w) >> 11);
    }
    inline void update(int bit, int rate) noexcept {
        int g = (bit << 16) + (bit << rate) - bit - bit;
        if (w_ < 64) t_[idx_] = (uint16_t)(t_[idx_] + ((g - (int)t_[idx_]) >> rate));
        else t_[idx_ + 1] = (uint16_t)(t_[idx_ + 1] + ((g - (int)t_[idx_ + 1]) >> rate));
    }
private:
    std::vector<uint16_t> t_;
    size_t idx_ = 0;
    int w_ = 0;
};

// Re-indexing of a colour table by luminance (stable): similar colours get
// numerically close indices, so the bitwise binarisation of the index shares
// high bits between them.  A bijection on 0..255 derived from the table only,
// so the decoder rebuilds it from the same skeleton bytes.
struct PaletteOrder {
    uint8_t rank[256];
    uint8_t back[256];
    uint8_t pal[768];
    uint32_t n = 0;
    void build(const uint8_t *p, uint32_t pn) noexcept {
        std::array<std::pair<uint32_t, uint32_t>, 256> key{};
        for (uint32_t i = 0; i < 256; ++i) {
            const uint32_t l = (p && i < pn) ? (77u * p[3 * i] + 150u * p[3 * i + 1] + 29u * p[3 * i + 2]) : (1u << 20) + i;
            key[i] = {l, i};
        }
        std::stable_sort(key.begin(), key.end());
        for (uint32_t r = 0; r < 256; ++r) {
            rank[key[r].second] = (uint8_t)r;
            back[r] = (uint8_t)key[r].second;
        }
        n = p ? 256u : 0u;
        for (uint32_t r = 0; r < 256; ++r)
            for (int c = 0; c < 3; ++c) pal[3 * r + (uint32_t)c] = (p && back[r] < pn) ? p[3 * back[r] + (uint32_t)c] : 0;
    }
};

class PixelModel {
public:
    static constexpr int NCTX = 16 + 2 * PIPR_IDX_LUMA;
    static constexpr int NMM = 2;                 // match models
    static constexpr int NIN = 2 * NCTX + 2 * NMM + 2 + PIPR_IDX_LUMA;
    static constexpr int TBITS = 22;
    static constexpr int MBITS = 20;
    static constexpr uint32_t LIMIT = PIPR_IDX_LIMIT;
    static constexpr int MIXLR = PIPR_IDX_MIXLR;
    static constexpr int NSEL1 = 8 * 8;
    static constexpr int NSEL2 = 256 * 3;

    PixelModel()
        : tab_(1u << TBITS), apm1_(256 * 8), apm2_(1u << 16), apm3_(256 * 64) {
        for (auto &s : tab_) s = Slot{32768, 32768, 0, 0};
        for (auto &w : w1_) w = (1 << 16) / 16;
        for (auto &w : w2_) w = (1 << 16) / 16;
        for (auto &w : wf_) w = (1 << 15);
        for (int m = 0; m < NMM; ++m) {
            mtab_[m].assign(1u << MBITS, 0);
            for (auto &p : msm_[m]) p = 32768;
        }
        hist_.reserve(1 << 20);
    }

    // pal: optional RGB colour table (pal_n entries) used for luminance contexts.
    void begin_image(uint32_t w, uint32_t h, const uint8_t *pal = nullptr, uint32_t pal_n = 0) {
        for (uint32_t i = 0; i < 256; ++i) {
            if (pal && i < pal_n) lum_[i] = (uint8_t)((77u * pal[3 * i] + 150u * pal[3 * i + 1] + 29u * pal[3 * i + 2]) >> 8);
            else lum_[i] = pal ? 0 : (uint8_t)i;
        }
        const uint32_t ncand = pal ? std::min<uint32_t>(pal_n, 256) : 256;
        for (uint32_t v = 0; v < 256; ++v) {
            uint32_t best = 0, bd = 1u << 30;
            for (uint32_t i = 0; i < ncand; ++i) {
                const uint32_t dd = (uint32_t)std::abs((int)lum_[i] - (int)v);
                if (dd < bd) { bd = dd; best = i; }
            }
            near_[v] = (uint8_t)best;
        }
        w_img_ = w;
        h_img_ = h;
        base_ = hist_.size();
        hist_.resize(base_ + (size_t)w * h, 0);
        x_ = y_ = 0;
        pos_ = 0;
        for (int m = 0; m < NMM; ++m) mlen_[m] = 0;
        start_pixel();
    }

    // P(next bit = 1) as 16-bit probability.
    inline uint16_t predict() noexcept {
        const Lut &L = lut();
        int64_t a1 = 0, a2 = 0;
        int k = 0;
        for (int i = 0; i < NCTX; ++i) {
            uint32_t h = hb_[i] + (uint32_t)c0_ * 0x6F4F2A35u;
            h ^= h >> 15;
            h *= 0x2C1B3C6Du;
            h ^= h >> 13;
            const uint32_t idx = h & ((1u << TBITS) - 1);
            const uint16_t chk = (uint16_t)((h >> 16) | 1);
            Slot &s = tab_[idx];
            if (s.chk != chk) { s = Slot{32768, 32768, 0, chk}; }
            slot_[i] = idx;
            int st1 = s.n ? L.stretch[s.p1 >> 4] : 0;
            int st2 = s.n ? L.stretch[s.p2 >> 4] : 0;
            in_[k++] = st1;
            in_[k++] = st2;
        }
        for (int m = 0; m < NMM; ++m) {
            int st = 0, ex = 0;
            msel_[m] = -1;
            if (mlen_[m] > 0 && (mexp_[m] >> (8 - bits_)) == (c0_ & ((1u << bits_) - 1u))) {
                const int eb = (int)((mexp_[m] >> (7 - bits_)) & 1u);
                const int lb = mlen_[m] > 15 ? 15 : mlen_[m];
                msel_[m] = lb * 2 + eb;
                st = L.stretch[msm_[m][(size_t)msel_[m]] >> 4];
                ex = eb ? 256 + 32 * lb : -256 - 32 * lb;
            }
            in_[k++] = st;
            in_[k++] = ex;
        }
        in_[k++] = 256;
        int hint = 0;
        if (runconf_ && (runp_ >> (8 - bits_)) == (c0_ & ((1u << bits_) - 1u))) {
            int b = (int)((runp_ >> (7 - bits_)) & 1u);
            hint = b ? runconf_ : -runconf_;
        }
        in_[k++] = hint;
        if (PIPR_IDX_LUMA) {
            int lh = 0;
            if ((lpred_ >> (8 - bits_)) == (c0_ & ((1u << bits_) - 1u))) {
                const int b = (int)((lpred_ >> (7 - bits_)) & 1u);
                lh = b ? 600 : -600;
            }
            in_[k++] = lh;
        }
        for (int i = 0; i < NIN; ++i) {
            a1 += (int64_t)in_[i] * ws1_[i];
            a2 += (int64_t)in_[i] * ws2_[i];
        }
        d1_ = clampd((int)(a1 >> 16));
        d2_ = clampd((int)(a2 >> 16));
        p1_ = squash(d1_);
        p2_ = squash(d2_);
        const int df = clampd((int)(((int64_t)d1_ * wf_[0] + (int64_t)d2_ * wf_[1]) >> 16));
        pmix_ = squash(df);
        int b1 = apm1_.pp(pmix_, (size_t)c0_ * 8 + eqcls_);
        int b2 = apm2_.pp(pmix_, (size_t)((apmctx_ + (uint32_t)c0_ * 0x9E3779B1u) >> 16));
        int b3 = apm3_.pp(pmix_, (size_t)c0_ * 64 + (size_t)(msel_[0] < 0 ? 0 : 1 + msel_[0]) );
        int p = (2 * pmix_ + b1 + b2 + 2 * b3 + 3) / 6;
        if (p < 1) p = 1;
        if (p > 4095) p = 4095;
        uint32_t p16 = (uint32_t)p << 4;
        if (p16 < 64) p16 = 64;
        if (p16 > 65535 - 64) p16 = 65535 - 64;
        return (uint16_t)p16;
    }

    inline void update(int bit) noexcept {
        const Lut &L = lut();
        const int target = bit ? 65535 : 0;
        for (int i = 0; i < NCTX; ++i) {
            Slot &s = tab_[slot_[i]];
            s.p1 = (uint16_t)((int)s.p1 + (int)(((int64_t)(target - (int)s.p1) * L.recip[s.n]) >> 16));
            s.p2 = (uint16_t)((int)s.p2 + ((target - (int)s.p2) >> PIPR_IDX_FAST));
            if (s.n < LIMIT) ++s.n;
        }
        for (int m = 0; m < NMM; ++m) {
            if (msel_[m] >= 0) {
                uint16_t &p = msm_[m][(size_t)msel_[m]];
                p = (uint16_t)((int)p + ((target - (int)p) >> 6));
            }
        }
        const int e1 = ((bit << 12) - p1_) * MIXLR;
        const int e2 = ((bit << 12) - p2_) * MIXLR;
        for (int i = 0; i < NIN; ++i) {
            ws1_[i] += (in_[i] * e1) >> 16;
            ws2_[i] += (in_[i] * e2) >> 16;
        }
        const int ef = ((bit << 12) - pmix_) * 2;
        wf_[0] += (d1_ * ef) >> 11;
        wf_[1] += (d2_ * ef) >> 11;
        apm1_.update(bit, 7);
        apm2_.update(bit, 7);
        apm3_.update(bit, 7);
        c0_ = (c0_ << 1) | bit;
        ++bits_;
        if (bits_ == 8) {
            const uint8_t v = (uint8_t)c0_;
            hist_[base_ + pos_] = v;
            for (int m = 0; m < NMM; ++m) {
                if (mlen_[m] > 0) {
                    if (mexp_[m] == v) ++mlen_[m];
                    else mlen_[m] = 0;
                }
                mtab_[m][mh_[m]] = (uint32_t)(base_ + pos_ + 1);
            }
            ++pos_;
            if (++x_ == w_img_) { x_ = 0; ++y_; }
            if (pos_ < (size_t)w_img_ * h_img_) start_pixel();
        } else {
            select_weights();
        }
    }

    const uint8_t *plane() const noexcept { return hist_.data() + base_; }

private:
    struct Slot { uint16_t p1, p2, n, chk; };

    static inline int clampd(int d) noexcept { return d > 2047 ? 2047 : (d < -2047 ? -2047 : d); }

    inline uint8_t px(int dx, int dy) const noexcept {
        int xx = (int)x_ + dx, yy = (int)y_ + dy;
        if (xx < 0 || yy < 0 || xx >= (int)w_img_) return 0;
        return hist_[base_ + (size_t)yy * w_img_ + (size_t)xx];
    }

    inline void select_weights() noexcept {
        ws1_ = &w1_[((size_t)bits_ * 8 + eqcls_) * NIN];
        ws2_ = &w2_[((size_t)W_ * 3 + (bits_ < 3 ? 0 : (bits_ < 6 ? 1 : 2))) * NIN];
    }

    inline void start_pixel() noexcept {
        c0_ = 1;
        bits_ = 0;
        const uint32_t W = px(-1, 0), N = px(0, -1), NW = px(-1, -1), NE = px(1, -1);
        const uint32_t WW = px(-2, 0), NN = px(0, -2), NNE = px(1, -2), NWW = px(-2, -1);
        const uint32_t NEE = px(2, -1), NNW = px(-1, -2), WWW = px(-3, 0);
        const uint32_t edge = (x_ == 0 ? 1u : 0u) | (y_ == 0 ? 2u : 0u) | (x_ + 1 >= w_img_ ? 4u : 0u);
        W_ = W;
        uint32_t k = 0;
        auto H = [&](uint32_t a, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0) {
            return hmix(++k * 0x10001u, a | (b << 8) | (c << 16) | (d << 24));
        };
        hb_[0] = H(W, N);
        hb_[1] = H(W, N, NW);
        hb_[2] = H(N, NE);
        hb_[3] = H(W, N, NE);
        hb_[4] = H(W, WW);
        hb_[5] = H(N, NN);
        hb_[6] = H(W, edge);
        hb_[7] = H(N, edge);
        hb_[8] = H(W, N, NE, NW);
        hb_[9] = H(N, NE, NNE);
        hb_[10] = H(W, NW, NWW);
        hb_[11] = H(N, NW, NN, NNW);
        hb_[12] = H(W, WW, WWW);
        hb_[13] = H(NE, NEE, N);
        hb_[14] = H(W, N, NE, NN) ^ hmix(WW, NW * 31 + NNE);
        hb_[15] = H(edge, (uint32_t)(w_img_ & 0xff), (uint32_t)(x_ & 0xff), (uint32_t)(x_ >> 8));
        if (PIPR_IDX_LUMA) {
            // colour-table aware contexts: quantised luminance neighbourhood and
            // the palette entry nearest to a median-edge luminance prediction
            const int lw = lum_[W], ln = lum_[N], lnw = lum_[NW], lne = lum_[NE];
            int pr;
            if (lnw >= std::max(lw, ln)) pr = std::min(lw, ln);
            else if (lnw <= std::min(lw, ln)) pr = std::max(lw, ln);
            else pr = lw + ln - lnw;
            lpred_ = near_[(size_t)std::min(255, std::max(0, pr))];
            hb_[16] = H((uint32_t)lw >> 3, (uint32_t)ln >> 3, (uint32_t)lnw >> 3, (uint32_t)lne >> 3);
            hb_[17] = H(lpred_, W, (uint32_t)(ln >> 4));
        }
        eqcls_ = (W == N ? 1u : 0u) | (N == NE ? 2u : 0u) | (W == NW ? 4u : 0u);
        apmctx_ = hmix(W, N | (NE << 8));
        if (W == NW && y_ > 0) { runp_ = N; runconf_ = (N == NE) ? 1400 : 700; }
        else if (N == NW && x_ > 0) { runp_ = W; runconf_ = (W == WW) ? 1400 : 700; }
        else { runp_ = 0; runconf_ = 0; }
        // 2D match models: large and small causal neighbourhoods
        mh_[0] = hmix(hmix(W | (WW << 8) | (WWW << 16) | (N << 24), NW | (NE << 8) | (NN << 16) | (NNE << 24)),
                      NWW | (NEE << 8) | (NNW << 16) | (edge << 24)) & ((1u << MBITS) - 1);
        mh_[1] = hmix(W | (N << 8) | (NW << 16) | (NE << 24), 0x5bd1e995u | edge) & ((1u << MBITS) - 1);
        for (int m = 0; m < NMM; ++m) {
            const uint32_t q = mtab_[m][mh_[m]];
            if (mlen_[m] == 0 && q != 0) {
                mlen_[m] = 1;
            }
            if (q != 0) mexp_[m] = hist_[q - 1];
            else mlen_[m] = 0;
        }
        select_weights();
    }

    std::vector<Slot> tab_;
    Apm apm1_, apm2_, apm3_;
    std::array<int32_t, NSEL1 * NIN> w1_{};
    std::array<int32_t, NSEL2 * NIN> w2_{};
    std::array<int32_t, 2> wf_{};
    int32_t *ws1_ = nullptr;
    int32_t *ws2_ = nullptr;
    std::array<uint32_t, NCTX> hb_{};
    std::array<uint32_t, NCTX> slot_{};
    std::array<int, NIN> in_{};
    std::array<std::vector<uint32_t>, NMM> mtab_;
    std::array<std::array<uint16_t, 32>, NMM> msm_{};
    std::array<uint32_t, NMM> mh_{};
    std::array<int, NMM> mlen_{};
    std::array<uint32_t, NMM> mexp_{};
    std::array<int, NMM> msel_{};
    std::vector<uint8_t> hist_;
    size_t base_ = 0;
    uint32_t w_img_ = 0, h_img_ = 0, x_ = 0, y_ = 0;
    size_t pos_ = 0;
    uint32_t c0_ = 1;
    int bits_ = 0;
    uint32_t eqcls_ = 0;
    uint32_t W_ = 0;
    uint32_t apmctx_ = 0;
    uint32_t runp_ = 0;
    uint32_t lpred_ = 0;
    std::array<uint8_t, 256> lum_{};
    std::array<uint8_t, 256> near_{};
    int runconf_ = 0;
    int d1_ = 0, d2_ = 0, p1_ = 2048, p2_ = 2048, pmix_ = 2048;
};

}  // namespace pipr_idximg
