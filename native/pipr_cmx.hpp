// pipr_cmx.hpp -- CMX: a compact, symmetric context-mixing bit predictor.
//
// Included from inside namespace pipr_fusion (after DynDict, Tables, StateTable,
// StructuralState, Top3Bank16 and the range coder are defined) so it reuses the
// subword-transform dictionary, the stretch/squash tables, the bit-history
// state machine and the structural text state of the balanced engine.
//
// Design goal: balanced-class bytes at a small fraction of the instructions.
//   * each hashed context costs one 64-byte bucket probe per nibble
//     (4 ways: 4 tag bytes + 4 x 15 bit-history states); per bit it is one
//     state load, one 16-bit state->probability lookup, one transition;
//   * sixteen byte-successor lanes (Top3 bank) are predicted with NEON across
//     lanes and updated once per byte;
//   * mixing is NEON int16 dot products over one shared input vector for a
//     few context-selected weight sets, then a tiny second layer and SSE.
// All arithmetic is integer, so encode and decode are bit-identical.

namespace cmx {

#ifndef CMX_W16
#define CMX_W16 1          // int16 mixer weights (NEON vmlal / vqrdmulh)
#endif
#ifndef CMX_TOP3
#define CMX_TOP3 0         // sixteen byte-successor lanes
#endif
#ifndef CMX_APM3
#define CMX_APM3 1         // order-2 hashed SSE stage
#endif
#ifndef CMX_SMSTATIC
#define CMX_SMSTATIC 0     // non-adaptive state->probability map
#endif
#ifndef CMX_SM16
#define CMX_SM16 7         // state map adaptation shift
#endif
#ifndef CMX_LR
#define CMX_LR 14          // first-layer mixer learning rate
#endif
#ifndef CMX_LRD
#define CMX_LRD 3          // extra early learning rate, decaying with weight-set use
#endif
#ifndef CMX_COND
#define CMX_COND 0xfff8    // mask of hashed contexts whose state map is split by c1 class
#endif
#ifndef CMX_SEL
#define CMX_SEL 0          // mixer selector set
#endif

static constexpr int NH = 16;                      // hashed nibble contexts (12 always + 4 gated)
static constexpr int NBASE = NH + 5;               // + o1, o0, match st, match sign, bias
static constexpr int NTOP = CMX_TOP3 ? 16 : 0;
static constexpr int NIN = ((NBASE + NTOP) + 7) & ~7;
static constexpr int IN_TOP = (NBASE + 7) & ~7;    // top3 lanes start on a vector boundary
static constexpr int NINP = CMX_TOP3 ? ((IN_TOP + 16 + 7) & ~7) : NIN;
static constexpr int NMIX = CMX_SEL == 0 ? 3 : 4;
// weight-set counts per selector
static constexpr int MIXN0 = CMX_SEL == 0 ? 256 : 2048;
static constexpr int MIXN1 = 2048;
static constexpr int MIXN2 = 1024;
static constexpr int MIXN3 = CMX_SEL == 0 ? 0 : 8192;
static constexpr int MIXB1 = MIXN0, MIXB2 = MIXN0 + MIXN1, MIXB3 = MIXN0 + MIXN1 + MIXN2;
static constexpr int MIXSETS = MIXN0 + MIXN1 + MIXN2 + MIXN3;

struct alignas(64) Bucket {
    // bytes 0..3 = tags of the 4 ways; way w states at bytes [4 + 15w, 19 + 15w)
    uint8_t b[64];
};

static inline int clampi(int v, int lo, int hi) noexcept { return v < lo ? lo : (v > hi ? hi : v); }

// Bit-history -> probability map, 16-bit probability, fixed adaptation rate.
struct SMap {
    uint16_t t[CMX_COND ? 16 * 256 : 256];
    void init() {
        for (int i = 0; i < (int)(sizeof(t) / sizeof(t[0])); ++i) t[i] = (uint16_t)(G_ST.init_p12[i & 255] << 4);
    }
    inline int p12(int s) const noexcept { return t[s] >> 4; }
    inline void upd(int s, int bit) noexcept {
#if !CMX_SMSTATIC
        int p = t[s];
        p += ((bit ? 65535 : 0) - p) >> CMX_SM16;
        t[s] = (uint16_t)p;
#else
        (void)s; (void)bit;
#endif
    }
};

// ------------------------------------------------------------------ mixer
#if CMX_W16
typedef int16_t wt_t;
static constexpr int W_ONE = 1 << 13;    // Q13 weights
#if defined(__aarch64__)
static inline int mix_dot(const int16_t *x, const int16_t *w) noexcept {
    int32x4_t acc = vdupq_n_s32(0);
    for (int j = 0; j < NINP; j += 8) {
        int16x8_t v = vld1q_s16(x + j);
        int16x8_t ww = vld1q_s16(w + j);
        acc = vmlal_s16(acc, vget_low_s16(v), vget_low_s16(ww));
        acc = vmlal_high_s16(acc, v, ww);
    }
    return vaddvq_s32(acc) >> 13;
}
static inline void mix_train(const int16_t *x, int16_t *w, int e) noexcept {
    const int16x8_t ev = vdupq_n_s16((int16_t)e);
    for (int j = 0; j < NINP; j += 8) {
        int16x8_t v = vld1q_s16(x + j);
        int16x8_t ww = vld1q_s16(w + j);
        vst1q_s16(w + j, vqaddq_s16(ww, vqrdmulhq_s16(v, ev)));
    }
}
#else
static inline int mix_dot(const int16_t *x, const int16_t *w) noexcept {
    int32_t s = 0;
    for (int j = 0; j < NINP; ++j) s += (int32_t)x[j] * w[j];
    return s >> 13;
}
static inline void mix_train(const int16_t *x, int16_t *w, int e) noexcept {
    for (int j = 0; j < NINP; ++j) {
        int d = ((int)x[j] * e * 2 + 0x8000) >> 16;
        d = clampi(d, -32768, 32767);
        w[j] = (int16_t)clampi((int)w[j] + d, -32768, 32767);
    }
}
#endif
// Q13 learning step: e = err12 * lr / 16 so that dw = x*err*lr >> 19.
static inline int mix_err(int err12) noexcept { return clampi((err12 * CMX_LR) >> 4, -32767, 32767); }
static inline int mix_err_lr(int err12, int lr) noexcept { return clampi((err12 * lr) >> 4, -32767, 32767); }
#else
typedef int32_t wt_t;
static constexpr int W_ONE = 1 << 16;
#if defined(__aarch64__)
static inline int mix_dot(const int16_t *x, const int32_t *w) noexcept {
    int32x4_t acc = vdupq_n_s32(0);
    for (int j = 0; j < NINP; j += 8) {
        int16x8_t v = vld1q_s16(x + j);
        int32x4_t lo = vshll_n_s16(vget_low_s16(v), 16);
        int32x4_t hi = vshll_high_n_s16(v, 16);
        acc = vaddq_s32(acc, vqdmulhq_s32(lo, vld1q_s32(w + j)));
        acc = vaddq_s32(acc, vqdmulhq_s32(hi, vld1q_s32(w + j + 4)));
    }
    return vaddvq_s32(acc) >> 1;
}
static inline void mix_train(const int16_t *x, int32_t *w, int e) noexcept {
    const int32x4_t ev = vdupq_n_s32(e);
    for (int j = 0; j < NINP; j += 8) {
        int16x8_t v = vld1q_s16(x + j);
        int32x4_t lo = vmovl_s16(vget_low_s16(v));
        int32x4_t hi = vmovl_high_s16(v);
        int32x4_t w0 = vld1q_s32(w + j), w1 = vld1q_s32(w + j + 4);
        w0 = vaddq_s32(w0, vrshrq_n_s32(vmulq_s32(lo, ev), 16));
        w1 = vaddq_s32(w1, vrshrq_n_s32(vmulq_s32(hi, ev), 16));
        vst1q_s32(w + j, w0);
        vst1q_s32(w + j + 4, w1);
    }
}
#else
static inline int mix_dot(const int16_t *x, const int32_t *w) noexcept {
    int32_t s = 0;
    for (int j = 0; j < NINP; ++j) {
        int64_t prod = (int64_t)((int32_t)x[j] * 65536) * w[j] * 2;
        int64_t hi = prod >> 32;
        if (hi > INT32_MAX) hi = INT32_MAX;
        if (hi < INT32_MIN) hi = INT32_MIN;
        s += (int32_t)hi;
    }
    return s >> 1;
}
static inline void mix_train(const int16_t *x, int32_t *w, int e) noexcept {
    for (int j = 0; j < NINP; ++j) w[j] += (x[j] * e + 32768) >> 16;
}
#endif
static inline int mix_err(int err12) noexcept { return err12 * CMX_LR; }
static inline int mix_err_lr(int err12, int lr) noexcept { return err12 * lr; }
#endif

// Interpolating SSE stage (33 bins), 16-bit probabilities.
struct Apm {
    std::vector<uint16_t> t;
    int idx = 0;
    int wt = 0;
    void init(int n) {
        t.resize((size_t)n * 33);
        for (int c = 0; c < n; ++c)
            for (int j = 0; j < 33; ++j) t[(size_t)c * 33 + j] = G_TAB.squash((j - 16) * 128);
    }
    inline int p(int d, int cx) noexcept {
        int x = clampi(d + 2048, 0, 4095);
        idx = cx * 33 + (x >> 7);
        wt = x & 127;
        return ((int)t[idx] * (128 - wt) + (int)t[idx + 1] * wt) >> 7;
    }
    inline void update(int bit, int rate) noexcept {
        int target = bit ? 65535 : 0;
        int a = t[idx], b = t[idx + 1];
        if (wt < 96) t[idx] = (uint16_t)(a + ((target - a) >> rate));
        if (wt > 32) t[idx + 1] = (uint16_t)(b + ((target - b) >> rate));
    }
};

class Model {
public:
    Model(const uint8_t *buf, uint32_t len, const DynDict *dict, uint16_t cm_bits)
        : buf_(buf),
          dict_((cm_bits & 1) && dict && dict->active ? dict : nullptr),
          bits_(dict_ ? cm_bits : 0) {
        int hb = 12;
        while (hb < 20 && (1u << (hb + 3)) < len) ++hb;   // ~ len/8 buckets
        for (int k = 0; k < NH; ++k) {
            int b = hb;
            if (k == 0) b = std::min(hb, 16);
            hbits_[k] = b;
            ht_[k] = ZeroBuf<Bucket>((size_t)1 << b);
            sm_[k].init();
        }
        o1_.assign(256 * 256 * 2, 1u << 15);
        o0_.assign(256 * 2, 1u << 15);
        for (int i = 0; i < 64 * 2; ++i) msm_[i] = 32768;
        mlog_ = 16;
        while (mlog_ < 22 && (1u << mlog_) < len) ++mlog_;
        mht_.assign((size_t)1 << mlog_, 0);
        w_.assign((size_t)MIXSETS * NINP, 0);
#if CMX_LRD
        wn_.assign((size_t)MIXSETS, 0);
#endif
        const int w0 = (int)(W_ONE * 0.18);
        for (size_t i = 0; i < w_.size(); i += NINP) {
            for (int j = 0; j < NBASE - 1; ++j) w_[i + j] = (wt_t)w0;
#if CMX_TOP3
            for (int j = 0; j < 16; ++j) w_[i + IN_TOP + j] = (wt_t)(W_ONE * 0.05);
#endif
        }
        for (int i = 0; i < 8 * 16; ++i)
            for (int j = 0; j < 4; ++j) wl2_[i][j] = (1 << 16) / NMIX;
        apm1_.init(256 * 256);
        apm2_.init(256 * 64);
#if CMX_APM3
        apm3_.init(1 << 18);
#endif
#if CMX_TOP3
        {
            int tb = 12;
            while (tb < 18 && (1u << (tb + 4)) < len) ++tb;
            uint32_t l2[16];
            for (int i = 0; i < 16; ++i) l2[i] = (uint32_t)tb;
            l2[14] = l2[15] = (uint32_t)std::min(tb, 15);
            top_.init(l2);
        }
#endif
        prev_line_.fill(0);
        cur_line_.fill(0);
        prev_tline_.fill(0);
        cur_tline_.fill(0);
        for (int j = 0; j < NINP; ++j) in_[j] = 0;
        in_[NH + 4] = 256;  // bias
    }

    // ---------------------------------------------------------------- byte
    inline void start_byte(uint32_t pos) noexcept {
        c1_ = pos >= 1 ? buf_[pos - 1] : 0;
        c2_ = pos >= 2 ? buf_[pos - 2] : 0;
        c3_ = pos >= 3 ? buf_[pos - 3] : 0;
        c4_ = pos >= 4 ? buf_[pos - 4] : 0;
        c5_ = pos >= 5 ? buf_[pos - 5] : 0;
        c6_ = pos >= 6 ? buf_[pos - 6] : 0;
        b2_max_ = 255;
        if (!dict_) raw_contexts(pos); else dict_contexts(pos);
        update_match(pos);
        c0_ = 1;
        ss_.prepare();
        act_ = 0xfffu;
        if (ss_.a_syn) { act_ |= 1u << 12; h_[12] = ss_.k_syn; }
        if (ss_.a_syn2) { act_ |= 1u << 13; h_[13] = ss_.k_syn2; }
        if (ss_.a_balance) { act_ |= 1u << 14; h_[14] = ss_.k_balance; }
        if (ss_.a_balance2) { act_ |= 1u << 15; h_[15] = ss_.k_balance2; }
        for (int k = 0; k < NH; ++k) {
            if ((act_ >> k) & 1u) cur_[k] = lookup(k, h_[k]);
            else in_[k] = 0;
        }
#if CMX_TOP3
        top_hashes(pos);
        top_.set_byte(th_);
#endif
        int ml = mlen_;
        mbin_ = ml == 0 ? 0 : ml < 8 ? 1 : ml < 12 ? 2 : ml < 16 ? 3 : ml < 24 ? 4 : ml < 32 ? 5 : ml < 64 ? 6 : 7;
        apm2_hi_ = (mbin_ << 3 | (tok_state_ ? 4 : 0) | (c1_class_ & 3)) << 8;
#if CMX_APM3
        apm3_hi_ = ((uint32_t)hash32((uint32_t)c1_ | ((uint32_t)c2_ << 8)) & 1023u) << 8;
#endif
        sel0_hi_ = (CMX_SEL == 0) ? 0 : (mbin_ << 8);
        sel1_hi_ = MIXB1 + ((int)c1_ctx_ << 3);
        sel2_hi_ = MIXB2 + ((mbin_ << 7) | ((tok_state_ ? 1 : 0) << 6) | ((c1_class_ & 7) << 3));
#if CMX_SEL
        {
            const int colv = dict_ ? tcol_ : col_;
            const int colb = colv < 63 ? colv : 63;
            sel3_hi_ = MIXB3 + ((((colb << 4) | c1_class_)) << 3);
        }
#endif
        cbank_ = c1_class_ << 8;
    }

    inline uint16_t p() noexcept {
        const int bi = bit_idx_;
        const int node = (bi < 4) ? c0_ : (c0_ & ((1 << (bi - 4)) - 1)) | (1 << (bi - 4));
        for (int k = 0; k < NH; ++k) {
            if (k >= 12 && !((act_ >> k) & 1u)) continue;
            uint8_t *sp = cur_[k] + node;
            sp_[k] = sp;
            const uint8_t s = *sp;
            st_[k] = s;
            const int si = s | (((CMX_COND >> k) & 1) ? cbank_ : 0);
            si_[k] = (uint16_t)si;
            in_[k] = G_TAB.stretch12[sm_[k].p12(si)];
        }
        {
            const int i1 = ((int)c1_ctx_ << 8 | c0_) * 2;
            o1i_ = i1;
            in_[NH] = (int16_t)((G_TAB.stretch12[o1_[i1] >> 4] + G_TAB.stretch12[o1_[i1 + 1] >> 4]) >> 1);
            const int i0 = c0_ * 2;
            in_[NH + 1] = (int16_t)((G_TAB.stretch12[o0_[i0] >> 4] + G_TAB.stretch12[o0_[i0 + 1] >> 4]) >> 1);
        }
        if (mlen_ > 0) {
            const int eb = (mbyte_ >> (7 - bi)) & 1;
            const int li = std::min(mlen_, 31) * 2 + eb;
            mi_ = li;
            in_[NH + 2] = G_TAB.stretch12[msm_[li] >> 4];
            in_[NH + 3] = (int16_t)(eb ? 256 : -256);
        } else {
            mi_ = -1;
            in_[NH + 2] = 0;
            in_[NH + 3] = 0;
        }
#if CMX_TOP3
        top_.predict_all(in_ + IN_TOP);
#endif
        sel_[0] = sel0_hi_ | c0_;
        sel_[1] = sel1_hi_ | bi;
        sel_[2] = sel2_hi_ | bi;
#if CMX_SEL
        sel_[3] = sel3_hi_ | bi;
#endif
        for (int m = 0; m < NMIX; ++m) {
            const int d = clampi(mix_dot(in_, &w_[(size_t)sel_[m] * NINP]), -2047, 2047);
            d1_[m] = d;
            pm_[m] = G_TAB.squash(d) >> 4;
        }
        const int s2 = (bi << 3) | mbin_;
        sel2_ = s2;
        {
            int64_t s = 0;
            for (int m = 0; m < NMIX; ++m) s += (int64_t)d1_[m] * wl2_[s2][m];
            dmix_ = clampi((int)(s >> 16), -2047, 2047);
        }
        const int pmix = G_TAB.squash(dmix_);
        pmix12_ = pmix >> 4;
        const int pa1 = apm1_.p(dmix_, ((int)c1_ << 8) | c0_);
        const int pa2 = apm2_.p(dmix_, apm2_hi_ | c0_);
#if CMX_APM3
        const int pa3 = apm3_.p(dmix_, (int)(apm3_hi_ << 0) | c0_ | 0);
        int pf = (2 * pmix + 2 * pa1 + 2 * pa2 + 2 * pa3 + 4) >> 3;
#else
        int pf = (pmix + pa1 + 2 * pa2 + 2) >> 2;
#endif
        pf = clampi(pf, 1, 65535);
        if (b2_max_ < 255) {
            const int rem_bits = 7 - bi;
            const int prefix_val = (c0_ - (1 << bi)) << (rem_bits + 1);
            const int min_if_1 = prefix_val | (1 << rem_bits);
            if (min_if_1 > b2_max_) pf = 1;
        }
        return (uint16_t)pf;
    }

    inline void update(int bit) noexcept {
        for (int k = 0; k < NH; ++k) {
            if (k >= 12 && !((act_ >> k) & 1u)) continue;
            const uint8_t s = st_[k];
            sm_[k].upd(si_[k], bit);
            *sp_[k] = G_ST.next[s][bit];
        }
        {
            uint16_t &a = o1_[o1i_], &b = o1_[o1i_ + 1];
            if (bit) { a += (65535 - a) >> 4; b += (65535 - b) >> 6; }
            else { a -= a >> 4; b -= b >> 6; }
            const int i0 = c0_ * 2;
            uint16_t &c = o0_[i0], &d = o0_[i0 + 1];
            if (bit) { c += (65535 - c) >> 5; d += (65535 - d) >> 7; }
            else { c -= c >> 5; d -= d >> 7; }
        }
        if (mi_ >= 0) {
            int p = msm_[mi_];
            p += ((bit ? 65535 : 0) - p) >> 6;
            msm_[mi_] = (uint16_t)p;
        }
        for (int m = 0; m < NMIX; ++m) {
#if CMX_LRD
            uint8_t &n = wn_[(size_t)sel_[m]];
            const int lr = CMX_LR + (CMX_LR * CMX_LRD * 8) / ((int)n + 8);
            n += (n < 255);
            mix_train(in_, &w_[(size_t)sel_[m] * NINP], mix_err_lr((bit << 12) - pm_[m], lr));
#else
            mix_train(in_, &w_[(size_t)sel_[m] * NINP], mix_err((bit << 12) - pm_[m]));
#endif
        }
        {
            const int e = ((bit << 12) - pmix12_) * 6;
            for (int m = 0; m < NMIX; ++m) wl2_[sel2_][m] += (d1_[m] * e) >> 16;
        }
        apm1_.update(bit, 6);
        apm2_.update(bit, 6);
#if CMX_APM3
        apm3_.update(bit, 6);
#endif
#if CMX_TOP3
        top_.update_bit(bit);
        if (bit_idx_ == 1 || bit_idx_ == 3 || bit_idx_ == 5) top_.decay_esc();
#endif
        if (mlen_ > 0 && (((mbyte_ >> (7 - bit_idx_)) & 1) != bit)) mlen_ = 0;

        c0_ = (c0_ << 1) | bit;
        ++bit_idx_;
        if (bit_idx_ == 4) {
            const uint64_t hn = (uint64_t)c0_ * 0x9e3779b97f4a7c15ULL;
            for (int k = 0; k < NH; ++k) if ((act_ >> k) & 1u) cur_[k] = lookup(k, h_[k] ^ hn);
        }
        if (bit_idx_ == 8) bit_idx_ = 0;
    }

    inline void finish_byte(uint8_t b) noexcept {
#if CMX_TOP3
        top_.finish_byte(b);
#else
        (void)b;
#endif
    }

private:
    inline uint8_t *lookup(int k, uint64_t h) noexcept {
        h = (h + (uint64_t)(k + 1) * 0x51ed27f6a1d5e1b9ULL) * 0x9e3779b97f4a7c15ULL;
        const int hb = hbits_[k];
        const uint32_t idx = (uint32_t)(h >> (64 - hb));
        uint8_t tag = (uint8_t)(h >> (56 - hb));
        tag |= (tag == 0);
        Bucket &bk = ht_[k][idx];
        uint32_t t4;
        std::memcpy(&t4, bk.b, 4);
        const uint32_t x = t4 ^ ((uint32_t)tag * 0x01010101u);
        const uint32_t hit = (x - 0x01010101u) & ~x & 0x80808080u;
        if (__builtin_expect(hit != 0, 1)) return &bk.b[3 + 15 * (__builtin_ctz(hit) >> 3)];
        int best = 0;
        int bp = 1 << 30;
        for (int w = 0; w < 4; ++w) {
            const int pr = bk.b[w] == 0 ? -1 : G_ST.prio[bk.b[4 + 15 * w]];
            if (pr < bp) { bp = pr; best = w; }
        }
        bk.b[best] = tag;
        uint8_t *s = &bk.b[3 + 15 * best];
        std::memset(s + 1, 0, 15);
        return s;
    }

    inline void update_match(uint32_t pos) noexcept {
        constexpr int MINL = 6;
        if (mlen_ > 0) {
            ++mptr_;
            if (mlen_ < 65535) ++mlen_;
        }
        if (pos >= (uint32_t)MINL) {
            uint32_t hh = 0;
            for (int k = MINL; k >= 1; --k) hh = (hh * 0x2f0b3c9u) ^ buf_[pos - k];
            hh = (uint32_t)((hh * 0x9E3779B1u) >> (32 - mlog_));
            if (mlen_ == 0) {
                const uint32_t cand = mht_[hh];
                if (cand > 0 && cand < pos) {
                    uint32_t l = 0;
                    while (l < 32 && l < cand && buf_[cand - 1 - l] == buf_[pos - 1 - l]) ++l;
                    if (l >= (uint32_t)MINL) { mlen_ = (int)l; mptr_ = cand; }
                }
            }
            mht_[hh] = pos;
        }
        mbyte_ = (mlen_ > 0) ? buf_[mptr_] : 0;
    }

#if CMX_TOP3
    inline void top_hashes(uint32_t pos) noexcept {
        uint64_t rh2 = (uint64_t)c1_ | ((uint64_t)c2_ << 8);
        uint64_t rh3 = rh2 | ((uint64_t)c3_ << 16);
        uint64_t rh4 = rh3 | ((uint64_t)c4_ << 24);
        uint64_t rh5 = rh4 | ((uint64_t)c5_ << 32);
        uint64_t rh6 = rh5 | ((uint64_t)c6_ << 40);
        uint64_t rh8 = rh6;
        if (pos >= 8) std::memcpy(&rh8, buf_ + pos - 8, 8);
        uint64_t rh12 = rh8;
        if (pos >= 12) {
            uint32_t hi4;
            std::memcpy(&hi4, buf_ + pos - 12, 4);
            rh12 = hash64(rh8) ^ ((uint64_t)hi4 * 0x9e3779b97f4a7c15ULL);
        }
        uint64_t rh16 = rh12;
        if (pos >= 16) {
            uint32_t hi4b;
            std::memcpy(&hi4b, buf_ + pos - 16, 4);
            rh16 = hash64(rh12) ^ ((uint64_t)hi4b * 0xbf58476d1ce4e5b9ULL);
        }
        th_[0] = hash64(rh4 ^ 0x3333ULL);
        th_[1] = hash64(rh5 ^ 0x3b3bULL);
        th_[2] = hash64(rh6 ^ 0x4444ULL);
        th_[3] = hash64(rh8 ^ 0x5555ULL);
        th_[4] = hash64(rh12 ^ 0x6666ULL);
        th_[5] = hash64(rh16 ^ 0x6e6eULL);
        for (int i = 6; i < 14; ++i) th_[i] = hash64(h_[i - 1] ^ ((uint64_t)i << 58));
        th_[14] = hash64(rh2 ^ 0x1111ULL);
        th_[15] = hash64(rh3 ^ 0x2222ULL);
    }
#endif

    // --- context computation (ported from the balanced predictor) ---------
    inline void raw_contexts(uint32_t pos) noexcept {
        if (pos >= 1) feed_orig_byte(c1_);
        uint64_t h2 = (uint64_t)c1_ | ((uint64_t)c2_ << 8);
        uint64_t h3 = h2 | ((uint64_t)c3_ << 16);
        uint64_t h4 = h3 | ((uint64_t)c4_ << 24);
        uint64_t h6 = h4 | ((uint64_t)c5_ << 32) | ((uint64_t)c6_ << 40);
        uint64_t h8 = h6;
        if (pos >= 8) std::memcpy(&h8, buf_ + pos - 8, 8);
        uint64_t h12 = h8;
        if (pos >= 12) {
            uint32_t hi4;
            std::memcpy(&hi4, buf_ + pos - 12, 4);
            h12 = hash64(h8) ^ ((uint64_t)hi4 * 0x9e3779b97f4a7c15ULL);
        }
        uint8_t pl_col = (col_ < 512) ? prev_line_[col_] : 0;
        uint8_t pl_next = (col_ + 1 < 512) ? prev_line_[col_ + 1] : 0;
        h_[0] = h2 ^ 0x1111ULL;
        h_[1] = h3 ^ 0x2222ULL;
        h_[2] = h4 ^ 0x3333ULL;
        h_[3] = h6 ^ 0x4444ULL;
        h_[4] = h8 ^ 0x5555ULL;
        h_[5] = h12 ^ 0x6666ULL;
        h_[6] = w0_ ^ ((uint64_t)sep_ << 56) ^ 0x7777ULL;
        h_[7] = w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^ 0x8888ULL;
        h_[8] = w0_ ^ (w2_ * 0xbf58476d1ce4e5b9ULL) ^ 0x9999ULL;
        h_[9] = ((uint64_t)c1_ | ((uint64_t)c3_ << 8) | ((uint64_t)c4_ << 16)) ^ 0xaaaaULL;
        h_[10] = ((uint64_t)c2_ | ((uint64_t)c4_ << 8) | ((uint64_t)c6_ << 16)) ^ 0xbbbbULL;
        h_[11] = ((uint64_t)pl_col | ((uint64_t)pl_next << 8) | ((uint64_t)c1_ << 16) |
                  ((uint64_t)(col_ & 63) << 24)) ^ 0xccccULL;
        c1_ctx_ = c1_;
        c1_class_ = byte_class(c1_);
        tok_state_ = 0;
    }

    inline void dict_contexts(uint32_t pos) noexcept {
        if (pos >= 1) {
            const uint8_t ch = c1_;
            if (tok_state_ == 1) {
                push_token_event(0x10000u | ch, ch, ch, ch == '\n', ch == '\n' ? 0 : 1);
                feed_orig_byte(ch);
                tok_state_ = 0;
                c1_ctx_ = ch;
                c1_class_ = byte_class(ch);
            } else if (tok_state_ >= 2) {
                const int mod = tok_state_ - 2;
                const uint32_t tid = ((uint32_t)tok_prefix_idx_ << 8) | ch;
                uint8_t last_b = ch;
                bool has_nl = false;
                uint8_t dcol = 1;
                uint32_t shash = tid;
                if (tid < dict_->dict2.size()) {
                    const auto &m = dict_->meta2[tid];
                    last_b = m.last_byte;
                    has_nl = (m.last_nl != 0);
                    dcol = m.nl_col;
                    shash = m.stem_hash;
                    if (mod == 1 || mod == 3) feed_orig_byte(' ');
                    else if (mod == 4) feed_orig_byte('_');
                    else if (mod == 5 || mod == 7) feed_orig_byte('.');
                    else if (mod == 6) feed_orig_byte('(');
                    const auto &s = dict_->dict2[tid];
                    for (size_t k = 0; k < s.size(); ++k) {
                        uint8_t oc = (uint8_t)s[k];
                        if (k == 0 && (mod == 2 || mod == 3 || mod == 7) && oc >= 'a' && oc <= 'z') oc -= 32;
                        feed_orig_byte(oc);
                    }
                }
                push_token_event(((uint32_t)(3 + mod) << 16) | tid, shash, last_b, has_nl, dcol);
                tok_state_ = 0;
                c1_ctx_ = last_b;
                c1_class_ = byte_class(last_b);
            } else {
                const uint8_t r = dict_->role[ch];
                if (r == 0) {
                    push_token_event(0x10000u | ch, ch, ch, ch == '\n', ch == '\n' ? 0 : 1);
                    feed_orig_byte(ch);
                    tok_state_ = 0;
                    c1_ctx_ = ch;
                    c1_class_ = byte_class(ch);
                } else if (r == 1) {
                    tok_state_ = 1;
                    c1_ctx_ = ch;
                    c1_class_ = 14;
                } else if (r == 2) {
                    const uint32_t tid = dict_->code_idx[ch];
                    uint8_t last_b = ch;
                    bool has_nl = false;
                    uint8_t dcol = 1;
                    uint32_t shash = tid;
                    if (tid < dict_->dict1.size()) {
                        for (uint8_t oc : dict_->dict1[tid]) feed_orig_byte(oc);
                        const auto &m = dict_->meta1[tid];
                        last_b = m.last_byte;
                        has_nl = (m.last_nl != 0);
                        dcol = m.nl_col;
                        shash = m.stem_hash;
                    }
                    push_token_event(0x20000u | tid, shash, last_b, has_nl, dcol);
                    tok_state_ = 0;
                    c1_ctx_ = ch;
                    c1_class_ = byte_class(last_b);
                } else {
                    tok_state_ = (int)(r - 1);
                    tok_prefix_idx_ = dict_->code_idx[ch];
                    tok_prefix_byte_ = ch;
                    c1_ctx_ = ch;
                    c1_class_ = 15;
                }
            }
        }
        const bool is_b2 = tok_state_ >= 2;
        if (is_b2 && (bits_ & 256)) {
            const size_t base = (size_t)tok_prefix_idx_ << 8;
            if (base < dict_->dict2.size()) {
                const size_t rem = dict_->dict2.size() - base;
                b2_max_ = (rem >= 256) ? 255 : (int)(rem - 1);
            }
        }
        const uint64_t h2 = (uint64_t)c1_ | ((uint64_t)c2_ << 8);
        const uint64_t h3 = h2 | ((uint64_t)c3_ << 16);
        const uint64_t h4 = h3 | ((uint64_t)c4_ << 24);
        const uint64_t h6 = h4 | ((uint64_t)c5_ << 32) | ((uint64_t)c6_ << 40);
        const uint64_t st_salt = is_b2 ? ((uint64_t)tok_prefix_byte_ * 0x9e3779b97f4a7c15ULL) : 0ULL;
        const uint64_t p_salt = is_b2 ? ((uint64_t)(tok_prefix_idx_ + 1) * 0xbf58476d1ce4e5b9ULL) : 0ULL;
        const uint32_t pt_col = (tcol_ < 256) ? prev_tline_[tcol_] : 0;
        const uint32_t pt_next = (tcol_ + 1 < 256) ? prev_tline_[tcol_ + 1] : 0;
        h_[0] = h2 ^ 0x1111ULL;
        h_[1] = h3 ^ 0x2222ULL;
        h_[2] = h4 ^ 0x3333ULL;
        h_[3] = h6 ^ 0x4444ULL;
        uint64_t h8 = h6;
        if (pos >= 8) std::memcpy(&h8, buf_ + pos - 8, 8);
        h_[4] = h8 ^ 0x5555ULL;
        h_[5] = w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)sep_ << 56) ^ st_salt ^ 0x6666ULL;
        h_[6] = ((uint64_t)s1_ * 0x9e3779b97f4a7c15ULL) ^ p_salt ^ 0x7777ULL;
        h_[7] = ((uint64_t)s1_ ^ ((uint64_t)s2_ << 32)) ^ p_salt ^ 0x8888ULL;
        h_[8] = ((uint64_t)s1_ ^ ((uint64_t)s2_ << 21) ^ ((uint64_t)s3_ << 42)) ^ p_salt ^ 0x9999ULL;
        h_[9] = ((uint64_t)t2_ * 0xbf58476d1ce4e5b9ULL) ^ st_salt ^ 0xaaaaULL;
        h_[10] = ((uint64_t)t1_ ^ ((uint64_t)t3_ << 20)) ^ ((uint64_t)last_orig_byte_ << 48) ^ st_salt ^ 0xbbbbULL;
        h_[11] = ((uint64_t)pt_col ^ ((uint64_t)pt_next << 20) ^ ((uint64_t)(tcol_ & 63) << 40)) ^ st_salt ^ 0xccccULL;
    }

    inline void feed_orig_byte(uint8_t ch) noexcept {
        const bool is_w = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                          (ch >= '0' && ch <= '9') || ch == '_' || ch >= 128;
        if (is_w) {
            const uint8_t lc = (ch >= 'A' && ch <= 'Z') ? (ch + 32) : ch;
            w0_ = w0_ * 0x100000001b3ULL ^ lc;
            if (wlen_ < 31) ++wlen_;
        } else {
            if (wlen_ > 0) {
                w2_ = w1_;
                w1_ = w0_;
                w0_ = 0xcbf29ce484222325ULL;
                wlen_ = 0;
            }
            sep_ = ch;
        }
        ss_.update_byte(ch);
        if (!dict_) {
            if (ch == '\n') {
                prev_line_ = cur_line_;
                cur_line_.fill(0);
                col_ = 0;
            } else {
                if (col_ < 512) cur_line_[col_] = ch;
                if (col_ < 1023) ++col_;
            }
        }
    }

    inline void push_token_event(uint32_t tok_id, uint32_t stem_hash, uint8_t last_b,
                                 bool has_nl, uint8_t dcol) noexcept {
        t3_ = t2_; t2_ = t1_; t1_ = tok_id;
        s3_ = s2_; s2_ = s1_; s1_ = stem_hash;
        last_orig_byte_ = last_b;
        const uint32_t line_val = tok_id;
        if (has_nl) {
            prev_tline_ = cur_tline_;
            cur_tline_.fill(0);
            tcol_ = 0;
            if (dcol > 0) { cur_tline_[0] = line_val; tcol_ = 1; }
        } else {
            if (tcol_ < 256) cur_tline_[tcol_] = line_val;
            if (tcol_ < 1023) ++tcol_;
        }
    }

    static inline int byte_class(uint8_t c) noexcept {
        if (c == '\n' || c == '\r') return 0;
        if (c == ' ' || c == '\t') return 1;
        if (c >= 'a' && c <= 'z') return 2;
        if (c >= 'A' && c <= 'Z') return 3;
        if (c >= '0' && c <= '9') return 4;
        if (c == '(' || c == '[' || c == '{') return 5;
        if (c == ')' || c == ']' || c == '}') return 6;
        if (c == '.' || c == ',' || c == ':' || c == ';') return 7;
        if (c == '=' || c == '+' || c == '-' || c == '*' || c == '/') return 8;
        if (c == '\'' || c == '"' || c == '`') return 9;
        if (c == '_') return 10;
        if (c < 32) return 11;
        if (c < 128) return 12;
        if (c < 192) return 13;
        if (c < 224) return 14;
        return 15;
    }

    const uint8_t *buf_;
    const DynDict *dict_;
    uint16_t bits_;
    int bit_idx_ = 0;
    int c0_ = 1;
    uint8_t c1_ = 0, c2_ = 0, c3_ = 0, c4_ = 0, c5_ = 0, c6_ = 0;
    uint8_t c1_ctx_ = 0;
    int c1_class_ = 0;
    int b2_max_ = 255;

    // text/token state
    uint64_t w0_ = 0xcbf29ce484222325ULL, w1_ = 0, w2_ = 0;
    int wlen_ = 0;
    uint8_t sep_ = 0;
    std::array<uint8_t, 512> prev_line_, cur_line_;
    int col_ = 0;
    int tok_state_ = 0;
    uint8_t tok_prefix_idx_ = 0, tok_prefix_byte_ = 0, last_orig_byte_ = 0;
    uint32_t t1_ = 0, t2_ = 0, t3_ = 0, s1_ = 0, s2_ = 0, s3_ = 0;
    std::array<uint32_t, 256> prev_tline_, cur_tline_;
    int tcol_ = 0;
    StructuralState ss_;

    // hashed contexts
    uint64_t h_[NH] = {};
    uint32_t act_ = 0xfffu;
    int hbits_[NH] = {};
    ZeroBuf<Bucket> ht_[NH];
    uint8_t *cur_[NH] = {};
    uint8_t *sp_[NH] = {};
    uint8_t st_[NH] = {};
    uint16_t si_[NH] = {};
    int cbank_ = 0;
    SMap sm_[NH];

    // direct
    std::vector<uint16_t> o1_, o0_;
    int o1i_ = 0;

    // match
    uint16_t msm_[64 * 2];
    int mi_ = -1;
    int mlog_ = 18;
    std::vector<uint32_t> mht_;
    uint32_t mptr_ = 0;
    int mlen_ = 0;
    uint8_t mbyte_ = 0;
    int mbin_ = 0;

#if CMX_TOP3
    Top3Bank16 top_;
    uint64_t th_[16] = {};
#endif

    // mixing
    alignas(16) int16_t in_[NINP + 8] = {};
    std::vector<wt_t> w_;
    int sel_[NMIX] = {};
    int sel0_hi_ = 0, sel1_hi_ = 0, sel2_hi_ = 0;
    [[maybe_unused]] int sel3_hi_ = 0;
#if CMX_LRD
    std::vector<uint8_t> wn_;
#endif
    int d1_[NMIX] = {};
    int pm_[NMIX] = {};
    int32_t wl2_[8 * 16][4] = {};
    int sel2_ = 0;
    int dmix_ = 0;
    int pmix12_ = 2048;
    int apm2_hi_ = 0;
    Apm apm1_, apm2_;
#if CMX_APM3
    Apm apm3_;
    uint32_t apm3_hi_ = 0;
#endif
};

// ------------------------------------------------------------------ block coder
// Incremental encoder: the block can be coded in several advance() steps (the
// encoder-side candidate race samples emitted() between steps); finish()
// produces exactly the bytes of a one-shot encode.
// The coder arithmetic is exactly RangeEncoder's (carry-less, 32-bit, p16),
// kept in locals inside advance() so the hot loop holds it in registers.
class StreamEncoder {
public:
    StreamEncoder(const uint8_t *in, uint32_t len, const DynDict *dict, uint16_t cm_bits)
        : in_(in), len_(len), m_(std::make_unique<Model>(in, len, dict, cm_bits)) {
        out_.reserve(len / 2 + 64);
    }
    void advance(uint32_t to) {
        if (to > len_) to = len_;
        Model &m = *m_;
        uint32_t x1 = x1_, x2 = x2_;
        std::vector<uint8_t> &out = out_;
        for (uint32_t pos = pos_; pos < to; ++pos) {
            m.start_byte(pos);
            const uint8_t b = in_[pos];
            for (int i = 7; i >= 0; --i) {
                const int bit = (b >> i) & 1;
                const uint16_t p16 = m.p();
                const uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * p16) >> 16);
                if (bit) x2 = xmid; else x1 = xmid + 1;
                while (((x1 ^ x2) & 0xFF000000u) == 0u) {
                    out.push_back((uint8_t)(x2 >> 24));
                    x1 <<= 8;
                    x2 = (x2 << 8) | 0xFFu;
                }
                m.update(bit);
            }
            m.finish_byte(b);
        }
        if (to > pos_) pos_ = to;
        x1_ = x1;
        x2_ = x2;
    }
    size_t emitted() const noexcept { return out_.size(); }
    std::vector<uint8_t> finish() {
        advance(len_);
        out_.push_back((uint8_t)(x1_ >> 24));
        out_.push_back((uint8_t)(x1_ >> 16));
        out_.push_back((uint8_t)(x1_ >> 8));
        out_.push_back((uint8_t)(x1_));
        return std::move(out_);
    }
private:
    const uint8_t *in_;
    uint32_t len_;
    uint32_t pos_ = 0;
    uint32_t x1_ = 0, x2_ = 0xFFFFFFFFu;
    std::vector<uint8_t> out_;
    std::unique_ptr<Model> m_;
};

static inline std::vector<uint8_t> encode(const uint8_t *in, uint32_t len, const DynDict *dict, uint16_t cm_bits) {
    StreamEncoder s(in, len, dict, cm_bits);
    return s.finish();
}

static inline bool decode(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t len,
                          const DynDict *dict, uint16_t cm_bits) {
    auto m = std::make_unique<Model>(out, len, dict, cm_bits);
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < len; ++pos) {
        if (dec.eof_error()) return false;
        m->start_byte(pos);
        int c = 0;
        for (int i = 0; i < 8; ++i) {
            const int bit = dec.decode(m->p());
            m->update(bit);
            c = (c << 1) | bit;
        }
        out[pos] = (uint8_t)c;
        m->finish_byte((uint8_t)c);
    }
    return !dec.eof_error() && dec.finished_exactly();
}

} // namespace cmx
