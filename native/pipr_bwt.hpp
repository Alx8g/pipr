// pipr_bwt.hpp -- zero-external-dependency parallel whole-block BWT+QLFC.
//
// Copyright (c) 2026 Cognition / pipr war-room contributors.
//
// The suffix sorting and inverse BWT come from libsais 2.12.2 (pipr_libsais.hpp,
// generated with its OpenMP pragmas rewritten onto the std::thread runtime in
// pipr_omp.hpp), Copyright (c) 2021-2026 Ilya Grebnov <ilya.grebnov@gmail.com>,
// licensed under Apache-2.0 WITH LLVM-exception.  The QLFC entropy stage is a
// clean self-contained implementation of the published libbsc QLFC design
// (Apache-2.0, Copyright Ilya Grebnov and contributors); no libbsc or libsais
// object files, shared libraries, OpenMP runtime, or other external
// dependencies are required.  See the upstream projects for full license texts.
//
// PBWT v2 block: LZP (prefetched; optional chunk table for very large blocks),
// libsais_bwt_aux in BWT mode (no separate SA->L pass) with sampled aux
// indexes, QLFC in 8-aligned independent segments, libsais_unbwt_aux decoding
// two symbols per LF step on parallel chains.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef PIPR_BWT_HPP_INCLUDED
#define PIPR_BWT_HPP_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#define PIPR_BWT_HAVE_HW_CRC32 1
#else
#define PIPR_BWT_HAVE_HW_CRC32 0
#endif


#include "pipr_libsais.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>

#ifndef ALPHABET_SIZE
#define ALPHABET_SIZE 256
#endif

// ===========================================================================
// pipr std::thread parallel container format, hardened LZP, inverse BWT,
// segmented entropy scheduling, CRC32, and public API implementation.
// ===========================================================================

namespace pipr_bwt_detail {

// The QLFC core below is a clean self-contained implementation of the published
// libbsc QLFC design (Apache-2.0, Copyright Ilya Grebnov and contributors):
// run-collapsed reverse MTF ranks, exponent+mantissa coding, three adaptive
// counter lanes, logistic mixing, and SSE/APM probability maps. No libbsc code
// or object files are linked; the universal context-quantization tables and
// model constants are encoded in this file for self-containment.
#ifndef INLINE
#define INLINE inline
#endif
#ifndef NOINLINE
#define NOINLINE __attribute__((noinline))
#endif
#ifndef RESTRICT
#define RESTRICT __restrict
#endif
#ifndef ALIGNED
#define ALIGNED(x)
#endif
// Feature levels follow libbsc's ordering (A64 below SSE2) so that the
// ">= SSE2" x86 paths stay off on AArch64 while the NEON paths turn on.
#define LIBBSC_CPU_FEATURE_NONE 0
#define LIBBSC_CPU_FEATURE_A64 1
#define LIBBSC_CPU_FEATURE_SSE2 2
#define LIBBSC_CPU_FEATURE_SSE41 4
#define LIBBSC_CPU_FEATURE_AVX 5
#define LIBBSC_CPU_FEATURE_AVX2 6
#if defined(__aarch64__) && !defined(__AARCH64EB__)
#define LIBBSC_CPU_FEATURE LIBBSC_CPU_FEATURE_A64
#else
#define LIBBSC_CPU_FEATURE LIBBSC_CPU_FEATURE_NONE
#endif
#define LIBBSC_NOT_COMPRESSIBLE (-1)
static inline int bsc_bit_scan_reverse(uint32_t x) { return x == 0 ? 0 : 31 - __builtin_clz(x); }
static inline int bsc_bit_scan_forward(uint32_t x) { return __builtin_ctz(x); }
static inline int bsc_bit_scan_forward64(unsigned long long x) { return __builtin_ctzll(x); }
template <class T> static inline T bsc_unaligned_load(const void *p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

// Row r moves lanes 1..r down by one and puts lane 0 at lane r (MTF move of
// the front symbol to rank r inside one 16-byte vector).
alignas(64) static const unsigned char rank16_shuffle[16][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {1, 2, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {1, 2, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {1, 2, 3, 4, 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {1, 2, 3, 4, 5, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {1, 2, 3, 4, 5, 6, 7, 0, 8, 9, 10, 11, 12, 13, 14, 15},
    {1, 2, 3, 4, 5, 6, 7, 8, 0, 9, 10, 11, 12, 13, 14, 15},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 10, 11, 12, 13, 14, 15},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 11, 12, 13, 14, 15},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 12, 13, 14, 15},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 13, 14, 15},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 14, 15},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 15},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0},
};

// stretch_ext covers counter values p in [-2048, 6143] with the clamp to
// [0, 4096] folded into the table, so the hot lookup is add+mask+load instead
// of two compare/selects.  Counters only ever move toward their thresholds
// (all in [-370, 1670] here, i.e. p stays in [-370, 4466]), so the mask never
// wraps; it only keeps the access in bounds.  Output is bit-identical.
constexpr int kStretchExtBias = 2048;
constexpr int kStretchExtSize = 8192;
struct BscLut {
    std::array<int16_t, 4097> stretch{};
    std::array<int16_t, 4097> squash{};
    std::array<int16_t, kStretchExtSize> stretch_ext{};
    BscLut() {
        for (int i = 0; i <= 4096; ++i) {
            double p = std::clamp((double)i / 4096.0, 1.0 / 8192.0, 1.0 - 1.0 / 8192.0);
            stretch[i] = (int16_t)std::clamp((int)std::llround(std::log(p / (1.0 - p)) * 256.0), -2047, 2047);
        }
        for (int d = -2048; d <= 2048; ++d) {
            double p = 1.0 / (1.0 + std::exp(-(double)d / 256.0));
            squash[d + 2048] = (int16_t)std::clamp((int)std::llround(p * 4096.0), 0, 4096);
        }
        for (int i = 0; i < kStretchExtSize; ++i) stretch_ext[i] = stretch[std::clamp(i - kStretchExtBias, 0, 4096)];
    }
};
static const BscLut G_BSC_LUT;
static inline int bsc_stretch(const int p) {
    return G_BSC_LUT.stretch_ext[(unsigned)(p + kStretchExtBias) & (unsigned)(kStretchExtSize - 1)];
}
// Every caller passes s in [-2048, 2048] (the mixer clamps to +-2047 first).
static inline int bsc_squash(const int s) { return G_BSC_LUT.squash[s + 2048]; }

// Binary range coder whose probability argument is P(bit0) in Q12, matching the
// QLFC model. It is byte-aligned, deterministic, and symmetric.
class RangeCoder {
public:
    INLINE void InitEncoder(unsigned char *output, int outputSize) {
        out_ = output; cap_ = (size_t)outputSize; pos_ = 0; x1_ = 0; x2_ = 0xffffffffu;
    }
    INLINE bool CheckEOB() { return pos_ + 16 >= cap_; }
    INLINE int FinishEncoder() {
        put((uint8_t)(x1_ >> 24)); put((uint8_t)(x1_ >> 16)); put((uint8_t)(x1_ >> 8)); put((uint8_t)x1_);
        return (int)pos_;
    }
    INLINE void EncodeBit0(int probability) { encode_bit(0, probability); }
    INLINE void EncodeBit1(int probability) { encode_bit(1, probability); }
    INLINE void EncodeBit(unsigned int bit, int probability) { encode_bit((int)bit, probability); }
    INLINE void EncodeBit(unsigned int bit) { encode_bit((int)bit, 2048); }
    INLINE void EncodeByte(unsigned int byte) { for (int b = 7; b >= 0; --b) encode_bit((byte >> b) & 1, 2048); }
    INLINE void EncodeWord(unsigned int word) { for (int b = 31; b >= 0; --b) encode_bit((word >> b) & 1, 2048); }

    INLINE void InitDecoder(const unsigned char *input, size_t input_size) {
        in_ = input; inlen_ = input_size; inpos_ = 0; overread_ = false; x1_ = 0; x2_ = 0xffffffffu; x_ = 0;
        for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | read_byte();
    }
    INLINE void InitDecoder(const RangeCoder &o) {
        in_ = o.in_; inlen_ = o.inlen_; inpos_ = o.inpos_; overread_ = o.overread_; x1_ = o.x1_; x2_ = o.x2_; x_ = o.x_;
    }
    INLINE bool overread() const { return overread_; }
    INLINE int PeakBit(int probability) {
        renorm_dec();
        last_mid_ = mid(probability);
        return x_ > last_mid_;
    }
    INLINE void DecodeBit0(int probability) { x2_ = mid(probability); }
    INLINE void DecodeBit1(int probability) { x1_ = mid(probability) + 1; }
    INLINE unsigned int DecodeBit(int probability) {
        renorm_dec();
        uint32_t m = mid(probability);
        if (x_ <= m) { x2_ = m; return 0; }
        x1_ = m + 1; return 1;
    }
    INLINE unsigned int DecodeBit() { return DecodeBit(2048); }
    INLINE unsigned int DecodeWord() { unsigned int v = 0; for (int b = 0; b < 32; ++b) v = (v << 1) | DecodeBit(2048); return v; }

private:
    INLINE uint32_t mid(int probability) const {
        probability = std::clamp(probability, 1, 4095);
        return x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * (uint32_t)probability) >> 12);
    }
    INLINE void encode_bit(int bit, int probability) {
        uint32_t m = mid(probability);
        if (bit) x1_ = m + 1; else x2_ = m;
        while (((x1_ ^ x2_) & 0xff000000u) == 0) {
            put((uint8_t)(x2_ >> 24));
            x1_ <<= 8; x2_ = (x2_ << 8) | 0xffu;
        }
    }
    INLINE void renorm_dec() {
        while (((x1_ ^ x2_) & 0xff000000u) == 0) {
            x1_ <<= 8; x2_ = (x2_ << 8) | 0xffu; x_ = (x_ << 8) | read_byte();
        }
    }
    INLINE void put(uint8_t b) { if (pos_ < cap_) out_[pos_] = b; ++pos_; }
    INLINE uint8_t read_byte() {
        if (inpos_ < inlen_) return in_[inpos_++];
        overread_ = true;
        ++inpos_;
        return 0;
    }
    unsigned char *out_ = nullptr;
    const unsigned char *in_ = nullptr;
    size_t cap_ = 0, pos_ = 0, inpos_ = 0, inlen_ = 0;
    bool overread_ = false;
    uint32_t x1_ = 0, x2_ = 0xffffffffu, x_ = 0, last_mid_ = 0;
};

struct ProbabilityCounter
{

public:

    static INLINE void UpdateBit(unsigned int bit, short & probability, const int threshold0, const int adaptationRate0, const int threshold1, const int adaptationRate1)
    {
        int delta0 = probability * adaptationRate0 - ((4096 - threshold0) * adaptationRate0 - 4095);
        int delta1 = probability * adaptationRate1 - (threshold1 * adaptationRate1);
        
        probability = probability - ((bit ? delta1 : delta0) >> 12);
    }

    static INLINE void UpdateBit(short & probability, const int * update)
    {
        probability = probability - ((probability * update[0] - update[1]) >> 12);
    }


    static INLINE void UpdateBit0(short & probability, const int threshold, const int adaptationRate)
    {
        probability = probability + (((4096 - threshold - probability) * adaptationRate) >> 12);
    };

    static INLINE void UpdateBit1(short & probability, const int threshold, const int adaptationRate)
    {
        probability = probability - (((probability - threshold) * adaptationRate) >> 12);
    };

    /* Two adjacent entries in 16-bit lanes: the mixer's map values stay within [-271, 4299] and its rates below 2048, so the */
    /* differences and 16 * adaptationRate fit 16 bits and the multiply high is exactly (difference * adaptationRate) >> 12. */
    static INLINE void UpdatePairBit0(short * probability, const int threshold, const int adaptationRate)
    {
#if LIBBSC_CPU_FEATURE >= LIBBSC_CPU_FEATURE_SSE2
        __m128i pair = _mm_cvtsi32_si128(bsc_unaligned_load<int>((const unsigned char *)probability));
        pair = _mm_add_epi16(pair, _mm_mulhi_epi16(_mm_sub_epi16(_mm_set1_epi16((short)(4096 - threshold)), pair), _mm_set1_epi16((short)(adaptationRate << 4))));
        bsc_unaligned_store<int>((unsigned char *)probability, _mm_cvtsi128_si32(pair));
#else
        UpdateBit0(probability[0], threshold, adaptationRate);
        UpdateBit0(probability[1], threshold, adaptationRate);
#endif
    };

    static INLINE void UpdatePairBit1(short * probability, const int threshold, const int adaptationRate)
    {
#if LIBBSC_CPU_FEATURE >= LIBBSC_CPU_FEATURE_SSE2
        __m128i pair = _mm_cvtsi32_si128(bsc_unaligned_load<int>((const unsigned char *)probability));
        pair = _mm_sub_epi16(pair, _mm_mulhi_epi16(_mm_sub_epi16(pair, _mm_set1_epi16((short)threshold)), _mm_set1_epi16((short)(adaptationRate << 4))));
        bsc_unaligned_store<int>((unsigned char *)probability, _mm_cvtsi128_si32(pair));
#else
        UpdateBit1(probability[0], threshold, adaptationRate);
        UpdateBit1(probability[1], threshold, adaptationRate);
#endif
    };

    template <int R> static INLINE void UpdateBit(unsigned int bit, short & probability, const int threshold0, const int threshold1)
    {
        probability = probability - ((probability - (bit ? threshold1 : threshold0)) >> R);
    }

    template <int R> static INLINE void UpdateBitMask(unsigned int mask, short & probability, const int value, const int threshold0, const int threshold1)
    {
        probability = (short)(value - ((value - (threshold0 + ((threshold1 - threshold0) & (int)mask))) >> R));
    }

    template <int R> static INLINE void UpdateBit(short & probability, const int threshold)
    {
        probability = probability - ((probability - threshold) >> R);
    };
};

struct ProbabilityMixer
{

private:

    short stretchedProbability0;
    short stretchedProbability1;
    short stretchedProbability2;
    int   mixedProbability;
    int   index;

    short probabilityMap[17];

    int weight0;
    int weight1;
    int weight2;

public:

    INLINE void Init()
    {
        weight0 = weight1 = 2048 << 5; weight2 = 0;
        for (int p = 0; p < 17; ++p)
        {
            probabilityMap[p] = bsc_squash((p - 8) * 256);
        }
    }

    INLINE int Mixup(const int probability0, const int probability1, const int probability2)
    {
        stretchedProbability0 = bsc_stretch(probability0);
        stretchedProbability1 = bsc_stretch(probability1);
        stretchedProbability2 = bsc_stretch(probability2);

        short stretchedProbability = (int)((unsigned int)stretchedProbability0 * weight0 + (unsigned int)stretchedProbability1 * weight1 + (unsigned int)stretchedProbability2 * weight2) >> 17;

        if (stretchedProbability < -2047) stretchedProbability = -2047;
        if (stretchedProbability >  2047) stretchedProbability =  2047;

        index                       = (stretchedProbability + 2048) >> 8;
        const int weight            = stretchedProbability & 255;
        const int probability       = bsc_squash(stretchedProbability);
        const int mappedProbability = probabilityMap[index] + (((probabilityMap[index + 1] - probabilityMap[index]) * weight) >> 8);

        return mixedProbability = (3 * probability + mappedProbability) >> 2;
    };

    INLINE int MixupAndUpdateBit0(const int probability0,  const int probability1,  const int probability2,
                                  const int learningRate0, const int learningRate1, const int learningRate2,
                                  const int threshold,     const int adaptationRate
    )
    {
        const short stretchedProbability0 = bsc_stretch(probability0);
        const short stretchedProbability1 = bsc_stretch(probability1);
        const short stretchedProbability2 = bsc_stretch(probability2);

        short stretchedProbability = (int)((unsigned int)stretchedProbability0 * weight0 + (unsigned int)stretchedProbability1 * weight1 + (unsigned int)stretchedProbability2 * weight2) >> 17;

        if (stretchedProbability < -2047) stretchedProbability = -2047;
        if (stretchedProbability >  2047) stretchedProbability =  2047;

        const int weight            = stretchedProbability & 255;
        const int index             = (stretchedProbability + 2048) >> 8;
        const int probability       = bsc_squash(stretchedProbability);

        short * RESTRICT probabilityMapEntry = & probabilityMap[index];

        const int mappedProbability = probabilityMapEntry[0] + (((probabilityMapEntry[1] - probabilityMapEntry[0]) * weight) >> 8);
        const int mixedProbability  = (3 * probability + mappedProbability) >> 2;

        ProbabilityCounter::UpdatePairBit0(probabilityMapEntry, threshold, adaptationRate);

        const int eps = mixedProbability - 4095;

        weight0 -= (learningRate0 * eps * stretchedProbability0) >> 16;
        weight1 -= (learningRate1 * eps * stretchedProbability1) >> 16;
        weight2 -= (learningRate2 * eps * stretchedProbability2) >> 16;

        return mixedProbability;
    };

    INLINE int MixupAndUpdateBit1(const int probability0,  const int probability1,  const int probability2,
                                  const int learningRate0, const int learningRate1, const int learningRate2,
                                  const int threshold,     const int adaptationRate
    )
    {
        const short stretchedProbability0 = bsc_stretch(probability0);
        const short stretchedProbability1 = bsc_stretch(probability1);
        const short stretchedProbability2 = bsc_stretch(probability2);

        short stretchedProbability = (int)((unsigned int)stretchedProbability0 * weight0 + (unsigned int)stretchedProbability1 * weight1 + (unsigned int)stretchedProbability2 * weight2) >> 17;

        if (stretchedProbability < -2047) stretchedProbability = -2047;
        if (stretchedProbability >  2047) stretchedProbability =  2047;

        const int weight            = stretchedProbability & 255;
        const int index             = (stretchedProbability + 2048) >> 8;
        const int probability       = bsc_squash(stretchedProbability);

        short * RESTRICT probabilityMapEntry = & probabilityMap[index];

        const int mappedProbability = probabilityMapEntry[0] + (((probabilityMapEntry[1] - probabilityMapEntry[0]) * weight) >> 8);
        const int mixedProbability  = (3 * probability + mappedProbability) >> 2;

        ProbabilityCounter::UpdatePairBit1(probabilityMapEntry, threshold, adaptationRate);

        const int eps = mixedProbability - 1;

        weight0 -= (learningRate0 * eps * stretchedProbability0) >> 16;
        weight1 -= (learningRate1 * eps * stretchedProbability1) >> 16;
        weight2 -= (learningRate2 * eps * stretchedProbability2) >> 16;

        return mixedProbability;
    };

    INLINE void UpdateBit0(const int learningRate0, const int learningRate1, const int learningRate2,
                           const int threshold,     const int adaptationRate
    )
    {
        ProbabilityCounter::UpdatePairBit0(& probabilityMap[index], threshold, adaptationRate);

        const int eps = mixedProbability - 4095;

        weight0 -= (learningRate0 * eps * stretchedProbability0) >> 16;
        weight1 -= (learningRate1 * eps * stretchedProbability1) >> 16;
        weight2 -= (learningRate2 * eps * stretchedProbability2) >> 16;
    };

    INLINE void UpdateBit1(const int learningRate0, const int learningRate1, const int learningRate2,
                           const int threshold,     const int adaptationRate
    )
    {
        ProbabilityCounter::UpdatePairBit1(& probabilityMap[index], threshold, adaptationRate);

        const int eps = mixedProbability - 1;

        weight0 -= (learningRate0 * eps * stretchedProbability0) >> 16;
        weight1 -= (learningRate1 * eps * stretchedProbability1) >> 16;
        weight2 -= (learningRate2 * eps * stretchedProbability2) >> 16;
    };

};
const int M_RANK_TS_TH0 =    1; const int M_RANK_TS_AR0 =   57;
const int M_RANK_TS_TH1 = -111; const int M_RANK_TS_AR1 =   31;
const int M_RANK_TC_TH0 =  291; const int M_RANK_TC_AR0 =  250;
const int M_RANK_TC_TH1 =  154; const int M_RANK_TC_AR1 =  528;
const int M_RANK_TP_TH0 =  375; const int M_RANK_TP_AR0 =  163;
const int M_RANK_TP_TH1 =  313; const int M_RANK_TP_AR1 =  639;
const int M_RANK_TM_TH0 =  -41; const int M_RANK_TM_AR0 =   96;
const int M_RANK_TM_TH1 =   53; const int M_RANK_TM_AR1 =   49;
const int M_RANK_TM_LR0 =   20; const int M_RANK_TM_LR1 =   47;
const int M_RANK_TM_LR2 =   27;

const int M_RANK_ES_TH0 = -137; const int M_RANK_ES_AR0 =   17;
const int M_RANK_ES_TH1 =  482; const int M_RANK_ES_AR1 =   40;
const int M_RANK_EC_TH0 =   61; const int M_RANK_EC_AR0 =  192;
const int M_RANK_EC_TH1 =  200; const int M_RANK_EC_AR1 =  133;
const int M_RANK_EP_TH0 =   54; const int M_RANK_EP_AR0 = 1342;
const int M_RANK_EP_TH1 =  578; const int M_RANK_EP_AR1 = 1067;
const int M_RANK_EM_TH0 =  -11; const int M_RANK_EM_AR0 =  318;
const int M_RANK_EM_TH1 =  144; const int M_RANK_EM_AR1 =  848;
const int M_RANK_EM_LR0 =   49; const int M_RANK_EM_LR1 =   41;
const int M_RANK_EM_LR2 =   40;

const int M_RANK_MS_TH0 = -145; const int M_RANK_MS_AR0 =   18;
const int M_RANK_MS_TH1 =  114; const int M_RANK_MS_AR1 =   24;
const int M_RANK_MC_TH0 =  -43; const int M_RANK_MC_AR0 =   69;
const int M_RANK_MC_TH1 =  -36; const int M_RANK_MC_AR1 =   78;
const int M_RANK_MP_TH0 =   -2; const int M_RANK_MP_AR0 = 1119;
const int M_RANK_MP_TH1 =   11; const int M_RANK_MP_AR1 = 1181;
const int M_RANK_MM_TH0 = -203; const int M_RANK_MM_AR0 =   20;
const int M_RANK_MM_TH1 = -271; const int M_RANK_MM_AR1 =   15;
const int M_RANK_MM_LR0 =  263; const int M_RANK_MM_LR1 =  175;
const int M_RANK_MM_LR2 =   17;

const int M_RANK_PS_TH0 =  -99; const int M_RANK_PS_AR0 =   32;
const int M_RANK_PS_TH1 =  318; const int M_RANK_PS_AR1 =   42;
const int M_RANK_PC_TH0 =   17; const int M_RANK_PC_AR0 =  101;
const int M_RANK_PC_TH1 = 1116; const int M_RANK_PC_AR1 =  246;
const int M_RANK_PP_TH0 =   22; const int M_RANK_PP_AR0 =  964;
const int M_RANK_PP_TH1 =   -2; const int M_RANK_PP_AR1 = 1110;
const int M_RANK_PM_TH0 = -194; const int M_RANK_PM_AR0 =   21;
const int M_RANK_PM_TH1 = -129; const int M_RANK_PM_AR1 =   20;
const int M_RANK_PM_LR0 =  480; const int M_RANK_PM_LR1 =  202;
const int M_RANK_PM_LR2 =   17;

const int M_RUN_TS_TH0 =  -93; const int M_RUN_TS_AR0 =   34;
const int M_RUN_TS_TH1 =   -4; const int M_RUN_TS_AR1 =   51;
const int M_RUN_TC_TH0 =  139; const int M_RUN_TC_AR0 =  423;
const int M_RUN_TC_TH1 =  244; const int M_RUN_TC_AR1 =  162;
const int M_RUN_TP_TH0 =  275; const int M_RUN_TP_AR0 =  450;
const int M_RUN_TP_TH1 =   -6; const int M_RUN_TP_AR1 =  579;
const int M_RUN_TM_TH0 =  -68; const int M_RUN_TM_AR0 =   25;
const int M_RUN_TM_TH1 =    1; const int M_RUN_TM_AR1 =   64;
const int M_RUN_TM_LR0 =   15; const int M_RUN_TM_LR1 =   50;
const int M_RUN_TM_LR2 =   78;

const int M_RUN_ES_TH0 = -116; const int M_RUN_ES_AR0 =   31;
const int M_RUN_ES_TH1 =   43; const int M_RUN_ES_AR1 =   45;
const int M_RUN_EC_TH0 =  165; const int M_RUN_EC_AR0 =  222;
const int M_RUN_EC_TH1 =   30; const int M_RUN_EC_AR1 =  324;
const int M_RUN_EP_TH0 =  315; const int M_RUN_EP_AR0 =  857;
const int M_RUN_EP_TH1 =  109; const int M_RUN_EP_AR1 =  867;
const int M_RUN_EM_TH0 =  -14; const int M_RUN_EM_AR0 =  215;
const int M_RUN_EM_TH1 =   61; const int M_RUN_EM_AR1 =   73;
const int M_RUN_EM_LR0 =   35; const int M_RUN_EM_LR1 =   37;
const int M_RUN_EM_LR2 =   42;

const int M_RUN_MS_TH0 = -176; const int M_RUN_MS_AR0 =   14;
const int M_RUN_MS_TH1 = -141; const int M_RUN_MS_AR1 =   21;
const int M_RUN_MC_TH0 =   84; const int M_RUN_MC_AR0 =  172;
const int M_RUN_MC_TH1 =   37; const int M_RUN_MC_AR1 =  263;
const int M_RUN_MP_TH0 =    2; const int M_RUN_MP_AR0 =   15;
const int M_RUN_MP_TH1 = -197; const int M_RUN_MP_AR1 =   20;
const int M_RUN_MM_TH0 =  -27; const int M_RUN_MM_AR0 =  142;
const int M_RUN_MM_TH1 = -146; const int M_RUN_MM_AR1 =   27;
const int M_RUN_MM_LR0 =   51; const int M_RUN_MM_LR1 =   44;
const int M_RUN_MM_LR2 =   80;

[[maybe_unused]] const int F_RANK_TS_TH0 = -116; [[maybe_unused]] const int F_RANK_TS_AR0 =   33;
[[maybe_unused]] const int F_RANK_TS_TH1 =  -78; [[maybe_unused]] const int F_RANK_TS_AR1 =   34;
[[maybe_unused]] const int F_RANK_TC_TH0 =   -2; [[maybe_unused]] const int F_RANK_TC_AR0 =  282;
[[maybe_unused]] const int F_RANK_TC_TH1 =   12; [[maybe_unused]] const int F_RANK_TC_AR1 =  274;
[[maybe_unused]] const int F_RANK_TP_TH0 =    4; [[maybe_unused]] const int F_RANK_TP_AR0 =  697;
[[maybe_unused]] const int F_RANK_TP_TH1 =   55; [[maybe_unused]] const int F_RANK_TP_AR1 = 1185;
[[maybe_unused]] const int F_RANK_TM_LR0 =   17; [[maybe_unused]] const int F_RANK_TM_LR1 =   14;
[[maybe_unused]] const int F_RANK_TM_LR2 =    1;

[[maybe_unused]] const int F_RANK_ES_TH0 = -177; [[maybe_unused]] const int F_RANK_ES_AR0 =   23;
[[maybe_unused]] const int F_RANK_ES_TH1 = -370; [[maybe_unused]] const int F_RANK_ES_AR1 =   11;
[[maybe_unused]] const int F_RANK_EC_TH0 =  -14; [[maybe_unused]] const int F_RANK_EC_AR0 =  271;
[[maybe_unused]] const int F_RANK_EC_TH1 =    3; [[maybe_unused]] const int F_RANK_EC_AR1 =  308;
[[maybe_unused]] const int F_RANK_EP_TH0 =   -3; [[maybe_unused]] const int F_RANK_EP_AR0 =  788;
[[maybe_unused]] const int F_RANK_EP_TH1 =  135; [[maybe_unused]] const int F_RANK_EP_AR1 = 1364;
[[maybe_unused]] const int F_RANK_EM_LR0 =   22; [[maybe_unused]] const int F_RANK_EM_LR1 =    6;
[[maybe_unused]] const int F_RANK_EM_LR2 =    4;

[[maybe_unused]] const int F_RANK_MS_TH0 = -254; [[maybe_unused]] const int F_RANK_MS_AR0 =   16;
[[maybe_unused]] const int F_RANK_MS_TH1 = -177; [[maybe_unused]] const int F_RANK_MS_AR1 =   20;
[[maybe_unused]] const int F_RANK_MC_TH0 =  -55; [[maybe_unused]] const int F_RANK_MC_AR0 =   73;
[[maybe_unused]] const int F_RANK_MC_TH1 =  -54; [[maybe_unused]] const int F_RANK_MC_AR1 =   74;
[[maybe_unused]] const int F_RANK_MP_TH0 =   -6; [[maybe_unused]] const int F_RANK_MP_AR0 =  575;
[[maybe_unused]] const int F_RANK_MP_TH1 = 1670; [[maybe_unused]] const int F_RANK_MP_AR1 = 1173;
[[maybe_unused]] const int F_RANK_MM_LR0 =   15; [[maybe_unused]] const int F_RANK_MM_LR1 =   10;
[[maybe_unused]] const int F_RANK_MM_LR2 =    7;

[[maybe_unused]] const int F_RANK_PS_TH0 = -126; [[maybe_unused]] const int F_RANK_PS_AR0 =   32;
[[maybe_unused]] const int F_RANK_PS_TH1 = -126; [[maybe_unused]] const int F_RANK_PS_AR1 =   32;
[[maybe_unused]] const int F_RANK_PC_TH0 =  -33; [[maybe_unused]] const int F_RANK_PC_AR0 =  120;
[[maybe_unused]] const int F_RANK_PC_TH1 =  -25; [[maybe_unused]] const int F_RANK_PC_AR1 =  157;
[[maybe_unused]] const int F_RANK_PP_TH0 =   -6; [[maybe_unused]] const int F_RANK_PP_AR0 =  585;
[[maybe_unused]] const int F_RANK_PP_TH1 =  150; [[maybe_unused]] const int F_RANK_PP_AR1 =  275;
[[maybe_unused]] const int F_RANK_PM_LR0 =   16; [[maybe_unused]] const int F_RANK_PM_LR1 =   11;
[[maybe_unused]] const int F_RANK_PM_LR2 =    5;

[[maybe_unused]] const int F_RUN_TS_TH0 =  -68; [[maybe_unused]] const int F_RUN_TS_AR0 =   38;
[[maybe_unused]] const int F_RUN_TS_TH1 = -112; [[maybe_unused]] const int F_RUN_TS_AR1 =   36;
[[maybe_unused]] const int F_RUN_TC_TH0 =   -4; [[maybe_unused]] const int F_RUN_TC_AR0 =  221;
[[maybe_unused]] const int F_RUN_TC_TH1 =  -13; [[maybe_unused]] const int F_RUN_TC_AR1 =  231;
[[maybe_unused]] const int F_RUN_TP_TH0 =    0; [[maybe_unused]] const int F_RUN_TP_AR0 =    0;
[[maybe_unused]] const int F_RUN_TP_TH1 =    0; [[maybe_unused]] const int F_RUN_TP_AR1 =    0;
[[maybe_unused]] const int F_RUN_TM_LR0 =   14; [[maybe_unused]] const int F_RUN_TM_LR1 =   18;
[[maybe_unused]] const int F_RUN_TM_LR2 =    0;

[[maybe_unused]] const int F_RUN_ES_TH0 =  -90; [[maybe_unused]] const int F_RUN_ES_AR0 =   45;
[[maybe_unused]] const int F_RUN_ES_TH1 =  -92; [[maybe_unused]] const int F_RUN_ES_AR1 =   44;
[[maybe_unused]] const int F_RUN_EC_TH0 =   -3; [[maybe_unused]] const int F_RUN_EC_AR0 =  325;
[[maybe_unused]] const int F_RUN_EC_TH1 =  -11; [[maybe_unused]] const int F_RUN_EC_AR1 =  341;
[[maybe_unused]] const int F_RUN_EP_TH0 =   24; [[maybe_unused]] const int F_RUN_EP_AR0 =  887;
[[maybe_unused]] const int F_RUN_EP_TH1 =   -4; [[maybe_unused]] const int F_RUN_EP_AR1 =  765;
[[maybe_unused]] const int F_RUN_EM_LR0 =   14; [[maybe_unused]] const int F_RUN_EM_LR1 =   15;
[[maybe_unused]] const int F_RUN_EM_LR2 =    3;

[[maybe_unused]] const int F_RUN_MS_TH0 = -275; [[maybe_unused]] const int F_RUN_MS_AR0 =   14;
[[maybe_unused]] const int F_RUN_MS_TH1 = -185; [[maybe_unused]] const int F_RUN_MS_AR1 =   22;
[[maybe_unused]] const int F_RUN_MC_TH0 =  -18; [[maybe_unused]] const int F_RUN_MC_AR0 =  191;
[[maybe_unused]] const int F_RUN_MC_TH1 =  -15; [[maybe_unused]] const int F_RUN_MC_AR1 =  241;
[[maybe_unused]] const int F_RUN_MP_TH0 =  -73; [[maybe_unused]] const int F_RUN_MP_AR0 =   54;
[[maybe_unused]] const int F_RUN_MP_TH1 = -214; [[maybe_unused]] const int F_RUN_MP_AR1 =   19;
[[maybe_unused]] const int F_RUN_MM_LR0 =    7; [[maybe_unused]] const int F_RUN_MM_LR1 =   15;
[[maybe_unused]] const int F_RUN_MM_LR2 =   10;

[[maybe_unused]] const int F_RANK_M_UPDATE[3][2][2] =
{
    { { F_RANK_MS_AR0, (4096 - F_RANK_MS_TH0) * F_RANK_MS_AR0 - 4095 }, { F_RANK_MS_AR1, F_RANK_MS_TH1 * F_RANK_MS_AR1 } },
    { { F_RANK_MC_AR0, (4096 - F_RANK_MC_TH0) * F_RANK_MC_AR0 - 4095 }, { F_RANK_MC_AR1, F_RANK_MC_TH1 * F_RANK_MC_AR1 } },
    { { F_RANK_MP_AR0, (4096 - F_RANK_MP_TH0) * F_RANK_MP_AR0 - 4095 }, { F_RANK_MP_AR1, F_RANK_MP_TH1 * F_RANK_MP_AR1 } }
};

[[maybe_unused]] const int F_RANK_P_UPDATE[3][2][2] =
{
    { { F_RANK_PS_AR0, (4096 - F_RANK_PS_TH0) * F_RANK_PS_AR0 - 4095 }, { F_RANK_PS_AR1, F_RANK_PS_TH1 * F_RANK_PS_AR1 } },
    { { F_RANK_PC_AR0, (4096 - F_RANK_PC_TH0) * F_RANK_PC_AR0 - 4095 }, { F_RANK_PC_AR1, F_RANK_PC_TH1 * F_RANK_PC_AR1 } },
    { { F_RANK_PP_AR0, (4096 - F_RANK_PP_TH0) * F_RANK_PP_AR0 - 4095 }, { F_RANK_PP_AR1, F_RANK_PP_TH1 * F_RANK_PP_AR1 } }
};

[[maybe_unused]] const int F_RANK_P_NEAR = 512;

[[maybe_unused]] const int F_RUN_M_UPDATE[3][2][2] =
{
    { { F_RUN_MS_AR0, (4096 - F_RUN_MS_TH0) * F_RUN_MS_AR0 - 4095 }, { F_RUN_MS_AR1, F_RUN_MS_TH1 * F_RUN_MS_AR1 } },
    { { F_RUN_MC_AR0, (4096 - F_RUN_MC_TH0) * F_RUN_MC_AR0 - 4095 }, { F_RUN_MC_AR1, F_RUN_MC_TH1 * F_RUN_MC_AR1 } },
    { { F_RUN_MP_AR0, (4096 - F_RUN_MP_TH0) * F_RUN_MP_AR0 - 4095 }, { F_RUN_MP_AR1, F_RUN_MP_TH1 * F_RUN_MP_AR1 } }
};

[[maybe_unused]] const int F_RUN_M_NEAR = 512;

/* Where the row of the k-bit rank mantissa starts in a context's row of 256 counters (Rank.Mantissa below). */
static INLINE int bsc_qlfc_mantissa_row_start(int bitRankSize) { return 1 << bitRankSize; }

struct QlfcStatisticalModel1
{

public:

    struct Rank
    {
        short StaticModel;
        short StateModel[ALPHABET_SIZE];
        short CharModel[ALPHABET_SIZE];

        struct Exponent
        {
            short StaticModel[8];
            short StateModel[ALPHABET_SIZE][8];
            short CharModel[ALPHABET_SIZE][8];
        } Exponent;

        /* The k-bit mantissa (k = 1 to 7) is coded through the contexts 1 to 2^k - 1. The mantissas of all rank sizes share */
        /* one row of 256 counters per context: the k-bit mantissa's row starts at counter 2^k (its context c is 2^k + c).  */
        struct Mantissa
        {
            short StaticModel[256];
            short StateModel[ALPHABET_SIZE][256];
            short CharModel[ALPHABET_SIZE][256];
        } Mantissa;

        struct Escape
        {
            short StaticModel[ALPHABET_SIZE];
            short StateModel[ALPHABET_SIZE][ALPHABET_SIZE];
            short CharModel[ALPHABET_SIZE][ALPHABET_SIZE];
        } Escape;

    } Rank;

    struct Run
    {
        short StaticModel;
        short StateModel[ALPHABET_SIZE];
        short CharModel[ALPHABET_SIZE];

        struct Exponent
        {
            short StaticModel[32];
            short StateModel[ALPHABET_SIZE][32];
            short CharModel[ALPHABET_SIZE][32];
        } Exponent;

        struct Mantissa
        {
            short StaticModel[32];
            short StateModel[ALPHABET_SIZE][32];
            short CharModel[ALPHABET_SIZE][32];
        } Mantissa[32];

    } Run;
};

struct QlfcStatisticalModel2 : public QlfcStatisticalModel1
{

public:

    ProbabilityMixer mixerOfRank[ALPHABET_SIZE];
    ProbabilityMixer mixerOfRankExponent[8][8];
    ProbabilityMixer mixerOfRankMantissa[8];
    ProbabilityMixer mixerOfRankEscape[ALPHABET_SIZE];
    ProbabilityMixer mixerOfRun[ALPHABET_SIZE];
    ProbabilityMixer mixerOfRunExponent[32][32];
    ProbabilityMixer mixerOfRunMantissa[32];
};

struct QlfcStatisticalModel3
{

public:

    struct Rank
    {
        short Exponent[ALPHABET_SIZE][8];
        short Mantissa[ALPHABET_SIZE][256]; /* one row per character: the k-bit mantissa's row starts at counter 2^k */
    } Rank;

    struct Run
    {
        short Exponent[ALPHABET_SIZE][32];
        short Mantissa[ALPHABET_SIZE][32][32];
    } Run;
};

static std::vector<uint8_t> b64decode(const char *s) {
    std::array<int8_t, 256> tab{}; tab.fill(-1);
    const char *abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) tab[(uint8_t)abc[i]] = (int8_t)i;
    std::vector<uint8_t> out; int val = 0, bits = -8;
    for (const char *p = s; *p; ++p) {
        if (*p == '=') break;
        int d = tab[(uint8_t)*p]; if (d < 0) continue;
        val = (val << 6) | d; bits += 6;
        if (bits >= 0) { out.push_back((uint8_t)((val >> bits) & 255)); bits -= 8; }
    }
    return out;
}
static const char MODEL_RANK_STATE_B64[] =
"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";
static const char MODEL_RUN_STATE_B64[] =
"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";
static const std::vector<uint8_t> model_rank_state_table = b64decode(MODEL_RANK_STATE_B64);
static const std::vector<uint8_t> model_run_state_table = b64decode(MODEL_RUN_STATE_B64);
static inline int model_rank_state(const int contextRank4, const int contextRun, const int rankSizeHistory) {
    const int cr4 = contextRank4 < 0 ? 0 : (contextRank4 > 255 ? 255 : contextRank4);
    const int cr = contextRun < 0 ? 0 : (contextRun > 15 ? 15 : contextRun);
    const int rh = rankSizeHistory < 0 ? 0 : (rankSizeHistory > 7 ? 7 : rankSizeHistory);
    return model_rank_state_table[(cr << 11) | (cr4 << 3) | rh];
}
static inline int model_run_state(const int contextRank0, const int contextRun, const int rank, const int runSizeHistory) {
    const int cr0 = contextRank0 < 0 ? 0 : (contextRank0 > 7 ? 7 : contextRank0);
    const int cr = contextRun < 0 ? 0 : (contextRun > 15 ? 15 : contextRun);
    const int rr = rank < 0 ? 0 : (rank > 7 ? 7 : rank);
    const int rh = runSizeHistory < 0 ? 0 : (runSizeHistory > 7 ? 7 : runSizeHistory);
    return model_run_state_table[(cr0 << 10) | (cr << 6) | (rr << 3) | rh];
}

static void qlfc_fill_base(QlfcStatisticalModel1 *model) {
    int16_t *p = reinterpret_cast<int16_t *>(model);
    std::fill(p, p + sizeof(QlfcStatisticalModel1) / sizeof(int16_t), (int16_t)2048);
}
NOINLINE void bsc_qlfc_init_model(QlfcStatisticalModel1 *model) { qlfc_fill_base(model); }
NOINLINE void bsc_qlfc_init_model(QlfcStatisticalModel2 *model) {
    qlfc_fill_base(model);
    for (int i = 0; i < ALPHABET_SIZE; ++i) {
        model->mixerOfRank[i].Init(); model->mixerOfRankEscape[i].Init(); model->mixerOfRun[i].Init();
    }
    for (int bit = 0; bit < 8; ++bit) {
        model->mixerOfRankMantissa[bit].Init();
        for (int cx = 0; cx < 8; ++cx) model->mixerOfRankExponent[cx][bit].Init();
    }
    for (int bit = 0; bit < 32; ++bit) {
        model->mixerOfRunMantissa[bit].Init();
        for (int cx = 0; cx < 32; ++cx) model->mixerOfRunExponent[cx][bit].Init();
    }
}

#define QLFC_TRANSFORM_FUNCTION_NAME bsc_qlfc_transform
#define QLFC_ADAPTIVE_ENCODE_FUNCTION_NAME bsc_qlfc_adaptive_encode
#define QLFC_ADAPTIVE_DECODE_FUNCTION_NAME bsc_qlfc_adaptive_decode
unsigned char * QLFC_TRANSFORM_FUNCTION_NAME (const unsigned char * RESTRICT input, unsigned char * RESTRICT buffer, int n, unsigned char * RESTRICT MTFTable)
{
    unsigned char Flag[ALPHABET_SIZE];

    for (int i = 0; i < ALPHABET_SIZE; ++i) Flag[i] = 0;
    for (int i = 0; i < ALPHABET_SIZE; ++i) MTFTable[i] = i;

    if (input[n - 1] == 0)
    {
        MTFTable[0] = 1; MTFTable[1] = 0;
    }

    int index = n, nSymbols = 0;
    for (int i = n - 1; i >= 0;)
    {
        unsigned char currentChar = input[i--];
        for (; (i >= 0) && (input[i] == currentChar); --i) ;

        unsigned char previousChar = MTFTable[0], rank = 1; MTFTable[0] = currentChar;
        while (true)
        {
            unsigned char temporaryChar0 = MTFTable[rank + 0]; MTFTable[rank + 0] = previousChar;
            if (temporaryChar0 == currentChar) { rank += 0; break; }

            unsigned char temporaryChar1 = MTFTable[rank + 1]; MTFTable[rank + 1] = temporaryChar0;
            if (temporaryChar1 == currentChar) { rank += 1; break; }

            unsigned char temporaryChar2 = MTFTable[rank + 2]; MTFTable[rank + 2] = temporaryChar1;
            if (temporaryChar2 == currentChar) { rank += 2; break; }

            unsigned char temporaryChar3 = MTFTable[rank + 3]; MTFTable[rank + 3] = temporaryChar2;
            if (temporaryChar3 == currentChar) { rank += 3; break; }

            rank += 4; previousChar = temporaryChar3;
        }

        if (Flag[currentChar] == 0)
        {
            Flag[currentChar] = 1;
            rank = nSymbols++;
        }

        buffer[--index] = rank;
    }

    buffer[n - 1] = 1;

    for (int rank = 1; rank < ALPHABET_SIZE; ++rank)
    {
        if (Flag[MTFTable[rank]] == 0)
        {
            MTFTable[rank] = MTFTable[rank - 1];
            break;
        }
    }

    return buffer + index;
}
int QLFC_ADAPTIVE_ENCODE_FUNCTION_NAME (const unsigned char * input, unsigned char * output, unsigned char * buffer, int inputSize, int outputSize, QlfcStatisticalModel2 * model)
{
    unsigned char MTFTable[ALPHABET_SIZE];

    bsc_qlfc_init_model(model);

    int contextRank0 = 0;
    int contextRank4 = 0;
    int contextRun   = 0;
    int maxRank      = 7;
    int avgRank      = 0;

    unsigned char rankHistory[ALPHABET_SIZE], runHistory[ALPHABET_SIZE];
    for (int i = 0; i < ALPHABET_SIZE; ++i)
    {
        rankHistory[i] = runHistory[i] = 0;
    }

    unsigned char * rankArray = bsc_qlfc_transform(input, buffer, inputSize, MTFTable);

    RangeCoder coder;

    coder.InitEncoder(output, outputSize);
    coder.EncodeWord((unsigned int)inputSize);

    unsigned char usedChar[ALPHABET_SIZE];
    for (int i = 0; i < ALPHABET_SIZE; ++i) usedChar[i] = 0;

    int prevChar = -1;
    for (int rank = 0; rank < ALPHABET_SIZE; ++rank)
    {
        int currentChar = MTFTable[rank];

        for (int bit = 7; bit >= 0; --bit)
        {
            bool bit0 = false, bit1 = false;

            for (int c = (currentChar >> (bit + 1)) << (bit + 1); c < ((currentChar >> (bit + 1)) + 1) << (bit + 1); ++c)
            {
                if (c == prevChar || usedChar[c] == 0)
                {
                    if (c & (1 << bit)) bit1 = true; else bit0 = true;
                    if (bit0 && bit1) break;
                }
            }

            if (bit0 && bit1)
            {
                coder.EncodeBit(currentChar & (1 << bit));
            }
        }

        if (currentChar == prevChar)
        {
            maxRank = rank > 1 ? bsc_bit_scan_reverse(rank - 1) : 0;
            break;
        }

        prevChar = currentChar; usedChar[currentChar] = 1;
    }

    const unsigned char * inputEnd      = input  + inputSize;
    const unsigned char * rankArrayEnd  = buffer + inputSize;
    const unsigned char * inputTail     = inputEnd;
    const unsigned char * rankArrayTail = rankArrayEnd - 1;

    for (const unsigned char * p = inputEnd - 1; (p > input) && (inputEnd - p < 16); --p)
    {
        if (p[0] != p[-1]) { inputTail = p; rankArrayTail--; }
    }

    for (; rankArray < rankArrayEnd; )
    {
        if (coder.CheckEOB())
        {
            return LIBBSC_NOT_COMPRESSIBLE;
        }

        int currentChar = *input, runSize;
        {
            const unsigned char * inputStart = input++;

            if (rankArray < rankArrayTail)
            {
#if LIBBSC_CPU_FEATURE >= LIBBSC_CPU_FEATURE_SSE2
                __m128i v = _mm_set1_epi8(currentChar);

                while (true)
                {
                    int m = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)input), v)) ^ 0xffff;
                    if (m != 0)
                    {
                        input += bsc_bit_scan_forward((unsigned int)(m));
                        break;
                    }

                    input += 16;
                }
#elif LIBBSC_CPU_FEATURE == LIBBSC_CPU_FEATURE_A64
                unsigned long long v = currentChar; v |= (v << 8); v |= (v << 16); v |= (v << 32);

                while (true)
                {
                    unsigned long long m = bsc_unaligned_load<unsigned long long>(input) ^ v;
                    if (m != 0)
                    {
                        input += bsc_bit_scan_forward64(m) / 8;
                        break;
                    }

                    input += 8;
                }
#else
                while (*input == currentChar) { input++; }
#endif
            }
            else
            {
                if (input < inputTail) { input = inputTail; }
                while ((input < inputEnd) && (*input == currentChar)) { input++; }
            }

            runSize = (int)(input - inputStart);
        }

        int                 rank            =   *rankArray++;
        int                 history         =   rankHistory[currentChar];
        int                 state           =   model_rank_state(contextRank4, contextRun, history);

        short *            RESTRICT statePredictor  = & model->Rank.StateModel[state];
        short *            RESTRICT charPredictor   = & model->Rank.CharModel[currentChar];
        short *            RESTRICT staticPredictor = & model->Rank.StaticModel;
        ProbabilityMixer * RESTRICT mixer           = & model->mixerOfRank[currentChar];

        if (avgRank < 32)
        {
            if (rank == 1)
            {
                rankHistory[currentChar] = 0;

                int probability0 = *charPredictor, probability1 = *statePredictor, probability2 = *staticPredictor;

                ProbabilityCounter::UpdateBit0(*statePredictor,  M_RANK_TS_TH0, M_RANK_TS_AR0);
                ProbabilityCounter::UpdateBit0(*charPredictor,   M_RANK_TC_TH0, M_RANK_TC_AR0);
                ProbabilityCounter::UpdateBit0(*staticPredictor, M_RANK_TP_TH0, M_RANK_TP_AR0);

                coder.EncodeBit0(mixer->MixupAndUpdateBit0(probability0, probability1, probability2, M_RANK_TM_LR0, M_RANK_TM_LR1, M_RANK_TM_LR2, M_RANK_TM_TH0, M_RANK_TM_AR0));
            }
            else
            {
                {
                    int probability0 = *charPredictor, probability1 = *statePredictor, probability2 = *staticPredictor;

                    ProbabilityCounter::UpdateBit1(*statePredictor,  M_RANK_TS_TH1, M_RANK_TS_AR1);
                    ProbabilityCounter::UpdateBit1(*charPredictor,   M_RANK_TC_TH1, M_RANK_TC_AR1);
                    ProbabilityCounter::UpdateBit1(*staticPredictor, M_RANK_TP_TH1, M_RANK_TP_AR1);

                    coder.EncodeBit1(mixer->MixupAndUpdateBit1(probability0, probability1, probability2, M_RANK_TM_LR0, M_RANK_TM_LR1, M_RANK_TM_LR2, M_RANK_TM_TH1, M_RANK_TM_AR1));
                }

                int bitRankSize = bsc_bit_scan_reverse(rank); rankHistory[currentChar] = bitRankSize;

                statePredictor  = & model->Rank.Exponent.StateModel[state][0];
                charPredictor   = & model->Rank.Exponent.CharModel[currentChar][0];
                staticPredictor = & model->Rank.Exponent.StaticModel[0];
                mixer           = & model->mixerOfRankExponent[history < 1 ? 1 : history][1];

                for (int bit = 1; bit < bitRankSize; ++bit, ++statePredictor, ++charPredictor, ++staticPredictor)
                {
                    int probability0 = *charPredictor, probability1 = *statePredictor, probability2 = *staticPredictor;

                    ProbabilityCounter::UpdateBit1(*statePredictor,  M_RANK_ES_TH1, M_RANK_ES_AR1);
                    ProbabilityCounter::UpdateBit1(*charPredictor,   M_RANK_EC_TH1, M_RANK_EC_AR1);
                    ProbabilityCounter::UpdateBit1(*staticPredictor, M_RANK_EP_TH1, M_RANK_EP_AR1);

                    coder.EncodeBit1(mixer->MixupAndUpdateBit1(probability0, probability1, probability2, M_RANK_EM_LR0, M_RANK_EM_LR1, M_RANK_EM_LR2, M_RANK_EM_TH1, M_RANK_EM_AR1));

                    mixer = & model->mixerOfRankExponent[history <= bit ? bit + 1 : history][bit + 1];
                }
                if (bitRankSize < maxRank)
                {
                    int probability0 = *charPredictor, probability1 = *statePredictor, probability2 = *staticPredictor;

                    ProbabilityCounter::UpdateBit0(*statePredictor,  M_RANK_ES_TH0, M_RANK_ES_AR0);
                    ProbabilityCounter::UpdateBit0(*charPredictor,   M_RANK_EC_TH0, M_RANK_EC_AR0);
                    ProbabilityCounter::UpdateBit0(*staticPredictor, M_RANK_EP_TH0, M_RANK_EP_AR0);

                    coder.EncodeBit0(mixer->MixupAndUpdateBit0(probability0, probability1, probability2, M_RANK_EM_LR0, M_RANK_EM_LR1, M_RANK_EM_LR2, M_RANK_EM_TH0, M_RANK_EM_AR0));
                }

                statePredictor  = & model->Rank.Mantissa.StateModel[state][bsc_qlfc_mantissa_row_start(bitRankSize)];
                charPredictor   = & model->Rank.Mantissa.CharModel[currentChar][bsc_qlfc_mantissa_row_start(bitRankSize)];
                staticPredictor = & model->Rank.Mantissa.StaticModel[bsc_qlfc_mantissa_row_start(bitRankSize)];
                mixer           = & model->mixerOfRankMantissa[bitRankSize];

                for (int context = 1, bit = bitRankSize - 1; bit >= 0; --bit)
                {
                    if ((rank >> bit) & 1)
                    {
                        int probability0 = charPredictor[context], probability1 = statePredictor[context], probability2 = staticPredictor[context];

                        ProbabilityCounter::UpdateBit1(statePredictor[context],  M_RANK_MS_TH1, M_RANK_MS_AR1);
                        ProbabilityCounter::UpdateBit1(charPredictor[context],   M_RANK_MC_TH1, M_RANK_MC_AR1);
                        ProbabilityCounter::UpdateBit1(staticPredictor[context], M_RANK_MP_TH1, M_RANK_MP_AR1);

                        coder.EncodeBit1(mixer->MixupAndUpdateBit1(probability0, probability1, probability2, M_RANK_MM_LR0, M_RANK_MM_LR1, M_RANK_MM_LR2, M_RANK_MM_TH1, M_RANK_MM_AR1));

                        context += context + 1;
                    }
                    else
                    {
                        int probability0 = charPredictor[context], probability1 = statePredictor[context], probability2 = staticPredictor[context];

                        ProbabilityCounter::UpdateBit0(statePredictor[context],  M_RANK_MS_TH0, M_RANK_MS_AR0);
                        ProbabilityCounter::UpdateBit0(charPredictor[context],   M_RANK_MC_TH0, M_RANK_MC_AR0);
                        ProbabilityCounter::UpdateBit0(staticPredictor[context], M_RANK_MP_TH0, M_RANK_MP_AR0);

                        coder.EncodeBit0(mixer->MixupAndUpdateBit0(probability0, probability1, probability2, M_RANK_MM_LR0, M_RANK_MM_LR1, M_RANK_MM_LR2, M_RANK_MM_TH0, M_RANK_MM_AR0));

                        context += context;
                    }
                }
            }
        }
        else
        {
            rankHistory[currentChar] = (unsigned char)bsc_bit_scan_reverse(rank);

            statePredictor  = & model->Rank.Escape.StateModel[state][0];
            charPredictor   = & model->Rank.Escape.CharModel[currentChar][0];
            staticPredictor = & model->Rank.Escape.StaticModel[0];

            for (int context = 1, bit = maxRank; bit >= 0; --bit)
            {
                mixer = & model->mixerOfRankEscape[context];

                if ((rank >> bit) & 1)
                {
                    int probability0 = charPredictor[context], probability1 = statePredictor[context], probability2 = staticPredictor[context];

                    ProbabilityCounter::UpdateBit1(statePredictor[context],  M_RANK_PS_TH1, M_RANK_PS_AR1);
                    ProbabilityCounter::UpdateBit1(charPredictor[context],   M_RANK_PC_TH1, M_RANK_PC_AR1);
                    ProbabilityCounter::UpdateBit1(staticPredictor[context], M_RANK_PP_TH1, M_RANK_PP_AR1);

                    coder.EncodeBit1(mixer->MixupAndUpdateBit1(probability0, probability1, probability2, M_RANK_PM_LR0, M_RANK_PM_LR1, M_RANK_PM_LR2, M_RANK_PM_TH1, M_RANK_PM_AR1));

                    context += context + 1;
                }
                else
                {
                    int probability0 = charPredictor[context], probability1 = statePredictor[context], probability2 = staticPredictor[context];

                    ProbabilityCounter::UpdateBit0(statePredictor[context],  M_RANK_PS_TH0, M_RANK_PS_AR0);
                    ProbabilityCounter::UpdateBit0(charPredictor[context],   M_RANK_PC_TH0, M_RANK_PC_AR0);
                    ProbabilityCounter::UpdateBit0(staticPredictor[context], M_RANK_PP_TH0, M_RANK_PP_AR0);

                    coder.EncodeBit0(mixer->MixupAndUpdateBit0(probability0, probability1, probability2, M_RANK_PM_LR0, M_RANK_PM_LR1, M_RANK_PM_LR2, M_RANK_PM_TH0, M_RANK_PM_AR0));

                    context += context;
                }
            }
        }

        avgRank         =   (avgRank * 124 + rank * 4) >> 7;
        rank            =   rank - 1;
        history         =   runHistory[currentChar];
        state           =   model_run_state(contextRank0, contextRun, rank, history);
        statePredictor  = & model->Run.StateModel[state];
        charPredictor   = & model->Run.CharModel[currentChar];
        staticPredictor = & model->Run.StaticModel;
        mixer           = & model->mixerOfRun[currentChar];

        if (runSize == 1)
        {
            runHistory[currentChar] = (runHistory[currentChar] + 2) >> 2;

            int probability0 = *charPredictor, probability1 = *statePredictor, probability2 = *staticPredictor;

            ProbabilityCounter::UpdateBit0(*statePredictor,  M_RUN_TS_TH0, M_RUN_TS_AR0);
            ProbabilityCounter::UpdateBit0(*charPredictor,   M_RUN_TC_TH0, M_RUN_TC_AR0);
            ProbabilityCounter::UpdateBit0(*staticPredictor, M_RUN_TP_TH0, M_RUN_TP_AR0);

            coder.EncodeBit0(mixer->MixupAndUpdateBit0(probability0, probability1, probability2, M_RUN_TM_LR0, M_RUN_TM_LR1, M_RUN_TM_LR2, M_RUN_TM_TH0, M_RUN_TM_AR0));
        }
        else
        {
            {
                int probability0 = *charPredictor, probability1 = *statePredictor, probability2 = *staticPredictor;

                ProbabilityCounter::UpdateBit1(*statePredictor,  M_RUN_TS_TH1, M_RUN_TS_AR1);
                ProbabilityCounter::UpdateBit1(*charPredictor,   M_RUN_TC_TH1, M_RUN_TC_AR1);
                ProbabilityCounter::UpdateBit1(*staticPredictor, M_RUN_TP_TH1, M_RUN_TP_AR1);

                coder.EncodeBit1(mixer->MixupAndUpdateBit1(probability0, probability1, probability2, M_RUN_TM_LR0, M_RUN_TM_LR1, M_RUN_TM_LR2, M_RUN_TM_TH1, M_RUN_TM_AR1));
            }

            int bitRunSize = bsc_bit_scan_reverse(runSize); runHistory[currentChar] = (runHistory[currentChar] + 3 * bitRunSize + 3) >> 2;

            statePredictor  = & model->Run.Exponent.StateModel[state][0];
            charPredictor   = & model->Run.Exponent.CharModel[currentChar][0];
            staticPredictor = & model->Run.Exponent.StaticModel[0];
            mixer           = & model->mixerOfRunExponent[history < 1 ? 1 : history][1];

            for (int bit = 1; bit < bitRunSize; ++bit, ++statePredictor, ++charPredictor, ++staticPredictor)
            {
                int probability0 = *charPredictor, probability1 = *statePredictor, probability2 = *staticPredictor;

                ProbabilityCounter::UpdateBit1(*statePredictor,  M_RUN_ES_TH1, M_RUN_ES_AR1);
                ProbabilityCounter::UpdateBit1(*charPredictor,   M_RUN_EC_TH1, M_RUN_EC_AR1);
                ProbabilityCounter::UpdateBit1(*staticPredictor, M_RUN_EP_TH1, M_RUN_EP_AR1);

                coder.EncodeBit1(mixer->MixupAndUpdateBit1(probability0, probability1, probability2, M_RUN_EM_LR0, M_RUN_EM_LR1, M_RUN_EM_LR2, M_RUN_EM_TH1, M_RUN_EM_AR1));

                mixer = & model->mixerOfRunExponent[history <= bit ? bit + 1 : history][bit + 1];
            }
            {
                int probability0 = *charPredictor, probability1 = *statePredictor, probability2 = *staticPredictor;

                ProbabilityCounter::UpdateBit0(*statePredictor,  M_RUN_ES_TH0, M_RUN_ES_AR0);
                ProbabilityCounter::UpdateBit0(*charPredictor,   M_RUN_EC_TH0, M_RUN_EC_AR0);
                ProbabilityCounter::UpdateBit0(*staticPredictor, M_RUN_EP_TH0, M_RUN_EP_AR0);

                coder.EncodeBit0(mixer->MixupAndUpdateBit0(probability0, probability1, probability2, M_RUN_EM_LR0, M_RUN_EM_LR1, M_RUN_EM_LR2, M_RUN_EM_TH0, M_RUN_EM_AR0));
            }

            statePredictor  = & model->Run.Mantissa[bitRunSize].StateModel[state][0];
            charPredictor   = & model->Run.Mantissa[bitRunSize].CharModel[currentChar][0];
            staticPredictor = & model->Run.Mantissa[bitRunSize].StaticModel[0];
            mixer           = & model->mixerOfRunMantissa[bitRunSize];

            for (int context = 1, bit = bitRunSize - 1; bit >= 0; --bit)
            {
                if ((runSize >> bit) & 1)
                {
                    int probability0 = charPredictor[context], probability1 = statePredictor[context], probability2 = staticPredictor[context];

                    ProbabilityCounter::UpdateBit1(statePredictor[context],  M_RUN_MS_TH1, M_RUN_MS_AR1);
                    ProbabilityCounter::UpdateBit1(charPredictor[context],   M_RUN_MC_TH1, M_RUN_MC_AR1);
                    ProbabilityCounter::UpdateBit1(staticPredictor[context], M_RUN_MP_TH1, M_RUN_MP_AR1);

                    coder.EncodeBit1(mixer->MixupAndUpdateBit1(probability0, probability1, probability2, M_RUN_MM_LR0, M_RUN_MM_LR1, M_RUN_MM_LR2, M_RUN_MM_TH1, M_RUN_MM_AR1));

                    if (bitRunSize <= 5) context += context + 1; else context++;
                }
                else
                {
                    int probability0 = charPredictor[context], probability1 = statePredictor[context], probability2 = staticPredictor[context];

                    ProbabilityCounter::UpdateBit0(statePredictor[context],  M_RUN_MS_TH0, M_RUN_MS_AR0);
                    ProbabilityCounter::UpdateBit0(charPredictor[context],   M_RUN_MC_TH0, M_RUN_MC_AR0);
                    ProbabilityCounter::UpdateBit0(staticPredictor[context], M_RUN_MP_TH0, M_RUN_MP_AR0);

                    coder.EncodeBit0(mixer->MixupAndUpdateBit0(probability0, probability1, probability2, M_RUN_MM_LR0, M_RUN_MM_LR1, M_RUN_MM_LR2, M_RUN_MM_TH0, M_RUN_MM_AR0));

                    if (bitRunSize <= 5) context += context + 0; else context++;
                }
            }
        }

        contextRank0 = ((contextRank0 << 1) | (rank == 0   ? 1    : 0)) & 0x7;
        contextRank4 = ((contextRank4 << 2) | (rank < 3    ? rank : 3)) & 0xff;
        contextRun   = ((contextRun   << 1) | (runSize < 3 ? 1    : 0)) & 0xf;
    }

    return coder.FinishEncoder();
}
int QLFC_ADAPTIVE_DECODE_FUNCTION_NAME (const unsigned char * input, size_t input_size, unsigned char * output, int expected_output_size, QlfcStatisticalModel2 * model)
{
    RangeCoder coder;

    unsigned char ALIGNED(64) MTFTable[ALPHABET_SIZE];

    bsc_qlfc_init_model(model);

    int contextRank0 = 0;
    int contextRank4 = 0;
    int contextRun   = 0;
    int maxRank      = 7;
    int avgRank      = 0;

    unsigned char rankHistory[ALPHABET_SIZE], runHistory[ALPHABET_SIZE];
    for (int i = 0; i < ALPHABET_SIZE; ++i)
    {
        rankHistory[i] = runHistory[i] = 0;
    }

    coder.InitDecoder(input, input_size);
    int n = (int)coder.DecodeWord();
    if (n != expected_output_size || coder.overread()) return -1;

    unsigned char usedChar[ALPHABET_SIZE];
    for (int i = 0; i < ALPHABET_SIZE; ++i) usedChar[i] = 0;

    int prevChar = -1;
    for (int rank = 0; rank < ALPHABET_SIZE; ++rank)
    {
        int currentChar = 0;

        for (int bit = 7; bit >= 0; --bit)
        {
            bool bit0 = false, bit1 = false;

            for (int c = currentChar << (bit + 1); c < (currentChar + 1) << (bit + 1); ++c)
            {
                if (c == prevChar || usedChar[c] == 0)
                {
                    if (c & (1 << bit)) bit1 = true; else bit0 = true;
                    if (bit0 && bit1) break;
                }
            }

            if (bit0 && bit1)
            {
                currentChar += currentChar + coder.DecodeBit();
            }
            else
            {
                if (bit0) currentChar += currentChar + 0;
                if (bit1) currentChar += currentChar + 1;
            }
        }

        MTFTable[rank] =  currentChar;

        if (currentChar == prevChar)
        {
            maxRank = rank > 1 ? bsc_bit_scan_reverse(rank - 1) : 0;
            break;
        }

        prevChar = currentChar; usedChar[currentChar] = 1;
    }

    for (int i = 0; i < n;)
    {
        int                 currentChar     =   MTFTable[0];
        int                 history         =   rankHistory[currentChar];
        int                 state           =   model_rank_state(contextRank4, contextRun, history);

        short *            RESTRICT statePredictor  = & model->Rank.StateModel[state];
        short *            RESTRICT charPredictor   = & model->Rank.CharModel[currentChar];
        short *            RESTRICT staticPredictor = & model->Rank.StaticModel;
        ProbabilityMixer * RESTRICT mixer           = & model->mixerOfRank[currentChar];

        int rank = 1;
        if (avgRank < 32)
        {
            if (coder.DecodeBit(mixer->Mixup(*charPredictor, *statePredictor, *staticPredictor)))
            {
                ProbabilityCounter::UpdateBit1(*statePredictor,  M_RANK_TS_TH1, M_RANK_TS_AR1);
                ProbabilityCounter::UpdateBit1(*charPredictor,   M_RANK_TC_TH1, M_RANK_TC_AR1);
                ProbabilityCounter::UpdateBit1(*staticPredictor, M_RANK_TP_TH1, M_RANK_TP_AR1);
                mixer->UpdateBit1(M_RANK_TM_LR0, M_RANK_TM_LR1, M_RANK_TM_LR2, M_RANK_TM_TH1, M_RANK_TM_AR1);

                statePredictor  = & model->Rank.Exponent.StateModel[state][0];
                charPredictor   = & model->Rank.Exponent.CharModel[currentChar][0];
                staticPredictor = & model->Rank.Exponent.StaticModel[0];
                mixer           = & model->mixerOfRankExponent[history < 1 ? 1 : history][1];

                int bitRankSize = 1;
                while (true)
                {
                    if (bitRankSize == maxRank) break;
                    int probability = mixer->Mixup(*charPredictor, *statePredictor, *staticPredictor);
                    if (coder.PeakBit(probability))
                    {
                        ProbabilityCounter::UpdateBit1(*statePredictor,  M_RANK_ES_TH1, M_RANK_ES_AR1); statePredictor++;
                        ProbabilityCounter::UpdateBit1(*charPredictor,   M_RANK_EC_TH1, M_RANK_EC_AR1); charPredictor++;
                        ProbabilityCounter::UpdateBit1(*staticPredictor, M_RANK_EP_TH1, M_RANK_EP_AR1); staticPredictor++;
                        mixer->UpdateBit1(M_RANK_EM_LR0, M_RANK_EM_LR1, M_RANK_EM_LR2, M_RANK_EM_TH1, M_RANK_EM_AR1);
                        bitRankSize++;
                        mixer = & model->mixerOfRankExponent[history < bitRankSize ? bitRankSize : history][bitRankSize];
                        coder.DecodeBit1(probability);
                    }
                    else
                    {
                        ProbabilityCounter::UpdateBit0(*statePredictor,  M_RANK_ES_TH0, M_RANK_ES_AR0);
                        ProbabilityCounter::UpdateBit0(*charPredictor,   M_RANK_EC_TH0, M_RANK_EC_AR0);
                        ProbabilityCounter::UpdateBit0(*staticPredictor, M_RANK_EP_TH0, M_RANK_EP_AR0);
                        mixer->UpdateBit0(M_RANK_EM_LR0, M_RANK_EM_LR1, M_RANK_EM_LR2, M_RANK_EM_TH0, M_RANK_EM_AR0);
                        coder.DecodeBit0(probability);
                        break;
                    }
                }

                rankHistory[currentChar] = bitRankSize;

                statePredictor  = & model->Rank.Mantissa.StateModel[state][bsc_qlfc_mantissa_row_start(bitRankSize)];
                charPredictor   = & model->Rank.Mantissa.CharModel[currentChar][bsc_qlfc_mantissa_row_start(bitRankSize)];
                staticPredictor = & model->Rank.Mantissa.StaticModel[bsc_qlfc_mantissa_row_start(bitRankSize)];
                mixer           = & model->mixerOfRankMantissa[bitRankSize];

                for (int bit = bitRankSize - 1; bit >= 0; --bit)
                {
                    if (coder.DecodeBit(mixer->Mixup(charPredictor[rank], statePredictor[rank], staticPredictor[rank])))
                    {
                        ProbabilityCounter::UpdateBit1(statePredictor[rank],  M_RANK_MS_TH1, M_RANK_MS_AR1);
                        ProbabilityCounter::UpdateBit1(charPredictor[rank],   M_RANK_MC_TH1, M_RANK_MC_AR1);
                        ProbabilityCounter::UpdateBit1(staticPredictor[rank], M_RANK_MP_TH1, M_RANK_MP_AR1);
                        mixer->UpdateBit1(M_RANK_MM_LR0, M_RANK_MM_LR1, M_RANK_MM_LR2, M_RANK_MM_TH1, M_RANK_MM_AR1);
                        rank += rank + 1;
                    }
                    else
                    {
                        ProbabilityCounter::UpdateBit0(statePredictor[rank],  M_RANK_MS_TH0, M_RANK_MS_AR0);
                        ProbabilityCounter::UpdateBit0(charPredictor[rank],   M_RANK_MC_TH0, M_RANK_MC_AR0);
                        ProbabilityCounter::UpdateBit0(staticPredictor[rank], M_RANK_MP_TH0, M_RANK_MP_AR0);
                        mixer->UpdateBit0(M_RANK_MM_LR0, M_RANK_MM_LR1, M_RANK_MM_LR2, M_RANK_MM_TH0, M_RANK_MM_AR0);
                        rank += rank;
                    }
                }
            }
            else
            {
                rankHistory[currentChar] = 0;
                ProbabilityCounter::UpdateBit0(*statePredictor, M_RANK_TS_TH0,  M_RANK_TS_AR0);
                ProbabilityCounter::UpdateBit0(*charPredictor, M_RANK_TC_TH0,   M_RANK_TC_AR0);
                ProbabilityCounter::UpdateBit0(*staticPredictor, M_RANK_TP_TH0, M_RANK_TP_AR0);
                mixer->UpdateBit0(M_RANK_TM_LR0, M_RANK_TM_LR1, M_RANK_TM_LR2, M_RANK_TM_TH0, M_RANK_TM_AR0);
            }
        }
        else
        {
            statePredictor  = & model->Rank.Escape.StateModel[state][0];
            charPredictor   = & model->Rank.Escape.CharModel[currentChar][0];
            staticPredictor = & model->Rank.Escape.StaticModel[0];

            rank = 0;
            size_t context = 1;
            for (int bit = maxRank; bit >= 0; --bit)
            {
                mixer = & model->mixerOfRankEscape[context];

                if (coder.DecodeBit(mixer->Mixup(charPredictor[context], statePredictor[context], staticPredictor[context])))
                {
                    ProbabilityCounter::UpdateBit1(statePredictor[context],  M_RANK_PS_TH1, M_RANK_PS_AR1);
                    ProbabilityCounter::UpdateBit1(charPredictor[context],   M_RANK_PC_TH1, M_RANK_PC_AR1);
                    ProbabilityCounter::UpdateBit1(staticPredictor[context], M_RANK_PP_TH1, M_RANK_PP_AR1);
                    mixer->UpdateBit1(M_RANK_PM_LR0, M_RANK_PM_LR1, M_RANK_PM_LR2, M_RANK_PM_TH1, M_RANK_PM_AR1);
                    context += context + 1; rank += rank + 1;
                }
                else
                {
                    ProbabilityCounter::UpdateBit0(statePredictor[context],  M_RANK_PS_TH0, M_RANK_PS_AR0);
                    ProbabilityCounter::UpdateBit0(charPredictor[context],   M_RANK_PC_TH0, M_RANK_PC_AR0);
                    ProbabilityCounter::UpdateBit0(staticPredictor[context], M_RANK_PP_TH0, M_RANK_PP_AR0);
                    mixer->UpdateBit0(M_RANK_PM_LR0, M_RANK_PM_LR1, M_RANK_PM_LR2, M_RANK_PM_TH0, M_RANK_PM_AR0);
                    context += context; rank += rank;
                }
            }

            rankHistory[currentChar] = (unsigned char)bsc_bit_scan_reverse(rank);
        }

        {
#if LIBBSC_CPU_FEATURE >= LIBBSC_CPU_FEATURE_SSE41
            __m128i * MTFTable_p = (__m128i *)&MTFTable[rank & (-16)];
            __m128i r = _mm_load_si128(MTFTable_p); _mm_store_si128(MTFTable_p, _mm_shuffle_epi8(_mm_insert_epi8(r, currentChar, 0), _mm_load_si128((const __m128i *)&rank16_shuffle[rank & 15][0])));

            while ((--MTFTable_p) >= (__m128i *)MTFTable)
            {
                __m128i t = _mm_load_si128(MTFTable_p); _mm_store_si128(MTFTable_p, _mm_alignr_epi8(r, t, 1)); r = t;
            }
#elif LIBBSC_CPU_FEATURE == LIBBSC_CPU_FEATURE_A64
            uint8x16_t * MTFTable_p = (uint8x16_t *)&MTFTable[rank & (-16)];
            uint8x16_t r = vld1q_u8((const unsigned char *)MTFTable_p); vst1q_u8((unsigned char *)MTFTable_p, vqtbl1q_u8(vsetq_lane_u8((unsigned char)currentChar, r, 0), vld1q_u8((const unsigned char *)&rank16_shuffle[rank & 15][0])));
                    
            while ((--MTFTable_p) >= (uint8x16_t *)MTFTable)
            {
                uint8x16_t t = vld1q_u8((const unsigned char *)MTFTable_p); vst1q_u8((unsigned char *)MTFTable_p, vextq_u8(t, r, 1)); r = t;
            }
#else
            for (int r = 0; r < rank; ++r)
            {
                MTFTable[r] = MTFTable[r + 1];
            }
            MTFTable[rank] = currentChar;
#endif
        }

        avgRank         =   (avgRank * 124 + rank * 4) >> 7;
        rank            =   rank - 1;
        history         =   runHistory[currentChar];
        state           =   model_run_state(contextRank0, contextRun, rank, history);
        statePredictor  = & model->Run.StateModel[state];
        charPredictor   = & model->Run.CharModel[currentChar];
        staticPredictor = & model->Run.StaticModel;
        mixer           = & model->mixerOfRun[currentChar];

        if (coder.DecodeBit(mixer->Mixup(*charPredictor, *statePredictor, *staticPredictor)))
        {
            ProbabilityCounter::UpdateBit1(*statePredictor,  M_RUN_TS_TH1, M_RUN_TS_AR1);
            ProbabilityCounter::UpdateBit1(*charPredictor,   M_RUN_TC_TH1, M_RUN_TC_AR1);
            ProbabilityCounter::UpdateBit1(*staticPredictor, M_RUN_TP_TH1, M_RUN_TP_AR1);
            mixer->UpdateBit1(M_RUN_TM_LR0, M_RUN_TM_LR1, M_RUN_TM_LR2, M_RUN_TM_TH1, M_RUN_TM_AR1);

            statePredictor  = & model->Run.Exponent.StateModel[state][0];
            charPredictor   = & model->Run.Exponent.CharModel[currentChar][0];
            staticPredictor = & model->Run.Exponent.StaticModel[0];
            mixer           = & model->mixerOfRunExponent[history < 1 ? 1 : history][1];

            int runSize = 1, bitRunSize = 1;
            while (true)
            {
                int probability = mixer->Mixup(*charPredictor, *statePredictor, *staticPredictor);
                if (coder.PeakBit(probability))
                {
                    ProbabilityCounter::UpdateBit1(*statePredictor,  M_RUN_ES_TH1, M_RUN_ES_AR1); statePredictor++;
                    ProbabilityCounter::UpdateBit1(*charPredictor,   M_RUN_EC_TH1, M_RUN_EC_AR1); charPredictor++;
                    ProbabilityCounter::UpdateBit1(*staticPredictor, M_RUN_EP_TH1, M_RUN_EP_AR1); staticPredictor++;
                    mixer->UpdateBit1(M_RUN_EM_LR0, M_RUN_EM_LR1, M_RUN_EM_LR2, M_RUN_EM_TH1, M_RUN_EM_AR1);
                    bitRunSize++; if (bitRunSize >= 30) return -1; mixer = & model->mixerOfRunExponent[history < bitRunSize ? bitRunSize : history][bitRunSize];
                    coder.DecodeBit1(probability);
                }
                else
                {
                    ProbabilityCounter::UpdateBit0(*statePredictor,  M_RUN_ES_TH0, M_RUN_ES_AR0);
                    ProbabilityCounter::UpdateBit0(*charPredictor,   M_RUN_EC_TH0, M_RUN_EC_AR0);
                    ProbabilityCounter::UpdateBit0(*staticPredictor, M_RUN_EP_TH0, M_RUN_EP_AR0);
                    mixer->UpdateBit0(M_RUN_EM_LR0, M_RUN_EM_LR1, M_RUN_EM_LR2, M_RUN_EM_TH0, M_RUN_EM_AR0);
                    coder.DecodeBit0(probability);
                    break;
                }
            }

            runHistory[currentChar] = (runHistory[currentChar] + 3 * bitRunSize + 3) >> 2;

            statePredictor  = & model->Run.Mantissa[bitRunSize].StateModel[state][0];
            charPredictor   = & model->Run.Mantissa[bitRunSize].CharModel[currentChar][0];
            staticPredictor = & model->Run.Mantissa[bitRunSize].StaticModel[0];
            mixer           = & model->mixerOfRunMantissa[bitRunSize];

            for (int context = 1, bit = bitRunSize - 1; bit >= 0; --bit)
            {
                if (coder.DecodeBit(mixer->Mixup(charPredictor[context], statePredictor[context], staticPredictor[context])))
                {
                    ProbabilityCounter::UpdateBit1(statePredictor[context],  M_RUN_MS_TH1, M_RUN_MS_AR1);
                    ProbabilityCounter::UpdateBit1(charPredictor[context],   M_RUN_MC_TH1, M_RUN_MC_AR1);
                    ProbabilityCounter::UpdateBit1(staticPredictor[context], M_RUN_MP_TH1, M_RUN_MP_AR1);
                    mixer->UpdateBit1(M_RUN_MM_LR0, M_RUN_MM_LR1, M_RUN_MM_LR2, M_RUN_MM_TH1, M_RUN_MM_AR1);
                    runSize += runSize + 1; if (bitRunSize <= 5) context += context + 1; else context++;
                }
                else
                {
                    ProbabilityCounter::UpdateBit0(statePredictor[context],  M_RUN_MS_TH0, M_RUN_MS_AR0);
                    ProbabilityCounter::UpdateBit0(charPredictor[context],   M_RUN_MC_TH0, M_RUN_MC_AR0);
                    ProbabilityCounter::UpdateBit0(staticPredictor[context], M_RUN_MP_TH0, M_RUN_MP_AR0);
                    mixer->UpdateBit0(M_RUN_MM_LR0, M_RUN_MM_LR1, M_RUN_MM_LR2, M_RUN_MM_TH0, M_RUN_MM_AR0);
                    runSize += runSize; if (bitRunSize <= 5) context += context; else context++;
                }
            }

            contextRank0 = ((contextRank0 << 1) | (rank == 0   ? 1    : 0)) & 0x7;
            contextRank4 = ((contextRank4 << 2) | (rank < 3    ? rank : 3)) & 0xff;
            contextRun   = ((contextRun   << 1) | (runSize < 3 ? 1    : 0)) & 0xf;

            if (runSize <= 0 || runSize > n - i) return -1;
            if (((unsigned int)runSize <= 16) && (i <= n - 16))
            {
#if LIBBSC_CPU_FEATURE >= LIBBSC_CPU_FEATURE_SSE2
                _mm_storeu_si128((__m128i *)(output + i), _mm_set1_epi8((char)currentChar));
#elif LIBBSC_CPU_FEATURE == LIBBSC_CPU_FEATURE_A64
                vst1q_u8(output + i, vdupq_n_u8((unsigned char)currentChar));
#else
                memset(output + i, currentChar, 16);
#endif
                i += runSize;
            }
            else if (((unsigned int)runSize <= 64) && (i <= n - 64))
            {
#if LIBBSC_CPU_FEATURE >= LIBBSC_CPU_FEATURE_SSE2
                _mm_storeu_si128((__m128i *)(output + i +   0), _mm_set1_epi8((char)currentChar));
                _mm_storeu_si128((__m128i *)(output + i +  16), _mm_set1_epi8((char)currentChar));
                _mm_storeu_si128((__m128i *)(output + i +  32), _mm_set1_epi8((char)currentChar));
                _mm_storeu_si128((__m128i *)(output + i +  48), _mm_set1_epi8((char)currentChar));
#elif LIBBSC_CPU_FEATURE == LIBBSC_CPU_FEATURE_A64
                vst1q_u8(output + i +   0, vdupq_n_u8((unsigned char)currentChar));
                vst1q_u8(output + i +  16, vdupq_n_u8((unsigned char)currentChar));
                vst1q_u8(output + i +  32, vdupq_n_u8((unsigned char)currentChar));
                vst1q_u8(output + i +  48, vdupq_n_u8((unsigned char)currentChar));
#else
                memset(output + i, currentChar, 64);
#endif
                i += runSize;
            }
            else if (runSize > 0)
            {
                memset(output + i, currentChar, runSize); i += runSize;
            }
        }
        else
        {
            runHistory[currentChar] = (runHistory[currentChar] + 2) >> 2;
            ProbabilityCounter::UpdateBit0(*statePredictor,  M_RUN_TS_TH0, M_RUN_TS_AR0);
            ProbabilityCounter::UpdateBit0(*charPredictor,   M_RUN_TC_TH0, M_RUN_TC_AR0);
            ProbabilityCounter::UpdateBit0(*staticPredictor, M_RUN_TP_TH0, M_RUN_TP_AR0);
            mixer->UpdateBit0(M_RUN_TM_LR0, M_RUN_TM_LR1, M_RUN_TM_LR2, M_RUN_TM_TH0, M_RUN_TM_AR0);

            contextRank0 = ((contextRank0 << 1) | (rank == 0   ? 1    : 0)) & 0x7;
            contextRank4 = ((contextRank4 << 2) | (rank < 3    ? rank : 3)) & 0xff;
            contextRun   = ((contextRun   << 1) | (                     1)) & 0xf;

            output[i++] = currentChar;
        }
    }

    if (coder.overread()) return -1;
    return n;
}


inline unsigned normalize_threads(int threads) noexcept {
    if (threads <= 0) {
        threads = (int)std::thread::hardware_concurrency();
    }
    if (threads <= 0) threads = 1;
    return (unsigned)std::clamp(threads, 1, 64);
}

inline void parallel_for_jobs(size_t job_count, int threads, const std::function<void(size_t)> &fn) {
    if (job_count == 0) return;
    const unsigned requested = normalize_threads(threads);
    const size_t worker_count = std::min<size_t>((size_t)requested, job_count);
    if (worker_count <= 1) {
        for (size_t i = 0; i < job_count; ++i) fn(i);
        return;
    }

    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    std::exception_ptr first_error;
    std::mutex error_mutex;
    auto worker = [&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= job_count) break;
            try {
                fn(i);
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!first_error) first_error = std::current_exception();
                }
                stop.store(true, std::memory_order_relaxed);
            }
        }
    };

    // Parked pool workers instead of fresh std::threads per call.
    pipr_omp::parallel((int)worker_count, worker);
    if (first_error) std::rethrow_exception(first_error);
}

inline void parallel_for_spans(size_t n, int threads, const std::function<void(size_t, size_t)> &fn) {
    if (n == 0) return;
    unsigned wanted = normalize_threads(threads);
    if (n < 4096) wanted = 1;
    const size_t workers = std::min<size_t>((size_t)wanted, n);
    parallel_for_jobs(workers, (int)workers, [&](size_t t) {
        const size_t base = n / workers;
        const size_t rem = n % workers;
        const size_t begin = t * base + std::min(t, rem);
        const size_t end = begin + base + (t < rem ? 1 : 0);
        if (begin < end) fn(begin, end);
    });
}

inline constexpr std::array<uint32_t, 256> CRC32_TABLE = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
        t[i] = c;
    }
    return t;
}();

inline uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len) noexcept {
    uint32_t c = ~crc;
#if PIPR_BWT_HAVE_HW_CRC32
    while (len != 0 && ((uintptr_t)data & 7u) != 0) {
        c = __crc32b(c, *data++);
        --len;
    }
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, data, 8);
        c = __crc32d(c, v);
        data += 8;
        len -= 8;
    }
    while (len-- != 0) c = __crc32b(c, *data++);
#else
    for (size_t i = 0; i < len; ++i) c = CRC32_TABLE[(c ^ data[i]) & 255u] ^ (c >> 8);
#endif
    return ~c;
}

inline uint32_t crc32(const uint8_t *data, size_t len) noexcept {
    return crc32_update(0, data, len);
}

inline void write_u32(std::vector<uint8_t> &buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
inline void write_u64(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
inline uint32_t read_u32(const uint8_t *p) noexcept {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)p[i] << (i * 8);
    return v;
}
inline uint64_t read_u64(const uint8_t *p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (i * 8);
    return v;
}

inline uint32_t hash32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

struct LzpResult {
    bool applied = false;
    uint8_t esc = 0;
    uint8_t min_len = 64;
    uint8_t ht_bits = 20;
    std::vector<uint8_t> data;
    std::vector<uint32_t> chunk_comp;  // encoded length of each independent chunk
};

// LZP pre-pass.  The hash table is the hot cost (one random 4-byte access per
// position into a 4 MiB table), so hashes are computed kLzpAhead positions in
// advance and their table slots prefetched; output goes to a pre-sized buffer.
//
// Large inputs are cut into independent chunks (own hash table, shared escape
// byte) so encode and decode both run one chunk per thread.  The chunk layout
// depends only on the input length.  The table keeps only the latest position
// per context, so on multi-MiB inputs few matches reach across a chunk edge.
constexpr size_t kLzpAhead = 16;
constexpr size_t kLzpMaxChunks = 16;

// Chunking only starts at 256 MiB so ordinary multi-MiB blocks keep matches
// across their full history; the chunk table stays in the format for very
// large single blocks.
// Counts of 8 or more are rounded down to a multiple of 8 so an 8-thread run
// has no straggler chunk (a 606 MB block gave 9 chunks: two rounds).
inline size_t lzp_chunk_count(size_t n) noexcept {
    if (n < (size_t{256} << 20)) return 1;
    size_t c = std::clamp<size_t>(n / (size_t{64} << 20), 1, kLzpMaxChunks);
    if (c >= 8) c = c / 8 * 8;
    return c;
}

// The decoder accepts any stored count for large inputs (the chunk layout is
// derived from the count alone), so earlier archives still decode.
inline bool lzp_chunk_count_valid(size_t n, size_t c) noexcept {
    if (n < (size_t{256} << 20)) return c == 1;
    return c >= 1 && c <= kLzpMaxChunks;
}

inline size_t lzp_chunk_begin(size_t n, size_t count, size_t i) noexcept {
    return (size_t)(((unsigned __int128)n * i) / count);
}

inline uint32_t lzp_hash_at(const uint8_t *p, uint32_t mask) noexcept {
    uint32_t w4;
    std::memcpy(&w4, p - 4, 4);
    return hash32(w4) & mask;
}

// Encode one chunk.  Returns false when the chunk would not shrink below
// n - 64 (the caller then leaves the whole input un-LZP'd).
inline bool lzp_encode_chunk(const uint8_t *in, size_t n, uint8_t esc, int min_len, int ht_bits,
                             std::vector<uint8_t> &out) {
    if (n < 1024) return false;
    const uint32_t mask = (1u << ht_bits) - 1u;
    std::vector<uint32_t> ht((size_t)1u << ht_bits, 0);
    uint32_t *const H = ht.data();
    out.resize(n + n / 254 + 16);
    uint8_t *const ob = out.data();
    uint8_t *op = ob;
    const uint8_t *const bail = ob + (n - 64);
    for (size_t i = 0; i < 4; ++i) *op++ = in[i];

    uint32_t ring[32];
    auto refill = [&](size_t from) {
        const size_t to = std::min(n, from + kLzpAhead);
        for (size_t p = from; p < to; ++p) {
            const uint32_t h = lzp_hash_at(in + p, mask);
            ring[p & 31] = h;
            __builtin_prefetch(H + h, 1, 3);
        }
    };
    const size_t ml_min = (size_t)min_len;
    size_t pos = 4;
    refill(pos);
    while (pos < n) {
        const size_t ahead = pos + kLzpAhead;
        if (ahead < n) {
            const uint32_t h2 = lzp_hash_at(in + ahead, mask);
            ring[ahead & 31] = h2;
            __builtin_prefetch(H + h2, 1, 3);
        }
        const uint32_t h = ring[pos & 31];
        const uint32_t ref = H[h];
        H[h] = (uint32_t)pos;

        if (ref >= 4 && pos + ml_min <= n) {
            uint32_t w4, rw4;
            std::memcpy(&w4, in + pos - 4, 4);
            std::memcpy(&rw4, in + ref - 4, 4);
            uint64_t a8, b8;
            std::memcpy(&a8, in + pos, 8);
            std::memcpy(&b8, in + ref, 8);
            if (rw4 == w4 && a8 == b8) {
                size_t ml = 8;
                const size_t max_ml = n - pos;
                while (ml + 8 <= max_ml) {
                    std::memcpy(&a8, in + pos + ml, 8);
                    std::memcpy(&b8, in + ref + ml, 8);
                    const uint64_t x = a8 ^ b8;
                    if (x != 0) {
                        ml += (size_t)(__builtin_ctzll(x) >> 3);
                        goto counted;
                    }
                    ml += 8;
                }
                while (ml < max_ml && in[pos + ml] == in[ref + ml]) ++ml;
            counted:
                if (ml >= ml_min) {
                    *op++ = esc;
                    size_t rem = ml - ml_min;
                    while (rem >= 254) {
                        *op++ = 255;
                        rem -= 254;
                    }
                    *op++ = (uint8_t)(rem + 1);
                    pos += ml;
                    if (op >= bail) return false;
                    refill(pos);
                    continue;
                }
            }
        }
        const uint8_t b = in[pos++];
        *op++ = b;
        if (b == esc) *op++ = 0;
        if (op >= bail) return false;
    }
    out.resize((size_t)(op - ob));
    return true;
}

// Cheap deterministic probe for large blocks whose long-match density is
// effectively zero.  Three fixed windows are encoded with the same match
// length/hash parameters; if even their aggregate saving is below 0.1%, the
// full scan is skipped.  The probe is deliberately conservative.
inline bool lzp_worth_scanning(const uint8_t *in, size_t n, int min_len, int ht_bits) noexcept {
    if (n < (size_t{16} << 20)) return true;
    constexpr size_t kProbeLen = 256 * 1024;
    size_t positions[3] = {0, n / 2, n >= kProbeLen ? n - kProbeLen : 0};
    size_t plain = 0, coded = 0;
    for (size_t pos : positions) {
        if (pos + kProbeLen > n) continue;
        std::vector<uint8_t> tmp;
        const bool ok = lzp_encode_chunk(in + pos, kProbeLen, 0, min_len, ht_bits, tmp);
        plain += kProbeLen;
        coded += ok ? tmp.size() : kProbeLen;
    }
    return plain == 0 || coded * 1024 + plain < plain * 1024;
}

inline LzpResult lzp_encode(const uint8_t *in, size_t n, int min_len, int ht_bits, int threads = 1) {
    LzpResult res;
    if (n < 1024) return res;
    min_len = std::clamp(min_len, 8, 255);
    ht_bits = std::clamp(ht_bits, 12, 22);
    const size_t chunks = lzp_chunk_count(n);

    // Escape = globally rarest byte (per-chunk histograms, summed).
    std::vector<std::array<uint32_t, 256>> hist(chunks);
    parallel_for_jobs(chunks, threads, [&](size_t ci) {
        const size_t b = lzp_chunk_begin(n, chunks, ci), e = lzp_chunk_begin(n, chunks, ci + 1);
        uint32_t f4[4][256] = {};
        size_t i = b;
        for (; i + 4 <= e; i += 4) {
            ++f4[0][in[i]];
            ++f4[1][in[i + 1]];
            ++f4[2][in[i + 2]];
            ++f4[3][in[i + 3]];
        }
        for (; i < e; ++i) ++f4[0][in[i]];
        for (int c = 0; c < 256; ++c) hist[ci][c] = f4[0][c] + f4[1][c] + f4[2][c] + f4[3][c];
    });
    uint64_t freq[256] = {};
    for (size_t ci = 0; ci < chunks; ++ci) {
        for (int c = 0; c < 256; ++c) freq[c] += hist[ci][c];
    }
    uint8_t esc = 0;
    for (int c = 1; c < 256; ++c) if (freq[c] < freq[esc]) esc = (uint8_t)c;

    std::vector<std::vector<uint8_t>> parts(chunks);
    std::atomic<bool> ok{true};
    parallel_for_jobs(chunks, threads, [&](size_t ci) {
        const size_t b = lzp_chunk_begin(n, chunks, ci), e = lzp_chunk_begin(n, chunks, ci + 1);
        if (!ok.load(std::memory_order_relaxed)) return;
        if (!lzp_encode_chunk(in + b, e - b, esc, min_len, ht_bits, parts[ci])) ok.store(false);
    });
    if (!ok.load()) return res;
    size_t total = 0;
    for (const auto &p : parts) total += p.size();
    if (total >= n - (n >> 6)) return res;

    res.applied = true;
    res.esc = esc;
    res.min_len = (uint8_t)min_len;
    res.ht_bits = (uint8_t)ht_bits;
    res.chunk_comp.resize(chunks);
    if (chunks == 1) {
        res.chunk_comp[0] = (uint32_t)parts[0].size();
        res.data = std::move(parts[0]);
        return res;
    }
    res.data.resize(total);
    std::vector<size_t> offs(chunks + 1, 0);
    for (size_t ci = 0; ci < chunks; ++ci) {
        res.chunk_comp[ci] = (uint32_t)parts[ci].size();
        offs[ci + 1] = offs[ci] + parts[ci].size();
    }
    parallel_for_jobs(chunks, threads, [&](size_t ci) {
        std::memcpy(res.data.data() + offs[ci], parts[ci].data(), parts[ci].size());
    });
    return res;
}

inline bool lzp_decode(const uint8_t *in, size_t in_len, uint8_t esc,
                       uint8_t min_len, uint8_t ht_bits, uint8_t *out, size_t raw_len) {
    if (in_len < 4 || raw_len < 4 || min_len < 8 || ht_bits < 12 || ht_bits > 22) return false;
    const uint32_t mask = (1u << ht_bits) - 1u;
    std::vector<uint32_t> ht((size_t)1u << ht_bits, 0);
    uint32_t *const H = ht.data();

    for (size_t i = 0; i < 4; ++i) out[i] = in[i];
    size_t ip = 4;
    size_t pos = 4;
    while (pos < raw_len) {
        if (ip >= in_len) return false;
        const uint32_t h = lzp_hash_at(out + pos, mask);
        const uint32_t ref = H[h];
        H[h] = (uint32_t)pos;

        const uint8_t b = in[ip++];
        if (b != esc) {
            out[pos++] = b;
            continue;
        }
        if (ip >= in_len) return false;
        uint8_t c = in[ip++];
        if (c == 0) {
            out[pos++] = esc;
            continue;
        }
        size_t ml = min_len;
        while (c == 255) {
            if (ml > raw_len + 1024) return false;
            ml += 254;
            if (ip >= in_len) return false;
            c = in[ip++];
        }
        ml += (size_t)(c - 1);
        if (ref < 4 || (size_t)ref >= pos || ml > raw_len - pos) return false;
        uint8_t *dst = out + pos;
        const uint8_t *src = out + ref;
        const size_t dist = pos - (size_t)ref;
        if (dist >= ml) {
            std::memcpy(dst, src, ml);
        } else if (dist >= 8) {
            // Overlapping forward copy in non-overlapping 8-byte steps.
            size_t k = 0;
            for (; k + 8 <= ml; k += 8) std::memcpy(dst + k, src + k, 8);
            for (; k < ml; ++k) dst[k] = src[k];
        } else {
            for (size_t k = 0; k < ml; ++k) dst[k] = src[k];
        }
        pos += ml;
    }
    return ip == in_len;
}

// Decode all chunks (in parallel) of an LZP stream whose per-chunk encoded
// lengths are `chunk_comp`.
inline bool lzp_decode_chunks(const uint8_t *in, size_t in_len, const std::vector<uint32_t> &chunk_comp,
                              uint8_t esc, uint8_t min_len, uint8_t ht_bits, uint8_t *out, size_t raw_len,
                              int threads) {
    const size_t chunks = chunk_comp.size();
    if (chunks == 0 || !lzp_chunk_count_valid(raw_len, chunks)) return false;
    std::vector<size_t> offs(chunks + 1, 0);
    for (size_t ci = 0; ci < chunks; ++ci) offs[ci + 1] = offs[ci] + chunk_comp[ci];
    if (offs[chunks] != in_len) return false;
    if (chunks == 1) return lzp_decode(in, in_len, esc, min_len, ht_bits, out, raw_len);
    std::atomic<bool> ok{true};
    parallel_for_jobs(chunks, threads, [&](size_t ci) {
        const size_t b = lzp_chunk_begin(raw_len, chunks, ci), e = lzp_chunk_begin(raw_len, chunks, ci + 1);
        if (!lzp_decode(in + offs[ci], chunk_comp[ci], esc, min_len, ht_bits, out + b, e - b)) ok.store(false);
    });
    return ok.load();
}

struct QlfcScratch {
    size_t rank_capacity = 0;
    size_t coded_capacity = 0;
    std::unique_ptr<uint8_t[]> rankbuf;
    std::unique_ptr<uint8_t[]> coded;
    std::unique_ptr<QlfcStatisticalModel2> model;

    bool ensure(size_t n, size_t cap) {
        if (rank_capacity < n) {
            rankbuf.reset(new uint8_t[n]);
            rank_capacity = n;
        }
        if (coded_capacity < cap) {
            coded.reset(new uint8_t[cap]);
            coded_capacity = cap;
        }
        if (!model) model = std::make_unique_for_overwrite<QlfcStatisticalModel2>();
        return rankbuf != nullptr && coded != nullptr && model != nullptr;
    }
};

inline bool qlfc_encode_segment(const uint8_t *p, size_t n, std::vector<uint8_t> &out,
                                QlfcScratch *reuse = nullptr) {
    if (n == 0 || n > (size_t)std::numeric_limits<int>::max()) return false;
    if (n > (std::numeric_limits<size_t>::max() - 1024) / 2) return false;
    // Scratch buffers are left uninitialised: zero-filling 3n bytes per
    // segment showed up as __bzero in profiles and the coder writes before it
    // reads.  bsc_qlfc_init_model resets every model lane that participates in
    // the bitstream, so reusing the allocation per worker is exact.
    const size_t cap = n * 2 + 1024;
    QlfcScratch local;
    QlfcScratch &scratch = reuse ? *reuse : local;
    if (!scratch.ensure(n, cap)) return false;
    const int q = bsc_qlfc_adaptive_encode(p, scratch.coded.get(), scratch.rankbuf.get(), (int)n, (int)cap,
                                           scratch.model.get());
    if (q < 0) return false;
    out.assign(scratch.coded.get(), scratch.coded.get() + q);
    return true;
}

inline bool qlfc_decode_segment(const uint8_t *p, size_t comp_len, uint8_t *out, size_t n,
                                QlfcScratch *reuse = nullptr) {
    if (n == 0 || n > (size_t)std::numeric_limits<int>::max()) return false;
    QlfcScratch local;
    QlfcScratch &scratch = reuse ? *reuse : local;
    if (!scratch.ensure(1, 1024)) return false;
    return bsc_qlfc_adaptive_decode(p, comp_len, out, (int)n, scratch.model.get()) == (int)n;
}

// ---------------------------------------------------------------------------
// Forward/inverse BWT on top of the embedded parallel libsais (pipr_libsais.hpp).
//
// The forward transform is libsais_bwt_aux: suffix sorting and BWT emission in
// one induced-sorting run (no separate SA->L pass), plus sampled "auxiliary"
// indexes I[t] = rank of the suffix starting at t*r.  The inverse uses
// libsais_unbwt_aux, which decodes two symbols per LF step and starts
// independent decode chains at the sampled indexes so threads (and the cache
// misses of chains within a thread) overlap.
// ---------------------------------------------------------------------------

constexpr uint32_t kMaxAuxIndexes = 256;

// Sampling rate for the auxiliary indexes: a power of two giving at most 64
// chains (and at least 64 KiB per chain).  Depends only on the block length so
// the bitstream is identical for every thread count.
inline uint32_t aux_rate_for(size_t n) noexcept {
    uint64_t r = 65536;
    while (r < (uint64_t)n && ((uint64_t)n - 1) / r + 1 > 64) r <<= 1;
    // A single index for short blocks.  libsais requires a power-of-two rate,
    // so use the smallest power of two >= n (r == n was rejected for every
    // length that is not itself a power of two).
    if (r >= (uint64_t)n) { r = 1; while (r < (uint64_t)n) r <<= 1; }
    return (uint32_t)r;
}

inline uint32_t aux_count_for(size_t n, uint32_t r) noexcept {
    return n == 0 ? 0u : (uint32_t)((n - 1) / r + 1);
}

struct ForwardBwt {
    std::vector<uint8_t> L;
    uint32_t rate = 0;
    std::vector<uint32_t> aux;  // aux[0] is the primary index
};

inline bool forward_bwt_parallel(const uint8_t *input, size_t n, int threads, ForwardBwt &res) {
    if (n > (size_t)std::numeric_limits<int32_t>::max() - 1) return false;
    res.L.assign(n, 0);
    res.aux.clear();
    res.rate = 0;
    if (n == 0) return true;
    if (n == 1) {
        res.L[0] = input[0];
        res.rate = 1;
        res.aux.assign(1, 1);
        return true;
    }
    const uint32_t r = aux_rate_for(n);
    const uint32_t count = aux_count_for(n, r);
    if (count == 0 || count > kMaxAuxIndexes) return false;
    // Free space after the n-entry suffix array lets libsais use larger
    // bucket tables in the 32-bit recursion.  The n/64 cap avoids allocating
    // very large free regions that the byte-alphabet entry point does not need.
    const size_t fs_cap = (size_t)std::numeric_limits<int32_t>::max() - n - 1;
    const size_t fs_want = std::max(n / 64, size_t{1} << 20);
    const int32_t fs = (int32_t)std::min({fs_want, n / 4, fs_cap});
    std::unique_ptr<int32_t[]> A(new int32_t[n + (size_t)fs]);
    std::vector<int32_t> I(count, 0);
    // libsais' in-block parallel induced sorting synchronises suffix regions,
    // so oversubscribed machines can make extra workers counterproductive.
    // Use the block's thread budget by default while keeping an explicit
    // single-threaded escape hatch.  PIPR_BWT_FWD_T=1 restores the
    // single-threaded sort (same bytes).
    static const int fwd_cfg = [] {
        const char *e = std::getenv("PIPR_BWT_FWD_T");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    // Default (PIPR_BWT_FWD_T unset): parallel only on blocks of 4 MiB or
    // more and only while the machine is not oversubscribed.  The BWT is
    // unique, so the thread choice never changes the bytes.
    int fwd_t = fwd_cfg <= 0 ? threads : std::min(fwd_cfg, threads);
    if (fwd_cfg <= 0 && fwd_t > 1) {
        if (n < (size_t{4} << 20)) {
            fwd_t = 1;
        } else {
#if !defined(_WIN32)
            double la[1] = {0.0};
            const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
            if (getloadavg(la, 1) == 1 && la[0] + (double)fwd_t > 1.25 * (double)hw) fwd_t = 1;
#endif
        }
    }
    const int32_t rc = fwd_t > 1
        ? pipr_sais::libsais_bwt_aux_omp(input, res.L.data(), A.get(), (int32_t)n, fs, nullptr,
                                         (int32_t)r, I.data(), (int32_t)fwd_t)
        : pipr_sais::libsais_bwt_aux(input, res.L.data(), A.get(), (int32_t)n, fs, nullptr,
                                     (int32_t)r, I.data());
    if (rc != 0) return false;
    res.rate = r;
    res.aux.resize(count);
    for (uint32_t t = 0; t < count; ++t) {
        if (I[t] <= 0 || (size_t)I[t] > n) return false;
        res.aux[t] = (uint32_t)I[t];
    }
    return true;
}

inline bool inverse_bwt_parallel(const uint8_t *L, size_t n, uint32_t rate, const std::vector<uint32_t> &aux,
                                 uint8_t *out, int threads) {
    if (n == 0) return true;
    if (n > (size_t)std::numeric_limits<int32_t>::max() - 1) return false;
    if (aux.size() != aux_count_for(n, rate) || aux.empty()) return false;
    for (uint32_t v : aux) if (v < 1 || v > n) return false;
    if (n == 1) {
        out[0] = L[0];
        return true;
    }
    std::unique_ptr<int32_t[]> A(new int32_t[n + 1]);
    std::vector<int32_t> I(aux.begin(), aux.end());
    return pipr_sais::libsais_unbwt_aux_omp(L, out, A.get(), (int32_t)n, nullptr, (int32_t)rate, I.data(),
                                            (int32_t)normalize_threads(threads)) == 0;
}

constexpr uint32_t kMagic = 0x54574250u;  // "PBWT" little-endian.
constexpr uint8_t kVersion = 2;
constexpr uint8_t kCoderQlfc = 0;
constexpr uint8_t kFlagStored = 1u << 0;
constexpr uint8_t kFlagLzp = 1u << 1;
constexpr uint8_t kKnownFlags = kFlagStored | kFlagLzp;
constexpr size_t kFixedHeaderSize = 32;
constexpr size_t kTrailerSize = 4;
constexpr size_t kStoredOverhead = kFixedHeaderSize + kTrailerSize;
constexpr size_t kMaxSegments = 16384;
constexpr size_t kMaxInputSize = (size_t)std::numeric_limits<int32_t>::max() - 1;

// Header byte 7 carries log2 of the auxiliary-index sampling rate (0 for stored
// archives); the rate is also re-derived from the length and must agree.
inline void append_header(std::vector<uint8_t> &out, uint8_t flags, uint8_t rate_log2,
                          uint64_t raw_len, uint64_t work_len, uint32_t raw_crc) {
    write_u32(out, kMagic);
    out.push_back(kVersion);
    out.push_back(flags);
    out.push_back(kCoderQlfc);
    out.push_back(rate_log2);
    write_u64(out, raw_len);
    write_u64(out, work_len);
    write_u32(out, raw_crc);
    write_u32(out, 0);
}

inline void append_trailer(std::vector<uint8_t> &out) {
    const uint32_t crc = crc32(out.data(), out.size());
    write_u32(out, crc);
}

inline void make_stored_archive(const uint8_t *input, size_t len, uint32_t raw_crc, std::vector<uint8_t> &out) {
    out.clear();
    out.reserve(len + kStoredOverhead);
    append_header(out, kFlagStored, 0, len, len, raw_crc);
    if (len != 0) out.insert(out.end(), input, input + len);
    append_trailer(out);
}

// Entropy segments are coded independently and in parallel.  The nominal
// length is 1 MiB; when that gives 8 or more segments the count is rounded
// DOWN to a multiple of 8 (equal, slightly longer segments), so an 8-thread
// run has no straggler round (10 x 1 MiB on 8 threads cost two full rounds;
// 8 x 1.25 MiB costs one) and every segment is at least as long as before,
// which never costs ratio.  Depends only on the block length.
inline size_t entropy_segment_length(size_t n, size_t nominal) noexcept {
    nominal = std::clamp(nominal, size_t{4096}, size_t{64u << 20});
    size_t count = (n + nominal - 1) / nominal;
    if (count >= 8) count = count / 8 * 8;
    if (count == 0) count = 1;
    size_t len = (n + count - 1) / count;
    len = (len + 4095) / 4096 * 4096;
    return std::max<size_t>(len, 4096);
}

inline uint8_t log2_exact(uint32_t v) noexcept {
    uint8_t k = 0;
    while (k < 31 && (1u << k) < v) ++k;
    return k;
}

}  // namespace pipr_bwt_detail

namespace pipr_bwt {

struct Options {
    int threads = 0;                         // 0 = hardware_concurrency, clamped to [1,64]
    size_t entropy_segment = 1u << 20;       // independent deterministic QLFC segments
    bool use_lzp = true;
    int lzp_min_len = 64;
    int lzp_ht_bits = 20;
    bool allow_store_fallback = true;
};

inline constexpr uint64_t kDefaultMaxOutputSize = uint64_t{1} << 30;
inline constexpr uint64_t kAbsoluteMaxOutputSize = (uint64_t)std::numeric_limits<int32_t>::max() - 1;

inline bool compress(const uint8_t *in, size_t len, std::vector<uint8_t> &out, const Options &opt) {
    using namespace pipr_bwt_detail;
    out.clear();
    if (in == nullptr && len != 0) return false;
    if (len > kMaxInputSize) return false;

    try {
        const int threads = (int)normalize_threads(opt.threads);
        const uint32_t raw_crc = crc32(in, len);
        if (len < 32) {
            make_stored_archive(in, len, raw_crc, out);
            return true;
        }

        static const bool timing = std::getenv("PIPR_BWT_TIMING") != nullptr;
        auto tt0 = std::chrono::steady_clock::now();
        auto tsec = [&]() {
            auto now = std::chrono::steady_clock::now();
            double d = std::chrono::duration<double>(now - tt0).count();
            tt0 = now;
            return d;
        };
        LzpResult lzp;
        const uint8_t *work_input = in;
        size_t work_len = len;
        if (opt.use_lzp && lzp_worth_scanning(in, len, opt.lzp_min_len, opt.lzp_ht_bits)) {
            lzp = lzp_encode(in, len, opt.lzp_min_len, opt.lzp_ht_bits, threads);
            if (lzp.applied) {
                work_input = lzp.data.data();
                work_len = lzp.data.size();
            }
        }

        const double t_lzp = tsec();
        ForwardBwt fwd;
        if (!forward_bwt_parallel(work_input, work_len, threads, fwd)) return false;
        const double t_bwt = tsec();
        if (fwd.rate == 0 || ((fwd.rate & (fwd.rate - 1)) != 0 && fwd.rate != work_len)) return false;

        // For large blocks, eight independent segments are the best operating
        // point on this engine: enough concurrency to fill the performance
        // cores, while avoiding the repeated model warm-up cost of the former
        // small fixed-size segments.  The explicit PIPR_BWT_SEG_KB override is
        // still honored for experiments; normal archives remain independent of
        // the runtime thread count because this choice depends only on n.
        static const bool explicit_segments = std::getenv("PIPR_BWT_SEG_KB") != nullptr;
        size_t seg_len;
        if (!explicit_segments && work_len >= ((size_t)16 << 20)) {
            const size_t target_segments = 8;
            seg_len = (work_len + target_segments - 1) / target_segments;
            seg_len = (seg_len + 4095) & ~(size_t)4095;
        } else {
            seg_len = entropy_segment_length(work_len, opt.entropy_segment);
        }
        const size_t seg_count = (work_len + seg_len - 1) / seg_len;
        if (seg_count == 0 || seg_count > kMaxSegments) return false;
        struct Segment {
            uint32_t plain_len = 0;
            uint32_t comp_len = 0;
            std::vector<uint8_t> coded;
        };
        std::vector<Segment> segments(seg_count);
        std::atomic<bool> entropy_ok{true};
        const size_t entropy_workers = std::min(seg_count, (size_t)threads);
        std::vector<QlfcScratch> entropy_scratch(entropy_workers == 0 ? 1 : entropy_workers);
        parallel_for_jobs(seg_count, threads, [&](size_t si) {
            const size_t off = si * seg_len;
            const size_t n = std::min(seg_len, work_len - off);
            Segment &seg = segments[si];
            seg.plain_len = (uint32_t)n;
            const size_t scratch_index = entropy_workers <= 1 ? 0
                : std::min((size_t)pipr_omp::thread_num(), entropy_workers - 1);
            if (!qlfc_encode_segment(fwd.L.data() + off, n, seg.coded, &entropy_scratch[scratch_index])) {
                entropy_ok.store(false, std::memory_order_relaxed);
                return;
            }
            seg.comp_len = (uint32_t)seg.coded.size();
        });
        if (!entropy_ok.load(std::memory_order_relaxed)) return false;
        if (timing) {
            size_t cs = 0;
            for (const Segment &sg : segments) cs += sg.coded.size();
            std::fprintf(stderr, "[bwt] len=%zu work=%zu T=%d lzp=%.3fs bwt=%.3fs ent=%.3fs segs=%zu seglen=%zu coded=%zu\n",
                         len, work_len, threads, t_lzp, t_bwt, tsec(), seg_count, seg_len, cs);
        }

        uint8_t flags = 0;
        if (lzp.applied) flags |= kFlagLzp;
        const uint8_t rate_log2 = fwd.rate == work_len ? 0 : log2_exact(fwd.rate);
        out.clear();
        size_t payload_size = 0;
        for (const Segment &s : segments) payload_size += s.coded.size();
        out.reserve(kFixedHeaderSize + 4 + lzp.chunk_comp.size() * 4 + 4 + fwd.aux.size() * 4 + seg_count * 8 +
                    payload_size + kTrailerSize);
        append_header(out, flags, rate_log2, len, work_len, raw_crc);
        if (lzp.applied) {
            out.push_back(lzp.esc);
            out.push_back(lzp.min_len);
            out.push_back(lzp.ht_bits);
            out.push_back((uint8_t)lzp.chunk_comp.size());
            if (lzp.chunk_comp.size() > 1) {
                for (uint32_t v : lzp.chunk_comp) write_u32(out, v);
            }
        }
        for (uint32_t v : fwd.aux) write_u32(out, v);
        write_u32(out, (uint32_t)seg_count);
        for (const Segment &s : segments) {
            write_u32(out, s.plain_len);
            write_u32(out, s.comp_len);
        }
        for (const Segment &s : segments) {
            out.insert(out.end(), s.coded.begin(), s.coded.end());
        }
        append_trailer(out);

        if (opt.allow_store_fallback && out.size() >= len + kStoredOverhead) {
            make_stored_archive(in, len, raw_crc, out);
        }
        return true;
    } catch (...) {
        out.clear();
        return false;
    }
}

namespace pipr_bwt_detail_decode {
    struct SegmentWire {
        uint32_t plain_len = 0;
        uint32_t comp_len = 0;
        uint32_t plain_offset = 0;
        size_t archive_offset = 0;
    };
}

// Core decoder.  Output goes to `fixed` when given (it must be exactly the
// archive's raw length), otherwise into `grow`.
inline bool decompress_core(const uint8_t *in, size_t len, std::vector<uint8_t> *grow,
                            uint8_t *fixed, size_t fixed_len, int threads, std::string *err,
                            uint64_t max_output_size) {
    using namespace pipr_bwt_detail;
    using pipr_bwt_detail_decode::SegmentWire;
    if (grow) grow->clear();
    auto fail = [&](const char *msg) {
        if (err) *err = msg;
        return false;
    };
    if (in == nullptr && len != 0) return fail("null input");
    if (len < kFixedHeaderSize + kTrailerSize) return fail("archive too short");

    try {
        const uint32_t expected_trailer = read_u32(in + len - 4);
        const uint32_t actual_trailer = crc32(in, len - 4);
        if (expected_trailer != actual_trailer) return fail("archive crc mismatch");
        if (read_u32(in) != kMagic) return fail("bad magic");
        if (in[4] != kVersion) return fail("unsupported version");
        const uint8_t flags = in[5];
        const uint8_t coder = in[6];
        const uint8_t rate_log2 = in[7];
        if ((flags & ~kKnownFlags) != 0) return fail("unknown flags");
        if (coder != kCoderQlfc) return fail("unknown coder");
        if (read_u32(in + 28) != 0) return fail("nonzero reserved header field");
        const uint64_t raw_len64 = read_u64(in + 8);
        const uint64_t work_len64 = read_u64(in + 16);
        const uint32_t raw_crc = read_u32(in + 24);
        if (raw_len64 > max_output_size) return fail("output length exceeds max_output_size");
        if (raw_len64 > kMaxInputSize || work_len64 > kMaxInputSize) return fail("length exceeds implementation limit");
        if (work_len64 > raw_len64) return fail("work length exceeds raw length");
        const size_t raw_len = (size_t)raw_len64;
        const size_t work_len = (size_t)work_len64;
        const int worker_count = (int)normalize_threads(threads);

        if ((flags & kFlagStored) != 0) {
            if (flags != kFlagStored) return fail("invalid stored flags");
            if (rate_log2 != 0) return fail("stored archive has aux indexes");
            if (work_len64 != raw_len64) return fail("stored length mismatch");
            if (len != kFixedHeaderSize + raw_len + kTrailerSize) return fail("stored archive length mismatch");
            uint8_t *dst = nullptr;
            if (fixed) {
                if (fixed_len != raw_len) return fail("output length mismatch");
                dst = fixed;
            } else {
                grow->resize(raw_len);
                dst = grow->data();
            }
            if (raw_len != 0) std::memcpy(dst, in + kFixedHeaderSize, raw_len);
            if (crc32(dst, raw_len) != raw_crc) return fail("raw crc mismatch");
            return true;
        }

        if (raw_len < 32) return fail("compressed payload too short");
        if (work_len == 0) return fail("empty work payload");
        const bool has_lzp = (flags & kFlagLzp) != 0;
        if (!has_lzp && work_len64 != raw_len64) return fail("untransformed length mismatch");
        if (has_lzp && work_len64 >= raw_len64) return fail("invalid lzp expansion geometry");
        const uint32_t rate = aux_rate_for(work_len);
        if ((rate == work_len ? 0 : log2_exact(rate)) != rate_log2) return fail("aux rate mismatch");
        const uint32_t aux_count = aux_count_for(work_len, rate);
        if (aux_count == 0 || aux_count > kMaxAuxIndexes) return fail("aux count out of bounds");

        size_t off = kFixedHeaderSize;
        auto need = [&](size_t count) { return off <= len - kTrailerSize && count <= len - kTrailerSize - off; };
        uint8_t lzp_esc = 0, lzp_min = 0, lzp_ht = 0;
        std::vector<uint32_t> lzp_chunks;
        if (has_lzp) {
            if (!need(4)) return fail("truncated lzp header");
            lzp_esc = in[off++];
            lzp_min = in[off++];
            lzp_ht = in[off++];
            const size_t chunk_count = in[off++];
            if (lzp_min < 8 || lzp_ht < 12 || lzp_ht > 22) return fail("invalid lzp parameters");
            if (!lzp_chunk_count_valid(raw_len, chunk_count)) return fail("lzp chunk count mismatch");
            if (chunk_count == 1) {
                lzp_chunks.assign(1, (uint32_t)work_len);
            } else {
                if (!need(chunk_count * 4)) return fail("truncated lzp chunk table");
                uint64_t sum = 0;
                lzp_chunks.resize(chunk_count);
                for (size_t ci = 0; ci < chunk_count; ++ci) {
                    lzp_chunks[ci] = read_u32(in + off);
                    off += 4;
                    sum += lzp_chunks[ci];
                }
                if (sum != work_len64) return fail("lzp chunk lengths mismatch");
            }
        }
        if (!need((size_t)aux_count * 4 + 4)) return fail("truncated block header");
        std::vector<uint32_t> aux(aux_count);
        for (uint32_t t = 0; t < aux_count; ++t) {
            aux[t] = read_u32(in + off);
            off += 4;
            if (aux[t] < 1 || aux[t] > work_len) return fail("aux index out of bounds");
        }
        const uint32_t seg_count = read_u32(in + off);
        off += 4;
        if (seg_count == 0 || seg_count > kMaxSegments) return fail("segment count out of bounds");

        std::vector<SegmentWire> segments(seg_count);
        uint64_t plain_sum = 0;
        uint64_t comp_sum = 0;
        for (uint32_t si = 0; si < seg_count; ++si) {
            if (!need(8)) return fail("truncated segment table");
            SegmentWire &s = segments[si];
            s.plain_len = read_u32(in + off);
            off += 4;
            s.comp_len = read_u32(in + off);
            off += 4;
            if (s.plain_len == 0 || s.comp_len == 0) return fail("zero-length segment");
            if ((uint64_t)s.comp_len > (uint64_t)s.plain_len * 2 + 4096) return fail("segment compressed length out of bounds");
            s.plain_offset = (uint32_t)plain_sum;
            plain_sum += s.plain_len;
            comp_sum += s.comp_len;
            if (plain_sum > work_len64) return fail("segment plain lengths overflow block");
        }
        if (plain_sum != work_len64) return fail("segment plain length mismatch");
        if (!need((size_t)comp_sum) || (size_t)comp_sum != len - kTrailerSize - off) {
            return fail("compressed payload length mismatch");
        }
        for (SegmentWire &s : segments) {
            s.archive_offset = off;
            off += s.comp_len;
        }

        // Every byte of L is written by a successful segment decode, and every
        // byte of `work` by the inverse BWT, so neither is zero-filled first.
        static const bool dtiming = std::getenv("PIPR_BWT_TIMING") != nullptr;
        auto dt0 = std::chrono::steady_clock::now();
        auto dsec = [&]() {
            auto now = std::chrono::steady_clock::now();
            double d = std::chrono::duration<double>(now - dt0).count();
            dt0 = now;
            return d;
        };
        double d_ent = 0, d_ibwt = 0, d_lzp = 0;
        std::unique_ptr<uint8_t[]> L(new uint8_t[work_len]);
        std::atomic<bool> decode_ok{true};
        const size_t decode_workers = std::min((size_t)seg_count, (size_t)worker_count);
        std::vector<QlfcScratch> decode_scratch(decode_workers == 0 ? 1 : decode_workers);
        parallel_for_jobs(seg_count, worker_count, [&](size_t si) {
            const SegmentWire &s = segments[si];
            const size_t scratch_index = decode_workers <= 1 ? 0
                : std::min((size_t)pipr_omp::thread_num(), decode_workers - 1);
            if (!qlfc_decode_segment(in + s.archive_offset, s.comp_len,
                                     L.get() + s.plain_offset, s.plain_len,
                                     &decode_scratch[scratch_index])) {
                decode_ok.store(false, std::memory_order_relaxed);
            }
        });
        if (!decode_ok.load(std::memory_order_relaxed)) return fail("entropy decode failed");
        d_ent = dsec();

        uint8_t *dst = nullptr;
        if (fixed) {
            if (fixed_len != raw_len) return fail("output length mismatch");
            dst = fixed;
        } else {
            grow->resize(raw_len);
            dst = grow->data();
        }
        if (has_lzp) {
            std::unique_ptr<uint8_t[]> work(new uint8_t[work_len]);
            if (!inverse_bwt_parallel(L.get(), work_len, rate, aux, work.get(), worker_count)) {
                return fail("inverse bwt failed");
            }
            d_ibwt = dsec();
            if (!lzp_decode_chunks(work.get(), work_len, lzp_chunks, lzp_esc, lzp_min, lzp_ht, dst, raw_len,
                                   worker_count)) {
                return fail("lzp decode failed");
            }
        } else {
            if (!inverse_bwt_parallel(L.get(), work_len, rate, aux, dst, worker_count)) {
                return fail("inverse bwt failed");
            }
        }
        d_lzp = dsec();
        if (crc32(dst, raw_len) != raw_crc) return fail("raw crc mismatch");
        if (dtiming)
            std::fprintf(stderr, "[bwt-dec] work=%zu T=%d ent=%.3fs ibwt=%.3fs lzp=%.3fs crc=%.3fs\n",
                         (size_t)work_len, (int)worker_count, d_ent, d_ibwt, d_lzp, dsec());
        return true;
    } catch (...) {
        if (grow) grow->clear();
        return fail("exception during decode");
    }
}

inline bool decompress(const uint8_t *in, size_t len, std::vector<uint8_t> &out,
                       int threads, std::string *err,
                       uint64_t max_output_size = kDefaultMaxOutputSize) {
    return decompress_core(in, len, &out, nullptr, 0, threads, err, max_output_size);
}

// Decode straight into a caller buffer of exactly the raw length.
inline bool decompress_into(const uint8_t *in, size_t len, uint8_t *out, size_t out_len,
                            int threads, std::string *err,
                            uint64_t max_output_size = kDefaultMaxOutputSize) {
    if (out == nullptr && out_len != 0) {
        if (err) *err = "null output";
        return false;
    }
    std::vector<uint8_t> unused;
    return decompress_core(in, len, out_len == 0 ? &unused : nullptr, out_len == 0 ? nullptr : out, out_len,
                           threads, err, max_output_size);
}

}  // namespace pipr_bwt

// Keep the implementation-local SA alphabet macro from leaking into users of
// this header.  All embedded code above has already been expanded/parsed.
#undef ALPHABET_SIZE

#endif  // PIPR_BWT_HPP_INCLUDED
