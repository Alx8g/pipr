// pipr_bwt.hpp -- zero-external-dependency parallel whole-block BWT+QLFC.
//
// Copyright (c) 2026 Cognition / pipr war-room contributors.
//
// The suffix-array core embedded below is a source-level adaptation of libsais
// 2.12.1, Copyright (c) 2021-2026 Ilya Grebnov <ilya.grebnov@gmail.com>,
// licensed under Apache-2.0 WITH LLVM-exception.  The QLFC entropy stage is a
// clean self-contained implementation of the published libbsc QLFC design
// (Apache-2.0, Copyright Ilya Grebnov and contributors); no libbsc or libsais
// object files, shared libraries, OpenMP runtime, or other external
// dependencies are required.  See the upstream projects for full license texts.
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

/*--

This file is a part of libsais, a library for linear time suffix array,
longest common prefix array and burrows wheeler transform construction.

   Copyright (c) 2021-2026 Ilya Grebnov <ilya.grebnov@gmail.com>

   Licensed under the Apache License, Version 2.0 with LLVM Exceptions
   (the "License"); you may not use this file except in compliance with
   the License. You may obtain a copy of the License in the file LICENSE
   distributed with this software or at

       https://llvm.org/LICENSE.txt

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

   SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

Please see the file LICENSE for full copyright information.

--*/



#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

    #define UNUSED(_x)                  (void)(_x)

typedef int32_t                         sa_sint_t;
typedef uint32_t                        sa_uint_t;
typedef ptrdiff_t                       fast_sint_t;
typedef size_t                          fast_uint_t;

#define SAINT_BIT                       (32)
#define SAINT_MAX                       INT32_MAX
#define SAINT_MIN                       INT32_MIN

#define ALPHABET_SIZE                   (1 << CHAR_BIT)
#define UNBWT_FASTBITS                  (17)
#define UNBWT_CHAINS                    (24)
#define UNBWT_CHAINS_LARGE              (64)
#define UNBWT_CHAINS_LARGE_MIN_SIZE     (16777216)
#define UNBWT_CHAIN_MARKS               (4096)
#define UNBWT_CHAIN_MIN_SIZE            (65536)
#define UNBWT_CHAIN_THREADS_MIN_SIZE    (262144)
#define UNBWT_CHAIN_MIN_SIZE_AUX        (1048576)
#define UNBWT_CHAIN_ANY_BLOCKS_MIN_SIZE (33554432)
#define UNBWT_CHUNK_SIZE                (16320)
#define UNBWT_CHUNK_SIZE_SMALL          (4080)
#define UNBWT_DECODE_12_MIN_SIZE        (262144)
#define UNBWT_DECODE_16_MIN_SIZE        (8388608)
#define UNBWT_PACKED_MAX_SIZE           (65535)
#define UNBWT_SYMBOL_ROWS_MAX_SIZE      (8388607)
#define UNBWT_FIRST_SYMBOLS             (15)
#define UNBWT_MARK                      (((sa_uint_t)1) << (SAINT_BIT - 1))

#define SUFFIX_GROUP_BIT                (SAINT_BIT - 1)
#define SUFFIX_GROUP_MARKER             (((sa_sint_t)1) << (SUFFIX_GROUP_BIT - 1))

#define BUCKETS_INDEX2(_c, _s)          (((_c) << 1) + (_s))
#define BUCKETS_INDEX4(_c, _s)          (((_c) << 2) + (_s))

#define LIBSAIS_LOCAL_BUFFER_SIZE       (2000)
#define LIBSAIS_PER_THREAD_CACHE_SIZE   (24576)

#define LIBSAIS_NONUNIQUE_INSERTION_SORT_SIZE   (16)
#define LIBSAIS_NONUNIQUE_PREFETCH_GROUPS       (16)
#define LIBSAIS_NONUNIQUE_PREFETCH_MEMBERS      (32)
#define LIBSAIS_NONUNIQUE_DEFERRED_STEPS        (16)
#define LIBSAIS_NONUNIQUE_BUDGET_STEPS          (4)
#define LIBSAIS_NONUNIQUE_SAMPLES               (512)

#define LIBSAIS_FLAGS_NONE              (0)
#define LIBSAIS_FLAGS_BWT               (1)
#define LIBSAIS_FLAGS_GSA               (2)
#define LIBSAIS_FLAGS_CYCLIC            (4)

typedef struct LIBSAIS_THREAD_CACHE
{
        sa_sint_t                       symbol;
        sa_sint_t                       index;
} LIBSAIS_THREAD_CACHE;

typedef struct LIBSAIS_NONUNIQUE_SUFFIX
{
        sa_sint_t                       name;
        sa_sint_t                       cursor;
        sa_sint_t                       index;
} LIBSAIS_NONUNIQUE_SUFFIX;

typedef union LIBSAIS_THREAD_STATE
{
    struct
    {
        fast_sint_t                     position;
        fast_sint_t                     count;

        fast_sint_t                     m;

        sa_sint_t *                     buckets;
        LIBSAIS_THREAD_CACHE *          cache;
    } state;

    uint8_t padding[64];
} LIBSAIS_THREAD_STATE;

typedef struct LIBSAIS_CONTEXT
{
    sa_sint_t *                         buckets;
    LIBSAIS_THREAD_STATE *              thread_state;
    fast_sint_t                         threads;
} LIBSAIS_CONTEXT;

typedef struct LIBSAIS_UNBWT_CHAIN
{
    sa_uint_t                           row;
    sa_uint_t                           next;
    sa_uint_t                           lf;
    sa_uint_t                           lf_next;
    sa_uint_t                           chunk;
    sa_uint_t                           offset;
    sa_uint_t                           length;
    sa_uint_t                           successor;
    sa_uint_t                           position;
    sa_uint_t                           gap;
} LIBSAIS_UNBWT_CHAIN;

typedef struct LIBSAIS_UNBWT_SLOT
{
    fast_uint_t                         p;
    fast_uint_t                         chain;
    fast_uint_t                         chunk;
    fast_sint_t                         length;
    uint8_t *                           out;
    uint8_t *                           end;
} LIBSAIS_UNBWT_SLOT;

typedef struct LIBSAIS_UNBWT_CONTEXT
{
    sa_uint_t *                         bucket2;
    uint16_t *                          fastbits;
    sa_uint_t *                         buckets;
    sa_uint_t *                         marks;
    LIBSAIS_UNBWT_CHAIN *               chains;
    uint8_t *                           slack;
    sa_uint_t *                         links;
    fast_sint_t                         threads;
} LIBSAIS_UNBWT_CONTEXT;

#if defined(__GNUC__) || defined(__clang__)
    #define RESTRICT __restrict__
#elif defined(_MSC_VER) || defined(__INTEL_COMPILER)
    #define RESTRICT __restrict
#else
    #error Your compiler, configuration or platform is not supported.
#endif

#if defined(__GNUC__) || defined(__clang__)
    #define LIBSAIS_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
    #define LIBSAIS_NOINLINE __declspec(noinline)
#else
    #define LIBSAIS_NOINLINE
#endif

#if defined(__has_builtin)
    #if __has_builtin(__builtin_prefetch)
        #define HAS_BUILTIN_PREFETCH
    #endif
#elif defined(__GNUC__) && (((__GNUC__ == 3) && (__GNUC_MINOR__ >= 2)) || (__GNUC__ >= 4))
    #define HAS_BUILTIN_PREFETCH
#endif

#if defined(__has_builtin)
    #if __has_builtin(__builtin_bswap16)
        #define HAS_BUILTIN_BSWAP16
    #endif
#elif defined(__GNUC__) && (((__GNUC__ == 4) && (__GNUC_MINOR__ >= 8)) || (__GNUC__ >= 5))
    #define HAS_BUILTIN_BSWAP16
#endif

#define LIBSAIS_CPU_FEATURE_NONE    0
#define LIBSAIS_CPU_FEATURE_A64     1
#define LIBSAIS_CPU_FEATURE_SSE2    2
#define LIBSAIS_CPU_FEATURE_AVX2    3

#ifndef LIBSAIS_CPU_FEATURE
    #if defined(__AVX2__)
        #define LIBSAIS_CPU_FEATURE LIBSAIS_CPU_FEATURE_AVX2
    #elif (defined(__SSE2__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(_M_AMD64) || defined(_M_X64)) && !defined(_M_ARM64EC)
        #define LIBSAIS_CPU_FEATURE LIBSAIS_CPU_FEATURE_SSE2
    #elif (defined(__aarch64__) && !defined(__AARCH64EB__)) || defined(_M_ARM64)
        #define LIBSAIS_CPU_FEATURE LIBSAIS_CPU_FEATURE_A64
    #else
        #define LIBSAIS_CPU_FEATURE LIBSAIS_CPU_FEATURE_NONE
    #endif
#endif

#if (LIBSAIS_CPU_FEATURE != LIBSAIS_CPU_FEATURE_NONE) && (LIBSAIS_CPU_FEATURE != LIBSAIS_CPU_FEATURE_A64) && (LIBSAIS_CPU_FEATURE != LIBSAIS_CPU_FEATURE_SSE2) && (LIBSAIS_CPU_FEATURE != LIBSAIS_CPU_FEATURE_AVX2)
    #error Your compiler, configuration or platform is not supported.
#endif

#if LIBSAIS_CPU_FEATURE >= LIBSAIS_CPU_FEATURE_SSE2
    #if defined(_MSC_VER)
        #include <intrin.h>
    #elif defined(__GNUC__)
        #include <x86intrin.h>
    #endif
#elif LIBSAIS_CPU_FEATURE == LIBSAIS_CPU_FEATURE_A64
    #include <arm_neon.h>
    #if defined(_MSC_VER) && !defined(__clang__)
        #pragma warning(disable: 4223)
    #endif
#endif

#if defined(HAS_BUILTIN_PREFETCH)
    #define libsais_prefetchr(address) __builtin_prefetch((const void *)(address), 0, 3)
    #define libsais_prefetchw(address) __builtin_prefetch((const void *)(address), 1, 3)
#elif (defined (_M_IX86) || defined (_M_AMD64)) && !defined (_M_ARM64EC)
    #include <intrin.h>
    #define libsais_prefetchr(address) _mm_prefetch((const void *)(address), _MM_HINT_T0)
    #define libsais_prefetchw(address) _m_prefetchw((const void *)(address))
#elif defined (_M_ARM)
    #include <intrin.h>
    #define libsais_prefetchr(address) __prefetch((const void *)(address))
    #define libsais_prefetchw(address) __prefetchw((const void *)(address))
#elif defined (_M_ARM64) || defined (_M_ARM64EC)
    #include <intrin.h>
    #define libsais_prefetchr(address) __prefetch2((const void *)(address), 0)
    #define libsais_prefetchw(address) __prefetch2((const void *)(address), 16)
#else
    #error Your compiler, configuration or platform is not supported.
#endif

#if !defined(__LITTLE_ENDIAN__) && !defined(__BIG_ENDIAN__)
    #if (defined(_LITTLE_ENDIAN) && !defined(_BIG_ENDIAN)) \
            || (defined(BYTE_ORDER) && defined(LITTLE_ENDIAN) && BYTE_ORDER == LITTLE_ENDIAN) \
            || (defined(_BYTE_ORDER) && defined(_LITTLE_ENDIAN) && _BYTE_ORDER == _LITTLE_ENDIAN) \
            || (defined(__BYTE_ORDER) && defined(__LITTLE_ENDIAN) && __BYTE_ORDER == __LITTLE_ENDIAN) \
            || (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        #define __LITTLE_ENDIAN__
    #elif (defined(_BIG_ENDIAN) && !defined(_LITTLE_ENDIAN)) \
            || (defined(BYTE_ORDER) && defined(BIG_ENDIAN) && BYTE_ORDER == BIG_ENDIAN) \
            || (defined(_BYTE_ORDER) && defined(_BIG_ENDIAN) && _BYTE_ORDER == _BIG_ENDIAN) \
            || (defined(__BYTE_ORDER) && defined(__BIG_ENDIAN) && __BYTE_ORDER == __BIG_ENDIAN) \
            || (defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
        #define __BIG_ENDIAN__
    #elif defined(_WIN32)
        #define __LITTLE_ENDIAN__
    #else
        #error Your compiler, configuration or platform is not supported.
    #endif
#endif

#if defined(__LITTLE_ENDIAN__) && !defined(__BIG_ENDIAN__)
    #if defined(HAS_BUILTIN_BSWAP16)
        #define libsais_bswap16(x) (__builtin_bswap16(x))
    #elif defined(_MSC_VER) && !defined(__INTEL_COMPILER)
        #define libsais_bswap16(x) (_byteswap_ushort(x))
    #else
        #define libsais_bswap16(x) ((uint16_t)(x >> 8) | (uint16_t)(x << 8))
    #endif
#elif !defined(__LITTLE_ENDIAN__) && defined(__BIG_ENDIAN__)
    #define libsais_bswap16(x) (x)
#else
    #error Your compiler, configuration or platform is not supported.
#endif

#if (LIBSAIS_CPU_FEATURE != LIBSAIS_CPU_FEATURE_NONE) && defined(__BIG_ENDIAN__)
    #error Your compiler, configuration or platform is not supported.
#endif

static void * libsais_align_up(const void * address, size_t alignment)
{
    return (void *)((((ptrdiff_t)address) + ((ptrdiff_t)alignment) - 1) & (-((ptrdiff_t)alignment)));
}

static void * libsais_alloc_aligned(size_t size, size_t alignment)
{
    void * address = malloc(size + sizeof(short) + alignment - 1);
    if (address != NULL)
    {
        void * aligned_address = libsais_align_up((void *)((ptrdiff_t)address + (ptrdiff_t)(sizeof(short))), alignment);
        ((short *)aligned_address)[-1] = (short)((ptrdiff_t)aligned_address - (ptrdiff_t)address);

        return aligned_address;
    }

    return NULL;
}

static void libsais_free_aligned(void * aligned_address)
{
    if (aligned_address != NULL)
    {
        free((void *)((ptrdiff_t)aligned_address - ((short *)aligned_address)[-1]));
    }
}

static LIBSAIS_THREAD_STATE * libsais_alloc_thread_state(sa_sint_t threads)
{
    if ((size_t)threads > SIZE_MAX / (LIBSAIS_PER_THREAD_CACHE_SIZE * sizeof(LIBSAIS_THREAD_CACHE)) || (fast_sint_t)threads > PTRDIFF_MAX / (32 * (fast_sint_t)threads)) { return NULL; }

    LIBSAIS_THREAD_STATE *  RESTRICT thread_state    = (LIBSAIS_THREAD_STATE *)libsais_alloc_aligned((size_t)threads * sizeof(LIBSAIS_THREAD_STATE), 4096);
    sa_sint_t *             RESTRICT thread_buckets  = (sa_sint_t *)libsais_alloc_aligned((size_t)threads * 4 * ALPHABET_SIZE * sizeof(sa_sint_t), 4096);
    LIBSAIS_THREAD_CACHE *  RESTRICT thread_cache    = (LIBSAIS_THREAD_CACHE *)libsais_alloc_aligned((size_t)threads * LIBSAIS_PER_THREAD_CACHE_SIZE * sizeof(LIBSAIS_THREAD_CACHE), 4096);

    if (thread_state != NULL && thread_buckets != NULL && thread_cache != NULL)
    {
        fast_sint_t t;
        for (t = 0; t < threads; ++t)
        { 
            thread_state[t].state.buckets   = thread_buckets;   thread_buckets  += 4 * ALPHABET_SIZE;
            thread_state[t].state.cache     = thread_cache;     thread_cache    += LIBSAIS_PER_THREAD_CACHE_SIZE;
        }

        return thread_state;
    }

    libsais_free_aligned(thread_cache);
    libsais_free_aligned(thread_buckets);
    libsais_free_aligned(thread_state);
    return NULL;
}

static void libsais_free_thread_state(LIBSAIS_THREAD_STATE * thread_state)
{
    if (thread_state != NULL)
    {
        libsais_free_aligned(thread_state[0].state.cache);
        libsais_free_aligned(thread_state[0].state.buckets);
        libsais_free_aligned(thread_state);
    }
}


static void libsais_flip_suffix_markers_omp(sa_sint_t * RESTRICT SA, sa_sint_t l, sa_sint_t threads)
{
    {
        UNUSED(threads);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (l / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : l - omp_block_start;

        fast_sint_t i; for (i = omp_block_start; i < omp_block_start + omp_block_size; ++i) { SA[i] ^= SAINT_MIN; }
    }
}

#if LIBSAIS_CPU_FEATURE != LIBSAIS_CPU_FEATURE_NONE

typedef uint16_t libsais_index_t;

#endif

#if LIBSAIS_CPU_FEATURE >= LIBSAIS_CPU_FEATURE_AVX2

#define LIBSAIS_LANES (32)

typedef __m256i libsais_lanes_t;

static libsais_lanes_t libsais_lanes_broadcast(fast_sint_t c)
{
    return _mm256_set1_epi8((char)(c));
}

static libsais_lanes_t libsais_load_reversed(const uint8_t * RESTRICT p)
{
    const __m256i reverse_bytes = _mm256_broadcastsi128_si256(_mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));

    __m256i v = _mm256_load_si256((const __m256i *)(const void *)p);

    return _mm256_shuffle_epi8(_mm256_permute2x128_si256(v, v, 1), reverse_bytes);
}

#define libsais_lanes_shift_in(cur, prev)   _mm256_alignr_epi8((cur), _mm256_permute2x128_si256((prev), (cur), 0x21), 15)
#define libsais_lanes_shift_out(cur, next)  _mm256_alignr_epi8(_mm256_permute2x128_si256((cur), (next), 0x21), (cur), 1)
#define libsais_lanes_type_pair(own, pred)  _mm256_sub_epi8(_mm256_and_si256((own), _mm256_set1_epi8(2)), (pred))

static uint64_t libsais_mask_greater_or_equal(libsais_lanes_t c0, libsais_lanes_t c1)
{
    return (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(c0, c1), c0));
}

static uint64_t libsais_mask_equal(libsais_lanes_t c0, libsais_lanes_t c1)
{
    return (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, c1));
}

static void libsais_lanes_from_mask(uint64_t bits, libsais_lanes_t * RESTRICT lanes)
{
    const __m256i weights = _mm256_broadcastsi128_si256(_mm_set_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1));
    const __m256i bytes0  = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i bytes1  = _mm256_set_epi8(7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4);

    __m256i v = _mm256_set1_epi64x((long long)bits);

    lanes[0] = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(v, bytes0), weights), weights);
    lanes[1] = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(v, bytes1), weights), weights);
}

static void libsais_store_indices(libsais_lanes_t c, libsais_lanes_t t, libsais_index_t * RESTRICT index)
{
    _mm256_storeu_si256((__m256i *)(void *)&index[0], _mm256_unpacklo_epi8(c, t));
    _mm256_storeu_si256((__m256i *)(void *)&index[16], _mm256_unpackhi_epi8(c, t));
}

#define LIBSAIS_LMS_MARGIN (36)

#if SAINT_BIT == 32

typedef __m256i libsais_lms_base_t;

static libsais_lms_base_t libsais_lms_base(fast_sint_t base)
{
    return _mm256_set1_epi32((int)base);
}

static libsais_lms_base_t libsais_store_lms_lanes(sa_sint_t * RESTRICT p, libsais_lms_base_t base, const uint8_t * RESTRICT lanes)
{
    _mm256_storeu_si256((__m256i *)(void *)p, _mm256_sub_epi32(base, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)lanes))));

    return _mm256_sub_epi32(base, _mm256_set1_epi32(8));
}

#else

typedef __m256i libsais_lms_base_t;

static libsais_lms_base_t libsais_lms_base(fast_sint_t base)
{
    return _mm256_set1_epi64x((long long)base);
}

static libsais_lms_base_t libsais_store_lms_lanes(sa_sint_t * RESTRICT p, libsais_lms_base_t base, const uint8_t * RESTRICT lanes)
{
    __m128i v = _mm_loadl_epi64((const __m128i *)(const void *)lanes);

    _mm256_storeu_si256((__m256i *)(void *)&p[0], _mm256_sub_epi64(base, _mm256_cvtepu8_epi64(v)));
    _mm256_storeu_si256((__m256i *)(void *)&p[4], _mm256_sub_epi64(base, _mm256_cvtepu8_epi64(_mm_srli_si128(v, 4))));

    return _mm256_sub_epi64(base, _mm256_set1_epi64x(8));
}

#endif

#if SAINT_BIT == 32

#define LIBSAIS_LANES_32S (32)

typedef struct libsais_lanes_32s_t
{
    __m256i                             v0, v1, v2, v3;
} libsais_lanes_32s_t;

static __m256i libsais_load_reversed_8x32s(const sa_sint_t * RESTRICT p)
{
    return _mm256_shuffle_epi32(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128((const __m128i *)(const void *)&p[16])), _mm_load_si128((const __m128i *)(const void *)&p[0]), 1), _MM_SHUFFLE(0, 1, 2, 3));
}

static libsais_lanes_32s_t libsais_lanes_broadcast_32s(fast_sint_t c)
{
    libsais_lanes_32s_t r; r.v0 = r.v1 = r.v2 = r.v3 = _mm256_set1_epi32((int)(c));

    return r;
}

static libsais_lanes_32s_t libsais_load_reversed_32s(const sa_sint_t * RESTRICT p)
{
    libsais_lanes_32s_t r; r.v0 = libsais_load_reversed_8x32s(&p[12]); r.v1 = libsais_load_reversed_8x32s(&p[8]); r.v2 = libsais_load_reversed_8x32s(&p[4]); r.v3 = libsais_load_reversed_8x32s(&p[0]);

    return r;
}

static libsais_lanes_32s_t libsais_lanes_shift_in_32s(libsais_lanes_32s_t cur, libsais_lanes_32s_t prev)
{
    libsais_lanes_32s_t r;

    r.v0 = _mm256_alignr_epi8(cur.v0, _mm256_permute2x128_si256(prev.v3, cur.v3, 0x21), 12);
    r.v1 = _mm256_alignr_epi8(cur.v1, cur.v0, 12);
    r.v2 = _mm256_alignr_epi8(cur.v2, cur.v1, 12);
    r.v3 = _mm256_alignr_epi8(cur.v3, cur.v2, 12);

    return r;
}

static uint64_t libsais_mask_32s(__m256i m0, __m256i m1, __m256i m2, __m256i m3)
{
    return (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_packs_epi32(m0, m1), _mm256_packs_epi32(m2, m3)));
}

static uint64_t libsais_mask_greater_or_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    return libsais_mask_32s(_mm256_cmpeq_epi32(_mm256_max_epi32(c0.v0, c1.v0), c0.v0), _mm256_cmpeq_epi32(_mm256_max_epi32(c0.v1, c1.v1), c0.v1), _mm256_cmpeq_epi32(_mm256_max_epi32(c0.v2, c1.v2), c0.v2), _mm256_cmpeq_epi32(_mm256_max_epi32(c0.v3, c1.v3), c0.v3));
}

static uint64_t libsais_mask_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    return libsais_mask_32s(_mm256_cmpeq_epi32(c0.v0, c1.v0), _mm256_cmpeq_epi32(c0.v1, c1.v1), _mm256_cmpeq_epi32(c0.v2, c1.v2), _mm256_cmpeq_epi32(c0.v3, c1.v3));
}

static uint64_t libsais_mask_negative_32s(libsais_lanes_32s_t c)
{
    return libsais_mask_32s(c.v0, c.v1, c.v2, c.v3);
}

#else

#define LIBSAIS_LANES_32S (4)

typedef __m256i libsais_lanes_32s_t;

static libsais_lanes_32s_t libsais_lanes_broadcast_32s(fast_sint_t c)
{
    return _mm256_set1_epi64x((long long)(c));
}

static libsais_lanes_32s_t libsais_load_reversed_32s(const sa_sint_t * RESTRICT p)
{
    return _mm256_permute4x64_epi64(_mm256_load_si256((const __m256i *)(const void *)p), _MM_SHUFFLE(0, 1, 2, 3));
}

#define libsais_lanes_shift_in_32s(cur, prev)           _mm256_alignr_epi8((cur), _mm256_permute2x128_si256((prev), (cur), 0x21), 8)

static uint64_t libsais_mask_greater_or_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    return (uint64_t)(uint32_t)(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(c1, c0))) ^ 15);
}

static uint64_t libsais_mask_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    return (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(c0, c1)));
}

static uint64_t libsais_mask_negative_32s(libsais_lanes_32s_t c)
{
    return (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(c));
}

#endif


#elif LIBSAIS_CPU_FEATURE >= LIBSAIS_CPU_FEATURE_SSE2

#define LIBSAIS_LANES (16)

typedef __m128i libsais_lanes_t;

static libsais_lanes_t libsais_lanes_broadcast(fast_sint_t c)
{
    return _mm_set1_epi8((char)(c));
}

static libsais_lanes_t libsais_load_reversed(const uint8_t * RESTRICT p)
{
    __m128i v = _mm_load_si128((const __m128i *)(const void *)p);

    v = _mm_shuffle_epi32(v, _MM_SHUFFLE(0, 1, 2, 3));
    v = _mm_shufflehi_epi16(_mm_shufflelo_epi16(v, _MM_SHUFFLE(2, 3, 0, 1)), _MM_SHUFFLE(2, 3, 0, 1));

    return _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
}

#define libsais_lanes_shift_in(cur, prev)   _mm_or_si128(_mm_slli_si128((cur), 1), _mm_srli_si128((prev), 15))
#define libsais_lanes_shift_out(cur, next)  _mm_or_si128(_mm_srli_si128((cur), 1), _mm_slli_si128((next), 15))
#define libsais_lanes_type_pair(own, pred)  _mm_sub_epi8(_mm_and_si128((own), _mm_set1_epi8(2)), (pred))

static uint64_t libsais_mask_greater_or_equal(libsais_lanes_t c0, libsais_lanes_t c1)
{
    return (uint64_t)(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(c0, c1), c0));
}

static uint64_t libsais_mask_equal(libsais_lanes_t c0, libsais_lanes_t c1)
{
    return (uint64_t)(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(c0, c1));
}

static void libsais_lanes_from_mask(uint64_t bits, libsais_lanes_t * RESTRICT lanes)
{
    const __m128i weights = _mm_set_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);

    __m128i v = _mm_set_epi64x(0, (long long)bits); v = _mm_unpacklo_epi8(v, v);
    __m128i lo = _mm_unpacklo_epi16(v, v), hi = _mm_unpackhi_epi16(v, v);

    lanes[0] = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 1, 0, 0)), weights), weights);
    lanes[1] = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi32(lo, _MM_SHUFFLE(3, 3, 2, 2)), weights), weights);
    lanes[2] = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi32(hi, _MM_SHUFFLE(1, 1, 0, 0)), weights), weights);
    lanes[3] = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi32(hi, _MM_SHUFFLE(3, 3, 2, 2)), weights), weights);
}

static void libsais_store_indices(libsais_lanes_t c, libsais_lanes_t t, libsais_index_t * RESTRICT index)
{
    _mm_storeu_si128((__m128i *)(void *)&index[0], _mm_unpacklo_epi8(c, t));
    _mm_storeu_si128((__m128i *)(void *)&index[8], _mm_unpackhi_epi8(c, t));
}

#define LIBSAIS_LMS_MARGIN (36)

#if SAINT_BIT == 32

typedef __m128i libsais_lms_base_t;

static libsais_lms_base_t libsais_lms_base(fast_sint_t base)
{
    return _mm_set1_epi32((int)base);
}

static libsais_lms_base_t libsais_store_lms_lanes(sa_sint_t * RESTRICT p, libsais_lms_base_t base, const uint8_t * RESTRICT lanes)
{
    __m128i v = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(const void *)lanes), _mm_setzero_si128());

    _mm_storeu_si128((__m128i *)(void *)&p[0], _mm_sub_epi32(base, _mm_unpacklo_epi16(v, _mm_setzero_si128())));
    _mm_storeu_si128((__m128i *)(void *)&p[4], _mm_sub_epi32(base, _mm_unpackhi_epi16(v, _mm_setzero_si128())));

    return _mm_sub_epi32(base, _mm_set1_epi32(8));
}

#else

typedef __m128i libsais_lms_base_t;

static libsais_lms_base_t libsais_lms_base(fast_sint_t base)
{
    return _mm_set1_epi64x((long long)base);
}

static libsais_lms_base_t libsais_store_lms_lanes(sa_sint_t * RESTRICT p, libsais_lms_base_t base, const uint8_t * RESTRICT lanes)
{
    __m128i z = _mm_setzero_si128(), v = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(const void *)lanes), z);
    __m128i lo = _mm_unpacklo_epi16(v, z), hi = _mm_unpackhi_epi16(v, z);

    _mm_storeu_si128((__m128i *)(void *)&p[0], _mm_sub_epi64(base, _mm_unpacklo_epi32(lo, z)));
    _mm_storeu_si128((__m128i *)(void *)&p[2], _mm_sub_epi64(base, _mm_unpackhi_epi32(lo, z)));
    _mm_storeu_si128((__m128i *)(void *)&p[4], _mm_sub_epi64(base, _mm_unpacklo_epi32(hi, z)));
    _mm_storeu_si128((__m128i *)(void *)&p[6], _mm_sub_epi64(base, _mm_unpackhi_epi32(hi, z)));

    return _mm_sub_epi64(base, _mm_set1_epi64x(8));
}

#endif

#if SAINT_BIT == 32

#define LIBSAIS_LANES_32S (16)

typedef struct libsais_lanes_32s_t
{
    __m128i                             v0, v1, v2, v3;
} libsais_lanes_32s_t;

static __m128i libsais_load_reversed_4x32s(const sa_sint_t * RESTRICT p)
{
    return _mm_shuffle_epi32(_mm_load_si128((const __m128i *)(const void *)p), _MM_SHUFFLE(0, 1, 2, 3));
}

static libsais_lanes_32s_t libsais_lanes_broadcast_32s(fast_sint_t c)
{
    libsais_lanes_32s_t r; r.v0 = r.v1 = r.v2 = r.v3 = _mm_set1_epi32((int)(c));

    return r;
}

static libsais_lanes_32s_t libsais_load_reversed_32s(const sa_sint_t * RESTRICT p)
{
    libsais_lanes_32s_t r; r.v0 = libsais_load_reversed_4x32s(&p[12]); r.v1 = libsais_load_reversed_4x32s(&p[8]); r.v2 = libsais_load_reversed_4x32s(&p[4]); r.v3 = libsais_load_reversed_4x32s(&p[0]);

    return r;
}

static uint64_t libsais_mask_32s(__m128i m0, __m128i m1, __m128i m2, __m128i m3)
{
    return (uint64_t)(uint32_t)_mm_movemask_epi8(_mm_packs_epi16(_mm_packs_epi32(m0, m1), _mm_packs_epi32(m2, m3)));
}

static uint64_t libsais_mask_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    return libsais_mask_32s(_mm_cmpeq_epi32(c0.v0, c1.v0), _mm_cmpeq_epi32(c0.v1, c1.v1), _mm_cmpeq_epi32(c0.v2, c1.v2), _mm_cmpeq_epi32(c0.v3, c1.v3));
}

static uint64_t libsais_mask_negative_32s(libsais_lanes_32s_t c)
{
    return libsais_mask_32s(c.v0, c.v1, c.v2, c.v3);
}

#define libsais_lanes_funnel_32s(cur, prev)             _mm_or_si128(_mm_slli_si128((cur), 4), _mm_srli_si128((prev), 12))

static uint64_t libsais_mask_greater_or_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    return libsais_mask_32s(_mm_cmpgt_epi32(c1.v0, c0.v0), _mm_cmpgt_epi32(c1.v1, c0.v1), _mm_cmpgt_epi32(c1.v2, c0.v2), _mm_cmpgt_epi32(c1.v3, c0.v3)) ^ 0xffff;
}

static libsais_lanes_32s_t libsais_lanes_shift_in_32s(libsais_lanes_32s_t cur, libsais_lanes_32s_t prev)
{
    libsais_lanes_32s_t r; r.v0 = libsais_lanes_funnel_32s(cur.v0, prev.v3); r.v1 = libsais_lanes_funnel_32s(cur.v1, cur.v0); r.v2 = libsais_lanes_funnel_32s(cur.v2, cur.v1); r.v3 = libsais_lanes_funnel_32s(cur.v3, cur.v2);

    return r;
}

#else

#define LIBSAIS_LANES_32S (8)

typedef struct libsais_lanes_32s_t
{
    __m128i                             v0, v1, v2, v3;
} libsais_lanes_32s_t;

static __m128i libsais_load_reversed_2x64s(const sa_sint_t * RESTRICT p)
{
    return _mm_shuffle_epi32(_mm_load_si128((const __m128i *)(const void *)p), _MM_SHUFFLE(1, 0, 3, 2));
}

static libsais_lanes_32s_t libsais_lanes_broadcast_32s(fast_sint_t c)
{
    libsais_lanes_32s_t r; r.v0 = r.v1 = r.v2 = r.v3 = _mm_set1_epi64x((long long)(c));

    return r;
}

static libsais_lanes_32s_t libsais_load_reversed_32s(const sa_sint_t * RESTRICT p)
{
    libsais_lanes_32s_t r; r.v0 = libsais_load_reversed_2x64s(&p[6]); r.v1 = libsais_load_reversed_2x64s(&p[4]); r.v2 = libsais_load_reversed_2x64s(&p[2]); r.v3 = libsais_load_reversed_2x64s(&p[0]);

    return r;
}

static __m128i libsais_lanes_high_32s(__m128i a, __m128i b)
{
    return _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), _MM_SHUFFLE(3, 1, 3, 1)));
}

static __m128i libsais_lanes_low_32s(__m128i a, __m128i b)
{
    return _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), _MM_SHUFFLE(2, 0, 2, 0)));
}

static uint64_t libsais_mask_32s(__m128i m0, __m128i m1)
{
    return (uint64_t)(uint32_t)_mm_movemask_epi8(_mm_packs_epi16(_mm_packs_epi32(m0, m1), _mm_setzero_si128())) & 0xff;
}

static __m128i libsais_lanes_greater_4x64s(__m128i h0, __m128i l0, __m128i h1, __m128i l1)
{
    const __m128i bias = _mm_set1_epi32((int)0x80000000u);

    return _mm_or_si128(_mm_cmpgt_epi32(h1, h0), _mm_and_si128(_mm_cmpeq_epi32(h1, h0), _mm_cmpgt_epi32(_mm_xor_si128(l1, bias), _mm_xor_si128(l0, bias))));
}

static uint64_t libsais_mask_greater_or_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    __m128i h0a = libsais_lanes_high_32s(c0.v0, c0.v1), h0b = libsais_lanes_high_32s(c0.v2, c0.v3), l0a = libsais_lanes_low_32s(c0.v0, c0.v1), l0b = libsais_lanes_low_32s(c0.v2, c0.v3);
    __m128i h1a = libsais_lanes_high_32s(c1.v0, c1.v1), h1b = libsais_lanes_high_32s(c1.v2, c1.v3), l1a = libsais_lanes_low_32s(c1.v0, c1.v1), l1b = libsais_lanes_low_32s(c1.v2, c1.v3);

    return libsais_mask_32s(libsais_lanes_greater_4x64s(h0a, l0a, h1a, l1a), libsais_lanes_greater_4x64s(h0b, l0b, h1b, l1b)) ^ 0xff;
}

static uint64_t libsais_mask_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    __m128i e0 = _mm_cmpeq_epi32(c0.v0, c1.v0), e1 = _mm_cmpeq_epi32(c0.v1, c1.v1), e2 = _mm_cmpeq_epi32(c0.v2, c1.v2), e3 = _mm_cmpeq_epi32(c0.v3, c1.v3);

    return libsais_mask_32s(_mm_and_si128(libsais_lanes_high_32s(e0, e1), libsais_lanes_low_32s(e0, e1)), _mm_and_si128(libsais_lanes_high_32s(e2, e3), libsais_lanes_low_32s(e2, e3)));
}

static uint64_t libsais_mask_negative_32s(libsais_lanes_32s_t c)
{
    return libsais_mask_32s(libsais_lanes_high_32s(c.v0, c.v1), libsais_lanes_high_32s(c.v2, c.v3));
}

#define libsais_lanes_funnel_32s(cur, prev)             _mm_or_si128(_mm_slli_si128((cur), 8), _mm_srli_si128((prev), 8))

static libsais_lanes_32s_t libsais_lanes_shift_in_32s(libsais_lanes_32s_t cur, libsais_lanes_32s_t prev)
{
    libsais_lanes_32s_t r; r.v0 = libsais_lanes_funnel_32s(cur.v0, prev.v3); r.v1 = libsais_lanes_funnel_32s(cur.v1, cur.v0); r.v2 = libsais_lanes_funnel_32s(cur.v2, cur.v1); r.v3 = libsais_lanes_funnel_32s(cur.v3, cur.v2);

    return r;
}

#endif


#elif LIBSAIS_CPU_FEATURE == LIBSAIS_CPU_FEATURE_A64

#define LIBSAIS_LANES (16)

typedef uint8x16_t libsais_lanes_t;

static libsais_lanes_t libsais_lanes_broadcast(fast_sint_t c)
{
    return vdupq_n_u8((uint8_t)(c));
}

static libsais_lanes_t libsais_load_reversed(const uint8_t * RESTRICT p)
{
    uint8x16_t v = vld1q_u8(p);

    return vrev64q_u8(vextq_u8(v, v, 8));
}

#define libsais_lanes_shift_in(cur, prev)   vextq_u8((prev), (cur), 15)
#define libsais_lanes_shift_out(cur, next)  vextq_u8((cur), (next), 1)
#define libsais_lanes_type_pair(own, pred)  vsubq_u8(vandq_u8((own), vdupq_n_u8(2)), (pred))

static uint64_t libsais_mask(uint8x16_t m)
{
    const uint8x16_t weights = vcombine_u8(vcreate_u8(UINT64_C(0x8040201008040201)), vcreate_u8(UINT64_C(0x8040201008040201)));

    m = vandq_u8(m, weights);

    return (uint64_t)vaddv_u8(vget_low_u8(m)) | ((uint64_t)vaddv_u8(vget_high_u8(m)) << 8);
}

static uint64_t libsais_mask_greater_or_equal(libsais_lanes_t c0, libsais_lanes_t c1)
{
    return libsais_mask(vcgeq_u8(c0, c1));
}

static uint64_t libsais_mask_equal(libsais_lanes_t c0, libsais_lanes_t c1)
{
    return libsais_mask(vceqq_u8(c0, c1));
}

static void libsais_lanes_from_mask(uint64_t bits, libsais_lanes_t * RESTRICT lanes)
{
    const uint8x16_t weights = vcombine_u8(vcreate_u8(UINT64_C(0x8040201008040201)), vcreate_u8(UINT64_C(0x8040201008040201)));

    uint8x16_t v = vreinterpretq_u8_u64(vdupq_n_u64(bits)); fast_sint_t j;

    for (j = 0; j < 4; j += 1)
    {
        lanes[j] = vtstq_u8(vqtbl1q_u8(v, vcombine_u8(vdup_n_u8((uint8_t)(2 * j)), vdup_n_u8((uint8_t)(2 * j + 1)))), weights);
    }
}

static void libsais_store_indices(libsais_lanes_t c, libsais_lanes_t t, libsais_index_t * RESTRICT index)
{
    uint8x16x2_t v; v.val[0] = c; v.val[1] = t;

    vst2q_u8((uint8_t *)(void *)index, v);
}

#define LIBSAIS_LMS_MARGIN (36)

#if SAINT_BIT == 32

typedef int32x4_t libsais_lms_base_t;

static libsais_lms_base_t libsais_lms_base(fast_sint_t base)
{
    return vdupq_n_s32((int32_t)base);
}

static libsais_lms_base_t libsais_store_lms_lanes(sa_sint_t * RESTRICT p, libsais_lms_base_t base, const uint8_t * RESTRICT lanes)
{
    uint16x8_t v = vmovl_u8(vld1_u8(lanes));

    vst1q_s32(&p[0], vsubq_s32(base, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v)))));
    vst1q_s32(&p[4], vsubq_s32(base, vreinterpretq_s32_u32(vmovl_high_u16(v))));

    return vsubq_s32(base, vdupq_n_s32(8));
}

#else

typedef int64x2_t libsais_lms_base_t;

static libsais_lms_base_t libsais_lms_base(fast_sint_t base)
{
    return vdupq_n_s64((int64_t)base);
}

static libsais_lms_base_t libsais_store_lms_lanes(sa_sint_t * RESTRICT p, libsais_lms_base_t base, const uint8_t * RESTRICT lanes)
{
    uint16x8_t v = vmovl_u8(vld1_u8(lanes)); uint32x4_t lo = vmovl_u16(vget_low_u16(v)), hi = vmovl_high_u16(v);

    vst1q_s64(&p[0], vsubq_s64(base, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(lo)))));
    vst1q_s64(&p[2], vsubq_s64(base, vreinterpretq_s64_u64(vmovl_high_u32(lo))));
    vst1q_s64(&p[4], vsubq_s64(base, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(hi)))));
    vst1q_s64(&p[6], vsubq_s64(base, vreinterpretq_s64_u64(vmovl_high_u32(hi))));

    return vsubq_s64(base, vdupq_n_s64(8));
}

#endif

#if SAINT_BIT == 32

#define LIBSAIS_LANES_32S (4)

typedef int32x4_t libsais_lanes_32s_t;

static libsais_lanes_32s_t libsais_lanes_broadcast_32s(fast_sint_t c)
{
    return vdupq_n_s32((int32_t)(c));
}

static libsais_lanes_32s_t libsais_load_reversed_32s(const sa_sint_t * RESTRICT p)
{
    int32x4_t v = vld1q_s32(p);

    return vrev64q_s32(vextq_s32(v, v, 2));
}

#define libsais_lanes_shift_in_32s(cur, prev)           vextq_s32((prev), (cur), 3)

static uint64_t libsais_mask_32s(uint32x4_t m)
{
    static const uint32_t lanes[4] = { 1, 2, 4, 8 };

    return (uint64_t)vaddvq_u32(vandq_u32(m, vld1q_u32(lanes)));
}

static uint64_t libsais_mask_greater_or_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    return libsais_mask_32s(vcgeq_s32(c0, c1));
}

static uint64_t libsais_mask_equal_32s(libsais_lanes_32s_t c0, libsais_lanes_32s_t c1)
{
    return libsais_mask_32s(vceqq_s32(c0, c1));
}

static uint64_t libsais_mask_negative_32s(libsais_lanes_32s_t c)
{
    return libsais_mask_32s(vcltzq_s32(c));
}

#endif


#endif

#if defined(LIBSAIS_LANES)

#define LIBSAIS_LMS_HISTOGRAMS (4 * 4 * ALPHABET_SIZE)

static void libsais_count_indexed_suffixes_8u(const libsais_index_t * RESTRICT index, sa_sint_t * RESTRICT histograms)
{
    sa_sint_t * RESTRICT histograms1 = &histograms[1 * 4 * ALPHABET_SIZE];
    sa_sint_t * RESTRICT histograms2 = &histograms[2 * 4 * ALPHABET_SIZE];
    sa_sint_t * RESTRICT histograms3 = &histograms[3 * 4 * ALPHABET_SIZE];

    fast_sint_t j;

    for (j = 0; j < 60; j += 4)
    {
        histograms[index[j + 0]]++; histograms1[index[j + 1]]++; histograms2[index[j + 2]]++; histograms3[index[j + 3]]++;
    }

    histograms[index[60]]++; histograms1[index[61]]++; histograms2[index[62]]++;
}

static void libsais_merge_lms_histograms(sa_sint_t * RESTRICT buckets, const sa_sint_t * RESTRICT histograms)
{
    fast_sint_t j;

    for (j = 0; j < 4 * ALPHABET_SIZE; j += 1) { buckets[BUCKETS_INDEX4((fast_uint_t)j % ALPHABET_SIZE, (fast_uint_t)j / ALPHABET_SIZE)] += histograms[j] + histograms[j + 1 * 4 * ALPHABET_SIZE] + histograms[j + 2 * 4 * ALPHABET_SIZE] + histograms[j + 3 * 4 * ALPHABET_SIZE]; }
}

static const uint8_t libsais_lms_lanes[256][8] =
{
    { 0, 0, 0, 0, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0, 0, 0, 1 }, { 1, 0, 0, 0, 0, 0, 0, 2 }, { 2, 0, 0, 0, 0, 0, 2, 1 },
    { 1, 0, 0, 0, 0, 0, 0, 3 }, { 2, 0, 0, 0, 0, 0, 3, 1 }, { 2, 0, 0, 0, 0, 0, 3, 2 }, { 3, 0, 0, 0, 0, 3, 2, 1 },
    { 1, 0, 0, 0, 0, 0, 0, 4 }, { 2, 0, 0, 0, 0, 0, 4, 1 }, { 2, 0, 0, 0, 0, 0, 4, 2 }, { 3, 0, 0, 0, 0, 4, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 4, 3 }, { 3, 0, 0, 0, 0, 4, 3, 1 }, { 3, 0, 0, 0, 0, 4, 3, 2 }, { 4, 0, 0, 0, 4, 3, 2, 1 },
    { 1, 0, 0, 0, 0, 0, 0, 5 }, { 2, 0, 0, 0, 0, 0, 5, 1 }, { 2, 0, 0, 0, 0, 0, 5, 2 }, { 3, 0, 0, 0, 0, 5, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 5, 3 }, { 3, 0, 0, 0, 0, 5, 3, 1 }, { 3, 0, 0, 0, 0, 5, 3, 2 }, { 4, 0, 0, 0, 5, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 5, 4 }, { 3, 0, 0, 0, 0, 5, 4, 1 }, { 3, 0, 0, 0, 0, 5, 4, 2 }, { 4, 0, 0, 0, 5, 4, 2, 1 },
    { 3, 0, 0, 0, 0, 5, 4, 3 }, { 4, 0, 0, 0, 5, 4, 3, 1 }, { 4, 0, 0, 0, 5, 4, 3, 2 }, { 5, 0, 0, 5, 4, 3, 2, 1 },
    { 1, 0, 0, 0, 0, 0, 0, 6 }, { 2, 0, 0, 0, 0, 0, 6, 1 }, { 2, 0, 0, 0, 0, 0, 6, 2 }, { 3, 0, 0, 0, 0, 6, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 6, 3 }, { 3, 0, 0, 0, 0, 6, 3, 1 }, { 3, 0, 0, 0, 0, 6, 3, 2 }, { 4, 0, 0, 0, 6, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 6, 4 }, { 3, 0, 0, 0, 0, 6, 4, 1 }, { 3, 0, 0, 0, 0, 6, 4, 2 }, { 4, 0, 0, 0, 6, 4, 2, 1 },
    { 3, 0, 0, 0, 0, 6, 4, 3 }, { 4, 0, 0, 0, 6, 4, 3, 1 }, { 4, 0, 0, 0, 6, 4, 3, 2 }, { 5, 0, 0, 6, 4, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 6, 5 }, { 3, 0, 0, 0, 0, 6, 5, 1 }, { 3, 0, 0, 0, 0, 6, 5, 2 }, { 4, 0, 0, 0, 6, 5, 2, 1 },
    { 3, 0, 0, 0, 0, 6, 5, 3 }, { 4, 0, 0, 0, 6, 5, 3, 1 }, { 4, 0, 0, 0, 6, 5, 3, 2 }, { 5, 0, 0, 6, 5, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 6, 5, 4 }, { 4, 0, 0, 0, 6, 5, 4, 1 }, { 4, 0, 0, 0, 6, 5, 4, 2 }, { 5, 0, 0, 6, 5, 4, 2, 1 },
    { 4, 0, 0, 0, 6, 5, 4, 3 }, { 5, 0, 0, 6, 5, 4, 3, 1 }, { 5, 0, 0, 6, 5, 4, 3, 2 }, { 6, 0, 6, 5, 4, 3, 2, 1 },
    { 1, 0, 0, 0, 0, 0, 0, 7 }, { 2, 0, 0, 0, 0, 0, 7, 1 }, { 2, 0, 0, 0, 0, 0, 7, 2 }, { 3, 0, 0, 0, 0, 7, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 7, 3 }, { 3, 0, 0, 0, 0, 7, 3, 1 }, { 3, 0, 0, 0, 0, 7, 3, 2 }, { 4, 0, 0, 0, 7, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 7, 4 }, { 3, 0, 0, 0, 0, 7, 4, 1 }, { 3, 0, 0, 0, 0, 7, 4, 2 }, { 4, 0, 0, 0, 7, 4, 2, 1 },
    { 3, 0, 0, 0, 0, 7, 4, 3 }, { 4, 0, 0, 0, 7, 4, 3, 1 }, { 4, 0, 0, 0, 7, 4, 3, 2 }, { 5, 0, 0, 7, 4, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 7, 5 }, { 3, 0, 0, 0, 0, 7, 5, 1 }, { 3, 0, 0, 0, 0, 7, 5, 2 }, { 4, 0, 0, 0, 7, 5, 2, 1 },
    { 3, 0, 0, 0, 0, 7, 5, 3 }, { 4, 0, 0, 0, 7, 5, 3, 1 }, { 4, 0, 0, 0, 7, 5, 3, 2 }, { 5, 0, 0, 7, 5, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 7, 5, 4 }, { 4, 0, 0, 0, 7, 5, 4, 1 }, { 4, 0, 0, 0, 7, 5, 4, 2 }, { 5, 0, 0, 7, 5, 4, 2, 1 },
    { 4, 0, 0, 0, 7, 5, 4, 3 }, { 5, 0, 0, 7, 5, 4, 3, 1 }, { 5, 0, 0, 7, 5, 4, 3, 2 }, { 6, 0, 7, 5, 4, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 7, 6 }, { 3, 0, 0, 0, 0, 7, 6, 1 }, { 3, 0, 0, 0, 0, 7, 6, 2 }, { 4, 0, 0, 0, 7, 6, 2, 1 },
    { 3, 0, 0, 0, 0, 7, 6, 3 }, { 4, 0, 0, 0, 7, 6, 3, 1 }, { 4, 0, 0, 0, 7, 6, 3, 2 }, { 5, 0, 0, 7, 6, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 7, 6, 4 }, { 4, 0, 0, 0, 7, 6, 4, 1 }, { 4, 0, 0, 0, 7, 6, 4, 2 }, { 5, 0, 0, 7, 6, 4, 2, 1 },
    { 4, 0, 0, 0, 7, 6, 4, 3 }, { 5, 0, 0, 7, 6, 4, 3, 1 }, { 5, 0, 0, 7, 6, 4, 3, 2 }, { 6, 0, 7, 6, 4, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 7, 6, 5 }, { 4, 0, 0, 0, 7, 6, 5, 1 }, { 4, 0, 0, 0, 7, 6, 5, 2 }, { 5, 0, 0, 7, 6, 5, 2, 1 },
    { 4, 0, 0, 0, 7, 6, 5, 3 }, { 5, 0, 0, 7, 6, 5, 3, 1 }, { 5, 0, 0, 7, 6, 5, 3, 2 }, { 6, 0, 7, 6, 5, 3, 2, 1 },
    { 4, 0, 0, 0, 7, 6, 5, 4 }, { 5, 0, 0, 7, 6, 5, 4, 1 }, { 5, 0, 0, 7, 6, 5, 4, 2 }, { 6, 0, 7, 6, 5, 4, 2, 1 },
    { 5, 0, 0, 7, 6, 5, 4, 3 }, { 6, 0, 7, 6, 5, 4, 3, 1 }, { 6, 0, 7, 6, 5, 4, 3, 2 }, { 7, 7, 6, 5, 4, 3, 2, 1 },
    { 1, 0, 0, 0, 0, 0, 0, 8 }, { 2, 0, 0, 0, 0, 0, 8, 1 }, { 2, 0, 0, 0, 0, 0, 8, 2 }, { 3, 0, 0, 0, 0, 8, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 8, 3 }, { 3, 0, 0, 0, 0, 8, 3, 1 }, { 3, 0, 0, 0, 0, 8, 3, 2 }, { 4, 0, 0, 0, 8, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 8, 4 }, { 3, 0, 0, 0, 0, 8, 4, 1 }, { 3, 0, 0, 0, 0, 8, 4, 2 }, { 4, 0, 0, 0, 8, 4, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 4, 3 }, { 4, 0, 0, 0, 8, 4, 3, 1 }, { 4, 0, 0, 0, 8, 4, 3, 2 }, { 5, 0, 0, 8, 4, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 8, 5 }, { 3, 0, 0, 0, 0, 8, 5, 1 }, { 3, 0, 0, 0, 0, 8, 5, 2 }, { 4, 0, 0, 0, 8, 5, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 5, 3 }, { 4, 0, 0, 0, 8, 5, 3, 1 }, { 4, 0, 0, 0, 8, 5, 3, 2 }, { 5, 0, 0, 8, 5, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 5, 4 }, { 4, 0, 0, 0, 8, 5, 4, 1 }, { 4, 0, 0, 0, 8, 5, 4, 2 }, { 5, 0, 0, 8, 5, 4, 2, 1 },
    { 4, 0, 0, 0, 8, 5, 4, 3 }, { 5, 0, 0, 8, 5, 4, 3, 1 }, { 5, 0, 0, 8, 5, 4, 3, 2 }, { 6, 0, 8, 5, 4, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 8, 6 }, { 3, 0, 0, 0, 0, 8, 6, 1 }, { 3, 0, 0, 0, 0, 8, 6, 2 }, { 4, 0, 0, 0, 8, 6, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 6, 3 }, { 4, 0, 0, 0, 8, 6, 3, 1 }, { 4, 0, 0, 0, 8, 6, 3, 2 }, { 5, 0, 0, 8, 6, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 6, 4 }, { 4, 0, 0, 0, 8, 6, 4, 1 }, { 4, 0, 0, 0, 8, 6, 4, 2 }, { 5, 0, 0, 8, 6, 4, 2, 1 },
    { 4, 0, 0, 0, 8, 6, 4, 3 }, { 5, 0, 0, 8, 6, 4, 3, 1 }, { 5, 0, 0, 8, 6, 4, 3, 2 }, { 6, 0, 8, 6, 4, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 6, 5 }, { 4, 0, 0, 0, 8, 6, 5, 1 }, { 4, 0, 0, 0, 8, 6, 5, 2 }, { 5, 0, 0, 8, 6, 5, 2, 1 },
    { 4, 0, 0, 0, 8, 6, 5, 3 }, { 5, 0, 0, 8, 6, 5, 3, 1 }, { 5, 0, 0, 8, 6, 5, 3, 2 }, { 6, 0, 8, 6, 5, 3, 2, 1 },
    { 4, 0, 0, 0, 8, 6, 5, 4 }, { 5, 0, 0, 8, 6, 5, 4, 1 }, { 5, 0, 0, 8, 6, 5, 4, 2 }, { 6, 0, 8, 6, 5, 4, 2, 1 },
    { 5, 0, 0, 8, 6, 5, 4, 3 }, { 6, 0, 8, 6, 5, 4, 3, 1 }, { 6, 0, 8, 6, 5, 4, 3, 2 }, { 7, 8, 6, 5, 4, 3, 2, 1 },
    { 2, 0, 0, 0, 0, 0, 8, 7 }, { 3, 0, 0, 0, 0, 8, 7, 1 }, { 3, 0, 0, 0, 0, 8, 7, 2 }, { 4, 0, 0, 0, 8, 7, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 7, 3 }, { 4, 0, 0, 0, 8, 7, 3, 1 }, { 4, 0, 0, 0, 8, 7, 3, 2 }, { 5, 0, 0, 8, 7, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 7, 4 }, { 4, 0, 0, 0, 8, 7, 4, 1 }, { 4, 0, 0, 0, 8, 7, 4, 2 }, { 5, 0, 0, 8, 7, 4, 2, 1 },
    { 4, 0, 0, 0, 8, 7, 4, 3 }, { 5, 0, 0, 8, 7, 4, 3, 1 }, { 5, 0, 0, 8, 7, 4, 3, 2 }, { 6, 0, 8, 7, 4, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 7, 5 }, { 4, 0, 0, 0, 8, 7, 5, 1 }, { 4, 0, 0, 0, 8, 7, 5, 2 }, { 5, 0, 0, 8, 7, 5, 2, 1 },
    { 4, 0, 0, 0, 8, 7, 5, 3 }, { 5, 0, 0, 8, 7, 5, 3, 1 }, { 5, 0, 0, 8, 7, 5, 3, 2 }, { 6, 0, 8, 7, 5, 3, 2, 1 },
    { 4, 0, 0, 0, 8, 7, 5, 4 }, { 5, 0, 0, 8, 7, 5, 4, 1 }, { 5, 0, 0, 8, 7, 5, 4, 2 }, { 6, 0, 8, 7, 5, 4, 2, 1 },
    { 5, 0, 0, 8, 7, 5, 4, 3 }, { 6, 0, 8, 7, 5, 4, 3, 1 }, { 6, 0, 8, 7, 5, 4, 3, 2 }, { 7, 8, 7, 5, 4, 3, 2, 1 },
    { 3, 0, 0, 0, 0, 8, 7, 6 }, { 4, 0, 0, 0, 8, 7, 6, 1 }, { 4, 0, 0, 0, 8, 7, 6, 2 }, { 5, 0, 0, 8, 7, 6, 2, 1 },
    { 4, 0, 0, 0, 8, 7, 6, 3 }, { 5, 0, 0, 8, 7, 6, 3, 1 }, { 5, 0, 0, 8, 7, 6, 3, 2 }, { 6, 0, 8, 7, 6, 3, 2, 1 },
    { 4, 0, 0, 0, 8, 7, 6, 4 }, { 5, 0, 0, 8, 7, 6, 4, 1 }, { 5, 0, 0, 8, 7, 6, 4, 2 }, { 6, 0, 8, 7, 6, 4, 2, 1 },
    { 5, 0, 0, 8, 7, 6, 4, 3 }, { 6, 0, 8, 7, 6, 4, 3, 1 }, { 6, 0, 8, 7, 6, 4, 3, 2 }, { 7, 8, 7, 6, 4, 3, 2, 1 },
    { 4, 0, 0, 0, 8, 7, 6, 5 }, { 5, 0, 0, 8, 7, 6, 5, 1 }, { 5, 0, 0, 8, 7, 6, 5, 2 }, { 6, 0, 8, 7, 6, 5, 2, 1 },
    { 5, 0, 0, 8, 7, 6, 5, 3 }, { 6, 0, 8, 7, 6, 5, 3, 1 }, { 6, 0, 8, 7, 6, 5, 3, 2 }, { 7, 8, 7, 6, 5, 3, 2, 1 },
    { 5, 0, 0, 8, 7, 6, 5, 4 }, { 6, 0, 8, 7, 6, 5, 4, 1 }, { 6, 0, 8, 7, 6, 5, 4, 2 }, { 7, 8, 7, 6, 5, 4, 2, 1 },
    { 6, 0, 8, 7, 6, 5, 4, 3 }, { 7, 8, 7, 6, 5, 4, 3, 1 }, { 7, 8, 7, 6, 5, 4, 3, 2 }, { 8, 7, 6, 5, 4, 3, 2, 1 }
};

static fast_sint_t libsais_store_lms_suffixes(sa_sint_t * RESTRICT SA, fast_sint_t m, fast_sint_t i, uint64_t lms)
{
    libsais_lms_base_t base = libsais_lms_base(i + 1); fast_sint_t j;

    for (j = 0; j < 64; j += 8, lms >>= 8)
    {
        const uint8_t * RESTRICT lanes = libsais_lms_lanes[lms & 0xff]; base = libsais_store_lms_lanes(&SA[m - 7], base, lanes); m -= lanes[0];
    }

    return m;
}

static uint64_t libsais_classify_suffixes_8u(const uint8_t * RESTRICT T, fast_sint_t i, fast_uint_t f0, libsais_lanes_t prev, libsais_lanes_t * RESTRICT c)
{
    uint64_t greater_or_equal = 0, equal = 0, greater; fast_sint_t j;

    for (j = 0; j < 64 / LIBSAIS_LANES; j += 1)
    {
        libsais_lanes_t c0 = libsais_load_reversed(&T[i - LIBSAIS_LANES * j - (LIBSAIS_LANES - 1)]);
        libsais_lanes_t c1 = libsais_lanes_shift_in(c0, prev);

        greater_or_equal |= libsais_mask_greater_or_equal(c0, c1) << (LIBSAIS_LANES * j);
        equal            |= libsais_mask_equal(c0, c1) << (LIBSAIS_LANES * j);

        c[j] = c0; prev = c0;
    }

    greater = greater_or_equal ^ equal;

    return greater_or_equal ^ (equal & (greater_or_equal + greater + f0));
}

static void libsais_index_buckets_8u(const libsais_lanes_t * RESTRICT c, uint64_t types, libsais_index_t * RESTRICT index)
{
    libsais_lanes_t type_lanes[64 / LIBSAIS_LANES]; fast_sint_t j;

    libsais_lanes_from_mask(types, type_lanes);

    for (j = 0; j < 64 / LIBSAIS_LANES - 1; j += 1)
    {
        libsais_store_indices(c[j], libsais_lanes_type_pair(type_lanes[j], libsais_lanes_shift_out(type_lanes[j], type_lanes[j + 1])), &index[LIBSAIS_LANES * j]);
    }

    libsais_store_indices(c[j], libsais_lanes_type_pair(type_lanes[j], libsais_lanes_shift_out(type_lanes[j], type_lanes[j])), &index[LIBSAIS_LANES * j]);
}

#endif

#if defined(LIBSAIS_LANES_32S)

static uint64_t libsais_classify_suffixes_32s(const sa_sint_t * RESTRICT T, fast_sint_t i, fast_uint_t f0, libsais_lanes_32s_t prev, libsais_lanes_32s_t * RESTRICT c)
{
    uint64_t greater_or_equal = 0, equal = 0, greater; fast_sint_t j;

    for (j = 0; j < 64 / LIBSAIS_LANES_32S; j += 1)
    {
        libsais_lanes_32s_t c0 = libsais_load_reversed_32s(&T[i - LIBSAIS_LANES_32S * j - (LIBSAIS_LANES_32S - 1)]);
        libsais_lanes_32s_t c1 = libsais_lanes_shift_in_32s(c0, prev);

        greater_or_equal |= libsais_mask_greater_or_equal_32s(c0, c1) << (LIBSAIS_LANES_32S * j);
        equal            |= libsais_mask_equal_32s(c0, c1) << (LIBSAIS_LANES_32S * j);

        c[j] = c0; prev = c0;
    }

    greater = greater_or_equal ^ equal;

    return greater_or_equal ^ (equal & (greater_or_equal + greater + f0));
}

static uint64_t libsais_negative_suffixes_32s(const libsais_lanes_32s_t * RESTRICT c)
{
    uint64_t negative = 0; fast_sint_t j;

    for (j = 0; j < 64 / LIBSAIS_LANES_32S; j += 1) { negative |= libsais_mask_negative_32s(c[j]) << (LIBSAIS_LANES_32S * j); }

    return negative;
}

#endif

static void libsais_gather_lms_suffixes_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, fast_sint_t m, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    if (omp_block_size > 0)
    {
        const fast_sint_t prefetch_distance = 256;

        fast_sint_t i, j = omp_block_start + omp_block_size, c0 = T[omp_block_start + omp_block_size - 1], c1 = -1;

        while (j < n && (c1 = T[j]) == c0) { ++j; }

        fast_uint_t f0 = c0 >= c1, f1 = 0;

#if defined(LIBSAIS_LANES)
        fast_sint_t bound = ((fast_sint_t)n + 1) / 2 + LIBSAIS_LMS_MARGIN;

        for (i = omp_block_start + omp_block_size - 2; i >= omp_block_start + 63 && (((ptrdiff_t)(const void *)&T[i - 63]) & 63) != 0; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i + 1); m -= (f0 & ~f1);
        }

        {
            libsais_lanes_t prev = libsais_lanes_broadcast(c0);

            for (; i >= omp_block_start + 63 && m >= bound; i -= 64)
            {
                libsais_prefetchr(&T[i - prefetch_distance]);

                libsais_lanes_t c[64 / LIBSAIS_LANES]; uint64_t types = libsais_classify_suffixes_8u(T, i, f0, prev, c);

                f1 = (fast_uint_t)(types & 1); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0);
                m = libsais_store_lms_suffixes(SA, m, i, ~types & (types >> 1));

                prev = c[64 / LIBSAIS_LANES - 1]; c0 = T[i - 63]; f0 = (fast_uint_t)(types >> 63);
            }
        }

        for (; i >= omp_block_start; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i + 1); m -= (f0 & ~f1);
        }
#else
        for (i = omp_block_start + omp_block_size - 2, j = omp_block_start + 3; i >= j; i -= 4)
        {
            libsais_prefetchr(&T[i - prefetch_distance]);

            c1 = T[i - 0]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0);
            c0 = T[i - 1]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 0); m -= (f0 & ~f1);
            c1 = T[i - 2]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i - 1); m -= (f1 & ~f0);
            c0 = T[i - 3]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 2); m -= (f0 & ~f1);
        }

        for (j -= 3; i >= j; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i + 1); m -= (f0 & ~f1);
        }
#endif

        SA[m] = (sa_sint_t)(i + 1);
    }
}

static sa_sint_t libsais_count_middle_lms_suffixes(const sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m)
{
    fast_sint_t c = (fast_sint_t)n - m, count = m; while (count > 0) { fast_sint_t half = count >> 1; if (SA[c + half] < (n >> 1)) { c += half + 1; count -= half + 1; } else { count = half; } }

    return (sa_sint_t)(n - c);
}

#if !defined(LIBSAIS_LANES)

static void libsais_gather_lms_suffixes_8u_split(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, fast_sint_t middle_lms_suffix, fast_sint_t middle_m)
{
    const fast_sint_t prefetch_distance = 256;

    fast_sint_t iA = middle_lms_suffix - 2, mA = (fast_sint_t)n - 1 - middle_m, cA0 = T[middle_lms_suffix - 1], cA1 = -1; fast_uint_t fA0 = 1, fA1 = 0;
    fast_sint_t iB = (fast_sint_t)n - 2, mB = (fast_sint_t)n - 1, cB0 = T[n - 1], cB1 = -1; fast_uint_t fB0 = 1, fB1 = 0;

    for (; iA >= 1 && iB >= middle_lms_suffix + 1; iA -= 2, iB -= 2)
    {
        libsais_prefetchr(&T[iA - prefetch_distance]);
        libsais_prefetchr(&T[iB - prefetch_distance]);

        cA1 = T[iA - 0]; fA1 = (fast_uint_t)(cA1 > (cA0 - (fast_sint_t)(fA0))); SA[mA] = (sa_sint_t)(iA + 1); mA -= (fA1 & ~fA0);
        cB1 = T[iB - 0]; fB1 = (fast_uint_t)(cB1 > (cB0 - (fast_sint_t)(fB0))); SA[mB] = (sa_sint_t)(iB + 1); mB -= (fB1 & ~fB0);
        cA0 = T[iA - 1]; fA0 = (fast_uint_t)(cA0 > (cA1 - (fast_sint_t)(fA1))); SA[mA] = (sa_sint_t)(iA - 0); mA -= (fA0 & ~fA1);
        cB0 = T[iB - 1]; fB0 = (fast_uint_t)(cB0 > (cB1 - (fast_sint_t)(fB1))); SA[mB] = (sa_sint_t)(iB - 0); mB -= (fB0 & ~fB1);
    }

    for (; iA >= 0; iA -= 1)
    {
        cA1 = cA0; cA0 = T[iA]; fA1 = fA0; fA0 = (fast_uint_t)(cA0 > (cA1 - (fast_sint_t)(fA1))); SA[mA] = (sa_sint_t)(iA + 1); mA -= (fA0 & ~fA1);
    }

    SA[mA] = (sa_sint_t)(iA + 1);

    for (; iB >= middle_lms_suffix; iB -= 1)
    {
        cB1 = cB0; cB0 = T[iB]; fB1 = fB0; fB0 = (fast_uint_t)(cB0 > (cB1 - (fast_sint_t)(fB1))); SA[mB] = (sa_sint_t)(iB + 1); mB -= (fB0 & ~fB1);
    }

    SA[mB] = (sa_sint_t)(iB + 1);
}

#endif

static void libsais_gather_lms_suffixes_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t middle_lms_suffix, sa_sint_t middle_m, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (n / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : n - omp_block_start;

        if (omp_num_threads == 1)
        {
#if defined(LIBSAIS_LANES)
            (void)(middle_lms_suffix); (void)(middle_m);

            libsais_gather_lms_suffixes_8u(T, SA, n, (fast_sint_t)n - 1, omp_block_start, omp_block_size);
#else
            if (middle_lms_suffix > 0)
            {
                libsais_gather_lms_suffixes_8u_split(T, SA, n, middle_lms_suffix, middle_m);
            }
            else
            {
                libsais_gather_lms_suffixes_8u(T, SA, n, (fast_sint_t)n - 1, omp_block_start, omp_block_size);
            }
#endif
        }
    }
}

static sa_sint_t libsais_gather_lms_suffixes_32s(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t             i   = n - 2;
    sa_sint_t             m   = n - 1;
    fast_uint_t           f0  = 1;
    fast_uint_t           f1  = 0;
    fast_sint_t           c0  = T[n - 1];
    fast_sint_t           c1  = 0;

#if defined(LIBSAIS_LANES_32S)
    fast_sint_t bound = ((fast_sint_t)n + 1) / 2 + LIBSAIS_LMS_MARGIN;

    for (; i >= 63 && (((ptrdiff_t)(const void *)&T[i - 63]) & 63) != 0; i -= 1)
    {
        c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i + 1; m -= (sa_sint_t)(f0 & ~f1);
    }

    {
        libsais_lanes_32s_t prev = libsais_lanes_broadcast_32s(c0);

        for (; i >= 63 && m >= bound; i -= 64)
        {
            fast_sint_t j; for (j = 0; j < 64; j += 64 / (fast_sint_t)sizeof(sa_sint_t)) { libsais_prefetchr(&T[i - prefetch_distance - j]); }

            libsais_lanes_32s_t c[64 / LIBSAIS_LANES_32S]; uint64_t types = libsais_classify_suffixes_32s(T, i, f0, prev, c);

            f1 = (fast_uint_t)(types & 1); SA[m] = i + 1; m -= (sa_sint_t)(f1 & ~f0);
            m = (sa_sint_t)libsais_store_lms_suffixes(SA, m, i, ~types & (types >> 1));

            prev = c[64 / LIBSAIS_LANES_32S - 1]; c0 = T[i - 63]; f0 = (fast_uint_t)(types >> 63);
        }
    }

    for (; i >= 0; i -= 1)
    {
        c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i + 1; m -= (sa_sint_t)(f0 & ~f1);
    }
#else
    for (; i >= 3; i -= 4)
    {
        libsais_prefetchr(&T[i - prefetch_distance]);

        c1 = T[i - 0]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = i + 1; m -= (sa_sint_t)(f1 & ~f0);
        c0 = T[i - 1]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i - 0; m -= (sa_sint_t)(f0 & ~f1);
        c1 = T[i - 2]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = i - 1; m -= (sa_sint_t)(f1 & ~f0);
        c0 = T[i - 3]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i - 2; m -= (sa_sint_t)(f0 & ~f1);
    }

    for (; i >= 0; i -= 1)
    {
        c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i + 1; m -= (sa_sint_t)(f0 & ~f1);
    }
#endif

    return n - 1 - m;
}

static sa_sint_t libsais_gather_compacted_lms_suffixes_32s(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t             i   = n - 2;
    sa_sint_t             m   = n - 1;
    fast_uint_t           f0  = 1;
    fast_uint_t           f1  = 0;
    fast_sint_t           c0  = T[n - 1];
    fast_sint_t           c1  = 0;

#if defined(LIBSAIS_LANES_32S)
    fast_sint_t bound = ((fast_sint_t)n + 1) / 2 + LIBSAIS_LMS_MARGIN;

    for (; i >= 63 && (((ptrdiff_t)(const void *)&T[i - 63]) & 63) != 0; i -= 1)
    {
        c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i + 1; m -= (sa_sint_t)(f0 & ~f1 & (c1 >= 0));
    }

    {
        libsais_lanes_32s_t prev = libsais_lanes_broadcast_32s(c0);

        for (; i >= 63 && m >= bound; i -= 64)
        {
            fast_sint_t j; for (j = 0; j < 64; j += 64 / (fast_sint_t)sizeof(sa_sint_t)) { libsais_prefetchr(&T[i - prefetch_distance - j]); }

            libsais_lanes_32s_t c[64 / LIBSAIS_LANES_32S]; uint64_t types = libsais_classify_suffixes_32s(T, i, f0, prev, c);

            f1 = (fast_uint_t)(types & 1); SA[m] = i + 1; m -= (sa_sint_t)(f1 & ~f0 & (c0 >= 0));
            m = (sa_sint_t)libsais_store_lms_suffixes(SA, m, i, ~types & (types >> 1) & ~libsais_negative_suffixes_32s(c));

            prev = c[64 / LIBSAIS_LANES_32S - 1]; c0 = T[i - 63]; f0 = (fast_uint_t)(types >> 63);
        }
    }

    for (; i >= 0; i -= 1)
    {
        c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i + 1; m -= (sa_sint_t)(f0 & ~f1 & (c1 >= 0));
    }
#else
    for (; i >= 3; i -= 4)
    {
        libsais_prefetchr(&T[i - prefetch_distance]);

        c1 = T[i - 0]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = i + 1; m -= (sa_sint_t)(f1 & ~f0 & (c0 >= 0));
        c0 = T[i - 1]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i - 0; m -= (sa_sint_t)(f0 & ~f1 & (c1 >= 0));
        c1 = T[i - 2]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = i - 1; m -= (sa_sint_t)(f1 & ~f0 & (c0 >= 0));
        c0 = T[i - 3]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i - 2; m -= (sa_sint_t)(f0 & ~f1 & (c1 >= 0));
    }

    for (; i >= 0; i -= 1)
    {
        c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = i + 1; m -= (sa_sint_t)(f0 & ~f1 & (c1 >= 0));
    }
#endif

    return n - 1 - m;
}


static void libsais_count_lms_suffixes_32s_2k(const sa_sint_t * RESTRICT T, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    memset(buckets, 0, 2 * (size_t)k * sizeof(sa_sint_t));

    if (omp_block_size > 0)
    {
        const fast_sint_t prefetch_distance = 64;

        fast_sint_t m = omp_block_start + omp_block_size - 1;
        fast_sint_t i, j = m + 1, c0 = T[m], c1 = -1;

        while (j < n && (c1 = T[j]) == c0) { ++j; }

        fast_uint_t f0 = c0 >= c1, f1 = 0;

        for (i = m - 1, j = omp_block_start + prefetch_distance + 3; i >= j; i -= 4)
        {
            libsais_prefetchr(&T[i - 2 * prefetch_distance]);

            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 0], 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 1], 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 2], 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 3], 0)]);

            c1 = T[i - 0]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0)));
            buckets[BUCKETS_INDEX2((fast_uint_t)c0, (f1 & ~f0))]++;

            c0 = T[i - 1]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1)));
            buckets[BUCKETS_INDEX2((fast_uint_t)c1, (f0 & ~f1))]++;

            c1 = T[i - 2]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0)));
            buckets[BUCKETS_INDEX2((fast_uint_t)c0, (f1 & ~f0))]++;

            c0 = T[i - 3]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1)));
            buckets[BUCKETS_INDEX2((fast_uint_t)c1, (f0 & ~f1))]++;
        }

        for (j -= prefetch_distance + 3; i >= j; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1)));
            buckets[BUCKETS_INDEX2((fast_uint_t)c1, (f0 & ~f1))]++;
        }

        c1 = (i >= 0) ? T[i] : -1; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0)));
        buckets[BUCKETS_INDEX2((fast_uint_t)c0, (f1 & ~f0))]++;
    }
}


static sa_sint_t libsais_count_and_gather_lms_suffixes_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t * RESTRICT buckets, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    memset(buckets, 0, (size_t)4 * ALPHABET_SIZE * sizeof(sa_sint_t));

    fast_sint_t m = omp_block_start + omp_block_size - 1;

    if (omp_block_size > 0)
    {
        const fast_sint_t prefetch_distance = 256;

        fast_sint_t i, j = m + 1, c0 = T[m], c1 = -1;

        while (j < n && (c1 = T[j]) == c0) { ++j; }

        fast_uint_t f0 = c0 >= c1, f1 = 0;

#if defined(LIBSAIS_LANES)
        sa_sint_t histograms[LIBSAIS_LMS_HISTOGRAMS]; memset(histograms, 0, sizeof(histograms));

        fast_sint_t bound = omp_block_start + (omp_block_size + 1) / 2 + LIBSAIS_LMS_MARGIN;

        for (i = m - 1; i >= omp_block_start + 63 && (((ptrdiff_t)(const void *)&T[i - 63]) & 63) != 0; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i + 1); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]++;
        }

        {
            libsais_lanes_t prev = libsais_lanes_broadcast(c0); libsais_index_t index0[64], index1[64]; libsais_index_t * RESTRICT pending = index0; libsais_index_t * RESTRICT current = index1; fast_sint_t blocks = 0;

            for (; i >= omp_block_start + 63 && m >= bound; i -= 64, blocks += 1)
            {
                libsais_prefetchr(&T[i - prefetch_distance]);

                libsais_lanes_t c[64 / LIBSAIS_LANES]; uint64_t types = libsais_classify_suffixes_8u(T, i, f0, prev, c); libsais_index_t * RESTRICT counted = pending;

                f1 = (fast_uint_t)(types & 1); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0);
                buckets[BUCKETS_INDEX4((fast_uint_t)c0, f0 + f0 + f1)]++;

                libsais_index_buckets_8u(c, types, current);

                if (blocks > 0) { libsais_count_indexed_suffixes_8u(pending, histograms); }

                m = libsais_store_lms_suffixes(SA, m, i, ~types & (types >> 1));

                prev = c[64 / LIBSAIS_LANES - 1]; c0 = T[i - 63]; f0 = (fast_uint_t)(types >> 63); pending = current; current = counted;
            }

            if (blocks > 0) { libsais_count_indexed_suffixes_8u(pending, histograms); }
        }

        for (; i >= omp_block_start; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i + 1); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]++;
        }

        libsais_merge_lms_histograms(buckets, histograms);
#else
        for (i = m - 1, j = omp_block_start + 3; i >= j; i -= 4)
        {
            libsais_prefetchr(&T[i - prefetch_distance]);

            c1 = T[i - 0]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0);
            buckets[BUCKETS_INDEX4((fast_uint_t)c0, f0 + f0 + f1)]++;

            c0 = T[i - 1]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 0); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]++;

            c1 = T[i - 2]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i - 1); m -= (f1 & ~f0);
            buckets[BUCKETS_INDEX4((fast_uint_t)c0, f0 + f0 + f1)]++;

            c0 = T[i - 3]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 2); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]++;
        }

        for (j -= 3; i >= j; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i + 1); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]++;
        }
#endif

        c1 = (i >= 0) ? T[i] : -1; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0);
        buckets[BUCKETS_INDEX4((fast_uint_t)c0, f0 + f0 + f1)]++;
    }

    return (sa_sint_t)(omp_block_start + omp_block_size - 1 - m);
}

static sa_sint_t libsais_count_and_gather_lms_suffixes_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t * RESTRICT buckets, sa_sint_t * threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (*threads <= 1 || n < 65536 || thread_state == NULL)
    {
        *threads = 1;
        return libsais_count_and_gather_lms_suffixes_8u(T, SA, n, buckets, 0, n);
    }

    const fast_sint_t omp_num_threads = *threads;
    const fast_sint_t omp_block_stride = (n / omp_num_threads) & (-16);
    if (omp_block_stride <= 0)
    {
        *threads = 1;
        return libsais_count_and_gather_lms_suffixes_8u(T, SA, n, buckets, 0, n);
    }

    std::vector<std::thread> workers;
    workers.reserve((size_t)omp_num_threads);
    try
    {
        for (fast_sint_t t = 0; t < omp_num_threads; ++t)
        {
            const fast_sint_t omp_block_start = t * omp_block_stride;
            const fast_sint_t omp_block_size = t < omp_num_threads - 1 ? omp_block_stride : n - omp_block_start;
            workers.emplace_back([=]() {
                thread_state[t].state.position = omp_block_start + omp_block_size;
                thread_state[t].state.m = libsais_count_and_gather_lms_suffixes_8u(T, SA, n, thread_state[t].state.buckets, omp_block_start, omp_block_size);
            });
        }
    }
    catch (...)
    {
        for (auto &worker : workers) if (worker.joinable()) worker.join();
        throw;
    }
    for (auto &worker : workers) worker.join();

    memset(buckets, 0, (size_t)4 * ALPHABET_SIZE * sizeof(sa_sint_t));

    sa_sint_t m = 0;
    for (fast_sint_t t = omp_num_threads - 1; t >= 0; --t)
    {
        m += (sa_sint_t)thread_state[t].state.m;

        if (t != omp_num_threads - 1 && thread_state[t].state.m > 0)
        {
            memcpy(&SA[n - m], &SA[thread_state[t].state.position - thread_state[t].state.m], (size_t)thread_state[t].state.m * sizeof(sa_sint_t));
        }

        sa_sint_t * RESTRICT temp_bucket = thread_state[t].state.buckets;
        for (fast_sint_t s = 0; s < 4 * ALPHABET_SIZE; s += 1)
        {
            const sa_sint_t A = buckets[s], B = temp_bucket[s];
            buckets[s] = A + B;
            temp_bucket[s] = A;
        }
    }

    *threads = (sa_sint_t)omp_num_threads;
    return m;
}

static sa_sint_t libsais_count_and_gather_lms_suffixes_32s_4k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    memset(buckets, 0, 4 * (size_t)k * sizeof(sa_sint_t));

    fast_sint_t m = omp_block_start + omp_block_size - 1;

    if (omp_block_size > 0)
    {
        const fast_sint_t prefetch_distance = 64;

        fast_sint_t i, j = m + 1, c0 = T[m], c1 = -1;

        while (j < n && (c1 = T[j]) == c0) { ++j; }

        fast_uint_t f0 = c0 >= c1, f1 = 0;

        for (i = m - 1, j = omp_block_start + prefetch_distance + 3; i >= j; i -= 4)
        {
            libsais_prefetchr(&T[i - 2 * prefetch_distance]);

            libsais_prefetchw(&buckets[BUCKETS_INDEX4(T[i - prefetch_distance - 0], 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX4(T[i - prefetch_distance - 1], 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX4(T[i - prefetch_distance - 2], 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX4(T[i - prefetch_distance - 3], 0)]);

            c1 = T[i - 0]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0);
            buckets[BUCKETS_INDEX4((fast_uint_t)c0, f0 + f0 + f1)]++;

            c0 = T[i - 1]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 0); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]++;

            c1 = T[i - 2]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i - 1); m -= (f1 & ~f0);
            buckets[BUCKETS_INDEX4((fast_uint_t)c0, f0 + f0 + f1)]++;

            c0 = T[i - 3]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 2); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]++;
        }

        for (j -= prefetch_distance + 3; i >= j; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i + 1); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]++;
        }

        c1 = (i >= 0) ? T[i] : -1; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0);
        buckets[BUCKETS_INDEX4((fast_uint_t)c0, f0 + f0 + f1)]++;
    }

    return (sa_sint_t)(omp_block_start + omp_block_size - 1 - m);
}

static sa_sint_t libsais_count_and_gather_lms_suffixes_32s_2k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    memset(buckets, 0, 2 * (size_t)k * sizeof(sa_sint_t));

    fast_sint_t m = omp_block_start + omp_block_size - 1;

    if (omp_block_size > 0)
    {
        const fast_sint_t prefetch_distance = 64;

        fast_sint_t i, j = m + 1, c0 = T[m], c1 = -1;

        while (j < n && (c1 = T[j]) == c0) { ++j; }

        fast_uint_t f0 = c0 >= c1, f1 = 0;

        for (i = m - 1, j = omp_block_start + prefetch_distance + 3; i >= j; i -= 4)
        {
            libsais_prefetchr(&T[i - 2 * prefetch_distance]);

            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 0], 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 1], 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 2], 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 3], 0)]);

            c1 = T[i - 0]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0);
            buckets[BUCKETS_INDEX2((fast_uint_t)c0, (f1 & ~f0))]++;

            c0 = T[i - 1]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 0); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX2((fast_uint_t)c1, (f0 & ~f1))]++;

            c1 = T[i - 2]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i - 1); m -= (f1 & ~f0);
            buckets[BUCKETS_INDEX2((fast_uint_t)c0, (f1 & ~f0))]++;

            c0 = T[i - 3]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 2); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX2((fast_uint_t)c1, (f0 & ~f1))]++;
        }

        for (j -= prefetch_distance + 3; i >= j; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i + 1); m -= (f0 & ~f1);
            buckets[BUCKETS_INDEX2((fast_uint_t)c1, (f0 & ~f1))]++;
        }

        c1 = (i >= 0) ? T[i] : -1; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0);
        buckets[BUCKETS_INDEX2((fast_uint_t)c0, (f1 & ~f0))]++;
    }

    return (sa_sint_t)(omp_block_start + omp_block_size - 1 - m);
}

static sa_sint_t libsais_count_and_gather_compacted_lms_suffixes_32s_2k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    memset(buckets, 0, 2 * (size_t)k * sizeof(sa_sint_t));

    fast_sint_t m = omp_block_start + omp_block_size - 1;

    if (omp_block_size > 0)
    {
        const fast_sint_t prefetch_distance = 64;

        fast_sint_t i, j = m + 1, c0 = T[m], c1 = -1;

        while (j < n && (c1 = T[j]) == c0) { ++j; }

        fast_uint_t f0 = c0 >= c1, f1 = 0;

        for (i = m - 1, j = omp_block_start + prefetch_distance + 3; i >= j; i -= 4)
        {
            libsais_prefetchr(&T[i - 2 * prefetch_distance]);

            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 0] & SAINT_MAX, 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 1] & SAINT_MAX, 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 2] & SAINT_MAX, 0)]);
            libsais_prefetchw(&buckets[BUCKETS_INDEX2(T[i - prefetch_distance - 3] & SAINT_MAX, 0)]);

            c1 = T[i - 0]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0 & (c0 >= 0));
            c0 &= SAINT_MAX; buckets[BUCKETS_INDEX2((fast_uint_t)c0, (f1 & ~f0))]++;

            c0 = T[i - 1]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 0); m -= (f0 & ~f1 & (c1 >= 0));
            c1 &= SAINT_MAX; buckets[BUCKETS_INDEX2((fast_uint_t)c1, (f0 & ~f1))]++;

            c1 = T[i - 2]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i - 1); m -= (f1 & ~f0 & (c0 >= 0));
            c0 &= SAINT_MAX; buckets[BUCKETS_INDEX2((fast_uint_t)c0, (f1 & ~f0))]++;

            c0 = T[i - 3]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i - 2); m -= (f0 & ~f1 & (c1 >= 0));
            c1 &= SAINT_MAX; buckets[BUCKETS_INDEX2((fast_uint_t)c1, (f0 & ~f1))]++;
        }

        for (j -= prefetch_distance + 3; i >= j; i -= 1)
        {
            c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); SA[m] = (sa_sint_t)(i + 1); m -= (f0 & ~f1 & (c1 >= 0));
            c1 &= SAINT_MAX; buckets[BUCKETS_INDEX2((fast_uint_t)c1, (f0 & ~f1))]++;
        }

        c1 = (i >= 0) ? T[i] : -1; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); SA[m] = (sa_sint_t)(i + 1); m -= (f1 & ~f0 & (c0 >= 0));
        c0 &= SAINT_MAX; buckets[BUCKETS_INDEX2((fast_uint_t)c0, (f1 & ~f0))]++;
    }

    return (sa_sint_t)(omp_block_start + omp_block_size - 1 - m);
}


static sa_sint_t libsais_count_and_gather_lms_suffixes_32s_4k_nofs_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads)
{
    sa_sint_t m = 0;

    {
        UNUSED(threads);

        fast_sint_t omp_num_threads   = 1;
        if (omp_num_threads == 1)
        {
            m = libsais_count_and_gather_lms_suffixes_32s_4k(T, SA, n, k, buckets, 0, n);
        }
    }

    return m;
}

static sa_sint_t libsais_count_and_gather_lms_suffixes_32s_2k_nofs_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads)
{
    sa_sint_t m = 0;

    {
        UNUSED(threads);

        fast_sint_t omp_num_threads   = 1;
        if (omp_num_threads == 1)
        {
            m = libsais_count_and_gather_lms_suffixes_32s_2k(T, SA, n, k, buckets, 0, n);
        }
    }

    return m;
}

static sa_sint_t libsais_count_and_gather_compacted_lms_suffixes_32s_2k_nofs_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads)
{
    sa_sint_t m = 0;

    {
        UNUSED(threads);

        fast_sint_t omp_num_threads   = 1;
        if (omp_num_threads == 1)
        {
            m = libsais_count_and_gather_compacted_lms_suffixes_32s_2k(T, SA, n, k, buckets, 0, n);
        }
    }

    return m;
}

static sa_sint_t libsais_count_and_gather_lms_suffixes_32s_4k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t local_buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t m;

    UNUSED(local_buckets); UNUSED(thread_state);
    {
        m = libsais_count_and_gather_lms_suffixes_32s_4k_nofs_omp(T, SA, n, k, buckets, threads);
    }

    return m;
}

static sa_sint_t libsais_count_and_gather_lms_suffixes_32s_2k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t local_buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t m;

    UNUSED(local_buckets); UNUSED(thread_state);
    {
        m = libsais_count_and_gather_lms_suffixes_32s_2k_nofs_omp(T, SA, n, k, buckets, threads);
    }

    return m;
}

static void libsais_count_and_gather_compacted_lms_suffixes_32s_2k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t local_buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    UNUSED(local_buckets); UNUSED(thread_state);
    {
        libsais_count_and_gather_compacted_lms_suffixes_32s_2k_nofs_omp(T, SA, n, k, buckets, threads);
    }
}

static void libsais_count_lms_suffixes_32s_2k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t local_buckets, sa_sint_t threads)
{
    UNUSED(SA); UNUSED(local_buckets); UNUSED(threads);
    {
        libsais_count_lms_suffixes_32s_2k(T, n, k, buckets, 0, n);
    }
}

static void libsais_count_suffixes_32s(const sa_sint_t * RESTRICT T, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets)
{
    const fast_sint_t prefetch_distance = 64;

    memset(buckets, 0, (size_t)k * sizeof(sa_sint_t));

    fast_sint_t i, j;
    for (i = 0, j = (fast_sint_t)n - 7; i < j; i += 8)
    {
        libsais_prefetchr(&T[i + prefetch_distance]);

        buckets[T[i + 0]]++;
        buckets[T[i + 1]]++;
        buckets[T[i + 2]]++;
        buckets[T[i + 3]]++;
        buckets[T[i + 4]]++;
        buckets[T[i + 5]]++;
        buckets[T[i + 6]]++;
        buckets[T[i + 7]]++;
    }

    for (j += 7; i < j; i += 1)
    {
        buckets[T[i]]++;
    }
}

static sa_sint_t libsais_initialize_buckets_start_and_end_8u(sa_sint_t * RESTRICT buckets, sa_sint_t * RESTRICT freq)
{
    sa_sint_t * RESTRICT bucket_start = &buckets[6 * ALPHABET_SIZE];
    sa_sint_t * RESTRICT bucket_end   = &buckets[7 * ALPHABET_SIZE];

    fast_sint_t k = -1;

    if (freq != NULL)
    {
        fast_sint_t i, j; sa_sint_t sum = 0;
        for (i = BUCKETS_INDEX4(0, 0), j = 0; i <= BUCKETS_INDEX4(ALPHABET_SIZE - 1, 0); i += BUCKETS_INDEX4(1, 0), j += 1)
        {
            sa_sint_t total = buckets[i + BUCKETS_INDEX4(0, 0)] + buckets[i + BUCKETS_INDEX4(0, 1)] + buckets[i + BUCKETS_INDEX4(0, 2)] + buckets[i + BUCKETS_INDEX4(0, 3)];

            bucket_start[j] = sum; sum += total; bucket_end[j] = sum; k = total > 0 ? j : k; freq[j] = total;
        }
    }
    else
    {
        fast_sint_t i, j; sa_sint_t sum = 0;
        for (i = BUCKETS_INDEX4(0, 0), j = 0; i <= BUCKETS_INDEX4(ALPHABET_SIZE - 1, 0); i += BUCKETS_INDEX4(1, 0), j += 1)
        {
            sa_sint_t total = buckets[i + BUCKETS_INDEX4(0, 0)] + buckets[i + BUCKETS_INDEX4(0, 1)] + buckets[i + BUCKETS_INDEX4(0, 2)] + buckets[i + BUCKETS_INDEX4(0, 3)];

            bucket_start[j] = sum; sum += total; bucket_end[j] = sum; k = total > 0 ? j : k;
        }
    }

    return (sa_sint_t)(k + 1);
}

static void libsais_initialize_buckets_start_and_end_32s_6k(sa_sint_t k, sa_sint_t * RESTRICT buckets)
{
    sa_sint_t * RESTRICT bucket_start = &buckets[4 * (fast_sint_t)k];
    sa_sint_t * RESTRICT bucket_end   = &buckets[5 * (fast_sint_t)k];

    fast_sint_t i, j; sa_sint_t sum = 0;
    for (i = BUCKETS_INDEX4(0, 0), j = 0; i <= BUCKETS_INDEX4((fast_sint_t)k - 1, 0); i += BUCKETS_INDEX4(1, 0), j += 1)
    {
        bucket_start[j] = sum;
        sum += buckets[i + BUCKETS_INDEX4(0, 0)] + buckets[i + BUCKETS_INDEX4(0, 1)] + buckets[i + BUCKETS_INDEX4(0, 2)] + buckets[i + BUCKETS_INDEX4(0, 3)];
        bucket_end[j] = sum;
    }
}

static void libsais_initialize_buckets_start_and_end_32s_4k(sa_sint_t k, sa_sint_t * RESTRICT buckets)
{
    sa_sint_t * RESTRICT bucket_start = &buckets[2 * (fast_sint_t)k];
    sa_sint_t * RESTRICT bucket_end   = &buckets[3 * (fast_sint_t)k];

    fast_sint_t i, j; sa_sint_t sum = 0;
    for (i = BUCKETS_INDEX2(0, 0), j = 0; i <= BUCKETS_INDEX2((fast_sint_t)k - 1, 0); i += BUCKETS_INDEX2(1, 0), j += 1)
    { 
        bucket_start[j] = sum;
        sum += buckets[i + BUCKETS_INDEX2(0, 0)] + buckets[i + BUCKETS_INDEX2(0, 1)];
        bucket_end[j] = sum;
    }
}

static void libsais_initialize_buckets_end_32s_2k(sa_sint_t k, sa_sint_t * RESTRICT buckets)
{
    fast_sint_t i; sa_sint_t sum0 = 0;
    for (i = BUCKETS_INDEX2(0, 0); i <= BUCKETS_INDEX2((fast_sint_t)k - 1, 0); i += BUCKETS_INDEX2(1, 0))
    { 
        sum0 += buckets[i + BUCKETS_INDEX2(0, 0)] + buckets[i + BUCKETS_INDEX2(0, 1)]; buckets[i + BUCKETS_INDEX2(0, 0)] = sum0;
    }
}

static void libsais_initialize_buckets_start_and_end_32s_2k(sa_sint_t k, sa_sint_t * RESTRICT buckets)
{
    fast_sint_t i, j;
    for (i = BUCKETS_INDEX2(0, 0), j = 0; i <= BUCKETS_INDEX2((fast_sint_t)k - 1, 0); i += BUCKETS_INDEX2(1, 0), j += 1)
    {
        buckets[j] = buckets[i];
    }

    buckets[k] = 0; memcpy(&buckets[k + 1], buckets, ((size_t)k - 1) * sizeof(sa_sint_t));
}

static void libsais_initialize_buckets_start_32s_1k(sa_sint_t k, sa_sint_t * RESTRICT buckets)
{
    fast_sint_t i; sa_sint_t sum = 0;
    for (i = 0; i <= (fast_sint_t)k - 1; i += 1) { sa_sint_t tmp = buckets[i]; buckets[i] = sum; sum += tmp; }
}

static void libsais_initialize_buckets_end_32s_1k(sa_sint_t k, sa_sint_t * RESTRICT buckets)
{
    fast_sint_t i; sa_sint_t sum = 0;
    for (i = 0; i <= (fast_sint_t)k - 1; i += 1) { sum += buckets[i]; buckets[i] = sum; }
}

static sa_sint_t libsais_initialize_buckets_for_lms_suffixes_radix_sort_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix)
{
    {
        fast_uint_t     f0 = 0;
        fast_uint_t     f1 = 0;
        fast_sint_t     c0 = T[first_lms_suffix];
        fast_sint_t     c1 = 0;

        for (; --first_lms_suffix >= 0; )
        {
            c1 = c0; c0 = T[first_lms_suffix]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1)));
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]--;
        }

        buckets[BUCKETS_INDEX4((fast_uint_t)c0, f0 + f0)]--;
    }

    {
        sa_sint_t * RESTRICT temp_bucket = &buckets[4 * ALPHABET_SIZE];

        fast_sint_t i, j; sa_sint_t sum = 0;
        for (i = BUCKETS_INDEX4(0, 0), j = BUCKETS_INDEX2(0, 0); i <= BUCKETS_INDEX4(ALPHABET_SIZE - 1, 0); i += BUCKETS_INDEX4(1, 0), j += BUCKETS_INDEX2(1, 0))
        { 
            temp_bucket[j + BUCKETS_INDEX2(0, 1)] = sum; sum += buckets[i + BUCKETS_INDEX4(0, 1)] + buckets[i + BUCKETS_INDEX4(0, 3)]; temp_bucket[j] = sum;
        }

        return sum;
    }
}

static void libsais_initialize_buckets_for_lms_suffixes_radix_sort_32s_2k(const sa_sint_t * RESTRICT T, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix)
{
    buckets[BUCKETS_INDEX2(T[first_lms_suffix], 0)]++;
    buckets[BUCKETS_INDEX2(T[first_lms_suffix], 1)]--;

    fast_sint_t i; sa_sint_t sum0 = 0, sum1 = 0;
    for (i = BUCKETS_INDEX2(0, 0); i <= BUCKETS_INDEX2((fast_sint_t)k - 1, 0); i += BUCKETS_INDEX2(1, 0))
    { 
        sum0 += buckets[i + BUCKETS_INDEX2(0, 0)] + buckets[i + BUCKETS_INDEX2(0, 1)];
        sum1 += buckets[i + BUCKETS_INDEX2(0, 1)];
        
        buckets[i + BUCKETS_INDEX2(0, 0)] = sum0;
        buckets[i + BUCKETS_INDEX2(0, 1)] = sum1;
    }
}

static sa_sint_t libsais_initialize_buckets_for_lms_suffixes_radix_sort_32s_6k(const sa_sint_t * RESTRICT T, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix)
{
    {
        fast_uint_t     f0 = 0;
        fast_uint_t     f1 = 0;
        fast_sint_t     c0 = T[first_lms_suffix];
        fast_sint_t     c1 = 0;

        for (; --first_lms_suffix >= 0; )
        {
            c1 = c0; c0 = T[first_lms_suffix]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1)));
            buckets[BUCKETS_INDEX4((fast_uint_t)c1, f1 + f1 + f0)]--;
        }

        buckets[BUCKETS_INDEX4((fast_uint_t)c0, f0 + f0)]--;
    }

    {
        sa_sint_t * RESTRICT temp_bucket = &buckets[4 * (fast_sint_t)k];

        fast_sint_t i, j; sa_sint_t sum = 0;
        for (i = BUCKETS_INDEX4(0, 0), j = 0; i <= BUCKETS_INDEX4((fast_sint_t)k - 1, 0); i += BUCKETS_INDEX4(1, 0), j += 1)
        { 
            sum += buckets[i + BUCKETS_INDEX4(0, 1)] + buckets[i + BUCKETS_INDEX4(0, 3)]; temp_bucket[j] = sum;
        }

        return sum;
    }
}

static void libsais_initialize_buckets_for_radix_and_partial_sorting_32s_4k(const sa_sint_t * RESTRICT T, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix)
{
    sa_sint_t * RESTRICT bucket_start = &buckets[2 * (fast_sint_t)k];
    sa_sint_t * RESTRICT bucket_end   = &buckets[3 * (fast_sint_t)k];

    buckets[BUCKETS_INDEX2(T[first_lms_suffix], 0)]++;
    buckets[BUCKETS_INDEX2(T[first_lms_suffix], 1)]--;

    fast_sint_t i, j; sa_sint_t sum0 = 0, sum1 = 0;
    for (i = BUCKETS_INDEX2(0, 0), j = 0; i <= BUCKETS_INDEX2((fast_sint_t)k - 1, 0); i += BUCKETS_INDEX2(1, 0), j += 1)
    { 
        bucket_start[j] = sum1;

        sum0 += buckets[i + BUCKETS_INDEX2(0, 1)];
        sum1 += buckets[i + BUCKETS_INDEX2(0, 0)] + buckets[i + BUCKETS_INDEX2(0, 1)];
        buckets[i + BUCKETS_INDEX2(0, 1)] = sum0;

        bucket_end[j] = sum1;
    }
}

static void libsais_radix_sort_lms_suffixes_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + prefetch_distance + 3; i >= j; i -= 4)
    {
        libsais_prefetchr(&SA[i - 2 * prefetch_distance]);

        libsais_prefetchr(&T[SA[i - prefetch_distance - 0]]);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 1]]);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 2]]);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 3]]);

        sa_sint_t p0 = SA[i - 0]; SA[--induction_bucket[BUCKETS_INDEX2(T[p0], 0)]] = p0;
        sa_sint_t p1 = SA[i - 1]; SA[--induction_bucket[BUCKETS_INDEX2(T[p1], 0)]] = p1;
        sa_sint_t p2 = SA[i - 2]; SA[--induction_bucket[BUCKETS_INDEX2(T[p2], 0)]] = p2;
        sa_sint_t p3 = SA[i - 3]; SA[--induction_bucket[BUCKETS_INDEX2(T[p3], 0)]] = p3;
    }

    for (j -= prefetch_distance + 3; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; SA[--induction_bucket[BUCKETS_INDEX2(T[p], 0)]] = p;
    }
}

static void libsais_radix_sort_lms_suffixes_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t flags, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (flags & LIBSAIS_FLAGS_GSA) { buckets[4 * ALPHABET_SIZE]--; }

    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_num_threads   = 1;
        if (omp_num_threads == 1)
        {
            libsais_radix_sort_lms_suffixes_8u(T, SA, &buckets[4 * ALPHABET_SIZE], (fast_sint_t)n - (fast_sint_t)m + 1, (fast_sint_t)m - 1);
        }
    }
}

static void libsais_radix_sort_lms_suffixes_32s_6k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + 2 * prefetch_distance + 3; i >= j; i -= 4)
    {
        libsais_prefetchr(&SA[i - 3 * prefetch_distance]);
        
        libsais_prefetchr(&T[SA[i - 2 * prefetch_distance - 0]]);
        libsais_prefetchr(&T[SA[i - 2 * prefetch_distance - 1]]);
        libsais_prefetchr(&T[SA[i - 2 * prefetch_distance - 2]]);
        libsais_prefetchr(&T[SA[i - 2 * prefetch_distance - 3]]);

        libsais_prefetchw(&induction_bucket[T[SA[i - prefetch_distance - 0]]]);
        libsais_prefetchw(&induction_bucket[T[SA[i - prefetch_distance - 1]]]);
        libsais_prefetchw(&induction_bucket[T[SA[i - prefetch_distance - 2]]]);
        libsais_prefetchw(&induction_bucket[T[SA[i - prefetch_distance - 3]]]);

        sa_sint_t p0 = SA[i - 0]; SA[--induction_bucket[T[p0]]] = p0;
        sa_sint_t p1 = SA[i - 1]; SA[--induction_bucket[T[p1]]] = p1;
        sa_sint_t p2 = SA[i - 2]; SA[--induction_bucket[T[p2]]] = p2;
        sa_sint_t p3 = SA[i - 3]; SA[--induction_bucket[T[p3]]] = p3;
    }

    for (j -= 2 * prefetch_distance + 3; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; SA[--induction_bucket[T[p]]] = p;
    }
}

static void libsais_radix_sort_lms_suffixes_32s_2k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + 2 * prefetch_distance + 3; i >= j; i -= 4)
    {
        libsais_prefetchr(&SA[i - 3 * prefetch_distance]);
        
        libsais_prefetchr(&T[SA[i - 2 * prefetch_distance - 0]]);
        libsais_prefetchr(&T[SA[i - 2 * prefetch_distance - 1]]);
        libsais_prefetchr(&T[SA[i - 2 * prefetch_distance - 2]]);
        libsais_prefetchr(&T[SA[i - 2 * prefetch_distance - 3]]);

        libsais_prefetchw(&induction_bucket[BUCKETS_INDEX2(T[SA[i - prefetch_distance - 0]], 0)]);
        libsais_prefetchw(&induction_bucket[BUCKETS_INDEX2(T[SA[i - prefetch_distance - 1]], 0)]);
        libsais_prefetchw(&induction_bucket[BUCKETS_INDEX2(T[SA[i - prefetch_distance - 2]], 0)]);
        libsais_prefetchw(&induction_bucket[BUCKETS_INDEX2(T[SA[i - prefetch_distance - 3]], 0)]);

        sa_sint_t p0 = SA[i - 0]; SA[--induction_bucket[BUCKETS_INDEX2(T[p0], 0)]] = p0;
        sa_sint_t p1 = SA[i - 1]; SA[--induction_bucket[BUCKETS_INDEX2(T[p1], 0)]] = p1;
        sa_sint_t p2 = SA[i - 2]; SA[--induction_bucket[BUCKETS_INDEX2(T[p2], 0)]] = p2;
        sa_sint_t p3 = SA[i - 3]; SA[--induction_bucket[BUCKETS_INDEX2(T[p3], 0)]] = p3;
    }

    for (j -= 2 * prefetch_distance + 3; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; SA[--induction_bucket[BUCKETS_INDEX2(T[p], 0)]] = p;
    }
}


static void libsais_radix_sort_lms_suffixes_32s_6k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (threads == 1 || m < 65536)
    {
        libsais_radix_sort_lms_suffixes_32s_6k(T, SA, induction_bucket, (fast_sint_t)n - (fast_sint_t)m + 1, (fast_sint_t)m - 1);
    }
    UNUSED(thread_state);
}

static void libsais_radix_sort_lms_suffixes_32s_2k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (threads == 1 || m < 65536)
    {
        libsais_radix_sort_lms_suffixes_32s_2k(T, SA, induction_bucket, (fast_sint_t)n - (fast_sint_t)m + 1, (fast_sint_t)m - 1);
    }
    UNUSED(thread_state);
}

static sa_sint_t libsais_radix_sort_lms_suffixes_32s_1k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t * RESTRICT buckets)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t             i = n - 2;
    sa_sint_t             m = 0;
    fast_uint_t           f0 = 1;
    fast_uint_t           f1 = 0;
    fast_sint_t           c0 = T[n - 1];
    fast_sint_t           c1 = 0;
    fast_sint_t           c2 = 0;

#if defined(LIBSAIS_LANES_32S)
    for (; i >= prefetch_distance + 63 && (((ptrdiff_t)(const void *)&T[i - 63]) & 63) != 0; i -= 1)
    {
        c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1)));
        if (f0 & ~f1) { SA[--buckets[c2 = c1]] = i + 1; m++; }
    }

    {
        libsais_lanes_32s_t prev = libsais_lanes_broadcast_32s(c0); sa_sint_t suffixes[64];

        for (; i >= prefetch_distance + 63; i -= 64)
        {
            fast_sint_t b; for (b = 0; b < 64; b += 64 / (fast_sint_t)sizeof(sa_sint_t)) { libsais_prefetchr(&T[i - 2 * prefetch_distance - b]); }

            libsais_lanes_32s_t c[64 / LIBSAIS_LANES_32S]; uint64_t types = libsais_classify_suffixes_32s(T, i, f0, prev, c); fast_sint_t s = 63;

            f1 = (fast_uint_t)(types & 1);
            if (f1 & ~f0) { SA[--buckets[c2 = c0]] = i + 1; m++; }

            for (b = 0; b < 64; b += 1) { libsais_prefetchw(&buckets[T[i - prefetch_distance - b]]); }

            for (b = libsais_store_lms_suffixes(suffixes, s, i, ~types & (types >> 1)); s > b; s -= 1)
            {
                sa_sint_t p = suffixes[s]; SA[--buckets[c2 = T[p]]] = p; m++;
            }

            prev = c[64 / LIBSAIS_LANES_32S - 1]; c0 = T[i - 63]; f0 = (fast_uint_t)(types >> 63);
        }
    }

    for (; i >= 0; i -= 1)
    {
        c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1)));
        if (f0 & ~f1) { SA[--buckets[c2 = c1]] = i + 1; m++; }
    }
#else
    for (; i >= prefetch_distance + 3; i -= 4)
    {
        libsais_prefetchr(&T[i - 2 * prefetch_distance]);

        libsais_prefetchw(&buckets[T[i - prefetch_distance - 0]]);
        libsais_prefetchw(&buckets[T[i - prefetch_distance - 1]]);
        libsais_prefetchw(&buckets[T[i - prefetch_distance - 2]]);
        libsais_prefetchw(&buckets[T[i - prefetch_distance - 3]]);

        c1 = T[i - 0]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); 
        if (f1 & ~f0) { SA[--buckets[c2 = c0]] = i + 1; m++; }
        
        c0 = T[i - 1]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); 
        if (f0 & ~f1) { SA[--buckets[c2 = c1]] = i - 0; m++; }

        c1 = T[i - 2]; f1 = (fast_uint_t)(c1 > (c0 - (fast_sint_t)(f0))); 
        if (f1 & ~f0) { SA[--buckets[c2 = c0]] = i - 1; m++; }

        c0 = T[i - 3]; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1))); 
        if (f0 & ~f1) { SA[--buckets[c2 = c1]] = i - 2; m++; }
    }

    for (; i >= 0; i -= 1)
    {
        c1 = c0; c0 = T[i]; f1 = f0; f0 = (fast_uint_t)(c0 > (c1 - (fast_sint_t)(f1)));
        if (f0 & ~f1) { SA[--buckets[c2 = c1]] = i + 1; m++; }
    }
#endif

    if (m > 1)
    {
        SA[buckets[c2]] = 0;
    }

    return m;
}

static void libsais_radix_sort_set_markers_32s_6k(sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 3; i < j; i += 4)
    {
        libsais_prefetchr(&induction_bucket[i + 2 * prefetch_distance]);

        libsais_prefetchw(&SA[induction_bucket[i + prefetch_distance + 0]]);
        libsais_prefetchw(&SA[induction_bucket[i + prefetch_distance + 1]]);
        libsais_prefetchw(&SA[induction_bucket[i + prefetch_distance + 2]]);
        libsais_prefetchw(&SA[induction_bucket[i + prefetch_distance + 3]]);

        SA[induction_bucket[i + 0]] |= SAINT_MIN;
        SA[induction_bucket[i + 1]] |= SAINT_MIN;
        SA[induction_bucket[i + 2]] |= SAINT_MIN;
        SA[induction_bucket[i + 3]] |= SAINT_MIN;
    }

    for (j += prefetch_distance + 3; i < j; i += 1)
    {
        SA[induction_bucket[i]] |= SAINT_MIN;
    }
}

static void libsais_radix_sort_set_markers_32s_4k(sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 3; i < j; i += 4)
    {
        libsais_prefetchr(&induction_bucket[BUCKETS_INDEX2(i + 2 * prefetch_distance, 0)]);

        libsais_prefetchw(&SA[induction_bucket[BUCKETS_INDEX2(i + prefetch_distance + 0, 0)]]);
        libsais_prefetchw(&SA[induction_bucket[BUCKETS_INDEX2(i + prefetch_distance + 1, 0)]]);
        libsais_prefetchw(&SA[induction_bucket[BUCKETS_INDEX2(i + prefetch_distance + 2, 0)]]);
        libsais_prefetchw(&SA[induction_bucket[BUCKETS_INDEX2(i + prefetch_distance + 3, 0)]]);

        SA[induction_bucket[BUCKETS_INDEX2(i + 0, 0)]] |= SUFFIX_GROUP_MARKER;
        SA[induction_bucket[BUCKETS_INDEX2(i + 1, 0)]] |= SUFFIX_GROUP_MARKER;
        SA[induction_bucket[BUCKETS_INDEX2(i + 2, 0)]] |= SUFFIX_GROUP_MARKER;
        SA[induction_bucket[BUCKETS_INDEX2(i + 3, 0)]] |= SUFFIX_GROUP_MARKER;
    }

    for (j += prefetch_distance + 3; i < j; i += 1)
    {
        SA[induction_bucket[BUCKETS_INDEX2(i, 0)]] |= SUFFIX_GROUP_MARKER;
    }
}

static void libsais_radix_sort_set_markers_32s_6k_omp(sa_sint_t * RESTRICT SA, sa_sint_t k, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads)
{
    {
        UNUSED(threads);

        fast_sint_t omp_block_start   = 0;
        fast_sint_t omp_block_size    = (fast_sint_t)k - 1;

        libsais_radix_sort_set_markers_32s_6k(SA, induction_bucket, omp_block_start, omp_block_size);
    }
}

static void libsais_radix_sort_set_markers_32s_4k_omp(sa_sint_t * RESTRICT SA, sa_sint_t k, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads)
{
    {
        UNUSED(threads);

        fast_sint_t omp_block_start   = 0;
        fast_sint_t omp_block_size    = (fast_sint_t)k - 1;

        libsais_radix_sort_set_markers_32s_4k(SA, induction_bucket, omp_block_start, omp_block_size);
    }
}

static void libsais_initialize_buckets_for_partial_sorting_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix, sa_sint_t left_suffixes_count)
{
    sa_sint_t * RESTRICT temp_bucket = &buckets[4 * ALPHABET_SIZE];

    buckets[BUCKETS_INDEX4((fast_uint_t)T[first_lms_suffix], 1)]++;

    fast_sint_t i, j; sa_sint_t sum0 = left_suffixes_count + 1, sum1 = 0;
    for (i = BUCKETS_INDEX4(0, 0), j = BUCKETS_INDEX2(0, 0); i <= BUCKETS_INDEX4(ALPHABET_SIZE - 1, 0); i += BUCKETS_INDEX4(1, 0), j += BUCKETS_INDEX2(1, 0))
    { 
        temp_bucket[j + BUCKETS_INDEX2(0, 0)] = sum0;

        sum0 += buckets[i + BUCKETS_INDEX4(0, 0)] + buckets[i + BUCKETS_INDEX4(0, 2)];
        sum1 += buckets[i + BUCKETS_INDEX4(0, 1)];

        buckets[j + BUCKETS_INDEX2(0, 0)] = sum0;
        buckets[j + BUCKETS_INDEX2(0, 1)] = sum1;
    }
}

static void libsais_initialize_buckets_for_partial_sorting_32s_6k(const sa_sint_t * RESTRICT T, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix, sa_sint_t left_suffixes_count)
{
    sa_sint_t * RESTRICT temp_bucket = &buckets[4 * (fast_sint_t)k];

    fast_sint_t i, j; sa_sint_t sum0 = left_suffixes_count + 1, sum1 = 0, sum2 = 0;
    for (first_lms_suffix = T[first_lms_suffix], i = BUCKETS_INDEX4(0, 0), j = BUCKETS_INDEX2(0, 0); i != BUCKETS_INDEX4((fast_sint_t)first_lms_suffix, 0); i += BUCKETS_INDEX4(1, 0), j += BUCKETS_INDEX2(1, 0))
    {
        sa_sint_t SS = buckets[i + BUCKETS_INDEX4(0, 0)];
        sa_sint_t LS = buckets[i + BUCKETS_INDEX4(0, 1)];
        sa_sint_t SL = buckets[i + BUCKETS_INDEX4(0, 2)];
        sa_sint_t LL = buckets[i + BUCKETS_INDEX4(0, 3)];

        buckets[i + BUCKETS_INDEX4(0, 0)] = sum0;
        buckets[i + BUCKETS_INDEX4(0, 1)] = sum2;
        buckets[i + BUCKETS_INDEX4(0, 2)] = 0;
        buckets[i + BUCKETS_INDEX4(0, 3)] = 0;

        sum0 += SS + SL; sum1 += LS; sum2 += LS + LL;

        temp_bucket[j + BUCKETS_INDEX2(0, 0)] = sum0;
        temp_bucket[j + BUCKETS_INDEX2(0, 1)] = sum1;
    }

    for (sum1 += 1; i <= BUCKETS_INDEX4((fast_sint_t)k - 1, 0); i += BUCKETS_INDEX4(1, 0), j += BUCKETS_INDEX2(1, 0))
    { 
        sa_sint_t SS = buckets[i + BUCKETS_INDEX4(0, 0)];
        sa_sint_t LS = buckets[i + BUCKETS_INDEX4(0, 1)];
        sa_sint_t SL = buckets[i + BUCKETS_INDEX4(0, 2)];
        sa_sint_t LL = buckets[i + BUCKETS_INDEX4(0, 3)];

        buckets[i + BUCKETS_INDEX4(0, 0)] = sum0;
        buckets[i + BUCKETS_INDEX4(0, 1)] = sum2;
        buckets[i + BUCKETS_INDEX4(0, 2)] = 0;
        buckets[i + BUCKETS_INDEX4(0, 3)] = 0;

        sum0 += SS + SL; sum1 += LS; sum2 += LS + LL;

        temp_bucket[j + BUCKETS_INDEX2(0, 0)] = sum0;
        temp_bucket[j + BUCKETS_INDEX2(0, 1)] = sum1;
    }
}

static sa_sint_t libsais_partial_sorting_scan_left_to_right_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT buckets, sa_sint_t d, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT induction_bucket = &buckets[4 * ALPHABET_SIZE];
    sa_sint_t * RESTRICT distinct_names   = &buckets[2 * ALPHABET_SIZE];

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 1; i < j; i += 2)
    {
        libsais_prefetchr(&SA[i + 2 * prefetch_distance]);

        libsais_prefetchr(&T[SA[i + prefetch_distance + 0] & SAINT_MAX] - 1);
        libsais_prefetchr(&T[SA[i + prefetch_distance + 0] & SAINT_MAX] - 2);
        libsais_prefetchr(&T[SA[i + prefetch_distance + 1] & SAINT_MAX] - 1);
        libsais_prefetchr(&T[SA[i + prefetch_distance + 1] & SAINT_MAX] - 2);

        sa_sint_t p0 = SA[i + 0]; d += (p0 < 0); p0 &= SAINT_MAX; sa_sint_t v0 = BUCKETS_INDEX2(T[p0 - 1], T[p0 - 2] >= T[p0 - 1]);
        SA[induction_bucket[v0]++] = (p0 - 1) | (sa_sint_t)((sa_uint_t)(distinct_names[v0] != d) << (SAINT_BIT - 1)); distinct_names[v0] = d;

        sa_sint_t p1 = SA[i + 1]; d += (p1 < 0); p1 &= SAINT_MAX; sa_sint_t v1 = BUCKETS_INDEX2(T[p1 - 1], T[p1 - 2] >= T[p1 - 1]);
        SA[induction_bucket[v1]++] = (p1 - 1) | (sa_sint_t)((sa_uint_t)(distinct_names[v1] != d) << (SAINT_BIT - 1)); distinct_names[v1] = d;
    }

    for (j += prefetch_distance + 1; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; d += (p < 0); p &= SAINT_MAX; sa_sint_t v = BUCKETS_INDEX2(T[p - 1], T[p - 2] >= T[p - 1]);
        SA[induction_bucket[v]++] = (p - 1) | (sa_sint_t)((sa_uint_t)(distinct_names[v] != d) << (SAINT_BIT - 1)); distinct_names[v] = d;
    }

    return d;
}


static sa_sint_t libsais_partial_sorting_scan_left_to_right_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t left_suffixes_count, sa_sint_t d, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t * RESTRICT induction_bucket = &buckets[4 * ALPHABET_SIZE];
    sa_sint_t * RESTRICT distinct_names   = &buckets[2 * ALPHABET_SIZE];

    SA[induction_bucket[BUCKETS_INDEX2(T[n - 1], T[n - 2] >= T[n - 1])]++] = (n - 1) | SAINT_MIN;
    distinct_names[BUCKETS_INDEX2(T[n - 1], T[n - 2] >= T[n - 1])] = ++d;

    if (threads == 1 || left_suffixes_count < 65536)
    {
        d = libsais_partial_sorting_scan_left_to_right_8u(T, SA, buckets, d, 0, left_suffixes_count);
    }
    UNUSED(k); UNUSED(thread_state);

    return d;
}

static sa_sint_t libsais_partial_sorting_scan_left_to_right_32s_6k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT buckets, sa_sint_t d, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - 2 * prefetch_distance - 1; i < j; i += 2)
    {
        libsais_prefetchr(&SA[i + 3 * prefetch_distance]);

        const sa_sint_t * Ts0 = &T[SA[i + 2 * prefetch_distance + 0] & SAINT_MAX]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        const sa_sint_t * Ts1 = &T[SA[i + 2 * prefetch_distance + 1] & SAINT_MAX]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i + prefetch_distance + 0] & SAINT_MAX; libsais_prefetchw(&buckets[BUCKETS_INDEX4((fast_sint_t)T[(sa_uint_t)(p0 - (p0 > 0))], 0)]);
        sa_sint_t p1 = SA[i + prefetch_distance + 1] & SAINT_MAX; libsais_prefetchw(&buckets[BUCKETS_INDEX4((fast_sint_t)T[(sa_uint_t)(p1 - (p1 > 0))], 0)]);

        sa_sint_t p2 = SA[i + 0]; d += (p2 < 0); p2 &= SAINT_MAX; sa_sint_t v2 = BUCKETS_INDEX4(T[p2 - 1], T[p2 - 2] >= T[p2 - 1]);
        sa_sint_t * bucket_v2 = &buckets[v2]; SA[bucket_v2[0]++] = (p2 - 1) | (sa_sint_t)((sa_uint_t)(bucket_v2[2] != d) << (SAINT_BIT - 1)); bucket_v2[2] = d;

        sa_sint_t p3 = SA[i + 1]; d += (p3 < 0); p3 &= SAINT_MAX; sa_sint_t v3 = BUCKETS_INDEX4(T[p3 - 1], T[p3 - 2] >= T[p3 - 1]);
        sa_sint_t * bucket_v3 = &buckets[v3]; SA[bucket_v3[0]++] = (p3 - 1) | (sa_sint_t)((sa_uint_t)(bucket_v3[2] != d) << (SAINT_BIT - 1)); bucket_v3[2] = d;
    }

    for (j += 2 * prefetch_distance + 1; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; d += (p < 0); p &= SAINT_MAX; sa_sint_t v = BUCKETS_INDEX4(T[p - 1], T[p - 2] >= T[p - 1]);
        sa_sint_t * bucket_v = &buckets[v]; SA[bucket_v[0]++] = (p - 1) | (sa_sint_t)((sa_uint_t)(bucket_v[2] != d) << (SAINT_BIT - 1)); bucket_v[2] = d;
    }

    return d;
}

static sa_sint_t libsais_partial_sorting_scan_left_to_right_32s_4k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t d, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT induction_bucket = &buckets[2 * (fast_sint_t)k];
    sa_sint_t * RESTRICT distinct_names   = &buckets[0 * (fast_sint_t)k];

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - 2 * prefetch_distance - 1; i < j; i += 2)
    {
        libsais_prefetchw(&SA[i + 3 * prefetch_distance]);

        sa_sint_t s0 = SA[i + 2 * prefetch_distance + 0]; const sa_sint_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 & ~SUFFIX_GROUP_MARKER : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i + 2 * prefetch_distance + 1]; const sa_sint_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 & ~SUFFIX_GROUP_MARKER : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);
        sa_sint_t s2 = SA[i + 1 * prefetch_distance + 0]; if (s2 > 0) { const fast_sint_t Ts2 = T[(s2 & ~SUFFIX_GROUP_MARKER) - 1]; libsais_prefetchw(&induction_bucket[Ts2]); libsais_prefetchw(&distinct_names[BUCKETS_INDEX2(Ts2, 0)]); }
        sa_sint_t s3 = SA[i + 1 * prefetch_distance + 1]; if (s3 > 0) { const fast_sint_t Ts3 = T[(s3 & ~SUFFIX_GROUP_MARKER) - 1]; libsais_prefetchw(&induction_bucket[Ts3]); libsais_prefetchw(&distinct_names[BUCKETS_INDEX2(Ts3, 0)]); }

        sa_sint_t p0 = SA[i + 0]; SA[i + 0] = p0 & SAINT_MAX;
        if (p0 > 0)
        {
            SA[i + 0] = 0; d += (p0 >> (SUFFIX_GROUP_BIT - 1)); p0 &= ~SUFFIX_GROUP_MARKER; sa_sint_t v0 = BUCKETS_INDEX2(T[p0 - 1], T[p0 - 2] < T[p0 - 1]);
            SA[induction_bucket[T[p0 - 1]]++] = (p0 - 1) | (sa_sint_t)((sa_uint_t)(T[p0 - 2] < T[p0 - 1]) << (SAINT_BIT - 1)) | ((sa_sint_t)(distinct_names[v0] != d) << (SUFFIX_GROUP_BIT - 1)); distinct_names[v0] = d;
        }

        sa_sint_t p1 = SA[i + 1]; SA[i + 1] = p1 & SAINT_MAX;
        if (p1 > 0)
        {
            SA[i + 1] = 0; d += (p1 >> (SUFFIX_GROUP_BIT - 1)); p1 &= ~SUFFIX_GROUP_MARKER; sa_sint_t v1 = BUCKETS_INDEX2(T[p1 - 1], T[p1 - 2] < T[p1 - 1]);
            SA[induction_bucket[T[p1 - 1]]++] = (p1 - 1) | (sa_sint_t)((sa_uint_t)(T[p1 - 2] < T[p1 - 1]) << (SAINT_BIT - 1)) | ((sa_sint_t)(distinct_names[v1] != d) << (SUFFIX_GROUP_BIT - 1)); distinct_names[v1] = d;
        }
    }

    for (j += 2 * prefetch_distance + 1; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; SA[i] = p & SAINT_MAX;
        if (p > 0)
        {
            SA[i] = 0; d += (p >> (SUFFIX_GROUP_BIT - 1)); p &= ~SUFFIX_GROUP_MARKER; sa_sint_t v = BUCKETS_INDEX2(T[p - 1], T[p - 2] < T[p - 1]);
            SA[induction_bucket[T[p - 1]]++] = (p - 1) | (sa_sint_t)((sa_uint_t)(T[p - 2] < T[p - 1]) << (SAINT_BIT - 1)) | ((sa_sint_t)(distinct_names[v] != d) << (SUFFIX_GROUP_BIT - 1)); distinct_names[v] = d;
        }
    }

    return d;
}

static void libsais_partial_sorting_scan_left_to_right_32s_1k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - 2 * prefetch_distance - 1; i < j; i += 2)
    {
        libsais_prefetchw(&SA[i + 3 * prefetch_distance]);

        sa_sint_t s0 = SA[i + 2 * prefetch_distance + 0]; const sa_sint_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 1)]; libsais_prefetchr(Ts0 - 1);
        sa_sint_t s1 = SA[i + 2 * prefetch_distance + 1]; const sa_sint_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 1)]; libsais_prefetchr(Ts1 - 1);
        sa_sint_t s2 = SA[i + 1 * prefetch_distance + 0]; const sa_sint_t * Ts2 = &T[(sa_uint_t)(s2 > 0 ? s2 : 2)]; libsais_prefetchw(&induction_bucket[Ts2[-1]]); libsais_prefetchr(Ts2 - 2);
        sa_sint_t s3 = SA[i + 1 * prefetch_distance + 1]; const sa_sint_t * Ts3 = &T[(sa_uint_t)(s3 > 0 ? s3 : 2)]; libsais_prefetchw(&induction_bucket[Ts3[-1]]); libsais_prefetchr(Ts3 - 2);

        sa_sint_t p0 = SA[i + 0]; if (p0 > 0) { SA[i + 0] = 0; SA[induction_bucket[T[p0 - 1]]++] = (p0 - 1) | (sa_sint_t)((sa_uint_t)(T[p0 - 2] < T[p0 - 1]) << (SAINT_BIT - 1)); } else { SA[i + 0] = p0 & SAINT_MAX; }
        sa_sint_t p1 = SA[i + 1]; if (p1 > 0) { SA[i + 1] = 0; SA[induction_bucket[T[p1 - 1]]++] = (p1 - 1) | (sa_sint_t)((sa_uint_t)(T[p1 - 2] < T[p1 - 1]) << (SAINT_BIT - 1)); } else { SA[i + 1] = p1 & SAINT_MAX; }
    }

    for (j += 2 * prefetch_distance + 1; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; if (p > 0) { SA[i] = 0; SA[induction_bucket[T[p - 1]]++] = (p - 1) | (sa_sint_t)((sa_uint_t)(T[p - 2] < T[p - 1]) << (SAINT_BIT - 1)); } else { SA[i] = p & SAINT_MAX; }
    }
}


static sa_sint_t libsais_partial_sorting_scan_left_to_right_32s_6k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t * RESTRICT buckets, sa_sint_t left_suffixes_count, sa_sint_t d, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    SA[buckets[BUCKETS_INDEX4(T[n - 1], T[n - 2] >= T[n - 1])]++] = (n - 1) | SAINT_MIN;
    buckets[2 + BUCKETS_INDEX4(T[n - 1], T[n - 2] >= T[n - 1])] = ++d;

    if (threads == 1 || left_suffixes_count < 65536)
    {
        d = libsais_partial_sorting_scan_left_to_right_32s_6k(T, SA, buckets, d, 0, left_suffixes_count);
    }
    UNUSED(thread_state);

    return d;
}

static sa_sint_t libsais_partial_sorting_scan_left_to_right_32s_4k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t d, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t * RESTRICT induction_bucket = &buckets[2 * (fast_sint_t)k];
    sa_sint_t * RESTRICT distinct_names   = &buckets[0 * (fast_sint_t)k];

    SA[induction_bucket[T[n - 1]]++] = (n - 1) | (sa_sint_t)((sa_uint_t)(T[n - 2] < T[n - 1]) << (SAINT_BIT - 1)) | SUFFIX_GROUP_MARKER;
    distinct_names[BUCKETS_INDEX2(T[n - 1], T[n - 2] < T[n - 1])] = ++d;

    if (threads == 1 || n < 65536)
    {
        d = libsais_partial_sorting_scan_left_to_right_32s_4k(T, SA, k, buckets, d, 0, n);
    }
    UNUSED(thread_state);

    return d;
}

static void libsais_partial_sorting_scan_left_to_right_32s_1k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    SA[buckets[T[n - 1]]++] = (n - 1) | (sa_sint_t)((sa_uint_t)(T[n - 2] < T[n - 1]) << (SAINT_BIT - 1));

    if (threads == 1 || n < 65536)
    {
       libsais_partial_sorting_scan_left_to_right_32s_1k(T, SA, buckets, 0, n);
    }
    UNUSED(thread_state);
}

static void libsais_partial_sorting_shift_markers_8u_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, const sa_sint_t * RESTRICT buckets, sa_sint_t threads)
{
    const fast_sint_t prefetch_distance = 64;

    const sa_sint_t * RESTRICT temp_bucket = &buckets[4 * ALPHABET_SIZE];

    fast_sint_t c;

    UNUSED(threads); UNUSED(n);
    for (c = BUCKETS_INDEX2(ALPHABET_SIZE - 1, 0); c >= BUCKETS_INDEX2(1, 0); c -= BUCKETS_INDEX2(1, 0))
    {
        fast_sint_t i, j; sa_sint_t s = SAINT_MIN;
        for (i = (fast_sint_t)temp_bucket[c] - 1, j = (fast_sint_t)buckets[c - BUCKETS_INDEX2(1, 0)] + 3; i >= j; i -= 4)
        {
            libsais_prefetchw(&SA[i - prefetch_distance]);

            sa_sint_t p0 = SA[i - 0]; SA[i - 0] = (p0 & SAINT_MAX) | s; s = p0 & SAINT_MIN;
            sa_sint_t p1 = SA[i - 1]; SA[i - 1] = (p1 & SAINT_MAX) | s; s = p1 & SAINT_MIN;
            sa_sint_t p2 = SA[i - 2]; SA[i - 2] = (p2 & SAINT_MAX) | s; s = p2 & SAINT_MIN;
            sa_sint_t p3 = SA[i - 3]; SA[i - 3] = (p3 & SAINT_MAX) | s; s = p3 & SAINT_MIN;
        }

        for (j -= 3; i >= j; i -= 1)
        {
            sa_sint_t p = SA[i]; SA[i] = (p & SAINT_MAX) | s; s = p & SAINT_MIN;
        }
    }
}

static void libsais_partial_sorting_shift_markers_32s_6k_omp(sa_sint_t * RESTRICT SA, sa_sint_t k, const sa_sint_t * RESTRICT buckets, sa_sint_t threads)
{
    const fast_sint_t prefetch_distance = 64;

    const sa_sint_t * RESTRICT temp_bucket = &buckets[4 * (fast_sint_t)k];
    
    fast_sint_t c;

    UNUSED(threads);
    for (c = (fast_sint_t)k - 1; c >= 1; c -= 1)
    {
        fast_sint_t i, j; sa_sint_t s = SAINT_MIN;
        for (i = (fast_sint_t)buckets[BUCKETS_INDEX4(c, 0)] - 1, j = (fast_sint_t)temp_bucket[BUCKETS_INDEX2(c - 1, 0)] + 3; i >= j; i -= 4)
        {
            libsais_prefetchw(&SA[i - prefetch_distance]);

            sa_sint_t p0 = SA[i - 0]; SA[i - 0] = (p0 & SAINT_MAX) | s; s = p0 & SAINT_MIN;
            sa_sint_t p1 = SA[i - 1]; SA[i - 1] = (p1 & SAINT_MAX) | s; s = p1 & SAINT_MIN;
            sa_sint_t p2 = SA[i - 2]; SA[i - 2] = (p2 & SAINT_MAX) | s; s = p2 & SAINT_MIN;
            sa_sint_t p3 = SA[i - 3]; SA[i - 3] = (p3 & SAINT_MAX) | s; s = p3 & SAINT_MIN;
        }

        for (j -= 3; i >= j; i -= 1)
        {
            sa_sint_t p = SA[i]; SA[i] = (p & SAINT_MAX) | s; s = p & SAINT_MIN;
        }
    }
}

static void libsais_partial_sorting_shift_markers_32s_4k(sa_sint_t * RESTRICT SA, sa_sint_t n)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i; sa_sint_t s = SUFFIX_GROUP_MARKER;
    for (i = (fast_sint_t)n - 1; i >= 3; i -= 4)
    {
        libsais_prefetchw(&SA[i - prefetch_distance]);

        sa_sint_t p0 = SA[i - 0], q0 = ((p0 & SUFFIX_GROUP_MARKER) ^ s) & ((sa_sint_t)(p0 > 0) << ((SUFFIX_GROUP_BIT - 1))); s = s ^ q0; SA[i - 0] = p0 ^ q0;
        sa_sint_t p1 = SA[i - 1], q1 = ((p1 & SUFFIX_GROUP_MARKER) ^ s) & ((sa_sint_t)(p1 > 0) << ((SUFFIX_GROUP_BIT - 1))); s = s ^ q1; SA[i - 1] = p1 ^ q1;
        sa_sint_t p2 = SA[i - 2], q2 = ((p2 & SUFFIX_GROUP_MARKER) ^ s) & ((sa_sint_t)(p2 > 0) << ((SUFFIX_GROUP_BIT - 1))); s = s ^ q2; SA[i - 2] = p2 ^ q2;
        sa_sint_t p3 = SA[i - 3], q3 = ((p3 & SUFFIX_GROUP_MARKER) ^ s) & ((sa_sint_t)(p3 > 0) << ((SUFFIX_GROUP_BIT - 1))); s = s ^ q3; SA[i - 3] = p3 ^ q3;
    }

    for (; i >= 0; i -= 1)
    {
        sa_sint_t p = SA[i], q = ((p & SUFFIX_GROUP_MARKER) ^ s) & ((sa_sint_t)(p > 0) << ((SUFFIX_GROUP_BIT - 1))); s = s ^ q; SA[i] = p ^ q;
    }
}

static void libsais_partial_sorting_shift_buckets_32s_6k(sa_sint_t k, sa_sint_t * RESTRICT buckets)
{
    sa_sint_t * RESTRICT temp_bucket = &buckets[4 * (fast_sint_t)k];

    fast_sint_t i;
    for (i = BUCKETS_INDEX2(0, 0); i <= BUCKETS_INDEX2((fast_sint_t)k - 1, 0); i += BUCKETS_INDEX2(1, 0))
    {
        buckets[2 * i + BUCKETS_INDEX4(0, 0)] = temp_bucket[i + BUCKETS_INDEX2(0, 0)];
        buckets[2 * i + BUCKETS_INDEX4(0, 1)] = temp_bucket[i + BUCKETS_INDEX2(0, 1)];
    }
}

static sa_sint_t libsais_partial_sorting_scan_right_to_left_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT buckets, sa_sint_t d, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT induction_bucket = &buckets[0 * ALPHABET_SIZE];
    sa_sint_t * RESTRICT distinct_names   = &buckets[2 * ALPHABET_SIZE];

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchr(&SA[i - 2 * prefetch_distance]);

        libsais_prefetchr(&T[SA[i - prefetch_distance - 0] & SAINT_MAX] - 1);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 0] & SAINT_MAX] - 2);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 1] & SAINT_MAX] - 1);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 1] & SAINT_MAX] - 2);

        sa_sint_t p0 = SA[i - 0]; d += (p0 < 0); p0 &= SAINT_MAX; sa_sint_t v0 = BUCKETS_INDEX2(T[p0 - 1], T[p0 - 2] > T[p0 - 1]);
        SA[--induction_bucket[v0]] = (p0 - 1) | (sa_sint_t)((sa_uint_t)(distinct_names[v0] != d) << (SAINT_BIT - 1)); distinct_names[v0] = d;

        sa_sint_t p1 = SA[i - 1]; d += (p1 < 0); p1 &= SAINT_MAX; sa_sint_t v1 = BUCKETS_INDEX2(T[p1 - 1], T[p1 - 2] > T[p1 - 1]);
        SA[--induction_bucket[v1]] = (p1 - 1) | (sa_sint_t)((sa_uint_t)(distinct_names[v1] != d) << (SAINT_BIT - 1)); distinct_names[v1] = d;
    }

    for (j -= prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; d += (p < 0); p &= SAINT_MAX; sa_sint_t v = BUCKETS_INDEX2(T[p - 1], T[p - 2] > T[p - 1]);
        SA[--induction_bucket[v]] = (p - 1) | (sa_sint_t)((sa_uint_t)(distinct_names[v] != d) << (SAINT_BIT - 1)); distinct_names[v] = d;
    }

    return d;
}

static sa_sint_t libsais_partial_gsa_scan_right_to_left_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT buckets, sa_sint_t d, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT induction_bucket = &buckets[0 * ALPHABET_SIZE];
    sa_sint_t * RESTRICT distinct_names   = &buckets[2 * ALPHABET_SIZE];

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchr(&SA[i - 2 * prefetch_distance]);

        libsais_prefetchr(&T[SA[i - prefetch_distance - 0] & SAINT_MAX] - 1);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 0] & SAINT_MAX] - 2);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 1] & SAINT_MAX] - 1);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 1] & SAINT_MAX] - 2);

        sa_sint_t p0 = SA[i - 0]; d += (p0 < 0); p0 &= SAINT_MAX; sa_sint_t v0 = BUCKETS_INDEX2(T[p0 - 1], T[p0 - 2] > T[p0 - 1]);
        if (v0 != 1) { SA[--induction_bucket[v0]] = (p0 - 1) | (sa_sint_t)((sa_uint_t)(distinct_names[v0] != d) << (SAINT_BIT - 1)); distinct_names[v0] = d; }

        sa_sint_t p1 = SA[i - 1]; d += (p1 < 0); p1 &= SAINT_MAX; sa_sint_t v1 = BUCKETS_INDEX2(T[p1 - 1], T[p1 - 2] > T[p1 - 1]);
        if (v1 != 1) { SA[--induction_bucket[v1]] = (p1 - 1) | (sa_sint_t)((sa_uint_t)(distinct_names[v1] != d) << (SAINT_BIT - 1)); distinct_names[v1] = d; }
    }

    for (j -= prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; d += (p < 0); p &= SAINT_MAX; sa_sint_t v = BUCKETS_INDEX2(T[p - 1], T[p - 2] > T[p - 1]);
        if (v != 1) { SA[--induction_bucket[v]] = (p - 1) | (sa_sint_t)((sa_uint_t)(distinct_names[v] != d) << (SAINT_BIT - 1)); distinct_names[v] = d; }
    }

    return d;
}



static void libsais_partial_sorting_scan_right_to_left_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix, sa_sint_t left_suffixes_count, sa_sint_t d, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    fast_sint_t scan_start    = (fast_sint_t)left_suffixes_count + 1;
    fast_sint_t scan_end      = (fast_sint_t)n - (fast_sint_t)first_lms_suffix;

    if (threads == 1 || (scan_end - scan_start) < 65536)
    {
        libsais_partial_sorting_scan_right_to_left_8u(T, SA, buckets, d, scan_start, scan_end - scan_start);
    }
    UNUSED(k); UNUSED(thread_state);
}

static void libsais_partial_gsa_scan_right_to_left_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix, sa_sint_t left_suffixes_count, sa_sint_t d, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    fast_sint_t scan_start    = (fast_sint_t)left_suffixes_count + 1;
    fast_sint_t scan_end      = (fast_sint_t)n - (fast_sint_t)first_lms_suffix;

    if (threads == 1 || (scan_end - scan_start) < 65536)
    {
        libsais_partial_gsa_scan_right_to_left_8u(T, SA, buckets, d, scan_start, scan_end - scan_start);
    }
    UNUSED(k); UNUSED(thread_state);
}

static sa_sint_t libsais_partial_sorting_scan_right_to_left_32s_6k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT buckets, sa_sint_t d, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + 2 * prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchr(&SA[i - 3 * prefetch_distance]);

        const sa_sint_t * Ts0 = &T[SA[i - 2 * prefetch_distance - 0] & SAINT_MAX]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        const sa_sint_t * Ts1 = &T[SA[i - 2 * prefetch_distance - 1] & SAINT_MAX]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i - prefetch_distance - 0] & SAINT_MAX; libsais_prefetchw(&buckets[BUCKETS_INDEX4((fast_sint_t)T[(sa_uint_t)(p0 - (p0 > 0))], 0)]);
        sa_sint_t p1 = SA[i - prefetch_distance - 1] & SAINT_MAX; libsais_prefetchw(&buckets[BUCKETS_INDEX4((fast_sint_t)T[(sa_uint_t)(p1 - (p1 > 0))], 0)]);

        sa_sint_t p2 = SA[i - 0]; d += (p2 < 0); p2 &= SAINT_MAX; sa_sint_t v2 = BUCKETS_INDEX4(T[p2 - 1], T[p2 - 2] > T[p2 - 1]);
        sa_sint_t * bucket_v2 = &buckets[v2]; SA[--bucket_v2[0]] = (p2 - 1) | (sa_sint_t)((sa_uint_t)(bucket_v2[2] != d) << (SAINT_BIT - 1)); bucket_v2[2] = d;

        sa_sint_t p3 = SA[i - 1]; d += (p3 < 0); p3 &= SAINT_MAX; sa_sint_t v3 = BUCKETS_INDEX4(T[p3 - 1], T[p3 - 2] > T[p3 - 1]);
        sa_sint_t * bucket_v3 = &buckets[v3]; SA[--bucket_v3[0]] = (p3 - 1) | (sa_sint_t)((sa_uint_t)(bucket_v3[2] != d) << (SAINT_BIT - 1)); bucket_v3[2] = d;
    }

    for (j -= 2 * prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; d += (p < 0); p &= SAINT_MAX; sa_sint_t v = BUCKETS_INDEX4(T[p - 1], T[p - 2] > T[p - 1]);
        sa_sint_t * bucket_v = &buckets[v]; SA[--bucket_v[0]] = (p - 1) | (sa_sint_t)((sa_uint_t)(bucket_v[2] != d) << (SAINT_BIT - 1)); bucket_v[2] = d;
    }

    return d;
}

static sa_sint_t libsais_partial_sorting_scan_right_to_left_32s_4k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t d, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT induction_bucket = &buckets[3 * (fast_sint_t)k];
    sa_sint_t * RESTRICT distinct_names   = &buckets[0 * (fast_sint_t)k];

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + 2 * prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchw(&SA[i - 3 * prefetch_distance]);

        sa_sint_t s0 = SA[i - 2 * prefetch_distance - 0]; const sa_sint_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 & ~SUFFIX_GROUP_MARKER : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i - 2 * prefetch_distance - 1]; const sa_sint_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 & ~SUFFIX_GROUP_MARKER : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);
        sa_sint_t s2 = SA[i - 1 * prefetch_distance - 0]; if (s2 > 0) { const fast_sint_t Ts2 = T[(s2 & ~SUFFIX_GROUP_MARKER) - 1]; libsais_prefetchw(&induction_bucket[Ts2]); libsais_prefetchw(&distinct_names[BUCKETS_INDEX2(Ts2, 0)]); }
        sa_sint_t s3 = SA[i - 1 * prefetch_distance - 1]; if (s3 > 0) { const fast_sint_t Ts3 = T[(s3 & ~SUFFIX_GROUP_MARKER) - 1]; libsais_prefetchw(&induction_bucket[Ts3]); libsais_prefetchw(&distinct_names[BUCKETS_INDEX2(Ts3, 0)]); }

        sa_sint_t p0 = SA[i - 0];
        if (p0 > 0)
        {
            SA[i - 0] = 0; d += (p0 >> (SUFFIX_GROUP_BIT - 1)); p0 &= ~SUFFIX_GROUP_MARKER; sa_sint_t v0 = BUCKETS_INDEX2(T[p0 - 1], T[p0 - 2] > T[p0 - 1]);
            SA[--induction_bucket[T[p0 - 1]]] = (p0 - 1) | (sa_sint_t)((sa_uint_t)(T[p0 - 2] > T[p0 - 1]) << (SAINT_BIT - 1)) | ((sa_sint_t)(distinct_names[v0] != d) << (SUFFIX_GROUP_BIT - 1)); distinct_names[v0] = d;
        }

        sa_sint_t p1 = SA[i - 1];
        if (p1 > 0)
        {
            SA[i - 1] = 0; d += (p1 >> (SUFFIX_GROUP_BIT - 1)); p1 &= ~SUFFIX_GROUP_MARKER; sa_sint_t v1 = BUCKETS_INDEX2(T[p1 - 1], T[p1 - 2] > T[p1 - 1]);
            SA[--induction_bucket[T[p1 - 1]]] = (p1 - 1) | (sa_sint_t)((sa_uint_t)(T[p1 - 2] > T[p1 - 1]) << (SAINT_BIT - 1)) | ((sa_sint_t)(distinct_names[v1] != d) << (SUFFIX_GROUP_BIT - 1)); distinct_names[v1] = d;
        }
    }

    for (j -= 2 * prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i];
        if (p > 0)
        {
            SA[i] = 0; d += (p >> (SUFFIX_GROUP_BIT - 1)); p &= ~SUFFIX_GROUP_MARKER; sa_sint_t v = BUCKETS_INDEX2(T[p - 1], T[p - 2] > T[p - 1]);
            SA[--induction_bucket[T[p - 1]]] = (p - 1) | (sa_sint_t)((sa_uint_t)(T[p - 2] > T[p - 1]) << (SAINT_BIT - 1)) | ((sa_sint_t)(distinct_names[v] != d) << (SUFFIX_GROUP_BIT - 1)); distinct_names[v] = d;
        }
    }

    return d;
}

static void libsais_partial_sorting_scan_right_to_left_32s_1k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + 2 * prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchw(&SA[i - 3 * prefetch_distance]);

        sa_sint_t s0 = SA[i - 2 * prefetch_distance - 0]; const sa_sint_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 1)]; libsais_prefetchr(Ts0 - 1);
        sa_sint_t s1 = SA[i - 2 * prefetch_distance - 1]; const sa_sint_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 1)]; libsais_prefetchr(Ts1 - 1);
        sa_sint_t s2 = SA[i - 1 * prefetch_distance - 0]; const sa_sint_t * Ts2 = &T[(sa_uint_t)(s2 > 0 ? s2 : 2)]; libsais_prefetchw(&induction_bucket[Ts2[-1]]); libsais_prefetchr(Ts2 - 2);
        sa_sint_t s3 = SA[i - 1 * prefetch_distance - 1]; const sa_sint_t * Ts3 = &T[(sa_uint_t)(s3 > 0 ? s3 : 2)]; libsais_prefetchw(&induction_bucket[Ts3[-1]]); libsais_prefetchr(Ts3 - 2);

        sa_sint_t p0 = SA[i - 0]; if (p0 > 0) { SA[i - 0] = 0; SA[--induction_bucket[T[p0 - 1]]] = (p0 - 1) | (sa_sint_t)((sa_uint_t)(T[p0 - 2] > T[p0 - 1]) << (SAINT_BIT - 1)); }
        sa_sint_t p1 = SA[i - 1]; if (p1 > 0) { SA[i - 1] = 0; SA[--induction_bucket[T[p1 - 1]]] = (p1 - 1) | (sa_sint_t)((sa_uint_t)(T[p1 - 2] > T[p1 - 1]) << (SAINT_BIT - 1)); }
    }

    for (j -= 2 * prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; if (p > 0) { SA[i] = 0; SA[--induction_bucket[T[p - 1]]] = (p - 1) | (sa_sint_t)((sa_uint_t)(T[p - 2] > T[p - 1]) << (SAINT_BIT - 1)); }
    }
}


static sa_sint_t libsais_partial_sorting_scan_right_to_left_32s_6k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix, sa_sint_t left_suffixes_count, sa_sint_t d, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    fast_sint_t scan_start    = (fast_sint_t)left_suffixes_count + 1;
    fast_sint_t scan_end      = (fast_sint_t)n - (fast_sint_t)first_lms_suffix;

    if (threads == 1 || (scan_end - scan_start) < 65536)
    {
        d = libsais_partial_sorting_scan_right_to_left_32s_6k(T, SA, buckets, d, scan_start, scan_end - scan_start);
    }
    UNUSED(thread_state);

    return d;
}

static sa_sint_t libsais_partial_sorting_scan_right_to_left_32s_4k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t d, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (threads == 1 || n < 65536)
    {
        d = libsais_partial_sorting_scan_right_to_left_32s_4k(T, SA, k, buckets, d, 0, n);
    }
    UNUSED(thread_state);

    return d;
}

static void libsais_partial_sorting_scan_right_to_left_32s_1k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (threads == 1 || n < 65536)
    {
        libsais_partial_sorting_scan_right_to_left_32s_1k(T, SA, buckets, 0, n);
    }
    UNUSED(thread_state);
}

static fast_sint_t libsais_partial_sorting_gather_lms_suffixes_32s_4k(sa_sint_t * RESTRICT SA, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j, l;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - 3, l = omp_block_start; i < j; i += 4)
    {
        libsais_prefetchr(&SA[i + prefetch_distance]);

        sa_uint_t s0 = (sa_uint_t)SA[i + 0]; SA[l] = (sa_sint_t)((s0 - (sa_uint_t)SUFFIX_GROUP_MARKER) & (sa_uint_t)(~SUFFIX_GROUP_MARKER)); l += ((sa_sint_t)s0 < 0);
        sa_uint_t s1 = (sa_uint_t)SA[i + 1]; SA[l] = (sa_sint_t)((s1 - (sa_uint_t)SUFFIX_GROUP_MARKER) & (sa_uint_t)(~SUFFIX_GROUP_MARKER)); l += ((sa_sint_t)s1 < 0);
        sa_uint_t s2 = (sa_uint_t)SA[i + 2]; SA[l] = (sa_sint_t)((s2 - (sa_uint_t)SUFFIX_GROUP_MARKER) & (sa_uint_t)(~SUFFIX_GROUP_MARKER)); l += ((sa_sint_t)s2 < 0);
        sa_uint_t s3 = (sa_uint_t)SA[i + 3]; SA[l] = (sa_sint_t)((s3 - (sa_uint_t)SUFFIX_GROUP_MARKER) & (sa_uint_t)(~SUFFIX_GROUP_MARKER)); l += ((sa_sint_t)s3 < 0);
    }

    for (j += 3; i < j; i += 1)
    {
        sa_uint_t s = (sa_uint_t)SA[i]; SA[l] = (sa_sint_t)((s - (sa_uint_t)SUFFIX_GROUP_MARKER) & (sa_uint_t)(~SUFFIX_GROUP_MARKER)); l += ((sa_sint_t)s < 0);
    }

    return l;
}

static fast_sint_t libsais_partial_sorting_gather_lms_suffixes_32s_1k(sa_sint_t * RESTRICT SA, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j, l;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - 3, l = omp_block_start; i < j; i += 4)
    {
        libsais_prefetchr(&SA[i + prefetch_distance]);

        sa_sint_t s0 = SA[i + 0]; SA[l] = s0 & SAINT_MAX; l += (s0 < 0);
        sa_sint_t s1 = SA[i + 1]; SA[l] = s1 & SAINT_MAX; l += (s1 < 0);
        sa_sint_t s2 = SA[i + 2]; SA[l] = s2 & SAINT_MAX; l += (s2 < 0);
        sa_sint_t s3 = SA[i + 3]; SA[l] = s3 & SAINT_MAX; l += (s3 < 0);
    }

    for (j += 3; i < j; i += 1)
    {
        sa_sint_t s = SA[i]; SA[l] = s & SAINT_MAX; l += (s < 0);
    }

    return l;
}

static void libsais_partial_sorting_gather_lms_suffixes_32s_4k_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (n / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : n - omp_block_start;

        if (omp_num_threads == 1)
        {
            libsais_partial_sorting_gather_lms_suffixes_32s_4k(SA, omp_block_start, omp_block_size);
        }
    }
}

static void libsais_partial_sorting_gather_lms_suffixes_32s_1k_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (n / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : n - omp_block_start;

        if (omp_num_threads == 1)
        {
            libsais_partial_sorting_gather_lms_suffixes_32s_1k(SA, omp_block_start, omp_block_size);
        }
    }
}

static void libsais_induce_partial_order_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t flags, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix, sa_sint_t left_suffixes_count, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    memset(&buckets[2 * ALPHABET_SIZE], 0, (size_t)2 * ALPHABET_SIZE * sizeof(sa_sint_t));

    if (flags & LIBSAIS_FLAGS_GSA)
    {
        buckets[4 * ALPHABET_SIZE + BUCKETS_INDEX2(0, 1)] = buckets[4 * ALPHABET_SIZE + BUCKETS_INDEX2(1, 1)] - 1;
        libsais_flip_suffix_markers_omp(SA, buckets[4 * ALPHABET_SIZE + BUCKETS_INDEX2(0, 1)], threads);
    }

    sa_sint_t d = libsais_partial_sorting_scan_left_to_right_8u_omp(T, SA, n, k, buckets, left_suffixes_count, 0, threads, thread_state);
    libsais_partial_sorting_shift_markers_8u_omp(SA, n, buckets, threads);

    if (flags & LIBSAIS_FLAGS_GSA)
    {
        libsais_partial_gsa_scan_right_to_left_8u_omp(T, SA, n, k, buckets, first_lms_suffix, left_suffixes_count, d, threads, thread_state);

        if (T[first_lms_suffix] == 0)
        {
            memmove(&SA[1], &SA[0], (size_t)(buckets[BUCKETS_INDEX2(1, 1)] - 1) * sizeof(sa_sint_t));
            SA[0] = first_lms_suffix | SAINT_MIN;
        }

        buckets[BUCKETS_INDEX2(0, 1)] = 0;
    }
    else
    {
        libsais_partial_sorting_scan_right_to_left_8u_omp(T, SA, n, k, buckets, first_lms_suffix, left_suffixes_count, d, threads, thread_state);
    }
}

static void libsais_induce_partial_order_32s_6k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t first_lms_suffix, sa_sint_t left_suffixes_count, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t d = libsais_partial_sorting_scan_left_to_right_32s_6k_omp(T, SA, n, buckets, left_suffixes_count, 0, threads, thread_state);
    libsais_partial_sorting_shift_markers_32s_6k_omp(SA, k, buckets, threads);
    libsais_partial_sorting_shift_buckets_32s_6k(k, buckets);
    libsais_partial_sorting_scan_right_to_left_32s_6k_omp(T, SA, n, buckets, first_lms_suffix, left_suffixes_count, d, threads, thread_state);
}

static void libsais_induce_partial_order_32s_4k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    memset(buckets, 0, 2 * (size_t)k * sizeof(sa_sint_t));

    sa_sint_t d = libsais_partial_sorting_scan_left_to_right_32s_4k_omp(T, SA, n, k, buckets, 0, threads, thread_state);
    libsais_partial_sorting_shift_markers_32s_4k(SA, n);
    libsais_partial_sorting_scan_right_to_left_32s_4k_omp(T, SA, n, k, buckets, d, threads, thread_state);
    libsais_partial_sorting_gather_lms_suffixes_32s_4k_omp(SA, n, threads, thread_state);
}

static void libsais_induce_partial_order_32s_2k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    libsais_partial_sorting_scan_left_to_right_32s_1k_omp(T, SA, n, &buckets[1 * (fast_sint_t)k], threads, thread_state);
    libsais_partial_sorting_scan_right_to_left_32s_1k_omp(T, SA, n, &buckets[0 * (fast_sint_t)k], threads, thread_state);
    libsais_partial_sorting_gather_lms_suffixes_32s_1k_omp(SA, n, threads, thread_state);
}

static void libsais_induce_partial_order_32s_1k_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    libsais_count_suffixes_32s(T, n, k, buckets);
    libsais_initialize_buckets_start_32s_1k(k, buckets);
    libsais_partial_sorting_scan_left_to_right_32s_1k_omp(T, SA, n, buckets, threads, thread_state);

    libsais_count_suffixes_32s(T, n, k, buckets);
    libsais_initialize_buckets_end_32s_1k(k, buckets);
    libsais_partial_sorting_scan_right_to_left_32s_1k_omp(T, SA, n, buckets, threads, thread_state);

    libsais_partial_sorting_gather_lms_suffixes_32s_1k_omp(SA, n, threads, thread_state);
}

static sa_sint_t libsais_renumber_lms_suffixes_8u(sa_sint_t * RESTRICT SA, sa_sint_t m, sa_sint_t name, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT SAm = &SA[m];

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 3; i < j; i += 4)
    {
        libsais_prefetchr(&SA[i + 2 * prefetch_distance]);

        libsais_prefetchw(&SAm[(SA[i + prefetch_distance + 0] & SAINT_MAX) >> 1]);
        libsais_prefetchw(&SAm[(SA[i + prefetch_distance + 1] & SAINT_MAX) >> 1]);
        libsais_prefetchw(&SAm[(SA[i + prefetch_distance + 2] & SAINT_MAX) >> 1]);
        libsais_prefetchw(&SAm[(SA[i + prefetch_distance + 3] & SAINT_MAX) >> 1]);

        sa_sint_t p0 = SA[i + 0]; SAm[(p0 & SAINT_MAX) >> 1] = name | SAINT_MIN; name += p0 < 0;
        sa_sint_t p1 = SA[i + 1]; SAm[(p1 & SAINT_MAX) >> 1] = name | SAINT_MIN; name += p1 < 0;
        sa_sint_t p2 = SA[i + 2]; SAm[(p2 & SAINT_MAX) >> 1] = name | SAINT_MIN; name += p2 < 0;
        sa_sint_t p3 = SA[i + 3]; SAm[(p3 & SAINT_MAX) >> 1] = name | SAINT_MIN; name += p3 < 0;
    }

    for (j += prefetch_distance + 3; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; SAm[(p & SAINT_MAX) >> 1] = name | SAINT_MIN; name += p < 0;
    }

    return name;
}

static fast_sint_t libsais_gather_marked_lms_suffixes(sa_sint_t * RESTRICT SA, sa_sint_t m, fast_sint_t l, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    l -= 1;

    fast_sint_t i, j;
    for (i = (fast_sint_t)m + omp_block_start + omp_block_size - 1, j = (fast_sint_t)m + omp_block_start + 3; i >= j; i -= 4)
    {
        libsais_prefetchr(&SA[i - prefetch_distance]);

        sa_sint_t s0 = SA[i - 0]; SA[l] = s0 & SAINT_MAX; l -= s0 < 0;
        sa_sint_t s1 = SA[i - 1]; SA[l] = s1 & SAINT_MAX; l -= s1 < 0;
        sa_sint_t s2 = SA[i - 2]; SA[l] = s2 & SAINT_MAX; l -= s2 < 0;
        sa_sint_t s3 = SA[i - 3]; SA[l] = s3 & SAINT_MAX; l -= s3 < 0;
    }

    for (j -= 3; i >= j; i -= 1)
    {
        sa_sint_t s = SA[i]; SA[l] = s & SAINT_MAX; l -= s < 0;
    }

    l += 1;

    return l;
}

static sa_sint_t libsais_renumber_lms_suffixes_8u_omp(sa_sint_t * RESTRICT SA, sa_sint_t m, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t name = 0;

    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (m / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : m - omp_block_start;

        if (omp_num_threads == 1)
        {
            name = libsais_renumber_lms_suffixes_8u(SA, m, 0, omp_block_start, omp_block_size);
        }
    }

    return name;
}

static void libsais_gather_marked_lms_suffixes_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t fs, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (((fast_sint_t)n >> 1) / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : ((fast_sint_t)n >> 1) - omp_block_start;

        if (omp_num_threads == 1)
        {
            libsais_gather_marked_lms_suffixes(SA, m, (fast_sint_t)n + (fast_sint_t)fs, omp_block_start, omp_block_size);
        }
    }
}

static fast_sint_t libsais_advance_nonunique_lms_suffixes(const sa_sint_t * RESTRICT SAm, fast_sint_t slots, LIBSAIS_NONUNIQUE_SUFFIX * RESTRICT suffixes, fast_sint_t count, fast_sint_t budget)
{
    fast_sint_t i;
    for (i = 0; i < count; i += 1)
    {
        fast_sint_t c = suffixes[i].cursor, s = c + 1; while (SAm[s] == 0) { s += 1; }

        suffixes[i].name = s < slots ? SAm[s] & SAINT_MAX : -1; suffixes[i].cursor = (sa_sint_t)s; budget -= 1 + ((s - c) >> 4);
    }

    return budget;
}

static fast_sint_t libsais_advance_equal_nonunique_lms_suffixes(const sa_sint_t * RESTRICT SAm, fast_sint_t slots, LIBSAIS_NONUNIQUE_SUFFIX * RESTRICT suffixes, fast_sint_t count, fast_sint_t budget, fast_sint_t limit)
{
    fast_sint_t i = count;
    while (i == count && budget >= limit)
    {
        budget = libsais_advance_nonunique_lms_suffixes(SAm, slots, suffixes, count, budget);
        for (i = 1; i < count && suffixes[i].name == suffixes[0].name; i += 1) {}
    }

    return budget;
}

static fast_sint_t libsais_sort_nonunique_lms_suffixes_pair(sa_sint_t * RESTRICT SA, const sa_sint_t * RESTRICT SAm, fast_sint_t slots, fast_sint_t group_start, fast_sint_t budget, fast_sint_t limit)
{
    sa_sint_t p0 = SA[group_start + 0] & SAINT_MAX, p1 = SA[group_start + 1] & SAINT_MAX, n0, n1;
    fast_sint_t c0 = (fast_sint_t)(p0 >> 1), c1 = (fast_sint_t)(p1 >> 1);

    do
    {
        fast_sint_t s0 = c0 + 1; while (SAm[s0] == 0) { s0 += 1; }
        fast_sint_t s1 = c1 + 1; while (SAm[s1] == 0) { s1 += 1; }

        n0 = s0 < slots ? SAm[s0] & SAINT_MAX : -1; n1 = s1 < slots ? SAm[s1] & SAINT_MAX : -1; budget -= 2 + ((s0 - c0) >> 4) + ((s1 - c1) >> 4);

        c0 = s0; c1 = s1;
    } while (n0 == n1 && budget >= limit);

    if (budget >= limit)
    {
        SA[group_start + 0] = n0 < n1 ? p0 : p1;
        SA[group_start + 1] = n0 < n1 ? p1 : p0;
    }

    return budget;
}

static fast_sint_t libsais_sort_nonunique_lms_suffixes_group(sa_sint_t * RESTRICT SA, const sa_sint_t * RESTRICT SAm, fast_sint_t slots, LIBSAIS_NONUNIQUE_SUFFIX * RESTRICT suffixes, fast_sint_t group_start, fast_sint_t group_size, fast_sint_t budget, fast_sint_t limit)
{
    if (group_size == 2) { return libsais_sort_nonunique_lms_suffixes_pair(SA, SAm, slots, group_start, budget, limit); }

    sa_sint_t * RESTRICT stack = (sa_sint_t *)(void *)&suffixes[group_size];

    fast_sint_t i, j, top = 0;
    for (i = 0; i < group_size; i += 1) { sa_sint_t p = SA[group_start + i] & SAINT_MAX; suffixes[i].cursor = p >> 1; suffixes[i].index = p; }

    budget = libsais_advance_equal_nonunique_lms_suffixes(SAm, slots, suffixes, group_size, budget, limit);

    stack[top++] = 0; stack[top++] = (sa_sint_t)group_size;
    while (top > 0 && budget >= limit)
    {
        fast_sint_t hi = stack[--top], lo = stack[--top];

        if (hi - lo == 2)
        {
            while (suffixes[lo].name == suffixes[lo + 1].name && budget >= limit) { budget = libsais_advance_nonunique_lms_suffixes(SAm, slots, &suffixes[lo], 2, budget); }
            if (suffixes[lo].name > suffixes[lo + 1].name) { LIBSAIS_NONUNIQUE_SUFFIX s = suffixes[lo]; suffixes[lo] = suffixes[lo + 1]; suffixes[lo + 1] = s; }
        }
        else if (hi - lo <= LIBSAIS_NONUNIQUE_INSERTION_SORT_SIZE)
        {
            for (i = lo + 1; i < hi; i += 1)
            {
                for (j = i; j > lo && suffixes[j - 1].name > suffixes[j].name; j -= 1) { LIBSAIS_NONUNIQUE_SUFFIX s = suffixes[j - 1]; suffixes[j - 1] = suffixes[j]; suffixes[j] = s; }
            }

            for (i = lo; i < hi; i = j)
            {
                for (j = i + 1; j < hi && suffixes[j].name == suffixes[i].name; j += 1) {}
                if (j - i > 1) { budget = libsais_advance_equal_nonunique_lms_suffixes(SAm, slots, &suffixes[i], j - i, budget, limit); stack[top++] = (sa_sint_t)i; stack[top++] = (sa_sint_t)j; }
            }
        }
        else
        {
            sa_sint_t a = suffixes[lo].name, b = suffixes[lo + ((hi - lo) >> 1)].name, c = suffixes[hi - 1].name;
            sa_sint_t x = a < b ? a : b, y = a < b ? b : a, v = c < x ? x : (c > y ? y : c);

            fast_sint_t lt = lo, gt = hi;
            for (i = lo; i < gt; )
            {
                LIBSAIS_NONUNIQUE_SUFFIX s = suffixes[i];
                if (s.name < v) { suffixes[i] = suffixes[lt]; suffixes[lt] = s; lt += 1; i += 1; }
                else if (s.name > v) { gt -= 1; suffixes[i] = suffixes[gt]; suffixes[gt] = s; }
                else { i += 1; }
            }

            if (lt - lo > 1) { budget -= lt - lo; stack[top++] = (sa_sint_t)lo; stack[top++] = (sa_sint_t)lt; }
            if (hi - gt > 1) { budget -= hi - gt; stack[top++] = (sa_sint_t)gt; stack[top++] = (sa_sint_t)hi; }
            if (gt - lt > 1) { budget = libsais_advance_equal_nonunique_lms_suffixes(SAm, slots, &suffixes[lt], gt - lt, budget, limit); stack[top++] = (sa_sint_t)lt; stack[top++] = (sa_sint_t)gt; }
        }
    }

    if (budget >= limit)
    {
        for (i = 0; i < group_size; i += 1) { SA[group_start + i] = suffixes[i].index; }
    }

    return budget;
}

static fast_sint_t libsais_sort_nonunique_lms_suffixes(sa_sint_t * RESTRICT SA, const sa_sint_t * RESTRICT SAm, fast_sint_t slots, sa_sint_t * RESTRICT records, LIBSAIS_NONUNIQUE_SUFFIX * RESTRICT suffixes, fast_sint_t capacity, fast_sint_t budget, fast_sint_t * RESTRICT deferred, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    fast_sint_t g, j, count = 0;
    for (g = omp_block_start, j = omp_block_start + omp_block_size; g < j && budget >= 0; g += 1)
    {
        if (g + LIBSAIS_NONUNIQUE_PREFETCH_GROUPS < j)
        {
            fast_sint_t p = records[2 * (g + LIBSAIS_NONUNIQUE_PREFETCH_GROUPS) + 0], q = p + records[2 * (g + LIBSAIS_NONUNIQUE_PREFETCH_GROUPS) + 1];
            for (q = q < p + LIBSAIS_NONUNIQUE_PREFETCH_MEMBERS ? q : p + LIBSAIS_NONUNIQUE_PREFETCH_MEMBERS; p < q; p += 1) { libsais_prefetchr(&SAm[((SA[p] & SAINT_MAX) >> 1) + 1]); }
        }

        fast_sint_t group_start = records[2 * g + 0], group_size = records[2 * g + 1];
        fast_sint_t limit = group_size < budget / LIBSAIS_NONUNIQUE_DEFERRED_STEPS ? budget - LIBSAIS_NONUNIQUE_DEFERRED_STEPS * group_size : 0;

        if (4 * group_size <= capacity) { budget = libsais_sort_nonunique_lms_suffixes_group(SA, SAm, slots, suffixes, group_start, group_size, budget, limit); }
        if (4 * group_size > capacity || (budget >= 0 && budget < limit)) { records[2 * g + 1] = (sa_sint_t)(-group_size); count += 1; }
    }

    *deferred = count;
    return budget;
}

static fast_sint_t libsais_gather_nonunique_lms_suffixes_8u(const sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT records, fast_sint_t capacity, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i = omp_block_start, j = omp_block_start + omp_block_size, l = 0;
    if (i > 0) { while (i < j && SA[i - 1] >= 0) { i += 1; } }

    fast_sint_t group_start = i;
    for (j -= 7; i < j && l + 10 <= capacity; i += 8)
    {
        libsais_prefetchr(&SA[i + prefetch_distance]);

        if (group_start < i || (SA[i + 0] & SA[i + 1] & SA[i + 2] & SA[i + 3] & SA[i + 4] & SA[i + 5] & SA[i + 6] & SA[i + 7]) >= 0)
        {
            sa_sint_t s0 = SA[i + 0]; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 1); l += (fast_sint_t)((s0 < 0) & (i + 0 > group_start)) << 1; group_start = s0 < 0 ? i + 1 : group_start;
            sa_sint_t s1 = SA[i + 1]; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 2); l += (fast_sint_t)((s1 < 0) & (i + 1 > group_start)) << 1; group_start = s1 < 0 ? i + 2 : group_start;
            sa_sint_t s2 = SA[i + 2]; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 3); l += (fast_sint_t)((s2 < 0) & (i + 2 > group_start)) << 1; group_start = s2 < 0 ? i + 3 : group_start;
            sa_sint_t s3 = SA[i + 3]; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 4); l += (fast_sint_t)((s3 < 0) & (i + 3 > group_start)) << 1; group_start = s3 < 0 ? i + 4 : group_start;
            sa_sint_t s4 = SA[i + 4]; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 5); l += (fast_sint_t)((s4 < 0) & (i + 4 > group_start)) << 1; group_start = s4 < 0 ? i + 5 : group_start;
            sa_sint_t s5 = SA[i + 5]; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 6); l += (fast_sint_t)((s5 < 0) & (i + 5 > group_start)) << 1; group_start = s5 < 0 ? i + 6 : group_start;
            sa_sint_t s6 = SA[i + 6]; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 7); l += (fast_sint_t)((s6 < 0) & (i + 6 > group_start)) << 1; group_start = s6 < 0 ? i + 7 : group_start;
            sa_sint_t s7 = SA[i + 7]; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 8); l += (fast_sint_t)((s7 < 0) & (i + 7 > group_start)) << 1; group_start = s7 < 0 ? i + 8 : group_start;
        }
        else
        {
            group_start = i + 8;
        }
    }

    for (j += 7; i < j && l + 2 <= capacity; i += 1)
    {
        sa_sint_t s = SA[i]; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 1); l += (fast_sint_t)((s < 0) & (i > group_start)) << 1; group_start = s < 0 ? i + 1 : group_start;
    }

    if (i < j) { return -1; }

    if (group_start < i)
    {
        while (SA[i] >= 0) { i += 1; }

        if (l + 2 > capacity) { return -1; }
        records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start + 1); l += 2;
    }

    return l >> 1;
}

static fast_sint_t libsais_gather_nonunique_lms_suffixes_32s(const sa_sint_t * RESTRICT SA, sa_sint_t m, sa_sint_t * RESTRICT records, fast_sint_t capacity, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    const sa_sint_t * RESTRICT SAm = &SA[m];

    fast_sint_t i = omp_block_start, j = omp_block_start + omp_block_size, l = 0;
    sa_sint_t p = i > 0 ? SAm[SA[i - 1] >> 1] & SAINT_MAX : -1;
    if (i > 0) { while (i < j && (SAm[SA[i] >> 1] & SAINT_MAX) == p) { i += 1; } }

    fast_sint_t group_start = i;
    for (j -= prefetch_distance + 3; i < j && l + 6 <= capacity; i += 4)
    {
        libsais_prefetchr(&SA[i + 2 * prefetch_distance]);

        libsais_prefetchr(&SAm[SA[i + prefetch_distance + 0] >> 1]);
        libsais_prefetchr(&SAm[SA[i + prefetch_distance + 1] >> 1]);
        libsais_prefetchr(&SAm[SA[i + prefetch_distance + 2] >> 1]);
        libsais_prefetchr(&SAm[SA[i + prefetch_distance + 3] >> 1]);

        sa_sint_t q0 = SAm[SA[i + 0] >> 1] & SAINT_MAX; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i + 0 - group_start); l += (fast_sint_t)((q0 != p) & (i + 0 - group_start > 1)) << 1; group_start = q0 != p ? i + 0 : group_start; p = q0;
        sa_sint_t q1 = SAm[SA[i + 1] >> 1] & SAINT_MAX; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i + 1 - group_start); l += (fast_sint_t)((q1 != p) & (i + 1 - group_start > 1)) << 1; group_start = q1 != p ? i + 1 : group_start; p = q1;
        sa_sint_t q2 = SAm[SA[i + 2] >> 1] & SAINT_MAX; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i + 2 - group_start); l += (fast_sint_t)((q2 != p) & (i + 2 - group_start > 1)) << 1; group_start = q2 != p ? i + 2 : group_start; p = q2;
        sa_sint_t q3 = SAm[SA[i + 3] >> 1] & SAINT_MAX; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i + 3 - group_start); l += (fast_sint_t)((q3 != p) & (i + 3 - group_start > 1)) << 1; group_start = q3 != p ? i + 3 : group_start; p = q3;
    }

    for (j += prefetch_distance + 3; i < j && l + 2 <= capacity; i += 1)
    {
        sa_sint_t q = SAm[SA[i] >> 1] & SAINT_MAX; records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start); l += (fast_sint_t)((q != p) & (i - group_start > 1)) << 1; group_start = q != p ? i : group_start; p = q;
    }

    if (i < j) { return -1; }

    if (group_start < j)
    {
        while (i < m && (SAm[SA[i] >> 1] & SAINT_MAX) == p) { i += 1; }

        if (i - group_start > 1)
        {
            if (l + 2 > capacity) { return -1; }
            records[l + 0] = (sa_sint_t)group_start; records[l + 1] = (sa_sint_t)(i - group_start); l += 2;
        }
    }

    return l >> 1;
}

static fast_sint_t libsais_gather_nonunique_lms_suffixes_omp(sa_sint_t * RESTRICT SA, sa_sint_t m, sa_sint_t * RESTRICT records, fast_sint_t capacity, sa_sint_t marked, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    fast_sint_t groups = 0;

    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (m / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : m - omp_block_start;

        if (omp_num_threads == 1)
        {
            groups = marked
                ? libsais_gather_nonunique_lms_suffixes_8u(SA, records, capacity, omp_block_start, omp_block_size)
                : libsais_gather_nonunique_lms_suffixes_32s(SA, m, records, capacity, omp_block_start, omp_block_size);
        }
    }

    return groups;
}

static void libsais_rank_nonunique_lms_suffixes(sa_sint_t * RESTRICT SA, sa_sint_t m, const sa_sint_t * RESTRICT records, fast_sint_t groups, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT SAm = &SA[m];

    fast_sint_t lo = 0, hi = groups;
    while (lo < hi)
    {
        fast_sint_t mid = lo + ((hi - lo) >> 1), size = records[2 * mid + 1] > 0 ? records[2 * mid + 1] : -records[2 * mid + 1];
        if ((fast_sint_t)records[2 * mid + 0] + size <= omp_block_start) { lo = mid + 1; } else { hi = mid; }
    }

    fast_sint_t g, i = omp_block_start, j = omp_block_start + omp_block_size;
    for (g = lo; g <= groups && i < j; g += 1)
    {
        if (g == groups || records[2 * g + 1] < 0)
        {
            fast_sint_t group_start = g < groups ? (fast_sint_t)records[2 * g + 0] : j, group_end = g < groups ? group_start - (fast_sint_t)records[2 * g + 1] : j;

            for (; i < (group_start < j ? group_start : j); i += 1)
            {
                if (i + prefetch_distance < j) { libsais_prefetchw(&SAm[(SA[i + prefetch_distance] & SAINT_MAX) >> 1]); }
                SAm[(SA[i] & SAINT_MAX) >> 1] = (sa_sint_t)(i + 1) | SAINT_MIN;
            }

            for (; i < (group_end < j ? group_end : j); i += 1) { SAm[(SA[i] & SAINT_MAX) >> 1] = (sa_sint_t)(group_start + 1) | SAINT_MIN; }
        }
    }
}

static void libsais_rank_nonunique_lms_suffixes_omp(sa_sint_t * RESTRICT SA, sa_sint_t m, const sa_sint_t * RESTRICT records, fast_sint_t groups, sa_sint_t threads)
{
    {
        UNUSED(threads);

        fast_sint_t omp_block_start   = 0;
        fast_sint_t omp_block_size    = m;
        libsais_rank_nonunique_lms_suffixes(SA, m, records, groups, omp_block_start, omp_block_size);
    }
}

static void libsais_rename_nonunique_lms_suffixes(sa_sint_t * RESTRICT SA, sa_sint_t m, const sa_sint_t * RESTRICT records, fast_sint_t groups, sa_sint_t marked)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT SAm = &SA[m];

    fast_sint_t i, g = 0, ties = 0;
    for (i = 0; i < m; i += 1)
    {
        if (i + prefetch_distance < m) { libsais_prefetchw(&SAm[(SA[i + prefetch_distance] & SAINT_MAX) >> 1]); }

        fast_sint_t group_start = g < groups ? (fast_sint_t)records[2 * g + 0] : m, group_size = g < groups ? (fast_sint_t)records[2 * g + 1] : 1;
        if (i < group_start)
        {
            sa_sint_t name = (sa_sint_t)(i - ties); SAm[(SA[i] & SAINT_MAX) >> 1] = marked ? name | SAINT_MIN : (name + 1) | SAINT_MIN;
        }
        else
        {
            sa_sint_t name = (sa_sint_t)(group_start - ties); SAm[(SA[i] & SAINT_MAX) >> 1] = marked ? name | SAINT_MIN : name + 1;
            if (i == group_start + group_size - 1) { ties += group_size - 1; g += 1; }
        }
    }
}

static sa_sint_t libsais_sample_nonunique_lms_suffixes(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t marked, fast_sint_t limit)
{
    fast_sint_t slots = (fast_sint_t)n >> 1, samples = ((fast_sint_t)m >> 7) < LIBSAIS_NONUNIQUE_SAMPLES ? ((fast_sint_t)m >> 7) : LIBSAIS_NONUNIQUE_SAMPLES;
    fast_sint_t stride = samples > 0 ? ((fast_sint_t)m - 1) / samples : 0, steps = 0, scanned = 0, i;

    sa_sint_t * RESTRICT SAm = &SA[m]; SAm[slots] = SAINT_MIN;

    for (i = 0; i < samples * stride && scanned <= (fast_sint_t)m && 8 * steps <= limit * samples; i += stride)
    {
        sa_sint_t p0 = SA[i] & SAINT_MAX, p1 = SA[i + 1] & SAINT_MAX;

        if (marked ? SA[i] >= 0 : (SAm[p0 >> 1] & SAINT_MAX) == (SAm[p1 >> 1] & SAINT_MAX))
        {
            fast_sint_t c0 = (fast_sint_t)(p0 >> 1), c1 = (fast_sint_t)(p1 >> 1), t = 0; sa_sint_t n0, n1;

            do
            {
                fast_sint_t s0 = c0 + 1; while (SAm[s0] == 0) { s0 += 1; }
                fast_sint_t s1 = c1 + 1; while (SAm[s1] == 0) { s1 += 1; }

                n0 = s0 < slots ? SAm[s0] & SAINT_MAX : -1; n1 = s1 < slots ? SAm[s1] & SAINT_MAX : -1;
                scanned += (s0 - c0) + (s1 - c1); c0 = s0; c1 = s1; t += 1;
            } while (n0 == n1 && t < LIBSAIS_NONUNIQUE_DEFERRED_STEPS);

            steps += t;
        }
    }

    return scanned <= (fast_sint_t)m && 8 * steps <= limit * samples;
}

static sa_sint_t libsais_sort_nonunique_lms_suffixes_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t name, sa_sint_t * RESTRICT records, fast_sint_t groups, sa_sint_t marked, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    fast_sint_t slots = (fast_sint_t)n >> 1, budget = LIBSAIS_NONUNIQUE_BUDGET_STEPS * (fast_sint_t)m, deferred = 0;
    fast_sint_t capacity = (fast_sint_t)n - (fast_sint_t)m - slots - 1 - 2 * groups;

    sa_sint_t * RESTRICT SAm = &SA[m]; SAm[slots] = SAINT_MIN;
    sa_sint_t * RESTRICT scratch = &records[2 * groups];

    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (groups / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : groups - omp_block_start;

        if (omp_num_threads == 1)
        {
            budget = libsais_sort_nonunique_lms_suffixes(SA, SAm, slots, records, (LIBSAIS_NONUNIQUE_SUFFIX *)(void *)scratch, capacity, budget, &deferred, omp_block_start, omp_block_size);
        }
    }

    if (budget < 0) { return name; }
    if (deferred == 0) { return m; }

    libsais_rank_nonunique_lms_suffixes_omp(SA, m, records, groups, threads);

    fast_sint_t g;
    for (g = 0; g < groups && budget >= 0; g += 1)
    {
        if (records[2 * g + 1] < 0)
        {
            fast_sint_t group_start = records[2 * g + 0], group_size = -(fast_sint_t)records[2 * g + 1];
            records[2 * g + 1] = (sa_sint_t)group_size;

            budget = 4 * group_size <= capacity ? libsais_sort_nonunique_lms_suffixes_group(SA, SAm, slots, (LIBSAIS_NONUNIQUE_SUFFIX *)(void *)scratch, group_start, group_size, budget, 0) : -1;

            if (budget >= 0)
            {
                fast_sint_t i; for (i = 0; i < group_size; i += 1) { SAm[(SA[group_start + i] & SAINT_MAX) >> 1] = (sa_sint_t)(group_start + i + 1) | SAINT_MIN; }
            }
        }
    }

    for (; g < groups; g += 1) { if (records[2 * g + 1] < 0) { records[2 * g + 1] = -records[2 * g + 1]; } }

    if (budget >= 0) { return m; }

    libsais_rename_nonunique_lms_suffixes(SA, m, records, groups, marked);
    return name;
}

static sa_sint_t libsais_resolve_nonunique_lms_suffixes_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t name, sa_sint_t marked, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    fast_sint_t slots = (fast_sint_t)n >> 1, ties = (fast_sint_t)m - (fast_sint_t)name, limit = threads > 1 ? ((fast_sint_t)m < 262144 ? 6 : 5) : 4;

    if (ties > 0 && (fast_sint_t)m + slots + 1 <= (fast_sint_t)n && (ties <= ((fast_sint_t)m >> 3) + ((fast_sint_t)m >> 4) || (ties <= ((fast_sint_t)m >> 3) * limit && libsais_sample_nonunique_lms_suffixes(SA, n, m, marked, limit))))
    {
        sa_sint_t * RESTRICT records = &SA[(fast_sint_t)m + slots + 1];

        fast_sint_t groups = libsais_gather_nonunique_lms_suffixes_omp(SA, m, records, (fast_sint_t)n - (fast_sint_t)m - slots - 1, marked, threads, thread_state);
        if (groups >= 0) { name = libsais_sort_nonunique_lms_suffixes_omp(SA, n, m, name, records, groups, marked, threads, thread_state); }
    }

    return name;
}

static sa_sint_t libsais_renumber_and_gather_lms_suffixes_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t fs, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    memset(&SA[m], 0, ((size_t)n >> 1) * sizeof(sa_sint_t));

    sa_sint_t name = libsais_renumber_lms_suffixes_8u_omp(SA, m, threads, thread_state);
    name = libsais_resolve_nonunique_lms_suffixes_omp(SA, n, m, name, 1, threads, thread_state);
    if (name < m)
    {
        libsais_gather_marked_lms_suffixes_omp(SA, n, m, fs, threads, thread_state);
    }
    else
    {
        fast_sint_t i; for (i = 0; i < m; i += 1) { SA[i] &= SAINT_MAX; }
    }

    return name;
}

static sa_sint_t libsais_renumber_distinct_lms_suffixes_32s_4k(sa_sint_t * RESTRICT SA, sa_sint_t m, sa_sint_t name, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT SAm = &SA[m];

    fast_sint_t i, j; sa_sint_t p0, p1, p2, p3 = 0;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 3; i < j; i += 4)
    {
        libsais_prefetchw(&SA[i + 2 * prefetch_distance]);

        libsais_prefetchw(&SAm[(SA[i + prefetch_distance + 0] & SAINT_MAX) >> 1]);
        libsais_prefetchw(&SAm[(SA[i + prefetch_distance + 1] & SAINT_MAX) >> 1]);
        libsais_prefetchw(&SAm[(SA[i + prefetch_distance + 2] & SAINT_MAX) >> 1]);
        libsais_prefetchw(&SAm[(SA[i + prefetch_distance + 3] & SAINT_MAX) >> 1]);

        p0 = SA[i + 0]; SAm[(SA[i + 0] = p0 & SAINT_MAX) >> 1] = name | (p0 & p3 & SAINT_MIN); name += p0 < 0;
        p1 = SA[i + 1]; SAm[(SA[i + 1] = p1 & SAINT_MAX) >> 1] = name | (p1 & p0 & SAINT_MIN); name += p1 < 0;
        p2 = SA[i + 2]; SAm[(SA[i + 2] = p2 & SAINT_MAX) >> 1] = name | (p2 & p1 & SAINT_MIN); name += p2 < 0;
        p3 = SA[i + 3]; SAm[(SA[i + 3] = p3 & SAINT_MAX) >> 1] = name | (p3 & p2 & SAINT_MIN); name += p3 < 0;
    }

    for (j += prefetch_distance + 3; i < j; i += 1)
    {
        p2 = p3; p3 = SA[i]; SAm[(SA[i] = p3 & SAINT_MAX) >> 1] = name | (p3 & p2 & SAINT_MIN); name += p3 < 0;
    }

    return name;
}

static void libsais_mark_distinct_lms_suffixes_32s(sa_sint_t * RESTRICT SA, sa_sint_t m, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j; sa_sint_t p0, p1, p2, p3, mask = SAINT_MAX;
    for (i = (fast_sint_t)m + omp_block_start, j = (fast_sint_t)m + omp_block_start + omp_block_size - 3; i < j; i += 4)
    {
        libsais_prefetchw(&SA[i + prefetch_distance]);

        p0 = SA[i + 0]; SA[i + 0] = p0 & mask; mask = (p0 != 0) ? (p0 | SAINT_MAX) : mask;
        p1 = SA[i + 1]; SA[i + 1] = p1 & mask; mask = (p1 != 0) ? (p1 | SAINT_MAX) : mask;
        p2 = SA[i + 2]; SA[i + 2] = p2 & mask; mask = (p2 != 0) ? (p2 | SAINT_MAX) : mask;
        p3 = SA[i + 3]; SA[i + 3] = p3 & mask; mask = (p3 != 0) ? (p3 | SAINT_MAX) : mask;
    }

    for (j += 3; i < j; i += 1)
    {
        p3 = SA[i]; SA[i] = p3 & mask; mask = (p3 != 0) ? (p3 | SAINT_MAX) : mask;
    }
}

static void libsais_clamp_lms_suffixes_length_32s(sa_sint_t * RESTRICT SA, sa_sint_t m, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT SAm = &SA[m];

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - 3; i < j; i += 4)
    {
        libsais_prefetchw(&SAm[i + prefetch_distance]);

        SAm[i + 0] = (SAm[i + 0] < 0 ? SAm[i + 0] : 0) & SAINT_MAX;
        SAm[i + 1] = (SAm[i + 1] < 0 ? SAm[i + 1] : 0) & SAINT_MAX;
        SAm[i + 2] = (SAm[i + 2] < 0 ? SAm[i + 2] : 0) & SAINT_MAX;
        SAm[i + 3] = (SAm[i + 3] < 0 ? SAm[i + 3] : 0) & SAINT_MAX;
    }

    for (j += 3; i < j; i += 1)
    {
        SAm[i] = (SAm[i] < 0 ? SAm[i] : 0) & SAINT_MAX;
    }
}

static sa_sint_t libsais_renumber_distinct_lms_suffixes_32s_4k_omp(sa_sint_t * RESTRICT SA, sa_sint_t m, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t name = 0;

    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (m / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : m - omp_block_start;

        if (omp_num_threads == 1)
        {
            name = libsais_renumber_distinct_lms_suffixes_32s_4k(SA, m, 1, omp_block_start, omp_block_size);
        }
    }

    return name - 1;
}

static void libsais_mark_distinct_lms_suffixes_32s_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t threads)
{
    {
        UNUSED(threads);

        fast_sint_t omp_block_start   = 0;
        fast_sint_t omp_block_size    = (fast_sint_t)n >> 1;
        libsais_mark_distinct_lms_suffixes_32s(SA, m, omp_block_start, omp_block_size);
    }
}

static void libsais_clamp_lms_suffixes_length_32s_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t threads)
{
    {
        UNUSED(threads);

        fast_sint_t omp_block_start   = 0;
        fast_sint_t omp_block_size    = (fast_sint_t)n >> 1;
        libsais_clamp_lms_suffixes_length_32s(SA, m, omp_block_start, omp_block_size);
    }
}

static sa_sint_t libsais_renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    memset(&SA[m], 0, ((size_t)n >> 1) * sizeof(sa_sint_t));

    sa_sint_t name = libsais_renumber_distinct_lms_suffixes_32s_4k_omp(SA, m, threads, thread_state);
    name = libsais_resolve_nonunique_lms_suffixes_omp(SA, n, m, name, 0, threads, thread_state);
    if (name < m)
    {
        libsais_mark_distinct_lms_suffixes_32s_omp(SA, n, m, threads);
    }

    return name;
}

static sa_sint_t libsais_renumber_and_mark_distinct_lms_suffixes_32s_1k_omp(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT SAm = &SA[m];

    {
        libsais_gather_lms_suffixes_32s(T, SA, n);

        memset(&SA[m], 0, ((size_t)n - (size_t)m - (size_t)m) * sizeof(sa_sint_t));

        fast_sint_t i, j;
        for (i = (fast_sint_t)n - (fast_sint_t)m, j = (fast_sint_t)n - 1 - prefetch_distance - 3; i < j; i += 4)
        {
            libsais_prefetchr(&SA[i + 2 * prefetch_distance]);

            libsais_prefetchw(&SAm[((sa_uint_t)SA[i + prefetch_distance + 0]) >> 1]);
            libsais_prefetchw(&SAm[((sa_uint_t)SA[i + prefetch_distance + 1]) >> 1]);
            libsais_prefetchw(&SAm[((sa_uint_t)SA[i + prefetch_distance + 2]) >> 1]);
            libsais_prefetchw(&SAm[((sa_uint_t)SA[i + prefetch_distance + 3]) >> 1]);

            SAm[((sa_uint_t)SA[i + 0]) >> 1] = SA[i + 1] - SA[i + 0] + 1 + SAINT_MIN;
            SAm[((sa_uint_t)SA[i + 1]) >> 1] = SA[i + 2] - SA[i + 1] + 1 + SAINT_MIN;
            SAm[((sa_uint_t)SA[i + 2]) >> 1] = SA[i + 3] - SA[i + 2] + 1 + SAINT_MIN;
            SAm[((sa_uint_t)SA[i + 3]) >> 1] = SA[i + 4] - SA[i + 3] + 1 + SAINT_MIN;
        }

        for (j += prefetch_distance + 3; i < j; i += 1)
        {
            SAm[((sa_uint_t)SA[i]) >> 1] = SA[i + 1] - SA[i] + 1 + SAINT_MIN;
        }

        SAm[((sa_uint_t)SA[n - 1]) >> 1] = 1 + SAINT_MIN;
    }

    {
        libsais_clamp_lms_suffixes_length_32s_omp(SA, n, m, threads);
    }

    sa_sint_t name = 1;

    {
        fast_sint_t i, j, p = SA[0], plen = SAm[p >> 1]; sa_sint_t pdiff = SAINT_MIN;
        for (i = 1, j = m - prefetch_distance - 1; i < j; i += 2)
        {
            libsais_prefetchr(&SA[i + 2 * prefetch_distance]);
            
            libsais_prefetchw(&SAm[((sa_uint_t)SA[i + prefetch_distance + 0]) >> 1]); libsais_prefetchr(&T[((sa_uint_t)SA[i + prefetch_distance + 0])]);
            libsais_prefetchw(&SAm[((sa_uint_t)SA[i + prefetch_distance + 1]) >> 1]); libsais_prefetchr(&T[((sa_uint_t)SA[i + prefetch_distance + 1])]);

            fast_sint_t q = SA[i + 0], qlen = SAm[q >> 1]; sa_sint_t qdiff = SAINT_MIN;
            if (plen == qlen) { fast_sint_t l = 0; do { if (T[p + l] != T[q + l]) { break; } } while (++l < qlen); qdiff = (sa_sint_t)(l - qlen) & SAINT_MIN; }
            SAm[p >> 1] = name | (pdiff & qdiff); name += (qdiff < 0);

            p = SA[i + 1]; plen = SAm[p >> 1]; pdiff = SAINT_MIN;
            if (qlen == plen) { fast_sint_t l = 0; do { if (T[q + l] != T[p + l]) { break; } } while (++l < plen); pdiff = (sa_sint_t)(l - plen) & SAINT_MIN; }
            SAm[q >> 1] = name | (qdiff & pdiff); name += (pdiff < 0);
        }

        for (j += prefetch_distance + 1; i < j; i += 1)
        {
            fast_sint_t q = SA[i], qlen = SAm[q >> 1]; sa_sint_t qdiff = SAINT_MIN;
            if (plen == qlen) { fast_sint_t l = 0; do { if (T[p + l] != T[q + l]) { break; } } while (++l < plen); qdiff = (sa_sint_t)(l - plen) & SAINT_MIN; }
            SAm[p >> 1] = name | (pdiff & qdiff); name += (qdiff < 0);

            p = q; plen = qlen; pdiff = qdiff;
        }

        SAm[p >> 1] = name | pdiff; name++;
    }

    name = libsais_resolve_nonunique_lms_suffixes_omp(SA, n, m, name - 1, 0, threads, thread_state) + 1;

    if (name <= m)
    {
        libsais_mark_distinct_lms_suffixes_32s_omp(SA, n, m, threads);
    }

    return name - 1;
}

static void libsais_reconstruct_lms_suffixes(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    const sa_sint_t * RESTRICT SAnm = &SA[n - m];

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 3; i < j; i += 4)
    {
        libsais_prefetchw(&SA[i + 2 * prefetch_distance]);

        libsais_prefetchr(&SAnm[SA[i + prefetch_distance + 0]]);
        libsais_prefetchr(&SAnm[SA[i + prefetch_distance + 1]]);
        libsais_prefetchr(&SAnm[SA[i + prefetch_distance + 2]]);
        libsais_prefetchr(&SAnm[SA[i + prefetch_distance + 3]]);

        SA[i + 0] = SAnm[SA[i + 0]];
        SA[i + 1] = SAnm[SA[i + 1]];
        SA[i + 2] = SAnm[SA[i + 2]];
        SA[i + 3] = SAnm[SA[i + 3]];
    }

    for (j += prefetch_distance + 3; i < j; i += 1)
    {
        SA[i] = SAnm[SA[i]];
    }
}

static void libsais_reconstruct_lms_suffixes_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t threads)
{
    {
        UNUSED(threads);

        fast_sint_t omp_block_start   = 0;
        fast_sint_t omp_block_size    = m;

        libsais_reconstruct_lms_suffixes(SA, n, m, omp_block_start, omp_block_size);
    }
}

static void libsais_place_lms_suffixes_interval_8u(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t flags, sa_sint_t * RESTRICT buckets)
{
    if (flags & LIBSAIS_FLAGS_GSA) { buckets[7 * ALPHABET_SIZE]--; }

    {
        const sa_sint_t * RESTRICT bucket_end = &buckets[7 * ALPHABET_SIZE];

        fast_sint_t c, j = n;
        for (c = ALPHABET_SIZE - 2; c >= 0; --c)
        {
            fast_sint_t l = (fast_sint_t)buckets[BUCKETS_INDEX2(c, 1) + BUCKETS_INDEX2(1, 0)] - (fast_sint_t)buckets[BUCKETS_INDEX2(c, 1)];
            if (l > 0)
            {
                fast_sint_t i = bucket_end[c];
                if (j - i > 0)
                {
                    memset(&SA[i], 0, (size_t)(j - i) * sizeof(sa_sint_t));
                }

                memmove(&SA[j = (i - l)], &SA[m -= (sa_sint_t)l], (size_t)l * sizeof(sa_sint_t));
            }
        }

        memset(&SA[0], 0, (size_t)j * sizeof(sa_sint_t));
    }

    if (flags & LIBSAIS_FLAGS_GSA) { buckets[7 * ALPHABET_SIZE]++; }
}

#if defined(__GNUC__) || defined(__clang__)
    #define libsais_ctz64(x) ((fast_sint_t)__builtin_ctzll((unsigned long long)(x)))
#elif defined(_M_X64) || defined(_M_ARM64)
    static fast_sint_t libsais_ctz64(uint64_t x) { unsigned long index; _BitScanForward64(&index, x); return (fast_sint_t)index; }
#else
    static fast_sint_t libsais_ctz64(uint64_t x) { unsigned long index; if ((uint32_t)x != 0) { _BitScanForward(&index, (unsigned long)(uint32_t)x); return (fast_sint_t)index; } _BitScanForward(&index, (unsigned long)(uint32_t)(x >> 32)); return (fast_sint_t)index + 32; }
#endif

#define LIBSAIS_PLACE_CHUNK_SIZE        (16)

static fast_sint_t libsais_place_lms_suffixes_bucket_32s(sa_sint_t * RESTRICT SA, fast_sint_t i, fast_sint_t j, fast_sint_t l, fast_sint_t m)
{
    if ((((fast_uint_t)(j - i)) | ((fast_uint_t)l)) < (fast_uint_t)LIBSAIS_PLACE_CHUNK_SIZE && i - m >= LIBSAIS_PLACE_CHUNK_SIZE && m >= LIBSAIS_PLACE_CHUNK_SIZE)
    {
        sa_sint_t chunk[LIBSAIS_PLACE_CHUNK_SIZE];

        memcpy(chunk, &SA[m - LIBSAIS_PLACE_CHUNK_SIZE], sizeof(chunk));
        memset(&SA[j - LIBSAIS_PLACE_CHUNK_SIZE], 0, sizeof(chunk));
        memcpy(&SA[i - LIBSAIS_PLACE_CHUNK_SIZE], chunk, sizeof(chunk));
    }
    else
    {
        if (j - i > 0)
        {
            memset(&SA[i], 0, (size_t)(j - i) * sizeof(sa_sint_t));
        }

        memmove(&SA[i - l], &SA[m - l], (size_t)l * sizeof(sa_sint_t));
    }

    return i - l;
}

static fast_sint_t libsais_place_lms_suffixes_gap_32s(sa_sint_t * RESTRICT SA, fast_sint_t bucket_end, fast_sint_t l, fast_sint_t i)
{
    if (l - bucket_end < LIBSAIS_PLACE_CHUNK_SIZE && l - LIBSAIS_PLACE_CHUNK_SIZE >= i)
    {
        memset(&SA[l - LIBSAIS_PLACE_CHUNK_SIZE], 0, LIBSAIS_PLACE_CHUNK_SIZE * sizeof(sa_sint_t));
    }
    else
    {
        memset(&SA[bucket_end], 0, (size_t)(l - bucket_end) * sizeof(sa_sint_t));
    }

    return bucket_end;
}

static void libsais_place_lms_suffixes_interval_32s_4k(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t m, const sa_sint_t * RESTRICT buckets)
{
    const sa_sint_t * RESTRICT bucket_end = &buckets[3 * (fast_sint_t)k];

    fast_sint_t c, j = n;
    for (c = (fast_sint_t)k - 2; c >= 0; c -= 64)
    {
        fast_sint_t s, group_end = c >= 63 ? c - 63 : 0; uint64_t mask = 0;
        for (s = c; s >= group_end; --s) { mask |= (uint64_t)((fast_sint_t)buckets[BUCKETS_INDEX2(s, 1) + BUCKETS_INDEX2(1, 0)] - (fast_sint_t)buckets[BUCKETS_INDEX2(s, 1)] > 0) << (c - s); }

        while (mask != 0)
        {
            s = c - libsais_ctz64(mask); mask &= mask - 1;

            fast_sint_t l = (fast_sint_t)buckets[BUCKETS_INDEX2(s, 1) + BUCKETS_INDEX2(1, 0)] - (fast_sint_t)buckets[BUCKETS_INDEX2(s, 1)];
            j = libsais_place_lms_suffixes_bucket_32s(SA, bucket_end[s], j, l, m); m -= (sa_sint_t)l;
        }
    }

    memset(&SA[0], 0, (size_t)j * sizeof(sa_sint_t));
}

static void libsais_place_lms_suffixes_interval_32s_2k(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t m, const sa_sint_t * RESTRICT buckets)
{
    fast_sint_t c, j = n;
    for (c = (fast_sint_t)k - 2; c >= 0; c -= 64)
    {
        fast_sint_t s, group_end = c >= 63 ? c - 63 : 0; uint64_t mask = 0;
        for (s = c; s >= group_end; --s) { mask |= (uint64_t)((fast_sint_t)buckets[BUCKETS_INDEX2(s, 1) + BUCKETS_INDEX2(1, 0)] - (fast_sint_t)buckets[BUCKETS_INDEX2(s, 1)] > 0) << (c - s); }

        while (mask != 0)
        {
            s = c - libsais_ctz64(mask); mask &= mask - 1;

            fast_sint_t l = (fast_sint_t)buckets[BUCKETS_INDEX2(s, 1) + BUCKETS_INDEX2(1, 0)] - (fast_sint_t)buckets[BUCKETS_INDEX2(s, 1)];
            j = libsais_place_lms_suffixes_bucket_32s(SA, buckets[BUCKETS_INDEX2(s, 0)], j, l, m); m -= (sa_sint_t)l;
        }
    }

    memset(&SA[0], 0, (size_t)j * sizeof(sa_sint_t));
}

static void libsais_place_lms_suffixes_interval_32s_1k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t k, sa_sint_t m, sa_sint_t * RESTRICT buckets)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t c = k - 1; fast_sint_t i, l = buckets[c];
    for (i = (fast_sint_t)m - 1; i >= prefetch_distance + 3; i -= 4)
    {
        libsais_prefetchr(&SA[i - 2 * prefetch_distance]);

        libsais_prefetchr(&T[SA[i - prefetch_distance - 0]]);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 1]]);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 2]]);
        libsais_prefetchr(&T[SA[i - prefetch_distance - 3]]);

        sa_sint_t p0 = SA[i - 0]; if (T[p0] != c) { c = T[p0]; l = libsais_place_lms_suffixes_gap_32s(SA, buckets[c], l, i - 0); } SA[--l] = p0;
        sa_sint_t p1 = SA[i - 1]; if (T[p1] != c) { c = T[p1]; l = libsais_place_lms_suffixes_gap_32s(SA, buckets[c], l, i - 1); } SA[--l] = p1;
        sa_sint_t p2 = SA[i - 2]; if (T[p2] != c) { c = T[p2]; l = libsais_place_lms_suffixes_gap_32s(SA, buckets[c], l, i - 2); } SA[--l] = p2;
        sa_sint_t p3 = SA[i - 3]; if (T[p3] != c) { c = T[p3]; l = libsais_place_lms_suffixes_gap_32s(SA, buckets[c], l, i - 3); } SA[--l] = p3;
    }

    for (; i >= 0; i -= 1)
    {
        sa_sint_t p = SA[i]; if (T[p] != c) { c = T[p]; l = libsais_place_lms_suffixes_gap_32s(SA, buckets[c], l, i); } SA[--l] = p;
    }

    memset(&SA[0], 0, (size_t)l * sizeof(sa_sint_t));
}

static void libsais_place_lms_suffixes_histogram_32s_6k(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t m, const sa_sint_t * RESTRICT buckets)
{
    const sa_sint_t * RESTRICT bucket_end = &buckets[5 * (fast_sint_t)k];

    fast_sint_t c, j = n;
    for (c = (fast_sint_t)k - 2; c >= 0; c -= 64)
    {
        fast_sint_t s, group_end = c >= 63 ? c - 63 : 0; uint64_t mask = 0;
        for (s = c; s >= group_end; --s) { mask |= (uint64_t)((fast_sint_t)buckets[BUCKETS_INDEX4(s, 1)] > 0) << (c - s); }

        while (mask != 0)
        {
            s = c - libsais_ctz64(mask); mask &= mask - 1;

            fast_sint_t l = (fast_sint_t)buckets[BUCKETS_INDEX4(s, 1)];
            j = libsais_place_lms_suffixes_bucket_32s(SA, bucket_end[s], j, l, m); m -= (sa_sint_t)l;
        }
    }

    memset(&SA[0], 0, (size_t)j * sizeof(sa_sint_t));
}

static void libsais_place_lms_suffixes_histogram_32s_4k(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t m, const sa_sint_t * RESTRICT buckets)
{
    const sa_sint_t * RESTRICT bucket_end = &buckets[3 * (fast_sint_t)k];

    fast_sint_t c, j = n;
    for (c = (fast_sint_t)k - 2; c >= 0; c -= 64)
    {
        fast_sint_t s, group_end = c >= 63 ? c - 63 : 0; uint64_t mask = 0;
        for (s = c; s >= group_end; --s) { mask |= (uint64_t)((fast_sint_t)buckets[BUCKETS_INDEX2(s, 1)] > 0) << (c - s); }

        while (mask != 0)
        {
            s = c - libsais_ctz64(mask); mask &= mask - 1;

            fast_sint_t l = (fast_sint_t)buckets[BUCKETS_INDEX2(s, 1)];
            j = libsais_place_lms_suffixes_bucket_32s(SA, bucket_end[s], j, l, m); m -= (sa_sint_t)l;
        }
    }

    memset(&SA[0], 0, (size_t)j * sizeof(sa_sint_t));
}

static void libsais_place_lms_suffixes_histogram_32s_2k(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t m, const sa_sint_t * RESTRICT buckets)
{
    fast_sint_t c, j = n;
    for (c = (fast_sint_t)k - 2; c >= 0; c -= 64)
    {
        fast_sint_t s, group_end = c >= 63 ? c - 63 : 0; uint64_t mask = 0;
        for (s = c; s >= group_end; --s) { mask |= (uint64_t)((fast_sint_t)buckets[BUCKETS_INDEX2(s, 1)] > 0) << (c - s); }

        while (mask != 0)
        {
            s = c - libsais_ctz64(mask); mask &= mask - 1;

            fast_sint_t l = (fast_sint_t)buckets[BUCKETS_INDEX2(s, 1)];
            j = libsais_place_lms_suffixes_bucket_32s(SA, buckets[BUCKETS_INDEX2(s, 0)], j, l, m); m -= (sa_sint_t)l;
        }
    }

    memset(&SA[0], 0, (size_t)j * sizeof(sa_sint_t));
}

static void libsais_final_bwt_scan_left_to_right_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 1; i < j; i += 2)
    {
        libsais_prefetchw(&SA[i + 2 * prefetch_distance]);

        sa_sint_t s0 = SA[i + prefetch_distance + 0]; const uint8_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i + prefetch_distance + 1]; const uint8_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i + 0]; if (p0 > 0) { p0--; SA[i + 0] = T[p0] | SAINT_MIN; SA[induction_bucket[T[p0]]++] = p0 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p0 - (p0 > 0))] < T[p0]) << (SAINT_BIT - 1)); } else { SA[i + 0] = p0 & SAINT_MAX; }
        sa_sint_t p1 = SA[i + 1]; if (p1 > 0) { p1--; SA[i + 1] = T[p1] | SAINT_MIN; SA[induction_bucket[T[p1]]++] = p1 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p1 - (p1 > 0))] < T[p1]) << (SAINT_BIT - 1)); } else { SA[i + 1] = p1 & SAINT_MAX; }
    }

    for (j += prefetch_distance + 1; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; if (p > 0) { p--; SA[i] = T[p] | SAINT_MIN; SA[induction_bucket[T[p]]++] = p | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p - (p > 0))] < T[p]) << (SAINT_BIT - 1)); } else { SA[i] = p & SAINT_MAX; }
    }
}

static void libsais_final_bwt_aux_scan_left_to_right_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t rm, sa_sint_t * RESTRICT I, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 1; i < j; i += 2)
    {
        libsais_prefetchw(&SA[i + 2 * prefetch_distance]);

        sa_sint_t s0 = SA[i + prefetch_distance + 0]; const uint8_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i + prefetch_distance + 1]; const uint8_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i + 0]; if (p0 > 0) { p0--; SA[i + 0] = T[p0] | SAINT_MIN; SA[induction_bucket[T[p0]]++] = p0 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p0 - (p0 > 0))] < T[p0]) << (SAINT_BIT - 1)); if ((p0 & rm) == 0) { I[p0 / (rm + 1)] = induction_bucket[T[p0]]; }} else { SA[i + 0] = p0 & SAINT_MAX; }
        sa_sint_t p1 = SA[i + 1]; if (p1 > 0) { p1--; SA[i + 1] = T[p1] | SAINT_MIN; SA[induction_bucket[T[p1]]++] = p1 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p1 - (p1 > 0))] < T[p1]) << (SAINT_BIT - 1)); if ((p1 & rm) == 0) { I[p1 / (rm + 1)] = induction_bucket[T[p1]]; }} else { SA[i + 1] = p1 & SAINT_MAX; }
    }

    for (j += prefetch_distance + 1; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; if (p > 0) { p--; SA[i] = T[p] | SAINT_MIN; SA[induction_bucket[T[p]]++] = p | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p - (p > 0))] < T[p]) << (SAINT_BIT - 1)); if ((p & rm) == 0) { I[p / (rm + 1)] = induction_bucket[T[p]]; } } else { SA[i] = p & SAINT_MAX; }
    }
}

static sa_sint_t libsais_final_bwt_cyclic_scan_left_to_right_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t origin, sa_sint_t index, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 1; i < j; i += 2)
    {
        libsais_prefetchw(&SA[i + 2 * prefetch_distance]);

        sa_sint_t s0 = SA[i + prefetch_distance + 0]; const uint8_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i + prefetch_distance + 1]; const uint8_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i + 0]; if (p0 > 0) { p0--; SA[i + 0] = T[p0] | SAINT_MIN; SA[induction_bucket[T[p0]]++] = p0 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p0 - (p0 > 0))] < T[p0]) << (SAINT_BIT - 1)); if (p0 == origin) { index = induction_bucket[T[p0]] - 1; } } else { SA[i + 0] = p0 & SAINT_MAX; }
        sa_sint_t p1 = SA[i + 1]; if (p1 > 0) { p1--; SA[i + 1] = T[p1] | SAINT_MIN; SA[induction_bucket[T[p1]]++] = p1 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p1 - (p1 > 0))] < T[p1]) << (SAINT_BIT - 1)); if (p1 == origin) { index = induction_bucket[T[p1]] - 1; } } else { SA[i + 1] = p1 & SAINT_MAX; }
    }

    for (j += prefetch_distance + 1; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; if (p > 0) { p--; SA[i] = T[p] | SAINT_MIN; SA[induction_bucket[T[p]]++] = p | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p - (p > 0))] < T[p]) << (SAINT_BIT - 1)); if (p == origin) { index = induction_bucket[T[p]] - 1; } } else { SA[i] = p & SAINT_MAX; }
    }

    return index;
}

static void libsais_final_sorting_scan_left_to_right_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - prefetch_distance - 1; i < j; i += 2)
    {
        libsais_prefetchw(&SA[i + 2 * prefetch_distance]);

        sa_sint_t s0 = SA[i + prefetch_distance + 0]; const uint8_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i + prefetch_distance + 1]; const uint8_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i + 0]; SA[i + 0] = p0 ^ SAINT_MIN; if (p0 > 0) { p0--; SA[induction_bucket[T[p0]]++] = p0 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p0 - (p0 > 0))] < T[p0]) << (SAINT_BIT - 1)); }
        sa_sint_t p1 = SA[i + 1]; SA[i + 1] = p1 ^ SAINT_MIN; if (p1 > 0) { p1--; SA[induction_bucket[T[p1]]++] = p1 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p1 - (p1 > 0))] < T[p1]) << (SAINT_BIT - 1)); }
    }

    for (j += prefetch_distance + 1; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; SA[i] = p ^ SAINT_MIN; if (p > 0) { p--; SA[induction_bucket[T[p]]++] = p | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p - (p > 0))] < T[p]) << (SAINT_BIT - 1)); }
    }
}

static void libsais_final_sorting_scan_left_to_right_32s(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - 2 * prefetch_distance - 1; i < j; i += 2)
    {
        libsais_prefetchw(&SA[i + 3 * prefetch_distance]);

        sa_sint_t s0 = SA[i + 2 * prefetch_distance + 0]; const sa_sint_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 1)]; libsais_prefetchr(Ts0 - 1);
        sa_sint_t s1 = SA[i + 2 * prefetch_distance + 1]; const sa_sint_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 1)]; libsais_prefetchr(Ts1 - 1);
        sa_sint_t s2 = SA[i + 1 * prefetch_distance + 0]; const sa_sint_t * Ts2 = &T[(sa_uint_t)(s2 > 0 ? s2 : 2)]; libsais_prefetchw(&induction_bucket[Ts2[-1]]); libsais_prefetchr(Ts2 - 2);
        sa_sint_t s3 = SA[i + 1 * prefetch_distance + 1]; const sa_sint_t * Ts3 = &T[(sa_uint_t)(s3 > 0 ? s3 : 2)]; libsais_prefetchw(&induction_bucket[Ts3[-1]]); libsais_prefetchr(Ts3 - 2);

        sa_sint_t p0 = SA[i + 0]; SA[i + 0] = p0 ^ SAINT_MIN; if (p0 > 0) { p0--; SA[induction_bucket[T[p0]]++] = p0 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p0 - (p0 > 0))] < T[p0]) << (SAINT_BIT - 1)); }
        sa_sint_t p1 = SA[i + 1]; SA[i + 1] = p1 ^ SAINT_MIN; if (p1 > 0) { p1--; SA[induction_bucket[T[p1]]++] = p1 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p1 - (p1 > 0))] < T[p1]) << (SAINT_BIT - 1)); }
    }

    for (j += 2 * prefetch_distance + 1; i < j; i += 1)
    {
        sa_sint_t p = SA[i]; SA[i] = p ^ SAINT_MIN; if (p > 0) { p--; SA[induction_bucket[T[p]]++] = p | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p - (p > 0))] < T[p]) << (SAINT_BIT - 1)); }
    }
}


static void libsais_final_bwt_scan_left_to_right_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, fast_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    SA[induction_bucket[T[(sa_sint_t)n - 1]]++] = ((sa_sint_t)n - 1) | (sa_sint_t)((sa_uint_t)(T[(sa_sint_t)n - 2] < T[(sa_sint_t)n - 1]) << (SAINT_BIT - 1));

    if (threads == 1 || n < 65536)
    {
        libsais_final_bwt_scan_left_to_right_8u(T, SA, induction_bucket, 0, n);
    }
    UNUSED(k); UNUSED(thread_state);
}

static void libsais_final_bwt_aux_scan_left_to_right_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, fast_sint_t n, sa_sint_t k, sa_sint_t rm, sa_sint_t * RESTRICT I, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    SA[induction_bucket[T[(sa_sint_t)n - 1]]++] = ((sa_sint_t)n - 1) | (sa_sint_t)((sa_uint_t)(T[(sa_sint_t)n - 2] < T[(sa_sint_t)n - 1]) << (SAINT_BIT - 1));

    if ((((sa_sint_t)n - 1) & rm) == 0) { I[((sa_sint_t)n - 1) / (rm + 1)] = induction_bucket[T[(sa_sint_t)n - 1]]; }

    if (threads == 1 || n < 65536)
    {
        libsais_final_bwt_aux_scan_left_to_right_8u(T, SA, rm, I, induction_bucket, 0, n);
    }
    UNUSED(k); UNUSED(thread_state);
}

static sa_sint_t libsais_final_bwt_cyclic_scan_left_to_right_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, fast_sint_t n, sa_sint_t k, sa_sint_t origin, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t index = -1;

    SA[induction_bucket[T[(sa_sint_t)n - 1]]++] = ((sa_sint_t)n - 1) | (sa_sint_t)((sa_uint_t)(T[(sa_sint_t)n - 2] < T[(sa_sint_t)n - 1]) << (SAINT_BIT - 1));

    if (((sa_sint_t)n - 1) == origin) { index = induction_bucket[T[(sa_sint_t)n - 1]] - 1; }

    if (threads == 1 || n < 65536)
    {
        index = libsais_final_bwt_cyclic_scan_left_to_right_8u(T, SA, origin, index, induction_bucket, 0, n);
    }
    UNUSED(k); UNUSED(thread_state);

    return index;
}

static void libsais_final_sorting_scan_left_to_right_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, fast_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    SA[induction_bucket[T[(sa_sint_t)n - 1]]++] = ((sa_sint_t)n - 1) | (sa_sint_t)((sa_uint_t)(T[(sa_sint_t)n - 2] < T[(sa_sint_t)n - 1]) << (SAINT_BIT - 1));

    if (threads == 1 || n < 65536)
    {
        libsais_final_sorting_scan_left_to_right_8u(T, SA, induction_bucket, 0, n);
    }
    UNUSED(k); UNUSED(thread_state);
}

static void libsais_final_sorting_scan_left_to_right_32s_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    SA[induction_bucket[T[n - 1]]++] = (n - 1) | (sa_sint_t)((sa_uint_t)(T[n - 2] < T[n - 1]) << (SAINT_BIT - 1));

    if (threads == 1 || n < 65536)
    {
        libsais_final_sorting_scan_left_to_right_32s(T, SA, induction_bucket, 0, n);
    }
    UNUSED(thread_state);
}

static sa_sint_t libsais_final_bwt_scan_right_to_left_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j, index = -1;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchw(&SA[i - 2 * prefetch_distance]);

        sa_sint_t s0 = SA[i - prefetch_distance - 0]; const uint8_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i - prefetch_distance - 1]; const uint8_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i - 0];
        if (p0 > 0) { p0--; uint8_t c0 = T[(sa_uint_t)(p0 - (p0 > 0))], c1 = T[p0]; SA[i - 0] = c1; sa_sint_t t = c0 | SAINT_MIN; SA[--induction_bucket[c1]] = (c0 <= c1) ? p0 : t; } else { SA[i - 0] = p0 & SAINT_MAX; index = (p0 == 0) ? (i - 0) : index; }

        sa_sint_t p1 = SA[i - 1];
        if (p1 > 0) { p1--; uint8_t c0 = T[(sa_uint_t)(p1 - (p1 > 0))], c1 = T[p1]; SA[i - 1] = c1; sa_sint_t t = c0 | SAINT_MIN; SA[--induction_bucket[c1]] = (c0 <= c1) ? p1 : t; } else { SA[i - 1] = p1 & SAINT_MAX; index = (p1 == 0) ? (i - 1) : index; }
    }

    for (j -= prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i];
        if (p > 0) { p--; uint8_t c0 = T[(sa_uint_t)(p - (p > 0))], c1 = T[p]; SA[i] = c1; sa_sint_t t = c0 | SAINT_MIN; SA[--induction_bucket[c1]] = (c0 <= c1) ? p : t; } else { SA[i] = p & SAINT_MAX; index = (p == 0) ? i : index; }
    }

    return (sa_sint_t)index;
}

static void libsais_final_bwt_aux_scan_right_to_left_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t rm, sa_sint_t * RESTRICT I, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchw(&SA[i - 2 * prefetch_distance]);

        sa_sint_t s0 = SA[i - prefetch_distance - 0]; const uint8_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i - prefetch_distance - 1]; const uint8_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i - 0];
        if (p0 > 0) { p0--; uint8_t c0 = T[(sa_uint_t)(p0 - (p0 > 0))], c1 = T[p0]; SA[i - 0] = c1; sa_sint_t t = c0 | SAINT_MIN; SA[--induction_bucket[c1]] = (c0 <= c1) ? p0 : t; if ((p0 & rm) == 0) { I[p0 / (rm + 1)] = induction_bucket[T[p0]] + 1; } } else { SA[i - 0] = p0 & SAINT_MAX; }

        sa_sint_t p1 = SA[i - 1];
        if (p1 > 0) { p1--; uint8_t c0 = T[(sa_uint_t)(p1 - (p1 > 0))], c1 = T[p1]; SA[i - 1] = c1; sa_sint_t t = c0 | SAINT_MIN; SA[--induction_bucket[c1]] = (c0 <= c1) ? p1 : t; if ((p1 & rm) == 0) { I[p1 / (rm + 1)] = induction_bucket[T[p1]] + 1; } } else { SA[i - 1] = p1 & SAINT_MAX; }
    }

    for (j -= prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i];
        if (p > 0) { p--; uint8_t c0 = T[(sa_uint_t)(p - (p > 0))], c1 = T[p]; SA[i] = c1; sa_sint_t t = c0 | SAINT_MIN; SA[--induction_bucket[c1]] = (c0 <= c1) ? p : t; if ((p & rm) == 0) { I[p / (rm + 1)] = induction_bucket[T[p]] + 1; } } else { SA[i] = p & SAINT_MAX; }
    }
}

static sa_sint_t libsais_final_bwt_cyclic_scan_right_to_left_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t origin, sa_sint_t index, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchw(&SA[i - 2 * prefetch_distance]);

        sa_sint_t s0 = SA[i - prefetch_distance - 0]; const uint8_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i - prefetch_distance - 1]; const uint8_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i - 0];
        if (p0 > 0) { p0--; uint8_t c0 = T[(p0 > 0 ? p0 : n) - 1], c1 = T[p0]; SA[i - 0] = c1; sa_sint_t t = c0 | SAINT_MIN; SA[--induction_bucket[c1]] = (c0 <= c1) ? p0 : t; if (p0 == origin) { index = induction_bucket[T[p0]]; } } else { SA[i - 0] = p0 & SAINT_MAX; }

        sa_sint_t p1 = SA[i - 1];
        if (p1 > 0) { p1--; uint8_t c0 = T[(p1 > 0 ? p1 : n) - 1], c1 = T[p1]; SA[i - 1] = c1; sa_sint_t t = c0 | SAINT_MIN; SA[--induction_bucket[c1]] = (c0 <= c1) ? p1 : t; if (p1 == origin) { index = induction_bucket[T[p1]]; } } else { SA[i - 1] = p1 & SAINT_MAX; }
    }

    for (j -= prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i];
        if (p > 0) { p--; uint8_t c0 = T[(p > 0 ? p : n) - 1], c1 = T[p]; SA[i] = c1; sa_sint_t t = c0 | SAINT_MIN; SA[--induction_bucket[c1]] = (c0 <= c1) ? p : t; if (p == origin) { index = induction_bucket[T[p]]; } } else { SA[i] = p & SAINT_MAX; }
    }

    return index;
}

static void libsais_final_sorting_scan_right_to_left_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchw(&SA[i - 2 * prefetch_distance]);

        sa_sint_t s0 = SA[i - prefetch_distance - 0]; const uint8_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i - prefetch_distance - 1]; const uint8_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i - 0]; if (p0 > 0) { p0--; SA[--induction_bucket[T[p0]]] = p0 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p0 - (p0 > 0))] > T[p0]) << (SAINT_BIT - 1)); } else { SA[i - 0] = p0 & SAINT_MAX; }
        sa_sint_t p1 = SA[i - 1]; if (p1 > 0) { p1--; SA[--induction_bucket[T[p1]]] = p1 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p1 - (p1 > 0))] > T[p1]) << (SAINT_BIT - 1)); } else { SA[i - 1] = p1 & SAINT_MAX; }
    }

    for (j -= prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; if (p > 0) { p--; SA[--induction_bucket[T[p]]] = p | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p - (p > 0))] > T[p]) << (SAINT_BIT - 1)); } else { SA[i] = p & SAINT_MAX; }
    }
}

static void libsais_final_gsa_scan_right_to_left_8u(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchw(&SA[i - 2 * prefetch_distance]);

        sa_sint_t s0 = SA[i - prefetch_distance - 0]; const uint8_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 2)]; libsais_prefetchr(Ts0 - 1); libsais_prefetchr(Ts0 - 2);
        sa_sint_t s1 = SA[i - prefetch_distance - 1]; const uint8_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 2)]; libsais_prefetchr(Ts1 - 1); libsais_prefetchr(Ts1 - 2);

        sa_sint_t p0 = SA[i - 0]; if (p0 > 0 && T[p0 - 1] > 0) { p0--; SA[--induction_bucket[T[p0]]] = p0 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p0 - (p0 > 0))] > T[p0]) << (SAINT_BIT - 1)); } else { SA[i - 0] = p0 & SAINT_MAX; }
        sa_sint_t p1 = SA[i - 1]; if (p1 > 0 && T[p1 - 1] > 0) { p1--; SA[--induction_bucket[T[p1]]] = p1 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p1 - (p1 > 0))] > T[p1]) << (SAINT_BIT - 1)); } else { SA[i - 1] = p1 & SAINT_MAX; }
    }

    for (j -= prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; if (p > 0 && T[p - 1] > 0) { p--; SA[--induction_bucket[T[p]]] = p | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p - (p > 0))] > T[p]) << (SAINT_BIT - 1)); } else { SA[i] = p & SAINT_MAX; }
    }
}

static void libsais_final_sorting_scan_right_to_left_32s(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t * RESTRICT induction_bucket, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    fast_sint_t i, j;
    for (i = omp_block_start + omp_block_size - 1, j = omp_block_start + 2 * prefetch_distance + 1; i >= j; i -= 2)
    {
        libsais_prefetchw(&SA[i - 3 * prefetch_distance]);

        sa_sint_t s0 = SA[i - 2 * prefetch_distance - 0]; const sa_sint_t * Ts0 = &T[(sa_uint_t)(s0 > 0 ? s0 : 1)]; libsais_prefetchr(Ts0 - 1);
        sa_sint_t s1 = SA[i - 2 * prefetch_distance - 1]; const sa_sint_t * Ts1 = &T[(sa_uint_t)(s1 > 0 ? s1 : 1)]; libsais_prefetchr(Ts1 - 1);
        sa_sint_t s2 = SA[i - 1 * prefetch_distance - 0]; const sa_sint_t * Ts2 = &T[(sa_uint_t)(s2 > 0 ? s2 : 2)]; libsais_prefetchw(&induction_bucket[Ts2[-1]]); libsais_prefetchr(Ts2 - 2);
        sa_sint_t s3 = SA[i - 1 * prefetch_distance - 1]; const sa_sint_t * Ts3 = &T[(sa_uint_t)(s3 > 0 ? s3 : 2)]; libsais_prefetchw(&induction_bucket[Ts3[-1]]); libsais_prefetchr(Ts3 - 2);

        sa_sint_t p0 = SA[i - 0]; if (p0 > 0) { p0--; SA[--induction_bucket[T[p0]]] = p0 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p0 - (p0 > 0))] > T[p0]) << (SAINT_BIT - 1)); } else { SA[i - 0] = p0 & SAINT_MAX; }
        sa_sint_t p1 = SA[i - 1]; if (p1 > 0) { p1--; SA[--induction_bucket[T[p1]]] = p1 | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p1 - (p1 > 0))] > T[p1]) << (SAINT_BIT - 1)); } else { SA[i - 1] = p1 & SAINT_MAX; }
    }

    for (j -= 2 * prefetch_distance + 1; i >= j; i -= 1)
    {
        sa_sint_t p = SA[i]; if (p > 0) { p--; SA[--induction_bucket[T[p]]] = p | (sa_sint_t)((sa_uint_t)(T[(sa_uint_t)(p - (p > 0))] > T[p]) << (SAINT_BIT - 1)); } else { SA[i] = p & SAINT_MAX; }
    }
}


static sa_sint_t libsais_final_bwt_scan_right_to_left_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t index = -1;

    if (threads == 1 || n < 65536)
    {
        index = libsais_final_bwt_scan_right_to_left_8u(T, SA, induction_bucket, 0, n);
    }
    UNUSED(k); UNUSED(thread_state);

    return index;
}

static void libsais_final_bwt_aux_scan_right_to_left_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t rm, sa_sint_t * RESTRICT I, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (threads == 1 || n < 65536)
    {
        libsais_final_bwt_aux_scan_right_to_left_8u(T, SA, rm, I, induction_bucket, 0, n);
    }
    UNUSED(k); UNUSED(thread_state);
}

static sa_sint_t libsais_final_bwt_cyclic_scan_right_to_left_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t origin, sa_sint_t index, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (threads == 1 || n < 65536)
    {
        index = libsais_final_bwt_cyclic_scan_right_to_left_8u(T, SA, n, origin, index, induction_bucket, 0, n);
    }
    UNUSED(k); UNUSED(thread_state);

    return index;
}

static void libsais_final_sorting_scan_right_to_left_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, fast_sint_t omp_block_start, fast_sint_t omp_block_size, sa_sint_t k, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (threads == 1 || omp_block_size < 65536)
    {
        libsais_final_sorting_scan_right_to_left_8u(T, SA, induction_bucket, omp_block_start, omp_block_size);
    }
    UNUSED(k); UNUSED(thread_state);
}

static void libsais_final_gsa_scan_right_to_left_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, fast_sint_t omp_block_start, fast_sint_t omp_block_size, sa_sint_t k, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (threads == 1 || omp_block_size < 65536)
    {
        libsais_final_gsa_scan_right_to_left_8u(T, SA, induction_bucket, omp_block_start, omp_block_size);
    }
    UNUSED(k); UNUSED(thread_state);
}

static void libsais_final_sorting_scan_right_to_left_32s_omp(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t * RESTRICT induction_bucket, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (threads == 1 || n < 65536)
    {
        libsais_final_sorting_scan_right_to_left_32s(T, SA, induction_bucket, 0, n);
    }
    UNUSED(thread_state);
}

static void libsais_clear_lms_suffixes_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT bucket_start, sa_sint_t * RESTRICT bucket_end, sa_sint_t threads)
{
    fast_sint_t c;

    UNUSED(threads); UNUSED(n);
    for (c = 0; c < k; ++c)
    {
        if (bucket_end[c] > bucket_start[c])
        {
            memset(&SA[bucket_start[c]], 0, ((size_t)bucket_end[c] - (size_t)bucket_start[c]) * sizeof(sa_sint_t));
        }
    }
}

static sa_sint_t libsais_induce_final_order_8u_omp(const uint8_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t flags, sa_sint_t r, sa_sint_t * RESTRICT I, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if ((flags & LIBSAIS_FLAGS_BWT) == 0)
    {
        if (flags & LIBSAIS_FLAGS_GSA) { buckets[6 * ALPHABET_SIZE] = buckets[7 * ALPHABET_SIZE] - 1; }

        libsais_final_sorting_scan_left_to_right_8u_omp(T, SA, n, k, &buckets[6 * ALPHABET_SIZE], threads, thread_state);
        if (threads > 1 && n >= 65536) { libsais_clear_lms_suffixes_omp(SA, n, ALPHABET_SIZE, &buckets[6 * ALPHABET_SIZE], &buckets[7 * ALPHABET_SIZE], threads); }

        if (flags & LIBSAIS_FLAGS_GSA)
        {
            libsais_flip_suffix_markers_omp(SA, buckets[7 * ALPHABET_SIZE], threads);
            libsais_final_gsa_scan_right_to_left_8u_omp(T, SA, buckets[7 * ALPHABET_SIZE], (fast_sint_t)n - buckets[7 * ALPHABET_SIZE], k, &buckets[7 * ALPHABET_SIZE], threads, thread_state);
        }
        else
        {
            libsais_final_sorting_scan_right_to_left_8u_omp(T, SA, 0, n, k, &buckets[7 * ALPHABET_SIZE], threads, thread_state);
        }

        return 0;
    }
    else if (I != NULL)
    {
        libsais_final_bwt_aux_scan_left_to_right_8u_omp(T, SA, n, k, r - 1, I, &buckets[6 * ALPHABET_SIZE], threads, thread_state);
        if (threads > 1 && n >= 65536) { libsais_clear_lms_suffixes_omp(SA, n, ALPHABET_SIZE, &buckets[6 * ALPHABET_SIZE], &buckets[7 * ALPHABET_SIZE], threads); }
        libsais_final_bwt_aux_scan_right_to_left_8u_omp(T, SA, n, k, r - 1, I, &buckets[7 * ALPHABET_SIZE], threads, thread_state);
        return 0;
    }
    else if (flags & LIBSAIS_FLAGS_CYCLIC)
    {
        sa_sint_t index = libsais_final_bwt_cyclic_scan_left_to_right_8u_omp(T, SA, n, k, r, &buckets[6 * ALPHABET_SIZE], threads, thread_state);
        if (threads > 1 && n >= 65536) { libsais_clear_lms_suffixes_omp(SA, n, ALPHABET_SIZE, &buckets[6 * ALPHABET_SIZE], &buckets[7 * ALPHABET_SIZE], threads); }
        return libsais_final_bwt_cyclic_scan_right_to_left_8u_omp(T, SA, n, k, r, index, &buckets[7 * ALPHABET_SIZE], threads, thread_state);
    }
    else
    {
        libsais_final_bwt_scan_left_to_right_8u_omp(T, SA, n, k, &buckets[6 * ALPHABET_SIZE], threads, thread_state);
        if (threads > 1 && n >= 65536) { libsais_clear_lms_suffixes_omp(SA, n, ALPHABET_SIZE, &buckets[6 * ALPHABET_SIZE], &buckets[7 * ALPHABET_SIZE], threads); }
        return libsais_final_bwt_scan_right_to_left_8u_omp(T, SA, n, k, &buckets[7 * ALPHABET_SIZE], threads, thread_state);
    }
}

static void libsais_induce_final_order_32s_6k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    libsais_final_sorting_scan_left_to_right_32s_omp(T, SA, n, &buckets[4 * (fast_sint_t)k], threads, thread_state);
    libsais_final_sorting_scan_right_to_left_32s_omp(T, SA, n, &buckets[5 * (fast_sint_t)k], threads, thread_state);
}

static void libsais_induce_final_order_32s_4k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    libsais_final_sorting_scan_left_to_right_32s_omp(T, SA, n, &buckets[2 * (fast_sint_t)k], threads, thread_state);
    libsais_final_sorting_scan_right_to_left_32s_omp(T, SA, n, &buckets[3 * (fast_sint_t)k], threads, thread_state);
}

static void libsais_induce_final_order_32s_2k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    libsais_final_sorting_scan_left_to_right_32s_omp(T, SA, n, &buckets[1 * (fast_sint_t)k], threads, thread_state);
    libsais_final_sorting_scan_right_to_left_32s_omp(T, SA, n, &buckets[0 * (fast_sint_t)k], threads, thread_state);
}

static void libsais_induce_final_order_32s_1k(const sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t * RESTRICT buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    libsais_count_suffixes_32s(T, n, k, buckets);
    libsais_initialize_buckets_start_32s_1k(k, buckets);
    libsais_final_sorting_scan_left_to_right_32s_omp(T, SA, n, buckets, threads, thread_state);

    libsais_count_suffixes_32s(T, n, k, buckets);
    libsais_initialize_buckets_end_32s_1k(k, buckets);
    libsais_final_sorting_scan_right_to_left_32s_omp(T, SA, n, buckets, threads, thread_state);
}

static sa_sint_t libsais_renumber_unique_and_nonunique_lms_suffixes_32s(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t m, sa_sint_t f, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_sint_t * RESTRICT SAm = &SA[m];

    sa_sint_t i, j;
    for (i = (sa_sint_t)omp_block_start, j = (sa_sint_t)omp_block_start + (sa_sint_t)omp_block_size - 2 * (sa_sint_t)prefetch_distance - 3; i < j; i += 4)
    {
        libsais_prefetchr(&SA[i + 3 * prefetch_distance]);

        libsais_prefetchw(&SAm[((sa_uint_t)SA[i + 2 * prefetch_distance + 0]) >> 1]);
        libsais_prefetchw(&SAm[((sa_uint_t)SA[i + 2 * prefetch_distance + 1]) >> 1]);
        libsais_prefetchw(&SAm[((sa_uint_t)SA[i + 2 * prefetch_distance + 2]) >> 1]);
        libsais_prefetchw(&SAm[((sa_uint_t)SA[i + 2 * prefetch_distance + 3]) >> 1]);

        sa_uint_t q0 = (sa_uint_t)SA[i + prefetch_distance + 0]; sa_sint_t * RESTRICT Tq0 = &T[q0]; libsais_prefetchw(SAm[q0 >> 1] < 0 ? Tq0 : &SAm[q0 >> 1]);
        sa_uint_t q1 = (sa_uint_t)SA[i + prefetch_distance + 1]; sa_sint_t * RESTRICT Tq1 = &T[q1]; libsais_prefetchw(SAm[q1 >> 1] < 0 ? Tq1 : &SAm[q1 >> 1]);
        sa_uint_t q2 = (sa_uint_t)SA[i + prefetch_distance + 2]; sa_sint_t * RESTRICT Tq2 = &T[q2]; libsais_prefetchw(SAm[q2 >> 1] < 0 ? Tq2 : &SAm[q2 >> 1]);
        sa_uint_t q3 = (sa_uint_t)SA[i + prefetch_distance + 3]; sa_sint_t * RESTRICT Tq3 = &T[q3]; libsais_prefetchw(SAm[q3 >> 1] < 0 ? Tq3 : &SAm[q3 >> 1]);

        sa_uint_t p0 = (sa_uint_t)SA[i + 0]; sa_sint_t s0 = SAm[p0 >> 1]; if (s0 < 0) { T[p0] |= SAINT_MIN; f++; s0 = i + 0 + SAINT_MIN + f; } SAm[p0 >> 1] = s0 - f;
        sa_uint_t p1 = (sa_uint_t)SA[i + 1]; sa_sint_t s1 = SAm[p1 >> 1]; if (s1 < 0) { T[p1] |= SAINT_MIN; f++; s1 = i + 1 + SAINT_MIN + f; } SAm[p1 >> 1] = s1 - f;
        sa_uint_t p2 = (sa_uint_t)SA[i + 2]; sa_sint_t s2 = SAm[p2 >> 1]; if (s2 < 0) { T[p2] |= SAINT_MIN; f++; s2 = i + 2 + SAINT_MIN + f; } SAm[p2 >> 1] = s2 - f;
        sa_uint_t p3 = (sa_uint_t)SA[i + 3]; sa_sint_t s3 = SAm[p3 >> 1]; if (s3 < 0) { T[p3] |= SAINT_MIN; f++; s3 = i + 3 + SAINT_MIN + f; } SAm[p3 >> 1] = s3 - f;
    }

    for (j += 2 * (sa_sint_t)prefetch_distance + 3; i < j; i += 1)
    {
        sa_uint_t p = (sa_uint_t)SA[i]; sa_sint_t s = SAm[p >> 1]; if (s < 0) { T[p] |= SAINT_MIN; f++; s = i + SAINT_MIN + f; } SAm[p >> 1] = s - f;
    }

    return f;
}

static void libsais_compact_unique_and_nonunique_lms_suffixes_32s(sa_sint_t * RESTRICT SA, sa_sint_t m, fast_sint_t * pl, fast_sint_t * pr, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    sa_uint_t * RESTRICT SAl = (sa_uint_t *)&SA[0];
    sa_uint_t * RESTRICT SAr = (sa_uint_t *)&SA[0];

    fast_sint_t i, j, l = *pl - 1, r = *pr - 1;
    for (i = (fast_sint_t)m + omp_block_start + omp_block_size - 1, j = (fast_sint_t)m + omp_block_start + 3; i >= j; i -= 4)
    {
        libsais_prefetchr(&SA[i - prefetch_distance]);

        sa_uint_t p0 = (sa_uint_t)SA[i - 0]; SAl[l] = p0 & SAINT_MAX; l -= (sa_sint_t)p0 < 0; SAr[r] = p0 - 1; r -= (sa_sint_t)p0 > 0;
        sa_uint_t p1 = (sa_uint_t)SA[i - 1]; SAl[l] = p1 & SAINT_MAX; l -= (sa_sint_t)p1 < 0; SAr[r] = p1 - 1; r -= (sa_sint_t)p1 > 0;
        sa_uint_t p2 = (sa_uint_t)SA[i - 2]; SAl[l] = p2 & SAINT_MAX; l -= (sa_sint_t)p2 < 0; SAr[r] = p2 - 1; r -= (sa_sint_t)p2 > 0;
        sa_uint_t p3 = (sa_uint_t)SA[i - 3]; SAl[l] = p3 & SAINT_MAX; l -= (sa_sint_t)p3 < 0; SAr[r] = p3 - 1; r -= (sa_sint_t)p3 > 0;
    }

    for (j -= 3; i >= j; i -= 1)
    {
        sa_uint_t p = (sa_uint_t)SA[i]; SAl[l] = p & SAINT_MAX; l -= (sa_sint_t)p < 0; SAr[r] = p - 1; r -= (sa_sint_t)p > 0;
    }
    
    *pl = l + 1; *pr = r + 1;
}


static sa_sint_t libsais_renumber_unique_and_nonunique_lms_suffixes_32s_omp(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t m, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t f = 0;

    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (m / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : m - omp_block_start;

        if (omp_num_threads == 1)
        {
            f = libsais_renumber_unique_and_nonunique_lms_suffixes_32s(T, SA, m, 0, omp_block_start, omp_block_size);
        }
    }

    return f;
}

static void libsais_compact_unique_and_nonunique_lms_suffixes_32s_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t fs, sa_sint_t f, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (((fast_sint_t)n >> 1) / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : ((fast_sint_t)n >> 1) - omp_block_start;

        if (omp_num_threads == 1)
        {
            fast_sint_t l = m, r = (fast_sint_t)n + (fast_sint_t)fs;
            libsais_compact_unique_and_nonunique_lms_suffixes_32s(SA, m, &l, &r, omp_block_start, omp_block_size);
        }
    }

    memcpy(&SA[(fast_sint_t)n + (fast_sint_t)fs - (fast_sint_t)m], &SA[(fast_sint_t)m - (fast_sint_t)f], (size_t)f * sizeof(sa_sint_t));
}

static sa_sint_t libsais_compact_lms_suffixes_32s_omp(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t fs, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t f = libsais_renumber_unique_and_nonunique_lms_suffixes_32s_omp(T, SA, m, threads, thread_state);
    libsais_compact_unique_and_nonunique_lms_suffixes_32s_omp(SA, n, m, fs, f, threads, thread_state);

    return f;
}

#if (LIBSAIS_CPU_FEATURE >= LIBSAIS_CPU_FEATURE_AVX2) && (SAINT_BIT == 32)

static fast_uint_t libsais_negative_mask_8x32s(const sa_sint_t * RESTRICT p)
{
    return (fast_uint_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)(const void *)p)));
}

static fast_uint_t libsais_zero_mask_8x32s(const sa_sint_t * RESTRICT p)
{
    return (fast_uint_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(const void *)p), _mm256_setzero_si256())));
}

static void libsais_clear_marks_8x32s(sa_sint_t * RESTRICT p)
{
    _mm256_storeu_si256((__m256i *)(void *)p, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(const void *)p), _mm256_set1_epi32(SAINT_MAX)));
}

#elif (LIBSAIS_CPU_FEATURE >= LIBSAIS_CPU_FEATURE_SSE2) && (SAINT_BIT == 32)

static fast_uint_t libsais_negative_mask_8x32s(const sa_sint_t * RESTRICT p)
{
    return (fast_uint_t)(uint32_t)(_mm_movemask_ps(_mm_castsi128_ps(_mm_loadu_si128((const __m128i *)(const void *)&p[0]))) | (_mm_movemask_ps(_mm_castsi128_ps(_mm_loadu_si128((const __m128i *)(const void *)&p[4]))) << 4));
}

static fast_uint_t libsais_zero_mask_8x32s(const sa_sint_t * RESTRICT p)
{
    const __m128i zero = _mm_setzero_si128();

    return (fast_uint_t)(uint32_t)(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(const void *)&p[0]), zero))) | (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(const void *)&p[4]), zero))) << 4));
}

static void libsais_clear_marks_8x32s(sa_sint_t * RESTRICT p)
{
    const __m128i max = _mm_set1_epi32(SAINT_MAX);

    _mm_storeu_si128((__m128i *)(void *)&p[0], _mm_and_si128(_mm_loadu_si128((const __m128i *)(const void *)&p[0]), max));
    _mm_storeu_si128((__m128i *)(void *)&p[4], _mm_and_si128(_mm_loadu_si128((const __m128i *)(const void *)&p[4]), max));
}

#elif (LIBSAIS_CPU_FEATURE == LIBSAIS_CPU_FEATURE_A64) && (SAINT_BIT == 32)

static fast_uint_t libsais_lane_mask_8x32s(uint32x4_t lo, uint32x4_t hi)
{
    static const int32_t lanes[4] = { 0, 1, 2, 3 };

    int32x4_t shift = vld1q_s32(lanes);

    return (fast_uint_t)(vaddvq_u32(vshlq_u32(vshrq_n_u32(lo, 31), shift)) | (vaddvq_u32(vshlq_u32(vshrq_n_u32(hi, 31), shift)) << 4));
}

static fast_uint_t libsais_negative_mask_8x32s(const sa_sint_t * RESTRICT p)
{
    return libsais_lane_mask_8x32s(vreinterpretq_u32_s32(vld1q_s32(&p[0])), vreinterpretq_u32_s32(vld1q_s32(&p[4])));
}

static fast_uint_t libsais_zero_mask_8x32s(const sa_sint_t * RESTRICT p)
{
    return libsais_lane_mask_8x32s(vceqzq_s32(vld1q_s32(&p[0])), vceqzq_s32(vld1q_s32(&p[4])));
}

static void libsais_clear_marks_8x32s(sa_sint_t * RESTRICT p)
{
    const int32x4_t max = vdupq_n_s32(SAINT_MAX);

    vst1q_s32(&p[0], vandq_s32(vld1q_s32(&p[0]), max));
    vst1q_s32(&p[4], vandq_s32(vld1q_s32(&p[4]), max));
}

#endif

static void libsais_merge_unique_lms_suffixes_32s(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, fast_sint_t l, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    const sa_sint_t * RESTRICT SAnm = &SA[(fast_sint_t)n - (fast_sint_t)m - 1 + l];

#if (LIBSAIS_CPU_FEATURE != LIBSAIS_CPU_FEATURE_NONE) && (SAINT_BIT == 32)
    {
        const sa_sint_t * RESTRICT SAnm8 = SAnm; fast_sint_t g, h;
        for (g = omp_block_start, h = omp_block_start + omp_block_size - 7; g < h; g += 8)
        {
            libsais_prefetchr(&T[g + prefetch_distance]);

            fast_uint_t mask = libsais_negative_mask_8x32s(&T[g]);
            if (mask != 0)
            {
                libsais_clear_marks_8x32s(&T[g]);
                do { SA[*SAnm8++] = (sa_sint_t)(g + libsais_ctz64(mask)); mask &= mask - 1; } while (mask != 0);
            }
        }

        SAnm = SAnm8; omp_block_size -= g - omp_block_start; omp_block_start = g;
    }
#endif

    sa_sint_t i, j; fast_sint_t tmp = *SAnm++;
    for (i = (sa_sint_t)omp_block_start, j = (sa_sint_t)omp_block_start + (sa_sint_t)omp_block_size - 6; i < j; i += 4)
    {
        libsais_prefetchr(&T[i + prefetch_distance]);

        sa_sint_t c0 = T[i + 0]; if (c0 < 0) { T[i + 0] = c0 & SAINT_MAX; SA[tmp] = i + 0; i++; tmp = *SAnm++; }
        sa_sint_t c1 = T[i + 1]; if (c1 < 0) { T[i + 1] = c1 & SAINT_MAX; SA[tmp] = i + 1; i++; tmp = *SAnm++; }
        sa_sint_t c2 = T[i + 2]; if (c2 < 0) { T[i + 2] = c2 & SAINT_MAX; SA[tmp] = i + 2; i++; tmp = *SAnm++; }
        sa_sint_t c3 = T[i + 3]; if (c3 < 0) { T[i + 3] = c3 & SAINT_MAX; SA[tmp] = i + 3; i++; tmp = *SAnm++; }
    }

    for (j += 6; i < j; i += 1)
    {
        sa_sint_t c = T[i]; if (c < 0) { T[i] = c & SAINT_MAX; SA[tmp] = i; i++; tmp = *SAnm++; }
    }
}

static void libsais_merge_nonunique_lms_suffixes_32s(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, fast_sint_t l, fast_sint_t omp_block_start, fast_sint_t omp_block_size)
{
    const fast_sint_t prefetch_distance = 64;

    const sa_sint_t * RESTRICT SAnm = &SA[(fast_sint_t)n - (fast_sint_t)m - 1 + l];

#if (LIBSAIS_CPU_FEATURE != LIBSAIS_CPU_FEATURE_NONE) && (SAINT_BIT == 32)
    {
        const sa_sint_t * RESTRICT SAnm8 = SAnm; fast_sint_t g, h;
        for (g = omp_block_start, h = omp_block_start + omp_block_size - 7; g < h; g += 8)
        {
            libsais_prefetchr(&SA[g + prefetch_distance]);

            fast_uint_t mask = libsais_zero_mask_8x32s(&SA[g]);
            while (mask != 0) { SA[g + libsais_ctz64(mask)] = *SAnm8++; mask &= mask - 1; }
        }

        SAnm = SAnm8; omp_block_size -= g - omp_block_start; omp_block_start = g;
    }
#endif

    fast_sint_t i, j; sa_sint_t tmp = *SAnm++;
    for (i = omp_block_start, j = omp_block_start + omp_block_size - 3; i < j; i += 4)
    {
        libsais_prefetchr(&SA[i + prefetch_distance]);

        if (SA[i + 0] == 0) { SA[i + 0] = tmp; tmp = *SAnm++; }
        if (SA[i + 1] == 0) { SA[i + 1] = tmp; tmp = *SAnm++; }
        if (SA[i + 2] == 0) { SA[i + 2] = tmp; tmp = *SAnm++; }
        if (SA[i + 3] == 0) { SA[i + 3] = tmp; tmp = *SAnm++; }
    }

    for (j += 3; i < j; i += 1)
    {
        if (SA[i] == 0) { SA[i] = tmp; tmp = *SAnm++; }
    }
}

static void libsais_merge_unique_lms_suffixes_32s_omp(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (n / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : n - omp_block_start;

        if (omp_num_threads == 1)
        {
            libsais_merge_unique_lms_suffixes_32s(T, SA, n, m, 0, omp_block_start, omp_block_size);
        }
    }
}

static void libsais_merge_nonunique_lms_suffixes_32s_omp(sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t f, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    {
        UNUSED(threads); UNUSED(thread_state);

        fast_sint_t omp_thread_num    = 0;
        fast_sint_t omp_num_threads   = 1;
        fast_sint_t omp_block_stride  = (m / omp_num_threads) & (-16);
        fast_sint_t omp_block_start   = omp_thread_num * omp_block_stride;
        fast_sint_t omp_block_size    = omp_thread_num < omp_num_threads - 1 ? omp_block_stride : m - omp_block_start;

        if (omp_num_threads == 1)
        {
            libsais_merge_nonunique_lms_suffixes_32s(SA, n, m, f, omp_block_start, omp_block_size);
        }
    }
}

static void libsais_merge_compacted_lms_suffixes_32s_omp(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t f, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    libsais_merge_unique_lms_suffixes_32s_omp(T, SA, n, m, threads, thread_state);
    libsais_merge_nonunique_lms_suffixes_32s_omp(SA, n, m, f, threads, thread_state);
}

static void libsais_reconstruct_compacted_lms_suffixes_32s_2k_omp(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t m, sa_sint_t fs, sa_sint_t f, sa_sint_t * RESTRICT buckets, sa_sint_t local_buckets, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (f > 0)
    {
#if defined(LIBSAIS_LANES_32S)
        memmove(&SA[m - f], &SA[n + fs - m], (size_t)f * sizeof(sa_sint_t));

        libsais_count_and_gather_compacted_lms_suffixes_32s_2k_omp(T, SA, n, k, buckets, local_buckets, threads, thread_state);
        memmove(&SA[n - m - 1], &SA[m - f], (size_t)f * sizeof(sa_sint_t));
#else
        memmove(&SA[n - m - 1], &SA[n + fs - m], (size_t)f * sizeof(sa_sint_t));

        libsais_count_and_gather_compacted_lms_suffixes_32s_2k_omp(T, SA, n, k, buckets, local_buckets, threads, thread_state);
#endif
        libsais_reconstruct_lms_suffixes_omp(SA, n, m - f, threads);

        memcpy(&SA[n - m - 1 + f], &SA[0], ((size_t)m - (size_t)f) * sizeof(sa_sint_t));
        memset(&SA[0], 0, (size_t)m * sizeof(sa_sint_t));

        libsais_merge_compacted_lms_suffixes_32s_omp(T, SA, n, m, f, threads, thread_state);
    }
    else
    {
        libsais_count_and_gather_lms_suffixes_32s_2k(T, SA, n, k, buckets, 0, n);
        libsais_reconstruct_lms_suffixes_omp(SA, n, m, threads);
    }
}

static void libsais_reconstruct_compacted_lms_suffixes_32s_1k_omp(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t m, sa_sint_t fs, sa_sint_t f, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    if (f > 0)
    {
#if defined(LIBSAIS_LANES_32S)
        memmove(&SA[m - f], &SA[n + fs - m], (size_t)f * sizeof(sa_sint_t));

        libsais_gather_compacted_lms_suffixes_32s(T, SA, n);
        memmove(&SA[n - m - 1], &SA[m - f], (size_t)f * sizeof(sa_sint_t));
#else
        memmove(&SA[n - m - 1], &SA[n + fs - m], (size_t)f * sizeof(sa_sint_t));

        libsais_gather_compacted_lms_suffixes_32s(T, SA, n);
#endif
        libsais_reconstruct_lms_suffixes_omp(SA, n, m - f, threads);

        memcpy(&SA[n - m - 1 + f], &SA[0], ((size_t)m - (size_t)f) * sizeof(sa_sint_t));
        memset(&SA[0], 0, (size_t)m * sizeof(sa_sint_t));

        libsais_merge_compacted_lms_suffixes_32s_omp(T, SA, n, m, f, threads, thread_state);
    }
    else
    {
        libsais_gather_lms_suffixes_32s(T, SA, n);
        libsais_reconstruct_lms_suffixes_omp(SA, n, m, threads);
    }
}

static sa_sint_t libsais_main_32s_recursion(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t fs, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state, sa_sint_t * RESTRICT local_buffer)
{
    fs = fs < (SAINT_MAX - n) ? fs : (SAINT_MAX - n);

    if (k > 0 && ((fs / k >= 6) || (LIBSAIS_LOCAL_BUFFER_SIZE / k >= 6)))
    {
        sa_sint_t alignment = (fs - 1024) / k >= 6 ? (sa_sint_t)1024 : (sa_sint_t)16;
        sa_sint_t * RESTRICT buckets = (fs - alignment) / k >= 6 ? (sa_sint_t *)libsais_align_up(&SA[n + fs - 6 * (fast_sint_t)k - alignment], (size_t)alignment * sizeof(sa_sint_t)) : &SA[n + fs - 6 * (fast_sint_t)k];
        buckets = (LIBSAIS_LOCAL_BUFFER_SIZE > fs) ? local_buffer : buckets;

        sa_sint_t m = libsais_count_and_gather_lms_suffixes_32s_4k_omp(T, SA, n, k, buckets, buckets == local_buffer, threads, thread_state);
        if (m > 1)
        {
            memset(SA, 0, ((size_t)n - (size_t)m) * sizeof(sa_sint_t));

            sa_sint_t first_lms_suffix    = SA[n - m];
            sa_sint_t left_suffixes_count = libsais_initialize_buckets_for_lms_suffixes_radix_sort_32s_6k(T, k, buckets, first_lms_suffix);

            libsais_radix_sort_lms_suffixes_32s_6k_omp(T, SA, n, m, &buckets[4 * (fast_sint_t)k], threads, thread_state);

            if ((n / 8192) < k) { libsais_radix_sort_set_markers_32s_6k_omp(SA, k, &buckets[4 * (fast_sint_t)k], threads); }
            if (threads > 1 && n >= 65536) { memset(&SA[(fast_sint_t)n - (fast_sint_t)m], 0, (size_t)m * sizeof(sa_sint_t)); }

            libsais_initialize_buckets_for_partial_sorting_32s_6k(T, k, buckets, first_lms_suffix, left_suffixes_count);
            libsais_induce_partial_order_32s_6k_omp(T, SA, n, k, buckets, first_lms_suffix, left_suffixes_count, threads, thread_state);

            sa_sint_t names = (n / 8192) < k
                ? libsais_renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(SA, n, m, threads, thread_state)
                : libsais_renumber_and_gather_lms_suffixes_omp(SA, n, m, fs, threads, thread_state);

            if (names < m)
            {
                sa_sint_t f = (n / 8192) < k
                    ? libsais_compact_lms_suffixes_32s_omp(T, SA, n, m, fs, threads, thread_state)
                    : 0;

                if (libsais_main_32s_recursion(SA + n + fs - m + f, SA, m - f, names - f, fs + n - 2 * m + f, threads, thread_state, local_buffer) != 0)
                {
                    return -2;
                }

                libsais_reconstruct_compacted_lms_suffixes_32s_2k_omp(T, SA, n, k, m, fs, f, buckets, buckets == local_buffer, threads, thread_state);
            }
            else
            {
                libsais_count_lms_suffixes_32s_2k_omp(T, SA, n, k, buckets, buckets == local_buffer, threads);
            }

            libsais_initialize_buckets_start_and_end_32s_4k(k, buckets);
            libsais_place_lms_suffixes_histogram_32s_4k(SA, n, k, m, buckets);
            libsais_induce_final_order_32s_4k(T, SA, n, k, buckets, threads, thread_state);
        }
        else
        {
            SA[0] = SA[n - 1];

            libsais_initialize_buckets_start_and_end_32s_6k(k, buckets);
            libsais_place_lms_suffixes_histogram_32s_6k(SA, n, k, m, buckets);
            libsais_induce_final_order_32s_6k(T, SA, n, k, buckets, threads, thread_state);
        }

        return 0;
    }
    else if (k > 0 && (n <= SAINT_MAX / 2) && ((fs / k >= 4) || (LIBSAIS_LOCAL_BUFFER_SIZE / k >= 4)))
    {
        sa_sint_t alignment = (fs - 1024) / k >= 4 ? (sa_sint_t)1024 : (sa_sint_t)16;
        sa_sint_t * RESTRICT buckets = (fs - alignment) / k >= 4 ? (sa_sint_t *)libsais_align_up(&SA[n + fs - 4 * (fast_sint_t)k - alignment], (size_t)alignment * sizeof(sa_sint_t)) : &SA[n + fs - 4 * (fast_sint_t)k];
        buckets = (LIBSAIS_LOCAL_BUFFER_SIZE > fs) ? local_buffer : buckets;

        sa_sint_t m = libsais_count_and_gather_lms_suffixes_32s_2k_omp(T, SA, n, k, buckets, buckets == local_buffer, threads, thread_state);
        if (m > 1)
        {
            libsais_initialize_buckets_for_radix_and_partial_sorting_32s_4k(T, k, buckets, SA[n - m]);

            libsais_radix_sort_lms_suffixes_32s_2k_omp(T, SA, n, m, &buckets[1], threads, thread_state);
            libsais_radix_sort_set_markers_32s_4k_omp(SA, k, &buckets[1], threads);
            
            libsais_place_lms_suffixes_interval_32s_4k(SA, n, k, m - 1, buckets);
            libsais_induce_partial_order_32s_4k_omp(T, SA, n, k, buckets, threads, thread_state);

            sa_sint_t names = libsais_renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(SA, n, m, threads, thread_state);
            if (names < m)
            {
                sa_sint_t f = libsais_compact_lms_suffixes_32s_omp(T, SA, n, m, fs, threads, thread_state);

                if (libsais_main_32s_recursion(SA + n + fs - m + f, SA, m - f, names - f, fs + n - 2 * m + f, threads, thread_state, local_buffer) != 0)
                {
                    return -2;
                }

                libsais_reconstruct_compacted_lms_suffixes_32s_2k_omp(T, SA, n, k, m, fs, f, buckets, buckets == local_buffer, threads, thread_state);
            }
            else
            {
                libsais_count_lms_suffixes_32s_2k_omp(T, SA, n, k, buckets, buckets == local_buffer, threads);
            }
        }
        else
        {
            SA[0] = SA[n - 1];
        }

        libsais_initialize_buckets_start_and_end_32s_4k(k, buckets);
        libsais_place_lms_suffixes_histogram_32s_4k(SA, n, k, m, buckets);
        libsais_induce_final_order_32s_4k(T, SA, n, k, buckets, threads, thread_state);

        return 0;
    }
    else if (k > 0 && ((fs / k >= 2) || (LIBSAIS_LOCAL_BUFFER_SIZE / k >= 2)))
    {
        sa_sint_t alignment = (fs - 1024) / k >= 2 ? (sa_sint_t)1024 : (sa_sint_t)16;
        sa_sint_t * RESTRICT buckets = (fs - alignment) / k >= 2 ? (sa_sint_t *)libsais_align_up(&SA[n + fs - 2 * (fast_sint_t)k - alignment], (size_t)alignment * sizeof(sa_sint_t)) : &SA[n + fs - 2 * (fast_sint_t)k];
        buckets = (LIBSAIS_LOCAL_BUFFER_SIZE > fs) ? local_buffer : buckets;

        sa_sint_t m = libsais_count_and_gather_lms_suffixes_32s_2k_omp(T, SA, n, k, buckets, buckets == local_buffer, threads, thread_state);
        if (m > 1)
        {
            libsais_initialize_buckets_for_lms_suffixes_radix_sort_32s_2k(T, k, buckets, SA[n - m]);

            libsais_radix_sort_lms_suffixes_32s_2k_omp(T, SA, n, m, &buckets[1], threads, thread_state);
            libsais_place_lms_suffixes_interval_32s_2k(SA, n, k, m - 1, buckets);

            libsais_initialize_buckets_start_and_end_32s_2k(k, buckets);
            libsais_induce_partial_order_32s_2k_omp(T, SA, n, k, buckets, threads, thread_state);

            sa_sint_t names = libsais_renumber_and_mark_distinct_lms_suffixes_32s_1k_omp(T, SA, n, m, threads, thread_state);
            if (names < m)
            {
                sa_sint_t f = libsais_compact_lms_suffixes_32s_omp(T, SA, n, m, fs, threads, thread_state);

                if (libsais_main_32s_recursion(SA + n + fs - m + f, SA, m - f, names - f, fs + n - 2 * m + f, threads, thread_state, local_buffer) != 0)
                {
                    return -2;
                }

                libsais_reconstruct_compacted_lms_suffixes_32s_2k_omp(T, SA, n, k, m, fs, f, buckets, buckets == local_buffer, threads, thread_state);
            }
            else
            {
                libsais_count_lms_suffixes_32s_2k_omp(T, SA, n, k, buckets, buckets == local_buffer, threads);
            }
        }
        else
        {
            SA[0] = SA[n - 1];
        }

        libsais_initialize_buckets_end_32s_2k(k, buckets);
        libsais_place_lms_suffixes_histogram_32s_2k(SA, n, k, m, buckets);

        libsais_initialize_buckets_start_and_end_32s_2k(k, buckets);
        libsais_induce_final_order_32s_2k(T, SA, n, k, buckets, threads, thread_state);

        return 0;
    }
    else
    {
        sa_sint_t * buffer = fs < k ? (sa_sint_t *)libsais_alloc_aligned((size_t)k * sizeof(sa_sint_t), 4096) : (sa_sint_t *)NULL;

        sa_sint_t alignment = fs - 1024 >= k ? (sa_sint_t)1024 : (sa_sint_t)16;
        sa_sint_t * RESTRICT buckets = fs - alignment >= k ? (sa_sint_t *)libsais_align_up(&SA[n + fs - k - alignment], (size_t)alignment * sizeof(sa_sint_t)) : fs >= k ? &SA[n + fs - k] : buffer;

        if (buckets == NULL) { return -2; }

        memset(SA, 0, (size_t)n * sizeof(sa_sint_t));

        libsais_count_suffixes_32s(T, n, k, buckets); 
        libsais_initialize_buckets_end_32s_1k(k, buckets);

        sa_sint_t m = libsais_radix_sort_lms_suffixes_32s_1k(T, SA, n, buckets);
        if (m > 1)
        {
            libsais_induce_partial_order_32s_1k_omp(T, SA, n, k, buckets, threads, thread_state);

            sa_sint_t names = libsais_renumber_and_mark_distinct_lms_suffixes_32s_1k_omp(T, SA, n, m, threads, thread_state);
            if (names < m)
            {
                if (buffer != NULL) { libsais_free_aligned(buffer); buckets = NULL; }

                sa_sint_t f = libsais_compact_lms_suffixes_32s_omp(T, SA, n, m, fs, threads, thread_state);

                if (libsais_main_32s_recursion(SA + n + fs - m + f, SA, m - f, names - f, fs + n - 2 * m + f, threads, thread_state, local_buffer) != 0)
                {
                    return -2;
                }

                libsais_reconstruct_compacted_lms_suffixes_32s_1k_omp(T, SA, n, m, fs, f, threads, thread_state);

                if (buckets == NULL) { buckets = buffer = (sa_sint_t *)libsais_alloc_aligned((size_t)k * sizeof(sa_sint_t), 4096); }
                if (buckets == NULL) { return -2; }
            }
            
            libsais_count_suffixes_32s(T, n, k, buckets);
            libsais_initialize_buckets_end_32s_1k(k, buckets);
            libsais_place_lms_suffixes_interval_32s_1k(T, SA, k, m, buckets);
        }

        libsais_induce_final_order_32s_1k(T, SA, n, k, buckets, threads, thread_state);
        libsais_free_aligned(buffer);

        return 0;
    }
}

static sa_sint_t libsais_main_32s_entry(sa_sint_t * RESTRICT T, sa_sint_t * RESTRICT SA, sa_sint_t n, sa_sint_t k, sa_sint_t fs, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    sa_sint_t local_buffer[2 * LIBSAIS_LOCAL_BUFFER_SIZE];

    return libsais_main_32s_recursion(T, SA, n, k, fs, threads, thread_state, local_buffer + LIBSAIS_LOCAL_BUFFER_SIZE);
}

static sa_sint_t libsais_main_8u(const uint8_t * T, sa_sint_t * SA, sa_sint_t n, sa_sint_t * RESTRICT buckets, sa_sint_t flags, sa_sint_t r, sa_sint_t * RESTRICT I, sa_sint_t fs, sa_sint_t * freq, sa_sint_t threads, LIBSAIS_THREAD_STATE * RESTRICT thread_state)
{
    fs = fs < (SAINT_MAX - n) ? fs : (SAINT_MAX - n);

    sa_sint_t lms_threads = threads;
    sa_sint_t m = libsais_count_and_gather_lms_suffixes_8u_omp(T, SA, n, buckets, &lms_threads, thread_state);
    sa_sint_t k = libsais_initialize_buckets_start_and_end_8u(buckets, freq);

    if ((flags & LIBSAIS_FLAGS_GSA) && (buckets[0] != 0 || buckets[2] != 0 || buckets[3] != 1))
    {
        return -1;
    }

    if (m > 0)
    {
        sa_sint_t first_lms_suffix    = SA[n - m];
        sa_sint_t left_suffixes_count = libsais_initialize_buckets_for_lms_suffixes_radix_sort_8u(T, buckets, first_lms_suffix);
        sa_sint_t middle_m            = n >= 65536 ? libsais_count_middle_lms_suffixes(SA, n, m) : 0;
        sa_sint_t middle_lms_suffix   = middle_m > 0 ? SA[n - middle_m] : 0;

        if (threads > 1 && n >= 65536) { memset(SA, 0, ((size_t)n - (size_t)m) * sizeof(sa_sint_t)); }
        libsais_radix_sort_lms_suffixes_8u_omp(T, SA, n, m, flags, buckets, lms_threads, thread_state);
        if (threads > 1 && n >= 65536) { memset(&SA[(fast_sint_t)n - (fast_sint_t)m], 0, (size_t)m * sizeof(sa_sint_t)); }

        libsais_initialize_buckets_for_partial_sorting_8u(T, buckets, first_lms_suffix, left_suffixes_count);
        libsais_induce_partial_order_8u_omp(T, SA, n, k, flags, buckets, first_lms_suffix, left_suffixes_count, threads, thread_state);

        sa_sint_t names = libsais_renumber_and_gather_lms_suffixes_omp(SA, n, m, fs, threads, thread_state);
        if (names < m)
        {
            if (libsais_main_32s_entry(SA + n + fs - m, SA, m, names, fs + n - 2 * m, threads, thread_state) != 0)
            {
                return -2;
            }

            libsais_gather_lms_suffixes_8u_omp(T, SA, n, middle_lms_suffix, middle_m, lms_threads, thread_state);
            libsais_reconstruct_lms_suffixes_omp(SA, n, m, threads);
        }

        libsais_place_lms_suffixes_interval_8u(SA, n, m, flags, buckets);
    }
    else
    {
        memset(SA, 0, (size_t)n * sizeof(sa_sint_t));
    }

    return libsais_induce_final_order_8u_omp(T, SA, n, k, flags, r, I, buckets, threads, thread_state);
}

static sa_sint_t libsais_main(const uint8_t * T, sa_sint_t * SA, sa_sint_t n, sa_sint_t flags, sa_sint_t r, sa_sint_t * I, sa_sint_t fs, sa_sint_t * freq, sa_sint_t threads)
{
    threads = n >= 65536 ? threads : 1;

    LIBSAIS_THREAD_STATE *  RESTRICT thread_state   = threads > 1 ? libsais_alloc_thread_state(threads) : NULL;
    sa_sint_t *             RESTRICT buckets        = (sa_sint_t *)libsais_alloc_aligned((size_t)8 * ALPHABET_SIZE * sizeof(sa_sint_t), 4096);

    sa_sint_t index = buckets != NULL && (thread_state != NULL || threads == 1)
        ? libsais_main_8u(T, SA, n, buckets, flags, r, I, fs, freq, threads, thread_state)
        : -2;

    libsais_free_aligned(buckets);
    libsais_free_thread_state(thread_state);

    return index;
}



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
#define LIBBSC_CPU_FEATURE 0
#define LIBBSC_CPU_FEATURE_SSE2 2
#define LIBBSC_CPU_FEATURE_SSE41 4
#define LIBBSC_CPU_FEATURE_AVX 5
#define LIBBSC_CPU_FEATURE_AVX2 6
#define LIBBSC_CPU_FEATURE_A64 7
#define LIBBSC_NOT_COMPRESSIBLE (-1)
static inline int bsc_bit_scan_reverse(uint32_t x) { return x == 0 ? 0 : 31 - __builtin_clz(x); }

struct BscLut {
    std::array<int16_t, 4097> stretch{};
    std::array<int16_t, 4097> squash{};
    BscLut() {
        for (int i = 0; i <= 4096; ++i) {
            double p = std::clamp((double)i / 4096.0, 1.0 / 8192.0, 1.0 - 1.0 / 8192.0);
            stretch[i] = (int16_t)std::clamp((int)std::llround(std::log(p / (1.0 - p)) * 256.0), -2047, 2047);
        }
        for (int d = -2048; d <= 2048; ++d) {
            double p = 1.0 / (1.0 + std::exp(-(double)d / 256.0));
            squash[d + 2048] = (int16_t)std::clamp((int)std::llround(p * 4096.0), 0, 4096);
        }
    }
};
static const BscLut G_BSC_LUT;
static inline int bsc_stretch(const int p) { return G_BSC_LUT.stretch[std::clamp(p, 0, 4096)]; }
static inline int bsc_squash(const int s) { return G_BSC_LUT.squash[std::clamp(s + 2048, 0, 4096)]; }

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
"UKhzOzM6Y/pQUOE7P2P6+ulQ4RczP89j6VDhFxf5zwEUUOEXF2JoOhRQ4RcXoGynFFBBFxegz5RQUEFwoKDPBHJy2/ff3mxsPYDYyjtkbAw9gPUZDWfihD0U9fv351RoPRT1n+9Z+1Q9FBT7SPpnhyIUFOhkaPs6Ij0U7WdIfWhykdv3ez86BID1jvdnOjr6FL6ODWdkaNo9vvWS73fibD0U7RnioOC3PRT1DscEbGwiFBT7SFIBbCIUFH19L+JogJfb93c/DGxVnNvb52Q6bF6Jl9sHZFlsXoC+GUjnP2g9SZfbDlngwDI9lzgG6Gi3Mj2X7UjjaGiZPRTt6EhobHKRc5tk4mxsgPXb5+cvWQQ99Y5K52ho/z0U9Y7nUrHAPRT1ki8OjN49FBSSWX3P+j0UFJJkaM/PIhQUfX2g4myActu3pGTi+vyAuBlnL1loXoC+GQ4vfWheVb4aDi9oSDJVFJMOEg7AMj2QIRotDn0yPZAaDmT8wJk9FBoSSMDAcpfb98dinvpVvpcG51moWV6Avo5nWVloXoC+GQ4OfWheFL4ZDujoLzI9vp8OSBllMj0Un+hZfWyZPRQafWfAaICX2/f3Pz9sVZyX2+dkL2xeiZfbDg5ZWV5VlyEOWVnoMlW+IQ4OWWgyVb6CDg6HwDJVSSEODmhomT0UGuhZwMCR2/ebrG46ohT1jjtSY2c6FPWOGWdZ588U9Y6O56DWbBQUjpJ9DqfAFBSODWegz6IUFBRSfaDPBCIUFH2goOJscpfb9/c/OvpVnJfb5+M6bF6Al9vnLzrAMoD19FkvDmwygL44Zw4Omz1FvgZnaIdUPT0UGg7naJqZPRTt6A5ZaHLb2/d3TwwEgJfb2+czOgQ9vpfb52SgVD2A9Rln6BJQPRT1GWfbY2g9PfWCkuhZbD09vhlZwGj6IhQU7eh94miAl9v3d08WBFWX2/f3Pz/iXomX2+dkWeJeiZfb5y9ZWTJVl9tnLzo6MlWXOOhZWeIyVZeRDugvaJk9FO3oWQtocpHbm0Ev4p6ActsNWX1ss4AU9ftnWVkOPRT1jufnYxQ9FPX7DhI6wD0UFPUtOgQBPRQUUOegz2wiFBR9fX1jaICX2w1kZGdsVYCX7ZNnf8BegL4hDi9Z415VviGHhw4QMlW+kA7oyWcyVUkaDi1nczI9FBQOLVkLmT0UGoeHycCcl9sN92RiolWcl47nZ59oXoC+OA5IL+JegL4hDi99aDKAvhoODiFIMj2+Gg4SZPkyPb4aLWchSJk9FBqHfcDAnJfb22Rk4mxViZfbDuhZaFWJlyEODllIPFW+IQ4OLUgxVUkhDg59wDFVSSEODg7AMVVJIQ4OLcCZNyCah4fAwBsIjixnMz8EuhTYBgNnOjoikNgIe/86tT2+jgYX4kgEWBQ4nzNzQwQcCFAsGSEMgyIUKthdKRk/IlAUfUj/5/rB1dvb9387ovzV2HyS7fJ9Mr6+sw777gYyVfX1Kp+QcTLk9QY7C2yoPaEUKoaK4bVeFBq4N9Xu9CI9FFCfUmhsG2HYBmdm4mhpYb6Cn1IAKTJFvpOSDufbMhT17e1LfmQyD/wVkj36wDIkSb6vC/sAWD3pBeh/AEciPRQaEi0sKYCX2/f3MzriVWGX2/f355teYQm4kmgGYzIlvhlZP2yTMr6+uJ/6kKpYRWG9h2ghh5nCI1BnKH0ZmT2+7Rln+mgbgI6SklCR4vzkvlBn6A+TXj0IBgcsoosyPZCzGb9gDD1p6xKSh29jMj0UPbeb57RYPcUt8PrbQCI9FBpZZ33FgJeX26gvOp5VgPWXhui4wF6ACOtrL5FIMsIUFK0am5AyPSQOUn3tYzJpFBsOiafrMj2vur4cbH+ZPTYagVkabPxh2BkHC5/iXvy+9euH+xIy/L4IIX2Q4lhekCrKDS39WF5hGw5dmcBYPT0JZ+T69Fg9kBQO6BKKmT09mhrXEsCAnNvb92Q/bPxhl5fvZ2fnXlW+9J+N6RIyVZwILQ5IhTJeviEOh59QMl5JJRQOm52ZXiX1GsCZRJk9IBqB6BLAG+s4ODv5LeI9viEZny9o57o2FBqXUPmSPT3rBsBIUgQigEkSwF3oADIC7RTm+jShExQUbee+MWYi1xQa9Da3fYCX2/f3+Z5sVYmXedvoO1Bevr6O7+gGTF5JvRrt95xaMj2VkAWyMUQk8t2wn/sKBjJJGpC+UgDlIj0UFGd9L3TC1Zfb5+czaF6h1ZcHkgf5MiO+9RkS+6UyRb717ZJIeDIkSZMZviJImTJJ11kZeEeZV5AOvTckp5k9FBSBkzlzgJfb93d3DPpVnNvb9z8/+V6Jl9sNZC9IMomXRg5ZZ/cxVb4ZfffAijJFvoIO/+NkMVW+6Q4SWfeZPRQagUgOwBsJgpKRfX3iuhsIITiRDmhePfUhUMdbwDK6kGfowvfCMj0265iE9OQ9PZC+tBXEvDI9kH0zSgBymT0UGkjomtacl9vbn2QHB1WJlwg49Z+3XlW+9Y4JFg0yVb4V9HLJLTJeviFIpWgYMj0UE1BcCVoyXiDrxXHqwJk9PRqBhxIv/JyX7R1nZ2hegL7tDodI3178vhoOGhpoMl5FFCEvh0gyXkk2Dody+VgyFAL1xbw6WD09uoeZiLmZPT3Fh4fJwJyX29vo6NxsVYmXFejoWeg8iZchDujohzxVSSEO6BJoMVVJGw4OIcAxXklJh4eH+TE8SZohLX0PmTcgmoeHh8AAb/d3Tz6nWgCC9zszPrVlAHWO93Gg4AEAggY7P5RjtQDNSpI7dmhUAHlBd5KMqAEAviwePt5leQBKQYRwFrVlANv3d08W7loAl9v3dz4W1gCX2/feP2MBAAXb94RjbLUAIdt3lD7PbACX24RkjOK1ABIshD+g4mgAl7Z74AzuZfT390/gAAAAgNv3xwAAAACAMJOUAAAAAKowjnwAAAAAgE2fNQAAAAC6uLcAAAAAACCOU88AAAAAFBT3OAAAAACX9/eiAAAAAJzb9/9UAAAAnJfb4C4AAACAl9tzaQAAAICX2zMAAAAAVZfbwAAAAACAl28AAAAAAD2R2w0AAAAAANv3d08+FtYABdv3M5Q/+gCJ2+8zOqA/ANjb92SeorUA9LMDMzo+FgCJ2wZ3Yz76AJeCzGSenioA1cqMhGME+gDb93dPFu5aANv393dPFtYAl9v3d0/PBACX2/d3DM8EAJfb93EMDNYAl9v3NQzPBACX6ntPTwTWAJf3Ht4MBNaX9/c+ggAAAICX2zWSAAAAVZfb4KIAAABVl9v9AAAAAF71KYQAAAAAXnKOfgAAAAA9cttUAAAAAD1y2zMAAAAAl/f3FmUAAACc2/eedwAAAJzb2+AAAAAAnJfb/9AAAABVl9v/oAAAAFWX278AAAAAVZfbDAAAAABVl/dZAAAAAADb93c1Fgy1ANvb9zN2+gQABcqbOucMYwBNswb5c5QSALgqg39sBGwATZGzPz8EcAC7SgZZx2PPAL6Rt/micfoA2/d3TxbuWgCX2/d3Ygz6AJfb93fgogEAl9v3d+JsbACX2yd3/z61AICGm5s6tToACW/3cbVs+gCX2x9fomxUl9v3IAAAAACAl9stngAAAIBybU8AAAAANnL3AAAAAADC9QiSAAAAAMIU24sAAAAAwjhIAAAAAAA9FJdyAAAAAJfb9/+hAAAAnJfbHgAAAACAnNvE0wAAAFWc2+IAAAAAVZzbeQAAAABVvpd0AAAAAFWAvkIAAAAAXoCXWY4AAAAA2/f3T3YWBACX2/d3Pz/6AJfb28f5oOIAl7jv397gzwC+ggfnOj8BABTbc2R2otYASfRKOzrAWgB1kZKMOqIBANv3d08W7loAl9v3d08M+gCX2/d3DKK1AJfb9zNPolQAl9v3cZQMVACX2/feDAT6AJfbt3c+YwEAl9sf3gz6VJfb9/8AAAAAnJfbvwAAAACAnJc1AAAAAFW+26AAAAAAVYAFMQAAAABVifWpAAAAAF6AvgAAAAAAPYDbhQAAAACX2/c6/wAAAJyX29weAAAAnJfb2wAAAACcl9ubMAAAAFWc21laAAAAVZzbbAAAAABVnJfeAAAAADyc28AAAAAAAMizUjM/Y/oAdY7vZ99n+gBhbw3jL44EAHRIO4HH37UAONTVLM9+AAAKuH5rHjPWAJgUQuhu5rUAdZKS4zVjBADb93d3PgzWAJfb94x3Y2wAu5f3Mz+1xwDUbds7ntbPAAg0KHaM7u4A0NuEZKeF4AAp044Zf2QHAJFgn25jM2WA9A07AAAAAPxL2+ikAAAA/PUJOQAAAADCgCzcAAAAAFfUfQAAAAAAVSQUAAAAAAAyFOQAAAAAALqAUDMAAAAAnNv33HYAAABhl9uoAAAAACO+l2QAAAAA8qqwygAAAABeqpctAAAAAFWQNAAAAAAAVaqRAHEAAAAiFPRIAAAAAADV21Ks+T/6AGF5ylIz+ToAYQmRkp9dwABhuAZZFEEAAJCCSFINLWcA1RrY5/o6+gCWFJNZmA21ADAJkmc6aGgA2/d3Tz6n1gCX2/d3Twz6ACvb93c1PwEAl9u33z+i7gB42yesbJ61AJDlH3ti+QQAcm1SOjqg4ADw2zszYmNl/Njb2wIAAAD8vpecAAAAAF6AeQ2nAAAAXjawVgAAAABYGwgAAAAAAFeAhlwAAAAAmaF1AAAAAAAywvUoAAAAAJzb9z4BWQAAYdvb+QAAAABVl9vmAAAAAPy920YAAAAA/JxNWQAAAABelXgMAAAAADecfL0AAAAAXvDbxwAAAAAARm9SMzM6+gAJGe8HUmMOAAkmB/QcYjoA6/V5e7VBAQAc9bCSzboBAFXteMCwrwcAzRQCZDMqSwCckRJiOzvAANv3d08MBNYAl9v3x95jogCX26h3L9anAJx492R3PmUAu8hkPwePcwCVl/c64y6UAEAF24mg1gAAu9v3nmIE+oDV22gAAAAAwgltwz8AAABVvvQAAAAAAF5huCgAAAAAXhteAAAAAAATVZcAAAAAADI97QAAAAAAaRyRkAAAAACX29t3vgAAAJyX26AAAAAAVYnbMwAAAABVnL4AAAAAAFWcYQAAAAAAXpyfAAAAAABeFGDzAAAAADwU25oAAAAAAJfb76z5bPoAvbjKknuebABh1UoGc+hsAGHVGcov4HYASesZkpQ6aACAFJMzfi6iAIDzSrA6+i4AgPWSO9/6ZQDb9/d3PgTWAJfb9/feDAEAl9v3ZGI6BACXl/fH4KK1AJzb95t7tVQAnNv3x2Ke/wCJl22sMyvfAJzbqN4M+lRh1ZdsoAAAAFVhl70AAAAA/GG+KwAAAABeYfVMAAAAAF66yQAAAAAAXlWq2AAAAAAyPbirAAAAADKAk2gAAAAAl9vbZBIAAACcl9v3AAAAAFWcl3IAAAAAVZyXQAAAAABVnJfFAAAAAFWcl1oAAAAAPJyXZAAAAAA8nJdsFgAAAFCRc2RP3mNlugiOn6w6AWw9FBU7ni9obDaQ+zvjZ+LWItQUZ3E/+rUUCY7fSKJUxxQUuH1wYm/WIhSOkn0vnvpyctssM2M/BF6A9UYzL27JMj2+SnzHfQgyG/Xr6Hmi4jIiFOh8ghO1PQ+CGucWeAA9PZASNpCm1iIUFPtZZOjicpHb9xBinlReviaR52egaD0UvhkOZ+JoPaEISucz+aA91LiRB+J7fTI96yyobtcEIhQU7RhmfWciFBR9Z2RoVICX2/d3nmM/XqEm6gdnH0hegL4Zs37AWTLyvhnTwLVIMlW+S0gZdj8yPUkDEhKmEDLC9QZZxctsmT0UGkh9QmiAkZH3e5Rsz16Q9SqfZ+KePRSTnzuSwEg9PRrYDm33+T1FeBLbAgf6PT2+9a/uz/o91xk4fVnuzyIUFH0HfWRUgHKR92T5X1RegL4ZZxlo+jL8viEaZy8vMj317Wd9tsBYPfWTrFnGOjI9vhRnEgcbmT0U7ZCsh2WZPRTtEmdnaICX2/f3P+IEXoCXjjvoOmxekL4GZ/kamzJe9YYOUqf6MjYU+yqBP8cyPb6TfQZ9+jI9detzecBUmT0UfWT7bEiAl9v393cMBF6cl9sNZ31sMkWXGUjoZwwyVb4VDlkaoDJVviEODg5oMl5JIQ4vEmiZPb4aDi+BtZk9FO0OWVlUcpENfjpjnqK6vpEqLxL5bF6Qju3n4vnLMhST7WfisM89FBQSEpK6Wj0UFAdMfugBIhTYfVMSs2wiFBR9UBS1wID020H5+zMvXoC+ISzAL0he/L647RDIUDI9GxqmwOJ3Mj2AEmTAmVoyuhTXfcMA9DI9FI8Yv09omT0UFIF96ENykZGb+WJsVF6A9e1nZ2c7XoC+nw7j/8AyPb4aDlljojI9FAhILy0EMj0UyQ59WVQyPb4S7XEB+pk9FBISZy9UgJfb92Q6bOJegL7tSAfjaF5VviEOSIdZMl6AIRoSfWcyXpAaLUjAaDJeSZOfSBpUmT0UHBoOwOuZPRQaEllnaICX2/f34uJUuvMIGegHP0heG74tB/v55zJJFAMO8m7BMmm+Ig5I+hIyPQiO+WxoLzIymvtfHQD6Ij0UGn0U4GyAnJcsiGegbF6AvvUdL/psXlW+IQ7nl80yXr4aElmHWTJevpAafb/nMj2QGhJZDviZMr6+SGgJ7pk9FBoSLcDigJfb9/fibARegPUwZy+HL15VvpNnZ8DAMlW+GhoO32wyPRQhDsAHwDJeFBQOMxdsMj1JFC8OtS2ZPRQaEg59wJyX2/dkZDr6VYmXFejoWWg8ib4VDuiHaDFVviEODuiHMVVJIQ4SWcAxXkkhEg7AwDE8SSEOEuhomTcgmoeHh8C6kNifOzpn+l42CZJn/2NjE1WQksoNtS8yoSpzOz9GU1hFGXDnXtt7ApADgTpksf89NhnKoJ0AASIUFDugSC9sugjY7+8Hd5syG9j1GVJVbVg9vpOb8hbAMpYUBdiQBI9YXpDtZyTREaNYJB3o55QKozccpA9IShki5OvtgfVlYfxh1e0HZzpoWPy+OBqSaGxYXjYhGg7AaFheNjYhLXPKWLobNg4uEudYMhQ5Eh1kOgo9FIl42Giaoz02GhoZaMC6YdV5B2Yv+l5VnBkOSGxoMmm+6xr1BmVYE5CC7cCHQzJpPXV1UcMnWD2QGvEopgBYNyLkkh9LGpkyNsFnyZLi5OvYBlJnh2gTupAZb+uTZzIyvvsUL4ToWPLC62ea+gAyRUNnon6/LTICkxks7Z8AmWm4v5Dt40OjPb4aL0doAIDYhu9SL/kvXiO+kJDtKeheXhSQ7Wcf8FhpkOufFjPgMj3r7Wdnn0MxAhSQ7e2NspkTkJBnZ58HmT2QkGdnMxK6Ydh8SAcH4jL8CSbKSMA6WF6hOBpzUJJYJEk2LcX6/1g9vhT7Z5O1mVdJcrS2LW6ZPTb7+3h+ipk9GxqTRIcaVZzb2/czbGxepZfbn2ZZ4jFVnPUOki0OMmm+FehIWdSZPfMh7fVSO1g9RZwSU2ZAmTK+CBL78gCZPRQaEkiOxbqQ9ThZfTh/E7oICFmE6J4yutST5+33aDI9vi0OTw8UMljCgSIbyj5YPb4ygJdJolhp1xoaV49coz3XFMV8DsD8gLh5kui5P15eoekR4/YiWF7dHOgWJddYRRRLbcDTwTI9vhyG6ZfgMl496HeKAABYMsLC/FwKAJk9FJAZ/MVW/Py+OB1nn2hY/DY2GoHJwFheNhoOxGfAWDI2NhItGsBYMjY2GofFaFgyPcU2DqbACjI9xcASWAoKWD3Fh4fAwPyA1e1nB0jAXlW+6w5ZkwhYXkU2IUhnbFheVTaHh3JVWDJFkIevk6NYMj09GiqbwJlYXiQ4856cCpk9PdL7h8C68PXrGZqFThO6kBQhZyzAMvwUUH2G0R4yMkkaGX3efTJXwusyhJdsmWnUMslRAPmZIkVnPWoAAJk9uhoUFAcRgJyXylJom5FeVb7Yn5D9bF5evpM4kmRnMl6Q1BKxrsgyaZAUZOt6rlgykFfYWZ/7mTKQwhQItfOZPT2QkO0SaPxhCe0OSJJoXvy+NhotL2hYXjYahxpSwFhePZoOSGdnWDI9AhqTWC1YMj0UDgL+RpkyMld97YkTClg9xRqHGsBVnJfbSEjobF7yqhUOEhlnXlW+IQ4twGgxXkkhDugVLzFeRdQOWQ4iMTLCaYdhLVCZNz0kIa0VXJkyPZqHh4fAACz3d08W7voA2LM7Mwxj+gC4szszlGP6AGGzZHa1BKIATr+EPoTu+gC7s/k1bNb5AI8Hm+A7z08A4UFxY6fWZQDb93dPFqfWAJfb93eUFtYATdv3TwwEBACX935xlAR2AP2oHk+yZQwAl7+D3vpGAQAFg3c+/28BACb3d+CntVSX9/diZQAAAGHYKXYAAAAAYSaOYkAAAACx9LPgAAAAAID0s2gAAAAAPfRBAAAAAAAi298AAAAAABQHUvoAAAAAl/f3FgAAAACc29ugAAAAAGGX2wwAAAAAVdvKDAAAAAAbbXOUAAAAAA+XUuMEAAAAgPS/AAAAAAAUkfeeoAAAAADb93dPPhZlAHjb93czPvoAl9v3d2IM4gD0LEQzbGWiADD3O+f/588A67OBd3bPZQBL9x7eY+7PAAW2d09jzwQA2/d3TxbuWgCX93dPPqfWAJf3d08+7mUAl/d3shbPAQC793dPFgTWAIu/d0+nBFoA2793Tz7u1gB493d2pwTWl/f3BL8AAACq29viAAAAAIB5270AAAAA/AYNVAAAAABh9eE+HAAAAICXqPoAAAAA/DjhPgAAAAAPkcrWAAAAAJf39+7iAAAAnNv3ovkAAACc2/fiAAAAAJzb9xYAAAAAgNv3NQAAAABV2/d2AAAAAFXb9+IAAAAAgNu/ogAAAAAA2/f3bk9sZQDV2O8zP6JsAGHY7zM/FsAA800Z+ToqZQBhBrM/tZ76ALG4fJ6iZacAIW1SZO7WLQD0jjsz4mUEANv3d08WBAEA1dv3dzoE+gDV2/c//2wMAIBOtqTgZGgAnNusEKJsYgD12/d3YwRaAJd53hDeYj4A9ds7NTq1AfTb9y8AAAAA/GHbeAAAAAD8gHnmAAAAAPxhCMEAAAAA/IB8ywAAAAD8gAMJAAAAAF4hZ24AAAAAPRQpbgAAAACX2/fiAAAAAGHV2yEAAAAAVZyXPQAAAABVnJE3AAAAAPyA270AAAAAXpyObAAAAAD8vtsAAAAAAD2+NJl9AAAAANv393cWzwEAl9vbx3eU+gDVl+Xn72czAJdtyuEXoG8AlY7vOwQhbAC+jtsXYyIAANXbOw06Rn8Al5FSnk811gDb93dPPu5aANvb93dPzwQAl9v3dzqi+gCX2/dxoPr6AJfb924MAdYAl9t+Oj7WFgCX27//pz9UAJfbft5ZWlSX2/dEAAAAAGHV22YAAAAAVdXbbQAAAABVgI7iAAAAAPyAnyoAAAAA/ICG8AAAAAA9gI4AAAAAAD2+eAoAAAAAl9v34C0AAACcl9vjgwAAAJyX228AAAAAVZzb2gAAAABVnNuoAAAAAFWc2w8AAAAAVZzbdQAAAABVnNvZAAAAAADVszszP2P6ANWzOzMzbAEAYU7Kez86VAAFs8o7Om76ACWGSnBlZQEAk5EGZ3ZS+gC6s/8EYp5nAKZKzDM/BGUAeb+/dz6n1gCw27+ET89sAN3v73vgY6IA3U7ve6eF/wA2Dah3nuGfAHmO7+Nk1ToAJDC/sjWsdgBNbSjg3vn6YdjY48AAAAD8YdjUxQAAAF6W2IdqAAAAMpDpogAAAABXNgl2AAAAAFg2cuoAAAAAMSXhYwAAAABY8+ueAAAAAGF52389XAAAYdXbSMsAAAD81eo0AAAAAF7w0+wAAAAA/HJLOgAAAAAPiZEAAAAAAPyqGAAAAAAAQPW5yAAAAAAAedu/Mz9j+gAFedus+Z5sAJzYs6xnB/oAYY6RZ3sb4wDdgnkoeztoAI/1Ut4XZKMA8cpKnxN6QwCweVJn+fpsAKm/d08+p9YA2/f3dz4M1gAF2/d3PwwBANXbd3eUYwEAu793jOAE7gAm28c/7gEEABjvKBayOlQAqb93sha11mF52/n6AAAAYdXYLwAAAABACWstAAAAAFXVRsQAAAAA/GGGfAAAAAA81XhYAAAAAEAlTWwAAAAA/PXV8QAAAACFv78+1gAAAJzb26x2AAAAgJfb/+IAAABVl9trAAAAAFWX6tYAAAAAwobbQAAAAAD8OKivAAAAALqRqJLjAAAAAGHYBmbj4mwAYdUZDeNowAD83e2Sx9tsAPzVUMoeKVQApeuOfui7AABhMCofprjAAGHBCIQztbUAG/WfZy9jAQBr2793DAxlANVO28fgovoA1Wss+eg/+gDVaw1IdjWnAGFGqBCEZeUA1Y7o3mTG9QC49KgvbAAAANWRv8c6+Wz8YdgtcggAAPz8vqYAAAAA/PyQcQAAAABY/DamAAAAAFhevu4AAAAAWD31rgoAAABY/DbGAAAAAFj8NlbKAAAAYdXbJy4AAAD8YZcRAAAAAPxh1TQAAAAA/GHVPAAAAABeYZzOAAAAAF4ljgAAAAAAXoCFAAAAAABeYb7zAAAAAADVedszP+JsAGHVee/nbGgAYdUZki87GQCACYvM6DqxAIDY7Wfrkd0A1PXKLfJsAACWIfuZhAAAAJDYqEE6UhIA27+/dz6n1gCX2/d3P2MEAJfb93fj4uIAnNsntzqylAArl9tilIwOAL7bm3BuFpIAvk4fZPkGTQCX27/flARsYdXbDX4AAAD8YdWrjwAAAPz8vjEAAAAA/FVJSgAAAABe/AkAAAAAAF4jnwAAAAAAXsJGAAAAAABewrhvAAAAACvb239jAAAAYZfbwwAAAABVnNu2AAAAAFWc25IAAAAAVarbqwAAAABeqtsBAAAAAF6q24wAAAAAXqrb+AAAAAA=";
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

    std::vector<std::thread> workers;
    workers.reserve(worker_count - 1);
    for (size_t t = 1; t < worker_count; ++t) workers.emplace_back(worker);
    worker();
    for (std::thread &t : workers) t.join();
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
};

inline LzpResult lzp_encode(const uint8_t *in, size_t n, int min_len, int ht_bits) {
    LzpResult res;
    if (n < 1024) return res;
    min_len = std::clamp(min_len, 8, 255);
    ht_bits = std::clamp(ht_bits, 12, 22);

    uint32_t freq[256] = {0};
    for (size_t i = 0; i < n; ++i) ++freq[in[i]];
    uint8_t esc = 0;
    for (int c = 1; c < 256; ++c) if (freq[c] < freq[esc]) esc = (uint8_t)c;

    const uint32_t mask = (1u << ht_bits) - 1u;
    std::vector<uint32_t> ht((size_t)1u << ht_bits, 0);
    std::vector<uint8_t> out;
    out.reserve(n);
    for (size_t i = 0; i < 4; ++i) out.push_back(in[i]);

    size_t pos = 4;
    while (pos < n) {
        uint32_t w4;
        std::memcpy(&w4, in + pos - 4, 4);
        const uint32_t h = hash32(w4) & mask;
        const uint32_t ref = ht[h];
        ht[h] = (uint32_t)pos;

        bool matched = false;
        if (ref >= 4 && (size_t)ref < pos && pos + (size_t)min_len <= n) {
            uint32_t rw4;
            std::memcpy(&rw4, in + ref - 4, 4);
            if (rw4 == w4) {
                uint64_t a8, b8;
                std::memcpy(&a8, in + pos, 8);
                std::memcpy(&b8, in + ref, 8);
                if (a8 == b8) {
                    size_t ml = 8;
                    const size_t max_ml = n - pos;
                    while (ml + 8 <= max_ml) {
                        std::memcpy(&a8, in + pos + ml, 8);
                        std::memcpy(&b8, in + ref + ml, 8);
                        if (a8 != b8) break;
                        ml += 8;
                    }
                    while (ml < max_ml && in[pos + ml] == in[ref + ml]) ++ml;
                    if (ml >= (size_t)min_len) {
                        out.push_back(esc);
                        size_t rem = ml - (size_t)min_len;
                        while (rem >= 254) {
                            out.push_back(255);
                            rem -= 254;
                        }
                        out.push_back((uint8_t)(rem + 1));
                        pos += ml;
                        matched = true;
                    }
                }
            }
        }
        if (!matched) {
            const uint8_t b = in[pos++];
            out.push_back(b);
            if (b == esc) out.push_back(0);
        }
        if (out.size() >= n - 64) return res;
    }

    if (out.size() < n - (n >> 6)) {
        res.applied = true;
        res.esc = esc;
        res.min_len = (uint8_t)min_len;
        res.ht_bits = (uint8_t)ht_bits;
        res.data = std::move(out);
    }
    return res;
}

inline bool lzp_decode(const uint8_t *in, size_t in_len, uint8_t esc,
                       uint8_t min_len, uint8_t ht_bits, uint8_t *out, size_t raw_len) {
    if (in_len < 4 || raw_len < 4 || min_len < 8 || ht_bits < 12 || ht_bits > 22) return false;
    const uint32_t mask = (1u << ht_bits) - 1u;
    std::vector<uint32_t> ht((size_t)1u << ht_bits, 0);

    for (size_t i = 0; i < 4; ++i) out[i] = in[i];
    size_t ip = 4;
    size_t pos = 4;
    while (pos < raw_len) {
        if (ip >= in_len) return false;
        uint32_t w4;
        std::memcpy(&w4, out + pos - 4, 4);
        const uint32_t h = hash32(w4) & mask;
        const uint32_t ref = ht[h];
        ht[h] = (uint32_t)pos;

        const uint8_t b = in[ip++];
        if (b != esc) {
            out[pos++] = b;
        } else {
            if (ip >= in_len) return false;
            uint8_t c = in[ip++];
            if (c == 0) {
                out[pos++] = esc;
            } else {
                size_t ml = min_len;
                while (c == 255) {
                    if (ml > raw_len + 1024) return false;
                    ml += 254;
                    if (ip >= in_len) return false;
                    c = in[ip++];
                }
                ml += (size_t)(c - 1);
                if (ref < 4 || (size_t)ref >= pos || ml > raw_len - pos) return false;
                for (size_t k = 0; k < ml; ++k) out[pos + k] = out[(size_t)ref + k];
                pos += ml;
            }
        }
    }
    return ip == in_len;
}

inline bool qlfc_encode_segment(const uint8_t *p, size_t n, std::vector<uint8_t> &out) {
    if (n == 0 || n > (size_t)std::numeric_limits<int>::max()) return false;
    std::vector<uint8_t> rankbuf(n);
    if (n > (std::numeric_limits<size_t>::max() - 1024) / 2) return false;
    out.resize(n * 2 + 1024);
    auto model = std::make_unique<QlfcStatisticalModel2>();
    const int q = bsc_qlfc_adaptive_encode(p, out.data(), rankbuf.data(), (int)n, (int)out.size(), model.get());
    if (q < 0) return false;
    out.resize((size_t)q);
    return true;
}

inline bool qlfc_decode_segment(const uint8_t *p, size_t comp_len, uint8_t *out, size_t n) {
    if (n == 0 || n > (size_t)std::numeric_limits<int>::max()) return false;
    auto model = std::make_unique<QlfcStatisticalModel2>();
    return bsc_qlfc_adaptive_decode(p, comp_len, out, (int)n, model.get()) == (int)n;
}

constexpr uint32_t kCheckpointCount = 64;
constexpr uint32_t kCheckpointGroups = 8;
constexpr uint32_t kCheckpointWidth = kCheckpointCount / kCheckpointGroups;
constexpr size_t kCheckpointMinSize = 4096;

struct ForwardBwt {
    std::vector<uint8_t> L;
    uint32_t primary = 0;
    bool checkpoints = false;
    std::array<uint32_t, kCheckpointCount - 1> cp{};
};

inline int32_t libsais_suffix_array_forward(const uint8_t *T, int32_t *SA, int32_t n, int32_t fs) {
    if (T == nullptr || SA == nullptr || n < 2 || fs < 0) return -1;
    return libsais_main(T, SA, n, LIBSAIS_FLAGS_NONE, 0, nullptr, fs, nullptr, 1);
}

inline bool forward_bwt_parallel(const uint8_t *input, size_t n, int threads, ForwardBwt &res) {
    if (n > (size_t)std::numeric_limits<int32_t>::max() - 1) return false;
    res.L.assign(n, 0);
    res.primary = 0;
    res.checkpoints = false;
    res.cp.fill(0);
    if (n == 0) return true;
    if (n == 1) {
        res.L[0] = input[0];
        res.primary = 1;
        return true;
    }

    const size_t fs_cap = (size_t)std::numeric_limits<int32_t>::max() - n - 1;
    const int32_t fs = (int32_t)std::min(n / 4, fs_cap);
    std::vector<int32_t> sa(n + (size_t)fs);
    if (libsais_suffix_array_forward(input, sa.data(), (int32_t)n, fs) != 0) return false;

    std::atomic<uint32_t> zero_row{std::numeric_limits<uint32_t>::max()};
    parallel_for_spans(n, threads, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            if (sa[i] == 0) {
                zero_row.store((uint32_t)i, std::memory_order_relaxed);
                break;
            }
        }
    });
    const uint32_t z = zero_row.load(std::memory_order_relaxed);
    if (z >= n) return false;
    res.primary = z + 1;
    res.L[0] = input[n - 1];

    res.checkpoints = n >= kCheckpointMinSize;
    std::vector<uint8_t> boundary_mark;
    if (res.checkpoints) {
        boundary_mark.assign(n, 0);
        for (uint32_t j = 0; j < kCheckpointCount - 1; ++j) {
            const size_t boundary = ((size_t)(j + 1) * n) / kCheckpointCount;
            boundary_mark[boundary] = (uint8_t)(j + 1);
        }
    }

    parallel_for_spans(n, threads, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const uint32_t s = (uint32_t)sa[i];
            if (s == 0) continue;
            const size_t outpos = i + (i < z ? 1 : 0);
            res.L[outpos] = input[(size_t)s - 1];
            if (res.checkpoints) {
                const uint8_t mj = boundary_mark[s];
                if (mj != 0) res.cp[(size_t)mj - 1] = (uint32_t)i + 1;
            }
        }
    });

    if (res.checkpoints) {
        for (uint32_t v : res.cp) if (v == 0 || v > n) return false;
    }
    return true;
}

inline void inverse_bwt_serial(const uint8_t *L, size_t n, uint32_t primary, uint8_t *out) {
    if (n == 0) return;
    if (n == 1) {
        out[0] = L[0];
        return;
    }
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; ++i) ++cnt[L[i]];
    uint32_t bkt[256];
    uint32_t sum = 1;
    for (int c = 0; c < 256; ++c) {
        bkt[c] = sum;
        sum += cnt[c];
    }
    std::vector<uint32_t> LF(n + 1);
    std::vector<uint8_t> ch(n + 1);
    for (uint32_t i = 0; i < primary; ++i) {
        const uint8_t c = L[i];
        LF[i] = bkt[c]++;
        ch[i] = c;
    }
    LF[primary] = 0;
    ch[primary] = 0;
    for (uint32_t i = primary; i < n; ++i) {
        const uint8_t c = L[i];
        LF[i + 1] = bkt[c]++;
        ch[i + 1] = c;
    }
    uint32_t idx = 0;
    for (size_t k = n; k > 0; --k) {
        out[k - 1] = ch[idx];
        idx = LF[idx];
    }
}

inline void inverse_chain_group(const uint32_t *LF, const uint8_t *ch, uint8_t *out, size_t n,
                                const std::array<uint32_t, kCheckpointCount - 1> &cp, uint32_t group) {
    constexpr uint32_t R = kCheckpointWidth;
    uint32_t idx[R];
    uint8_t *dst[R];
    uint32_t len[R];
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t j = group * R + r;
        if (j < kCheckpointCount - 1) {
            const size_t endpos = ((size_t)(j + 1) * n) / kCheckpointCount;
            const size_t startpos = j == 0 ? 0 : ((size_t)j * n) / kCheckpointCount;
            idx[r] = cp[j];
            dst[r] = out + endpos;
            len[r] = (uint32_t)(endpos - startpos);
        } else {
            const size_t startpos = ((size_t)(kCheckpointCount - 1) * n) / kCheckpointCount;
            idx[r] = 0;
            dst[r] = out + n;
            len[r] = (uint32_t)(n - startpos);
        }
    }
    uint32_t minlen = len[0];
    for (uint32_t r = 1; r < R; ++r) minlen = std::min(minlen, len[r]);
    for (uint32_t s = 0; s < minlen; ++s) {
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t p = idx[r];
            *--dst[r] = ch[p];
            idx[r] = LF[p];
        }
    }
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t s = minlen; s < len[r]; ++s) {
            const uint32_t p = idx[r];
            *--dst[r] = ch[p];
            idx[r] = LF[p];
        }
    }
}

inline bool inverse_bwt_parallel(const uint8_t *L, size_t n, uint32_t primary,
                                 bool use_checkpoints,
                                 const std::array<uint32_t, kCheckpointCount - 1> &cp,
                                 uint8_t *out, int threads) {
    if (n == 0) return true;
    if (primary < 1 || primary > n) return false;
    if (!use_checkpoints || n < kCheckpointMinSize) {
        inverse_bwt_serial(L, n, primary, out);
        return true;
    }
    for (uint32_t v : cp) if (v < 1 || v > n) return false;

    // Stable counting-sort construction of LF is parallelized with per-worker
    // histograms and exact per-worker symbol bases.  This preserves the same LF
    // permutation as the serial construction while avoiding a large serial pass.
    const size_t workers = std::min<size_t>((size_t)normalize_threads(threads), size_t{8});
    std::vector<std::array<uint32_t, 256>> local_counts(workers);
    std::vector<std::array<uint32_t, 256>> worker_base(workers);
    auto span = [&](size_t t) -> std::pair<size_t, size_t> {
        const size_t base = n / workers;
        const size_t rem = n % workers;
        const size_t begin = t * base + std::min(t, rem);
        return {begin, begin + base + (t < rem ? 1 : 0)};
    };
    parallel_for_jobs(workers, (int)workers, [&](size_t t) {
        local_counts[t].fill(0);
        const auto [begin, end] = span(t);
        for (size_t i = begin; i < end; ++i) ++local_counts[t][L[i]];
    });
    uint32_t sum = 1;
    for (size_t c = 0; c < 256; ++c) {
        uint32_t running = sum;
        for (size_t t = 0; t < workers; ++t) {
            worker_base[t][c] = running;
            running += local_counts[t][c];
        }
        sum = running;
    }
    std::vector<uint32_t> LF(n + 1);
    std::vector<uint8_t> ch(n + 1);
    LF[primary] = 0;
    ch[primary] = 0;
    parallel_for_jobs(workers, (int)workers, [&](size_t t) {
        std::array<uint32_t, 256> bkt = worker_base[t];
        const auto [begin, end] = span(t);
        for (size_t ii = begin; ii < end; ++ii) {
            const uint32_t i = (uint32_t)ii;
            const uint32_t row = i + (i >= primary ? 1u : 0u);
            const uint8_t c = L[i];
            LF[row] = bkt[c]++;
            ch[row] = c;
        }
    });

    parallel_for_jobs(kCheckpointGroups, threads, [&](size_t group) {
        inverse_chain_group(LF.data(), ch.data(), out, n, cp, (uint32_t)group);
    });
    return true;
}

constexpr uint32_t kMagic = 0x54574250u;  // "PBWT" little-endian.
constexpr uint8_t kVersion = 1;
constexpr uint8_t kCoderQlfc = 0;
constexpr uint8_t kFlagStored = 1u << 0;
constexpr uint8_t kFlagLzp = 1u << 1;
constexpr uint8_t kFlagCheckpoints = 1u << 2;
constexpr uint8_t kKnownFlags = kFlagStored | kFlagLzp | kFlagCheckpoints;
constexpr size_t kFixedHeaderSize = 32;
constexpr size_t kTrailerSize = 4;
constexpr size_t kStoredOverhead = kFixedHeaderSize + kTrailerSize;
constexpr size_t kMaxSegments = 16384;
constexpr size_t kMaxInputSize = (size_t)std::numeric_limits<int32_t>::max() - 1;

inline void append_header(std::vector<uint8_t> &out, uint8_t flags, uint8_t chain_count,
                          uint64_t raw_len, uint64_t work_len, uint32_t raw_crc) {
    write_u32(out, kMagic);
    out.push_back(kVersion);
    out.push_back(flags);
    out.push_back(kCoderQlfc);
    out.push_back(chain_count);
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

        LzpResult lzp;
        const uint8_t *work_input = in;
        size_t work_len = len;
        if (opt.use_lzp) {
            lzp = lzp_encode(in, len, opt.lzp_min_len, opt.lzp_ht_bits);
            if (lzp.applied) {
                work_input = lzp.data.data();
                work_len = lzp.data.size();
            }
        }

        ForwardBwt fwd;
        if (!forward_bwt_parallel(work_input, work_len, threads, fwd)) return false;

        size_t seg_len = std::clamp(opt.entropy_segment, size_t{4096}, size_t{64u << 20});
        const size_t seg_count = (work_len + seg_len - 1) / seg_len;
        if (seg_count == 0 || seg_count > kMaxSegments) return false;
        struct Segment {
            uint32_t plain_len = 0;
            uint32_t comp_len = 0;
            std::vector<uint8_t> coded;
        };
        std::vector<Segment> segments(seg_count);
        std::atomic<bool> entropy_ok{true};
        parallel_for_jobs(seg_count, threads, [&](size_t si) {
            const size_t off = si * seg_len;
            const size_t n = std::min(seg_len, work_len - off);
            Segment &seg = segments[si];
            seg.plain_len = (uint32_t)n;
            if (!qlfc_encode_segment(fwd.L.data() + off, n, seg.coded)) {
                entropy_ok.store(false, std::memory_order_relaxed);
                return;
            }
            seg.comp_len = (uint32_t)seg.coded.size();
        });
        if (!entropy_ok.load(std::memory_order_relaxed)) return false;

        uint8_t flags = 0;
        if (lzp.applied) flags |= kFlagLzp;
        if (fwd.checkpoints) flags |= kFlagCheckpoints;
        const uint8_t chain_count = fwd.checkpoints ? (uint8_t)kCheckpointCount : 0;
        out.clear();
        size_t payload_size = 0;
        for (const Segment &s : segments) payload_size += s.coded.size();
        out.reserve(kFixedHeaderSize + 4 + 4 + 4 + (fwd.checkpoints ? (kCheckpointCount - 1) * 4 : 0) +
                    seg_count * 8 + payload_size + kTrailerSize);
        append_header(out, flags, chain_count, len, work_len, raw_crc);
        if (lzp.applied) {
            out.push_back(lzp.esc);
            out.push_back(lzp.min_len);
            out.push_back(lzp.ht_bits);
            out.push_back(0);
        }
        write_u32(out, fwd.primary);
        write_u32(out, (uint32_t)seg_count);
        if (fwd.checkpoints) {
            for (uint32_t v : fwd.cp) write_u32(out, v);
        }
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

inline bool decompress(const uint8_t *in, size_t len, std::vector<uint8_t> &out,
                       int threads, std::string *err,
                       uint64_t max_output_size = kDefaultMaxOutputSize) {
    using namespace pipr_bwt_detail;
    using pipr_bwt_detail_decode::SegmentWire;
    out.clear();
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
        const uint8_t chain_count = in[7];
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
            if (chain_count != 0) return fail("stored archive has checkpoints");
            if (work_len64 != raw_len64) return fail("stored length mismatch");
            if (len != kFixedHeaderSize + raw_len + kTrailerSize) return fail("stored archive length mismatch");
            out.resize(raw_len);
            if (raw_len != 0) std::memcpy(out.data(), in + kFixedHeaderSize, raw_len);
            if (crc32(out.data(), out.size()) != raw_crc) return fail("raw crc mismatch");
            return true;
        }

        if (raw_len < 32) return fail("compressed payload too short");
        if (work_len == 0) return fail("empty work payload");
        const bool has_lzp = (flags & kFlagLzp) != 0;
        const bool has_cps = (flags & kFlagCheckpoints) != 0;
        if (!has_lzp && work_len64 != raw_len64) return fail("untransformed length mismatch");
        if (has_lzp && work_len64 >= raw_len64) return fail("invalid lzp expansion geometry");
        if (has_cps && chain_count != kCheckpointCount) return fail("checkpoint count mismatch");
        if (!has_cps && chain_count != 0) return fail("unexpected checkpoint count");

        size_t off = kFixedHeaderSize;
        auto need = [&](size_t count) { return off <= len - kTrailerSize && count <= len - kTrailerSize - off; };
        uint8_t lzp_esc = 0, lzp_min = 0, lzp_ht = 0;
        if (has_lzp) {
            if (!need(4)) return fail("truncated lzp header");
            lzp_esc = in[off++];
            lzp_min = in[off++];
            lzp_ht = in[off++];
            if (in[off++] != 0) return fail("nonzero lzp reserved field");
            if (lzp_min < 8 || lzp_ht < 12 || lzp_ht > 22) return fail("invalid lzp parameters");
        }
        if (!need(8)) return fail("truncated block header");
        const uint32_t primary = read_u32(in + off);
        off += 4;
        const uint32_t seg_count = read_u32(in + off);
        off += 4;
        if (primary < 1 || primary > work_len) return fail("primary index out of bounds");
        if (seg_count == 0 || seg_count > kMaxSegments) return fail("segment count out of bounds");

        std::array<uint32_t, kCheckpointCount - 1> cp{};
        if (has_cps) {
            if (!need((kCheckpointCount - 1) * 4)) return fail("truncated checkpoints");
            for (uint32_t &v : cp) {
                v = read_u32(in + off);
                off += 4;
                if (v < 1 || v > work_len) return fail("checkpoint out of bounds");
                if (v == primary) return fail("checkpoint collides with primary");
            }
            for (size_t i = 0; i < cp.size(); ++i) {
                for (size_t j = i + 1; j < cp.size(); ++j) {
                    if (cp[i] == cp[j]) return fail("duplicate checkpoint");
                }
            }
        }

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

        std::vector<uint8_t> L(work_len);
        std::atomic<bool> decode_ok{true};
        parallel_for_jobs(seg_count, worker_count, [&](size_t si) {
            const SegmentWire &s = segments[si];
            if (!qlfc_decode_segment(in + s.archive_offset, s.comp_len,
                                     L.data() + s.plain_offset, s.plain_len)) {
                decode_ok.store(false, std::memory_order_relaxed);
            }
        });
        if (!decode_ok.load(std::memory_order_relaxed)) return fail("entropy decode failed");

        out.resize(raw_len);
        if (has_lzp) {
            std::vector<uint8_t> work(work_len);
            if (!inverse_bwt_parallel(L.data(), work_len, primary, has_cps, cp, work.data(), worker_count)) {
                return fail("inverse bwt failed");
            }
            if (!lzp_decode(work.data(), work_len, lzp_esc, lzp_min, lzp_ht, out.data(), raw_len)) {
                return fail("lzp decode failed");
            }
        } else {
            if (!inverse_bwt_parallel(L.data(), work_len, primary, has_cps, cp, out.data(), worker_count)) {
                return fail("inverse bwt failed");
            }
        }
        if (crc32(out.data(), out.size()) != raw_crc) return fail("raw crc mismatch");
        return true;
    } catch (...) {
        out.clear();
        return fail("exception during decode");
    }
}

}  // namespace pipr_bwt

// Keep the implementation-local SA alphabet macro from leaking into users of
// this header.  All embedded code above has already been expanded/parsed.
#undef ALPHABET_SIZE

#endif  // PIPR_BWT_HPP_INCLUDED
