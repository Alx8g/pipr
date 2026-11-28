// pipr v2 FUSION — Dynamic Reversible Subword/Token Pre-Transform + CMTurbo-grade Context Mixing
// Combines Track 2's proven byte-for-byte subword transform front-end with Track 3's
// adaptive-learning-rate mixers, meta-mixing, adaptive APM, and cache-conscious CM ideas.
// 100% general-purpose, zero-prior, self-contained, bit-exact symmetric encode/decode.
// Built for Apple Silicon (ARM64 NEON), portable C++20.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nctr_codec.hpp"
#include "pipr_gif.hpp"
#include "pipr_idximg.hpp"
#include "pipr_zipfix.hpp"
#include "pipr_reccm.hpp"

#ifndef FUS_TRIE_ENABLE
#define FUS_TRIE_ENABLE 1
#endif
#ifndef FUS_TRIE_ORDER
#define FUS_TRIE_ORDER 20
#endif
#ifndef FUS_TRIE_ARENA_MB
#define FUS_TRIE_ARENA_MB 256
#endif
#ifndef FUS_TRIE_PRED_EXCL
#define FUS_TRIE_PRED_EXCL 1
#endif
#ifndef FUS_TRIE_UPDATE_PARENT
#define FUS_TRIE_UPDATE_PARENT 0
#endif
#ifndef FUS_TRIE_DUAL
#define FUS_TRIE_DUAL 1
#endif
#ifndef FUS_TRIE_HIGH_MODE
#define FUS_TRIE_HIGH_MODE 0
#endif
#ifndef FUS_TRIE_OUT_SCALE
#define FUS_TRIE_OUT_SCALE 256
#endif
#ifndef FUS_TRIE_DEPTH_SCALE
#define FUS_TRIE_DEPTH_SCALE 0
#endif
#ifndef FUS_TRIE_DEPTH_CAP
#define FUS_TRIE_DEPTH_CAP 8
#endif
#ifndef FUS_TRIE_EXTRA_LANE
#define FUS_TRIE_EXTRA_LANE 0
#endif
#ifndef FUS_TRIE_COMPLEMENT
#define FUS_TRIE_COMPLEMENT 1
#endif
#ifndef FUS_PPMD_FAST_OUT_SCALE
#define FUS_PPMD_FAST_OUT_SCALE 256
#endif
#ifndef FUS_TRIE_FAST_MAIN_HIGH
#define FUS_TRIE_FAST_MAIN_HIGH 0
#endif
#ifndef FUS_TRIE_ORIG_FAST
#define FUS_TRIE_ORIG_FAST 0
#endif
#ifndef FUS_TRIE_FAST_HI_LANE
#define FUS_TRIE_FAST_HI_LANE 0
#endif
#ifndef FUS_TRIE_FAST_HI_INIT
#define FUS_TRIE_FAST_HI_INIT 128
#endif
#ifndef FUS_TRIE_HIGH_LANE
#define FUS_TRIE_HIGH_LANE 0
#endif
#ifndef FUS_TRIE_MAIN_HIGH
#define FUS_TRIE_MAIN_HIGH 0
#endif
#ifndef FUS_TRIE_HIGH_INIT
#define FUS_TRIE_HIGH_INIT 128
#endif
#ifndef FUS_TRIE_MIX_INIT
#define FUS_TRIE_MIX_INIT 256
#endif
#ifndef FUS_TRIE_FAST_MIX_INIT
#define FUS_TRIE_FAST_MIX_INIT 64
#endif
#if FUS_TRIE_ENABLE
#define PPMD_TRIE_MAX_ORDER FUS_TRIE_ORDER
#define PPMD_TRIE_ARENA_MB FUS_TRIE_ARENA_MB
#define PPMD_TRIE_PRED_EXCL FUS_TRIE_PRED_EXCL
#define PPMD_TRIE_UPDATE_PARENT FUS_TRIE_UPDATE_PARENT
#define PPMD_TRIE_HIGH_MODE FUS_TRIE_HIGH_MODE
#ifndef PPMD_TRIE_PRED_ADAPT_DEPTH
#define PPMD_TRIE_PRED_ADAPT_DEPTH 0
#endif
#ifndef PPMD_TRIE_PRED_ADAPT_MASS
#define PPMD_TRIE_PRED_ADAPT_MASS 1048576u
#endif
#ifndef PPMD_TRIE_INITIAL_BUDGET_MB
#define PPMD_TRIE_INITIAL_BUDGET_MB 256
#endif
#if FUS_TRIE_COMPLEMENT && !FUS_TRIE_EXTRA_LANE && !FUS_TRIE_HIGH_LANE && !FUS_TRIE_MAIN_HIGH
#define PPMD_TRIE_ENABLE_HIGH 0
#else
#define PPMD_TRIE_ENABLE_HIGH 1
#endif
#include "ppmd_trie.hpp"
#endif
#include "pipr_qrecord.hpp"
#include "pipr_varrec.hpp"
#include "pipr_raster2d.hpp"

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PIPR_NEON 1
#else
#define PIPR_NEON 0
#endif

// Compile-time fusion ablation switches (all ON in the shipping default unless noted).
#ifndef FUS_USE_NEW_STATETABLE
#define FUS_USE_NEW_STATETABLE 1
#endif
#ifndef FUS_USE_COUNT_DIRECT
#define FUS_USE_COUNT_DIRECT 0
#endif
#ifndef FUS_USE_ADAPTIVE_LR
#define FUS_USE_ADAPTIVE_LR 1
#endif
#ifndef FUS_USE_TOP3
#define FUS_USE_TOP3 1
#endif
#ifndef FUS_TOP3_LANES
#define FUS_TOP3_LANES 0xffff
#endif
#ifndef FUS_INPUT_MASK
#define FUS_INPUT_MASK 0xffff
#endif
#ifndef FUS_USE_DSEL
#define FUS_USE_DSEL 0
#endif
#ifndef FUS_DSEL_SHIFT
#define FUS_DSEL_SHIFT 1
#endif
#ifndef FUS_REP3
#define FUS_REP3 0
#endif
#ifndef FUS_REP5
#define FUS_REP5 0
#endif
#ifndef FUS_REP6
#define FUS_REP6 0
#endif
#ifndef FUS_REP10
#define FUS_REP10 0
#endif
#ifndef FUS_REP15
#define FUS_REP15 0
#endif
#ifndef FUS_O0_SHIFT
#define FUS_O0_SHIFT 1
#endif
#ifndef FUS_O1_SHIFT
#define FUS_O1_SHIFT 1
#endif
#ifndef FUS_USE_MSLOW
#define FUS_USE_MSLOW 1
#endif
#ifndef FUS_MS_O0_SHIFT
#define FUS_MS_O0_SHIFT 5
#endif
#ifndef FUS_MS_O1_SHIFT
#define FUS_MS_O1_SHIFT 5
#endif
#ifndef FUS_MS_O1T_SHIFT
#define FUS_MS_O1T_SHIFT 6
#endif
#ifndef FUS_NIB_LIMIT
#define FUS_NIB_LIMIT 200
#endif
#ifndef FUS_USE_O2D
#define FUS_USE_O2D 0
#endif
#ifndef FUS_SM_FIXED_SHIFT
#define FUS_SM_FIXED_SHIFT 0
#endif
#ifndef FUS_USE_EXTRA_MIXERS
#define FUS_USE_EXTRA_MIXERS 1
#endif
#ifndef FUS_USE_METAMIX
#define FUS_USE_METAMIX 0
#endif
#ifndef FUS_USE_ADAPTIVE_APM
#define FUS_USE_ADAPTIVE_APM 1
#endif
#ifndef FUS_CONF_MODE
// PPMD byte-confidence conditioning (bitmask): 1 final-mix rows, 2 mix5 rows,
// 4 SSE stage-4 key, 8 mix2 rows.
#define FUS_CONF_MODE 0
#endif
#ifndef FUS_CONF_TOP_MIN
#define FUS_CONF_TOP_MIN 1024
#endif
#ifndef FUS_PPSSE_W0
#define FUS_PPSSE_W0 256
#endif
#ifndef FUS_USE_APM3
#define FUS_USE_APM3 1
#endif

// Rust-pipr-style per-lane RMSProp input preconditioning.  This is kept
// compile-time switchable so the mixer architecture can be ablated exactly.
#ifndef FUS_USE_RMSPROP
#define FUS_USE_RMSPROP 1
#endif
#ifndef FUS_RMSPROP_STRIDE
#define FUS_RMSPROP_STRIDE 8
#endif
// Reference magnitude for normalized inputs.  Rust uses 256 in Q8; larger
// values preserve more of fusion's historically tuned raw-input step size.
#ifndef FUS_RMSPROP_REF_Q8
#define FUS_RMSPROP_REF_Q8 256
#endif
// Use fusion's cheaper rounding-double-multiply trainer after normalization.
// 0 preserves the exact paq/Rust integer rounding chain.
#ifndef FUS_RMSPROP_FAST_TRAIN
#define FUS_RMSPROP_FAST_TRAIN 1
#endif
// Bitmask selecting the original six fusion first-stage mixers to precondition
// (mix0 is bit0 ... mix5 is bit5).
#ifndef FUS_RMSPROP_MIXER_MASK
#define FUS_RMSPROP_MIXER_MASK 17
#endif
// fusion's original vqrdmulh trainer is twice the paq/Rust train_delta rate;
// halve only preconditioned mixers when using that same cheap trainer.
#ifndef FUS_RMSPROP_LR_PERCENT
#define FUS_RMSPROP_LR_PERCENT 50
#endif
// Optimizer rule ablation: 0=RMSProp EMA input power (Rust canonical),
// 1=AdaGrad-style cumulative input power.
#ifndef FUS_PRECOND_ADAGRAD
#define FUS_PRECOND_ADAGRAD 0
#endif
#define FUS_RMS_MIXER_ENABLED(bit) (FUS_USE_RMSPROP && (FUS_RMSPROP_MIXER_MASK & (1u << (bit))))
#define FUS_RMS_MIXER_LR(bit) (FUS_RMS_MIXER_ENABLED(bit) ? FUS_RMSPROP_LR_PERCENT : 100)

// Fixed six-way layer-0 blend used when the learned meta mixer is disabled.
// The weights are Q3 fractions and sum to 8, so the historical >>3 scale is exact.
#ifndef FUS_FIXED_W0
#define FUS_FIXED_W0 2
#endif
#ifndef FUS_FIXED_W1
#define FUS_FIXED_W1 2
#endif
#ifndef FUS_FIXED_W2
#define FUS_FIXED_W2 1
#endif
#ifndef FUS_FIXED_W3
#define FUS_FIXED_W3 1
#endif
#ifndef FUS_FIXED_W4
#define FUS_FIXED_W4 1
#endif
#ifndef FUS_FIXED_W5
#define FUS_FIXED_W5 1
#endif


// Proper-composite geometric/arithmetic final combiner (PC-MIX Part 1).
#ifndef FUS_PCMIX
#define FUS_PCMIX 1
#endif
#ifndef FUS_PCMIX_CLASS_BITS
#define FUS_PCMIX_CLASS_BITS 3
#endif
#ifndef FUS_PCMIX_MATCH_BITS
#define FUS_PCMIX_MATCH_BITS 3
#endif
#ifndef FUS_PCMIX_LAMBDA0
#define FUS_PCMIX_LAMBDA0 2048
#endif
#ifndef FUS_PCMIX_LR_A
#define FUS_PCMIX_LR_A 128
#endif
#ifndef FUS_PCMIX_LR_G
#define FUS_PCMIX_LR_G 16384
#endif
#ifndef FUS_PCMIX_LR_L
#define FUS_PCMIX_LR_L 4096
#endif
#ifndef FUS_PCMIX_LR_A_FLOOR
#define FUS_PCMIX_LR_A_FLOOR 16
#endif
#ifndef FUS_PCMIX_LR_G_FLOOR
#define FUS_PCMIX_LR_G_FLOOR 2048
#endif
#ifndef FUS_PCMIX_LR_L_FLOOR
#define FUS_PCMIX_LR_L_FLOOR 512
#endif
#ifndef FUS_PCMIX_CLIP
#define FUS_PCMIX_CLIP 1792
#endif
#ifndef FUS_PCMIX_MSTATE
#define FUS_PCMIX_MSTATE 1
#endif
#ifndef FUS_MIX4_MSTATE
#define FUS_MIX4_MSTATE 1
#endif
#ifndef FUS_MSTATE_PREV_PRIORITY
#define FUS_MSTATE_PREV_PRIORITY 1
#endif
#ifndef FUS_SURP_EMA_SHIFT
#define FUS_SURP_EMA_SHIFT 3
#endif
#ifndef FUS_SURP_EMA_INIT_Q8
#define FUS_SURP_EMA_INIT_Q8 768
#endif
#ifndef FUS_FINALMIX
#define FUS_FINALMIX 1
#endif
#ifndef FUS_FINALMIX_LR
#define FUS_FINALMIX_LR 1024
#endif
#ifndef FUS_FINALMIX_LR_FLOOR
#define FUS_FINALMIX_LR_FLOOR 64
#endif
#ifndef FUS_FINALMIX_CLIP
#define FUS_FINALMIX_CLIP 1024
#endif
#ifndef FUS_FINALMIX_KIND
#define FUS_FINALMIX_KIND 1
#endif
#ifndef FUS_FINALMIX_LRG
#define FUS_FINALMIX_LRG 32768
#endif
#ifndef FUS_FINALMIX_LRG_FLOOR
#define FUS_FINALMIX_LRG_FLOOR 256
#endif
#ifndef FUS_FINALMIX_LRL
#define FUS_FINALMIX_LRL 1024
#endif
#ifndef FUS_FINALMIX_LRL_FLOOR
#define FUS_FINALMIX_LRL_FLOOR 64
#endif
#ifndef FUS_PCMIX_JOINT
#define FUS_PCMIX_JOINT 0
#endif
#ifndef FUS_PCMIX_AW0
#define FUS_PCMIX_AW0 512
#endif
#ifndef FUS_PCMIX_AW1
#define FUS_PCMIX_AW1 512
#endif
#ifndef FUS_PCMIX_AW2
#define FUS_PCMIX_AW2 512
#endif
#ifndef FUS_PCMIX_AW3
#define FUS_PCMIX_AW3 256
#endif
#ifndef FUS_PCMIX_AW4
#define FUS_PCMIX_AW4 256
#endif
#ifndef FUS_PCMIX_AW5
#define FUS_PCMIX_AW5 256
#endif
#ifndef FUS_PCMIX_GW0
#define FUS_PCMIX_GW0 512
#endif
#ifndef FUS_PCMIX_GW1
#define FUS_PCMIX_GW1 512
#endif
#ifndef FUS_PCMIX_GW2
#define FUS_PCMIX_GW2 256
#endif
#ifndef FUS_PCMIX_GW3
#define FUS_PCMIX_GW3 256
#endif
#ifndef FUS_PCMIX_GW4
#define FUS_PCMIX_GW4 256
#endif
#ifndef FUS_PCMIX_GW5
#define FUS_PCMIX_GW5 256
#endif

// PPMD escape-cascade lane configuration.  The lane replaces the redundant
// raw order-3 Top3 byte lane (mixer input 31); inputs 32..39 remain the
// structural text/code block, and inputs 40..55 remain the sleeping domains.
#ifndef FUS_PPMD_ENABLE
#define FUS_PPMD_ENABLE 1
#endif
#ifndef FUS_PPMD_REPLACE
#define FUS_PPMD_REPLACE 31
#endif
#ifndef FUS_PPMD_ROWS2
#define FUS_PPMD_ROWS2 128
#endif
#ifndef FUS_PPMD_O3_SLOTS
#define FUS_PPMD_O3_SLOTS 16
#endif
#ifndef FUS_PPMD_O4_SLOTS
#define FUS_PPMD_O4_SLOTS 17
#endif
#ifndef FUS_PPMD_O5_SLOTS
#define FUS_PPMD_O5_SLOTS 16
#endif
#ifndef FUS_PPMD_O6_SLOTS
#define FUS_PPMD_O6_SLOTS 17
#endif
#ifndef FUS_PPMD_O7_SLOTS
#define FUS_PPMD_O7_SLOTS 17
#endif
#ifndef FUS_PPMD_O8_SLOTS
#define FUS_PPMD_O8_SLOTS 19
#endif
#ifndef FUS_PPMD_O10_SLOTS
#define FUS_PPMD_O10_SLOTS 19
#endif
#ifndef FUS_PPMD_O12_SLOTS
#define FUS_PPMD_O12_SLOTS 19
#endif
#ifndef FUS_PPMD_ORDER_MASK
#define FUS_PPMD_ORDER_MASK 0x15f8  // orders 3..8,10,12
#endif
#ifndef FUS_PPMD_FASTHASH
#define FUS_PPMD_FASTHASH 1
#endif
#ifndef FUS_PPMD_WAYS
#define FUS_PPMD_WAYS 4
#endif
#ifndef FUS_PPMD_MATCH_GATE
#define FUS_PPMD_MATCH_GATE 0  // 0=off; otherwise skip PPMD work in match interiors len>=N
#endif
#ifndef FUS_PPMD_FULLTREE
#define FUS_PPMD_FULLTREE 1  // vectorizable once-per-byte 255-node tree build
#endif
#ifndef FUS_PPMD_METHOD
#define FUS_PPMD_METHOD 0
#endif
#ifndef FUS_PPMD_METHOD_DENSE
#define FUS_PPMD_METHOD_DENSE FUS_PPMD_METHOD
#endif
#ifndef FUS_PPMD_ESC_NUM
#define FUS_PPMD_ESC_NUM 3
#endif
#ifndef FUS_PPMD_ESC_NUM_HI
#define FUS_PPMD_ESC_NUM_HI 4
#endif
#ifndef FUS_PPMD_ESC_NUM_DENSE
#define FUS_PPMD_ESC_NUM_DENSE 4
#endif
#ifndef FUS_PPMD_ESC_DEN
#define FUS_PPMD_ESC_DEN 1
#endif
#ifndef FUS_PPMD_DET_SCALE
#define FUS_PPMD_DET_SCALE 2
#endif
#ifndef FUS_PPMD_DET_ADD
#define FUS_PPMD_DET_ADD 0
#endif
#ifndef FUS_PPMD_DET_SCALE_HI
#define FUS_PPMD_DET_SCALE_HI FUS_PPMD_DET_SCALE
#endif
#ifndef FUS_PPMD_PRED_EXCL
#define FUS_PPMD_PRED_EXCL 0
#endif
#ifndef FUS_PPMD_SEE
#define FUS_PPMD_SEE 0
#endif
#ifndef FUS_PPMD_INHERIT
#define FUS_PPMD_INHERIT 0
#endif
#ifndef FUS_PPMD_REPLACE_WEAK
#define FUS_PPMD_REPLACE_WEAK 2
#endif
#ifndef FUS_PPMD_PUE_MODE
#define FUS_PPMD_PUE_MODE 5
#endif
#ifndef FUS_PPMD_PUE_DENSE
#define FUS_PPMD_PUE_DENSE 1
#endif
#ifndef FUS_PPMD_SECOND
#define FUS_PPMD_SECOND 1
#endif
#ifndef FUS_PPMD_SECOND_REPLACE
#define FUS_PPMD_SECOND_REPLACE 30
#endif
#ifndef FUS_PPMD_SECOND_MIN_ORDER
#define FUS_PPMD_SECOND_MIN_ORDER 4
#endif
#ifndef FUS_PPMD_PUE_PARENT_MAX
#define FUS_PPMD_PUE_PARENT_MAX 8
#endif
#if (FUS_PPMD_METHOD_DENSE == 2) || FUS_PPMD_PRED_EXCL || (FUS_PPMD_DET_SCALE != 1)
#define FUS_PPMD_DENSE_GEN 1
#else
#define FUS_PPMD_DENSE_GEN 0
#endif
// For the production dense configuration (method 0, no prediction exclusion,
// det_scale=2, det_add=0), per-symbol deterministic scaling is an exact integer
// scaling of every nonzero count.  Because 2 is a power of two in binary floating
// point, that scaling can be folded into the level coefficient without any rounding
// change.  The bit query can therefore read the already-maintained dense count
// trees directly instead of copying/reweighting/rebuilding three 512-node trees
// at every byte position.
#ifndef FUS_PPMD_DENSE_RAW_EXACT
#if FUS_PPMD_DENSE_GEN && (FUS_PPMD_METHOD_DENSE == 0) && !FUS_PPMD_PRED_EXCL && \
    (FUS_PPMD_DET_SCALE == 2) && (FUS_PPMD_DET_ADD == 0) && (FUS_PPMD_ESC_DEN == 1)
#define FUS_PPMD_DENSE_RAW_EXACT 1
#else
#define FUS_PPMD_DENSE_RAW_EXACT 0
#endif
#endif
// Domain interaction ablation: once the byte-invariant U16/XRAY domain has
// latched, 1 makes the PPMD lane sleep (zero input and no update work), while
// 0 keeps it active as a complementary byte-distribution lane.
#ifndef FUS_PPMD_U16_SLEEP
#define FUS_PPMD_U16_SLEEP 1
#endif
// Same byte-invariant sleep experiment for the strict ZIP-container domain.
#ifndef FUS_PPMD_ZIP_SLEEP
#define FUS_PPMD_ZIP_SLEEP 0
#endif

// Compile-disabled sparse orders retain only tiny placeholder arenas.  This
// matters because FUS_PPMD_ORDER_MASK is fixed before compilation: there is no
// reason to reserve tens of megabytes for cascade levels the bitstream can
// never use.
#if !(FUS_PPMD_ORDER_MASK & (1u << 3))
#undef FUS_PPMD_O3_SLOTS
#define FUS_PPMD_O3_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 4))
#undef FUS_PPMD_O4_SLOTS
#define FUS_PPMD_O4_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 5))
#undef FUS_PPMD_O5_SLOTS
#define FUS_PPMD_O5_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 6))
#undef FUS_PPMD_O6_SLOTS
#define FUS_PPMD_O6_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 7))
#undef FUS_PPMD_O7_SLOTS
#define FUS_PPMD_O7_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 8))
#undef FUS_PPMD_O8_SLOTS
#define FUS_PPMD_O8_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 10))
#undef FUS_PPMD_O10_SLOTS
#define FUS_PPMD_O10_SLOTS 2
#endif
#if !(FUS_PPMD_ORDER_MASK & (1u << 12))
#undef FUS_PPMD_O12_SLOTS
#define FUS_PPMD_O12_SLOTS 2
#endif
#ifndef FUS_USE_SSE_CASCADE
#define FUS_USE_SSE_CASCADE 1
#endif
#ifndef FUS_SSE_MODE
#define FUS_SSE_MODE 6
#endif
#ifndef FUS_SSE_STAGE0
#define FUS_SSE_STAGE0 1
#endif
#ifndef FUS_SSE_W1
#define FUS_SSE_W1 15
#endif
#ifndef FUS_SSE_W2
#define FUS_SSE_W2 15
#endif
#ifndef FUS_SSE_W3
#define FUS_SSE_W3 15
#endif
#ifndef FUS_SSE_CTX_MODE
#define FUS_SSE_CTX_MODE 5
#endif
#ifndef FUS_SSE_FOURTH
#define FUS_SSE_FOURTH 2
#endif
#ifndef FUS_SSE_FOURTH_W
#define FUS_SSE_FOURTH_W 1
#endif
#ifndef FUS_SSE_CW1
#define FUS_SSE_CW1 1
#endif
#ifndef FUS_SSE_CW2
#define FUS_SSE_CW2 2
#endif
#ifndef FUS_SSE_CW3
#define FUS_SSE_CW3 2
#endif
#ifndef FUS_SSE_BLEND_SHIFT
#define FUS_SSE_BLEND_SHIFT 5
#endif
#ifndef FUS_SSE_PREFETCH
#define FUS_SSE_PREFETCH 2
#endif
#ifndef FUS_SSE_WORD_KEY_MODE
#define FUS_SSE_WORD_KEY_MODE 2
#endif
#ifndef FUS_SSE_PIN_MODE
#define FUS_SSE_PIN_MODE 2
#endif
#ifndef FUS_SSE_OUT_MODE
#define FUS_SSE_OUT_MODE 2
#endif
#ifndef FUS_SSE_BLEND_W
#define FUS_SSE_BLEND_W 15
#endif
#ifndef FUS_SSE_BLEND_W_RAW
#define FUS_SSE_BLEND_W_RAW 20
#endif
#ifndef FUS_SSE_BLEND_W_DOMAIN
#define FUS_SSE_BLEND_W_DOMAIN 12
#endif
// ZIP-awake raw streams are domain bytes rather than general raw streams.  The
// default remains the canonical raw weight; ablations can select a softer
// causal blend without affecting plaintext/enwik or U16/XRAY bytes.
#ifndef FUS_SSE_BLEND_W_ZIP
#define FUS_SSE_BLEND_W_ZIP 16
#endif
// Causal ZIP evidence strength multiplier in Q8.  256 is the exact domain-branch
// lane magnitude; larger values compensate for the fixed (rather than learned)
// second-stage blend without changing the evidence probabilities themselves.
#ifndef FUS_ZIP_INPUT_SCALE
#define FUS_ZIP_INPUT_SCALE 512
#endif
// Plaintext-hinted fused encode bit loop.  This is a speed-only exactness
// optimization: the coded probability is always the pre-update probability.
#ifndef FUS_FUSED_ENCODE
#define FUS_FUSED_ENCODE 0
#endif
#ifndef FUS_USE_RLESTORE
#define FUS_USE_RLESTORE 1
#endif
#ifndef FUS_CASCADE_WARM_KB
#define FUS_CASCADE_WARM_KB 1024
#endif
#ifndef FUS_USE_U16RES
#define FUS_USE_U16RES 1
#endif
#ifndef FUS_USE_ZIPSTRUCT
#define FUS_USE_ZIPSTRUCT 1
#endif
#ifndef FUS_USE_XRAY2D
#define FUS_USE_XRAY2D 1
#endif
#ifndef FUS_DOMAIN_INIT
#define FUS_DOMAIN_INIT 0
#endif
#ifndef FUS_U16_RESIDUAL_SCALE
#define FUS_U16_RESIDUAL_SCALE 352
#endif
#ifndef FUS_ASR_SEED
#define FUS_ASR_SEED 768
#endif
#ifndef FUS_ASR_MIX5ACT
#define FUS_ASR_MIX5ACT 0
#endif
#ifndef FUS_ASR_MIX3ACT
#define FUS_ASR_MIX3ACT 0
#endif

// Structural text/code lane family switches.  The shipping geometry adds one
// eight-lane experimental block (mixer inputs 32..39); disabling a family
// makes its inputs exactly zero and skips its per-bit update work.
#ifndef FUS_TL_TEXT
#define FUS_TL_TEXT 1
#endif
#ifndef FUS_TL_GAP
#define FUS_TL_GAP 1
#endif
#ifndef FUS_TL_SYNSKEL
#define FUS_TL_SYNSKEL 1
#endif
#ifndef FUS_TL_BALANCE
#define FUS_TL_BALANCE 1
#endif
#ifndef FUS_TL_UTF8
#define FUS_TL_UTF8 1
#endif
#ifndef FUS_TL_DMC
#define FUS_TL_DMC 1
#endif
#ifndef FUS_SYN_NEED
#define FUS_SYN_NEED 3
#endif
#ifndef FUS_DMC_NODE_BITS
#define FUS_DMC_NODE_BITS 18
#endif
#ifndef FUS_DMC_THRESHOLD
#define FUS_DMC_THRESHOLD 128
#endif

// Wave-5 orthogonal model-zoo ablations.  They are compile-time switchable so
// each mechanism can be measured in isolation and only verified winners need
// be enabled in the shipping default.
#ifndef FUS_USE_SPARSE_MATCH
#define FUS_USE_SPARSE_MATCH 1
#endif
#ifndef FUS_SPARSE_TABLE_BITS
#define FUS_SPARSE_TABLE_BITS 17
#endif
#ifndef FUS_SPARSE_SCAN_LEN
#define FUS_SPARSE_SCAN_LEN 12
#endif
// 0 = use the gapped prediction only when the exact MatchModel is inactive;
// 1 = choose the larger-magnitude exact/gapped evidence; 2 = clamped sum;
// 3/4 = scan-reducing fallback/threshold variants; 5 = causal logit-evidence sum.
#ifndef FUS_SPARSE_LANE_MODE
#define FUS_SPARSE_LANE_MODE 5
#endif
#ifndef FUS_SPARSE_SUM_W
#define FUS_SPARSE_SUM_W 16
#endif
#ifndef FUS_SPARSE_REQUIRE_GAP
#define FUS_SPARSE_REQUIRE_GAP 0
#endif
#ifndef FUS_SPARSE_AMP_W
#define FUS_SPARSE_AMP_W 32
#endif
#ifndef FUS_SPARSE_SUM_MAXLEN
#define FUS_SPARSE_SUM_MAXLEN 8
#endif

#ifndef FUS_DMC_HICAP
#define FUS_DMC_HICAP 1
#endif
#ifndef FUS_DMC_HICAP_NODE_BITS
#define FUS_DMC_HICAP_NODE_BITS 20
#endif
// Clone thresholds in whole-bit units.  The implementation stores counts in
// Q10 fixed point, so 2 means 2048 internal units.
#ifndef FUS_DMC_T0
#define FUS_DMC_T0 3
#endif
#ifndef FUS_DMC_T1
#define FUS_DMC_T1 3
#endif
// Probability smoothing in the same Q10 units (256 = 0.25 bit).
#ifndef FUS_DMC_ALPHA
#define FUS_DMC_ALPHA 1
#endif
#ifndef FUS_DMC_RESET_FULL
#define FUS_DMC_RESET_FULL 1
#endif

// Multi-candidate exact-match evidence.  The primary MatchModel otherwise
// collapses all hash-chain candidates to one continuation byte; these switches
// keep the strongest distinct alternate continuation alive and make the bit
// correctness state depend on whether that alternate agrees with the primary.
#ifndef FUS_MMC_ENABLE
#define FUS_MMC_ENABLE 1
#endif
#ifndef FUS_MMC_PRIOR
#define FUS_MMC_PRIOR 0
#endif
#ifndef FUS_MBSUB_ENABLE
#define FUS_MBSUB_ENABLE 1
#endif
#ifndef FUS_MBALT_ENABLE
#define FUS_MBALT_ENABLE 1
#endif
#ifndef FUS_MBLEX_ENABLE
#define FUS_MBLEX_ENABLE 1
#endif
#ifndef FUS_MBEDIT_ENABLE
#define FUS_MBEDIT_ENABLE 1
#endif
#ifndef FUS_MBTOK_ENABLE
#define FUS_MBTOK_ENABLE 1
#endif

// Number of first-stage mixers that see the eight experimental lanes.  The
// remaining mixers keep the proven 32-lane geometry, reducing weight-row cache
// pressure while preserving orthogonal context views of the new evidence.
#ifndef FUS_WIDE_MIXERS
#define FUS_WIDE_MIXERS 6
#endif


// Crown2 verified indirect evidence lanes (dblind + wordind only; mixer2l is
// deliberately excluded).  Lanes 40..45 are evidence and 46..47 stay zero.
#ifndef FUS_CROWN_DBLIND
#define FUS_CROWN_DBLIND 1
#endif
#ifndef FUS_CROWN_DBLIND3
#define FUS_CROWN_DBLIND3 1
#endif
#ifndef FUS_CROWN_WORDIND
#define FUS_CROWN_WORDIND 1
#endif
#ifndef FUS_CROWN_LANE_INIT
#define FUS_CROWN_LANE_INIT 256
#endif
#ifndef FUS_CROWN_BIT_SLOTS_LOG2
#define FUS_CROWN_BIT_SLOTS_LOG2 16
#endif
#ifndef FUS_CROWN_FAST_HOME
#define FUS_CROWN_FAST_HOME 0
#endif
#ifndef FUS_CROWN_COUNT_LIMIT
#define FUS_CROWN_COUNT_LIMIT 31
#endif
// Causal ZIP-awake suppression for Crown2 evidence/training.  Kept
// compile-time selectable while the composition interaction is measured.
#ifndef FUS_CROWN_ZIP_GATE
#define FUS_CROWN_ZIP_GATE 0
#endif

// Adaptive subword-transform gate as an exact rational shrinkage test on
// xfm bytes plus half the serialized dictionary (the pre-existing dictionary
// cost estimate).  The relaxed 3/5 shrinkage threshold keeps strongly
// compressible token streams such as code/math text, while rejecting weak
// wiki/XML shrinkage where tokenization perturbs the structural byte lanes.
#ifndef FUS_XFM_GATE_NUM
#define FUS_XFM_GATE_NUM 5
#endif
#ifndef FUS_XFM_GATE_DEN
#define FUS_XFM_GATE_DEN 3
#endif

// Adaptive first-stage mixer LR schedule, in CMTurbo's Q15/vqrdmulh units.
// lr=8192 is exactly equivalent to the pre-transform codec's fixed lr_shift=8.
#ifndef FUS_MIX_SCALE
#define FUS_MIX_SCALE 20000.0
#endif
#ifndef FUS_MIX_DECAY
#define FUS_MIX_DECAY 0.05
#endif
#ifndef FUS_MIX_FLOOR
#define FUS_MIX_FLOOR 1000.0
#endif
#ifndef FUS_MIX_MAX
#define FUS_MIX_MAX 22000
#endif

// Second-stage meta-mixer LR schedule. Meta-mixing is intentionally much slower.
#ifndef FUS_MIX_INIT
#define FUS_MIX_INIT 64
#endif
#ifndef FUS_META_SCALE
#define FUS_META_SCALE 4000.0
#endif
#ifndef FUS_META_DECAY
#define FUS_META_DECAY 0.20
#endif
#ifndef FUS_META_FLOOR
#define FUS_META_FLOOR 250.0
#endif
#ifndef FUS_META_MAX
#define FUS_META_MAX 4000
#endif

// Deterministic two-wave cascade split.  Wave A is the checkpoint-training
// prefix; wave B clones the continuously caught-up predictor at that boundary.
#ifndef FUS_CASCADE_WAVE_A_NUM
#define FUS_CASCADE_WAVE_A_NUM 3
#endif
#ifndef FUS_CASCADE_WAVE_A_DEN
#define FUS_CASCADE_WAVE_A_DEN 5
#endif

// Geometry policy used by the opt-in neural max tier.  It remains fully
// self-describing through the existing packed geometry id in the archive.
#ifndef FUS_NEURAL_MAX_GEOM
#define FUS_NEURAL_MAX_GEOM 3
#endif

#include "pipr_neural.hpp"

#ifndef FUS_RECCM
#define FUS_RECCM 1
#endif
namespace pipr_fusion {
#ifdef PIPR_COST_DUMP
inline double g_cost_acc = 0.0;
inline FILE *g_cost_fp = nullptr;
inline void cost_dump_rec(uint32_t pos, uint8_t cls) {
    if (!g_cost_fp) { const char *e = std::getenv("PIPR_COST_DUMP"); g_cost_fp = std::fopen(e ? e : "/tmp/pipr_cost.bin", "wb"); }
    float c = (float)g_cost_acc; g_cost_acc = 0.0;
    std::fwrite(&pos, 4, 1, g_cost_fp); std::fwrite(&cls, 1, 1, g_cost_fp); std::fwrite(&c, 4, 1, g_cost_fp);
}
#endif

static constexpr uint32_t MAGIC = 0x52504950u; // "PIPR"
static constexpr uint8_t FORMAT_VERSION = 8;

// Runtime-selectable model geometry.  The compact legacy geometry is encoded
// as all-zero shifts and is bit-for-bit identical to the pre-scale format.
// Format v7 archives store this packed word in their header; v4-v6 archives
// implicitly use zero shifts.  Each field is an additional log2 table scale
// applied only after the input-size gate in the compressor.
struct ModelGeom {
    uint8_t nib_shift = 0;
    uint8_t top_shift = 0;
    uint8_t match_shift = 0;
    uint8_t ppmd_shift = 0;
    uint8_t sse_shift = 0;

    bool operator==(const ModelGeom &o) const noexcept {
        return nib_shift == o.nib_shift && top_shift == o.top_shift &&
               match_shift == o.match_shift && ppmd_shift == o.ppmd_shift &&
               sse_shift == o.sse_shift;
    }
    static ModelGeom policy_geom(int hs, bool single_thread) noexcept {
        ModelGeom g;
        if (hs <= 0) return g;
        g.nib_shift = (uint8_t)(single_thread ? std::min(3, hs + 1) : hs);
        g.top_shift = g.match_shift = g.ppmd_shift = (uint8_t)hs;
        g.sse_shift = (uint8_t)(single_thread ? hs : 1);
        return g;
    }
    int policy_id() const noexcept {
        for (int hs = 1; hs <= 3; ++hs) {
            if (*this == policy_geom(hs, false)) return hs * 2 - 1;
            if (*this == policy_geom(hs, true)) return hs * 2;
        }
        return 0;
    }
    static ModelGeom from_policy_id(int id) noexcept {
        if (id <= 0 || id > 6) return ModelGeom{};
        return policy_geom((id + 1) / 2, (id & 1) == 0);
    }

    uint32_t pack() const noexcept {
        return (uint32_t)nib_shift |
               ((uint32_t)top_shift << 3) |
               ((uint32_t)match_shift << 6) |
               ((uint32_t)ppmd_shift << 9) |
               ((uint32_t)sse_shift << 12);
    }

    static ModelGeom unpack(uint32_t v) noexcept {
        ModelGeom g;
        g.nib_shift = (uint8_t)(v & 7u);
        g.top_shift = (uint8_t)((v >> 3) & 7u);
        g.match_shift = (uint8_t)((v >> 6) & 7u);
        g.ppmd_shift = (uint8_t)((v >> 9) & 7u);
        g.sse_shift = (uint8_t)((v >> 12) & 7u);
        return g;
    }

    bool any() const noexcept {
        return nib_shift != 0 || top_shift != 0 || match_shift != 0 ||
               ppmd_shift != 0 || sse_shift != 0;
    }
};

// ---------------------------------------------------------------------------
// Fast 64-bit / 32-bit mixing hash
// ---------------------------------------------------------------------------
static inline uint64_t hash64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline uint32_t hash32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline uint64_t fnv1a_bytes(const uint8_t *p, size_t n) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}


// Demand-paged zero-initialized buffer used by the cache-conscious Top3 byte bank.
template <typename T>
class ZeroBuf {
public:
    ZeroBuf() = default;
    explicit ZeroBuf(size_t n) : n_(n) {
        if (n > 0) ptr_ = allocate_aligned(n_, base_);
    }
    ~ZeroBuf() { std::free(base_); }
    ZeroBuf(const ZeroBuf &o) : n_(o.n_) {
        if (n_ > 0) {
            ptr_ = allocate_aligned(n_, base_);
            sparse_copy_from(o);
        }
    }
    ZeroBuf &operator=(const ZeroBuf &o) {
        if (this == &o) return *this;
        void *next_base = nullptr;
        T *next = nullptr;
        if (o.n_ > 0) next = allocate_aligned(o.n_, next_base);
        std::free(base_);
        base_ = next_base;
        ptr_ = next;
        n_ = o.n_;
        if (n_ > 0) sparse_copy_from(o);
        return *this;
    }
    ZeroBuf(ZeroBuf &&o) noexcept : ptr_(o.ptr_), base_(o.base_), n_(o.n_) {
        o.ptr_ = nullptr;
        o.base_ = nullptr;
        o.n_ = 0;
    }
    ZeroBuf &operator=(ZeroBuf &&o) noexcept {
        if (this == &o) return *this;
        std::free(base_);
        ptr_ = o.ptr_;
        base_ = o.base_;
        n_ = o.n_;
        o.ptr_ = nullptr;
        o.base_ = nullptr;
        o.n_ = 0;
        return *this;
    }
    inline T &operator[](size_t i) noexcept { return ptr_[i]; }
    inline const T &operator[](size_t i) const noexcept { return ptr_[i]; }
    inline T *data() noexcept { return ptr_; }
    inline const T *data() const noexcept { return ptr_; }
    inline size_t size() const noexcept { return n_; }
    inline size_t bytes() const noexcept { return n_ * sizeof(T); }
private:
    static inline bool nonzero_entry(const T &v) noexcept {
        const unsigned char *p = reinterpret_cast<const unsigned char *>(&v);
        size_t i = 0;
        for (; i + 8 <= sizeof(T); i += 8) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            if (w != 0) return true;
        }
        for (; i < sizeof(T); ++i) if (p[i] != 0) return true;
        return false;
    }

    void sparse_copy_from(const ZeroBuf &o) noexcept {
        std::memcpy(ptr_, o.ptr_, bytes());
    }

    static T *allocate_aligned(size_t n, void *&base) {
        constexpr size_t alignment = alignof(T) < alignof(void *) ? alignof(void *) : alignof(T);
        if (n > (SIZE_MAX - (alignment - 1)) / sizeof(T)) throw std::bad_alloc();
        const size_t bytes = n * sizeof(T) + alignment - 1;
        base = std::calloc(1, bytes);
        if (!base) throw std::bad_alloc();
        const uintptr_t raw = reinterpret_cast<uintptr_t>(base);
        const uintptr_t aligned = (raw + alignment - 1) & ~(uintptr_t)(alignment - 1);
        return reinterpret_cast<T *>(aligned);
    }

    T *ptr_ = nullptr;
    void *base_ = nullptr;
    size_t n_ = 0;
};

// ---------------------------------------------------------------------------
// Global probability LUTs: stretch (p -> logit) and squash (logit -> p)
// ---------------------------------------------------------------------------
struct Tables {
    alignas(64) std::array<int16_t, 4096> stretch12;
    alignas(64) std::array<int16_t, 65536> stretch16;
    alignas(64) std::array<int16_t, 32> stretch_lo16;
    alignas(64) std::array<uint16_t, 4096> squash16;
    alignas(64) std::array<uint16_t, 1024> dt;
    alignas(64) std::array<int16_t, 1024> log256;
    alignas(64) std::array<int32_t, 256> mixer_lr;
    alignas(64) std::array<int32_t, 256> meta_lr;

    Tables() {
        for (int i = 0; i < 4096; ++i) {
            double d = (i - 2048) / 256.0;
            double p = 1.0 / (1.0 + std::exp(-d));
            int v = (int)std::llround(p * 65536.0);
            if (v < 1) v = 1;
            if (v > 65535) v = 65535;
            squash16[i] = (uint16_t)v;
        }
        for (int i = 0; i < 4096; ++i) {
            double p = (i + 0.5) / 4096.0;
            double s = std::log(p / (1.0 - p)) * 256.0;
            int v = (int)std::llround(s);
            if (v < -2048) v = -2048;
            if (v > 2047) v = 2047;
            stretch12[i] = (int16_t)v;
        }
        for (int i = 0; i < 32; ++i) {
            double pf = (i + 0.5) / 65536.0;
            double sv = std::log(pf / (1.0 - pf)) * 256.0;
            stretch_lo16[i] = (int16_t)std::clamp((int)std::llround(sv), -2048, 2047);
        }
        // Fine 16-bit inverse-logit table used by the proper-composite combiner.
        // The legacy APM path below deliberately keeps its coarser three-branch
        // stretch_p16 quantization; these tables are semantically distinct.
        for (int i = 0; i < 65536; ++i) {
            double p = (i + 0.5) / 65536.0;
            double sv = std::log(p / (1.0 - p)) * 256.0;
            int v = (int)std::llround(sv);
            if (v < -2048) v = -2048;
            if (v > 2047) v = 2047;
            stretch16[i] = (int16_t)v;
        }
        for (int i = 0; i < 1024; ++i) {
            dt[i] = (uint16_t)(16384 / (i + 2));
            log256[i] = (i == 0) ? 0 : (int16_t)std::llround(std::log((double)i) * 256.0);
        }
        for (int c = 0; c < 256; ++c) {
#if FUS_USE_ADAPTIVE_LR
            double scale = FUS_MIX_SCALE / ((double)c * FUS_MIX_DECAY + 1.0) + FUS_MIX_FLOOR;
            mixer_lr[c] = (int32_t)std::clamp((int)std::llround(scale), (int)FUS_MIX_FLOOR, (int)FUS_MIX_MAX);
            double mscale = FUS_META_SCALE / ((double)c * FUS_META_DECAY + 1.0) + FUS_META_FLOOR;
            meta_lr[c] = (int32_t)std::clamp((int)std::llround(mscale), (int)FUS_META_FLOOR, (int)FUS_META_MAX);
#else
            mixer_lr[c] = 8192; // exact fixed lr_shift=8 equivalent in vqrdmulh units
            meta_lr[c] = 8192;
#endif
        }
    }

    inline uint16_t squash(int d) const noexcept {
        if (d < -2048) return 1;
        if (d > 2047) return 65535;
        return squash16[d + 2048];
    }

    inline int stretch_p16(uint16_t p16) const noexcept {
        if (__builtin_expect(p16 < 32, 0)) return stretch_lo16[p16];
        if (__builtin_expect(p16 > 65503, 0)) return -stretch_lo16[65535 - p16];
        return stretch12[p16 >> 4];
    }
};

static const Tables G_TAB;

// Integer Q8 bit-cost table for causal byte-surprise tracking.  The table is
// generated once with exact fixed-point integer operations; index x is the
// cost of the coded probability x/65536 in units of 1/256 bit.
namespace bitcost {
inline uint32_t log2_q8(uint32_t x) {
    if (x == 0) return 0;
    uint32_t k = 0;
    while (k < 16 && (uint32_t(1) << (k + 1)) <= x) ++k;
    uint32_t z = (x << 8) >> k;  // normalized mantissa in [256,511], Q8
    uint32_t frac = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        z = (z * z) >> 8;
        if (z >= 512) {
            z >>= 1;
            frac |= 0x80u >> i;
        }
    }
    return (k << 8) + frac;
}

inline std::array<uint16_t, 65536> make_cost_q8() {
    std::array<uint16_t, 65536> out{};
    for (uint32_t x = 1; x < 65536; ++x) {
        out[x] = (uint16_t)(4096u - log2_q8(x));
    }
    return out;
}

static const std::array<uint16_t, 65536> COST_Q8 = make_cost_q8();

inline uint16_t cost_q8(uint16_t p16, int bit) noexcept {
    uint32_t q = bit ? (uint32_t)p16 : (65536u - (uint32_t)p16);
    q = std::clamp(q, 1u, 65535u);
    return COST_Q8[q];
}
} // namespace bitcost

#if FUS_USE_RMSPROP
// ---------------------------------------------------------------------------
// Deterministic fixed-point RMSProp preconditioning, ported from Rust pipr's
// precond.rs/simd.rs.  Inputs are Q8 logits, power is their Q16 mean-square,
// and inverse denominators are `(256/sqrt(power + 128^2))` in Q15.
// ---------------------------------------------------------------------------
namespace rmsprop {
static_assert(FUS_RMSPROP_REF_Q8 >= 256 && FUS_RMSPROP_REF_Q8 <= 1024 &&
              (FUS_RMSPROP_REF_Q8 % 256) == 0,
              "RMSProp reference currently supports integer multiples of 256 up to 1024");
constexpr int REF_SCALE = FUS_RMSPROP_REF_Q8 / 256;
constexpr size_t RSQRT_LUT_BASE = 256;
constexpr size_t RSQRT_LUT_LEN = 768;

consteval uint64_t isqrt_u64_const(uint64_t x) {
    uint64_t lo = 0, hi = uint64_t(1) << 25;
    while (lo + 1 < hi) {
        uint64_t mid = (lo + hi) / 2;
        if (mid * mid <= x) lo = mid; else hi = mid;
    }
    return lo;
}

consteval std::array<uint32_t, RSQRT_LUT_LEN> make_rsqrt_lut() {
    std::array<uint32_t, RSQRT_LUT_LEN> out{};
    for (size_t i = 0; i < RSQRT_LUT_LEN; ++i) {
        uint64_t n = uint64_t(RSQRT_LUT_BASE + i);
        uint64_t root_scaled = isqrt_u64_const(n << 40);
        out[i] = uint32_t(((uint64_t(1) << 40) + root_scaled / 2) / root_scaled);
    }
    return out;
}

constexpr auto RSQRT_LUT = make_rsqrt_lut();

inline uint32_t inverse_denominator(uint32_t power) noexcept {
    uint64_t v = uint64_t(power) + 128u * 128u;
    int floor_log2 = 63 - __builtin_clzll(v);
    int even_exp = floor_log2 & ~1;
    size_t norm = size_t(v >> (even_exp - 8));
    uint32_t base = RSQRT_LUT[norm - RSQRT_LUT_BASE];
    int right = even_exp / 2 - 7;
    uint32_t rounding = (uint32_t(1) << right) >> 1;
    return (base + rounding) >> right;
}

inline int32_t normalized_input(int32_t t, uint32_t inv) noexcept {
    int32_t product = t * int32_t(inv);
    int32_t magnitude = product < 0 ? -product : product;
    int32_t collapsed = ((magnitude + 16512) >> 15) * REF_SCALE;
    return product < 0 ? -collapsed : collapsed;
}

inline int32_t train_delta(int32_t t, int32_t err) noexcept {
    return (((t * err * 2) >> 16) + 1) >> 1;
}

inline void train_scalar(int16_t &w, int32_t effective, int32_t err) noexcept {
#if FUS_RMSPROP_FAST_TRAIN
    int32_t delta = (effective * err + 16384) >> 15;
#else
    int32_t delta = train_delta(effective, err);
#endif
    int32_t nw = int32_t(w) + delta;
    w = int16_t(std::clamp(nw, -32768, 32767));
}

#if PIPR_NEON
inline uint32x4_t power_next4(uint32x4_t power, int32x4_t t) noexcept {
    int32x4_t tsq = vmulq_s32(t, t);
#if FUS_PRECOND_ADAGRAD
    return vqaddq_u32(power, vreinterpretq_u32_s32(tsq));
#else
    int32x4_t diff = vsubq_s32(tsq, vreinterpretq_s32_u32(power));
    int32x4_t inc = vmulq_s32(diff, vdupq_n_s32(33));
    int32x4_t delta = vshrq_n_s32(vaddq_s32(inc, vdupq_n_s32(16384)), 15);
    return vaddq_u32(power, vreinterpretq_u32_s32(delta));
#endif
}

inline uint32x4_t rsqrt_inv4(uint32x4_t power) noexcept {
    uint32x4_t v = vaddq_u32(power, vdupq_n_u32(128u * 128u));
    uint32x4_t clz = vclzq_u32(v);
    uint32x4_t floor_log2 = vsubq_u32(vdupq_n_u32(31), clz);
    uint32x4_t even_exp = vandq_u32(floor_log2, vdupq_n_u32(~1u));
    int32x4_t norm_shift = vsubq_s32(vdupq_n_s32(8), vreinterpretq_s32_u32(even_exp));
    uint32x4_t norm = vshlq_u32(v, norm_shift);
    uint32x4_t idxv = vsubq_u32(norm, vdupq_n_u32(uint32_t(RSQRT_LUT_BASE)));
    alignas(16) uint32_t idx[4];
    vst1q_u32(idx, idxv);
    alignas(16) uint32_t gathered[4] = {
        RSQRT_LUT[idx[0]], RSQRT_LUT[idx[1]], RSQRT_LUT[idx[2]], RSQRT_LUT[idx[3]]
    };
    uint32x4_t base = vld1q_u32(gathered);
    uint32x4_t half_exp = vshrq_n_u32(even_exp, 1);
    int32x4_t right = vsubq_s32(vreinterpretq_s32_u32(half_exp), vdupq_n_s32(7));
    uint32x4_t one_shifted = vshlq_u32(vdupq_n_u32(1), right);
    uint32x4_t round = vshrq_n_u32(one_shifted, 1);
    int32x4_t neg_right = vsubq_s32(vdupq_n_s32(0), right);
    return vshlq_u32(vaddq_u32(base, round), neg_right);
}

inline int32x4_t effective4(int32x4_t t, uint32x4_t inv) noexcept {
    int32x4_t prod = vmulq_s32(t, vreinterpretq_s32_u32(inv));
    int32x4_t sign = vshrq_n_s32(prod, 31);
    int32x4_t absv = vsubq_s32(veorq_s32(prod, sign), sign);
    uint32x4_t mag = vshrq_n_u32(vaddq_u32(vreinterpretq_u32_s32(absv), vdupq_n_u32(16512)), 15);
    int32x4_t mag_signed = vreinterpretq_s32_u32(mag);
    int32x4_t eff = vsubq_s32(veorq_s32(mag_signed, sign), sign);
    if constexpr (REF_SCALE != 1) eff = vmulq_n_s32(eff, REF_SCALE);
    return eff;
}

inline int16x8_t train_effective8(int16x8_t w, int32x4_t efflo, int32x4_t effhi, int32x4_t err2) noexcept {
    int32x4_t one = vdupq_n_s32(1);
    int32x4_t dlo = vshrq_n_s32(vaddq_s32(vshrq_n_s32(vmulq_s32(efflo, err2), 16), one), 1);
    int32x4_t dhi = vshrq_n_s32(vaddq_s32(vshrq_n_s32(vmulq_s32(effhi, err2), 16), one), 1);
    int32x4_t wlo = vmovl_s16(vget_low_s16(w));
    int32x4_t whi = vmovl_s16(vget_high_s16(w));
    int32x4_t minv = vdupq_n_s32(-32768);
    int32x4_t maxv = vdupq_n_s32(32767);
    int32x4_t clo = vminq_s32(vmaxq_s32(vaddq_s32(wlo, dlo), minv), maxv);
    int32x4_t chi = vminq_s32(vmaxq_s32(vaddq_s32(whi, dhi), minv), maxv);
    return vcombine_s16(vmovn_s32(clo), vmovn_s32(chi));
}
#endif

// Exact stride-N refresh rule for one fusion mixer row.  On refresh
// visits power and inverse denominators advance even for zero inputs (unless
// the whole chunk is in the proven zero-input fixed-point range).  Between
// refreshes only cached inverse denominators are used.
template <int NMODELS>
inline void train_update(int16_t *weights, uint32_t *power, uint32_t *inv_cache,
                         const int16_t *inputs, int32_t err, bool refresh) noexcept {
    static_assert(NMODELS > 0 && (NMODELS % 8) == 0, "RMSProp rows must be whole NEON octets");
#if PIPR_NEON
#if !FUS_RMSPROP_FAST_TRAIN
    int32x4_t err2 = vdupq_n_s32(err * 2);
#endif
    for (int i = 0; i < NMODELS; i += 8) {
        int16x8_t t8 = vld1q_s16(inputs + i);
        bool has_input = vmaxvq_u16(vreinterpretq_u16_s16(t8)) != 0;
        if (!refresh && !has_input) continue;
        int32x4_t tlo = vmovl_s16(vget_low_s16(t8));
        int32x4_t thi = vmovl_s16(vget_high_s16(t8));
        uint32x4_t invlo, invhi;
        if (refresh) {
            uint32_t *pp = power + i;
            uint32x4_t plo = vld1q_u32(pp);
            uint32x4_t phi = vld1q_u32(pp + 4);
            if (!has_input) {
                uint32_t pmax = vmaxvq_u32(vmaxq_u32(plo, phi));
                if (pmax <= 496) continue;
            }
            uint32x4_t nplo = power_next4(plo, tlo);
            uint32x4_t nphi = power_next4(phi, thi);
            vst1q_u32(pp, nplo);
            vst1q_u32(pp + 4, nphi);
            invlo = rsqrt_inv4(nplo);
            invhi = rsqrt_inv4(nphi);
            uint32_t *cp = inv_cache + i;
            vst1q_u32(cp, invlo);
            vst1q_u32(cp + 4, invhi);
            if (!has_input) continue;
        } else {
            const uint32_t *cp = inv_cache + i;
            invlo = vld1q_u32(cp);
            invhi = vld1q_u32(cp + 4);
        }
        int32x4_t efflo = effective4(tlo, invlo);
        int32x4_t effhi = effective4(thi, invhi);
        int16_t *wp = weights + i;
        int16x8_t w = vld1q_s16(wp);
#if FUS_RMSPROP_FAST_TRAIN
        int16x8_t eff8 = vcombine_s16(vmovn_s32(efflo), vmovn_s32(effhi));
        int16x8_t verr = vdupq_n_s16((int16_t)err);
        vst1q_s16(wp, vqaddq_s16(w, vqrdmulhq_s16(eff8, verr)));
#else
        vst1q_s16(wp, train_effective8(w, efflo, effhi, err2));
#endif
    }
#else
    for (int base = 0; base < NMODELS; base += 8) {
        bool has_input = false;
        bool live_power = false;
        for (int j = 0; j < 8; ++j) {
            has_input = has_input || inputs[base + j] != 0;
            live_power = live_power || power[base + j] > 496;
        }
        if (refresh) {
            if (!has_input && !live_power) continue;
            for (int j = 0; j < 8; ++j) {
                const int i = base + j;
                const int32_t t = inputs[i];
                const uint32_t tsq = (uint32_t)((int64_t)t * (int64_t)t);
#if FUS_PRECOND_ADAGRAD
                const uint64_t sum = (uint64_t)power[i] + tsq;
                power[i] = (uint32_t)std::min<uint64_t>(sum, UINT32_MAX);
#else
                const uint32_t diff = tsq - power[i];
                const uint32_t inc = diff * 33u + 16384u;
                const int32_t correction = (int32_t)inc >> 15;
                power[i] = power[i] + (uint32_t)correction;
#endif
                inv_cache[i] = inverse_denominator(power[i]);
            }
            if (!has_input) continue;
        } else if (!has_input) {
            continue;
        }
        for (int j = 0; j < 8; ++j) {
            const int i = base + j;
            const int32_t t = inputs[i];
            if (t != 0) train_scalar(weights[i], normalized_input(t, inv_cache[i]), err);
        }
    }
#endif
}
} // namespace rmsprop
#endif // FUS_USE_RMSPROP

// ---------------------------------------------------------------------------
// Algorithmic PAQ-style 256-state bit-history automaton.  States 0..30 are
// exact histories through length four; longer histories use the classic
// count-pair lattice bounded by (42,41,13,6,5), with PAQ logarithmic
// opposite-count discounting.  States 253..255 are inert neutral padding.
// ---------------------------------------------------------------------------
struct StateTable {
    uint8_t next[256][2];
    uint16_t init_p12[256];
    uint8_t prio[256];

    StateTable() { build_paq(); }

    static inline uint16_t make_init_p12(int n0, int n1) noexcept {
        double p = (n1 + 0.5) / (n0 + n1 + 1.0);
        return (uint16_t)std::clamp((int)std::llround(p * 4096.0), 1, 4095);
    }

    void build_paqgen(const std::array<int, 5> &bounds, int discount_div) {
        constexpr int N = 96;
        uint8_t t[N][N][2] = {};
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
        for (int i = 0; i < 256; ++i) {
            for (int y = 0; y <= i; ++y) {
                int x = i - y;
                int n = num_states(x, y, num_states);
                if (n) {
                    if (state + n > 256) return build_paqgen({42, 41, 13, 6, 5}, 6);
                    t[x][y][0] = (uint8_t)state;
                    t[x][y][1] = (uint8_t)n;
                    state += n;
                }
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
                if (y < 2) {
                    --x;
                } else {
                    x = (x * (y - 1) + (y / 2)) / y;
                    --y;
                }
            }
            if (x < 0 || y < 0 || x >= N || y >= N || !t[x][y][1]) return {0, 0};
            return {x, y};
        };

        state = 0;
        for (int i = 0; i < N && state < 256; ++i) {
            for (int y = 0; y <= i && state < 256; ++y) {
                int x = i - y;
                for (int k = 0; k < t[x][y][1] && state < 256; ++k) {
                    int ns0 = 0, ns1 = 0;
                    if (state < 15) {
                        int x0 = x + 1, y0 = y;
                        int x1 = x, y1 = y + 1;
                        ns0 = t[x0][y0][0] + state - t[x][y][0];
                        ns1 = t[x1][y1][0] + state - t[x][y][0];
                        if (x > 0) ns1 += t[x - 1][y + 1][1];
                    } else if (t[x][y][1]) {
                        auto c0 = next_counts(x, y, 0, next_counts);
                        auto c1 = next_counts(x, y, 1, next_counts);
                        ns0 = t[c0.first][c0.second][0];
                        ns1 = t[c1.first][c1.second][0] + (t[c1.first][c1.second][1] > 1 ? 1 : 0);
                    }
                    next[state][0] = (uint8_t)ns0;
                    next[state][1] = (uint8_t)ns1;
                    init_p12[state] = make_init_p12(x, y);
                    prio[state] = (uint8_t)std::min(255, x + y);
                    ++state;
                }
            }
        }
        for (; state < 256; ++state) {
            next[state][0] = next[state][1] = (uint8_t)state;
            init_p12[state] = 2048;
            prio[state] = 0;
        }
    }

    void build_paq() {
        build_paqgen({42, 41, 13, 6, 5}, 6);
    }
};

static const StateTable G_ST;

// ---------------------------------------------------------------------------
// Core CM building blocks
// ---------------------------------------------------------------------------
class StateMap {
public:
    explicit StateMap(int n = 256, int limit = 256, bool nibble_state = false) : limit_(limit), t_(n) {
        const uint32_t init_count = nibble_state ? 4u : 0u;
        for (int i = 0; i < n; ++i) {
            uint32_t p12 = (n == 256) ? G_ST.init_p12[i] : 2048u;
            t_[i] = (p12 << 20) | init_count;
        }
    }

    inline int p(int cx) noexcept {
        cxt_ = cx;
        last_v_ = t_[cx];
        return (int)(last_v_ >> 20);
    }

    inline void update(int bit) noexcept {
        uint32_t val = update_value(last_v_, bit);
        t_[cxt_] = val;
        last_v_ = val;
    }

    // Exact one-load predict+update used by the plaintext-hinted encoder.
    inline int p_update(int cx, int bit) noexcept {
        cxt_ = cx;
        uint32_t v = t_[cx];
        int r = (int)(v >> 20);
        last_v_ = update_value(v, bit);
        t_[cx] = last_v_;
        return r;
    }

private:
    inline uint32_t update_value(uint32_t val, int bit) const noexcept {
        uint32_t n = val & 1023u;
        uint32_t pr = val >> 10;
        if ((int)n < limit_) ++n;
        int target = bit ? ((1 << 22) - 1) : 0;
        int err = target - (int)pr;
#if FUS_SM_FIXED_SHIFT
        pr = (uint32_t)((int)pr + (err >> FUS_SM_FIXED_SHIFT));
#else
        pr = (uint32_t)((int)pr + (((int64_t)err * G_TAB.dt[n]) >> 14));
#endif
        return (pr << 10) | n;
    }

    int limit_;
    int cxt_ = 0;
    uint32_t last_v_ = 0;
    std::vector<uint32_t> t_;
};

class DirectMap {
public:
#if FUS_USE_COUNT_DIRECT
    explicit DirectMap(int n, int shift = 5) : limit_(256), t_(n, 2048u << 20) {
        (void)shift;
    }

    inline int p12(int cx) noexcept {
        cxt_ = cx;
        last_v32_ = t_[cx];
        return (int)(last_v32_ >> 20);
    }

    inline void update(int bit) noexcept {
        uint32_t v = last_v32_;
        uint32_t n = v & 1023u;
        uint32_t pr = v >> 10;
        n += (n < (uint32_t)limit_);
        int target = bit ? ((1 << 22) - 1) : 0;
        int err = target - (int)pr;
        pr = (uint32_t)((int)pr + (((err >> 4) * (int)G_TAB.dt[n]) >> 10));
        v = (pr << 10) | n;
        t_[cxt_] = v;
        last_v32_ = v;
    }

private:
    int limit_;
    int cxt_ = 0;
    uint32_t last_v32_ = 0;
    std::vector<uint32_t> t_;
#else
    explicit DirectMap(int n, int shift = 5) : shift_(shift), t_(n, 1u << 15) {}

    inline int p12(int cx) noexcept {
        cxt_ = cx;
        last_v_ = t_[cx];
        return std::clamp((int)(last_v_ >> 4), 1, 4095);
    }

    inline void update(int bit) noexcept {
        uint16_t pr = last_v_;
        if (bit) pr += (uint16_t)((65535u - pr) >> shift_);
        else pr -= (uint16_t)(pr >> shift_);
        t_[cxt_] = pr;
        last_v_ = pr;
    }

    inline int p12_update(int cx, int bit) noexcept {
        cxt_ = cx;
        uint16_t v = t_[cx];
        int r = std::clamp((int)(v >> 4), 1, 4095);
        uint16_t pr = v;
        if (bit) pr += (uint16_t)((65535u - pr) >> shift_);
        else pr -= (uint16_t)(pr >> shift_);
        t_[cx] = pr;
        last_v_ = pr;
        return r;
    }

private:
    int shift_;
    int cxt_ = 0;
    uint16_t last_v_ = 0;
    std::vector<uint16_t> t_;
#endif
};

struct alignas(16) NibbleEntry {
    uint8_t tag;
    uint8_t states[15];
};

struct alignas(32) NibbleBucket {
    NibbleEntry way[2];
};

class NibbleHashModel {
public:
    NibbleHashModel(uint32_t log2_buckets, int sm_limit = 512, int cond_mode = 0)
        : mask_((1u << log2_buckets) - 1u),
          table_(1u << log2_buckets),
          cond_mode_(cond_mode),
          sm_(256 * (cond_mode ? 16 : 1), sm_limit, true) {}

    inline void prefetch(uint64_t h) const noexcept {
        __builtin_prefetch(&table_[h & mask_], 1, 1);
    }

    inline void set_nibble_context(uint64_t h) noexcept {
        uint32_t idx = (uint32_t)(h & mask_);
        uint8_t tag = (uint8_t)((h >> 24) ^ (h >> 32));
        if (tag == 0) tag = 1;
        NibbleBucket &b = table_[idx];
        if (b.way[0].tag == tag) {
            cur_ = b.way[0].states;
            return;
        }
        if (b.way[1].tag == tag) {
            NibbleEntry tmp = b.way[1];
            b.way[1] = b.way[0];
            b.way[0] = tmp;
            cur_ = b.way[0].states;
            return;
        }
        b.way[1] = b.way[0];
        b.way[0].tag = tag;
        std::memset(b.way[0].states, 0, 15);
        cur_ = b.way[0].states;
    }

    inline int sm_context(int st, int sm_cond) const noexcept {
        return cond_mode_ ? (st + ((sm_cond & 15) << 8)) : st;
    }

    inline int predict(int nib_ctx, int sm_cond = 0) noexcept {
        st_ptr_ = &cur_[nib_ctx - 1];
        last_state_ = *st_ptr_;
        return sm_.p(sm_context(last_state_, sm_cond));
    }

    inline void update(int bit) noexcept {
        if (!st_ptr_) return;
        sm_.update(bit);
        const uint8_t ns = G_ST.next[last_state_][bit];
        *st_ptr_ = ns;
        last_state_ = ns;
    }

    // Exact fused plaintext-encoder form: the returned probability is read
    // before the state-map update, while the nibble state transition itself is
    // independent of that probability update.
    inline int predict_update(int nib_ctx, int bit, int sm_cond = 0) noexcept {
        st_ptr_ = &cur_[nib_ctx - 1];
        uint8_t st = *st_ptr_;
        int r = sm_.p_update(sm_context(st, sm_cond), bit);
        *st_ptr_ = G_ST.next[st][bit];
        return r;
    }

    void reset_transient() noexcept {
        cur_ = nullptr;
        st_ptr_ = nullptr;
    }

private:
    uint32_t mask_;
    ZeroBuf<NibbleBucket> table_;
    int cond_mode_ = 0;
    StateMap sm_;
    uint8_t *cur_ = nullptr;
    uint8_t *st_ptr_ = nullptr;
    uint8_t last_state_ = 0;
};

// ---------------------------------------------------------------------------
// CMTurbo Top3 byte bank: sixteen orthogonal byte-oriented context models.
// Unlike nibble-state models, each lane keeps the top 3 successor bytes plus
// an escape count and updates the byte statistics only once per byte.
// ---------------------------------------------------------------------------
#if PIPR_NEON
static inline float32x4_t neon_ln256_4(uint32x4_t x) noexcept {
    float32x4_t fx = vcvtq_f32_u32(x);
    int32x4_t bits = vreinterpretq_s32_f32(fx);
    float32x4_t fe = vcvtq_f32_s32(vsubq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(127)));
    float32x4_t fm = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(bits, vdupq_n_s32(0x007FFFFF)), vdupq_n_s32(0x3F800000)));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.09886529f), fm, vdupq_n_f32(0.16404256f));
    p = vfmaq_f32(vdupq_n_f32(3.14829793f), fm, p);
    p = vfmaq_f32(vdupq_n_f32(-2.21347520f), fm, p);
    return vmulq_n_f32(vaddq_f32(fe, p), 177.445678f);
}

static inline int16x8_t neon_logit8(uint16x8_t a1, uint16x8_t a0) noexcept {
    float32x4_t dlo = vsubq_f32(neon_ln256_4(vmovl_u16(vget_low_u16(a1))), neon_ln256_4(vmovl_u16(vget_low_u16(a0))));
    float32x4_t dhi = vsubq_f32(neon_ln256_4(vmovl_u16(vget_high_u16(a1))), neon_ln256_4(vmovl_u16(vget_high_u16(a0))));
    int16x8_t r = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(dlo)), vqmovn_s32(vcvtnq_s32_f32(dhi)));
    return vminq_s16(vmaxq_s16(r, vdupq_n_s16(-2048)), vdupq_n_s16(2047));
}

#endif

static inline float neon_ln256_scalar(uint32_t x) noexcept {
    const float fx = (float)x;
    uint32_t bits;
    std::memcpy(&bits, &fx, 4);
    const float fe = (float)((int32_t)(bits >> 23) - 127);
    const uint32_t mantissa_bits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float fm;
    std::memcpy(&fm, &mantissa_bits, 4);
    float p = std::fmaf(fm, 0.16404256f, -1.09886529f);
    p = std::fmaf(fm, p, 3.14829793f);
    p = std::fmaf(fm, p, -2.21347520f);
    volatile float sum = fe + p;
    return sum * 177.445678f;
}

static inline int16_t neon_logit_scalar(uint16_t a1, uint16_t a0) noexcept {
    volatile float d = neon_ln256_scalar(a1) - neon_ln256_scalar(a0);
    const long r = std::lrintf(d);
    return (int16_t)std::clamp<long>(r, -2048, 2047);
}

struct alignas(32) Top3Bucket4 {
    uint8_t tags[4];
    uint8_t esc[4];
    uint8_t b[4][3];
    uint8_t c[4][3];
};

class Top3Bank16 {
public:
    static constexpr int N = 16;

    void init(const uint32_t (&l2)[N]) {
        for (int m = 0; m < N; ++m) {
            mask_[m] = (1u << l2[m]) - 1u;
            tab_[m] = ZeroBuf<Top3Bucket4>(1u << l2[m]);
        }
    }

    size_t mem_bytes() const noexcept {
        size_t s = 0;
        for (int m = 0; m < N; ++m) s += tab_[m].bytes();
        return s;
    }

    void reset_transient() noexcept {
        for (int m = 0; m < N; ++m) { cur_b_[m] = nullptr; cur_w_[m] = 0; }
        hit_mask_ = 0;
    }

    inline void prefetch(const uint64_t *h) const noexcept {
        for (int m = 0; m < N; ++m) {
            __builtin_prefetch(&tab_[m][h[m] & mask_[m]], 0, 3);
        }
    }

    inline void prefetch_lane(int m, uint64_t h) const noexcept {
        __builtin_prefetch(&tab_[m][h & mask_[m]], 0, 3);
    }

    inline void set_byte(const uint64_t *h) noexcept {
        alignas(16) uint8_t b0[16], b1[16], b2[16];
        alignas(16) uint8_t c0[16], c1[16], c2[16];
        alignas(16) uint16_t ev[16];
        uint32_t hmask = 0;

        for (int m = 0; m < N; ++m) {
            uint64_t hm = h[m];
            uint32_t idx = (uint32_t)(hm & mask_[m]);
            uint8_t tag = (uint8_t)((hm >> 24) ^ (hm >> 32));
            tag += (tag == 0);
            Top3Bucket4 &bk = tab_[m][idx];
            uint32_t t4;
            std::memcpy(&t4, bk.tags, 4);
            uint32_t x = t4 ^ ((uint32_t)tag * 0x01010101u);
            uint32_t hit = (x - 0x01010101u) & ~x & 0x80808080u;
            int w;
            if (__builtin_expect(hit != 0, 1)) {
                w = __builtin_ctz(hit) >> 3;
                b0[m] = bk.b[w][0]; b1[m] = bk.b[w][1]; b2[m] = bk.b[w][2];
                c0[m] = bk.c[w][0]; c1[m] = bk.c[w][1]; c2[m] = bk.c[w][2];
                // Higher order models have lower escape noise; esc scaled cleanly
                ev[m] = (uint16_t)(1u + (bk.esc[w] >> 1));
                hmask |= (1u << m);
            } else {
                w = 0;
                uint32_t bp = bk.tags[0] ? (uint32_t)bk.c[0][0] + bk.c[0][1] + bk.c[0][2] + 1u : 0u;
                for (int k = 1; k < 4; ++k) {
                    uint32_t pk = bk.tags[k] ? (uint32_t)bk.c[k][0] + bk.c[k][1] + bk.c[k][2] + 1u : 0u;
                    if (pk < bp) { bp = pk; w = k; }
                }
                bk.tags[w] = tag;
                bk.esc[w] = 0;
                bk.b[w][0] = bk.b[w][1] = bk.b[w][2] = 0;
                bk.c[w][0] = bk.c[w][1] = bk.c[w][2] = 0;
                b0[m] = b1[m] = b2[m] = 0;
                c0[m] = c1[m] = c2[m] = 0;
                ev[m] = 1;
            }
            cur_b_[m] = &bk;
            cur_w_[m] = (uint8_t)w;
        }
        hit_mask_ = hmask;
#if PIPR_NEON
        vtb0_ = vld1q_u8(b0); vtb1_ = vld1q_u8(b1); vtb2_ = vld1q_u8(b2);
        vac0_ = vld1q_u8(c0); vac1_ = vld1q_u8(c1); vac2_ = vld1q_u8(c2);
        ve_lo_ = vld1q_u16(ev); ve_hi_ = vld1q_u16(ev + 8);
#else
        std::memcpy(sb0_, b0, 16); std::memcpy(sb1_, b1, 16); std::memcpy(sb2_, b2, 16);
        std::memcpy(sc0_, c0, 16); std::memcpy(sc1_, c1, 16); std::memcpy(sc2_, c2, 16);
        std::memcpy(sev_, ev, 32);
#endif
    }

    inline void decay_esc() noexcept {
#if PIPR_NEON
        uint16x8_t v1 = vdupq_n_u16(1);
        ve_lo_ = vmaxq_u16(vshrq_n_u16(ve_lo_, 1), v1);
        ve_hi_ = vmaxq_u16(vshrq_n_u16(ve_hi_, 1), v1);
#else
        for (int m = 0; m < N; ++m) sev_[m] = std::max<uint16_t>(1, sev_[m] >> 1);
#endif
    }

#if PIPR_NEON
    inline void predict_vec(int16x8_t &out_lo, int16x8_t &out_hi) const noexcept {
        uint8x16_t m0 = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(vtb0_), 7));
        uint8x16_t m1 = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(vtb1_), 7));
        uint8x16_t m2 = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(vtb2_), 7));
        uint8x16_t a0 = vandq_u8(vac0_, m0), a1 = vandq_u8(vac1_, m1), a2 = vandq_u8(vac2_, m2);
        uint8x16_t z0 = vbicq_u8(vac0_, m0), z1 = vbicq_u8(vac1_, m1), z2 = vbicq_u8(vac2_, m2);

        uint16x8_t w1_lo = vaddq_u16(vaddw_u8(vaddl_u8(vget_low_u8(a0), vget_low_u8(a1)), vget_low_u8(a2)), ve_lo_);
        uint16x8_t w1_hi = vaddq_u16(vaddw_u8(vaddl_u8(vget_high_u8(a0), vget_high_u8(a1)), vget_high_u8(a2)), ve_hi_);
        uint16x8_t w0_lo = vaddq_u16(vaddw_u8(vaddl_u8(vget_low_u8(z0), vget_low_u8(z1)), vget_low_u8(z2)), ve_lo_);
        uint16x8_t w0_hi = vaddq_u16(vaddw_u8(vaddl_u8(vget_high_u8(z0), vget_high_u8(z1)), vget_high_u8(z2)), ve_hi_);

        out_lo = neon_logit8(w1_lo, w0_lo);
        out_hi = neon_logit8(w1_hi, w0_hi);
    }
#else
    inline void predict_scalar(int16_t *out) const noexcept {
        for (int m = 0; m < N; ++m) {
            uint32_t m0 = (sb0_[m] >> 7), m1 = (sb1_[m] >> 7), m2 = (sb2_[m] >> 7);
            uint32_t w1 = (m0 ? sc0_[m] : 0) + (m1 ? sc1_[m] : 0) + (m2 ? sc2_[m] : 0) + sev_[m];
            uint32_t w0 = (m0 ? 0 : sc0_[m]) + (m1 ? 0 : sc1_[m]) + (m2 ? 0 : sc2_[m]) + sev_[m];
            out[m] = neon_logit_scalar((uint16_t)std::min<uint32_t>(w1, 65535),
                                       (uint16_t)std::min<uint32_t>(w0, 65535));
        }
    }
#endif

    inline void predict_all(int16_t *out) const noexcept {
#if PIPR_NEON
        int16x8_t lo, hi;
        predict_vec(lo, hi);
        vst1q_s16(out, lo);
        vst1q_s16(out + 8, hi);
#else
        predict_scalar(out);
#endif
    }

    inline void update_bit(int bit) noexcept {
#if PIPR_NEON
        uint8x16_t v80 = vdupq_n_u8(0x80u);
        uint8x16_t vbit = vdupq_n_u8(bit ? 0x80u : 0x00u);
        vac0_ = vandq_u8(vac0_, vceqq_u8(vandq_u8(vtb0_, v80), vbit));
        vac1_ = vandq_u8(vac1_, vceqq_u8(vandq_u8(vtb1_, v80), vbit));
        vac2_ = vandq_u8(vac2_, vceqq_u8(vandq_u8(vtb2_, v80), vbit));
        vtb0_ = vshlq_n_u8(vtb0_, 1);
        vtb1_ = vshlq_n_u8(vtb1_, 1);
        vtb2_ = vshlq_n_u8(vtb2_, 1);
#else
        for (int m = 0; m < N; ++m) {
            if (((sb0_[m] >> 7) & 1) != bit) sc0_[m] = 0;
            if (((sb1_[m] >> 7) & 1) != bit) sc1_[m] = 0;
            if (((sb2_[m] >> 7) & 1) != bit) sc2_[m] = 0;
            sb0_[m] <<= 1; sb1_[m] <<= 1; sb2_[m] <<= 1;
        }
#endif
    }

    inline void finish_byte(uint8_t nb) noexcept {
        for (int m = 0; m < N; ++m) {
            Top3Bucket4 &bk = *cur_b_[m];
            int w = cur_w_[m];
            uint8_t *b = bk.b[w];
            uint8_t *c = bk.c[w];
            if (c[0] && b[0] == nb) {
                if (c[0] < 246) c[0] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
            } else if (c[1] && b[1] == nb) {
                if (c[1] < 246) c[1] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[1] > c[0]) { std::swap(b[0], b[1]); std::swap(c[0], c[1]); }
            } else if (c[2] && b[2] == nb) {
                if (c[2] < 246) c[2] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[2] > c[1]) { std::swap(b[1], b[2]); std::swap(c[1], c[2]); }
            } else {
                if (bk.esc[w] < 250) ++bk.esc[w];
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[0] == 0) { b[0] = nb; c[0] = 3; }
                else if (c[1] == 0) { b[1] = nb; c[1] = 3; }
                else if (c[2] == 0) { b[2] = nb; c[2] = 3; }
                else {
                    if (c[2] <= 3) { b[2] = nb; c[2] = 3; }
                    else { c[2] >>= 1; }
                }
            }
        }
    }

    inline uint32_t hit_mask() const noexcept { return hit_mask_; }

private:
    uint32_t mask_[N] = {};
    ZeroBuf<Top3Bucket4> tab_[N];
    Top3Bucket4 *cur_b_[N] = {};
    uint8_t cur_w_[N] = {};
    uint32_t hit_mask_ = 0;
#if PIPR_NEON
    uint8x16_t vtb0_{}, vtb1_{}, vtb2_{}, vac0_{}, vac1_{}, vac2_{};
    uint16x8_t ve_lo_{}, ve_hi_{};
#else
    uint8_t sb0_[16]={}, sb1_[16]={}, sb2_[16]={};
    uint8_t sc0_[16]={}, sc1_[16]={}, sc2_[16]={};
    uint16_t sev_[16]={};
#endif
};


// Eight-byte-continuation companion bank for structural text/code contexts.
// This is the same top-3-successor discipline as Top3Bank16, narrowed to one
// NEON half-vector and extended with per-lane activity gates.  Inactive lanes
// emit exactly zero logits and do not insert/train contexts, reproducing the
// sleeping-expert discipline of the Rust structural lanes.
class Top3Bank8 {
public:
    static constexpr int N = 8;

    void init(const uint32_t (&l2)[N]) {
        for (int m = 0; m < N; ++m) {
            mask_[m] = (1u << l2[m]) - 1u;
            tab_[m] = ZeroBuf<Top3Bucket4>(1u << l2[m]);
        }
    }

    size_t mem_bytes() const noexcept {
        size_t s = 0;
        for (int m = 0; m < N; ++m) s += tab_[m].bytes();
        return s;
    }

    void reset_transient() noexcept {
        for (int m = 0; m < N; ++m) { cur_b_[m] = nullptr; cur_w_[m] = 0; }
        hit_mask_ = 0;
    }

    inline void prefetch(const uint64_t *h, uint32_t active_mask) const noexcept {
        for (int m = 0; m < N; ++m) {
            if ((active_mask >> m) & 1u) __builtin_prefetch(&tab_[m][h[m] & mask_[m]], 0, 3);
        }
    }

    inline void set_byte(const uint64_t *h, uint32_t active_mask) noexcept {
        alignas(8) uint8_t b0[8], b1[8], b2[8];
        alignas(8) uint8_t c0[8], c1[8], c2[8];
        alignas(16) uint16_t ev[8];
        uint32_t hmask = 0;

        for (int m = 0; m < N; ++m) {
            if (((active_mask >> m) & 1u) == 0) {
                b0[m] = b1[m] = b2[m] = 0;
                c0[m] = c1[m] = c2[m] = 0;
                ev[m] = 0;
                cur_b_[m] = nullptr;
                cur_w_[m] = 0;
                continue;
            }
            uint64_t hm = h[m];
            uint32_t idx = (uint32_t)(hm & mask_[m]);
            uint8_t tag = (uint8_t)((hm >> 24) ^ (hm >> 32));
            tag += (tag == 0);
            Top3Bucket4 &bk = tab_[m][idx];
            uint32_t t4;
            std::memcpy(&t4, bk.tags, 4);
            uint32_t x = t4 ^ ((uint32_t)tag * 0x01010101u);
            uint32_t hit = (x - 0x01010101u) & ~x & 0x80808080u;
            int w;
            if (__builtin_expect(hit != 0, 1)) {
                w = __builtin_ctz(hit) >> 3;
                b0[m] = bk.b[w][0]; b1[m] = bk.b[w][1]; b2[m] = bk.b[w][2];
                c0[m] = bk.c[w][0]; c1[m] = bk.c[w][1]; c2[m] = bk.c[w][2];
                ev[m] = (uint16_t)(1u + (bk.esc[w] >> 1));
                hmask |= (1u << m);
            } else {
                w = 0;
                uint32_t bp = bk.tags[0] ? (uint32_t)bk.c[0][0] + bk.c[0][1] + bk.c[0][2] + 1u : 0u;
                for (int k = 1; k < 4; ++k) {
                    uint32_t pk = bk.tags[k] ? (uint32_t)bk.c[k][0] + bk.c[k][1] + bk.c[k][2] + 1u : 0u;
                    if (pk < bp) { bp = pk; w = k; }
                }
                bk.tags[w] = tag;
                bk.esc[w] = 0;
                bk.b[w][0] = bk.b[w][1] = bk.b[w][2] = 0;
                bk.c[w][0] = bk.c[w][1] = bk.c[w][2] = 0;
                b0[m] = b1[m] = b2[m] = 0;
                c0[m] = c1[m] = c2[m] = 0;
                ev[m] = 1;
            }
            cur_b_[m] = &bk;
            cur_w_[m] = (uint8_t)w;
        }
        hit_mask_ = hmask;
#if PIPR_NEON
        vtb0_ = vld1_u8(b0); vtb1_ = vld1_u8(b1); vtb2_ = vld1_u8(b2);
        vac0_ = vld1_u8(c0); vac1_ = vld1_u8(c1); vac2_ = vld1_u8(c2);
        ve_ = vld1q_u16(ev);
#else
        std::memcpy(sb0_, b0, 8); std::memcpy(sb1_, b1, 8); std::memcpy(sb2_, b2, 8);
        std::memcpy(sc0_, c0, 8); std::memcpy(sc1_, c1, 8); std::memcpy(sc2_, c2, 8);
        std::memcpy(sev_, ev, 16);
#endif
    }

    inline void decay_esc() noexcept {
#if PIPR_NEON
        ve_ = vmaxq_u16(vshrq_n_u16(ve_, 1), vdupq_n_u16(1));
#else
        for (int m = 0; m < N; ++m) sev_[m] = std::max<uint16_t>(1, sev_[m] >> 1);
#endif
    }

#if PIPR_NEON
    inline int16x8_t predict_vec() const noexcept {
        uint8x8_t m0 = vreinterpret_u8_s8(vshr_n_s8(vreinterpret_s8_u8(vtb0_), 7));
        uint8x8_t m1 = vreinterpret_u8_s8(vshr_n_s8(vreinterpret_s8_u8(vtb1_), 7));
        uint8x8_t m2 = vreinterpret_u8_s8(vshr_n_s8(vreinterpret_s8_u8(vtb2_), 7));
        uint8x8_t a0 = vand_u8(vac0_, m0), a1 = vand_u8(vac1_, m1), a2 = vand_u8(vac2_, m2);
        uint8x8_t z0 = vbic_u8(vac0_, m0), z1 = vbic_u8(vac1_, m1), z2 = vbic_u8(vac2_, m2);

        uint16x8_t w1 = vaddq_u16(vaddw_u8(vaddl_u8(a0, a1), a2), ve_);
        uint16x8_t w0 = vaddq_u16(vaddw_u8(vaddl_u8(z0, z1), z2), ve_);
        return neon_logit8(w1, w0);
    }
#else
    inline void predict_scalar(int16_t *out) const noexcept {
        for (int m = 0; m < N; ++m) {
            uint32_t m0 = (sb0_[m] >> 7), m1 = (sb1_[m] >> 7), m2 = (sb2_[m] >> 7);
            uint32_t w1 = (m0 ? sc0_[m] : 0) + (m1 ? sc1_[m] : 0) + (m2 ? sc2_[m] : 0) + sev_[m];
            uint32_t w0 = (m0 ? 0 : sc0_[m]) + (m1 ? 0 : sc1_[m]) + (m2 ? 0 : sc2_[m]) + sev_[m];
            out[m] = neon_logit_scalar((uint16_t)std::min<uint32_t>(w1, 65535),
                                       (uint16_t)std::min<uint32_t>(w0, 65535));
        }
    }
#endif

    inline void predict_all(int16_t *out) const noexcept {
#if PIPR_NEON
        vst1q_s16(out, predict_vec());
#else
        predict_scalar(out);
#endif
    }

    inline void update_bit(int bit) noexcept {
#if PIPR_NEON
        uint8x8_t v80 = vdup_n_u8(0x80u);
        uint8x8_t vbit = vdup_n_u8(bit ? 0x80u : 0x00u);
        vac0_ = vand_u8(vac0_, vceq_u8(vand_u8(vtb0_, v80), vbit));
        vac1_ = vand_u8(vac1_, vceq_u8(vand_u8(vtb1_, v80), vbit));
        vac2_ = vand_u8(vac2_, vceq_u8(vand_u8(vtb2_, v80), vbit));
        vtb0_ = vshl_n_u8(vtb0_, 1);
        vtb1_ = vshl_n_u8(vtb1_, 1);
        vtb2_ = vshl_n_u8(vtb2_, 1);
#else
        for (int m = 0; m < N; ++m) {
            if (((sb0_[m] >> 7) & 1) != bit) sc0_[m] = 0;
            if (((sb1_[m] >> 7) & 1) != bit) sc1_[m] = 0;
            if (((sb2_[m] >> 7) & 1) != bit) sc2_[m] = 0;
            sb0_[m] <<= 1; sb1_[m] <<= 1; sb2_[m] <<= 1;
        }
#endif
    }

    inline void finish_byte(uint8_t nb) noexcept {
        for (int m = 0; m < N; ++m) {
            if (!cur_b_[m]) continue;
            Top3Bucket4 &bk = *cur_b_[m];
            int w = cur_w_[m];
            uint8_t *b = bk.b[w];
            uint8_t *c = bk.c[w];
            if (c[0] && b[0] == nb) {
                if (c[0] < 246) c[0] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
            } else if (c[1] && b[1] == nb) {
                if (c[1] < 246) c[1] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[1] > c[0]) { std::swap(b[0], b[1]); std::swap(c[0], c[1]); }
            } else if (c[2] && b[2] == nb) {
                if (c[2] < 246) c[2] += 3;
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[2] > c[1]) { std::swap(b[1], b[2]); std::swap(c[1], c[2]); }
            } else {
                if (bk.esc[w] < 250) ++bk.esc[w];
                else { c[0] >>= 1; c[1] >>= 1; c[2] >>= 1; bk.esc[w] >>= 1; }
                if (c[0] == 0) { b[0] = nb; c[0] = 3; }
                else if (c[1] == 0) { b[1] = nb; c[1] = 3; }
                else if (c[2] == 0) { b[2] = nb; c[2] = 3; }
                else {
                    if (c[2] <= 3) { b[2] = nb; c[2] = 3; }
                    else { c[2] >>= 1; }
                }
            }
        }
    }

    inline uint32_t hit_mask() const noexcept { return hit_mask_; }

private:
    uint32_t mask_[N] = {};
    ZeroBuf<Top3Bucket4> tab_[N];
    Top3Bucket4 *cur_b_[N] = {};
    uint8_t cur_w_[N] = {};
    uint32_t hit_mask_ = 0;
#if PIPR_NEON
    uint8x8_t vtb0_{}, vtb1_{}, vtb2_{}, vac0_{}, vac1_{}, vac2_{};
    uint16x8_t ve_{};
#else
    uint8_t sb0_[8]={}, sb1_[8]={}, sb2_[8]={};
    uint8_t sc0_[8]={}, sc1_[8]={}, sc2_[8]={};
    uint16_t sev_[8]={};
#endif
};

class MatchModel {
public:
    MatchModel(const uint8_t *buf, uint32_t log2_ht8 = 21, uint32_t log2_ht4 = 19,
               bool allow_len3 = false, bool enhanced_2way = false, bool mmc_active = true)
        : buf_(buf),
          mask8_((1u << log2_ht8) - 1u),
          mask4_((1u << log2_ht4) - 1u),
          mask3_((1u << 18) - 1u),
          allow_len3_(allow_len3),
          enhanced_2way_(enhanced_2way),
          mmc_active_(mmc_active),
          ht8_(1u << log2_ht8),
          ht4_(1u << log2_ht4),
          ht3_(allow_len3 ? (1u << 18) : 1u),
          sm_((FUS_MMC_ENABLE != 0) ? (64 * 8 * 2 * 8 * 4) : (64 * 2 * 8 * 8), 256) {}

    inline void prefetch_pos(uint32_t pos) const noexcept {
        if (pos < 8) return;
        uint64_t w8;
        std::memcpy(&w8, buf_ + pos - 8, 8);
        uint32_t w4 = (uint32_t)(w8 >> 32);
        uint64_t key_hi = enhanced_2way_ ? (w8 >> 16) : w8;
        __builtin_prefetch(&ht8_[(uint32_t)hash64(key_hi) & mask8_], 0, 3);
        __builtin_prefetch(&ht4_[hash32(w4) & mask4_], 0, 3);
        if (allow_len3_) __builtin_prefetch(&ht3_[hash32(w4 >> 8) & mask3_], 0, 3);
    }

    MatchModel(const MatchModel &o)
        : buf_(o.buf_),
          mask8_(o.mask8_), mask4_(o.mask4_), mask3_(o.mask3_),
          allow_len3_(o.allow_len3_),
          enhanced_2way_(o.enhanced_2way_),
          mmc_active_(o.mmc_active_),
          sm_(o.sm_),
          match_pos_(o.match_pos_),
          match_len_(o.match_len_),
          match_dist_(o.match_dist_),
          expected_byte_(o.expected_byte_),
          active_in_byte_(o.active_in_byte_),
          used_sm_(o.used_sm_),
          alt_pos_(o.alt_pos_),
          alt_len_(o.alt_len_),
          alt_byte_(o.alt_byte_),
          clone_index_(o.clone_index_) {
        if (o.clone_index_) {
            ht8_ = o.ht8_;
            ht4_ = o.ht4_;
            ht3_ = o.ht3_;
        } else {
            ht8_ = ZeroBuf<QuadPos>(o.ht8_.size());
            ht4_ = ZeroBuf<QuadPos>(o.ht4_.size());
            ht3_ = ZeroBuf<QuadPos>(o.ht3_.size());
            match_pos_ = 0;
            match_len_ = 0;
            match_dist_ = 0;
            expected_byte_ = 0;
            active_in_byte_ = false;
            used_sm_ = false;
            alt_pos_ = 0;
            alt_len_ = 0;
            alt_byte_ = 0;
        }
    }

    void set_clone_index(bool v) noexcept { clone_index_ = v; }

    inline void on_byte(uint32_t pos) noexcept {
        if (pos < 8) {
            match_len_ = 0;
            active_in_byte_ = false;
            alt_len_ = 0;
            alt_byte_ = 0;
            return;
        }
        uint64_t w8;
        std::memcpy(&w8, buf_ + pos - 8, 8);
        uint32_t w4 = (uint32_t)(w8 >> 32);
        uint64_t key_hi = enhanced_2way_ ? (w8 >> 16) : w8;
        uint32_t h8 = (uint32_t)hash64(key_hi) & mask8_;
        uint32_t h4 = hash32(w4) & mask4_;
        uint32_t w3 = w4 >> 8;
        uint32_t h3 = allow_len3_ ? (hash32(w3) & mask3_) : 0;

        bool continuing = false;
        if (match_len_ > 0) {
            if (buf_[match_pos_] == buf_[pos - 1]) {
                ++match_pos_;
                if (match_len_ < 4096) ++match_len_;
                continuing = true;
            } else {
                match_len_ = 0;
            }
        }
        if constexpr ((FUS_MMC_ENABLE) != 0) {
            if (mmc_active_ && alt_len_ > 0) {
                if (buf_[alt_pos_] == buf_[pos - 1]) {
                    ++alt_pos_;
                    if (alt_len_ < 4096) ++alt_len_;
                } else {
                    alt_len_ = 0;
                }
            }
        }

        if (!continuing && match_len_ == 0) {
            int best_len = 0;
            uint32_t best_pos = 0;
            uint32_t cand_pos[12] = {};
            int cand_len[12] = {};
            int cand_n = 0;

            auto try_pos = [&](uint32_t cand, int min_len) {
                if (cand < 8 || cand >= pos) return;
                int len = 0;
                if (min_len == 3) {
                    if (buf_[cand - 1] != buf_[pos - 1] ||
                        buf_[cand - 2] != buf_[pos - 2] ||
                        buf_[cand - 3] != buf_[pos - 3]) return;
                    len = 3;
                } else {
                    uint32_t cw4;
                    std::memcpy(&cw4, buf_ + cand - 4, 4);
                    if (cw4 != w4) return;
                    len = 4;
                    if (min_len >= 6) {
                        if (buf_[cand - 5] != buf_[pos - 5] || buf_[cand - 6] != buf_[pos - 6]) return;
                        len = 6;
                        if (min_len >= 8) {
                            uint64_t cw8;
                            std::memcpy(&cw8, buf_ + cand - 8, 8);
                            if (cw8 != w8) return;
                            len = 8;
                        }
                    }
                }
                while (len + 8 <= 64 && cand > (uint32_t)(len + 7)) {
                    uint64_t ca, pa;
                    std::memcpy(&ca, buf_ + cand - (uint32_t)len - 8, 8);
                    std::memcpy(&pa, buf_ + pos - (uint32_t)len - 8, 8);
                    if (ca != pa) break;
                    len += 8;
                }
                while (len < 64 && cand > (uint32_t)len &&
                       buf_[cand - 1 - len] == buf_[pos - 1 - len]) {
                    ++len;
                }
                if constexpr ((FUS_MMC_ENABLE) != 0) {
                    if (mmc_active_ && cand_n < 12) {
                        cand_pos[cand_n] = cand;
                        cand_len[cand_n] = len;
                        ++cand_n;
                    }
                }
                if (len > best_len) { best_len = len; best_pos = cand; }
            };

            auto try_table = [&](const ZeroBuf<QuadPos> &ht, uint32_t h, int min_len) {
                const QuadPos &pp = ht[h];
                try_pos(pp.p0, min_len);
                try_pos(pp.p1, min_len);
                try_pos(pp.p2, min_len);
                try_pos(pp.p3, min_len);
            };

            if (enhanced_2way_) {
                if (best_len < 8) try_table(ht8_, h8, 6);
                if (best_len < 5) try_table(ht4_, h4, 4);
                if (allow_len3_ && best_len < 4) try_table(ht3_, h3, 3);
            } else {
                if (best_len == 0) try_table(ht8_, h8, 8);
                if (best_len == 0) try_table(ht4_, h4, 4);
                if (allow_len3_ && best_len == 0) try_table(ht3_, h3, 3);
            }
            match_len_ = best_len;
            match_pos_ = best_pos;
            match_dist_ = (best_len > 0) ? (int)pos - (int)best_pos : 0;
            if constexpr ((FUS_MMC_ENABLE) != 0) {
                if (mmc_active_ && best_len > 0) {
                    const bool keep_old_alt = (alt_len_ > 0 && alt_pos_ != best_pos &&
                                               buf_[alt_pos_] != buf_[best_pos]);
                    if (!keep_old_alt) {
                        int alt_best_len = 0;
                        uint32_t alt_best_pos = 0;
                        for (int i = 0; i < cand_n; ++i) {
                            const uint32_t cand = cand_pos[i];
                            const int len = cand_len[i];
                            if (cand == best_pos || len < 3 || len < alt_best_len) continue;
                            if (buf_[cand] == buf_[best_pos]) continue;
                            alt_best_len = len;
                            alt_best_pos = cand;
                        }
                        if (alt_best_len > 0) {
                            alt_pos_ = alt_best_pos;
                            alt_len_ = alt_best_len;
                        } else if (alt_pos_ == best_pos) {
                            alt_len_ = 0;
                        }
                    }
                }
            }
        }

        insert_pos(ht8_, h8, pos);
        insert_pos(ht4_, h4, pos);
        if (allow_len3_) insert_pos(ht3_, h3, pos);

        expected_byte_ = (match_len_ > 0) ? buf_[match_pos_] : 0;
        active_in_byte_ = (match_len_ > 0);
        if constexpr ((FUS_MMC_ENABLE) != 0) {
            if (!mmc_active_) alt_len_ = 0;
            if (alt_len_ > 0 && alt_pos_ == match_pos_) alt_len_ = 0;
            alt_byte_ = (alt_len_ > 0) ? buf_[alt_pos_] : 0;
        }
    }

    inline int sm_context(int exp_bit, int bit_idx, int len_bin, int alt_class) const noexcept {
        const int db = distance_bin(match_dist_);
        const int base = ((db * 64 + len_bin) * 2 + exp_bit) * 8 + bit_idx;
        if constexpr ((FUS_MMC_ENABLE) != 0) return base * 4 + alt_class;
        else return base;
    }

    static inline bool byte_prefix_matches(uint8_t byte, int c0, int bit_idx) noexcept {
        if (bit_idx == 0) return true;
        const int shift = 8 - bit_idx;
        const uint32_t partial = (uint32_t)(c0 - (1 << bit_idx));
        return ((uint32_t)byte >> shift) == partial;
    }

    inline int alternate_class(int exp_bit, int bit_idx, int c0) const noexcept {
        if constexpr ((FUS_MMC_ENABLE) == 0) return 0;
        if (!mmc_active_ || alt_len_ <= 0 || alt_byte_ == expected_byte_) return 0;
        if (!byte_prefix_matches(alt_byte_, c0, bit_idx)) return 0;
        const int alt_bit = (alt_byte_ >> (7 - bit_idx)) & 1;
        if (alt_bit == exp_bit) return 1;
        const bool strong = (alt_len_ >= 8) || (alt_len_ * 2 >= match_len_);
        return strong ? 3 : 2;
    }

    inline int predict(int bit_idx, int c0) noexcept {
        if (!active_in_byte_ || match_len_ == 0) {
            used_sm_ = false;
            return 2048;
        }
        used_sm_ = true;
        int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
        int len_bin = (match_len_ < 63) ? match_len_ : 63;
        const int alt_class = alternate_class(exp_bit, bit_idx, c0);
        int sm_p = sm_.p(sm_context(exp_bit, bit_idx, len_bin, alt_class));
        int eff_len = enhanced_2way_ ? (match_len_ * 2) : match_len_;
        if constexpr ((FUS_MMC_ENABLE) != 0 && (FUS_MMC_PRIOR) != 0) {
            if (alt_class == 1) eff_len += std::min(alt_len_, 16) / 2;
            else if (alt_class == 2) eff_len = std::max(1, std::min(eff_len, alt_len_ + 2));
            else if (alt_class == 3) eff_len = std::max(1, std::min(eff_len, alt_len_ / 2 + 1));
        }
        int conf_p = exp_bit ? (4095 - (1024 / (eff_len + 2)))
                             : (1 + (1024 / (eff_len + 2)));
        return (sm_p * 3 + conf_p) >> 2;
    }

    inline void update(int bit, int bit_idx) noexcept {
        if (used_sm_) {
            sm_.update(bit);
            int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
            if (bit != exp_bit) {
                active_in_byte_ = false;
                match_len_ = 0;
            }
        }
    }

    // Exact encoder-side fusion of predict() and update().  The weighted
    // probability is formed from the pre-update StateMap value; deactivation
    // after a mismatch is the same independent state transition as update().
    inline int predict_update(int bit, int bit_idx, int c0) noexcept {
        if (!active_in_byte_ || match_len_ == 0) {
            used_sm_ = false;
            return 2048;
        }
        used_sm_ = true;
        int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
        int len_bin = (match_len_ < 63) ? match_len_ : 63;
        const int alt_class = alternate_class(exp_bit, bit_idx, c0);
        int sm_p = sm_.p_update(sm_context(exp_bit, bit_idx, len_bin, alt_class), bit);
        int eff_len = enhanced_2way_ ? (match_len_ * 2) : match_len_;
        if constexpr ((FUS_MMC_ENABLE) != 0 && (FUS_MMC_PRIOR) != 0) {
            if (alt_class == 1) eff_len += std::min(alt_len_, 16) / 2;
            else if (alt_class == 2) eff_len = std::max(1, std::min(eff_len, alt_len_ + 2));
            else if (alt_class == 3) eff_len = std::max(1, std::min(eff_len, alt_len_ / 2 + 1));
        }
        int conf_p = exp_bit ? (4095 - (1024 / (eff_len + 2)))
                             : (1 + (1024 / (eff_len + 2)));
        if (bit != exp_bit) {
            active_in_byte_ = false;
            match_len_ = 0;
        }
        return (sm_p * 3 + conf_p) >> 2;
    }

    inline int length() const noexcept { return active_in_byte_ ? match_len_ : 0; }
    inline uint8_t expected_byte() const noexcept { return active_in_byte_ ? expected_byte_ : 0; }
    inline uint32_t match_position() const noexcept { return active_in_byte_ ? match_pos_ : 0; }
    inline int match_distance() const noexcept { return active_in_byte_ ? match_dist_ : 0; }
    inline uint8_t alt_byte() const noexcept { return (FUS_MMC_ENABLE != 0 && mmc_active_ && alt_len_ > 0) ? alt_byte_ : 0; }
    inline int alt_length() const noexcept { return (FUS_MMC_ENABLE != 0 && mmc_active_) ? alt_len_ : 0; }

    inline void prefetch_index_for_pos_w8(uint32_t pos, uint64_t w8) const noexcept {
        if (pos < 8) return;
        uint32_t w4 = (uint32_t)(w8 >> 32);
        uint64_t key_hi = enhanced_2way_ ? (w8 >> 16) : w8;
        uint32_t h8 = (uint32_t)hash64(key_hi) & mask8_;
        uint32_t h4 = hash32(w4) & mask4_;
        __builtin_prefetch(&ht8_[h8], 0, 3);
        __builtin_prefetch(&ht4_[h4], 0, 3);
        if (allow_len3_) {
            uint32_t h3 = hash32(w4 >> 8) & mask3_;
            __builtin_prefetch(&ht3_[h3], 0, 3);
        }
    }

    inline void prefetch_index_for_pos(uint32_t pos) const noexcept {
        if (pos < 8) return;
        uint64_t w8;
        std::memcpy(&w8, buf_ + pos - 8, 8);
        prefetch_index_for_pos_w8(pos, w8);
    }

    void rebind_buf(const uint8_t *buf) noexcept { buf_ = buf; }

    void reset_index() noexcept {
        ht8_ = ZeroBuf<QuadPos>(ht8_.size());
        ht4_ = ZeroBuf<QuadPos>(ht4_.size());
        ht3_ = ZeroBuf<QuadPos>(ht3_.size());
        match_pos_ = 0;
        match_len_ = 0;
        match_dist_ = 0;
        expected_byte_ = 0;
        active_in_byte_ = false;
        used_sm_ = false;
        alt_pos_ = 0;
        alt_len_ = 0;
        alt_byte_ = 0;
    }

private:
    struct QuadPos { uint32_t p0, p1, p2, p3; };

    inline void insert_pos(ZeroBuf<QuadPos> &ht, uint32_t h, uint32_t pos) noexcept {
        QuadPos &pp = ht[h];
        pp.p3 = pp.p2;
        pp.p2 = pp.p1;
        pp.p1 = pp.p0;
        pp.p0 = pos;
    }

    static inline int distance_bin(int d) noexcept {
        if (d <= 1) return 0;
        return std::min(7, 31 - __builtin_clz((uint32_t)d));
    }

    const uint8_t *buf_;
    uint32_t mask8_, mask4_, mask3_;
    bool allow_len3_;
    bool enhanced_2way_;
    bool mmc_active_ = true;
    ZeroBuf<QuadPos> ht8_;
    ZeroBuf<QuadPos> ht4_;
    ZeroBuf<QuadPos> ht3_;
    StateMap sm_;
    uint32_t match_pos_ = 0;
    int match_len_ = 0;
    int match_dist_ = 0;
    uint8_t expected_byte_ = 0;
    bool active_in_byte_ = false;
    bool used_sm_ = false;
    uint32_t alt_pos_ = 0;
    int alt_len_ = 0;
    uint8_t alt_byte_ = 0;
    bool clone_index_ = true;
};

#if FUS_USE_SPARSE_MATCH
// Causal one-byte-wildcard match predictor.  The exact MatchModel is excellent
// inside long exact copies, but a single varying byte in the most recent four
// bytes destroys all of its hash evidence.  This model indexes the three
// possible four-byte skip-one contexts plus a case/digit-normalized six-byte
// context, validates candidate positions against real history, and predicts
// the continuation byte bit-by-bit.  It deliberately uses only bytes before
// the current position, so encode and decode construct identical state.
class SparseMatchModel {
public:
    explicit SparseMatchModel(const uint8_t *buf, uint32_t log2_ht = FUS_SPARSE_TABLE_BITS)
        : buf_(buf), mask_((1u << log2_ht) - 1u), table_size_(1u << log2_ht),
          sm_(4 * 8 * 2 * 8, 256) {
        for (auto &t : ht_) t = ZeroBuf<PairPos>(table_size_);
    }

    SparseMatchModel(const SparseMatchModel &o)
        : buf_(o.buf_), mask_(o.mask_), table_size_(o.table_size_), sm_(o.sm_),
          active_(o.active_), used_sm_(o.used_sm_), clone_index_(o.clone_index_),
          expected_byte_(o.expected_byte_), gap_kind_(o.gap_kind_), g_len_(o.g_len_) {
        for (int i = 0; i < 4; ++i) {
            if (o.clone_index_) ht_[i] = o.ht_[i];
            else ht_[i] = ZeroBuf<PairPos>(o.ht_[i].size());
        }
        if (!o.clone_index_) clear_prediction();
    }

    void set_clone_index(bool v) noexcept { clone_index_ = v; }
    void rebind_buf(const uint8_t *buf) noexcept { buf_ = buf; }

    void reset_index() noexcept {
        for (auto &t : ht_) t = ZeroBuf<PairPos>(t.size());
        clear_prediction();
    }

    static inline uint8_t norm_byte(uint8_t c) noexcept {
        if (c >= 'A' && c <= 'Z') return (uint8_t)(c + 32);
        if (c >= '0' && c <= '9') return (uint8_t)'0';
        return c;
    }

    inline void clear_active() noexcept { active_ = false; used_sm_ = false; }

    // Index the current position and, when requested, select the best causal
    // candidate.  Index maintenance is separated from validation so callers
    // can skip expensive candidate scanning while an exact match is active.
    inline void on_byte(uint32_t pos, bool need_prediction) noexcept {
        clear_prediction();
        if (pos < 8) return;
        const uint8_t c1 = buf_[pos - 1];
        const uint8_t c2 = buf_[pos - 2];
        const uint8_t c3 = buf_[pos - 3];
        const uint8_t c4 = buf_[pos - 4];
        const uint8_t c5 = buf_[pos - 5];
        const uint8_t c6 = buf_[pos - 6];

        const uint32_t key1 = hash32((((uint32_t)c2 | ((uint32_t)c3 << 8) |
                                     ((uint32_t)c4 << 16) | ((uint32_t)c5 << 24)) ^ 0x51a7u)) & mask_;
        const uint32_t key2 = hash32((((uint32_t)c1 | ((uint32_t)c3 << 8) |
                                     ((uint32_t)c4 << 16) | ((uint32_t)c5 << 24)) ^ 0x62b8u)) & mask_;
        const uint32_t key3 = hash32((((uint32_t)c1 | ((uint32_t)c2 << 8) |
                                     ((uint32_t)c4 << 16) | ((uint32_t)c5 << 24)) ^ 0x73c9u)) & mask_;
        uint64_t nk = 0xcbf29ce484222325ULL;
        const uint8_t nb[6] = {norm_byte(c1), norm_byte(c2), norm_byte(c3),
                               norm_byte(c4), norm_byte(c5), norm_byte(c6)};
        for (uint8_t b : nb) {
            nk ^= b;
            nk *= 0x100000001b3ULL;
        }
        const uint32_t keyn = (uint32_t)hash64(nk ^ 0x84da9f31ULL) & mask_;
        const uint32_t keys[4] = {key1, key2, key3, keyn};

        int best_score = 0;
        uint32_t best_pos = 0;
        int best_kind = 0;
        int best_len = 0;
        if (need_prediction) {
            for (int kind = 0; kind < 4; ++kind) {
                const PairPos &q = ht_[kind][keys[kind]];
                const uint32_t cands[2] = {q.p0, q.p1};
                for (uint32_t cand : cands) {
                    int matched = 0, mismatched = 0;
                    if (!validate(kind, cand, pos, matched, mismatched)) continue;
                    // Prefer long corroborated suffixes, then the more specific
                    // one-byte-gap shapes over the deliberately lossy normalized shape.
                    const int score = matched * 8 - mismatched * 5 - kind;
                    if (score > best_score) {
                        best_score = score;
                        best_pos = cand;
                        best_kind = kind;
                        best_len = matched;
                    }
                }
            }
        }

        for (int kind = 0; kind < 4; ++kind) {
            PairPos &q = ht_[kind][keys[kind]];
            q.p1 = q.p0;
            q.p0 = pos;
        }

        if (best_score > 0) {
            active_ = true;
            expected_byte_ = buf_[best_pos];
            gap_kind_ = (uint8_t)best_kind;
            g_len_ = (uint8_t)std::min(best_len, 63);
        }
    }

    inline int predict(int bit_idx, int c0) noexcept {
        if (!active_) {
            used_sm_ = false;
            return 2048;
        }
        used_sm_ = true;
        const int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
        bool prefix_match = true;
        if (bit_idx > 0) {
            const int cprefix = c0 - (1 << bit_idx);
            const int eprefix = expected_byte_ >> (8 - bit_idx);
            prefix_match = (cprefix == eprefix);
        }
        const int len_bin = (g_len_ < 5) ? 0 : (g_len_ < 7) ? 1 : (g_len_ < 9) ? 2 :
                            (g_len_ < 12) ? 3 : (g_len_ < 16) ? 4 : (g_len_ < 22) ? 5 :
                            (g_len_ < 32) ? 6 : 7;
        const int cx = (((int)gap_kind_ * 8 + len_bin) * 2 + (prefix_match ? 1 : 0)) * 8 + bit_idx;
        const int sm_p = sm_.p(cx);
        const int conf_p = 4095 - (1024 / ((int)g_len_ + 2));
        const int p_match = (sm_p * 3 + conf_p) >> 2;
        return exp_bit ? p_match : (4096 - p_match);
    }

    inline void update(int bit, int bit_idx) noexcept {
        if (!used_sm_) return;
        const int exp_bit = (expected_byte_ >> (7 - bit_idx)) & 1;
        sm_.update(bit == exp_bit);
    }

    inline int predict_update(int bit_idx, int c0, int bit) noexcept {
        const int q = predict(bit_idx, c0);
        update(bit, bit_idx);
        return q;
    }

private:
    struct PairPos { uint32_t p0 = 0, p1 = 0; };

    inline void clear_prediction() noexcept {
        active_ = false;
        used_sm_ = false;
        expected_byte_ = 0;
        gap_kind_ = 0;
        g_len_ = 0;
    }

    inline bool validate(int kind, uint32_t cand, uint32_t pos,
                         int &matched, int &mismatched) const noexcept {
        constexpr int SCAN = FUS_SPARSE_SCAN_LEN;
        if (cand <= SCAN || cand >= pos) return false;
#if FUS_SPARSE_REQUIRE_GAP
        if (kind < 3) {
            const int gap_off = kind + 1;
            if (buf_[pos - (uint32_t)gap_off] == buf_[cand - (uint32_t)gap_off]) return false;
        } else {
            bool raw_diff = false;
            for (int off = 1; off <= 6; ++off) {
                if (buf_[pos - (uint32_t)off] != buf_[cand - (uint32_t)off]) {
                    raw_diff = true;
                    break;
                }
            }
            if (!raw_diff) return false;
        }
#endif
        matched = 0;
        mismatched = 0;
        for (int off = 1; off <= SCAN; ++off) {
            // gap kind 0/1/2 corresponds to ignoring c1/c2/c3 respectively.
            if (kind < 3 && off == kind + 1) continue;
            uint8_t a = buf_[pos - (uint32_t)off];
            uint8_t b = buf_[cand - (uint32_t)off];
            if (kind == 3) {
                a = norm_byte(a);
                b = norm_byte(b);
            }
            if (a == b) {
                ++matched;
            } else {
                ++mismatched;
                if (mismatched > 1) break;
            }
        }
        return mismatched <= 1 && matched >= 4;
    }

    const uint8_t *buf_;
    uint32_t mask_;
    uint32_t table_size_;
    std::array<ZeroBuf<PairPos>, 4> ht_;
    StateMap sm_;
    bool active_ = false;
    bool used_sm_ = false;
    bool clone_index_ = true;
    uint8_t expected_byte_ = 0;
    uint8_t gap_kind_ = 0;
    uint8_t g_len_ = 0;
};

#endif // FUS_USE_SPARSE_MATCH

class IndirectModel {
public:
    explicit IndirectModel(int size_log2)
        : mask_((1u << size_log2) - 1u),
          hist_(1u << size_log2, 0),
          sm_(256, 256) {}

    inline int predict(uint32_t h) noexcept {
        idx_ = h & mask_;
        return sm_.p(hist_[idx_]);
    }

    inline void update(int bit) noexcept {
        sm_.update(bit);
        hist_[idx_] = G_ST.next[hist_[idx_]][bit];
    }

private:
    uint32_t mask_;
    std::vector<uint8_t> hist_;
    StateMap sm_;
    uint32_t idx_ = 0;
};

#ifndef FUS_W4_ICM
#define FUS_W4_ICM 1
#endif
#ifndef FUS_W4_RECORD
#define FUS_W4_RECORD 1
#endif
#ifndef FUS_W4_SPARSE
#define FUS_W4_SPARSE 0
#endif
#ifndef FUS_W4_ICM_MASK
#define FUS_W4_ICM_MASK 0xf
#endif
#ifndef FUS_W4_SPARSE_MODE
#define FUS_W4_SPARSE_MODE 0
#endif
#define FUS_W4_ANY ((FUS_W4_ICM) != 0 || (FUS_W4_RECORD) != 0 || (FUS_W4_SPARSE) != 0)
#ifndef FUS_W4_MIX_INIT
#define FUS_W4_MIX_INIT 128
#endif
#ifndef FUS_W4_MIX_INIT_L47
#define FUS_W4_MIX_INIT_L47 FUS_W4_MIX_INIT
#endif

// ---------------------------------------------------------------------------
// Wave-4 true two-stage byte-history indirect lanes, universal auto-stride
// record evidence, and delimiter-distance sparse skip evidence.
// ---------------------------------------------------------------------------
static inline bool w4_prefix_match(uint8_t byte, int c0, int bit_idx) noexcept {
    if (bit_idx == 0) return true;
    const int shift = 8 - bit_idx;
    const uint32_t partial = (uint32_t)(c0 - (1 << bit_idx));
    return ((uint32_t)byte >> shift) == partial;
}

// Wave-4C indirect-bank configuration.  The extra contexts are compile-time
// addressable individually so every lane/context family can be ablated without
// changing the bitstream format or the deterministic encode/decode procedure.
#ifndef FUS_W4_BANK_MODE
#define FUS_W4_BANK_MODE 3  // 0=Wave-4A byte chain, 1/2=ablations, 3=packed 3-byte MRU multi-candidate bank
#endif
#ifndef FUS_W4_BANK_SM
#define FUS_W4_BANK_SM 131072
#endif
#ifndef FUS_W4_O2_LOG
#define FUS_W4_O2_LOG 16
#endif
#ifndef FUS_W4_O3_LOG
#define FUS_W4_O3_LOG 17
#endif
#ifndef FUS_W4_WORD_LOG
#define FUS_W4_WORD_LOG 20
#endif
#ifndef FUS_W4X_LOG
#define FUS_W4X_LOG 17
#endif
#ifndef FUS_W4X_WB_LOG
#define FUS_W4X_WB_LOG 20
#endif
#ifndef FUS_W4X_SW_LOG
#define FUS_W4X_SW_LOG 20
#endif
#ifndef FUS_W4X_WS_LOG
#define FUS_W4X_WS_LOG 20
#endif
#ifndef FUS_W4X_O4_LOG
#define FUS_W4X_O4_LOG FUS_W4X_LOG
#endif
#ifndef FUS_W4X_O6_LOG
#define FUS_W4X_O6_LOG FUS_W4X_LOG
#endif
#ifndef FUS_W4X_LC_LOG
#define FUS_W4X_LC_LOG FUS_W4X_LOG
#endif
#ifndef FUS_W4X_TOK_LOG
#define FUS_W4X_TOK_LOG FUS_W4X_LOG
#endif
#ifndef FUS_W4X_STEM_LOG
#define FUS_W4X_STEM_LOG FUS_W4X_LOG
#endif
#ifndef FUS_W4X_STEM2_LOG
#define FUS_W4X_STEM2_LOG FUS_W4X_LOG
#endif
#ifndef FUS_W4_FIXED_SM
#define FUS_W4_FIXED_SM 131072
#endif
#ifndef FUS_W4_WORD_BOUNDARY
#define FUS_W4_WORD_BOUNDARY 0
#endif
#ifndef FUS_W4_BANK_PCOUNTS
#define FUS_W4_BANK_PCOUNTS 0
#endif
#ifndef FUS_W4_BANK_TAGBITS
#define FUS_W4_BANK_TAGBITS 3  // nonzero mode: use spare payload bits 28..30 as a collision tag
#endif
#ifndef FUS_W4_BANK_TAGSOFT
#define FUS_W4_BANK_TAGSOFT 0  // soft mismatches retain bytes at minimum confidence instead of discarding them
#endif
#ifndef FUS_W4X_WARMUP
#define FUS_W4X_WARMUP 256  // causal byte-count warm-up gate for the experimental linguistic lanes
#endif
#ifndef FUS_W4X_TOK_AUX
#define FUS_W4X_TOK_AUX 0
#endif
#ifndef FUS_W4X_MASK
#define FUS_W4X_MASK 647  // WB|SW|WS|STEM|O1
#endif
#define FUS_W4X_WB 1   // previous word x current partial word
#define FUS_W4X_SW 2   // skip-word: word before previous x current partial word
#define FUS_W4X_WS 4   // word-start after (previous word, introducing separator)
#define FUS_W4X_O4 8   // exact/hash order-4 byte context
#define FUS_W4X_O6 16  // hashed order-6 byte context
#define FUS_W4X_LC 32  // case-invariant lowercased order-4 byte context
#define FUS_W4X_TOK 64 // transformed-stream stem/token pair
#define FUS_W4X_STEM 128 // length-binned bounded prefix/stem of current word
#ifndef FUS_W4X_STEM_CHARS
#define FUS_W4X_STEM_CHARS 4
#endif
#define FUS_W4X_STEM2 256 // independent longer/shorter bounded-prefix stem bank
#ifndef FUS_W4X_STEM2_CHARS
#define FUS_W4X_STEM2_CHARS 8
#endif
#define FUS_W4X_O1 512 // exact order-1 indirect fallback
#ifndef FUS_W4X_L40
#define FUS_W4X_L40 FUS_W4X_STEM
#endif
#ifndef FUS_W4X_L44
#define FUS_W4X_L44 FUS_W4X_WS
#endif
#ifndef FUS_W4X_L45
#define FUS_W4X_L45 FUS_W4X_SW
#endif
#ifndef FUS_W4X_L46
#define FUS_W4X_L46 FUS_W4X_O1
#endif
#ifndef FUS_W4X_L47
#define FUS_W4X_L47 FUS_W4X_WB
#endif
#ifndef FUS_W4X_MUX
#define FUS_W4X_MUX 1  // reuse sleeping record inputs for indirect-bank evidence
#endif
#ifndef FUS_W4X_WS_LEN
#define FUS_W4X_WS_LEN 3  // word-start lane lives through the first three bytes of a word
#endif

class W4IndirectByteLane {
public:
    W4IndirectByteLane(int log2_entries, int sm_entries, int history_bytes)
        : mask_((1u << log2_entries) - 1u),
          table_(size_t(1) << log2_entries),
          sm_(sm_entries, 256),
          sm_mask_((uint32_t)sm_entries - 1u),
          history_bytes_(history_bytes) {}

    inline void prepare(uint64_t key, bool valid) noexcept {
        valid_ = valid;
        active_ = false;
        if (!valid_) return;
        idx_ = (uint32_t)key & mask_;
        hist_ = table_[idx_];
        if constexpr ((FUS_W4_BANK_MODE) != 0 && (FUS_W4_BANK_TAGBITS) > 0) {
            tag_ = (uint32_t)(((key >> 32) ^ (key >> 17) ^ (key >> 5)) & ((1u << FUS_W4_BANK_TAGBITS) - 1u));
            if (((hist_ >> HIST_NSHIFT) & 3u) != 0 &&
                ((hist_ >> HIST_TAGSHIFT) & ((1u << FUS_W4_BANK_TAGBITS) - 1u)) != tag_) {
                if constexpr ((FUS_W4_BANK_TAGSOFT) != 0) {
                    hist_ = (hist_ & 0x00ffffffu) | (1u << HIST_NSHIFT);
                } else {
                    hist_ = 0;
                }
            }
        }
    }

    inline int p12(int bit_idx, int c0) noexcept {
        if constexpr ((FUS_W4_BANK_MODE) != 0) {
            if (!valid_ || ((hist_ >> HIST_NSHIFT) & 3u) == 0) return 2048;
        } else {
            if (!valid_ || (hist_ & HIST_VALID) == 0) return 2048;
        }
        active_ = true;
        if constexpr (FUS_W4_BANK_MODE == 0) {
            const uint32_t last1 = hist_ & 255u;
            const uint32_t last2 = (hist_ >> 8) & 255u;
            const uint32_t last3 = (hist_ >> 16) & 255u;
            const uint32_t match = w4_prefix_match((uint8_t)last1, c0, bit_idx) ? 1u : 0u;
            // Keep c0, the crucial prefix-match bit, and the actual successor byte
            // history in one compact hashed bit-state context.  The exact low bits
            // are deliberately not dropped before hashing: when the prefix still
            // matches, they are precisely the not-yet-known suffix of last1.
            uint32_t key = (uint32_t)c0 |
                           (match << 8) |
                           (last1 << 9) |
                           ((last2 & 0xf0u) << 13) |
                           ((history_bytes_ >= 3 ? (last3 & 0xc0u) : 0u) << 17);
            return sm_.p((int)(hash32(key) & sm_mask_));
        } else {
            uint32_t nb = 0;
            uint32_t pc0 = 0, pc1 = 0, pc2 = 0;
            if constexpr ((FUS_W4_BANK_PCOUNTS) != 0) {
                pc0 = (hist_ >> 24) & 3u;
                pc1 = (hist_ >> 26) & 3u;
                pc2 = (hist_ >> 28) & 3u;
                nb = (pc0 != 0) + (pc1 != 0) + (pc2 != 0);
            } else {
                nb = (hist_ >> HIST_NSHIFT) & 3u;
            }
            if (nb == 0) return 2048;
            const uint32_t b0 = hist_ & 255u;
            const uint32_t b1 = (hist_ >> 8) & 255u;
            const uint32_t b2 = (hist_ >> 16) & 255u;
            const int bitpos = 7 - bit_idx;
            const uint32_t v0 = (b0 >> bitpos) & 1u;
            const uint32_t v1 = (b1 >> bitpos) & 1u;
            const uint32_t v2 = (b2 >> bitpos) & 1u;
            const uint32_t m0 = w4_prefix_match((uint8_t)b0, c0, bit_idx) ? 1u : 0u;
            const uint32_t m1 = (nb >= 2 && w4_prefix_match((uint8_t)b1, c0, bit_idx)) ? 1u : 0u;
            const uint32_t m2 = (nb >= 3 && w4_prefix_match((uint8_t)b2, c0, bit_idx)) ? 1u : 0u;
            const uint32_t matchmask = m0 | (m1 << 1) | (m2 << 2);
            const uint32_t votes = v0 | (v1 << 1) | (v2 << 2);
            const uint32_t nmatch = m0 + m1 + m2;
            const uint32_t chosen = (m0 != 0) ? 0u : ((m1 != 0) ? 1u : ((m2 != 0) ? 2u : 0u));
            const uint32_t chosenbyte = (chosen == 0) ? b0 : ((chosen == 1) ? b1 : b2);
            const uint32_t masked_votes = votes & matchmask;
            const uint32_t conflict = (matchmask != 0 && masked_votes != 0 && masked_votes != matchmask) ? 1u : 0u;
            uint32_t rep = 0;
            if constexpr ((FUS_W4_BANK_PCOUNTS) != 0) {
                rep = (pc0 == 0) ? 0u : (pc0 - 1u);
            } else {
                rep = (hist_ >> HIST_REPSHIFT) & 3u;
            }
            if constexpr (FUS_W4_BANK_MODE == 2) {
                // Compact transport representation: only the matching candidates,
                // their next-bit votes, repeat confidence, and the live prefix enter
                // the bit state.  Byte identity is intentionally discarded here.
                const uint32_t key = (uint32_t)c0 |
                                     (matchmask << 8) |
                                     (votes << 11) |
                                     (nmatch << 14) |
                                     (rep << 16) |
                                     (conflict << 18);
                return sm_.p((int)(hash32(key) & sm_mask_));
            } else if constexpr (FUS_W4_BANK_MODE == 3) {
                // Collision-free compact representation.  nmatch is deliberately
                // omitted because it is exactly popcount(matchmask); the resulting
                // 17-bit key can directly address a 128K-entry StateMap without a
                // compression-destroying hash collision layer.
                const uint32_t key = (uint32_t)c0 |
                                     (matchmask << 8) |
                                     (votes << 11) |
                                     (rep << 14) |
                                     (conflict << 16);
                return sm_.p((int)(key & sm_mask_));
            } else if constexpr (FUS_W4_BANK_MODE == 4) {
                // Canonical 16-bit multi-candidate key.  Votes belonging to candidates
                // whose prefix has already broken are zeroed out; candidate count and
                // vote conflict are both exact functions of matchmask/masked_votes,
                // so they cost no bits.  This directly addresses a 64K StateMap.
                const uint32_t key = (uint32_t)c0 |
                                     (matchmask << 8) |
                                     (masked_votes << 11) |
                                     (rep << 14);
                return sm_.p((int)(key & sm_mask_));
            } else {
                // Hybrid representation: keep the selected candidate byte (normally
                // the newest still-prefix-matching successor) together with the
                // multi-candidate match/vote summary.  When the newest candidate
                // breaks prefix, an older alternate immediately becomes selected.
                const uint32_t key = (uint32_t)c0 |
                                     (chosenbyte << 8) |
                                     (chosen << 16) |
                                     (nmatch << 18) |
                                     (rep << 20) |
                                     (conflict << 22) |
                                     (matchmask << 23) |
                                     ((votes & 3u) << 26);
                return sm_.p((int)(hash32(key) & sm_mask_));
            }
        }
    }

    inline void update_bit(int bit) noexcept {
        if (active_) sm_.update(bit);
    }

    inline void finish_byte(uint8_t b) noexcept {
        if (valid_) {
            if constexpr (FUS_W4_BANK_MODE == 0) {
                table_[idx_] = ((hist_ << 8) | (uint32_t)b | HIST_VALID);
            } else {
                uint32_t h = hist_;
                if constexpr ((FUS_W4_BANK_PCOUNTS) != 0) {
                    if ((h & HIST_VALID) == 0) {
                        h = (uint32_t)b | (1u << 24) | HIST_VALID;
                    } else {
                        const uint32_t ob0 = h & 255u;
                        const uint32_t ob1 = (h >> 8) & 255u;
                        const uint32_t ob2 = (h >> 16) & 255u;
                        uint32_t c0 = (h >> 24) & 3u;
                        uint32_t c1 = (h >> 26) & 3u;
                        uint32_t c2 = (h >> 28) & 3u;
                        uint32_t b0 = ob0, b1 = ob1, b2 = ob2;
                        uint32_t n0 = c0, n1 = c1, n2 = c2;
                        if (c0 != 0 && (uint32_t)b == ob0) {
                            n0 = std::min<uint32_t>(3, c0 + 1);
                        } else if (c1 != 0 && (uint32_t)b == ob1) {
                            b0 = ob1; b1 = ob0; b2 = ob2;
                            n0 = std::min<uint32_t>(3, c1 + 1); n1 = c0; n2 = c2;
                        } else if (c2 != 0 && (uint32_t)b == ob2) {
                            b0 = ob2; b1 = ob0; b2 = ob1;
                            n0 = std::min<uint32_t>(3, c2 + 1); n1 = c0; n2 = c1;
                        } else {
                            b0 = (uint32_t)b; b1 = ob0; b2 = ob1;
                            n0 = 1; n1 = c0; n2 = c1;
                        }
                        h = b0 | (b1 << 8) | (b2 << 16) |
                            (n0 << 24) | (n1 << 26) | (n2 << 28) | HIST_VALID;
                    }
                } else {
                    if ((h & HIST_VALID) == 0) {
                        h = (uint32_t)b | (1u << HIST_NSHIFT) | HIST_VALID;
                    } else {
                        const uint32_t ob0 = h & 255u;
                        const uint32_t ob1 = (h >> 8) & 255u;
                        const uint32_t ob2 = (h >> 16) & 255u;
                        uint32_t nb = (h >> HIST_NSHIFT) & 3u;
                        uint32_t rep = (h >> HIST_REPSHIFT) & 3u;
                        uint32_t b0 = ob0, b1 = ob1, b2 = ob2;
                        if ((uint32_t)b == ob0) {
                            rep = std::min<uint32_t>(3, rep + 1);
                        } else if (nb >= 2 && (uint32_t)b == ob1) {
                            b0 = (uint32_t)b;
                            b1 = ob0;
                            b2 = ob2;
                            rep = 1;
                        } else if (nb >= 3 && (uint32_t)b == ob2) {
                            b0 = (uint32_t)b;
                            b1 = ob0;
                            b2 = ob1;
                            rep = 1;
                        } else {
                            b0 = (uint32_t)b;
                            b1 = ob0;
                            b2 = (nb >= 2) ? ob1 : 0u;
                            nb = std::min<uint32_t>(3, nb + 1);
                            rep = 0;
                        }
                        h = b0 | (b1 << 8) | (b2 << 16) |
                            (rep << HIST_REPSHIFT) | (nb << HIST_NSHIFT) | HIST_VALID;
                    }
                }
                if constexpr ((FUS_W4_BANK_TAGBITS) > 0) {
                    constexpr uint32_t tmask = (1u << FUS_W4_BANK_TAGBITS) - 1u;
                    h &= ~(tmask << HIST_TAGSHIFT);
                    h |= (tag_ & tmask) << HIST_TAGSHIFT;
                }
                table_[idx_] = h;
            }
        }
        valid_ = false;
        active_ = false;
    }

private:
    static constexpr uint32_t HIST_VALID = 0x80000000u;
    static constexpr int HIST_REPSHIFT = 24;
    static constexpr int HIST_NSHIFT = 26;
    static constexpr int HIST_TAGSHIFT = 28;
    uint32_t mask_;
    ZeroBuf<uint32_t> table_;  // demand-zero pages: large sparse banks do not become resident merely by allocation
    StateMap sm_;
    uint32_t sm_mask_;
    int history_bytes_;
    uint32_t idx_ = 0;
    uint32_t hist_ = 0;
    uint32_t tag_ = 0;
    bool valid_ = false;
    bool active_ = false;
};

#ifndef FUS_W4_DELTA_MODE
#define FUS_W4_DELTA_MODE 1  // 0=horizontal-across-row linear delta, 1=vertical order-2 linear delta
#endif
#ifndef FUS_W4_REC2D_LOG
#define FUS_W4_REC2D_LOG 15
#endif
#ifndef FUS_W4_REC4
#define FUS_W4_REC4 1  // lane 40 is vertical order-2 record evidence (measured stronger than order-1 indirect)
#endif
#ifndef FUS_W4_REC4_SHARE
#define FUS_W4_REC4_SHARE 0  // experiment: use order-1 indirect in lane 40 while records sleep
#endif
#ifndef FUS_W4_L47_ORDER1
#define FUS_W4_L47_ORDER1 0  // experiment: lane 47 carries order-1 indirect instead of sparse/distance
#endif
#ifndef FUS_W4_REC_MINVOTE
#define FUS_W4_REC_MINVOTE 48
#endif
#ifndef FUS_W4_REC_MINMATCH
#define FUS_W4_REC_MINMATCH 28
#endif
#ifndef FUS_W4_REC_DOMINANCE
#define FUS_W4_REC_DOMINANCE 4
#endif
#ifndef FUS_W4_DIAG
#define FUS_W4_DIAG 0
#endif

class W4RecordModel {
public:
    explicit W4RecordModel(const uint8_t *buf)
        : buf_(buf),
          pair_(FUS_W4_RECORD ? 65536 : 1),
          rec2d_(FUS_W4_RECORD ? FUS_W4_REC2D_LOG : 2, 200),
          recv2_(FUS_W4_RECORD ? FUS_W4_REC2D_LOG : 2, 200),
          sm_above_(FUS_W4_RECORD ? 8192 : 256, 256),
          sm_delta_(FUS_W4_RECORD ? 8192 : 256, 256) {}

    void rebind_buf(const uint8_t *buf) noexcept { buf_ = buf; }
    void reset_transient() noexcept { rec2d_.reset_transient(); recv2_.reset_transient(); }

    inline void prepare(uint32_t pos, uint8_t c1) noexcept {
        rec_active_ = false;
        if (!FUS_W4_RECORD || !awake_ || rlen1_ < 2 || pos < (uint32_t)rlen1_) return;
        const uint32_t r = (uint32_t)rlen1_;
        above_ = buf_[pos - r];
        above_left_ = (pos > r) ? buf_[pos - r - 1] : 0;
        above2_ = (pos >= 2u * r) ? buf_[pos - 2u * r] : 0;
#if FUS_W4_DELTA_MODE == 1
        delta_ = (uint8_t)(2 * (int)above_ - (int)above2_);
#else
        delta_ = (uint8_t)((int)above_ - (int)above_left_ + (int)c1);
#endif
        phase_ = pos % r;
        confbin_ = (conf_ >= 192) ? 3 : (conf_ >= 96 ? 2 : (conf_ >= 32 ? 1 : 0));
        key2d_ = (uint32_t)above_ | ((uint32_t)c1 << 8) | ((uint32_t)confbin_ << 16) |
                 ((uint32_t)(phase_ & 63) << 18);
        rec_active_ = true;
    }

    inline bool stride_awake() const noexcept { return awake_; }
    inline bool active() const noexcept { return rec_active_; }
    inline int rlen() const noexcept { return rlen1_; }
    inline int confidence() const noexcept { return conf_; }

    inline int above_p12(int bit_idx, int c0) noexcept {
        if (!rec_active_) return 2048;
        return bit_predict(sm_above_, above_, bit_idx, c0);
    }

    inline int delta_p12(int bit_idx, int c0) noexcept {
        if (!rec_active_) return 2048;
        return bit_predict(sm_delta_, delta_, bit_idx, c0);
    }

    inline int rec2d_p12(int bit_idx, int nib_ctx, int c0) noexcept {
        if (!rec_active_) return 2048;
        if (bit_idx == 0) {
            rec2d_.set_nibble_context(key2d_);
        } else if (bit_idx == 4) {
            const uint64_t hn = (uint64_t)c0 * 0x9e3779b97f4a7c15ULL;
            rec2d_.set_nibble_context(key2d_ ^ hn);
        }
        return rec2d_.predict(nib_ctx);
    }

    inline int vertical_p12(int bit_idx, int nib_ctx, int c0) noexcept {
        if (!rec_active_) return 2048;
        const uint32_t key = (uint32_t)above_ | ((uint32_t)above2_ << 8) |
                             ((uint32_t)confbin_ << 16) | ((uint32_t)(phase_ & 63) << 18);
        if (bit_idx == 0) {
            recv2_.set_nibble_context(key);
        } else if (bit_idx == 4) {
            const uint64_t hn = (uint64_t)c0 * 0x9e3779b97f4a7c15ULL;
            recv2_.set_nibble_context(key ^ hn);
        }
        return recv2_.predict(nib_ctx);
    }

    inline void update_bit(int bit) noexcept {
        if (!rec_active_) return;
        sm_above_.update(bit);
        sm_delta_.update(bit);
        rec2d_.update(bit);
        if (FUS_W4_REC4) recv2_.update(bit);
    }

    inline void update_byte(uint32_t pos, uint8_t b) noexcept {
        if (!FUS_W4_RECORD) return;
        const uint32_t end = pos + 1;

        // Online causal vertical-agreement validation for the current leading
        // candidate.  This separate evidence prevents recurring text bigrams
        // from waking the record lanes merely because their spacing is stable.
        if (rlen1_ >= 2 && pos >= (uint32_t)rlen1_) {
            const int target = (buf_[pos] == buf_[pos - (uint32_t)rlen1_]) ? 256 : 0;
            match_est_ += (target - match_est_) / 64;
        }

        if (pos >= 1) {
            const uint32_t key = ((uint32_t)buf_[pos - 1] << 8) | b;
            PairRec &pr = pair_[key];
            if (pr.end != 0) {
                const uint32_t lag = end - pr.end;
                if (lag >= 2 && lag <= 2048) {
                    if (lag == pr.lag) pr.run = (uint8_t)std::min<int>(15, pr.run + 1);
                    else pr.run = 1;
                    pr.lag = (uint16_t)lag;
                    if (pr.run >= 2) {
                        const uint32_t w = 1u + (uint32_t)std::min<int>(3, pr.run - 2);
                        votes_[lag] = (uint16_t)std::min<uint32_t>(65535, votes_[lag] + w);
                    }
                } else {
                    pr.lag = 0;
                    pr.run = 0;
                }
            }
            pr.end = end;
        }

        if ((end & 255u) != 0) return;
        if ((end & 2047u) == 0) {
            for (uint16_t &v : votes_) v = (uint16_t)(v >> 1);
        }

        int best = 2;
        uint32_t vb = 0;
        for (int r = 2; r <= 2048; ++r) {
            const uint32_t v = votes_[r];
            if (v > vb) {
                best = r; vb = v;
            }
        }

        // Harmonic multiples/submultiples are corroborating evidence for one
        // physical record period, not independent competing periods.  Likewise,
        // a small hysteresis band prevents the vertical-validation target from
        // flickering between equivalent phases of the same periodic family.
        int candidate = best;
        if (rlen1_ >= 2 && (uint32_t)votes_[rlen1_] * 5u >= vb * 4u) candidate = rlen1_;
        int second = 0;
        uint32_t vs = 0;
        for (int r = 2; r <= 2048; ++r) {
            if (r == candidate || (r % candidate) == 0 || (candidate % r) == 0) continue;
            const uint32_t v = votes_[r];
            if (v > vs) { second = r; vs = v; }
        }
        if (candidate != rlen1_) {
            rlen1_ = candidate;
            stable_scans_ = 1;
            match_est_ = 24;
        } else {
            stable_scans_ = std::min(255, stable_scans_ + 1);
        }
        rlen2_ = second;
        const uint32_t vcandidate = votes_[candidate];
        const bool strong = vcandidate >= FUS_W4_REC_MINVOTE &&
                            vcandidate >= (uint32_t)FUS_W4_REC_DOMINANCE * std::max<uint32_t>(1, vs);
        const bool now_awake = strong && stable_scans_ >= 2 && match_est_ >= FUS_W4_REC_MINMATCH;
        if (FUS_W4_DIAG && now_awake != awake_) {
            std::fprintf(stderr, "W4REC %s pos=%u rlen=%d votes=%u second=%d:%u match=%d stable=%d\n",
                         now_awake ? "wake" : "sleep", end, candidate, vcandidate, second, vs,
                         match_est_, stable_scans_);
        }
        awake_ = now_awake;
        conf_ = now_awake ? std::min<uint32_t>(255, (vcandidate * (uint32_t)match_est_) >> 4) : 0;
    }

private:
    struct PairRec {
        uint32_t end = 0;
        uint16_t lag = 0;
        uint8_t run = 0;
        uint8_t reserved = 0;
    };

    inline int bit_predict(StateMap &sm, uint8_t expected, int bit_idx, int c0) noexcept {
        const int expbit = (expected >> (7 - bit_idx)) & 1;
        const int match = w4_prefix_match(expected, c0, bit_idx) ? 1 : 0;
        const int cx = bit_idx |
                       (expbit << 3) |
                       (match << 4) |
                       (confbin_ << 5) |
                       (((int)phase_ & 63) << 7);
        return sm.p(cx);
    }

    const uint8_t *buf_;
    std::vector<PairRec> pair_;
    std::array<uint16_t, 2049> votes_{};
    int rlen1_ = 0;
    int rlen2_ = 0;
    int stable_scans_ = 0;
    int match_est_ = 24;
    int conf_ = 0;
    bool awake_ = false;
    bool rec_active_ = false;
    uint8_t above_ = 0, above_left_ = 0, above2_ = 0, delta_ = 0;
    uint32_t phase_ = 0;
    int confbin_ = 0;
    uint32_t key2d_ = 0;
    NibbleHashModel rec2d_;
    NibbleHashModel recv2_;
    StateMap sm_above_;
    StateMap sm_delta_;
};

class W4Model {
public:
    explicit W4Model(const uint8_t *buf)
        : icm1_(FUS_W4_ICM ? 8 : 2, FUS_W4_FIXED_SM, 3),
          icm2_(FUS_W4_ICM ? FUS_W4_O2_LOG : 2, FUS_W4_FIXED_SM, 2),
          icm3_(FUS_W4_ICM ? FUS_W4_O3_LOG : 2, FUS_W4_FIXED_SM, 2),
          icmw_(FUS_W4_ICM ? FUS_W4_WORD_LOG : 2, FUS_W4_FIXED_SM, 2),
          spx_(FUS_W4_SPARSE ? 16 : 2, 16384, 2),
          xwb_((FUS_W4X_MASK & FUS_W4X_WB) ? FUS_W4X_WB_LOG : 2,
               (FUS_W4X_MASK & FUS_W4X_WB) ? FUS_W4_BANK_SM : 256, 3),
          xsw_((FUS_W4X_MASK & FUS_W4X_SW) ? FUS_W4X_SW_LOG : 2,
               (FUS_W4X_MASK & FUS_W4X_SW) ? FUS_W4_BANK_SM : 256, 3),
          xws_((FUS_W4X_MASK & FUS_W4X_WS) ? FUS_W4X_WS_LOG : 2,
               (FUS_W4X_MASK & FUS_W4X_WS) ? FUS_W4_BANK_SM : 256, 3),
          xo4_((FUS_W4X_MASK & FUS_W4X_O4) ? FUS_W4X_O4_LOG : 2,
               (FUS_W4X_MASK & FUS_W4X_O4) ? FUS_W4_BANK_SM : 256, 3),
          xo6_((FUS_W4X_MASK & FUS_W4X_O6) ? FUS_W4X_O6_LOG : 2,
               (FUS_W4X_MASK & FUS_W4X_O6) ? FUS_W4_BANK_SM : 256, 3),
          xlc_((FUS_W4X_MASK & FUS_W4X_LC) ? FUS_W4X_LC_LOG : 2,
               (FUS_W4X_MASK & FUS_W4X_LC) ? FUS_W4_BANK_SM : 256, 3),
          xtok_((FUS_W4X_MASK & FUS_W4X_TOK) ? FUS_W4X_TOK_LOG : 2,
                (FUS_W4X_MASK & FUS_W4X_TOK) ? FUS_W4_BANK_SM : 256, 3),
          xstem_((FUS_W4X_MASK & FUS_W4X_STEM) ? FUS_W4X_STEM_LOG : 2,
                 (FUS_W4X_MASK & FUS_W4X_STEM) ? FUS_W4_BANK_SM : 256, 3),
          xstem2_((FUS_W4X_MASK & FUS_W4X_STEM2) ? FUS_W4X_STEM2_LOG : 2,
                  (FUS_W4X_MASK & FUS_W4X_STEM2) ? FUS_W4_BANK_SM : 256, 3),
          rec_(buf) {}

    void rebind_buf(const uint8_t *buf) noexcept { rec_.rebind_buf(buf); }
    void reset_transient() noexcept { rec_.reset_transient(); }

    inline void prepare(uint32_t pos, uint8_t c1, uint8_t c2, uint8_t c3, uint8_t c4,
                        uint8_t c5 = 0, uint8_t c6 = 0,
                        uint32_t s1 = 0, uint32_t s2 = 0,
                        uint32_t t1 = 0, uint32_t t2 = 0,
                        uint32_t token_aux = 0,
                        bool tokens_active = false, bool domain_sleep = false) noexcept {
        domain_sleep_ = domain_sleep;
        tokens_active_ = tokens_active;
        const bool use_o1 = (FUS_W4_ICM != 0) && ((FUS_W4_ICM_MASK & 1) != 0) &&
                            (!(FUS_W4_REC4 && !FUS_W4_REC4_SHARE && !FUS_W4_L47_ORDER1) ||
                             ((FUS_W4X_MASK & FUS_W4X_O1) != 0));
        if (use_o1) icm1_.prepare(c1, pos >= 1);
        else icm1_.prepare(0, false);
        if ((FUS_W4_ICM != 0) && ((FUS_W4_ICM_MASK & 2) != 0)) icm2_.prepare((uint32_t)c1 | ((uint32_t)c2 << 8), pos >= 2);
        else icm2_.prepare(0, false);
        if ((FUS_W4_ICM != 0) && ((FUS_W4_ICM_MASK & 4) != 0)) {
            const uint32_t raw = (uint32_t)c1 | ((uint32_t)c2 << 8) | ((uint32_t)c3 << 16);
            icm3_.prepare(hash32(raw ^ 0x71c9f3a5u), pos >= 3);
        } else icm3_.prepare(0, false);
        if ((FUS_W4_ICM != 0) && ((FUS_W4_ICM_MASK & 8) != 0)) {
            bool valid = word_len_ >= 1;
            uint64_t boundary_key = 0;
            if constexpr ((FUS_W4_WORD_BOUNDARY) != 0) {
                if (!valid && !word_byte(c1)) {
                    valid = true;
                    boundary_key = (uint64_t)c1 * 0x9e3779b97f4a7c15ULL;
                }
            }
            const uint64_t key = hash64(word_hash_ ^ ((uint64_t)std::min<int>(word_len_, 15) << 56) ^
                                        boundary_key ^ 0x4d57aa31c9e31b85ULL);
            icmw_.prepare(key, valid);
        } else icmw_.prepare(0, false);

        if (FUS_W4_SPARSE) {
            const uint32_t dsw = std::min<uint32_t>(d_space_, d_nl_);
            const uint32_t db = dist_bucket(dsw);
            uint32_t raw = 0;
            bool valid = false;
#if FUS_W4_SPARSE_MODE == 0
            raw = (uint32_t)c1 | ((uint32_t)c3 << 8) | (db << 16);
            valid = pos >= 3;
#elif FUS_W4_SPARSE_MODE == 1
            raw = (uint32_t)c2 | ((uint32_t)c4 << 8) | (db << 16);
            valid = pos >= 4;
#elif FUS_W4_SPARSE_MODE == 2
            raw = (uint32_t)c1 | ((uint32_t)c4 << 8) | (db << 16);
            valid = pos >= 4;
#else
            raw = (uint32_t)c1 | ((uint32_t)c2 << 8) | ((uint32_t)c4 << 16) | (db << 24);
            valid = pos >= 4;
#endif
            spx_.prepare(hash32(raw ^ 0x9e3779b9u), valid);
        } else spx_.prepare(0, false);

        if constexpr ((FUS_W4X_MASK) != 0) {
            const bool xlive = !domain_sleep_ && pos >= (uint32_t)FUS_W4X_WARMUP;
            const bool after_sep = (xcur_len_ == 0 && !word_byte(c1));
            const bool wordish = (xcur_len_ != 0) || after_sep;
            const uint32_t cur_len_bin = std::min<uint32_t>(15, xcur_len_);
            const uint64_t cur_key = xcur_hash_ ^ ((uint64_t)cur_len_bin << 56);

            if constexpr ((FUS_W4X_MASK & FUS_W4X_WB) != 0) {
                const bool valid = xlive && xhave_prev_ && wordish;
                const uint64_t key = hash64(xprev_hash_ ^ (cur_key * 0x9e3779b97f4a7c15ULL) ^
                                            ((uint64_t)xprev_len_ << 48) ^ 0x51f15eeda5a5a5a5ULL);
                xwb_.prepare(key, valid);
            } else xwb_.prepare(0, false);

            if constexpr ((FUS_W4X_MASK & FUS_W4X_SW) != 0) {
                const bool valid = xlive && xhave_prev2_ && wordish;
                const uint64_t key = hash64(xprev2_hash_ ^ (cur_key * 0xbf58476d1ce4e5b9ULL) ^
                                            ((uint64_t)xprev2_len_ << 48) ^ 0x2f27b1a5e5a5a5a5ULL);
                xsw_.prepare(key, valid);
            } else xsw_.prepare(0, false);

            if constexpr ((FUS_W4X_MASK & FUS_W4X_WS) != 0) {
                const bool valid = xlive && xhave_prev_ &&
                                   (after_sep || (xcur_len_ > 0 && xcur_len_ < (uint32_t)FUS_W4X_WS_LEN));
                const uint64_t known = (xcur_len_ == 0) ? 0ull : (uint64_t)c1;
                const uint64_t key = hash64(xprev_hash_ ^ ((uint64_t)xsep_ << 48) ^
                                            ((uint64_t)std::min<uint32_t>(3, xcur_len_) << 56) ^
                                            (known * 0x9e3779b97f4a7c15ULL) ^ 0x77aa11dd335599bbULL);
                xws_.prepare(key, valid);
            } else xws_.prepare(0, false);

            if constexpr ((FUS_W4X_MASK & FUS_W4X_O4) != 0) {
                const uint32_t raw = (uint32_t)c1 | ((uint32_t)c2 << 8) |
                                     ((uint32_t)c3 << 16) | ((uint32_t)c4 << 24);
                xo4_.prepare(hash32(raw ^ 0x85ebca6bu), xlive && pos >= 4);
            } else xo4_.prepare(0, false);

            if constexpr ((FUS_W4X_MASK & FUS_W4X_O6) != 0) {
                const uint64_t raw = (uint64_t)c1 | ((uint64_t)c2 << 8) |
                                     ((uint64_t)c3 << 16) | ((uint64_t)c4 << 24) |
                                     ((uint64_t)c5 << 32) | ((uint64_t)c6 << 40);
                xo6_.prepare(hash64(raw ^ 0x27d4eb2f165667c5ULL), xlive && pos >= 6);
            } else xo6_.prepare(0, false);

            if constexpr ((FUS_W4X_MASK & FUS_W4X_LC) != 0) {
                const uint32_t raw = (uint32_t)lower_byte(c1) | ((uint32_t)lower_byte(c2) << 8) |
                                     ((uint32_t)lower_byte(c3) << 16) | ((uint32_t)lower_byte(c4) << 24);
                xlc_.prepare(hash32(raw ^ 0xc2b2ae35u), xlive && pos >= 4);
            } else xlc_.prepare(0, false);

            if constexpr ((FUS_W4X_MASK & FUS_W4X_TOK) != 0) {
                const uint64_t a = (s1 != 0) ? (uint64_t)s1 : (uint64_t)t1;
                const uint64_t bb = (s2 != 0) ? (uint64_t)s2 : (uint64_t)t2;
                const bool valid = xlive && tokens_active && (a != 0 || bb != 0);
                xtok_context_valid_ = valid;
                const uint64_t aux = (FUS_W4X_TOK_AUX != 0) ? (uint64_t)token_aux : 0ull;
                const uint64_t key = hash64(a ^ (bb * 0x9e3779b97f4a7c15ULL) ^
                                            (aux * 0xbf58476d1ce4e5b9ULL) ^ 0x7017a55aa55aa55aULL);
                xtok_.prepare(key, valid);
            } else xtok_.prepare(0, false);

            if constexpr ((FUS_W4X_MASK & FUS_W4X_STEM) != 0) {
                const bool valid = xlive && wordish;
                const uint64_t key = hash64(xstem_hash_ ^ ((uint64_t)cur_len_bin << 56) ^
                                            0x1f3b5c79d1e5aa55ULL);
                xstem_.prepare(key, valid);
            } else xstem_.prepare(0, false);

            if constexpr ((FUS_W4X_MASK & FUS_W4X_STEM2) != 0) {
                const bool valid = xlive && wordish;
                const uint64_t key = hash64(xstem2_hash_ ^ ((uint64_t)cur_len_bin << 56) ^
                                            0x5a1d3b7f91c5aa55ULL);
                xstem2_.prepare(key, valid);
            } else xstem2_.prepare(0, false);
        }

        rec_.prepare(pos, c1);
    }

    static constexpr bool primary_enabled() noexcept {
        return FUS_W4_ICM != 0 || FUS_W4_SPARSE != 0;
    }
    inline bool record_active() const noexcept { return rec_.active(); }
    inline bool record_awake() const noexcept { return rec_.stride_awake(); }
    inline int record_rlen() const noexcept { return rec_.rlen(); }
    inline int record_confidence() const noexcept { return rec_.confidence(); }

    template <int ID>
    inline int xpred(int bit_idx, int c0) noexcept {
        if constexpr (ID == FUS_W4X_WB) return xwb_.p12(bit_idx, c0);
        else if constexpr (ID == FUS_W4X_SW) return xsw_.p12(bit_idx, c0);
        else if constexpr (ID == FUS_W4X_WS) return xws_.p12(bit_idx, c0);
        else if constexpr (ID == FUS_W4X_O4) return xo4_.p12(bit_idx, c0);
        else if constexpr (ID == FUS_W4X_O6) return xo6_.p12(bit_idx, c0);
        else if constexpr (ID == FUS_W4X_LC) return xlc_.p12(bit_idx, c0);
        else if constexpr (ID == FUS_W4X_TOK) return xtok_.p12(bit_idx, c0);
        else if constexpr (ID == FUS_W4X_STEM) return xstem_.p12(bit_idx, c0);
        else if constexpr (ID == FUS_W4X_STEM2) return xstem2_.p12(bit_idx, c0);
        else if constexpr (ID == FUS_W4X_O1) return icm1_.p12(bit_idx, c0);
        else return 2048;
    }

    inline bool text_active() const noexcept {
        return text_n_ >= 64 && text_count_ * 4 >= text_n_ * 3;
    }

    inline void fill_inputs(int bit_idx, int nib_ctx, int c0, int16_t *out,
                            const std::array<int16_t, 4096> &stretch) noexcept {
        constexpr bool x40 = (FUS_W4X_MUX != 0) && ((FUS_W4X_MASK & FUS_W4X_L40) != 0);
        constexpr bool x44 = (FUS_W4X_MUX != 0) && ((FUS_W4X_MASK & FUS_W4X_L44) != 0);
        constexpr bool x45 = (FUS_W4X_MUX != 0) && ((FUS_W4X_MASK & FUS_W4X_L45) != 0);
        constexpr bool x46 = (FUS_W4X_MUX != 0) && ((FUS_W4X_MASK & FUS_W4X_L46) != 0);
        constexpr bool x47 = ((FUS_W4X_MASK & FUS_W4X_L47) != 0);
        int q = 2048;
        if constexpr (x40) {
            q = rec_.active() ? rec_.vertical_p12(bit_idx, nib_ctx, c0) : xpred<FUS_W4X_L40>(bit_idx, c0);
        } else {
            if (FUS_W4_REC4 && (!FUS_W4_REC4_SHARE || rec_.active())) q = rec_.vertical_p12(bit_idx, nib_ctx, c0);
            else q = icm1_.p12(bit_idx, c0);
        }
        out[0] = (q == 2048) ? 0 : stretch[q];
        q = icm2_.p12(bit_idx, c0);
        out[1] = (q == 2048) ? 0 : stretch[q];
        q = icm3_.p12(bit_idx, c0);
        out[2] = (q == 2048) ? 0 : stretch[q];
        q = icmw_.p12(bit_idx, c0);
        out[3] = (q == 2048) ? 0 : stretch[q];
        if constexpr (x44) q = rec_.active() ? rec_.above_p12(bit_idx, c0) : xpred<FUS_W4X_L44>(bit_idx, c0);
        else q = rec_.above_p12(bit_idx, c0);
        out[4] = (q == 2048) ? 0 : stretch[q];
        if constexpr (x45) q = rec_.active() ? rec_.rec2d_p12(bit_idx, nib_ctx, c0) : xpred<FUS_W4X_L45>(bit_idx, c0);
        else q = rec_.rec2d_p12(bit_idx, nib_ctx, c0);
        out[5] = (q == 2048) ? 0 : stretch[q];
        if constexpr ((FUS_W4X_MUX != 0) && ((FUS_W4X_MASK & FUS_W4X_TOK) != 0) &&
                      (((FUS_W4X_MASK & FUS_W4X_STEM2) != 0) || ((FUS_W4X_MASK & FUS_W4X_O1) != 0)) &&
                      FUS_W4X_L46 == FUS_W4X_TOK) {
            if (rec_.active()) q = rec_.delta_p12(bit_idx, c0);
            else if (xtok_context_valid_) q = xpred<FUS_W4X_TOK>(bit_idx, c0);
            else if constexpr ((FUS_W4X_MASK & FUS_W4X_O1) != 0) q = xpred<FUS_W4X_O1>(bit_idx, c0);
            else q = xpred<FUS_W4X_STEM2>(bit_idx, c0);
        } else if constexpr (x46) q = rec_.active() ? rec_.delta_p12(bit_idx, c0) : xpred<FUS_W4X_L46>(bit_idx, c0);
        else q = rec_.delta_p12(bit_idx, c0);
        out[6] = (q == 2048) ? 0 : stretch[q];
        if constexpr (x47) q = xpred<FUS_W4X_L47>(bit_idx, c0);
        else if (FUS_W4_L47_ORDER1) q = icm1_.p12(bit_idx, c0);
        else q = spx_.p12(bit_idx, c0);
        out[7] = (q == 2048) ? 0 : stretch[q];
        if (!(text_active() || tokens_active_) || domain_sleep_) {
            for (int i = 0; i < 8; ++i) out[i] = 0;
        }
    }

    inline void update_bit(int bit) noexcept {
        icm1_.update_bit(bit);
        icm2_.update_bit(bit);
        icm3_.update_bit(bit);
        icmw_.update_bit(bit);
        rec_.update_bit(bit);
        spx_.update_bit(bit);
        if constexpr ((FUS_W4X_MASK) != 0) {
            if (!domain_sleep_) {
                xwb_.update_bit(bit);
                xsw_.update_bit(bit);
                xws_.update_bit(bit);
                xo4_.update_bit(bit);
                xo6_.update_bit(bit);
                xlc_.update_bit(bit);
                xtok_.update_bit(bit);
                xstem_.update_bit(bit);
                xstem2_.update_bit(bit);
            }
        }
    }

    inline void finish_byte(uint32_t pos, uint8_t b) noexcept {
        icm1_.finish_byte(b);
        icm2_.finish_byte(b);
        icm3_.finish_byte(b);
        icmw_.finish_byte(b);
        spx_.finish_byte(b);
        rec_.update_byte(pos, b);

        // Preserve the exact Wave-4A rolling-current-word state used by lane 43.
        if (word_byte(b)) {
            if (word_len_ == 0) word_hash_ = 0xcbf29ce484222325ULL;
            uint8_t lc = (b >= 'A' && b <= 'Z') ? (uint8_t)(b + 32) : b;
            word_hash_ = word_hash_ * 257u + lc;
            word_len_ = std::min<uint32_t>(255, word_len_ + 1);
        } else {
            word_len_ = 0;
        }

        if constexpr ((FUS_W4X_MASK) != 0) {
            if (!domain_sleep_) {
                xwb_.finish_byte(b);
                xsw_.finish_byte(b);
                xws_.finish_byte(b);
                xo4_.finish_byte(b);
                xo6_.finish_byte(b);
                xlc_.finish_byte(b);
                xtok_.finish_byte(b);
                xstem_.finish_byte(b);
                xstem2_.finish_byte(b);

                if (word_byte(b)) {
                    if (xcur_len_ == 0) {
                        xcur_hash_ = 0xcbf29ce484222325ULL;
                        xstem_hash_ = 0xcbf29ce484222325ULL;
                        xstem2_hash_ = 0xcbf29ce484222325ULL;
                    }
                    const uint8_t lc = lower_byte(b);
                    xcur_hash_ = xcur_hash_ * 257u + lc;
                    if (xcur_len_ < (uint32_t)FUS_W4X_STEM_CHARS) xstem_hash_ = xstem_hash_ * 257u + lc;
                    if (xcur_len_ < (uint32_t)FUS_W4X_STEM2_CHARS) xstem2_hash_ = xstem2_hash_ * 257u + lc;
                    xcur_len_ = std::min<uint32_t>(255, xcur_len_ + 1);
                } else {
                    if (xcur_len_ != 0) {
                        xprev2_hash_ = xprev_hash_;
                        xprev2_len_ = xprev_len_;
                        xhave_prev2_ = xhave_prev_;
                        xprev_hash_ = xcur_hash_;
                        xprev_len_ = (uint8_t)std::min<uint32_t>(15, xcur_len_);
                        xhave_prev_ = true;
                        xcur_hash_ = 0xcbf29ce484222325ULL;
                        xstem_hash_ = 0xcbf29ce484222325ULL;
                        xstem2_hash_ = 0xcbf29ce484222325ULL;
                        xcur_len_ = 0;
                        xsep_ = b;
                    } else if (!xhave_prev_) {
                        xsep_ = b;
                    }
                }
            }
        }

        const bool was_text = printable_text_byte(text_ring_[text_ring_pos_]);
        const bool now_text = printable_text_byte(b);
        if (text_n_ < 128) ++text_n_;
        else if (was_text) --text_count_;
        text_ring_[text_ring_pos_] = b;
        text_ring_pos_ = (uint8_t)((text_ring_pos_ + 1) & 127);
        if (now_text) ++text_count_;

        advance_distance(d_nl_, b == '\n');
        advance_distance(d_space_, b == ' ');
        advance_distance(d_nul_, b == 0);
        advance_distance(d_lt_, b == '<');
        advance_distance(d_slash_, b == '/');
        advance_distance(d_colon_, b == ':');
        advance_distance(d_comma_, b == ',');
        advance_distance(d_dot_, b == '.');
    }

private:
    static inline bool word_byte(uint8_t c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_' || c >= 0x80;
    }
    static inline bool printable_text_byte(uint8_t c) noexcept {
        return (c >= 32 && c < 127) || c == 9 || c == 10 || c == 13;
    }
    static inline uint8_t lower_byte(uint8_t c) noexcept {
        return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
    }
    static inline uint32_t dist_bucket(uint32_t d) noexcept {
        if (d <= 3) return d;
        if (d <= 7) return 4;
        if (d <= 15) return 5;
        if (d <= 31) return 6;
        if (d <= 63) return 7;
        if (d <= 127) return 8;
        if (d <= 255) return 9;
        return 10;
    }
    static inline void advance_distance(uint16_t &d, bool hit) noexcept {
        d = hit ? 0 : (uint16_t)std::min<int>(1023, d + 1);
    }

    W4IndirectByteLane icm1_, icm2_, icm3_, icmw_, spx_;
    W4IndirectByteLane xwb_, xsw_, xws_, xo4_, xo6_, xlc_, xtok_, xstem_, xstem2_;
    W4RecordModel rec_;
    uint64_t word_hash_ = 0xcbf29ce484222325ULL;
    uint32_t word_len_ = 0;
    uint64_t xcur_hash_ = 0xcbf29ce484222325ULL;
    uint64_t xstem_hash_ = 0xcbf29ce484222325ULL;
    uint64_t xstem2_hash_ = 0xcbf29ce484222325ULL;
    uint64_t xprev_hash_ = 0, xprev2_hash_ = 0;
    uint32_t xcur_len_ = 0;
    uint8_t xprev_len_ = 0, xprev2_len_ = 0;
    uint8_t xsep_ = 0;
    bool xhave_prev_ = false, xhave_prev2_ = false;
    bool xtok_context_valid_ = false;
    bool domain_sleep_ = false;
    bool tokens_active_ = false;
    std::array<uint8_t, 128> text_ring_{};
    uint8_t text_ring_pos_ = 0;
    uint16_t text_n_ = 0;
    uint16_t text_count_ = 0;
    uint16_t d_nl_ = 1023, d_space_ = 1023, d_nul_ = 1023, d_lt_ = 1023;
    uint16_t d_slash_ = 1023, d_colon_ = 1023, d_comma_ = 1023, d_dot_ = 1023;
};

// ---------------------------------------------------------------------------
// Auto-sleeping little-endian u16 sample residual experts and XRAY2D raster
// geometry lanes.  This is a deterministic integer port of the proven Rust v15
// domain mechanism.  The stride/phase detector uses only already revealed bytes;
// while asleep the mixer is invoked with exactly the original base-text input
// width, so sleeping costs no mixer multiplications and cannot perturb text.
// ---------------------------------------------------------------------------
static constexpr int U16_RING_BITS = 4;
static constexpr int U16_RING = 1 << U16_RING_BITS;
static constexpr int U16_RES_RADIUS = 512;
static constexpr int U16_RES_BINS = 1025; // exact signed residuals -512..=511
static constexpr int U16_LOW_BINS = 256;
static constexpr int U16_LOW_HCLASS = 40;
static constexpr int U16_LOW_QD = 16;
static constexpr int U16_LOW_CONTEXTS = U16_LOW_QD * U16_LOW_HCLASS;
static constexpr int U16_HIGH_CONTEXTS = U16_LOW_QD;
static constexpr uint32_t U16_SCALE_TOTAL = 4096;
static constexpr int U16_RESIDUAL_SCALE = FUS_U16_RESIDUAL_SCALE;

static constexpr uint8_t XRAY2D_GAP_LOW_ACT = 1;
static constexpr uint8_t XRAY2D_GAP_HIGH_ACT = 2;
static constexpr uint8_t XRAY2D_GAP_LOW_FOLD365 = 4;
static constexpr uint8_t XRAY2D_GAP_HIGH_FOLD365 = 8;
static constexpr uint8_t XRAY2D_CANONICAL_MASK =
    XRAY2D_GAP_LOW_ACT | XRAY2D_GAP_HIGH_ACT | XRAY2D_GAP_LOW_FOLD365 | XRAY2D_GAP_HIGH_FOLD365;
static constexpr uint8_t XRAY2D_OFF = 0;

static constexpr int RASTER_WMAX = 4096;
static constexpr int RASTER_SAMPLE_RING = 8192;
static constexpr int RASTER_COARSE_WIDTHS = 241; // 256 + 16*k, k=0..=240
#ifndef FUS_RASTER_COARSE_SAMPLES
#define FUS_RASTER_COARSE_SAMPLES 5120
#endif
#ifndef FUS_RASTER_REFINE_SAMPLES
#define FUS_RASTER_REFINE_SAMPLES 1024
#endif
static constexpr int RASTER_COARSE_SAMPLES = FUS_RASTER_COARSE_SAMPLES;
static constexpr int RASTER_REFINE_SAMPLES = FUS_RASTER_REFINE_SAMPLES;
static constexpr int RASTER_MAX_CANDIDATES = 66;
#ifndef FUS_RASTER_PHASE_ROWS
#define FUS_RASTER_PHASE_ROWS 5
#endif
static constexpr int RASTER_PHASE_ROWS = FUS_RASTER_PHASE_ROWS;
static constexpr int RASTER_PHASE_RING = RASTER_PHASE_ROWS * RASTER_WMAX;
static constexpr int RASTER_ACTIVITY = 13;
static constexpr int RASTER_FOLD_CONTEXTS = 365;
#ifndef FUS_ASR_ACTHIST
#define FUS_ASR_ACTHIST 0
#endif
static constexpr int RASTER_LOCAL_ACTIVITY = 8;
static constexpr int RASTER_ACTHIST_MULT = (FUS_ASR_ACTHIST != 0) ? RASTER_LOCAL_ACTIVITY : 1;
static constexpr int RASTER_LOW_ACT_CONTEXTS = RASTER_ACTIVITY * U16_LOW_HCLASS * RASTER_ACTHIST_MULT;
static constexpr int RASTER_HIGH_ACT_CONTEXTS = RASTER_ACTIVITY * RASTER_ACTHIST_MULT;

#ifndef FUS_ASR_BIAS
#define FUS_ASR_BIAS 0
#endif
#ifndef FUS_ASR_BIAS_MODE
#define FUS_ASR_BIAS_MODE 1
#endif
#ifndef FUS_ASR_BIAS_GLOBAL_SHRINK
#define FUS_ASR_BIAS_GLOBAL_SHRINK 8
#endif
#ifndef FUS_ASR_BIAS_COL_SHRINK
#define FUS_ASR_BIAS_COL_SHRINK 16
#endif
#ifndef FUS_ASR_BIAS_HALFLIFE
#define FUS_ASR_BIAS_HALFLIFE 64
#endif

static constexpr int RASTER_BIAS_ACT_CONTEXTS = 4;

static inline int u16_activity_class(int qa) noexcept {
    return (qa < 5) ? 0 : (qa < 8) ? 1 : (qa < 11) ? 2 : 3;
}

// Small deterministic integer running mean used for JPEG-LS-style causal bias
// cancellation.  Counts are halved at a fixed horizon, giving local adaptation
// without floating point or any encode/decode divergence.
struct RasterBiasMean {
    int32_t sum = 0;
    uint16_t count = 0;

    inline int value(int shrink) const noexcept {
        if (count == 0) return 0;
        int den = (int)count + shrink;
        int adjust = (sum >= 0) ? (den >> 1) : -(den >> 1);
        return (sum + adjust) / den;
    }

    inline void update(int err) noexcept {
        sum += err;
        ++count;
        if (count >= FUS_ASR_BIAS_HALFLIFE) {
            sum /= 2;
            count = (uint16_t)((count + 1) >> 1);
        }
    }
};

struct RasterJlsBias {
    int32_t b = 0;
    int32_t n = 1;
    int16_t c = 0;

    inline void update(int err) noexcept {
        b += err;
        if (b <= -n) {
            b += n;
            if (c > -128) --c;
        } else if (b > 0) {
            b -= n;
            if (c < 127) ++c;
        }
        ++n;
        if (n >= FUS_ASR_BIAS_HALFLIFE) {
            b >>= 1;
            n >>= 1;
            if (n == 0) n = 1;
        }
    }
};

#ifndef FUS_ASR_SCALE
#define FUS_ASR_SCALE 0
#endif
#ifndef FUS_ASR_EG_PERMILLE
#define FUS_ASR_EG_PERMILLE 500
#endif

static constexpr int ASR_SCALES = 8;
static constexpr int ASR_QBITS = 12;
static constexpr int ASR_Q = 1 << ASR_QBITS;
static constexpr int ASR_HIGH_QBITS = 20;
static constexpr uint32_t ASR_HIGH_Q = 1u << ASR_HIGH_QBITS;
static constexpr int ASR_MAX_ABS = 4096;
static constexpr int ASR_CONTEXTS = 256;
static constexpr int ASR_BP_CONTEXTS = 1920;
#ifndef FUS_ASR_BP_HORIZON
#define FUS_ASR_BP_HORIZON 128
#endif
#ifndef FUS_ASR_BP_RES
#define FUS_ASR_BP_RES 0
#endif
#ifndef FUS_ASR_BP_ACTUAL
#define FUS_ASR_BP_ACTUAL 0
#endif
static constexpr int ASR_BP_HORIZON = FUS_ASR_BP_HORIZON;
static constexpr int ASR_TAIL_INIT = 128;

struct AsrScaleTables {
    std::array<std::array<uint32_t, 256>, ASR_SCALES> low{};
    std::array<std::array<uint32_t, ASR_MAX_ABS>, ASR_SCALES> high{};
    std::array<std::array<uint16_t, ASR_MAX_ABS>, ASR_SCALES> factor{};

    AsrScaleTables() {
        for (int m = 0; m < ASR_SCALES; ++m) {
            double mean = (double)(1u << m);
            double q = mean / (mean + 1.0);
            double norm = (1.0 - q) / (1.0 + q);
            double raw[256];
            double sum = 0.0;
            double q256 = std::pow(q, 256.0);
            for (int d = 0; d < 256; ++d) {
                raw[d] = norm * (std::pow(q, d) + std::pow(q, 256 - d)) / (1.0 - q256);
                sum += raw[d];
            }
            for (int d = 0; d < 256; ++d) {
                uint32_t v = (uint32_t)std::lrint((raw[d] / sum) * ASR_HIGH_Q);
                low[m][d] = std::max<uint32_t>(v, 1);
            }
            double eta = (double)FUS_ASR_EG_PERMILLE / 1000.0;
            for (int a = 0; a < ASR_MAX_ABS; ++a) {
                double pm = norm * std::pow(q, a);
                uint32_t hv = (uint32_t)std::lrint(pm * ASR_HIGH_Q);
                high[m][a] = std::max<uint32_t>(hv, 1);
                uint32_t fv = (uint32_t)std::lrint(std::pow(pm, eta) * ASR_Q);
                factor[m][a] = (uint16_t)std::min<uint32_t>(std::max<uint32_t>(fv, 1), ASR_Q);
            }
        }
    }
};

static inline const AsrScaleTables &asr_scale_tables() {
    static const AsrScaleTables tables;
    return tables;
}

struct AsrScaleContext {
    std::array<uint16_t, ASR_SCALES> w{};
    uint16_t tail = ASR_TAIL_INIT;

    AsrScaleContext() {
        static constexpr uint16_t prior[ASR_SCALES] = {64, 128, 384, 1024, 1536, 768, 192, 64};
        uint32_t sum = 0;
        for (int i = 0; i < ASR_SCALES; ++i) sum += prior[i];
        uint32_t target = ASR_Q - tail;
        uint32_t acc = 0;
        for (int i = 0; i < ASR_SCALES; ++i) {
            w[i] = (uint16_t)((prior[i] * target + sum / 2) / sum);
            acc += w[i];
        }
        while (acc < target) { ++w[4]; ++acc; }
        while (acc > target) { --w[4]; --acc; }
    }
};

#ifndef FUS_ASR_DIRECT_TAIL
#define FUS_ASR_DIRECT_TAIL 0
#endif
#ifndef FUS_ASR_DIRECT_REPLACE
#define FUS_ASR_DIRECT_REPLACE 0
#endif
#ifndef FUS_ASR_GAUSS
#define FUS_ASR_GAUSS 1
#endif
#ifndef FUS_ASR_SHAPE
#define FUS_ASR_SHAPE 1
#endif
#ifndef FUS_ASR_CONST_BIAS
#define FUS_ASR_CONST_BIAS -1
#endif
#ifndef FUS_ASR_DITHER_BIAS
#define FUS_ASR_DITHER_BIAS 0
#endif
#ifndef FUS_ASR_GAUSS_SIGMA_PERMILLE
#define FUS_ASR_GAUSS_SIGMA_PERMILLE 1400
#endif
static constexpr int ASR_DIRECT_SCALES = 33;

struct AsrDirectTables {
    std::array<std::array<uint32_t, 256>, ASR_DIRECT_SCALES> low{};
    std::array<std::array<uint32_t, ASR_MAX_ABS>, ASR_DIRECT_SCALES> high{};
    std::array<uint16_t, 1024> log2_q8{};

    AsrDirectTables() {
        for (int i = 0; i < 1024; ++i) {
            log2_q8[i] = (uint16_t)std::lrint(256.0 * std::log2((double)std::max(i, 1)));
        }
        for (int m = 0; m < ASR_DIRECT_SCALES; ++m) {
            double mean = std::exp2((double)m / 4.0);
            double q = mean / (mean + 1.0);
            double norm = (1.0 - q) / (1.0 + q);
            double sigma = mean * ((double)FUS_ASR_GAUSS_SIGMA_PERMILLE / 1000.0);
            double raw[256];
            double sum = 0.0;
            double q256 = std::pow(q, 256.0);
            (void)norm;
            (void)q256;
            for (int d = 0; d < 256; ++d) {
#if FUS_ASR_GAUSS
                double v = 0.0;
                for (int k = -16; k <= 16; ++k) {
                    double r = 256.0 * k + d;
                    v += std::exp(-(r * r) / (2.0 * sigma * sigma));
                }
                raw[d] = v;
#else
                raw[d] = norm * (std::pow(q, d) + std::pow(q, 256 - d)) / (1.0 - q256);
#endif
                sum += raw[d];
            }
            for (int d = 0; d < 256; ++d) {
                uint32_t v = (uint32_t)std::lrint((raw[d] / sum) * ASR_HIGH_Q);
                low[m][d] = std::max<uint32_t>(v, 1);
            }
            for (int a = 0; a < ASR_MAX_ABS; ++a) {
#if FUS_ASR_GAUSS
                double pm = std::exp(-((double)a * a) / (2.0 * sigma * sigma));
#else
                double pm = norm * std::pow(q, a);
#endif
                uint32_t hv = (uint32_t)std::lrint(pm * ASR_HIGH_Q);
                high[m][a] = std::max<uint32_t>(hv, 1);
            }
        }
    }
};

static inline const AsrDirectTables &asr_direct_tables() {
    static const AsrDirectTables tables;
    return tables;
}

static inline int u16_quantized_delta(int delta) noexcept {
    uint32_t ad = (uint32_t)std::abs(delta);
    int mag;
    if (ad == 0) mag = 0;
    else if (ad == 1) mag = 1;
    else if (ad < 4) mag = 2;
    else if (ad < 8) mag = 3;
    else if (ad < 16) mag = 4;
    else if (ad < 32) mag = 5;
    else if (ad < 64) mag = 6;
    else mag = 7;
    return ((delta < 0) ? 8 : 0) | mag;
}

static inline int u16_high_class(int h) noexcept {
    int v;
    if (h < 32) v = std::max(h, 0);
    else v = 32 + std::min((h - 32) >> 3, 7);
    return std::min(v, U16_LOW_HCLASS - 1);
}

static inline int u16_quantized_gradient(int g) noexcept {
    int a = std::abs(g);
    int mag;
    if (a == 0) mag = 0;
    else if (a <= 2) mag = 1;
    else if (a <= 6) mag = 2;
    else if (a <= 20) mag = 3;
    else mag = 4;
    return (g < 0) ? -mag : mag;
}

// Exact dense-rank sign fold for the three 9-valued quantized gradients.
static inline std::pair<int, bool> u16_folded_gradient_context(int q1, int q2, int q3) noexcept {
    int u1 = q1 + 4;
    int u2 = q2 + 4;
    int u3 = q3 + 4;
    int raw = u1 + 9 * u2 + 81 * u3;
    return {std::min(raw, 728 - raw), raw > 364};
}

static inline int u16_residual_bin(int r) noexcept {
    return (r >= -U16_RES_RADIUS && r < U16_RES_RADIUS) ? (r + U16_RES_RADIUS) : -1;
}

// paq ResidualMap-style evidence pair for two next-bit masses.  This uses the
// same integer division/Laplace scaling as the Rust implementation and the
// same 4096-entry stretch table already used by this codec's mixer inputs.
static inline std::pair<int16_t, int16_t> u16_evidence_pair(
    uint64_t n0, uint64_t n1, const std::array<int16_t, 4096> &stretch) noexcept {
    uint64_t raw_sum = n0 + n1;
    unsigned bits = raw_sum ? (64u - (unsigned)__builtin_clzll(raw_sum)) : 0u;
    unsigned shift = (bits > 10) ? (bits - 10) : 0;
    uint64_t sum_small = raw_sum >> shift;
    uint64_t n1s = (n1 >> shift) + 1;
    uint64_t dt = (1ull << 30) / (sum_small + 2);
    uint64_t p1 = ((n1s << 12) * dt) >> 30;
    int p1c = (int)std::min<uint64_t>(p1, 4095);
    int stretched = stretch[p1c];
    int a = (stretched * U16_RESIDUAL_SCALE) >> 8;
    int b = ((p1c - 2048) * U16_RESIDUAL_SCALE) >> 9;
    return {(int16_t)a, (int16_t)b};
}

// Extract MSB-first bit-tree window masses from a complete byte-value CDF.
static inline std::pair<uint64_t, uint64_t> u16_bit_window_masses(
    const std::array<uint32_t, 257> &cum, int bitpos, uint8_t partial) noexcept {
    int range = 1 << (7 - bitpos);
    int base = (bitpos == 0) ? 0 : (((int)partial << (8 - bitpos)) & 0xff);
    uint64_t n0 = (uint64_t)(cum[base + range] - cum[base]);
    uint64_t n1 = (uint64_t)(cum[base + 2 * range] - cum[base + range]);
    return {n0, n1};
}

enum class U16ByteRole { Low, High };

struct U16PredictorState {
    int prediction = 0;
    int low_context = 0;
    int high_context = 0;
    std::array<uint32_t, 257> low_cum{};
    std::array<uint32_t, 257> high_cum{};
};

struct U16ResidualPredictor {
    std::vector<uint16_t> low_counts;
    std::vector<uint32_t> low_totals;
    std::vector<uint16_t> high_counts;
    std::vector<uint32_t> high_totals;

    void ensure_init() {
        if (low_counts.empty()) {
            low_counts.assign(U16_LOW_CONTEXTS * U16_LOW_BINS, 0);
            low_totals.assign(U16_LOW_CONTEXTS, 0);
            high_counts.assign(U16_HIGH_CONTEXTS * U16_RES_BINS, 0);
            high_totals.assign(U16_HIGH_CONTEXTS, 0);
        }
    }

    inline const uint16_t *low_row(int context) const noexcept {
        return low_counts.data() + (size_t)context * U16_LOW_BINS;
    }

    inline const uint16_t *high_row(int context) const noexcept {
        return high_counts.data() + (size_t)context * U16_RES_BINS;
    }

    void update(int low_context, int high_context, int prediction, uint16_t actual) {
        int actual_i = (int)actual;
        int low_res = (actual_i - prediction) & 255;
        size_t lbase = (size_t)low_context * U16_LOW_BINS;
        ++low_counts[lbase + low_res];
        ++low_totals[low_context];
        if (low_totals[low_context] >= U16_SCALE_TOTAL) {
            for (size_t i = lbase; i < lbase + U16_LOW_BINS; ++i) low_counts[i] >>= 1;
            low_totals[low_context] >>= 1;
        }

        int r = actual_i - prediction;
        int bin = u16_residual_bin(r);
        size_t hbase = (size_t)high_context * U16_RES_BINS;
        if (bin >= 0) ++high_counts[hbase + bin];
        ++high_totals[high_context];
        if (high_totals[high_context] >= U16_SCALE_TOTAL) {
            for (size_t i = hbase; i < hbase + U16_RES_BINS; ++i) high_counts[i] >>= 1;
            high_totals[high_context] >>= 1;
        }
    }
};

struct RasterPrepState {
    bool active = false;
    U16ByteRole role = U16ByteRole::Low;
    int prediction = 0;
    int base_prediction = 0;
    int bias = 0;
    int col = 0;
    int row = 0;
    int activity_class = 0;
    int local_activity_bin = 0;
    int scale_context = 0;
    int low_act_context = 0;
    int high_act_context = 0;
    int low_fold_context = 0;
    int high_fold_context = 0;
    bool fold_signflip = false;
    std::array<uint32_t, 257> low_act_cum{};
    std::array<uint32_t, 257> high_act_cum{};
    std::array<uint32_t, 257> low_fold_cum{};
    std::array<uint32_t, 257> high_fold_cum{};
    std::array<uint32_t, 257> asr_low_cum{};
    std::array<uint32_t, 257> asr_high_cum{};
    std::array<uint32_t, 257> direct_low_cum{};
    std::array<uint32_t, 257> direct_high_cum{};
    std::array<uint32_t, 257> shape_low_cum{};
    std::array<uint32_t, 257> shape_high_cum{};
    int direct_scale = 0;
};

static inline std::pair<int16_t, int16_t> raster_pair_from_cum(
    bool active, const std::array<uint32_t, 257> &cum, int bitpos, uint8_t partial,
    const std::array<int16_t, 4096> &stretch) noexcept {
    if (!active) return {0, 0};
    auto masses = u16_bit_window_masses(cum, bitpos, partial);
    return u16_evidence_pair(masses.first, masses.second, stretch);
}

static inline double asr_bit_cost_from_cum(const std::array<uint32_t, 257> &cum,
                                                  int bitpos, uint8_t partial, int bit) noexcept {
    auto masses = u16_bit_window_masses(cum, bitpos, partial);
    double n0 = (double)masses.first + 0.25;
    double n1 = (double)masses.second + 0.25;
    double p = bit ? (n1 / (n0 + n1)) : (n0 / (n0 + n1));
    return -std::log2(std::max(p, 1e-12));
}

struct RasterTables {
    std::vector<uint16_t> low_act_counts;
    std::vector<uint32_t> low_act_totals;
    std::vector<uint16_t> high_act_counts;
    std::vector<uint32_t> high_act_totals;
    std::vector<uint16_t> low_fold_counts;
    std::vector<uint32_t> low_fold_totals;
    std::vector<uint16_t> high_fold_counts;
    std::vector<uint32_t> high_fold_totals;

    explicit RasterTables(uint8_t mask) {
        if (mask & XRAY2D_GAP_LOW_ACT) {
            low_act_counts.assign(RASTER_LOW_ACT_CONTEXTS * U16_LOW_BINS, 0);
            low_act_totals.assign(RASTER_LOW_ACT_CONTEXTS, 0);
        }
        if (mask & XRAY2D_GAP_HIGH_ACT) {
            high_act_counts.assign(RASTER_HIGH_ACT_CONTEXTS * U16_RES_BINS, 0);
            high_act_totals.assign(RASTER_HIGH_ACT_CONTEXTS, 0);
        }
        if (mask & XRAY2D_GAP_LOW_FOLD365) {
            low_fold_counts.assign(RASTER_FOLD_CONTEXTS * U16_LOW_BINS, 0);
            low_fold_totals.assign(RASTER_FOLD_CONTEXTS, 0);
        }
        if (mask & XRAY2D_GAP_HIGH_FOLD365) {
            high_fold_counts.assign(RASTER_FOLD_CONTEXTS * U16_RES_BINS, 0);
            high_fold_totals.assign(RASTER_FOLD_CONTEXTS, 0);
        }
    }

    static inline void insert(std::vector<uint16_t> &counts, std::vector<uint32_t> &totals,
                              int context, int bins, int bin) {
        size_t base = (size_t)context * (size_t)bins;
        ++counts[base + bin];
        ++totals[context];
        if (totals[context] >= U16_SCALE_TOTAL) {
            for (size_t i = base; i < base + (size_t)bins; ++i) counts[i] >>= 1;
            totals[context] >>= 1;
        }
    }

    void update(const RasterPrepState &prep, uint16_t actual) {
        int actual_i = (int)actual;
        int low_res = (actual_i - prep.prediction) & 255;
        if (!low_act_counts.empty()) {
            insert(low_act_counts, low_act_totals, prep.low_act_context, U16_LOW_BINS, low_res);
        }
        if (!low_fold_counts.empty()) {
            insert(low_fold_counts, low_fold_totals, prep.low_fold_context, U16_LOW_BINS, low_res);
        }

        int r = actual_i - prep.prediction;
        if (!high_act_counts.empty()) {
            ++high_act_totals[prep.high_act_context];
            int bin = u16_residual_bin(r);
            if (bin >= 0) {
                size_t base = (size_t)prep.high_act_context * U16_RES_BINS;
                ++high_act_counts[base + bin];
            }
            int context = prep.high_act_context;
            if (high_act_totals[context] >= U16_SCALE_TOTAL) {
                size_t base = (size_t)context * U16_RES_BINS;
                for (size_t i = base; i < base + U16_RES_BINS; ++i) high_act_counts[i] >>= 1;
                high_act_totals[context] >>= 1;
            }
        }
        if (!high_fold_counts.empty()) {
            int rf = prep.fold_signflip ? -r : r;
            ++high_fold_totals[prep.high_fold_context];
            int bin = u16_residual_bin(rf);
            if (bin >= 0) {
                size_t base = (size_t)prep.high_fold_context * U16_RES_BINS;
                ++high_fold_counts[base + bin];
            }
            int context = prep.high_fold_context;
            if (high_fold_totals[context] >= U16_SCALE_TOTAL) {
                size_t base = (size_t)context * U16_RES_BINS;
                for (size_t i = base; i < base + U16_RES_BINS; ++i) high_fold_counts[i] >>= 1;
                high_fold_totals[context] >>= 1;
            }
        }
    }
};

// Causal raster-width/row-phase detector plus CALIC-style GAP residuals.
class Raster2D {
public:
    explicit Raster2D(uint8_t mask)
        : mask_(mask),
          sample_ring_(RASTER_SAMPLE_RING, 0),
          hdiff_ring_(RASTER_PHASE_RING, 0),
          residual_ring_(RASTER_SAMPLE_RING, 16),
          residual_low_ring_(RASTER_SAMPLE_RING, 0),
          tables_(mask) {}

    static constexpr int coarse_end() noexcept { return RASTER_WMAX + RASTER_COARSE_SAMPLES; }
    static constexpr int refine_end() noexcept { return coarse_end() + RASTER_REFINE_SAMPLES; }

    void complete_sample(uint16_t actual) {
        if (prep_.active) {
            tables_.update(prep_, actual);
            update_bias(prep_, actual);
            update_scale(prep_, actual);
            update_shape(prep_, actual);
        }

        int n = samples_;
        if (!coarse_done_ && !rejected_ && n >= RASTER_WMAX && n < coarse_end() &&
            ((n - RASTER_WMAX) & 3) == 0) {
            for (int k = 0; k < RASTER_COARSE_WIDTHS; ++k) {
                int w = 256 + 16 * k;
                uint64_t d = (uint64_t)std::min(std::abs((int)actual - sample_back(n, w)), 255);
                coarse_acc_[k] += d;
                ++coarse_cnt_[k];
            }
        }
        if (refine_active_ && !rejected_ && n >= coarse_end() && n < refine_end()) {
            for (int i = 0; i < refine_len_; ++i) {
                int w = refine_widths_[i];
                uint64_t d = (uint64_t)std::min(std::abs((int)actual - sample_back(n, w)), 255);
                refine_acc_[i] += d;
                ++refine_cnt_[i];
            }
        }

        int ares = 16;
        if (prep_.active) ares = std::min(std::abs((int)actual - prep_.prediction), 1023);
        else if (n != 0) ares = std::min(std::abs((int)actual - sample_back(n, 1)), 1023);
        residual_ring_[n & (RASTER_SAMPLE_RING - 1)] = (uint16_t)ares;
        int signed_res = prep_.active ? ((int)actual - prep_.prediction) : ((int)actual - sample_back(n, 1));
        residual_low_ring_[n & (RASTER_SAMPLE_RING - 1)] = (uint8_t)signed_res;

        uint16_t hdiff = 0;
        if (n != 0) {
            int prev = sample_ring_[(n - 1) & (RASTER_SAMPLE_RING - 1)];
            hdiff = (uint16_t)std::abs((int)actual - prev);
        }
        hdiff_ring_[n & (RASTER_PHASE_RING - 1)] = hdiff;
        sample_ring_[n & (RASTER_SAMPLE_RING - 1)] = actual;
        ++samples_;

        if (!coarse_done_ && !rejected_ && samples_ == coarse_end()) evaluate_coarse();
        if (refine_active_ && !rejected_ && samples_ == refine_end()) evaluate_refine();
        if (refine_done_ && !phase_evaluated_ && !rejected_ && width_ != 0 &&
            samples_ >= RASTER_PHASE_ROWS * width_) {
            evaluate_phase();
        }
    }

    void prepare(U16ByteRole role, uint8_t current_low) {
        prep_.active = false;
        if (!latched_ || rejected_ || mask_ == XRAY2D_OFF) return;
        int n = samples_;
        int width = width_;
        if (width == 0 || n < 2 * width + 1) {
            ++stat_boundary_suppressed_;
            return;
        }
        int col = (n + width - phase_) % width;
        if (col < 2 || col >= width - 2) {
            ++stat_boundary_suppressed_;
            return;
        }

        int a = sample_back(n, 1);
        int aa = sample_back(n, 2);
        int t = sample_back(n, width);
        int nw = sample_back(n, width + 1);
        int ne = sample_back(n, width - 1);
        int nn = sample_back(n, 2 * width);
        int nne = sample_back(n, 2 * width - 1);

        int dh = std::abs(a - aa) + std::abs(t - nw) + std::abs(t - ne);
        int dv = std::abs(a - nw) + std::abs(t - nn) + std::abs(ne - nne);
        int d = dv - dh;
        int base = ((a + t) >> 1) + ((ne - nw) >> 2);
        int prediction;
        if (d > 80) prediction = a;
        else if (d < -80) prediction = t;
        else if (d > 32) prediction = (base + a) >> 1;
        else if (d > 8) prediction = (3 * base + a) >> 2;
        else if (d < -32) prediction = (base + t) >> 1;
        else if (d < -8) prediction = (3 * base + t) >> 2;
        else prediction = base;

        int q1 = u16_quantized_gradient(ne - t);
        int q2 = u16_quantized_gradient(t - nw);
        int q3 = u16_quantized_gradient(nw - a);
        int qa = std::min(std::abs(q1) + std::abs(q2) + std::abs(q3), 12);
        auto folded = u16_folded_gradient_context(q1, q2, q3);

        int act_class = u16_activity_class(qa);
        int bias = 0;
#if FUS_ASR_BIAS
#if FUS_ASR_BIAS_MODE == 2
        bias = jls_bias_[folded.first].c;
        if (folded.second) bias = -bias;
#else
        bias = bias_act_[act_class].value(FUS_ASR_BIAS_GLOBAL_SHRINK) +
               bias_col_[col].value(FUS_ASR_BIAS_COL_SHRINK);
        bias = std::clamp(bias, -128, 128);
#endif
#endif
        int biased_prediction = prediction + bias + FUS_ASR_CONST_BIAS -
                              ((FUS_ASR_DITHER_BIAS != 0) ? ((col + (n / width)) & 1) : 0);

        prep_.active = true;
        prep_.role = role;
        prep_.prediction = biased_prediction;
        prep_.base_prediction = prediction;
        prep_.bias = bias;
        prep_.col = col;
        prep_.row = n / width;
        prep_.activity_class = act_class;
        prep_.local_activity_bin = asr_activity_bin(local_activity(n, width));
        prep_.direct_scale = direct_scale_index(local_activity(n, width));
        prep_.scale_context = make_scale_context(n, width, col, folded.second);
        prep_.low_act_context = (qa * U16_LOW_HCLASS + u16_high_class(a >> 8)) * RASTER_ACTHIST_MULT;
        prep_.high_act_context = qa * RASTER_ACTHIST_MULT;
        if (RASTER_ACTHIST_MULT != 1) {
            prep_.low_act_context += prep_.local_activity_bin;
            prep_.high_act_context += prep_.local_activity_bin;
        }
        prep_.low_fold_context = folded.first;
        prep_.high_fold_context = folded.first;
        prep_.fold_signflip = folded.second;

        if (role == U16ByteRole::Low) {
            if (mask_ & XRAY2D_GAP_LOW_ACT) {
                const uint16_t *counts = low_row(tables_.low_act_counts, prep_.low_act_context, U16_LOW_BINS);
                fill_low_cum(counts, biased_prediction, prep_.low_act_cum);
            }
            if (mask_ & XRAY2D_GAP_LOW_FOLD365) {
                const uint16_t *counts = low_row(tables_.low_fold_counts, prep_.low_fold_context, U16_LOW_BINS);
                fill_low_cum(counts, biased_prediction, prep_.low_fold_cum);
            }
#if FUS_ASR_SCALE
            fill_asr_low_cum(scale_contexts_[prep_.scale_context], biased_prediction, prep_.asr_low_cum);
#endif
            fill_direct_low_cum(prep_.direct_scale, biased_prediction, prep_.direct_low_cum);
            fill_low_cum(shape_low_row(prep_.local_activity_bin), biased_prediction, prep_.shape_low_cum);
        } else {
            if (mask_ & XRAY2D_GAP_HIGH_ACT) {
                const uint16_t *counts = low_row(tables_.high_act_counts, prep_.high_act_context, U16_RES_BINS);
                fill_high_cum(counts, biased_prediction, current_low, false, prep_.high_act_cum);
            }
            if (mask_ & XRAY2D_GAP_HIGH_FOLD365) {
                const uint16_t *counts = low_row(tables_.high_fold_counts, prep_.high_fold_context, U16_RES_BINS);
                fill_high_cum(counts, biased_prediction, current_low, folded.second, prep_.high_fold_cum);
            }
#if FUS_ASR_SCALE
            fill_asr_high_cum(scale_contexts_[prep_.scale_context], biased_prediction, current_low, prep_.asr_high_cum);
#endif
            fill_direct_high_cum(prep_.direct_scale, biased_prediction, current_low, prep_.direct_high_cum);
            fill_high_cum(shape_high_row(prep_.local_activity_bin), biased_prediction, current_low, false, prep_.shape_high_cum);
        }
        ++stat_prepared_samples_;
    }

    std::array<std::pair<int16_t, int16_t>, 4> input_pairs(
        int bitpos, uint8_t partial, const std::array<int16_t, 4096> &stretch) const {
        if (!prep_.active) {
            return {{{0, 0}, {0, 0}, {0, 0}, {0, 0}}};
        }
        bool low = prep_.role == U16ByteRole::Low;
        bool high = prep_.role == U16ByteRole::High;
        return {{
            raster_pair_from_cum(low && (mask_ & XRAY2D_GAP_LOW_ACT), (FUS_ASR_DIRECT_REPLACE != 0) ? prep_.direct_low_cum : prep_.low_act_cum, bitpos, partial, stretch),
            raster_pair_from_cum(high && (mask_ & XRAY2D_GAP_HIGH_ACT), (FUS_ASR_DIRECT_REPLACE != 0) ? prep_.direct_high_cum : prep_.high_act_cum, bitpos, partial, stretch),
            raster_pair_from_cum(low && (mask_ & XRAY2D_GAP_LOW_FOLD365), (FUS_ASR_DIRECT_REPLACE != 0) ? prep_.direct_low_cum : prep_.low_fold_cum, bitpos, partial, stretch),
            raster_pair_from_cum(high && (mask_ & XRAY2D_GAP_HIGH_FOLD365), (FUS_ASR_DIRECT_REPLACE != 0) ? prep_.direct_high_cum : prep_.high_fold_cum, bitpos, partial, stretch),
        }};
    }

    std::array<std::pair<int16_t, int16_t>, 8> asr_input_pairs(
        int bitpos, uint8_t partial, const std::array<int16_t, 4096> &stretch) const {
        if (!prep_.active) {
            return {{{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}}};
        }
        bool low = prep_.role == U16ByteRole::Low;
        bool high = prep_.role == U16ByteRole::High;
        return {{
            raster_pair_from_cum(low, prep_.asr_low_cum, bitpos, partial, stretch),
            raster_pair_from_cum(high, prep_.asr_high_cum, bitpos, partial, stretch),
            (FUS_ASR_BP_RES != 0) ? bitplane_pair(low, bitpos, partial, false, stretch) : std::pair<int16_t, int16_t>{0, 0},
            (FUS_ASR_BP_ACTUAL != 0) ? bitplane_pair(low, bitpos, partial, true, stretch) : std::pair<int16_t, int16_t>{0, 0},
            raster_pair_from_cum(low, prep_.direct_low_cum, bitpos, partial, stretch),
            raster_pair_from_cum(high, prep_.direct_high_cum, bitpos, partial, stretch),
            (FUS_ASR_SHAPE != 0) ? raster_pair_from_cum(low, prep_.shape_low_cum, bitpos, partial, stretch) : std::pair<int16_t, int16_t>{0, 0},
            (FUS_ASR_SHAPE != 0) ? raster_pair_from_cum(high, prep_.shape_high_cum, bitpos, partial, stretch) : std::pair<int16_t, int16_t>{0, 0},
        }};
    }

    inline void debug_bit_cost(int bit, int bitpos, uint8_t partial,
                               std::array<double, 8> &cost, std::array<uint64_t, 8> &count) const {
        if (!prep_.active) return;
        bool low = prep_.role == U16ByteRole::Low;
        bool high = prep_.role == U16ByteRole::High;
        if (low) {
            cost[0] += asr_bit_cost_from_cum(prep_.low_act_cum, bitpos, partial, bit);
            cost[4] += asr_bit_cost_from_cum(prep_.direct_low_cum, bitpos, partial, bit);
            ++count[0]; ++count[4];
        }
        if (high) {
            cost[1] += asr_bit_cost_from_cum(prep_.high_act_cum, bitpos, partial, bit);
            cost[5] += asr_bit_cost_from_cum(prep_.direct_high_cum, bitpos, partial, bit);
            ++count[1]; ++count[5];
        }
    }

    int activity_bin() const noexcept { return prep_.active ? prep_.local_activity_bin : 0; }
    bool latched() const noexcept { return latched_; }
    int width() const noexcept { return width_; }
    int phase() const noexcept { return phase_; }
    int samples() const noexcept { return samples_; }
    uint64_t prepared() const noexcept { return stat_prepared_samples_; }

private:
    inline int sample_back(int n, int back) const noexcept {
        return (int)sample_ring_[(n - back) & (RASTER_SAMPLE_RING - 1)];
    }

    inline int residual_back(int n, int back) const noexcept {
        return (int)residual_ring_[(n - back) & (RASTER_SAMPLE_RING - 1)];
    }

    inline int residual_low_back(int n, int back) const noexcept {
        return (int)residual_low_ring_[(n - back) & (RASTER_SAMPLE_RING - 1)];
    }

    inline int bitplane_context(int bitpos, uint8_t partial, bool actual_plane) const noexcept {
        int bp = 7 - bitpos;
        int dense_prefix = ((1 << bitpos) - 1) + partial;
        int pred_bit = ((prep_.prediction & 255) >> bp) & 1;
        int left_plane;
        int up_plane;
        if (actual_plane) {
            left_plane = sample_back(samples_, 1) & 255;
            up_plane = sample_back(samples_, width_) & 255;
        } else {
            left_plane = residual_low_back(samples_, 1);
            up_plane = residual_low_back(samples_, width_);
        }
        int nb = (((left_plane >> bp) & 1) << 1) | ((up_plane >> bp) & 1);
        int rowphase = (samples_ / width_) & 1;
        return ((((dense_prefix * 2 + pred_bit) * 4 + nb) * 8 + prep_.local_activity_bin) * 2 + rowphase);
    }

    inline std::pair<int16_t, int16_t> bitplane_pair(
        bool active, int bitpos, uint8_t partial, bool actual_plane,
        const std::array<int16_t, 4096> &stretch) const noexcept {
        if (!active || bitpos >= 4) return {0, 0};
        int ctx = bitplane_context(bitpos, partial, actual_plane);
        const auto &counts = actual_plane ? bp_actual_counts_[ctx] : bp_res_counts_[ctx];
        return u16_evidence_pair(counts[0], counts[1], stretch);
    }

    static inline void bitplane_update_one(
        std::array<std::array<uint16_t, 2>, ASR_BP_CONTEXTS> &table, int ctx, int bit) noexcept {
        auto &counts = table[ctx];
        ++counts[bit];
        uint32_t total = (uint32_t)counts[0] + counts[1];
        if (total >= ASR_BP_HORIZON) {
            counts[0] >>= 1;
            counts[1] >>= 1;
        }
    }

public:
    inline void complete_low_byte(uint8_t byte) {
        if (!prep_.active || prep_.role != U16ByteRole::Low) return;
        uint8_t prefix = 0;
        for (int bitpos = 0; bitpos < 4; ++bitpos) {
            int bit = (byte >> (7 - bitpos)) & 1;
            if (FUS_ASR_BP_RES != 0) bitplane_update_one(bp_res_counts_, bitplane_context(bitpos, prefix, false), bit);
            if (FUS_ASR_BP_ACTUAL != 0) bitplane_update_one(bp_actual_counts_, bitplane_context(bitpos, prefix, true), bit);
            prefix = (uint8_t)((prefix << 1) | bit);
        }
    }

private:
    static inline int asr_activity_bin(int activity) noexcept {
        if (activity < 6) return 0;
        if (activity < 10) return 1;
        if (activity < 14) return 2;
        if (activity < 19) return 3;
        if (activity < 24) return 4;
        if (activity < 32) return 5;
        if (activity < 48) return 6;
        return 7;
    }

    inline int local_activity(int n, int width) const noexcept {
        int sum = residual_back(n, 1) + residual_back(n, 2);
        int count = 2;
        int radius = 2;
        int rows = (n >= 4 * width + 4) ? 4 :
                   (n >= 3 * width + 2) ? 3 :
                   (n >= 2 * width + 2) ? 2 :
                   (n >= width + 2) ? 1 : 0;
        for (int row = 1; row <= rows; ++row) {
            int base = row * width;
            int r = radius;
            for (int dx = -r; dx <= r; ++dx) {
                sum += residual_back(n, base + dx);
            }
            count += 2 * r + 1;
        }
        return (sum + count / 2) / count;
    }

    inline int make_scale_context(int n, int width, int col, bool signflip) const noexcept {
        int act = asr_activity_bin(local_activity(n, width));
        int colclass = std::min((col * 8) / width, 7);
        int rowphase = (n / width) & 1;
        return (((act * 8 + colclass) * 2 + rowphase) * 2 + (signflip ? 1 : 0));
    }

    static inline int direct_scale_index(int activity) noexcept {
        const AsrDirectTables &tab = asr_direct_tables();
        int a = std::clamp(activity, 1, 1023);
        int lq = tab.log2_q8[a];
        return std::clamp((lq + 32) >> 6, 0, ASR_DIRECT_SCALES - 1);
    }

    static inline void fill_direct_low_cum(int scale, int prediction,
                                           std::array<uint32_t, 257> &out) noexcept {
        const AsrDirectTables &tab = asr_direct_tables();
        uint32_t acc = 0;
        int pred_low = prediction & 255;
        constexpr uint32_t tail = FUS_ASR_DIRECT_TAIL;
        constexpr uint32_t uniform = tail * (ASR_HIGH_Q / 256);
        constexpr uint32_t scale_weight = ASR_Q - tail;
        for (int v = 0; v < 256; ++v) {
            out[v] = acc;
            uint64_t shaped = (uint64_t)scale_weight * tab.low[scale][(uint8_t)(v - pred_low)];
            uint32_t mass = (uint32_t)((uniform + shaped + (ASR_Q / 2)) >> ASR_QBITS);
            acc += std::max<uint32_t>(mass, 1);
        }
        out[256] = acc;
    }

    static inline void fill_direct_high_cum(int scale, int prediction, uint8_t low,
                                            std::array<uint32_t, 257> &out) noexcept {
        const AsrDirectTables &tab = asr_direct_tables();
        constexpr uint32_t tail = FUS_ASR_DIRECT_TAIL;
        constexpr uint32_t uniform = tail * (ASR_Q / 256);
        constexpr uint32_t scale_weight = ASR_Q - tail;
        int lo = (int)low;
        uint32_t weight[256];
        uint32_t sum = 0;
        for (int v = 0; v < 256; ++v) {
            int r = (v << 8) + lo - prediction;
            int ar = std::min(std::abs(r), ASR_MAX_ABS - 1);
            weight[v] = tab.high[scale][ar];
            sum += weight[v];
        }
        sum = std::max<uint32_t>(sum, 1);
        uint32_t acc = 0;
        for (int v = 0; v < 256; ++v) {
            out[v] = acc;
            uint32_t conditional = (uint32_t)(((uint64_t)weight[v] * ASR_Q + sum / 2) / sum);
            uint32_t shaped = scale_weight * conditional;
            uint32_t mass = (uniform + shaped + (ASR_Q / 2)) >> ASR_QBITS;
            acc += std::max<uint32_t>(mass, 1);
        }
        out[256] = acc;
    }

    static inline void fill_asr_low_cum(const AsrScaleContext &state, int prediction,
                                        std::array<uint32_t, 257> &out) noexcept {
        const AsrScaleTables &tab = asr_scale_tables();
        uint64_t mixed[256] = {};
        int pred_low = prediction & 255;
        for (int m = 0; m < ASR_SCALES; ++m) {
            uint32_t weight = state.w[m];
            if (!weight) continue;
            for (int v = 0; v < 256; ++v) {
                mixed[v] += weight * tab.low[m][(uint8_t)(v - pred_low)];
            }
        }
        uint32_t acc = 0;
        uint32_t uniform = (uint32_t)state.tail * (ASR_Q / 256);
        for (int v = 0; v < 256; ++v) {
            out[v] = acc;
            uint32_t mass = (uniform + mixed[v] + (ASR_Q / 2)) >> ASR_QBITS;
            acc += std::max<uint32_t>(mass, 1);
        }
        out[256] = acc;
    }

    static inline void fill_asr_high_cum(const AsrScaleContext &state, int prediction, uint8_t low,
                                         std::array<uint32_t, 257> &out) noexcept {
        const AsrScaleTables &tab = asr_scale_tables();
        uint32_t uniform = (uint32_t)state.tail * (ASR_Q / 256);
        int lo = (int)low;
        uint64_t mixedv[256];
        uint64_t sum = 0;
        for (int v = 0; v < 256; ++v) {
            int r = (v << 8) + lo - prediction;
            int ar = std::min(std::abs(r), ASR_MAX_ABS - 1);
            uint64_t mixed = 0;
            for (int m = 0; m < ASR_SCALES; ++m) {
                mixed += (uint64_t)state.w[m] * tab.high[m][ar];
            }
            mixedv[v] = mixed;
            sum += mixed;
        }
        sum = std::max<uint64_t>(sum, 1);
        uint32_t acc = 0;
        for (int v = 0; v < 256; ++v) {
            out[v] = acc;
            uint32_t conditional = (uint32_t)((mixedv[v] * ASR_Q + sum / 2) / sum);
            uint32_t shaped = (uint32_t)(ASR_Q - state.tail) * conditional;
            uint32_t mass = (uniform + shaped + (ASR_Q / 2)) >> ASR_QBITS;
            acc += std::max<uint32_t>(mass, 1);
        }
        out[256] = acc;
    }

    inline void update_scale(const RasterPrepState &prep, uint16_t actual) noexcept {
#if FUS_ASR_SCALE
        const AsrScaleTables &tab = asr_scale_tables();
        AsrScaleContext &state = scale_contexts_[prep.scale_context];
        int r = (int)actual - prep.prediction;
        int ar = std::min(std::abs(r), ASR_MAX_ABS - 1);
        uint32_t next[ASR_SCALES];
        uint32_t sum = 0;
        for (int m = 0; m < ASR_SCALES; ++m) {
            next[m] = ((uint32_t)state.w[m] * tab.factor[m][ar]) >> ASR_QBITS;
            sum += next[m];
        }
        if (sum == 0) {
            state = AsrScaleContext();
            return;
        }
        uint32_t target = ASR_Q - state.tail;
        uint32_t acc = 0;
        int biggest = 0;
        for (int m = 0; m < ASR_SCALES; ++m) {
            state.w[m] = (uint16_t)((next[m] * target + sum / 2) / sum);
            acc += state.w[m];
            if (state.w[m] > state.w[biggest]) biggest = m;
        }
        while (acc < target) { ++state.w[biggest]; ++acc; }
        while (acc > target && state.w[biggest] > 0) { --state.w[biggest]; --acc; }
#else
        (void)prep;
        (void)actual;
#endif
    }

    inline const uint16_t *shape_low_row(int context) const noexcept {
        return shape_low_counts_.data() + (size_t)context * 256;
    }

    inline const uint16_t *shape_high_row(int context) const noexcept {
        return shape_high_counts_.data() + (size_t)context * U16_RES_BINS;
    }

    inline void update_shape(const RasterPrepState &prep, uint16_t actual) noexcept {
        int context = prep.local_activity_bin;
        int low_res = ((int)actual - prep.prediction) & 255;
        size_t lb = (size_t)context * 256;
        ++shape_low_counts_[lb + low_res];
        ++shape_low_totals_[context];
        if (shape_low_totals_[context] >= U16_SCALE_TOTAL) {
            for (size_t i = lb; i < lb + 256; ++i) shape_low_counts_[i] >>= 1;
            shape_low_totals_[context] >>= 1;
        }
        int r = (int)actual - prep.prediction;
        int bin = u16_residual_bin(r);
        size_t hb = (size_t)context * U16_RES_BINS;
        ++shape_high_totals_[context];
        if (bin >= 0) ++shape_high_counts_[hb + bin];
        if (shape_high_totals_[context] >= U16_SCALE_TOTAL) {
            for (size_t i = hb; i < hb + U16_RES_BINS; ++i) shape_high_counts_[i] >>= 1;
            shape_high_totals_[context] >>= 1;
        }
    }

    inline void update_bias(const RasterPrepState &prep, uint16_t actual) noexcept {
#if FUS_ASR_BIAS
        int err = (int)actual - prep.base_prediction;
#if FUS_ASR_BIAS_MODE == 2
        if (prep.fold_signflip) err = -err;
        jls_bias_[prep.high_fold_context].update(err);
#else
        RasterBiasMean &act = bias_act_[prep.activity_class];
        int act_bias = act.value(FUS_ASR_BIAS_GLOBAL_SHRINK);
        act.update(err);
        bias_col_[prep.col].update(err - act_bias);
#endif
#else
        (void)prep;
        (void)actual;
#endif
    }

    static inline const uint16_t *low_row(const std::vector<uint16_t> &counts, int context, int bins) noexcept {
        return counts.data() + (size_t)context * (size_t)bins;
    }

    static inline void fill_low_cum(const uint16_t *counts, int prediction,
                                    std::array<uint32_t, 257> &out) noexcept {
        uint32_t acc = 0;
        int pred_low = prediction & 255;
        for (int v = 0; v < 256; ++v) {
            out[v] = acc;
            acc += counts[(uint8_t)(v - pred_low)];
        }
        out[256] = acc;
    }

    static inline void fill_high_cum(const uint16_t *counts, int prediction, uint8_t low,
                                     bool signflip, std::array<uint32_t, 257> &out) noexcept {
        uint32_t acc = 0;
        int lo = (int)low;
        for (int v = 0; v < 256; ++v) {
            out[v] = acc;
            int r = (v << 8) + lo - prediction;
            if (signflip) r = -r;
            int bin = u16_residual_bin(r);
            if (bin >= 0) acc += counts[bin];
        }
        out[256] = acc;
    }

    void push_refine_width(int width) {
        if (width < 256 || width > RASTER_WMAX) return;
        for (int i = 0; i < refine_len_; ++i) {
            if (refine_widths_[i] == width) return;
        }
        if (refine_len_ < RASTER_MAX_CANDIDATES) refine_widths_[refine_len_++] = (uint16_t)width;
    }

    void evaluate_coarse() {
        coarse_done_ = true;
        int best = 0;
        for (int i = 1; i < RASTER_COARSE_WIDTHS; ++i) {
            if (coarse_acc_[i] < coarse_acc_[best]) best = i;
        }
        int best_width = 256 + 16 * best;
        uint64_t best_acc = coarse_acc_[best];
        int harmonic = 2 * best_width;
        uint64_t second = UINT64_MAX;
        for (int i = 0; i < RASTER_COARSE_WIDTHS; ++i) {
            if (i == best) continue;
            int w = 256 + 16 * i;
            if (std::abs(w - harmonic) <= 32) continue;
            second = std::min(second, coarse_acc_[i]);
        }
        if (second == UINT64_MAX || !(best_acc * 5 <= second * 4)) {
            rejected_ = true;
            return;
        }

        coarse_width_ = best_width;
        refine_len_ = 0;
        refine_primary_lo_ = std::max(best_width - 16, 256);
        refine_primary_hi_ = std::min(best_width + 16, RASTER_WMAX);
        for (int w = refine_primary_lo_; w <= refine_primary_hi_; ++w) push_refine_width(w);
        int hlo = std::max(harmonic - 16, 256);
        int hhi = std::min(harmonic + 16, RASTER_WMAX);
        for (int w = hlo; w <= hhi; ++w) push_refine_width(w);
        refine_active_ = true;
    }

    int refine_score(int width) const noexcept {
        for (int i = 0; i < refine_len_; ++i) {
            if ((int)refine_widths_[i] == width) return (int)std::min<uint64_t>(refine_acc_[i], (uint64_t)INT32_MAX);
        }
        return -1;
    }

    static inline bool margin_90(uint64_t best, uint64_t competitor) noexcept {
        return best * 10 <= competitor * 9;
    }

    void evaluate_refine() {
        refine_active_ = false;
        refine_done_ = true;
        int best = 0;
        for (int i = 1; i < refine_len_; ++i) {
            if (refine_acc_[i] < refine_acc_[best]) best = i;
        }
        int width = refine_widths_[best];
        uint64_t best_acc = refine_acc_[best];
        bool pass = width > refine_primary_lo_ && width < refine_primary_hi_ &&
                    width >= 257 && width < RASTER_WMAX;
        if (pass) {
            int left = refine_score(width - 1);
            int right = refine_score(width + 1);
            if (left < 0 || right < 0) pass = false;
            else {
                pass = pass && margin_90(best_acc, (uint64_t)left);
                pass = pass && margin_90(best_acc, (uint64_t)right);
            }
            int harmonic = 2 * width;
            if (harmonic <= RASTER_WMAX) {
                int h = refine_score(harmonic);
                if (h < 0) pass = false;
                else pass = pass && margin_90(best_acc, (uint64_t)h);
            }
        }
        if (!pass) {
            rejected_ = true;
            return;
        }
        width_ = width;
    }

    void evaluate_phase() {
        phase_evaluated_ = true;
        int width = width_;
        if (width == 0 || rejected_) return;
        int total = RASTER_PHASE_ROWS * width;
        std::vector<uint64_t> sums(width, 0);
        for (int i = 0; i < total; ++i) {
            sums[i % width] += hdiff_ring_[i & (RASTER_PHASE_RING - 1)];
        }
        int max_phase = 0;
        for (int i = 1; i < width; ++i) {
            if (sums[i] > sums[max_phase]) max_phase = i;
        }
        std::vector<uint64_t> ordered = sums;
        std::sort(ordered.begin(), ordered.end());
        uint64_t median = (width & 1) ? ordered[width / 2]
                                      : (ordered[width / 2 - 1] + ordered[width / 2]) / 2;
        uint64_t maxv = sums[max_phase];
        bool pass = (median == 0) ? (maxv > 0) : (maxv >= 4 * median);
        if (pass) {
            phase_ = max_phase;
            latched_ = true;
        } else {
            rejected_ = true;
        }
    }

    uint8_t mask_;
    int samples_ = 0;
    std::vector<uint16_t> sample_ring_;
    std::vector<uint16_t> hdiff_ring_;
    std::vector<uint16_t> residual_ring_;
    std::vector<uint8_t> residual_low_ring_;
    std::array<uint64_t, RASTER_COARSE_WIDTHS> coarse_acc_{};
    std::array<uint32_t, RASTER_COARSE_WIDTHS> coarse_cnt_{};
    bool coarse_done_ = false;
    int coarse_width_ = 0;
    std::array<uint16_t, RASTER_MAX_CANDIDATES> refine_widths_{};
    int refine_len_ = 0;
    int refine_primary_lo_ = 0;
    int refine_primary_hi_ = 0;
    std::array<uint64_t, RASTER_MAX_CANDIDATES> refine_acc_{};
    std::array<uint32_t, RASTER_MAX_CANDIDATES> refine_cnt_{};
    bool refine_active_ = false;
    bool refine_done_ = false;
    int width_ = 0;
    bool phase_evaluated_ = false;
    bool latched_ = false;
    bool rejected_ = false;
    int phase_ = 0;
    RasterTables tables_;
    RasterPrepState prep_;
    std::array<RasterBiasMean, RASTER_BIAS_ACT_CONTEXTS> bias_act_{};
    std::array<RasterBiasMean, RASTER_WMAX> bias_col_{};
    std::array<RasterJlsBias, RASTER_FOLD_CONTEXTS> jls_bias_{};
    std::array<AsrScaleContext, ASR_CONTEXTS> scale_contexts_{};
    std::array<uint16_t, 8 * 256> shape_low_counts_{};
    std::array<uint32_t, 8> shape_low_totals_{};
    std::array<uint16_t, 8 * U16_RES_BINS> shape_high_counts_{};
    std::array<uint32_t, 8> shape_high_totals_{};
    std::array<std::array<uint16_t, 2>, ASR_BP_CONTEXTS> bp_res_counts_{};
    std::array<std::array<uint16_t, 2>, ASR_BP_CONTEXTS> bp_actual_counts_{};
    uint64_t stat_prepared_samples_ = 0;
    uint64_t stat_boundary_suppressed_ = 0;
};

// Sleeping u16 sample-domain residual expert collection.
class U16ResExperts {
public:
    U16ResExperts()
        : raster_mask_((FUS_USE_XRAY2D != 0) ? XRAY2D_CANONICAL_MASK : XRAY2D_OFF) {}

    inline uint8_t byte_at(size_t pos, size_t back) const noexcept {
        if (back == 0 || back > pos || back > U16_RING) return 0;
        return ring_[(pos - back) & (U16_RING - 1)];
    }

    inline std::pair<int, int> previous_samples(size_t pos, U16ByteRole role) const noexcept {
        uint8_t l1, h1, l2, h2;
        if (role == U16ByteRole::Low) {
            l1 = byte_at(pos, 2); h1 = byte_at(pos, 1);
            l2 = byte_at(pos, 4); h2 = byte_at(pos, 3);
        } else {
            l1 = byte_at(pos, 3); h1 = byte_at(pos, 2);
            l2 = byte_at(pos, 5); h2 = byte_at(pos, 4);
        }
        return {(int)l1 | ((int)h1 << 8), (int)l2 | ((int)h2 << 8)};
    }

    static void prepare_predictor(const U16ResidualPredictor &pred, U16PredictorState &state,
                                  int s1, int s2, bool linear, U16ByteRole role,
                                  uint8_t current_low) {
        int prediction = linear ? (2 * s1 - s2) : s1;
        int delta = s1 - s2;
        int qd = u16_quantized_delta(delta);
        int h1 = s1 >> 8;
        state.prediction = prediction;
        state.low_context = qd * U16_LOW_HCLASS + u16_high_class(h1);
        state.high_context = qd;

        if (role == U16ByteRole::Low) {
            uint32_t acc = 0;
            const uint16_t *counts = pred.low_row(state.low_context);
            int pred_low = prediction & 255;
            for (int v = 0; v < 256; ++v) {
                state.low_cum[v] = acc;
                acc += counts[(uint8_t)(v - pred_low)];
            }
            state.low_cum[256] = acc;
        } else {
            uint32_t acc = 0;
            const uint16_t *counts = pred.high_row(state.high_context);
            int low = (int)current_low;
            for (int v = 0; v < 256; ++v) {
                state.high_cum[v] = acc;
                int r = (v << 8) + low - prediction;
                int bin = u16_residual_bin(r);
                if (bin >= 0) acc += counts[bin];
            }
            state.high_cum[256] = acc;
        }
    }

    // Byte-boundary preparation for absolute byte position pos.  No future byte
    // is read: the ring contains only positions < pos at this point.
    inline void prepare(size_t pos) {
        role_active_ = false;
        if (!awake_) return;
        int low_phase = high_phase_ ^ 1;
        U16ByteRole role = (((int)(pos & 1)) == low_phase) ? U16ByteRole::Low : U16ByteRole::High;
        size_t needed = (role == U16ByteRole::Low) ? 4 : 5;
        if (pos < needed) return;
        role_ = role;
        role_active_ = true;
        ++stat_awake_bytes_;
        if (role == U16ByteRole::Low) ++stat_low_bytes_; else ++stat_high_bytes_;
        auto samples = previous_samples(pos, role);
        prepare_predictor(lin_, lin_state_, samples.first, samples.second, true, role, pending_low_);
        prepare_predictor(rep_, rep_state_, samples.first, samples.second, false, role, pending_low_);
        if (raster_) raster_->prepare(role, pending_low_);
    }

    static inline std::pair<int16_t, int16_t> pair_from_cum(
        bool active, const std::array<uint32_t, 257> &cum, int bitpos, uint8_t partial,
        const std::array<int16_t, 4096> &stretch) noexcept {
        if (!active) return {0, 0};
        auto masses = u16_bit_window_masses(cum, bitpos, partial);
        return u16_evidence_pair(masses.first, masses.second, stretch);
    }

    // Four evidence pairs in lane order: LIN low, LIN high, REP low, REP high.
    inline std::array<std::pair<int16_t, int16_t>, 4> input_pairs(
        int bitpos, uint8_t partial, const std::array<int16_t, 4096> &stretch) const {
        bool low = role_active_ && role_ == U16ByteRole::Low;
        bool high = role_active_ && role_ == U16ByteRole::High;
        return {{
            pair_from_cum(low, lin_state_.low_cum, bitpos, partial, stretch),
            pair_from_cum(high, lin_state_.high_cum, bitpos, partial, stretch),
            pair_from_cum(low, rep_state_.low_cum, bitpos, partial, stretch),
            pair_from_cum(high, rep_state_.high_cum, bitpos, partial, stretch),
        }};
    }

    inline std::array<std::pair<int16_t, int16_t>, 4> raster_input_pairs(
        int bitpos, uint8_t partial, const std::array<int16_t, 4096> &stretch) const {
        if (!raster_) return {{{0, 0}, {0, 0}, {0, 0}, {0, 0}}};
        return raster_->input_pairs(bitpos, partial, stretch);
    }

    inline std::array<std::pair<int16_t, int16_t>, 8> asr_input_pairs(
        int bitpos, uint8_t partial, const std::array<int16_t, 4096> &stretch) const {
        if (!raster_) return {{{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}}};
        return raster_->asr_input_pairs(bitpos, partial, stretch);
    }

    inline void debug_bit_cost(int bit, int bitpos, uint8_t partial) {
        if (raster_) raster_->debug_bit_cost(bit, bitpos, partial, debug_cost_, debug_count_);
    }
    inline void debug_print() const {
        for (int i : {0, 1, 4, 5}) {
            uint64_t n = debug_count_[i];
            if (n) std::fprintf(stderr, "ASRCOST lane%d n=%llu bits=%.1f avg=%.5f\n",
                                i, (unsigned long long)n, debug_cost_[i], debug_cost_[i] / (double)n);
        }
    }

    // Reveal one complete byte at absolute position pos.  Ordering is fixed and
    // identical on encode and decode.
    inline void update_byte(uint8_t byte, size_t pos) {
        if (pos >= 2) {
            int phase = (int)(pos & 1);
            uint32_t e2 = (byte == byte_at(pos, 2)) ? 1u : 0u;
            uint32_t e1 = (byte == byte_at(pos, 1)) ? 1u : 0u;
            eq2_hits_[phase] += e2;
            eq1_hits_[phase] += e1;
            ++totals_[phase];
            if (!awake_ && std::min(totals_[0], totals_[1]) >= 256) {
                // Division-free necessary precondition for the exact q12 test
                // below.  Sleeping text almost never passes it, avoiding three
                // 64-bit divisions per input byte without changing wake timing.
                bool maybe_phase = false;
                for (int hp = 0; hp < 2; ++hp) {
                    maybe_phase |= ((uint64_t)eq2_hits_[hp] << 12) >= 1434ULL * totals_[hp];
                }
                int best_phase = -1;
                int best_margin = 0;
                if (maybe_phase) {
                    for (int hp = 0; hp < 2; ++hp) {
                        int lp = hp ^ 1;
                        uint64_t q2h = ((uint64_t)eq2_hits_[hp] << 12) / totals_[hp];
                        uint64_t q2l = ((uint64_t)eq2_hits_[lp] << 12) / totals_[lp];
                        uint64_t q1h = ((uint64_t)eq1_hits_[hp] << 12) / totals_[hp];
                        bool pass = q2h >= 1434 &&
                                    (int64_t)q2h - (int64_t)q2l >= 1024 &&
                                    (int64_t)q2h - (int64_t)q1h >= 819;
                        if (pass) {
                            int margin = (int)((int64_t)q2h - (int64_t)q2l);
                            if (margin > best_margin) {
                                best_margin = margin;
                                best_phase = hp;
                            }
                        }
                    }
                }
                if (best_phase >= 0) {
                    awake_ = true;
                    high_phase_ = best_phase;
                    lin_.ensure_init();
                    rep_.ensure_init();
                    if (raster_mask_ != XRAY2D_OFF && !raster_) {
                        raster_.emplace(raster_mask_);
                    }
                }
            }
        }

        // Train a complete sample at its high byte using state fixed before the
        // first high-bit was revealed.
        if (role_active_ && role_ == U16ByteRole::High) {
            uint16_t actual = (uint16_t)(((uint16_t)byte << 8) | pending_low_);
            lin_.update(lin_state_.low_context, lin_state_.high_context, lin_state_.prediction, actual);
            rep_.update(rep_state_.low_context, rep_state_.high_context, rep_state_.prediction, actual);
            ++stat_samples_trained_;
        }

        if (awake_ && (int)(pos & 1) == (high_phase_ ^ 1)) {
            if (raster_) raster_->complete_low_byte(byte);
            pending_low_ = byte;
            raster_have_low_ = true;
        }

        if (awake_ && (int)(pos & 1) == high_phase_ && raster_have_low_) {
            uint16_t actual = (uint16_t)(((uint16_t)byte << 8) | pending_low_);
            if (raster_) raster_->complete_sample(actual);
            raster_have_low_ = false;
        }

        ring_[pos & (U16_RING - 1)] = byte;
        ++stat_bytes_;
    }

    bool awake() const noexcept { return awake_; }
    int role_state() const noexcept { return role_active_ ? (role_ == U16ByteRole::High ? 2 : 1) : 0; }
    int activity_bin() const noexcept { return raster_ ? raster_->activity_bin() : 0; }
    int high_phase() const noexcept { return high_phase_; }
    uint64_t trained() const noexcept { return stat_samples_trained_; }
    bool raster_latched() const noexcept { return raster_ && raster_->latched(); }
    int raster_width() const noexcept { return raster_ ? raster_->width() : 0; }
    int raster_samples() const noexcept { return raster_ ? raster_->samples() : 0; }

private:
    std::array<double, 8> debug_cost_{};
    std::array<uint64_t, 8> debug_count_{};
    std::array<uint8_t, U16_RING> ring_{};
    std::array<uint32_t, 2> eq2_hits_{};
    std::array<uint32_t, 2> eq1_hits_{};
    std::array<uint32_t, 2> totals_{};
    bool awake_ = false;
    int high_phase_ = 0;
    uint8_t pending_low_ = 0;
    U16ByteRole role_ = U16ByteRole::Low;
    bool role_active_ = false;
    U16ResidualPredictor lin_;
    U16ResidualPredictor rep_;
    U16PredictorState lin_state_;
    U16PredictorState rep_state_;
    uint8_t raster_mask_;
    std::optional<Raster2D> raster_;
    bool raster_have_low_ = false;
    uint64_t stat_bytes_ = 0;
    uint64_t stat_awake_bytes_ = 0;
    uint64_t stat_low_bytes_ = 0;
    uint64_t stat_high_bytes_ = 0;
    uint64_t stat_samples_trained_ = 0;
};


// ---------------------------------------------------------------------------
// Auto-sleeping ZIP/JAR local-container structural experts.  This follows the
// Rust v15 causal parser: one isolated local signature is only a candidate;
// the family wakes only after a second plausible local header is encountered
// at the exact payload boundary.  Scanning, invalid, central-directory, and
// bulk-payload phases contribute exact zero mixer input.
// ---------------------------------------------------------------------------
static inline uint64_t zip_mix64(uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

class ZipBinaryContextTable {
public:
    ZipBinaryContextTable(int slots, int ways)
        : ways_(ways), slots_(slots), mask_(slots - 1) {}

    inline void mark_inactive() noexcept {
        active_context_ = false;
        participating_ = false;
        q12_ = 0;
        update_index_ = 0;
    }

    inline void prepare(uint64_t context, bool active, uint8_t bitctx) noexcept {
        active_context_ = active;
        participating_ = false;
        q12_ = 0;
        update_index_ = 0;
        if (!active) return;
        ensure_allocated();
        uint64_t key = zip_mix64(context ^ ((uint64_t)bitctx * 0xD1342543DE82EF95ULL)) | 1ULL;
        size_t home = (size_t)zip_mix64(key) & mask_;
        size_t first_empty = SIZE_MAX;
        size_t found = SIZE_MAX;
        for (int w = 0; w < ways_; ++w) {
            size_t idx = home * ways_ + w;
            uint64_t resident = entries_[idx].key;
            if (resident == key) {
                found = idx;
                break;
            }
            if (resident == 0 && first_empty == SIZE_MAX) first_empty = idx;
        }
        if (found != SIZE_MAX) {
            uint32_t z = entries_[found].n0;
            uint32_t o = entries_[found].n1;
            if (z + o != 0) {
                q12_ = (uint16_t)(((o + 1) * 4095u) / (z + o + 2u));
                participating_ = true;
            }
            update_index_ = found;
        } else if (first_empty != SIZE_MAX) {
            update_index_ = first_empty;
        } else {
            size_t victim_way = (size_t)(key >> 63) & 1u;
            update_index_ = home * ways_ + victim_way;
        }
        pending_key_ = key;
    }

    inline void update(uint8_t bit) noexcept {
        if (!active_context_) return;
        ensure_allocated();
        Entry &e = entries_[update_index_];
        if (e.key != pending_key_) {
            e.key = pending_key_;
            e.n0 = 0;
            e.n1 = 0;
        }
        uint32_t n0 = e.n0;
        uint32_t n1 = e.n1;
        if (n0 + n1 >= 31) {
            n0 >>= 1;
            n1 >>= 1;
        }
        if (bit == 0) ++n0; else ++n1;
        e.n0 = (uint8_t)std::min<uint32_t>(n0, 255);
        e.n1 = (uint8_t)std::min<uint32_t>(n1, 255);
    }

    inline bool prediction_q12(uint16_t &out) const noexcept {
        if (!participating_) return false;
        out = q12_;
        return true;
    }

private:
    inline void ensure_allocated() noexcept {
        if (entries_.empty()) entries_.resize((size_t)slots_ * ways_);
    }

    struct Entry {
        uint64_t key = 0;
        uint8_t n0 = 0;
        uint8_t n1 = 0;
        uint8_t pad[6] = {};
    };
    int ways_;
    int slots_;
    size_t mask_;
    std::vector<Entry> entries_;
    bool active_context_ = false;
    bool participating_ = false;
    size_t update_index_ = 0;
    uint16_t q12_ = 0;
    uint64_t pending_key_ = 0;
};

static constexpr uint8_t ZIPSTRUCT_FIXED = 1;
static constexpr uint8_t ZIPSTRUCT_NAME_HORIZ = 2;
static constexpr uint8_t ZIPSTRUCT_NAME_VERT = 4;
static constexpr uint8_t ZIPSTRUCT_EXTRA_PAYLOAD = 8;
static constexpr uint8_t ZIPSTRUCT_ALL =
    ZIPSTRUCT_FIXED | ZIPSTRUCT_NAME_HORIZ | ZIPSTRUCT_NAME_VERT | ZIPSTRUCT_EXTRA_PAYLOAD;
static constexpr int ZIP_MAX_NAME = 96;
static constexpr uint32_t ZIP_VERT_MIN_TOTAL = 8;

enum class ZipPhase { Scanning, Fixed, Name, Extra, Payload, ExpectSig };

static inline int zip_bit_of(uint8_t byte, int bitpos) noexcept {
    return (byte >> (7 - bitpos)) & 1;
}

static inline bool zip_prefix_matches(uint8_t prediction, int bitpos, uint8_t partial) noexcept {
    return bitpos == 0 || partial == (uint8_t)(prediction >> (8 - bitpos));
}

static inline uint64_t zip_pos_class(int pos) noexcept {
    if (pos < 16) return (uint64_t)pos;
    if (pos < 24) return 16;
    if (pos < 32) return 17;
    if (pos < 48) return 18;
    return 19;
}

static inline uint64_t zip_remaining_class(int remaining) noexcept {
    if (remaining <= 8) return (uint64_t)remaining;
    if (remaining <= 16) return 9;
    if (remaining <= 32) return 10;
    return 11;
}

static inline uint64_t zip_fixed_key(uint64_t ns, int off) noexcept {
    return (ns << 56) | (uint64_t)off;
}

class ZipStructExperts {
public:
    explicit ZipStructExperts(uint8_t mask)
        : mask_(mask),
          sig_table_(1 << 13, 2),
          meta_table_(1 << 13, 2),
          size_table_(1 << 13, 2),
          len_table_(1 << 13, 2),
          name_table_(1 << 14, 2),
          vert_table_(1 << 14, 2),
          extra_table_(1 << 13, 2) {}

    void prepare(size_t) {
        vertical_active_ = false;
        if (!awake_) return;
        switch (phase_) {
            case ZipPhase::Fixed:
            case ZipPhase::ExpectSig:
                break;
            case ZipPhase::Name:
                if (current_vertical_prefix_ && name_pos_ < prev_name_len_) {
                    int i = std::min(name_pos_, ZIP_MAX_NAME - 1);
                    uint32_t total = vert_total_[i];
                    uint32_t hits = vert_hits_[i];
                    if (total >= ZIP_VERT_MIN_TOTAL && hits * 5 >= total * 3) {
                        vertical_active_ = true;
                        vertical_prediction_ = prev_name_[i];
                        vertical_hits_ = hits;
                        vertical_total_ = total;
                    }
                }
                break;
            case ZipPhase::Extra:
            case ZipPhase::Payload:
            case ZipPhase::Scanning:
                break;
        }
    }

    inline int fixed_offset() const noexcept {
        if (!awake_) return -1;
        if (phase_ == ZipPhase::ExpectSig) return expect_index_;
        if (phase_ == ZipPhase::Fixed) return field_pos_;
        return -1;
    }

    static inline bool fixed_input(ZipBinaryContextTable &table, bool active,
                                   uint64_t ns, int off, uint8_t bitctx, uint16_t &out) noexcept {
        if (!active) {
            table.mark_inactive();
            return false;
        }
        table.prepare(zip_fixed_key(ns, off), true, bitctx);
        return table.prediction_q12(out);
    }

    inline bool sig_input(uint8_t bitctx, uint16_t &out) noexcept {
        int off0 = fixed_offset();
        bool active = (mask_ & ZIPSTRUCT_FIXED) && off0 >= 0 && off0 < 4;
        return fixed_input(sig_table_, active, 1, std::max(off0, 0), bitctx, out);
    }

    inline bool meta_input(uint8_t bitctx, uint16_t &out) noexcept {
        int off0 = fixed_offset();
        bool active = (mask_ & ZIPSTRUCT_FIXED) && off0 >= 0 &&
                      ((off0 >= 4 && off0 <= 9) || (off0 >= 11 && off0 <= 13));
        return fixed_input(meta_table_, active, 2, std::max(off0, 0), bitctx, out);
    }

    inline bool size_input(uint8_t bitctx, uint16_t &out) noexcept {
        int off0 = fixed_offset();
        bool active = (mask_ & ZIPSTRUCT_FIXED) && off0 >= 0 &&
                      ((off0 >= 19 && off0 <= 21) || (off0 >= 23 && off0 <= 25));
        return fixed_input(size_table_, active, 3, std::max(off0, 0), bitctx, out);
    }

    inline bool len_input(uint8_t bitctx, uint16_t &out) noexcept {
        int off0 = fixed_offset();
        bool active = (mask_ & ZIPSTRUCT_FIXED) && off0 >= 0 && off0 >= 26 && off0 <= 29;
        return fixed_input(len_table_, active, 4, std::max(off0, 0), bitctx, out);
    }

    inline bool name_input(uint8_t bitctx, uint16_t &out) noexcept {
        bool active = (mask_ & ZIPSTRUCT_NAME_HORIZ) && awake_ && phase_ == ZipPhase::Name;
        if (!active) {
            name_table_.mark_inactive();
            return false;
        }
        int rem = name_len_ - name_pos_;
        if (rem < 0) rem = 0;
        uint64_t key = (5ULL << 56) |
                       (zip_pos_class(name_pos_) << 44) |
                       (zip_remaining_class(rem) << 36) |
                       ((uint64_t)last_byte_ << 8);
        name_table_.prepare(key, true, bitctx);
        return name_table_.prediction_q12(out);
    }

    inline bool vert_input(int bitpos, uint8_t partial, uint8_t bitctx, uint16_t &out) noexcept {
        bool active = (mask_ & ZIPSTRUCT_NAME_VERT) && vertical_active_ && current_vertical_prefix_;
        if (!active) {
            vert_table_.mark_inactive();
            return false;
        }
        uint32_t total = std::max<uint32_t>(vertical_total_, 1);
        uint64_t rate8 = std::min<uint32_t>((vertical_hits_ * 8) / total, 8);
        uint64_t mature = (vertical_total_ >= ZIP_VERT_MIN_TOTAL) ? 1 : 0;
        uint64_t vb = (uint64_t)zip_bit_of(vertical_prediction_, bitpos);
        uint64_t pm = zip_prefix_matches(vertical_prediction_, bitpos, partial) ? 1 : 0;
        int rem = name_len_ - name_pos_;
        if (rem < 0) rem = 0;
        uint64_t key = (6ULL << 56) |
                       (zip_pos_class(name_pos_) << 48) |
                       (zip_remaining_class(rem) << 44) |
                       (mature << 40) | (rate8 << 32) | (vb << 8) | pm;
        vert_table_.prepare(key, true, bitctx);
        return vert_table_.prediction_q12(out);
    }

    inline int16_t vert_direct_input(int bitpos, uint8_t partial,
                                     const std::array<int16_t, 4096> &stretch) const noexcept {
        if ((mask_ & ZIPSTRUCT_NAME_VERT) == 0 || !vertical_active_ || !current_vertical_prefix_ ||
            !zip_prefix_matches(vertical_prediction_, bitpos, partial)) {
            return 0;
        }
        uint64_t total = vertical_total_;
        uint64_t hits = vertical_hits_;
        if (total < ZIP_VERT_MIN_TOTAL || hits * 2 <= total) return 0;
        uint64_t excess = hits * 2 - total;
        uint64_t lift = std::min<uint64_t>((2047ULL * excess) / (total + 8), 2047);
        if (lift == 0) return 0;
        int q = (int)std::min<uint64_t>(2048 + lift, 4095);
        int mag = stretch[q];
        if (mag == 0) return 0;
        return zip_bit_of(vertical_prediction_, bitpos) ? (int16_t)mag : (int16_t)(-mag);
    }

    inline bool extra_payload_input(uint8_t bitctx, uint16_t &out) noexcept {
        if ((mask_ & ZIPSTRUCT_EXTRA_PAYLOAD) == 0 || !awake_) {
            extra_table_.mark_inactive();
            return false;
        }
        uint64_t phase = 0;
        uint64_t off = 0;
        if (phase_ == ZipPhase::Extra) {
            phase = 1;
            off = (uint64_t)extra_pos_;
        } else if (phase_ == ZipPhase::Payload && payload_pos_ < 8) {
            phase = 2;
            off = (uint64_t)payload_pos_ | ((uint64_t)(method_ & 0xff) << 8);
        } else {
            extra_table_.mark_inactive();
            return false;
        }
        uint64_t key = (7ULL << 56) | (phase << 48) | off;
        extra_table_.prepare(key, true, bitctx);
        return extra_table_.prediction_q12(out);
    }

    inline void update_bit(uint8_t bit) noexcept {
        sig_table_.update(bit);
        meta_table_.update(bit);
        size_table_.update(bit);
        len_table_.update(bit);
        name_table_.update(bit);
        vert_table_.update(bit);
        extra_table_.update(bit);
    }

    void update_byte(uint8_t byte, size_t pos) {
        sig_shift_ = (sig_shift_ << 8) | byte;
        sig_bytes_ = std::min<uint32_t>(sig_bytes_ + 1, 0xffffffffu);

        switch (phase_) {
            case ZipPhase::Scanning:
                scanning_update();
                break;
            case ZipPhase::Fixed:
                consume_fixed(byte);
                break;
            case ZipPhase::Name: {
                if (name_pos_ < ZIP_MAX_NAME) current_name_[name_pos_] = byte;
                if (current_vertical_prefix_ && name_pos_ < prev_name_len_) {
                    int i = std::min(name_pos_, ZIP_MAX_NAME - 1);
                    if (byte != prev_name_[i]) current_vertical_prefix_ = false;
                }
                ++name_pos_;
                ++current_name_len_;
                if (name_pos_ >= name_len_) {
                    finish_name();
                    if (extra_len_ > 0) {
                        phase_ = ZipPhase::Extra;
                        extra_pos_ = 0;
                    } else {
                        phase_ = ZipPhase::Payload;
                        payload_pos_ = 0;
                        payload_remaining_ = compressed_size_;
                        if (payload_remaining_ == 0) finish_entry();
                    }
                }
                break;
            }
            case ZipPhase::Extra:
                ++extra_pos_;
                if (extra_pos_ >= extra_len_) {
                    phase_ = ZipPhase::Payload;
                    payload_pos_ = 0;
                    payload_remaining_ = compressed_size_;
                    if (payload_remaining_ == 0) finish_entry();
                }
                break;
            case ZipPhase::Payload:
                ++payload_pos_;
                if (payload_remaining_ > 0) --payload_remaining_;
                if (payload_remaining_ == 0) finish_entry();
                break;
            case ZipPhase::ExpectSig: {
                static constexpr uint8_t LOCAL_SIG[4] = {0x50, 0x4b, 0x03, 0x04};
                int idx = expect_index_;
                if (byte != LOCAL_SIG[idx]) {
                    invalidate_to_scanning();
                    scanning_update();
                } else {
                    ++expect_index_;
                    if (expect_index_ == 4) {
                        bool was_awake = awake_;
                        start_entry(true);
                        if (!was_awake && awake_) wake_pos_ = pos;
                    }
                }
                break;
            }
        }
        last_byte_ = byte;
    }

    bool awake() const noexcept { return awake_; }

private:
    static constexpr uint32_t LOCAL_SIG_U32 = 0x504b0304u; // big-endian rolling signature bytes

    void reset_entry_fields() {
        field_pos_ = 4;
        version_ = 0;
        flags_ = 0;
        method_ = 0;
        compressed_size_ = 0;
        uncompressed_size_ = 0;
        name_len_ = 0;
        extra_len_ = 0;
        name_pos_ = 0;
        extra_pos_ = 0;
        payload_pos_ = 0;
        payload_remaining_ = 0;
        current_name_len_ = 0;
        current_vertical_prefix_ = have_prev_name_;
        vertical_active_ = false;
    }

    void start_entry(bool chained) {
        chain_len_ = chained ? chain_len_ + 1 : 1;
        ++entries_seen_;
        reset_entry_fields();
        phase_ = ZipPhase::Fixed;
        if (!awake_ && chain_len_ >= 2) awake_ = true;
    }

    bool plausible_header() const noexcept {
        return version_ >= 10 && version_ <= 63 &&
               (flags_ & 0x0008) == 0 &&
               (method_ == 0 || method_ == 8) &&
               name_len_ > 0 && name_len_ <= 255 &&
               extra_len_ <= 256 &&
               compressed_size_ < (1u << 31) &&
               uncompressed_size_ < (1u << 31);
    }

    void finish_name() {
        if (have_prev_name_) {
            int n = std::min(std::min(current_name_len_, prev_name_len_), ZIP_MAX_NAME);
            bool prefix = true;
            for (int i = 0; i < n; ++i) {
                if (!prefix) break;
                ++vert_total_[i];
                if (current_name_[i] == prev_name_[i]) ++vert_hits_[i];
                else prefix = false;
            }
        }
        prev_name_ = current_name_;
        prev_name_len_ = std::min(current_name_len_, ZIP_MAX_NAME);
        have_prev_name_ = true;
    }

    void scanning_update() {
        if (sig_bytes_ >= 4 && sig_shift_ == LOCAL_SIG_U32) start_entry(false);
    }

    void invalidate_to_scanning() {
        phase_ = ZipPhase::Scanning;
        chain_len_ = 0;
    }

    void finish_entry() {
        phase_ = ZipPhase::ExpectSig;
        expect_index_ = 0;
    }

    void consume_fixed(uint8_t byte) {
        int pos = field_pos_;
        uint32_t b = byte;
        switch (pos) {
            case 4: version_ = (uint16_t)((version_ & 0xff00) | byte); break;
            case 5: version_ = (uint16_t)((version_ & 0x00ff) | ((uint16_t)byte << 8)); break;
            case 6: flags_ = (uint16_t)((flags_ & 0xff00) | byte); break;
            case 7: flags_ = (uint16_t)((flags_ & 0x00ff) | ((uint16_t)byte << 8)); break;
            case 8: method_ = (uint16_t)((method_ & 0xff00) | byte); break;
            case 9: method_ = (uint16_t)((method_ & 0x00ff) | ((uint16_t)byte << 8)); break;
            case 18: case 19: case 20: case 21:
                compressed_size_ |= b << ((pos - 18) * 8);
                break;
            case 22: case 23: case 24: case 25:
                uncompressed_size_ |= b << ((pos - 22) * 8);
                break;
            case 26: name_len_ = (name_len_ & 0xff00) | byte; break;
            case 27: name_len_ = (name_len_ & 0x00ff) | ((int)byte << 8); break;
            case 28: extra_len_ = (extra_len_ & 0xff00) | byte; break;
            case 29: extra_len_ = (extra_len_ & 0x00ff) | ((int)byte << 8); break;
            default: break;
        }
        if (pos < 29) {
            field_pos_ = pos + 1;
            return;
        }
        if (!plausible_header()) {
            invalidate_to_scanning();
        } else if (name_len_ > 0) {
            phase_ = ZipPhase::Name;
            name_pos_ = 0;
            current_name_len_ = 0;
        } else if (extra_len_ > 0) {
            phase_ = ZipPhase::Extra;
            extra_pos_ = 0;
        } else {
            phase_ = ZipPhase::Payload;
            payload_pos_ = 0;
            payload_remaining_ = compressed_size_;
            if (payload_remaining_ == 0) finish_entry();
        }
    }

    ZipPhase phase_ = ZipPhase::Scanning;
    uint8_t mask_;
    bool awake_ = false;
    size_t wake_pos_ = 0;
    uint32_t chain_len_ = 0;
    uint64_t entries_seen_ = 0;
    uint32_t sig_shift_ = 0;
    uint32_t sig_bytes_ = 0;
    int expect_index_ = 0;
    uint8_t last_byte_ = 0;

    int field_pos_ = 0;
    uint16_t version_ = 0;
    uint16_t flags_ = 0;
    uint16_t method_ = 0;
    uint32_t compressed_size_ = 0;
    uint32_t uncompressed_size_ = 0;
    int name_len_ = 0;
    int extra_len_ = 0;
    int name_pos_ = 0;
    int extra_pos_ = 0;
    int payload_pos_ = 0;
    uint32_t payload_remaining_ = 0;

    std::array<uint8_t, ZIP_MAX_NAME> current_name_{};
    int current_name_len_ = 0;
    std::array<uint8_t, ZIP_MAX_NAME> prev_name_{};
    int prev_name_len_ = 0;
    bool have_prev_name_ = false;
    bool current_vertical_prefix_ = false;
    std::array<uint32_t, ZIP_MAX_NAME> vert_total_{};
    std::array<uint32_t, ZIP_MAX_NAME> vert_hits_{};

    bool vertical_active_ = false;
    uint8_t vertical_prediction_ = 0;
    uint32_t vertical_hits_ = 0;
    uint32_t vertical_total_ = 0;

    ZipBinaryContextTable sig_table_;
    ZipBinaryContextTable meta_table_;
    ZipBinaryContextTable size_table_;
    ZipBinaryContextTable len_table_;
    ZipBinaryContextTable name_table_;
    ZipBinaryContextTable vert_table_;
    ZipBinaryContextTable extra_table_;
};

// Crown2 bounded indirect bit-history experts
// ---------------------------------------------------------------------------
// Exact splitmix-style finalizer used by the Rust crown2 implementation.
// Fusion's older hash64 is a different Murmur-style finalizer; keeping this
// separate avoids perturbing the pre-existing fusion contexts while making
// the ported Crown2 keyspace faithful to the reference.
static inline uint64_t crown_mix64(uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct CrownCompactQ12 {
    uint16_t q[64][64];
    constexpr CrownCompactQ12() : q{} {
        for (int z = 0; z < 64; ++z) {
            for (int o = 0; o < 64; ++o) {
                q[z][o] = (uint16_t)(((uint32_t)(o + 1) * 4095u) / ((uint32_t)(z + o) + 2u));
            }
        }
    }
};
inline constexpr CrownCompactQ12 CROWN_COMPACT_Q12{};

// Two-way associative exact-key bit-count table.  A key is inserted only when
// its first bit is revealed; until both counts are nonzero the expert sleeps
// and contributes an exactly zero mixer input.  Entries are packed at a
// 10-byte stride (8-byte key + two compact count bytes).
class CrownBinaryTable {
public:
    explicit CrownBinaryTable(size_t slots = (1u << 16), size_t ways = 2)
        : ways_(ways), mask_(slots - 1), cells_(slots * ways * STRIDE, 0) {}

    inline void mark_inactive() noexcept {
        active_context_ = false;
        participating_ = false;
        q12_ = 0;
        update_index_ = 0;
    }

    inline bool is_active() const noexcept { return active_context_; }

    inline void prepare(uint64_t context, bool active, uint8_t bitctx) noexcept {
        active_context_ = active;
        participating_ = false;
        q12_ = 0;
        update_index_ = 0;
        if (!active) return;
        const uint64_t key = crown_mix64(context ^ ((uint64_t)bitctx * 0xD1342543DE82EF95ULL)) | 1u;
#if FUS_CROWN_FAST_HOME
        // The key itself is already a full-width avalanche output; using its
        // low bits as the home bucket preserves uniform placement without a
        // second two-multiply avalanche in every per-bit probe.
        const size_t home = (size_t)key & mask_;
#else
        const size_t home = (size_t)crown_mix64(key) & mask_;
#endif
        size_t first_empty = SIZE_MAX;
        size_t found = SIZE_MAX;
        for (size_t w = 0; w < ways_; ++w) {
            const size_t idx = home * ways_ + w;
            const uint64_t resident = key_at(idx);
            if (resident == key) {
                found = idx;
                break;
            }
            if (resident == 0 && first_empty == SIZE_MAX) first_empty = idx;
        }
        if (found != SIZE_MAX) {
            const uint32_t z = count0_at(found);
            const uint32_t o = count1_at(found);
            if (z + o != 0) {
                q12_ = CROWN_COMPACT_Q12.q[z][o];
                participating_ = true;
            }
            update_index_ = found;
        } else if (first_empty != SIZE_MAX) {
            update_index_ = first_empty;
        } else {
            const size_t victim_way = (size_t)(key >> 63) & 1u;
            update_index_ = home * ways_ + victim_way;
        }
        pending_key_ = key;
    }

    inline void update(int bit) noexcept {
        if (!active_context_) return;
        const size_t idx = update_index_;
        if (key_at(idx) != pending_key_) {
            set_key_at(idx, pending_key_);
            set_count0_at(idx, 0);
            set_count1_at(idx, 0);
        }
        uint32_t n0 = count0_at(idx);
        uint32_t n1 = count1_at(idx);
        if (n0 + n1 >= FUS_CROWN_COUNT_LIMIT) {
            n0 >>= 1;
            n1 >>= 1;
        }
        if (bit == 0) n0 = std::min<uint32_t>(n0 + 1, 255);
        else n1 = std::min<uint32_t>(n1 + 1, 255);
        set_count0_at(idx, (uint8_t)n0);
        set_count1_at(idx, (uint8_t)n1);
    }

    inline uint16_t prediction_q12() const noexcept {
        return participating_ ? q12_ : (uint16_t)0;
    }

private:
    static constexpr size_t STRIDE = 10;

    inline const uint8_t *entry_ptr(size_t index) const noexcept {
        return cells_.data() + index * STRIDE;
    }
    inline uint8_t *entry_ptr(size_t index) noexcept {
        return cells_.data() + index * STRIDE;
    }
    inline uint64_t key_at(size_t index) const noexcept {
        uint64_t v;
        std::memcpy(&v, entry_ptr(index), 8);
        return v;
    }
    inline void set_key_at(size_t index, uint64_t v) noexcept {
        std::memcpy(entry_ptr(index), &v, 8);
    }
    inline uint32_t count0_at(size_t index) const noexcept { return entry_ptr(index)[8]; }
    inline uint32_t count1_at(size_t index) const noexcept { return entry_ptr(index)[9]; }
    inline void set_count0_at(size_t index, uint8_t v) noexcept { entry_ptr(index)[8] = v; }
    inline void set_count1_at(size_t index, uint8_t v) noexcept { entry_ptr(index)[9] = v; }

    size_t ways_;
    size_t mask_;
    std::vector<uint8_t> cells_;
    bool active_context_ = false;
    bool participating_ = false;
    size_t update_index_ = 0;
    uint16_t q12_ = 0;
    uint64_t pending_key_ = 0;
};

// Generalized double-indirect bit-history lane: a trailing order-1 byte
// context indexes a stored order-2 continuation fingerprint; that fingerprint
// keys the per-bit binary table.  The configurations used here are the Rust
// crown2 defaults {1,8,1,8}, {1,8,3,8}, and {2,8,1,8}.
class DoubleIndirectExpert {
public:
    DoubleIndirectExpert(uint32_t order1, uint32_t hs1, uint32_t order2, uint32_t hs2, size_t bit_slots)
        : hs1_(hs1),
          mask1_((1u << (hs1 * order1)) - 1u),
          hs2_(hs2),
          mask2_((uint32_t)((1ULL << (hs2 * order2)) - 1ULL)),
          warmup_(order1 + order2 + 2),
          map_(size_t(1) << (hs1 * order1), 0),
          bits_(bit_slots, 2) {}

    inline uint16_t input(uint8_t bitctx, uint64_t name_space) noexcept {
        const bool active = (byte_pos_ >= warmup_) && (fingerprint_ != 0);
        if (!active) {
            bits_.mark_inactive();
            return 0;
        }
        bits_.prepare((uint64_t)fingerprint_ ^ name_space, true, bitctx);
        return bits_.prediction_q12();
    }

    inline void update_bit(int bit) noexcept {
        if (bits_.is_active()) bits_.update(bit);
    }

    inline void update_byte(uint8_t byte) noexcept {
        const size_t old = (size_t)ctx1_;
        const uint32_t continued = ((fingerprint_ << hs2_) | (uint32_t)byte) & mask2_;
        map_[old] = continued;
        ctx1_ = ((ctx1_ << hs1_) | (uint32_t)byte) & mask1_;
        fingerprint_ = map_[(size_t)ctx1_];
        ++byte_pos_;
    }

private:
    uint32_t hs1_;
    uint32_t mask1_;
    uint32_t hs2_;
    uint32_t mask2_;
    uint64_t warmup_;
    std::vector<uint32_t> map_;
    uint32_t ctx1_ = 0;
    uint32_t fingerprint_ = 0;
    uint64_t byte_pos_ = 0;
    CrownBinaryTable bits_;
};

// Shared causal lexical state for the sparse-word indirect lanes.  This is a
// deterministic byte-stream lexical model: alphanumeric and high bytes extend
// a lowercased rolling word hash, all other bytes complete the word.
struct CrownLexical {
    uint64_t cur_hash = 0;
    uint64_t prev[8] = {};
    uint32_t cur_len = 0;

    static inline bool is_word_byte(uint8_t c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c >= 0x80;
    }

    inline void update_byte(uint8_t c) noexcept {
        if (is_word_byte(c)) {
            uint8_t lc = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
            cur_hash = cur_hash * (263u * 32u) + lc;
            if (cur_len < 255) ++cur_len;
        } else if (cur_len != 0) {
            for (int i = 7; i >= 1; --i) prev[i] = prev[i - 1];
            prev[0] = cur_hash;
            cur_hash = 0;
            cur_len = 0;
        }
    }
};

static inline uint64_t crown_rotl(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t crown_combine2(uint64_t a, uint64_t b, uint64_t name_space) noexcept {
    return crown_mix64(crown_mix64(a ^ name_space) + b + crown_rotl(name_space, 17));
}

static inline uint64_t crown_combine3(uint64_t a, uint64_t b, uint64_t c, uint64_t name_space) noexcept {
    return crown_mix64(crown_mix64(a ^ name_space) +
                       b * 0x9E3779B97F4A7C15ULL +
                       c * 0xC2B2AE3D27D4EB4FULL +
                       crown_rotl(name_space, 23));
}

enum class WordIndirectKey { Cur, Prev, PrevBigram, CurPrev, CurPrevBigram, Skip13 };

class WordIndirectExpert {
public:
    WordIndirectExpert(WordIndirectKey mode, size_t bit_slots)
        : mode_(mode), bits_(bit_slots, 2) {}

    inline void prepare_context(const CrownLexical &lex) noexcept {
        uint64_t key = 0;
        prepared_context_ = context(mode_, lex, key);
        prepared_key_ = key;
        if (!prepared_context_) bits_.mark_inactive();
    }

    inline uint16_t input(uint8_t bitctx) noexcept {
        if (!prepared_context_) return 0;
        bits_.prepare(prepared_key_, true, bitctx);
        return bits_.prediction_q12();
    }

    inline void update_bit(int bit) noexcept {
        if (prepared_context_) bits_.update(bit);
    }

private:
    static inline bool context(WordIndirectKey mode, const CrownLexical &lex, uint64_t &key) noexcept {
        switch (mode) {
        case WordIndirectKey::Cur:
            if (lex.cur_len >= 2) {
                key = crown_combine2(lex.cur_hash, std::min<uint32_t>(lex.cur_len, 63), 0xD1AA11D1AA11D1AAULL);
                return true;
            }
            return false;
        case WordIndirectKey::Prev:
            if (lex.prev[0] != 0) {
                key = crown_combine2(lex.prev[0], std::min<uint32_t>(lex.cur_len, 7), 0xD2BB22D2BB22D2BBULL);
                return true;
            }
            return false;
        case WordIndirectKey::PrevBigram:
            if (lex.prev[0] != 0 && lex.prev[1] != 0) {
                key = crown_combine3(lex.prev[0], lex.prev[1], std::min<uint32_t>(lex.cur_len, 7), 0xD3CC33D3CC33D3CCULL);
                return true;
            }
            return false;
        case WordIndirectKey::CurPrev:
            if (lex.cur_len >= 2 && lex.prev[0] != 0) {
                key = crown_combine3(lex.cur_hash, lex.prev[0], std::min<uint32_t>(lex.cur_len, 63), 0xD4DD44D4DD44D4DDULL);
                return true;
            }
            return false;
        case WordIndirectKey::CurPrevBigram:
            if (lex.cur_len >= 2 && lex.prev[0] != 0 && lex.prev[1] != 0) {
                key = crown_combine3(lex.cur_hash ^ crown_rotl(lex.prev[1], 29), lex.prev[0], std::min<uint32_t>(lex.cur_len, 63), 0xD5EE55D5EE55D5EEULL);
                return true;
            }
            return false;
        case WordIndirectKey::Skip13:
            if (lex.cur_len >= 2 && lex.prev[1] != 0) {
                key = crown_combine3(lex.cur_hash, lex.prev[1], std::min<uint32_t>(lex.cur_len, 63), 0xD6FF66D6FF66D6FFULL);
                return true;
            }
            return false;
        }
        return false;
    }

    WordIndirectKey mode_;
    CrownBinaryTable bits_;
    bool prepared_context_ = false;
    uint64_t prepared_key_ = 0;
};

static constexpr int LANE_DBLIND_A = 40;
static constexpr int LANE_DBLIND_B = 41;
static constexpr int LANE_DBLIND_C = 42;
static constexpr int LANE_WORDIND_CUR = 43;
static constexpr int LANE_WORDIND_PREV = 44;
static constexpr int LANE_WORDIND_BIGRAM = 45;

static constexpr int BASE_MODELS = 40;
// Crown2 occupies 40..47.  Lanes 48..55 are causal match-break evidence;
// Wave-4 indirect evidence occupies 56..63, U16/XRAY occupies 64..71,
// ZIP structural evidence occupies 72..79, domain plugins occupy 80..103,
// and neural evidence occupies 104..119.
static constexpr int LANE_MB_SUB = 48;
static constexpr int LANE_MB_ALT = 49;
static constexpr int LANE_MB_LEX = 50;
static constexpr int LANE_MB_ED0 = 51;
static constexpr int LANE_MB_TOK = 55;
static constexpr int CROWN_DOMAIN_END = 56;
static constexpr int W4_END = CROWN_DOMAIN_END + 8;
static constexpr int U16_DOMAIN_BASE = W4_END;
static constexpr int U16_DOMAIN_END = U16_DOMAIN_BASE + 8;
static constexpr int ZIP_DOMAIN_END = U16_DOMAIN_END + 8;
static constexpr int DYNAMIC_DOMAIN_END = ZIP_DOMAIN_END + 24;
static constexpr int NEURAL_DOMAIN_BASE = DYNAMIC_DOMAIN_END;
static constexpr int NEURAL_DOMAIN_END = NEURAL_DOMAIN_BASE + 16;
static constexpr int NUM_MODELS = NEURAL_DOMAIN_END;

class Mixer {
public:
    Mixer(int num_contexts, int lr_shift = 7, int lr_percent = 100, bool use_rmsprop = true)
        : lr_shift_(lr_shift), lr_percent_(lr_percent), use_rmsprop_(use_rmsprop),
          weights_(num_contexts * NUM_MODELS, (FUS_USE_TOP3 ? FUS_MIX_INIT : 128)), cnt_(num_contexts, 0)
#if FUS_USE_RMSPROP
          , power_(use_rmsprop ? num_contexts * NUM_MODELS : 0, 0),
          inv_cache_(use_rmsprop ? num_contexts * NUM_MODELS : 0, rmsprop::inverse_denominator(0)),
          precond_ticks_(use_rmsprop ? num_contexts : 0, 0)
#endif
    {
        // Domain lanes are zero-initialized exactly as in the Rust integration.
        // They are not read while asleep; once awake, useful evidence can grow
        // without taxing the vulnerable cold-start region.
        for (int c = 0; c < num_contexts; ++c) {
            for (int i = 32; i < NUM_MODELS; ++i) weights_[(size_t)c * NUM_MODELS + i] = FUS_DOMAIN_INIT;
        }
    }

    // Exact fused encoder-side predict+update.  The dot product always uses
    // pre-update weights.  Non-RMSProp rows keep the input/weight vectors live
    // in NEON registers and write the row once; RMSProp rows use the existing
    // exact split implementation because their power/inverse recurrence is
    // materially wider than the plain logistic trainer.
    template <int ACTIVE_MODELS>
    inline int predict_update(int cx, const int16_t *inputs, int bit) noexcept {
        static_assert(ACTIVE_MODELS > 0 && ACTIVE_MODELS <= NUM_MODELS && (ACTIVE_MODELS % 8) == 0);
#if PIPR_NEON && FUS_USE_ADAPTIVE_LR
        if (!use_rmsprop_) {
            constexpr int CH = ACTIVE_MODELS / 8;
            cxt_ = cx;
            int16_t *wp = &weights_[(size_t)cx * NUM_MODELS];
            int16x8_t xv[CH], wv[CH];
            int32x4_t acc = vdupq_n_s32(0);
            for (int k = 0; k < CH; ++k) {
                xv[k] = vld1q_s16(inputs + k * 8);
                wv[k] = vld1q_s16(wp + k * 8);
                acc = vmlal_s16(acc, vget_low_s16(xv[k]), vget_low_s16(wv[k]));
                acc = vmlal_s16(acc, vget_high_s16(xv[k]), vget_high_s16(wv[k]));
            }
            int d = std::clamp(vaddvq_s32(acc) >> 11, -2048, 2047);
            uint16_t p16 = G_TAB.squash(d);
            last_p16_ = p16;
            uint8_t &c = cnt_[cx];
            int32_t lr = (G_TAB.mixer_lr[c] * lr_percent_) / 100;
            if (c < 255) ++c;
            int32_t err32 = (((bit ? 65536 : 0) - (int32_t)p16) * lr) >> 16;
            if (err32 != 0) {
                int16x8_t verr = vdupq_n_s16((int16_t)std::clamp(err32, -32767, 32767));
                for (int k = 0; k < CH; ++k) {
                    vst1q_s16(wp + k * 8, vqaddq_s16(wv[k], vqrdmulhq_s16(xv[k], verr)));
                }
            }
            return d;
        }
#endif
        int d = predict<ACTIVE_MODELS>(cx, inputs);
        update<ACTIVE_MODELS>(bit, inputs);
        return d;
    }

    inline void prefetch_row(int cx) const noexcept {
        const uint8_t *w = reinterpret_cast<const uint8_t *>(&weights_[(size_t)cx * NUM_MODELS]);
        __builtin_prefetch(w, 0, 3);
        __builtin_prefetch(w + 64, 0, 3);
    }

    inline void zero_input_weights_from(int first) noexcept {
        if (first >= NUM_MODELS) return;
        const int rows = (int)weights_.size() / NUM_MODELS;
        for (int c = 0; c < rows; ++c) {
            int16_t *w = &weights_[(size_t)c * NUM_MODELS];
            for (int i = first; i < NUM_MODELS; ++i) w[i] = 0;
        }
    }

    inline void seed_input_weight(int lane, int16_t value) noexcept {
        if (lane < 0 || lane >= NUM_MODELS) return;
        const int rows = (int)weights_.size() / NUM_MODELS;
        for (int c = 0; c < rows; ++c) weights_[(size_t)c * NUM_MODELS + lane] = value;
    }

    inline void set_initial_input_weight(int input, int16_t weight) noexcept {
        if (input < 0 || input >= NUM_MODELS) return;
        const int rows = (int)weights_.size() / NUM_MODELS;
        for (int c = 0; c < rows; ++c) weights_[(size_t)c * NUM_MODELS + input] = weight;
    }

#if PIPR_NEON
    template <int CHUNKS>
    static inline int32_t dot_neon_fixed(const int16_t *inputs, const int16_t *w) noexcept {
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        int k = 0;
        for (; k + 1 < CHUNKS; k += 2) {
            int16x8_t x0 = vld1q_s16(inputs + k * 8);
            int16x8_t w0 = vld1q_s16(w + k * 8);
            int16x8_t x1 = vld1q_s16(inputs + (k + 1) * 8);
            int16x8_t w1 = vld1q_s16(w + (k + 1) * 8);
            acc0 = vmlal_s16(acc0, vget_low_s16(x0), vget_low_s16(w0));
            acc1 = vmlal_s16(acc1, vget_low_s16(x1), vget_low_s16(w1));
            acc0 = vmlal_s16(acc0, vget_high_s16(x0), vget_high_s16(w0));
            acc1 = vmlal_s16(acc1, vget_high_s16(x1), vget_high_s16(w1));
        }
        if constexpr ((CHUNKS & 1) != 0) {
            int16x8_t xv = vld1q_s16(inputs + (CHUNKS - 1) * 8);
            int16x8_t wv = vld1q_s16(w + (CHUNKS - 1) * 8);
            acc0 = vmlal_s16(acc0, vget_low_s16(xv), vget_low_s16(wv));
            acc0 = vmlal_s16(acc0, vget_high_s16(xv), vget_high_s16(wv));
        }
        return vaddvq_s32(vaddq_s32(acc0, acc1));
    }

    template <int CHUNKS>
    static inline void train_neon_fixed(int16_t *w, const int16_t *inputs, int16_t err16, uint32_t nonzero_mask) noexcept {
        int16x8_t verr = vdupq_n_s16(err16);
        for (int k = 0; k < CHUNKS; ++k) {
            (void)nonzero_mask;
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t dv = vqrdmulhq_s16(xv, verr);
            int16x8_t wv = vld1q_s16(w + k * 8);
            wv = vqaddq_s16(wv, dv);
            vst1q_s16(w + k * 8, wv);
        }
    }
#endif

    template <int ACTIVE_MODELS>
    inline int predict(int cx, const int16_t *inputs) noexcept {
        static_assert(ACTIVE_MODELS > 0 && ACTIVE_MODELS <= NUM_MODELS && (ACTIVE_MODELS % 8) == 0);
        cxt_ = cx;
        const int16_t *w = &weights_[(size_t)cx * NUM_MODELS];
        int32_t sum = 0;
#if PIPR_NEON
        sum = dot_neon_fixed<ACTIVE_MODELS / 8>(inputs, w);
#else
        for (int i = 0; i < ACTIVE_MODELS; ++i) sum += (int32_t)inputs[i] * (int32_t)w[i];
#endif
        int d = sum >> 11;
        if (d < -2048) d = -2048;
        if (d > 2047) d = 2047;
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    template <int ACTIVE_MODELS>
    inline void update(int bit, const int16_t *inputs, uint32_t nonzero_mask = 0xffffffffu) noexcept {
        static_assert(ACTIVE_MODELS > 0 && ACTIVE_MODELS <= NUM_MODELS && (ACTIVE_MODELS % 8) == 0);
#if FUS_USE_ADAPTIVE_LR
        uint8_t &c = cnt_[cxt_];
        int32_t lr = (G_TAB.mixer_lr[c] * lr_percent_) / 100;
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)last_p16_) * lr) >> 16;
        if (err32 == 0) return;
        int16_t err16 = (int16_t)std::clamp(err32, -32767, 32767);
        int16_t *w = &weights_[(size_t)cxt_ * NUM_MODELS];
#if FUS_USE_RMSPROP
        if (use_rmsprop_) {
            const int base = cxt_ * NUM_MODELS;
            bool refresh = true;
            if constexpr (FUS_RMSPROP_STRIDE != 1) {
                uint8_t tick = precond_ticks_[cxt_];
                precond_ticks_[cxt_] = uint8_t(tick + 1);
                refresh = (tick % FUS_RMSPROP_STRIDE) == 0;
            }
            rmsprop::train_update<ACTIVE_MODELS>(w, &power_[base], &inv_cache_[base], inputs, err16, refresh);
            return;
        }
#endif
#if PIPR_NEON
        train_neon_fixed<ACTIVE_MODELS / 8>(w, inputs, err16, nonzero_mask);
#else
        for (int i = 0; i < ACTIVE_MODELS; ++i) {
            int32_t delta = ((int32_t)inputs[i] * err16 + 16384) >> 15;
            w[i] = (int16_t)std::clamp<int32_t>((int32_t)w[i] + delta, -32768, 32767);
        }
#endif
#else
        int32_t err = ((bit ? 65536 : 0) - (int32_t)last_p16_) >> lr_shift_;
        if (err == 0) return;
        int16_t *w = &weights_[(size_t)cxt_ * NUM_MODELS];
#if FUS_USE_RMSPROP
        if (use_rmsprop_) {
            const int base = cxt_ * NUM_MODELS;
            bool refresh = true;
            if constexpr (FUS_RMSPROP_STRIDE != 1) {
                uint8_t tick = precond_ticks_[cxt_];
                precond_ticks_[cxt_] = uint8_t(tick + 1);
                refresh = (tick % FUS_RMSPROP_STRIDE) == 0;
            }
            rmsprop::train_update<ACTIVE_MODELS>(w, &power_[base], &inv_cache_[base], inputs, err, refresh);
            return;
        }
#endif
#if PIPR_NEON
        int32x4_t verr = vdupq_n_s32(err);
        for (int k = 0; k < ACTIVE_MODELS / 8; ++k) {
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            int16x8_t wv = vld1q_s16(w + k * 8);
            int32x4_t lo = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_low_s16(xv)), verr), 10);
            int32x4_t hi = vshrq_n_s32(vmulq_s32(vmovl_s16(vget_high_s16(xv)), verr), 10);
            int16x8_t delta = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
            wv = vqaddq_s16(wv, delta);
            vst1q_s16(w + k * 8, wv);
        }
#else
        for (int i = 0; i < ACTIVE_MODELS; ++i) {
            int32_t delta = ((int32_t)inputs[i] * err) >> 10;
            int32_t nw = (int32_t)w[i] + delta;
            if (nw < -32768) nw = -32768;
            if (nw > 32767) nw = 32767;
            w[i] = (int16_t)nw;
        }
#endif
#endif
    }

    // Update four independent non-RMSProp mixers while sharing each input-vector
    // load across all four rows.  The rows and weights are disjoint, and every
    // lane uses the identical saturating NEON recurrence as update(); only the
    // memory/instruction scheduling changes.
    template <int ACTIVE_MODELS>
    static inline void update_batch4_simple(int bit, const int16_t *inputs, uint32_t nonzero_mask,
                                            Mixer *m0, Mixer *m1, Mixer *m2, Mixer *m3) noexcept {
#if FUS_USE_ADAPTIVE_LR && PIPR_NEON
        Mixer *ms[4] = {m0, m1, m2, m3};
        int16x8_t verr[4];
        int16_t *ws[4];
        bool live[4];
        for (int j = 0; j < 4; ++j) {
            Mixer *m = ms[j];
            uint8_t &c = m->cnt_[m->cxt_];
            int32_t lr = (G_TAB.mixer_lr[c] * m->lr_percent_) / 100;
            if (c < 255) ++c;
            int32_t err32 = (((bit ? 65536 : 0) - (int32_t)m->last_p16_) * lr) >> 16;
            live[j] = (err32 != 0);
            verr[j] = vdupq_n_s16((int16_t)std::clamp(err32, -32767, 32767));
            ws[j] = &m->weights_[(size_t)m->cxt_ * NUM_MODELS];
        }
        for (int k = 0; k < ACTIVE_MODELS / 8; ++k) {
            (void)nonzero_mask;
            int16x8_t xv = vld1q_s16(inputs + k * 8);
            for (int j = 0; j < 4; ++j) {
                if (!live[j]) continue;
                int16x8_t dv = vqrdmulhq_s16(xv, verr[j]);
                int16_t *w = ws[j] + k * 8;
                vst1q_s16(w, vqaddq_s16(vld1q_s16(w), dv));
            }
        }
#else
        m0->update<ACTIVE_MODELS>(bit, inputs, nonzero_mask);
        m1->update<ACTIVE_MODELS>(bit, inputs, nonzero_mask);
        m2->update<ACTIVE_MODELS>(bit, inputs, nonzero_mask);
        m3->update<ACTIVE_MODELS>(bit, inputs, nonzero_mask);
#endif
    }

private:
    [[maybe_unused]] int lr_shift_;
    int lr_percent_ = 100;
    bool use_rmsprop_ = true;
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
    std::vector<int16_t> weights_;
    std::vector<uint8_t> cnt_;
#if FUS_USE_RMSPROP
    std::vector<uint32_t> power_;
    std::vector<uint32_t> inv_cache_;
    std::vector<uint8_t> precond_ticks_;
#endif
};

// Second-stage learned meta-mixer. Lanes 0..2 blend the three orthogonal
// first-stage mixers, lane 3 is a raw-match residual, and lane 7 is a bias.
class MetaMixer8 {
public:
    explicit MetaMixer8(int num_contexts, bool six_inputs = true)
        : weights_(num_contexts * 8, 0), cnt_(num_contexts, 0) {
        for (int c = 0; c < num_contexts; ++c) {
            int16_t *w = &weights_[c * 8];
            if (six_inputs) {
                // CMTurbo's balanced six-way initialization (sum = 2048 in Q11).
                w[0] = 360; w[1] = 360; w[2] = 340;
                w[3] = 320; w[4] = 340; w[5] = 328;
            } else {
                w[0] = 680;
                w[1] = 680;
                w[2] = 688;
            }
        }
    }

    inline int predict(int cx, const int16_t *in) noexcept {
        cxt_ = cx;
        const int16_t *w = &weights_[cx * 8];
        int32_t sum = 0;
#if PIPR_NEON
        int16x8_t xv = vld1q_s16(in);
        last_x_ = xv;
        int16x8_t wv = vld1q_s16(w);
        int32x4_t acc = vmull_s16(vget_low_s16(xv), vget_low_s16(wv));
        acc = vmlal_s16(acc, vget_high_s16(xv), vget_high_s16(wv));
        sum = vaddvq_s32(acc);
#else
        std::memcpy(last_x_, in, sizeof(last_x_));
        for (int i = 0; i < 8; ++i) sum += (int32_t)in[i] * (int32_t)w[i];
#endif
        int d = std::clamp(sum >> 11, -2048, 2047);
        last_p16_ = G_TAB.squash(d);
        return d;
    }

    inline void update(int bit) noexcept {
        uint8_t &c = cnt_[cxt_];
        int32_t lr = G_TAB.meta_lr[c];
        if (c < 255) ++c;
        int32_t err32 = (((bit ? 65536 : 0) - (int32_t)last_p16_) * lr) >> 16;
        if (err32 == 0) return;
        int16_t err16 = (int16_t)std::clamp(err32, -32767, 32767);
        int16_t *w = &weights_[cxt_ * 8];
#if PIPR_NEON
        int16x8_t verr = vdupq_n_s16(err16);
        vst1q_s16(w, vqaddq_s16(vld1q_s16(w), vqrdmulhq_s16(last_x_, verr)));
#else
        for (int i = 0; i < 8; ++i) {
            int32_t delta = ((int32_t)last_x_[i] * err16 + 16384) >> 15;
            w[i] = (int16_t)std::clamp<int32_t>((int32_t)w[i] + delta, -32768, 32767);
        }
#endif
    }

    inline uint16_t last_p16() const noexcept { return last_p16_; }

private:
    int cxt_ = 0;
    uint16_t last_p16_ = 32768;
#if PIPR_NEON
    int16x8_t last_x_{};
#else
    int16_t last_x_[8] = {};
#endif
    std::vector<int16_t> weights_;
    std::vector<uint8_t> cnt_;
};

class APM {
public:
    explicit APM(int num_contexts, int rate = 7)
        : rate_(rate), t_(num_contexts * 33) {
        for (int c = 0; c < num_contexts; ++c) {
            for (int j = 0; j < 33; ++j) {
                int d = (j - 16) * 128;
#if FUS_USE_ADAPTIVE_APM
                // 24-bit probability in the high bits plus an 8-bit adaptation count.
                t_[c * 33 + j] = ((uint32_t)G_TAB.squash(d) << 16) | 8u;
#else
                t_[c * 33 + j] = (uint32_t)G_TAB.squash(d) << 16;
#endif
            }
        }
    }

    inline uint16_t p(int d, int cx) noexcept {
        int x = std::clamp(d + 2048, 0, 4095);
        int bin = x >> 7;
        int wt = x & 127;
        idx_ = cx * 33 + bin;
        last_a_ = t_[idx_];
        last_b_ = t_[idx_ + 1];
        uint32_t p0 = last_a_ >> 16;
        uint32_t p1 = last_b_ >> 16;
        uint32_t pr = (uint32_t)((int32_t)p0 + ((((int32_t)p1 - (int32_t)p0) * wt) >> 7));
        return (uint16_t)std::clamp<uint32_t>(pr, 1, 65535);
    }

    inline void update(int bit) noexcept {
#if FUS_USE_ADAPTIVE_APM
        int target = bit ? ((1 << 24) - 1) : 0;
        auto upd = [&](uint32_t &v) {
            uint32_t n = v & 255u;
            uint32_t pr = v >> 8;
            if (n < 255u) ++n;
            int sh = (n < 16u) ? 4 : ((n < 48u) ? 5 : ((n < 128u) ? 6 : 7));
            pr = (uint32_t)((int)pr + ((target - (int)pr) >> sh));
            v = (pr << 8) | n;
        };
        uint32_t a = last_a_;
        uint32_t b = last_b_;
        upd(a);
        upd(b);
        t_[idx_] = a;
        t_[idx_ + 1] = b;
        last_a_ = a;
        last_b_ = b;
#else
        uint32_t target = bit ? 0xFFFFFFFFu : 0u;
        uint32_t a = last_a_;
        uint32_t b = last_b_;
        a += (uint32_t)(((int64_t)target - (int64_t)a) >> rate_);
        b += (uint32_t)(((int64_t)target - (int64_t)b) >> rate_);
        t_[idx_] = a;
        t_[idx_ + 1] = b;
        last_a_ = a;
        last_b_ = b;
#endif
    }

    // Exact encoder-side interpolate+update: read the endpoint pair once,
    // form the pre-update interpolation, then write the pair once.
    inline uint16_t p_update(int d, int cx, int bit) noexcept {
        int x = std::clamp(d + 2048, 0, 4095);
        int bin = x >> 7;
        int wt = x & 127;
        int idx = cx * 33 + bin;
        uint32_t va = t_[idx];
        uint32_t vb = t_[idx + 1];
        uint32_t p0 = va >> 16;
        uint32_t p1 = vb >> 16;
        uint32_t pr = (uint32_t)((int32_t)p0 + ((((int32_t)p1 - (int32_t)p0) * wt) >> 7));
#if FUS_USE_ADAPTIVE_APM
        int target = bit ? ((1 << 24) - 1) : 0;
        auto updv = [&](uint32_t v) -> uint32_t {
            uint32_t n = v & 255u;
            uint32_t q = v >> 8;
            if (n < 255u) ++n;
            int sh = (n < 16u) ? 4 : ((n < 48u) ? 5 : ((n < 128u) ? 6 : 7));
            q = (uint32_t)((int)q + ((target - (int)q) >> sh));
            return (q << 8) | n;
        };
        t_[idx] = updv(va);
        t_[idx + 1] = updv(vb);
#else
        uint32_t target = bit ? 0xFFFFFFFFu : 0u;
        t_[idx] = va + (uint32_t)(((int64_t)target - (int64_t)va) >> rate_);
        t_[idx + 1] = vb + (uint32_t)(((int64_t)target - (int64_t)vb) >> rate_);
#endif
        idx_ = idx;
        last_a_ = t_[idx];
        last_b_ = t_[idx + 1];
        return (uint16_t)std::clamp<uint32_t>(pr, 1, 65535);
    }

private:
    [[maybe_unused]] int rate_;
    int idx_ = 0;
    uint32_t last_a_ = 0;
    uint32_t last_b_ = 0;
    std::vector<uint32_t> t_;
};

inline constexpr std::array<int32_t, 33> SSE_SQUASH_BASE = {
    1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047,
    2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085,
    4089, 4092, 4093, 4094,
};

constexpr int sse_squash12(int d) noexcept {
    if (d > 2047) return 4095;
    if (d < -2047) return 0;
    int w = d & 127;
    int i = (d >> 7) + 16;
    return (SSE_SQUASH_BASE[i] * (128 - w) + SSE_SQUASH_BASE[i + 1] * w + 64) >> 7;
}

constexpr std::array<int16_t, 4096> make_sse_stretch12() {
    std::array<int16_t, 4096> t{};
    int pi = 0;
    for (int x = -2047; x <= 2047; ++x) {
        int i = sse_squash12(x);
        while (pi <= i) {
            t[pi] = (int16_t)x;
            ++pi;
        }
    }
    t[4095] = 2047;
    return t;
}

inline constexpr std::array<int16_t, 4096> SSE_STRETCH12 = make_sse_stretch12();

constexpr std::array<uint32_t, 1024> make_sse_apm_dt() {
    std::array<uint32_t, 1024> out{};
    for (int i = 0; i < 1024; ++i) out[i] = 16384u / (uint32_t)(i + i + 3);
    return out;
}

inline constexpr std::array<uint32_t, 1024> SSE_APM_DT = make_sse_apm_dt();

static_assert(sse_squash12(-2047) == 1);
static_assert(sse_squash12(-256) == 1101);
static_assert(sse_squash12(0) == 2047);
static_assert(sse_squash12(256) == 2994);
static_assert(sse_squash12(2048) == 4095);

static inline uint32_t paq_hash2(uint8_t aa, uint8_t bb) noexcept {
    uint32_t a = aa, b = bb;
    uint32_t h = a * 200002979u + b * 30005491u +
                 0xffffffffu * 50004239u +
                 0xffffffffu * 70004807u +
                 0xffffffffu * 110002499u;
    return h ^ (h >> 9) ^ (a >> 2) ^ (b >> 3) ^
           (0xffffffffu >> 4) ^ (0xffffffffu >> 5) ^ (0xffffffffu >> 6);
}

static inline uint32_t paq_hash3(uint8_t aa, uint8_t bb, uint8_t cc) noexcept {
    uint32_t a = aa, b = bb, c = cc;
    uint32_t h = a * 200002979u + b * 30005491u + c * 50004239u +
                 0xffffffffu * 70004807u +
                 0xffffffffu * 110002499u;
    return h ^ (h >> 9) ^ (a >> 2) ^ (b >> 3) ^ (c >> 4) ^
           (0xffffffffu >> 5) ^ (0xffffffffu >> 6);
}

class BitApmPaq {
public:
    BitApmPaq(int contexts, int nodes, bool paq_q4, int limit)
        : nodes_(nodes), paq_q4_(paq_q4), limit_((uint32_t)limit),
          table_((size_t)contexts * (size_t)nodes) {
        for (int c = 0; c < contexts; ++c) {
            for (int j = 0; j < nodes; ++j) {
                int x;
                if (paq_q4) {
                    x = -2048 + 256 * j;
                } else {
                    x = ((j * 2 + 1) * 4096) / (2 * nodes) - 2048;
                }
                table_[(size_t)c * (size_t)nodes + (size_t)j] =
                    ((uint32_t)sse_squash12(x) << 20) + 6u;
            }
        }
    }

    inline int predict(int x, int cxt) noexcept {
        int scaled = (x + 2048) * (paq_q4_ ? 16 : (nodes_ - 1));
        uint32_t wt = (uint32_t)(scaled & 4095);
        int slot = scaled >> 12;
        if (slot > nodes_ - 2) slot = nodes_ - 2;
        size_t base = (size_t)cxt * (size_t)nodes_ + (size_t)slot;
        uint64_t a = table_[base] >> 13;
        uint64_t b = table_[base + 1] >> 13;
        int out = (int)((a * (uint64_t)(4096u - wt) + b * (uint64_t)wt) >> 19);
        last_ = base + (size_t)(wt >> 11);
        last_v_ = table_[last_];
        active_ = true;
        return out;
    }

    inline void update(int bit) noexcept {
        if (!active_) return;
        size_t idx = last_;
        uint32_t p0 = last_v_;
        uint32_t n = p0 & 1023u;
        uint32_t pr = p0 >> 10;
        if (n < limit_) {
            p0 += 1u;
        } else {
            p0 = (p0 & 0xfffffc00u) | limit_;
        }
        uint32_t target = bit ? (1u << 22) : 0u;
        uint32_t dt = SSE_APM_DT[n];
        int32_t diff = (int32_t)(target - pr);
        diff >>= 3;
        uint32_t delta = (uint32_t)diff * dt;
        p0 += delta & 0xfffffc00u;
        table_[idx] = p0;
        last_v_ = p0;
        active_ = false;
    }

    inline void prefetch_row(int cxt) const noexcept {
        const uint32_t *row = table_.data() + (size_t)cxt * (size_t)nodes_;
        __builtin_prefetch(row, 0, 3);
        __builtin_prefetch((const char *)row + 64, 0, 3);
    }

    size_t memory_bytes() const noexcept { return table_.size() * sizeof(uint32_t); }

private:
    int nodes_;
    bool paq_q4_;
    uint32_t limit_;
    size_t last_ = 0;
    uint32_t last_v_ = 0;
    bool active_ = false;
    std::vector<uint32_t> table_;
};

class BitSseCascade {
public:
    explicit BitSseCascade(int scale_shift = 0)
        : w1_(FUS_SSE_W1 + scale_shift),
          w2_(FUS_SSE_W2 + scale_shift),
          w3_(FUS_SSE_W3 + scale_shift),
          w4_(15 + scale_shift),
          mask1_((1u << w1_) - 1u),
          mask2_((1u << w2_) - 1u),
          mask3_((1u << w3_) - 1u),
          mask4_((1u << w4_) - 1u) {
#if FUS_SSE_STAGE0
        apms_.emplace_back(256, 18, false, 1023);
        apms_.emplace_back(256, 20, false, 1023);
        apms_.emplace_back(256, 24, false, 1023);
#endif
        static_assert(FUS_SSE_W1 >= 6 && FUS_SSE_W1 <= 16);
        static_assert(FUS_SSE_W2 >= 6 && FUS_SSE_W2 <= 16);
        static_assert(FUS_SSE_W3 >= 6 && FUS_SSE_W3 <= 16);
        cascade_apms_.emplace_back(1 << w1_, 17, true, 1023);
        cascade_apms_.emplace_back(1 << w2_, 17, true, 1023);
        cascade_apms_.emplace_back(1 << w3_, 17, true, 1023);
#if FUS_SSE_FOURTH
        cascade_apms_.emplace_back(1 << w4_, 17, true, 1023);
#endif
    }

    inline int predict(int pr, int node, uint32_t prev1_hi, uint32_t hash2, uint32_t hash3,
                       uint32_t key4, uint32_t bankbit, int match_bucket) noexcept {
        int pin = std::clamp(pr, 1, 4094);
        int pcur = pin;
#if FUS_SSE_STAGE0
        static constexpr int weights[3] = {1, 2, 1};
        int x = SSE_STRETCH12[pin];
        int acc = 0;
        for (int i = 0; i < 3; ++i) acc += apms_[i].predict(x, node) * weights[i];
        int pavg = (acc + 2) / 4;
        pcur = (pavg * 15 + pin + 8) / 16;
#endif

        int xcur = SSE_STRETCH12[std::clamp(pcur, 1, 4094)];
        uint32_t nnode = (uint32_t)node;
        const uint32_t mask1 = mask1_;
        const uint32_t mask2 = mask2_;
        const uint32_t mask3 = mask3_;
        uint32_t bank1 = bankbit;
        uint32_t bank2 = bankbit;
        uint32_t bank3 = bankbit;
        uint32_t bank4 = bankbit;
#if FUS_SSE_CTX_MODE == 6
        bank2 = bank3 = bank4 = 0;
#elif FUS_SSE_CTX_MODE == 7
        bank1 = 0;
#elif FUS_SSE_CTX_MODE == 8
        bank1 = bank2 = bank3 = 0;
#elif FUS_SSE_CTX_MODE == 9
        bank2 = bank3 = 0;
#endif
        uint32_t c1 = ((nnode | prev1_hi) ^ bank1) & mask1;
        int p1 = cascade_apms_[0].predict(xcur, (int)c1);
        uint32_t c2 = ((nnode ^ hash2) ^ bank2) & mask2;
        int p2 = cascade_apms_[1].predict(xcur, (int)c2);
        uint32_t c3 = ((nnode ^ hash3) ^ bank3) & mask3;
        int p3 = cascade_apms_[2].predict(xcur, (int)c3);
#if FUS_SSE_FOURTH
        const uint32_t mask4 = mask4_;
#if FUS_SSE_FOURTH == 1
        uint32_t key = hash2 ^ ((uint32_t)(match_bucket + 1) * 0x9e3779u);
#elif FUS_SSE_FOURTH == 2
        uint32_t key = key4;
        (void)match_bucket;
#else
        uint32_t key = (uint32_t)match_bucket ^ key4;
#endif
        uint32_t c4 = ((nnode ^ key) ^ bank4) & mask4;
        int p4 = cascade_apms_[3].predict(xcur, (int)c4);
        static_assert(FUS_SSE_FOURTH_W >= 1 && FUS_SSE_FOURTH_W <= 4);
        constexpr int fw = FUS_SSE_FOURTH_W;
        constexpr int cw1 = FUS_SSE_CW1, cw2 = FUS_SSE_CW2, cw3 = FUS_SSE_CW3;
        constexpr int fsum = cw1 + cw2 + cw3 + fw;
        pcur = (cw1 * p1 + cw2 * p2 + cw3 * p3 + fw * p4 + fsum / 2) / fsum;
#else
        (void)key4;
        (void)match_bucket;
        pcur = (p1 + 2 * p2 + p3 + 2) / 4;
#endif
        return pcur;
    }

    inline void prefetch_rows(int node, uint32_t prev1_hi, uint32_t hash2, uint32_t hash3,
                              uint32_t key4, uint32_t bankbit, int match_bucket) const noexcept {
        uint32_t nnode = (uint32_t)node;
        const uint32_t mask1 = mask1_;
        const uint32_t mask2 = mask2_;
        const uint32_t mask3 = mask3_;
        uint32_t bank1 = bankbit;
        uint32_t bank2 = bankbit;
        uint32_t bank3 = bankbit;
        uint32_t bank4 = bankbit;
#if FUS_SSE_CTX_MODE == 6
        bank2 = bank3 = bank4 = 0;
#elif FUS_SSE_CTX_MODE == 7
        bank1 = 0;
#elif FUS_SSE_CTX_MODE == 8
        bank1 = bank2 = bank3 = 0;
#elif FUS_SSE_CTX_MODE == 9
        bank2 = bank3 = 0;
#endif
        cascade_apms_[0].prefetch_row((int)(((nnode | prev1_hi) ^ bank1) & mask1));
        cascade_apms_[1].prefetch_row((int)(((nnode ^ hash2) ^ bank2) & mask2));
        cascade_apms_[2].prefetch_row((int)(((nnode ^ hash3) ^ bank3) & mask3));
#if FUS_SSE_FOURTH
        const uint32_t mask4 = mask4_;
#if FUS_SSE_FOURTH == 1
        uint32_t key = hash2 ^ ((uint32_t)(match_bucket + 1) * 0x9e3779u);
#elif FUS_SSE_FOURTH == 2
        uint32_t key = key4;
        (void)match_bucket;
#else
        uint32_t key = (uint32_t)match_bucket ^ key4;
#endif
        cascade_apms_[3].prefetch_row((int)(((nnode ^ key) ^ bank4) & mask4));
#else
        (void)key4;
        (void)match_bucket;
#endif
    }

    inline void update(int bit) noexcept {
        for (auto &apm : apms_) apm.update(bit);
        for (auto &apm : cascade_apms_) apm.update(bit);
    }

    size_t memory_bytes() const noexcept {
        size_t out = 0;
        for (const auto &apm : apms_) out += apm.memory_bytes();
        for (const auto &apm : cascade_apms_) out += apm.memory_bytes();
        return out;
    }

private:
    int w1_ = FUS_SSE_W1;
    int w2_ = FUS_SSE_W2;
    int w3_ = FUS_SSE_W3;
    int w4_ = 15;
    uint32_t mask1_ = (1u << FUS_SSE_W1) - 1u;
    uint32_t mask2_ = (1u << FUS_SSE_W2) - 1u;
    uint32_t mask3_ = (1u << FUS_SSE_W3) - 1u;
    uint32_t mask4_ = (1u << 15) - 1u;
    std::vector<BitApmPaq> apms_;
    std::vector<BitApmPaq> cascade_apms_;
};

static inline int sse_pin_from_p16(uint32_t p16) noexcept {
#if FUS_SSE_PIN_MODE == 1
    int q = (int)((p16 + 8u) >> 4);
#elif FUS_SSE_PIN_MODE == 2
    int q = (int)(((uint64_t)p16 * 4095u + 32767u) / 65535u);
#else
    int q = (int)(p16 >> 4);
#endif
    return std::clamp(q, 1, 4094);
}

static inline uint16_t sse_q12_to_p16(int q12) noexcept {
#if FUS_SSE_OUT_MODE == 1
    return (uint16_t)std::clamp((q12 << 4) + 8, 1, 65535);
#elif FUS_SSE_OUT_MODE == 2
    return (uint16_t)std::clamp((int)(((uint32_t)q12 * 65535u + 2047u) / 4095u), 1, 65535);
#else
    return (uint16_t)std::clamp(q12 << 4, 1, 65535);
#endif
}

class RangeEncoder {
public:
    explicit RangeEncoder(std::vector<uint8_t> &out) : out_(out) {}

    inline void encode(int bit, uint16_t p16) noexcept {
#ifdef PIPR_COST_DUMP
        { double pp = (p16 + 0.5) / 65536.0; g_cost_acc += -std::log2(bit ? pp : 1.0 - pp); }
#endif
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        if (bit) {
            x2_ = xmid;
        } else {
            x1_ = xmid + 1;
        }
        while (((x1_ ^ x2_) & 0xFF000000u) == 0u) {
            out_.push_back((uint8_t)(x2_ >> 24));
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xFFu;
        }
    }

    void finish() {
        out_.push_back((uint8_t)(x1_ >> 24));
        out_.push_back((uint8_t)(x1_ >> 16));
        out_.push_back((uint8_t)(x1_ >> 8));
        out_.push_back((uint8_t)(x1_));
    }

private:
    std::vector<uint8_t> &out_;
    uint32_t x1_ = 0;
    uint32_t x2_ = 0xFFFFFFFFu;
};

class RangeDecoder {
public:
    static constexpr size_t MIN_STREAM_BYTES = 4;
    static constexpr size_t MAX_OVERREAD_BYTES = 0;

    RangeDecoder(const uint8_t *data, size_t len) : data_(data), len_(len) {
        if (len < MIN_STREAM_BYTES) eof_error_ = true;
        for (int i = 0; i < 4; ++i) {
            x_ = (x_ << 8) | read_byte();
        }
    }

    inline int decode(uint16_t p16) noexcept {
        uint32_t xmid = x1_ + (uint32_t)(((uint64_t)(x2_ - x1_) * p16) >> 16);
        int bit = (x_ <= xmid) ? 1 : 0;
        if (bit) {
            x2_ = xmid;
        } else {
            x1_ = xmid + 1;
        }
        while (((x1_ ^ x2_) & 0xFF000000u) == 0u) {
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xFFu;
            x_ = (x_ << 8) | read_byte();
        }
        return bit;
    }

    bool eof_error() const noexcept { return eof_error_; }
    size_t pos() const noexcept { return pos_; }
    size_t overread_bytes() const noexcept { return overread_bytes_; }
    bool finished_exactly() const noexcept {
        return !eof_error_ && pos_ == len_ && len_ >= MIN_STREAM_BYTES && x_ == x1_;
    }

private:
    inline uint8_t read_byte() noexcept {
        if (pos_ < len_) return data_[pos_++];
        ++overread_bytes_;
        if (overread_bytes_ > MAX_OVERREAD_BYTES) eof_error_ = true;
        return 0;
    }

    const uint8_t *data_;
    size_t len_;
    size_t pos_ = 0;
    size_t overread_bytes_ = 0;
    bool eof_error_ = false;
    uint32_t x1_ = 0;
    uint32_t x2_ = 0xFFFFFFFFu;
    uint32_t x_ = 0;
};

// ---------------------------------------------------------------------------
// Dynamic Reversible Dictionary with Adaptive 8-Way Prefix Folding!
// Roles (in transformed byte stream):
//   0: literal byte
//   1: ESC (followed by 1 literal byte)
//   2: 1-byte token (dict1[idx])
//   3..10: 2-byte prefix for modifier m = role - 3 (followed by b2 -> stem id = p*256 + b2):
//     mod 0 (role 3): bare stem:          dict2[id]
//     mod 1 (role 4): space + stem:       ' ' + dict2[id]
//     mod 2 (role 5): Cap(stem):          upper(s[0]) + s[1..]
//     mod 3 (role 6): space + Cap(stem):  ' ' + upper(s[0]) + s[1..]
//     mod 4 (role 7): '_' + stem:         '_' + dict2[id]
//     mod 5 (role 8): '.' + stem:         '.' + dict2[id]
//     mod 6 (role 9): '(' + stem:         '(' + dict2[id]
//     mod 7 (role 10): '.' + Cap(stem):   '.' + upper(s[0]) + s[1..]
// ---------------------------------------------------------------------------
static constexpr int NUM_MODS = 8;

struct DynDict {
    bool active = false;
    bool has_esc = false;
    uint8_t esc_byte = 0;

    std::array<uint8_t, 256> role{};
    std::array<uint8_t, 256> code_idx{};

    std::vector<uint8_t> codes1;
    std::array<std::vector<uint8_t>, NUM_MODS> mod_prefixes; // each size 0 or p2
    std::vector<std::string> dict1;
    std::vector<std::string> dict2;
    size_t p2 = 0;

    struct TokMeta {
        uint8_t first_byte = 0;
        uint8_t last_byte = 0;
        uint8_t last_nl = 0;
        uint8_t nl_col = 0;
        uint8_t len = 0;
        uint32_t stem_hash = 0;
    };
    std::vector<TokMeta> meta1;
    std::vector<TokMeta> meta2;

    void build_tables() {
        role.fill(0);
        code_idx.fill(0);
        p2 = mod_prefixes[0].size();
        if (has_esc) role[esc_byte] = 1;
        for (size_t i = 0; i < codes1.size(); ++i) {
            role[codes1[i]] = 2;
            code_idx[codes1[i]] = (uint8_t)i;
        }
        for (int m = 0; m < NUM_MODS; ++m) {
            for (size_t i = 0; i < mod_prefixes[m].size(); ++i) {
                role[mod_prefixes[m][i]] = (uint8_t)(3 + m);
                code_idx[mod_prefixes[m][i]] = (uint8_t)i;
            }
        }
        auto make_meta = [](const std::string &s) -> TokMeta {
            TokMeta tm;
            if (!s.empty()) {
                tm.first_byte = (uint8_t)s.front();
                tm.last_byte = (uint8_t)s.back();
                tm.len = (uint8_t)std::min<size_t>(s.size(), 255);
                size_t nl = s.rfind('\n');
                if (nl != std::string::npos) {
                    tm.last_nl = 1;
                    tm.nl_col = (uint8_t)std::min<size_t>(s.size() - 1 - nl, 255);
                } else {
                    tm.last_nl = 0;
                    tm.nl_col = tm.len;
                }
                size_t st = 0;
                if (s.size() > 1 && (s[0] == ' ' || s[0] == '_' || s[0] == '.' || s[0] == '(')) st = 1;
                uint64_t h = 0xcbf29ce484222325ULL;
                for (size_t k = st; k < s.size(); ++k) {
                    uint8_t c = (uint8_t)s[k];
                    if (c >= 'A' && c <= 'Z') c += 32;
                    h ^= c;
                    h *= 0x100000001b3ULL;
                }
                tm.stem_hash = (uint32_t)(h ^ (h >> 32));
            }
            return tm;
        };
        meta1.resize(dict1.size());
        for (size_t i = 0; i < dict1.size(); ++i) meta1[i] = make_meta(dict1[i]);
        meta2.resize(dict2.size());
        for (size_t i = 0; i < dict2.size(); ++i) meta2[i] = make_meta(dict2[i]);
    }
};


#if FUS_PPMD_ENABLE
struct PpmdTreePaths {
    uint16_t p[256][9];
    constexpr PpmdTreePaths() : p{} {
        for (int s = 0; s < 256; ++s) {
            unsigned node = 256u + (unsigned)s;
            for (int j = 0; j < 9; ++j) {
                p[s][j] = (uint16_t)node;
                node >>= 1;
            }
        }
    }
};
inline constexpr PpmdTreePaths PPMD_PATHS{};

struct PpmdBitTree {
    alignas(64) double t[512] = {};
    double uniform = 1.0 / 256.0;

    inline void clear() noexcept {
#if FUS_PPMD_FULLTREE
        // Full-tree construction overwrites every internal node.  Only leaves
        // occupied during the preceding byte need zeroing.
        for (int i = 0; i < nactive; ++i) t[256 + active[i]] = 0.0;
        nactive = 0;
#else
        // Only nodes touched by the preceding byte need clearing.  Positive
        // cascade mass can never cancel back to an exact zero, so zero is a
        // sound first-touch marker and the full 4KiB sweep is avoided.
        for (int i = 0; i < ntouched; ++i) t[touched[i]] = 0.0;
        ntouched = 0;
#endif
    }

    inline void set_leaf(uint8_t sym, double v) noexcept {
        t[256u + sym] = v;
        active[nactive++] = sym;
    }

    // Rebuild all internal nodes once per byte.  Each level is a contiguous
    // vectorizable loop; across the seven levels this is the classic 255-add
    // binary byte tree rather than eight repeated 256-bin scans.
    inline void build() noexcept {
#if PIPR_NEON
        for (int width = 128; width >= 4; width >>= 1) {
            for (int i = 0; i < width; i += 4) {
                const unsigned node = (unsigned)(width + i);
                float64x2x2_t x0 = vld2q_f64(t + node * 2);
                float64x2x2_t x1 = vld2q_f64(t + node * 2 + 4);
                vst1q_f64(t + node, vaddq_f64(x0.val[0], x0.val[1]));
                vst1q_f64(t + node + 2, vaddq_f64(x1.val[0], x1.val[1]));
            }
        }
        for (int width = 2; width >= 1; width >>= 1) {
            for (int i = 0; i < width; ++i) {
                const unsigned node = (unsigned)(width + i);
                t[node] = t[node * 2] + t[node * 2 + 1];
            }
        }
#else
        for (int width = 128; width >= 1; width >>= 1) {
            for (int i = 0; i < width; ++i) {
                const unsigned node = (unsigned)(width + i);
                t[node] = t[node * 2] + t[node * 2 + 1];
            }
        }
#endif
    }

    inline void add(uint8_t sym, double v) noexcept {
        const uint16_t *path = PPMD_PATHS.p[sym];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const unsigned node = path[j];
            if (v != 0.0 && t[node] == 0.0) touched[ntouched++] = (uint16_t)node;
            t[node] += v;
        }
    }

    uint16_t touched[512] = {};
    int ntouched = 0;
    uint8_t active[256] = {};
    int nactive = 0;

    inline int bit_p12(int bit_idx, int c0) const noexcept {
        const int child_len = 1 << (7 - bit_idx);
        const double u = uniform * (double)child_len;
        const double z = t[(unsigned)c0 * 2u] + u;
        const double o = t[(unsigned)c0 * 2u + 1u] + u;
        const double tot = z + o;
        if (tot <= 1e-15) return 2048;
        const int r = (int)(o / tot * 4096.0 + 0.5);
        return std::clamp(r, 1, 4095);
    }
};

// Symbol-wise aggregation of the sparse cascade levels.  High-order suffixes
// very often predict the same continuation byte; coalescing those weights once
// cuts the number of leaf-to-root tree walks while staying exactly causal.
struct PpmdWeightAcc {
    alignas(64) double w[256] = {};
    uint8_t seen[256];
    uint8_t list[256];
    int n = 0;

    PpmdWeightAcc() {
        std::memset(seen, 0xff, sizeof(seen));
    }

    inline void add(uint8_t sym, double v) noexcept {
        if (seen[sym] == 0xff) {
            seen[sym] = 1;
            list[n++] = sym;
            w[sym] = v;
        } else {
            w[sym] += v;
        }
    }

    inline void flush(PpmdBitTree &tree) noexcept {
#if FUS_PPMD_FULLTREE
        for (int i = 0; i < n; ++i) {
            const uint8_t sym = list[i];
            tree.set_leaf(sym, w[sym]);
            seen[sym] = 0xff;
        }
        tree.build();
#else
        for (int i = 0; i < n; ++i) {
            const uint8_t sym = list[i];
            tree.add(sym, w[sym]);
            seen[sym] = 0xff;
        }
#endif
        n = 0;
    }
};

static inline bool ppmd_excl_test(const uint64_t excl[4], uint8_t sym) noexcept {
#if FUS_PPMD_PRED_EXCL
    return (excl[sym >> 6] >> (sym & 63)) & 1u;
#else
    (void)excl; (void)sym;
    return false;
#endif
}

static inline void ppmd_excl_set(uint64_t excl[4], uint8_t sym) noexcept {
#if FUS_PPMD_PRED_EXCL
    excl[sym >> 6] |= uint64_t(1) << (sym & 63);
#else
    (void)excl; (void)sym;
#endif
}

[[maybe_unused]] static inline int ppmd_excl_popcount(const uint64_t excl[4]) noexcept {
#if FUS_PPMD_PRED_EXCL
    return __builtin_popcountll(excl[0]) + __builtin_popcountll(excl[1]) +
           __builtin_popcountll(excl[2]) + __builtin_popcountll(excl[3]);
#else
    (void)excl;
    return 0;
#endif
}

[[maybe_unused]] static inline int ppmd_mask_popcount_range(const uint64_t mask[4], int start, int len) noexcept {
#if FUS_PPMD_PRED_EXCL
    int end = start + len;
    int word = start >> 6;
    int count = 0;
    while (start < end) {
        const int off = start & 63;
        const int take = std::min(64 - off, end - start);
        uint64_t bits = mask[word];
        if (off != 0) bits >>= off;
        if (take < 64) bits &= ((uint64_t(1) << take) - 1u);
        count += __builtin_popcountll(bits);
        start += take;
        ++word;
    }
    return count;
#else
    (void)mask; (void)start; (void)len;
    return 0;
#endif
}

// Generalized PPMD symbol mass.  Method D uses (2c-1) per symbol; methods C
// and the legacy lane use c.  The optional deterministic scaling multiplies
// the symbol mass of a unary effective alphabet while leaving escape mass
// unchanged, thereby boosting the singleton continuation in a normalized way.
static inline uint32_t ppmd_sym_weight(uint32_t c, uint32_t qex, uint32_t det_scale = FUS_PPMD_DET_SCALE) noexcept {
    (void)qex;
#if FUS_PPMD_METHOD == 2
    uint32_t w = 2u * c - 1u;
#else
    uint32_t w = c * (uint32_t)FUS_PPMD_ESC_DEN;
#endif
    if (qex == 1) {
        w *= det_scale;
        w += (uint32_t)FUS_PPMD_DET_ADD;
    }
    return w;
}

static inline void ppmd_mass_params(uint32_t ctotal, uint32_t qex,
                                    uint32_t &sym_total, uint32_t &esc,
                                    uint32_t &den, uint32_t det_scale = FUS_PPMD_DET_SCALE,
                                    uint32_t esc_num = FUS_PPMD_ESC_NUM) noexcept {
#if FUS_PPMD_METHOD == 2
    sym_total = 2u * ctotal - qex;
    esc = qex;
#elif FUS_PPMD_METHOD == 1
    sym_total = ctotal;
    esc = qex;
#else
    sym_total = ctotal * (uint32_t)FUS_PPMD_ESC_DEN;
    esc = esc_num * qex;
#endif
    if (qex == 1) {
        sym_total *= det_scale;
        sym_total += (uint32_t)FUS_PPMD_DET_ADD;
    }
    den = sym_total + esc;
}

[[maybe_unused]] static inline uint32_t ppmd_dense_sym_weight(uint32_t c, uint32_t qex) noexcept {
    (void)qex;
#if FUS_PPMD_METHOD_DENSE == 2
    uint32_t w = 2u * c - 1u;
#else
    uint32_t w = c * (uint32_t)FUS_PPMD_ESC_DEN;
#endif
#if FUS_PPMD_DET_SCALE != 1
    if (qex == 1) w *= (uint32_t)FUS_PPMD_DET_SCALE;
#endif
    return w;
}

static inline void ppmd_dense_mass_params(uint32_t ctotal, uint32_t qex,
                                          uint32_t &sym_total, uint32_t &esc,
                                          uint32_t &den) noexcept {
#if FUS_PPMD_METHOD_DENSE == 2
    sym_total = 2u * ctotal - qex;
    esc = qex;
#elif FUS_PPMD_METHOD_DENSE == 1
    sym_total = ctotal;
    esc = qex;
#else
    sym_total = ctotal * (uint32_t)FUS_PPMD_ESC_DEN;
    esc = (uint32_t)FUS_PPMD_ESC_NUM_DENSE * qex;
#endif
#if FUS_PPMD_DET_SCALE != 1
    if (qex == 1) sym_total *= (uint32_t)FUS_PPMD_DET_SCALE;
#endif
    den = sym_total + esc;
}

class PpmdSparseTable {
public:
    // Flat 32-byte row: twelve inline continuations, no linked
    // overflow chain.  This bounds every probe/update scan and keeps the
    // deterministic arena compact at the cost of a larger fixed row.
    struct Row {
        uint32_t tag;
        uint16_t total;
        uint8_t distinct;
        uint8_t n;
        uint8_t eb[12];
        uint8_t ec[12];
    };
    static_assert(sizeof(Row) == 32);
    static constexpr uint8_t COUNT_MAX = 63;

    explicit PpmdSparseTable(uint32_t log2_slots)
        : rows_((size_t(1) << log2_slots) + 8u),
          rowptr_(align_rows(rows_.data())),
          bucket_mask_((size_t(1) << log2_slots) / (size_t)FUS_PPMD_WAYS - 1u) {}


    // Seeded predictor copies must rebind rows to the copied arena.
    PpmdSparseTable(const PpmdSparseTable &o)
        : rows_(o.rows_), rowptr_(align_rows(rows_.data())), bucket_mask_(o.bucket_mask_) {}
    PpmdSparseTable &operator=(const PpmdSparseTable &o) {
        if (this == &o) return *this;
        rows_ = o.rows_; rowptr_ = align_rows(rows_.data()); bucket_mask_ = o.bucket_mask_; return *this;
    }
    PpmdSparseTable(PpmdSparseTable &&o) noexcept
        : rows_(std::move(o.rows_)), rowptr_(align_rows(rows_.data())), bucket_mask_(o.bucket_mask_) {}
    PpmdSparseTable &operator=(PpmdSparseTable &&o) noexcept {
        if (this == &o) return *this;
        rows_ = std::move(o.rows_); rowptr_ = align_rows(rows_.data()); bucket_mask_ = o.bucket_mask_; return *this;
    }

    static inline uint64_t mix_key(uint64_t x) noexcept {
#if FUS_PPMD_FASTHASH
        x ^= x >> 29;
        x *= 0x9e3779b97f4a7c15ULL;
        x ^= x >> 32;
        return x;
#else
        return hash64(x);
#endif
    }

    static inline Row *align_rows(Row *p) noexcept {
        return (Row *)(((uintptr_t)p + 63u) & ~(uintptr_t)63u);
    }

    struct Probe {
        Row *row = nullptr;
        uint64_t hash = 0;
        uint32_t tag = 0;
        bool found = false;
        bool valid = false;
    };

    inline void prefetch_probe(uint64_t key) const noexcept {
        const uint64_t h = mix_key(key);
        const size_t base = (size_t(h) & bucket_mask_) * (size_t)FUS_PPMD_WAYS;
        const char *r = reinterpret_cast<const char *>(rowptr_ + base);
        __builtin_prefetch(r, 0, 3);
        __builtin_prefetch(r + 64, 0, 3);
    }

    inline Probe probe(uint64_t key) noexcept {
        const uint64_t h = mix_key(key);
        const size_t base = (size_t(h) & bucket_mask_) * (size_t)FUS_PPMD_WAYS;
        const uint32_t tag = tag_of(h);
        Row *r = rowptr_ + base;
        Probe out;
        out.hash = h;
        out.tag = tag;
        out.valid = true;
#pragma unroll
        for (int w = 0; w < FUS_PPMD_WAYS; ++w) {
            if (r[w].tag == tag) {
                out.row = r + w;
                out.found = true;
                return out;
            }
        }
        int first_empty = -1;
        int victim = 0;
        uint32_t weakest = UINT32_MAX;
#pragma unroll
        for (int w = 0; w < FUS_PPMD_WAYS; ++w) {
            if (r[w].tag == 0) {
                if (first_empty < 0) first_empty = w;
            } else {
                const uint32_t strength = (uint32_t)r[w].total + (uint32_t)r[w].distinct;
                if (strength < weakest) {
                    weakest = strength;
                    victim = w;
                }
            }
        }
        if (first_empty >= 0) victim = first_empty;
        out.row = r + victim;
        return out;
    }

    inline const Row *find(uint64_t key) noexcept {
        const Probe pr = probe(key);
        return pr.found ? pr.row : nullptr;
    }

    inline Row *materialize(const Probe &pr) noexcept {
        if (pr.found) return pr.row;
        Row *out = pr.row;
        *out = Row{};
        out->tag = pr.tag;
        return out;
    }

    inline Row *find_or_insert(uint64_t key) noexcept {
        return materialize(probe(key));
    }

    inline void increment(Row *row, uint8_t byte, uint8_t seed = 1) noexcept {
        for (int i = 0; i < row->n; ++i) {
            if (row->eb[i] == byte) {
                if (row->ec[i] == COUNT_MAX) {
                    rescale(row);
                    increment(row, byte, seed);
                    return;
                }
                ++row->ec[i];
                ++row->total;
                return;
            }
        }
        if (seed == 0) seed = 1;
        if (row->n < 12) {
            const int i = row->n++;
            row->eb[i] = byte;
            row->ec[i] = seed;
            row->total = (uint16_t)(row->total + seed);
            ++row->distinct;
            return;
        }
#if FUS_PPMD_ROW_REPLACE
        int victim = 0;
        uint32_t weakest = UINT32_MAX;
        for (int i = 0; i < row->n; ++i) {
            if ((uint32_t)row->ec[i] < weakest) {
                weakest = row->ec[i];
                victim = i;
            }
        }
#if FUS_PPMD_ROW_REPLACE == 2
        if (weakest > 2) return;
#endif
        row->total = (uint16_t)(row->total - row->ec[victim]);
        row->eb[victim] = byte;
        row->ec[victim] = seed;
        row->total = (uint16_t)(row->total + seed);
#endif
    }

    static inline bool row_contains(const Row *row, uint8_t byte) noexcept {
        if (!row) return false;
        for (int i = 0; i < row->n; ++i) {
            if (row->eb[i] == byte) return true;
        }
        return false;
    }

    inline void apply(const Row *row, double &mass, PpmdWeightAcc &acc,
                      uint64_t excl[4], double see_escape = -1.0,
                      uint32_t det_scale = FUS_PPMD_DET_SCALE,
                      uint32_t esc_num = FUS_PPMD_ESC_NUM) const noexcept {
        if (!row || row->total == 0) return;
        if (see_escape >= 0.0 && row->distinct == 1 && row->n == 1 &&
            !ppmd_excl_test(excl, row->eb[0])) {
            const double pe = std::clamp(see_escape, 1.0 / 4096.0, 4095.0 / 4096.0);
            acc.add(row->eb[0], mass * (1.0 - pe));
            ppmd_excl_set(excl, row->eb[0]);
            mass *= pe;
            return;
        }
        uint32_t ctotal = 0;
        uint32_t qex = 0;
        for (int i = 0; i < row->n; ++i) {
            if (!ppmd_excl_test(excl, row->eb[i])) {
                ctotal += row->ec[i];
                ++qex;
            }
        }
        if (ctotal == 0 || qex == 0) return;
        uint32_t sym_total = 0, esc = 0, den = 0;
        ppmd_mass_params(ctotal, qex, sym_total, esc, den, det_scale, esc_num);
        const double scale = mass / (double)den;
        for (int i = 0; i < row->n; ++i) {
            const uint8_t sym = row->eb[i];
            if (!ppmd_excl_test(excl, sym)) {
                acc.add(sym, scale * (double)ppmd_sym_weight(row->ec[i], qex, det_scale));
            }
            ppmd_excl_set(excl, sym);
        }
        mass *= (double)esc / (double)den;
    }

private:
    static inline uint32_t tag_of(uint64_t h) noexcept {
        const uint32_t tag = (uint32_t)(h >> 32);
        return tag ? tag : 1u;
    }

    void rescale(Row *row) noexcept {
        uint16_t total = 0;
        uint8_t distinct = 0;
        int write = 0;
        for (int read = 0; read < row->n; ++read) {
            const uint8_t c = (uint8_t)(row->ec[read] >> 1);
            if (c != 0) {
                row->eb[write] = row->eb[read];
                row->ec[write] = c;
                total = (uint16_t)(total + c);
                ++distinct;
                ++write;
            }
        }
        row->n = (uint8_t)write;
        row->total = total;
        row->distinct = distinct;
    }

    std::vector<Row> rows_;
    Row *rowptr_ = nullptr;
    size_t bucket_mask_;
};

class PpmdFastLane {
    using DenseRawCount = uint16_t;
#if FUS_PPMD_DENSE_RAW_EXACT
    using DenseQueryCount = uint16_t;
#elif FUS_PPMD_DENSE_GEN
    using DenseQueryCount = uint32_t;
#else
    using DenseQueryCount = uint16_t;
#endif
public:
    explicit PpmdFastLane(int scale_shift = 0)
        : t3_(scaled_slots(FUS_PPMD_O3_SLOTS, scale_shift)),
          t4_(scaled_slots(FUS_PPMD_O4_SLOTS, scale_shift)),
          t5_(scaled_slots(FUS_PPMD_O5_SLOTS, scale_shift)),
          t6_(scaled_slots(FUS_PPMD_O6_SLOTS, scale_shift)),
          t7_(scaled_slots(FUS_PPMD_O7_SLOTS, scale_shift)),
          t8_(scaled_slots(FUS_PPMD_O8_SLOTS, scale_shift)),
          t10_(scaled_slots(FUS_PPMD_O10_SLOTS, scale_shift)),
          t12_(scaled_slots(FUS_PPMD_O12_SLOTS, scale_shift)),
          d2_index_(65536, 0),
          d2_ct_(scaled_rows2(scale_shift) * 512u, 0),
          d2_total_(scaled_rows2(scale_shift), 0),
          d2_distinct_(scaled_rows2(scale_shift), 0),
          d2_owner_(scaled_rows2(scale_shift), 0),
          rows2_((uint32_t)scaled_rows2(scale_shift))
#if FUS_PPMD_SEE
          , see_(size_t(1) << 18, 0)
#endif
    {
    }

    inline void prepare(uint32_t pos) noexcept {
        tree_.clear();
#if FUS_PPMD_SECOND
        tree_hi_.clear();
#endif
        pr3_ = pr4_ = pr5_ = pr6_ = pr7_ = pr8_ = pr10_ = pr12_ = PpmdSparseTable::Probe{};
        coef2_ = coef1_ = coef0_ = 0.0;
        q2_ = q1_ = nullptr;
        uint64_t excl[4] = {};
        double mass = 1.0;

        // Probe all independent sparse orders before applying the cascade.
        // This exposes their random table accesses to memory-level parallelism;
        // the cascade itself is then a short dependent scalar recurrence.
        if ((FUS_PPMD_ORDER_MASK & (1u << 12)) && pos >= 12) t12_.prefetch_probe(h12_);
        if ((FUS_PPMD_ORDER_MASK & (1u << 10)) && pos >= 10) t10_.prefetch_probe(h10_);
        if ((FUS_PPMD_ORDER_MASK & (1u << 8)) && pos >= 8) t8_.prefetch_probe(key<8>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 7)) && pos >= 7) t7_.prefetch_probe(key<7>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 6)) && pos >= 6) t6_.prefetch_probe(key<6>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 5)) && pos >= 5) t5_.prefetch_probe(key<5>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 4)) && pos >= 4) t4_.prefetch_probe(key<4>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 3)) && pos >= 3) t3_.prefetch_probe(key<3>());

        if ((FUS_PPMD_ORDER_MASK & (1u << 12)) && pos >= 12) pr12_ = t12_.probe(h12_);
        if ((FUS_PPMD_ORDER_MASK & (1u << 10)) && pos >= 10) pr10_ = t10_.probe(h10_);
        if ((FUS_PPMD_ORDER_MASK & (1u << 8)) && pos >= 8) pr8_ = t8_.probe(key<8>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 7)) && pos >= 7) pr7_ = t7_.probe(key<7>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 6)) && pos >= 6) pr6_ = t6_.probe(key<6>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 5)) && pos >= 5) pr5_ = t5_.probe(key<5>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 4)) && pos >= 4) pr4_ = t4_.probe(key<4>());
        if ((FUS_PPMD_ORDER_MASK & (1u << 3)) && pos >= 3) pr3_ = t3_.probe(key<3>());

#if FUS_PPMD_SECOND
        double mass_hi = 1.0;
        uint64_t excl_hi[4] = {};
#if FUS_PPMD_SECOND_MIN_ORDER <= 12
        if (pr12_.valid) apply_probe_hi(t12_, pr12_, mass_hi, excl_hi);
#endif
#if FUS_PPMD_SECOND_MIN_ORDER <= 10
        if (pr10_.valid) apply_probe_hi(t10_, pr10_, mass_hi, excl_hi);
#endif
#if FUS_PPMD_SECOND_MIN_ORDER <= 8
        if (pr8_.valid) apply_probe_hi(t8_, pr8_, mass_hi, excl_hi);
#endif
#if FUS_PPMD_SECOND_MIN_ORDER <= 7
        if (pr7_.valid) apply_probe_hi(t7_, pr7_, mass_hi, excl_hi);
#endif
#if FUS_PPMD_SECOND_MIN_ORDER <= 6
        if (pr6_.valid) apply_probe_hi(t6_, pr6_, mass_hi, excl_hi);
#endif
#if FUS_PPMD_SECOND_MIN_ORDER <= 5
        if (pr5_.valid) apply_probe_hi(t5_, pr5_, mass_hi, excl_hi);
#endif
#if FUS_PPMD_SECOND_MIN_ORDER <= 4
        if (pr4_.valid) apply_probe_hi(t4_, pr4_, mass_hi, excl_hi);
#endif
#if FUS_PPMD_SECOND_MIN_ORDER <= 3
        if (pr3_.valid) apply_probe_hi(t3_, pr3_, mass_hi, excl_hi);
#endif
        acc_hi_.flush(tree_hi_);
#if FUS_PPMD_PRED_EXCL
        std::memcpy(unif_excl_hi_, excl_hi, sizeof(unif_excl_hi_));
        const int nopen_hi = 256 - ppmd_excl_popcount(unif_excl_hi_);
        if (nopen_hi == 0) {
            std::memset(unif_excl_hi_, 0, sizeof(unif_excl_hi_));
            tree_hi_.uniform = mass_hi * (1.0 / 256.0);
        } else {
            tree_hi_.uniform = mass_hi / (double)nopen_hi;
        }
#else
        tree_hi_.uniform = mass_hi * (1.0 / 256.0);
#endif
#endif

        if (pr12_.valid) apply_probe(t12_, pr12_, mass, excl, see_prepare(0, pr12_), FUS_PPMD_DET_SCALE_HI, FUS_PPMD_ESC_NUM_HI);
        if (pr10_.valid) apply_probe(t10_, pr10_, mass, excl, see_prepare(1, pr10_), FUS_PPMD_DET_SCALE_HI, FUS_PPMD_ESC_NUM_HI);
        if (pr8_.valid) apply_probe(t8_, pr8_, mass, excl, see_prepare(2, pr8_), FUS_PPMD_DET_SCALE_HI, FUS_PPMD_ESC_NUM_HI);
        if (pr7_.valid) apply_probe(t7_, pr7_, mass, excl, see_prepare(3, pr7_), FUS_PPMD_DET_SCALE_HI, FUS_PPMD_ESC_NUM_HI);
        if (pr6_.valid) apply_probe(t6_, pr6_, mass, excl, see_prepare(4, pr6_));
        if (pr5_.valid) apply_probe(t5_, pr5_, mass, excl, see_prepare(5, pr5_));
        if (pr4_.valid) apply_probe(t4_, pr4_, mass, excl, see_prepare(6, pr4_));
        high_order_mass_ = 1.0 - mass;
        if (pr3_.valid) apply_probe(t3_, pr3_, mass, excl, see_prepare(7, pr3_));

        // Dense levels are not expanded symbol-by-symbol in the baseline.
        // With prediction exclusion or non-count-proportional PPMD masses,
        // build their generalized per-byte binary weight trees once here; bit
        // queries then remain two aligned child loads per level.
#if FUS_PPMD_DENSE_RAW_EXACT
        if (pos >= 2) {
            const uint32_t ctx = (uint32_t)(ctx8_ & 0xffffu);
            const uint16_t ridp = d2_index_[ctx];
            if (ridp != 0) {
                const uint32_t rid = ridp - 1u;
                q2_ = d2_ct_.data() + (size_t(rid) << 9);
                coef2_ = dense_coef_raw(d2_total_[rid], d2_distinct_[rid], mass);
            }
        }
        if (pos >= 1) {
            const uint32_t c1 = (uint32_t)(ctx8_ & 0xffu);
            q1_ = ct1_ + (size_t(c1) << 9);
            coef1_ = dense_coef_raw(total1_[c1], distinct1_[c1], mass);
        }
        q0_ = ct0_;
        coef0_ = dense_coef_raw(total0_, distinct0_, mass);
#elif FUS_PPMD_DENSE_GEN
        if (pos >= 2) {
            const uint32_t ctx = (uint32_t)(ctx8_ & 0xffffu);
            const uint16_t ridp = d2_index_[ctx];
            if (ridp != 0) {
                const uint32_t rid = ridp - 1u;
                prepare_dense_gen(d2_ct_.data() + (size_t(rid) << 9), g2buf_, true,
                                  mass, coef2_, q2_, excl);
            }
        }
        if (pos >= 1) {
            const uint32_t c1 = (uint32_t)(ctx8_ & 0xffu);
            prepare_dense_gen(ct1_ + (size_t(c1) << 9), g1buf_, true,
                              mass, coef1_, q1_, excl);
        }
        prepare_dense_gen(ct0_, g0buf_, true, mass, coef0_, q0_, excl);
#else
        if (pos >= 2) {
            const uint32_t ctx = (uint32_t)(ctx8_ & 0xffffu);
            const uint16_t ridp = d2_index_[ctx];
            if (ridp != 0) {
                const uint32_t rid = ridp - 1u;
                q2_ = d2_ct_.data() + (size_t(rid) << 9);
                coef2_ = dense_coef(d2_total_[rid], d2_distinct_[rid], mass);
            }
        }
        if (pos >= 1) {
            const uint32_t c1 = (uint32_t)(ctx8_ & 0xffu);
            q1_ = ct1_ + (size_t(c1) << 9);
            coef1_ = dense_coef(total1_[c1], distinct1_[c1], mass);
        }
        q0_ = ct0_;
        coef0_ = dense_coef(total0_, distinct0_, mass);
#endif

        acc_.flush(tree_);
#if FUS_PPMD_PRED_EXCL
        std::memcpy(unif_excl_, excl, sizeof(unif_excl_));
        const int nopen = 256 - ppmd_excl_popcount(unif_excl_);
        if (nopen == 0) {
            // Bounded/victimized tables can theoretically mask the whole alphabet.
            // Keep a deterministic order--1 fallback rather than a zero distribution;
            // this is equivalent to disabling exclusion only for that final uniform tail.
            std::memset(unif_excl_, 0, sizeof(unif_excl_));
            tree_.uniform = mass * (1.0 / 256.0);
        } else {
            tree_.uniform = mass / (double)nopen;
        }
#else
        tree_.uniform = mass * (1.0 / 256.0);
#endif
    }

    inline void update(uint32_t pos, uint8_t byte) noexcept {
#if FUS_PPMD_SEE
        for (int i = 0; i < 8; ++i) {
            if (see_valid_[i]) see_update(i, byte != see_sym_[i]);
        }
#endif
#if FUS_PPMD_PUE_MODE == 0
        if ((FUS_PPMD_ORDER_MASK & (1u << 3)) && pos >= 3) add_sparse(t3_, pr3_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 4)) && pos >= 4) add_sparse(t4_, pr4_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 5)) && pos >= 5) add_sparse(t5_, pr5_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 6)) && pos >= 6) add_sparse(t6_, pr6_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 7)) && pos >= 7) add_sparse(t7_, pr7_, byte);
        if (order8_ && pos >= 8) add_sparse(t8_, pr8_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 10)) && pos >= 10) add_sparse(t10_, pr10_, byte);
        if ((FUS_PPMD_ORDER_MASK & (1u << 12)) && pos >= 12) add_sparse(t12_, pr12_, byte);

        if (pos >= 2) update_dense2((uint32_t)(ctx8_ & 0xffffu), byte);
        if (pos >= 1) {
            const uint32_t c1 = (uint32_t)(ctx8_ & 0xffu);
            update_dense_row(ct1_ + (size_t(c1) << 9), total1_[c1], distinct1_[c1], byte);
        }
        update_dense_row(ct0_, total0_, distinct0_, byte);
#else
        static constexpr int orders[8] = {12, 10, 8, 7, 6, 5, 4, 3};
        PpmdSparseTable *tabs[8] = {&t12_, &t10_, &t8_, &t7_, &t6_, &t5_, &t4_, &t3_};
        PpmdSparseTable::Probe *prs[8] = {&pr12_, &pr10_, &pr8_, &pr7_, &pr6_, &pr5_, &pr4_, &pr3_};
        int longest = -1;
        bool longest_nondet = false;
        for (int i = 0; i < 8; ++i) {
            const int ord = orders[i];
            if ((FUS_PPMD_ORDER_MASK & (1u << ord)) && pos >= (uint32_t)ord &&
                prs[i]->found && PpmdSparseTable::row_contains(prs[i]->row, byte)) {
                longest = i;
                longest_nondet = prs[i]->row->distinct > 1;
                break;
            }
        }
        uint8_t inherit_seed[8] = {1, 1, 1, 1, 1, 1, 1, 1};
#if FUS_PPMD_INHERIT
        for (int i = 0; i < 8; ++i) {
            if (!prs[i]->valid || (prs[i]->found && PpmdSparseTable::row_contains(prs[i]->row, byte))) continue;
            uint32_t parent_count = 0;
            for (int j = i + 1; j < 8; ++j) {
                if (prs[j]->found && PpmdSparseTable::row_contains(prs[j]->row, byte)) {
                    const PpmdSparseTable::Row *rr = prs[j]->row;
                    for (int k = 0; k < rr->n; ++k) {
                        if (rr->eb[k] == byte) { parent_count = rr->ec[k]; break; }
                    }
                    break;
                }
            }
            if (parent_count == 0 && pos >= 2) {
                const uint32_t ctx = (uint32_t)(ctx8_ & 0xffffu);
                const uint16_t ridp = d2_index_[ctx];
                if (ridp != 0) {
                    parent_count = d2_ct_[(size_t(ridp - 1u) << 9) + 256u + byte];
                }
            }
            if (parent_count == 0 && pos >= 1) {
                parent_count = ct1_[(size_t(ctx8_ & 0xffu) << 9) + 256u + byte];
            }
            if (parent_count == 0) parent_count = ct0_[256u + byte];
#if FUS_PPMD_INHERIT == 1
            if (parent_count != 0) inherit_seed[i] = 2;
#else
            if (parent_count >= 8) inherit_seed[i] = 3;
            else if (parent_count >= 2) inherit_seed[i] = 2;
#endif
        }
#endif
        uint32_t longest_count = 0;
        if (longest >= 0) {
            const PpmdSparseTable::Row *rr = prs[longest]->row;
            for (int k = 0; k < rr->n; ++k) {
                if (rr->eb[k] == byte) { longest_count = rr->ec[k]; break; }
            }
        }
        // Traditional update exclusion would suppress every shorter context.
        // The bounded variant keeps deterministic lower contexts alive and, in
        // mode 1, suppresses only when the longest match was non-deterministic.
        const bool suppress_lower = (longest >= 0) &&
            ((FUS_PPMD_PUE_MODE != 1) || longest_nondet);
        for (int i = 0; i < 8; ++i) {
            const int ord = orders[i];
            if ((FUS_PPMD_ORDER_MASK & (1u << ord)) == 0 || pos < (uint32_t)ord) continue;
            bool upd = true;
            if (suppress_lower && i > longest) {
                upd = false;
                if (FUS_PPMD_PUE_MODE != 2 && prs[i]->found && prs[i]->row->distinct <= 1) upd = true;
                if (FUS_PPMD_PUE_MODE == 4 && i == longest + 1 &&
                    longest_count <= (uint32_t)FUS_PPMD_PUE_PARENT_MAX &&
                    (longest_count & 1u) != 0) upd = true;
                if (FUS_PPMD_PUE_MODE == 5 && i == longest + 1) upd = true;
                if (FUS_PPMD_PUE_MODE == 6 && i == longest + 1 &&
                    longest_count <= (uint32_t)FUS_PPMD_PUE_PARENT_MAX &&
                    (longest_count & 1u) == 0) upd = true;
            }
            if (upd) add_sparse(*tabs[i], *prs[i], byte, inherit_seed[i]);
        }

        bool dense_upd = true;
#if FUS_PPMD_PUE_DENSE
        dense_upd = !suppress_lower;
#if FUS_PPMD_PUE_DENSE == 2
        if (suppress_lower) {
            pue_dense_phase_ ^= 1u;
            dense_upd = (pue_dense_phase_ == 0);
        }
#elif FUS_PPMD_PUE_DENSE == 3
        if (suppress_lower) {
            dense_upd = (longest_count <= (uint32_t)FUS_PPMD_PUE_PARENT_MAX &&
                         (longest_count & 1u) != 0);
        }
#endif
#endif
        if (dense_upd) {
            if (pos >= 2) update_dense2((uint32_t)(ctx8_ & 0xffffu), byte);
            if (pos >= 1) {
                const uint32_t c1 = (uint32_t)(ctx8_ & 0xffu);
                update_dense_row(ct1_ + (size_t(c1) << 9), total1_[c1], distinct1_[c1], byte);
            }
            update_dense_row(ct0_, total0_, distinct0_, byte);
        } else if (FUS_PPMD_PUE_MODE != 2) {
            // Keep unary dense fallbacks alive even when redundant broad updates
            // are suppressed; order-0 is deliberately not special-cased.
            if (pos >= 2) {
                const uint32_t ctx = (uint32_t)(ctx8_ & 0xffffu);
                const uint16_t ridp = d2_index_[ctx];
                if (ridp != 0 && d2_distinct_[ridp - 1u] <= 1) {
                    update_dense2(ctx, byte);
                }
            }
            if (pos >= 1) {
                const uint32_t c1 = (uint32_t)(ctx8_ & 0xffu);
                if (distinct1_[c1] <= 1) {
                    update_dense_row(ct1_ + (size_t(c1) << 9), total1_[c1], distinct1_[c1], byte);
                }
            }
            if (distinct0_ <= 1) update_dense_row(ct0_, total0_, distinct0_, byte);
        }
#endif

        roll_only(pos, byte);
    }

    // Advance causal byte-window state without touching count tables.  Used
    // when the deterministic match-interior gate suppresses PPMD work.
    inline void roll_only(uint32_t pos, uint8_t byte) noexcept {
        ctx8_ = (ctx8_ << 8) | byte;
        const uint8_t out10 = (pos >= 10) ? hist_[(pos - 10) & 31] : 0;
        const uint8_t out12 = (pos >= 12) ? hist_[(pos - 12) & 31] : 0;
        h10_ = (h10_ - (uint64_t)out10 * powbase(10)) * ROLL_BASE + byte;
        h12_ = (h12_ - (uint64_t)out12 * powbase(12)) * ROLL_BASE + byte;
        hist_[pos & 31] = byte;
    }

    inline int bit_p12(int bit_idx, int c0) const noexcept {
        const unsigned n0 = (unsigned)c0 * 2u;
        const unsigned n1 = n0 + 1u;
        const int child_len = 1 << (7 - bit_idx);

        double z = tree_.t[n0];
        double o = tree_.t[n1];
        if (coef2_ != 0.0) {
            z += coef2_ * (double)q2_[n0];
            o += coef2_ * (double)q2_[n1];
        }
        if (coef1_ != 0.0) {
            z += coef1_ * (double)q1_[n0];
            o += coef1_ * (double)q1_[n1];
        }
        if (coef0_ != 0.0) {
            z += coef0_ * (double)q0_[n0];
            o += coef0_ * (double)q0_[n1];
        }
#if FUS_PPMD_PRED_EXCL
        const int level = bit_idx + 1;
        const unsigned level_base = 1u << level;
        const int start0 = (int)(n0 - level_base) * child_len;
        const int start1 = (int)(n1 - level_base) * child_len;
        const int open0 = child_len - ppmd_mask_popcount_range(unif_excl_, start0, child_len);
        const int open1 = child_len - ppmd_mask_popcount_range(unif_excl_, start1, child_len);
        z += tree_.uniform * (double)open0;
        o += tree_.uniform * (double)open1;
#else
        const double u = tree_.uniform * (double)child_len;
        z += u;
        o += u;
#endif
        const double tot = z + o;
        if (tot <= 1e-15) return 2048;
        const int r = (int)(o / tot * 4096.0 + 0.5);
        return std::clamp(r, 1, 4095);
    }

#if FUS_PPMD_SECOND
    inline int bit_p12_hi(int bit_idx, int c0) const noexcept {
        const unsigned n0 = (unsigned)c0 * 2u;
        const unsigned n1 = n0 + 1u;
        const int child_len = 1 << (7 - bit_idx);
        double z = tree_hi_.t[n0];
        double o = tree_hi_.t[n1];
#if FUS_PPMD_PRED_EXCL
        const int level = bit_idx + 1;
        const unsigned level_base = 1u << level;
        const int start0 = (int)(n0 - level_base) * child_len;
        const int start1 = (int)(n1 - level_base) * child_len;
        const int open0 = child_len - ppmd_mask_popcount_range(unif_excl_hi_, start0, child_len);
        const int open1 = child_len - ppmd_mask_popcount_range(unif_excl_hi_, start1, child_len);
        z += tree_hi_.uniform * (double)open0;
        o += tree_hi_.uniform * (double)open1;
#else
        const double u = tree_hi_.uniform * (double)child_len;
        z += u;
        o += u;
#endif
        const double tot = z + o;
        if (tot <= 1e-15) return 2048;
        const int r = (int)(o / tot * 4096.0 + 0.5);
        return std::clamp(r, 1, 4095);
    }
#endif

    inline double high_order_mass() const noexcept { return high_order_mass_; }

    inline void reset_transients() noexcept {
        pr3_ = pr4_ = pr5_ = pr6_ = pr7_ = pr8_ = pr10_ = pr12_ = PpmdSparseTable::Probe{};
        q2_ = q1_ = q0_ = nullptr;
        coef2_ = coef1_ = coef0_ = 0.0;
    }

private:
    static constexpr uint64_t ROLL_BASE = 1099511628211ULL;

    static constexpr int clamped_shift(int shift) noexcept {
        return shift < 0 ? 0 : (shift > 3 ? 3 : shift);
    }

    static constexpr int scaled_slots(int base_slots, int shift) noexcept {
        return base_slots > 2 ? base_slots + clamped_shift(shift) : base_slots;
    }

    static constexpr size_t scaled_rows2(int shift) noexcept {
        return size_t(FUS_PPMD_ROWS2) << clamped_shift(shift);
    }

    static constexpr uint64_t powbase(int order) noexcept {
        uint64_t p = 1;
        for (int i = 1; i < order; ++i) p *= ROLL_BASE;
        return p;
    }

    template <int K>
    inline uint64_t key() const noexcept {
        if constexpr (K == 8) return ctx8_;
        else return ctx8_ & ((uint64_t(1) << (8 * K)) - 1u);
    }

    inline void apply_probe(const PpmdSparseTable &tab, const PpmdSparseTable::Probe &pr,
                            double &mass, uint64_t excl[4], double see_escape = -1.0,
                            uint32_t det_scale = FUS_PPMD_DET_SCALE,
                            uint32_t esc_num = FUS_PPMD_ESC_NUM) noexcept {
        tab.apply(pr.found ? pr.row : nullptr, mass, acc_, excl, see_escape, det_scale, esc_num);
    }

#if FUS_PPMD_SECOND
    inline void apply_probe_hi(const PpmdSparseTable &tab, const PpmdSparseTable::Probe &pr,
                               double &mass, uint64_t excl[4]) noexcept {
        tab.apply(pr.found ? pr.row : nullptr, mass, acc_hi_, excl);
    }
#endif

#if FUS_PPMD_SEE
    static inline uint32_t see_count_bin(uint32_t c) noexcept {
        if (c <= 1) return 0;
        if (c <= 2) return 1;
        if (c <= 4) return 2;
        if (c <= 8) return 3;
        if (c <= 16) return 4;
        if (c <= 32) return 5;
        return 6;
    }

    inline double see_prepare(int omap, const PpmdSparseTable::Probe &pr) noexcept {
        see_valid_[omap] = false;
        if (!pr.found || !pr.row || pr.row->distinct != 1 || pr.row->n != 1) return -1.0;
        const uint32_t c = pr.row->ec[0];
        const uint32_t idx = ((uint32_t)omap << 15) |
                             (see_count_bin(c) << 11) |
                             ((uint32_t)pr.hash & 2047u);
        uint16_t e = see_[idx];
        uint32_t ncont = e & 127u;
        uint32_t nesc = (e >> 7) & 127u;
        if (e == 0) {
            ncont = FUS_PPMD_SEE_CONT0;
            nesc = FUS_PPMD_SEE_ESC0;
        }
        see_idx_[omap] = idx;
        see_sym_[omap] = pr.row->eb[0];
        see_valid_[omap] = true;
        const double pe = (double)nesc / (double)(ncont + nesc);
        return std::clamp(pe, 1.0 / 4096.0, 4095.0 / 4096.0);
    }

    inline void see_update(int omap, bool escaped) noexcept {
        if (!see_valid_[omap]) return;
        const uint32_t idx = see_idx_[omap];
        uint16_t e = see_[idx];
        uint32_t ncont = e & 127u;
        uint32_t nesc = (e >> 7) & 127u;
        if (e == 0) {
            ncont = FUS_PPMD_SEE_CONT0;
            nesc = FUS_PPMD_SEE_ESC0;
        }
        if (escaped) ++nesc; else ++ncont;
        if (ncont + nesc > (uint32_t)FUS_PPMD_SEE_MAXTOTAL) {
            ncont = (ncont + 1u) >> 1;
            nesc = (nesc + 1u) >> 1;
            if (ncont == 0) ncont = 1;
            if (nesc == 0) nesc = 1;
        }
        if (ncont > 127 || nesc > 127) return;
        see_[idx] = (uint16_t)(ncont | (nesc << 7));
    }
#else
    inline double see_prepare(int, const PpmdSparseTable::Probe &) noexcept { return -1.0; }
    inline void see_update(int, bool) noexcept {}
#endif

    inline void add_sparse(PpmdSparseTable &tab, PpmdSparseTable::Probe &pr, uint8_t byte,
                           uint8_t seed = 1) noexcept {
        if (!pr.valid) return;
        tab.increment(tab.materialize(pr), byte, seed);
    }

#if FUS_PPMD_DENSE_GEN
    inline void prepare_dense_gen(const DenseRawCount *src, DenseQueryCount *dst, bool valid,
                                  double &mass, double &coef, const DenseQueryCount *&out,
                                  uint64_t excl[4]) noexcept {
        coef = 0.0;
        out = nullptr;
        if (!valid) return;
        uint32_t ctotal = 0;
        uint32_t qex = 0;
        for (int sym = 0; sym < 256; ++sym) {
            const uint32_t c = (uint32_t)src[256 + sym];
            dst[256 + sym] = (DenseQueryCount)c;
            if (c != 0 && !ppmd_excl_test(excl, (uint8_t)sym)) {
                ctotal += c;
                ++qex;
            }
        }
        if (ctotal == 0 || qex == 0) return;
        uint32_t sym_total = 0, esc = 0, den = 0;
        ppmd_dense_mass_params(ctotal, qex, sym_total, esc, den);
        for (int sym = 0; sym < 256; ++sym) {
            const uint32_t c = (uint32_t)dst[256 + sym];
            uint32_t w = 0;
            if (c != 0) {
                if (!ppmd_excl_test(excl, (uint8_t)sym)) w = ppmd_dense_sym_weight(c, qex);
                ppmd_excl_set(excl, (uint8_t)sym);
            }
            dst[256 + sym] = (DenseQueryCount)w;
        }
        for (int node = 255; node >= 1; --node) {
            dst[node] = (DenseQueryCount)(dst[node * 2] + dst[node * 2 + 1]);
        }
        coef = mass / (double)den;
        mass *= (double)esc / (double)den;
        out = dst;
    }
#endif

    static inline double dense_coef(uint32_t total, uint32_t distinct, double &mass) noexcept {
        if (total == 0 || distinct == 0) return 0.0;
        uint32_t sym_total = 0, esc = 0, den = 0;
        ppmd_dense_mass_params(total, distinct, sym_total, esc, den);
        const double coef = mass / (double)den;
        mass *= (double)esc / (double)den;
        return coef;
    }

#if FUS_PPMD_DENSE_RAW_EXACT
    static inline double dense_coef_raw(uint32_t total, uint32_t distinct, double &mass) noexcept {
        double coef = dense_coef(total, distinct, mass);
        if (distinct == 1) coef *= (double)FUS_PPMD_DET_SCALE;
        return coef;
    }
#endif

    // Increment one leaf and all ancestors in a 256-leaf binary count tree.
    // Internal node layout is identical to the bit-tree node indexing used by
    // the arithmetic bit queries, making every aligned interval query O(1).
    static inline void ct_increment(DenseRawCount *ct, uint8_t byte) noexcept {
        unsigned node = 256u + byte;
        while (true) {
            ++ct[node];
            if (node == 1) break;
            node >>= 1;
        }
    }

    static inline void ct_rescale(DenseRawCount *ct, uint16_t &total, uint16_t &distinct) noexcept {
        uint16_t sum = 0;
        uint16_t d = 0;
        for (int s = 0; s < 256; ++s) {
            const DenseRawCount c = (DenseRawCount)(ct[256 + s] >> 1);
            ct[256 + s] = c;
            sum = (uint16_t)(sum + c);
            if (c != 0) ++d;
        }
        for (int node = 255; node >= 1; --node) {
            ct[node] = (DenseRawCount)(ct[node * 2] + ct[node * 2 + 1]);
        }
        total = sum;
        distinct = d;
    }

    static inline void update_dense_row(DenseRawCount *ct, uint16_t &total,
                                        uint16_t &distinct, uint8_t byte) noexcept {
        if (ct[256 + byte] == 255) ct_rescale(ct, total, distinct);
        if (ct[256 + byte] == 0) ++distinct;
        ct_increment(ct, byte);
        ++total;
    }

    inline void update_dense2(uint32_t ctx, uint8_t byte) noexcept {
        uint16_t ridp = d2_index_[ctx];
        uint32_t rid;
        if (ridp == 0) {
            if (d2_rows_used_ < rows2_) {
                rid = d2_rows_used_++;
            } else {
                rid = d2_next_victim_;
                d2_next_victim_ = (d2_next_victim_ + 1u) % rows2_;
                const uint32_t old_ctx = d2_owner_[rid];
                d2_index_[old_ctx] = 0;
                std::memset(d2_ct_.data() + (size_t(rid) << 9), 0, 512u * sizeof(DenseRawCount));
                d2_total_[rid] = 0;
                d2_distinct_[rid] = 0;
            }
            d2_owner_[rid] = (uint16_t)ctx;
            d2_index_[ctx] = (uint16_t)(rid + 1u);
        } else {
            rid = ridp - 1u;
        }
        update_dense_row(d2_ct_.data() + (size_t(rid) << 9),
                         d2_total_[rid], d2_distinct_[rid], byte);
    }

    PpmdSparseTable t3_, t4_, t5_, t6_, t7_, t8_, t10_, t12_;

    // Bounded lazy order-2 rows, each a complete binary count tree.  The tree
    // costs more memory than a flat 256-byte row but turns every dense-level
    // bit contribution into two direct loads instead of hundreds of leaf adds.
    std::vector<uint16_t> d2_index_;
    std::vector<DenseRawCount> d2_ct_;
    std::vector<uint16_t> d2_total_;
    std::vector<uint16_t> d2_distinct_;
    std::vector<uint16_t> d2_owner_;
    uint32_t rows2_ = FUS_PPMD_ROWS2;
    uint32_t d2_rows_used_ = 0;
    uint32_t d2_next_victim_ = 0;
    [[maybe_unused]] uint32_t pue_dense_phase_ = 0;

    alignas(64) DenseRawCount ct1_[256 * 512] = {};
    uint16_t total1_[256] = {};
    uint16_t distinct1_[256] = {};
    alignas(64) DenseRawCount ct0_[512] = {};
    uint16_t total0_ = 0;
    uint16_t distinct0_ = 0;

    PpmdSparseTable::Probe pr3_, pr4_, pr5_, pr6_, pr7_, pr8_, pr10_, pr12_;
    PpmdWeightAcc acc_;
    PpmdBitTree tree_;
    const DenseQueryCount *q2_ = nullptr;
    const DenseQueryCount *q1_ = nullptr;
    const DenseQueryCount *q0_ = nullptr;
#if FUS_PPMD_DENSE_GEN && !FUS_PPMD_DENSE_RAW_EXACT
    alignas(64) DenseQueryCount g2buf_[512] = {};
    alignas(64) DenseQueryCount g1buf_[512] = {};
    alignas(64) DenseQueryCount g0buf_[512] = {};
#endif
#if FUS_PPMD_SECOND
    PpmdWeightAcc acc_hi_;
    PpmdBitTree tree_hi_;
    [[maybe_unused]] uint64_t unif_excl_hi_[4] = {};
#endif
#if FUS_PPMD_SEE
    std::vector<uint16_t> see_;
    uint32_t see_idx_[8] = {};
    uint8_t see_sym_[8] = {};
    bool see_valid_[8] = {};
#endif
    [[maybe_unused]] uint64_t unif_excl_[4] = {};
    double coef2_ = 0.0;
    double coef1_ = 0.0;
    double coef0_ = 0.0;
    uint64_t ctx8_ = 0;
    uint64_t h10_ = 0;
    uint64_t h12_ = 0;
    uint8_t hist_[32] = {};
    double high_order_mass_ = 0.0;
};
#if FUS_TRIE_ENABLE
class PpmdTrieLane {
public:
    PpmdTrieLane(int scale_shift = 0) noexcept { (void)scale_shift; }
    inline void set_text(const uint8_t *text) noexcept { trie_.rebind_text(text); }
    inline void prepare(uint32_t pos) noexcept { trie_.prepare(pos); }
    inline void update(uint32_t pos, uint8_t byte) noexcept { trie_.update(pos, byte); }
    inline void roll_only(uint32_t pos, uint8_t byte) noexcept {
        // U16/XRAY wakeup is a permanent byte-invariant latch.  Once asleep the
        // lane never contributes again, so both encoder and decoder can omit all
        // further trie work bit-exactly.
        (void)pos;
        (void)byte;
    }
    inline int bit_p12(int bit_idx, int c0) const noexcept {
#if FUS_TRIE_MAIN_HIGH
        const int p = trie_.bit_p12_high(bit_idx, c0);
#else
        const int p = trie_.bit_p12(bit_idx, c0);
#endif
        int scale = FUS_TRIE_OUT_SCALE;
#if FUS_TRIE_DEPTH_SCALE != 0
        const unsigned d = trie_.last_max_depth();
        scale += (int)((unsigned)FUS_TRIE_DEPTH_SCALE * std::min<unsigned>(d, (unsigned)FUS_TRIE_DEPTH_CAP));
#endif
        return std::clamp(2048 + (int)(((int64_t)(p - 2048) * scale) / 256), 1, 4095);
    }
    inline int bit_p12_high(int bit_idx, int c0) const noexcept { return trie_.bit_p12_high(bit_idx, c0); }
    inline uint32_t conf_q12() const noexcept { return trie_.max_leaf_q12(); }
    inline uint32_t conf_packed() const noexcept { return trie_.max_leaf_packed(); }
    inline void reset_transients() noexcept { trie_.reset_transients(); }
private:
    ppmdtrie::PpmdTrie<> trie_;
};
#endif

#endif // FUS_PPMD_ENABLE

// ---------------------------------------------------------------------------
// General structural text/code state used by the experimental lane block.
// The state is deliberately language-mechanical rather than corpus-specific:
// alphanumeric word/gap identity, punctuation landmarks, exact delimiter and
// quote nesting, and strict byte-fallback UTF-8 sequence state.  It is advanced
// only with already-revealed plaintext bytes, so encoder and decoder replay it
// exactly.  When the subword transform is active these bytes are reconstructed
// plaintext; otherwise they are simply the coded byte stream.
// ---------------------------------------------------------------------------
static inline uint64_t tl_combine2(uint64_t a, uint64_t b, uint64_t ns) noexcept {
    return hash64(hash64(a ^ ns) + b + ((ns << 17) | (ns >> 47)));
}
static inline uint64_t tl_combine3(uint64_t a, uint64_t b, uint64_t c, uint64_t ns) noexcept {
    return hash64(hash64(a ^ ns) + b * 0x9e3779b97f4a7c15ULL +
                  c * 0xc2b2ae3d27d4eb4fULL + ((ns << 23) | (ns >> 41)));
}
static inline uint64_t tl_combine4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t ns) noexcept {
    return hash64(hash64(a ^ ns) + b * 0x9e3779b97f4a7c15ULL +
                  c * 0xc2b2ae3d27d4eb4fULL + d * 0x165667b19e3779f9ULL +
                  ((ns << 29) | (ns >> 35)));
}

struct StructuralState {
    static inline bool word_byte_kind(uint8_t c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c >= 0x80;
    }
    static inline uint8_t lower_byte(uint8_t c) noexcept {
        return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
    }
    static inline uint64_t word_hash_update(uint64_t h, uint8_t c) noexcept {
        return h * (263u * 32u) + c;
    }
    static inline uint64_t lenclass(uint32_t n) noexcept {
        if (n == 0) return 0;
        if (n <= 3) return n;
        if (n <= 5) return 4;
        if (n <= 9) return 5;
        if (n <= 17) return 6;
        return 7;
    }
    static inline bool ascii_punct(uint8_t c) noexcept {
        return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) ||
               (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
    }
    static inline bool ascii_space(uint8_t c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    }
    static inline uint64_t byte_class8(uint8_t c) noexcept {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 1;
        if (c >= '0' && c <= '9') return 2;
        if (c == ' ') return 3;
        if (c == '\n' || c == '\r' || c == '\t') return 4;
        if (c == '<' || c == '>' || c == '/' || c == '=' || c == '"') return 5;
        if (ascii_punct(c)) return 6;
        if (c >= 0x80) return 7;
        return 0;
    }
    static inline uint64_t distclass(uint64_t d) noexcept {
        if (d <= 4) return d;
        if (d <= 8) return 5;
        if (d <= 16) return 6;
        return 7;
    }
    static inline uint64_t open_distclass(uint64_t d) noexcept {
        if (d <= 4) return d;
        if (d <= 7) return 5;
        if (d <= 11) return 6;
        if (d <= 15) return 7;
        if (d <= 23) return 8;
        if (d <= 31) return 9;
        if (d <= 47) return 10;
        if (d <= 63) return 11;
        if (d <= 95) return 12;
        if (d <= 127) return 13;
        if (d <= 191) return 14;
        return 15;
    }
    static inline uint64_t depthclass(size_t d) noexcept {
        if (d <= 4) return d;
        if (d <= 7) return 5;
        if (d <= 11) return 6;
        return 7;
    }
    static inline bool landmark(uint8_t c) noexcept { return ascii_space(c) || ascii_punct(c); }
    static inline bool delimiter_landmark(uint8_t c) noexcept {
        switch (c) {
            case '(': case ')': case '[': case ']': case '{': case '}':
            case '<': case '>': case '/': case '\\': case '|': case '=':
            case ':': case ';': case ',': case '.': case '\n': return true;
            default: return false;
        }
    }

    // Lexical/gap state (cmix/paq-style rolling lowercase word identity).
    uint64_t cur_hash = 0, prev1 = 0, prev2 = 0;
    uint64_t gap0 = 0, gap1 = 0;
    uint32_t cur_len = 0, gap_len = 0;
    bool gap_prev_ws = false;
    uint8_t last_byte = 0;
    bool have_last = false;

    // Sixteen-byte syntax trailing window.
    static constexpr size_t TRAIL_CAP = 16;
    std::array<uint8_t, TRAIL_CAP> trail{};
    size_t trail_len = 0;
    // Incrementally maintained newest three landmark bytes in the same
    // oldest-to-newest order as a scan of trail[].  Distances age by one per
    // revealed byte; entries older than the 16-byte window are dropped.
    uint8_t syn_lm_byte[3]{};
    uint8_t syn_lm_dist[3]{};
    bool syn_lm_delim[3]{};
    size_t syn_nlm = 0;

    // Exact bounded delimiter stack and mechanical quote/bar state.
    static constexpr size_t MAX_DEPTH = 24;
    static constexpr uint8_t K_PAREN = 1, K_SQUARE = 2, K_BRACE = 3;
    std::array<uint8_t, MAX_DEPTH> kinds{};
    std::array<uint64_t, MAX_DEPTH> open_pos{};
    std::array<uint64_t, MAX_DEPTH> seq_hashes{};
    size_t depth = 0;
    uint8_t quote = 0; // 0 none, 1 single, 2 double
    bool quote_escape = false;
    bool bar_open = false;
    uint64_t struct_pos = 0;

    // Strict byte-fallback UTF-8 state.
    uint8_t open_len = 0, open_consumed = 0, open_lead_class = 0;
    uint32_t open_cp = 0;
    uint8_t cont_min = 0x80, cont_max = 0xbf, constraint_class = 0;
    uint16_t cp_recency = 255, ascii_run = 0;
    uint64_t valid_mb_seen = 0, invalid_events = 0;
    uint32_t cp_events = 0;
    std::array<uint32_t, 64> low6_last_cp{};
    uint8_t last_cp_low6 = 0, last_cp_low_age = 0, last_cp_len = 0;
    uint8_t mb_run_len = 0, mb_run_count = 0;
    uint8_t prev_block = 0, last_block = 0;

    // cmix/paq-style additive punctuation and character-class nesting state.
    int64_t nest_ic = 0, nest_pc = 0, nest_qc = 0;
    uint64_t nest_vc = 0, nest_wc = 0, nest_last_vc = 0;
    uint32_t nest_bc = 0;

    // Minimal XML/wiki tag-name recognizer: only the first alphanumeric run
    // after '<' forms identity, so attributes do not pollute the context.
    bool in_tag = false, tag_reading_name = false, tag_closing = false, last_tag_closing = false;
    uint64_t tag_hash = 0, last_tag_hash = 0;
    uint32_t tag_len = 0, tag_pos = 0;

    // Byte-invariant lane keys/activity, snapshotted before each coded byte.
    uint64_t k_text_cur = 0, k_text_curprev = 0, k_gap_cur = 0, k_gap_joint = 0, k_text_nest = 0;
    uint64_t k_syn = 0, k_syn2 = 0, k_balance = 0, k_balance2 = 0, k_utf8 = 0;
    bool a_text_cur = false, a_text_curprev = false, a_gap_cur = false, a_gap_joint = false, a_text_nest = false;
    bool a_syn = false, a_syn2 = false, a_balance = false, a_balance2 = false, a_utf8 = false;

    static inline uint64_t seq_hash(uint64_t parent, uint8_t kind, size_t depth1) noexcept {
        return hash64(parent ^ (uint64_t)kind * 0x9e3779b97f4a7c15ULL ^
                      (uint64_t)depth1 * 0xc2b2ae3d27d4eb4fULL);
    }
    inline uint8_t top_kind() const noexcept { return depth ? kinds[depth - 1] : 0; }
    void push_kind(uint8_t kind) noexcept {
        if (depth >= MAX_DEPTH) return;
        uint64_t parent = depth ? seq_hashes[depth - 1] : 0;
        kinds[depth] = kind;
        open_pos[depth] = struct_pos;
        seq_hashes[depth] = seq_hash(parent, kind, depth + 1);
        ++depth;
    }
    void close_kind(uint8_t kind) noexcept {
        for (size_t i = depth; i > 0; --i) {
            if (kinds[i - 1] == kind) {
                depth = i - 1;
                return;
            }
        }
    }

    static inline uint8_t lead_len(uint8_t c) noexcept {
        if (c >= 0xc2 && c <= 0xdf) return 2;
        if (c >= 0xe0 && c <= 0xef) return 3;
        if (c >= 0xf0 && c <= 0xf4) return 4;
        return 0;
    }
    static inline uint8_t lead_class(uint8_t c) noexcept {
        if (c >= 0x80 && c <= 0xbf) return 1;
        if (c == 0xc0 || c == 0xc1) return 2;
        if (c >= 0xc2 && c <= 0xdf) return (uint8_t)(8 + c - 0xc2);
        if (c >= 0xe0 && c <= 0xef) return (uint8_t)(40 + c - 0xe0);
        if (c >= 0xf0 && c <= 0xf4) return (uint8_t)(56 + c - 0xf0);
        if (c >= 0xf5) return 3;
        return 0;
    }
    static inline uint8_t unicode_block_class(uint32_t cp) noexcept {
        if (cp <= 0x007f) return 0;
        if (cp <= 0x00ff) return 1;
        if (cp <= 0x024f) return 2;
        if (cp <= 0x02ff) return 3;
        if (cp <= 0x03ff) return 4;
        if (cp <= 0x052f) return 5;
        if (cp <= 0x058f) return 6;
        if (cp <= 0x06ff) return 7;
        if (cp <= 0x0fff) return 8;
        if (cp <= 0x1cff) return 9;
        if (cp <= 0x1fff) return 10;
        if (cp <= 0x206f) return 11;
        if (cp <= 0x22ff) return 12;
        if (cp <= 0x2fff) return 13;
        if (cp <= 0x9fff) return 14;
        if (cp >= 0xac00 && cp <= 0xd7af) return 14;
        if (cp >= 0x1f000 && cp <= 0x1faff) return 15;
        return 9;
    }
    static inline uint8_t ageclass(uint32_t age) noexcept {
        if (age == 0) return 0;
        if (age <= 2) return 1;
        if (age <= 4) return 2;
        if (age <= 8) return 3;
        if (age <= 16) return 4;
        if (age <= 32) return 5;
        if (age <= 64) return 6;
        return 7;
    }
    static inline uint8_t ascii_run_class(uint16_t n) noexcept {
        if (n == 0) return 0;
        if (n <= 3) return 1;
        if (n <= 15) return 2;
        return 3;
    }
    inline bool utf8_awake() const noexcept { return valid_mb_seen != 0 && invalid_events == 0; }

    inline void reset_utf8_open() noexcept {
        open_len = 0; open_consumed = 0; open_cp = 0; open_lead_class = 0;
        cont_min = 0x80; cont_max = 0xbf; constraint_class = 0;
    }
    static inline void utf8_first_constraint(uint8_t c, uint8_t &lo, uint8_t &hi, uint8_t &cc) noexcept {
        if (c == 0xe0) { lo = 0xa0; hi = 0xbf; cc = 1; }
        else if (c == 0xed) { lo = 0x80; hi = 0x9f; cc = 2; }
        else if (c == 0xf0) { lo = 0x90; hi = 0xbf; cc = 3; }
        else if (c == 0xf4) { lo = 0x80; hi = 0x8f; cc = 4; }
        else { lo = 0x80; hi = 0xbf; cc = 0; }
    }
    inline void complete_codepoint(uint32_t cp, uint8_t len) noexcept {
        uint8_t low = (uint8_t)(cp & 63u);
        uint32_t stored = low6_last_cp[low];
        uint32_t age = stored ? (cp_events - (stored - 1)) : 0;
        last_cp_low6 = low;
        last_cp_low_age = (uint8_t)ageclass(age);
        low6_last_cp[low] = cp_events + 1;
        ++cp_events;
        last_cp_len = len;
        uint8_t block = unicode_block_class(cp);
        prev_block = last_block;
        last_block = block;
        if (len > 1) {
            ++valid_mb_seen;
            if (mb_run_len == len) mb_run_count = (uint8_t)std::min<int>(7, mb_run_count + 1);
            else { mb_run_len = len; mb_run_count = 1; }
        } else {
            mb_run_len = 0; mb_run_count = 0;
        }
    }
    inline void invalid_utf8_token() noexcept {
        ++invalid_events;
        mb_run_len = 0; mb_run_count = 0;
        prev_block = last_block;
        last_block = 9;
        last_cp_len = 0;
    }
    inline void start_utf8_byte(uint8_t c) noexcept {
        if (c < 0x80) {
            complete_codepoint(c, 1);
            return;
        }
        uint8_t len = lead_len(c);
        if (!len) { invalid_utf8_token(); return; }
        open_len = len;
        open_consumed = 1;
        open_cp = (len == 2) ? (c & 0x1f) : ((len == 3) ? (c & 0x0f) : (c & 0x07));
        open_lead_class = lead_class(c);
        utf8_first_constraint(c, cont_min, cont_max, constraint_class);
    }
    inline void update_utf8(uint8_t c) noexcept {
        bool completed_mb = false;
        if (open_consumed) {
            bool valid = (c & 0xc0) == 0x80 && c >= cont_min && c <= cont_max;
            if (valid) {
                open_cp = (open_cp << 6) | (c & 0x3f);
                ++open_consumed;
                cont_min = 0x80; cont_max = 0xbf; constraint_class = 0;
                if (open_consumed == open_len) {
                    uint32_t cp = open_cp;
                    uint8_t len = open_len;
                    reset_utf8_open();
                    complete_codepoint(cp, len);
                    completed_mb = true;
                }
            } else {
                invalid_utf8_token();
                reset_utf8_open();
                start_utf8_byte(c);
            }
        } else {
            start_utf8_byte(c);
        }
        if (c < 0x80) ascii_run = (uint16_t)std::min<int>(255, ascii_run + 1);
        else ascii_run = 0;
        if (completed_mb) cp_recency = 0;
        else cp_recency = (uint16_t)std::min<int>(255, cp_recency + 1);
    }

    // Snapshot lane keys while all state describes only bytes before the byte
    // about to be coded.
    inline void prepare() noexcept {
        uint64_t lc = lenclass(cur_len);
        a_text_cur = cur_len >= 2;
        k_text_cur = a_text_cur ? tl_combine2(cur_hash, lc, 0xa57e11d00a57e11ULL) : 0;
        a_text_curprev = cur_len >= 2 && prev1 != 0;
        k_text_curprev = a_text_curprev ? tl_combine3(cur_hash, prev1, lc, 0xd00df00d00d00dULL) : 0;

        uint64_t lastf = have_last ? (uint64_t)last_byte : 0;
        a_gap_cur = cur_len != 0;
        k_gap_cur = a_gap_cur ? tl_combine3(cur_hash, lastf, gap1, 0x6a019a60a0000001ULL) : 0;
        a_gap_joint = cur_len != 0 && prev1 != 0;
        k_gap_joint = a_gap_joint ? tl_combine4(cur_hash, prev1, gap1, lc, 0x6a039a60a0000003ULL) : 0;

        // Additive punctuation/class nesting: complementary to exact delimiter
        // balance because it remains nonzero across markup, pipes, quotes and
        // punctuation that are not strict stack disciplines.
        a_text_nest = have_last;
        if (a_text_nest) {
            uint64_t nf = (nest_vc & 0x3ffffULL) | ((uint64_t)byte_class8(last_byte) << 18) |
                          ((uint64_t)std::min<uint32_t>(nest_bc, 63) << 21);
            k_text_nest = tl_combine4((uint64_t)nest_ic, (uint64_t)nest_pc, (uint64_t)nest_qc, nf,
                                      0xe5e1e5e1e5e1e5ULL);
        } else k_text_nest = 0;

        // Landmark-only syntax frame: exact whitespace/punctuation landmarks
        // plus quantized backward distances and delimiter-ness.  FUS_SYN_NEED
        // selects the compact canonical lane's landmark order (default 3).
        size_t nlm = syn_nlm;
        auto syn_key_for = [&](size_t need, uint64_t salt, uint64_t &key) -> bool {
            if (nlm < need) { key = 0; return false; }
            uint64_t h = 0x5159000300000000ULL + need + salt;
            for (size_t j = nlm - need; j < nlm; ++j) {
                uint64_t item = syn_lm_byte[j] | (distclass(syn_lm_dist[j]) << 8) | ((uint64_t)syn_lm_delim[j] << 11);
                h = h * 0x100000001b3ULL + item + 0xc2b2ae3d27d4eb4fULL;
            }
            key = hash64(h ^ ((0x5159000300000000ULL + need + salt) << 27));
            return true;
        };
        constexpr size_t need = FUS_SYN_NEED;
        a_syn = syn_key_for(need, 0, k_syn);
        a_syn2 = syn_key_for(2, 0x2000000000ULL, k_syn2);

        // Closure/quote state: innermost opener type, bounded nesting depth,
        // quantized age of that open span, and mechanical quote/bar phase.
        uint8_t top = top_kind();
        uint64_t dc = depthclass(depth);
        uint64_t dist = depth ? open_distclass(struct_pos - open_pos[depth - 1]) : 0;
        uint64_t qstate = (quote == 0) ? 0 : (quote + (quote_escape ? 2 : 0));
        uint64_t nest = dc | ((uint64_t)top << 4) | ((uint64_t)bar_open << 8) |
                        ((uint64_t)byte_class8(last_byte) << 9);
        a_balance = depth != 0 || quote != 0 || bar_open;
        k_balance = a_balance ? tl_combine4(qstate, nest, dist, 0xba1a0000d157e004ULL,
                                            0xba1a0000c105e001ULL) : 0;

        // Bracket-type sequence lane, separate from distance/quote phase.
        a_balance2 = depth != 0;
        if (a_balance2) {
            uint64_t seq = 0x6d2b79f500000000ULL + depth;
            size_t st = (depth > 4) ? (depth - 4) : 0;
            for (size_t j = st; j < depth; ++j) seq = seq * 33u + (uint64_t)kinds[j] + 17u;
            k_balance2 = hash64(seq ^ ((uint64_t)byte_class8(last_byte) << 56) ^ 0xba1a2c3d00000000ULL);
        } else k_balance2 = 0;

    }

    // Reveal one already-coded plaintext byte and advance every causal machine.
    inline void update_byte(uint8_t c) noexcept {
        const uint8_t prior_last = last_byte;
        // Word/gap lexical state.  Newline and carriage return normalize to a
        // space in gap identity, and consecutive whitespace is one gap element.
        bool isw = word_byte_kind(c);
        if (isw) {
            if (cur_len == 0) {
                gap1 = gap0;
                gap0 = 0;
                gap_len = 0;
                gap_prev_ws = false;
            }
            cur_hash = word_hash_update(cur_hash, lower_byte(c));
            cur_len = std::min<uint32_t>(255, cur_len + 1);
        } else {
            if (cur_len != 0) {
                prev2 = prev1;
                prev1 = cur_hash;
                cur_hash = 0;
                cur_len = 0;
            }
            uint8_t norm = (c == '\n' || c == '\r') ? (uint8_t)' ' : c;
            bool ws = norm == ' ' || norm == '\t';
            if (!(ws && gap_prev_ws)) gap0 = word_hash_update(gap0, norm);
            gap_prev_ws = ws;
            gap_len = std::min<uint32_t>(255, gap_len + 1);
        }
        last_byte = c;
        have_last = true;

        uint8_t lc2 = lower_byte(c);
        uint64_t vv;
        if (lc2=='a'||lc2=='e'||lc2=='i'||lc2=='o'||lc2=='u') vv=1;
        else if (lc2>='a'&&lc2<='z') vv=2;
        else if (lc2==' '||lc2=='.'||lc2==','||lc2=='!'||lc2=='?'||lc2=='\n') vv=3;
        else if (lc2>='0'&&lc2<='9') vv=4;
        else if (lc2=='\'') vv=6;
        else if (c & 32) vv=7;
        else vv=0;
        nest_vc=((nest_vc<<3)|vv)&((1ULL<<48)-1);
        if (vv!=nest_last_vc) { nest_wc=((nest_wc<<3)|vv)&((1ULL<<48)-1); nest_last_vc=vv; }
        bool matched=true;
        switch(c) {
            case ' ': nest_qc=0; break;
            case '(': nest_ic+=31; break;
            case ')': nest_ic-=31; break;
            case '[': nest_ic+=11; break;
            case ']': nest_ic-=11; break;
            case '<': nest_ic+=23; nest_qc+=34; break;
            case '>': nest_ic-=23; nest_qc/=5; break;
            case ':': nest_pc=20; break;
            case '{': nest_ic+=17; break;
            case '}': nest_ic-=17; break;
            case '|': nest_pc+=223; break;
            case '"': nest_pc+=0x40; break;
            case '\'': nest_pc+=0x42; break;
            case '\n': nest_pc=0; nest_qc=0; break;
            case '.': case '!': case '?': nest_pc=0; break;
            case '#': nest_pc+=0x08; break;
            case '%': nest_pc+=0x76; break;
            case '$': nest_pc+=0x45; break;
            case '*': nest_pc+=0x35; break;
            case '-': nest_pc+=0x3; break;
            case '@': nest_pc+=0x72; break;
            case '&': nest_qc+=0x12; break;
            case ';': nest_qc/=3; break;
            case '\\': nest_pc+=0x29; break;
            case '/': nest_pc+=0x11; if (prior_last=='<') nest_qc+=74; break;
            case '=': nest_pc+=87; break;
            default: matched=false; break;
        }
        nest_bc = matched ? 0 : std::min<uint32_t>(301, nest_bc+1);
        if (nest_bc>300) { nest_ic=0; nest_pc=0; nest_qc=0; }

        if (trail_len < TRAIL_CAP) trail[trail_len++] = c;
        else {
            std::memmove(trail.data(), trail.data() + 1, TRAIL_CAP - 1);
            trail[TRAIL_CAP - 1] = c;
        }

        for (size_t i = 0; i < syn_nlm; ++i) ++syn_lm_dist[i];
        if (syn_nlm && syn_lm_dist[0] > TRAIL_CAP) {
            for (size_t i = 1; i < syn_nlm; ++i) {
                syn_lm_byte[i - 1] = syn_lm_byte[i];
                syn_lm_dist[i - 1] = syn_lm_dist[i];
                syn_lm_delim[i - 1] = syn_lm_delim[i];
            }
            --syn_nlm;
        }
        if (landmark(c)) {
            if (syn_nlm == 3) {
                syn_lm_byte[0] = syn_lm_byte[1]; syn_lm_byte[1] = syn_lm_byte[2];
                syn_lm_dist[0] = syn_lm_dist[1]; syn_lm_dist[1] = syn_lm_dist[2];
                syn_lm_delim[0] = syn_lm_delim[1]; syn_lm_delim[1] = syn_lm_delim[2];
                syn_nlm = 2;
            }
            syn_lm_byte[syn_nlm] = c;
            syn_lm_dist[syn_nlm] = 1;
            syn_lm_delim[syn_nlm] = delimiter_landmark(c);
            ++syn_nlm;
        }

        // Exact generic delimiter stack.  Mismatched closes repair top-down or
        // are ignored when absent, so malformed/binary input cannot trap state.
        switch (c) {
            case '(': push_kind(K_PAREN); break;
            case '[': push_kind(K_SQUARE); break;
            case '{': push_kind(K_BRACE); break;
            case ')': close_kind(K_PAREN); break;
            case ']': close_kind(K_SQUARE); break;
            case '}': close_kind(K_BRACE); break;
            default: break;
        }
        if (quote) {
            if (quote_escape) quote_escape = false;
            else if (c == '\\') quote_escape = true;
            else if ((quote == 1 && c == '\'') || (quote == 2 && c == '"')) quote = 0;
        } else if (c == '\'') quote = 1;
        else if (c == '"') quote = 2;
        if (c == '|' && quote == 0) bar_open = !bar_open;
        ++struct_pos;

    }
};

// ---------------------------------------------------------------------------
// Lightweight deterministic Dynamic Markov Compression bit-graph lane.
// This is a compact single-model reduction of the paq/pipr DMC forest: fixed
// point decaying counts, order-1 bytewise initial forest, edge-target cloning,
// and deterministic reset when the bounded graph is mature/full.
// ---------------------------------------------------------------------------
struct DmcNodeLite {
    uint32_t nx0 = 0, nx1 = 0;
    uint16_t c0 = 0, c1 = 0;
};
static_assert(sizeof(DmcNodeLite) == 12);

class DmcModelLite {
public:
    explicit DmcModelLite(uint32_t threshold = FUS_DMC_THRESHOLD,
                          int node_bits = (FUS_DMC_HICAP ? FUS_DMC_HICAP_NODE_BITS : FUS_DMC_NODE_BITS))
        : nodes_((size_t)1 << node_bits), threshold_(threshold), initial_threshold_(threshold) {
        initial_count_ = threshold < 1024 ? 2048 : 512;
        reset_graph();
    }

    inline void prepare_byte() noexcept {
        if ((extra_ >> 7) > nodes_.size()) reset_graph();
    }

    inline uint16_t input_q12() const noexcept {
        const DmcNodeLite &n = nodes_[curr_];
        if (n.c0 == n.c1) return 2048;
#if FUS_DMC_HICAP
        constexpr uint32_t alpha = FUS_DMC_ALPHA;
        uint32_t n0 = n.c0 + alpha;
        uint32_t n1 = n.c1 + alpha;
#else
        uint32_t n0 = n.c0 + 1u;
        uint32_t n1 = n.c1 + 1u;
#endif
        return (uint16_t)((n1 << 12) / (n0 + n1));
    }

    inline void update_bit(int bit) noexcept {
        uint32_t curr = curr_;
        DmcNodeLite &cur = nodes_[curr];
        uint32_t old0 = cur.c0, old1 = cur.c1;
        uint32_t n = bit ? old1 : old0;
        cur.c0 = (uint16_t)((((old0 << 6) - old0) >> 6) + ((1 - bit) << 10));
        cur.c1 = (uint16_t)((((old1 << 6) - old1) >> 6) + ((uint32_t)bit << 10));

#if FUS_DMC_HICAP
        constexpr uint32_t clone_t0 = FUS_DMC_T0 * 1024u;
        constexpr uint32_t clone_t1 = FUS_DMC_T1 * 1024u;
#else
        const uint32_t clone_t0 = threshold_;
        const uint32_t clone_t1 = threshold_;
#endif
        if (n > clone_t0) {
            uint32_t next = bit ? cur.nx1 : cur.nx0;
            uint32_t target0 = nodes_[next].c0;
            uint32_t target1 = nodes_[next].c1;
            uint32_t nn = target0 + target1;
            if (nn > n + clone_t1) {
                if (top_ < nodes_.size()) {
                    uint32_t clone0 = (uint32_t)((uint64_t)target0 * n / nn);
                    uint32_t clone1 = (uint32_t)((uint64_t)target1 * n / nn);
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
#if FUS_DMC_HICAP && FUS_DMC_RESET_FULL
                    reset_graph();
                    update_bit(bit);
                    return;
#else
                    extra_ += nn >> 10;
#endif
                }
            }
        }
        curr_ = bit ? nodes_[curr].nx1 : nodes_[curr].nx0;
        __builtin_prefetch(&nodes_[curr_], 0, 1);
    }

private:
    void reset_graph() noexcept {
        constexpr int TREE_NODES = 255;
        constexpr int INITIAL_TREES = 256;
        top_ = 0;
        curr_ = 0;
        threshold_ = initial_threshold_;
        threshold_fine_ = initial_threshold_ << 11;
        extra_ = 0;
        for (int tree = 0; tree < INITIAL_TREES; ++tree) {
            for (int i = 0; i < TREE_NODES; ++i) {
                size_t idx = top_;
                if (i < 127) {
                    nodes_[idx].nx0 = (uint32_t)(top_ + i + 1);
                    nodes_[idx].nx1 = (uint32_t)(top_ + i + 2);
                } else {
                    int leaf = i - 127;
                    uint32_t linked_root = (uint32_t)(leaf * 2 * TREE_NODES);
                    nodes_[idx].nx0 = linked_root;
                    nodes_[idx].nx1 = linked_root + TREE_NODES;
                }
                nodes_[idx].c0 = initial_count_;
                nodes_[idx].c1 = initial_count_;
                ++top_;
            }
        }
    }

    std::vector<DmcNodeLite> nodes_;
    size_t top_ = 0;
    uint32_t curr_ = 0;
    uint32_t threshold_ = 0, threshold_fine_ = 0, extra_ = 0;
    uint32_t initial_threshold_ = 0;
    uint16_t initial_count_ = 2048;
};

// ---------------------------------------------------------------------------
// Wave-2C detector-gated structured-domain sleeping plugins
// ---------------------------------------------------------------------------
// Lane blocks are deliberately eight-wide and eight-aligned in the mixer input
// array.  While a plugin is asleep its whole block remains bit-exact zero, so
// Mixer::predict/update can skip the NEON chunk.  The plugins below are causal
// byte-invariant parsers: prepare() runs once per byte, bit probes only consult
// already prepared state, and update_byte() runs after encoder/decoder have both
// revealed the same byte.

static constexpr int DOM_NUMCOL_BASE = ZIP_DOMAIN_END;
static constexpr int DOM_FIXEDREC_BASE = ZIP_DOMAIN_END + 8;
static constexpr int DOM_OSDB_BASE = ZIP_DOMAIN_END + 16;

static inline uint8_t dom_bit_of(uint8_t byte, int bitpos) noexcept {
    return (uint8_t)((byte >> (7 - bitpos)) & 1u);
}

static inline bool dom_prefix_matches(uint8_t prediction, int bitpos, uint8_t partial) noexcept {
    return bitpos == 0 || partial == (uint8_t)(prediction >> (8 - bitpos));
}

static inline int16_t dom_q12_input(uint32_t q12) noexcept {
    return (q12 == 0 || q12 == 2048) ? 0 : G_TAB.stretch12[q12 & 4095u];
}

static inline uint64_t dom_packed2(uint64_t a, uint64_t b, uint64_t ns) noexcept {
    return hash64(ns ^ a * 0x9E3779B97F4A7C15ULL ^ b * 0xC2B2AE3D27D4EB4FULL);
}

static inline uint64_t dom_packed4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t ns) noexcept {
    return hash64(ns ^ a * 0x9E3779B97F4A7C15ULL ^ b * 0xC2B2AE3D27D4EB4FULL ^
                  c * 0x165667B19E3779F9ULL ^ d * 0xD6E8FEB866593D39ULL);
}

static inline uint64_t dom_lane_key(uint64_t namespace_, uint32_t stride, uint32_t col,
                                    uint64_t x, uint64_t y, uint64_t z) noexcept {
    return (namespace_ << 60) | ((uint64_t)(stride & 255u) << 48) |
           ((uint64_t)(col & 255u) << 40) | ((x & 0xffffu) << 20) |
           ((y & 0xfffu) << 8) | (z & 0xffu);
}

// Compact exact-key binary-count table with first-use neutrality.  This is a
// reduced C++ counterpart of the Rust BinaryContextTable: exact resident keys,
// two-way direct-mapped associativity, deterministic collision replacement,
// compact counts with the same 31-count halving rule, and zero output until a
// context has causal evidence.
class BinaryContextTableLite {
public:
    BinaryContextTableLite(uint32_t slots = 1u << 14, uint32_t ways = 2)
        : slots_(slots), mask_(slots - 1), ways_(ways) {
        // slots are fixed powers of two in all plugin instantiations.  The
        // backing store is demand-zeroed on the first active context probe so
        // sleeping domain plugins cost neither allocation nor cache traffic.
    }

    inline void mark_inactive() noexcept {
        active_ = false;
        participating_ = false;
        q12_ = 0;
        update_index_ = 0;
    }

    inline void prepare(uint64_t context, bool active, uint8_t bitctx) noexcept {
        active_ = active;
        participating_ = false;
        q12_ = 0;
        update_index_ = 0;
        pending_key_ = 0;
        if (!active) return;
        ensure();
        uint64_t key = hash64(context ^ (uint64_t)bitctx * 0xD1342543DE82EF95ULL) | 1u;
        pending_key_ = key;
        uint32_t home = (uint32_t)(hash64(key) & mask_);
        size_t base = (size_t)home * ways_;
        size_t first_empty = SIZE_MAX;
        size_t found = SIZE_MAX;
        for (uint32_t w = 0; w < ways_; ++w) {
            size_t idx = base + w;
            if (entries_[idx].key == key) {
                found = idx;
                break;
            }
            if (entries_[idx].key == 0 && first_empty == SIZE_MAX) first_empty = idx;
        }
        if (found != SIZE_MAX) {
            update_index_ = found;
            uint32_t z = entries_[found].n0, o = entries_[found].n1;
            if (z + o != 0) {
                q12_ = (uint16_t)(((o + 1) * 4095u) / (z + o + 2));
                participating_ = true;
            }
        } else if (first_empty != SIZE_MAX) {
            update_index_ = first_empty;
        } else {
            update_index_ = base + ((key >> 63) & 1u);
        }
    }

    inline uint16_t prediction_q12() const noexcept {
        return participating_ ? q12_ : 0;
    }

    inline void update(int bit) noexcept {
        if (!active_) return;
        Entry &e = entries_[update_index_];
        if (e.key != pending_key_) {
            e.key = pending_key_;
            e.n0 = 0;
            e.n1 = 0;
        }
        uint32_t n0 = e.n0, n1 = e.n1;
        if (n0 + n1 >= 31) {
            n0 >>= 1;
            n1 >>= 1;
        }
        if (bit) ++n1; else ++n0;
        e.n0 = (uint8_t)std::min<uint32_t>(n0, 255);
        e.n1 = (uint8_t)std::min<uint32_t>(n1, 255);
    }

    inline size_t memory_bytes() const noexcept { return entries_.size() * sizeof(Entry); }

private:
    struct Entry {
        uint64_t key = 0;
        uint8_t n0 = 0, n1 = 0;
    };
    inline void ensure() noexcept {
        if (entries_.empty()) entries_.resize(slots_ * ways_);
    }
    uint32_t slots_ = 0;
    uint32_t mask_ = 0;
    uint32_t ways_ = 2;
    std::vector<Entry> entries_;
    bool active_ = false;
    bool participating_ = false;
    size_t update_index_ = 0;
    uint16_t q12_ = 0;
    uint64_t pending_key_ = 0;
};

// Online fixed-record detector following the reduced paq8px RecordModel
// lineage used by Rust v15.  One instance is shared by NUMCOL and the
// fixed-record byte-mass plugin, including its causal 8KiB byte ring.
class SharedRecordDetector {
public:
    static constexpr uint32_t RING = 8192;
    static constexpr uint32_t MINR = 4;
    static constexpr uint32_t MAXR = 1024;

    SharedRecordDetector() { reset(); }

    inline void reset() noexcept {
        std::memset(cpos_, 0, sizeof(cpos_));
        rlength_[0] = rlength_[1] = rlength_[2] = 0;
        rcount_[0] = rcount_[1] = 0;
        ring_.fill(0);
        stat_promotions = 0;
    }

    inline uint8_t byte_at(size_t pos, size_t back) const noexcept {
        if (back == 0 || back > pos || back >= RING) return 0;
        return ring_[(pos - back) & (RING - 1)];
    }

    inline uint32_t active_length() const noexcept { return rlength_[0]; }

    inline void update_byte(uint8_t v, size_t p) noexcept {
        uint32_t c = v;
        uint32_t base = c * 4;
        uint32_t p1 = cpos_[base];
        uint32_t p2 = cpos_[base + 1];
        uint32_t p3 = cpos_[base + 2];
        uint32_t p4 = cpos_[base + 3];
        uint32_t pu = (uint32_t)p;
        uint32_t r = pu - p1;
        if (r >= MINR && r <= MAXR && r == p1 - p2 && r == p2 - p3 &&
            (r > 32 || r == p3 - p4) &&
            (r > 10 || (byte_at(p, 5 * (size_t)r) == v && byte_at(p, 6 * (size_t)r) == v))) {
            if (r == rlength_[1]) {
                ++rcount_[0];
            } else if (r == rlength_[2]) {
                ++rcount_[1];
            } else if (rcount_[0] > rcount_[1]) {
                rlength_[2] = r;
                rcount_[1] = 1;
            } else {
                rlength_[1] = r;
                rcount_[0] = 1;
            }
        }

        for (int i = 0; i < 2; ++i) {
            uint32_t cand = rlength_[i + 1];
            if (!cand) continue;
            int thresh = std::max(0, 12 - (31 - __builtin_clz(cand)));
            if ((int)rcount_[i] > thresh) {
                if (rlength_[0] != cand) {
                    if (cand > rlength_[0] && rlength_[0] != 0 && cand % rlength_[0] == 0 &&
                        rlength_[0] > 32 && cand == rlength_[0] * 2) {
                        rcount_[0] >>= 1;
                        rcount_[1] >>= 1;
                        continue;
                    }
                    rlength_[0] = cand;
                    rcount_[i] = 0;
                    ++stat_promotions;
                } else {
                    rcount_[i] >>= 2;
                }
                if ((uint64_t)cand << 4 > rlength_[1 + (i ^ 1)]) rcount_[i ^ 1] = 0;
            }
        }

        cpos_[base + 3] = p3;
        cpos_[base + 2] = p2;
        cpos_[base + 1] = p1;
        cpos_[base] = pu;
        ring_[p & (RING - 1)] = v;
    }

    uint32_t stat_promotions = 0;

private:
    uint32_t cpos_[256 * 4]{};
    uint32_t rlength_[3]{};
    uint32_t rcount_[2]{};
    std::array<uint8_t, RING> ring_{};
};

// NUMCOL-lite: strict fixed-column exact replication, small vertical integer
// progression, and validated modular carry propagation.  This is a direct
// mechanism port of Rust numcol_experts.rs, sharing rather than duplicating
// the record detector/ring.
class NumColExpertsLite {
public:
    static constexpr int MAX_COL = 128;
    static constexpr int MAX_LAG = 24;
    static constexpr uint32_t REP_MIN_TOTAL = 12;
    static constexpr uint32_t REP_MIN_CHANGES = 2;
    static constexpr uint32_t PROG_MIN_TOTAL = 12;
    static constexpr uint32_t PROG_MIN_BEST = 10;

    NumColExpertsLite()
        : rep_table_(1u << 14, 2), vprog_table_(1u << 14, 2), carry_table_(1u << 14, 2) {
        reset_column_stats();
    }

    inline void reset_column_stats() noexcept {
        std::memset(rep_total_, 0, sizeof(rep_total_));
        std::memset(rep_hits_, 0, sizeof(rep_hits_));
        std::memset(rep_changes_, 0, sizeof(rep_changes_));
        std::memset(rep_prev_source_, 0, sizeof(rep_prev_source_));
        exact_rep_pairs_ = 0;
        rows_observed_ = 0;
        prewake_expired_ = false;
        std::memset(vert_total_, 0, sizeof(vert_total_));
        std::memset(vert_delta_counts_, 0, sizeof(vert_delta_counts_));
    }

    static inline bool pair_mature(uint32_t total, uint32_t hits, uint32_t changes) noexcept {
        return total >= REP_MIN_TOTAL && hits == total && changes >= REP_MIN_CHANGES;
    }

    inline bool pair_is_mature(int col, int lag) const noexcept {
        return pair_mature(rep_total_[col][lag], rep_hits_[col][lag], rep_changes_[col][lag]);
    }

    inline bool progression_best(int col, uint8_t &delta, uint32_t &votes) const noexcept {
        uint32_t total = vert_total_[col];
        if (total < PROG_MIN_TOTAL) return false;
        int best_delta = 0;
        uint32_t best_count = 0;
        for (int d = 1; d < 16; ++d) {
            uint32_t n = vert_delta_counts_[col][d];
            if (n > best_count) {
                best_count = n;
                best_delta = d;
            }
        }
        if (best_count >= PROG_MIN_BEST && best_count * 10 >= total * 9) {
            delta = (uint8_t)best_delta;
            votes = best_count;
            return true;
        }
        return false;
    }

    inline bool has_progression() const noexcept {
        uint8_t d;
        uint32_t v;
        for (int c = 0; c < MAX_COL; ++c) if (progression_best(c, d, v)) return true;
        return false;
    }

    inline bool carry_compatible(int col) const noexcept {
        uint32_t total = vert_total_[col];
        if (total < PROG_MIN_TOTAL) return false;
        uint32_t small = vert_delta_counts_[col][0] + vert_delta_counts_[col][1];
        return small * 10 >= total * 9;
    }

    inline void prepare(size_t pos, const SharedRecordDetector &det) noexcept {
        rep_active_ = false;
        vprog_active_ = false;
        carry_active_ = false;
        rep_lag_ = 0;
        col_ = 0;
        rep_table_.mark_inactive();
        vprog_table_.mark_inactive();
        carry_table_.mark_inactive();
        uint32_t r32 = det.active_length();
        if (!awake_ || r32 == 0 || r32 > MAX_COL) return;
        int r = (int)r32;
        int col = (int)(pos % (uint32_t)r);
        col_ = col;
        ++stat_awake_bytes_;

        int maxlag = std::min(col, MAX_LAG);
        int best_lag = 0;
        uint32_t best_hits = 0;
        for (int lag = 1; lag <= maxlag; ++lag) {
            if (pair_is_mature(col, lag) && rep_hits_[col][lag] > best_hits) {
                best_hits = rep_hits_[col][lag];
                best_lag = lag;
            }
        }
        if (best_lag) {
            rep_active_ = true;
            rep_lag_ = best_lag;
            rep_source_ = det.byte_at(pos, (size_t)best_lag);
            rep_pair_hits_ = best_hits;
            ++stat_rep_active_;
        }

        if (pos >= (size_t)r) {
            uint8_t delta;
            uint32_t votes;
            if (progression_best(col, delta, votes)) {
                int n = det.byte_at(pos, (size_t)r);
                vprog_prediction_ = (uint8_t)((n + delta) & 255);
                vprog_delta_ = delta;
                vprog_votes_ = votes;
                vprog_active_ = true;
                ++stat_vprog_active_;
            }
        }

        if (pos >= (size_t)r && carry_compatible(col)) {
            int max_width = std::min(col, 3);
            int width = 0;
            uint8_t inc = 0;
            for (int w = 1; w <= max_width; ++w) {
                uint8_t cand_inc;
                uint32_t cand_votes;
                if (progression_best(col - w, cand_inc, cand_votes)) {
                    width = w;
                    inc = cand_inc;
                }
            }
            if (width) {
                bool lower_ok = true;
                uint32_t old0 = det.byte_at(pos, (size_t)r + width);
                uint32_t cur0 = det.byte_at(pos, (size_t)width);
                uint32_t sum0 = old0 + inc;
                bool carry = sum0 >= 256;
                lower_ok &= cur0 == (sum0 & 255u);
                for (int i = 1; i < width; ++i) {
                    int back_cur = width - i;
                    uint32_t old = det.byte_at(pos, (size_t)r + back_cur);
                    uint32_t cur = det.byte_at(pos, (size_t)back_cur);
                    uint32_t sum = old + (carry ? 1u : 0u);
                    carry = sum >= 256;
                    lower_ok &= cur == (sum & 255u);
                }
                if (lower_ok) {
                    int old_target = det.byte_at(pos, (size_t)r);
                    carry_prediction_ = (uint8_t)((old_target + (carry ? 1 : 0)) & 255);
                    carry_inc_ = inc;
                    carry_width_ = (uint8_t)width;
                    carry_active_ = true;
                    ++stat_carry_active_;
                }
            }
        }
    }

    inline void fill_inputs(int bitpos, uint8_t partial, uint8_t bitctx, int16_t *out) const noexcept {
        // The non-const table probes are performed by fill_inputs_mut(); this
        // helper is never called.  Kept private-by-convention through constness.
        (void)bitpos; (void)partial; (void)bitctx; (void)out;
    }

    inline void fill_inputs_mut(int bitpos, uint8_t partial, uint8_t bitctx, int16_t *out) noexcept {
        for (int i = 0; i < 8; ++i) out[i] = 0;
        if (!awake_) return;
        if (rep_active_) {
            uint64_t sb = dom_bit_of(rep_source_, bitpos);
            uint64_t pm = dom_prefix_matches(rep_source_, bitpos, partial) ? 1 : 0;
            uint64_t x = ((uint64_t)rep_lag_ << 1) | sb;
            uint64_t key = dom_lane_key(1, stride_, (uint32_t)col_, x, 0, pm);
            rep_table_.prepare(key, true, bitctx);
            out[0] = dom_q12_input(rep_table_.prediction_q12());
            if (pm) {
                uint64_t h = std::min<uint32_t>(rep_pair_hits_, 4096);
                uint64_t lift = (2047ull * h) / (h + 8);
                uint32_t q = (uint32_t)std::min<uint64_t>(2048 + lift, 4095);
                int mag = G_TAB.stretch12[q];
                out[1] = (int16_t)(dom_bit_of(rep_source_, bitpos) ? mag : -mag);
            }
        } else {
            rep_table_.mark_inactive();
        }
        if (vprog_active_) {
            uint64_t pb = dom_bit_of(vprog_prediction_, bitpos);
            uint64_t pm = dom_prefix_matches(vprog_prediction_, bitpos, partial) ? 1 : 0;
            uint64_t x = ((uint64_t)vprog_delta_ << 1) | pb;
            uint64_t key = dom_lane_key(2, stride_, (uint32_t)col_, x, 0, pm);
            vprog_table_.prepare(key, true, bitctx);
            out[2] = dom_q12_input(vprog_table_.prediction_q12());
            if (pm) {
                uint64_t h = std::min<uint32_t>(vprog_votes_, 4096);
                uint64_t lift = (2047ull * h) / (h + 8);
                uint32_t q = (uint32_t)std::min<uint64_t>(2048 + lift, 4095);
                int mag = G_TAB.stretch12[q];
                out[3] = (int16_t)(dom_bit_of(vprog_prediction_, bitpos) ? mag : -mag);
            }
        } else {
            vprog_table_.mark_inactive();
        }
        if (carry_active_) {
            uint64_t pb = dom_bit_of(carry_prediction_, bitpos);
            uint64_t pm = dom_prefix_matches(carry_prediction_, bitpos, partial) ? 1 : 0;
            uint64_t x = ((uint64_t)carry_inc_ << 4) | ((uint64_t)carry_width_ << 1) | pb;
            uint64_t key = dom_lane_key(3, stride_, (uint32_t)col_, x, 0, pm);
            carry_table_.prepare(key, true, bitctx);
            out[4] = dom_q12_input(carry_table_.prediction_q12());
            if (pm) {
                uint64_t h = std::min<uint32_t>(vert_total_[col_], 4096);
                uint64_t lift = (2047ull * h) / (h + 8);
                uint32_t q = (uint32_t)std::min<uint64_t>(2048 + lift, 4095);
                int mag = G_TAB.stretch12[q];
                out[5] = (int16_t)(dom_bit_of(carry_prediction_, bitpos) ? mag : -mag);
            }
        } else {
            carry_table_.mark_inactive();
        }
    }

    inline void update_bit(int bit) noexcept {
        rep_table_.update(bit);
        vprog_table_.update(bit);
        carry_table_.update(bit);
    }

    inline void update_byte(uint8_t byte, size_t pos, const SharedRecordDetector &det) noexcept {
        if (rep_active_ && byte == rep_source_) ++stat_rep_exact_;
        if (vprog_active_ && byte == vprog_prediction_) ++stat_vprog_exact_;
        if (carry_active_ && byte == carry_prediction_) ++stat_carry_exact_;
        uint32_t r32 = det.active_length();
        if ((uint32_t)stride_ != r32) {
            stride_ = (int)r32;
            reset_column_stats();
        }
        if (r32 != 0 && r32 <= MAX_COL && pos >= r32) {
            [[maybe_unused]] int r = (int)r32;
            int col = (int)(pos % r32);
            if (col == 0) {
                ++rows_observed_;
                // Evidence should mature after about a dozen rows.  Bound the
                // expensive prewake scan to 128 rows per confirmed stride so
                // non-target inputs return to cheap exact-zero sleep.
                if (!awake_ && rows_observed_ > 128) prewake_expired_ = true;
            }
            if (awake_ || !prewake_expired_) {
            for (int lag = 1; lag <= std::min(col, MAX_LAG); ++lag) {
                bool was = pair_is_mature(col, lag);
                uint8_t source = det.byte_at(pos, (size_t)lag);
                uint32_t total = rep_total_[col][lag] + 1;
                rep_total_[col][lag] = total;
                if (byte == source) ++rep_hits_[col][lag];
                if (total > 1 && source != rep_prev_source_[col][lag]) ++rep_changes_[col][lag];
                rep_prev_source_[col][lag] = source;
                bool now = pair_is_mature(col, lag);
                if (!was && now) ++exact_rep_pairs_;
                else if (was && !now && exact_rep_pairs_) --exact_rep_pairs_;
            }
            uint8_t prev = det.byte_at(pos, (size_t)r);
            uint32_t delta = (uint32_t)((int)byte - (int)prev) & 255u;
            ++vert_total_[col];
            if (delta < 16) ++vert_delta_counts_[col][delta];
            if (!awake_ && exact_rep_pairs_ >= 3 && has_progression()) {
                awake_ = true;
                wake_pos_ = pos;
            }
            }
        }
        ++stat_bytes_;
    }

    inline bool awake() const noexcept { return awake_; }

    inline std::string report() const noexcept {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "numcol{awake=%d wakepos=%zu rlen=%d bytes=%llu active=%llu rep=%llu vprog=%llu carry=%llu exact=%llu/%llu/%llu pairs=%u}",
            (int)awake_, wake_pos_, stride_, (unsigned long long)stat_bytes_,
            (unsigned long long)stat_awake_bytes_, (unsigned long long)stat_rep_active_,
            (unsigned long long)stat_vprog_active_, (unsigned long long)stat_carry_active_,
            (unsigned long long)stat_rep_exact_, (unsigned long long)stat_vprog_exact_,
            (unsigned long long)stat_carry_exact_, exact_rep_pairs_);
        return std::string(buf);
    }

private:
    uint32_t rep_total_[MAX_COL][MAX_LAG + 1]{};
    uint32_t rep_hits_[MAX_COL][MAX_LAG + 1]{};
    uint32_t rep_changes_[MAX_COL][MAX_LAG + 1]{};
    uint8_t rep_prev_source_[MAX_COL][MAX_LAG + 1]{};
    uint32_t exact_rep_pairs_ = 0;
    uint32_t vert_total_[MAX_COL]{};
    uint32_t vert_delta_counts_[MAX_COL][16]{};
    bool awake_ = false;
    size_t wake_pos_ = 0;
    int stride_ = 0;
    uint32_t rows_observed_ = 0;
    bool prewake_expired_ = false;
    BinaryContextTableLite rep_table_, vprog_table_, carry_table_;
    int col_ = 0;
    int rep_lag_ = 0;
    uint8_t rep_source_ = 0;
    uint32_t rep_pair_hits_ = 0;
    bool rep_active_ = false;
    uint8_t vprog_prediction_ = 0;
    uint8_t vprog_delta_ = 0;
    uint32_t vprog_votes_ = 0;
    bool vprog_active_ = false;
    uint8_t carry_prediction_ = 0;
    uint8_t carry_inc_ = 0;
    uint8_t carry_width_ = 0;
    bool carry_active_ = false;
    uint64_t stat_bytes_ = 0;
    uint64_t stat_awake_bytes_ = 0;
    uint64_t stat_rep_active_ = 0;
    uint64_t stat_vprog_active_ = 0;
    uint64_t stat_carry_active_ = 0;
    uint64_t stat_rep_exact_ = 0;
    uint64_t stat_vprog_exact_ = 0;
    uint64_t stat_carry_exact_ = 0;
};

// Exact-key coherent byte histogram used by byte-mass domain lanes.  Counts
// are compact u8 units; first-use contexts emit nothing, and residual-family
// histograms store actual-minus-prediction modulo 256 exactly as in the Rust
// SAOSPEC histograms.
class ByteMassHistTableLite {
public:
    explicit ByteMassHistTableLite(uint32_t slots = 2048, uint32_t ways = 2,
                                   uint8_t unit = 8, uint32_t total_limit = 1024)
        : slots_(slots), mask_(slots - 1), ways_(ways), unit_(unit), total_limit_(total_limit) {}

    inline void mark_inactive() noexcept {
        active_ = false;
        participating_ = false;
    }

    inline void prepare(uint64_t context, bool active, int prediction) noexcept {
        active_ = active;
        participating_ = false;
        prediction_ = prediction;
        pending_key_ = 0;
        update_index_ = 0;
        if (!active) return;
        ensure();
        uint64_t key = context | 1u;
        pending_key_ = key;
        uint32_t home = (uint32_t)(hash64(key) & mask_);
        size_t base = (size_t)home * ways_;
        size_t first_empty = SIZE_MAX;
        size_t found = SIZE_MAX;
        for (uint32_t w = 0; w < ways_; ++w) {
            size_t idx = base + w;
            if (entries_[idx].key == key && entries_[idx].total != 0) {
                found = idx;
                break;
            }
            if (entries_[idx].total == 0 && first_empty == SIZE_MAX) first_empty = idx;
        }
        if (found != SIZE_MAX) {
            update_index_ = found;
            build_cum(entries_[found]);
            participating_ = true;
        } else if (first_empty != SIZE_MAX) {
            update_index_ = first_empty;
        } else {
            update_index_ = base + ((key >> 63) & 1u);
        }
    }

    inline void bit_window_masses(int bitpos, uint8_t partial, uint64_t &n0, uint64_t &n1) const noexcept {
        int range = 1 << (7 - bitpos);
        int base = (bitpos == 0) ? 0 : (((int)partial << (8 - bitpos)) & 0xff);
        n0 = (uint64_t)(cum_[base + range] - cum_[base]);
        n1 = (uint64_t)(cum_[base + 2 * range] - cum_[base + range]);
    }

    inline uint16_t input_q12(int bitpos, uint8_t partial) const noexcept {
        if (!participating_) return 0;
        uint64_t n0, n1;
        bit_window_masses(bitpos, partial, n0, n1);
        if (n0 + n1 == 0) return 0;
        uint64_t q = ((n1 + 1) * 4095ull) / (n0 + n1 + 2);
        return (uint16_t)std::min<uint64_t>(q, 4095);
    }

    static inline std::pair<int16_t, int16_t> evidence_pair(uint64_t n0, uint64_t n1) noexcept {
        uint64_t raw_sum = n0 + n1;
        if (raw_sum == 0) return {0, 0};
        uint32_t bits = 64u - (uint32_t)__builtin_clzll(raw_sum);
        uint32_t shift = bits > 10 ? bits - 10 : 0;
        uint64_t sum_small = raw_sum >> shift;
        uint64_t n1s = (n1 >> shift) + 1;
        uint64_t dt = (1ull << 30) / (sum_small + 2);
        uint64_t p1 = ((n1s << 12) * dt) >> 30;
        uint32_t p1c = (uint32_t)std::min<uint64_t>(p1, 4095);
        int stretched = G_TAB.stretch12[p1c];
        int a = (stretched * 128) >> 8;
        int b = (((int)p1c - 2048) * 128) >> 9;
        return {(int16_t)a, (int16_t)b};
    }

    inline std::pair<int16_t, int16_t> input_pair(int bitpos, uint8_t partial) const noexcept {
        if (!participating_) return {0, 0};
        uint64_t n0, n1;
        bit_window_masses(bitpos, partial, n0, n1);
        return evidence_pair(n0, n1);
    }

    inline void update(uint8_t actual) noexcept {
        if (!active_) return;
        Entry &e = entries_[update_index_];
        if (e.key != pending_key_) {
            e.key = pending_key_;
            e.total = 0;
            e.counts.fill(0);
        }
        if (e.total >= total_limit_) {
            uint32_t total = 0;
            for (uint8_t &x : e.counts) {
                x >>= 1;
                total += x;
            }
            e.total = (uint16_t)total;
        }
        int pred = ((prediction_ % 256) + 256) & 255;
        int bin = (((int)actual - pred) & 255);
        uint8_t &c = e.counts[bin];
        uint32_t add = std::min<uint32_t>(unit_, 255u - c);
        c = (uint8_t)(c + add);
        e.total = (uint16_t)std::min<uint32_t>(65535u, (uint32_t)e.total + add);
    }

    inline size_t memory_bytes() const noexcept { return entries_.size() * sizeof(Entry); }

private:
    struct Entry {
        uint64_t key = 0;
        uint16_t total = 0;
        std::array<uint8_t, 256> counts{};
    };

    inline void ensure() noexcept {
        if (entries_.empty()) entries_.resize(slots_ * ways_);
    }

    inline void build_cum(const Entry &e) noexcept {
        int pred = ((prediction_ % 256) + 256) & 255;
        uint32_t acc = 0;
        for (int v = 0; v < 256; ++v) {
            cum_[v] = acc;
            int bin = ((v - pred) & 255);
            acc += e.counts[bin];
        }
        cum_[256] = acc;
    }

    uint32_t slots_ = 0;
    uint32_t mask_ = 0;
    uint32_t ways_ = 2;
    uint8_t unit_ = 8;
    uint32_t total_limit_ = 1024;
    std::vector<Entry> entries_;
    bool active_ = false;
    bool participating_ = false;
    size_t update_index_ = 0;
    uint64_t pending_key_ = 0;
    int prediction_ = 0;
    std::array<uint32_t, 257> cum_{};
};

// Generalized SAOSPEC-style fixed-record specialist.  It combines a strict
class FixedRecordExpertsLite {
private:
    struct ColStats {
        uint32_t total = 0;
        uint32_t zero = 0;
        uint32_t distinct = 0;
        std::array<uint32_t, 16> delta{};
        std::array<uint64_t, 4> seen{};
    };
    struct FamilyState {
        bool active = false;
        uint64_t key = 0;
        int prediction = 0;
    };

public:
    static constexpr int MAX_COL = 128;
    static constexpr int FAMILIES = 4;

    FixedRecordExpertsLite()
        : hists_{ByteMassHistTableLite(2048, 2, 16, 4096),
                 ByteMassHistTableLite(2048, 2, 16, 4096),
                 ByteMassHistTableLite(2048, 2, 16, 4096),
                 ByteMassHistTableLite(2048, 2, 16, 4096)} {
        reset_column_stats();
    }

    inline void reset_column_stats() noexcept {
        for (auto &c : col_) {
            c.total = 0;
            c.zero = 0;
            c.distinct = 0;
            c.delta.fill(0);
            c.seen.fill(0);
        }
        global_seen_.fill(0);
        global_distinct_ = 0;
        rows_observed_ = 0;
        prewake_expired_ = false;
    }

    static inline int delta_class(int delta) noexcept {
        if (delta == 0) return 0;
        if (delta == 1) return 1;
        if (delta == -1) return 2;
        if (delta >= 2 && delta <= 4) return 3;
        if (delta >= -4 && delta <= -2) return 4;
        if (delta >= 5 && delta <= 16) return 5;
        if (delta >= -16 && delta <= -5) return 6;
        if (delta >= 17 && delta <= 64) return 7;
        if (delta >= -64 && delta <= -17) return 8;
        if (delta >= 65 && delta <= 127) return 9;
        return 10;
    }

    inline bool progression_best(int col, uint8_t &delta, uint32_t &votes) const noexcept {
        uint32_t total = col_[col].total;
        if (total < 12) return false;
        int best_delta = 0;
        uint32_t best_count = 0;
        for (int d = 1; d < 16; ++d) {
            uint32_t n = col_[col].delta[d];
            if (n > best_count) {
                best_count = n;
                best_delta = d;
            }
        }
        if (best_count >= 10 && best_count * 10 >= total * 9) {
            delta = (uint8_t)best_delta;
            votes = best_count;
            return true;
        }
        return false;
    }

    inline bool high_persistent(int col) const noexcept {
        const ColStats &c = col_[col];
        if (c.total < 8) return false;
        return c.delta[0] * 10 >= c.total * 8 || c.distinct <= 4;
    }

    inline bool integer_like_group(int g) const noexcept {
        int base = g * 4;
        if (base + 3 >= MAX_COL) return false;
        uint8_t d;
        uint32_t v;
        if (progression_best(base, d, v)) return true;
        const ColStats &c = col_[base];
        if (c.total < 8) return false;
        uint32_t small01 = c.delta[0] + c.delta[1];
        return small01 * 10 >= c.total * 8;
    }

    inline bool float_like_group(int g) const noexcept {
        int base = g * 4;
        if (base + 3 >= MAX_COL) return false;
        const ColStats &hi = col_[base + 3];
        if (hi.total < 8 || hi.distinct > 32) return false;
        bool hi_calm = hi.delta[0] * 10 >= hi.total * 6 || hi.distinct <= 8;
        bool low_varied = col_[base].distinct >= 8 || col_[base + 1].distinct >= 8 || col_[base + 2].distinct >= 8;
        return hi_calm && low_varied;
    }

    inline bool generic_signature(int r) const noexcept {
        if (r < 8 || r > MAX_COL || (r & 3) != 0 || rows_observed_ < 32 || global_distinct_ < 8) return false;
        int structured = 0, variable = 0, progress = 0, highgroups = 0, floatgroups = 0;
        for (int c = 0; c < r; ++c) {
            const ColStats &s = col_[c];
            if (s.total < 8) continue;
            uint32_t small = s.delta[0] + s.delta[1] + s.delta[2] + s.delta[15];
            if (small * 10 >= s.total * 8 || s.distinct <= 4) ++structured;
            if (s.distinct >= 2) ++variable;
            uint8_t dd;
            uint32_t vv;
            if (progression_best(c, dd, vv)) ++progress;
        }
        for (int g = 0; g < r / 4; ++g) {
            int base = g * 4;
            if (high_persistent(base + 2) && high_persistent(base + 3)) ++highgroups;
            if (float_like_group(g)) ++floatgroups;
        }
        int need_structured = std::max(5, std::min(12, r / 4));
        // Require a genuine small-increment counter/carry spine plus at least
        // one persistent or float-like four-byte field group.  Executable and
        // image-like binary matrices often have accidental low-cardinality
        // columns (mozilla/xray negative controls), but they do not have a
        // sustained exact vertical incrementer in the confirmed record frame.
        return structured >= need_structured && variable >= 4 && progress >= 2 &&
               (highgroups != 0 || floatgroups != 0);
    }

    static inline int lower_cmp(const SharedRecordDetector &det, size_t pos, int r, int col,
                                int target, int start) noexcept {
        int j = target;
        while (j > start) {
            --j;
            int back_cur = col - j;
            uint8_t cur = det.byte_at(pos, (size_t)back_cur);
            uint8_t prev = det.byte_at(pos, (size_t)back_cur + r);
            if (cur < prev) return -1;
            if (cur > prev) return 1;
        }
        return 0;
    }

    static inline uint8_t row_field_byte(const SharedRecordDetector &det, size_t pos, int rows_back,
                                         int r, int col, int j) noexcept {
        return det.byte_at(pos, (size_t)rows_back * r + (col - j));
    }

    static inline long long mod256ll(long long x) noexcept {
        long long r = x % 256;
        return r < 0 ? r + 256 : r;
    }

    static inline int mod256i128(__int128 x) noexcept {
        __int128 r = x % 256;
        if (r < 0) r += 256;
        return (int)r;
    }

    // Generalized little-endian vertical-linear plus causal-low-prefix modular
    // carry correction.  start/end are schema column bounds; col is the byte
    // currently being prepared.  Returns the predicted byte and low-prefix error.
    static inline std::pair<int, long long> carry_prediction(const SharedRecordDetector &det,
                                                             size_t pos, int r, int col,
                                                             int start, int end) noexcept {
        uint64_t x1 = 0, x2 = 0;
        for (int j = start; j < end; ++j) {
            int sh = 8 * (j - start);
            x1 |= (uint64_t)row_field_byte(det, pos, 1, r, col, j) << sh;
            x2 |= (uint64_t)row_field_byte(det, pos, 2, r, col, j) << sh;
        }
        __int128 pred = 2 * (__int128)x1 - (__int128)x2;
        int lowbits = 8 * (col - start);
        uint64_t modulus64 = 1ull << lowbits;
        __int128 modulus = (__int128)modulus64;
        uint64_t actual_low = 0;
        for (int j = start; j < col; ++j) {
            actual_low |= (uint64_t)det.byte_at(pos, (size_t)(col - j)) << (8 * (j - start));
        }
        __int128 pred_low = pred % modulus;
        if (pred_low < 0) pred_low += modulus;
        __int128 err128 = (__int128)actual_low - pred_low;
        __int128 half = modulus / 2;
        if (err128 >= half) err128 -= modulus;
        else if (err128 < -half) err128 += modulus;
        __int128 adjusted = pred + err128;
        int shift = 8 * (col - start);
        __int128 bytev = adjusted >> shift;
        return {mod256i128(bytev), (long long)err128};
    }

    inline void activate(int fam, uint64_t key, int prediction) noexcept {
        states_[fam].active = true;
        states_[fam].key = key;
        states_[fam].prediction = prediction;
        hists_[fam].prepare(key, true, prediction);
        ++stat_prepare_active_[fam];
    }

    inline void prepare(size_t pos, const SharedRecordDetector &det) noexcept {
        for (int f = 0; f < FAMILIES; ++f) {
            states_[f].active = false;
            hists_[f].mark_inactive();
        }
        uint32_t r32 = det.active_length();
        if (!awake_ || poisoned_ || r32 == 0 || r32 != (uint32_t)stride_ || r32 > MAX_COL || pos < 2 * r32) return;
        int r = (int)r32;
        int col = (int)(pos % r32);

        // Generic fixed-stride path.  Four-byte little-endian groups are the
        // dominant binary sensor/catalog layout; positions outside aligned
        // groups still receive only exact-zero lanes.
        int off = col & 3;
        int g = col >> 2;
        int base = g * 4;
        bool intlike = integer_like_group(g);
        bool floatlike = !intlike && float_like_group(g);

        if (off >= 2 && high_persistent(col)) {
            uint8_t n = det.byte_at(pos, (size_t)r);
            uint8_t nn = det.byte_at(pos, (size_t)2 * r);
            int d = (int)n - (int)nn;
            if (d > 127) d -= 256;
            if (d < -128) d += 256;
            int q = delta_class(d);
            int cmp = lower_cmp(det, pos, r, col, col, base);
            uint64_t key = dom_packed4((uint64_t)r, (uint64_t)col, (uint64_t)q, (uint64_t)(cmp + 1), 0xF1E1D005DB000011ULL);
            activate(0, key, n);
        }
        if (intlike && off > 0) {
            auto cp = carry_prediction(det, pos, r, col, base, base + 4);
            long long err = cp.second;
            long long ae = err < 0 ? -err : err;
            int mag = err == 0 ? 0 : (ae < 16 ? 1 : (ae < 256 ? 2 : (ae < 4096 ? 3 : 4)));
            int sign = err == 0 ? 0 : (err > 0 ? 1 : 2);
            uint64_t key = dom_packed4((uint64_t)r, (uint64_t)col, (uint64_t)sign, (uint64_t)mag, 0xF1E1D005DB000012ULL);
            activate(1, key, cp.first);
        }
        if (floatlike && off <= 2) {
            uint64_t prev = off == 0 ? 0 : det.byte_at(pos, 1);
            uint64_t key = dom_packed4((uint64_t)r, (uint64_t)col, (uint64_t)off, prev, 0xF1E1D005DB000013ULL);
            activate(2, key, 0);
        }
        if (floatlike && off == 3) {
            uint64_t prev = det.byte_at(pos, 1);
            uint64_t key = dom_packed4((uint64_t)r, (uint64_t)col, prev, 0, 0xF1E1D005DB000014ULL);
            activate(3, key, 0);
        }
    }

    inline void fill_inputs_mut(int bitpos, uint8_t partial, int16_t *out) noexcept {
        for (int i = 0; i < 8; ++i) out[i] = 0;
        if (!awake_ || poisoned_) return;
        for (int f = 0; f < FAMILIES; ++f) {
            if (!states_[f].active) continue;
            std::pair<int16_t, int16_t> pr = hists_[f].input_pair(bitpos, partial);
            out[f * 2] = pr.first;
            out[f * 2 + 1] = pr.second;
        }
    }

    inline void update_bit(int bit) noexcept {
        (void)bit; // coherent byte-mass families train once per complete byte
    }

    inline void note_seen(ColStats &s, uint8_t byte) noexcept {
        uint64_t bit = 1ull << (byte & 63);
        uint64_t &word = s.seen[byte >> 6];
        if ((word & bit) == 0) {
            word |= bit;
            ++s.distinct;
        }
        bit = 1ull << (byte & 63);
        uint64_t &gw = global_seen_[byte >> 6];
        if ((gw & bit) == 0) {
            gw |= bit;
            ++global_distinct_;
        }
    }

    inline void update_byte(uint8_t byte, size_t pos, const SharedRecordDetector &det) noexcept {
        for (int f = 0; f < FAMILIES; ++f) {
            if (states_[f].active) {
                hists_[f].update(byte);
                ++stat_trained_[f];
            }
        }

        uint32_t r32 = det.active_length();
        if ((uint32_t)stride_ != r32) {
            if (awake_) {
                poisoned_ = true;
            } else {
                stride_ = (int)r32;
                reset_column_stats();
            }
        }
        if (!poisoned_ && r32 != 0 && r32 <= MAX_COL) {
            int col = (int)(pos % r32);
            if (col == 0) {
                ++rows_observed_;
                if (!awake_ && rows_observed_ > 128) prewake_expired_ = true;
            }
            if ((awake_ || !prewake_expired_) && pos >= r32) {
                ColStats &s = col_[col];
                uint8_t prev = det.byte_at(pos, r32);
                uint32_t delta = (uint32_t)((int)byte - (int)prev) & 255u;
                ++s.total;
                s.zero += byte == 0;
                if (delta < 16) ++s.delta[delta];
                note_seen(s, byte);
            }
        }

        if (!awake_) {
            if (r32 != 0 && r32 <= MAX_COL && generic_signature((int)r32)) {
                awake_ = true;
                wake_pos_ = pos;
            }
        }
        ++stat_bytes_;
    }

    inline bool awake() const noexcept { return awake_ && !poisoned_; }
    inline bool ever_awake() const noexcept { return awake_; }
    inline bool poisoned() const noexcept { return poisoned_; }

    inline std::string report() const noexcept {
        char buf[384];
        std::snprintf(buf, sizeof(buf),
            "fixedrec{awake=%d poisoned=%d wakepos=%zu rlen=%d rows=%u active=%llu/%llu/%llu/%llu trained=%llu/%llu/%llu/%llu}",
            (int)awake_, (int)poisoned_, wake_pos_, stride_, rows_observed_,
            (unsigned long long)stat_prepare_active_[0], (unsigned long long)stat_prepare_active_[1],
            (unsigned long long)stat_prepare_active_[2], (unsigned long long)stat_prepare_active_[3],
            (unsigned long long)stat_trained_[0], (unsigned long long)stat_trained_[1],
            (unsigned long long)stat_trained_[2], (unsigned long long)stat_trained_[3]);
        return std::string(buf);
    }

private:
    bool awake_ = false;
    bool poisoned_ = false;
    size_t wake_pos_ = 0;
    int stride_ = 0;
    uint32_t rows_observed_ = 0;
    bool prewake_expired_ = false;
    std::array<ColStats, MAX_COL> col_{};
    std::array<uint64_t, 4> global_seen_{};
    uint32_t global_distinct_ = 0;

    std::array<ByteMassHistTableLite, FAMILIES> hists_;
    std::array<FamilyState, FAMILIES> states_{};
    uint64_t stat_bytes_ = 0;
    uint64_t stat_prepare_active_[FAMILIES]{};
    uint64_t stat_trained_[FAMILIES]{};
};

// Concrete plugin hub.  The fixed-record detector/ring is shared by NUMCOL and
// FixedRecord; OSDBROW is an independent dynamic-row parser.  All three plugins
// preserve the same byte-boundary contract, so encoder and decoder replay bit-
// identical state without any plaintext lookahead.
class DomainPluginHub {
public:
    inline void prepare(size_t pos) noexcept {
        // Sleeping plugins need no per-byte probe at all: their tables were born
        // inactive and cannot become active mid-byte because wake/poison only
        // latch in update_byte().  This is the byte-level half of exact-zero
        // sleeping overhead discipline.
        if (numcol_.awake()) numcol_.prepare(pos, record_det_);
        if (fixedrec_.awake()) {
            fixedrec_.prepare(pos, record_det_);
            uint32_t r32 = record_det_.active_length();
            rec_col_active_ = rec_vert_active_ = r32 != 0 && r32 <= 1024;
            if (rec_col_active_) {
                int r = (int)r32;
                int col = (int)(pos % r32);
                int colq = r > 128 ? std::min(0x7f, col / std::max(1, r / 128)) : col;
                uint8_t n = record_det_.byte_at(pos, (size_t)r);
                uint8_t nn = record_det_.byte_at(pos, (size_t)2 * r);
                rec_col_key_ = dom_packed2((uint64_t)colq, (uint64_t)(n >> 3), 0x5EC05EC05EC05EC0ULL);
                rec_vert_key_ = hash64(0x5EC15EC15EC15EC1ULL ^ (uint64_t)r32 ^ ((uint64_t)n << 10) ^ ((uint64_t)nn << 18));
            }
        } else {
            rec_col_active_ = rec_vert_active_ = false;
        }
    }

    inline bool needs_inputs() const noexcept {
        return numcol_.awake() || fixedrec_.awake();
    }

    inline uint32_t lane_mask() const noexcept {
        return (numcol_.awake() ? 1u : 0u) |
               (fixedrec_.awake() ? 2u : 0u);
    }

    inline void zero_all(int16_t *lanes) noexcept {
#if PIPR_NEON
        int16x8_t z = vdupq_n_s16(0);
        vst1q_s16(lanes + DOM_NUMCOL_BASE, z);
        vst1q_s16(lanes + DOM_FIXEDREC_BASE, z);
        vst1q_s16(lanes + DOM_OSDB_BASE, z);
#else
        for (int i = DOM_NUMCOL_BASE; i < NUM_MODELS; ++i) lanes[i] = 0;
#endif
    }

    inline void fill_inputs(int bitpos, uint8_t partial, uint8_t bitctx, int16_t *lanes) noexcept {
        numcol_.fill_inputs_mut(bitpos, partial, bitctx, lanes + DOM_NUMCOL_BASE);
        fixedrec_.fill_inputs_mut(bitpos, partial, lanes + DOM_FIXEDREC_BASE);
        for (int i = 0; i < 8; ++i) lanes[DOM_OSDB_BASE + i] = 0;
        lanes[46] = lanes[47] = 0;
        record_col_table_.prepare(rec_col_key_, rec_col_active_, bitctx);
        if (uint16_t q = record_col_table_.prediction_q12()) lanes[46] = dom_q12_input(q);
        record_vert_table_.prepare(rec_vert_key_, rec_vert_active_, bitctx);
        if (uint16_t q = record_vert_table_.prediction_q12()) lanes[47] = dom_q12_input(q);
    }

    inline void update_bit(int bit) noexcept {
        // Inactive tables cannot become active mid-byte while every plugin is
        // asleep, so these per-bit calls are exact no-ops in the sleeping state.
        if (!needs_inputs()) return;
        numcol_.update_bit(bit);
        fixedrec_.update_bit(bit);
        record_col_table_.update(bit);
        record_vert_table_.update(bit);
    }

    inline void update_byte(uint8_t byte, size_t pos) noexcept {
        // Both fixed-record consumers observe the byte against the pre-insertion
        // causal detector state, then the shared detector/ring is advanced.
        numcol_.update_byte(byte, pos, record_det_);
        fixedrec_.update_byte(byte, pos, record_det_);
        record_det_.update_byte(byte, pos);
    }

    inline std::string report() const noexcept {
        char head[96];
        std::snprintf(head, sizeof(head), "recorddet{rlen=%u promotions=%u} ",
                      record_det_.active_length(), record_det_.stat_promotions);
        return std::string(head) + numcol_.report() + " " + fixedrec_.report();
    }

private:
    SharedRecordDetector record_det_;
    NumColExpertsLite numcol_;
    FixedRecordExpertsLite fixedrec_;
    BinaryContextTableLite record_col_table_{1u << 16, 2};
    BinaryContextTableLite record_vert_table_{1u << 16, 2};
    uint64_t rec_col_key_ = 0, rec_vert_key_ = 0;
    bool rec_col_active_ = false, rec_vert_active_ = false;
};

#if FUS_FINALMIX
// Tiny five-arm final calibrator over (p_mix,p_a0,p_a1,p_a2,p_sse).  Rows are
// keyed only by the causal Wave-4 regime triple (bit index, surprise bin,
// match-break state), keeping the table L1-hot.  Kind 0 is a probability-space
// adaptive mixture; kind 1 adds the same normalized geometric arm and adaptive
// posterior interpolation used by the first-stage proper composite.
class FinalMix5 {
public:
    static constexpr int NEXP = 5 + (((FUS_CONF_MODE & 32) != 0) ? 1 : 0);
    static constexpr int Q15 = 32768;
    static constexpr int CONFN = (FUS_CONF_MODE & 1) ? 4 : 1;
    static constexpr int NCXT = ((FUS_CONF_MODE & 64) ? 256 : 8) * 4 * 5 * CONFN;

    struct Row {
#if FUS_FINALMIX_KIND == 1
        uint16_t aw[NEXP];
        uint16_t gw[NEXP];
        uint16_t lambda;
        uint8_t cnt;
        uint8_t pad;
#else
        uint16_t w[NEXP];
        uint8_t cnt;
        uint8_t pad;
#endif
    };
    static_assert(sizeof(Row) == (FUS_FINALMIX_KIND == 1 ? (4 * NEXP + 4) : (2 * NEXP + 2)));

    FinalMix5() : rows_(NCXT) {
        // Raw-stream beta is effectively half legacy and half SSE.  The
        // legacy weights (2,3,6,5)/16 therefore become (1,1.5,3,2.5,8)/16;
        // scaled by 256 they sum to 4096.
#if (FUS_CONF_MODE & 32)
        constexpr uint16_t init[NEXP] = {256, 384, 768, 640, 2048, FUS_PPSSE_W0};
#else
        constexpr uint16_t init[NEXP] = {256, 384, 768, 640, 2048};
#endif
        for (auto &r : rows_) {
            for (int i = 0; i < NEXP; ++i) {
#if FUS_FINALMIX_KIND == 1
                r.aw[i] = init[i];
                r.gw[i] = init[i];
#else
                r.w[i] = init[i];
#endif
            }
#if FUS_FINALMIX_KIND == 1
            r.lambda = 2048;
#endif
            r.cnt = 0;
            r.pad = 0;
        }
    }

    static inline int floor_div_i32(int32_t n, uint32_t d) noexcept {
        if (n >= 0) return n / (int32_t)d;
        return -((-n + (int32_t)d - 1) / (int32_t)d);
    }

    static inline int32_t round_div_i64(int64_t n, int64_t d) noexcept {
        return (int32_t)((n + (n >= 0 ? d / 2 : -d / 2)) / d);
    }

    static inline int32_t mul_q15(int32_t v, int32_t x) noexcept {
        return round_div_i64((int64_t)v * (int64_t)x, Q15);
    }

    static inline int lr_for(uint8_t cnt, int base, int floor) noexcept {
        const int v = (base * 16) / ((int)cnt + 16);
        return v < floor ? floor : v;
    }

    inline uint16_t predict(int bit_idx, int surp_bin, int mstate, int conf, const uint16_t *p) noexcept {
        cx_ = (((bit_idx << 2) | surp_bin) * 5 + mstate) * CONFN + ((CONFN > 1) ? conf : 0);
        Row &r = rows_[cx_];
#if FUS_FINALMIX_KIND == 1
        uint32_t asum = 0, gsum = 0;
        uint64_t anum = 0;
        int32_t gnum = 0;
        for (int i = 0; i < NEXP; ++i) {
            p_[i] = p[i];
            d_[i] = G_TAB.stretch16[p[i]];
            asum += r.aw[i];
            gsum += r.gw[i];
            anum += (uint64_t)r.aw[i] * (uint64_t)p[i];
            gnum += (int32_t)r.gw[i] * (int32_t)d_[i];
        }
        pa_ = (uint32_t)(anum / asum);
        zg_ = std::clamp(floor_div_i32(gnum, gsum), -2048, 2047);
        pg_ = G_TAB.squash(zg_);
        lambda_ = r.lambda;
        pq_ = ((uint64_t)lambda_ * pa_ + (uint64_t)(Q15 - lambda_) * pg_ + (Q15 / 2)) / Q15;
        pq_ = std::clamp<uint32_t>(pq_, 1, 65535);
        return (uint16_t)pq_;
#else
        uint32_t sum = 0;
        uint64_t num = 0;
        for (int i = 0; i < NEXP; ++i) {
            p_[i] = p[i];
            sum += r.w[i];
            num += (uint64_t)r.w[i] * (uint64_t)p[i];
        }
        pa_ = (uint32_t)(num / sum);
        pq_ = pa_;
        return (uint16_t)std::clamp(pa_, 1u, 65535u);
#endif
    }

    inline void update(int bit) noexcept {
        Row &r = rows_[cx_];
        const int eta_a = lr_for(r.cnt, FUS_FINALMIX_LR, FUS_FINALMIX_LR_FLOOR);
        const uint32_t ca = bit ? pa_ : (65536u - pa_);
        const uint32_t invca = (uint32_t)((1u << 30) / std::max<uint32_t>(ca, 1));
#if FUS_FINALMIX_KIND == 1
        for (int i = 0; i < NEXP; ++i) {
            const uint32_t cp = bit ? p_[i] : (65536u - p_[i]);
            uint32_t ratio = (uint32_t)(((uint64_t)cp * invca) >> 15);
            ratio = std::min<uint32_t>(ratio, 4u * Q15);
            int inc = mul_q15(eta_a, (int)ratio - Q15);
            inc = std::clamp(inc, -FUS_FINALMIX_CLIP, FUS_FINALMIX_CLIP);
            const int nw = (int)r.aw[i] + mul_q15((int)r.aw[i], inc);
            r.aw[i] = (uint16_t)std::clamp(nw, 1, 65535);
        }

        const int eta_g = lr_for(r.cnt, FUS_FINALMIX_LRG, FUS_FINALMIX_LRG_FLOOR);
        const int err_g = (bit ? 65536 : 0) - (int)pg_;
        for (int i = 0; i < NEXP; ++i) {
            const int zdiff = (int)d_[i] - zg_;
            const int64_t prod = (int64_t)eta_g * (int64_t)err_g * (int64_t)zdiff;
            int inc = (int)((prod + (prod >= 0 ? (1ll << 23) : -(1ll << 23))) / (1ll << 24));
            inc = std::clamp(inc, -FUS_FINALMIX_CLIP, FUS_FINALMIX_CLIP);
            const int nw = (int)r.gw[i] + mul_q15((int)r.gw[i], inc);
            r.gw[i] = (uint16_t)std::clamp(nw, 1, 65535);
        }

        const int eta_l = lr_for(r.cnt, FUS_FINALMIX_LRL, FUS_FINALMIX_LRL_FLOOR);
        const uint32_t cg = bit ? pg_ : (65536u - pg_);
        const uint32_t cq = bit ? pq_ : (65536u - pq_);
        const int64_t lnum = (int64_t)eta_l * ((int64_t)ca - (int64_t)cg);
        int linc = (int)(lnum / (int64_t)std::max<uint32_t>(cq, 1));
        linc = std::clamp(linc, -FUS_FINALMIX_CLIP, FUS_FINALMIX_CLIP);
        r.lambda = (uint16_t)std::clamp((int)r.lambda + linc, 0, Q15);
#else
        for (int i = 0; i < NEXP; ++i) {
            const uint32_t cp = bit ? p_[i] : (65536u - p_[i]);
            uint32_t ratio = (uint32_t)(((uint64_t)cp * invca) >> 15);
            ratio = std::min<uint32_t>(ratio, 4u * Q15);
            int inc = mul_q15(eta_a, (int)ratio - Q15);
            inc = std::clamp(inc, -FUS_FINALMIX_CLIP, FUS_FINALMIX_CLIP);
            const int nw = (int)r.w[i] + mul_q15((int)r.w[i], inc);
            r.w[i] = (uint16_t)std::clamp(nw, 1, 65535);
        }
#endif
        if (r.cnt < 255) ++r.cnt;
    }

private:
    std::vector<Row> rows_;
    int cx_ = 0;
    uint16_t p_[NEXP] = {};
    int16_t d_[NEXP] = {};
    uint32_t pa_ = 32768, pg_ = 32768, pq_ = 32768;
    int zg_ = 0;
    int lambda_ = 0;
};
#endif


#if FUS_PCMIX
// Proper-composite six-expert combiner.  The geometric arm is a normalized
// positive-weight product of experts in logit space; the arithmetic arm is a
// positive-weight probability-space mixture.  Updates are deterministic
// integer fixed-point projected/exponentiated-gradient-style log-loss steps.
class PCMix6 {
public:
    static constexpr int NEXP = 6;
    static constexpr int Q15 = 32768;
    static constexpr int CLASS_BITS = FUS_PCMIX_CLASS_BITS;
    static constexpr int MATCH_BITS = FUS_PCMIX_MATCH_BITS;
    static constexpr int CX_BITS = 3 + 2 + MATCH_BITS + CLASS_BITS;
    static constexpr int NCXT = 1 << CX_BITS;
    static_assert(CLASS_BITS >= 1 && CLASS_BITS <= 4);
    static_assert(MATCH_BITS >= 1 && MATCH_BITS <= 3);

    struct Row {
        uint16_t aw[NEXP];
        uint16_t gw[NEXP];
        uint16_t lambda;
        uint8_t cnt;
        uint8_t pad;
    };
    static_assert(sizeof(Row) == 28);

    PCMix6() : rows_(NCXT) {
        for (auto &r : rows_) {
            r.aw[0] = FUS_PCMIX_AW0; r.aw[1] = FUS_PCMIX_AW1;
            r.aw[2] = FUS_PCMIX_AW2; r.aw[3] = FUS_PCMIX_AW3;
            r.aw[4] = FUS_PCMIX_AW4; r.aw[5] = FUS_PCMIX_AW5;
            r.gw[0] = FUS_PCMIX_GW0; r.gw[1] = FUS_PCMIX_GW1;
            r.gw[2] = FUS_PCMIX_GW2; r.gw[3] = FUS_PCMIX_GW3;
            r.gw[4] = FUS_PCMIX_GW4; r.gw[5] = FUS_PCMIX_GW5;
            r.lambda = FUS_PCMIX_LAMBDA0;
            r.cnt = 0;
            r.pad = 0;
        }
    }

    static inline int floor_div_i32(int32_t n, uint32_t d) noexcept {
        if (n >= 0) return n / (int32_t)d;
        return -((-n + (int32_t)d - 1) / (int32_t)d);
    }

    static inline int32_t round_div_i64(int64_t n, int64_t d) noexcept {
        return (int32_t)((n + (n >= 0 ? d / 2 : -d / 2)) / d);
    }

    static inline int32_t mul_q15(int32_t v, int32_t x) noexcept {
        return round_div_i64((int64_t)v * (int64_t)x, Q15);
    }

    static inline int lr_for(uint8_t cnt, int base, int floor) noexcept {
        int v = (base * 16) / ((int)cnt + 16);
        return v < floor ? floor : v;
    }

    static inline int dispersion_bin(int spread) noexcept {
        return (spread < 256) ? 0 : (spread < 512 ? 1 : (spread < 1024 ? 2 : 3));
    }

    inline int predict(int bit_idx, const int16_t d[6], int mb, int c1_class,
                       int mstate) noexcept {
        int mx = -2048, mn = 2047;
        for (int i = 0; i < NEXP; ++i) {
            mx = std::max(mx, (int)d[i]);
            mn = std::min(mn, (int)d[i]);
        }
        dbin_ = dispersion_bin(mx - mn);
        int mc;
        if (mstate == 3) mc = 6;
        else if (mstate == 4) mc = 7;
        else if (mb <= 2) mc = mb;
        else if (mb <= 4) mc = 3;
        else if (mb <= 6) mc = 4;
        else mc = 5;
        const int cc = c1_class >> (4 - CLASS_BITS);
        cx_ = (((((bit_idx << 2) | dbin_) << MATCH_BITS) | mc) << CLASS_BITS) | cc;
        Row &r = rows_[cx_];

        uint32_t asum = 0;
        uint32_t gsum = 0;
        uint64_t anum = 0;
        int32_t gnum = 0;
        for (int i = 0; i < NEXP; ++i) {
            d_[i] = d[i];
            const uint16_t pi = G_TAB.squash(d[i]);
            p_[i] = pi;
            asum += r.aw[i];
            gsum += r.gw[i];
            anum += (uint64_t)r.aw[i] * (uint64_t)pi;
            gnum += (int32_t)r.gw[i] * (int32_t)d[i];
        }
        pa_ = (uint32_t)(anum / asum);
        zg_ = std::clamp(floor_div_i32(gnum, gsum), -2048, 2047);
        pg_ = G_TAB.squash(zg_);
        lambda_ = r.lambda;
        pq_uncorr_ = ((uint64_t)lambda_ * pa_ + (uint64_t)(Q15 - lambda_) * pg_ + (Q15 / 2)) / Q15;
        pq_uncorr_ = std::clamp<uint32_t>(pq_uncorr_, 1, 65535);
        pq_ = pq_uncorr_;
        return (lambda_ == 0) ? zg_ : G_TAB.stretch16[(uint16_t)pq_uncorr_];
    }

    inline void update(int bit) noexcept {
        Row &r = rows_[cx_];
        const uint8_t cnt = r.cnt;
        const int eta_a = lr_for(cnt, FUS_PCMIX_LR_A, FUS_PCMIX_LR_A_FLOOR);
        const int eta_g = lr_for(cnt, FUS_PCMIX_LR_G, FUS_PCMIX_LR_G_FLOOR);
        const int eta_l = lr_for(cnt, FUS_PCMIX_LR_L, FUS_PCMIX_LR_L_FLOOR);
        const uint32_t ca = bit ? pa_ : (65536u - pa_);
        const uint32_t cg = bit ? pg_ : (65536u - pg_);
        const uint32_t cq = bit ? pq_uncorr_ : (65536u - pq_uncorr_);

        const uint32_t invca = (uint32_t)((1u << 30) / std::max<uint32_t>(ca, 1));
        for (int i = 0; i < NEXP; ++i) {
            uint32_t cp = bit ? p_[i] : (65536u - p_[i]);
            uint32_t ratio = (uint32_t)(((uint64_t)cp * invca) >> 15);
            ratio = std::min<uint32_t>(ratio, 4u * Q15);
            int inc = mul_q15(eta_a, (int)ratio - Q15);
            inc = std::clamp(inc, -FUS_PCMIX_CLIP, FUS_PCMIX_CLIP);
            int nw = (int)r.aw[i] + mul_q15((int)r.aw[i], inc);
            r.aw[i] = (uint16_t)std::clamp(nw, 1, 65535);
        }

        const int err_g = (bit ? 65536 : 0) - (int)pg_;
        for (int i = 0; i < NEXP; ++i) {
            int zdiff = (int)d_[i] - zg_;
            int64_t prod = (int64_t)eta_g * (int64_t)err_g * (int64_t)zdiff;
            int inc = (int)((prod + (prod >= 0 ? (1ll << 23) : -(1ll << 23))) / (1ll << 24));
            inc = std::clamp(inc, -FUS_PCMIX_CLIP, FUS_PCMIX_CLIP);
            int nw = (int)r.gw[i] + mul_q15((int)r.gw[i], inc);
            r.gw[i] = (uint16_t)std::clamp(nw, 1, 65535);
        }

        const int64_t lnum = (int64_t)eta_l * ((int64_t)ca - (int64_t)cg);
        int linc = (int)(lnum / (int64_t)std::max<uint32_t>(cq, 1));
        linc = std::clamp(linc, -FUS_PCMIX_CLIP, FUS_PCMIX_CLIP);
        r.lambda = (uint16_t)std::clamp((int)r.lambda + linc, 0, Q15);
        if (r.cnt < 255) ++r.cnt;
    }

private:
    std::vector<Row> rows_;
    int cx_ = 0;
    int16_t d_[NEXP] = {};
    uint16_t p_[NEXP] = {};
    uint32_t pa_ = 32768, pg_ = 32768, pq_ = 32768, pq_uncorr_ = 32768;
    int zg_ = 0;
    int lambda_ = 0;
    int dbin_ = 0;
};
#endif

// Four causal fixed-shift continuations around the current exact-match
// reference.  The hypotheses are deliberately separate mixer lanes: the mixer
// can decide when an insertion/deletion shift is useful, while per-bit prefix
// elimination removes candidates already contradicted by the current byte.
// A small causal preference state remembers which shift (if any) exactly
// produced the previous byte, giving the model a cheap edit-alignment memory
// without any postmortem-only evidence.
class EditDeltaExperts {
public:
    explicit EditDeltaExperts(const uint8_t *buf)
        : buf_(buf), sm_(4 * 2 * 8 * 8 * 8 * 5, 384) {}

    inline void rebind(const uint8_t *buf) noexcept {
        buf_ = buf;
        reset();
    }

    inline void reset() noexcept {
        ref_pos_ = 0;
        ref_len_ = 0;
        age_ = 0;
        pref_cat_ = 0;
        valid_ = false;
        cand_.fill(0);
        cand_valid_.fill(false);
        live_.fill(false);
    }

    inline void prepare(uint32_t pos, int match_len, uint32_t match_pos) noexcept {
        if (match_len > 0) {
            ref_pos_ = match_pos;
            ref_len_ = match_len;
            age_ = 0;
            valid_ = true;
        } else if (valid_ && age_ < 8) {
            ++ref_pos_;
            ++age_;
        } else {
            valid_ = false;
        }
        if (!valid_ || ref_pos_ >= pos) {
            valid_ = false;
            live_.fill(false);
            return;
        }
        static constexpr int shifts[4] = {-2, -1, 1, 2};
        for (int i = 0; i < 4; ++i) {
            const int64_t cp = (int64_t)ref_pos_ + shifts[i];
            cand_valid_[i] = (cp >= 0 && cp < (int64_t)pos);
            cand_[i] = cand_valid_[i] ? buf_[cp] : 0;
        }
    }

    inline bool valid() const noexcept { return valid_; }
    inline uint8_t ref_byte() const noexcept { return valid_ ? buf_[ref_pos_] : 0; }
    inline int length() const noexcept { return valid_ ? ref_len_ : 0; }
    inline int age() const noexcept { return valid_ ? age_ : 8; }

    static inline bool prefix_matches(uint8_t byte, int c0, int bit_idx) noexcept {
        if (bit_idx == 0) return true;
        const int shift = 8 - bit_idx;
        const uint32_t partial = (uint32_t)(c0 - (1 << bit_idx));
        return ((uint32_t)byte >> shift) == partial;
    }

    inline void fill(int bit_idx, int c0, uint16_t out_q12[4]) noexcept {
        const int lbin = len_bin();
        const int abin = age_ > 7 ? 7 : age_;
        for (int i = 0; i < 4; ++i) {
            out_q12[i] = 2048;
            live_[i] = false;
            if (!valid_ || !cand_valid_[i] || !prefix_matches(cand_[i], c0, bit_idx)) continue;
            const int cb = (cand_[i] >> (7 - bit_idx)) & 1;
            const int cx = ((((i * 2 + cb) * 8 + bit_idx) * 8 + lbin) * 8 + abin) * 5 + pref_cat_;
            ctx_[i] = cx;
            const int sq = sm_.p(cx);
            int eff_len = std::max(1, ref_len_ - age_);
            if (pref_cat_ == i + 1) eff_len *= 2;
            else if (pref_cat_ != 0) eff_len = std::max(1, eff_len / 2);
            const int conf = cb ? (4095 - (768 / (eff_len + 2)))
                                : (1 + (768 / (eff_len + 2)));
            const bool broken_prefix = !prefix_matches(buf_[ref_pos_], c0, bit_idx);
            const bool emit = (age_ > 0) || broken_prefix;
            out_q12[i] = emit ? (uint16_t)((sq * 3 + conf) >> 2) : (uint16_t)2048;
            live_[i] = true;
        }
    }

    inline void update(int bit) noexcept {
        for (int i = 0; i < 4; ++i) {
            if (!live_[i]) continue;
            (void)sm_.p(ctx_[i]);
            sm_.update(bit);
        }
    }

    inline void finish_byte(uint8_t actual) noexcept {
        pref_cat_ = 0;
        if (!valid_) return;
        for (int i = 0; i < 4; ++i) {
            if (cand_[i] == actual) {
                pref_cat_ = i + 1;
                return;
            }
        }
    }

private:
    inline int len_bin() const noexcept {
        const int ml = ref_len_;
        return (ml < 4) ? 0 : (ml < 6 ? 1 : (ml < 8 ? 2 : (ml < 12 ? 3 :
               (ml < 20 ? 4 : (ml < 40 ? 5 : (ml < 80 ? 6 : 7))))));
    }

    const uint8_t *buf_;
    StateMap sm_;
    uint32_t ref_pos_ = 0;
    int ref_len_ = 0;
    int age_ = 0;
    int pref_cat_ = 0;
    bool valid_ = false;
    std::array<uint8_t, 4> cand_{};
    std::array<bool, 4> cand_valid_{};
    std::array<bool, 4> live_{};
    std::array<int, 4> ctx_{};
};

// ---------------------------------------------------------------------------
// Complete Byte-Level Context-Mixing Predictor (with bitmaskable CM-aware features)
// cm_bits:
//   0        : exact baseline CM (unaware)
//   bit 0 (1): enable token-aware base (t1/t2/t3/tcol + 3B match)
//   bit 1 (2): split o0_ by is_b2
//   bit 2 (4): split o1_/mix0_/apm0_ by after_tok2 (512 bank)
//   bit 3 (8): split mix1_/apm1_ by is_b2
//   bit 4(16): replace o12_ (bh[5]) with reconstructed whole-word (w0_, w1_, sep_)
//   bit 5(32): replace sp24_ (bh[10]) with reconstructed orig prev_line_[col_]
//   bit 6(64): use stem_hash s1_ instead of exact t1_ in bh[6]
//   bit 7(128): enhanced 2-way ht6/ht4/ht3 MatchModel
//   bit 8(256): exact B2 <= max_b2 range clamping on last prefix block
//   bit 9(512): replace o8_ (bh[4]) with Order-2 canonical stem (s1_, s2_, p_salt)
//   bit10(1024): replace t2_ (bh[9]) with canonical stem skip-1 (s2_, p_salt)
//   bit11(2048): replace t1_+t2_+t3_ (bh[8]) with canonical stem Order-3 (s1_, s2_, s3_, p_salt)
//   bit12(4096): replace o6_ (bh[3]) with o5_ (5-byte context)
// ---------------------------------------------------------------------------
class Predictor {
public:
    explicit Predictor(const uint8_t *buf, int level = 1, const DynDict *dict = nullptr,
                       uint16_t cm_bits = 0, int lr_shift = 7, int apm_rate = 7,
                       const ModelGeom &geom = ModelGeom{}, const NeuralLaneConfig &ncfg = NeuralLaneConfig())
        : buf_(buf),
          dict_((cm_bits & 1) && dict && dict->active ? dict : nullptr),
          bits_(dict_ ? cm_bits : 0),
          dblind_a_(1, 8, 1, 8, 1u << FUS_CROWN_BIT_SLOTS_LOG2),
          dblind_b_(1, 8, 3, 8, 1u << FUS_CROWN_BIT_SLOTS_LOG2),
          dblind_c_(2, 8, 1, 8, 1u << FUS_CROWN_BIT_SLOTS_LOG2),
          wordind_cur_(WordIndirectKey::Cur, 1u << FUS_CROWN_BIT_SLOTS_LOG2),
          wordind_prev_(WordIndirectKey::Prev, 1u << FUS_CROWN_BIT_SLOTS_LOG2),
          wordind_bigram_(WordIndirectKey::PrevBigram, 1u << FUS_CROWN_BIT_SLOTS_LOG2),
          o0_((bits_ & 2) ? 512 : 256, FUS_O0_SHIFT),
          o1_(((bits_ & 4) ? 512 : 256) * 256, FUS_O1_SHIFT),
#if FUS_USE_O2D
          o2d_(level < 0 ? (1 << 14) : (1 << 21), FUS_O0_SHIFT),
#endif
#if FUS_USE_MSLOW
          o0s_((bits_ & 2) ? 512 : 256, FUS_MS_O0_SHIFT),
          o1s_(((bits_ & 4) ? 512 : 256) * 256, FUS_MS_O1_SHIFT),
          o1t_(((bits_ & 4) ? 512 : 256) * 256, FUS_MS_O1T_SHIFT),
#endif
#if FUS_USE_DSEL
          dd0_(level < 0 ? (1 << 14) : (1 << 21), FUS_DSEL_SHIFT),
          dd1_(level < 0 ? (1 << 14) : (1 << 21), FUS_DSEL_SHIFT),
          dd2_(level < 0 ? (1 << 14) : (1 << 21), FUS_DSEL_SHIFT),
          dd3_(level < 0 ? (1 << 14) : (1 << 21), FUS_DSEL_SHIFT),
#endif
          o2_(level < 0 ? 12 : (15 + level + geom.nib_shift), 1023, 0),
          o3_(level < 0 ? 12 : (16 + level + geom.nib_shift), 512, 0),
          o4_(level < 0 ? 12 : (17 + level + geom.nib_shift), 512, 0),
          o6_(level < 0 ? 12 : (17 + level + geom.nib_shift), 350, 1),
          o8_(level < 0 ? 12 : (17 + level + geom.nib_shift), 350, 1),
          o12_(level < 0 ? 12 : (16 + level + geom.nib_shift), 350, 1),
          word0_(level < 0 ? 12 : (16 + level + geom.nib_shift), 512, 1),
          word1_(level < 0 ? 12 : (16 + level + geom.nib_shift), 512, 1),
          word2_(level < 0 ? 12 : (15 + level + geom.nib_shift), 512, 1),
          sp13_(level < 0 ? 12 : (15 + level + geom.nib_shift), 350, 1),
          sp24_(level < 0 ? 12 : (15 + level + geom.nib_shift), 350, 1),
          rec0_(level < 0 ? 12 : (15 + level + geom.nib_shift), 350, 1),
          mbsub_(level < 0 ? 12 : (17 + level + geom.nib_shift), 512, 0),
          mbalt_(level < 0 ? 12 : (16 + level + geom.nib_shift), 512, 0),
          mblex_(level < 0 ? 12 : (16 + level + geom.nib_shift), 512, 0),
          mbtok_(level < 0 ? 12 : (16 + level + geom.nib_shift), 512, 0),
          synskel_(level < 0 ? 12 : (14 + level), 1023, 1),
          synskel2_(level < 0 ? 12 : (14 + level), 1023, 1),
          balance_(level < 0 ? 12 : (14 + level), 1023, 1),
          balance2_(level < 0 ? 12 : (14 + level), 1023, 1),
#if FUS_PPMD_ENABLE
#if FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT
          ppmd_fast_(geom.ppmd_shift),
#else
          ppmd_(geom.ppmd_shift),
#endif
#endif
          match_(buf, level < 0 ? 13 : (20 + level + geom.match_shift), level < 0 ? 12 : (18 + level + geom.match_shift), (bits_ & 1) != 0, (bits_ & 128) != 0, dict_ != nullptr),
#if FUS_USE_SPARSE_MATCH
          sparse_(buf),
#endif
          icm_(level < 0 ? 14 : 19),
          editd_(buf),
          w4_(buf),
          mix0_(((bits_ & 4) ? 512 : 256) * 8, lr_shift, FUS_RMS_MIXER_LR(0), FUS_RMS_MIXER_ENABLED(0)),
          mix1_(((bits_ & 8) ? 16 : 8) * 256, lr_shift, FUS_RMS_MIXER_LR(1), FUS_RMS_MIXER_ENABLED(1)),
          mix2_(64 * 16 * ((FUS_CONF_MODE & 8) ? 4 : 1), lr_shift, FUS_RMS_MIXER_LR(2), FUS_RMS_MIXER_ENABLED(2)),
          mix3_(16 * 16 * 8, lr_shift, FUS_RMS_MIXER_LR(3), FUS_RMS_MIXER_ENABLED(3)),
          mix4_(32 * 16 * 8, lr_shift, FUS_RMS_MIXER_LR(4), FUS_RMS_MIXER_ENABLED(4)),
          mix5_(8 * 16 * 8 * ((FUS_CONF_MODE & 2) ? 4 : 1), lr_shift, FUS_RMS_MIXER_LR(5), FUS_RMS_MIXER_ENABLED(5)),
          neural_mix_(8 * 8 * 16, lr_shift, 100, false),
          apm0_(((bits_ & 4) ? 512 : 256) * 16, apm_rate),
          apm1_(256 * ((bits_ & 8) ? 16 : 8), apm_rate),
          meta_(8 * 2 * 4 * 8, FUS_USE_EXTRA_MIXERS != 0),
          apm2_(16 * 16 * 8, apm_rate),
          apm_pp_(((FUS_CONF_MODE & 32) != 0) ? 65536 : 1, apm_rate)
#if FUS_USE_SSE_CASCADE
          , sse_(geom.sse_shift)
#endif
          , neural_(ncfg)
    {
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE
        ppmd_.set_text(buf_);
#endif
#if FUS_USE_TOP3
        const int tlv = (level < 0) ? -5 : (level + geom.top_shift);
        const uint32_t tl2[16] = {
            (uint32_t)(15 + tlv), // raw order-4
            (uint32_t)(15 + tlv), // raw order-5
            (uint32_t)(15 + tlv), // raw order-6
            (uint32_t)(15 + tlv), // raw order-8
            (uint32_t)(14 + tlv), // raw order-12
            (uint32_t)(14 + tlv), // raw order-16
            (uint32_t)(15 + tlv), // primary word/stem context
            (uint32_t)(15 + tlv), // 2-word/stem context
            (uint32_t)(14 + tlv), // 3-word/stem context
            (uint32_t)(14 + tlv), // long raw/word-pair context
            (uint32_t)(14 + tlv), // sparse/token-sequence context
            (uint32_t)(13 + tlv), // cross/record-support context
            (uint32_t)(14 + tlv), // token-line record context
            (uint32_t)(13 + tlv), // generalized token-role/class context
            (uint32_t)(13 + tlv), // raw order-2 byte fallback
            (uint32_t)(13 + tlv), // raw order-3 byte fallback
        };
        top_.init(tl2);
#endif
        {
            const int xlv = (level < 0) ? -4 : (level + geom.top_shift);
            const uint32_t xl2[8] = {
                (uint32_t)(14 + xlv), // current partial word
                (uint32_t)(14 + xlv), // current x previous word
                (uint32_t)(14 + xlv), // current word x introducing gap
                (uint32_t)(14 + xlv), // current/previous/gap joint
                0, 0, 0, 0            // upper lanes are direct bit experts
            };
            topx_.init(xl2);
        }
        mix0_.zero_input_weights_from(32);
        mix1_.zero_input_weights_from(32);
        mix2_.zero_input_weights_from(32);
        mix3_.zero_input_weights_from(32);
        mix4_.zero_input_weights_from(32);
        mix5_.zero_input_weights_from(32);
        for (Mixer *m : {&mix0_, &mix1_, &mix2_, &mix3_, &mix4_, &mix5_}) {
            for (int lane = LANE_DBLIND_A; lane <= LANE_WORDIND_BIGRAM; ++lane) {
                m->set_initial_input_weight(lane, FUS_CROWN_LANE_INIT);
            }
            m->set_initial_input_weight(LANE_MB_SUB, FUS_CROWN_LANE_INIT);
            m->set_initial_input_weight(LANE_MB_ALT, FUS_CROWN_LANE_INIT);
            m->set_initial_input_weight(LANE_MB_LEX, FUS_CROWN_LANE_INIT);
            m->set_initial_input_weight(LANE_MB_TOK, FUS_CROWN_LANE_INIT);
            for (int lane = LANE_MB_ED0; lane < LANE_MB_ED0 + 4; ++lane) {
                m->set_initial_input_weight(lane, FUS_CROWN_LANE_INIT);
            }
            for (int lane = CROWN_DOMAIN_END; lane < W4_END; ++lane) {
                m->set_initial_input_weight(lane, lane == W4_END - 1 ? (int16_t)FUS_W4_MIX_INIT_L47 : (int16_t)FUS_W4_MIX_INIT);
            }
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT && FUS_TRIE_FAST_HI_LANE
            m->set_initial_input_weight(FUS_TRIE_FAST_HI_LANE, (int16_t)FUS_TRIE_FAST_HI_INIT);
#endif
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE && FUS_TRIE_HIGH_LANE
            m->set_initial_input_weight(FUS_TRIE_HIGH_LANE, (int16_t)FUS_TRIE_HIGH_INIT);
#endif
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE
#if FUS_TRIE_ORIG_FAST
            m->set_initial_input_weight(46, (int16_t)FUS_TRIE_MIX_INIT);
#else
            m->set_initial_input_weight(FUS_PPMD_REPLACE, (int16_t)FUS_TRIE_MIX_INIT);
#endif
#if FUS_TRIE_COMPLEMENT
            m->set_initial_input_weight(FUS_PPMD_SECOND_REPLACE, (int16_t)FUS_TRIE_FAST_MIX_INIT);
#endif
#endif
        }
        if (ncfg.enabled()) {
            for (Mixer *m : {&mix0_, &mix1_, &mix2_, &mix3_, &mix4_, &mix5_}) {
                m->set_initial_input_weight(NEURAL_DOMAIN_BASE + 0, (int16_t)PIPR_MGU_INITW);
                m->set_initial_input_weight(NEURAL_DOMAIN_BASE + 5, (int16_t)PIPR_CACHE_INITW);
                if (ncfg.use_deep()) {
                    m->set_initial_input_weight(NEURAL_DOMAIN_BASE + 10, (int16_t)PIPR_NEURAL_DEEP_INITW);
                    m->set_initial_input_weight(NEURAL_DOMAIN_BASE + 15, (int16_t)PIPR_NEURAL_ENSEMBLE_INITW);
                }
                if (PIPR_CACHE2_INITW != 0)
                    m->set_initial_input_weight(NEURAL_DOMAIN_BASE + 1, (int16_t)PIPR_CACHE2_INITW);
                if (PIPR_NEURAL_COPY_INITW != 0) {
                    for (int lane = 2; lane <= 4; ++lane)
                        m->set_initial_input_weight(NEURAL_DOMAIN_BASE + lane, (int16_t)PIPR_NEURAL_COPY_INITW);
                    for (int lane = 6; lane <= 7; ++lane)
                        m->set_initial_input_weight(NEURAL_DOMAIN_BASE + lane, (int16_t)PIPR_NEURAL_COPY_INITW);
                }
            }
            neural_mix_.zero_input_weights_from(0);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 0, (int16_t)PIPR_MGU_INITW);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 1, 24);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 5, (int16_t)PIPR_CACHE_INITW);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 8, 16);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 9, 16);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 10, (int16_t)PIPR_NEURAL_DEEP_INITW);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 11, 20);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 12, 24);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 13, 12);
            neural_mix_.set_initial_input_weight(NEURAL_DOMAIN_BASE + 14, 12);
        }
#if FUS_USE_O2D
        o2d_mask_ = (level < 0 ? (1 << 14) : (1 << 21)) - 1;
#endif
        level_ = level;
        prev_line_.fill(0);
        prev_line2_.fill(0);
        cur_line_.fill(0);
        prev_tline_.fill(0);
        cur_tline_.fill(0);
    }

    void set_seed_match_clone(bool warm_match_index) noexcept {
        match_.set_clone_index(warm_match_index);
#if FUS_USE_SPARSE_MATCH
        sparse_.set_clone_index(warm_match_index);
#endif
    }

    void enable_plaintext_lookahead(uint32_t len) noexcept { plaintext_len_ = len; }

    void rebind_seeded_buffer(const uint8_t *buf, bool warm_match_index) noexcept {
        buf_ = buf;
        plaintext_len_ = 0;
        match_.rebind_buf(buf);
        w4_.rebind_buf(buf);
        w4_.reset_transient();
        editd_.rebind(buf);
        o2_.reset_transient();
        o3_.reset_transient();
        o4_.reset_transient();
        o6_.reset_transient();
        o8_.reset_transient();
        o12_.reset_transient();
        word0_.reset_transient();
        word1_.reset_transient();
        word2_.reset_transient();
        sp13_.reset_transient();
        sp24_.reset_transient();
        rec0_.reset_transient();
        mbsub_.reset_transient();
        mbalt_.reset_transient();
        mblex_.reset_transient();
        mbtok_.reset_transient();
        synskel_.reset_transient();
        synskel2_.reset_transient();
        balance_.reset_transient();
        balance2_.reset_transient();
        top_.reset_transient();
        topx_.reset_transient();
#if FUS_USE_SPARSE_MATCH
        sparse_.rebind_buf(buf);
        if (!warm_match_index) sparse_.reset_index();
#endif
#if FUS_PPMD_ENABLE
        ppmd_.reset_transients();
#if FUS_TRIE_ENABLE
        ppmd_.set_text(buf);
#if FUS_TRIE_COMPLEMENT
        ppmd_fast_.reset_transients();
#endif
#endif
#endif
        if (!warm_match_index) match_.reset_index();
    }

    // Byte-deterministic causal warm scan.  The copy indexes and rolling PPMD
    // byte context are pure plaintext functions, so an already available prefix
    // can be absorbed without replaying bit-level mixer training.  Encode and
    // decode scan exactly the same causal byte interval.
    inline void warm_byte_indexes(uint32_t begin, uint32_t end) noexcept {
        for (uint32_t pos = begin; pos < end; ++pos) {
            match_.on_byte(pos);
#if FUS_USE_SPARSE_MATCH
            sparse_.on_byte(pos, true);
#endif
#if FUS_PPMD_ENABLE
            ppmd_.roll_only(pos, buf_[pos]);
#if FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT
            ppmd_fast_.roll_only(pos, buf_[pos]);
#endif
#endif
        }
    }

    inline void start_byte(uint32_t pos) noexcept {
        pos_ = pos;
        if (plaintext_len_ != 0 && pos + 1 < plaintext_len_) {
            const uint32_t npos = pos + 1;
            match_.prefetch_index_for_pos(npos);
            uint64_t h2 = (npos >= 1) ? (uint64_t)buf_[npos - 1] : 0;
            if (npos >= 2) h2 |= (uint64_t)buf_[npos - 2] << 8;
            uint64_t h3 = h2;
            if (npos >= 3) h3 |= (uint64_t)buf_[npos - 3] << 16;
            uint64_t h4 = h3;
            if (npos >= 4) h4 |= (uint64_t)buf_[npos - 4] << 24;
            uint64_t h6 = h4;
            if (npos >= 6) {
                h6 |= (uint64_t)buf_[npos - 5] << 32;
                h6 |= (uint64_t)buf_[npos - 6] << 40;
            }
            uint64_t h8 = h6;
            if (npos >= 8) std::memcpy(&h8, buf_ + npos - 8, 8);
            uint64_t h12 = h8;
            if (npos >= 12) {
                uint32_t hi4;
                std::memcpy(&hi4, buf_ + npos - 12, 4);
                h12 = hash64(h8) ^ ((uint64_t)hi4 * 0x9e3779b97f4a7c15ULL);
            }
            const uint8_t nb = buf_[npos];
            const uint64_t hn = (uint64_t)(16 + (nb >> 4)) * 0x9e3779b97f4a7c15ULL;
            const uint64_t k0 = hash64(h2 ^ 0x1111ULL);
            const uint64_t k1 = hash64(h3 ^ 0x2222ULL);
            const uint64_t k2 = hash64(h4 ^ 0x3333ULL);
            const uint64_t k3 = hash64(h6 ^ 0x4444ULL);
            const uint64_t k4 = hash64(h8 ^ 0x5555ULL);
            const uint64_t k5 = hash64(h12 ^ 0x6666ULL);
            o2_.prefetch(k0); o2_.prefetch(k0 ^ hn);
            o3_.prefetch(k1); o3_.prefetch(k1 ^ hn);
            o4_.prefetch(k2); o4_.prefetch(k2 ^ hn);
            o6_.prefetch(k3); o6_.prefetch(k3 ^ hn);
            o8_.prefetch(k4); o8_.prefetch(k4 ^ hn);
            o12_.prefetch(k5); o12_.prefetch(k5 ^ hn);
        }
        active_models_ = CROWN_DOMAIN_END;
        if (FUS_USE_U16RES) {
            u16_.prepare(pos);
            if (u16_.awake()) active_models_ = ZIP_DOMAIN_END;
        }
        if (FUS_USE_ZIPSTRUCT) {
            zip_.prepare(pos);
            if (zip_.awake()) active_models_ = ZIP_DOMAIN_END;
        }
        domain_.prepare(pos);
        if (domain_.lane_mask() != 0) active_models_ = DYNAMIC_DOMAIN_END;
        if (neural_.enabled()) active_models_ = NEURAL_DOMAIN_END;
#if FUS_PPMD_ENABLE
#if FUS_PPMD_MATCH_GATE
        ppmd_skip_ = (match_.length() >= FUS_PPMD_MATCH_GATE);
#else
        ppmd_skip_ = false;
#endif
        if (FUS_PPMD_U16_SLEEP && u16_.awake()) ppmd_skip_ = true;
        if (FUS_PPMD_ZIP_SLEEP && zip_.awake()) ppmd_skip_ = true;
        if (!ppmd_skip_) {
            ppmd_.prepare(pos);
#if FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT
            ppmd_fast_.prepare(pos);
#endif
        }
#if FUS_CONF_MODE && FUS_TRIE_ENABLE
        if (ppmd_skip_) {
            conf_bin_ = 0;
            conf_q12_ = 0;
        } else {
            const uint32_t pk = ppmd_.conf_packed();
            const uint32_t cq = pk >> 8;
            conf_q12_ = (int)std::min<uint32_t>(cq, 4095u);
            conf_sym_ = (int)(pk & 255u);
            conf_bin_ = (cq < 2048u) ? 0 : (cq < 3072u ? 1 : (cq < 3686u ? 2 : 3));
        }
#endif
#endif
        wordind_cur_.prepare_context(crown_lex_);
        wordind_prev_.prepare_context(crown_lex_);
        wordind_bigram_.prepare_context(crown_lex_);
        c1_ = (pos >= 1) ? buf_[pos - 1] : 0;
        c2_ = (pos >= 2) ? buf_[pos - 2] : 0;
        c3_ = (pos >= 3) ? buf_[pos - 3] : 0;
        c4_ = (pos >= 4) ? buf_[pos - 4] : 0;
        c5_ = (pos >= 5) ? buf_[pos - 5] : 0;
        c6_ = (pos >= 6) ? buf_[pos - 6] : 0;
        b2_max_ = 255;

        if (!dict_) {
            if (pos >= 1) feed_orig_byte(c1_);
            match_.on_byte(pos);
            editd_.prepare(pos, match_.length(), match_.match_position());

            {
                const int ml0 = match_.length();
                const int ml = (ml0 > 0) ? ml0 : editd_.length();
                mbsub_act_ = false;
                mbalt_act_ = false;
                mblex_act_ = false;
                mbtok_act_ = false;
                mbsub_key_ = 0;
                mbalt_key_ = 0;
                mblex_key_ = 0;
                mbtok_key_ = 0;
                if (ml > 0) {
                    const int lbin = (ml < 4) ? 0 : (ml < 6 ? 1 : (ml < 8 ? 2 : (ml < 12 ? 3 :
                                     (ml < 20 ? 4 : (ml < 40 ? 5 : (ml < 80 ? 6 : 7))))));
                    const int wbin = (wlen_ == 0) ? 0 : (wlen_ < 3 ? 1 : (wlen_ < 5 ? 2 :
                                     (wlen_ < 8 ? 3 : (wlen_ < 12 ? 4 : (wlen_ < 24 ? 5 : 6)))));
                    const uint8_t eb = editd_.ref_byte();
                    const uint32_t sepclass = byte_class(sep_);
                    // The coarse lane learns reusable substitution/editing
                    // regularities (expected byte x length x local character
                    // classes x position-in-word).  The lexical lane below keeps
                    // the much sparser word-identity view; mixing them lets the
                    // cascade choose the generalizable granularity causally.
                    mbsub_key_ = hash64(((uint64_t)eb << 8) ^ ((uint64_t)lbin << 16) ^
                                        ((uint64_t)wbin << 20) ^ ((uint64_t)c1_class_ << 24) ^
                                        ((uint64_t)c2_class_ << 28) ^ ((uint64_t)sepclass << 32) ^
                                        ((uint64_t)sep_ << 40) ^ 0x6d6273756221ULL);
                    mbsub_act_ = (FUS_MBSUB_ENABLE != 0);
                    const uint64_t lex = (w1_ * 0x9e3779b97f4a7c15ULL) ^ (w0_ * 0xbf58476d1ce4e5b9ULL) ^
                                         ((uint64_t)sep_ << 56);
                    mblex_key_ = hash64(lex ^ ((uint64_t)eb << 8) ^ ((uint64_t)lbin << 16) ^
                                        ((uint64_t)wbin << 20) ^ 0x6d626c657821ULL);
                    mblex_act_ = (FUS_MBSUB_ENABLE != 0 && FUS_MBLEX_ENABLE != 0);
                    const int l1bin = (l1_ == 0) ? 0 : (l1_ < 3 ? 1 : (l1_ < 5 ? 2 :
                                      (l1_ < 8 ? 3 : (l1_ < 16 ? 4 : 5))));
                    mbtok_key_ = hash64(((uint64_t)t1_ * 0x9e3779b97f4a7c15ULL) ^
                                        ((uint64_t)t2_ << 21) ^ ((uint64_t)eb << 8) ^
                                        ((uint64_t)lbin << 16) ^ ((uint64_t)(tok_state_ & 7) << 20) ^
                                        ((uint64_t)is_b2_ << 23) ^ ((uint64_t)after_tok2_ << 24) ^
                                        ((uint64_t)r1_ << 25) ^ ((uint64_t)l1bin << 29) ^
                                        0x6d62746f6b21ULL);
                    mbtok_act_ = (FUS_MBSUB_ENABLE != 0 && FUS_MBTOK_ENABLE != 0);
                    const int al = (ml0 > 0) ? match_.alt_length() : 0;
                    const uint8_t ab = (ml0 > 0) ? match_.alt_byte() : 0;
                    if (ml0 > 0 && al > 0 && ab != eb) {
                        const int rel = (al >= ml) ? 3 : (al * 2 >= ml ? 2 : (al * 4 >= ml ? 1 : 0));
                        const int abin = (al < 4) ? 0 : (al < 8 ? 1 : (al < 16 ? 2 : 3));
                        mbalt_key_ = hash64(((uint64_t)eb << 8) ^ ((uint64_t)ab << 16) ^
                                            ((uint64_t)lbin << 24) ^ ((uint64_t)rel << 28) ^
                                            ((uint64_t)abin << 30) ^ ((uint64_t)wbin << 34) ^
                                            ((uint64_t)c1_class_ << 40) ^ 0x6d62616c7421ULL);
                        mbalt_act_ = (FUS_MBALT_ENABLE != 0);
                    }
                }
            }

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

            bh_[0] = hash64(h2 ^ 0x1111ULL);
            bh_[1] = hash64(h3 ^ 0x2222ULL);
            bh_[2] = hash64(h4 ^ 0x3333ULL);
            bh_[3] = hash64(h6 ^ 0x4444ULL);
            bh_[4] = hash64(h8 ^ 0x5555ULL);
            bh_[5] = hash64(h12 ^ 0x6666ULL);
            bh_[6] = hash64(w0_ ^ ((uint64_t)sep_ << 56) ^ 0x7777ULL);
            bh_[7] = hash64(w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^ 0x8888ULL);
            bh_[8] = hash64(w0_ ^ (w2_ * 0xbf58476d1ce4e5b9ULL) ^ 0x9999ULL);
            bh_[9] = hash64(((uint64_t)c1_ | ((uint64_t)c3_ << 8) | ((uint64_t)c4_ << 16)) ^ 0xaaaaULL);
            bh_[10] = hash64(((uint64_t)c2_ | ((uint64_t)c4_ << 8) | ((uint64_t)c6_ << 16)) ^ 0xbbbbULL);
            bh_[11] = hash64(((uint64_t)pl_col | ((uint64_t)pl_next << 8) | ((uint64_t)c1_ << 16) |
                              ((uint64_t)(col_ & 63) << 24)) ^ 0xccccULL);

            c1_ctx_ = c1_;
            c1_class_ = byte_class(c1_);
            c2_class_ = byte_class(c2_);
            is_b2_ = 0;
            after_tok2_ = 0;
        } else {
            bool need_orig = (bits_ & (16 | 32)) != 0;
            after_tok2_ = 0;
            if (pos >= 1) {
                uint8_t ch = c1_;
                if (tok_state_ == 1) {
                    if (need_orig) feed_orig_byte(ch);
                    push_token_event(0x10000u | ch, ch, ch, ch == '\n', ch == '\n' ? 0 : 1);
                    tok_state_ = 0;
                    c1_ctx_ = ch;
                    c1_class_ = byte_class(ch);
                } else if (tok_state_ >= 2) {
                    int mod = tok_state_ - 2; // 0..5
                    uint32_t tid = ((uint32_t)tok_prefix_idx_ << 8) | ch;
                    uint8_t last_b = ch;
                    bool has_nl = false;
                    uint8_t dcol = 1;
                    uint32_t shash = tid;
                    if (tid < dict_->dict2.size()) {
                        if (need_orig) {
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
                        const auto &m = dict_->meta2[tid];
                        last_b = m.last_byte;
                        has_nl = (m.last_nl != 0);
                        dcol = m.nl_col;
                        shash = m.stem_hash;
                    }
                    uint32_t full_id = ((uint32_t)(3 + mod) << 16) | tid;
                    push_token_event(full_id, shash, last_b, has_nl, dcol);
                    tok_state_ = 0;
                    after_tok2_ = 1;
                    c1_ctx_ = last_b;
                    c1_class_ = byte_class(last_b);
                } else {
                    uint8_t r = dict_->role[ch];
                    if (r == 0) {
                        if (need_orig) feed_orig_byte(ch);
                        push_token_event(0x10000u | ch, ch, ch, ch == '\n', ch == '\n' ? 0 : 1);
                        tok_state_ = 0;
                        c1_ctx_ = ch;
                        c1_class_ = byte_class(ch);
                    } else if (r == 1) {
                        tok_state_ = 1;
                        c1_ctx_ = ch;
                        c1_class_ = 14;
                    } else if (r == 2) {
                        uint32_t tid = dict_->code_idx[ch];
                        uint8_t last_b = ch;
                        bool has_nl = false;
                        uint8_t dcol = 1;
                        uint32_t shash = tid;
                        if (tid < dict_->dict1.size()) {
                            if (need_orig) {
                                for (uint8_t oc : dict_->dict1[tid]) feed_orig_byte(oc);
                            }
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
                        // r in 3..8 -> modifier m = r - 3 -> tok_state_ = 2 + m
                        tok_state_ = (int)(r - 1);
                        tok_prefix_idx_ = dict_->code_idx[ch];
                        tok_prefix_byte_ = ch;
                        c1_ctx_ = ch;
                        c1_class_ = 15;
                    }
                }
            }

            c2_class_ = byte_class(c2_);
            is_b2_ = (tok_state_ >= 2) ? 1 : 0;
            if (is_b2_ && (bits_ & 256)) {
                size_t base = (size_t)tok_prefix_idx_ << 8;
                if (base < dict_->dict2.size()) {
                    size_t rem = dict_->dict2.size() - base;
                    b2_max_ = (rem >= 256) ? 255 : (int)(rem - 1);
                }
            }

            match_.on_byte(pos);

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

            uint64_t st_salt = is_b2_ ? ((uint64_t)tok_prefix_byte_ * 0x9e3779b97f4a7c15ULL) : 0ULL;
            uint64_t p_salt = is_b2_ ? ((uint64_t)(tok_prefix_idx_ + 1) * 0xbf58476d1ce4e5b9ULL) : 0ULL;

            uint32_t pt_col = (tcol_ < 256) ? prev_tline_[tcol_] : 0;
            uint32_t pt_next = (tcol_ + 1 < 256) ? prev_tline_[tcol_ + 1] : 0;

            bh_[0] = hash64(h2 ^ 0x1111ULL);
            bh_[1] = hash64(h3 ^ 0x2222ULL);
            bh_[2] = hash64(h4 ^ 0x3333ULL);
            if (bits_ & 4096) {
                uint64_t h5 = h4 | ((uint64_t)c5_ << 32);
                bh_[3] = hash64(h5 ^ 0x4444ULL);
            } else {
                bh_[3] = hash64(h6 ^ 0x4444ULL);
            }
            if (bits_ & 512) {
                bh_[4] = hash64(((uint64_t)s1_ ^ ((uint64_t)s2_ << 32)) ^ p_salt ^ 0x5555ULL);
            } else {
                bh_[4] = hash64(h8 ^ 0x5555ULL);
            }
            if (bits_ & 16) {
                bh_[5] = hash64(w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)sep_ << 56) ^ st_salt ^ 0x6666ULL);
            } else {
                bh_[5] = hash64(h12 ^ 0x6666ULL);
            }
            if (bits_ & 64) {
                bh_[6] = hash64(((uint64_t)s1_ * 0x9e3779b97f4a7c15ULL) ^ p_salt ^ 0x7777ULL);
            } else {
                bh_[6] = hash64(((uint64_t)t1_ * 0x9e3779b97f4a7c15ULL) ^ st_salt ^ 0x7777ULL);
            }
            if (bits_ & 8192) {
                bh_[7] = hash64(((uint64_t)s1_ ^ ((uint64_t)s2_ << 32)) ^ p_salt ^ 0x8888ULL);
            } else {
                bh_[7] = hash64(((uint64_t)t1_ ^ ((uint64_t)t2_ << 20)) ^ st_salt ^ 0x8888ULL);
            }
            if (bits_ & 2048) {
                bh_[8] = hash64(((uint64_t)s1_ ^ ((uint64_t)s2_ << 21) ^ ((uint64_t)s3_ << 42)) ^ p_salt ^ 0x9999ULL);
            } else {
                bh_[8] = hash64(((uint64_t)t1_ ^ ((uint64_t)t2_ << 20) ^ ((uint64_t)t3_ << 40)) ^ st_salt ^ 0x9999ULL);
            }
            if (bits_ & 1024) {
                bh_[9] = hash64(((uint64_t)s2_ * 0xbf58476d1ce4e5b9ULL) ^ p_salt ^ 0xaaaaULL);
            } else {
                bh_[9] = hash64(((uint64_t)t2_ * 0xbf58476d1ce4e5b9ULL) ^ st_salt ^ 0xaaaaULL);
            }
            if (bits_ & 32) {
                uint8_t pl_col = (col_ < 512) ? prev_line_[col_] : 0;
                uint8_t pl_next = (col_ + 1 < 512) ? prev_line_[col_ + 1] : 0;
                bh_[10] = hash64(((uint64_t)pl_col | ((uint64_t)pl_next << 8) | ((uint64_t)last_orig_byte_ << 16) |
                                  ((uint64_t)(col_ & 63) << 24)) ^ st_salt ^ 0xbbbbULL);
            } else if (bits_ & 16384) {
                bh_[10] = hash64(((uint64_t)s1_ ^ ((uint64_t)s3_ << 32)) ^ ((uint64_t)last_orig_byte_ << 24) ^ p_salt ^ 0xbbbbULL);
            } else {
                bh_[10] = hash64(((uint64_t)t1_ ^ ((uint64_t)t3_ << 20)) ^ ((uint64_t)last_orig_byte_ << 48) ^ st_salt ^ 0xbbbbULL);
            }
            bh_[11] = hash64(((uint64_t)pt_col ^ ((uint64_t)pt_next << 20) ^ ((uint64_t)(tcol_ & 63) << 40)) ^
                             ((bits_ & 16384) ? p_salt : st_salt) ^ 0xccccULL);
        }

#if FUS_USE_SPARSE_MATCH
        if (u16_.awake()) {
            sparse_.clear_active();
        } else {
            constexpr bool sparse_always = (FUS_SPARSE_LANE_MODE == 1 || FUS_SPARSE_LANE_MODE == 2 ||
                                            FUS_SPARSE_LANE_MODE == 5);
            const bool sparse_needed = sparse_always || match_.length() == 0 ||
                                       (FUS_SPARSE_LANE_MODE == 4 && match_.length() < FUS_SPARSE_SUM_MAXLEN);
            sparse_.on_byte(pos, sparse_needed);
        }
#endif

        // Snapshot the causal plaintext-structure state after the previous
        // transformed byte has been fully interpreted.  The byte-continuation
        // lanes occupy mixer inputs 32..35; direct bit lanes occupy 36..39.
        sstate_.prepare();
        xh_[0] = sstate_.k_text_cur;
        xh_[1] = sstate_.k_text_curprev;
        xh_[2] = sstate_.k_text_nest;
        xh_[3] = sstate_.k_gap_joint;
        xact_top_ = 0;
        if (FUS_TL_TEXT && sstate_.a_text_cur) xact_top_ |= 1u;
        if (FUS_TL_TEXT && sstate_.a_text_curprev) xact_top_ |= 2u;
        if (FUS_TL_TEXT && sstate_.a_text_nest) xact_top_ |= 4u;
        // Lane 35 is reserved for the complementary syntax-skeleton order.
        // The sparser gap-joint byte lane was dominated by the direct lanes.

#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.prefetch(xh_, xact_top_);
        topx_.set_byte(xh_, xact_top_);
#endif
        xk_syn_ = sstate_.k_syn;
        xk_syn2_ = sstate_.k_syn2;
        xk_balance_ = sstate_.k_balance;
        xk_balance2_ = sstate_.k_balance2;
        syn_act_ = (FUS_TL_SYNSKEL != 0) && sstate_.a_syn;
        syn2_act_ = (FUS_TL_SYNSKEL != 0) && sstate_.a_syn2;
        balance_act_ = (FUS_TL_BALANCE != 0) && sstate_.a_balance;
        balance2_act_ = (FUS_TL_BALANCE != 0) && sstate_.a_balance2;
#if FUS_TL_DMC
        dmc_.prepare_byte();
#endif

#if FUS_USE_TOP3
        // Raw-order hashes are independent of the cm_bits feature switches.  The
        // remaining lanes deliberately reuse the proven transform-aware hashes.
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
        th_[0]  = hash64(rh4 ^ 0x3333ULL);
        th_[1]  = hash64(rh5 ^ 0x3b3bULL);
        th_[2]  = hash64(rh6 ^ 0x4444ULL);
        th_[3]  = hash64(rh8 ^ 0x5555ULL);
        th_[4]  = hash64(rh12 ^ 0x6666ULL);
        th_[5]  = hash64(rh16 ^ 0x6e6eULL);
        th_[6]  = bh_[6];
        th_[7]  = bh_[7];
        th_[8]  = bh_[8];
        th_[9]  = bh_[5];
        th_[10] = bh_[9];
        th_[11] = bh_[10];
        th_[12] = bh_[11];
        int wbin_top = (wlen_ == 0) ? 0 : (wlen_ < 3 ? 1 : (wlen_ < 5 ? 2 :
                       (wlen_ < 8 ? 3 : (wlen_ < 12 ? 4 : (wlen_ < 16 ? 5 :
                       (wlen_ < 24 ? 6 : 7))))));
        int lbin1 = (l1_ == 0) ? 0 : (l1_ < 3 ? 1 : (l1_ < 5 ? 2 : (l1_ < 8 ? 3 :
                   (l1_ < 12 ? 4 : (l1_ < 20 ? 5 : 6)))));
        int lbin2 = (l2_ == 0) ? 0 : (l2_ < 3 ? 1 : (l2_ < 5 ? 2 : (l2_ < 8 ? 3 :
                   (l2_ < 12 ? 4 : (l2_ < 20 ? 5 : 6)))));
        uint64_t role_key = (uint64_t)c1_class_ | ((uint64_t)c2_class_ << 4) |
                            ((uint64_t)is_b2_ << 8) | ((uint64_t)after_tok2_ << 9) |
                            ((uint64_t)(tok_state_ & 7) << 10) | ((uint64_t)wbin_top << 13) |
                            ((uint64_t)r1_ << 16) | ((uint64_t)r2_ << 20) |
                            ((uint64_t)lbin1 << 24) | ((uint64_t)lbin2 << 28) |
                            ((uint64_t)(tcol_ & 15) << 32);
        th_[13] = hash64(role_key ^ 0xd13dULL);
        th_[14] = hash64(rh2 ^ 0x1111ULL);
        th_[15] = hash64(rh3 ^ 0x2222ULL);
        top_.prefetch(th_);
        top_.set_byte(th_);
#endif

#if FUS_USE_DSEL
        uint64_t dh_ps = is_b2_ ? ((uint64_t)(tok_prefix_idx_ + 1) * 0xbf58476d1ce4e5b9ULL) : 0ULL;
        uint64_t dh_ss = is_b2_ ? ((uint64_t)tok_prefix_byte_ * 0x9e3779b97f4a7c15ULL) : 0ULL;
        dh_[0] = hash64(((uint64_t)c1_ | ((uint64_t)c2_ << 8) | ((uint64_t)c3_ << 16)) ^ 0x5151ULL);
        dh_[1] = th_[2];
        dh_[2] = hash64(((uint64_t)s1_ ^ ((uint64_t)s2_ << 32)) ^ dh_ps ^ 0x5252ULL);
        dh_[3] = hash64(((uint64_t)t1_ ^ ((uint64_t)t2_ << 20)) ^ ((uint64_t)last_orig_byte_ << 48) ^ dh_ss ^ 0x5353ULL);
        dmask_ = (uint32_t)((level_ < 0 ? (1 << 14) : (1 << 21)) - 1);
#endif

        o2_.prefetch(bh_[0]);
        o3_.prefetch(bh_[1]);
        o4_.prefetch(bh_[2]);
        o6_.prefetch(bh_[3]);
        o8_.prefetch(bh_[4]);
        o12_.prefetch(bh_[5]);
        word0_.prefetch(bh_[6]);
        word1_.prefetch(bh_[7]);
        word2_.prefetch(bh_[8]);
        sp13_.prefetch(bh_[9]);
        sp24_.prefetch(bh_[10]);
        rec0_.prefetch(bh_[11]);
        if (mbsub_act_) mbsub_.prefetch(mbsub_key_);
        if (mbalt_act_) mbalt_.prefetch(mbalt_key_);
        if (mblex_act_) mblex_.prefetch(mblex_key_);
        if (mbtok_act_) mbtok_.prefetch(mbtok_key_);

#if FUS_USE_SSE_CASCADE
        uint8_t sse_b1 = c1_;
        uint8_t sse_b2 = c2_;
        uint8_t sse_b3 = c3_;
#if FUS_SSE_CTX_MODE == 1 || FUS_SSE_CTX_MODE == 3
        sse_b1 = c1_ctx_;
#elif FUS_SSE_CTX_MODE >= 4
        sse_b1 = oc1_;
        sse_b2 = oc2_;
        sse_b3 = oc3_;
#endif
        sse_prev1_hi_ = (uint32_t)sse_b1 << 8;
        sse_hash2_ = paq_hash2(sse_b1, sse_b2);
        sse_hash3_ = paq_hash3(sse_b1, sse_b2, sse_b3);
#if FUS_SSE_WORD_KEY_MODE == 1
        uint32_t word_key = (uint32_t)hash64(w0_ ^ (w1_ * 0x9e3779b97f4a7c15ULL) ^
                                             ((uint64_t)sep_ << 56) ^ (uint64_t)(wlen_ & 63));
#elif FUS_SSE_WORD_KEY_MODE == 2
        uint32_t word_key = (uint32_t)w0_ ^ ((uint32_t)(wlen_ & 63) << 24) ^
                            ((uint32_t)sep_ << 16);
#else
        uint32_t word_key = hash32((uint32_t)w0_ ^ ((uint32_t)(wlen_ & 63) << 24) ^
                                   ((uint32_t)sep_ << 16));
#endif
        sse_key4_ = word_key ^ ((uint32_t)sse_b1 << 8);
        sse_bankbit_ = 0;
#if FUS_SSE_CTX_MODE == 2 || FUS_SSE_CTX_MODE == 3 || FUS_SSE_CTX_MODE >= 5
        sse_bankbit_ = is_b2_ ? (1u << 14) : 0u;
#endif
#endif

        const uint32_t w4_tok_aux = (uint32_t)(tok_state_ & 7) |
                                    ((uint32_t)is_b2_ << 3) |
                                    ((uint32_t)after_tok2_ << 4) |
                                    ((uint32_t)r1_ << 5) |
                                    ((uint32_t)std::min<int>(15, l1_) << 9);
        w4_.prepare(pos, c1_, c2_, c3_, c4_, c5_, c6_, s1_, s2_, t1_, t2_,
                    w4_tok_aux, dict_ != nullptr, u16_.awake() || zip_.awake());
        active_models_ = W4_END;
        if (u16_.awake() || zip_.awake()) active_models_ = ZIP_DOMAIN_END;
        if (domain_.lane_mask() != 0) active_models_ = DYNAMIC_DOMAIN_END;
        if (neural_.enabled()) active_models_ = NEURAL_DOMAIN_END;

        const int start_ml = match_.length();
        match_start_live_ = (start_ml > 0);
        match_broke_this_byte_ = false;
        if (match_broke_prev_byte_) mstate_ = 4;
        else if (match_start_live_) mstate_ = (start_ml < 6) ? 1 : 2;
        else mstate_ = 0;
        if (neural_.enabled()) {
            NeuralContext nc;
            nc.pos = pos_;
            nc.c1 = c1_; nc.c2 = c2_; nc.c3 = c3_; nc.c4 = c4_; nc.c5 = c5_; nc.c6 = c6_;
            nc.w0 = w0_; nc.w1 = w1_; nc.w2 = w2_; nc.sep = sep_; nc.wlen = wlen_;
            nc.stem = s1_; nc.stem2 = s2_; nc.tokid = t1_;
            nc.col = col_; nc.tcol = tcol_;
            nc.c1_class = c1_class_; nc.c2_class = c2_class_;
            nc.is_b2 = is_b2_; nc.after_tok2 = after_tok2_; nc.tok_state = tok_state_;
            nc.match_len = start_ml;
            nc.match_state = mstate_;
            nc.uncertainty_q8 = surp_ema_q8_;
            neural_.start_byte(nc);
        }
        byte_cost_q8_ = 0;
        c0_ = 1;
#if FUS_USE_SSE_CASCADE
        sse_.prefetch_rows(c0_, sse_prev1_hi_, sse_hash2_, sse_hash3_, sse_key4_eff(), sse_bankbit_, 0);
#endif
    }

    template <int ACTIVE_MODELS>
    static inline uint32_t input_nonzero_mask(const int16_t *inputs) noexcept {
        uint32_t mask = 0;
#if PIPR_NEON
        for (int k = 0; k < ACTIVE_MODELS / 8; ++k) {
            uint16x8_t x = vreinterpretq_u16_s16(vld1q_s16(inputs + k * 8));
            mask |= (vmaxvq_u16(x) != 0 ? (1u << k) : 0u);
        }
#else
        for (int k = 0; k < ACTIVE_MODELS / 8; ++k) {
            bool any = false;
            for (int j = 0; j < 8; ++j) any |= inputs[k * 8 + j] != 0;
            mask |= any ? (1u << k) : 0u;
        }
#endif
        return mask;
    }

    inline bool crown_evidence_active() const noexcept {
        return !u16_.awake() && (!FUS_CROWN_ZIP_GATE || !zip_.awake());
    }

    inline void neural_mix_inputs(int16_t *nin) const noexcept {
        for (int i = 0; i < NUM_MODELS; ++i) nin[i] = 0;
        nin[NEURAL_DOMAIN_BASE + 0] = in_[NEURAL_DOMAIN_BASE + 0];
        nin[NEURAL_DOMAIN_BASE + 1] = in_[NEURAL_DOMAIN_BASE + 1];
        nin[NEURAL_DOMAIN_BASE + 5] = in_[NEURAL_DOMAIN_BASE + 5];
        for (int lane = 8; lane <= 14; ++lane) nin[NEURAL_DOMAIN_BASE + lane] = in_[NEURAL_DOMAIN_BASE + lane];
    }

    inline int neural_mix_context(int bit_idx, int ml) const noexcept {
        const int mb = (ml == 0) ? 0 : (ml < 4 ? 1 : (ml < 7 ? 2 : (ml < 12 ? 3 : (ml < 20 ? 4 : (ml < 40 ? 5 : (ml < 80 ? 6 : 7))))));
        return ((bit_idx & 7) << 7) | (mb << 4) | (c1_class_ & 15);
    }

    inline int16_t neural_ensemble_lane(int bit_idx, int ml, int train_bit = -1) noexcept {
        if (!neural_.enabled()) return 0;
        alignas(16) int16_t nin[NUM_MODELS];
        neural_mix_inputs(nin);
        const int cx = neural_mix_context(bit_idx, ml);
        const int d = (train_bit >= 0)
            ? neural_mix_.predict_update<NEURAL_DOMAIN_END>(cx, nin, train_bit)
            : neural_mix_.predict<NEURAL_DOMAIN_END>(cx, nin);
        return (int16_t)G_TAB.stretch_p16(G_TAB.squash(d));
    }

    inline void train_neural_ensemble(int bit) noexcept {
        alignas(16) int16_t nin[NUM_MODELS];
        neural_mix_inputs(nin);
        neural_mix_.update<NEURAL_DOMAIN_END>(bit, nin, 0xffffffffu);
    }

    template <int ACTIVE_MODELS>
    inline uint16_t predict_bit_impl(int bit_idx) noexcept {
        int nib_ctx;
        if (bit_idx == 0) {
            o2_.set_nibble_context(bh_[0]);
            o3_.set_nibble_context(bh_[1]);
            o4_.set_nibble_context(bh_[2]);
            o6_.set_nibble_context(bh_[3]);
            o8_.set_nibble_context(bh_[4]);
            o12_.set_nibble_context(bh_[5]);
            word0_.set_nibble_context(bh_[6]);
            word1_.set_nibble_context(bh_[7]);
            word2_.set_nibble_context(bh_[8]);
            sp13_.set_nibble_context(bh_[9]);
            sp24_.set_nibble_context(bh_[10]);
            rec0_.set_nibble_context(bh_[11]);
            if (mbsub_act_) mbsub_.set_nibble_context(mbsub_key_);
            if (mbalt_act_) mbalt_.set_nibble_context(mbalt_key_);
            if (mblex_act_) mblex_.set_nibble_context(mblex_key_);
            if (mbtok_act_) mbtok_.set_nibble_context(mbtok_key_);
            if (syn_act_) synskel_.set_nibble_context(xk_syn_);
            if (syn2_act_) synskel2_.set_nibble_context(xk_syn2_);
            if (balance_act_) balance_.set_nibble_context(xk_balance_);
            if (balance2_act_) balance2_.set_nibble_context(xk_balance2_);
            nib_ctx = 1;
        } else if (bit_idx == 4) {
            uint64_t hn = (uint64_t)c0_ * 0x9e3779b97f4a7c15ULL;
            o2_.prefetch(bh_[0] ^ hn);
            o3_.prefetch(bh_[1] ^ hn);
            o4_.prefetch(bh_[2] ^ hn);
            o6_.prefetch(bh_[3] ^ hn);
            o8_.prefetch(bh_[4] ^ hn);
            o12_.prefetch(bh_[5] ^ hn);
            word0_.prefetch(bh_[6] ^ hn);
            word1_.prefetch(bh_[7] ^ hn);
            word2_.prefetch(bh_[8] ^ hn);
            sp13_.prefetch(bh_[9] ^ hn);
            sp24_.prefetch(bh_[10] ^ hn);
            rec0_.prefetch(bh_[11] ^ hn);

            o2_.set_nibble_context(bh_[0] ^ hn);
            o3_.set_nibble_context(bh_[1] ^ hn);
            o4_.set_nibble_context(bh_[2] ^ hn);
            o6_.set_nibble_context(bh_[3] ^ hn);
            o8_.set_nibble_context(bh_[4] ^ hn);
            o12_.set_nibble_context(bh_[5] ^ hn);
            word0_.set_nibble_context(bh_[6] ^ hn);
            word1_.set_nibble_context(bh_[7] ^ hn);
            word2_.set_nibble_context(bh_[8] ^ hn);
            sp13_.set_nibble_context(bh_[9] ^ hn);
            sp24_.set_nibble_context(bh_[10] ^ hn);
            rec0_.set_nibble_context(bh_[11] ^ hn);
            if (mbsub_act_) mbsub_.set_nibble_context(mbsub_key_ ^ hn);
            if (mbalt_act_) mbalt_.set_nibble_context(mbalt_key_ ^ hn);
            if (mblex_act_) mblex_.set_nibble_context(mblex_key_ ^ hn);
            if (mbtok_act_) mbtok_.set_nibble_context(mbtok_key_ ^ hn);
            if (syn_act_) synskel_.set_nibble_context(xk_syn_ ^ hn);
            if (syn2_act_) synskel2_.set_nibble_context(xk_syn2_ ^ hn);
            if (balance_act_) balance_.set_nibble_context(xk_balance_ ^ hn);
            if (balance2_act_) balance2_.set_nibble_context(xk_balance2_ ^ hn);
            nib_ctx = 1;
        } else {
            nib_ctx = (bit_idx < 4) ? c0_ : (c0_ - ((c0_ >> (bit_idx - 4)) << (bit_idx - 4)) + (1 << (bit_idx - 4)));
        }

        [[maybe_unused]] uint32_t icm_h = hash32((uint32_t)c0_ | ((uint32_t)c1_ << 8) | ((uint32_t)c2_ << 16));
        const int sm_cond = c1_class_;
        int o0_cx = (bits_ & 2) ? ((is_b2_ << 8) | c0_) : c0_;
        int c1_bank = (bits_ & 4) ? ((after_tok2_ << 8) | c1_ctx_) : (int)c1_ctx_;

        // Mixer rows are the largest per-bit random accesses.  Their contexts are
        // already causal at bit start, while the input experts below take long
        // enough to hide much of the row latency.  Prefetching is a scheduling-only
        // change: no probability, update order, or bitstream value depends on it.
        {
            const int ml_pf = match_.length();
            const int mb_pf = dict_
                ? ((ml_pf == 0) ? 0 : (ml_pf < 4 ? 1 : (ml_pf < 7 ? 2 : (ml_pf < 12 ? 3 : (ml_pf < 20 ? 4 : (ml_pf < 40 ? 5 : (ml_pf < 80 ? 6 : 7)))))))
                : ((ml_pf == 0) ? 0 : (ml_pf < 6 ? 1 : (ml_pf < 10 ? 2 : (ml_pf < 16 ? 3 : (ml_pf < 32 ? 4 : (ml_pf < 64 ? 5 : (ml_pf < 128 ? 6 : 7)))))));
            int mix0_bank_pf = c1_bank;
            int m1_hi_pf = (bits_ & 8) ? ((is_b2_ << 3) | mb_pf) : mb_pf;
            if (u16_.awake()) {
                const int role_pf = u16_.role_state();
                mix0_bank_pf = ((u16_.activity_bin() & 7) << 4) | ((role_pf == 2 ? 1 : 0) << 3) | (c1_ & 7);
                m1_hi_pf = u16_.activity_bin() & 7;
            }
            const int col_b_pf = dict_ ? ((tcol_ < 64) ? tcol_ : 63) : ((col_ < 64) ? col_ : 63);
            const int mreg4_pf = (mstate_ == 0) ? 0 : ((mstate_ == 1 || mstate_ == 2) ? 1 : (mstate_ == 3 ? 2 : 3));
            const int h4_pf = (mreg4_pf << 3) | (is_b2_ ? 4 : 0) | (after_tok2_ ? 2 : 0) |
                              ((tok_state_ != 0) ? 1 : 0);
            const int wbin_pf = (wlen_ == 0) ? 0 : (wlen_ < 3 ? 1 : (wlen_ < 5 ? 2 :
                       (wlen_ < 8 ? 3 : (wlen_ < 12 ? 4 : (wlen_ < 16 ? 5 :
                       (wlen_ < 24 ? 6 : 7))))));
            mix0_.prefetch_row((mix0_bank_pf << 3) | bit_idx);
            mix1_.prefetch_row((m1_hi_pf << 8) | c0_);
            mix2_.prefetch_row((col_b_pf << 4) | c1_class_);
            mix3_.prefetch_row((c1_class_ << 7) | (c2_class_ << 3) | bit_idx);
            mix4_.prefetch_row((h4_pf << 7) | (c1_class_ << 3) | bit_idx);
            mix5_.prefetch_row((wbin_pf << 7) | (c1_class_ << 3) | bit_idx);
        }

        in_[0]  = G_TAB.stretch12[o0_.p12(o0_cx)];
        in_[1]  = G_TAB.stretch12[o1_.p12((c1_bank << 8) | c0_)];
        in_[2]  = G_TAB.stretch12[o2_.predict(nib_ctx, sm_cond)];
#if FUS_REP3
        in_[3]  = G_TAB.stretch12[dd0_.p12((uint32_t)(hash64(dh_[0] ^ (uint64_t)c0_) & dmask_))];
#elif FUS_USE_MSLOW
        in_[3]  = G_TAB.stretch12[o0s_.p12(o0_cx)];
#else
        in_[3]  = G_TAB.stretch12[o3_.predict(nib_ctx, sm_cond)];
#endif
        in_[4]  = G_TAB.stretch12[o4_.predict(nib_ctx, sm_cond)];
#if FUS_REP5
        in_[5]  = G_TAB.stretch12[dd1_.p12((uint32_t)(hash64(dh_[1] ^ (uint64_t)c0_) & dmask_))];
#else
        in_[5]  = G_TAB.stretch12[o6_.predict(nib_ctx, sm_cond)];
#endif
#if FUS_REP6
        in_[6]  = G_TAB.stretch12[dd2_.p12((uint32_t)(hash64(dh_[2] ^ (uint64_t)c0_) & dmask_))];
#else
        in_[6]  = G_TAB.stretch12[o8_.predict(nib_ctx, sm_cond)];
#endif
        in_[7]  = G_TAB.stretch12[o12_.predict(nib_ctx, sm_cond)];
        in_[8]  = G_TAB.stretch12[word0_.predict(nib_ctx, sm_cond)];
        in_[9]  = G_TAB.stretch12[word1_.predict(nib_ctx, sm_cond)];
#if FUS_REP10
        in_[10] = G_TAB.stretch12[dd3_.p12((uint32_t)(hash64(dh_[3] ^ (uint64_t)c0_) & dmask_))];
#elif FUS_USE_MSLOW
        in_[10] = G_TAB.stretch12[o1s_.p12((c1_bank << 8) | c0_)];
#else
        in_[10] = G_TAB.stretch12[word2_.predict(nib_ctx, sm_cond)];
#endif
        in_[11] = G_TAB.stretch12[sp13_.predict(nib_ctx, sm_cond)];
        in_[12] = G_TAB.stretch12[sp24_.predict(nib_ctx, sm_cond)];
        in_[13] = G_TAB.stretch12[rec0_.predict(nib_ctx, sm_cond)];
        {
            const int exact_q = match_.predict(bit_idx, c0_);
            int sparse_q = 2048;
#if FUS_USE_SPARSE_MATCH
            sparse_q = sparse_.predict(bit_idx, c0_);
#endif
            int combined_q = exact_q;
            int direct_d = 0;
            bool use_direct_d = false;
#if FUS_USE_SPARSE_MATCH
            if (sparse_q != 2048) {
                if (match_.length() == 0) {
                    combined_q = sparse_q;
                } else {
                    direct_d = std::clamp((int)G_TAB.stretch12[exact_q] + (int)G_TAB.stretch12[sparse_q], -2048, 2047);
                    use_direct_d = true;
                }
            }
#endif
            in_[14] = use_direct_d ? (int16_t)direct_d : G_TAB.stretch12[combined_q];
        }
#if FUS_USE_O2D
        uint32_t o2k = (uint32_t)c0_ | ((uint32_t)c1_ctx_ << 8) | ((uint32_t)c2_ << 16) |
                       ((uint32_t)is_b2_ << 24) | ((uint32_t)after_tok2_ << 25);
        in_[15] = G_TAB.stretch12[o2d_.p12(hash32(o2k) & o2d_mask_)];
#elif FUS_REP15
        in_[15] = G_TAB.stretch12[dd2_.p12((uint32_t)(hash64(dh_[2] ^ ((uint64_t)c0_ << 8)) & dmask_))];
#elif FUS_USE_MSLOW
        in_[15] = G_TAB.stretch12[o1t_.p12((c1_bank << 8) | c0_)];
#else
        in_[15] = G_TAB.stretch12[icm_.predict(icm_h)];
#endif
#if FUS_USE_TOP3
        top_.predict_all(in_ + 16);
        for (int i = 0; i < 16; ++i) {
            if ((FUS_TOP3_LANES & (1u << i)) == 0) in_[16 + i] = 0;
        }
#else
        for (int i = 16; i < NUM_MODELS; ++i) in_[i] = 0;
#endif

        for (int i = 0; i < 16; ++i) {
            if ((FUS_INPUT_MASK & (1u << i)) == 0) in_[i] = 0;
        }

#if FUS_PPMD_ENABLE
        static_assert(FUS_PPMD_REPLACE >= 16 && FUS_PPMD_REPLACE < 32);
        const int ppmd_p = ppmd_skip_ ? 2048 : ppmd_.bit_p12(bit_idx, c0_);
        ppmd_p_cur_ = ppmd_p;
        in_[FUS_PPMD_REPLACE] = G_TAB.stretch12[ppmd_p];
#if FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT
        const int ppmd_f0 = ppmd_skip_ ? 2048 : (FUS_TRIE_FAST_MAIN_HIGH ? ppmd_fast_.bit_p12_hi(bit_idx, c0_) : ppmd_fast_.bit_p12(bit_idx, c0_));
        const int ppmd_f = std::clamp(2048 + (int)(((int64_t)(ppmd_f0 - 2048) * FUS_PPMD_FAST_OUT_SCALE) / 256), 1, 4095);
        in_[FUS_PPMD_SECOND_REPLACE] = G_TAB.stretch12[ppmd_f];
#if FUS_TRIE_ORIG_FAST
        const int ppmd_hi0 = ppmd_skip_ ? 2048 : ppmd_fast_.bit_p12_hi(bit_idx, c0_);
        in_[FUS_PPMD_REPLACE] = G_TAB.stretch12[ppmd_f];
        in_[FUS_PPMD_SECOND_REPLACE] = G_TAB.stretch12[ppmd_hi0];
#endif
#elif FUS_TRIE_ENABLE && FUS_TRIE_DUAL
        const int ppmd_h = ppmd_skip_ ? 2048 : ppmd_.bit_p12_high(bit_idx, c0_);
        in_[FUS_PPMD_SECOND_REPLACE] = G_TAB.stretch12[ppmd_h];
#elif FUS_PPMD_SECOND
        const int ppmd_hi_p = ppmd_skip_ ? 2048 : ppmd_.bit_p12_hi(bit_idx, c0_);
        in_[FUS_PPMD_SECOND_REPLACE] = G_TAB.stretch12[ppmd_hi_p];
#endif
#endif

#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.predict_all(in_ + 32);
#else
        in_[32] = in_[33] = in_[34] = in_[35] = 0;
#endif
#if FUS_TL_SYNSKEL
        if (syn2_act_) {
            int q = synskel2_.predict(nib_ctx, sm_cond);
            in_[35] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        } else {
            in_[35] = 0;
        }
#else
        in_[35] = 0;
#endif
        in_[36] = 0;
        in_[37] = 0;
        in_[38] = 0;
        in_[39] = 0;
#if FUS_TL_SYNSKEL
        if (syn_act_) {
            int q = synskel_.predict(nib_ctx, sm_cond);
            in_[36] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif
#if FUS_TL_BALANCE
        if (balance_act_) {
            int q = balance_.predict(nib_ctx, sm_cond);
            in_[37] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif
#if FUS_TL_BALANCE
        if (balance2_act_) {
            int q = balance2_.predict(nib_ctx, sm_cond);
            in_[38] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif
#if FUS_TL_DMC
        {
            uint16_t q = dmc_.input_q12();
            in_[39] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif

        in_[LANE_DBLIND_A] = 0;
        in_[LANE_DBLIND_B] = 0;
        in_[LANE_DBLIND_C] = 0;
        in_[LANE_WORDIND_CUR] = 0;
        in_[LANE_WORDIND_PREV] = 0;
        in_[LANE_WORDIND_BIGRAM] = 0;
        in_[46] = 0;
        in_[47] = 0;
#if (FUS_CONF_MODE & 16) && FUS_TRIE_ENABLE
        if (conf_q12_ >= FUS_CONF_TOP_MIN) {
            const int sh = 7 - bit_idx;
            if (((conf_sym_ | 0x100) >> (sh + 1)) == c0_) {
                const int st = G_TAB.stretch12[std::clamp(conf_q12_, 1, 4095)];
                in_[47] = (int16_t)((((conf_sym_ >> sh) & 1) ? st : -st));
            }
        }
#endif
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT && FUS_TRIE_ORIG_FAST
        in_[46] = G_TAB.stretch12[ppmd_p];
#endif
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT && FUS_TRIE_FAST_HI_LANE
        const int ppmd_fast_hi = ppmd_skip_ ? 2048 : ppmd_fast_.bit_p12_hi(bit_idx, c0_);
        in_[FUS_TRIE_FAST_HI_LANE] = G_TAB.stretch12[ppmd_fast_hi];
#endif
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE && FUS_TRIE_HIGH_LANE
        const int ppmd_trie_hi = ppmd_skip_ ? 2048 : ppmd_.bit_p12_high(bit_idx, c0_);
        in_[FUS_TRIE_HIGH_LANE] = G_TAB.stretch12[ppmd_trie_hi];
#endif
        const uint8_t crown_bitctx8 = (uint8_t)c0_;
        if (uint16_t q = dblind_a_.input(crown_bitctx8, 0x1D1BEC71000ULL)) {
            if (crown_evidence_active()) in_[LANE_DBLIND_A] = G_TAB.stretch12[q];
        }
        if (uint16_t q = dblind_b_.input(crown_bitctx8, 0x1D1BEC72000ULL)) {
            if (crown_evidence_active()) in_[LANE_DBLIND_B] = G_TAB.stretch12[q];
        }
        if (uint16_t q = dblind_c_.input(crown_bitctx8, 0x1D1BEC73000ULL)) {
            if (crown_evidence_active()) in_[LANE_DBLIND_C] = G_TAB.stretch12[q];
        }
        if (uint16_t q = wordind_cur_.input(crown_bitctx8)) {
            if (crown_evidence_active()) in_[LANE_WORDIND_CUR] = G_TAB.stretch12[q];
        }
        if (uint16_t q = wordind_prev_.input(crown_bitctx8)) {
            if (crown_evidence_active()) in_[LANE_WORDIND_PREV] = G_TAB.stretch12[q];
        }
        if (uint16_t q = wordind_bigram_.input(crown_bitctx8)) {
            if (crown_evidence_active()) in_[LANE_WORDIND_BIGRAM] = G_TAB.stretch12[q];
        }

        in_[LANE_MB_SUB] = 0;
        in_[LANE_MB_ALT] = 0;
        if constexpr ((FUS_MBSUB_ENABLE) != 0) {
            if (mbsub_act_) {
                const int q = mbsub_.predict(nib_ctx, sm_cond);
                in_[LANE_MB_SUB] = (q == 2048) ? 0 : G_TAB.stretch12[q];
            }
        }
        if constexpr ((FUS_MBALT_ENABLE) != 0) {
            if (mbalt_act_) {
                const int q = mbalt_.predict(nib_ctx, sm_cond);
                in_[LANE_MB_ALT] = (q == 2048) ? 0 : G_TAB.stretch12[q];
            }
        }
        in_[LANE_MB_LEX] = 0;
        if constexpr ((FUS_MBSUB_ENABLE) != 0) {
            if (mblex_act_) {
                const int q = mblex_.predict(nib_ctx, sm_cond);
                in_[LANE_MB_LEX] = (q == 2048) ? 0 : G_TAB.stretch12[q];
            }
        }
        in_[LANE_MB_TOK] = 0;
        if constexpr ((FUS_MBSUB_ENABLE) != 0) {
            if (mbtok_act_) {
                const int q = mbtok_.predict(nib_ctx, sm_cond);
                in_[LANE_MB_TOK] = (q == 2048) ? 0 : G_TAB.stretch12[q];
            }
        }
        for (int i = 0; i < 4; ++i) in_[LANE_MB_ED0 + i] = 0;
        if constexpr ((FUS_MBEDIT_ENABLE) != 0) {
            uint16_t edq[4];
            editd_.fill(bit_idx, c0_, edq);
            for (int i = 0; i < 4; ++i) {
                in_[LANE_MB_ED0 + i] = (edq[i] == 2048) ? 0 : G_TAB.stretch12[edq[i]];
            }
        }

        // Text-structure lanes are valuable on plaintext but are pure noise once
        // the validated binary residual domain is active.  Gate them for exactly
        // those bytes; the decision is byte-invariant and identical in decode.
        if (u16_.awake()) {
            for (int i = 32; i < 40; ++i) in_[i] = 0;
        }

        if constexpr (ACTIVE_MODELS >= W4_END) {
            if (u16_.awake() || zip_.awake()) {
                for (int i = CROWN_DOMAIN_END; i < W4_END; ++i) in_[i] = 0;
            } else {
                w4_.fill_inputs(bit_idx, nib_ctx, c0_, in_ + CROWN_DOMAIN_END, G_TAB.stretch12);
            }
        }

        if constexpr (ACTIVE_MODELS >= U16_DOMAIN_END) {
            if (u16_.awake()) {
                uint8_t partial = (uint8_t)(c0_ - (1 << bit_idx));
                auto up = u16_.input_pairs(bit_idx, partial, G_TAB.stretch12);
                in_[U16_DOMAIN_BASE + 0] = up[0].first;
                in_[U16_DOMAIN_BASE + 1] = up[1].first;
                in_[U16_DOMAIN_BASE + 2] = up[2].first;
                in_[U16_DOMAIN_BASE + 3] = up[3].first;
                auto rp = u16_.raster_input_pairs(bit_idx, partial, G_TAB.stretch12);
                in_[U16_DOMAIN_BASE + 4] = rp[0].first;
                in_[U16_DOMAIN_BASE + 5] = rp[1].first;
                in_[U16_DOMAIN_BASE + 6] = rp[2].first;
                in_[U16_DOMAIN_BASE + 7] = rp[3].first;
                if (!zip_.awake()) {
                    auto ap = u16_.asr_input_pairs(bit_idx, partial, G_TAB.stretch12);
                    for (int i = 0; i < 8; ++i) in_[U16_DOMAIN_END + i] = ap[i].first;
                }
            } else {
                for (int i = U16_DOMAIN_BASE; i < U16_DOMAIN_END; ++i) in_[i] = 0;
            }
        }
        if constexpr (ACTIVE_MODELS >= ZIP_DOMAIN_END) {
            if (!zip_.awake() && !u16_.awake()) {
                for (int i = U16_DOMAIN_END; i < ZIP_DOMAIN_END; ++i) in_[i] = 0;
            }
            if (zip_.awake()) {
            uint8_t partial = (uint8_t)(c0_ - (1 << bit_idx));
            uint8_t bitctx = (uint8_t)c0_;
            auto zscale = [](int16_t v) noexcept {
                if constexpr (FUS_ZIP_INPUT_SCALE == 256) return v;
                else return (int16_t)std::clamp((int)v * FUS_ZIP_INPUT_SCALE / 256, -32768, 32767);
            };
            uint16_t q = 0;
            bool live = zip_.sig_input(bitctx, q);
            in_[U16_DOMAIN_END + 0] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.meta_input(bitctx, q);
            in_[U16_DOMAIN_END + 1] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.size_input(bitctx, q);
            in_[U16_DOMAIN_END + 2] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.len_input(bitctx, q);
            in_[U16_DOMAIN_END + 3] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.name_input(bitctx, q);
            in_[U16_DOMAIN_END + 4] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.vert_input(bit_idx, partial, bitctx, q);
            in_[U16_DOMAIN_END + 5] = live ? zscale(G_TAB.stretch12[q]) : 0;
            in_[U16_DOMAIN_END + 6] = zscale(zip_.vert_direct_input(bit_idx, partial, G_TAB.stretch12));
            live = zip_.extra_payload_input(bitctx, q);
            in_[U16_DOMAIN_END + 7] = live ? zscale(G_TAB.stretch12[q]) : 0;
            }
        }

        if constexpr (ACTIVE_MODELS >= DYNAMIC_DOMAIN_END) {
            if (domain_.needs_inputs()) {
                uint8_t dom_partial = (uint8_t)(c0_ - (1 << bit_idx));
                domain_.fill_inputs(bit_idx, dom_partial, (uint8_t)c0_, in_);
            }
        }

        if constexpr (ACTIVE_MODELS >= NEURAL_DOMAIN_END) {
            for (int i = NEURAL_DOMAIN_BASE; i < NEURAL_DOMAIN_END; ++i) in_[i] = 0;
            int16_t ncache3 = 0, nattn = 0;
            int16_t auxcore = 0, auxcache2 = 0, auxcache = 0, auxcache3 = 0, auxattn = 0;
            if (neural_.enabled()) {
                neural_.predict_bit(bit_idx, c0_ & 15,
                                    in_[NEURAL_DOMAIN_BASE + 0], in_[NEURAL_DOMAIN_BASE + 1],
                                    in_[NEURAL_DOMAIN_BASE + 5], ncache3, nattn,
                                    auxcore, auxcache2, auxcache, auxcache3, auxattn);
            }
            const int ml_gate = match_.length();
            if constexpr (PIPR_CACHE3_GATE == 0) in_[NEURAL_DOMAIN_BASE + 8] = ncache3;
            else if constexpr (PIPR_CACHE3_GATE == 1) in_[NEURAL_DOMAIN_BASE + 8] = (ml_gate == 0) ? ncache3 : 0;
            else if constexpr (PIPR_CACHE3_GATE == 2) in_[NEURAL_DOMAIN_BASE + 8] = (ml_gate != 0) ? ncache3 : 0;
            else if constexpr (PIPR_CACHE3_GATE == 3) in_[NEURAL_DOMAIN_BASE + 8] = (bit_idx < 4) ? ncache3 : 0;
            else in_[NEURAL_DOMAIN_BASE + 8] = (bit_idx >= 4) ? ncache3 : 0;
            if constexpr (PIPR_ATTN_GATE == 0) in_[NEURAL_DOMAIN_BASE + 9] = nattn;
            else if constexpr (PIPR_ATTN_GATE == 1) in_[NEURAL_DOMAIN_BASE + 9] = (ml_gate == 0) ? nattn : 0;
            else if constexpr (PIPR_ATTN_GATE == 2) in_[NEURAL_DOMAIN_BASE + 9] = (ml_gate != 0) ? nattn : 0;
            else if constexpr (PIPR_ATTN_GATE == 3) in_[NEURAL_DOMAIN_BASE + 9] = (bit_idx < 4) ? nattn : 0;
            else in_[NEURAL_DOMAIN_BASE + 9] = (bit_idx >= 4) ? nattn : 0;
            in_[NEURAL_DOMAIN_BASE + 10] = auxcore;
            in_[NEURAL_DOMAIN_BASE + 11] = auxcache2;
            in_[NEURAL_DOMAIN_BASE + 12] = auxcache;
            in_[NEURAL_DOMAIN_BASE + 13] = auxcache3;
            in_[NEURAL_DOMAIN_BASE + 14] = auxattn;
            in_[NEURAL_DOMAIN_BASE + 15] = neural_ensemble_lane(bit_idx, ml_gate);
        }

        int ml = match_.length();
        if constexpr (ACTIVE_MODELS >= NEURAL_DOMAIN_END) {
            if (neural_.enabled()) {
                if constexpr (PIPR_NEURAL_MATCH_COPY) {
                    in_[NEURAL_DOMAIN_BASE + 2] = (ml == 0) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                    in_[NEURAL_DOMAIN_BASE + 3] = (ml > 0 && ml < 6) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                    in_[NEURAL_DOMAIN_BASE + 4] = (ml >= 6) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                }
                if constexpr (PIPR_NEURAL_BIT_COPY) {
                    in_[NEURAL_DOMAIN_BASE + 6] = (bit_idx < 4) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                    in_[NEURAL_DOMAIN_BASE + 7] = (bit_idx >= 4) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                }
            }
        }
        int mb = dict_
            ? ((ml == 0) ? 0 : (ml < 4 ? 1 : (ml < 7 ? 2 : (ml < 12 ? 3 : (ml < 20 ? 4 : (ml < 40 ? 5 : (ml < 80 ? 6 : 7)))))))
            : ((ml == 0) ? 0 : (ml < 6 ? 1 : (ml < 10 ? 2 : (ml < 16 ? 3 : (ml < 32 ? 4 : (ml < 64 ? 5 : (ml < 128 ? 6 : 7)))))));

#if FUS_USE_SSE_CASCADE
        sse_.prefetch_rows(c0_, sse_prev1_hi_, sse_hash2_, sse_hash3_,
                           sse_key4_eff(), sse_bankbit_, mb);
#endif
        in_nonzero_mask_ = 0xffffffffu;
        int mix0_bank = c1_bank;
        if (u16_.awake()) {
            int role = u16_.role_state();
            mix0_bank = ((u16_.activity_bin() & 7) << 4) | ((role == 2 ? 1 : 0) << 3) | (c1_ & 7);
        }
        int d0 = mix0_.predict<ACTIVE_MODELS>((mix0_bank << 3) | bit_idx, in_);
        int m1_hi = (bits_ & 8) ? ((is_b2_ << 3) | mb) : mb;
        if (u16_.awake()) m1_hi = u16_.activity_bin() & 7;
        int d1 = mix1_.predict<ACTIVE_MODELS>((m1_hi << 8) | c0_, in_);
        int col_b = dict_ ? ((tcol_ < 64) ? tcol_ : 63) : ((col_ < 64) ? col_ : 63);
        int mix2_cx = ((((FUS_CONF_MODE & 8) ? conf_bin_ * 64 : 0) + col_b) << 4) | c1_class_;
        int d2 = mix2_.predict<ACTIVE_MODELS>(mix2_cx, in_);
        int d3 = 0, d4 = 0, d5 = 0;
#if FUS_USE_EXTRA_MIXERS
        d3 = mix3_.predict<ACTIVE_MODELS>((c1_class_ << 7) | (c2_class_ << 3) | bit_idx, in_);
        // Token/match regime signature: unlike CMTurbo's raw-byte hit mask, this
        // uses the transform-specific byte role state that actually exists here.
        const int mreg4 = (mstate_ == 0) ? 0 : ((mstate_ == 1 || mstate_ == 2) ? 1 : (mstate_ == 3 ? 2 : 3));
        int h4 = (mreg4 << 3) | (is_b2_ ? 4 : 0) | (after_tok2_ ? 2 : 0) |
                 ((tok_state_ != 0) ? 1 : 0);
        d4 = mix4_.predict<ACTIVE_MODELS>((h4 << 7) | (c1_class_ << 3) | bit_idx, in_);
        int wbin = (wlen_ == 0) ? 0 : (wlen_ < 3 ? 1 : (wlen_ < 5 ? 2 :
                   (wlen_ < 8 ? 3 : (wlen_ < 12 ? 4 : (wlen_ < 16 ? 5 :
                   (wlen_ < 24 ? 6 : 7))))));
        d5 = mix5_.predict<ACTIVE_MODELS>(((((FUS_CONF_MODE & 2) ? conf_bin_ * 8 : 0) + wbin) << 7) | (c1_class_ << 3) | bit_idx, in_);
#endif

#if FUS_PCMIX
        const int16_t pd[6] = {
            (int16_t)d0, (int16_t)d1, (int16_t)d2,
            (int16_t)d3, (int16_t)d4, (int16_t)d5
        };
        int d_mix = pc_.predict(bit_idx, pd, mb, c1_class_, mstate_);
        uint16_t p_mix = G_TAB.squash(d_mix);
#elif FUS_USE_METAMIX
        alignas(16) int16_t mv[8] = {
            (int16_t)d0, (int16_t)d1, (int16_t)d2, (int16_t)d3,
            (int16_t)d4, (int16_t)d5, in_[14], 256
        };
        int meta_cx = (((mb << 1) | is_b2_) << 5) | ((c1_class_ & 3) << 3) | bit_idx;
        int d_mix = meta_.predict(meta_cx, mv);
        uint16_t p_mix = meta_.last_p16();
#else
#if FUS_USE_EXTRA_MIXERS
        int d_mix = (d0 * FUS_FIXED_W0 + d1 * FUS_FIXED_W1 + d2 * FUS_FIXED_W2 +
                     d3 * FUS_FIXED_W3 + d4 * FUS_FIXED_W4 + d5 * FUS_FIXED_W5) >> 3;
#else
        int d_mix = (d0 * 2 + d1 * 2 + d2) / 5;
#endif
        uint16_t p_mix = G_TAB.squash(d_mix);
#endif

        const int surp_bin = surprise_bin(surp_ema_q8_);
        uint16_t p_a0 = apm0_.p(d_mix, (c1_bank << 4) | (nib_ctx & 15));
        int d_a0 = G_TAB.stretch_p16(p_a0);
        int a1_cx = (bits_ & 8) ? ((c0_ << 4) | (is_b2_ << 3) | mb) : ((c0_ << 3) | mb);
#if FUS_USE_APM3
        int d_1 = (d_mix * 3 + d_a0) >> 2;
        uint16_t p_a1 = apm1_.p(d_1, a1_cx);
        int d_a1 = G_TAB.stretch_p16(p_a1);
        int d_2 = (d_1 + d_a1) >> 1;
        int apm2_cx = (c1_class_ << 7) | (c2_class_ << 3) | bit_idx;
        uint16_t p_a2 = apm2_.p(d_2, apm2_cx);
        uint32_t p_legacy = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 3u +
                             (uint32_t)p_a1 * 6u + (uint32_t)p_a2 * 5u) >> 4;
        uint32_t p_final = p_legacy;
#if FUS_USE_SSE_CASCADE
#if FUS_SSE_MODE == 2 || FUS_SSE_MODE == 3 || FUS_SSE_MODE == 5 || FUS_SSE_MODE == 6
        uint32_t sse_src16 = p_mix;
#else
        uint32_t sse_src16 = p_legacy;
#endif
        int sse_q12 = sse_.predict(sse_pin_from_p16(sse_src16), c0_, sse_prev1_hi_,
                                   sse_hash2_, sse_hash3_, sse_key4_eff(), sse_bankbit_, mb);
        uint32_t p_sse16 = sse_q12_to_p16(sse_q12);
#if FUS_FINALMIX
#if (FUS_CONF_MODE & 32)
        const int pp_cx = (((int)c1_ << 8) | c0_) & 0xffff;
        const uint16_t p_pp = apm_pp_.p(G_TAB.stretch12[ppmd_p_cur_], pp_cx);
        const uint16_t fp[6] = {p_mix, p_a0, p_a1, p_a2, (uint16_t)p_sse16, p_pp};
#else
        const uint16_t fp[5] = {p_mix, p_a0, p_a1, p_a2, (uint16_t)p_sse16};
#endif
        p_final = finalmix_.predict(((FUS_CONF_MODE & 64) ? c0_ : bit_idx), surp_bin, mstate_, conf_bin_, fp);
#else
#if FUS_SSE_MODE == 5 || FUS_SSE_MODE == 6
        constexpr uint32_t blend_den = 1u << FUS_SSE_BLEND_SHIFT;
        constexpr uint32_t blend_half = blend_den >> 1;
        static_assert(FUS_SSE_BLEND_SHIFT >= 4 && FUS_SSE_BLEND_SHIFT <= 6);
        static_assert(FUS_SSE_BLEND_W >= 1 && FUS_SSE_BLEND_W < (1 << FUS_SSE_BLEND_SHIFT));
        static_assert(FUS_SSE_BLEND_W_RAW >= 1 && FUS_SSE_BLEND_W_RAW < (1 << FUS_SSE_BLEND_SHIFT));
        static_assert(FUS_SSE_BLEND_W_DOMAIN >= 1 && FUS_SSE_BLEND_W_DOMAIN < (1 << FUS_SSE_BLEND_SHIFT));
        static_assert(FUS_SSE_BLEND_W_ZIP >= 0 && FUS_SSE_BLEND_W_ZIP < (1 << FUS_SSE_BLEND_SHIFT));
        uint32_t blend_w = (uint32_t)(u16_.awake() ? FUS_SSE_BLEND_W_DOMAIN
                                                   : (zip_.awake() ? FUS_SSE_BLEND_W_ZIP
                                                                   : (dict_ ? FUS_SSE_BLEND_W : FUS_SSE_BLEND_W_RAW)));
        if (FUS_SSE_MODE == 5 || dict_) {
            int d_legacy = G_TAB.stretch_p16((uint16_t)p_legacy);
            int d_sse = G_TAB.stretch_p16((uint16_t)p_sse16);
            int d_blend = (d_legacy * ((int)blend_den - (int)blend_w) + d_sse * (int)blend_w + (int)blend_half) >> FUS_SSE_BLEND_SHIFT;
            p_final = G_TAB.squash(d_blend);
        } else {
            p_final = (p_legacy * (blend_den - blend_w) + p_sse16 * blend_w + blend_half) >> FUS_SSE_BLEND_SHIFT;
        }
#else
        p_final = p_sse16;
#endif
#endif
#endif
#else
        uint16_t p_a1 = apm1_.p((d_mix + d_a0) >> 1, a1_cx);
        uint32_t p_final = ((uint32_t)p_mix + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 3u) / 6u;
#endif

        // Exact B2 upper-bound clamping on last prefix block!
        if (b2_max_ < 255) {
            int rem_bits = 7 - bit_idx;
            int prefix_val = (c0_ - (1 << bit_idx)) << (rem_bits + 1);
            int min_if_1 = prefix_val | (1 << rem_bits);
            if (min_if_1 > b2_max_) { last_p_final_ = 1; return 1; }
        }

        last_p_final_ = (uint16_t)std::clamp<uint32_t>(p_final, 1, 65535);
        return last_p_final_;
    }

    // Plaintext-hinted exact encoder path.  Probabilities are formed from the
    // same immutable per-bit snapshot as predict_bit_impl(); independent expert
    // updates are fused only after their pre-update contribution is read.
    template <int ACTIVE_MODELS>
    inline uint16_t predict_update_bit_encode(int bit_idx, int bit) noexcept {
#if FUS_USE_SSE_CASCADE && (FUS_SSE_PREFETCH & 2)
        if (bit_idx < 7) {
            sse_.prefetch_rows((c0_ << 1) | bit, sse_prev1_hi_, sse_hash2_, sse_hash3_,
                               sse_key4_eff(), sse_bankbit_, 0);
        }
#endif
        int nib_ctx;
        if (bit_idx == 0) {
            o2_.set_nibble_context(bh_[0]);
            o3_.set_nibble_context(bh_[1]);
            o4_.set_nibble_context(bh_[2]);
            o6_.set_nibble_context(bh_[3]);
            o8_.set_nibble_context(bh_[4]);
            o12_.set_nibble_context(bh_[5]);
            word0_.set_nibble_context(bh_[6]);
            word1_.set_nibble_context(bh_[7]);
            word2_.set_nibble_context(bh_[8]);
            sp13_.set_nibble_context(bh_[9]);
            sp24_.set_nibble_context(bh_[10]);
            rec0_.set_nibble_context(bh_[11]);
            if (mbsub_act_) mbsub_.set_nibble_context(mbsub_key_);
            if (mbalt_act_) mbalt_.set_nibble_context(mbalt_key_);
            if (mblex_act_) mblex_.set_nibble_context(mblex_key_);
            if (mbtok_act_) mbtok_.set_nibble_context(mbtok_key_);
            if (syn_act_) synskel_.set_nibble_context(xk_syn_);
            if (syn2_act_) synskel2_.set_nibble_context(xk_syn2_);
            if (balance_act_) balance_.set_nibble_context(xk_balance_);
            if (balance2_act_) balance2_.set_nibble_context(xk_balance2_);
            nib_ctx = 1;
        } else if (bit_idx == 4) {
            uint64_t hn = (uint64_t)c0_ * 0x9e3779b97f4a7c15ULL;
            o2_.prefetch(bh_[0] ^ hn);
            o3_.prefetch(bh_[1] ^ hn);
            o4_.prefetch(bh_[2] ^ hn);
            o6_.prefetch(bh_[3] ^ hn);
            o8_.prefetch(bh_[4] ^ hn);
            o12_.prefetch(bh_[5] ^ hn);
            word0_.prefetch(bh_[6] ^ hn);
            word1_.prefetch(bh_[7] ^ hn);
            word2_.prefetch(bh_[8] ^ hn);
            sp13_.prefetch(bh_[9] ^ hn);
            sp24_.prefetch(bh_[10] ^ hn);
            rec0_.prefetch(bh_[11] ^ hn);

            o2_.set_nibble_context(bh_[0] ^ hn);
            o3_.set_nibble_context(bh_[1] ^ hn);
            o4_.set_nibble_context(bh_[2] ^ hn);
            o6_.set_nibble_context(bh_[3] ^ hn);
            o8_.set_nibble_context(bh_[4] ^ hn);
            o12_.set_nibble_context(bh_[5] ^ hn);
            word0_.set_nibble_context(bh_[6] ^ hn);
            word1_.set_nibble_context(bh_[7] ^ hn);
            word2_.set_nibble_context(bh_[8] ^ hn);
            sp13_.set_nibble_context(bh_[9] ^ hn);
            sp24_.set_nibble_context(bh_[10] ^ hn);
            rec0_.set_nibble_context(bh_[11] ^ hn);
            if (mbsub_act_) mbsub_.set_nibble_context(mbsub_key_ ^ hn);
            if (mbalt_act_) mbalt_.set_nibble_context(mbalt_key_ ^ hn);
            if (mblex_act_) mblex_.set_nibble_context(mblex_key_ ^ hn);
            if (mbtok_act_) mbtok_.set_nibble_context(mbtok_key_ ^ hn);
            if (syn_act_) synskel_.set_nibble_context(xk_syn_ ^ hn);
            if (syn2_act_) synskel2_.set_nibble_context(xk_syn2_ ^ hn);
            if (balance_act_) balance_.set_nibble_context(xk_balance_ ^ hn);
            if (balance2_act_) balance2_.set_nibble_context(xk_balance2_ ^ hn);
            nib_ctx = 1;
        } else {
            nib_ctx = (bit_idx < 4) ? c0_ : (c0_ - ((c0_ >> (bit_idx - 4)) << (bit_idx - 4)) + (1 << (bit_idx - 4)));
        }

        [[maybe_unused]] uint32_t icm_h = hash32((uint32_t)c0_ | ((uint32_t)c1_ << 8) | ((uint32_t)c2_ << 16));
        const int sm_cond = c1_class_;
        int o0_cx = (bits_ & 2) ? ((is_b2_ << 8) | c0_) : c0_;
        int c1_bank = (bits_ & 4) ? ((after_tok2_ << 8) | c1_ctx_) : (int)c1_ctx_;

        in_[0]  = G_TAB.stretch12[o0_.p12_update(o0_cx, bit)];
        in_[1]  = G_TAB.stretch12[o1_.p12_update((c1_bank << 8) | c0_, bit)];
        in_[2]  = G_TAB.stretch12[o2_.predict_update(nib_ctx, bit, sm_cond)];
#if FUS_REP3
        in_[3]  = G_TAB.stretch12[dd0_.p12((uint32_t)(hash64(dh_[0] ^ (uint64_t)c0_) & dmask_))];
#elif FUS_USE_MSLOW
        in_[3]  = G_TAB.stretch12[o0s_.p12_update(o0_cx, bit)];
#else
        in_[3]  = G_TAB.stretch12[o3_.predict_update(nib_ctx, bit, sm_cond)];
#endif
        in_[4]  = G_TAB.stretch12[o4_.predict_update(nib_ctx, bit, sm_cond)];
#if FUS_REP5
        in_[5]  = G_TAB.stretch12[dd1_.p12((uint32_t)(hash64(dh_[1] ^ (uint64_t)c0_) & dmask_))];
#else
        in_[5]  = G_TAB.stretch12[o6_.predict_update(nib_ctx, bit, sm_cond)];
#endif
#if FUS_REP6
        in_[6]  = G_TAB.stretch12[dd2_.p12((uint32_t)(hash64(dh_[2] ^ (uint64_t)c0_) & dmask_))];
#else
        in_[6]  = G_TAB.stretch12[o8_.predict_update(nib_ctx, bit, sm_cond)];
#endif
        in_[7]  = G_TAB.stretch12[o12_.predict_update(nib_ctx, bit, sm_cond)];
        in_[8]  = G_TAB.stretch12[word0_.predict_update(nib_ctx, bit, sm_cond)];
        in_[9]  = G_TAB.stretch12[word1_.predict_update(nib_ctx, bit, sm_cond)];
#if FUS_REP10
        in_[10] = G_TAB.stretch12[dd3_.p12((uint32_t)(hash64(dh_[3] ^ (uint64_t)c0_) & dmask_))];
#elif FUS_USE_MSLOW
        in_[10] = G_TAB.stretch12[o1s_.p12_update((c1_bank << 8) | c0_, bit)];
#else
        in_[10] = G_TAB.stretch12[word2_.predict_update(nib_ctx, bit, sm_cond)];
#endif
        in_[11] = G_TAB.stretch12[sp13_.predict_update(nib_ctx, bit, sm_cond)];
        in_[12] = G_TAB.stretch12[sp24_.predict_update(nib_ctx, bit, sm_cond)];
        in_[13] = G_TAB.stretch12[rec0_.predict_update(nib_ctx, bit, sm_cond)];
        int ml_pre = match_.length();
        {
            const int exact_q = match_.predict_update(bit, bit_idx, c0_);
            int sparse_q = 2048;
#if FUS_USE_SPARSE_MATCH
            sparse_q = sparse_.predict_update(bit_idx, c0_, bit);
#endif
            int combined_q = exact_q;
            int direct_d = 0;
            bool use_direct_d = false;
#if FUS_USE_SPARSE_MATCH
            if (sparse_q != 2048) {
                if (ml_pre == 0) {
                    combined_q = sparse_q;
                } else {
                    direct_d = std::clamp((int)G_TAB.stretch12[exact_q] + (int)G_TAB.stretch12[sparse_q], -2048, 2047);
                    use_direct_d = true;
                }
            }
#endif
            in_[14] = use_direct_d ? (int16_t)direct_d : G_TAB.stretch12[combined_q];
        }
        if (ml_pre > 0 && match_.length() == 0) {
            match_broke_this_byte_ = true;
            mstate_ = 3;
        }
#if FUS_USE_O2D
        uint32_t o2k = (uint32_t)c0_ | ((uint32_t)c1_ctx_ << 8) | ((uint32_t)c2_ << 16) |
                       ((uint32_t)is_b2_ << 24) | ((uint32_t)after_tok2_ << 25);
        in_[15] = G_TAB.stretch12[o2d_.p12(hash32(o2k) & o2d_mask_)];
#elif FUS_REP15
        in_[15] = G_TAB.stretch12[dd2_.p12((uint32_t)(hash64(dh_[2] ^ ((uint64_t)c0_ << 8)) & dmask_))];
#elif FUS_USE_MSLOW
        in_[15] = G_TAB.stretch12[o1t_.p12_update((c1_bank << 8) | c0_, bit)];
#else
        in_[15] = G_TAB.stretch12[icm_.predict(icm_h)];
#endif
#if FUS_USE_TOP3
        top_.predict_all(in_ + 16);
        for (int i = 0; i < 16; ++i) {
            if ((FUS_TOP3_LANES & (1u << i)) == 0) in_[16 + i] = 0;
        }
        top_.update_bit(bit);
        if (bit_idx == 1 || bit_idx == 3 || bit_idx == 5) top_.decay_esc();
#else
        for (int i = 16; i < NUM_MODELS; ++i) in_[i] = 0;
#endif

        for (int i = 0; i < 16; ++i) {
            if ((FUS_INPUT_MASK & (1u << i)) == 0) in_[i] = 0;
        }

#if FUS_PPMD_ENABLE
        static_assert(FUS_PPMD_REPLACE >= 16 && FUS_PPMD_REPLACE < 32);
        const int ppmd_p = ppmd_skip_ ? 2048 : ppmd_.bit_p12(bit_idx, c0_);
        ppmd_p_cur_ = ppmd_p;
        in_[FUS_PPMD_REPLACE] = G_TAB.stretch12[ppmd_p];
#if FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT
        const int ppmd_f0 = ppmd_skip_ ? 2048 : (FUS_TRIE_FAST_MAIN_HIGH ? ppmd_fast_.bit_p12_hi(bit_idx, c0_) : ppmd_fast_.bit_p12(bit_idx, c0_));
        const int ppmd_f = std::clamp(2048 + (int)(((int64_t)(ppmd_f0 - 2048) * FUS_PPMD_FAST_OUT_SCALE) / 256), 1, 4095);
        in_[FUS_PPMD_SECOND_REPLACE] = G_TAB.stretch12[ppmd_f];
#if FUS_TRIE_ORIG_FAST
        const int ppmd_hi0 = ppmd_skip_ ? 2048 : ppmd_fast_.bit_p12_hi(bit_idx, c0_);
        in_[FUS_PPMD_REPLACE] = G_TAB.stretch12[ppmd_f];
        in_[FUS_PPMD_SECOND_REPLACE] = G_TAB.stretch12[ppmd_hi0];
#endif
#elif FUS_TRIE_ENABLE && FUS_TRIE_DUAL
        const int ppmd_h = ppmd_skip_ ? 2048 : ppmd_.bit_p12_high(bit_idx, c0_);
        in_[FUS_PPMD_SECOND_REPLACE] = G_TAB.stretch12[ppmd_h];
#elif FUS_PPMD_SECOND
        const int ppmd_hi_p = ppmd_skip_ ? 2048 : ppmd_.bit_p12_hi(bit_idx, c0_);
        in_[FUS_PPMD_SECOND_REPLACE] = G_TAB.stretch12[ppmd_hi_p];
#endif
#endif

#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.predict_all(in_ + 32);
        topx_.update_bit(bit);
        if (bit_idx == 1 || bit_idx == 3 || bit_idx == 5) topx_.decay_esc();
#else
        in_[32] = in_[33] = in_[34] = in_[35] = 0;
#endif
#if FUS_TL_SYNSKEL
        if (syn2_act_) {
            int q = synskel2_.predict_update(nib_ctx, bit, sm_cond);
            in_[35] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        } else {
            in_[35] = 0;
        }
#else
        in_[35] = 0;
#endif
        in_[36] = 0;
        in_[37] = 0;
        in_[38] = 0;
        in_[39] = 0;
#if FUS_TL_SYNSKEL
        if (syn_act_) {
            int q = synskel_.predict_update(nib_ctx, bit, sm_cond);
            in_[36] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif
#if FUS_TL_BALANCE
        if (balance_act_) {
            int q = balance_.predict_update(nib_ctx, bit, sm_cond);
            in_[37] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif
#if FUS_TL_BALANCE
        if (balance2_act_) {
            int q = balance2_.predict_update(nib_ctx, bit, sm_cond);
            in_[38] = (q == 2048) ? 0 : G_TAB.stretch12[q];
        }
#endif
#if FUS_TL_DMC
        {
            uint16_t q = dmc_.input_q12();
            in_[39] = (q == 2048) ? 0 : G_TAB.stretch12[q];
            dmc_.update_bit(bit);
        }
#endif

        in_[LANE_DBLIND_A] = 0;
        in_[LANE_DBLIND_B] = 0;
        in_[LANE_DBLIND_C] = 0;
        in_[LANE_WORDIND_CUR] = 0;
        in_[LANE_WORDIND_PREV] = 0;
        in_[LANE_WORDIND_BIGRAM] = 0;
        in_[46] = 0;
        in_[47] = 0;
#if (FUS_CONF_MODE & 16) && FUS_TRIE_ENABLE
        if (conf_q12_ >= FUS_CONF_TOP_MIN) {
            const int sh = 7 - bit_idx;
            if (((conf_sym_ | 0x100) >> (sh + 1)) == c0_) {
                const int st = G_TAB.stretch12[std::clamp(conf_q12_, 1, 4095)];
                in_[47] = (int16_t)((((conf_sym_ >> sh) & 1) ? st : -st));
            }
        }
#endif
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT && FUS_TRIE_ORIG_FAST
        in_[46] = G_TAB.stretch12[ppmd_p];
#endif
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT && FUS_TRIE_FAST_HI_LANE
        const int ppmd_fast_hi = ppmd_skip_ ? 2048 : ppmd_fast_.bit_p12_hi(bit_idx, c0_);
        in_[FUS_TRIE_FAST_HI_LANE] = G_TAB.stretch12[ppmd_fast_hi];
#endif
#if FUS_PPMD_ENABLE && FUS_TRIE_ENABLE && FUS_TRIE_HIGH_LANE
        const int ppmd_trie_hi = ppmd_skip_ ? 2048 : ppmd_.bit_p12_high(bit_idx, c0_);
        in_[FUS_TRIE_HIGH_LANE] = G_TAB.stretch12[ppmd_trie_hi];
#endif
        const uint8_t crown_bitctx8 = (uint8_t)c0_;
        if (uint16_t q = dblind_a_.input(crown_bitctx8, 0x1D1BEC71000ULL)) {
            if (crown_evidence_active()) in_[LANE_DBLIND_A] = G_TAB.stretch12[q];
        }
        if (uint16_t q = dblind_b_.input(crown_bitctx8, 0x1D1BEC72000ULL)) {
            if (crown_evidence_active()) in_[LANE_DBLIND_B] = G_TAB.stretch12[q];
        }
        if (uint16_t q = dblind_c_.input(crown_bitctx8, 0x1D1BEC73000ULL)) {
            if (crown_evidence_active()) in_[LANE_DBLIND_C] = G_TAB.stretch12[q];
        }
        if (uint16_t q = wordind_cur_.input(crown_bitctx8)) {
            if (crown_evidence_active()) in_[LANE_WORDIND_CUR] = G_TAB.stretch12[q];
        }
        if (uint16_t q = wordind_prev_.input(crown_bitctx8)) {
            if (crown_evidence_active()) in_[LANE_WORDIND_PREV] = G_TAB.stretch12[q];
        }
        if (uint16_t q = wordind_bigram_.input(crown_bitctx8)) {
            if (crown_evidence_active()) in_[LANE_WORDIND_BIGRAM] = G_TAB.stretch12[q];
        }
        if (crown_evidence_active()) {
            dblind_a_.update_bit(bit);
            dblind_b_.update_bit(bit);
            dblind_c_.update_bit(bit);
            wordind_cur_.update_bit(bit);
            wordind_prev_.update_bit(bit);
            wordind_bigram_.update_bit(bit);
        }

        in_[LANE_MB_SUB] = 0;
        in_[LANE_MB_ALT] = 0;
        if constexpr ((FUS_MBSUB_ENABLE) != 0) {
            if (mbsub_act_) {
                const int q = mbsub_.predict_update(nib_ctx, bit, sm_cond);
                in_[LANE_MB_SUB] = (q == 2048) ? 0 : G_TAB.stretch12[q];
            }
        }
        if constexpr ((FUS_MBALT_ENABLE) != 0) {
            if (mbalt_act_) {
                const int q = mbalt_.predict_update(nib_ctx, bit, sm_cond);
                in_[LANE_MB_ALT] = (q == 2048) ? 0 : G_TAB.stretch12[q];
            }
        }
        in_[LANE_MB_LEX] = 0;
        if constexpr ((FUS_MBSUB_ENABLE) != 0) {
            if (mblex_act_) {
                const int q = mblex_.predict_update(nib_ctx, bit, sm_cond);
                in_[LANE_MB_LEX] = (q == 2048) ? 0 : G_TAB.stretch12[q];
            }
        }
        in_[LANE_MB_TOK] = 0;
        if constexpr ((FUS_MBSUB_ENABLE) != 0) {
            if (mbtok_act_) {
                const int q = mbtok_.predict_update(nib_ctx, bit, sm_cond);
                in_[LANE_MB_TOK] = (q == 2048) ? 0 : G_TAB.stretch12[q];
            }
        }
        for (int i = 0; i < 4; ++i) in_[LANE_MB_ED0 + i] = 0;
        if constexpr ((FUS_MBEDIT_ENABLE) != 0) {
            uint16_t edq[4];
            editd_.fill(bit_idx, c0_, edq);
            for (int i = 0; i < 4; ++i) {
                in_[LANE_MB_ED0 + i] = (edq[i] == 2048) ? 0 : G_TAB.stretch12[edq[i]];
            }
            editd_.update(bit);
        }

        // Text-structure lanes are valuable on plaintext but are pure noise once
        // the validated binary residual domain is active.  Gate them for exactly
        // those bytes; the decision is byte-invariant and identical in decode.
        if (u16_.awake()) {
            for (int i = 32; i < 40; ++i) in_[i] = 0;
        }

        if constexpr (ACTIVE_MODELS >= W4_END) {
            if (u16_.awake() || zip_.awake()) {
                for (int i = CROWN_DOMAIN_END; i < W4_END; ++i) in_[i] = 0;
            } else {
                w4_.fill_inputs(bit_idx, nib_ctx, c0_, in_ + CROWN_DOMAIN_END, G_TAB.stretch12);
            }
        }

        if constexpr (ACTIVE_MODELS >= U16_DOMAIN_END) {
            if (u16_.awake()) {
                uint8_t partial = (uint8_t)(c0_ - (1 << bit_idx));
                auto up = u16_.input_pairs(bit_idx, partial, G_TAB.stretch12);
                in_[U16_DOMAIN_BASE + 0] = up[0].first;
                in_[U16_DOMAIN_BASE + 1] = up[1].first;
                in_[U16_DOMAIN_BASE + 2] = up[2].first;
                in_[U16_DOMAIN_BASE + 3] = up[3].first;
                auto rp = u16_.raster_input_pairs(bit_idx, partial, G_TAB.stretch12);
                in_[U16_DOMAIN_BASE + 4] = rp[0].first;
                in_[U16_DOMAIN_BASE + 5] = rp[1].first;
                in_[U16_DOMAIN_BASE + 6] = rp[2].first;
                in_[U16_DOMAIN_BASE + 7] = rp[3].first;
                if (!zip_.awake()) {
                    auto ap = u16_.asr_input_pairs(bit_idx, partial, G_TAB.stretch12);
                    for (int i = 0; i < 8; ++i) in_[U16_DOMAIN_END + i] = ap[i].first;
                }
            } else {
                for (int i = U16_DOMAIN_BASE; i < U16_DOMAIN_END; ++i) in_[i] = 0;
            }
        }
        if constexpr (ACTIVE_MODELS >= ZIP_DOMAIN_END) {
            if (!zip_.awake() && !u16_.awake()) {
                for (int i = U16_DOMAIN_END; i < ZIP_DOMAIN_END; ++i) in_[i] = 0;
            }
            if (zip_.awake()) {
            uint8_t partial = (uint8_t)(c0_ - (1 << bit_idx));
            uint8_t bitctx = (uint8_t)c0_;
            auto zscale = [](int16_t v) noexcept {
                if constexpr (FUS_ZIP_INPUT_SCALE == 256) return v;
                else return (int16_t)std::clamp((int)v * FUS_ZIP_INPUT_SCALE / 256, -32768, 32767);
            };
            uint16_t q = 0;
            bool live = zip_.sig_input(bitctx, q);
            in_[U16_DOMAIN_END + 0] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.meta_input(bitctx, q);
            in_[U16_DOMAIN_END + 1] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.size_input(bitctx, q);
            in_[U16_DOMAIN_END + 2] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.len_input(bitctx, q);
            in_[U16_DOMAIN_END + 3] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.name_input(bitctx, q);
            in_[U16_DOMAIN_END + 4] = live ? zscale(G_TAB.stretch12[q]) : 0;
            live = zip_.vert_input(bit_idx, partial, bitctx, q);
            in_[U16_DOMAIN_END + 5] = live ? zscale(G_TAB.stretch12[q]) : 0;
            in_[U16_DOMAIN_END + 6] = zscale(zip_.vert_direct_input(bit_idx, partial, G_TAB.stretch12));
            live = zip_.extra_payload_input(bitctx, q);
            in_[U16_DOMAIN_END + 7] = live ? zscale(G_TAB.stretch12[q]) : 0;
            zip_.update_bit((uint8_t)bit);
            }
        }

        if constexpr (ACTIVE_MODELS >= DYNAMIC_DOMAIN_END) {
            if (domain_.needs_inputs()) {
                uint8_t dom_partial = (uint8_t)(c0_ - (1 << bit_idx));
                domain_.fill_inputs(bit_idx, dom_partial, (uint8_t)c0_, in_);
            }
        }

        if constexpr (ACTIVE_MODELS >= NEURAL_DOMAIN_END) {
            for (int i = NEURAL_DOMAIN_BASE; i < NEURAL_DOMAIN_END; ++i) in_[i] = 0;
            int16_t ncache3 = 0, nattn = 0;
            int16_t auxcore = 0, auxcache2 = 0, auxcache = 0, auxcache3 = 0, auxattn = 0;
            if (neural_.enabled()) {
                neural_.predict_bit(bit_idx, c0_ & 15,
                                    in_[NEURAL_DOMAIN_BASE + 0], in_[NEURAL_DOMAIN_BASE + 1],
                                    in_[NEURAL_DOMAIN_BASE + 5], ncache3, nattn,
                                    auxcore, auxcache2, auxcache, auxcache3, auxattn);
            }
            const int ml_gate = ml_pre;
            if constexpr (PIPR_CACHE3_GATE == 0) in_[NEURAL_DOMAIN_BASE + 8] = ncache3;
            else if constexpr (PIPR_CACHE3_GATE == 1) in_[NEURAL_DOMAIN_BASE + 8] = (ml_gate == 0) ? ncache3 : 0;
            else if constexpr (PIPR_CACHE3_GATE == 2) in_[NEURAL_DOMAIN_BASE + 8] = (ml_gate != 0) ? ncache3 : 0;
            else if constexpr (PIPR_CACHE3_GATE == 3) in_[NEURAL_DOMAIN_BASE + 8] = (bit_idx < 4) ? ncache3 : 0;
            else in_[NEURAL_DOMAIN_BASE + 8] = (bit_idx >= 4) ? ncache3 : 0;
            if constexpr (PIPR_ATTN_GATE == 0) in_[NEURAL_DOMAIN_BASE + 9] = nattn;
            else if constexpr (PIPR_ATTN_GATE == 1) in_[NEURAL_DOMAIN_BASE + 9] = (ml_gate == 0) ? nattn : 0;
            else if constexpr (PIPR_ATTN_GATE == 2) in_[NEURAL_DOMAIN_BASE + 9] = (ml_gate != 0) ? nattn : 0;
            else if constexpr (PIPR_ATTN_GATE == 3) in_[NEURAL_DOMAIN_BASE + 9] = (bit_idx < 4) ? nattn : 0;
            else in_[NEURAL_DOMAIN_BASE + 9] = (bit_idx >= 4) ? nattn : 0;
            in_[NEURAL_DOMAIN_BASE + 10] = auxcore;
            in_[NEURAL_DOMAIN_BASE + 11] = auxcache2;
            in_[NEURAL_DOMAIN_BASE + 12] = auxcache;
            in_[NEURAL_DOMAIN_BASE + 13] = auxcache3;
            in_[NEURAL_DOMAIN_BASE + 14] = auxattn;
            in_[NEURAL_DOMAIN_BASE + 15] = neural_ensemble_lane(bit_idx, ml_gate, bit);
        }
        w4_.update_bit(bit);
        domain_.update_bit(bit);

        int ml = ml_pre;
        if constexpr (ACTIVE_MODELS >= NEURAL_DOMAIN_END) {
            if (neural_.enabled()) {
                if constexpr (PIPR_NEURAL_MATCH_COPY) {
                    in_[NEURAL_DOMAIN_BASE + 2] = (ml == 0) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                    in_[NEURAL_DOMAIN_BASE + 3] = (ml > 0 && ml < 6) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                    in_[NEURAL_DOMAIN_BASE + 4] = (ml >= 6) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                }
                if constexpr (PIPR_NEURAL_BIT_COPY) {
                    in_[NEURAL_DOMAIN_BASE + 6] = (bit_idx < 4) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                    in_[NEURAL_DOMAIN_BASE + 7] = (bit_idx >= 4) ? in_[NEURAL_DOMAIN_BASE + 0] : 0;
                }
            }
        }
        int mb = dict_
            ? ((ml == 0) ? 0 : (ml < 4 ? 1 : (ml < 7 ? 2 : (ml < 12 ? 3 : (ml < 20 ? 4 : (ml < 40 ? 5 : (ml < 80 ? 6 : 7)))))))
            : ((ml == 0) ? 0 : (ml < 6 ? 1 : (ml < 10 ? 2 : (ml < 16 ? 3 : (ml < 32 ? 4 : (ml < 64 ? 5 : (ml < 128 ? 6 : 7)))))));

#if FUS_USE_SSE_CASCADE
        sse_.prefetch_rows(c0_, sse_prev1_hi_, sse_hash2_, sse_hash3_,
                           sse_key4_eff(), sse_bankbit_, mb);
#endif
        int mix0_bank = c1_bank;
        if (u16_.awake()) {
            int role = u16_.role_state();
            mix0_bank = ((u16_.activity_bin() & 7) << 4) | ((role == 2 ? 1 : 0) << 3) | (c1_ & 7);
        }
        int d0 = mix0_.predict_update<ACTIVE_MODELS>((mix0_bank << 3) | bit_idx, in_, bit);
        int m1_hi = (bits_ & 8) ? ((is_b2_ << 3) | mb) : mb;
        if (u16_.awake()) m1_hi = u16_.activity_bin() & 7;
        int d1 = mix1_.predict_update<ACTIVE_MODELS>((m1_hi << 8) | c0_, in_, bit);
        int col_b = dict_ ? ((tcol_ < 64) ? tcol_ : 63) : ((col_ < 64) ? col_ : 63);
        int d2 = mix2_.predict_update<ACTIVE_MODELS>(((((FUS_CONF_MODE & 8) ? conf_bin_ * 64 : 0) + col_b) << 4) | c1_class_, in_, bit);
        int d3 = 0, d4 = 0, d5 = 0;
#if FUS_USE_EXTRA_MIXERS
        d3 = mix3_.predict_update<ACTIVE_MODELS>((c1_class_ << 7) | (c2_class_ << 3) | bit_idx, in_, bit);
        // Token/match regime signature: unlike CMTurbo's raw-byte hit mask, this
        // uses the transform-specific byte role state that actually exists here.
        const int mreg4 = (mstate_ == 0) ? 0 : ((mstate_ == 1 || mstate_ == 2) ? 1 : (mstate_ == 3 ? 2 : 3));
        int h4 = (mreg4 << 3) | (is_b2_ ? 4 : 0) | (after_tok2_ ? 2 : 0) |
                 ((tok_state_ != 0) ? 1 : 0);
        d4 = mix4_.predict_update<ACTIVE_MODELS>((h4 << 7) | (c1_class_ << 3) | bit_idx, in_, bit);
        int wbin = (wlen_ == 0) ? 0 : (wlen_ < 3 ? 1 : (wlen_ < 5 ? 2 :
                   (wlen_ < 8 ? 3 : (wlen_ < 12 ? 4 : (wlen_ < 16 ? 5 :
                   (wlen_ < 24 ? 6 : 7))))));
        d5 = mix5_.predict_update<ACTIVE_MODELS>(((((FUS_CONF_MODE & 2) ? conf_bin_ * 8 : 0) + wbin) << 7) | (c1_class_ << 3) | bit_idx, in_, bit);
#endif

#if FUS_PCMIX
        const int16_t pd[6] = {
            (int16_t)d0, (int16_t)d1, (int16_t)d2,
            (int16_t)d3, (int16_t)d4, (int16_t)d5
        };
        int d_mix = pc_.predict(bit_idx, pd, mb, c1_class_, mstate_);
        uint16_t p_mix = G_TAB.squash(d_mix);
#elif FUS_USE_METAMIX
        alignas(16) int16_t mv[8] = {
            (int16_t)d0, (int16_t)d1, (int16_t)d2, (int16_t)d3,
            (int16_t)d4, (int16_t)d5, in_[14], 256
        };
        int meta_cx = (((mb << 1) | is_b2_) << 5) | ((c1_class_ & 3) << 3) | bit_idx;
        int d_mix = meta_.predict(meta_cx, mv);
        meta_.update(bit);
        uint16_t p_mix = meta_.last_p16();
#else
#if FUS_USE_EXTRA_MIXERS
        int d_mix = (d0 * FUS_FIXED_W0 + d1 * FUS_FIXED_W1 + d2 * FUS_FIXED_W2 +
                     d3 * FUS_FIXED_W3 + d4 * FUS_FIXED_W4 + d5 * FUS_FIXED_W5) >> 3;
#else
        int d_mix = (d0 * 2 + d1 * 2 + d2) / 5;
#endif
        uint16_t p_mix = G_TAB.squash(d_mix);
#endif

        const int surp_bin = surprise_bin(surp_ema_q8_);
        uint16_t p_a0 = apm0_.p_update(d_mix, (c1_bank << 4) | (nib_ctx & 15), bit);
        int d_a0 = G_TAB.stretch_p16(p_a0);
        int a1_cx = (bits_ & 8) ? ((c0_ << 4) | (is_b2_ << 3) | mb) : ((c0_ << 3) | mb);
#if FUS_USE_APM3
        int d_1 = (d_mix * 3 + d_a0) >> 2;
        uint16_t p_a1 = apm1_.p_update(d_1, a1_cx, bit);
        int d_a1 = G_TAB.stretch_p16(p_a1);
        int d_2 = (d_1 + d_a1) >> 1;
        int apm2_cx = (c1_class_ << 7) | (c2_class_ << 3) | bit_idx;
        uint16_t p_a2 = apm2_.p_update(d_2, apm2_cx, bit);
        uint32_t p_legacy = ((uint32_t)p_mix * 2u + (uint32_t)p_a0 * 3u +
                             (uint32_t)p_a1 * 6u + (uint32_t)p_a2 * 5u) >> 4;
        uint32_t p_final = p_legacy;
#if FUS_USE_SSE_CASCADE
#if FUS_SSE_MODE == 2 || FUS_SSE_MODE == 3 || FUS_SSE_MODE == 5 || FUS_SSE_MODE == 6
        uint32_t sse_src16 = p_mix;
#else
        uint32_t sse_src16 = p_legacy;
#endif
        int sse_q12 = sse_.predict(sse_pin_from_p16(sse_src16), c0_, sse_prev1_hi_,
                                   sse_hash2_, sse_hash3_, sse_key4_eff(), sse_bankbit_, mb);
        uint32_t p_sse16 = sse_q12_to_p16(sse_q12);
        sse_.update(bit);
#if FUS_FINALMIX
#if (FUS_CONF_MODE & 32)
        const int pp_cx = (((int)c1_ << 8) | c0_) & 0xffff;
        const uint16_t p_pp = apm_pp_.p_update(G_TAB.stretch12[ppmd_p_cur_], pp_cx, bit);
        const uint16_t fp[6] = {p_mix, p_a0, p_a1, p_a2, (uint16_t)p_sse16, p_pp};
#else
        const uint16_t fp[5] = {p_mix, p_a0, p_a1, p_a2, (uint16_t)p_sse16};
#endif
        p_final = finalmix_.predict(((FUS_CONF_MODE & 64) ? c0_ : bit_idx), surp_bin, mstate_, conf_bin_, fp);
#else
#if FUS_SSE_MODE == 5 || FUS_SSE_MODE == 6
        constexpr uint32_t blend_den = 1u << FUS_SSE_BLEND_SHIFT;
        constexpr uint32_t blend_half = blend_den >> 1;
        static_assert(FUS_SSE_BLEND_SHIFT >= 4 && FUS_SSE_BLEND_SHIFT <= 6);
        static_assert(FUS_SSE_BLEND_W >= 1 && FUS_SSE_BLEND_W < (1 << FUS_SSE_BLEND_SHIFT));
        static_assert(FUS_SSE_BLEND_W_RAW >= 1 && FUS_SSE_BLEND_W_RAW < (1 << FUS_SSE_BLEND_SHIFT));
        static_assert(FUS_SSE_BLEND_W_DOMAIN >= 1 && FUS_SSE_BLEND_W_DOMAIN < (1 << FUS_SSE_BLEND_SHIFT));
        static_assert(FUS_SSE_BLEND_W_ZIP >= 0 && FUS_SSE_BLEND_W_ZIP < (1 << FUS_SSE_BLEND_SHIFT));
        uint32_t blend_w = (uint32_t)(u16_.awake() ? FUS_SSE_BLEND_W_DOMAIN
                                                   : (zip_.awake() ? FUS_SSE_BLEND_W_ZIP
                                                                   : (dict_ ? FUS_SSE_BLEND_W : FUS_SSE_BLEND_W_RAW)));
        if (FUS_SSE_MODE == 5 || dict_) {
            int d_legacy = G_TAB.stretch_p16((uint16_t)p_legacy);
            int d_sse = G_TAB.stretch_p16((uint16_t)p_sse16);
            int d_blend = (d_legacy * ((int)blend_den - (int)blend_w) + d_sse * (int)blend_w + (int)blend_half) >> FUS_SSE_BLEND_SHIFT;
            p_final = G_TAB.squash(d_blend);
        } else {
            p_final = (p_legacy * (blend_den - blend_w) + p_sse16 * blend_w + blend_half) >> FUS_SSE_BLEND_SHIFT;
        }
#else
        p_final = p_sse16;
#endif
#endif
#endif
#else
        uint16_t p_a1 = apm1_.p_update((d_mix + d_a0) >> 1, a1_cx, bit);
        uint32_t p_final = ((uint32_t)p_mix + (uint32_t)p_a0 * 2u + (uint32_t)p_a1 * 3u) / 6u;
#endif

        // Exact B2 upper-bound clamping on last prefix block.  Updates above
        // still occur exactly as in the split path; only the coded probability
        // is replaced by the hard zero constraint.
        uint32_t p_ret = std::clamp<uint32_t>(p_final, 1, 65535);
        if (b2_max_ < 255) {
            int rem_bits = 7 - bit_idx;
            int prefix_val = (c0_ - (1 << bit_idx)) << (rem_bits + 1);
            int min_if_1 = prefix_val | (1 << rem_bits);
            if (min_if_1 > b2_max_) p_ret = 1;
        }
#if FUS_PCMIX
        pc_.update(bit);
#endif
#if FUS_FINALMIX
        finalmix_.update(bit);
#endif
        if (neural_.enabled()) neural_.update_bit(bit);
        last_p_final_ = (uint16_t)p_ret;
        byte_cost_q8_ += bitcost::cost_q8(last_p_final_, bit);
        c0_ = (c0_ << 1) | bit;
        return (uint16_t)p_ret;
    }

    template <int ACTIVE_MODELS>
    inline void update_bit_impl(int bit, int bit_idx) noexcept {
        if (bit_idx == 3) {
            uint64_t hn = (uint64_t)((c0_ << 1) | bit) * 0x9e3779b97f4a7c15ULL;
            o2_.prefetch(bh_[0] ^ hn);
            o3_.prefetch(bh_[1] ^ hn);
            o4_.prefetch(bh_[2] ^ hn);
            o6_.prefetch(bh_[3] ^ hn);
            o8_.prefetch(bh_[4] ^ hn);
            o12_.prefetch(bh_[5] ^ hn);
            word0_.prefetch(bh_[6] ^ hn);
            word1_.prefetch(bh_[7] ^ hn);
            word2_.prefetch(bh_[8] ^ hn);
            sp13_.prefetch(bh_[9] ^ hn);
            sp24_.prefetch(bh_[10] ^ hn);
            rec0_.prefetch(bh_[11] ^ hn);
            if (syn_act_) synskel_.prefetch(xk_syn_ ^ hn);
            if (syn2_act_) synskel2_.prefetch(xk_syn2_ ^ hn);
            if (balance_act_) balance_.prefetch(xk_balance_ ^ hn);
            if (balance2_act_) balance2_.prefetch(xk_balance2_ ^ hn);
        }
        if (bit_idx == 7 && plaintext_len_ == 0) {
            const uint8_t nb = (uint8_t)((c0_ << 1) | bit);
            const uint32_t npos = pos_ + 1;
            uint64_t h2 = (uint64_t)nb | ((uint64_t)c1_ << 8);
            uint64_t h3 = h2 | ((uint64_t)c2_ << 16);
            uint64_t h4 = h3 | ((uint64_t)c3_ << 24);
            uint64_t h6 = h4 | ((uint64_t)c4_ << 32) | ((uint64_t)c5_ << 40);
            uint64_t h8 = h6;
            if (npos >= 8) {
                h8 = (uint64_t)buf_[npos - 8] |
                     ((uint64_t)c6_ << 8) | ((uint64_t)c5_ << 16) |
                     ((uint64_t)c4_ << 24) | ((uint64_t)c3_ << 32) |
                     ((uint64_t)c2_ << 40) | ((uint64_t)c1_ << 48) |
                     ((uint64_t)nb << 56);
                match_.prefetch_index_for_pos_w8(npos, h8);
            }
            uint64_t h12 = h8;
            if (npos >= 12) {
                uint32_t hi4;
                std::memcpy(&hi4, buf_ + npos - 12, 4);
                h12 = hash64(h8) ^ ((uint64_t)hi4 * 0x9e3779b97f4a7c15ULL);
            }
            o2_.prefetch(hash64(h2 ^ 0x1111ULL));
            o3_.prefetch(hash64(h3 ^ 0x2222ULL));
            o4_.prefetch(hash64(h4 ^ 0x3333ULL));
            o6_.prefetch(hash64(h6 ^ 0x4444ULL));
            o8_.prefetch(hash64(h8 ^ 0x5555ULL));
            o12_.prefetch(hash64(h12 ^ 0x6666ULL));
        }
#if FUS_USE_SSE_CASCADE
        if (bit_idx < 7) {
            sse_.prefetch_rows((c0_ << 1) | bit, sse_prev1_hi_, sse_hash2_, sse_hash3_,
                               sse_key4_eff(), sse_bankbit_, 0);
        }
        sse_.update(bit);
#endif

        mix0_.update<ACTIVE_MODELS>(bit, in_, in_nonzero_mask_);
#if FUS_USE_EXTRA_MIXERS
        if constexpr (!FUS_USE_RMSPROP ||
                      (FUS_RMSPROP_MIXER_MASK & ((1u << 1) | (1u << 2) | (1u << 3) | (1u << 5))) == 0) {
            Mixer::update_batch4_simple<ACTIVE_MODELS>(bit, in_, in_nonzero_mask_,
                                                       &mix1_, &mix2_, &mix3_, &mix5_);
        } else {
            mix1_.update<ACTIVE_MODELS>(bit, in_, in_nonzero_mask_);
            mix2_.update<ACTIVE_MODELS>(bit, in_, in_nonzero_mask_);
            mix3_.update<ACTIVE_MODELS>(bit, in_, in_nonzero_mask_);
            mix5_.update<ACTIVE_MODELS>(bit, in_, in_nonzero_mask_);
        }
        mix4_.update<ACTIVE_MODELS>(bit, in_, in_nonzero_mask_);
#else
        mix1_.update<ACTIVE_MODELS>(bit, in_, in_nonzero_mask_);
        mix2_.update<ACTIVE_MODELS>(bit, in_, in_nonzero_mask_);
#endif
#if FUS_USE_METAMIX
        meta_.update(bit);
#endif
        apm0_.update(bit);
        apm1_.update(bit);
#if FUS_USE_APM3
        apm2_.update(bit);
#endif
#if (FUS_CONF_MODE & 32)
        apm_pp_.update(bit);
#endif

        o0_.update(bit);
        o1_.update(bit);
        o2_.update(bit);
#if FUS_USE_MSLOW
        o0s_.update(bit);
        o1s_.update(bit);
        o1t_.update(bit);
#endif
        if (!FUS_REP3 && !FUS_USE_MSLOW) o3_.update(bit);
        o4_.update(bit);
        if (!FUS_REP5) o6_.update(bit);
        if (!FUS_REP6) o8_.update(bit);
        o12_.update(bit);
        word0_.update(bit);
        word1_.update(bit);
        if (!FUS_REP10 && !FUS_USE_MSLOW) word2_.update(bit);
        sp13_.update(bit);
        sp24_.update(bit);
        rec0_.update(bit);
#if FUS_USE_DSEL
        if (FUS_REP3) dd0_.update(bit);
        if (FUS_REP5) dd1_.update(bit);
        if (FUS_REP6 || FUS_REP15) dd2_.update(bit);
        if (FUS_REP10) dd3_.update(bit);
#endif
        const bool match_live_before_bit = (match_.length() > 0);
        match_.update(bit, bit_idx);
        if (match_live_before_bit && match_.length() == 0) {
            match_broke_this_byte_ = true;
            mstate_ = 3;
        }
        if constexpr (ACTIVE_MODELS >= ZIP_DOMAIN_END) {
            if (FUS_USE_ZIPSTRUCT) zip_.update_bit((uint8_t)bit);
        }
#if FUS_USE_O2D
        o2d_.update(bit);
#else
        if (!FUS_USE_MSLOW) icm_.update(bit);
#endif
#if FUS_USE_TOP3
        top_.update_bit(bit);
        if (bit_idx == 1 || bit_idx == 3 || bit_idx == 5) top_.decay_esc();
#endif
#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.update_bit(bit);
        if (bit_idx == 1 || bit_idx == 3 || bit_idx == 5) topx_.decay_esc();
#endif
#if FUS_TL_SYNSKEL
        if (syn_act_) synskel_.update(bit);
        if (syn2_act_) synskel2_.update(bit);
#endif
#if FUS_TL_BALANCE
        if (balance_act_) balance_.update(bit);
        if (balance2_act_) balance2_.update(bit);
#endif
#if FUS_TL_DMC
        dmc_.update_bit(bit);
#endif
        if (crown_evidence_active()) {
            dblind_a_.update_bit(bit);
            dblind_b_.update_bit(bit);
            dblind_c_.update_bit(bit);
            wordind_cur_.update_bit(bit);
            wordind_prev_.update_bit(bit);
            wordind_bigram_.update_bit(bit);
        }
        if constexpr ((FUS_MBSUB_ENABLE) != 0) {
            if (mbsub_act_) mbsub_.update(bit);
        }
        if constexpr ((FUS_MBALT_ENABLE) != 0) {
            if (mbalt_act_) mbalt_.update(bit);
        }
        if constexpr ((FUS_MBSUB_ENABLE) != 0) {
            if (mblex_act_) mblex_.update(bit);
            if (mbtok_act_) mbtok_.update(bit);
        }
        if constexpr ((FUS_MBEDIT_ENABLE) != 0) editd_.update(bit);
        w4_.update_bit(bit);
        domain_.update_bit(bit);
#if FUS_PCMIX
        pc_.update(bit);
#endif
#if FUS_FINALMIX
        finalmix_.update(bit);
#endif
        if (neural_.enabled()) { neural_.update_bit(bit); train_neural_ensemble(bit); }
        byte_cost_q8_ += bitcost::cost_q8(last_p_final_, bit);

        c0_ = (c0_ << 1) | bit;
    }

    inline uint16_t predict_bit(int bit_idx) noexcept {
        if (active_models_ == CROWN_DOMAIN_END) return predict_bit_impl<CROWN_DOMAIN_END>(bit_idx);
        if (active_models_ == W4_END) return predict_bit_impl<W4_END>(bit_idx);
        if (active_models_ == U16_DOMAIN_END) return predict_bit_impl<U16_DOMAIN_END>(bit_idx);
        if (active_models_ == ZIP_DOMAIN_END) return predict_bit_impl<ZIP_DOMAIN_END>(bit_idx);
        if (active_models_ == DYNAMIC_DOMAIN_END) return predict_bit_impl<DYNAMIC_DOMAIN_END>(bit_idx);
        return predict_bit_impl<NEURAL_DOMAIN_END>(bit_idx);
    }

    inline void update_bit(int bit, int bit_idx) noexcept {
        if (active_models_ == CROWN_DOMAIN_END) {
            update_bit_impl<CROWN_DOMAIN_END>(bit, bit_idx);
        } else if (active_models_ == W4_END) {
            update_bit_impl<W4_END>(bit, bit_idx);
        } else if (active_models_ == U16_DOMAIN_END) {
            update_bit_impl<U16_DOMAIN_END>(bit, bit_idx);
        } else if (active_models_ == ZIP_DOMAIN_END) {
            update_bit_impl<ZIP_DOMAIN_END>(bit, bit_idx);
        } else if (active_models_ == DYNAMIC_DOMAIN_END) {
            update_bit_impl<DYNAMIC_DOMAIN_END>(bit, bit_idx);
        } else {
            update_bit_impl<NEURAL_DOMAIN_END>(bit, bit_idx);
        }
    }

    inline void finish_byte(uint8_t b) noexcept {
        editd_.finish_byte(b);
        w4_.finish_byte(pos_, b);
        match_broke_prev_byte_ = match_broke_this_byte_;
        constexpr int ema_div = 1 << FUS_SURP_EMA_SHIFT;
        const int delta = byte_cost_q8_ - surp_ema_q8_;
        const int ema_step = (delta + (delta >= 0 ? ema_div / 2 : -ema_div / 2)) / ema_div;
        surp_ema_q8_ = std::clamp(surp_ema_q8_ + ema_step, 0, 4096);
#if FUS_USE_TOP3
        top_.finish_byte(b);
#else
        (void)b;
#endif
#if FUS_PPMD_ENABLE
        if (ppmd_skip_) {
            ppmd_.roll_only(pos_, b);
#if FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT
            ppmd_fast_.roll_only(pos_, b);
#endif
        } else {
            ppmd_.update(pos_, b);
#if FUS_TRIE_ENABLE && FUS_TRIE_COMPLEMENT
            ppmd_fast_.update(pos_, b);
#endif
        }
#endif
#if FUS_TL_TEXT || FUS_TL_GAP
        topx_.finish_byte(b);
#endif
        if (neural_.enabled()) neural_.end_byte(b);
        if (FUS_USE_U16RES) {
            bool was_awake = u16_.awake();
            u16_.update_byte(b, pos_);
            if (!was_awake && u16_.awake() && FUS_ASR_SEED != 0) {
                int16_t seed = (int16_t)FUS_ASR_SEED;
                for (int lane = U16_DOMAIN_BASE; lane < ZIP_DOMAIN_END; ++lane) {
                    mix0_.seed_input_weight(lane, seed);
                    mix1_.seed_input_weight(lane, seed);
                    mix2_.seed_input_weight(lane, seed);
                    mix3_.seed_input_weight(lane, seed);
                    mix4_.seed_input_weight(lane, seed);
                    mix5_.seed_input_weight(lane, seed);
                }
            }
        }
        dblind_a_.update_byte(b);
        dblind_b_.update_byte(b);
        dblind_c_.update_byte(b);
        crown_lex_.update_byte(b);
        if (FUS_USE_ZIPSTRUCT) zip_.update_byte(b, pos_);
        domain_.update_byte(b, pos_);
    }

    inline int active_models() const noexcept { return active_models_; }
    inline bool has_dict() const noexcept { return dict_ != nullptr; }
    inline int domain_awake() const noexcept { return u16_.awake() ? 1 : 0; }
    inline int domain_raster_width() const noexcept { return u16_.raster_width(); }
    inline uint64_t domain_trained() const noexcept { return u16_.trained(); }
    inline void u16_debug_print() const { u16_.debug_print(); }
    inline int u16_role_state() const noexcept { return u16_.role_state(); }
    inline int u16_activity_bin() const noexcept { return u16_.activity_bin(); }

private:
    static inline int surprise_bin(int ema_q8) noexcept {
        return (ema_q8 < 128) ? 0 : (ema_q8 < 512 ? 1 : (ema_q8 < 1152 ? 2 : 3));
    }

    inline void feed_orig_byte(uint8_t ch) noexcept {
        oc3_ = oc2_;
        oc2_ = oc1_;
        oc1_ = ch;
        bool is_w = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                    (ch >= '0' && ch <= '9') || ch == '_' || ch >= 128;
        if (is_w) {
            uint8_t lc = (ch >= 'A' && ch <= 'Z') ? (ch + 32) : ch;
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
        if (!dict_ || (bits_ & 32)) {
            if (ch == '\n') {
                prev_line2_ = prev_line_;
                prev_line_ = cur_line_;
                cur_line_.fill(0);
                col_ = 0;
            } else {
                if (col_ < 512) cur_line_[col_] = ch;
                if (col_ < 1023) ++col_;
            }
        }
        sstate_.update_byte(ch);
    }

    inline void push_token_event(uint32_t tok_id, uint32_t stem_hash, uint8_t last_b,
                                 bool has_nl, uint8_t dcol) noexcept {
        t3_ = t2_;
        t2_ = t1_;
        t1_ = tok_id;
        s3_ = s2_;
        s2_ = s1_;
        s1_ = stem_hash;
        r3_ = r2_;
        r2_ = r1_;
        l3_ = l2_;
        l2_ = l1_;
        uint32_t role = tok_id >> 16;
        uint32_t tid = tok_id & 0xffffu;
        uint32_t tlen = 1;
        if (role == 2 && dict_ && tid < dict_->meta1.size()) {
            tlen = dict_->meta1[tid].len;
        } else if (role >= 3 && dict_ && tid < dict_->meta2.size()) {
            tlen = dict_->meta2[tid].len + ((role != 3 && role != 5) ? 1u : 0u);
        }
        r1_ = (uint8_t)std::min<uint32_t>(role, 15);
        l1_ = (uint8_t)std::min<uint32_t>(tlen, 255);
        last_orig_byte_ = last_b;
        uint32_t line_val = (bits_ & 16384) ? stem_hash : tok_id;
        if (has_nl) {
            prev_tline_ = cur_tline_;
            cur_tline_.fill(0);
            tcol_ = 0;
            if (dcol > 0) {
                cur_tline_[0] = line_val;
                tcol_ = 1;
            }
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
    uint32_t plaintext_len_ = 0;
    const DynDict *dict_;
    int level_ = 1;
    uint16_t bits_;
    uint32_t pos_ = 0;
    uint8_t c1_ = 0, c2_ = 0, c3_ = 0, c4_ = 0, c5_ = 0, c6_ = 0;
    uint8_t c1_ctx_ = 0;
    int c0_ = 1;
    int c1_class_ = 0;
    int c2_class_ = 0;
    int is_b2_ = 0;
    int after_tok2_ = 0;
    int b2_max_ = 255;

    int mstate_ = 0;
    bool match_start_live_ = false;
    bool match_broke_this_byte_ = false;
    bool match_broke_prev_byte_ = false;
    int surp_ema_q8_ = FUS_SURP_EMA_INIT_Q8;
    int byte_cost_q8_ = 0;
    uint16_t last_p_final_ = 32768;

    uint64_t w0_ = 0xcbf29ce484222325ULL;
    uint64_t w1_ = 0;
    uint64_t w2_ = 0;
    int wlen_ = 0;
    uint8_t sep_ = 0;
    std::array<uint8_t, 512> prev_line_;
    std::array<uint8_t, 512> prev_line2_;
    std::array<uint8_t, 512> cur_line_;
    int col_ = 0;

    int tok_state_ = 0; // 0=normal, 1=after ESC, 2..7=after 2B prefix (mod = tok_state_-2)
    uint8_t tok_prefix_idx_ = 0;
    uint8_t tok_prefix_byte_ = 0;
    uint8_t last_orig_byte_ = 0;
    uint8_t oc1_ = 0, oc2_ = 0, oc3_ = 0;
    uint32_t t1_ = 0, t2_ = 0, t3_ = 0;
    uint32_t s1_ = 0, s2_ = 0, s3_ = 0;
    uint8_t r1_ = 0, r2_ = 0, r3_ = 0;
    uint8_t l1_ = 0, l2_ = 0, l3_ = 0;
    std::array<uint32_t, 256> prev_tline_;
    std::array<uint32_t, 256> cur_tline_;
    int tcol_ = 0;

    uint64_t bh_[12] = {};
    bool ppmd_skip_ = false;
    int conf_bin_ = 0;
    [[maybe_unused]] int conf_q12_ = 0;
    [[maybe_unused]] int conf_sym_ = 0;
    inline uint32_t sse_key4_eff() const noexcept {
        return ((FUS_CONF_MODE & 4) != 0) ? (sse_key4_ ^ ((uint32_t)conf_bin_ << 12)) : sse_key4_;
    }
    uint64_t th_[16] = {};
    int active_models_ = BASE_MODELS;
    U16ResExperts u16_;
    ZipStructExperts zip_{(FUS_USE_ZIPSTRUCT != 0) ? ZIPSTRUCT_ALL : (uint8_t)0};
    DomainPluginHub domain_;
    alignas(16) int16_t in_[NUM_MODELS] = {};
    uint32_t in_nonzero_mask_ = 0xffffffffu;

    DoubleIndirectExpert dblind_a_, dblind_b_, dblind_c_;
    CrownLexical crown_lex_;
    WordIndirectExpert wordind_cur_, wordind_prev_, wordind_bigram_;
    DirectMap o0_, o1_;
#if FUS_USE_MSLOW
    DirectMap o0s_, o1s_, o1t_;
#endif
#if FUS_USE_O2D
    DirectMap o2d_;
    uint32_t o2d_mask_ = 0;
#endif
#if FUS_USE_DSEL
    DirectMap dd0_, dd1_, dd2_, dd3_;
    uint64_t dh_[4] = {};
    uint32_t dmask_ = 0;
#endif
    NibbleHashModel o2_, o3_, o4_, o6_, o8_, o12_;
    NibbleHashModel word0_, word1_, word2_;
    NibbleHashModel sp13_, sp24_, rec0_;
    NibbleHashModel mbsub_, mbalt_, mblex_, mbtok_;
    uint64_t mbsub_key_ = 0, mbalt_key_ = 0, mblex_key_ = 0, mbtok_key_ = 0;
    bool mbsub_act_ = false, mbalt_act_ = false, mblex_act_ = false, mbtok_act_ = false;
    NibbleHashModel synskel_, synskel2_, balance_, balance2_;
#if FUS_PPMD_ENABLE
#if FUS_TRIE_ENABLE
    PpmdTrieLane ppmd_;
#if FUS_TRIE_COMPLEMENT
    PpmdFastLane ppmd_fast_;
#endif
#else
    PpmdFastLane ppmd_;
#endif
#endif
    StructuralState sstate_;
    uint64_t xh_[8] = {};
    uint64_t xk_syn_ = 0, xk_syn2_ = 0, xk_balance_ = 0, xk_balance2_ = 0;
    uint32_t xact_top_ = 0;
    bool syn_act_ = false, syn2_act_ = false, balance_act_ = false, balance2_act_ = false;
    Top3Bank8 topx_;
    DmcModelLite dmc_;
    Top3Bank16 top_;
    MatchModel match_;
#if FUS_USE_SPARSE_MATCH
    SparseMatchModel sparse_;
#endif
    IndirectModel icm_;
    EditDeltaExperts editd_;
    W4Model w4_;
    Mixer mix0_, mix1_, mix2_, mix3_, mix4_, mix5_;
    Mixer neural_mix_;
#if FUS_PCMIX
    PCMix6 pc_;
#endif
#if FUS_FINALMIX
    FinalMix5 finalmix_;
#endif
    APM apm0_, apm1_;
    MetaMixer8 meta_;
    APM apm2_;
    APM apm_pp_;
    int ppmd_p_cur_ = 2048;
#if FUS_USE_SSE_CASCADE
    uint32_t sse_prev1_hi_ = 0;
    uint32_t sse_hash2_ = 0;
    uint32_t sse_hash3_ = 0;
    uint32_t sse_key4_ = 0;
    uint32_t sse_bankbit_ = 0;
    BitSseCascade sse_;
#endif
    NeuralLane neural_;
};

// ---------------------------------------------------------------------------
// Block-level encode / decode
// ---------------------------------------------------------------------------

enum class SeedMode : uint8_t { Stats = 1, Full = 2 };

static constexpr uint8_t METHOD_CM = 0;
static constexpr uint8_t METHOD_STORE = 1;
static constexpr uint8_t METHOD_RLE = 2;
static constexpr uint8_t METHOD_QRECORD = 3;
static constexpr uint8_t METHOD_VARREC = 4;
static constexpr uint8_t METHOD_RASTER2D = 5;
static constexpr uint8_t METHOD_RECCM = 6;

struct CompressedBlock {
    uint8_t method = METHOD_CM;
    std::vector<uint8_t> payload;
};

static inline unsigned uleb128_size_u32(uint32_t v) noexcept {
    unsigned n = 1;
    while (v >= 128) {
        v >>= 7;
        ++n;
    }
    return n;
}

static inline void write_uleb128_u32(std::vector<uint8_t> &out, uint32_t v) {
    while (v >= 128) {
        out.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

static inline uint32_t count_same_forward(const uint8_t *in, uint32_t len,
                                          uint32_t pos, uint8_t b) noexcept {
    size_t j = pos;
    const size_t n = len;
#if PIPR_NEON
    const uint8x16_t vb = vdupq_n_u8(b);
    while (j + 16 <= n) {
        const uint8x16_t eq = vceqq_u8(vld1q_u8(in + j), vb);
        if (vminvq_u8(eq) != 0xff) break;
        j += 16;
    }
#endif
    while (j < n && in[j] == b) ++j;
    return (uint32_t)j;
}

template <typename RunFn>
static inline void scan_byte_runs(const uint8_t *in, uint32_t len, RunFn &&fn) {
    size_t i = 0;
    const size_t n = len;
    while (i + 4 <= n) {
        bool found = false;
#if PIPR_NEON
        while (i + 19 <= n) {
            const uint8x16_t a0 = vld1q_u8(in + i);
            const uint8x16_t a1 = vld1q_u8(in + i + 1);
            const uint8x16_t a2 = vld1q_u8(in + i + 2);
            const uint8x16_t a3 = vld1q_u8(in + i + 3);
            const uint8x16_t e01 = vceqq_u8(a0, a1);
            const uint8x16_t e12 = vceqq_u8(a1, a2);
            const uint8x16_t e23 = vceqq_u8(a2, a3);
            const uint8x16_t eq = vandq_u8(vandq_u8(e01, e12), e23);
            if (vmaxvq_u8(eq) == 0) {
                i += 16;
                continue;
            }
            uint8_t lanes[16];
            vst1q_u8(lanes, eq);
            unsigned lane = 0;
            while (lane < 16 && lanes[lane] == 0) ++lane;
            if (lane == 16) {
                i += 16;
                continue;
            }
            i += lane;
            found = true;
            break;
        }
#endif
        if (!found) {
            while (i + 4 <= n) {
                if (in[i] == in[i + 1] && in[i] == in[i + 2] && in[i] == in[i + 3]) {
                    found = true;
                    break;
                }
                ++i;
            }
        }
        if (!found) break;

        const uint8_t b = in[i];
        const uint32_t end = count_same_forward(in, len, (uint32_t)i + 4, b);
        const uint32_t start = (uint32_t)i;
        fn(start, end - start);
        i = end;
    }
}

static size_t rle_encoded_size(const uint8_t *in, uint32_t len) noexcept {
    size_t total = 0;
    uint32_t literal_begin = 0;
    scan_byte_runs(in, len, [&](uint32_t start, uint32_t run) {
        const size_t literals = (size_t)(start - literal_begin);
        total += literals + (literals + 127) / 128;
        total += (run <= 130) ? 2 : (2 + uleb128_size_u32(run));
        literal_begin = start + run;
    });
    const size_t literals = (size_t)(len - literal_begin);
    total += literals + (literals + 127) / 128;
    return total;
}

static inline void rle_emit_literals(std::vector<uint8_t> &out, const uint8_t *in,
                                     uint32_t begin, uint32_t end) {
    while (begin < end) {
        const uint32_t n = std::min<uint32_t>(end - begin, 128);
        out.push_back((uint8_t)(n - 1));
        out.insert(out.end(), in + begin, in + begin + n);
        begin += n;
    }
}

static std::vector<uint8_t> rle_encode(const uint8_t *in, uint32_t len) {
    std::vector<uint8_t> out;
    out.reserve(rle_encoded_size(in, len));
    uint32_t literal_begin = 0;
    scan_byte_runs(in, len, [&](uint32_t start, uint32_t run) {
        rle_emit_literals(out, in, literal_begin, start);
        const uint8_t b = in[start];
        if (run <= 130) {
            out.push_back((uint8_t)(124 + run)); // 128..254 => run length 4..130
            out.push_back(b);
        } else {
            out.push_back(255);
            write_uleb128_u32(out, run);
            out.push_back(b);
        }
        literal_begin = start + run;
    });
    rle_emit_literals(out, in, literal_begin, len);
    return out;
}

static bool rle_decode(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    size_t ip = 0;
    size_t op = 0;
    while (op < raw_len) {
        if (ip >= in_len) return false;
        const uint8_t ctl = in[ip++];
        if (ctl < 128) {
            const size_t n = (size_t)ctl + 1;
            if (n > raw_len - op || n > in_len - ip) return false;
            std::memcpy(out + op, in + ip, n);
            ip += n;
            op += n;
        } else if (ctl < 255) {
            const size_t n = (size_t)ctl - 124;
            if (ip >= in_len || n > raw_len - op) return false;
            std::memset(out + op, in[ip++], n);
            op += n;
        } else {
            uint32_t n = 0;
            unsigned shift = 0;
            for (unsigned byte_index = 0;; ++byte_index) {
                if (ip >= in_len || byte_index == 5) return false;
                const uint8_t x = in[ip++];
                if (byte_index == 4 && x > 0x0f) return false;
                n |= (uint32_t)(x & 0x7f) << shift;
                if ((x & 0x80) == 0) break;
                shift += 7;
            }
            if (ip >= in_len || n == 0 || n > raw_len - op) return false;
            std::memset(out + op, in[ip++], n);
            op += n;
        }
    }
    return op == raw_len && ip == in_len;
}

// Strict white-noise test.  It deliberately does not try to recognize merely
// hard-to-compress data: nearly uniform byte frequencies (chi-square close to
// the uniform expectation), very high order-0 entropy, and high conditional
// order-1 entropy must all hold.  This protects compressible uniform-looking
// binary structure and compressed-container payloads whose byte histogram is
// not actually white.
static bool looks_white_incompressible(const uint8_t *in, uint32_t len) noexcept {
    if (len < 4096) return false;
    std::array<uint32_t, 256> freq{};
    for (uint32_t i = 0; i < len; ++i) ++freq[in[i]];
    int distinct = 0;
    double h0 = 0.0;
    const double inv_n = 1.0 / (double)len;
    for (uint32_t c : freq) {
        if (!c) continue;
        ++distinct;
        double p = (double)c * inv_n;
        h0 -= p * std::log2(p);
    }
    if (distinct < 240 || h0 <= 7.95) return false;

    const double expected = (double)len / 256.0;
    double chi = 0.0;
    for (uint32_t c : freq) {
        double d = (double)c - expected;
        chi += d * d / expected;
    }
    if (chi >= 500.0) return false;

    std::vector<uint32_t> pair_counts(256 * 256, 0);
    for (uint32_t i = 1; i < len; ++i) {
        ++pair_counts[((unsigned)in[i - 1] << 8) | in[i]];
    }
    double h1 = 0.0;
    for (int a = 0; a < 256; ++a) {
        uint32_t total = freq[a] - (in[len - 1] == a ? 1u : 0u); // occurrences with a successor
        if (!total) continue;
        double hc = 0.0;
        for (int b = 0; b < 256; ++b) {
            uint32_t c = pair_counts[(a << 8) | b];
            if (!c) continue;
            double p = (double)c / (double)total;
            hc -= p * std::log2(p);
        }
        h1 += ((double)total / (double)(len - 1)) * hc;
    }
    return h1 > 7.00;
}

// Screen for the raster probe.  A two-dimensional numeric raster does not
// have the byte signature of prose or source code (almost all printable
// ASCII, many letters, frequent spaces/newlines), and a subword-transformed
// stream is text by construction, so the costly width scan (about 1.3 Ginstr
// per MiB) is skipped for such blocks.
static bool raster_screen_out(const uint8_t *in, uint32_t len, bool subword_stream) noexcept {
    if (subword_stream) return true;
    if (len < 4096) return false;
    uint32_t printable = 0, letters = 0, gaps = 0;
    for (uint32_t i = 0; i < len; ++i) {
        const uint8_t c = in[i];
        printable += (c >= 32 && c < 127) || c == 10 || c == 13 || c == 9;
        letters += (uint8_t)((c | 32) - 97) < 26;
        gaps += c == 32 || c == 10;
    }
    return (uint64_t)printable * 100 >= (uint64_t)len * 95 &&
           (uint64_t)letters * 100 >= (uint64_t)len * 40 &&
           (uint64_t)gaps * 100 >= (uint64_t)len * 5;
}

template <int ACTIVE_MODELS>
static inline void encode_byte_bits(Predictor &pred, RangeEncoder &enc, uint8_t b) {
    for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
        int bit = (b >> (7 - bit_idx)) & 1;
#if FUS_FUSED_ENCODE
        uint16_t p = pred.predict_update_bit_encode<ACTIVE_MODELS>(bit_idx, bit);
        enc.encode(bit, p);
#else
        uint16_t p = pred.predict_bit_impl<ACTIVE_MODELS>(bit_idx);
        enc.encode(bit, p);
        pred.update_bit_impl<ACTIVE_MODELS>(bit, bit_idx);
#endif
    }
}

static inline void encode_byte_dispatch(Predictor &pred, RangeEncoder &enc, uint8_t b) {
    if (pred.active_models() == CROWN_DOMAIN_END) {
        encode_byte_bits<CROWN_DOMAIN_END>(pred, enc, b);
    } else if (pred.active_models() == W4_END) {
        encode_byte_bits<W4_END>(pred, enc, b);
    } else if (pred.active_models() == U16_DOMAIN_END) {
        encode_byte_bits<U16_DOMAIN_END>(pred, enc, b);
    } else if (pred.active_models() == ZIP_DOMAIN_END) {
        encode_byte_bits<ZIP_DOMAIN_END>(pred, enc, b);
    } else if (pred.active_models() == DYNAMIC_DOMAIN_END) {
        encode_byte_bits<DYNAMIC_DOMAIN_END>(pred, enc, b);
    } else {
        encode_byte_bits<NEURAL_DOMAIN_END>(pred, enc, b);
    }
}

template <int ACTIVE_MODELS>
static inline uint8_t decode_byte_bits(Predictor &pred, RangeDecoder &dec) {
    uint8_t b = 0;
    for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
        uint16_t p = pred.predict_bit_impl<ACTIVE_MODELS>(bit_idx);
        int bit = dec.decode(p);
        pred.update_bit_impl<ACTIVE_MODELS>(bit, bit_idx);
        b = (uint8_t)((b << 1) | bit);
    }
    return b;
}

static inline uint8_t decode_byte_dispatch(Predictor &pred, RangeDecoder &dec) {
    if (pred.active_models() == CROWN_DOMAIN_END) return decode_byte_bits<CROWN_DOMAIN_END>(pred, dec);
    if (pred.active_models() == W4_END) return decode_byte_bits<W4_END>(pred, dec);
    if (pred.active_models() == U16_DOMAIN_END) return decode_byte_bits<U16_DOMAIN_END>(pred, dec);
    if (pred.active_models() == ZIP_DOMAIN_END) return decode_byte_bits<ZIP_DOMAIN_END>(pred, dec);
    if (pred.active_models() == DYNAMIC_DOMAIN_END) return decode_byte_bits<DYNAMIC_DOMAIN_END>(pred, dec);
    return decode_byte_bits<NEURAL_DOMAIN_END>(pred, dec);
}

// Plaintext statistical catch-up used at the deterministic cascade-wave
// boundary.  This deliberately performs the same predict/update sequence in
// encoder and decoder without touching a range coder: the bytes are already
// known in both places after wave A, and only the causal predictor state is
// needed by wave-B clones.
template <int ACTIVE_MODELS>
static inline void train_known_byte_bits(Predictor &pred, uint8_t b) {
    for (int bit_idx = 0; bit_idx < 8; ++bit_idx) {
        const int bit = (b >> (7 - bit_idx)) & 1;
        (void)pred.predict_bit_impl<ACTIVE_MODELS>(bit_idx);
        pred.update_bit_impl<ACTIVE_MODELS>(bit, bit_idx);
    }
}

static inline void train_known_byte_dispatch(Predictor &pred, uint8_t b) {
    if (pred.active_models() == CROWN_DOMAIN_END) {
        train_known_byte_bits<CROWN_DOMAIN_END>(pred, b);
    } else if (pred.active_models() == W4_END) {
        train_known_byte_bits<W4_END>(pred, b);
    } else if (pred.active_models() == U16_DOMAIN_END) {
        train_known_byte_bits<U16_DOMAIN_END>(pred, b);
    } else if (pred.active_models() == ZIP_DOMAIN_END) {
        train_known_byte_bits<ZIP_DOMAIN_END>(pred, b);
    } else if (pred.active_models() == DYNAMIC_DOMAIN_END) {
        train_known_byte_bits<DYNAMIC_DOMAIN_END>(pred, b);
    } else {
        train_known_byte_bits<NEURAL_DOMAIN_END>(pred, b);
    }
}

static inline void train_known_bytes(Predictor &pred, const uint8_t *stream,
                                     uint32_t begin, uint32_t end) {
    for (uint32_t pos = begin; pos < end; ++pos) {
        pred.start_byte(pos);
        const uint8_t b = stream[pos];
        train_known_byte_dispatch(pred, b);
        pred.finish_byte(b);
    }
}

static constexpr int CMX_LEVEL = 8;
#include "pipr_cmx.hpp"
static inline int nctr_pred_level(int level) noexcept { return level == CMX_LEVEL ? 0 : level; }

// ---------------------------------------------------------------------------
// Block-level encode / decode
// ---------------------------------------------------------------------------
static std::vector<uint8_t> compress_block(const uint8_t *in, uint32_t len, int level,
                                           const DynDict *dict = nullptr, uint16_t cm_bits = 0,
                                           int lr_shift = 7, int apm_rate = 7,
                                           const ModelGeom &geom = ModelGeom{},
                                           const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    std::vector<uint8_t> out;
    out.reserve(len + 64);
    if (level == CMX_LEVEL) return cmx::encode(in, len, dict, cm_bits);
    Predictor pred(in, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    pred.enable_plaintext_lookahead(len);
    RangeEncoder enc(out);
    for (uint32_t pos = 0; pos < len; ++pos) {
        pred.start_byte(pos);
        uint8_t b = in[pos];
        encode_byte_dispatch(pred, enc, b);
#ifdef PIPR_COST_DUMP
        cost_dump_rec(pos, 255);
#endif
        pred.finish_byte(b);
    }
    enc.finish();
#ifdef PIPR_ASR_DEBUG
    pred.u16_debug_print();
    for (int i = 0; i < 4; ++i) if (g_count_role[i]) std::fprintf(stderr, "FINALCOST role%d n=%llu bits=%.1f avg=%.5f\n", i, (unsigned long long)g_count_role[i], g_cost_role[i], g_cost_role[i]/(double)g_count_role[i]);
#endif
    return out;
}

static std::vector<uint8_t> compress_qrecord_candidate(const uint8_t *in, uint32_t len, int level,
                                                       const DynDict *dict, uint16_t cm_bits,
                                                       int lr_shift, int apm_rate,
                                                       const ModelGeom &geom = ModelGeom{},
                                                      const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    const qrecord::Detected det = qrecord::detect(in, len);
    if (!det.stride) return {};
    std::vector<uint8_t> xfm;
    if (!qrecord::build_transform(in, len, det, xfm) || xfm.empty() || xfm.size() > UINT32_MAX) return {};
    // A two-dimensional raster can mimic a narrow fixed-period integer lane.
    // Its reordered stream has almost the same order-1 entropy as the raw
    // raster, so reject that statistical false positive before spending a full
    // CM pass. Genuine quantized scientific tables pass with a wide margin.
    if (!qrecord::transform_entropy_gate(in, len, xfm.data(), xfm.size())) return {};
    std::vector<uint8_t> cm = compress_block(xfm.data(), (uint32_t)xfm.size(), level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    std::vector<uint8_t> out;
    out.reserve(cm.size() + 16 + det.fields.size() * 24);
    qrecord::serialize_header(out, det, (uint32_t)xfm.size());
    out.insert(out.end(), cm.begin(), cm.end());
    return out;
}

// ---------------------------------------------------------------------------
// METHOD_RECCM: fixed-length record tables coded by pipr_reccm::RecModel in
// causal mode.  Payload: 'R' 'C' 4, uleb R, range-coded bits.  Source columns,
// progression fields and the per-(column, bit) model candidate are re-derived
// from already-coded records at fixed checkpoints by encoder and decoder alike.
// ---------------------------------------------------------------------------
static std::vector<uint8_t> compress_reccm_candidate(const uint8_t *in, uint32_t len) {
#if FUS_RECCM
    if (len < 8192) return {};
    const uint32_t R = pipr_reccm::detect_record_length(in, len);
    if (R < 2 || R > 1024 || len / R < 64) return {};
    std::vector<uint8_t> out;
    out.reserve(len / 4 + 64);
    out.push_back('R');
    out.push_back('C');
    out.push_back(4);
    write_uleb128_u32(out, R);
    RangeEncoder enc(out);
    pipr_reccm::RecModel m(R);
    for (uint32_t pos = 0; pos < len; ++pos) {
        m.begin_byte(in, pos);
        for (int k = 0; k < 8; ++k) {
            const int bit = (in[pos] >> (7 - k)) & 1;
            enc.encode(bit, m.predict());
            m.update(bit);
        }
    }
    enc.finish();
    return out;
#else
    (void)in; (void)len;
    return {};
#endif
}

static bool decompress_reccm_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    size_t off = 3;
    if (in_len < 4 || in[0] != 'R' || in[1] != 'C' || in[2] != 4) return false;
    uint32_t R = 0;
    for (int sh = 0; sh < 35; sh += 7) {
        if (off >= in_len) return false;
        const uint8_t b = in[off++];
        R |= (uint32_t)(b & 127) << sh;
        if (!(b & 128)) break;
        if (sh >= 28) return false;
    }
    if (R < 2 || R > 1024 || off > in_len || in_len - off < RangeDecoder::MIN_STREAM_BYTES) return false;
    RangeDecoder dec(in + off, in_len - off);
    pipr_reccm::RecModel m(R);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        m.begin_byte(out, pos);
        uint32_t v = 0;
        for (int k = 0; k < 8; ++k) {
            const int bit = dec.decode(m.predict());
            m.update(bit);
            v = (v << 1) | (uint32_t)bit;
        }
        out[pos] = (uint8_t)v;
    }
    return true;
}

static std::vector<uint8_t> compress_varrec_candidate(const uint8_t *in, uint32_t len, int level,
                                                      const DynDict *dict, uint16_t cm_bits,
                                                      int lr_shift, int apm_rate,
                                                      const ModelGeom &geom = ModelGeom{},
                                                      const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    varrec::Detected det = varrec::detect(in, len);
    if (det.frames.empty()) return {};
    std::vector<uint8_t> xfm;
    if (!varrec::build_transform(in, len, det, xfm) || xfm.empty() || xfm.size() > UINT32_MAX) return {};
    std::vector<uint8_t> cm = compress_block(xfm.data(), (uint32_t)xfm.size(), level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    std::vector<uint8_t> out;
    out.reserve(cm.size() + 64 + det.ops.size() * 32);
    varrec::serialize_header(out, det, (uint32_t)xfm.size());
    out.insert(out.end(), cm.begin(), cm.end());
    return out;
}

// ---------------------------------------------------------------------------
// Encoder-side candidate race.  When a block has record-transform candidates
// (qrecord / varrec) besides the plain CM stream, the candidate streams are
// coded progressively in eighths.  At 1/4, 1/2 and 3/4 of every stream the
// projected payload sizes are compared and clear losers stop; survivors finish
// and are compared exactly, as before.  The archive records only the winning
// method and its exact payload, so the decoder is unchanged.  Before this, an
// encode with one record candidate ran two complete CM passes.
// ---------------------------------------------------------------------------
#ifndef FUS_RACE
#define FUS_RACE 1
#endif
#ifndef FUS_RACE_M1
#define FUS_RACE_M1 0.20
#endif
#ifndef FUS_RACE_M2
#define FUS_RACE_M2 0.08
#endif
#ifndef FUS_RACE_M3
#define FUS_RACE_M3 0.03
#endif

class RaceCoder {
public:
    virtual ~RaceCoder() = default;
    virtual void advance(uint32_t to) = 0;
    virtual size_t emitted() const = 0;
    virtual std::vector<uint8_t> finish() = 0;
};

class FusionRaceCoder final : public RaceCoder {
public:
    FusionRaceCoder(const uint8_t *in, uint32_t len, int level, const DynDict *dict, uint16_t cm_bits,
                    int lr_shift, int apm_rate, const ModelGeom &geom, const NeuralLaneConfig &ncfg)
        : in_(in), len_(len), pred_(in, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg), enc_(out_) {
        out_.reserve(len + 64);
        pred_.enable_plaintext_lookahead(len);
    }
    void advance(uint32_t to) override {
        if (to > len_) to = len_;
        for (; pos_ < to; ++pos_) {
            pred_.start_byte(pos_);
            const uint8_t b = in_[pos_];
            encode_byte_dispatch(pred_, enc_, b);
            pred_.finish_byte(b);
        }
    }
    size_t emitted() const override { return out_.size(); }
    std::vector<uint8_t> finish() override {
        advance(len_);
        enc_.finish();
        return std::move(out_);
    }

private:
    const uint8_t *in_;
    uint32_t len_;
    uint32_t pos_ = 0;
    std::vector<uint8_t> out_;   // must precede enc_
    Predictor pred_;
    RangeEncoder enc_;
};

class CmxRaceCoder final : public RaceCoder {
public:
    CmxRaceCoder(const uint8_t *in, uint32_t len, const DynDict *dict, uint16_t cm_bits) : s_(in, len, dict, cm_bits) {}
    void advance(uint32_t to) override { s_.advance(to); }
    size_t emitted() const override { return s_.emitted(); }
    std::vector<uint8_t> finish() override { return s_.finish(); }

private:
    cmx::StreamEncoder s_;
};

static std::unique_ptr<RaceCoder> make_race_coder(const uint8_t *in, uint32_t len, int level,
                                                  const DynDict *dict, uint16_t cm_bits,
                                                  int lr_shift, int apm_rate,
                                                  const ModelGeom &geom, const NeuralLaneConfig &ncfg) {
    if (level == CMX_LEVEL) return std::make_unique<CmxRaceCoder>(in, len, dict, cm_bits);
    return std::make_unique<FusionRaceCoder>(in, len, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
}

static bool qrecord_candidate_stream(const uint8_t *in, uint32_t len,
                                     std::vector<uint8_t> &header, std::vector<uint8_t> &xfm) {
    const qrecord::Detected det = qrecord::detect(in, len);
    if (!det.stride) return false;
    if (!qrecord::build_transform(in, len, det, xfm) || xfm.empty() || xfm.size() > UINT32_MAX) return false;
    if (!qrecord::transform_entropy_gate(in, len, xfm.data(), xfm.size())) return false;
    header.reserve(16 + det.fields.size() * 24);
    qrecord::serialize_header(header, det, (uint32_t)xfm.size());
    return true;
}

static bool varrec_candidate_stream(const uint8_t *in, uint32_t len,
                                    std::vector<uint8_t> &header, std::vector<uint8_t> &xfm) {
    varrec::Detected det = varrec::detect(in, len);
    if (det.frames.empty()) return false;
    if (!varrec::build_transform(in, len, det, xfm) || xfm.empty() || xfm.size() > UINT32_MAX) return false;
    header.reserve(64 + det.ops.size() * 32);
    varrec::serialize_header(header, det, (uint32_t)xfm.size());
    return true;
}

struct RaceCandidate {
    uint8_t method = METHOD_CM;
    std::vector<uint8_t> header;
    std::vector<uint8_t> stream;   // unused for the plain CM candidate, which codes the block itself
    uint32_t stream_len = 0;
    std::unique_ptr<RaceCoder> coder;
    bool alive = true;
};

// Codes the plain CM stream plus every record candidate, abandoning clear
// losers early.  Returns finished payloads (header + CM) for the survivors;
// abandoned candidates come back empty with alive == false.
static void race_candidates(std::vector<RaceCandidate> &cands) {
    constexpr int STEPS = 8;
    for (int step = 1; step < STEPS; ++step) {
        size_t alive = 0;
        for (auto &c : cands) {
            if (!c.alive) continue;
            c.coder->advance((uint32_t)(((uint64_t)c.stream_len * (uint64_t)step) / STEPS));
            ++alive;
        }
        if (alive <= 1) break;
        if (step != 2 && step != 4 && step != 6) continue;
        const double margin = step == 2 ? FUS_RACE_M1 : (step == 4 ? FUS_RACE_M2 : FUS_RACE_M3);
        std::vector<double> est(cands.size(), 0.0);
        double best = -1.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (!cands[i].alive) continue;
            est[i] = (double)cands[i].coder->emitted() * STEPS / step + (double)cands[i].header.size();
            if (best < 0.0 || est[i] < best) best = est[i];
        }
        // Only the plain CM stream may be abandoned: a record transform
        // reorders fields, so its early prefix is not representative of its
        // total (numeric_table: qrecord looks worse at 1/4 and wins by 13%).
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cands[i].alive && cands[i].method == METHOD_CM && est[i] > best * (1.0 + margin)) {
                cands[i].alive = false;
                cands[i].coder.reset();
            }
        }
    }
}

static CompressedBlock compress_block_auto(const uint8_t *in, uint32_t len, int level,
                                           const DynDict *dict = nullptr, uint16_t cm_bits = 0,
                                           int lr_shift = 7, int apm_rate = 7,
                                           const ModelGeom &geom = ModelGeom{},
                                           const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
#if FUS_USE_RLESTORE
    const size_t rle_size = rle_encoded_size(in, len);

    // Dominant-run fast path.  The factor is deliberately strict: it recognizes
    // blocks whose exact run coding is tiny, while mixed literal/run data still
    // receives the full CM candidate and exact three-way comparison below.
    if (len >= 128 && rle_size * 16 + 32 < (size_t)len) {
        return CompressedBlock{METHOD_RLE, rle_encode(in, len)};
    }

    // White-noise fast path: exact storage cannot lose compression because the
    // strict entropy/uniformity test only latches when no exploitable byte or
    // first-order structure is measurable at all.
    if (looks_white_incompressible(in, len)) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(in, in + len)};
    }

    pipr_raster2d::Detection raster_det = raster_screen_out(in, len, dict != nullptr)
        ? pipr_raster2d::Detection{} : pipr_raster2d::detect_raster(in, len);
    std::vector<uint8_t> raster_payload;
    bool raster_ready = raster_det.valid &&
        pipr_raster2d::compress_raster(in, len, raster_det, raster_payload);
    // A strong raster lattice with a very large exact win over STORE is a
    // candidate after a short CM probe: the byte-oriented CM model does not exploit
    // two-dimensional 16-bit lattice structure.  Trying it first avoids a
    // doomed full-block CM encode on large medical/scientific rasters.  If
    // the raster win is weaker or the probe is ambiguous, retain exact
    // byte-for-byte method selection by falling through and comparing against
    // the completed CM payload below.
    if (raster_ready && raster_payload.size() * 20 < (size_t)len * 9) {
        uint32_t probe_len = std::min<uint32_t>(len, 8192);
        std::vector<uint8_t> cm_probe = compress_block(in, probe_len, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
        double raster_ratio = (double)raster_payload.size() / (double)len;
        double probe_ratio = (double)cm_probe.size() / (double)probe_len;
        if (raster_ratio + 0.03 < probe_ratio) {
            return CompressedBlock{METHOD_RASTER2D, std::move(raster_payload)};
        }
    }

#if FUS_RACE
    std::vector<RaceCandidate> cands(1);
    cands[0].method = METHOD_CM;
    cands[0].stream_len = len;
    {
        RaceCandidate c;
        c.method = METHOD_QRECORD;
        if (qrecord_candidate_stream(in, len, c.header, c.stream)) {
            c.stream_len = (uint32_t)c.stream.size();
            cands.push_back(std::move(c));
        }
    }
    {
        RaceCandidate c;
        c.method = METHOD_VARREC;
        if (varrec_candidate_stream(in, len, c.header, c.stream)) {
            c.stream_len = (uint32_t)c.stream.size();
            cands.push_back(std::move(c));
        }
    }
    for (auto &c : cands) {
        const uint8_t *src = (c.method == METHOD_CM) ? in : c.stream.data();
        c.coder = make_race_coder(src, c.stream_len, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    }
    if (cands.size() > 1) race_candidates(cands);
    std::vector<uint8_t> payloads[3];
    bool have[3] = {false, false, false};
    for (auto &c : cands) {
        if (!c.alive) continue;
        std::vector<uint8_t> cm = c.coder->finish();
        c.coder.reset();
        const int slot = c.method == METHOD_CM ? 0 : (c.method == METHOD_QRECORD ? 1 : 2);
        if (slot == 0) {
            payloads[0] = std::move(cm);
        } else {
            payloads[slot] = std::move(c.header);
            payloads[slot].insert(payloads[slot].end(), cm.begin(), cm.end());
        }
        have[slot] = true;
    }
    std::vector<uint8_t> best_payload;
    size_t best_size = SIZE_MAX;
    uint8_t best_method = METHOD_CM;
    if (have[0]) {
        best_payload = std::move(payloads[0]);
        best_size = best_payload.size();
    }
#else
    std::vector<uint8_t> best_payload = compress_block(in, len, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    size_t best_size = best_payload.size();
    uint8_t best_method = METHOD_CM;
#endif
    if ((size_t)len < best_size) {
        best_size = len;
        best_method = METHOD_STORE;
    }
    if (rle_size < best_size) {
        std::vector<uint8_t> rle = rle_encode(in, len);
        if (rle.size() < best_size) {
            best_size = rle.size();
            best_method = METHOD_RLE;
            best_payload = std::move(rle);
        }
    }
#if FUS_RACE
    if (have[1] && payloads[1].size() < best_size) {
        best_size = payloads[1].size();
        best_method = METHOD_QRECORD;
        best_payload = std::move(payloads[1]);
    }
    if (have[2] && payloads[2].size() < best_size) {
        best_size = payloads[2].size();
        best_method = METHOD_VARREC;
        best_payload = std::move(payloads[2]);
    }
#else
    std::vector<uint8_t> qr = compress_qrecord_candidate(in, len, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    if (!qr.empty() && qr.size() < best_size) {
        best_size = qr.size();
        best_method = METHOD_QRECORD;
        best_payload = std::move(qr);
    }
    std::vector<uint8_t> vr = compress_varrec_candidate(in, len, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    if (!vr.empty() && vr.size() < best_size) {
        best_size = vr.size();
        best_method = METHOD_VARREC;
        best_payload = std::move(vr);
    }
#endif
    if (!dict) {
        std::vector<uint8_t> rc = compress_reccm_candidate(in, len);
        if (!rc.empty() && rc.size() < best_size) {
            best_size = rc.size();
            best_method = METHOD_RECCM;
            best_payload = std::move(rc);
        }
    }
    if (raster_ready && raster_payload.size() < best_size) {
        best_size = raster_payload.size();
        best_method = METHOD_RASTER2D;
        best_payload = std::move(raster_payload);
    }
    if (best_method == METHOD_STORE) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(in, in + len)};
    }
    return CompressedBlock{best_method, std::move(best_payload)};
#else
    return CompressedBlock{METHOD_CM, compress_block(in, len, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg)};
#endif
}

static bool decompress_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int level,
                             const DynDict *dict = nullptr, uint16_t cm_bits = 0,
                             int lr_shift = 7, int apm_rate = 7,
                             const ModelGeom &geom = ModelGeom{},
                             const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    if ((!in && in_len) || (!out && raw_len) || in_len < RangeDecoder::MIN_STREAM_BYTES) return false;
    if (level == CMX_LEVEL) return cmx::decode(in, in_len, out, raw_len, dict, cm_bits);
    auto pred_owner = std::make_unique<Predictor>(out, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    Predictor &pred = *pred_owner;
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        if (dec.eof_error()) return false;
        pred.start_byte(pos);
        uint8_t b = decode_byte_dispatch(pred, dec);
        out[pos] = b;
        pred.finish_byte(b);
    }
    return dec.finished_exactly();
}

static bool decompress_qrecord_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len,
                                     int level, const DynDict *dict, uint16_t cm_bits,
                                     int lr_shift, int apm_rate,
                                     const ModelGeom &geom = ModelGeom{},
                                     const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    qrecord::PayloadInfo info;
    if (!qrecord::parse_header(in, in_len, info) || info.header_len >= in_len) return false;
    if (info.base >= raw_len || info.stride < qrecord::MIN_STRIDE || info.stride > qrecord::MAX_STRIDE) return false;
    const uint64_t max_xfm = (uint64_t)raw_len * 6 + 4096;
    if (info.xfm_len == 0 || (uint64_t)info.xfm_len > max_xfm) return false;
    std::vector<uint8_t> xfm(info.xfm_len);
    if (!decompress_block(in + info.header_len, in_len - info.header_len, xfm.data(), info.xfm_len,
                          level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg)) return false;
    return qrecord::inverse_transform(xfm.data(), xfm.size(), raw_len, info.stride, info.base,
                                      info.fields, out);
}

static bool decompress_varrec_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len,
                                    int level, const DynDict *dict, uint16_t cm_bits,
                                    int lr_shift, int apm_rate,
                                    const ModelGeom &geom = ModelGeom{},
                                    const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    varrec::PayloadInfo info;
    if (!varrec::parse_header(in, in_len, info) || info.header_len >= in_len) return false;
    const uint64_t max_xfm = (uint64_t)raw_len * 8 + 8192;
    if (info.xfm_len == 0 || (uint64_t)info.xfm_len > max_xfm) return false;
    std::vector<uint8_t> xfm(info.xfm_len);
    if (!decompress_block(in + info.header_len, in_len - info.header_len, xfm.data(), info.xfm_len,
                          level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg)) return false;
    return varrec::inverse_transform(xfm.data(), xfm.size(), raw_len, info, out);
}

static std::vector<uint8_t> compress_block_capture(const uint8_t *in, uint32_t len, int level,
                                                   const DynDict *dict, uint16_t cm_bits,
                                                   int lr_shift, int apm_rate,
                                                   std::unique_ptr<Predictor> &trained,
                                                   const ModelGeom &geom = ModelGeom{},
                                                   const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    std::vector<uint8_t> out;
    out.reserve(len / 4 + 64);
    trained = std::make_unique<Predictor>(in, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    Predictor &pred = *trained;
    pred.enable_plaintext_lookahead(len);
    RangeEncoder enc(out);
    for (uint32_t pos = 0; pos < len; ++pos) {
        pred.start_byte(pos);
        encode_byte_dispatch(pred, enc, in[pos]);
        pred.finish_byte(in[pos]);
    }
    enc.finish();
    return out;
}

static std::vector<uint8_t> compress_block_seeded(const uint8_t *seed, uint32_t seed_len,
                                                  const uint8_t *blk, uint32_t blk_len,
                                                  const Predictor &seed_pred, SeedMode mode) {
    size_t total_len = (size_t)seed_len + blk_len;
    std::unique_ptr<uint8_t[]> work_owner(new uint8_t[total_len]);
    uint8_t *work = work_owner.get();
    std::memcpy(work, seed, seed_len);
    std::memcpy(work + seed_len, blk, blk_len);

    Predictor pred(seed_pred);
    pred.rebind_seeded_buffer(work, mode == SeedMode::Full);

    std::vector<uint8_t> out;
    out.reserve(blk_len / 4 + 64);
    RangeEncoder enc(out);
    for (uint32_t i = 0; i < blk_len; ++i) {
        uint32_t pos = seed_len + i;
        pred.start_byte(pos);
        encode_byte_dispatch(pred, enc, blk[i]);
        pred.finish_byte(blk[i]);
    }
    enc.finish();
    return out;
}

static CompressedBlock compress_block_seeded_auto(const uint8_t *seed, uint32_t seed_len,
                                                  const uint8_t *blk, uint32_t blk_len,
                                                  const Predictor &seed_pred, SeedMode mode,
                                                  const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
#if FUS_USE_RLESTORE
    const size_t rle_size = rle_encoded_size(blk, blk_len);
    if (blk_len >= 128 && rle_size * 16 + 32 < (size_t)blk_len) {
        return CompressedBlock{METHOD_RLE, rle_encode(blk, blk_len)};
    }
    if (looks_white_incompressible(blk, blk_len)) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(blk, blk + blk_len)};
    }

    pipr_raster2d::Detection raster_det = raster_screen_out(blk, blk_len, seed_pred.has_dict())
        ? pipr_raster2d::Detection{} : pipr_raster2d::detect_raster(blk, blk_len);
    std::vector<uint8_t> raster_payload;
    bool raster_ready = raster_det.valid &&
        pipr_raster2d::compress_raster(blk, blk_len, raster_det, raster_payload);
    if (raster_ready && raster_payload.size() * 20 < (size_t)blk_len * 9) {
        uint32_t probe_len = std::min<uint32_t>(blk_len, 8192);
        std::vector<uint8_t> cm_probe = compress_block_seeded(seed, seed_len, blk, probe_len, seed_pred, mode);
        double raster_ratio = (double)raster_payload.size() / (double)blk_len;
        double probe_ratio = (double)cm_probe.size() / (double)probe_len;
        if (raster_ratio + 0.03 < probe_ratio) {
            return CompressedBlock{METHOD_RASTER2D, std::move(raster_payload)};
        }
    }

    std::vector<uint8_t> best_payload = compress_block_seeded(seed, seed_len, blk, blk_len, seed_pred, mode);
    size_t best_size = best_payload.size();
    uint8_t best_method = METHOD_CM;
    if ((size_t)blk_len < best_size) {
        best_size = blk_len;
        best_method = METHOD_STORE;
    }
    if (rle_size < best_size) {
        std::vector<uint8_t> rle = rle_encode(blk, blk_len);
        if (rle.size() < best_size) {
            best_size = rle.size();
            best_method = METHOD_RLE;
            best_payload = std::move(rle);
        }
    }
    std::vector<uint8_t> qr = compress_qrecord_candidate(blk, blk_len, 0, nullptr, 0, 7, 7, ModelGeom{}, ncfg);
    if (!qr.empty() && qr.size() < best_size) {
        best_size = qr.size();
        best_method = METHOD_QRECORD;
        best_payload = std::move(qr);
    }
    std::vector<uint8_t> vr = compress_varrec_candidate(blk, blk_len, 0, nullptr, 0, 7, 7, ModelGeom{}, ncfg);
    if (!vr.empty() && vr.size() < best_size) {
        best_size = vr.size();
        best_method = METHOD_VARREC;
        best_payload = std::move(vr);
    }
    {
        std::vector<uint8_t> rc = compress_reccm_candidate(blk, blk_len);
        if (!rc.empty() && rc.size() < best_size) {
            best_size = rc.size();
            best_method = METHOD_RECCM;
            best_payload = std::move(rc);
        }
    }
    if (raster_ready && raster_payload.size() < best_size) {
        best_size = raster_payload.size();
        best_method = METHOD_RASTER2D;
        best_payload = std::move(raster_payload);
    }
    if (best_method == METHOD_STORE) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(blk, blk + blk_len)};
    }
    return CompressedBlock{best_method, std::move(best_payload)};
#else
    return CompressedBlock{METHOD_CM, compress_block_seeded(seed, seed_len, blk, blk_len, seed_pred, mode)};
#endif
}


static std::vector<uint8_t> compress_block_seeded_global(const uint8_t *stream,
                                                         uint32_t blk_off, uint32_t blk_len,
                                                         uint32_t warm_begin, uint32_t warm_end,
                                                         const Predictor &seed_pred, SeedMode mode) {
    // Logical causal worker stream: the decode-visible prefix followed directly
    // by this block.  Same-wave bytes are deliberately absent, exactly as they
    // are absent (not yet decoded) in parallel decode.
    const size_t total_len = (size_t)warm_end + blk_len;
    std::unique_ptr<uint8_t[]> work_owner(new uint8_t[total_len]);
    uint8_t *work = work_owner.get();
    std::memcpy(work, stream, warm_end);
    std::memcpy(work + warm_end, stream + blk_off, blk_len);

    Predictor pred(seed_pred);
    pred.rebind_seeded_buffer(work, mode == SeedMode::Full);
    if (warm_end > warm_begin) pred.warm_byte_indexes(warm_begin, warm_end);

    std::vector<uint8_t> out;
    out.reserve(blk_len / 4 + 64);
    RangeEncoder enc(out);
    for (uint32_t i = 0; i < blk_len; ++i) {
        const uint32_t pos = warm_end + i;
        pred.start_byte(pos);
        encode_byte_dispatch(pred, enc, stream[blk_off + i]);
        pred.finish_byte(stream[blk_off + i]);
    }
    enc.finish();
    return out;
}

static CompressedBlock compress_block_seeded_global_auto(const uint8_t *stream,
                                                         uint32_t blk_off, uint32_t blk_len,
                                                         uint32_t warm_begin, uint32_t warm_end,
                                                         const Predictor &seed_pred, SeedMode mode,
                                                         const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
#if FUS_USE_RLESTORE
    const uint8_t *blk = stream + blk_off;
    const size_t rle_size = rle_encoded_size(blk, blk_len);
    if (blk_len >= 128 && rle_size * 16 + 32 < (size_t)blk_len) {
        return CompressedBlock{METHOD_RLE, rle_encode(blk, blk_len)};
    }
    if (looks_white_incompressible(blk, blk_len)) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(blk, blk + blk_len)};
    }

    pipr_raster2d::Detection raster_det = raster_screen_out(blk, blk_len, seed_pred.has_dict())
        ? pipr_raster2d::Detection{} : pipr_raster2d::detect_raster(blk, blk_len);
    std::vector<uint8_t> raster_payload;
    bool raster_ready = raster_det.valid &&
        pipr_raster2d::compress_raster(blk, blk_len, raster_det, raster_payload);
    if (raster_ready && raster_payload.size() * 20 < (size_t)blk_len * 9) {
        uint32_t probe_len = std::min<uint32_t>(blk_len, 8192);
        std::vector<uint8_t> cm_probe = compress_block_seeded_global(
            stream, blk_off, probe_len, warm_begin, warm_end, seed_pred, mode);
        double raster_ratio = (double)raster_payload.size() / (double)blk_len;
        double probe_ratio = (double)cm_probe.size() / (double)probe_len;
        if (raster_ratio + 0.03 < probe_ratio) {
            return CompressedBlock{METHOD_RASTER2D, std::move(raster_payload)};
        }
    }

    std::vector<uint8_t> best_payload = compress_block_seeded_global(
        stream, blk_off, blk_len, warm_begin, warm_end, seed_pred, mode);
    size_t best_size = best_payload.size();
    uint8_t best_method = METHOD_CM;
    if ((size_t)blk_len < best_size) {
        best_size = blk_len;
        best_method = METHOD_STORE;
    }
    if (rle_size < best_size) {
        std::vector<uint8_t> rle = rle_encode(blk, blk_len);
        if (rle.size() < best_size) {
            best_size = rle.size();
            best_method = METHOD_RLE;
            best_payload = std::move(rle);
        }
    }
    std::vector<uint8_t> qr = compress_qrecord_candidate(blk, blk_len, 0, nullptr, 0, 7, 7, ModelGeom{}, ncfg);
    if (!qr.empty() && qr.size() < best_size) {
        best_size = qr.size();
        best_method = METHOD_QRECORD;
        best_payload = std::move(qr);
    }
    std::vector<uint8_t> vr = compress_varrec_candidate(blk, blk_len, 0, nullptr, 0, 7, 7, ModelGeom{}, ncfg);
    if (!vr.empty() && vr.size() < best_size) {
        best_size = vr.size();
        best_method = METHOD_VARREC;
        best_payload = std::move(vr);
    }
    {
        std::vector<uint8_t> rc = compress_reccm_candidate(blk, blk_len);
        if (!rc.empty() && rc.size() < best_size) {
            best_size = rc.size();
            best_method = METHOD_RECCM;
            best_payload = std::move(rc);
        }
    }
    if (raster_ready && raster_payload.size() < best_size) {
        best_size = raster_payload.size();
        best_method = METHOD_RASTER2D;
        best_payload = std::move(raster_payload);
    }
    if (best_method == METHOD_STORE) {
        return CompressedBlock{METHOD_STORE, std::vector<uint8_t>(blk, blk + blk_len)};
    }
    return CompressedBlock{best_method, std::move(best_payload)};
#else
    return CompressedBlock{METHOD_CM, compress_block_seeded_global(
        stream, blk_off, blk_len, warm_begin, warm_end, seed_pred, mode)};
#endif
}

static bool decompress_block_seeded_global(const uint8_t *in, size_t in_len,
                                           uint8_t *stream,
                                           uint32_t blk_off, uint32_t blk_len,
                                           uint32_t warm_begin, uint32_t warm_end,
                                           const Predictor &seed_pred, SeedMode mode) {
    if ((!in && in_len) || (!stream && (blk_len || warm_end)) ||
        in_len < RangeDecoder::MIN_STREAM_BYTES) return false;
    const size_t total_len = (size_t)warm_end + blk_len;
    std::unique_ptr<uint8_t[]> work_owner(new uint8_t[total_len]);
    uint8_t *work = work_owner.get();
    std::memcpy(work, stream, warm_end);

    auto pred_owner = std::make_unique<Predictor>(seed_pred);
    Predictor &pred = *pred_owner;
    pred.rebind_seeded_buffer(work, mode == SeedMode::Full);
    if (warm_end > warm_begin) pred.warm_byte_indexes(warm_begin, warm_end);

    RangeDecoder dec(in, in_len);
    for (uint32_t i = 0; i < blk_len; ++i) {
        if (dec.eof_error()) return false;
        const uint32_t pos = warm_end + i;
        pred.start_byte(pos);
        const uint8_t b = decode_byte_dispatch(pred, dec);
        work[pos] = b;
        stream[blk_off + i] = b;
        pred.finish_byte(b);
    }
    return dec.finished_exactly();
}

static std::vector<uint8_t> compress_block_seeded_continuous_capture(const uint8_t *stream,
                                                                    uint32_t blk_off, uint32_t blk_len,
                                                                    const Predictor &seed_pred, SeedMode mode,
                                                                    std::unique_ptr<Predictor> &trained) {
    trained = std::make_unique<Predictor>(seed_pred);
    trained->rebind_seeded_buffer(stream, mode == SeedMode::Full);
    Predictor &pred = *trained;

    std::vector<uint8_t> out;
    out.reserve(blk_len / 4 + 64);
    RangeEncoder enc(out);
    for (uint32_t i = 0; i < blk_len; ++i) {
        const uint32_t pos = blk_off + i;
        pred.start_byte(pos);
        encode_byte_dispatch(pred, enc, stream[pos]);
        pred.finish_byte(stream[pos]);
    }
    enc.finish();
    return out;
}

static bool decompress_block_seeded_continuous_capture(const uint8_t *in, size_t in_len,
                                                       uint8_t *stream,
                                                       uint32_t blk_off, uint32_t blk_len,
                                                       const Predictor &seed_pred, SeedMode mode,
                                                       std::unique_ptr<Predictor> &trained) {
    if ((!in && in_len) || (!stream && (blk_len || blk_off)) ||
        in_len < RangeDecoder::MIN_STREAM_BYTES) return false;
    trained = std::make_unique<Predictor>(seed_pred);
    trained->rebind_seeded_buffer(stream, mode == SeedMode::Full);
    Predictor &pred = *trained;

    RangeDecoder dec(in, in_len);
    for (uint32_t i = 0; i < blk_len; ++i) {
        if (dec.eof_error()) return false;
        const uint32_t pos = blk_off + i;
        pred.start_byte(pos);
        const uint8_t b = decode_byte_dispatch(pred, dec);
        stream[pos] = b;
        pred.finish_byte(b);
    }
    return dec.finished_exactly();
}

static bool decompress_block_capture(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len,
                                     int level, const DynDict *dict, uint16_t cm_bits,
                                     int lr_shift, int apm_rate,
                                     std::unique_ptr<Predictor> &trained,
                                     const ModelGeom &geom = ModelGeom{},
                                     const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    if ((!in && in_len) || (!out && raw_len) || in_len < RangeDecoder::MIN_STREAM_BYTES) return false;
    trained = std::make_unique<Predictor>(out, level, dict, cm_bits, lr_shift, apm_rate, geom, ncfg);
    Predictor &pred = *trained;
    RangeDecoder dec(in, in_len);
    for (uint32_t pos = 0; pos < raw_len; ++pos) {
        if (dec.eof_error()) return false;
        pred.start_byte(pos);
        uint8_t b = decode_byte_dispatch(pred, dec);
        out[pos] = b;
        pred.finish_byte(b);
    }
    return dec.finished_exactly();
}

static bool decompress_block_seeded(const uint8_t *seed, uint32_t seed_len,
                                    const uint8_t *in, size_t in_len,
                                    uint8_t *out, uint32_t blk_len,
                                    const Predictor &seed_pred, SeedMode mode) {
    if ((!seed && seed_len) || (!in && in_len) || (!out && blk_len) ||
        in_len < RangeDecoder::MIN_STREAM_BYTES) return false;
    size_t total_len = (size_t)seed_len + blk_len;
    std::unique_ptr<uint8_t[]> work_owner(new uint8_t[total_len]);
    uint8_t *work = work_owner.get();
    std::memcpy(work, seed, seed_len);

    auto pred_owner = std::make_unique<Predictor>(seed_pred);
    Predictor &pred = *pred_owner;
    pred.rebind_seeded_buffer(work, mode == SeedMode::Full);

    RangeDecoder dec(in, in_len);
    for (uint32_t i = 0; i < blk_len; ++i) {
        if (dec.eof_error()) return false;
        uint32_t pos = seed_len + i;
        pred.start_byte(pos);
        uint8_t b = decode_byte_dispatch(pred, dec);
        work[pos] = b;
        out[i] = b;
        pred.finish_byte(b);
    }
    return dec.finished_exactly();
}


// ---------------------------------------------------------------------------
// Serialization helpers
// ---------------------------------------------------------------------------
static void write_u16(std::vector<uint8_t> &buf, uint16_t v) {
    buf.push_back((uint8_t)(v & 0xFF));
    buf.push_back((uint8_t)(v >> 8));
}
static void write_u32(std::vector<uint8_t> &buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
static void write_u64(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
[[maybe_unused]] static void write_uvar(std::vector<uint8_t> &buf, uint64_t v) {
    while (v >= 128) { buf.push_back((uint8_t)((v & 127u) | 128u)); v >>= 7; }
    buf.push_back((uint8_t)v);
}

static uint16_t read_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)p[i] << (i * 8);
    return v;
}
static uint64_t read_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (i * 8);
    return v;
}
static void write_varint(std::vector<uint8_t> &buf, uint32_t v) {
    while (v >= 0x80u) {
        buf.push_back((uint8_t)((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    buf.push_back((uint8_t)v);
}
static bool read_varint(const uint8_t *p, size_t len, size_t &off, uint32_t &out) {
    uint32_t v = 0;
    int shift = 0;
    while (off < len) {
        uint8_t b = p[off++];
        v |= (uint32_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) { out = v; return true; }
        shift += 7;
        if (shift > 28) return false;
    }
    return false;
}


// ---------------------------------------------------------------------------
// NCTR causal semantic coder
// ---------------------------------------------------------------------------
//
// The byte-oriented NCTR logical format is intentionally simple, but the
// entropy coder does not treat it as an opaque byte string in Stage B.  Token
// control bytes and literal/output bytes are coded while the predictor's raw
// byte-context window is primed with the causal cross-member uncompressed
// output history.  Those virtual bytes are never serialized; encoder and
// decoder update the same 32 KiB causal ring after every literal/stored byte
// and after each fully decoded match control tuple.

#ifndef NCTR_VIRT_BYTES
#define NCTR_VIRT_BYTES 12
#endif
#ifndef NCTR_VIRT_CONTROL_SALT
#define NCTR_VIRT_CONTROL_SALT 1
#endif
#ifndef NCTR_PNG_ROW_CONTEXT
#define NCTR_PNG_ROW_CONTEXT 1
#endif
#ifndef NCTR_CONTROL_FEATURES
#define NCTR_CONTROL_FEATURES 1
#endif
#ifndef NCTR_CONTROL_VIRT_BYTES
#define NCTR_CONTROL_VIRT_BYTES 4
#endif

enum class NctrByteClass : uint8_t {
    Residual,
    Metadata,
    TokenControl,
    TypeControl,
    LengthControl,
    DistanceControl,
    LiteralOutput,
    StoredOutput,
    ExtraBits,
    PackedBits,
};

struct NctrVirtualHistory {
    std::array<uint8_t, 32768> ring{};
    uint64_t pos = 0;

    inline void append(uint8_t b) noexcept {
        ring[pos & 32767u] = b;
        ++pos;
    }
    inline void copy_match(uint32_t len, uint32_t dist) {
        if (dist == 0 || dist > pos || dist > 32768) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR virtual match exceeds causal output history");
        }
        for (uint32_t i = 0; i < len; ++i) {
            uint8_t b = ring[(pos - dist) & 32767u];
            append(b);
        }
    }
    inline uint8_t byte_back(uint64_t back) const noexcept {
        return ring[(pos - back) & 32767u];
    }
};

static inline bool nctr_uses_virtual_context(NctrByteClass cls) noexcept {
    return cls == NctrByteClass::TokenControl ||
           cls == NctrByteClass::TypeControl ||
           cls == NctrByteClass::LengthControl ||
           cls == NctrByteClass::DistanceControl ||
           cls == NctrByteClass::LiteralOutput ||
           cls == NctrByteClass::StoredOutput;
}

class NctrEncoderIo {
public:
    NctrEncoderIo(uint8_t *work, size_t work_size, int level, bool use_virtual,
                  std::vector<uint8_t> &compressed, const NeuralLaneConfig &ncfg = NeuralLaneConfig())
        : work_(work), work_size_(work_size), use_virtual_(use_virtual),
          pred_(work, level, nullptr, 0, 7, 7, ModelGeom{}, ncfg), enc_(compressed) {}

    inline uint8_t transfer(uint8_t v, NctrByteClass cls) {
        if (pos_ >= work_size_) throw nctr::Error(nctr::ErrorKind::Resource, "NCTR logical stream position overflow");
        std::array<uint8_t, NCTR_VIRT_BYTES> saved{};
        size_t primed = 0;
        if (use_virtual_ && nctr_uses_virtual_context(cls)) primed = prime_virtual(saved, cls);
        pred_.start_byte((uint32_t)pos_);
        encode_byte_dispatch(pred_, enc_, v);
#ifdef PIPR_COST_DUMP
        cost_dump_rec((uint32_t)pos_, (uint8_t)cls);
#endif
        work_[pos_] = v;
        pred_.finish_byte(v);
        if (primed) std::memcpy(work_ + pos_ - primed, saved.data(), primed);
        if (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput) {
            virt_.append(v);
            ++member_rel_pos_;
        }
#if NCTR_CONTROL_FEATURES
        if (cls == NctrByteClass::TypeControl) last_type_control_ = v;
        else if (cls == NctrByteClass::LengthControl) { last_len_control_ = v; current_len_control_ = v; }
        else if (cls == NctrByteClass::DistanceControl) last_dist_control_ = v;
#endif
        ++pos_;
        return v;
    }

    inline void complete_match(uint32_t len, uint32_t dist) {
        if ((uint64_t)len > member_expected_size_ - std::min(member_rel_pos_, member_expected_size_)) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member output exceeds declared size");
        }
        virt_.copy_match(len, dist);
        member_rel_pos_ += len;
    }

    inline void begin_member(uint32_t row_stride, uint64_t expected_size) {
        current_row_stride_ = row_stride;
        member_rel_pos_ = 0;
        member_expected_size_ = expected_size;
    }

    inline void end_member() {
        if (member_rel_pos_ != member_expected_size_) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member output position mismatch");
        }
        current_row_stride_ = 0;
        member_rel_pos_ = 0;
        member_expected_size_ = 0;
    }

    inline void transfer_bits(uint32_t v, unsigned width) {
        for (unsigned i = 0; i < width; ++i) enc_.encode((int)((v >> i) & 1u), 32768);
    }

    // Palette-index raster coded by the dedicated 2D model (not part of the
    // byte-context stream, so pos_ does not advance).
    inline void transfer_plane(const uint8_t *pix, uint32_t w, uint32_t h, const uint8_t *pal, uint32_t pal_n) {
        if (!pix_) pix_ = std::make_unique<pipr_idximg::PixelModel>();
        pipr_idximg::PaletteOrder ord;
        ord.build(pal, pal_n);
        pix_->begin_image(w, h, ord.n ? ord.pal : nullptr, ord.n);
        const size_t n = (size_t)w * h;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t v = ord.rank[pix[i]];
            for (int b = 7; b >= 0; --b) {
                const int bit = (v >> b) & 1;
                enc_.encode(bit, pix_->predict());
                pix_->update(bit);
            }
#ifdef PIPR_COST_DUMP
            cost_dump_rec(0xffffffffu, 10);
#endif
        }
    }

    void finish() { enc_.finish(); }
    size_t pos() const noexcept { return pos_; }

private:
    inline size_t prime_virtual(std::array<uint8_t, NCTR_VIRT_BYTES> &saved, NctrByteClass cls) noexcept {
        uint64_t virt_limit = (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput)
                              ? (uint64_t)NCTR_VIRT_BYTES : (uint64_t)NCTR_CONTROL_VIRT_BYTES;
        uint64_t n64 = std::min<uint64_t>(virt_limit, std::min<uint64_t>(pos_, virt_.pos));
        size_t n = (size_t)n64;
        bool use_row = NCTR_PNG_ROW_CONTEXT &&
                       (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput) &&
                       current_row_stride_ > 1 && current_row_stride_ <= 32768 &&
                       member_rel_pos_ >= current_row_stride_ && n >= 2;
        for (size_t i = 0; i < n; ++i) saved[i] = work_[pos_ - n + i];
        if (use_row) {
            work_[pos_ - n] = virt_.byte_back(current_row_stride_);
            for (size_t i = 1; i < n; ++i) work_[pos_ - n + i] = virt_.byte_back(n - i);
        } else {
            for (size_t i = 0; i < n; ++i) work_[pos_ - n + i] = virt_.byte_back(n - i);
        }
#if NCTR_CONTROL_FEATURES
        if (n >= 2 && cls == NctrByteClass::TypeControl) {
            work_[pos_ - n] = last_type_control_ == 255 ? 0 : (uint8_t)(last_type_control_ + 1);
        } else if (n >= 2 && cls == NctrByteClass::LengthControl) {
            work_[pos_ - n] = last_len_control_ == 255 ? 0 : (uint8_t)(last_len_control_ + 1);
        } else if (n >= 2 && cls == NctrByteClass::DistanceControl) {
            work_[pos_ - n] = current_len_control_ == 255 ? 0 : (uint8_t)(current_len_control_ + 1);
            if (n >= 3) work_[pos_ - n + 1] = last_dist_control_ == 255 ? 0 : (uint8_t)(last_dist_control_ + 1);
            if (n >= 4) {
                auto bits32 = [](uint64_t x) {
                    unsigned b = 0;
                    while (x) { ++b; x >>= 1; }
                    return b;
                };
                uint64_t md = std::min<uint64_t>(member_rel_pos_, 32768);
                uint64_t rem = std::min<uint64_t>(member_expected_size_, 32768);
                work_[pos_ - n + 2] = (uint8_t)((bits32(md) << 4) | std::min<unsigned>(bits32(rem), 15));
            }
        }
#endif
#if NCTR_VIRT_CONTROL_SALT
        if (n) {
            if (cls == NctrByteClass::TypeControl) work_[pos_ - 1] ^= 0x5a;
            else if (cls == NctrByteClass::LengthControl) work_[pos_ - 1] ^= 0xa5;
            else if (cls == NctrByteClass::DistanceControl) work_[pos_ - 1] ^= 0xc3;
            else if (cls == NctrByteClass::TokenControl) work_[pos_ - 1] ^= 0x5a;
        }
#endif
        return n;
    }

    uint8_t *work_;
    size_t work_size_;
    bool use_virtual_;
    size_t pos_ = 0;
    NctrVirtualHistory virt_;
    uint32_t current_row_stride_ = 0;
    uint64_t member_rel_pos_ = 0;
    uint64_t member_expected_size_ = 0;
    uint8_t last_type_control_ = 255;
    uint8_t last_len_control_ = 255;
    uint8_t last_dist_control_ = 255;
    uint8_t current_len_control_ = 255;
    Predictor pred_;
    RangeEncoder enc_;
    std::unique_ptr<pipr_idximg::PixelModel> pix_;
};

class NctrDecoderIo {
public:
    NctrDecoderIo(uint8_t *work, size_t work_size, int level, bool use_virtual,
                  const uint8_t *compressed, size_t compressed_size,
                  const NeuralLaneConfig &ncfg = NeuralLaneConfig())
        : work_(work), work_size_(work_size), use_virtual_(use_virtual),
          pred_(work, level, nullptr, 0, 7, 7, ModelGeom{}, ncfg), dec_(compressed, compressed_size) {}

    inline uint8_t transfer(uint8_t, NctrByteClass cls) {
        if (pos_ >= work_size_) throw nctr::Error(nctr::ErrorKind::Resource, "NCTR logical stream position overflow");
        std::array<uint8_t, NCTR_VIRT_BYTES> saved{};
        size_t primed = 0;
        if (use_virtual_ && nctr_uses_virtual_context(cls)) primed = prime_virtual(saved, cls);
        pred_.start_byte((uint32_t)pos_);
        uint8_t b = decode_byte_dispatch(pred_, dec_);
        work_[pos_] = b;
        pred_.finish_byte(b);
        if (primed) std::memcpy(work_ + pos_ - primed, saved.data(), primed);
        if (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput) {
            virt_.append(b);
            ++member_rel_pos_;
        }
#if NCTR_CONTROL_FEATURES
        if (cls == NctrByteClass::TypeControl) last_type_control_ = b;
        else if (cls == NctrByteClass::LengthControl) { last_len_control_ = b; current_len_control_ = b; }
        else if (cls == NctrByteClass::DistanceControl) last_dist_control_ = b;
#endif
        ++pos_;
        return b;
    }

    inline void complete_match(uint32_t len, uint32_t dist) {
        if ((uint64_t)len > member_expected_size_ - std::min(member_rel_pos_, member_expected_size_)) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member output exceeds declared size");
        }
        virt_.copy_match(len, dist);
        member_rel_pos_ += len;
    }

    inline void begin_member(uint32_t row_stride, uint64_t expected_size) {
        current_row_stride_ = row_stride;
        member_rel_pos_ = 0;
        member_expected_size_ = expected_size;
    }

    inline void end_member() {
        if (member_rel_pos_ != member_expected_size_) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member output position mismatch");
        }
        current_row_stride_ = 0;
        member_rel_pos_ = 0;
        member_expected_size_ = 0;
    }

    inline uint32_t transfer_bits(unsigned width) {
        uint32_t v = 0;
        for (unsigned i = 0; i < width; ++i) v |= (uint32_t)dec_.decode(32768) << i;
        return v;
    }

    inline void transfer_plane(uint8_t *out, uint32_t w, uint32_t h, const uint8_t *pal, uint32_t pal_n) {
        if (!pix_) pix_ = std::make_unique<pipr_idximg::PixelModel>();
        pipr_idximg::PaletteOrder ord;
        ord.build(pal, pal_n);
        pix_->begin_image(w, h, ord.n ? ord.pal : nullptr, ord.n);
        const size_t n = (size_t)w * h;
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = 0;
            for (int b = 0; b < 8; ++b) {
                const int bit = dec_.decode(pix_->predict());
                pix_->update(bit);
                v = (v << 1) | (uint32_t)bit;
            }
            out[i] = ord.back[v];
        }
    }

    size_t pos() const noexcept { return pos_; }

private:
    inline size_t prime_virtual(std::array<uint8_t, NCTR_VIRT_BYTES> &saved, NctrByteClass cls) noexcept {
        uint64_t virt_limit = (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput)
                              ? (uint64_t)NCTR_VIRT_BYTES : (uint64_t)NCTR_CONTROL_VIRT_BYTES;
        uint64_t n64 = std::min<uint64_t>(virt_limit, std::min<uint64_t>(pos_, virt_.pos));
        size_t n = (size_t)n64;
        bool use_row = NCTR_PNG_ROW_CONTEXT &&
                       (cls == NctrByteClass::LiteralOutput || cls == NctrByteClass::StoredOutput) &&
                       current_row_stride_ > 1 && current_row_stride_ <= 32768 &&
                       member_rel_pos_ >= current_row_stride_ && n >= 2;
        for (size_t i = 0; i < n; ++i) saved[i] = work_[pos_ - n + i];
        if (use_row) {
            work_[pos_ - n] = virt_.byte_back(current_row_stride_);
            for (size_t i = 1; i < n; ++i) work_[pos_ - n + i] = virt_.byte_back(n - i);
        } else {
            for (size_t i = 0; i < n; ++i) work_[pos_ - n + i] = virt_.byte_back(n - i);
        }
#if NCTR_CONTROL_FEATURES
        if (n >= 2 && cls == NctrByteClass::TypeControl) {
            work_[pos_ - n] = last_type_control_ == 255 ? 0 : (uint8_t)(last_type_control_ + 1);
        } else if (n >= 2 && cls == NctrByteClass::LengthControl) {
            work_[pos_ - n] = last_len_control_ == 255 ? 0 : (uint8_t)(last_len_control_ + 1);
        } else if (n >= 2 && cls == NctrByteClass::DistanceControl) {
            work_[pos_ - n] = current_len_control_ == 255 ? 0 : (uint8_t)(current_len_control_ + 1);
            if (n >= 3) work_[pos_ - n + 1] = last_dist_control_ == 255 ? 0 : (uint8_t)(last_dist_control_ + 1);
            if (n >= 4) {
                auto bits32 = [](uint64_t x) {
                    unsigned b = 0;
                    while (x) { ++b; x >>= 1; }
                    return b;
                };
                uint64_t md = std::min<uint64_t>(member_rel_pos_, 32768);
                uint64_t rem = std::min<uint64_t>(member_expected_size_, 32768);
                work_[pos_ - n + 2] = (uint8_t)((bits32(md) << 4) | std::min<unsigned>(bits32(rem), 15));
            }
        }
#endif
#if NCTR_VIRT_CONTROL_SALT
        if (n) {
            if (cls == NctrByteClass::TypeControl) work_[pos_ - 1] ^= 0x5a;
            else if (cls == NctrByteClass::LengthControl) work_[pos_ - 1] ^= 0xa5;
            else if (cls == NctrByteClass::DistanceControl) work_[pos_ - 1] ^= 0xc3;
            else if (cls == NctrByteClass::TokenControl) work_[pos_ - 1] ^= 0x5a;
        }
#endif
        return n;
    }

    uint8_t *work_;
    size_t work_size_;
    bool use_virtual_;
    size_t pos_ = 0;
    NctrVirtualHistory virt_;
    uint32_t current_row_stride_ = 0;
    uint64_t member_rel_pos_ = 0;
    uint64_t member_expected_size_ = 0;
    uint8_t last_type_control_ = 255;
    uint8_t last_len_control_ = 255;
    uint8_t last_dist_control_ = 255;
    uint8_t current_len_control_ = 255;
    Predictor pred_;
    RangeDecoder dec_;
    std::unique_ptr<pipr_idximg::PixelModel> pix_;
};

static inline void nctr_emit_byte(NctrEncoderIo &io, uint8_t b, NctrByteClass cls) {
    (void)io.transfer(b, cls);
}

static inline void nctr_emit_uv(NctrEncoderIo &io, uint64_t v, NctrByteClass cls) {
    while (v >= 128) {
        nctr_emit_byte(io, (uint8_t)((v & 0x7f) | 0x80), cls);
        v >>= 7;
    }
    nctr_emit_byte(io, (uint8_t)v, cls);
}

static inline uint8_t nctr_read_byte(NctrDecoderIo &io, NctrByteClass cls) {
    return io.transfer(0, cls);
}

static inline uint64_t nctr_read_uv(NctrDecoderIo &io, NctrByteClass cls) {
    uint64_t v = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 10; ++i) {
        uint8_t b = nctr_read_byte(io, cls);
        if (shift == 63 && (b & 0x7e)) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR varint overflow");
        v |= (uint64_t)(b & 0x7f) << shift;
        if ((b & 0x80) == 0) return v;
        shift += 7;
    }
    throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR varint too long");
}


static inline void nctr_scan_zlib_tree_ops(const std::vector<uint8_t> &lengths, size_t first, size_t count,
                                           std::vector<nctr::DynamicOp> &out) {
    int prevlen = -1;
    int run = 0;
    int max_count = 7;
    int min_count = 4;
    auto at = [&](size_t i) -> int {
        return i < first + count ? (int)lengths[i] : 0xffff;
    };
    int nextlen = at(first);
    if (nextlen == 0) { max_count = 138; min_count = 3; }
    for (size_t n = 0; n < count; ++n) {
        int curlen = nextlen;
        nextlen = at(first + n + 1);
        ++run;
        if (run < max_count && curlen == nextlen) continue;
        if (run < min_count) {
            for (int i = 0; i < run; ++i) out.push_back({(uint8_t)curlen, 0});
        } else if (curlen != 0) {
            if (curlen != prevlen) {
                out.push_back({(uint8_t)curlen, 0});
                --run;
            }
            out.push_back({16, (uint8_t)(run - 3)});
        } else if (run <= 10) {
            out.push_back({17, (uint8_t)(run - 3)});
        } else {
            out.push_back({18, (uint8_t)(run - 11)});
        }
        run = 0;
        prevlen = curlen;
        if (nextlen == 0) { max_count = 138; min_count = 3; }
        else if (curlen == nextlen) { max_count = 6; min_count = 3; }
        else { max_count = 7; min_count = 4; }
    }
}

static inline std::vector<nctr::DynamicOp> nctr_canonical_zlib_ops(const std::vector<uint8_t> &expanded,
                                                                    uint16_t hlit, uint8_t hdist) {
    std::vector<nctr::DynamicOp> out;
    nctr_scan_zlib_tree_ops(expanded, 0, hlit, out);
    nctr_scan_zlib_tree_ops(expanded, hlit, hdist, out);
    return out;
}


static inline void nctr_length_to_symbol(uint16_t length, bool alias284, uint16_t &sym, uint8_t &extra) {
    if (length == 258 && !alias284) {
        sym = 285;
        extra = 0;
        return;
    }
    for (int i = 0; i < 28; ++i) {
        uint32_t base = nctr::LEN_BASE[i];
        uint32_t width = nctr::LEN_EXTRA[i] ? (1u << nctr::LEN_EXTRA[i]) : 1u;
        if ((uint32_t)length >= base && (uint32_t)length < base + width) {
            sym = (uint16_t)(257 + i);
            extra = (uint8_t)((uint32_t)length - base);
            return;
        }
    }
    sym = 285;
    extra = 0;
}

static void nctr_encode_logical_events(NctrEncoderIo &io, const std::vector<nctr::ZipMember> &members, bool direct_extra_bits) {
    // v9: per-member form (0 parsed tokens, 1 predictive raw, 2 predictive GIF);
    // predictive members omit the derivable compressed size and block layout.
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'X', '0', '0', '9'};
    for (uint8_t b : magic) nctr_emit_byte(io, b, NctrByteClass::Metadata);
    nctr_emit_uv(io, members.size(), NctrByteClass::Metadata);
    std::vector<size_t> extended_indices;
    for (size_t i = 0; i < members.size(); ++i) {
        std::vector<nctr::DeflateFragment> frags = nctr::effective_fragments(members[i]);
        bool simple_single = members[i].png_row_bytes == 0 && frags.size() == 1 &&
                             frags[0].outer_offset == members[i].data_start &&
                             frags[0].size == members[i].compressed_size;
        if (!simple_single) extended_indices.push_back(i);
    }
    nctr_emit_uv(io, extended_indices.size(), NctrByteClass::Metadata);
    for (size_t idx : extended_indices) {
        const nctr::ZipMember &m = members[idx];
        if (!nctr::validate_member_fragments(m)) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid NCTR member fragment map");
        nctr_emit_uv(io, idx, NctrByteClass::Metadata);
        nctr_emit_uv(io, (uint64_t)m.container, NctrByteClass::Metadata);
        nctr_emit_uv(io, m.png_row_bytes, NctrByteClass::Metadata);
        std::vector<nctr::DeflateFragment> frags = nctr::effective_fragments(m);
        nctr_emit_uv(io, frags.size(), NctrByteClass::Metadata);
        size_t previous_fragment_offset = m.data_start;
        for (const nctr::DeflateFragment &f : frags) {
            if (f.outer_offset < previous_fragment_offset) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR fragments are not in scan order");
            nctr_emit_uv(io, f.outer_offset - previous_fragment_offset, NctrByteClass::Metadata);
            nctr_emit_uv(io, f.size, NctrByteClass::Metadata);
            previous_fragment_offset = f.outer_offset;
        }
    }
    nctr::BitWriter trailing_writer;
    nctr::BitWriter stored_pad_writer;
    size_t previous_start = 0;
    for (size_t mi = 0; mi < members.size(); ++mi) {
        const nctr::ZipMember &m = members[mi];
        if (mi == 0) nctr_emit_uv(io, m.data_start, NctrByteClass::Metadata);
        else {
            if (m.data_start < previous_start) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR members are not in scan order");
            nctr_emit_uv(io, m.data_start - previous_start, NctrByteClass::Metadata);
        }
        previous_start = m.data_start;
        if (nctr::is_predictive_deflate_parse(m.parse)) {
            const uint8_t preset = (uint8_t)m.parse.blocks[0].stored_pad_bits.size();
            const std::vector<uint8_t> output = nctr::predictive_output_bytes(m.parse);
            pipr_gif::Split gs;
            const bool gif = pipr_gif::is_gif(output.data(), output.size()) &&
                             pipr_gif::split(output.data(), output.size(), gs);
            nctr_emit_uv(io, gif ? 2 : 1, NctrByteClass::Metadata);
            nctr_emit_byte(io, preset, NctrByteClass::Metadata);
            if (gif) {
                nctr_emit_uv(io, gs.skeleton.size(), NctrByteClass::Metadata);
                io.begin_member(0, gs.skeleton.size());
                for (uint8_t x : gs.skeleton) nctr_emit_byte(io, x, NctrByteClass::StoredOutput);
                io.end_member();
                for (const pipr_gif::ImageInfo &im : gs.images)
                    io.transfer_plane(gs.pixels.data() + im.pix_off, im.w, im.h,
                                      im.pal_n ? gs.skeleton.data() + im.pal_off : nullptr, im.pal_n);
            } else {
                nctr_emit_uv(io, output.size(), NctrByteClass::Metadata);
                io.begin_member(m.png_row_bytes, output.size());
                for (uint8_t x : output) nctr_emit_byte(io, x, NctrByteClass::StoredOutput);
                io.end_member();
            }
            continue;
        }
        nctr_emit_uv(io, 0, NctrByteClass::Metadata);
        nctr_emit_uv(io, m.compressed_size, NctrByteClass::Metadata);
        nctr_emit_uv(io, m.uncompressed_size, NctrByteClass::Metadata);
        io.begin_member(m.png_row_bytes, m.uncompressed_size);
        nctr_emit_uv(io, m.parse.blocks.size(), NctrByteClass::Metadata);
        nctr_emit_uv(io, m.parse.trailing_bits.size(), NctrByteClass::Metadata);
        trailing_writer.write_bit_list(m.parse.trailing_bits);
        for (const nctr::Block &b : m.parse.blocks) {
            nctr_emit_uv(io, ((uint64_t)b.btype << 1) | b.bfinal, NctrByteClass::Metadata);
            if (b.btype == 0) {
                nctr_emit_uv(io, b.stored_pad_bits.size(), NctrByteClass::Metadata);
                nctr_emit_uv(io, b.stored_len, NctrByteClass::Metadata);
                nctr_emit_uv(io, b.stored_nlen, NctrByteClass::Metadata);
                stored_pad_writer.write_bit_list(b.stored_pad_bits);
                for (uint8_t x : b.stored_data) nctr_emit_byte(io, x, NctrByteClass::StoredOutput);
                continue;
            }
            if (b.btype == 2) {
                const nctr::DynamicHeader &h = b.dynamic_header;
                nctr_emit_uv(io, h.hlit, NctrByteClass::Metadata);
                nctr_emit_uv(io, h.hdist, NctrByteClass::Metadata);
                nctr_emit_uv(io, h.hclen, NctrByteClass::Metadata);
                for (uint8_t x : h.clen_lengths) nctr_emit_byte(io, x, NctrByteClass::Metadata);
                std::vector<uint8_t> expanded = nctr::expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
                std::vector<nctr::DynamicOp> canon = nctr_canonical_zlib_ops(expanded, h.hlit, h.hdist);
                bool is_canon = canon.size() == h.ops.size();
                if (is_canon) {
                    for (size_t ci = 0; ci < canon.size(); ++ci) {
                        if (canon[ci].sym != h.ops[ci].sym || canon[ci].extra != h.ops[ci].extra) is_canon = false;
                    }
                }
                nctr_emit_byte(io, is_canon ? 1 : 0, NctrByteClass::Metadata);
                if (is_canon) {
                    for (uint8_t x : expanded) nctr_emit_byte(io, x, NctrByteClass::Metadata);
                } else {
                    nctr_emit_uv(io, h.ops.size(), NctrByteClass::Metadata);
                    for (const nctr::DynamicOp &op : h.ops) {
                        nctr_emit_byte(io, op.sym, NctrByteClass::Metadata);
                        nctr_emit_byte(io, op.extra, NctrByteClass::Metadata);
                    }
                }
            }
            for (const nctr::Token &t : b.tokens) {
                if (t.kind == nctr::TokenKind::Literal) {
                    nctr_emit_byte(io, 0, NctrByteClass::TypeControl);
                    nctr_emit_byte(io, t.literal, NctrByteClass::LiteralOutput);
                } else if (t.kind == nctr::TokenKind::EndOfBlock) {
                    nctr_emit_byte(io, 2, NctrByteClass::TypeControl);
                } else {
                    nctr_emit_byte(io, 1, NctrByteClass::TypeControl);
                    uint8_t li = (uint8_t)(t.len_sym - 257);
                    bool alias284 = (t.length == 258 && t.len_sym == 284 && t.len_extra == 31);
                    nctr_emit_byte(io, (uint8_t)(t.length - 3), NctrByteClass::LengthControl);
                    if (t.length == 258) nctr_emit_byte(io, alias284 ? 1 : 0, NctrByteClass::ExtraBits);
                    nctr_emit_byte(io, t.dist_sym, NctrByteClass::DistanceControl);
                    if (direct_extra_bits) {
                        io.transfer_bits(t.dist_extra, nctr::DIST_EXTRA[t.dist_sym]);
                    } else {
                        nctr_emit_uv(io, t.dist_extra, NctrByteClass::ExtraBits);
                    }
                    uint32_t len = (uint32_t)nctr::LEN_BASE[li] + t.len_extra;
                    uint32_t dist = (uint32_t)nctr::DIST_BASE[t.dist_sym] + t.dist_extra;
                    io.complete_match(len, dist);
                }
            }
        }
        io.end_member();
    }
    for (uint8_t b : trailing_writer.to_bytes()) nctr_emit_byte(io, b, NctrByteClass::PackedBits);
    for (uint8_t b : stored_pad_writer.to_bytes()) nctr_emit_byte(io, b, NctrByteClass::PackedBits);
}

static std::vector<nctr::ZipMember> nctr_decode_logical_events(NctrDecoderIo &io, bool direct_extra_bits, bool &v9) {
    static constexpr char magic[8] = {'N', 'C', 'T', 'R', 'X', '0', '0', '8'};
    v9 = false;
    for (int i = 0; i < 8; ++i) {
        const uint8_t got = nctr_read_byte(io, NctrByteClass::Metadata);
        if (i == 7 && got == (uint8_t)'9') { v9 = true; continue; }
        if (got != (uint8_t)magic[i]) {
            throw nctr::Error(nctr::ErrorKind::Invalid, "bad NCTR logical magic");
        }
    }
    std::vector<uint8_t> predictive_member;
    uint64_t nmembers = nctr_read_uv(io, NctrByteClass::Metadata);
    if (nmembers > 100000) throw nctr::Error(nctr::ErrorKind::Resource, "too many NCTR members");
    std::vector<nctr::ZipMember> members;
    members.reserve((size_t)nmembers);
    std::vector<nctr::ContainerKind> extension_kind((size_t)nmembers, nctr::ContainerKind::Zip);
    std::vector<uint32_t> extension_rows((size_t)nmembers, 0);
    std::vector<std::vector<nctr::DeflateFragment>> extension_fragments((size_t)nmembers);
    uint64_t nextended = nctr_read_uv(io, NctrByteClass::Metadata);
    if (nextended > nmembers) throw nctr::Error(nctr::ErrorKind::Invalid, "too many NCTR member extensions");
    for (uint64_t ei = 0; ei < nextended; ++ei) {
        uint64_t idx = nctr_read_uv(io, NctrByteClass::Metadata);
        if (idx >= nmembers) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member extension index out of range");
        uint64_t kind = nctr_read_uv(io, NctrByteClass::Metadata);
        if (kind > 3) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized container kind");
        uint64_t row_bytes = nctr_read_uv(io, NctrByteClass::Metadata);
        if (row_bytes > 0xffffffffull) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized PNG row stride");
        uint64_t nfrag = nctr_read_uv(io, NctrByteClass::Metadata);
        if (nfrag == 0 || nfrag > 1024 * 1024) throw nctr::Error(nctr::ErrorKind::Resource, "unreasonable NCTR fragment count");
        extension_kind[(size_t)idx] = (nctr::ContainerKind)kind;
        extension_rows[(size_t)idx] = (uint32_t)row_bytes;
        for (uint64_t fi = 0; fi < nfrag; ++fi) {
            uint64_t fdelta = nctr_read_uv(io, NctrByteClass::Metadata);
            uint64_t fsize = nctr_read_uv(io, NctrByteClass::Metadata);
            if (fdelta > std::numeric_limits<size_t>::max() || fsize > std::numeric_limits<size_t>::max()) {
                throw nctr::Error(nctr::ErrorKind::Resource, "NCTR fragment metadata overflow");
            }
            extension_fragments[(size_t)idx].push_back({(size_t)fdelta, (size_t)fsize});
        }
    }
    uint64_t total_trailing_bits = 0;
    uint64_t total_stored_pad_bits = 0;
    size_t current_start = 0;
    for (uint64_t mi = 0; mi < nmembers; ++mi) {
        uint64_t delta = nctr_read_uv(io, NctrByteClass::Metadata);
        if (mi == 0) current_start = (size_t)delta;
        else {
            if (delta > std::numeric_limits<size_t>::max() - current_start) throw nctr::Error(nctr::ErrorKind::Resource, "member offset overflow");
            current_start += (size_t)delta;
        }
        nctr::ZipMember m;
        m.data_start = current_start;
        const uint64_t form = v9 ? nctr_read_uv(io, NctrByteClass::Metadata) : 0;
        if (form > 2) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid NCTR member form");
        m.container = extension_kind[(size_t)mi];
        m.png_row_bytes = extension_rows[(size_t)mi];
        if (form != 0) {
            const uint8_t preset = nctr_read_byte(io, NctrByteClass::Metadata);
            if (preset >= 8) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid predictive preset");
            std::vector<uint8_t> output;
            if (form == 2) {
                const uint64_t sl = nctr_read_uv(io, NctrByteClass::Metadata);
                if (sl > 64ull * 1024 * 1024) throw nctr::Error(nctr::ErrorKind::Resource, "GIF skeleton too large");
                std::vector<uint8_t> skel((size_t)sl);
                io.begin_member(0, sl);
                for (uint8_t &x : skel) x = nctr_read_byte(io, NctrByteClass::StoredOutput);
                io.end_member();
                std::vector<pipr_gif::ImageInfo> ims;
                if (!pipr_gif::skeleton_images(skel.data(), skel.size(), ims)) throw nctr::Error(nctr::ErrorKind::Invalid, "bad GIF skeleton");
                size_t npix = 0;
                for (const pipr_gif::ImageInfo &im : ims) npix += (size_t)im.w * im.h;
                std::vector<uint8_t> pix(npix);
                for (const pipr_gif::ImageInfo &im : ims)
                    io.transfer_plane(pix.data() + im.pix_off, im.w, im.h, im.pal_n ? skel.data() + im.pal_off : nullptr, im.pal_n);
                if (!pipr_gif::rebuild(skel.data(), skel.size(), pix.data(), pix.size(), output)) {
                    throw nctr::Error(nctr::ErrorKind::Invalid, "GIF rebuild failed");
                }
            } else {
                const uint64_t us = nctr_read_uv(io, NctrByteClass::Metadata);
                if (us > 512ull * 1024 * 1024) throw nctr::Error(nctr::ErrorKind::Resource, "predictive member too large");
                output.resize((size_t)us);
                io.begin_member(m.png_row_bytes, us);
                for (uint8_t &x : output) x = nctr_read_byte(io, NctrByteClass::StoredOutput);
                io.end_member();
            }
            nctr::ParseResult base;
            base.output_size = output.size();
            m.uncompressed_size = output.size();
            m.parse = nctr::make_predictive_parse(base, output, preset);
            m.compressed_size = nctr::encode_predictive_deflate(m.parse).size();
            size_t fragment_offset_p = m.data_start;
            for (const nctr::DeflateFragment &stored : extension_fragments[(size_t)mi]) {
                if (stored.outer_offset > std::numeric_limits<size_t>::max() - fragment_offset_p) {
                    throw nctr::Error(nctr::ErrorKind::Resource, "NCTR fragment offset overflow");
                }
                fragment_offset_p += stored.outer_offset;
                m.fragments.push_back({fragment_offset_p, stored.size});
            }
            if (!nctr::validate_member_fragments(m)) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized NCTR fragment map");
            predictive_member.push_back(1);
            members.push_back(std::move(m));
            continue;
        }
        predictive_member.push_back(0);
        m.compressed_size = (size_t)nctr_read_uv(io, NctrByteClass::Metadata);
        m.uncompressed_size = (size_t)nctr_read_uv(io, NctrByteClass::Metadata);
        size_t fragment_offset = m.data_start;
        for (const nctr::DeflateFragment &stored : extension_fragments[(size_t)mi]) {
            if (stored.outer_offset > std::numeric_limits<size_t>::max() - fragment_offset ||
                stored.size > std::numeric_limits<size_t>::max() - fragment_offset) {
                throw nctr::Error(nctr::ErrorKind::Resource, "NCTR fragment offset overflow");
            }
            fragment_offset += stored.outer_offset;
            m.fragments.push_back({fragment_offset, stored.size});
        }
        if (!nctr::validate_member_fragments(m)) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized NCTR fragment map");
        io.begin_member(m.png_row_bytes, m.uncompressed_size);
        uint64_t nblocks = nctr_read_uv(io, NctrByteClass::Metadata);
        uint64_t trailing_count = nctr_read_uv(io, NctrByteClass::Metadata);
        if (nblocks > 1024 * 1024 || trailing_count > 7) throw nctr::Error(nctr::ErrorKind::Resource, "unreasonable NCTR block/trailing count");
        total_trailing_bits += trailing_count;
        for (uint64_t bi = 0; bi < nblocks; ++bi) {
            uint64_t typefinal = nctr_read_uv(io, NctrByteClass::Metadata);
            nctr::Block b;
            b.bfinal = (uint8_t)(typefinal & 1);
            b.btype = (uint8_t)(typefinal >> 1);
            if (b.btype > 2) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized block type");
            if (b.btype == 0) {
                uint64_t padn = nctr_read_uv(io, NctrByteClass::Metadata);
                uint64_t len = nctr_read_uv(io, NctrByteClass::Metadata);
                uint64_t nlen = nctr_read_uv(io, NctrByteClass::Metadata);
                if (padn > 7 || len > 65535 || nlen > 65535) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized stored block");
                b.stored_len = (uint16_t)len;
                b.stored_nlen = (uint16_t)nlen;
                total_stored_pad_bits += padn;
                b.stored_pad_bits.assign((size_t)padn, 0);
                b.stored_data.reserve((size_t)len);
                for (uint64_t i = 0; i < len; ++i) b.stored_data.push_back(nctr_read_byte(io, NctrByteClass::StoredOutput));
            } else {
                if (b.btype == 2) {
                    nctr::DynamicHeader h;
                    h.hlit = (uint16_t)nctr_read_uv(io, NctrByteClass::Metadata);
                    h.hdist = (uint8_t)nctr_read_uv(io, NctrByteClass::Metadata);
                    h.hclen = (uint8_t)nctr_read_uv(io, NctrByteClass::Metadata);
                    if (h.hlit < 257 || h.hlit > 288 || h.hdist < 1 || h.hdist > 32 || h.hclen < 4 || h.hclen > 19) {
                        throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized dynamic header counts");
                    }
                    for (int i = 0; i < 19; ++i) h.clen_lengths[i] = nctr_read_byte(io, NctrByteClass::Metadata);
                    uint8_t is_canon = nctr_read_byte(io, NctrByteClass::Metadata);
                    std::vector<uint8_t> expanded;
                    if (is_canon == 1) {
                        expanded.reserve((size_t)h.hlit + h.hdist);
                        for (size_t ei = 0; ei < (size_t)h.hlit + h.hdist; ++ei) {
                            uint8_t x = nctr_read_byte(io, NctrByteClass::Metadata);
                            if (x > 15) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized expanded code length");
                            expanded.push_back(x);
                        }
                        h.ops = nctr_canonical_zlib_ops(expanded, h.hlit, h.hdist);
                    } else if (is_canon == 0) {
                        uint64_t nops = nctr_read_uv(io, NctrByteClass::Metadata);
                        if (nops > 4 * 1024 * 1024) throw nctr::Error(nctr::ErrorKind::Resource, "too many serialized dynamic ops");
                        for (uint64_t oi = 0; oi < nops; ++oi) {
                            nctr::DynamicOp op;
                            op.sym = nctr_read_byte(io, NctrByteClass::Metadata);
                            op.extra = nctr_read_byte(io, NctrByteClass::Metadata);
                            if (op.sym > 18) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized dynamic op");
                            h.ops.push_back(op);
                        }
                        expanded = nctr::expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
                    } else {
                        throw nctr::Error(nctr::ErrorKind::Invalid, "invalid dynamic canonical flag");
                    }
                    h.litlen_lengths.assign(expanded.begin(), expanded.begin() + h.hlit);
                    h.litlen_lengths.resize(288, 0);
                    h.dist_lengths.assign(expanded.begin() + h.hlit, expanded.end());
                    h.dist_lengths.resize(32, 0);
                    nctr::validate_dynamic_tree_policy(h.litlen_lengths, h.dist_lengths);
                    b.has_dynamic = true;
                    b.dynamic_header = std::move(h);
                }
                bool got_eob = false;
                uint64_t ntok = 0;
                while (!got_eob) {
                    if (++ntok > 32ull * 1024ull * 1024ull) throw nctr::Error(nctr::ErrorKind::Resource, "too many serialized tokens");
                    uint8_t type = nctr_read_byte(io, NctrByteClass::TypeControl);
                    nctr::Token t;
                    if (type == 0) {
                        t.kind = nctr::TokenKind::Literal;
                        t.literal = nctr_read_byte(io, NctrByteClass::LiteralOutput);
                    } else if (type == 2) {
                        t.kind = nctr::TokenKind::EndOfBlock;
                        got_eob = true;
                    } else if (type == 1) {
                        t.kind = nctr::TokenKind::Match;
                        uint8_t lcode = nctr_read_byte(io, NctrByteClass::LengthControl);
                        bool alias284 = false;
                        if (lcode == 255) {
                            uint8_t rep = nctr_read_byte(io, NctrByteClass::ExtraBits);
                            if (rep > 1) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid length-258 representation flag");
                            alias284 = rep != 0;
                        }
                        uint8_t lex = 0;
                        nctr_length_to_symbol((uint16_t)((uint32_t)lcode + 3), alias284, t.len_sym, lex);
                        uint8_t li = (uint8_t)(t.len_sym - 257);
                        uint64_t le = lex;
                        unsigned lw = nctr::LEN_EXTRA[li];
                        (void)lw;
                        uint8_t ds = nctr_read_byte(io, NctrByteClass::DistanceControl);
                        if (ds > 29) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized distance symbol");
                        unsigned dw = nctr::DIST_EXTRA[ds];
                        uint64_t de = direct_extra_bits ? io.transfer_bits(dw) : nctr_read_uv(io, NctrByteClass::ExtraBits);
                        if (le >= (lw ? (1ull << lw) : 1ull) || de >= (dw ? (1ull << dw) : 1ull)) {
                            throw nctr::Error(nctr::ErrorKind::Invalid, "serialized extra value exceeds exact bit width");
                        }
                        t.len_extra = (uint8_t)le;
                        t.dist_sym = ds;
                        t.dist_extra = (uint16_t)de;
                        t.length = (uint16_t)((uint32_t)nctr::LEN_BASE[li] + le);
                        t.distance = (uint16_t)((uint32_t)nctr::DIST_BASE[ds] + de);
                        io.complete_match(t.length, t.distance);
                    } else {
                        throw nctr::Error(nctr::ErrorKind::Invalid, "invalid serialized token type");
                    }
                    b.tokens.push_back(t);
                }
            }
            m.parse.blocks.push_back(std::move(b));
        }
        io.end_member();
        m.parse.trailing_bits.assign((size_t)trailing_count, 0);
        members.push_back(std::move(m));
    }

    size_t trailing_bytes = (size_t)((total_trailing_bits + 7) / 8);
    size_t stored_bytes = (size_t)((total_stored_pad_bits + 7) / 8);
    std::vector<uint8_t> trailing_packed(trailing_bytes);
    for (uint8_t &b : trailing_packed) b = nctr_read_byte(io, NctrByteClass::PackedBits);
    std::vector<uint8_t> stored_packed(stored_bytes);
    for (uint8_t &b : stored_packed) b = nctr_read_byte(io, NctrByteClass::PackedBits);

    size_t bit_cursor = 0;
    for (nctr::ZipMember &m : members) {
        size_t n = m.parse.trailing_bits.size();
        for (size_t i = 0; i < n; ++i) {
            size_t bit_index = bit_cursor + i;
            m.parse.trailing_bits[i] = (uint8_t)((trailing_packed[bit_index >> 3] >> (bit_index & 7)) & 1);
        }
        bit_cursor += n;
    }
    bit_cursor = 0;
    for (size_t mi = 0; mi < members.size(); ++mi) {
        nctr::ZipMember &m = members[mi];
        if (v9 && predictive_member[mi]) continue;
        for (nctr::Block &b : m.parse.blocks) {
            if (b.btype != 0) continue;
            size_t n = b.stored_pad_bits.size();
            for (size_t i = 0; i < n; ++i) {
                size_t bit_index = bit_cursor + i;
                b.stored_pad_bits[i] = (uint8_t)((stored_packed[bit_index >> 3] >> (bit_index & 7)) & 1);
            }
            bit_cursor += n;
        }
    }
    for (nctr::ZipMember &m : members) {
        nctr::finalize_output_stats(m.parse);
        if (m.parse.output_size != m.uncompressed_size) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR member uncompressed size mismatch");
        if (!nctr::validate_member_fragments(m)) throw nctr::Error(nctr::ErrorKind::Invalid, "invalid final NCTR fragment map");
        m.parse.compressed_size = m.compressed_size;
    }
    return members;
}

static std::vector<pipr_zipfix::Member> nctr_zipfix_members(const std::vector<nctr::ZipMember> &members) {
    std::vector<pipr_zipfix::Member> zm;
    for (const nctr::ZipMember &m : members) {
        if (m.container != nctr::ContainerKind::Zip) continue;
        pipr_zipfix::Member z;
        z.data_start = nctr::effective_fragments(m).front().outer_offset;
        z.csize = m.compressed_size;
        z.usize = m.uncompressed_size;
        z.crc = m.parse.crc32;
        for (const nctr::DeflateFragment &f : nctr::effective_fragments(m)) z.payload.push_back({f.outer_offset, f.size});
        zm.push_back(std::move(z));
    }
    return zm;
}

struct NctrResGif {
    size_t off = 0;
    size_t len = 0;
    pipr_gif::Split split;
};

// GIF files embedded verbatim in the residual (stored archive members, tar
// entries, plain files) that re-encode exactly.  Spans are disjoint, in order.
static std::vector<NctrResGif> nctr_find_residual_gifs(const uint8_t *r, size_t n) {
    std::vector<NctrResGif> out;
    size_t i = 0;
    while (i + 14 <= n) {
        const void *hit = std::memchr(r + i, 'G', n - i);
        if (!hit) break;
        const size_t o = (size_t)((const uint8_t *)hit - r);
        if (pipr_gif::is_gif(r + o, n - o)) {
            std::vector<pipr_gif::WalkImage> ims;
            size_t tend = 0;
            if (pipr_gif::walk(r + o, n - o, true, ims, tend) && !ims.empty()) {
                NctrResGif g;
                g.off = o;
                g.len = tend;
                if (pipr_gif::split(r + o, tend, g.split)) {
                    out.push_back(std::move(g));
                    i = o + tend;
                    continue;
                }
            }
        }
        i = o + 1;
    }
    return out;
}

static std::vector<uint8_t> compress_nctr_semantic(const std::vector<uint8_t> &residual,
                                                   const std::vector<uint8_t> &logical,
                                                   const std::vector<nctr::ZipMember> &members,
                                                   int level, bool use_virtual, bool direct_extra_bits,
                                                   uint64_t &semantic_stream_size,
                                                   uint64_t &coded_residual_size,
                                                   bool zipfix,
                                                   const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    const std::vector<NctrResGif> rgifs = nctr_find_residual_gifs(residual.data(), residual.size());
    std::vector<uint8_t> coded_residual;
    coded_residual.reserve(residual.size());
    {
        size_t at = 0;
        for (const NctrResGif &g : rgifs) {
            coded_residual.insert(coded_residual.end(), residual.begin() + (ptrdiff_t)at, residual.begin() + (ptrdiff_t)g.off);
            at = g.off + g.len;
        }
        coded_residual.insert(coded_residual.end(), residual.begin() + (ptrdiff_t)at, residual.end());
    }
    coded_residual_size = coded_residual.size();
    size_t capacity = residual.size() + logical.size() + 1024 * 1024;
    std::vector<uint8_t> work(capacity, 0);
    std::vector<uint8_t> payload;
    payload.reserve(capacity / 3 + 64);
    NctrEncoderIo io(work.data(), work.size(), level, use_virtual, payload, ncfg);
#ifdef PIPR_COST_DUMP
    for (const auto &m : members) std::fprintf(stderr, "MEMBER %zu %zu %zu %zu %d\n", m.local_offset, m.data_start, m.compressed_size, m.uncompressed_size, (int)m.container);
#endif
    for (uint8_t b : coded_residual) nctr_emit_byte(io, b, NctrByteClass::Residual);
    nctr_encode_logical_events(io, members, direct_extra_bits);
    nctr_emit_uv(io, rgifs.size(), NctrByteClass::Metadata);
    {
        size_t prev_end = 0;
        for (const NctrResGif &g : rgifs) {
            nctr_emit_uv(io, g.off - prev_end, NctrByteClass::Metadata);
            nctr_emit_uv(io, g.split.skeleton.size(), NctrByteClass::Metadata);
            for (uint8_t x : g.split.skeleton) nctr_emit_byte(io, x, NctrByteClass::Residual);
            for (const pipr_gif::ImageInfo &im : g.split.images)
                io.transfer_plane(g.split.pixels.data() + im.pix_off, im.w, im.h,
                                  im.pal_n ? g.split.skeleton.data() + im.pal_off : nullptr, im.pal_n);
            prev_end = g.off + g.len;
        }
    }
    nctr_emit_uv(io, zipfix ? 1 : 0, NctrByteClass::Metadata);
    io.finish();
    semantic_stream_size = io.pos();
    return payload;
}

static std::vector<uint8_t> decompress_nctr_semantic(const uint8_t *payload, size_t payload_size,
                                                     uint64_t stream_size, uint64_t residual_len,
                                                     size_t raw_size, int level, bool use_virtual, bool direct_extra_bits,
                                                     const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    if (residual_len > stream_size || stream_size > UINT32_MAX) {
        throw nctr::Error(nctr::ErrorKind::Invalid, "bad NCTR stream geometry");
    }
    std::vector<uint8_t> work((size_t)stream_size, 0);
    NctrDecoderIo io(work.data(), work.size(), level, use_virtual, payload, payload_size, ncfg);
    std::vector<uint8_t> residual;
    residual.reserve((size_t)residual_len);
    for (uint64_t i = 0; i < residual_len; ++i) residual.push_back(io.transfer(0, NctrByteClass::Residual));
    bool v9 = false;
    uint64_t zipfix = 0;
    std::vector<nctr::ZipMember> members = nctr_decode_logical_events(io, direct_extra_bits, v9);
    if (v9) {
        const uint64_t ng = nctr_read_uv(io, NctrByteClass::Metadata);
        if (ng > stream_size) throw nctr::Error(nctr::ErrorKind::Invalid, "bad residual GIF count");
        std::vector<uint8_t> full;
        full.reserve(raw_size);
        size_t ex = 0;
        for (uint64_t gi = 0; gi < ng; ++gi) {
            const uint64_t gap = nctr_read_uv(io, NctrByteClass::Metadata);
            if (gap > residual.size() - ex) throw nctr::Error(nctr::ErrorKind::Invalid, "bad residual GIF offset");
            full.insert(full.end(), residual.begin() + (ptrdiff_t)ex, residual.begin() + (ptrdiff_t)(ex + gap));
            ex += (size_t)gap;
            const uint64_t sl = nctr_read_uv(io, NctrByteClass::Metadata);
            if (sl > 64ull * 1024 * 1024 || sl > stream_size) throw nctr::Error(nctr::ErrorKind::Resource, "GIF skeleton too large");
            std::vector<uint8_t> skel((size_t)sl);
            for (uint8_t &x : skel) x = io.transfer(0, NctrByteClass::Residual);
            std::vector<pipr_gif::ImageInfo> ims;
            if (!pipr_gif::skeleton_images(skel.data(), skel.size(), ims)) throw nctr::Error(nctr::ErrorKind::Invalid, "bad GIF skeleton");
            size_t npix = 0;
            for (const pipr_gif::ImageInfo &im : ims) npix += (size_t)im.w * im.h;
            std::vector<uint8_t> pix(npix), gif;
            for (const pipr_gif::ImageInfo &im : ims)
                io.transfer_plane(pix.data() + im.pix_off, im.w, im.h, im.pal_n ? skel.data() + im.pal_off : nullptr, im.pal_n);
            if (!pipr_gif::rebuild(skel.data(), skel.size(), pix.data(), pix.size(), gif)) throw nctr::Error(nctr::ErrorKind::Invalid, "GIF rebuild failed");
            if (gif.size() > raw_size) throw nctr::Error(nctr::ErrorKind::Invalid, "GIF exceeds archive size");
            full.insert(full.end(), gif.begin(), gif.end());
        }
        full.insert(full.end(), residual.begin() + (ptrdiff_t)ex, residual.end());
        residual = std::move(full);
        zipfix = nctr_read_uv(io, NctrByteClass::Metadata);
        if (zipfix > 1) throw nctr::Error(nctr::ErrorKind::Invalid, "bad NCTR zipfix flag");
    }
    if (io.pos() != stream_size) throw nctr::Error(nctr::ErrorKind::Invalid, "NCTR semantic decoder length mismatch");
    std::vector<uint8_t> outer = nctr::reconstruct_outer_bytes(residual.data(), residual.size(), raw_size, members);
    if (zipfix) {
        std::vector<pipr_zipfix::Member> zm = nctr_zipfix_members(members);
        std::vector<pipr_zipfix::Patch> zp;
        pipr_zipfix::plan(outer.data(), outer.size(), zm, zp);
        pipr_zipfix::apply(outer.data(), outer.size(), zp);
    }
    return outer;
}

static std::vector<uint8_t> serialize_dict(const DynDict &d) {
    std::vector<uint8_t> buf;
    buf.reserve(4096);
    buf.push_back(d.has_esc ? 1 : 0);
    buf.push_back(d.esc_byte);
    buf.push_back((uint8_t)d.codes1.size());
    buf.push_back((uint8_t)d.p2);
    uint8_t mod_mask = 0;
    for (int m = 0; m < NUM_MODS; ++m) {
        if (!d.mod_prefixes[m].empty()) mod_mask |= (uint8_t)(1u << m);
    }
    buf.push_back(mod_mask);
    for (uint8_t c : d.codes1) buf.push_back(c);
    for (int m = 0; m < NUM_MODS; ++m) {
        for (uint8_t p : d.mod_prefixes[m]) buf.push_back(p);
    }
    write_varint(buf, (uint32_t)d.dict2.size());

    // Separator-delimited token strings with a two-byte escape alphabet.
    // Byte 0 is the token boundary; byte 1 quotes any literal 0 or 1.  Unlike
    // front-compression, this preserves natural byte contexts across each token
    // for the small CM dictionary coder while remaining fully binary-safe.
    auto write_escaped = [&](const std::vector<std::string> &vec) {
        for (const auto &s : vec) {
            for (uint8_t c : s) {
                if (c == 0 || c == 1) {
                    buf.push_back(1);
                    buf.push_back(c);
                } else {
                    buf.push_back(c);
                }
            }
            buf.push_back(0);
        }
    };
    write_escaped(d.dict1);
    write_escaped(d.dict2);
    return buf;
}

static bool deserialize_dict(const uint8_t *p, size_t len, DynDict &d) {
    if (len < 5) return false;
    size_t off = 0;
    d.active = true;
    d.has_esc = (p[off++] != 0);
    d.esc_byte = p[off++];
    uint8_t n1 = p[off++];
    uint8_t p2 = p[off++];
    uint8_t mod_mask = p[off++];
    d.p2 = p2;
    if (off + n1 > len) return false;
    d.codes1.assign(p + off, p + off + n1); off += n1;
    for (int m = 0; m < NUM_MODS; ++m) {
        d.mod_prefixes[m].clear();
        if (mod_mask & (1u << m)) {
            if (off + p2 > len) return false;
            d.mod_prefixes[m].assign(p + off, p + off + p2);
            off += p2;
        }
    }
    uint32_t n2 = 0;
    if (!read_varint(p, len, off, n2)) return false;
    if (n2 > (uint32_t)p2 * 256u) return false;

    auto read_escaped = [&](std::vector<std::string> &vec, size_t count) -> bool {
        vec.clear();
        vec.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            std::string s;
            bool terminated = false;
            while (off < len) {
                uint8_t c = p[off++];
                if (c == 0) {
                    terminated = true;
                    break;
                }
                if (c == 1) {
                    if (off >= len) return false;
                    c = p[off++];
                }
                s.push_back((char)c);
            }
            if (!terminated) return false;
            vec.push_back(std::move(s));
        }
        return true;
    };
    if (!read_escaped(d.dict1, n1)) return false;
    if (!read_escaped(d.dict2, n2)) return false;
    if (off != len) return false;
    d.build_tables();
    return true;
}

// ---------------------------------------------------------------------------
// Pre-Transform Config & Tokenizers
// ---------------------------------------------------------------------------
enum class XfmMode { None, Subword, SubwordDual, SubwordFold };
enum class CodeOrder { Freq, Alpha, Suffix, ClassFreq, ClassAlpha, LenClassAlpha, ClassLenAlpha, TransPrev, TransSucc, TransCtx, TransChain };

struct XfmConfig {
    XfmMode mode = XfmMode::SubwordFold;
    CodeOrder order1 = CodeOrder::Alpha;
    CodeOrder order2 = CodeOrder::ClassAlpha;
    int max_mods = 5;        // bare, ' ', Cap, ' '+Cap, '_'
    int mod_disable = 0;     // bitmask of adaptive modifiers forbidden for this input
    int max_p2 = 4;          // up to 4 prefix blocks; larger caps are not profitable at MiB scale
    int max_n2 = 1024;
    int min_freq1 = 6;
    int min_freq2 = 6;
    int min_save_2b = 12;
    int cost1_mult = 0;      // 0 = existing size-adaptive default
    int cost1_bias = -1;     // -1 = existing size-adaptive default
    int cost2_mult = 0;      // 0 = adaptive default (2)
    int reclaim_mode = 2;    // exact 2-pass zero-escape residual byte reclamation
    int esc_reclaim = 0;     // optionally turn a proven-unused escape marker into one more 1-byte code
    int reclaim_max = 0;     // mode-1 residual frequency cap; 0 = legacy n/20000
    int reclaim_cap = 180;   // maximum mode-1 code-pool size
    bool merge_brackets = false;
    int phrase_mode = 4;     // adaptive syntax-aligned two-pass phrase recombination
    int phrase_min = 32;     // minimum exact occurrences before a syntactic phrase is eligible
    int phrase_max = 8;      // maximum number of distinct phrase idioms per pass
    int phrase_max1 = 0;     // two-pass first-shape quota; 0 = phrase_max / 2
    int phrase_len = 24;     // maximum merged phrase byte length
    int phrase_score = 0;    // 0 frequency, 1 frequency * (len - 1)
    int phrase_shape = 0;    // 0 all; otherwise bitmask of syntax-shape classes
    uint16_t cm_bits = 1 | 2 | 4 | 8 | 16 | 64 | 256 | 2048 | 8192; // 10591
    int lr_shift = 8;
    int apm_rate = 7;
};

static inline bool is_lower(uint8_t c) noexcept { return c >= 'a' && c <= 'z'; }
static inline bool is_upper(uint8_t c) noexcept { return c >= 'A' && c <= 'Z'; }
static inline bool is_alpha(uint8_t c) noexcept { return is_lower(c) || is_upper(c); }
static inline bool is_digit(uint8_t c) noexcept { return c >= '0' && c <= '9'; }
static inline bool is_alnum(uint8_t c) noexcept { return is_alpha(c) || is_digit(c); }
static inline bool is_wordc(uint8_t c) noexcept { return is_alnum(c) || c == '_'; }

static inline size_t utf8_len(const uint8_t *data, size_t n, size_t i) noexcept {
    uint8_t c = data[i];
    if (c < 0xC2 || c > 0xF4) return 0;
    size_t k = (c < 0xE0) ? 2 : ((c < 0xF0) ? 3 : 4);
    if (i + k > n) return 0;
    for (size_t j = 1; j < k; ++j) {
        if ((data[i + j] & 0xC0) != 0x80) return 0;
    }
    return k;
}

struct Span { uint32_t off; uint16_t len; };

static void tokenize_subword(const uint8_t *data, size_t n, int fold_mods, bool merge_brackets, std::vector<Span> &out) {
    out.clear();
    out.reserve(n / 3 + 64);
    size_t i = 0;
    while (i < n) {
        size_t start = i;
        uint8_t c = data[i];

        // 1. Newline + indentation spaces/tabs
        if (c == '\n') {
            ++i;
            while (i < n && (data[i] == ' ' || data[i] == '\t') && (i - start) < 32) ++i;
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 2. Spaces: space run >= 2; single spaces remain independent separator bytes
        if (c == ' ') {
            if (i + 1 < n && data[i + 1] == ' ') {
                while (i < n && data[i] == ' ' && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
            ++i;
            out.push_back({(uint32_t)start, 1});
            continue;
        }

        // 3. Multi-byte UTF-8 sequence
        if (c >= 0xC2 && c <= 0xF4) {
            size_t ulen = utf8_len(data, n, i);
            if (ulen > 0) {
                i += ulen;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
        }

        // 4. Optional '.' or '(' attached to following stem (in fold mode, when NOT preceded by space)
        if (fold_mods >= 6 && start == i && i + 1 < n) {
            if (c == '.' && is_lower(data[i + 1])) {
                i += 2;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
            if (fold_mods >= 8 && c == '.' && is_upper(data[i + 1]) && i + 2 < n && is_lower(data[i + 2])) {
                i += 2;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
            if (fold_mods >= 7 && c == '(' && is_lower(data[i + 1])) {
                i += 2;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
        }

        // 5. Subwords (CamelCase & snake_case)
        if (is_alpha(c) || c == '_') {
            if (c == '_') {
                ++i;
                while (i < n && data[i] == '_' && (i - start) < 16) ++i;
                if (i < n && is_alpha(data[i])) {
                    bool up = is_upper(data[i]);
                    ++i;
                    if (up && i < n && is_upper(data[i])) {
                        while (i < n && is_upper(data[i]) && (i - start) < 32) {
                            if (i + 1 < n && is_lower(data[i + 1])) break;
                            ++i;
                        }
                    } else {
                        while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                    }
                }
            } else if (is_upper(c)) {
                ++i;
                if (i < n && is_upper(data[i])) {
                    while (i < n && is_upper(data[i]) && (i - start) < 32) {
                        if (i + 1 < n && is_lower(data[i + 1])) break;
                        ++i;
                    }
                } else {
                    while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                }
            } else {
                ++i;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
            }
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 6. Numbers
        if (is_digit(c)) {
            ++i;
            while (i < n && is_digit(data[i]) && (i - start) < 16) ++i;
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 7. Punctuation / brackets
        if (c >= 33 && c < 127 && !is_wordc(c)) {
            ++i;
            bool is_bracket = (c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}');
            if (is_bracket) {
                if (merge_brackets && (c == ')' || c == '(')) {
                    while (i < n && data[i] == c && (i - start) < 4) ++i;
                }
            } else {
                while (i < n && data[i] >= 33 && data[i] < 127 && !is_wordc(data[i]) &&
                       data[i] != '(' && data[i] != ')' && data[i] != '[' && data[i] != ']' &&
                       data[i] != '{' && data[i] != '}' && (i - start) < 4) {
                    ++i;
                }
            }
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 8. Single byte fallback
        ++i;
        out.push_back({(uint32_t)start, (uint16_t)(i - start)});
    }
}

struct StrViewHash {
    size_t operator()(std::string_view sv) const noexcept {
        return (size_t)fnv1a_bytes((const uint8_t *)sv.data(), sv.size());
    }
};

// Frequency-gated, syntax-aligned causal phrase merging.  The base tokenizer
// remains the only segmentation oracle: candidate phrases are exact contiguous
// byte strings whose boundaries align with two (optionally three) adjacent
// syntactic spans.  Selection and application are deterministic left-to-right
// processes over the input, so encode/decode need no additional side data --
// merged phrases simply compete in the ordinary reversible dictionaries.
static void merge_phrase_spans(const uint8_t *data, std::vector<Span> &spans,
                               int mode, int min_freq, int max_phrases,
                               int max_len, int score_mode, int shape_mask) {
    if (mode <= 0 || min_freq <= 0 || max_phrases <= 0 || spans.size() < 2) return;
    max_len = std::clamp(max_len, 2, 24);
    int rounds = (mode == 3) ? 2 : 1;
    for (int round = 0; round < rounds; ++round) {
        struct PStats {
            uint64_t freq = 0;
            uint64_t left_adj = 0;
            uint64_t right_adj = 0;
            uint16_t len1 = 0;
            uint16_t len2 = 0;
        };
        std::unordered_map<std::string_view, PStats, StrViewHash> pcnt;
        pcnt.reserve(spans.size() / 2 + 64);
        std::unordered_map<std::string_view, uint64_t, StrViewHash> left_total;
        std::unordered_map<std::string_view, uint64_t, StrViewHash> right_total;
        left_total.reserve(spans.size() / 2 + 64);
        right_total.reserve(spans.size() / 2 + 64);
        auto contiguous_len = [&](size_t i, size_t width) -> size_t {
            size_t total = 0;
            for (size_t k = 0; k < width; ++k) total += spans[i + k].len;
            return total;
        };
        auto pure_alpha = [&](size_t i) -> bool {
            if (spans[i].len == 0) return false;
            for (size_t k = 0; k < spans[i].len; ++k) {
                if (!is_alpha(data[spans[i].off + k])) return false;
            }
            return true;
        };
        auto wordish = [&](size_t i) -> bool {
            size_t st = 0;
            uint8_t c0 = data[spans[i].off];
            if ((c0 == ' ' || c0 == '_' || c0 == '.' || c0 == '(') && spans[i].len > 1) st = 1;
            if (st >= spans[i].len) return false;
            for (size_t k = st; k < spans[i].len; ++k) {
                if (!is_alpha(data[spans[i].off + k])) return false;
            }
            return true;
        };
        auto pure_punct = [&](size_t i) -> bool {
            if (spans[i].len == 0 || spans[i].len > 4) return false;
            for (size_t k = 0; k < spans[i].len; ++k) {
                uint8_t c = data[spans[i].off + k];
                if (!(c >= 33 && c < 127 && !is_wordc(c))) return false;
            }
            return true;
        };
        auto shape_bit = [&](size_t i) -> int {
            bool a_alpha = pure_alpha(i), b_alpha = pure_alpha(i + 1);
            bool a_word = wordish(i), b_word = wordish(i + 1);
            bool a_punct = pure_punct(i), b_punct = pure_punct(i + 1);
            if (a_alpha && b_alpha) return 1;       // intra-word Camel/snake fragment chain
            if (a_word && b_punct) return 2;        // token + trailing punctuation
            if (a_punct && b_word) return 4;        // punctuation + token
            if (data[spans[i].off] == '\n') return 8; // newline/indentation initiated idiom
            if (a_punct && b_punct) return 16;      // punctuation cluster
            if (a_word && b_word) return 32;        // broader word/prefixed-word chain
            return 64;
        };
        for (size_t i = 0; i + 1 < spans.size(); ++i) {
            std::string_view lsv((const char *)(data + spans[i].off), spans[i].len);
            std::string_view rsv((const char *)(data + spans[i + 1].off), spans[i + 1].len);
            left_total[lsv]++;
            right_total[rsv]++;
            int sh = shape_bit(i);
            if (shape_mask != 0 && (sh & shape_mask) == 0) continue;
            size_t len2 = contiguous_len(i, 2);
            if (len2 <= (size_t)max_len) {
                auto &ps = pcnt[std::string_view((const char *)(data + spans[i].off), len2)];
                if (ps.freq == 0) {
                    ps.len1 = spans[i].len;
                    ps.len2 = spans[i + 1].len;
                }
                ++ps.freq;
            }
            if (mode == 2 && i + 2 < spans.size()) {
                size_t len3 = len2 + spans[i + 2].len;
                if (len3 <= (size_t)max_len) {
                    auto &ps = pcnt[std::string_view((const char *)(data + spans[i].off), len3)];
                    if (ps.freq == 0) {
                        ps.len1 = (uint16_t)len2;
                        ps.len2 = spans[i + 2].len;
                    }
                    ++ps.freq;
                }
            }
        }
        struct PCand { std::string_view s; uint64_t freq; long double score; };
        std::vector<PCand> cands;
        cands.reserve(pcnt.size());
        for (const auto &kv : pcnt) {
            const PStats &ps = kv.second;
            if (ps.freq < (uint64_t)min_freq) continue;
            long double f = (long double)ps.freq;
            long double sc = f;
            if (score_mode == 1) {
                sc = f * (long double)(kv.first.size() > 0 ? kv.first.size() - 1 : 0);
            } else if (score_mode >= 2 && score_mode <= 6) {
                std::string_view lsv(kv.first.data(), ps.len1);
                std::string_view rsv(kv.first.data() + ps.len1, ps.len2);
                uint64_t lt = 1, rt = 1;
                auto il = left_total.find(lsv);
                auto ir = right_total.find(rsv);
                if (il != left_total.end()) lt = il->second;
                if (ir != right_total.end()) rt = ir->second;
                long double cp = f / (long double)std::max<uint64_t>(1, lt);
                long double cn = f / (long double)std::max<uint64_t>(1, rt);
                if (score_mode == 2) sc = f * cp;
                else if (score_mode == 3) sc = f * std::max(cp, cn);
                else if (score_mode == 4) sc = f * std::min(cp, cn);
                else if (score_mode == 5) sc = f * cp * cp;
                else sc = f * (cp + cn) * 0.5L;
            }
            cands.push_back({kv.first, ps.freq, sc});
        }
        if (cands.empty()) break;
        std::sort(cands.begin(), cands.end(), [](const PCand &a, const PCand &b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.freq != b.freq) return a.freq > b.freq;
            return a.s < b.s;
        });
        if (cands.size() > (size_t)max_phrases) cands.resize((size_t)max_phrases);
        std::unordered_map<std::string_view, uint8_t, StrViewHash> selected;
        selected.reserve(cands.size() * 2 + 8);
        for (const auto &c : cands) selected.emplace(c.s, 1);

        std::vector<Span> merged;
        merged.reserve(spans.size());
        size_t i = 0;
        size_t merged_count = 0;
        while (i < spans.size()) {
            size_t best_width = 0;
            size_t best_len = 0;
            size_t max_width = (mode == 2) ? 3 : 2;
            for (size_t width = max_width; width >= 2; --width) {
                if (i + width > spans.size()) continue;
                size_t total = contiguous_len(i, width);
                if (total > (size_t)max_len) continue;
                std::string_view key((const char *)(data + spans[i].off), total);
                if (selected.find(key) != selected.end()) {
                    best_width = width;
                    best_len = total;
                    break;
                }
            }
            if (best_width != 0) {
                merged.push_back({spans[i].off, (uint16_t)best_len});
                i += best_width;
                ++merged_count;
            } else {
                merged.push_back(spans[i]);
                ++i;
            }
        }
        spans.swap(merged);
        if (merged_count == 0 || mode != 3) break;
    }
}

static int token_semantic_class(const std::string &s) {
    if (s.empty()) return 11;
    uint8_t c0 = (uint8_t)s[0];
    if (c0 == '\n') return 0;
    if (c0 == ' ') {
        if (s.size() == 1 || s[1] == ' ') return 1;
        uint8_t c1 = (uint8_t)s[1];
        if (c1 >= 'a' && c1 <= 'z') return 2;
        if (c1 >= 'A' && c1 <= 'Z') return 3;
        if (c1 >= 128) return 4;
        return 5;
    }
    if (c0 >= 'a' && c0 <= 'z') return 6;
    if (c0 >= 'A' && c0 <= 'Z') return 7;
    if (c0 >= 128) return 8;
    if (c0 >= '0' && c0 <= '9') return 9;
    if (c0 == '_') return 10;
    return 11;
}

static void order_tokens(std::vector<std::pair<std::string, uint64_t>> &items, CodeOrder order) {
    if (order == CodeOrder::Freq) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
    } else if (order == CodeOrder::Alpha) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
    } else if (order == CodeOrder::Suffix) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            auto ra = a.first.rbegin(), rb = b.first.rbegin();
            while (ra != a.first.rend() && rb != b.first.rend()) {
                if (*ra != *rb) return (uint8_t)*ra < (uint8_t)*rb;
                ++ra; ++rb;
            }
            return a.first.size() < b.first.size();
        });
    } else if (order == CodeOrder::ClassFreq) {
        std::array<uint64_t, 16> cls_freq{};
        for (const auto &it : items) cls_freq[token_semantic_class(it.first)] += it.second;
        std::sort(items.begin(), items.end(), [&](const auto &a, const auto &b) {
            int ca = token_semantic_class(a.first);
            int cb = token_semantic_class(b.first);
            if (ca != cb) {
                if (cls_freq[ca] != cls_freq[cb]) return cls_freq[ca] > cls_freq[cb];
                return ca < cb;
            }
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
    } else if (order == CodeOrder::LenClassAlpha) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            if (a.first.size() != b.first.size()) return a.first.size() < b.first.size();
            int ca = token_semantic_class(a.first);
            int cb = token_semantic_class(b.first);
            if (ca != cb) return ca < cb;
            return a.first < b.first;
        });
    } else if (order == CodeOrder::ClassLenAlpha) {
        std::array<uint64_t, 16> cls_freq{};
        for (const auto &it : items) cls_freq[token_semantic_class(it.first)] += it.second;
        std::sort(items.begin(), items.end(), [&](const auto &a, const auto &b) {
            int ca = token_semantic_class(a.first);
            int cb = token_semantic_class(b.first);
            if (ca != cb) {
                if (cls_freq[ca] != cls_freq[cb]) return cls_freq[ca] > cls_freq[cb];
                return ca < cb;
            }
            if (a.first.size() != b.first.size()) return a.first.size() < b.first.size();
            return a.first < b.first;
        });
    } else {
        std::array<uint64_t, 16> cls_freq{};
        for (const auto &it : items) cls_freq[token_semantic_class(it.first)] += it.second;
        std::sort(items.begin(), items.end(), [&](const auto &a, const auto &b) {
            int ca = token_semantic_class(a.first);
            int cb = token_semantic_class(b.first);
            if (ca != cb) {
                if (cls_freq[ca] != cls_freq[cb]) return cls_freq[ca] > cls_freq[cb];
                return ca < cb;
            }
            return a.first < b.first;
        });
    }
}

static inline bool is_transition_order(CodeOrder order) noexcept {
    return order == CodeOrder::TransPrev || order == CodeOrder::TransSucc ||
           order == CodeOrder::TransCtx || order == CodeOrder::TransChain;
}

static bool decompose_span(std::string_view sv, XfmMode mode, int &mod, std::string &stem_out);

struct TokenTransitionStats {
    size_t n1 = 0;
    size_t n2 = 0;
    std::vector<uint64_t> freq;
    std::vector<std::unordered_map<int, uint32_t>> ctx;
    std::vector<std::unordered_map<int, uint32_t>> pred;
    std::vector<std::unordered_map<int, uint32_t>> succ;
};

static TokenTransitionStats collect_token_transitions(
        const uint8_t *data, const std::vector<Span> &spans, XfmMode mode, int max_mods,
        size_t real_p2, const std::array<bool, NUM_MODS> &mod_active,
        const std::vector<std::pair<std::string, uint64_t>> &top1,
        const std::vector<std::pair<std::string, uint64_t>> &top2) {
    TokenTransitionStats st;
    st.n1 = top1.size();
    st.n2 = top2.size();
    const size_t n = st.n1 + st.n2;
    st.freq.assign(n, 0);
    st.ctx.resize(n);
    st.pred.resize(n);
    st.succ.resize(n);
    if (n == 0) return st;

    std::unordered_map<std::string_view, uint32_t, StrViewHash> id1;
    std::unordered_map<std::string_view, uint32_t, StrViewHash> id2;
    id1.reserve(st.n1 * 2 + 16);
    id2.reserve(st.n2 * 2 + 16);
    for (size_t i = 0; i < st.n1; ++i) {
        id1.emplace(top1[i].first, (uint32_t)i);
        st.freq[i] = top1[i].second;
    }
    for (size_t i = 0; i < st.n2; ++i) {
        id2.emplace(top2[i].first, (uint32_t)i);
        st.freq[st.n1 + i] = top2[i].second;
    }

    std::vector<int> occ;
    occ.reserve(spans.size());
    std::string tmp_stem;
    for (const auto &sp : spans) {
        std::string_view sv((const char *)(data + sp.off), sp.len);
        int cur = -1;
        if (sp.len >= 2) {
            auto it1 = id1.find(sv);
            if (it1 != id1.end()) cur = (int)it1->second;
        }
        if (cur < 0 && sp.len >= 3 && real_p2 > 0) {
            int m = 0;
            if (decompose_span(sv, mode, m, tmp_stem) && m < max_mods && mod_active[m]) {
                auto it2 = id2.find(tmp_stem);
                if (it2 != id2.end()) cur = (int)(st.n1 + it2->second);
            }
        }
        occ.push_back(cur);
    }

    int prev = -1;
    for (int cur : occ) {
        if (cur < 0) continue;
        if (prev >= 0) {
            st.succ[prev][cur]++;
            st.pred[cur][prev]++;
            st.ctx[prev][cur * 2]++;
            st.ctx[cur][prev * 2 + 1]++;
        }
        prev = cur;
    }
    return st;
}

static void apply_transition_order(std::vector<std::pair<std::string, uint64_t>> &items,
                                   const TokenTransitionStats &st, size_t global_off,
                                   CodeOrder order) {
    const size_t m = items.size();
    if (m <= 2) return;
    std::vector<size_t> ids(m);
    std::iota(ids.begin(), ids.end(), 0);

    if (order == CodeOrder::TransPrev || order == CodeOrder::TransSucc) {
        // Cluster tokens by their dominant causal neighbour.  The neighbour
        // reference order itself is frequency/lexicographic over the union of
        // both token banks, keeping the permutation input-driven and stable.
        const size_t n = st.n1 + st.n2;
        std::vector<size_t> ref(n);
        std::iota(ref.begin(), ref.end(), 0);
        std::sort(ref.begin(), ref.end(), [&](size_t a, size_t b) {
            if (st.freq[a] != st.freq[b]) return st.freq[a] > st.freq[b];
            return a < b;
        });
        std::vector<size_t> ref_rank(n);
        for (size_t i = 0; i < n; ++i) ref_rank[ref[i]] = i;
        std::stable_sort(ids.begin(), ids.end(), [&](size_t ia, size_t ib) {
            auto dom = [&](size_t x) -> size_t {
                int g = (int)(global_off + x);
                const auto &mp = (order == CodeOrder::TransPrev) ? st.pred[g] : st.succ[g];
                int best = -1;
                uint32_t bc = 0;
                for (const auto &kv : mp) {
                    if (kv.second > bc || (kv.second == bc && best >= 0 && ref_rank[kv.first] < ref_rank[best])) {
                        best = kv.first;
                        bc = kv.second;
                    }
                }
                return best >= 0 ? ref_rank[best] : n;
            };
            size_t da = dom(ia), db = dom(ib);
            if (da != db) return da < db;
            if (items[ia].second != items[ib].second) return items[ia].second > items[ib].second;
            return items[ia].first < items[ib].first;
        });
    } else {
        // Greedy nearest-neighbour/context-similarity ordering.  For TransCtx the
        // affinity is cosine similarity of sparse left/right causal context
        // distributions; for TransChain it is direct normalized transition mass.
        auto dot_ctx = [&](int a, int b) -> long double {
            const auto *pa = &st.ctx[a], *pb = &st.ctx[b];
            if (pa->size() > pb->size()) std::swap(pa, pb);
            uint64_t dot = 0;
            for (const auto &kv : *pa) {
                auto it = pb->find(kv.first);
                if (it != pb->end()) dot += (uint64_t)kv.second * it->second;
            }
            return (long double)dot;
        };
        auto direct_aff = [&](int a, int b) -> long double {
            uint64_t ab = 0, ba = 0;
            auto ia = st.succ[a].find(b);
            auto ib = st.succ[b].find(a);
            if (ia != st.succ[a].end()) ab = ia->second;
            if (ib != st.succ[b].end()) ba = ib->second;
            long double den = (long double)std::max<uint64_t>(1, st.freq[a] + st.freq[b]);
            return (long double)(ab + ba) / den;
        };
        std::vector<long double> norm(st.n1 + st.n2, 0.0);
        if (order == CodeOrder::TransCtx) {
            for (size_t i = 0; i < norm.size(); ++i) {
                uint64_t q = 0;
                for (const auto &kv : st.ctx[i]) q += (uint64_t)kv.second * kv.second;
                norm[i] = std::sqrt((long double)q);
            }
        }
        auto seed_cmp = [&](size_t a, size_t b) {
            if (items[a].second != items[b].second) return items[a].second > items[b].second;
            return items[a].first < items[b].first;
        };
        std::vector<size_t> remaining = ids;
        std::sort(remaining.begin(), remaining.end(), seed_cmp);
        std::vector<size_t> out;
        out.reserve(m);
        size_t cur = remaining.front();
        out.push_back(cur);
        remaining.erase(remaining.begin());
        while (!remaining.empty()) {
            int gcur = (int)(global_off + cur);
            size_t best = remaining.front();
            long double best_aff = -1.0;
            size_t best_pos = 0;
            for (size_t pos = 0; pos < remaining.size(); ++pos) {
                size_t cand = remaining[pos];
                int gc = (int)(global_off + cand);
                long double aff = 0.0;
                if (order == CodeOrder::TransCtx) {
                    long double dn = norm[gcur] * norm[gc];
                    if (dn > 0.0) aff = dot_ctx(gcur, gc) / dn;
                } else {
                    aff = direct_aff(gcur, gc);
                }
                if (aff > best_aff || (aff == best_aff && seed_cmp(cand, best))) {
                    best_aff = aff;
                    best = cand;
                    best_pos = pos;
                }
            }
            cur = best;
            out.push_back(cur);
            remaining.erase(remaining.begin() + best_pos);
        }
        ids = std::move(out);
    }

    std::vector<std::pair<std::string, uint64_t>> reordered;
    reordered.reserve(m);
    for (size_t id : ids) reordered.push_back(std::move(items[id]));
    items = std::move(reordered);
}

// Decompose a span into (modifier 0..5, canonical bare stem) for Fold / Dual modes!
// Returns false if span is not eligible for dict2 folding.
static bool decompose_span(std::string_view sv, XfmMode mode, int &mod, std::string &stem_out) {
    if (sv.size() < 2) return false;
    if (mode == XfmMode::Subword) {
        if (sv.size() < 3) return false;
        mod = 0;
        stem_out.assign(sv.data(), sv.size());
        return true;
    }
    if (mode == XfmMode::SubwordDual) {
        if (sv[0] == ' ' && sv.size() >= 3 && sv[1] != ' ') {
            mod = 1;
            stem_out.assign(sv.data() + 1, sv.size() - 1);
            return true;
        }
        if (sv[0] != ' ' && sv.size() >= 3) {
            mod = 0;
            stem_out.assign(sv.data(), sv.size());
            return true;
        }
        return false;
    }
    // XfmMode::SubwordFold: 6-way universal prefix/case folding!
    auto is_title = [](std::string_view w) -> bool {
        if (w.size() < 2) return false;
        if (!is_upper((uint8_t)w[0])) return false;
        for (size_t i = 1; i < w.size(); ++i) if (!is_lower((uint8_t)w[i])) return false;
        return true;
    };
    auto is_all_lower = [](std::string_view w) -> bool {
        if (w.size() < 2) return false;
        for (size_t i = 0; i < w.size(); ++i) if (!is_lower((uint8_t)w[i])) return false;
        return true;
    };
    if (sv[0] == ' ' && sv.size() >= 3 && sv[1] != ' ') {
        std::string_view w = sv.substr(1);
        if (is_title(w)) {
            mod = 3; // space + Cap
            stem_out.assign(w.data(), w.size());
            stem_out[0] = (char)(stem_out[0] + 32);
            return true;
        }
        mod = 1; // space + bare
        stem_out.assign(w.data(), w.size());
        return true;
    }
    if (sv[0] == '_' && sv.size() >= 3 && is_all_lower(sv.substr(1))) {
        mod = 4; // '_' + lower stem
        stem_out.assign(sv.data() + 1, sv.size() - 1);
        return true;
    }
    if (sv[0] == '.' && sv.size() >= 3) {
        if (is_all_lower(sv.substr(1))) {
            mod = 5; // '.' + lower stem
            stem_out.assign(sv.data() + 1, sv.size() - 1);
            return true;
        }
        if (is_title(sv.substr(1))) {
            mod = 7; // '.' + Cap(stem)
            stem_out.assign(sv.data() + 1, sv.size() - 1);
            stem_out[0] = (char)(stem_out[0] + 32);
            return true;
        }
    }
    if (sv[0] == '(' && sv.size() >= 3 && is_all_lower(sv.substr(1))) {
        mod = 6; // '(' + lower stem
        stem_out.assign(sv.data() + 1, sv.size() - 1);
        return true;
    }
    if (sv[0] != ' ' && sv.size() >= 3) {
        if (is_title(sv)) {
            mod = 2; // Cap
            stem_out.assign(sv.data(), sv.size());
            stem_out[0] = (char)(stem_out[0] + 32);
            return true;
        }
        mod = 0; // bare
        stem_out.assign(sv.data(), sv.size());
        return true;
    }
    return false;
}

static bool build_and_encode_subword(const uint8_t *data, size_t n, const XfmConfig &cfg,
                                     DynDict &dict, std::vector<uint8_t> &xfm_out) {
    std::array<uint64_t, 256> raw_freq{};
    for (size_t i = 0; i < n; ++i) raw_freq[data[i]]++;

    int rare_cnt = 0;
    uint64_t rare_thr = std::max<uint64_t>(4, n / 2000);
    for (int b = 0; b < 256; ++b) if (raw_freq[b] <= rare_thr) ++rare_cnt;
    if (rare_cnt < 16) return false;

    int max_mods = (cfg.mode == XfmMode::Subword) ? 1 : (cfg.mode == XfmMode::SubwordDual ? 2 : std::clamp(cfg.max_mods, 1, NUM_MODS));
    std::vector<Span> spans;
    tokenize_subword(data, n, (cfg.mode == XfmMode::SubwordFold) ? max_mods : 0, cfg.merge_brackets, spans);
    if (cfg.phrase_mode == 4) {
        // Two-pass syntax alignment: recompose frequent intra-word chains first,
        // then attach only the strongest trailing-punctuation idioms.  The two
        // shapes have very different frequency scales, so independent frequency
        // gates avoid punctuation crowding out morphological atoms.
        int eff_phrase_max = cfg.phrase_max;
        if (cfg.phrase_max == 8 && n >= (2u << 20) && n < (8u << 20)) eff_phrase_max = 12;
        int first_quota = (cfg.phrase_max1 > 0) ? cfg.phrase_max1 : std::max(1, eff_phrase_max / 2);
        merge_phrase_spans(data, spans, 1, cfg.phrase_min, first_quota,
                           cfg.phrase_len, cfg.phrase_score, 1);
        // Large inputs saturate the 2-byte stem dictionary.  There the broad
        // punctuation pass displaces more valuable stems, so keep only the
        // conservative intra-word pass; small inputs still have spare capacity.
        if (n < (2u << 20)) {
            merge_phrase_spans(data, spans, 1, cfg.phrase_min, cfg.phrase_max,
                               cfg.phrase_len, cfg.phrase_score, 2);
        }
    } else {
        int eff_phrase_max = cfg.phrase_max;
        if (cfg.phrase_max == 8 && n >= (2u << 20) && n < (8u << 20)) eff_phrase_max = 12;
        merge_phrase_spans(data, spans, cfg.phrase_mode, cfg.phrase_min, eff_phrase_max,
                           cfg.phrase_len, cfg.phrase_score, cfg.phrase_shape);
    }

    std::unordered_map<std::string_view, uint64_t, StrViewHash> exact_cnt;
    exact_cnt.reserve(std::min<size_t>(spans.size() / 2 + 1024, 200000));
    for (const auto &sp : spans) {
        if (sp.len >= 2) {
            exact_cnt[std::string_view((const char *)(data + sp.off), sp.len)]++;
        }
    }

    // Gather pool of available code bytes grouped cleanly by high nibble
    std::vector<uint8_t> zero_raw;
    for (int b = 0; b < 256; ++b) if (raw_freq[b] == 0) zero_raw.push_back((uint8_t)b);

    // Compute residual literal byte frequencies for reclaim_mode 1 or 2!
    // In reclaim_mode 2 (residual-zero ONLY!), we ONLY reclaim bytes that are 100% covered
    // by multi-byte UTF-8 tokens we guarantee to place into dict1/dict2 -> ZERO escapes!
    std::array<uint64_t, 256> res_freq{};
    for (const auto &sp : spans) {
        bool covered = false;
        if (sp.len >= 2) {
            auto it = exact_cnt.find(std::string_view((const char *)(data + sp.off), sp.len));
            if (it != exact_cnt.end()) {
                uint8_t c0 = data[sp.off];
                bool is_u = (c0 >= 128) || (c0 == ' ' && sp.len >= 3 && data[sp.off + 1] >= 128);
                if (cfg.reclaim_mode == 2) {
                    // Only mark >=3-byte UTF-8 tokens (guaranteed to enter dict1/dict2 -> ZERO escapes!)
                    if (is_u && sp.len >= 3 && it->second >= 2) covered = true;
                } else if (cfg.reclaim_mode == 1) {
                    if (it->second >= (uint64_t)(is_u ? 4 : cfg.min_freq2)) covered = true;
                }
            }
        }
        if (!covered) {
            for (size_t k = 0; k < sp.len; ++k) res_freq[data[sp.off + k]]++;
        }
    }

    std::vector<uint8_t> pool;
    dict.has_esc = false;
    dict.esc_byte = 0;

    if (cfg.reclaim_mode == 0) {
        pool = zero_raw;
    } else if (cfg.reclaim_mode == 2) {
        // Reclaim ALL bytes with res_freq == 0 (raw_freq == 0 OR 100% inside multi-byte UTF-8 tokens!)
        // Keep 1 safety escape byte ONLY if needed (checked after encoding!)
        std::vector<uint8_t> zero_res;
        for (int b = 0; b < 256; ++b) if (res_freq[b] == 0) zero_res.push_back((uint8_t)b);
        if (!zero_res.empty()) {
            // Keep 1 zero_raw byte as safety ESC in case a rare UTF-8 token misses dict2 cap
            if (!zero_raw.empty()) {
                std::array<int, 16> nc{};
                for (uint8_t b : zero_res) nc[b >> 4]++;
                int epos = 0;
                for (size_t i = 1; i < zero_raw.size(); ++i) {
                    if (nc[zero_raw[i] >> 4] < nc[zero_raw[epos] >> 4]) epos = (int)i;
                }
                dict.has_esc = true;
                dict.esc_byte = zero_raw[epos];
                for (uint8_t b : zero_res) if (b != dict.esc_byte) pool.push_back(b);
            } else {
                pool = zero_res;
            }
        }
    } else {
        // reclaim_mode == 1: rare bytes <= n / 20000
        uint64_t max_res = (cfg.reclaim_max > 0) ? (uint64_t)cfg.reclaim_max : std::max<uint64_t>(2, n / 20000);
        if (!zero_raw.empty()) {
            dict.has_esc = true;
            dict.esc_byte = zero_raw.back();
            for (size_t i = 0; i + 1 < zero_raw.size(); ++i) pool.push_back(zero_raw[i]);
            std::vector<int> rare_order(256);
            std::iota(rare_order.begin(), rare_order.end(), 0);
            std::stable_sort(rare_order.begin(), rare_order.end(), [&](int a, int b) {
                if (res_freq[a] != res_freq[b]) return res_freq[a] < res_freq[b];
                if (raw_freq[a] != raw_freq[b]) return raw_freq[a] < raw_freq[b];
                return a < b;
            });
            int cap = std::clamp(cfg.reclaim_cap, 16, 240);
            for (int b : rare_order) {
                if ((int)pool.size() >= cap) break;
                if (raw_freq[b] > 0 && res_freq[b] <= max_res) pool.push_back((uint8_t)b);
            }
        }
    }

    if (pool.size() < 16) {
        // Fallback for dense files with a few ultra-rare bytes
        std::vector<int> by_f(256);
        std::iota(by_f.begin(), by_f.end(), 0);
        std::stable_sort(by_f.begin(), by_f.end(), [&](int a, int b) { return raw_freq[a] < raw_freq[b]; });
        uint64_t max_rare = std::max<uint64_t>(4, n / 5000);
        if (raw_freq[by_f[0]] <= max_rare) {
            pool.clear();
            dict.has_esc = true;
            dict.esc_byte = (uint8_t)by_f[0];
            for (int i = 1; i < 256 && pool.size() < 96; ++i) {
                if (raw_freq[by_f[i]] <= max_rare) pool.push_back((uint8_t)by_f[i]);
                else break;
            }
        }
    }

    // Group pool by high nibble (fullest high-nibble blocks first)
    std::array<std::vector<uint8_t>, 16> by_nib;
    for (uint8_t b : pool) by_nib[b >> 4].push_back(b);
    std::vector<int> nib_order(16);
    std::iota(nib_order.begin(), nib_order.end(), 0);
    std::stable_sort(nib_order.begin(), nib_order.end(), [&](int a, int b) {
        return by_nib[a].size() > by_nib[b].size();
    });
    std::vector<uint8_t> ordered;
    ordered.reserve(pool.size());
    for (int nib : nib_order) {
        for (uint8_t b : by_nib[nib]) ordered.push_back(b);
    }
    int avail = (int)ordered.size();
    if (avail < 8) return false;

    // 1. Score all exact spans for dict1 (1-byte tokens)
    int eff_mf1 = (n < 131072) ? std::max(cfg.min_freq1, 10) : cfg.min_freq1;
    int eff_c1_mult = (n < 131072) ? 6 : 3;
    int eff_c1_bias = (n < 131072) ? 28 : 12;
    if (cfg.cost1_mult > 0) eff_c1_mult = cfg.cost1_mult;
    if (cfg.cost1_bias >= 0) eff_c1_bias = cfg.cost1_bias;
    struct Cand1 { std::string s; uint64_t freq; int64_t score; };
    std::vector<Cand1> cands1;
    cands1.reserve(exact_cnt.size());
    for (const auto &kv : exact_cnt) {
        int64_t f = (int64_t)kv.second;
        int64_t len = (int64_t)kv.first.size();
        if (f < eff_mf1) continue;
        int64_t sc = f * (len - 1) - (eff_c1_mult * len + eff_c1_bias);
        if (sc > 0) cands1.push_back({std::string(kv.first), kv.second, sc});
    }
    std::sort(cands1.begin(), cands1.end(), [](const Cand1 &a, const Cand1 &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.s < b.s;
    });

    // Determine active modifiers and p2 adaptively!
    int eff_max_p2 = (n < 65536) ? 0 : cfg.max_p2;
    int tent_p2 = (cfg.max_n2 > 0 && eff_max_p2 > 0)
        ? std::min(eff_max_p2, std::max(1, (avail - 64) / std::max(1, max_mods)))
        : 0;
    if (avail < 64 && tent_p2 > 0) tent_p2 = std::min(eff_max_p2, std::max(0, (avail - 16) / max_mods));

    int tent_n1 = std::max(8, avail - tent_p2 * max_mods);
    std::unordered_map<std::string_view, int32_t, StrViewHash> tent_d1;
    tent_d1.reserve((size_t)tent_n1 * 2 + 16);
    for (size_t i = 0; i < cands1.size() && (int)i < tent_n1; ++i) {
        tent_d1.emplace(cands1[i].s, (int32_t)i);
    }

    // Aggregate stems across all modifiers (excluding tokens already in tent_d1)
    struct StemStats { std::array<uint64_t, NUM_MODS> f{}; };
    std::unordered_map<std::string, StemStats> stems;
    stems.reserve((n > (3ULL * 1024 * 1024) / 2 ? exact_cnt.size() : exact_cnt.size() / 2) + 64);
    std::string tmp_stem;
    for (const auto &kv : exact_cnt) {
        if (tent_d1.count(kv.first)) continue;
        int m = 0;
        if (decompose_span(kv.first, cfg.mode, m, tmp_stem) && m < max_mods) {
            stems[tmp_stem].f[m] += kv.second;
        }
    }

    // Decide which modifiers 1..max_mods-1 are worth spending p2 prefix bytes on!
    std::array<bool, NUM_MODS> mod_active{};
    mod_active[0] = (tent_p2 > 0);
    if (tent_p2 > 0 && max_mods > 1) {
        std::array<int64_t, NUM_MODS> mod_sav{};
        for (const auto &kv : stems) {
            int64_t len = (int64_t)kv.first.size();
            for (int m = 1; m < max_mods; ++m) {
                uint64_t f = kv.second.f[m];
                if (f == 0) continue;
                int64_t orig_len = len + ((m != 0 && m != 2) ? 1 : 0);
                if (orig_len >= 3) mod_sav[m] += (int64_t)f * (orig_len - 2);
            }
        }
        int64_t marginal_1b = 0;
        for (int k = 0; k < tent_p2 && (size_t)(tent_n1 + k) < cands1.size(); ++k) {
            marginal_1b += (int64_t)cands1[tent_n1 + k].freq;
        }
        for (int m = 1; m < max_mods; ++m) {
            if (mod_sav[m] > std::max<int64_t>(200, marginal_1b)) {
                mod_active[m] = true;
            }
        }
    }

    for (int m = 0; m < NUM_MODS; ++m) {
        if (cfg.mod_disable & (1 << m)) mod_active[m] = false;
    }
    int num_active_mods = 0;
    for (int m = 0; m < NUM_MODS; ++m) if (mod_active[m]) ++num_active_mods;

    // Helper to build top2 given exact excluded dict1 set!
    auto build_top2 = [&](const std::unordered_map<std::string_view, int32_t, StrViewHash> &excl_d1,
                          size_t max_n2_cap) -> std::vector<std::pair<std::string, uint64_t>> {
        std::unordered_map<std::string, StemStats> st;
        st.reserve((n > (3ULL * 1024 * 1024) / 2 ? exact_cnt.size() : exact_cnt.size() / 2) + 64);
        for (const auto &kv : exact_cnt) {
            if (excl_d1.count(kv.first)) continue;
            int m = 0;
            if (decompose_span(kv.first, cfg.mode, m, tmp_stem) && m < max_mods && mod_active[m]) {
                st[tmp_stem].f[m] += kv.second;
            }
        }
        struct Cand2 { std::string s; uint64_t uses; int64_t score; bool must_utf8; };
        std::vector<Cand2> c2;
        c2.reserve(st.size());
        for (const auto &kv : st) {
            int64_t len = (int64_t)kv.first.size();
            uint64_t uses = 0;
            int64_t gross = 0;
            for (int m = 0; m < NUM_MODS; ++m) {
                if (!mod_active[m]) continue;
                uint64_t f = kv.second.f[m];
                if (f == 0) continue;
                int64_t orig_len = len + ((m != 0 && m != 2) ? 1 : 0);
                if (orig_len >= 3) {
                    uses += f;
                    gross += (int64_t)f * (orig_len - 2);
                }
            }
            bool is_u = ((uint8_t)kv.first[0] >= 128);
            bool must_u = (cfg.reclaim_mode == 2 && is_u && uses >= 2);
            int eff_cost2_mult = cfg.cost2_mult > 0 ? cfg.cost2_mult : 2;
            int64_t sc = gross - ((int64_t)eff_cost2_mult * len + cfg.min_save_2b);
            if (must_u || ((int64_t)uses >= cfg.min_freq2 && sc > 0)) {
                c2.push_back({kv.first, uses, sc, must_u});
            }
        }
        std::sort(c2.begin(), c2.end(), [](const Cand2 &a, const Cand2 &b) {
            if (a.must_utf8 != b.must_utf8) return a.must_utf8 > b.must_utf8;
            if (a.score != b.score) return a.score > b.score;
            return a.s < b.s;
        });
        std::vector<std::pair<std::string, uint64_t>> res;
        res.reserve(std::min(c2.size(), max_n2_cap));
        for (size_t i = 0; i < c2.size() && res.size() < max_n2_cap; ++i) {
            res.push_back({std::move(c2[i].s), c2[i].uses});
        }
        return res;
    };

    size_t max_n2 = (tent_p2 > 0) ? std::min<size_t>((size_t)cfg.max_n2, (size_t)tent_p2 * 256u) : 0;
    auto top2 = build_top2(tent_d1, max_n2);

    // Exact p2 needed and exact n1 budget!
    size_t real_p2 = (top2.size() + 255) / 256;
    if (real_p2 == 0) {
        for (int m = 0; m < NUM_MODS; ++m) mod_active[m] = false;
        num_active_mods = 0;
    }
    size_t used_prefix_bytes = real_p2 * (size_t)num_active_mods;
    size_t max_n1 = (avail > (int)used_prefix_bytes) ? (size_t)(avail - used_prefix_bytes) : 0;

    // Recompute top1 up to max_n1 and rebuild top2 excluding final top1 (ZERO dict1/dict2 duplication!)
    std::vector<std::pair<std::string, uint64_t>> top1;
    top1.reserve(std::min(cands1.size(), max_n1));
    std::unordered_map<std::string_view, int32_t, StrViewHash> final_d1;
    final_d1.reserve(max_n1 * 2 + 16);
    for (size_t i = 0; i < cands1.size() && top1.size() < max_n1; ++i) {
        top1.push_back({std::string(cands1[i].s), cands1[i].freq});
        final_d1.emplace(cands1[i].s, (int32_t)i);
    }
    if (real_p2 > 0) {
        top2 = build_top2(final_d1, std::min<size_t>((size_t)cfg.max_n2, real_p2 * 256u));
        real_p2 = (top2.size() + 255) / 256;
        if (real_p2 == 0) {
            for (int m = 0; m < NUM_MODS; ++m) mod_active[m] = false;
            num_active_mods = 0;
        }
    }

    // Assign prefix bytes from fullest high-nibble block(s), and codes1 from remaining!
    for (int m = 0; m < NUM_MODS; ++m) dict.mod_prefixes[m].clear();
    size_t cursor = 0;
    for (int m = 0; m < NUM_MODS; ++m) {
        if (mod_active[m]) {
            dict.mod_prefixes[m].assign(ordered.begin() + cursor, ordered.begin() + cursor + real_p2);
            cursor += real_p2;
        }
    }
    dict.codes1.assign(ordered.begin() + cursor, ordered.end());

    // Pass B (Exact Zero-Escape Residual Reclamation!):
    // Check EXACT residual literal frequencies under (top1, top2); any byte b with actual_res[b] == 0
    // not yet in used code bytes can be added to dict.codes1 with ZERO escapes (monotonicity guarantee)!
    if (cfg.reclaim_mode == 2 && top1.size() < cands1.size()) {
        std::array<uint8_t, 256> used_byte{};
        if (dict.has_esc) used_byte[dict.esc_byte] = 1;
        for (int m = 0; m < NUM_MODS; ++m) for (uint8_t b : dict.mod_prefixes[m]) used_byte[b] = 1;
        for (uint8_t b : dict.codes1) used_byte[b] = 1;

        std::unordered_map<std::string_view, int, StrViewHash> t2_set;
        t2_set.reserve(top2.size() * 2 + 16);
        for (const auto &kv : top2) t2_set.emplace(kv.first, 1);

        std::array<uint64_t, 256> exact_res{};
        for (const auto &sp : spans) {
            std::string_view sv((const char *)(data + sp.off), sp.len);
            if (sp.len >= 2 && final_d1.count(sv)) continue;
            if (sp.len >= 3 && real_p2 > 0) {
                int m = 0;
                if (decompose_span(sv, cfg.mode, m, tmp_stem) && m < max_mods && mod_active[m] && t2_set.count(tmp_stem)) {
                    continue;
                }
            }
            for (size_t k = 0; k < sp.len; ++k) exact_res[data[sp.off + k]]++;
        }
        std::vector<uint8_t> extra_free;
        for (int b = 0; b < 256; ++b) {
            if (!used_byte[b] && exact_res[b] == 0) extra_free.push_back((uint8_t)b);
        }
        if (!extra_free.empty()) {
            // Merge extra_free into dict.codes1 and re-group codes1 by high nibble!
            for (uint8_t b : extra_free) dict.codes1.push_back(b);
            std::array<std::vector<uint8_t>, 16> cb;
            for (uint8_t b : dict.codes1) cb[b >> 4].push_back(b);
            std::vector<int> co(16);
            std::iota(co.begin(), co.end(), 0);
            std::stable_sort(co.begin(), co.end(), [&](int a, int b) { return cb[a].size() > cb[b].size(); });
            dict.codes1.clear();
            for (int nib : co) for (uint8_t b : cb[nib]) dict.codes1.push_back(b);
            // Pull additional tokens into top1 (never removing from top2 so exact_res stays 0!)
            for (size_t i = top1.size(); i < cands1.size() && top1.size() < dict.codes1.size(); ++i) {
                if (!final_d1.count(cands1[i].s)) {
                    top1.push_back({std::string(cands1[i].s), cands1[i].freq});
                    final_d1.emplace(cands1[i].s, (int32_t)top1.size());
                }
            }
        }
    }

    // Zero-escape safety-byte reclamation.  The escape byte is only a marker;
    // when the exact causal encoding simulation proves that no literal byte
    // needs escaping, the marker never occurs in the transformed stream.  It
    // can therefore become one additional one-byte dictionary code, coverage
    // strictly increases, and the zero-escape invariant is preserved.
    if (cfg.esc_reclaim != 0 && dict.has_esc && top1.size() < cands1.size()) {
        std::unordered_map<std::string_view, uint8_t, StrViewHash> sim2;
        sim2.reserve(top2.size() * 2 + 16);
        for (const auto &kv : top2) sim2.emplace(kv.first, 1);
        uint64_t simulated_escapes = 0;
        for (const auto &sp : spans) {
            std::string_view sv((const char *)(data + sp.off), sp.len);
            bool covered = false;
            if (sp.len >= 2 && final_d1.count(sv)) covered = true;
            if (!covered && sp.len >= 3 && real_p2 > 0) {
                int m = 0;
                if (decompose_span(sv, cfg.mode, m, tmp_stem) && m < max_mods && mod_active[m] && sim2.count(tmp_stem)) {
                    covered = true;
                }
            }
            if (!covered) {
                for (size_t k = 0; k < sp.len; ++k) {
                    uint8_t b = data[sp.off + k];
                    if (dict.role[b] != 0) ++simulated_escapes;
                }
            }
        }
        if (simulated_escapes == 0) {
            size_t add = cands1.size();
            for (size_t i = 0; i < cands1.size(); ++i) {
                if (!final_d1.count(cands1[i].s)) {
                    add = i;
                    break;
                }
            }
            if (add < cands1.size()) {
                dict.codes1.push_back(dict.esc_byte);
                top1.push_back({cands1[add].s, cands1[add].freq});
                final_d1.emplace(cands1[add].s, (int32_t)top1.size());
                dict.has_esc = false;
                dict.esc_byte = 0;
                dict.build_tables();
            }
        }
    }

    if (is_transition_order(cfg.order1) || is_transition_order(cfg.order2)) {
        TokenTransitionStats trans = collect_token_transitions(
            data, spans, cfg.mode, max_mods, real_p2, mod_active, top1, top2);
        if (is_transition_order(cfg.order1)) apply_transition_order(top1, trans, 0, cfg.order1);
        else order_tokens(top1, cfg.order1);
        if (is_transition_order(cfg.order2)) apply_transition_order(top2, trans, top1.size(), cfg.order2);
        else order_tokens(top2, cfg.order2);
    } else {
        order_tokens(top1, cfg.order1);
        order_tokens(top2, cfg.order2);
    }

    dict.codes1.resize(top1.size());
    dict.dict1.clear();
    dict.dict1.reserve(top1.size());
    for (auto &kv : top1) dict.dict1.push_back(std::move(kv.first));
    dict.dict2.clear();
    dict.dict2.reserve(top2.size());
    for (auto &kv : top2) dict.dict2.push_back(std::move(kv.first));
    dict.active = true;
    dict.build_tables();

    std::unordered_map<std::string_view, uint8_t, StrViewHash> lut1;
    lut1.reserve(dict.dict1.size() * 2 + 16);
    for (size_t i = 0; i < dict.dict1.size(); ++i) lut1.emplace(dict.dict1[i], dict.codes1[i]);

    std::unordered_map<std::string_view, uint32_t, StrViewHash> lut2;
    lut2.reserve(dict.dict2.size() * 2 + 16);
    for (size_t i = 0; i < dict.dict2.size(); ++i) lut2.emplace(dict.dict2[i], (uint32_t)i);

    xfm_out.clear();
    xfm_out.reserve(n / 2 + 1024);
    uint64_t actual_escapes = 0;

    for (const auto &sp : spans) {
        std::string_view sv((const char *)(data + sp.off), sp.len);
        if (sp.len >= 2) {
            auto it1 = lut1.find(sv);
            if (it1 != lut1.end()) {
                xfm_out.push_back(it1->second);
                continue;
            }
            if (sp.len >= 3 && real_p2 > 0) {
                int m = 0;
                if (decompose_span(sv, cfg.mode, m, tmp_stem) && mod_active[m]) {
                    auto it2 = lut2.find(tmp_stem);
                    if (it2 != lut2.end()) {
                        uint32_t id = it2->second;
                        xfm_out.push_back(dict.mod_prefixes[m][id >> 8]);
                        xfm_out.push_back((uint8_t)(id & 0xFF));
                        continue;
                    }
                }
            }
        }
        for (size_t k = 0; k < sp.len; ++k) {
            uint8_t b = data[sp.off + k];
            if (dict.role[b] != 0) {
                if (!dict.has_esc) return false;
                xfm_out.push_back(dict.esc_byte);
                ++actual_escapes;
            }
            xfm_out.push_back(b);
        }
    }

    if (dict.has_esc && actual_escapes == 0) {
        dict.has_esc = false;
        dict.esc_byte = 0;
        dict.build_tables();
    }

    return true;
}

// ---------------------------------------------------------------------------
// Ultra-fast Inverse Transform (> 500 MB/s!)
// ---------------------------------------------------------------------------
static bool inverse_transform(const uint8_t *xfm, size_t xlen, const DynDict &d,
                              std::vector<uint8_t> &raw_out, uint64_t expected_raw) {
    raw_out.clear();
    raw_out.reserve(expected_raw);
    size_t i = 0;
    while (i < xlen) {
        uint8_t b = xfm[i++];
        uint8_t r = d.role[b];
        if (r == 0) {
            raw_out.push_back(b);
        } else if (r == 1) {
            if (i >= xlen) return false;
            raw_out.push_back(xfm[i++]);
        } else if (r == 2) {
            uint8_t id = d.code_idx[b];
            const std::string &s = d.dict1[id];
            raw_out.insert(raw_out.end(), s.begin(), s.end());
        } else {
            int mod = (int)r - 3;
            if (i >= xlen) return false;
            uint8_t b2 = xfm[i++];
            size_t id2 = ((size_t)d.code_idx[b] << 8) | b2;
            if (id2 >= d.dict2.size()) return false;
            if (mod == 1 || mod == 3) raw_out.push_back(' ');
            else if (mod == 4) raw_out.push_back('_');
            else if (mod == 5 || mod == 7) raw_out.push_back('.');
            else if (mod == 6) raw_out.push_back('(');
            const std::string &s = d.dict2[id2];
            size_t pos_before = raw_out.size();
            raw_out.insert(raw_out.end(), s.begin(), s.end());
            if ((mod == 2 || mod == 3 || mod == 7) && !s.empty() && raw_out[pos_before] >= 'a' && raw_out[pos_before] <= 'z') {
                raw_out[pos_before] = (uint8_t)(raw_out[pos_before] - 32);
            }
        }
    }
    return raw_out.size() == expected_raw;
}

static size_t align_to_token_boundary(const uint8_t *xfm, size_t xlen, size_t target, const DynDict &d) {
    size_t i = 0;
    while (i < target && i < xlen) {
        uint8_t r = d.role[xfm[i]];
        i += (r == 1 || r >= 3) ? 2 : 1;
    }
    return std::min(i, xlen);
}

// ---------------------------------------------------------------------------
// Top-level Compress & Decompress
// ---------------------------------------------------------------------------
struct CompressResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> archive;
    uint64_t raw_size = 0;
    uint64_t stream_size = 0;
    uint64_t compressed_size = 0;
    uint32_t blocks = 0;
    uint32_t seed_len = 0;
    uint32_t seed_mode = 0;
    double xfm_seconds = 0.0;
    double total_seconds = 0.0;
    size_t dict_comp_size = 0;
    size_t dict_raw_size = 0;
    size_t dict_n1 = 0;
    size_t dict_n2 = 0;
    size_t dict_p2 = 0;
    int dict_mods = 0;
    bool dict_has_esc = false;
    bool use_xfm = false;
    uint16_t cm_bits = 0;
    bool use_nctr = false;
    int nctr_mode = 0;
    size_t nctr_members = 0;
};

inline CompressResult compress_buffer(const uint8_t *input_data, size_t input_size,
                                      int threads, int level, uint64_t block_size,
                                      const XfmConfig &cfg, int seed_kb, SeedMode seed_mode,
                                      int nctr_mode, const NeuralLaneConfig &ncfg = NeuralLaneConfig(),
                                      bool force_max_geom = false, bool select_neural = true) {
    if (select_neural && ncfg.enabled() && input_size >= 256 * 1024) {
        NeuralLaneConfig off_cfg = ncfg;
        off_cfg.mode = 0;
        CompressResult neural_r = compress_buffer(input_data, input_size, threads, level, block_size,
                                                  cfg, seed_kb, seed_mode, nctr_mode, ncfg,
                                                  true, false);
        CompressResult base_r = compress_buffer(input_data, input_size, threads, level, block_size,
                                                cfg, seed_kb, seed_mode, nctr_mode, off_cfg,
                                                true, false);
        if (base_r.ok && (!neural_r.ok || base_r.compressed_size <= neural_r.compressed_size)) return base_r;
        if (neural_r.ok) return neural_r;
        return base_r;
    }
    CompressResult result;
    if (!input_data && input_size != 0) {
        result.error = "null input buffer";
        return result;
    }
    const uint64_t fsize = (uint64_t)input_size;
    result.raw_size = fsize;
    auto t0 = std::chrono::steady_clock::now();

    DynDict dict;
    std::vector<uint8_t> xfm_data;
    std::vector<uint8_t> dict_raw, dict_comp;
    bool use_xfm = false;

    // Parse-preserving DEFLATE recompression is attempted before the text
    // subword transform.  The scanner is purely container/validation driven:
    // every accepted member has already been bit-exactly parsed, re-encoded,
    // size-checked, and CRC-checked, while all non-members remain opaque bytes.
    bool use_nctr = false;
    nctr::ZipScanResult nctr_scan;
    std::vector<uint8_t> nctr_residual;
    std::vector<uint8_t> nctr_logical;
    std::vector<uint8_t> nctr_stream;
    if (fsize >= 7) {
        try {
            nctr::ParseOptions scan_opt;
            scan_opt.enable_gif_pixel_transform = false;  // the semantic coder's GIF lane is stronger
            nctr_scan = nctr::scan_universal_deflate_members(input_data, input_size, scan_opt);
            bool gif_lane = false;
            if (nctr_scan.members.empty() && nctr_mode != 1 && fsize <= 64ull * 1024 * 1024) {
                size_t gif_bytes = 0;
                for (const NctrResGif &g : nctr_find_residual_gifs(input_data, input_size)) gif_bytes += g.len;
                gif_lane = gif_bytes * 20 >= fsize;
            }
            if (!nctr_scan.members.empty() || gif_lane) {
                nctr_residual = nctr::excise_deflate_residual(input_data, input_size, nctr_scan.members);
                nctr_logical = nctr::serialize_nctr_logical(nctr_scan.members);
                nctr_stream.reserve(nctr_residual.size() + nctr_logical.size());
                nctr_stream.insert(nctr_stream.end(), nctr_residual.begin(), nctr_residual.end());
                nctr_stream.insert(nctr_stream.end(), nctr_logical.begin(), nctr_logical.end());
                use_nctr = true;
            }
        } catch (const std::exception &) {
            use_nctr = false;
            nctr_residual.clear();
            nctr_logical.clear();
            nctr_stream.clear();
        }
    }

    XfmConfig eff_cfg = cfg;
    if (fsize > (3ULL * 1024 * 1024) / 2 && eff_cfg.max_mods == 5) eff_cfg.max_mods = 6;
    if (!use_nctr && eff_cfg.mode != XfmMode::None && fsize >= 4096) {
        bool ok = build_and_encode_subword(input_data, fsize, eff_cfg, dict, xfm_data);
        if (ok && !xfm_data.empty()) {
            dict_raw = serialize_dict(dict);
            uint64_t gate_num = FUS_XFM_GATE_NUM;
            uint64_t gate_den = FUS_XFM_GATE_DEN;
            if (fsize >= 8ULL * 1024 * 1024) {
                gate_num = 8;
                gate_den = 7;
            }
            if ((__uint128_t)(xfm_data.size() + dict_raw.size() / 2) * gate_num <= (__uint128_t)fsize * gate_den) {
                dict_comp = compress_block(dict_raw.data(), (uint32_t)dict_raw.size(), level == CMX_LEVEL ? CMX_LEVEL : -1, nullptr, 0, 7, 7);
                use_xfm = true;
            } else {
                dict = DynDict{};
                xfm_data.clear();
                dict_raw.clear();
            }
        }
    }

    auto t_xfm = std::chrono::steady_clock::now();
    double dt_xfm = std::chrono::duration<double>(t_xfm - t0).count();

    const uint8_t *stream_ptr = use_nctr ? nctr_stream.data() : (use_xfm ? xfm_data.data() : input_data);
    uint64_t stream_size = use_nctr ? (uint64_t)nctr_stream.size() : (use_xfm ? (uint64_t)xfm_data.size() : fsize);

    if (use_nctr && nctr_mode != 1) {
        try {
            bool use_virtual = (nctr_mode == 2 || nctr_mode == 4);
            bool direct_extra_bits = (nctr_mode >= 4);
            uint64_t semantic_stream_size = 0;
            uint64_t coded_residual_size = 0;
            for (nctr::ZipMember &m : nctr_scan.members) nctr::finalize_output_stats(m.parse);
            std::vector<uint8_t> zf_outer;
            const bool zipfix = pipr_zipfix::make(input_data, input_size, nctr_zipfix_members(nctr_scan.members), zf_outer);
            std::vector<uint8_t> zf_residual;
            if (zipfix) zf_residual = nctr::excise_deflate_residual(zf_outer.data(), zf_outer.size(), nctr_scan.members);
            std::vector<uint8_t> payload = compress_nctr_semantic(
                zipfix ? zf_residual : nctr_residual, nctr_logical, nctr_scan.members, nctr_pred_level(level), use_virtual,
                direct_extra_bits, semantic_stream_size, coded_residual_size, zipfix, ncfg);
            stream_size = semantic_stream_size;
            std::vector<uint8_t> header;
            write_u32(header, MAGIC);
            header.push_back(8);
            header.push_back((uint8_t)level);
            header.push_back((uint8_t)(2u | (ncfg.enabled() ? 8u : 0u))); // NCTR semantic container (+ neural bit)
            header.push_back((uint8_t)((7 & 15) | ((7 & 15) << 4)));
            write_u64(header, fsize);
            if (ncfg.enabled()) write_neural_config(header, ncfg);
            write_u64(header, stream_size);
            write_u64(header, coded_residual_size);
            write_u32(header, (uint32_t)nctr_mode);
            uint64_t total_comp = (uint64_t)header.size() + payload.size();
            result.archive = std::move(header);
            result.archive.insert(result.archive.end(), payload.begin(), payload.end());
            result.ok = true;
            result.stream_size = stream_size;
            result.compressed_size = total_comp;
            result.blocks = 1;
            result.seed_len = 0;
            result.seed_mode = (uint32_t)seed_mode;
            result.xfm_seconds = dt_xfm;
            result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            result.use_xfm = false;
            result.cm_bits = 0;
            result.use_nctr = true;
            result.nctr_mode = nctr_mode;
            result.nctr_members = nctr_scan.members.size();
            return result;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "NCTR semantic coder fallback: %s\n", e.what());
        }
    }

    const bool scale_models = stream_size > (3ULL * 1024 * 1024) / 2;
    const bool neural_max = ncfg.use_deep() && ncfg.hidden >= 128;
    const int geom_hs = ((neural_max || force_max_geom) && fsize >= 1024 * 1024) ? FUS_NEURAL_MAX_GEOM : (scale_models ? 2 : 0);
    const ModelGeom geom = ModelGeom::policy_geom(geom_hs, threads <= 1);

    uint32_t npar = 1;
    if (stream_size > 0) {
        if (block_size > 0) {
            npar = (uint32_t)((stream_size + block_size - 1) / block_size);
        } else {
            uint64_t min_payload_blk = 128 * 1024ULL;
            bool round_up = false;
            if (seed_kb != 0) {
                min_payload_blk = 512 * 1024ULL;
                if (stream_size >= 12ULL * 1024 * 1024) {
                    min_payload_blk = 4ULL * 1024 * 1024;
                    round_up = true;
                } else if (stream_size >= 4ULL * 1024 * 1024) {
                    min_payload_blk = 2ULL * 1024 * 1024;
                }
            }
            uint64_t max_blk = round_up
                ? (stream_size + min_payload_blk - 1) / min_payload_blk
                : stream_size / min_payload_blk;
            max_blk = std::max<uint64_t>(1, max_blk);
            npar = (uint32_t)std::min<uint64_t>(threads, max_blk);
        }
    }

    uint32_t seed_len = 0;
    uint64_t seed_target = 0;
    if (seed_kb < 0) {
        if (threads > 1 && npar > 1 && fsize >= 2ULL * 1024 * 1024) {
            seed_target = (fsize >= 8ULL * 1024 * 1024) ? 1024ULL * 1024 : 256ULL * 1024;
        }
    } else if (seed_kb > 0) {
        seed_target = (uint64_t)(uint32_t)seed_kb * 1024ULL;
    }

    struct BlockRange { uint64_t off; uint32_t len; };
    std::vector<BlockRange> ranges;
    if (seed_target > 0 && npar > 1 && stream_size > seed_target + 65536ULL) {
        uint64_t sl = seed_target;
        if (use_xfm) sl = align_to_token_boundary(stream_ptr, stream_size, sl, dict);
        if (sl > 0 && sl < stream_size - 65536ULL && sl <= UINT32_MAX) {
            seed_len = (uint32_t)sl;
            uint64_t rem = stream_size - seed_len;
            ranges.push_back({0, seed_len});
            uint64_t prev_off = seed_len;
            for (uint32_t i = 0; i < npar; ++i) {
                uint64_t target = seed_len + (rem * (i + 1)) / npar;
                uint64_t end = (i + 1 == npar)
                                   ? stream_size
                                   : (use_xfm ? align_to_token_boundary(stream_ptr, stream_size, target, dict) : target);
                if (end > prev_off) {
                    ranges.push_back({prev_off, (uint32_t)(end - prev_off)});
                    prev_off = end;
                }
            }
        }
    }

    if (ranges.empty()) {
        seed_len = 0;
        if (npar <= 1) {
            ranges.push_back({0, (uint32_t)stream_size});
        } else {
            uint64_t prev_off = 0;
            for (uint32_t i = 0; i < npar; ++i) {
                uint64_t target = (stream_size * (i + 1)) / npar;
                uint64_t end = (i + 1 == npar)
                                   ? stream_size
                                   : (use_xfm ? align_to_token_boundary(stream_ptr, stream_size, target, dict) : target);
                if (end > prev_off) {
                    ranges.push_back({prev_off, (uint32_t)(end - prev_off)});
                    prev_off = end;
                }
            }
        }
    }
    // Large threaded archives use a narrow causal warm-up block after the
    // serial seed.  Block lengths are archive metadata, so the decoder follows
    // the same deterministic schedule without serialized model state.
    const bool cascade_archive = scale_models && seed_len > 0 &&
        stream_size >= 4ULL * 1024 * 1024 && ranges.size() > 2;
    if (cascade_archive) {
        uint64_t warm_kb = FUS_CASCADE_WARM_KB;
        if (stream_size >= 12ULL * 1024 * 1024 && warm_kb < 2048ULL) warm_kb = 2048ULL;
        const uint64_t warm_target = warm_kb * 1024ULL;
        uint64_t warm_end = (uint64_t)seed_len + warm_target;
        if (use_xfm) warm_end = align_to_token_boundary(stream_ptr, stream_size, warm_end, dict);
        if (warm_end > (uint64_t)seed_len + 65536ULL &&
            warm_end + 65536ULL < (uint64_t)ranges[1].off + ranges[1].len) {
            const uint64_t first_end = (uint64_t)ranges[1].off + ranges[1].len;
            ranges[1].len = (uint32_t)(warm_end - ranges[1].off);
            ranges.insert(ranges.begin() + 2,
                          {warm_end, (uint32_t)(first_end - warm_end)});
        }
    }
    uint32_t nblocks = (uint32_t)ranges.size();

    uint16_t eff_bits = use_xfm ? cfg.cm_bits : 0;
    int eff_lr = use_xfm ? cfg.lr_shift : 7;
    int eff_apm = use_xfm ? cfg.apm_rate : 7;

    std::vector<CompressedBlock> comp_blocks(nblocks);
    if (seed_len > 0 && nblocks > 1) {
        std::unique_ptr<Predictor> seed_pred;
        comp_blocks[0].payload = compress_block_capture(
            stream_ptr, seed_len, level, use_xfm ? &dict : nullptr,
            eff_bits, eff_lr, eff_apm, seed_pred, geom, ncfg);
        seed_pred->set_seed_match_clone(seed_mode == SeedMode::Full);

        // Continue the seed predictor through the warm block and hand that
        // fully warmed statistical state to every later parallel worker.
        std::unique_ptr<Predictor> warm_pred;
        const Predictor *parallel_pred = seed_pred.get();
        uint32_t warm_end = seed_len;
        uint32_t first_parallel = 1;
        if (cascade_archive && nblocks > 2) {
            const uint8_t *warm_blk = stream_ptr + ranges[1].off;
            const size_t warm_rle = rle_encoded_size(warm_blk, ranges[1].len);
            const bool warm_useful_cm =
                !(ranges[1].len >= 128 && warm_rle * 16 + 32 < (size_t)ranges[1].len) &&
                !looks_white_incompressible(warm_blk, ranges[1].len);
            if (warm_useful_cm) {
                comp_blocks[1].method = METHOD_CM;
                comp_blocks[1].payload = compress_block_seeded_continuous_capture(
                    stream_ptr, (uint32_t)ranges[1].off, ranges[1].len,
                    *seed_pred, seed_mode, warm_pred);
                warm_end = (uint32_t)ranges[2].off;
                parallel_pred = warm_pred.get();
                first_parallel = 2;
            }
        }

        const uint32_t parallel_count = (nblocks > first_parallel) ? (nblocks - first_parallel) : 0;
        const uint32_t wave_a_count = (parallel_count > 1)
            ? std::max<uint32_t>(1, (uint32_t)(((uint64_t)parallel_count * FUS_CASCADE_WAVE_A_NUM) / FUS_CASCADE_WAVE_A_DEN))
            : parallel_count;
        const uint32_t wave_b_begin = first_parallel + wave_a_count;
        const uint32_t wave_scan_end = (cascade_archive && wave_b_begin < nblocks)
            ? (uint32_t)ranges[wave_b_begin].off : warm_end;

        auto compress_parallel_range = [&](uint32_t lo, uint32_t hi, const Predictor *waveb_pred) {
            if (lo >= hi) return;
            std::atomic<uint32_t> next_blk{lo};
            const int nworkers = (int)std::min<uint32_t>(threads, hi - lo);
            std::vector<std::thread> workers;
            workers.reserve(nworkers);
            for (int w = 0; w < nworkers; ++w) {
                workers.emplace_back([&]() {
                    while (true) {
                        uint32_t bi = next_blk.fetch_add(1);
                        if (bi >= hi) break;
                        if (cascade_archive) {
                            const bool wave_b = (bi >= wave_b_begin);
                            const uint32_t scan_end = wave_b ? wave_scan_end : warm_end;
                            const bool refreshed = wave_b && waveb_pred != nullptr;
                            const uint32_t scan_begin = refreshed ? scan_end : warm_end;
                            const Predictor &base_pred = refreshed ? *waveb_pred : *parallel_pred;
                            comp_blocks[bi] = compress_block_seeded_global_auto(
                                stream_ptr, (uint32_t)ranges[bi].off, ranges[bi].len,
                                scan_begin, scan_end, base_pred, seed_mode, ncfg);
                        } else {
                            comp_blocks[bi] = compress_block_seeded_auto(
                                stream_ptr, seed_len,
                                stream_ptr + ranges[bi].off, ranges[bi].len,
                                *seed_pred, seed_mode, ncfg);
                        }
                    }
                });
            }
            for (auto &th : workers) th.join();
        };

        if (cascade_archive) {
            compress_parallel_range(first_parallel, std::min(wave_b_begin, nblocks), nullptr);
            if (wave_b_begin < nblocks) {
                std::unique_ptr<Predictor> wavea_pred = std::make_unique<Predictor>(*parallel_pred);
                train_known_bytes(*wavea_pred, stream_ptr, warm_end, wave_scan_end);
                uint32_t trained_end = wave_scan_end;
                for (uint32_t bi = wave_b_begin; bi < nblocks; ++bi) {
                    comp_blocks[bi] = compress_block_seeded_global_auto(
                        stream_ptr, (uint32_t)ranges[bi].off, ranges[bi].len,
                        trained_end, trained_end, *wavea_pred, seed_mode, ncfg);
                    train_known_bytes(*wavea_pred, stream_ptr, trained_end,
                                      trained_end + ranges[bi].len);
                    trained_end += ranges[bi].len;
                }
            }
        } else {
            compress_parallel_range(first_parallel, nblocks, nullptr);
        }
    } else {
        std::atomic<uint32_t> next_blk{0};
        int nworkers = (int)std::min<uint32_t>(threads, nblocks);
        std::vector<std::thread> workers;
        workers.reserve(nworkers);
        for (int w = 0; w < nworkers; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    uint32_t bi = next_blk.fetch_add(1);
                    if (bi >= nblocks) break;
                    comp_blocks[bi] = compress_block_auto(
                        stream_ptr + ranges[bi].off, ranges[bi].len, level,
                        use_xfm ? &dict : nullptr, eff_bits, eff_lr, eff_apm, geom, ncfg);
                }
            });
        }
        for (auto &th : workers) th.join();
    }

    // Serialize framed archive
    std::vector<uint8_t> header;
    write_u32(header, MAGIC);
    uint8_t archive_version = use_nctr ? 7 : ((seed_len > 0) ? 6 : 5);
    header.push_back(archive_version);
    header.push_back((uint8_t)level);
    header.push_back((uint8_t)((use_xfm ? 1u : 0u) | (use_nctr ? 2u : 0u) | (ncfg.enabled() ? 8u : 0u) |
                               (cascade_archive ? 128u : 0u) | ((uint8_t)geom.policy_id() << 4)));
    header.push_back((uint8_t)((eff_lr & 15) | ((eff_apm & 15) << 4)));
    write_u64(header, fsize);
    if (ncfg.enabled()) write_neural_config(header, ncfg);
    if (use_xfm) {
        write_u16(header, eff_bits);
        write_u64(header, stream_size);
        write_u32(header, (uint32_t)dict_raw.size());
        write_u32(header, (uint32_t)dict_comp.size());
    } else if (use_nctr) {
        write_u64(header, stream_size);
        write_u64(header, (uint64_t)nctr_residual.size());
    }
    write_u32(header, nblocks);
    if (seed_len > 0 || archive_version >= 7) {
        write_u32(header, seed_len);
        write_u32(header, (uint32_t)seed_mode);
    }
    for (uint32_t i = 0; i < nblocks; ++i) {
        write_u32(header, ranges[i].len);
        write_u32(header, (uint32_t)comp_blocks[i].payload.size());
        header.push_back(comp_blocks[i].method);
    }

    uint64_t total_comp = header.size() + (use_xfm ? dict_comp.size() : 0);
    for (uint32_t i = 0; i < nblocks; ++i) total_comp += comp_blocks[i].payload.size();

    result.archive = std::move(header);
    if (use_xfm && !dict_comp.empty()) {
        result.archive.insert(result.archive.end(), dict_comp.begin(), dict_comp.end());
    }
    for (uint32_t i = 0; i < nblocks; ++i) {
        result.archive.insert(result.archive.end(), comp_blocks[i].payload.begin(), comp_blocks[i].payload.end());
    }

    int nmods = 0;
    for (int m = 0; m < NUM_MODS; ++m) if (!dict.mod_prefixes[m].empty()) ++nmods;
    result.ok = true;
    result.stream_size = stream_size;
    result.compressed_size = total_comp;
    result.blocks = nblocks;
    result.seed_len = seed_len;
    result.seed_mode = (uint32_t)seed_mode;
    result.xfm_seconds = dt_xfm;
    result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    result.dict_comp_size = dict_comp.size();
    result.dict_raw_size = dict_raw.size();
    result.dict_n1 = dict.dict1.size();
    result.dict_n2 = dict.dict2.size();
    result.dict_p2 = dict.p2;
    result.dict_mods = nmods;
    result.dict_has_esc = dict.has_esc;
    result.use_xfm = use_xfm;
    result.cm_bits = eff_bits;
    result.use_nctr = use_nctr;
    result.nctr_mode = use_nctr ? 1 : 0;
    result.nctr_members = nctr_scan.members.size();
    return result;
}

#ifndef PIPR_EMBEDDED_LIB
static int run_compress(const std::string &inpath, const std::string &outpath,
                        int threads, int level, uint64_t block_size, uint64_t max_bytes,
                        const XfmConfig &cfg, int seed_kb, SeedMode seed_mode, int nctr_mode,
                        const NeuralLaneConfig &ncfg = NeuralLaneConfig()) {
    std::ifstream fin(inpath, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", inpath.c_str()); return 1; }
    uint64_t fsize = (uint64_t)fin.tellg();
    if (max_bytes > 0 && max_bytes < fsize) fsize = max_bytes;
    fin.seekg(0);
    std::vector<uint8_t> data((size_t)fsize);
    if (fsize > 0) fin.read((char *)data.data(), (std::streamsize)fsize);
    fin.close();

    CompressResult result = compress_buffer(data.data(), data.size(), threads, level, block_size,
                                            cfg, seed_kb, seed_mode, nctr_mode, ncfg);
    if (!result.ok) {
        std::fprintf(stderr, "compression failed: %s\n", result.error.c_str());
        return 1;
    }
    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (!result.archive.empty()) {
        fout.write((const char *)result.archive.data(), (std::streamsize)result.archive.size());
    }
    fout.close();

    const double shrink = result.stream_size ? (double)result.raw_size / (double)result.stream_size : 1.0;
    const uint64_t total_comp = result.compressed_size;
    std::fprintf(stderr,
        "COMPRESSED raw=%llu xfm=%llu (%.2fx) dict=%zu/%zuB(n1=%zu,n2=%zu,p2=%zu,mods=%d,esc=%d) "
        "comp=%llu (%.4f bpb, %.2f%%) blocks=%u seed=%uKB mode=%u xfm_t=%.3fs tot_t=%.3fs (%.2f MB/s) [active=%d bits=%u nctr=%d members=%zu]\n",
        (unsigned long long)result.raw_size, (unsigned long long)result.stream_size, shrink,
        result.dict_comp_size, result.dict_raw_size, result.dict_n1, result.dict_n2,
        result.dict_p2, result.dict_mods, (int)result.dict_has_esc,
        (unsigned long long)total_comp,
        result.raw_size ? 8.0 * total_comp / result.raw_size : 0.0,
        result.raw_size ? 100.0 * total_comp / result.raw_size : 0.0,
        result.blocks, result.seed_len / 1024u, result.seed_mode,
        result.xfm_seconds, result.total_seconds,
        result.raw_size / std::max(result.total_seconds, 1e-9) / 1e6,
        (int)result.use_xfm, (unsigned)result.cm_bits, result.nctr_mode, result.nctr_members);
    return 0;
}
#endif // PIPR_EMBEDDED_LIB

static constexpr uint64_t CM_MAX_EXPANSION_RATIO = 65536;

static inline uint64_t cm_archive_expansion_budget(size_t csize) noexcept {
    const uint64_t slack = 1ull << 20;
    if ((uint64_t)csize > (UINT64_MAX - slack) / CM_MAX_EXPANSION_RATIO) return UINT64_MAX;
    return std::max<uint64_t>(2ull << 20, (uint64_t)csize * CM_MAX_EXPANSION_RATIO + slack);
}

static inline bool cm_block_geometry_valid(uint32_t raw_len, uint32_t comp_len) noexcept {
    if (comp_len < RangeDecoder::MIN_STREAM_BYTES) return false;
    const uint64_t scaled = (uint64_t)comp_len * CM_MAX_EXPANSION_RATIO + 65536;
    return (uint64_t)raw_len <= std::max<uint64_t>(65536, scaled);
}

struct DecompressResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> data;
    uint64_t raw_size = 0;
    uint32_t blocks = 0;
    uint32_t seed_len = 0;
    uint32_t seed_mode = 0;
    int workers = 1;
    double total_seconds = 0.0;
};

struct ThreadJoiner {
    std::vector<std::thread> workers;
    ~ThreadJoiner() {
        for (auto &th : workers) if (th.joinable()) th.join();
    }
    void join_all() {
        for (auto &th : workers) if (th.joinable()) th.join();
    }
};

inline DecompressResult decompress_buffer_inner(const uint8_t *comp, size_t csize, int threads) {
    DecompressResult result;
    if (!comp && csize != 0) {
        result.error = "null compressed buffer";
        return result;
    }
    if (threads < 1) threads = 1;
    auto t0 = std::chrono::steady_clock::now();
    if (csize < 20 || read_u32(comp) != MAGIC) {
        std::fprintf(stderr, "invalid pipr archive\n");
        return result;
    }
    uint8_t ver = comp[4];
    int level = comp[5];
    bool use_xfm = (comp[6] & 1u) != 0;
    bool use_nctr = (comp[6] & 2u) != 0;
    const bool cascade_archive = (comp[6] & 128u) != 0;
    const int geom_policy = (comp[6] >> 4) & 7;
    uint8_t rates = comp[7];
    if (ver < 4 || ver > FORMAT_VERSION) {
        std::fprintf(stderr, "unsupported format version %u\n", ver);
        return result;
    }
    // The shift-derived CM tables are sized only for wire levels 0..3 (the
    // CMX lane is a separate fixed implementation) and geometry policies 0..6.
    // Rejecting every other header value here bounds all later model tables to
    // the implementation's fixed geometry before any predictor is allocated.
    if ((comp[6] & 4u) != 0 || geom_policy == 7 || (level > 3 && level != CMX_LEVEL)) {
        result.error = "unsupported archive flags/level";
        std::fprintf(stderr, "%s\n", result.error.c_str());
        return result;
    }
    const ModelGeom geom = ModelGeom::from_policy_id(geom_policy);
    if ((use_xfm && use_nctr) || (use_nctr && ver != 7 && ver != 8) || (!use_nctr && (ver == 7 || ver == 8))) {
        std::fprintf(stderr, "inconsistent archive transform flags\n");
        return result;
    }
    int lr_shift = rates & 15;
    int apm_rate = (rates >> 4) & 15;
    if (lr_shift == 0) lr_shift = 7;
    if (apm_rate == 0) apm_rate = 7;

    size_t off = 8;
    uint64_t raw_size = read_u64(comp + off); off += 8;
    const uint64_t archive_expansion_budget = cm_archive_expansion_budget(csize);
    if (raw_size > (uint64_t)std::numeric_limits<size_t>::max()) {
        std::fprintf(stderr, "archive output too large\n");
        return result;
    }
    if (raw_size > archive_expansion_budget) {
        result.error = "implausible archive output expansion";
        std::fprintf(stderr, "%s\n", result.error.c_str());
        return result;
    }
    NeuralLaneConfig ncfg;
    if ((comp[6] & 8u) != 0) {
        if (!read_neural_config(comp, csize, off, ncfg)) {
            std::fprintf(stderr, "truncated neural archive header\n");
            return result;
        }
        if (ncfg.mode == 0 || (ncfg.mode & ~0x0fu) != 0) {
            result.error = "unsupported neural archive mode";
            std::fprintf(stderr, "%s\n", result.error.c_str());
            return result;
        }
        const bool archive_accelerate = (ncfg.reserved & 1) != 0;
        if (archive_accelerate != (PIPR_GEMM_ACCELERATE != 0)) {
            std::fprintf(stderr, "neural archive uses a different floating-point backend\n");
            return result;
        }
    }
    if (ver == 8) {
        if (!use_nctr || use_xfm) {
            std::fprintf(stderr, "inconsistent semantic NCTR archive flags\n");
            return result;
        }
        if (off + 20 > csize) { std::fprintf(stderr, "truncated semantic NCTR header\n"); return result; }
        uint64_t stream_size_v8 = read_u64(comp + off); off += 8;
        uint64_t residual_len_v8 = read_u64(comp + off); off += 8;
        uint32_t nctr_mode_archive = read_u32(comp + off); off += 4;
        if (stream_size_v8 > archive_expansion_budget) {
            result.error = "implausible semantic NCTR stream expansion";
            std::fprintf(stderr, "%s\n", result.error.c_str());
            return result;
        }
        if (nctr_mode_archive < 2 || nctr_mode_archive > 5) {
            std::fprintf(stderr, "unsupported semantic NCTR mode %u\n", nctr_mode_archive);
            return result;
        }
        try {
            result.data = decompress_nctr_semantic(
                comp + off, csize - off, stream_size_v8, residual_len_v8,
                (size_t)raw_size, nctr_pred_level(level), nctr_mode_archive == 2 || nctr_mode_archive == 4, nctr_mode_archive >= 4, ncfg);
            result.ok = true;
            result.raw_size = raw_size;
            result.blocks = 1;
            result.seed_len = 0;
            result.seed_mode = nctr_mode_archive;
            result.workers = 1;
            result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return result;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "semantic NCTR decode failed: %s\n", e.what());
            return result;
        }
    }
    uint64_t stream_size = raw_size;
    uint16_t cm_bits = 0;
    uint32_t dict_raw_len = 0, dict_comp_len = 0;
    uint64_t nctr_residual_len = 0;
    if (use_xfm) {
        if (off + 18 > csize) { std::fprintf(stderr, "truncated xfm header\n"); return result; }
        cm_bits = read_u16(comp + off); off += 2;
        stream_size = read_u64(comp + off); off += 8;
        dict_raw_len = read_u32(comp + off); off += 4;
        dict_comp_len = read_u32(comp + off); off += 4;
    } else if (use_nctr) {
        if (off + 16 > csize) { std::fprintf(stderr, "truncated NCTR header\n"); return result; }
        stream_size = read_u64(comp + off); off += 8;
        nctr_residual_len = read_u64(comp + off); off += 8;
        if (nctr_residual_len > stream_size) { std::fprintf(stderr, "corrupt NCTR residual length\n"); return result; }
    }
    if (stream_size > (uint64_t)std::numeric_limits<size_t>::max()) {
        std::fprintf(stderr, "archive stream too large\n");
        return result;
    }
    if (use_xfm) {
        const uint64_t dict_scaled = (uint64_t)dict_comp_len * 256;
        if (dict_raw_len == 0 || dict_raw_len > (64u << 20) || dict_comp_len < RangeDecoder::MIN_STREAM_BYTES ||
            (uint64_t)dict_comp_len > csize ||
            (uint64_t)dict_raw_len > std::max<uint64_t>(1u << 20, dict_scaled)) {
            std::fprintf(stderr, "corrupt dictionary geometry\n");
            return result;
        }
    }
    if (stream_size > archive_expansion_budget) {
        result.error = "implausible archive stream expansion";
        std::fprintf(stderr, "%s\n", result.error.c_str());
        return result;
    }
    if (off + 4 > csize) { std::fprintf(stderr, "truncated block count\n"); return result; }
    uint32_t nblocks = read_u32(comp + off); off += 4;
    if (!nblocks) { std::fprintf(stderr, "corrupt block count\n"); return result; }
    uint32_t seed_len = 0;
    SeedMode seed_mode = SeedMode::Full;
    if (ver >= 6) {
        if (off + 8 > csize) { std::fprintf(stderr, "truncated seed header\n"); return result; }
        seed_len = read_u32(comp + off); off += 4;
        uint32_t sm = read_u32(comp + off); off += 4;
        if (sm != (uint32_t)SeedMode::Stats && sm != (uint32_t)SeedMode::Full) {
            std::fprintf(stderr, "unsupported seed mode %u\n", sm);
            return result;
        }
        seed_mode = (SeedMode)sm;
    }
    // Seeded CMX archives are intentionally accepted: the encoder's seeded
    // parallel lane uses the shared Predictor implementation for those blocks,
    // and decode mirrors that layout exactly.

    const size_t ent_size = (ver == 4) ? 8u : 9u;
    if (off + (size_t)nblocks * ent_size > csize) { std::fprintf(stderr, "truncated block table\n"); return result; }
    struct BlockMeta { uint64_t raw_off; uint32_t raw_len; size_t comp_off; uint32_t comp_len; uint8_t method; };
    std::vector<BlockMeta> metas(nblocks);
    uint64_t roff = 0;
    size_t payload_off = off + (size_t)nblocks * ent_size;
    size_t dict_off = payload_off;
    size_t coff = payload_off + (use_xfm ? (size_t)dict_comp_len : 0);

    if ((use_xfm && (size_t)dict_comp_len > csize - payload_off) || coff > csize) {
        std::fprintf(stderr, "corrupt dictionary payload bounds\n");
        return result;
    }
    for (uint32_t i = 0; i < nblocks; ++i) {
        uint32_t rl = read_u32(comp + off + i * ent_size);
        uint32_t cl = read_u32(comp + off + i * ent_size + 4);
        uint8_t method = (ver == 4) ? METHOD_CM : comp[off + i * ent_size + 8];
        if (method > METHOD_RECCM) {
            std::fprintf(stderr, "corrupt archive block method\n");
            return result;
        }
        if ((method == METHOD_STORE && cl != rl) ||
            ((method == METHOD_CM || method >= METHOD_QRECORD) && !cm_block_geometry_valid(rl, cl))) {
            std::fprintf(stderr, "implausible archive block geometry\n");
            return result;
        }
        if (rl > stream_size - roff || cl > csize - coff) {
            std::fprintf(stderr, "corrupt archive block table\n");
            return result;
        }
        metas[i] = {roff, rl, coff, cl, method};
        roff += rl;
        coff += cl;
    }
    if (roff != stream_size || coff != csize) {
        std::fprintf(stderr, "corrupt archive block table\n");
        return result;
    }

    DynDict dict;
    if (use_xfm) {
        std::vector<uint8_t> dict_raw(dict_raw_len);
        if (!decompress_block(comp + dict_off, dict_comp_len, dict_raw.data(), dict_raw_len, level == CMX_LEVEL ? CMX_LEVEL : -1, nullptr, 0, 7, 7)) {
            std::fprintf(stderr, "corrupt dictionary payload\n");
            return result;
        }
        if (!deserialize_dict(dict_raw.data(), dict_raw.size(), dict)) {
            std::fprintf(stderr, "corrupt dictionary\n");
            return result;
        }
    }

    if (seed_len > 0 && (nblocks < 2 || metas[0].raw_len != seed_len || seed_len >= stream_size)) {
        std::fprintf(stderr, "corrupt seed block\n");
        return result;
    }

    std::vector<uint8_t> stream_out(stream_size);
    std::atomic<bool> blocks_ok{true};
    std::atomic<bool> worker_memory_error{false};
    int dec_workers = seed_len > 0
        ? (int)std::min<uint32_t>(threads, nblocks - 1)
        : (int)std::min<uint32_t>(threads, nblocks);
    if (seed_len > 0) {
        if (metas[0].method != METHOD_CM) {
            std::fprintf(stderr, "corrupt seed block method\n");
            return result;
        }
        std::unique_ptr<Predictor> seed_pred;
        if (!decompress_block_capture(comp + metas[0].comp_off, metas[0].comp_len,
                                      stream_out.data(), seed_len, level,
                                      use_xfm ? &dict : nullptr, use_xfm ? cm_bits : 0,
                                      lr_shift, apm_rate, seed_pred, geom, ncfg) || !seed_pred) {
            std::fprintf(stderr, "corrupt seed payload\n");
            return result;
        }
        seed_pred->set_seed_match_clone(seed_mode == SeedMode::Full);

        std::unique_ptr<Predictor> warm_pred;
        const Predictor *parallel_pred = seed_pred.get();
        uint32_t warm_end = seed_len;
        uint32_t first_parallel = 1;
        if (cascade_archive && nblocks > 2 && metas[1].method == METHOD_CM) {
            if (!decompress_block_seeded_continuous_capture(
                    comp + metas[1].comp_off, metas[1].comp_len,
                    stream_out.data(), (uint32_t)metas[1].raw_off, metas[1].raw_len,
                    *seed_pred, seed_mode, warm_pred) || !warm_pred) {
                std::fprintf(stderr, "corrupt cascade warm payload\n");
                return result;
            }
            warm_end = (uint32_t)metas[2].raw_off;
            parallel_pred = warm_pred.get();
            first_parallel = 2;
        }

        const uint32_t parallel_count = (nblocks > first_parallel) ? (nblocks - first_parallel) : 0;
        const uint32_t wave_a_count = (parallel_count > 1)
            ? std::max<uint32_t>(1, (uint32_t)(((uint64_t)parallel_count * FUS_CASCADE_WAVE_A_NUM) / FUS_CASCADE_WAVE_A_DEN))
            : parallel_count;
        const uint32_t wave_b_begin = first_parallel + wave_a_count;
        const uint32_t wave_scan_end = (cascade_archive && wave_b_begin < nblocks)
            ? (uint32_t)metas[wave_b_begin].raw_off : warm_end;

        std::unique_ptr<Predictor> wavea_pred;
        auto decode_one = [&](uint32_t bi) {
            const auto &m = metas[bi];
            if (m.method == METHOD_STORE) {
                if ((uint64_t)m.comp_len != (uint64_t)m.raw_len) {
                    blocks_ok = false;
                    return;
                }
                if (m.comp_len > 0) {
                    std::memcpy(stream_out.data() + m.raw_off, comp + m.comp_off, m.comp_len);
                }
            } else if (m.method == METHOD_RLE) {
                if (!rle_decode(comp + m.comp_off, m.comp_len,
                                stream_out.data() + m.raw_off, m.raw_len)) {
                    blocks_ok = false;
                }
            } else if (m.method == METHOD_QRECORD) {
                if (!decompress_qrecord_block(comp + m.comp_off, m.comp_len,
                                              stream_out.data() + m.raw_off, m.raw_len,
                                              0, nullptr, 0, 7, 7, ModelGeom{}, ncfg)) {
                    blocks_ok = false;
                }
            } else if (m.method == METHOD_VARREC) {
                if (!decompress_varrec_block(comp + m.comp_off, m.comp_len,
                                             stream_out.data() + m.raw_off, m.raw_len,
                                             0, nullptr, 0, 7, 7, ModelGeom{}, ncfg)) {
                    blocks_ok = false;
                }
            } else if (m.method == METHOD_RASTER2D) {
                if (!pipr_raster2d::decompress_raster(comp + m.comp_off, m.comp_len,
                                                      stream_out.data() + m.raw_off, m.raw_len)) {
                    blocks_ok = false;
                }
            } else if (m.method == METHOD_RECCM) {
                if (!decompress_reccm_block(comp + m.comp_off, m.comp_len,
                                            stream_out.data() + m.raw_off, m.raw_len)) {
                    blocks_ok = false;
                }
            } else if (cascade_archive) {
                const bool wave_b = (bi >= wave_b_begin);
                const uint32_t scan_end = wave_b ? (uint32_t)m.raw_off : warm_end;
                const bool refreshed = wave_b && wavea_pred != nullptr;
                const uint32_t scan_begin = refreshed ? scan_end : warm_end;
                const Predictor &base_pred = refreshed ? *wavea_pred : *parallel_pred;
                if (!decompress_block_seeded_global(comp + m.comp_off, m.comp_len,
                                                    stream_out.data(), (uint32_t)m.raw_off, m.raw_len,
                                                    scan_begin, scan_end, base_pred, seed_mode)) {
                    blocks_ok = false;
                }
            } else {
                if (!decompress_block_seeded(stream_out.data(), seed_len,
                                             comp + m.comp_off, m.comp_len,
                                             stream_out.data() + m.raw_off, m.raw_len,
                                             *seed_pred, seed_mode)) {
                    blocks_ok = false;
                }
            }
        };

        auto decode_range = [&](uint32_t lo, uint32_t hi) {
            if (lo >= hi || !blocks_ok.load()) return;
            std::atomic<uint32_t> next_blk{lo};
            const int nworkers = (int)std::min<uint32_t>(threads, hi - lo);
            auto decode_worker = [&]() {
                try {
                    while (blocks_ok.load()) {
                        const uint32_t bi = next_blk.fetch_add(1);
                        if (bi >= hi) break;
                        decode_one(bi);
                    }
                } catch (const std::bad_alloc &) {
                    worker_memory_error = true;
                    blocks_ok = false;
                } catch (...) {
                    blocks_ok = false;
                }
            };
            if (nworkers == 1) {
                decode_worker();
                return;
            }
            ThreadJoiner workers;
            workers.workers.reserve(nworkers);
            for (int w = 0; w < nworkers; ++w) workers.workers.emplace_back(decode_worker);
            workers.join_all();
        };

        if (cascade_archive) {
            decode_range(first_parallel, std::min(wave_b_begin, nblocks));
            if (wave_b_begin < nblocks && blocks_ok.load()) {
                wavea_pred = std::make_unique<Predictor>(*parallel_pred);
                train_known_bytes(*wavea_pred, stream_out.data(), warm_end, wave_scan_end);
                uint32_t trained_end = wave_scan_end;
                for (uint32_t bi = wave_b_begin; bi < nblocks && blocks_ok.load(); ++bi) {
                    decode_one(bi);
                    if (!blocks_ok.load()) break;
                    train_known_bytes(*wavea_pred, stream_out.data(), trained_end,
                                      trained_end + metas[bi].raw_len);
                    trained_end += metas[bi].raw_len;
                }
            }
        } else {
            decode_range(first_parallel, nblocks);
        }
    } else {
        std::atomic<uint32_t> next_blk{0};
        int nworkers = (int)std::min<uint32_t>(threads, nblocks);
        auto decode_worker = [&]() {
            try {
                while (blocks_ok.load()) {
                    uint32_t bi = next_blk.fetch_add(1);
                    if (bi >= nblocks) break;
                    const auto &m = metas[bi];
                    if (m.method == METHOD_STORE) {
                        if ((uint64_t)m.comp_len != (uint64_t)m.raw_len) {
                            blocks_ok = false;
                            break;
                        }
                        if (m.comp_len > 0) {
                            std::memcpy(stream_out.data() + m.raw_off, comp + m.comp_off, m.comp_len);
                        }
                    } else if (m.method == METHOD_RLE) {
                        if (!rle_decode(comp + m.comp_off, m.comp_len,
                                        stream_out.data() + m.raw_off, m.raw_len)) {
                            blocks_ok = false;
                            break;
                        }
                    } else if (m.method == METHOD_QRECORD) {
                        if (!decompress_qrecord_block(comp + m.comp_off, m.comp_len,
                                                      stream_out.data() + m.raw_off, m.raw_len,
                                                      level, use_xfm ? &dict : nullptr,
                                                      use_xfm ? cm_bits : 0, lr_shift, apm_rate, geom, ncfg)) {
                            blocks_ok = false;
                            break;
                        }
                    } else if (m.method == METHOD_VARREC) {
                        if (!decompress_varrec_block(comp + m.comp_off, m.comp_len,
                                                     stream_out.data() + m.raw_off, m.raw_len,
                                                     level, use_xfm ? &dict : nullptr,
                                                     use_xfm ? cm_bits : 0, lr_shift, apm_rate, geom, ncfg)) {
                            blocks_ok = false;
                            break;
                        }
                    } else if (m.method == METHOD_RECCM) {
                        if (!decompress_reccm_block(comp + m.comp_off, m.comp_len,
                                                    stream_out.data() + m.raw_off, m.raw_len)) {
                            blocks_ok = false;
                            break;
                        }
                    } else if (m.method == METHOD_RASTER2D) {
                        if (!pipr_raster2d::decompress_raster(comp + m.comp_off, m.comp_len,
                                                              stream_out.data() + m.raw_off, m.raw_len)) {
                            blocks_ok = false;
                            break;
                        }
                    } else {
                        if (!decompress_block(comp + m.comp_off, m.comp_len,
                                              stream_out.data() + m.raw_off, m.raw_len, level,
                                              use_xfm ? &dict : nullptr, use_xfm ? cm_bits : 0, lr_shift, apm_rate, geom, ncfg)) {
                            blocks_ok = false;
                            break;
                        }
                    }
                }
            } catch (const std::bad_alloc &) {
                worker_memory_error = true;
                blocks_ok = false;
            } catch (...) {
                blocks_ok = false;
            }
        };
        if (nworkers == 1) {
            decode_worker();
        } else {
            ThreadJoiner workers;
            workers.workers.reserve(nworkers);
            for (int w = 0; w < nworkers; ++w) workers.workers.emplace_back(decode_worker);
            workers.join_all();
        }
    }
    if (!blocks_ok) {
        result.error = worker_memory_error.load() ? "decompression memory limit reached" : "corrupt compressed payload";
        std::fprintf(stderr, "%s\n", result.error.c_str());
        return result;
    }

    std::vector<uint8_t> final_out;
    if (use_xfm) {
        if (!inverse_transform(stream_out.data(), stream_out.size(), dict, final_out, raw_size)) {
            std::fprintf(stderr, "inverse transform failed\n");
            return result;
        }
    } else if (use_nctr) {
        try {
            if (nctr_residual_len > stream_out.size()) throw nctr::Error(nctr::ErrorKind::Invalid, "bad NCTR residual split");
            const uint8_t *logical = stream_out.data() + nctr_residual_len;
            size_t logical_len = stream_out.size() - (size_t)nctr_residual_len;
            std::vector<nctr::ZipMember> members = nctr::deserialize_nctr_logical(logical, logical_len);
            final_out = nctr::reconstruct_outer_bytes(stream_out.data(), (size_t)nctr_residual_len,
                                                      (size_t)raw_size, members);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "NCTR inverse transform failed: %s\n", e.what());
            return result;
        }
    }

    if (use_xfm || use_nctr) result.data = std::move(final_out);
    else result.data = std::move(stream_out);
    if (result.data.size() != (size_t)raw_size) {
        std::fprintf(stderr, "decoded output length mismatch\n");
        return result;
    }
    result.ok = true;
    result.raw_size = raw_size;
    result.blocks = nblocks;
    result.seed_len = seed_len;
    result.seed_mode = (uint32_t)seed_mode;
    result.workers = dec_workers;
    result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return result;
}

inline DecompressResult decompress_buffer(const uint8_t *comp, size_t csize, int threads) {
    try {
        return decompress_buffer_inner(comp, csize, threads);
    } catch (const std::bad_alloc &) {
        DecompressResult result;
        result.error = "decompression memory limit reached";
        std::fprintf(stderr, "%s\n", result.error.c_str());
        return result;
    } catch (const std::exception &e) {
        DecompressResult result;
        result.error = std::string("decompression exception: ") + e.what();
        std::fprintf(stderr, "%s\n", result.error.c_str());
        return result;
    } catch (...) {
        DecompressResult result;
        result.error = "unknown decompression exception";
        std::fprintf(stderr, "%s\n", result.error.c_str());
        return result;
    }
}

#ifndef PIPR_EMBEDDED_LIB
static int run_decompress(const std::string &inpath, const std::string &outpath, int threads) {
    std::ifstream fin(inpath, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "cannot open %s\n", inpath.c_str()); return 1; }
    size_t csize = (size_t)fin.tellg();
    fin.seekg(0);
    std::vector<uint8_t> comp;
    try {
        comp.resize(csize);
    } catch (const std::bad_alloc &) {
        std::fprintf(stderr, "decompression memory limit reached\n");
        return 1;
    }
    if (csize > 0) fin.read((char *)comp.data(), (std::streamsize)csize);
    fin.close();

    DecompressResult result = decompress_buffer(comp.data(), comp.size(), threads);
    if (!result.ok) return 1;
    std::ofstream fout(outpath, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 1; }
    if (!result.data.empty()) fout.write((const char *)result.data.data(), (std::streamsize)result.data.size());
    fout.close();

    std::fprintf(stderr,
        "DECOMPRESSED comp=%zu raw=%llu blocks=%u seed=%uKB mode=%u threads=%d time=%.3fs (%.2f MB/s)\n",
        csize, (unsigned long long)result.raw_size, result.blocks, result.seed_len / 1024u,
        result.seed_mode, result.workers, result.total_seconds,
        result.raw_size / std::max(result.total_seconds, 1e-9) / 1e6);
    return 0;
}
#endif // PIPR_EMBEDDED_LIB

} // namespace pipr_fusion

#ifndef PIPR_EMBEDDED_LIB
static pipr_fusion::CodeOrder parse_order(const std::string &o) {
    if (o == "freq") return pipr_fusion::CodeOrder::Freq;
    if (o == "alpha") return pipr_fusion::CodeOrder::Alpha;
    if (o == "suffix") return pipr_fusion::CodeOrder::Suffix;
    if (o == "class_freq") return pipr_fusion::CodeOrder::ClassFreq;
    if (o == "class_alpha") return pipr_fusion::CodeOrder::ClassAlpha;
    if (o == "len_class_alpha") return pipr_fusion::CodeOrder::LenClassAlpha;
    if (o == "class_len_alpha") return pipr_fusion::CodeOrder::ClassLenAlpha;
    if (o == "trans_prev") return pipr_fusion::CodeOrder::TransPrev;
    if (o == "trans_succ") return pipr_fusion::CodeOrder::TransSucc;
    if (o == "trans_ctx") return pipr_fusion::CodeOrder::TransCtx;
    if (o == "trans_chain") return pipr_fusion::CodeOrder::TransChain;
    std::fprintf(stderr, "unknown order %s\n", o.c_str());
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage: %s c|d <in> <out> [--threads N] [--level 0|1|2|3] [--block-mb M] [--max-bytes B]\n"
            "          [--seed-kb N] [--seed-mode stats|full] [--nctr-mode 1|2|3]\n"
            "          [--neural off|mgu|delta|both|deep|ultra|max] [--neural-hidden H] [--neural-hidden2 H]\n"
            "          [--neural-bptt K] [--neural-surp BITS] [--neural-lr LR] [--neural-head factored|full]\n"
            "          [--xfm none|subword|subword_dual|subword_fold] [--order1 O] [--order2 O]\n"
            "          [--max-p2 P] [--max-n2 N] [--min-freq1 F] [--min-freq2 F] [--min-save S]\n"
            "          [--reclaim 0|1|2] [--brackets 0|1] [--cm-bits M] [--lr-shift L] [--apm-rate R]\n",
            argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::string inpath = argv[2];
    std::string outpath = argv[3];
    int threads = (int)std::thread::hardware_concurrency();
    if (threads < 1) threads = 1;
    int level = 0;
    uint64_t block_size = 0;
    uint64_t max_bytes = 0;
    int seed_kb = -1;
    pipr_fusion::SeedMode seed_mode = pipr_fusion::SeedMode::Full;
    int nctr_mode = 2;
    pipr_fusion::XfmConfig cfg;
    NeuralLaneConfig ncfg;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--level" && i + 1 < argc) level = std::atoi(argv[++i]);
        else if (a == "--block-mb" && i + 1 < argc) block_size = (uint64_t)std::atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (a == "--max-bytes" && i + 1 < argc) max_bytes = (uint64_t)std::atoll(argv[++i]);
        else if (a == "--seed-kb" && i + 1 < argc) seed_kb = std::atoi(argv[++i]);
        else if (a == "--nctr-mode" && i + 1 < argc) nctr_mode = std::atoi(argv[++i]);
        else if (a == "--seed-mode" && i + 1 < argc) {
            std::string sm = argv[++i];
            if (sm == "stats") seed_mode = pipr_fusion::SeedMode::Stats;
            else if (sm == "full") seed_mode = pipr_fusion::SeedMode::Full;
            else { std::fprintf(stderr, "unknown seed mode %s\n", sm.c_str()); return 1; }
        }
        else if (a == "--xfm" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "none") cfg.mode = pipr_fusion::XfmMode::None;
            else if (m == "subword") cfg.mode = pipr_fusion::XfmMode::Subword;
            else if (m == "subword_dual") cfg.mode = pipr_fusion::XfmMode::SubwordDual;
            else if (m == "subword_fold") cfg.mode = pipr_fusion::XfmMode::SubwordFold;
            else { std::fprintf(stderr, "unknown xfm %s\n", m.c_str()); return 1; }
        } else if (a == "--order1" && i + 1 < argc) cfg.order1 = parse_order(argv[++i]);
        else if (a == "--order2" && i + 1 < argc) cfg.order2 = parse_order(argv[++i]);
        else if (a == "--max-mods" && i + 1 < argc) cfg.max_mods = std::atoi(argv[++i]);
        else if (a == "--mod-disable" && i + 1 < argc) cfg.mod_disable = std::atoi(argv[++i]);
        else if (a == "--max-p2" && i + 1 < argc) cfg.max_p2 = std::atoi(argv[++i]);
        else if (a == "--max-n2" && i + 1 < argc) cfg.max_n2 = std::atoi(argv[++i]);
        else if (a == "--min-freq1" && i + 1 < argc) cfg.min_freq1 = std::atoi(argv[++i]);
        else if (a == "--min-freq2" && i + 1 < argc) cfg.min_freq2 = std::atoi(argv[++i]);
        else if (a == "--min-save" && i + 1 < argc) cfg.min_save_2b = std::atoi(argv[++i]);
        else if (a == "--cost1-mult" && i + 1 < argc) cfg.cost1_mult = std::atoi(argv[++i]);
        else if (a == "--cost1-bias" && i + 1 < argc) cfg.cost1_bias = std::atoi(argv[++i]);
        else if (a == "--cost2-mult" && i + 1 < argc) cfg.cost2_mult = std::atoi(argv[++i]);
        else if (a == "--reclaim" && i + 1 < argc) cfg.reclaim_mode = std::atoi(argv[++i]);
        else if (a == "--esc-reclaim" && i + 1 < argc) cfg.esc_reclaim = std::atoi(argv[++i]);
        else if (a == "--reclaim-max" && i + 1 < argc) cfg.reclaim_max = std::atoi(argv[++i]);
        else if (a == "--reclaim-cap" && i + 1 < argc) cfg.reclaim_cap = std::atoi(argv[++i]);
        else if (a == "--brackets" && i + 1 < argc) cfg.merge_brackets = (std::atoi(argv[++i]) != 0);
        else if (a == "--phrase-mode" && i + 1 < argc) cfg.phrase_mode = std::atoi(argv[++i]);
        else if (a == "--phrase-min" && i + 1 < argc) cfg.phrase_min = std::atoi(argv[++i]);
        else if (a == "--phrase-max" && i + 1 < argc) cfg.phrase_max = std::atoi(argv[++i]);
        else if (a == "--phrase-max1" && i + 1 < argc) cfg.phrase_max1 = std::atoi(argv[++i]);
        else if (a == "--phrase-len" && i + 1 < argc) cfg.phrase_len = std::atoi(argv[++i]);
        else if (a == "--phrase-score" && i + 1 < argc) cfg.phrase_score = std::atoi(argv[++i]);
        else if (a == "--phrase-shape" && i + 1 < argc) cfg.phrase_shape = std::atoi(argv[++i]);
        else if (a == "--cm-bits" && i + 1 < argc) cfg.cm_bits = (uint16_t)std::atoi(argv[++i]);
        else if (a == "--lr-shift" && i + 1 < argc) cfg.lr_shift = std::atoi(argv[++i]);
        else if (a == "--apm-rate" && i + 1 < argc) cfg.apm_rate = std::atoi(argv[++i]);
        else if (a == "--neural" && i + 1 < argc) {
            std::string m = argv[++i];
            auto deep_common = [&]() {
                ncfg.mode = 12; // deep + ngram embeddings
                ncfg.hidden = 64; ncfg.hidden2 = 64; ncfg.dim = 16; ncfg.dim2 = 16;
                ncfg.bptt = 32; ncfg.surp_q4 = 4; ncfg.lr_x1000 = 6; ncfg.flags = 0xc7;
                ncfg.deep_core = 1 | 2 | (2 << 2); // coupled-cell LSTM, output embeddings, OE LR x2
                ncfg.deep_head = 1; ncfg.deep_embdim = 16; ncfg.deep_flags = 5;
                ncfg.deep_lr1 = 92; ncfg.deep_lr2 = 108;
            };
            if (m == "off") ncfg.mode = 0;
            else if (m == "mgu") ncfg.mode = 1;
            else if (m == "delta") ncfg.mode = 2;
            else if (m == "both") ncfg.mode = 3;
            else if (m == "deep") deep_common();
            else if (m == "ultra") {
                deep_common();
                ncfg.hidden2 = 32; ncfg.bptt = 24; ncfg.deep_head = 1;
            }
            else if (m == "max") {
                deep_common();
                ncfg.hidden = 128; ncfg.hidden2 = 64; ncfg.bptt = 32; ncfg.deep_head = 1;
                ncfg.deep_embdim = 32;
            }
            else { std::fprintf(stderr, "unknown neural mode %s\n", m.c_str()); return 1; }
        }
        else if (a == "--neural-hidden" && i + 1 < argc) ncfg.hidden = (uint8_t)std::atoi(argv[++i]);
        else if (a == "--neural-hidden2" && i + 1 < argc) ncfg.hidden2 = (uint8_t)std::atoi(argv[++i]);
        else if (a == "--neural-dim" && i + 1 < argc) ncfg.dim = (uint8_t)std::atoi(argv[++i]);
        else if (a == "--neural-dim2" && i + 1 < argc) ncfg.dim2 = (uint8_t)std::atoi(argv[++i]);
        else if (a == "--neural-bptt" && i + 1 < argc) ncfg.bptt = (uint8_t)std::atoi(argv[++i]);
        else if (a == "--neural-surp" && i + 1 < argc) ncfg.surp_q4 = (uint8_t)std::clamp((int)std::llround(std::atof(argv[++i]) * 4.0), 0, 255);
        else if (a == "--neural-lr" && i + 1 < argc) ncfg.lr_x1000 = (uint8_t)std::clamp((int)std::llround(std::atof(argv[++i]) * 1000.0), 1, 255);
        else if (a == "--neural-flags" && i + 1 < argc) ncfg.flags = (uint8_t)std::strtoul(argv[++i], nullptr, 0);
        else if (a == "--neural-deep-flags" && i + 1 < argc) ncfg.deep_flags = (uint8_t)std::strtoul(argv[++i], nullptr, 0);
        else if (a == "--neural-embdim" && i + 1 < argc) ncfg.deep_embdim = (uint8_t)std::atoi(argv[++i]);
        else if (a == "--neural-head" && i + 1 < argc) {
            std::string hm = argv[++i];
            if (hm == "factored") ncfg.deep_head = 0;
            else if (hm == "full") ncfg.deep_head = 1;
            else { std::fprintf(stderr, "unknown neural head %s\n", hm.c_str()); return 1; }
        }
        else if (a == "--neural-core" && i + 1 < argc) {
            std::string cm = argv[++i];
            if (cm == "mgu") ncfg.deep_core &= (uint8_t)~1;
            else if (cm == "lstm") ncfg.deep_core |= 1;
            else { std::fprintf(stderr, "unknown neural core %s\n", cm.c_str()); return 1; }
        }
        else if (a == "--neural-outemb") ncfg.deep_core |= 2;
        else if (a == "--neural-noaux") ncfg.deep_core |= 16;
        else if (a == "--neural-oelr" && i + 1 < argc) {
            int om = std::clamp(std::atoi(argv[++i]), 0, 3);
            ncfg.deep_core = (uint8_t)((ncfg.deep_core & ~12) | (om << 2));
        }
        else if (a == "--neural-lr1" && i + 1 < argc) ncfg.deep_lr1 = (uint8_t)std::clamp(std::atoi(argv[++i]), 1, 255);
        else if (a == "--neural-lr2" && i + 1 < argc) ncfg.deep_lr2 = (uint8_t)std::clamp(std::atoi(argv[++i]), 1, 255);
    }
    if (mode == "c") {
        if (nctr_mode < 1 || nctr_mode > 5) {
            std::fprintf(stderr, "unsupported NCTR mode %d (expected 1..5)\n", nctr_mode);
            return 1;
        }
        return pipr_fusion::run_compress(inpath, outpath, threads, level, block_size, max_bytes, cfg, seed_kb, seed_mode, nctr_mode, ncfg);
    }
    if (mode == "d") return pipr_fusion::run_decompress(inpath, outpath, threads);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
#endif // PIPR_EMBEDDED_LIB
