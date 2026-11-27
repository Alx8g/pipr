// Clean-room exact suffix-context PPMd-style byte model.
// Fixed-arena, lazy materializing context tree with suffix links and SEE2.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PPMD_TRIE_NEON 1
#else
#define PPMD_TRIE_NEON 0
#endif

namespace ppmdtrie {

#ifndef PPMD_TRIE_MAX_ORDER
#define PPMD_TRIE_MAX_ORDER 12
#endif
#ifndef PPMD_TRIE_ARENA_MB
#define PPMD_TRIE_ARENA_MB 24
#endif
#ifndef PPMD_TRIE_PRED_EXCL
#define PPMD_TRIE_PRED_EXCL 1
#endif
#ifndef PPMD_TRIE_UPDATE_PARENT
#define PPMD_TRIE_UPDATE_PARENT 1
#endif
#ifndef PPMD_TRIE_INHERIT
#define PPMD_TRIE_INHERIT 1
#endif
#ifndef PPMD_TRIE_HIGH_MODE
#define PPMD_TRIE_HIGH_MODE 0  // 0: orders>=4 prefix; 1: complementary non-excluded full cascade
#endif
#ifndef PPMD_TRIE_USE_SEE2
#define PPMD_TRIE_USE_SEE2 1
#endif
#ifndef PPMD_TRIE_USE_BIN
#define PPMD_TRIE_USE_BIN 1
#endif
#ifndef PPMD_TRIE_RESTART_ON_FULL
#define PPMD_TRIE_RESTART_ON_FULL 1
#endif
#ifndef PPMD_TRIE_PRED_MIN_DEPTH
#define PPMD_TRIE_PRED_MIN_DEPTH 0
#endif
#ifndef PPMD_TRIE_PRED_ADAPT_DEPTH
#define PPMD_TRIE_PRED_ADAPT_DEPTH 0
#endif
#ifndef PPMD_TRIE_PRED_ADAPT_MASS
#define PPMD_TRIE_PRED_ADAPT_MASS FP
#endif
#ifndef PPMD_TRIE_MASS_CUTOFF
#define PPMD_TRIE_MASS_CUTOFF 0
#endif
#ifndef PPMD_TRIE_INIT_ESC
#define PPMD_TRIE_INIT_ESC 4
#endif
#ifndef PPMD_TRIE_LOW_SCAN_CAP
#define PPMD_TRIE_LOW_SCAN_CAP 0
#endif
#ifndef PPMD_TRIE_ENABLE_HIGH
#define PPMD_TRIE_ENABLE_HIGH 1
#endif
#ifndef PPMD_TRIE_HIGH_MIN_DEPTH
#define PPMD_TRIE_HIGH_MIN_DEPTH 4
#endif
#ifndef PPMD_TRIE_FULL_TREE
#define PPMD_TRIE_FULL_TREE 1
#endif
#ifndef PPMD_TRIE_COMPACT_ON_FULL
#define PPMD_TRIE_COMPACT_ON_FULL 1
#endif
#ifndef PPMD_TRIE_COMPACT_KEEP_DEPTH
#define PPMD_TRIE_COMPACT_KEEP_DEPTH 3
#endif
#ifndef PPMD_TRIE_COMPACT_MID_DEPTH
#define PPMD_TRIE_COMPACT_MID_DEPTH 6
#endif
#ifndef PPMD_TRIE_COMPACT_SINGLE_MID
#define PPMD_TRIE_COMPACT_SINGLE_MID 1
#endif
#ifndef PPMD_TRIE_COMPACT_SINGLE_DEEP
#define PPMD_TRIE_COMPACT_SINGLE_DEEP 8
#endif
#ifndef PPMD_TRIE_COMPACT_MULTI_MID
#define PPMD_TRIE_COMPACT_MULTI_MID 2
#endif
#ifndef PPMD_TRIE_COMPACT_MULTI_DEEP
#define PPMD_TRIE_COMPACT_MULTI_DEEP 16
#endif
#ifndef PPMD_TRIE_INITIAL_BUDGET_MB
#define PPMD_TRIE_INITIAL_BUDGET_MB 48
#endif
#ifndef PPMD_TRIE_BUDGET_GROWTH_SHIFT
#define PPMD_TRIE_BUDGET_GROWTH_SHIFT 1
#endif

template <int MAX_ORDER = PPMD_TRIE_MAX_ORDER,
          size_t ARENA_BYTES = size_t(PPMD_TRIE_ARENA_MB) * 1024u * 1024u,
          int PRED_EXCL = PPMD_TRIE_PRED_EXCL,
          int UPDATE_PARENT = PPMD_TRIE_UPDATE_PARENT,
          int INHERIT = PPMD_TRIE_INHERIT,
          int USE_SEE2 = PPMD_TRIE_USE_SEE2,
          int USE_BIN = PPMD_TRIE_USE_BIN>
class PpmdTrie {
    static_assert(MAX_ORDER >= 1 && MAX_ORDER <= 24);
    static constexpr uint32_t CTX_TAG = 0x80000000u;
    static constexpr uint32_t ID_MASK = 0x00ffffffu;
    static constexpr uint32_t FP = 1u << 24;
    static constexpr unsigned MAX_FREQ = 252;
    static constexpr unsigned BIN_INT_BITS = 7;
    static constexpr unsigned BIN_PERIOD_BITS = 7;
    static constexpr unsigned BIN_SCALE = 1u << (BIN_INT_BITS + BIN_PERIOD_BITS);
    static constexpr bool HIGH_ENABLED = (PPMD_TRIE_ENABLE_HIGH != 0);
    static constexpr unsigned PRED_MIN_DEPTH = (unsigned)PPMD_TRIE_PRED_MIN_DEPTH;
    static constexpr unsigned PRED_ADAPT_DEPTH = (unsigned)PPMD_TRIE_PRED_ADAPT_DEPTH;
    static constexpr uint32_t PRED_ADAPT_MASS = (uint32_t)PPMD_TRIE_PRED_ADAPT_MASS;
    static constexpr uint32_t MASS_CUTOFF = (uint32_t)PPMD_TRIE_MASS_CUTOFF;
    static constexpr unsigned LOW_SCAN_CAP = (unsigned)PPMD_TRIE_LOW_SCAN_CAP;

    struct Node {
        uint32_t suffix_depth;  // low 24 bits suffix node id, high 8 bits depth
        uint16_t num_stats;
        uint16_t summ_freq;     // includes embedded escape mass for multi-symbol nodes
        uint8_t one_sym;
        uint8_t one_freq;
        uint16_t reserved;
        uint32_t stats_or_succ; // multi: byte offset in arena; singleton: successor ref
    };
    static_assert(sizeof(Node) == 16);

    struct State {
        uint8_t sym;
        uint8_t freq;
        uint16_t pad;
        uint32_t succ;
    };
    static_assert(sizeof(State) == 8);

    struct StateRef {
        uint32_t node = 0;
        uint32_t index = 0;
    };

    struct See2 {
        uint16_t summ = 0;
        uint8_t shift = 0;
        uint8_t count = 0;
    };

    struct ChainEnt {
        uint32_t node = 0;
        uint32_t visible = 0;
        uint32_t esc = 0;
        uint32_t total = 0;
        uint32_t see_index = 0;
        uint32_t bin_index = 0;
        uint8_t num_stats = 0;
        uint8_t singleton = 0;
        uint8_t first = 0;
        uint8_t masked_gt = 0;
        uint16_t desc = 0;
    };

public:
    explicit PpmdTrie(const uint8_t *text = nullptr)
        : arena_owner_(new uint8_t[ARENA_BYTES]),
          arena_(arena_owner_.get()),
          arena_cap_(ARENA_BYTES),
          arena_budget_(std::min<size_t>(ARENA_BYTES, size_t(PPMD_TRIE_INITIAL_BUDGET_MB) * 1024u * 1024u)),
          text_(text) {
        init_indexes();
        restart_model();
    }

    PpmdTrie(const PpmdTrie &o)
        : arena_owner_(new uint8_t[o.arena_cap_]),
          arena_(arena_owner_.get()),
          arena_cap_(o.arena_cap_),
          arena_budget_(o.arena_budget_),
          text_(o.text_) {
        copy_model_state(o);
    }

    PpmdTrie &operator=(const PpmdTrie &o) {
        if (this == &o) return *this;
        if (arena_cap_ != o.arena_cap_) {
            arena_owner_.reset(new uint8_t[o.arena_cap_]);
            arena_ = arena_owner_.get();
            arena_cap_ = o.arena_cap_;
        }
        arena_budget_ = o.arena_budget_;
        text_ = o.text_;
        copy_model_state(o);
        return *this;
    }

    PpmdTrie(PpmdTrie &&) noexcept = default;
    PpmdTrie &operator=(PpmdTrie &&) noexcept = default;

    void rebind_text(const uint8_t *text) noexcept { text_ = text; }

    void prepare(uint32_t pos) noexcept {
        (void)pos;
        clear_tree();
        begin_exclusion_epoch();
        uint32_t mass = FP;
        uint32_t high_mass = (HIGH_ENABLED && (PPMD_TRIE_HIGH_MODE == 1 || (max_ctx_ && depth(node(max_ctx_)->suffix_depth) >= (unsigned)PPMD_TRIE_HIGH_MIN_DEPTH))) ? FP : 0u;
        bool high_open = (high_mass != 0);
        uint32_t id = max_ctx_;
        chain_n_ = 0;
        uint32_t parent_stats = 0;
        unsigned descent = 0;
        bool first = true;

        uint32_t high_mass_start = mass;
        alignas(16) uint8_t root_visfreq[256] = {};
        while (id != 0 && chain_n_ < chain_.size()) {
            Node *nd = node(id);
            const unsigned cur_depth = depth(nd->suffix_depth);
            ChainEnt ent;
            ent.node = id;
            ent.num_stats = (uint8_t)std::min<unsigned>(nd->num_stats, 255);
            ent.singleton = (nd->num_stats == 1 && first);
            ent.first = first;

            bool skip_low_order = false;
            if constexpr (PRED_MIN_DEPTH != 0) {
                skip_low_order = (cur_depth < PRED_MIN_DEPTH);
            }
            if constexpr (PRED_ADAPT_DEPTH != 0) {
                // Once an upper exact context has consumed real mass, the wide
                // order-0/1 suffix distributions are largely redundant with the
                // complementary dense PPMD lane.  Skip only their probability
                // emission in that case; the contexts remain in chain_ so the
                // causal update walk is unchanged.  When upper orders are empty
                // enough fallback mass (mass == FP with the default threshold),
                // the low orders are still scanned and trained normally,
                // preserving the important weak-context cases.
                if (cur_depth < PRED_ADAPT_DEPTH && mass < (uint32_t)PRED_ADAPT_MASS) skip_low_order = true;
            }
            if constexpr (MASS_CUTOFF != 0) {
                // Once the remaining cascade mass is negligible, deeper suffix
                // distributions cannot measurably affect the bit tree.  Keep
                // those nodes in chain_ for exact causal maintenance but skip
                // their state scans and leaf emission.
                if (mass < MASS_CUTOFF) skip_low_order = true;
            }
            if (skip_low_order) {
                ent.see_index = UINT32_MAX;
                ent.desc = (uint16_t)descent++;
                chain_[chain_n_++] = ent;
                parent_stats = nd->num_stats;
                first = false;
                id = suffix_id(*nd);
                continue;
            }

            if (ent.singleton) {
                const uint8_t sym = nd->one_sym;
                bool masked = get_mask(sym);
                uint32_t hit = FP / 2;
                if (USE_BIN) {
                    ent.bin_index = bin_index(*nd, sym);
                    hit = (uint32_t)((uint64_t)bin_summ_[ent.bin_index] * FP / BIN_SCALE);
                } else {
                    const uint32_t f = std::max<unsigned>(nd->one_freq, 1);
                    hit = (uint32_t)((uint64_t)(2 * f - 1) * FP / (2 * f + 1));
                }
                hit = std::clamp(hit, 1u, FP - 1u);
                const uint32_t esc = FP - hit;
                ent.visible = hit;
                ent.esc = esc;
                ent.total = FP;
                if (!PRED_EXCL || !masked) {
                    add_leaf_mass(sym, mass, hit, FP);
                    if (high_open && (PPMD_TRIE_HIGH_MODE == 1 || cur_depth >= (unsigned)PPMD_TRIE_HIGH_MIN_DEPTH)) add_high_leaf_mass(sym, high_mass, hit, FP);
                }
                if (PRED_EXCL) set_mask(sym);
                mass = mul_ratio(mass, esc, FP);
                if (high_open) high_mass = mul_ratio(high_mass, esc, FP);
            } else {
                uint32_t freq_sum = 0;
                uint32_t visible = 0;
                unsigned nvisible = 0;
                const bool compact_one = (nd->num_stats == 1);
                const State *stats = compact_one ? nullptr : states(*nd);
                unsigned scan_n = nd->num_stats;
                if constexpr (LOW_SCAN_CAP != 0) {
                    if (cur_depth < PRED_ADAPT_DEPTH) scan_n = std::min<unsigned>(scan_n, LOW_SCAN_CAP);
                }
                const bool root_fast = (id == root_ && !compact_one && scan_n == 256 && !high_open);
                if (root_fast) {
                    scan_root_visible(root_visfreq, freq_sum, visible);
                    if (PRED_EXCL) {
                        for (unsigned sym = 0; sym < 256; ++sym) set_mask((uint8_t)sym);
                    }
                } else {
                    for (unsigned i = 0; i < scan_n; ++i) {
                        const uint8_t fq = compact_one ? nd->one_freq : stats[i].freq;
                        const uint8_t sy = compact_one ? nd->one_sym : stats[i].sym;
                        freq_sum += fq;
                        if (!PRED_EXCL || !get_mask(sy)) {
                            visible += fq;
                            scan_syms_[nvisible] = sy;
                            scan_freqs_[nvisible] = fq;
                            ++nvisible;
                        }
                        if (PRED_EXCL) set_mask(sy);
                    }
                }

                uint32_t esc = 0;
                if (first) {
                    const uint32_t embedded = (nd->summ_freq > freq_sum) ? (nd->summ_freq - freq_sum) : 1u;
                    esc = std::max(1u, embedded);
                    ent.see_index = UINT32_MAX;
                } else if (USE_SEE2 && nd->num_stats != 256) {
                    const uint32_t nonmasked = std::max(1u, visible);
                    const uint32_t num_masked = parent_stats;
                    ent.see_index = see_index(*nd, nonmasked, num_masked);
                    ent.masked_gt = (num_masked > nonmasked);
                    esc = see_mean(see_[ent.see_index >> 4][ent.see_index & 15]);
                } else {
                    esc = (nd->num_stats == 256) ? 1u : std::max(1u, nd->num_stats / 2u);
                    ent.see_index = UINT32_MAX;
                }

                if (visible == 0) {
                    // A completely masked context is skipped by the cascade rather
                    // than charging a redundant escape.
                    id = suffix_id(*nd);
                    parent_stats = nd->num_stats;
                    first = false;
                    ++descent;
                    continue;
                }

                const uint32_t total = visible + esc;
                ent.visible = visible;
                ent.esc = esc;
                ent.total = total;
                scan_stats_ += scan_n;
                const uint32_t recip8 = (uint32_t)(((uint64_t)mass << 8) / (uint64_t)total);
                if (root_fast) {
                    emit_root_leaves(root_visfreq, recip8);
                } else {
                    for (unsigned i = 0; i < nvisible; ++i) {
                        const uint8_t sym = scan_syms_[i];
                        const uint8_t fq = scan_freqs_[i];
                        const uint32_t v = (uint32_t)(((uint64_t)fq * recip8 + 128u) >> 8);
                        if (v != 0) {
                            add_leaf_value(sym, v);
                            if (high_open && cur_depth >= (unsigned)PPMD_TRIE_HIGH_MIN_DEPTH) add_high_leaf_value(sym, v);
                        }
                    }
                }
                mass = mul_ratio(mass, esc, total);
                if (high_open) high_mass = mul_ratio(high_mass, esc, total);
            }

            if (PPMD_TRIE_HIGH_MODE == 0 && high_open && cur_depth < (unsigned)PPMD_TRIE_HIGH_MIN_DEPTH) {
                high_uniform_mass_ = high_mass >> 8;
                high_mass = 0;
                high_open = false;
            }
            ent.desc = (uint16_t)descent++;
            chain_[chain_n_++] = ent;
            parent_stats = nd->num_stats;
            first = false;
            if (mass == 0) break;
            id = suffix_id(*nd);
        }

        last_max_depth_ = (max_ctx_ ? depth(node(max_ctx_)->suffix_depth) : 0);
        if (HIGH_ENABLED && high_open) high_uniform_mass_ = high_mass >> 8;
        uniform_mass_ = mass >> 8;
        if (chain_n_ != 0 && depth(node(chain_[0].node)->suffix_depth) >= (unsigned)PPMD_TRIE_HIGH_MIN_DEPTH) {
            high_order_mass_ = (double)(high_mass_start - mass) / (double)FP;
        }
        build_tree();
        if constexpr (HIGH_ENABLED) build_high_tree();
    }

    inline int bit_p12(int bit_idx, int c0) const noexcept {
        const unsigned n0 = (unsigned)c0 * 2u;
        const int child_len = 1 << (7 - bit_idx);
        const uint32_t u = uniform_mass_ * (uint32_t)child_len;
        const uint64_t z = (uint64_t)tree_[n0] + u;
        const uint64_t o = (uint64_t)tree_[n0 + 1u] + u;
        const uint64_t tot = z + o;
        if (tot == 0) return 2048;
        const int r = (int)((o * 4096u + tot / 2u) / tot);
        return std::clamp(r, 1, 4095);
    }

    inline int bit_p12_high(int bit_idx, int c0) const noexcept {
        const unsigned n0 = (unsigned)c0 * 2u;
        const int child_len = 1 << (7 - bit_idx);
        const uint32_t u = high_uniform_mass_ * (uint32_t)child_len;
        const uint64_t z = (uint64_t)high_tree_[n0] + u;
        const uint64_t o = (uint64_t)high_tree_[n0 + 1u] + u;
        const uint64_t tot = z + o;
        if (tot == 0) return 2048;
        const int r = (int)((o * 4096u + tot / 2u) / tot);
        return std::clamp(r, 1, 4095);
    }

    // Probability of the most likely next byte (Q12), from the prepared tree.
    inline uint32_t max_leaf_q12() const noexcept {
        const uint64_t total = (uint64_t)tree_[1] + (uint64_t)uniform_mass_ * 256u;
        if (total == 0) return 16;
        uint32_t m = 0;
        for (int i = 256; i < 512; ++i) m = tree_[i] > m ? tree_[i] : m;
        return (uint32_t)((((uint64_t)m + uniform_mass_) * 4096u) / total);
    }

    // (Q12 probability << 8) | symbol of the most likely next byte.
    inline uint32_t max_leaf_packed() const noexcept {
        const uint64_t total = (uint64_t)tree_[1] + (uint64_t)uniform_mass_ * 256u;
        if (total == 0) return 16u << 8;
        uint32_t m = 0;
        for (int i = 256; i < 512; ++i) m = tree_[i] > m ? tree_[i] : m;
        int s = 0;
        if (m != 0) {
            while (tree_[256 + s] != m) ++s;
        }
        const uint32_t q = (uint32_t)((((uint64_t)m + uniform_mass_) * 4096u) / total);
        return (q << 8) | (uint32_t)s;
    }

    double byte_probability(uint8_t sym) const noexcept {
        const uint64_t explicit_sum = tree_[1];
        const uint64_t total = explicit_sum + (uint64_t)uniform_mass_ * 256u;
        if (total == 0) return 1.0 / 256.0;
        return ((double)tree_[256u + sym] + (double)uniform_mass_) / (double)total;
    }

    double high_order_mass() const noexcept { return high_order_mass_; }

    void update(uint32_t pos, uint8_t sym) noexcept {
        if (restarted_pending_) {
            restarted_pending_ = false;
            return;
        }

        StateRef found;
        uint32_t found_ctx = root_;
        unsigned found_depth = 0;
        bool have_found = false;
        unsigned found_chain_idx = 0;
        for (unsigned i = 0; i < chain_n_; ++i) {
            const uint32_t id = chain_[i].node;
            StateRef sr;
            if (find_state(id, sym, sr)) {
                found = sr;
                found_ctx = id;
                found_depth = depth(node(id)->suffix_depth);
                found_chain_idx = i;
                have_found = true;
                update_escape_estimators(i, sym);
                break;
            }
        }
        if (!have_found) {
            // The order-zero root contains every byte, so this is only a guard
            // against memory corruption or an inconsistent restart.
            find_state(root_, sym, found);
            found_ctx = root_;
            found_depth = 0;
            update_escape_estimators(chain_n_, sym);
            found_chain_idx = chain_n_;
        }

        (void)found_depth;
        const unsigned order_fall = (unsigned)MAX_ORDER - found_depth;
        update_found_state(found_ctx, found, sym, order_fall, found_chain_idx == 0);

        const uint32_t succ = get_succ(found);
        if (order_fall == 0 && is_ctx_ref(succ)) {
            max_ctx_ = succ & ID_MASK;
            order_fall_ = 0;
        } else {
            update_model(pos, sym, found_ctx, found, order_fall);
        }

        prev_success_ = (order_fall == 0 && depth(node(found_ctx)->suffix_depth) != 0) ? 1 : 0;
        hi_bits_flag_ = hi3_flag(sym);
    }

    void reset_transients() noexcept {
        // The model itself is position-indexed rather than pointer-indexed, so a
        // seeded clone can be copied wholesale.  Only the distribution scratch
        // state is transient and is rebuilt at every byte boundary anyway.
        chain_n_ = 0;
    }


    std::array<uint32_t, 32> depth_histogram() const noexcept {
        std::array<uint32_t, 32> h{};
        for (uint32_t id = 1; id < node_count_; ++id) {
            const Node *nd = node(id);
            unsigned d = depth(nd->suffix_depth);
            if (d < h.size()) ++h[d];
        }
        return h;
    }

    uint32_t successor_depth_violations() const noexcept {
        uint32_t bad = 0;
        for (uint32_t id = 1; id < node_count_; ++id) {
            const Node *nd = node(id);
            const unsigned d = depth(nd->suffix_depth);
            const unsigned expect = (d >= (unsigned)MAX_ORDER) ? (unsigned)MAX_ORDER : d + 1u;
            if (nd->num_stats == 1) {
                const uint32_t su = nd->stats_or_succ;
                if (is_ctx_ref(su) && depth(node(su & ID_MASK)->suffix_depth) != expect) ++bad;
            } else {
                const State *st = states(*nd);
                for (unsigned i = 0; i < nd->num_stats; ++i) {
                    if (is_ctx_ref(st[i].succ) && depth(node(st[i].succ & ID_MASK)->suffix_depth) != expect) ++bad;
                }
            }
        }
        return bad;
    }
    uint32_t restarts() const noexcept { return restarts_; }
    uint32_t compactions() const noexcept { return compactions_; }
    uint32_t last_restart_pos() const noexcept { return last_restart_pos_; }
    uint32_t last_compaction_pos() const noexcept { return last_compaction_pos_; }
    uint32_t compact_nodes_dropped() const noexcept { return compact_nodes_dropped_; }
    uint32_t create_calls() const noexcept { return create_calls_; }
    uint32_t last_max_depth() const noexcept { return last_max_depth_; }
    unsigned cur_order_fall() const noexcept { return order_fall_; }
    std::array<uint32_t,4> fail_counts() const noexcept { return {fail_missing_sym_,fail_raw_mismatch_,fail_missing_newsym_,fail_alloc_node_}; }
    uint32_t create_nodes() const noexcept { return create_nodes_; }
    uint32_t update_calls() const noexcept { return update_calls_; }
    uint32_t scan_stats() const noexcept { return scan_stats_; }
    uint32_t nodes_used() const noexcept { return node_count_; }
    std::array<uint32_t, 32> singleton_depth_histogram() const noexcept {
        std::array<uint32_t, 32> h{};
        for (uint32_t id = 1; id < node_count_; ++id) {
            const Node *nd = node(id);
            if (nd->num_stats == 1) {
                const unsigned d = depth(nd->suffix_depth);
                if (d < h.size()) ++h[d];
            }
        }
        return h;
    }
    std::array<uint32_t, 16> singleton_freq_histogram(unsigned min_depth) const noexcept {
        std::array<uint32_t, 16> h{};
        for (uint32_t id = 1; id < node_count_; ++id) {
            const Node *nd = node(id);
            if (nd->num_stats == 1 && depth(nd->suffix_depth) >= min_depth) {
                ++h[std::min<unsigned>(nd->one_freq, 15)];
            }
        }
        return h;
    }
    std::array<uint32_t, 8> state_entry_stats() const noexcept {
        std::array<uint32_t, 8> out{};
        for (uint32_t id = 1; id < node_count_; ++id) {
            const Node *nd = node(id);
            if (nd->num_stats == 1) {
                ++out[0];
            } else {
                ++out[1];
                out[2] += nd->num_stats;
                out[3] = std::max<uint32_t>(out[3], nd->num_stats);
            }
            out[4] += nd->summ_freq;
        }
        return out;
    }
    size_t arena_budget() const noexcept { return arena_budget_; }
    size_t arena_bytes_used() const noexcept {
        return (size_t)node_count_ * sizeof(Node) + (arena_cap_ - stats_top_);
    }

private:
    static inline uint32_t make_ctx(uint32_t id) noexcept { return CTX_TAG | id; }
    static inline bool is_ctx_ref(uint32_t r) noexcept { return (r & CTX_TAG) != 0; }
    static inline uint32_t make_raw(uint32_t pos) noexcept { return pos + 1u; }
    static inline uint32_t raw_pos(uint32_t r) noexcept { return r - 1u; }
    static inline unsigned depth(uint32_t sd) noexcept { return sd >> 24; }
    static inline uint32_t suffix_id(const Node &n) noexcept { return n.suffix_depth & ID_MASK; }
    static inline uint32_t pack_suffix(uint32_t suffix, unsigned d) noexcept {
        return (suffix & ID_MASK) | ((uint32_t)d << 24);
    }

    inline Node *node(uint32_t id) noexcept {
        return reinterpret_cast<Node *>(arena_ + (size_t)id * sizeof(Node));
    }
    inline const Node *node(uint32_t id) const noexcept {
        return reinterpret_cast<const Node *>(arena_ + (size_t)id * sizeof(Node));
    }
    inline State *states(Node &n) noexcept {
        return reinterpret_cast<State *>(arena_ + n.stats_or_succ);
    }
    inline const State *states(const Node &n) const noexcept {
        return reinterpret_cast<const State *>(arena_ + n.stats_or_succ);
    }

    inline void begin_exclusion_epoch() noexcept {
        if (++excl_epoch_ == 0) {
            std::memset(excl_seen_, 0, sizeof(excl_seen_));
            excl_epoch_ = 1;
        }
    }
    inline bool get_mask(uint8_t sym) const noexcept {
        return excl_seen_[sym] == excl_epoch_;
    }
    inline void set_mask(uint8_t sym) noexcept {
        excl_seen_[sym] = excl_epoch_;
    }

    static inline uint32_t mul_ratio(uint32_t mass, uint32_t num, uint32_t den) noexcept {
        if (mass == 0 || num == 0) return 0;
        return (uint32_t)(((uint64_t)mass * num + den / 2u) / den);
    }

    // Symbol frequencies are bytes.  The fixed-point cascade mass never exceeds
    // 2^24, so this hot leaf path fits exactly in 32 bits (unlike escape-mass
    // multiplication, whose numerator may be a full 16-bit total).
    static inline uint32_t mul_ratio_leaf(uint32_t mass, uint32_t num, uint32_t den) noexcept {
        if (mass == 0 || num == 0) return 0;
        return (mass * num + den / 2u) / den;
    }

    inline void add_leaf_value(uint8_t sym, uint32_t v) noexcept {
        if constexpr (PPMD_TRIE_FULL_TREE != 0) {
            tree_[256u + sym] += v;
        } else {
            if ((tree_tag_[sym] & 0x80000000u) == 0) {
                tree_tag_[sym] |= 0x80000000u;
                active_[nactive_++] = sym;
            }
            tree_[256u + sym] += v;
        }
    }

    inline void add_leaf_mass(uint8_t sym, uint32_t mass, uint32_t num, uint32_t den) noexcept {
        const uint32_t v = mul_ratio(mass, num, den);
        if (v != 0) add_leaf_value(sym, v);
    }

    inline void add_high_leaf_value(uint8_t sym, uint32_t v) noexcept {
        if ((high_tag_[sym] & 0x80000000u) == 0) {
            high_tag_[sym] |= 0x80000000u;
            high_active_[high_nactive_++] = sym;
        }
        high_tree_[256u + sym] += v;
    }

    inline void add_high_leaf_mass(uint8_t sym, uint32_t mass, uint32_t num, uint32_t den) noexcept {
        const uint32_t v = mul_ratio(mass, num, den);
        if (v != 0) add_high_leaf_value(sym, v);
    }

    inline void clear_tree() noexcept {
        if constexpr (PPMD_TRIE_FULL_TREE != 0) {
#if PPMD_TRIE_NEON
            const uint32x4_t z = vdupq_n_u32(0);
            for (unsigned i = 256; i < 512; i += 16) {
                vst1q_u32(tree_ + i, z);
                vst1q_u32(tree_ + i + 4, z);
                vst1q_u32(tree_ + i + 8, z);
                vst1q_u32(tree_ + i + 12, z);
            }
#else
            std::memset(tree_ + 256, 0, 256 * sizeof(uint32_t));
#endif
            nactive_ = 0;
            tree_ntouched_ = 0;
        } else {
            for (int i = 0; i < nactive_; ++i) {
                const uint8_t s = active_[i];
                tree_[256u + s] = 0;
                tree_tag_[s] = 0;
            }
            nactive_ = 0;
            for (int i = 0; i < tree_ntouched_; ++i) tree_[tree_touched_[i]] = 0;
            tree_ntouched_ = 0;
        }
        for (int i = 0; i < high_nactive_; ++i) {
            const uint8_t s2 = high_active_[i];
            high_tree_[256u + s2] = 0;
            high_tag_[s2] = 0;
        }
        high_nactive_ = 0;
        high_uniform_mass_ = 0;
        uniform_mass_ = 0;
        high_order_mass_ = 0.0;
    }

    inline void refresh_root_freq() noexcept {
        std::memset(root_freq_, 0, 256);
        const Node *rd = node(root_);
        if (rd->num_stats == 1) {
            root_freq_[rd->one_sym] = rd->one_freq;
            return;
        }
        const State *st = states(*rd);
        for (unsigned i = 0; i < rd->num_stats; ++i) root_freq_[st[i].sym] = st[i].freq;
    }

    inline void scan_root_visible(uint8_t visfreq[256],
                                  uint32_t &freq_sum, uint32_t &visible) const noexcept {
        freq_sum = 0;
        visible = 0;
#if PPMD_TRIE_NEON
        const uint8x16_t epoch = vdupq_n_u8(excl_epoch_);
        for (unsigned base = 0; base < 256; base += 16) {
            const uint8x16_t fq = vld1q_u8(root_freq_ + base);
            const uint8x16_t seen = vceqq_u8(vld1q_u8(excl_seen_ + base), epoch);
            const uint8x16_t vis = vbicq_u8(fq, seen);
            vst1q_u8(visfreq + base, vis);
            freq_sum += vaddlvq_u8(fq);
            visible += vaddlvq_u8(vis);
        }
#else
        for (unsigned sym = 0; sym < 256; ++sym) {
            const uint8_t fq = root_freq_[sym];
            const bool masked = get_mask((uint8_t)sym);
            freq_sum += fq;
            visfreq[sym] = masked ? 0 : fq;
            if (!masked) visible += fq;
        }
#endif
    }

    inline void emit_root_leaves(const uint8_t visfreq[256], uint32_t recip8) noexcept {
#if PPMD_TRIE_NEON
        const uint32x4_t rr = vdupq_n_u32(recip8);
        const uint32x4_t roundv = vdupq_n_u32(128u);
        for (unsigned base = 0; base < 256; base += 16) {
            const uint8x16_t fq = vld1q_u8(visfreq + base);
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(fq));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(fq));
            const uint32x4_t f0 = vmovl_u16(vget_low_u16(lo16));
            const uint32x4_t f1 = vmovl_u16(vget_high_u16(lo16));
            const uint32x4_t f2 = vmovl_u16(vget_low_u16(hi16));
            const uint32x4_t f3 = vmovl_u16(vget_high_u16(hi16));
            const uint32x4_t v0 = vshrq_n_u32(vaddq_u32(vmulq_u32(f0, rr), roundv), 8);
            const uint32x4_t v1 = vshrq_n_u32(vaddq_u32(vmulq_u32(f1, rr), roundv), 8);
            const uint32x4_t v2 = vshrq_n_u32(vaddq_u32(vmulq_u32(f2, rr), roundv), 8);
            const uint32x4_t v3 = vshrq_n_u32(vaddq_u32(vmulq_u32(f3, rr), roundv), 8);
            uint32_t *dst = tree_ + 256u + base;
            vst1q_u32(dst, vaddq_u32(vld1q_u32(dst), v0));
            vst1q_u32(dst + 4, vaddq_u32(vld1q_u32(dst + 4), v1));
            vst1q_u32(dst + 8, vaddq_u32(vld1q_u32(dst + 8), v2));
            vst1q_u32(dst + 12, vaddq_u32(vld1q_u32(dst + 12), v3));
        }
#else
        for (unsigned sym = 0; sym < 256; ++sym) {
            const uint32_t v = (uint32_t)(((uint64_t)visfreq[sym] * recip8 + 128u) >> 8);
            if (v != 0) add_leaf_value((uint8_t)sym, v);
        }
#endif
    }

    inline void build_tree() noexcept {
        if constexpr (PPMD_TRIE_FULL_TREE == 0) {
            // Most bytes touch only a handful of distinct symbols after exact
            // exclusion.  Accumulate just those leaf-to-root paths.  Internal
            // nodes are first-touch tagged and restored in clear_tree(), so the
            // integer sums are exactly the same as a dense 255-node rebuild.
            for (int i = 0; i < nactive_; ++i) {
                const unsigned leaf = 256u + active_[i];
                const uint32_t v = tree_[leaf];
                for (unsigned node = leaf >> 1; node != 0; node >>= 1) {
                    if (tree_[node] == 0) tree_touched_[tree_ntouched_++] = (uint16_t)node;
                    tree_[node] += v;
                }
            }
            return;
        }
#if PPMD_TRIE_NEON
        for (int width = 128; width >= 4; width >>= 1) {
            for (int i = 0; i < width; i += 4) {
                const unsigned base = (unsigned)(width + i);
                const uint32x4x2_t ch = vld2q_u32(tree_ + base * 2u);
                vst1q_u32(tree_ + base, vaddq_u32(ch.val[0], ch.val[1]));
            }
        }
        for (int width = 2; width >= 1; width >>= 1) {
            for (int i = 0; i < width; ++i) {
                const unsigned node = (unsigned)(width + i);
                tree_[node] = tree_[node * 2u] + tree_[node * 2u + 1u];
            }
        }
#else
        for (int width = 128; width >= 1; width >>= 1) {
            for (int i = 0; i < width; ++i) {
                const unsigned node = (unsigned)(width + i);
                tree_[node] = tree_[node * 2u] + tree_[node * 2u + 1u];
            }
        }
#endif
    }

    inline void build_high_tree() noexcept {
#if PPMD_TRIE_NEON
        for (int width = 128; width >= 4; width >>= 1) {
            for (int i = 0; i < width; i += 4) {
                const unsigned nodei = (unsigned)(width + i);
                const uint32x4x2_t ch = vld2q_u32(high_tree_ + nodei * 2u);
                vst1q_u32(high_tree_ + nodei, vaddq_u32(ch.val[0], ch.val[1]));
            }
        }
        for (int width = 2; width >= 1; width >>= 1) {
            for (int i = 0; i < width; ++i) {
                const unsigned nodei = (unsigned)(width + i);
                high_tree_[nodei] = high_tree_[nodei * 2u] + high_tree_[nodei * 2u + 1u];
            }
        }
#else
        for (int width = 128; width >= 1; width >>= 1) {
            for (int i = 0; i < width; ++i) {
                const unsigned nodei = (unsigned)(width + i);
                high_tree_[nodei] = high_tree_[nodei * 2u] + high_tree_[nodei * 2u + 1u];
            }
        }
#endif
    }

    void init_indexes() noexcept {
        ns2bs_[0] = 0;
        ns2bs_[1] = 2;
        for (int i = 2; i < 11; ++i) ns2bs_[i] = 4;
        for (int i = 11; i < 256; ++i) ns2bs_[i] = 6;

        for (int i = 0; i < 3; ++i) ns2_[i] = (uint8_t)i;
        unsigned m = 3, k = 1;
        for (int i = 3; i < 256; ++i) {
            ns2_[i] = (uint8_t)m;
            if (--k == 0) k = (++m) - 2;
        }

        static constexpr uint16_t init_bin_esc[8] = {
            0x3CDD, 0x1F3F, 0x59BF, 0x48F3, 0x64A1, 0x5ABC, 0x6632, 0x6051
        };
        for (int f = 0; f < 128; ++f) {
            for (int kcol = 0; kcol < 8; ++kcol) {
                const uint16_t val = (uint16_t)(BIN_SCALE - init_bin_esc[kcol] / (f + 2));
                for (int c = 0; c < 64; c += 8) bin_summ_[f * 64 + c + kcol] = val;
            }
        }
    }

    void restart_model() noexcept {
        free_head_.fill(0);
        node_count_ = 1;
        stats_top_ = (uint32_t)arena_cap_;
        root_ = alloc_node();
        max_ctx_ = root_;
        restarts_++;

        Node *r = node(root_);
        *r = Node{};
        r->suffix_depth = pack_suffix(0, 0);
        r->num_stats = 256;
        r->summ_freq = 257;
        const uint32_t off = alloc_states(256);
        r->stats_or_succ = off;
        State *st = states(*r);
        for (int s = 0; s < 256; ++s) {
            st[s].sym = (uint8_t)s;
            st[s].freq = 1;
            st[s].pad = 0;
            st[s].succ = 0;
        }
        std::memset(root_freq_, 1, 256);

        for (int i = 0; i < 25; ++i) {
            const unsigned init = (5u * (unsigned)i + 10u) << (BIN_PERIOD_BITS - 4);
            for (int j = 0; j < 16; ++j) {
                see_[i][j].summ = (uint16_t)init;
                see_[i][j].shift = BIN_PERIOD_BITS - 4;
                see_[i][j].count = 4;
            }
        }
        init_rl_ = -int((MAX_ORDER < 12 ? MAX_ORDER : 12) + 1);
        run_length_ = init_rl_;
        prev_success_ = 0;
        hi_bits_flag_ = 0;
        init_esc_ = PPMD_TRIE_INIT_ESC;
        order_fall_ = (unsigned)MAX_ORDER;
    }

    inline uint32_t alloc_node() noexcept {
        const size_t end = (size_t)(node_count_ + 1u) * sizeof(Node);
        if (end >= stats_top_ || arena_bytes_used() + sizeof(Node) > arena_budget_) return 0;
        return node_count_++;
    }

    inline uint32_t alloc_states(unsigned n) noexcept {
        if (n == 0 || n > 256) return 0;
        if (free_head_[n] != 0) {
            const uint32_t off = free_head_[n];
            uint32_t next = 0;
            std::memcpy(&next, arena_ + off, 4);
            free_head_[n] = next;
            return off;
        }
        for (unsigned m = n + 1; m <= std::min(256u, n + 16u); ++m) {
            if (free_head_[m] != 0) {
                const uint32_t off = free_head_[m];
                uint32_t next = 0;
                std::memcpy(&next, arena_ + off, 4);
                free_head_[m] = next;
                const unsigned rem = m - n;
                if (rem != 0) free_states(off + n * sizeof(State), rem);
                return off;
            }
        }
        const size_t bytes = (size_t)n * sizeof(State);
        const size_t node_end = (size_t)(node_count_ + 1u) * sizeof(Node);
        if ((size_t)stats_top_ < bytes || (size_t)stats_top_ - bytes < node_end ||
            arena_bytes_used() + bytes > arena_budget_) return 0;
        stats_top_ -= (uint32_t)bytes;
        return stats_top_;
    }

    inline void free_states(uint32_t off, unsigned n) noexcept {
        if (off == 0 || n == 0 || n > 256) return;
        std::memcpy(arena_ + off, &free_head_[n], 4);
        free_head_[n] = off;
    }

    inline uint8_t peek_sym(const Node &nd, unsigned i) const noexcept {
        return nd.num_stats == 1 ? nd.one_sym : states(nd)[i].sym;
    }

    inline uint8_t peek_freq(const Node &nd, unsigned i) const noexcept {
        return nd.num_stats == 1 ? nd.one_freq : states(nd)[i].freq;
    }

    inline bool find_state(uint32_t id, uint8_t sym, StateRef &out) noexcept {
        Node *nd = node(id);
        out.node = id;
        if (nd->num_stats == 1) {
            if (nd->one_sym == sym) {
                out.index = 0;
                return true;
            }
            return false;
        }
        State *st = states(*nd);
        for (unsigned i = 0; i < nd->num_stats; ++i) {
            if (st[i].sym == sym) {
                out.index = i;
                return true;
            }
        }
        return false;
    }

    inline uint8_t state_freq(const StateRef &r) noexcept {
        Node *nd = node(r.node);
        return nd->num_stats == 1 ? nd->one_freq : states(*nd)[r.index].freq;
    }

    inline void set_state_freq(const StateRef &r, uint8_t f) noexcept {
        Node *nd = node(r.node);
        if (nd->num_stats == 1) nd->one_freq = f;
        else states(*nd)[r.index].freq = f;
    }

    inline uint32_t get_succ(const StateRef &r) noexcept {
        Node *nd = node(r.node);
        return nd->num_stats == 1 ? nd->stats_or_succ : states(*nd)[r.index].succ;
    }

    inline void set_succ(const StateRef &r, uint32_t succ) noexcept {
        Node *nd = node(r.node);
        if (nd->num_stats == 1) nd->stats_or_succ = succ;
        else states(*nd)[r.index].succ = succ;
    }

    static inline unsigned hi3_flag(uint8_t sym) noexcept {
        return (((unsigned)sym + 0xc0u) >> 5) & 8u;
    }
    static inline unsigned hi4_flag(uint8_t sym) noexcept {
        return (((unsigned)sym + 0xc0u) >> 4) & 16u;
    }

    inline unsigned bin_index(const Node &nd, uint8_t sym) const noexcept {
        const unsigned f = std::max<unsigned>(nd.one_freq, 1) - 1u;
        const uint32_t sid = suffix_id(nd);
        const unsigned sns = sid ? node(sid)->num_stats : 256;
        const unsigned nsb = ns2bs_[std::min<unsigned>(sns, 256) - 1u];
        unsigned col = (unsigned)prev_success_ + ((unsigned)(run_length_ >> 26) & 0x20u) +
                       nsb + hi4_flag(sym) + hi_bits_flag_;
        col = std::min(63u, col);
        return (unsigned)std::min(f, 127u) * 64u + col;
    }

    inline void update_bin(unsigned idx, bool hit) noexcept {
        static constexpr uint8_t exp_escape[16] = {25, 14, 9, 7, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2};
        const uint32_t before = bin_summ_[idx];
        if (!hit) init_esc_ = exp_escape[std::min(15u, before >> 10)];
        uint32_t pr = before;
        pr -= (pr + (1u << (BIN_PERIOD_BITS - 2))) >> BIN_PERIOD_BITS;
        if (hit) pr += 1u << BIN_INT_BITS;
        bin_summ_[idx] = (uint16_t)std::min<uint32_t>(pr, BIN_SCALE);
    }

    inline uint32_t see_index(const Node &nd, uint32_t nonmasked, uint32_t num_masked) const noexcept {
        const uint32_t nm = std::clamp(nonmasked, 1u, 256u);
        uint32_t base = ns2_[nm - 1u];
        const uint32_t sid = suffix_id(nd);
        const uint32_t suffix_stats = sid ? node(sid)->num_stats : 256u;
        uint32_t sub = (nonmasked + nd.num_stats < suffix_stats) ? 1u : 0u;
        sub += 2u * (nd.summ_freq < 11u * nd.num_stats);
        sub += 4u * (num_masked > nonmasked);
        sub += hi_bits_flag_;
        base = std::min(24u, base);
        sub = std::min(15u, sub);
        return (base << 4) | sub;
    }

    static inline uint32_t see_mean(const See2 &s) noexcept {
        const uint32_t r = s.summ >> s.shift;
        return r + (r == 0);
    }

    inline void see_hit(See2 &s, uint32_t mean) noexcept {
        uint32_t summ = s.summ;
        summ = (summ > mean) ? (summ - mean) : 0;
        s.summ = (uint16_t)std::min<uint32_t>(summ, 0xffffu);
        see_age(s);
    }

    inline void see_escape(See2 &s, uint32_t mean, uint32_t total) noexcept {
        uint32_t summ = s.summ;
        summ = (summ > mean) ? (summ - mean) : 0;
        summ += total;
        s.summ = (uint16_t)std::min<uint32_t>(summ, 0xffffu);
        see_age(s);
    }

    static inline void see_age(See2 &s) noexcept {
        if (s.shift < BIN_PERIOD_BITS && --s.count == 0) {
            s.summ = (uint16_t)std::min<uint32_t>((uint32_t)s.summ << 1, 0xffffu);
            s.count = (uint8_t)(3u << s.shift++);
        }
    }

    inline void update_escape_estimators(unsigned found_chain_idx, uint8_t sym) noexcept {
        for (unsigned i = 0; i < chain_n_; ++i) {
            if (i > found_chain_idx) break;
            const ChainEnt &ent = chain_[i];
            const bool hit = (i == found_chain_idx);
            if (ent.singleton) {
                if (USE_BIN) {
                    Node *nd = node(ent.node);
                    update_bin(ent.bin_index, hit && nd->one_sym == sym);
                }
            } else if (!ent.first && ent.see_index != UINT32_MAX && ent.total != 0) {
                See2 &s = see_[ent.see_index >> 4][ent.see_index & 15];
                const uint32_t mean = see_mean(s);
                if (hit) see_hit(s, mean);
                else see_escape(s, mean, ent.total);
            }
            if (hit) break;
        }
    }

    inline void rescale(uint32_t id) noexcept {
        Node *nd = node(id);
        if (nd->num_stats == 1) {
            nd->one_freq = (uint8_t)std::max(1u, (nd->one_freq + 1u) >> 1);
            return;
        }
        State *st = states(*nd);
        uint32_t freq_sum = 0;
        for (unsigned i = 0; i < nd->num_stats; ++i) freq_sum += st[i].freq;
        uint32_t esc = nd->summ_freq > freq_sum ? nd->summ_freq - freq_sum : 1;
        esc = std::max(1u, esc - (esc >> 1));
        uint32_t sum = 0;
        for (unsigned i = 0; i < nd->num_stats; ++i) {
            st[i].freq = (uint8_t)std::max(1u, (st[i].freq + 1u) >> 1);
            sum += st[i].freq;
        }
        nd->summ_freq = (uint16_t)std::min<uint32_t>(sum + esc, 0xffffu);
    }

    inline void update_found_state(uint32_t id, StateRef &sr, uint8_t sym, unsigned order_fall,
                                   bool direct_context) noexcept {
        (void)sym;
        Node *nd = node(id);
        if (nd->num_stats == 1) {
            if (direct_context) {
                if (nd->one_freq < 128) ++nd->one_freq;
                prev_success_ = 1;
                run_length_++;
            } else {
                unsigned f = nd->one_freq + 4u;
                nd->one_freq = (uint8_t)std::min(f, MAX_FREQ);
                run_length_ = init_rl_;
                prev_success_ = 0;
            }
            return;
        }

        State *st = states(*nd);
        unsigned idx = sr.index;
        const unsigned old_freq = st[idx].freq;
        const unsigned old_summ = nd->summ_freq;
        if (direct_context) {
            if (idx == 0) {
                prev_success_ = (2u * old_freq > old_summ);
                run_length_ += (int)prev_success_;
            } else {
                prev_success_ = 0;
            }
        } else {
            prev_success_ = 0;
            run_length_ = init_rl_;
        }

        unsigned f = old_freq + 4u;
        st[idx].freq = (uint8_t)std::min(f, MAX_FREQ + 3u);
        if (id == root_) root_freq_[st[idx].sym] = st[idx].freq;
        nd->summ_freq = (uint16_t)std::min<uint32_t>((uint32_t)nd->summ_freq + 4u, 0xffffu);
        if (idx > 0 && st[idx].freq > st[idx - 1].freq) {
            std::swap(st[idx], st[idx - 1]);
            --idx;
            sr.index = idx;
        }
        if (st[idx].freq > MAX_FREQ) rescale_exact(id, sr, order_fall);
    }

    inline void rescale_exact(uint32_t id, StateRef &found, unsigned order_fall) noexcept {
        Node *nd = node(id);
        if (nd->num_stats == 1) return;
        const unsigned oldn = nd->num_stats;
        State *st = states(*nd);

        if (found.index != 0) {
            const State tmp = st[found.index];
            for (unsigned i = found.index; i > 0; --i) st[i] = st[i - 1];
            st[0] = tmp;
            found.index = 0;
        }

        const unsigned adder = (order_fall != 0);
        const unsigned found_old = st[0].freq;
        uint32_t esc = ((uint32_t)nd->summ_freq > found_old) ? ((uint32_t)nd->summ_freq - found_old) : 0;
        State compact[256];
        compact[0] = st[0];
        compact[0].freq = (uint8_t)((found_old + 4u + adder) >> 1);
        unsigned newn = 1;
        unsigned removed = 0;
        uint32_t sum = compact[0].freq;

        for (unsigned i = 1; i < oldn; ++i) {
            const unsigned of = st[i].freq;
            esc = (esc > of) ? (esc - of) : 0;
            unsigned nf = (of + adder) >> 1;
            if (nf == 0) {
                ++removed;
                continue;
            }
            State v = st[i];
            v.freq = (uint8_t)nf;
            unsigned at = newn;
            while (at > 0 && v.freq > compact[at - 1].freq) {
                if (at < 256) compact[at] = compact[at - 1];
                --at;
            }
            compact[at] = v;
            ++newn;
            sum += nf;
        }

        esc += removed;
        uint32_t esc_before_half = esc;
        esc = (esc > 1u) ? (esc - (esc >> 1)) : esc;
        nd->summ_freq = (uint16_t)std::min<uint32_t>(sum + esc, 0xffffu);

        if (newn == 1) {
            const uint32_t oldoff = nd->stats_or_succ;
            nd->num_stats = 1;
            nd->one_sym = compact[0].sym;
            unsigned onef = compact[0].freq;
            while (esc_before_half > 1u) {
                esc_before_half >>= 1;
                onef = (onef + 1u) >> 1;
                if (onef == 0) onef = 1;
            }
            nd->one_freq = (uint8_t)onef;
            nd->stats_or_succ = compact[0].succ;
            free_states(oldoff, oldn);
        } else {
            if (newn != oldn) {
                const uint32_t oldoff = nd->stats_or_succ;
                const uint32_t newoff = alloc_states(newn);
                if (newoff == 0) return;
                std::memcpy(arena_ + newoff, compact, newn * sizeof(State));
                free_states(oldoff, oldn);
                nd->stats_or_succ = newoff;
            } else {
                std::memcpy(st, compact, newn * sizeof(State));
            }
            nd->num_stats = (uint16_t)newn;
        }
        if (id == root_) refresh_root_freq();
    }

    static inline uint8_t inherited_singleton_freq(uint8_t freq, uint16_t summ, uint16_t ns) noexcept {
        const uint32_t cf = freq ? (uint32_t)freq - 1u : 0u;
        const uint32_t s0 = (uint32_t)summ > (uint32_t)ns + cf ? (uint32_t)summ - ns - cf : 1u;
        uint32_t out;
        if (2u * cf <= s0) out = 1u + (5u * cf > s0);
        else out = 2u + (2u * cf + s0 - 1u) / (2u * s0);
        return (uint8_t)std::clamp(out, 1u, 128u);
    }

    bool create_successors(uint32_t min_ctx, const StateRef &found, unsigned order_fall,
                           uint32_t &out_ctx) noexcept {
        ++create_calls_;
        uint32_t raw = get_succ(found);
        if (raw == 0 || is_ctx_ref(raw)) {
            out_ctx = is_ctx_ref(raw) ? (raw & ID_MASK) : min_ctx;
            return true;
        }
        uint32_t up_pos = raw_pos(raw);
        if (!text_) return false;

        std::array<StateRef, (size_t)MAX_ORDER + 1> pending{};
        unsigned n_pending = 0;
        uint32_t c = min_ctx;
        if (order_fall != 0) pending[n_pending++] = found;

        while (true) {
            Node *curn = node(c);
            const uint32_t nextc = suffix_id(*curn);
            if (nextc == 0) break;
            c = nextc;
            StateRef sr;
            if (!find_state(c, state_sym(found), sr)) { ++fail_missing_sym_; return false; }
            const uint32_t succ = get_succ(sr);
            if (succ != raw) {
                if (!is_ctx_ref(succ)) { ++fail_raw_mismatch_; return false; }
                c = succ & ID_MASK;
                if (n_pending == 0) {
                    out_ctx = c;
                    return true;
                }
                break;
            }
            pending[n_pending++] = sr;
            if (n_pending >= pending.size()) break;
        }

        const uint8_t new_sym = text_[up_pos];
        ++up_pos;
        Node *cn = node(c);
        uint8_t new_freq = 1;
        if (cn->num_stats == 1) {
            new_freq = cn->one_freq;
        } else {
            StateRef sr;
            if (!find_state(c, new_sym, sr)) { ++fail_missing_newsym_; return false; }
            new_freq = inherited_singleton_freq(state_freq(sr), cn->summ_freq, cn->num_stats);
        }

        do {
            ++create_nodes_;
            const uint32_t nid = alloc_node();
            if (nid == 0) { ++fail_alloc_node_; return false; }
            Node *nn = node(nid);
            *nn = Node{};
            nn->num_stats = 1;
            nn->one_sym = new_sym;
            nn->one_freq = new_freq;
            nn->stats_or_succ = make_raw(up_pos);
            nn->suffix_depth = pack_suffix(c, depth(node(c)->suffix_depth) + 1u);
            set_succ(pending[--n_pending], make_ctx(nid));
            c = nid;
        } while (n_pending != 0);

        out_ctx = c;
        return true;
    }

    inline uint8_t state_sym(const StateRef &r) noexcept {
        Node *nd = node(r.node);
        return nd->num_stats == 1 ? nd->one_sym : states(*nd)[r.index].sym;
    }

    bool expand_context(uint32_t id) noexcept {
        Node *nd = node(id);
        if (nd->num_stats == 1) {
            const uint32_t off = alloc_states(2);
            if (off == 0) return false;
            State *st = reinterpret_cast<State *>(arena_ + off);
            st[0].sym = nd->one_sym;
            unsigned f = nd->one_freq;
            if (f < MAX_FREQ / 4 - 1) f <<= 1;
            else f = MAX_FREQ - 4;
            st[0].freq = (uint8_t)f;
            st[0].pad = 0;
            st[0].succ = nd->stats_or_succ;
            nd->stats_or_succ = off;
            nd->summ_freq = (uint16_t)std::min<uint32_t>(f + init_esc_, 0xffffu);
            return true;
        }
        const unsigned oldn = nd->num_stats;
        const uint32_t oldoff = nd->stats_or_succ;
        const uint32_t newoff = alloc_states(oldn + 1);
        if (newoff == 0) return false;
        std::memcpy(arena_ + newoff, arena_ + oldoff, oldn * sizeof(State));
        free_states(oldoff, oldn);
        nd->stats_or_succ = newoff;
        return true;
    }

    bool add_inherited(uint32_t id, uint8_t sym, uint32_t succ, uint8_t found_freq,
                       uint32_t s0, uint32_t ns_mc) noexcept {
        Node *nd = node(id);
        const bool was_single = nd->num_stats == 1;
        const unsigned ns1 = nd->num_stats;
        uint32_t sum;
        if (!expand_context(id)) return false;
        nd = node(id);

        if (was_single) {
            State *st = states(*nd);
            sum = st[0].freq + init_esc_ + (ns_mc > 3);
        } else {
            sum = nd->summ_freq;
            sum += (uint32_t)((2u * ns1 < ns_mc) + 2u * ((4u * ns1 <= ns_mc) && (sum <= 8u * ns1)));
        }

        uint32_t cf = 1;
        if constexpr (INHERIT != 0) {
            cf = 2u * (sum + 6u) * (uint32_t)found_freq;
            const uint32_t sf = s0 + sum;
            if (cf < 6u * sf) {
                cf = 1u + (cf > sf) + (cf >= 4u * sf);
                sum += 3u;
            } else {
                cf = 4u + (cf >= 9u * sf) + (cf >= 12u * sf) + (cf >= 15u * sf);
                sum += cf;
            }
        } else {
            sum += 1u;
        }
        cf = std::min(cf, MAX_FREQ - 4u);

        State *st = states(*nd);
        st[ns1].sym = sym;
        st[ns1].freq = (uint8_t)cf;
        st[ns1].pad = 0;
        st[ns1].succ = succ;
        nd->num_stats = (uint16_t)(ns1 + 1u);
        nd->summ_freq = (uint16_t)std::min<uint32_t>(sum, 0xffffu);
        return true;
    }

    static inline uint8_t compact_age_freq(uint8_t f) noexcept {
        // Scale rather than zero low counts: three-quarter aging preserves the
        // shape of hot distributions while still decaying stale statistics.
        return (uint8_t)std::max(1u, ((unsigned)f * 3u + 2u) >> 2);
    }

    // Deterministic PPMd-style cutoff.  The live graph is aged, cold deep
    // singleton/branch nodes are dropped, suffix ancestors of all survivors are
    // retained, and the result is copied into a fresh compact arena.  Transition
    // references to dropped nodes become null lazy successors; they are rebuilt
    // causally from the byte stream if those continuations are needed again.
    bool compact_model(uint32_t pos) noexcept {
        constexpr uint32_t NONE = UINT32_MAX;
        const uint32_t old_nodes = node_count_;
        if (old_nodes <= 2 || root_ == 0 || root_ >= old_nodes) return false;

        std::unique_ptr<uint32_t[]> map_owner(new (std::nothrow) uint32_t[old_nodes]);
        if (!map_owner) return false;
        uint32_t *map = map_owner.get();
        for (uint32_t i = 0; i < old_nodes; ++i) map[i] = NONE;

        auto aged_node_mass = [&](const Node *nd, uint32_t *multi_entries = nullptr) noexcept {
            if (nd->num_stats == 1) return (uint32_t)compact_age_freq(nd->one_freq);
            const State *st = states(*nd);
            uint32_t sum = 0;
            uint32_t n = 0;
            for (unsigned i = 0; i < nd->num_stats; ++i) {
                const uint32_t f = compact_age_freq(st[i].freq);
                sum += f;
                n += (f != 0);
            }
            if (multi_entries) *multi_entries = n;
            return sum;
        };

        auto select_keep = [&](uint32_t id) noexcept {
            if (id == root_) return true;
            const Node *nd = node(id);
            const unsigned d = depth(nd->suffix_depth);
            if (d <= (unsigned)PPMD_TRIE_COMPACT_KEEP_DEPTH) return true;
            if (nd->num_stats == 1) {
                const uint32_t af = compact_age_freq(nd->one_freq);
                const uint32_t need = (d <= (unsigned)PPMD_TRIE_COMPACT_MID_DEPTH)
                    ? (uint32_t)PPMD_TRIE_COMPACT_SINGLE_MID
                    : (uint32_t)PPMD_TRIE_COMPACT_SINGLE_DEEP;
                return af >= need;
            }
            const uint32_t asum = aged_node_mass(nd);
            const uint32_t need = (d <= (unsigned)PPMD_TRIE_COMPACT_MID_DEPTH)
                ? (uint32_t)PPMD_TRIE_COMPACT_MULTI_MID
                : (uint32_t)PPMD_TRIE_COMPACT_MULTI_DEEP;
            return asum >= need;
        };

        // Mark hot survivors, then close over exact suffix ancestors.  The
        // closure is what allows the copied graph to keep the same causal
        // suffix-walk shape instead of turning compaction into a cold restart.
        for (uint32_t id = 1; id < old_nodes; ++id) {
            if (!select_keep(id)) continue;
            uint32_t c = id;
            while (c != 0 && map[c] == NONE) {
                map[c] = 0;  // selected, not yet renumbered
                c = suffix_id(*node(c));
            }
        }
        if (map[root_] == NONE) map[root_] = 0;

        std::unique_ptr<uint8_t[]> fresh_owner(new (std::nothrow) uint8_t[arena_cap_]);
        if (!fresh_owner) return false;
        uint8_t *fresh = fresh_owner.get();
        uint32_t fresh_node_count = 1;
        uint32_t fresh_stats_top = (uint32_t)arena_cap_;

        // Renumber survivors in old-ID order.  This deterministic ordering keeps
        // hot low-order nodes near the front of the node array and eliminates
        // all free-list holes in one pass.
        uint32_t survivors = 0;
        for (uint32_t id = 1; id < old_nodes; ++id) {
            if (map[id] != NONE) map[id] = fresh_node_count++;
            else continue;
            ++survivors;
        }

        auto fresh_alloc_states = [&](unsigned n) noexcept -> uint32_t {
            const size_t bytes = (size_t)n * sizeof(State);
            const size_t node_end = (size_t)(fresh_node_count + 1u) * sizeof(Node);
            if ((size_t)fresh_stats_top < bytes || (size_t)fresh_stats_top - bytes < node_end) return 0;
            fresh_stats_top -= (uint32_t)bytes;
            return fresh_stats_top;
        };
        auto remap_succ = [&](uint32_t succ) noexcept -> uint32_t {
            if (!is_ctx_ref(succ)) return succ;
            const uint32_t old_target = succ & ID_MASK;
            if (old_target < old_nodes && map[old_target] != NONE) return make_ctx(map[old_target]);
            return 0;
        };

        bool ok = true;
        std::array<State, 256> compact_states{};
        for (uint32_t id = 1; id < old_nodes && ok; ++id) {
            if (map[id] == NONE) continue;
            const Node *ond = node(id);
            const unsigned d = depth(ond->suffix_depth);
            const uint32_t osuf = suffix_id(*ond);
            const uint32_t nsuf = (osuf != 0 && osuf < old_nodes && map[osuf] != NONE) ? map[osuf] : 0;
            Node nn{};
            nn.suffix_depth = pack_suffix(nsuf, d);

            if (ond->num_stats == 1) {
                nn.num_stats = 1;
                nn.one_sym = ond->one_sym;
                nn.one_freq = compact_age_freq(ond->one_freq);
                nn.summ_freq = ond->summ_freq;
                nn.stats_or_succ = remap_succ(ond->stats_or_succ);
            } else {
                const State *ost = states(*ond);
                uint32_t old_freq_sum = 0;
                uint32_t new_freq_sum = 0;
                unsigned newn = 0;
                for (unsigned i = 0; i < ond->num_stats; ++i) {
                    old_freq_sum += ost[i].freq;
                    State v = ost[i];
                    v.freq = compact_age_freq(v.freq);
                    v.succ = remap_succ(v.succ);
                    compact_states[newn++] = v;
                    new_freq_sum += v.freq;
                }
                const uint32_t old_esc = (ond->summ_freq > old_freq_sum) ? (uint32_t)ond->summ_freq - old_freq_sum : 1u;
                const uint32_t new_esc = std::max(1u, (old_esc + 1u) >> 1);
                const uint32_t off = fresh_alloc_states(newn);
                if (off == 0) {
                    ok = false;
                    break;
                }
                std::memcpy(fresh + off, compact_states.data(), (size_t)newn * sizeof(State));
                nn.num_stats = (uint16_t)newn;
                nn.summ_freq = (uint16_t)std::min<uint32_t>(new_freq_sum + new_esc, 0xffffu);
                nn.stats_or_succ = off;
            }

            std::memcpy(fresh + (size_t)map[id] * sizeof(Node), &nn, sizeof(Node));
        }
        if (!ok) return false;

        uint32_t new_max_ctx = map[root_];
        for (uint32_t mc = max_ctx_; mc != 0; mc = suffix_id(*node(mc))) {
            if (mc < old_nodes && map[mc] != NONE) {
                new_max_ctx = map[mc];
                break;
            }
        }

        arena_owner_.reset(fresh_owner.release());
        arena_ = arena_owner_.get();
        node_count_ = fresh_node_count;
        stats_top_ = fresh_stats_top;
        free_head_.fill(0);
        max_ctx_ = new_max_ctx;
        root_ = map[root_];
        order_fall_ = (unsigned)MAX_ORDER;
        chain_n_ = 0;
        ++compactions_;
        last_compaction_pos_ = pos;
        compact_nodes_dropped_ += old_nodes - survivors;
        if (arena_budget_ < arena_cap_) {
            const size_t grown = arena_budget_ + (arena_budget_ >> (unsigned)PPMD_TRIE_BUDGET_GROWTH_SHIFT);
            arena_budget_ = std::min(arena_cap_, std::max(grown, arena_budget_ + size_t(4) * 1024u * 1024u));
        }
        refresh_root_freq();
        return true;
    }

    void update_model(uint32_t pos, uint8_t sym, uint32_t min_ctx, StateRef found,
                      unsigned order_fall) noexcept {
        ++update_calls_;
        auto alloc_failed = [&]() noexcept {
            if (PPMD_TRIE_COMPACT_ON_FULL) {
                if (!compact_model(pos)) {
                    if (PPMD_TRIE_RESTART_ON_FULL) {
                        last_restart_pos_ = pos;
                        restart_model();
                    } else {
                        frozen_ = true;
                        max_ctx_ = min_ctx;
                        order_fall_ = order_fall;
                    }
                }
            } else if (PPMD_TRIE_RESTART_ON_FULL) {
                last_restart_pos_ = pos;
                restart_model();
            } else {
                frozen_ = true;
                max_ctx_ = min_ctx;
                order_fall_ = order_fall;
            }
        };
        if (frozen_) {
            max_ctx_ = min_ctx;
            order_fall_ = order_fall;
            return;
        }
        if (UPDATE_PARENT && state_freq(found) < MAX_FREQ / 4) {
            Node *mn = node(min_ctx);
            const uint32_t sid = suffix_id(*mn);
            if (sid != 0) {
                StateRef sr;
                if (find_state(sid, sym, sr)) {
                    Node *sn = node(sid);
                    if (sn->num_stats == 1) {
                        if (sn->one_freq < 32) ++sn->one_freq;
                    } else {
                        State *st = states(*sn);
                        if (st[sr.index].freq < MAX_FREQ - 9) {
                            st[sr.index].freq = (uint8_t)(st[sr.index].freq + 2u);
                            sn->summ_freq = (uint16_t)std::min<uint32_t>((uint32_t)sn->summ_freq + 2u, 0xffffu);
                        }
                        if (sr.index > 0 && st[sr.index].freq >= st[sr.index - 1].freq) {
                            std::swap(st[sr.index], st[sr.index - 1]);
                        }
                    }
                }
            }
        }

        if (order_fall == 0) {
            uint32_t nc = 0;
            const uint32_t alloc_fail_before = fail_alloc_node_;
            if (!create_successors(min_ctx, found, order_fall, nc)) {
                if (fail_alloc_node_ != alloc_fail_before) alloc_failed();
                else max_ctx_ = min_ctx;
                order_fall_ = order_fall;
                return;
            }
            max_ctx_ = nc;
            set_succ(found, make_ctx(nc));
            order_fall_ = order_fall;
            return;
        }

        uint32_t max_succ = make_raw(pos + 1u);
        uint32_t min_succ = get_succ(found);
        if (min_succ != 0) {
            if (!is_ctx_ref(min_succ)) {
                uint32_t cs = 0;
                const uint32_t alloc_fail_before = fail_alloc_node_;
                if (!create_successors(min_ctx, found, order_fall, cs)) {
                    if (fail_alloc_node_ != alloc_fail_before) alloc_failed();
                    else max_ctx_ = min_ctx;
                    order_fall_ = order_fall;
                    return;
                }
                min_succ = make_ctx(cs);
            }
            if (--order_fall == 0) max_succ = min_succ;
        } else {
            set_succ(found, max_succ);
            min_succ = make_ctx(min_ctx);
        }

        const uint32_t mc = min_ctx;
        uint32_t c = max_ctx_;
        max_ctx_ = min_succ & ID_MASK;
        if (c == mc) {
            order_fall_ = order_fall;
            return;
        }

        Node *mn = node(mc);
        const uint32_t ff = state_freq(found);
        const uint32_t ns = mn->num_stats;
        const uint32_t s0 = ((uint32_t)mn->summ_freq > ns + ff - 1u)
                                ? (uint32_t)mn->summ_freq - ns - (ff - 1u)
                                : 1u;

        do {
            if (!add_inherited(c, sym, max_succ, (uint8_t)std::min(ff, 255u), s0, ns)) {
                alloc_failed();
                return;
            }
            c = suffix_id(*node(c));
        } while (c != mc && c != 0);
        order_fall_ = order_fall;
    }

    void copy_model_state(const PpmdTrie &o) noexcept {
        node_count_ = o.node_count_;
        stats_top_ = o.stats_top_;
        free_head_ = o.free_head_;
        root_ = o.root_;
        max_ctx_ = o.max_ctx_;
        restarts_ = o.restarts_;
        last_restart_pos_ = o.last_restart_pos_;
        create_calls_ = o.create_calls_;
        create_nodes_ = o.create_nodes_;
        update_calls_ = o.update_calls_;
        scan_stats_ = o.scan_stats_;
        fail_missing_sym_ = o.fail_missing_sym_;
        fail_raw_mismatch_ = o.fail_raw_mismatch_;
        fail_missing_newsym_ = o.fail_missing_newsym_;
        fail_alloc_node_ = o.fail_alloc_node_;
        compactions_ = o.compactions_;
        last_compaction_pos_ = o.last_compaction_pos_;
        compact_nodes_dropped_ = o.compact_nodes_dropped_;
        restarted_pending_ = o.restarted_pending_;
        frozen_ = o.frozen_;
        ns2_ = o.ns2_;
        ns2bs_ = o.ns2bs_;
        std::memcpy(see_, o.see_, sizeof(see_));
        bin_summ_ = o.bin_summ_;
        run_length_ = o.run_length_;
        init_rl_ = o.init_rl_;
        prev_success_ = o.prev_success_;
        hi_bits_flag_ = o.hi_bits_flag_;
        init_esc_ = o.init_esc_;
        order_fall_ = o.order_fall_;
        std::memcpy(tree_, o.tree_, sizeof(tree_));
        std::memcpy(tree_touched_, o.tree_touched_, sizeof(tree_touched_));
        tree_ntouched_ = o.tree_ntouched_;
        std::memcpy(high_tree_, o.high_tree_, sizeof(high_tree_));
        std::memcpy(high_tag_, o.high_tag_, sizeof(high_tag_));
        std::memcpy(high_active_, o.high_active_, sizeof(high_active_));
        high_nactive_ = o.high_nactive_;
        high_uniform_mass_ = o.high_uniform_mass_;
        std::memcpy(tree_tag_, o.tree_tag_, sizeof(tree_tag_));
        std::memcpy(active_, o.active_, sizeof(active_));
        nactive_ = o.nactive_;
        uniform_mass_ = o.uniform_mass_;
        high_order_mass_ = o.high_order_mass_;
        last_max_depth_ = o.last_max_depth_;
        std::memcpy(scan_syms_, o.scan_syms_, sizeof(scan_syms_));
        std::memcpy(scan_freqs_, o.scan_freqs_, sizeof(scan_freqs_));
        std::memcpy(excl_seen_, o.excl_seen_, sizeof(excl_seen_));
        excl_epoch_ = o.excl_epoch_;
        std::memcpy(root_freq_, o.root_freq_, sizeof(root_freq_));
        chain_ = o.chain_;
        chain_n_ = o.chain_n_;

        const size_t cap = arena_cap_;
        const size_t low = std::min(cap, (size_t)node_count_ * sizeof(Node));
        if (low != 0) std::memcpy(arena_, o.arena_, low);
        if (stats_top_ < cap) {
            const size_t high = cap - stats_top_;
            std::memcpy(arena_ + stats_top_, o.arena_ + stats_top_, high);
        }
    }

    std::unique_ptr<uint8_t[]> arena_owner_;
    uint8_t *arena_ = nullptr;
    size_t arena_cap_ = 0;
    size_t arena_budget_ = 0;
    const uint8_t *text_ = nullptr;
    uint32_t node_count_ = 1;
    uint32_t stats_top_ = 0;
    std::array<uint32_t, 257> free_head_{};
    uint32_t root_ = 0;
    uint32_t max_ctx_ = 0;
    uint32_t restarts_ = 0;
    uint32_t last_restart_pos_ = 0;
    uint32_t create_calls_ = 0;
    uint32_t create_nodes_ = 0;
    uint32_t update_calls_ = 0;
    uint32_t scan_stats_ = 0;
    uint32_t fail_missing_sym_=0,fail_raw_mismatch_=0,fail_missing_newsym_=0,fail_alloc_node_=0;
    uint32_t compactions_ = 0;
    uint32_t last_compaction_pos_ = 0;
    uint32_t compact_nodes_dropped_ = 0;
    bool restarted_pending_ = false;
    bool frozen_ = false;

    std::array<uint8_t, 256> ns2_{};
    std::array<uint8_t, 256> ns2bs_{};
    See2 see_[25][16]{};
    std::array<uint16_t, 128 * 64> bin_summ_{};
    int run_length_ = 0;
    int init_rl_ = 0;
    uint32_t prev_success_ = 0;
    uint32_t hi_bits_flag_ = 0;
    uint32_t init_esc_ = 4;
    unsigned order_fall_ = (unsigned)MAX_ORDER;

    alignas(64) uint32_t tree_[512] = {};
    uint16_t tree_touched_[256] = {};
    int tree_ntouched_ = 0;
    alignas(64) uint32_t high_tree_[512] = {};
    uint32_t high_tag_[256] = {};
    uint8_t high_active_[256] = {};
    int high_nactive_ = 0;
    uint32_t high_uniform_mass_ = 0;
    uint32_t tree_tag_[256] = {};
    uint8_t active_[256] = {};
    int nactive_ = 0;
    uint32_t uniform_mass_ = 0;
    double high_order_mass_ = 0.0;
    uint32_t last_max_depth_ = 0;
    uint8_t scan_syms_[256] = {};
    uint8_t scan_freqs_[256] = {};
    alignas(64) uint8_t excl_seen_[256] = {};
    uint8_t excl_epoch_ = 0;
    alignas(64) uint8_t root_freq_[256] = {};
    std::array<ChainEnt, (size_t)MAX_ORDER + 2> chain_{};
    unsigned chain_n_ = 0;
};

} // namespace ppmdtrie
