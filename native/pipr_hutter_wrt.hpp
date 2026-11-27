// pipr_hutter_wrt.hpp -- reversible word-replacing transform for the hutter mode.
//
// A dictionary of frequent words (maximal runs of ASCII letters, case folded)
// is learned from the input itself.  Each dictionary word is replaced by a
// 1-3 byte code built from the K least-used byte values of the input; a
// capital flag (first letter upper, rest lower) or upper flag (all upper)
// byte precedes codes of capitalised / upper-case words.  Every literal
// occurrence of one of the K+3 special byte values is escaped, so the
// transform round-trips any input.  The decoder needs only the stored
// dictionary and the code-byte table.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <thread>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace pipr_hwrt {

static constexpr int MAXW = 32;

inline bool is_lo(uint8_t c) { return (unsigned)(c - 'a') < 26u; }
inline bool is_up(uint8_t c) { return (unsigned)(c - 'A') < 26u; }
inline bool is_al(uint8_t c) { return is_lo(c) || is_up(c); }

inline uint32_t whash(const uint8_t *s, int n) {
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < n; ++i) h = (h ^ s[i]) * 0x01000193u;
    return h ^ (h >> 15);
}

// open-addressing table of byte strings -> uint32 value
struct StrTab {
    struct E { uint32_t h, off, val; uint16_t len; };
    std::vector<uint32_t> slot;
    std::vector<E> ent;
    std::vector<uint8_t> arena;
    uint32_t mask = 0;
    explicit StrTab(int bits = 16) { slot.assign((size_t)1 << bits, 0); mask = (1u << bits) - 1; }
    void grow() {
        std::vector<uint32_t> ns(slot.size() * 2, 0);
        const uint32_t nm = (uint32_t)ns.size() - 1;
        for (size_t k = 0; k < ent.size(); ++k) {
            uint32_t i = ent[k].h & nm;
            while (ns[i]) i = (i + 1) & nm;
            ns[i] = (uint32_t)k + 1;
        }
        slot.swap(ns);
        mask = nm;
    }
    inline E *get(const uint8_t *s, int n, uint32_t h) {
        uint32_t i = h & mask;
        while (slot[i]) {
            E &e = ent[slot[i] - 1];
            if (e.h == h && e.len == n && std::memcmp(&arena[e.off], s, (size_t)n) == 0) return &e;
            i = (i + 1) & mask;
        }
        return nullptr;
    }
    inline E *add(const uint8_t *s, int n, uint32_t h, uint32_t v) {
        if ((ent.size() + 1) * 2 > slot.size()) grow();
        uint32_t i = h & mask;
        while (slot[i]) {
            E &e = ent[slot[i] - 1];
            if (e.h == h && e.len == n && std::memcmp(&arena[e.off], s, (size_t)n) == 0) { e.val += v; return &e; }
            i = (i + 1) & mask;
        }
        E e{h, (uint32_t)arena.size(), v, (uint16_t)n};
        arena.insert(arena.end(), s, s + n);
        ent.push_back(e);
        slot[i] = (uint32_t)ent.size();
        return &ent.back();
    }
};

struct Dict {
    int K = 0, A = 0, B = 0, C = 0;
    uint8_t sym[128];
    uint8_t E = 0, CF = 0, UF = 0, NS = 0;
    int spmode = 0;      // 1: a dictionary word absorbs one preceding space; NS flags "no space"
    int16_t sidx[256];   // index of byte in sym, or -1
    uint8_t special[256];// 1 if byte must be escaped as a literal
    std::vector<std::string> words;  // by code rank
    StrTab map{16};

    void finalize() {
        for (int i = 0; i < 256; ++i) { sidx[i] = -1; special[i] = 0; }
        for (int i = 0; i < K; ++i) { sidx[sym[i]] = (int16_t)i; special[sym[i]] = 1; }
        special[E] = special[CF] = special[UF] = special[NS] = 1;
        map = StrTab(16);
        for (size_t r = 0; r < words.size(); ++r) {
            const uint8_t *s = (const uint8_t *)words[r].data();
            const int n = (int)words[r].size();
            map.add(s, n, whash(s, n), (uint32_t)r);
        }
    }
    int capacity1() const { return A; }
    int capacity2() const { return B * K; }
    int capacity3() const { return C * K * K; }

    // serialise: spmode K A B C sym[K] E CF UF NS nwords, words '\n'-terminated
    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> o;
        o.push_back((uint8_t)spmode);
        o.push_back((uint8_t)K); o.push_back((uint8_t)A); o.push_back((uint8_t)B); o.push_back((uint8_t)C);
        o.insert(o.end(), sym, sym + K);
        o.push_back(E); o.push_back(CF); o.push_back(UF); o.push_back(NS);
        const uint32_t nw = (uint32_t)words.size();
        for (int i = 0; i < 4; ++i) o.push_back((uint8_t)(nw >> (8 * i)));
        for (auto &w : words) { o.insert(o.end(), w.begin(), w.end()); o.push_back('\n'); }
        return o;
    }
    bool deserialize(const uint8_t *p, size_t n) {
        if (n < 5) return false;
        spmode = p[0];
        K = p[1]; A = p[2]; B = p[3]; C = p[4];
        if (spmode > 1 || K < 1 || K > 124 || A + B + C != K) return false;
        size_t q = 5;
        if (n < q + (size_t)K + 8) return false;
        std::memcpy(sym, p + q, (size_t)K); q += (size_t)K;
        E = p[q]; CF = p[q + 1]; UF = p[q + 2]; NS = p[q + 3]; q += 4;
        uint32_t nw = 0;
        for (int i = 0; i < 4; ++i) nw |= (uint32_t)p[q + i] << (8 * i);
        q += 4;
        if ((uint64_t)nw > (uint64_t)A + (uint64_t)B * K + (uint64_t)C * K * K) return false;
        words.clear();
        words.reserve(nw);
        for (uint32_t r = 0; r < nw; ++r) {
            size_t e = q;
            while (e < n && p[e] != '\n') ++e;
            if (e >= n || e == q || e - q > MAXW) return false;
            words.emplace_back((const char *)p + q, e - q);
            q = e + 1;
        }
        // all symbol bytes distinct
        uint8_t seen[256] = {0};
        for (int i = 0; i < K; ++i) { if (seen[sym[i]]++) return false; }
        if (seen[E]++ || seen[CF]++ || seen[UF]++ || seen[NS]++) return false;
        finalize();
        return true;
    }
};

// ---------------------------------------------------------------- building
struct BuildStats {
    uint64_t est_saving = 0;
    uint64_t escapes = 0;
};

// Count words over (a sample of) the input and build a dictionary.
// Returns false if the transform is not expected to pay.
inline void count_chunk(const uint8_t *in, size_t i, size_t e, StrTab &cnt) {
    uint8_t lw[MAXW];
    while (i < e) {
        if (!is_al(in[i])) { ++i; continue; }
        size_t j = i;
        while (j < e && is_al(in[j])) ++j;
        const int len = (int)(j - i);
        if (len >= 2 && len <= MAXW) {
            bool lower = true, upper = true;
            for (int k = 1; k < len; ++k) { if (!is_lo(in[i + k])) lower = false; if (!is_up(in[i + k])) upper = false; }
            const bool first_up = is_up(in[i]);
            if (lower || (first_up && upper)) {
                for (int k = 0; k < len; ++k) lw[k] = in[i + k] | 0x20;
                cnt.add(lw, len, whash(lw, len), 1);
            }
        }
        i = j;
    }
}

inline bool build(const uint8_t *in, size_t n, Dict &d, BuildStats *bs = nullptr, size_t sample_cap = (size_t)256 << 20,
                  int threads = 1, int spmode = 1, int tier_order = 0, int tier_a = -1, int tier_b = -1, int tier_c = -1) {
    threads = std::max(1, std::min(threads, 16));
    uint64_t hist[256] = {0};
    {
        std::vector<std::array<uint64_t, 256>> hh((size_t)threads);
        std::vector<std::thread> th;
        auto work = [&](int t) {
            auto &h = hh[(size_t)t];
            h.fill(0);
            const size_t a = n / (size_t)threads * (size_t)t, b = (t == threads - 1) ? n : n / (size_t)threads * (size_t)(t + 1);
            for (size_t i = a; i < b; ++i) ++h[in[i]];
        };
        for (int t = 1; t < threads; ++t) th.emplace_back(work, t);
        work(0);
        for (auto &x : th) x.join();
        for (auto &h : hh) for (int i = 0; i < 256; ++i) hist[i] += h[(size_t)i];
    }
    // sample: up to sample_cap bytes in 64 evenly spaced chunks
    std::vector<std::pair<size_t, size_t>> chunks;
    if (n <= sample_cap) {
        // Even a full-input sample is split into word-boundary-aligned pieces so
        // counting uses all worker threads.  Aligning to a non-letter boundary
        // makes the counts exactly the same as one serial scan (up to the same
        // word-length cap behaviour at MAXW).
        size_t pieces = std::min<size_t>(64, std::max<size_t>(1, (size_t)threads * 4));
        pieces = std::min(pieces, std::max<size_t>(1, n / ((size_t)256 << 10)));
        size_t begin = 0;
        for (size_t k = 0; k < pieces; ++k) {
            size_t end = (k + 1 == pieces) ? n : n * (k + 1) / pieces;
            if (end < n) {
                while (end < n && is_al(in[end])) ++end;
            }
            if (end > begin) chunks.push_back({begin, end});
            begin = end;
        }
        if (begin < n) chunks.push_back({begin, n});
    } else {
        const size_t nc = 64, cl = sample_cap / nc;
        for (size_t k = 0; k < nc; ++k) {
            size_t s = (n - cl) / (nc - 1) * k;
            chunks.push_back({s, s + cl});
        }
    }
    const double scale = (double)n / (double)std::max<size_t>(1, [&] { size_t t = 0; for (auto &c : chunks) t += c.second - c.first; return t; }());
    StrTab cnt(18);
    {
        const int tn = std::min<int>(threads, (int)chunks.size());
        std::vector<StrTab> part((size_t)std::max(0, tn - 1), StrTab(16));
        std::atomic<size_t> next{0};
        auto work = [&](int t) {
            StrTab &tab = t == 0 ? cnt : part[(size_t)t - 1];
            for (;;) {
                const size_t k = next.fetch_add(1);
                if (k >= chunks.size()) break;
                count_chunk(in, chunks[k].first, chunks[k].second, tab);
            }
        };
        std::vector<std::thread> th;
        for (int t = 1; t < tn; ++t) th.emplace_back(work, t);
        work(0);
        for (auto &x : th) x.join();
        for (auto &pt : part)
            for (auto &e : pt.ent) cnt.add(&pt.arena[e.off], e.len, e.h, e.val);
    }
    // pick special byte values: the least frequent
    int order[256];
    for (int i = 0; i < 256; ++i) order[i] = i;
    std::stable_sort(order, order + 256, [&](int a, int b) { return hist[a] < hist[b]; });
    int K = 0;
    // A large code alphabet is consistently worthwhile on large text: even
    // though low-frequency literal bytes must be escaped, the extra short
    // word codes save more than their expansion cost.  The global payback
    // test below still decides whether the transform is used at all.
    K = 124;
    uint64_t escapes = 0;
    for (int i = 0; i < K + 4; ++i) escapes += hist[order[i]];
    d.K = K;
    if (tier_a >= 0 && tier_b >= 0 && tier_c >= 0 && tier_a + tier_b + tier_c == K) {
        d.A = tier_a; d.B = tier_b; d.C = tier_c;
    } else {
        d.A = K / 2; d.B = (K * 3) / 8; d.C = K - d.A - d.B;
    }
    d.E = (uint8_t)order[0];
    d.CF = (uint8_t)order[1];
    d.UF = (uint8_t)order[2];
    d.NS = (uint8_t)order[3];
    d.spmode = spmode;
    for (int i = 0; i < K; ++i) d.sym[i] = (uint8_t)order[4 + i];
    // candidates by count
    struct Cand { uint32_t cnt; uint32_t idx; };
    std::vector<Cand> cand;
    const uint32_t minc = 3;
    for (size_t k = 0; k < cnt.ent.size(); ++k)
        if (cnt.ent[k].val >= minc) cand.push_back({cnt.ent[k].val, (uint32_t)k});
    std::sort(cand.begin(), cand.end(), [&](const Cand &a, const Cand &b) {
        if (a.cnt != b.cnt) return a.cnt > b.cnt;
        const auto &ea = cnt.ent[a.idx], &eb = cnt.ent[b.idx];
        const int m = std::min(ea.len, eb.len);
        const int c = std::memcmp(&cnt.arena[ea.off], &cnt.arena[eb.off], (size_t)m);
        if (c) return c < 0;
        return ea.len < eb.len;
    });
    std::vector<std::string> t1, t2, t3;
    const size_t c1 = (size_t)d.A, c2 = (size_t)d.B * K, c3 = (size_t)d.C * K * K;
    uint64_t saving = 0;
    for (auto &c : cand) {
        const auto &e = cnt.ent[c.idx];
        std::string w((const char *)&cnt.arena[e.off], e.len);
        const uint64_t f = (uint64_t)(c.cnt * scale);
        if (t1.size() < c1 && e.len > 1) { t1.push_back(w); saving += f * (e.len - 1); }
        else if (t2.size() < c2 && e.len > 2) {
            if (f * (e.len - 2) < (uint64_t)e.len + 4) continue;
            t2.push_back(w); saving += f * (e.len - 2);
        } else if (t3.size() < c3 && e.len > 3) {
            if (f * (e.len - 3) < (uint64_t)e.len + 4) continue;
            t3.push_back(w); saving += f * (e.len - 3);
        }
        if (t1.size() == c1 && t2.size() == c2 && t3.size() == c3) break;
    }
    // within the 2- and 3-byte tiers, group words by ending so the lead byte
    // carries a morphological class
    auto by_suffix = [](const std::string &a, const std::string &b) {
        return std::lexicographical_compare(a.rbegin(), a.rend(), b.rbegin(), b.rend());
    };
    if (tier_order == 0) {
        std::sort(t2.begin(), t2.end(), by_suffix);
        std::sort(t3.begin(), t3.end(), by_suffix);
    } else if (tier_order == 1) {
        std::sort(t2.begin(), t2.end());
        std::sort(t3.begin(), t3.end());
    }
    d.words.clear();
    d.words.insert(d.words.end(), t1.begin(), t1.end());
    // pad tier 1 so tier 2 starts at rank A
    while (d.words.size() < c1) d.words.push_back(std::string("~") + std::to_string(d.words.size()));
    d.words.insert(d.words.end(), t2.begin(), t2.end());
    if (!t3.empty()) {
        while (d.words.size() < c1 + c2) d.words.push_back(std::string("~") + std::to_string(d.words.size()));
        d.words.insert(d.words.end(), t3.begin(), t3.end());
    }
    d.finalize();
    if (bs) { bs->est_saving = saving; bs->escapes = escapes; }
    return saving > escapes * 2 + n / 50;
}

// ---------------------------------------------------------------- forward
inline void emit_lit(const Dict &d, std::vector<uint8_t> &o, uint8_t c) {
    if (d.special[c]) o.push_back(d.E);
    o.push_back(c);
}

// rank of the dictionary word in[i..j), its case flag (0 lower, 1 capital, 2 upper), or -1
inline int lookup(const Dict &d, const uint8_t *in, size_t i, size_t j, int &flag) {
    const int len = (int)(j - i);
    if (len < 2 || len > MAXW) return -1;
    bool lower = true, upper = true;
    for (int k = 1; k < len; ++k) { if (!is_lo(in[i + k])) lower = false; if (!is_up(in[i + k])) upper = false; }
    const bool first_up = is_up(in[i]);
    if (lower) flag = first_up ? 1 : 0;
    else if (first_up && upper) flag = 2;
    else return -1;
    uint8_t lw[MAXW];
    for (int k = 0; k < len; ++k) lw[k] = in[i + k] | 0x20;
    auto *e = const_cast<StrTab &>(d.map).get(lw, len, whash(lw, len));
    return e ? (int)e->val : -1;
}

inline void emit_code(const Dict &d, std::vector<uint8_t> &o, int flag, size_t r) {
    const size_t c1 = (size_t)d.A, c2 = (size_t)d.B * d.K;
    if (flag == 1) o.push_back(d.CF);
    else if (flag == 2) o.push_back(d.UF);
    if (r < c1) o.push_back(d.sym[r]);
    else if (r < c1 + c2) {
        const size_t q = r - c1;
        o.push_back(d.sym[d.A + q / d.K]);
        o.push_back(d.sym[q % d.K]);
    } else {
        const size_t q = r - c1 - c2;
        const size_t KK = (size_t)d.K * d.K;
        o.push_back(d.sym[d.A + d.B + q / KK]);
        o.push_back(d.sym[(q / d.K) % d.K]);
        o.push_back(d.sym[q % d.K]);
    }
}

inline void encode(const Dict &d, const uint8_t *in, size_t n, std::vector<uint8_t> &o) {
    o.clear();
    o.reserve(n);
    size_t i = 0;
    while (i < n) {
        const uint8_t c = in[i];
        if (d.spmode && c == ' ' && i + 1 < n && is_al(in[i + 1])) {
            size_t j = i + 1;
            while (j < n && is_al(in[j])) ++j;
            int flag = 0;
            const int r = lookup(d, in, i + 1, j, flag);
            if (r >= 0) { emit_code(d, o, flag, (size_t)r); i = j; continue; }
            emit_lit(d, o, ' ');
            for (size_t k = i + 1; k < j; ++k) emit_lit(d, o, in[k]);
            i = j;
            continue;
        }
        if (!is_al(c)) { emit_lit(d, o, c); ++i; continue; }
        size_t j = i;
        while (j < n && is_al(in[j])) ++j;
        int flag = 0;
        const int r = lookup(d, in, i, j, flag);
        if (r < 0) {
            for (size_t k = i; k < j; ++k) emit_lit(d, o, in[k]);
        } else {
            if (d.spmode) o.push_back(d.NS);
            emit_code(d, o, flag, (size_t)r);
        }
        i = j;
    }
}

// ---------------------------------------------------------------- inverse
// Decodes t[0..tn) into exactly outn bytes at out.  Returns false on corrupt input.
inline bool decode(const Dict &d, const uint8_t *t, size_t tn, uint8_t *out, size_t outn) {
    size_t i = 0, o = 0;
    const size_t c1 = (size_t)d.A, c2 = (size_t)d.B * d.K;
    while (i < tn) {
        uint8_t c = t[i++];
        if (c == d.E) {
            if (i >= tn || o >= outn) return false;
            out[o++] = t[i++];
            continue;
        }
        int flag = 0;
        bool nospace = !d.spmode;
        if (c == d.NS) {
            if (!d.spmode || i >= tn) return false;
            nospace = true;
            c = t[i++];
        }
        if (c == d.CF || c == d.UF) {
            flag = (c == d.CF) ? 1 : 2;
            if (i >= tn) return false;
            c = t[i++];
        }
        const int s = d.sidx[c];
        if (s < 0) {
            if (flag || (nospace && d.spmode)) return false;
            if (o >= outn) return false;
            out[o++] = c;
            continue;
        }
        size_t r;
        if (s < d.A) r = (size_t)s;
        else if (s < d.A + d.B) {
            if (i >= tn) return false;
            const int s2 = d.sidx[t[i++]];
            if (s2 < 0) return false;
            r = c1 + (size_t)(s - d.A) * d.K + (size_t)s2;
        } else {
            if (i + 1 >= tn) return false;
            const int s2 = d.sidx[t[i]], s3 = d.sidx[t[i + 1]];
            i += 2;
            if (s2 < 0 || s3 < 0) return false;
            r = c1 + c2 + ((size_t)(s - d.A - d.B) * d.K + (size_t)s2) * d.K + (size_t)s3;
        }
        if (r >= d.words.size()) return false;
        const std::string &w = d.words[r];
        if (!nospace) {
            if (o >= outn) return false;
            out[o++] = ' ';
        }
        if (o + w.size() > outn) return false;
        std::memcpy(out + o, w.data(), w.size());
        if (flag == 1) out[o] = (uint8_t)(out[o] - 32);
        else if (flag == 2) for (size_t k = 0; k < w.size(); ++k) out[o + k] = (uint8_t)(out[o + k] - 32);
        o += w.size();
    }
    return o == outn;
}

}  // namespace pipr_hwrt
