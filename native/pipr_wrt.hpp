// pipr_wrt.hpp - reversible learned-dictionary text transform (WRT family).
//
// Self-contained, zero dependencies, C++20. Round-trips ANY byte input.
//
// Forward: a fast sampling pass counts tokens (lowercased letter words, digit
// runs, &entity; strings, punctuation runs) and learns a dictionary from the
// input itself. The rarest byte values of the input become the code alphabet;
// any literal occurrence of a reserved byte is escaped. Frequent tokens are
// replaced by 1-3 byte codes ordered by frequency; capitalised / all-caps
// words become a flag byte plus the lowercase word. The input is cut into
// fixed chunks that are encoded and decoded independently (parallel).
// If the transform does not shrink the input enough it stores it (bypass).
//
// Stream:  "WRT1" u8 mode u64 raw_size
//   mode 0: raw bytes
//   mode 1: u8 K n1 n2 n3 ESC CAP UPP SPC, K code bytes,
//           u32 D, u32 chunk_bytes, u32 nchunks, nchunks x u32 encoded size,
//           D dictionary entries each terminated by ESC, then chunk payloads.
#pragma once

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace pipr_wrt {

struct Options {
    uint32_t max_dict = 24576;           // max dictionary entries
    uint32_t min_count = 3;           // min occurrences in the sample
    size_t sample_bytes = 0;  // 0: exact parallel full-input counting
    size_t chunk_bytes = size_t(4) << 20;
    int threads = 1;
    int force_k = 0;                  // 0 = auto code alphabet size
    double bypass_ratio = 0.97;       // keep only if out <= ratio * in
    bool space_join = false;          // implied space before word codes (measured: hurts BWT)
    bool transpose = false;           // 2-byte code layout variant
    bool case_xform = true;           // CAP / ALLCAPS flags
    double esc_weight = 1.0;          // weight of escape cost when picking code bytes
    double dict_weight = 1.0;         // weight of dictionary storage cost
    int order = 2;                    // 0 frequency, 1 alphabetical, 2 suffix within code groups
    int order_groups = 6;             // which code-length groups get re-ordered (bit0 1-byte...)
    int max_n1 = 255;                 // cap on 1-byte codes (0 = every word code is 2+ bytes)
    uint32_t kinds = 0x2;             // bit k: token kind k may enter dictionary (1 word 2 digits 3 entity 4 punct)
};

struct Stats {
    bool bypass = true;
    uint32_t dict = 0, K = 0, n1 = 0, n2 = 0, n3 = 0;
    size_t dict_bytes = 0, out_size = 0;
    double t_sample = 0, t_plan = 0, t_encode = 0;
};

namespace detail {

enum : uint8_t { K_OTHER = 0, K_LOWER = 1, K_UPPER = 2, K_DIGIT = 3, K_SPACE = 4, K_NL = 5, K_AMP = 6 };
static constexpr size_t MAXTOK = 40;

struct CharTab {
    uint8_t c[256];
    constexpr CharTab() : c{} {
        for (int i = 0; i < 256; ++i) {
            uint8_t k = K_OTHER;
            if (i >= 'a' && i <= 'z') k = K_LOWER;
            else if (i >= 'A' && i <= 'Z') k = K_UPPER;
            else if (i >= '0' && i <= '9') k = K_DIGIT;
            else if (i == ' ') k = K_SPACE;
            else if (i == '\n') k = K_NL;
            else if (i == '&') k = K_AMP;
            c[i] = k;
        }
    }
};
inline constexpr CharTab kTab{};

inline bool is_letter(uint8_t b) { return kTab.c[b] == K_LOWER || kTab.c[b] == K_UPPER; }
inline bool is_entity_char(uint8_t b) {
    uint8_t k = kTab.c[b];
    return k == K_LOWER || k == K_UPPER || k == K_DIGIT || b == '#';
}

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline uint64_t hstep(uint64_t h, uint8_t b) { return (h ^ b) * 0x100000001b3ULL; }
inline uint64_t hinit() { return 0xcbf29ce484222325ULL; }
inline uint64_t hfin(uint64_t h) {
    h ^= h >> 31; h *= 0x9E3779B97F4A7C15ULL; h ^= h >> 29; return h;
}

inline void put32(std::vector<uint8_t> &o, uint32_t v) {
    for (int i = 0; i < 4; ++i) o.push_back(uint8_t(v >> (8 * i)));
}
inline void put64(std::vector<uint8_t> &o, uint64_t v) {
    for (int i = 0; i < 8; ++i) o.push_back(uint8_t(v >> (8 * i)));
}
inline uint32_t get32(const uint8_t *p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
inline uint64_t get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

// Token scanner shared by the counting pass and the encoder.
// kind: 1 word (letters), 2 digits, 3 entity, 4 other-run, 0 single literal byte
struct Tok { size_t len; uint8_t kind; };
inline Tok scan(const uint8_t *p, const uint8_t *e) {
    uint8_t k = kTab.c[*p];
    const uint8_t *q = p + 1;
    switch (k) {
    case K_LOWER: case K_UPPER:
        while (q < e && is_letter(*q)) ++q;
        return {size_t(q - p), 1};
    case K_DIGIT:
        while (q < e && kTab.c[*q] == K_DIGIT) ++q;
        return {size_t(q - p), 2};
    case K_AMP: {
        while (q < e && size_t(q - p) <= 14 && is_entity_char(*q)) ++q;
        if (q < e && *q == ';' && q > p + 1) return {size_t(q + 1 - p), 3};
        return {1, 0};
    }
    case K_OTHER:
        while (q < e && kTab.c[*q] == K_OTHER) ++q;
        return {size_t(q - p), 4};
    default:
        return {1, 0};
    }
}

// Case pattern of a letter run: 0 lower, 1 Capitalised, 2 ALLCAPS, -1 mixed
inline int case_pattern(const uint8_t *p, size_t L) {
    size_t up = 0;
    for (size_t i = 0; i < L; ++i) up += kTab.c[p[i]] == K_UPPER;
    if (up == 0) return 0;
    if (up == 1 && kTab.c[p[0]] == K_UPPER) return 1;
    if (up == L && L >= 2) return 2;
    return -1;
}

struct CountSlot { uint64_t h; uint32_t cnt; uint32_t pos_lo; uint16_t pos_hi; uint8_t len; uint8_t kind; };

// Exact associative token-count table used by the parallel counting pass.
// Entries are keyed by the token bytes (not merely their hash), so a rare hash
// collision can never change the selected dictionary.  Repetition of the same
// insertion sequence in any interleaving is order-independent: counts are
// integer sums and the representative position is the earliest occurrence.
struct CountMap {
    std::vector<CountSlot> tab;
    size_t mask = 0, used = 0;
    explicit CountMap(size_t bits = 16) { reset(bits); }
    void reset(size_t bits) {
        size_t sz = size_t(1) << bits;
        tab.assign(sz, CountSlot{});
        mask = sz - 1;
        used = 0;
    }
    static inline size_t posof(const CountSlot &s) {
        return size_t(s.pos_lo) | (size_t(s.pos_hi) << 32);
    }
    static inline bool same_tok(const uint8_t *in, const CountSlot &s, const uint8_t *p, size_t len, uint8_t kind) {
        if (s.len != len || s.kind != kind) return false;
        const uint8_t *q = in + posof(s);
        if (kind == 1) {
            for (size_t i = 0; i < len; ++i)
                if (uint8_t(q[i] | 0x20) != uint8_t(p[i] | 0x20)) return false;
            return true;
        }
        return std::memcmp(q, p, len) == 0;
    }
    void grow() {
        std::vector<CountSlot> old = std::move(tab);
        const size_t nsz = old.size() * 2;
        tab.assign(nsz, CountSlot{});
        mask = nsz - 1;
        used = 0;
        for (const CountSlot &e : old) if (e.cnt) insert_existing(e);
    }
    inline void insert_existing(const CountSlot &e) {
        size_t i = size_t(e.h) & mask;
        while (tab[i].cnt) i = (i + 1) & mask;
        tab[i] = e;
        ++used;
    }
    inline void add(const uint8_t *in, uint64_t h, const uint8_t *p, size_t len, uint8_t kind, uint32_t inc = 1) {
        if ((used + 1) * 10 >= tab.size() * 7) grow();
        const size_t pos = size_t(p - in);
        for (;;) {
            size_t i = size_t(h) & mask;
            while (tab[i].cnt) {
                if (tab[i].h == h && same_tok(in, tab[i], p, len, kind)) {
                    tab[i].cnt += inc;
                    if (pos < posof(tab[i])) {
                        tab[i].pos_lo = uint32_t(pos);
                        tab[i].pos_hi = uint16_t(uint64_t(pos) >> 32);
                    }
                    return;
                }
                i = (i + 1) & mask;
            }
            tab[i].h = h; tab[i].cnt = inc;
            tab[i].pos_lo = uint32_t(pos);
            tab[i].pos_hi = uint16_t(uint64_t(pos) >> 32);
            tab[i].len = uint8_t(len); tab[i].kind = kind;
            ++used;
            return;
        }
    }
    void merge(const uint8_t *in, const CountMap &o) {
        for (const CountSlot &e : o.tab) if (e.cnt)
            add(in, e.h, in + posof(e), e.len, e.kind, e.cnt);
    }
};

struct Entry { uint64_t h; uint32_t off; uint8_t len; uint8_t clen; uint8_t code[3]; };

struct Coder {
    uint8_t K = 0, n1 = 0, n2 = 0, n3 = 0, ESC = 0, CAP = 0, UPP = 0, SPC = 0;
    bool case_xform = true;
    uint32_t kinds = 0x1e;    // encoder only: token kinds that may be in the dictionary
    bool space_join = false;
    bool transpose = false;   // 2-byte codes: rank varies the lead byte fastest
    uint8_t NOSP = 0;
    uint8_t codes[256];
    uint8_t type[256];   // 0 literal 1 ESC 2 CAP 3 UPP 4 c1 5 c2 6 c3 7 SPC(unused)
    uint8_t idx[256];
    bool reserved[256];
    std::string blob;
    std::vector<Entry> ents;
    std::vector<uint32_t> slots;
    uint32_t mask = 0;

    void build_types() {
        std::memset(type, 0, sizeof type);
        std::memset(idx, 0, sizeof idx);
        std::memset(reserved, 0, sizeof reserved);
        reserved[ESC] = reserved[CAP] = reserved[UPP] = true;
        type[ESC] = 1; type[CAP] = 2; type[UPP] = 3;
        if (space_join) { reserved[NOSP] = true; type[NOSP] = 7; }
        for (int i = 0; i < K; ++i) {
            uint8_t b = codes[i];
            reserved[b] = true;
            idx[b] = uint8_t(i);
            type[b] = i < n1 ? 4 : (i < n1 + n2 ? 5 : 6);
        }
    }
    void assign_code(Entry &en, uint32_t r) const {
        if (r < n1) { en.clen = 1; en.code[0] = codes[r]; return; }
        r -= n1;
        if (r < uint32_t(n2) * K) {
            en.clen = 2;
            if (transpose) { en.code[0] = codes[n1 + r % n2]; en.code[1] = codes[r / n2]; }
            else { en.code[0] = codes[n1 + r / K]; en.code[1] = codes[r % K]; }
            return;
        }
        r -= uint32_t(n2) * K;
        en.clen = 3;
        en.code[0] = codes[n1 + n2 + r / (uint32_t(K) * K)];
        en.code[1] = codes[(r / K) % K];
        en.code[2] = codes[r % K];
    }
    uint64_t capacity() const {
        return uint64_t(n1) + uint64_t(n2) * K + uint64_t(n3) * K * K;
    }
    void build_table() {
        size_t sz = 1024;
        while (sz < ents.size() * 4) sz <<= 1;
        slots.assign(sz, 0);
        mask = uint32_t(sz - 1);
        for (uint32_t i = 0; i < ents.size(); ++i) {
            uint32_t s = uint32_t(ents[i].h) & mask;
            while (slots[s]) s = (s + 1) & mask;
            slots[s] = i + 1;
        }
    }
    inline int lookup(uint64_t h, const uint8_t *s, size_t L) const {
        uint32_t i = uint32_t(h) & mask;
        for (;;) {
            uint32_t v = slots[i];
            if (!v) return -1;
            const Entry &en = ents[v - 1];
            if (en.h == h && en.len == L && std::memcmp(blob.data() + en.off, s, L) == 0) return int(v - 1);
            i = (i + 1) & mask;
        }
    }
};

inline uint8_t *emit_lit(uint8_t *o, const Coder &C, const uint8_t *p, size_t L) {
    for (size_t i = 0; i < L; ++i) {
        uint8_t b = p[i];
        if (C.reserved[b]) *o++ = C.ESC;
        *o++ = b;
    }
    return o;
}

inline uint8_t *emit_code(uint8_t *o, const Entry &en) {
    o[0] = en.code[0]; o[1] = en.code[1]; o[2] = en.code[2];
    return o + en.clen;
}

// Token hash, 8 bytes at a time. orm = 0x2020..20 lowercases a letter-only token;
// dst (if given, needs 8 bytes slack) receives the (lowercased) token bytes.
// Only the encoder and the counting pass hash, so the value need not be portable.
inline uint64_t hash_tok(const uint8_t *p, size_t L, const uint8_t *e, uint64_t orm, uint8_t *dst) {
    uint64_t h = 0x9E3779B97F4A7C15ULL * (L + 1);
    size_t i = 0;
    for (; i + 8 <= L; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        v |= orm;
        if (dst) std::memcpy(dst + i, &v, 8);
        h = (h ^ v) * 0xff51afd7ed558ccdULL;
        h ^= h >> 32;
    }
    size_t r = L - i;
    if (r) {
        uint64_t v = 0;
        if (p + i + 8 <= e) std::memcpy(&v, p + i, 8);
        else std::memcpy(&v, p + i, r);
        uint8_t tmp[8];
        std::memcpy(tmp, &v, 8);
        for (size_t j = r; j < 8; ++j) tmp[j] = 0;
        std::memcpy(&v, tmp, 8);
        if (orm) {
            for (size_t j = 0; j < r; ++j) tmp[j] |= 0x20;
            std::memcpy(&v, tmp, 8);
        }
        if (dst) std::memcpy(dst + i, &v, 8);
        h = (h ^ v) * 0xff51afd7ed558ccdULL;
        h ^= h >> 32;
    }
    return hfin(h);
}

inline size_t letter_run(const uint8_t *p, const uint8_t *e) {
    const uint8_t *q = p + 1;
    while (q < e && is_letter(*q)) ++q;
    return size_t(q - p);
}

// Encode one chunk into out[0..cap). Returns SIZE_MAX if it would not fit
// (the caller then stores the input). cap must be >= 128.
inline size_t encode_chunk(const uint8_t *in, size_t n, uint8_t *out, size_t cap, const Coder &C) {
    const uint8_t *p = in, *e = in + n;
    uint8_t *o = out;
    uint8_t *const olim = out + cap - (2 * MAXTOK + 16);
    alignas(8) uint8_t buf[MAXTOK + 16];
    const uint64_t LOW = 0x2020202020202020ULL;
    const bool other_kinds = (C.kinds & 0x1c) != 0;
    while (p < e) {
        // Each step writes at most 2*MAXTOK+16 bytes except long raw runs, which are
        // checked where they are written. Near the end, insist the rest fits at 3x.
        if (o > olim && size_t(out + cap - o) < 3 * size_t(e - p) + 16) return SIZE_MAX;
        uint8_t b = *p;
        uint8_t k = kTab.c[b];
        bool sp = false;
        if (k >= K_DIGIT) {  // digit, space, LF, '&'
            if (k == K_SPACE && C.space_join && p + 1 < e && is_letter(p[1])) { sp = true; ++p; b = *p; k = kTab.c[b]; }
            else if (k != K_DIGIT && k != K_AMP) { *o++ = b; ++p; continue; }
            else if (!other_kinds) { *o++ = b; ++p; continue; }
        } else if (k == K_OTHER && !other_kinds) {
            if (C.reserved[b]) *o++ = C.ESC;
            *o++ = b; ++p;
            continue;
        }
        if (k == K_LOWER || k == K_UPPER) {
            size_t L = letter_run(p, e);
            if (L <= MAXTOK) {
                size_t up = 0;
                for (size_t i = 0; i < L; ++i) up += !(p[i] & 0x20);
                int pat = up == 0 ? 0 : (up == 1 && !(p[0] & 0x20)) ? 1 : (up == L && L >= 2) ? 2 : -1;
                if (pat > 0 && !C.case_xform) pat = -1;
                if (pat >= 0) {
                    int r = -1;
                    if (L >= 2) r = C.lookup(hash_tok(p, L, e, LOW, buf), buf, L);
                    else buf[0] = uint8_t(p[0] | 0x20);
                    if (C.space_join) {
                        if (r >= 0) { if (!sp) *o++ = C.NOSP; }
                        else if (sp) *o++ = ' ';
                    }
                    if (pat == 1) *o++ = C.CAP;
                    else if (pat == 2) *o++ = C.UPP;
                    if (r >= 0) o = emit_code(o, C.ents[r]);
                    else { std::memcpy(o, buf, L); o += L; }
                    p += L;
                    continue;
                }
            }
            if (size_t(out + cap - o) < L + 2) return SIZE_MAX;
            if (sp) *o++ = ' ';
            std::memcpy(o, p, L); o += L; p += L;  // mixed case or long: raw letters
            continue;
        }
        Tok t = scan(p, e);
        if (t.kind != 0 && t.len >= 2 && t.len <= MAXTOK && ((C.kinds >> t.kind) & 1)) {
            int r = C.lookup(hash_tok(p, t.len, e, 0, nullptr), p, t.len);
            if (r >= 0) { o = emit_code(o, C.ents[r]); p += t.len; continue; }
        }
        if (size_t(out + cap - o) < 2 * t.len + 2) return SIZE_MAX;
        o = emit_lit(o, C, p, t.len);
        p += t.len;
    }
    return size_t(o - out);
}

// Decode one chunk into exactly out_n bytes. Returns false on malformed data.
inline bool decode_chunk(const uint8_t *in, size_t n, uint8_t *out, size_t out_n, const Coder &C) {
    const uint8_t *p = in, *e = in + n;
    uint8_t *o = out, *oe = out + out_n;
    int flag = 0;          // 1 CAP pending, 2 UPPER pending
    bool nosp = false;     // space_join: next word code has no implied space
    size_t upl = 0;        // literal letters consumed in UPPER mode
    const uint32_t K = C.K;
    while (p < e) {
        uint8_t b = *p++;
        uint8_t t = C.type[b];
        if (t == 0) {
            if (flag) {
                if (flag == 1) { if (b >= 'a' && b <= 'z') b ^= 0x20; flag = 0; }
                else if (b >= 'a' && b <= 'z') { b ^= 0x20; ++upl; }
                else flag = 0;
            }
            if (o >= oe) return false;
            *o++ = b;
            continue;
        }
        if (t == 1) {
            if (p >= e || o >= oe) return false;
            *o++ = *p++;
            flag = 0;
            continue;
        }
        if (t == 2) { flag = 1; continue; }
        if (t == 3) { flag = 2; upl = 0; continue; }
        if (t == 7) { nosp = true; flag = 0; continue; }
        uint32_t r;
        if (t == 4) r = C.idx[b];
        else if (t == 5) {
            if (p >= e) return false;
            uint8_t c1 = *p++;
            if (C.type[c1] < 4) return false;
            r = C.transpose ? C.n1 + uint32_t(C.idx[c1]) * C.n2 + (uint32_t(C.idx[b]) - C.n1)
                            : C.n1 + (uint32_t(C.idx[b]) - C.n1) * K + C.idx[c1];
        } else {
            if (p + 1 >= e) return false;
            uint8_t c1 = *p++, c2 = *p++;
            if (C.type[c1] < 4 || C.type[c2] < 4) return false;
            r = C.n1 + uint32_t(C.n2) * K + ((uint32_t(C.idx[b]) - C.n1 - C.n2) * K + C.idx[c1]) * K + C.idx[c2];
        }
        if (r >= C.ents.size()) return false;
        const Entry &en = C.ents[r];
        if (flag == 2 && upl > 0) flag = 0;
        if (C.space_join) {
            const uint8_t f0 = uint8_t(C.blob[en.off]);
            if (f0 >= 'a' && f0 <= 'z' && !nosp) { if (o >= oe) return false; *o++ = ' '; }
            nosp = false;
        }
        if (size_t(oe - o) < en.len) return false;
        std::memcpy(o, C.blob.data() + en.off, en.len);
        if (flag == 1) o[0] = (o[0] >= 'a' && o[0] <= 'z') ? uint8_t(o[0] ^ 0x20) : o[0];
        else if (flag == 2) for (size_t i = 0; i < en.len; ++i) if (o[i] >= 'a' && o[i] <= 'z') o[i] ^= 0x20;
        flag = 0;
        o += en.len;
    }
    return o == oe;
}

template <class F>
inline void parallel_for(size_t n, int threads, F &&f) {
    if (threads <= 1 || n <= 1) { for (size_t i = 0; i < n; ++i) f(i); return; }
    std::vector<std::thread> th;
    size_t T = std::min<size_t>(size_t(threads), n);
    std::atomic_size_t next{0};
    for (size_t t = 0; t < T; ++t)
        th.emplace_back([&] { for (size_t i; (i = next.fetch_add(1)) < n;) f(i); });
    for (auto &x : th) x.join();
}

struct Cand { uint64_t h; uint32_t cnt; uint32_t len; std::string s; };

} // namespace detail

inline void store_raw(const uint8_t *in, size_t n, std::vector<uint8_t> &out) {
    out.clear();
    out.reserve(n + 13);
    out.insert(out.end(), {'W', 'R', 'T', '1', 0});
    detail::put64(out, n);
    out.insert(out.end(), in, in + n);
}

// Forward transform. Always succeeds (may store).
inline void forward(const uint8_t *in, size_t n, std::vector<uint8_t> &out, const Options &opt = {}, Stats *st = nullptr) {
    using namespace detail;
    Stats S;
    const double t_start = now_s();
    if (n < 4096) { store_raw(in, n, out); S.out_size = out.size(); if (st) *st = S; return; }

    // ---- counting pass: byte histogram + token counts
    // Large inputs can either use the traditional strided sample or, when
    // sample_bytes is zero, the whole input.  Work decomposition depends only
    // on the input length, never on the worker count; counts are merged as
    // exact integer sums with the earliest representative position, so T=1 and
    // T=8 produce the same dictionary.
    const size_t BLK = 256 << 10;
    std::vector<std::pair<size_t, size_t>> blocks;
    const bool full_count = (opt.sample_bytes == 0);
    const bool contiguous = full_count || n <= opt.sample_bytes;
    if (contiguous) {
        size_t pieces = 1;
        if (full_count) {
            pieces = std::min<size_t>(64, std::max<size_t>(1, n / ((size_t)1 << 20)));
        } else {
            pieces = std::min<size_t>(16, std::max<size_t>(1, n / BLK));
        }
        size_t begin = 0;
        for (size_t k = 0; k < pieces; ++k) {
            const size_t end = (k + 1 == pieces) ? n : n * (k + 1) / pieces;
            if (end > begin) blocks.push_back({begin, end - begin});
            begin = end;
        }
    } else {
        size_t nb = std::max<size_t>(1, opt.sample_bytes / BLK);
        size_t stride = n / nb;
        for (size_t i = 0; i < nb; ++i) blocks.push_back({i * stride, std::min(BLK, n - i * stride)});
    }
    size_t sampled = 0;
    for (auto &bk : blocks) sampled += bk.second;
    uint64_t hist[256] = {0};
    const bool other_kinds = (opt.kinds & 0x1c) != 0;
    const uint64_t LOW = 0x2020202020202020ULL;

    struct LocalCounts {
        CountMap map{16};
        uint64_t hist[256] = {0};
    };
    const size_t worker_count = std::max<size_t>(1, std::min<size_t>(std::max(1, opt.threads), blocks.size()));
    std::vector<std::unique_ptr<LocalCounts>> locals(worker_count);
    for (auto &x : locals) x = std::make_unique<LocalCounts>();
    std::atomic_size_t next_block{0};
    parallel_for(worker_count, opt.threads, [&](size_t tid) {
        LocalCounts &lc = *locals[tid];
        for (;;) {
            const size_t bi = next_block.fetch_add(1, std::memory_order_relaxed);
            if (bi >= blocks.size()) break;
            const auto &bk = blocks[bi];
            const uint8_t *p = in + bk.first;
            const uint8_t *e = p + bk.second;
            const uint8_t *scan_limit = contiguous ? in + n : e;
            for (const uint8_t *q = p; q < e; ++q) ++lc.hist[*q];
            // In a contiguous full-input scan, do not count the continuation of
            // a run whose first byte belongs to the previous piece.  A token
            // starting in this piece may extend into the next piece, exactly as
            // it would in one serial scan.
            if (contiguous && p != in) {
                const uint8_t k0 = kTab.c[p[-1]], k1 = kTab.c[p[0]];
                if ((k0 == K_LOWER || k0 == K_UPPER) && (k1 == K_LOWER || k1 == K_UPPER)) {
                    while (p < e && is_letter(*p)) ++p;
                } else if (k0 == K_DIGIT && k1 == K_DIGIT) {
                    while (p < e && kTab.c[*p] == K_DIGIT) ++p;
                } else if (k0 == K_OTHER && k1 == K_OTHER) {
                    while (p < e && kTab.c[*p] == K_OTHER) ++p;
                }
            }
            while (p < e) {
                uint8_t k = kTab.c[*p];
                if (k == K_LOWER || k == K_UPPER) {
                    size_t L = letter_run(p, scan_limit);
                    if (L >= 2 && L <= MAXTOK) {
                        size_t up = 0;
                        for (size_t i = 0; i < L; ++i) up += !(p[i] & 0x20);
                        int cp = up == 0 ? 0 : (up == 1 && !(p[0] & 0x20)) ? 1 : (up == L) ? 2 : -1;
                        if (cp == 0 || (cp > 0 && opt.case_xform))
                            lc.map.add(in, hash_tok(p, L, scan_limit, LOW, nullptr), p, L, 1);
                    }
                    p += L;
                    continue;
                }
                if (!other_kinds || k == K_SPACE || k == K_NL) { ++p; continue; }
                Tok t = scan(p, scan_limit);
                if (t.kind != 0 && t.len >= 2 && t.len <= MAXTOK && ((opt.kinds >> t.kind) & 1))
                    lc.map.add(in, hash_tok(p, t.len, scan_limit, 0, nullptr), p, t.len, t.kind);
                p += t.len;
            }
        }
    });

    CountMap merged(18);
    for (auto &lp : locals) {
        for (int b = 0; b < 256; ++b) hist[b] += lp->hist[b];
        merged.merge(in, lp->map);
    }
    locals.clear();
    CountSlot *tab = merged.tab.data();
    const size_t TS = merged.tab.size();

    S.t_sample = now_s() - t_start;
    // ---- candidate selection
    std::vector<Cand> cands;
    {
        std::vector<uint32_t> ids;
        for (size_t i = 0; i < TS; ++i)
            if (tab[i].cnt >= opt.min_count) ids.push_back(uint32_t(i));
        std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
            uint64_t ga = uint64_t(tab[a].cnt) * (tab[a].len - 1), gb = uint64_t(tab[b].cnt) * (tab[b].len - 1);
            if (ga != gb) return ga > gb;
            if (tab[a].h != tab[b].h) return tab[a].h < tab[b].h;
            return CountMap::posof(tab[a]) < CountMap::posof(tab[b]);
        });
        size_t keep = std::min<size_t>(ids.size(), size_t(opt.max_dict) * 2);
        cands.reserve(keep);
        for (size_t j = 0; j < keep; ++j) {
            const CountSlot &cs = tab[ids[j]];
            size_t pos = size_t(cs.pos_lo) | (size_t(cs.pos_hi) << 32);
            std::string s(reinterpret_cast<const char *>(in + pos), cs.len);
            if (cs.kind == 1) for (auto &c : s) c = char(uint8_t(c) | 0x20);
            cands.push_back({cs.h, cs.cnt, cs.len, std::move(s)});
        }
    }

    // ---- reserved byte candidates: everything but letters, digits, space, LF, '&'
    std::vector<int> rb;
    for (int b = 0; b < 256; ++b) {
        uint8_t k = kTab.c[b];
        if (k == K_OTHER) rb.push_back(b);
    }
    std::stable_sort(rb.begin(), rb.end(), [&](int a, int b) { return hist[a] < hist[b]; });

    // ---- layout search: choose K and n1/n2/n3 maximising estimated byte gain
    Coder C;
    const double scale = double(sampled) / double(n);
    auto plan = [&](std::vector<Cand> &cs, bool final_pass) {
        std::sort(cs.begin(), cs.end(), [](const Cand &a, const Cand &b) {
            if (a.cnt != b.cnt) return a.cnt > b.cnt;
            if (a.h != b.h) return a.h < b.h;
            return a.s < b.s;
        });
        size_t D = cs.size();
        std::vector<double> G1(D + 1, 0), G2(D + 1, 0), G3(D + 1, 0);
        for (size_t i = 0; i < D; ++i) {
            double c = cs[i].cnt, L = cs[i].len, dc = (L + 1) * scale * opt.dict_weight;
            G1[i + 1] = G1[i] + std::max(0.0, c * (L - 1) - dc);
            G2[i + 1] = G2[i] + std::max(0.0, c * (L - 2) - dc);
            G3[i + 1] = G3[i] + std::max(0.0, c * (L - 3) - dc);
        }
        double best = -1e300; int bK = 0, bn1 = 0, bn2 = 0, bn3 = 0;
        int maxK = int(rb.size()) - (opt.space_join ? 4 : 3);
        if (maxK > 250) maxK = 250;
        double esc = 0;
        const int base = opt.space_join ? 4 : 3;
        for (int i = 0; i < base && i < int(rb.size()); ++i) esc += double(hist[rb[i]]) * opt.esc_weight;
        for (int K = 1; K <= maxK; ++K) {
            esc += double(hist[rb[K + base - 1]]) * opt.esc_weight;
            if (opt.force_k && K != opt.force_k) continue;
            for (int n3 = 0; n3 <= std::min(K, 8); ++n3)
                for (int n2 = 0; n2 + n3 <= K; ++n2) {
                    int n1 = K - n2 - n3;
                    if (n1 > opt.max_n1) continue;
                    size_t a = std::min<size_t>(D, n1);
                    size_t b = std::min<size_t>(D, a + size_t(n2) * K);
                    size_t c = std::min<size_t>(D, b + size_t(n3) * K * K);
                    double g = G1[a] + (G2[b] - G2[a]) + (G3[c] - G3[b]) - esc;
                    if (g > best) { best = g; bK = K; bn1 = n1; bn2 = n2; bn3 = n3; }
                }
        }
        if (bK == 0) return false;
        C.K = uint8_t(bK); C.n1 = uint8_t(bn1); C.n2 = uint8_t(bn2); C.n3 = uint8_t(bn3);
        C.ESC = uint8_t(rb[0]); C.CAP = uint8_t(rb[1]); C.UPP = uint8_t(rb[2]);
        C.space_join = opt.space_join;
        C.transpose = opt.transpose;
        if (opt.space_join) C.NOSP = uint8_t(rb[3]);
        for (int i = 0; i < bK; ++i) C.codes[i] = uint8_t(rb[(opt.space_join ? 4 : 3) + i]);
        C.build_types();
        // drop entries that contain reserved bytes, exceed capacity or do not pay
        std::vector<Cand> keep;
        uint64_t cap = std::min<uint64_t>(C.capacity(), opt.max_dict);
        for (size_t i = 0; i < D && keep.size() < cap; ++i) {
            const Cand &x = cs[i];
            bool bad = false;
            for (char ch : x.s) if (C.reserved[uint8_t(ch)]) { bad = true; break; }
            if (bad) continue;
            size_t r = keep.size();
            int clen = r < size_t(bn1) ? 1 : (r < size_t(bn1) + size_t(bn2) * bK ? 2 : 3);
            if (double(x.cnt) * (double(x.len) - clen) <= (x.len + 1) * scale * opt.dict_weight) continue;
            keep.push_back(x);
        }
        (void)final_pass;
        cs.swap(keep);
        return true;
    };
    bool ok = true;
    for (int it = 0; it < 3 && ok; ++it) ok = plan(cands, it == 2);
    if (!ok || cands.empty()) { store_raw(in, n, out); S.out_size = out.size(); if (st) *st = S; return; }
    // final code assignment in count order (plan sorted and filtered already);
    // optionally re-order inside each code-length group (1: alphabetical, 2: by suffix)
    if (opt.order) {
        size_t g1 = std::min<size_t>(cands.size(), C.n1);
        size_t g2 = std::min<size_t>(cands.size(), g1 + size_t(C.n2) * C.K);
        if (opt.order == 2) for (auto &x : cands) std::reverse(x.s.begin(), x.s.end());
        auto srt = [&](size_t a, size_t b) {
            std::sort(cands.begin() + a, cands.begin() + b, [](const Cand &x, const Cand &y) { return x.s < y.s; });
        };
        if (opt.order_groups & 1) srt(0, g1);
        if (opt.order_groups & 2) srt(g1, g2);
        if (opt.order_groups & 4) srt(g2, cands.size());
        if (opt.order == 2) for (auto &x : cands) std::reverse(x.s.begin(), x.s.end());
    }
    C.ents.resize(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        Entry &en = C.ents[i];
        en.h = cands[i].h; en.off = uint32_t(C.blob.size()); en.len = uint8_t(cands[i].len);
        C.blob += cands[i].s;
        C.assign_code(en, uint32_t(i));
    }
    C.build_table();
    C.case_xform = opt.case_xform;
    C.kinds = opt.kinds;

    // ---- encode chunks
    size_t CH = opt.chunk_bytes;
    size_t nch = (n + CH - 1) / CH;
    std::vector<std::unique_ptr<uint8_t[]>> enc(nch);
    std::vector<size_t> esz(nch);
    S.t_plan = now_s() - t_start - S.t_sample;
    parallel_for(nch, opt.threads, [&](size_t i) {
        size_t off = i * CH, len = std::min(CH, n - off);
        size_t cap = len + len / 4 + 4096;
        enc[i].reset(new uint8_t[cap]);
        esz[i] = encode_chunk(in + off, len, enc[i].get(), cap, C);
    });
    S.t_encode = now_s() - t_start - S.t_sample - S.t_plan;

    out.clear();
    out.insert(out.end(), {'W', 'R', 'T', '1', 1});
    put64(out, n);
    C.case_xform = opt.case_xform;
    out.insert(out.end(), {C.K, C.n1, C.n2, C.n3, C.ESC, C.CAP, C.UPP,
                           uint8_t((opt.case_xform ? 1 : 0) | (C.space_join ? 2 : 0) | (C.transpose ? 4 : 0))});
    if (C.space_join) out.push_back(C.NOSP);
    out.insert(out.end(), C.codes, C.codes + C.K);
    put32(out, uint32_t(C.ents.size()));
    put32(out, uint32_t(CH));
    put32(out, uint32_t(nch));
    for (size_t i = 0; i < nch; ++i) put32(out, uint32_t(esz[i]));
    size_t dstart = out.size();
    for (auto &en : C.ents) {
        out.insert(out.end(), C.blob.begin() + en.off, C.blob.begin() + en.off + en.len);
        out.push_back(C.ESC);
    }
    S.dict_bytes = out.size() - dstart;
    size_t total = out.size();
    bool overflow = false;
    for (size_t i = 0; i < nch; ++i) { if (esz[i] == SIZE_MAX) overflow = true; else total += esz[i]; }
    if (overflow) { store_raw(in, n, out); S.out_size = out.size(); if (st) *st = S; return; }
    if (double(total) > opt.bypass_ratio * double(n)) {
        store_raw(in, n, out); S.out_size = out.size(); if (st) *st = S; return;
    }
    out.reserve(total);
    for (size_t i = 0; i < nch; ++i) out.insert(out.end(), enc[i].get(), enc[i].get() + esz[i]);
    S.bypass = false; S.dict = uint32_t(C.ents.size()); S.K = C.K; S.n1 = C.n1; S.n2 = C.n2; S.n3 = C.n3;
    S.out_size = out.size();
    if (st) *st = S;
}

inline void forward(const std::vector<uint8_t> &in, std::vector<uint8_t> &out, const Options &opt = {}, Stats *st = nullptr) {
    forward(in.data(), in.size(), out, opt, st);
}

// Settings tuned against the pipr backends on enwik8 (bsc -b100e2 and pipr fast):
// letter words only, code alphabet chosen by estimated byte gain, codes of the
// 2- and 3-byte groups ordered by word suffix.
inline Options backend_options(bool cm_backend) {
    Options o;
    o.kinds = 0x2;
    o.esc_weight = 1.0;
    o.order = 2;
    o.order_groups = 6;
    (void)cm_backend;
    return o;
}

// True if buf looks like a WRT stream.
inline bool is_wrt(const uint8_t *in, size_t n) {
    return n >= 13 && std::memcmp(in, "WRT1", 4) == 0 && in[4] <= 1;
}

// Inverse transform. Returns false on malformed input.
inline bool inverse(const uint8_t *in, size_t n, std::vector<uint8_t> &out, int threads = 1) {
    using namespace detail;
    if (!is_wrt(in, n)) return false;
    uint64_t raw = get64(in + 5);
    if (in[4] == 0) {
        if (n - 13 != raw) return false;
        out.assign(in + 13, in + n);
        return true;
    }
    const uint8_t *p = in + 13, *e = in + n;
    if (e - p < 8) return false;
    Coder C;
    C.K = p[0]; C.n1 = p[1]; C.n2 = p[2]; C.n3 = p[3]; C.ESC = p[4]; C.CAP = p[5]; C.UPP = p[6];
    const uint8_t hflags = p[7];
    p += 8;
    if (hflags & ~7u) return false;
    C.transpose = (hflags & 4) != 0;
    if (hflags & 2) { if (p >= e) return false; C.space_join = true; C.NOSP = *p++; }
    if (C.K == 0 || int(C.n1) + C.n2 + C.n3 != C.K || size_t(e - p) < C.K + 12u) return false;
    std::memcpy(C.codes, p, C.K); p += C.K;
    {
        bool seen[256] = {false};
        seen[C.ESC] = true;
        if (seen[C.CAP]) return false;
        seen[C.CAP] = true;
        if (seen[C.UPP]) return false;
        seen[C.UPP] = true;
        if (C.space_join) {
            if (seen[C.NOSP]) return false;
            seen[C.NOSP] = true;
        }
        for (int i = 0; i < C.K; ++i) {
            if (seen[C.codes[i]]) return false;
            seen[C.codes[i]] = true;
        }
    }
    C.build_types();
    uint32_t D = get32(p), CH = get32(p + 4), nch = get32(p + 8);
    p += 12;
    if (CH == 0 || raw > (uint64_t)std::numeric_limits<size_t>::max() || D > C.capacity()) return false;
    // Avoid raw+CH-1 overflow and bound every attacker-controlled count by
    // bytes actually present before allocating count-sized memory.  Dictionary
    // entries are non-empty and ESC-terminated, so each costs at least 2 bytes.
    const uint64_t want_chunks = raw / CH + (raw % CH != 0);
    if (uint64_t(nch) != want_chunks) return false;
    if ((uint64_t)nch > (uint64_t)(e - p) / 4) return false;
    std::vector<size_t> esz(nch);
    for (uint32_t i = 0; i < nch; ++i) esz[i] = get32(p + 4 * i);
    p += size_t(nch) * 4;
    if ((uint64_t)D > (uint64_t)(e - p) / 2) return false;
    try {
        C.ents.resize(D);
    } catch (const std::bad_alloc &) { return false; }
    size_t max_entry_len = 1;
    for (uint32_t i = 0; i < D; ++i) {
        const uint8_t *q = p;
        while (q < e && *q != C.ESC) ++q;
        if (q >= e || q == p || size_t(q - p) > 255) return false;
        Entry &en = C.ents[i];
        en.off = uint32_t(C.blob.size()); en.len = uint8_t(q - p);
        max_entry_len = std::max(max_entry_len, size_t(en.len));
        C.blob.append(reinterpret_cast<const char *>(p), size_t(q - p));
        p = q + 1;
    }
    std::vector<size_t> eoff(nch);
    size_t acc = 0;
    const size_t payload_left = size_t(e - p);
    for (uint32_t i = 0; i < nch; ++i) {
        eoff[i] = acc;
        if (esz[i] > payload_left - acc) return false;
        acc += esz[i];
    }
    if (acc != payload_left) return false;
    // A one-byte code can expand to at most the longest dictionary entry plus
    // the optional implied space; longer codes and escapes expand less.  Thus
    // the declared raw size is never allowed to be decoupled from the actual
    // encoded payload (256:1 is the format-wide worst case, 41:1 for streams
    // written by this encoder's <=40-byte tokens).
    const uint64_t expansion = uint64_t(max_entry_len) + (C.space_join ? 1u : 0u);
    if (!acc || expansion > std::numeric_limits<uint64_t>::max() / acc ||
        raw > uint64_t(acc) * expansion) return false;
    try {
        out.resize((size_t)raw);
    } catch (const std::bad_alloc &) {
        out.clear();
        return false;
    }
    std::atomic_bool good{true};
    parallel_for(nch, threads, [&](size_t i) {
        size_t off = i * size_t(CH), len = std::min<size_t>(CH, raw - off);
        if (!decode_chunk(p + eoff[i], esz[i], out.data() + off, len, C)) good = false;
    });
    return good.load();
}

inline bool inverse(const std::vector<uint8_t> &in, std::vector<uint8_t> &out, int threads = 1) {
    return inverse(in.data(), in.size(), out, threads);
}

} // namespace pipr_wrt
