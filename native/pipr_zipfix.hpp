// pipr_zipfix.hpp - make ZIP header CRC/size fields derivable from members.
//
// Every recompressed ZIP member's CRC-32, compressed size and uncompressed size
// are stored again in its local header (or data descriptor) and in the central
// directory.  Those values follow from the member content, which the semantic
// coder already transmits, so they are XORed with the derived values before
// coding (matching fields become zero) and XORed back after reconstruction.
// Field locations are found only from bytes the transform never changes
// (signatures, name/extra lengths, data_start, EOCD offsets); the encoder
// accepts the transform only if planning on the patched bytes reproduces the
// identical patch list and no patch touches a recompressed payload.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace pipr_zipfix {

struct Member {
    size_t data_start = 0;
    size_t csize = 0;
    uint64_t usize = 0;
    uint32_t crc = 0;
    std::vector<std::pair<size_t, size_t>> payload;  // outer spans of the deflate payload
};

struct Patch {
    size_t pos = 0;
    uint32_t val = 0;
    bool operator==(const Patch &o) const noexcept { return pos == o.pos && val == o.val; }
};

inline uint32_t rd16(const uint8_t *p) noexcept { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
inline uint32_t rd32(const uint8_t *p) noexcept {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline void plan(const uint8_t *d, size_t n, const std::vector<Member> &ms, std::vector<Patch> &out) {
    out.clear();
    std::unordered_map<size_t, size_t> by_local;
    for (size_t i = 0; i < ms.size(); ++i) {
        const Member &m = ms[i];
        if (m.csize >= 0xffffffffull || m.usize >= 0xffffffffull) continue;
        if (m.data_start < 30 || m.data_start > n) continue;
        const size_t hi = m.data_start - 30;
        const size_t lo = hi > 4096 ? hi - 4096 : 0;
        size_t L = SIZE_MAX;
        for (size_t c = hi + 1; c-- > lo;) {
            if (d[c] == 'P' && d[c + 1] == 'K' && d[c + 2] == 3 && d[c + 3] == 4 &&
                c + 30 + rd16(d + c + 26) + rd16(d + c + 28) == m.data_start) {
                L = c;
                break;
            }
        }
        if (L == SIZE_MAX) continue;
        by_local.emplace(L, i);
        const uint32_t flags = rd16(d + L + 6);
        if (!(flags & 8)) {
            out.push_back({L + 14, m.crc});
            out.push_back({L + 18, (uint32_t)m.csize});
            out.push_back({L + 22, (uint32_t)m.usize});
        } else {
            size_t D = m.data_start + m.csize;
            if (D + 4 <= n && d[D] == 'P' && d[D + 1] == 'K' && d[D + 2] == 7 && d[D + 3] == 8) D += 4;
            if (D + 12 <= n) {
                out.push_back({D, m.crc});
                out.push_back({D + 4, (uint32_t)m.csize});
                out.push_back({D + 8, (uint32_t)m.usize});
            }
        }
    }
    if (by_local.empty()) return;
    for (size_t E = 0; E + 22 <= n; ++E) {
        const void *hit = std::memchr(d + E, 'P', n - 21 - E);
        if (!hit) break;
        E = (size_t)((const uint8_t *)hit - d);
        if (!(d[E + 1] == 'K' && d[E + 2] == 5 && d[E + 3] == 6)) continue;
        const size_t cd_size = rd32(d + E + 12), cd_off = rd32(d + E + 16);
        if (cd_size > E) continue;
        size_t C = E - cd_size;
        if (cd_off > C) continue;
        const size_t base = C - cd_off;
        while (C + 46 <= E && d[C] == 'P' && d[C + 1] == 'K' && d[C + 2] == 1 && d[C + 3] == 2) {
            const size_t L = base + rd32(d + C + 42);
            auto it = by_local.find(L);
            if (it != by_local.end()) {
                const Member &m = ms[it->second];
                out.push_back({C + 16, m.crc});
                out.push_back({C + 20, (uint32_t)m.csize});
                out.push_back({C + 24, (uint32_t)m.usize});
            }
            C += 46 + (size_t)rd16(d + C + 28) + rd16(d + C + 30) + rd16(d + C + 32);
        }
    }
}

inline void apply(uint8_t *d, size_t n, const std::vector<Patch> &ps) noexcept {
    for (const Patch &p : ps) {
        if (p.pos + 4 > n) continue;
        for (int k = 0; k < 4; ++k) d[p.pos + (size_t)k] ^= (uint8_t)(p.val >> (8 * k));
    }
}

// Encoder side: returns true and the patched copy when the transform is safe.
inline bool make(const uint8_t *d, size_t n, const std::vector<Member> &ms, std::vector<uint8_t> &patched) {
    std::vector<Patch> p1, p2;
    plan(d, n, ms, p1);
    if (p1.empty()) return false;
    std::vector<std::pair<size_t, size_t>> spans;
    for (const Patch &p : p1) {
        if (p.pos + 4 > n) return false;
        spans.push_back({p.pos, p.pos + 4});
    }
    for (const Member &m : ms)
        for (const auto &f : m.payload) spans.push_back({f.first, f.first + f.second});
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i - 1].second) return false;
    patched.assign(d, d + n);
    apply(patched.data(), n, p1);
    plan(patched.data(), n, ms, p2);
    return p1 == p2;
}

}  // namespace pipr_zipfix
