#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "pipr_solid.hpp"

namespace pipr_scrypt {

inline void secure_zero(void *p, size_t n) noexcept {
    volatile uint8_t *v = (volatile uint8_t *)p;
    while (n--) *v++ = 0;
}

inline std::array<uint8_t, 32> hmac_sha256(const uint8_t *key, size_t key_len,
                                           const uint8_t *data, size_t data_len) noexcept {
    std::array<uint8_t, 64> block{};
    if (key_len > block.size()) {
        const auto hashed = pipr_solid::Sha256::compute(key, key_len);
        std::memcpy(block.data(), hashed.data(), hashed.size());
    } else if (key_len != 0) {
        std::memcpy(block.data(), key, key_len);
    }

    std::array<uint8_t, 64> inner{}, outer{};
    for (size_t i = 0; i < block.size(); ++i) {
        inner[i] = (uint8_t)(block[i] ^ 0x36);
        outer[i] = (uint8_t)(block[i] ^ 0x5c);
    }

    pipr_solid::Sha256 h;
    h.update(inner.data(), inner.size());
    h.update(data, data_len);
    const auto digest = h.final();

    pipr_solid::Sha256 o;
    o.update(outer.data(), outer.size());
    o.update(digest.data(), digest.size());
    const auto out = o.final();
    secure_zero(block.data(), block.size());
    secure_zero(inner.data(), inner.size());
    secure_zero(outer.data(), outer.size());
    return out;
}

// PBKDF2-HMAC-SHA256 restricted to one iteration, which is exactly what
// scrypt uses at its input and output boundaries.
inline bool pbkdf2_sha256_c1(const uint8_t *password, size_t password_len,
                             const uint8_t *salt, size_t salt_len,
                             uint8_t *out, size_t out_len) noexcept {
    if (out_len == 0 || out_len > 32ull * 0xffffffffull) return false;
    std::vector<uint8_t> block_input(salt_len + 4);
    if (salt_len != 0) std::memcpy(block_input.data(), salt, salt_len);
    for (size_t i = 0; i * 32 < out_len; ++i) {
        const uint32_t block_index = (uint32_t)(i + 1);
        block_input[salt_len + 0] = (uint8_t)(block_index >> 24);
        block_input[salt_len + 1] = (uint8_t)(block_index >> 16);
        block_input[salt_len + 2] = (uint8_t)(block_index >> 8);
        block_input[salt_len + 3] = (uint8_t)block_index;
        const auto digest = hmac_sha256(password, password_len, block_input.data(), block_input.size());
        const size_t take = std::min<size_t>(32, out_len - i * 32);
        std::memcpy(out + i * 32, digest.data(), take);
    }
    secure_zero(block_input.data(), block_input.size());
    return true;
}

inline uint32_t load32le(const uint8_t *p) noexcept {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline void store32le(uint8_t *p, uint32_t v) noexcept {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

inline uint32_t rotl32(uint32_t x, unsigned n) noexcept { return (x << n) | (x >> (32 - n)); }

inline void salsa20_8(uint8_t block[64]) noexcept {
    uint32_t x[16], z[16];
    for (int i = 0; i < 16; ++i) x[i] = z[i] = load32le(block + i * 4);
    for (int round = 0; round < 8; round += 2) {
        z[ 4] ^= rotl32((uint32_t)(z[ 0] + z[12]), 7);  z[ 8] ^= rotl32((uint32_t)(z[ 4] + z[ 0]), 9);
        z[12] ^= rotl32((uint32_t)(z[ 8] + z[ 4]), 13); z[ 0] ^= rotl32((uint32_t)(z[12] + z[ 8]), 18);
        z[ 9] ^= rotl32((uint32_t)(z[ 5] + z[ 1]), 7);  z[13] ^= rotl32((uint32_t)(z[ 9] + z[ 5]), 9);
        z[ 1] ^= rotl32((uint32_t)(z[13] + z[ 9]), 13); z[ 5] ^= rotl32((uint32_t)(z[ 1] + z[13]), 18);
        z[14] ^= rotl32((uint32_t)(z[10] + z[ 6]), 7);  z[ 2] ^= rotl32((uint32_t)(z[14] + z[10]), 9);
        z[ 6] ^= rotl32((uint32_t)(z[ 2] + z[14]), 13); z[10] ^= rotl32((uint32_t)(z[ 6] + z[ 2]), 18);
        z[ 3] ^= rotl32((uint32_t)(z[15] + z[11]), 7);  z[ 7] ^= rotl32((uint32_t)(z[ 3] + z[15]), 9);
        z[11] ^= rotl32((uint32_t)(z[ 7] + z[ 3]), 13); z[15] ^= rotl32((uint32_t)(z[11] + z[ 7]), 18);
        z[ 1] ^= rotl32((uint32_t)(z[ 0] + z[ 3]), 7);  z[ 2] ^= rotl32((uint32_t)(z[ 1] + z[ 0]), 9);
        z[ 3] ^= rotl32((uint32_t)(z[ 2] + z[ 1]), 13); z[ 0] ^= rotl32((uint32_t)(z[ 3] + z[ 2]), 18);
        z[ 6] ^= rotl32((uint32_t)(z[ 5] + z[ 4]), 7);  z[ 7] ^= rotl32((uint32_t)(z[ 6] + z[ 5]), 9);
        z[ 4] ^= rotl32((uint32_t)(z[ 7] + z[ 6]), 13); z[ 5] ^= rotl32((uint32_t)(z[ 4] + z[ 7]), 18);
        z[11] ^= rotl32((uint32_t)(z[10] + z[ 9]), 7);  z[ 8] ^= rotl32((uint32_t)(z[11] + z[10]), 9);
        z[ 9] ^= rotl32((uint32_t)(z[ 8] + z[11]), 13); z[10] ^= rotl32((uint32_t)(z[ 9] + z[ 8]), 18);
        z[12] ^= rotl32((uint32_t)(z[15] + z[14]), 7);  z[13] ^= rotl32((uint32_t)(z[12] + z[15]), 9);
        z[14] ^= rotl32((uint32_t)(z[13] + z[12]), 13); z[15] ^= rotl32((uint32_t)(z[14] + z[13]), 18);
    }
    for (int i = 0; i < 16; ++i) store32le(block + i * 4, x[i] + z[i]);
    secure_zero(x, sizeof(x)); secure_zero(z, sizeof(z));
}

inline void block_mix(const uint8_t *input, uint8_t *output, uint8_t temp[64], uint32_t r) noexcept {
    std::memcpy(temp, input + (2 * r - 1) * 64, 64);
    for (uint32_t i = 0; i < 2 * r; ++i) {
        for (int j = 0; j < 64; ++j) temp[j] ^= input[i * 64 + j];
        salsa20_8(temp);
        std::memcpy(output + (i / 2 + (i & 1) * r) * 64, temp, 64);
    }
}

inline void romix(uint8_t *block, uint8_t *memory, uint8_t *xy, uint64_t n, uint32_t r) noexcept {
    const size_t block_bytes = (size_t)r * 128;
    std::memcpy(xy, block, block_bytes);
    for (uint64_t i = 0; i < n; ++i) {
        std::memcpy(memory + (size_t)i * block_bytes, xy, block_bytes);
        block_mix(xy, xy + block_bytes, xy + block_bytes * 2, r);
        std::memcpy(xy, xy + block_bytes, block_bytes);
    }
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t j = ((uint64_t)load32le(xy + block_bytes - 64)) & (n - 1);
        const uint8_t *v = memory + (size_t)j * block_bytes;
        for (size_t k = 0; k < block_bytes; ++k) xy[k] ^= v[k];
        block_mix(xy, xy + block_bytes, xy + block_bytes * 2, r);
        std::memcpy(xy, xy + block_bytes, block_bytes);
    }
    std::memcpy(block, xy, block_bytes);
}

inline bool derive(const uint8_t *password, size_t password_len,
                   const uint8_t *salt, size_t salt_len,
                   uint64_t n, uint32_t r, uint32_t p,
                   uint8_t *out, size_t out_len) noexcept {
    if (n < 2 || (n & (n - 1)) != 0 || r == 0 || p == 0 || out_len == 0) return false;
    if ((uint64_t)r * p >= (1ull << 30)) return false;
    const uint64_t block_bytes64 = (uint64_t)r * 128;
    const uint64_t b_len64 = block_bytes64 * p;
    const uint64_t memory_len64 = block_bytes64 * n;
    if (b_len64 > SIZE_MAX || memory_len64 > SIZE_MAX || block_bytes64 * 3 > SIZE_MAX) return false;

    const size_t b_len = (size_t)b_len64;
    try {
        std::vector<uint8_t> b(b_len), memory((size_t)memory_len64), xy((size_t)block_bytes64 * 3);
        if (!pbkdf2_sha256_c1(password, password_len, salt, salt_len, b.data(), b.size())) return false;
        for (uint32_t lane = 0; lane < p; ++lane) {
            romix(b.data() + (size_t)lane * (size_t)block_bytes64, memory.data(), xy.data(), n, r);
        }
        const bool ok = pbkdf2_sha256_c1(password, password_len, b.data(), b.size(), out, out_len);
        secure_zero(b.data(), b.size());
        secure_zero(memory.data(), memory.size());
        secure_zero(xy.data(), xy.size());
        return ok;
    } catch (...) {
        return false;
    }
}

}  // namespace pipr_scrypt
