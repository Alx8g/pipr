#pragma once

// Portable AES-256-GCM (NIST SP 800-38D), implemented only with C++20.
// The public ABI matches native/pipr_crypto_bridge.swift: ciphertext is followed
// by a 16 byte tag on encryption, and decryption accepts that combined form.

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

namespace pipr_aesgcm_detail {

constexpr size_t kKeyBytes = 32;
constexpr size_t kNonceBytes = 12;
constexpr size_t kTagBytes = 16;
constexpr size_t kBlockBytes = 16;
constexpr size_t kRoundKeyBytes = 240;

inline void secure_zero(void *p, size_t n) noexcept {
    volatile uint8_t *v = static_cast<volatile uint8_t *>(p);
    while (n--) *v++ = 0;
}

constexpr uint8_t xtime(uint8_t x) noexcept {
    return (uint8_t)((uint8_t)(x << 1) ^ ((x & 0x80u) ? 0x1bu : 0u));
}

constexpr uint8_t gf_mul(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & 1u) p ^= a;
        const bool high = (a & 0x80u) != 0;
        a = (uint8_t)(a << 1);
        if (high) a ^= 0x1bu;
        b = (uint8_t)(b >> 1);
    }
    return p;
}

constexpr uint8_t gf_pow(uint8_t a, unsigned exponent) noexcept {
    uint8_t result = 1;
    while (exponent != 0) {
        if (exponent & 1u) result = gf_mul(result, a);
        a = gf_mul(a, a);
        exponent >>= 1;
    }
    return result;
}

constexpr uint8_t rotl8(uint8_t x, unsigned n) noexcept {
    return (uint8_t)((uint8_t)(x << n) | (uint8_t)(x >> (8 - n)));
}

constexpr std::array<uint8_t, 256> make_sbox() noexcept {
    std::array<uint8_t, 256> box{};
    for (unsigned i = 0; i < 256; ++i) {
        const uint8_t inverse = i == 0 ? 0 : gf_pow((uint8_t)i, 254);
        box[i] = (uint8_t)(inverse ^ rotl8(inverse, 1) ^ rotl8(inverse, 2) ^
                           rotl8(inverse, 3) ^ rotl8(inverse, 4) ^ 0x63u);
    }
    return box;
}

constexpr std::array<uint8_t, 256> kSbox = make_sbox();

struct RoundKeys {
    std::array<uint8_t, kRoundKeyBytes> bytes{};
};

inline RoundKeys expand_key(const uint8_t key[kKeyBytes]) noexcept {
    RoundKeys keys;
    std::memcpy(keys.bytes.data(), key, kKeyBytes);
    uint8_t rcon = 1;
    for (size_t generated = kKeyBytes; generated < kRoundKeyBytes; generated += 4) {
        uint8_t temp[4] = {
            keys.bytes[generated - 4], keys.bytes[generated - 3],
            keys.bytes[generated - 2], keys.bytes[generated - 1]
        };
        if ((generated % kKeyBytes) == 0) {
            const uint8_t first = temp[0];
            temp[0] = (uint8_t)(kSbox[temp[1]] ^ rcon);
            temp[1] = kSbox[temp[2]];
            temp[2] = kSbox[temp[3]];
            temp[3] = kSbox[first];
            rcon = xtime(rcon);
        } else if ((generated % kKeyBytes) == 16) {
            temp[0] = kSbox[temp[0]];
            temp[1] = kSbox[temp[1]];
            temp[2] = kSbox[temp[2]];
            temp[3] = kSbox[temp[3]];
        }
        for (size_t i = 0; i < 4; ++i) {
            keys.bytes[generated + i] = (uint8_t)(keys.bytes[generated - kKeyBytes + i] ^ temp[i]);
        }
        secure_zero(temp, sizeof(temp));
    }
    return keys;
}

inline void add_round_key(uint8_t state[kBlockBytes], const uint8_t *round_key) noexcept {
    for (size_t i = 0; i < kBlockBytes; ++i) state[i] ^= round_key[i];
}

inline void sub_bytes(uint8_t state[kBlockBytes]) noexcept {
    for (size_t i = 0; i < kBlockBytes; ++i) state[i] = kSbox[state[i]];
}

inline void shift_rows(uint8_t state[kBlockBytes]) noexcept {
    const uint8_t old[kBlockBytes] = {
        state[0], state[1], state[2], state[3],
        state[4], state[5], state[6], state[7],
        state[8], state[9], state[10], state[11],
        state[12], state[13], state[14], state[15]
    };
    state[0] = old[0];   state[4] = old[4];   state[8] = old[8];    state[12] = old[12];
    state[1] = old[5];   state[5] = old[9];   state[9] = old[13];   state[13] = old[1];
    state[2] = old[10];  state[6] = old[14];  state[10] = old[2];   state[14] = old[6];
    state[3] = old[15];  state[7] = old[3];   state[11] = old[7];   state[15] = old[11];
}

inline void mix_columns(uint8_t state[kBlockBytes]) noexcept {
    for (size_t column = 0; column < 4; ++column) {
        uint8_t *s = state + column * 4;
        const uint8_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3];
        s[0] = (uint8_t)(gf_mul(a0, 2) ^ gf_mul(a1, 3) ^ a2 ^ a3);
        s[1] = (uint8_t)(a0 ^ gf_mul(a1, 2) ^ gf_mul(a2, 3) ^ a3);
        s[2] = (uint8_t)(a0 ^ a1 ^ gf_mul(a2, 2) ^ gf_mul(a3, 3));
        s[3] = (uint8_t)(gf_mul(a0, 3) ^ a1 ^ a2 ^ gf_mul(a3, 2));
    }
}

inline void encrypt_block(const RoundKeys &keys, const uint8_t input[kBlockBytes],
                          uint8_t output[kBlockBytes]) noexcept {
    uint8_t state[kBlockBytes];
    std::memcpy(state, input, kBlockBytes);
    add_round_key(state, keys.bytes.data());
    for (size_t round = 1; round < 14; ++round) {
        sub_bytes(state);
        shift_rows(state);
        mix_columns(state);
        add_round_key(state, keys.bytes.data() + round * kBlockBytes);
    }
    sub_bytes(state);
    shift_rows(state);
    add_round_key(state, keys.bytes.data() + 14 * kBlockBytes);
    std::memcpy(output, state, kBlockBytes);
    secure_zero(state, sizeof(state));
}

inline uint64_t load_be64(const uint8_t *p) noexcept {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v = (v << 8) | p[i];
    return v;
}

inline void store_be64(uint8_t *p, uint64_t v) noexcept {
    for (unsigned i = 0; i < 8; ++i) p[i] = (uint8_t)(v >> (56 - i * 8));
}

// Multiply two GHASH field elements.  The operands and result are stored as
// big-endian 128 bit strings, matching the representation in SP 800-38D.
inline void gf128_mul(uint64_t xh, uint64_t xl, uint64_t yh, uint64_t yl,
                      uint64_t &outh, uint64_t &outl) noexcept {
    uint64_t zh = 0, zl = 0;
    uint64_t vh = yh, vl = yl;
    auto accumulate_bit = [&](uint64_t bit) {
        const uint64_t take = UINT64_C(0) - bit;
        zh ^= vh & take;
        zl ^= vl & take;
        const uint64_t reduce = UINT64_C(0) - (vl & 1u);
        vl = (vl >> 1) | (vh << 63);
        vh >>= 1;
        vh ^= UINT64_C(0xe100000000000000) & reduce;
    };
    for (int bit_index = 63; bit_index >= 0; --bit_index) accumulate_bit((xh >> bit_index) & 1u);
    for (int bit_index = 63; bit_index >= 0; --bit_index) accumulate_bit((xl >> bit_index) & 1u);
    outh = zh;
    outl = zl;
}

struct GhashState {
    uint64_t hh = 0;
    uint64_t hl = 0;
    uint64_t yh = 0;
    uint64_t yl = 0;
};

inline void ghash_block(GhashState &state, const uint8_t *block, size_t length) noexcept {
    uint8_t padded[kBlockBytes]{};
    if (length != 0) std::memcpy(padded, block, length);
    state.yh ^= load_be64(padded);
    state.yl ^= load_be64(padded + 8);
    uint64_t outh = 0, outl = 0;
    gf128_mul(state.yh, state.yl, state.hh, state.hl, outh, outl);
    state.yh = outh;
    state.yl = outl;
    secure_zero(padded, sizeof(padded));
}

inline void ghash_update(GhashState &state, const uint8_t *data, uint64_t length) noexcept {
    while (length >= kBlockBytes) {
        ghash_block(state, data, kBlockBytes);
        data += kBlockBytes;
        length -= kBlockBytes;
    }
    if (length != 0) ghash_block(state, data, (size_t)length);
}

inline void ghash_lengths(GhashState &state, uint64_t aad_bits, uint64_t ciphertext_bits) noexcept {
    uint8_t lengths[kBlockBytes];
    store_be64(lengths, aad_bits);
    store_be64(lengths + 8, ciphertext_bits);
    ghash_block(state, lengths, kBlockBytes);
    secure_zero(lengths, sizeof(lengths));
}

inline void inc32(uint8_t counter[kBlockBytes]) noexcept {
    for (int i = 15; i >= 12; --i) {
        counter[i] = (uint8_t)(counter[i] + 1);
        if (counter[i] != 0) break;
    }
}

struct GcmContext {
    RoundKeys keys;
    GhashState hash;
    uint8_t j0[kBlockBytes]{};
    uint8_t counter[kBlockBytes]{};
};

inline bool lengths_valid(long aad_length, long input_length) noexcept {
    if (aad_length < 0 || input_length < 0) return false;
    constexpr uint64_t max_ciphertext_bytes = (UINT64_C(1) << 36) - 32;
    const uint64_t aad = (uint64_t)aad_length;
    const uint64_t input = (uint64_t)input_length;
    return aad <= std::numeric_limits<uint64_t>::max() / 8 &&
           input <= max_ciphertext_bytes;
}

inline bool init_context(GcmContext &context, const uint8_t *key, const uint8_t *nonce) noexcept {
    context.keys = expand_key(key);
    uint8_t zero[kBlockBytes]{};
    uint8_t h[kBlockBytes];
    encrypt_block(context.keys, zero, h);
    context.hash.hh = load_be64(h);
    context.hash.hl = load_be64(h + 8);
    std::memcpy(context.j0, nonce, kNonceBytes);
    context.j0[12] = 0;
    context.j0[13] = 0;
    context.j0[14] = 0;
    context.j0[15] = 1;
    std::memcpy(context.counter, context.j0, kBlockBytes);
    secure_zero(zero, sizeof(zero));
    secure_zero(h, sizeof(h));
    return true;
}

inline void wipe_context(GcmContext &context) noexcept {
    secure_zero(&context, sizeof(context));
}

inline void encrypt_stream(GcmContext &context, const uint8_t *input, uint64_t length,
                           uint8_t *output) noexcept {
    uint8_t stream[kBlockBytes];
    uint8_t plain[kBlockBytes];
    while (length != 0) {
        inc32(context.counter);
        encrypt_block(context.keys, context.counter, stream);
        const size_t take = length < kBlockBytes ? (size_t)length : kBlockBytes;
        std::memcpy(plain, input, take);
        for (size_t i = 0; i < take; ++i) output[i] = (uint8_t)(plain[i] ^ stream[i]);
        input += take;
        output += take;
        length -= take;
    }
    secure_zero(stream, sizeof(stream));
    secure_zero(plain, sizeof(plain));
}

inline void finish_tag(GcmContext &context, uint64_t aad_length, uint64_t ciphertext_length,
                       uint8_t tag[kTagBytes]) noexcept {
    ghash_lengths(context.hash, aad_length * 8, ciphertext_length * 8);
    uint8_t encrypted_j0[kBlockBytes];
    encrypt_block(context.keys, context.j0, encrypted_j0);
    uint8_t hash_bytes[kBlockBytes];
    store_be64(hash_bytes, context.hash.yh);
    store_be64(hash_bytes + 8, context.hash.yl);
    for (size_t i = 0; i < kTagBytes; ++i) tag[i] = (uint8_t)(encrypted_j0[i] ^ hash_bytes[i]);
    secure_zero(encrypted_j0, sizeof(encrypted_j0));
    secure_zero(hash_bytes, sizeof(hash_bytes));
}

inline bool pointers_valid(const uint8_t *key, const uint8_t *nonce,
                           const uint8_t *aad, long aad_length,
                           const uint8_t *input, long input_length,
                           const uint8_t *output, bool output_required) noexcept {
    if (!key || !nonce) return false;
    if (aad_length != 0 && !aad) return false;
    if (input_length != 0 && !input) return false;
    if (output_required && !output) return false;
    return true;
}

inline int constant_time_tag_equal(const uint8_t *a, const uint8_t *b) noexcept {
    uint8_t difference = 0;
    for (size_t i = 0; i < kTagBytes; ++i) difference |= (uint8_t)(a[i] ^ b[i]);
    return difference == 0;
}

}  // namespace pipr_aesgcm_detail

extern "C" inline int pipr_aesgcm_encrypt(const uint8_t *key, const uint8_t *nonce,
                                          const uint8_t *aad, long aad_length,
                                          const uint8_t *input, long input_length,
                                          uint8_t *output, long output_capacity) {
    using namespace pipr_aesgcm_detail;
    if (!lengths_valid(aad_length, input_length)) return 0;
    if (output_capacity < (long)kTagBytes || output_capacity - (long)kTagBytes < input_length) return 0;
    if (!pointers_valid(key, nonce, aad, aad_length, input, input_length, output, true)) return 0;

    GcmContext context;
    init_context(context, key, nonce);
    if (aad_length != 0) ghash_update(context.hash, aad, (uint64_t)aad_length);
    if (input_length != 0) {
        encrypt_stream(context, input, (uint64_t)input_length, output);
        ghash_update(context.hash, output, (uint64_t)input_length);
    }
    finish_tag(context, (uint64_t)aad_length, (uint64_t)input_length, output + input_length);
    wipe_context(context);
    return 1;
}

extern "C" inline int pipr_aesgcm_decrypt(const uint8_t *key, const uint8_t *nonce,
                                          const uint8_t *aad, long aad_length,
                                          const uint8_t *input, long input_length,
                                          uint8_t *output, long output_capacity) {
    using namespace pipr_aesgcm_detail;
    if (input_length < (long)kTagBytes || !lengths_valid(aad_length, input_length - (long)kTagBytes)) return 0;
    const long ciphertext_length = input_length - (long)kTagBytes;
    if (output_capacity < ciphertext_length) return 0;
    if (!pointers_valid(key, nonce, aad, aad_length, input, input_length, output, ciphertext_length != 0)) return 0;

    GcmContext context;
    init_context(context, key, nonce);
    if (aad_length != 0) ghash_update(context.hash, aad, (uint64_t)aad_length);
    if (ciphertext_length != 0) ghash_update(context.hash, input, (uint64_t)ciphertext_length);
    uint8_t expected_tag[kTagBytes];
    finish_tag(context, (uint64_t)aad_length, (uint64_t)ciphertext_length, expected_tag);
    const int tag_ok = constant_time_tag_equal(expected_tag, input + ciphertext_length);
    secure_zero(expected_tag, sizeof(expected_tag));
    if (!tag_ok) {
        wipe_context(context);
        return 0;
    }
    if (ciphertext_length != 0) encrypt_stream(context, input, (uint64_t)ciphertext_length, output);
    wipe_context(context);
    return 1;
}
