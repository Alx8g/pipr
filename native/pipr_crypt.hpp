#pragma once

#include <array>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#else
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/random.h>
#endif
#endif

#include "pipr_scrypt.hpp"

#if defined(PIPR_USE_PORTABLE_CRYPTO) || !defined(__APPLE__)
#include "pipr_aesgcm.hpp"
#else
extern "C" int pipr_aesgcm_encrypt(const uint8_t *, const uint8_t *, const uint8_t *, long,
                                   const uint8_t *, long, uint8_t *, long);
extern "C" int pipr_aesgcm_decrypt(const uint8_t *, const uint8_t *, const uint8_t *, long,
                                   const uint8_t *, long, uint8_t *, long);
#endif

namespace pipr_crypt {

constexpr size_t kHeaderSize = 48;
constexpr uint8_t kVersion1 = 1;
constexpr uint8_t kVersion2 = 2;
constexpr uint8_t kVersion = kVersion2;
constexpr uint8_t kKdfScrypt = 1;
constexpr uint8_t kCipherAes256Gcm = 1;
constexpr uint8_t kLogN = 17;
constexpr uint8_t kR = 8;
constexpr uint8_t kP = 1;
constexpr size_t kSaltSize = 16;
constexpr size_t kNonceSize = 12;
constexpr size_t kTagSize = 16;
constexpr uint8_t kChunkSizeLog2 = 21;
constexpr size_t kChunkSize = size_t(1) << kChunkSizeLog2;
constexpr size_t kChunkAadSize = 80;

inline bool is_encrypted_container(const uint8_t *data, size_t size) noexcept {
    return size >= 4 && std::memcmp(data, "PPRX", 4) == 0;
}

inline bool random_bytes(uint8_t *out, size_t size) noexcept {
#if defined(_WIN32)
    size_t done = 0;
    while (done < size) {
        const size_t remaining = size - done;
        const ULONG chunk = (ULONG)(remaining > (size_t)ULONG_MAX ? (size_t)ULONG_MAX : remaining);
        if (::BCryptGenRandom(nullptr, out + done, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) return false;
        done += chunk;
    }
    return true;
#else
    size_t done = 0;
#if defined(__linux__)
    while (done < size) {
        const ssize_t n = ::getrandom(out + done, size - done, 0);
        if (n > 0) {
            done += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    if (done == size) return true;
#endif
#if defined(__APPLE__)
    const char *random_path = "/dev/random";
#else
    const char *random_path = "/dev/urandom";
#endif
    int fd = ::open(random_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    while (done < size) {
        const ssize_t n = ::read(fd, out + done, size - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { ::close(fd); return false; }
        done += (size_t)n;
    }
    ::close(fd);
    return true;
#endif
}

inline void store_be64(uint8_t *p, uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)(value >> (56 - i * 8));
}

inline void append_be64(std::array<uint8_t, kHeaderSize> &header, size_t offset, uint64_t value) noexcept {
    store_be64(header.data() + offset, value);
}

inline void append_be64_aad(std::array<uint8_t, kChunkAadSize> &aad, size_t offset, uint64_t value) noexcept {
    store_be64(aad.data() + offset, value);
}

inline void store_be32(uint8_t *p, uint32_t value) noexcept {
    for (int i = 0; i < 4; ++i) p[i] = (uint8_t)(value >> (24 - i * 8));
}

inline uint64_t load_be64(const uint8_t *p) noexcept {
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value = (value << 8) | p[i];
    return value;
}

inline bool derive_key(const std::string &password, const uint8_t *salt, uint8_t key[32], std::string &error) {
    if (!pipr_scrypt::derive((const uint8_t *)password.data(), password.size(), salt, kSaltSize,
                             1ull << kLogN, kR, kP, key, 32)) {
        error = "password key derivation failed";
        return false;
    }
    return true;
}

inline uint64_t chunk_count_for_plain_size(uint64_t plain_size) noexcept {
    return plain_size == 0 ? 1 : ((plain_size - 1) / (uint64_t)kChunkSize) + 1;
}

inline bool container_size_v2(uint64_t plain_size, uint64_t &container_size) noexcept {
    const uint64_t chunks = chunk_count_for_plain_size(plain_size);
    if (chunks > (UINT64_MAX - (uint64_t)kHeaderSize - plain_size) / (uint64_t)kTagSize) return false;
    container_size = (uint64_t)kHeaderSize + plain_size + chunks * (uint64_t)kTagSize;
    return true;
}

inline uint64_t chunk_plain_size(uint64_t plain_size, uint64_t chunk_index) noexcept {
    if (plain_size == 0) return 0;
    const uint64_t offset = chunk_index * (uint64_t)kChunkSize;
    const uint64_t remaining = plain_size - offset;
    return remaining < (uint64_t)kChunkSize ? remaining : (uint64_t)kChunkSize;
}

inline void make_chunk_nonce(const uint8_t base_nonce[kNonceSize], uint64_t chunk_index,
                             uint8_t out_nonce[kNonceSize]) noexcept {
    std::memcpy(out_nonce, base_nonce, kNonceSize);
    const uint64_t mixed = load_be64(base_nonce + 4) ^ chunk_index;
    store_be64(out_nonce + 4, mixed);
}

inline std::array<uint8_t, kChunkAadSize> make_chunk_aad(const uint8_t *header,
                                                          uint64_t chunk_index,
                                                          uint64_t chunk_plain_length,
                                                          bool final_chunk) noexcept {
    std::array<uint8_t, kChunkAadSize> aad{};
    std::memcpy(aad.data(), header, kHeaderSize);
    static constexpr uint8_t domain[8] = {'P', 'P', 'R', 'X', '2', 'C', 'H', 'K'};
    std::memcpy(aad.data() + kHeaderSize, domain, sizeof(domain));
    append_be64_aad(aad, 56, chunk_index);
    append_be64_aad(aad, 64, chunk_plain_length);
    store_be32(aad.data() + 72, final_chunk ? 1u : 0u);
    return aad;
}

inline bool make_header(uint8_t version, uint64_t plain_size,
                        std::array<uint8_t, kHeaderSize> &header, std::string &error) {
    header.fill(0);
    std::memcpy(header.data(), "PPRX", 4);
    header[4] = version;
    header[5] = kKdfScrypt;
    header[6] = kCipherAes256Gcm;
    header[7] = version == kVersion2 ? kChunkSizeLog2 : 0;
    header[8] = kLogN;
    header[9] = kR;
    header[10] = kP;
    if (!random_bytes(header.data() + 12, kSaltSize) || !random_bytes(header.data() + 28, kNonceSize)) {
        error = "secure random generation failed";
        return false;
    }
    append_be64(header, 40, plain_size);
    return true;
}

inline bool encrypt_container_v1_legacy(const std::vector<uint8_t> &plain, const std::string &password,
                                        std::vector<uint8_t> &encrypted, std::string &error) {
    if (password.empty()) {
        error = "encryption requires a nonempty password";
        return false;
    }
    if (plain.size() > (size_t)LONG_MAX) {
        error = "encrypted input exceeds the AES-GCM interface size limit";
        return false;
    }
    std::array<uint8_t, kHeaderSize> header{};
    if (!make_header(kVersion1, (uint64_t)plain.size(), header, error)) return false;

    uint8_t key[32];
    if (!derive_key(password, header.data() + 12, key, error)) return false;
    encrypted.assign(kHeaderSize, 0);
    encrypted.resize(kHeaderSize + plain.size() + kTagSize);
    std::memcpy(encrypted.data(), header.data(), header.size());
    const int ok = pipr_aesgcm_encrypt(key, header.data() + 28, header.data(), (long)header.size(),
                                       plain.empty() ? (const uint8_t *)"" : plain.data(), (long)plain.size(),
                                       encrypted.data() + kHeaderSize, (long)(plain.size() + kTagSize));
    pipr_scrypt::secure_zero(key, sizeof(key));
    if (!ok) {
        encrypted.clear();
        error = "AES-GCM encryption failed";
        return false;
    }
    return true;
}

inline bool encrypt_container_v2(const std::vector<uint8_t> &plain, const std::string &password,
                                 std::vector<uint8_t> &encrypted, std::string &error) {
    if (password.empty()) {
        error = "encryption requires a nonempty password";
        return false;
    }
    uint64_t total_size = 0;
    if (!container_size_v2((uint64_t)plain.size(), total_size) || total_size > (uint64_t)SIZE_MAX) {
        error = "encrypted input is too large";
        return false;
    }
    std::array<uint8_t, kHeaderSize> header{};
    if (!make_header(kVersion2, (uint64_t)plain.size(), header, error)) return false;

    uint8_t key[32];
    if (!derive_key(password, header.data() + 12, key, error)) return false;
    encrypted.resize((size_t)total_size);
    std::memcpy(encrypted.data(), header.data(), header.size());

    const uint64_t chunks = chunk_count_for_plain_size((uint64_t)plain.size());
    size_t plain_offset = 0;
    size_t output_offset = kHeaderSize;
    bool ok = true;
    for (uint64_t index = 0; index < chunks; ++index) {
        const uint64_t length64 = chunk_plain_size((uint64_t)plain.size(), index);
        const size_t length = (size_t)length64;
        uint8_t nonce[kNonceSize];
        make_chunk_nonce(header.data() + 28, index, nonce);
        const auto aad = make_chunk_aad(header.data(), index, length64, index + 1 == chunks);
        const uint8_t *input = length == 0 ? (const uint8_t *)"" : plain.data() + plain_offset;
        ok = pipr_aesgcm_encrypt(key, nonce, aad.data(), (long)aad.size(),
                                 input, (long)length,
                                 encrypted.data() + output_offset, (long)(length + kTagSize)) != 0;
        pipr_scrypt::secure_zero(nonce, sizeof(nonce));
        if (!ok) break;
        plain_offset += length;
        output_offset += length + kTagSize;
    }
    pipr_scrypt::secure_zero(key, sizeof(key));
    if (!ok || plain_offset != plain.size() || output_offset != encrypted.size()) {
        encrypted.clear();
        error = "AES-GCM encryption failed";
        return false;
    }
    return true;
}

inline bool encrypt_container(const std::vector<uint8_t> &plain, const std::string &password,
                              std::vector<uint8_t> &encrypted, std::string &error) {
    return encrypt_container_v2(plain, password, encrypted, error);
}

struct ContainerInfo {
    uint8_t version = 0;
    uint64_t plain_size = 0;
    uint64_t chunk_count = 1;
    uint64_t expected_size = 0;
};

inline bool parse_container(const uint8_t *data, size_t size, ContainerInfo &info, std::string &error) {
    if (size < kHeaderSize + kTagSize || !is_encrypted_container(data, size)) {
        error = "not an encrypted pipr container";
        return false;
    }
    const uint8_t *header = data;
    const uint8_t version = header[4];
    if (version != kVersion1 && version != kVersion2) {
        error = "unsupported encrypted pipr container parameters";
        return false;
    }
    if (header[5] != kKdfScrypt || header[6] != kCipherAes256Gcm ||
        header[8] != kLogN || header[9] != kR || header[10] != kP || header[11] != 0) {
        error = "unsupported encrypted pipr container parameters";
        return false;
    }
    if (version == kVersion1) {
        if (header[7] != 0) {
            error = "unsupported encrypted pipr container parameters";
            return false;
        }
        info.plain_size = load_be64(header + 40);
        if (info.plain_size > UINT64_MAX - (uint64_t)kHeaderSize - (uint64_t)kTagSize) {
            error = "encrypted pipr container size is inconsistent";
            return false;
        }
        info.expected_size = (uint64_t)kHeaderSize + info.plain_size + (uint64_t)kTagSize;
    } else {
        if (header[7] != kChunkSizeLog2) {
            error = "unsupported encrypted pipr container parameters";
            return false;
        }
        info.plain_size = load_be64(header + 40);
        if (!container_size_v2(info.plain_size, info.expected_size)) {
            error = "encrypted pipr container size is inconsistent";
            return false;
        }
        info.chunk_count = chunk_count_for_plain_size(info.plain_size);
    }
    if (info.expected_size != (uint64_t)size) {
        error = "encrypted pipr container size is inconsistent";
        return false;
    }
    if (info.plain_size > (uint64_t)SIZE_MAX) {
        error = "encrypted pipr container does not fit in memory";
        return false;
    }
    info.version = version;
    return true;
}

inline bool decrypt_container_v1(const std::vector<uint8_t> &encrypted, const std::string &password,
                                 const ContainerInfo &info, std::vector<uint8_t> &plain,
                                 std::string &error) {
    if (encrypted.size() - kHeaderSize > (size_t)LONG_MAX || info.plain_size > (uint64_t)LONG_MAX) {
        error = "encrypted input exceeds the AES-GCM interface size limit";
        return false;
    }
    const uint8_t *header = encrypted.data();
    uint8_t key[32];
    if (!derive_key(password, header + 12, key, error)) return false;
    plain.resize((size_t)info.plain_size);
    const int ok = pipr_aesgcm_decrypt(key, header + 28, header, (long)kHeaderSize,
                                       encrypted.data() + kHeaderSize,
                                       (long)(encrypted.size() - kHeaderSize),
                                       plain.empty() ? (uint8_t *)nullptr : plain.data(), (long)plain.size());
    pipr_scrypt::secure_zero(key, sizeof(key));
    if (!ok) {
        pipr_scrypt::secure_zero(plain.data(), plain.size());
        plain.clear();
        error = "wrong password or encrypted archive is corrupt";
        return false;
    }
    return true;
}

inline bool decrypt_container_v2(const std::vector<uint8_t> &encrypted, const std::string &password,
                                 const ContainerInfo &info, std::vector<uint8_t> &plain,
                                 std::string &error) {
    const uint8_t *header = encrypted.data();
    uint8_t key[32];
    if (!derive_key(password, header + 12, key, error)) return false;
    plain.resize((size_t)info.plain_size);

    size_t plain_offset = 0;
    size_t input_offset = kHeaderSize;
    bool ok = true;
    for (uint64_t index = 0; index < info.chunk_count; ++index) {
        const uint64_t length64 = chunk_plain_size(info.plain_size, index);
        const size_t length = (size_t)length64;
        uint8_t nonce[kNonceSize];
        make_chunk_nonce(header + 28, index, nonce);
        const auto aad = make_chunk_aad(header, index, length64, index + 1 == info.chunk_count);
        ok = pipr_aesgcm_decrypt(key, nonce, aad.data(), (long)aad.size(),
                                 encrypted.data() + input_offset, (long)(length + kTagSize),
                                 length == 0 ? (uint8_t *)nullptr : plain.data() + plain_offset,
                                 (long)length) != 0;
        pipr_scrypt::secure_zero(nonce, sizeof(nonce));
        if (!ok) break;
        plain_offset += length;
        input_offset += length + kTagSize;
    }
    pipr_scrypt::secure_zero(key, sizeof(key));
    if (!ok || plain_offset != plain.size() || input_offset != encrypted.size()) {
        if (!plain.empty()) pipr_scrypt::secure_zero(plain.data(), plain.size());
        plain.clear();
        error = "wrong password or encrypted archive is corrupt";
        return false;
    }
    return true;
}

inline bool decrypt_container(const std::vector<uint8_t> &encrypted, const std::string &password,
                              std::vector<uint8_t> &plain, std::string &error) {
    ContainerInfo info;
    if (!parse_container(encrypted.data(), encrypted.size(), info, error)) return false;
    if (password.empty()) {
        error = "encrypted archive requires a password";
        return false;
    }
    if (info.version == kVersion1) return decrypt_container_v1(encrypted, password, info, plain, error);
    return decrypt_container_v2(encrypted, password, info, plain, error);
}

}  // namespace pipr_crypt
