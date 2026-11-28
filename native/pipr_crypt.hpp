#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "pipr_scrypt.hpp"

extern "C" int pipr_aesgcm_encrypt(const uint8_t *, const uint8_t *, const uint8_t *, long,
                                   const uint8_t *, long, uint8_t *, long);
extern "C" int pipr_aesgcm_decrypt(const uint8_t *, const uint8_t *, const uint8_t *, long,
                                   const uint8_t *, long, uint8_t *, long);

namespace pipr_crypt {

constexpr size_t kHeaderSize = 48;
constexpr uint8_t kVersion = 1;
constexpr uint8_t kKdfScrypt = 1;
constexpr uint8_t kCipherAes256Gcm = 1;
constexpr uint8_t kLogN = 17;
constexpr uint8_t kR = 8;
constexpr uint8_t kP = 1;
constexpr size_t kSaltSize = 16;
constexpr size_t kNonceSize = 12;
constexpr size_t kTagSize = 16;

inline bool is_encrypted_container(const uint8_t *data, size_t size) noexcept {
    return size >= 4 && std::memcmp(data, "PPRX", 4) == 0;
}

inline bool random_bytes(uint8_t *out, size_t size) noexcept {
    int fd = ::open("/dev/random", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    size_t done = 0;
    while (done < size) {
        const ssize_t n = ::read(fd, out + done, size - done);
        if (n <= 0) { ::close(fd); return false; }
        done += (size_t)n;
    }
    ::close(fd);
    return true;
}

inline void append_be64(std::array<uint8_t, kHeaderSize> &header, size_t offset, uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i) header[offset + i] = (uint8_t)(value >> (56 - i * 8));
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

inline bool encrypt_container(const std::vector<uint8_t> &plain, const std::string &password,
                              std::vector<uint8_t> &encrypted, std::string &error) {
    if (password.empty()) {
        error = "encryption requires a nonempty password";
        return false;
    }
    std::array<uint8_t, kHeaderSize> header{};
    std::memcpy(header.data(), "PPRX", 4);
    header[4] = kVersion;
    header[5] = kKdfScrypt;
    header[6] = kCipherAes256Gcm;
    header[7] = 0;
    header[8] = kLogN;
    header[9] = kR;
    header[10] = kP;
    header[11] = 0;
    if (!random_bytes(header.data() + 12, kSaltSize) || !random_bytes(header.data() + 28, kNonceSize)) {
        error = "secure random generation failed";
        return false;
    }
    append_be64(header, 40, (uint64_t)plain.size());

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

inline bool decrypt_container(const std::vector<uint8_t> &encrypted, const std::string &password,
                              std::vector<uint8_t> &plain, std::string &error) {
    if (encrypted.size() < kHeaderSize + kTagSize || !is_encrypted_container(encrypted.data(), encrypted.size())) {
        error = "not an encrypted pipr container";
        return false;
    }
    const uint8_t *header = encrypted.data();
    if (header[4] != kVersion || header[5] != kKdfScrypt || header[6] != kCipherAes256Gcm ||
        header[7] != 0 || header[8] != kLogN || header[9] != kR || header[10] != kP || header[11] != 0) {
        error = "unsupported encrypted pipr container parameters";
        return false;
    }
    const uint64_t plain_size = load_be64(header + 40);
    if (plain_size > SIZE_MAX - kHeaderSize - kTagSize ||
        encrypted.size() - kHeaderSize - kTagSize != plain_size) {
        error = "encrypted pipr container size is inconsistent";
        return false;
    }
    if (password.empty()) {
        error = "encrypted archive requires a password";
        return false;
    }
    uint8_t key[32];
    if (!derive_key(password, header + 12, key, error)) return false;
    plain.resize((size_t)plain_size);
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

}  // namespace pipr_crypt
