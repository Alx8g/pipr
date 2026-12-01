// pipr_solid.hpp -- zero-dependency solid multi-file archive packing.
//
// The solid payload is a deterministic binary serialization of a compact
// manifest followed by concatenated file data.  Files are ordered by
// (lowercase extension, reversed lowercase basename, size) so similar files
// share compressor context across file boundaries.  The extraction side is
// deliberately strict: it validates every relative path, verifies all file
// CRCs before writing anything, refuses symlinks and existing files, restores
// permission bits, and restores nanosecond mtimes where the platform supports
// them.
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_acle.h>
#include <arm_neon.h>
#endif

#include "pipr_filters.hpp"
#include "pipr_portability.hpp"

namespace pipr_solid {

namespace fs = std::filesystem;

inline bool looks_already_compressed(const std::vector<uint8_t> &data) noexcept {
    const size_t n = data.size();
    const uint8_t *d = data.data();
    if (n >= 3 && d[0] == 0xff && d[1] == 0xd8 && d[2] == 0xff) return true;
    if (n >= 8 && d[0] == 0x89 && d[1] == 'P' && d[2] == 'N' && d[3] == 'G' &&
        d[4] == 0x0d && d[5] == 0x0a && d[6] == 0x1a && d[7] == 0x0a) return true;
    if (n >= 6 && d[0] == 'G' && d[1] == 'I' && d[2] == 'F' && d[3] == '8' &&
        (d[4] == '7' || d[4] == '9') && d[5] == 'a') return true;
    if (n >= 4 && d[0] == 'P' && d[1] == 'K' &&
        ((d[2] == 3 && d[3] == 4) || (d[2] == 5 && d[3] == 6) || (d[2] == 7 && d[3] == 8))) return true;
    if (n >= 2 && d[0] == 0x1f && d[1] == 0x8b) return true;
    if (n >= 4 && d[0] == 0x28 && d[1] == 0xb5 && d[2] == 0x2f && d[3] == 0xfd) return true;
    if (n >= 6 && d[0] == 0xfd && d[1] == '7' && d[2] == 'z' && d[3] == 'X' && d[4] == 'Z' && d[5] == 0x00) return true;
    if (n >= 3 && d[0] == 'B' && d[1] == 'Z' && d[2] == 'h') return true;
    if (n >= 6 && d[0] == '7' && d[1] == 'z' && d[2] == 0xbc && d[3] == 0xaf && d[4] == 0x27 && d[5] == 0x1c) return true;
    if (n >= 7 && d[0] == 'R' && d[1] == 'a' && d[2] == 'r' && d[3] == '!' && d[4] == 0x1a && d[5] == 0x07) return true;
    if (n >= 12 && d[4] == 'f' && d[5] == 't' && d[6] == 'y' && d[7] == 'p') return true;
    if (n >= 4 && d[0] == 0x1a && d[1] == 0x45 && d[2] == 0xdf && d[3] == 0xa3) return true;
    if (n >= 12 && ((d[0] == 0xff && d[1] == 0x0a) ||
                    (d[0] == 0x00 && d[1] == 0x00 && d[2] == 0x00 && d[3] == 0x0c &&
                     d[4] == 'J' && d[5] == 'X' && d[6] == 'L' && d[7] == ' '))) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Streaming CRC-32 (IEEE 802.3, reflected polynomial)
// ---------------------------------------------------------------------------
static constexpr std::array<std::array<uint32_t, 256>, 4> make_crc32_tables() noexcept {
    std::array<std::array<uint32_t, 256>, 4> tables{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        }
        tables[0][i] = c;
    }
    for (size_t n = 0; n < 256; ++n) {
        for (size_t t = 1; t < 4; ++t) {
            tables[t][n] = (tables[t - 1][n] >> 8) ^ tables[0][tables[t - 1][n] & 0xffu];
        }
    }
    return tables;
}

class Crc32 {
private:
    static constexpr std::array<std::array<uint32_t, 256>, 4> kTables = make_crc32_tables();
    static constexpr std::array<uint32_t, 256> kTable = kTables[0];

public:
    Crc32() = default;

    void update(const uint8_t *data, size_t len) noexcept {
        uint32_t c = crc_;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32) && \
    defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        while (len >= 8) {
            uint64_t v;
            std::memcpy(&v, data, sizeof(v));
            c = __crc32d(c, v);
            data += 8;
            len -= 8;
        }
        if (len >= 4) {
            uint32_t v;
            std::memcpy(&v, data, sizeof(v));
            c = __crc32w(c, v);
            data += 4;
            len -= 4;
        }
        if (len >= 2) {
            uint16_t v;
            std::memcpy(&v, data, sizeof(v));
            c = __crc32h(c, v);
            data += 2;
            len -= 2;
        }
        if (len != 0) c = __crc32b(c, *data);
#else
        while (len >= 4) {
            const uint32_t v = (uint32_t)data[0] | ((uint32_t)data[1] << 8) |
                               ((uint32_t)data[2] << 16) | ((uint32_t)data[3] << 24);
            c ^= v;
            c = kTables[3][c & 0xffu] ^ kTables[2][(c >> 8) & 0xffu] ^
                kTables[1][(c >> 16) & 0xffu] ^ kTables[0][c >> 24];
            data += 4;
            len -= 4;
        }
        for (size_t i = 0; i < len; ++i) {
            c = kTable[(c ^ data[i]) & 0xffu] ^ (c >> 8);
        }
#endif
        crc_ = c;
    }

    uint32_t value() const noexcept { return crc_ ^ 0xffffffffu; }

    static uint32_t compute(const uint8_t *data, size_t len) noexcept {
        Crc32 c;
        c.update(data, len);
        return c.value();
    }

private:
    uint32_t crc_ = 0xffffffffu;
};

// ---------------------------------------------------------------------------
// Streaming SHA-256
// ---------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() = default;

    void update(const uint8_t *data, size_t len) noexcept {
        total_len_ += len;
        while (len > 0) {
            const size_t take = std::min(len, size_t(64) - buffered_);
            std::memcpy(buffer_.data() + buffered_, data, take);
            buffered_ += take;
            data += take;
            len -= take;
            if (buffered_ == 64) {
                compress(buffer_.data());
                buffered_ = 0;
            }
        }
    }

    std::array<uint8_t, 32> final() noexcept {
        const uint64_t bit_len = (uint64_t)total_len_ * 8u;
        uint8_t one = 0x80;
        update(&one, 1);
        uint8_t zero = 0;
        while (buffered_ != 56) update(&zero, 1);
        uint8_t lenbuf[8];
        for (int i = 0; i < 8; ++i) lenbuf[i] = (uint8_t)(bit_len >> (56 - i * 8));
        update(lenbuf, 8);

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = (uint8_t)(h_[i] >> 24);
            out[i * 4 + 1] = (uint8_t)(h_[i] >> 16);
            out[i * 4 + 2] = (uint8_t)(h_[i] >> 8);
            out[i * 4 + 3] = (uint8_t)h_[i];
        }
        return out;
    }

    static std::array<uint8_t, 32> compute(const uint8_t *data, size_t len) noexcept {
        Sha256 s;
        s.update(data, len);
        return s.final();
    }

private:
    static inline uint32_t rotr(uint32_t x, unsigned n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t *block) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO) && defined(__ARM_FEATURE_SHA2)
        uint32x4_t s0 = vld1q_u32(h_.data());
        uint32x4_t s1 = vld1q_u32(h_.data() + 4);
        const uint32x4_t save0 = s0;
        const uint32x4_t save1 = s1;
        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 0)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 16)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 32)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 48)));
#define PIPR_SHA256_QUAD(msg, a, b, c, round) do { \
            const uint32x4_t t0 = vaddq_u32(msg, vld1q_u32(k + (round))); \
            const uint32x4_t t2 = s0; \
            msg = vsha256su0q_u32(msg, a); \
            s0 = vsha256hq_u32(s0, s1, t0); \
            s1 = vsha256h2q_u32(s1, t2, t0); \
            msg = vsha256su1q_u32(msg, b, c); \
        } while (0)
        PIPR_SHA256_QUAD(m0, m1, m2, m3, 0);
        PIPR_SHA256_QUAD(m1, m2, m3, m0, 4);
        PIPR_SHA256_QUAD(m2, m3, m0, m1, 8);
        PIPR_SHA256_QUAD(m3, m0, m1, m2, 12);
        PIPR_SHA256_QUAD(m0, m1, m2, m3, 16);
        PIPR_SHA256_QUAD(m1, m2, m3, m0, 20);
        PIPR_SHA256_QUAD(m2, m3, m0, m1, 24);
        PIPR_SHA256_QUAD(m3, m0, m1, m2, 28);
        PIPR_SHA256_QUAD(m0, m1, m2, m3, 32);
        PIPR_SHA256_QUAD(m1, m2, m3, m0, 36);
        PIPR_SHA256_QUAD(m2, m3, m0, m1, 40);
        PIPR_SHA256_QUAD(m3, m0, m1, m2, 44);
#undef PIPR_SHA256_QUAD
        for (int round = 48; round < 64; round += 4) {
            const uint32x4_t msg = (round == 48) ? m0 : (round == 52) ? m1 : (round == 56) ? m2 : m3;
            const uint32x4_t t0 = vaddq_u32(msg, vld1q_u32(k + round));
            const uint32x4_t t2 = s0;
            s0 = vsha256hq_u32(s0, s1, t0);
            s1 = vsha256h2q_u32(s1, t2, t0);
        }
        vst1q_u32(h_.data(), vaddq_u32(s0, save0));
        vst1q_u32(h_.data() + 4, vaddq_u32(s1, save1));
#else
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)block[i * 4] << 24) |
                   ((uint32_t)block[i * 4 + 1] << 16) |
                   ((uint32_t)block[i * 4 + 2] << 8) |
                   (uint32_t)block[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
#endif
    }

    std::array<uint32_t, 8> h_ = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    std::array<uint8_t, 64> buffer_{};
    size_t buffered_ = 0;
    size_t total_len_ = 0;
};

inline std::string sha256_hex(const std::array<uint8_t, 32> &digest) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : digest) {
        out.push_back(hex[b >> 4]);
        out.push_back(hex[b & 15]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Manifest model and binary serialization
// ---------------------------------------------------------------------------
enum class EntryType : uint8_t { File = 1, Directory = 2 };

// v2 entry-type flag: this file entry carries no payload bytes and instead
// refers to an earlier non-dedup file entry with byte-identical contents.
static constexpr uint8_t ENTRY_FLAG_DEDUP = 0x04u;

struct Entry {
    EntryType type = EntryType::File;
    std::string path;
    uint32_t mode = 0;       // permission bits only (0777 mask)
    int64_t mtime_sec = 0;
    uint32_t mtime_nsec = 0;
    uint64_t size = 0;        // original file size
    uint32_t crc32 = 0;       // CRC-32 of original file bytes
    uint64_t data_offset = 0; // relative to concatenated lane-data area
    uint64_t stored_size = 0; // bytes in the solid stream (size when unfiltered)
    uint8_t lane = 0;         // 0 compressible lane, 1 store/bypass lane
    std::vector<uint8_t> filter_meta;
    bool dedup = false;       // v2 only: payload is exactly dup_of's payload
    uint64_t dup_of = 0;      // manifest index of canonical non-dedup file
    std::array<uint8_t, 32> dedup_sha256{}; // original bytes' SHA-256
};

struct Manifest {
    std::vector<Entry> entries;
    uint64_t data_size = 0;
    size_t file_count = 0;
    size_t directory_count = 0;
    uint8_t version = 1;
    size_t filtered_files = 0;
    size_t dedup_files = 0;
    uint64_t compressible_size = 0;
    uint64_t bypass_size = 0;
};

// Exact cumulative byte progress.  During packing the counts are original
// input file bytes read; during extraction they are file bytes written.  A
// total of UINT64_MAX means the total could not be represented honestly.
using ProgressCallback = std::function<void(uint64_t doneBytes, uint64_t totalBytes)>;

struct PackOptions {
    bool per_file_filters = false;
    ProgressCallback progress;
};

struct PackResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> stream;
    Manifest manifest;
};

struct ParseResult {
    bool ok = false;
    std::string error;
    Manifest manifest;
    size_t data_offset = 0;
};

struct ExtractResult {
    bool ok = false;
    std::string error;
    size_t files_written = 0;
    size_t directories_written = 0;
    uint64_t bytes_written = 0;
};

inline void append_u32(std::vector<uint8_t> &out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t)(v >> (i * 8)));
}

inline void append_u64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t)(v >> (i * 8)));
}

inline void append_uvar(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back((uint8_t)(v | 0x80u));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

inline uint64_t zigzag_encode(int64_t v) noexcept {
    return ((uint64_t)v << 1) ^ (uint64_t)(v >> 63);
}

inline int64_t zigzag_decode(uint64_t v) noexcept {
    return (int64_t)(v >> 1) ^ -(int64_t)(v & 1u);
}

inline bool read_uvar(const uint8_t *&p, const uint8_t *end, uint64_t &v) noexcept {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 10; ++i) {
        if (p >= end) return false;
        const uint8_t b = *p++;
        if (i == 9 && b > 1) return false;
        v |= (uint64_t)(b & 0x7f) << shift;
        if (!(b & 0x80)) return true;
        shift += 7;
    }
    return false;
}

inline uint32_t load_u32(const uint8_t *p) noexcept {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)p[i] << (i * 8);
    return v;
}

inline std::string lower_ascii(std::string s) {
    for (char &c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

inline std::string basename_of(const std::string &path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

inline std::string extension_of(const std::string &path) {
    const std::string base = basename_of(path);
    const size_t dot = base.find_last_of('.');
    if (dot == std::string::npos || dot == 0) return {};
    return lower_ascii(base.substr(dot + 1));
}

inline std::string reverse_lower_basename(const std::string &path) {
    std::string base = lower_ascii(basename_of(path));
    std::reverse(base.begin(), base.end());
    return base;
}

inline bool valid_utf8(const std::string &s) {
    const auto *p = (const uint8_t *)s.data();
    for (size_t i = 0; i < s.size();) {
        const uint8_t c = p[i];
        if (c < 0x80) { ++i; continue; }
        const auto cont = [&](size_t n) {
            if (i + n > s.size()) return false;
            for (size_t j = 1; j < n; ++j) if ((p[i + j] & 0xc0) != 0x80) return false;
            return true;
        };
        if (c >= 0xc2 && c <= 0xdf && cont(2)) { i += 2; continue; }
        if (c >= 0xe0 && c <= 0xef && cont(3) &&
            !(c == 0xe0 && p[i + 1] < 0xa0) && !(c == 0xed && p[i + 1] >= 0xa0)) { i += 3; continue; }
        if (c >= 0xf0 && c <= 0xf4 && cont(4) &&
            !(c == 0xf0 && p[i + 1] < 0x90) && !(c == 0xf4 && p[i + 1] >= 0x90)) { i += 4; continue; }
        return false;
    }
    return true;
}

inline bool ascii_alpha(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

inline bool drive_letterish_component(const std::string &component) noexcept {
    return component.size() >= 2 && ascii_alpha(component[0]) && component[1] == ':';
}

inline bool windows_trailing_component(const std::string &component) noexcept {
    return !component.empty() && (component.back() == '.' || component.back() == ' ');
}

inline bool windows_invalid_filename_byte(unsigned char c) noexcept {
    return c == '<' || c == '>' || c == ':' || c == '"' || c == '|' || c == '?' || c == '*';
}

inline std::string upper_ascii(std::string s) {
    for (char &c : s) {
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    }
    return s;
}

inline bool windows_reserved_component(const std::string &component) noexcept {
    const size_t dot = component.find('.');
    const std::string base = upper_ascii(component.substr(0, dot));
    if (base == "CON" || base == "PRN" || base == "AUX" || base == "NUL") return true;
    if (base.size() == 4 && (base.compare(0, 3, "COM") == 0 || base.compare(0, 3, "LPT") == 0) &&
        base[3] >= '1' && base[3] <= '9') return true;
    if ((base.compare(0, 3, "COM") == 0 || base.compare(0, 3, "LPT") == 0) && base.size() == 5) {
        const std::string suffix = component.substr(3, dot == std::string::npos ? std::string::npos : dot - 3);
        if (suffix == "\xc2\xb9" || suffix == "\xc2\xb2" || suffix == "\xc2\xb3") return true;
    }
    return false;
}

inline bool validate_relative_path(const std::string &path, std::string &error) {
    if (path.empty()) {
        error = "empty archive path";
        return false;
    }
    if (path.size() > 4096) {
        error = "archive path exceeds 4096 bytes";
        return false;
    }
    if (!valid_utf8(path)) {
        error = "archive path is not valid UTF-8";
        return false;
    }
    if (path.front() == '/') {
        error = "absolute archive path rejected: " + path;
        return false;
    }

    size_t pos = 0;
    while (pos <= path.size()) {
        const size_t slash = path.find('/', pos);
        const size_t end = slash == std::string::npos ? path.size() : slash;
        const std::string comp = path.substr(pos, end - pos);
        if (comp.empty()) {
            error = "empty path component rejected: " + path;
            return false;
        }
        if (comp == "." || comp == "..") {
            error = "path traversal component rejected: " + path;
            return false;
        }
        if (drive_letterish_component(comp)) {
            error = "drive-style archive path component rejected: " + path;
            return false;
        }
        if (windows_trailing_component(comp)) {
            error = "trailing dot or space in archive path component rejected: " + path;
            return false;
        }
        if (windows_reserved_component(comp)) {
            error = "Windows reserved device name in archive path rejected: " + path;
            return false;
        }
        for (const unsigned char c : comp) {
            if (c == 0 || c < 0x20 || c == 0x7f || c == '\\' || windows_invalid_filename_byte(c)) {
                error = "unsafe byte in archive path rejected: " + path;
                return false;
            }
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return true;
}

inline bool validate_dedup_reference(const std::vector<Entry> &entries, uint64_t entry_index,
                                     const Entry &e, std::string &error) {
    if (!e.dedup) {
        error = "internal non-dedup validation request";
        return false;
    }
    if (e.type != EntryType::File) {
        error = "dedup flag on non-file entry: " + e.path;
        return false;
    }
    if (e.size < 64) {
        error = "dedup entry below 64-byte minimum: " + e.path;
        return false;
    }
    if (e.dup_of >= entry_index || e.dup_of >= entries.size()) {
        error = "dedup reference is not a prior manifest entry: " + e.path;
        return false;
    }
    const Entry &target = entries[(size_t)e.dup_of];
    if (target.type != EntryType::File || target.dedup) {
        error = "dedup reference target is not a canonical file: " + e.path;
        return false;
    }
    if (target.size != e.size || target.crc32 != e.crc32) {
        error = "dedup reference size/CRC mismatch: " + e.path;
        return false;
    }
    return true;
}

inline bool serialize_manifest(const Manifest &m, std::vector<uint8_t> &out) {
    const uint8_t version = m.version == 2 ? 2 : 1;
    out.insert(out.end(), {'P', 'S', 'L', 'D'});
    out.push_back(version); // manifest format version
    out.push_back(0); // flags
    out.push_back(0); // reserved
    out.push_back(0); // reserved
    append_uvar(out, m.entries.size());
    append_uvar(out, m.data_size);
    for (size_t entry_index = 0; entry_index < m.entries.size(); ++entry_index) {
        const Entry &e = m.entries[entry_index];
        if (e.path.empty() || e.path.size() > 4096) return false;
        uint8_t type_byte = (uint8_t)e.type;
        if (e.dedup) {
            std::string dedup_error;
            if (version != 2 || e.type != EntryType::File || e.lane != 0 ||
                !e.filter_meta.empty() || e.stored_size != 0 ||
                !validate_dedup_reference(m.entries, entry_index, e, dedup_error)) {
                return false;
            }
            type_byte |= ENTRY_FLAG_DEDUP;
        }
        if (version == 2 && e.type == EntryType::File) {
            if (!e.filter_meta.empty()) type_byte |= 0x40u;
            if (e.lane == 1) type_byte |= 0x80u;
            else if (e.lane != 0) return false;
        }
        out.push_back(type_byte);
        append_uvar(out, e.path.size());
        append_uvar(out, e.mode);
        append_uvar(out, zigzag_encode(e.mtime_sec));
        append_uvar(out, e.mtime_nsec);
        append_uvar(out, e.size);
        append_u32(out, e.crc32);
        out.insert(out.end(), e.path.begin(), e.path.end());
        if (e.dedup) {
            append_uvar(out, e.dup_of);
            out.insert(out.end(), e.dedup_sha256.begin(), e.dedup_sha256.end());
        }
        if (version == 2 && e.type == EntryType::File && !e.filter_meta.empty()) {
            const uint64_t stored = e.stored_size ? e.stored_size : e.size;
            if (stored > (uint64_t)INT64_MAX || e.size > (uint64_t)INT64_MAX) return false;
            append_uvar(out, zigzag_encode((int64_t)stored - (int64_t)e.size));
            append_uvar(out, e.filter_meta.size());
            out.insert(out.end(), e.filter_meta.begin(), e.filter_meta.end());
        }
    }
    return true;
}

inline ParseResult parse_manifest(const uint8_t *data, size_t size) {
    ParseResult r;
    if (!data && size) {
        r.error = "null solid archive buffer";
        return r;
    }
    if (size < 8 || data[0] != 'P' || data[1] != 'S' || data[2] != 'L' || data[3] != 'D') {
        r.error = "invalid solid archive magic";
        return r;
    }
    const uint8_t version = data[4];
    if (version != 1 && version != 2) {
        r.error = "unsupported solid archive version";
        return r;
    }
    if (data[5] != 0 || data[6] != 0 || data[7] != 0) {
        r.error = "unsupported solid archive flags";
        return r;
    }
    r.manifest.version = version;

    const uint8_t *p = data + 8;
    const uint8_t *end = data + size;
    uint64_t count = 0;
    if (!read_uvar(p, end, count) || count > 1000000 || count > size / 8) {
        r.error = "corrupt solid entry count";
        return r;
    }
    if (!read_uvar(p, end, r.manifest.data_size)) {
        r.error = "corrupt solid data size";
        return r;
    }
    uint64_t lane_cursor[2] = {0, 0};
    uint64_t total_output_size = 0;
    for (uint64_t i = 0; i < count; ++i) {
        if (p >= end) {
            r.error = "truncated solid manifest";
            return r;
        }
        const uint8_t type_byte = *p++;
        const uint8_t base_type = type_byte & 0x03u;
        const uint8_t entry_flags = type_byte & 0x3cu;
        const bool has_dedup = (entry_flags & ENTRY_FLAG_DEDUP) != 0;
        const bool has_filter = (type_byte & 0x40u) != 0;
        const uint8_t lane = (type_byte & 0x80u) ? 1 : 0;
        if ((entry_flags & (uint8_t)~ENTRY_FLAG_DEDUP) != 0 ||
            (base_type != (uint8_t)EntryType::File && base_type != (uint8_t)EntryType::Directory)) {
            r.error = "invalid solid entry type";
            return r;
        }
        if (version == 1 && (type_byte & 0xfcu) != 0) {
            r.error = "unsupported v1 solid entry flags";
            return r;
        }
        if (has_dedup && (base_type != (uint8_t)EntryType::File || version != 2)) {
            r.error = "dedup flag outside a v2 file entry";
            return r;
        }
        Entry e;
        e.type = (EntryType)base_type;
        e.dedup = has_dedup;
        uint64_t path_len = 0, mode = 0, sec_zig = 0, nsec = 0, esize = 0;
        if (!read_uvar(p, end, path_len) || path_len == 0 || path_len > 4096 ||
            !read_uvar(p, end, mode) || mode > 0777 ||
            !read_uvar(p, end, sec_zig) ||
            !read_uvar(p, end, nsec) || nsec > 999999999u ||
            !read_uvar(p, end, esize) ||
            (size_t)(end - p) < 4) {
            r.error = "corrupt solid manifest entry";
            return r;
        }
        e.mode = (uint32_t)mode;
        e.mtime_sec = zigzag_decode(sec_zig);
        e.mtime_nsec = (uint32_t)nsec;
        e.size = esize;
        e.stored_size = esize;
        if (UINT64_MAX - total_output_size < esize) {
            r.error = "solid output size overflow";
            return r;
        }
        total_output_size += esize;
        e.crc32 = load_u32(p);
        p += 4;
        if ((uint64_t)(end - p) < path_len) {
            r.error = "truncated solid path";
            return r;
        }
        e.path.assign((const char *)p, (size_t)path_len);
        p += path_len;
        std::string path_error;
        if (!validate_relative_path(e.path, path_error)) {
            r.error = path_error;
            return r;
        }
        if (e.type == EntryType::Directory) {
            if ((type_byte & 0xc0u) != 0 || e.size != 0 || e.crc32 != 0) {
                r.error = "directory entry carries file data metadata";
                return r;
            }
            ++r.manifest.directory_count;
        } else {
            e.lane = lane;
            if (lane > 1) {
                r.error = "invalid solid file lane";
                return r;
            }
            if (e.dedup) {
                if (has_filter || lane != 0) {
                    r.error = "dedup entry carries payload lane/filter metadata";
                    return r;
                }
                uint64_t dup_of = 0;
                if (!read_uvar(p, end, dup_of) || (size_t)(end - p) < 32) {
                    r.error = "corrupt dedup reference";
                    return r;
                }
                e.dup_of = dup_of;
                std::copy(p, p + 32, e.dedup_sha256.begin());
                p += 32;
                e.stored_size = 0;
                std::string dedup_error;
                if (!validate_dedup_reference(r.manifest.entries, i, e, dedup_error)) {
                    r.error = dedup_error;
                    return r;
                }
                ++r.manifest.dedup_files;
            } else if (has_filter) {
                if (version != 2) {
                    r.error = "filter metadata in v1 solid archive";
                    return r;
                }
                uint64_t delta_zig = 0, meta_len = 0;
                if (!read_uvar(p, end, delta_zig) || !read_uvar(p, end, meta_len) ||
                    meta_len > (uint64_t)(end - p)) {
                    r.error = "corrupt per-file filter record";
                    return r;
                }
                const int64_t delta = zigzag_decode(delta_zig);
                if (delta < 0) {
                    const uint64_t magnitude = (uint64_t)(-(delta + 1)) + 1;
                    if (magnitude > e.size) {
                        r.error = "per-file filtered size overflow";
                        return r;
                    }
                    e.stored_size = e.size - magnitude;
                } else {
                    if (UINT64_MAX - e.size < (uint64_t)delta) {
                        r.error = "per-file filtered size overflow";
                        return r;
                    }
                    e.stored_size = e.size + (uint64_t)delta;
                }
                e.filter_meta.assign(p, p + (size_t)meta_len);
                p += (size_t)meta_len;
                if (e.filter_meta.empty()) {
                    r.error = "empty per-file filter metadata";
                    return r;
                }
                ++r.manifest.filtered_files;
            } else if (version == 2) {
                e.stored_size = e.size;
            }
            e.data_offset = lane_cursor[lane];
            if (UINT64_MAX - lane_cursor[lane] < e.stored_size) {
                r.error = "solid data size overflow";
                return r;
            }
            lane_cursor[lane] += e.stored_size;
            ++r.manifest.file_count;
        }
        r.manifest.entries.push_back(std::move(e));
    }
    const uint64_t amplification_limit = r.manifest.data_size > (UINT64_MAX - (16ull << 20)) / 1024
        ? UINT64_MAX : r.manifest.data_size * 1024 + (16ull << 20);
    if (total_output_size > amplification_limit) {
        r.error = "solid extraction amplification exceeds safety limit";
        return r;
    }
    r.manifest.compressible_size = lane_cursor[0];
    r.manifest.bypass_size = lane_cursor[1];
    if (UINT64_MAX - lane_cursor[0] < lane_cursor[1] ||
        lane_cursor[0] + lane_cursor[1] != r.manifest.data_size) {
        r.error = "solid manifest data-size mismatch";
        return r;
    }
    for (Entry &e : r.manifest.entries) {
        if (e.type == EntryType::File && e.lane == 1) e.data_offset += lane_cursor[0];
    }
    const size_t consumed = (size_t)(p - data);
    if (consumed > size || size - consumed != r.manifest.data_size) {
        r.error = "solid payload size mismatch";
        return r;
    }

    std::vector<std::string> exact_seen;
    exact_seen.reserve(r.manifest.entries.size());
    for (const Entry &e : r.manifest.entries) exact_seen.push_back(e.path);
    std::sort(exact_seen.begin(), exact_seen.end());
    if (std::adjacent_find(exact_seen.begin(), exact_seen.end()) != exact_seen.end()) {
        r.error = "duplicate path in solid manifest";
        return r;
    }
    std::vector<std::string> folded_seen;
    folded_seen.reserve(r.manifest.entries.size());
    for (const Entry &e : r.manifest.entries) folded_seen.push_back(upper_ascii(e.path));
    std::sort(folded_seen.begin(), folded_seen.end());
    if (std::adjacent_find(folded_seen.begin(), folded_seen.end()) != folded_seen.end()) {
        r.error = "case-colliding path in solid manifest";
        return r;
    }
    std::unordered_set<std::string> file_paths;
    for (const Entry &e : r.manifest.entries) {
        if (e.type == EntryType::File) file_paths.insert(upper_ascii(e.path));
    }
    for (const Entry &e : r.manifest.entries) {
        size_t slash = e.path.find('/');
        while (slash != std::string::npos) {
            if (file_paths.find(upper_ascii(e.path.substr(0, slash))) != file_paths.end()) {
                r.error = "file path conflicts with descendant path in solid manifest: " + e.path;
                return r;
            }
            slash = e.path.find('/', slash + 1);
        }
    }

    r.data_offset = consumed;
    r.ok = true;
    return r;
}

// ---------------------------------------------------------------------------
// Filesystem scanning and solid packing
// ---------------------------------------------------------------------------
namespace detail {

struct ScanEntry {
    Entry meta;
    fs::path absolute;
};

struct DedupKey {
    uint64_t size = 0;
    std::array<uint8_t, 32> digest{};

    bool operator==(const DedupKey &other) const noexcept {
        return size == other.size && digest == other.digest;
    }
};

struct DedupKeyHash {
    size_t operator()(const DedupKey &key) const noexcept {
        size_t h = (size_t)key.size * 0x9e3779b97f4a7c15ull;
        for (uint8_t b : key.digest) h = h * 1315423911u + b;
        return h;
    }
};

inline bool stat_path(const fs::path &path, pipr_os::FileStat &st, std::string &error) {
    if (pipr_os::lstat_path(path, st) != 0) {
        error = "cannot stat " + pipr_os::path_to_utf8(path) + ": " + std::strerror(errno);
        return false;
    }
    return true;
}

inline bool scan_recursive(const fs::path &absolute, const std::string &relative,
                           std::vector<ScanEntry> &out, std::string &error) {
    pipr_os::FileStat st{};
    if (!stat_path(absolute, st, error)) return false;
    if (S_ISLNK(st.st_mode)) {
        error = "symlinks are not supported in solid archives: " + pipr_os::path_to_utf8(absolute);
        return false;
    }
    if (S_ISDIR(st.st_mode)) {
        if (!relative.empty()) {
            Entry e;
            e.type = EntryType::Directory;
            e.path = relative;
            e.mode = (uint32_t)(st.st_mode & 0777);
            e.mtime_sec = (int64_t)st.mtime_sec;
            e.mtime_nsec = (uint32_t)st.mtime_nsec;
            ScanEntry se;
            se.meta = e;
            se.absolute = absolute;
            out.push_back(std::move(se));
        }

        std::vector<fs::path> children;
        std::error_code ec;
        fs::directory_iterator it(absolute, fs::directory_options::none, ec);
        if (ec) {
            error = "cannot enumerate directory " + pipr_os::path_to_utf8(absolute) + ": " + ec.message();
            return false;
        }
        fs::directory_iterator endit;
        for (; !ec && it != endit; it.increment(ec)) children.push_back(it->path());
        if (ec) {
            error = "cannot enumerate directory " + pipr_os::path_to_utf8(absolute) + ": " + ec.message();
            return false;
        }
        std::sort(children.begin(), children.end(), [](const fs::path &a, const fs::path &b) {
            return pipr_os::path_to_utf8(a.filename()) < pipr_os::path_to_utf8(b.filename());
        });
        for (const fs::path &child : children) {
            const std::string child_rel = relative.empty()
                ? pipr_os::path_to_utf8(child.filename())
                : relative + "/" + pipr_os::path_to_utf8(child.filename());
            if (!scan_recursive(child, child_rel, out, error)) return false;
        }
        return true;
    }

    if (!S_ISREG(st.st_mode)) {
        error = "unsupported special file in solid archive: " + pipr_os::path_to_utf8(absolute);
        return false;
    }

    Entry e;
    e.type = EntryType::File;
    e.path = relative;
    e.mode = (uint32_t)(st.st_mode & 0777);
    e.mtime_sec = (int64_t)st.mtime_sec;
    e.mtime_nsec = (uint32_t)st.mtime_nsec;
    e.size = (uint64_t)st.st_size;
    ScanEntry se;
    se.meta = e;
    se.absolute = absolute;
    out.push_back(std::move(se));
    return true;
}

inline bool write_all_fd(int fd, const uint8_t *data, size_t len,
                         const std::function<void(uint64_t)> &progress = nullptr) {
    uint64_t done = 0;
    while (len > 0) {
        const pipr_os::io_ssize_t n = pipr_os::write_fd(fd, data, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        data += (size_t)n;
        len -= (size_t)n;
        done += (uint64_t)n;
        if (progress) progress(done);
    }
    return true;
}

inline bool path_conflict(const fs::path &base, const std::string &relative,
                          EntryType type, std::string &error) {
    fs::path cur = base;
    size_t pos = 0;
    while (pos <= relative.size()) {
        const size_t slash = relative.find('/', pos);
        const size_t end = slash == std::string::npos ? relative.size() : slash;
        cur /= pipr_os::path_from_utf8(relative.substr(pos, end - pos));
        pipr_os::FileStat st{};
        if (pipr_os::lstat_path(cur, st) == 0) {
            const bool final = slash == std::string::npos;
            if (S_ISLNK(st.st_mode)) {
                error = "refusing to follow symlink while extracting: " + pipr_os::path_to_utf8(cur);
                return true;
            }
            if (!final && !S_ISDIR(st.st_mode)) {
                error = "non-directory blocks extraction path: " + pipr_os::path_to_utf8(cur);
                return true;
            }
            if (final) {
                if (type == EntryType::Directory) {
                    if (!S_ISDIR(st.st_mode)) {
                        error = "non-directory blocks directory extraction: " + pipr_os::path_to_utf8(cur);
                        return true;
                    }
                } else {
                    error = "refusing to overwrite existing path: " + pipr_os::path_to_utf8(cur);
                    return true;
                }
            }
        } else if (errno != ENOENT) {
            error = "cannot inspect extraction path " + pipr_os::path_to_utf8(cur) + ": " + std::strerror(errno);
            return true;
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return false;
}

inline bool ensure_parent_dirs(const fs::path &base, const std::string &relative,
                               std::string &error) {
    const size_t last = relative.find_last_of('/');
    if (last == std::string::npos) return true;
    fs::path cur = base;
    size_t pos = 0;
    while (pos < last) {
        const size_t slash = relative.find('/', pos);
        const size_t end = slash == std::string::npos ? last : slash;
        cur /= pipr_os::path_from_utf8(relative.substr(pos, end - pos));
        pipr_os::FileStat st{};
        if (pipr_os::lstat_path(cur, st) == 0) {
            if (S_ISLNK(st.st_mode)) {
                error = "refusing to follow symlink while extracting: " + pipr_os::path_to_utf8(cur);
                return false;
            }
            if (!S_ISDIR(st.st_mode)) {
                error = "non-directory blocks extraction path: " + pipr_os::path_to_utf8(cur);
                return false;
            }
        } else if (errno == ENOENT) {
            if (pipr_os::mkdir_path(cur, 0755) != 0 && errno != EEXIST) {
                error = "cannot create directory " + pipr_os::path_to_utf8(cur) + ": " + std::strerror(errno);
                return false;
            }
        } else {
            error = "cannot inspect directory " + pipr_os::path_to_utf8(cur) + ": " + std::strerror(errno);
            return false;
        }
        if (slash == std::string::npos || slash >= last) break;
        pos = slash + 1;
    }
    return true;
}

inline bool set_file_metadata_fd(int fd, uint32_t mode, int64_t sec, uint32_t nsec) {
    if (pipr_os::fchmod_fd(fd, (mode_t)(mode & 0777)) != 0) return false;
    return pipr_os::set_file_times_fd(fd, sec, nsec) == 0;
}

inline bool set_path_metadata_nofollow(const fs::path &path, uint32_t mode,
                                       int64_t sec, uint32_t nsec) {
    if (pipr_os::chmod_path(path, (mode_t)(mode & 0777)) != 0) return false;
    return pipr_os::set_path_times_nofollow(path, sec, nsec) == 0;
}

} // namespace detail

inline PackResult pack_inputs(const std::vector<fs::path> &inputs,
                              const PackOptions &options = PackOptions()) {
    PackResult result;
    if (inputs.empty()) {
        result.error = "no input paths";
        return result;
    }

    std::vector<detail::ScanEntry> scanned;
    const bool multiple = inputs.size() > 1;
    for (const fs::path &input0 : inputs) {
        fs::path input = input0.lexically_normal();
        pipr_os::FileStat st{};
        std::string error;
        if (!detail::stat_path(input, st, error)) {
            result.error = error;
            return result;
        }
        if (S_ISLNK(st.st_mode)) {
            result.error = "symlink input is not supported: " + pipr_os::path_to_utf8(input);
            return result;
        }
        std::string root_prefix;
        if (multiple || S_ISREG(st.st_mode)) {
            std::string name = pipr_os::path_to_utf8(input.filename());
            if (name.empty()) name = pipr_os::path_to_utf8(input.parent_path().filename());
            if (name.empty() || name == "." || name == "..") {
                result.error = "cannot derive archive-safe root name for " + pipr_os::path_to_utf8(input);
                return result;
            }
            root_prefix = name;
        }
        if (!detail::scan_recursive(input, root_prefix, scanned, error)) {
            result.error = error;
            return result;
        }
    }

    std::vector<detail::ScanEntry> dirs;
    std::vector<detail::ScanEntry> files;
    for (detail::ScanEntry &se : scanned) {
        std::string path_error;
        if (!validate_relative_path(se.meta.path, path_error)) {
            result.error = "unsafe input path " + pipr_os::path_to_utf8(se.absolute) + ": " + path_error;
            return result;
        }
        if (se.meta.type == EntryType::Directory) dirs.push_back(std::move(se));
        else files.push_back(std::move(se));
    }
    std::sort(dirs.begin(), dirs.end(), [](const detail::ScanEntry &a, const detail::ScanEntry &b) {
        return a.meta.path < b.meta.path;
    });
    std::stable_sort(files.begin(), files.end(), [](const detail::ScanEntry &a, const detail::ScanEntry &b) {
        const std::string ea = extension_of(a.meta.path);
        const std::string eb = extension_of(b.meta.path);
        if (ea != eb) return ea < eb;
        const std::string ra = reverse_lower_basename(a.meta.path);
        const std::string rb = reverse_lower_basename(b.meta.path);
        if (ra != rb) return ra < rb;
        if (a.meta.size != b.meta.size) return a.meta.size < b.meta.size;
        return a.meta.path < b.meta.path;
    });

    uint64_t total_original = 0;
    for (const detail::ScanEntry &se : files) {
        if (UINT64_MAX - total_original < se.meta.size) {
            result.error = "input data size overflow";
            return result;
        }
        total_original += se.meta.size;
    }

    std::vector<uint8_t> lane0;
    std::vector<uint8_t> lane1;
    bool need_v2 = false;
    size_t filtered_count = 0;
    uint64_t total_stored = 0;
    uint64_t pack_read_done = 0;
    size_t dedup_count = 0;
    std::unordered_map<detail::DedupKey, std::vector<size_t>, detail::DedupKeyHash> dedup_candidates;
    for (size_t file_index = 0; file_index < files.size(); ++file_index) {
        detail::ScanEntry &se = files[file_index];
        std::ifstream in(se.absolute, std::ios::binary);
        if (!in) {
            result.error = "cannot open input file " + pipr_os::path_to_utf8(se.absolute);
            return result;
        }
        std::vector<uint8_t> original;
        original.reserve((size_t)se.meta.size);
        Crc32 crc;
        const bool hash_eligible = se.meta.size >= 64;
        Sha256 sha;
        std::array<char, 1024 * 1024> buf{};
        uint64_t read_total = 0;
        while (in) {
            in.read(buf.data(), (std::streamsize)buf.size());
            const std::streamsize got = in.gcount();
            if (got <= 0) break;
            crc.update((const uint8_t *)buf.data(), (size_t)got);
            if (hash_eligible) sha.update((const uint8_t *)buf.data(), (size_t)got);
            const uint8_t *bytes = (const uint8_t *)buf.data();
            original.insert(original.end(), bytes, bytes + got);
            read_total += (uint64_t)got;
            pack_read_done += (uint64_t)got;
            if (options.progress) options.progress(pack_read_done, total_original);
        }
        if (!in.eof() && in.fail()) {
            result.error = "cannot read input file " + pipr_os::path_to_utf8(se.absolute);
            return result;
        }
        if (read_total != se.meta.size) {
            result.error = "input file changed size while packing: " + pipr_os::path_to_utf8(se.absolute);
            return result;
        }
        se.meta.crc32 = crc.value();
        se.meta.stored_size = se.meta.size;
        se.meta.lane = 0;
        se.meta.filter_meta.clear();
        se.meta.dedup = false;
        se.meta.dup_of = 0;
        se.meta.dedup_sha256.fill(0);

        detail::DedupKey dedup_key;
        bool have_dedup_key = false;
        if (hash_eligible) {
            dedup_key.size = se.meta.size;
            dedup_key.digest = sha.final();
            have_dedup_key = true;
            const auto it = dedup_candidates.find(dedup_key);
            if (it != dedup_candidates.end()) {
                for (size_t canonical_file_index : it->second) {
                    const detail::ScanEntry &canonical = files[canonical_file_index];
                    if (canonical.meta.dedup || canonical.meta.size != se.meta.size ||
                        canonical.meta.crc32 != se.meta.crc32) {
                        continue;
                    }
                    const std::vector<uint8_t> &canonical_lane = canonical.meta.lane ? lane1 : lane0;
                    if (canonical.meta.data_offset > canonical_lane.size() ||
                        canonical.meta.stored_size > canonical_lane.size() - canonical.meta.data_offset) {
                        continue;
                    }
                    const uint8_t *stored_begin = canonical_lane.data() + (size_t)canonical.meta.data_offset;
                    bool exact_match = false;
                    if (canonical.meta.filter_meta.empty()) {
                        exact_match = canonical.meta.stored_size == original.size() &&
                                      std::equal(stored_begin, stored_begin + (size_t)canonical.meta.stored_size,
                                                 original.begin());
                    } else {
                        std::vector<uint8_t> canonical_original;
                        if (pipr_filters::invert(stored_begin, (size_t)canonical.meta.stored_size,
                                                 canonical.meta.filter_meta.data(),
                                                 canonical.meta.filter_meta.size(),
                                                 canonical_original) &&
                            canonical_original.size() == original.size()) {
                            exact_match = std::equal(canonical_original.begin(), canonical_original.end(),
                                                     original.begin());
                        }
                    }
                    if (exact_match) {
                        se.meta.dedup = true;
                        se.meta.dup_of = (uint64_t)dirs.size() + canonical_file_index;
                        se.meta.dedup_sha256 = dedup_key.digest;
                        se.meta.stored_size = 0;
                        se.meta.data_offset = lane0.size();
                        need_v2 = true;
                        ++dedup_count;
                        break;
                    }
                }
            }
        }
        if (se.meta.dedup) continue;

        std::vector<uint8_t> stored = std::move(original);
        if (options.per_file_filters && stored.size() >= 32) {
            pipr_filters::ApplyResult filtered = pipr_filters::apply(stored);
            if (filtered.active()) {
                const bool mostly_jpeg = filtered.stats.jpeg_items != 0 &&
                                         filtered.stats.jpeg_bytes * 2 >= se.meta.size;
                se.meta.filter_meta = std::move(filtered.metadata);
                se.meta.stored_size = filtered.data.size();
                if (mostly_jpeg) se.meta.lane = 1;
                stored = std::move(filtered.data);
                need_v2 = true;
                ++filtered_count;
            }
        }
        // Even a corrupt/unsupported JPEG is already entropy-coded.  Keep it
        // out of the CM lane rather than wasting time and context on noise.
        if (looks_already_compressed(stored) && se.meta.lane == 0) {
            se.meta.lane = 1;
            need_v2 = true;
        }
        if (stored.size() != se.meta.stored_size) {
            result.error = "internal per-file stored-size mismatch for " + pipr_os::path_to_utf8(se.absolute);
            return result;
        }
        std::vector<uint8_t> &lane = se.meta.lane ? lane1 : lane0;
        se.meta.data_offset = lane.size();
        lane.insert(lane.end(), stored.begin(), stored.end());
        if (UINT64_MAX - total_stored < se.meta.stored_size) {
            result.error = "input data size overflow";
            return result;
        }
        total_stored += se.meta.stored_size;
        if (have_dedup_key) dedup_candidates[dedup_key].push_back(file_index);
    }

    // Lane-1 offsets are relative to the start of the bypass lane in the
    // canonical stream, which follows the complete compressible lane.
    for (detail::ScanEntry &se : files) {
        if (se.meta.lane == 1) se.meta.data_offset += lane0.size();
    }

    result.manifest.data_size = total_stored;
    result.manifest.file_count = files.size();
    result.manifest.directory_count = dirs.size();
    result.manifest.version = need_v2 ? 2 : 1;
    result.manifest.filtered_files = filtered_count;
    result.manifest.dedup_files = dedup_count;
    result.manifest.compressible_size = lane0.size();
    result.manifest.bypass_size = lane1.size();
    result.manifest.entries.reserve(dirs.size() + files.size());
    for (const detail::ScanEntry &se : dirs) result.manifest.entries.push_back(se.meta);
    for (const detail::ScanEntry &se : files) result.manifest.entries.push_back(se.meta);
    std::unordered_set<std::string> packed_paths;
    std::unordered_set<std::string> folded_packed_paths;
    for (const Entry &e : result.manifest.entries) {
        if (!packed_paths.insert(e.path).second) {
            result.error = "multiple inputs produce the same archive path: " + e.path;
            return result;
        }
        if (!folded_packed_paths.insert(upper_ascii(e.path)).second) {
            result.error = "multiple inputs produce a case-colliding archive path: " + e.path;
            return result;
        }
    }
    std::unordered_set<std::string> folded_file_paths;
    for (const Entry &e : result.manifest.entries) {
        if (e.type == EntryType::File) folded_file_paths.insert(upper_ascii(e.path));
    }
    for (const Entry &e : result.manifest.entries) {
        size_t slash = e.path.find('/');
        while (slash != std::string::npos) {
            if (folded_file_paths.find(upper_ascii(e.path.substr(0, slash))) != folded_file_paths.end()) {
                result.error = "multiple inputs produce a file path blocking a descendant path: " + e.path;
                return result;
            }
            slash = e.path.find('/', slash + 1);
        }
    }

    std::vector<uint8_t> header;
    if (!serialize_manifest(result.manifest, header)) {
        result.error = "cannot serialize solid manifest";
        return result;
    }
    result.stream.reserve(header.size() + lane0.size() + lane1.size());
    result.stream.insert(result.stream.end(), header.begin(), header.end());
    result.stream.insert(result.stream.end(), lane0.begin(), lane0.end());
    result.stream.insert(result.stream.end(), lane1.begin(), lane1.end());
    result.ok = true;
    return result;
}

// Reconstruct one file's original bytes.  v1 archives store bytes directly;
// v2 archives may store a compact reversible per-file filter record instead.
// Dedup entries recursively reference their canonical non-dedup file entry and
// authenticate the reconstructed bytes against the manifest's SHA-256.
inline bool decode_entry_bytes(const uint8_t *stream, size_t size, const ParseResult &parsed,
                               const Entry &e, std::vector<uint8_t> &out, std::string &error) {
    (void)size;
    if (e.dedup) {
        if (e.dup_of >= parsed.manifest.entries.size()) {
            error = "dedup reference outside manifest: " + e.path;
            return false;
        }
        const Entry &canonical = parsed.manifest.entries[(size_t)e.dup_of];
        if (canonical.type != EntryType::File || canonical.dedup ||
            canonical.size != e.size || canonical.crc32 != e.crc32) {
            error = "invalid dedup canonical target: " + e.path;
            return false;
        }
        if (!decode_entry_bytes(stream, size, parsed, canonical, out, error)) return false;
        if (Sha256::compute(out.data(), out.size()) != e.dedup_sha256) {
            error = "dedup SHA-256 mismatch for " + e.path;
            return false;
        }
        return true;
    }
    if (e.data_offset > parsed.manifest.data_size ||
        e.stored_size > parsed.manifest.data_size - e.data_offset) {
        error = "file data extent outside solid payload: " + e.path;
        return false;
    }
    const uint8_t *base = stream + parsed.data_offset;
    const uint8_t *stored = base + e.data_offset;
    if (e.filter_meta.empty()) {
        out.assign(stored, stored + (size_t)e.stored_size);
    } else if (!pipr_filters::invert(stored, (size_t)e.stored_size,
                                     e.filter_meta.data(), e.filter_meta.size(), out)) {
        error = "per-file filter inversion failed for " + e.path;
        return false;
    }
    if (out.size() != e.size) {
        error = "per-file original size mismatch for " + e.path;
        return false;
    }
    return true;
}

// Verify every file CRC in the manifest before extraction writes any bytes.
// Canonical files are decoded once; parse-time ordering then lets each dedup
// entry authenticate directly against the canonical file's SHA-256 without
// repeatedly materializing the same bytes for large duplicate fan-out.
inline bool verify_file_crcs(const uint8_t *stream, size_t size, const ParseResult &parsed,
                             std::string &error) {
    const size_t count = parsed.manifest.entries.size();
    std::vector<std::array<uint8_t, 32>> canonical_sha256(count);
    std::vector<uint8_t> canonical_hashed(count, 0);
    for (size_t i = 0; i < count; ++i) {
        const Entry &e = parsed.manifest.entries[i];
        if (e.type != EntryType::File) continue;
        if (e.dedup) {
            std::string dedup_error;
            if (!validate_dedup_reference(parsed.manifest.entries, i, e, dedup_error)) {
                error = dedup_error;
                return false;
            }
            if (e.dup_of >= count || !canonical_hashed[(size_t)e.dup_of]) {
                error = "dedup canonical file was not verified: " + e.path;
                return false;
            }
            if (canonical_sha256[(size_t)e.dup_of] != e.dedup_sha256) {
                error = "dedup SHA-256 mismatch for " + e.path;
                return false;
            }
            continue;
        }
        std::vector<uint8_t> original;
        if (!decode_entry_bytes(stream, size, parsed, e, original, error)) return false;
        const uint32_t crc = Crc32::compute(original.data(), original.size());
        if (crc != e.crc32) {
            error = "CRC-32 mismatch for " + e.path;
            return false;
        }
        canonical_sha256[i] = Sha256::compute(original.data(), original.size());
        canonical_hashed[i] = 1;
    }
    return true;
}

inline ExtractResult extract_stream(const uint8_t *stream, size_t size, const fs::path &destination,
                                    const ProgressCallback &progress = ProgressCallback()) {
    ExtractResult result;
    ParseResult parsed = parse_manifest(stream, size);
    if (!parsed.ok) {
        result.error = parsed.error;
        return result;
    }
    uint64_t total_file_bytes = 0;
    bool total_file_bytes_overflow = false;
    for (const Entry &e : parsed.manifest.entries) {
        if (e.type != EntryType::File) continue;
        if (UINT64_MAX - total_file_bytes < e.size) total_file_bytes_overflow = true;
        else total_file_bytes += e.size;
    }
    const uint64_t progress_total = total_file_bytes_overflow ? UINT64_MAX : total_file_bytes;
    uint64_t output_done = 0;
    bool output_done_overflow = false;
    std::string crc_error;
    if (!verify_file_crcs(stream, size, parsed, crc_error)) {
        result.error = crc_error;
        return result;
    }

    pipr_os::FileStat dst{};
    if (pipr_os::lstat_path(destination, dst) == 0) {
        if (S_ISLNK(dst.st_mode)) {
            result.error = "destination is a symlink: " + pipr_os::path_to_utf8(destination);
            return result;
        }
        if (!S_ISDIR(dst.st_mode)) {
            result.error = "destination is not a directory: " + pipr_os::path_to_utf8(destination);
            return result;
        }
    } else if (errno == ENOENT) {
        std::error_code ec;
        if (!fs::create_directories(destination, ec) && ec) {
            result.error = "cannot create destination " + pipr_os::path_to_utf8(destination) + ": " + ec.message();
            return result;
        }
    } else {
        result.error = "cannot inspect destination " + pipr_os::path_to_utf8(destination) + ": " + std::strerror(errno);
        return result;
    }

    // Pre-flight the complete path set before writing anything.  Existing
    // directories are fine; existing regular files are never overwritten.
    for (const Entry &e : parsed.manifest.entries) {
        std::string path_error;
        const bool conflict = detail::path_conflict(
            destination, e.path, e.type, path_error);
        if (conflict) {
            result.error = path_error;
            return result;
        }
    }

    const uint8_t *data_base = stream + parsed.data_offset;
    std::unordered_set<std::string> created_directories;
    for (const Entry &e : parsed.manifest.entries) {
        if (e.type == EntryType::Directory) {
            const fs::path target = destination / pipr_os::path_from_utf8(e.path);
            pipr_os::FileStat before{};
            const bool existed_before = pipr_os::lstat_path(target, before) == 0;
            if (!detail::ensure_parent_dirs(destination, e.path + "/x", result.error)) return result;
            pipr_os::FileStat st{};
            if (pipr_os::lstat_path(target, st) != 0 && errno == ENOENT) {
                if (pipr_os::mkdir_path(target, 0755) != 0 && errno != EEXIST) {
                    result.error = "cannot create directory " + pipr_os::path_to_utf8(target) + ": " + std::strerror(errno);
                    return result;
                }
            }
            if (!existed_before) created_directories.insert(e.path);
            ++result.directories_written;
            continue;
        }

        if (!detail::ensure_parent_dirs(destination, e.path, result.error)) return result;
        const fs::path target = destination / pipr_os::path_from_utf8(e.path);
        int fd = pipr_os::open_path(target, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) {
            result.error = "cannot create file " + pipr_os::path_to_utf8(target) + ": " + std::strerror(errno);
            return result;
        }
        (void)data_base;
        std::vector<uint8_t> original;
        if (!decode_entry_bytes(stream, size, parsed, e, original, result.error)) {
            pipr_os::close_fd(fd);
            return result;
        }
        std::function<void(uint64_t)> file_progress;
        if (progress) {
            file_progress = [&](uint64_t file_done) {
                if (output_done_overflow) return;
                if (UINT64_MAX - output_done < file_done) {
                    output_done_overflow = true;
                    return;
                }
                progress(output_done + file_done, progress_total);
            };
        }
        if (!detail::write_all_fd(fd, original.data(), original.size(), file_progress)) {
            const int saved = errno;
            pipr_os::close_fd(fd);
            result.error = "cannot write file " + pipr_os::path_to_utf8(target) + ": " + std::strerror(saved);
            return result;
        }
        if (UINT64_MAX - output_done < e.size) output_done_overflow = true;
        else output_done += e.size;
        if (!detail::set_file_metadata_fd(fd, e.mode, e.mtime_sec, e.mtime_nsec)) {
            const int saved = errno;
            pipr_os::close_fd(fd);
            result.error = "cannot restore metadata on " + pipr_os::path_to_utf8(target) + ": " + std::strerror(saved);
            return result;
        }
        if (pipr_os::close_fd(fd) != 0) {
            result.error = "cannot close file " + pipr_os::path_to_utf8(target) + ": " + std::strerror(errno);
            return result;
        }
        ++result.files_written;
        result.bytes_written += e.size;
    }

    std::vector<const Entry *> dirs;
    for (const Entry &e : parsed.manifest.entries) {
        if (e.type == EntryType::Directory) dirs.push_back(&e);
    }
    std::sort(dirs.begin(), dirs.end(), [](const Entry *a, const Entry *b) {
        return a->path.size() > b->path.size();
    });
    for (const Entry *e : dirs) {
        if (created_directories.find(e->path) == created_directories.end()) continue;
        const fs::path target = destination / pipr_os::path_from_utf8(e->path);
        if (!detail::set_path_metadata_nofollow(target, e->mode, e->mtime_sec, e->mtime_nsec)) {
            result.error = "cannot restore directory metadata on " + pipr_os::path_to_utf8(target) + ": " + std::strerror(errno);
            return result;
        }
    }

    result.ok = true;
    return result;
}

} // namespace pipr_solid
