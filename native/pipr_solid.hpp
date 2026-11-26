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
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace pipr_solid {

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Streaming CRC-32 (IEEE 802.3, reflected polynomial)
// ---------------------------------------------------------------------------
static constexpr std::array<uint32_t, 256> make_crc32_table() noexcept {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        }
        t[i] = c;
    }
    return t;
}

class Crc32 {
private:
    static constexpr std::array<uint32_t, 256> kTable = make_crc32_table();

public:
    Crc32() = default;

    void update(const uint8_t *data, size_t len) noexcept {
        uint32_t c = crc_;
        for (size_t i = 0; i < len; ++i) {
            c = kTable[(c ^ data[i]) & 0xffu] ^ (c >> 8);
        }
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

struct Entry {
    EntryType type = EntryType::File;
    std::string path;
    uint32_t mode = 0;       // permission bits only (0777 mask)
    int64_t mtime_sec = 0;
    uint32_t mtime_nsec = 0;
    uint64_t size = 0;
    uint32_t crc32 = 0;
    uint64_t data_offset = 0; // relative to concatenated file-data area
};

struct Manifest {
    std::vector<Entry> entries;
    uint64_t data_size = 0;
    size_t file_count = 0;
    size_t directory_count = 0;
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

inline bool validate_relative_path(const std::string &path, std::string &error) {
    if (path.empty()) {
        error = "empty archive path";
        return false;
    }
    if (path.size() > 4096) {
        error = "archive path exceeds 4096 bytes";
        return false;
    }
    if (path.find('\0') != std::string::npos) {
        error = "archive path contains a NUL byte";
        return false;
    }
    if (path.front() == '/') {
        error = "absolute archive path rejected: " + path;
        return false;
    }
    if (path.find('\\') != std::string::npos) {
        error = "backslash archive path rejected: " + path;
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
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return true;
}

inline bool serialize_manifest(const Manifest &m, std::vector<uint8_t> &out) {
    out.insert(out.end(), {'P', 'S', 'L', 'D'});
    out.push_back(1); // manifest format version
    out.push_back(0); // flags
    out.push_back(0); // reserved
    out.push_back(0); // reserved
    append_uvar(out, m.entries.size());
    append_uvar(out, m.data_size);
    for (const Entry &e : m.entries) {
        if (e.path.empty() || e.path.size() > 4096) return false;
        out.push_back((uint8_t)e.type);
        append_uvar(out, e.path.size());
        append_uvar(out, e.mode);
        append_uvar(out, zigzag_encode(e.mtime_sec));
        append_uvar(out, e.mtime_nsec);
        append_uvar(out, e.size);
        append_u32(out, e.crc32);
        out.insert(out.end(), e.path.begin(), e.path.end());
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
    if (data[4] != 1) {
        r.error = "unsupported solid archive version";
        return r;
    }
    if (data[5] != 0 || data[6] != 0 || data[7] != 0) {
        r.error = "unsupported solid archive flags";
        return r;
    }

    const uint8_t *p = data + 8;
    const uint8_t *end = data + size;
    uint64_t count = 0;
    if (!read_uvar(p, end, count) || count > 1000000) {
        r.error = "corrupt solid entry count";
        return r;
    }
    if (!read_uvar(p, end, r.manifest.data_size)) {
        r.error = "corrupt solid data size";
        return r;
    }
    r.manifest.entries.reserve((size_t)count);
    uint64_t data_cursor = 0;
    for (uint64_t i = 0; i < count; ++i) {
        if (p >= end) {
            r.error = "truncated solid manifest";
            return r;
        }
        const uint8_t type_byte = *p++;
        if (type_byte != (uint8_t)EntryType::File && type_byte != (uint8_t)EntryType::Directory) {
            r.error = "invalid solid entry type";
            return r;
        }
        Entry e;
        e.type = (EntryType)type_byte;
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
            if (e.size != 0 || e.crc32 != 0) {
                r.error = "directory entry carries file data metadata";
                return r;
            }
            ++r.manifest.directory_count;
        } else {
            e.data_offset = data_cursor;
            if (UINT64_MAX - data_cursor < e.size) {
                r.error = "solid data size overflow";
                return r;
            }
            data_cursor += e.size;
            ++r.manifest.file_count;
        }
        r.manifest.entries.push_back(std::move(e));
    }
    if (data_cursor != r.manifest.data_size) {
        r.error = "solid manifest data-size mismatch";
        return r;
    }
    const size_t consumed = (size_t)(p - data);
    if (consumed > size || size - consumed != r.manifest.data_size) {
        r.error = "solid payload size mismatch";
        return r;
    }

    std::vector<std::string> seen;
    seen.reserve(r.manifest.entries.size());
    for (const Entry &e : r.manifest.entries) seen.push_back(e.path);
    std::sort(seen.begin(), seen.end());
    if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) {
        r.error = "duplicate path in solid manifest";
        return r;
    }

    r.data_offset = consumed;
    r.ok = true;
    return r;
}

// ---------------------------------------------------------------------------
// Filesystem scanning and solid packing
// ---------------------------------------------------------------------------
namespace detail {

#if defined(__APPLE__)
inline timespec stat_mtime(const struct stat &st) noexcept { return st.st_mtimespec; }
#else
inline timespec stat_mtime(const struct stat &st) noexcept { return st.st_mtim; }
#endif

struct ScanEntry {
    Entry meta;
    fs::path absolute;
};

inline bool stat_path(const fs::path &path, struct stat &st, std::string &error) {
    if (::lstat(path.c_str(), &st) != 0) {
        error = "cannot stat " + path.string() + ": " + std::strerror(errno);
        return false;
    }
    return true;
}

inline bool scan_recursive(const fs::path &absolute, const std::string &relative,
                           std::vector<ScanEntry> &out, std::string &error) {
    struct stat st{};
    if (!stat_path(absolute, st, error)) return false;
    if (S_ISLNK(st.st_mode)) {
        error = "symlinks are not supported in solid archives: " + absolute.string();
        return false;
    }
    const timespec mt = stat_mtime(st);

    if (S_ISDIR(st.st_mode)) {
        if (!relative.empty()) {
            Entry e;
            e.type = EntryType::Directory;
            e.path = relative;
            e.mode = (uint32_t)(st.st_mode & 0777);
            e.mtime_sec = (int64_t)mt.tv_sec;
            e.mtime_nsec = (uint32_t)mt.tv_nsec;
            ScanEntry se;
            se.meta = e;
            se.absolute = absolute;
            out.push_back(std::move(se));
        }

        std::vector<fs::path> children;
        std::error_code ec;
        fs::directory_iterator it(absolute, fs::directory_options::none, ec);
        if (ec) {
            error = "cannot enumerate directory " + absolute.string() + ": " + ec.message();
            return false;
        }
        fs::directory_iterator endit;
        for (; !ec && it != endit; it.increment(ec)) children.push_back(it->path());
        if (ec) {
            error = "cannot enumerate directory " + absolute.string() + ": " + ec.message();
            return false;
        }
        std::sort(children.begin(), children.end(), [](const fs::path &a, const fs::path &b) {
            return a.filename().string() < b.filename().string();
        });
        for (const fs::path &child : children) {
            const std::string child_rel = relative.empty()
                ? child.filename().string()
                : relative + "/" + child.filename().string();
            if (!scan_recursive(child, child_rel, out, error)) return false;
        }
        return true;
    }

    if (!S_ISREG(st.st_mode)) {
        error = "unsupported special file in solid archive: " + absolute.string();
        return false;
    }

    Entry e;
    e.type = EntryType::File;
    e.path = relative;
    e.mode = (uint32_t)(st.st_mode & 0777);
    e.mtime_sec = (int64_t)mt.tv_sec;
    e.mtime_nsec = (uint32_t)mt.tv_nsec;
    e.size = (uint64_t)st.st_size;
    ScanEntry se;
    se.meta = e;
    se.absolute = absolute;
    out.push_back(std::move(se));
    return true;
}

inline bool write_all_fd(int fd, const uint8_t *data, size_t len) noexcept {
    while (len > 0) {
        const ssize_t n = ::write(fd, data, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        data += (size_t)n;
        len -= (size_t)n;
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
        cur /= relative.substr(pos, end - pos);
        struct stat st{};
        if (::lstat(cur.c_str(), &st) == 0) {
            const bool final = slash == std::string::npos;
            if (S_ISLNK(st.st_mode)) {
                error = "refusing to follow symlink while extracting: " + cur.string();
                return true;
            }
            if (!final && !S_ISDIR(st.st_mode)) {
                error = "non-directory blocks extraction path: " + cur.string();
                return true;
            }
            if (final) {
                if (type == EntryType::Directory) {
                    if (!S_ISDIR(st.st_mode)) {
                        error = "non-directory blocks directory extraction: " + cur.string();
                        return true;
                    }
                } else {
                    error = "refusing to overwrite existing path: " + cur.string();
                    return true;
                }
            }
        } else if (errno != ENOENT) {
            error = "cannot inspect extraction path " + cur.string() + ": " + std::strerror(errno);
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
        cur /= relative.substr(pos, end - pos);
        struct stat st{};
        if (::lstat(cur.c_str(), &st) == 0) {
            if (S_ISLNK(st.st_mode)) {
                error = "refusing to follow symlink while extracting: " + cur.string();
                return false;
            }
            if (!S_ISDIR(st.st_mode)) {
                error = "non-directory blocks extraction path: " + cur.string();
                return false;
            }
        } else if (errno == ENOENT) {
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                error = "cannot create directory " + cur.string() + ": " + std::strerror(errno);
                return false;
            }
        } else {
            error = "cannot inspect directory " + cur.string() + ": " + std::strerror(errno);
            return false;
        }
        if (slash == std::string::npos || slash >= last) break;
        pos = slash + 1;
    }
    return true;
}

inline bool set_file_metadata_fd(int fd, uint32_t mode, int64_t sec, uint32_t nsec) {
    if (::fchmod(fd, (mode_t)(mode & 0777)) != 0) return false;
#if defined(__APPLE__)
    timespec times[2];
    times[0].tv_sec = (time_t)sec; times[0].tv_nsec = (long)nsec;
    times[1] = times[0];
    return ::futimens(fd, times) == 0;
#else
    timespec times[2];
    times[0].tv_sec = (time_t)sec; times[0].tv_nsec = (long)nsec;
    times[1] = times[0];
    return ::futimens(fd, times) == 0;
#endif
}

inline bool set_path_metadata_nofollow(const fs::path &path, uint32_t mode,
                                       int64_t sec, uint32_t nsec) {
    if (::chmod(path.c_str(), (mode_t)(mode & 0777)) != 0) return false;
    timespec times[2];
    times[0].tv_sec = (time_t)sec; times[0].tv_nsec = (long)nsec;
    times[1] = times[0];
#if defined(AT_SYMLINK_NOFOLLOW)
    return ::utimensat(AT_FDCWD, path.c_str(), times, AT_SYMLINK_NOFOLLOW) == 0;
#else
    return ::utimensat(AT_FDCWD, path.c_str(), times, 0) == 0;
#endif
}

} // namespace detail

inline PackResult pack_inputs(const std::vector<fs::path> &inputs) {
    PackResult result;
    if (inputs.empty()) {
        result.error = "no input paths";
        return result;
    }

    std::vector<detail::ScanEntry> scanned;
    const bool multiple = inputs.size() > 1;
    for (const fs::path &input0 : inputs) {
        fs::path input = input0.lexically_normal();
        struct stat st{};
        std::string error;
        if (!detail::stat_path(input, st, error)) {
            result.error = error;
            return result;
        }
        if (S_ISLNK(st.st_mode)) {
            result.error = "symlink input is not supported: " + input.string();
            return result;
        }
        std::string root_prefix;
        if (multiple || S_ISREG(st.st_mode)) {
            std::string name = input.filename().string();
            if (name.empty()) name = input.parent_path().filename().string();
            if (name.empty() || name == "." || name == "..") {
                result.error = "cannot derive archive-safe root name for " + input.string();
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
            result.error = "unsafe input path " + se.absolute.string() + ": " + path_error;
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

    std::vector<uint8_t> file_data;
    uint64_t total_size = 0;
    for (const detail::ScanEntry &se : files) {
        if (UINT64_MAX - total_size < se.meta.size) {
            result.error = "input data size overflow";
            return result;
        }
        total_size += se.meta.size;
    }
    if (total_size > (uint64_t)SIZE_MAX) {
        result.error = "input data too large for in-memory solid stream";
        return result;
    }
    file_data.reserve((size_t)total_size);

    uint64_t data_offset = 0;
    for (detail::ScanEntry &se : files) {
        se.meta.data_offset = data_offset;
        data_offset += se.meta.size;
        std::ifstream in(se.absolute, std::ios::binary);
        if (!in) {
            result.error = "cannot open input file " + se.absolute.string();
            return result;
        }
        Crc32 crc;
        std::array<char, 1024 * 1024> buf{};
        uint64_t read_total = 0;
        while (in) {
            in.read(buf.data(), (std::streamsize)buf.size());
            const std::streamsize got = in.gcount();
            if (got <= 0) break;
            crc.update((const uint8_t *)buf.data(), (size_t)got);
            const uint8_t *bytes = (const uint8_t *)buf.data();
            file_data.insert(file_data.end(), bytes, bytes + got);
            read_total += (uint64_t)got;
        }
        if (!in.eof() && in.fail()) {
            result.error = "cannot read input file " + se.absolute.string();
            return result;
        }
        if (read_total != se.meta.size) {
            result.error = "input file changed size while packing: " + se.absolute.string();
            return result;
        }
        se.meta.crc32 = crc.value();
    }

    result.manifest.data_size = total_size;
    result.manifest.file_count = files.size();
    result.manifest.directory_count = dirs.size();
    result.manifest.entries.reserve(dirs.size() + files.size());
    for (const detail::ScanEntry &se : dirs) result.manifest.entries.push_back(se.meta);
    for (const detail::ScanEntry &se : files) result.manifest.entries.push_back(se.meta);

    std::vector<uint8_t> header;
    if (!serialize_manifest(result.manifest, header)) {
        result.error = "cannot serialize solid manifest";
        return result;
    }
    result.stream.reserve(header.size() + file_data.size());
    result.stream.insert(result.stream.end(), header.begin(), header.end());
    result.stream.insert(result.stream.end(), file_data.begin(), file_data.end());
    result.ok = true;
    return result;
}

// Verify every file CRC in the manifest before extraction writes any bytes.
inline bool verify_file_crcs(const uint8_t *stream, size_t size, const ParseResult &parsed,
                             std::string &error) {
    const uint8_t *base = stream + parsed.data_offset;
    for (const Entry &e : parsed.manifest.entries) {
        if (e.type != EntryType::File) continue;
        if (e.data_offset > parsed.manifest.data_size ||
            e.size > parsed.manifest.data_size - e.data_offset) {
            error = "file data extent outside solid payload: " + e.path;
            return false;
        }
        const uint32_t crc = Crc32::compute(base + e.data_offset, (size_t)e.size);
        if (crc != e.crc32) {
            error = "CRC-32 mismatch for " + e.path;
            return false;
        }
    }
    (void)size;
    return true;
}

inline ExtractResult extract_stream(const uint8_t *stream, size_t size, const fs::path &destination) {
    ExtractResult result;
    ParseResult parsed = parse_manifest(stream, size);
    if (!parsed.ok) {
        result.error = parsed.error;
        return result;
    }
    std::string crc_error;
    if (!verify_file_crcs(stream, size, parsed, crc_error)) {
        result.error = crc_error;
        return result;
    }

    struct stat dst{};
    if (::lstat(destination.c_str(), &dst) == 0) {
        if (S_ISLNK(dst.st_mode)) {
            result.error = "destination is a symlink: " + destination.string();
            return result;
        }
        if (!S_ISDIR(dst.st_mode)) {
            result.error = "destination is not a directory: " + destination.string();
            return result;
        }
    } else if (errno == ENOENT) {
        std::error_code ec;
        if (!fs::create_directories(destination, ec) && ec) {
            result.error = "cannot create destination " + destination.string() + ": " + ec.message();
            return result;
        }
    } else {
        result.error = "cannot inspect destination " + destination.string() + ": " + std::strerror(errno);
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
    for (const Entry &e : parsed.manifest.entries) {
        if (e.type == EntryType::Directory) {
            if (!detail::ensure_parent_dirs(destination, e.path + "/x", result.error)) return result;
            const fs::path target = destination / fs::path(e.path);
            struct stat st{};
            if (::lstat(target.c_str(), &st) != 0 && errno == ENOENT) {
                if (::mkdir(target.c_str(), 0755) != 0 && errno != EEXIST) {
                    result.error = "cannot create directory " + target.string() + ": " + std::strerror(errno);
                    return result;
                }
            }
            ++result.directories_written;
            continue;
        }

        if (!detail::ensure_parent_dirs(destination, e.path, result.error)) return result;
        const fs::path target = destination / fs::path(e.path);
        int fd = ::open(target.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) {
            result.error = "cannot create file " + target.string() + ": " + std::strerror(errno);
            return result;
        }
        const uint8_t *bytes = data_base + e.data_offset;
        if (!detail::write_all_fd(fd, bytes, (size_t)e.size)) {
            const int saved = errno;
            ::close(fd);
            result.error = "cannot write file " + target.string() + ": " + std::strerror(saved);
            return result;
        }
        if (!detail::set_file_metadata_fd(fd, e.mode, e.mtime_sec, e.mtime_nsec)) {
            const int saved = errno;
            ::close(fd);
            result.error = "cannot restore metadata on " + target.string() + ": " + std::strerror(saved);
            return result;
        }
        if (::close(fd) != 0) {
            result.error = "cannot close file " + target.string() + ": " + std::strerror(errno);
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
        const fs::path target = destination / fs::path(e->path);
        if (!detail::set_path_metadata_nofollow(target, e->mode, e->mtime_sec, e->mtime_nsec)) {
            result.error = "cannot restore directory metadata on " + target.string() + ": " + std::strerror(errno);
            return result;
        }
    }

    result.ok = true;
    return result;
}

} // namespace pipr_solid
