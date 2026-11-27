// pipr v2 -- unified zero-dependency lossless archiver.
//
// One binary wraps the fast NCTR-Deflate/LZP engine (exp_lzpfinal.cpp), the
// deep NCTR-X/context-mixing engine (exp_fusion.cpp), reversible content
// filters, and solid multi-file directory archives in the self-describing
// PPR2 container.  The implementation is deliberately library-first: the two
// engine sources are included directly with PIPR_EMBEDDED_LIB so future engine
// improvements are inherited immediately without source duplication.
//
// PPR2 header (all multi-byte integers little-endian):
//   0   4   magic "PPR2"
//   4   1   container version (1, 2, or 3)
//   5   1   flags: bit0 solid, bit1 filters, bits2..3 backend, bit4 store lane,
//                 bit5 extended backend, bit6 filename metadata (version 3)
//   6   8   raw untransformed payload length
//   14  32  SHA-256 of raw untransformed payload
//   46  4   CRC-32 of raw untransformed payload
//   50  8   filtered payload length (backend input length)
//   58  8   filter metadata length
//   66  8   backend payload length
//   74  4   CRC-32 of bytes 0..73 plus filename metadata when present
//   78  ..  optional u8 filename length + UTF-8 filename bytes (version 3),
//           then filter metadata, then backend payload

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <initializer_list>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "pipr_filters.hpp"
#include "pipr_wrt.hpp"
#include "pipr_solid.hpp"
#include "pipr_zip.hpp"

#define PIPR_EMBEDDED_LIB 1
#include "exp_fusion.cpp"
#include "exp_lzpfinal.cpp"
#include "exp_fastcm.cpp"
#include "pipr_pcm.hpp"
#include "pipr_hutter.hpp"
#include "pipr_lcm.hpp"
#include "pipr_tcm.hpp"

namespace pipr_product {

namespace fs = std::filesystem;

static constexpr size_t HEADER_SIZE = 78;
static constexpr uint8_t FORMAT_VERSION = 1;
static constexpr uint8_t FORMAT_VERSION_LANES = 2;
static constexpr uint8_t FORMAT_VERSION_NAMES = 3;
static constexpr uint8_t FLAG_SOLID = 1u << 0;
static constexpr uint8_t FLAG_FILTERS = 1u << 1;
static constexpr uint8_t FLAG_STORE_LANE = 1u << 4;
static constexpr uint8_t FLAG_NAME = 1u << 6;
static constexpr size_t MAX_STORED_NAME_BYTES = 255;
// Backend ids 4..7 set this bit (same encoding as the swift branch, which uses 4).
static constexpr uint8_t FLAG_BACKEND_EXT = 1u << 5;
static constexpr unsigned BACKEND_SHIFT = 2;
static constexpr uint64_t MAX_STDIN_INPUT_BYTES = 256ull * 1024ull * 1024ull;

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

enum class Backend : uint8_t { Fast = 0, Balanced = 1, Ultra = 2, Turbo = 3, Swift = 4, Hutter = 5 };
enum class Mode : uint8_t { Fast = 0, Balanced = 1, Ultra = 2, Turbo = 3, Max = 4, Pcm = 5, Hutter = 6, Cmx = 7, Swift = 8, Auto = 9, Smallest = 10 };

struct ArchiveInfo {
    uint8_t container_version = FORMAT_VERSION;
    bool store_lane = false;
    bool solid = false;
    bool filters = false;
    Backend backend = Backend::Balanced;
    uint64_t raw_size = 0;
    uint64_t filtered_size = 0;
    uint64_t filter_meta_size = 0;
    uint64_t backend_size = 0;
    uint32_t raw_crc32 = 0;
    std::array<uint8_t, 32> raw_sha256{};
    std::string input_name;
    size_t payload_offset = 0;
    size_t metadata_offset = 0;
};

struct EncodedPayload {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> bytes;
    double seconds = 0.0;
    int backend = -1; // >= 0 when the encoder chose a backend other than the mode default
};

struct DecodedArchive {
    bool ok = false;
    std::string error;
    ArchiveInfo info;
    std::vector<uint8_t> raw;
    double seconds = 0.0;
};

struct CompressStats {
    bool solid = false;
    Mode mode = Mode::Balanced;
    bool filters = false;
    bool filter_fallback = false;
    Backend backend = Backend::Balanced;
    uint64_t raw_size = 0;
    uint64_t filtered_size = 0;
    uint64_t meta_size = 0;
    uint64_t archive_size = 0;
    double seconds = 0.0;
    int threads = 1;
    size_t file_count = 0;
    size_t directory_count = 0;
};

inline std::string stored_input_name(const fs::path &input) {
    std::error_code ec;
    fs::path p = fs::absolute(input, ec);
    if (ec) p = input;
    p = p.lexically_normal();
    if (p.filename().empty()) p = p.parent_path();
    return p.filename().string();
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

inline bool valid_stored_name(const std::string &name) {
    if (name.empty() || name.size() > MAX_STORED_NAME_BYTES || name == "." || name == ".." || !valid_utf8(name)) return false;
    return name.find('\0') == std::string::npos && name.find('/') == std::string::npos;
}

inline std::string cli_escape(const std::string &s) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const uint8_t c = (uint8_t)s[i];
        if (c < 0x20 || c == 0x7f) {
            out += "\\x";
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
            continue;
        }
        if (c == 0xe2 && i + 2 < s.size()) {
            const uint8_t c1 = (uint8_t)s[i + 1], c2 = (uint8_t)s[i + 2];
            const bool directional = c1 == 0x80 && c2 >= 0xaa && c2 <= 0xae;
            const bool isolate = c1 == 0x81 && c2 >= 0xa6 && c2 <= 0xa9;
            if (directional || isolate) {
                const unsigned cp = ((unsigned)(c & 0x0f) << 12) |
                                    ((unsigned)(c1 & 0x3f) << 6) | (unsigned)(c2 & 0x3f);
                out += "\\u";
                for (int shift = 12; shift >= 0; shift -= 4) out.push_back(hex[(cp >> shift) & 15]);
                i += 2;
                continue;
            }
        }
        if (c == '\\' || c == '"') out.push_back('\\');
        out.push_back((char)c);
    }
    return out;
}

inline void append_u32le(std::vector<uint8_t> &out, uint32_t v) {
    pipr_solid::append_u32(out, v);
}

inline void append_u64le(std::vector<uint8_t> &out, uint64_t v) {
    pipr_solid::append_u64(out, v);
}

inline uint32_t load_u32le(const uint8_t *p) noexcept {
    return pipr_solid::load_u32(p);
}

inline uint64_t load_u64le(const uint8_t *p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (i * 8);
    return v;
}

inline const char *backend_name(Backend b) noexcept {
    switch (b) {
        case Backend::Fast: return "fast";
        case Backend::Balanced: return "balanced";
        case Backend::Ultra: return "ultra";
        case Backend::Turbo: return "turbo";
        case Backend::Swift: return "swift";
        case Backend::Hutter: return "hutter";
    }
    return "unknown";
}

inline const char *mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Fast: return "fast";
        case Mode::Balanced: return "balanced";
        case Mode::Ultra: return "ultra";
        case Mode::Turbo: return "turbo";
        case Mode::Max: return "max";
        case Mode::Pcm: return "pcm";
        case Mode::Hutter: return "hutter";
        case Mode::Cmx: return "cmx";
        case Mode::Swift: return "swift";
        case Mode::Auto: return "auto";
        case Mode::Smallest: return "smallest";
    }
    return "unknown";
}

inline NeuralLaneConfig neural_config_for_mode(Mode mode) noexcept {
    NeuralLaneConfig ncfg;
    if (mode != Mode::Ultra && mode != Mode::Max) return ncfg;
    ncfg.mode = 12; // deep lane + ngram embeddings
    ncfg.hidden = 64;
    ncfg.hidden2 = 64;
    ncfg.dim = 16;
    ncfg.dim2 = 16;
    ncfg.bptt = 32;
    ncfg.surp_q4 = 4;
    ncfg.lr_x1000 = 6;
    ncfg.flags = 0xc7;
    ncfg.deep_core = 1 | 2 | (2 << 2);
    ncfg.deep_head = 1;
    ncfg.deep_embdim = 16;
    ncfg.deep_flags = 5;
    ncfg.deep_lr1 = 92;
    ncfg.deep_lr2 = 108;
    if (mode == Mode::Ultra) {
        ncfg.hidden2 = 32;
        ncfg.bptt = 24;
    } else {
        ncfg.hidden = 128;
        ncfg.hidden2 = 64;
        ncfg.bptt = 32;
        ncfg.deep_embdim = 32;
    }
    return ncfg;
}

inline const char *fusion_neural_name(const uint8_t *data, size_t size) noexcept {
    if (size >= 18 && std::memcmp(data, "PTCM", 4) == 0) return data[5] ? "tcm-lstm" : "tcm";
    if (size < 25 || std::memcmp(data, "PIPR", 4) != 0) return "none";
    const uint8_t flags = data[6];
    if ((flags & 8u) == 0) return "off";
    const uint8_t mode = data[16];
    const uint8_t hidden = data[17];
    const uint8_t hidden2 = data[24];
    if ((mode & 8u) == 0) return (mode & 3u) ? "shallow" : "off";
    if (hidden >= 128) return "max";
    if (hidden2 <= 32) return "ultra";
    return "deep";
}

inline Backend backend_for_mode(Mode mode) noexcept {
    switch (mode) {
        case Mode::Fast: return Backend::Fast;
        case Mode::Balanced: return Backend::Balanced;
        case Mode::Ultra: return Backend::Ultra;
        case Mode::Turbo: return Backend::Turbo;
        case Mode::Max: return Backend::Ultra;
        // PCM payloads carry their own "PCM1" magic; the turbo decoder dispatches on it.
        case Mode::Pcm: return Backend::Turbo;
        case Mode::Hutter: return Backend::Hutter;
        case Mode::Cmx: return Backend::Balanced;
        case Mode::Swift: return Backend::Swift;
        case Mode::Auto: return Backend::Balanced;
        case Mode::Smallest: return Backend::Balanced;
    }
    return Backend::Balanced;
}

inline int auto_threads(uint64_t raw_size, bool solid = false, Mode mode = Mode::Balanced) noexcept {
    // Neural-max blocks own large sparse fast-memory tables and recurrent
    // training state.  Keep the automatic policy single-threaded rather than
    // multiplying that state across independent block workers.
    if (mode == Mode::Max) return 1;
    if (mode == Mode::Swift) {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 1;
        return (int)std::min<unsigned>(8, hw);
    }
    if (mode == Mode::Pcm) {
        if (raw_size < 2ull * 1024ull * 1024ull) return 1;
        unsigned hwp = std::thread::hardware_concurrency();
        return (int)std::max<unsigned>(1, std::min<unsigned>(8, hwp));
    }
    if (mode == Mode::Hutter) {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 1;
        return (int)std::min<unsigned>(8, hw);
    }
    if (raw_size < 1536ull * 1024ull) return 1;
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    hw = std::min<unsigned>(8, hw);

    // Solid CM archives are deliberately conservative: splitting a few MiB of
    // extension-grouped files into independent blocks sacrifices far more
    // cross-file context than the parallelism repays.  Very large streams scale
    // gradually instead, still capped at 8 workers.
    if (solid && mode != Mode::Fast) {
        if (raw_size < 8ull * 1024ull * 1024ull) return 1;
        if (raw_size < 32ull * 1024ull * 1024ull) return (int)std::min<unsigned>(2, hw);
        if (raw_size < 96ull * 1024ull * 1024ull) return (int)std::min<unsigned>(4, hw);
        return (int)hw;
    }

    if (raw_size < 8ull * 1024ull * 1024ull) return (int)std::min<unsigned>(2, hw);
    if (raw_size < 32ull * 1024ull * 1024ull) return (int)std::min<unsigned>(4, hw);
    return (int)hw;
}

inline int auto_decode_threads() noexcept {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    return (int)std::min<unsigned>(8, hw);
}

inline bool read_file_streaming(const fs::path &path, std::vector<uint8_t> &out,
                                pipr_solid::Sha256 *sha, pipr_solid::Crc32 *crc,
                                std::string &error) {
    int flags = O_RDONLY | O_NOFOLLOW;
    int fd = -1;
    do {
        fd = ::open(path.c_str(), flags);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        error = errno == ELOOP ? "refusing to follow symlink input: " + path.string()
                               : "cannot open " + path.string();
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int saved = errno;
        ::close(fd);
        error = "cannot inspect " + path.string() + ": " + std::strerror(saved);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        error = "input is not a regular file: " + path.string();
        return false;
    }
    if ((uintmax_t)st.st_size <= (uintmax_t)std::numeric_limits<size_t>::max() - out.size()) {
        out.reserve(out.size() + (size_t)st.st_size);
    }
    std::array<uint8_t, 1024 * 1024> buf{};
    while (true) {
        const ssize_t got = ::read(fd, buf.data(), buf.size());
        if (got < 0) {
            if (errno == EINTR) continue;
            const int saved = errno;
            ::close(fd);
            error = "cannot read " + path.string() + ": " + std::strerror(saved);
            return false;
        }
        if (got == 0) break;
        out.insert(out.end(), buf.data(), buf.data() + got);
        if (sha) sha->update(buf.data(), (size_t)got);
        if (crc) crc->update(buf.data(), (size_t)got);
    }
    struct stat end_st {};
    if (::fstat(fd, &end_st) != 0 || end_st.st_size != st.st_size || end_st.st_ino != st.st_ino) {
        ::close(fd);
        error = "input changed while reading: " + path.string();
        return false;
    }
    ::close(fd);
    return true;
}

inline bool read_file(const fs::path &path, std::vector<uint8_t> &out, std::string &error) {
    return read_file_streaming(path, out, nullptr, nullptr, error);
}

inline bool write_all_to_fd(int fd, const uint8_t *data, size_t len,
                            std::string &error, const char *target) {
    while (len > 0) {
        const size_t chunk = std::min(len, (size_t)1024 * 1024);
        const ssize_t n = ::write(fd, data, chunk);
        if (n < 0) {
            if (errno == EINTR) continue;
            error = std::string("cannot write ") + target + ": " + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            error = std::string("cannot write ") + target + ": write returned zero bytes";
            return false;
        }
        data += (size_t)n;
        len -= (size_t)n;
    }
    return true;
}

inline bool write_stdout_bytes(const std::vector<uint8_t> &data, std::string &error) {
    return write_all_to_fd(STDOUT_FILENO, data.data(), data.size(), error, "stdout");
}

inline bool validate_output_target(const fs::path &path, bool force, std::string &error) {
    struct stat st {};
    if (::lstat(path.c_str(), &st) == 0) {
        if (S_ISLNK(st.st_mode)) {
            error = "refusing to overwrite symlink output: " + path.string();
            return false;
        }
        if (!S_ISREG(st.st_mode)) {
            error = "output exists and is not a regular file: " + path.string();
            return false;
        }
        if (!force) {
            error = "refusing to overwrite existing output " + path.string() + " (use -f/--force)";
            return false;
        }
        return true;
    }
    if (errno == ENOENT) return true;
    error = "cannot inspect output " + path.string() + ": " + std::strerror(errno);
    return false;
}

inline fs::path unique_output_path(const fs::path &path) {
    auto exists = [](const fs::path &p) {
        struct stat st {};
        return ::lstat(p.c_str(), &st) == 0;
    };
    if (!exists(path)) return path;
    const fs::path parent = path.parent_path();
    const std::string stem = path.stem().string();
    const std::string ext = path.extension().string();
    for (unsigned i = 2; i < 1000; ++i) {
        const fs::path candidate = parent / (stem + " " + std::to_string(i) + ext);
        if (!exists(candidate)) return candidate;
    }
    return path;
}

inline bool write_file(const fs::path &path, const std::vector<uint8_t> &data,
                       std::string &error, bool force = false) {
    if (!validate_output_target(path, force, error)) return false;

    fs::path parent = path.parent_path();
    if (parent.empty()) parent = ".";
    const std::string leaf = path.filename().string();
    if (leaf.empty()) {
        error = "cannot derive output filename: " + path.string();
        return false;
    }
    std::string temp_pattern = (parent / ("." + leaf + ".pipr-tmp.XXXXXX")).string();
    std::vector<char> temp_path(temp_pattern.begin(), temp_pattern.end());
    temp_path.push_back('\0');

    int fd = -1;
    do {
        fd = ::mkstemp(temp_path.data());
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        error = "cannot create temporary output beside " + path.string() + ": " + std::strerror(errno);
        return false;
    }
    const std::string temp_string(temp_path.data());
    auto cleanup = [&]() {
        if (fd >= 0) ::close(fd);
        ::unlink(temp_string.c_str());
    };

    mode_t output_mode = 0644;
    struct stat existing {};
    if (::lstat(path.c_str(), &existing) == 0 && S_ISREG(existing.st_mode)) output_mode = existing.st_mode & 0777;
    if (::fchmod(fd, output_mode) != 0) {
        const int saved = errno;
        cleanup();
        error = "cannot set temporary output permissions for " + path.string() + ": " + std::strerror(saved);
        return false;
    }
    if (!write_all_to_fd(fd, data.data(), data.size(), error, temp_string.c_str())) {
        cleanup();
        return false;
    }
    if (::fsync(fd) != 0) {
        const int saved = errno;
        cleanup();
        error = "cannot synchronize output " + path.string() + ": " + std::strerror(saved);
        return false;
    }
    if (::close(fd) != 0) {
        fd = -1;
        const int saved = errno;
        cleanup();
        error = "cannot finish writing " + path.string() + ": " + std::strerror(saved);
        return false;
    }
    fd = -1;

#if defined(__APPLE__)
    const int rename_rc = force ? ::rename(temp_string.c_str(), path.c_str())
                                : ::renamex_np(temp_string.c_str(), path.c_str(), RENAME_EXCL);
#else
    int rename_rc = -1;
    if (force) {
        rename_rc = ::rename(temp_string.c_str(), path.c_str());
    } else if (::link(temp_string.c_str(), path.c_str()) == 0) {
        if (::unlink(temp_string.c_str()) == 0) rename_rc = 0;
        else {
            const int saved = errno;
            ::unlink(path.c_str());
            errno = saved;
        }
    } else {
        errno = errno == EEXIST ? EEXIST : errno;
    }
#endif
    if (rename_rc != 0) {
        const int saved = errno;
        ::unlink(temp_string.c_str());
        if (!force && saved == EEXIST) {
            error = "refusing to overwrite existing output " + path.string() + " (use -f/--force)";
        } else {
            error = "cannot atomically install output " + path.string() + ": " + std::strerror(saved);
        }
        return false;
    }

    const std::string parent_string = parent.string();
    int dirfd = ::open(parent_string.c_str(), O_RDONLY);
    if (dirfd >= 0) {
        ::fsync(dirfd);
        ::close(dirfd);
    }
    return true;
}

inline bool read_stdin_bounded(std::vector<uint8_t> &out, std::string &error) {
    out.clear();
    std::array<uint8_t, 1024 * 1024> buf {};
    while (true) {
        const ssize_t n = ::read(STDIN_FILENO, buf.data(), buf.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            error = std::string("cannot read stdin: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) return true;
        if ((uint64_t)n > MAX_STDIN_INPUT_BYTES - (uint64_t)out.size()) {
            error = "stdin input exceeds " + std::to_string(MAX_STDIN_INPUT_BYTES / (1024 * 1024)) + " MiB limit";
            return false;
        }
        out.insert(out.end(), buf.data(), buf.data() + n);
    }
}

inline void hash_memory(const std::vector<uint8_t> &data,
                        std::array<uint8_t, 32> &sha_out, uint32_t &crc_out, bool allow_thread = false) {
    // SHA-256 is one serial chain; CRC-32 runs beside it on a second thread
    // for large buffers so the integrity pass costs max(SHA, CRC), not the sum.
    if (allow_thread && data.size() >= (size_t{4} << 20)) {
        std::thread crc_thread([&] { crc_out = pipr_solid::Crc32::compute(data.data(), data.size()); });
        sha_out = pipr_solid::Sha256::compute(data.data(), data.size());
        crc_thread.join();
        return;
    }
    pipr_solid::Sha256 sha;
    pipr_solid::Crc32 crc;
    constexpr size_t chunk = 1024 * 1024;
    for (size_t pos = 0; pos < data.size(); pos += chunk) {
        const size_t n = std::min(chunk, data.size() - pos);
        sha.update(data.data() + pos, n);
        crc.update(data.data() + pos, n);
    }
    if (data.empty()) {
        sha.update(nullptr, 0);
        crc.update(nullptr, 0);
    }
    sha_out = sha.final();
    crc_out = crc.value();
}

inline bool fast_gate_magic_at(const uint8_t *d, size_t n, size_t pos,
                               const void *magic, size_t len) noexcept {
    return pos <= n && len <= n - pos && std::memcmp(d + pos, magic, len) == 0;
}

inline bool fast_gate_plausible_tga(const uint8_t *d, size_t n) noexcept {
    if (n < 18) return false;
    const uint8_t idlen = d[0];
    const uint8_t cmaptype = d[1];
    const uint8_t type = d[2];
    const uint16_t cmap_len = (uint16_t)d[5] | ((uint16_t)d[6] << 8);
    const uint8_t entry_bits = d[7];
    const uint16_t width = (uint16_t)d[12] | ((uint16_t)d[13] << 8);
    const uint16_t height = (uint16_t)d[14] | ((uint16_t)d[15] << 8);
    const uint8_t bpp = d[16];
    if (cmaptype > 1 || (type != 2 && type != 3) || !width || !height || (d[17] & 0xc0) != 0) return false;
    uint64_t channels = 0;
    if (type == 2) {
        if (bpp == 24) channels = 3;
        else if (bpp == 32) channels = 4;
        else return false;
    } else {
        if (bpp != 8) return false;
        channels = 1;
    }
    uint64_t cmap_bytes = 0;
    if (cmaptype) {
        if (!cmap_len || (entry_bits != 15 && entry_bits != 16 && entry_bits != 24 && entry_bits != 32)) return false;
        cmap_bytes = (uint64_t)cmap_len * ((uint64_t)entry_bits + 7) / 8;
    } else if (cmap_len || entry_bits) {
        return false;
    }
    const uint64_t start = 18ull + idlen + cmap_bytes;
    const uint64_t pixels = (uint64_t)width * height;
    if (start > n || pixels > (UINT64_MAX - start) / channels) return false;
    const uint64_t payload = pixels * channels;
    const uint64_t tail = n - start;
    return tail == payload || tail == payload + 26;
}

inline bool fast_gate_header_signal(const uint8_t *d, size_t n) noexcept {
    static constexpr uint8_t pdf[] = {'%', 'P', 'D', 'F', '-'};
    static constexpr uint8_t riff[] = {'R', 'I', 'F', 'F'};
    static constexpr uint8_t form[] = {'F', 'O', 'R', 'M'};
    static constexpr uint8_t jpeg[] = {0xff, 0xd8, 0xff};
    static constexpr uint8_t bmp[] = {'B', 'M'};
    static constexpr uint8_t tiff_le[] = {'I', 'I', 42, 0};
    static constexpr uint8_t tiff_be[] = {'M', 'M', 0, 42};
    static constexpr uint8_t ppm[] = {'P', '6'};
    static constexpr uint8_t pgm[] = {'P', '5'};
    static constexpr uint8_t gif87[] = {'G', 'I', 'F', '8', '7', 'a'};
    static constexpr uint8_t gif89[] = {'G', 'I', 'F', '8', '9', 'a'};
    static constexpr uint8_t ustar[] = {'u', 's', 't', 'a', 'r'};
    static constexpr uint8_t elf[] = {0x7f, 'E', 'L', 'F'};
    static constexpr uint8_t mz[] = {'M', 'Z'};
    static constexpr uint8_t macho_magic[][4] = {
        {0xfe, 0xed, 0xfa, 0xce}, {0xfe, 0xed, 0xfa, 0xcf},
        {0xce, 0xfa, 0xed, 0xfe}, {0xcf, 0xfa, 0xed, 0xfe},
        {0xca, 0xfe, 0xba, 0xbe}, {0xbe, 0xba, 0xfe, 0xca}
    };
    if (fast_gate_magic_at(d, n, 0, pdf, sizeof(pdf)) ||
        fast_gate_magic_at(d, n, 0, riff, sizeof(riff)) ||
        fast_gate_magic_at(d, n, 0, form, sizeof(form)) ||
        fast_gate_magic_at(d, n, 0, jpeg, sizeof(jpeg)) ||
        fast_gate_magic_at(d, n, 0, bmp, sizeof(bmp)) ||
        fast_gate_magic_at(d, n, 0, tiff_le, sizeof(tiff_le)) ||
        fast_gate_magic_at(d, n, 0, tiff_be, sizeof(tiff_be)) ||
        fast_gate_magic_at(d, n, 0, ppm, sizeof(ppm)) ||
        fast_gate_magic_at(d, n, 0, pgm, sizeof(pgm)) ||
        fast_gate_magic_at(d, n, 0, gif87, sizeof(gif87)) ||
        fast_gate_magic_at(d, n, 0, gif89, sizeof(gif89)) ||
        fast_gate_magic_at(d, n, 257, ustar, sizeof(ustar)) ||
        fast_gate_magic_at(d, n, 0, elf, sizeof(elf)) ||
        fast_gate_magic_at(d, n, 0, mz, sizeof(mz)) ||
        fast_gate_plausible_tga(d, n)) return true;
    for (const auto &magic : macho_magic) {
        if (fast_gate_magic_at(d, n, 0, magic, sizeof(magic))) return true;
    }
    size_t pos = 0;
    if (n >= 3 && d[0] == 0xef && d[1] == 0xbb && d[2] == 0xbf) pos = 3;
    while (pos < n && (d[pos] == ' ' || d[pos] == '\t' || d[pos] == '\r' || d[pos] == '\n')) ++pos;
    return pos < n && (d[pos] == '{' || d[pos] == '[');
}

inline bool fast_gate_b64_char(uint8_t c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '+' || c == '/' || c == '-' || c == '_';
}

inline bool fast_gate_hex_char(uint8_t c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline bool fast_gate_csv_sample(const uint8_t *d, size_t n) noexcept {
    for (uint8_t delim : {(uint8_t)',', (uint8_t)'\t'}) {
        size_t pos = 0;
        size_t lines = 0;
        size_t histogram[65]{};
        while (pos < n && lines < 40) {
            const size_t start = pos;
            while (pos < n && d[pos] != '\n') ++pos;
            size_t end = pos;
            if (pos < n) ++pos;
            if (end > start && d[end - 1] == '\r') --end;
            if (end == start) continue;
            ++lines;
            size_t nd = 0;
            bool quotes = false;
            for (size_t i = start; i < end; ++i) {
                quotes ^= d[i] == '"';
                if (!quotes && d[i] == delim) ++nd;
            }
            if (nd && nd <= 64) ++histogram[nd];
        }
        size_t matching = 0;
        for (size_t nd = 1; nd <= 64; ++nd) matching = std::max(matching, histogram[nd]);
        if (lines >= 6 && matching >= 6 && matching * 10 >= lines * 9) return true;
    }
    return false;
}

inline bool fast_gate_sample_media_magic(const uint8_t *d, size_t n) noexcept {
    if (n < 4) return false;
    for (size_t i = 0; i + 4 <= n; ++i) {
        if (d[i] == 0xff && d[i + 1] == 0xd8 && d[i + 2] == 0xff) return true;
        if (d[i] == 0x7f && d[i + 1] == 'E' && d[i + 2] == 'L' && d[i + 3] == 'F') return true;
        if ((d[i] == 0xfe && d[i + 1] == 0xed && d[i + 2] == 0xfa && (d[i + 3] == 0xce || d[i + 3] == 0xcf)) ||
            ((d[i] == 0xce || d[i] == 0xcf) && d[i + 1] == 0xfa && d[i + 2] == 0xed && d[i + 3] == 0xfe) ||
            (d[i] == 0xca && d[i + 1] == 0xfe && d[i + 2] == 0xba && d[i + 3] == 0xbe) ||
            (d[i] == 0xbe && d[i + 1] == 0xba && d[i + 2] == 0xfe && d[i + 3] == 0xca)) return true;
        if (i + 12 <= n && d[i] == 'R' && d[i + 1] == 'I' && d[i + 2] == 'F' && d[i + 3] == 'F' &&
            d[i + 8] == 'W' && d[i + 9] == 'A' && d[i + 10] == 'V' && d[i + 11] == 'E') return true;
        if (i + 12 <= n && d[i] == 'F' && d[i + 1] == 'O' && d[i + 2] == 'R' && d[i + 3] == 'M' &&
            d[i + 8] == 'A' && d[i + 9] == 'I' && d[i + 10] == 'F' &&
            (d[i + 11] == 'F' || d[i + 11] == 'C')) return true;
    }
    return false;
}

inline bool fast_gate_sample_signal(const uint8_t *d, size_t n) noexcept {
    size_t b64_run = 0;
    size_t hex_run = 0;
    size_t b64_longest = 0;
    size_t hex_longest = 0;
    size_t b64_plausible = 0;
    size_t hex_plausible = 0;
    size_t csv_samples = 0;
    bool media = false;
    constexpr size_t sample_count = 8;
    constexpr size_t sample_len = 8192;
    size_t sampled = 0;
    for (size_t si = 0; si < sample_count; ++si) {
        const size_t len = std::min(sample_len, n);
        const size_t pos = n <= len ? 0 : ((n - len) * si) / (sample_count - 1);
        const uint8_t *s = d + pos;
        csv_samples += fast_gate_csv_sample(s, len) ? 1 : 0;
        media = media || fast_gate_sample_media_magic(s, len);
        sampled += len;
        for (size_t i = 0; i < len; ++i) {
            const uint8_t c = s[i];
            if (fast_gate_b64_char(c)) {
                ++b64_run;
            } else {
                b64_longest = std::max(b64_longest, b64_run);
                if (b64_run >= 48) b64_plausible += b64_run;
                b64_run = 0;
            }
            if (fast_gate_hex_char(c)) {
                ++hex_run;
            } else {
                hex_longest = std::max(hex_longest, hex_run);
                if (hex_run >= 48) hex_plausible += hex_run;
                hex_run = 0;
            }
        }
        b64_longest = std::max(b64_longest, b64_run);
        hex_longest = std::max(hex_longest, hex_run);
        if (b64_run >= 48) b64_plausible += b64_run;
        if (hex_run >= 48) hex_plausible += hex_run;
        b64_run = hex_run = 0;
    }
    const size_t encoded_threshold = sampled / 20;
    return csv_samples >= 4 || media || b64_longest >= 256 || hex_longest >= 256 ||
           b64_plausible >= encoded_threshold || hex_plausible >= encoded_threshold;
}

inline bool fast_large_filter_gate(const uint8_t *data, size_t size) noexcept {
    if (!data || size < 4u * 1024u * 1024u) return true;
    if (fast_gate_header_signal(data, size)) return true;
    return fast_gate_sample_signal(data, size);
}

inline bool stage_timing_enabled() {
    static const bool on = std::getenv("PIPR_BWT_TIMING") != nullptr;
    return on;
}

struct StageTimer {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void mark(const char *what) {
        const auto now = std::chrono::steady_clock::now();
        if (stage_timing_enabled())
            std::fprintf(stderr, "[stage] %s %.3fs\n", what, std::chrono::duration<double>(now - t).count());
        t = now;
    }
};

inline EncodedPayload encode_store_backend(Mode mode, const std::vector<uint8_t> &input) {
    EncodedPayload out;
    if (mode == Mode::Swift) {
        out.bytes = pipr_lcm::store(input.data(), input.size());
        out.ok = true;
        return out;
    }
    if (mode == Mode::Pcm) {
        out.bytes = pipr_pcm::compress_stored(input.data(), input.size());
        out.ok = true;
        return out;
    }
    if (mode == Mode::Hutter) {
        out.bytes.reserve(input.size() + 16);
        out.bytes.insert(out.bytes.end(), {'H', '5', '0', 'A', 1, 0, 0, 0});
        pipr_hutter::put64(out.bytes, input.size());
    } else if (mode == Mode::Fast) {
        out.bytes.reserve(input.size() + 16);
        out.bytes.insert(out.bytes.end(), {'E', 'Z', 4, 0});
        pipr_solid::append_uvar(out.bytes, input.size());
        pipr_solid::append_uvar(out.bytes, 1);
        pipr_solid::append_uvar(out.bytes, input.size());
        out.bytes.push_back(1);
    } else {
        if (input.size() > UINT32_MAX) {
            out.error = "store block too large";
            return out;
        }
        out.bytes.reserve(input.size() + 32);
        const uint32_t magic = 0x52504950u;
        for (int i = 0; i < 4; ++i) out.bytes.push_back((uint8_t)(magic >> (8 * i)));
        out.bytes.push_back(5);
        out.bytes.push_back((mode == Mode::Ultra || mode == Mode::Max) ? 2 : 0);
        out.bytes.push_back(0);
        out.bytes.push_back(0x77);
        for (int i = 0; i < 8; ++i) out.bytes.push_back((uint8_t)(input.size() >> (8 * i)));
        for (int i = 0; i < 4; ++i) out.bytes.push_back((uint8_t)(1u >> (8 * i)));
        const uint32_t n = (uint32_t)input.size();
        for (int i = 0; i < 4; ++i) out.bytes.push_back((uint8_t)(n >> (8 * i)));
        for (int i = 0; i < 4; ++i) out.bytes.push_back((uint8_t)(n >> (8 * i)));
        out.bytes.push_back(1);
    }
    out.bytes.insert(out.bytes.end(), input.begin(), input.end());
    out.ok = true;
    return out;
}

// Cheap text test for swift routing: share of printable/UTF-8 bytes in a sample.
inline bool swift_looks_like_text(const std::vector<uint8_t> &in) noexcept {
    if (in.empty()) return true;
    const size_t n = std::min<size_t>(in.size(), 1u << 16);
    const size_t stride = std::max<size_t>(1, in.size() / n);
    size_t texty = 0, seen = 0;
    for (size_t i = 0; i < in.size() && seen < n; i += stride, ++seen) {
        const uint8_t c = in[i];
        if ((c >= 32 && c < 127) || c == '\n' || c == '\r' || c == '\t' || c >= 0x80) ++texty;
    }
    return texty * 100 >= seen * 97;
}


struct InputProfile {
    bool text = false;
    bool compressed_container = false;
    bool tar = false;
    double entropy = 0.0;
    double probe_ratio = 1.0;
};

inline bool has_magic(const std::vector<uint8_t> &v, const std::initializer_list<uint8_t> magic) noexcept {
    return v.size() >= magic.size() && std::equal(magic.begin(), magic.end(), v.begin());
}

inline std::vector<uint8_t> distributed_probe(const std::vector<uint8_t> &raw, size_t probe_len) {
    constexpr size_t kPieces = 4;
    probe_len = std::min(raw.size(), probe_len);
    std::vector<uint8_t> probe;
    probe.reserve(probe_len);
    if (raw.size() <= probe_len) {
        probe.assign(raw.begin(), raw.end());
    } else {
        const size_t piece = probe_len / kPieces;
        for (size_t i = 0; i < kPieces; ++i) {
            const size_t pos = raw.size() <= piece ? 0 : ((raw.size() - piece) * i) / (kPieces - 1);
            probe.insert(probe.end(), raw.begin() + (ptrdiff_t)pos, raw.begin() + (ptrdiff_t)(pos + piece));
        }
    }
    return probe;
}

inline InputProfile profile_input(const std::vector<uint8_t> &raw) {
    InputProfile p;
    if (raw.empty()) return p;
    p.text = pipr_tcm::text_like(raw.data(), raw.size()) || swift_looks_like_text(raw);
    p.tar = raw.size() > 512 && std::memcmp(raw.data() + 257, "ustar", 5) == 0;
    p.compressed_container =
        has_magic(raw, {0x1f, 0x8b}) || has_magic(raw, {'P', 'K', 3, 4}) ||
        has_magic(raw, {0xfd, '7', 'z', 'X', 'Z', 0}) || has_magic(raw, {0x28, 0xb5, 0x2f, 0xfd}) ||
        has_magic(raw, {'7', 'z', 0xbc, 0xaf, 0x27, 0x1c}) || has_magic(raw, {0xff, 0xd8, 0xff}) ||
        has_magic(raw, {0x89, 'P', 'N', 'G'}) || has_magic(raw, {'f', 't', 'y', 'p'}) ||
        (raw.size() > 12 && std::memcmp(raw.data() + 4, "ftyp", 4) == 0) ||
        has_magic(raw, {'R', 'I', 'F', 'F'}) || has_magic(raw, {'P', 'P', 'R', '2'});

    constexpr size_t kProbeBytes = 256u * 1024u;
    std::vector<uint8_t> probe = distributed_probe(raw, kProbeBytes);
    if (!probe.empty()) {
        std::array<uint64_t, 256> freq{};
        for (uint8_t c : probe) ++freq[c];
        for (uint64_t n : freq) {
            if (!n) continue;
            const double q = (double)n / (double)probe.size();
            p.entropy -= q * std::log2(q);
        }
        pipr_lzp::CompressResult r = pipr_lzp::compress_buffer(probe.data(), probe.size(), 1, 0);
        if (r.ok) p.probe_ratio = (double)r.archive.size() / (double)probe.size();
    }
    return p;
}

inline const char *auto_route_debug_name(Mode mode) noexcept { return mode_name(mode); }

inline Mode resolve_user_mode(Mode requested, const std::vector<uint8_t> &raw) {
    if (requested != Mode::Auto && requested != Mode::Smallest) return requested;
    if (raw.empty()) return Mode::Fast;
    const InputProfile p = profile_input(raw);
    const bool incompressible = p.probe_ratio > 0.92 || (p.compressed_container && p.probe_ratio > 0.80);
    const bool compressible = p.probe_ratio < 0.88;
    constexpr size_t MiB = 1024u * 1024u;

    if (p.text) {
        if (requested == Mode::Smallest) return raw.size() <= 2u * MiB ? Mode::Max : Mode::Swift;
        return raw.size() < 128u * 1024u ? Mode::Cmx : Mode::Swift;
    }
    if (incompressible) return Mode::Fast;

    if (requested == Mode::Smallest) {
        if (raw.size() <= 64u * MiB && compressible) return Mode::Balanced;
        return Mode::Fast;
    }

    // Automatic is deliberately a time-aware middle policy: use the lean CM
    // pipeline where its ratio advantage is large, use turbo for moderately
    // compressible small inputs, and fall back to the fast engine for large or
    // weakly compressible data.
    if (compressible && raw.size() <= 8u * MiB) {
        if (raw.size() >= 512u * 1024u) {
            std::vector<uint8_t> probe = distributed_probe(raw, 32u * 1024u);
            pipr_fastcm::CompressResult turbo_probe;
            const bool turbo_ok = pipr_fastcm::compress_memory(probe.data(), probe.size(), 1, turbo_probe);
            if (turbo_ok) {
                const double fast_size = p.probe_ratio * (double)probe.size();
                const double turbo_size = (double)turbo_probe.data.size();
                if ((fast_size - turbo_size) < fast_size * 0.01) return Mode::Fast;
            }
        }
        return Mode::Turbo;
    }
    return Mode::Fast;
}

inline EncodedPayload encode_backend(Mode mode, const std::vector<uint8_t> &input, int threads) {
    EncodedPayload out;
    try {
        if (mode == Mode::Swift) {
            const auto t0 = std::chrono::steady_clock::now();
            pipr_lcm::Params prm;
            prm.lanes = std::max(1, std::min(64, threads));
            out.bytes = pipr_lcm::compress(input.data(), input.size(), prm);
            if (!swift_looks_like_text(input)) {
                pipr_lzp::CompressResult r = pipr_lzp::compress_buffer(input.data(), input.size(), threads, 0);
                if (r.ok && r.archive.size() < out.bytes.size()) {
                    out.bytes = std::move(r.archive);
                    out.backend = (int)Backend::Fast;
                }
            }
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else if (mode == Mode::Fast) {
            pipr_lzp::CompressResult r = pipr_lzp::compress_buffer(input.data(), input.size(), threads, 0);
            if (!r.ok) {
                out.error = r.error.empty() ? "fast backend compression failed" : r.error;
                return out;
            }
            out.bytes = std::move(r.archive);
            out.seconds = r.total_seconds;
        } else if (mode == Mode::Pcm) {
            auto t0 = std::chrono::steady_clock::now();
            out.bytes = pipr_pcm::compress(input.data(), input.size(), std::max(1, threads));
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else if (mode == Mode::Hutter) {
            const auto t0 = std::chrono::steady_clock::now();
            pipr_hutter::Options hopt;
            hopt.lanes = 8;  // fixed: the archive does not depend on the thread count
            hopt.threads = threads;
            if (!pipr_hutter::compress(input.data(), input.size(), hopt, out.bytes)) {
                out.error = "hutter backend compression failed";
                return out;
            }
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else if (mode == Mode::Turbo) {
            pipr_fastcm::CompressResult r;
            if (!pipr_fastcm::compress_memory(input.data(), input.size(), threads, r)) {
                out.error = "turbo backend compression failed";
                return out;
            }
            out.bytes = std::move(r.data);
            out.seconds = r.seconds;
        } else if (mode == Mode::Max && pipr_tcm::text_like(input.data(), input.size()) &&
                   input.size() <= 0xFFFFFFFFull) {
            // Record-class text model: hashed bit-history context maps, word/line/
            // nesting contexts, online LSTM and a three-layer gated mixer.
            const auto t0 = std::chrono::steady_clock::now();
            out.bytes = pipr_tcm::container_compress(input.data(), input.size());
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else {
            pipr_fusion::XfmConfig cfg;
            const int level = mode == Mode::Ultra ? 2 : (mode == Mode::Cmx ? pipr_fusion::CMX_LEVEL : 0);
            const NeuralLaneConfig ncfg = neural_config_for_mode(mode);
            pipr_fusion::CompressResult r = pipr_fusion::compress_buffer(
                input.data(), input.size(), threads, level, 0, cfg, mode == Mode::Cmx ? 0 : -1,
                pipr_fusion::SeedMode::Full, 2, ncfg);
            if (!r.ok) {
                out.error = r.error.empty() ? "fusion backend compression failed" : r.error;
                return out;
            }
            out.bytes = std::move(r.archive);
            out.seconds = r.total_seconds;
        }
        out.ok = true;
    } catch (const std::exception &e) {
        out.error = std::string("backend compression exception: ") + e.what();
    } catch (...) {
        out.error = "unknown backend compression exception";
    }
    return out;
}

inline EncodedPayload decode_backend(Backend backend, const uint8_t *data, size_t size, int threads) {
    EncodedPayload out;
    try {
        if (backend == Backend::Swift) {
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            if (!pipr_lcm::decompress(data, size, out.bytes, err, threads)) {
                out.error = err.empty() ? "swift backend decompression failed" : err;
                return out;
            }
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else if (backend == Backend::Fast) {
            pipr_lzp::DecompressResult r = pipr_lzp::decompress_buffer(data, size, threads);
            if (!r.ok) {
                out.error = r.error.empty() ? "fast backend decompression failed" : r.error;
                return out;
            }
            out.bytes = std::move(r.data);
            out.seconds = r.total_seconds;
        } else if (backend == Backend::Turbo && pipr_pcm::is_pcm(data, size)) {
            auto t0 = std::chrono::steady_clock::now();
            out.bytes = pipr_pcm::decompress(data, size);
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else if (backend == Backend::Hutter) {
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            if (!pipr_hutter::decompress(data, size, threads, out.bytes, err)) {
                out.error = err.empty() ? "hutter backend decompression failed" : err;
                return out;
            }
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else if (backend == Backend::Turbo) {
            pipr_fastcm::DecompressResult r;
            if (!pipr_fastcm::decompress_memory(data, size, threads, r)) {
                out.error = "turbo backend decompression failed";
                return out;
            }
            out.bytes = std::move(r.data);
            out.seconds = r.seconds;
        } else {
            if (pipr_tcm::is_container(data, size)) {
                const auto t0 = std::chrono::steady_clock::now();
                std::string err;
                if (!pipr_tcm::container_decompress(data, size, out.bytes, err)) {
                    out.error = "tcm backend decompression failed: " + err;
                    return out;
                }
                out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                out.ok = true;
                return out;
            }
            pipr_fusion::DecompressResult r = pipr_fusion::decompress_buffer(data, size, threads);
            if (!r.ok) {
                out.error = r.error.empty() ? "fusion backend decompression failed" : r.error;
                return out;
            }
            out.bytes = std::move(r.data);
            out.seconds = r.total_seconds;
        }
        out.ok = true;
    } catch (const std::exception &e) {
        out.error = std::string("backend decompression exception: ") + e.what();
    } catch (...) {
        out.error = "unknown backend decompression exception";
    }
    return out;
}

inline bool parse_header(const std::vector<uint8_t> &archive, ArchiveInfo &info, std::string &error) {
    if (archive.size() < HEADER_SIZE) {
        error = "truncated PPR2 header";
        return false;
    }
    const uint8_t *h = archive.data();
    if (h[0] != 'P' || h[1] != 'P' || h[2] != 'R' || h[3] != '2') {
        error = "invalid archive magic (not a PPR2 archive)";
        return false;
    }
    if (h[4] != FORMAT_VERSION && h[4] != FORMAT_VERSION_LANES && h[4] != FORMAT_VERSION_NAMES) {
        error = "unsupported PPR2 container version";
        return false;
    }
    info.container_version = h[4];
    const uint8_t flags = h[5];
    if ((flags & 0x80u) != 0 || (info.container_version == FORMAT_VERSION && (flags & FLAG_STORE_LANE) != 0) ||
        ((flags & FLAG_NAME) != 0 && info.container_version != FORMAT_VERSION_NAMES)) {
        error = "unsupported PPR2 flag bits";
        return false;
    }
    const unsigned backend_bits = ((flags >> BACKEND_SHIFT) & 3u) | ((flags & FLAG_BACKEND_EXT) ? 4u : 0u);
    if (backend_bits > 5) {
        error = "unsupported PPR2 backend id";
        return false;
    }

    size_t variable_header_size = 0;
    if ((flags & FLAG_NAME) != 0) {
        if (archive.size() < HEADER_SIZE + 1) {
            error = "truncated PPR2 filename metadata";
            return false;
        }
        const size_t name_size = h[HEADER_SIZE];
        if (name_size == 0) {
            error = "empty PPR2 filename metadata";
            return false;
        }
        if (archive.size() < HEADER_SIZE + 1 + name_size) {
            error = "truncated PPR2 filename metadata";
            return false;
        }
        info.input_name.assign((const char *)h + HEADER_SIZE + 1, name_size);
        if (!valid_stored_name(info.input_name)) {
            error = "unsafe or invalid PPR2 filename metadata";
            return false;
        }
        variable_header_size = 1 + name_size;
    }

    pipr_solid::Crc32 header_crc_builder;
    header_crc_builder.update(h, 74);
    if (variable_header_size != 0) header_crc_builder.update(h + HEADER_SIZE, variable_header_size);
    const uint32_t header_crc = load_u32le(h + 74);
    if (header_crc != header_crc_builder.value()) {
        error = "PPR2 header CRC-32 mismatch";
        return false;
    }

    info.solid = (flags & FLAG_SOLID) != 0;
    info.filters = (flags & FLAG_FILTERS) != 0;
    info.store_lane = (flags & FLAG_STORE_LANE) != 0;
    info.backend = (Backend)backend_bits;
    info.raw_size = load_u64le(h + 6);
    std::copy_n(h + 14, 32, info.raw_sha256.begin());
    info.raw_crc32 = load_u32le(h + 46);
    info.filtered_size = load_u64le(h + 50);
    info.filter_meta_size = load_u64le(h + 58);
    info.backend_size = load_u64le(h + 66);

    if (!info.filters && info.filter_meta_size != 0) {
        error = "filter metadata present although filter flag is clear";
        return false;
    }
    if (info.filters && info.filter_meta_size == 0) {
        error = "filter flag set with empty metadata";
        return false;
    }
    if (info.store_lane && (!info.solid || info.filters)) {
        error = "store-lane flag requires an otherwise unfiltered solid archive";
        return false;
    }
    if (info.raw_size > (uint64_t)SIZE_MAX || info.filtered_size > (uint64_t)SIZE_MAX ||
        info.filter_meta_size > (uint64_t)SIZE_MAX || info.backend_size > (uint64_t)SIZE_MAX) {
        error = "archive size does not fit in memory";
        return false;
    }
    if (info.filter_meta_size > archive.size() || info.backend_size > archive.size()) {
        error = "corrupt archive component sizes";
        return false;
    }
    const uint64_t fixed_header_size = (uint64_t)HEADER_SIZE + (uint64_t)variable_header_size;
    if (info.filter_meta_size > UINT64_MAX - fixed_header_size ||
        info.backend_size > UINT64_MAX - fixed_header_size - info.filter_meta_size) {
        error = "archive component sizes overflow";
        return false;
    }
    const uint64_t expected = fixed_header_size + info.filter_meta_size + info.backend_size;
    if (info.store_lane) {
        if (expected > archive.size()) {
            error = "truncated PPR2 payload";
            return false;
        }
    } else if (expected != archive.size()) {
        error = expected < archive.size() ? "trailing bytes after PPR2 payload" : "truncated PPR2 payload";
        return false;
    }
    if (!info.filters && info.filtered_size != info.raw_size) {
        error = "unfiltered archive size mismatch";
        return false;
    }
    info.metadata_offset = (size_t)fixed_header_size;
    info.payload_offset = (size_t)fixed_header_size + (size_t)info.filter_meta_size;
    return true;
}

inline std::vector<uint8_t> make_header(const ArchiveInfo &info) {
    std::vector<uint8_t> h;
    h.reserve(HEADER_SIZE + (info.input_name.empty() ? 0 : 1 + info.input_name.size()));
    h.insert(h.end(), {'P', 'P', 'R', '2'});
    h.push_back(info.container_version);
    uint8_t flags = 0;
    if (info.solid) flags |= FLAG_SOLID;
    if (info.filters) flags |= FLAG_FILTERS;
    if (info.store_lane) flags |= FLAG_STORE_LANE;
    if (!info.input_name.empty()) flags |= FLAG_NAME;
    flags |= (uint8_t)(((uint8_t)info.backend & 3u) << BACKEND_SHIFT);
    if ((uint8_t)info.backend & 4u) flags |= FLAG_BACKEND_EXT;
    h.push_back(flags);
    append_u64le(h, info.raw_size);
    h.insert(h.end(), info.raw_sha256.begin(), info.raw_sha256.end());
    append_u32le(h, info.raw_crc32);
    append_u64le(h, info.filtered_size);
    append_u64le(h, info.filter_meta_size);
    append_u64le(h, info.backend_size);
    pipr_solid::Crc32 crc;
    crc.update(h.data(), h.size());
    if (!info.input_name.empty()) {
        const uint8_t name_size = (uint8_t)info.input_name.size();
        crc.update(&name_size, 1);
        crc.update((const uint8_t *)info.input_name.data(), info.input_name.size());
    }
    append_u32le(h, crc.value());
    if (!info.input_name.empty()) {
        h.push_back((uint8_t)info.input_name.size());
        h.insert(h.end(), info.input_name.begin(), info.input_name.end());
    }
    return h;
}

inline DecodedArchive decode_archive(const std::vector<uint8_t> &archive, int threads) {
    DecodedArchive out;
    auto t0 = std::chrono::steady_clock::now();
    if (!parse_header(archive, out.info, out.error)) return out;

    const uint8_t *meta = archive.data() + out.info.metadata_offset;
    const uint8_t *payload = archive.data() + out.info.payload_offset;
    StageTimer dtt;
    EncodedPayload decoded = decode_backend(out.info.backend, payload, (size_t)out.info.backend_size, threads);
    dtt.mark("dec-backend");
    if (!decoded.ok) {
        out.error = decoded.error;
        return out;
    }
    const size_t stored_lane_size = archive.size() - out.info.payload_offset - (size_t)out.info.backend_size;
    if (!out.info.store_lane && decoded.bytes.size() != out.info.filtered_size) {
        out.error = "backend output length does not match PPR2 header";
        return out;
    }
    if (out.info.store_lane) {
        if ((uint64_t)stored_lane_size > out.info.filtered_size ||
            decoded.bytes.size() != (size_t)(out.info.filtered_size - stored_lane_size)) {
            out.error = "split solid lane lengths do not match PPR2 header";
            return out;
        }
        const uint8_t *lane = archive.data() + out.info.payload_offset + (size_t)out.info.backend_size;
        decoded.bytes.insert(decoded.bytes.end(), lane, lane + stored_lane_size);
    }

    std::vector<uint8_t> raw;
    if (out.info.filters && out.info.filter_meta_size == 4 && std::memcmp(meta, "WRTF", 4) == 0) {
        if (!pipr_wrt::inverse(decoded.bytes, raw, std::max(1, threads))) {
            out.error = "WRT text transform inversion failed";
            return out;
        }
        dtt.mark("dec-wrt-inverse");
    } else if (out.info.filters) {
        if (!pipr_filters::invert(decoded.bytes.data(), decoded.bytes.size(), meta,
                                  (size_t)out.info.filter_meta_size, raw)) {
            out.error = "reversible filter inversion failed";
            return out;
        }
    } else {
        raw = std::move(decoded.bytes);
    }
    if (raw.size() != out.info.raw_size) {
        out.error = "raw payload length does not match PPR2 header";
        return out;
    }

    std::array<uint8_t, 32> sha{};
    uint32_t crc = 0;
    hash_memory(raw, sha, crc, threads > 1);
    dtt.mark("dec-hash");
    if (crc != out.info.raw_crc32) {
        out.error = "CRC-32 mismatch: archive integrity check failed";
        return out;
    }
    if (sha != out.info.raw_sha256) {
        out.error = "SHA-256 mismatch: archive integrity check failed";
        return out;
    }

    out.raw = std::move(raw);
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out.ok = true;
    return out;
}

inline bool path_is_regular_file_no_symlink(const fs::path &path, bool &is_file, bool &is_dir,
                                            std::string &error) {
    std::error_code ec;
    fs::file_status st = fs::symlink_status(path, ec);
    if (ec) {
        error = "cannot inspect input " + path.string() + ": " + ec.message();
        return false;
    }
    if (fs::is_symlink(st)) {
        error = "symlink input is not supported: " + path.string();
        return false;
    }
    is_file = fs::is_regular_file(st);
    is_dir = fs::is_directory(st);
    if (!is_file && !is_dir) {
        error = "input is neither a regular file nor a directory: " + path.string();
        return false;
    }
    return true;
}

inline bool compress_raw_stream(const std::vector<uint8_t> &raw, bool solid, Mode mode,
                                int threads, bool enable_filters, uint64_t bypass_size,
                                std::vector<uint8_t> &archive_out, CompressStats &stats,
                                std::string &error,
                                const std::array<uint8_t, 32> *precomputed_sha = nullptr,
                                const uint32_t *precomputed_crc = nullptr,
                                const std::string *input_name = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    stats.solid = solid;
    stats.mode = mode;
    stats.backend = backend_for_mode(mode);
    stats.raw_size = raw.size();
    stats.threads = threads;

    ArchiveInfo info;
    if (input_name && !input_name->empty() && valid_stored_name(*input_name)) {
        info.input_name = *input_name;
    }
    info.solid = solid;
    info.backend = stats.backend;
    if ((uint8_t)info.backend >= 4u) info.container_version = FORMAT_VERSION_LANES;
    info.raw_size = raw.size();
    if (precomputed_sha && precomputed_crc) {
        info.raw_sha256 = *precomputed_sha;
        info.raw_crc32 = *precomputed_crc;
    } else {
        hash_memory(raw, info.raw_sha256, info.raw_crc32);
    }
    StageTimer stt;
    stt.mark("enc-hash");

    std::vector<uint8_t> engine_input;
    const std::vector<uint8_t> *engine_data = &raw;
    std::vector<uint8_t> filter_meta;
    EncodedPayload encoded;
    bool have_encoded = false;
    bool use_filters = false;
    bool fallback = false;
    bool split_store_lane = solid && enable_filters && bypass_size != 0 && bypass_size < raw.size();

    if (split_store_lane) {
        const size_t prefix = raw.size() - (size_t)bypass_size;
        engine_input.assign(raw.begin(), raw.begin() + (ptrdiff_t)prefix);
        engine_data = &engine_input;
        encoded = encode_backend(mode, engine_input, threads);
        if (!encoded.ok) {
            error = encoded.error;
            return false;
        }
        encoded.bytes.insert(encoded.bytes.end(), raw.begin() + (ptrdiff_t)prefix, raw.end());
        // backend_size remains the compressed prefix only; the trailing bytes
        // are a STORE lane whose length is implicit in the container length.
        const uint64_t compressed_prefix_size = (uint64_t)encoded.bytes.size() - bypass_size;
        encoded.bytes.resize((size_t)compressed_prefix_size + (size_t)bypass_size);
        have_encoded = true;
        info.container_version = FORMAT_VERSION_LANES;
        info.store_lane = true;
    }

    if (!split_store_lane && enable_filters && !solid && fast_large_filter_gate(raw.data(), raw.size())) {
        pipr_filters::Options fopt;
        pipr_filters::ApplyResult filtered = pipr_filters::apply(raw, fopt);
        if (filtered.active()) {
            const uint64_t touched_bytes =
                (uint64_t)filtered.stats.base64_encoded_bytes +
                (uint64_t)filtered.stats.hex_encoded_bytes +
                (uint64_t)filtered.stats.executable_bytes +
                (uint64_t)filtered.stats.media_bytes +
                (uint64_t)filtered.stats.jpeg_bytes +
                (uint64_t)filtered.stats.embedded_jpeg_bytes +
                (uint64_t)filtered.stats.raw_image_bytes +
                (uint64_t)filtered.stats.raw_image2_bytes +
                (uint64_t)filtered.stats.gif_bytes;
            const uint64_t size_delta = filtered.data.size() > raw.size()
                ? (uint64_t)(filtered.data.size() - raw.size())
                : (uint64_t)(raw.size() - filtered.data.size());
            const bool whole_file_filter =
                filtered.stats.csv_rows != 0 || filtered.stats.json_items != 0 ||
                filtered.stats.embedded_jpeg_items != 0 || size_delta * 100u >= raw.size();
            const bool skip_tiny_large_fast =
                (mode == Mode::Fast || mode == Mode::Hutter) && raw.size() >= 4u * 1024u * 1024u &&
                !whole_file_filter && touched_bytes * 100u < raw.size();
            if (skip_tiny_large_fast) {
                fallback = true;
            } else {
                const bool confident_jpeg_win = filtered.stats.jpeg_items != 0 &&
                                                filtered.stats.jpeg_bytes * 2 >= raw.size() &&
                                                (uint64_t)filtered.data.size() + filtered.metadata.size() + 1024 <
                                                    (uint64_t)raw.size() * 95 / 100;
                EncodedPayload filtered_encoded = confident_jpeg_win
                    ? encode_store_backend(mode, filtered.data)
                    : encode_backend(mode, filtered.data, threads);
                if (!filtered_encoded.ok) {
                    error = filtered_encoded.error;
                    return false;
                }
                const uint64_t filtered_total = (uint64_t)filtered_encoded.bytes.size() + filtered.metadata.size();
                if (confident_jpeg_win) {
                    use_filters = true;
                    engine_input = std::move(filtered.data);
                    engine_data = &engine_input;
                    filter_meta = std::move(filtered.metadata);
                    encoded = std::move(filtered_encoded);
                } else {
                    EncodedPayload raw_encoded = encode_backend(mode, raw, threads);
                    if (!raw_encoded.ok) {
                        error = raw_encoded.error;
                        return false;
                    }
                    const uint64_t raw_total = (uint64_t)raw_encoded.bytes.size();
                    if (filtered_total < raw_total) {
                        use_filters = true;
                        engine_input = std::move(filtered.data);
                        engine_data = &engine_input;
                        filter_meta = std::move(filtered.metadata);
                        encoded = std::move(filtered_encoded);
                    } else {
                        fallback = true;
                        engine_data = &raw;
                        encoded = std::move(raw_encoded);
                    }
                }
                have_encoded = true;
            }
        }
    }

    // Learned-dictionary text transform (pipr_wrt.hpp) in front of the fast
    // backend. It bypasses itself on non-text; when it does transform, it is kept
    // only if the backend output is smaller than without it.
    // Measured: it loses on turbo (enwik10m 2,414,959 -> 2,494,782) and on fast
    // inputs that fit one BWT block (enwik10m, lean1m), so only large fast inputs try it.
    stt.mark("enc-filters");
    // pcm: the transform cuts CM work by the symbol count (enwik8 -39%) and bytes
    // (enwik8 8 lanes wide 20,684,600 -> 20,341,550), so it is kept without a second raw pass.
    // On 1 MB files at 8 lanes it loses (enwik1m 250,195 -> 255,675), hence the 16 MB floor.
    const bool wrt_try = (mode == Mode::Fast && raw.size() >= 16u * 1024u * 1024u) ||
                         (mode == Mode::Pcm && raw.size() >= 16u * 1024u * 1024u);
    if (!split_store_lane && enable_filters && !solid && !use_filters && wrt_try) {
        pipr_wrt::Options wopt = pipr_wrt::backend_options(false);
        wopt.threads = std::max(1, threads);
        std::vector<uint8_t> wbuf;
        pipr_wrt::Stats wst;
        pipr_wrt::forward(raw, wbuf, wopt, &wst);
        stt.mark("enc-wrt-forward");
        if (!wst.bypass) {
            // Large inputs: a prefix trial decides whether the full raw-path
            // encode (a second whole-input BWT) can be skipped.  The raw side
            // codes the first S input bytes; the WRT side codes its
            // dictionary plus the proportional share of its body, and the
            // dictionary's own cost is measured separately so both estimates
            // scale only the body.  The raw encode is skipped only when the
            // WRT estimate wins by at least 0.5%; otherwise both full encodes
            // run exactly as before.
            bool skip_raw_trial = false;
            static const bool trial_on = [] {
                const char *e = std::getenv("PIPR_WRT_TRIAL");
                return !(e && e[0] == '0');
            }();
            const size_t kTrialRaw = size_t{16} << 20;
            if (trial_on && !have_encoded && raw.size() >= (size_t{128} << 20) &&
                wst.dict_bytes < wbuf.size() && wbuf.size() > wst.dict_bytes + 4096) {
                const size_t dict_end = std::min(wbuf.size(), (size_t)wst.dict_bytes + 32);
                const size_t body = wbuf.size() - dict_end;
                const size_t wbody = (size_t)((double)body * (double)kTrialRaw / (double)raw.size());
                std::vector<uint8_t> rp(raw.begin(), raw.begin() + (ptrdiff_t)kTrialRaw);
                std::vector<uint8_t> wd(wbuf.begin(), wbuf.begin() + (ptrdiff_t)dict_end);
                std::vector<uint8_t> wp(wbuf.begin(), wbuf.begin() + (ptrdiff_t)(dict_end + wbody));
                EncodedPayload re = encode_backend(mode, rp, threads);
                EncodedPayload de = encode_backend(mode, wd, threads);
                EncodedPayload we = encode_backend(mode, wp, threads);
                if (re.ok && de.ok && we.ok && we.bytes.size() > de.bytes.size()) {
                    const double scale = (double)raw.size() / (double)kTrialRaw;
                    const double raw_est = (double)re.bytes.size() * scale;
                    const double wrt_est = (double)(we.bytes.size() - de.bytes.size()) * scale + (double)de.bytes.size();
                    skip_raw_trial = wrt_est < raw_est * 0.995;
                    if (stage_timing_enabled())
                        std::fprintf(stderr, "[stage] wrt-trial raw_est=%.0f wrt_est=%.0f dict=%zu skip=%d\n",
                                     raw_est, wrt_est, de.bytes.size(), (int)skip_raw_trial);
                }
                stt.mark("enc-wrt-trial");
            }
            EncodedPayload wenc = encode_backend(mode, wbuf, threads);
            if (!wenc.ok) {
                error = wenc.error;
                return false;
            }
            stt.mark("enc-wrt-backend");
            // Cheap gate for inputs below the trial size: when the transform removes
            // more than a quarter of the symbols the input is word-dominated text and
            // the transformed encode wins (enwik8 -4%); skip the raw comparison encode.
            if (!have_encoded && (mode == Mode::Pcm || wbuf.size() < raw.size() / 4u * 3u)) skip_raw_trial = true;
            if (skip_raw_trial) {
                engine_input = std::move(wbuf);
                engine_data = &engine_input;
                filter_meta.assign({'W', 'R', 'T', 'F'});
                encoded = std::move(wenc);
                use_filters = true;
                fallback = false;
                have_encoded = true;
            } else if (!have_encoded) {
                encoded = encode_backend(mode, raw, threads);
                if (!encoded.ok) {
                    error = encoded.error;
                    return false;
                }
                engine_data = &raw;
                have_encoded = true;
                stt.mark("enc-raw-backend");
            }
            if (!skip_raw_trial && !(use_filters && mode == Mode::Pcm) && wenc.bytes.size() + 4 < encoded.bytes.size()) {
                engine_input = std::move(wbuf);
                engine_data = &engine_input;
                filter_meta.assign({'W', 'R', 'T', 'F'});
                encoded = std::move(wenc);
                use_filters = true;
                fallback = false;
            }
        }
    }

    if (!have_encoded) {
        encoded = encode_backend(mode, *engine_data, threads);
        if (!encoded.ok) {
            error = encoded.error;
            return false;
        }
    }

    if (encoded.backend >= 0) {
        info.backend = (Backend)encoded.backend;
        stats.backend = info.backend;
        if ((uint8_t)info.backend < 4u && !info.store_lane) info.container_version = FORMAT_VERSION;
    }
    info.filters = use_filters;
    info.filtered_size = split_store_lane ? raw.size() : engine_data->size();
    info.filter_meta_size = filter_meta.size();
    info.backend_size = encoded.bytes.size() - (split_store_lane ? bypass_size : 0);
    if (!info.input_name.empty()) info.container_version = FORMAT_VERSION_NAMES;
    std::vector<uint8_t> header = make_header(info);
    archive_out.clear();
    archive_out.reserve(header.size() + filter_meta.size() + encoded.bytes.size());
    archive_out.insert(archive_out.end(), header.begin(), header.end());
    archive_out.insert(archive_out.end(), filter_meta.begin(), filter_meta.end());
    archive_out.insert(archive_out.end(), encoded.bytes.begin(), encoded.bytes.end());

    stats.filters = use_filters;
    stats.filter_fallback = fallback;
    stats.filtered_size = split_store_lane ? raw.size() : engine_data->size();
    stats.meta_size = filter_meta.size();
    stats.archive_size = archive_out.size();
    stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

inline void print_compress_summary(const CompressStats &st, const std::string &outpath) {
    const double ratio = st.raw_size ? 100.0 * (double)st.archive_size / (double)st.raw_size : 0.0;
    const double bpb = st.raw_size ? 8.0 * (double)st.archive_size / (double)st.raw_size : 0.0;
    const double mbps = st.raw_size / std::max(st.seconds, 1e-9) / 1e6;
    std::fprintf(stderr, "pipr: wrote %s\n", outpath.c_str());
    std::fprintf(stderr, "  raw=%" PRIu64 " B  archive=%" PRIu64 " B  ratio=%.2f%%  bpb=%.4f\n",
                 st.raw_size, st.archive_size, ratio, bpb);
    std::fprintf(stderr, "  mode=%s  solid=%s  filters=%s%s  threads=%d  time=%.3fs  throughput=%.2f MB/s\n",
                 mode_name(st.mode), st.solid ? "yes" : "no", st.filters ? "yes" : "no",
                 st.filter_fallback ? " (compression-aware fallback)" : "", st.threads, st.seconds, mbps);
    if (st.solid) {
        std::fprintf(stderr, "  entries=%zu files, %zu directories\n", st.file_count, st.directory_count);
    }
    std::fprintf(stderr, "  integrity=SHA-256+CRC-32\n");
}

inline void print_decode_summary(const DecodedArchive &dec, uint64_t archive_size, const char *verb) {
    const double ratio = dec.info.raw_size ? 100.0 * (double)archive_size / (double)dec.info.raw_size : 0.0;
    const double bpb = dec.info.raw_size ? 8.0 * (double)archive_size / (double)dec.info.raw_size : 0.0;
    const double mbps = dec.info.raw_size / std::max(dec.seconds, 1e-9) / 1e6;
    std::fprintf(stderr, "pipr: %s raw=%" PRIu64 " B  archive=%" PRIu64 " B  ratio=%.2f%%  bpb=%.4f\n",
                 verb, dec.info.raw_size, archive_size, ratio, bpb);
    std::fprintf(stderr, "  backend=%s  solid=%s  filters=%s  time=%.3fs  throughput=%.2f MB/s\n",
                 backend_name(dec.info.backend), dec.info.solid ? "yes" : "no",
                 dec.info.filters ? "yes" : "no", dec.seconds, mbps);
    std::fprintf(stderr, "  OK (SHA-256 verified), OK (CRC-32 verified)\n");
}

struct CliOptions {
    Mode mode = Mode::Auto;
    int threads = 0;
    bool no_filter = false;
    bool force = false;
    bool quiet = false;
    bool stdout_output = false;
    bool unique_output = false;
    bool json_output = false;
    bool help = false;
};

inline void usage(const char *argv0) {
    std::printf(
        "pipr -- Pied Piper unified lossless archiver\n"
        "\n"
        "Usage:\n"
        "  %s c [options] <input> [more inputs...] <output.pipr>\n"
        "  %s c [options] <input> [more inputs...] -o <output.pipr>\n"
        "  %s c [options] <input>                  # writes <input>.pipr\n"
        "  %s d [options] <archive.pipr> [output-path]\n"
        "  %s l|list|info <archive.pipr>\n"
        "  %s t [options] <archive.pipr>\n"
        "\n"
        "Compression modes:\n"
        "  -1, --mode fast       fast engine: minimum latency\n"
        "      --mode auto        automatic expert routing (default)\n"
        "      --mode smallest    maximum practical compression\n"
        "  -2, --mode balanced   NCTR-X + deep context-mixing engine\n"
        "  -3/-7/-8, --mode ultra  high-ratio fusion + online deep-LSTM neural lanes\n"
        "  -9, --mode max        maximum fusion + HybridSparseLstmX neural lanes\n"
        "  -4, --mode turbo      warm-seeded lean CM + structured fast paths\n"
        "  -5, --mode pcm        parallel lean CM: warm-started lanes, one thread each\n"
        "  -6, --mode hutter     word transform + 8 parallel context-mixing lanes (large text)\n"
        "      --mode swift      lockstep context mixing: one shared model, 8 parallel lanes\n"
        "      --mode cmx        compact symmetric CM (balanced pipeline, far fewer instructions)\n"
        "\n"
        "Options:\n"
        "  -T, --threads N       worker threads (default: auto, 1T under 1.5 MiB, max 8T)\n"
        "      --no-filter       disable reversible executable/media/base64 filters\n"
        "      --neural          legacy accepted flag (ultra/max enable neural automatically)\n"
        "  -c, --stdout          write archive/output bytes to stdout (same as output '-')\n"
        "  -f, --force           overwrite an existing regular output file (never a symlink)\n"
        "      --unique          choose a non-conflicting default extraction output name\n"
        "      --json            print a machine-readable result object to stdout\n"
        "  -q, --quiet           suppress non-error status output on stderr\n"
        "  -h, --help            show this help\n"
        "\n"
        "Use '-' as an input or output path for stdin/stdout.  Binary stdout is kept\n"
        "pure: normal status output always goes to stderr.  stdin input is streamed\n"
        "in 1 MiB chunks with a 256 MiB safety bound.  Outputs are not overwritten\n"
        "unless -f/--force or --unique is given.  Archives are self-describing PPR2 files: decode\n"
        "auto-selects backend, solid/single extraction, inverse filters, and verifies\n"
        "SHA-256 + CRC-32.\n",
        argv0, argv0, argv0, argv0, argv0, argv0);
}

inline bool parse_common_option(int &i, int argc, char **argv, CliOptions &opt,
                                std::string &error, bool &matched) {
    matched = false;
    const std::string a = argv[i];
    auto need_value = [&](const char *name) -> const char * {
        if (i + 1 >= argc) {
            error = std::string("missing value for ") + name;
            return nullptr;
        }
        return argv[++i];
    };
    if (a == "-1" || a == "--fast") opt.mode = Mode::Fast;
    else if (a == "--auto" || a == "--automatic") opt.mode = Mode::Auto;
    else if (a == "--smallest" || a == "--small" || a == "--best") opt.mode = Mode::Smallest;
    else if (a == "-2") opt.mode = Mode::Balanced;
    else if (a == "-3" || a == "-7" || a == "-8") opt.mode = Mode::Ultra;
    else if (a == "-9") opt.mode = Mode::Max;
    else if (a == "-4") opt.mode = Mode::Turbo;
    else if (a == "-5") opt.mode = Mode::Pcm;
    else if (a == "-6") opt.mode = Mode::Hutter;
    else if (a == "--mode") {
        const char *v = need_value("--mode");
        if (!v) return false;
        const std::string m = v;
        if (m == "fast") opt.mode = Mode::Fast;
        else if (m == "auto" || m == "automatic") opt.mode = Mode::Auto;
        else if (m == "smallest" || m == "small" || m == "best") opt.mode = Mode::Smallest;
        else if (m == "balanced") opt.mode = Mode::Balanced;
        else if (m == "ultra") opt.mode = Mode::Ultra;
        else if (m == "max") opt.mode = Mode::Max;
        else if (m == "turbo") opt.mode = Mode::Turbo;
        else if (m == "pcm") opt.mode = Mode::Pcm;
        else if (m == "hutter") opt.mode = Mode::Hutter;
        else if (m == "swift") opt.mode = Mode::Swift;
        else if (m == "cmx") opt.mode = Mode::Cmx;
        else {
            error = "unknown mode: " + m;
            return false;
        }
    } else if (a == "--threads" || a == "-T") {
        const char *v = need_value(a.c_str());
        if (!v) return false;
        char *end = nullptr;
        long n = std::strtol(v, &end, 10);
        if (!end || *end || n < 1 || n > 256) {
            error = "invalid thread count (expected 1..256)";
            return false;
        }
        opt.threads = (int)n;
    } else if (a == "--no-filter") opt.no_filter = true;
    else if (a == "--neural") {}
    else if (a == "-f" || a == "--force") opt.force = true;
    else if (a == "-q" || a == "--quiet") opt.quiet = true;
    else if (a == "-c" || a == "--stdout") opt.stdout_output = true;
    else if (a == "--unique") opt.unique_output = true;
    else if (a == "--json") opt.json_output = true;
    else if (a == "-h" || a == "--help") opt.help = true;
    else return true;
    matched = true;
    return true;
}

inline bool is_option_token(const std::string &s) {
    return s.size() > 1 && s[0] == '-';
}

inline bool ends_with(const std::string &s, const std::string &suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool ends_with_case_insensitive(const std::string &s, const std::string &suffix) {
    if (s.size() < suffix.size()) return false;
    for (size_t i = 0; i < suffix.size(); ++i) {
        const char a = (char)std::tolower((unsigned char)s[s.size() - suffix.size() + i]);
        const char b = (char)std::tolower((unsigned char)suffix[i]);
        if (a != b) return false;
    }
    return true;
}

inline std::string json_escape(const std::string &s) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size());
    for (uint8_t c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back((char)c);
        } else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            out += "\\u00";
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

inline std::string absolute_json_path(const std::string &path) {
    std::error_code ec;
    const fs::path absolute = fs::absolute(fs::path(path), ec);
    return ec ? path : absolute.lexically_normal().string();
}

inline void print_json_result(const char *operation, const std::vector<std::string> &outputs,
                              uint64_t input_bytes, uint64_t output_bytes, double seconds) {
    std::printf("{\"v\":1,\"operation\":\"%s\",\"outputs\":[", operation);
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (i) std::printf(",");
        std::printf("\"%s\"", json_escape(absolute_json_path(outputs[i])).c_str());
    }
    std::printf("],\"inputBytes\":%llu,\"outputBytes\":%llu,\"seconds\":%.6f}\n",
                (unsigned long long)input_bytes, (unsigned long long)output_bytes, seconds);
}

inline int cmd_compress(int argc, char **argv) {
    CliOptions opt;
    std::vector<std::string> positional;
    std::string output;
    bool output_option = false;
    std::string error;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-o" || a == "--output") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "pipr: missing value for %s\n", a.c_str());
                return 2;
            }
            if (output_option) {
                std::fprintf(stderr, "pipr: output specified more than once\n");
                return 2;
            }
            output_option = true;
            output = argv[++i];
            continue;
        }
        if (is_option_token(a)) {
            bool matched = false;
            if (!parse_common_option(i, argc, argv, opt, error, matched)) {
                std::fprintf(stderr, "pipr: %s\n", error.c_str());
                return 2;
            }
            if (matched) continue;
            std::fprintf(stderr, "pipr: unknown option %s\n", a.c_str());
            return 2;
        }
        positional.push_back(a);
    }
    if (opt.help) {
        usage(argv[0]);
        return 0;
    }

    if (opt.stdout_output) {
        if (output_option) {
            std::fprintf(stderr, "pipr: cannot combine -c/--stdout with -o/--output\n");
            return 2;
        }
        output = "-";
    } else if (!output_option) {
        if (positional.empty()) {
            std::fprintf(stderr, "pipr: compress requires at least one input\n");
            return 2;
        }
        if (positional.size() == 1) {
            if (positional[0] == "-") {
                std::fprintf(stderr, "pipr: stdin compression requires an explicit output path or '-'\n");
                return 2;
            }
            output = positional[0] + ".pipr";
        } else {
            output = positional.back();
            positional.pop_back();
        }
    }
    if (positional.empty()) {
        std::fprintf(stderr, "pipr: no input paths\n");
        return 2;
    }
    if (output.empty()) {
        std::fprintf(stderr, "pipr: empty output path\n");
        return 2;
    }

    const bool output_stdout = output == "-";
    if (opt.json_output && output_stdout) {
        std::fprintf(stderr, "pipr: cannot combine --json with binary stdout output\n");
        return 2;
    }
    const size_t stdin_inputs = (size_t)std::count(positional.begin(), positional.end(), "-");
    if (stdin_inputs > 1 || (stdin_inputs == 1 && positional.size() != 1)) {
        std::fprintf(stderr, "pipr: stdin input '-' cannot be combined with other input paths\n");
        return 2;
    }
    const bool input_stdin = stdin_inputs == 1;

    if (!output_stdout) {
        const fs::path output_absolute = fs::absolute(output).lexically_normal();
        for (const std::string &input : positional) {
            if (input != "-" && fs::absolute(input).lexically_normal() == output_absolute) {
                std::fprintf(stderr, "pipr: refusing to use an input file as its own output\n");
                return 1;
            }
        }
    }
    if (!output_stdout && !validate_output_target(output, opt.force, error)) {
        std::fprintf(stderr, "pipr: %s\n", error.c_str());
        return 1;
    }

    std::vector<fs::path> inputs;
    inputs.reserve(positional.size());
    bool any_directory = false;
    bool any_multi = positional.size() > 1;
    if (!input_stdin) {
        for (const std::string &s : positional) {
            fs::path p(s);
            bool is_file = false, is_dir = false;
            if (!path_is_regular_file_no_symlink(p, is_file, is_dir, error)) {
                std::fprintf(stderr, "pipr: %s\n", error.c_str());
                return 1;
            }
            any_directory = any_directory || is_dir;
            inputs.push_back(p);
        }
    }

    const bool solid = !input_stdin && (any_directory || any_multi);
    const std::string single_input_name = (!input_stdin && inputs.size() == 1) ? stored_input_name(inputs[0]) : std::string();
    std::vector<uint8_t> raw;
    size_t file_count = 0;
    size_t dir_count = 0;
    uint64_t solid_bypass_size = 0;
    size_t solid_filtered_files = 0;
    std::array<uint8_t, 32> input_sha{};
    uint32_t input_crc = 0;
    bool have_input_hash = false;
    if (input_stdin) {
        if (!read_stdin_bounded(raw, error)) {
            std::fprintf(stderr, "pipr: %s\n", error.c_str());
            return 1;
        }
        file_count = 1;
    } else if (solid) {
        pipr_solid::PackOptions solid_options;
        solid_options.per_file_filters = !opt.no_filter;
        pipr_solid::PackResult packed = pipr_solid::pack_inputs(inputs, solid_options);
        if (!packed.ok) {
            std::fprintf(stderr, "pipr: solid packing failed: %s\n", packed.error.c_str());
            return 1;
        }
        solid_bypass_size = packed.manifest.bypass_size;
        solid_filtered_files = packed.manifest.filtered_files;
        raw = std::move(packed.stream);
        file_count = packed.manifest.file_count;
        dir_count = packed.manifest.directory_count;
    } else {
        pipr_solid::Sha256 sha;
        pipr_solid::Crc32 crc;
        if (!read_file_streaming(inputs[0], raw, &sha, &crc, error)) {
            std::fprintf(stderr, "pipr: %s\n", error.c_str());
            return 1;
        }
        input_sha = sha.final();
        input_crc = crc.value();
        have_input_hash = true;
        file_count = 1;
    }

    const Mode requested_mode = opt.mode;
    const Mode effective_mode = resolve_user_mode(requested_mode, raw);
    if (!opt.quiet && requested_mode != effective_mode)
        std::fprintf(stderr, "pipr: %s selected %s backend\n", mode_name(requested_mode), auto_route_debug_name(effective_mode));
    int threads = opt.threads ? opt.threads : auto_threads(raw.size(), solid, effective_mode);
    std::vector<uint8_t> archive;
    CompressStats st;
    if (!compress_raw_stream(raw, solid, effective_mode, threads, !opt.no_filter,
                                solid && !opt.no_filter ? solid_bypass_size : 0, archive, st, error,
                                have_input_hash ? &input_sha : nullptr,
                                have_input_hash ? &input_crc : nullptr,
                                single_input_name.empty() ? nullptr : &single_input_name)) {
        std::fprintf(stderr, "pipr: compression failed: %s\n", error.c_str());
        return 1;
    }
    st.file_count = file_count;
    st.directory_count = dir_count;
    if (solid && !opt.no_filter && solid_filtered_files) st.filters = true;
    if (output_stdout) {
        if (!write_stdout_bytes(archive, error)) {
            std::fprintf(stderr, "pipr: %s\n", error.c_str());
            return 1;
        }
    } else if (!write_file(output, archive, error, opt.force)) {
        std::fprintf(stderr, "pipr: %s\n", error.c_str());
        return 1;
    }
    if (opt.json_output) {
        uint64_t input_original_bytes = raw.size();
        if (solid) {
            input_original_bytes = 0;
            pipr_solid::ParseResult packed_parse = pipr_solid::parse_manifest(raw.data(), raw.size());
            if (packed_parse.ok) {
                for (const pipr_solid::Entry &e : packed_parse.manifest.entries) input_original_bytes += e.size;
            }
        }
        print_json_result("compress", output_stdout ? std::vector<std::string>() : std::vector<std::string>{output},
                          input_original_bytes, archive.size(), st.seconds);
    }
    if (!opt.quiet) print_compress_summary(st, output_stdout ? "<stdout>" : output);
    return 0;
}

inline bool load_and_decode(const std::string &archive_path, int threads,
                            std::vector<uint8_t> &archive, DecodedArchive &decoded) {
    std::string error;
    const bool stdin_archive = archive_path == "-";
    if (stdin_archive) {
        if (!read_stdin_bounded(archive, error)) {
            decoded.error = error;
            return false;
        }
    } else if (!read_file(archive_path, archive, error)) {
        decoded.error = error;
        return false;
    }
    decoded = decode_archive(archive, threads);
    return decoded.ok;
}

inline bool looks_like_zip_file(const std::string &path) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 4) {
        close(fd);
        return false;
    }
    uint8_t magic[4];
    ssize_t n = read(fd, magic, sizeof(magic));
    close(fd);
    return n == 4 && magic[0] == 'P' && magic[1] == 'K' &&
           ((magic[2] == 3 && magic[3] == 4) || (magic[2] == 5 && magic[3] == 6) || (magic[2] == 7 && magic[3] == 8));
}

inline int cmd_decode(int argc, char **argv) {
    CliOptions opt;
    std::vector<std::string> positional;
    std::string error;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (is_option_token(a)) {
            bool matched = false;
            if (!parse_common_option(i, argc, argv, opt, error, matched)) {
                std::fprintf(stderr, "pipr: %s\n", error.c_str());
                return 2;
            }
            if (matched) continue;
            std::fprintf(stderr, "pipr: unknown option %s\n", a.c_str());
            return 2;
        }
        positional.push_back(a);
    }
    if (opt.help) {
        usage(argv[0]);
        return 0;
    }

    std::string archive_path;
    std::string output;
    bool output_default = false;
    const bool zip_input = !positional.empty() && positional[0] != "-" && looks_like_zip_file(positional[0]);
    if (opt.stdout_output) {
        if (positional.size() != 1) {
            std::fprintf(stderr, "pipr: -c/--stdout decode requires exactly one archive argument\n");
            return 2;
        }
        archive_path = positional[0];
        output = "-";
    } else if (positional.size() == 1) {
        archive_path = positional[0];
        if (zip_input) {
            output_default = true;
        } else {
            const std::string suffix = ".pipr";
            if (archive_path == "-" || !ends_with_case_insensitive(archive_path, suffix)) {
                std::fprintf(stderr, "pipr: decode requires <archive.pipr> and <output-path> unless the archive name ends in .pipr\n");
                return 2;
            }
            output = archive_path.substr(0, archive_path.size() - suffix.size());
            if (output.empty()) {
                std::fprintf(stderr, "pipr: cannot derive default output path from %s\n", archive_path.c_str());
                return 2;
            }
            output_default = true;
        }
    } else if (positional.size() == 2) {
        archive_path = positional[0];
        output = positional[1];
    } else {
        std::fprintf(stderr, "pipr: decode requires <archive.pipr> and optional <output-path>\n");
        return 2;
    }

    const bool output_stdout = output == "-";
    if (opt.json_output && output_stdout) {
        std::fprintf(stderr, "pipr: cannot combine --json with binary stdout output\n");
        return 2;
    }
    if (zip_input) {
        if (output_stdout) {
            std::fprintf(stderr, "pipr: refusing to extract ZIP archives to stdout\n");
            return 1;
        }
        pipr_zip::ExtractOptions zip_options;
        if (!output_default) zip_options.output_root = output;
        if (opt.unique_output) zip_options.collision_policy = pipr_zip::CollisionPolicy::make_unique;
        pipr_zip::ExtractResult zr = pipr_zip::extract(archive_path, zip_options);
        if (!zr.ok) {
            std::fprintf(stderr, "pipr: ZIP extraction refused/failed: %s\n", zr.error.c_str());
            return 1;
        }
        if (opt.json_output) {
            std::error_code zip_size_ec;
            const uintmax_t zip_input_size = fs::file_size(archive_path, zip_size_ec);
            print_json_result("extract", {zr.output_root}, zip_size_ec ? 0 : (uint64_t)zip_input_size,
                              zr.uncompressed_bytes, 0.0);
        }
        if (!opt.quiet) {
            std::fprintf(stderr, "pipr: extracted ZIP output=%s\n", zr.output_root.c_str());
            std::fprintf(stderr, "  extracted=%llu files, %llu directories, %llu bytes\n",
                         (unsigned long long)zr.files, (unsigned long long)zr.directories,
                         (unsigned long long)zr.uncompressed_bytes);
        }
        return 0;
    }
    std::vector<uint8_t> archive;
    DecodedArchive dec;
    int threads = opt.threads ? opt.threads : auto_decode_threads();
    if (!load_and_decode(archive_path, threads, archive, dec)) {
        std::fprintf(stderr, "pipr: decode failed: %s\n", dec.error.c_str());
        return 1;
    }

    if (output_default && !dec.info.input_name.empty()) {
        const fs::path archive_parent = fs::path(archive_path).parent_path();
        output = (archive_parent.empty() ? fs::path(dec.info.input_name) : archive_parent / dec.info.input_name).string();
    }
    if (output_default && !opt.force && (opt.unique_output || dec.info.solid)) output = unique_output_path(output).string();
    if (!output_stdout && archive_path != "-" &&
        fs::absolute(output).lexically_normal() == fs::absolute(archive_path).lexically_normal()) {
        std::fprintf(stderr, "pipr: refusing to overwrite the input archive as its own output\n");
        return 1;
    }

    if (dec.info.solid) {
        if (output_stdout) {
            std::fprintf(stderr, "pipr: refusing to extract solid multi-file archive to stdout\n");
            return 1;
        }
        pipr_solid::ExtractResult ex = pipr_solid::extract_stream(dec.raw.data(), dec.raw.size(), output);
        if (!ex.ok) {
            std::fprintf(stderr, "pipr: extraction refused/failed: %s\n", ex.error.c_str());
            return 1;
        }
        if (opt.json_output) {
            print_json_result("extract", {output}, archive.size(), ex.bytes_written, dec.seconds);
        }
        if (!opt.quiet) {
            print_decode_summary(dec, archive.size(), "extracted");
            std::fprintf(stderr, "  extracted=%zu files, %zu directories, %" PRIu64 " bytes\n",
                         ex.files_written, ex.directories_written, ex.bytes_written);
        }
    } else {
        if (output_stdout) {
            if (!write_stdout_bytes(dec.raw, error)) {
                std::fprintf(stderr, "pipr: %s\n", error.c_str());
                return 1;
            }
        } else {
            const fs::path outpath(output);
            std::error_code ec;
            if (fs::is_directory(outpath, ec)) {
                std::fprintf(stderr, "pipr: output path is a directory; single-file archives require a file path\n");
                return 1;
            }
            if (!write_file(outpath, dec.raw, error, opt.force)) {
                std::fprintf(stderr, "pipr: %s\n", error.c_str());
                return 1;
            }
        }
        if (opt.json_output) {
            print_json_result("extract", output_stdout ? std::vector<std::string>() : std::vector<std::string>{output},
                              archive.size(), dec.info.raw_size, dec.seconds);
        }
        if (!opt.quiet) print_decode_summary(dec, archive.size(), "decoded");
    }
    return 0;
}

inline bool verify_solid_manifest(const DecodedArchive &dec, pipr_solid::ParseResult *parsed,
                                  std::string &error) {
    if (!dec.info.solid) return true;
    pipr_solid::ParseResult p = pipr_solid::parse_manifest(dec.raw.data(), dec.raw.size());
    if (!p.ok) {
        error = p.error;
        return false;
    }
    if (!pipr_solid::verify_file_crcs(dec.raw.data(), dec.raw.size(), p, error)) return false;
    if (parsed) *parsed = std::move(p);
    return true;
}

inline int cmd_test(int argc, char **argv) {
    CliOptions opt;
    std::vector<std::string> positional;
    std::string error;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (is_option_token(a)) {
            bool matched = false;
            if (!parse_common_option(i, argc, argv, opt, error, matched)) {
                std::fprintf(stderr, "pipr: %s\n", error.c_str());
                return 2;
            }
            if (matched) continue;
            std::fprintf(stderr, "pipr: unknown option %s\n", a.c_str());
            return 2;
        }
        positional.push_back(a);
    }
    if (opt.help) {
        usage(argv[0]);
        return 0;
    }
    if (positional.size() != 1) {
        std::fprintf(stderr, "pipr: test requires exactly one archive\n");
        return 2;
    }
    std::vector<uint8_t> archive;
    DecodedArchive dec;
    int threads = opt.threads ? opt.threads : auto_decode_threads();
    if (!load_and_decode(positional[0], threads, archive, dec)) {
        std::fprintf(stderr, "pipr: test failed: %s\n", dec.error.c_str());
        return 1;
    }
    pipr_solid::ParseResult parsed;
    if (!verify_solid_manifest(dec, &parsed, error)) {
        std::fprintf(stderr, "pipr: solid test failed: %s\n", error.c_str());
        return 1;
    }
    if (!opt.quiet) {
        print_decode_summary(dec, archive.size(), "tested");
        if (dec.info.solid) {
            std::fprintf(stderr, "  solid manifest=%zu files, %zu directories (per-file CRC-32 verified)\n",
                         parsed.manifest.file_count, parsed.manifest.directory_count);
        }
    }
    return 0;
}

inline int cmd_list(int argc, char **argv, bool info_mode = false) {
    std::vector<std::string> positional;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        }
        if (is_option_token(a)) {
            std::fprintf(stderr, "pipr: unknown list option %s\n", a.c_str());
            return 2;
        }
        positional.push_back(a);
    }
    if (positional.size() != 1) {
        std::fprintf(stderr, "pipr: %s requires exactly one archive\n", info_mode ? "info" : "list");
        return 2;
    }
    std::vector<uint8_t> archive;
    DecodedArchive dec;
    if (!load_and_decode(positional[0], auto_threads(4ull * 1024 * 1024), archive, dec)) {
        std::fprintf(stderr, "pipr: %s failed: %s\n", info_mode ? "info" : "list", dec.error.c_str());
        return 1;
    }
    pipr_solid::ParseResult parsed;
    std::string error;
    if (!verify_solid_manifest(dec, &parsed, error)) {
        std::fprintf(stderr, "pipr: solid manifest failed verification: %s\n", error.c_str());
        return 1;
    }

    const double ratio = dec.info.raw_size ? 100.0 * (double)archive.size() / (double)dec.info.raw_size : 0.0;
    const double bpb = dec.info.raw_size ? 8.0 * (double)archive.size() / (double)dec.info.raw_size : 0.0;
    const size_t file_count = dec.info.solid ? parsed.manifest.file_count : 1;
    if (info_mode) {
        std::printf("container_version=%u\n", (unsigned)dec.info.container_version);
        std::printf("backend=%s\n", backend_name(dec.info.backend));
        if (dec.info.backend == Backend::Ultra || dec.info.backend == Backend::Balanced) {
            const uint8_t *payload = archive.data() + dec.info.payload_offset;
            std::printf("neural=%s\n", fusion_neural_name(payload, (size_t)dec.info.backend_size));
        }
        std::printf("raw_size=%" PRIu64 "\n", dec.info.raw_size);
        std::printf("archive_size=%zu\n", archive.size());
        std::printf("ratio_percent=%.2f\n", ratio);
        std::printf("bpb=%.4f\n", bpb);
        std::printf("solid=%s\n", dec.info.solid ? "yes" : "no");
        if (!dec.info.input_name.empty()) std::printf("name=%s\n", cli_escape(dec.info.input_name).c_str());
        std::printf("filters=%s\n", dec.info.filters ? "yes" : "no");
        std::printf("store_lane=%s\n", dec.info.store_lane ? "yes" : "no");
        std::printf("sha256=%s\n", pipr_solid::sha256_hex(dec.info.raw_sha256).c_str());
        std::printf("crc32=0x%08x\n", (unsigned)dec.info.raw_crc32);
        std::printf("file_count=%zu\n", file_count);
        return 0;
    }

    std::printf("Archive: %s\n", positional[0].c_str());
    const char *neural_label = "off";
    if (dec.info.backend == Backend::Ultra || dec.info.backend == Backend::Balanced)
        neural_label = fusion_neural_name(archive.data() + dec.info.payload_offset, (size_t)dec.info.backend_size);
    std::printf("  kind=%s  backend=%s  neural=%s  filters=%s\n",
                dec.info.solid ? "solid" : "single", backend_name(dec.info.backend), neural_label,
                dec.info.filters ? "yes" : "no");
    std::printf("  raw=%" PRIu64 " B  compressed=%zu B  ratio=%.2f%%  bpb=%.4f\n",
                dec.info.raw_size, archive.size(), ratio, bpb);
    std::printf("  sha256=%s  crc32=%08x  OK (SHA-256 verified)\n",
                pipr_solid::sha256_hex(dec.info.raw_sha256).c_str(), (unsigned)dec.info.raw_crc32);
    if (!dec.info.solid) {
        if (!dec.info.input_name.empty()) std::printf("  name=%s\n", cli_escape(dec.info.input_name).c_str());
        std::printf("  single-file payload: %" PRIu64 " B\n", dec.info.raw_size);
        return 0;
    }
    std::printf("  entries=%zu files, %zu directories\n",
                parsed.manifest.file_count, parsed.manifest.directory_count);
    std::printf("  %14s  %6s  %s\n", "size", "type", "path");
    for (const pipr_solid::Entry &e : parsed.manifest.entries) {
        std::printf("  %14" PRIu64 "  %6s  %s\n", e.size,
                    e.type == pipr_solid::EntryType::File ? "file" : "dir", e.path.c_str());
    }
    return 0;
}

} // namespace pipr_product

#ifndef PIPR_V2_NO_MAIN
int main(int argc, char **argv) {
    try {
        if (argc < 2) {
            pipr_product::usage(argv[0]);
            return 1;
        }
        const std::string cmd = argv[1];
        if (cmd == "-h" || cmd == "--help" || cmd == "help") {
            pipr_product::usage(argv[0]);
            return 0;
        }
        if (cmd == "c") return pipr_product::cmd_compress(argc, argv);
        if (cmd == "d") return pipr_product::cmd_decode(argc, argv);
        if (cmd == "l" || cmd == "list") return pipr_product::cmd_list(argc, argv, false);
        if (cmd == "info") return pipr_product::cmd_list(argc, argv, true);
        if (cmd == "t") return pipr_product::cmd_test(argc, argv);
        std::fprintf(stderr, "pipr: unknown command %s (try --help)\n", cmd.c_str());
        return 2;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "pipr: fatal exception: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "pipr: unknown fatal exception\n");
        return 1;
    }
}
#endif // PIPR_V2_NO_MAIN
