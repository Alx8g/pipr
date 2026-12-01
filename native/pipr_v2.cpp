// pipr v2: unified lossless archiver.
//
// One binary wraps the fast LZP engine, the Fusion context mixing engines,
// reversible content filters, and solid multi-file directory archives in the
// self-describing PPR2 container. Codec implementations are included directly
// so the native CLI and WebAssembly decoder use the same bitstream logic.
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
#include <functional>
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
#if !defined(_WIN32)
#include <unistd.h>
#endif

#include "pipr_portability.hpp"
#include "pipr_filters.hpp"
#include "pipr_wrt.hpp"
#include "pipr_solid.hpp"
#ifdef PIPR_NO_ZIP
#define PIPR_NO_ZIP_READ 1
#define PIPR_NO_ZIP_WRITE 1
#endif
#if defined(_WIN32) && !defined(PIPR_ENABLE_ZIP_READ) && !defined(PIPR_NO_ZIP_READ)
#define PIPR_NO_ZIP_READ 1
#endif
#ifndef PIPR_NO_ZIP_READ
#include "pipr_zip.hpp"
#endif
#ifndef PIPR_NO_ZIP_WRITE
#if defined(_WIN32) || defined(PIPR_ZIP_WRITE_PORTABLE)
#include "pipr_zip_write_portable.hpp"
#else
#include "pipr_zip_write.hpp"
#endif
#endif
#include "pipr_crypt.hpp"

#include "pipr_fusion.hpp"
#include "pipr_lzp.hpp"
#include "pipr_fastcm.hpp"
#include "pipr_pcm.hpp"
#include "pipr_hutter.hpp"
#include "pipr_lcm.hpp"
#include "pipr_tcm.hpp"

namespace pipr_product {

namespace fs = std::filesystem;

inline fs::path cli_path(const std::string &path) { return pipr_os::path_from_utf8(path); }

static constexpr size_t HEADER_SIZE = 78;
static constexpr uint8_t FORMAT_VERSION = 1;
static constexpr uint8_t FORMAT_VERSION_LANES = 2;
static constexpr uint8_t FORMAT_VERSION_NAMES = 3;

#ifndef PIPR_VERSION
#define PIPR_VERSION "0.1.0"
#endif
#ifndef PIPR_COMMIT
#define PIPR_COMMIT "unknown"
#endif

static constexpr uint8_t FLAG_SOLID = 1u << 0;
static constexpr uint8_t FLAG_FILTERS = 1u << 1;
static constexpr uint8_t FLAG_STORE_LANE = 1u << 4;
static constexpr uint8_t FLAG_NAME = 1u << 6;
static constexpr size_t MAX_STORED_NAME_BYTES = 255;
// Backend ids 4..7 set this bit (same encoding as the swift branch, which uses 4).
static constexpr uint8_t FLAG_BACKEND_EXT = 1u << 5;
static constexpr unsigned BACKEND_SHIFT = 2;
static constexpr uint64_t MAX_STDIN_INPUT_BYTES = 256ull * 1024ull * 1024ull;
static constexpr uint64_t EVENT_BYTES_UNKNOWN = UINT64_MAX;
using ByteProgressCallback = std::function<void(uint64_t doneBytes, uint64_t totalBytes)>;

inline std::string json_escape(const std::string &s);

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
    return pipr_os::path_to_utf8(p.filename());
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
    if (pipr_solid::drive_letterish_component(name) || pipr_solid::windows_trailing_component(name) ||
        pipr_solid::windows_reserved_component(name)) return false;
    for (const unsigned char c : name) {
        if (c == 0 || c < 0x20 || c == 0x7f || c == '/' || c == '\\' || pipr_solid::windows_invalid_filename_byte(c)) return false;
    }
    return true;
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
                                std::string &error,
                                const ByteProgressCallback &progress = ByteProgressCallback()) {
    int flags = O_RDONLY | O_NOFOLLOW;
    int fd = -1;
    do {
        fd = pipr_os::open_path(path, flags);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        error = errno == ELOOP ? "refusing to follow symlink input: " + pipr_os::path_to_utf8(path)
                               : "cannot open " + pipr_os::path_to_utf8(path);
        return false;
    }
    pipr_os::FileStat st {};
    if (pipr_os::fstat_fd(fd, st) != 0) {
        const int saved = errno;
        pipr_os::close_fd(fd);
        error = "cannot inspect " + pipr_os::path_to_utf8(path) + ": " + std::strerror(saved);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        pipr_os::close_fd(fd);
        error = "input is not a regular file: " + pipr_os::path_to_utf8(path);
        return false;
    }
    if ((uintmax_t)st.st_size <= (uintmax_t)std::numeric_limits<size_t>::max() - out.size()) {
        out.reserve(out.size() + (size_t)st.st_size);
    }
    std::array<uint8_t, 1024 * 1024> buf{};
    uint64_t read_done = 0;
    while (true) {
        const pipr_os::io_ssize_t got = pipr_os::read_fd(fd, buf.data(), buf.size());
        if (got < 0) {
            if (errno == EINTR) continue;
            const int saved = errno;
            pipr_os::close_fd(fd);
            error = "cannot read " + pipr_os::path_to_utf8(path) + ": " + std::strerror(saved);
            return false;
        }
        if (got == 0) break;
        out.insert(out.end(), buf.data(), buf.data() + got);
        if (sha) sha->update(buf.data(), (size_t)got);
        if (crc) crc->update(buf.data(), (size_t)got);
        read_done += (uint64_t)got;
        if (progress) progress(read_done, (uint64_t)st.st_size);
    }
    pipr_os::FileStat end_st {};
    if (pipr_os::fstat_fd(fd, end_st) != 0 || end_st.st_size != st.st_size || end_st.st_ino != st.st_ino) {
        pipr_os::close_fd(fd);
        error = "input changed while reading: " + pipr_os::path_to_utf8(path);
        return false;
    }
    pipr_os::close_fd(fd);
    return true;
}

inline bool read_file(const fs::path &path, std::vector<uint8_t> &out, std::string &error) {
    return read_file_streaming(path, out, nullptr, nullptr, error);
}

inline bool write_all_to_fd(int fd, const uint8_t *data, size_t len,
                            std::string &error, const char *target,
                            const ByteProgressCallback &progress = ByteProgressCallback()) {
    const uint64_t total = (uint64_t)len;
    uint64_t written = 0;
    while (len > 0) {
        const size_t chunk = std::min(len, (size_t)1024 * 1024);
        const pipr_os::io_ssize_t n = pipr_os::write_fd(fd, data, chunk);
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
        written += (uint64_t)n;
        if (progress) progress(written, total);
    }
    return true;
}

inline bool write_stdout_bytes(const std::vector<uint8_t> &data, std::string &error,
                               const ByteProgressCallback &progress = ByteProgressCallback()) {
    return write_all_to_fd(STDOUT_FILENO, data.data(), data.size(), error, "stdout", progress);
}

inline bool validate_output_target(const fs::path &path, bool force, std::string &error) {
    pipr_os::FileStat st {};
    if (pipr_os::lstat_path(path, st) == 0) {
        if (S_ISLNK(st.st_mode)) {
            error = "refusing to overwrite symlink output: " + pipr_os::path_to_utf8(path);
            return false;
        }
        if (!S_ISREG(st.st_mode)) {
            error = "output exists and is not a regular file: " + pipr_os::path_to_utf8(path);
            return false;
        }
        if (!force) {
            error = "refusing to overwrite existing output " + pipr_os::path_to_utf8(path) + " (use -f/--force)";
            return false;
        }
        return true;
    }
    if (errno == ENOENT) return true;
    error = "cannot inspect output " + pipr_os::path_to_utf8(path) + ": " + std::strerror(errno);
    return false;
}

inline fs::path unique_output_path(const fs::path &path) {
    auto exists = [](const fs::path &p) {
        pipr_os::FileStat st {};
        return pipr_os::lstat_path(p, st) == 0;
    };
    if (!exists(path)) return path;
    const fs::path parent = path.parent_path();
    const std::string stem = pipr_os::path_to_utf8(path.stem());
    const std::string ext = pipr_os::path_to_utf8(path.extension());
    for (unsigned i = 2; i < 1000; ++i) {
        const fs::path candidate = parent / pipr_os::path_from_utf8(stem + " " + std::to_string(i) + ext);
        if (!exists(candidate)) return candidate;
    }
    return path;
}

inline bool write_file(const fs::path &path, const std::vector<uint8_t> &data,
                       std::string &error, bool force = false,
                       const ByteProgressCallback &progress = ByteProgressCallback()) {
    if (!validate_output_target(path, force, error)) return false;

    fs::path parent = path.parent_path();
    if (parent.empty()) parent = ".";
    const std::string leaf = pipr_os::path_to_utf8(path.filename());
    if (leaf.empty()) {
        error = "cannot derive output filename: " + pipr_os::path_to_utf8(path);
        return false;
    }
    const fs::path temp_pattern = parent / pipr_os::path_from_utf8("." + leaf + ".pipr-tmp.XXXXXX");
    fs::path temp_fs_path;
    int fd = -1;
    do {
        fd = pipr_os::create_temp_file(temp_pattern, temp_fs_path);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        error = "cannot create temporary output beside " + pipr_os::path_to_utf8(path) + ": " + std::strerror(errno);
        return false;
    }
    const std::string temp_string = pipr_os::path_to_utf8(temp_fs_path);
    auto cleanup = [&]() {
        if (fd >= 0) pipr_os::close_fd(fd);
        pipr_os::unlink_path(temp_fs_path);
    };

    mode_t output_mode = 0644;
    pipr_os::FileStat existing {};
    if (pipr_os::lstat_path(path, existing) == 0 && S_ISREG(existing.st_mode)) output_mode = existing.st_mode & 0777;
    if (pipr_os::fchmod_fd(fd, output_mode) != 0) {
        const int saved = errno;
        cleanup();
        error = "cannot set temporary output permissions for " + pipr_os::path_to_utf8(path) + ": " + std::strerror(saved);
        return false;
    }
    if (!write_all_to_fd(fd, data.data(), data.size(), error, temp_string.c_str(), progress)) {
        cleanup();
        return false;
    }
    if (pipr_os::fsync_fd(fd) != 0) {
        const int saved = errno;
        cleanup();
        error = "cannot synchronize output " + pipr_os::path_to_utf8(path) + ": " + std::strerror(saved);
        return false;
    }
    if (pipr_os::close_fd(fd) != 0) {
        fd = -1;
        const int saved = errno;
        cleanup();
        error = "cannot finish writing " + pipr_os::path_to_utf8(path) + ": " + std::strerror(saved);
        return false;
    }
    fd = -1;

    const int rename_rc = pipr_os::install_file_rename(temp_fs_path, path, force);
    if (rename_rc != 0) {
        const int saved = errno;
        pipr_os::unlink_path(temp_fs_path);
        if (!force && saved == EEXIST) {
            error = "refusing to overwrite existing output " + pipr_os::path_to_utf8(path) + " (use -f/--force)";
        } else {
            error = "cannot atomically install output " + pipr_os::path_to_utf8(path) + ": " + std::strerror(saved);
        }
        return false;
    }

    int dirfd = pipr_os::open_path(parent, O_RDONLY);
    if (dirfd >= 0) {
        pipr_os::fsync_fd(dirfd);
        pipr_os::close_fd(dirfd);
    }
    return true;
}

inline bool read_stdin_bounded(std::vector<uint8_t> &out, std::string &error,
                               const ByteProgressCallback &progress = ByteProgressCallback()) {
    out.clear();
    std::array<uint8_t, 1024 * 1024> buf {};
    while (true) {
        const pipr_os::io_ssize_t n = pipr_os::read_fd(STDIN_FILENO, buf.data(), buf.size());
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
        if (progress) progress((uint64_t)out.size(), EVENT_BYTES_UNKNOWN);
    }
}

inline void hash_memory(const std::vector<uint8_t> &data,
                        std::array<uint8_t, 32> &sha_out, uint32_t &crc_out, bool allow_thread = false,
                        const ByteProgressCallback &progress = ByteProgressCallback()) {
    // SHA-256 is one serial chain; CRC-32 runs beside it on a second thread
    // for large buffers so the integrity pass costs max(SHA, CRC), not the sum.
    // Progress callbacks require the serial chunked path; parallel CRC completion
    // cannot truthfully be reported byte-by-byte from these opaque one-shot APIs.
    if (allow_thread && !progress && data.size() >= (size_t{4} << 20)) {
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
        if (progress) progress((uint64_t)(pos + n), (uint64_t)data.size());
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
    pipr_os::steady_clock::time_point t = pipr_os::steady_clock::now();
    void mark(const char *what) {
        const auto now = pipr_os::steady_clock::now();
        if (stage_timing_enabled())
            std::fprintf(stderr, "[stage] %s %.3fs\n", what, std::chrono::duration<double>(now - t).count());
        t = now;
    }
};

// Newline-delimited JSON progress events.  The emitter deliberately has no
// percent fields or estimates: every doneBytes value is an exact cumulative
// count supplied by the instrumented I/O or hashing loop, and absent totalBytes
// means the total was not honestly knowable at that point.
struct ProgressEvents {
    bool enabled = false;
    std::string op;
    uint64_t seq = 0;

    void configure(bool on, const char *operation) {
        enabled = on;
        op = operation ? operation : "";
        seq = 0;
    }

    static std::string string_field(const char *name, const std::string &value) {
        return std::string(",\"") + name + "\":\"" + json_escape(value) + "\"";
    }

    static std::string u64_field(const char *name, uint64_t value) {
        return std::string(",\"") + name + "\":" + std::to_string(value);
    }

    void emit(const char *event, const std::string &fields = std::string()) {
        if (!enabled) return;
        std::string line = "{\"v\":1,\"seq\":" + std::to_string(++seq) +
                           ",\"event\":\"" + event + "\"";
        if (!op.empty()) line += ",\"op\":\"" + json_escape(op) + "\"";
        line += fields;
        line += "}\n";
        std::fwrite(line.data(), 1, line.size(), stderr);
        std::fflush(stderr);
    }

    void job_start(uint64_t input_bytes, const char *mode = nullptr) {
        std::string fields;
        if (input_bytes != EVENT_BYTES_UNKNOWN) fields += u64_field("inputBytes", input_bytes);
        if (mode) fields += string_field("mode", mode);
        emit("job-start", fields);
    }

    void stage_start(const char *stage, uint64_t total_bytes = EVENT_BYTES_UNKNOWN,
                     const std::string &extra = std::string()) {
        std::string fields = string_field("stage", stage);
        if (total_bytes != EVENT_BYTES_UNKNOWN) fields += u64_field("totalBytes", total_bytes);
        fields += extra;
        emit("stage-start", fields);
    }

    void progress(const char *stage, uint64_t done_bytes, uint64_t total_bytes) {
        std::string fields = string_field("stage", stage) + u64_field("doneBytes", done_bytes);
        if (total_bytes != EVENT_BYTES_UNKNOWN) fields += u64_field("totalBytes", total_bytes);
        emit("progress", fields);
    }

    void stage_end(const char *stage, bool ok, uint64_t done_bytes, uint64_t total_bytes,
                   const std::string &extra = std::string()) {
        std::string fields = string_field("stage", stage);
        fields += ok ? ",\"ok\":true" : ",\"ok\":false";
        if (done_bytes != EVENT_BYTES_UNKNOWN) fields += u64_field("doneBytes", done_bytes);
        if (total_bytes != EVENT_BYTES_UNKNOWN) fields += u64_field("totalBytes", total_bytes);
        fields += extra;
        emit("stage-end", fields);
    }

    void result(const std::string &result_fields) {
        emit("result", "," + result_fields);
    }

    void error(const std::string &message, const char *stage = nullptr) {
        std::string fields;
        if (stage) fields += string_field("stage", stage);
        fields += string_field("message", message);
        emit("error", fields);
    }
};

inline ProgressEvents &progress_events() {
    static ProgressEvents events;
    return events;
}

inline bool cli_requests_events(int argc, char **argv) {
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--events") return true;
    }
    return false;
}

inline void report_cli_error(const std::string &message, const char *stage = nullptr) {
    if (progress_events().enabled) progress_events().error(message, stage);
    else std::fprintf(stderr, "pipr: %s\n", message.c_str());
}

// Coalesce noisy write/read syscalls without ever interpolating.  Intermediate
// events are exact cumulative snapshots; the terminal byte count is carried by
// stage-end rather than duplicated as a final progress line.
struct EventProgressReporter {
    const char *stage = "";
    uint64_t last_done = 0;
    pipr_os::steady_clock::time_point last_emit = pipr_os::steady_clock::now();

    explicit EventProgressReporter(const char *stage_name) : stage(stage_name) {}

    void operator()(uint64_t done, uint64_t total) {
        if (!progress_events().enabled || done == last_done) return;
        if (total != EVENT_BYTES_UNKNOWN && done == total) return;
        const auto now = pipr_os::steady_clock::now();
        const bool enough_bytes = done - last_done >= (uint64_t)1024 * 1024;
        const bool enough_time = std::chrono::duration<double>(now - last_emit).count() >= 0.1;
        if (!enough_bytes && !enough_time) return;
        progress_events().progress(stage, done, total);
        last_done = done;
        last_emit = now;
    }

    ByteProgressCallback callback() {
        if (!progress_events().enabled) return ByteProgressCallback();
        return [this](uint64_t done, uint64_t total) { (*this)(done, total); };
    }
};

inline uint64_t file_size_or_unknown(const std::string &path) {
    if (path == "-") return EVENT_BYTES_UNKNOWN;
    std::error_code ec;
    const uintmax_t size = fs::file_size(cli_path(path), ec);
    return ec || size > UINT64_MAX ? EVENT_BYTES_UNKNOWN : (uint64_t)size;
}

inline uint64_t solid_output_size_or_unknown(const std::vector<uint8_t> &stream) {
    pipr_solid::ParseResult parsed = pipr_solid::parse_manifest(stream.data(), stream.size());
    if (!parsed.ok) return EVENT_BYTES_UNKNOWN;
    uint64_t total = 0;
    for (const pipr_solid::Entry &e : parsed.manifest.entries) {
        if (e.type != pipr_solid::EntryType::File) continue;
        if (UINT64_MAX - total < e.size) return EVENT_BYTES_UNKNOWN;
        total += e.size;
    }
    return total;
}

inline EncodedPayload encode_store_backend_impl(Mode mode, const std::vector<uint8_t> &input) {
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

inline EncodedPayload encode_store_backend(Mode mode, const std::vector<uint8_t> &input) {
    const std::string mode_field = ProgressEvents::string_field("mode", mode_name(mode));
    progress_events().stage_start("backend-store", (uint64_t)input.size(), mode_field);
    EncodedPayload out = encode_store_backend_impl(mode, input);
    std::string end_extra = mode_field;
    if (out.ok) end_extra += ProgressEvents::u64_field("outputBytes", (uint64_t)out.bytes.size());
    progress_events().stage_end("backend-store", out.ok, out.ok ? (uint64_t)input.size() : EVENT_BYTES_UNKNOWN,
                                (uint64_t)input.size(), end_extra);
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

inline Mode resolve_user_mode(Mode requested, const std::vector<uint8_t> &raw, bool solid = false) {
    if (requested != Mode::Auto && requested != Mode::Smallest) return requested;
    if (raw.empty()) return Mode::Fast;
    const InputProfile p = profile_input(raw);
    const bool incompressible = p.probe_ratio > 0.92 || (p.compressed_container && p.probe_ratio > 0.80);
    const bool compressible = p.probe_ratio < 0.88;
    constexpr size_t MiB = 1024u * 1024u;

    if (p.text) {
        if (requested == Mode::Smallest) return raw.size() <= 2u * MiB ? Mode::Max : Mode::Swift;
        if (raw.size() < 128u * 1024u) return Mode::Cmx;
        if (raw.size() > 8u * MiB) {
            std::vector<uint8_t> probe = distributed_probe(raw, 256u * 1024u);
            pipr_lzp::CompressResult fast_probe = pipr_lzp::compress_buffer(probe.data(), probe.size(), 1, 0);
            pipr_lcm::Params swift_prm;
            swift_prm.lanes = 1;
            const std::vector<uint8_t> swift_probe = pipr_lcm::compress(probe.data(), probe.size(), swift_prm);
            if (fast_probe.ok && !swift_probe.empty() &&
                (double)swift_probe.size() > (double)fast_probe.archive.size() * 0.90) {
                return Mode::Fast;
            }
        }
        return Mode::Swift;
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
    if (compressible && raw.size() > 8u * MiB) return Mode::Fast;
    if (compressible && raw.size() <= 8u * MiB) {
        if (raw.size() >= 512u * 1024u) {
            std::vector<uint8_t> probe = distributed_probe(raw, 32u * 1024u);
            pipr_lzp::CompressResult fast_probe = pipr_lzp::compress_buffer(probe.data(), probe.size(), 1, 0);
            pipr_fastcm::CompressResult turbo_probe;
            const bool turbo_ok = pipr_fastcm::compress_memory(probe.data(), probe.size(), 1, turbo_probe);
            if (fast_probe.ok && turbo_ok) {
                // Automatic is time-aware: Turbo must win by a real margin, not
                // merely tie the fast engine.  Solid streams get a slightly
                // lower threshold because cross-file context often continues
                // paying off beyond the distributed probe.
                const double required_savings = solid ? 0.02 : 0.03;
                const double fast_size = (double)fast_probe.archive.size();
                const double turbo_size = (double)turbo_probe.data.size();
                if (turbo_size > fast_size * (1.0 - required_savings)) return Mode::Fast;
            } else if (p.probe_ratio > 0.86) {
                return Mode::Fast;
            }
        }
        return Mode::Turbo;
    }
    return Mode::Fast;
}

inline bool fast_hutter_candidate(const std::vector<uint8_t> &input) noexcept {
    if (input.size() < 4ull * 1024ull * 1024ull) return false;
    std::array<uint64_t, 256> freq{};
    constexpr size_t kProbeBytes = 256u * 1024u;
    constexpr size_t kPieces = 4;
    const size_t probe_len = std::min(input.size(), kProbeBytes);
    const size_t piece = std::max<size_t>(1, probe_len / kPieces);
    size_t seen = 0;
    for (size_t i = 0; i < kPieces && seen < probe_len; ++i) {
        const size_t pos = input.size() <= piece ? 0 : ((input.size() - piece) * i) / (kPieces - 1);
        const size_t take = std::min(piece, input.size() - pos);
        for (size_t j = 0; j < take; ++j) ++freq[input[pos + j]];
        seen += take;
    }
    if (!seen) return false;
    double entropy = 0.0;
    for (uint64_t count : freq) {
        if (!count) continue;
        const double q = (double)count / (double)seen;
        entropy -= q * std::log2(q);
    }
    return entropy < 5.60;
}

inline EncodedPayload encode_backend_impl(Mode mode, const std::vector<uint8_t> &input, int threads) {
    EncodedPayload out;
    try {
        if (mode == Mode::Swift) {
            const auto t0 = pipr_os::steady_clock::now();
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
            out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
        } else if (mode == Mode::Fast) {
            if (fast_hutter_candidate(input)) {
                const auto t0 = pipr_os::steady_clock::now();
                pipr_hutter::Options hopt;
                hopt.lanes = 8;
                hopt.threads = threads;
                if (!pipr_hutter::compress(input.data(), input.size(), hopt, out.bytes)) {
                    out.error = "fast lane compression failed";
                    return out;
                }
                out.backend = (int)Backend::Hutter;
                out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
            } else {
                pipr_lzp::CompressResult r = pipr_lzp::compress_buffer(input.data(), input.size(), threads, 0);
                if (!r.ok) {
                    out.error = r.error.empty() ? "fast backend compression failed" : r.error;
                    return out;
                }
                out.bytes = std::move(r.archive);
                out.seconds = r.total_seconds;
            }
        } else if (mode == Mode::Pcm) {
            auto t0 = pipr_os::steady_clock::now();
            out.bytes = pipr_pcm::compress(input.data(), input.size(), std::max(1, threads));
            out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
        } else if (mode == Mode::Hutter) {
            const auto t0 = pipr_os::steady_clock::now();
            pipr_hutter::Options hopt;
            hopt.lanes = 8;  // fixed: the archive does not depend on the thread count
            hopt.threads = threads;
            if (!pipr_hutter::compress(input.data(), input.size(), hopt, out.bytes)) {
                out.error = "hutter backend compression failed";
                return out;
            }
            out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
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
            const auto t0 = pipr_os::steady_clock::now();
            out.bytes = pipr_tcm::container_compress(input.data(), input.size());
            out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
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

// Several experimental backends still write legacy plain-text diagnostics
// directly to stderr when handed corrupt input.  In --events mode stderr is a
// machine-readable event stream, so silence those leaf diagnostics only for
// the synchronous backend call; v2 emits its own structured error afterwards.
class BackendStderrSilencer {
public:
    explicit BackendStderrSilencer(bool active) {
        if (!active) return;
        std::fflush(stderr);
        saved_fd_ = pipr_os::dup_fd(STDERR_FILENO);
        if (saved_fd_ < 0) return;
#if defined(_WIN32)
        const int devnull = pipr_os::open_cpath("NUL", O_WRONLY);
#else
        const int devnull = pipr_os::open_cpath("/dev/null", O_WRONLY);
#endif
        if (devnull < 0 || pipr_os::dup2_fd(devnull, STDERR_FILENO) < 0) {
            if (devnull >= 0) pipr_os::close_fd(devnull);
            pipr_os::close_fd(saved_fd_);
            saved_fd_ = -1;
            return;
        }
        pipr_os::close_fd(devnull);
    }
    BackendStderrSilencer(const BackendStderrSilencer &) = delete;
    BackendStderrSilencer &operator=(const BackendStderrSilencer &) = delete;
    ~BackendStderrSilencer() {
        if (saved_fd_ < 0) return;
        std::fflush(stderr);
        if (pipr_os::dup2_fd(saved_fd_, STDERR_FILENO) >= 0) pipr_os::close_fd(saved_fd_);
    }
private:
    int saved_fd_ = -1;
};

inline EncodedPayload encode_backend(Mode mode, const std::vector<uint8_t> &input, int threads) {
    const std::string mode_field = ProgressEvents::string_field("mode", mode_name(mode));
    progress_events().stage_start("backend-compress", (uint64_t)input.size(), mode_field);
    EncodedPayload out;
    {
        const BackendStderrSilencer stderr_silencer(progress_events().enabled);
        out = encode_backend_impl(mode, input, threads);
    }
    std::string end_extra = mode_field;
    if (out.ok) end_extra += ProgressEvents::u64_field("outputBytes", (uint64_t)out.bytes.size());
    progress_events().stage_end("backend-compress", out.ok, out.ok ? (uint64_t)input.size() : EVENT_BYTES_UNKNOWN,
                                (uint64_t)input.size(), end_extra);
    return out;
}

inline EncodedPayload decode_backend_impl(Backend backend, const uint8_t *data, size_t size, int threads) {
    EncodedPayload out;
    try {
        if (backend == Backend::Swift) {
            const auto t0 = pipr_os::steady_clock::now();
            std::string err;
            if (!pipr_lcm::decompress(data, size, out.bytes, err, threads)) {
                out.error = err.empty() ? "swift backend decompression failed" : err;
                return out;
            }
            out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
        } else if (backend == Backend::Fast) {
            pipr_lzp::DecompressResult r = pipr_lzp::decompress_buffer(data, size, threads);
            if (!r.ok) {
                out.error = r.error.empty() ? "fast backend decompression failed" : r.error;
                return out;
            }
            out.bytes = std::move(r.data);
            out.seconds = r.total_seconds;
        } else if (backend == Backend::Turbo && pipr_pcm::is_pcm(data, size)) {
            auto t0 = pipr_os::steady_clock::now();
            out.bytes = pipr_pcm::decompress(data, size);
            out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
        } else if (backend == Backend::Hutter) {
            const auto t0 = pipr_os::steady_clock::now();
            std::string err;
            if (!pipr_hutter::decompress(data, size, threads, out.bytes, err)) {
                out.error = err.empty() ? "hutter backend decompression failed" : err;
                return out;
            }
            out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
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
                const auto t0 = pipr_os::steady_clock::now();
                std::string err;
                if (!pipr_tcm::container_decompress(data, size, out.bytes, err)) {
                    out.error = "tcm backend decompression failed: " + err;
                    return out;
                }
                out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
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

inline EncodedPayload decode_backend(Backend backend, const uint8_t *data, size_t size, int threads) {
    const std::string backend_field = ProgressEvents::string_field("backend", backend_name(backend));
    progress_events().stage_start("backend-decompress", (uint64_t)size, backend_field);
    EncodedPayload out;
    {
        const BackendStderrSilencer stderr_silencer(progress_events().enabled);
        out = decode_backend_impl(backend, data, size, threads);
    }
    std::string end_extra = backend_field;
    if (out.ok) end_extra += ProgressEvents::u64_field("outputBytes", (uint64_t)out.bytes.size());
    progress_events().stage_end("backend-decompress", out.ok, out.ok ? (uint64_t)size : EVENT_BYTES_UNKNOWN,
                                (uint64_t)size, end_extra);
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
    auto t0 = pipr_os::steady_clock::now();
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
        const std::string kind_field = ProgressEvents::string_field("kind", "wrt");
        progress_events().stage_start("filter-invert", (uint64_t)decoded.bytes.size(), kind_field);
        if (!pipr_wrt::inverse(decoded.bytes, raw, std::max(1, threads))) {
            progress_events().stage_end("filter-invert", false, EVENT_BYTES_UNKNOWN,
                                        (uint64_t)decoded.bytes.size(), kind_field);
            out.error = "WRT text transform inversion failed";
            return out;
        }
        progress_events().stage_end("filter-invert", true, (uint64_t)decoded.bytes.size(),
                                    (uint64_t)decoded.bytes.size(),
                                    kind_field + ProgressEvents::u64_field("outputBytes", (uint64_t)raw.size()));
        dtt.mark("dec-wrt-inverse");
    } else if (out.info.filters) {
        const std::string kind_field = ProgressEvents::string_field("kind", "reversible");
        progress_events().stage_start("filter-invert", (uint64_t)decoded.bytes.size(), kind_field);
        if (!pipr_filters::invert(decoded.bytes.data(), decoded.bytes.size(), meta,
                                  (size_t)out.info.filter_meta_size, raw)) {
            progress_events().stage_end("filter-invert", false, EVENT_BYTES_UNKNOWN,
                                        (uint64_t)decoded.bytes.size(), kind_field);
            out.error = "reversible filter inversion failed";
            return out;
        }
        progress_events().stage_end("filter-invert", true, (uint64_t)decoded.bytes.size(),
                                    (uint64_t)decoded.bytes.size(),
                                    kind_field + ProgressEvents::u64_field("outputBytes", (uint64_t)raw.size()));
    } else {
        raw = std::move(decoded.bytes);
    }
    if (raw.size() != out.info.raw_size) {
        out.error = "raw payload length does not match PPR2 header";
        return out;
    }

    std::array<uint8_t, 32> sha{};
    uint32_t crc = 0;
    progress_events().stage_start("verify-hash", (uint64_t)raw.size());
    EventProgressReporter verify_progress("verify-hash");
    hash_memory(raw, sha, crc, threads > 1, verify_progress.callback());
    dtt.mark("dec-hash");
    bool verification_ok = true;
    if (crc != out.info.raw_crc32) {
        out.error = "CRC-32 mismatch: archive integrity check failed";
        verification_ok = false;
    } else if (sha != out.info.raw_sha256) {
        out.error = "SHA-256 mismatch: archive integrity check failed";
        verification_ok = false;
    }
    progress_events().stage_end("verify-hash", verification_ok, (uint64_t)raw.size(), (uint64_t)raw.size());
    if (!verification_ok) return out;

    out.raw = std::move(raw);
    out.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
    out.ok = true;
    return out;
}

inline bool path_is_regular_file_no_symlink(const fs::path &path, bool &is_file, bool &is_dir,
                                            std::string &error) {
    std::error_code ec;
    fs::file_status st = fs::symlink_status(path, ec);
    if (ec) {
        error = "cannot inspect input " + pipr_os::path_to_utf8(path) + ": " + ec.message();
        return false;
    }
    if (fs::is_symlink(st)) {
        error = "symlink input is not supported: " + pipr_os::path_to_utf8(path);
        return false;
    }
    is_file = fs::is_regular_file(st);
    is_dir = fs::is_directory(st);
    if (!is_file && !is_dir) {
        error = "input is neither a regular file nor a directory: " + pipr_os::path_to_utf8(path);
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
    auto t0 = pipr_os::steady_clock::now();
    stats.solid = solid;
    stats.mode = mode;
    stats.backend = backend_for_mode(mode);
    stats.raw_size = raw.size();
    stats.threads = threads;

    ArchiveInfo info;
    if (input_name && !input_name->empty()) {
        if (!valid_stored_name(*input_name)) {
            error = "input name is not portable enough to store safely: " + cli_escape(*input_name);
            return false;
        }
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
        progress_events().stage_start("hash", (uint64_t)raw.size());
        EventProgressReporter hash_progress("hash");
        hash_memory(raw, info.raw_sha256, info.raw_crc32, false, hash_progress.callback());
        progress_events().stage_end("hash", true, (uint64_t)raw.size(), (uint64_t)raw.size());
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
        progress_events().stage_start("filter-apply", (uint64_t)raw.size());
        pipr_filters::ApplyResult filtered = pipr_filters::apply(raw, fopt);
        progress_events().stage_end("filter-apply", true, (uint64_t)raw.size(), (uint64_t)raw.size(),
                                    ProgressEvents::u64_field("outputBytes", (uint64_t)filtered.data.size()));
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
            // Sparse filter hits cannot repay a second whole-input compression
            // pass in fast mode.  Below ten percent coverage the possible
            // savings are small compared with the near doubling of send time.
            const bool skip_tiny_large_fast =
                (mode == Mode::Fast || mode == Mode::Hutter) && raw.size() >= 4u * 1024u * 1024u &&
                !whole_file_filter && touched_bytes * 10u < raw.size();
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

    // Learned-dictionary text transform (pipr_wrt.hpp) in front of large fast
    // and pcm inputs, where the dictionary cost can be amortized.  It bypasses
    // itself on non-text; the selection policy below decides whether the
    // transformed archive needs a full comparison against the unfiltered result.
    stt.mark("enc-filters");
    const bool wrt_try = (mode == Mode::Fast && raw.size() >= 16u * 1024u * 1024u) ||
                         (mode == Mode::Pcm && raw.size() >= 16u * 1024u * 1024u);
    if (!split_store_lane && enable_filters && !solid && !use_filters && wrt_try) {
        pipr_wrt::Options wopt = pipr_wrt::backend_options(false);
        wopt.threads = std::max(1, threads);
        std::vector<uint8_t> wbuf;
        pipr_wrt::Stats wst;
        progress_events().stage_start("wrt-forward", (uint64_t)raw.size());
        pipr_wrt::forward(raw, wbuf, wopt, &wst);
        progress_events().stage_end("wrt-forward", true, (uint64_t)raw.size(), (uint64_t)raw.size(),
                                    ProgressEvents::u64_field("outputBytes", (uint64_t)wbuf.size()));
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
            // Cheap gate for inputs below the trial size: when the transform
            // removes more than a quarter of the symbols, treat the input as
            // word-dominated text and skip the raw comparison encode.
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
        if ((uint8_t)info.backend >= 4u) info.container_version = FORMAT_VERSION_LANES;
        else if (!info.store_lane) info.container_version = FORMAT_VERSION;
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
    stats.seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - t0).count();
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

inline std::string recipient_note(bool encrypted) {
    std::string note = "I sent you a pipr file. Open https://alx8g.github.io/pipr/ and choose the file. It may be in your Downloads folder. The page opens it on your device. You do not need to install anything, and the file is not uploaded.";
    if (encrypted) note += " It needs the password I sent separately.";
    return note;
}

inline void print_recipient_note(bool encrypted) {
    std::fprintf(stderr, "  recipient note (copy the next line):\n%s\n", recipient_note(encrypted).c_str());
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
    Mode mode = Mode::Fast;
    int threads = 0;
    bool no_filter = false;
    bool force = false;
    bool quiet = false;
    bool stdout_output = false;
    bool unique_output = false;
    bool json_output = false;
    bool events = false;
    bool encrypt = false;
    bool password_stdin = false;
    bool plaintext_zip = false;
    bool help = false;
};

inline void print_version() {
    std::printf("pipr %s\n", PIPR_VERSION);
    std::printf("commit: %s\n", PIPR_COMMIT);
    std::printf("formats: PPR2 %u,%u,%u; PSLD 1,2; PPRX %u,%u\n",
                (unsigned)FORMAT_VERSION, (unsigned)FORMAT_VERSION_LANES,
                (unsigned)FORMAT_VERSION_NAMES, (unsigned)pipr_crypt::kVersion1,
                (unsigned)pipr_crypt::kVersion2);
}

inline void usage(const char *argv0) {
    std::printf(
        "pipr -- Pied Piper unified lossless archiver\n"
        "\n"
        "Usage:\n"
        "  %s c [options] <input> [more inputs...] <output.pipr>\n"
        "  %s c [options] <input> [more inputs...] -o <output.pipr>\n"
        "  %s c [options] <input>                  # writes <input>.pipr\n"
        "  %s d [options] <archive.pipr> [output-path]\n"
        "  %s tozip [options] <archive.pipr> [output.zip]\n"
        "  %s l|list|info <archive.pipr>\n"
        "  %s t [options] <archive.pipr>\n"
        "  %s --version\n"
        "\n"
        "Compression modes:\n"
        "  -1, --mode fast       fast engine: minimum latency (default)\n"
        "      --mode auto        automatic routing\n"
        "      --mode smallest    maximum practical compression\n"
        "\n"
        "Options:\n"
        "  -T, --threads N       worker threads (default: auto, 1T under 1.5 MiB, max 8T)\n"
        "      --no-filter       disable reversible executable/media/base64 filters\n"
        "  -c, --stdout          write archive/output bytes to stdout (same as output '-')\n"
        "  -f, --force           overwrite an existing regular output file (never a symlink)\n"
        "      --unique          choose a non-conflicting default extraction output name\n"
        "      --json            print a machine-readable result object to stdout\n"
        "      --events          emit newline-delimited JSON events to stderr (machine diagnostics)\n"
        "      --encrypt         encrypt a pipr archive with scrypt and AES-256-GCM\n"
        "      --password-stdin  read the encryption password as one stdin line\n"
        "      --plaintext-zip   permit conversion of an encrypted pipr archive to plaintext ZIP\n"
        "  -q, --quiet           suppress non-error status output on stderr\n"
        "  -h, --help            show this help\n"
        "\n"
        "Use '-' as an input or output path for stdin/stdout.  Binary stdout is kept\n"
        "pure: normal status output always goes to stderr.  stdin input is streamed\n"
        "in 1 MiB chunks with a 256 MiB safety bound.  Outputs are not overwritten\n"
        "unless -f/--force or --unique is given.  Archives are self-describing PPR2 files: decode\n"
        "auto-selects backend, solid/single extraction, inverse filters, and verifies\n"
        "SHA-256 + CRC-32.  An output name ending in .zip creates a ZIP32 archive;\n"
        "ZIP output uses deflate and maps fast/auto/smallest to speed/size presets.\n",
        argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0);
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
    // Research backends remain accepted for regression fixtures and existing
    // scripts, while the product help advertises only fast, auto, and smallest.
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
    else if (a == "--events") opt.events = true;
    else if (a == "--encrypt") opt.encrypt = true;
    else if (a == "--password-stdin") opt.password_stdin = true;
    else if (a == "-h" || a == "--help") opt.help = true;
    else return true;
    matched = true;
    return true;
}


inline void wipe_password(std::string &password) noexcept {
    if (!password.empty()) pipr_scrypt::secure_zero(password.data(), password.size());
    password.clear();
}

inline bool read_password_stdin_line(std::string &password, std::string &error) {
    password.clear();
    char ch;
    while (password.size() < 4096) {
        const pipr_os::io_ssize_t n = pipr_os::read_fd(STDIN_FILENO, &ch, 1);
        if (n < 0) {
            if (errno == EINTR) continue;
            error = std::string("failed reading password from stdin: ") + std::strerror(errno);
            return false;
        }
        if (n == 0 || ch == '\n') break;
        if (ch != '\r') password.push_back(ch);
    }
    if (password.empty()) {
        error = "empty password";
        return false;
    }
    return true;
}

inline bool acquire_password(bool encryption, bool password_stdin, std::string &password, std::string &error) {
    if (password_stdin) return read_password_stdin_line(password, error);
    if (!pipr_os::isatty_fd(STDIN_FILENO)) {
        error = "password required; use --password-stdin for noninteractive operation";
        return false;
    }
    const char *first = pipr_os::getpass(encryption ? "New archive password: " : "Archive password: ");
    if (!first || !*first) {
        error = "empty password";
        return false;
    }
    password = first;
    if (encryption) {
        const char *second = pipr_os::getpass("Confirm archive password: ");
        if (!second || password != second) {
            wipe_password(password);
            error = "password confirmation did not match";
            return false;
        }
    }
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
    const fs::path absolute = fs::absolute(cli_path(path), ec);
    return ec ? path : pipr_os::path_to_utf8(absolute.lexically_normal());
}

inline std::string machine_result_fields(const char *operation, const std::vector<std::string> &outputs,
                                         uint64_t input_bytes, uint64_t output_bytes, double seconds) {
    std::string fields = std::string("\"operation\":\"") + json_escape(operation) + "\",\"outputs\":[";
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (i) fields.push_back(',');
        fields += "\"" + json_escape(absolute_json_path(outputs[i])) + "\"";
    }
    char numbers[160];
    std::snprintf(numbers, sizeof(numbers), "],\"inputBytes\":%llu,\"outputBytes\":%llu,\"seconds\":%.6f",
                  (unsigned long long)input_bytes, (unsigned long long)output_bytes, seconds);
    fields += numbers;
    return fields;
}

inline void report_machine_result(bool print_stdout, const char *operation,
                                  const std::vector<std::string> &outputs,
                                  uint64_t input_bytes, uint64_t output_bytes, double seconds) {
    const std::string fields = machine_result_fields(operation, outputs, input_bytes, output_bytes, seconds);
    if (print_stdout) std::printf("{\"v\":1,%s}\n", fields.c_str());
    progress_events().result(fields);
}

inline int cmd_compress(int argc, char **argv) {
    progress_events().configure(cli_requests_events(argc, argv), "compress");
    CliOptions opt;
    std::vector<std::string> positional;
    std::string output;
    bool output_option = false;
    std::string error;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-o" || a == "--output") {
            if (i + 1 >= argc) {
                report_cli_error("missing value for " + a);
                return 2;
            }
            if (output_option) {
                report_cli_error("output specified more than once");
                return 2;
            }
            output_option = true;
            output = argv[++i];
            continue;
        }
        if (is_option_token(a)) {
            bool matched = false;
            if (!parse_common_option(i, argc, argv, opt, error, matched)) {
                report_cli_error(error);
                return 2;
            }
            if (matched) continue;
            report_cli_error("unknown option " + a);
            return 2;
        }
        positional.push_back(a);
    }
    if (opt.events) opt.quiet = true;
    if (opt.help) {
        usage(argv[0]);
        return 0;
    }

    if (opt.stdout_output) {
        if (output_option) {
            report_cli_error("cannot combine -c/--stdout with -o/--output");
            return 2;
        }
        output = "-";
    } else if (!output_option) {
        if (positional.empty()) {
            report_cli_error("compress requires at least one input");
            return 2;
        }
        if (positional.size() == 1) {
            if (positional[0] == "-") {
                report_cli_error("stdin compression requires an explicit output path or '-'");
                return 2;
            }
            output = positional[0] + ".pipr";
        } else {
            output = positional.back();
            positional.pop_back();
        }
    }
    if (positional.empty()) {
        report_cli_error("no input paths");
        return 2;
    }
    if (output.empty()) {
        report_cli_error("empty output path");
        return 2;
    }

    const bool output_stdout = output == "-";
    if (opt.json_output && output_stdout) {
        report_cli_error("cannot combine --json with binary stdout output");
        return 2;
    }
    const size_t stdin_inputs = (size_t)std::count(positional.begin(), positional.end(), "-");
    if (stdin_inputs > 1 || (stdin_inputs == 1 && positional.size() != 1)) {
        report_cli_error("stdin input '-' cannot be combined with other input paths");
        return 2;
    }
    const bool input_stdin = stdin_inputs == 1;

    if (!output_stdout) {
        const fs::path output_absolute = fs::absolute(cli_path(output)).lexically_normal();
        for (const std::string &input : positional) {
            if (input != "-" && fs::absolute(cli_path(input)).lexically_normal() == output_absolute) {
                report_cli_error("refusing to use an input file as its own output");
                return 1;
            }
        }
    }
    if (!output_stdout && !validate_output_target(cli_path(output), opt.force, error)) {
        report_cli_error(error);
        return 1;
    }

    std::vector<fs::path> inputs;
    inputs.reserve(positional.size());
    bool any_directory = false;
    bool any_multi = positional.size() > 1;
    if (!input_stdin) {
        for (const std::string &s : positional) {
            fs::path p = cli_path(s);
            bool is_file = false, is_dir = false;
            if (!path_is_regular_file_no_symlink(p, is_file, is_dir, error)) {
                report_cli_error(error);
                return 1;
            }
            any_directory = any_directory || is_dir;
            inputs.push_back(p);
        }
    }

    const bool solid = !input_stdin && (any_directory || any_multi);
    uint64_t job_input_bytes = EVENT_BYTES_UNKNOWN;
    if (!input_stdin && !any_directory) {
        uint64_t total = 0;
        bool known = true;
        for (const fs::path &input : inputs) {
            const uint64_t size = file_size_or_unknown(pipr_os::path_to_utf8(input));
            if (size == EVENT_BYTES_UNKNOWN || UINT64_MAX - total < size) {
                known = false;
                break;
            }
            total += size;
        }
        if (known) job_input_bytes = total;
    }
    progress_events().job_start(job_input_bytes, mode_name(opt.mode));

    if (!output_stdout && ends_with_case_insensitive(output, ".zip")) {
#ifdef PIPR_NO_ZIP_WRITE
        report_cli_error("ZIP support is disabled in this build");
        return 2;
#else
        if (opt.encrypt) {
            report_cli_error("ZIP creation does not support pipr encryption; use pipr format");
            return 2;
        }
        if (input_stdin) {
            report_cli_error("ZIP creation requires filesystem input paths");
            return 1;
        }
        pipr_zip_write::WriteOptions zip_options;
        zip_options.overwrite_output = opt.force;
        zip_options.name_collision_policy = pipr_zip_write::NameCollisionPolicy::make_unique;
        if (opt.mode == Mode::Fast) zip_options.compression = pipr_zip_write::CompressionPreset::fast;
        else if (opt.mode == Mode::Smallest || opt.mode == Mode::Balanced || opt.mode == Mode::Ultra || opt.mode == Mode::Max)
            zip_options.compression = pipr_zip_write::CompressionPreset::smallest;
        else zip_options.compression = pipr_zip_write::CompressionPreset::automatic;

        progress_events().stage_start("zip-write");
        EventProgressReporter zip_progress("zip-write");
        zip_options.progress = zip_progress.callback();
        const auto zip_t0 = pipr_os::steady_clock::now();
        pipr_zip_write::WriteResult zr = pipr_zip_write::write(positional, output, zip_options);
        const double zip_seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - zip_t0).count();
        if (!zr.ok) {
            progress_events().stage_end("zip-write", false, EVENT_BYTES_UNKNOWN, EVENT_BYTES_UNKNOWN);
            report_cli_error("ZIP creation failed: " + zr.error, "zip-write");
            return 1;
        }
        progress_events().stage_end("zip-write", true, zr.uncompressed_bytes, zr.uncompressed_bytes,
                                    ProgressEvents::u64_field("outputBytes", zr.output_bytes));
        report_machine_result(opt.json_output, "compress", {zr.output_path}, zr.uncompressed_bytes, zr.output_bytes, zip_seconds);
        if (!opt.quiet) {
            std::fprintf(stderr, "pipr: wrote ZIP output=%s\n", zr.output_path.c_str());
            std::fprintf(stderr, "  input=%llu files, %llu dirs, %llu bytes  output=%llu bytes  time=%.3fs\n",
                         (unsigned long long)zr.files, (unsigned long long)zr.directories,
                         (unsigned long long)zr.uncompressed_bytes, (unsigned long long)zr.output_bytes, zip_seconds);
        }
        return 0;
#endif
    }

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
        progress_events().stage_start("input-read");
        EventProgressReporter input_progress("input-read");
        if (!read_stdin_bounded(raw, error, input_progress.callback())) {
            progress_events().stage_end("input-read", false, EVENT_BYTES_UNKNOWN, EVENT_BYTES_UNKNOWN);
            report_cli_error(error, "input-read");
            return 1;
        }
        progress_events().stage_end("input-read", true, (uint64_t)raw.size(), (uint64_t)raw.size());
        file_count = 1;
    } else if (solid) {
        progress_events().stage_start("solid-pack");
        EventProgressReporter pack_progress("solid-pack");
        pipr_solid::PackOptions solid_options;
        solid_options.per_file_filters = !opt.no_filter;
        solid_options.progress = pack_progress.callback();
        pipr_solid::PackResult packed = pipr_solid::pack_inputs(inputs, solid_options);
        if (!packed.ok) {
            progress_events().stage_end("solid-pack", false, EVENT_BYTES_UNKNOWN, EVENT_BYTES_UNKNOWN);
            report_cli_error("solid packing failed: " + packed.error, "solid-pack");
            return 1;
        }
        uint64_t solid_input_bytes = 0;
        for (const pipr_solid::Entry &e : packed.manifest.entries) {
            if (e.type == pipr_solid::EntryType::File) solid_input_bytes += e.size;
        }
        progress_events().stage_end("solid-pack", true, solid_input_bytes, solid_input_bytes,
                                    ProgressEvents::u64_field("outputBytes", (uint64_t)packed.stream.size()));
        solid_bypass_size = packed.manifest.bypass_size;
        solid_filtered_files = packed.manifest.filtered_files;
        raw = std::move(packed.stream);
        file_count = packed.manifest.file_count;
        dir_count = packed.manifest.directory_count;
    } else {
        const uint64_t input_total = file_size_or_unknown(pipr_os::path_to_utf8(inputs[0]));
        progress_events().stage_start("input-read-hash", input_total);
        EventProgressReporter input_progress("input-read-hash");
        pipr_solid::Sha256 sha;
        pipr_solid::Crc32 crc;
        if (!read_file_streaming(inputs[0], raw, &sha, &crc, error, input_progress.callback())) {
            progress_events().stage_end("input-read-hash", false, EVENT_BYTES_UNKNOWN, input_total);
            report_cli_error(error, "input-read-hash");
            return 1;
        }
        progress_events().stage_end("input-read-hash", true, (uint64_t)raw.size(), (uint64_t)raw.size());
        input_sha = sha.final();
        input_crc = crc.value();
        have_input_hash = true;
        file_count = 1;
    }

    const Mode requested_mode = opt.mode;
    const Mode effective_mode = resolve_user_mode(requested_mode, raw, solid);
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
        report_cli_error("compression failed: " + error);
        return 1;
    }
    st.file_count = file_count;
    st.directory_count = dir_count;
    if (solid && !opt.no_filter && solid_filtered_files) st.filters = true;
    if (opt.encrypt) {
        std::string password;
        if (!acquire_password(true, opt.password_stdin, password, error)) {
            report_cli_error(error, "encrypt");
            return 1;
        }
        progress_events().stage_start("encrypt");
        std::vector<uint8_t> encrypted_archive;
        const bool encrypted = pipr_crypt::encrypt_container(archive, password, encrypted_archive, error);
        wipe_password(password);
        if (!encrypted) {
            progress_events().stage_end("encrypt", false, EVENT_BYTES_UNKNOWN, EVENT_BYTES_UNKNOWN);
            report_cli_error(error, "encrypt");
            return 1;
        }
        archive = std::move(encrypted_archive);
        progress_events().stage_end("encrypt", true, EVENT_BYTES_UNKNOWN, EVENT_BYTES_UNKNOWN);
    }
    progress_events().stage_start("output-write", (uint64_t)archive.size());
    EventProgressReporter write_progress("output-write");
    bool write_ok = false;
    if (output_stdout) {
        write_ok = write_stdout_bytes(archive, error, write_progress.callback());
    } else {
        write_ok = write_file(cli_path(output), archive, error, opt.force, write_progress.callback());
    }
    if (!write_ok) {
        progress_events().stage_end("output-write", false, EVENT_BYTES_UNKNOWN, (uint64_t)archive.size());
        report_cli_error(error, "output-write");
        return 1;
    }
    progress_events().stage_end("output-write", true, (uint64_t)archive.size(), (uint64_t)archive.size());

    uint64_t input_original_bytes = raw.size();
    if (solid) {
        input_original_bytes = 0;
        pipr_solid::ParseResult packed_parse = pipr_solid::parse_manifest(raw.data(), raw.size());
        if (packed_parse.ok) {
            for (const pipr_solid::Entry &e : packed_parse.manifest.entries) input_original_bytes += e.size;
        }
    }
    report_machine_result(opt.json_output, "compress",
                          output_stdout ? std::vector<std::string>() : std::vector<std::string>{output},
                          input_original_bytes, archive.size(), st.seconds);
    if (!opt.quiet) {
        print_compress_summary(st, output_stdout ? "<stdout>" : output);
        print_recipient_note(opt.encrypt);
    }
    return 0;
}

inline bool load_and_decode(const std::string &archive_path, int threads,
                            std::vector<uint8_t> &archive, DecodedArchive &decoded,
                            bool password_stdin = false) {
    std::string error;
    const bool stdin_archive = archive_path == "-";
    const uint64_t archive_total = file_size_or_unknown(archive_path);
    progress_events().stage_start("archive-read", archive_total);
    EventProgressReporter archive_progress("archive-read");
    bool read_ok = false;
    if (stdin_archive) {
        read_ok = read_stdin_bounded(archive, error, archive_progress.callback());
    } else {
        read_ok = read_file_streaming(cli_path(archive_path), archive, nullptr, nullptr, error, archive_progress.callback());
    }
    if (!read_ok) {
        progress_events().stage_end("archive-read", false, EVENT_BYTES_UNKNOWN, archive_total);
        decoded.error = error;
        return false;
    }
    progress_events().stage_end("archive-read", true, (uint64_t)archive.size(), (uint64_t)archive.size());
    if (!archive.empty() && pipr_crypt::is_encrypted_container(archive.data(), archive.size())) {
        std::string password;
        if (!acquire_password(false, password_stdin, password, error)) {
            decoded.error = error;
            return false;
        }
        progress_events().stage_start("decrypt");
        std::vector<uint8_t> plain_archive;
        const bool decrypted = pipr_crypt::decrypt_container(archive, password, plain_archive, error);
        wipe_password(password);
        if (!decrypted) {
            progress_events().stage_end("decrypt", false, EVENT_BYTES_UNKNOWN, EVENT_BYTES_UNKNOWN);
            decoded.error = error;
            return false;
        }
        pipr_scrypt::secure_zero(archive.data(), archive.size());
        archive = std::move(plain_archive);
        progress_events().stage_end("decrypt", true, EVENT_BYTES_UNKNOWN, EVENT_BYTES_UNKNOWN);
    }
    decoded = decode_archive(archive, threads);
    return decoded.ok;
}

inline bool looks_like_zip_file(const std::string &path) {
    int fd = pipr_os::open_path(pipr_os::path_from_utf8(path), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    pipr_os::FileStat st;
    if (pipr_os::fstat_fd(fd, st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 4) {
        pipr_os::close_fd(fd);
        return false;
    }
    uint8_t magic[4];
    pipr_os::io_ssize_t n = pipr_os::read_fd(fd, magic, sizeof(magic));
    pipr_os::close_fd(fd);
    return n == 4 && magic[0] == 'P' && magic[1] == 'K' &&
           ((magic[2] == 3 && magic[3] == 4) || (magic[2] == 5 && magic[3] == 6) || (magic[2] == 7 && magic[3] == 8));
}

inline int cmd_decode(int argc, char **argv) {
    progress_events().configure(cli_requests_events(argc, argv), "extract");
    CliOptions opt;
    std::vector<std::string> positional;
    std::string error;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (is_option_token(a)) {
            bool matched = false;
            if (!parse_common_option(i, argc, argv, opt, error, matched)) {
                report_cli_error(error);
                return 2;
            }
            if (matched) continue;
            report_cli_error("unknown option " + a);
            return 2;
        }
        positional.push_back(a);
    }
    if (opt.events) opt.quiet = true;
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
            report_cli_error("-c/--stdout decode requires exactly one archive argument");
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
                report_cli_error("decode requires <archive.pipr> and <output-path> unless the archive name ends in .pipr");
                return 2;
            }
            output = archive_path.substr(0, archive_path.size() - suffix.size());
            if (output.empty()) {
                report_cli_error("cannot derive default output path from " + archive_path);
                return 2;
            }
            output_default = true;
        }
    } else if (positional.size() == 2) {
        archive_path = positional[0];
        output = positional[1];
    } else {
        report_cli_error("decode requires <archive.pipr> and optional <output-path>");
        return 2;
    }

    const bool output_stdout = output == "-";
    if (opt.json_output && output_stdout) {
        report_cli_error("cannot combine --json with binary stdout output");
        return 2;
    }
    if (zip_input) {
        if (output_stdout) {
            report_cli_error("refusing to extract ZIP archives to stdout");
            return 1;
        }
#ifdef PIPR_NO_ZIP_READ
        report_cli_error("ZIP support is disabled in this build");
        return 2;
#else
        progress_events().job_start(file_size_or_unknown(archive_path));
        pipr_zip::ExtractOptions zip_options;
        if (!output_default) zip_options.output_root = output;
        if (opt.unique_output) zip_options.collision_policy = pipr_zip::CollisionPolicy::make_unique;
        progress_events().stage_start("zip-extract");
        EventProgressReporter zip_extract_progress("zip-extract");
        zip_options.progress = zip_extract_progress.callback();
        pipr_zip::ExtractResult zr = pipr_zip::extract(archive_path, zip_options);
        if (!zr.ok) {
            progress_events().stage_end("zip-extract", false, EVENT_BYTES_UNKNOWN, EVENT_BYTES_UNKNOWN);
            report_cli_error("ZIP extraction refused/failed: " + zr.error, "zip-extract");
            return 1;
        }
        progress_events().stage_end("zip-extract", true, zr.uncompressed_bytes, zr.uncompressed_bytes);
        std::error_code zip_size_ec;
        const uintmax_t zip_input_size = fs::file_size(archive_path, zip_size_ec);
        report_machine_result(opt.json_output, "extract", {zr.output_root},
                              zip_size_ec ? 0 : (uint64_t)zip_input_size,
                              zr.uncompressed_bytes, 0.0);
        if (!opt.quiet) {
            std::fprintf(stderr, "pipr: extracted ZIP output=%s\n", zr.output_root.c_str());
            std::fprintf(stderr, "  extracted=%llu files, %llu directories, %llu bytes\n",
                         (unsigned long long)zr.files, (unsigned long long)zr.directories,
                         (unsigned long long)zr.uncompressed_bytes);
        }
        return 0;
#endif
    }
    progress_events().job_start(file_size_or_unknown(archive_path));
    std::vector<uint8_t> archive;
    DecodedArchive dec;
    int threads = opt.threads ? opt.threads : auto_decode_threads();
    if (!load_and_decode(archive_path, threads, archive, dec, opt.password_stdin)) {
        report_cli_error("decode failed: " + dec.error);
        return 1;
    }

    if (output_default && !dec.info.input_name.empty()) {
        const fs::path archive_parent = cli_path(archive_path).parent_path();
        output = pipr_os::path_to_utf8(archive_parent.empty() ? cli_path(dec.info.input_name) : archive_parent / pipr_os::path_from_utf8(dec.info.input_name));
    }
    if (output_default && !opt.force && (opt.unique_output || dec.info.solid)) output = pipr_os::path_to_utf8(unique_output_path(cli_path(output)));
    if (!output_stdout && archive_path != "-" &&
        fs::absolute(cli_path(output)).lexically_normal() == fs::absolute(cli_path(archive_path)).lexically_normal()) {
        report_cli_error("refusing to overwrite the input archive as its own output");
        return 1;
    }

    if (dec.info.solid) {
        if (output_stdout) {
            report_cli_error("refusing to extract solid multi-file archive to stdout");
            return 1;
        }
        const uint64_t extract_total = solid_output_size_or_unknown(dec.raw);
        progress_events().stage_start("solid-extract", extract_total);
        EventProgressReporter extract_progress("solid-extract");
        pipr_solid::ExtractResult ex = pipr_solid::extract_stream(
            dec.raw.data(), dec.raw.size(), cli_path(output), extract_progress.callback());
        if (!ex.ok) {
            progress_events().stage_end("solid-extract", false, EVENT_BYTES_UNKNOWN, extract_total);
            report_cli_error("extraction refused/failed: " + ex.error, "solid-extract");
            return 1;
        }
        progress_events().stage_end("solid-extract", true, ex.bytes_written, extract_total,
                                    ProgressEvents::u64_field("files", (uint64_t)ex.files_written));
        report_machine_result(opt.json_output, "extract", {output}, archive.size(), ex.bytes_written, dec.seconds);
        if (!opt.quiet) {
            print_decode_summary(dec, archive.size(), "extracted");
            std::fprintf(stderr, "  extracted=%zu files, %zu directories, %" PRIu64 " bytes\n",
                         ex.files_written, ex.directories_written, ex.bytes_written);
        }
    } else {
        if (!output_stdout) {
            const fs::path outpath = cli_path(output);
            std::error_code ec;
            if (fs::is_directory(outpath, ec)) {
                report_cli_error("output path is a directory; single-file archives require a file path");
                return 1;
            }
        }
        progress_events().stage_start("output-write", (uint64_t)dec.raw.size());
        EventProgressReporter write_progress("output-write");
        bool write_ok = false;
        if (output_stdout) {
            write_ok = write_stdout_bytes(dec.raw, error, write_progress.callback());
        } else {
            write_ok = write_file(cli_path(output), dec.raw, error, opt.force, write_progress.callback());
        }
        if (!write_ok) {
            progress_events().stage_end("output-write", false, EVENT_BYTES_UNKNOWN, (uint64_t)dec.raw.size());
            report_cli_error(error, "output-write");
            return 1;
        }
        progress_events().stage_end("output-write", true, (uint64_t)dec.raw.size(), (uint64_t)dec.raw.size());
        report_machine_result(opt.json_output, "extract",
                              output_stdout ? std::vector<std::string>() : std::vector<std::string>{output},
                              archive.size(), dec.info.raw_size, dec.seconds);
        if (!opt.quiet) print_decode_summary(dec, archive.size(), "decoded");
    }
    return 0;
}

inline bool encrypted_archive_file(const std::string &path) {
    if (path == "-") return false;
    int fd = pipr_os::open_path(cli_path(path), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    uint8_t magic[4];
    const pipr_os::io_ssize_t n = pipr_os::read_fd(fd, magic, sizeof(magic));
    pipr_os::close_fd(fd);
    return n == 4 && pipr_crypt::is_encrypted_container(magic, sizeof(magic));
}

inline int cmd_tozip(int argc, char **argv) {
#ifdef PIPR_NO_ZIP_WRITE
    (void)argc;
    (void)argv;
    report_cli_error("ZIP support is disabled in this build");
    return 2;
#else
    progress_events().configure(cli_requests_events(argc, argv), "transcode");
    CliOptions opt;
    std::vector<std::string> positional;
    std::string error;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--plaintext-zip") {
            opt.plaintext_zip = true;
            continue;
        }
        if (is_option_token(a)) {
            bool matched = false;
            if (!parse_common_option(i, argc, argv, opt, error, matched)) {
                report_cli_error(error);
                return 2;
            }
            if (matched) continue;
            report_cli_error("unknown option " + a);
            return 2;
        }
        positional.push_back(a);
    }
    if (opt.events) opt.quiet = true;
    if (opt.help) {
        usage(argv[0]);
        return 0;
    }
    if (positional.empty() || positional.size() > 2) {
        report_cli_error("tozip requires <archive.pipr> and optional <output.zip>");
        return 2;
    }
    const std::string archive_path = positional[0];
    if (archive_path == "-") {
        report_cli_error("tozip requires a filesystem archive path");
        return 2;
    }
    fs::path archive_fs(archive_path);
    std::string stem = pipr_os::path_to_utf8(archive_fs.filename());
    if (ends_with_case_insensitive(stem, ".pipr")) stem.resize(stem.size() - 5);
    if (stem.empty()) stem = "payload";
    std::string output;
    if (positional.size() == 2) output = positional[1];
    else output = pipr_os::path_to_utf8(archive_fs.parent_path() / cli_path(stem + ".zip"));
    if (output == "-") {
        report_cli_error("tozip does not support binary stdout");
        return 2;
    }
    if (fs::absolute(cli_path(output)).lexically_normal() == fs::absolute(cli_path(archive_path)).lexically_normal()) {
        report_cli_error("refusing to overwrite the input archive as its own output");
        return 1;
    }
    if (opt.unique_output) output = pipr_os::path_to_utf8(unique_output_path(cli_path(output)));
    if (!validate_output_target(cli_path(output), opt.force, error)) {
        report_cli_error(error);
        return 1;
    }
    const bool encrypted_input = encrypted_archive_file(archive_path);
    if (encrypted_input && !opt.plaintext_zip) {
        report_cli_error("encrypted archives require --plaintext-zip because the ZIP copy is not encrypted");
        return 2;
    }

    progress_events().job_start(file_size_or_unknown(archive_path));
    std::vector<uint8_t> archive;
    DecodedArchive dec;
    const int threads = opt.threads ? opt.threads : auto_decode_threads();
    if (!load_and_decode(archive_path, threads, archive, dec, opt.password_stdin)) {
        report_cli_error("decode failed: " + dec.error);
        return 1;
    }

    const fs::path output_absolute = fs::absolute(cli_path(output)).lexically_normal();
    const fs::path output_parent = output_absolute.parent_path();
    fs::path staging_path;
#ifndef PIPR_NO_ZIP_READ
    pipr_zip::detail::UniqueFd parent_fd(::open(output_parent.empty() ? "." : output_parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (!parent_fd) {
        report_cli_error((std::string("cannot open ZIP output directory: ") + std::strerror(errno)));
        return 1;
    }
    pipr_zip::detail::StagingDir staging;
    if (!pipr_zip::detail::create_staging(parent_fd.get(), staging, error)) {
        report_cli_error(error);
        return 1;
    }
    staging_path = output_parent / staging.leaf;
#else
    struct SimpleStagingCleanup {
        fs::path path;
        ~SimpleStagingCleanup() {
            std::error_code cleanup_ec;
            fs::remove_all(path, cleanup_ec);
        }
    };
    bool staging_created = false;
    const uint64_t clock_seed = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    for (unsigned attempt = 0; attempt < 100 && !staging_created; ++attempt) {
        const std::string leaf = ".pipr-tozip-" + std::to_string(clock_seed) + "-" + std::to_string(attempt);
        staging_path = output_parent / leaf;
        std::error_code create_ec;
        staging_created = fs::create_directory(staging_path, create_ec);
    }
    if (!staging_created) {
        report_cli_error("cannot create transcode staging directory");
        return 1;
    }
    SimpleStagingCleanup simple_staging_cleanup{staging_path};
#endif
    const fs::path payload_root = staging_path / "payload";
    std::error_code ec;
    if (!fs::create_directories(payload_root, ec)) {
        report_cli_error("cannot create transcode payload directory: " + ec.message());
        return 1;
    }

    const std::string root_name = !dec.info.input_name.empty() ? dec.info.input_name : stem;
    fs::path transcode_input;
    uint64_t staged_bytes = 0;
    progress_events().stage_start("payload-stage", dec.info.raw_size);
    if (dec.info.solid) {
        transcode_input = payload_root / root_name;
        EventProgressReporter extract_progress("payload-stage");
        pipr_solid::ExtractResult ex = pipr_solid::extract_stream(
            dec.raw.data(), dec.raw.size(), transcode_input, extract_progress.callback());
        if (!ex.ok) {
            progress_events().stage_end("payload-stage", false, EVENT_BYTES_UNKNOWN, dec.info.raw_size);
            report_cli_error("extraction refused/failed while transcoding: " + ex.error, "payload-stage");
            return 1;
        }
        staged_bytes = ex.bytes_written;
    } else {
        transcode_input = payload_root / root_name;
        EventProgressReporter write_progress("payload-stage");
        if (!write_file(transcode_input, dec.raw, error, false, write_progress.callback())) {
            progress_events().stage_end("payload-stage", false, EVENT_BYTES_UNKNOWN, dec.info.raw_size);
            report_cli_error(error, "payload-stage");
            return 1;
        }
        staged_bytes = dec.raw.size();
    }
    progress_events().stage_end("payload-stage", true, staged_bytes, dec.info.raw_size);

    pipr_zip_write::WriteOptions zip_options;
    zip_options.overwrite_output = opt.force;
    zip_options.name_collision_policy = pipr_zip_write::NameCollisionPolicy::make_unique;
    zip_options.compression = pipr_zip_write::CompressionPreset::automatic;
    zip_options.max_total_uncompressed_bytes = 0;
    progress_events().stage_start("zip-write");
    EventProgressReporter zip_progress("zip-write");
    zip_options.progress = zip_progress.callback();
    const auto zip_t0 = pipr_os::steady_clock::now();
    pipr_zip_write::WriteResult zr = pipr_zip_write::write(std::vector<std::string>{pipr_os::path_to_utf8(transcode_input)}, output, zip_options);
    const double zip_seconds = std::chrono::duration<double>(pipr_os::steady_clock::now() - zip_t0).count();
    if (!zr.ok) {
        progress_events().stage_end("zip-write", false, EVENT_BYTES_UNKNOWN, EVENT_BYTES_UNKNOWN);
        report_cli_error("ZIP conversion failed: " + zr.error, "zip-write");
        return 1;
    }
    progress_events().stage_end("zip-write", true, zr.uncompressed_bytes, zr.uncompressed_bytes,
                                ProgressEvents::u64_field("outputBytes", zr.output_bytes));
    report_machine_result(opt.json_output, "transcode", {zr.output_path}, archive.size(), zr.output_bytes, zip_seconds);
    if (!opt.quiet) {
        std::fprintf(stderr, "pipr: converted archive to ZIP output=%s\n", zr.output_path.c_str());
        std::fprintf(stderr, "  input=%llu bytes  output=%llu bytes  time=%.3fs\n",
                     (unsigned long long)archive.size(), (unsigned long long)zr.output_bytes, zip_seconds);
    }
    if (!dec.raw.empty()) pipr_scrypt::secure_zero(dec.raw.data(), dec.raw.size());
    return 0;
#endif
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
                report_cli_error(error);
                return 2;
            }
            if (matched) continue;
            report_cli_error("unknown option " + a);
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
    if (positional[0] != "-" && looks_like_zip_file(positional[0])) {
#ifdef PIPR_NO_ZIP_READ
        std::fprintf(stderr, "pipr: ZIP support is disabled in this build\n");
        return 2;
#else
        pipr_zip::ZipTestResult zr = pipr_zip::test_zip(positional[0]);
        if (!zr.ok) {
            std::fprintf(stderr, "pipr: ZIP test failed: %s\n", zr.error.c_str());
            return 1;
        }
        if (!opt.quiet) {
            std::fprintf(stderr, "pipr: ZIP archive OK: %llu files, %llu directories, %llu bytes verified\n",
                         (unsigned long long)zr.files, (unsigned long long)zr.directories,
                         (unsigned long long)zr.uncompressed_bytes);
        }
        return 0;
#endif
    }
    std::vector<uint8_t> archive;
    DecodedArchive dec;
    int threads = opt.threads ? opt.threads : auto_decode_threads();
    if (!load_and_decode(positional[0], threads, archive, dec, opt.password_stdin)) {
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
    bool password_stdin = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        }
        if (is_option_token(a)) {
            if (a == "--password-stdin") {
                password_stdin = true;
                continue;
            }
            std::fprintf(stderr, "pipr: unknown list option %s\n", a.c_str());
            return 2;
        }
        positional.push_back(a);
    }
    if (positional.size() != 1) {
        std::fprintf(stderr, "pipr: %s requires exactly one archive\n", info_mode ? "info" : "list");
        return 2;
    }
    if (positional[0] != "-" && looks_like_zip_file(positional[0])) {
#ifdef PIPR_NO_ZIP_READ
        std::fprintf(stderr, "pipr: ZIP support is disabled in this build\n");
        return 2;
#else
        pipr_zip::ZipListResult zr = pipr_zip::list_zip(positional[0]);
        if (!zr.ok) {
            std::fprintf(stderr, "pipr: ZIP %s failed: %s\n", info_mode ? "info" : "list", zr.error.c_str());
            return 1;
        }
        std::error_code zip_size_ec;
        const uintmax_t zip_archive_size = fs::file_size(positional[0], zip_size_ec);
        if (info_mode) {
            std::printf("format=zip\n");
            std::printf("archive_size=%llu\n", zip_size_ec ? 0ull : (unsigned long long)zip_archive_size);
            std::printf("entries=%llu\n", (unsigned long long)zr.entry_count);
            std::printf("files=%llu\n", (unsigned long long)zr.files);
            std::printf("directories=%llu\n", (unsigned long long)zr.directories);
            std::printf("compressed_member_bytes=%llu\n", (unsigned long long)zr.compressed_member_bytes);
            std::printf("declared_uncompressed_file_bytes=%llu\n", (unsigned long long)zr.declared_uncompressed_file_bytes);
            std::printf("strip_single_root=%s\n", zr.strip_single_root ? "yes" : "no");
            if (!zr.single_root.empty()) std::printf("single_root=%s\n", cli_escape(zr.single_root).c_str());
            return 0;
        }
        std::printf("Archive: %s\n", positional[0].c_str());
        std::printf("  kind=zip  entries=%llu total, %llu files, %llu directories\n",
                    (unsigned long long)zr.entry_count, (unsigned long long)zr.files,
                    (unsigned long long)zr.directories);
        std::printf("  compressed_members=%llu B  declared_uncompressed=%llu B\n",
                    (unsigned long long)zr.compressed_member_bytes,
                    (unsigned long long)zr.declared_uncompressed_file_bytes);
        if (zr.strip_single_root && !zr.single_root.empty())
            std::printf("  extraction_root=%s\n", cli_escape(zr.single_root).c_str());
        std::printf("  %14s  %14s  %6s  %s\n", "size", "compressed", "type", "path");
        for (const pipr_zip::ZipEntryMetadata &entry : zr.entries) {
            std::printf("  %14llu  %14llu  %6s  %s\n",
                        (unsigned long long)entry.uncompressed_size,
                        (unsigned long long)entry.compressed_size,
                        entry.directory ? "dir" : (entry.symlink ? "link" : "file"),
                        cli_escape(entry.path).c_str());
        }
        return 0;
#endif
    }
    std::vector<uint8_t> archive;
    DecodedArchive dec;
    if (!load_and_decode(positional[0], auto_threads(4ull * 1024 * 1024), archive, dec, password_stdin)) {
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
                    e.type == pipr_solid::EntryType::File ? "file" : "dir", cli_escape(e.path).c_str());
    }
    return 0;
}

} // namespace pipr_product

#ifndef PIPR_V2_NO_MAIN
int main(int argc, char **argv) {
#if defined(_WIN32)
    std::vector<std::string> windows_args;
    std::string args_error;
    if (!pipr_os::command_line_args_utf8(windows_args, args_error)) {
        std::fprintf(stderr, "pipr: %s\n", args_error.c_str());
        return 2;
    }
    std::vector<char *> windows_argv;
    windows_argv.reserve(windows_args.size() + 1);
    for (std::string &arg : windows_args) windows_argv.push_back(arg.data());
    windows_argv.push_back(nullptr);
    argc = (int)windows_args.size();
    argv = windows_argv.data();
#endif
    std::string stdio_error;
    if (!pipr_os::configure_binary_stdio(stdio_error)) {
        std::fprintf(stderr, "pipr: %s\n", stdio_error.c_str());
        return 2;
    }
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
        if (cmd == "--version" || cmd == "version") {
            pipr_product::print_version();
            return 0;
        }
        if (cmd == "c") return pipr_product::cmd_compress(argc, argv);
        if (cmd == "d") return pipr_product::cmd_decode(argc, argv);
        if (cmd == "tozip") return pipr_product::cmd_tozip(argc, argv);
        if (cmd == "l" || cmd == "list") return pipr_product::cmd_list(argc, argv, false);
        if (cmd == "info") return pipr_product::cmd_list(argc, argv, true);
        if (cmd == "t") return pipr_product::cmd_test(argc, argv);
        std::fprintf(stderr, "pipr: unknown command %s (try --help)\n", cmd.c_str());
        return 2;
    } catch (const std::exception &e) {
        pipr_product::report_cli_error(std::string("fatal exception: ") + e.what());
        return 1;
    } catch (...) {
        pipr_product::report_cli_error("unknown fatal exception");
        return 1;
    }
}
#endif // PIPR_V2_NO_MAIN
