// pipr v2 -- unified zero-dependency lossless archiver.
//
// One binary wraps the fast NCTR-Deflate/LZP engine (exp_lzpfinal.cpp), the
// deep NCTR-X/context-mixing engine (exp_fusion.cpp), reversible content
// filters, and solid multi-file directory archives in the self-describing
// PPR2 container.  The implementation is deliberately library-first: the two
// engine sources are included directly with PIPR_EMBEDDED_LIB so future engine
// improvements are inherited immediately without source duplication.
//
// PPR2 fixed header (all multi-byte integers little-endian):
//   0   4   magic "PPR2"
//   4   1   container version (=1)
//   5   1   flags: bit0 solid, bit1 filters, bits2..3 backend (0/1/2)
//   6   8   raw untransformed payload length
//   14  32  SHA-256 of raw untransformed payload
//   46  4   CRC-32 of raw untransformed payload
//   50  8   filtered payload length (backend input length)
//   58  8   filter metadata length
//   66  8   backend payload length
//   74  4   CRC-32 of bytes 0..73
//   78  ..  filter metadata, then backend payload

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
#include "pipr_solid.hpp"

#define PIPR_EMBEDDED_LIB 1
#include "exp_fusion.cpp"
#include "exp_lzpfinal.cpp"
#include "exp_fastcm.cpp"

namespace pipr_product {

namespace fs = std::filesystem;

static constexpr size_t HEADER_SIZE = 78;
static constexpr uint8_t FORMAT_VERSION = 1;
static constexpr uint8_t FORMAT_VERSION_LANES = 2;
static constexpr uint8_t FLAG_SOLID = 1u << 0;
static constexpr uint8_t FLAG_FILTERS = 1u << 1;
static constexpr uint8_t FLAG_STORE_LANE = 1u << 4;
static constexpr unsigned BACKEND_SHIFT = 2;
static constexpr uint64_t MAX_STDIN_INPUT_BYTES = 256ull * 1024ull * 1024ull;

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

enum class Backend : uint8_t { Fast = 0, Balanced = 1, Ultra = 2, Turbo = 3 };
enum class Mode : uint8_t { Fast = 0, Balanced = 1, Ultra = 2, Turbo = 3, Max = 4 };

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
    size_t payload_offset = 0;
    size_t metadata_offset = 0;
};

struct EncodedPayload {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> bytes;
    double seconds = 0.0;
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
    }
    return Backend::Balanced;
}

inline int auto_threads(uint64_t raw_size, bool solid = false, Mode mode = Mode::Balanced) noexcept {
    // Neural-max blocks own large sparse fast-memory tables and recurrent
    // training state.  Keep the automatic policy single-threaded rather than
    // multiplying that state across independent block workers.
    if (mode == Mode::Max) return 1;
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
    if (sha == nullptr && crc == nullptr && out.empty()) {
        // Regular files: one read into a buffer sized from fstat (no 1 MiB
        // chunk loop, no vector regrowth copies).  Falls through to the
        // streaming loop if the size is unknown or the file changes size.
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            struct stat st {};
            if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
                const size_t want = (size_t)st.st_size;
                out.resize(want);
                size_t got = 0;
                bool ok = true;
                while (got < want) {
                    const ssize_t r = ::read(fd, out.data() + got, std::min<size_t>(want - got, (size_t)1 << 30));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        ok = false;
                        break;
                    }
                    if (r == 0) break;
                    got += (size_t)r;
                }
                uint8_t probe = 0;
                const ssize_t extra = ok && got == want ? ::read(fd, &probe, 1) : 0;
                ::close(fd);
                if (ok && got == want && extra == 0) return true;
                out.clear();
            } else {
                ::close(fd);
            }
        }
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open " + path.string();
        return false;
    }
    std::array<char, 1024 * 1024> buf{};
    while (in) {
        in.read(buf.data(), (std::streamsize)buf.size());
        const std::streamsize got = in.gcount();
        if (got <= 0) break;
        const uint8_t *bytes = (const uint8_t *)buf.data();
        out.insert(out.end(), bytes, bytes + got);
        if (sha) sha->update(bytes, (size_t)got);
        if (crc) crc->update(bytes, (size_t)got);
    }
    if (!in.eof() && in.fail()) {
        error = "cannot read " + path.string();
        return false;
    }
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

inline bool write_file(const fs::path &path, const std::vector<uint8_t> &data,
                       std::string &error, bool force = false) {
    if (!validate_output_target(path, force, error)) return false;

    int flags = O_WRONLY | O_CREAT | O_NOFOLLOW | O_NONBLOCK;
    if (force) flags |= O_TRUNC;
    else flags |= O_EXCL;

    int fd = -1;
    do {
        fd = ::open(path.c_str(), flags, 0666);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        if (!force && errno == EEXIST) {
            error = "refusing to overwrite existing output " + path.string() + " (use -f/--force)";
        } else if (errno == ELOOP) {
            error = "refusing to overwrite symlink output: " + path.string();
        } else {
            error = "cannot open output " + path.string() + ": " + std::strerror(errno);
        }
        return false;
    }

    struct stat fst {};
    if (::fstat(fd, &fst) != 0) {
        const int saved = errno;
        ::close(fd);
        error = "cannot inspect output " + path.string() + ": " + std::strerror(saved);
        return false;
    }
    if (!S_ISREG(fst.st_mode)) {
        ::close(fd);
        error = "output is not a regular file: " + path.string();
        return false;
    }

    if (!write_all_to_fd(fd, data.data(), data.size(), error, path.string().c_str())) {
        ::close(fd);
        return false;
    }
    if (::close(fd) != 0) {
        error = "cannot finish writing " + path.string() + ": " + std::strerror(errno);
        return false;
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

inline EncodedPayload encode_store_backend(Mode mode, const std::vector<uint8_t> &input) {
    EncodedPayload out;
    if (mode == Mode::Fast) {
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

inline EncodedPayload encode_backend(Mode mode, const std::vector<uint8_t> &input, int threads) {
    EncodedPayload out;
    try {
        if (mode == Mode::Fast) {
            pipr_lzp::CompressResult r = pipr_lzp::compress_buffer(input.data(), input.size(), threads, 0);
            if (!r.ok) {
                out.error = r.error.empty() ? "fast backend compression failed" : r.error;
                return out;
            }
            out.bytes = std::move(r.archive);
            out.seconds = r.total_seconds;
        } else if (mode == Mode::Turbo) {
            pipr_fastcm::CompressResult r;
            if (!pipr_fastcm::compress_memory(input.data(), input.size(), threads, r)) {
                out.error = "turbo backend compression failed";
                return out;
            }
            out.bytes = std::move(r.data);
            out.seconds = r.seconds;
        } else {
            pipr_fusion::XfmConfig cfg;
            const int level = mode == Mode::Ultra ? 2 : 0;
            const NeuralLaneConfig ncfg = neural_config_for_mode(mode);
            pipr_fusion::CompressResult r = pipr_fusion::compress_buffer(
                input.data(), input.size(), threads, level, 0, cfg, -1,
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
        if (backend == Backend::Fast) {
            pipr_lzp::DecompressResult r = pipr_lzp::decompress_buffer(data, size, threads);
            if (!r.ok) {
                out.error = r.error.empty() ? "fast backend decompression failed" : r.error;
                return out;
            }
            out.bytes = std::move(r.data);
            out.seconds = r.total_seconds;
        } else if (backend == Backend::Turbo) {
            pipr_fastcm::DecompressResult r;
            if (!pipr_fastcm::decompress_memory(data, size, threads, r)) {
                out.error = "turbo backend decompression failed";
                return out;
            }
            out.bytes = std::move(r.data);
            out.seconds = r.seconds;
        } else {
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
    if (h[4] != FORMAT_VERSION && h[4] != FORMAT_VERSION_LANES) {
        error = "unsupported PPR2 container version";
        return false;
    }
    info.container_version = h[4];
    const uint8_t flags = h[5];
    if ((flags & 0xe0u) != 0 || (info.container_version == FORMAT_VERSION && (flags & FLAG_STORE_LANE) != 0)) {
        error = "unsupported PPR2 flag bits";
        return false;
    }
    const unsigned backend_bits = (flags >> BACKEND_SHIFT) & 3u;
    if (backend_bits > 3) {
        error = "unsupported PPR2 backend id";
        return false;
    }
    const uint32_t header_crc = load_u32le(h + 74);
    const uint32_t actual_crc = pipr_solid::Crc32::compute(h, 74);
    if (header_crc != actual_crc) {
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
    if (info.filter_meta_size > UINT64_MAX - (uint64_t)HEADER_SIZE ||
        info.backend_size > UINT64_MAX - (uint64_t)HEADER_SIZE - info.filter_meta_size) {
        error = "archive component sizes overflow";
        return false;
    }
    const uint64_t expected = (uint64_t)HEADER_SIZE + info.filter_meta_size + info.backend_size;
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
    info.metadata_offset = HEADER_SIZE;
    info.payload_offset = HEADER_SIZE + (size_t)info.filter_meta_size;
    return true;
}

inline std::vector<uint8_t> make_header(const ArchiveInfo &info) {
    std::vector<uint8_t> h;
    h.reserve(HEADER_SIZE);
    h.insert(h.end(), {'P', 'P', 'R', '2'});
    h.push_back(info.container_version);
    uint8_t flags = 0;
    if (info.solid) flags |= FLAG_SOLID;
    if (info.filters) flags |= FLAG_FILTERS;
    if (info.store_lane) flags |= FLAG_STORE_LANE;
    flags |= (uint8_t)(((uint8_t)info.backend & 3u) << BACKEND_SHIFT);
    h.push_back(flags);
    append_u64le(h, info.raw_size);
    h.insert(h.end(), info.raw_sha256.begin(), info.raw_sha256.end());
    append_u32le(h, info.raw_crc32);
    append_u64le(h, info.filtered_size);
    append_u64le(h, info.filter_meta_size);
    append_u64le(h, info.backend_size);
    append_u32le(h, pipr_solid::Crc32::compute(h.data(), h.size()));
    return h;
}

inline DecodedArchive decode_archive(const std::vector<uint8_t> &archive, int threads) {
    DecodedArchive out;
    auto t0 = std::chrono::steady_clock::now();
    if (!parse_header(archive, out.info, out.error)) return out;

    const uint8_t *meta = archive.data() + out.info.metadata_offset;
    const uint8_t *payload = archive.data() + out.info.payload_offset;
    EncodedPayload decoded = decode_backend(out.info.backend, payload, (size_t)out.info.backend_size, threads);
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
    if (out.info.filters) {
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
                                std::string &error) {
    auto t0 = std::chrono::steady_clock::now();
    stats.solid = solid;
    stats.mode = mode;
    stats.backend = backend_for_mode(mode);
    stats.raw_size = raw.size();
    stats.threads = threads;

    ArchiveInfo info;
    info.solid = solid;
    info.backend = stats.backend;
    info.raw_size = raw.size();
    // The integrity hashes are only needed for the header, so on large inputs
    // they run beside the engine instead of in front of it.
    // With -T 1 everything stays on the calling thread.
    const bool async_hash = threads > 1 && raw.size() >= (size_t{4} << 20);
    std::thread hash_thread;
    if (async_hash) {
        hash_thread = std::thread([&] { hash_memory(raw, info.raw_sha256, info.raw_crc32); });
    } else {
        hash_memory(raw, info.raw_sha256, info.raw_crc32);
    }
    struct HashJoin {
        std::thread &t;
        ~HashJoin() {
            if (t.joinable()) t.join();
        }
    } hash_join{hash_thread};

    // A separate engine-input buffer exists only when a filter (or the solid
    // store lane) rewrites the payload; otherwise the engine reads `raw`.
    std::vector<uint8_t> filtered_input;
    const std::vector<uint8_t> *engine_input = &raw;
    std::vector<uint8_t> filter_meta;
    EncodedPayload encoded;
    bool have_encoded = false;
    bool use_filters = false;
    bool fallback = false;
    bool split_store_lane = solid && enable_filters && bypass_size != 0 && bypass_size < raw.size();

    if (split_store_lane) {
        const size_t prefix = raw.size() - (size_t)bypass_size;
        filtered_input.assign(raw.begin(), raw.begin() + (ptrdiff_t)prefix);
        engine_input = &filtered_input;
        encoded = encode_backend(mode, filtered_input, threads);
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

    if (!split_store_lane && enable_filters && !solid) {
        pipr_filters::Options fopt;
        // Fast mode on large inputs: the filter scan is a serial whole-file
        // pass whose answer is usually "no filter" (or a tiny span the skip
        // rule below discards).  Run it beside the raw encode so its cost
        // overlaps the engine; every decision and the output are unchanged.
        const bool overlap_raw = mode == Mode::Fast && threads > 1 && raw.size() >= 4u * 1024u * 1024u;
        EncodedPayload raw_encoded;
        bool have_raw_encoded = false;
        pipr_filters::ApplyResult filtered;
        if (overlap_raw) {
            std::thread filter_thread([&] { filtered = pipr_filters::apply(raw, fopt); });
            raw_encoded = encode_backend(mode, raw, threads);
            filter_thread.join();
            have_raw_encoded = true;
            if (!raw_encoded.ok) {
                error = raw_encoded.error;
                return false;
            }
        } else {
            filtered = pipr_filters::apply(raw, fopt);
        }
        if (filtered.active()) {
            const uint64_t touched_bytes =
                (uint64_t)filtered.stats.base64_encoded_bytes +
                (uint64_t)filtered.stats.hex_encoded_bytes +
                (uint64_t)filtered.stats.executable_bytes +
                (uint64_t)filtered.stats.media_bytes +
                (uint64_t)filtered.stats.jpeg_bytes +
                (uint64_t)filtered.stats.embedded_jpeg_bytes +
                (uint64_t)filtered.stats.raw_image_bytes +
                (uint64_t)filtered.stats.raw_image2_bytes;
            const uint64_t size_delta = filtered.data.size() > raw.size()
                ? (uint64_t)(filtered.data.size() - raw.size())
                : (uint64_t)(raw.size() - filtered.data.size());
            const bool whole_file_filter =
                filtered.stats.csv_rows != 0 || filtered.stats.json_items != 0 ||
                filtered.stats.embedded_jpeg_items != 0 || size_delta * 100u >= raw.size();
            const bool skip_tiny_large_fast =
                mode == Mode::Fast && raw.size() >= 4u * 1024u * 1024u &&
                !whole_file_filter && touched_bytes * 100u < raw.size();
            if (skip_tiny_large_fast) {
                fallback = true;
                if (have_raw_encoded) {
                    encoded = std::move(raw_encoded);
                    have_encoded = true;
                }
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
                    filtered_input = std::move(filtered.data);
                    engine_input = &filtered_input;
                    filter_meta = std::move(filtered.metadata);
                    encoded = std::move(filtered_encoded);
                } else {
                    if (!have_raw_encoded) {
                        raw_encoded = encode_backend(mode, raw, threads);
                        if (!raw_encoded.ok) {
                            error = raw_encoded.error;
                            return false;
                        }
                    }
                    const uint64_t raw_total = (uint64_t)raw_encoded.bytes.size();
                    if (filtered_total < raw_total) {
                        use_filters = true;
                        filtered_input = std::move(filtered.data);
                        engine_input = &filtered_input;
                        filter_meta = std::move(filtered.metadata);
                        encoded = std::move(filtered_encoded);
                    } else {
                        fallback = true;
                        engine_input = &raw;
                        encoded = std::move(raw_encoded);
                    }
                }
                have_encoded = true;
            }
        } else if (have_raw_encoded) {
            encoded = std::move(raw_encoded);
            have_encoded = true;
        }
    }

    if (!have_encoded) {
        encoded = encode_backend(mode, *engine_input, threads);
        if (!encoded.ok) {
            error = encoded.error;
            return false;
        }
    }

    if (hash_thread.joinable()) hash_thread.join();
    info.filters = use_filters;
    info.filtered_size = split_store_lane ? raw.size() : engine_input->size();
    info.filter_meta_size = filter_meta.size();
    info.backend_size = encoded.bytes.size() - (split_store_lane ? bypass_size : 0);
    std::vector<uint8_t> header = make_header(info);
    archive_out.clear();
    archive_out.reserve(HEADER_SIZE + filter_meta.size() + encoded.bytes.size());
    archive_out.insert(archive_out.end(), header.begin(), header.end());
    archive_out.insert(archive_out.end(), filter_meta.begin(), filter_meta.end());
    archive_out.insert(archive_out.end(), encoded.bytes.begin(), encoded.bytes.end());

    stats.filters = use_filters;
    stats.filter_fallback = fallback;
    stats.filtered_size = split_store_lane ? raw.size() : engine_input->size();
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
    Mode mode = Mode::Balanced;
    int threads = 0;
    bool no_filter = false;
    bool neural = false;
    bool force = false;
    bool quiet = false;
    bool stdout_output = false;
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
        "  -1, --mode fast       NCTR-Deflate + U16RASTER + LZP/PPM fast engine\n"
        "  -2, --mode balanced   NCTR-X + deep context-mixing engine (default)\n"
        "  -3/-7/-8, --mode ultra  high-ratio fusion + online deep-LSTM neural lanes\n"
        "  -9, --mode max        maximum fusion + HybridSparseLstmX neural lanes\n"
        "  -4, --mode turbo      warm-seeded lean CM + structured fast paths\n"
        "\n"
        "Options:\n"
        "  -T, --threads N       worker threads (default: auto, 1T under 1.5 MiB, max 8T)\n"
        "      --no-filter       disable reversible executable/media/base64 filters\n"
        "      --neural          legacy accepted flag (ultra/max enable neural automatically)\n"
        "  -c, --stdout          write archive/output bytes to stdout (same as output '-')\n"
        "  -f, --force           overwrite an existing regular output file (never a symlink)\n"
        "  -q, --quiet           suppress non-error status output on stderr\n"
        "  -h, --help            show this help\n"
        "\n"
        "Use '-' as an input or output path for stdin/stdout.  Binary stdout is kept\n"
        "pure: normal status output always goes to stderr.  stdin input is streamed\n"
        "in 1 MiB chunks with a 256 MiB safety bound.  Outputs are not overwritten\n"
        "unless -f/--force is given.  Archives are self-describing PPR2 files: decode\n"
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
    if (a == "-1") opt.mode = Mode::Fast;
    else if (a == "-2") opt.mode = Mode::Balanced;
    else if (a == "-3" || a == "-7" || a == "-8") opt.mode = Mode::Ultra;
    else if (a == "-9") opt.mode = Mode::Max;
    else if (a == "-4") opt.mode = Mode::Turbo;
    else if (a == "--mode") {
        const char *v = need_value("--mode");
        if (!v) return false;
        const std::string m = v;
        if (m == "fast") opt.mode = Mode::Fast;
        else if (m == "balanced") opt.mode = Mode::Balanced;
        else if (m == "ultra") opt.mode = Mode::Ultra;
        else if (m == "max") opt.mode = Mode::Max;
        else if (m == "turbo") opt.mode = Mode::Turbo;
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
    else if (a == "--neural") opt.neural = true;
    else if (a == "-f" || a == "--force") opt.force = true;
    else if (a == "-q" || a == "--quiet") opt.quiet = true;
    else if (a == "-c" || a == "--stdout") opt.stdout_output = true;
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
    const size_t stdin_inputs = (size_t)std::count(positional.begin(), positional.end(), "-");
    if (stdin_inputs > 1 || (stdin_inputs == 1 && positional.size() != 1)) {
        std::fprintf(stderr, "pipr: stdin input '-' cannot be combined with other input paths\n");
        return 2;
    }
    const bool input_stdin = stdin_inputs == 1;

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
    std::vector<uint8_t> raw;
    size_t file_count = 0;
    size_t dir_count = 0;
    uint64_t solid_bypass_size = 0;
    size_t solid_filtered_files = 0;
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
        // compress_raw_stream hashes the payload itself; hashing here as
        // well was a discarded second SHA-256 + CRC-32 pass.
        if (!read_file_streaming(inputs[0], raw, nullptr, nullptr, error)) {
            std::fprintf(stderr, "pipr: %s\n", error.c_str());
            return 1;
        }
        file_count = 1;
    }

    int threads = opt.threads ? opt.threads : auto_threads(raw.size(), solid, opt.mode);
    std::vector<uint8_t> archive;
    CompressStats st;
    if (!compress_raw_stream(raw, solid, opt.mode, threads, !opt.no_filter,
                                solid && !opt.no_filter ? solid_bypass_size : 0, archive, st, error)) {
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
    if (opt.stdout_output) {
        if (positional.size() != 1) {
            std::fprintf(stderr, "pipr: -c/--stdout decode requires exactly one archive argument\n");
            return 2;
        }
        archive_path = positional[0];
        output = "-";
    } else if (positional.size() == 1) {
        archive_path = positional[0];
        const std::string suffix = ".pipr";
        if (archive_path == "-" || !ends_with(archive_path, suffix)) {
            std::fprintf(stderr, "pipr: decode requires <archive.pipr> and <output-path> unless the archive name ends in .pipr\n");
            return 2;
        }
        output = archive_path.substr(0, archive_path.size() - suffix.size());
        if (output.empty()) {
            std::fprintf(stderr, "pipr: cannot derive default output path from %s\n", archive_path.c_str());
            return 2;
        }
        output_default = true;
    } else if (positional.size() == 2) {
        archive_path = positional[0];
        output = positional[1];
    } else {
        std::fprintf(stderr, "pipr: decode requires <archive.pipr> and optional <output-path>\n");
        return 2;
    }

    const bool output_stdout = output == "-";
    std::vector<uint8_t> archive;
    DecodedArchive dec;
    int threads = opt.threads ? opt.threads : auto_decode_threads();
    if (!load_and_decode(archive_path, threads, archive, dec)) {
        std::fprintf(stderr, "pipr: decode failed: %s\n", dec.error.c_str());
        return 1;
    }

    if (dec.info.solid) {
        if (output_stdout) {
            std::fprintf(stderr, "pipr: refusing to extract solid multi-file archive to stdout\n");
            return 1;
        }
        if (output_default) {
            std::fprintf(stderr, "pipr: solid archives require an explicit output directory\n");
            return 1;
        }
        pipr_solid::ExtractResult ex = pipr_solid::extract_stream(dec.raw.data(), dec.raw.size(), output);
        if (!ex.ok) {
            std::fprintf(stderr, "pipr: extraction refused/failed: %s\n", ex.error.c_str());
            return 1;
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
