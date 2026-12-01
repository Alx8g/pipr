// pipr_wasm.cpp -- WebAssembly decoder for self-describing PPR2 archives.
//
// This translation unit deliberately includes the same codec sources as the
// native product.  Container validation, checksum verification, reversible
// filter inversion, and solid-stream entry decoding follow the native decode
// path, while all filesystem, ZIP, CLI, and encryption-system integration is
// absent.  Runtime threading is disabled for WASM; every codec is invoked in
// its deterministic single-worker configuration.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <emscripten.h>

#define PIPR_WASM_SINGLE_THREAD 1
#define PIPR_USE_ACCELERATE 0

#include "pipr_filters.hpp"
#include "pipr_wrt.hpp"
#include "pipr_solid.hpp"

#include "pipr_fusion.hpp"
#include "pipr_lzp.hpp"
#include "pipr_fastcm.hpp"
#include "pipr_pcm.hpp"
#include "pipr_hutter.hpp"
#include "pipr_lcm.hpp"
#include "pipr_tcm.hpp"
#include "pipr_scrypt.hpp"

namespace {

constexpr size_t HEADER_SIZE = 78;
constexpr uint8_t FORMAT_VERSION = 1;
constexpr uint8_t FORMAT_VERSION_LANES = 2;
constexpr uint8_t FORMAT_VERSION_NAMES = 3;
constexpr uint8_t FLAG_SOLID = 1u << 0;
constexpr uint8_t FLAG_FILTERS = 1u << 1;
constexpr uint8_t FLAG_STORE_LANE = 1u << 4;
constexpr uint8_t FLAG_BACKEND_EXT = 1u << 5;
constexpr uint8_t FLAG_NAME = 1u << 6;
constexpr unsigned BACKEND_SHIFT = 2;
constexpr size_t MAX_STORED_NAME_BYTES = 255;
constexpr uint64_t kMaxBrowserArchiveBytes = 256ull * 1024 * 1024;
constexpr uint64_t kMaxBrowserRawBytes = 256ull * 1024 * 1024;
constexpr uint64_t kMaxBrowserFilteredBytes = 256ull * 1024 * 1024;
constexpr uint64_t kMaxBrowserSolidBytes = 256ull * 1024 * 1024;
constexpr uint64_t kMaxBrowserEntries = 8192;

enum class Backend : uint8_t { Fast = 0, Balanced = 1, Ultra = 2, Turbo = 3, Swift = 4, Hutter = 5 };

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

struct DecodedPayload {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> g_result;
std::string g_meta;
std::string g_last_error;
pipr_solid::Crc32 g_crc32;
pipr_solid::Sha256 g_sha256;

inline uint32_t load_u32le(const uint8_t *p) noexcept {
    return pipr_solid::load_u32(p);
}

inline uint64_t load_u64le(const uint8_t *p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (i * 8);
    return v;
}


inline bool read_stream_uvar(const uint8_t *&p, const uint8_t *end, uint64_t &value) noexcept {
    value = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 10; ++i) {
        if (p >= end) return false;
        const uint8_t byte = *p++;
        if (i == 9 && byte > 1) return false;
        value |= (uint64_t)(byte & 0x7f) << shift;
        if ((byte & 0x80) == 0) return true;
        shift += 7;
    }
    return false;
}

inline bool magic_bytes(const uint8_t *data, size_t size, const char *magic, size_t length) noexcept {
    return size >= length && std::memcmp(data, magic, length) == 0;
}

// Compressed formats carry their own output length before the compressed body.
// Reading that small header lets the browser reject impossible allocations
// before invoking a backend whose outer PPR2 length fields may be maliciously
// inconsistent.  Failure to recognize a header is not itself an error; the
// normal backend validator remains authoritative.
inline bool backend_declared_output_size(Backend backend, const uint8_t *data, size_t size, uint64_t &output) noexcept {
    output = 0;
    if (!data && size != 0) return false;
    switch (backend) {
        case Backend::Fast: {
            if (!magic_bytes(data, size, "EZ", 2) || size < 6 || data[2] != 4 || data[3] != 0) return false;
            const uint8_t *p = data + 4;
            const uint8_t *end = data + size;
            uint64_t raw = 0, blocks = 0;
            if (!read_stream_uvar(p, end, raw) || !read_stream_uvar(p, end, blocks)) return false;
            output = raw;
            return true;
        }
        case Backend::Balanced:
        case Backend::Ultra: {
            if (magic_bytes(data, size, "PTCM", 4) && size >= 18) {
                output = load_u64le(data + 10);
                return true;
            }
            if (magic_bytes(data, size, "PIPR", 4) && size >= 16) {
                output = load_u64le(data + 8);
                return true;
            }
            return false;
        }
        case Backend::Turbo: {
            if (magic_bytes(data, size, "PCM1", 4) && size >= 24) {
                output = load_u64le(data + 8);
                return true;
            }
            if (magic_bytes(data, size, "PIPR", 4) && size >= 9) {
                if (data[4] >= 6) {
                    const uint8_t *p = data + 8;
                    const uint8_t *end = data + size;
                    uint64_t raw = 0;
                    if (!read_stream_uvar(p, end, raw)) return false;
                    output = raw;
                } else if (size >= 16) {
                    output = load_u64le(data + 8);
                } else {
                    return false;
                }
                return true;
            }
            return false;
        }
        case Backend::Swift: {
            if (!magic_bytes(data, size, "LCM1", 4) || size < 16) return false;
            output = load_u64le(data + 8);
            return true;
        }
        case Backend::Hutter: {
            if (!magic_bytes(data, size, "H50A", 4) || size < 16) return false;
            output = load_u64le(data + 8);
            return true;
        }
    }
    return false;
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

inline void append_json_string(std::string &out, const std::string &s) {
    static constexpr char hex[] = "0123456789abcdef";
    out.push_back('"');
    for (uint8_t c : s) {
        switch (c) {
            case '"': out += "\\\""; continue;
            case '\\': out += "\\\\"; continue;
            case '\b': out += "\\b"; continue;
            case '\f': out += "\\f"; continue;
            case '\n': out += "\\n"; continue;
            case '\r': out += "\\r"; continue;
            case '\t': out += "\\t"; continue;
            default: break;
        }
        if (c < 0x20 || c == 0x7f) {
            out += "\\u00";
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        } else {
            out.push_back((char)c);
        }
    }
    out.push_back('"');
}

inline bool parse_header(const uint8_t *archive, size_t archive_size, ArchiveInfo &info, std::string &error) {
    if ((uint64_t)archive_size > kMaxBrowserArchiveBytes) {
        error = "archive exceeds browser decoder resource limits";
        return false;
    }
    if (archive_size < HEADER_SIZE) {
        error = "truncated PPR2 header";
        return false;
    }
    const uint8_t *h = archive;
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
        if (archive_size < HEADER_SIZE + 1) {
            error = "truncated PPR2 filename metadata";
            return false;
        }
        const size_t name_size = h[HEADER_SIZE];
        if (name_size == 0) {
            error = "empty PPR2 filename metadata";
            return false;
        }
        if (archive_size < HEADER_SIZE + 1 + name_size) {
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
    if (info.raw_size > kMaxBrowserRawBytes || info.filtered_size > kMaxBrowserFilteredBytes) {
        error = "archive exceeds browser decoder resource limits";
        return false;
    }
    if (info.filter_meta_size > archive_size || info.backend_size > archive_size) {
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
        if (expected > archive_size) {
            error = "truncated PPR2 payload";
            return false;
        }
    } else if (expected != archive_size) {
        error = expected < archive_size ? "trailing bytes after PPR2 payload" : "truncated PPR2 payload";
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

inline DecodedPayload decode_backend(Backend backend, const uint8_t *data, size_t size) {
    DecodedPayload out;
    try {
        if (backend == Backend::Swift) {
            std::string err;
            if (!pipr_lcm::decompress(data, size, out.bytes, err, 1)) {
                out.error = err.empty() ? "swift backend decompression failed" : err;
                return out;
            }
        } else if (backend == Backend::Fast) {
            pipr_lzp::DecompressResult r = pipr_lzp::decompress_buffer(data, size, 1);
            if (!r.ok) {
                out.error = r.error.empty() ? "fast backend decompression failed" : r.error;
                return out;
            }
            out.bytes = std::move(r.data);
        } else if (backend == Backend::Turbo && pipr_pcm::is_pcm(data, size)) {
            out.bytes = pipr_pcm::decompress(data, size);
        } else if (backend == Backend::Hutter) {
            std::string err;
            if (!pipr_hutter::decompress(data, size, 1, out.bytes, err)) {
                out.error = err.empty() ? "hutter backend decompression failed" : err;
                return out;
            }
        } else if (backend == Backend::Turbo) {
            pipr_fastcm::DecompressResult r;
            if (!pipr_fastcm::decompress_memory(data, size, 1, r)) {
                out.error = "turbo backend decompression failed";
                return out;
            }
            out.bytes = std::move(r.data);
        } else {
            if (pipr_tcm::is_container(data, size)) {
                std::string err;
                if (!pipr_tcm::container_decompress(data, size, out.bytes, err)) {
                    out.error = "tcm backend decompression failed: " + err;
                    return out;
                }
                out.ok = true;
                return out;
            }
            pipr_fusion::DecompressResult r = pipr_fusion::decompress_buffer(data, size, 1);
            if (!r.ok) {
                out.error = r.error.empty() ? "fusion backend decompression failed" : r.error;
                return out;
            }
            out.bytes = std::move(r.data);
        }
        out.ok = true;
    } catch (const std::bad_alloc &) {
        out.error = "archive requires more memory than this browser decoder can safely use";
    } catch (const std::exception &e) {
        out.error = std::string("backend decompression exception: ") + e.what();
    } catch (...) {
        out.error = "unknown backend decompression exception";
    }
    return out;
}

inline bool verify_raw_hash(const std::vector<uint8_t> &raw, const ArchiveInfo &info, std::string &error) {
    const uint32_t crc = pipr_solid::Crc32::compute(raw.data(), raw.size());
    if (crc != info.raw_crc32) {
        error = "CRC-32 mismatch: archive integrity check failed";
        return false;
    }
    const auto sha = pipr_solid::Sha256::compute(raw.data(), raw.size());
    if (sha != info.raw_sha256) {
        error = "SHA-256 mismatch: archive integrity check failed";
        return false;
    }
    return true;
}

inline void append_entry_json(std::string &json, bool &first, const pipr_solid::Entry &e,
                              uint64_t offset, uint64_t size) {
    if (!first) json.push_back(',');
    first = false;
    json += "{\"path\":";
    append_json_string(json, e.path);
    json += ",\"offset\":" + std::to_string(offset);
    json += ",\"size\":" + std::to_string(size);
    json += ",\"isDir\":";
    json += e.type == pipr_solid::EntryType::Directory ? "true" : "false";
    json += ",\"mode\":" + std::to_string(e.mode);
    json.push_back('}');
}

// Reuse pipr_solid's manifest parser and per-entry decoder, but materialize a
// filesystem-independent concatenated payload instead of writing files.  CRCs
// and dedup SHA-256 values are authenticated before success is reported.
inline bool unpack_solid_payload(const std::vector<uint8_t> &stream, std::vector<uint8_t> &out,
                                 std::string &entries_json, std::string &error) {
    if (stream.size() >= 8 && std::memcmp(stream.data(), "PSLD", 4) == 0) {
        const uint8_t *count_ptr = stream.data() + 8;
        const uint8_t *count_end = stream.data() + stream.size();
        uint64_t declared_entries = 0;
        uint64_t declared_data_size = 0;
        if (pipr_solid::read_uvar(count_ptr, count_end, declared_entries) &&
            pipr_solid::read_uvar(count_ptr, count_end, declared_data_size) &&
            (declared_entries > kMaxBrowserEntries || declared_data_size > kMaxBrowserSolidBytes)) {
            error = "solid archive exceeds browser decoder resource limits";
            return false;
        }
    }
    pipr_solid::ParseResult parsed = pipr_solid::parse_manifest(stream.data(), stream.size());
    if (!parsed.ok) {
        error = parsed.error;
        return false;
    }
    if (parsed.manifest.entries.size() > kMaxBrowserEntries) {
        error = "solid archive exceeds browser decoder resource limits";
        return false;
    }

    uint64_t total_size = 0;
    for (const pipr_solid::Entry &e : parsed.manifest.entries) {
        if (e.type != pipr_solid::EntryType::File) continue;
        if (!valid_utf8(e.path)) {
            error = "solid archive path is not valid UTF-8: " + e.path;
            return false;
        }
        if (UINT64_MAX - total_size < e.size || total_size + e.size > (uint64_t)SIZE_MAX) {
            error = "solid output size does not fit in memory";
            return false;
        }
        total_size += e.size;
    }
    for (const pipr_solid::Entry &e : parsed.manifest.entries) {
        if (e.type == pipr_solid::EntryType::Directory && !valid_utf8(e.path)) {
            error = "solid archive path is not valid UTF-8: " + e.path;
            return false;
        }
    }

    if (total_size > kMaxBrowserSolidBytes) {
        error = "solid archive exceeds browser decoder resource limits";
        return false;
    }

    out.clear();
    out.reserve((size_t)total_size);
    entries_json.clear();
    entries_json.push_back('[');
    bool first = true;
    std::vector<std::array<uint8_t, 32>> canonical_sha256(parsed.manifest.entries.size());
    std::vector<uint8_t> canonical_hashed(parsed.manifest.entries.size(), 0);

    for (size_t entry_index = 0; entry_index < parsed.manifest.entries.size(); ++entry_index) {
        const pipr_solid::Entry &e = parsed.manifest.entries[entry_index];
        if (e.type == pipr_solid::EntryType::Directory) {
            append_entry_json(entries_json, first, e, 0, 0);
            continue;
        }

        if (e.dedup) {
            std::string dedup_error;
            if (!pipr_solid::validate_dedup_reference(parsed.manifest.entries, entry_index, e, dedup_error)) {
                error = dedup_error;
                return false;
            }
            if (e.dup_of >= parsed.manifest.entries.size() || !canonical_hashed[(size_t)e.dup_of]) {
                error = "dedup canonical file was not verified: " + e.path;
                return false;
            }
        }

        std::vector<uint8_t> original;
        if (!pipr_solid::decode_entry_bytes(stream.data(), stream.size(), parsed, e, original, error)) return false;
        const uint32_t crc = pipr_solid::Crc32::compute(original.data(), original.size());
        if (crc != e.crc32) {
            error = "CRC-32 mismatch for " + e.path;
            return false;
        }
        if (!e.dedup) {
            canonical_sha256[entry_index] = pipr_solid::Sha256::compute(original.data(), original.size());
            canonical_hashed[entry_index] = 1;
        } else if (canonical_sha256[(size_t)e.dup_of] != e.dedup_sha256) {
            error = "dedup SHA-256 mismatch for " + e.path;
            return false;
        }

        const uint64_t offset = (uint64_t)out.size();
        out.insert(out.end(), original.begin(), original.end());
        append_entry_json(entries_json, first, e, offset, e.size);
    }
    entries_json.push_back(']');
    return true;
}

inline bool decode_archive_memory(const uint8_t *archive, size_t archive_size,
                                  std::vector<uint8_t> &result, std::string &meta,
                                  std::string &error) {
    ArchiveInfo info;
    if (!parse_header(archive, archive_size, info, error)) return false;

    const uint8_t *filter_meta = archive + info.metadata_offset;
    const uint8_t *payload = archive + info.payload_offset;
    uint64_t declared_backend_output = 0;
    if (backend_declared_output_size(info.backend, payload, (size_t)info.backend_size, declared_backend_output) &&
        declared_backend_output > kMaxBrowserFilteredBytes) {
        error = "archive exceeds browser decoder resource limits";
        return false;
    }
    DecodedPayload decoded = decode_backend(info.backend, payload, (size_t)info.backend_size);
    if (!decoded.ok) {
        error = decoded.error;
        return false;
    }

    const size_t stored_lane_size = archive_size - info.payload_offset - (size_t)info.backend_size;
    if (!info.store_lane && decoded.bytes.size() != info.filtered_size) {
        error = "backend output length does not match PPR2 header";
        return false;
    }
    if (info.store_lane) {
        if ((uint64_t)stored_lane_size > info.filtered_size ||
            decoded.bytes.size() != (size_t)(info.filtered_size - stored_lane_size)) {
            error = "split solid lane lengths do not match PPR2 header";
            return false;
        }
        const uint8_t *lane = archive + info.payload_offset + (size_t)info.backend_size;
        decoded.bytes.insert(decoded.bytes.end(), lane, lane + stored_lane_size);
    }

    std::vector<uint8_t> raw;
    if (info.filters && info.filter_meta_size == 4 && std::memcmp(filter_meta, "WRTF", 4) == 0) {
        if (!pipr_wrt::inverse(decoded.bytes, raw, 1)) {
            error = "WRT text transform inversion failed";
            return false;
        }
    } else if (info.filters) {
        if (!pipr_filters::invert(decoded.bytes.data(), decoded.bytes.size(), filter_meta,
                                  (size_t)info.filter_meta_size, raw)) {
            error = "reversible filter inversion failed";
            return false;
        }
    } else {
        raw = std::move(decoded.bytes);
    }
    if (raw.size() != info.raw_size) {
        error = "raw payload length does not match PPR2 header";
        return false;
    }
    if (!verify_raw_hash(raw, info, error)) return false;

    const char *backend = backend_name(info.backend);
    if (!info.solid) {
        result = std::move(raw);
        meta = "{\"solid\":false,\"filename\":";
        append_json_string(meta, info.input_name.empty() ? std::string("output.bin") : info.input_name);
        meta += ",\"rawSize\":" + std::to_string(result.size());
        meta += ",\"backend\":";
        append_json_string(meta, backend);
        meta.push_back('}');
        return true;
    }

    std::string entries_json;
    if (!unpack_solid_payload(raw, result, entries_json, error)) return false;
    meta = "{\"solid\":true,\"rawSize\":" + std::to_string(result.size());
    meta += ",\"backend\":";
    append_json_string(meta, backend);
    meta += ",\"entries\":";
    meta += entries_json;
    meta.push_back('}');
    return true;
}

inline void clear_result_storage() {
    if (!g_result.empty()) pipr_scrypt::secure_zero(g_result.data(), g_result.size());
    std::vector<uint8_t>().swap(g_result);
    std::string().swap(g_meta);
}

inline void set_error(const std::string &error) {
    g_last_error = error;
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
int pipr_wasm_scrypt(const uint8_t *password, int password_len, const uint8_t *salt, int salt_len,
                     int log_n, int r, int p, uint8_t *out_key32) {
    if (!out_key32 || password_len < 0 || salt_len < 0 || log_n < 1 || log_n > 30 || r <= 0 || p <= 0) return 0;
    if ((password_len != 0 && !password) || (salt_len != 0 && !salt)) return 0;
    const uint64_t n = 1ull << (unsigned)log_n;
    return pipr_scrypt::derive(password, (size_t)password_len, salt, (size_t)salt_len,
                               n, (uint32_t)r, (uint32_t)p, out_key32, 32) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE
void pipr_wasm_crc32_begin() {
    g_crc32 = pipr_solid::Crc32();
}

EMSCRIPTEN_KEEPALIVE
int pipr_wasm_crc32_update(const uint8_t *data, int len) {
    if (len < 0 || (!data && len != 0)) return 0;
    g_crc32.update(data, (size_t)len);
    return 1;
}

EMSCRIPTEN_KEEPALIVE
uint32_t pipr_wasm_crc32_value() {
    return g_crc32.value();
}

EMSCRIPTEN_KEEPALIVE
void pipr_wasm_sha256_begin() {
    g_sha256 = pipr_solid::Sha256();
}

EMSCRIPTEN_KEEPALIVE
int pipr_wasm_sha256_update(const uint8_t *data, int len) {
    if (len < 0 || (!data && len != 0)) return 0;
    g_sha256.update(data, (size_t)len);
    return 1;
}

EMSCRIPTEN_KEEPALIVE
int pipr_wasm_sha256_final(uint8_t *out_digest32) {
    if (!out_digest32) return 0;
    const std::array<uint8_t, 32> digest = g_sha256.final();
    std::copy(digest.begin(), digest.end(), out_digest32);
    return 1;
}

EMSCRIPTEN_KEEPALIVE
int pipr_wasm_compress_fast_block(const uint8_t *data, int len) {
    clear_result_storage();
    g_last_error.clear();
    if (len < 0) {
        set_error("negative input length");
        return 0;
    }
    if (!data && len != 0) {
        set_error("null input buffer");
        return 0;
    }
    try {
        pipr_lzp::EncodedBlock block = len == 0
            ? pipr_lzp::EncodedBlock{pipr_lzp::METHOD_STORE, {}}
            : pipr_lzp::compress_block(data, (uint32_t)len, false, 1, true, false);
        if (block.method != pipr_lzp::METHOD_STORE &&
            !pipr_lzp::compressed_block_geometry_valid((uint32_t)len, block.payload.size())) {
            block = pipr_lzp::EncodedBlock{pipr_lzp::METHOD_STORE, std::vector<uint8_t>(data, data + len)};
        }
        if (block.method == pipr_lzp::METHOD_STORE && block.payload.size() != (size_t)len) {
            set_error("fast backend store block length mismatch");
            return 0;
        }
        g_result.reserve(block.payload.size() + 1);
        g_result.push_back(block.method);
        g_result.insert(g_result.end(), block.payload.begin(), block.payload.end());
        return 1;
    } catch (const std::exception &e) {
        clear_result_storage();
        set_error(std::string("fast backend block compression exception: ") + e.what());
        return 0;
    } catch (...) {
        clear_result_storage();
        set_error("unknown fast backend block compression exception");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE
int pipr_wasm_decompress_fast_block(const uint8_t *data, int len, int method, int raw_len, int update_hashes) {
    clear_result_storage();
    g_last_error.clear();
    if (len < 0 || raw_len < 0 || (!data && len != 0)) {
        set_error("invalid fast block input");
        return 0;
    }
    try {
        g_result.resize((size_t)raw_len);
        bool ok = false;
        if (method == pipr_lzp::METHOD_STORE) {
            ok = len == raw_len;
            if (ok && raw_len != 0) std::memcpy(g_result.data(), data, (size_t)raw_len);
        } else if (method == pipr_lzp::METHOD_RLE) {
            ok = pipr_lzp::rle_decode(data, (size_t)len, g_result.data(), (uint32_t)raw_len);
        } else if (method == pipr_lzp::METHOD_LZ) {
            ok = pipr_lzp::decompress_lz_block(data, (size_t)len, g_result.data(), (uint32_t)raw_len);
        } else {
            set_error("fast block method is not streamable");
            clear_result_storage();
            return 0;
        }
        if (!ok) {
            clear_result_storage();
            set_error("fast backend block decompression failed");
            return 0;
        }
        if (update_hashes) {
            if (!g_result.empty()) {
                g_crc32.update(g_result.data(), g_result.size());
                g_sha256.update(g_result.data(), g_result.size());
            }
        }
        return 1;
    } catch (const std::exception &e) {
        clear_result_storage();
        set_error(std::string("fast backend block decompression exception: ") + e.what());
        return 0;
    } catch (...) {
        clear_result_storage();
        set_error("unknown fast backend block decompression exception");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE
int pipr_wasm_compress_fast(const uint8_t *data, int len) {
    clear_result_storage();
    g_last_error.clear();
    if (len < 0) {
        set_error("negative input length");
        return 0;
    }
    if (!data && len != 0) {
        set_error("null input buffer");
        return 0;
    }
    try {
        // Browser workers must stay within linear memory while compression, encryption,
        // and archive buffers coexist; native fast mode may use larger model arenas.
        // Small independent blocks also keep highly compressible large sends inside
        // the decoder's per-block expansion guard instead of falling back to store.
        pipr_lzp::CompressResult compressed = pipr_lzp::compress_buffer(data, (size_t)len, 1, 2ull << 20, true);
        if (!compressed.ok) {
            set_error(compressed.error.empty() ? "fast backend compression failed" : compressed.error);
            return 0;
        }
        g_result = std::move(compressed.archive);
        return 1;
    } catch (const std::exception &e) {
        clear_result_storage();
        set_error(std::string("fast backend compression exception: ") + e.what());
        return 0;
    } catch (...) {
        clear_result_storage();
        set_error("unknown fast backend compression exception");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE
int pipr_wasm_decode(const uint8_t *data, int len) {
    clear_result_storage();
    g_last_error.clear();
    if (len < 0) {
        set_error("negative archive length");
        return 0;
    }
    if (!data && len != 0) {
        set_error("null archive buffer");
        return 0;
    }
    try {
        std::vector<uint8_t> decoded;
        std::string meta;
        std::string error;
        if (!decode_archive_memory(data, (size_t)len, decoded, meta, error)) {
            set_error(error.empty() ? "archive decoding failed" : error);
            return 0;
        }
        g_result = std::move(decoded);
        g_meta = std::move(meta);
        return 1;
    } catch (const std::bad_alloc &) {
        clear_result_storage();
        set_error("archive requires more memory than this browser decoder can safely use");
        return 0;
    } catch (const std::exception &e) {
        clear_result_storage();
        set_error(std::string("archive decoding exception: ") + e.what());
        return 0;
    } catch (...) {
        clear_result_storage();
        set_error("unknown archive decoding exception");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE
const uint8_t *pipr_wasm_result_ptr() {
    static constexpr uint8_t empty = 0;
    return g_result.empty() ? &empty : g_result.data();
}

EMSCRIPTEN_KEEPALIVE
uint32_t pipr_wasm_result_len() {
    return (uint32_t)std::min<size_t>(g_result.size(), (size_t)UINT32_MAX);
}

EMSCRIPTEN_KEEPALIVE
const char *pipr_wasm_result_meta_ptr() {
    return g_meta.data();
}

EMSCRIPTEN_KEEPALIVE
uint32_t pipr_wasm_result_meta_len() {
    return (uint32_t)std::min<size_t>(g_meta.size(), (size_t)UINT32_MAX);
}

EMSCRIPTEN_KEEPALIVE
const char *pipr_wasm_last_error_ptr() {
    return g_last_error.c_str();
}

EMSCRIPTEN_KEEPALIVE
void pipr_wasm_free_result() {
    clear_result_storage();
}

}  // extern "C"
