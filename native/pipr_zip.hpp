// pipr_zip.hpp - defensive, streaming ZIP extraction using the system libarchive.
//
// This header is intentionally self-contained because macOS ships libarchive.2.dylib
// but does not ship archive.h/archive_entry.h.  Only the small stable read/entry
// surface used here is declared.  Link the final binary with -larchive.
//
// Security format decisions (documented API behavior):
//   * The central directory is parsed directly before extraction.  Filenames are
//     decoded deterministically in this order: strict UTF-8 when general-purpose
//     flag bit 11 is set; a valid version-1 Info-ZIP 0x7075 Unicode path whose
//     filename CRC matches; UTF-8 when the raw bytes are valid UTF-8; otherwise
//     CP437 for legacy names.  A malformed strict-UTF-8 name or a CRC-matching
//     but malformed 0x7075 path is rejected.  Stale/unknown-version 0x7075
//     fields are ignored, as the format intends.  Central and local filename,
//     flag, method and local-header offset metadata must agree; ambiguous
//     duplicates are rejected.
//   * Decoded names are validated as Unicode UTF-8.  C0/C1 control characters,
//     NUL, empty components, "." and "..", absolute paths, drive-letter-like
//     components and paths over 4096 bytes are rejected.  Exactly one trailing
//     slash is accepted for entries whose ZIP type is a directory (the
//     conventional ZIP spelling) and removed before validation.  Additional
//     trailing slashes are rejected.
//   * Archive member backslashes are deterministically normalized to forward
//     slashes before validation.  libarchive already performs this transformation
//     for some Windows-created entries before exposing a pathname, so attempting
//     to reject only the backslashes that remain would make behavior depend on
//     internal libarchive heuristics.  Normalizing first and then applying the
//     strict component rules above is deterministic; traversal components created
//     by that normalization are still rejected.
//   * Exact duplicate decoded paths and file/directory prefix conflicts are
//     rejected before extraction.  Before any compressed data is decoded, the
//     output directory tree is also materialized once in the private staging
//     directory.  On macOS this makes case-insensitive and Unicode-normalization
//     file collisions fail early using the real destination filesystem semantics
//     (APFS is commonly both case-insensitive and normalization-insensitive).
//     This is filesystem-semantics detection, not a full independent Unicode
//     collation implementation; directory entries whose names differ only by
//     case/normalization can still be merged by the destination filesystem when
//     their contents do not collide.
//   * Only compression methods 0 (stored) and 8 (deflate) are accepted.  ZIP
//     entries with traditional encryption, strong encryption, central-directory
//     encryption or WinZip AES method 99 are rejected before extraction.
//   * Hardlinks, devices, FIFOs, sockets, encrypted entries, and unknown entry
//     types are rejected.  Regular files and directories are extracted.  Symlinks
//     are extracted only when their targets are valid UTF-8, at most 1024 bytes,
//     relative, free of unsafe components, and cannot escape the extraction root.
//     Because libarchive exposes symlink targets as metadata rather than a payload
//     stream, pipr independently inflates/reads symlink members and validates
//     their exact bytes and central-directory CRC before creating them.
//   * Extraction happens in a random mode-0700 sibling staging directory.  The
//     output leaf is installed atomically with RENAME_EXCL/RENAME_SWAP on macOS
//     or renameat2 RENAME_NOREPLACE/RENAME_EXCHANGE on Linux only after the archive
//     reaches EOF and every byte passes the configured limits.  Staging is removed
//     on failure.  Entries are written through openat/mkdirat with O_NOFOLLOW.
//     Atomic replacement is not implemented by every destination filesystem
//     (notably some FAT/exFAT-style volumes); on such a volume extraction can
//     complete in staging but final installation fails cleanly rather than
//     falling back to a non-atomic copy.
//   * Permission restoration keeps only owner/group/other rwx bits, strips all
//     setuid/setgid/sticky bits, and strips group/other write bits.  ZIP uid/gid,
//     ACLs, arbitrary xattrs and file flags are never restored.
//   * On macOS only the input ZIP's com.apple.quarantine xattr (capped at 4096
//     bytes) is propagated to extracted regular files and directories.  xattr
//     read/write failures never fail extraction; the first such problem is
//     reported as a warning.  No other xattr is copied.
//   * Before extraction, fstatvfs/statvfs space accounting on the output parent
//     requires the central-directory declared uncompressed bytes plus a
//     conservative slack estimate (file data rounded up to filesystem blocks,
//     1 MiB base, 512 bytes per entry, and one filesystem block for the root
//     plus each explicit directory).  This is a preflight heuristic, not a guarantee: filesystem
//     compression, sparse files, metadata implementation and lying ZIP size
//     fields can make real consumption differ.  Streaming byte limits still
//     apply while extracting.
//   * libarchive's AppleDouble/__MACOSX resource-fork hiding is disabled so
//     every central-directory member is accounted for explicitly.  Resource-fork
//     payloads are treated as ordinary bytes, never as xattrs or metadata.
//
// The output root represents the payload.  If every archive member is inside one
// top-level directory, that directory name is the automatic output leaf and the
// common first component is stripped below it.  Otherwise a synthetic wrapper leaf
// is derived from the ZIP basename (without a trailing .zip, ASCII case-insensitive)
// and archive paths are preserved below it.  An explicit ExtractOptions::output_root
// replaces only that final output-root path; the same payload normalization applies.
//
// The compression-ratio check compares produced uncompressed bytes with the sum
// of compressed member sizes recorded in the central directory (including ZIP64
// size fields when present).  It is an archive-wide aggregate control, not a
// per-member ratio limit.  Member headers and archive padding are deliberately
// excluded from the denominator so that SFX stubs or comments cannot dilute the
// measurement.
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>
#include <zlib.h>
#if defined(__APPLE__)
#include <sys/stdio.h>
#include <sys/xattr.h>
#endif
#if defined(__linux__)
#include <linux/fs.h>
#include <sys/random.h>
#include <sys/syscall.h>
#endif

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef AT_SYMLINK_NOFOLLOW
#define AT_SYMLINK_NOFOLLOW 0
#endif

extern "C" {
struct archive;
struct archive_entry;

struct archive *archive_read_new(void);
int archive_read_support_format_zip_seekable(struct archive *);
int archive_read_set_options(struct archive *, const char *);
int archive_read_open_fd(struct archive *, int, size_t);
int archive_read_next_header(struct archive *, struct archive_entry **);
ssize_t archive_read_data(struct archive *, void *, size_t);
int archive_read_data_skip(struct archive *);
int archive_read_free(struct archive *);
int archive_read_has_encrypted_entries(struct archive *);
const char *archive_error_string(struct archive *);

const char *archive_entry_pathname(struct archive_entry *);
const char *archive_entry_pathname_utf8(struct archive_entry *);
const char *archive_entry_hardlink(struct archive_entry *);
const char *archive_entry_symlink(struct archive_entry *);
mode_t archive_entry_filetype(struct archive_entry *);
mode_t archive_entry_perm(struct archive_entry *);
int64_t archive_entry_size(struct archive_entry *);
int archive_entry_size_is_set(struct archive_entry *);
int archive_entry_is_encrypted(struct archive_entry *);
time_t archive_entry_mtime(struct archive_entry *);
long archive_entry_mtime_nsec(struct archive_entry *);
int archive_entry_mtime_is_set(struct archive_entry *);
}

namespace pipr_zip {

inline constexpr size_t kMaxArchivePathBytes = 4096;
inline constexpr size_t kMaxLeafBytes = 255;
inline constexpr uint64_t kDefaultMaxEntries = 100000;
inline constexpr uint64_t kDefaultMaxFileBytes = 1ull << 30;        // 1 GiB
inline constexpr uint64_t kDefaultMaxTotalBytes = 4ull << 30;       // 4 GiB
inline constexpr uint64_t kDefaultMaxCompressionRatio = 1000;
inline constexpr uint64_t kDefaultMaxDirectoryMetadataBytes = 16ull << 20;
inline constexpr uint64_t kDefaultMaxCentralDirectoryMetadataBytes = 64ull << 20;
inline constexpr size_t kQuarantineXattrMaxBytes = 4096;
inline constexpr uint64_t kFreeSpaceBaseSlackBytes = 1ull << 20;
inline constexpr uint64_t kFreeSpacePerEntrySlackBytes = 512;
inline constexpr size_t kCopyBufferBytes = 128 * 1024;

enum class CollisionPolicy {
    fail,         // Refuse installation if the output leaf already exists (default).
    make_unique,  // Try "name", then "name 2", "name 3", ... race-safely.
    overwrite     // Atomically exchange with an existing leaf, then recursively delete the old object.
};

using ExtractProgressCallback = std::function<void(uint64_t completed_bytes, uint64_t total_bytes)>;

// Zero for any numeric limit disables that particular limit.  Limits are checked
// against sizes declared in the central directory before extraction and again
// against bytes actually produced while streaming.
struct ExtractOptions {
    std::string output_root;  // Empty means derive the output root beside the ZIP.
    CollisionPolicy collision_policy = CollisionPolicy::fail;
    uint64_t max_entries = kDefaultMaxEntries;
    uint64_t max_file_bytes = kDefaultMaxFileBytes;
    uint64_t max_total_bytes = kDefaultMaxTotalBytes;
    uint64_t max_compression_ratio = kDefaultMaxCompressionRatio;
    uint64_t max_directory_metadata_bytes = kDefaultMaxDirectoryMetadataBytes;
    // Bounds the in-memory canonical names and fixed per-entry records retained
    // for deterministic preflight.  Zero disables this particular limit.
    uint64_t max_central_directory_metadata_bytes = kDefaultMaxCentralDirectoryMetadataBytes;
    // macOS only: copy only com.apple.quarantine, capped at kQuarantineXattrMaxBytes.
    bool propagate_quarantine_xattr = true;
    // Fail before extraction when statvfs space accounting cannot prove that the
    // declared output bytes plus conservative slack currently fit on the output volume.
    bool free_space_preflight = true;
    // Exact cumulative uncompressed bytes written or validated as symlink payloads.
    // The total is the central-directory declared file-byte total.
    ExtractProgressCallback progress;
};

struct ExtractResult {
    bool ok = false;
    std::string error;
    std::string warning;
    std::string output_root;  // Absolute path actually installed on success.
    bool output_name_adjusted = false;
    uint64_t entries = 0;       // Archive entries processed.
    uint64_t files = 0;         // Regular-file entries processed.
    uint64_t directories = 0;   // Directory entries processed (not unique directory objects).
    uint64_t uncompressed_bytes = 0;
};

// Name-decoding provenance exposed by list_zip.  The values are stable API.
enum class ZipNameEncoding {
    utf8_flag,       // General-purpose bit 11; raw name was strict UTF-8.
    unicode_extra,   // Valid Info-ZIP 0x7075 Unicode path replacement.
    utf8_heuristic,  // No flag/replacement, but raw bytes were valid UTF-8.
    cp437            // Legacy non-UTF-8 bytes decoded as CP437.
};

// Strict metadata for one archive member.  `path` is the decoded canonical
// archive-relative path (directories have no trailing slash), not the output path
// after single-root stripping.  Entries are reported in central-directory order.
// This API intentionally rejects archives outside the extractor's supported
// subset instead of acting as a forensic parser for malformed or unsupported ZIPs.
struct ZipEntryMetadata {
    std::string path;
    bool directory = false;
    bool symlink = false;
    uint64_t uncompressed_size = 0;
    uint64_t compressed_size = 0;
    uint32_t crc32 = 0;
    uint16_t compression_method = 0;  // 0 stored or 8 deflate in accepted archives.
    uint16_t flags = 0;
    uint16_t dos_time = 0;
    uint16_t dos_date = 0;
    uint8_t creator_system = 0;
    uint32_t external_attributes = 0;
    ZipNameEncoding name_encoding = ZipNameEncoding::cp437;
};

struct ZipListResult {
    bool ok = false;
    std::string error;
    std::vector<ZipEntryMetadata> entries;
    uint64_t entry_count = 0;
    uint64_t files = 0;
    uint64_t directories = 0;
    uint64_t compressed_member_bytes = 0;
    uint64_t declared_uncompressed_file_bytes = 0;
    bool strip_single_root = false;
    std::string single_root;
};

struct ZipTestResult {
    bool ok = false;
    std::string error;
    uint64_t entries = 0;
    uint64_t files = 0;
    uint64_t directories = 0;
    uint64_t uncompressed_bytes = 0;
};

inline ExtractResult extract(const std::string &zip_path, const ExtractOptions &options = ExtractOptions());
inline ExtractResult extract_zip(const std::string &zip_path, const ExtractOptions &options = ExtractOptions());
// Validate structure/metadata and return strict central-directory metadata without extracting.
inline ZipListResult list_zip(const std::string &zip_path, const ExtractOptions &options = ExtractOptions());
// Fully decompress every regular file and independently validate every symlink
// payload to check sizes, CRCs and safety limits without writing output.
// Output-dependent checks (destination existence, free space and filesystem case/normalization
// collisions) are not part of test_zip; logical duplicate/path-conflict preflight is.
inline ZipTestResult test_zip(const std::string &zip_path, const ExtractOptions &options = ExtractOptions());

namespace detail {

namespace fs = std::filesystem;

inline constexpr int kArchiveOk = 0;
inline constexpr int kArchiveEof = 1;
inline constexpr int kArchiveWarn = -20;
inline constexpr mode_t kArchiveTypeRegular = 0100000;
inline constexpr mode_t kArchiveTypeDirectory = 0040000;
inline constexpr mode_t kArchiveTypeSymlink = 0120000;
inline constexpr uint64_t kMaxSymlinkTargetBytes = 1024;
inline constexpr unsigned kMaxUniqueAttempts = 10000;
inline constexpr unsigned kMaxRemovalDepth = 4096;

inline std::string quote(const std::string &s) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out("'");
    for (const char input : s) {
        const unsigned char c = (unsigned char)input;
        if (c == '\\' || c == '\'') {
            out.push_back('\\');
            out.push_back((char)c);
        } else if (c < 0x20 || c >= 0x7f) {
            out += "\\x";
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        } else {
            out.push_back((char)c);
        }
    }
    out.push_back('\'');
    return out;
}

inline std::string errno_text(const std::string &what, int error_number) {
#if defined(__APPLE__)
    // strerror_r is the POSIX/XSI int-returning form on Darwin.  Unlike strerror,
    // it is safe for concurrent callers of this library header.
    char message[256] = {};
    if (::strerror_r(error_number, message, sizeof(message)) == 0) {
        return what + ": " + message;
    }
    return what + ": errno " + std::to_string(error_number);
#else
    return what + ": " + std::strerror(error_number);
#endif
}

inline void append_warning(std::string &warning, const std::string &addition) {
    if (addition.empty()) return;
    if (!warning.empty()) warning += "; ";
    warning += addition;
}

inline bool valid_utf8(const std::string &s) {
    const auto *p = (const uint8_t *)s.data();
    for (size_t i = 0; i < s.size();) {
        const uint8_t c = p[i];
        if (c < 0x80) {
            ++i;
            continue;
        }
        const auto continuation_count_ok = [&](size_t n) {
            if (i + n > s.size()) return false;
            for (size_t j = 1; j < n; ++j) {
                if ((p[i + j] & 0xc0) != 0x80) return false;
            }
            return true;
        };
        if (c >= 0xc2 && c <= 0xdf && continuation_count_ok(2)) {
            i += 2;
            continue;
        }
        if (c >= 0xe0 && c <= 0xef && continuation_count_ok(3) &&
            !(c == 0xe0 && p[i + 1] < 0xa0) &&
            !(c == 0xed && p[i + 1] >= 0xa0)) {
            i += 3;
            continue;
        }
        if (c >= 0xf0 && c <= 0xf4 && continuation_count_ok(4) &&
            !(c == 0xf0 && p[i + 1] < 0x90) &&
            !(c == 0xf4 && p[i + 1] >= 0x90)) {
            i += 4;
            continue;
        }
        return false;
    }
    return true;
}

// valid_utf8 must already have accepted the input.  This decoder intentionally
// recognizes only ASCII control characters and Unicode C1 controls; filenames
// with other Unicode semantics (including normalization differences) remain
// valid byte strings and are handled by destination-filesystem collision checks.
inline bool contains_unicode_control(const std::string &s) {
    const auto *p = (const uint8_t *)s.data();
    for (size_t i = 0; i < s.size();) {
        const uint8_t c = p[i];
        uint32_t scalar = 0;
        if (c < 0x80) {
            scalar = c;
            ++i;
        } else if (c < 0xe0) {
            scalar = ((uint32_t)(c & 0x1f) << 6) | (uint32_t)(p[i + 1] & 0x3f);
            i += 2;
        } else if (c < 0xf0) {
            scalar = ((uint32_t)(c & 0x0f) << 12) | ((uint32_t)(p[i + 1] & 0x3f) << 6) |
                     (uint32_t)(p[i + 2] & 0x3f);
            i += 3;
        } else {
            scalar = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(p[i + 1] & 0x3f) << 12) |
                     ((uint32_t)(p[i + 2] & 0x3f) << 6) | (uint32_t)(p[i + 3] & 0x3f);
            i += 4;
        }
        if (scalar <= 0x1f || (scalar >= 0x7f && scalar <= 0x9f)) return true;
    }
    return false;
}

inline void append_utf8(std::string &out, uint32_t scalar) {
    if (scalar < 0x80) {
        out.push_back((char)scalar);
    } else if (scalar < 0x800) {
        out.push_back((char)(0xc0 | (scalar >> 6)));
        out.push_back((char)(0x80 | (scalar & 0x3f)));
    } else {
        out.push_back((char)(0xe0 | (scalar >> 12)));
        out.push_back((char)(0x80 | ((scalar >> 6) & 0x3f)));
        out.push_back((char)(0x80 | (scalar & 0x3f)));
    }
}

inline constexpr std::array<uint16_t, 128> kCp437High = {
    0x00c7, 0x00fc, 0x00e9, 0x00e2, 0x00e4, 0x00e0, 0x00e5, 0x00e7,
    0x00ea, 0x00eb, 0x00e8, 0x00ef, 0x00ee, 0x00ec, 0x00c4, 0x00c5,
    0x00c9, 0x00e6, 0x00c6, 0x00f4, 0x00f6, 0x00f2, 0x00fb, 0x00f9,
    0x00ff, 0x00d6, 0x00dc, 0x00a2, 0x00a3, 0x00a5, 0x20a7, 0x0192,
    0x00e1, 0x00ed, 0x00f3, 0x00fa, 0x00f1, 0x00d1, 0x00aa, 0x00ba,
    0x00bf, 0x2310, 0x00ac, 0x00bd, 0x00bc, 0x00a1, 0x00ab, 0x00bb,
    0x2591, 0x2592, 0x2593, 0x2502, 0x2524, 0x2561, 0x2562, 0x2556,
    0x2555, 0x2563, 0x2551, 0x2557, 0x255d, 0x255c, 0x255b, 0x2510,
    0x2514, 0x2534, 0x252c, 0x251c, 0x2500, 0x253c, 0x255e, 0x255f,
    0x255a, 0x2554, 0x2569, 0x2566, 0x2560, 0x2550, 0x256c, 0x2567,
    0x2568, 0x2564, 0x2565, 0x2559, 0x2558, 0x2552, 0x2553, 0x256b,
    0x256a, 0x2518, 0x250c, 0x2588, 0x2584, 0x258c, 0x2590, 0x2580,
    0x03b1, 0x00df, 0x0393, 0x03c0, 0x03a3, 0x03c3, 0x00b5, 0x03c4,
    0x03a6, 0x0398, 0x03a9, 0x03b4, 0x221e, 0x03c6, 0x03b5, 0x2229,
    0x2261, 0x00b1, 0x2265, 0x2264, 0x2320, 0x2321, 0x00f7, 0x2248,
    0x00b0, 0x2219, 0x00b7, 0x221a, 0x207f, 0x00b2, 0x25a0, 0x00a0
};

inline std::string cp437_to_utf8(const std::string &raw) {
    std::string out;
    out.reserve(raw.size());
    for (const char input : raw) {
        const uint8_t c = (uint8_t)input;
        if (c < 0x80) out.push_back((char)c);
        else append_utf8(out, kCp437High[c - 0x80]);
    }
    return out;
}

inline uint32_t zip_crc32(const uint8_t *data, size_t size) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> result {};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t value = i;
            for (unsigned bit = 0; bit < 8; ++bit) {
                value = (value & 1) ? (0xedb88320u ^ (value >> 1)) : (value >> 1);
            }
            result[i] = value;
        }
        return result;
    }();
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < size; ++i) {
        crc = table[(crc ^ data[i]) & 0xff] ^ (crc >> 8);
    }
    return crc ^ 0xffffffffu;
}

inline bool ascii_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

inline bool drive_letterish(const std::string &component) {
    return component.size() >= 2 && ascii_alpha(component[0]) && component[1] == ':';
}

inline std::vector<std::string> split_components(const std::string &path) {
    std::vector<std::string> components;
    size_t pos = 0;
    while (pos <= path.size()) {
        const size_t slash = path.find('/', pos);
        const size_t end = slash == std::string::npos ? path.size() : slash;
        components.push_back(path.substr(pos, end - pos));
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return components;
}

inline std::string join_components(const std::vector<std::string> &components) {
    std::string out;
    for (size_t i = 0; i < components.size(); ++i) {
        if (i) out.push_back('/');
        out += components[i];
    }
    return out;
}

struct CanonicalPath {
    std::string text;
    std::vector<std::string> components;
};

inline bool canonicalize_archive_path(std::string raw, bool directory_entry,
                                      CanonicalPath &out, std::string &error) {
    // Normalize before every other structural decision.  This also catches mixed
    // separator spellings that libarchive's own Windows-only heuristic leaves as
    // literal backslashes.  Validation below then treats the normalized form as
    // the one and only meaning of the member name.
    for (char &c : raw) {
        if (c == '\\') c = '/';
    }

    // ZIP directory entries conventionally end in one slash.  Accept that spelling
    // only for directory-typed entries; do not silently accept repeated slashes.
    if (directory_entry && raw.size() > 1 && raw.back() == '/') raw.pop_back();

    if (raw.empty()) {
        error = "ZIP entry path is empty";
        return false;
    }
    if (raw.size() > kMaxArchivePathBytes) {
        error = "ZIP entry path exceeds 4096 bytes: " + quote(raw);
        return false;
    }
    if (raw.find('\0') != std::string::npos) {
        error = "ZIP entry path contains NUL";
        return false;
    }
    if (!valid_utf8(raw)) {
        error = "ZIP entry path is not valid UTF-8: " + quote(raw);
        return false;
    }
    if (contains_unicode_control(raw)) {
        error = "ZIP entry path contains a control character: " + quote(raw);
        return false;
    }
    if (raw.front() == '/') {
        error = "absolute ZIP entry path rejected: " + quote(raw);
        return false;
    }
    out.components = split_components(raw);
    for (const std::string &component : out.components) {
        if (component.empty() || component == "." || component == "..") {
            error = "ZIP entry path contains an empty, dot, or dotdot component: " + quote(raw);
            return false;
        }
        if (component.size() > kMaxLeafBytes) {
            error = "ZIP entry path component exceeds filesystem leaf limit: " + quote(raw);
            return false;
        }
        if (drive_letterish(component)) {
            error = "drive-letter-like ZIP path component rejected: " + quote(raw);
            return false;
        }
    }
    out.text = std::move(raw);
    return true;
}

inline bool valid_contained_symlink_target(const std::string &target,
                                           const std::vector<std::string> &output_components,
                                           std::string &error) {
    const std::string member = join_components(output_components);
    if (output_components.empty()) {
        error = "symlink entry cannot occupy the stripped archive root";
        return false;
    }
    if (target.empty()) {
        error = "ZIP symlink target is empty: " + quote(member);
        return false;
    }
    if (target.size() > kMaxSymlinkTargetBytes) {
        error = "ZIP symlink target exceeds the safety length limit: " + quote(member);
        return false;
    }
    if (!valid_utf8(target) || contains_unicode_control(target) || target.find('\\') != std::string::npos) {
        error = "ZIP symlink target is not safe UTF-8: " + quote(member);
        return false;
    }
    if (target.front() == '/') {
        error = "absolute ZIP symlink target rejected: " + quote(member);
        return false;
    }

    size_t depth = output_components.size() - 1;
    bool have_component = false;
    for (const std::string &component : split_components(target)) {
        if (component.empty()) {
            error = "ZIP symlink target contains an empty component: " + quote(member);
            return false;
        }
        if (component == ".") continue;
        if (component == "..") {
            if (depth == 0) {
                error = "ZIP symlink target escapes the extraction root: " + quote(member);
                return false;
            }
            --depth;
            continue;
        }
        if (component.size() > kMaxLeafBytes || drive_letterish(component)) {
            error = "ZIP symlink target contains an unsafe component: " + quote(member);
            return false;
        }
        ++depth;
        have_component = true;
    }
    if (!have_component) {
        error = "ZIP symlink target does not name an object below the extraction root: " + quote(member);
        return false;
    }
    return true;
}

class UniqueFd {
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) : fd_(fd) {}
    UniqueFd(const UniqueFd &) = delete;
    UniqueFd &operator=(const UniqueFd &) = delete;
    UniqueFd(UniqueFd &&other) noexcept : fd_(other.release()) {}
    UniqueFd &operator=(UniqueFd &&other) noexcept {
        if (this != &other) reset(other.release());
        return *this;
    }
    ~UniqueFd() { reset(); }

    int get() const noexcept { return fd_; }
    explicit operator bool() const noexcept { return fd_ >= 0; }
    int release() noexcept {
        const int old = fd_;
        fd_ = -1;
        return old;
    }
    void reset(int next = -1) noexcept {
        if (fd_ >= 0) ::close(fd_);
        fd_ = next;
    }

private:
    int fd_ = -1;
};

inline UniqueFd duplicate_fd(int fd) {
#if defined(F_DUPFD_CLOEXEC)
    return UniqueFd(::fcntl(fd, F_DUPFD_CLOEXEC, 0));
#else
    return UniqueFd(::dup(fd));
#endif
}

inline bool read_directory_names(int fd, std::vector<std::string> &names, std::string &error) {
    names.clear();
    UniqueFd dup = duplicate_fd(fd);
    if (!dup) {
        error = errno_text("cannot duplicate directory descriptor for cleanup", errno);
        return false;
    }
    DIR *dir = ::fdopendir(dup.get());
    if (!dir) {
        error = errno_text("cannot open directory stream for cleanup", errno);
        return false;
    }
    dup.release();  // closedir now owns the descriptor.
    errno = 0;
    while (dirent *de = ::readdir(dir)) {
        if (std::strcmp(de->d_name, ".") == 0 || std::strcmp(de->d_name, "..") == 0) continue;
        names.emplace_back(de->d_name);
    }
    const int read_error = errno;
    const int close_error = ::closedir(dir) == 0 ? 0 : errno;
    if (read_error != 0) {
        error = errno_text("cannot read directory during cleanup", read_error);
        return false;
    }
    if (close_error != 0) {
        error = errno_text("cannot close directory during cleanup", close_error);
        return false;
    }
    return true;
}

inline void strengthen_directory_for_removal(int fd) {
    struct stat st {};
    if (::fstat(fd, &st) == 0 && S_ISDIR(st.st_mode)) {
        // Read-only directory modes are common in archives.  Deletion needs owner
        // write/search permission.  This touches only permission bits and only an
        // object that is already being explicitly removed.
        (void)::fchmod(fd, (st.st_mode & 0777) | 0700);
    }
}

inline bool remove_directory_contents(int dirfd, unsigned depth, std::string &error) {
    if (depth > kMaxRemovalDepth) {
        error = "directory cleanup depth exceeds safety limit";
        return false;
    }
    strengthen_directory_for_removal(dirfd);
    std::vector<std::string> names;
    if (!read_directory_names(dirfd, names, error)) return false;

    for (const std::string &name : names) {
        struct stat st {};
        if (::fstatat(dirfd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
            if (errno == ENOENT) continue;
            error = errno_text("cannot inspect " + quote(name) + " during cleanup", errno);
            return false;
        }
        if (S_ISDIR(st.st_mode)) {
            const int chmod_result = ::fchmodat(dirfd, name.c_str(), (st.st_mode & 0777) | 0700, AT_SYMLINK_NOFOLLOW);
            (void)chmod_result;
            UniqueFd child(::openat(dirfd, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
            if (!child) {
                error = errno_text("cannot open directory " + quote(name) + " during cleanup", errno);
                return false;
            }
            if (!remove_directory_contents(child.get(), depth + 1, error)) return false;
            child.reset();
            if (::unlinkat(dirfd, name.c_str(), AT_REMOVEDIR) != 0 && errno != ENOENT) {
                error = errno_text("cannot remove directory " + quote(name) + " during cleanup", errno);
                return false;
            }
        } else {
            if (::unlinkat(dirfd, name.c_str(), 0) != 0 && errno != ENOENT) {
                error = errno_text("cannot remove " + quote(name) + " during cleanup", errno);
                return false;
            }
        }
    }
    return true;
}

inline bool remove_tree_at(int parentfd, const std::string &leaf, std::string &error) {
    struct stat st {};
    if (::fstatat(parentfd, leaf.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
        if (errno == ENOENT) return true;
        error = errno_text("cannot inspect cleanup root " + quote(leaf), errno);
        return false;
    }
    if (!S_ISDIR(st.st_mode)) {
        if (::unlinkat(parentfd, leaf.c_str(), 0) != 0 && errno != ENOENT) {
            error = errno_text("cannot remove cleanup leaf " + quote(leaf), errno);
            return false;
        }
        return true;
    }

    const int chmod_result = ::fchmodat(parentfd, leaf.c_str(), (st.st_mode & 0777) | 0700, AT_SYMLINK_NOFOLLOW);
    (void)chmod_result;
    UniqueFd dir(::openat(parentfd, leaf.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (!dir) {
        error = errno_text("cannot open cleanup directory " + quote(leaf), errno);
        return false;
    }
    if (!remove_directory_contents(dir.get(), 0, error)) return false;
    dir.reset();
    if (::unlinkat(parentfd, leaf.c_str(), AT_REMOVEDIR) != 0 && errno != ENOENT) {
        error = errno_text("cannot remove cleanup directory " + quote(leaf), errno);
        return false;
    }
    return true;
}

struct StagingDir {
    int parent_fd = -1;
    std::string leaf;
    bool active = false;

    StagingDir() = default;
    StagingDir(const StagingDir &) = delete;
    StagingDir &operator=(const StagingDir &) = delete;
    ~StagingDir() {
        if (active && parent_fd >= 0) {
            try {
                std::string ignored;
                (void)remove_tree_at(parent_fd, leaf, ignored);
            } catch (...) {
                // Cleanup is best-effort in a noexcept destructor.
            }
        }
    }
    void release() noexcept { active = false; }
};

inline std::string archive_error(struct archive *a, const char *fallback) {
    const char *message = archive_error_string(a);
    return message && *message ? std::string(message) : std::string(fallback);
}

class ArchiveReader {
public:
    ArchiveReader() = default;
    ArchiveReader(const ArchiveReader &) = delete;
    ArchiveReader &operator=(const ArchiveReader &) = delete;
    ~ArchiveReader() {
        if (archive_) (void)archive_read_free(archive_);
    }

    bool open(int fd, std::string &error) {
        close();
        if (::lseek(fd, 0, SEEK_SET) < 0) {
            error = errno_text("cannot rewind ZIP input", errno);
            return false;
        }
        archive_ = archive_read_new();
        if (!archive_) {
            error = "cannot allocate libarchive reader";
            return false;
        }
        if (archive_read_support_format_zip_seekable(archive_) != kArchiveOk) {
            error = archive_error(archive_, "cannot enable seekable ZIP support");
            close();
            return false;
        }
        // On macOS libarchive otherwise hides __MACOSX AppleDouble/resource-fork
        // members (and can synthesize directory entries), which would make its
        // entry sequence differ from the central directory that this reader
        // validates.  An empty mac-ext value disables that compatibility feature.
        if (archive_read_set_options(archive_, "mac-ext=") != kArchiveOk) {
            error = archive_error(archive_, "cannot configure deterministic ZIP metadata handling");
            close();
            return false;
        }
        if (archive_read_open_fd(archive_, fd, kCopyBufferBytes) != kArchiveOk) {
            error = archive_error(archive_, "cannot open ZIP archive");
            close();
            return false;
        }
        return true;
    }

    struct archive *get() const noexcept { return archive_; }

    void close() noexcept {
        if (archive_) {
            (void)archive_read_free(archive_);
            archive_ = nullptr;
        }
    }

private:
    struct archive *archive_ = nullptr;
};

// pipr parses ZIP names directly from the central directory, so libarchive's
// locale-dependent pathname conversion is only an implementation side effect.
// In a non-UTF-8 C locale libarchive returns ARCHIVE_WARN for a valid UTF-8
// ZIP name even though the entry metadata and payload remain usable.  Accept
// that specific warning; all other warnings and failures remain fatal.
inline bool read_next_header(ArchiveReader &reader, struct archive_entry *&entry,
                             bool &eof, std::string &error, const char *fallback,
                             bool *pathname_conversion_warning = nullptr) {
    eof = false;
    if (pathname_conversion_warning != nullptr) *pathname_conversion_warning = false;
    const int status = archive_read_next_header(reader.get(), &entry);
    if (status == kArchiveEof) {
        eof = true;
        return true;
    }
    if (status == kArchiveOk) return true;
    if (status == kArchiveWarn) {
        const char *message = archive_error_string(reader.get());
        if (message != nullptr &&
            std::strncmp(message, "Pathname cannot be converted from ", 34) == 0 &&
            std::strstr(message, " to current locale.") != nullptr) {
            if (pathname_conversion_warning != nullptr) *pathname_conversion_warning = true;
            return true;
        }
    }
    error = archive_error(reader.get(), fallback);
    return false;
}

inline mode_t sanitized_permissions(mode_t archive_permissions, bool directory) {
    mode_t permissions = archive_permissions & 0777;
    permissions &= 0755;  // Never restore group/other write, setuid, setgid, or sticky.
    if (directory && (permissions & 0600) != 0) permissions |= 0100;
    if (permissions == 0) permissions = directory ? 0755 : 0644;
    return permissions;
}

struct CentralRecord {
    CanonicalPath path;
    bool directory = false;
    bool symlink = false;
    uint64_t uncompressed_size = 0;
    uint64_t compressed_size = 0;
    uint64_t local_header_offset = 0;  // Absolute after any prepended-data correction.
    uint64_t data_offset = 0;          // Absolute first compressed-payload byte.
    uint32_t crc32 = 0;
    uint32_t external_attributes = 0;
    uint16_t compression_method = 0;
    uint16_t flags = 0;
    uint16_t dos_time = 0;
    uint16_t dos_date = 0;
    uint8_t creator_system = 0;
    ZipNameEncoding name_encoding = ZipNameEncoding::cp437;
};

struct CentralDirectoryScan {
    uint64_t entry_count = 0;
    uint64_t compressed_file_bytes = 0;
    uint64_t metadata_bytes = 0;
    std::vector<CentralRecord> records;       // Central-directory order.
    std::vector<size_t> local_order;          // Record indexes in local-header order.
};

inline bool validate_symlink_payload(int fd, const CentralRecord &record,
                                     const std::string &expected_target,
                                     std::string &error);

struct EntryInfo {
    CanonicalPath path;
    bool directory = false;
    bool symlink = false;
    uint64_t size = 0;
    bool size_set = false;
    std::string symlink_target;
    mode_t permissions = 0644;
    bool has_mtime = false;
    timespec mtime {};
};

inline bool inspect_entry(struct archive_entry *entry, const CentralRecord &central,
                          EntryInfo &info, std::string &error,
                          bool pathname_conversion_warning = false) {
    info.path = central.path;
    info.directory = central.directory;

    if (archive_entry_is_encrypted(entry)) {
        error = "encrypted ZIP entries are not supported: " + quote(info.path.text);
        return false;
    }

    if (archive_entry_hardlink(entry) != nullptr) {
        error = "hardlink ZIP entries are not supported: " + quote(info.path.text);
        return false;
    }

    const mode_t type = archive_entry_filetype(entry);
    bool libarchive_directory = false;
    bool libarchive_symlink = false;
    if (type == kArchiveTypeDirectory) {
        libarchive_directory = true;
    } else if (type == kArchiveTypeRegular) {
        libarchive_directory = false;
    } else if (type == kArchiveTypeSymlink) {
        libarchive_symlink = true;
    } else {
        error = "unsupported ZIP entry type (only regular files, directories, and safe symlinks are allowed): " +
                quote(info.path.text);
        return false;
    }
    const bool directory_mismatch = libarchive_directory != central.directory;
    const bool warning_induced_directory_type =
        pathname_conversion_warning && central.directory && type == kArchiveTypeRegular;
    if ((directory_mismatch && !warning_induced_directory_type) || libarchive_symlink != central.symlink) {
        error = "ZIP central directory entry type does not match libarchive decoding: " + quote(info.path.text);
        return false;
    }
    info.symlink = central.symlink;

    info.size = 0;
    info.size_set = archive_entry_size_is_set(entry) != 0;
    if (info.symlink) {
        const char *target = archive_entry_symlink(entry);
        if (target == nullptr) {
            error = "ZIP symlink entry has no decoded target: " + quote(info.path.text);
            return false;
        }
        info.symlink_target = target;
        info.size = central.uncompressed_size;
        info.size_set = true;
        if (info.symlink_target.size() != central.uncompressed_size) {
            error = "ZIP symlink target length does not match central directory: " + quote(info.path.text);
            return false;
        }
    } else if (!info.directory) {
        if (!info.size_set) {
            error = "ZIP file entry has no declared uncompressed size: " + quote(info.path.text);
            return false;
        }
        const int64_t signed_size = archive_entry_size(entry);
        if (signed_size < 0) {
            error = "ZIP file entry has a negative uncompressed size: " + quote(info.path.text);
            return false;
        }
        info.size = (uint64_t)signed_size;
        if (info.size != central.uncompressed_size) {
            error = "ZIP central directory uncompressed size does not match libarchive decoding: " +
                    quote(info.path.text);
            return false;
        }
    }

    const bool unix_like_creator = central.creator_system == 3 || central.creator_system == 16 || central.creator_system == 19;
    const mode_t central_mode = (mode_t)(central.external_attributes >> 16);
    const mode_t central_permissions = unix_like_creator ? (central_mode & 0777) : 0;
    info.permissions = sanitized_permissions(central_permissions, info.directory);
    if (!unix_like_creator && central_mode == 0 && (central.external_attributes & 0x1) != 0) info.permissions &= ~0222;

    info.has_mtime = false;
    if (archive_entry_mtime_is_set(entry) != 0) {
        const time_t seconds = archive_entry_mtime(entry);
        const long nanoseconds = archive_entry_mtime_nsec(entry);
        if (seconds >= 0 && nanoseconds >= 0 && nanoseconds <= 999999999L) {
            info.has_mtime = true;
            info.mtime.tv_sec = seconds;
            info.mtime.tv_nsec = nanoseconds;
        }
    }
    return true;
}

inline bool add_checked(uint64_t &total, uint64_t amount) {
    if (amount > std::numeric_limits<uint64_t>::max() - total) return false;
    total += amount;
    return true;
}

inline bool ratio_exceeded(uint64_t uncompressed, uint64_t archive_file_bytes, uint64_t max_ratio) {
    if (max_ratio == 0 || uncompressed == 0) return false;
    if (archive_file_bytes == 0) return true;
    if (archive_file_bytes > std::numeric_limits<uint64_t>::max() / max_ratio) return false;
    return uncompressed > archive_file_bytes * max_ratio;
}

struct ScanPlan {
    bool strip_single_root = false;
    std::string single_root;
    uint64_t entries = 0;
    uint64_t files = 0;
    uint64_t directories = 0;
    uint64_t declared_file_bytes = 0;
};

inline bool scan_zip(int fd, const ExtractOptions &options, uint64_t compressed_member_bytes,
                     const CentralDirectoryScan &central, ScanPlan &plan, std::string &error) {
    ArchiveReader reader;
    if (!reader.open(fd, error)) return false;

    bool have_root = false;
    bool multiple_roots = false;
    bool root_is_file = false;
    std::string first_root;
    size_t local_order_position = 0;

    struct archive_entry *entry = nullptr;
    while (true) {
        bool header_eof = false;
        bool pathname_warning = false;
        if (!read_next_header(reader, entry, header_eof, error, "cannot read ZIP entry header", &pathname_warning)) return false;
        if (header_eof) break;
        if (options.max_entries != 0 && plan.entries >= options.max_entries) {
            error = "ZIP entry count exceeds configured safety limit";
            return false;
        }

        if (local_order_position >= central.local_order.size()) {
            error = "libarchive decoded more ZIP entries than the central directory contains";
            return false;
        }
        const CentralRecord &record = central.records[central.local_order[local_order_position++]];
        EntryInfo info;
        if (!inspect_entry(entry, record, info, error, pathname_warning)) return false;
        ++plan.entries;
        if (info.directory) {
            ++plan.directories;
        } else {
            ++plan.files;
            if (options.max_file_bytes != 0 && info.size > options.max_file_bytes) {
                error = "ZIP entry exceeds configured single-file byte limit: " + quote(info.path.text);
                return false;
            }
            if (info.symlink && info.size > kMaxSymlinkTargetBytes) {
                error = "ZIP symlink target exceeds the safety length limit: " + quote(info.path.text);
                return false;
            }
            if (!add_checked(plan.declared_file_bytes, info.size)) {
                error = "ZIP declared uncompressed size overflows accounting";
                return false;
            }
            if (options.max_total_bytes != 0 && plan.declared_file_bytes > options.max_total_bytes) {
                error = "ZIP declared uncompressed size exceeds configured total byte limit";
                return false;
            }
            if (ratio_exceeded(plan.declared_file_bytes, compressed_member_bytes, options.max_compression_ratio)) {
                error = "ZIP archive-wide expansion ratio exceeds configured safety limit";
                return false;
            }
        }

        const std::string &root = info.path.components.front();
        if (!have_root) {
            have_root = true;
            first_root = root;
        } else if (root != first_root) {
            multiple_roots = true;
        }
        if (info.path.components.size() == 1 && !info.directory) root_is_file = true;

        if (archive_read_data_skip(reader.get()) != kArchiveOk) {
            error = archive_error(reader.get(), "cannot skip ZIP entry data during scan");
            return false;
        }
    }
    if (local_order_position != central.local_order.size()) {
        error = "libarchive decoded fewer ZIP entries than the central directory contains";
        return false;
    }
    if (archive_read_has_encrypted_entries(reader.get()) > 0) {
        error = "encrypted ZIP entries are not supported";
        return false;
    }
    if (have_root && !multiple_roots && !root_is_file) {
        plan.strip_single_root = true;
        plan.single_root = first_root;
    }
    return true;
}

inline bool ascii_iequals_zip_suffix(const std::string &name) {
    if (name.size() < 4) return false;
    const size_t offset = name.size() - 4;
    return (name[offset] == '.') &&
           (name[offset + 1] == 'z' || name[offset + 1] == 'Z') &&
           (name[offset + 2] == 'i' || name[offset + 2] == 'I') &&
           (name[offset + 3] == 'p' || name[offset + 3] == 'P');
}

inline fs::path normalized_absolute(const std::string &input, std::string &error) {
    if (input.empty()) {
        error = "path is empty";
        return {};
    }
    if (input.find('\0') != std::string::npos) {
        error = "path contains an embedded NUL byte";
        return {};
    }
    std::error_code ec;
    fs::path absolute = fs::absolute(fs::path(input), ec);
    if (ec) {
        error = "cannot make path absolute: " + ec.message();
        return {};
    }
    absolute = absolute.lexically_normal();
    while (absolute.filename().empty() && absolute != absolute.root_path() && absolute.has_parent_path()) {
        absolute = absolute.parent_path();
    }
    return absolute;
}

inline bool valid_output_leaf(const std::string &leaf) {
    return !leaf.empty() && leaf.size() <= kMaxLeafBytes && leaf != "." && leaf != ".." &&
           leaf.find('\0') == std::string::npos && leaf.find('/') == std::string::npos;
}

inline bool same_or_ancestor(const fs::path &possible_ancestor, const fs::path &child) {
    auto a = possible_ancestor.begin();
    auto c = child.begin();
    for (; a != possible_ancestor.end(); ++a, ++c) {
        if (c == child.end() || *a != *c) return false;
    }
    return true;
}

inline fs::path comparison_path(const fs::path &path) {
    std::error_code ec;
    fs::path canonical = fs::weakly_canonical(path, ec);
    if (ec) return path.lexically_normal();
    return canonical;
}

struct OutputPlan {
    fs::path zip_absolute;
    fs::path parent;
    std::string desired_leaf;
};

inline bool plan_output(const fs::path &zip_absolute, const ScanPlan &scan,
                        const ExtractOptions &options, OutputPlan &plan, std::string &error) {
    plan.zip_absolute = zip_absolute;
    fs::path desired;
    if (!options.output_root.empty()) {
        desired = normalized_absolute(options.output_root, error);
        if (!error.empty()) return false;
    } else {
        std::string leaf;
        if (scan.strip_single_root) {
            leaf = scan.single_root;
        } else {
            leaf = zip_absolute.filename().string();
            if (ascii_iequals_zip_suffix(leaf)) leaf.resize(leaf.size() - 4);
        }
        if (!valid_output_leaf(leaf)) {
            error = "cannot derive a safe output directory name from ZIP filename " + quote(leaf);
            return false;
        }
        desired = zip_absolute.parent_path() / leaf;
    }

    desired = desired.lexically_normal();
    while (desired.filename().empty() && desired != desired.root_path() && desired.has_parent_path()) {
        desired = desired.parent_path();
    }
    const std::string leaf = desired.filename().string();
    if (!valid_output_leaf(leaf)) {
        error = "explicit ZIP output root must name a new non-root leaf: " + quote(desired.string());
        return false;
    }
    plan.parent = desired.parent_path();
    plan.desired_leaf = leaf;

    if (options.collision_policy == CollisionPolicy::overwrite) {
        const fs::path zip_compare = comparison_path(zip_absolute);
        const fs::path output_compare = comparison_path(desired);
        if (same_or_ancestor(output_compare, zip_compare)) {
            error = "refusing overwrite because the output root is the ZIP file or one of its ancestors";
            return false;
        }
    }
    return true;
}

inline bool leaf_exists(int parentfd, const std::string &leaf, bool &exists, std::string &error) {
    struct stat st {};
    if (::fstatat(parentfd, leaf.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
        exists = true;
        return true;
    }
    if (errno == ENOENT) {
        exists = false;
        return true;
    }
    error = errno_text("cannot inspect output destination " + quote(leaf), errno);
    return false;
}

inline bool multiply_checked(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool free_space_preflight(int parentfd, const ScanPlan &plan, const CentralDirectoryScan &central,
                                 const ExtractOptions &options, std::string &error) {
    if (!options.free_space_preflight) return true;
    struct statvfs volume {};
    if (::fstatvfs(parentfd, &volume) != 0) {
        error = errno_text("cannot inspect free space on ZIP output volume", errno);
        return false;
    }
    const uint64_t block_bytes = volume.f_frsize != 0 ? (uint64_t)volume.f_frsize : (uint64_t)volume.f_bsize;
    if (block_bytes == 0) {
        error = "ZIP output volume reports an invalid filesystem block size";
        return false;
    }

    uint64_t available = std::numeric_limits<uint64_t>::max();
    if ((uint64_t)volume.f_bavail <= std::numeric_limits<uint64_t>::max() / block_bytes) {
        available = (uint64_t)volume.f_bavail * block_bytes;
    }

    // Start with data bytes rounded up to destination filesystem blocks for each
    // file, then add a conservative metadata allowance.  Empty files consume no
    // data blocks on common copy-on-write filesystems; metadata slack accounts
    // for them and for implicit directories.  Explicit directories and the root
    // are charged one block each.
    uint64_t required = 0;
    uint64_t amount = 0;
    for (const CentralRecord &record : central.records) {
        if (record.directory) {
            if (!add_checked(required, block_bytes)) {
                error = "ZIP free-space preflight requirement overflows accounting";
                return false;
            }
            continue;
        }
        if (record.uncompressed_size == 0) continue;
        const uint64_t blocks = (record.uncompressed_size - 1) / block_bytes + 1;
        if (!multiply_checked(blocks, block_bytes, amount) || !add_checked(required, amount)) {
            error = "ZIP free-space preflight requirement overflows accounting";
            return false;
        }
    }
    if (!add_checked(required, kFreeSpaceBaseSlackBytes) ||
        !multiply_checked(plan.entries, kFreeSpacePerEntrySlackBytes, amount) ||
        !add_checked(required, amount) || !add_checked(required, block_bytes)) {
        error = "ZIP free-space preflight requirement overflows accounting";
        return false;
    }
    if (required > available) {
        error = "insufficient free space on ZIP output volume: need at least " + std::to_string(required) +
                " bytes (declared output plus slack), have " + std::to_string(available) + " bytes";
        return false;
    }
    return true;
}

inline bool staging_random_bytes(uint8_t *out, size_t size) {
    size_t done = 0;
#if defined(__linux__)
    while (done < size) {
        const ssize_t count = ::getrandom(out + done, size - done, 0);
        if (count > 0) {
            done += (size_t)count;
            continue;
        }
        if (count < 0 && errno == EINTR) continue;
        break;
    }
    if (done == size) return true;
#endif
    UniqueFd random_fd(::open("/dev/urandom", O_RDONLY | O_CLOEXEC));
    if (!random_fd) return false;
    while (done < size) {
        const ssize_t count = ::read(random_fd.get(), out + done, size - done);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        done += (size_t)count;
    }
    return true;
}

inline bool create_staging(int parentfd, StagingDir &staging, std::string &error) {
    struct stat parent_st {};
    if (::fstat(parentfd, &parent_st) != 0) {
        error = errno_text("cannot inspect ZIP output parent directory", errno);
        return false;
    }
    // In a non-sticky shared parent another local user can move the staging
    // leaf even though the directory itself is private.
    if ((parent_st.st_mode & (S_IWGRP | S_IWOTH)) != 0 && (parent_st.st_mode & S_ISVTX) == 0) {
        error = "ZIP output parent is writable by a group or others without the sticky bit";
        return false;
    }
#if defined(__APPLE__)
    char pattern[] = ".pipr-unzip-XXXXXX";
    if (!::mkdtempat_np(parentfd, pattern)) {
        error = errno_text("cannot create ZIP staging directory", errno);
        return false;
    }
    staging.parent_fd = parentfd;
    staging.leaf = pattern;
    staging.active = true;
    return true;
#else
    static constexpr char hex[] = "0123456789abcdef";
    for (unsigned attempt = 0; attempt < 100; ++attempt) {
        std::array<uint8_t, 16> random{};
        if (!staging_random_bytes(random.data(), random.size())) {
            error = "cannot generate a random ZIP staging directory name";
            return false;
        }
        std::string candidate = ".pipr-unzip-";
        for (uint8_t byte : random) {
            candidate.push_back(hex[byte >> 4]);
            candidate.push_back(hex[byte & 15]);
        }
        if (::mkdirat(parentfd, candidate.c_str(), 0700) == 0) {
            staging.parent_fd = parentfd;
            staging.leaf = candidate;
            staging.active = true;
            return true;
        }
        if (errno != EEXIST) {
            error = errno_text("cannot create ZIP staging directory", errno);
            return false;
        }
    }
    error = "cannot create an unused ZIP staging directory name";
    return false;
#endif
}

struct QuarantinePropagation {
    bool present = false;
    std::vector<uint8_t> bytes;
    std::string warning;
    bool apply_warning_reported = false;
};

inline QuarantinePropagation read_quarantine_xattr(int fd, bool enabled) {
    QuarantinePropagation state;
#if defined(__APPLE__)
    if (!enabled) return state;
    static constexpr char kName[] = "com.apple.quarantine";
    errno = 0;
    const ssize_t size = ::fgetxattr(fd, kName, nullptr, 0, 0, 0);
    if (size < 0) {
        const int read_error = errno;
        if (read_error != ENOATTR && read_error != ENOTSUP) {
            state.warning = errno_text("cannot read input ZIP quarantine xattr; it will not be propagated", read_error);
        }
        return state;
    }
    if ((uint64_t)size > (uint64_t)kQuarantineXattrMaxBytes) {
        state.warning = "input ZIP quarantine xattr exceeds " + std::to_string(kQuarantineXattrMaxBytes) +
                        " bytes and will not be propagated";
        return state;
    }
    state.bytes.resize((size_t)size);
    uint8_t empty_storage = 0;
    void *value_buffer = state.bytes.empty() ? (void *)&empty_storage : (void *)state.bytes.data();
    errno = 0;
    const ssize_t copied = ::fgetxattr(fd, kName, value_buffer, state.bytes.size(), 0, 0);
    if (copied < 0) {
        state.bytes.clear();
        state.warning = errno_text("cannot read input ZIP quarantine xattr; it will not be propagated", errno);
        return state;
    }
    state.bytes.resize((size_t)copied);
    state.present = true;
#else
    (void)fd;
    (void)enabled;
#endif
    return state;
}

inline void apply_quarantine_xattr(int fd, QuarantinePropagation &state, std::string &warning) {
#if defined(__APPLE__)
    if (!state.present) return;
    static constexpr char kName[] = "com.apple.quarantine";
    const uint8_t empty_storage = 0;
    const void *value_buffer = state.bytes.empty() ? (const void *)&empty_storage : (const void *)state.bytes.data();
    if (::fsetxattr(fd, kName, value_buffer, state.bytes.size(), 0, 0) != 0 &&
        !state.apply_warning_reported) {
        state.apply_warning_reported = true;
        append_warning(warning, errno_text("could not propagate the input ZIP quarantine xattr to every extracted object", errno));
    }
#else
    (void)fd;
    (void)state;
    (void)warning;
#endif
}

inline bool open_or_create_directories(int rootfd, const std::vector<std::string> &components,
                                       UniqueFd &out, std::string &error,
                                       QuarantinePropagation *quarantine = nullptr,
                                       std::string *warning = nullptr) {
    out = duplicate_fd(rootfd);
    if (!out) {
        error = errno_text("cannot duplicate extraction root descriptor", errno);
        return false;
    }
    std::string walked;
    for (const std::string &component : components) {
        if (!walked.empty()) walked.push_back('/');
        walked += component;
        int next = ::openat(out.get(), component.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next < 0 && errno == ENOENT) {
            if (::mkdirat(out.get(), component.c_str(), 0755) != 0 && errno != EEXIST) {
                error = errno_text("cannot create extraction directory " + quote(walked), errno);
                return false;
            }
            next = ::openat(out.get(), component.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (next >= 0 && quarantine != nullptr && warning != nullptr) {
                apply_quarantine_xattr(next, *quarantine, *warning);
            }
        }
        if (next < 0) {
            error = errno_text("cannot open safe extraction directory component " + quote(walked), errno);
            return false;
        }
        out.reset(next);
    }
    return true;
}

inline bool open_existing_directories(int rootfd, const std::vector<std::string> &components,
                                      UniqueFd &out, std::string &error) {
    out = duplicate_fd(rootfd);
    if (!out) {
        error = errno_text("cannot duplicate extraction root descriptor", errno);
        return false;
    }
    std::string walked;
    for (const std::string &component : components) {
        if (!walked.empty()) walked.push_back('/');
        walked += component;
        const int next = ::openat(out.get(), component.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next < 0) {
            error = errno_text("cannot open extracted directory " + quote(walked), errno);
            return false;
        }
        out.reset(next);
    }
    return true;
}

inline bool output_components_for_record(const CentralRecord &record, const ScanPlan &plan,
                                         std::vector<std::string> &components, std::string &error) {
    components = record.path.components;
    if (plan.strip_single_root) {
        if (components.empty() || components.front() != plan.single_root) {
            error = "ZIP archive changed its top-level structure between scan and extraction";
            return false;
        }
        components.erase(components.begin());
    }
    return true;
}

// Create every output directory and an empty object for every regular file before
// decompression starts.  Besides making later writes straightforward, this is a
// real filesystem collision oracle on macOS: case-insensitive and Unicode
// normalization-insensitive volumes reject a second colliding file leaf even
// when the exact UTF-8 bytes differ.  Logical byte-exact duplicates and
// file/directory prefix conflicts have already been rejected independently, so
// EEXIST here means a destination-filesystem spelling collision (or a filesystem
// error sufficiently unusual that refusing is the safe answer).
inline bool materialize_entry_tree(const CentralDirectoryScan &central, const ScanPlan &plan,
                                   int rootfd, QuarantinePropagation &quarantine,
                                   std::string &warning, std::string &error) {
    for (const CentralRecord &record : central.records) {
        std::vector<std::string> components;
        if (!output_components_for_record(record, plan, components, error)) return false;
        if (components.empty()) continue;
        if (record.directory) {
            UniqueFd directory;
            if (!open_or_create_directories(rootfd, components, directory, error, &quarantine, &warning)) return false;
            continue;
        }

        std::vector<std::string> parent_components(components.begin(), components.end() - 1);
        UniqueFd parent;
        if (!open_or_create_directories(rootfd, parent_components, parent, error, &quarantine, &warning)) return false;
        const std::string &leaf = components.back();
        UniqueFd output(::openat(parent.get(), leaf.c_str(),
                                 O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
        if (!output) {
            const int open_error = errno;
            if (open_error == EEXIST || open_error == EISDIR || open_error == ENOTDIR) {
                error = "ZIP entry path collides with another entry on the output filesystem: " +
                        quote(record.path.text);
            } else {
                error = errno_text("cannot pre-create extracted file " + quote(record.path.text), open_error);
            }
            return false;
        }
        apply_quarantine_xattr(output.get(), quarantine, warning);
        const int output_fd = output.release();
        if (::close(output_fd) != 0) {
            error = errno_text("cannot finish pre-created extracted file " + quote(record.path.text), errno);
            return false;
        }
    }
    return true;
}

inline bool write_all(int fd, const uint8_t *data, size_t size, const std::string &path,
                      std::string &error) {
    size_t remaining = size;
    while (remaining != 0) {
        const ssize_t written = ::write(fd, data, remaining);
        if (written < 0) {
            if (errno == EINTR) continue;
            error = errno_text("cannot write extracted file " + quote(path), errno);
            return false;
        }
        if (written == 0) {
            error = "zero-length write while extracting file " + quote(path);
            return false;
        }
        data += written;
        remaining -= (size_t)written;
    }
    return true;
}

struct DirectoryMetadata {
    std::string path;
    mode_t permissions = 0755;
    bool has_mtime = false;
    timespec mtime {};
    uint64_t sequence = 0;
    uint32_t depth = 0;
};

struct RootMetadata {
    mode_t permissions = 0755;
    bool has_mtime = false;
    timespec mtime {};
};

struct ExtractStats {
    uint64_t entries = 0;
    uint64_t files = 0;
    uint64_t directories = 0;
    uint64_t uncompressed_bytes = 0;
    uint64_t metadata_bytes = 0;
    uint64_t metadata_sequence = 0;
    std::vector<DirectoryMetadata> directory_metadata;
    RootMetadata root_metadata;
};

inline void note_extract_progress(const ExtractOptions &options, uint64_t completed, uint64_t total) {
    if (options.progress) options.progress(completed, total);
}

inline bool write_file_entry(struct archive *archive, int fd, const EntryInfo &info,
                             const ExtractOptions &options, uint64_t archive_file_bytes,
                             uint64_t progress_total, ExtractStats &stats, std::string &error) {
    std::array<uint8_t, kCopyBufferBytes> buffer {};
    uint64_t entry_bytes = 0;
    while (true) {
        const ssize_t count = archive_read_data(archive, buffer.data(), buffer.size());
        if (count < 0) {
            error = archive_error(archive, "cannot decompress ZIP entry data");
            return false;
        }
        if (count == 0) break;
        const uint64_t amount = (uint64_t)count;
        if (amount > std::numeric_limits<uint64_t>::max() - entry_bytes) {
            error = "ZIP entry byte accounting overflow: " + quote(info.path.text);
            return false;
        }
        entry_bytes += amount;
        if (options.max_file_bytes != 0 && entry_bytes > options.max_file_bytes) {
            error = "ZIP entry exceeds configured single-file byte limit while extracting: " + quote(info.path.text);
            return false;
        }
        if (!add_checked(stats.uncompressed_bytes, amount)) {
            error = "ZIP total uncompressed byte accounting overflow";
            return false;
        }
        if (options.max_total_bytes != 0 && stats.uncompressed_bytes > options.max_total_bytes) {
            error = "ZIP output exceeds configured total uncompressed byte limit";
            return false;
        }
        if (ratio_exceeded(stats.uncompressed_bytes, archive_file_bytes, options.max_compression_ratio)) {
            error = "ZIP archive-wide expansion ratio exceeds configured safety limit while extracting";
            return false;
        }
        if (!write_all(fd, buffer.data(), (size_t)count, info.path.text, error)) return false;
        note_extract_progress(options, stats.uncompressed_bytes, progress_total);
    }
    if (info.size_set && entry_bytes != info.size) {
        error = "ZIP entry uncompressed size does not match central directory: " + quote(info.path.text);
        return false;
    }
    if (::fchmod(fd, info.permissions) != 0) {
        error = errno_text("cannot restore safe permissions on extracted file " + quote(info.path.text), errno);
        return false;
    }
    if (info.has_mtime) {
        const timespec times[2] = {info.mtime, info.mtime};
        if (::futimens(fd, times) != 0) {
            error = errno_text("cannot restore modification time on extracted file " + quote(info.path.text), errno);
            return false;
        }
    }
    return true;
}

inline bool extract_entries(int fd, const ScanPlan &plan, const ExtractOptions &options,
                            uint64_t archive_file_bytes, const CentralDirectoryScan &central,
                            int rootfd, ExtractStats &stats, std::string &error) {
    ArchiveReader reader;
    if (!reader.open(fd, error)) return false;

    size_t local_order_position = 0;
    struct archive_entry *entry = nullptr;
    while (true) {
        bool header_eof = false;
        bool pathname_warning = false;
        if (!read_next_header(reader, entry, header_eof, error, "cannot read ZIP entry header during extraction", &pathname_warning)) return false;
        if (header_eof) break;
        if (options.max_entries != 0 && stats.entries >= options.max_entries) {
            error = "ZIP entry count exceeds configured safety limit during extraction";
            return false;
        }

        if (local_order_position >= central.local_order.size()) {
            error = "libarchive decoded more ZIP entries than the central directory contains during extraction";
            return false;
        }
        const CentralRecord &record = central.records[central.local_order[local_order_position++]];
        EntryInfo info;
        if (!inspect_entry(entry, record, info, error, pathname_warning)) return false;
        ++stats.entries;
        std::vector<std::string> components;
        if (!output_components_for_record(record, plan, components, error)) return false;

        if (components.empty()) {
            if (!info.directory) {
                error = "ZIP archive changed a root directory entry into a file: " + quote(info.path.text);
                return false;
            }
            stats.root_metadata.permissions = info.permissions;
            stats.root_metadata.has_mtime = info.has_mtime;
            stats.root_metadata.mtime = info.mtime;
            ++stats.directories;
        } else if (info.directory) {
            UniqueFd directory;
            if (!open_or_create_directories(rootfd, components, directory, error)) return false;
            const uint64_t metadata_cost = (uint64_t)join_components(components).size() + 1;
            if (!add_checked(stats.metadata_bytes, metadata_cost) ||
                (options.max_directory_metadata_bytes != 0 &&
                 stats.metadata_bytes > options.max_directory_metadata_bytes)) {
                error = "ZIP directory metadata exceeds configured memory safety limit";
                return false;
            }
            DirectoryMetadata metadata;
            metadata.path = join_components(components);
            metadata.permissions = info.permissions;
            metadata.has_mtime = info.has_mtime;
            metadata.mtime = info.mtime;
            metadata.sequence = stats.metadata_sequence++;
            metadata.depth = (uint32_t)components.size();
            stats.directory_metadata.push_back(std::move(metadata));
            ++stats.directories;
        } else {
            std::vector<std::string> parent_components(components.begin(), components.end() - 1);
            UniqueFd parent;
            if (!open_or_create_directories(rootfd, parent_components, parent, error)) return false;
            const std::string &leaf = components.back();
            if (info.symlink) {
                const std::string &target = info.symlink_target;
                if (!valid_contained_symlink_target(target, components, error)) return false;
                if (!validate_symlink_payload(fd, record, target, error)) return false;
                if (!add_checked(stats.uncompressed_bytes, (uint64_t)target.size())) {
                    error = "ZIP total uncompressed byte accounting overflow";
                    return false;
                }
                if (options.max_total_bytes != 0 && stats.uncompressed_bytes > options.max_total_bytes) {
                    error = "ZIP output exceeds configured total uncompressed byte limit";
                    return false;
                }
                if (ratio_exceeded(stats.uncompressed_bytes, archive_file_bytes, options.max_compression_ratio)) {
                    error = "ZIP archive-wide expansion ratio exceeds configured safety limit while extracting";
                    return false;
                }
                note_extract_progress(options, stats.uncompressed_bytes, plan.declared_file_bytes);
                if (::unlinkat(parent.get(), leaf.c_str(), 0) != 0) {
                    error = errno_text("cannot replace pre-created symlink placeholder " + quote(info.path.text), errno);
                    return false;
                }
                if (::symlinkat(target.c_str(), parent.get(), leaf.c_str()) != 0) {
                    error = errno_text("cannot create extracted symlink " + quote(info.path.text), errno);
                    return false;
                }
                struct stat link_stat {};
                if (::fstatat(parent.get(), leaf.c_str(), &link_stat, AT_SYMLINK_NOFOLLOW) != 0 ||
                    !S_ISLNK(link_stat.st_mode)) {
                    error = "extracted symlink changed unexpectedly after creation: " + quote(info.path.text);
                    return false;
                }
                std::array<char, kMaxSymlinkTargetBytes + 1> verify_buffer{};
                const ssize_t verify_size = ::readlinkat(parent.get(), leaf.c_str(), verify_buffer.data(),
                                                         verify_buffer.size() - 1);
                if (verify_size < 0 || target.compare(0, std::string::npos, verify_buffer.data(), (size_t)verify_size) != 0) {
                    error = "extracted symlink target verification failed: " + quote(info.path.text);
                    return false;
                }
            } else {
                UniqueFd output(::openat(parent.get(), leaf.c_str(),
                                         O_WRONLY | O_TRUNC | O_NOFOLLOW | O_CLOEXEC));
                if (!output) {
                    error = errno_text("cannot open pre-created extracted file " + quote(info.path.text), errno);
                    return false;
                }
                struct stat output_stat {};
                if (::fstat(output.get(), &output_stat) != 0) {
                    error = errno_text("cannot inspect pre-created extracted file " + quote(info.path.text), errno);
                    return false;
                }
                if (!S_ISREG(output_stat.st_mode) || output_stat.st_size != 0 || output_stat.st_nlink != 1) {
                    error = "pre-created extracted file changed unexpectedly before writing: " + quote(info.path.text);
                    return false;
                }
                if (!write_file_entry(reader.get(), output.get(), info, options, archive_file_bytes,
                                      plan.declared_file_bytes, stats, error)) {
                    return false;
                }
                const int output_fd = output.release();
                if (::close(output_fd) != 0) {
                    error = errno_text("cannot finish extracted file " + quote(info.path.text), errno);
                    return false;
                }
            }
            ++stats.files;
        }

        if (archive_read_data_skip(reader.get()) != kArchiveOk) {
            error = archive_error(reader.get(), "cannot finish ZIP entry data");
            return false;
        }
    }
    if (local_order_position != central.local_order.size()) {
        error = "libarchive decoded fewer ZIP entries than the central directory contains during extraction";
        return false;
    }
    if (archive_read_has_encrypted_entries(reader.get()) > 0) {
        error = "encrypted ZIP entries are not supported";
        return false;
    }
    if (stats.entries != plan.entries || stats.files != plan.files || stats.directories != plan.directories ||
        stats.uncompressed_bytes != plan.declared_file_bytes) {
        error = "ZIP archive changed between scan and extraction";
        return false;
    }
    return true;
}

inline bool apply_directory_metadata(int rootfd, ExtractStats &stats, std::string &error) {
    std::stable_sort(stats.directory_metadata.begin(), stats.directory_metadata.end(),
                     [](const DirectoryMetadata &a, const DirectoryMetadata &b) {
                         if (a.depth != b.depth) return a.depth > b.depth;
                         return a.sequence < b.sequence;
                     });
    for (const DirectoryMetadata &metadata : stats.directory_metadata) {
        const std::vector<std::string> components = split_components(metadata.path);
        UniqueFd directory;
        if (!open_existing_directories(rootfd, components, directory, error)) return false;
        if (::fchmod(directory.get(), metadata.permissions) != 0) {
            error = errno_text("cannot restore safe permissions on extracted directory " + quote(metadata.path), errno);
            return false;
        }
        if (metadata.has_mtime) {
            const timespec times[2] = {metadata.mtime, metadata.mtime};
            if (::futimens(directory.get(), times) != 0) {
                error = errno_text("cannot restore modification time on extracted directory " + quote(metadata.path), errno);
                return false;
            }
        }
    }

    if (::fchmod(rootfd, stats.root_metadata.permissions) != 0) {
        error = errno_text("cannot restore safe permissions on ZIP output root", errno);
        return false;
    }
    if (stats.root_metadata.has_mtime) {
        const timespec times[2] = {stats.root_metadata.mtime, stats.root_metadata.mtime};
        if (::futimens(rootfd, times) != 0) {
            error = errno_text("cannot restore modification time on ZIP output root", errno);
            return false;
        }
    }
    return true;
}

inline std::string unique_candidate(const std::string &base, unsigned index) {
    if (index == 0) return base;
    const std::string suffix = " " + std::to_string(index + 1);
    if (base.size() + suffix.size() <= kMaxLeafBytes) return base + suffix;
    if (suffix.size() >= kMaxLeafBytes) return {};
    size_t keep = kMaxLeafBytes - suffix.size();
    // Avoid splitting a UTF-8 continuation sequence when automatic names are long.
    // Explicit output names are byte strings on macOS, so this is only a tidy-up
    // for valid UTF-8 input; invalid bytes are still copied unchanged.
    while (keep > 0 && keep < base.size() && (((unsigned char)base[keep]) & 0xc0) == 0x80) --keep;
    return base.substr(0, keep) + suffix;
}

inline int atomic_rename_exclusive(int parentfd, const char *from, const char *to) {
#if defined(__APPLE__)
    return ::renameatx_np(parentfd, from, parentfd, to, RENAME_EXCL);
#elif defined(__linux__) && defined(SYS_renameat2)
    return (int)::syscall(SYS_renameat2, parentfd, from, parentfd, to, RENAME_NOREPLACE);
#else
    errno = ENOSYS;
    return -1;
#endif
}

inline int atomic_rename_exchange(int parentfd, const char *from, const char *to) {
#if defined(__APPLE__)
    return ::renameatx_np(parentfd, from, parentfd, to, RENAME_SWAP);
#elif defined(__linux__) && defined(SYS_renameat2)
    return (int)::syscall(SYS_renameat2, parentfd, from, parentfd, to, RENAME_EXCHANGE);
#else
    errno = ENOSYS;
    return -1;
#endif
}

inline bool publish_output(int parentfd, StagingDir &staging, const OutputPlan &plan,
                           CollisionPolicy collision_policy, std::string &actual_leaf,
                           bool &adjusted, std::string &warning, std::string &error) {
#if !defined(__APPLE__) && !defined(__linux__)
    (void)parentfd;
    (void)staging;
    (void)plan;
    (void)collision_policy;
    (void)actual_leaf;
    (void)adjusted;
    (void)warning;
    error = "pipr_zip atomic output installation requires macOS renameatx_np or Linux renameat2";
    return false;
#else
    for (unsigned attempt = 0; attempt < kMaxUniqueAttempts; ++attempt) {
        const std::string candidate = unique_candidate(plan.desired_leaf, attempt);
        if (candidate.empty()) {
            error = "cannot construct a filesystem-safe unique output name";
            return false;
        }
        if (atomic_rename_exclusive(parentfd, staging.leaf.c_str(), candidate.c_str()) == 0) {
            actual_leaf = candidate;
            adjusted = candidate != plan.desired_leaf;
            staging.release();
            return true;
        }
        int rename_error = errno;
        if (rename_error != EEXIST) {
            error = errno_text("cannot install ZIP output " + quote(candidate), rename_error);
            return false;
        }
        if (collision_policy == CollisionPolicy::fail) {
            error = "ZIP output destination already exists: " + quote(candidate);
            return false;
        }
        if (collision_policy == CollisionPolicy::make_unique) continue;

        // overwrite: exchange the fully written staging tree with the old leaf in
        // one atomic rename operation, then securely delete the old object which is
        // now at the random staging name.  A race that removes the destination is
        // harmless; retrying will take the atomic no-replace path above.
        if (atomic_rename_exchange(parentfd, staging.leaf.c_str(), candidate.c_str()) == 0) {
            actual_leaf = candidate;
            adjusted = candidate != plan.desired_leaf;
            std::string cleanup_error;
            if (!remove_tree_at(parentfd, staging.leaf, cleanup_error)) {
                warning = "new output was installed, but part of the replaced output could not be removed from " +
                          quote(staging.leaf) + ": " + cleanup_error;
                // Leave the guard active so destruction retries cleanup.  It now
                // refers to the replaced object, not to the newly installed output.
            } else {
                staging.release();
            }
            return true;
        }
        rename_error = errno;
        if (rename_error == ENOENT) continue;
        error = errno_text("cannot atomically replace ZIP output " + quote(candidate), rename_error);
        return false;
    }
    error = "could not find an unused ZIP output name after " + std::to_string(kMaxUniqueAttempts) + " attempts";
    return false;
#endif
}

inline uint16_t load_u16le(const uint8_t *p) noexcept {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

inline uint32_t load_u32le(const uint8_t *p) noexcept {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline uint64_t load_u64le(const uint8_t *p) noexcept {
    return (uint64_t)load_u32le(p) | ((uint64_t)load_u32le(p + 4) << 32);
}

inline bool read_exact_at(int fd, uint8_t *out, size_t size, uint64_t offset) {
    size_t done = 0;
    while (done < size) {
        if (offset + done > (uint64_t)std::numeric_limits<off_t>::max()) return false;
        const ssize_t count = ::pread(fd, out + done, size - done, (off_t)(offset + done));
        if (count < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (count == 0) return false;
        done += (size_t)count;
    }
    return true;
}

inline bool decode_zip_filename(const std::string &raw_name, bool utf8_flag,
                                bool unicode_name_present, const std::string &unicode_name,
                                std::string &decoded, ZipNameEncoding &encoding,
                                std::string &error) {
    if (utf8_flag) {
        if (!valid_utf8(raw_name)) {
            error = "ZIP UTF-8-flagged entry path is not valid UTF-8: " + quote(raw_name);
            return false;
        }
        decoded = raw_name;
        encoding = ZipNameEncoding::utf8_flag;
        return true;
    }
    if (unicode_name_present) {
        if (!valid_utf8(unicode_name)) {
            error = "ZIP Unicode path extra field is not valid UTF-8 for raw name " + quote(raw_name);
            return false;
        }
        decoded = unicode_name;
        encoding = ZipNameEncoding::unicode_extra;
        return true;
    }
    if (valid_utf8(raw_name)) {
        decoded = raw_name;
        encoding = ZipNameEncoding::utf8_heuristic;
        return true;
    }
    decoded = cp437_to_utf8(raw_name);
    encoding = ZipNameEncoding::cp437;
    return true;
}

inline bool infer_central_entry_type(uint8_t creator_system, uint32_t external_attributes,
                                     const std::string &decoded_name, bool &directory,
                                     bool &symlink, std::string &error) {
    directory = false;
    symlink = false;
    const bool unix_like_creator = creator_system == 3 || creator_system == 16 || creator_system == 19;
    if (unix_like_creator) {
        const mode_t unix_mode = (mode_t)(external_attributes >> 16);
        const mode_t unix_type = unix_mode & 0170000;
        if (unix_type != 0) {
            if (unix_type != kArchiveTypeRegular && unix_type != kArchiveTypeDirectory &&
                unix_type != kArchiveTypeSymlink) {
                error = "unsupported ZIP entry type in Unix external attributes: " + quote(decoded_name);
                return false;
            }
            directory = unix_type == kArchiveTypeDirectory;
            symlink = unix_type == kArchiveTypeSymlink;
        }
    }
    if (!directory && !symlink && creator_system == 0 && (external_attributes & 0x10) != 0) directory = true;
    // A trailing slash is authoritative even when creator attributes are wrong
    // or absent; libarchive applies the same ZIP interoperability rule.
    if (!symlink && !directory && !decoded_name.empty() && decoded_name.back() == '/') directory = true;
    return true;
}

inline bool components_prefix(const std::vector<std::string> &ancestor,
                              const std::vector<std::string> &descendant) {
    return ancestor.size() < descendant.size() &&
           std::equal(ancestor.begin(), ancestor.end(), descendant.begin());
}

inline bool preflight_path_collisions(const std::vector<CentralRecord> &records, std::string &error) {
    std::vector<size_t> order(records.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return std::lexicographical_compare(records[a].path.components.begin(), records[a].path.components.end(),
                                            records[b].path.components.begin(), records[b].path.components.end());
    });

    struct OpenAncestor {
        const CentralRecord *record = nullptr;
    };
    std::vector<OpenAncestor> ancestors;
    const CentralRecord *previous = nullptr;
    for (const size_t index : order) {
        const CentralRecord &current = records[index];
        if (previous != nullptr && previous->path.components == current.path.components) {
            error = "ZIP archive contains duplicate entry paths: " + quote(current.path.text);
            return false;
        }
        while (!ancestors.empty()) {
            const std::vector<std::string> &top = ancestors.back().record->path.components;
            if (components_prefix(top, current.path.components)) break;
            ancestors.pop_back();
        }
        if (!ancestors.empty() && !ancestors.back().record->directory) {
            error = "ZIP file entry " + quote(ancestors.back().record->path.text) +
                    " conflicts with nested entry " + quote(current.path.text);
            return false;
        }
        ancestors.push_back(OpenAncestor{&current});
        previous = &current;
    }
    return true;
}

// libarchive exposes pathnames as NUL-terminated strings and historically uses
// local-header names plus locale-dependent charset conversion in seekable ZIPs.
// Parse the central directory directly instead: it is the authoritative ZIP
// metadata, gives access to raw filename bytes/flags/extra fields, permits a
// deterministic decoding policy, and lets compression/encryption/type/path
// problems be rejected before any output object is created.  libarchive remains
// responsible for container iteration and data decompression; local headers are
// checked for exact agreement with central metadata to remove that ambiguity.
inline bool scan_central_directory(int fd, uint64_t file_size, const ExtractOptions &options,
                                   CentralDirectoryScan &scan, std::string &error) {
    if (file_size > (uint64_t)std::numeric_limits<off_t>::max()) {
        error = "ZIP input is too large for positioned reads";
        return false;
    }
    if (file_size < 22) {
        error = "not a ZIP archive: missing end-of-central-directory record";
        return false;
    }
    const size_t tail_size = (size_t)std::min<uint64_t>(file_size, 22 + 65535);
    std::vector<uint8_t> tail(tail_size);
    if (!read_exact_at(fd, tail.data(), tail_size, file_size - tail_size)) {
        error = "cannot read ZIP end-of-central-directory tail";
        return false;
    }

    size_t eocd_pos = size_t(-1);
    size_t pos = tail_size - 22;
    while (true) {
        if (tail[pos] == 'P' && tail[pos + 1] == 'K' && tail[pos + 2] == 5 && tail[pos + 3] == 6) {
            const uint16_t comment_size = load_u16le(tail.data() + pos + 20);
            if (pos + 22 + comment_size == tail_size) {
                eocd_pos = pos;
                break;
            }
        }
        if (pos == 0) break;
        --pos;
    }
    if (eocd_pos == size_t(-1)) {
        error = "not a ZIP archive: end-of-central-directory record not found";
        return false;
    }
    // libarchive's backward bidder does not validate the EOCD comment length and
    // therefore simply uses the last signature-shaped byte sequence.  If a later
    // sequence exists inside the comment of the structurally valid EOCD selected
    // above, libarchive could decode a different central directory than this raw
    // safety scan.  Treat that ambiguity as malformed input.
    for (size_t ambiguous = eocd_pos + 1; ambiguous + 22 <= tail_size; ++ambiguous) {
        if (tail[ambiguous] == 'P' && tail[ambiguous + 1] == 'K' &&
            tail[ambiguous + 2] == 5 && tail[ambiguous + 3] == 6) {
            error = "ambiguous ZIP end-of-central-directory signature in trailing comment";
            return false;
        }
    }

    const uint64_t absolute_eocd = file_size - tail_size + eocd_pos;
    const uint8_t *eocd = tail.data() + eocd_pos;
    if (load_u16le(eocd + 4) != 0 || load_u16le(eocd + 6) != 0 ||
        load_u16le(eocd + 8) != load_u16le(eocd + 10)) {
        error = "multi-disk or inconsistent-count ZIP archives are not supported";
        return false;
    }

    uint64_t entries = load_u16le(eocd + 10);
    uint64_t central_size = load_u32le(eocd + 12);
    uint64_t nominal_central_offset = load_u32le(eocd + 16);
    const bool needs_zip64 = load_u16le(eocd + 8) == 0xffff || load_u16le(eocd + 10) == 0xffff ||
                             central_size == 0xffffffffu || nominal_central_offset == 0xffffffffu;

    uint64_t central_end = absolute_eocd;
    bool have_zip64 = false;
    std::array<uint8_t, 20> locator {};
    if (absolute_eocd >= 20 && read_exact_at(fd, locator.data(), locator.size(), absolute_eocd - 20) &&
        locator[0] == 'P' && locator[1] == 'K' && locator[2] == 6 && locator[3] == 7) {
        have_zip64 = true;
    }
    if (needs_zip64 && !have_zip64) {
        error = "ZIP64 end-of-central-directory locator is missing";
        return false;
    }
    if (have_zip64) {
        if (load_u32le(locator.data() + 4) != 0 || load_u32le(locator.data() + 16) != 1) {
            error = "multi-disk ZIP64 archives are not supported";
            return false;
        }
        const uint64_t zip64_offset = load_u64le(locator.data() + 8);
        if (zip64_offset > file_size || file_size - zip64_offset < 56) {
            error = "ZIP64 end-of-central-directory record is outside the file";
            return false;
        }
        std::array<uint8_t, 56> zip64 {};
        if (!read_exact_at(fd, zip64.data(), zip64.size(), zip64_offset) ||
            !(zip64[0] == 'P' && zip64[1] == 'K' && zip64[2] == 6 && zip64[3] == 6)) {
            error = "ZIP64 end-of-central-directory record is malformed";
            return false;
        }
        if (load_u64le(zip64.data() + 4) < 44 ||
            load_u32le(zip64.data() + 16) != 0 || load_u32le(zip64.data() + 20) != 0 ||
            load_u64le(zip64.data() + 24) != load_u64le(zip64.data() + 32)) {
            error = "ZIP64 end-of-central-directory metadata is unsupported or malformed";
            return false;
        }
        entries = load_u64le(zip64.data() + 32);
        central_size = load_u64le(zip64.data() + 40);
        nominal_central_offset = load_u64le(zip64.data() + 48);
        central_end = zip64_offset;
    }
    if (options.max_entries != 0 && entries > options.max_entries) {
        error = "ZIP central directory entry count exceeds configured safety limit";
        return false;
    }
    if (central_size > central_end) {
        error = "ZIP central directory extends before the beginning of the file";
        return false;
    }
    const uint64_t central_start = central_end - central_size;
    if (have_zip64 && nominal_central_offset != central_start) {
        // The current libarchive ZIP64 reader starts at the nominal offset and
        // then scans forward, unlike its non-ZIP64 reader which uses the
        // contiguous end-relative location.  Correct ZIP64 files agree here;
        // ambiguous ones are rejected conservatively.
        error = "ZIP64 central directory offset is ambiguous or non-contiguous";
        return false;
    }
    if (entries != 0 && entries > central_size / 46) {
        error = "ZIP central directory is truncated or has an impossible entry count";
        return false;
    }
    if (central_start > (uint64_t)std::numeric_limits<int64_t>::max() ||
        nominal_central_offset > (uint64_t)std::numeric_limits<int64_t>::max()) {
        error = "ZIP central directory offset is outside the supported range";
        return false;
    }
    // Non-ZIP64 self-extracting archives commonly have all member offsets shifted
    // by the prepended stub.  Mirror libarchive's correction (actual contiguous
    // central start minus nominal central start) so local ordering and validation
    // match what libarchive will decode.  ZIP64 is required to agree exactly above.
    const int64_t prepended_correction = have_zip64 ? 0 :
        (int64_t)central_start - (int64_t)nominal_central_offset;

    std::array<uint8_t, 46> fixed {};
    std::array<uint8_t, 30> local_fixed {};
    std::vector<uint8_t> variable(65535);
    uint64_t entry_pos = central_start;
    for (uint64_t index = 0; index < entries; ++index) {
        const uint64_t consumed = entry_pos - central_start;
        if (consumed > central_size || central_size - consumed < fixed.size()) {
            error = "ZIP central directory entry header is truncated";
            return false;
        }
        if (!read_exact_at(fd, fixed.data(), fixed.size(), entry_pos) ||
            !(fixed[0] == 'P' && fixed[1] == 'K' && fixed[2] == 1 && fixed[3] == 2)) {
            error = "ZIP central directory entry has an invalid signature";
            return false;
        }

        CentralRecord record;
        record.creator_system = fixed[5];
        record.flags = load_u16le(fixed.data() + 8);
        record.compression_method = load_u16le(fixed.data() + 10);
        record.dos_time = load_u16le(fixed.data() + 12);
        record.dos_date = load_u16le(fixed.data() + 14);
        record.crc32 = load_u32le(fixed.data() + 16);
        const uint32_t compressed32 = load_u32le(fixed.data() + 20);
        const uint32_t uncompressed32 = load_u32le(fixed.data() + 24);
        const uint16_t name_size = load_u16le(fixed.data() + 28);
        const uint16_t extra_size = load_u16le(fixed.data() + 30);
        const uint16_t comment_size = load_u16le(fixed.data() + 32);
        const uint16_t disk_start16 = load_u16le(fixed.data() + 34);
        record.external_attributes = load_u32le(fixed.data() + 38);
        const uint32_t local_header32 = load_u32le(fixed.data() + 42);

        if ((record.flags & ((uint16_t)1 << 0)) != 0 ||
            (record.flags & ((uint16_t)1 << 6)) != 0 ||
            (record.flags & ((uint16_t)1 << 13)) != 0 || record.compression_method == 99) {
            error = "encrypted ZIP entries are not supported";
            return false;
        }
        if (record.compression_method != 0 && record.compression_method != 8) {
            error = "unsupported ZIP compression method " + std::to_string(record.compression_method) +
                    " (only stored and deflate are allowed)";
            return false;
        }

        const uint64_t record_size = 46ull + name_size + extra_size + comment_size;
        if (record_size > central_size - consumed) {
            error = "ZIP central directory entry extends beyond the central directory";
            return false;
        }
        if (name_size == 0) {
            error = "ZIP central directory entry has an empty filename";
            return false;
        }

        const uint64_t name_offset = entry_pos + 46;
        if (!read_exact_at(fd, variable.data(), name_size, name_offset)) {
            error = "cannot read ZIP central directory filename";
            return false;
        }
        if (std::memchr(variable.data(), 0, name_size) != nullptr) {
            error = "ZIP entry path contains a NUL byte";
            return false;
        }
        const std::string raw_name((const char *)variable.data(), name_size);
        const uint32_t raw_name_crc = zip_crc32(variable.data(), name_size);

        uint64_t compressed_size = compressed32;
        uint64_t uncompressed_size = uncompressed32;
        uint64_t local_header_offset = local_header32;
        uint32_t disk_start = disk_start16;
        bool compressed_size_set = compressed32 != 0xffffffffu;
        bool uncompressed_size_set = uncompressed32 != 0xffffffffu;
        bool local_header_offset_set = local_header32 != 0xffffffffu;
        bool disk_start_set = disk_start16 != 0xffffu;
        bool zip64_extra_seen = false;
        bool unicode_field_seen = false;
        bool unicode_name_present = false;
        std::string unicode_name;

        const uint64_t extra_offset = name_offset + name_size;
        if (extra_size != 0) {
            if (!read_exact_at(fd, variable.data(), extra_size, extra_offset)) {
                error = "cannot read ZIP central directory extra field";
                return false;
            }
            size_t extra_pos = 0;
            while (extra_pos + 4 <= extra_size) {
                const uint16_t tag = load_u16le(variable.data() + extra_pos);
                const uint16_t payload_size = load_u16le(variable.data() + extra_pos + 2);
                extra_pos += 4;
                if (payload_size > extra_size - extra_pos) {
                    error = "ZIP central directory extra field is malformed";
                    return false;
                }
                if (tag == 0x0001) {
                    if (zip64_extra_seen) {
                        error = "ZIP entry has duplicate ZIP64 extra fields";
                        return false;
                    }
                    zip64_extra_seen = true;
                    size_t zip64_pos = extra_pos;
                    const size_t zip64_end = extra_pos + payload_size;
                    // The field order is fixed, and each field is present only
                    // when its central-directory placeholder is all ones.
                    if (!uncompressed_size_set) {
                        if ((size_t)(zip64_end - zip64_pos) < 8) {
                            error = "ZIP64 uncompressed-size field is truncated";
                            return false;
                        }
                        uncompressed_size = load_u64le(variable.data() + zip64_pos);
                        uncompressed_size_set = true;
                        zip64_pos += 8;
                    }
                    if (!compressed_size_set) {
                        if ((size_t)(zip64_end - zip64_pos) < 8) {
                            error = "ZIP64 compressed-size field is truncated";
                            return false;
                        }
                        compressed_size = load_u64le(variable.data() + zip64_pos);
                        compressed_size_set = true;
                        zip64_pos += 8;
                    }
                    if (!local_header_offset_set) {
                        if ((size_t)(zip64_end - zip64_pos) < 8) {
                            error = "ZIP64 local-header-offset field is truncated";
                            return false;
                        }
                        local_header_offset = load_u64le(variable.data() + zip64_pos);
                        local_header_offset_set = true;
                        zip64_pos += 8;
                    }
                    if (!disk_start_set) {
                        if ((size_t)(zip64_end - zip64_pos) < 4) {
                            error = "ZIP64 disk-number field is truncated";
                            return false;
                        }
                        disk_start = load_u32le(variable.data() + zip64_pos);
                        disk_start_set = true;
                        zip64_pos += 4;
                    }
                }
                // Info-ZIP Unicode Path (0x7075): one-byte version, four-byte
                // filename CRC, then the replacement UTF-8 pathname bytes.
                if (tag == 0x7075) {
                    if (unicode_field_seen) {
                        error = "ZIP entry has duplicate Unicode path extra fields";
                        return false;
                    }
                    unicode_field_seen = true;
                    if (payload_size < 5) {
                        error = "ZIP Unicode path extra field is truncated";
                        return false;
                    }
                    const uint8_t version = variable[extra_pos];
                    const uint32_t filename_crc = load_u32le(variable.data() + extra_pos + 1);
                    // A CRC mismatch means the replacement belongs to an older
                    // raw name and is defined to be stale; ignore it exactly as
                    // other unknown/unsupported versions are ignored.  Only an
                    // authoritative replacement is validated for embedded NULs;
                    // ignored payload bytes have no meaning to the extractor.
                    if (version == 1 && filename_crc == raw_name_crc) {
                        if (std::memchr(variable.data() + extra_pos + 5, 0, payload_size - 5) != nullptr) {
                            error = "ZIP Unicode path extra field contains a NUL byte";
                            return false;
                        }
                        unicode_name.assign((const char *)variable.data() + extra_pos + 5,
                                            (size_t)payload_size - 5);
                        unicode_name_present = true;
                    }
                }
                extra_pos += payload_size;
            }
            if (extra_pos != extra_size) {
                error = "ZIP central directory extra field has a truncated field header";
                return false;
            }
        }
        if (!compressed_size_set || !uncompressed_size_set || !local_header_offset_set || !disk_start_set) {
            error = "ZIP64 entry metadata is required but missing";
            return false;
        }
        if (disk_start != 0) {
            error = "multi-disk ZIP entries are not supported";
            return false;
        }
        if (compressed_size > file_size) {
            error = "ZIP entry compressed size exceeds the archive file size";
            return false;
        }

        std::string decoded_name;
        if (!decode_zip_filename(raw_name, (record.flags & ((uint16_t)1 << 11)) != 0,
                                 unicode_name_present, unicode_name,
                                 decoded_name, record.name_encoding, error)) {
            return false;
        }
        if (!infer_central_entry_type(record.creator_system, record.external_attributes,
                                      decoded_name, record.directory, record.symlink, error)) {
            return false;
        }
        if (!canonicalize_archive_path(decoded_name, record.directory, record.path, error)) return false;
        record.uncompressed_size = uncompressed_size;
        record.compressed_size = compressed_size;

        // Validate the corresponding local header before trusting libarchive's
        // data stream ordering.  For normal non-ZIP64 SFX inputs, apply the same
        // prepended-data correction that libarchive derives from the contiguous
        // central directory location.
        if (local_header_offset > (uint64_t)std::numeric_limits<int64_t>::max()) {
            error = "ZIP local header offset is outside the supported range: " + quote(record.path.text);
            return false;
        }
        uint64_t adjusted_local_offset = 0;
        if (prepended_correction >= 0) {
            const uint64_t correction = (uint64_t)prepended_correction;
            if (local_header_offset > std::numeric_limits<uint64_t>::max() - correction) {
                error = "ZIP local header offset overflows after prepended-data correction";
                return false;
            }
            adjusted_local_offset = local_header_offset + correction;
        } else {
            const uint64_t correction = (uint64_t)(-prepended_correction);
            if (local_header_offset < correction) {
                error = "ZIP local header offset becomes negative after prepended-data correction";
                return false;
            }
            adjusted_local_offset = local_header_offset - correction;
        }
        if (adjusted_local_offset > file_size || file_size - adjusted_local_offset < local_fixed.size()) {
            error = "ZIP local header is outside the file: " + quote(record.path.text);
            return false;
        }
        if (!read_exact_at(fd, local_fixed.data(), local_fixed.size(), adjusted_local_offset) ||
            !(local_fixed[0] == 'P' && local_fixed[1] == 'K' && local_fixed[2] == 3 && local_fixed[3] == 4)) {
            error = "ZIP local header signature does not match central directory: " + quote(record.path.text);
            return false;
        }
        const uint16_t local_flags = load_u16le(local_fixed.data() + 6);
        const uint16_t local_method = load_u16le(local_fixed.data() + 8);
        const uint16_t local_name_size = load_u16le(local_fixed.data() + 26);
        const uint16_t local_extra_size = load_u16le(local_fixed.data() + 28);
        const uint64_t local_variable_size = (uint64_t)local_name_size + local_extra_size;
        if (local_variable_size > file_size - adjusted_local_offset - local_fixed.size()) {
            error = "ZIP local header filename or extra field extends beyond the file: " + quote(record.path.text);
            return false;
        }
        if (local_flags != record.flags || local_method != record.compression_method) {
            error = "ZIP local header flags or compression method differ from central directory: " +
                    quote(record.path.text);
            return false;
        }
        if (local_name_size != name_size ||
            !read_exact_at(fd, variable.data(), local_name_size, adjusted_local_offset + local_fixed.size()) ||
            std::memcmp(variable.data(), raw_name.data(), name_size) != 0) {
            error = "ZIP local header filename differs from central directory: " + quote(record.path.text);
            return false;
        }
        uint64_t data_offset = adjusted_local_offset;
        if (!add_checked(data_offset, (uint64_t)local_fixed.size()) ||
            !add_checked(data_offset, local_variable_size)) {
            error = "ZIP local data offset overflows accounting: " + quote(record.path.text);
            return false;
        }
        if (data_offset > file_size || compressed_size > file_size - data_offset) {
            error = "ZIP compressed member data extends beyond the file: " + quote(record.path.text);
            return false;
        }
        record.local_header_offset = adjusted_local_offset;
        record.data_offset = data_offset;

        uint64_t metadata_cost = (uint64_t)sizeof(CentralRecord) + record.path.text.size() + 1;
        for (const std::string &component : record.path.components) {
            if (!add_checked(metadata_cost, (uint64_t)sizeof(std::string) + component.size() + 1)) {
                error = "ZIP central directory metadata accounting overflow";
                return false;
            }
        }
        if (!add_checked(scan.metadata_bytes, metadata_cost) ||
            (options.max_central_directory_metadata_bytes != 0 &&
             scan.metadata_bytes > options.max_central_directory_metadata_bytes)) {
            error = "ZIP central directory metadata exceeds configured memory safety limit";
            return false;
        }
        if (!add_checked(scan.compressed_file_bytes, compressed_size)) {
            error = "ZIP compressed-size accounting overflow";
            return false;
        }
        scan.records.push_back(std::move(record));
        entry_pos += record_size;
    }
    if (entry_pos != central_end) {
        error = "ZIP central directory contains trailing or inconsistent entry metadata";
        return false;
    }
    if (scan.records.size() != entries) {
        error = "ZIP central directory entry accounting overflow";
        return false;
    }
    if (!preflight_path_collisions(scan.records, error)) return false;

    scan.local_order.resize(scan.records.size());
    for (size_t i = 0; i < scan.local_order.size(); ++i) scan.local_order[i] = i;
    std::sort(scan.local_order.begin(), scan.local_order.end(), [&](size_t a, size_t b) {
        if (scan.records[a].local_header_offset != scan.records[b].local_header_offset) {
            return scan.records[a].local_header_offset < scan.records[b].local_header_offset;
        }
        return a < b;
    });
    for (size_t i = 1; i < scan.local_order.size(); ++i) {
        const uint64_t prior = scan.records[scan.local_order[i - 1]].local_header_offset;
        const uint64_t current = scan.records[scan.local_order[i]].local_header_offset;
        if (prior == current) {
            error = "ZIP central directory contains duplicate local header offsets";
            return false;
        }
    }

    scan.entry_count = entries;
    return true;
}

struct InflateGuard {
    z_stream stream {};
    bool active = false;
    InflateGuard() = default;
    InflateGuard(const InflateGuard &) = delete;
    InflateGuard &operator=(const InflateGuard &) = delete;
    ~InflateGuard() {
        if (active) (void)::inflateEnd(&stream);
    }
};

// libarchive decodes symlink targets as metadata and exposes no payload byte
// stream for them.  In particular archive_read_data_skip() does not perform the
// CRC check that regular files receive.  Validate the compressed member directly
// from the offsets already authenticated against the central directory.
inline bool validate_symlink_payload(int fd, const CentralRecord &record,
                                     const std::string &expected_target,
                                     std::string &error) {
    if (record.uncompressed_size != expected_target.size() ||
        record.uncompressed_size > kMaxSymlinkTargetBytes) {
        error = "ZIP symlink target size does not match central directory: " + quote(record.path.text);
        return false;
    }

    std::string payload;
    payload.reserve((size_t)record.uncompressed_size);
    uLong crc = ::crc32(0L, Z_NULL, 0);

    if (record.compression_method == 0) {
        if (record.compressed_size != record.uncompressed_size) {
            error = "ZIP stored symlink compressed size differs from uncompressed size: " + quote(record.path.text);
            return false;
        }
        payload.resize((size_t)record.uncompressed_size);
        if (!payload.empty() &&
            !read_exact_at(fd, (uint8_t *)payload.data(), payload.size(), record.data_offset)) {
            error = "cannot read ZIP stored symlink target: " + quote(record.path.text);
            return false;
        }
        if (!payload.empty()) crc = ::crc32(crc, (const Bytef *)payload.data(), (uInt)payload.size());
    } else if (record.compression_method == 8) {
        InflateGuard inflate;
        if (::inflateInit2(&inflate.stream, -MAX_WBITS) != Z_OK) {
            error = "cannot initialize zlib inflate for ZIP symlink validation";
            return false;
        }
        inflate.active = true;
        std::array<uint8_t, 16 * 1024> input {};
        std::array<uint8_t, 2048> output {};
        uint64_t remaining = record.compressed_size;
        uint64_t offset = record.data_offset;
        uint64_t produced_total = 0;
        bool stream_end = false;
        while (!stream_end) {
            if (remaining == 0) {
                error = "ZIP deflate symlink target is truncated: " + quote(record.path.text);
                return false;
            }
            const size_t chunk = (size_t)std::min<uint64_t>(remaining, input.size());
            if (!read_exact_at(fd, input.data(), chunk, offset)) {
                error = "cannot read ZIP deflate symlink target: " + quote(record.path.text);
                return false;
            }
            remaining -= chunk;
            offset += chunk;
            inflate.stream.next_in = input.data();
            inflate.stream.avail_in = (uInt)chunk;
            while (inflate.stream.avail_in != 0 && !stream_end) {
                inflate.stream.next_out = output.data();
                inflate.stream.avail_out = (uInt)output.size();
                const uInt input_before = inflate.stream.avail_in;
                const int zrc = ::inflate(&inflate.stream, Z_NO_FLUSH);
                const size_t produced = output.size() - inflate.stream.avail_out;
                if (produced != 0) {
                    crc = ::crc32(crc, output.data(), (uInt)produced);
                    if (!add_checked(produced_total, (uint64_t)produced) ||
                        produced_total > record.uncompressed_size) {
                        error = "ZIP symlink target size does not match central directory: " + quote(record.path.text);
                        return false;
                    }
                    payload.append((const char *)output.data(), produced);
                }
                if (zrc == Z_STREAM_END) {
                    stream_end = true;
                    break;
                }
                if (zrc != Z_OK) {
                    error = "ZIP symlink target deflate stream is invalid: " + quote(record.path.text);
                    return false;
                }
                if (produced == 0 && inflate.stream.avail_in == input_before) {
                    error = "ZIP symlink target deflate stream made no progress: " + quote(record.path.text);
                    return false;
                }
            }
        }
        if (inflate.stream.avail_in != 0 || remaining != 0) {
            error = "ZIP symlink deflate member contains trailing compressed data: " + quote(record.path.text);
            return false;
        }
        if (produced_total != record.uncompressed_size) {
            error = "ZIP symlink target size does not match central directory: " + quote(record.path.text);
            return false;
        }
    } else {
        error = "unsupported ZIP symlink compression method: " + quote(record.path.text);
        return false;
    }

    if ((uint32_t)crc != record.crc32) {
        error = "ZIP symlink target CRC does not match central directory: " + quote(record.path.text);
        return false;
    }
    if (payload != expected_target) {
        error = "ZIP symlink target differs from libarchive decoding: " + quote(record.path.text);
        return false;
    }
    return true;
}

inline bool input_changed(const struct stat &before, const struct stat &after) {
    if (before.st_size != after.st_size || before.st_mtime != after.st_mtime) return true;
#if defined(__APPLE__)
    if (before.st_mtimespec.tv_nsec != after.st_mtimespec.tv_nsec) return true;
#else
    if (before.st_mtim.tv_nsec != after.st_mtim.tv_nsec) return true;
#endif
    return false;
}

inline bool open_zip_input(const std::string &zip_path, UniqueFd &input, struct stat &input_stat,
                           uint64_t &archive_file_bytes, std::string &error) {
    if (zip_path.empty() || zip_path.find('\0') != std::string::npos) {
        error = "ZIP input path is empty or contains an embedded NUL byte";
        return false;
    }
    input = UniqueFd(::open(zip_path.c_str(), O_RDONLY | O_CLOEXEC));
    if (!input) {
        error = errno_text("cannot open ZIP archive " + quote(zip_path), errno);
        return false;
    }
    if (::fstat(input.get(), &input_stat) != 0) {
        error = errno_text("cannot inspect ZIP archive " + quote(zip_path), errno);
        return false;
    }
    if (!S_ISREG(input_stat.st_mode)) {
        error = "ZIP input is not a regular file: " + quote(zip_path);
        return false;
    }
    if (input_stat.st_size < 0) {
        error = "ZIP input has an invalid negative size: " + quote(zip_path);
        return false;
    }
    archive_file_bytes = (uint64_t)input_stat.st_size;
    return true;
}

inline bool scan_archive_for_reader(int fd, const ExtractOptions &options, uint64_t archive_file_bytes,
                                    CentralDirectoryScan &central, ScanPlan &plan, bool &empty_archive,
                                    std::string &error) {
    if (!scan_central_directory(fd, archive_file_bytes, options, central, error)) return false;
    // The seekable libarchive reader does not recognize a valid empty EOCD-only
    // archive.  The central scan above is authoritative for that degenerate case;
    // all non-empty archives still go through libarchive header decoding.
    empty_archive = central.entry_count == 0;
    if (!empty_archive && !scan_zip(fd, options, central.compressed_file_bytes, central, plan, error)) return false;
    if (plan.entries != central.entry_count) {
        error = "ZIP central directory entry count does not match libarchive decoding";
        return false;
    }
    return true;
}

inline bool input_unchanged_since(int fd, const struct stat &before, std::string &error) {
    struct stat after {};
    if (::fstat(fd, &after) != 0) {
        error = errno_text("cannot re-inspect ZIP input", errno);
        return false;
    }
    if (input_changed(before, after)) {
        error = "ZIP input file changed while it was being processed";
        return false;
    }
    return true;
}

inline ExtractResult extract_impl(const std::string &zip_path, const ExtractOptions &options) {
    ExtractResult result;
    UniqueFd input;
    struct stat input_stat {};
    uint64_t archive_file_bytes = 0;
    if (!open_zip_input(zip_path, input, input_stat, archive_file_bytes, result.error)) return result;

    CentralDirectoryScan central;
    ScanPlan scan;
    bool empty_archive = false;
    if (!scan_archive_for_reader(input.get(), options, archive_file_bytes, central, scan, empty_archive, result.error)) {
        return result;
    }

    std::string path_error;
    const fs::path zip_absolute = normalized_absolute(zip_path, path_error);
    if (!path_error.empty()) {
        result.error = path_error;
        return result;
    }
    OutputPlan output_plan;
    if (!plan_output(zip_absolute, scan, options, output_plan, result.error)) return result;

    UniqueFd parent(::open(output_plan.parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (!parent) {
        result.error = errno_text("cannot open ZIP output parent directory " + quote(output_plan.parent.string()), errno);
        return result;
    }
    if (options.collision_policy == CollisionPolicy::fail) {
        bool exists = false;
        if (!leaf_exists(parent.get(), output_plan.desired_leaf, exists, result.error)) return result;
        if (exists) {
            result.error = "ZIP output destination already exists: " + quote((output_plan.parent / output_plan.desired_leaf).string());
            return result;
        }
    }
    if (!free_space_preflight(parent.get(), scan, central, options, result.error)) return result;

    QuarantinePropagation quarantine = read_quarantine_xattr(input.get(), options.propagate_quarantine_xattr);
    append_warning(result.warning, quarantine.warning);

    StagingDir staging;
    if (!create_staging(parent.get(), staging, result.error)) return result;
    UniqueFd root(::openat(parent.get(), staging.leaf.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (!root) {
        result.error = errno_text("cannot open ZIP staging directory", errno);
        return result;
    }
    apply_quarantine_xattr(root.get(), quarantine, result.warning);
    if (!materialize_entry_tree(central, scan, root.get(), quarantine, result.warning, result.error)) return result;

    ExtractStats stats;
    if (!empty_archive && !extract_entries(input.get(), scan, options, central.compressed_file_bytes,
                                           central, root.get(), stats, result.error)) {
        return result;
    }
    if (!apply_directory_metadata(root.get(), stats, result.error)) return result;
    root.reset();

    if (!input_unchanged_since(input.get(), input_stat, result.error)) return result;

    std::string actual_leaf;
    std::string publish_warning;
    if (!publish_output(parent.get(), staging, output_plan, options.collision_policy,
                        actual_leaf, result.output_name_adjusted, publish_warning, result.error)) {
        return result;
    }
    append_warning(result.warning, publish_warning);

    result.output_root = (output_plan.parent / actual_leaf).lexically_normal().string();
    result.entries = stats.entries;
    result.files = stats.files;
    result.directories = stats.directories;
    result.uncompressed_bytes = stats.uncompressed_bytes;
    result.ok = true;
    return result;
}


inline bool test_entry_data(int fd, const ScanPlan &plan, const ExtractOptions &options,
                            uint64_t compressed_member_bytes, const CentralDirectoryScan &central,
                            ZipTestResult &result, std::string &error) {
    ArchiveReader reader;
    if (!reader.open(fd, error)) return false;

    std::array<uint8_t, kCopyBufferBytes> buffer {};
    size_t local_order_position = 0;
    struct archive_entry *entry = nullptr;
    while (true) {
        bool header_eof = false;
        bool pathname_warning = false;
        if (!read_next_header(reader, entry, header_eof, error, "cannot read ZIP entry header during test", &pathname_warning)) return false;
        if (header_eof) break;
        if (options.max_entries != 0 && result.entries >= options.max_entries) {
            error = "ZIP entry count exceeds configured safety limit during test";
            return false;
        }
        if (local_order_position >= central.local_order.size()) {
            error = "libarchive decoded more ZIP entries than the central directory contains during test";
            return false;
        }
        const CentralRecord &record = central.records[central.local_order[local_order_position++]];
        EntryInfo info;
        if (!inspect_entry(entry, record, info, error, pathname_warning)) return false;
        ++result.entries;
        if (info.directory) {
            ++result.directories;
        } else {
            uint64_t entry_bytes = 0;
            if (info.symlink) {
                std::vector<std::string> components;
                if (!output_components_for_record(record, plan, components, error)) return false;
                if (!valid_contained_symlink_target(info.symlink_target, components, error)) return false;
                if (!validate_symlink_payload(fd, record, info.symlink_target, error)) return false;
                entry_bytes = (uint64_t)info.symlink_target.size();
                if (!add_checked(result.uncompressed_bytes, entry_bytes)) {
                    error = "ZIP total uncompressed byte accounting overflow during test";
                    return false;
                }
                if (options.max_total_bytes != 0 && result.uncompressed_bytes > options.max_total_bytes) {
                    error = "ZIP output exceeds configured total uncompressed byte limit during test";
                    return false;
                }
                if (ratio_exceeded(result.uncompressed_bytes, compressed_member_bytes, options.max_compression_ratio)) {
                    error = "ZIP archive-wide expansion ratio exceeds configured safety limit during test";
                    return false;
                }
            } else {
            while (true) {
                const ssize_t count = archive_read_data(reader.get(), buffer.data(), buffer.size());
                if (count < 0) {
                    error = archive_error(reader.get(), "cannot decompress ZIP entry data during test");
                    return false;
                }
                if (count == 0) break;
                const uint64_t amount = (uint64_t)count;
                if (amount > std::numeric_limits<uint64_t>::max() - entry_bytes) {
                    error = "ZIP entry byte accounting overflow during test: " + quote(info.path.text);
                    return false;
                }
                entry_bytes += amount;
                if (options.max_file_bytes != 0 && entry_bytes > options.max_file_bytes) {
                    error = "ZIP entry exceeds configured single-file byte limit during test: " + quote(info.path.text);
                    return false;
                }
                if (!add_checked(result.uncompressed_bytes, amount)) {
                    error = "ZIP total uncompressed byte accounting overflow during test";
                    return false;
                }
                if (options.max_total_bytes != 0 && result.uncompressed_bytes > options.max_total_bytes) {
                    error = "ZIP output exceeds configured total uncompressed byte limit during test";
                    return false;
                }
                if (ratio_exceeded(result.uncompressed_bytes, compressed_member_bytes, options.max_compression_ratio)) {
                    error = "ZIP archive-wide expansion ratio exceeds configured safety limit during test";
                    return false;
                }
            }
            }
            if (entry_bytes != info.size) {
                error = "ZIP entry uncompressed size does not match central directory during test: " + quote(info.path.text);
                return false;
            }
            ++result.files;
        }
        if (archive_read_data_skip(reader.get()) != kArchiveOk) {
            error = archive_error(reader.get(), "cannot finish ZIP entry data during test");
            return false;
        }
    }
    if (local_order_position != central.local_order.size()) {
        error = "libarchive decoded fewer ZIP entries than the central directory contains during test";
        return false;
    }
    if (archive_read_has_encrypted_entries(reader.get()) > 0) {
        error = "encrypted ZIP entries are not supported";
        return false;
    }
    if (result.entries != plan.entries || result.files != plan.files || result.directories != plan.directories ||
        result.uncompressed_bytes != plan.declared_file_bytes) {
        error = "ZIP archive changed between scan and test";
        return false;
    }
    return true;
}

inline ZipListResult list_impl(const std::string &zip_path, const ExtractOptions &options) {
    ZipListResult result;
    UniqueFd input;
    struct stat input_stat {};
    uint64_t archive_file_bytes = 0;
    if (!open_zip_input(zip_path, input, input_stat, archive_file_bytes, result.error)) return result;

    CentralDirectoryScan central;
    ScanPlan scan;
    bool empty_archive = false;
    if (!scan_archive_for_reader(input.get(), options, archive_file_bytes, central, scan, empty_archive, result.error)) {
        return result;
    }
    (void)empty_archive;
    if (!input_unchanged_since(input.get(), input_stat, result.error)) return result;

    result.entries.reserve(central.records.size());
    for (const CentralRecord &record : central.records) {
        ZipEntryMetadata metadata;
        metadata.path = record.path.text;
        metadata.directory = record.directory;
        metadata.symlink = record.symlink;
        metadata.uncompressed_size = record.uncompressed_size;
        metadata.compressed_size = record.compressed_size;
        metadata.crc32 = record.crc32;
        metadata.compression_method = record.compression_method;
        metadata.flags = record.flags;
        metadata.dos_time = record.dos_time;
        metadata.dos_date = record.dos_date;
        metadata.creator_system = record.creator_system;
        metadata.external_attributes = record.external_attributes;
        metadata.name_encoding = record.name_encoding;
        result.entries.push_back(std::move(metadata));
    }
    result.entry_count = central.entry_count;
    result.files = scan.files;
    result.directories = scan.directories;
    result.compressed_member_bytes = central.compressed_file_bytes;
    result.declared_uncompressed_file_bytes = scan.declared_file_bytes;
    result.strip_single_root = scan.strip_single_root;
    result.single_root = scan.single_root;
    result.ok = true;
    return result;
}

inline ZipTestResult test_impl(const std::string &zip_path, const ExtractOptions &options) {
    ZipTestResult result;
    UniqueFd input;
    struct stat input_stat {};
    uint64_t archive_file_bytes = 0;
    if (!open_zip_input(zip_path, input, input_stat, archive_file_bytes, result.error)) return result;

    CentralDirectoryScan central;
    ScanPlan scan;
    bool empty_archive = false;
    if (!scan_archive_for_reader(input.get(), options, archive_file_bytes, central, scan, empty_archive, result.error)) {
        return result;
    }
    if (!empty_archive && !test_entry_data(input.get(), scan, options, central.compressed_file_bytes,
                                           central, result, result.error)) {
        return result;
    }
    if (!input_unchanged_since(input.get(), input_stat, result.error)) return result;
    result.ok = true;
    return result;
}

}  // namespace detail

inline ExtractResult extract(const std::string &zip_path, const ExtractOptions &options) {
    try {
        return detail::extract_impl(zip_path, options);
    } catch (const std::exception &exception) {
        ExtractResult result;
        result.error = std::string("ZIP extraction failed due to an internal exception: ") + exception.what();
        return result;
    } catch (...) {
        ExtractResult result;
        result.error = "ZIP extraction failed due to an unknown internal exception";
        return result;
    }
}

inline ExtractResult extract_zip(const std::string &zip_path, const ExtractOptions &options) {
    return extract(zip_path, options);
}

inline ZipListResult list_zip(const std::string &zip_path, const ExtractOptions &options) {
    try {
        return detail::list_impl(zip_path, options);
    } catch (const std::exception &exception) {
        ZipListResult result;
        result.error = std::string("ZIP metadata scan failed due to an internal exception: ") + exception.what();
        return result;
    } catch (...) {
        ZipListResult result;
        result.error = "ZIP metadata scan failed due to an unknown internal exception";
        return result;
    }
}

inline ZipTestResult test_zip(const std::string &zip_path, const ExtractOptions &options) {
    try {
        return detail::test_impl(zip_path, options);
    } catch (const std::exception &exception) {
        ZipTestResult result;
        result.error = std::string("ZIP integrity test failed due to an internal exception: ") + exception.what();
        return result;
    } catch (...) {
        ZipTestResult result;
        result.error = "ZIP integrity test failed due to an unknown internal exception";
        return result;
    }
}

}  // namespace pipr_zip
