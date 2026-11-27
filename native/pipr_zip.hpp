// pipr_zip.hpp - defensive, streaming ZIP extraction using the system libarchive.
//
// This header is intentionally self-contained because macOS ships libarchive.2.dylib
// but does not ship archive.h/archive_entry.h.  Only the small stable read/entry
// surface used here is declared.  Link the final binary with -larchive.
//
// Security format decisions (documented API behavior):
//   * Archive member backslashes are deterministically normalized to forward
//     slashes before validation.  libarchive already performs this transformation
//     for some Windows-created entries before exposing a pathname, so attempting
//     to reject only the backslashes that remain would make behavior depend on
//     internal libarchive heuristics.  Normalizing first and then applying the
//     strict component rules below is deterministic; traversal components created
//     by that normalization are still rejected.
//   * Exactly one trailing slash is accepted for entries whose ZIP type is a
//     directory (the conventional ZIP spelling) and removed before validation.
//     Additional trailing slashes, empty components, "." and ".." are rejected.
//   * Pathnames must be valid UTF-8, relative, non-empty, at most 4096 bytes, and
//     contain no NUL or drive-letter-like component (for example "C:" or "C:x").
//   * Symlinks, hardlinks, devices, FIFOs, sockets, encrypted entries, and unknown
//     entry types are rejected.  Only regular files and directories are extracted.
//   * Extraction happens in a random mode-0700 sibling staging directory.  The
//     output leaf is installed with RENAME_EXCL/RENAME_SWAP on macOS only after the archive
//     reaches EOF and every byte passes the configured limits.  Staging is removed
//     on failure.  Entries are written through openat/mkdirat with O_NOFOLLOW.
//   * Permission restoration keeps only owner/group/other rwx bits, strips all
//     setuid/setgid/sticky bits, and strips group/other write bits.  ZIP uid/gid,
//     ACLs, xattrs, and file flags are never restored.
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
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/stdio.h>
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
mode_t archive_entry_filetype(struct archive_entry *);
mode_t archive_entry_perm(struct archive_entry *);
int archive_entry_perm_is_set(struct archive_entry *);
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
inline constexpr size_t kCopyBufferBytes = 128 * 1024;

enum class CollisionPolicy {
    fail,         // Refuse installation if the output leaf already exists (default).
    make_unique,  // Try "name", then "name 2", "name 3", ... race-safely.
    overwrite     // Atomically exchange with an existing leaf, then recursively delete the old object.
};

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

inline ExtractResult extract(const std::string &zip_path, const ExtractOptions &options = ExtractOptions());
inline ExtractResult extract_zip(const std::string &zip_path, const ExtractOptions &options = ExtractOptions());

namespace detail {

namespace fs = std::filesystem;

inline constexpr int kArchiveOk = 0;
inline constexpr int kArchiveEof = 1;
inline constexpr mode_t kArchiveTypeRegular = 0100000;
inline constexpr mode_t kArchiveTypeDirectory = 0040000;
inline constexpr unsigned kMaxUniqueAttempts = 10000;
inline constexpr unsigned kMaxRemovalDepth = 4096;

inline std::string quote(const std::string &s) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out("'");
    for (const unsigned char c : s) {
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
            (void)::fchmodat(dirfd, name.c_str(), (st.st_mode & 0777) | 0700, AT_SYMLINK_NOFOLLOW);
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

    (void)::fchmodat(parentfd, leaf.c_str(), (st.st_mode & 0777) | 0700, AT_SYMLINK_NOFOLLOW);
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

inline mode_t sanitized_permissions(mode_t archive_permissions, bool directory) {
    mode_t permissions = archive_permissions & 0777;
    permissions &= 0755;  // Never restore group/other write, setuid, setgid, or sticky.
    if (permissions == 0) permissions = directory ? 0755 : 0644;
    return permissions;
}

struct EntryInfo {
    CanonicalPath path;
    bool directory = false;
    uint64_t size = 0;
    bool size_set = false;
    mode_t permissions = 0644;
    bool has_mtime = false;
    timespec mtime {};
};

inline bool inspect_entry(struct archive_entry *entry, EntryInfo &info, std::string &error) {
    if (archive_entry_is_encrypted(entry)) {
        const char *name = archive_entry_pathname(entry);
        error = std::string("encrypted ZIP entries are not supported") +
                (name ? ": " + quote(name) : std::string());
        return false;
    }

    if (archive_entry_hardlink(entry) != nullptr) {
        const char *name = archive_entry_pathname(entry);
        error = std::string("hardlink ZIP entries are not supported") +
                (name ? ": " + quote(name) : std::string());
        return false;
    }

    const mode_t type = archive_entry_filetype(entry);
    if (type == kArchiveTypeDirectory) {
        info.directory = true;
    } else if (type == kArchiveTypeRegular) {
        info.directory = false;
    } else {
        const char *name = archive_entry_pathname(entry);
        error = std::string("unsupported ZIP entry type (only regular files and directories are allowed)") +
                (name ? ": " + quote(name) : std::string());
        return false;
    }

    const char *pathname = archive_entry_pathname_utf8(entry);
    if (!pathname) pathname = archive_entry_pathname(entry);
    if (!pathname) {
        error = info.directory ? "ZIP directory entry has no usable UTF-8 pathname"
                               : "ZIP file entry has no usable UTF-8 pathname";
        return false;
    }
    if (!canonicalize_archive_path(pathname, info.directory, info.path, error)) return false;

    info.size = 0;
    info.size_set = archive_entry_size_is_set(entry) != 0;
    if (!info.directory) {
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
    }

    const mode_t archive_permissions = archive_entry_perm_is_set(entry) != 0 ? archive_entry_perm(entry) : 0;
    info.permissions = sanitized_permissions(archive_permissions, info.directory);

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

inline bool scan_zip(int fd, const ExtractOptions &options, uint64_t archive_file_bytes,
                     ScanPlan &plan, std::string &error) {
    ArchiveReader reader;
    if (!reader.open(fd, error)) return false;

    bool have_root = false;
    bool multiple_roots = false;
    bool root_is_file = false;
    std::string first_root;

    struct archive_entry *entry = nullptr;
    while (true) {
        const int status = archive_read_next_header(reader.get(), &entry);
        if (status == kArchiveEof) break;
        if (status != kArchiveOk) {
            error = archive_error(reader.get(), "cannot read ZIP entry header");
            return false;
        }
        if (options.max_entries != 0 && plan.entries >= options.max_entries) {
            error = "ZIP entry count exceeds configured safety limit";
            return false;
        }

        EntryInfo info;
        if (!inspect_entry(entry, info, error)) return false;
        ++plan.entries;
        if (info.directory) {
            ++plan.directories;
        } else {
            ++plan.files;
            if (options.max_file_bytes != 0 && info.size > options.max_file_bytes) {
                error = "ZIP entry exceeds configured single-file byte limit: " + quote(info.path.text);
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
            if (ratio_exceeded(plan.declared_file_bytes, archive_file_bytes, options.max_compression_ratio)) {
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

inline bool create_staging(int parentfd, StagingDir &staging, std::string &error) {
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
    (void)parentfd;
    error = "pipr_zip staging creation currently requires macOS mkdtempat_np";
    return false;
#endif
}

inline bool open_or_create_directories(int rootfd, const std::vector<std::string> &components,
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
        int next = ::openat(out.get(), component.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next < 0 && errno == ENOENT) {
            if (::mkdirat(out.get(), component.c_str(), 0755) != 0 && errno != EEXIST) {
                error = errno_text("cannot create extraction directory " + quote(walked), errno);
                return false;
            }
            next = ::openat(out.get(), component.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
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

inline bool write_file_entry(struct archive *archive, int fd, const EntryInfo &info,
                             const ExtractOptions &options, uint64_t archive_file_bytes,
                             ExtractStats &stats, std::string &error) {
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
                            uint64_t archive_file_bytes, int rootfd, ExtractStats &stats,
                            std::string &error) {
    ArchiveReader reader;
    if (!reader.open(fd, error)) return false;

    struct archive_entry *entry = nullptr;
    while (true) {
        const int status = archive_read_next_header(reader.get(), &entry);
        if (status == kArchiveEof) break;
        if (status != kArchiveOk) {
            error = archive_error(reader.get(), "cannot read ZIP entry header during extraction");
            return false;
        }
        if (options.max_entries != 0 && stats.entries >= options.max_entries) {
            error = "ZIP entry count exceeds configured safety limit during extraction";
            return false;
        }

        EntryInfo info;
        if (!inspect_entry(entry, info, error)) return false;
        ++stats.entries;
        std::vector<std::string> components = info.path.components;
        if (plan.strip_single_root) {
            if (components.empty() || components.front() != plan.single_root) {
                error = "ZIP archive changed its top-level structure between scan and extraction";
                return false;
            }
            components.erase(components.begin());
        }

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
            UniqueFd output(::openat(parent.get(), leaf.c_str(),
                                     O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
            if (!output) {
                error = errno_text("cannot safely create extracted file " + quote(info.path.text), errno);
                return false;
            }
            if (!write_file_entry(reader.get(), output.get(), info, options, archive_file_bytes, stats, error)) {
                return false;
            }
            const int output_fd = output.release();
            if (::close(output_fd) != 0) {
                error = errno_text("cannot finish extracted file " + quote(info.path.text), errno);
                return false;
            }
            ++stats.files;
        }

        if (archive_read_data_skip(reader.get()) != kArchiveOk) {
            error = archive_error(reader.get(), "cannot finish ZIP entry data");
            return false;
        }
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

inline bool publish_output(int parentfd, StagingDir &staging, const OutputPlan &plan,
                           CollisionPolicy collision_policy, std::string &actual_leaf,
                           bool &adjusted, std::string &warning, std::string &error) {
#if !defined(__APPLE__)
    (void)parentfd;
    (void)staging;
    (void)plan;
    (void)collision_policy;
    (void)actual_leaf;
    (void)adjusted;
    (void)warning;
    error = "pipr_zip atomic output installation currently requires macOS renameatx_np";
    return false;
#else
    for (unsigned attempt = 0; attempt < kMaxUniqueAttempts; ++attempt) {
        const std::string candidate = unique_candidate(plan.desired_leaf, attempt);
        if (candidate.empty()) {
            error = "cannot construct a filesystem-safe unique output name";
            return false;
        }
        if (::renameatx_np(parentfd, staging.leaf.c_str(), parentfd, candidate.c_str(), RENAME_EXCL) == 0) {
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
        // harmless; retrying will take the RENAME_EXCL path above.
        if (::renameatx_np(parentfd, staging.leaf.c_str(), parentfd, candidate.c_str(), RENAME_SWAP) == 0) {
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

struct CentralNameScan {
    uint64_t entries = 0;
    uint64_t compressed_file_bytes = 0;
};

// libarchive exposes pathnames as NUL-terminated strings and therefore cannot
// represent (or let us validate) an embedded NUL in a ZIP filename.  Walk the
// central directory filename fields directly, in bounded-size reads, solely to
// reject such names and NULs in Info-ZIP Unicode path extra fields.  libarchive
// remains responsible for all structural ZIP decoding; a mismatch is treated as
// unsafe and rejected.
inline bool scan_central_names_for_nul(int fd, uint64_t file_size, uint64_t max_entries,
                                       CentralNameScan &scan, std::string &error) {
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
    if (max_entries != 0 && entries > max_entries) {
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
        // contiguous end-relative location.  Accepting a mismatch could make the
        // bytes checked here differ from the entries libarchive decodes.  Correct
        // ZIP64 files (including correctly rewritten prepended/SFX files) agree
        // here; ambiguous ones are rejected conservatively.
        error = "ZIP64 central directory offset is ambiguous or non-contiguous";
        return false;
    }
    if (entries != 0 && entries > central_size / 46) {
        error = "ZIP central directory is truncated or has an impossible entry count";
        return false;
    }

    std::array<uint8_t, 46> fixed {};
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
            error = "ZIP central directory entry has an invalid signature or is encrypted";
            return false;
        }
        const uint16_t name_size = load_u16le(fixed.data() + 28);
        const uint16_t extra_size = load_u16le(fixed.data() + 30);
        const uint16_t comment_size = load_u16le(fixed.data() + 32);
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

        // libarchive deliberately normalizes some FIFO modes to regular files to
        // work around old Info-ZIP pipe bugs.  That is not acceptable here: inspect
        // the Unix external attributes in the central directory and reject every
        // explicit non-file/non-directory type before extraction begins.
        if (fixed[5] == 3 || fixed[5] == 16 || fixed[5] == 19) {
            // Unix-like creator systems whose upper external-attribute word uses
            // POSIX mode bits (3=Unix, 16=BeOS, 19=macOS X).
            const uint32_t external_attributes = load_u32le(fixed.data() + 38);
            const mode_t unix_mode = (mode_t)(external_attributes >> 16);
            const mode_t unix_type = unix_mode & 0170000;
            if (unix_type != 0 && unix_type != kArchiveTypeRegular && unix_type != kArchiveTypeDirectory) {
                error = "unsupported ZIP entry type in Unix external attributes: " +
                        quote(std::string((const char *)variable.data(), name_size));
                return false;
            }
        }

        const uint32_t compressed32 = load_u32le(fixed.data() + 20);
        const uint32_t uncompressed32 = load_u32le(fixed.data() + 24);
        const uint32_t local_header32 = load_u32le(fixed.data() + 42);
        const uint16_t disk_start16 = load_u16le(fixed.data() + 34);
        uint64_t compressed_size = compressed32;
        bool compressed_size_set = compressed32 != 0xffffffffu;
        bool zip64_extra_seen = false;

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
                    if (uncompressed32 == 0xffffffffu) {
                        if ((size_t)(zip64_end - zip64_pos) < 8) {
                            error = "ZIP64 uncompressed-size field is truncated";
                            return false;
                        }
                        zip64_pos += 8;
                    }
                    if (compressed32 == 0xffffffffu) {
                        if ((size_t)(zip64_end - zip64_pos) < 8) {
                            error = "ZIP64 compressed-size field is truncated";
                            return false;
                        }
                        compressed_size = load_u64le(variable.data() + zip64_pos);
                        compressed_size_set = true;
                        zip64_pos += 8;
                    }
                    if (local_header32 == 0xffffffffu) {
                        if ((size_t)(zip64_end - zip64_pos) < 8) {
                            error = "ZIP64 local-header-offset field is truncated";
                            return false;
                        }
                        zip64_pos += 8;
                    }
                    if (disk_start16 == 0xffffu) {
                        if ((size_t)(zip64_end - zip64_pos) < 4) {
                            error = "ZIP64 disk-number field is truncated";
                            return false;
                        }
                        zip64_pos += 4;
                    }
                }
                // Info-ZIP Unicode Path (0x7075): one-byte version, four-byte
                // filename CRC, then the replacement UTF-8 pathname bytes.
                if (tag == 0x7075 && payload_size >= 5 &&
                    std::memchr(variable.data() + extra_pos + 5, 0, payload_size - 5) != nullptr) {
                    error = "ZIP Unicode path extra field contains a NUL byte";
                    return false;
                }
                extra_pos += payload_size;
            }
            if (extra_pos != extra_size) {
                error = "ZIP central directory extra field has a truncated field header";
                return false;
            }
        }
        if (!compressed_size_set) {
            error = "ZIP64 compressed size is required but missing";
            return false;
        }
        if (compressed_size > file_size) {
            error = "ZIP entry compressed size exceeds the archive file size";
            return false;
        }
        if (!add_checked(scan.compressed_file_bytes, compressed_size)) {
            error = "ZIP compressed-size accounting overflow";
            return false;
        }
        entry_pos += record_size;
    }

    scan.entries = entries;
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

inline ExtractResult extract_impl(const std::string &zip_path, const ExtractOptions &options) {
    ExtractResult result;
    if (zip_path.empty() || zip_path.find('\0') != std::string::npos) {
        result.error = "ZIP input path is empty or contains an embedded NUL byte";
        return result;
    }

    UniqueFd input(::open(zip_path.c_str(), O_RDONLY | O_CLOEXEC));
    if (!input) {
        result.error = errno_text("cannot open ZIP archive " + quote(zip_path), errno);
        return result;
    }
    struct stat input_stat {};
    if (::fstat(input.get(), &input_stat) != 0) {
        result.error = errno_text("cannot inspect ZIP archive " + quote(zip_path), errno);
        return result;
    }
    if (!S_ISREG(input_stat.st_mode)) {
        result.error = "ZIP input is not a regular file: " + quote(zip_path);
        return result;
    }
    if (input_stat.st_size < 0) {
        result.error = "ZIP input has an invalid negative size: " + quote(zip_path);
        return result;
    }
    const uint64_t archive_file_bytes = (uint64_t)input_stat.st_size;

    CentralNameScan central_names;
    if (!scan_central_names_for_nul(input.get(), archive_file_bytes, options.max_entries,
                                    central_names, result.error)) {
        return result;
    }

    // The seekable libarchive reader does not recognize a valid empty EOCD-only
    // archive.  The central scan above is authoritative for that degenerate case;
    // all non-empty archives still go through full libarchive decoding twice.
    const bool empty_archive = central_names.entries == 0;
    ScanPlan scan;
    if (!empty_archive && !scan_zip(input.get(), options, central_names.compressed_file_bytes, scan, result.error)) return result;
    if (scan.entries != central_names.entries) {
        result.error = "ZIP central directory entry count does not match libarchive decoding";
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

    StagingDir staging;
    if (!create_staging(parent.get(), staging, result.error)) return result;
    UniqueFd root(::openat(parent.get(), staging.leaf.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (!root) {
        result.error = errno_text("cannot open ZIP staging directory", errno);
        return result;
    }

    ExtractStats stats;
    if (!empty_archive && !extract_entries(input.get(), scan, options, central_names.compressed_file_bytes, root.get(), stats, result.error)) return result;
    if (!apply_directory_metadata(root.get(), stats, result.error)) return result;
    root.reset();

    struct stat final_input_stat {};
    if (::fstat(input.get(), &final_input_stat) != 0) {
        result.error = errno_text("cannot re-inspect ZIP input before installation", errno);
        return result;
    }
    if (input_changed(input_stat, final_input_stat)) {
        result.error = "ZIP input file changed while it was being extracted";
        return result;
    }

    std::string actual_leaf;
    if (!publish_output(parent.get(), staging, output_plan, options.collision_policy,
                        actual_leaf, result.output_name_adjusted, result.warning, result.error)) {
        return result;
    }

    result.output_root = (output_plan.parent / actual_leaf).lexically_normal().string();
    result.entries = stats.entries;
    result.files = stats.files;
    result.directories = stats.directories;
    result.uncompressed_bytes = stats.uncompressed_bytes;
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

}  // namespace pipr_zip
