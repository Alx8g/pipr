// pipr_zip_write_portable.hpp - defensive, deterministic ZIP writer with no
// external compression or archive library dependency.
//
// This implementation is used for native Windows builds, where a POSIX
// libarchive/zlib runtime must not become a DLL dependency.  It also builds on
// other platforms for cross-platform verification.  Archive layout, validation,
// deterministic ordering, ZIP32 limits, and atomic temp-file installation mirror
// pipr_zip_write.hpp.  File payloads are compressed with the project's exact
// RFC 1951 encoder rather than zlib.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "nctr_codec.hpp"
#include "pipr_portability.hpp"

namespace pipr_zip_write {

inline constexpr uint64_t kZip32MaxFieldValue = 0xfffffffeull;
inline constexpr uint64_t kZip32MaxEntries = 65534;
inline constexpr size_t kMaxArchivePathBytes = 4096;
inline constexpr size_t kMaxLeafBytes = 255;
inline constexpr size_t kCopyBufferBytes = 64 * 1024;
inline constexpr uint64_t kDefaultMaxTotalUncompressedBytes = kZip32MaxFieldValue;

enum class CompressionPreset {
    fast,
    automatic,
    smallest
};

enum class NameCollisionPolicy {
    fail,
    make_unique
};

using WriteProgressCallback = std::function<void(uint64_t completed_bytes, uint64_t total_bytes)>;

struct WriteOptions {
    CompressionPreset compression = CompressionPreset::automatic;
    NameCollisionPolicy name_collision_policy = NameCollisionPolicy::fail;
    bool overwrite_output = false;
    uint64_t max_entries = kZip32MaxEntries;
    uint64_t max_file_bytes = kZip32MaxFieldValue;
    uint64_t max_total_uncompressed_bytes = kDefaultMaxTotalUncompressedBytes;
    WriteProgressCallback progress;
};

struct WriteResult {
    bool ok = false;
    std::string error;
    std::string warning;
    std::string output_path;
    uint64_t entries = 0;
    uint64_t files = 0;
    uint64_t directories = 0;
    uint64_t uncompressed_bytes = 0;
    uint64_t compressed_file_bytes = 0;
    uint64_t output_bytes = 0;
};

inline WriteResult write(const std::vector<std::string> &input_paths,
                         const std::string &zip_path,
                         const WriteOptions &options = WriteOptions());
inline WriteResult write(std::initializer_list<std::string> input_paths,
                         const std::string &zip_path,
                         const WriteOptions &options = WriteOptions());
inline WriteResult write(const std::string &input_path,
                         const std::string &zip_path,
                         const WriteOptions &options = WriteOptions());
inline WriteResult write_zip(const std::vector<std::string> &input_paths,
                             const std::string &zip_path,
                             const WriteOptions &options = WriteOptions());
inline WriteResult write_zip(std::initializer_list<std::string> input_paths,
                             const std::string &zip_path,
                             const WriteOptions &options = WriteOptions());
inline WriteResult write_zip(const std::string &input_path,
                             const std::string &zip_path,
                             const WriteOptions &options = WriteOptions());

namespace detail {

namespace fs = std::filesystem;

inline constexpr uint16_t kFlagUtf8 = 1u << 11;
inline constexpr uint16_t kMethodStore = 0;
inline constexpr uint16_t kMethodDeflate = 8;
inline constexpr uint16_t kVersionStore = 10;
inline constexpr uint16_t kVersionDeflate = 20;
inline constexpr uint16_t kUnixCreatorVersion = (3u << 8) | kVersionDeflate;
inline constexpr unsigned kMaxUniqueAttempts = 10000;

inline std::string quote(const std::string &s) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out("'");
    for (const char raw : s) {
        const unsigned char c = (unsigned char)raw;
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

inline char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
}

inline std::string ascii_lowered(std::string s) {
    for (char &c : s) c = ascii_lower(c);
    return s;
}

inline bool drive_letterish(const std::string &component) {
    return component.size() >= 2 && ascii_alpha(component[0]) && component[1] == ':';
}

inline bool windows_device_component(const std::string &component) {
    std::string stem;
    for (char c : component) {
        if (c == '.') break;
        stem.push_back(ascii_lower(c));
    }
    if (stem == "con" || stem == "prn" || stem == "aux" || stem == "nul") return true;
    if (stem.size() == 4 && stem[0] == 'c' && stem[1] == 'o' && stem[2] == 'm' &&
        stem[3] >= '1' && stem[3] <= '9') return true;
    if (stem.size() == 4 && stem[0] == 'l' && stem[1] == 'p' && stem[2] == 't' &&
        stem[3] >= '1' && stem[3] <= '9') return true;
    return false;
}

inline bool valid_member_component(const std::string &component, std::string &error) {
    if (component.empty()) {
        error = "archive member path contains an empty component";
        return false;
    }
    if (component == "." || component == "..") {
        error = "archive member path contains a dot or dotdot component: " + quote(component);
        return false;
    }
    if (component.size() > kMaxLeafBytes) {
        error = "archive member path component exceeds 255 bytes: " + quote(component);
        return false;
    }
    if (!valid_utf8(component)) {
        error = "archive member path component is not valid UTF-8: " + quote(component);
        return false;
    }
    if (drive_letterish(component)) {
        error = "drive-letter-like archive member component rejected: " + quote(component);
        return false;
    }
    if (component.back() == ' ' || component.back() == '.') {
        error = "archive member path component ends in a Windows-hostile space or dot: " + quote(component);
        return false;
    }
    if (windows_device_component(component)) {
        error = "Windows device name archive member component rejected: " + quote(component);
        return false;
    }
    for (const char raw : component) {
        const unsigned char c = (unsigned char)raw;
        if (c == '/' || c == '\\' || c == 0 || c < 0x20 || c == 0x7f ||
            c == '<' || c == '>' || c == ':' || c == '"' || c == '?' || c == '*' || c == '|') {
            error = "archive member path component contains an unsafe byte: " + quote(component);
            return false;
        }
    }
    return true;
}

inline bool valid_archive_path(const std::string &path, std::string &error) {
    if (path.empty() || path.size() > kMaxArchivePathBytes) {
        error = "archive member path is empty or exceeds 4096 bytes: " + quote(path);
        return false;
    }
    size_t begin = 0;
    while (begin <= path.size()) {
        const size_t slash = path.find('/', begin);
        const size_t end = slash == std::string::npos ? path.size() : slash;
        if (!valid_member_component(path.substr(begin, end - begin), error)) return false;
        if (slash == std::string::npos) return true;
        begin = slash + 1;
    }
    error = "archive member path contains an empty component";
    return false;
}

inline void put16(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back((uint8_t)v);
    out.push_back((uint8_t)(v >> 8));
}

inline void put32(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back((uint8_t)v);
    out.push_back((uint8_t)(v >> 8));
    out.push_back((uint8_t)(v >> 16));
    out.push_back((uint8_t)(v >> 24));
}

inline void put16_at(uint8_t *p, uint16_t v) noexcept {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

inline void put32_at(uint8_t *p, uint32_t v) noexcept {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

inline bool add_checked(uint64_t &sum, uint64_t value) {
    if (value > std::numeric_limits<uint64_t>::max() - sum) return false;
    sum += value;
    return true;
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
    fs::path absolute = fs::absolute(pipr_os::path_from_utf8(input), ec);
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

inline fs::path normalized_output_absolute(const std::string &input, std::string &error) {
    if (input.empty()) {
        error = "path is empty";
        return {};
    }
    if (input.find('\0') != std::string::npos) {
        error = "path contains an embedded NUL byte";
        return {};
    }
    std::error_code ec;
    fs::path absolute = fs::absolute(pipr_os::path_from_utf8(input), ec);
    if (ec) {
        error = "cannot make path absolute: " + ec.message();
        return {};
    }
    absolute = absolute.lexically_normal();
    if (absolute != absolute.root_path() && absolute.filename().empty()) {
        error = "ZIP output path must name a file leaf, not a directory spelling: " + quote(input);
        return {};
    }
    return absolute;
}

inline void dos_datetime(int64_t value, uint16_t &dos_time, uint16_t &dos_date) {
    time_t raw = (time_t)value;
    std::tm local {};
#if defined(_WIN32)
    const bool have_local = ::localtime_s(&local, &raw) == 0;
#else
    const bool have_local = ::localtime_r(&raw, &local) != nullptr;
#endif
    int year = have_local ? local.tm_year + 1900 : 1980;
    int month = have_local ? local.tm_mon + 1 : 1;
    int day = have_local ? local.tm_mday : 1;
    int hour = have_local ? local.tm_hour : 0;
    int minute = have_local ? local.tm_min : 0;
    int second = have_local ? local.tm_sec : 0;
    if (year < 1980) {
        year = 1980;
        month = 1;
        day = 1;
        hour = minute = second = 0;
    } else if (year > 2107) {
        year = 2107;
        month = 12;
        day = 31;
        hour = 23;
        minute = 59;
        second = 58;
    }
    if (second < 0) second = 0;
    dos_time = (uint16_t)((hour << 11) | (minute << 5) | (second / 2));
    dos_date = (uint16_t)(((year - 1980) << 9) | (month << 5) | day);
}

inline std::vector<uint8_t> timestamp_extra(int64_t mtime) {
    std::vector<uint8_t> out;
    if (mtime < 0 || (uint64_t)mtime > 0xffffffffull) return out;
    put16(out, 0x5455);
    put16(out, 5);
    out.push_back(1);
    put32(out, (uint32_t)mtime);
    return out;
}

inline uint32_t safe_permissions(const pipr_os::FileStat &st, bool directory) {
    uint32_t permissions = st.st_mode & 0777u;
    permissions &= 0755u;
    if (permissions == 0) permissions = directory ? 0755u : 0644u;
    if (directory && (permissions & 0100u) == 0) permissions |= 0100u;
    return permissions;
}

inline int compression_level(CompressionPreset preset) noexcept {
    switch (preset) {
        case CompressionPreset::fast: return 1;
        case CompressionPreset::smallest: return 9;
        case CompressionPreset::automatic: break;
    }
    return 6;
}

struct InputRoot {
    fs::path absolute;
    std::string absolute_utf8;
    std::string leaf;
    std::string assigned_leaf;
    pipr_os::FileStat st {};
    bool directory = false;
};

struct EntryPlan {
    fs::path host_path;
    std::string archive_path;
    pipr_os::FileStat st {};
    bool directory = false;
};

inline std::string member_name(const EntryPlan &entry) {
    return entry.directory ? entry.archive_path + "/" : entry.archive_path;
}

inline bool member_name_less(const EntryPlan &a, const EntryPlan &b) noexcept {
    return member_name(a) < member_name(b);
}

inline bool inspect_input_root(const std::string &input, InputRoot &root, std::string &error) {
    root.absolute = normalized_absolute(input, error);
    if (!error.empty()) return false;
    root.absolute_utf8 = pipr_os::path_to_utf8(root.absolute);
    if (pipr_os::lstat_path(root.absolute, root.st) != 0) {
        error = "cannot inspect input " + quote(input) + ": " + std::strerror(errno);
        return false;
    }
    if ((root.st.st_mode & S_IFMT) == S_IFLNK) {
        error = "symlink input root is refused: " + quote(input);
        return false;
    }
    if ((root.st.st_mode & S_IFMT) == S_IFDIR) {
        root.directory = true;
    } else if ((root.st.st_mode & S_IFMT) != S_IFREG) {
        error = "input root is not a regular file or directory: " + quote(input);
        return false;
    }
    root.leaf = pipr_os::path_to_utf8(root.absolute.filename());
    if (root.leaf.empty()) {
        error = "the filesystem root cannot be archived because it has no leaf name: " + quote(input);
        return false;
    }
    if (!valid_member_component(root.leaf, error)) {
        error = "unsafe input leaf for " + quote(input) + ": " + error;
        return false;
    }
    return true;
}

inline bool assign_root_leaves(std::vector<InputRoot> &roots, const WriteOptions &options, std::string &error) {
    std::vector<std::string> used;
    for (InputRoot &root : roots) {
        const bool collision = std::find(used.begin(), used.end(), root.leaf) != used.end();
        if (!collision) {
            root.assigned_leaf = root.leaf;
            used.push_back(root.leaf);
            continue;
        }
        if (options.name_collision_policy == NameCollisionPolicy::fail) {
            error = "duplicate input root leaf name: " + quote(root.leaf);
            return false;
        }
        bool assigned = false;
        for (unsigned index = 2; index < kMaxUniqueAttempts; ++index) {
            const std::string suffix = " " + std::to_string(index);
            if (root.leaf.size() + suffix.size() > kMaxLeafBytes) break;
            const std::string candidate = root.leaf + suffix;
            if (std::find(used.begin(), used.end(), candidate) == used.end()) {
                root.assigned_leaf = candidate;
                used.push_back(candidate);
                assigned = true;
                break;
            }
        }
        if (!assigned) {
            error = "cannot choose a unique ZIP member name for duplicate input root leaf: " + quote(root.leaf);
            return false;
        }
    }
    return true;
}

inline bool plan_input_roots(const std::vector<std::string> &input_paths,
                             const WriteOptions &options,
                             std::vector<InputRoot> &roots,
                             std::string &error) {
    if (input_paths.empty()) {
        error = "ZIP creation requires at least one filesystem input path";
        return false;
    }
    roots.clear();
    roots.reserve(input_paths.size());
    for (const std::string &input : input_paths) {
        InputRoot root;
        if (!inspect_input_root(input, root, error)) return false;
        roots.push_back(std::move(root));
    }
    std::sort(roots.begin(), roots.end(), [](const InputRoot &a, const InputRoot &b) {
        return a.absolute_utf8 < b.absolute_utf8;
    });
    return assign_root_leaves(roots, options, error);
}

inline bool scan_directory_tree(const fs::path &host_dir,
                                const std::string &archive_dir,
                                std::vector<EntryPlan> &entries,
                                uint64_t &total_bytes,
                                const WriteOptions &options,
                                std::string &error) {
    std::error_code ec;
    fs::directory_iterator it(host_dir, ec);
    if (ec) {
        error = "cannot scan input directory " + quote(pipr_os::path_to_utf8(host_dir)) + ": " + ec.message();
        return false;
    }
    struct Child {
        fs::path host;
        std::string name;
    };
    std::vector<Child> children;
    for (const fs::directory_entry &item : it) {
        Child child;
        child.host = item.path();
        child.name = pipr_os::path_to_utf8(item.path().filename());
        if (!valid_member_component(child.name, error)) {
            error = "unsafe input filename below " + quote(pipr_os::path_to_utf8(host_dir)) + ": " + error;
            return false;
        }
        children.push_back(std::move(child));
    }
    if (ec) {
        error = "cannot finish scanning input directory " + quote(pipr_os::path_to_utf8(host_dir)) + ": " + ec.message();
        return false;
    }
    std::sort(children.begin(), children.end(), [](const Child &a, const Child &b) {
        return a.name < b.name;
    });

    for (const Child &child : children) {
        pipr_os::FileStat st {};
        if (pipr_os::lstat_path(child.host, st) != 0) {
            error = "cannot inspect input " + quote(pipr_os::path_to_utf8(child.host)) + ": " + std::strerror(errno);
            return false;
        }
        const uint32_t type = st.st_mode & S_IFMT;
        if (type == S_IFLNK) {
            error = "symlink input is refused: " + quote(pipr_os::path_to_utf8(child.host));
            return false;
        }
        const std::string archive_path = archive_dir + "/" + child.name;
        if (!valid_archive_path(archive_path, error)) return false;
        if (type == S_IFDIR) {
            entries.push_back(EntryPlan{child.host, archive_path, st, true});
            if (!scan_directory_tree(child.host, archive_path, entries, total_bytes, options, error)) return false;
        } else if (type == S_IFREG) {
            if (st.st_size > options.max_file_bytes || st.st_size > kZip32MaxFieldValue) {
                error = "input file exceeds the configured/ZIP32 single-file limit: " +
                        quote(pipr_os::path_to_utf8(child.host));
                return false;
            }
            if (!add_checked(total_bytes, st.st_size)) {
                error = "total uncompressed input size overflows accounting";
                return false;
            }
            if (options.max_total_uncompressed_bytes != 0 && total_bytes > options.max_total_uncompressed_bytes) {
                error = "total uncompressed input size exceeds the configured resource limit";
                return false;
            }
            entries.push_back(EntryPlan{child.host, archive_path, st, false});
        } else {
            error = "input is not a regular file or directory: " + quote(pipr_os::path_to_utf8(child.host));
            return false;
        }
        if (entries.size() > options.max_entries || entries.size() > kZip32MaxEntries) {
            error = "input entry count exceeds the configured/ZIP32 entry limit";
            return false;
        }
    }
    return true;
}

inline bool scan_inputs(const std::vector<InputRoot> &roots,
                        const WriteOptions &options,
                        std::vector<EntryPlan> &entries,
                        uint64_t &total_bytes,
                        std::string &error) {
    entries.clear();
    total_bytes = 0;
    for (const InputRoot &root : roots) {
        if (!valid_archive_path(root.assigned_leaf, error)) return false;
        if (!root.directory && (root.st.st_size > options.max_file_bytes || root.st.st_size > kZip32MaxFieldValue)) {
            error = "input file exceeds the configured/ZIP32 single-file limit: " + quote(root.absolute_utf8);
            return false;
        }
        if (!root.directory) {
            if (!add_checked(total_bytes, root.st.st_size)) {
                error = "total uncompressed input size overflows accounting";
                return false;
            }
            if (options.max_total_uncompressed_bytes != 0 && total_bytes > options.max_total_uncompressed_bytes) {
                error = "total uncompressed input size exceeds the configured resource limit";
                return false;
            }
        }
        entries.push_back(EntryPlan{root.absolute, root.assigned_leaf, root.st, root.directory});
        if (root.directory &&
            !scan_directory_tree(root.absolute, root.assigned_leaf, entries, total_bytes, options, error)) return false;
        if (entries.size() > options.max_entries || entries.size() > kZip32MaxEntries) {
            error = "input entry count exceeds the configured/ZIP32 entry limit";
            return false;
        }
    }
    std::sort(entries.begin(), entries.end(), member_name_less);
    for (size_t i = 1; i < entries.size(); ++i) {
        if (entries[i - 1].archive_path == entries[i].archive_path &&
            entries[i - 1].directory == entries[i].directory) {
            error = "duplicate ZIP member path: " + quote(entries[i].archive_path);
            return false;
        }
    }
    return true;
}

inline bool path_is_within(const fs::path &child, const fs::path &ancestor) {
    const fs::path relative = child.lexically_relative(ancestor);
    if (relative.empty()) return true;
    for (const fs::path &part : relative) {
        if (part == "..") return false;
        return true;
    }
    return false;
}

inline bool reject_output_input_collisions(const std::vector<InputRoot> &roots,
                                           const fs::path &output,
                                           std::string &error) {
    for (const InputRoot &root : roots) {
        if (root.directory) {
            if (path_is_within(output, root.absolute)) {
                error = "ZIP output path is inside an input directory: " + quote(pipr_os::path_to_utf8(output));
                return false;
            }
        } else if (output == root.absolute) {
            error = "ZIP output path is the same object as an input file: " + quote(pipr_os::path_to_utf8(output));
            return false;
        }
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
        if (fd_ >= 0) pipr_os::close_fd(fd_);
        fd_ = next;
    }
private:
    int fd_ = -1;
};

class OutputFile {
public:
    OutputFile(int fd, uint64_t &offset) : fd_(fd), offset_(offset) {}

    bool write(const uint8_t *data, size_t size, std::string &error) {
        size_t done = 0;
        while (done < size) {
            const pipr_os::io_ssize_t count = pipr_os::write_fd(fd_, data + done, size - done);
            if (count < 0) {
                if (errno == EINTR) continue;
                error = std::string("cannot write ZIP output: ") + std::strerror(errno);
                return false;
            }
            if (count == 0) {
                error = "cannot write ZIP output: zero-length write";
                return false;
            }
            done += (size_t)count;
        }
        if (!add_checked(offset_, (uint64_t)size)) {
            error = "ZIP output offset exceeds 64-bit accounting";
            return false;
        }
        return true;
    }

    bool write(const std::vector<uint8_t> &bytes, std::string &error) {
        return bytes.empty() || write(bytes.data(), bytes.size(), error);
    }

private:
    int fd_ = -1;
    uint64_t &offset_;
};

struct CentralRecord {
    std::string name;
    uint64_t local_offset = 0;
    uint64_t compressed_size = 0;
    uint64_t uncompressed_size = 0;
    uint32_t crc = 0;
    uint32_t external_attributes = 0;
    uint16_t dos_time = 0;
    uint16_t dos_date = 0;
    uint16_t method = kMethodDeflate;
    int64_t mtime_sec = 0;
    bool directory = false;
};

inline void append_timestamp_extra(std::vector<uint8_t> &out, int64_t mtime) {
    const std::vector<uint8_t> extra = timestamp_extra(mtime);
    out.insert(out.end(), extra.begin(), extra.end());
}

inline std::vector<uint8_t> local_header(const CentralRecord &record, uint16_t extra_size) {
    std::vector<uint8_t> out;
    put32(out, 0x04034b50u);
    put16(out, record.directory ? kVersionStore : kVersionDeflate);
    put16(out, kFlagUtf8);
    put16(out, record.method);
    put16(out, record.dos_time);
    put16(out, record.dos_date);
    put32(out, record.crc);
    put32(out, (uint32_t)record.compressed_size);
    put32(out, (uint32_t)record.uncompressed_size);
    put16(out, (uint16_t)record.name.size());
    put16(out, extra_size);
    return out;
}

inline std::vector<uint8_t> central_header(const CentralRecord &record, uint16_t extra_size) {
    std::vector<uint8_t> out;
    put32(out, 0x02014b50u);
    put16(out, kUnixCreatorVersion);
    put16(out, record.directory ? kVersionStore : kVersionDeflate);
    put16(out, kFlagUtf8);
    put16(out, record.method);
    put16(out, record.dos_time);
    put16(out, record.dos_date);
    put32(out, record.crc);
    put32(out, (uint32_t)record.compressed_size);
    put32(out, (uint32_t)record.uncompressed_size);
    put16(out, (uint16_t)record.name.size());
    put16(out, extra_size);
    put16(out, 0);
    put16(out, 0);
    put16(out, 0);
    put32(out, record.external_attributes);
    put32(out, (uint32_t)record.local_offset);
    return out;
}

inline bool stat_changed_for_write(const pipr_os::FileStat &before, const pipr_os::FileStat &after) noexcept {
    return before.st_mode != after.st_mode || before.st_size != after.st_size ||
           before.mtime_sec != after.mtime_sec || before.mtime_nsec != after.mtime_nsec ||
           before.ctime_sec != after.ctime_sec || before.ctime_nsec != after.ctime_nsec;
}

inline bool read_file_for_zip(const EntryPlan &entry,
                              const WriteOptions &options,
                              uint64_t total_bytes,
                              uint64_t &progress_completed,
                              std::vector<uint8_t> &data,
                              uint32_t &crc,
                              std::string &error) {
    data.clear();
    crc = 0;
    const int raw = pipr_os::open_path(entry.host_path, O_RDONLY);
    if (raw < 0) {
        error = "cannot open input file " + quote(pipr_os::path_to_utf8(entry.host_path)) + ": " + std::strerror(errno);
        return false;
    }
    UniqueFd input(raw);
    pipr_os::FileStat before {};
    if (pipr_os::fstat_fd(input.get(), before) != 0) {
        error = "cannot inspect input file while reading " + quote(pipr_os::path_to_utf8(entry.host_path)) + ": " +
                std::strerror(errno);
        return false;
    }
    if ((before.st_mode & S_IFMT) != S_IFREG) {
        error = "input file changed type while archive was being written: " +
                quote(pipr_os::path_to_utf8(entry.host_path));
        return false;
    }
    data.reserve((size_t)std::min<uint64_t>(before.st_size, 16ull << 20));
    nctr::Crc32 running;
    std::array<uint8_t, kCopyBufferBytes> buffer {};
    uint64_t size = 0;
    while (true) {
        const pipr_os::io_ssize_t count = pipr_os::read_fd(input.get(), buffer.data(), buffer.size());
        if (count < 0) {
            if (errno == EINTR) continue;
            error = "cannot read input file " + quote(pipr_os::path_to_utf8(entry.host_path)) + ": " + std::strerror(errno);
            return false;
        }
        if (count == 0) break;
        running.add(buffer.data(), (size_t)count);
        data.insert(data.end(), buffer.data(), buffer.data() + count);
        if (!add_checked(size, (uint64_t)count)) {
            error = "uncompressed file size overflows accounting";
            return false;
        }
        if (size > options.max_file_bytes || size > kZip32MaxFieldValue) {
            error = "input file exceeds the configured/ZIP32 single-file limit while reading: " +
                    quote(pipr_os::path_to_utf8(entry.host_path));
            return false;
        }
        if (options.progress) {
            progress_completed += (uint64_t)count;
            options.progress(progress_completed, total_bytes);
        }
    }
    if (size != before.st_size || size != entry.st.st_size) {
        error = "input file size changed while reading: " + quote(pipr_os::path_to_utf8(entry.host_path));
        return false;
    }
    pipr_os::FileStat after {};
    if (pipr_os::fstat_fd(input.get(), after) != 0) {
        error = "cannot re-inspect input file after reading " + quote(pipr_os::path_to_utf8(entry.host_path)) + ": " +
                std::strerror(errno);
        return false;
    }
    if (stat_changed_for_write(before, after)) {
        error = "input file changed while archive was being written: " + quote(pipr_os::path_to_utf8(entry.host_path));
        return false;
    }
    crc = running.finish();
    return true;
}

inline bool write_entry(OutputFile &output,
                        const EntryPlan &entry,
                        const WriteOptions &options,
                        uint64_t total_bytes,
                        uint64_t &progress_completed,
                        uint64_t &offset,
                        CentralRecord &record,
                        uint64_t &total_compressed,
                        std::string &error) {
    record = CentralRecord();
    record.name = member_name(entry);
    if (record.name.size() > 0xffffu) {
        error = "ZIP member name exceeds the format field limit: " + quote(record.name);
        return false;
    }
    record.directory = entry.directory;
    record.mtime_sec = entry.st.mtime_sec;
    record.method = entry.directory ? kMethodStore : kMethodDeflate;
    record.local_offset = offset;
    dos_datetime(entry.st.mtime_sec, record.dos_time, record.dos_date);
    const uint32_t permissions = safe_permissions(entry.st, entry.directory);
    record.external_attributes = ((entry.directory ? 0040000u : 0100000u) | permissions) << 16;
    if (entry.directory) {
        record.external_attributes |= 0x10u;
    }

    std::vector<uint8_t> compressed;
    if (!entry.directory) {
        record.uncompressed_size = entry.st.st_size;
        if (!read_file_for_zip(entry, options, total_bytes, progress_completed, compressed, record.crc, error)) return false;
        try {
            compressed = nctr::zdeflate::deflate_exact(compressed.data(), compressed.size(),
                                                       compression_level(options.compression), 8, 0);
        } catch (const std::exception &exception) {
            error = std::string("pure C++ ZIP deflate failed: ") + exception.what();
            return false;
        }
        if (compressed.size() > kZip32MaxFieldValue) {
            error = "compressed file size exceeds the ZIP32 limit: " + quote(record.name);
            return false;
        }
        record.compressed_size = compressed.size();
        if (!add_checked(total_compressed, record.compressed_size)) {
            error = "archive compressed byte accounting overflows";
            return false;
        }
    }

    std::vector<uint8_t> extra;
    append_timestamp_extra(extra, entry.st.mtime_sec);
    if (extra.size() > 0xffffu) {
        error = "ZIP extra field exceeds the format field limit";
        return false;
    }
    const std::vector<uint8_t> local = local_header(record, (uint16_t)extra.size());
    if (!output.write(local, error) ||
        !output.write((const uint8_t *)record.name.data(), record.name.size(), error) ||
        !output.write(extra, error) ||
        !output.write(compressed, error)) return false;
    return true;
}

inline bool write_central_directory(OutputFile &output,
                                    const std::vector<CentralRecord> &central,
                                    uint64_t &offset,
                                    std::string &error) {
    const uint64_t central_offset = offset;
    for (const CentralRecord &record : central) {
        std::vector<uint8_t> extra;
        append_timestamp_extra(extra, record.mtime_sec);
        if (extra.size() > 0xffffu) {
            error = "ZIP central extra field exceeds the format field limit";
            return false;
        }
        const std::vector<uint8_t> header = central_header(record, (uint16_t)extra.size());
        if (!output.write(header, error) ||
            !output.write((const uint8_t *)record.name.data(), record.name.size(), error) ||
            !output.write(extra, error)) return false;
    }
    if (offset < central_offset || offset - central_offset > kZip32MaxFieldValue) {
        error = "ZIP central directory exceeds the ZIP32 limit";
        return false;
    }
    const uint64_t central_size = offset - central_offset;
    if (central_offset > kZip32MaxFieldValue || central_size > kZip32MaxFieldValue ||
        central.size() > kZip32MaxEntries) {
        error = "ZIP output exceeds the ZIP32 format limit";
        return false;
    }
    std::vector<uint8_t> eocd;
    put32(eocd, 0x06054b50u);
    put16(eocd, 0);
    put16(eocd, 0);
    put16(eocd, (uint16_t)central.size());
    put16(eocd, (uint16_t)central.size());
    put32(eocd, (uint32_t)central_size);
    put32(eocd, (uint32_t)central_offset);
    put16(eocd, 0);
    return output.write(eocd, error);
}

inline WriteResult write_impl(const std::vector<std::string> &input_paths,
                              const std::string &zip_path,
                              const WriteOptions &options) {
    WriteResult result;
    std::vector<InputRoot> roots;
    if (!plan_input_roots(input_paths, options, roots, result.error)) return result;

    std::string path_error;
    const fs::path output_absolute = normalized_output_absolute(zip_path, path_error);
    if (!path_error.empty()) {
        result.error = path_error;
        return result;
    }
    const fs::path parent = output_absolute.parent_path();
    const std::string output_leaf = pipr_os::path_to_utf8(output_absolute.filename());
    if (output_leaf.empty()) {
        result.error = "ZIP output path must name a file leaf: " + quote(zip_path);
        return result;
    }
    pipr_os::FileStat output_stat {};
    const bool output_exists = pipr_os::lstat_path(output_absolute, output_stat) == 0;
    if (output_exists) {
        const uint32_t type = output_stat.st_mode & S_IFMT;
        if (type == S_IFDIR) {
            result.error = "ZIP output destination is a directory: " + quote(zip_path);
            return result;
        }
        if (!options.overwrite_output) {
            result.error = "ZIP output destination already exists: " + quote(zip_path);
            return result;
        }
        if (type != S_IFREG && type != S_IFLNK) {
            result.error = "refusing to replace special ZIP output destination: " + quote(zip_path);
            return result;
        }
    } else if (errno != ENOENT) {
        result.error = "cannot inspect ZIP output destination " + quote(zip_path) + ": " + std::strerror(errno);
        return result;
    }
    if (!reject_output_input_collisions(roots, output_absolute, result.error)) return result;

    std::vector<EntryPlan> entries;
    uint64_t total_bytes = 0;
    if (!scan_inputs(roots, options, entries, total_bytes, result.error)) return result;

    fs::path temp_path;
    const fs::path pattern = parent / ".pipr-zipwrite-XXXXXX";
    const int temp_raw = pipr_os::create_temp_file(pattern, temp_path);
    if (temp_raw < 0) {
        result.error = "cannot create temporary ZIP output in " + quote(pipr_os::path_to_utf8(parent)) + ": " +
                       std::strerror(errno);
        return result;
    }
    UniqueFd output_fd(temp_raw);
    bool temp_active = true;
    auto cleanup_temp = [&]() {
        if (temp_active) pipr_os::unlink_path(temp_path);
    };

    uint64_t offset = 0;
    OutputFile output(output_fd.get(), offset);
    std::vector<CentralRecord> central;
    central.reserve(entries.size());
    uint64_t progress_completed = 0;
    uint64_t total_compressed = 0;
    uint64_t total_uncompressed = 0;
    uint64_t files = 0;
    uint64_t directories = 0;

    for (const EntryPlan &entry : entries) {
        CentralRecord record;
        if (!write_entry(output, entry, options, total_bytes, progress_completed, offset,
                         record, total_compressed, result.error)) {
            cleanup_temp();
            return result;
        }
        if (record.directory) ++directories;
        else {
            ++files;
            if (!add_checked(total_uncompressed, record.uncompressed_size)) {
                result.error = "archive uncompressed byte accounting overflows";
                cleanup_temp();
                return result;
            }
        }
        central.push_back(std::move(record));
    }
    if (!write_central_directory(output, central, offset, result.error)) {
        cleanup_temp();
        return result;
    }
    if (offset > kZip32MaxFieldValue) {
        result.error = "ZIP output exceeds the ZIP32 format limit";
        cleanup_temp();
        return result;
    }
    if (pipr_os::fsync_fd(output_fd.get()) != 0) {
        result.error = std::string("cannot flush temporary ZIP output: ") + std::strerror(errno);
        cleanup_temp();
        return result;
    }
    output_fd.reset();
    if (pipr_os::install_file_rename(temp_path, output_absolute, options.overwrite_output) != 0) {
        if (!options.overwrite_output && errno == EEXIST) {
            result.error = "ZIP output destination already exists: " + quote(zip_path);
        } else {
            result.error = "cannot atomically install ZIP output " + quote(zip_path) + ": " + std::strerror(errno);
        }
        cleanup_temp();
        return result;
    }
    temp_active = false;

    result.ok = true;
    result.output_path = pipr_os::path_to_utf8(output_absolute);
    result.entries = (uint64_t)entries.size();
    result.files = files;
    result.directories = directories;
    result.uncompressed_bytes = total_uncompressed;
    result.compressed_file_bytes = total_compressed;
    result.output_bytes = offset;
    return result;
}

}  // namespace detail

inline WriteResult write(const std::vector<std::string> &input_paths,
                         const std::string &zip_path,
                         const WriteOptions &options) {
    try {
        return detail::write_impl(input_paths, zip_path, options);
    } catch (const std::exception &exception) {
        WriteResult result;
        result.error = std::string("ZIP writing failed due to an internal exception: ") + exception.what();
        return result;
    } catch (...) {
        WriteResult result;
        result.error = "ZIP writing failed due to an unknown internal exception";
        return result;
    }
}

inline WriteResult write(std::initializer_list<std::string> input_paths,
                         const std::string &zip_path,
                         const WriteOptions &options) {
    return write(std::vector<std::string>(input_paths), zip_path, options);
}

inline WriteResult write(const std::string &input_path,
                         const std::string &zip_path,
                         const WriteOptions &options) {
    return write(std::vector<std::string>{input_path}, zip_path, options);
}

inline WriteResult write_zip(const std::vector<std::string> &input_paths,
                             const std::string &zip_path,
                             const WriteOptions &options) {
    return write(input_paths, zip_path, options);
}

inline WriteResult write_zip(std::initializer_list<std::string> input_paths,
                             const std::string &zip_path,
                             const WriteOptions &options) {
    return write(input_paths, zip_path, options);
}

inline WriteResult write_zip(const std::string &input_path,
                             const std::string &zip_path,
                             const WriteOptions &options) {
    return write(input_path, zip_path, options);
}

}  // namespace pipr_zip_write
