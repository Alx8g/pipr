#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include <conio.h>
#include <direct.h>
#include <io.h>
#include <wchar.h>
#else
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/stdio.h>
#endif
#endif

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0
#endif
#ifndef O_ACCMODE
#define O_ACCMODE (O_RDONLY | O_WRONLY | O_RDWR)
#endif
#ifndef AT_SYMLINK_NOFOLLOW
#define AT_SYMLINK_NOFOLLOW 0
#endif
#ifndef S_IFMT
#define S_IFMT 0170000
#endif
#ifndef S_IFLNK
#define S_IFLNK 0120000
#endif
#ifndef S_ISLNK
#define S_ISLNK(mode) (((mode) & S_IFMT) == S_IFLNK)
#endif
#ifndef ELOOP
#define ELOOP 62
#endif
#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#endif
#ifndef STDOUT_FILENO
#define STDOUT_FILENO 1
#endif
#ifndef STDERR_FILENO
#define STDERR_FILENO 2
#endif

namespace pipr_os {

namespace fs = std::filesystem;

using io_ssize_t = std::ptrdiff_t;

// A normalized large-file-safe stat snapshot.  On Windows the CRT's POSIX
// struct stat can still use a 32-bit st_size depending on compile-time ABI
// selection, so all product code uses this 64-bit shape instead.
struct FileStat {
    uint32_t st_mode = 0;
    uint64_t st_size = 0;
    uint64_t st_ino = 0;
    uint64_t st_dev = 0;
    int64_t atime_sec = 0;
    int64_t mtime_sec = 0;
    int64_t ctime_sec = 0;
    uint32_t atime_nsec = 0;
    uint32_t mtime_nsec = 0;
    uint32_t ctime_nsec = 0;
};

static_assert(sizeof(((FileStat *)nullptr)->st_size) >= 8, "file sizes must be 64-bit");

inline std::string path_to_utf8(const fs::path &path) {
#if defined(_WIN32)
    const std::u8string u = path.u8string();
    std::string out;
    out.reserve(u.size());
    for (char8_t c : u) out.push_back((char)c);
    return out;
#else
    return path.string();
#endif
}

inline fs::path path_from_utf8(const std::string_view &text) {
#if defined(_WIN32)
    std::u8string u;
    u.reserve(text.size());
    for (char c : text) u.push_back((char8_t)c);
    return fs::path(u);
#else
    return fs::path(std::string(text));
#endif
}

inline bool configure_binary_stdio(std::string &error) {
#if defined(_WIN32)
    if (::_setmode(::_fileno(stdin), O_BINARY) < 0) {
        error = "cannot switch stdin to binary mode";
        return false;
    }
    if (::_setmode(::_fileno(stdout), O_BINARY) < 0) {
        error = "cannot switch stdout to binary mode";
        return false;
    }
    if (::_setmode(::_fileno(stderr), O_BINARY) < 0) {
        error = "cannot switch stderr to binary mode";
        return false;
    }
#else
    (void)error;
#endif
    return true;
}

#if defined(_WIN32)
inline int errno_from_win32(DWORD error) noexcept {
    switch (error) {
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND:
            return ENOENT;
        case ERROR_ACCESS_DENIED:
        case ERROR_SHARING_VIOLATION:
        case ERROR_LOCK_VIOLATION:
            return EACCES;
        case ERROR_FILE_EXISTS:
        case ERROR_ALREADY_EXISTS:
            return EEXIST;
        case ERROR_INVALID_NAME:
        case ERROR_INVALID_PARAMETER:
        case ERROR_FILENAME_EXCED_RANGE:
            return EINVAL;
        case ERROR_NOT_ENOUGH_MEMORY:
        case ERROR_OUTOFMEMORY:
            return ENOMEM;
        case ERROR_DISK_FULL:
            return ENOSPC;
        case ERROR_REPARSE:
        case ERROR_CANT_RESOLVE_FILENAME:
            return ELOOP;
        default:
            return EIO;
    }
}
#endif

#if defined(_WIN32)
inline constexpr uint64_t kFiletimeTicksPerSecond = 10000000ull;
inline constexpr uint64_t kFiletimeUnixEpochSeconds = 11644473600ull;

inline uint64_t join_u32s(DWORD high, DWORD low) noexcept {
    return ((uint64_t)high << 32) | (uint64_t)low;
}

inline void filetime_to_unix(const FILETIME &time, int64_t &sec, uint32_t &nsec) noexcept {
    const uint64_t ticks = join_u32s(time.dwHighDateTime, time.dwLowDateTime);
    const uint64_t unix_ticks = ticks >= kFiletimeUnixEpochSeconds * kFiletimeTicksPerSecond
        ? ticks - kFiletimeUnixEpochSeconds * kFiletimeTicksPerSecond
        : 0;
    sec = (int64_t)(unix_ticks / kFiletimeTicksPerSecond);
    nsec = (uint32_t)(unix_ticks % kFiletimeTicksPerSecond) * 100u;
}

inline bool filetime_from_unix(int64_t sec, uint32_t nsec, FILETIME &out) noexcept {
    if (sec < -(int64_t)kFiletimeUnixEpochSeconds || nsec >= 1000000000u) return false;
    const int64_t unix_ticks = (int64_t)sec * (int64_t)kFiletimeTicksPerSecond + (int64_t)(nsec / 100u);
    const int64_t ticks = unix_ticks + (int64_t)(kFiletimeUnixEpochSeconds * kFiletimeTicksPerSecond);
    if (ticks < 0) return false;
    out.dwLowDateTime = (DWORD)((uint64_t)ticks & 0xffffffffu);
    out.dwHighDateTime = (DWORD)((uint64_t)ticks >> 32);
    return true;
}

inline uint32_t mode_from_attributes(DWORD attributes) noexcept {
    uint32_t mode = (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ? (uint32_t)(S_IFDIR | 0755)
                                                                 : (uint32_t)(S_IFREG | 0644);
    if ((attributes & FILE_ATTRIBUTE_READONLY) != 0) mode &= ~(uint32_t)0222;
    return mode;
}

inline void fill_stat_from_times(FileStat &out, const FILETIME &created,
                                 const FILETIME &accessed, const FILETIME &modified) noexcept {
    filetime_to_unix(created, out.ctime_sec, out.ctime_nsec);
    filetime_to_unix(accessed, out.atime_sec, out.atime_nsec);
    filetime_to_unix(modified, out.mtime_sec, out.mtime_nsec);
}

inline HANDLE open_windows_handle_nofollow(const fs::path &path, DWORD desired_access,
                                           DWORD creation_disposition) noexcept {
    HANDLE handle = ::CreateFileW(path.c_str(), desired_access,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, creation_disposition,
                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_BACKUP_SEMANTICS |
                                      FILE_FLAG_OPEN_REPARSE_POINT,
                                  nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        errno = errno_from_win32(::GetLastError());
        return INVALID_HANDLE_VALUE;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (::GetFileInformationByHandle(handle, &info) == 0) {
        errno = errno_from_win32(::GetLastError());
        ::CloseHandle(handle);
        return INVALID_HANDLE_VALUE;
    }
    if ((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        ::CloseHandle(handle);
        errno = ELOOP;
        return INVALID_HANDLE_VALUE;
    }
    return handle;
}
#else
inline void fill_posix_file_stat(FileStat &out, const struct stat &st) noexcept {
    out.st_mode = (uint32_t)st.st_mode;
    out.st_size = (uint64_t)st.st_size;
    out.st_ino = (uint64_t)st.st_ino;
    out.st_dev = (uint64_t)st.st_dev;
#if defined(__APPLE__)
    out.atime_sec = (int64_t)st.st_atimespec.tv_sec;
    out.mtime_sec = (int64_t)st.st_mtimespec.tv_sec;
    out.ctime_sec = (int64_t)st.st_ctimespec.tv_sec;
    out.atime_nsec = (uint32_t)st.st_atimespec.tv_nsec;
    out.mtime_nsec = (uint32_t)st.st_mtimespec.tv_nsec;
    out.ctime_nsec = (uint32_t)st.st_ctimespec.tv_nsec;
#else
    out.atime_sec = (int64_t)st.st_atim.tv_sec;
    out.mtime_sec = (int64_t)st.st_mtim.tv_sec;
    out.ctime_sec = (int64_t)st.st_ctim.tv_sec;
    out.atime_nsec = (uint32_t)st.st_atim.tv_nsec;
    out.mtime_nsec = (uint32_t)st.st_mtim.tv_nsec;
    out.ctime_nsec = (uint32_t)st.st_ctim.tv_nsec;
#endif
}
#endif

inline int fstat_fd(int fd, FileStat &out) {
    out = FileStat();
#if defined(_WIN32)
    HANDLE handle = (HANDLE)::_get_osfhandle(fd);
    if (handle == INVALID_HANDLE_VALUE || handle == nullptr) {
        errno = EBADF;
        return -1;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (::GetFileInformationByHandle(handle, &info) == 0) {
        errno = errno_from_win32(::GetLastError());
        return -1;
    }
    out.st_mode = mode_from_attributes(info.dwFileAttributes);
    out.st_size = join_u32s(info.nFileSizeHigh, info.nFileSizeLow);
    out.st_ino = join_u32s(info.nFileIndexHigh, info.nFileIndexLow);
    out.st_dev = (uint64_t)info.dwVolumeSerialNumber;
    fill_stat_from_times(out, info.ftCreationTime, info.ftLastAccessTime, info.ftLastWriteTime);
    return 0;
#else
    struct stat st {};
    const int rc = ::fstat(fd, &st);
    if (rc == 0) fill_posix_file_stat(out, st);
    return rc;
#endif
}

inline int lstat_path(const fs::path &path, FileStat &out) {
    out = FileStat();
#if defined(_WIN32)
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (::GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &data) == 0) {
        errno = errno_from_win32(::GetLastError());
        return -1;
    }
    if ((data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        out.st_mode = (uint32_t)(S_IFLNK | 0777);
    } else {
        out.st_mode = mode_from_attributes(data.dwFileAttributes);
    }
    out.st_size = join_u32s(data.nFileSizeHigh, data.nFileSizeLow);
    fill_stat_from_times(out, data.ftCreationTime, data.ftLastAccessTime, data.ftLastWriteTime);
    return 0;
#else
    struct stat st {};
    const int rc = ::lstat(path.c_str(), &st);
    if (rc == 0) fill_posix_file_stat(out, st);
    return rc;
#endif
}

inline int open_path(const fs::path &path, int flags) {
#if defined(_WIN32)
    DWORD access = GENERIC_READ;
    if ((flags & O_ACCMODE) == O_WRONLY) access = GENERIC_WRITE;
    else if ((flags & O_ACCMODE) == O_RDWR) access = GENERIC_READ | GENERIC_WRITE;
    DWORD creation = OPEN_EXISTING;
    if ((flags & (O_CREAT | O_EXCL)) == (O_CREAT | O_EXCL)) creation = CREATE_NEW;
    else if ((flags & (O_CREAT | O_TRUNC)) == (O_CREAT | O_TRUNC)) creation = CREATE_ALWAYS;
    else if ((flags & O_CREAT) != 0) creation = OPEN_ALWAYS;
    else if ((flags & O_TRUNC) != 0) creation = TRUNCATE_EXISTING;
    HANDLE handle = open_windows_handle_nofollow(path, access, creation);
    if (handle == INVALID_HANDLE_VALUE) return -1;
    int osf_flags = 0;
    if ((flags & O_ACCMODE) == O_WRONLY) osf_flags = _O_WRONLY;
    else if ((flags & O_ACCMODE) == O_RDWR) osf_flags = _O_RDWR;
    else osf_flags = _O_RDONLY;
    if ((flags & O_APPEND) != 0) osf_flags |= _O_APPEND;
    osf_flags |= _O_BINARY;
    const int fd = ::_open_osfhandle((intptr_t)handle, osf_flags);
    if (fd < 0) {
        const int saved = errno;
        ::CloseHandle(handle);
        errno = saved;
        return -1;
    }
    return fd;
#else
    return ::open(path.c_str(), flags);
#endif
}

inline int open_path(const fs::path &path, int flags, mode_t mode) {
#if defined(_WIN32)
    (void)mode;
    return open_path(path, flags);
#else
    return ::open(path.c_str(), flags, mode);
#endif
}

inline int open_cpath(const char *path, int flags) {
#if defined(_WIN32)
    return ::_open(path, flags | O_BINARY);
#else
    return ::open(path, flags);
#endif
}

inline int create_temp_file(const fs::path &pattern, fs::path &created) {
#if defined(_WIN32)
    const std::wstring wide = pattern.wstring();
    std::vector<wchar_t> mutable_pattern(wide.begin(), wide.end());
    mutable_pattern.push_back(L'\0');
    if (::_wmktemp_s(mutable_pattern.data(), mutable_pattern.size()) != 0) return -1;
    created = fs::path(mutable_pattern.data());
    return open_path(created, O_WRONLY | O_CREAT | O_EXCL | O_BINARY, 0600);
#else
    const std::string narrow = pattern.string();
    std::vector<char> mutable_pattern(narrow.begin(), narrow.end());
    mutable_pattern.push_back('\0');
    const int fd = ::mkstemp(mutable_pattern.data());
    if (fd >= 0) created = fs::path(mutable_pattern.data());
    return fd;
#endif
}

inline int close_fd(int fd) {
#if defined(_WIN32)
    return ::_close(fd);
#else
    return ::close(fd);
#endif
}

inline io_ssize_t read_fd(int fd, void *data, size_t size) {
    const size_t amount = std::min(size, (size_t)1024 * 1024);
#if defined(_WIN32)
    return (io_ssize_t)::_read(fd, data, (unsigned int)amount);
#else
    return (io_ssize_t)::read(fd, data, amount);
#endif
}

inline io_ssize_t write_fd(int fd, const void *data, size_t size) {
    const size_t amount = std::min(size, (size_t)1024 * 1024);
#if defined(_WIN32)
    return (io_ssize_t)::_write(fd, data, (unsigned int)amount);
#else
    return (io_ssize_t)::write(fd, data, amount);
#endif
}

inline int dup_fd(int fd) {
#if defined(_WIN32)
    return ::_dup(fd);
#else
    return ::dup(fd);
#endif
}

inline int dup2_fd(int from, int to) {
#if defined(_WIN32)
    return ::_dup2(from, to);
#else
    return ::dup2(from, to);
#endif
}

inline bool isatty_fd(int fd) {
#if defined(_WIN32)
    return ::_isatty(fd) != 0;
#else
    return ::isatty(fd) != 0;
#endif
}

inline int mkdir_path(const fs::path &path, mode_t mode) {
#if defined(_WIN32)
    (void)mode;
    return ::_wmkdir(path.c_str());
#else
    return ::mkdir(path.c_str(), mode);
#endif
}

#if defined(_WIN32)
inline bool set_readonly_from_handle(HANDLE handle, bool readonly, int &error_out) {
#if defined(_WIN32)
    FILE_BASIC_INFO info{};
    if (::GetFileInformationByHandleEx(handle, FileBasicInfo, &info, (DWORD)sizeof(info)) == 0) {
        error_out = errno_from_win32(::GetLastError());
        return false;
    }
    if (readonly) info.FileAttributes |= FILE_ATTRIBUTE_READONLY;
    else info.FileAttributes &= ~FILE_ATTRIBUTE_READONLY;
    if (::SetFileInformationByHandle(handle, FileBasicInfo, &info, (DWORD)sizeof(info)) == 0) {
        error_out = errno_from_win32(::GetLastError());
        return false;
    }
#else
    (void)handle;
    (void)readonly;
    (void)error_out;
#endif
    return true;
}
#endif

inline int chmod_path(const fs::path &path, mode_t mode) {
#if defined(_WIN32)
    HANDLE handle = open_windows_handle_nofollow(path, FILE_WRITE_ATTRIBUTES, OPEN_EXISTING);
    if (handle == INVALID_HANDLE_VALUE) return -1;
    int error = 0;
    const bool ok = set_readonly_from_handle(handle, (mode & 0222) == 0, error);
    ::CloseHandle(handle);
    if (!ok) {
        errno = error;
        return -1;
    }
    return 0;
#else
    return ::chmod(path.c_str(), mode);
#endif
}

inline int fchmod_fd(int fd, mode_t mode) {
#if defined(_WIN32)
    HANDLE handle = (HANDLE)::_get_osfhandle(fd);
    if (handle == INVALID_HANDLE_VALUE || handle == nullptr) {
        errno = EBADF;
        return -1;
    }
    int error = 0;
    if (!set_readonly_from_handle(handle, (mode & 0222) == 0, error)) {
        errno = error;
        return -1;
    }
    return 0;
#else
    return ::fchmod(fd, mode);
#endif
}

inline int unlink_path(const fs::path &path) {
#if defined(_WIN32)
    return ::_wunlink(path.c_str());
#else
    return ::unlink(path.c_str());
#endif
}

inline int unlink_cpath(const char *path) {
#if defined(_WIN32)
    return ::_unlink(path);
#else
    return ::unlink(path);
#endif
}

inline int rename_path(const fs::path &from, const fs::path &to) {
#if defined(_WIN32)
    return ::_wrename(from.c_str(), to.c_str());
#else
    return ::rename(from.c_str(), to.c_str());
#endif
}

inline int install_file_rename(const fs::path &from, const fs::path &to, bool force) {
#if defined(_WIN32)
    DWORD flags = 0;
    if (force) flags |= MOVEFILE_REPLACE_EXISTING;
    if (::MoveFileExW(from.c_str(), to.c_str(), flags) != 0) return 0;
    const DWORD error = ::GetLastError();
    if (!force && (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS)) errno = EEXIST;
    else errno = errno_from_win32(error);
    return -1;
#elif defined(__APPLE__)
    return force ? ::rename(from.c_str(), to.c_str())
                 : ::renamex_np(from.c_str(), to.c_str(), RENAME_EXCL);
#else
    if (force) return ::rename(from.c_str(), to.c_str());
    if (::link(from.c_str(), to.c_str()) == 0) {
        if (::unlink(from.c_str()) == 0) return 0;
        const int saved = errno;
        ::unlink(to.c_str());
        errno = saved;
    }
    return -1;
#endif
}

inline int fsync_fd(int fd) {
#if defined(_WIN32)
    return ::_commit(fd);
#else
    return ::fsync(fd);
#endif
}

inline int set_file_times_fd(int fd, int64_t sec, uint32_t nsec) {
#if defined(_WIN32)
    FILETIME time{};
    if (!filetime_from_unix(sec, nsec, time)) {
        errno = EINVAL;
        return -1;
    }
    HANDLE handle = (HANDLE)::_get_osfhandle(fd);
    if (handle == INVALID_HANDLE_VALUE || handle == nullptr) {
        errno = EBADF;
        return -1;
    }
    if (::SetFileTime(handle, &time, &time, &time) == 0) {
        errno = errno_from_win32(::GetLastError());
        return -1;
    }
    return 0;
#else
    timespec times[2];
    times[0].tv_sec = (time_t)sec;
    times[0].tv_nsec = (long)nsec;
    times[1] = times[0];
    return ::futimens(fd, times);
#endif
}

inline int set_path_times_nofollow(const fs::path &path, int64_t sec, uint32_t nsec) {
#if defined(_WIN32)
    FILETIME time{};
    if (!filetime_from_unix(sec, nsec, time)) {
        errno = EINVAL;
        return -1;
    }
    HANDLE handle = open_windows_handle_nofollow(path, FILE_WRITE_ATTRIBUTES, OPEN_EXISTING);
    if (handle == INVALID_HANDLE_VALUE) return -1;
    const bool ok = ::SetFileTime(handle, &time, &time, &time) != 0;
    const DWORD error = ok ? 0 : ::GetLastError();
    ::CloseHandle(handle);
    if (!ok) {
        errno = errno_from_win32(error);
        return -1;
    }
    return 0;
#else
    timespec times[2];
    times[0].tv_sec = (time_t)sec;
    times[0].tv_nsec = (long)nsec;
    times[1] = times[0];
    return ::utimensat(AT_FDCWD, path.c_str(), times, AT_SYMLINK_NOFOLLOW);
#endif
}

inline char *getpass(const char *prompt) {
#if defined(_WIN32)
    static thread_local std::string input;
    input.clear();
    std::fputs(prompt, stderr);
    std::fflush(stderr);
    bool flush = false;
    while (!flush) {
        const int ch = ::_getch();
        if (ch == '\r' || ch == '\n' || ch == EOF) {
            flush = true;
        } else if (ch == 3) {
            input.clear();
            flush = true;
        } else if (ch == '\b') {
            if (!input.empty()) input.pop_back();
        } else if (ch == 0 || ch == 224) {
            (void)::_getch();
        } else {
            input.push_back((char)ch);
        }
    }
    std::fputs("\n", stderr);
    std::fflush(stderr);
    return input.data();
#else
    return ::getpass(prompt);
#endif
}

// A small clock facade with QueryPerformanceCounter as the Windows backend.
// Its subtraction operator returns a chrono duration so existing timing code
// uses the same arithmetic shape on every platform.
struct steady_clock {
    struct time_point {
#if defined(_WIN32)
        uint64_t ticks = 0;
#else
        std::chrono::steady_clock::time_point value{};
#endif
    };

    static time_point now() noexcept {
        time_point out;
#if defined(_WIN32)
        LARGE_INTEGER counter{};
        ::QueryPerformanceCounter(&counter);
        out.ticks = (uint64_t)counter.QuadPart;
#else
        out.value = std::chrono::steady_clock::now();
#endif
        return out;
    }

#if defined(_WIN32)
    static uint64_t frequency() noexcept {
        LARGE_INTEGER frequency_value{};
        ::QueryPerformanceFrequency(&frequency_value);
        return frequency_value.QuadPart > 0 ? (uint64_t)frequency_value.QuadPart : 1;
    }
#endif

    friend std::chrono::duration<double> operator-(time_point end, time_point start) noexcept {
#if defined(_WIN32)
        const double seconds = end.ticks >= start.ticks
            ? (double)(end.ticks - start.ticks) / (double)frequency()
            : 0.0;
        return std::chrono::duration<double>(seconds);
#else
        return end.value - start.value;
#endif
    }
};

#if defined(_WIN32)
inline bool wide_to_utf8(const wchar_t *wide, std::string &out, std::string &error) {
    const int length = ::lstrlenW(wide);
    if (length == 0) {
        out.clear();
        return true;
    }
    const int bytes = ::WideCharToMultiByte(CP_UTF8, 0, wide, length, nullptr, 0, nullptr, nullptr);
    if (bytes <= 0) {
        error = "cannot convert Windows command line text to UTF-8";
        return false;
    }
    out.resize((size_t)bytes);
    if (::WideCharToMultiByte(CP_UTF8, 0, wide, length, out.data(), bytes, nullptr, nullptr) != bytes) {
        out.clear();
        error = "cannot convert Windows command line text to UTF-8";
        return false;
    }
    return true;
}

inline bool command_line_args_utf8(std::vector<std::string> &args, std::string &error) {
    args.clear();
    int argc = 0;
    LPWSTR *wide_argv = ::CommandLineToArgvW(::GetCommandLineW(), &argc);
    if (!wide_argv || argc < 1) {
        error = "cannot read Windows command line arguments";
        return false;
    }
    bool ok = true;
    for (int i = 0; i < argc; ++i) {
        std::string arg;
        if (!wide_to_utf8(wide_argv[i], arg, error)) {
            ok = false;
            break;
        }
        args.push_back(std::move(arg));
    }
    ::LocalFree(wide_argv);
    if (!ok) args.clear();
    return ok;
}
#endif

}  // namespace pipr_os
