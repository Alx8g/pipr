#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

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
#include <conio.h>
#include <direct.h>
#include <io.h>
#include <sys/utime.h>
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

namespace pipr_os {

namespace fs = std::filesystem;

inline void configure_binary_stdio() noexcept {
#if defined(_WIN32)
    (void)::_setmode(::_fileno(stdin), O_BINARY);
    (void)::_setmode(::_fileno(stdout), O_BINARY);
#endif
}

inline int open_path(const fs::path &path, int flags) {
#if defined(_WIN32)
    return ::_wopen(path.c_str(), flags | O_BINARY);
#else
    return ::open(path.c_str(), flags);
#endif
}

inline int open_path(const fs::path &path, int flags, mode_t mode) {
#if defined(_WIN32)
    return ::_wopen(path.c_str(), flags | O_BINARY, (int)mode);
#else
    return ::open(path.c_str(), flags, mode);
#endif
}

inline int open_cpath(const char *path, int flags) {
#if defined(_WIN32)
    return ::open(path, flags | O_BINARY);
#else
    return ::open(path, flags);
#endif
}

inline int lstat_path(const fs::path &path, struct stat *st) {
#if defined(_WIN32)
    const int rc = ::wstat(path.c_str(), st);
    if (rc == 0) {
        const DWORD attributes = ::GetFileAttributesW(path.c_str());
        if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            st->st_mode = (st->st_mode & ~S_IFMT) | S_IFLNK;
        }
    }
    return rc;
#else
    return ::lstat(path.c_str(), st);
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

inline int chmod_path(const fs::path &path, mode_t mode) {
#if defined(_WIN32)
    return ::_wchmod(path.c_str(), (int)mode);
#else
    return ::chmod(path.c_str(), mode);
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
    if (!force && ::GetFileAttributesW(to.c_str()) != INVALID_FILE_ATTRIBUTES) errno = EEXIST;
    else errno = EIO;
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

inline int fchmod_fd(int fd, mode_t mode) {
#if defined(_WIN32)
    (void)fd;
    (void)mode;
    return 0;
#else
    return ::fchmod(fd, mode);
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
    (void)nsec;
    struct _utimbuf times;
    times.actime = (time_t)sec;
    times.modtime = (time_t)sec;
    return ::_futime(fd, &times);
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
    (void)nsec;
    struct _utimbuf times;
    times.actime = (time_t)sec;
    times.modtime = (time_t)sec;
    return ::_wutime(path.c_str(), &times);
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

}  // namespace pipr_os
