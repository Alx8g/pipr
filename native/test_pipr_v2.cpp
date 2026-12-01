// test_pipr_v2.cpp -- end-to-end integration and security suite for the
// unified pipr v2 product binary.  The harness itself uses only the C++
// standard library/POSIX plus zip and unzip for archive interoperability.
// It is intentionally run outside the repository tree:
//   test_pipr_v2 <pipr-binary> <repo-root> <inputs-dir> <test-root>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#if defined(_WIN32)
#include <io.h>
#include <process.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "pipr_solid.hpp"
#include "pipr_crypt.hpp"

namespace fs = std::filesystem;

struct CmdResult {
    int rc = -1;
    std::string output;
    double seconds = 0.0;
};

static int g_pass = 0;
static int g_fail = 0;

static void expect(bool ok, const std::string &name) {
    if (ok) {
        ++g_pass;
        std::printf("PASS %s\n", name.c_str());
    } else {
        ++g_fail;
        std::printf("FAIL %s\n", name.c_str());
    }
}

static std::string shell_quote(const fs::path &p) {
    std::string s = pipr_os::path_to_utf8(p);
#if defined(_WIN32)
    std::replace(s.begin(), s.end(), '\\', '/');
#endif
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

static bool create_hardlink_path(const fs::path &target, const fs::path &link) {
#if defined(_WIN32)
    return ::CreateHardLinkW(link.c_str(), target.c_str(), nullptr) != 0;
#else
    return ::link(target.c_str(), link.c_str()) == 0;
#endif
}

static bool create_symlink_path(const fs::path &target, const fs::path &link, bool directory = false) {
#if defined(_WIN32)
    DWORD flags = directory ? SYMBOLIC_LINK_FLAG_DIRECTORY : 0;
#ifdef SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE
    flags |= SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE;
#endif
    return ::CreateSymbolicLinkW(link.c_str(), target.c_str(), flags) != 0;
#else
    (void)directory;
    return ::symlink(target.c_str(), link.c_str()) == 0;
#endif
}

static CmdResult run_shell_capture(const std::string &cmd) {
    CmdResult r;
    auto t0 = std::chrono::steady_clock::now();
#if defined(_WIN32)
    // MinGW popen uses cmd.exe, while this suite intentionally writes POSIX
    // shell pipelines.  Feed the script to the MSYS shell on stdin so cmd.exe
    // never interprets shell metacharacters or POSIX path quoting.
    static unsigned script_counter = 0;
    std::error_code script_ec;
    fs::path script_dir = fs::temp_directory_path(script_ec) / "pipr-test-shell";
    if (script_ec) {
        r.output = "cannot locate temporary directory";
        return r;
    }
    fs::create_directories(script_dir, script_ec);
    const fs::path script = script_dir / ("cmd-" + std::to_string(::_getpid()) + "-" + std::to_string(++script_counter) + ".sh");
    {
        std::ofstream out(script, std::ios::binary | std::ios::trunc);
        out << cmd << '\n';
    }
    std::string script_name = script.string();
    std::string invoke = "sh -s < \"" + script_name + "\"";
    FILE *pipe = ::_popen(invoke.c_str(), "rb");
#else
    FILE *pipe = ::popen(cmd.c_str(), "r");
#endif
    if (!pipe) {
        r.output = "popen failed";
        return r;
    }
    std::array<char, 8192> buf{};
    while (true) {
        const size_t n = std::fread(buf.data(), 1, buf.size(), pipe);
        if (n) r.output.append(buf.data(), n);
        if (n < buf.size()) {
            if (std::feof(pipe)) break;
            if (std::ferror(pipe)) break;
        }
    }
#if defined(_WIN32)
    const int status = ::_pclose(pipe);
    r.rc = status;
    std::error_code remove_ec;
    fs::remove(script, remove_ec);
#else
    const int status = ::pclose(pipe);
    if (WIFEXITED(status)) r.rc = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) r.rc = 128 + WTERMSIG(status);
    else r.rc = status;
#endif
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

static CmdResult run_cmd(const std::string &cmd) {
    return run_shell_capture(cmd + " 2>&1");
}

static CmdResult run_cmd_redirected(const std::string &cmd, const fs::path &stdin_path,
                                    const fs::path &stdout_path, const fs::path &stderr_path) {
    std::string wrapped = "( " + cmd + " )";
    if (!stdin_path.empty()) wrapped += " < " + shell_quote(stdin_path);
    if (!stdout_path.empty()) wrapped += " > " + shell_quote(stdout_path);
    if (!stderr_path.empty()) wrapped += " 2> " + shell_quote(stderr_path);
    return run_shell_capture(wrapped);
}

static bool write_bytes(const fs::path &path, const std::vector<uint8_t> &data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    if (!data.empty()) out.write((const char *)data.data(), (std::streamsize)data.size());
    out.close();
    return !!out;
}

static void append_uv64(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 128) {
        out.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

static void store_u64le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)(v >> (i * 8));
}

static void store_u32le(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = (uint8_t)(v >> (i * 8));
}

static void append_u16le(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back((uint8_t)v);
    out.push_back((uint8_t)(v >> 8));
}

static void append_u32le(std::vector<uint8_t> &out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t)(v >> (i * 8)));
}

struct StoredZipEntry {
    std::string name;
    std::vector<uint8_t> data;
    uint32_t external_attributes = 0;
};

static bool write_stored_zip(const fs::path &path, const std::vector<StoredZipEntry> &entries) {
    std::vector<uint8_t> out;
    std::vector<uint8_t> central;
    for (const StoredZipEntry &entry : entries) {
        if (entry.name.size() > UINT16_MAX || entry.data.size() > UINT32_MAX || out.size() > UINT32_MAX) return false;
        pipr_solid::Crc32 crc;
        if (!entry.data.empty()) crc.update(entry.data.data(), entry.data.size());
        const uint32_t crc32 = crc.value();
        const uint32_t local_offset = (uint32_t)out.size();
        append_u32le(out, 0x04034b50u);
        append_u16le(out, 20);
        append_u16le(out, 0);
        append_u16le(out, 0);
        append_u16le(out, 0);
        append_u16le(out, 0);
        append_u32le(out, crc32);
        append_u32le(out, (uint32_t)entry.data.size());
        append_u32le(out, (uint32_t)entry.data.size());
        append_u16le(out, (uint16_t)entry.name.size());
        append_u16le(out, 0);
        out.insert(out.end(), entry.name.begin(), entry.name.end());
        out.insert(out.end(), entry.data.begin(), entry.data.end());

        append_u32le(central, 0x02014b50u);
        append_u16le(central, (3u << 8) | 20u);
        append_u16le(central, 20);
        append_u16le(central, 0);
        append_u16le(central, 0);
        append_u16le(central, 0);
        append_u16le(central, 0);
        append_u32le(central, crc32);
        append_u32le(central, (uint32_t)entry.data.size());
        append_u32le(central, (uint32_t)entry.data.size());
        append_u16le(central, (uint16_t)entry.name.size());
        append_u16le(central, 0);
        append_u16le(central, 0);
        append_u16le(central, 0);
        append_u16le(central, 0);
        append_u32le(central, entry.external_attributes);
        append_u32le(central, local_offset);
        central.insert(central.end(), entry.name.begin(), entry.name.end());
    }
    if (entries.size() > UINT16_MAX || central.size() > UINT32_MAX || out.size() > UINT32_MAX) return false;
    const uint32_t central_offset = (uint32_t)out.size();
    out.insert(out.end(), central.begin(), central.end());
    append_u32le(out, 0x06054b50u);
    append_u16le(out, 0);
    append_u16le(out, 0);
    append_u16le(out, (uint16_t)entries.size());
    append_u16le(out, (uint16_t)entries.size());
    append_u32le(out, (uint32_t)central.size());
    append_u32le(out, central_offset);
    append_u16le(out, 0);
    return write_bytes(path, out);
}

static uint64_t fnv1a64_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static std::vector<uint8_t> hostile_fastcm_archive(uint64_t raw_size, uint32_t nblocks) {
    std::vector<uint8_t> b({'P','I','P','R',6,0,0,0x77});
    append_uv64(b, raw_size);
    append_uv64(b, nblocks);
    append_uv64(b, raw_size);
    append_uv64(b, 1);
    b.push_back(0);
    b.push_back(0);
    // Seal the framing with the backend's representation checksum so the test
    // reaches the huge-count/impossible-expansion validator rather than being
    // rejected merely as a corrupt outer bitstream.
    for (int i = 0; i < 8; ++i) b.push_back(0);
    const uint64_t archive_checksum = fnv1a64_bytes(b.data(), b.size());
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(archive_checksum >> (i * 8)));
    return b;
}

static std::vector<uint8_t> replace_turbo_backend(std::vector<uint8_t> archive,
                                                   const std::vector<uint8_t> &backend) {
    if (archive.size() < 78) return {};
    size_t header_size = 78;
    if ((archive[5] & 0x40u) != 0) {
        if (archive.size() < 79) return {};
        const size_t name_size = archive[78];
        if (archive.size() < 79 + name_size) return {};
        header_size += 1 + name_size;
    }
    archive.resize(header_size);
    archive.insert(archive.end(), backend.begin(), backend.end());
    store_u64le(archive.data() + 66, backend.size());
    pipr_solid::Crc32 crc;
    crc.update(archive.data(), 74);
    if (header_size > 78) crc.update(archive.data() + 78, header_size - 78);
    store_u32le(archive.data() + 74, crc.value());
    return archive;
}

static bool write_text(const fs::path &path, const std::string &text) {
    return write_bytes(path, std::vector<uint8_t>(text.begin(), text.end()));
}

static bool read_bytes(const fs::path &path, std::vector<uint8_t> &data) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamoff n = in.tellg();
    if (n < 0) return false;
    in.seekg(0);
    data.resize((size_t)n);
    if (n) in.read((char *)data.data(), (std::streamsize)n);
    return !!in || n == 0;
}

static bool read_text_file(const fs::path &path, std::string &text) {
    std::vector<uint8_t> bytes;
    if (!read_bytes(path, bytes)) return false;
    if (bytes.empty()) text.clear();
    else text.assign((const char *)bytes.data(), bytes.size());
    return true;
}

static bool compare_files(const fs::path &a, const fs::path &b) {
    std::vector<uint8_t> x, y;
    return read_bytes(a, x) && read_bytes(b, y) && x == y;
}

static std::vector<uint8_t> deterministic_bytes(size_t n, uint64_t seed) {
    std::vector<uint8_t> out(n);
    std::mt19937_64 rng(seed);
    for (uint8_t &b : out) b = (uint8_t)(rng() & 0xffu);
    return out;
}

static void append_be32(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back((uint8_t)(v >> 24)); out.push_back((uint8_t)(v >> 16));
    out.push_back((uint8_t)(v >> 8)); out.push_back((uint8_t)v);
}

static void append_png_chunk(std::vector<uint8_t> &png, const char type[4], const std::vector<uint8_t> &payload) {
    append_be32(png, (uint32_t)payload.size());
    const size_t type_pos = png.size();
    png.insert(png.end(), type, type + 4);
    png.insert(png.end(), payload.begin(), payload.end());
    append_be32(png, pipr_solid::Crc32::compute(png.data() + type_pos, 4 + payload.size()));
}

// Self-contained multi-IDAT PNG whose zlib header, stored-DEFLATE fragments,
// and Adler trailer cross IDAT boundaries.  This is the container geometry
// that exercises the fast NCTR fragment-placement path and the balanced
// semantic-NCTR domain path.  The exact minimized crash trigger is embedded below.
static std::vector<uint8_t> make_multipart_stored_png() {
    constexpr uint32_t width = 192, height = 192;
    std::vector<uint8_t> raw;
    raw.reserve((width * 3 + 1) * height);
    for (uint32_t y = 0; y < height; ++y) {
        raw.push_back(0);
        for (uint32_t x = 0; x < width; ++x) {
            raw.push_back((uint8_t)(x * 3 + y));
            raw.push_back((uint8_t)(x + y * 5));
            raw.push_back((uint8_t)(x ^ y));
        }
    }
    std::vector<uint8_t> z = {0x78, 0x01};
    for (size_t pos = 0; pos < raw.size();) {
        const size_t n = std::min<size_t>(65535, raw.size() - pos);
        pos += n;
        z.push_back(pos == raw.size() ? 1 : 0);
        z.push_back((uint8_t)n); z.push_back((uint8_t)(n >> 8));
        const uint16_t nn = (uint16_t)~n;
        z.push_back((uint8_t)nn); z.push_back((uint8_t)(nn >> 8));
        z.insert(z.end(), raw.begin() + (ptrdiff_t)(pos - n), raw.begin() + (ptrdiff_t)pos);
    }
    uint32_t a = 1, b = 0;
    for (uint8_t x : raw) {
        a += x; if (a >= 65521) a -= 65521;
        b += a; b %= 65521;
    }
    append_be32(z, (b << 16) | a);

    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> png(sig, sig + 8);
    std::vector<uint8_t> ihdr;
    append_be32(ihdr, width); append_be32(ihdr, height);
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 1});
    append_png_chunk(png, "IHDR", ihdr);
    for (size_t pos = 0; pos < z.size(); pos += 997) {
        const size_t n = std::min<size_t>(997, z.size() - pos);
        append_png_chunk(png, "IDAT", std::vector<uint8_t>(z.begin() + (ptrdiff_t)pos, z.begin() + (ptrdiff_t)(pos + n)));
    }
    append_png_chunk(png, "IEND", {});
    return png;
}

static bool base64_decode(const std::string &in, std::vector<uint8_t> &out);

// Exact minimized PNG/NCTR crash trigger (11,093 bytes): a 64x64 Adam7
// interlaced RGB PNG whose dynamic-DEFLATE event stream reproducibly caused
// SIGSEGV in the unmodified balanced backend (verified three times as signal 11).
// Embedded base64 keeps the regression fully self-contained.
static std::vector<uint8_t> make_interlaced_crash_trigger_png() {
    static const char kPngB64[] = R"PIPRPNG(
iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAFSDNYfAAArHElEQVR42h23Z3Pbepbuy492qu7b
e+/UnJnTM717R2dZlpUlS5asTJGimDMJ5gQCRM4gwJxzlkRlybK37Z27e2a66ladw7lVKLxAAaj/
WvWsZz0/RXr89979p/vPv942/+NUPhmmLwpMIVsYKoTbj532h4fmzVnmr+PcVTFRJuAWLQ8UiXwz
2TxvD8466esOUikTaZpLh1lMQaRPcrVGqtopUIIg0F6U9/NeUySksCcTGb5IF3kKYoLJoFUGN6jg
TMqjYBEOReMCgnqCkcOYbi1te074X3gsipAXBF1MJOiy+e0b8NFiHJ0hDesxpcKkjcAah858uOl9
O+dQTgs7q+G3LyzLCvLqoX77t2Hnv9qtT9nUuJ47kcVSgm0qKtefOlc/V9vvP4gPfeKSZy6oUtrP
lxXpk/vMuHbab1ayzRRXSmOyH0uiMKXIcGf5YqYoj3mqxjNJkI3Z2OAx7lAQQjoHpxk0G85ILgQ+
poOLlH4uFlUkIhRPyOEI6cQcSjyyBRpmuPAcaFCgToR3wTaz2ebXHyGaHxLug5h733agwDVQ2ONX
W5RvXJuzsOqFb/uxf2PGoVEwl38Inbvs3e/N8afR8PdR98dO735cfX+S/rHD3/b4QTY7lsSmIBYJ
rGLnSgpqfCm//1w5P0/dXw9G58PKRT91c50fnVPdGlRNwk2aLQmFFMllwXjBj9EKtnpDXD1UTsft
s26tf3FaPqsUq0Ux04ynBKkMF0mJIWx4wi4hfj7qCAEKKM9VCuUk3+tka4V0ro7UZZGnGBjE8BjH
mVkxQDr0MrBGOjdhYDVqVoTQJFNuMyQqwgWGxVk/RklxIh71511+yGRgzQusdxH2roKH36J7c3Gf
IkRHOT8M2wUq5hYwd9zrCMbCdsjqiBtXs6ZNRjcvOl6xxoWMfTeoWtEpFVajz2dx+7Uw4fIGPE7g
+NAUUa6ZdEv8wQq2+zy8P4Ua5jHNdMCw4tteAfYVx/o9jy0AH3otKoNHv610vH1t3XgEbD8O7n8T
3HiN7LzAt2bB1SfA1jfOnUcWtaL+8Ln++ZfS7c9XH39t3Pzy4eaX8eWPo97NgPk4on7MCEMyeyqJ
dUq8ZKR0rFpTSL3fS+MPuduH0+v/7PbuT0YPl92/n3fOusJ5U7wWiduc3GXEOoP3qOJJJJtW5M5/
Sfb/o/rlrHvxx+3d52rxpHs+KglXdea+j6RzeB6HW2WqGacLAbqOiwVFpv2QvXxon9zWLq9a3S+n
9cYgeV3PnxWo83J2UGcbYibLkR2ATCNkPgZxCvb8vPj+UhqO+Prdee/kJD1OlT70+fQw2ajhxWy8
SIBFMCV7aNlBMZ4Yooi2r/LN61H1tnpzUu9fFDKttFTqiqe0UIRIhsNEPBf3cqQtRRxRkEZ2KAqd
U6mUS1e75WarkK6X0VKFq4pxnoOYOAsHJCwkYdZUWEt6lYxpBScVTKEYKjTKhUK2dDf5Lh1O0imO
JeQEEjCLoCsNAXmfgXQt5n2rpO05CCiIbIfnymmhgEv5FlWSBR5hZArjgyxnpPyHrOuw5F+KeKdR
2xs0uOcIKkAkiaVomq9IGJXxCxk3SMF4GIfVqYAW9q1Q5m3SscLYXsG2ecS5FPMqYomiAOFJXhRw
miVdUSCU8EQdhHUD9h/BO+941Qxjm6IcP8T8z4KHO1a7wgnjbARNBzAUisSiLsh/7ELMtpBlFjZv
sI4Z39FCxPYMPH4NO15HbSqnWQEHgmSEQn2xsAfyG70Jj2knoj2ED5cowzRvnhXNzwjjFGOfhXem
Epsr9gOFH4h7zCRgcyTcJgDwaEMHbwI7GxHVy/DBHHX0Ft1dSOiX3TvL3o1l+/q8W62wW4O2A09A
AwR2NW7t8Z7nYA7cexHeng7u/jOs/xrZng3rFoC1efvMtHlrRqNXGA4s5mOTfcPp27EcHaneHO1s
mjZe+I5+4PTPYtsvCd1rcfMr49vHwe1/CSj/vKdTsKMPpbOfOqPfkr/fle9/Lt9/Kvz0t+rV3y7u
Po1Gv97cvT8/+aV39tAZ/jwqts/a1+PWRVv8PGA+FJMfTsRxhR+clKopZpwpnBa4Ai+NOWnApXO8
mEcyfVJqK8j+L4XLi+rJr/Wz/6p8/Gv5w+35+O/1258rF7+3378/bV2eN0Zn5ct298fL7FWzenXB
fa5nh0W5NjHqLPchlxmXiN4g00iXrmi2JUkNmqjzlREpinyqkKRSCr43zow+ps7+JjQvC1fX3fvP
pcvhsH3RuOg3ej+fdq6KnV/uKz82yzelTOs+dXLKjbvFcZ9v9fjrlNwpCSOR6yazVYKvwlg/lakk
0lUqy8bKFYIhQ3xWQVV+4YZ3tYtP1e6JNPjcGp/Xzy+q7Vqlf9cv3NTb+WHuvpe+aJTPG8JglDsZ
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
)PIPRPNG";
    std::string compact;
    compact.reserve(sizeof(kPngB64));
    for (const char *p = kPngB64; *p; ++p) {
        const char c = *p;
        if (c != '\n' && c != '\r' && c != '\t' && c != ' ') compact.push_back(c);
    }
    std::vector<uint8_t> out;
    if (!base64_decode(compact, out)) return {};
    return out;
}

static bool base64_decode(const std::string &in, std::vector<uint8_t> &out) {
    auto val = [](uint8_t c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    if (in.size() % 4) return false;
    out.clear();
    for (size_t i = 0; i < in.size(); i += 4) {
        int v0 = val((uint8_t)in[i]), v1 = val((uint8_t)in[i + 1]);
        if (v0 < 0 || v1 < 0) return false;
        const int v2 = in[i + 2] == '=' ? 0 : val((uint8_t)in[i + 2]);
        const int v3 = in[i + 3] == '=' ? 0 : val((uint8_t)in[i + 3]);
        if (v2 < 0 || v3 < 0) return false;
        const uint32_t x = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12) | ((uint32_t)v2 << 6) | (uint32_t)v3;
        out.push_back((uint8_t)(x >> 16));
        if (in[i + 2] != '=') out.push_back((uint8_t)(x >> 8));
        if (in[i + 3] != '=') out.push_back((uint8_t)x);
    }
    return true;
}

static std::vector<uint8_t> embedded_jpeg() {
    static const char *encoded =
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBAUEBAYFBQUGBgYHCQ4JCQgICRINDQoOFRIWFhUSFBQXGiEcFxgfGRQUHScdHyIj"
        "JSUlFhwpLCgkKyEkJST/2wBDAQYGBgkICREJCREkGBQYJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQk"
        "JCQkJCQkJCT/wAARCACQAMADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF"
        "BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW"
        "V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi"
        "4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC"
        "AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm"
        "Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq"
        "8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDqYgB90lx27A1ah28D8sjp3qjEy84A47A5z6+wq6nKjkE85rxI0Tz8Mi3GF8zkg7eP6c1M"
        "Djkr1Pp0qtETk88emOlTADryMnha2jTsevTWhIzg45B5zkHioZGBPTdT92EbODnrjuMVCzABgAT7d8VvGNhVFoMdtwC4Pr071Vn5"
        "GCntjHX/ADmppSxGcYBH6mqkzncOAfX61vFnjYmJBMThiDyff9KpTH+EAfQnpViV2JzkbT1HrVOVySGBJAOMe9U5nzuJiMY4Chtu"
        "evvn/IqA4xncAB3OeTSuxCkHnvn+lQtIS/PTODk9a56lQ8qcdSTcxAyTjHrUiHaeP7pyT0qrklmzyM9P8/zp6Skr2OOnHNeZXqGt"
        "KOpcDjIwdpznryaspIT0/MnnrWfGcn5ccHuKtI4IUgAEd/b+teLiJnvYSJeiY5G0ADoMdP8APNWUBJyOB15xVFZOOBwenNWY5FZu"
        "VYBeg/z3rx6rufS4WJbU5JyNvYU8kjBYAKccjpUKnbGeCCTnk5ApQ28lWO7kcZrlauetCOhI3yncB+PT2/z+FRkruJxvH6Glcp1J"
        "x9D0qNyFYjOSecdsVtSpmVZaEUh3Z7nPUjgVWkJGccgjqecn/wCvU744wMqehx79faq0kgDc/wAXOD9f8/lXr4eieDi0TxO3Qrj1"
        "z1HerUDfIB2469xWZC2CoCr14q1DLsbGSeMkk9K+69ib4aBpo+SQcsMf0qVHAO7OSDwR6elUElXudpB5qUygnAbjp16UvZ2PYp09"
        "CyWJOQSAvPTrUZkJU7SMevqPzqJ5ADgYLZ646VBJJ0zzySM554pctgqU9CR5AR6n+XNUnl24XPP1xRJKCuCckZ4PPHSqkz5OThfU"
        "jipbPHxNIJpvvc89fQf/AF6pSzHIKnqDjB7+n8+9E8h5x0yaqvMANoAx2rOUj5/E0hHmAUnsR1zye1RF8Me/PAzUT3GTgNkeoPT3"
        "qAyEgFnI54Hqa5akjyp0tS55mTg5GBgk96crKF4yWH5daz1mUf3QOnPX61J5pzhzjHzZHavNrM1pUtTTSXj720DsTk1YSYEAgHJH"
        "OeSf88VmQScA4KjGcZ4P51bhkyMHrnt39a8qqrnuYWmacchOR19KsxS/KDyvGB2A9ay4ZST2yPU9eauBtxGCSfT0rgnTufSYamaC"
        "yDOT1OB+FSEgHBbJ579f8KqRvv4y2ev4UoZSqsflGMEdfwqY0T1o09C35pBXbnJ6AdT9KjkYMXw2c8+3X/69QGQde57CkeUtwMEZ"
        "zgc130cOYVoaA7DByu49dw6VXdgGzuxkdc9P85okciTjAPoB79arSsRwCcHH+f8APrXt4bDHgYuAkcoO04GQOoHb/Iq3E+Bg5z3P"
        "pWTHMWGAV5GeTjj/ADirccpCgDhs4z6/5NfaSpWO/C0jSE+FUHvxnrmn+ceoOMDk/wCf881SSX0x6d+aFmUkqzDp2HDdq5pxPap0"
        "tC+JcnGTjv8A4VBJLvGB6ZPt9KgafcTngZ6+hqKSfIJIyuMnNcshzo6D5JiCOMg5xn1qlcTLtIBwy8jnnP8An+tNefAIJJPv0NU5"
        "7jjC7SCTnvx9P1rnkzyMTRHSzKSSGwvtjFUpJFwRntzj9abcTEtheD0Jx71SmmKtjGfcjGBWMmfP4miTSTZIIUDuBjtULzjjncfp"
        "z+dV2lwCuWCg8+/FQmZi5+YYHBJOK5pnlTo6l3zw3GckZHripVlIAJYBcDGO9ZonCkcgYGe5/CpRKC5/Mn/CuKpG5pSpampDcDjr"
        "8vT2FW45iSc8g/3eRWPHL0XIPHXOatxzAHGMDOff1rjnTue3haRsRykYyQB9e+OeatxSYACsRgdc9aylnXgMWx15/lVqGUtgD0PH"
        "SsfYXPo8NSNJXyxyD7nt+VSiYqxIOO/XtWfHIQMnOB3Bx0PSpxMB8u05XqK1p4Y9SNPQsNIeeAQTnr1/zxSOx4C4I5PsePTiq6yA"
        "gjAJPcjOaZIzMMgjn+6eK9OhhjCtT0JWmGcgbhwDgdaqySEgsVzjpn16U1pBtB+9g8ZPaq8koUdcdevH517mHwx4GLpkUbkNkk5/"
        "DmrSShhgkZzjJ9Ky4ZGVcFtx7ZPNWUmPC/N06ZzX0NVWPSwtM0llJG/jPX2qRpl2kB+eoPpVASFS3y5GcZHTFOEmGDMRkfh+FebV"
        "Z7dKloWmlKsADkE46cConm5y59P/AK9QmU7CCCcetV5ZQDwTt9M5rz6kip0tB80oPAB6D3NUp5SSfm5xxjpn1pJpshiccZqpLIPm"
        "A9xgdj/k1yykeTiaQSTgAhWVvwBzVKWU8byOOnPP+eBRPKpOd4Of1Hr+lVHnBYk8+tYtnz2JpD5Z8EAgbRnlcmofMyMkrtBwOOfo"
        "agaYnkgHPXPemCU44YYJzUNHkzp6lrzCDg4Ixkg1LHK2MkNg8YA71npNncAMY4GRUyPnrnnkEn/PtWbp3LpU9TUjclQCcE8HBzn/"
        "ABq3D0Pqf5VlRSZDDPJ55z/nvVuGQkhQT0xms3Rue1haZqxTHALZcDOQRnirUUpK7cjB68dOlZsMoRFH3sdOf5VdiY5AHzf/AFv8"
        "9qccOfQ4aBoo/wAoZiWwc5PSnq/8S5G7GO1U1YDlj1xwRipQVLKrnAx71108OenGGhZ8zb1A9scenApjSgNuGSpA5qPd3GTyDyKj"
        "chgV43Ede3PavUoYcwrQ0Bm2jcG+YjJyeB/nBqvK42lgcjByD/n/ADiiRxsGSM5xnpj/AD/Sq0jMThc4wMgj2r2KFA8DFwI45epY"
        "csOgqxG2Dn8eOlUoyyqOSMcZPQf596sJIckcjp26cVdeZ6GEiWlPHQgc5OelSBlcEBRuBOCcfWoFDZyc5xx2oGc8YOO3/wBevGr1"
        "D3KUdCQtzhgATgDn+dQyPtJztPfof8//AK6Ceqt0HHA6VDK+4njJA6ZBFebUqFzjoMuJCo2kgD65xxVKduPvDJHTtU03AJHAHbGf"
        "51UkKtwCCc454/z/APXrmczyMTErTsN3XJHHNVpH6buQOp/z7VNPyG4GT+NVJC5BL/T3P/1qadz57ExGO+1R0bHPPOaiJywOcfQU"
        "5xnIOenbtUZ45bI6deh/z/WtIq5481qSI5XacYwBj6Y/z+dTxhupwD79Aaqryc7Tk9cnjNTx4Gducjp3/wA81qqdyqa1LUTZwRwe"
        "/NXo+cngZH0qjGMLlguM8HPpVyP5PmzkHoSOhrRUT2MMi7b7sA9FJ5zzV6LcuWOGPOc56+9UbckAMMgg454FXo3POzp+Z9q2jRPo"
        "cOixEDsUnJOeeepqUHjChhnv71CisWAYEDrx09alXJ+gbPTp+NddOienFaD1PygN0PI79hn/AD71E7FuQpJ7AH1zSklBg8gE8Ede"
        "1NwNpbLe3PFehSpGFZaED8Hrn/dFVpX5JwFJ44ODjNTvhhk5B7cCq028KcEgDJ4FelTjY8LFIbGM4wOh9KsIMsAx5HORUESHrsKj"
        "HT3/AMmrKLwpGAOxxXg4iudOEZIrHJUZOeBxn/OKcFKEndj09vagJtHHIbnrx/jSsuWznA5xz/nmvEr1z3KT0GsTjAA645/zxUEw"
        "wvzHG3jBH+fzqwwOflzuPNRSYG7Gcg9QT9K86dYub0KMgHOV5GcEdaqybg3XnHXsB9fwq8/KnAOQOCOR14qrPGM9+c545zxUKpc8"
        "fEsoTZGTtbAHU1UlTa/HfGf68f56Vdmjz82QT161XmQs3BGM4FdNN3PncVIpk4JAxjvuqP5iwJx8vTntVox/NnqMf5xUYVkGSpA9"
        "xXbTR41SWo0Kp52j2x2qXDcFV6HJIOM/5/z1oRAvTd7H0qeGI7S3HrjnA59uveu2EApz1JY028ljz1Pt6Zq5FGVboCc885qCNMsp"
        "wevIPFXIUyOqjgZ56f54rojTPYw0yaGM9EA5PXir1uu1eeTntz+H8qijjOMZw3Tj24q5Gq/3s5GD/nvW8aZ9Bh5iomQfXp/n9Pzq"
        "ZVG7a46jp60LH3A3evvUgQ8ElvQ8VvGJ6kZaEbgEYHY457H/AD3qCQfN15wRj6VakQ9j04+lRSKCCFPU4Oa6oaGNWWhTlBCtkKR6"
        "gVUlXcNpXOBjBH+FXmAySowOMdvyqpKrBSfw9a6YzseHipEkaDbwm0jjOOn+c1OqHOf044GadHGf7pyPfr/kVYiQ4wQOucdf896+"
        "HxOJKwkxiQbVO1c9zShAx45zyc8d+tT+T8pyMjJHGcVIkGWwAu0DkEV41bEHuUqmhT8oKoyFAIA2/p/n61A8W7Ixx6mtEwEgq+f8"
        "f8/0qJoVZslWB6nA9q43WuVUqaGZJEuBxjHpzmq88Rxxu+YdQep5rTlg+YKFII46dPeqbpg5YdPzrWnO542KqGY8LMCR6/mPaqrp"
        "l+VBzxnHtWq0SjBIK+xqq0GcgDJx68V6VFnzeKqmc8efTqf8/rTfKI5GR6DuPSrzQ4YkY4OD3FIsS7sn8O5r1aKPFqVdSmimPG0n"
        "tye1WEQAluoPANTJEeuCB14FTxwjaCCNqnnvXo04ip1dRibiOhIOSDV+OEYwQCPp0psMGVyBn2A6Z5q9Fb+oA46NXTGJ7GGqhBGT"
        "JkrgdKtxxIG7ZC4wT9OKIItq5I3D6g/56/rVuKNssQFJ5HPQfSrPocNVGbN5OODjGcH+tSmEbjjAbPP+c1MsO0gnBOcZIpwgLrxz"
        "T5rHqwqaFVlIJJB2+9QSIcE4DY9+PxrQMJIyBgEcjt/npUDxMFJbIwKftbGdWpoZkiZYEEsOMmqsycncRgEgZFackf3hyAR+v+SK"
        "qzxdc/j2H50e3PExVQlWLHBGeMkgZxVlYQpyDnJ6d6esYCjgHHQAdBVmKEEKSwIB+7X53iMQRhahFHDnGwjaDn/PpTkiByvHTp3q"
        "xHGFYjHB5+hqRIsHkg/UV5c61z26dXQptGQQCueg4FQ+UCOfwGMk1p+VtJIHzL0B7momgbJwBtzgjHT/AD/SojUuOpV0MyWHOMjG"
        "4dB3qnJCpZsd+CB2rZaFhzktxk46VVkgycHBzjPGK7qLueLiqpjyxHPYnPAzUIh2gqFyOxPTH+c1qNE0mQqDIHIPfFQNDtIYAKRn"
        "jv7V7OHR8ziqxlNakDbgev1oWEN1Hf6/WtDyVUA5x9f55ppjx2UnHHcd69mgjxKlbUpiIuMKT256/hU6QlTj7x54xVkQgkHAAAyP"
        "rU8cG7J5HOM+telBCp1tSCK3XO0Y2nkVfjgLZ7Y4+pp0UYH3gyhenqDVmKEDGASRyBx/Strns4asEVv36jvjNWooQm4DoO5/z1p8"
        "UeOBxnnuKtJGAB3yQcD6VnKdj6LDVSJYcd8ZxTvKAOQdxX16D/OasiIk5xx3B4xUiqx+Yc9+ex/yK55VbHrQq6FEw7Dk8A9x2qu0"
        "bE8D26n/AD/+qtKTJ6KDjjbgkmoDFsY5Jz6etc8sQRVqaGTLHjtnjhR61SuI2ZR6twOmf1rZniG3PDNjABH9P89KozwENyeP5+9Y"
        "yxJ42JqE8CcjAGB0yatRx71wAGHuaSOMkop+9nqe9Wo4gD8vA4BIPWvgKtW5GFqDVjyxD4xjs3FPERwgxjK8HHSpUjwQRkE4OMZx"
        "UyIWJBHX1Ga43O57VOpoVmiLKOecYIxUckZQZ9s44/Cr/kbgcEY6jP6VG9v82Nmd1a09RVamhnSRAegKjjmq7Q5PzAnHHNaRhJYl"
        "SMZHbrUEiKy4IyvXJGMV62HieHiqplPHgY2k/wCf/wBdQSQjna3TpzWlLHvbDMf97P8AWq7RdPu+me/5172GifM4qqZrRF8A4weT"
        "z/hSrF8xACsSe3GPwq2kWzbx8v6Gm+UoxgAHH6+te1RieJUq6leKH5iMDGOoH+c9KnjgKkHhmxwfWpAnT5F6dDzVhUMhJZmPPfsf"
        "XFd0Qp1NRscZwMEZJzjPNWo0GS2enHPfihUJOMDaAMVajAXAwTj9OaUpWPawtQckQwPm4x3HIq1FFlQOqjv6ikijyRjkDr34qxsI"
        "UdcY7djnkVx1ah9Hhqg1Ym28gkdDkVI0Y2kHkA9AR/8ArqZBxls5zyewpCh27iOSecc4Ga86rXPYhPQq+WcFiMdiMZ/z0qCaIgc8"
        "A8kEZJq8yHG4jtyfX6VXkQD+EKSOcj/GuGeIJqT0M2dNgzuyc5ByelU5kxknknpj+das0eRnjp2wAKosNqk4AB5Fc0sQeNiZn//Z";
    std::vector<uint8_t> out;
    if (!base64_decode(encoded, out)) out.clear();
    return out;
}


static std::vector<uint8_t> embedded_progressive_jpeg() {
    static const char *encoded =
        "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"
        "ayj7EXEZhpFxdWaIdbJ6NzMbE8YlE2KEn//Z";
    std::vector<uint8_t> out;
    if (!base64_decode(std::string(encoded), out)) return {};
    return out;
}

static std::vector<uint8_t> make_test_csv() {
    std::string s = "date,host,level,latency,worker,message\n";
    for (int i = 0; i < 700; ++i) {
        s += "2026-11-" + std::to_string(i % 30 + 1) + ",host" + std::to_string(i % 9) +
             ",INFO," + std::to_string(1000 + i * 13) + ",worker" + std::to_string(i % 4) +
             ",request completed successfully\n";
    }
    return std::vector<uint8_t>(s.begin(), s.end());
}

static std::vector<uint8_t> make_test_wav() {
    const int frames = 24000;
    std::vector<uint8_t> pcm;
    pcm.reserve((size_t)frames * 4);
    for (int i = 0; i < frames; ++i) {
        const double t = (double)i / 48000.0;
        const int l = (int)(12000.0 * std::sin(2.0 * 3.141592653589793 * 220.0 * t) +
                            2500.0 * std::sin(2.0 * 3.141592653589793 * 881.0 * t));
        const int r = (int)(0.82 * l + 1800.0 * std::sin(2.0 * 3.141592653589793 * 331.0 * t));
        for (int sample : {l, r}) {
            const uint16_t u = (uint16_t)(int16_t)sample;
            pcm.push_back((uint8_t)u);
            pcm.push_back((uint8_t)(u >> 8));
        }
    }
    std::vector<uint8_t> out;
    const auto append = [&](const char *tag, const std::vector<uint8_t> &payload) {
        out.insert(out.end(), tag, tag + 4);
        const uint32_t n = (uint32_t)payload.size();
        for (int i = 0; i < 4; ++i) out.push_back((uint8_t)(n >> (8 * i)));
        out.insert(out.end(), payload.begin(), payload.end());
    };
    out.insert(out.end(), {'R', 'I', 'F', 'F'});
    const uint32_t riff_size = (uint32_t)(4 + 8 + 16 + 8 + pcm.size());
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t)(riff_size >> (8 * i)));
    out.insert(out.end(), {'W', 'A', 'V', 'E'});
    std::vector<uint8_t> fmt = {1, 0, 2, 0, 0x80, 0xbb, 0, 0, 0, 0xee, 0x02, 0, 4, 0, 16, 0};
    append("fmt ", fmt);
    append("data", pcm);
    return out;
}

static std::string pipr_cmd(const fs::path &pipr) { return shell_quote(pipr); }

static CmdResult run_pipr(const fs::path &pipr, const std::string &args) {
    return run_cmd(pipr_cmd(pipr) + " " + args);
}

static bool contains(const std::string &haystack, std::string_view needle) {
    return haystack.find(needle) != std::string::npos;
}

static uint64_t path_size(const fs::path &p) {
    std::error_code ec;
    const uint64_t n = fs::file_size(p, ec);
    return ec ? UINT64_MAX : n;
}

static bool compare_tree_metadata(const fs::path &src, const fs::path &dst, std::string &detail) {
    std::error_code ec;
    for (fs::recursive_directory_iterator it(src, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path sp = it->path();
        const fs::path rel = fs::relative(sp, src, ec);
        if (ec) {
            detail = "cannot make relative path";
            return false;
        }
        const fs::path dp = dst / rel;
        pipr_os::FileStat ss{}, ds{};
        if (pipr_os::lstat_path(sp, ss) != 0 || pipr_os::lstat_path(dp, ds) != 0) {
            detail = "missing extracted path " + rel.string();
            return false;
        }
        if ((ss.st_mode & S_IFMT) != (ds.st_mode & S_IFMT)) {
            detail = "file type mismatch at " + rel.string();
            return false;
        }
        if ((ss.st_mode & 0777) != (ds.st_mode & 0777)) {
            detail = "mode mismatch at " + rel.string();
            return false;
        }
        if (ss.mtime_sec != ds.mtime_sec || ss.mtime_nsec != ds.mtime_nsec) {
            detail = "mtime mismatch at " + rel.string();
            return false;
        }
    }
    if (ec) {
        detail = ec.message();
        return false;
    }
    return true;
}

static void copy_repo_sources(const fs::path &repo, const fs::path &dst) {
    fs::create_directories(dst);
    std::error_code ec;
    for (fs::recursive_directory_iterator it(repo, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path p = it->path();
        const std::string fn = p.filename().string();
        if (fn == ".git" || fn == "__pycache__") {
            it.disable_recursion_pending();
            continue;
        }
        if (!it->is_regular_file()) continue;
        const std::string ext = p.extension().string();
        if (ext != ".cpp" && ext != ".hpp" && ext != ".py" && ext != ".md") continue;
        const fs::path rel = fs::relative(p, repo, ec);
        if (ec) continue;
        const fs::path out = dst / rel;
        fs::create_directories(out.parent_path());
        fs::copy_file(p, out, fs::copy_options::overwrite_existing, ec);
    }
}

static bool make_edge_tree(const fs::path &root) {
    std::error_code ec;
    fs::create_directories(root / "empty_dir", ec);
    fs::create_directories(root / "deep" / "nested dir with spaces" / "empty child", ec);
    if (!write_bytes(root / "empty.bin", {})) return false;
    if (!write_text(root / "one.bin", "A")) return false;
    if (!write_text(root / "deep" / "nested dir with spaces" / "file name with spaces.txt",
                    "spaces and nested paths\n")) return false;
    fs::create_directories(root / "exec", ec);
    if (!write_bytes(root / "exec" / "random.bin", deterministic_bytes(8192, 1234))) return false;
    if (pipr_os::chmod_path(root / "exec" / "random.bin", 0755) != 0) return false;
    return true;
}

// ===========================================================================
// PPR2 v3 security-regression fixtures.
//
// The builders below reproduce the committed container layouts byte-for-byte
// without going through the encoder, so hostile or boundary inputs that the
// encoder would never emit can still be driven end-to-end through the shipped
// binary.  Correctness of each builder is pinned by positive controls: the
// real pipr binary must accept the hand-built well-formed archives.
// ===========================================================================

// Convenience read-or-empty helper for fixture staging.
static std::vector<uint8_t> read_bytes_ok(const fs::path &path) {
    std::vector<uint8_t> out;
    if (!read_bytes(path, out)) out.clear();
    return out;
}

// EZ backend stored-block framing for a single block (see pipr_lzp.hpp):
//   'E','Z', version(4), flags(0), uvar raw_size, uvar nblocks(1),
//   uvar comp_len(raw_size), method STORE(1), then verbatim bytes.
static std::vector<uint8_t> ez_stored_frame(const std::vector<uint8_t> &raw) {
    std::vector<uint8_t> ez{'E', 'Z', 4, 0};
    append_uv64(ez, raw.size());
    append_uv64(ez, 1);
    append_uv64(ez, raw.size());
    ez.push_back(1); // METHOD_STORE
    ez.insert(ez.end(), raw.begin(), raw.end());
    return ez;
}

// Hand-built PPR2 v3 (or caller-chosen version) single-file/solid archive
// whose backend payload is an EZ stored frame around |raw|.  The filename
// metadata is written exactly as the encoder writes it and is covered by the
// header CRC-32.  raw_name is used verbatim so tests can embed hostile bytes.
static std::vector<uint8_t> wrap_v3_ez_stored(const std::vector<uint8_t> &raw,
                                              const std::string &raw_name,
                                              bool solid,
                                              uint8_t version = 3,
                                              uint8_t extra_flags = 0) {
    const std::vector<uint8_t> ez = ez_stored_frame(raw);
    std::vector<uint8_t> h{'P', 'P', 'R', '2'};
    h.push_back(version);
    uint8_t flags = 0x40u | extra_flags; // FLAG_NAME
    if (solid) flags |= 0x01u;
    h.push_back(flags);
    pipr_solid::append_u64(h, raw.size());
    const auto sha = pipr_solid::Sha256::compute(raw.data(), raw.size());
    h.insert(h.end(), sha.begin(), sha.end());
    pipr_solid::append_u32(h, pipr_solid::Crc32::compute(raw.data(), raw.size()));
    pipr_solid::append_u64(h, raw.size()); // filtered size (no filters)
    pipr_solid::append_u64(h, 0);          // filter metadata length
    pipr_solid::append_u64(h, ez.size());  // backend payload length
    pipr_solid::Crc32 crc;
    crc.update(h.data(), h.size());
    const uint8_t nlen = (uint8_t)raw_name.size();
    crc.update(&nlen, 1);
    if (!raw_name.empty()) crc.update((const uint8_t *)raw_name.data(), raw_name.size());
    pipr_solid::append_u32(h, crc.value());
    h.push_back((uint8_t)raw_name.size());
    h.insert(h.end(), raw_name.begin(), raw_name.end());
    h.insert(h.end(), ez.begin(), ez.end());
    return h;
}

// Recompute the header CRC-32 of an existing v3 archive in place after the
// filename region has been mutated.  This reseals the framing so the strict
// filename validator itself (rather than the CRC layer) is the boundary under
// test.  Returns false when the archive shape is not a FLAG_NAME v3 container.
static bool reseal_ppr2_header_crc(std::vector<uint8_t> &b) {
    if (b.size() < 78 + 1 || (b[5] & 0x40u) == 0) return false;
    const size_t name_size = b[78];
    if (b.size() < 78 + 1 + name_size) return false;
    pipr_solid::Crc32 crc;
    crc.update(b.data(), 74);
    crc.update(b.data() + 78, 1 + name_size);
    store_u32le(b.data() + 74, crc.value());
    return true;
}

// Structural pin of the committed v3 single-file layout: every fixed offset
// is verified against the archive bytes so an accidental layout drift fails
// loudly even when the archive still decodes.
static bool v3_layout_matches(const std::vector<uint8_t> &b, const std::string &name,
                              uint64_t raw_size, uint64_t backend_size) {
    if (b.size() < 78 + 1 + name.size() + backend_size) return false;
    if (b[0] != 'P' || b[1] != 'P' || b[2] != 'R' || b[3] != '2') return false;
    if (b[4] != 3) return false;
    if (b[5] != 0x40u) return false; // FLAG_NAME, fast backend, nothing else
    for (int i = 0; i < 8; ++i) {
        if (b[6 + i] != (uint8_t)(raw_size >> (8 * i))) return false;
        if (b[50 + i] != (uint8_t)(raw_size >> (8 * i))) return false;
        if (b[58 + i] != 0) return false;
        if (b[66 + i] != (uint8_t)(backend_size >> (8 * i))) return false;
    }
    pipr_solid::Crc32 crc;
    crc.update(b.data(), 74);
    crc.update(b.data() + 78, 1 + name.size());
    if (pipr_solid::load_u32(b.data() + 74) != crc.value()) return false;
    if (b[78] != (uint8_t)name.size()) return false;
    if (!std::equal(name.begin(), name.end(), (const char *)b.data() + 79)) return false;
    if (b.size() != 78 + 1 + name.size() + backend_size) return false;
    const size_t payload = 78 + 1 + name.size();
    return b[payload] == 'E' && b[payload + 1] == 'Z';
}

// ---------------------------------------------------------------------------
// Hostile solid (PSLD) stream builder.  Unlike pipr_solid::serialize_manifest
// this performs no validation at all, so exactly the byte sequences the strict
// parser must reject can be emitted.
// ---------------------------------------------------------------------------
struct HostileSolidEntry {
    uint8_t type_byte = 1; // file
    std::string path;
    uint64_t path_len_override = UINT64_MAX;
    uint64_t mode = 0644;
    int64_t mtime_sec = 1700000000;
    uint64_t nsec = 0;
    uint64_t size = 0;
    uint32_t crc32 = 0;
    bool append_crc = true;
    bool dedup_tail = false;
    uint64_t dup_of = 0;
    std::array<uint8_t, 32> dedup_sha{};
    bool filter_tail = false;
    int64_t filter_delta = 0;
    std::vector<uint8_t> filter_meta;
};

static std::vector<uint8_t> build_hostile_psld(const std::vector<HostileSolidEntry> &entries,
                                               const std::vector<uint8_t> &lane_data,
                                               uint8_t version = 1,
                                               uint64_t count_override = UINT64_MAX,
                                               uint64_t data_size_override = UINT64_MAX) {
    std::vector<uint8_t> m{'P', 'S', 'L', 'D'};
    m.push_back(version);
    m.push_back(0);
    m.push_back(0);
    m.push_back(0);
    append_uv64(m, count_override == UINT64_MAX ? (uint64_t)entries.size() : count_override);
    append_uv64(m, data_size_override == UINT64_MAX ? (uint64_t)lane_data.size() : data_size_override);
    for (const HostileSolidEntry &e : entries) {
        m.push_back(e.type_byte);
        append_uv64(m, e.path_len_override == UINT64_MAX ? (uint64_t)e.path.size() : e.path_len_override);
        append_uv64(m, e.mode);
        append_uv64(m, pipr_solid::zigzag_encode(e.mtime_sec));
        append_uv64(m, e.nsec);
        append_uv64(m, e.size);
        if (e.append_crc) append_u32le(m, e.crc32);
        m.insert(m.end(), e.path.begin(), e.path.end());
        if (e.dedup_tail) {
            append_uv64(m, e.dup_of);
            m.insert(m.end(), e.dedup_sha.begin(), e.dedup_sha.end());
        }
        if (e.filter_tail) {
            append_uv64(m, pipr_solid::zigzag_encode(e.filter_delta));
            append_uv64(m, e.filter_meta.size());
            m.insert(m.end(), e.filter_meta.begin(), e.filter_meta.end());
        }
    }
    m.insert(m.end(), lane_data.begin(), lane_data.end());
    return m;
}

static HostileSolidEntry solid_file(const std::string &path, uint64_t size, uint32_t crc32) {
    HostileSolidEntry e;
    e.type_byte = 1;
    e.path = path;
    e.size = size;
    e.crc32 = crc32;
    return e;
}

// ---------------------------------------------------------------------------
// Custom ZIP builder for hostile fixtures: unlike write_stored_zip it allows
// deflate methods, lying size fields, extra fields, comments, and EOCD
// tampering, which are exactly the shapes the importer must reject.
// ---------------------------------------------------------------------------
struct HostileZipEntry {
    std::string name;
    std::vector<uint8_t> data;          // bytes physically present after the local header
    uint16_t method = 0;                // 0 stored, 8 deflate
    uint16_t flags = 0;                 // general-purpose bit flags (bit 11 = UTF-8)
    uint32_t external_attributes = 0;
    uint8_t creator_system = 3;
    uint32_t declared_compressed = UINT32_MAX;   // default: physical size
    uint32_t declared_uncompressed = UINT32_MAX; // default: physical size
    std::vector<uint8_t> extra;
    std::vector<uint8_t> comment;
};

// Maker for ordinary entries: keeps use sites free of -Wmissing-field-initializers
// noise while the unusual fixtures fill fields in explicitly.
static HostileZipEntry zent(std::string name, std::vector<uint8_t> data = {},
                            uint32_t attrs = 0, uint16_t method = 0) {
    HostileZipEntry e;
    e.name = std::move(name);
    e.data = std::move(data);
    e.external_attributes = attrs;
    e.method = method;
    return e;
}

static std::vector<uint8_t> build_hostile_zip(const std::vector<HostileZipEntry> &entries,
                                              const std::vector<uint8_t> &eocd_comment = {}) {
    std::vector<uint8_t> out;
    std::vector<uint8_t> central;
    for (const HostileZipEntry &entry : entries) {
        const uint32_t comp_size = entry.declared_compressed == UINT32_MAX
            ? (uint32_t)entry.data.size() : entry.declared_compressed;
        const uint32_t unc_size = entry.declared_uncompressed == UINT32_MAX
            ? (uint32_t)entry.data.size() : entry.declared_uncompressed;
        const uint32_t crc32 = pipr_solid::Crc32::compute(entry.data.data(), entry.data.size());
        const uint32_t local_offset = (uint32_t)out.size();
        append_u32le(out, 0x04034b50u);
        append_u16le(out, 20);
        append_u16le(out, entry.flags);
        append_u16le(out, entry.method);
        append_u16le(out, 0);
        append_u16le(out, 0);
        append_u32le(out, crc32);
        append_u32le(out, comp_size);
        append_u32le(out, unc_size);
        append_u16le(out, (uint16_t)entry.name.size());
        append_u16le(out, (uint16_t)entry.extra.size());
        out.insert(out.end(), entry.name.begin(), entry.name.end());
        out.insert(out.end(), entry.extra.begin(), entry.extra.end());
        out.insert(out.end(), entry.data.begin(), entry.data.end());

        append_u32le(central, 0x02014b50u);
        append_u16le(central, ((uint16_t)entry.creator_system << 8) | 20u);
        append_u16le(central, 20);
        append_u16le(central, entry.flags);
        append_u16le(central, entry.method);
        append_u16le(central, 0);
        append_u16le(central, 0);
        append_u32le(central, crc32);
        append_u32le(central, comp_size);
        append_u32le(central, unc_size);
        append_u16le(central, (uint16_t)entry.name.size());
        append_u16le(central, (uint16_t)entry.extra.size());
        append_u16le(central, (uint16_t)entry.comment.size());
        append_u16le(central, 0);
        append_u16le(central, 0);
        append_u32le(central, entry.external_attributes);
        append_u32le(central, local_offset);
        central.insert(central.end(), entry.name.begin(), entry.name.end());
        central.insert(central.end(), entry.extra.begin(), entry.extra.end());
        central.insert(central.end(), entry.comment.begin(), entry.comment.end());
    }
    const uint32_t central_offset = (uint32_t)out.size();
    out.insert(out.end(), central.begin(), central.end());
    append_u32le(out, 0x06054b50u);
    append_u16le(out, 0);
    append_u16le(out, 0);
    append_u16le(out, (uint16_t)entries.size());
    append_u16le(out, (uint16_t)entries.size());
    append_u32le(out, (uint32_t)central.size());
    append_u32le(out, central_offset);
    append_u16le(out, (uint16_t)eocd_comment.size());
    out.insert(out.end(), eocd_comment.begin(), eocd_comment.end());
    return out;
}

// Patch a little-endian u16 inside the final (commentless) EOCD record.
static bool zip_patch_eocd_u16(std::vector<uint8_t> &zip, size_t field_offset, uint16_t v) {
    if (zip.size() < 22) return false;
    const size_t eocd = zip.size() - 22;
    if (!(zip[eocd] == 'P' && zip[eocd + 1] == 'K' && zip[eocd + 2] == 5 && zip[eocd + 3] == 6)) return false;
    zip[eocd + field_offset] = (uint8_t)v;
    zip[eocd + field_offset + 1] = (uint8_t)(v >> 8);
    return true;
}

static bool dir_contains_staging_residue(const fs::path &dir) {
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().filename().string().find(".pipr-unzip-") == 0) return true;
    }
    return false;
}

// Cleanup for trees produced by hostile extraction fixtures: mutated manifests
// can legitimately apply permission bits such as mode 0000 to directories,
// which makes recursive traversal impossible until the bits are repaired
// top-down.  Plain fs::remove_all throws "directory not empty" on such trees.
static void force_remove_tree(const fs::path &p) {
    std::error_code ec;
    if (!fs::exists(p, ec) && !fs::is_symlink(p, ec)) return;
    run_cmd("chmod -R u+rwX " + shell_quote(p) + " 2>/dev/null");
    run_cmd("rm -rf " + shell_quote(p));
}

// Deterministic splitmix64 stream for the mutation fuzzer.  The sequence is a
// pure function of the iteration index, so runs are bit-reproducible on every
// machine without any random or time-dependent input.
static uint64_t fuzz_splitmix64(uint64_t &state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// Golden byte vectors: exact v3 single-file archives with stored names as
// committed, generated by the fast backend on this small input set.  They pin
// both the wire layout (so future decoders keep accepting committed archives)
// and, through re-encode comparison, bitstream determinism of the encoder.
// ---------------------------------------------------------------------------
static const uint8_t kGoldenV3HelloTxt[] = {
    0x50,0x50,0x52,0x32,0x03,0x40,0x1e,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0xf0,0x56,0x66,0x74,0xd9,0xa0,0x80,0x54,0x16,0xcd,
    0x83,0xd7,0xc2,0x0b,0x1f,0x4b,0xa8,0x07,0xea,0xc6,0xf3,0xdf,
    0xb3,0x6b,0xf7,0x8a,0x41,0xf8,0xc0,0x2a,0x38,0x7b,0x68,0x02,
    0x31,0x66,0x1e,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x00,0x14,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x0e,0x03,0x69,0xa0,0x09,0x68,0x65,0x6c,0x6c,0x6f,
    0x2e,0x74,0x78,0x74,0x45,0x5a,0x04,0x00,0x1e,0x01,0x0c,0x00,
    0x67,0xfb,0x83,0x54,0xd7,0x35,0x97,0x20,0x6b,0xf6,0x9b,0x00,
}; // hello.txt.pipr: 108 bytes, payload "hello hello hello hello hello\n"

static const uint8_t kGoldenV3EmptyBin[] = {
    0x50,0x50,0x52,0x32,0x03,0x40,0x00,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,
    0xf4,0xc8,0x99,0x6f,0xb9,0x24,0x27,0xae,0x41,0xe4,0x64,0x9b,
    0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x00,0x08,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x42,0x1b,0x85,0x3b,0x09,0x65,0x6d,0x70,0x74,0x79,
    0x2e,0x62,0x69,0x6e,0x45,0x5a,0x04,0x00,0x00,0x01,0x00,0x01,
}; // empty.bin.pipr: 96 bytes, empty payload

static const uint8_t kGoldenV3OneBin[] = {
    0x50,0x50,0x52,0x32,0x03,0x40,0x01,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x55,0x9a,0xea,0xd0,0x82,0x64,0xd5,0x79,0x5d,0x39,
    0x09,0x71,0x8c,0xdd,0x05,0xab,0xd4,0x95,0x72,0xe8,0x4f,0xe5,
    0x55,0x90,0xee,0xf3,0x1a,0x88,0xa0,0x8f,0xdf,0xfd,0x8b,0x9e,
    0xd9,0xd3,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x00,0x09,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0xc6,0x9a,0xd8,0xf9,0x07,0x6f,0x6e,0x65,0x2e,0x62,
    0x69,0x6e,0x45,0x5a,0x04,0x00,0x01,0x01,0x01,0x01,0x41,
}; // one.bin.pipr: 95 bytes, payload "A"

static const uint8_t kGoldenV3UnicodeName[] = {
    0x50,0x50,0x52,0x32,0x03,0x40,0x15,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0xff,0xb8,0x66,0xca,0xa6,0x86,0x60,0xf0,0x8a,0xa4,
    0x3f,0x61,0x55,0xcc,0xdc,0xaf,0x7d,0xad,0x8a,0x49,0x77,0x13,
    0xae,0x08,0x5a,0xae,0xad,0x80,0x52,0xf2,0x1b,0x0c,0xf3,0xc6,
    0xa9,0xdd,0x15,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x00,0x1d,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x0e,0x4a,0x48,0x9f,0x11,0x68,0xc3,0xa9,0x6c,0x6c,
    0x6f,0x20,0x77,0xc3,0xb6,0x72,0x6c,0x64,0x2e,0x74,0x78,0x74,
    0x45,0x5a,0x04,0x00,0x15,0x01,0x15,0x01,0x75,0x6e,0x69,0x63,
    0x6f,0x64,0x65,0x20,0x6e,0x61,0x6d,0x65,0x20,0x70,0x61,0x79,
    0x6c,0x6f,0x61,0x64,0x0a,
}; // "héllo wörld.txt".pipr: 125 bytes, payload "unicode name payload\n"

static const std::string kGoldenUnicodeNameUtf8 = "h\xc3\xa9llo w\xc3\xb6rld.txt";

// Golden vectors: byte-exact layout, forward decode, and re-encode stability.

static void run_encrypted_container_tests(const fs::path &pipr, const fs::path &root) {
    const fs::path dir = root / "encrypted";
    fs::create_directories(dir);
    const fs::path input = dir / "secret-name.txt";
    const fs::path archive = dir / "secret-name.txt.pipr";
    const fs::path out = dir / "roundtrip.txt";
    const fs::path badout = dir / "bad.txt";
    expect(write_text(input, "correct secret payload\n"), "encrypted-write-input");
    const std::string base = pipr_cmd(pipr);
    const std::string pass = "printf 'correct horse\\n' | ";
    const std::string wrong = "printf 'wrong horse\\n' | ";
    CmdResult c = run_cmd(pass + base + " c --encrypt --password-stdin " + shell_quote(input) + " " + shell_quote(archive) + " 2>&1");
    expect(c.rc == 0, "encrypted-compress" + (c.rc == 0 ? "" : (":" + c.output)));
    const std::string encrypted_note = "I sent you a pipr file. Open https://alx8g.github.io/pipr/ and choose the file. It may be in your Downloads folder. The page opens it on your device. You do not need to install anything, and the file is not uploaded. It needs the password I sent separately.";
    expect(contains(c.output, "recipient note (copy the next line):") && contains(c.output, "\n" + encrypted_note + "\n"),
           "encrypted-recipient-note-printed");
    std::vector<uint8_t> encrypted;
    expect(read_bytes(archive, encrypted) && encrypted.size() > 64 && std::memcmp(encrypted.data(), "PPRX", 4) == 0,
           "encrypted-container-magic");
    expect(!contains(std::string((const char *)encrypted.data(), encrypted.size()), "secret-name.txt"),
           "encrypted-container-hides-filename");

    CmdResult d = run_cmd(pass + base + " d -q --password-stdin " + shell_quote(archive) + " " + shell_quote(out) + " 2>&1");
    std::string roundtrip_text;
        expect(d.rc == 0 && read_text_file(out, roundtrip_text) && roundtrip_text == "correct secret payload\n", "encrypted-roundtrip" + (d.rc == 0 ? "" : (":" + d.output)));
    CmdResult t = run_cmd(pass + base + " t -q --password-stdin " + shell_quote(archive) + " 2>&1");
    expect(t.rc == 0, "encrypted-test" + (t.rc == 0 ? "" : (":" + t.output)));
    CmdResult l = run_cmd(pass + base + " l --password-stdin " + shell_quote(archive) + " 2>&1");
    expect(l.rc == 0 && contains(l.output, "secret-name.txt"), "encrypted-list" + (l.rc == 0 ? "" : (":" + l.output)));
    CmdResult info = run_cmd(pass + base + " info --password-stdin " + shell_quote(archive) + " 2>&1");
    expect(info.rc == 0 && contains(info.output, "secret-name.txt"), "encrypted-info" + (info.rc == 0 ? "" : (":" + info.output)));
    CmdResult w = run_cmd(wrong + base + " d -q --password-stdin " + shell_quote(archive) + " " + shell_quote(badout) + " 2>&1");
    expect(w.rc != 0 && contains(w.output, "wrong password") && !fs::exists(badout), "encrypted-wrong-password-rejected");

    if (!encrypted.empty()) {
        encrypted.back() ^= 1;
        const fs::path corrupt = dir / "corrupt.pipr";
        expect(write_bytes(corrupt, encrypted), "encrypted-corrupt-fixture-write");
        const fs::path corruptout = dir / "corrupt-out.txt";
        CmdResult x = run_cmd(pass + base + " d -q --password-stdin " + shell_quote(corrupt) + " " + shell_quote(corruptout) + " 2>&1");
        expect(x.rc != 0 && contains(x.output, "corrupt") && !fs::exists(corruptout), "encrypted-tag-corruption-rejected");
    }

    if (encrypted.size() > 12) {
        std::vector<uint8_t> bad_header = encrypted;
        bad_header[8] ^= 1;
        const fs::path badparam = dir / "bad-params.pipr";
        expect(write_bytes(badparam, bad_header), "encrypted-param-fixture-write");
        CmdResult hp = run_cmd(pass + base + " t -q --password-stdin " + shell_quote(badparam) + " 2>&1");
        expect(hp.rc != 0 && contains(hp.output, "unsupported encrypted"), "encrypted-header-corruption-rejected");
    }

    if (encrypted.size() > pipr_crypt::kHeaderSize + 4 * pipr_crypt::kTagSize) {
        std::vector<uint8_t> truncated = encrypted;
        truncated.resize(truncated.size() - 1);
        const fs::path truncated_path = dir / "truncated.pipr";
        expect(write_bytes(truncated_path, truncated), "encrypted-truncated-fixture-write");
        CmdResult tr = run_cmd(pass + base + " t -q --password-stdin " + shell_quote(truncated_path) + " 2>&1");
        expect(tr.rc != 0, "encrypted-truncation-rejected");
    }

    const fs::path biginput = dir / "chunked.bin";
    std::vector<uint8_t> bigdata(3 * 1024 * 1024 + 17);
    uint32_t state = 0x12345678u;
    for (uint8_t &byte : bigdata) {
        state = state * 1664525u + 1013904223u;
        byte = (uint8_t)(state >> 24);
    }
    expect(write_bytes(biginput, bigdata), "encrypted-chunked-input-write");
    const fs::path bigarchive = dir / "chunked.pipr";
    const fs::path bigout = dir / "chunked-out.bin";
    CmdResult bc = run_cmd(pass + base + " c -q --fast --encrypt --password-stdin " + shell_quote(biginput) + " " + shell_quote(bigarchive) + " 2>&1");
    expect(bc.rc == 0, "encrypted-chunked-compress" + (bc.rc == 0 ? "" : (":" + bc.output)));
    std::vector<uint8_t> bigenc;
    expect(read_bytes(bigarchive, bigenc) && bigenc.size() > pipr_crypt::kHeaderSize + 2 * pipr_crypt::kTagSize &&
           bigenc.size() > pipr_crypt::kHeaderSize + pipr_crypt::kChunkSize + pipr_crypt::kTagSize,
           "encrypted-chunked-multi-chunk");
    expect(bigenc.size() > 4 && bigenc[4] == pipr_crypt::kVersion2, "encrypted-container-version-2");
    CmdResult bd = run_cmd(pass + base + " d -q --password-stdin " + shell_quote(bigarchive) + " " + shell_quote(bigout) + " 2>&1");
    std::vector<uint8_t> biground;
    expect(bd.rc == 0 && read_bytes(bigout, biground) && biground == bigdata, "encrypted-chunked-roundtrip");

    if (!bigenc.empty()) {
        const size_t first_off = pipr_crypt::kHeaderSize;
        const size_t second_off = pipr_crypt::kHeaderSize + pipr_crypt::kChunkSize + pipr_crypt::kTagSize;
        const size_t second_len = bigenc.size() - second_off;
        if (bigenc.size() > second_off + pipr_crypt::kTagSize) {
            std::vector<uint8_t> swapped;
            swapped.insert(swapped.end(), bigenc.begin(), bigenc.begin() + first_off);
            swapped.insert(swapped.end(), bigenc.begin() + (ptrdiff_t)second_off, bigenc.end());
            swapped.insert(swapped.end(), bigenc.begin() + (ptrdiff_t)first_off, bigenc.begin() + (ptrdiff_t)second_off);
            const fs::path swapped_path = dir / "chunked-reordered.pipr";
            expect(write_bytes(swapped_path, swapped), "encrypted-reordered-fixture-write");
            CmdResult sr = run_cmd(pass + base + " t -q --password-stdin " + shell_quote(swapped_path) + " 2>&1");
            expect(sr.rc != 0, "encrypted-chunk-reorder-rejected");

            std::vector<uint8_t> duplicated = bigenc;
            duplicated.resize(first_off + pipr_crypt::kChunkSize + pipr_crypt::kTagSize + second_len);
            std::copy(bigenc.begin() + (ptrdiff_t)first_off, bigenc.begin() + (ptrdiff_t)(first_off + second_len),
                      duplicated.begin() + (ptrdiff_t)second_off);
            const fs::path dup_path = dir / "chunked-duplicated.pipr";
            expect(write_bytes(dup_path, duplicated), "encrypted-duplicated-fixture-write");
            CmdResult dr = run_cmd(pass + base + " t -q --password-stdin " + shell_quote(dup_path) + " 2>&1");
            expect(dr.rc != 0, "encrypted-chunk-duplication-or-truncation-rejected");
        }
    }

    const fs::path zipout = dir / "encrypted.zip";
    CmdResult zr = run_cmd(pass + base + " c -q --encrypt --password-stdin " + shell_quote(input) + " " + shell_quote(zipout) + " 2>&1");
    expect(zr.rc != 0 && !fs::exists(zipout), "encrypted-zip-output-rejected");

    const fs::path emptyout = dir / "empty-password.pipr";
    CmdResult ep = run_cmd("printf '\n' | " + base + " c -q --encrypt --password-stdin " + shell_quote(input) + " " + shell_quote(emptyout) + " 2>&1");
    expect(ep.rc != 0 && contains(ep.output, "empty password") && !fs::exists(emptyout), "encrypted-empty-password-rejected");

    const fs::path folder = dir / "secret folder";
    expect(create_directory(folder) && write_text(folder / "nested.txt", "nested secret\n"), "encrypted-folder-fixture");
    const fs::path folderarc = dir / "folder.pipr";
    const fs::path folderout = dir / "folder-out";
    CmdResult fc = run_cmd(pass + base + " c -q --encrypt --password-stdin " + shell_quote(folder) + " " + shell_quote(folderarc) + " 2>&1");
    CmdResult fd = run_cmd(pass + base + " d -q --password-stdin " + shell_quote(folderarc) + " " + shell_quote(folderout) + " 2>&1");
    std::string nested;
    expect(fc.rc == 0 && fd.rc == 0 && read_text_file(folderout / "nested.txt", nested) && nested == "nested secret\n",
           "encrypted-folder-roundtrip");
}

static void run_v3_golden_tests(const fs::path &pipr, const fs::path &root) {
    const fs::path dir = root / "sec_golden";
    fs::create_directories(dir);

    struct GoldenCase {
        const uint8_t *bytes;
        size_t size;
        std::string input_name;
        std::string payload;
        uint64_t backend_size;
        std::string tag;
    };
    const std::vector<uint8_t> hello(kGoldenV3HelloTxt, kGoldenV3HelloTxt + sizeof(kGoldenV3HelloTxt));
    const std::vector<uint8_t> empty(kGoldenV3EmptyBin, kGoldenV3EmptyBin + sizeof(kGoldenV3EmptyBin));
    const std::vector<uint8_t> one(kGoldenV3OneBin, kGoldenV3OneBin + sizeof(kGoldenV3OneBin));
    const std::vector<uint8_t> unicode(kGoldenV3UnicodeName, kGoldenV3UnicodeName + sizeof(kGoldenV3UnicodeName));

    expect(hello.size() == 108 && empty.size() == 96 && one.size() == 95 && unicode.size() == 125,
           "golden-v3-vector-sizes");

    // Structural layout pins on the committed byte offsets.
    expect(v3_layout_matches(hello, "hello.txt", 30, 20), "golden-v3-layout-hello");
    expect(v3_layout_matches(empty, "empty.bin", 0, 8), "golden-v3-layout-empty");
    expect(v3_layout_matches(one, "one.bin", 1, 9), "golden-v3-layout-one");
    expect(v3_layout_matches(unicode, kGoldenUnicodeNameUtf8, 21, 29), "golden-v3-layout-unicode-name");

    const std::vector<std::pair<std::string, std::pair<std::vector<uint8_t>, std::string>>> cases = {
        {"hello", {hello, "hello hello hello hello hello\n"}},
        {"empty", {empty, ""}},
        {"one", {one, "A"}},
        {"unicode", {unicode, "unicode name payload\n"}},
    };
    const std::vector<std::string> names = {"hello.txt", "empty.bin", "one.bin", kGoldenUnicodeNameUtf8};
    size_t index = 0;
    for (const auto &c : cases) {
        const std::string &tag = c.first;
        const std::vector<uint8_t> &bytes = c.second.first;
        const std::string &payload = c.second.second;
        const std::string &name = names[index++];
        const fs::path arc = dir / (tag + ".pipr");
        expect(write_bytes(arc, bytes), "golden-v3-write-" + tag);
        CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
        expect(t.rc == 0 && contains(t.output, "OK (SHA-256 verified)"), "golden-v3-forward-decode-" + tag);
        CmdResult info = run_pipr(pipr, "info " + shell_quote(arc));
        expect(info.rc == 0 && contains(info.output, "container_version=3") &&
               contains(info.output, "name=" + name) &&
               contains(info.output, "raw_size=" + std::to_string(payload.size())) &&
               contains(info.output, "archive_size=" + std::to_string(bytes.size())) &&
               contains(info.output, "backend=fast") &&
               contains(info.output, "solid=no") &&
               contains(info.output, "filters=no"),
               "golden-v3-info-fields-" + tag);
        // Default decode of a renamed copy must restore the embedded stored name.
        const fs::path work = dir / (tag + "_work");
        fs::create_directories(work);
        const fs::path renamed = work / "renamed-archive.pipr";
        std::error_code copy_ec;
        fs::copy_file(arc, renamed, fs::copy_options::overwrite_existing, copy_ec);
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(renamed));
        const std::vector<uint8_t> expected(payload.begin(), payload.end());
        std::vector<uint8_t> got;
        expect(!copy_ec && d.rc == 0 && read_bytes(work / name, got) && got == expected,
               "golden-v3-default-decode-restores-name-" + tag);
    }

    // Re-encoding the same leaf-named inputs in fast mode reproduces the exact
    // committed bytes.  This is the bitstream-stability half of the golden pin.
    struct ReencodeCase {
        std::string filename;
        std::string content;
        const std::vector<uint8_t> *golden;
        std::string tag;
    };
    const std::vector<ReencodeCase> reencodes = {
        {"hello.txt", "hello hello hello hello hello\n", &hello, "hello"},
        {"empty.bin", "", &empty, "empty"},
        {"one.bin", "A", &one, "one"},
        {kGoldenUnicodeNameUtf8, "unicode name payload\n", &unicode, "unicode"},
    };
    for (const ReencodeCase &rc : reencodes) {
        const fs::path work = dir / ("reencode_" + rc.tag);
        fs::create_directories(work);
        const fs::path input = work / rc.filename;
        const fs::path arc = work / "out.pipr";
        expect(write_bytes(input, std::vector<uint8_t>(rc.content.begin(), rc.content.end())),
               "golden-v3-reencode-input-" + rc.tag);
        CmdResult c = run_pipr(pipr, "c -q -f --mode fast --threads 1 " + shell_quote(input) + " " + shell_quote(arc));
        std::vector<uint8_t> produced;
        expect(c.rc == 0 && read_bytes(arc, produced) && produced == *rc.golden,
               "golden-v3-reencode-bitexact-" + rc.tag);
        CmdResult c8 = run_pipr(pipr, "c -q -f --mode fast --threads 8 -o " + shell_quote(work / "out8.pipr") + " " + shell_quote(input));
        std::vector<uint8_t> produced8;
        expect(c8.rc == 0 && read_bytes(work / "out8.pipr", produced8) && produced8 == *rc.golden,
               "golden-v3-threadcount-stable-" + rc.tag);
    }
}

// Filename-region corruption negatives and boundary positives.  Unresealed
// mutations must die at the header CRC-32; resealed hostile names must die at
// the strict validator; nothing may produce output or crash either way.
static void run_v3_filename_security(const fs::path &pipr, const fs::path &root) {
    const fs::path dir = root / "sec_filename";
    fs::create_directories(dir);
    const std::vector<uint8_t> golden(kGoldenV3HelloTxt, kGoldenV3HelloTxt + sizeof(kGoldenV3HelloTxt));
    const std::vector<uint8_t> raw_payload{'p', 'a', 'y', 'l', 'o', 'a', 'd', '\n'};

    auto write_case = [&](const std::string &tag, const std::vector<uint8_t> &bytes) {
        const fs::path p = dir / (tag + ".pipr");
        write_bytes(p, bytes);
        return p;
    };
    auto expect_rejected = [&](const std::string &tag, const fs::path &arc, const std::string &msg) {
        CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
        expect(t.rc != 0 && t.rc < 128 && contains(t.output, msg), "v3name-reject-" + tag);
        const fs::path outdir = dir / (tag + "_out");
        CmdResult d = run_pipr(pipr, "d -q -f " + shell_quote(arc) + " " + shell_quote(outdir));
        expect(d.rc != 0 && d.rc < 128 && !fs::exists(outdir), "v3name-reject-decode-" + tag);
    };

    // 1. Unresealed corruption inside the filename bytes and the length byte
    //    must be caught by the header CRC-32 that covers the filename region.
    {
        std::vector<uint8_t> b = golden;
        b[80] ^= 0x01u; // first filename byte
        const fs::path arc = write_case("flip-namebyte", b);
        CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
        expect(t.rc != 0 && contains(t.output, "header CRC-32"), "v3name-crc-covers-name-bytes");
    }
    {
        std::vector<uint8_t> b = golden;
        b[78] ^= 0x08u; // filename length byte itself
        const fs::path arc = write_case("flip-namelen", b);
        CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
        expect(t.rc != 0 && contains(t.output, "header CRC-32"), "v3name-crc-covers-name-length");
    }

    // 2. Resealed hostile names: the strict validator is the only boundary.
    const std::vector<std::pair<std::string, std::string>> hostile_names = {
        {"slash", "a/b.txt"},
        {"dotdot", ".."},
        {"dot", "."},
        {"utf8-lone-continuation", std::string("a\x80""b", 4)},
        {"utf8-overlong-slash", std::string("a\xc0\xaf", 3)},
        {"utf8-truncated-multibyte", std::string("a\xc3", 2)},
        {"utf8-surrogate", std::string("\xed\xa0\x80", 3)},
        {"utf8-out-of-range", std::string("\xf4\x90\x80\x80", 4)},
        {"utf8-bad-byte", std::string("a\xff""b", 3)},
        {"backslash", "a\\b.txt"},
        {"windows-traversal", "..\\x"},
        {"windows-unc", "\\\\server\\share"},
        {"drive-root", "C:"},
        {"drive-relative", "C:x"},
        {"drive-slash", "C:/x"},
        {"drive-backslash", "C:\\x"},
        {"nested-drive", "x/C:y"},
        {"less-than", "x/a<b"},
        {"greater-than", "x/a>b"},
        {"quote", "x/a\"b"},
        {"colon", "x/a:b"},
        {"question", "x/a?b"},
        {"star", "x/a*b"},
        {"pipe", "x/a|b"},
        {"device-con", "CON"},
        {"device-prn", "PRN"},
        {"device-aux-ext", "x/AUX.txt"},
        {"device-nul-lower", "x/nul.txt"},
        {"device-com1", "x/COM1"},
        {"device-lpt9", "x/lpt9.txt"},
        {"device-com-superscript", "x/COM\xc2\xb9"},
        {"device-lpt-superscript-ext", "x/LPT\xc2\xb3.txt"},
        {"control", std::string("a\x01""b", 3)},
        {"delete", std::string("a\x7f""b", 3)},
        {"trailing-dot", "name."},
        {"trailing-space", "name "},
    };
    for (const auto &[tag, hostile] : hostile_names) {
        const fs::path arc = write_case("hostile-" + tag, wrap_v3_ez_stored(raw_payload, hostile, false));
        expect_rejected(tag, arc, "unsafe or invalid PPR2 filename metadata");
    }
    {
        const std::string nul_name("a\0b", 3);
        const fs::path arc = write_case("hostile-nul", wrap_v3_ez_stored(raw_payload, nul_name, false));
        expect_rejected("nul", arc, "unsafe or invalid PPR2 filename metadata");
    }
    {
        // Empty filename metadata: length byte zero.
        const fs::path arc = write_case("hostile-empty", wrap_v3_ez_stored(raw_payload, "", false));
        expect_rejected("empty", arc, "empty PPR2 filename metadata");
    }
    {
        // Length byte claims more name bytes than the archive holds: the name
        // region would run past the end of the file.
        std::vector<uint8_t> b = golden;
        b.resize(82); // keep only 3 of the 9 name bytes
        b[78] = 9;
        const fs::path arc = write_case("hostile-truncated-region", b);
        expect_rejected("truncated-region", arc, "truncated PPR2 filename metadata");
    }
    {
        // FLAG_NAME is only legal in container version 3.
        const fs::path arc2 = write_case("hostile-name-in-v2", wrap_v3_ez_stored(raw_payload, "n.txt", false, 2));
        expect_rejected("name-in-v2", arc2, "unsupported PPR2 flag bits");
        const fs::path arc1 = write_case("hostile-name-in-v1", wrap_v3_ez_stored(raw_payload, "n.txt", false, 1));
        expect_rejected("name-in-v1", arc1, "unsupported PPR2 flag bits");
    }
    {
        // Unknown container versions and reserved flag bits.
        std::vector<uint8_t> b = wrap_v3_ez_stored(raw_payload, "n.txt", false);
        b[4] = 4;
        reseal_ppr2_header_crc(b);
        const fs::path arc = write_case("hostile-version4", b);
        expect_rejected("version4", arc, "unsupported PPR2 container version");
        std::vector<uint8_t> b0 = wrap_v3_ez_stored(raw_payload, "n.txt", false);
        b0[4] = 0;
        reseal_ppr2_header_crc(b0);
        const fs::path arc0 = write_case("hostile-version0", b0);
        expect_rejected("version0", arc0, "unsupported PPR2 container version");
        std::vector<uint8_t> bf = wrap_v3_ez_stored(raw_payload, "n.txt", false);
        bf[5] |= 0x80u;
        reseal_ppr2_header_crc(bf);
        const fs::path arcf = write_case("hostile-flag-bit7", bf);
        expect_rejected("flag-bit7", arcf, "unsupported PPR2 flag bits");
    }

    // 3. Boundary positives: 255-byte names are the committed maximum and a
    //    resealed benign rename must decode with the new default output name.
    {
        const std::string long_name(255, 'x');
        const fs::path arc = write_case("positive-255", wrap_v3_ez_stored(raw_payload, long_name, false));
        CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
        expect(t.rc == 0, "v3name-positive-255-byte-name");
        std::vector<uint8_t> b = wrap_v3_ez_stored(raw_payload, "renamed-ok.txt", false);
        expect(reseal_ppr2_header_crc(b), "v3name-reseal-helper-works");
        const fs::path work = dir / "resealed_work";
        fs::create_directories(work);
        const fs::path renamed = work / "anything.pipr";
        write_bytes(renamed, b);
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(renamed));
        std::vector<uint8_t> restored;
        expect(d.rc == 0 && read_bytes(work / "renamed-ok.txt", restored) && restored == raw_payload,
               "v3name-positive-resealed-rename-decodes");
    }
}

// Solid manifest (PSLD) hostile fixtures, driven both in-process through
// pipr_solid::parse_manifest/extract_stream and end-to-end through the shipped
// binary by wrapping the stream in a valid v3 EZ-stored solid container.  The
// end-to-end path is the important one: it proves the strict manifest layer is
// reached even when every outer integrity check passes.
static void run_solid_manifest_security(const fs::path &pipr, const fs::path &root) {
    const fs::path dir = root / "sec_manifest";
    fs::create_directories(dir);
    const uint32_t crc_x = pipr_solid::Crc32::compute((const uint8_t *)"x", 1);
    const uint32_t crc_y = pipr_solid::Crc32::compute((const uint8_t *)"y", 1);

    struct ManifestCase {
        std::string tag;
        std::vector<uint8_t> stream;
        std::string expect_error;
    };
    std::vector<ManifestCase> cases;

    // Positive control: a well-formed two-file v1 stream must parse, verify,
    // and extract both in-process and through the CLI.
    const std::vector<uint8_t> positive_stream = build_hostile_psld(
        {solid_file("a", 1, crc_x), solid_file("sub/b", 1, crc_y)},
        {'x', 'y'}, 1);

    // Entry-count abuse: counts beyond the hard cap and counts impossible for
    // the physical stream size are both rejected before entry parsing.
    cases.push_back({"count-huge-cap",
        build_hostile_psld({}, {}, 1, 2000000, 0), "corrupt solid entry count"});
    cases.push_back({"count-vs-stream-size",
        build_hostile_psld({}, {}, 1, 5, 0), "corrupt solid entry count"});

    // Amplification: one filtered entry declares a 17 MiB+1 original but only
    // a single stored byte, so the output/input ratio exceeds the safety limit
    // in a fixture of only a few dozen bytes.
    {
        HostileSolidEntry e;
        e.type_byte = 1 | 0x40; // file with per-file filter record
        e.path = "f";
        e.size = 17 * 1024 * 1024 + 1;
        e.crc32 = 0;
        e.filter_tail = true;
        e.filter_delta = 1 - (int64_t)e.size; // stored_size = 1
        e.filter_meta = {'M'};
        cases.push_back({"amplification-ratio",
            build_hostile_psld({e}, {'q'}, 2), "amplification"});
    }

    // Prefix conflict: a file path that is also a prefix of a descendant path.
    cases.push_back({"prefix-conflict-file-file",
        build_hostile_psld({solid_file("a", 1, crc_x), solid_file("a/b", 1, crc_y)}, {'x', 'y'}, 1),
        "conflicts with descendant"});
    // Same conflict reached through a deeper descendant.
    cases.push_back({"prefix-conflict-deep",
        build_hostile_psld({solid_file("a", 1, crc_x), solid_file("a/b/c", 1, crc_y)}, {'x', 'y'}, 1),
        "conflicts with descendant"});
    // ASCII case folding applies to ancestor conflicts as well as exact paths.
    cases.push_back({"prefix-conflict-case-insensitive",
        build_hostile_psld({solid_file("Foo", 1, crc_x), solid_file("foo/bar", 1, crc_y)}, {'x', 'y'}, 1),
        "conflicts with descendant"});

    // Duplicate paths, including exact duplicates and a file/dir pair.
    cases.push_back({"duplicate-file-path",
        build_hostile_psld({solid_file("a", 1, crc_x), solid_file("a", 1, crc_x)}, {'x', 'y'}, 1),
        "duplicate path"});
    {
        HostileSolidEntry d;
        d.type_byte = 2; // directory
        d.path = "a";
        d.size = 0;
        d.crc32 = 0;
        cases.push_back({"duplicate-file-dir-path",
            build_hostile_psld({solid_file("a", 1, crc_x), d}, {'x'}, 1),
            "duplicate path"});
    }

    // Lane/data accounting mismatches.
    cases.push_back({"data-size-overdeclared",
        build_hostile_psld({solid_file("a", 1, crc_x), solid_file("b", 1, crc_y)}, {'x', 'y', 'z'}, 1, UINT64_MAX, 3),
        "data-size mismatch"});
    cases.push_back({"payload-trailing-garbage",
        build_hostile_psld({solid_file("a", 1, crc_x)}, {'x', 'X'}, 1, UINT64_MAX, 1),
        "payload size mismatch"});
    cases.push_back({"payload-truncated",
        build_hostile_psld({solid_file("a", 2, crc_x)}, {'x'}, 1, UINT64_MAX, 2),
        "payload size mismatch"});

    // Cross-platform hostile path spellings.  These are format-level invalid
    // even though POSIX itself would treat some of them as ordinary bytes.
    const std::vector<std::pair<std::string, std::string>> hostile_paths = {
        {"backslash", "a\\b"},
        {"windows-traversal", "..\\x"},
        {"windows-unc", "\\\\server\\share"},
        {"drive-root", "C:"},
        {"drive-relative", "C:x"},
        {"drive-slash", "C:/x"},
        {"drive-backslash", "C:\\x"},
        {"nested-drive", "x/C:y"},
        {"less-than", "x/a<b"},
        {"greater-than", "x/a>b"},
        {"quote", "x/a\"b"},
        {"colon", "x/a:b"},
        {"question", "x/a?b"},
        {"star", "x/a*b"},
        {"pipe", "x/a|b"},
        {"device-con", "x/CON"},
        {"device-prn", "x/PRN"},
        {"device-aux-ext", "x/AUX.txt"},
        {"device-nul-lower", "x/nul.txt"},
        {"device-com1", "x/COM1"},
        {"device-lpt9", "x/lpt9.txt"},
        {"device-com-superscript", "x/COM\xc2\xb9"},
        {"device-lpt-superscript-ext", "x/LPT\xc2\xb3.txt"},
        {"control-byte", std::string("a\x01""b", 3)},
        {"delete-byte", std::string("a\x7f""b", 3)},
        {"trailing-dot", "x/name."},
        {"trailing-space", "x/name "},
        {"invalid-utf8", std::string("bad\xc0\xaf", 6)},
    };
    for (const auto &[tag, hostile_path] : hostile_paths) {
        HostileSolidEntry e = solid_file(hostile_path, 1, crc_x);
        cases.push_back({"path-" + tag, build_hostile_psld({e}, {'x'}, 1), "archive path"});
    }

    // Field validation inside entries.
    {
        HostileSolidEntry e = solid_file("a", 1, crc_x);
        e.mode = 01000; // setuid bit is outside the 0777 permission mask
        cases.push_back({"mode-bits-too-wide", build_hostile_psld({e}, {'x'}, 1), "corrupt solid manifest entry"});
    }
    {
        HostileSolidEntry e = solid_file("a", 1, crc_x);
        e.nsec = 1000000000; // nanoseconds must be < 1e9
        cases.push_back({"nsec-overflow", build_hostile_psld({e}, {'x'}, 1), "corrupt solid manifest entry"});
    }
    {
        HostileSolidEntry e = solid_file("a", 1, crc_x);
        e.path_len_override = 0;
        cases.push_back({"zero-path-length", build_hostile_psld({e}, {'x'}, 1), "corrupt solid manifest entry"});
    }
    {
        HostileSolidEntry e = solid_file("a", 1, crc_x);
        e.type_byte = 3; // not a defined base type
        cases.push_back({"invalid-entry-type", build_hostile_psld({e}, {'x'}, 1), "invalid solid entry type"});
    }
    {
        HostileSolidEntry e = solid_file("a", 1, crc_x);
        e.type_byte = 1 | 0x08; // undefined entry flag bit inside 0x3c mask
        cases.push_back({"undefined-entry-flag", build_hostile_psld({e}, {'x'}, 1), "invalid solid entry type"});
    }
    {
        HostileSolidEntry d;
        d.type_byte = 2;
        d.path = "dir";
        d.size = 1;      // directories carry no size
        d.crc32 = crc_x; // and no CRC
        cases.push_back({"directory-with-file-metadata", build_hostile_psld({d}, {'x'}, 1),
            "directory entry carries file data metadata"});
    }
    {
        // Truncated stream: entry record cut off mid-path.
        std::vector<uint8_t> truncated = build_hostile_psld({solid_file("abcdef", 1, crc_x)}, {'x'}, 1);
        truncated.resize(truncated.size() - 3);
        cases.push_back({"truncated-mid-entry", truncated, ""}); // any parse failure is acceptable
    }

    // Dedup abuse (v2 streams): self reference, chain through another dedup
    // entry, below the 64-byte minimum, size/CRC mismatch, forward reference.
    const std::vector<uint8_t> big = deterministic_bytes(100, 4242);
    const uint32_t crc_big = pipr_solid::Crc32::compute(big.data(), big.size());
    const auto sha_big = pipr_solid::Sha256::compute(big.data(), big.size());
    auto dedup_entry = [&](const std::string &path, uint64_t dup_of, uint32_t crc) {
        HostileSolidEntry e = solid_file(path, 100, crc);
        e.type_byte = 1 | 0x04; // ENTRY_FLAG_DEDUP
        e.dedup_tail = true;
        e.dup_of = dup_of;
        e.dedup_sha = sha_big;
        return e;
    };
    cases.push_back({"dedup-self-reference",
        build_hostile_psld({solid_file("a", 100, crc_big), dedup_entry("b", 1, crc_big)}, big, 2),
        "not a prior manifest entry"});
    {
        HostileSolidEntry chain = dedup_entry("c", 1, crc_big);
        cases.push_back({"dedup-chain-through-dedup",
            build_hostile_psld({solid_file("a", 100, crc_big), dedup_entry("b", 0, crc_big), chain}, big, 2),
            "not a canonical file"});
    }
    cases.push_back({"dedup-forward-reference",
        build_hostile_psld({dedup_entry("b", 1, crc_big), solid_file("a", 100, crc_big)}, big, 2),
        "not a prior manifest entry"});
    {
        HostileSolidEntry small = solid_file("s", 100, crc_big);
        small.size = 32; // dedup entries must reference >= 64-byte payloads
        small.type_byte = 1 | 0x04;
        small.dedup_tail = true;
        small.dup_of = 0;
        small.dedup_sha = sha_big;
        HostileSolidEntry canon = solid_file("a", 32, pipr_solid::Crc32::compute(big.data(), 32));
        std::vector<uint8_t> lane(big.begin(), big.begin() + 32);
        cases.push_back({"dedup-below-64-minimum",
            build_hostile_psld({canon, small}, lane, 2), "below 64-byte minimum"});
    }
    cases.push_back({"dedup-crc-mismatch",
        build_hostile_psld({solid_file("a", 100, crc_big), dedup_entry("b", 0, crc_big ^ 1)}, big, 2),
        "size/CRC mismatch"});
    {
        // Dedup in a v1 stream is not legal at all.
        cases.push_back({"dedup-in-v1",
            build_hostile_psld({solid_file("a", 100, crc_big), dedup_entry("b", 0, crc_big)}, big, 1),
            "v1"});
    }

    // Positive control first: in-process parse, verify, extract.
    {
        pipr_solid::ParseResult parsed = pipr_solid::parse_manifest(positive_stream.data(), positive_stream.size());
        expect(parsed.ok, "manifest-positive-parse-inprocess");
        std::string verify_error;
        expect(parsed.ok && pipr_solid::verify_file_crcs(positive_stream.data(), positive_stream.size(), parsed, verify_error),
               "manifest-positive-crc-verify-inprocess");
        const fs::path outdir = dir / "positive_inprocess";
        pipr_solid::ExtractResult ex = pipr_solid::extract_stream(positive_stream.data(), positive_stream.size(), outdir);
        std::vector<uint8_t> got_a, got_b;
        expect(ex.ok && read_bytes(outdir / "a", got_a) && got_a == std::vector<uint8_t>{'x'} &&
               read_bytes(outdir / "sub/b", got_b) && got_b == std::vector<uint8_t>{'y'},
               "manifest-positive-extract-inprocess");
    }

    // In-process: every hostile fixture must fail parse, and none may write.
    for (const ManifestCase &mc : cases) {
        pipr_solid::ParseResult parsed = pipr_solid::parse_manifest(mc.stream.data(), mc.stream.size());
        expect(!parsed.ok && (mc.expect_error.empty() || contains(parsed.error, mc.expect_error)),
               "manifest-reject-inprocess-" + mc.tag);
        const fs::path outdir = dir / ("inproc_" + mc.tag);
        pipr_solid::ExtractResult ex = pipr_solid::extract_stream(mc.stream.data(), mc.stream.size(), outdir);
        expect(!ex.ok, "manifest-reject-extract-inprocess-" + mc.tag);
    }

    // End-to-end through the shipped binary: wrap each stream in a valid v3
    // solid container so all outer checksums pass, then `pipr t` must fail at
    // the strict manifest layer and `pipr d` must refuse extraction.
    auto wrap_solid = [&](const std::vector<uint8_t> &stream) {
        return wrap_v3_ez_stored(stream, "mtree", true);
    };
    {
        const fs::path arc = dir / "positive.pipr";
        write_bytes(arc, wrap_solid(positive_stream));
        CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
        expect(t.rc == 0 && contains(t.output, "per-file CRC-32 verified"), "manifest-positive-cli-test");
        const fs::path outdir = dir / "positive_out";
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(arc) + " " + shell_quote(outdir));
        std::vector<uint8_t> got_a, got_b;
        expect(d.rc == 0 && read_bytes(outdir / "a", got_a) && got_a == std::vector<uint8_t>{'x'} &&
               read_bytes(outdir / "sub/b", got_b) && got_b == std::vector<uint8_t>{'y'},
               "manifest-positive-cli-extract");
    }
    // Legitimate dedup is a positive control too: fan-out must round-trip.
    {
        HostileSolidEntry canon = solid_file("canon.bin", 100, crc_big);
        HostileSolidEntry dup = dedup_entry("copy.bin", 0, crc_big);
        const std::vector<uint8_t> legit = build_hostile_psld({canon, dup}, big, 2);
        const fs::path arc = dir / "dedup-legit.pipr";
        write_bytes(arc, wrap_solid(legit));
        CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
        const fs::path outdir = dir / "dedup_legit_out";
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(arc) + " " + shell_quote(outdir));
        std::vector<uint8_t> got;
        expect(t.rc == 0 && d.rc == 0 && read_bytes(outdir / "copy.bin", got) && got == big,
               "manifest-positive-dedup-roundtrip");
    }
    for (const ManifestCase &mc : cases) {
        const fs::path arc = dir / ("cli_" + mc.tag + ".pipr");
        write_bytes(arc, wrap_solid(mc.stream));
        CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
        expect(t.rc != 0 && t.rc < 128 &&
               (mc.expect_error.empty() || contains(t.output, mc.expect_error) ||
                contains(t.output, "solid")),
               "manifest-reject-cli-" + mc.tag);
        const fs::path outdir = dir / ("cli_out_" + mc.tag);
        CmdResult d = run_pipr(pipr, "d -q -f " + shell_quote(arc) + " " + shell_quote(outdir));
        expect(d.rc != 0 && d.rc < 128, "manifest-reject-cli-decode-" + mc.tag);
    }
}

// Extraction hardening: duplicate input roots, output self-collision, and the
// filesystem-level refuse-to-overwrite/symlink/non-directory defenses.
static void run_extraction_hardening_security(const fs::path &pipr, const fs::path &root) {
    const fs::path dir = root / "sec_extract";
    fs::create_directories(dir);
    const uint32_t crc_x = pipr_solid::Crc32::compute((const uint8_t *)"x", 1);

    // -- Duplicate roots: two inputs whose leaf names collide must fail pack.
    {
        fs::create_directories(dir / "duproot" / "one" / "same");
        fs::create_directories(dir / "duproot" / "two" / "same");
        write_text(dir / "duproot" / "one" / "same" / "f.txt", "one\n");
        write_text(dir / "duproot" / "two" / "same" / "f.txt", "two\n");
        CmdResult c = run_pipr(pipr, "c --mode fast -f -o " + shell_quote(dir / "duproot.pipr") + " " +
                               shell_quote(dir / "duproot" / "one" / "same") + " " +
                               shell_quote(dir / "duproot" / "two" / "same"));
        expect(c.rc != 0 && contains(c.output, "multiple inputs produce the same archive path"),
               "extract-duplicate-roots-rejected");
        // File + directory with the same leaf name collide identically.
        write_text(dir / "duproot" / "one" / "leaf", "file\n");
        fs::create_directories(dir / "duproot" / "two" / "leaf");
        CmdResult c2 = run_pipr(pipr, "c --mode fast -f -o " + shell_quote(dir / "duproot2.pipr") + " " +
                                shell_quote(dir / "duproot" / "one" / "leaf") + " " +
                                shell_quote(dir / "duproot" / "two" / "leaf"));
        expect(c2.rc != 0 && contains(c2.output, "multiple inputs produce the same archive path"),
               "extract-duplicate-roots-file-dir-rejected");
        // In-process pin of the same pack-level rejection.
        pipr_solid::PackResult pr = pipr_solid::pack_inputs(
            {dir / "duproot" / "one" / "same", dir / "duproot" / "two" / "same"});
        expect(!pr.ok && contains(pr.error, "multiple inputs produce the same archive path"),
               "extract-duplicate-roots-inprocess");
        // Case-only differences collide on Windows filesystems even when they
        // are distinct POSIX filenames, so the portable format rejects them too.
        const std::vector<uint8_t> case_stream = build_hostile_psld(
            {solid_file("same/Foo.txt", 1, crc_x), solid_file("same/foo.txt", 1, crc_x)}, {'x', 'y'}, 1);
        pipr_solid::ParseResult case_parse = pipr_solid::parse_manifest(case_stream.data(), case_stream.size());
        expect(!case_parse.ok && contains(case_parse.error, "case-colliding"),
               "extract-case-colliding-paths-rejected");
        // Positive control: distinct leaf names pack fine.
        CmdResult cok = run_pipr(pipr, "c --mode fast -f -o " + shell_quote(dir / "dupok.pipr") + " " +
                                 shell_quote(dir / "duproot" / "one" / "same") + " " +
                                 shell_quote(dir / "duproot" / "two" / "leaf"));
        expect(cok.rc == 0, "extract-distinct-roots-positive");
    }

    // -- Self-collision: a single-file archive whose embedded stored name is
    //    exactly the archive's own filename must never overwrite itself, with
    //    or without -f.
    {
        const fs::path sc = dir / "selfcoll";
        fs::create_directories(sc);
        write_text(sc / "self.pipr", "payload that must not clobber the archive\n");
        CmdResult c = run_pipr(pipr, "c -q -f --mode fast -o " + shell_quote(sc / "staged.pipr") + " " + shell_quote(sc / "self.pipr"));
        expect(c.rc == 0, "selfcoll-archive-created");
        // Rename the archive over the input file: now self.pipr IS the archive
        // and its embedded stored name is also "self.pipr".
        std::vector<uint8_t> archive_bytes;
        expect(read_bytes(sc / "staged.pipr", archive_bytes), "selfcoll-archive-read");
        write_bytes(sc / "self.pipr", archive_bytes);
        fs::remove(sc / "staged.pipr");
        CmdResult d = run_pipr(pipr, "d " + shell_quote(sc / "self.pipr"));
        expect(d.rc != 0 && contains(d.output, "refusing to overwrite the input archive"),
               "selfcoll-single-default-refused");
        CmdResult df = run_pipr(pipr, "d -f " + shell_quote(sc / "self.pipr"));
        expect(df.rc != 0 && contains(df.output, "refusing to overwrite the input archive"),
               "selfcoll-single-force-refused");
        std::vector<uint8_t> after;
        expect(read_bytes(sc / "self.pipr", after) && after == archive_bytes,
               "selfcoll-archive-bytes-untouched");
        // Positive control: the same archive bytes under a non-colliding
        // archive filename decode fine and restore the stored name.
        const fs::path sc2 = dir / "selfcoll_ok";
        fs::create_directories(sc2);
        write_bytes(sc2 / "renamed.pipr", archive_bytes);
        CmdResult dok = run_pipr(pipr, "d -q " + shell_quote(sc2 / "renamed.pipr"));
        std::string restored;
        expect(dok.rc == 0 && read_text_file(sc2 / "self.pipr", restored) &&
               restored == "payload that must not clobber the archive\n",
               "selfcoll-positive-decodes");
    }

    // -- Destination-level defenses (in-process): a symlinked destination is
    //    never followed and a non-directory destination is never written into.
    {
        const std::vector<uint8_t> stream = build_hostile_psld({solid_file("f", 1, crc_x)}, {'x'}, 1);
        const fs::path base = dir / "dstdefense";
        fs::create_directories(base / "real");
        expect(create_symlink_path(base / "real", base / "linkdest", true),
               "extract-destination-link-fixture-created");
        pipr_solid::ExtractResult ex1 = pipr_solid::extract_stream(stream.data(), stream.size(), base / "linkdest");
        expect(!ex1.ok && contains(ex1.error, "destination is a symlink") && !fs::exists(base / "real" / "f"),
               "extract-destination-symlink-refused");
        write_text(base / "filedest", "not a directory");
        pipr_solid::ExtractResult ex2 = pipr_solid::extract_stream(stream.data(), stream.size(), base / "filedest");
        std::string kept;
        expect(!ex2.ok && contains(ex2.error, "destination is not a directory") &&
               read_text_file(base / "filedest", kept) && kept == "not a directory",
               "extract-destination-non-directory-refused");
    }

    // -- Solid self-collision: a solid archive whose embedded root name equals
    //    the archive filename is uniqueified rather than merged or refused,
    //    and -f still refuses outright.
    {
        const fs::path sc = dir / "solidself";
        fs::create_directories(sc / "tree.pipr");
        write_text(sc / "tree.pipr" / "inside.txt", "solid self collision\n");
        CmdResult c = run_pipr(pipr, "c -q -f --mode fast -o " + shell_quote(sc / "staged.pipr") + " " + shell_quote(sc / "tree.pipr"));
        expect(c.rc == 0, "solidself-archive-created");
        std::error_code ec;
        fs::remove_all(sc / "tree.pipr", ec);
        fs::copy_file(sc / "staged.pipr", sc / "tree.pipr", fs::copy_options::overwrite_existing, ec);
        fs::remove(sc / "staged.pipr");
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(sc / "tree.pipr"));
        expect(!ec && d.rc == 0 && fs::exists(sc / "tree 2.pipr" / "inside.txt") &&
               fs::is_regular_file(sc / "tree.pipr"),
               "solidself-default-uniqueified");
        CmdResult df = run_pipr(pipr, "d -f " + shell_quote(sc / "tree.pipr"));
        expect(df.rc != 0 && contains(df.output, "refusing to overwrite the input archive"),
               "solidself-force-refused");
    }

    // -- Filesystem-level extraction defenses driven through hand-built solid
    //    archives: pre-existing files are never overwritten, symlinks in the
    //    way are never followed, non-directories block descent.
    const std::vector<uint8_t> one_file_stream = build_hostile_psld({solid_file("f", 1, crc_x)}, {'x'}, 1);
    const std::vector<uint8_t> one_file_archive = wrap_v3_ez_stored(one_file_stream, "one", true);
    write_bytes(dir / "one.pipr", one_file_archive);
    {
        const fs::path outdir = dir / "xh_overwrite" / "out";
        fs::create_directories(outdir);
        write_text(outdir / "f", "precious");
        CmdResult d = run_pipr(pipr, "d -q -f " + shell_quote(dir / "one.pipr") + " " + shell_quote(outdir));
        std::string kept;
        expect(d.rc != 0 && contains(d.output, "refusing to overwrite existing path") &&
               read_text_file(outdir / "f", kept) && kept == "precious",
               "extract-never-overwrites-existing-file");
    }
    {
        const fs::path outdir = dir / "xh_symlink" / "out";
        fs::create_directories(outdir);
        expect(create_symlink_path(dir / "xh_symlink", outdir / "f", true),
               "extract-path-link-fixture-created");
        CmdResult d = run_pipr(pipr, "d -q -f " + shell_quote(dir / "one.pipr") + " " + shell_quote(outdir));
        pipr_os::FileStat st {};
        expect(d.rc != 0 && contains(d.output, "symlink") &&
               pipr_os::lstat_path(outdir / "f", st) == 0 && S_ISLNK(st.st_mode) &&
               !fs::exists(dir / "xh_symlink" / "f"),
               "extract-never-follows-symlink-in-path");
    }
    {
        // A symlinked PARENT component must also be rejected even though the
        // leaf itself does not exist yet.
        const fs::path base = dir / "xh_parentlink";
        fs::create_directories(base / "real");
        fs::create_directories(base / "out");
        expect(create_symlink_path(base / "real", base / "out" / "sub", true),
               "extract-parent-link-fixture-created");
        const std::vector<uint8_t> stream = build_hostile_psld({solid_file("sub/f", 1, crc_x)}, {'x'}, 1);
        write_bytes(dir / "sublink.pipr", wrap_v3_ez_stored(stream, "subarc", true));
        CmdResult d = run_pipr(pipr, "d -q -f " + shell_quote(dir / "sublink.pipr") + " " + shell_quote(base / "out"));
        expect(d.rc != 0 && contains(d.output, "symlink") && !fs::exists(base / "real" / "f"),
               "extract-never-follows-symlink-parent");
    }
    {
        const fs::path outdir = dir / "xh_nondir" / "out";
        fs::create_directories(outdir);
        write_text(outdir / "a", "blocker");
        const std::vector<uint8_t> stream = build_hostile_psld({solid_file("a/b", 1, crc_x)}, {'x'}, 1);
        write_bytes(dir / "nested.pipr", wrap_v3_ez_stored(stream, "nested", true));
        CmdResult d = run_pipr(pipr, "d -q -f " + shell_quote(dir / "nested.pipr") + " " + shell_quote(outdir));
        expect(d.rc != 0 && contains(d.output, "non-directory blocks"),
               "extract-non-directory-blocks-descent");
    }
    {
        // Default solid decode never merges into an existing directory.
        const fs::path work = dir / "xh_nomerge";
        fs::create_directories(work / "src");
        write_text(work / "src" / "f.txt", "content\n");
        CmdResult c = run_pipr(pipr, "c -q -f --mode fast -o " + shell_quote(work / "staged.pipr") + " " + shell_quote(work / "src"));
        expect(c.rc == 0, "nomerge-archive-created");
        fs::create_directories(work / "src 2");
        // Decode beside a pre-existing directory carrying the stored root name.
        const fs::path play = dir / "xh_nomerge_play";
        fs::create_directories(play / "src");
        write_text(play / "src" / "keep.txt", "keep");
        std::error_code copy_ec;
        fs::copy_file(work / "staged.pipr", play / "renamed.pipr", fs::copy_options::overwrite_existing, copy_ec);
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(play / "renamed.pipr"));
        std::string kept;
        expect(d.rc == 0 && fs::exists(play / "src 2" / "f.txt") &&
               read_text_file(play / "src" / "keep.txt", kept) && kept == "keep",
               "extract-default-solid-never-merges");
    }
}

// Unicode/control filename escaping.  Stored names round-trip byte-exactly,
// but every terminal-facing rendering of them must escape control characters
// and Unicode bidi/isolate controls so a hostile archive cannot inject
// terminal control sequences through `info` output.
static void run_filename_escaping_security(const fs::path &pipr, const fs::path &root) {
    const fs::path dir = root / "sec_escaping";
    fs::create_directories(dir);
    static constexpr char hexd[] = "0123456789abcdef";

    // Representative control bytes across the whole C0 range plus DEL.
#ifndef _WIN32
    for (uint8_t c : {0x01, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x1b, 0x1f, 0x7f}) {
        std::string leaf = "a";
        leaf.push_back((char)c);
        leaf += "b.txt";
        const fs::path input = dir / leaf;
        if (!write_text(input, "escape fixture")) {
            expect(false, "escape-fixture-unwritable");
            continue;
        }
        const fs::path arc = dir / ("esc_" + std::to_string(c) + ".pipr");
        CmdResult cc = run_pipr(pipr, "c -q -f --mode fast -o " + shell_quote(arc) + " " + shell_quote(input));
        CmdResult info = run_pipr(pipr, "info " + shell_quote(arc));
        std::string want = "name=a\\x";
        want.push_back(hexd[c >> 4]);
        want.push_back(hexd[c & 15]);
        want += "b.txt";
        // Control bytes are not portable stored names.  Creation must reject
        // them before an archive exists rather than relying on display escaping.
        expect(cc.rc != 0, "escape-control-byte-0x" + std::to_string(c) + (cc.rc != 0 ? "" : (":unexpectedly accepted")));
        fs::remove(input);
    }
#endif

    // Bidi direction overrides and isolates are escaped as \uXXXX lowercase.
    const std::vector<std::pair<std::string, std::string>> bidi_cases = {
        {"\xe2\x80\xaa", "\\u202a"}, {"\xe2\x80\xab", "\\u202b"}, {"\xe2\x80\xac", "\\u202c"},
        {"\xe2\x80\xad", "\\u202d"}, {"\xe2\x80\xae", "\\u202e"},
        {"\xe2\x81\xa6", "\\u2066"}, {"\xe2\x81\xa7", "\\u2067"},
        {"\xe2\x81\xa8", "\\u2068"}, {"\xe2\x81\xa9", "\\u2069"},
    };
    size_t bidi_index = 0;
    for (const auto &[cp, want] : bidi_cases) {
        const std::string leaf = "pre" + cp + "post.txt";
        const fs::path input = dir / leaf;
        write_text(input, "bidi fixture");
        const fs::path arc = dir / ("bidi_" + std::to_string(bidi_index++) + ".pipr");
        CmdResult cc = run_pipr(pipr, "c -q -f --mode fast -o " + shell_quote(arc) + " " + shell_quote(input));
        CmdResult info = run_pipr(pipr, "info " + shell_quote(arc));
        const bool raw_absent = info.output.find(cp) == std::string::npos;
        expect(cc.rc == 0 && info.rc == 0 && contains(info.output, "name=pre" + want + "post.txt") && raw_absent,
               "escape-bidi-" + want);
        fs::remove(input);
    }

    // Double quote and backslash are non portable Windows filename bytes, so
    // creation rejects them before display escaping is involved.  Ordinary
    // printable UTF-8 (including non-ASCII letters and CJK) passes through.
    {
        const std::string leaf = "a\"b.txt";
        const fs::path input = dir / leaf;
        write_text(input, "quote fixture");
        const fs::path arc = dir / "quote.pipr";
        CmdResult cc = run_pipr(pipr, "c -q -f --mode fast -o " + shell_quote(arc) + " " + shell_quote(input));
        expect(cc.rc != 0 && !fs::exists(arc), "windows-punctuation-quote-rejected");
        fs::remove(input);
    }
    {
        const std::string leaf = "h\xc3\xa9llo \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x98\x80.txt";
        const fs::path input = dir / leaf;
        write_text(input, "unicode fixture");
        const fs::path arc = dir / "unicode.pipr";
        CmdResult cc = run_pipr(pipr, "c -q -f --mode fast -o " + shell_quote(arc) + " " + shell_quote(input));
        CmdResult info = run_pipr(pipr, "info " + shell_quote(arc));
        expect(cc.rc == 0 && info.rc == 0 && contains(info.output, "name=" + leaf),
               "escape-printable-utf8-passthrough");
        // And the stored name survives the full container round-trip.
        const fs::path work = dir / "unicode_rt";
        fs::create_directories(work);
        write_bytes(work / "renamed.pipr", read_bytes_ok(arc));
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(work / "renamed.pipr"));
        expect(d.rc == 0 && compare_files(input, work / leaf),
               "escape-unicode-roundtrip-byte-exact");
    }
}

// Hostile ZIP importer fixtures beyond the existing traversal/symlink/truncation
// coverage: path canonicalization, type confusion, duplicate/colliding entries,
// resource limits, central-directory inconsistencies, permission sanitization,
// and the transactional staging cleanup invariant.
#ifndef PIPR_NO_ZIP_READ
static void run_zip_hostile_security(const fs::path &pipr, const fs::path &root) {
    const fs::path dir = root / "sec_zip";
    fs::create_directories(dir);

    auto run_zip_case = [&](const std::string &tag, std::vector<uint8_t> bytes,
                            const std::string &expect_msg, bool check_msg = true) {
        const fs::path zpath = dir / (tag + ".zip");
        write_bytes(zpath, bytes);
        const fs::path outdir = dir / (tag + "_out");
        CmdResult r = run_pipr(pipr, "d -q " + shell_quote(zpath) + " " + shell_quote(outdir));
        const bool msg_ok = !check_msg || contains(r.output, expect_msg);
        expect(r.rc != 0 && r.rc < 128 && msg_ok && !fs::exists(outdir),
               "zip-reject-" + tag + (msg_ok ? "" : (":unexpected-message:" + r.output)));
        // Transactional staging invariant: no .pipr-unzip-* residue may be
        // left beside the archive whether extraction failed early or late.
        expect(!dir_contains_staging_residue(dir), "zip-no-staging-residue-" + tag);
    };

    // Positive control: nested two-file archive with an explicit directory
    // entry round-trips byte-exactly.
    {
        std::vector<uint8_t> z = build_hostile_zip({
            zent("root/", {}, (040755u << 16)),
            zent("root/a.txt", {'a', 'l', 'p', 'h', 'a', '\n'}, (0100644u << 16)),
            zent("root/sub/b.txt", {'b', 'e', 't', 'a', '\n'}, (0100644u << 16)),
        });
        const fs::path zpath = dir / "positive.zip";
        write_bytes(zpath, z);
        const fs::path outdir = dir / "positive_out";
        CmdResult r = run_pipr(pipr, "d -q " + shell_quote(zpath) + " " + shell_quote(outdir));
        std::vector<uint8_t> a, b;
        expect(r.rc == 0 && read_bytes(outdir / "a.txt", a) && a == std::vector<uint8_t>{'a','l','p','h','a','\n'} &&
               read_bytes(outdir / "sub/b.txt", b) && b == std::vector<uint8_t>{'b','e','t','a','\n'},
               "zip-positive-roundtrip");
    }

    // A UTF-8 directory marked only by a trailing slash remains valid in the C
    // locale even when libarchive reports its pathname conversion warning.
    {
        const std::string unicode_dir = "root/\xc3\xbc/";
        HostileZipEntry directory = zent(unicode_dir, {});
        directory.flags = 1u << 11;
        HostileZipEntry file = zent(unicode_dir + "file.txt", {'x'});
        file.flags = 1u << 11;
        const std::string private_dir = unicode_dir + "priv\xc3\xa9/";
        HostileZipEntry private_directory = zent(private_dir, {}, 0700u << 16);
        private_directory.flags = 1u << 11;
        HostileZipEntry private_file = zent(private_dir + "secret.txt", {'s'});
        private_file.flags = 1u << 11;
        const std::string regular_typed_dir = unicode_dir + "regular\xc3\xa9/";
        HostileZipEntry regular_typed_directory = zent(regular_typed_dir, {}, 0100600u << 16);
        regular_typed_directory.flags = 1u << 11;
        HostileZipEntry regular_typed_file = zent(regular_typed_dir + "file.txt", {'r'});
        regular_typed_file.flags = 1u << 11;
        std::vector<uint8_t> z = build_hostile_zip({directory, file, private_directory, private_file,
                                                    regular_typed_directory, regular_typed_file});
        const fs::path zpath = dir / "unicode-dir-locale.zip";
        write_bytes(zpath, z);
        const fs::path outdir = dir / "unicode_dir_locale_out";
        const std::string base = "LC_ALL=C " + pipr_cmd(pipr) + " ";
        CmdResult tst = run_cmd(base + "t -q " + shell_quote(zpath));
        CmdResult ex = run_cmd(base + "d -q " + shell_quote(zpath) + " " + shell_quote(outdir));
        std::vector<uint8_t> payload;
        struct stat directory_stat {};
        struct stat private_stat {};
        struct stat regular_typed_stat {};
        const bool stat_ok = ::stat((outdir / "\xc3\xbc").c_str(), &directory_stat) == 0;
        const bool private_stat_ok = ::stat((outdir / "\xc3\xbc" / "priv\xc3\xa9").c_str(), &private_stat) == 0;
        const bool regular_typed_stat_ok = ::stat((outdir / "\xc3\xbc" / "regular\xc3\xa9").c_str(), &regular_typed_stat) == 0;
        expect(tst.rc == 0 && ex.rc == 0 &&
               read_bytes(outdir / "\xc3\xbc" / "file.txt", payload) && payload == std::vector<uint8_t>{'x'} &&
               stat_ok && (directory_stat.st_mode & 0777) == 0755 &&
               private_stat_ok && (private_stat.st_mode & 0777) == 0700 &&
               regular_typed_stat_ok && (regular_typed_stat.st_mode & 0777) == 0700,
               "zip-unicode-directory-c-locale");
    }

    // DOS read-only attributes remain read-only even without Unix mode bits.
    {
        HostileZipEntry readonly = zent("readonly.txt", {'r'}, 1);
        readonly.creator_system = 0;
        std::vector<uint8_t> z = build_hostile_zip({readonly});
        const fs::path zpath = dir / "dos-readonly.zip";
        write_bytes(zpath, z);
        const fs::path outdir = dir / "dos_readonly_out";
        CmdResult ex = run_pipr(pipr, "d -q " + shell_quote(zpath) + " " + shell_quote(outdir));
        struct stat file_stat {};
        const bool stat_ok = ::stat((outdir / "readonly.txt").c_str(), &file_stat) == 0;
        expect(ex.rc == 0 && stat_ok && (file_stat.st_mode & 0777) == 0444,
               "zip-dos-readonly-permissions");
    }

    // Extraction refuses a shared output parent whose missing sticky bit would
    // let another local user move the staging leaf.
    {
        const fs::path zpath = dir / "positive.zip";
        const fs::path shared = dir / "shared_parent";
        fs::create_directories(shared);
        ::chmod(shared.c_str(), 0777);
        CmdResult ex = run_pipr(pipr, "d -q " + shell_quote(zpath) + " " + shell_quote(shared / "out"));
        expect(ex.rc != 0 && contains(ex.output, "without the sticky bit"),
               "zip-rejects-shared-nonsticky-parent");
        ::chmod(shared.c_str(), 0755);
    }

    // Symlink targets are metadata to libarchive, so pipr validates their
    // compressed payload independently.  Flip one physical target byte while
    // leaving the central-directory CRC intact.
    {
        const std::vector<uint8_t> target{'z', 'z', 'z', 'z', 'z', 'z', 'z', 'z'};
        std::vector<uint8_t> z = build_hostile_zip({
            zent("root/file.txt", {'x'}, (0100644u << 16)),
            zent("root/link", target, (0120777u << 16)),
        });
        const auto at = std::search(z.begin(), z.end(), target.begin(), target.end());
        expect(at != z.end(), "zip-corrupt-symlink-fixture-target-found");
        if (at != z.end()) *at ^= 1;
        const fs::path zpath = dir / "corrupt-symlink.zip";
        write_bytes(zpath, z);
        CmdResult ex = run_pipr(pipr, "d -q " + shell_quote(zpath) + " " + shell_quote(dir / "corrupt_link_out"));
        CmdResult tst = run_pipr(pipr, "t -q " + shell_quote(zpath));
        expect(ex.rc != 0 && contains(ex.output, "symlink target CRC") &&
                   !fs::exists(dir / "corrupt_link_out") && tst.rc != 0 &&
                   contains(tst.output, "symlink target CRC"),
               "zip-corrupt-symlink-target-crc-rejected");
    }

    // Path canonicalization negatives.
    run_zip_case("absolute", build_hostile_zip({zent("/etc/evil.txt", {'x'})}), "absolute ZIP entry path");
    run_zip_case("drive-letter-slash", build_hostile_zip({zent("C:/evil.txt", {'x'})}), "drive-letter-like");
    run_zip_case("drive-letter-noslash", build_hostile_zip({zent("C:evil.txt", {'x'})}), "drive-letter-like");
    run_zip_case("dot-component", build_hostile_zip({zent("a/./b.txt", {'x'})}), "empty, dot, or dotdot");
    run_zip_case("empty-component", build_hostile_zip({zent("a//b.txt", {'x'})}), "empty, dot, or dotdot");
    run_zip_case("dotdot-deep", build_hostile_zip({zent("a/b/../../../evil.txt", {'x'})}), "empty, dot, or dotdot");
    {
        // Invalid UTF-8 in a name carrying the general-purpose UTF-8 flag is
        // a hard reject: the flag is a strictness promise.
        HostileZipEntry e = zent(std::string("a\xe9""b.txt", 7), {'x'});
        e.flags = 0x0800;
        run_zip_case("invalid-utf8", build_hostile_zip({e}), "UTF-8-flagged entry path is not valid UTF-8");
    }
    {
        // Same bytes without the flag are legacy data, not an attack: the
        // importer deterministically transcodes CP437 (0xe9 -> U+0398) and the
        // extraction succeeds.  This pins the documented interoperability
        // behavior so it cannot silently change.
        HostileZipEntry e = zent(std::string("a\xe9""b.txt", 7), {'x'});
        const std::vector<uint8_t> z = build_hostile_zip({e});
        const fs::path zpath = dir / "cp437.zip";
        write_bytes(zpath, z);
        const fs::path outdir = dir / "cp437_out";
        CmdResult r = run_pipr(pipr, "d -q " + shell_quote(zpath) + " " + shell_quote(outdir));
        const std::string transcoded = "a\xce\x98""b.txt";
        expect(r.rc == 0 && fs::exists(outdir / transcoded),
               "zip-positive-cp437-legacy-transcoding");
    }
    run_zip_case("nul-in-name", build_hostile_zip({zent(std::string("a\0b.txt", 7), {'x'})}), "NUL");

    // In-archive collisions and type confusion.
    run_zip_case("duplicate-entry", build_hostile_zip({
        zent("root/a.txt", {'o'}), zent("root/a.txt", {'t'})}), "", false);
    run_zip_case("file-blocks-descendant", build_hostile_zip({
        zent("root/a", {'x'}), zent("root/a/b.txt", {'y'})}), "", false);
    run_zip_case("fifo-type", build_hostile_zip({
        zent("root/pipe", {}, (010644u << 16))}), "unsupported ZIP entry type");
    run_zip_case("device-type", build_hostile_zip({
        zent("root/dev", {}, (060600u << 16))}), "unsupported ZIP entry type");

    // Resource-limit negatives: the declared sizes in the central directory
    // alone must be enough to reject before a single payload byte is read.
    // (HostileZipEntry field order is compressed size first, then uncompressed.)
    {
        HostileZipEntry bomb = zent("root/bomb", {'t','i','n','y'});
        bomb.declared_compressed = 4;
        bomb.declared_uncompressed = 2u * 1024u * 1024u;
        run_zip_case("ratio-bomb", build_hostile_zip({bomb}), "expansion ratio");
    }
    {
        HostileZipEntry liar = zent("root/big", {'t','i','n','y'});
        liar.declared_compressed = 4;
        liar.declared_uncompressed = 0; // physical bytes disagree with the central directory
        run_zip_case("size-mismatch-lying-central", build_hostile_zip({liar}), "", false);
    }
    {
        // 2 GiB declared uncompressed size exceeds the per-file limit.
        HostileZipEntry e;
        e.name = "root/big";
        e.data = {'t'};
        e.declared_uncompressed = 2u * 1024u * 1024u * 1024u;
        e.declared_compressed = 1;
        run_zip_case("oversize-declared", build_hostile_zip({e}), "single-file byte limit");
    }

    // Central-directory structural negatives.
    {
        std::vector<uint8_t> z = build_hostile_zip({zent("root/a.txt", {'x'})},
            {'x','x','P','K',5,6,'y','y','y','y','y','y','y','y','y','y','y','y','y','y','y','y','y','y'});
        run_zip_case("eocd-ambiguous-comment", z, "ambiguous ZIP end-of-central-directory");
    }
    {
        std::vector<uint8_t> z = build_hostile_zip({zent("root/a.txt", {'x'})});
        expect(zip_patch_eocd_u16(z, 4, 1), "zip-eocd-patch-helper");
        run_zip_case("multidisk", z, "multi-disk");
    }
    {
        std::vector<uint8_t> z = build_hostile_zip({zent("root/a.txt", {'x'})});
        zip_patch_eocd_u16(z, 8, 5); // this-disk count inconsistent with total
        run_zip_case("inconsistent-count", z, "multi-disk or inconsistent-count");
    }
    {
        std::vector<uint8_t> z = build_hostile_zip({zent("root/a.txt", {'x'})});
        zip_patch_eocd_u16(z, 8, 200);
        zip_patch_eocd_u16(z, 10, 200); // impossible count for the central size
        run_zip_case("impossible-count", z, "impossible entry count");
    }

    // An authoritative Unicode-path extra field carrying a NUL byte is rejected.
    // The correct raw-name CRC makes the replacement authoritative; a mismatched
    // CRC would merely mark it stale, in which case the bytes are ignored.
    {
        HostileZipEntry e;
        e.name = "root/a.txt";
        e.data = {'x'};
        e.extra = {0x75, 0x70, 0x08, 0x00, 0x01};
        const uint32_t name_crc = pipr_solid::Crc32::compute((const uint8_t *)e.name.data(), e.name.size());
        append_u32le(e.extra, name_crc);
        e.extra.insert(e.extra.end(), {'a', 0, 'b'});
        run_zip_case("unicode-extra-nul", build_hostile_zip({e}), "NUL");
    }

    // Permission sanitization positive: setuid/setgid/sticky and group/other
    // write bits are stripped, never restored.
    {
        HostileZipEntry e;
        e.name = "root/suid";
        e.data = {'x'};
        e.external_attributes = (0104777u << 16);
        std::vector<uint8_t> z = build_hostile_zip({e});
        const fs::path zpath = dir / "setuid.zip";
        write_bytes(zpath, z);
        const fs::path outdir = dir / "setuid_out";
        CmdResult r = run_pipr(pipr, "d -q " + shell_quote(zpath) + " " + shell_quote(outdir));
        struct stat st {};
        const bool stat_ok = ::stat((outdir / "suid").c_str(), &st) == 0;
        expect(r.rc == 0 && stat_ok && (st.st_mode & 07777) == 0755,
               "zip-permission-sanitization-strips-dangerous-bits");
    }

    // Failure atomicity: a duplicate-entry failure deep into extraction leaves
    // no output leaf at all (staging is transactional, never partial).
    {
        std::vector<uint8_t> z = build_hostile_zip({
            zent("root/first.txt", {'1'}),
            zent("root/second.txt", {'2'}),
            zent("root/first.txt", {'3'}),
        });
        const fs::path zpath = dir / "atomicfail.zip";
        write_bytes(zpath, z);
        const fs::path outdir = dir / "atomicfail_out";
        CmdResult r = run_pipr(pipr, "d -q " + shell_quote(zpath) + " " + shell_quote(outdir));
        expect(r.rc != 0 && !fs::exists(outdir) && !dir_contains_staging_residue(dir),
               "zip-failure-atomicity-no-partial-output");
    }
}

#endif

// ---------------------------------------------------------------------------
// Deadline-enforcing subprocess runner for the fuzz harness.  The popen-based
// run_pipr cannot interrupt a hang, and "never hangs" is a hard invariant of
// the mutation loop, so hostile inputs are decoded under a fork/exec child
// that is SIGKILLed (process group included) once the deadline passes.
// ---------------------------------------------------------------------------
struct DeadlinedResult {
    int rc = -1;
    bool timed_out = false;
    double seconds = 0;
};

static DeadlinedResult run_pipr_deadline(const fs::path &pipr, const std::string &args, double timeout_seconds) {
    DeadlinedResult r;
    const std::string cmd = shell_quote(pipr) + " " + args + " >/dev/null 2>&1";
    const auto start = std::chrono::steady_clock::now();
#if defined(_WIN32)
    const intptr_t process = ::_spawnlp(_P_NOWAIT, "sh", "sh", "-c", cmd.c_str(), nullptr);
    if (process == -1) {
        r.rc = -1;
        return r;
    }
    HANDLE handle = (HANDLE)process;
    for (;;) {
        const DWORD wait = ::WaitForSingleObject(handle, 2);
        if (wait == WAIT_OBJECT_0) break;
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (elapsed > timeout_seconds) {
            ::TerminateProcess(handle, 1);
            ::WaitForSingleObject(handle, 1000);
            ::CloseHandle(handle);
            r.timed_out = true;
            r.rc = -1;
            r.seconds = elapsed;
            return r;
        }
        if (wait == WAIT_FAILED) {
            ::CloseHandle(handle);
            r.rc = -1;
            return r;
        }
    }
    DWORD exit_code = 1;
    ::GetExitCodeProcess(handle, &exit_code);
    ::CloseHandle(handle);
    r.rc = (int)exit_code;
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return r;
#else
    pid_t pid = ::fork();
    if (pid == 0) {
        ::setsid();
        ::execl("/bin/sh", "sh", "-c", cmd.c_str(), (char *)nullptr);
        ::_exit(127);
    }
    if (pid < 0) {
        r.rc = -1;
        return r;
    }
    int status = 0;
    for (;;) {
        pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) break;
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (elapsed > timeout_seconds) {
            ::kill(-pid, SIGKILL);
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &status, 0);
            r.timed_out = true;
            r.rc = -1;
            r.seconds = elapsed;
            return r;
        }
        ::usleep(2000);
    }
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (WIFEXITED(status)) r.rc = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) r.rc = 128 + WTERMSIG(status);
    return r;
#endif
}

// ---------------------------------------------------------------------------
// Deterministic mutation/invariant fuzz harness.
//
// The mutation stream is a pure function of the iteration index (splitmix64
// seeded from a fixed constant): no random device, no time dependence, no
// network, bit-identical case generation on every machine.  Default iteration
// counts are sized for a few seconds inside the normal suite; PIPR_FUZZ_ITERS
// scales the CLI mutation loop multiplicatively for deep overnight runs.
//
// Invariants enforced for every mutant:
//   * the pipr binary never dies by signal (rc < 128) and never hangs;
//   * decode results are deterministic across a repeated invocation;
//   * extraction never escapes the per-case directory (one level up is the
//     case dir itself, two levels up is the empty fuzz root, three levels up
//     is the invariant test root);
//   * ZIP symlinks may exist only when their targets remain inside extraction;
//   * in-process: parse_manifest is deterministic and extract_stream obeys
//     the same containment rules.
// ---------------------------------------------------------------------------
static size_t count_tree_entries(const fs::path &dir, bool &symlink_found) {
    symlink_found = false;
    std::error_code ec;
    size_t count = 0;
    for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        ++count;
        if (it->is_symlink()) symlink_found = true;
    }
    return count;
}

static bool path_within_directory(const fs::path &root, const fs::path &path) {
    std::error_code ec;
    const fs::path absolute_root = fs::absolute(root, ec).lexically_normal();
    if (ec) return false;
    ec.clear();
    const fs::path absolute_path = fs::absolute(path, ec).lexically_normal();
    if (ec) return false;
    auto r = absolute_root.begin();
    auto p = absolute_path.begin();
    for (; r != absolute_root.end(); ++r, ++p) {
        if (p == absolute_path.end() || *p != *r) return false;
    }
    return true;
}

static bool tree_symlinks_contained(const fs::path &dir) {
    std::error_code ec;
    for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_symlink()) continue;
        std::error_code link_ec;
        const fs::path target = fs::read_symlink(it->path(), link_ec);
        if (link_ec || target.empty() || target.is_absolute()) return false;
        const std::string text = target.generic_string();
        if (text.find('\\') != std::string::npos) return false;
        const fs::path resolved = (it->path().parent_path() / target).lexically_normal();
        if (!path_within_directory(dir, resolved)) return false;
    }
    return !ec;
}

static std::vector<std::string> depth1_names(const fs::path &dir) {
    std::vector<std::string> names;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        names.push_back(it->path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

static std::vector<uint8_t> fuzz_mutate(const std::vector<uint8_t> &base, uint64_t iteration) {
    uint64_t state = 0x517cc1b727220a95ull + iteration * 0x2545f4914f6cdd1dull;
    std::vector<uint8_t> out = base;
    const unsigned ops = 1 + (unsigned)(fuzz_splitmix64(state) % 3);
    for (unsigned op = 0; op < ops; ++op) {
        if (out.empty()) break;
        const uint64_t r = fuzz_splitmix64(state);
        const unsigned kind = (unsigned)(r % 10);
        // 70% of byte mutations land in the first 96 bytes: the container and
        // manifest header regions are the security-critical attack surface.
        const bool header_region = (r % 10) < 7 || out.size() <= 96;
        const size_t span = header_region ? std::min<size_t>(96, out.size()) : out.size();
        const size_t pos = (size_t)(fuzz_splitmix64(state) % span);
        const uint8_t v = (uint8_t)fuzz_splitmix64(state);
        switch (kind) {
            case 0:
            case 1:
            case 2: // flip a random bit
                out[pos] ^= (uint8_t)(1u << (v & 7));
                break;
            case 3: // zero a byte
                out[pos] = 0;
                break;
            case 4: // 0xff
                out[pos] = 0xff;
                break;
            case 5: // random byte value
                out[pos] = v;
                break;
            case 6: // truncate (keep at least 4 bytes)
                if (out.size() > 4) out.resize(4 + (size_t)(fuzz_splitmix64(state) % (out.size() - 4)));
                break;
            case 7: // zero a span of up to 8 bytes
                for (size_t i = 0; i < 8 && pos + i < out.size(); ++i) out[pos + i] = 0;
                break;
            case 8: // duplicate a byte (insertion shifts the tail)
                out.insert(out.begin() + (ptrdiff_t)pos, out[pos]);
                break;
            default: // swap two bytes
                out[pos] = out[out.size() - 1 - pos % out.size()];
                break;
        }
    }
    return out;
}

static void run_mutation_fuzz(const fs::path &pipr, const fs::path &root) {
    uint64_t cli_iterations = 96;
    if (const char *env = std::getenv("PIPR_FUZZ_ITERS")) {
        const long long parsed = std::strtoll(env, nullptr, 10);
        if (parsed > 0) cli_iterations = (uint64_t)parsed;
    }
    const uint64_t inprocess_iterations = cli_iterations * 4;

    const fs::path dir = root / "sec_fuzz";
    fs::create_directories(dir);

    // Corpus 1: committed golden v3 single-file fast archive.
    const std::vector<uint8_t> corpus_single(kGoldenV3HelloTxt, kGoldenV3HelloTxt + sizeof(kGoldenV3HelloTxt));
    // Corpus 2: hand-built v3 solid archive (EZ stored) with nested entries.
    const uint32_t crc_x = pipr_solid::Crc32::compute((const uint8_t *)"x", 1);
    const uint32_t crc_y = pipr_solid::Crc32::compute((const uint8_t *)"y", 1);
    HostileSolidEntry dir_entry;
    dir_entry.type_byte = 2;
    dir_entry.path = "sub";
    dir_entry.size = 0;
    dir_entry.crc32 = 0;
    const std::vector<uint8_t> solid_stream = build_hostile_psld(
        {dir_entry, solid_file("a", 1, crc_x), solid_file("sub/b", 1, crc_y)}, {'x', 'y'}, 1);
    const std::vector<uint8_t> corpus_solid = wrap_v3_ez_stored(solid_stream, "mtree", true);
    // Corpus 3: a valid stored ZIP with nested entries.
    const std::vector<uint8_t> corpus_zip = build_hostile_zip({
        zent("root/", {}, (040755u << 16)),
        zent("root/a.txt", {'z', 'i', 'p', '\n'}, (0100644u << 16)),
        zent("root/sub/b.txt", {'e', 'n', 'd', '\n'}, (0100644u << 16)),
    });

    // In-process PSLD mutation fuzz first (no subprocess cost): parse must be
    // deterministic and extraction must never escape the scratch destination.
    {
        const fs::path scratch = dir / "inproc_scratch";
        uint64_t parsed_ok = 0, extracted_ok = 0;
        bool invariant_failed = false;
        std::string failure_detail;
        for (uint64_t i = 0; i < inprocess_iterations && !invariant_failed; ++i) {
            std::vector<uint8_t> mutant = fuzz_mutate(solid_stream, i);
            pipr_solid::ParseResult p1 = pipr_solid::parse_manifest(mutant.data(), mutant.size());
            pipr_solid::ParseResult p2 = pipr_solid::parse_manifest(mutant.data(), mutant.size());
            if (p1.ok != p2.ok || (!p1.ok && p1.error != p2.error)) {
                invariant_failed = true;
                failure_detail = "nondeterministic parse at iteration " + std::to_string(i);
                break;
            }
            if (!p1.ok) continue;
            ++parsed_ok;
            force_remove_tree(scratch);
            pipr_solid::ExtractResult ex = pipr_solid::extract_stream(mutant.data(), mutant.size(), scratch / "dest");
            if (ex.ok) ++extracted_ok;
            bool symlink_found = false;
            (void)count_tree_entries(scratch, symlink_found);
            if (symlink_found) {
                invariant_failed = true;
                failure_detail = "symlink created by extraction at iteration " + std::to_string(i);
                break;
            }
            // Containment: the scratch directory may only contain "dest".
            for (const std::string &n : depth1_names(scratch)) {
                if (n != "dest") {
                    invariant_failed = true;
                    failure_detail = "extraction escaped destination at iteration " + std::to_string(i) + ": " + n;
                    break;
                }
            }
            force_remove_tree(scratch);
        }
        expect(!invariant_failed, "fuzz-inprocess-manifest-invariants" + (invariant_failed ? (":" + failure_detail) : ""));
        std::printf("INFO fuzz inprocess iterations=%llu parse_ok=%llu extract_ok=%llu\n",
                    (unsigned long long)(invariant_failed ? 0 : inprocess_iterations),
                    (unsigned long long)parsed_ok, (unsigned long long)extracted_ok);
    }

    // CLI-level mutation fuzz over the three corpora.  Snapshot the test root
    // at depth 1 so three-level escapes are caught after the loop.
    const std::vector<std::string> testroot_before = depth1_names(root);
    {
        const fs::path fuzz_root = dir / "cli";
        fs::create_directories(fuzz_root);
        uint64_t accepted = 0;
        bool invariant_failed = false;
        std::string failure_detail;
        for (uint64_t i = 0; i < cli_iterations && !invariant_failed; ++i) {
            const std::vector<uint8_t> &corpus =
                (i % 3 == 0) ? corpus_single : (i % 3 == 1) ? corpus_solid : corpus_zip;
            const bool zipish = (i % 3 == 2);
            std::vector<uint8_t> mutant = fuzz_mutate(corpus, 1000000 + i);
            const fs::path case_dir = fuzz_root / ("case_" + std::to_string(i));
            fs::create_directories(case_dir);
            const fs::path arc = case_dir / (zipish ? "mutant.zip" : "mutant.pipr");
            write_bytes(arc, mutant);
            const fs::path out = case_dir / "out";
            DeadlinedResult d = run_pipr_deadline(pipr, "d -q -f " + shell_quote(arc) + " " + shell_quote(out), 10.0);
            if (d.timed_out) {
                invariant_failed = true;
                failure_detail = "decode hang (10s deadline) at iteration " + std::to_string(i);
                break;
            }
            if (d.rc >= 128 || d.rc < 0) {
                invariant_failed = true;
                failure_detail = "signal death rc=" + std::to_string(d.rc) + " at iteration " + std::to_string(i);
                break;
            }
            if (d.rc == 0) ++accepted;
            // Determinism spot-check on every eighth iteration.
            if (i % 8 == 0) {
                DeadlinedResult d2 = run_pipr_deadline(pipr, "d -q -f " + shell_quote(arc) + " " + shell_quote(case_dir / "out2"), 10.0);
                if (d2.timed_out || (d2.rc == 0) != (d.rc == 0)) {
                    invariant_failed = true;
                    failure_detail = "nondeterministic decode at iteration " + std::to_string(i);
                    break;
                }
            }
            // Containment: the case dir may only hold the mutant and output.
            for (const std::string &n : depth1_names(case_dir)) {
                if (n != arc.filename().string() && n != "out" && n != "out2") {
                    invariant_failed = true;
                    failure_detail = "extraction escaped into case dir at iteration " + std::to_string(i) + ": " + n;
                    break;
                }
            }
            if (invariant_failed) break;
            // The fuzz root may only hold case_* directories.
            for (const std::string &n : depth1_names(fuzz_root)) {
                if (n.rfind("case_", 0) != 0) {
                    invariant_failed = true;
                    failure_detail = "extraction escaped into fuzz root at iteration " + std::to_string(i) + ": " + n;
                    break;
                }
            }
            if (invariant_failed) break;
            if (fs::exists(case_dir) && !tree_symlinks_contained(case_dir)) {
                invariant_failed = true;
                failure_detail = "escaping symlink object in output at iteration " + std::to_string(i);
                break;
            }
        }
        expect(!invariant_failed, "fuzz-cli-container-invariants" + (invariant_failed ? (":" + failure_detail) : ""));
        std::printf("INFO fuzz cli iterations=%llu accepted=%llu\n",
                    (unsigned long long)cli_iterations, (unsigned long long)accepted);
    }
    // Three-level containment: the test root's depth-1 listing is snapshotted
    // before the fuzz loop, so anything new at that level afterwards is an
    // escape out of the fuzz tree.
    {
        const std::vector<std::string> after = depth1_names(root);
        bool escaped = false;
        for (const std::string &n : after) {
            if (!std::binary_search(testroot_before.begin(), testroot_before.end(), n)) escaped = true;
        }
        expect(!escaped, "fuzz-no-testroot-escape");
    }
}

// Entry point for the persistent v3/extraction security regression coverage.
static void run_security_regression_suites(const fs::path &pipr, const fs::path &root) {
    run_v3_golden_tests(pipr, root);
    run_encrypted_container_tests(pipr, root);
    run_v3_filename_security(pipr, root);
    run_solid_manifest_security(pipr, root);
    run_extraction_hardening_security(pipr, root);
    run_filename_escaping_security(pipr, root);
#ifndef PIPR_NO_ZIP_READ
    run_zip_hostile_security(pipr, root);
#endif
    run_mutation_fuzz(pipr, root);
}





int main(int argc, char **argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <pipr-binary> <repo-root> <inputs-dir> <test-root>\n", argv[0]);
        return 2;
    }
    const fs::path pipr = fs::absolute(argv[1]);
    const fs::path repo = fs::absolute(argv[2]);
    const fs::path inputs = fs::absolute(argv[3]);
    const fs::path root = fs::absolute(argv[4]);

    std::error_code ec;
#if !defined(_WIN32)
    if (fs::exists(root, ec) && root.string().find("/tmp/pipr2/pipr_v2_test") != 0) {
        const std::string root_text = pipr_os::path_to_utf8(root);
        std::fprintf(stderr, "refusing to clean existing test root outside /tmp/pipr2/pipr_v2_test: %s\n", root_text.c_str());
        return 2;
    }
#endif
    // Hostile fixture trees can carry permission bits that defeat plain
    // recursive removal, so startup cleanup repairs modes first.
    force_remove_tree(root);
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create test root: %s\n", ec.message().c_str());
        return 2;
    }

    const std::string pipr_text = pipr_os::path_to_utf8(pipr);
    const std::string inputs_text = pipr_os::path_to_utf8(inputs);
    const std::string root_text = pipr_os::path_to_utf8(root);
    std::printf("pipr v2 integration suite\n  binary=%s\n  inputs=%s\n  root=%s\n",
                pipr_text.c_str(), inputs_text.c_str(), root_text.c_str());

    // Cryptographic primitive and path-validation unit tests.
    {
        const std::string s = "123456789";
        expect(pipr_solid::Crc32::compute((const uint8_t *)s.data(), s.size()) == 0xcbf43926u,
               "crc32-known-vector");
        const std::string abc = "abc";
        expect(pipr_solid::sha256_hex(pipr_solid::Sha256::compute((const uint8_t *)abc.data(), abc.size())) ==
                   "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
               "sha256-known-vector");
        std::string err;
        expect(pipr_solid::validate_relative_path("a/b/c.txt", err), "path-accept-normal");
        expect(!pipr_solid::validate_relative_path("../evil", err), "path-reject-dotdot");
        expect(!pipr_solid::validate_relative_path("/etc/passwd", err), "path-reject-absolute");
        expect(!pipr_solid::validate_relative_path("a//b", err), "path-reject-empty-component");
        expect(!pipr_solid::validate_relative_path(std::string("a\0b", 3), err), "path-reject-nul");
        expect(!pipr_solid::validate_relative_path("a\\b", err), "path-reject-backslash");
        expect(!pipr_solid::validate_relative_path("..\\evil", err), "path-reject-windows-traversal");
        expect(!pipr_solid::validate_relative_path("\\\\server\\share", err), "path-reject-windows-unc");
        expect(!pipr_solid::validate_relative_path("C:", err), "path-reject-drive-root");
        expect(!pipr_solid::validate_relative_path("C:x", err), "path-reject-drive-component");
        expect(!pipr_solid::validate_relative_path("C:/x", err), "path-reject-drive-path");
        expect(!pipr_solid::validate_relative_path("x/C:y", err), "path-reject-nested-drive-component");
        expect(!pipr_solid::validate_relative_path("x/a<b", err), "path-reject-less-than-component");
        expect(!pipr_solid::validate_relative_path("x/a>b", err), "path-reject-greater-than-component");
        expect(!pipr_solid::validate_relative_path("x/a\"b", err), "path-reject-quote-component");
        expect(!pipr_solid::validate_relative_path("x/a:b", err), "path-reject-colon-component");
        expect(!pipr_solid::validate_relative_path("x/a?b", err), "path-reject-question-component");
        expect(!pipr_solid::validate_relative_path("x/a*b", err), "path-reject-star-component");
        expect(!pipr_solid::validate_relative_path("x/a|b", err), "path-reject-pipe-component");
        expect(!pipr_solid::validate_relative_path("CON", err), "path-reject-windows-device-con");
        expect(!pipr_solid::validate_relative_path("PRN", err), "path-reject-windows-device-prn");
        expect(!pipr_solid::validate_relative_path("x/AUX.txt", err), "path-reject-windows-device-aux");
        expect(!pipr_solid::validate_relative_path("x/nul.txt", err), "path-reject-windows-device-nul");
        expect(!pipr_solid::validate_relative_path("x/COM1", err), "path-reject-windows-device-com1");
        expect(!pipr_solid::validate_relative_path("x/lpt9.txt", err), "path-reject-windows-device-lpt9");
        expect(!pipr_solid::validate_relative_path("x/COM\xc2\xb9", err), "path-reject-windows-device-com-superscript");
        expect(!pipr_solid::validate_relative_path("x/LPT\xc2\xb3.txt", err), "path-reject-windows-device-lpt-superscript");
        expect(pipr_solid::validate_relative_path("x/cone.txt", err), "path-accept-nondevice-prefix");
        expect(!pipr_solid::validate_relative_path(std::string("a\x1f""b", 3), err), "path-reject-control-byte");
        expect(!pipr_solid::validate_relative_path(std::string("a\x7f""b", 3), err), "path-reject-delete-byte");
        expect(!pipr_solid::validate_relative_path("name.", err), "path-reject-trailing-dot");
        expect(!pipr_solid::validate_relative_path("name ", err), "path-reject-trailing-space");
        expect(!pipr_solid::validate_relative_path(std::string("bad\xc0\xaf", 6), err), "path-reject-invalid-utf8");
        expect(pipr_solid::validate_relative_path("caf\x65\xcc\x81.txt", err), "path-accept-unicode-nfd");
        expect(pipr_solid::validate_relative_path("caf\xc3\xa9.txt", err), "path-accept-unicode-nfc");
    }

    {
        CmdResult version = run_pipr(pipr, "--version");
        expect(version.rc == 0 && contains(version.output, "pipr ") &&
                   contains(version.output, "commit: ") &&
                   contains(version.output, "PPR2 1,2,3") &&
                   contains(version.output, "PSLD 1,2") &&
                   contains(version.output, "PPRX 1,2"),
               "cli-version-reports-identity-and-formats");
    }

    // Targeted-run fast path: PIPR_TEST_ONLY=security runs only the v3
    // container/extraction security regression suites (plus the unit tests
    // above) so hardening iterations do not pay for the full suite.
    // Unset or empty means the full suite.
    if (const char *only = std::getenv("PIPR_TEST_ONLY")) {
        if (std::string(only) == "security") {
            std::printf("INFO PIPR_TEST_ONLY=security: running security regression suites only\n");
            run_security_regression_suites(pipr, root);
            std::printf("SUMMARY pass=%d fail=%d root=%s\n", g_pass, g_fail, root_text.c_str());
            return g_fail == 0 ? 0 : 1;
        }
    }

    // Small-file modes, including empty and one-byte edge cases.
    const fs::path small = root / "small";
    fs::create_directories(small);
    write_bytes(small / "empty.bin", {});
    write_text(small / "one.bin", "A");
    write_text(small / "hello.txt", "hello hello hello hello hello\n");
    for (const std::string mode : {"fast", "balanced", "ultra", "turbo", "hutter", "swift"}) {
        for (const std::string name : {"empty.bin", "one.bin", "hello.txt"}) {
            const fs::path in = small / name;
            const fs::path arc = small / (name + "." + mode + ".pipr");
            const fs::path out = small / (name + "." + mode + ".out");
            CmdResult c = run_pipr(pipr, "c --mode " + mode + " " + shell_quote(in) + " " + shell_quote(arc));
            CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
            CmdResult d = run_pipr(pipr, "d " + shell_quote(arc) + " " + shell_quote(out));
            expect(c.rc == 0 && t.rc == 0 && d.rc == 0 && compare_files(in, out),
                   "small-roundtrip-" + mode + "-" + name);
        }
    }

    // User-facing automatic routing.  Auto/smallest are promises, not wire
    // backends: archives remain self-describing and decode without a mode flag.
    {
        const fs::path auto_arc = small / "hello.auto.pipr";
        const fs::path auto_out = small / "hello.auto.out";
        CmdResult c = run_pipr(pipr, "c --mode auto " + shell_quote(small / "hello.txt") + " " + shell_quote(auto_arc));
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(auto_arc) + " " + shell_quote(auto_out));
        expect(c.rc == 0 && d.rc == 0 && compare_files(small / "hello.txt", auto_out) &&
                   contains(c.output, "auto selected"),
               "auto-roundtrip-text");

        std::vector<uint8_t> rnd(128 * 1024);
        uint64_t x = 0x9e3779b97f4a7c15ull;
        for (uint8_t &b : rnd) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            b = (uint8_t)x;
        }
        const fs::path rnd_in = small / "random128k.bin";
        write_bytes(rnd_in, rnd);
        const fs::path small_arc = small / "random.smallest.pipr";
        const fs::path small_out = small / "random.smallest.out";
        CmdResult sc = run_pipr(pipr, "c --mode smallest " + shell_quote(rnd_in) + " " + shell_quote(small_arc));
        CmdResult sd = run_pipr(pipr, "d -q " + shell_quote(small_arc) + " " + shell_quote(small_out));
        expect(sc.rc == 0 && sd.rc == 0 && compare_files(rnd_in, small_out) &&
                   contains(sc.output, "smallest selected fast backend"),
               "smallest-random-routes-fast");

        const fs::path default_arc = small / "hello.default.pipr";
        const fs::path default_out = small / "hello.default.out";
        CmdResult dc = run_pipr(pipr, "c " + shell_quote(small / "hello.txt") + " " + shell_quote(default_arc));
        CmdResult dd = run_pipr(pipr, "d -q " + shell_quote(default_arc) + " " + shell_quote(default_out));
        expect(dc.rc == 0 && dd.rc == 0 && compare_files(small / "hello.txt", default_out) &&
                   contains(dc.output, "mode=fast"),
               "default-mode-is-fast");
    }

    // Neural ultra/max product modes: tiny inputs keep these end-to-end tests
    // fast while still exercising archive self-description, aliases, piping,
    // solid extraction, metadata display, and corruption rejection.
    const fs::path neural_dir = root / "neural_modes";
    fs::create_directories(neural_dir);
    std::vector<uint8_t> neural_bytes;
    for (int i = 0; i < 24; ++i) {
        const std::string line = "the hybrid neural compressor adapts online\n";
        neural_bytes.insert(neural_bytes.end(), line.begin(), line.end());
    }
    const fs::path neural_in = neural_dir / "neural.txt";
    expect(write_bytes(neural_in, neural_bytes), "neural-mode-fixture-write");
    for (const auto &[mode, alias] : {std::pair<const char *, const char *>{"ultra", "-7"}, {"max", "-9"}}) {
        const std::string m(mode);
        const fs::path arc = neural_dir / (m + ".pipr");
        const fs::path out = neural_dir / (m + ".out");
        CmdResult c = run_pipr(pipr, "c " + std::string(alias) + " --threads 1 -q " + shell_quote(neural_in) + " " + shell_quote(arc));
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(arc) + " " + shell_quote(out));
        expect(c.rc == 0 && d.rc == 0 && compare_files(neural_in, out),
               "neural-roundtrip-alias-" + m);
        CmdResult info = run_pipr(pipr, "info " + shell_quote(arc));
        expect(info.rc == 0 && contains(info.output, "backend=ultra") &&
                   contains(info.output, "neural=" + m),
               "neural-info-self-describing-" + m);
        CmdResult list = run_pipr(pipr, "list " + shell_quote(arc));
        expect(list.rc == 0 && contains(list.output, "neural=" + m),
               "neural-list-self-describing-" + m);
    }
    {
        const fs::path arc = neural_dir / "max-stream.pipr";
        const fs::path arc_err = neural_dir / "max-stream.cerr";
        CmdResult c = run_cmd_redirected(
            pipr_cmd(pipr) + " c -9 --threads 1 -q --stdout " + shell_quote(neural_in),
            fs::path(), arc, arc_err);
        const fs::path out = neural_dir / "max-stream.out";
        CmdResult d = run_cmd_redirected(
            pipr_cmd(pipr) + " d -q - -", arc, out, neural_dir / "max-stream.derr");
        expect(c.rc == 0 && d.rc == 0 && compare_files(neural_in, out) &&
                   path_size(arc_err) == 0,
               "neural-max-stdin-stdout-pipe");
    }
    {
        const fs::path src = neural_dir / "solid_src";
        fs::create_directories(src / "nested");
        write_text(src / "a.txt", "alpha neural alpha neural\n");
        write_text(src / "nested" / "b.txt", "beta neural beta neural\n");
        const fs::path arc = neural_dir / "solid-max.pipr";
        const fs::path dst = neural_dir / "solid-out";
        CmdResult c = run_pipr(pipr, "c --mode max --threads 1 -q " + shell_quote(src) + " " + shell_quote(arc));
        CmdResult d = run_pipr(pipr, "d -q " + shell_quote(arc) + " " + shell_quote(dst));
        CmdResult diff = run_cmd("diff -rq " + shell_quote(src) + " " + shell_quote(dst));
        const bool neural_solid_ok = c.rc == 0 && d.rc == 0 && diff.rc == 0;
        expect(neural_solid_ok, "neural-max-solid-roundtrip" + (neural_solid_ok ? "" : (":" + c.output + "|" + d.output + "|" + diff.output)));
        std::vector<uint8_t> bytes;
        if (read_bytes(arc, bytes) && bytes.size() > 32) {
            bytes[bytes.size() - 17] ^= 0x20u;
            const fs::path corrupt = neural_dir / "solid-max-corrupt.pipr";
            write_bytes(corrupt, bytes);
            CmdResult t = run_pipr(pipr, "t " + shell_quote(corrupt));
            expect(t.rc != 0, "neural-max-corrupt-archive-rejected");
        } else {
            expect(false, "neural-max-corrupt-archive-rejected");
        }
    }

    // Regression: multi-IDAT/stored-DEFLATE PNG must roundtrip in the fast
    // fragment-NCTR lane and in the balanced semantic-NCTR domain path.
    {
        const fs::path png_in = small / "multipart-stored.png";
        expect(write_bytes(png_in, make_multipart_stored_png()), "png-regression-input-created");
        for (const std::string mode : {"fast", "balanced"}) {
            const fs::path arc = small / ("multipart-stored." + mode + ".pipr");
            const fs::path out = small / ("multipart-stored." + mode + ".out");
            CmdResult c = run_pipr(pipr, "c --mode " + mode + " " + shell_quote(png_in) + " " + shell_quote(arc));
            CmdResult d = run_pipr(pipr, "d " + shell_quote(arc) + " " + shell_quote(out));
            expect(c.rc == 0 && d.rc == 0 && compare_files(png_in, out),
                   "png-nctr-roundtrip-" + mode);
        }
    }

    // Regression: exact minimized interlaced-PNG input that reproducibly
    // segfaulted the unmodified balanced backend through the unprimed W4
    // nibble-hash update path.
    {
        const fs::path png_in = small / "interlaced-crash-trigger.png";
        expect(write_bytes(png_in, make_interlaced_crash_trigger_png()), "png-crash-trigger-input-created");
        const fs::path arc = small / "interlaced-crash-trigger.balanced.pipr";
        const fs::path out = small / "interlaced-crash-trigger.balanced.out";
        CmdResult c = run_pipr(pipr, "c --mode balanced " + shell_quote(png_in) + " " + shell_quote(arc));
        CmdResult d = run_pipr(pipr, "d " + shell_quote(arc) + " " + shell_quote(out));
        expect(c.rc == 0 && d.rc == 0 && compare_files(png_in, out),
               "png-nctr-interlaced-crash-regression");
    }

    // The legacy --neural flag is accepted as a compatibility no-op; ultra is
    // neural intrinsically and remains self-describing without a decode mode.
    {
        const fs::path arc = small / "neural.pipr";
        const fs::path out = small / "neural.out";
        CmdResult c = run_pipr(pipr, "c --mode ultra --neural " + shell_quote(small / "hello.txt") + " " + shell_quote(arc));
        CmdResult d = run_pipr(pipr, "d " + shell_quote(arc) + " " + shell_quote(out));
        expect(c.rc == 0 && d.rc == 0 && compare_files(small / "hello.txt", out),
               "neural-flag-compatibility");
    }

    // Daily-driver CLI ergonomics: pure binary stdout, stdin archive/input,
    // force/overwrite policy, quiet mode, info output, and default names.
    const fs::path cli = root / "cli";
    fs::create_directories(cli);
    std::vector<uint8_t> pipe_bytes = deterministic_bytes(65536, 4242);
    for (size_t i = 0; i < pipe_bytes.size(); i += 997) pipe_bytes[i] = 0;
    pipe_bytes[0] = 0;
    pipe_bytes[pipe_bytes.size() / 2] = 0;
    const fs::path pipe_in = cli / "pipe.bin";
    expect(write_bytes(pipe_in, pipe_bytes), "cli-pipe-fixture-write");
    for (const std::string mode : {"fast", "turbo", "balanced", "swift"}) {
        const fs::path out = cli / ("pipe." + mode + ".out");
        const fs::path cerr = cli / ("pipe." + mode + ".c.err");
        const fs::path derr = cli / ("pipe." + mode + ".d.err");
        const fs::path outerr = cli / ("pipe." + mode + ".outer.err");
        const std::string pipeline = pipr_cmd(pipr) + " c --mode " + mode + " - - 2> " + shell_quote(cerr) +
                                     " | " + pipr_cmd(pipr) + " d - - 2> " + shell_quote(derr);
        CmdResult r = run_cmd_redirected(pipeline, pipe_in, out, outerr);
        expect(r.rc == 0 && compare_files(pipe_in, out), "cli-pipe-roundtrip-" + mode);
    }

    const fs::path stdout_arc = cli / "stdout-archive.pipr";
    const fs::path stdout_arc_err = cli / "stdout-archive.err";
    CmdResult cstdout = run_cmd_redirected(
        pipr_cmd(pipr) + " c --mode fast " + shell_quote(pipe_in) + " -",
        fs::path(), stdout_arc, stdout_arc_err);
    std::vector<uint8_t> stdout_archive_bytes;
    std::string stdout_archive_err;
    const bool stdout_magic = read_bytes(stdout_arc, stdout_archive_bytes) && stdout_archive_bytes.size() > 4 &&
                              stdout_archive_bytes[0] == 'P' && stdout_archive_bytes[1] == 'P' &&
                              stdout_archive_bytes[2] == 'R' && stdout_archive_bytes[3] == '2';
    expect(cstdout.rc == 0 && stdout_magic && read_text_file(stdout_arc_err, stdout_archive_err) &&
               !stdout_archive_err.empty(),
           "cli-compress-file-stdout-pure-ppr2");

    const fs::path stdout_c_arc = cli / "stdout-c-flag.pipr";
    CmdResult cflag = run_cmd_redirected(
        pipr_cmd(pipr) + " c --mode fast --stdout " + shell_quote(pipe_in),
        fs::path(), stdout_c_arc, cli / "stdout-c-flag.err");
    const fs::path stdout_c_out = cli / "stdout-c-flag.out";
    CmdResult cflag_d = run_pipr(pipr, "d " + shell_quote(stdout_c_arc) + " " + shell_quote(stdout_c_out));
    expect(cflag.rc == 0 && cflag_d.rc == 0 && compare_files(pipe_in, stdout_c_out),
           "cli-compress-c-flag-roundtrip");

    const fs::path stdin_arc = cli / "stdin-archive.pipr";
    CmdResult cstdin = run_cmd_redirected(
        pipr_cmd(pipr) + " c --mode fast - " + shell_quote(stdin_arc),
        pipe_in, cli / "stdin-archive.stdout", cli / "stdin-archive.err");
    const fs::path stdin_arc_out = cli / "stdin-archive.roundtrip";
    CmdResult cstdin_d = run_pipr(pipr, "d " + shell_quote(stdin_arc) + " " + shell_quote(stdin_arc_out));
    expect(cstdin.rc == 0 && path_size(cli / "stdin-archive.stdout") == 0 && cstdin_d.rc == 0 &&
               compare_files(pipe_in, stdin_arc_out),
           "cli-compress-stdin-to-file");

    const fs::path dec_from_stdin = cli / "decode-from-stdin.bin";
    CmdResult dstdin = run_cmd_redirected(
        pipr_cmd(pipr) + " d - " + shell_quote(dec_from_stdin),
        stdout_arc, cli / "decode-stdin.stdout", cli / "decode-stdin.err");
    expect(dstdin.rc == 0 && compare_files(pipe_in, dec_from_stdin), "cli-decode-stdin-to-file");

    const fs::path dec_stdout = cli / "decode-stdout.bin";
    CmdResult dstdout = run_cmd_redirected(
        pipr_cmd(pipr) + " d " + shell_quote(stdout_arc) + " -",
        fs::path(), dec_stdout, cli / "decode-stdout.err");
    expect(dstdout.rc == 0 && compare_files(pipe_in, dec_stdout), "cli-decode-file-to-stdout");

    const fs::path dec_stdout_c = cli / "decode-stdout-c.bin";
    CmdResult dstdout_c = run_cmd_redirected(
        pipr_cmd(pipr) + " d --stdout " + shell_quote(stdout_arc),
        fs::path(), dec_stdout_c, cli / "decode-stdout-c.err");
    expect(dstdout_c.rc == 0 && compare_files(pipe_in, dec_stdout_c), "cli-decode-c-flag-to-stdout");

    CmdResult tstdin = run_cmd_redirected(
        pipr_cmd(pipr) + " t -", stdout_arc,
        cli / "test-stdin.stdout", cli / "test-stdin.err");
    std::string test_stdin_err;
    expect(tstdin.rc == 0 && read_text_file(cli / "test-stdin.err", test_stdin_err) &&
               contains(test_stdin_err, "OK (SHA-256 verified)"),
           "cli-test-archive-from-stdin");

    CmdResult lstdin = run_cmd_redirected(
        pipr_cmd(pipr) + " l -", stdout_arc,
        cli / "list-stdin.stdout", cli / "list-stdin.err");
    std::string list_stdin_out;
    expect(lstdin.rc == 0 && read_text_file(cli / "list-stdin.stdout", list_stdin_out) &&
               contains(list_stdin_out, "backend=fast"),
           "cli-list-archive-from-stdin");

    CmdResult info = run_cmd_redirected(
        pipr_cmd(pipr) + " info " + shell_quote(stdout_arc), fs::path(),
        cli / "info.stdout", cli / "info.stderr");
    std::string info_out;
    expect(info.rc == 0 && read_text_file(cli / "info.stdout", info_out) &&
               contains(info_out, "container_version=") && contains(info_out, "backend=fast") &&
               contains(info_out, "raw_size=") && contains(info_out, "archive_size=") &&
               contains(info_out, "ratio_percent=") && contains(info_out, "bpb=") &&
               contains(info_out, "solid=no") && contains(info_out, "filters=") &&
               contains(info_out, "store_lane=") && contains(info_out, "sha256=") &&
               contains(info_out, "crc32=0x") && contains(info_out, "file_count=1"),
           "cli-info-structured-fields");

    CmdResult list_alias = run_pipr(pipr, "list " + shell_quote(stdout_arc));
    expect(list_alias.rc == 0 && contains(list_alias.output, "backend=fast"), "cli-list-alias-works");

    const fs::path cli_solid_src = cli / "solid_src";
    fs::create_directories(cli_solid_src / "nested");
    write_text(cli_solid_src / "a.txt", "alpha alpha alpha\n");
    write_text(cli_solid_src / "nested" / "b.bin", std::string("beta\0gamma", 10));
    const fs::path cli_solid_arc = cli / "solid.pipr";
    CmdResult csolid = run_pipr(pipr, "c --mode fast " + shell_quote(cli_solid_src) + " " + shell_quote(cli_solid_arc));
    CmdResult dsolid_stdout = run_cmd_redirected(
        pipr_cmd(pipr) + " d " + shell_quote(cli_solid_arc) + " -", fs::path(),
        cli / "solid-stdout.bin", cli / "solid-stdout.err");
    std::string solid_stdout_err;
    expect(csolid.rc == 0 && dsolid_stdout.rc != 0 && path_size(cli / "solid-stdout.bin") == 0 &&
               read_text_file(cli / "solid-stdout.err", solid_stdout_err) &&
               contains(solid_stdout_err, "solid") && contains(solid_stdout_err, "stdout"),
           "cli-solid-extract-stdout-rejected");

    CmdResult solid_info = run_pipr(pipr, "info " + shell_quote(cli_solid_arc));
    expect(solid_info.rc == 0 && contains(solid_info.output, "solid=yes") &&
               contains(solid_info.output, "file_count=2"),
           "cli-info-solid-file-count");

    const fs::path trail_parent = cli / "trail_parent";
    const fs::path trail_folder = trail_parent / "TrailingFolder";
    fs::create_directories(trail_folder);
    write_text(trail_folder / "inside.txt", "trailing slash input\n");
    const fs::path trail_arc = trail_parent / "compressed.pipr";
    CmdResult ctrail = run_pipr(pipr, "c -q --mode fast -o " + shell_quote(trail_arc) + " " + shell_quote(trail_folder.string() + "/"));
    const fs::path trail_out = cli / "trail_out";
    fs::create_directories(trail_out);
    const fs::path trail_renamed = trail_out / "renamed.pipr";
    std::error_code trail_copy_ec;
    fs::copy_file(trail_arc, trail_renamed, fs::copy_options::overwrite_existing, trail_copy_ec);
    CmdResult dtrail = run_pipr(pipr, "d -q " + shell_quote(trail_renamed));
    expect(ctrail.rc == 0 && !trail_copy_ec && dtrail.rc == 0 &&
               compare_files(trail_folder / "inside.txt", trail_out / "TrailingFolder" / "inside.txt"),
           "cli-trailing-slash-folder-preserves-name");

    const fs::path overwrite_arc = cli / "overwrite.pipr";
    write_text(overwrite_arc, "pre-existing junk");
    CmdResult noforce_c = run_pipr(pipr, "c --mode fast " + shell_quote(pipe_in) + " " + shell_quote(overwrite_arc));
    CmdResult force_c = run_pipr(pipr, "c --mode fast -f " + shell_quote(pipe_in) + " " + shell_quote(overwrite_arc));
    CmdResult force_t = run_pipr(pipr, "t " + shell_quote(overwrite_arc));
    expect(noforce_c.rc != 0 && contains(noforce_c.output, "use -f") && force_c.rc == 0 && force_t.rc == 0,
           "cli-force-overwrites-regular-compress-output");

    const fs::path overwrite_out = cli / "overwrite.out";
    write_text(overwrite_out, "pre-existing junk");
    CmdResult noforce_d = run_pipr(pipr, "d " + shell_quote(overwrite_arc) + " " + shell_quote(overwrite_out));
    CmdResult force_d = run_pipr(pipr, "d -f " + shell_quote(overwrite_arc) + " " + shell_quote(overwrite_out));
    expect(noforce_d.rc != 0 && contains(noforce_d.output, "use -f") && force_d.rc == 0 &&
               compare_files(pipe_in, overwrite_out),
           "cli-force-overwrites-regular-decode-output");

    const fs::path victim_c = cli / "victim-compress.bin";
    const std::string victim_text = "victim contents";
    write_text(victim_c, victim_text);
    const fs::path link_c = cli / "compress-output-link";
    pipr_os::unlink_path(link_c);
    expect(create_symlink_path(victim_c.filename(), link_c),
           "cli-compress-link-fixture-created");
    CmdResult symlink_c = run_pipr(pipr, "c --mode fast -f " + shell_quote(pipe_in) + " " + shell_quote(link_c));
    std::string victim_after_c;
    expect(symlink_c.rc != 0 && contains(symlink_c.output, "symlink") &&
               read_text_file(victim_c, victim_after_c) && victim_after_c == victim_text,
           "cli-force-never-overwrites-compress-symlink");

    const fs::path victim_d = cli / "victim-decode.bin";
    write_text(victim_d, victim_text);
    const fs::path link_d = cli / "decode-output-link";
    pipr_os::unlink_path(link_d);
    expect(create_symlink_path(victim_d.filename(), link_d),
           "cli-decode-link-fixture-created");
    CmdResult symlink_d = run_pipr(pipr, "d -f " + shell_quote(overwrite_arc) + " " + shell_quote(link_d));
    std::string victim_after_d;
    expect(symlink_d.rc != 0 && contains(symlink_d.output, "symlink") &&
               read_text_file(victim_d, victim_after_d) && victim_after_d == victim_text,
           "cli-force-never-overwrites-decode-symlink");

    const fs::path atomic_victim = cli / "atomic-victim.bin";
    const fs::path atomic_hardlink = cli / "atomic-hardlink.bin";
    write_text(atomic_victim, victim_text);
    pipr_os::unlink_path(atomic_hardlink);
    expect(create_hardlink_path(atomic_victim, atomic_hardlink), "cli-atomic-hardlink-fixture-created");
    CmdResult atomic_d = run_pipr(pipr, "d -q -f " + shell_quote(overwrite_arc) + " " + shell_quote(atomic_victim));
    std::string hardlink_after;
    bool temp_left = false;
    for (const auto &entry : fs::directory_iterator(cli)) {
        if (entry.path().filename().string().find(".pipr-tmp.") != std::string::npos) temp_left = true;
    }
    expect(atomic_d.rc == 0 && compare_files(pipe_in, atomic_victim) &&
               read_text_file(atomic_hardlink, hardlink_after) && hardlink_after == victim_text && !temp_left,
           "cli-atomic-write-preserves-hardlink-and-cleans-temp");

    const fs::path newline_input = cli / "bad\nname.bin";
    write_text(newline_input, "terminal escape test");
    const fs::path newline_arc = cli / "newline-name.pipr";
    CmdResult newline_c = run_pipr(pipr, "c -q -f --mode fast -o " + shell_quote(newline_arc) + " " + shell_quote(newline_input));
    CmdResult newline_info = run_pipr(pipr, "info " + shell_quote(newline_arc));
    expect(newline_c.rc != 0 && !fs::exists(newline_arc),
           "cli-control-characters-in-stored-name-rejected");

    const fs::path bidi_input = cli / "evil\xe2\x80\xaename.bin";
    write_text(bidi_input, "bidi escape test");
    const fs::path bidi_arc = cli / "bidi-name.pipr";
    CmdResult bidi_c = run_pipr(pipr, "c -q -f --mode fast -o " + shell_quote(bidi_arc) + " " + shell_quote(bidi_input));
    CmdResult bidi_info = run_pipr(pipr, "info " + shell_quote(bidi_arc));
    expect(bidi_c.rc == 0 && bidi_info.rc == 0 &&
               contains(bidi_info.output, "name=evil\\u202ename.bin"),
           "cli-info-escapes-bidi-controls-in-stored-name");

    const fs::path note_arc = cli / "recipient.pipr";
    CmdResult note_c = run_cmd_redirected(
        pipr_cmd(pipr) + " c --mode fast " + shell_quote(pipe_in) + " " + shell_quote(note_arc),
        fs::path(), cli / "recipient-note.stdout", cli / "recipient-note.stderr");
    std::string note_err;
    const std::string recipient_note = "I sent you a pipr file. Open https://alx8g.github.io/pipr/ and choose the file. It may be in your Downloads folder. The page opens it on your device. You do not need to install anything, and the file is not uploaded.";
    expect(note_c.rc == 0 && path_size(cli / "recipient-note.stdout") == 0 &&
               read_text_file(cli / "recipient-note.stderr", note_err) &&
               contains(note_err, "recipient note (copy the next line):") &&
               contains(note_err, "\n" + recipient_note + "\n") &&
               !contains(note_err, "password I sent separately"),
           "cli-recipient-note-printed");

    const fs::path quiet_arc = cli / "quiet.pipr";
    CmdResult quiet_c = run_cmd_redirected(
        pipr_cmd(pipr) + " c --mode fast -q " + shell_quote(pipe_in) + " " + shell_quote(quiet_arc),
        fs::path(), cli / "quiet.stdout", cli / "quiet.stderr");
    expect(quiet_c.rc == 0 && path_size(cli / "quiet.stdout") == 0 && path_size(cli / "quiet.stderr") == 0,
           "cli-quiet-compress-empty-output");
    CmdResult quiet_t = run_cmd_redirected(
        pipr_cmd(pipr) + " t -q " + shell_quote(quiet_arc), fs::path(),
        cli / "quiet-test.stdout", cli / "quiet-test.stderr");
    expect(quiet_t.rc == 0 && path_size(cli / "quiet-test.stdout") == 0 && path_size(cli / "quiet-test.stderr") == 0,
           "cli-quiet-test-empty-output");

    const fs::path defc = cli / "default_compress";
    fs::create_directories(defc);
    const fs::path def_in = defc / "foo.bin";
    write_bytes(def_in, pipe_bytes);
    CmdResult cdefault = run_pipr(pipr, "c --mode fast " + shell_quote(def_in));
    const fs::path def_arc = defc / "foo.bin.pipr";
    expect(cdefault.rc == 0 && fs::exists(def_arc), "cli-default-compress-output-name");

    const fs::path defd = cli / "default_decode";
    fs::create_directories(defd);
    const fs::path defd_arc = defd / "foo.bin.pipr";
    std::error_code copy_ec;
    fs::copy_file(def_arc, defd_arc, fs::copy_options::none, copy_ec);
    CmdResult ddefault = run_pipr(pipr, "d " + shell_quote(defd_arc));
    expect(!copy_ec && ddefault.rc == 0 && compare_files(pipe_in, defd / "foo.bin"),
           "cli-default-decode-output-name");

    const fs::path defref = cli / "default_refuse";
    fs::create_directories(defref);
    const fs::path defref_arc = defref / "foo.bin.pipr";
    fs::copy_file(def_arc, defref_arc, fs::copy_options::overwrite_existing, copy_ec);
    write_text(defref / "foo.bin", "do not overwrite");
    CmdResult drefuse = run_pipr(pipr, "d " + shell_quote(defref_arc));
    CmdResult dforce_default = run_pipr(pipr, "d -f " + shell_quote(defref_arc));
    expect(drefuse.rc != 0 && contains(drefuse.output, "use -f") && dforce_default.rc == 0 &&
               compare_files(pipe_in, defref / "foo.bin"),
           "cli-default-decode-refuses-then-force-overwrites");

    const fs::path renamed = cli / "renamed_archive";
    fs::create_directories(renamed);
    const fs::path renamed_arc = renamed / "completely-different-name.pipr";
    fs::copy_file(def_arc, renamed_arc, fs::copy_options::overwrite_existing, copy_ec);
    CmdResult drenamed = run_pipr(pipr, "d " + shell_quote(renamed_arc));
    expect(!copy_ec && drenamed.rc == 0 && compare_files(pipe_in, renamed / "foo.bin"),
           "cli-renamed-archive-restores-stored-filename");

    const fs::path unique_dir = cli / "unique_decode";
    fs::create_directories(unique_dir);
    const fs::path unique_arc = unique_dir / "shared.pipr";
    fs::copy_file(def_arc, unique_arc, fs::copy_options::overwrite_existing, copy_ec);
    write_text(unique_dir / "foo.bin", "keep me");
    CmdResult dunique = run_pipr(pipr, "d --unique " + shell_quote(unique_arc));
    std::string kept_text;
    expect(!copy_ec && dunique.rc == 0 && compare_files(pipe_in, unique_dir / "foo 2.bin") &&
               read_text_file(unique_dir / "foo.bin", kept_text) && kept_text == "keep me",
           "cli-unique-decode-preserves-existing-file");

#ifndef PIPR_NO_ZIP_READ
    // ZIP import interoperability and hostile-entry rejection.  The normal fixture
    // is created by the system zip tool; hostile fixtures are tiny raw stored ZIPs
    // generated above so no Python or external fixture files are required.
    {
        const fs::path zroot_src = root / "zip_src" / "zroot";
        fs::create_directories(zroot_src / "sub");
        write_text(zroot_src / "a.txt", "zip alpha\n");
        write_text(zroot_src / "sub" / "b.txt", "zip beta\n");
        const fs::path zip_arc = root / "zip_sample.zip";
        const fs::path zip_dst = root / "zip_dst";
        CmdResult make_zip = run_cmd("(cd " + shell_quote(zroot_src.parent_path()) + " && zip -q -r " + shell_quote(zip_arc) + " zroot)");
        CmdResult zdecode = run_pipr(pipr, "d -q " + shell_quote(zip_arc) + " " + shell_quote(zip_dst));
        expect(make_zip.rc == 0 && zdecode.rc == 0 &&
                   compare_files(zroot_src / "a.txt", zip_dst / "a.txt") &&
                   compare_files(zroot_src / "sub" / "b.txt", zip_dst / "sub" / "b.txt"),
               "zip-import-rooted-roundtrip");

        const fs::path zip_json_dst = root / "zip_json_dst";
        CmdResult zjson = run_cmd_redirected(
            pipr_cmd(pipr) + " d -q --json " + shell_quote(zip_arc) + " " + shell_quote(zip_json_dst),
            fs::path(), root / "zip-json.stdout", root / "zip-json.stderr");
        std::string zip_json_out;
        expect(zjson.rc == 0 && path_size(root / "zip-json.stderr") == 0 &&
                   read_text_file(root / "zip-json.stdout", zip_json_out) &&
                   contains(zip_json_out, "\"operation\":\"extract\"") &&
                   contains(zip_json_out, zip_json_dst.string()) &&
                   compare_files(zroot_src / "a.txt", zip_json_dst / "a.txt"),
               "zip-json-extract-reports-exact-output");

        const fs::path traversal_zip = root / "zip-traversal.zip";
        expect(write_stored_zip(traversal_zip, {{"../evil.txt", {'x'}, 0}}), "zip-traversal-fixture-created");
        CmdResult ztrav = run_pipr(pipr, "d -q " + shell_quote(traversal_zip) + " " + shell_quote(root / "zip_trav_dst"));
        expect(ztrav.rc != 0 && contains(ztrav.output, "dotdot") && !fs::exists(root / "evil.txt"),
               "zip-import-rejects-traversal");

        const fs::path backslash_zip = root / "zip-backslash-traversal.zip";
        expect(write_stored_zip(backslash_zip, {{"..\\evil.txt", {'x'}, 0}}), "zip-backslash-fixture-created");
        CmdResult zback = run_pipr(pipr, "d -q " + shell_quote(backslash_zip) + " " + shell_quote(root / "zip_back_dst"));
        expect(zback.rc != 0 && contains(zback.output, "dotdot") && !fs::exists(root / "evil.txt"),
               "zip-import-rejects-backslash-traversal");

        const fs::path symlink_zip = root / "zip-symlink.zip";
        expect(write_stored_zip(symlink_zip, {{"link", {'/', 't', 'm', 'p'}, 0120777u << 16}}),
               "zip-symlink-fixture-created");
        CmdResult zlink = run_pipr(pipr, "d -q " + shell_quote(symlink_zip) + " " + shell_quote(root / "zip_link_dst"));
        expect(zlink.rc != 0 && contains(zlink.output, "absolute ZIP symlink target rejected") &&
                   !fs::exists(root / "zip_link_dst"),
               "zip-import-rejects-absolute-symlink");

        const fs::path good_links_zip = root / "zip-good-links.zip";
        expect(write_stored_zip(good_links_zip, {
                   {"root/file.txt", {'x'}, 0100644u << 16},
                   {"root/link", {'f', 'i', 'l', 'e', '.', 't', 'x', 't'}, 0120777u << 16},
                   {"root/sub/linkup", {'.', '.', '/', 'f', 'i', 'l', 'e', '.', 't', 'x', 't'}, 0120777u << 16},
               }), "zip-good-links-fixture-created");
        const fs::path links_dst = root / "zip_links_dst";
        CmdResult zgood = run_pipr(pipr, "d -q " + shell_quote(good_links_zip) + " " + shell_quote(links_dst));
        std::error_code link_ec;
        expect(zgood.rc == 0 && fs::is_symlink(links_dst / "link", link_ec) &&
                   fs::read_symlink(links_dst / "link", link_ec) == fs::path("file.txt") &&
                   fs::is_symlink(links_dst / "sub/linkup", link_ec) &&
                   fs::read_symlink(links_dst / "sub/linkup", link_ec) == fs::path("../file.txt"),
               "zip-import-preserves-contained-symlinks");

        // Extension-driven ZIP creation rejects symlinks consistently, then
        // validates Unicode regular files with independent unzip plus pipr.
        const fs::path zmake_src = root / "zip_make_src" / "zmake";
        fs::create_directories(zmake_src / "sub");
        write_text(zmake_src / "file.txt", "created zip alpha\n");
        write_text(zmake_src / "sub" / "nested.txt", "created zip beta\n");
        const std::string unicode_leaf = "h\xc3\xa9llo \xe4\xb8\x96\xe7\x95\x8c.txt";
        write_text(zmake_src / unicode_leaf, "unicode zip\n");
        std::error_code sym_ec;
        fs::create_symlink("file.txt", zmake_src / "link", sym_ec);
        const bool link_one_ok = !sym_ec;
        sym_ec.clear();
        fs::create_symlink("../file.txt", zmake_src / "sub" / "linkup", sym_ec);
        const bool link_two_ok = !sym_ec;
        const fs::path created_symlink_zip = root / "pipr-created-symlink.zip";
        CmdResult zsymlink_create = run_pipr(pipr, "c -q --mode fast -o " + shell_quote(created_symlink_zip) + " " + shell_quote(zmake_src));
        expect(link_one_ok && link_two_ok && zsymlink_create.rc != 0 && contains(zsymlink_create.output, "symlink") &&
                   !fs::exists(created_symlink_zip),
               "zip-create-rejects-symlink-inputs");
        fs::remove(zmake_src / "link");
        fs::remove(zmake_src / "sub" / "linkup");
        const fs::path created_zip = root / "pipr-created.zip";
        CmdResult zcreate = run_pipr(pipr, "c -q --mode fast -o " + shell_quote(created_zip) + " " + shell_quote(zmake_src));
        CmdResult zunzip = run_cmd("unzip -t " + shell_quote(created_zip));
        CmdResult ztest = run_pipr(pipr, "t -q " + shell_quote(created_zip));
        CmdResult zlist = run_pipr(pipr, "l " + shell_quote(created_zip));
        const fs::path created_dst = root / "zip_created_dst";
        CmdResult zcreated_extract = run_pipr(pipr, "d -q " + shell_quote(created_zip) + " " + shell_quote(created_dst));
        std::error_code created_link_ec;
        expect(zcreate.rc == 0 && zunzip.rc == 0 && ztest.rc == 0 &&
                   zlist.rc == 0 && contains(zlist.output, unicode_leaf) &&
                   zcreated_extract.rc == 0 &&
                   compare_files(zmake_src / "file.txt", created_dst / "file.txt") &&
                   compare_files(zmake_src / "sub" / "nested.txt", created_dst / "sub" / "nested.txt") &&
                   compare_files(zmake_src / unicode_leaf, created_dst / unicode_leaf),
               "zip-create-list-test-extract-unicode-roundtrip");

        std::vector<uint8_t> truncated_zip;
        expect(read_bytes(zip_arc, truncated_zip) && truncated_zip.size() > 16, "zip-truncate-fixture-read");
        truncated_zip.resize(truncated_zip.size() / 2);
        const fs::path damaged_zip = root / "zip-damaged.zip";
        write_bytes(damaged_zip, truncated_zip);
        CmdResult zdamage = run_pipr(pipr, "d -q " + shell_quote(damaged_zip) + " " + shell_quote(root / "zip_damage_dst"));
        expect(zdamage.rc != 0 && !fs::exists(root / "zip_damage_dst"), "zip-import-rejects-damaged-archive");
    }
#endif

#ifndef PIPR_NO_ZIP_WRITE
    // ZIP writing and pipr-to-ZIP transcoding are independent of ZIP import.
    // Independent unzip validation keeps this useful on native Windows builds.
    {
        const fs::path zsrc = root / "zip_write_src" / "zsrc";
        fs::create_directories(zsrc / "sub");
        write_text(zsrc / "file.txt", "portable zip alpha\n");
        write_text(zsrc / "sub" / "nested.txt", "portable zip beta\n");
        const std::string unicode_leaf = "h\xc3\xa9llo \xe4\xb8\x96\xe7\x95\x8c.txt";
        write_text(zsrc / unicode_leaf, "unicode zip\n");

        const fs::path direct_zip = root / "direct-portable.zip";
        CmdResult zcreate = run_pipr(pipr, "c -q --mode fast -o " + shell_quote(direct_zip) + " " + shell_quote(zsrc));
        CmdResult zunzip_test = run_cmd("unzip -t " + shell_quote(direct_zip));
        expect(zcreate.rc == 0 && zunzip_test.rc == 0,
               "zip-write-direct-unzip-valid" + (zcreate.rc == 0 ? "" : (":" + zcreate.output)));

        const fs::path source_arc = root / "zip-write-source.pipr";
        const fs::path transcoded_zip = root / "transcoded-portable.zip";
        CmdResult csource = run_pipr(pipr, "c -q --mode fast " + shell_quote(zsrc) + " " + shell_quote(source_arc));
        CmdResult tozip = run_pipr(pipr, "tozip " + shell_quote(source_arc) + " " + shell_quote(transcoded_zip));
        CmdResult unzip_test = run_cmd("unzip -t " + shell_quote(transcoded_zip));
        const fs::path unzip_out = root / "zip_write_unzip_out";
        fs::create_directories(unzip_out);
        CmdResult unzip_extract = run_cmd("unzip -q " + shell_quote(transcoded_zip) + " -d " + shell_quote(unzip_out));
        expect(csource.rc == 0 && tozip.rc == 0 && unzip_test.rc == 0 && unzip_extract.rc == 0 &&
                   compare_files(zsrc / "file.txt", unzip_out / "zsrc" / "file.txt") &&
                   compare_files(zsrc / "sub" / "nested.txt", unzip_out / "zsrc" / "sub" / "nested.txt") &&
                   compare_files(zsrc / unicode_leaf, unzip_out / "zsrc" / unicode_leaf),
               "tozip-unencrypted-roundtrip" + (tozip.rc == 0 ? "" : (":" + tozip.output)));

        const fs::path encrypted_arc = root / "zip-write-encrypted.pipr";
        CmdResult cencrypted = run_cmd("printf 'wave5-password\\n' | " + pipr_cmd(pipr) +
                                       " c -q --encrypt --password-stdin " + shell_quote(zsrc) + " " + shell_quote(encrypted_arc));
        const fs::path encrypted_zip = root / "encrypted-output.zip";
        CmdResult tozip_refused = run_pipr(pipr, "tozip " + shell_quote(encrypted_arc) + " " + shell_quote(encrypted_zip));
        CmdResult tozip_plain = run_cmd("printf 'wave5-password\\n' | " + pipr_cmd(pipr) +
                                        " tozip --plaintext-zip --password-stdin " + shell_quote(encrypted_arc) + " " + shell_quote(encrypted_zip));
        CmdResult encrypted_unzip_test = run_cmd("unzip -t " + shell_quote(encrypted_zip));
        expect(cencrypted.rc == 0 && tozip_refused.rc != 0 &&
                   contains(tozip_refused.output, "--plaintext-zip") &&
                   tozip_plain.rc == 0 && encrypted_unzip_test.rc == 0,
               "tozip-encrypted-requires-explicit-plaintext" +
                   (tozip_plain.rc == 0 ? "" : (":" + tozip_plain.output)));

        const fs::path link_target = zsrc / "file.txt";
        const fs::path link_path = zsrc / "link";
        pipr_os::unlink_path(link_path);
        if (create_symlink_path(pipr_os::path_from_utf8("file.txt"), link_path)) {
            const fs::path symlink_zip = root / "symlink-write-refused.zip";
            CmdResult zsymlink = run_pipr(pipr, "c -q --mode fast -o " + shell_quote(symlink_zip) + " " + shell_quote(zsrc));
            expect(zsymlink.rc != 0 && contains(zsymlink.output, "symlink") && !fs::exists(symlink_zip),
                   "zip-write-rejects-symlink-input");
            pipr_os::unlink_path(link_path);
        }
    }
#endif

    // Executable filter proof: filtered archive must be smaller and bit-exact.
    {
        const fs::path executable = pipr;
        const fs::path dir = root / "executable_filter";
        fs::create_directories(dir);
        const fs::path with = dir / "with.pipr";
        const fs::path without = dir / "without.pipr";
        const fs::path out = dir / "executable.out";
        CmdResult cf = run_pipr(pipr, "c --mode fast " + shell_quote(executable) + " " + shell_quote(with));
        CmdResult cn = run_pipr(pipr, "c --mode fast --no-filter " + shell_quote(executable) + " " + shell_quote(without));
        CmdResult d = run_pipr(pipr, "d " + shell_quote(with) + " " + shell_quote(out));
        const bool executable_ok = cf.rc == 0 && cn.rc == 0 && d.rc == 0 && compare_files(executable, out);
        expect(executable_ok, "executable-roundtrip" + (executable_ok ? "" : (":" + cf.output + "|" + cn.output + "|" + d.output)));
        expect(path_size(with) < path_size(without), "executable-filter-shrinks-archive");
    }

    // Solid archive edge tree: empty file, one byte, empty dirs, spaces,
    // executable permission bits, nested paths, exact metadata and contents.
    const fs::path edge_src = root / "edge_src";
    const fs::path edge_dst = root / "edge_dst";
    expect(make_edge_tree(edge_src), "edge-tree-created");
    {
        const fs::path arc = root / "edge.fast.pipr";
        CmdResult c = run_pipr(pipr, "c --mode fast " + shell_quote(edge_src) + " " + shell_quote(arc));
        CmdResult l = run_pipr(pipr, "l " + shell_quote(arc));
        CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
        CmdResult d = run_pipr(pipr, "d " + shell_quote(arc) + " " + shell_quote(edge_dst));
        CmdResult diff = run_cmd("diff -rq " + shell_quote(edge_src) + " " + shell_quote(edge_dst));
        std::string meta_detail;
        const bool meta_ok = compare_tree_metadata(edge_src, edge_dst, meta_detail);
        expect(c.rc == 0 && l.rc == 0 && t.rc == 0 && d.rc == 0, "solid-edge-cli-pass");
        expect(diff.rc == 0, "solid-edge-diff-rq" + (diff.rc == 0 ? "" : (":" + diff.output)));
        expect(meta_ok, "solid-edge-mode-mtime-preservation" + (meta_ok ? "" : (":" + meta_detail)));
        expect(contains(l.output, "file name with spaces.txt") && contains(l.output, "empty child"),
               "solid-list-paths");
        expect(fs::exists(edge_dst / "empty_dir") && fs::is_empty(edge_dst / "empty_dir"),
               "solid-empty-dir-preserved");
    }

    // Multiple input syntax: files/directories are represented as a solid archive.
    {
        const fs::path arc = root / "multi.pipr";
        const fs::path dst = root / "multi_dst";
        CmdResult c = run_pipr(pipr, "c --mode fast " + shell_quote(small / "hello.txt") + " " +
                               shell_quote(edge_src) + " -o " + shell_quote(arc));
        CmdResult d = run_pipr(pipr, "d " + shell_quote(arc) + " " + shell_quote(dst));
        expect(c.rc == 0 && d.rc == 0 && compare_files(small / "hello.txt", dst / "hello.txt") &&
                   compare_files(edge_src / "one.bin", dst / "edge_src" / "one.bin"),
               "solid-multiple-inputs");
    }

    // Symlink input rejection is explicit and clean.
    {
        const fs::path link = root / "broken-link";
        pipr_os::unlink_path(link);
        expect(create_symlink_path(pipr_os::path_from_utf8("missing-target"), link),
               "broken-link-fixture-created");
        CmdResult c = run_pipr(pipr, "c --mode fast " + shell_quote(link) + " " + shell_quote(root / "link.pipr"));
        expect(c.rc != 0 && contains(c.output, "symlink"), "symlink-input-rejected");
    }

    // Media filter integration: JPEG/CSV/WAV must beat their unfiltered archives
    // while remaining bit-exact.  Corrupt JPEG input must fall back cleanly.
    {
        const fs::path media = root / "media";
        fs::create_directories(media);
        const std::vector<std::pair<std::string, std::vector<uint8_t>>> media_inputs = {
            {"photo.jpg", embedded_jpeg()},
            {"logs.csv", make_test_csv()},
            {"audio.wav", make_test_wav()},
        };
        for (const auto &[name, bytes] : media_inputs) {
            const fs::path in = media / name;
            const fs::path with = media / (name + ".filter.pipr");
            const fs::path without = media / (name + ".raw.pipr");
            const fs::path out = media / (name + ".out");
            expect(write_bytes(in, bytes), "media-fixture-write-" + name);
            CmdResult cf = run_pipr(pipr, "c --mode fast " + shell_quote(in) + " " + shell_quote(with));
            CmdResult cn = run_pipr(pipr, "c --mode fast --no-filter " + shell_quote(in) + " " + shell_quote(without));
            CmdResult d = run_pipr(pipr, "d " + shell_quote(with) + " " + shell_quote(out));
            expect(cf.rc == 0 && cn.rc == 0 && d.rc == 0 && compare_files(in, out),
                   "media-roundtrip-" + name);
            expect(path_size(with) < path_size(without), "media-filter-shrinks-" + name);
            std::printf("INFO media %s filtered=%llu unfiltered=%llu raw=%llu\n", name.c_str(),
                        (unsigned long long)path_size(with), (unsigned long long)path_size(without),
                        (unsigned long long)path_size(in));
        }

        std::vector<uint8_t> corrupt = embedded_jpeg();
        if (corrupt.size() > 2000) corrupt[1500] ^= 0x10u;
        const fs::path cin = media / "corrupt.jpg";
        const fs::path carc = media / "corrupt.pipr";
        const fs::path cout = media / "corrupt.out";
        expect(write_bytes(cin, corrupt), "media-corrupt-write");
        CmdResult cc = run_pipr(pipr, "c --mode fast " + shell_quote(cin) + " " + shell_quote(carc));
        CmdResult cd = run_pipr(pipr, "d " + shell_quote(carc) + " " + shell_quote(cout));
        expect(cc.rc == 0 && cd.rc == 0 && compare_files(cin, cout), "media-corrupt-jpeg-clean-fallback");

        std::vector<uint8_t> trailing = embedded_jpeg();
        const std::string tail = "TRAILING-BYTES-AFTER-EOI";
        trailing.insert(trailing.end(), tail.begin(), tail.end());
        const fs::path tin = media / "trailing.jpg";
        const fs::path tarc = media / "trailing.pipr";
        const fs::path tout = media / "trailing.out";
        expect(write_bytes(tin, trailing), "media-trailing-write");
        CmdResult tc = run_pipr(pipr, "c --mode fast " + shell_quote(tin) + " " + shell_quote(tarc));
        CmdResult td = run_pipr(pipr, "d " + shell_quote(tarc) + " " + shell_quote(tout));
        expect(tc.rc == 0 && td.rc == 0 && compare_files(tin, tout), "media-jpeg-trailing-roundtrip");
    }

    // Per-file filtering inside mixed solid archives: JPEG payloads enter the
    // bypass lane while CSV/WAV/text remain in the compressible solid lane.
    {
        const fs::path mixed = root / "mixed_perfile_src";
        fs::create_directories(mixed / "nested");
        expect(write_bytes(mixed / "nested" / "progressive.jpg", embedded_progressive_jpeg()),
               "mixed-progressive-fixture-write");
        expect(write_bytes(mixed / "baseline.jpg", embedded_jpeg()), "mixed-baseline-fixture-write");
        expect(write_bytes(mixed / "logs.csv", make_test_csv()), "mixed-csv-fixture-write");
        expect(write_bytes(mixed / "audio.wav", make_test_wav()), "mixed-wav-fixture-write");
        const std::string text = "solid source text\nwith repeated repeated repeated lines\n";
        expect(write_bytes(mixed / "notes.txt", std::vector<uint8_t>(text.begin(), text.end())), "mixed-text-write");

        pipr_solid::PackOptions pack_options;
        pack_options.per_file_filters = true;
        pipr_solid::PackResult packed = pipr_solid::pack_inputs({mixed}, pack_options);
        expect(packed.ok && packed.manifest.version == 2 && packed.manifest.filtered_files >= 3 &&
                   packed.manifest.bypass_size > 0 && packed.manifest.compressible_size > 0,
               "solid-perfile-v2-manifest-lanes");
        pipr_solid::ParseResult direct_parse = pipr_solid::parse_manifest(packed.stream.data(), packed.stream.size());
        expect(direct_parse.ok, "solid-perfile-direct-parse");
        std::string direct_verify_error;
        expect(direct_parse.ok && pipr_solid::verify_file_crcs(packed.stream.data(), packed.stream.size(), direct_parse, direct_verify_error),
               "solid-perfile-direct-crc-verify");

        const fs::path arc = root / "mixed_perfile.fast.pipr";
        const fs::path raw_arc = root / "mixed_perfile.nofilter.pipr";
        const fs::path dst = root / "mixed_perfile_dst";
        CmdResult c = run_pipr(pipr, "c --mode fast " + shell_quote(mixed) + " " + shell_quote(arc));
        CmdResult cn = run_pipr(pipr, "c --mode fast --no-filter " + shell_quote(mixed) + " " + shell_quote(raw_arc));
        CmdResult d = run_pipr(pipr, "d " + shell_quote(arc) + " " + shell_quote(dst));
        CmdResult diff = run_cmd("diff -rq " + shell_quote(mixed) + " " + shell_quote(dst));
        expect(c.rc == 0 && cn.rc == 0 && d.rc == 0, "solid-perfile-mixed-roundtrip");
        expect(diff.rc == 0, "solid-perfile-mixed-diff-rq");
        expect(path_size(arc) < path_size(raw_arc), "solid-perfile-filter-shrinks-mixed");
    }

    // Standard six-input matrix in fast and balanced modes.
    const std::vector<std::string> standard_names = {
        "lean1m.bin", "mozilla1m.bin", "xray1m.bin", "enwik1m.bin", "random64k.bin", "zeros1m.bin"
    };
    const fs::path standard_dir = root / "standard";
    fs::create_directories(standard_dir);
    for (const std::string mode : {"fast", "balanced", "turbo", "hutter", "swift"}) {
        for (const std::string &name : standard_names) {
            const fs::path in = inputs / name;
            const fs::path arc = standard_dir / (name + "." + mode + ".pipr");
            const fs::path out = standard_dir / (name + "." + mode + ".out");
            CmdResult c = run_pipr(pipr, "c --mode " + mode + " " + shell_quote(in) + " " + shell_quote(arc));
            CmdResult d = run_pipr(pipr, "d " + shell_quote(arc) + " " + shell_quote(out));
            CmdResult t = run_pipr(pipr, "t " + shell_quote(arc));
            CmdResult l = run_pipr(pipr, "l " + shell_quote(arc));
            const bool exists = fs::exists(in);
            const bool cmp = exists && compare_files(in, out);
            expect(exists && c.rc == 0 && d.rc == 0 && cmp, "standard-cmp-" + mode + "-" + name);
            expect(t.rc == 0 && contains(t.output, "OK (SHA-256 verified)"),
                   "standard-test-" + mode + "-" + name);
            // swift keeps the fast engine's archive for non-text input when it is smaller
            const bool backend_ok = contains(l.output, "backend=" + mode) ||
                                    (mode == "swift" && contains(l.output, "backend=fast"));
            expect(l.rc == 0 && backend_ok, "standard-list-" + mode + "-" + name);
        }
    }
    // Corruption and truncation: checksums or strict framing must reject before output.
    {
        const fs::path rand_in = root / "random4k.bin";
        write_bytes(rand_in, deterministic_bytes(4096, 99));
        const fs::path arc = root / "random4k.pipr";
        CmdResult c = run_pipr(pipr, "c --mode fast " + shell_quote(rand_in) + " " + shell_quote(arc));
        expect(c.rc == 0, "security-random-archive-created");
        std::vector<uint8_t> bytes;
        expect(read_bytes(arc, bytes), "security-random-archive-read");
        if (!bytes.empty()) {
            std::vector<uint8_t> flip = bytes;
            flip[flip.size() - 20] ^= 1u;
            write_bytes(root / "random4k.flip.pipr", flip);
            CmdResult r = run_pipr(pipr, "t " + shell_quote(root / "random4k.flip.pipr"));
            expect(r.rc != 0 && (contains(r.output, "CRC-32 mismatch") || contains(r.output, "SHA-256 mismatch")),
                   "security-bitflip-checksum-reject");

            std::vector<uint8_t> trunc(bytes.begin(), bytes.end() - 1);
            write_bytes(root / "random4k.trunc.pipr", trunc);
            r = run_pipr(pipr, "t " + shell_quote(root / "random4k.trunc.pipr"));
            expect(r.rc != 0 && contains(r.output, "truncated"), "security-truncated-reject");

            std::vector<uint8_t> bad = bytes;
            bad[10] ^= 1u;
            write_bytes(root / "random4k.badheader.pipr", bad);
            r = run_pipr(pipr, "t " + shell_quote(root / "random4k.badheader.pipr"));
            expect(r.rc != 0 && contains(r.output, "header CRC-32"), "security-header-crc-reject");
        }
    }


    // Red-team allocation-bomb archives: strict backend geometry must reject
    // these tiny inputs before pre-allocating attacker-declared outputs.
    {
        static const uint8_t stream256_archive[] = {0x50,0x50,0x52,0x32,0x01,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x1c,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xde,0x6e,0x69,0x3f,0x50,0x49,0x50,0x52,0x04,0x00,0x00,0x77,0x00,0x00,0x00,0x10,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x10,0x00,0x00,0x00,0x00};
        const fs::path stream256_path = root / "stream256.pipr";
        expect(write_bytes(stream256_path, std::vector<uint8_t>(stream256_archive, stream256_archive + sizeof(stream256_archive))), "bomb-stream256-write");
        CmdResult stream256_r = run_pipr(pipr, "t " + shell_quote(stream256_path));
        expect(stream256_r.rc != 0 && stream256_r.seconds * 1000.0 < 100.0, "bomb-stream256-fast-reject");
        static const uint8_t dict256_archive[] = {0x50,0x50,0x52,0x32,0x01,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x2f,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x40,0x3a,0x2b,0x34,0x50,0x49,0x50,0x52,0x05,0x00,0x01,0x77,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x10,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00};
        const fs::path dict256_path = root / "dict256.pipr";
        expect(write_bytes(dict256_path, std::vector<uint8_t>(dict256_archive, dict256_archive + sizeof(dict256_archive))), "bomb-dict256-write");
        CmdResult dict256_r = run_pipr(pipr, "t " + shell_quote(dict256_path));
        expect(dict256_r.rc != 0 && dict256_r.seconds * 1000.0 < 100.0, "bomb-dict256-fast-reject");
        static const uint8_t ezraw256_archive[] = {0x50,0x50,0x52,0x32,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x0d,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x19,0xa2,0x8f,0x6d,0x45,0x5a,0x04,0x00,0x80,0x80,0x80,0x80,0x01,0x01,0x01,0x00,0x00};
        const fs::path ezraw256_path = root / "ezraw256.pipr";
        expect(write_bytes(ezraw256_path, std::vector<uint8_t>(ezraw256_archive, ezraw256_archive + sizeof(ezraw256_archive))), "bomb-ezraw256-write");
        CmdResult ezraw256_r = run_pipr(pipr, "t " + shell_quote(ezraw256_path));
        expect(ezraw256_r.rc != 0 && ezraw256_r.seconds * 1000.0 < 100.0, "bomb-ezraw256-fast-reject");
        static const uint8_t ezblocks10m_archive[] = {0x50,0x50,0x52,0x32,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x09,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xe3,0xac,0xc5,0xe9,0x45,0x5a,0x04,0x00,0x00,0x80,0xad,0xe2,0x04};
        const fs::path ezblocks10m_path = root / "ezblocks10m.pipr";
        expect(write_bytes(ezblocks10m_path, std::vector<uint8_t>(ezblocks10m_archive, ezblocks10m_archive + sizeof(ezblocks10m_archive))), "bomb-ezblocks10m-write");
        CmdResult ezblocks10m_r = run_pipr(pipr, "t " + shell_quote(ezblocks10m_path));
        expect(ezblocks10m_r.rc != 0 && ezblocks10m_r.seconds * 1000.0 < 100.0, "bomb-ezblocks10m-fast-reject");
    }

    // Turbo-backend hostile framing: huge block counts and impossible expansion
    // ratios are rejected by the backend before any large output allocation.
    {
        const fs::path seed_in = small / "hello.txt";
        const fs::path valid_arc = root / "turbo-valid.pipr";
        CmdResult c = run_pipr(pipr, "c --mode turbo " + shell_quote(seed_in) + " " + shell_quote(valid_arc));
        expect(c.rc == 0, "security-turbo-valid-created");
        std::vector<uint8_t> valid;
        expect(read_bytes(valid_arc, valid), "security-turbo-valid-read");
        if (!valid.empty()) {
            std::vector<uint8_t> huge_nb = replace_turbo_backend(valid, hostile_fastcm_archive(1, 1000000));
            write_bytes(root / "turbo-huge-nblocks.pipr", huge_nb);
            CmdResult r = run_pipr(pipr, "t " + shell_quote(root / "turbo-huge-nblocks.pipr"));
            expect(r.rc != 0 && r.seconds < 1.0, "security-turbo-huge-nblocks-reject");

            std::vector<uint8_t> huge_raw = replace_turbo_backend(valid, hostile_fastcm_archive(uint64_t(1) << 30, 1));
            write_bytes(root / "turbo-huge-raw.pipr", huge_raw);
            r = run_pipr(pipr, "t " + shell_quote(root / "turbo-huge-raw.pipr"));
            expect(r.rc != 0 && r.seconds < 1.0, "security-turbo-huge-raw-reject");

            std::vector<uint8_t> flip = valid;
            if (flip.size() > 100) flip[flip.size() - 20] ^= 1u;
            write_bytes(root / "turbo-bitflip.pipr", flip);
            r = run_pipr(pipr, "t " + shell_quote(root / "turbo-bitflip.pipr"));
            expect(r.rc != 0, "security-turbo-bitflip-reject");

            std::vector<uint8_t> trunc(valid.begin(), valid.end() - 1);
            write_bytes(root / "turbo-truncated.pipr", trunc);
            r = run_pipr(pipr, "t " + shell_quote(root / "turbo-truncated.pipr"));
            expect(r.rc != 0, "security-turbo-truncated-reject");
        }
    }

    // Synthetic path traversal injection into a STORE-backed solid archive.
    // The outer SHA-256/CRC-32 and header CRC are recomputed so the solid-path
    // validator itself is the security boundary under test.
    {
        const fs::path travsrc = root / "travsrc";
        fs::create_directories(travsrc / "xx");
        write_bytes(travsrc / "xx" / "evil", deterministic_bytes(4096, 77));
        const fs::path arc = root / "trav.pipr";
        CmdResult c = run_pipr(pipr, "c --mode fast " + shell_quote(travsrc) + " " + shell_quote(arc));
        expect(c.rc == 0, "traversal-fixture-archive-created");
        std::vector<uint8_t> b;
        expect(read_bytes(arc, b), "traversal-fixture-archive-read");
        const std::string needle = "xx/evil";
        size_t pos = std::string((const char *)b.data(), b.size()).find(needle);
        size_t solid_start = std::string((const char *)b.data(), b.size()).find("PSLD", 78);
        bool fixture_shape = pos != std::string::npos && solid_start != std::string::npos && solid_start < b.size();
        if (fixture_shape) {
            std::memcpy(b.data() + pos, "../evil", 7);
            const uint8_t *raw = b.data() + solid_start;
            const size_t raw_len = b.size() - solid_start;
            const auto sha = pipr_solid::Sha256::compute(raw, raw_len);
            const uint32_t crc = pipr_solid::Crc32::compute(raw, raw_len);
            std::copy(sha.begin(), sha.end(), b.begin() + 14);
            for (int i = 0; i < 4; ++i) b[46 + i] = (uint8_t)(crc >> (i * 8));
            pipr_solid::Crc32 header_crc;
            header_crc.update(b.data(), 74);
            if ((b[5] & 0x40u) != 0 && b.size() > 78) {
                const size_t name_len = b[78];
                if (b.size() >= 79 + name_len) header_crc.update(b.data() + 78, 1 + name_len);
            }
            const uint32_t hcrc = header_crc.value();
            for (int i = 0; i < 4; ++i) b[74 + i] = (uint8_t)(hcrc >> (i * 8));
            write_bytes(root / "trav.malicious.pipr", b);
            CmdResult t = run_pipr(pipr, "t " + shell_quote(root / "trav.malicious.pipr"));
            CmdResult d = run_pipr(pipr, "d " + shell_quote(root / "trav.malicious.pipr") + " " + shell_quote(root / "travout"));
            expect(t.rc != 0 && contains(t.output, "path traversal"), "security-test-rejects-traversal");
            expect(d.rc != 0 && contains(d.output, "path traversal"), "security-decode-rejects-traversal");
            expect(!fs::exists(root / "evil"), "security-traversal-no-outside-file");
        } else {
            expect(false, "security-traversal-fixture-shape");
        }
    }

    // Direct manifest validation/extraction test independent of CLI mutation.
    {
        pipr_solid::Manifest m;
        pipr_solid::Entry e;
        e.type = pipr_solid::EntryType::File;
        e.path = "../evil";
        e.mode = 0644;
        e.size = 1;
        e.crc32 = pipr_solid::Crc32::compute((const uint8_t *)"x", 1);
        m.entries.push_back(e);
        m.data_size = 1;
        m.file_count = 1;
        std::vector<uint8_t> stream;
        expect(pipr_solid::serialize_manifest(m, stream), "direct-malicious-manifest-serialized");
        stream.push_back('x');
        pipr_solid::ExtractResult ex = pipr_solid::extract_stream(stream.data(), stream.size(), root / "directout");
        expect(!ex.ok && contains(ex.error, "path traversal"), "direct-manifest-rejects-traversal");
    }

    // Persistent v3 filename-container and extraction-hardening regression
    // coverage (golden vectors, hostile manifests, hostile ZIPs, fuzz).
    run_security_regression_suites(pipr, root);

    // Repository-source solid archive correctness and metadata coverage.
    const fs::path repo_src = root / "repo_src";
    copy_repo_sources(repo, repo_src);
    expect(fs::exists(repo_src / "native" / "pipr_v2.cpp") && fs::exists(repo_src / "native" / "pipr_fusion.hpp"),
           "repo-source-fixture-created");
    {
        const fs::path fast_arc = root / "repo.fast.pipr";
        const fs::path bal_arc = root / "repo.balanced.pipr";
        CmdResult fast_c = run_pipr(pipr, "c --mode fast " + shell_quote(repo_src) + " " + shell_quote(fast_arc));
        CmdResult bal_c = run_pipr(pipr, "c --mode balanced " + shell_quote(repo_src) + " " + shell_quote(bal_arc));
        expect(fast_c.rc == 0 && bal_c.rc == 0, "repo-solid-archives-created");

        const fs::path fast_dst = root / "repo_fast_dst";
        const fs::path bal_dst = root / "repo_bal_dst";
        CmdResult fast_d = run_pipr(pipr, "d " + shell_quote(fast_arc) + " " + shell_quote(fast_dst));
        CmdResult bal_d = run_pipr(pipr, "d " + shell_quote(bal_arc) + " " + shell_quote(bal_dst));
        CmdResult diff_fast = run_cmd("diff -rq " + shell_quote(repo_src) + " " + shell_quote(fast_dst));
        CmdResult diff_bal = run_cmd("diff -rq " + shell_quote(repo_src) + " " + shell_quote(bal_dst));
        std::string meta_detail;
        const bool meta_ok = compare_tree_metadata(repo_src, bal_dst, meta_detail);
        const bool repo_extracts_ok = fast_d.rc == 0 && bal_d.rc == 0;
        expect(repo_extracts_ok, "repo-solid-extracts" + (repo_extracts_ok ? "" : (":" + fast_d.output + "|" + bal_d.output)));
        expect(diff_fast.rc == 0, "repo-solid-fast-diff-rq");
        expect(diff_bal.rc == 0, "repo-solid-balanced-diff-rq");
        expect(meta_ok, "repo-solid-balanced-mode-mtime" + (meta_ok ? "" : (":" + meta_detail)));

        CmdResult fast_t = run_pipr(pipr, "t " + shell_quote(fast_arc));
        CmdResult bal_t = run_pipr(pipr, "t " + shell_quote(bal_arc));
        CmdResult fast_l = run_pipr(pipr, "l " + shell_quote(fast_arc));
        CmdResult bal_l = run_pipr(pipr, "l " + shell_quote(bal_arc));
        expect(fast_t.rc == 0 && bal_t.rc == 0, "repo-solid-test-pass");
        expect(fast_l.rc == 0 && bal_l.rc == 0 && contains(bal_l.output, "pipr_fusion.hpp"),
               "repo-solid-list-pass");

    }

    std::printf("SUMMARY pass=%d fail=%d root=%s\n", g_pass, g_fail, root_text.c_str());
    return g_fail == 0 ? 0 : 1;
}
