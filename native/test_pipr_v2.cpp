// test_pipr_v2.cpp -- end-to-end integration, security, and benchmark suite
// for the unified pipr v2 product binary.  The harness itself uses only the
// C++ standard library/POSIX plus the system archiver CLIs used as benchmark
// baselines.  It is intentionally run outside the repository tree:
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
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "pipr_solid.hpp"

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
    const std::string s = p.string();
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

static CmdResult run_cmd(const std::string &cmd) {
    CmdResult r;
    auto t0 = std::chrono::steady_clock::now();
    const std::string wrapped = cmd + " 2>&1";
    FILE *pipe = ::popen(wrapped.c_str(), "r");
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
    const int status = ::pclose(pipe);
    if (WIFEXITED(status)) r.rc = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) r.rc = 128 + WTERMSIG(status);
    else r.rc = status;
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

static bool write_bytes(const fs::path &path, const std::vector<uint8_t> &data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    if (!data.empty()) out.write((const char *)data.data(), (std::streamsize)data.size());
    out.close();
    return !!out;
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
        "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";
    std::vector<uint8_t> out;
    if (!base64_decode(encoded, out)) out.clear();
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

#if defined(__APPLE__)
static timespec stat_mtime(const struct stat &st) { return st.st_mtimespec; }
#else
static timespec stat_mtime(const struct stat &st) { return st.st_mtim; }
#endif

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
        struct stat ss{}, ds{};
        if (::lstat(sp.c_str(), &ss) != 0 || ::lstat(dp.c_str(), &ds) != 0) {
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
        const timespec sm = stat_mtime(ss);
        const timespec dm = stat_mtime(ds);
        if (sm.tv_sec != dm.tv_sec || sm.tv_nsec != dm.tv_nsec) {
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
    if (::chmod((root / "exec" / "random.bin").c_str(), 0755) != 0) return false;
    return true;
}

struct StandardRow {
    std::string input;
    std::string mode;
    uint64_t raw = 0;
    uint64_t compressed = 0;
    double compress_seconds = 0.0;
};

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
    if (fs::exists(root, ec) && root.string().find("/tmp/pipr2/pipr_v2_test") != 0) {
        std::fprintf(stderr, "refusing to clean existing test root outside /tmp/pipr2/pipr_v2_test: %s\n", root.c_str());
        return 2;
    }
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create test root: %s\n", ec.message().c_str());
        return 2;
    }

    std::printf("pipr v2 integration suite\n  binary=%s\n  inputs=%s\n  root=%s\n",
                pipr.c_str(), inputs.c_str(), root.c_str());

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
    }

    // Small-file modes, including empty and one-byte edge cases.
    const fs::path small = root / "small";
    fs::create_directories(small);
    write_bytes(small / "empty.bin", {});
    write_text(small / "one.bin", "A");
    write_text(small / "hello.txt", "hello hello hello hello hello\n");
    for (const std::string mode : {"fast", "balanced", "ultra"}) {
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

    // Neural hook must degrade cleanly in this build.
    {
        const fs::path arc = small / "neural.pipr";
        const fs::path out = small / "neural.out";
        CmdResult c = run_pipr(pipr, "c --mode ultra --neural " + shell_quote(small / "hello.txt") + " " + shell_quote(arc));
        CmdResult d = run_pipr(pipr, "d " + shell_quote(arc) + " " + shell_quote(out));
        expect(c.rc == 0 && contains(c.output, "neural hook") && d.rc == 0 &&
                   compare_files(small / "hello.txt", out), "neural-hook-graceful");
    }

    // Mach-O executable filter proof: filtered archive must be smaller and bit-exact.
    {
        fs::path macho = "/Users/alex/pipr/native/exp_fusion";
        if (!fs::exists(macho)) macho = pipr;
        const fs::path dir = root / "macho";
        fs::create_directories(dir);
        const fs::path with = dir / "with.pipr";
        const fs::path without = dir / "without.pipr";
        const fs::path out = dir / "macho.out";
        CmdResult cf = run_pipr(pipr, "c --mode fast " + shell_quote(macho) + " " + shell_quote(with));
        CmdResult cn = run_pipr(pipr, "c --mode fast --no-filter " + shell_quote(macho) + " " + shell_quote(without));
        CmdResult d = run_pipr(pipr, "d " + shell_quote(with) + " " + shell_quote(out));
        expect(cf.rc == 0 && cn.rc == 0 && d.rc == 0 && compare_files(macho, out), "macho-roundtrip");
        expect(path_size(with) < path_size(without), "macho-filter-shrinks-archive");
        std::printf("INFO macho filtered=%llu unfiltered=%llu saving=%lld bytes\n",
                    (unsigned long long)path_size(with), (unsigned long long)path_size(without),
                    (long long)path_size(without) - (long long)path_size(with));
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
        expect(diff.rc == 0, "solid-edge-diff-rq");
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
        ::unlink(link.c_str());
        ::symlink("missing-target", link.c_str());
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

    // Standard six-input matrix in fast and balanced modes.
    const std::vector<std::string> standard_names = {
        "lean1m.bin", "mozilla1m.bin", "xray1m.bin", "enwik1m.bin", "random64k.bin", "zeros1m.bin"
    };
    std::vector<StandardRow> rows;
    const fs::path standard_dir = root / "standard";
    fs::create_directories(standard_dir);
    for (const std::string mode : {"fast", "balanced"}) {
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
            expect(l.rc == 0 && contains(l.output, "backend=" + mode),
                   "standard-list-" + mode + "-" + name);
            rows.push_back({name, mode, exists ? path_size(in) : 0, path_size(arc), c.seconds});
        }
    }
    {
        std::ofstream csv(root / "standard_results.csv");
        csv << "input,mode,raw,compressed,ratio_percent,bpb,compress_wall_seconds\n";
        for (const StandardRow &r : rows) {
            const double ratio = r.raw ? 100.0 * (double)r.compressed / (double)r.raw : 0.0;
            const double bpb = r.raw ? 8.0 * (double)r.compressed / (double)r.raw : 0.0;
            csv << r.input << ',' << r.mode << ',' << r.raw << ',' << r.compressed << ','
                << ratio << ',' << bpb << ',' << r.compress_seconds << "\n";
            std::printf("INFO standard %s %-8s raw=%llu comp=%llu ratio=%.2f%% bpb=%.4f\n",
                        r.input.c_str(), r.mode.c_str(), (unsigned long long)r.raw,
                        (unsigned long long)r.compressed, ratio, bpb);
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
            const uint32_t hcrc = pipr_solid::Crc32::compute(b.data(), 74);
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

    // Real-world solid repository-source benchmark versus tar+zstd/xz/zip.
    const fs::path repo_src = root / "repo_src";
    copy_repo_sources(repo, repo_src);
    expect(fs::exists(repo_src / "native" / "pipr_v2.cpp") || fs::exists(repo_src / "native" / "exp_fusion.cpp"),
           "repo-source-fixture-created");
    {
        const fs::path tar = root / "repo.tar";
        const fs::path zst = root / "repo.tar.zst";
        const fs::path xz = root / "repo.tar.xz";
        const fs::path zip = root / "repo.zip";
        CmdResult tar_r = run_cmd("tar -cf " + shell_quote(tar) + " -C " + shell_quote(repo_src) + " .");
        CmdResult zst_r = run_cmd("zstd -19 -q -f " + shell_quote(tar) + " -o " + shell_quote(zst));
        CmdResult xz_r = run_cmd("xz -9e -c " + shell_quote(tar) + " > " + shell_quote(xz));
        CmdResult zip_r = run_cmd("(cd " + shell_quote(repo_src) + " && zip -9 -q -r " + shell_quote(zip) + " .)");
        expect(tar_r.rc == 0 && zst_r.rc == 0 && xz_r.rc == 0 && zip_r.rc == 0, "benchmark-baselines-created");

        const fs::path fast_arc = root / "repo.fast.pipr";
        const fs::path bal_arc = root / "repo.balanced.pipr";
        CmdResult fast_c = run_pipr(pipr, "c --mode fast " + shell_quote(repo_src) + " " + shell_quote(fast_arc));
        CmdResult bal_c = run_pipr(pipr, "c --mode balanced " + shell_quote(repo_src) + " " + shell_quote(bal_arc));
        expect(fast_c.rc == 0 && bal_c.rc == 0, "benchmark-pipr-archives-created");

        const fs::path fast_dst = root / "repo_fast_dst";
        const fs::path bal_dst = root / "repo_bal_dst";
        CmdResult fast_d = run_pipr(pipr, "d " + shell_quote(fast_arc) + " " + shell_quote(fast_dst));
        CmdResult bal_d = run_pipr(pipr, "d " + shell_quote(bal_arc) + " " + shell_quote(bal_dst));
        CmdResult diff_fast = run_cmd("diff -rq " + shell_quote(repo_src) + " " + shell_quote(fast_dst));
        CmdResult diff_bal = run_cmd("diff -rq " + shell_quote(repo_src) + " " + shell_quote(bal_dst));
        std::string meta_detail;
        const bool meta_ok = compare_tree_metadata(repo_src, bal_dst, meta_detail);
        expect(fast_d.rc == 0 && bal_d.rc == 0, "benchmark-pipr-extracts");
        expect(diff_fast.rc == 0, "benchmark-fast-diff-rq");
        expect(diff_bal.rc == 0, "benchmark-balanced-diff-rq");
        expect(meta_ok, "benchmark-balanced-mode-mtime" + (meta_ok ? "" : (":" + meta_detail)));

        CmdResult fast_t = run_pipr(pipr, "t " + shell_quote(fast_arc));
        CmdResult bal_t = run_pipr(pipr, "t " + shell_quote(bal_arc));
        CmdResult fast_l = run_pipr(pipr, "l " + shell_quote(fast_arc));
        CmdResult bal_l = run_pipr(pipr, "l " + shell_quote(bal_arc));
        expect(fast_t.rc == 0 && bal_t.rc == 0, "benchmark-pipr-test-pass");
        expect(fast_l.rc == 0 && bal_l.rc == 0 && contains(bal_l.output, "exp_fusion.cpp"),
               "benchmark-pipr-list-pass");

        const uint64_t zst_sz = path_size(zst);
        const uint64_t xz_sz = path_size(xz);
        const uint64_t zip_sz = path_size(zip);
        const uint64_t fast_sz = path_size(fast_arc);
        const uint64_t bal_sz = path_size(bal_arc);
        std::ofstream csv(root / "solid_benchmark.csv");
        csv << "tool,bytes,wall_seconds\n";
        csv << "tar+zstd-19," << zst_sz << ',' << zst_r.seconds << "\n";
        csv << "tar+xz-9e," << xz_sz << ',' << xz_r.seconds << "\n";
        csv << "zip-9," << zip_sz << ',' << zip_r.seconds << "\n";
        csv << "pipr-fast," << fast_sz << ',' << fast_c.seconds << "\n";
        csv << "pipr-balanced," << bal_sz << ',' << bal_c.seconds << "\n";
        std::printf("INFO benchmark tar+zstd-19=%llu tar+xz-9e=%llu zip-9=%llu pipr-fast=%llu pipr-balanced=%llu\n",
                    (unsigned long long)zst_sz, (unsigned long long)xz_sz, (unsigned long long)zip_sz,
                    (unsigned long long)fast_sz, (unsigned long long)bal_sz);
    }

    std::printf("SUMMARY pass=%d fail=%d root=%s\n", g_pass, g_fail, root.c_str());
    return g_fail == 0 ? 0 : 1;
}
