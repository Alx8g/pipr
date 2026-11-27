// hutter_tool: experiment driver for pipr_hutter.hpp
//   hutter_tool c <in> <out> [-T n] [-L lanes] [-H htbits]
//   hutter_tool d <in> <out> [-T n]
//   hutter_tool t <in>... [-T n] [-L lanes] [-H htbits]   (in-memory round trip, prints TSV)
#include "pipr_hutter.hpp"

#include <chrono>
#include <cstdio>
#include <sys/resource.h>
#include <fstream>
#include <iterator>

static std::vector<uint8_t> slurp(const char *f) {
    std::ifstream s(f, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(s)), std::istreambuf_iterator<char>());
}
static bool spit(const char *f, const std::vector<uint8_t> &v) {
    std::ofstream s(f, std::ios::binary);
    s.write((const char *)v.data(), (std::streamsize)v.size());
    return (bool)s;
}
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double cpu() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return u.ru_utime.tv_sec + u.ru_utime.tv_usec * 1e-6 + u.ru_stime.tv_sec + u.ru_stime.tv_usec * 1e-6;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: hutter_tool c|d|t in [out] [-T n] [-L lanes] [-H htbits]\n");
        return 2;
    }
    const char cmd = argv[1][0];
    pipr_hutter::Options opt;
    std::vector<const char *> files;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-T" && i + 1 < argc) opt.threads = std::atoi(argv[++i]);
        else if (a == "-L" && i + 1 < argc) opt.lanes = std::atoi(argv[++i]);
        else if (a == "-H" && i + 1 < argc) opt.ht_bits = std::atoi(argv[++i]);
        else if (a == "-W" && i + 1 < argc) opt.wrt = std::atoi(argv[++i]);
        else if (a == "-B" && i + 1 < argc) opt.backend = std::atoi(argv[++i]);
        else if (a == "-Z" && i + 1 < argc) opt.lzp = std::atoi(argv[++i]);
        else if (a == "-M" && i + 1 < argc) opt.lzp_min = std::atoi(argv[++i]);
        else if (a == "-S" && i + 1 < argc) opt.qsegs = std::atoi(argv[++i]);
        else if (a == "-O" && i + 1 < argc) opt.dict_order = std::atoi(argv[++i]);
        else if (a == "-K" && i + 1 < argc) opt.bwt_blocks = std::atoi(argv[++i]);
        else files.push_back(argv[i]);
    }
    if (cmd == 'w') {  // write the word-transformed stream (whole input as one segment) + dictionary
        if (files.size() != 2) { std::fprintf(stderr, "need in and out\n"); return 2; }
        auto in = slurp(files[0]);
        pipr_hwrt::Dict d;
        pipr_hwrt::BuildStats bs;
        const double t0 = now();
        const bool pays = pipr_hwrt::build(in.data(), in.size(), d, &bs, (size_t)256 << 20, opt.threads, opt.wrt >= 2 ? 1 : 0);
        const double t1 = now();
        std::vector<uint8_t> t;
        pipr_hwrt::encode(d, in.data(), in.size(), t);
        const double t2 = now();
        std::vector<uint8_t> back(in.size());
        const bool ok = pipr_hwrt::decode(d, t.data(), t.size(), back.data(), back.size()) && back == in;
        const double t3 = now();
        spit(files[1], t);
        auto ser = d.serialize();
        spit((std::string(files[1]) + ".dict").c_str(), ser);
        std::fprintf(stderr, "wrt %zu -> %zu (dict %zu B, %zu words, K=%d) pays=%d est_saving=%llu escapes=%llu build %.2fs enc %.2fs dec %.2fs %s\n",
                     in.size(), t.size(), ser.size(), d.words.size(), d.K, (int)pays, (unsigned long long)bs.est_saving,
                     (unsigned long long)bs.escapes, t1 - t0, t2 - t1, t3 - t2, ok ? "RT-PASS" : "RT-FAIL");
        return ok ? 0 : 1;
    }
    if (cmd == 'c' || cmd == 'd') {
        if (files.size() != 2) { std::fprintf(stderr, "need in and out\n"); return 2; }
        auto in = slurp(files[0]);
        std::vector<uint8_t> out;
        const double t0 = now();
        if (cmd == 'c') {
            pipr_hutter::compress(in.data(), in.size(), opt, out);
        } else {
            std::string err;
            if (!pipr_hutter::decompress(in.data(), in.size(), opt.threads, out, err)) {
                std::fprintf(stderr, "error: %s\n", err.c_str());
                return 1;
            }
        }
        const double t1 = now();
        if (!spit(files[1], out)) { std::fprintf(stderr, "write failed\n"); return 1; }
        std::fprintf(stderr, "%c %zu -> %zu  %.3f s  %.2f MB/s\n", cmd, in.size(), out.size(), t1 - t0,
                     (double)(cmd == 'c' ? in.size() : out.size()) / (t1 - t0) / 1e6);
        return 0;
    }
    for (const char *f : files) {
        auto in = slurp(f);
        std::vector<uint8_t> c, d;
        pipr_hutter::Stats st;
        const double t0 = now(), u0 = cpu();
        pipr_hutter::compress(in.data(), in.size(), opt, c, &st);
        const double t1 = now(), u1 = cpu();
        std::string err;
        const bool ok = pipr_hutter::decompress(c.data(), c.size(), opt.threads, d, err);
        const double t2 = now(), u2 = cpu();
        const bool same = ok && d == in;
        const char *b = std::strrchr(f, '/');
        std::printf("%s\t%zu\t%zu\t%.3f\t%.3f\t%.2f\t%s\tL=%d wrt=%d coded=%zu dict=%zu cpu_e=%.2f cpu_d=%.2f\n", b ? b + 1 : f,
                    in.size(), c.size(), t1 - t0, t2 - t1, in.size() / (t1 - t0) / 1e6, same ? "PASS" : "FAIL", st.lanes,
                    (int)st.wrt, st.coded_bytes, st.dict_bytes, u1 - u0, u2 - u1);
        std::fflush(stdout);
    }
    return 0;
}
