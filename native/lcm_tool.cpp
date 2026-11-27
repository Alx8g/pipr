// lcm_tool -- standalone driver for pipr_lcm.hpp experiments.
//   lcm_tool c [-L lanes] [-S step] in out
//   lcm_tool d in out
#include "pipr_lcm.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>

static bool read_file(const char *p, std::vector<uint8_t> &v) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    v.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}
static bool write_file(const char *p, const std::vector<uint8_t> &v) {
    std::ofstream f(p, std::ios::binary);
    f.write((const char *)v.data(), (std::streamsize)v.size());
    return (bool)f;
}

int main(int argc, char **argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: lcm_tool c|d [-L n] [-S n] in out\n"); return 2; }
    const char mode = argv[1][0];
    pipr_lcm::Params prm;
    int i = 2;
    for (; i + 1 < argc && argv[i][0] == '-'; i += 2) {
        if (argv[i][1] == 'L') prm.lanes = std::atoi(argv[i + 1]);
        else if (argv[i][1] == 'S') prm.step = std::atoi(argv[i + 1]);
    }
    if (i + 1 >= argc) return 2;
    std::vector<uint8_t> in, out;
    if (!read_file(argv[i], in)) { std::perror(argv[i]); return 1; }
    const auto t0 = std::chrono::steady_clock::now();
    if (mode == 'c') {
        out = pipr_lcm::compress(in.data(), in.size(), prm);
    } else {
        std::string err;
        if (!pipr_lcm::decompress(in.data(), in.size(), out, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!write_file(argv[i + 1], out)) { std::perror(argv[i + 1]); return 1; }
    const double raw = mode == 'c' ? (double)in.size() : (double)out.size();
    std::fprintf(stderr, "%c %zu -> %zu  %.3fs  %.2f MB/s\n", mode, in.size(), out.size(), s, raw / s / 1e6);
    return 0;
}
