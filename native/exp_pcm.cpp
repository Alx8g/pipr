// exp_pcm.cpp -- standalone driver for pipr_pcm.hpp
//   exp_pcm c <in> <out> [lanes] [hbits] [wide]
//   exp_pcm d <in> <out>
//   exp_pcm t <in> [lanes] [hbits] [wide] [wrt]   round trip in memory, prints sizes and times
// wide: 1 = 12-input context set (default), 0 = lean 8-input set.
// wrt: 1 = pipr_wrt word transform in front of pcm (its forward/inverse time is in enc/dec).
#include "pipr_pcm.hpp"
#include "pipr_wrt.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>

static std::vector<uint8_t> readf(const char *p) {
    FILE *f = std::fopen(p, "rb");
    if (!f) { std::perror(p); std::exit(2); }
    std::vector<uint8_t> v;
    std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    v.resize((size_t)n);
    if (n && std::fread(v.data(), 1, (size_t)n, f) != (size_t)n) { std::perror("read"); std::exit(2); }
    std::fclose(f);
    return v;
}
static void writef(const char *p, const std::vector<uint8_t> &v) {
    FILE *f = std::fopen(p, "wb");
    if (!f) { std::perror(p); std::exit(2); }
    if (!v.empty()) std::fwrite(v.data(), 1, v.size(), f);
    std::fclose(f);
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double cpu() { return (double)std::clock() / CLOCKS_PER_SEC; }

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: exp_pcm c|d|t ...\n"); return 1; }
    std::string m = argv[1];
    if (m == "c" && argc >= 4) {
        auto in = readf(argv[2]);
        int lanes = argc > 4 ? std::atoi(argv[4]) : 8;
        int hb = argc > 5 ? std::atoi(argv[5]) : 0;
        bool wide = argc > 6 ? std::atoi(argv[6]) != 0 : true;
        auto out = pipr_pcm::compress(in.data(), in.size(), lanes, wide, hb);
        writef(argv[3], out);
        std::fprintf(stderr, "%zu -> %zu\n", in.size(), out.size());
    } else if (m == "d" && argc >= 4) {
        auto in = readf(argv[2]);
        auto out = pipr_pcm::decompress(in.data(), in.size());
        writef(argv[3], out);
    } else if (m == "t") {
        auto in = readf(argv[2]);
        int lanes = argc > 3 ? std::atoi(argv[3]) : 8;
        int hb = argc > 4 ? std::atoi(argv[4]) : 0;
        bool wide = argc > 5 ? std::atoi(argv[5]) != 0 : true;
        bool wrt = argc > 6 ? std::atoi(argv[6]) != 0 : false;
        double t0 = now(), c0 = cpu();
        std::vector<uint8_t> x;
        const std::vector<uint8_t> *src = &in;
        if (wrt) {
            pipr_wrt::Options o = pipr_wrt::backend_options(true);
            o.threads = lanes;
            pipr_wrt::forward(in, x, o);
            src = &x;
        }
        double tw = now();
        // WRT code bytes join the pcm word context (mask stored in the pcm header).
        uint8_t mask[32] = {0};
        const uint8_t *mp = nullptr;
        if (wrt && x.size() > 21 && x[4] == 1 && std::getenv("PCM_NOMASK") == nullptr) {
            size_t K = x[13], at = 21 + ((x[20] & 2) ? 1 : 0);
            for (size_t i = 0; i < K && at + i < x.size(); ++i) mask[x[at + i] >> 3] |= (uint8_t)(1u << (x[at + i] & 7));
            mp = mask;
        }
        auto c = pipr_pcm::compress(src->data(), src->size(), lanes, wide, hb, 0, mp);
        double t1 = now(), c1 = cpu();
        auto d = pipr_pcm::decompress(c.data(), c.size());
        double td = now();
        std::vector<uint8_t> back;
        if (wrt) { if (!pipr_wrt::inverse(d, back, lanes)) back.clear(); } else back.swap(d);
        double t2 = now(), c2 = cpu();
        bool ok = back == in;
        std::printf("%s\traw=%zu\tmid=%zu\tcomp=%zu\tbpc=%.4f\tenc=%.3fs(wrt %.3f, cpu %.1f)\tdec=%.3fs(wrt %.3f, cpu %.1f)\tlanes=%d\twide=%d\twrt=%d\t%s\n",
                    argv[2], in.size(), src->size(), c.size(), in.empty() ? 0.0 : c.size() * 8.0 / in.size(), t1 - t0, tw - t0,
                    c1 - c0, t2 - t1, t2 - td, c2 - c1, lanes, (int)wide, (int)wrt, ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        return ok ? 0 : 3;
    } else { std::fprintf(stderr, "bad args\n"); return 1; }
    return 0;
}
