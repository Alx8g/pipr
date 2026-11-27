// wrt_test: standalone driver for pipr_wrt.hpp
//   wrt_test e <in> <out> [opts]     forward transform
//   wrt_test d <in> <out> [-T n]     inverse transform
//   wrt_test rt <files...> [opts]    round trip + timing, prints TSV
// opts: -d maxdict  -m mincount  -k K  -T threads  -s sampleMB  -c chunkMB
#include "pipr_wrt.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static bool readf(const char *path, std::vector<uint8_t> &v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    size_t n = size_t(f.tellg());
    f.seekg(0);
    v.resize(n);
    f.read(reinterpret_cast<char *>(v.data()), std::streamsize(n));
    return bool(f) || n == 0;
}
static bool writef(const char *path, const std::vector<uint8_t> &v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(v.data()), std::streamsize(v.size()));
    return bool(f);
}
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: wrt_test e|d|rt ...\n"); return 2; }
    std::string mode = argv[1];
    pipr_wrt::Options o;
    std::vector<const char *> files;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char *)"0"; };
        if (a == "-d") o.max_dict = uint32_t(std::atoi(nx()));
        else if (a == "-m") o.min_count = uint32_t(std::atoi(nx()));
        else if (a == "-k") o.force_k = std::atoi(nx());
        else if (a == "-T") o.threads = std::atoi(nx());
        else if (a == "-s") o.sample_bytes = size_t(std::atoi(nx())) << 20;
        else if (a == "-c") o.chunk_bytes = size_t(std::atoi(nx())) << 20;
        else if (a == "-e") o.esc_weight = std::atof(nx());
        else if (a == "-w") o.dict_weight = std::atof(nx());
        else if (a == "-K") o.kinds = uint32_t(std::strtoul(nx(), nullptr, 0));
        else if (a == "-nc") o.case_xform = false;
        else if (a == "-sj") o.space_join = true;
        else if (a == "-tr") o.transpose = true;
        else if (a == "-n1") o.max_n1 = std::atoi(nx());
        else if (a == "-o") o.order = std::atoi(nx());
        else if (a == "-og") o.order_groups = std::atoi(nx());
        else files.push_back(argv[i]);
    }
    std::vector<uint8_t> in, out, back;
    if (mode == "e" || mode == "d") {
        if (files.size() != 2 || !readf(files[0], in)) { std::fprintf(stderr, "bad args\n"); return 2; }
        double t0 = now();
        if (mode == "e") {
            pipr_wrt::Stats st;
            pipr_wrt::forward(in, out, o, &st);
            double t = now() - t0;
            std::fprintf(stderr, "fwd %zu -> %zu (%.2f%%) dict=%u dictB=%zu K=%u n1=%u n2=%u n3=%u bypass=%d %.1f MB/s\n",
                         in.size(), out.size(), 100.0 * out.size() / std::max<size_t>(1, in.size()), st.dict,
                         st.dict_bytes, st.K, st.n1, st.n2, st.n3, int(st.bypass), in.size() / t / 1e6);
        } else {
            if (!pipr_wrt::inverse(in, out, o.threads)) { std::fprintf(stderr, "inverse FAILED\n"); return 1; }
            double t = now() - t0;
            std::fprintf(stderr, "inv %zu -> %zu %.1f MB/s\n", in.size(), out.size(), out.size() / t / 1e6);
        }
        return writef(files[1], out) ? 0 : 1;
    }
    int bad = 0;
    for (const char *fn : files) {
        if (!readf(fn, in)) { std::fprintf(stderr, "cannot read %s\n", fn); ++bad; continue; }
        pipr_wrt::Stats st;
        double t0 = now();
        pipr_wrt::forward(in, out, o, &st);
        double t1 = now();
        bool ok = pipr_wrt::inverse(out, back, o.threads);
        double t2 = now();
        ok = ok && back == in;
        bad += !ok;
        std::printf("%s\t%zu\t%zu\t%.2f%%\tdict=%u\tK=%u/%u/%u/%u\tbypass=%d\tfwd=%.1fMB/s\tinv=%.1fMB/s\t%s\tsample=%.3f plan=%.3f enc=%.3f\n", fn,
                    in.size(), out.size(), 100.0 * out.size() / std::max<size_t>(1, in.size()), st.dict, st.K, st.n1,
                    st.n2, st.n3, int(st.bypass), in.size() / (t1 - t0) / 1e6, in.size() / (t2 - t1) / 1e6,
                    ok ? "PASS" : "FAIL", st.t_sample, st.t_plan, st.t_encode);
        std::fflush(stdout);
    }
    return bad ? 1 : 0;
}
