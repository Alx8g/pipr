// Experiment driver for pipr_tcm: exp_tcm <c|rt> <file> [cost_dump.f32]
#include "pipr_tcm.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>

static std::vector<uint8_t> read_file(const char *p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: exp_tcm <c|rt> <file> [cost.f32]\n");
        return 2;
    }
    const std::string mode = argv[1];
    std::vector<uint8_t> in = read_file(argv[2]);
    pipr_tcm::Params prm;
    if (const char *e = std::getenv("TCM_MAX"); e && std::atoi(e) != 0) {
        int layers = 2, hidden = 128, horizon = 64;
        if (const char *v = std::getenv("TCM_LL")) layers = std::atoi(v);
        if (const char *v = std::getenv("TCM_LH")) hidden = std::atoi(v);
        if (const char *v = std::getenv("TCM_LT")) horizon = std::atoi(v);
        prm = pipr_tcm::max_profile(in.size(), layers, hidden, horizon);
    }
    if (const char *e = std::getenv("TCM_LR1")) prm.lr1 = std::atoi(e);
    if (const char *e = std::getenv("TCM_HB")) std::sscanf(e, "%d,%d,%d", &prm.cm_log2, &prm.cmw_log2, &prm.cmx_log2);
    if (const char *e = std::getenv("TCM_LR2")) prm.lr2 = std::atoi(e);
    if (const char *e = std::getenv("TCM_FEAT")) prm.feat = (uint32_t)std::strtoul(e, nullptr, 0);
    if (const char *e = std::getenv("TCM_LH")) prm.lstm_hidden = std::atoi(e);
    if (const char *e = std::getenv("TCM_LL")) prm.lstm_layers = std::atoi(e);
    if (const char *e = std::getenv("TCM_LT")) prm.lstm_horizon = std::atoi(e);
    if (const char *e = std::getenv("TCM_LLR")) prm.lstm_lr = (float)std::atof(e);
    if (const char *e = std::getenv("TCM_LDEC")) prm.lstm_decay = (float)std::atof(e);
    if (const char *e = std::getenv("TCM_LVER")) prm.lstm_ver = std::atoi(e);
    if (const char *e = std::getenv("TCM_FIN")) prm.final_mode = std::atoi(e);
    if (const char *e = std::getenv("TCM_CML")) std::sscanf(e, "%d,%d,%d,%d", &prm.sm_lim, &prm.run_lim, &prm.bh_lim, &prm.ishift);
    if (const char *e = std::getenv("TCM_NK")) prm.nlms_k = std::atoi(e);
    if (const char *e = std::getenv("TCM_ESKIP")) prm.err_skip = std::atoi(e);
    if (const char *e = std::getenv("TCM_ND")) prm.nlms_d = std::atoi(e);
    if (const char *e = std::getenv("TCM_SSEF")) prm.sse_fast = std::atoi(e);
    if (const char *e = std::getenv("TCM_CALP")) prm.cal_prior = (uint32_t)std::atoi(e);
    if (const char *e = std::getenv("TCM_SPARSE")) std::sscanf(e, "%d,%d,%f", &prm.sparse_obits, &prm.sparse_wbits, &prm.sparse_lr);
    if (const char *e = std::getenv("TCM_M3")) {
        std::sscanf(e, "%d,%d,%d,%d,%d,%d", &prm.m3_lr1hi, &prm.m3_lr1lo, &prm.m3_lr2hi, &prm.m3_lr2lo, &prm.m3_lr3hi, &prm.m3_lr3lo);
    }
    std::vector<float> costs;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> c = pipr_tcm::compress(in.data(), (uint32_t)in.size(), prm, argc > 3 ? &costs : nullptr);
    auto t1 = std::chrono::steady_clock::now();
    double es = std::chrono::duration<double>(t1 - t0).count();
    bool ok = true;
    double ds = 0;
    if (mode == "rt") {
        std::vector<uint8_t> d(in.size());
        auto t2 = std::chrono::steady_clock::now();
        pipr_tcm::decompress(c.data(), c.size(), d.data(), (uint32_t)d.size(), prm);
        ds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
        ok = d == in;
    }
    if (argc > 3) {
        FILE *f = std::fopen(argv[3], "wb");
        if (f) {
            std::fwrite(costs.data(), 4, costs.size(), f);
            std::fclose(f);
        }
    }
    std::printf("%s\tfeat=%x\t%zu\t%zu\t%.2f\t%.2f\t%s\n", argv[2], prm.feat, in.size(), c.size(), es, ds, mode == "rt" ? (ok ? "PASS" : "FAIL") : "-");
    return ok ? 0 : 1;
}
