// wrt_fuzz: randomized round-trip + malformed-input test for pipr_wrt.hpp
//   wrt_fuzz <iterations> [seed] [textfile...]
#include "pipr_wrt.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static std::vector<uint8_t> readf(const char *path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char **argv) {
    int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
    std::vector<std::vector<uint8_t>> texts;
    for (int i = 3; i < argc; ++i) texts.push_back(readf(argv[i]));
    std::mt19937_64 rng(seed);
    const char *words[] = {"the", "The", "THE", "of", "and", "Wiki", "iPhone", "McDonald", "HTMLParser", "a", "A", "I",
                           "quot", "&amp;", "&quot;", "[[", "]]", "{{", "}}", "==", "''", "1999", "2006", "x", "zz"};
    int fails = 0;
    for (int it = 0; it < iters; ++it) {
        std::vector<uint8_t> in;
        int kind = int(rng() % 6);
        size_t n = 4096 + rng() % (kind == 5 ? 3000000 : 200000);
        if (kind == 0) { for (size_t i = 0; i < n; ++i) in.push_back(uint8_t(rng())); }
        else if (kind == 1 || kind == 2) {
            while (in.size() < n) {
                const char *w = words[rng() % (sizeof words / sizeof *words)];
                in.insert(in.end(), w, w + std::strlen(w));
                uint32_t r = uint32_t(rng() % 100);
                if (r < 60) in.push_back(' ');
                else if (r < 70) in.push_back('\n');
                else if (r < 80 && kind == 2) in.push_back(uint8_t(rng()));  // any byte incl. code bytes
                else if (r < 85) in.push_back(uint8_t(0x80 + rng() % 128));
            }
        } else if (kind == 3) {
            if (rng() % 2) in.assign(n, uint8_t(rng()));
            else {
                const char *pats[] = {"Ab", "A", "ab ", "Ab Ab ", "=", "aaaa", "QQ"};
                const char *pt = pats[rng() % 7];
                while (in.size() < n) in.insert(in.end(), pt, pt + std::strlen(pt));
            }
        } else {
            if (texts.empty()) { it--; continue; }
            const auto &t = texts[rng() % texts.size()];
            if (t.size() < 8192) { it--; continue; }
            size_t a = rng() % (t.size() - 4096), len = std::min(n, t.size() - a);
            in.assign(t.begin() + a, t.begin() + a + len);
            // sprinkle rare bytes so escapes are exercised
            for (int k = 0; k < int(rng() % 20); ++k) in[rng() % in.size()] = uint8_t(rng() % 32);
        }
        pipr_wrt::Options o;
        o.case_xform = rng() % 4 != 0;
        o.space_join = rng() % 2;
        o.transpose = rng() % 2;
        o.kinds = (rng() % 2) ? 0x1e : 0x2;
        o.order = int(rng() % 3);
        o.order_groups = int(rng() % 8);
        o.esc_weight = (rng() % 2) ? 1.0 : 100.0;
        o.min_count = 2 + uint32_t(rng() % 4);
        o.chunk_bytes = 1024 + rng() % 300000;
        o.threads = 1 + int(rng() % 4);
        o.bypass_ratio = (rng() % 3) ? 0.97 : 2.0;  // sometimes force the transform even if it expands
        std::vector<uint8_t> out, back;
        pipr_wrt::Stats st;
        pipr_wrt::forward(in, out, o, &st);
        bool ok = pipr_wrt::inverse(out, back, 1 + int(rng() % 3)) && back == in;
        if (!ok) {
            ++fails;
            std::printf("FAIL it=%d kind=%d n=%zu sj=%d cx=%d kinds=%x order=%d og=%d chunk=%zu dict=%u\n", it, kind,
                        in.size(), int(o.space_join), int(o.case_xform), o.kinds, o.order, o.order_groups,
                        o.chunk_bytes, st.dict);
            std::fflush(stdout);
        }
        // malformed input must not crash: truncate and flip bytes
        for (int k = 0; k < 4 && !out.empty(); ++k) {
            std::vector<uint8_t> bad = out;
            if (k == 0) bad.resize(rng() % bad.size());
            else for (int j = 0; j < 1 + k; ++j) bad[rng() % bad.size()] ^= uint8_t(1 + rng() % 255);
            std::vector<uint8_t> junk;
            (void)pipr_wrt::inverse(bad, junk, 1);
        }
        if (it % 50 == 0) { std::printf("it=%d ok so far (fails=%d) last n=%zu out=%zu dict=%u bypass=%d\n", it, fails, in.size(), out.size(), st.dict, int(st.bypass)); std::fflush(stdout); }
    }
    std::printf("DONE iters=%d fails=%d\n", iters, fails);
    return fails ? 1 : 0;
}
