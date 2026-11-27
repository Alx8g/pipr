// test_hutter: round-trip checks for pipr_hutter.hpp and pipr_hutter_wrt.hpp
//   test_hutter [corpus files...]
#include "pipr_hutter.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>

static int fails = 0, checks = 0;
static void expect(bool ok, const std::string &what) {
    ++checks;
    if (!ok) { ++fails; std::printf("FAIL %s\n", what.c_str()); }
}

static std::vector<uint8_t> slurp(const char *f) {
    std::ifstream s(f, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(s)), std::istreambuf_iterator<char>());
}

static void rt_engine(const std::vector<uint8_t> &in, int lanes, int wrt, const std::string &name, int backend = 1,
                      int blocks = 1) {
    pipr_hutter::Options o;
    o.lanes = lanes;
    o.threads = 4;
    o.wrt = wrt;
    o.backend = backend;
    o.bwt_blocks = blocks;
    std::vector<uint8_t> c, d;
    pipr_hutter::compress(in.data(), in.size(), o, c);
    std::string err;
    const bool ok = pipr_hutter::decompress(c.data(), c.size(), 3, d, err);
    expect(ok && d == in, "engine " + name + " L=" + std::to_string(lanes) + " W=" + std::to_string(wrt) +
                              " B=" + std::to_string(backend) + " K=" + std::to_string(blocks) +
                              (ok ? "" : " err=" + err));
    // truncation must fail cleanly or produce a mismatch, never crash
    if (c.size() > 40) {
        std::vector<uint8_t> t(c.begin(), c.begin() + (ptrdiff_t)(c.size() / 2)), dd;
        (void)pipr_hutter::decompress(t.data(), t.size(), 2, dd, err);
    }
}

static void rt_wrt(const std::vector<uint8_t> &in, int spmode, const std::string &name) {
    pipr_hwrt::Dict d;
    (void)pipr_hwrt::build(in.data(), in.size(), d, nullptr, (size_t)1 << 20, 2, spmode);
    // re-load through the serialised form, as the decoder does
    auto ser = d.serialize();
    pipr_hwrt::Dict d2;
    const bool ds = d2.deserialize(ser.data(), ser.size());
    expect(ds, "wrt-deserialize " + name);
    if (!ds) return;
    // encode in arbitrary segments, decode each
    const size_t cuts[] = {in.size(), in.size() / 3 + 1, 7};
    for (size_t seg : cuts) {
        if (seg == 0) seg = 1;
        bool ok = true;
        for (size_t a = 0; a < in.size(); a += seg) {
            const size_t n = std::min(seg, in.size() - a);
            std::vector<uint8_t> t, back(n);
            pipr_hwrt::encode(d, in.data() + a, n, t);
            ok = ok && pipr_hwrt::decode(d2, t.data(), t.size(), back.data(), n) &&
                 std::equal(back.begin(), back.end(), in.begin() + (ptrdiff_t)a);
        }
        expect(ok, "wrt " + name + " sp=" + std::to_string(spmode) + " seg=" + std::to_string(seg));
    }
}

static std::vector<uint8_t> text_like(size_t n, uint32_t seed, bool nasty) {
    static const char *w[] = {"the", "of", "and", "The", "THE", "Of", "hello", "world", "Wikipedia", "aNd",
                              "x", "I", "a", "compression", "Compression", "COMPRESSION", "zz", "qwertyuiopasdfghjklzxcvbnmqwertyuiop"};
    std::mt19937 r(seed);
    std::vector<uint8_t> o;
    while (o.size() < n) {
        const int k = (int)(r() % 18);
        const std::string s = w[k];
        o.insert(o.end(), s.begin(), s.end());
        const int sep = (int)(r() % 10);
        if (sep < 6) o.push_back(' ');
        else if (sep == 6) { o.push_back(' '); o.push_back(' '); }
        else if (sep == 7) o.push_back('\n');
        else if (sep == 8) o.push_back(',');
        if (nasty && r() % 7 == 0) o.push_back((uint8_t)(r() & 0xff));  // arbitrary bytes, incl. code bytes
    }
    o.resize(n);
    return o;
}

int main(int argc, char **argv) {
    std::mt19937 r(12345);
    // tiny and degenerate inputs
    rt_engine({}, 8, 2, "empty");
    rt_engine({'A'}, 8, 2, "one");
    {
        std::vector<uint8_t> all(256 * 4);
        for (size_t i = 0; i < all.size(); ++i) all[i] = (uint8_t)i;
        rt_engine(all, 8, 2, "allbytes");
        rt_wrt(all, 1, "allbytes");
    }
    for (size_t n : {(size_t)1, (size_t)2, (size_t)100, (size_t)5000, (size_t)70000, (size_t)300000}) {
        std::vector<uint8_t> rnd(n);
        for (auto &b : rnd) b = (uint8_t)r();
        rt_engine(rnd, 4, 2, "random" + std::to_string(n));
        rt_wrt(rnd, 1, "random" + std::to_string(n));
        rt_wrt(rnd, 0, "random" + std::to_string(n));
    }
    rt_engine(std::vector<uint8_t>(3u << 20, 0), 8, 2, "zeros3m");
    rt_engine(std::vector<uint8_t>(200000, ' '), 2, 2, "spaces");
    for (int nasty = 0; nasty < 2; ++nasty) {
        for (size_t n : {(size_t)200, (size_t)70000, (size_t)600000, (size_t)3 << 20}) {
            auto t = text_like(n, (uint32_t)(n + nasty), nasty != 0);
            const std::string name = std::string(nasty ? "nasty" : "text") + std::to_string(n);
            rt_wrt(t, 1, name);
            rt_wrt(t, 0, name);
            for (int lanes : {1, 3, 8})
                for (int wrt : {0, 1, 2})
                    for (int be : {0, 1, 2}) rt_engine(t, lanes, wrt, name, be, 1);
            for (int blocks : {2, 3, 8}) rt_engine(t, 8, 1, name, 1, blocks);
            rt_engine(t, 8, 0, name, 1, 3);
        }
    }
    for (int i = 1; i < argc; ++i) {
        auto in = slurp(argv[i]);
        const char *b = std::strrchr(argv[i], '/');
        const std::string name = b ? b + 1 : argv[i];
        rt_wrt(in, 1, name);
        rt_engine(in, 8, 1, name, 1, 1);
        rt_engine(in, 8, 1, name, 1, 2);
        rt_engine(in, 8, 1, name, 0, 1);
    }
    std::printf("test_hutter: %d/%d checks passed\n", checks - fails, checks);
    return fails ? 1 : 0;
}
