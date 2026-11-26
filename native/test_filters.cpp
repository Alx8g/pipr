#include "pipr_filters.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using pipr_filters::detail::ARCH_ARM64;
using pipr_filters::detail::ARCH_X86;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_failures; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

struct Rng {
    uint64_t x;
    explicit Rng(uint64_t seed) : x(seed ? seed : 0x123456789abcdefULL) {}
    uint64_t next() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return x;
    }
    uint32_t u32() { return (uint32_t)next(); }
    size_t below(size_t n) { return n ? (size_t)(next() % n) : 0; }
};

static void put16(std::vector<uint8_t> &v, size_t off, uint16_t x) {
    if (off + 2 > v.size()) v.resize(off + 2);
    v[off] = (uint8_t)x;
    v[off + 1] = (uint8_t)(x >> 8);
}
static void put32(std::vector<uint8_t> &v, size_t off, uint32_t x) {
    if (off + 4 > v.size()) v.resize(off + 4);
    for (int i = 0; i < 4; ++i) v[off + i] = (uint8_t)(x >> (8 * i));
}
static void put64(std::vector<uint8_t> &v, size_t off, uint64_t x) {
    if (off + 8 > v.size()) v.resize(off + 8);
    for (int i = 0; i < 8; ++i) v[off + i] = (uint8_t)(x >> (8 * i));
}
static void putstr(std::vector<uint8_t> &v, size_t off, const char *s, size_t width) {
    if (off + width > v.size()) v.resize(off + width);
    for (size_t i = 0; i < width; ++i) {
        if (i) v[off + i] = 0;
        if (!s[i]) break;
        v[off + i] = (uint8_t)s[i];
    }
}

static bool roundtrip_apply(const std::vector<uint8_t> &input, const char *name, bool expect_active) {
    pipr_filters::ApplyResult r = pipr_filters::apply(input);
    std::vector<uint8_t> out;
    const bool ok = pipr_filters::invert(r.data, r.metadata, out);
    CHECK(ok, name);
    CHECK(out == input, name);
    if (expect_active) CHECK(r.active(), name);
    return ok && out == input && (!expect_active || r.active());
}

static std::vector<uint8_t> make_wav() {
    const unsigned frames = 1200;
    const unsigned channels = 2;
    const unsigned bits = 16;
    const unsigned align = channels * bits / 8;
    const uint32_t data_len = frames * align;
    std::vector<uint8_t> v(12 + 8 + 16 + 8 + data_len, 0);
    std::memcpy(v.data(), "RIFF", 4);
    put32(v, 4, (uint32_t)v.size() - 8);
    std::memcpy(v.data() + 8, "WAVE", 4);
    std::memcpy(v.data() + 12, "fmt ", 4);
    put32(v, 16, 16);
    put16(v, 20, 1);
    put16(v, 22, channels);
    put32(v, 24, 44100);
    put32(v, 28, 44100 * align);
    put16(v, 32, align);
    put16(v, 34, bits);
    std::memcpy(v.data() + 36, "data", 4);
    put32(v, 40, data_len);
    size_t p = 44;
    for (unsigned f = 0; f < frames; ++f) {
        const double t = (double)f / 44100.0;
        const int16_t l = (int16_t)(18000.0 * std::sin(2.0 * 3.141592653589793 * 440.0 * t) +
                                    3000.0 * std::sin(2.0 * 3.141592653589793 * 1730.0 * t));
        const int16_t r = (int16_t)(l * 0.82 + 500.0 * std::sin(2.0 * 3.141592653589793 * 91.0 * t));
        put16(v, p, (uint16_t)l);
        put16(v, p + 2, (uint16_t)r);
        p += 4;
    }
    return v;
}

static std::vector<uint8_t> make_bmp() {
    const unsigned width = 117;
    const unsigned height = 89;
    const unsigned stride = ((width * 3 + 3) / 4) * 4;
    const uint32_t pixels_len = stride * height;
    const uint32_t pixoff = 54;
    std::vector<uint8_t> v(pixoff + pixels_len, 0);
    v[0] = 'B';
    v[1] = 'M';
    put32(v, 2, (uint32_t)v.size());
    put32(v, 10, pixoff);
    put32(v, 14, 40);
    put32(v, 18, width);
    put32(v, 22, height);
    put16(v, 26, 1);
    put16(v, 28, 24);
    put32(v, 30, 0);
    put32(v, 34, pixels_len);
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            size_t p = pixoff + y * stride + x * 3;
            v[p] = (uint8_t)((x * 2 + y / 3) & 255);
            v[p + 1] = (uint8_t)((x + y * 2) & 255);
            v[p + 2] = (uint8_t)((255 - x + y) & 255);
        }
    }
    return v;
}

static std::vector<uint8_t> make_ppm() {
    const unsigned width = 61, height = 43;
    std::vector<uint8_t> v;
    const char *h = "P6\n61 43\n255\n";
    v.insert(v.end(), h, h + std::strlen(h));
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            v.push_back((uint8_t)(x * 3 + y));
            v.push_back((uint8_t)(x + y * 5));
            v.push_back((uint8_t)(x * 2 + y * 2));
        }
    }
    return v;
}

static std::vector<uint8_t> make_tga() {
    const unsigned width = 47, height = 31;
    std::vector<uint8_t> v(18 + width * height * 3, 0);
    v[2] = 2;
    put16(v, 12, width);
    put16(v, 14, height);
    v[16] = 24;
    size_t p = 18;
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            v[p++] = (uint8_t)(x + y);
            v[p++] = (uint8_t)(x * 2 + y);
            v[p++] = (uint8_t)(x + y * 3);
        }
    }
    return v;
}

static std::vector<uint8_t> make_elf64(uint16_t machine) {
    constexpr size_t textoff = 0x100;
    constexpr size_t textlen = 0x300;
    constexpr size_t shstroff = 0x400;
    constexpr size_t shoff = 0x430;
    std::vector<uint8_t> v(0x600, 0);
    v[0] = 0x7f;
    v[1] = 'E';
    v[2] = 'L';
    v[3] = 'F';
    v[4] = 2;
    v[5] = 1;
    v[6] = 1;
    put16(v, 16, 2);
    put16(v, 18, machine);
    put32(v, 20, 1);
    put64(v, 24, 0x401000);
    put64(v, 32, 0x40);
    put64(v, 40, shoff);
    put16(v, 52, 64);
    put16(v, 54, 56);
    put16(v, 56, 1);
    put16(v, 58, 64);
    put16(v, 60, 3);
    put16(v, 62, 2);

    put32(v, 0x40, 1);
    put32(v, 0x44, 5);
    put64(v, 0x48, textoff);
    put64(v, 0x50, 0x401000);
    put64(v, 0x58, 0x401000);
    put64(v, 0x60, textlen);
    put64(v, 0x68, textlen);
    put64(v, 0x70, 0x1000);

    const char *names = "\0.text\0.shstrtab\0";
    std::memcpy(v.data() + shstroff, names, 17);

    size_t s = shoff + 64;
    put32(v, s + 0, 1);
    put32(v, s + 4, 1);
    put64(v, s + 8, 6);
    put64(v, s + 16, 0x401000);
    put64(v, s + 24, textoff);
    put64(v, s + 32, textlen);
    put64(v, s + 48, 16);
    s = shoff + 128;
    put32(v, s + 0, 7);
    put32(v, s + 4, 3);
    put64(v, s + 24, shstroff);
    put64(v, s + 32, 17);
    put64(v, s + 48, 1);

    Rng rng(123);
    if (machine == 62) {
        for (size_t i = textoff; i + 5 < textoff + textlen; i += 5) {
            v[i] = (i & 8) ? 0xe9 : 0xe8;
            const uint32_t rel = (uint32_t)((int32_t)(rng.u32() % 4096) - 2048);
            put32(v, i + 1, rel);
        }
    } else {
        for (size_t i = textoff; i + 4 <= textoff + textlen; i += 4) {
            uint32_t inst;
            if ((i & 16) == 0) inst = 0x94000000u | ((rng.u32() % 1024) & 0x03ffffffu);
            else inst = 0x90000000u | (rng.u32() & 0x00ffffe0u);
            put32(v, i, inst);
        }
    }
    return v;
}

static std::vector<uint8_t> make_macho_arm64() {
    std::vector<uint8_t> v(0x800, 0);
    v[0] = 0xcf;
    v[1] = 0xfa;
    v[2] = 0xed;
    v[3] = 0xfe;
    put32(v, 4, 0x0100000cu);
    put32(v, 8, 2);
    put32(v, 12, 2);
    put32(v, 16, 1);
    put32(v, 20, 232);
    size_t c = 32;
    put32(v, c + 0, 0x19);
    put32(v, c + 4, 232);
    putstr(v, c + 8, "__TEXT", 16);
    put64(v, c + 24, 0x100000000ULL);
    put64(v, c + 32, 0x1000);
    put64(v, c + 40, 0);
    put64(v, c + 48, v.size());
    put32(v, c + 56, 5);
    put32(v, c + 60, 5);
    put32(v, c + 64, 2);
    size_t s = c + 72;
    putstr(v, s + 0, "__text", 16);
    putstr(v, s + 16, "__TEXT", 16);
    put64(v, s + 32, 0x100000100ULL);
    put64(v, s + 40, 0x300);
    put32(v, s + 48, 0x100);
    put32(v, s + 52, 4);
    s += 80;
    putstr(v, s + 0, "__stubs", 16);
    putstr(v, s + 16, "__TEXT", 16);
    put64(v, s + 32, 0x100000400ULL);
    put64(v, s + 40, 0x40);
    put32(v, s + 48, 0x400);
    put32(v, s + 52, 4);
    Rng rng(456);
    for (size_t i = 0x100; i + 4 <= 0x440; i += 4) {
        const uint32_t inst = ((i & 12) == 0 ? 0x14000000u : 0x94000000u) | (rng.u32() & 0x03ffffffu);
        put32(v, i, inst);
    }
    return v;
}

static std::vector<uint8_t> make_pe_x64() {
    std::vector<uint8_t> v(0x600, 0);
    v[0] = 'M';
    v[1] = 'Z';
    put32(v, 0x3c, 0x80);
    std::memcpy(v.data() + 0x80, "PE\0\0", 4);
    put16(v, 0x84, 0x8664);
    put16(v, 0x86, 1);
    put16(v, 0x94, 0xf0);
    put16(v, 0x98, 0x20b);
    put32(v, 0x98 + 16, 0x1000);
    size_t s = 0x98 + 0xf0;
    putstr(v, s, ".text", 8);
    put32(v, s + 8, 0x300);
    put32(v, s + 12, 0x1000);
    put32(v, s + 16, 0x300);
    put32(v, s + 20, 0x200);
    put32(v, s + 36, 0x60000020u);
    Rng rng(789);
    for (size_t i = 0x200; i + 5 < 0x500; i += 5) {
        v[i] = (i & 8) ? 0xe9 : 0xe8;
        put32(v, i + 1, (uint32_t)((int32_t)(rng.u32() % 8192) - 4096));
    }
    return v;
}

static std::vector<uint8_t> make_base64_doc() {
    std::vector<uint8_t> payload(901);
    Rng rng(987);
    for (uint8_t &x : payload) x = (uint8_t)rng.next();
    std::vector<uint8_t> a = pipr_filters::detail::b64_encode(payload.data(), payload.size(), 0, 0);
    std::vector<uint8_t> b = pipr_filters::detail::b64_encode(payload.data(), payload.size() / 2, 76, 2);
    std::vector<uint8_t> doc;
    const std::string pre = "{\"plain\":\"abc\",\"blob\":\"";
    doc.insert(doc.end(), pre.begin(), pre.end());
    doc.insert(doc.end(), a.begin(), a.end());
    const std::string mid = "\",\"mime\":\n";
    doc.insert(doc.end(), mid.begin(), mid.end());
    doc.insert(doc.end(), b.begin(), b.end());
    const std::string post = "\n}\n";
    doc.insert(doc.end(), post.begin(), post.end());
    return doc;
}

static void test_primitive_filters() {
    Rng rng(42);
    for (int t = 0; t < 12000; ++t) {
        const size_t n = 5 + rng.below(240);
        std::vector<uint8_t> a(n), b;
        for (size_t i = 0; i < n; ++i) {
            a[i] = (i % 7 == 0) ? (uint8_t)((rng.next() & 1) ? 0xe8 : 0xe9) : (uint8_t)rng.next();
        }
        b = a;
        const uint32_t base = rng.u32();
        pipr_filters::detail::x86_bcjl(b.data(), b.size(), base, false);
        pipr_filters::detail::x86_bcjl(b.data(), b.size(), base, true);
        CHECK(b == a, "x86 BCJ random roundtrip");
    }
    for (int t = 0; t < 12000; ++t) {
        const size_t n = 4 * (1 + rng.below(80));
        std::vector<uint8_t> a(n), b;
        for (size_t i = 0; i + 4 <= n; i += 4) {
            uint32_t inst;
            switch ((i / 4) % 4) {
            case 0: inst = 0x94000000u | (rng.u32() & 0x03ffffffu); break;
            case 1: inst = 0x14000000u | (rng.u32() & 0x03ffffffu); break;
            case 2: inst = 0x90000000u | (rng.u32() & 0x00ffffe0u); break;
            default: inst = rng.u32(); break;
            }
            a[i] = (uint8_t)inst;
            a[i + 1] = (uint8_t)(inst >> 8);
            a[i + 2] = (uint8_t)(inst >> 16);
            a[i + 3] = (uint8_t)(inst >> 24);
        }
        b = a;
        const uint64_t base = rng.next() & ~3ULL;
        pipr_filters::detail::arm64_branch_filter(b.data(), b.size(), base, false, true);
        pipr_filters::detail::arm64_branch_filter(b.data(), b.size(), base, true, true);
        CHECK(b == a, "ARM64 branch random roundtrip");
    }
}

static void test_media_primitives() {
    Rng rng(777);
    for (unsigned bits : {16u, 24u}) {
        for (unsigned channels : {1u, 2u}) {
            for (unsigned order = 0; order <= 2; ++order) {
                const unsigned bytes = bits / 8;
                const size_t len = channels * bytes * 997;
                std::vector<uint8_t> a(len), f, inv;
                for (uint8_t &x : a) x = (uint8_t)rng.next();
                const unsigned mode = 3u | (order << 4);
                CHECK(pipr_filters::detail::wav_forward_core(a.data(), a.size(), channels, bits, mode, f), "wav forward core");
                CHECK(pipr_filters::detail::wav_inverse_core(f.data(), f.size(), channels, bits, mode, inv), "wav inverse core");
                CHECK(inv == a, "wav core roundtrip");
            }
        }
    }
    for (unsigned mode = 0; mode <= 2; ++mode) {
        const size_t width = 37, height = 29;
        const size_t stride = ((width * 3 + 3) / 4) * 4;
        const size_t len = stride * height;
        std::vector<uint8_t> a(len), f, inv;
        for (uint8_t &x : a) x = (uint8_t)rng.next();
        CHECK(pipr_filters::detail::rgb_forward_core(a.data(), a.size(), width, height, stride, mode, f), "rgb forward core");
        CHECK(pipr_filters::detail::rgb_inverse_core(f.data(), f.size(), width, height, stride, mode, inv), "rgb inverse core");
        CHECK(inv == a, "rgb core roundtrip");
    }
}

static void test_format_fixtures() {
    CHECK(roundtrip_apply(make_base64_doc(), "base64 document", true), "base64 document fixture");
    CHECK(roundtrip_apply(make_wav(), "wav fixture", true), "wav fixture");
    CHECK(roundtrip_apply(make_bmp(), "bmp fixture", true), "bmp fixture");
    CHECK(roundtrip_apply(make_ppm(), "ppm fixture", true), "ppm fixture");
    CHECK(roundtrip_apply(make_tga(), "tga fixture", true), "tga fixture");
    CHECK(roundtrip_apply(make_elf64(62), "ELF x86-64 fixture", true), "ELF x86-64 fixture");
    CHECK(roundtrip_apply(make_elf64(183), "ELF AArch64 fixture", true), "ELF AArch64 fixture");
    CHECK(roundtrip_apply(make_macho_arm64(), "Mach-O ARM64 fixture", true), "Mach-O ARM64 fixture");
    CHECK(roundtrip_apply(make_pe_x64(), "PE x86-64 fixture", true), "PE x86-64 fixture");

    pipr_filters::ApplyResult elf = pipr_filters::apply(make_elf64(62));
    pipr_filters::ApplyResult macho = pipr_filters::apply(make_macho_arm64());
    pipr_filters::ApplyResult pe = pipr_filters::apply(make_pe_x64());
    CHECK(elf.stats.x86_branch_conversions >= 4, "ELF x86 conversions present");
    CHECK(macho.stats.arm_branch_conversions >= 4, "Mach-O ARM conversions present");
    CHECK(pe.stats.x86_branch_conversions >= 4, "PE x86 conversions present");
}

static void test_base64_matrix() {
    Rng rng(991);
    for (int width_sel = 0; width_sel < 3; ++width_sel) {
        const unsigned width = width_sel == 0 ? 0 : (width_sel == 1 ? 64 : 76);
        for (unsigned nl = 0; nl < 3; ++nl) {
            if ((width == 0 && nl != 0) || (width != 0 && nl == 0)) continue;
            for (unsigned len = 180; len < 900; len += 17) {
                std::vector<uint8_t> payload(len);
                for (unsigned i = 0; i < len; ++i) payload[i] = (uint8_t)(rng.next() + i);
                std::vector<uint8_t> doc = pipr_filters::detail::b64_encode(payload.data(), payload.size(), width, nl);
                pipr_filters::ApplyResult r = pipr_filters::apply(doc);
                std::vector<uint8_t> out;
                const bool ok = pipr_filters::invert(r.data, r.metadata, out);
                CHECK(ok && out == doc, "base64 matrix roundtrip");
                if (len * 4 / 3 + 4 >= 256) CHECK(r.active(), "base64 matrix activation");
            }
        }
    }
}

static void test_fuzz() {
    Rng rng(0xfeedfaceULL);
    for (int t = 0; t < 2400; ++t) {
        const size_t n = rng.below(4096);
        std::vector<uint8_t> v(n);
        for (uint8_t &x : v) x = (uint8_t)rng.next();
        pipr_filters::ApplyResult r = pipr_filters::apply(v);
        std::vector<uint8_t> out;
        const bool ok = pipr_filters::invert(r.data, r.metadata, out);
        CHECK(ok && out == v, "random-input apply/invert fuzz");
    }

    std::vector<std::vector<uint8_t>> seeds;
    seeds.push_back(make_base64_doc());
    seeds.push_back(make_wav());
    seeds.push_back(make_bmp());
    seeds.push_back(make_ppm());
    seeds.push_back(make_tga());
    seeds.push_back(make_elf64(62));
    seeds.push_back(make_elf64(183));
    seeds.push_back(make_macho_arm64());
    seeds.push_back(make_pe_x64());
    for (const std::vector<uint8_t> &seed : seeds) {
        for (int t = 0; t < 220; ++t) {
            std::vector<uint8_t> v = seed;
            if (!v.empty() && (rng.next() & 3) == 0) v.resize(rng.below(v.size() + 1));
            const unsigned mutations = 1 + (unsigned)rng.below(5);
            for (unsigned k = 0; k < mutations && !v.empty(); ++k) v[rng.below(v.size())] ^= (uint8_t)rng.next();
            pipr_filters::ApplyResult r = pipr_filters::apply(v);
            std::vector<uint8_t> out;
            const bool ok = pipr_filters::invert(r.data, r.metadata, out);
            CHECK(ok && out == v, "malformed/truncated apply/invert fuzz");
        }
    }

    const std::vector<uint8_t> seed = make_base64_doc();
    pipr_filters::ApplyResult valid = pipr_filters::apply(seed);
    CHECK(valid.active(), "metadata fuzz seed active");
    for (int t = 0; t < 1600; ++t) {
        std::vector<uint8_t> data = valid.data;
        std::vector<uint8_t> meta = valid.metadata;
        if (!data.empty() && (rng.next() & 1)) data[rng.below(data.size())] ^= (uint8_t)rng.next();
        if (!meta.empty()) meta[rng.below(meta.size())] ^= (uint8_t)rng.next();
        if ((rng.next() & 7) == 0 && !meta.empty()) meta.resize(rng.below(meta.size() + 1));
        if ((rng.next() & 7) == 0 && !data.empty()) data.resize(rng.below(data.size() + 1));
        std::vector<uint8_t> out;
        (void)pipr_filters::invert(data.data(), data.size(), meta.data(), meta.size(), out);
    }
}

static void test_speed_probe() {
    std::vector<uint8_t> wav;
    const unsigned frames = 100000;
    const uint32_t data_len = frames * 4;
    wav.assign(44 + data_len, 0);
    std::memcpy(wav.data(), "RIFF", 4);
    put32(wav, 4, (uint32_t)wav.size() - 8);
    std::memcpy(wav.data() + 8, "WAVE", 4);
    std::memcpy(wav.data() + 12, "fmt ", 4);
    put32(wav, 16, 16);
    put16(wav, 20, 1);
    put16(wav, 22, 2);
    put32(wav, 24, 44100);
    put32(wav, 28, 44100 * 4);
    put16(wav, 32, 4);
    put16(wav, 34, 16);
    std::memcpy(wav.data() + 36, "data", 4);
    put32(wav, 40, data_len);
    int16_t l = 1000, r = -700;
    for (unsigned f = 0; f < frames; ++f) {
        l = (int16_t)(l * 0.92 + 300 * std::sin(f * 0.037));
        r = (int16_t)(l * 0.87 + 40);
        put16(wav, 44 + f * 4, (uint16_t)l);
        put16(wav, 46 + f * 4, (uint16_t)r);
    }
    const auto t0 = std::chrono::steady_clock::now();
    pipr_filters::ApplyResult fr = pipr_filters::apply(wav);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(fr.active(), "speed wav active");
    std::vector<uint8_t> out;
    CHECK(pipr_filters::invert(fr.data, fr.metadata, out) && out == wav, "speed wav roundtrip");
    std::printf("speed_probe wav bytes=%zu apply=%.3fs throughput=%.1f MB/s (includes self-verification scan)\n",
                wav.size(), dt, wav.size() / std::max(dt, 1e-9) / 1e6);
}

int main() {
    test_primitive_filters();
    test_media_primitives();
    test_format_fixtures();
    test_base64_matrix();
    test_fuzz();
    test_speed_probe();
    std::printf("test_filters: checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) std::printf("PASS\n");
    return g_failures ? 1 : 0;
}
