// Standalone NCTR DEFLATE exactness harness.
// Usage:
//   nctr_fuzz file1.deflate [file2.deflate ...]
//   nctr_fuzz --zip <archive-like binary>
// Every input file is parsed, re-encoded, and compared byte-for-byte.

#include "nctr_deflate.hpp"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static bool read_file(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff n = f.tellg();
    if (n < 0) return false;
    f.seekg(0);
    out.resize((size_t)n);
    if (n) f.read((char *)out.data(), n);
    return !f.bad();
}

static uint16_t le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int test_one(const std::string &path) {
    std::vector<uint8_t> in, re;
    if (!read_file(path, in)) {
        std::fprintf(stderr, "FAIL read %s\n", path.c_str());
        return 1;
    }
    nctrdef::ParsedDeflate p;
    if (!nctrdef::parse_deflate(in.data(), in.size(), p)) {
        std::fprintf(stderr, "FAIL parse %s\n", path.c_str());
        return 1;
    }
    if (!nctrdef::reencode_deflate(p, re)) {
        std::fprintf(stderr, "FAIL reencode %s\n", path.c_str());
        return 1;
    }
    if (re != in) {
        size_t first = 0;
        while (first < std::min(re.size(), in.size()) && re[first] == in[first]) ++first;
        std::fprintf(stderr, "FAIL memcmp %s in=%zu re=%zu firstdiff=%zu\n",
                     path.c_str(), in.size(), re.size(), first);
        return 1;
    }
    std::printf("PASS %s bytes=%zu blocks=%zu usize=%llu\n", path.c_str(), in.size(),
                p.blocks.size(), (unsigned long long)p.uncompressed_size);
    return 0;
}

static int test_zip(const std::string &path) {
    std::vector<uint8_t> d;
    if (!read_file(path, d)) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        return 1;
    }
    size_t start = 0;
    while (start + 4 <= d.size() && le32(d.data() + start) != 0x04034b50u) ++start;
    if (start + 4 > d.size()) {
        std::fprintf(stderr, "no zip local header found\n");
        return 1;
    }
    size_t pos = start;
    unsigned entries = 0, deflated = 0, exact = 0, stored = 0, unsupported = 0;
    uint64_t compressed = 0, uncompressed = 0;
    while (pos + 30 <= d.size() && le32(d.data() + pos) == 0x04034b50u) {
        const uint32_t flags = le16(d.data() + pos + 6);
        const uint32_t method = le16(d.data() + pos + 8);
        const uint32_t cs = le32(d.data() + pos + 18);
        const uint32_t us = le32(d.data() + pos + 22);
        const uint32_t nl = le16(d.data() + pos + 26);
        const uint32_t xl = le16(d.data() + pos + 28);
        const size_t hl = 30 + nl + xl;
        if ((flags & 8) || hl > d.size() - pos || cs > d.size() - pos - hl) break;
        ++entries;
        if (method == 0) {
            ++stored;
        } else if (method == 8) {
            ++deflated;
            compressed += cs;
            uncompressed += us;
            nctrdef::ParsedDeflate p;
            std::vector<uint8_t> re;
            const bool ok = nctrdef::parse_deflate(d.data() + pos + hl, cs, p) &&
                            nctrdef::reencode_deflate(p, re) &&
                            re.size() == cs &&
                            std::memcmp(re.data(), d.data() + pos + hl, cs) == 0 &&
                            p.uncompressed_size == us;
            if (ok) {
                ++exact;
            } else {
                std::fprintf(stderr, "entry %u not exact at pos=%zu cs=%u us=%u\n", entries - 1, pos, cs, us);
            }
        } else {
            ++unsupported;
        }
        pos += hl + cs;
    }
    std::printf("ZIP entries=%u deflated=%u exact=%u stored=%u unsupported=%u compressed=%llu uncompressed=%llu\n",
                entries, deflated, exact, stored, unsupported,
                (unsigned long long)compressed, (unsigned long long)uncompressed);
    return exact == deflated ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s [--zip archive] file...\n", argv[0]);
        return 1;
    }
    if (argc == 3 && std::string(argv[1]) == "--zip") return test_zip(argv[2]);
    int bad = 0;
    for (int i = 1; i < argc; ++i) bad += test_one(argv[i]);
    std::printf("nctr_fuzz: %d/%d exact\n", argc - 1 - bad, argc - 1);
    return bad ? 1 : 0;
}
