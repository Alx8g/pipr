// Standalone bit-exactness verification for native/nctr_codec.hpp.
// Golden vectors are the frozen oracle artifacts under nctr_oracle/cmp_artifacts.
#include "nctr_codec.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<uint8_t> read_file(const fs::path &p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    size_t n = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> out(n);
    if (n) f.read((char *)out.data(), (std::streamsize)n);
    return out;
}

static std::vector<uint8_t> hex_bytes(const char *s) {
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::vector<uint8_t> out;
    int hi = -1;
    for (; *s; ++s) {
        int v = hv(*s);
        if (v < 0) continue;
        if (hi < 0) hi = v;
        else {
            out.push_back((uint8_t)((hi << 4) | v));
            hi = -1;
        }
    }
    return out;
}

static bool bytes_equal(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
    return a.size() == b.size() && (a.empty() || std::equal(a.begin(), a.end(), b.begin()));
}

struct Counts {
    int pass = 0;
    int fail = 0;
};

static void expect_roundtrip(const std::vector<uint8_t> &data, const std::string &name, Counts &c) {
    try {
        nctr::ParseResult p = nctr::parse_deflate(data);
        std::vector<uint8_t> enc = nctr::encode_deflate(p);
        if (!bytes_equal(enc, data)) {
            std::cerr << "FAIL roundtrip " << name << " enc_size=" << enc.size()
                      << " orig_size=" << data.size() << "\n";
            ++c.fail;
            return;
        }
        (void)nctr::reconstruct_output(p);
        ++c.pass;
    } catch (const std::exception &e) {
        std::cerr << "FAIL parse " << name << ": " << e.what() << "\n";
        ++c.fail;
    }
}

static Counts run_golden(const fs::path &dir) {
    Counts c;
    std::vector<fs::path> files;
    for (const auto &ent : fs::directory_iterator(dir)) {
        if (ent.path().extension() == ".orig") files.push_back(ent.path());
    }
    std::sort(files.begin(), files.end());
    for (const fs::path &p : files) {
        fs::path rp = p;
        rp.replace_extension(".reenc");
        std::vector<uint8_t> orig = read_file(p);
        std::vector<uint8_t> reenc = read_file(rp);
        try {
            nctr::ParseResult parsed = nctr::parse_deflate(orig);
            std::vector<uint8_t> enc = nctr::encode_deflate(parsed);
            if (!bytes_equal(enc, orig) || !bytes_equal(enc, reenc)) {
                std::cerr << "FAIL golden cmp " << p.filename().string() << "\n";
                ++c.fail;
            } else {
                ++c.pass;
            }
        } catch (const std::exception &e) {
            std::cerr << "FAIL golden parse " << p.filename().string() << ": " << e.what() << "\n";
            ++c.fail;
        }
    }
    return c;
}

static nctr::Token match_token(uint16_t len, uint16_t dist, uint16_t lsym, uint8_t lextra,
                               uint8_t dsym, uint16_t dextra) {
    nctr::Token t;
    t.kind = nctr::TokenKind::Match;
    t.length = len;
    t.distance = dist;
    t.len_sym = lsym;
    t.len_extra = lextra;
    t.dist_sym = dsym;
    t.dist_extra = dextra;
    return t;
}

static Counts run_positive_edges() {
    Counts c;
    const std::vector<std::pair<std::string, std::vector<uint8_t>>> cases = {
        {"hdist32-unused-30-31", hex_bytes("eddf010100100000a06dfd3fd5120000000001")},
        {"hlit288-unused-286-287", hex_bytes("fd80810800000080d8f6979ae443")},
        {"op16-crosses-litdist-boundary", hex_bytes("05c40701000000c22066ffd01e74")},
        {"length284-extra31-alias258", hex_bytes("73747276717573f7f0f41af90000")},
        {"stored-nonzero-alignment-padding", hex_bytes("690700f8ff70616474657374")},
    };
    for (const auto &[name, data] : cases) expect_roundtrip(data, name, c);

    // Stored block followed by a fixed block whose match reaches exactly 32,768
    // bytes back across the block boundary.  Generated algorithmically rather
    // than embedded as a large constant.
    nctr::ParseResult pr;
    nctr::Block stored;
    stored.bfinal = 0;
    stored.btype = 0;
    stored.stored_pad_bits = {0, 0, 0, 0, 0};
    stored.stored_len = 32768;
    stored.stored_nlen = (uint16_t)(32768 ^ 0xffff);
    stored.stored_data.reserve(32768);
    for (int i = 0; i < 32768; ++i) stored.stored_data.push_back((uint8_t)((i * 37 + 11) & 255));
    pr.blocks.push_back(std::move(stored));
    nctr::Block fixed;
    fixed.bfinal = 1;
    fixed.btype = 1;
    fixed.tokens.push_back(match_token(258, 32768, 285, 0, 29, 8191));
    nctr::Token eob;
    eob.kind = nctr::TokenKind::EndOfBlock;
    fixed.tokens.push_back(eob);
    pr.blocks.push_back(std::move(fixed));
    try {
        std::vector<uint8_t> data = nctr::encode_deflate(pr);
        expect_roundtrip(data, "cross-block-max-distance-32768", c);
    } catch (const std::exception &e) {
        std::cerr << "FAIL generate cross-block-max-distance-32768: " << e.what() << "\n";
        ++c.fail;
    }
    return c;
}

static Counts run_negative_edges() {
    Counts c;
    const std::vector<std::pair<std::string, std::vector<uint8_t>>> cases = {
        {"reserved-btype3", hex_bytes("07")},
        {"stored-bad-nlen", hex_bytes("0100000000")},
        {"repeat16-before-any-length", hex_bytes("05001200")},
        {"missing-eob-codelength", hex_bytes("05c08100000000009036feab00")},
        {"distance-too-far", hex_bytes("73044200")},
        {"decoded-litlen-symbol286", hex_bytes("1b03")},
        {"decoded-distance-symbol30", hex_bytes("033e")},
        {"incomplete-litlen-tree-maxlen2", hex_bytes("0580810800000080d8f6973a")},
        {"incomplete-distance-tree-maxlen2", hex_bytes("05c181000000008020b6fca57a")},
    };
    for (const auto &[name, data] : cases) {
        try {
            (void)nctr::parse_deflate(data);
            std::cerr << "FAIL negative accepted " << name << "\n";
            ++c.fail;
        } catch (const nctr::Error &e) {
            if (e.kind() == nctr::ErrorKind::Invalid) ++c.pass;
            else {
                std::cerr << "FAIL negative wrong-error " << name << ": " << e.what() << "\n";
                ++c.fail;
            }
        } catch (const std::exception &e) {
            std::cerr << "FAIL negative std-exception " << name << ": " << e.what() << "\n";
            ++c.fail;
        }
    }

    // Direct Huffman algebra negatives not conveniently representable as short streams.
    try {
        (void)nctr::HuffmanTable(std::vector<uint8_t>{1, 1, 1}, "test overcomplete");
        std::cerr << "FAIL overcomplete Huffman accepted\n";
        ++c.fail;
    } catch (const nctr::Error &e) {
        if (e.kind() == nctr::ErrorKind::Invalid) ++c.pass;
        else ++c.fail;
    }
    try {
        (void)nctr::expand_dynamic_ops({nctr::DynamicOp{18, 127}}, 20);
        std::cerr << "FAIL dynamic repeat overrun accepted\n";
        ++c.fail;
    } catch (const nctr::Error &) {
        ++c.pass;
    }
    return c;
}

static Counts run_truncation_prefixes() {
    Counts c;
    const std::vector<uint8_t> full = hex_bytes(
        "4b4c4a4e494d4b57284a2d484d2c494d5100f272800c8592a2d2bce4c492ccfc3c8582a2fc"
        "a454aec45195a32a47558eaa1c5539aa92662a01");
    for (size_t n = 1; n < full.size(); ++n) {
        try {
            (void)nctr::parse_deflate(full.data(), n);
            std::cerr << "FAIL truncation prefix accepted len=" << n << "\n";
            ++c.fail;
        } catch (const nctr::Error &e) {
            if (e.kind() == nctr::ErrorKind::Truncated) ++c.pass;
            else {
                std::cerr << "FAIL truncation wrong-error len=" << n << ": " << e.what() << "\n";
                ++c.fail;
            }
        } catch (const std::exception &e) {
            std::cerr << "FAIL truncation std-exception len=" << n << ": " << e.what() << "\n";
            ++c.fail;
        }
    }
    return c;
}

int main(int argc, char **argv) {
    fs::path golden = argc > 1 ? fs::path(argv[1]) : fs::path("/tmp/pipr2/nctr_oracle/cmp_artifacts");
    if (!fs::is_directory(golden)) {
        std::cerr << "golden artifact directory not found: " << golden << "\n";
        return 2;
    }

    Counts golden_c = run_golden(golden);
    Counts positive_c = run_positive_edges();
    Counts negative_c = run_negative_edges();
    Counts trunc_c = run_truncation_prefixes();

    std::cout << "golden_bitexact: " << golden_c.pass << " pass, " << golden_c.fail << " fail\n";
    std::cout << "positive_edges: " << positive_c.pass << " pass, " << positive_c.fail << " fail\n";
    std::cout << "negative_rejected: " << negative_c.pass << " pass, " << negative_c.fail << " fail\n";
    std::cout << "truncation_prefixes: " << trunc_c.pass << " pass, " << trunc_c.fail << " fail\n";
    int total_fail = golden_c.fail + positive_c.fail + negative_c.fail + trunc_c.fail;
    int total_pass = golden_c.pass + positive_c.pass + negative_c.pass + trunc_c.pass;
    std::cout << "TOTAL: " << total_pass << " pass, " << total_fail << " fail\n";
    return total_fail ? 1 : 0;
}
