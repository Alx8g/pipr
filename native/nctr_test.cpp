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


static void append_le16(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back((uint8_t)v);
    out.push_back((uint8_t)(v >> 8));
}

static void append_le32(std::vector<uint8_t> &out, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) out.push_back((uint8_t)(v >> (8 * i)));
}

static void append_le64(std::vector<uint8_t> &out, uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) out.push_back((uint8_t)(v >> (8 * i)));
}

static void append_be32(std::vector<uint8_t> &out, uint32_t v) {
    for (int i = 3; i >= 0; --i) out.push_back((uint8_t)(v >> (8 * i)));
}

static uint32_t crc32_bytes(const std::vector<uint8_t> &v) {
    return nctr::Crc32::compute(v.data(), v.size());
}

static std::vector<uint8_t> pattern_bytes(size_t n, unsigned seed) {
    std::vector<uint8_t> out;
    out.reserve(n);
    uint32_t x = 0x9e3779b9u ^ seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        uint8_t b = (uint8_t)((x >> 24) ^ (i * 37) ^ (i >> 3));
        if ((i % 11) == 0) b = (uint8_t)("etaoinshrdlu"[i % 12]);
        out.push_back(b);
    }
    return out;
}

static std::vector<uint8_t> fixed_literal_deflate(const std::vector<uint8_t> &payload, bool nonzero_padding = false) {
    nctr::ParseResult pr;
    nctr::Block b;
    b.bfinal = 1;
    b.btype = 1;
    b.tokens.reserve(payload.size() + 1);
    for (uint8_t x : payload) {
        nctr::Token t;
        t.kind = nctr::TokenKind::Literal;
        t.literal = x;
        b.tokens.push_back(t);
    }
    nctr::Token eob;
    eob.kind = nctr::TokenKind::EndOfBlock;
    b.tokens.push_back(eob);
    pr.blocks.push_back(std::move(b));
    std::vector<uint8_t> out = nctr::encode_deflate(pr);
    if (nonzero_padding) {
        nctr::ParseResult parsed = nctr::parse_deflate(out);
        for (size_t i = 0; i < parsed.trailing_bits.size(); ++i) {
            size_t bit = parsed.final_end_bit + i;
            out[bit >> 3] |= (uint8_t)(1u << (bit & 7));
        }
    }
    return out;
}

static std::vector<uint8_t> gzip_wrap(const std::vector<uint8_t> &payload,
                                      const std::vector<uint8_t> &deflate,
                                      bool fname = false, bool comment = false,
                                      bool extra = false, bool hcrc = false) {
    std::vector<uint8_t> out;
    uint8_t flg = (uint8_t)((extra ? 4 : 0) | (fname ? 8 : 0) | (comment ? 16 : 0) | (hcrc ? 2 : 0));
    out.insert(out.end(), {0x1f, 0x8b, 8, flg, 0x78, 0x56, 0x34, 0x12, 2, 3});
    if (extra) {
        append_le16(out, 7);
        out.insert(out.end(), {'X', 'T', 0, 3, 'a', 'b', 'c'});
    }
    if (fname) out.insert(out.end(), {'n', 'a', 'm', 'e', '.', 'b', 'i', 'n', 0});
    if (comment) out.insert(out.end(), {'c', 'o', 'm', 'm', 'e', 'n', 't', 0});
    if (hcrc) append_le16(out, (uint16_t)(crc32_bytes(out) & 0xffffu));
    out.insert(out.end(), deflate.begin(), deflate.end());
    append_le32(out, crc32_bytes(payload));
    append_le32(out, (uint32_t)payload.size());
    return out;
}

static std::vector<uint8_t> zlib_wrap(const std::vector<uint8_t> &payload,
                                      const std::vector<uint8_t> &deflate) {
    std::vector<uint8_t> out = {0x78, 0x9c};
    out.insert(out.end(), deflate.begin(), deflate.end());
    append_be32(out, nctr::adler32(payload.data(), payload.size()));
    return out;
}

static void png_chunk(std::vector<uint8_t> &out, const char type[4], const std::vector<uint8_t> &payload) {
    append_be32(out, (uint32_t)payload.size());
    size_t crc_start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    append_be32(out, nctr::Crc32::compute(out.data() + crc_start, 4 + payload.size()));
}

static std::vector<uint8_t> make_png(unsigned width, unsigned height, unsigned channels,
                                     const std::vector<size_t> &idat_splits,
                                     bool insert_text_inside_idats = false) {
    std::vector<uint8_t> raw;
    size_t row_bytes = 1 + width * channels;
    raw.reserve(row_bytes * height);
    for (unsigned y = 0; y < height; ++y) {
        raw.push_back(0);
        for (unsigned x = 0; x < width * channels; ++x) {
            raw.push_back((uint8_t)((x * 17 + y * 29 + (x / channels) * 3) & 255));
        }
    }
    std::vector<uint8_t> z = zlib_wrap(raw, fixed_literal_deflate(raw, true));
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    std::vector<uint8_t> ihdr;
    append_be32(ihdr, width);
    append_be32(ihdr, height);
    uint8_t color = channels == 1 ? 0 : channels == 3 ? 2 : 6;
    ihdr.insert(ihdr.end(), {8, color, 0, 0, 0});
    png_chunk(out, "IHDR", ihdr);
    size_t pos = 0;
    size_t split_index = 0;
    bool first_piece = true;
    while (pos < z.size()) {
        size_t n = idat_splits.empty() ? z.size() : idat_splits[split_index++ % idat_splits.size()];
        if (n == 0) n = 1;
        n = std::min(n, z.size() - pos);
        std::vector<uint8_t> piece(z.begin() + (ptrdiff_t)pos, z.begin() + (ptrdiff_t)(pos + n));
        png_chunk(out, "IDAT", piece);
        pos += n;
        if (insert_text_inside_idats && first_piece && pos < z.size()) {
            png_chunk(out, "tEXt", {'k', 0, 'v'});
        }
        first_piece = false;
    }
    png_chunk(out, "IEND", {});
    return out;
}

static std::vector<uint8_t> make_zip_bit3(bool zip64, bool corrupt_descriptor = false, bool include_central = true) {
    struct Ent { std::string name; std::vector<uint8_t> payload; std::vector<uint8_t> comp; uint32_t crc; size_t off; };
    std::vector<Ent> ents;
    for (int i = 0; i < 2; ++i) {
        Ent e;
        e.name = i ? "second.bin" : "first.txt";
        e.payload = pattern_bytes(900 + 300 * i, 100 + i);
        e.comp = fixed_literal_deflate(e.payload, i == 0);
        e.crc = crc32_bytes(e.payload);
        ents.push_back(std::move(e));
    }
    std::vector<uint8_t> out;
    for (Ent &e : ents) {
        e.off = out.size();
        append_le32(out, 0x04034b50u);
        append_le16(out, zip64 ? 45 : 20);
        append_le16(out, 8);
        append_le16(out, 8);
        append_le16(out, 0x1234);
        append_le16(out, 0x5678);
        append_le32(out, 0);
        append_le32(out, 0);
        append_le32(out, 0);
        append_le16(out, (uint16_t)e.name.size());
        append_le16(out, 0);
        out.insert(out.end(), e.name.begin(), e.name.end());
        out.insert(out.end(), e.comp.begin(), e.comp.end());
        append_le32(out, 0x08074b50u);
        append_le32(out, corrupt_descriptor ? e.crc + 1 : e.crc);
        if (zip64) {
            append_le64(out, e.comp.size());
            append_le64(out, e.payload.size());
        } else {
            append_le32(out, (uint32_t)e.comp.size());
            append_le32(out, (uint32_t)e.payload.size());
        }
    }
    if (include_central) {
        size_t cdstart = out.size();
        for (const Ent &e : ents) {
            std::vector<uint8_t> xtra;
            uint32_t cs = (uint32_t)e.comp.size();
            uint32_t us = (uint32_t)e.payload.size();
            if (zip64) {
                append_le16(xtra, 1);
                append_le16(xtra, 16);
                append_le64(xtra, e.payload.size());
                append_le64(xtra, e.comp.size());
                cs = us = 0xffffffffu;
            }
            append_le32(out, 0x02014b50u);
            append_le16(out, zip64 ? 45 : 20);
            append_le16(out, zip64 ? 45 : 20);
            append_le16(out, 8);
            append_le16(out, 8);
            append_le16(out, 0x1234);
            append_le16(out, 0x5678);
            append_le32(out, e.crc);
            append_le32(out, cs);
            append_le32(out, us);
            append_le16(out, (uint16_t)e.name.size());
            append_le16(out, (uint16_t)xtra.size());
            append_le16(out, 0);
            append_le16(out, 0);
            append_le16(out, 0);
            append_le32(out, 0);
            append_le32(out, (uint32_t)e.off);
            out.insert(out.end(), e.name.begin(), e.name.end());
            out.insert(out.end(), xtra.begin(), xtra.end());
        }
        size_t cdlen = out.size() - cdstart;
        append_le32(out, 0x06054b50u);
        append_le16(out, 0);
        append_le16(out, 0);
        append_le16(out, (uint16_t)ents.size());
        append_le16(out, (uint16_t)ents.size());
        append_le32(out, (uint32_t)cdlen);
        append_le32(out, (uint32_t)cdstart);
        append_le16(out, 0);
    }
    return out;
}

static void expect_container_roundtrip(const std::vector<uint8_t> &data, const std::string &name,
                                       size_t expected_members, nctr::ContainerKind kind,
                                       Counts &c, size_t min_fragments = 1, uint32_t expected_row = 0) {
    try {
        nctr::ZipScanResult scan = nctr::scan_universal_deflate_members(data.data(), data.size());
        if (scan.members.size() != expected_members) {
            std::cerr << "FAIL container count " << name << " got=" << scan.members.size()
                      << " want=" << expected_members << " rejected=" << scan.rejected_method8 << "\n";
            ++c.fail;
            return;
        }
        if (expected_members == 0) {
            ++c.pass;
            return;
        }
        bool kind_ok = true;
        bool frag_ok = true;
        bool row_ok = true;
        for (const nctr::ZipMember &m : scan.members) {
            if (m.container != kind) kind_ok = false;
            if (m.fragments.size() < min_fragments) frag_ok = false;
            if (expected_row && m.png_row_bytes != expected_row) row_ok = false;
        }
        if (!kind_ok || !frag_ok || !row_ok) {
            std::cerr << "FAIL container metadata " << name << "\n";
            ++c.fail;
            return;
        }
        std::vector<uint8_t> residual = nctr::excise_deflate_residual(data.data(), data.size(), scan.members);
        std::vector<uint8_t> rebuilt = nctr::reconstruct_outer_bytes(residual.data(), residual.size(), data.size(), scan.members);
        std::vector<uint8_t> logical = nctr::serialize_nctr_logical(scan.members);
        std::vector<nctr::ZipMember> decoded = nctr::deserialize_nctr_logical(logical.data(), logical.size());
        std::vector<uint8_t> rebuilt2 = nctr::reconstruct_outer_bytes(residual.data(), residual.size(), data.size(), decoded);
        if (!bytes_equal(rebuilt, data) || !bytes_equal(rebuilt2, data)) {
            std::cerr << "FAIL container reconstruction " << name << "\n";
            ++c.fail;
            return;
        }
        ++c.pass;
    } catch (const std::exception &e) {
        std::cerr << "FAIL container exception " << name << ": " << e.what() << "\n";
        ++c.fail;
    }
}

static Counts run_gzip_container_tests() {
    Counts c;
    std::vector<uint8_t> a = pattern_bytes(1800, 1);
    std::vector<uint8_t> b = pattern_bytes(1300, 2);
    std::vector<uint8_t> d = pattern_bytes(900, 3);
    std::vector<uint8_t> da = fixed_literal_deflate(a, true);
    std::vector<uint8_t> db = fixed_literal_deflate(b, false);
    std::vector<uint8_t> dd = fixed_literal_deflate(d, true);
    std::vector<uint8_t> g1 = gzip_wrap(a, da, true, true, true, true);
    expect_container_roundtrip(g1, "gzip-full-header-flags", 1, nctr::ContainerKind::Gzip, c);

    std::vector<uint8_t> g2 = gzip_wrap(b, db, true, false, true, false);
    std::vector<uint8_t> g3 = gzip_wrap(d, dd, false, true, false, true);
    std::vector<uint8_t> multi = g1;
    multi.insert(multi.end(), g2.begin(), g2.end());
    multi.insert(multi.end(), g3.begin(), g3.end());
    expect_container_roundtrip(multi, "gzip-three-member-concatenated", 3, nctr::ContainerKind::Gzip, c);

    std::vector<uint8_t> corrupt_crc = g1;
    corrupt_crc[corrupt_crc.size() - 8] ^= 1;
    expect_container_roundtrip(corrupt_crc, "gzip-crc-fallback", 0, nctr::ContainerKind::Gzip, c);
    std::vector<uint8_t> corrupt_isize = g1;
    corrupt_isize[corrupt_isize.size() - 1] ^= 1;
    expect_container_roundtrip(corrupt_isize, "gzip-isize-fallback", 0, nctr::ContainerKind::Gzip, c);
    std::vector<uint8_t> corrupt_hcrc = g1;
    corrupt_hcrc[15] ^= 1;
    expect_container_roundtrip(corrupt_hcrc, "gzip-header-crc-fallback", 0, nctr::ContainerKind::Gzip, c);
    std::vector<uint8_t> truncated = g1;
    truncated.resize(truncated.size() - 3);
    expect_container_roundtrip(truncated, "gzip-truncated-fallback", 0, nctr::ContainerKind::Gzip, c);

    std::vector<uint8_t> badsecond = g1;
    badsecond.insert(badsecond.end(), g2.begin(), g2.end());
    badsecond[g1.size() + g2.size() - 8] ^= 1;
    expect_container_roundtrip(badsecond, "gzip-atomic-valid-first-corrupt-second", 1, nctr::ContainerKind::Gzip, c);

    nctr::ParseResult invalid_pr;
    nctr::Block ib;
    ib.bfinal = 1;
    ib.btype = 1;
    ib.tokens.push_back(match_token(3, 1, 257, 0, 0, 0));
    nctr::Token ieob;
    ieob.kind = nctr::TokenKind::EndOfBlock;
    ib.tokens.push_back(ieob);
    invalid_pr.blocks.push_back(ib);
    std::vector<uint8_t> invalid_cross = gzip_wrap(a, nctr::encode_deflate(invalid_pr));
    std::vector<uint8_t> cross = g1;
    cross.insert(cross.end(), invalid_cross.begin(), invalid_cross.end());
    expect_container_roundtrip(cross, "gzip-window-reset-rejects-cross-member-match", 1, nctr::ContainerKind::Gzip, c);
    return c;
}

static Counts run_zlib_container_tests() {
    Counts c;
    std::vector<uint8_t> payload = pattern_bytes(2400, 9);
    std::vector<uint8_t> z = zlib_wrap(payload, fixed_literal_deflate(payload, true));
    expect_container_roundtrip(z, "zlib-strict-valid", 1, nctr::ContainerKind::Zlib, c);
    std::vector<uint8_t> bad_adler = z;
    bad_adler[bad_adler.size() - 1] ^= 1;
    expect_container_roundtrip(bad_adler, "zlib-adler-fallback", 0, nctr::ContainerKind::Zlib, c);
    std::vector<uint8_t> trailing = z;
    trailing.push_back(0);
    expect_container_roundtrip(trailing, "zlib-trailing-byte-fallback", 0, nctr::ContainerKind::Zlib, c);
    std::vector<uint8_t> fdict = z;
    for (unsigned flg = 0; flg < 256; ++flg) {
        if ((flg & 0x20u) && ((unsigned)fdict[0] * 256u + flg) % 31u == 0) {
            fdict[1] = (uint8_t)flg;
            break;
        }
    }
    expect_container_roundtrip(fdict, "zlib-fdict-fallback", 0, nctr::ContainerKind::Zlib, c);
    std::vector<uint8_t> random_fake = {0x78, 0x9c};
    for (int i = 0; i < 5000; ++i) {
        random_fake.push_back((uint8_t)(i * 37 + 11));
        if ((i % 13) == 0) random_fake.insert(random_fake.end(), {0x78, 0x9c});
    }
    expect_container_roundtrip(random_fake, "zlib-random-fake-78-9c-no-false-positive", 0, nctr::ContainerKind::Zlib, c);
    return c;
}

static Counts run_png_container_tests() {
    Counts c;
    std::vector<uint8_t> rgb = make_png(17, 9, 3, {1, 2, 5, 7, 11});
    expect_container_roundtrip(rgb, "png-rgb-multi-idat", 1, nctr::ContainerKind::Png, c, 2, 52);
    std::vector<uint8_t> rgba = make_png(13, 8, 4, {3, 4, 5});
    expect_container_roundtrip(rgba, "png-rgba-multi-idat", 1, nctr::ContainerKind::Png, c, 2, 53);
    std::vector<uint8_t> gray = make_png(19, 7, 1, {2, 3});
    expect_container_roundtrip(gray, "png-gray-multi-idat", 1, nctr::ContainerKind::Png, c, 2, 20);

    std::vector<uint8_t> corrupt = rgb;
    for (size_t i = 8; i + 12 < corrupt.size();) {
        uint32_t len = ((uint32_t)corrupt[i] << 24) | ((uint32_t)corrupt[i + 1] << 16) |
                       ((uint32_t)corrupt[i + 2] << 8) | corrupt[i + 3];
        if (std::memcmp(corrupt.data() + i + 4, "IDAT", 4) == 0) {
            corrupt[i + 8 + len] ^= 1;
            break;
        }
        i += 12 + len;
    }
    expect_container_roundtrip(corrupt, "png-corrupt-chunk-crc-fallback", 0, nctr::ContainerKind::Png, c);
    std::vector<uint8_t> split_order = make_png(11, 6, 3, {2, 5, 7}, true);
    expect_container_roundtrip(split_order, "png-nonconsecutive-idat-fallback", 0, nctr::ContainerKind::Png, c);
    std::vector<uint8_t> truncated = rgb;
    truncated.resize(truncated.size() - 5);
    expect_container_roundtrip(truncated, "png-truncated-fallback", 0, nctr::ContainerKind::Png, c);
    return c;
}

static Counts run_zip_descriptor_tests() {
    Counts c;
    expect_container_roundtrip(make_zip_bit3(false), "zip-bit3-data-descriptor", 2, nctr::ContainerKind::Zip, c);
    expect_container_roundtrip(make_zip_bit3(true), "zip64-bit3-data-descriptor", 2, nctr::ContainerKind::Zip, c);
    expect_container_roundtrip(make_zip_bit3(false, true), "zip-bit3-corrupt-descriptor-fallback", 0, nctr::ContainerKind::Zip, c);
    expect_container_roundtrip(make_zip_bit3(false, false, false), "zip-bit3-without-central-fallback", 0, nctr::ContainerKind::Zip, c);
    std::vector<uint8_t> atomic_zip = make_zip_bit3(false);
    for (size_t i = 0; i + 4 < atomic_zip.size(); ++i) {
        if (std::memcmp(atomic_zip.data() + i, "PK\x07\x08", 4) == 0) {
            atomic_zip[i + 4] ^= 1;
            break;
        }
    }
    expect_container_roundtrip(atomic_zip, "zip-bit3-atomic-valid-second-after-corrupt-first", 1, nctr::ContainerKind::Zip, c);
    return c;
}


static Counts run_v2_parse_invariants() {
    Counts c;
    auto expect_true = [&](bool ok, const std::string &name) {
        if (ok) ++c.pass;
        else {
            std::cerr << "FAIL v2 invariant " << name << "\n";
            ++c.fail;
        }
    };

    std::vector<uint8_t> alias = hex_bytes("73747276717573f7f0f41af90000");
    try {
        nctr::ParseResult p = nctr::parse_deflate(alias);
        bool saw_alias = false;
        for (const nctr::Block &b : p.blocks) {
            for (const nctr::Token &t : b.tokens) {
                if (t.kind == nctr::TokenKind::Match && t.length == 258 && t.len_sym == 284 &&
                    t.len_extra == 31 && t.distance == 1 && t.dist_sym == 0) saw_alias = true;
            }
        }
        expect_true(saw_alias, "length284-extra31 is preserved as exact 258 alias");
        expect_true(bytes_equal(nctr::encode_deflate(p), alias), "length284 alias re-encodes bit-exactly");
    } catch (const std::exception &) {
        expect_true(false, "length284 alias parses");
    }

    std::vector<uint8_t> hdist32 = hex_bytes("eddf010100100000a06dfd3fd5120000000001");
    try {
        nctr::ParseResult p = nctr::parse_deflate(hdist32);
        bool ok = p.blocks.size() == 1 && p.blocks[0].btype == 2 &&
                  p.blocks[0].dynamic_header.hlit == 286 && p.blocks[0].dynamic_header.hdist == 32;
        if (ok) {
            const auto &h = p.blocks[0].dynamic_header;
            std::vector<uint8_t> x = nctr::expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
            int nonzero = 0;
            for (uint8_t v : x) nonzero += v != 0;
            ok = x.size() == 318 && nonzero == 34 && h.ops.size() == 38;
        }
        expect_true(ok, "hlit288/hdist32 sparse dynamic geometry is exact");
        expect_true(bytes_equal(nctr::encode_deflate(p), hdist32), "hlit288/hdist32 re-encodes bit-exactly");
    } catch (const std::exception &) {
        expect_true(false, "hlit288/hdist32 parses");
    }

    std::vector<uint8_t> cross = hex_bytes("05c40701000000c22066ffd01e74");
    try {
        nctr::ParseResult p = nctr::parse_deflate(cross);
        bool ok = p.blocks.size() == 1 && p.blocks[0].btype == 2 &&
                  p.blocks[0].dynamic_header.hlit == 257 && p.blocks[0].dynamic_header.hdist == 5;
        if (ok) {
            const auto &h = p.blocks[0].dynamic_header;
            std::vector<uint8_t> x = nctr::expand_dynamic_ops(h.ops, (size_t)h.hlit + h.hdist);
            int nonzero = 0;
            for (uint8_t v : x) nonzero += v != 0;
            ok = x.size() == 262 && nonzero == 9 && h.ops.size() == 9 &&
                 h.ops[0].sym == 1 && h.ops[1].sym == 2 && h.ops[2].sym == 3 &&
                 h.ops[3].sym == 18 && h.ops[5].sym == 3 && h.ops[6].sym == 16;
        }
        expect_true(ok, "op16 crossing litlen/distance boundary stays exact");
        expect_true(bytes_equal(nctr::encode_deflate(p), cross), "op16-boundary stream re-encodes bit-exactly");
    } catch (const std::exception &) {
        expect_true(false, "op16-boundary stream parses");
    }
    return c;
}


static Counts run_predictive_deflate_tests() {
    Counts c;
    auto expect_true = [&](bool ok, const std::string &name) {
        if (ok) ++c.pass;
        else {
            std::cerr << "FAIL predictive " << name << "\n";
            ++c.fail;
        }
    };
    std::vector<uint8_t> input;
    for (int i = 0; i < 900; ++i) {
        input.insert(input.end(), {'h','e','l','l','o',' ','w','o','r','l','d',' '});
        input.push_back((uint8_t)(i % 251));
    }
    std::vector<uint8_t> ref = nctr::zdeflate::deflate_exact(input.data(), input.size(), 6, 8);
    bool parsed_ok = false;
    try {
        nctr::ParseResult parsed = nctr::parse_deflate(ref);
        parsed_ok = bytes_equal(nctr::encode_deflate(parsed), ref);
    } catch (const std::exception &) {
        parsed_ok = false;
    }
    expect_true(parsed_ok, "canonical encoder output parses and reencodes exactly");
    expect_true(bytes_equal(nctr::zdeflate::deflate_exact(input.data(), input.size(), 6, 8), ref),
                "canonical encoder is deterministic");

    nctr::ParseResult pseudo = nctr::make_predictive_parse(nctr::parse_deflate(ref), input, 0);
    expect_true(nctr::is_predictive_deflate_parse(pseudo), "predictive marker is recognized");
    expect_true(bytes_equal(nctr::encode_deflate(pseudo), ref), "predictive marker reencodes canonical stream");
    expect_true(bytes_equal(nctr::predictive_output_bytes(pseudo), input), "predictive pseudo blocks expose uncompressed bytes");

    nctr::ParseResult bad = pseudo;
    bad.blocks[0].stored_pad_bits.assign(8, 0);
    bool threw = false;
    try {
        (void)nctr::encode_deflate(bad);
    } catch (const std::exception &) {
        threw = true;
    }
    expect_true(threw, "invalid predictive preset is rejected");

    nctr::ParseResult collision = pseudo;
    collision.blocks[0].stored_nlen = (uint16_t)~collision.blocks[0].stored_len;
    expect_true(!nctr::is_predictive_deflate_parse(collision), "valid stored-block complement is not predictive");
    return c;
}

struct ZipTestEnt {
    std::string name;
    std::vector<uint8_t> payload;
};

static std::vector<uint8_t> make_zip_test_archive(const std::vector<ZipTestEnt> &input) {
    struct Ent {
        std::string name;
        std::vector<uint8_t> payload;
        std::vector<uint8_t> comp;
        uint32_t crc = 0;
        size_t off = 0;
    };
    std::vector<Ent> ents;
    for (const ZipTestEnt &x : input) {
        Ent e;
        e.name = x.name;
        e.payload = x.payload;
        e.comp = nctr::zdeflate::deflate_exact(x.payload.data(), x.payload.size(), 6, 8);
        e.crc = crc32_bytes(x.payload);
        ents.push_back(std::move(e));
    }
    std::vector<uint8_t> out;
    for (Ent &e : ents) {
        e.off = out.size();
        append_le32(out, 0x04034b50u);
        append_le16(out, 20);
        append_le16(out, 0);
        append_le16(out, 8);
        append_le16(out, 0);
        append_le16(out, 0);
        append_le32(out, e.crc);
        append_le32(out, (uint32_t)e.comp.size());
        append_le32(out, (uint32_t)e.payload.size());
        append_le16(out, (uint16_t)e.name.size());
        append_le16(out, 0);
        out.insert(out.end(), e.name.begin(), e.name.end());
        out.insert(out.end(), e.comp.begin(), e.comp.end());
    }
    size_t cdstart = out.size();
    for (const Ent &e : ents) {
        append_le32(out, 0x02014b50u);
        append_le16(out, 20);
        append_le16(out, 20);
        append_le16(out, 0);
        append_le16(out, 8);
        append_le16(out, 0);
        append_le16(out, 0);
        append_le32(out, e.crc);
        append_le32(out, (uint32_t)e.comp.size());
        append_le32(out, (uint32_t)e.payload.size());
        append_le16(out, (uint16_t)e.name.size());
        append_le16(out, 0);
        append_le16(out, 0);
        append_le16(out, 0);
        append_le16(out, 0);
        append_le32(out, 0);
        append_le32(out, (uint32_t)e.off);
        out.insert(out.end(), e.name.begin(), e.name.end());
    }
    size_t cdlen = out.size() - cdstart;
    append_le32(out, 0x06054b50u);
    append_le16(out, 0);
    append_le16(out, 0);
    append_le16(out, (uint16_t)ents.size());
    append_le16(out, (uint16_t)ents.size());
    append_le32(out, (uint32_t)cdlen);
    append_le32(out, (uint32_t)cdstart);
    append_le16(out, 0);
    return out;
}

static std::vector<uint8_t> make_group_test_gif(unsigned w, unsigned h) {
    std::vector<uint8_t> pixels((size_t)w * h);
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            pixels[(size_t)y * w + x] = (uint8_t)(((x / 3) * 5 + (y / 4) * 11 + ((x / 9) == (y / 8) ? 2 : 0)) & 31);
        }
    }
    std::vector<uint8_t> lzw = nctr::gif_lzw_encode_greedy(pixels.data(), pixels.size(), 8, {});
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G','I','F','8','9','a'});
    append_le16(out, (uint16_t)w);
    append_le16(out, (uint16_t)h);
    out.push_back(0x87);
    out.push_back(0);
    out.push_back(0);
    for (unsigned i = 0; i < 768; ++i) out.push_back((uint8_t)i);
    out.push_back(0x2c);
    append_le16(out, 0);
    append_le16(out, 0);
    append_le16(out, (uint16_t)w);
    append_le16(out, (uint16_t)h);
    out.push_back(0);
    out.push_back(8);
    size_t pos = 0;
    while (pos < lzw.size()) {
        size_t n = std::min<size_t>(255, lzw.size() - pos);
        out.push_back((uint8_t)n);
        out.insert(out.end(), lzw.begin() + (ptrdiff_t)pos, lzw.begin() + (ptrdiff_t)(pos + n));
        pos += n;
    }
    out.push_back(0);
    out.push_back(0x3b);
    return out;
}

static Counts run_grouped_zip_gif_tests() {
    Counts c;
    auto expect_true = [&](bool ok, const std::string &name) {
        if (ok) ++c.pass;
        else {
            std::cerr << "FAIL " << name << "\n";
            ++c.fail;
        }
    };

    std::vector<uint8_t> gif = make_group_test_gif(32, 24);
    nctr::GifTransform xf = nctr::build_gif_pixel_transform(gif.data(), gif.size());
    expect_true(xf.ok, "synthetic GIF pixel transform is accepted");
    std::vector<uint8_t> inv;
    expect_true(xf.ok && nctr::inverse_gif_pixel_transform(xf.bytes.data(), xf.bytes.size(), inv) && bytes_equal(inv, gif),
                "synthetic GIF pixel transform inverse is bit-exact");
    std::vector<uint8_t> corrupt_gif = xf.bytes;
    if (!corrupt_gif.empty()) corrupt_gif.back() ^= 1;
    bool bad_accepted = false;
    try {
        std::vector<uint8_t> tmp;
        bad_accepted = nctr::inverse_gif_pixel_transform(corrupt_gif.data(), corrupt_gif.size(), tmp);
    } catch (const std::exception &) {
        bad_accepted = false;
    }
    expect_true(!bad_accepted, "corrupted GIF transform is rejected");

    std::vector<uint8_t> text1 = pattern_bytes(1200, 21);
    for (uint8_t &b : text1) b = (uint8_t)(32 + (b % 90));
    std::vector<uint8_t> text2 = pattern_bytes(1500, 22);
    for (uint8_t &b : text2) b = (uint8_t)(32 + (b % 90));
    std::vector<uint8_t> text3 = pattern_bytes(1100, 23);
    for (uint8_t &b : text3) b = (uint8_t)(32 + (b % 90));
    std::vector<uint8_t> zip = make_zip_test_archive({
        {"images/a.gif", gif},
        {"locale/b.dtd", text1},
        {"images/c.gif", gif},
        {"locale/d.properties", text2},
        {"help/e.html", text3},
    });
    nctr::ZipScanResult scan = nctr::scan_universal_deflate_members(zip.data(), zip.size());
    expect_true(scan.members.size() == 5, "grouped ZIP scanner accepts all five members");
    if (scan.members.size() == 5) {
        bool monotonic_logical = true;
        bool physical_identity = true;
        bool saw_row = false;
        for (size_t i = 0; i < scan.members.size(); ++i) {
            if (i && scan.members[i].data_start < scan.members[i - 1].data_start) monotonic_logical = false;
            if (!scan.members[i].fragments.empty() && scan.members[i].fragments.front().outer_offset != scan.members[i].data_start) physical_identity = false;
            if (scan.members[i].png_row_bytes == 32) saw_row = true;
        }
        expect_true(monotonic_logical, "grouped member logical positions remain monotonic");
        expect_true(!physical_identity, "grouped member emission order differs from physical ZIP order");
        expect_true(saw_row, "GIF pixel transform exposes raster row stride");
        try {
            std::vector<uint8_t> residual = nctr::excise_deflate_residual(zip.data(), zip.size(), scan.members);
            std::vector<uint8_t> rebuilt = nctr::reconstruct_outer_bytes(residual.data(), residual.size(), zip.size(), scan.members);
            expect_true(bytes_equal(rebuilt, zip), "grouped ZIP direct reconstruction is bit-exact");
            std::vector<uint8_t> logical = nctr::serialize_nctr_logical(scan.members);
            std::vector<nctr::ZipMember> decoded = nctr::deserialize_nctr_logical(logical.data(), logical.size());
            std::vector<uint8_t> rebuilt2 = nctr::reconstruct_outer_bytes(residual.data(), residual.size(), zip.size(), decoded);
            expect_true(bytes_equal(rebuilt2, zip), "grouped ZIP serialized reconstruction is bit-exact");

            std::vector<nctr::ZipMember> overlap = decoded;
            if (overlap.size() >= 2 && !overlap[0].fragments.empty() && !overlap[1].fragments.empty()) {
                overlap[1].fragments[0].outer_offset = overlap[0].fragments[0].outer_offset;
                bool accepted = true;
                try {
                    (void)nctr::reconstruct_outer_bytes(residual.data(), residual.size(), zip.size(), overlap);
                } catch (const std::exception &) {
                    accepted = false;
                }
                expect_true(!accepted, "overlapping grouped member fragments are rejected");
            } else {
                expect_true(false, "grouped overlap corruption test has explicit fragments");
            }
            std::vector<nctr::ZipMember> oob = decoded;
            if (!oob.empty() && !oob[0].fragments.empty()) {
                oob[0].fragments[0].outer_offset = zip.size() + 100;
                bool accepted = true;
                try {
                    (void)nctr::reconstruct_outer_bytes(residual.data(), residual.size(), zip.size(), oob);
                } catch (const std::exception &) {
                    accepted = false;
                }
                expect_true(!accepted, "out-of-range grouped member fragments are rejected");
            } else {
                expect_true(false, "grouped OOB corruption test has explicit fragments");
            }

            size_t pos = 8;
            uint64_t v = 0;
            std::vector<std::pair<size_t, uint64_t>> idx_positions;
            bool parse_header = nctr::read_uv(logical.data(), logical.size(), pos, v);
            uint64_t nextended = 0;
            parse_header = parse_header && nctr::read_uv(logical.data(), logical.size(), pos, nextended);
            for (uint64_t ei = 0; parse_header && ei < nextended; ++ei) {
                size_t ipos = pos;
                parse_header = nctr::read_uv(logical.data(), logical.size(), pos, v);
                idx_positions.push_back({ipos, v});
                for (unsigned k = 0; k < 4 && parse_header; ++k) parse_header = nctr::read_uv(logical.data(), logical.size(), pos, v);
                parse_header = parse_header && nctr::read_uv(logical.data(), logical.size(), pos, v);
            }
            if (parse_header && idx_positions.size() >= 2 && idx_positions[0].second < 128 && idx_positions[1].second < 128) {
                std::vector<uint8_t> dup = logical;
                dup[idx_positions[1].first] = (uint8_t)idx_positions[0].second;
                bool accepted = true;
                try {
                    (void)nctr::deserialize_nctr_logical(dup.data(), dup.size());
                } catch (const std::exception &) {
                    accepted = false;
                }
                expect_true(!accepted, "duplicate grouped member extension permutation index is rejected");
            } else {
                expect_true(false, "grouped serialized extension header is present for corruption test");
            }
        } catch (const std::exception &) {
            expect_true(false, "grouped ZIP roundtrip throws");
        }
    }
    return c;
}

int main(int argc, char **argv) {
    fs::path golden = argc > 1 ? fs::path(argv[1]) : fs::path("/tmp/pipr2/nctr_oracle/cmp_artifacts");
    const bool have_golden = fs::is_directory(golden);

    Counts golden_c;
    if (have_golden) {
        golden_c = run_golden(golden);
    } else {
        std::cout << "golden artifact directory not found; skipping external golden vectors: "
                  << golden << "\n";
    }
    Counts positive_c = run_positive_edges();
    Counts negative_c = run_negative_edges();
    Counts trunc_c = run_truncation_prefixes();
    Counts gzip_c = run_gzip_container_tests();
    Counts zlib_c = run_zlib_container_tests();
    Counts png_c = run_png_container_tests();
    Counts zipdd_c = run_zip_descriptor_tests();
    Counts v2_c = run_v2_parse_invariants();
    Counts predictive_c = run_predictive_deflate_tests();
    Counts grouped_c = run_grouped_zip_gif_tests();

    if (have_golden) std::cout << "golden_bitexact: " << golden_c.pass << " pass, " << golden_c.fail << " fail\n";
    else std::cout << "golden_bitexact: skipped (external oracle absent)\n";
    std::cout << "positive_edges: " << positive_c.pass << " pass, " << positive_c.fail << " fail\n";
    std::cout << "negative_rejected: " << negative_c.pass << " pass, " << negative_c.fail << " fail\n";
    std::cout << "truncation_prefixes: " << trunc_c.pass << " pass, " << trunc_c.fail << " fail\n";
    int legacy_fail = golden_c.fail + positive_c.fail + negative_c.fail + trunc_c.fail;
    int legacy_pass = golden_c.pass + positive_c.pass + negative_c.pass + trunc_c.pass;
    std::cout << "LEGACY_TOTAL: " << legacy_pass << " pass, " << legacy_fail << " fail\n";
    std::cout << "gzip_containers: " << gzip_c.pass << " pass, " << gzip_c.fail << " fail\n";
    std::cout << "zlib_containers: " << zlib_c.pass << " pass, " << zlib_c.fail << " fail\n";
    std::cout << "png_containers: " << png_c.pass << " pass, " << png_c.fail << " fail\n";
    std::cout << "zip_descriptors: " << zipdd_c.pass << " pass, " << zipdd_c.fail << " fail\n";
    std::cout << "v2_parse_invariants: " << v2_c.pass << " pass, " << v2_c.fail << " fail\n";
    std::cout << "predictive_deflate: " << predictive_c.pass << " pass, " << predictive_c.fail << " fail\n";
    std::cout << "grouped_zip_gif: " << grouped_c.pass << " pass, " << grouped_c.fail << " fail\n";
    int total_fail = legacy_fail + gzip_c.fail + zlib_c.fail + png_c.fail + zipdd_c.fail + v2_c.fail + predictive_c.fail + grouped_c.fail;
    int total_pass = legacy_pass + gzip_c.pass + zlib_c.pass + png_c.pass + zipdd_c.pass + v2_c.pass + predictive_c.pass + grouped_c.pass;
    std::cout << "TOTAL: " << total_pass << " pass, " << total_fail << " fail\n";
    return total_fail ? 1 : 0;
}
