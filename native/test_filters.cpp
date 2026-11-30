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

static std::vector<uint8_t> make_jpeg() {
    static const char *encoded =
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBAUEBAYFBQUGBgYHCQ4JCQgICRINDQoOFRIWFhUSFBQXGiEcFxgfGRQUHScdHyIj"
        "JSUlFhwpLCgkKyEkJST/2wBDAQYGBgkICREJCREkGBQYJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQk"
        "JCQkJCQkJCT/wAARCACQAMADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF"
        "BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW"
        "V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi"
        "4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC"
        "AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm"
        "Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq"
        "8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDqYgB90lx27A1ah28D8sjp3qjEy84A47A5z6+wq6nKjkE85rxI0Tz8Mi3GF8zkg7eP6c1M"
        "Djkr1Pp0qtETk88emOlTADryMnha2jTsevTWhIzg45B5zkHioZGBPTdT92EbODnrjuMVCzABgAT7d8VvGNhVFoMdtwC4Pr071Vn5"
        "GCntjHX/ADmppSxGcYBH6mqkzncOAfX61vFnjYmJBMThiDyff9KpTH+EAfQnpViV2JzkbT1HrVOVySGBJAOMe9U5nzuJiMY4Chtu"
        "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";
    std::vector<uint8_t> out;
    const size_t n = std::strlen(encoded);
    CHECK(pipr_filters::detail::b64_decode_strict((const uint8_t *)encoded, n, out), "embedded JPEG base64");
    return out;
}

static std::vector<uint8_t> make_csv() {
    std::string s = "# irregular provenance line\n";
    for (int i = 0; i < 120; ++i) {
        s += "2026-11-" + std::to_string(i % 30 + 1) + ",host" + std::to_string(i % 7) +
             ",INFO," + std::to_string(1000 + i * 17) + ",worker" + std::to_string(i % 3) +
             ",value\n";
    }
    s += "not,a,regular,line,with,too,many,columns\n";
    for (int i = 120; i < 150; ++i) {
        s += "2026-12-" + std::to_string(i % 30 + 1) + ",host" + std::to_string(i % 7) +
             ",INFO," + std::to_string(1000 + i * 17) + ",worker" + std::to_string(i % 3) +
             ",value\n";
    }
    return std::vector<uint8_t>(s.begin(), s.end());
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


static std::vector<uint8_t> make_pgm8() {
    const unsigned width = 73, height = 41;
    const char *h = "P5\t# comment with whitespace\n  73 \r\n 41\t255\n";
    std::vector<uint8_t> v;
    v.insert(v.end(), h, h + std::strlen(h));
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) v.push_back((uint8_t)(x * 2 + y * 3 + ((x * y) & 7)));
    }
    return v;
}

static std::vector<uint8_t> make_pgm16() {
    const unsigned width = 67, height = 39;
    const char *h = "P5\n# sixteen bit\n67 39\n65535\n";
    std::vector<uint8_t> v;
    v.insert(v.end(), h, h + std::strlen(h));
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            const uint16_t z = (uint16_t)((x * 997 + y * 1517 + ((x * y) & 255)) & 65535);
            v.push_back((uint8_t)(z >> 8));
            v.push_back((uint8_t)z);
        }
    }
    return v;
}

static std::vector<uint8_t> make_tga32() {
    const unsigned width = 43, height = 37;
    std::vector<uint8_t> v(18 + width * height * 4, 0);
    v[2] = 2;
    put16(v, 12, width);
    put16(v, 14, height);
    v[16] = 32;
    v[17] = 0x28;
    size_t p = 18;
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            v[p++] = (uint8_t)(x + y * 5);
            v[p++] = (uint8_t)(x * 3 + y);
            v[p++] = (uint8_t)(x * 2 + y * 2);
            v[p++] = (uint8_t)(192 + ((x + y) & 31));
        }
    }
    for (int i = 0; i < 8; ++i) v.push_back(0);
    const char sig[] = "TRUEVISION-XFILE.";
    v.insert(v.end(), sig, sig + 17);
    v.push_back(0);
    return v;
}


static std::vector<uint8_t> make_tga24_colormap() {
    const unsigned width = 31, height = 23;
    std::vector<uint8_t> v(18 + 6 + width * height * 3, 0);
    v[1] = 1;
    v[2] = 2;
    put16(v, 5, 2);
    v[7] = 24;
    v[18] = 0;
    v[19] = 0;
    v[20] = 0;
    v[21] = 255;
    v[22] = 255;
    v[23] = 255;
    put16(v, 12, width);
    put16(v, 14, height);
    v[16] = 24;
    size_t p = 24;
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            v[p++] = (uint8_t)(x + y);
            v[p++] = (uint8_t)(x * 2 + y);
            v[p++] = (uint8_t)(x + y * 3);
        }
    }
    return v;
}

static std::vector<uint8_t> make_tga_gray() {
    const unsigned width = 59, height = 29;
    std::vector<uint8_t> v(18 + width * height, 0);
    v[2] = 3;
    put16(v, 12, width);
    put16(v, 14, height);
    v[16] = 8;
    size_t p = 18;
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) v[p++] = (uint8_t)(x * 4 + y * 2);
    }
    return v;
}

struct PdfTestObject {
    int num = 0;
    std::vector<uint8_t> body;
};

static void append_pdf_text(std::vector<uint8_t> &out, const std::string &s) {
    out.insert(out.end(), s.begin(), s.end());
}

static std::vector<uint8_t> make_pdf_fixture(const std::vector<uint8_t> &jpeg_a,
                                              const std::vector<uint8_t> &jpeg_b) {
    std::vector<PdfTestObject> objects;
    auto add_text = [&](int num, const std::string &body) {
        objects.push_back({num, std::vector<uint8_t>(body.begin(), body.end())});
    };
    auto add_image = [&](int num, const std::vector<uint8_t> &jpeg) {
        std::vector<uint8_t> body;
        append_pdf_text(body, "<< /Type /XObject /Subtype /Image /Width 640 /Height 420 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length " + std::to_string(jpeg.size()) + " >>\nstream\n");
        body.insert(body.end(), jpeg.begin(), jpeg.end());
        append_pdf_text(body, "\nendstream");
        objects.push_back({num, std::move(body)});
    };
    add_text(1, "<< /Type /Catalog /Pages 2 0 R >>");
    add_text(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    add_text(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 640 420] /Resources << /XObject << /Im1 4 0 R /Im2 5 0 R /Font << /F1 6 0 R >> >> >> /Contents 7 0 R >>");
    add_image(4, jpeg_a);
    add_image(5, jpeg_b);
    add_text(6, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    std::string text;
    for (int i = 0; i < 24; ++i) text += "BT /F1 18 Tf 40 390 Td (Embedded JPEG test document line " + std::to_string(i) + ") Tj ET\n";
    std::vector<uint8_t> content;
    append_pdf_text(content, "<< /Length " + std::to_string(text.size()) + " >>\nstream\n");
    content.insert(content.end(), text.begin(), text.end());
    append_pdf_text(content, "endstream");
    objects.push_back({7, std::move(content)});

    std::vector<uint8_t> out;
    append_pdf_text(out, "%PDF-1.7\n%\xe2\xe3\xcf\xd3\n");
    std::vector<size_t> offsets(objects.size() + 1, 0);
    for (const PdfTestObject &obj : objects) {
        offsets[(size_t)obj.num] = out.size();
        append_pdf_text(out, std::to_string(obj.num) + " 0 obj\n");
        out.insert(out.end(), obj.body.begin(), obj.body.end());
        append_pdf_text(out, "\nendobj\n");
    }
    const size_t xref = out.size();
    append_pdf_text(out, "xref\n0 8\n0000000000 65535 f \n");
    char line[64];
    for (int i = 1; i <= 7; ++i) {
        std::snprintf(line, sizeof(line), "%010zu 00000 n \n", offsets[(size_t)i]);
        append_pdf_text(out, line);
    }
    append_pdf_text(out, "trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n" + std::to_string(xref) + "\n%%EOF\n");
    return out;
}

static void append_pdf_u32be(std::vector<uint8_t> &out, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) out.push_back((uint8_t)(v >> (24 - i * 8)));
}

static unsigned pdf_zlib_flevel(int level) {
    if (level <= 1) return 0;
    if (level <= 5) return 1;
    if (level == 6) return 2;
    return 3;
}

static std::vector<uint8_t> wrap_pdf_zlib(const std::vector<uint8_t> &deflate,
                                          const std::vector<uint8_t> &payload,
                                          int level) {
    std::vector<uint8_t> out;
    const uint8_t cmf = 0x78;
    uint8_t flg = (uint8_t)(pdf_zlib_flevel(level) << 6);
    const unsigned rem = ((unsigned)cmf * 256u + flg) % 31u;
    if (rem) flg = (uint8_t)(flg + (31u - rem));
    out.push_back(cmf);
    out.push_back(flg);
    out.insert(out.end(), deflate.begin(), deflate.end());
    append_pdf_u32be(out, nctr::adler32(payload.data(), payload.size()));
    return out;
}

static std::vector<uint8_t> make_canonical_pdf_zlib(const std::vector<uint8_t> &payload,
                                                    int level, int mem_level,
                                                    uint32_t token_limit = 0) {
    const std::vector<uint8_t> deflate = nctr::zdeflate::deflate_exact(
        payload.data(), payload.size(), level, mem_level, token_limit);
    return wrap_pdf_zlib(deflate, payload, level);
}

static std::vector<uint8_t> make_fixed_literal_pdf_zlib(const std::vector<uint8_t> &payload) {
    nctr::BitWriter bw;
    bw.write_bits(1, 1);
    bw.write_bits(1, 2);
    for (uint8_t b : payload) nctr::fixed_litlen_table().encode(bw, b);
    nctr::fixed_litlen_table().encode(bw, 256);
    return wrap_pdf_zlib(bw.to_bytes(), payload, 6);
}

static std::vector<uint8_t> make_stored_pdf_zlib(const std::vector<uint8_t> &payload) {
    nctr::BitWriter bw;
    size_t pos = 0;
    do {
        const size_t n = std::min<size_t>(65535, payload.size() - pos);
        const bool last = pos + n == payload.size();
        bw.write_bits(last ? 1u : 0u, 1);
        bw.write_bits(0, 2);
        while (!bw.byte_aligned()) bw.write_bit(0);
        const uint16_t len = (uint16_t)n;
        const uint16_t nlen = (uint16_t)~len;
        const uint8_t header[4] = {(uint8_t)len, (uint8_t)(len >> 8),
                                   (uint8_t)nlen, (uint8_t)(nlen >> 8)};
        bw.write_aligned_bytes(header, sizeof(header));
        if (n) bw.write_aligned_bytes(payload.data() + pos, n);
        pos += n;
    } while (pos < payload.size());
    return wrap_pdf_zlib(bw.to_bytes(), payload, 0);
}

static std::vector<uint8_t> make_pdf_stream_document(const std::vector<uint8_t> &zlib_stream,
                                                     bool indirect_length,
                                                     bool filter_array,
                                                     bool crlf) {
    std::vector<uint8_t> pdf;
    append_pdf_text(pdf, "%PDF-1.7\n%\xe2\xe3\xcf\xd3\n");
    std::vector<size_t> offsets(7, 0);
    auto add_text_object = [&](int num, const std::string &body) {
        offsets[(size_t)num] = pdf.size();
        append_pdf_text(pdf, std::to_string(num) + " 0 obj\n" + body + "\nendobj\n");
    };
    add_text_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    add_text_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    add_text_object(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 640 840] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>");
    add_text_object(4, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");

    std::vector<uint8_t> stream_obj;
    std::string dict = "<< /Length ";
    dict += indirect_length ? "6 0 R" : std::to_string(zlib_stream.size());
    dict += filter_array ? " /Filter [/FlateDecode] >>" : " /Filter /FlateDecode >>";
    append_pdf_text(stream_obj, dict);
    append_pdf_text(stream_obj, crlf ? "\r\nstream\r\n" : "\nstream\n");
    stream_obj.insert(stream_obj.end(), zlib_stream.begin(), zlib_stream.end());
    append_pdf_text(stream_obj, crlf ? "\r\nendstream" : "\nendstream");
    offsets[5] = pdf.size();
    append_pdf_text(pdf, "5 0 obj\n");
    pdf.insert(pdf.end(), stream_obj.begin(), stream_obj.end());
    append_pdf_text(pdf, "\nendobj\n");
    int maxobj = 5;
    if (indirect_length) {
        maxobj = 6;
        add_text_object(6, std::to_string(zlib_stream.size()));
    }

    const size_t xref = pdf.size();
    append_pdf_text(pdf, "xref\n0 " + std::to_string(maxobj + 1) + "\n0000000000 65535 f \n");
    char line[64];
    for (int i = 1; i <= maxobj; ++i) {
        std::snprintf(line, sizeof(line), "%010zu 00000 n \n", offsets[(size_t)i]);
        append_pdf_text(pdf, line);
    }
    append_pdf_text(pdf, "trailer\n<< /Size " + std::to_string(maxobj + 1) +
                    " /Root 1 0 R >>\nstartxref\n" + std::to_string(xref) + "\n%%EOF\n");
    return pdf;
}

static std::vector<uint8_t> make_pdf_flate_payload(size_t lines) {
    static const char *words[] = {
        "compression", "archival", "exact", "reconstruction", "vector",
        "text", "table", "stream", "deflate", "zlib", "canonical", "deterministic"
    };
    std::string s = "q 1 w 0.12 0.18 0.30 RG 42 42 556 756 re S Q\n";
    for (size_t i = 0; i < lines; ++i) {
        s += "0.94 g 48 " + std::to_string(760 - (i % 34) * 20) + " 544 16 re f 0 g\n";
        s += "BT /F1 9 Tf 54 " + std::to_string(764 - (i % 34) * 20) + " Td (row " + std::to_string(i) + " ";
        for (size_t j = 0; j < 7; ++j) {
            s += words[(i + j) % (sizeof(words) / sizeof(words[0]))];
            s.push_back(' ');
        }
        s += "measured-value " + std::to_string((i * 173) % 10000) + ") Tj ET\n";
        s += "0.65 w 48 " + std::to_string(749 - (i % 34) * 20) + " m 592 " +
             std::to_string(749 - (i % 34) * 20) + " l S\n";
    }
    return std::vector<uint8_t>(s.begin(), s.end());
}

static std::vector<uint8_t> make_pdf_randomish_payload(size_t n) {
    std::vector<uint8_t> out;
    out.reserve(n);
    uint32_t x = 0x9e3779b9u;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        out.push_back((uint8_t)(x >> 24));
    }
    return out;
}

static bool read_pdfu_test_uvar(const std::vector<uint8_t> &data, size_t &pos, uint64_t &v) {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 10; ++i) {
        if (pos >= data.size()) return false;
        const uint8_t b = data[pos++];
        if (i == 9 && b > 1) return false;
        v |= (uint64_t)(b & 0x7fu) << shift;
        if ((b & 0x80u) == 0) return true;
        shift += 7;
    }
    return false;
}

struct PdfuTestLayout {
    uint64_t original_size = 0;
    uint64_t skeleton_size = 0;
    uint64_t payload_size = 0;
    uint64_t metadata_size = 0;
    size_t crc_pos = 0;
    size_t cmf_pos = 0;
    size_t flg_pos = 0;
    size_t metadata_size_pos = 0;
    size_t metadata_pos = 0;
    size_t skeleton_pos = 0;
    size_t payload_pos = 0;
};

static bool parse_pdfu_one_stream_test(const std::vector<uint8_t> &pdfu, PdfuTestLayout &layout) {
    if (pdfu.size() < 8 || std::memcmp(pdfu.data(), "PDFU", 4) != 0) return false;
    size_t pos = 8;
    uint64_t stream_count = 0;
    uint64_t original_offset = 0, compressed_size = 0, uncompressed_size = 0;
    if (!read_pdfu_test_uvar(pdfu, pos, layout.original_size) ||
        !read_pdfu_test_uvar(pdfu, pos, stream_count) || stream_count != 1 ||
        !read_pdfu_test_uvar(pdfu, pos, layout.skeleton_size) ||
        !read_pdfu_test_uvar(pdfu, pos, layout.payload_size) ||
        !read_pdfu_test_uvar(pdfu, pos, original_offset) ||
        !read_pdfu_test_uvar(pdfu, pos, compressed_size) ||
        !read_pdfu_test_uvar(pdfu, pos, uncompressed_size) ||
        pos + 6 > pdfu.size()) {
        return false;
    }
    layout.crc_pos = pos;
    pos += 4;
    layout.cmf_pos = pos++;
    layout.flg_pos = pos++;
    layout.metadata_size_pos = pos;
    if (!read_pdfu_test_uvar(pdfu, pos, layout.metadata_size) ||
        layout.metadata_size > pdfu.size() - pos) {
        return false;
    }
    layout.metadata_pos = pos;
    pos += (size_t)layout.metadata_size;
    if (layout.skeleton_size > pdfu.size() - pos) return false;
    layout.skeleton_pos = pos;
    pos += (size_t)layout.skeleton_size;
    if (layout.payload_size != pdfu.size() - pos) return false;
    layout.payload_pos = pos;
    return true;
}

static void tar_put_octal(std::vector<uint8_t> &h, size_t pos, size_t width, uint64_t value) {
    std::string digits;
    do {
        digits.push_back((char)('0' + (value & 7)));
        value >>= 3;
    } while (value);
    if (digits.size() + 1 > width) return;
    for (size_t i = 0; i < digits.size(); ++i) h[pos + i] = (uint8_t)digits[digits.size() - 1 - i];
}

static void append_tar_file(std::vector<uint8_t> &tar, const std::string &name,
                            const std::vector<uint8_t> &data) {
    std::vector<uint8_t> h(512, 0);
    for (size_t i = 0; i < name.size() && i < 100; ++i) h[i] = (uint8_t)name[i];
    tar_put_octal(h, 100, 8, 0644);
    tar_put_octal(h, 108, 8, 0);
    tar_put_octal(h, 116, 8, 0);
    tar_put_octal(h, 124, 12, data.size());
    tar_put_octal(h, 136, 12, 1700000000);
    for (size_t i = 148; i < 156; ++i) h[i] = ' ';
    h[156] = '0';
    std::memcpy(h.data() + 257, "ustar\0", 6);
    std::memcpy(h.data() + 263, "00", 2);
    uint64_t sum = 0;
    for (uint8_t c : h) sum += c;
    tar_put_octal(h, 148, 8, sum);
    h[154] = 0;
    h[155] = ' ';
    tar.insert(tar.end(), h.begin(), h.end());
    tar.insert(tar.end(), data.begin(), data.end());
    const size_t pad = (512 - (data.size() & 511)) & 511;
    for (size_t i = 0; i < pad; ++i) tar.push_back(0);
}

static std::vector<uint8_t> make_tar_fixture(const std::vector<uint8_t> &jpeg_a,
                                              const std::vector<uint8_t> &jpeg_b) {
    std::vector<uint8_t> tar;
    append_tar_file(tar, "photos/a.jpg", jpeg_a);
    append_tar_file(tar, "photos/b.jpg", jpeg_b);
    const std::string text = "source.cpp\nint main() { return 0; }\nreadme json {\"ok\":true}\n";
    append_tar_file(tar, "src/source.cpp", std::vector<uint8_t>(text.begin(), text.end()));
    tar.resize(tar.size() + 1024, 0);
    return tar;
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
    for (unsigned bits : {16u, 24u}) {
        for (unsigned order = 1; order <= 4; ++order) {
            const unsigned bytes = bits / 8;
            const size_t len = 2 * bytes * 991;
            std::vector<uint8_t> a(len), f, inv;
            for (uint8_t &x : a) x = (uint8_t)rng.next();
            const unsigned order1 = order <= 3 ? order + 1 : 1;
            const unsigned mode = 7u | (1u << 10) | (order << 4) | (order1 << 7);
            CHECK(pipr_filters::detail::wav_forward_core(a.data(), a.size(), 2, bits, mode, f), "wav lpc forward core");
            CHECK(pipr_filters::detail::wav_inverse_core(f.data(), f.size(), 2, bits, mode, inv), "wav lpc inverse core");
            CHECK(inv == a, "wav lpc core roundtrip");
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
    CHECK(roundtrip_apply(make_jpeg(), "jpeg fixture", true), "jpeg fixture");
    std::vector<uint8_t> jpeg_trailing = make_jpeg();
    const std::string jpeg_tail = "trailing bytes after EOI";
    jpeg_trailing.insert(jpeg_trailing.end(), jpeg_tail.begin(), jpeg_tail.end());
    CHECK(roundtrip_apply(jpeg_trailing, "jpeg trailing fixture", true), "jpeg trailing fixture");
    std::vector<uint8_t> jpeg_embedded;
    for (int i = 0; i < 517; ++i) jpeg_embedded.push_back((uint8_t)(i * 37 + 11));
    const std::vector<uint8_t> jpeg_mid = make_jpeg();
    jpeg_embedded.insert(jpeg_embedded.end(), jpeg_mid.begin(), jpeg_mid.end());
    for (int i = 0; i < 389; ++i) jpeg_embedded.push_back((uint8_t)(i * 19 + 3));
    CHECK(roundtrip_apply(jpeg_embedded, "embedded jpeg fixture", true), "embedded jpeg fixture");
    CHECK(roundtrip_apply(make_csv(), "csv fixture", true), "csv fixture");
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
    pipr_filters::ApplyResult jpeg = pipr_filters::apply(make_jpeg());
    pipr_filters::ApplyResult csv = pipr_filters::apply(make_csv());
    CHECK(jpeg.stats.jpeg_items == 1 && jpeg.stats.jpeg_bytes == make_jpeg().size(), "JPEG filter stats");
    pipr_filters::ApplyResult embedded = pipr_filters::apply(jpeg_embedded);
    CHECK(embedded.stats.jpeg_items == 1 && embedded.stats.jpeg_bytes == make_jpeg().size(), "embedded JPEG stats");
    CHECK(csv.stats.csv_rows >= 100 && csv.stats.csv_columns == 6, "CSV filter stats");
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


static std::vector<uint8_t> make_wav_ex(unsigned bits, unsigned channels, unsigned frames) {
    const unsigned bytes = bits / 8;
    const unsigned align = channels * bytes;
    const uint32_t data_len = frames * align;
    std::vector<uint8_t> v(44 + data_len, 0);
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
    Rng rng(1000 + bits * 10 + channels);
    const double scale = bits == 16 ? 19000.0 : 6800000.0;
    for (unsigned f = 0; f < frames; ++f) {
        const double t = (double)f / 44100.0;
        int32_t l = (int32_t)(scale * (0.55 * std::sin(2.0 * 3.141592653589793 * 220.0 * t) +
                                       0.24 * std::sin(2.0 * 3.141592653589793 * 941.0 * t + 0.7) +
                                       0.08 * std::sin(2.0 * 3.141592653589793 * 2710.0 * t)) +
                            ((int)(rng.u32() & 63) - 32));
        int32_t r = channels == 2 ? (int32_t)(l * 0.78 + scale * 0.06 * std::sin(2.0 * 3.141592653589793 * 61.0 * t)) : 0;
        for (unsigned c = 0; c < channels; ++c) {
            const int32_t x = c ? r : l;
            size_t q = 44 + (size_t)f * align + c * bytes;
            v[q] = (uint8_t)x;
            v[q + 1] = (uint8_t)(x >> 8);
            if (bytes == 3) v[q + 2] = (uint8_t)(x >> 16);
        }
    }
    return v;
}

static std::vector<uint8_t> make_ndjson_fixture(bool irregular) {
    std::string s;
    for (int i = 0; i < 96; ++i) {
        if (irregular && i == 31) {
            s += "this is not json and must stay verbatim\n";
            continue;
        }
        if (irregular && i == 62) {
            s += "{\"ts\":\"2026-11-27T00:00:00Z\",\"level\":\"DEBUG\",\"host\":\"other\",\"lat\":-7.25,\"ok\":false,\"nested\":{\"x\":1,\"s\":\"different shape\"}}\n";
            continue;
        }
        const std::string sp1(i % 3 == 0 ? " " : "");
        const std::string sp2(i % 5 == 0 ? "  " : "");
        s += "{\"ts\":" + sp1 + "\"2026-11-27T10:00:" + (i < 10 ? "0" : "") + std::to_string(i) +
             "Z\",\"level\":" + sp2 + "\"INFO\",\"host\":\"web-" + std::to_string(i % 7) +
             "\",\"lat\":" + std::to_string(20 + i % 5) + ".125000000,\"ok\":true,\"nested\":{\"x\":" +
             std::to_string(i * 17) + ",\"s\":\"abc\\\"def\\nunicode\\u0041\"}}\n";
    }
    return std::vector<uint8_t>(s.begin(), s.end());
}

static std::vector<uint8_t> make_json_array_fixture() {
    std::string s = " \t[\n";
    for (int i = 0; i < 72; ++i) {
        s += "  { \"id\": " + std::to_string(1000 + i) + ", \"name\": \"sensor-" + std::to_string(i % 9) +
             "\", \"vals\": [1, 2, " + std::to_string(i) + "], \"ok\": false, \"note\": \"escaped\\\\slashes\\t\" }";
        if (i + 1 != 72) s += ",";
        s += "\n";
    }
    s += "] \n";
    return std::vector<uint8_t>(s.begin(), s.end());
}

static void test_wav2_adaptive() {
    Rng rng(8181);
    for (unsigned bits : {16u, 24u}) {
        for (unsigned channels : {1u, 2u}) {
            const unsigned bytes = bits / 8;
            const size_t len = channels * bytes * 9001;
            std::vector<uint8_t> a(len), f, inv;
            for (uint8_t &x : a) x = (uint8_t)rng.next();
            std::vector<pipr_filters::detail::Wav2BlockParams> blocks;
            CHECK(pipr_filters::detail::wav2_forward_core(a.data(), a.size(), channels, bits, blocks, f), "wav2 random forward");
            CHECK(blocks.size() == 3, "wav2 multiblock count");
            CHECK(pipr_filters::detail::wav2_inverse_core(f.data(), f.size(), channels, bits, blocks, inv), "wav2 random inverse");
            CHECK(inv == a, "wav2 random multiblock roundtrip");

            std::vector<uint8_t> wav = make_wav_ex(bits, channels, 9000);
            pipr_filters::ApplyResult r = pipr_filters::apply(wav);
            std::vector<uint8_t> out;
            CHECK(pipr_filters::invert(r.data, r.metadata, out) && out == wav, "wav2 apply fixture roundtrip");
            CHECK(r.active(), "wav2 apply fixture active");
            CHECK(r.stats.wav2_blocks >= 2, "wav2 stats blocks");
        }
    }
    for (unsigned bits : {16u, 24u}) {
        for (unsigned mode = 0; mode < 4; ++mode) {
            for (int l = -128; l <= 128; l += 17) {
                for (int r = -111; r <= 111; r += 19) {
                    int32_t a = 0, b = 0, l2 = 0, r2 = 0;
                    pipr_filters::detail::wav2_stereo_forward_pair(mode, l, r, bits, a, b);
                    pipr_filters::detail::wav2_stereo_inverse_pair(mode, a, b, bits, l2, r2);
                    CHECK(l2 == l && r2 == r, "wav2 stereo bijection");
                }
            }
        }
    }
}

static void test_base64_v2_matrix() {
    Rng rng(9917);
    for (unsigned width : {0u, 32u, 64u, 76u, 80u}) {
        for (unsigned nl = 0; nl <= 2; ++nl) {
            if ((width == 0) != (nl == 0)) continue;
            for (unsigned url = 0; url <= 1; ++url) {
                for (unsigned pad = 0; pad <= 1; ++pad) {
                    for (unsigned len = 192; len < 430; len += 37) {
                        std::vector<uint8_t> payload(len);
                        for (uint8_t &x : payload) x = (uint8_t)rng.next();
                        std::vector<uint8_t> enc = pipr_filters::detail::b64_encode_v2(
                            payload.data(), payload.size(), width, nl, url != 0, pad != 0);
                        std::string pre = width ? "prefix\n" : "prefix:";
                        std::string post = width ? "\n:suffix" : ":suffix";
                        std::vector<uint8_t> doc(pre.begin(), pre.end());
                        doc.insert(doc.end(), enc.begin(), enc.end());
                        doc.insert(doc.end(), post.begin(), post.end());
                        CHECK(roundtrip_apply(doc, "base64 v2 matrix roundtrip", len >= 192), "base64 v2 matrix fixture");
                    }
                }
            }
        }
    }
    const std::string good = std::string(296, 'A') + "AA==";
    const std::string badbits = std::string(296, 'A') + "AB==";
    const std::string badlen = std::string(297, 'A');
    pipr_filters::detail::B64V2SpanRec rec;
    CHECK(pipr_filters::detail::validate_b64_span_v2((const uint8_t *)good.data(), 0, good.size(), 0, 0, 256, rec), "base64 canonical accepted");
    CHECK(!pipr_filters::detail::validate_b64_span_v2((const uint8_t *)badbits.data(), 0, badbits.size(), 0, 0, 256, rec), "base64 noncanonical trailing bits rejected");
    CHECK(!pipr_filters::detail::validate_b64_span_v2((const uint8_t *)badlen.data(), 0, badlen.size(), 0, 0, 256, rec), "base64 invalid length rejected");
}

static void test_json_filter() {
    const std::vector<uint8_t> nd = make_ndjson_fixture(false);
    pipr_filters::ApplyResult rnd = pipr_filters::apply(nd);
    std::vector<uint8_t> out;
    CHECK(pipr_filters::invert(rnd.data, rnd.metadata, out) && out == nd, "ndjson roundtrip");
    CHECK(rnd.active() && rnd.stats.json_regular_items == 96 && rnd.stats.json_value_columns > 10, "ndjson filter active stats");

    const std::vector<uint8_t> irr = make_ndjson_fixture(true);
    pipr_filters::ApplyResult ri = pipr_filters::apply(irr);
    CHECK(pipr_filters::invert(ri.data, ri.metadata, out) && out == irr, "ndjson irregular roundtrip");
    CHECK(ri.active() && ri.stats.json_items == 96 && ri.stats.json_regular_items == 95, "ndjson irregular stats");

    const std::vector<uint8_t> arr = make_json_array_fixture();
    pipr_filters::ApplyResult ra = pipr_filters::apply(arr);
    CHECK(pipr_filters::invert(ra.data, ra.metadata, out) && out == arr, "json array whitespace roundtrip");
    CHECK(ra.active() && ra.stats.json_regular_items == 72, "json array active stats");

    CHECK(roundtrip_apply(nd, "ndjson wrapper fixture", true), "ndjson wrapper fixture");
    CHECK(roundtrip_apply(arr, "json array wrapper fixture", true), "json array wrapper fixture");

    for (unsigned url = 0; url <= 1; ++url) {
        for (unsigned padded = 0; padded <= 1; ++padded) {
            std::string doc;
            for (int i = 0; i < 48; ++i) {
                std::vector<uint8_t> bin((size_t)(204 + (i % 3)));
                Rng brng(5000 + i + url * 100 + padded * 200);
                for (uint8_t &x : bin) x = (uint8_t)brng.next();
                const std::vector<uint8_t> enc = pipr_filters::detail::b64_encode_v2(
                    bin.data(), bin.size(), 0, 0, url != 0, padded != 0);
                doc += "{\"id\":" + std::to_string(i) + ",\"blob\":\"";
                doc.insert(doc.end(), enc.begin(), enc.end());
                doc += "\",\"ok\":true}\n";
            }
            const std::vector<uint8_t> jv(doc.begin(), doc.end());
            pipr_filters::ApplyResult rj = pipr_filters::apply(jv);
            CHECK(pipr_filters::invert(rj.data, rj.metadata, out) && out == jv, "json embedded base64 roundtrip");
            CHECK(rj.active() && rj.stats.json_regular_items == 48, "json embedded base64 active");
        }
    }
}

static void test_legacy_filter_compat() {
    Rng rng(424242);
    std::vector<uint8_t> payload(300);
    for (uint8_t &x : payload) x = (uint8_t)rng.next();
    const std::vector<uint8_t> enc = pipr_filters::detail::b64_encode(payload.data(), payload.size(), 76, 1);
    std::vector<uint8_t> original;
    const std::string pre = "prefix\n", post = "\nsuffix";
    original.insert(original.end(), pre.begin(), pre.end());
    original.insert(original.end(), enc.begin(), enc.end());
    original.insert(original.end(), post.begin(), post.end());
    std::vector<uint8_t> transformed = original;
    std::vector<pipr_filters::detail::B64SpanRec> spans;
    CHECK(pipr_filters::detail::transform_base64_forward(transformed, spans, 256), "legacy base64 forward seed");
    std::vector<uint8_t> b64payload;
    pipr_filters::detail::put_uvar(b64payload, spans.size());
    for (const auto &sp : spans) {
        pipr_filters::detail::put_uvar(b64payload, sp.start);
        pipr_filters::detail::put_uvar(b64payload, sp.encoded_len);
        pipr_filters::detail::put_uvar(b64payload, sp.decoded_len);
        pipr_filters::detail::put_uvar(b64payload, sp.width);
        pipr_filters::detail::put_uvar(b64payload, sp.newline_style);
    }
    const std::vector<uint8_t> meta = pipr_filters::detail::make_envelope(
        original.size(), {{pipr_filters::detail::OP_BASE64, b64payload}});
    std::vector<uint8_t> out;
    CHECK(pipr_filters::invert(transformed, meta, out) && out == original, "legacy OP_BASE64 archive decodes");

    const std::vector<uint8_t> wav = make_wav_ex(16, 2, 1000);
    pipr_filters::detail::WavRec wr;
    CHECK(pipr_filters::detail::parse_wav_at(wav.data(), wav.size(), 0, wr), "legacy wav parse seed");
    std::vector<uint8_t> wt = wav, wtmp;
    CHECK(pipr_filters::detail::wav_forward_core(wt.data() + wr.start, (size_t)wr.len,
                                                 (unsigned)wr.channels, (unsigned)wr.bits,
                                                 (unsigned)wr.mode, wtmp) && wtmp.size() == wr.len,
          "legacy wav forward seed");
    std::memcpy(wt.data() + wr.start, wtmp.data(), wtmp.size());
    std::vector<uint8_t> wpayload;
    pipr_filters::detail::put_uvar(wpayload, 1);
    pipr_filters::detail::put_uvar(wpayload, wr.start);
    pipr_filters::detail::put_uvar(wpayload, wr.len);
    pipr_filters::detail::put_uvar(wpayload, wr.channels);
    pipr_filters::detail::put_uvar(wpayload, wr.bits);
    pipr_filters::detail::put_uvar(wpayload, wr.mode);
    const std::vector<uint8_t> wmeta = pipr_filters::detail::make_envelope(
        wav.size(), {{pipr_filters::detail::OP_WAV, wpayload}});
    CHECK(pipr_filters::invert(wt, wmeta, out) && out == wav, "legacy OP_WAV archive decodes");
}

static void test_crafted_bombs() {
    const std::vector<uint8_t> nd = make_ndjson_fixture(false);
    pipr_filters::ApplyResult jr = pipr_filters::apply(nd);
    CHECK(jr.active(), "json bomb seed active");
    Rng rng(0xdeadbeef);
    for (int t = 0; t < 500; ++t) {
        std::vector<uint8_t> v = jr.data;
        if (!v.empty()) v[rng.below(v.size())] ^= (uint8_t)rng.next();
        if ((rng.next() & 3) == 0 && !v.empty()) v.resize(rng.below(v.size() + 1));
        std::vector<uint8_t> out;
        (void)pipr_filters::detail::json_inverse(v.data(), v.size(), out);
    }
    const uint8_t tiny_json[] = {'P', 'J', 'S', '1', 0xff, 0xff, 0xff, 0xff, 0x7f};
    std::vector<uint8_t> out;
    CHECK(!pipr_filters::detail::json_inverse(tiny_json, sizeof(tiny_json), out), "json truncated bomb rejected");

    const std::vector<uint8_t> wav = make_wav_ex(16, 2, 5000);
    pipr_filters::ApplyResult wr = pipr_filters::apply(wav);
    CHECK(wr.active(), "wav bomb seed active");
    for (int t = 0; t < 500; ++t) {
        std::vector<uint8_t> data = wr.data;
        std::vector<uint8_t> meta = wr.metadata;
        if (!meta.empty()) meta[rng.below(meta.size())] ^= (uint8_t)rng.next();
        if ((rng.next() & 3) == 0 && !meta.empty()) meta.resize(rng.below(meta.size() + 1));
        (void)pipr_filters::invert(data.data(), data.size(), meta.data(), meta.size(), out);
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
    seeds.push_back(make_jpeg());
    seeds.push_back(make_csv());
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




static void putbe16(std::vector<uint8_t> &v, size_t off, uint16_t x) {
    if (off + 2 > v.size()) v.resize(off + 2);
    v[off] = (uint8_t)(x >> 8);
    v[off + 1] = (uint8_t)x;
}
static void putbe32(std::vector<uint8_t> &v, size_t off, uint32_t x) {
    if (off + 4 > v.size()) v.resize(off + 4);
    for (int i = 0; i < 4; ++i) v[off + i] = (uint8_t)(x >> (24 - 8 * i));
}

static std::vector<uint8_t> make_aiff_ex(unsigned bits, unsigned channels, unsigned frames, bool aifc) {
    const unsigned bytes = bits / 8;
    const unsigned align = channels * bytes;
    const uint32_t data_len = frames * align;
    const uint32_t comm_len = aifc ? 22 : 18;
    const uint32_t ssnd_len = 8 + data_len;
    std::vector<uint8_t> v(12 + 8 + comm_len + 8 + ssnd_len, 0);
    std::memcpy(v.data(), "FORM", 4);
    putbe32(v, 4, (uint32_t)v.size() - 8);
    std::memcpy(v.data() + 8, aifc ? "AIFC" : "AIFF", 4);
    size_t p = 12;
    std::memcpy(v.data() + p, "COMM", 4);
    putbe32(v, p + 4, comm_len);
    putbe16(v, p + 8, (uint16_t)channels);
    putbe32(v, p + 10, frames);
    putbe16(v, p + 14, (uint16_t)bits);
    static const uint8_t rate44100[10] = {0x40,0x0e,0xac,0x44,0,0,0,0,0,0};
    std::memcpy(v.data() + p + 16, rate44100, 10);
    if (aifc) std::memcpy(v.data() + p + 26, "NONE", 4);
    p += 8 + comm_len;
    std::memcpy(v.data() + p, "SSND", 4);
    putbe32(v, p + 4, ssnd_len);
    putbe32(v, p + 8, 0);
    putbe32(v, p + 12, 0);
    size_t q = p + 16;
    Rng rng(2100 + bits * 11 + channels + (aifc ? 100 : 0));
    const double scale = bits == 16 ? 17000.0 : 5200000.0;
    for (unsigned f = 0; f < frames; ++f) {
        const double t = (double)f / 44100.0;
        int32_t l = (int32_t)(scale * (0.62 * std::sin(2.0 * 3.141592653589793 * 260.0 * t) +
                                       0.18 * std::sin(2.0 * 3.141592653589793 * 1240.0 * t)) +
                              ((int)(rng.u32() & 31) - 16));
        int32_t r = channels == 2 ? (int32_t)(l * 0.81 + scale * 0.04 * std::sin(2.0 * 3.141592653589793 * 77.0 * t)) : 0;
        for (unsigned c = 0; c < channels; ++c) {
            const int32_t x = c ? r : l;
            v[q++] = (uint8_t)(x >> (bits == 24 ? 16 : 8));
            v[q++] = (uint8_t)(x >> (bits == 24 ? 8 : 0));
            if (bits == 24) {
                --q;
                v[q - 1] = (uint8_t)(x >> 16);
                v[q] = (uint8_t)(x >> 8);
                v[q + 1] = (uint8_t)x;
                q += 2;
            }
        }
    }
    return v;
}

static void test_audio_v3_filter() {
    Rng rng(0xa3d10);
    for (unsigned endian = 0; endian <= 1; ++endian) {
        for (unsigned bits : {16u, 24u}) {
            for (unsigned channels : {1u, 2u}) {
                const unsigned bytes = bits / 8;
                std::vector<uint8_t> pcm((size_t)channels * bytes * 1731);
                for (uint8_t &x : pcm) x = (uint8_t)rng.next();
                std::vector<pipr_filters::detail::AudioV3BlockParams> blocks;
                std::vector<uint8_t> coded, inv;
                CHECK(pipr_filters::detail::audio_v3_forward_core_verified(
                          pcm.data(), pcm.size(), channels, bits, endian, blocks, coded),
                      "audio v3 random core verified");
                CHECK(pipr_filters::detail::audio_v3_inverse_core(
                          coded.data(), coded.size(), channels, bits, endian, blocks, inv) && inv == pcm,
                      "audio v3 random core inverse");
            }
        }
    }
    for (unsigned bits : {16u, 24u}) {
        for (unsigned channels : {1u, 2u}) {
            const std::vector<uint8_t> wav = make_wav_ex(bits, channels, 12000);
            pipr_filters::ApplyResult rw = pipr_filters::apply(wav);
            std::vector<uint8_t> out;
            CHECK(rw.active() && pipr_filters::invert(rw.data, rw.metadata, out) && out == wav,
                  "audio v3 wav bit-exact");
            CHECK(rw.stats.wav2_blocks != 0 && rw.stats.audio3_rice_blocks != 0,
                  "audio v3 wav rice activation");
            const std::vector<uint8_t> aif = make_aiff_ex(bits, channels, 9000, false);
            pipr_filters::ApplyResult ra = pipr_filters::apply(aif);
            CHECK(ra.active() && pipr_filters::invert(ra.data, ra.metadata, out) && out == aif,
                  "audio v3 aiff bit-exact");
            CHECK(ra.stats.wav2_blocks != 0, "audio v3 aiff blocks");
        }
    }
    const std::vector<uint8_t> aifc = make_aiff_ex(24, 2, 5000, true);
    CHECK(roundtrip_apply(aifc, "audio v3 aifc", true), "audio v3 aifc fixture");

    std::vector<uint8_t> bad = make_aiff_ex(16, 2, 1000, true);
    const size_t comppos = 12 + 8 + 18;
    bad[comppos] = 's'; bad[comppos + 1] = 'o'; bad[comppos + 2] = 'w'; bad[comppos + 3] = 't';
    pipr_filters::ApplyResult rb = pipr_filters::apply(bad);
    CHECK(rb.stats.wav2_blocks == 0, "aifc little-endian compression rejected");

    pipr_filters::ApplyResult seed = pipr_filters::apply(make_wav_ex(24, 2, 6000));
    CHECK(seed.active(), "audio v3 metadata fuzz seed");
    std::vector<uint8_t> out;
    for (int t = 0; t < 300; ++t) {
        std::vector<uint8_t> data = seed.data, meta = seed.metadata;
        if (!meta.empty()) meta[rng.below(meta.size())] ^= (uint8_t)rng.next();
        if ((rng.next() & 3) == 0 && !meta.empty()) meta.resize(rng.below(meta.size() + 1));
        (void)pipr_filters::invert(data.data(), data.size(), meta.data(), meta.size(), out);
    }

    std::vector<uint8_t> hostile;
    pipr_filters::detail::put_uvar(hostile, 1);
    pipr_filters::detail::put_uvar(hostile, 0);
    pipr_filters::detail::put_uvar(hostile, uint64_t(1) << 32);
    pipr_filters::detail::put_uvar(hostile, 2);
    pipr_filters::detail::put_uvar(hostile, 16);
    pipr_filters::detail::put_uvar(hostile, 0);
    pipr_filters::detail::put_uvar(hostile, 1);
    const std::vector<uint8_t> meta = pipr_filters::detail::make_envelope(
        uint64_t(1) << 32, {{pipr_filters::detail::OP_AUDIO_V3, hostile}});
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = pipr_filters::invert(nullptr, 0, meta.data(), meta.size(), out);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(!ok && ms < 20.0, "audio v3 huge-length metadata rejected before allocation");
}

static std::string make_mixed_hex(size_t bytes, uint64_t seed) {
    static constexpr char hexchars[] = "0123456789abcdef";
    Rng rng(seed);
    std::string s;
    s.reserve(bytes * 2);
    for (size_t i = 0; i < bytes; ++i) {
        const unsigned v = rng.u32() & 255;
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned nib = half ? (v & 15) : (v >> 4);
            char c = hexchars[nib];
            if (nib >= 10 && (rng.next() & 1)) c = (char)(c - 'a' + 'A');
            s.push_back(c);
        }
    }
    return s;
}

static void test_hex_filter() {
    const std::string h1 = make_mixed_hex(240, 9911);
    const std::string h2 = make_mixed_hex(180, 9922);
    std::string text = "2026-11-27T10:00:00Z cert sha256=" + h1 +
                       "\n<packet encoding=\"hex\" value=\"" + h2 + "\"/>\n";
    const std::vector<uint8_t> doc(text.begin(), text.end());
    pipr_filters::ApplyResult r = pipr_filters::apply(doc);
    std::vector<uint8_t> out;
    CHECK(r.active() && pipr_filters::invert(r.data, r.metadata, out) && out == doc,
          "hex mixed-case log/xml bit-exact");
    CHECK(r.stats.hex_spans == 2 && r.stats.hex_encoded_bytes == h1.size() + h2.size() &&
          r.stats.hex_decoded_bytes == h1.size() / 2 + h2.size() / 2,
          "hex filter stats");
    CHECK(r.data.size() + h1.size() / 2 + h2.size() / 2 == doc.size(),
          "hex transform halves encoded spans");

    const std::string odd = "xx" + make_mixed_hex(128, 7).substr(0, 255) + "yy";
    pipr_filters::ApplyResult ro = pipr_filters::apply(std::vector<uint8_t>(odd.begin(), odd.end()));
    CHECK(ro.stats.hex_spans == 0, "odd-length hex rejected");
    const std::string shrt = make_mixed_hex(100, 8);
    pipr_filters::ApplyResult rs = pipr_filters::apply(std::vector<uint8_t>(shrt.begin(), shrt.end()));
    CHECK(rs.stats.hex_spans == 0, "short hex rejected");
    std::string broken = h1;
    broken[240] = 'g';
    pipr_filters::ApplyResult rg = pipr_filters::apply(std::vector<uint8_t>(broken.begin(), broken.end()));
    CHECK(rg.stats.hex_spans == 0, "non-hex byte splits span");

    Rng rng(0x5e1f);
    for (int t = 0; t < 300; ++t) {
        std::vector<uint8_t> data = r.data, meta = r.metadata;
        if (!meta.empty()) meta[rng.below(meta.size())] ^= (uint8_t)rng.next();
        if ((rng.next() & 3) == 0 && !meta.empty()) meta.resize(rng.below(meta.size() + 1));
        if ((rng.next() & 7) == 0 && !data.empty()) data.resize(rng.below(data.size() + 1));
        (void)pipr_filters::invert(data.data(), data.size(), meta.data(), meta.size(), out);
    }

    std::vector<uint8_t> payload;
    pipr_filters::detail::put_uvar(payload, uint64_t(1) << 30);
    pipr_filters::detail::put_uvar(payload, 1);
    pipr_filters::detail::put_uvar(payload, 0);
    pipr_filters::detail::put_uvar(payload, uint64_t(1) << 30);
    pipr_filters::detail::put_uvar(payload, uint64_t(1) << 29);
    pipr_filters::detail::put_uvar(payload, uint64_t(1) << 27);
    const std::vector<uint8_t> meta = pipr_filters::detail::make_envelope(
        uint64_t(1) << 30, {{pipr_filters::detail::OP_HEX, payload}});
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = pipr_filters::invert(nullptr, 0, meta.data(), meta.size(), out);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(!ok && ms < 20.0, "hex allocation bomb rejected before allocation");
}

static std::vector<uint8_t> make_bmp_v5(unsigned bpp, unsigned width, unsigned height) {
    const unsigned channels = bpp == 8 ? 1 : bpp / 8;
    const unsigned stride = ((width * bpp + 31) / 32) * 4;
    const uint32_t palette_bytes = bpp == 8 ? 1024 : 0;
    const uint32_t pixoff = 54 + palette_bytes;
    const uint32_t pixels_len = stride * height;
    std::vector<uint8_t> v(pixoff + pixels_len, 0);
    v[0] = 'B'; v[1] = 'M';
    put32(v, 2, (uint32_t)v.size());
    put32(v, 10, pixoff);
    put32(v, 14, 40);
    put32(v, 18, width);
    put32(v, 22, height);
    put16(v, 26, 1);
    put16(v, 28, (uint16_t)bpp);
    put32(v, 30, 0);
    put32(v, 34, pixels_len);
    if (bpp == 8) {
        put32(v, 46, 256);
        for (unsigned i = 0; i < 256; ++i) {
            v[54 + i * 4] = (uint8_t)i;
            v[54 + i * 4 + 1] = (uint8_t)i;
            v[54 + i * 4 + 2] = (uint8_t)i;
        }
    }
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            size_t q = pixoff + y * stride + x * channels;
            if (bpp == 8) {
                v[q] = (uint8_t)((x * 3 + y * 5) & 255);
            } else {
                v[q] = (uint8_t)(x + y * 2);
                v[q + 1] = (uint8_t)(x * 2 + y);
                v[q + 2] = (uint8_t)(x * 3 + y * 3);
                if (channels == 4) v[q + 3] = (uint8_t)(160 + ((x + y) & 63));
            }
        }
        for (unsigned z = width * channels; z < stride; ++z) v[pixoff + y * stride + z] = (uint8_t)(0x30 + z + y);
    }
    return v;
}

static void tiff_put16(std::vector<uint8_t> &v, size_t off, uint16_t x, bool little) {
    if (little) put16(v, off, x);
    else putbe16(v, off, x);
}
static void tiff_put32(std::vector<uint8_t> &v, size_t off, uint32_t x, bool little) {
    if (little) put32(v, off, x);
    else putbe32(v, off, x);
}

static std::vector<uint8_t> make_tiff_v5(unsigned width, unsigned height, unsigned channels, bool little) {
    const uint16_t entries = 10;
    const size_t ifd = 8;
    const size_t after_ifd = ifd + 2 + entries * 12 + 4;
    const size_t bits_off = after_ifd;
    const size_t bits_bytes = channels == 1 ? 0 : channels * 2;
    const size_t offsets_off = bits_off + bits_bytes;
    const size_t counts_off = offsets_off + 16;
    const size_t data_start = counts_off + 16;
    const unsigned rows0 = (height + 1) / 2;
    const unsigned rows1 = height - rows0;
    const size_t rowbytes = width * channels;
    const size_t len0 = rows0 * rowbytes;
    const size_t len1 = rows1 * rowbytes;
    std::vector<uint8_t> v(data_start + len0 + len1, 0);
    if (little) {
        v[0] = 'I'; v[1] = 'I'; v[2] = 42; v[3] = 0;
    } else {
        v[0] = 'M'; v[1] = 'M'; v[2] = 0; v[3] = 42;
    }
    tiff_put32(v, 4, (uint32_t)ifd, little);
    tiff_put16(v, ifd, entries, little);
    auto entry = [&](unsigned idx, uint16_t tag, uint16_t type, uint32_t count, uint32_t value) {
        const size_t e = ifd + 2 + idx * 12;
        tiff_put16(v, e, tag, little);
        tiff_put16(v, e + 2, type, little);
        tiff_put32(v, e + 4, count, little);
        if (type == 3 && count == 1) {
            tiff_put16(v, e + 8, (uint16_t)value, little);
            tiff_put16(v, e + 10, 0, little);
        } else {
            tiff_put32(v, e + 8, value, little);
        }
    };
    entry(0, 256, 4, 1, width);
    entry(1, 257, 4, 1, height);
    entry(2, 258, 3, channels, channels == 1 ? 8 : (uint32_t)bits_off);
    entry(3, 259, 3, 1, 1);
    entry(4, 262, 3, 1, channels == 1 ? 1 : 2);
    entry(5, 273, 4, 2, (uint32_t)offsets_off);
    entry(6, 277, 3, 1, channels);
    entry(7, 278, 4, 1, rows0);
    entry(8, 279, 4, 2, (uint32_t)counts_off);
    entry(9, 284, 3, 1, 1);
    if (channels != 1) {
        for (unsigned i = 0; i < channels; ++i) tiff_put16(v, bits_off + i * 2, 8, little);
    }
    tiff_put32(v, offsets_off, (uint32_t)data_start, little);
    tiff_put32(v, offsets_off + 4, (uint32_t)(data_start + len0), little);
    tiff_put32(v, counts_off, (uint32_t)len0, little);
    tiff_put32(v, counts_off + 4, (uint32_t)len1, little);
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            size_t q = data_start + y * rowbytes + x * channels;
            if (channels == 1) {
                v[q] = (uint8_t)(x * 5 + y * 2);
            } else {
                v[q] = (uint8_t)(x * 2 + y);
                v[q + 1] = (uint8_t)(x + y * 3);
                v[q + 2] = (uint8_t)(x * 4 + y * 2);
                if (channels == 4) v[q + 3] = (uint8_t)(200 + ((x * y) & 31));
            }
        }
    }
    return v;
}

static void test_bmp_tiff_raw2_filter() {
    const std::vector<std::pair<std::string, std::vector<uint8_t>>> fixtures = {
        {"bmp24", make_bmp_v5(24, 117, 89)},
        {"bmp32", make_bmp_v5(32, 113, 91)},
        {"bmp8gray", make_bmp_v5(8, 121, 93)},
        {"tiff little rgb", make_tiff_v5(67, 45, 3, true)},
        {"tiff big rgba", make_tiff_v5(61, 43, 4, false)},
        {"tiff little gray", make_tiff_v5(71, 39, 1, true)}
    };
    std::vector<uint8_t> out;
    for (const auto &fixture : fixtures) {
        pipr_filters::ApplyResult r = pipr_filters::apply(fixture.second);
        CHECK(r.active() && r.stats.raw_image2_items == 1 && r.stats.raw_image2_bytes != 0,
              fixture.first.c_str());
        CHECK(pipr_filters::invert(r.data, r.metadata, out) && out == fixture.second,
              "raw image v2 bit-exact roundtrip");
        CHECK(r.data.size() == fixture.second.size(), "raw image v2 span-local shape");
    }

    std::vector<uint8_t> embedded;
    for (int i = 0; i < 197; ++i) embedded.push_back((uint8_t)i);
    const std::vector<uint8_t> bmp = make_bmp_v5(24, 83, 61);
    embedded.insert(embedded.end(), bmp.begin(), bmp.end());
    for (int i = 0; i < 151; ++i) embedded.push_back((uint8_t)(i * 3));
    pipr_filters::ApplyResult re = pipr_filters::apply(embedded);
    CHECK(re.stats.raw_image2_items == 1 && pipr_filters::invert(re.data, re.metadata, out) && out == embedded,
          "embedded bmp scan bit-exact");

    std::vector<uint8_t> bad = make_bmp_v5(24, 40, 30);
    put32(bad, 30, 1);
    pipr_filters::ApplyResult rb = pipr_filters::apply(bad);
    CHECK(rb.stats.raw_image2_items == 0, "compressed BMP rejected");
    bad = make_bmp_v5(8, 40, 30);
    bad[54] = 7;
    rb = pipr_filters::apply(bad);
    CHECK(rb.stats.raw_image2_items == 0, "non-grayscale BMP palette rejected");
    bad = make_tiff_v5(40, 30, 3, true);
    bad[8 + 2 + 3 * 12 + 8] = 6;
    rb = pipr_filters::apply(bad);
    CHECK(rb.stats.raw_image2_items == 0, "compressed TIFF rejected");

    pipr_filters::ApplyResult seed = pipr_filters::apply(make_tiff_v5(51, 41, 3, true));
    CHECK(seed.active(), "raw2 metadata fuzz seed");
    Rng rng(0x2b9f11);
    for (int t = 0; t < 320; ++t) {
        std::vector<uint8_t> data = seed.data, meta = seed.metadata;
        if (!meta.empty()) meta[rng.below(meta.size())] ^= (uint8_t)rng.next();
        if ((rng.next() & 3) == 0 && !meta.empty()) meta.resize(rng.below(meta.size() + 1));
        (void)pipr_filters::invert(data.data(), data.size(), meta.data(), meta.size(), out);
    }

    std::vector<uint8_t> payload;
    pipr_filters::detail::put_uvar(payload, 1);
    pipr_filters::detail::put_uvar(payload, 0);
    pipr_filters::detail::put_uvar(payload, uint64_t(1) << 32);
    pipr_filters::detail::put_uvar(payload, 32768);
    pipr_filters::detail::put_uvar(payload, 32768);
    pipr_filters::detail::put_uvar(payload, 4);
    pipr_filters::detail::put_uvar(payload, 8);
    pipr_filters::detail::put_uvar(payload, pipr_filters::detail::RAW_FORMAT_BMP);
    pipr_filters::detail::put_uvar(payload, pipr_filters::detail::RAW_PRED_MED);
    pipr_filters::detail::put_uvar(payload, 131072);
    pipr_filters::detail::put_uvar(payload, 0);
    const std::vector<uint8_t> meta = pipr_filters::detail::make_envelope(
        uint64_t(1) << 32, {{pipr_filters::detail::OP_RAW_IMAGE2, payload}});
    const bool ok = pipr_filters::invert(nullptr, 0, meta.data(), meta.size(), out);
    CHECK(!ok, "raw2 impossible geometry/allocation bomb rejected");
}

static void test_pdf_flate_canonical_mode() {
    const std::vector<uint8_t> payload = make_pdf_flate_payload(140);
    const std::vector<uint8_t> z9 = make_canonical_pdf_zlib(payload, 9, 8);
    CHECK(z9.size() > 2 && ((z9[2] >> 1) & 3) == 2,
          "canonical PDF fixture uses dynamic Huffman");

    unsigned canonical_roundtrips = 0;
    for (int level = 1; level <= 9; ++level) {
        for (int mem_level = 8; mem_level <= 9; ++mem_level) {
            const std::vector<uint8_t> z = make_canonical_pdf_zlib(payload, level, mem_level);
            const std::vector<uint8_t> pdf = make_pdf_stream_document(z, false, false, false);
            pipr_pdf_flate::UnwrapResult uw = pipr_pdf_flate::unwrap_pdf(pdf);
            CHECK(uw.ok, "canonical preset PDF unwraps");
            if (!uw.ok) continue;
            CHECK(uw.stats.metadata_bytes == 2, "canonical preset metadata is two bytes");
            pipr_pdf_flate::RewrapResult rw = pipr_pdf_flate::rewrap_pdf(uw.data);
            CHECK(rw.ok && rw.data == pdf, "canonical preset PDF bit-exact roundtrip");
            if (uw.stats.metadata_bytes == 2 && rw.ok && rw.data == pdf) ++canonical_roundtrips;
        }
    }
    CHECK(canonical_roundtrips == 18, "all zlib level/memLevel canonical presets roundtrip");

    for (unsigned variant = 0; variant < 2; ++variant) {
        const uint32_t token_limit = variant == 0 ? 4096u : 32768u;
        const uint8_t expected_preset = variant == 0 ? 18 : 19;
        const size_t payload_size = variant == 0 ? 6000 : 40000;
        const std::vector<uint8_t> randomish = make_pdf_randomish_payload(payload_size);
        const std::vector<uint8_t> zsplit = make_canonical_pdf_zlib(randomish, 6, 8, token_limit);
        const std::vector<uint8_t> split_pdf = make_pdf_stream_document(zsplit, false, false, false);
        pipr_pdf_flate::UnwrapResult xuw = pipr_pdf_flate::unwrap_pdf(split_pdf);
        PdfuTestLayout split_layout;
        CHECK(xuw.ok && xuw.stats.metadata_bytes == 2 &&
              parse_pdfu_one_stream_test(xuw.data, split_layout) &&
              split_layout.metadata_size == 2 &&
              xuw.data[split_layout.metadata_pos + 1] == expected_preset,
              "extended canonical token-split preset recognized");
        pipr_pdf_flate::RewrapResult xrw = xuw.ok ? pipr_pdf_flate::rewrap_pdf(xuw.data) : pipr_pdf_flate::RewrapResult{};
        CHECK(xrw.ok && xrw.data == split_pdf,
              "extended canonical token-split preset bit-exact roundtrip");
    }

    const std::vector<uint8_t> canonical_pdf = make_pdf_stream_document(z9, false, false, false);
    pipr_filters::ApplyResult ar = pipr_filters::apply(canonical_pdf);
    std::vector<uint8_t> out;
    CHECK(ar.active() && ar.data.size() >= 4 && std::memcmp(ar.data.data(), "PDFU", 4) == 0,
          "OP_EMBED_FLATE activates on canonical PDF");
    CHECK(pipr_filters::invert(ar.data, ar.metadata, out) && out == canonical_pdf,
          "OP_EMBED_FLATE canonical PDF bit-exact inversion");

    const std::vector<uint8_t> z_indirect = make_canonical_pdf_zlib(make_pdf_flate_payload(72), 6, 9);
    const std::vector<uint8_t> indirect_pdf = make_pdf_stream_document(z_indirect, true, true, true);
    pipr_pdf_flate::UnwrapResult iuw = pipr_pdf_flate::unwrap_pdf(indirect_pdf);
    CHECK(iuw.ok && iuw.stats.metadata_bytes == 2,
          "indirect length/filter-array/CRLF canonical PDF unwraps compactly");
    pipr_pdf_flate::RewrapResult irw = iuw.ok ? pipr_pdf_flate::rewrap_pdf(iuw.data) : pipr_pdf_flate::RewrapResult{};
    CHECK(irw.ok && irw.data == indirect_pdf,
          "indirect length/filter-array/CRLF canonical PDF roundtrip");
    pipr_filters::ApplyResult iar = pipr_filters::apply(indirect_pdf);
    CHECK(iar.active() && pipr_filters::invert(iar.data, iar.metadata, out) && out == indirect_pdf,
          "OP_EMBED_FLATE indirect/array/CRLF bit-exact inversion");

    const std::vector<uint8_t> empty_z = make_canonical_pdf_zlib({}, 6, 8);
    const std::vector<uint8_t> empty_pdf = make_pdf_stream_document(empty_z, false, false, false);
    pipr_pdf_flate::UnwrapResult euw = pipr_pdf_flate::unwrap_pdf(empty_pdf);
    CHECK(euw.ok && euw.stats.metadata_bytes == 2,
          "empty canonical zlib stream uses preset metadata");
    pipr_pdf_flate::RewrapResult erw = euw.ok ? pipr_pdf_flate::rewrap_pdf(euw.data) : pipr_pdf_flate::RewrapResult{};
    CHECK(erw.ok && erw.data == empty_pdf,
          "empty canonical zlib stream bit-exact roundtrip");

    std::vector<uint8_t> small_window_z = make_canonical_pdf_zlib(make_pdf_flate_payload(1), 9, 8);
    small_window_z[0] = 0x18;
    uint8_t small_window_flg = (uint8_t)(small_window_z[1] & 0xc0u);
    const unsigned small_window_rem = ((unsigned)small_window_z[0] * 256u + small_window_flg) % 31u;
    if (small_window_rem) small_window_flg = (uint8_t)(small_window_flg + (31u - small_window_rem));
    small_window_z[1] = small_window_flg;
    const std::vector<uint8_t> small_window_pdf = make_pdf_stream_document(small_window_z, false, false, false);
    pipr_pdf_flate::UnwrapResult wuw = pipr_pdf_flate::unwrap_pdf(small_window_pdf);
    CHECK(wuw.ok && wuw.stats.metadata_bytes > 2,
          "small-window zlib CMF does not claim canonical 32KiB preset");
    pipr_pdf_flate::RewrapResult wrw = wuw.ok ? pipr_pdf_flate::rewrap_pdf(wuw.data) : pipr_pdf_flate::RewrapResult{};
    CHECK(wrw.ok && wrw.data == small_window_pdf,
          "small-window zlib stream bit-exact fallback roundtrip");

    const std::vector<uint8_t> fallback_payload = make_pdf_flate_payload(48);
    const std::vector<uint8_t> fixed_z = make_fixed_literal_pdf_zlib(fallback_payload);
    const std::vector<uint8_t> fixed_pdf = make_pdf_stream_document(fixed_z, false, false, false);
    pipr_pdf_flate::UnwrapResult fuw = pipr_pdf_flate::unwrap_pdf(fixed_pdf);
    CHECK(fuw.ok && fuw.stats.metadata_bytes > 2,
          "non-canonical fixed-Huffman stream falls back to exact metadata");
    pipr_pdf_flate::RewrapResult frw = fuw.ok ? pipr_pdf_flate::rewrap_pdf(fuw.data) : pipr_pdf_flate::RewrapResult{};
    CHECK(frw.ok && frw.data == fixed_pdf,
          "non-canonical fixed-Huffman stream bit-exact roundtrip");
    PdfuTestLayout fixed_layout;
    CHECK(fuw.ok && parse_pdfu_one_stream_test(fuw.data, fixed_layout) &&
          fixed_layout.metadata_size > 2 && fixed_layout.metadata_pos < fuw.data.size() &&
          fuw.data[fixed_layout.metadata_pos] != 0,
          "fixed-Huffman fallback uses legacy exact-token metadata");

    const std::vector<uint8_t> stored_z = make_stored_pdf_zlib(fallback_payload);
    const std::vector<uint8_t> stored_pdf = make_pdf_stream_document(stored_z, false, false, false);
    pipr_pdf_flate::UnwrapResult suw = pipr_pdf_flate::unwrap_pdf(stored_pdf);
    CHECK(suw.ok && suw.stats.metadata_bytes > 2,
          "stored level-zero-style stream falls back to exact metadata");
    pipr_pdf_flate::RewrapResult srw = suw.ok ? pipr_pdf_flate::rewrap_pdf(suw.data) : pipr_pdf_flate::RewrapResult{};
    CHECK(srw.ok && srw.data == stored_pdf,
          "stored level-zero-style stream bit-exact roundtrip");

    pipr_pdf_flate::UnwrapResult cuw = pipr_pdf_flate::unwrap_pdf(canonical_pdf);
    PdfuTestLayout layout;
    CHECK(cuw.ok && parse_pdfu_one_stream_test(cuw.data, layout) && layout.metadata_size == 2,
          "canonical PDFU layout exposes two-byte preset metadata");
    if (cuw.ok && layout.metadata_size == 2) {
        pipr_pdf_flate::RewrapResult pristine = pipr_pdf_flate::rewrap_pdf(cuw.data);
        CHECK(pristine.ok && pristine.data == canonical_pdf,
              "uncorrupted canonical PDFU accepted");
        for (unsigned kind = 0; kind < 11; ++kind) {
            std::vector<uint8_t> bad = cuw.data;
            if (kind == 0) {
                bad[4] ^= 1;
            } else if (kind == 1) {
                bad[layout.metadata_pos + 1] = 0xff;
            } else if (kind == 2) {
                bad[layout.crc_pos] ^= 1;
            } else if (kind == 3) {
                bad[layout.payload_pos] ^= 1;
            } else if (kind == 4) {
                bad[layout.cmf_pos] ^= 1;
            } else if (kind == 5) {
                bad[layout.flg_pos] ^= 1;
            } else if (kind == 6) {
                bad[layout.metadata_size_pos] = 3;
            } else if (kind == 7) {
                bad.pop_back();
            } else if (kind == 8) {
                bad.push_back(0);
            } else if (kind == 9) {
                bad[layout.metadata_pos] = 1;
            } else {
                bad[layout.metadata_pos + 1] = 10;
            }
            pipr_pdf_flate::RewrapResult br = pipr_pdf_flate::rewrap_pdf(bad);
            CHECK(!br.ok, "corrupted canonical PDFU rejected");
        }

        pipr_pdf_flate::Options small_canonical;
        small_canonical.max_canonical_payload_size = 16;
        pipr_pdf_flate::UnwrapResult limited = pipr_pdf_flate::unwrap_pdf(canonical_pdf, small_canonical);
        CHECK(limited.ok && limited.stats.metadata_bytes > 2,
              "canonical payload bound falls back to exact metadata on unwrap");
        pipr_pdf_flate::RewrapResult limited_rw = limited.ok ? pipr_pdf_flate::rewrap_pdf(limited.data, small_canonical) : pipr_pdf_flate::RewrapResult{};
        CHECK(limited_rw.ok && limited_rw.data == canonical_pdf,
              "canonical payload bound exact fallback roundtrip");
        CHECK(!pipr_pdf_flate::rewrap_pdf(cuw.data, small_canonical).ok,
              "canonical payload bound enforced on hostile rewrap");
    }

    if (fuw.ok && parse_pdfu_one_stream_test(fuw.data, fixed_layout)) {
        std::vector<uint8_t> bad = fuw.data;
        bad[fixed_layout.metadata_pos] = 0;
        CHECK(!pipr_pdf_flate::rewrap_pdf(bad).ok,
              "corrupted exact-token PDFU block count rejected");
        bad = fuw.data;
        bad[fixed_layout.crc_pos] ^= 1;
        CHECK(!pipr_pdf_flate::rewrap_pdf(bad).ok,
              "corrupted exact-token PDFU compressed CRC rejected");
    }
}

static void test_pdf_flate_canonical_fuzz() {
    const std::vector<uint8_t> payload = make_pdf_flate_payload(28);
    const std::vector<uint8_t> z = make_canonical_pdf_zlib(payload, 9, 8);
    const std::vector<uint8_t> pdf = make_pdf_stream_document(z, false, false, false);
    pipr_pdf_flate::UnwrapResult seed = pipr_pdf_flate::unwrap_pdf(pdf);
    CHECK(seed.ok && seed.stats.metadata_bytes == 2, "canonical hostile-fuzz seed");
    if (!seed.ok) return;

    Rng rng(0xcafe13d2);
    unsigned accepted_unwrap = 0;
    unsigned accepted_rewrap = 0;
    constexpr unsigned iterations = 5200;
    for (unsigned t = 0; t < iterations; ++t) {
        const bool pdf_side = (t & 1u) == 0;
        std::vector<uint8_t> x = pdf_side ? pdf : seed.data;
        const unsigned kind = (unsigned)rng.below(5);
        if (kind == 0 && !x.empty()) {
            x.resize(rng.below(x.size() + 1));
        } else if (kind == 1 && !x.empty()) {
            const unsigned mutations = 1 + (unsigned)rng.below(4);
            for (unsigned k = 0; k < mutations && !x.empty(); ++k) {
                x[rng.below(x.size())] ^= (uint8_t)(1u << (rng.next() & 7u));
            }
        } else if (kind == 2) {
            const size_t pos = rng.below(x.size() + 1);
            const unsigned count = 1 + (unsigned)rng.below(17);
            for (unsigned k = 0; k < count; ++k) {
                x.insert(x.begin() + (ptrdiff_t)pos, (uint8_t)rng.next());
            }
        } else if (kind == 3 && !x.empty()) {
            const size_t pos = rng.below(x.size());
            const size_t count = std::min<size_t>(8, x.size() - pos);
            for (size_t k = 0; k < count; ++k) x[pos + k] = (uint8_t)rng.next();
        } else if (!x.empty()) {
            x[rng.below(x.size())] = 0xff;
        }

        if (pdf_side) {
            pipr_pdf_flate::UnwrapResult u = pipr_pdf_flate::unwrap_pdf(x);
            if (u.ok) {
                ++accepted_unwrap;
                pipr_pdf_flate::RewrapResult r = pipr_pdf_flate::rewrap_pdf(u.data);
                CHECK(r.ok && r.data == x, "hostile mutated accepted PDF roundtrips bit-exactly");
            }
        } else {
            pipr_pdf_flate::RewrapResult r = pipr_pdf_flate::rewrap_pdf(x);
            if (r.ok) ++accepted_rewrap;
        }
    }
    std::printf("pdf canonical hostile fuzz: iterations=%u accepted_unwrap=%u accepted_rewrap=%u\n",
                iterations, accepted_unwrap, accepted_rewrap);
}

static void test_pdf_flate_hardening() {
    const std::vector<uint8_t> jpeg = make_jpeg();
    std::vector<uint8_t> pdf = make_pdf_fixture(jpeg, jpeg);
    std::string text((const char *)pdf.data(), pdf.size());
    size_t pos = 0;
    for (;;) {
        pos = text.find("/DCTDecode", pos);
        if (pos == std::string::npos) break;
        text.replace(pos, 10, "/FlateDecode");
        pos += 12;
    }
    pdf.assign(text.begin(), text.end());
    pipr_filters::ApplyResult r = pipr_filters::apply(pdf);
    std::vector<uint8_t> out;
    CHECK(r.stats.embedded_jpeg_items == 0 && pipr_filters::invert(r.data, r.metadata, out) && out == pdf,
          "PDF FlateDecode streams excluded bit-exactly");

    std::vector<uint8_t> malformed = make_pdf_fixture(jpeg, jpeg);
    std::string mt((const char *)malformed.data(), malformed.size());
    pos = mt.find("/Length");
    if (pos != std::string::npos) {
        const size_t digit = mt.find_first_of("0123456789", pos + 7);
        if (digit != std::string::npos) mt[digit] = 'R';
    }
    malformed.assign(mt.begin(), mt.end());
    pipr_filters::ApplyResult rm = pipr_filters::apply(malformed);
    CHECK(rm.stats.embedded_jpeg_items < 2 && pipr_filters::invert(rm.data, rm.metadata, out) && out == malformed,
          "PDF malformed indirect length remains safe bit-exact");
}

static void test_raw_image_filter() {
    const std::vector<std::pair<std::string, std::vector<uint8_t>>> fixtures = {
        {"ppm comments", make_ppm()},
        {"pgm8 comments", make_pgm8()},
        {"pgm16", make_pgm16()},
        {"tga24", make_tga()},
        {"tga32 footer", make_tga32()},
        {"tga24 colormap", make_tga24_colormap()},
        {"tga gray", make_tga_gray()}
    };
    for (const auto &fixture : fixtures) {
        pipr_filters::ApplyResult r = pipr_filters::apply(fixture.second);
        std::vector<uint8_t> out;
        CHECK(r.active() && r.stats.raw_image_items == 1 && r.stats.raw_image_bytes != 0,
              "raw image filter activation");
        CHECK(pipr_filters::invert(r.data, r.metadata, out) && out == fixture.second,
              "raw image bit-exact roundtrip");
        CHECK(r.data.size() == fixture.second.size(), "raw image transform is span-local");
    }

    const std::string evil_text = "P6 65535 65535 255\n";
    const std::vector<uint8_t> evil(evil_text.begin(), evil_text.end());
    const auto t0 = std::chrono::steady_clock::now();
    pipr_filters::ApplyResult bad = pipr_filters::apply(evil);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<uint8_t> out;
    CHECK(bad.stats.raw_image_items == 0 && pipr_filters::invert(bad.data, bad.metadata, out) && out == evil,
          "raw image dimension bomb rejected bit-exactly");
    CHECK(ms < 20.0, "raw image dimension bomb rejected quickly");

    pipr_filters::ApplyResult valid = pipr_filters::apply(make_tga32());
    CHECK(valid.active(), "raw image metadata-fuzz seed active");
    Rng rng(0x51a6b123);
    for (int t = 0; t < 420; ++t) {
        std::vector<uint8_t> data = valid.data;
        std::vector<uint8_t> meta = valid.metadata;
        if (!data.empty() && (rng.next() & 1)) data[rng.below(data.size())] ^= (uint8_t)rng.next();
        if (!meta.empty()) meta[rng.below(meta.size())] ^= (uint8_t)rng.next();
        if ((rng.next() & 7) == 0 && !meta.empty()) meta.resize(rng.below(meta.size() + 1));
        (void)pipr_filters::invert(data.data(), data.size(), meta.data(), meta.size(), out);
    }
}

static void test_embedded_jpeg_filter() {
    const std::vector<uint8_t> jpeg = make_jpeg();
    CHECK(jpeg.size() >= 4096, "embedded JPEG fixture meets span floor");
    const std::vector<uint8_t> pdf = make_pdf_fixture(jpeg, jpeg);
    pipr_filters::ApplyResult rp = pipr_filters::apply(pdf);
    std::vector<uint8_t> out;
    CHECK(rp.active() && rp.stats.embedded_jpeg_items == 2 &&
          rp.stats.embedded_jpeg_bytes == jpeg.size() * 2 && rp.stats.jpeg_items == 0,
          "PDF embedded JPEG activation and stats");
    CHECK(pipr_filters::invert(rp.data, rp.metadata, out) && out == pdf,
          "PDF embedded JPEG bit-exact roundtrip");
    CHECK(rp.data.size() + jpeg.size() * 2 == pdf.size(),
          "PDF non-JPEG bytes remain contiguous");

    const std::vector<uint8_t> tar = make_tar_fixture(jpeg, jpeg);
    pipr_filters::ApplyResult rt = pipr_filters::apply(tar);
    CHECK(rt.active() && rt.stats.embedded_jpeg_items == 2 &&
          rt.stats.embedded_jpeg_bytes == jpeg.size() * 2 && rt.stats.jpeg_items == 0,
          "TAR embedded JPEG activation and stats");
    CHECK(pipr_filters::invert(rt.data, rt.metadata, out) && out == tar,
          "TAR embedded JPEG bit-exact roundtrip");

    static const uint8_t bomb[] = {
        0xff,0xd8,0xff,0xc4,0x00,0x26,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x10,0x01,0x00,0x00,0x00,0x00,0x00,0x00,
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xff,0xc0,0x00,0x0b,0x08,0x40,
        0x00,0x40,0x00,0x01,0x01,0x11,0x00,0xff,0xda,0x00,0x08,0x01,0x01,0x00,0x00,0x3f,
        0x00
    };
    std::vector<uint8_t> fake_pdf;
    const std::string pre = "%PDF-1.7\n1 0 obj\n<< /Length 65 >>\nstream\n";
    fake_pdf.insert(fake_pdf.end(), pre.begin(), pre.end());
    fake_pdf.insert(fake_pdf.end(), bomb, bomb + sizeof(bomb));
    const std::string post = "\nendstream\nendobj\ntrailer\n<<>>\n%%EOF\n";
    fake_pdf.insert(fake_pdf.end(), post.begin(), post.end());
    const auto t0 = std::chrono::steady_clock::now();
    pipr_filters::ApplyResult rb = pipr_filters::apply(fake_pdf);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(rb.stats.embedded_jpeg_items == 0 && pipr_filters::invert(rb.data, rb.metadata, out) && out == fake_pdf,
          "embedded 65-byte JPEG bomb rejected bit-exactly");
    CHECK(ms < 30.0, "embedded 65-byte JPEG bomb rejected quickly");

    pipr_filters::ApplyResult valid = pipr_filters::apply(pdf);
    CHECK(valid.active(), "embedded metadata-fuzz seed active");
    Rng rng(0xebeddad);
    for (int t = 0; t < 420; ++t) {
        std::vector<uint8_t> data = valid.data;
        std::vector<uint8_t> meta = valid.metadata;
        if (!data.empty() && (rng.next() & 1)) data[rng.below(data.size())] ^= (uint8_t)rng.next();
        if (!meta.empty()) meta[rng.below(meta.size())] ^= (uint8_t)rng.next();
        if ((rng.next() & 7) == 0 && !meta.empty()) meta.resize(rng.below(meta.size() + 1));
        if ((rng.next() & 7) == 0 && !data.empty()) data.resize(rng.below(data.size() + 1));
        (void)pipr_filters::invert(data.data(), data.size(), meta.data(), meta.size(), out);
    }

    for (int t = 0; t < 160; ++t) {
        std::vector<uint8_t> v = (t & 1) ? pdf : tar;
        if (!v.empty() && (rng.next() & 3) == 0) v.resize(rng.below(v.size() + 1));
        const unsigned mutations = 1 + (unsigned)rng.below(4);
        for (unsigned k = 0; k < mutations && !v.empty(); ++k) v[rng.below(v.size())] ^= (uint8_t)rng.next();
        pipr_filters::ApplyResult r = pipr_filters::apply(v);
        const bool ok = pipr_filters::invert(r.data, r.metadata, out);
        CHECK(ok && out == v, "embedded JPEG truncation/mutation fuzz roundtrip");
    }

    std::vector<uint8_t> badtar = tar;
    badtar[148] ^= 1;
    pipr_filters::ApplyResult rbadtar = pipr_filters::apply(badtar);
    CHECK(rbadtar.stats.embedded_jpeg_items == 0, "bad-checksum TAR rejected by embedded filter");
    std::vector<uint8_t> noeof;
    const std::string almost = "%PDF-1.7\nbody without eof marker\n";
    noeof.insert(noeof.end(), almost.begin(), almost.end());
    noeof.insert(noeof.end(), jpeg.begin(), jpeg.end());
    pipr_filters::ApplyResult rnoeof = pipr_filters::apply(noeof);
    CHECK(rnoeof.stats.embedded_jpeg_items == 0, "PDF without EOF rejected by embedded filter");

    std::vector<uint8_t> hostile_payload;
    pipr_filters::detail::put_uvar(hostile_payload, 1);
    pipr_filters::detail::put_uvar(hostile_payload, uint64_t(1) << 30);
    pipr_filters::detail::put_uvar(hostile_payload, 1);
    pipr_filters::detail::put_uvar(hostile_payload, 0);
    pipr_filters::detail::put_uvar(hostile_payload, uint64_t(1) << 30);
    pipr_filters::detail::put_uvar(hostile_payload, 1);
    hostile_payload.push_back(0);
    const std::vector<uint8_t> hostile_meta = pipr_filters::detail::make_envelope(
        uint64_t(1) << 30, {{pipr_filters::detail::OP_EMBED_JPEG, hostile_payload}});
    const auto hb0 = std::chrono::steady_clock::now();
    const bool hostile_ok = pipr_filters::detail::invert(nullptr, 0, hostile_meta.data(), hostile_meta.size(), out);
    const double hostile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hb0).count();
    CHECK(!hostile_ok && hostile_ms < 20.0, "embedded JPEG hostile expansion rejected before allocation");
}

static void test_jpeg_allocation_bomb() {
    static const uint8_t bomb[] = {
        0xff,0xd8,0xff,0xc4,0x00,0x26,0x00,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x10,0x01,0x00,0x00,0x00,0x00,0x00,0x00,
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xff,0xc0,0x00,0x0b,0x08,0x40,
        0x00,0x40,0x00,0x01,0x01,0x11,0x00,0xff,0xda,0x00,0x08,0x01,0x01,0x00,0x00,0x3f,
        0x00
    };
    std::vector<uint8_t> out;
    size_t consumed = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = pipr_jpeg::compress(bomb, sizeof(bomb), out, consumed);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(!ok, "jpeg 4m-block allocation bomb rejected");
    CHECK(ms < 20.0, "jpeg 4m-block allocation bomb rejected quickly");
    pipr_filters::ApplyResult fr = pipr_filters::apply(std::vector<uint8_t>(bomb, bomb + sizeof(bomb)));
    std::vector<uint8_t> inv;
    CHECK(pipr_filters::invert(fr.data, fr.metadata, inv), "jpeg bomb filter inversion well-formed");
    CHECK(inv == std::vector<uint8_t>(bomb, bomb + sizeof(bomb)), "jpeg bomb filter fallback bit-exact");
}


static void gif_le16(std::vector<uint8_t> &v, uint16_t x) {
    v.push_back((uint8_t)x); v.push_back((uint8_t)(x >> 8));
}
static std::vector<uint8_t> make_gif_fixture(unsigned w, unsigned h, bool interlaced) {
    std::vector<uint8_t> raster((size_t)w * h);
    for (unsigned y = 0; y < h; ++y) for (unsigned x = 0; x < w; ++x)
        raster[(size_t)y*w+x] = (uint8_t)(((x/5)*7+(y/3)*13+((x/11)==(y/7)?3:0))&63);
    std::vector<uint8_t> storage = raster;
    if (interlaced && h > 1) {
        std::vector<uint32_t> order; pipr_gif::interlace_rows(h, order);
        for (uint32_t k = 0; k < h; ++k)
            std::memcpy(storage.data()+(size_t)k*w, raster.data()+(size_t)order[k]*w, w);
    }
    std::vector<uint8_t> lzw, v;
    pipr_gif::lzw_encode(storage.data(), storage.size(), 8, true, 0, lzw);
    v.insert(v.end(), {'G','I','F','8','9','a'});
    gif_le16(v,(uint16_t)w); gif_le16(v,(uint16_t)h);
    v.insert(v.end(), {0x87,0,0});
    for (unsigned i=0;i<256;++i) {
        v.push_back((uint8_t)(i*5+20)); v.push_back((uint8_t)(i*11+40)); v.push_back((uint8_t)(i*17+80));
    }
    v.push_back(0x2c); gif_le16(v,0); gif_le16(v,0); gif_le16(v,(uint16_t)w); gif_le16(v,(uint16_t)h);
    v.push_back(interlaced?0x40:0); v.push_back(8);
    for (size_t pos=0;pos<lzw.size();) {
        const size_t n=std::min<size_t>(255,lzw.size()-pos); v.push_back((uint8_t)n);
        v.insert(v.end(),lzw.begin()+(ptrdiff_t)pos,lzw.begin()+(ptrdiff_t)(pos+n)); pos+=n;
    }
    v.push_back(0); v.push_back(0x3b); return v;
}
static void test_gif_filter() {
    const std::vector<std::pair<std::string,std::vector<uint8_t>>> fixtures={
        {"gif raster",make_gif_fixture(43,31,false)}, {"gif interlaced",make_gif_fixture(37,29,true)},
        {"gif edge",make_gif_fixture(1,1,false)} };
    std::vector<uint8_t> out;
    for (const auto &f:fixtures) {
        pipr_filters::ApplyResult r=pipr_filters::apply(f.second);
        CHECK(r.active()&&r.stats.gif_items==1&&r.stats.gif_pixels!=0,f.first.c_str());
        CHECK(pipr_filters::invert(r.data,r.metadata,out)&&out==f.second,"gif bit-exact roundtrip");
    }
    for (unsigned mode=0;mode<4;++mode) {
        Rng rng(0x611f+mode); std::vector<uint8_t> plane(29*23),coded,inv;
        for (size_t i=0;i<plane.size();++i) plane[i]=(uint8_t)((rng.u32()%17)+(i%3==0?40:0));
        CHECK(pipr_filters::detail::gif_spatial_forward(plane.data(),29,23,mode,coded),"gif spatial forward");
        CHECK(pipr_filters::detail::gif_spatial_inverse(coded.data(),29,23,mode,inv)&&inv==plane,"gif spatial inverse");
    }
    std::vector<uint8_t> bad=fixtures[0].second; bad[0]^=0x20;
    pipr_filters::ApplyResult rb=pipr_filters::apply(bad);
    CHECK(rb.stats.gif_items==0&&pipr_filters::invert(rb.data,rb.metadata,out)&&out==bad,"corrupt gif exact fallback");
    for (unsigned len=0;len<96;len+=7) {
        std::vector<uint8_t> tr(fixtures[0].second.begin(),fixtures[0].second.begin()+std::min(len,(unsigned)fixtures[0].second.size()));
        pipr_filters::ApplyResult rt=pipr_filters::apply(tr);
        CHECK(pipr_filters::invert(rt.data,rt.metadata,out)&&out==tr,"truncated gif exact fallback");
    }
    pipr_filters::ApplyResult seed=pipr_filters::apply(fixtures[1].second); CHECK(seed.active(),"gif fuzz seed active");
    Rng rng(0x6166);
    for (int t=0;t<360;++t) {
        std::vector<uint8_t> data=seed.data,meta=seed.metadata;
        if(!meta.empty())meta[rng.below(meta.size())]^=(uint8_t)rng.next();
        if((rng.next()&3)==0&&!meta.empty())meta.resize(rng.below(meta.size()+1));
        if((rng.next()&7)==0&&!data.empty())data.resize(rng.below(data.size()+1));
        (void)pipr_filters::invert(data.data(),data.size(),meta.data(),meta.size(),out);
    }
    for (int t=0;t<220;++t) {
        std::vector<uint8_t> v=fixtures[rng.below(fixtures.size())].second;
        for(unsigned k=0,nm=1+(unsigned)rng.below(5);k<nm&&!v.empty();++k)v[rng.below(v.size())]^=(uint8_t)rng.next();
        if((rng.next()&3)==0&&!v.empty())v.resize(rng.below(v.size()+1));
        pipr_filters::ApplyResult r=pipr_filters::apply(v);
        CHECK(pipr_filters::invert(r.data,r.metadata,out)&&out==v,"hostile gif mutation roundtrip");
    }
    std::vector<uint8_t> payload;
    const uint64_t gif_bomb_shape[] = {1ull, uint64_t(1) << 32, 0ull, 0ull, 1ull, 0ull, 0ull};
    for (uint64_t x : gif_bomb_shape) pipr_filters::detail::put_uvar(payload, x);
    const std::vector<uint8_t> meta=pipr_filters::detail::make_envelope(uint64_t(1)<<32,{{pipr_filters::detail::OP_GIF,payload}});
    const auto t0=std::chrono::steady_clock::now();
    const bool ok=pipr_filters::invert(nullptr,0,meta.data(),meta.size(),out);
    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
    CHECK(!ok&&ms<20.0,"gif allocation bomb rejected before allocation");
}
static void test_raw_color_transforms() {
    Rng rng(0xc010c); bool exact=true;
    for(unsigned t=0;t<200000;++t){
        const uint8_t r=(uint8_t)rng.u32(),g=(uint8_t)rng.u32(),b=(uint8_t)rng.u32();
        for(uint64_t color:{0ull,1ull,2ull}){uint8_t c0,c1,c2,rr,gg,bb;
            pipr_filters::detail::raw_color_forward_px(r,g,b,color,c0,c1,c2);
            pipr_filters::detail::raw_color_inverse_px(c0,c1,c2,color,rr,gg,bb);
            exact&=rr==r&&gg==g&&bb==b;}
    }
    CHECK(exact,"rgb/subgreen/ycocg-r color bijection");
    const unsigned w=37,h=29;
    for(unsigned channels:{3u,4u}){
        std::vector<uint8_t> pix((size_t)w*h*channels); Rng prng(0x1234+channels);
        for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){const size_t q=((size_t)y*w+x)*channels;
            pix[q]=(uint8_t)(x*2+y+(prng.u32()&7));pix[q+1]=(uint8_t)(x+y*3+(prng.u32()&3));
            pix[q+2]=(uint8_t)(x*4+y*2+(prng.u32()&15));if(channels==4)pix[q+3]=(uint8_t)(128+((x*y)&63));}
        for(uint64_t color:{0ull,1ull,2ull}){
            const uint64_t mode=pipr_filters::detail::raw_make_mode(color);std::vector<uint8_t> coded,inv;
            CHECK(pipr_filters::detail::raw_image_forward_core_ex(pix.data(),pix.size(),w,h,channels,8,pipr_filters::detail::RAW_FORMAT_TIFF,mode,coded,true),"raw color forward");
            CHECK(pipr_filters::detail::raw_image_inverse_core_ex(coded.data(),coded.size(),w,h,channels,8,pipr_filters::detail::RAW_FORMAT_TIFF,mode,inv,true)&&inv==pix,"raw color inverse");
        }
    }
    std::vector<uint8_t> topdown=make_bmp_v5(24,41,35);put32(topdown,22,(uint32_t)(int32_t)-35);
    pipr_filters::ApplyResult r=pipr_filters::apply(topdown);std::vector<uint8_t> out;
    CHECK(r.active()&&pipr_filters::invert(r.data,r.metadata,out)&&out==topdown,"top-down BMP bit-exact");
}
static void test_audio_edge_cases() {
    for(unsigned bits:{16u,24u})for(unsigned channels:{1u,2u}){
        const unsigned bytes=bits/8;std::vector<uint8_t> pcm((size_t)channels*bytes*2000,0);
        std::vector<pipr_filters::detail::AudioV3BlockParams> blocks;std::vector<uint8_t> coded,inv;
        CHECK(pipr_filters::detail::audio_v3_forward_core_verified(pcm.data(),pcm.size(),channels,bits,0,blocks,coded),"silent pcm forward");
        CHECK(pipr_filters::detail::audio_v3_inverse_core(coded.data(),coded.size(),channels,bits,0,blocks,inv)&&inv==pcm,"silent pcm inverse");
        for(size_t i=0;i<pcm.size();i+=bytes){const bool phase=(i/bytes)&1;
            if(bits==16){const int16_t x=phase?32767:(int16_t)-32768;pcm[i]=(uint8_t)x;pcm[i+1]=(uint8_t)(x>>8);}
            else{const int32_t x=phase?8388607:-8388608;pcm[i]=(uint8_t)x;pcm[i+1]=(uint8_t)(x>>8);pcm[i+2]=(uint8_t)(x>>16);}}
        blocks.clear();
        CHECK(pipr_filters::detail::audio_v3_forward_core_verified(pcm.data(),pcm.size(),channels,bits,0,blocks,coded),"clipping pcm forward");
        CHECK(pipr_filters::detail::audio_v3_inverse_core(coded.data(),coded.size(),channels,bits,0,blocks,inv)&&inv==pcm,"clipping pcm inverse");
    }
    std::vector<uint8_t> wav3=make_wav_ex(16,2,1000);wav3[22]=3;wav3[23]=0;
    pipr_filters::ApplyResult r=pipr_filters::apply(wav3);
    CHECK(r.stats.wav2_blocks==0,"three-channel wav rejected");
}

int main() {
    test_primitive_filters();
    test_media_primitives();
    test_format_fixtures();
    test_base64_matrix();
    test_base64_v2_matrix();
    test_wav2_adaptive();
    test_json_filter();
    test_legacy_filter_compat();
    test_crafted_bombs();
    test_fuzz();
    test_speed_probe();
    test_audio_v3_filter();
    test_hex_filter();
    test_bmp_tiff_raw2_filter();
    test_pdf_flate_canonical_mode();
    test_pdf_flate_canonical_fuzz();
    test_pdf_flate_hardening();
    test_raw_image_filter();
    test_embedded_jpeg_filter();
    test_jpeg_allocation_bomb();
    test_gif_filter();
    test_raw_color_transforms();
    test_audio_edge_cases();
    std::printf("test_filters: checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) std::printf("PASS\n");
    return g_failures ? 1 : 0;
}
