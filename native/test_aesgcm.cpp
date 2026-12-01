#include "pipr_aesgcm.hpp"
#include "pipr_scrypt.hpp"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::vector<uint8_t> hex_bytes(const char *hex) {
    std::vector<uint8_t> out;
    const size_t n = std::strlen(hex);
    if ((n & 1) != 0) return out;
    out.reserve(n / 2);
    for (size_t i = 0; i < n; i += 2) {
        const int hi = hex_value(hex[i]);
        const int lo = hex_value(hex[i + 1]);
        if (hi < 0 || lo < 0) return {};
        out.push_back((uint8_t)((hi << 4) | lo));
    }
    return out;
}

struct Vector {
    const char *name;
    const char *key;
    const char *iv;
    const char *plaintext;
    const char *aad;
    const char *ciphertext;
    const char *tag;
};

// CAVS 14.0 GCMVS vectors from NIST gcmEncryptExtIV256.rsp.  Each selected
// vector has IVlen = 96 and Taglen = 128.  The PTlen/AADlen combinations cover
// empty input, AAD-only input, exact blocks, partial blocks, and multi-block input.
const Vector kVectors[] = {
    {
        "PT0-AAD0",
        "b52c505a37d78eda5dd34f20c22540ea1b58963cf8e5bf8ffa85f9f2492505b4",
        "516c33929df5a3284ff463d7",
        "",
        "",
        "",
        "bdc1ac884d332457a1d2664f168c76f0"
    },
    {
        "PT0-AAD128",
        "78dc4e0aaf52d935c3c01eea57428f00ca1fd475f5da86a49c8dd73d68c8e223",
        "d79cf22d504cc793c3fb6c8a",
        "",
        "b96baa8c1c75a671bfb2d08d06be5f36",
        "",
        "3e5d486aa2e30b22e040b85723a06e76"
    },
    {
        "PT128-AAD0",
        "31bdadd96698c204aa9ce1448ea94ae1fb4a9a0b3c9d773b51bb1822666b8f22",
        "0d18e06c7c725ac9e362e1ce",
        "2db5168e932556f8089a0622981d017d",
        "",
        "fa4362189661d163fcd6a56d8bf0405a",
        "d636ac1bbedd5cc3ee727dc2ab4a9489"
    },
    {
        "PT128-AAD128",
        "92e11dcdaa866f5ce790fd24501f92509aacf4cb8b1339d50c9c1240935dd08b",
        "ac93a1a6145299bde902f21a",
        "2d71bcfa914e4ac045b2aa60955fad24",
        "1e0889016f67601c8ebea4943bc23ad6",
        "8995ae2e6df3dbf96fac7b7137bae67f",
        "eca5aa77d51d4a0a14d9c51e1da474ab"
    },
    {
        "PT128-AAD720",
        "80d755e24d129e68a5259ec2cf618e39317074a83c8961d3768ceb2ed8d5c3d7",
        "7598c07ba7b16cd12cf50813",
        "5e7fd1298c4f15aa0f1c1e47217aa7a9",
        "0e94f4c48fd0c9690c853ad2a5e197c5de262137b69ed0cdfa28d8d12413e4ffff15374e1cccb0423e8ed829a954a335ed705a272ad7f9abd1057c849bb0d54b768e9d79879ec552461cc04adb6ca0040c5dd5bc733d21a93702",
        "5762a38cf3f2fdf3645d2f6696a7eead",
        "8a6708e69468915c5367573924fe1ae3"
    },
    {
        "PT256-AAD128",
        "37ccdba1d929d6436c16bba5b5ff34deec88ed7df3d15d0f4ddf80c0c731ee1f",
        "5c1b21c8998ed6299006d3f9",
        "ad4260e3cdc76bcc10c7b2c06b80b3be948258e5ef20c508a81f51e96a518388",
        "22ed235946235a85a45bc5fad7140bfa",
        "3b335f8b08d33ccdcad228a74700f1007542a4d1e7fc1ebe3f447fe71af29816",
        "1fbf49cc46f458bf6e88f6370975e6d4"
    },
    {
        "PT408-AAD128",
        "5fe01c4baf01cbe07796d5aaef6ec1f45193a98a223594ae4f0ef4952e82e330",
        "bd587321566c7f1a5dd8652d",
        "881dc6c7a5d4509f3c4bd2daab08f165ddc204489aa8134562a4eac3d0bcad7965847b102733bb63d1e5c598ece0c3e5dadddd",
        "9013617817dda947e135ee6dd3653382",
        "16e375b4973b339d3f746c1c5a568bc7526e909ddff1e19c95c94a6ccff210c9a4a40679de5760c396ac0e2ceb1234f9f5fe26",
        "abd3d26d65a6275f7a4f56b422acab49"
    }
};

int failures = 0;

void fail(const char *name, const char *detail) {
    std::fprintf(stderr, "FAIL %s: %s\n", name, detail);
    ++failures;
}

bool equal_bytes(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}

void test_vectors() {
    for (const Vector &v : kVectors) {
        const std::vector<uint8_t> key = hex_bytes(v.key);
        const std::vector<uint8_t> iv = hex_bytes(v.iv);
        const std::vector<uint8_t> plaintext = hex_bytes(v.plaintext);
        const std::vector<uint8_t> aad = hex_bytes(v.aad);
        const std::vector<uint8_t> ciphertext = hex_bytes(v.ciphertext);
        const std::vector<uint8_t> tag = hex_bytes(v.tag);
        if (key.size() != 32 || iv.size() != 12 || tag.size() != 16) {
            fail(v.name, "test vector has invalid key, IV, or tag length");
            continue;
        }

        std::vector<uint8_t> sealed(plaintext.size() + 16);
        if (!pipr_aesgcm_encrypt(key.data(), iv.data(),
                                 aad.empty() ? nullptr : aad.data(), (long)aad.size(),
                                 plaintext.empty() ? nullptr : plaintext.data(), (long)plaintext.size(),
                                 sealed.data(), (long)sealed.size())) {
            fail(v.name, "encryption returned failure");
            continue;
        }
        std::vector<uint8_t> expected = ciphertext;
        expected.insert(expected.end(), tag.begin(), tag.end());
        if (!equal_bytes(sealed, expected)) fail(v.name, "encryption ciphertext/tag mismatch");

        std::vector<uint8_t> decrypted(plaintext.size());
        if (!pipr_aesgcm_decrypt(key.data(), iv.data(),
                                 aad.empty() ? nullptr : aad.data(), (long)aad.size(),
                                 sealed.data(), (long)sealed.size(),
                                 decrypted.empty() ? nullptr : decrypted.data(), (long)decrypted.size())) {
            fail(v.name, "decryption returned failure");
            continue;
        }
        if (!equal_bytes(decrypted, plaintext)) fail(v.name, "decryption plaintext mismatch");
    }
}


struct ScryptVector {
    const char *name;
    const char *password;
    const char *salt;
    uint64_t n;
    uint32_t r;
    uint32_t p;
    const char *hex;
};

const ScryptVector kScryptVectors[] = {
    {"RFC7914-empty", "", "", 16, 1, 1,
     "77d6576238657b203b19ca42c18a0497f16b4844e3074ae8dfdffa3fede21442fcd0069ded0948f8326a753a0fc81f17e8d3e0fb2e0d3628cf35e20c38d18906"},
    {"RFC7914-password-NaCl", "password", "NaCl", 1024, 8, 16,
     "fdbabe1c9d3472007856e7190d01e9fe7c6ad7cbc8237830e77376634b3731622eaf30d92e22a3886ff109279d9830dac727afb94a83ee6d8360cbdfa2cc0640"},
    {"RFC7914-pleaseletmein-16k", "pleaseletmein", "SodiumChloride", 16384, 8, 1,
     "7023bdcb3afd7348461c06cd81fd38ebfda8fbba904f8e3ea9b543f6545da1f2d5432955613f0fcf62d49705242a9af9e61e85dc0d651e40dfcf017b45575887"},
    {"RFC7914-pleaseletmein-1m", "pleaseletmein", "SodiumChloride", 1048576, 8, 1,
     "2101cb9b6a511aaeaddbbe09cf70f881ec568d574a2ffd4dabe5ee9820adaa478e56fd8f4ba5d09ffa1c6d927c40f4c337304049e8a952fbcbf45c6fa77a41a4"},
};

void test_scrypt_vectors() {
    for (const ScryptVector &v : kScryptVectors) {
        const std::vector<uint8_t> expected = hex_bytes(v.hex);
        if (expected.size() != 64) {
            fail(v.name, "scrypt test vector has invalid length");
            continue;
        }
        std::vector<uint8_t> out(expected.size());
        if (!pipr_scrypt::derive((const uint8_t *)v.password, std::strlen(v.password),
                                 (const uint8_t *)v.salt, std::strlen(v.salt),
                                 v.n, v.r, v.p, out.data(), out.size())) {
            fail(v.name, "scrypt derivation returned failure");
            continue;
        }
        if (!equal_bytes(out, expected)) fail(v.name, "scrypt digest mismatch");
        pipr_scrypt::secure_zero(out.data(), out.size());
    }
}

void test_decrypt_fail_vector() {
    // CAVS 14.0 gcmDecrypt256.rsp, PTlen = 128, AADlen = 128, Taglen = 128,
    // Count = 2.  NIST marks this authentication case FAIL.
    const std::vector<uint8_t> key = hex_bytes("9a0343f850a6427120f764789ffec6d237447b898fbf51d2182f065d3861497d");
    const std::vector<uint8_t> iv = hex_bytes("3deef6f453dd70d92143adcd");
    const std::vector<uint8_t> aad = hex_bytes("dbb8226a624520863db6897017b2a4f8");
    std::vector<uint8_t> sealed = hex_bytes("e93165935ac18e3a2845d15fe31a9286");
    const std::vector<uint8_t> tag = hex_bytes("f5fc50d18766bc3d9e16dd136d45816b");
    sealed.insert(sealed.end(), tag.begin(), tag.end());
    std::vector<uint8_t> output(16, 0xa5);
    if (pipr_aesgcm_decrypt(key.data(), iv.data(), aad.data(), (long)aad.size(),
                            sealed.data(), (long)sealed.size(), output.data(), (long)output.size())) {
        fail("NIST-decrypt-fail", "invalid authentication tag was accepted");
    }
    for (uint8_t byte : output) {
        if (byte != 0xa5) {
            fail("NIST-decrypt-fail", "plaintext was written before tag verification");
            break;
        }
    }
}

void test_tamper_and_capacity() {
    const Vector &v = kVectors[3];
    const std::vector<uint8_t> key = hex_bytes(v.key);
    const std::vector<uint8_t> iv = hex_bytes(v.iv);
    const std::vector<uint8_t> plaintext = hex_bytes(v.plaintext);
    const std::vector<uint8_t> aad = hex_bytes(v.aad);
    std::vector<uint8_t> sealed(plaintext.size() + 16);
    if (!pipr_aesgcm_encrypt(key.data(), iv.data(), aad.data(), (long)aad.size(),
                             plaintext.data(), (long)plaintext.size(), sealed.data(), (long)sealed.size())) {
        fail("tamper", "could not create baseline sealed input");
        return;
    }

    for (size_t position : {size_t(0), plaintext.size() - 1, plaintext.size(), sealed.size() - 1}) {
        std::vector<uint8_t> tampered = sealed;
        tampered[position] ^= 1;
        std::vector<uint8_t> output(plaintext.size(), 0xa5);
        if (pipr_aesgcm_decrypt(key.data(), iv.data(), aad.data(), (long)aad.size(),
                                tampered.data(), (long)tampered.size(), output.data(), (long)output.size())) {
            fail("tamper", "modified ciphertext, AAD state, or tag was accepted");
        }
        for (uint8_t byte : output) {
            if (byte != 0xa5) {
                fail("tamper", "plaintext was written for a modified input");
                break;
            }
        }
    }

    std::vector<uint8_t> short_output(sealed.size() - 1);
    if (pipr_aesgcm_encrypt(key.data(), iv.data(), aad.data(), (long)aad.size(),
                            plaintext.data(), (long)plaintext.size(), short_output.data(), (long)short_output.size())) {
        fail("capacity", "encryption accepted an undersized output buffer");
    }
    std::vector<uint8_t> plain_output(plaintext.size() ? plaintext.size() - 1 : 0);
    if (!plain_output.empty() &&
        pipr_aesgcm_decrypt(key.data(), iv.data(), aad.data(), (long)aad.size(),
                            sealed.data(), (long)sealed.size(), plain_output.data(), (long)plain_output.size())) {
        fail("capacity", "decryption accepted an undersized output buffer");
    }
    if (pipr_aesgcm_encrypt(key.data(), iv.data(), aad.data(), -1,
                            plaintext.data(), (long)plaintext.size(), sealed.data(), (long)sealed.size())) {
        fail("capacity", "encryption accepted a negative AAD length");
    }
    std::vector<uint8_t> short_input_output(plaintext.size());
    if (pipr_aesgcm_decrypt(key.data(), iv.data(), aad.data(), (long)aad.size(),
                            sealed.data(), 15, short_input_output.data(), (long)short_input_output.size())) {
        fail("capacity", "decryption accepted input shorter than a tag");
    }
}

void test_in_place_roundtrip() {
    const Vector &v = kVectors[5];
    const std::vector<uint8_t> key = hex_bytes(v.key);
    const std::vector<uint8_t> iv = hex_bytes(v.iv);
    const std::vector<uint8_t> plaintext = hex_bytes(v.plaintext);
    const std::vector<uint8_t> aad = hex_bytes(v.aad);
    std::vector<uint8_t> buffer = plaintext;
    buffer.resize(plaintext.size() + 16);
    if (!pipr_aesgcm_encrypt(key.data(), iv.data(), aad.data(), (long)aad.size(),
                             buffer.data(), (long)plaintext.size(), buffer.data(), (long)buffer.size())) {
        fail("in-place", "in-place encryption failed");
        return;
    }
    if (!pipr_aesgcm_decrypt(key.data(), iv.data(), aad.data(), (long)aad.size(),
                             buffer.data(), (long)buffer.size(), buffer.data(), (long)plaintext.size())) {
        fail("in-place", "in-place decryption failed");
        return;
    }
    buffer.resize(plaintext.size());
    if (!equal_bytes(buffer, plaintext)) fail("in-place", "roundtrip plaintext mismatch");
}

}  // namespace

int main() {
    test_vectors();
    test_scrypt_vectors();
    test_decrypt_fail_vector();
    test_tamper_and_capacity();
    test_in_place_roundtrip();
    if (failures != 0) {
        std::fprintf(stderr, "test_aesgcm: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_aesgcm: OK (%zu NIST encryption vectors, 4 RFC 7914 scrypt vectors, NIST decrypt failure, tamper, capacity, in-place)\n",
                sizeof(kVectors) / sizeof(kVectors[0]));
    return 0;
}
