#define main cmturbo_disabled_main
#include "exp_dualpath.cpp"
#undef main
#include <cstdio>
int main() {
    cmturbo::Tables t;
    unsigned bad = 0;
    for (int p = 0; p < 65536; ++p) {
        int expected;
        if (p < 32) expected = t.stretch_lo16[p];
        else if (p > 65503) expected = -t.stretch_lo16[65535 - p];
        else expected = t.stretch12[p >> 4];
        if ((int)t.stretch16_full[p] != expected) {
            if (bad < 5) std::printf("mismatch p=%d got=%d expected=%d\n", p, (int)t.stretch16_full[p], expected);
            ++bad;
        }
    }
    std::printf("stretch16_full mismatches=%u\n", bad);
    return bad != 0;
}
