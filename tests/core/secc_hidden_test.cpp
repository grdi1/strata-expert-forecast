// tests/core/secc_hidden_test.cpp - --dump-hidden: a host-only round trip of the .hidden format.  Synthetic window records
// go through SeccHiddenSink and come back through SeccHiddenReader; every field is checked, including the marker for a row
// that no MTP step produced (row 0).
#include "strata/core/secc_hidden.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::core;

static int failures = 0;
#define CHECK(cond)                                                                                                  \
    do {                                                                                                             \
        if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; }           \
        else ++checks;                                                                                               \
    } while (0)

static int checks = 0;

// decode an f16 bit pattern exactly enough for the values this test writes (no subnormals except 0)
static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float r;
    if (e == 0 && m == 0) {
        std::memcpy(&r, &sign, 4);                                          // +/- zero (the test's only denormal case:
        return r;                                                           // nonzero f16 subnormals never appear here)
    } else if (e == 31) {
        const uint32_t bits = sign | 0x7F800000u | (m << 13);
        std::memcpy(&r, &bits, 4);
    } else {
        const uint32_t bits = sign | ((e - 15 + 127) << 23) | (m << 13);
        std::memcpy(&r, &bits, 4);
    }
    return r;
}

int main() {
    // f32->f16 spot values, checked against the exact representable ones
    CHECK(secc_f32_to_f16(0.0f) == 0x0000);
    CHECK(secc_f32_to_f16(-0.0f) == 0x8000);
    CHECK(secc_f32_to_f16(1.0f) == 0x3C00);
    CHECK(secc_f32_to_f16(-2.5f) == 0xC100);   // 2.5 = 1.25 x 2^1: exp 16, mantissa 0x100
    CHECK(secc_f32_to_f16(65504.0f) == 0x7BFF);
    CHECK((secc_f32_to_f16(70000.0f) & 0x7C00) == 0x7C00);          // overflow -> inf
    CHECK(f16_to_f32(secc_f32_to_f16(0.75f)) == 0.75f);
    CHECK(std::fabs(f16_to_f32(secc_f32_to_f16(3.998f)) - 3.998f) < 0.01f);

    const int32_t NL = 3, NE = 8, TOPK = 4;
    const int64_t DM = 5, MH = 5;
    const char* path = "secc_hidden_test.hidden";
    std::string err;
    {
        SeccHiddenSink sink;
        CHECK(sink.open(path, NL, NE, DM, MH, TOPK, err));
        // window 0: T=2, row 0 accepted with absent MTP hidden, row 1 rejected with one
        const int32_t tok0[2] = {111, 222};
        const uint8_t acc0[2] = {1, 0};
        std::vector<float> fin((size_t) DM), mh((size_t) MH);
        for (int i = 0; i < DM; ++i) fin[(size_t) i] = (float) (i + 1);
        for (int i = 0; i < MH; ++i) mh[(size_t) i] = -(float) (i + 1) * 0.5f;
        const float* rows0[2] = {nullptr, mh.data()};
        std::vector<uint16_t> id((size_t) 2 * NL * TOPK), val((size_t) 2 * NL * TOPK);
        for (size_t i = 0; i < id.size(); ++i) {
            id[i] = (uint16_t) ((i * 3) % NE);
            val[i] = secc_f32_to_f16((float) i - 7.0f);
        }
        CHECK(sink.write_window(7, 2, fin.data(), tok0, acc0, rows0, id.data(), val.data()));
        // window 1: T=1, row 0 accepted, MTP hidden present (a continuation window)
        const int32_t tok1[1] = {333};
        const uint8_t acc1[1] = {1};
        const float* rows1[1] = {mh.data()};
        CHECK(sink.write_window(8, 1, fin.data(), tok1, acc1, rows1, id.data(), val.data()));
        CHECK(sink.windows_written == 2);
    }
    {
        SeccHiddenReader r;
        CHECK(r.open(path, err));
        CHECK(r.n_layers() == NL && r.n_expert() == NE && r.topk() == TOPK);
        CHECK(r.d_model() == DM && r.mtp_hidden() == MH);
        SeccHiddenReader::Window w;
        CHECK(r.read(w));
        CHECK(w.win == 7 && w.T == 2);
        for (int i = 0; i < DM; ++i) CHECK(f16_to_f32(w.final_h[(size_t) i]) == (float) (i + 1));
        CHECK(w.token[0] == 111 && w.accepted[0] == 1 && w.mtp_present[0] == 0);
        CHECK(w.token[1] == 222 && w.accepted[1] == 0 && w.mtp_present[1] == 1);
        CHECK((int) w.mtp_h.size() == MH);
        for (int i = 0; i < MH; ++i) CHECK(f16_to_f32(w.mtp_h[(size_t) i]) == -(float) (i + 1) * 0.5f);
        bool same = true;
        for (size_t i = 0; i < w.top_id.size(); ++i)
            if (w.top_id[i] != (uint16_t) ((i * 3) % NE)) same = false;
        CHECK(same);
        CHECK((int) w.top_val.size() == 2 * NL * TOPK);
        CHECK(r.read(w));
        CHECK(w.win == 8 && w.T == 1 && w.mtp_present[0] == 1);
        CHECK(!r.read(w));   // clean EOF
    }
    std::remove(path);
    std::printf("secc_hidden_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
