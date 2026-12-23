// The host-side pieces the engine wires around the forecaster (secc_m6_engine.hpp): the window's used set, the new-request
// rule, the fp16 rounding of the hidden state, and the round log's bytes.  No CUDA, no model, no files.  The CUDA path has
// its own test, secc_m6_cuda_parity_test.  Exit code = the number of failed checks (0 = all passed).
#include "strata/core/secc_m6_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::core;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { ++g_fail; std::printf("FAIL: %s\n", what.c_str()); } else std::printf("ok: %s\n", what.c_str());
}

// ---- 1. the fp16 rounding of the hidden state -------------------------------------------------------------
// The training data holds the hidden state as `np.asarray(x, np.float16)`, so the engine's rounding must be numpy's:
// round-to-nearest-even, denormals kept, overflow to inf, the sign of a zero kept.  The halves below are what
// numpy 2.x gives for each value (`np.float16(x).view(np.uint16)`), written by hand and checked against it.

namespace {
struct HalfCase {
    const char* what;
    float v;
    uint16_t want;
};
}   // namespace

static void test_f16() {
    const HalfCase cases[] = {
        {"zero", 0.0f, 0x0000},
        {"minus zero", -0.0f, 0x8000},
        {"one", 1.0f, 0x3C00},
        {"minus two", -2.0f, 0xC000},
        {"a half", 0.5f, 0x3800},
        {"three halves", 1.5f, 0x3E00},
        {"two and a half (ties up to even)", 2.5f, 0x4100},
        {"0.1 (the usual inexact case)", 0.1f, 0x2E66},
        {"largest finite half", 65504.0f, 0x7BFF},
        {"just below the overflow tie", 65519.0f, 0x7BFF},   // rounds down to 65504
        {"the overflow tie", 65520.0f, 0x7C00},              // -> inf
        {"infinity", INFINITY, 0x7C00},
        {"minus infinity", -INFINITY, 0xFC00},
        {"smallest denormal step (2^-24)", std::ldexp(1.0f, -24), 0x0001},
        {"half of it: a tie to even -> 0", std::ldexp(1.0f, -25), 0x0000},
        {"one and a half steps: a tie to even -> 2", 3.0f * std::ldexp(1.0f, -25), 0x0002},
        {"the denormal that carries into the smallest normal", 2047.0f * std::ldexp(1.0f, -25), 0x0400},
        {"one plus one ulp: a tie rounds down", 1.0f + std::ldexp(1.0f, -11), 0x3C00},
        {"one plus three ulps: a tie rounds up", 1.0f + 3.0f * std::ldexp(1.0f, -11), 0x3C02},
    };
    for (const HalfCase& c : cases) {
        uint16_t got = 0;
        m6_hidden_to_f16(&got, &c.v, 1);
        char buf[160];
        std::snprintf(buf, sizeof buf, "f16 %s: %.9g -> 0x%04X (want 0x%04X)", c.what, (double) c.v, got, c.want);
        check(got == c.want, buf);
    }
    // A NaN keeps being a NaN (numpy's payload differs from ours; only the class matters to a dot product).
    float nan = std::nanf("");
    uint16_t nh = 0;
    m6_hidden_to_f16(&nh, &nan, 1);
    check((nh & 0x7C00) == 0x7C00 && (nh & 0x03FF) != 0, "f16 NaN stays a NaN (exponent all ones, a payload left)");

    // The vector forms: n values at once, and a null source (no hidden state) writing zeros.
    const float src[4] = {1.0f, -2.0f, 0.5f, 0.1f};
    uint16_t dst[4] = {9, 9, 9, 9};
    m6_hidden_to_f16(dst, src, 4);
    check(dst[0] == 0x3C00 && dst[1] == 0xC000 && dst[2] == 0x3800 && dst[3] == 0x2E66, "f16 of four values");
    std::fill(dst, dst + 4, (uint16_t) 7);
    m6_hidden_to_f16(dst, nullptr, 4);
    check(dst[0] == 0 && dst[1] == 0 && dst[2] == 0 && dst[3] == 0, "f16 of a null hidden is zeros");
    m6_hidden_to_f16(nullptr, src, 4);   // must simply return
    check(true, "f16 with a null destination does not crash");
}

// ---- 2. the window's used set -----------------------------------------------------------------------------

static void test_capture() {
    M6WindowCapture cap;
    cap.init(2, 8, 4, 3);   // 2 layers x 8 experts, rows of 3 ids, up to 4 rows
    check(cap.armed(), "capture armed by init");

    const int32_t l0[12] = {   // layer 0, four rows of three: 7 and 3 repeat within and across rows
        7, 3, 1,
        7, 5, 3,
        0, 1, 9,       // 9 is outside [0,8): ignored
        3, 3, 3,       // the same expert three times in one row: three (row,k) hits
    };
    cap.begin();
    cap.layer(0, 4, 3, l0);
    const int32_t* ids = nullptr;
    const uint8_t* counts = nullptr;
    int n = -1;
    cap.finish(ids, n, counts);
    // np.unique over the same rows: 0 x1, 1 x2, 3 x5, 5 x1, 7 x2 -> ids ascending, counts per pair.
    // (Expert 0 is a VALID id - only <0 or >=n_expert is skipped - so it leads the sorted list.)
    const bool shape = n == 5 && ids[0] == 0 && ids[1] == 1 && ids[2] == 3 && ids[3] == 5 && ids[4] == 7;
    check(shape, "used ids are the sorted unique pairs of layer 0");
    if (shape) {
        const bool cnt = counts[0] == 1 && counts[1] == 2 && counts[2] == 5 && counts[3] == 1 && counts[4] == 2;
        check(cnt, "counts are the (row,k) hits per pair");
    }
    check(cap.hits() == 11, "the (row,k) entries counted, the one bad id left out");
    check(cap.layers_seen() == 1, "one layer fed");

    // A second layer offsets its ids by n_expert and does not disturb the first (and begin() clears both).
    const int32_t l1[3] = {2, 2, 4};
    cap.layer(1, 1, 3, l1);   // pairs 8+2=10 (x2) and 8+4=12 (x1)
    cap.finish(ids, n, counts);
    const bool both = n == 7 && ids[0] == 0 && ids[1] == 1 && ids[2] == 3 && ids[3] == 5 && ids[4] == 7 &&
                      ids[5] == 10 && ids[6] == 12;
    check(both, "layer 1's pairs are offset by n_expert and appended in order");
    if (both) check(counts[5] == 2 && counts[6] == 1, "layer 1's counts");

    cap.begin();
    cap.finish(ids, n, counts);
    check(n == 0 && ids == nullptr && counts == nullptr, "begin() empties the window (no ids, null arrays)");

    // The count caps at 255, as in the training data, and must not wrap.
    std::vector<int32_t> many((size_t) 260 * 1, 5);   // 260 rows, one id each, all expert 5 of layer 0
    cap.layer(0, 260, 1, many.data());
    cap.finish(ids, n, counts);
    check(n == 1 && ids[0] == 5 && counts[0] == 255, "a count saturates at 255");

    // Guards: a stray layer or a null array change nothing.
    cap.begin();
    cap.layer(-1, 1, 1, many.data());
    cap.layer(2, 1, 1, many.data());
    cap.layer(0, 1, 1, nullptr);
    cap.finish(ids, n, counts);
    check(n == 0 && cap.layers_seen() == 0, "out-of-range layers and null ids are ignored");

    // Rows fed OUTSIDE a window - an MTP draft pass or a prefill chunk going through drive_pool_multi between two
    // commits - cannot leak into a window's used set: the next begin() wipes everything appended since the last
    // finish().  The routing trace keeps those rows (it records every call), but the training code drops
    // them when it aligns the trace with the windows - this is the capture's side of that.
    cap.begin();
    cap.layer(0, 1, 3, l0);          // window A: its first row, ids 7, 3, 1
    cap.finish(ids, n, counts);
    check(n == 3, "window A saw its own rows");
    const int32_t draft[3] = {6, 6, 6};
    cap.layer(0, 1, 3, draft);       // after the commit: a draft pass before the next begin()
    cap.begin();                     // window B opens: everything above is gone
    cap.finish(ids, n, counts);
    check(n == 0, "a row arriving after finish() cannot reach the next window's used set");

    // An unarmed capture (no init) swallows everything.
    M6WindowCapture none;
    none.begin();
    none.layer(0, 4, 3, l0);
    none.finish(ids, n, counts);
    check(!none.armed() && n == 0, "an unarmed capture stays empty");
}

// ---- 3. the new-request rule ------------------------------------------------------------------------------
// As the training code defines it: `prev_pos is None or w["win"] != prev_win + 1 or abs(w["pos"] - (prev_pos + prev_keep)) > 1`.

static void test_request() {
    M6RequestTracker req;
    check(req.update(0, 0, 5), "the boot's first window is a new request");
    check(!req.update(1, 5, 3), "the window after it, starting where the last ended: same request");
    check(!req.update(2, 8, 4), "pos one off the previous end still counts as continuous (abs <= 1)");
    check(req.update(3, 40, 2), "a jump forward in the positions is a new request");
    check(req.update(5, 42, 2), "a skipped window index is a new request");
    check(!req.update(6, 44, 1), "and back to continuous");
    check(req.windows() == 6, "every window counted");
    req.reset();
    check(req.update(6, 45, 1), "reset(): the next window is a new request again");
    check(req.windows() == 7, "reset() does not reset the window count (the warm-up counts windows of the boot)");

    // The exact off-by-one: pos == prev_pos + prev_keep is continuous; +-1 too; +-2 is not.
    M6RequestTracker t2;
    t2.update(0, 100, 10);            // ends at 110
    check(!t2.update(1, 110, 1), "pos = prev end: continuous");
    t2.update(2, 120, 1);             // (new request, but the state moves on)
    M6RequestTracker t3;
    t3.update(0, 100, 10);
    check(t3.update(1, 112, 1), "pos two past the previous end: a new request");
}

// ---- 4. the round log's bytes -----------------------------------------------------------------------------

namespace {
struct Rdr {
    std::vector<uint8_t> b;
    size_t off = 0;
    explicit Rdr(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        b.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    int32_t i32() { int32_t v; std::memcpy(&v, b.data() + off, 4); off += 4; return v; }
    int64_t i64() { int64_t v; std::memcpy(&v, b.data() + off, 8); off += 8; return v; }
    float f32() { float v; std::memcpy(&v, b.data() + off, 4); off += 4; return v; }
    std::string chars(size_t k) { std::string s((const char*) b.data() + off, k); off += k; return s; }
    bool at_end() const { return off == b.size(); }
    size_t size() const { return b.size(); }
};
}   // namespace

static void test_logs() {
    const std::string path = "secc_m6_engine_test.m6";
    std::remove(path.c_str());
    std::remove((path + ".logits").c_str());
    {
        M6RoundLog log;
        std::string err;
        check(log.open(path, M6Mode::kShadow, 48, 512, 96, 0.5f, 0.25f, 3.0f, err), "the round log opens");
        check(log.ok() && err.empty(), "and reports itself open");
        std::vector<M6SwapRec> prod = {{3, 10, 7, 0.f}, {4, 20, 9, 0.f}};
        std::vector<M6SwapRec> m6 = {{3, 11, 7, 0.125f}};
        log.write_round(1, 40, M6Mode::kShadow, M6Fallback::kNone, false, false, prod, m6);
        log.write_round(2, 88, M6Mode::kShadow, M6Fallback::kNotReady, true, false, {}, {});
        check(log.rounds_written == 2, "two records written");
        M6RoundLog again;
        check(!again.open("/nonexistent-directory-for-a-test/x.m6", M6Mode::kApply, 1, 1, 1, 0.f, 0.f, 0.f, err) &&
                  !err.empty(),
              "a log that cannot be opened says why and stays closed");
        again.write_round(1, 1, M6Mode::kApply, M6Fallback::kNone, false, true, prod, m6);   // must not crash
        check(!again.ok() && again.rounds_written == 0, "and writes nothing");

        Rdr r(path);
        check(r.chars(8) == "SECCM6L1", "the magic");
        check(r.i32() == 1, "version 1");
        check(r.i32() == (int32_t) M6Mode::kShadow, "mode shadow");
        check(r.i32() == 48 && r.i32() == 512, "the shape");
        check(r.i32() == 96, "the budget");
        check(r.f32() == 0.5f && r.f32() == 0.25f && r.f32() == 3.0f, "the controller scalars");
        check(r.i64() == 1 && r.i64() == 40, "record 1's round and window");
        check(r.i32() == (int32_t) M6Mode::kShadow && r.i32() == (int32_t) M6Fallback::kNone && r.i32() == 0,
              "record 1's mode, fallback and flags");
        check(r.i32() == 2 && r.i32() == 1, "record 1: two production swaps, one from M6");
        const bool p = r.i32() == 3 && r.i32() == 10 && r.i32() == 7 && r.i32() == 4 && r.i32() == 20 && r.i32() == 9;
        check(p, "record 1's production triples");
        const bool q = r.i32() == 3 && r.i32() == 11 && r.i32() == 7 && r.f32() == 0.125f;
        check(q, "record 1's M6 swap with its margin");
        check(r.i64() == 2 && r.i64() == 88, "record 2's round and window");
        r.off += 4;   // its mode (the boot's)
        check(r.i32() == (int32_t) M6Fallback::kNotReady && r.i32() == 1, "record 2: fallback not-ready, flag bit0");
        check(r.i32() == 0 && r.i32() == 0, "record 2 has empty lists");
        check(r.at_end(), "no trailing bytes: the reader can stream it");
    }   // the destructor closes the file

    {
        M6LogitsLog ll;
        std::string err;
        check(ll.open(path + ".logits", err), "the logits log opens");
        std::vector<float> lg(6, 0.5f);
        for (int i = 0; i < 6; ++i) lg[(size_t) i] = (float) i;
        ll.write(100, 4000, lg.data(), 2, 3);
        check(ll.records_written == 1, "one logits record");
        ll.write(200, 4100, nullptr, 2, 3);   // nothing to write: no record, no crash
        check(ll.records_written == 1, "a null payload writes no record");
        Rdr r(path + ".logits");
        check(r.i64() == 100 && r.i64() == 4000 && r.i32() == 2 && r.i32() == 3, "the logits header");
        bool vals = true;
        for (int i = 0; i < 6; ++i) vals = vals && r.f32() == (float) i;
        check(vals && r.at_end(), "and its floats, row-major [pairs, ranges]");
    }
    std::remove(path.c_str());
    std::remove((path + ".logits").c_str());

    // The names the stats line and the reader print.
    check(std::string(m6_fallback_name(M6Fallback::kWarmup)) == "warmup", "fallback name warmup");
    check(std::string(m6_fallback_name(M6Fallback::kNotReady)) == "not-ready", "fallback name not-ready");
    check(std::string(m6_mode_name(M6Mode::kApply)) == "apply" && std::string(m6_mode_name(M6Mode::kOff)) == "off",
          "mode names");
}

int main() {
    test_f16();
    test_capture();
    test_request();
    test_logs();
    std::printf("secc_m6_engine_test: %d check(s) failed\n", g_fail);
    return g_fail;
}
