// tests/core/secc_topk_rule_test.cpp - --dump-hidden: the router_top_dump kernel picks each row's top-k router logits by
// rank (#{greater} + #{equal with a lower index}).  That must give, in order and value, what k passes of a strict argmax
// scan give: descending by value, ties by lowest expert id, a NaN never selected.  Pure host C++: both rules run on
// arrays of up to 1024 floats with heavy ties, duplicates and edge values.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

// The required semantics: iterative argmax with strict > (lowest id wins a tie), masking the winner.
// NaN candidates are never picked (`v > bv` is false for a NaN).
void topk_iterative(const std::vector<float>& s, int topk, std::vector<uint16_t>& ids, std::vector<float>& vals) {
    std::vector<float> work = s;
    ids.assign((size_t) topk, 0);
    vals.assign((size_t) topk, 0.0f);
    for (int k = 0; k < topk; ++k) {
        float bv = -std::numeric_limits<float>::max();
        int bi = -1;
        for (size_t i = 0; i < work.size(); ++i) {
            const float v = work[i];
            if (v > bv) { bv = v; bi = (int) i; }
        }
        ids[(size_t) k] = (uint16_t) (bi < 0 ? 0 : bi);
        vals[(size_t) k] = bi < 0 ? 0.0f : bv;
        if (bi >= 0) work[(size_t) bi] = -std::numeric_limits<float>::max();
    }
}

// The kernel's rule: a unique rank per non-NaN element, the top-k ranks are the winners in order.
void topk_rank(const std::vector<float>& s, int topk, std::vector<uint16_t>& ids, std::vector<float>& vals) {
    ids.assign((size_t) topk, 0);
    vals.assign((size_t) topk, 0.0f);
    const int n = (int) s.size();
    for (int i = 0; i < n; ++i) {
        const float v = s[(size_t) i];
        if (!(v == v)) continue;   // NaN: never selected, as in the kernel
        int rank = 0;
        for (int j = 0; j < n; ++j) {
            const float w = s[(size_t) j];
            rank += (w > v) || (w == v && j < i);
        }
        if (rank < topk) { ids[(size_t) rank] = (uint16_t) i; vals[(size_t) rank] = v; }
    }
}

void one_case(std::mt19937& rng, int n, int topk, double tie_frac, bool with_nan) {
    std::uniform_real_distribution<float> u(-10.0f, 10.0f);
    std::bernoulli_distribution coarse(tie_frac);
    std::vector<float> s((size_t) n);
    for (int i = 0; i < n; ++i) {
        float v = coarse(rng) ? std::floor(u(rng)) : u(rng);   // the coarse branch makes many exact ties
        if (v == -std::numeric_limits<float>::max()) v = 0.0f;   // keep the sentinel out of the inputs
        s[(size_t) i] = v;
    }
    if (with_nan && n > 4) {
        s[0] = std::nanf("");
        s[(size_t) (n / 2)] = std::nanf("");
    }
    std::vector<uint16_t> ia, ib;
    std::vector<float> va, vb;
    topk_iterative(s, topk, ia, va);
    topk_rank(s, topk, ib, vb);
    bool ids_ok = ia == ib;
    bool vals_ok = ids_ok;
    if (ids_ok)
        for (int k = 0; k < topk; ++k)
            if (!(va[(size_t) k] == vb[(size_t) k])) vals_ok = false;
    if (!ids_ok || !vals_ok) {
        std::printf("FAIL: n=%d topk=%d tie=%.2f nan=%d first diff at", n, topk, tie_frac, with_nan ? 1 : 0);
        for (int k = 0; k < topk; ++k)
            if (ia[(size_t) k] != ib[(size_t) k] || !(va[(size_t) k] == vb[(size_t) k])) {
                std::printf(" %d: (%u,%.9g) vs (%u,%.9g)", k, ia[(size_t) k], va[(size_t) k], ib[(size_t) k], vb[(size_t) k]);
                break;
            }
        std::printf("\n");
        ++failures;
    }
}

}   // namespace

int main() {
    std::mt19937 rng(12345u);
    int checks = 0;
    const int ns[] = {1, 2, 31, 32, 33, 64, 512, 1024};
    for (int n : ns)
        for (double tie : {0.0, 0.5, 0.95, 1.0})
            for (bool nan : {false, true}) {
                one_case(rng, n, 32, tie, nan);
                ++checks;
            }
    // all-equal: must come out as ids 0,1,...,topk-1 in both rules (lowest id wins every tie)
    {
        std::vector<float> s(512, 3.5f), va, vb;
        std::vector<uint16_t> ia, ib;
        topk_iterative(s, 32, ia, va);
        topk_rank(s, 32, ib, vb);
        check(ia == ib && va == vb, "all-equal agreement");
        bool low_ids = true;
        for (int k = 0; k < 32; ++k) low_ids = low_ids && ib[(size_t) k] == k;
        check(low_ids, "all-equal takes the lowest ids in order");
        checks += 2;
    }
    // all-NaN: neither rule selects anything; both leave zeros
    {
        std::vector<float> s(64, std::nanf("")), va, vb;
        std::vector<uint16_t> ia, ib;
        topk_iterative(s, 32, ia, va);
        topk_rank(s, 32, ib, vb);
        check(ia == ib && va == vb, "all-NaN agreement (nothing selected)");
        checks += 1;
    }
    // fewer finite values than topk: the winners agree, the tail is zeros in both
    {
        std::vector<float> s(64, std::nanf("")), va, vb;
        std::vector<uint16_t> ia, ib;
        for (int i = 0; i < 5; ++i) s[(size_t) i] = (float) i;
        topk_iterative(s, 32, ia, va);
        topk_rank(s, 32, ib, vb);
        bool head_ok = true;
        for (int k = 0; k < 5; ++k) head_ok = head_ok && ia[(size_t) k] == ib[(size_t) k];
        check(head_ok, "sparse-finite head agrees");
        checks += 1;
    }
    std::printf("secc_topk_rule_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
